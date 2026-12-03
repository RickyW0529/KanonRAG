"""MOD-3D Non-Blocking Session Updater & Bounded Audit Queue with Spillover (SPEC-011 §4)."""

from __future__ import annotations

import copy
import json
import time
from collections import deque
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from kanonrag.core.codecs.crypto import mask_cert_no, scrub_sensitive_text
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.models import AuditLogRecord, ReadRequestContext
from kanonrag.storage.ports.interfaces import RelationalStorePort, StateCachePort


def sanitize_audit_request_payload(raw_payload: dict[str, Any]) -> dict[str, Any]:
    """Scrub plaintext `cert_no` fields and 18-char IDs inside `query` strings (SPEC-011 §4.2.1)."""
    cleaned = copy.deepcopy(raw_payload)
    if isinstance(cleaned.get("query"), str):
        cleaned["query"] = scrub_sensitive_text(cleaned["query"])
    if isinstance(cleaned.get("items"), list):
        for item in cleaned["items"]:
            if isinstance(item, dict) and item.get("cert_no"):
                try:
                    item["cert_no"] = mask_cert_no(str(item["cert_no"]))
                except ValueError:
                    item["cert_no"] = "****"
    return cleaned


class AuditAndSessionPostProcessor:
    """Manages Redis 5-turn session updates and 8,192-bounded micro-batched audit persistence."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        cache: StateCachePort,
        *,
        max_queue_size: int = 8192,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._cache = cache
        self._max_queue_size = max_queue_size
        self._queue: deque[AuditLogRecord] = deque()

    def _spillover_to_disk(self, record: AuditLogRecord) -> None:
        path = Path(self._settings.audit_spillover_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = asdict(record)
        row["created_at"] = record.created_at.isoformat()
        with path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def record_post_query(
        self,
        ctx: ReadRequestContext,
        *,
        query_mode: str,
        raw_request: dict[str, Any],
        response_body: dict[str, Any],
        session_id: str | None = None,
        as_of_valid_date: date | None = None,
    ) -> None:
        now_ms = int(time.time() * 1000)
        latency_ms = max(0, now_ms - ctx.recv_epoch_ms)

        # 1. Update 3-tier multi-turn session on HTTP 200 when session_id is present
        if session_id:
            ents_summary = [
                {
                    "id": e["entity_id"],
                    "name": e["canonical_name"],
                    "type": e["entity_type"],
                }
                for e in (response_body.get("entities") or [])[:5]
            ]
            doc_nos: list[str] = []
            for c in response_body.get("chunks") or []:
                dn = c.get("doc_no")
                if dn and dn not in doc_nos:
                    doc_nos.append(dn)
                if len(doc_nos) >= 3:
                    break
            turn_summary = {
                "turn_ts": int(now_ms / 1000),
                "entities": ents_summary,
                "doc_nos": doc_nos,
                "as_of_date": as_of_valid_date.isoformat() if as_of_valid_date else None,
            }
            await self._cache.append_session_turn(
                caller_id=ctx.caller_id,
                org_code=ctx.org_code,
                session_id=session_id,
                turn_summary=turn_summary,
                max_turns=self._settings.query_session_max_turns,
                ttl_seconds=self._settings.query_session_ttl_minutes * 60,
            )

        # 2. Extract hit_fact_ids & hit_chunk_ids per SPEC-011 §4.2.2
        ep = ctx.endpoint
        hit_fids: list[str] = []
        hit_cids: list[str] = []

        if ep in ("/v1/query/evidence:retrieve", "/v1/query/snapshot:history"):
            hit_fids = [
                *(f["fact_id"] for f in (response_body.get("verified_facts") or [])),
                *(f["fact_id"] for f in (response_body.get("cross_org_clues") or [])),
            ]
        elif ep == "/v1/query/subgraph:traverse":
            hit_fids = [
                *(f["fact_id"] for f in (response_body.get("verified_edges") or [])),
                *(f["fact_id"] for f in (response_body.get("cross_org_clue_edges") or [])),
            ]

        if ep in ("/v1/query/evidence:retrieve", "/v1/query/documents:hybrid"):
            hit_cids = [c["chunk_id"] for c in (response_body.get("chunks") or [])]

        audit_rec = AuditLogRecord(
            created_at=datetime.now(UTC),
            trace_id=ctx.trace_id,
            caller_id=ctx.caller_id,
            org_code=ctx.org_code,
            access_roles=list(ctx.access_roles),
            endpoint=ep,
            query_mode=query_mode[:24],
            request_payload=sanitize_audit_request_payload(raw_request),
            hit_fact_ids=hit_fids,
            hit_chunk_ids=hit_cids,
            degraded_operators=ctx.sorted_degraded(),
            graph_lsn=ctx.graph_lsn,
            doc_lsn=ctx.doc_lsn,
            latency_ms=latency_ms,
        )

        if len(self._queue) >= self._max_queue_size:
            self._spillover_to_disk(audit_rec)
        else:
            self._queue.append(audit_rec)
            if len(self._queue) >= 100:
                await self.flush_audit_batch(max_items=100)

    async def flush_audit_batch(self, max_items: int = 100) -> int:
        batch: list[AuditLogRecord] = []
        while self._queue and len(batch) < max_items:
            batch.append(self._queue.popleft())
        if not batch:
            return 0
        try:
            await self._relational.insert_audit_logs(batch)
            return len(batch)
        except Exception:
            for item in batch:
                self._spillover_to_disk(item)
            return 0

    async def replay_spillover_to_db(self, max_items: int = 500) -> int:
        """Replay local JSONL audit spillover records back into `kb_query_audit_log` (SPEC-011 §4.2.3)."""
        path = Path(self._settings.audit_spillover_path)
        if not path.exists():
            return 0
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            path.unlink(missing_ok=True)
            return 0

        to_replay = lines[:max_items]
        remaining = lines[max_items:]
        records: list[AuditLogRecord] = []
        for ln in to_replay:
            obj = json.loads(ln)
            c_str = str(obj["created_at"]).replace("Z", "+00:00")
            c_dt = datetime.fromisoformat(c_str)
            if c_dt.tzinfo is None:
                c_dt = c_dt.replace(tzinfo=UTC)
            records.append(
                AuditLogRecord(
                    created_at=c_dt,
                    trace_id=obj["trace_id"],
                    caller_id=obj["caller_id"],
                    org_code=obj["org_code"],
                    access_roles=list(obj.get("access_roles") or []),
                    endpoint=obj["endpoint"],
                    query_mode=obj["query_mode"],
                    request_payload=dict(obj.get("request_payload") or {}),
                    hit_fact_ids=list(obj.get("hit_fact_ids") or []),
                    hit_chunk_ids=list(obj.get("hit_chunk_ids") or []),
                    degraded_operators=list(obj.get("degraded_operators") or []),
                    graph_lsn=obj["graph_lsn"],
                    doc_lsn=obj["doc_lsn"],
                    latency_ms=int(obj["latency_ms"]),
                )
            )
        await self._relational.insert_audit_logs(records)
        if remaining:
            path.write_text("\n".join(remaining) + "\n", encoding="utf-8")
        else:
            path.unlink(missing_ok=True)
        return len(records)
