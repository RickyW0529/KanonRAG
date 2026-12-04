"""MOD-3D Non-Blocking Session Updater & Bounded Audit Queue with Spillover (SPEC-011 §4)."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from kanonrag.core.codecs.crypto import mask_cert_no, scrub_sensitive_text
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.models import AuditLogRecord, ReadRequestContext
from kanonrag.storage.ports.interfaces import RelationalStorePort, StateCachePort

_REPLAY_LOCKS_GUARD = threading.Lock()
_REPLAY_ASYNC_LOCKS: dict[tuple[int, str], asyncio.Lock] = {}
_REPLAY_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _get_replay_async_lock(path: Path) -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    key = (loop_id, str(path.resolve()))
    with _REPLAY_LOCKS_GUARD:
        lock = _REPLAY_ASYNC_LOCKS.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _REPLAY_ASYNC_LOCKS[key] = lock
        return lock


def _get_spill_thread_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _REPLAY_LOCKS_GUARD:
        lock = _REPLAY_THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _REPLAY_THREAD_LOCKS[key] = lock
        return lock


def sanitize_audit_request_payload(raw_payload: dict[str, Any]) -> dict[str, Any]:
    """Scrub plaintext `cert_no` fields and 18-char IDs inside `query` strings (SPEC-011 §4.2.1)."""
    cleaned = copy.deepcopy(raw_payload)
    if isinstance(cleaned.get("query"), str):
        cleaned["query"] = scrub_sensitive_text(cleaned["query"])
    if isinstance(cleaned.get("items"), list):
        for item in cleaned["items"]:
            if isinstance(item, dict) and item.get("cert_no"):
                try:
                    raw_c = str(item["cert_no"])
                    scrubbed = scrub_sensitive_text(raw_c)
                    item["cert_no"] = (
                        scrubbed if scrubbed != raw_c else mask_cert_no(raw_c)
                    )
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
        self._spill_lock = threading.Lock()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    @contextmanager
    def _locked_spill_file(self, path: Path) -> Iterator[None]:
        """Synchronize spillover JSONL access across both intra-process threads and OS worker processes."""
        with _get_spill_thread_lock(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            if fcntl is None:
                yield
                return
            lock_path = path.with_name(path.name + ".lock")
            with lock_path.open("a+b") as lfp:
                fcntl.flock(lfp.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lfp.fileno(), fcntl.LOCK_UN)

    def _spillover_to_disk(self, record: AuditLogRecord) -> None:
        path = Path(self._settings.audit_spillover_path)
        row = asdict(record)
        row["created_at"] = record.created_at.isoformat()
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._locked_spill_file(path):
            with path.open("a", encoding="utf-8") as fp:
                fp.write(line)

    def schedule_background_flush(self, max_items: int = 100) -> None:
        """Fire-and-forget async audit flush so DB latency never blocks HTTP 200 responses."""
        if not self._queue:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.flush_audit_batch(max_items=max_items))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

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

        # 1. Update 3-tier multi-turn session on HTTP 200 with short timeout & fault isolation (SPEC-011 §4.1)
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
            try:
                await asyncio.wait_for(
                    self._cache.append_session_turn(
                        caller_id=ctx.caller_id,
                        org_code=ctx.org_code,
                        session_id=session_id,
                        turn_summary=turn_summary,
                        max_turns=self._settings.query_session_max_turns,
                        ttl_seconds=self._settings.query_session_ttl_minutes * 60,
                    ),
                    timeout=0.050,
                )
            except Exception as exc:
                logging.getLogger("kanonrag.retrieval.audit").debug(
                    "Session cache append skipped after fault/timeout: %s", exc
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
            self.schedule_background_flush(max_items=100)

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
        """Replay local JSONL audit spillover records without duplicates or losing concurrent appends (#31)."""
        path = Path(self._settings.audit_spillover_path)
        replay_async_lock = _get_replay_async_lock(path)
        async with replay_async_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            replay_lock_fp = None
            if fcntl is not None:
                replay_lock_path = path.with_name(path.name + ".replay.lock")
                replay_lock_fp = replay_lock_path.open("a+b")
                while True:
                    try:
                        fcntl.flock(replay_lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        await asyncio.sleep(0.005)

            try:
                with self._locked_spill_file(path):
                    if not path.exists():
                        return 0
                    raw_bytes = path.read_bytes()
                    if not raw_bytes.strip():
                        path.unlink(missing_ok=True)
                        return 0
                    raw_lines = raw_bytes.splitlines(keepends=True)
                    prefix_chunks: list[bytes] = []
                    to_replay: list[str] = []
                    consumed_bytes = 0
                    for rl in raw_lines:
                        prefix_chunks.append(rl)
                        consumed_bytes += len(rl)
                        decoded = rl.decode("utf-8").strip()
                        if decoded:
                            to_replay.append(decoded)
                            if len(to_replay) >= max_items:
                                break
                    if not to_replay:
                        path.unlink(missing_ok=True)
                        return 0
                    selected_prefix = b"".join(prefix_chunks)

                records: list[AuditLogRecord] = []
                replayed_trace_ids: set[str] = set()
                for ln in to_replay:
                    obj = json.loads(ln)
                    c_str = str(obj["created_at"]).replace("Z", "+00:00")
                    c_dt = datetime.fromisoformat(c_str)
                    if c_dt.tzinfo is None:
                        c_dt = c_dt.replace(tzinfo=UTC)
                    tid = str(obj["trace_id"])
                    replayed_trace_ids.add(tid)
                    records.append(
                        AuditLogRecord(
                            created_at=c_dt,
                            trace_id=tid,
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

                # Under `_locked_spill_file`, verify `cur_bytes.startswith(selected_prefix)` before slicing;
                # if an external actor mutated earlier lines, fall back to exact `trace_id` filtering so
                # concurrent `_spillover_to_disk` appends are NEVER dropped.
                with self._locked_spill_file(path):
                    if path.exists():
                        cur_bytes = path.read_bytes()
                        if cur_bytes.startswith(selected_prefix):
                            tail_bytes = cur_bytes[consumed_bytes:]
                        else:
                            kept_lines: list[bytes] = []
                            for rl in cur_bytes.splitlines(keepends=True):
                                dec = rl.decode("utf-8", errors="replace").strip()
                                if not dec:
                                    continue
                                try:
                                    parsed = json.loads(dec)
                                    if str(parsed.get("trace_id", "")) in replayed_trace_ids:
                                        continue
                                except Exception as exc:
                                    logging.getLogger(__name__).debug(
                                        "Keeping malformed spillover line during tail filter: %s", exc
                                    )
                                kept_lines.append(rl)
                            tail_bytes = b"".join(kept_lines)

                        if tail_bytes.strip():
                            tmp_path = path.with_name(
                                f"{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
                            )
                            tmp_path.write_bytes(tail_bytes)
                            os.replace(tmp_path, path)
                        else:
                            path.unlink(missing_ok=True)
                return len(records)
            finally:
                if replay_lock_fp is not None and fcntl is not None:
                    try:
                        fcntl.flock(replay_lock_fp.fileno(), fcntl.LOCK_UN)
                    finally:
                        replay_lock_fp.close()
