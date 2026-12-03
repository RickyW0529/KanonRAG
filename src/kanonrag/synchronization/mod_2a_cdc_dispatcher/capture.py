"""MOD-2A Change Capture Adapters (PG16 Logical Slot, Outbox Gap-Barrier Scanner & Standalone)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import asyncpg

from kanonrag.core.codecs.lsn import encode_lsn_hex, int_to_pg_lsn
from kanonrag.core.domain.models import CdcEventEnvelope


class OutboxGapBarrierScanner:
    """Scans `kb_outbox_events` in `(commit_scn, tx_op_seq)` order with 3000ms gap wait barrier (SPEC-005 §2.2)."""

    def __init__(self, pool: asyncpg.Pool, gap_timeout_ms: int = 3000) -> None:
        self._pool = pool
        self._gap_timeout_ms = gap_timeout_ms
        self.last_scn: int = 0
        self.last_seq: int = 0
        self._gap_first_seen_ms: dict[int, int] = {}

    async def poll_ordered_batch(self, limit: int = 1000) -> list[CdcEventEnvelope]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT created_date, event_id, commit_scn, tx_op_seq, routing_key, event_type, payload
                FROM kb_outbox_events
                WHERE created_date >= CURRENT_DATE - 1
                  AND (commit_scn > $1 OR (commit_scn = $1 AND tx_op_seq > $2))
                ORDER BY commit_scn ASC, tx_op_seq ASC
                LIMIT $3
                """,
                self.last_scn,
                self.last_seq,
                limit,
            )
            if not rows:
                return []

            accepted: list[CdcEventEnvelope] = []
            expected_next_scn = self.last_scn + 1 if self.last_scn > 0 else int(rows[0]["commit_scn"])
            now_ms = int(time.time() * 1000)

            for r in rows:
                scn = int(r["commit_scn"])
                seq = int(r["tx_op_seq"])
                if scn > expected_next_scn:
                    gap_scn = expected_next_scn
                    seen_at = self._gap_first_seen_ms.setdefault(gap_scn, now_ms)
                    has_older_tx = await conn.fetchval(
                        """
                        SELECT 1 FROM pg_stat_activity
                        WHERE state = 'active'
                          AND backend_xid IS NOT NULL
                          AND pid <> pg_backend_pid()
                        LIMIT 1
                        """
                    )
                    if (now_ms - seen_at) < self._gap_timeout_ms and has_older_tx:
                        await asyncio.sleep(0.010)
                        break
                    self._gap_first_seen_ms.pop(gap_scn, None)

                expected_next_scn = scn + 1
                raw_p: dict[str, Any] = (
                    json.loads(r["payload"])
                    if isinstance(r["payload"], str)
                    else dict(r["payload"])
                )
                if "lsn_hex" in raw_p:
                    env = CdcEventEnvelope(
                        event_id=raw_p["event_id"],
                        event_type=raw_p["event_type"],
                        routing_key=raw_p["routing_key"],
                        ver_tli=int(raw_p["ver_tli"]),
                        ver_lsn=str(raw_p["ver_lsn"]),
                        ver_seq=int(raw_p["ver_seq"]),
                        lsn_hex=raw_p["lsn_hex"],
                        force_idempotent_overwrite=bool(
                            raw_p.get("force_idempotent_overwrite", False)
                        ),
                        emitted_at_ms=int(raw_p.get("emitted_at_ms", now_ms)),
                        payload=dict(raw_p["payload"]),
                    )
                else:
                    lhex = encode_lsn_hex(1, scn, seq)
                    env = CdcEventEnvelope(
                        event_id=f"evt_{lhex}",
                        event_type=r["event_type"],
                        routing_key=r["routing_key"],
                        ver_tli=1,
                        ver_lsn=int_to_pg_lsn(scn),
                        ver_seq=seq,
                        lsn_hex=lhex,
                        force_idempotent_overwrite=False,
                        emitted_at_ms=now_ms,
                        payload=raw_p,
                    )
                accepted.append(env)
                self.last_scn = scn
                self.last_seq = seq

            return accepted


class PostgresLogicalSlotScanner:
    """Consumes committed `kb_cdc` logical WAL messages via `test_decoding` slot (SPEC-005 §2.1)."""

    def __init__(self, pool: asyncpg.Pool, slot_name: str = "kanonrag_cdc_slot") -> None:
        self._pool = pool
        self._slot_name = slot_name
        self._slot_initialized = False

    async def ensure_slot(self) -> None:
        if self._slot_initialized:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                SELECT pg_create_logical_replication_slot($1, 'test_decoding')
                WHERE NOT EXISTS (
                    SELECT 1 FROM pg_replication_slots WHERE slot_name = $1
                )
                """,
                self._slot_name,
            )
        self._slot_initialized = True

    async def poll_ordered_batch(self, limit: int = 1000) -> list[CdcEventEnvelope]:
        await self.ensure_slot()
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT lsn::text AS lsn, data FROM pg_logical_slot_get_changes($1, NULL, $2)",
                self._slot_name,
                limit,
            )
        if not rows:
            return []

        now_ms = int(time.time() * 1000)
        envelopes: list[CdcEventEnvelope] = []
        for r in rows:
            data = str(r["data"] or "")
            if "prefix: kb_cdc" not in data:
                continue
            json_idx = data.find("{")
            raw_json: str | None = None
            if json_idx >= 0:
                raw_json = data[json_idx:]
            elif "\\x" in data:
                hex_part = data.split("\\x", 1)[1].strip()
                raw_json = bytes.fromhex(hex_part).decode("utf-8")
            if not raw_json:
                continue
            raw_p: dict[str, Any] = json.loads(raw_json)
            envelopes.append(
                CdcEventEnvelope(
                    event_id=raw_p["event_id"],
                    event_type=raw_p["event_type"],
                    routing_key=raw_p["routing_key"],
                    ver_tli=int(raw_p["ver_tli"]),
                    ver_lsn=str(raw_p["ver_lsn"]),
                    ver_seq=int(raw_p["ver_seq"]),
                    lsn_hex=raw_p["lsn_hex"],
                    force_idempotent_overwrite=bool(
                        raw_p.get("force_idempotent_overwrite", False)
                    ),
                    emitted_at_ms=int(raw_p.get("emitted_at_ms", now_ms)),
                    payload=dict(raw_p["payload"]),
                )
            )
        return envelopes
