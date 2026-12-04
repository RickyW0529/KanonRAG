"""MOD-2A Change Capture Adapters (PG16 Logical Slot, Outbox Gap-Barrier Scanner & Standalone)."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from typing import Any

import asyncpg

from kanonrag.core.codecs.lsn import ZERO_LSN_HEX, encode_lsn_hex, int_to_pg_lsn
from kanonrag.core.domain.models import CdcEventEnvelope
from kanonrag.storage.ports.interfaces import StateCachePort

_SLOT_LEADER_LOCK_KEY = 90481001
_OUTBOX_LEADER_LOCK_KEY = 90481002


class OutboxGapBarrierScanner:
    """Scans `kb_outbox_events` in `(commit_scn, tx_op_seq)` order with 3000ms gap wait barrier (SPEC-005 §2.2)."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        gap_timeout_ms: int = 3000,
        *,
        state_cache: StateCachePort | None = None,
        scanner_id: str = "default",
    ) -> None:
        self._pool = pool
        self._gap_timeout_ms = gap_timeout_ms
        self._cache = state_cache
        self._scanner_id = scanner_id
        self.last_scn: int = 0
        self.last_seq: int = 0
        self._cursor_loaded: bool = False
        self._pending_positions: list[tuple[int, int, str]] = []
        self._gap_first_seen_ms: dict[int, int] = {}
        self._persistent_mode: bool = False
        self._leader_stack: AsyncExitStack | None = None
        self._leader_conn: asyncpg.Connection | None = None
        self._cycle_stack: AsyncExitStack | None = None
        self._cycle_conn: asyncpg.Connection | None = None
        self._last_lock_acquired: bool = False
        self._has_polled_since_leader: bool = False
        self._blocked_by_gap: bool = False
        self._hit_batch_limit: bool = False
        self.safe_dispatched_lsn_hex: str = ZERO_LSN_HEX

    @property
    def is_leader(self) -> bool:
        if self._persistent_mode:
            return self._leader_conn is not None
        return self._leader_conn is not None or self._cycle_conn is not None or self._last_lock_acquired

    @property
    def is_drained(self) -> bool:
        return (
            self.is_leader
            and self._has_polled_since_leader
            and not self._blocked_by_gap
            and not self._hit_batch_limit
            and len(self._pending_positions) == 0
        )

    async def start_leader_session(self) -> bool:
        self._persistent_mode = True
        if self._leader_conn is not None:
            is_closed = getattr(self._leader_conn, "is_closed", None)
            if callable(is_closed) and is_closed():
                await self._drop_broken_leader_session()
            else:
                self._last_lock_acquired = True
                return True
        stack = AsyncExitStack()
        conn = await stack.enter_async_context(self._pool.acquire())
        try:
            locked = await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", _OUTBOX_LEADER_LOCK_KEY
            )
        except Exception:
            await stack.aclose()
            raise
        if locked is False:
            await stack.aclose()
            self._last_lock_acquired = False
            return False
        self._leader_stack = stack
        self._leader_conn = conn
        self._last_lock_acquired = True
        self._has_polled_since_leader = False
        # Reload committed cursor whenever leadership is newly acquired (#11/#24)
        self._cursor_loaded = False
        return True

    async def enter_dispatch_cycle(self) -> bool:
        """Hold session advisory lock across `poll_ordered_batch -> Kafka publish -> ack_dispatched`."""
        if self._persistent_mode or self._leader_conn is not None:
            return await self.start_leader_session()
        if self._cycle_conn is not None:
            return True
        stack = AsyncExitStack()
        conn = await stack.enter_async_context(self._pool.acquire())
        try:
            locked = await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", _OUTBOX_LEADER_LOCK_KEY
            )
        except Exception:
            await stack.aclose()
            raise
        if locked is False:
            await stack.aclose()
            self._last_lock_acquired = False
            return False
        self._cycle_stack = stack
        self._cycle_conn = conn
        self._last_lock_acquired = True
        self._cursor_loaded = False
        return True

    async def exit_dispatch_cycle(self) -> None:
        if self._cycle_conn is not None and self._cycle_stack is not None:
            with suppress(Exception):
                await self._cycle_conn.execute(
                    "SELECT pg_advisory_unlock($1)", _OUTBOX_LEADER_LOCK_KEY
                )
            await self._cycle_stack.aclose()
        self._cycle_conn = None
        self._cycle_stack = None

    async def _drop_broken_leader_session(self) -> None:
        await self.exit_dispatch_cycle()
        stack = self._leader_stack
        self._leader_conn = None
        self._leader_stack = None
        self._last_lock_acquired = False
        self._has_polled_since_leader = False
        self._cursor_loaded = False
        self._pending_positions = []
        if stack is not None:
            with suppress(Exception):
                await stack.aclose()

    async def close(self) -> None:
        await self.exit_dispatch_cycle()
        if self._leader_conn is not None and self._leader_stack is not None:
            with suppress(Exception):
                await self._leader_conn.execute(
                    "SELECT pg_advisory_unlock($1)", _OUTBOX_LEADER_LOCK_KEY
                )
            await self._leader_stack.aclose()
        self._leader_conn = None
        self._leader_stack = None
        self._persistent_mode = False
        self._last_lock_acquired = False
        self._has_polled_since_leader = False
        self._pending_positions = []

    @asynccontextmanager
    async def _borrow_conn(self):
        if self._persistent_mode:
            ok = await self.start_leader_session()
            yield self._leader_conn if ok else None
            return
        if self._leader_conn is not None:
            yield self._leader_conn
            return
        if self._cycle_conn is not None:
            yield self._cycle_conn
            return
        async with self._pool.acquire() as conn:
            locked = await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", _OUTBOX_LEADER_LOCK_KEY
            )
            if locked is False:
                self._last_lock_acquired = False
                yield None
                return
            self._last_lock_acquired = True
            self._cursor_loaded = False
            try:
                yield conn
            finally:
                with suppress(Exception):
                    await conn.execute(
                        "SELECT pg_advisory_unlock($1)", _OUTBOX_LEADER_LOCK_KEY
                    )

    async def _ensure_cursor_loaded(self, conn: asyncpg.Connection) -> None:
        if self._cursor_loaded:
            return
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_outbox_consumer_cursor (
                scanner_id VARCHAR(64) NOT NULL PRIMARY KEY,
                last_scn   BIGINT      NOT NULL,
                last_seq   INT         NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        db_pos = (0, 0)
        row = await conn.fetchrow(
            "SELECT last_scn, last_seq FROM kb_outbox_consumer_cursor WHERE scanner_id = $1",
            self._scanner_id,
        )
        if row is not None and "last_scn" in row:
            db_pos = (int(row["last_scn"]), int(row["last_seq"]))
        cache_pos = (0, 0)
        if self._cache is not None:
            get_fn = getattr(self._cache, "get_outbox_cursor", None)
            if callable(get_fn):
                cache_pos = await get_fn()
        best_scn, best_seq = max((self.last_scn, self.last_seq), db_pos, cache_pos)
        self.last_scn = best_scn
        self.last_seq = best_seq
        if self.last_scn > 0:
            restored_hex = encode_lsn_hex(
                1, int_to_pg_lsn(self.last_scn), max(0, self.last_seq)
            )
            self.safe_dispatched_lsn_hex = max(self.safe_dispatched_lsn_hex, restored_hex)
        self._cursor_loaded = True

    async def poll_ordered_batch(self, limit: int = 1000) -> list[CdcEventEnvelope]:
        self._pending_positions = []
        self._blocked_by_gap = False
        self._hit_batch_limit = False

        try:
            async with self._borrow_conn() as conn:
                if conn is None:
                    return []
                await self._ensure_cursor_loaded(conn)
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
                    self._has_polled_since_leader = True
                    return []

                self._hit_batch_limit = len(rows) >= limit
                accepted: list[CdcEventEnvelope] = []
                positions: list[tuple[int, int, str]] = []
                expected_next_scn = (
                    self.last_scn + 1 if self.last_scn > 0 else int(rows[0]["commit_scn"])
                )
                now_ms = int(time.time() * 1000)

                for r in rows:
                    scn = int(r["commit_scn"])
                    seq = int(r["tx_op_seq"])
                    if scn > expected_next_scn:
                        has_older_tx = await conn.fetchval(
                            """
                            SELECT 1 FROM pg_stat_activity
                            WHERE state = 'active'
                              AND backend_xid IS NOT NULL
                              AND pid <> pg_backend_pid()
                            LIMIT 1
                            """
                        )
                        blocked_by_gap = False
                        for gap_scn in range(expected_next_scn, scn):
                            seen_at = self._gap_first_seen_ms.setdefault(gap_scn, now_ms)
                            if (now_ms - seen_at) < self._gap_timeout_ms and has_older_tx:
                                blocked_by_gap = True
                                break
                            self._gap_first_seen_ms.pop(gap_scn, None)
                        if blocked_by_gap:
                            self._blocked_by_gap = True
                            await asyncio.sleep(0.010)
                            break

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
                    positions.append((scn, seq, env.lsn_hex))

                self._pending_positions = positions
                self._has_polled_since_leader = True
                return accepted
        except Exception:
            await self._drop_broken_leader_session()
            raise

    async def ack_dispatched(self, count: int) -> None:
        """Advance & persist `(last_scn, last_seq)` ONLY up to `count` Kafka-acknowledged events (#24)."""
        if count <= 0 or not self._pending_positions:
            return
        idx = min(count, len(self._pending_positions)) - 1
        scn, seq, lsn_hex = self._pending_positions[idx]
        if (scn, seq) <= (self.last_scn, self.last_seq):
            self._pending_positions = self._pending_positions[idx + 1 :]
            return
        try:
            async with self._borrow_conn() as conn:
                if conn is None:
                    return
                await conn.execute(
                    """
                    INSERT INTO kb_outbox_consumer_cursor (scanner_id, last_scn, last_seq, updated_at)
                    VALUES ($1, $2, $3, now())
                    ON CONFLICT (scanner_id) DO UPDATE SET
                        last_scn = EXCLUDED.last_scn,
                        last_seq = EXCLUDED.last_seq,
                        updated_at = now()
                    """,
                    self._scanner_id,
                    scn,
                    seq,
                )
        except Exception:
            await self._drop_broken_leader_session()
            raise
        self._pending_positions = self._pending_positions[idx + 1 :]
        self.last_scn = scn
        self.last_seq = seq
        self.safe_dispatched_lsn_hex = max(self.safe_dispatched_lsn_hex, lsn_hex)
        if self._cache is not None:
            set_fn = getattr(self._cache, "set_outbox_cursor", None)
            if callable(set_fn):
                await set_fn(self.last_scn, self.last_seq)


class PostgresLogicalSlotScanner:
    """Consumes committed `kb_cdc` logical WAL messages via peek + post-Kafka slot advance (#11 / SPEC-005 §2.1)."""

    def __init__(self, pool: asyncpg.Pool, slot_name: str = "kanonrag_cdc_slot") -> None:
        self._pool = pool
        self._slot_name = slot_name
        self._slot_initialized = False
        self._pending_lsns: list[tuple[str, str]] = []
        self._trailing_non_cdc_lsn: str | None = None
        self._persistent_mode: bool = False
        self._leader_stack: AsyncExitStack | None = None
        self._leader_conn: asyncpg.Connection | None = None
        self._cycle_stack: AsyncExitStack | None = None
        self._cycle_conn: asyncpg.Connection | None = None
        self._last_lock_acquired: bool = False
        self._has_polled_since_leader: bool = False
        self._hit_batch_limit: bool = False
        self.safe_dispatched_lsn_hex: str = ZERO_LSN_HEX

    @property
    def is_leader(self) -> bool:
        if self._persistent_mode:
            return self._leader_conn is not None
        return self._leader_conn is not None or self._cycle_conn is not None or self._last_lock_acquired

    @property
    def is_drained(self) -> bool:
        return (
            self.is_leader
            and self._has_polled_since_leader
            and not self._hit_batch_limit
            and len(self._pending_lsns) == 0
        )

    async def start_leader_session(self) -> bool:
        """Acquire persistent session-level PG advisory lock to guarantee single-active slot consumption."""
        self._persistent_mode = True
        if self._leader_conn is not None:
            is_closed = getattr(self._leader_conn, "is_closed", None)
            if callable(is_closed) and is_closed():
                await self._drop_broken_leader_session()
            else:
                self._last_lock_acquired = True
                return True
        stack = AsyncExitStack()
        conn = await stack.enter_async_context(self._pool.acquire())
        try:
            locked = await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", _SLOT_LEADER_LOCK_KEY
            )
        except Exception:
            await stack.aclose()
            raise
        if locked is False:
            await stack.aclose()
            self._last_lock_acquired = False
            return False
        self._leader_stack = stack
        self._leader_conn = conn
        self._last_lock_acquired = True
        self._has_polled_since_leader = False
        return True

    async def enter_dispatch_cycle(self) -> bool:
        if self._persistent_mode or self._leader_conn is not None:
            return await self.start_leader_session()
        if self._cycle_conn is not None:
            return True
        stack = AsyncExitStack()
        conn = await stack.enter_async_context(self._pool.acquire())
        try:
            locked = await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", _SLOT_LEADER_LOCK_KEY
            )
        except Exception:
            await stack.aclose()
            raise
        if locked is False:
            await stack.aclose()
            self._last_lock_acquired = False
            return False
        self._cycle_stack = stack
        self._cycle_conn = conn
        self._last_lock_acquired = True
        return True

    async def exit_dispatch_cycle(self) -> None:
        if self._cycle_conn is not None and self._cycle_stack is not None:
            with suppress(Exception):
                await self._cycle_conn.execute(
                    "SELECT pg_advisory_unlock($1)", _SLOT_LEADER_LOCK_KEY
                )
            await self._cycle_stack.aclose()
        self._cycle_conn = None
        self._cycle_stack = None

    async def _drop_broken_leader_session(self) -> None:
        await self.exit_dispatch_cycle()
        stack = self._leader_stack
        self._leader_conn = None
        self._leader_stack = None
        self._last_lock_acquired = False
        self._has_polled_since_leader = False
        self._pending_lsns = []
        if stack is not None:
            with suppress(Exception):
                await stack.aclose()

    async def close(self) -> None:
        await self.exit_dispatch_cycle()
        if self._leader_conn is not None and self._leader_stack is not None:
            with suppress(Exception):
                await self._leader_conn.execute(
                    "SELECT pg_advisory_unlock($1)", _SLOT_LEADER_LOCK_KEY
                )
            await self._leader_stack.aclose()
        self._leader_conn = None
        self._leader_stack = None
        self._persistent_mode = False
        self._last_lock_acquired = False
        self._has_polled_since_leader = False
        self._pending_lsns = []

    @asynccontextmanager
    async def _borrow_conn(self):
        if self._persistent_mode:
            ok = await self.start_leader_session()
            yield self._leader_conn if ok else None
            return
        if self._leader_conn is not None:
            yield self._leader_conn
            return
        if self._cycle_conn is not None:
            yield self._cycle_conn
            return
        async with self._pool.acquire() as conn:
            locked = await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", _SLOT_LEADER_LOCK_KEY
            )
            if locked is False:
                self._last_lock_acquired = False
                yield None
                return
            self._last_lock_acquired = True
            try:
                yield conn
            finally:
                with suppress(Exception):
                    await conn.execute(
                        "SELECT pg_advisory_unlock($1)", _SLOT_LEADER_LOCK_KEY
                    )

    async def _ensure_slot_on_conn(self, conn: asyncpg.Connection) -> None:
        if self._slot_initialized:
            return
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

    async def ensure_slot(self) -> None:
        if self._slot_initialized:
            return
        async with self._borrow_conn() as conn:
            if conn is not None:
                await self._ensure_slot_on_conn(conn)

    async def _sync_slot_confirmed_lsn(self, conn: asyncpg.Connection) -> None:
        with suppress(Exception):
            srows = await conn.fetch(
                """
                SELECT (SELECT timeline_id FROM pg_control_checkpoint()) AS tli,
                       confirmed_flush_lsn::text AS lsn
                FROM pg_replication_slots
                WHERE slot_name = $1
                """,
                self._slot_name,
            )
            if srows and srows[0].get("lsn"):
                tli = int(srows[0].get("tli") or 1)
                c_hex = encode_lsn_hex(tli, str(srows[0]["lsn"]), 0)
                self.safe_dispatched_lsn_hex = max(self.safe_dispatched_lsn_hex, c_hex)

    async def poll_ordered_batch(self, limit: int = 1000) -> list[CdcEventEnvelope]:
        self._pending_lsns = []
        self._trailing_non_cdc_lsn = None
        self._hit_batch_limit = False

        try:
            async with self._borrow_conn() as conn:
                if conn is None:
                    return []
                await self._ensure_slot_on_conn(conn)
                rows = await conn.fetch(
                    "SELECT lsn::text AS lsn, data FROM pg_logical_slot_peek_changes($1, NULL, $2)",
                    self._slot_name,
                    limit,
                )
                if not rows:
                    if self.safe_dispatched_lsn_hex == ZERO_LSN_HEX:
                        await self._sync_slot_confirmed_lsn(conn)
                    self._has_polled_since_leader = True
                    return []

                self._hit_batch_limit = len(rows) >= limit
                now_ms = int(time.time() * 1000)
                envelopes: list[CdcEventEnvelope] = []
                pending_lsns: list[tuple[str, str]] = []
                last_row_lsn = str(rows[-1]["lsn"])

                for r in rows:
                    row_lsn = str(r["lsn"])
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
                    envelopes.append(env)
                    pending_lsns.append((row_lsn, env.lsn_hex))

                if not envelopes:
                    await conn.execute(
                        "SELECT pg_replication_slot_advance($1, $2::pg_lsn)",
                        self._slot_name,
                        last_row_lsn,
                    )
                    if not self._hit_batch_limit:
                        await self._sync_slot_confirmed_lsn(conn)
                    self._has_polled_since_leader = True
                    return []

                pending_lsns[-1] = (last_row_lsn, pending_lsns[-1][1])
                self._pending_lsns = pending_lsns
                self._has_polled_since_leader = True
                return envelopes
        except Exception:
            await self._drop_broken_leader_session()
            raise

    async def ack_dispatched(self, count: int) -> None:
        """Advance logical replication slot ONLY up to the `count`-th Kafka-published event (#11)."""
        if count <= 0 or not self._pending_lsns:
            return
        idx = min(count, len(self._pending_lsns)) - 1
        ack_lsn, ack_lsn_hex = self._pending_lsns[idx]
        self._pending_lsns = self._pending_lsns[idx + 1 :]
        self.safe_dispatched_lsn_hex = max(self.safe_dispatched_lsn_hex, ack_lsn_hex)
        try:
            async with self._borrow_conn() as conn:
                if conn is not None:
                    await conn.execute(
                        "SELECT pg_replication_slot_advance($1, $2::pg_lsn)",
                        self._slot_name,
                        ack_lsn,
                    )
        except Exception:
            await self._drop_broken_leader_session()
            raise
