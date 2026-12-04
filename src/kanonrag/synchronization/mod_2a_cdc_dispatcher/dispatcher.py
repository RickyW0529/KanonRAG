"""MOD-2A Ordered 64-Partition CDC Dispatcher & 200ms Idle Heartbeat Generator (SPEC-005 §3~4)."""

from __future__ import annotations

import time
from typing import Protocol

from kanonrag.core.codecs.ids import compute_cdc_partition
from kanonrag.core.codecs.lsn import ZERO_LSN_HEX
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import CdcEventType
from kanonrag.core.domain.models import CdcEventEnvelope
from kanonrag.storage.ports.interfaces import EventBusPort, RelationalStorePort


class CdcBatchScannerPort(Protocol):
    async def poll_ordered_batch(self, limit: int = 1000) -> list[CdcEventEnvelope]: ...
    async def ack_dispatched(self, count: int) -> None: ...


class Mod2ACdcDispatcher:
    """Routes captured CDC events to 64 fixed partitions and emits 200ms idle heartbeats."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        bus: EventBusPort,
        outbox_scanner: CdcBatchScannerPort | None = None,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._bus = bus
        self._outbox_scanner = outbox_scanner
        self._num_partitions = settings.sync_cdc_partitions
        self.last_sent_at_ms: list[int] = [0] * self._num_partitions
        self.latest_captured_lsn_hex: str = ZERO_LSN_HEX

    def attach_outbox_scanner(self, scanner: CdcBatchScannerPort) -> None:
        self._outbox_scanner = scanner

    def max_consumed_outbox_scn(self) -> int | None:
        if self._outbox_scanner is None:
            return None
        val = getattr(self._outbox_scanner, "last_scn", None)
        if not isinstance(val, int) or val <= 0:
            return None
        pending = getattr(self._outbox_scanner, "_pending_positions", None)
        if pending and isinstance(pending, list) and int(pending[0][0]) <= val:
            return max(0, int(pending[0][0]) - 1)
        if bool(getattr(self._outbox_scanner, "_hit_batch_limit", False)):
            return max(0, int(val) - 1)
        return int(val)

    async def dispatch_envelope(self, envelope: CdcEventEnvelope) -> int:
        if envelope.event_type == CdcEventType.HEARTBEAT.value and envelope.partition_id is not None:
            pid = envelope.partition_id
        else:
            pid = compute_cdc_partition(envelope.routing_key, self._num_partitions)
        await self._bus.publish_cdc_event(pid, envelope)
        self.last_sent_at_ms[pid] = int(time.time() * 1000)
        self.latest_captured_lsn_hex = max(self.latest_captured_lsn_hex, envelope.lsn_hex)
        return pid

    async def drain_standalone_outbox(self) -> int:
        """Drain committed transactional CDC events in standalone mode and align idle partitions."""
        drain_fn = getattr(self._relational, "drain_committed_cdc", None)
        dispatched = 0
        if callable(drain_fn):
            events: list[CdcEventEnvelope] = drain_fn(1000)
            for ev in events:
                await self.dispatch_envelope(ev)
                dispatched += 1
        flush_lsn = self._relational.current_flush_lsn_hex()
        self.latest_captured_lsn_hex = max(self.latest_captured_lsn_hex, flush_lsn)
        return dispatched

    async def poll_and_dispatch_once(self, limit: int = 1000) -> int:
        """Poll CDC scanner (production) or in-memory outbox (standalone) and ack ONLY published events (#11/#24)."""
        if self._outbox_scanner is not None:
            enter_fn = getattr(self._outbox_scanner, "enter_dispatch_cycle", None)
            exit_fn = getattr(self._outbox_scanner, "exit_dispatch_cycle", None)
            if callable(enter_fn):
                acquired = await enter_fn()
                if not acquired:
                    return 0
            dispatched = 0
            ack_fn = getattr(self._outbox_scanner, "ack_dispatched", None)
            try:
                events = await self._outbox_scanner.poll_ordered_batch(limit=limit)
                try:
                    for ev in events:
                        await self.dispatch_envelope(ev)
                        dispatched += 1
                finally:
                    if dispatched > 0 and callable(ack_fn):
                        await ack_fn(dispatched)
            finally:
                if callable(exit_fn):
                    await exit_fn()
            safe_lsn = getattr(self._outbox_scanner, "safe_dispatched_lsn_hex", None)
            if isinstance(safe_lsn, str) and safe_lsn != ZERO_LSN_HEX:
                self.latest_captured_lsn_hex = max(self.latest_captured_lsn_hex, safe_lsn)
            return dispatched
        return await self.drain_standalone_outbox()

    async def emit_idle_heartbeats(self, force_all: bool = False) -> int:
        """Inject HEARTBEAT on partitions idle >= `sync_idle_partition_heartbeat_ms` (200ms)."""
        if self._outbox_scanner is not None:
            is_leader = getattr(self._outbox_scanner, "is_leader", True)
            is_drained = getattr(self._outbox_scanner, "is_drained", True)
            if not is_leader or not is_drained:
                return 0
            safe_lsn = getattr(self._outbox_scanner, "safe_dispatched_lsn_hex", None)
            hb_lsn = (
                safe_lsn
                if isinstance(safe_lsn, str)
                else self.latest_captured_lsn_hex
            )
            if hb_lsn != ZERO_LSN_HEX:
                self.latest_captured_lsn_hex = max(self.latest_captured_lsn_hex, hb_lsn)
        else:
            flush_lsn = self._relational.current_flush_lsn_hex()
            hb_lsn = max(self.latest_captured_lsn_hex, flush_lsn)
            self.latest_captured_lsn_hex = hb_lsn

        if hb_lsn == ZERO_LSN_HEX:
            return 0

        now_ms = int(time.time() * 1000)
        threshold = self._settings.sync_idle_partition_heartbeat_ms
        comp_tli = int(hb_lsn[0:4], 16)
        sent = 0
        for p in range(self._num_partitions):
            if force_all or (now_ms - self.last_sent_at_ms[p] >= threshold):
                hb = CdcEventEnvelope(
                    event_id=f"hb_{p}_{hb_lsn}",
                    event_type=CdcEventType.HEARTBEAT.value,
                    routing_key=str(p),
                    ver_tli=comp_tli,
                    ver_lsn="0/0",
                    ver_seq=0,
                    lsn_hex=hb_lsn,
                    force_idempotent_overwrite=False,
                    emitted_at_ms=now_ms,
                    payload={},
                    partition_id=p,
                )
                await self._bus.publish_cdc_event(p, hb)
                self.last_sent_at_ms[p] = now_ms
                sent += 1
        return sent
