"""MOD-2C-1 Dual-Watermark Atomic Advancement & Redis Self-Healing Controller (SPEC-007 §2)."""

from __future__ import annotations

from kanonrag.core.config.settings import KanonSettings
from kanonrag.storage.ports.interfaces import StateCachePort, WatermarkAdvanceResult


class WatermarkController:
    """Tracks per-partition consumer epochs and advances `graph_lsn` / `doc_lsn` via Lua."""

    def __init__(self, settings: KanonSettings, cache: StateCachePort) -> None:
        self._settings = settings
        self._cache = cache
        self._assigned_epochs: dict[str, dict[int, int]] = {"graph": {}, "doc": {}}

    async def on_partitions_assigned(self, domain: str, partition_ids: list[int]) -> None:
        for pid in partition_ids:
            ep = await self._cache.register_partition_epoch(domain, pid)
            self._assigned_epochs[domain][pid] = ep

    async def report_partition_lsn(
        self, domain: str, partition_id: int, new_lsn_hex: str
    ) -> WatermarkAdvanceResult:
        if partition_id not in self._assigned_epochs[domain]:
            ep = await self._cache.register_partition_epoch(domain, partition_id)
            self._assigned_epochs[domain][partition_id] = ep

        worker_epoch = self._assigned_epochs[domain][partition_id]
        res = await self._cache.advance_watermark(
            domain=domain,
            partition_id=partition_id,
            worker_epoch=worker_epoch,
            new_lsn_hex=new_lsn_hex,
            total_partitions=self._settings.sync_cdc_partitions,
        )

        # Redis restart self-healing (#15): ONLY re-register when Redis genuinely lost volatile memory
        # (`cur_epoch == 0` AND `cur_global == 0`). If `cur_epoch > worker_epoch` (zombie worker deposed
        # during rebalance, even while `cur_global == 0` during cold start), NEVER self-heal or steal epoch!
        if res.status == "STALE_EPOCH":
            get_ep_fn = getattr(self._cache, "get_partition_epoch", None)
            cur_epoch = (
                await get_ep_fn(domain, partition_id) if callable(get_ep_fn) else -1
            )
            g_lsn, d_lsn = await self._cache.get_dual_watermarks()
            cur_global = g_lsn if domain == "graph" else d_lsn
            if cur_epoch == 0 and cur_global == "0000000000000000000000000":
                ep = await self._cache.register_partition_epoch(domain, partition_id)
                self._assigned_epochs[domain][partition_id] = ep
                res = await self._cache.advance_watermark(
                    domain=domain,
                    partition_id=partition_id,
                    worker_epoch=ep,
                    new_lsn_hex=new_lsn_hex,
                    total_partitions=self._settings.sync_cdc_partitions,
                )
        return res
