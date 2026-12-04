"""MOD-2B-1 Graph Topology & Topic Community Consumer (`cg-graph-comm-v1` / SPEC-006 §2~3)."""

from __future__ import annotations

from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import CdcEventType
from kanonrag.core.domain.models import CdcEventEnvelope
from kanonrag.storage.ports.interfaces import EventBusPort, GraphStorePort, RelationalStorePort
from kanonrag.synchronization.mod_2b_view_sync.community_builder import TopicCommunityBuilder
from kanonrag.synchronization.mod_2c_reconciler.watermark import WatermarkController

CONSUMER_GROUP_GRAPH = "cg-graph-comm-v1"


class GraphAndCommunityConsumer:
    """Consumes ordered CDC partitions, updates dual-layer graph & communities, advances `graph_lsn`."""

    def __init__(
        self,
        settings: KanonSettings,
        bus: EventBusPort,
        graph: GraphStorePort,
        community_builder: TopicCommunityBuilder,
        watermarks: WatermarkController,
        relational: RelationalStorePort | None = None,
    ) -> None:
        self._settings = settings
        self._bus = bus
        self._graph = graph
        self._comm = community_builder
        self._watermarks = watermarks
        self._relational: RelationalStorePort | None = relational or getattr(
            community_builder, "_relational", None
        )

    async def _sync_graph_known_rel_types(self) -> None:
        if self._relational is None:
            return
        reg_fn = getattr(self._graph, "register_known_rel_types", None)
        if not callable(reg_fn):
            return
        list_all_fn = getattr(self._relational, "list_all_ontology_rel_types", None)
        if callable(list_all_fn):
            reg_fn(await list_all_fn())
            return
        list_act_fn = getattr(self._relational, "list_active_ontology_rules", None)
        if callable(list_act_fn):
            reg_fn((await list_act_fn()).keys())

    async def handle_event(self, envelope: CdcEventEnvelope) -> None:
        ev_type = envelope.event_type
        payload = envelope.payload
        force = envelope.force_idempotent_overwrite

        if ev_type == CdcEventType.RECONCILE_REPAIR.value:
            inner_type = payload["inner_event_type"]
            inner_payload = payload["inner_payload"]
            inner_env = CdcEventEnvelope(
                event_id=envelope.event_id,
                event_type=inner_type,
                routing_key=envelope.routing_key,
                ver_tli=envelope.ver_tli,
                ver_lsn=envelope.ver_lsn,
                ver_seq=envelope.ver_seq,
                lsn_hex=envelope.lsn_hex,
                force_idempotent_overwrite=force,
                emitted_at_ms=envelope.emitted_at_ms,
                payload=inner_payload,
                partition_id=envelope.partition_id,
            )
            await self.handle_event(inner_env)
            return

        if ev_type == CdcEventType.HEARTBEAT.value or ev_type == CdcEventType.DOC_UPSERT.value:
            return

        if ev_type == CdcEventType.ENTITY_UPSERT.value:
            await self._graph.apply_entity_upsert(payload, envelope.lsn_hex, force_overwrite=force)
        elif ev_type == CdcEventType.FACT_UPSERT.value:
            await self._sync_graph_known_rel_types()
            if payload.get("valid_to") is None and not payload.get("is_masked", False):
                await self._graph.apply_fact_upsert(
                    payload, envelope.lsn_hex, force_overwrite=force
                )
            else:
                await self._graph.apply_fact_archive(
                    payload, envelope.lsn_hex, force_overwrite=force
                )
        elif ev_type == CdcEventType.FACT_ARCHIVE.value:
            await self._sync_graph_known_rel_types()
            await self._graph.apply_fact_archive(payload, envelope.lsn_hex, force_overwrite=force)
        elif ev_type == CdcEventType.CHUNK_UPSERT.value:
            if payload.get("scalar_only_change", False):
                await self._comm.handle_chunk_scalar_update(payload, envelope.lsn_hex)
            else:
                await self._comm.mount_chunk_incremental(payload, envelope.lsn_hex)
        elif ev_type == CdcEventType.CHUNK_DEACTIVATE.value:
            await self._comm.deactivate_chunk(payload["chunk_id"])

    async def poll_all_partitions_once(self, max_per_partition: int = 200) -> int:
        processed = 0
        for pid in range(self._settings.sync_cdc_partitions):
            batch = await self._bus.poll_cdc_partition(
                CONSUMER_GROUP_GRAPH, pid, max_records=max_per_partition
            )
            if not batch:
                continue
            last_lsn: str | None = None
            for env in batch:
                await self.handle_event(env)
                last_lsn = env.lsn_hex
                processed += 1
            if last_lsn is not None:
                await self._watermarks.report_partition_lsn("graph", pid, last_lsn)
            ack_fn = getattr(self._bus, "ack_cdc_partition", None)
            if callable(ack_fn):
                await ack_fn(CONSUMER_GROUP_GRAPH, pid)
        return processed
