"""MOD-2B-2 Zero-Downtime 6-Stage Vector Model Partition Switcher (SPEC-006 §4.3)."""

from __future__ import annotations

import inspect
import time
from datetime import UTC, datetime

from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.codecs.lsn import ZERO_LSN_HEX
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import ModelSwitchStage
from kanonrag.core.domain.models import (
    ChunkEmbeddingRecord,
    ChunkRecord,
    EntityRecord,
    FactRecord,
    GraphEmbeddingRecord,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import derive_entity_visibility
from kanonrag.storage.ports.interfaces import EventBusPort, RelationalStorePort
from kanonrag.synchronization.mod_2b_view_sync.vector_consumer import (
    DualVectorConsumer,
    format_entity_semantic_text,
    format_fact_semantic_text,
)
from kanonrag.synchronization.mod_2c_reconciler.reconciler import BucketReconciler


class VectorModelSwitcher:
    """Executes the 6-stage zero-downtime embedding model switch state machine."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        bus: EventBusPort,
        spi_client: ModelSPIClient,
        vector_consumer: DualVectorConsumer,
        reconciler: BucketReconciler,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._bus = bus
        self._spi = spi_client
        self._vec_consumer = vector_consumer
        self._reconciler = reconciler
        self.current_stage: ModelSwitchStage | None = None
        self.stage_history: list[ModelSwitchStage] = []

    def _transition(self, stage: ModelSwitchStage) -> None:
        self.current_stage = stage
        self.stage_history.append(stage)

    async def _backfill_chunk_page(
        self, new_model_id: str, chunks: list[ChunkRecord], now: datetime
    ) -> None:
        if not chunks:
            return
        c_vecs = await self._spi.embed_passages_offline(
            [c.contextualized_text for c in chunks], model_id=new_model_id
        )
        c_recs = [
            ChunkEmbeddingRecord(
                model_id=new_model_id,
                chunk_id=c.chunk_id,
                embedding=v,
                doc_category=c.doc_category,
                org_code=c.org_code,
                visibility_tier=c.visibility_tier,
                acl_roles=list(c.acl_roles),
                is_active=True,
                ver_tli=c.ver_tli,
                ver_lsn=c.ver_lsn,
                ver_seq=c.ver_seq,
                updated_at=now,
            )
            for c, v in zip(chunks, c_vecs, strict=True)
        ]
        await self._relational.upsert_chunk_embeddings(c_recs, force_overwrite=True)

    async def _backfill_entity_page(
        self, new_model_id: str, entities: list[EntityRecord], now: datetime
    ) -> None:
        if not entities:
            return
        e_sems = [
            format_entity_semantic_text(
                e.entity_type, e.canonical_name, e.normalized_aliases, e.risk_status
            )
            for e in entities
        ]
        e_vecs = await self._spi.embed_passages_offline(e_sems, model_id=new_model_id)
        docs_map = await self._relational.get_documents_map(
            [
                a.removeprefix("DOC_ID:")
                for e in entities
                for a in e.normalized_aliases
                if a.startswith("DOC_ID:")
            ]
        )
        facts_by_ent: dict[str, list[FactRecord]] = {}
        prov_ents = [e.entity_id for e in entities if e.entity_status == "PROVISIONAL"]
        if prov_ents:
            async with self._relational.transaction() as tx:
                for peid in prov_ents:
                    facts_by_ent[peid] = await tx.list_facts_for_entity(peid)

        e_recs: list[GraphEmbeddingRecord] = []
        for e, sem, vec in zip(entities, e_sems, e_vecs, strict=True):
            doc_vis = None
            for a in e.normalized_aliases:
                if a.startswith("DOC_ID:"):
                    d = docs_map.get(a.removeprefix("DOC_ID:"))
                    if d:
                        doc_vis = (d.visibility_tier, [d.org_code], list(d.acl_roles))
                        break
            vt, vorgs, vroles = derive_entity_visibility(
                e, facts_by_ent.get(e.entity_id, []), doc_visibility=doc_vis
            )
            e_recs.append(
                GraphEmbeddingRecord(
                    model_id=new_model_id,
                    target_type="ENTITY",
                    target_id=e.entity_id,
                    semantic_text=sem,
                    embedding=vec,
                    type_filter_code=e.entity_type,
                    visibility_tier=vt,
                    owner_org_codes=vorgs,
                    acl_roles=vroles,
                    is_active=True,
                    ver_tli=e.ver_tli,
                    ver_lsn=e.ver_lsn,
                    ver_seq=e.ver_seq,
                    updated_at=now,
                    entity_status=e.entity_status,
                )
            )
        await self._relational.upsert_graph_embeddings(e_recs, force_overwrite=True)

    async def _backfill_fact_page(
        self, new_model_id: str, facts: list[FactRecord], now: datetime
    ) -> None:
        if not facts:
            return
        ep_ids = sorted({f.subj_entity_id for f in facts} | {f.obj_entity_id for f in facts})
        ent_map = await self._relational.get_entities_by_ids(ep_ids, use_primary=False)
        f_sems = [
            format_fact_semantic_text(
                f.rel_type,
                f.rel_sub_type,
                ent_map[f.subj_entity_id].canonical_name
                if f.subj_entity_id in ent_map
                else f.subj_entity_id,
                ent_map[f.obj_entity_id].canonical_name
                if f.obj_entity_id in ent_map
                else f.obj_entity_id,
                f.rel_props,
                f.valid_from.isoformat(),
                f.valid_to.isoformat() if f.valid_to else None,
            )
            for f in facts
        ]
        f_vecs = await self._spi.embed_passages_offline(f_sems, model_id=new_model_id)
        f_recs = [
            GraphEmbeddingRecord(
                model_id=new_model_id,
                target_type="FACT",
                target_id=f.fact_id,
                semantic_text=sem,
                embedding=vec,
                type_filter_code=f.rel_type,
                visibility_tier=f.effective_visibility_tier,
                owner_org_codes=list(f.owner_org_codes),
                acl_roles=list(f.effective_acl_roles),
                is_active=True,
                ver_tli=f.ver_tli,
                ver_lsn=f.ver_lsn,
                ver_seq=f.ver_seq,
                updated_at=now,
            )
            for f, sem, vec in zip(facts, f_sems, f_vecs, strict=True)
        ]
        await self._relational.upsert_graph_embeddings(f_recs, force_overwrite=True)

    async def switch_to_model(
        self,
        new_model_id: str,
        *,
        drop_old_immediately: bool = False,
        backfill_page_size: int = 500,
    ) -> dict[str, object]:
        old_model_id = self._settings.active_embedding_model_id
        self.stage_history.clear()

        # Stage 1: CREATING
        self._transition(ModelSwitchStage.CREATING)
        await self._relational.ensure_embedding_model_partition(new_model_id)

        # Stage 2: SNAPSHOT_BACKFILL (cursor-paginated to prevent full-table OOM, #25)
        self._transition(ModelSwitchStage.SNAPSHOT_BACKFILL)
        snap_epoch_ms = int(time.time() * 1000)
        now = datetime.now(UTC)
        snap_lsn = ZERO_LSN_HEX

        iter_fn = getattr(self._relational, "iter_snapshot_batches_for_backfill", None)
        if callable(iter_fn):
            async for kind, batch_snap_lsn, page in iter_fn(page_size=backfill_page_size):
                snap_lsn = batch_snap_lsn
                if kind == "CHUNK":
                    await self._backfill_chunk_page(new_model_id, page, now)
                elif kind == "ENTITY":
                    await self._backfill_entity_page(new_model_id, page, now)
                elif kind == "FACT":
                    await self._backfill_fact_page(new_model_id, page, now)
        else:
            snap_lsn, chunks, entities, facts = await self._relational.list_snapshot_for_backfill()
            for i in range(0, len(chunks), backfill_page_size):
                await self._backfill_chunk_page(
                    new_model_id, chunks[i : i + backfill_page_size], now
                )
            for i in range(0, len(entities), backfill_page_size):
                await self._backfill_entity_page(
                    new_model_id, entities[i : i + backfill_page_size], now
                )
            for i in range(0, len(facts), backfill_page_size):
                await self._backfill_fact_page(
                    new_model_id, facts[i : i + backfill_page_size], now
                )

        # Stage 3: INDEX_BUILDING
        self._transition(ModelSwitchStage.INDEX_BUILDING)
        await self._relational.ensure_embedding_model_partition(new_model_id)

        # Stage 4: Enable dual-write BEFORE completing DELTA_CATCHUP (eliminating the catchup-to-dual-write
        # gap window; monotonic LSN guards prevent older catchup events from overwriting live dual-writes, #25)
        self._transition(ModelSwitchStage.DELTA_CATCHUP)
        was_registered = new_model_id in self._vec_consumer.write_model_ids
        self._vec_consumer.register_write_model(new_model_id)
        try:
            catchup_group = f"cg-vector-catchup-{new_model_id}"
            reset_sig = inspect.signature(self._bus.reset_consumer_group_to_lsn)
            if "snapshot_epoch_ms" in reset_sig.parameters:
                await self._bus.reset_consumer_group_to_lsn(
                    catchup_group, snap_lsn, snapshot_epoch_ms=snap_epoch_ms
                )  # type: ignore[call-arg]
            else:
                await self._bus.reset_consumer_group_to_lsn(catchup_group, snap_lsn)

            ack_fn = getattr(self._bus, "ack_cdc_partition", None)
            for pid in range(self._settings.sync_cdc_partitions):
                while True:
                    raw_batch = await self._bus.poll_cdc_partition(
                        catchup_group, pid, max_records=200
                    )
                    if not raw_batch:
                        break
                    delta_batch = [ev for ev in raw_batch if ev.lsn_hex >= snap_lsn]
                    if delta_batch:
                        await self._vec_consumer.process_batch_for_models(
                            delta_batch, [new_model_id]
                        )
                    if callable(ack_fn):
                        await ack_fn(catchup_group, pid)

            verified_buckets = await self._reconciler.verify_all_vector_buckets_match(
                model_id=new_model_id
            )
            if verified_buckets != self._settings.sync_reconcile_bucket_count:
                raise RuntimeError(
                    f"Vector model {new_model_id} failed 256-bucket verification ({verified_buckets}/256)"
                )
        except Exception:
            if not was_registered:
                self._vec_consumer.unregister_write_model(new_model_id)
            raise

        # Stage 5: ACTIVE_SERVING
        self._transition(ModelSwitchStage.ACTIVE_SERVING)
        self._settings.active_embedding_model_id = new_model_id

        # Stage 6: DETACHED_DROPPED (when observation window concludes or immediate drop requested)
        if drop_old_immediately and old_model_id != new_model_id:
            await self.detach_old_model(old_model_id)

        return {
            "old_model_id": old_model_id,
            "active_model_id": self._settings.active_embedding_model_id,
            "snapshot_lsn_hex": snap_lsn,
            "verified_buckets": verified_buckets,
            "stages": [s.value for s in self.stage_history],
        }

    async def detach_old_model(self, old_model_id: str) -> None:
        self._vec_consumer.unregister_write_model(old_model_id)
        await self._relational.drop_embedding_model_partition(old_model_id)
        self._transition(ModelSwitchStage.DETACHED_DROPPED)
