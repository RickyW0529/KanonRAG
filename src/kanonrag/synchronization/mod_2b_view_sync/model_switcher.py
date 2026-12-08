"""MOD-2B-2 Zero-Downtime 6-Stage Vector Model Partition Switcher (SPEC-006 §4.3)."""

from __future__ import annotations

import inspect
import time
from datetime import UTC, datetime
from typing import Any

from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.codecs.ids import extract_policy_doc_ids, has_unindexed_policy_lineage
from kanonrag.core.codecs.lsn import ZERO_LSN_HEX
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import EntityType, ModelSwitchStage
from kanonrag.core.domain.models import (
    ChunkEmbeddingRecord,
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    FactRecord,
    GraphEmbeddingRecord,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    compute_policy_entity_visibility_and_mask,
    derive_entity_visibility,
    populate_missing_marker_facts_for_entities_ro,
    resolve_primary_owner_orgs_for_entity,
)
from kanonrag.storage.ports.interfaces import EventBusPort, RelationalStorePort
from kanonrag.synchronization.mod_2b_view_sync.vector_consumer import (
    DualVectorConsumer,
    desensitize_entity_for_semantic_index,
    desensitize_fact_for_semantic_index,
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
        self,
        new_model_id: str,
        entities: list[EntityRecord],
        now: datetime,
        *,
        aux: dict[str, Any] | None = None,
    ) -> None:
        if not entities:
            return
        if aux is not None and "docs_map" in aux:
            docs_map: dict[str, DocumentRecord] = aux["docs_map"]
        else:
            docs_map = await self._relational.get_documents_map(
                [
                    did
                    for e in entities
                    for did in extract_policy_doc_ids(e.normalized_aliases)
                ],
                use_primary=True,
            )

        if aux is not None and "facts_by_ent" in aux:
            facts_by_ent: dict[str, list[FactRecord]] = dict(aux["facts_by_ent"])
            missing_fact_ents = [
                e.entity_id
                for e in entities
                if (
                    e.entity_status == "PROVISIONAL"
                    or has_unindexed_policy_lineage(
                        e.entity_type, e.normalized_aliases, docs_map
                    )
                )
                and e.entity_id not in facts_by_ent
            ]
            if missing_fact_ents:
                miss_set = set(missing_fact_ents)
                for eid in missing_fact_ents:
                    facts_by_ent.setdefault(eid, [])
                for pf in await self._relational.list_facts_for_entities_ro(
                    missing_fact_ents, use_primary=True
                ):
                    if pf.subj_entity_id in miss_set:
                        facts_by_ent.setdefault(pf.subj_entity_id, []).append(pf)
                    if pf.obj_entity_id in miss_set and pf.obj_entity_id != pf.subj_entity_id:
                        facts_by_ent.setdefault(pf.obj_entity_id, []).append(pf)
        else:
            facts_by_ent = {}
            need_fact_ents = [
                e.entity_id
                for e in entities
                if e.entity_status == "PROVISIONAL"
                or e.entity_type in ("PolicyDoc", "Clause")
            ]
            if need_fact_ents:
                need_set = set(need_fact_ents)
                ro_facts = await self._relational.list_facts_for_entities_ro(
                    need_fact_ents, use_primary=True
                )
                for pf in ro_facts:
                    if pf.subj_entity_id in need_set:
                        facts_by_ent.setdefault(pf.subj_entity_id, []).append(pf)
                    if pf.obj_entity_id in need_set and pf.obj_entity_id != pf.subj_entity_id:
                        facts_by_ent.setdefault(pf.obj_entity_id, []).append(pf)
        await populate_missing_marker_facts_for_entities_ro(
            self._relational,
            entities,
            facts_by_ent,
            use_primary=True,
        )

        resolved_meta: list[tuple[str, list[str], list[str], str]] = []
        e_sems: list[str] = []
        for e in entities:
            if e.entity_type in ("PolicyDoc", "Clause"):
                (vt, vorgs, vroles), masked_title = compute_policy_entity_visibility_and_mask(
                    e, docs_map, facts_by_ent.get(e.entity_id, [])
                )
            else:
                masked_title = None
                ef_list = facts_by_ent.get(e.entity_id, [])
                e_owners, _ = resolve_primary_owner_orgs_for_entity(e, docs_map, ef_list)
                vt, vorgs, vroles = derive_entity_visibility(
                    e, ef_list, doc_visibility=None, owner_orgs=e_owners
                )
            safe_cname, safe_aliases = desensitize_entity_for_semantic_index(
                entity_id=e.entity_id,
                entity_type=e.entity_type,
                canonical_name=e.canonical_name,
                normalized_aliases=e.normalized_aliases,
                visibility_tier=vt,
                masked_doc_title=masked_title,
                docs_map=docs_map,
            )
            sem = format_entity_semantic_text(
                e.entity_type, safe_cname, safe_aliases, e.risk_status
            )
            e_sems.append(sem)
            resolved_meta.append((vt, vorgs, vroles, sem))

        e_vecs = await self._spi.embed_passages_offline(e_sems, model_id=new_model_id)
        e_recs: list[GraphEmbeddingRecord] = [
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
            for e, (vt, vorgs, vroles, sem), vec in zip(
                entities, resolved_meta, e_vecs, strict=True
            )
        ]
        await self._relational.upsert_graph_embeddings(e_recs, force_overwrite=True)

    async def _backfill_fact_page(
        self,
        new_model_id: str,
        facts: list[FactRecord],
        now: datetime,
        *,
        aux: dict[str, Any] | None = None,
    ) -> None:
        if not facts:
            return
        if aux is not None and "ent_map" in aux:
            ent_map: dict[str, EntityRecord] = aux["ent_map"]
        else:
            ep_ids = sorted({f.subj_entity_id for f in facts} | {f.obj_entity_id for f in facts})
            ent_map = await self._relational.get_entities_by_ids(ep_ids, use_primary=True)

        if aux is not None and "docs_map" in aux:
            docs_map: dict[str, DocumentRecord] = dict(aux["docs_map"])
        else:
            pol_dids = sorted(
                {
                    did
                    for e in ent_map.values()
                    if e.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                    for did in extract_policy_doc_ids(e.normalized_aliases)
                }
            )
            docs_map = (
                await self._relational.get_documents_map(pol_dids, use_primary=True)
                if pol_dids
                else {}
            )

        missing_prop_dids = sorted(
            {
                dv
                for f in facts
                for dk in ("subj_doc_id", "obj_doc_id")
                if isinstance((dv := (f.rel_props or {}).get(dk)), str)
                and dv
                and dv not in docs_map
            }
        )
        if missing_prop_dids:
            docs_map.update(
                await self._relational.get_documents_map(missing_prop_dids, use_primary=True)
            )

        if aux is not None and "facts_by_ent" in aux:
            ep_facts_by_ent: dict[str, list[FactRecord]] = dict(aux["facts_by_ent"])
        else:
            ep_facts_by_ent = {}
        missing_unidx_ep_ids = sorted(
            e.entity_id
            for e in ent_map.values()
            if has_unindexed_policy_lineage(e.entity_type, e.normalized_aliases, docs_map)
            and e.entity_id not in ep_facts_by_ent
        )
        if missing_unidx_ep_ids:
            miss_ep_set = set(missing_unidx_ep_ids)
            for eid in missing_unidx_ep_ids:
                ep_facts_by_ent.setdefault(eid, [])
            for pf in await self._relational.list_facts_for_entities_ro(
                missing_unidx_ep_ids, use_primary=True
            ):
                if pf.subj_entity_id in miss_ep_set:
                    ep_facts_by_ent[pf.subj_entity_id].append(pf)
                if pf.obj_entity_id in miss_ep_set and pf.obj_entity_id != pf.subj_entity_id:
                    ep_facts_by_ent[pf.obj_entity_id].append(pf)
        await populate_missing_marker_facts_for_entities_ro(
            self._relational,
            ent_map.values(),
            ep_facts_by_ent,
            use_primary=True,
        )

        f_sems: list[str] = []
        for f in facts:
            raw_s = (
                ent_map[f.subj_entity_id].canonical_name
                if f.subj_entity_id in ent_map
                else f.subj_entity_id
            )
            raw_o = (
                ent_map[f.obj_entity_id].canonical_name
                if f.obj_entity_id in ent_map
                else f.obj_entity_id
            )
            safe_s, safe_o, safe_props = desensitize_fact_for_semantic_index(
                subj_id=f.subj_entity_id,
                obj_id=f.obj_entity_id,
                subj_name=raw_s,
                obj_name=raw_o,
                rel_props=f.rel_props,
                fact_visibility_tier=f.effective_visibility_tier,
                ent_map=ent_map,
                docs_map=docs_map,
                facts_by_ent=ep_facts_by_ent,
            )
            f_sems.append(
                format_fact_semantic_text(
                    f.rel_type,
                    f.rel_sub_type,
                    safe_s,
                    safe_o,
                    safe_props,
                    f.valid_from.isoformat(),
                    f.valid_to.isoformat() if f.valid_to else None,
                )
            )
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

        # Stage 1: CREATING (empty partitions without HNSW indexes for fast bulk backfill, #25)
        self._transition(ModelSwitchStage.CREATING)
        ensure_sig = inspect.signature(self._relational.ensure_embedding_model_partition)
        if "build_indexes" in ensure_sig.parameters:
            await self._relational.ensure_embedding_model_partition(
                new_model_id, build_indexes=False
            )
        else:
            await self._relational.ensure_embedding_model_partition(new_model_id)

        # Stage 2: SNAPSHOT_BACKFILL (cursor-paginated on single REPEATABLE READ primary snapshot, #25)
        self._transition(ModelSwitchStage.SNAPSHOT_BACKFILL)
        snap_epoch_ms = int(time.time() * 1000)
        now = datetime.now(UTC)
        snap_lsn = ZERO_LSN_HEX

        iter_fn = getattr(self._relational, "iter_snapshot_batches_for_backfill", None)
        if callable(iter_fn):
            async for batch_item in iter_fn(page_size=backfill_page_size):
                kind, batch_snap_lsn, page, *rest = batch_item
                aux = rest[0] if rest and isinstance(rest[0], dict) else None
                snap_lsn = batch_snap_lsn
                if kind == "CHUNK":
                    await self._backfill_chunk_page(new_model_id, page, now)
                elif kind == "ENTITY":
                    await self._backfill_entity_page(new_model_id, page, now, aux=aux)
                elif kind == "FACT":
                    await self._backfill_fact_page(new_model_id, page, now, aux=aux)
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

        # Stage 3: INDEX_BUILDING (build HNSW & bucket indexes after bulk backfill completes, #25)
        self._transition(ModelSwitchStage.INDEX_BUILDING)
        build_idx_fn = getattr(self._relational, "build_embedding_model_indexes", None)
        if callable(build_idx_fn):
            await build_idx_fn(new_model_id)
        else:
            await self._relational.ensure_embedding_model_partition(new_model_id)

        # Stage 4: Enable dual-write BEFORE completing DELTA_CATCHUP (eliminating the catchup-to-dual-write
        # gap window; monotonic LSN guards prevent older catchup events from overwriting live dual-writes, #25)
        self._transition(ModelSwitchStage.DELTA_CATCHUP)
        was_registered = new_model_id in self._vec_consumer.write_model_ids
        self._vec_consumer.register_write_model(new_model_id)
        catchup_group = f"cg-vector-catchup-{new_model_id}"
        try:
            reset_sig = inspect.signature(self._bus.reset_consumer_group_to_lsn)
            if "snapshot_epoch_ms" in reset_sig.parameters:
                await self._bus.reset_consumer_group_to_lsn(
                    catchup_group, snap_lsn, snapshot_epoch_ms=snap_epoch_ms
                )  # type: ignore[call-arg]
            else:
                await self._bus.reset_consumer_group_to_lsn(catchup_group, snap_lsn)

            max_catchup_lsn = snap_lsn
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
                        for ev in delta_batch:
                            max_catchup_lsn = max(max_catchup_lsn, ev.lsn_hex)
                        await self._vec_consumer.process_batch_for_models(
                            delta_batch, [new_model_id]
                        )
                    if callable(ack_fn):
                        await ack_fn(catchup_group, pid)

            verify_sig = inspect.signature(self._reconciler.verify_all_vector_buckets_match)
            if "safe_lsn_hex" in verify_sig.parameters:
                verified_buckets = await self._reconciler.verify_all_vector_buckets_match(
                    model_id=new_model_id, safe_lsn_hex=max_catchup_lsn
                )
            else:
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
        finally:
            close_cg = getattr(self._bus, "close_consumer_group", None)
            if callable(close_cg):
                await close_cg(catchup_group)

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
