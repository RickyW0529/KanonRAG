"""MOD-2C-2 256-Bucket MD5 Dual-Loop Reconciler & Single-Bucket Repair (SPEC-007 §3~4)."""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

from kanonrag.core.codecs.ids import compute_bucket_id
from kanonrag.core.codecs.lsn import ZERO_LSN_HEX, decode_lsn_hex, encode_lsn_hex
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import CdcEventType, ExclusivityMode
from kanonrag.core.domain.models import (
    CdcEventEnvelope,
    ChunkRecord,
    EntityRecord,
    FactRecord,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import derive_entity_visibility
from kanonrag.storage.ports.interfaces import (
    GraphStorePort,
    RelationalStorePort,
    StateCachePort,
)
from kanonrag.synchronization.mod_2a_cdc_dispatcher.dispatcher import Mod2ACdcDispatcher
from kanonrag.synchronization.mod_2b_view_sync.community_builder import TopicCommunityBuilder


def compute_bucket_checksum(fp_map: dict[str, tuple[str, str]]) -> tuple[int, str]:
    """Compute `(bucket_count, bucket_checksum)` per SPEC-007 §3.2."""
    if not fp_map:
        return 0, "EMPTY"
    sorted_md5s = [fp_map[pk][0] for pk in sorted(fp_map.keys())]
    checksum = hashlib.sha256("".join(sorted_md5s).encode("utf-8")).hexdigest()
    return len(sorted_md5s), checksum


class BucketReconciler:
    """Runs Loop 1 (Graph + Community) & Loop 2 (Chunk/Entity/Fact Vectors) 256-bucket reconciliation."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        graph: GraphStorePort,
        cache: StateCachePort,
        dispatcher: Mod2ACdcDispatcher,
        community_builder: TopicCommunityBuilder,
        *,
        recheck_delay_ms: int = 1500,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._graph = graph
        self._cache = cache
        self._dispatcher = dispatcher
        self._comm = community_builder
        self._recheck_delay_ms = recheck_delay_ms
        self.ops_alerts: list[dict[str, Any]] = []

    async def compute_safe_watermarks(
        self, quiet_window_ms: int | None = None
    ) -> tuple[str, str]:
        graph_lsn, doc_lsn = await self._cache.get_dual_watermarks()
        rep_lsn = self._relational.replica_replay_lsn_hex()
        q_ms = (
            self._settings.effective_reconcile_quiet_window_ms
            if quiet_window_ms is None
            else int(quiet_window_ms)
        )
        cutoff_fn = getattr(self._relational, "cutoff_lsn_hex", None)
        cutoff_lsn = (
            cutoff_fn(q_ms)
            if callable(cutoff_fn)
            else self._relational.current_flush_lsn_hex()
        )
        # Do NOT exclude ZERO_LSN_HEX on `rep_lsn` or `cutoff_lsn` (#26): if a replica has not
        # replayed WAL yet (`rep_lsn == 0`) or all writes are within the 5s quiet window,
        # safe upper bound MUST be `ZERO_LSN_HEX` so reconciliation pauses instead of storming.
        safe_g = (
            min(graph_lsn, rep_lsn, cutoff_lsn)
            if graph_lsn != ZERO_LSN_HEX
            else ZERO_LSN_HEX
        )
        safe_d = (
            min(doc_lsn, rep_lsn, cutoff_lsn)
            if doc_lsn != ZERO_LSN_HEX
            else ZERO_LSN_HEX
        )
        return safe_g, safe_d

    async def verify_all_vector_buckets_match(
        self, model_id: str, *, safe_lsn_hex: str | None = None
    ) -> int:
        """Verify 256/256 bucket parity for a candidate model partition at a safe aligned watermark (#25/#26)."""
        rep_lsn = self._relational.replica_replay_lsn_hex()
        if safe_lsn_hex is not None and safe_lsn_hex != ZERO_LSN_HEX:
            cutoff = min(safe_lsn_hex, rep_lsn) if rep_lsn != ZERO_LSN_HEX else safe_lsn_hex
        else:
            _, safe_d = await self.compute_safe_watermarks(quiet_window_ms=0)
            if safe_d != ZERO_LSN_HEX:
                cutoff = safe_d
            else:
                flush_lsn = self._relational.current_flush_lsn_hex()
                cutoff = min(flush_lsn, rep_lsn) if rep_lsn != ZERO_LSN_HEX else flush_lsn
        matched_buckets = 0
        for b in range(self._settings.sync_reconcile_bucket_count):
            ok_b = True
            for kind in ("CHUNK", "ENTITY", "FACT_VEC"):
                src = await self._relational.scan_primary_bucket_fingerprints(kind, b, cutoff)
                tgt = await self._relational.scan_vector_bucket_fingerprints(
                    kind, model_id, b, cutoff
                )
                if compute_bucket_checksum(src) != compute_bucket_checksum(tgt):
                    ok_b = False
                    break
            if ok_b:
                matched_buckets += 1
        return matched_buckets

    async def _build_repair_envelope(
        self,
        kind: str,
        pk: str,
        master_row: Any | None,
        target_lsn_hex: str | None,
        cur_wm: str,
    ) -> CdcEventEnvelope | None:
        now_ms = int(time.time() * 1000)

        # Phantom record present in target view (`tgt_map`) but absent in primary DB (`master_row is None`):
        # emit forced deactivation / archive repair per SPEC-007 §4 Step 3.
        if master_row is None:
            if target_lsn_hex is None:
                return None
            purge_lsn = max(target_lsn_hex, cur_wm)
            comp = decode_lsn_hex(purge_lsn)
            if kind in ("FACT", "FACT_VEC"):
                return CdcEventEnvelope(
                    event_id=f"rep_purge_{pk}_{now_ms}",
                    event_type=CdcEventType.RECONCILE_REPAIR.value,
                    routing_key=pk,
                    ver_tli=comp.ver_tli,
                    ver_lsn=comp.pg_lsn,
                    ver_seq=comp.ver_seq,
                    lsn_hex=purge_lsn,
                    force_idempotent_overwrite=True,
                    emitted_at_ms=now_ms,
                    payload={
                        "inner_event_type": CdcEventType.FACT_ARCHIVE.value,
                        "inner_payload": {
                            "fact_id": pk,
                            "rel_type": "*",
                            "is_masked": True,
                            "valid_to": None,
                            "bucket_id": compute_bucket_id(pk),
                        },
                    },
                )
            if kind == "CHUNK":
                return CdcEventEnvelope(
                    event_id=f"rep_purge_{pk}_{now_ms}",
                    event_type=CdcEventType.RECONCILE_REPAIR.value,
                    routing_key=pk,
                    ver_tli=comp.ver_tli,
                    ver_lsn=comp.pg_lsn,
                    ver_seq=comp.ver_seq,
                    lsn_hex=purge_lsn,
                    force_idempotent_overwrite=True,
                    emitted_at_ms=now_ms,
                    payload={
                        "inner_event_type": CdcEventType.CHUNK_DEACTIVATE.value,
                        "inner_payload": {
                            "chunk_id": pk,
                            "is_active": False,
                            "bucket_id": compute_bucket_id(pk),
                        },
                    },
                )
            if kind == "ENTITY":
                return CdcEventEnvelope(
                    event_id=f"rep_purge_{pk}_{now_ms}",
                    event_type=CdcEventType.RECONCILE_REPAIR.value,
                    routing_key=pk,
                    ver_tli=comp.ver_tli,
                    ver_lsn=comp.pg_lsn,
                    ver_seq=comp.ver_seq,
                    lsn_hex=purge_lsn,
                    force_idempotent_overwrite=True,
                    emitted_at_ms=now_ms,
                    payload={
                        "inner_event_type": CdcEventType.ENTITY_UPSERT.value,
                        "inner_payload": {
                            "entity_id": pk,
                            "entity_type": "Company",
                            "canonical_name": pk,
                            "normalized_aliases": [],
                            "entity_status": "MERGED",
                            "merged_into_id": None,
                            "bucket_id": compute_bucket_id(pk),
                        },
                    },
                )
            return None

        if kind in ("FACT", "FACT_VEC"):
            f: FactRecord = master_row
            master_lsn = encode_lsn_hex(f.ver_tli, f.ver_lsn, f.ver_seq)
            force = target_lsn_hex == master_lsn
            ents = await self._relational.get_entities_by_ids(
                [f.subj_entity_id, f.obj_entity_id], use_primary=True
            )
            sname = ents[f.subj_entity_id].canonical_name if f.subj_entity_id in ents else f.subj_entity_id
            oname = ents[f.obj_entity_id].canonical_name if f.obj_entity_id in ents else f.obj_entity_id
            is_active = (f.valid_to is None) and (not f.is_masked)
            inner_type = (
                CdcEventType.FACT_UPSERT.value if is_active else CdcEventType.FACT_ARCHIVE.value
            )
            rkey = (
                f.obj_entity_id
                if f.exclusivity_mode == ExclusivityMode.TARGET_EXCLUSIVE.value
                else f.subj_entity_id
            )
            inner_payload = {
                "fact_id": f.fact_id,
                "subj_entity_id": f.subj_entity_id,
                "subj_canonical_name": sname,
                "obj_entity_id": f.obj_entity_id,
                "obj_canonical_name": oname,
                "old_endpoints": None,
                "rel_type": f.rel_type,
                "rel_sub_type": f.rel_sub_type,
                "external_biz_key": f.external_biz_key,
                "exclusivity_mode": f.exclusivity_mode,
                "rel_props": dict(f.rel_props),
                "authority_rank": f.authority_rank,
                "confidence": f.confidence,
                "source_chunk_ids": list(f.source_chunk_ids),
                "valid_from": f.valid_from.isoformat(),
                "valid_to": f.valid_to.isoformat() if f.valid_to else None,
                "is_masked": f.is_masked,
                "effective_visibility_tier": f.effective_visibility_tier,
                "owner_org_codes": list(f.owner_org_codes),
                "effective_acl_roles": list(f.effective_acl_roles),
                "bucket_id": compute_bucket_id(f.fact_id),
                "scalar_only_change": False,
            }
            return CdcEventEnvelope(
                event_id=f"rep_{f.fact_id}_{now_ms}",
                event_type=CdcEventType.RECONCILE_REPAIR.value,
                routing_key=rkey,
                ver_tli=f.ver_tli,
                ver_lsn=f.ver_lsn,
                ver_seq=f.ver_seq,
                lsn_hex=master_lsn,
                force_idempotent_overwrite=force,
                emitted_at_ms=now_ms,
                payload={"inner_event_type": inner_type, "inner_payload": inner_payload},
            )

        if kind == "CHUNK":
            c: ChunkRecord = master_row
            master_lsn = encode_lsn_hex(c.ver_tli, c.ver_lsn, c.ver_seq)
            force = target_lsn_hex == master_lsn
            inner_type = (
                CdcEventType.CHUNK_UPSERT.value
                if c.is_active
                else CdcEventType.CHUNK_DEACTIVATE.value
            )
            inner_payload = {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "chunk_type": c.chunk_type,
                "section_path": c.section_path,
                "contextualized_text": c.contextualized_text,
                "tsv_tokens": list(c.tsv_tokens),
                "doc_category": c.doc_category,
                "org_code": c.org_code,
                "visibility_tier": c.visibility_tier,
                "acl_roles": list(c.acl_roles),
                "is_active": c.is_active,
                "bucket_id": compute_bucket_id(c.chunk_id),
                "scalar_only_change": False,
            }
            return CdcEventEnvelope(
                event_id=f"rep_{c.chunk_id}_{now_ms}",
                event_type=CdcEventType.RECONCILE_REPAIR.value,
                routing_key=c.doc_id,
                ver_tli=c.ver_tli,
                ver_lsn=c.ver_lsn,
                ver_seq=c.ver_seq,
                lsn_hex=master_lsn,
                force_idempotent_overwrite=force,
                emitted_at_ms=now_ms,
                payload={"inner_event_type": inner_type, "inner_payload": inner_payload},
            )

        if kind == "ENTITY":
            from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
                intersect_visibility_triplets,
            )

            e: EntityRecord = master_row
            master_lsn = encode_lsn_hex(e.ver_tli, e.ver_lsn, e.ver_seq)
            force = target_lsn_hex == master_lsn
            doc_vis: tuple[str, list[str], list[str]] | None = None
            masked_title: str | None = None
            if e.entity_type in ("PolicyDoc", "Clause"):
                cand_dids: list[str] = []
                for al in e.normalized_aliases:
                    if al.startswith("DOC_ID:"):
                        did = al.split(":", 1)[1]
                        if did and did not in cand_dids:
                            cand_dids.append(did)
                    elif al.startswith("CLAUSE:"):
                        parts = al.split(":", 2)
                        if len(parts) >= 2 and parts[1] and parts[1] not in cand_dids:
                            cand_dids.append(parts[1])
                dmap = (
                    await self._relational.get_documents_map(cand_dids, use_primary=True)
                    if cand_dids
                    else {}
                )
                e_docs = [dmap[did] for did in cand_dids if did in dmap]
                if e_docs:
                    doc_vis = (
                        e_docs[0].visibility_tier,
                        [e_docs[0].org_code],
                        list(e_docs[0].acl_roles),
                    )
                    for d in e_docs[1:]:
                        doc_vis = intersect_visibility_triplets(
                            doc_vis, (d.visibility_tier, [d.org_code], list(d.acl_roles))
                        )
                    chosen = next(
                        (d for d in e_docs if d.visibility_tier == doc_vis[0]), e_docs[0]
                    )
                    masked_title = chosen.masked_doc_title
            efacts = await self._relational.list_facts_for_entities_ro(
                [e.entity_id], use_primary=True
            )
            vt, vorgs, vroles = derive_entity_visibility(e, efacts, doc_visibility=doc_vis)
            inner_payload = {
                "entity_id": e.entity_id,
                "entity_type": e.entity_type,
                "canonical_name": e.canonical_name,
                "normalized_aliases": list(e.normalized_aliases),
                "cert_no_masked": e.cert_no_masked,
                "risk_status": e.risk_status,
                "entity_status": e.entity_status,
                "merged_into_id": e.merged_into_id,
                "visibility_tier": vt,
                "owner_org_codes": vorgs,
                "acl_roles": vroles,
                "masked_doc_title": masked_title,
                "bucket_id": compute_bucket_id(e.entity_id),
                "scalar_only_change": False,
            }
            return CdcEventEnvelope(
                event_id=f"rep_{e.entity_id}_{now_ms}",
                event_type=CdcEventType.RECONCILE_REPAIR.value,
                routing_key=e.entity_id,
                ver_tli=e.ver_tli,
                ver_lsn=e.ver_lsn,
                ver_seq=e.ver_seq,
                lsn_hex=master_lsn,
                force_idempotent_overwrite=force,
                emitted_at_ms=now_ms,
                payload={
                    "inner_event_type": CdcEventType.ENTITY_UPSERT.value,
                    "inner_payload": inner_payload,
                },
            )
        return None

    async def reconcile_single_bucket(
        self, loop_kind: str, bucket_id: int
    ) -> dict[str, Any]:
        """Reconcile bucket `bucket_id` for `loop_kind` in {'GRAPH_FACT', 'VEC_CHUNK', 'VEC_ENTITY', 'VEC_FACT'}."""
        model_id = self._settings.active_embedding_model_id
        if loop_kind == "GRAPH_FACT":
            reg_fn = getattr(self._graph, "register_known_rel_types", None)
            list_all_fn = getattr(self._relational, "list_all_ontology_rel_types", None)
            if callable(reg_fn) and callable(list_all_fn):
                reg_fn(await list_all_fn())

        async def _scan_pair(safe_g: str, safe_d: str) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
            if loop_kind == "GRAPH_FACT":
                src = await self._relational.scan_primary_bucket_fingerprints("FACT", bucket_id, safe_g)
                tgt = await self._graph.scan_active_edge_bucket_fingerprints(bucket_id, safe_g)
                return src, tgt
            if loop_kind == "VEC_CHUNK":
                src = await self._relational.scan_primary_bucket_fingerprints("CHUNK", bucket_id, safe_d)
                tgt = await self._relational.scan_vector_bucket_fingerprints("CHUNK", model_id, bucket_id, safe_d)
                return src, tgt
            if loop_kind == "VEC_ENTITY":
                src = await self._relational.scan_primary_bucket_fingerprints("ENTITY", bucket_id, safe_d)
                tgt = await self._relational.scan_vector_bucket_fingerprints("ENTITY", model_id, bucket_id, safe_d)
                return src, tgt
            if loop_kind == "VEC_FACT":
                src = await self._relational.scan_primary_bucket_fingerprints("FACT_VEC", bucket_id, safe_d)
                tgt = await self._relational.scan_vector_bucket_fingerprints("FACT_VEC", model_id, bucket_id, safe_d)
                return src, tgt
            raise ValueError(f"Unsupported loop_kind: {loop_kind!r}")

        safe_g, safe_d = await self.compute_safe_watermarks()
        if (loop_kind == "GRAPH_FACT" and safe_g == ZERO_LSN_HEX) or (
            loop_kind != "GRAPH_FACT" and safe_d == ZERO_LSN_HEX
        ):
            return {"bucket_id": bucket_id, "matched": True, "repaired_count": 0, "skipped_inflight": 0}

        src_map, tgt_map = await _scan_pair(safe_g, safe_d)
        if compute_bucket_checksum(src_map) == compute_bucket_checksum(tgt_map):
            return {"bucket_id": bucket_id, "matched": True, "repaired_count": 0, "skipped_inflight": 0}

        # Step 1: Short delay secondary re-check (SPEC-007 §4 Step 1)
        if self._recheck_delay_ms > 0:
            await asyncio.sleep(self._recheck_delay_ms / 1000.0)
        safe_g, safe_d = await self.compute_safe_watermarks()
        src_map, tgt_map = await _scan_pair(safe_g, safe_d)
        if compute_bucket_checksum(src_map) == compute_bucket_checksum(tgt_map):
            return {"bucket_id": bucket_id, "matched": True, "repaired_count": 0, "skipped_inflight": 0}

        # Step 2: Compute candidate diff PKs
        all_pks = set(src_map.keys()) | set(tgt_map.keys())
        cand_diff_pks = sorted(pk for pk in all_pks if src_map.get(pk) != tgt_map.get(pk))

        # Step 3: Primary master row verification & In_Flight_Skip filter
        cur_g_wm, cur_d_wm = await self._cache.get_dual_watermarks()
        cur_wm = cur_g_wm if loop_kind == "GRAPH_FACT" else cur_d_wm
        master_kind = {
            "GRAPH_FACT": "FACT",
            "VEC_CHUNK": "CHUNK",
            "VEC_ENTITY": "ENTITY",
            "VEC_FACT": "FACT_VEC",
        }[loop_kind]

        repairs: list[CdcEventEnvelope] = []
        skipped_inflight = 0
        for pk in cand_diff_pks:
            master_row = await self._relational.get_master_row_for_reconcile(master_kind, pk)
            if master_row is not None:
                m_lsn = encode_lsn_hex(master_row.ver_tli, master_row.ver_lsn, master_row.ver_seq)
                if m_lsn > cur_wm:
                    # Normal in-flight CDC update: exclude from repair & alert (SPEC-007 §4 Step 3)
                    skipped_inflight += 1
                    continue
            tgt_entry = tgt_map.get(pk)
            tgt_lsn = tgt_entry[1] if tgt_entry else None
            env = await self._build_repair_envelope(master_kind, pk, master_row, tgt_lsn, cur_wm)
            if env is not None:
                repairs.append(env)

        # Step 4: Safety cap check (2,000 keys) & dispatch to `kb.cdc.events.v1`
        if len(repairs) > self._settings.sync_reconcile_max_auto_repair:
            self.ops_alerts.append(
                {
                    "loop_kind": loop_kind,
                    "bucket_id": bucket_id,
                    "confirmed_diff_count": len(repairs),
                    "reason": "EXCEEDED_2000_AUTO_REPAIR_CAP",
                }
            )
            return {
                "bucket_id": bucket_id,
                "matched": False,
                "repaired_count": 0,
                "paused_by_cap": True,
                "confirmed_diff_count": len(repairs),
                "skipped_inflight": skipped_inflight,
            }

        for env in repairs:
            await self._dispatcher.dispatch_envelope(env)

        return {
            "bucket_id": bucket_id,
            "matched": len(repairs) == 0,
            "repaired_count": len(repairs),
            "skipped_inflight": skipped_inflight,
        }

    async def reconcile_community_coverage(self, page_size: int = 500) -> int:
        """Loop 1-B: Stream active CLAUSE_BODY / TABLE_BLOCK chunks <= safe_graph_lsn without full-table load (#36)."""
        safe_g, _ = await self.compute_safe_watermarks()
        if safe_g == ZERO_LSN_HEX:
            return 0
        communities = await self._relational.list_active_communities()
        remounted = 0
        iter_chunks = getattr(self._relational, "iter_active_business_chunks", None)
        if callable(iter_chunks):
            async for chunk_page in iter_chunks(page_size=page_size):
                for c in chunk_page:
                    if c.chunk_type not in ("CLAUSE_BODY", "TABLE_BLOCK"):
                        continue
                    lhex = encode_lsn_hex(c.ver_tli, c.ver_lsn, c.ver_seq)
                    if lhex > safe_g:
                        continue
                    if not self._comm.is_chunk_covered(c.chunk_id, communities):
                        await self._comm.mount_chunk_incremental(
                            {
                                "chunk_id": c.chunk_id,
                                "doc_category": c.doc_category,
                                "chunk_type": c.chunk_type,
                                "section_path": c.section_path,
                                "tsv_tokens": c.tsv_tokens,
                            },
                            lhex,
                        )
                        remounted += 1
            return remounted

        _, chunks, _, _ = await self._relational.list_snapshot_for_backfill()
        for c in chunks:
            if c.chunk_type not in ("CLAUSE_BODY", "TABLE_BLOCK"):
                continue
            lhex = encode_lsn_hex(c.ver_tli, c.ver_lsn, c.ver_seq)
            if lhex > safe_g:
                continue
            if not self._comm.is_chunk_covered(c.chunk_id, communities):
                await self._comm.mount_chunk_incremental(
                    {
                        "chunk_id": c.chunk_id,
                        "doc_category": c.doc_category,
                        "chunk_type": c.chunk_type,
                        "section_path": c.section_path,
                        "tsv_tokens": c.tsv_tokens,
                    },
                    lhex,
                )
                remounted += 1
        return remounted
