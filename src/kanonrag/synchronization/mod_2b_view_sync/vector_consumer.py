"""MOD-2B-2 Dual-Vector Consumer (`cg-vector-v1`) & Deterministic Semantic Templates (SPEC-006 §4.1~4.2)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    extract_policy_doc_ids,
    has_unindexed_policy_lineage,
    jcs_canonicalize,
    parse_unindexed_policy_marker_specs,
)
from kanonrag.core.codecs.lsn import decode_lsn_hex
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import CdcEventType, EntityType, VisibilityTier
from kanonrag.core.domain.models import (
    CdcEventEnvelope,
    ChunkEmbeddingRecord,
    DocumentRecord,
    EntityRecord,
    FactRecord,
    GraphEmbeddingRecord,
    SecurityFilterPredicate,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    derive_marker_spec_visibility,
    expand_marker_specs_for_entity,
    filter_facts_for_entity_owners,
    populate_missing_marker_facts_for_entities_ro,
    resolve_primary_owner_orgs_for_entity,
)
from kanonrag.retrieval.mod_3d_rerank_guard.masking import sanitize_policy_entity_for_caller
from kanonrag.storage.ports.interfaces import EventBusPort, RelationalStorePort
from kanonrag.synchronization.mod_2c_reconciler.watermark import WatermarkController

CONSUMER_GROUP_VECTOR = "cg-vector-v1"
_CROSS_ORG_BASELINE_PRED = SecurityFilterPredicate("", frozenset())


def desensitize_fact_for_semantic_index(
    *,
    subj_id: str,
    obj_id: str,
    subj_name: str,
    obj_name: str,
    rel_props: dict[str, Any],
    fact_visibility_tier: str,
    ent_map: dict[str, EntityRecord],
    docs_map: dict[str, DocumentRecord],
    facts_by_ent: dict[str, list[FactRecord]] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Mask `CROSS_ORG_CLUE` policy endpoint titles & internal doc/chunk IDs in Table 8 `FACT` text (#2/#3)."""
    def _mask_policy_ep(ent: EntityRecord | None, raw_name: str) -> str:
        if ent is None or ent.entity_type not in (
            EntityType.POLICY_DOC.value,
            EntityType.CLAUSE.value,
        ):
            return raw_name
        default_mask = (
            "内部条款" if ent.entity_type == EntityType.CLAUSE.value else "内部制度"
        )
        ep_dids = extract_policy_doc_ids(ent.normalized_aliases)
        unindexed = has_unindexed_policy_lineage(
            ent.entity_type, ent.normalized_aliases, docs_map
        )
        if not unindexed:
            if fact_visibility_tier != VisibilityTier.STRICT_ISOLATED.value:
                san = sanitize_policy_entity_for_caller(
                    ent, docs_map, _CROSS_ORG_BASELINE_PRED
                )
                return san.canonical_name if san is not None else default_mask
            return raw_name
        if fact_visibility_tier == VisibilityTier.STRICT_ISOLATED.value:
            return raw_name
        if fact_visibility_tier == VisibilityTier.CROSS_ORG_CLUE.value:
            return default_mask
        # PUBLIC_FULL fact: preserve real external law/policy name unless a backed doc or dynamic merge marker is restricted
        if any(
            docs_map[did].visibility_tier != VisibilityTier.PUBLIC_FULL.value
            for did in ep_dids
            if did in docs_map
        ):
            return default_mask
        marker_specs = parse_unindexed_policy_marker_specs(ent.normalized_aliases)
        if marker_specs:
            if facts_by_ent is not None and ent.entity_id in facts_by_ent:
                efacts = facts_by_ent[ent.entity_id]
                ent_owners_vc, _ = resolve_primary_owner_orgs_for_entity(
                    ent, docs_map, efacts
                )
                claimed_vc = {
                    fid
                    for _, _, mfids in marker_specs
                    if mfids is not None
                    for fid in mfids
                }
                own_efacts_vc = filter_facts_for_entity_owners(
                    efacts, ent_owners_vc, claimed_marker_fids=claimed_vc
                )
                eff_specs = expand_marker_specs_for_entity(
                    marker_specs,
                    own_efacts_vc,
                    ent.entity_id,
                    owner_orgs=ent_owners_vc,
                )
                for ms in eff_specs:
                    m_tier, _, _ = derive_marker_spec_visibility(ms, own_efacts_vc)
                    if m_tier != VisibilityTier.PUBLIC_FULL.value:
                        return default_mask
                san_m = sanitize_policy_entity_for_caller(
                    ent, docs_map, _CROSS_ORG_BASELINE_PRED, related_facts=efacts
                )
                if san_m is None or san_m.canonical_name != ent.canonical_name:
                    return san_m.canonical_name if san_m is not None else default_mask
            elif any(
                m_tr is None or m_fids is not None or m_tr[0] != VisibilityTier.PUBLIC_FULL.value
                for _, m_tr, m_fids in marker_specs
            ):
                return default_mask
        elif facts_by_ent is not None and ent.entity_id in facts_by_ent:
            san_u = sanitize_policy_entity_for_caller(
                ent,
                docs_map,
                _CROSS_ORG_BASELINE_PRED,
                related_facts=facts_by_ent[ent.entity_id],
            )
            if san_u is None or san_u.canonical_name != ent.canonical_name:
                return san_u.canonical_name if san_u is not None else default_mask
        return raw_name

    safe_s = _mask_policy_ep(ent_map.get(subj_id), subj_name)
    safe_o = _mask_policy_ep(ent_map.get(obj_id), obj_name)

    safe_props = dict(rel_props)
    if fact_visibility_tier in (
        VisibilityTier.PUBLIC_FULL.value,
        VisibilityTier.CROSS_ORG_CLUE.value,
    ):
        odid = safe_props.get("obj_doc_id")
        if isinstance(odid, str) and odid:
            odoc = docs_map.get(odid)
            if odoc is None or odoc.visibility_tier != VisibilityTier.PUBLIC_FULL.value:
                safe_props.pop("obj_doc_id", None)
                safe_props.pop("obj_chunk_ids", None)
        sdid = safe_props.get("subj_doc_id")
        if isinstance(sdid, str) and sdid:
            sdoc = docs_map.get(sdid)
            if sdoc is None or sdoc.visibility_tier != VisibilityTier.PUBLIC_FULL.value:
                safe_props.pop("subj_doc_id", None)
                safe_props.pop("subj_chunk_id", None)
    return safe_s, safe_o, safe_props


def desensitize_entity_for_semantic_index(
    *,
    entity_id: str,
    entity_type: str,
    canonical_name: str,
    normalized_aliases: list[str],
    visibility_tier: str,
    masked_doc_title: str | None,
    docs_map: dict[str, DocumentRecord],
) -> tuple[str, list[str]]:
    """Mask `CROSS_ORG_CLUE` `PolicyDoc`/`Clause` titles & `doc_no` aliases in Table 8 `ENTITY` text."""
    if entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
        return canonical_name, normalized_aliases
    if visibility_tier == VisibilityTier.STRICT_ISOLATED.value:
        return canonical_name, normalized_aliases

    now = datetime.now(UTC)
    tmp_ent = EntityRecord(
        entity_id=entity_id,
        entity_type=entity_type,
        canonical_name=canonical_name,
        normalized_aliases=list(normalized_aliases),
        cert_no_hmac=None,
        cert_no_cipher=None,
        cert_no_masked=None,
        risk_status="正常",
        entity_status="VERIFIED",
        merged_into_id=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        created_at=now,
        updated_at=now,
    )
    default_mask = "内部条款" if entity_type == EntityType.CLAUSE.value else "内部制度"
    unindexed = has_unindexed_policy_lineage(entity_type, normalized_aliases, docs_map)
    if not unindexed:
        san = sanitize_policy_entity_for_caller(tmp_ent, docs_map, _CROSS_ORG_BASELINE_PRED)
        if san is not None:
            return san.canonical_name, list(san.normalized_aliases)
        safe_base = masked_doc_title or default_mask
        safe_al = [
            a
            for a in normalized_aliases
            if a.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
        ]
        if safe_base not in safe_al:
            safe_al.append(safe_base)
        return safe_base, safe_al
    if visibility_tier == VisibilityTier.CROSS_ORG_CLUE.value:
        safe_base = masked_doc_title or default_mask
        safe_al = [
            a
            for a in normalized_aliases
            if a.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
        ]
        if safe_base not in safe_al:
            safe_al.append(safe_base)
        return safe_base, safe_al
    return canonical_name, normalized_aliases


def format_entity_semantic_text(
    entity_type: str,
    canonical_name: str,
    normalized_aliases: list[str],
    risk_status: str,
) -> str:
    """Build deterministic ENTITY semantic_text per SPEC-006 §4.1."""
    public_aliases = sorted(
        a for a in normalized_aliases if not a.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
    )
    return f"[{entity_type}] 标准名: {canonical_name} | 别名: {'、'.join(public_aliases)} | 风险状态: {risk_status}"


def format_fact_semantic_text(
    rel_type: str,
    rel_sub_type: str,
    subj_canonical_name: str,
    obj_canonical_name: str,
    rel_props: dict[str, Any],
    valid_from: str,
    valid_to: str | None,
) -> str:
    """Build deterministic FACT semantic_text per SPEC-006 §4.1."""
    sub_suffix = f"/{rel_sub_type}" if rel_sub_type else ""
    end_str = valid_to or "长期有效"
    return (
        f"[{rel_type}{sub_suffix}] 起点: {subj_canonical_name} -> 终点: {obj_canonical_name} "
        f"| 属性: {jcs_canonicalize(rel_props)} | 生效期: {valid_from}至{end_str}"
    )


class DualVectorConsumer:
    """Maintains Table 7 `kb_chunk_embeddings` & Table 8 `kb_graph_embeddings`, advances `doc_lsn`."""

    def __init__(
        self,
        settings: KanonSettings,
        bus: EventBusPort,
        relational: RelationalStorePort,
        spi_client: ModelSPIClient,
        watermarks: WatermarkController,
    ) -> None:
        self._settings = settings
        self._bus = bus
        self._relational = relational
        self._spi = spi_client
        self._watermarks = watermarks
        self.write_model_ids: list[str] = [settings.active_embedding_model_id]

    def register_write_model(self, model_id: str) -> None:
        if model_id not in self.write_model_ids:
            self.write_model_ids.append(model_id)

    def unregister_write_model(self, model_id: str) -> None:
        if model_id in self.write_model_ids:
            self.write_model_ids.remove(model_id)

    async def process_batch_for_models(
        self, envelopes: list[CdcEventEnvelope], target_models: list[str]
    ) -> None:
        if not envelopes or not target_models:
            return

        # Flatten RECONCILE_REPAIR wrappers first
        flat: list[CdcEventEnvelope] = []
        for env in envelopes:
            if env.event_type == CdcEventType.RECONCILE_REPAIR.value:
                inner_t = env.payload["inner_event_type"]
                inner_p = env.payload["inner_payload"]
                flat.append(
                    CdcEventEnvelope(
                        event_id=env.event_id,
                        event_type=inner_t,
                        routing_key=env.routing_key,
                        ver_tli=env.ver_tli,
                        ver_lsn=env.ver_lsn,
                        ver_seq=env.ver_seq,
                        lsn_hex=env.lsn_hex,
                        force_idempotent_overwrite=env.force_idempotent_overwrite,
                        emitted_at_ms=env.emitted_at_ms,
                        payload=inner_p,
                        partition_id=env.partition_id,
                    )
                )
            else:
                flat.append(env)

        # Pre-load policy endpoint metadata for any FACT_UPSERT / PolicyDoc ENTITY_UPSERT events
        fact_ep_ids: list[str] = []
        fact_prop_doc_ids: list[str] = []
        ent_pol_doc_ids: list[str] = []
        for env in flat:
            if env.event_type == CdcEventType.FACT_UPSERT.value:
                fp = env.payload
                fact_ep_ids.extend([fp["subj_entity_id"], fp["obj_entity_id"]])
                rprops = fp.get("rel_props") or {}
                for dk in ("subj_doc_id", "obj_doc_id"):
                    dv = rprops.get(dk)
                    if isinstance(dv, str) and dv:
                        fact_prop_doc_ids.append(dv)
            elif env.event_type == CdcEventType.ENTITY_UPSERT.value:
                ep = env.payload
                if ep.get("entity_type") in (
                    EntityType.POLICY_DOC.value,
                    EntityType.CLAUSE.value,
                ):
                    ent_pol_doc_ids.extend(
                        extract_policy_doc_ids(list(ep.get("normalized_aliases") or []))
                    )
        fact_ent_map: dict[str, EntityRecord] = (
            await self._relational.get_entities_by_ids(
                list(dict.fromkeys(fact_ep_ids)), use_primary=True
            )
            if fact_ep_ids
            else {}
        )
        pol_doc_ids = list(
            dict.fromkeys(
                [
                    *fact_prop_doc_ids,
                    *ent_pol_doc_ids,
                    *(
                        did
                        for e in fact_ent_map.values()
                        if e.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                        for did in extract_policy_doc_ids(e.normalized_aliases)
                    ),
                ]
            )
        )
        fact_docs_map: dict[str, DocumentRecord] = (
            await self._relational.get_documents_map(pol_doc_ids, use_primary=True)
            if pol_doc_ids
            else {}
        )
        unidx_ep_ids = [
            e.entity_id
            for e in fact_ent_map.values()
            if has_unindexed_policy_lineage(
                e.entity_type, e.normalized_aliases, fact_docs_map
            )
        ]
        fact_ep_facts_by_ent: dict[str, list[FactRecord]] = {
            eid: [] for eid in unidx_ep_ids
        }
        if unidx_ep_ids:
            unidx_set = set(unidx_ep_ids)
            for pf in await self._relational.list_facts_for_entities_ro(
                unidx_ep_ids, use_primary=True
            ):
                if pf.subj_entity_id in unidx_set:
                    fact_ep_facts_by_ent[pf.subj_entity_id].append(pf)
                if pf.obj_entity_id in unidx_set and pf.obj_entity_id != pf.subj_entity_id:
                    fact_ep_facts_by_ent[pf.obj_entity_id].append(pf)
            await populate_missing_marker_facts_for_entities_ro(
                self._relational,
                [fact_ent_map[eid] for eid in unidx_ep_ids if eid in fact_ent_map],
                fact_ep_facts_by_ent,
                use_primary=True,
            )

        # Stage 1: Pre-compute micro-batched embeddings for standard upserts while preserving exact event indices
        batch_embed_specs: list[tuple[int, str]] = []  # (flat_idx, semantic_text)
        sem_text_by_idx: dict[int, str] = {}
        for idx, env in enumerate(flat):
            ev_t = env.event_type
            p = env.payload
            if ev_t in (
                CdcEventType.HEARTBEAT.value,
                CdcEventType.DOC_UPSERT.value,
                CdcEventType.CHUNK_DEACTIVATE.value,
                CdcEventType.FACT_ARCHIVE.value,
            ):
                continue
            if ev_t == CdcEventType.ENTITY_UPSERT.value and p.get("entity_status") == "MERGED":
                continue

            sem: str | None = None
            if ev_t == CdcEventType.CHUNK_UPSERT.value:
                sem = p["contextualized_text"]
            elif ev_t == CdcEventType.ENTITY_UPSERT.value:
                safe_ename, safe_ealiases = desensitize_entity_for_semantic_index(
                    entity_id=p["entity_id"],
                    entity_type=p["entity_type"],
                    canonical_name=p["canonical_name"],
                    normalized_aliases=list(p.get("normalized_aliases") or []),
                    visibility_tier=p.get("visibility_tier", VisibilityTier.PUBLIC_FULL.value),
                    masked_doc_title=p.get("masked_doc_title"),
                    docs_map=fact_docs_map,
                )
                sem = format_entity_semantic_text(
                    p["entity_type"],
                    safe_ename,
                    safe_ealiases,
                    p.get("risk_status", "正常"),
                )
            elif ev_t == CdcEventType.FACT_UPSERT.value:
                safe_s, safe_o, safe_props = desensitize_fact_for_semantic_index(
                    subj_id=p["subj_entity_id"],
                    obj_id=p["obj_entity_id"],
                    subj_name=p.get("subj_canonical_name") or p["subj_entity_id"],
                    obj_name=p.get("obj_canonical_name") or p["obj_entity_id"],
                    rel_props=p.get("rel_props") or {},
                    fact_visibility_tier=p.get(
                        "effective_visibility_tier", VisibilityTier.PUBLIC_FULL.value
                    ),
                    ent_map=fact_ent_map,
                    docs_map=fact_docs_map,
                    facts_by_ent=fact_ep_facts_by_ent,
                )
                sem = format_fact_semantic_text(
                    p["rel_type"],
                    p.get("rel_sub_type") or "",
                    safe_s,
                    safe_o,
                    safe_props,
                    str(p["valid_from"]),
                    p.get("valid_to"),
                )

            if sem is not None:
                sem_text_by_idx[idx] = sem
                if not p.get("scalar_only_change", False):
                    batch_embed_specs.append((idx, sem))

        precomputed_vecs: dict[str, dict[int, list[float]]] = {m: {} for m in target_models}
        if batch_embed_specs:
            texts = [t for _, t in batch_embed_specs]
            for model_id in target_models:
                vecs = await self._spi.embed_passages_offline(texts, model_id=model_id)
                for (f_idx, _), vec in zip(batch_embed_specs, vecs, strict=True):
                    precomputed_vecs[model_id][f_idx] = vec

        # Stage 2: Apply all events strictly in partition sequence order so same-key UPSERT -> ARCHIVE never invert
        now = datetime.now(UTC)
        for idx, env in enumerate(flat):
            comp = decode_lsn_hex(env.lsn_hex)
            ev_t = env.event_type
            p = env.payload
            force = env.force_idempotent_overwrite

            if ev_t in (CdcEventType.HEARTBEAT.value, CdcEventType.DOC_UPSERT.value):
                continue

            if ev_t == CdcEventType.CHUNK_DEACTIVATE.value:
                await self._relational.update_chunk_embedding_scalars(
                    target_models,
                    p["chunk_id"],
                    is_active=False,
                    doc_category=None,
                    org_code=None,
                    visibility_tier=None,
                    acl_roles=None,
                    ver_tli=comp.ver_tli,
                    ver_lsn=comp.pg_lsn,
                    ver_seq=comp.ver_seq,
                    force_overwrite=force,
                )
                continue

            if ev_t == CdcEventType.FACT_ARCHIVE.value:
                await self._relational.update_graph_embedding_scalars(
                    target_models,
                    "FACT",
                    p["fact_id"],
                    is_active=False,
                    visibility_tier=p.get("effective_visibility_tier"),
                    owner_org_codes=p.get("owner_org_codes"),
                    acl_roles=p.get("effective_acl_roles"),
                    ver_tli=comp.ver_tli,
                    ver_lsn=comp.pg_lsn,
                    ver_seq=comp.ver_seq,
                    force_overwrite=force,
                )
                continue

            if ev_t == CdcEventType.ENTITY_UPSERT.value and p.get("entity_status") == "MERGED":
                await self._relational.update_graph_embedding_scalars(
                    target_models,
                    "ENTITY",
                    p["entity_id"],
                    is_active=False,
                    visibility_tier=None,
                    owner_org_codes=None,
                    acl_roles=None,
                    ver_tli=comp.ver_tli,
                    ver_lsn=comp.pg_lsn,
                    ver_seq=comp.ver_seq,
                    force_overwrite=force,
                    entity_status="MERGED",
                )
                continue

            if p.get("scalar_only_change", False):
                if ev_t == CdcEventType.CHUNK_UPSERT.value:
                    updated = await self._relational.update_chunk_embedding_scalars(
                        target_models,
                        p["chunk_id"],
                        is_active=bool(p.get("is_active", True)),
                        doc_category=p["doc_category"],
                        org_code=p["org_code"],
                        visibility_tier=p["visibility_tier"],
                        acl_roles=list(p.get("acl_roles") or []),
                        ver_tli=comp.ver_tli,
                        ver_lsn=comp.pg_lsn,
                        ver_seq=comp.ver_seq,
                        force_overwrite=force,
                    )
                    if updated >= len(target_models):
                        continue
                elif ev_t == CdcEventType.ENTITY_UPSERT.value:
                    updated = await self._relational.update_graph_embedding_scalars(
                        target_models,
                        "ENTITY",
                        p["entity_id"],
                        is_active=p.get("entity_status") != "MERGED",
                        visibility_tier=p.get("visibility_tier"),
                        owner_org_codes=list(p.get("owner_org_codes") or []),
                        acl_roles=list(p.get("acl_roles") or []),
                        ver_tli=comp.ver_tli,
                        ver_lsn=comp.pg_lsn,
                        ver_seq=comp.ver_seq,
                        force_overwrite=force,
                        entity_status=p.get("entity_status"),
                    )
                    if updated >= len(target_models):
                        continue
                elif ev_t == CdcEventType.FACT_UPSERT.value:
                    updated = await self._relational.update_graph_embedding_scalars(
                        target_models,
                        "FACT",
                        p["fact_id"],
                        is_active=True,
                        visibility_tier=p["effective_visibility_tier"],
                        owner_org_codes=list(p.get("owner_org_codes") or []),
                        acl_roles=list(p.get("effective_acl_roles") or []),
                        ver_tli=comp.ver_tli,
                        ver_lsn=comp.pg_lsn,
                        ver_seq=comp.ver_seq,
                        force_overwrite=force,
                    )
                    if updated >= len(target_models):
                        continue

            sem_text = sem_text_by_idx.get(idx)
            if sem_text is None:
                continue

            for model_id in target_models:
                vec = precomputed_vecs[model_id].get(idx)
                if vec is None:
                    vec = (await self._spi.embed_passages_offline([sem_text], model_id=model_id))[0]
                if ev_t == CdcEventType.CHUNK_UPSERT.value:
                    await self._relational.upsert_chunk_embeddings(
                        [
                            ChunkEmbeddingRecord(
                                model_id=model_id,
                                chunk_id=p["chunk_id"],
                                embedding=vec,
                                doc_category=p["doc_category"],
                                org_code=p["org_code"],
                                visibility_tier=p["visibility_tier"],
                                acl_roles=list(p.get("acl_roles") or []),
                                is_active=bool(p.get("is_active", True)),
                                ver_tli=comp.ver_tli,
                                ver_lsn=comp.pg_lsn,
                                ver_seq=comp.ver_seq,
                                updated_at=now,
                            )
                        ],
                        force_overwrite=force,
                    )
                elif ev_t == CdcEventType.ENTITY_UPSERT.value:
                    await self._relational.upsert_graph_embeddings(
                        [
                            GraphEmbeddingRecord(
                                model_id=model_id,
                                target_type="ENTITY",
                                target_id=p["entity_id"],
                                semantic_text=sem_text,
                                embedding=vec,
                                type_filter_code=p["entity_type"],
                                visibility_tier=p.get("visibility_tier", "PUBLIC_FULL"),
                                owner_org_codes=list(p.get("owner_org_codes") or []),
                                acl_roles=list(p.get("acl_roles") or []),
                                is_active=p.get("entity_status") != "MERGED",
                                ver_tli=comp.ver_tli,
                                ver_lsn=comp.pg_lsn,
                                ver_seq=comp.ver_seq,
                                updated_at=now,
                                entity_status=p.get("entity_status", "VERIFIED"),
                            )
                        ],
                        force_overwrite=force,
                    )
                elif ev_t == CdcEventType.FACT_UPSERT.value:
                    await self._relational.upsert_graph_embeddings(
                        [
                            GraphEmbeddingRecord(
                                model_id=model_id,
                                target_type="FACT",
                                target_id=p["fact_id"],
                                semantic_text=sem_text,
                                embedding=vec,
                                type_filter_code=p["rel_type"],
                                visibility_tier=p["effective_visibility_tier"],
                                owner_org_codes=list(p.get("owner_org_codes") or []),
                                acl_roles=list(p.get("effective_acl_roles") or []),
                                is_active=(p.get("valid_to") is None)
                                and (not p.get("is_masked", False)),
                                ver_tli=comp.ver_tli,
                                ver_lsn=comp.pg_lsn,
                                ver_seq=comp.ver_seq,
                                updated_at=now,
                            )
                        ],
                        force_overwrite=force,
                    )

    async def poll_all_partitions_once(self, max_per_partition: int = 200) -> int:
        processed = 0
        for pid in range(self._settings.sync_cdc_partitions):
            batch = await self._bus.poll_cdc_partition(
                CONSUMER_GROUP_VECTOR, pid, max_records=max_per_partition
            )
            if not batch:
                continue
            await self.process_batch_for_models(batch, list(self.write_model_ids))
            processed += len(batch)
            await self._watermarks.report_partition_lsn("doc", pid, batch[-1].lsn_hex)
            ack_fn = getattr(self._bus, "ack_cdc_partition", None)
            if callable(ack_fn):
                await ack_fn(CONSUMER_GROUP_VECTOR, pid)
        return processed
