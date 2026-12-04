"""Bi-temporal segmentation, authority rank arbitration, visibility aggregation & CDC helpers (SPEC-003 §4)."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from kanonrag.core.codecs.ids import compute_bucket_id, jcs_canonicalize, make_fact_id
from kanonrag.core.domain.enums import (
    VISIBILITY_RANK,
    CdcEventType,
    ExclusivityMode,
    ReviewTriggerReason,
    VisibilityTier,
)
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import (
    CdcEventEnvelope,
    ChunkRecord,
    EntityRecord,
    FactRecord,
    OntologySchemaRule,
)
from kanonrag.storage.ports.interfaces import RelationalTxPort


@dataclass(slots=True)
class CandidateFactInput:
    subj_entity_id: str
    obj_entity_id: str
    rel_type: str
    rel_sub_type: str = ""
    external_biz_key: str = ""
    rel_props: dict[str, Any] = field(default_factory=dict)
    source_channel: str = "STRUCTURED_SYNC"
    authority_rank: int = 100
    source_chunk_ids: list[str] = field(default_factory=list)
    verbatim_quote: str | None = None
    table_cell_ref: dict[str, Any] | None = None
    confidence: float = 1.0
    report_publish_date: date | None = None
    valid_from: date = field(default_factory=date.today)
    valid_to: date | None = None
    base_visibility_tier: str = VisibilityTier.PUBLIC_FULL.value
    base_owner_org_codes: list[str] = field(default_factory=list)
    base_acl_roles: list[str] = field(default_factory=list)
    source_doc_id: str | None = None


@dataclass(slots=True)
class TxOpCounter:
    seq: int = 0

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq


def intervals_overlap(
    a_from: date, a_to: date | None, b_from: date, b_to: date | None
) -> bool:
    a_end = a_to or date.max
    b_end = b_to or date.max
    return max(a_from, b_from) < min(a_end, b_end)


def _merge_chunk_evidence_maps(
    existing_map: dict[str, dict[str, Any]] | None,
    cand: CandidateFactInput,
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = (
        copy.deepcopy(existing_map) if existing_map else {}
    )
    if cand.source_chunk_ids:
        if cand.verbatim_quote is not None or cand.table_cell_ref is not None:
            for cid in cand.source_chunk_ids:
                prev_ev = merged.get(cid) or {}
                merged[cid] = {
                    "verbatim_quote": cand.verbatim_quote
                    if cand.verbatim_quote is not None
                    else prev_ev.get("verbatim_quote"),
                    "table_cell_ref": copy.deepcopy(cand.table_cell_ref)
                    if cand.table_cell_ref is not None
                    else copy.deepcopy(prev_ev.get("table_cell_ref")),
                }
    elif cand.source_channel == "STRUCTURED_SYNC" and (
        cand.verbatim_quote is not None or cand.table_cell_ref is not None
    ):
        merged["__structured__"] = {
            "verbatim_quote": cand.verbatim_quote,
            "table_cell_ref": copy.deepcopy(cand.table_cell_ref),
        }
    return merged


def aggregate_fact_visibility(
    *,
    source_channel: str,
    base_tier: str | None,
    base_orgs: list[str],
    base_roles: list[str],
    active_chunks: list[ChunkRecord],
    fallback: tuple[str, list[str], list[str]] | None = None,
    has_structured_support: bool = False,
) -> tuple[str, list[str], list[str]]:
    """Aggregate visibility across all active supporting sources per SPEC-003 §4 Step 3."""
    sources: list[tuple[str, list[str], list[str]]] = []
    if (has_structured_support or source_channel == "STRUCTURED_SYNC") and base_tier:
        sources.append((base_tier, list(base_orgs), list(base_roles)))
    for c in active_chunks:
        if c.is_active:
            sources.append((c.visibility_tier, [c.org_code], list(c.acl_roles)))

    if not sources:
        if fallback is not None:
            return fallback
        return (base_tier or VisibilityTier.PUBLIC_FULL.value, sorted(set(base_orgs)), sorted(set(base_roles)))

    best_tier = max((s[0] for s in sources), key=lambda t: VISIBILITY_RANK.get(t, 1))
    orgs = sorted({o for _, olist, _ in sources for o in olist if o})
    roles = sorted({r for _, _, rlist in sources for r in rlist if r})
    return best_tier, orgs, roles


def derive_entity_visibility(
    entity: EntityRecord,
    related_facts: list[FactRecord],
    doc_visibility: tuple[str, list[str], list[str]] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Compute entity-level vector visibility triplet per SPEC-003 §4 Step 4."""
    if entity.entity_type in ("PolicyDoc", "Clause") and doc_visibility is not None:
        return doc_visibility
    if entity.entity_status == "PROVISIONAL":
        unmasked = [f for f in related_facts if not f.is_masked]
        if unmasked:
            best_tier = max(
                (f.effective_visibility_tier for f in unmasked),
                key=lambda t: VISIBILITY_RANK.get(t, 1),
            )
            orgs = sorted({o for f in unmasked for o in f.owner_org_codes})
            roles = sorted({r for f in unmasked for r in f.effective_acl_roles})
            return best_tier, orgs, roles
        if doc_visibility is not None:
            return doc_visibility
        return VisibilityTier.STRICT_ISOLATED.value, [], []
    return VisibilityTier.PUBLIC_FULL.value, [], []


def build_entity_cdc_envelope(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    entity: EntityRecord,
    vis_triplet: tuple[str, list[str], list[str]],
    *,
    scalar_only_change: bool = False,
) -> CdcEventEnvelope:
    seq = op_counter.next_seq()
    tli, lsn_str, _, lsn_hex = tx.allocate_lsn(seq)
    entity.ver_tli, entity.ver_lsn, entity.ver_seq = tli, lsn_str, seq
    tier, orgs, roles = vis_triplet
    return CdcEventEnvelope(
        event_id=f"evt_{lsn_hex}",
        event_type=CdcEventType.ENTITY_UPSERT.value,
        routing_key=entity.entity_id,
        ver_tli=tli,
        ver_lsn=lsn_str,
        ver_seq=seq,
        lsn_hex=lsn_hex,
        force_idempotent_overwrite=False,
        emitted_at_ms=int(time.time() * 1000),
        payload={
            "entity_id": entity.entity_id,
            "entity_type": entity.entity_type,
            "canonical_name": entity.canonical_name,
            "normalized_aliases": list(entity.normalized_aliases),
            "cert_no_masked": entity.cert_no_masked,
            "risk_status": entity.risk_status,
            "entity_status": entity.entity_status,
            "merged_into_id": entity.merged_into_id,
            "visibility_tier": tier,
            "owner_org_codes": orgs,
            "acl_roles": roles,
            "bucket_id": compute_bucket_id(entity.entity_id),
            "scalar_only_change": scalar_only_change,
        },
    )


def build_fact_cdc_envelope(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    fact: FactRecord,
    subj_name: str,
    obj_name: str,
    *,
    scalar_only_change: bool = False,
    old_endpoints: tuple[str, str] | None = None,
) -> CdcEventEnvelope:
    seq = op_counter.next_seq()
    tli, lsn_str, _, lsn_hex = tx.allocate_lsn(seq)
    fact.ver_tli, fact.ver_lsn, fact.ver_seq = tli, lsn_str, seq

    is_active_edge = (fact.valid_to is None) and (not fact.is_masked)
    ev_type = CdcEventType.FACT_UPSERT.value if is_active_edge else CdcEventType.FACT_ARCHIVE.value

    if old_endpoints is not None:
        old_subj, old_obj = old_endpoints
        routing_key = (
            old_obj if fact.exclusivity_mode == ExclusivityMode.TARGET_EXCLUSIVE.value else old_subj
        )
    else:
        routing_key = (
            fact.obj_entity_id
            if fact.exclusivity_mode == ExclusivityMode.TARGET_EXCLUSIVE.value
            else fact.subj_entity_id
        )

    return CdcEventEnvelope(
        event_id=f"evt_{lsn_hex}",
        event_type=ev_type,
        routing_key=routing_key,
        ver_tli=tli,
        ver_lsn=lsn_str,
        ver_seq=seq,
        lsn_hex=lsn_hex,
        force_idempotent_overwrite=False,
        emitted_at_ms=int(time.time() * 1000),
        payload={
            "fact_id": fact.fact_id,
            "subj_entity_id": fact.subj_entity_id,
            "subj_canonical_name": subj_name,
            "obj_entity_id": fact.obj_entity_id,
            "obj_canonical_name": obj_name,
            "old_endpoints": list(old_endpoints) if old_endpoints else None,
            "rel_type": fact.rel_type,
            "rel_sub_type": fact.rel_sub_type,
            "external_biz_key": fact.external_biz_key,
            "exclusivity_mode": fact.exclusivity_mode,
            "rel_props": copy.deepcopy(fact.rel_props),
            "authority_rank": fact.authority_rank,
            "confidence": fact.confidence,
            "source_chunk_ids": list(fact.source_chunk_ids),
            "valid_from": fact.valid_from.isoformat(),
            "valid_to": fact.valid_to.isoformat() if fact.valid_to else None,
            "is_masked": fact.is_masked,
            "effective_visibility_tier": fact.effective_visibility_tier,
            "owner_org_codes": list(fact.owner_org_codes),
            "effective_acl_roles": list(fact.effective_acl_roles),
            "bucket_id": compute_bucket_id(fact.fact_id),
            "scalar_only_change": scalar_only_change,
        },
    )


async def resolve_tx_merge_chain(tx: RelationalTxPort, entity_id: str, max_hops: int = 8) -> str:
    cur = entity_id
    seen: set[str] = set()
    for _ in range(max_hops + 1):
        if cur in seen:
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message=f"Cycle detected in entity merge chain at {cur}",
            )
        seen.add(cur)
        ent = await tx.get_entity(cur)
        if ent is None or ent.entity_status != "MERGED" or not ent.merged_into_id:
            return cur
        cur = ent.merged_into_id
    raise KanonError(
        code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
        message=f"Entity merge redirect chain exceeded {max_hops} hops",
    )


def _is_scalar_only_fact_diff(old: FactRecord, new_props: dict[str, Any], new_to: date | None) -> bool:
    return (
        jcs_canonicalize(old.rel_props) == jcs_canonicalize(new_props)
        and old.valid_to == new_to
    )


async def apply_bitemporal_facts_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    candidates: list[CandidateFactInput],
    locked_entities: dict[str, EntityRecord],
    ontology_rules: dict[str, OntologySchemaRule],
    tx_now: datetime,
    *,
    renamed_entity_ids: set[str] | None = None,
) -> tuple[int, int, int, int]:
    """Execute SPEC-003 §4 Step 2~4 bi-temporal segmentation & authority arbitration.

    Returns: (upserted_fact_count, truncated_fact_count, suppressed_to_review_count, actual_closed_preexisting)
    """
    renamed_ids = renamed_entity_ids or set()
    ordered = sorted(candidates, key=lambda c: (c.valid_from, c.authority_rank))
    upserted_cnt = 0
    truncated_cnt = 0
    suppressed_cnt = 0
    actual_closed_preexisting = 0

    for cand in ordered:
        if cand.valid_to is not None and cand.valid_to <= cand.valid_from:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"valid_to ({cand.valid_to}) must be > valid_from ({cand.valid_from})",
            )

        rule = ontology_rules.get(cand.rel_type)
        if rule is None:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"Unsupported rel_type: {cand.rel_type!r}",
            )

        subj_ent = locked_entities.get(cand.subj_entity_id)
        obj_ent = locked_entities.get(cand.obj_entity_id)
        if subj_ent is None or obj_ent is None:
            raise KanonError(
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message=f"Referenced entity missing: {cand.subj_entity_id} -> {cand.obj_entity_id}",
            )

        excl_mode = rule.resolve_exclusivity(cand.rel_sub_type)
        subj_id, obj_id = cand.subj_entity_id, cand.obj_entity_id
        if excl_mode == ExclusivityMode.SYMMETRIC_EXCLUSIVE.value:
            if subj_id == obj_id:
                raise KanonError(
                    code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                    message="SYMMETRIC_EXCLUSIVE relation cannot form self-loop",
                )
            if subj_id > obj_id:
                subj_id, obj_id = obj_id, subj_id
                subj_ent, obj_ent = obj_ent, subj_ent

        if (
            subj_ent.entity_type not in rule.allowed_subj_types
            or obj_ent.entity_type not in rule.allowed_obj_types
        ):
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message=(
                    f"Ontology domain/range violation: {subj_ent.entity_type} "
                    f"-[{cand.rel_type}]-> {obj_ent.entity_type}"
                ),
            )

        active_chunks_map = await tx.get_chunks_by_ids(cand.source_chunk_ids)
        active_chunks = [c for c in active_chunks_map.values() if c.is_active]

        # Branch A: Non-exclusive relations (mode == 'NONE')
        if excl_mode == ExclusivityMode.NONE.value:
            fid = make_fact_id(
                subj_id,
                cand.rel_type,
                cand.rel_sub_type,
                obj_id,
                cand.external_biz_key,
                cand.valid_from,
                excl_mode,
            )
            existing = await tx.find_non_exclusive_fact(
                fid,
                subj_id,
                obj_id,
                cand.rel_type,
                cand.rel_sub_type,
                cand.external_biz_key,
                cand.valid_from,
            )
            if existing is None:
                is_struct = cand.source_channel == "STRUCTURED_SYNC"
                eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
                    source_channel=cand.source_channel,
                    base_tier=cand.base_visibility_tier,
                    base_orgs=cand.base_owner_org_codes,
                    base_roles=cand.base_acl_roles,
                    active_chunks=active_chunks,
                    has_structured_support=is_struct,
                )
                new_fact = FactRecord(
                    fact_id=fid,
                    subj_entity_id=subj_id,
                    obj_entity_id=obj_id,
                    rel_type=cand.rel_type,
                    rel_sub_type=cand.rel_sub_type,
                    external_biz_key=cand.external_biz_key,
                    exclusivity_mode=excl_mode,
                    rel_props=copy.deepcopy(cand.rel_props),
                    source_channel=cand.source_channel,
                    authority_rank=cand.authority_rank,
                    source_chunk_ids=sorted(set(cand.source_chunk_ids)),
                    verbatim_quote=cand.verbatim_quote,
                    table_cell_ref=copy.deepcopy(cand.table_cell_ref),
                    confidence=cand.confidence,
                    report_publish_date=cand.report_publish_date,
                    valid_from=cand.valid_from,
                    valid_to=cand.valid_to,
                    is_masked=False,
                    effective_visibility_tier=eff_tier,
                    owner_org_codes=eff_orgs,
                    effective_acl_roles=eff_roles,
                    ver_tli=1,
                    ver_lsn="0/1",
                    ver_seq=1,
                    ingested_at=tx_now,
                    invalidated_at=tx_now if cand.valid_to is not None else None,
                    base_visibility_tier=cand.base_visibility_tier if is_struct else None,
                    base_owner_org_codes=list(cand.base_owner_org_codes) if is_struct else [],
                    base_acl_roles=list(cand.base_acl_roles) if is_struct else [],
                    has_structured_support=is_struct,
                    chunk_evidence_map=_merge_chunk_evidence_maps(None, cand),
                )
                env = build_fact_cdc_envelope(
                    tx, op_counter, new_fact, subj_ent.canonical_name, obj_ent.canonical_name
                )
                await tx.upsert_fact(new_fact)
                await tx.emit_cdc_event(env)
                upserted_cnt += 1
            else:
                if cand.authority_rank < existing.authority_rank:
                    # Low-rank doc extraction merely adding supporting chunks without mutating props/valid_to
                    only_chunks = (
                        cand.source_channel != "STRUCTURED_SYNC"
                        and bool(cand.source_chunk_ids)
                        and (not cand.rel_props or cand.rel_props == existing.rel_props)
                        and (cand.valid_to is None or cand.valid_to == existing.valid_to)
                    )
                    if only_chunks:
                        has_struct = (
                            existing.has_structured_support
                            or existing.source_channel == "STRUCTURED_SYNC"
                        )
                        merged_cids = sorted(set(existing.source_chunk_ids) | set(cand.source_chunk_ids))
                        all_chks = await tx.get_chunks_by_ids(merged_cids)
                        eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
                            source_channel="STRUCTURED_SYNC" if has_struct else existing.source_channel,
                            base_tier=existing.base_visibility_tier or existing.effective_visibility_tier,
                            base_orgs=existing.base_owner_org_codes or existing.owner_org_codes,
                            base_roles=existing.base_acl_roles or existing.effective_acl_roles,
                            active_chunks=[c for c in all_chks.values() if c.is_active],
                            has_structured_support=has_struct,
                        )
                        existing.has_structured_support = has_struct
                        if has_struct:
                            existing.source_channel = "STRUCTURED_SYNC"
                        existing.source_chunk_ids = merged_cids
                        existing.chunk_evidence_map = _merge_chunk_evidence_maps(
                            existing.chunk_evidence_map, cand
                        )
                        existing.verbatim_quote = existing.verbatim_quote or cand.verbatim_quote
                        existing.table_cell_ref = existing.table_cell_ref or copy.deepcopy(
                            cand.table_cell_ref
                        )
                        existing.effective_visibility_tier = eff_tier
                        existing.owner_org_codes = eff_orgs
                        existing.effective_acl_roles = eff_roles
                        scalar_only_co = (
                            subj_id not in renamed_ids and obj_id not in renamed_ids
                        )
                        env = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            existing,
                            subj_ent.canonical_name,
                            obj_ent.canonical_name,
                            scalar_only_change=scalar_only_co,
                        )
                        await tx.upsert_fact(existing)
                        await tx.emit_cdc_event(env)
                        upserted_cnt += 1
                    else:
                        await tx.enqueue_review(
                            doc_id=cand.source_doc_id,
                            chunk_id=cand.source_chunk_ids[0] if cand.source_chunk_ids else None,
                            candidate_json={
                                "subj_entity_id": subj_id,
                                "obj_entity_id": obj_id,
                                "rel_type": cand.rel_type,
                                "rel_sub_type": cand.rel_sub_type,
                                "external_biz_key": cand.external_biz_key,
                                "rel_props": cand.rel_props,
                                "authority_rank": cand.authority_rank,
                                "valid_from": cand.valid_from.isoformat(),
                                "valid_to": cand.valid_to.isoformat() if cand.valid_to else None,
                            },
                            nli_score=cand.confidence,
                            trigger_reason=ReviewTriggerReason.AUTHORITY_RANK_SUPPRESSED.value,
                        )
                        suppressed_cnt += 1
                else:
                    was_active_preexisting = (
                        existing.ingested_at < tx_now
                        and existing.valid_to is None
                        and not existing.is_masked
                    )
                    scalar_only = (
                        _is_scalar_only_fact_diff(existing, cand.rel_props, cand.valid_to)
                        and subj_id not in renamed_ids
                        and obj_id not in renamed_ids
                    )
                    merged_cids = sorted(set(existing.source_chunk_ids) | set(cand.source_chunk_ids))
                    all_chks = await tx.get_chunks_by_ids(merged_cids)
                    cand_is_struct = cand.source_channel == "STRUCTURED_SYNC"
                    prev_is_struct = (
                        existing.has_structured_support
                        or existing.source_channel == "STRUCTURED_SYNC"
                    )
                    has_struct = cand_is_struct or prev_is_struct
                    if cand_is_struct and prev_is_struct:
                        prev_b_tier = (
                            existing.base_visibility_tier or existing.effective_visibility_tier
                        )
                        b_tier: str | None = max(
                            (prev_b_tier, cand.base_visibility_tier),
                            key=lambda t: VISIBILITY_RANK.get(t, 1),
                        )
                        b_orgs = sorted(
                            set(existing.base_owner_org_codes or existing.owner_org_codes)
                            | set(cand.base_owner_org_codes)
                        )
                        b_roles = sorted(
                            set(existing.base_acl_roles or existing.effective_acl_roles)
                            | set(cand.base_acl_roles)
                        )
                    elif cand_is_struct:
                        b_tier = cand.base_visibility_tier
                        b_orgs = list(cand.base_owner_org_codes)
                        b_roles = list(cand.base_acl_roles)
                    elif prev_is_struct:
                        b_tier = existing.base_visibility_tier or existing.effective_visibility_tier
                        b_orgs = list(existing.base_owner_org_codes or existing.owner_org_codes)
                        b_roles = list(existing.base_acl_roles or existing.effective_acl_roles)
                    else:
                        b_tier = None
                        b_orgs = []
                        b_roles = []
                    eff_channel = "STRUCTURED_SYNC" if has_struct else cand.source_channel
                    eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
                        source_channel=eff_channel,
                        base_tier=b_tier or cand.base_visibility_tier,
                        base_orgs=b_orgs or cand.base_owner_org_codes,
                        base_roles=b_roles or cand.base_acl_roles,
                        active_chunks=[c for c in all_chks.values() if c.is_active],
                        has_structured_support=has_struct,
                    )
                    if existing.valid_to is None and cand.valid_to is not None:
                        existing.invalidated_at = tx_now
                        truncated_cnt += 1
                        if was_active_preexisting:
                            actual_closed_preexisting += 1
                    elif cand.valid_to is None and existing.is_masked:
                        existing.is_masked = False
                        existing.invalidated_at = None
                    elif cand.valid_to is None:
                        existing.invalidated_at = None

                    existing.rel_props = copy.deepcopy(cand.rel_props)
                    existing.source_channel = eff_channel
                    existing.has_structured_support = has_struct
                    existing.base_visibility_tier = b_tier
                    existing.base_owner_org_codes = b_orgs
                    existing.base_acl_roles = b_roles
                    existing.authority_rank = cand.authority_rank
                    existing.confidence = cand.confidence
                    existing.valid_to = cand.valid_to
                    existing.source_chunk_ids = merged_cids
                    existing.chunk_evidence_map = _merge_chunk_evidence_maps(
                        existing.chunk_evidence_map, cand
                    )
                    existing.verbatim_quote = cand.verbatim_quote or existing.verbatim_quote
                    existing.table_cell_ref = (
                        copy.deepcopy(cand.table_cell_ref) or existing.table_cell_ref
                    )
                    existing.report_publish_date = (
                        cand.report_publish_date or existing.report_publish_date
                    )
                    existing.effective_visibility_tier = eff_tier
                    existing.owner_org_codes = eff_orgs
                    existing.effective_acl_roles = eff_roles
                    existing.base_visibility_tier = b_tier
                    existing.base_owner_org_codes = list(b_orgs)
                    existing.base_acl_roles = list(b_roles)

                    env = build_fact_cdc_envelope(
                        tx,
                        op_counter,
                        existing,
                        subj_ent.canonical_name,
                        obj_ent.canonical_name,
                        scalar_only_change=scalar_only,
                    )
                    await tx.upsert_fact(existing)
                    await tx.emit_cdc_event(env)
                    upserted_cnt += 1
            continue

        # Branch B: Exclusive relations (`TARGET_EXCLUSIVE` / `SYMMETRIC_EXCLUSIVE`)
        n_from = cand.valid_from
        n_to = cand.valid_to
        n_fid = make_fact_id(
            subj_id,
            cand.rel_type,
            cand.rel_sub_type,
            obj_id,
            cand.external_biz_key,
            n_from,
            excl_mode,
        )

        scope_facts = await tx.list_exclusive_scope_facts(
            excl_mode, subj_id, obj_id, cand.rel_type, cand.rel_sub_type
        )
        # If an entity MERGE previously rewrote endpoints onto `(subj_id, obj_id)` while preserving
        # its pre-merge `fact_id`, match it via `S-0` instead of evicting it via `S-3` (#18).
        merged_same = next(
            (
                e
                for e in scope_facts
                if not e.is_masked
                and e.subj_entity_id == subj_id
                and e.obj_entity_id == obj_id
                and e.rel_type == cand.rel_type
                and e.rel_sub_type == cand.rel_sub_type
                and e.external_biz_key == cand.external_biz_key
                and e.valid_from == n_from
            ),
            None,
        )
        if merged_same is not None:
            n_fid = merged_same.fact_id

        # Historical backfill auto-capping condition (SPEC-003 §4 Step 2.2)
        auto_capped = False
        if n_to is None:
            succ_starts = [
                e.valid_from for e in scope_facts if e.valid_from > n_from and e.fact_id != n_fid
            ]
            if succ_starts:
                n_to = min(succ_starts)
                auto_capped = True

        overlaps = [
            e
            for e in scope_facts
            if intervals_overlap(n_from, n_to, e.valid_from, e.valid_to)
        ]

        # Co-evidencing check for `S-0` same-tuple low-rank document extraction (#6):
        # when the ONLY overlapping exclusive edge is the exact same `(subj, obj, rel, valid_from)` fact
        # and the candidate merely attaches supporting chunks without mutating `rel_props` / `valid_to`,
        # merge chunk evidence & visibility while preserving `authority_rank` and `STRUCTURED_SYNC` channel!
        if (
            len(overlaps) == 1
            and overlaps[0].fact_id == n_fid
            and cand.authority_rank < overlaps[0].authority_rank
            and cand.source_channel != "STRUCTURED_SYNC"
            and bool(cand.source_chunk_ids)
            and (not cand.rel_props or cand.rel_props == overlaps[0].rel_props)
            and (n_to is None or n_to == overlaps[0].valid_to)
        ):
            existing_ex = overlaps[0]
            has_struct_ex = (
                existing_ex.has_structured_support
                or existing_ex.source_channel == "STRUCTURED_SYNC"
            )
            merged_cids_ex = sorted(
                set(existing_ex.source_chunk_ids) | set(cand.source_chunk_ids)
            )
            all_chks_ex = await tx.get_chunks_by_ids(merged_cids_ex)
            eff_tier_ex, eff_orgs_ex, eff_roles_ex = aggregate_fact_visibility(
                source_channel="STRUCTURED_SYNC" if has_struct_ex else existing_ex.source_channel,
                base_tier=existing_ex.base_visibility_tier or existing_ex.effective_visibility_tier,
                base_orgs=existing_ex.base_owner_org_codes or existing_ex.owner_org_codes,
                base_roles=existing_ex.base_acl_roles or existing_ex.effective_acl_roles,
                active_chunks=[c for c in all_chks_ex.values() if c.is_active],
                has_structured_support=has_struct_ex,
            )
            existing_ex.has_structured_support = has_struct_ex
            if has_struct_ex:
                existing_ex.source_channel = "STRUCTURED_SYNC"
                if not existing_ex.base_visibility_tier:
                    existing_ex.base_visibility_tier = existing_ex.effective_visibility_tier
                    existing_ex.base_owner_org_codes = list(existing_ex.owner_org_codes)
                    existing_ex.base_acl_roles = list(existing_ex.effective_acl_roles)
            existing_ex.source_chunk_ids = merged_cids_ex
            existing_ex.chunk_evidence_map = _merge_chunk_evidence_maps(
                existing_ex.chunk_evidence_map, cand
            )
            existing_ex.verbatim_quote = existing_ex.verbatim_quote or cand.verbatim_quote
            existing_ex.table_cell_ref = existing_ex.table_cell_ref or copy.deepcopy(
                cand.table_cell_ref
            )
            existing_ex.effective_visibility_tier = eff_tier_ex
            existing_ex.owner_org_codes = eff_orgs_ex
            existing_ex.effective_acl_roles = eff_roles_ex
            scalar_only_ex = subj_id not in renamed_ids and obj_id not in renamed_ids
            env_ex = build_fact_cdc_envelope(
                tx,
                op_counter,
                existing_ex,
                subj_ent.canonical_name,
                obj_ent.canonical_name,
                scalar_only_change=scalar_only_ex,
            )
            await tx.upsert_fact(existing_ex)
            await tx.emit_cdc_event(env_ex)
            upserted_cnt += 1
            continue

        # Phase 1: Cross-all-overlaps authority rank check (`S-1`)
        if any(cand.authority_rank < e.authority_rank for e in overlaps):
            await tx.enqueue_review(
                doc_id=cand.source_doc_id,
                chunk_id=cand.source_chunk_ids[0] if cand.source_chunk_ids else None,
                candidate_json={
                    "subj_entity_id": subj_id,
                    "obj_entity_id": obj_id,
                    "rel_type": cand.rel_type,
                    "rel_sub_type": cand.rel_sub_type,
                    "external_biz_key": cand.external_biz_key,
                    "rel_props": cand.rel_props,
                    "authority_rank": cand.authority_rank,
                    "valid_from": n_from.isoformat(),
                    "valid_to": n_to.isoformat() if n_to else None,
                },
                nli_score=cand.confidence,
                trigger_reason=ReviewTriggerReason.AUTHORITY_RANK_SUPPRESSED.value,
            )
            suppressed_cnt += 1
            continue

        # Phase 2: Evict/segment non-matching overlapping records (`S-2` .. `S-5`), then upsert `N` (`S-0`)
        n_end = n_to or date.max
        for e in overlaps:
            if e.fact_id == n_fid:
                continue
            e_from = e.valid_from
            e_to = e.valid_to
            e_end = e_to or date.max
            e_subj_ent = locked_entities.get(e.subj_entity_id) or await tx.get_entity(e.subj_entity_id)
            e_obj_ent = locked_entities.get(e.obj_entity_id) or await tx.get_entity(e.obj_entity_id)
            es_name = e_subj_ent.canonical_name if e_subj_ent else e.subj_entity_id
            eo_name = e_obj_ent.canonical_name if e_obj_ent else e.obj_entity_id
            was_active_preexisting = (
                e.ingested_at < tx_now and e.valid_to is None and not e.is_masked
            )

            # S-2: Forward truncation (e_from < n_from < e_end and n_end >= e_end)
            if e_from < n_from < e_end and n_end >= e_end:
                e.valid_to = n_from
                e.invalidated_at = tx_now
                env_e = build_fact_cdc_envelope(tx, op_counter, e, es_name, eo_name)
                await tx.upsert_fact(e)
                await tx.emit_cdc_event(env_e)
                truncated_cnt += 1
                if was_active_preexisting:
                    actual_closed_preexisting += 1

            # S-3: Same-start or full-interval overwrite (n_from <= e_from and n_end >= e_end)
            elif n_from <= e_from and n_end >= e_end:
                e.is_masked = True
                e.invalidated_at = tx_now
                env_e = build_fact_cdc_envelope(tx, op_counter, e, es_name, eo_name)
                await tx.upsert_fact(e)
                await tx.emit_cdc_event(env_e)
                truncated_cnt += 1
                if was_active_preexisting:
                    actual_closed_preexisting += 1

            # S-4: Right-side front truncation (n_from <= e_from < n_to < e_end)
            elif n_to is not None and n_from <= e_from < n_to < e_end:
                orig_e_to = e_to
                e.is_masked = True
                e.invalidated_at = tx_now
                env_mask = build_fact_cdc_envelope(tx, op_counter, e, es_name, eo_name)
                await tx.upsert_fact(e)
                await tx.emit_cdc_event(env_mask)
                truncated_cnt += 1

                right_fid = make_fact_id(
                    e.subj_entity_id,
                    e.rel_type,
                    e.rel_sub_type,
                    e.obj_entity_id,
                    e.external_biz_key,
                    n_to,
                    e.exclusivity_mode,
                )
                right_clone = copy.deepcopy(e)
                right_clone.fact_id = right_fid
                right_clone.is_masked = False
                right_clone.valid_from = n_to
                right_clone.valid_to = orig_e_to
                right_clone.ingested_at = tx_now
                right_clone.invalidated_at = None if orig_e_to is None else tx_now
                env_r = build_fact_cdc_envelope(tx, op_counter, right_clone, es_name, eo_name)
                await tx.upsert_fact(right_clone)
                await tx.emit_cdc_event(env_r)

            # S-5: Interior split (e_from < n_from < n_to < e_end)
            elif n_to is not None and e_from < n_from < n_to < e_end:
                orig_e_to = e_to
                e.valid_to = n_from
                e.invalidated_at = tx_now
                env_l = build_fact_cdc_envelope(tx, op_counter, e, es_name, eo_name)
                await tx.upsert_fact(e)
                await tx.emit_cdc_event(env_l)
                truncated_cnt += 1

                right_fid = make_fact_id(
                    e.subj_entity_id,
                    e.rel_type,
                    e.rel_sub_type,
                    e.obj_entity_id,
                    e.external_biz_key,
                    n_to,
                    e.exclusivity_mode,
                )
                right_clone = copy.deepcopy(e)
                right_clone.fact_id = right_fid
                right_clone.is_masked = False
                right_clone.valid_from = n_to
                right_clone.valid_to = orig_e_to
                right_clone.ingested_at = tx_now
                right_clone.invalidated_at = None if orig_e_to is None else tx_now
                env_r = build_fact_cdc_envelope(tx, op_counter, right_clone, es_name, eo_name)
                await tx.upsert_fact(right_clone)
                await tx.emit_cdc_event(env_r)

        # Upsert `N` (covers fresh insert and `S-0` same-PK / post-merge same-tuple re-entry)
        prev_same = merged_same or await tx.get_fact(n_fid)
        merged_cids = sorted(
            set(cand.source_chunk_ids)
            | (set(prev_same.source_chunk_ids) if prev_same else set())
        )
        all_chks = await tx.get_chunks_by_ids(merged_cids)
        cand_is_struct = cand.source_channel == "STRUCTURED_SYNC"
        prev_is_struct = bool(
            prev_same
            and (
                prev_same.has_structured_support
                or prev_same.source_channel == "STRUCTURED_SYNC"
            )
        )
        has_struct = cand_is_struct or prev_is_struct
        if cand_is_struct and prev_is_struct and prev_same is not None:
            prev_b_tier_n = (
                prev_same.base_visibility_tier or prev_same.effective_visibility_tier
            )
            b_tier_n: str | None = max(
                (prev_b_tier_n, cand.base_visibility_tier),
                key=lambda t: VISIBILITY_RANK.get(t, 1),
            )
            b_orgs_n = sorted(
                set(prev_same.base_owner_org_codes or prev_same.owner_org_codes)
                | set(cand.base_owner_org_codes)
            )
            b_roles_n = sorted(
                set(prev_same.base_acl_roles or prev_same.effective_acl_roles)
                | set(cand.base_acl_roles)
            )
        elif cand_is_struct:
            b_tier_n = cand.base_visibility_tier
            b_orgs_n = list(cand.base_owner_org_codes)
            b_roles_n = list(cand.base_acl_roles)
        elif prev_is_struct and prev_same is not None:
            b_tier_n = prev_same.base_visibility_tier or prev_same.effective_visibility_tier
            b_orgs_n = list(prev_same.base_owner_org_codes or prev_same.owner_org_codes)
            b_roles_n = list(prev_same.base_acl_roles or prev_same.effective_acl_roles)
        else:
            b_tier_n = None
            b_orgs_n = []
            b_roles_n = []
        eff_channel_n = "STRUCTURED_SYNC" if has_struct else cand.source_channel
        eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
            source_channel=eff_channel_n,
            base_tier=b_tier_n or cand.base_visibility_tier,
            base_orgs=b_orgs_n or cand.base_owner_org_codes,
            base_roles=b_roles_n or cand.base_acl_roles,
            active_chunks=[c for c in all_chks.values() if c.is_active],
            has_structured_support=has_struct,
        )
        if prev_same and prev_same.ingested_at < tx_now and prev_same.valid_to is None and not prev_same.is_masked and n_to is not None:
            actual_closed_preexisting += 1
            truncated_cnt += 1

        inv_at = tx_now if (n_to is not None or auto_capped) else None
        n_record = FactRecord(
            fact_id=n_fid,
            subj_entity_id=subj_id,
            obj_entity_id=obj_id,
            rel_type=cand.rel_type,
            rel_sub_type=cand.rel_sub_type,
            external_biz_key=cand.external_biz_key,
            exclusivity_mode=excl_mode,
            rel_props=copy.deepcopy(cand.rel_props),
            source_channel=eff_channel_n,
            authority_rank=cand.authority_rank,
            source_chunk_ids=merged_cids,
            verbatim_quote=cand.verbatim_quote or (prev_same.verbatim_quote if prev_same else None),
            table_cell_ref=copy.deepcopy(cand.table_cell_ref)
            or (prev_same.table_cell_ref if prev_same else None),
            confidence=cand.confidence,
            report_publish_date=cand.report_publish_date
            or (prev_same.report_publish_date if prev_same else None),
            valid_from=n_from,
            valid_to=n_to,
            is_masked=False,
            effective_visibility_tier=eff_tier,
            owner_org_codes=eff_orgs,
            effective_acl_roles=eff_roles,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            ingested_at=prev_same.ingested_at if prev_same else tx_now,
            invalidated_at=inv_at,
            base_visibility_tier=b_tier_n,
            base_owner_org_codes=b_orgs_n,
            base_acl_roles=b_roles_n,
            has_structured_support=has_struct,
            chunk_evidence_map=_merge_chunk_evidence_maps(
                prev_same.chunk_evidence_map if prev_same else None, cand
            ),
        )
        scalar_only = (
            _is_scalar_only_fact_diff(prev_same, cand.rel_props, n_to)
            and subj_id not in renamed_ids
            and obj_id not in renamed_ids
            if prev_same is not None and not prev_same.is_masked
            else False
        )
        env_n = build_fact_cdc_envelope(
            tx,
            op_counter,
            n_record,
            subj_ent.canonical_name,
            obj_ent.canonical_name,
            scalar_only_change=scalar_only,
        )
        await tx.upsert_fact(n_record)
        await tx.emit_cdc_event(env_n)
        upserted_cnt += 1

    return upserted_cnt, truncated_cnt, suppressed_cnt, actual_closed_preexisting
