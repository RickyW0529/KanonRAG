"""Four online data governance transactions: supersede, mask, merge/split & review decision (SPEC-003 §5)."""

from __future__ import annotations

import copy
import re
import secrets
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Any

from kanonrag.core.codecs.crypto import (
    compute_cert_no_hmac,
    encrypt_cert_no,
    mask_cert_no,
    normalize_cert_no,
)
from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    compute_bucket_id,
    extract_entity_owner_orgs,
    extract_marker_fact_ids,
    extract_policy_doc_ids,
    has_internal_alias_prefix,
    has_unindexed_policy_lineage,
    is_own_ext_or_prov_doc_id,
    jcs_canonicalize,
    make_entity_id,
    make_entity_owner_org_marker,
    make_fact_id,
    make_unindexed_policy_marker,
    parse_unindexed_policy_marker_specs,
    parse_unindexed_policy_markers,
    uuid7_hex,
)
from kanonrag.core.domain.enums import (
    CdcEventType,
    DocCategory,
    EntityStatus,
    EntityType,
    ExclusivityMode,
    MergeActionType,
    RelationType,
    ReviewStatus,
    VisibilityTier,
    is_safe_rel_type,
)
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import (
    CdcEventEnvelope,
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    FactRecord,
    OntologySchemaRule,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    DEFAULT_STRICT_FALLBACK_ROLES,
    CandidateFactInput,
    TxOpCounter,
    _resolve_existing_base_triplet,
    aggregate_fact_visibility,
    apply_bitemporal_facts_in_tx,
    build_entity_cdc_envelope,
    build_fact_cdc_envelope,
    cap_visibility_by_policy_endpoints,
    collect_fact_owner_orgs_in_tx,
    compute_policy_entity_visibility_and_mask,
    derive_marker_spec_visibility,
    does_org_own_fact_in_tx,
    does_org_solely_own_fact_in_tx,
    emit_entity_cdc_with_backing_doc_in_tx,
    expand_marker_specs_for_entity,
    extend_entity_facts_with_marker_fids_in_tx,
    filter_facts_for_entity_owners,
    intervals_overlap,
    is_marker_spec_allowed_for_org,
    is_policy_entity_fact_dependent_in_tx,
    is_provisional_entity_allowed_for_org_in_tx,
    requires_cross_org_masked_ownership_guard,
    resolve_policy_backing_doc_in_tx,
    resolve_primary_owner_orgs_for_entity,
    resolve_tx_merge_chain,
)
from kanonrag.storage.ports.interfaces import RelationalTxPort


def _has_acl_evidence_slots(f: FactRecord) -> bool:
    if not f.chunk_evidence_map:
        return False
    return any(
        isinstance(k, str) and (k.startswith("__acl__:") or k == "__structured__")
        for k in f.chunk_evidence_map
    )


async def _compute_uncapped_fact_visibility_in_tx(
    tx: RelationalTxPort,
    f: FactRecord,
) -> tuple[str, list[str], list[str]]:
    cmap = await tx.get_chunks_by_ids(f.source_chunk_ids) if f.source_chunk_ids else {}
    active_chks = [c for c in cmap.values() if c.is_active]
    has_st = f.has_structured_support or f.source_channel == "STRUCTURED_SYNC"
    use_base = has_st or (
        not f.source_chunk_ids
        and (f.base_visibility_tier is not None or _has_acl_evidence_slots(f))
    )
    if f.valid_to is not None and not active_chks and not use_base and cmap:
        eff_chks = [replace(c, is_active=True) for c in cmap.values()]
    else:
        eff_chks = active_chks
    eb_tier, eb_orgs, eb_roles = _resolve_existing_base_triplet(f)
    return aggregate_fact_visibility(
        source_channel="STRUCTURED_SYNC" if has_st else f.source_channel,
        base_tier=eb_tier if use_base else None,
        base_orgs=eb_orgs if use_base else [],
        base_roles=eb_roles if use_base else [],
        active_chunks=eff_chks,
        fallback=(
            (eb_tier, eb_orgs, eb_roles)
            if use_base
            else (
                f.effective_visibility_tier,
                list(f.owner_org_codes),
                list(f.effective_acl_roles),
            )
        ),
        has_structured_support=use_base,
    )


async def _recompute_and_cap_fact_visibility_in_tx(
    tx: RelationalTxPort,
    f: FactRecord,
    locked: dict[str, EntityRecord],
) -> tuple[str, list[str], list[str]]:
    eff_t, eff_o, eff_r = await _compute_uncapped_fact_visibility_in_tx(tx, f)
    if not f.source_chunk_ids and f.base_visibility_tier is None and not _has_acl_evidence_slots(f):
        f.base_visibility_tier = eff_t
        f.base_owner_org_codes = list(eff_o)
        f.base_acl_roles = list(eff_r)
    s_ent = locked.get(f.subj_entity_id) or await tx.get_entity(f.subj_entity_id)
    o_ent = locked.get(f.obj_entity_id) or await tx.get_entity(f.obj_entity_id)
    eff_t, eff_o, eff_r = await cap_visibility_by_policy_endpoints(
        tx,
        s_ent,
        o_ent,
        (eff_t, eff_o, eff_r),
    )
    f.effective_visibility_tier = eff_t
    f.owner_org_codes = eff_o
    f.effective_acl_roles = eff_r
    return eff_t, eff_o, eff_r


async def expand_transitive_policy_lock_eids_in_tx(
    tx: RelationalTxPort,
    seed_entity_ids: Iterable[str],
    *,
    include_exclusive_neighbors: bool = False,
) -> set[str]:
    """Expand lock set transitively across merge chains and connected PolicyDoc/Clause components."""
    lock_set: set[str] = {eid for eid in seed_entity_ids if eid}
    queue: list[str] = sorted(lock_set)
    visited_policy: set[str] = set()
    visited_excl: set[str] = set()
    idx = 0
    while idx < len(queue):
        eid = queue[idx]
        idx += 1
        ent = await tx.get_entity(eid)
        if ent is None:
            continue
        if ent.entity_status == EntityStatus.MERGED.value and ent.merged_into_id:
            res_eid = await resolve_tx_merge_chain(tx, eid)
            if res_eid not in lock_set:
                lock_set.add(res_eid)
                queue.append(res_eid)
            continue
        if ent.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
            if include_exclusive_neighbors and eid not in visited_excl:
                visited_excl.add(eid)
                for ef in await tx.list_facts_for_entity(eid):
                    if not ef.is_masked and ef.exclusivity_mode in (
                        ExclusivityMode.TARGET_EXCLUSIVE.value,
                        ExclusivityMode.SYMMETRIC_EXCLUSIVE.value,
                    ):
                        for ep_id in (ef.subj_entity_id, ef.obj_entity_id):
                            if ep_id not in lock_set:
                                lock_set.add(ep_id)
                                queue.append(ep_id)
            continue
        if eid in visited_policy:
            continue
        visited_policy.add(eid)
        for pf in await tx.list_facts_for_entity(eid):
            if pf.is_masked:
                continue
            for ep_id in (pf.subj_entity_id, pf.obj_entity_id):
                if ep_id not in lock_set:
                    lock_set.add(ep_id)
                    queue.append(ep_id)
    return lock_set


async def recap_dependent_policy_facts_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    locked_ents: dict[str, EntityRecord],
    seed_entity_ids: Iterable[str] | None = None,
    *,
    force_policy_eids: set[str] | None = None,
    skip_cdc_fids: set[str] | None = None,
) -> tuple[set[str], set[str]]:
    """Re-cap surviving facts touching dependent/forced `PolicyDoc`/`Clause` entities via greatest fixed point."""
    queue: list[str] = sorted(
        (set(seed_entity_ids) if seed_entity_ids is not None else set(locked_ents.keys()))
        | set(force_policy_eids or ())
    )
    visited_eids: set[str] = set(queue)
    ep_cache: dict[str, EntityRecord] = {}
    for eid in list(locked_ents.keys()):
        cur_le = await tx.get_entity(eid)
        if cur_le is not None:
            locked_ents[eid] = cur_le
            ep_cache[eid] = cur_le

    impacted_pol_eids: set[str] = set()
    component_facts: dict[str, FactRecord] = {}

    idx = 0
    while idx < len(queue):
        eid = queue[idx]
        idx += 1
        ent = ep_cache.get(eid) or await tx.get_entity(eid)
        if ent is None:
            continue
        ep_cache[eid] = ent
        if ent.entity_status == EntityStatus.MERGED.value:
            res_eid = await resolve_tx_merge_chain(tx, eid)
            if res_eid != eid and res_eid not in visited_eids:
                visited_eids.add(res_eid)
                queue.append(res_eid)
            continue
        if ent.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
            continue

        before_al = list(ent.normalized_aliases)
        is_dep = await is_policy_entity_fact_dependent_in_tx(tx, ent)
        is_forced = bool(force_policy_eids and eid in force_policy_eids)
        if ent.normalized_aliases != before_al and eid in locked_ents:
            await tx.upsert_entity(ent)
            locked_ents[eid] = ent
            ep_cache[eid] = ent
            impacted_pol_eids.add(eid)
        if not is_dep and not is_forced:
            continue

        impacted_pol_eids.add(eid)
        for ef in await tx.list_facts_for_entity(eid):
            if ef.is_masked:
                continue
            component_facts.setdefault(ef.fact_id, ef)
            for ep_id in (ef.subj_entity_id, ef.obj_entity_id):
                if ep_id not in ep_cache:
                    loaded_ep = await tx.get_entity(ep_id)
                    if loaded_ep is not None:
                        ep_cache[ep_id] = loaded_ep
                if ep_id not in visited_eids:
                    visited_eids.add(ep_id)
                    queue.append(ep_id)

    if not component_facts:
        return set(), impacted_pol_eids

    orig_triplets: dict[str, tuple[str, list[str], list[str]]] = {}
    uncapped_triplets: dict[str, tuple[str, list[str], list[str]]] = {}
    for fid in sorted(component_facts):
        ef = component_facts[fid]
        orig_tr = (
            ef.effective_visibility_tier,
            list(ef.owner_org_codes),
            list(ef.effective_acl_roles),
        )
        orig_triplets[fid] = orig_tr
        unc_tr = await _compute_uncapped_fact_visibility_in_tx(tx, ef)
        if not ef.source_chunk_ids and ef.base_visibility_tier is None and not _has_acl_evidence_slots(ef):
            ef.base_visibility_tier = unc_tr[0]
            ef.base_owner_org_codes = list(unc_tr[1])
            ef.base_acl_roles = list(unc_tr[2])
        uncapped_triplets[fid] = unc_tr
        if unc_tr != orig_tr:
            ef.effective_visibility_tier = unc_tr[0]
            ef.owner_org_codes = list(unc_tr[1])
            ef.effective_acl_roles = list(unc_tr[2])
            await tx.upsert_fact(ef)

    for _ in range(max(4, len(impacted_pol_eids) + 2)):
        changed_in_pass = False
        for fid in sorted(component_facts):
            ef = component_facts[fid]
            if ef.subj_entity_id not in ep_cache or ef.obj_entity_id not in ep_cache:
                continue
            cur_tr = (
                ef.effective_visibility_tier,
                list(ef.owner_org_codes),
                list(ef.effective_acl_roles),
            )
            unc_tr = uncapped_triplets[fid]
            capped_tr = await cap_visibility_by_policy_endpoints(
                tx,
                ep_cache[ef.subj_entity_id],
                ep_cache[ef.obj_entity_id],
                (unc_tr[0], list(unc_tr[1]), list(unc_tr[2])),
            )
            if capped_tr != cur_tr:
                ef.effective_visibility_tier = capped_tr[0]
                ef.owner_org_codes = list(capped_tr[1])
                ef.effective_acl_roles = list(capped_tr[2])
                await tx.upsert_fact(ef)
                changed_in_pass = True
        if not changed_in_pass:
            break

    recapped_fids: set[str] = set()
    skip_set = skip_cdc_fids or set()
    for fid in sorted(component_facts):
        ef = component_facts[fid]
        final_tr = (
            ef.effective_visibility_tier,
            list(ef.owner_org_codes),
            list(ef.effective_acl_roles),
        )
        if final_tr != orig_triplets[fid]:
            recapped_fids.add(fid)
            if fid not in skip_set and ef.subj_entity_id in ep_cache and ef.obj_entity_id in ep_cache:
                env_ef = build_fact_cdc_envelope(
                    tx,
                    op_counter,
                    ef,
                    ep_cache[ef.subj_entity_id].canonical_name,
                    ep_cache[ef.obj_entity_id].canonical_name,
                    scalar_only_change=False,
                )
                await tx.upsert_fact(ef)
                await tx.emit_cdc_event(env_ef)

    return recapped_fids, impacted_pol_eids


_COMPANY_SUFFIX_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9]{2,24}?)(?:股份有限公司|有限责任公司|集团有限公司|控股有限公司|有限公司|集团)"
)
_ABOUT_PROPER_RE = re.compile(
    r"关于([\u4e00-\u9fffA-Za-z0-9]{2,20}?)(?:项目|授信|贷款|担保|尽调|稽核|调查|风险|违约|的)"
)
_GENERIC_STEMS = frozenset({"企业", "公司", "客户", "机构", "商业银行", "本行", "关联方", "集团授信"})


def extract_sensitive_stems(text: str) -> list[str]:
    stems: list[str] = []
    for rx in (_COMPANY_SUFFIX_RE, _ABOUT_PROPER_RE):
        for m in rx.finditer(text):
            cand = m.group(1).strip()
            for prefix in ("关于", "针对", "对"):
                if cand.startswith(prefix) and len(cand) - len(prefix) >= 2:
                    cand = cand[len(prefix) :]
            if len(cand) >= 2 and not cand.startswith("某") and cand not in _GENERIC_STEMS:
                stems.append(cand)
                if len(cand) >= 4:
                    stems.append(cand[:4])
    return stems


_FORBIDDEN_MC_ACL_KEYS: frozenset[str] = frozenset(
    {"effective_visibility_tier", "owner_org_codes", "effective_acl_roles"}
)
_ALLOWED_MC_KEYS: frozenset[str] = frozenset(
    {
        "subj_name",
        "obj_name",
        "subj_entity_id",
        "obj_entity_id",
        "subj_type",
        "obj_type",
        "subj_cert_no",
        "obj_cert_no",
        "rel_type",
        "rel_sub_type",
        "external_biz_key",
        "rel_props",
        "verbatim_quote",
        "table_cell_ref",
        "co_occurring_org_entity_ids",
        "authority_rank",
        "valid_from",
        "valid_to",
        "evidence_type",
    }
)


def validate_modified_candidate_fields(mc: Any) -> None:
    """Strictly validate every field & type in `modified_candidate` (`400 INVALID_ARGUMENT` on violation)."""
    if not isinstance(mc, dict) or len(mc) == 0:
        raise ValueError("modified_candidate must be a non-empty JSON object")
    forbidden_acl = _FORBIDDEN_MC_ACL_KEYS & set(mc.keys())
    if forbidden_acl:
        raise ValueError(
            f"modified_candidate cannot override ACL security fields: {sorted(forbidden_acl)}"
        )
    unknown = set(mc.keys()) - _ALLOWED_MC_KEYS
    if unknown:
        raise ValueError(f"Unsupported fields in modified_candidate: {sorted(unknown)}")

    for nk in ("subj_name", "obj_name"):
        if nk in mc:
            v = mc[nk]
            if not isinstance(v, str) or not v.strip() or len(v) > 256:
                raise ValueError(f"{nk} in modified_candidate must be a non-empty string (<=256 chars)")
            if has_internal_alias_prefix(v):
                raise ValueError(
                    f"{nk} in modified_candidate cannot start with a reserved internal alias prefix"
                )

    for ik in ("subj_entity_id", "obj_entity_id"):
        if ik in mc:
            v = mc[ik]
            if not isinstance(v, str) or not v.strip() or len(v) > 64:
                raise ValueError(f"{ik} in modified_candidate must be a non-empty string (<=64 chars)")

    for tk in ("subj_type", "obj_type"):
        if tk in mc:
            v = mc[tk]
            if not isinstance(v, str) or v not in ("Company", "Person", "PolicyDoc", "Clause"):
                raise ValueError(f"Invalid {tk} in modified_candidate: {v!r}")

    for ck in ("subj_cert_no", "obj_cert_no"):
        if ck in mc and mc[ck] is not None:
            raw_c = mc[ck]
            if not isinstance(raw_c, str):
                raise ValueError(f"{ck} in modified_candidate must be a string")
            norm_c = normalize_cert_no(raw_c)
            if not (4 <= len(norm_c) <= 64):
                raise ValueError(
                    f"Normalized {ck} in modified_candidate must be 4..64 characters"
                )

    if "rel_type" in mc:
        rt = mc["rel_type"]
        if not isinstance(rt, str) or not is_safe_rel_type(rt):
            raise ValueError(f"Invalid rel_type in modified_candidate: {rt!r}")

    if "rel_sub_type" in mc and mc["rel_sub_type"] is not None:
        rst = mc["rel_sub_type"]
        if not isinstance(rst, str) or len(rst) > 64:
            raise ValueError("rel_sub_type in modified_candidate must be a string (<=64 chars) or null")

    if "external_biz_key" in mc and mc["external_biz_key"] is not None:
        ebk = mc["external_biz_key"]
        if not isinstance(ebk, str) or len(ebk) > 128:
            raise ValueError("external_biz_key in modified_candidate must be a string (<=128 chars) or null")

    if (
        "verbatim_quote" in mc
        and mc["verbatim_quote"] is not None
        and not isinstance(mc["verbatim_quote"], str)
    ):
        raise ValueError("verbatim_quote in modified_candidate must be a string or null")

    if "rel_props" in mc and mc["rel_props"] is not None:
        if not isinstance(mc["rel_props"], dict):
            raise ValueError("rel_props in modified_candidate must be a JSON object or null")
        jcs_canonicalize(mc["rel_props"])

    if "table_cell_ref" in mc and mc["table_cell_ref"] is not None:
        if not isinstance(mc["table_cell_ref"], dict):
            raise ValueError("table_cell_ref in modified_candidate must be a JSON object or null")
        jcs_canonicalize(mc["table_cell_ref"])

    if "co_occurring_org_entity_ids" in mc and mc["co_occurring_org_entity_ids"] is not None:
        co = mc["co_occurring_org_entity_ids"]
        if not isinstance(co, list) or not all(
            isinstance(x, str) and bool(x.strip()) and len(x) <= 64 for x in co
        ):
            raise ValueError(
                "co_occurring_org_entity_ids in modified_candidate must be a list of non-empty strings or null"
            )

    if "authority_rank" in mc:
        ar = mc["authority_rank"]
        if isinstance(ar, bool) or not isinstance(ar, int) or not (1 <= ar <= 100):
            raise ValueError("authority_rank in modified_candidate must be an integer 1..100")

    if "evidence_type" in mc and mc["evidence_type"] is not None:
        ev_t = mc["evidence_type"]
        if not isinstance(ev_t, str) or ev_t not in ("TEXT_QUOTE", "TABLE_CELL"):
            raise ValueError("evidence_type in modified_candidate must be 'TEXT_QUOTE' or 'TABLE_CELL'")

    vf_m: date | None = None
    if "valid_from" in mc:
        vf_raw = mc["valid_from"]
        if not isinstance(vf_raw, str) or not vf_raw.strip():
            raise ValueError("valid_from in modified_candidate must be a valid ISO date string")
        vf_m = date.fromisoformat(vf_raw.strip())

    if "valid_to" in mc and mc["valid_to"] is not None:
        vt_raw = mc["valid_to"]
        if not isinstance(vt_raw, str) or not vt_raw.strip():
            raise ValueError("valid_to in modified_candidate must be a valid ISO date string or null")
        vt_m = date.fromisoformat(vt_raw.strip())
        if vf_m is not None and vt_m <= vf_m:
            raise ValueError("valid_to must be > valid_from in modified_candidate")


def _normalize_review_name(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).strip()
    return s.replace("（", "(").replace("）", ")")


def _parse_review_date(raw_date: Any, fallback: date) -> date:
    if not raw_date:
        return fallback
    try:
        return date.fromisoformat(str(raw_date).strip()[:10])
    except ValueError:
        return fallback


def build_chunk_cdc_envelope(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    chunk: ChunkRecord,
    *,
    deactivate: bool = False,
    scalar_only_change: bool = False,
) -> CdcEventEnvelope:
    seq = op_counter.next_seq()
    tli, lsn_str, _, lsn_hex = tx.allocate_lsn(seq)
    chunk.ver_tli, chunk.ver_lsn, chunk.ver_seq = tli, lsn_str, seq
    ev_type = (
        CdcEventType.CHUNK_DEACTIVATE.value if deactivate else CdcEventType.CHUNK_UPSERT.value
    )
    return CdcEventEnvelope(
        event_id=f"evt_{lsn_hex}",
        event_type=ev_type,
        routing_key=chunk.doc_id,
        ver_tli=tli,
        ver_lsn=lsn_str,
        ver_seq=seq,
        lsn_hex=lsn_hex,
        force_idempotent_overwrite=False,
        emitted_at_ms=int(time.time() * 1000),
        payload={
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "chunk_type": chunk.chunk_type,
            "section_path": chunk.section_path,
            "contextualized_text": chunk.contextualized_text,
            "tsv_tokens": list(chunk.tsv_tokens),
            "doc_category": chunk.doc_category,
            "org_code": chunk.org_code,
            "visibility_tier": chunk.visibility_tier,
            "acl_roles": list(chunk.acl_roles),
            "is_active": chunk.is_active,
            "bucket_id": compute_bucket_id(chunk.chunk_id),
            "scalar_only_change": scalar_only_change,
        },
    )


async def execute_supersede_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    *,
    old_doc_id: str,
    new_doc_id: str | None,
    effective_end_date: date,
    ontology_rules: dict[str, OntologySchemaRule],
    tx_now: datetime,
    caller_org: str | None = None,
) -> dict[str, int]:
    old_doc = await tx.get_document(old_doc_id)
    if old_doc is None:
        raise KanonError(
            code=ErrorCode.RESOURCE_NOT_FOUND,
            message=f"old_doc_id {old_doc_id!r} does not exist",
        )
    if caller_org is not None and old_doc.org_code != caller_org:
        raise KanonError(
            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
            message=f"Caller org_code {caller_org!r} cannot supersede document {old_doc_id!r} owned by {old_doc.org_code!r}",
        )
    if effective_end_date <= old_doc.valid_from:
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message=f"effective_end_date ({effective_end_date}) must be > old_doc.valid_from ({old_doc.valid_from})",
        )

    new_doc = None
    if new_doc_id is not None:
        new_doc = await tx.get_document(new_doc_id)
        if new_doc is None:
            raise KanonError(
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message=f"new_doc_id {new_doc_id!r} does not exist",
            )
        if (
            caller_org is not None
            and new_doc.org_code != caller_org
            and new_doc.visibility_tier != VisibilityTier.PUBLIC_FULL.value
        ):
            raise KanonError(
                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                message=f"Caller org_code {caller_org!r} cannot link non-public replacement document {new_doc_id!r}",
            )

    # Pre-scan chunks & affected facts and lock all involved entities in ascending order
    # BEFORE allocating LSNs or emitting any CDC events (single post-lock SCN/LSN anchor).
    active_chunks = await tx.list_chunks_by_doc(old_doc_id, active_only=True)
    dead_chunk_ids = [chk.chunk_id for chk in active_chunks]
    affected_facts = await tx.list_active_facts_referencing_chunks(dead_chunk_ids)

    old_doc_pol_eids: set[str] = set()
    for pe in await tx.find_policy_entities_by_doc_id(old_doc_id):
        if pe.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
            continue
        res_pe_id = await resolve_tx_merge_chain(tx, pe.entity_id)
        res_pe = pe if res_pe_id == pe.entity_id else await tx.get_entity(res_pe_id)
        if res_pe is None or res_pe.entity_type == pe.entity_type:
            old_doc_pol_eids.add(res_pe_id)
    raw_old_doc_eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=old_doc.doc_id)
    raw_old_ent_chk = await tx.get_entity(raw_old_doc_eid)
    if (
        raw_old_ent_chk is not None
        and raw_old_ent_chk.entity_type == EntityType.POLICY_DOC.value
    ):
        res_old_chk = await resolve_tx_merge_chain(tx, raw_old_doc_eid)
        res_old_e = (
            raw_old_ent_chk
            if res_old_chk == raw_old_doc_eid
            else await tx.get_entity(res_old_chk)
        )
        if (
            (res_old_e is None or res_old_e.entity_type == EntityType.POLICY_DOC.value)
            and await _is_policy_entity_allowed_for_doc(
                tx,
                raw_old_ent_chk,
                old_doc,
                caller_org=old_doc.org_code,
                for_doc_ownership=True,
            )
            and (
                res_old_e is None
                or await _is_policy_entity_allowed_for_doc(
                    tx,
                    res_old_e,
                    old_doc,
                    caller_org=old_doc.org_code,
                    for_doc_ownership=True,
                )
            )
        ):
            old_doc_pol_eids.add(res_old_chk)

    old_ent_id: str | None = None
    new_ent_id: str | None = None
    created_doc_ents: list[tuple[str, DocumentRecord]] = []
    ensure_doc_tags: list[tuple[str, str]] = []
    pending_new_ents: dict[str, EntityRecord] = {}
    if new_doc is not None:
        raw_new_doc_eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=new_doc.doc_id)
        resolved_pair: list[str] = []
        for doc_obj, raw_eid, is_old in (
            (old_doc, raw_old_doc_eid, True),
            (new_doc, raw_new_doc_eid, False),
        ):
            matched_pair: tuple[EntityRecord, EntityRecord, str] | None = None
            pol_cands = await tx.find_policy_entities_by_doc_id(doc_obj.doc_id)
            pol_cands.sort(key=lambda e: e.entity_id != raw_eid)
            for pe_cand in pol_cands:
                if pe_cand.entity_type != EntityType.POLICY_DOC.value:
                    continue
                res_cand_id = await resolve_tx_merge_chain(tx, pe_cand.entity_id)
                res_cand = (
                    pe_cand
                    if res_cand_id == pe_cand.entity_id
                    else await tx.get_entity(res_cand_id)
                )
                if (
                    res_cand is not None
                    and res_cand.entity_type == EntityType.POLICY_DOC.value
                    and await _is_policy_entity_allowed_for_doc(
                        tx,
                        pe_cand,
                        doc_obj,
                        caller_org=doc_obj.org_code,
                        for_doc_ownership=True,
                    )
                    and await _is_policy_entity_allowed_for_doc(
                        tx,
                        res_cand,
                        doc_obj,
                        caller_org=doc_obj.org_code,
                        for_doc_ownership=True,
                    )
                ):
                    matched_pair = (pe_cand, res_cand, res_cand_id)
                    break

            existing_ent = await tx.get_entity(raw_eid)
            if matched_pair is None and existing_ent is not None:
                res_eid_raw = await resolve_tx_merge_chain(tx, raw_eid)
                res_ent_raw = (
                    existing_ent
                    if res_eid_raw == raw_eid
                    else await tx.get_entity(res_eid_raw)
                )
                if (
                    existing_ent.entity_type == EntityType.POLICY_DOC.value
                    and res_ent_raw is not None
                    and res_ent_raw.entity_type == EntityType.POLICY_DOC.value
                    and await _is_policy_entity_allowed_for_doc(
                        tx,
                        existing_ent,
                        doc_obj,
                        caller_org=doc_obj.org_code,
                        for_doc_ownership=True,
                    )
                    and await _is_policy_entity_allowed_for_doc(
                        tx,
                        res_ent_raw,
                        doc_obj,
                        caller_org=doc_obj.org_code,
                        for_doc_ownership=True,
                    )
                ):
                    matched_pair = (existing_ent, res_ent_raw, res_eid_raw)

            if matched_pair is None:
                if existing_ent is None and raw_eid not in pending_new_ents:
                    mint_eid = raw_eid
                    aliases = [f"DOC_ID:{doc_obj.doc_id}"]
                else:
                    while True:
                        iso_sup_key = (
                            f"ext_{doc_obj.org_code}_{doc_obj.doc_id}_{secrets.token_hex(4)}"
                        )
                        mint_eid = make_entity_id(
                            EntityType.POLICY_DOC.value, doc_id=iso_sup_key
                        )
                        if (
                            mint_eid not in pending_new_ents
                            and await tx.get_entity(mint_eid) is None
                        ):
                            break
                    aliases = [
                        f"DOC_ID:{doc_obj.doc_id}",
                        make_entity_owner_org_marker(doc_obj.org_code),
                    ]
                if doc_obj.doc_no and not has_internal_alias_prefix(doc_obj.doc_no):
                    aliases.append(doc_obj.doc_no)
                ent = EntityRecord(
                    entity_id=mint_eid,
                    entity_type=EntityType.POLICY_DOC.value,
                    canonical_name=doc_obj.doc_title,
                    normalized_aliases=aliases,
                    cert_no_hmac=None,
                    cert_no_cipher=None,
                    cert_no_masked=None,
                    risk_status="正常",
                    entity_status=EntityStatus.VERIFIED.value,
                    merged_into_id=None,
                    ver_tli=1,
                    ver_lsn="0/1",
                    ver_seq=1,
                    created_at=tx_now,
                    updated_at=tx_now,
                )
                pending_new_ents[mint_eid] = ent
                created_doc_ents.append((mint_eid, doc_obj))
                resolved_pair.append(mint_eid)
            else:
                raw_m_ent, res_ent, res_eid = matched_pair
                if caller_org is not None:
                    allowed = await _is_policy_entity_allowed_for_doc(
                        tx,
                        raw_m_ent,
                        doc_obj if is_old else None,
                        caller_org=caller_org,
                        for_doc_ownership=is_old,
                    ) and await _is_policy_entity_allowed_for_doc(
                        tx,
                        res_ent,
                        doc_obj if is_old else None,
                        caller_org=caller_org,
                        for_doc_ownership=is_old,
                    )
                    if not allowed:
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org non-public PolicyDoc reference forbidden in supersede",
                        )
                if await _is_policy_entity_allowed_for_doc(
                    tx,
                    res_ent,
                    doc_obj,
                    caller_org=doc_obj.org_code,
                    for_doc_ownership=True,
                ):
                    ensure_doc_tags.append((res_eid, doc_obj.doc_id))
                resolved_pair.append(res_eid)
        old_ent_id, new_ent_id = resolved_pair[0], resolved_pair[1]

    for eid in sorted(pending_new_ents):
        await tx.insert_entity_if_absent(pending_new_ents[eid])

    base_lock_eids: set[str] = (
        {f.subj_entity_id for f in affected_facts}
        | {f.obj_entity_id for f in affected_facts}
        | old_doc_pol_eids
    )
    if old_ent_id is not None and new_ent_id is not None:
        base_lock_eids.update((old_ent_id, new_ent_id))
    lock_eids = await expand_transitive_policy_lock_eids_in_tx(
        tx, base_lock_eids, include_exclusive_neighbors=(new_doc is not None)
    )
    locked_ents = await tx.lock_entities_ascending(sorted(lock_eids))

    for tag_eid, tag_did in ensure_doc_tags:
        if tag_eid in locked_ents and locked_ents[tag_eid].entity_status != EntityStatus.MERGED.value:
            tag_ent = locked_ents[tag_eid]
            doc_tag = f"DOC_ID:{tag_did}"
            if doc_tag not in tag_ent.normalized_aliases:
                tag_ent.normalized_aliases.insert(0, doc_tag)
                tag_ent.updated_at = tx_now
                await tx.upsert_entity(tag_ent)

    # 1. Close old document
    old_doc.valid_to = effective_end_date
    old_doc.invalidated_at = tx_now
    await tx.upsert_document(old_doc)
    seq_doc = op_counter.next_seq()
    tli, lsn_str, _, lsn_hex = tx.allocate_lsn(seq_doc)
    await tx.emit_cdc_event(
        CdcEventEnvelope(
            event_id=f"evt_{lsn_hex}",
            event_type=CdcEventType.DOC_UPSERT.value,
            routing_key=old_doc.doc_id,
            ver_tli=tli,
            ver_lsn=lsn_str,
            ver_seq=seq_doc,
            lsn_hex=lsn_hex,
            force_idempotent_overwrite=False,
            emitted_at_ms=int(time.time() * 1000),
            payload={"doc_id": old_doc.doc_id, "valid_to": effective_end_date.isoformat()},
        )
    )

    # 2. Deactivate active chunks under old_doc
    for chk in active_chunks:
        chk.is_active = False
        chk.valid_to = effective_end_date
        env_chk = build_chunk_cdc_envelope(tx, op_counter, chk, deactivate=True)
        await tx.upsert_chunk(chk)
        await tx.emit_cdc_event(env_chk)

    # 3. Create SUPERSEDES fact if new_doc_id is supplied
    sup_bitemp_impacted: set[str] = set()
    if new_doc is not None and old_ent_id is not None and new_ent_id is not None:
        for eid, _doc_obj in created_doc_ents:
            ent_locked = locked_ents[eid]
            await emit_entity_cdc_with_backing_doc_in_tx(
                tx, op_counter, ent_locked, []
            )

        if new_ent_id != old_ent_id:
            await apply_bitemporal_facts_in_tx(
                tx,
                op_counter,
                [
                    CandidateFactInput(
                        subj_entity_id=new_ent_id,
                        obj_entity_id=old_ent_id,
                        rel_type=RelationType.SUPERSEDES.value,
                        source_channel="STRUCTURED_SYNC",
                        authority_rank=80,
                        valid_from=effective_end_date,
                        valid_to=None,
                        base_visibility_tier=VisibilityTier.PUBLIC_FULL.value,
                        base_owner_org_codes=[],
                        base_acl_roles=[],
                        submitter_org_code=caller_org or old_doc.org_code,
                    )
                ],
                locked_ents,
                ontology_rules,
                tx_now,
                impacted_entity_ids_out=sup_bitemp_impacted,
            )

    # 4. Recompute or close facts referencing dead chunks (persist closures first so policy capping sees them)
    closed_orphan_cnt = 0
    recomputed_vis_cnt = 0
    dead_set = set(dead_chunk_ids)
    if affected_facts:
        surviving_items: list[tuple[FactRecord, list[ChunkRecord], bool]] = []
        for f in affected_facts:
            surviving_cids = [cid for cid in f.source_chunk_ids if cid not in dead_set]
            surviving_map = await tx.get_chunks_by_ids(surviving_cids)
            active_surviving = [c for c in surviving_map.values() if c.is_active]
            has_structured = f.has_structured_support or f.source_channel == "STRUCTURED_SYNC"
            s_ent = locked_ents.get(f.subj_entity_id)
            o_ent = locked_ents.get(f.obj_entity_id)
            sname = s_ent.canonical_name if s_ent else f.subj_entity_id
            oname = o_ent.canonical_name if o_ent else f.obj_entity_id

            if not active_surviving and not has_structured:
                f.valid_to = max(f.valid_from + timedelta(days=1), effective_end_date)
                f.invalidated_at = tx_now
                env_f = build_fact_cdc_envelope(tx, op_counter, f, sname, oname)
                await tx.upsert_fact(f)
                await tx.emit_cdc_event(env_f)
                closed_orphan_cnt += 1
            else:
                surviving_items.append((f, active_surviving, has_structured))

        for f, active_surviving, has_structured in surviving_items:
            s_ent = locked_ents.get(f.subj_entity_id)
            o_ent = locked_ents.get(f.obj_entity_id)
            sname = s_ent.canonical_name if s_ent else f.subj_entity_id
            oname = o_ent.canonical_name if o_ent else f.obj_entity_id
            prev_tier = f.effective_visibility_tier
            eb_t, eb_o, eb_r = _resolve_existing_base_triplet(f)
            eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
                source_channel="STRUCTURED_SYNC" if has_structured else f.source_channel,
                base_tier=eb_t if has_structured else None,
                base_orgs=eb_o if has_structured else [],
                base_roles=eb_r if has_structured else [],
                active_chunks=active_surviving,
                has_structured_support=has_structured,
            )
            eff_tier, eff_orgs, eff_roles = await cap_visibility_by_policy_endpoints(
                tx, s_ent, o_ent, (eff_tier, eff_orgs, eff_roles)
            )
            f.effective_visibility_tier = eff_tier
            f.owner_org_codes = eff_orgs
            f.effective_acl_roles = eff_roles
            touches_pol = any(
                ep is not None and ep.entity_type in ("PolicyDoc", "Clause")
                for ep in (s_ent, o_ent)
            )
            env_f = build_fact_cdc_envelope(
                tx,
                op_counter,
                f,
                sname,
                oname,
                scalar_only_change=(prev_tier == eff_tier and not touches_pol),
            )
            await tx.upsert_fact(f)
            await tx.emit_cdc_event(env_f)
            recomputed_vis_cnt += 1

    impacted_ep_eids = (
        {
            eid
            for f in affected_facts
            for eid in (f.subj_entity_id, f.obj_entity_id)
            if eid in locked_ents
        }
        | {eid for eid in (old_doc_pol_eids | sup_bitemp_impacted) if eid in locked_ents}
    )
    if old_ent_id is not None and old_ent_id in locked_ents:
        impacted_ep_eids.add(old_ent_id)
    if new_ent_id is not None and new_ent_id in locked_ents:
        impacted_ep_eids.add(new_ent_id)
    if impacted_ep_eids:
        created_eids = {eid for eid, _ in created_doc_ents}
        _, impacted_pol_eids = await recap_dependent_policy_facts_in_tx(
            tx, op_counter, locked_ents, impacted_ep_eids
        )
        for eid in sorted(impacted_ep_eids | impacted_pol_eids):
            if eid in created_eids and eid not in impacted_pol_eids:
                continue
            ent_locked = locked_ents.get(eid) or await tx.get_entity(eid)
            if ent_locked is None or ent_locked.entity_status == EntityStatus.MERGED.value:
                continue
            is_unindexed_policy = (
                eid in impacted_pol_eids
                or await is_policy_entity_fact_dependent_in_tx(tx, ent_locked)
            )
            if (
                ent_locked.entity_status == EntityStatus.PROVISIONAL.value
                or is_unindexed_policy
                or any(teid == eid for teid, _ in ensure_doc_tags)
            ):
                efacts = await tx.list_facts_for_entity(eid)
                await emit_entity_cdc_with_backing_doc_in_tx(
                    tx, op_counter, ent_locked, efacts
                )

    return {
        "deactivated_chunk_count": len(dead_chunk_ids),
        "closed_orphan_fact_count": closed_orphan_cnt,
        "recomputed_visibility_fact_count": recomputed_vis_cnt,
    }


async def execute_mask_edges_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    *,
    fact_ids: list[str],
    is_masked: bool,
    tx_now: datetime,
    caller_org: str | None = None,
) -> list[str]:
    facts: list[FactRecord] = []
    entity_ids: set[str] = set()
    for fid in fact_ids:
        f = await tx.get_fact(fid)
        if f is None:
            raise KanonError(
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message=f"Fact {fid!r} not found",
            )
        if caller_org is not None:
            if not await does_org_solely_own_fact_in_tx(tx, f, caller_org):
                raise KanonError(
                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                    message=f"Caller org_code {caller_org!r} cannot mask or unmask fact {fid!r} owned or co-owned by another org",
                )
            if not is_masked:
                for ep_id in (f.subj_entity_id, f.obj_entity_id):
                    raw_ep = await tx.get_entity(ep_id)
                    res_ep_id = await resolve_tx_merge_chain(tx, ep_id)
                    res_ep = raw_ep if res_ep_id == ep_id else await tx.get_entity(res_ep_id)
                    for chk_ep in (raw_ep, res_ep):
                        if chk_ep is None:
                            continue
                        if chk_ep.entity_type in (
                            EntityType.POLICY_DOC.value,
                            EntityType.CLAUSE.value,
                        ) and not await _is_policy_entity_allowed_for_doc(
                            tx, chk_ep, None, caller_org=caller_org
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org unmasking on non-public PolicyDoc/Clause forbidden",
                            )
                        if chk_ep.entity_type in (
                            EntityType.COMPANY.value,
                            EntityType.PERSON.value,
                        ) and not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, chk_ep, caller_org
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org unmasking on non-public PROVISIONAL entity forbidden",
                            )
        facts.append(f)
        entity_ids.add(f.subj_entity_id)
        entity_ids.add(f.obj_entity_id)

    seed_eids = set(entity_ids)
    entity_ids = await expand_transitive_policy_lock_eids_in_tx(tx, seed_eids)
    locked_ents = await tx.lock_entities_ascending(list(entity_ids))
    updated_ids: list[str] = []

    # Pass 1: Validate exclusivity conflicts and persist new `is_masked` state in `tx` FIRST
    # so SQL / copy-on-read `list_facts_for_entity` sees the updated mask status during Pass 2!
    for f in facts:
        if is_masked:
            f.is_masked = True
            if f.invalidated_at is None:
                f.invalidated_at = tx_now
            ev_clean = dict(f.chunk_evidence_map or {})
            ev_clean.pop("__merge_self_masked__", None)
            ev_clean["__gov_masked__"] = {"masked": True}
            f.chunk_evidence_map = ev_clean
            await tx.upsert_fact(f)
        else:
            if bool((f.chunk_evidence_map or {}).get("__archived_evicted__")):
                raise KanonError(
                    code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                    message=(
                        f"Cannot unmask archived historical eviction snapshot {f.fact_id}; "
                        f"submit a new active fact via facts:batch instead."
                    ),
                )
            s_ep_chk = locked_ents.get(f.subj_entity_id) or await tx.get_entity(f.subj_entity_id)
            o_ep_chk = locked_ents.get(f.obj_entity_id) or await tx.get_entity(f.obj_entity_id)
            if (s_ep_chk is not None and s_ep_chk.entity_status == EntityStatus.MERGED.value) or (
                o_ep_chk is not None and o_ep_chk.entity_status == EntityStatus.MERGED.value
            ):
                raise KanonError(
                    code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                    message=(
                        f"Cannot unmask fact {f.fact_id} while an endpoint entity is MERGED; "
                        f"split the entity merge first."
                    ),
                )
            if f.exclusivity_mode in (
                ExclusivityMode.TARGET_EXCLUSIVE.value,
                ExclusivityMode.SYMMETRIC_EXCLUSIVE.value,
            ):
                peers = await tx.list_exclusive_scope_facts(
                    f.exclusivity_mode,
                    f.subj_entity_id,
                    f.obj_entity_id,
                    f.rel_type,
                    f.rel_sub_type,
                )
                for peer in peers:
                    if peer.fact_id != f.fact_id and intervals_overlap(
                        f.valid_from, f.valid_to, peer.valid_from, peer.valid_to
                    ):
                        raise KanonError(
                            code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                            message=f"Unmasking {f.fact_id} conflicts with active exclusive fact {peer.fact_id}",
                            details={"conflicting_fact_id": peer.fact_id},
                        )
            f.is_masked = False
            if f.valid_to is None:
                f.invalidated_at = None
            if f.chunk_evidence_map and (
                "__gov_masked__" in f.chunk_evidence_map
                or "__merge_self_masked__" in f.chunk_evidence_map
            ):
                ev_unm = dict(f.chunk_evidence_map)
                ev_unm.pop("__gov_masked__", None)
                ev_unm.pop("__merge_self_masked__", None)
                f.chunk_evidence_map = ev_unm
            await tx.upsert_fact(f)

    # Re-cap dependent policy facts via greatest fixed point BEFORE emitting mask/unmask CDC for `facts`
    target_fids = {f.fact_id for f in facts}
    _, impacted_pol_eids = await recap_dependent_policy_facts_in_tx(
        tx,
        op_counter,
        locked_ents,
        seed_eids,
        skip_cdc_fids=target_fids,
    )

    # Pass 2: Recompute visibility (when unmasking) & emit CDC envelopes
    for f in facts:
        cur_f = await tx.get_fact(f.fact_id) or f
        sname = locked_ents[cur_f.subj_entity_id].canonical_name
        oname = locked_ents[cur_f.obj_entity_id].canonical_name
        if not is_masked:
            await _recompute_and_cap_fact_visibility_in_tx(tx, cur_f, locked_ents)
        env = build_fact_cdc_envelope(tx, op_counter, cur_f, sname, oname)
        await tx.upsert_fact(cur_f)
        await tx.emit_cdc_event(env)
        updated_ids.append(cur_f.fact_id)
    for eid in sorted(seed_eids | impacted_pol_eids):
        ent = locked_ents.get(eid) or await tx.get_entity(eid)
        if ent is None or ent.entity_status == EntityStatus.MERGED.value:
            continue
        is_unindexed_policy = (
            eid in impacted_pol_eids
            or await is_policy_entity_fact_dependent_in_tx(tx, ent)
        )
        if ent.entity_status == EntityStatus.PROVISIONAL.value or is_unindexed_policy:
            efacts = await tx.list_facts_for_entity(eid)
            await emit_entity_cdc_with_backing_doc_in_tx(tx, op_counter, ent, efacts)

    return updated_ids


@dataclass(slots=True)
class _PolicyMergeOwnershipInfo:
    has_any_backing_doc: bool
    has_foreign_backing_doc: bool
    has_own_backing_doc: bool
    has_foreign_owner_org: bool
    has_own_stub_marker: bool
    has_foreign_marker: bool
    has_foreign_non_public_marker: bool
    has_non_public_marker: bool
    has_foreign_fact: bool
    has_own_fact: bool
    has_non_public_fact: bool
    unmasked_pub_fact_count: int
    is_non_public_or_empty: bool
    has_own_primary_owner: bool
    has_foreign_primary_owner: bool
    is_caller_owned_pub_unindexed_stub: bool


async def _inspect_policy_merge_ownership_in_tx(
    tx: RelationalTxPort,
    ent: EntityRecord,
    caller_org: str,
    *,
    related_facts: list[FactRecord] | None = None,
) -> _PolicyMergeOwnershipInfo:
    ent_probe = copy.deepcopy(ent)
    efacts = (
        list(related_facts)
        if related_facts is not None
        else await tx.list_facts_for_entity(ent_probe.entity_id)
    )
    if not efacts and ent_probe.entity_status == EntityStatus.MERGED.value:
        find_mrg_fn = getattr(tx, "find_latest_merge_for_source", None)
        if callable(find_mrg_fn):
            mrg_rec = await find_mrg_fn(ent_probe.entity_id)
            if mrg_rec is not None:
                for tok in mrg_rec.affected_fact_ids:
                    if tok.startswith(
                        ("SUBJ:", "OBJ:", "SWAP_SUBJ:", "SWAP_OBJ:", "SELF_MASKED:")
                    ):
                        mf = await tx.get_fact(tok.split(":", 1)[1])
                        if mf is not None:
                            efacts.append(mf)
    await resolve_policy_backing_doc_in_tx(tx, ent_probe, related_facts=efacts)
    get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
    dids = extract_policy_doc_ids(ent_probe.normalized_aliases)
    dmap: dict[str, DocumentRecord] = {}
    for did in dids:
        d_rec = await get_doc_fn(did)
        if d_rec is not None:
            dmap[did] = d_rec

    has_any_backing_doc = bool(dmap)
    has_foreign_backing_doc = any(d.org_code != caller_org for d in dmap.values())
    has_own_backing_doc = any(d.org_code == caller_org for d in dmap.values())

    stub_owners = extract_entity_owner_orgs(ent_probe.normalized_aliases)
    ext_prov_dids = [did for did in dids if did.startswith(("ext_", "prov_"))]
    unindexed_ext_prov_dids = [did for did in ext_prov_dids if did not in dmap]
    has_foreign_owner_org = any(o != caller_org for o in stub_owners) or (
        not stub_owners
        and any(
            not is_own_ext_or_prov_doc_id(did, caller_org)
            for did in unindexed_ext_prov_dids
        )
    )
    has_own_stub_marker = (
        caller_org in stub_owners and not any(o != caller_org for o in stub_owners)
    ) or (
        not stub_owners
        and bool(unindexed_ext_prov_dids)
        and all(
            is_own_ext_or_prov_doc_id(did, caller_org)
            for did in unindexed_ext_prov_dids
        )
    )

    all_efacts = await extend_entity_facts_with_marker_fids_in_tx(tx, ent_probe, efacts)
    primary_owners_insp, has_explicit_primary_tier = resolve_primary_owner_orgs_for_entity(
        ent_probe, dmap, all_efacts
    )
    claimed_insp = set(extract_marker_fact_ids(ent_probe.normalized_aliases))
    eval_efacts_own = (
        filter_facts_for_entity_owners(
            efacts, primary_owners_insp, claimed_marker_fids=claimed_insp
        )
        if has_explicit_primary_tier
        else efacts
    )
    eval_all_efacts_own = (
        filter_facts_for_entity_owners(
            all_efacts, primary_owners_insp, claimed_marker_fids=claimed_insp
        )
        if has_explicit_primary_tier
        else all_efacts
    )
    marker_specs = parse_unindexed_policy_marker_specs(ent_probe.normalized_aliases)
    eff_specs = (
        expand_marker_specs_for_entity(
            marker_specs,
            all_efacts,
            ent_probe.entity_id,
            owner_orgs=primary_owners_insp,
        )
        if marker_specs
        else []
    )
    has_non_public_marker = False
    has_foreign_marker = False
    has_foreign_non_public_marker = False
    mf_by_id = {f.fact_id: f for f in all_efacts}
    for ms in eff_specs:
        m_eid, m_tr, m_fids = ms
        cur_m_vis = derive_marker_spec_visibility(ms, all_efacts)
        ms_non_pub = (
            m_tr is not None and m_tr[0] != VisibilityTier.PUBLIC_FULL.value
        ) or (cur_m_vis[0] != VisibilityTier.PUBLIC_FULL.value)
        if ms_non_pub:
            has_non_public_marker = True
        ms_foreign = False
        if not is_marker_spec_allowed_for_org(ms, all_efacts, caller_org):
            ms_foreign = True
        if m_tr is not None and any(o != caller_org for o in m_tr[1]):
            ms_foreign = True
        m_ent = (
            ent_probe
            if m_eid == ent_probe.entity_id
            else await tx.get_entity(m_eid)
        )
        m_has_explicit_primary_tier = False
        if m_ent is not None:
            m_owners = extract_entity_owner_orgs(m_ent.normalized_aliases)
            m_dids = extract_policy_doc_ids(m_ent.normalized_aliases)
            m_dmap: dict[str, DocumentRecord] = {}
            for mdid in m_dids:
                mdoc = await get_doc_fn(mdid)
                if mdoc is not None:
                    m_dmap[mdid] = mdoc
            m_unidx_ext = [
                mdid
                for mdid in m_dids
                if mdid.startswith(("ext_", "prov_")) and mdid not in m_dmap
            ]
            if m_dmap:
                m_has_explicit_primary_tier = True
                if any(mdoc.org_code != caller_org for mdoc in m_dmap.values()):
                    ms_foreign = True
            elif m_owners:
                m_has_explicit_primary_tier = True
                if any(o != caller_org for o in m_owners):
                    ms_foreign = True
            elif m_unidx_ext:
                m_has_explicit_primary_tier = True
                if any(
                    not is_own_ext_or_prov_doc_id(mdid, caller_org)
                    for mdid in m_unidx_ext
                ):
                    ms_foreign = True
        if m_fids and not m_has_explicit_primary_tier:
            for mfid in m_fids:
                mf = mf_by_id.get(mfid) or await tx.get_fact(mfid)
                if mf is not None:
                    mf_owners = await collect_fact_owner_orgs_in_tx(tx, mf)
                    if any(o != caller_org for o in mf_owners):
                        ms_foreign = True
        if ms_foreign:
            has_foreign_marker = True
            if ms_non_pub:
                has_foreign_non_public_marker = True

    unmasked_pub_fact_count = sum(
        1
        for f in eval_efacts_own
        if not f.is_masked
        and f.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
    )
    has_non_public_fact = any(
        f.effective_visibility_tier != VisibilityTier.PUBLIC_FULL.value
        or (f.base_visibility_tier not in (None, VisibilityTier.PUBLIC_FULL.value))
        or (f.is_masked and bool((f.chunk_evidence_map or {}).get("__gov_masked__")))
        for f in eval_all_efacts_own
    )
    has_foreign_fact = False
    has_own_fact = False
    for f in all_efacts:
        f_owners = await collect_fact_owner_orgs_in_tx(tx, f)
        if caller_org in f_owners:
            has_own_fact = True
        if not f_owners or any(o != caller_org for o in f_owners):
            has_foreign_fact = True

    # Strict 4-tier primary entity ownership:
    # (a) dmap org_codes, else (b) OWNER_ORG:, else (c) ext_/prov_ doc_id,
    # else (d) legacy prefix-free all-facts fallback!
    if has_any_backing_doc:
        doc_owners = {d.org_code for d in dmap.values() if d.org_code}
        has_own_primary_owner = (
            doc_owners == {caller_org}
            and not has_foreign_owner_org
            and not has_foreign_non_public_marker
        )
        has_foreign_primary_owner = (
            has_foreign_backing_doc
            or has_foreign_owner_org
            or has_foreign_non_public_marker
        )
    elif stub_owners:
        has_own_primary_owner = (
            set(stub_owners) == {caller_org} and not has_foreign_non_public_marker
        )
        has_foreign_primary_owner = (
            any(o != caller_org for o in stub_owners) or has_foreign_non_public_marker
        )
    elif unindexed_ext_prov_dids:
        has_own_primary_owner = (
            all(
                is_own_ext_or_prov_doc_id(did, caller_org)
                for did in unindexed_ext_prov_dids
            )
            and not has_foreign_non_public_marker
        )
        has_foreign_primary_owner = (
            any(
                not is_own_ext_or_prov_doc_id(did, caller_org)
                for did in unindexed_ext_prov_dids
            )
            or has_foreign_non_public_marker
        )
    else:
        has_own_primary_owner = (
            has_own_fact
            and not has_foreign_fact
            and not has_foreign_non_public_marker
        )
        has_foreign_primary_owner = has_foreign_fact or has_foreign_non_public_marker

    ent_vis, _ = compute_policy_entity_visibility_and_mask(ent_probe, dmap, all_efacts)
    is_non_public_or_empty = ent_vis[0] != VisibilityTier.PUBLIC_FULL.value or (
        not has_any_backing_doc and unmasked_pub_fact_count == 0
    )
    is_caller_owned_pub_unindexed_stub = (
        not has_any_backing_doc
        and has_own_primary_owner
        and not has_foreign_primary_owner
        and not has_foreign_marker
        and unmasked_pub_fact_count >= 1
        and not has_non_public_fact
        and not has_non_public_marker
    )
    return _PolicyMergeOwnershipInfo(
        has_any_backing_doc=has_any_backing_doc,
        has_foreign_backing_doc=has_foreign_backing_doc,
        has_own_backing_doc=has_own_backing_doc,
        has_foreign_owner_org=has_foreign_owner_org,
        has_own_stub_marker=has_own_stub_marker,
        has_foreign_marker=has_foreign_marker,
        has_foreign_non_public_marker=has_foreign_non_public_marker,
        has_non_public_marker=has_non_public_marker,
        has_foreign_fact=has_foreign_fact,
        has_own_fact=has_own_fact,
        has_non_public_fact=has_non_public_fact,
        unmasked_pub_fact_count=unmasked_pub_fact_count,
        is_non_public_or_empty=is_non_public_or_empty,
        has_own_primary_owner=has_own_primary_owner,
        has_foreign_primary_owner=has_foreign_primary_owner,
        is_caller_owned_pub_unindexed_stub=is_caller_owned_pub_unindexed_stub,
    )


async def execute_entity_merge_or_split_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    *,
    action_type: str,
    source_entity_id: str,
    target_entity_id: str | None,
    parent_merge_id: int | None,
    operator_id: str,
    reason: str,
    tx_now: datetime,
    caller_org: str | None = None,
) -> dict[str, Any]:
    if action_type == MergeActionType.MERGE.value:
        if not target_entity_id:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message="target_entity_id is required when action_type == 'MERGE'",
            )
        if source_entity_id == target_entity_id:
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message="Cannot merge an entity into itself",
            )

        s_pre = await tx.get_entity(source_entity_id)
        t_pre = await tx.get_entity(target_entity_id)
        if s_pre is None or t_pre is None:
            raise KanonError(
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message="source_entity_id or target_entity_id not found",
            )
        if s_pre.entity_type != t_pre.entity_type:
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message=f"Cross-type entity merge forbidden: {s_pre.entity_type} vs {t_pre.entity_type}",
            )
        if s_pre.entity_status == "MERGED" or t_pre.entity_status == "MERGED":
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message="Source and target entities must both be non-MERGED",
            )

        downstream = await tx.find_downstream_merged_entities(source_entity_id)
        s_facts = await tx.list_facts_for_entity(source_entity_id)
        t_facts = await tx.list_facts_for_entity(target_entity_id)

        s_pol_info: _PolicyMergeOwnershipInfo | None = None
        t_pol_info: _PolicyMergeOwnershipInfo | None = None
        if caller_org is not None and s_pre.entity_type in ("PolicyDoc", "Clause"):
            for chk_pol in (s_pre, t_pre):
                if not await _is_policy_entity_allowed_for_doc(
                    tx, chk_pol, None, caller_org=caller_org
                ):
                    raise KanonError(
                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                        message="Cross-org merge of non-public PolicyDoc/Clause forbidden",
                    )
            s_pol_info = await _inspect_policy_merge_ownership_in_tx(
                tx, s_pre, caller_org, related_facts=s_facts
            )
            t_pol_info = await _inspect_policy_merge_ownership_in_tx(
                tx, t_pre, caller_org, related_facts=t_facts
            )
            d_infos = [
                await _inspect_policy_merge_ownership_in_tx(tx, d, caller_org)
                for d in downstream
            ]
            s_can_be_own = not s_pol_info.has_foreign_primary_owner and (
                s_pol_info.has_own_primary_owner
                or (not s_pol_info.has_any_backing_doc and not s_facts)
            )
            t_can_be_own = not t_pol_info.has_foreign_primary_owner and (
                t_pol_info.has_own_primary_owner
                or (not t_pol_info.has_any_backing_doc and not t_facts)
            )
            same_org_policy_merge = s_can_be_own and t_can_be_own
            if same_org_policy_merge:
                for d_info in d_infos:
                    if (
                        d_info.has_foreign_backing_doc
                        or d_info.has_foreign_non_public_marker
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org redirect of downstream PolicyDoc/Clause forbidden",
                        )
            else:
                if not s_pol_info.is_caller_owned_pub_unindexed_stub:
                    raise KanonError(
                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                        message="Cross-org tombstoning of another org's PolicyDoc/Clause forbidden",
                    )
                if t_pol_info.is_non_public_or_empty:
                    raise KanonError(
                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                        message="Cross-org merge into non-PUBLIC_FULL PolicyDoc/Clause forbidden",
                    )
                for d, d_info in zip(downstream, d_infos, strict=True):
                    if not await _is_policy_entity_allowed_for_doc(
                        tx, d, None, caller_org=caller_org
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org merge of non-public PolicyDoc/Clause forbidden",
                        )
                    if (
                        d_info.has_any_backing_doc
                        or d_info.has_foreign_primary_owner
                        or d_info.has_non_public_fact
                        or d_info.has_non_public_marker
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org redirect of downstream PolicyDoc/Clause forbidden",
                        )

        if caller_org is not None and s_pre.entity_type in (
            EntityType.COMPANY.value,
            EntityType.PERSON.value,
        ):
            for chk_prov in (s_pre, t_pre, *downstream):
                if not await is_provisional_entity_allowed_for_org_in_tx(
                    tx, chk_prov, caller_org
                ):
                    raise KanonError(
                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                        message="Cross-org merge of non-public PROVISIONAL entity forbidden",
                    )

            async def _has_foreign_prov_primary_owner(
                ent_p: EntityRecord, pre_facts: list[FactRecord] | None = None
            ) -> tuple[bool, bool]:
                is_unc = (
                    ent_p.entity_status == EntityStatus.PROVISIONAL.value
                    or not ent_p.cert_no_hmac
                )
                if not is_unc:
                    return False, False
                p_owners = extract_entity_owner_orgs(ent_p.normalized_aliases)
                if p_owners:
                    return True, (
                        caller_org not in p_owners
                        or any(o != caller_org for o in p_owners)
                    )
                pfacts = (
                    list(pre_facts)
                    if pre_facts is not None
                    else await tx.list_facts_for_entity(ent_p.entity_id)
                )
                if not pfacts and ent_p.entity_status == EntityStatus.MERGED.value:
                    find_m_fn = getattr(tx, "find_latest_merge_for_source", None)
                    if callable(find_m_fn):
                        m_rec = await find_m_fn(ent_p.entity_id)
                        if m_rec is not None:
                            for tok in m_rec.affected_fact_ids:
                                if tok.startswith(
                                    (
                                        "SUBJ:",
                                        "OBJ:",
                                        "SWAP_SUBJ:",
                                        "SWAP_OBJ:",
                                        "SELF_MASKED:",
                                    )
                                ):
                                    mf = await tx.get_fact(tok.split(":", 1)[1])
                                    if mf is not None:
                                        pfacts.append(mf)
                for pf in pfacts:
                    pf_owners = await collect_fact_owner_orgs_in_tx(tx, pf)
                    if not pf_owners or pf_owners != {caller_org}:
                        return True, True
                return True, False

            s_unc, s_for_owner = await _has_foreign_prov_primary_owner(s_pre, s_facts)
            t_unc, t_for_owner = await _has_foreign_prov_primary_owner(t_pre, t_facts)
            if s_unc and s_for_owner:
                raise KanonError(
                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                    message="Cross-org tombstoning of another org's PROVISIONAL entity forbidden",
                )
            for d_ent in downstream:
                d_unc, d_for_owner = await _has_foreign_prov_primary_owner(d_ent)
                if d_unc and d_for_owner:
                    raise KanonError(
                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                        message="Cross-org redirect of downstream PROVISIONAL entity forbidden",
                    )
            if t_unc and t_for_owner:
                raise KanonError(
                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                    message="Cross-org merge into another org's PROVISIONAL entity forbidden",
                )

        if (
            s_pre.entity_type in (EntityType.COMPANY.value, EntityType.PERSON.value)
            and s_pre.cert_no_hmac
            and (
                not t_pre.cert_no_hmac
                or t_pre.entity_status == EntityStatus.PROVISIONAL.value
            )
        ):
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message="Cannot merge a certified VERIFIED entity into an uncertified PROVISIONAL entity",
            )

        lock_set = await expand_transitive_policy_lock_eids_in_tx(
            tx,
            {source_entity_id, target_entity_id}
            | {d.entity_id for d in downstream}
            | {f.subj_entity_id for f in s_facts}
            | {f.obj_entity_id for f in s_facts}
            | {f.subj_entity_id for f in t_facts}
            | {f.obj_entity_id for f in t_facts},
        )
        locked = await tx.lock_entities_ascending(list(lock_set))
        src = locked[source_entity_id]
        tgt = locked[target_entity_id]

        prev_status = src.entity_status
        affected_tokens: list[str] = []

        # 1. Mark source MERGED -> target
        src.entity_status = EntityStatus.MERGED.value
        src.merged_into_id = tgt.entity_id
        src.updated_at = tx_now
        env_s = build_entity_cdc_envelope(
            tx, op_counter, src, (VisibilityTier.PUBLIC_FULL.value, [], [])
        )
        await tx.upsert_entity(src)
        await tx.emit_cdc_event(env_s)

        # 2. Path compression for downstream entities merged into S
        for d in downstream:
            d_locked = locked[d.entity_id]
            d_locked.merged_into_id = tgt.entity_id
            d_locked.updated_at = tx_now
            env_d = build_entity_cdc_envelope(
                tx, op_counter, d_locked, (VisibilityTier.PUBLIC_FULL.value, [], [])
            )
            await tx.upsert_entity(d_locked)
            await tx.emit_cdc_event(env_d)
            affected_tokens.append(f"REDIRECT:{d_locked.entity_id}")

        # 3. Differential alias union onto target (CDC emitted after fact rewrites for accurate visibility)
        s_own_unidx = False
        s_is_zero_fact_unidx = False
        s_pre_vis: tuple[str, list[str], list[str]] | None = None
        t_own_unidx = False
        t_has_substance = False
        t_pre_vis: tuple[str, list[str], list[str]] | None = None
        if tgt.entity_type in ("PolicyDoc", "Clause"):
            await resolve_policy_backing_doc_in_tx(tx, src, related_facts=s_facts)
            await resolve_policy_backing_doc_in_tx(tx, tgt, related_facts=t_facts)
            get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
            s_dids = extract_policy_doc_ids(src.normalized_aliases)
            s_dmap = {
                did: d for did in s_dids if (d := await get_doc_fn(did)) is not None
            }
            s_has_markers = bool(parse_unindexed_policy_marker_specs(src.normalized_aliases))
            s_own_unidx = (
                not s_dids or any(did not in s_dmap for did in s_dids)
            ) and not any(
                meid == src.entity_id
                for meid, _ in parse_unindexed_policy_markers(src.normalized_aliases)
            )
            t_dids = extract_policy_doc_ids(tgt.normalized_aliases)
            t_dmap = {
                did: d for did in t_dids if (d := await get_doc_fn(did)) is not None
            }
            t_has_markers = bool(parse_unindexed_policy_marker_specs(tgt.normalized_aliases))
            t_own_unidx = (
                not t_dids or any(did not in t_dmap for did in t_dids)
            ) and not any(
                meid == tgt.entity_id
                for meid, _ in parse_unindexed_policy_markers(tgt.normalized_aliases)
            )
            async def _filter_lineage_owner_facts(
                pool_facts: list[FactRecord],
                primary_own: bool,
            ) -> list[FactRecord]:
                if not primary_own or not caller_org:
                    return list(pool_facts)
                filtered: list[FactRecord] = []
                for pf_item in pool_facts:
                    pf_orgs = await collect_fact_owner_orgs_in_tx(tx, pf_item)
                    if not pf_orgs or caller_org in pf_orgs:
                        filtered.append(pf_item)
                return filtered

            s_marker_facts = await _filter_lineage_owner_facts(
                s_facts,
                bool(s_pol_info is not None and s_pol_info.has_own_primary_owner),
            )
            t_marker_facts = await _filter_lineage_owner_facts(
                t_facts,
                bool(t_pol_info is not None and t_pol_info.has_own_primary_owner),
            )
            s_has_substance = bool(s_marker_facts) or bool(s_dmap) or s_has_markers
            t_has_substance = bool(t_marker_facts) or bool(t_dmap) or t_has_markers
            if s_own_unidx and not s_has_substance:
                # 0-fact unindexed policy stub S: never stamp a restrictive `STRICT_ISOLATED` `acl_roles=[]` marker onto T!
                s_is_zero_fact_unidx = True
                s_own_unidx = False
            if t_own_unidx and not t_has_substance and s_has_substance:
                t_own_unidx = False
            if s_own_unidx:
                s_eval_facts = await extend_entity_facts_with_marker_fids_in_tx(
                    tx, src, s_marker_facts
                )
                s_pre_vis, _ = compute_policy_entity_visibility_and_mask(
                    src, s_dmap, s_eval_facts
                )
                if s_pre_vis[0] == VisibilityTier.STRICT_ISOLATED.value and (
                    not s_pre_vis[1] or not s_pre_vis[2]
                ):
                    s_fb_orgs = (
                        list(s_pre_vis[1])
                        if s_pre_vis[1]
                        else sorted(
                            {
                                o
                                for sf in s_marker_facts
                                for o in (*sf.owner_org_codes, *sf.base_owner_org_codes)
                                if o
                            }
                        )
                    )
                    if not s_fb_orgs and caller_org:
                        s_fb_orgs = [caller_org]
                    s_fb_roles = (
                        list(s_pre_vis[2])
                        if s_pre_vis[2]
                        else sorted(
                            {
                                r
                                for sf in s_marker_facts
                                for r in (*sf.effective_acl_roles, *sf.base_acl_roles)
                                if r
                            }
                        )
                    )
                    if s_fb_orgs and not s_fb_roles:
                        s_fb_roles = sorted(
                            {
                                r
                                for d in (*s_dmap.values(), *t_dmap.values())
                                for r in d.acl_roles
                                if r
                            }
                            | {
                                r
                                for tf in t_marker_facts
                                for r in (*tf.effective_acl_roles, *tf.base_acl_roles)
                                if r
                            }
                            | set(DEFAULT_STRICT_FALLBACK_ROLES)
                        )
                    s_pre_vis = (s_pre_vis[0], s_fb_orgs, s_fb_roles)
            if t_own_unidx:
                t_eval_facts = await extend_entity_facts_with_marker_fids_in_tx(
                    tx, tgt, t_marker_facts
                )
                t_pre_vis, _ = compute_policy_entity_visibility_and_mask(
                    tgt, t_dmap, t_eval_facts
                )
                if t_pre_vis[0] == VisibilityTier.STRICT_ISOLATED.value and (
                    not t_pre_vis[1] or not t_pre_vis[2]
                ):
                    t_fb_orgs = (
                        list(t_pre_vis[1])
                        if t_pre_vis[1]
                        else sorted(
                            {
                                o
                                for tf in t_marker_facts
                                for o in (*tf.owner_org_codes, *tf.base_owner_org_codes)
                                if o
                            }
                        )
                    )
                    if not t_fb_orgs and caller_org:
                        t_fb_orgs = [caller_org]
                    t_fb_roles = (
                        list(t_pre_vis[2])
                        if t_pre_vis[2]
                        else sorted(
                            {
                                r
                                for tf in t_marker_facts
                                for r in (*tf.effective_acl_roles, *tf.base_acl_roles)
                                if r
                            }
                        )
                    )
                    if t_fb_orgs and not t_fb_roles:
                        t_fb_roles = sorted(
                            {
                                r
                                for d in (*s_dmap.values(), *t_dmap.values())
                                for r in d.acl_roles
                                if r
                            }
                            | {
                                r
                                for sf in s_marker_facts
                                for r in (*sf.effective_acl_roles, *sf.base_acl_roles)
                                if r
                            }
                            | set(DEFAULT_STRICT_FALLBACK_ROLES)
                        )
                    t_pre_vis = (t_pre_vis[0], t_fb_orgs, t_fb_roles)

        # 4. Rewrite endpoints of facts referencing source (persist endpoint & mask updates FIRST,
        # then attach `UNINDEXED_POL:` markers onto `tgt`, and ONLY THEN recompute/cap fact visibilities!)
        rewritten_fact_cnt = 0
        merge_masked_fids: set[str] = set()
        migrated_s_items: list[tuple[FactRecord, tuple[str, str]]] = []
        for f in s_facts:
            old_ep = (f.subj_entity_id, f.obj_entity_id)
            new_subj = tgt.entity_id if f.subj_entity_id == src.entity_id else f.subj_entity_id
            new_obj = tgt.entity_id if f.obj_entity_id == src.entity_id else f.obj_entity_id

            # Self-loop check
            if new_subj == new_obj:
                if not f.is_masked:
                    f.is_masked = True
                    if f.invalidated_at is None:
                        f.invalidated_at = tx_now
                    ev_self = dict(f.chunk_evidence_map or {})
                    ev_self["__merge_self_masked__"] = {"masked": True}
                    f.chunk_evidence_map = ev_self
                    merge_masked_fids.add(f.fact_id)
                    affected_tokens.append(f"SELF_MASKED:{f.fact_id}")
                    env_f = build_fact_cdc_envelope(
                        tx,
                        op_counter,
                        f,
                        locked[f.subj_entity_id].canonical_name,
                        locked[f.obj_entity_id].canonical_name,
                    )
                    await tx.upsert_fact(f)
                    await tx.emit_cdc_event(env_f)
                    rewritten_fact_cnt += 1
                continue

            norm_subj, norm_obj = new_subj, new_obj
            if f.exclusivity_mode == ExclusivityMode.SYMMETRIC_EXCLUSIVE.value and norm_subj > norm_obj:
                norm_subj, norm_obj = norm_obj, norm_subj

            # Exclusivity conflict check against target's active/historical unmasked scope facts
            if not f.is_masked and f.exclusivity_mode in (
                ExclusivityMode.TARGET_EXCLUSIVE.value,
                ExclusivityMode.SYMMETRIC_EXCLUSIVE.value,
            ):
                t_scope = await tx.list_exclusive_scope_facts(
                    f.exclusivity_mode, norm_subj, norm_obj, f.rel_type, f.rel_sub_type
                )
                conflicts = [
                    ft
                    for ft in t_scope
                    if ft.fact_id != f.fact_id
                    and intervals_overlap(f.valid_from, f.valid_to, ft.valid_from, ft.valid_to)
                ]
                if conflicts:
                    if any(f.authority_rank <= ft.authority_rank for ft in conflicts):
                        f.is_masked = True
                        if f.invalidated_at is None:
                            f.invalidated_at = tx_now
                        merge_masked_fids.add(f.fact_id)
                        affected_tokens.append(f"SELF_MASKED:{f.fact_id}")
                        env_f = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            f,
                            locked[f.subj_entity_id].canonical_name,
                            locked[f.obj_entity_id].canonical_name,
                        )
                        await tx.upsert_fact(f)
                        await tx.emit_cdc_event(env_f)
                        rewritten_fact_cnt += 1
                        continue
                    for ft in conflicts:
                        ft.is_masked = True
                        if ft.invalidated_at is None:
                            ft.invalidated_at = tx_now
                        merge_masked_fids.add(ft.fact_id)
                        affected_tokens.append(f"TARGET_MASKED:{ft.fact_id}")
                        env_ft = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            ft,
                            locked[ft.subj_entity_id].canonical_name,
                            locked[ft.obj_entity_id].canonical_name,
                        )
                        await tx.upsert_fact(ft)
                        await tx.emit_cdc_event(env_ft)

            # Normal endpoint migration (persist structural endpoint change before capping;
            # record pre-merge support snapshot so SPLIT never kidnaps post-merge active support!)
            ev_snap = copy.deepcopy(f.chunk_evidence_map or {})
            if "__pre_merge_snapshot__" not in ev_snap:
                sub_raw = ev_snap.get("__submitter_orgs__")
                sub_orgs_snap = (
                    [o for o in (sub_raw.get("orgs") or []) if isinstance(o, str) and o]
                    if isinstance(sub_raw, dict)
                    else []
                )
                ev_snap["__pre_merge_snapshot__"] = {
                    "source_chunk_ids": list(f.source_chunk_ids),
                    "has_structured_support": bool(
                        f.has_structured_support or f.source_channel == "STRUCTURED_SYNC"
                    ),
                    "source_channel": f.source_channel,
                    "base_visibility_tier": f.base_visibility_tier,
                    "base_owner_org_codes": list(f.base_owner_org_codes),
                    "base_acl_roles": list(f.base_acl_roles),
                    "authority_rank": f.authority_rank,
                    "verbatim_quote": f.verbatim_quote,
                    "table_cell_ref": copy.deepcopy(f.table_cell_ref),
                    "acl_keys": [k for k in ev_snap if k.startswith("__acl__:")],
                    "submitter_orgs": sub_orgs_snap,
                    "was_masked": bool(f.is_masked),
                }
            f.chunk_evidence_map = ev_snap
            if f.subj_entity_id == src.entity_id:
                if (
                    f.exclusivity_mode == ExclusivityMode.SYMMETRIC_EXCLUSIVE.value
                    and tgt.entity_id > f.obj_entity_id
                ):
                    f.subj_entity_id, f.obj_entity_id = f.obj_entity_id, tgt.entity_id
                    affected_tokens.append(f"SWAP_SUBJ:{f.fact_id}")
                else:
                    f.subj_entity_id = tgt.entity_id
                    affected_tokens.append(f"SUBJ:{f.fact_id}")
            elif f.obj_entity_id == src.entity_id:
                if (
                    f.exclusivity_mode == ExclusivityMode.SYMMETRIC_EXCLUSIVE.value
                    and f.subj_entity_id > tgt.entity_id
                ):
                    f.subj_entity_id, f.obj_entity_id = tgt.entity_id, f.subj_entity_id
                    affected_tokens.append(f"SWAP_OBJ:{f.fact_id}")
                else:
                    f.obj_entity_id = tgt.entity_id
                    affected_tokens.append(f"OBJ:{f.fact_id}")

            await tx.upsert_fact(f)
            migrated_s_items.append((f, old_ep))

        # 5. Attach aliases + unindexed policy lineage markers onto target BEFORE capping facts!
        # Keep `SELF_MASKED` / `TARGET_MASKED` / pre-masked fact IDs in `m_fids` (and never coerce `[]` to `None`)
        # so when all `m_fids` of a lineage are masked, `derive_marker_spec_visibility` downgrades to `STRICT_ISOLATED`!
        if tgt.entity_type in (EntityType.COMPANY.value, EntityType.PERSON.value) and tgt.cert_no_hmac:
            tgt.normalized_aliases = [
                al for al in tgt.normalized_aliases if not al.startswith("OWNER_ORG:")
            ]
        existing_tgt_names = {tgt.canonical_name} | set(tgt.normalized_aliases)
        t_owners_mrg = extract_entity_owner_orgs(tgt.normalized_aliases)
        t_has_own_owner_org = bool(t_owners_mrg)
        t_is_empty_stub = (
            not t_facts
            and (not t_has_substance if tgt.entity_type in ("PolicyDoc", "Clause") else True)
            and not t_has_own_owner_org
            and not tgt.cert_no_hmac
        )
        t_has_indexed_doc = tgt.entity_type in ("PolicyDoc", "Clause") and (
            bool(t_dmap)
            or (bool(extract_policy_doc_ids(tgt.normalized_aliases)) and not t_own_unidx)
        )
        t_has_foreign_target_owner = (
            tgt.entity_type in ("PolicyDoc", "Clause")
            and bool(caller_org)
            and (
                (t_pol_info is not None and t_pol_info.has_foreign_primary_owner)
                or any(d.org_code != caller_org for d in t_dmap.values())
                or any(o != caller_org for o in t_owners_mrg)
                or (
                    not t_owners_mrg
                    and any(
                        did.startswith(("ext_", "prov_"))
                        and not is_own_ext_or_prov_doc_id(did, caller_org)
                        for did in t_dids
                    )
                )
            )
        )
        s_owners_mrg = extract_entity_owner_orgs(src.normalized_aliases)
        s_trusted_by_owner_org = (
            caller_org is not None
            and bool(s_owners_mrg)
            and set(s_owners_mrg) == {caller_org}
        )
        needs_owner_org_propagation = False
        cand_names: list[str] = []
        if not t_has_foreign_target_owner:
            if not has_internal_alias_prefix(src.canonical_name):
                cand_names.append(src.canonical_name)
            for raw_al in src.normalized_aliases:
                if has_internal_alias_prefix(raw_al):
                    if not raw_al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES):
                        continue
                    if tgt.entity_type in (
                        EntityType.COMPANY.value,
                        EntityType.PERSON.value,
                    ) and not raw_al.startswith("OWNER_ORG:"):
                        continue
                if raw_al.startswith("OWNER_ORG:") and not t_is_empty_stub:
                    continue
                if (
                    s_is_zero_fact_unidx
                    and t_has_substance
                    and raw_al.startswith(("DOC_ID:", "CLAUSE:"))
                ):
                    continue
                if tgt.entity_type in ("PolicyDoc", "Clause") and raw_al.startswith(
                    ("DOC_ID:", "CLAUSE:")
                ):
                    al_did = (
                        raw_al.split(":", 1)[1]
                        if raw_al.startswith("DOC_ID:")
                        else (raw_al.split(":", 2)[1] if len(raw_al.split(":", 2)) >= 2 else "")
                    )
                    if t_has_indexed_doc and (
                        al_did.startswith(("ext_", "prov_")) or al_did not in s_dmap
                    ):
                        continue
                    if (
                        caller_org is not None
                        and al_did.startswith(("ext_", "prov_"))
                        and not is_own_ext_or_prov_doc_id(al_did, caller_org)
                    ):
                        if not s_trusted_by_owner_org:
                            continue
                        needs_owner_org_propagation = True
                cand_names.append(raw_al)
            if (
                needs_owner_org_propagation
                and caller_org is not None
                and not t_has_own_owner_org
                and not t_has_indexed_doc
            ):
                cand_names.append(make_entity_owner_org_marker(caller_org))

        s_fact_ids = {sf.fact_id for sf in s_facts}
        if tgt.entity_type in ("PolicyDoc", "Clause") and not t_has_foreign_target_owner:
            if s_own_unidx and s_pre_vis is not None:
                s_all_fids = sorted(sf.fact_id for sf in s_marker_facts)
                cand_names.append(
                    make_unindexed_policy_marker(
                        src.entity_id,
                        s_pre_vis,
                        migrated_fact_ids=s_all_fids,
                    )
                )
            if t_own_unidx and t_pre_vis is not None:
                t_all_fids = sorted(tf.fact_id for tf in t_marker_facts)
                cand_names.append(
                    make_unindexed_policy_marker(
                        tgt.entity_id,
                        t_pre_vis,
                        migrated_fact_ids=t_all_fids,
                    )
                )

        for nm in cand_names:
            if nm and nm not in existing_tgt_names:
                tgt.normalized_aliases.append(nm)
                existing_tgt_names.add(nm)
                affected_tokens.append(f"ALIAS:{nm}")
        tgt.updated_at = tx_now
        await tx.upsert_entity(tgt)

        # 6. Now recompute & cap migrated source facts and pre-existing target facts against updated `tgt`!
        for f, old_ep in migrated_s_items:
            await _recompute_and_cap_fact_visibility_in_tx(tx, f, locked)
            env_mig = build_fact_cdc_envelope(
                tx,
                op_counter,
                f,
                locked[f.subj_entity_id].canonical_name,
                locked[f.obj_entity_id].canonical_name,
                old_endpoints=old_ep,
            )
            await tx.upsert_fact(f)
            await tx.emit_cdc_event(env_mig)
            rewritten_fact_cnt += 1

        step6_touched_fids: set[str] = {f.fact_id for f, _ in migrated_s_items}
        if tgt.entity_type in ("PolicyDoc", "Clause"):
            for ft in t_facts:
                if ft.fact_id in s_fact_ids:
                    continue
                cur_ft = await tx.get_fact(ft.fact_id)
                if cur_ft is None or cur_ft.is_masked:
                    continue
                prev_triplet = (
                    cur_ft.effective_visibility_tier,
                    list(cur_ft.owner_org_codes),
                    list(cur_ft.effective_acl_roles),
                )
                new_triplet = await _recompute_and_cap_fact_visibility_in_tx(
                    tx, cur_ft, locked
                )
                if new_triplet != prev_triplet:
                    affected_tokens.append(f"TGT_CAP:{cur_ft.fact_id}")
                    env_ft_cap = build_fact_cdc_envelope(
                        tx,
                        op_counter,
                        cur_ft,
                        locked[cur_ft.subj_entity_id].canonical_name,
                        locked[cur_ft.obj_entity_id].canonical_name,
                        scalar_only_change=False,
                    )
                    await tx.upsert_fact(cur_ft)
                    await tx.emit_cdc_event(env_ft_cap)
                    step6_touched_fids.add(cur_ft.fact_id)
                    rewritten_fact_cnt += 1

        recapped_mrg_fids, extra_pol_eids = await recap_dependent_policy_facts_in_tx(
            tx,
            op_counter,
            locked,
            {tgt.entity_id}
            | {f.subj_entity_id for f in s_facts}
            | {f.obj_entity_id for f in s_facts}
            | {f.subj_entity_id for f in t_facts}
            | {f.obj_entity_id for f in t_facts}
            | {f.subj_entity_id for f, _ in migrated_s_items}
            | {f.obj_entity_id for f, _ in migrated_s_items}
            - {src.entity_id},
        )
        rewritten_fact_cnt += len(recapped_mrg_fids - step6_touched_fids)
        for peid in sorted(extra_pol_eids - {src.entity_id, tgt.entity_id}):
            pent = locked.get(peid) or await tx.get_entity(peid)
            if pent is not None and pent.entity_status != EntityStatus.MERGED.value:
                pefacts = await tx.list_facts_for_entity(peid)
                await emit_entity_cdc_with_backing_doc_in_tx(
                    tx, op_counter, pent, pefacts
                )

        updated_t_facts = await tx.list_facts_for_entity(tgt.entity_id)
        await emit_entity_cdc_with_backing_doc_in_tx(
            tx, op_counter, tgt, updated_t_facts
        )

        _, commit_lsn_str, _, _ = tx.allocate_lsn(max(1, op_counter.seq))
        lineage = await tx.insert_merge_lineage(
            action_type=MergeActionType.MERGE.value,
            source_entity_id=src.entity_id,
            target_entity_id=tgt.entity_id,
            affected_fact_ids=affected_tokens,
            prev_entity_status=prev_status,
            parent_merge_id=None,
            operator_id=operator_id,
            reason=reason,
            commit_lsn=commit_lsn_str,
        )
        return {
            "lineage_id": lineage.lineage_id,
            "affected_fact_count": rewritten_fact_cnt,
            "compressed_redirect_count": len(downstream),
        }

    # Branch B: Reversible SPLIT (SPEC-003 §5.3.B)
    if action_type == MergeActionType.SPLIT.value:
        if parent_merge_id is None:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message="parent_merge_id is required when action_type == 'SPLIT'",
            )
        merge_rec = await tx.get_merge_lineage(parent_merge_id)
        if merge_rec is None:
            raise KanonError(
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message=f"parent_merge_id {parent_merge_id} not found",
            )
        if (
            merge_rec.action_type != MergeActionType.MERGE.value
            or merge_rec.source_entity_id != source_entity_id
            or await tx.has_split_for_merge(parent_merge_id)
        ):
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message="Invalid or already-split parent_merge_id for source_entity_id",
            )

        s_ent = await tx.get_entity(merge_rec.source_entity_id)
        t_ent = await tx.get_entity(merge_rec.target_entity_id)
        if s_ent is None or t_ent is None:
            raise KanonError(
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message="Merged source or target entity missing",
            )

        # LIFO chain constraint check: target must not have been subsequently merged into a third node C
        if t_ent.entity_status == EntityStatus.MERGED.value:
            blocking = await tx.find_latest_merge_for_source(t_ent.entity_id)
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message=(
                    f"Target entity {t_ent.entity_id} was subsequently merged; "
                    f"split the downstream merge first (LIFO order)."
                ),
                details={
                    "blocking_merge_lineage_id": blocking.lineage_id if blocking else None
                },
            )
        if s_ent.entity_status != EntityStatus.MERGED.value or s_ent.merged_into_id != t_ent.entity_id:
            raise KanonError(
                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                message="Source entity is not currently merged into the recorded target entity",
            )
        if caller_org is not None:
            src_mig_fids = [
                tok.split(":", 1)[1]
                for tok in merge_rec.affected_fact_ids
                if tok.startswith(
                    ("SUBJ:", "OBJ:", "SWAP_SUBJ:", "SWAP_OBJ:", "SELF_MASKED:")
                )
            ]
            src_mig_facts: list[FactRecord] = []
            seen_mig_fids: set[str] = set()
            for sfid in src_mig_fids:
                sf_rec = await tx.get_fact(sfid)
                if sf_rec is not None and sf_rec.fact_id not in seen_mig_fids:
                    seen_mig_fids.add(sf_rec.fact_id)
                    src_mig_facts.append(sf_rec)
            for sf_own in await tx.list_facts_for_entity(s_ent.entity_id):
                if sf_own.fact_id not in seen_mig_fids:
                    seen_mig_fids.add(sf_own.fact_id)
                    src_mig_facts.append(sf_own)

            get_doc_sp_fn = getattr(tx, "get_document_ro", tx.get_document)
            s_probe_sp = copy.deepcopy(s_ent)
            s_sp_dids: list[str] = []
            s_sp_dmap: dict[str, DocumentRecord] = {}
            if s_ent.entity_type in ("PolicyDoc", "Clause"):
                await resolve_policy_backing_doc_in_tx(
                    tx, s_probe_sp, related_facts=src_mig_facts
                )
                s_sp_dids = extract_policy_doc_ids(s_probe_sp.normalized_aliases)
                s_sp_dmap = {
                    did: d
                    for did in s_sp_dids
                    if (d := await get_doc_sp_fn(did)) is not None
                }
            all_src_sp_facts = await extend_entity_facts_with_marker_fids_in_tx(
                tx, s_probe_sp, src_mig_facts
            )
            s_primary_owners, s_has_explicit_primary_tier = (
                resolve_primary_owner_orgs_for_entity(
                    s_probe_sp, s_sp_dmap, all_src_sp_facts
                )
            )
            s_claimed_marker_fids = set(
                extract_marker_fact_ids(s_probe_sp.normalized_aliases)
            )
            eval_src_mig_facts = (
                filter_facts_for_entity_owners(
                    src_mig_facts,
                    s_primary_owners,
                    claimed_marker_fids=s_claimed_marker_fids,
                )
                if s_has_explicit_primary_tier
                else src_mig_facts
            )

            src_unm = [sf for sf in eval_src_mig_facts if not sf.is_masked]
            src_has_unm_pub = any(
                (
                    not sf.is_masked
                    or (
                        bool((sf.chunk_evidence_map or {}).get("__merge_self_masked__"))
                        and not bool((sf.chunk_evidence_map or {}).get("__gov_masked__"))
                    )
                )
                and sf.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                for sf in eval_src_mig_facts
            )
            src_has_non_pub = any(
                sf.effective_visibility_tier != VisibilityTier.PUBLIC_FULL.value
                or (sf.base_visibility_tier not in (None, VisibilityTier.PUBLIC_FULL.value))
                for sf in eval_src_mig_facts
            )
            stub_owners = extract_entity_owner_orgs(s_ent.normalized_aliases)
            tgt_owners = extract_entity_owner_orgs(t_ent.normalized_aliases)

            if t_ent.entity_type in ("PolicyDoc", "Clause"):
                t_probe_sp = copy.deepcopy(t_ent)
                await resolve_policy_backing_doc_in_tx(tx, t_probe_sp)
                t_sp_dids = extract_policy_doc_ids(t_probe_sp.normalized_aliases)
                t_sp_dmap = {
                    did: d
                    for did in t_sp_dids
                    if (d := await get_doc_sp_fn(did)) is not None
                }
                if any(d.org_code != caller_org for d in s_sp_dmap.values()):
                    raise KanonError(
                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                        message="Cross-org split of another org's indexed PolicyDoc/Clause forbidden",
                    )
                s_ext_dids = [
                    did
                    for did in s_sp_dids
                    if did.startswith(("ext_", "prov_")) and did not in s_sp_dmap
                ]
                t_ext_dids = [
                    did
                    for did in t_sp_dids
                    if did.startswith(("ext_", "prov_")) and did not in t_sp_dmap
                ]
                if s_sp_dmap:
                    s_owned_by_caller = all(
                        d.org_code == caller_org for d in s_sp_dmap.values()
                    )
                elif stub_owners:
                    s_owned_by_caller = set(stub_owners) == {caller_org}
                elif s_ext_dids:
                    s_owned_by_caller = all(
                        is_own_ext_or_prov_doc_id(did, caller_org) for did in s_ext_dids
                    )
                else:
                    s_owned_by_caller = bool(eval_src_mig_facts) and all(
                        [
                            await does_org_own_fact_in_tx(tx, sf, caller_org)
                            for sf in eval_src_mig_facts
                        ]
                    )

                if t_sp_dmap:
                    t_owned_by_caller = all(
                        d.org_code == caller_org for d in t_sp_dmap.values()
                    )
                elif tgt_owners:
                    t_owned_by_caller = set(tgt_owners) == {caller_org}
                elif t_ext_dids:
                    t_owned_by_caller = all(
                        is_own_ext_or_prov_doc_id(did, caller_org) for did in t_ext_dids
                    )
                else:
                    t_all_sp_facts = await tx.list_facts_for_entity(t_ent.entity_id)
                    t_non_src_facts = [
                        tf for tf in t_all_sp_facts if tf.fact_id not in seen_mig_fids
                    ] or t_all_sp_facts
                    t_owned_by_caller = bool(t_non_src_facts) and all(
                        [
                            await does_org_own_fact_in_tx(tx, tf, caller_org)
                            for tf in t_non_src_facts
                        ]
                    )

                if t_owned_by_caller:
                    pass
                elif s_owned_by_caller:
                    if not await _is_policy_entity_allowed_for_doc(
                        tx, t_ent, None, caller_org=caller_org
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org split of non-public PolicyDoc/Clause forbidden",
                        )
                    if any(d.org_code != caller_org for d in t_sp_dmap.values()) and (
                        bool(s_sp_dmap) or src_has_non_pub
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org split on another org's indexed PolicyDoc/Clause forbidden",
                        )
                else:
                    raise KanonError(
                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                        message="Cross-org split of another org's PolicyDoc/Clause merge forbidden",
                    )

            if t_ent.entity_type in (
                EntityType.COMPANY.value,
                EntityType.PERSON.value,
            ):
                if (
                    merge_rec.prev_entity_status == EntityStatus.PROVISIONAL.value
                    or not s_ent.cert_no_hmac
                ):
                    t_is_unc_sp = (
                        t_ent.entity_status == EntityStatus.PROVISIONAL.value
                        or not t_ent.cert_no_hmac
                    )
                    if stub_owners:
                        s_prov_owned = set(stub_owners) == {caller_org}
                    elif eval_src_mig_facts:
                        if not src_has_unm_pub:
                            chk_pool = src_unm if src_unm else eval_src_mig_facts
                            s_prov_owned = any(
                                [
                                    await does_org_own_fact_in_tx(tx, sf, caller_org)
                                    for sf in chk_pool
                                ]
                            )
                        else:
                            s_prov_owned = all(
                                [
                                    await does_org_own_fact_in_tx(tx, sf, caller_org)
                                    for sf in eval_src_mig_facts
                                ]
                            )
                    else:
                        s_prov_owned = not tgt_owners or caller_org in tgt_owners

                    if not t_is_unc_sp:
                        t_prov_owned = False
                    elif tgt_owners:
                        t_prov_owned = set(tgt_owners) == {caller_org}
                    else:
                        t_all_pfacts = await tx.list_facts_for_entity(t_ent.entity_id)
                        t_non_src_pfacts = [
                            tf for tf in t_all_pfacts if tf.fact_id not in seen_mig_fids
                        ] or t_all_pfacts
                        t_prov_owned = bool(t_non_src_pfacts) and all(
                            [
                                await does_org_own_fact_in_tx(tx, tf, caller_org)
                                for tf in t_non_src_pfacts
                            ]
                        )

                    if t_prov_owned:
                        if not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, t_ent, caller_org
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org split of non-public PROVISIONAL entity forbidden",
                            )
                    elif s_prov_owned:
                        if not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, s_ent, caller_org
                        ) or not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, t_ent, caller_org
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org split of non-public PROVISIONAL entity forbidden",
                            )
                    else:
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org split of another org's PROVISIONAL entity forbidden",
                        )
                else:
                    if not await is_provisional_entity_allowed_for_org_in_tx(
                        tx, s_ent, caller_org
                    ) or not await is_provisional_entity_allowed_for_org_in_tx(
                        tx, t_ent, caller_org
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org split of non-public PROVISIONAL entity forbidden",
                        )

        redirect_ids = [
            tok.split(":", 1)[1]
            for tok in merge_rec.affected_fact_ids
            if tok.startswith("REDIRECT:")
        ]
        added_aliases = {
            tok.split(":", 1)[1]
            for tok in merge_rec.affected_fact_ids
            if tok.startswith("ALIAS:")
        }
        fact_tokens = [
            tok
            for tok in merge_rec.affected_fact_ids
            if not tok.startswith(("REDIRECT:", "ALIAS:"))
        ]
        involved_fids = [tok.split(":", 1)[1] for tok in fact_tokens]

        involved_facts: dict[str, FactRecord] = {}
        extra_eids: set[str] = {s_ent.entity_id, t_ent.entity_id, *redirect_ids}
        for fid in involved_fids:
            f = await tx.get_fact(fid)
            if f:
                involved_facts[fid] = f
                extra_eids.add(f.subj_entity_id)
                extra_eids.add(f.obj_entity_id)
        tgt_pre_facts = (
            await tx.list_facts_for_entity(t_ent.entity_id)
            if t_ent.entity_type in ("PolicyDoc", "Clause")
            else []
        )
        for tf in tgt_pre_facts:
            extra_eids.add(tf.subj_entity_id)
            extra_eids.add(tf.obj_entity_id)

        extra_eids = await expand_transitive_policy_lock_eids_in_tx(tx, extra_eids)
        locked = await tx.lock_entities_ascending(list(extra_eids))
        src = locked[s_ent.entity_id]
        tgt = locked[t_ent.entity_id]

        # Restore source entity & downstream redirects & target aliases (CDC emitted after fact restoration)
        src.entity_status = merge_rec.prev_entity_status
        src.merged_into_id = None
        src.updated_at = tx_now

        moved_src_doc_tags: list[str] = []
        src_subtree_eids = {src.entity_id, *redirect_ids}
        if src.entity_type == EntityType.POLICY_DOC.value:
            for al in list(tgt.normalized_aliases):
                if al.startswith("DOC_ID:"):
                    did_al = al.split(":", 1)[1]
                    if (
                        did_al
                        and make_entity_id(EntityType.POLICY_DOC.value, doc_id=did_al)
                        in src_subtree_eids
                    ):
                        moved_src_doc_tags.append(al)
        elif src.entity_type == EntityType.CLAUSE.value:
            for al in list(tgt.normalized_aliases):
                if al.startswith("CLAUSE:"):
                    parts = al.split(":", 2)
                    if (
                        len(parts) == 3
                        and parts[1]
                        and make_entity_id(
                            EntityType.CLAUSE.value, doc_id=parts[1], section_path=parts[2]
                        )
                        in src_subtree_eids
                    ):
                        moved_src_doc_tags.append(al)
                        doc_tag = f"DOC_ID:{parts[1]}"
                        if not any(
                            other.startswith(f"CLAUSE:{parts[1]}:") and other != al
                            for other in tgt.normalized_aliases
                        ):
                            moved_src_doc_tags.append(doc_tag)
                        elif doc_tag not in src.normalized_aliases:
                            src.normalized_aliases.insert(0, doc_tag)
        for mtag in moved_src_doc_tags:
            if mtag not in src.normalized_aliases:
                src.normalized_aliases.insert(0, mtag)
        await tx.upsert_entity(src)

        for did in redirect_ids:
            if did in locked:
                d_ent = locked[did]
                d_ent.merged_into_id = src.entity_id
                d_ent.updated_at = tx_now
                env_d = build_entity_cdc_envelope(
                    tx, op_counter, d_ent, (VisibilityTier.PUBLIC_FULL.value, [], [])
                )
                await tx.upsert_entity(d_ent)
                await tx.emit_cdc_event(env_d)

        remove_tgt_aliases = set(added_aliases) | set(moved_src_doc_tags)
        if remove_tgt_aliases:
            tgt.normalized_aliases = [
                a for a in tgt.normalized_aliases if a not in remove_tgt_aliases
            ]
            tgt.updated_at = tx_now
            await tx.upsert_entity(tgt)

        # Phase A (Structural Persist): Revert ALL endpoint migrations and ALL unmaskings in `tx` FIRST
        # so SQL / copy-on-read `list_facts_for_entity` sees every restored fact on `src`/`tgt` during Phase B!
        endpoint_tokens = [
            tok for tok in fact_tokens if tok.startswith(("SUBJ:", "OBJ:", "SWAP_SUBJ:", "SWAP_OBJ:"))
        ]
        tgt_cap_tokens = [tok for tok in fact_tokens if tok.startswith("TGT_CAP:")]
        mask_tokens = [
            tok for tok in fact_tokens if tok.startswith(("SELF_MASKED:", "TARGET_MASKED:"))
        ]
        reverted_cnt = 0
        reverted_ep_items: list[tuple[FactRecord, tuple[str, str]]] = []
        retained_tgt_post_items: list[FactRecord] = []
        unmasked_items: list[FactRecord] = []

        for tok in endpoint_tokens:
            prefix, fid = tok.split(":", 1)
            f = involved_facts.get(fid)
            if f is None:
                continue
            old_ep = (f.subj_entity_id, f.obj_entity_id)
            ev_cur = copy.deepcopy(f.chunk_evidence_map or {})
            pre_snap = ev_cur.pop("__pre_merge_snapshot__", None)
            f.chunk_evidence_map = ev_cur

            retained_tgt_f: FactRecord | None = None
            if isinstance(pre_snap, dict) and not f.is_masked:
                pre_cids = set(pre_snap.get("source_chunk_ids") or [])
                post_cids = [cid for cid in f.source_chunk_ids if cid not in pre_cids]
                pre_acl_keys = set(pre_snap.get("acl_keys") or [])
                post_acl_keys = [
                    k for k in ev_cur if k.startswith("__acl__:") and k not in pre_acl_keys
                ]
                pre_has_st = bool(pre_snap.get("has_structured_support"))
                cur_has_st = bool(
                    f.has_structured_support or f.source_channel == "STRUCTURED_SYNC"
                )
                sub_cur = ev_cur.get("__submitter_orgs__")
                cur_sub_orgs = (
                    {o for o in (sub_cur.get("orgs") or []) if isinstance(o, str) and o}
                    if isinstance(sub_cur, dict)
                    else set()
                )
                pre_sub_orgs = set(pre_snap.get("submitter_orgs") or [])
                post_sub_orgs = sorted(cur_sub_orgs - pre_sub_orgs)
                added_post_st = (
                    (cur_has_st and not pre_has_st)
                    or bool(post_acl_keys)
                    or (cur_has_st and bool(post_sub_orgs))
                )
                if post_cids or added_post_st:
                    tgt_canon_fid = make_fact_id(
                        old_ep[0],
                        f.rel_type,
                        f.rel_sub_type,
                        old_ep[1],
                        f.external_biz_key,
                        f.valid_from,
                        f.exclusivity_mode,
                    )
                    existing_tc = await tx.get_fact(tgt_canon_fid)
                    if existing_tc is None or existing_tc.is_masked:
                        post_ev: dict[str, dict[str, Any]] = {}
                        for cid in post_cids:
                            if cid in ev_cur:
                                post_ev[cid] = copy.deepcopy(ev_cur[cid])
                        for ak in post_acl_keys:
                            post_ev[ak] = copy.deepcopy(ev_cur[ak])
                        if post_sub_orgs:
                            post_ev["__submitter_orgs__"] = {"orgs": post_sub_orgs}
                        retained_tgt_f = copy.deepcopy(f)
                        retained_tgt_f.fact_id = tgt_canon_fid
                        retained_tgt_f.subj_entity_id, retained_tgt_f.obj_entity_id = (
                            old_ep[0],
                            old_ep[1],
                        )
                        retained_tgt_f.source_chunk_ids = post_cids
                        retained_tgt_f.has_structured_support = bool(added_post_st)
                        retained_tgt_f.source_channel = (
                            "STRUCTURED_SYNC" if added_post_st else "DOC_EXTRACT"
                        )
                        if not added_post_st:
                            retained_tgt_f.base_visibility_tier = None
                            retained_tgt_f.base_owner_org_codes = []
                            retained_tgt_f.base_acl_roles = []
                        retained_tgt_f.chunk_evidence_map = post_ev
                        if post_cids and post_cids[0] in post_ev:
                            retained_tgt_f.verbatim_quote = post_ev[post_cids[0]].get(
                                "verbatim_quote"
                            )
                            retained_tgt_f.table_cell_ref = copy.deepcopy(
                                post_ev[post_cids[0]].get("table_cell_ref")
                            )

                        # Restore `f` onto `src` with only pre-merge support
                        restored_ev: dict[str, dict[str, Any]] = {}
                        for cid in pre_cids:
                            if cid in ev_cur:
                                restored_ev[cid] = copy.deepcopy(ev_cur[cid])
                        for ak in pre_acl_keys:
                            if ak in ev_cur:
                                restored_ev[ak] = copy.deepcopy(ev_cur[ak])
                        if pre_sub_orgs:
                            restored_ev["__submitter_orgs__"] = {
                                "orgs": sorted(pre_sub_orgs)
                            }
                        f.source_chunk_ids = list(pre_snap.get("source_chunk_ids") or [])
                        f.has_structured_support = pre_has_st
                        f.source_channel = str(
                            pre_snap.get("source_channel") or f.source_channel
                        )
                        f.base_visibility_tier = pre_snap.get("base_visibility_tier")
                        f.base_owner_org_codes = list(
                            pre_snap.get("base_owner_org_codes") or []
                        )
                        f.base_acl_roles = list(pre_snap.get("base_acl_roles") or [])
                        f.authority_rank = int(
                            pre_snap.get("authority_rank", f.authority_rank)
                        )
                        f.verbatim_quote = pre_snap.get("verbatim_quote")
                        f.table_cell_ref = copy.deepcopy(pre_snap.get("table_cell_ref"))
                        f.chunk_evidence_map = restored_ev

            if prefix == "SUBJ":
                f.subj_entity_id = src.entity_id
            elif prefix == "OBJ":
                f.obj_entity_id = src.entity_id
            elif prefix == "SWAP_SUBJ":
                # During MERGE: (S, other) became (other, T) because T > other; restore (S, other)
                other = f.subj_entity_id if f.obj_entity_id == tgt.entity_id else f.obj_entity_id
                s_cand, o_cand = src.entity_id, other
                if s_cand > o_cand:
                    s_cand, o_cand = o_cand, s_cand
                f.subj_entity_id, f.obj_entity_id = s_cand, o_cand
            elif prefix == "SWAP_OBJ":
                other = f.obj_entity_id if f.subj_entity_id == tgt.entity_id else f.subj_entity_id
                s_cand, o_cand = other, src.entity_id
                if s_cand > o_cand:
                    s_cand, o_cand = o_cand, s_cand
                f.subj_entity_id, f.obj_entity_id = s_cand, o_cand

            if retained_tgt_f is not None:
                shares_excl_scope = (
                    f.exclusivity_mode == ExclusivityMode.TARGET_EXCLUSIVE.value
                    and f.obj_entity_id == retained_tgt_f.obj_entity_id
                ) or (
                    f.exclusivity_mode == ExclusivityMode.SYMMETRIC_EXCLUSIVE.value
                    and bool(
                        {f.subj_entity_id, f.obj_entity_id}
                        & {retained_tgt_f.subj_entity_id, retained_tgt_f.obj_entity_id}
                    )
                )
                if shares_excl_scope and intervals_overlap(
                    f.valid_from, f.valid_to, retained_tgt_f.valid_from, retained_tgt_f.valid_to
                ):
                    if retained_tgt_f.authority_rank >= f.authority_rank:
                        f.is_masked = True
                        if f.invalidated_at is None:
                            f.invalidated_at = tx_now
                    else:
                        retained_tgt_f.is_masked = True
                        retained_tgt_f.invalidated_at = tx_now
                await tx.upsert_fact(retained_tgt_f)
                retained_tgt_post_items.append(retained_tgt_f)
            elif (
                isinstance(pre_snap, dict)
                and f.is_masked
                and not bool(pre_snap.get("was_masked"))
                and not bool(ev_cur.get("__gov_masked__"))
                and isinstance((ae_snap := ev_cur.get("__archived_evicted__")), dict)
                and isinstance((sup_fid_snap := ae_snap.get("superseded_by")), str)
                and bool(sup_fid_snap)
            ):
                sup_f_snap = await tx.get_fact(sup_fid_snap)
                sup_gov_masked = sup_f_snap is not None and bool(
                    (sup_f_snap.chunk_evidence_map or {}).get("__gov_masked__")
                )
                if not sup_gov_masked:
                    can_restore_unm = True
                    if f.exclusivity_mode in (
                        ExclusivityMode.TARGET_EXCLUSIVE.value,
                        ExclusivityMode.SYMMETRIC_EXCLUSIVE.value,
                    ):
                        peers_r = await tx.list_exclusive_scope_facts(
                            f.exclusivity_mode,
                            f.subj_entity_id,
                            f.obj_entity_id,
                            f.rel_type,
                            f.rel_sub_type,
                        )
                        if any(
                            p.fact_id != f.fact_id
                            and intervals_overlap(
                                f.valid_from, f.valid_to, p.valid_from, p.valid_to
                            )
                            for p in peers_r
                        ):
                            can_restore_unm = False
                    if can_restore_unm:
                        pre_cids_r = set(pre_snap.get("source_chunk_ids") or [])
                        pre_acl_keys_r = set(pre_snap.get("acl_keys") or [])
                        pre_sub_orgs_r = set(pre_snap.get("submitter_orgs") or [])
                        restored_ev_r: dict[str, dict[str, Any]] = {}
                        for cid in pre_cids_r:
                            if cid in ev_cur:
                                restored_ev_r[cid] = copy.deepcopy(ev_cur[cid])
                        for ak in pre_acl_keys_r:
                            if ak in ev_cur:
                                restored_ev_r[ak] = copy.deepcopy(ev_cur[ak])
                        if pre_sub_orgs_r:
                            restored_ev_r["__submitter_orgs__"] = {
                                "orgs": sorted(pre_sub_orgs_r)
                            }
                        f.source_chunk_ids = list(pre_snap.get("source_chunk_ids") or [])
                        f.has_structured_support = bool(
                            pre_snap.get("has_structured_support")
                        )
                        f.source_channel = str(
                            pre_snap.get("source_channel") or f.source_channel
                        )
                        f.base_visibility_tier = pre_snap.get("base_visibility_tier")
                        f.base_owner_org_codes = list(
                            pre_snap.get("base_owner_org_codes") or []
                        )
                        f.base_acl_roles = list(pre_snap.get("base_acl_roles") or [])
                        f.authority_rank = int(
                            pre_snap.get("authority_rank", f.authority_rank)
                        )
                        f.verbatim_quote = pre_snap.get("verbatim_quote")
                        f.table_cell_ref = copy.deepcopy(pre_snap.get("table_cell_ref"))
                        f.chunk_evidence_map = restored_ev_r
                        f.is_masked = False
                        f.invalidated_at = None if f.valid_to is None else tx_now

            await tx.upsert_fact(f)
            reverted_ep_items.append((f, old_ep))

        for tok in mask_tokens:
            _, fid = tok.split(":", 1)
            f = await tx.get_fact(fid) or involved_facts.get(fid)
            if f is None or not f.is_masked:
                continue
            can_unmask = not bool(
                (f.chunk_evidence_map or {}).get("__gov_masked__")
                or (f.chunk_evidence_map or {}).get("__archived_evicted__")
            )
            if can_unmask and f.exclusivity_mode in (
                ExclusivityMode.TARGET_EXCLUSIVE.value,
                ExclusivityMode.SYMMETRIC_EXCLUSIVE.value,
            ):
                peers = await tx.list_exclusive_scope_facts(
                    f.exclusivity_mode,
                    f.subj_entity_id,
                    f.obj_entity_id,
                    f.rel_type,
                    f.rel_sub_type,
                )
                if any(
                    p.fact_id != f.fact_id
                    and intervals_overlap(f.valid_from, f.valid_to, p.valid_from, p.valid_to)
                    for p in peers
                ):
                    can_unmask = False
            if can_unmask:
                f.is_masked = False
                if f.valid_to is None:
                    f.invalidated_at = None
                if f.chunk_evidence_map and "__merge_self_masked__" in f.chunk_evidence_map:
                    ev_clean = dict(f.chunk_evidence_map)
                    ev_clean.pop("__merge_self_masked__", None)
                    f.chunk_evidence_map = ev_clean
                await tx.upsert_fact(f)
                unmasked_items.append(f)

        # Phase B (Visibility Recompute & CDC): All structural state is now persisted in `tx`.
        phase_b_fids = (
            {f.fact_id for f, _ in reverted_ep_items}
            | {rf.fact_id for rf in retained_tgt_post_items}
            | {tok.split(":", 1)[1] for tok in tgt_cap_tokens}
            | {f.fact_id for f in unmasked_items}
        )
        recapped_extra, extra_pol_eids = await recap_dependent_policy_facts_in_tx(
            tx,
            op_counter,
            locked,
            extra_eids,
            force_policy_eids={
                e.entity_id
                for e in (src, tgt)
                if e.entity_type in ("PolicyDoc", "Clause")
            },
            skip_cdc_fids=phase_b_fids,
        )

        handled_split_fids: set[str] = set()
        for f, old_ep in reverted_ep_items:
            cur_f = await tx.get_fact(f.fact_id) or f
            await _recompute_and_cap_fact_visibility_in_tx(tx, cur_f, locked)
            env_f = build_fact_cdc_envelope(
                tx,
                op_counter,
                cur_f,
                locked[cur_f.subj_entity_id].canonical_name,
                locked[cur_f.obj_entity_id].canonical_name,
                old_endpoints=old_ep,
            )
            await tx.upsert_fact(cur_f)
            await tx.emit_cdc_event(env_f)
            handled_split_fids.add(cur_f.fact_id)
            reverted_cnt += 1

        for rf_post in retained_tgt_post_items:
            cur_rf = await tx.get_fact(rf_post.fact_id) or rf_post
            await _recompute_and_cap_fact_visibility_in_tx(tx, cur_rf, locked)
            env_rf = build_fact_cdc_envelope(
                tx,
                op_counter,
                cur_rf,
                locked[cur_rf.subj_entity_id].canonical_name,
                locked[cur_rf.obj_entity_id].canonical_name,
            )
            await tx.upsert_fact(cur_rf)
            await tx.emit_cdc_event(env_rf)
            handled_split_fids.add(cur_rf.fact_id)

        for tok in tgt_cap_tokens:
            _, fid = tok.split(":", 1)
            cur_f = await tx.get_fact(fid) or involved_facts.get(fid)
            if cur_f is None or cur_f.is_masked or cur_f.fact_id in handled_split_fids:
                continue
            handled_split_fids.add(cur_f.fact_id)
            await _recompute_and_cap_fact_visibility_in_tx(tx, cur_f, locked)
            env_f = build_fact_cdc_envelope(
                tx,
                op_counter,
                cur_f,
                locked[cur_f.subj_entity_id].canonical_name,
                locked[cur_f.obj_entity_id].canonical_name,
            )
            await tx.upsert_fact(cur_f)
            await tx.emit_cdc_event(env_f)
            reverted_cnt += 1

        for f_unm in unmasked_items:
            if f_unm.fact_id in handled_split_fids:
                continue
            cur_f = await tx.get_fact(f_unm.fact_id) or f_unm
            await _recompute_and_cap_fact_visibility_in_tx(tx, cur_f, locked)
            env_f = build_fact_cdc_envelope(
                tx,
                op_counter,
                cur_f,
                locked[cur_f.subj_entity_id].canonical_name,
                locked[cur_f.obj_entity_id].canonical_name,
            )
            await tx.upsert_fact(cur_f)
            await tx.emit_cdc_event(env_f)
            handled_split_fids.add(cur_f.fact_id)
            reverted_cnt += 1

        reverted_cnt += len(recapped_extra - handled_split_fids)

        # Emit restored entity CDC events with recomputed visibility after fact restoration
        src_facts_after = await tx.list_facts_for_entity(src.entity_id)
        await emit_entity_cdc_with_backing_doc_in_tx(
            tx, op_counter, src, src_facts_after
        )

        if (
            remove_tgt_aliases
            or tgt.entity_status == EntityStatus.PROVISIONAL.value
            or tgt.entity_type in ("PolicyDoc", "Clause")
        ):
            tgt_facts_after = await tx.list_facts_for_entity(tgt.entity_id)
            await emit_entity_cdc_with_backing_doc_in_tx(
                tx, op_counter, tgt, tgt_facts_after
            )

        for peid in sorted(extra_pol_eids - {src.entity_id, tgt.entity_id}):
            pent = locked.get(peid) or await tx.get_entity(peid)
            if pent is not None and pent.entity_status != EntityStatus.MERGED.value:
                pefacts = await tx.list_facts_for_entity(peid)
                await emit_entity_cdc_with_backing_doc_in_tx(
                    tx, op_counter, pent, pefacts
                )

        _, commit_lsn_str, _, _ = tx.allocate_lsn(max(1, op_counter.seq))
        split_lineage = await tx.insert_merge_lineage(
            action_type=MergeActionType.SPLIT.value,
            source_entity_id=src.entity_id,
            target_entity_id=tgt.entity_id,
            affected_fact_ids=list(merge_rec.affected_fact_ids),
            prev_entity_status=merge_rec.prev_entity_status,
            parent_merge_id=parent_merge_id,
            operator_id=operator_id,
            reason=reason,
            commit_lsn=commit_lsn_str,
        )
        return {
            "lineage_id": split_lineage.lineage_id,
            "affected_fact_count": reverted_cnt,
            "compressed_redirect_count": len(redirect_ids),
        }

    raise KanonError(
        code=ErrorCode.INVALID_ARGUMENT,
        message=f"Unsupported action_type: {action_type!r}",
    )


async def _is_policy_entity_allowed_for_doc(
    tx: RelationalTxPort,
    ent: EntityRecord,
    src_doc: DocumentRecord | None,
    caller_org: str | None = None,
    *,
    for_doc_ownership: bool = False,
    _visited: set[str] | None = None,
) -> bool:
    if ent.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
        return False
    seen = set(_visited or ())
    if ent.entity_id in seen:
        return False
    seen.add(ent.entity_id)
    eff_org = src_doc.org_code if src_doc is not None else caller_org
    ent_probe = copy.deepcopy(ent)
    await resolve_policy_backing_doc_in_tx(tx, ent_probe)
    get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
    doc_ids = extract_policy_doc_ids(ent_probe.normalized_aliases)
    dmap: dict[str, DocumentRecord] = {}
    for ref_doc_id in doc_ids:
        ref_doc = await get_doc_fn(ref_doc_id)
        if ref_doc is not None:
            dmap[ref_doc_id] = ref_doc

    for d in dmap.values():
        if for_doc_ownership:
            if not (eff_org is not None and d.org_code == eff_org):
                return False
        elif not (
            (eff_org is not None and d.org_code == eff_org)
            or d.visibility_tier == VisibilityTier.PUBLIC_FULL.value
        ):
            return False

    stub_owners = extract_entity_owner_orgs(ent_probe.normalized_aliases)
    if for_doc_ownership and stub_owners and (
        not eff_org or eff_org not in stub_owners or any(o != eff_org for o in stub_owners)
    ):
        return False
    for ref_doc_id in doc_ids:
        if ref_doc_id.startswith(("ext_", "prov_")):
            if stub_owners:
                if not eff_org or eff_org not in stub_owners:
                    return False
            elif not is_own_ext_or_prov_doc_id(ref_doc_id, eff_org):
                return False

    unindexed_ext_prov_ids = [
        did for did in doc_ids if did.startswith(("ext_", "prov_")) and did not in dmap
    ]
    has_own_primary_policy = bool(eff_org) and (
        (bool(dmap) and all(d.org_code == eff_org for d in dmap.values()))
        or (
            bool(stub_owners)
            and eff_org in stub_owners
            and not any(o != eff_org for o in stub_owners)
        )
        or (
            not dmap
            and not stub_owners
            and bool(unindexed_ext_prov_ids)
            and all(
                is_own_ext_or_prov_doc_id(did, eff_org)
                for did in unindexed_ext_prov_ids
            )
        )
    )

    marker_specs = parse_unindexed_policy_marker_specs(ent_probe.normalized_aliases)
    if marker_specs:
        all_efacts = await extend_entity_facts_with_marker_fids_in_tx(
            tx, ent_probe, await tx.list_facts_for_entity(ent_probe.entity_id)
        )
        primary_owners_m, _ = resolve_primary_owner_orgs_for_entity(
            ent_probe, dmap, all_efacts
        )
        claimed_m = set(extract_marker_fact_ids(ent_probe.normalized_aliases))
        eval_efacts_m = (
            all_efacts
            if for_doc_ownership
            else filter_facts_for_entity_owners(
                all_efacts, primary_owners_m, claimed_marker_fids=claimed_m
            )
        )
        eff_specs = expand_marker_specs_for_entity(
            marker_specs, eval_efacts_m, ent_probe.entity_id, owner_orgs=primary_owners_m
        )
        for ms in eff_specs:
            if not is_marker_spec_allowed_for_org(ms, eval_efacts_m, eff_org):
                return False
            if for_doc_ownership:
                ms_tier, ms_orgs, _ = derive_marker_spec_visibility(ms, eval_efacts_m)
                ms_is_pub = ms_tier == VisibilityTier.PUBLIC_FULL.value and (
                    ms[1] is None or ms[1][0] == VisibilityTier.PUBLIC_FULL.value
                )
                if not ms_is_pub:
                    if (
                        not eff_org
                        or any(o != eff_org for o in ms_orgs)
                        or (ms[1] is not None and any(o != eff_org for o in ms[1][1]))
                    ):
                        return False
                elif not has_own_primary_policy:
                    if ms[1] is not None and any(o != eff_org for o in ms[1][1]):
                        return False
                    if not (
                        bool(eff_org)
                        and bool(all_efacts)
                        and all(
                            [
                                eff_org in f.owner_org_codes
                                or await does_org_own_fact_in_tx(tx, f, eff_org)
                                for f in all_efacts
                            ]
                        )
                    ):
                        return False
                elif (
                    ms[0] == ent_probe.entity_id
                    and ms[1] is not None
                    and any(o != eff_org for o in ms[1][1])
                ):
                    return False
        if for_doc_ownership and not has_own_primary_policy:
            for f in all_efacts:
                if (
                    f.effective_visibility_tier != VisibilityTier.PUBLIC_FULL.value
                    or (f.base_visibility_tier not in (None, VisibilityTier.PUBLIC_FULL.value))
                    or (
                        f.is_masked
                        and bool((f.chunk_evidence_map or {}).get("__gov_masked__"))
                    )
                ) and not (
                    bool(eff_org)
                    and (
                        eff_org in f.owner_org_codes
                        or await does_org_own_fact_in_tx(tx, f, eff_org)
                    )
                ):
                    return False

    if ent_probe.entity_status == EntityStatus.MERGED.value:
        own_facts = await tx.list_facts_for_entity(ent_probe.entity_id)
        if (
            own_facts
            and not has_own_primary_policy
            and not (
                bool(eff_org)
                and all(
                    [
                        eff_org in f.owner_org_codes
                        or await does_org_own_fact_in_tx(tx, f, eff_org)
                        for f in own_facts
                    ]
                )
            )
        ):
            return False
        if not own_facts and stub_owners and (not eff_org or eff_org not in stub_owners):
            find_latest_mrg_fn = getattr(tx, "find_latest_merge_for_source", None)
            if not callable(find_latest_mrg_fn):
                return False
            latest_mrg = await find_latest_mrg_fn(ent_probe.entity_id)
            mig_fids = (
                [
                    tok.split(":", 1)[1]
                    for tok in latest_mrg.affected_fact_ids
                    if tok.startswith(
                        ("SUBJ:", "OBJ:", "SWAP_SUBJ:", "SWAP_OBJ:", "SELF_MASKED:")
                    )
                ]
                if latest_mrg is not None
                else []
            )
            has_pub_mig = False
            for mfid in mig_fids:
                mf = await tx.get_fact(mfid)
                if (
                    mf is not None
                    and (
                        not mf.is_masked
                        or (
                            bool((mf.chunk_evidence_map or {}).get("__merge_self_masked__"))
                            and not bool((mf.chunk_evidence_map or {}).get("__gov_masked__"))
                        )
                    )
                    and mf.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                ):
                    has_pub_mig = True
                    break
            if not has_pub_mig:
                return False
        next_eid = ent_probe.merged_into_id
        if not next_eid or next_eid == ent_probe.entity_id:
            return False
        next_ent = await tx.get_entity(next_eid)
        if next_ent is None:
            return False
        return await _is_policy_entity_allowed_for_doc(
            tx,
            next_ent,
            src_doc,
            caller_org=eff_org,
            for_doc_ownership=for_doc_ownership,
            _visited=seen,
        )

    if not marker_specs and has_unindexed_policy_lineage(
        ent_probe.entity_type, ent_probe.normalized_aliases, dmap
    ):
        if has_own_primary_policy:
            return True
        all_efacts = await tx.list_facts_for_entity(ent_probe.entity_id)
        if for_doc_ownership:
            return (
                bool(eff_org)
                and bool(all_efacts)
                and all(
                    [
                        eff_org in f.owner_org_codes
                        or await does_org_own_fact_in_tx(tx, f, eff_org)
                        for f in all_efacts
                    ]
                )
            )
        primary_owners_u, _ = resolve_primary_owner_orgs_for_entity(
            ent_probe, dmap, all_efacts
        )
        own_efacts_u = filter_facts_for_entity_owners(all_efacts, primary_owners_u)
        efacts = [f for f in own_efacts_u if not f.is_masked]
        pool = [f for f in efacts if f.valid_to is None] or efacts
        if not pool:
            if (
                own_efacts_u
                and bool(eff_org)
                and all(
                    [
                        eff_org in f.owner_org_codes
                        or await does_org_own_fact_in_tx(tx, f, eff_org)
                        for f in own_efacts_u
                    ]
                )
            ):
                return True
            if stub_owners:
                return bool(eff_org) and eff_org in stub_owners
            return (
                bool(doc_ids)
                and all(
                    did in dmap or is_own_ext_or_prov_doc_id(did, eff_org)
                    for did in doc_ids
                )
            )
        is_mixed_dids = bool(dmap) or len(doc_ids) > 1
        if is_mixed_dids:
            return all(
                f.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                or (bool(eff_org) and eff_org in f.owner_org_codes)
                for f in pool
            )
        return any(
            f.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value for f in pool
        ) or (bool(eff_org) and all(eff_org in f.owner_org_codes for f in pool))

    return True


async def _find_1_to_2_hop_org_matches_in_tx(
    tx: RelationalTxPort,
    person_ids: list[str],
    co_org_ids: set[str],
    caller_org: str | None,
) -> list[str]:
    if not person_ids or not co_org_ids:
        return []

    def _edge_visible(f: FactRecord) -> bool:
        if f.valid_to is not None or f.is_masked:
            return False
        if f.effective_visibility_tier in (
            VisibilityTier.PUBLIC_FULL.value,
            VisibilityTier.CROSS_ORG_CLUE.value,
        ):
            return True
        return bool(caller_org and caller_org in f.owner_org_codes)

    matched: list[str] = []
    for pid in person_ids:
        pfacts = [f for f in await tx.list_facts_for_entity(pid) if _edge_visible(f)]
        neighbors = {
            (f.obj_entity_id if f.subj_entity_id == pid else f.subj_entity_id)
            for f in pfacts
        }
        if neighbors & co_org_ids:
            matched.append(pid)
            continue
        found_2hop = False
        for mid in neighbors:
            mfacts = [f for f in await tx.list_facts_for_entity(mid) if _edge_visible(f)]
            hop2 = {
                (f.obj_entity_id if f.subj_entity_id == mid else f.subj_entity_id)
                for f in mfacts
            }
            if hop2 & co_org_ids:
                found_2hop = True
                break
        if found_2hop:
            matched.append(pid)
    return matched


async def _prepare_review_endpoint_in_tx(
    tx: RelationalTxPort,
    *,
    explicit_id: str | None,
    raw_name: str | None,
    raw_type: str | None,
    raw_cert: str | None,
    co_org_ids: set[str],
    src_doc: DocumentRecord | None,
    caller_org: str | None = None,
    cert_hmac_key: bytes,
    cert_aes_key: bytes,
    kms_key_version: int,
    tx_now: datetime,
    pending_new: dict[str, EntityRecord] | None = None,
) -> tuple[str, EntityRecord | None]:
    """Resolve or prepare a new endpoint entity in memory (persisted in ascending order before lock)."""
    pending_map = pending_new if pending_new is not None else {}
    eff_org = src_doc.org_code if src_doc is not None else caller_org
    if explicit_id is not None:
        if not isinstance(explicit_id, str) or not explicit_id.strip():
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message="Explicit endpoint entity_id must be a non-empty string",
            )
        raw_exp = await tx.get_entity(explicit_id)
        if raw_exp is not None:
            if raw_exp.entity_type in (
                EntityType.POLICY_DOC.value,
                EntityType.CLAUSE.value,
            ) and not await _is_policy_entity_allowed_for_doc(
                tx, raw_exp, src_doc, caller_org=eff_org
            ):
                raise KanonError(
                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                    message="Cross-org non-public PolicyDoc/Clause reference forbidden in review",
                )
            if raw_exp.entity_type in (
                EntityType.COMPANY.value,
                EntityType.PERSON.value,
            ) and not await is_provisional_entity_allowed_for_org_in_tx(
                tx, raw_exp, eff_org
            ):
                raise KanonError(
                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                    message="Cross-org non-public PROVISIONAL entity reference forbidden in review",
                )
        resolved = await resolve_tx_merge_chain(tx, explicit_id)
        existing_exp = await tx.get_entity(resolved)
        if existing_exp is None:
            raise KanonError(
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message=f"Referenced endpoint entity {explicit_id!r} not found",
            )
        if existing_exp.entity_type in (
            EntityType.POLICY_DOC.value,
            EntityType.CLAUSE.value,
        ) and not await _is_policy_entity_allowed_for_doc(
            tx, existing_exp, src_doc, caller_org=eff_org
        ):
            raise KanonError(
                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                message="Cross-org non-public PolicyDoc/Clause reference forbidden in review",
            )
        if existing_exp.entity_type in (
            EntityType.COMPANY.value,
            EntityType.PERSON.value,
        ) and not await is_provisional_entity_allowed_for_org_in_tx(
            tx, existing_exp, eff_org
        ):
            raise KanonError(
                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                message="Cross-org non-public PROVISIONAL entity reference forbidden in review",
            )
        return resolved, None

    if raw_name is not None and (not isinstance(raw_name, str) or not raw_name.strip()):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="Endpoint name in review candidate must be a non-empty string",
        )
    if raw_cert is not None and not isinstance(raw_cert, str):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="Endpoint cert_no in review candidate must be a string",
        )
    etype = raw_type if raw_type is not None else EntityType.COMPANY.value
    if not isinstance(etype, str) or etype not in (
        EntityType.COMPANY.value,
        EntityType.PERSON.value,
        EntityType.POLICY_DOC.value,
        EntityType.CLAUSE.value,
    ):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message=f"Unsupported entity_type in review candidate: {etype!r}",
        )
    norm_name = _normalize_review_name(raw_name or "未知实体")
    if has_internal_alias_prefix(norm_name):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="Endpoint name in review candidate cannot start with a reserved internal alias prefix",
        )
    if raw_cert:
        if etype in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"{etype} endpoint cannot carry cert_no",
            )
        try:
            hmac_hex = compute_cert_no_hmac(raw_cert, cert_hmac_key)
            cipher_blob = encrypt_cert_no(raw_cert, cert_aes_key, kms_key_version)
            masked_str = mask_cert_no(raw_cert)
            eid = make_entity_id(etype, cert_no_hmac=hmac_hex)
        except ValueError as exc:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"Invalid certificate number in review candidate: {exc}",
            ) from exc
        found = await tx.find_entity_by_cert_hmac(etype, hmac_hex)
        if found is not None:
            res_found_id = await resolve_tx_merge_chain(tx, found.entity_id)
            res_found_ent = await tx.get_entity(res_found_id)
            if res_found_ent is not None and not await is_provisional_entity_allowed_for_org_in_tx(
                tx, res_found_ent, eff_org
            ):
                raise KanonError(
                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                    message="Cross-org non-public PROVISIONAL entity reference forbidden in review",
                )
            return res_found_id, None
        in_pending_pe = next(
            (
                pe
                for pe in pending_map.values()
                if pe.entity_type == etype and pe.cert_no_hmac == hmac_hex
            ),
            None,
        )
        if in_pending_pe is not None:
            if (
                norm_name
                and norm_name != in_pending_pe.canonical_name
                and not has_internal_alias_prefix(norm_name)
                and norm_name not in in_pending_pe.normalized_aliases
            ):
                in_pending_pe.normalized_aliases = sorted(
                    {*in_pending_pe.normalized_aliases, norm_name}
                )
            return in_pending_pe.entity_id, None
        while eid in pending_map or await tx.get_entity(eid) is not None:
            eid = f"ent_{uuid7_hex()}"
        ent = EntityRecord(
            entity_id=eid,
            entity_type=etype,
            canonical_name=norm_name,
            normalized_aliases=[],
            cert_no_hmac=hmac_hex,
            cert_no_cipher=cipher_blob,
            cert_no_masked=masked_str,
            risk_status="正常",
            entity_status=EntityStatus.VERIFIED.value,
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=tx_now,
            updated_at=tx_now,
        )
        pending_map[eid] = ent
        return eid, ent

    if etype == EntityType.PERSON.value:
        # Bare Person name without cert_no MUST NOT bind VERIFIED Person without unique 1~2 hop co-org (#7)
        if co_org_ids:
            p_cands = [
                p
                for p in await tx.find_entities_by_name_or_alias(
                    EntityType.PERSON.value, norm_name
                )
                if await is_provisional_entity_allowed_for_org_in_tx(tx, p, eff_org)
            ]
            if p_cands:
                matched_ids = await _find_1_to_2_hop_org_matches_in_tx(
                    tx,
                    [p.entity_id for p in p_cands],
                    co_org_ids,
                    eff_org,
                )
                if len(matched_ids) == 1:
                    return matched_ids[0], None
        eid = make_entity_id(EntityType.PERSON.value)
        while eid in pending_map or await tx.get_entity(eid) is not None:
            eid = make_entity_id(EntityType.PERSON.value)
        ent = EntityRecord(
            entity_id=eid,
            entity_type=EntityType.PERSON.value,
            canonical_name=norm_name,
            normalized_aliases=(
                [make_entity_owner_org_marker(eff_org)] if eff_org else []
            ),
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status=EntityStatus.PROVISIONAL.value,
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=tx_now,
            updated_at=tx_now,
        )
        pending_map[eid] = ent
        return eid, ent

    matches = await tx.find_entities_by_name_or_alias(etype, norm_name)
    if etype in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
        allowed_matches = [
            m
            for m in matches
            if await _is_policy_entity_allowed_for_doc(tx, m, src_doc, caller_org=eff_org)
        ]
        if len(allowed_matches) == 1:
            return allowed_matches[0].entity_id, None
        ext_etype = (
            EntityType.CLAUSE.value
            if etype == EntityType.CLAUSE.value
            else EntityType.POLICY_DOC.value
        )
        in_pending_ext = next(
            (
                pe.entity_id
                for pe in pending_map.values()
                if pe.entity_type == ext_etype and pe.canonical_name == norm_name
            ),
            None,
        )
        if in_pending_ext is not None:
            return in_pending_ext, None
        ext_doc_key = f"ext_{eff_org}_{norm_name}" if eff_org else f"ext_{norm_name}"
        if ext_etype == EntityType.CLAUSE.value:
            eid = make_entity_id(
                EntityType.CLAUSE.value, doc_id=ext_doc_key, section_path=norm_name
            )
        else:
            eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=ext_doc_key)
        existing_ext = await tx.get_entity(eid)
        if eid in pending_map or existing_ext is not None:
            if eid not in pending_map and existing_ext is not None:
                resolved_ext = await resolve_tx_merge_chain(tx, existing_ext.entity_id)
                resolved_ext_ent = await tx.get_entity(resolved_ext)
                if (
                    existing_ext.entity_type == ext_etype
                    and resolved_ext_ent is not None
                    and resolved_ext_ent.entity_type == ext_etype
                    and await _is_policy_entity_allowed_for_doc(
                        tx,
                        existing_ext,
                        src_doc,
                        caller_org=eff_org,
                        for_doc_ownership=True,
                    )
                    and await _is_policy_entity_allowed_for_doc(
                        tx,
                        resolved_ext_ent,
                        src_doc,
                        caller_org=eff_org,
                        for_doc_ownership=True,
                    )
                ):
                    return resolved_ext, None
            base_ext_doc_key = ext_doc_key
            while eid in pending_map or await tx.get_entity(eid) is not None:
                ext_doc_key = f"{base_ext_doc_key}_{secrets.token_hex(4)}"
                if ext_etype == EntityType.CLAUSE.value:
                    eid = make_entity_id(
                        EntityType.CLAUSE.value, doc_id=ext_doc_key, section_path=norm_name
                    )
                else:
                    eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=ext_doc_key)
        ent = EntityRecord(
            entity_id=eid,
            entity_type=ext_etype,
            canonical_name=norm_name,
            normalized_aliases=[
                f"DOC_ID:{ext_doc_key}",
                *([make_entity_owner_org_marker(eff_org)] if eff_org else []),
            ],
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status=EntityStatus.PROVISIONAL.value,
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=tx_now,
            updated_at=tx_now,
        )
        pending_map[eid] = ent
        return eid, ent

    verified = [
        m
        for m in matches
        if m.entity_status == EntityStatus.VERIFIED.value
        and await is_provisional_entity_allowed_for_org_in_tx(tx, m, eff_org)
    ]
    if len(verified) == 1:
        return verified[0].entity_id, None

    eid = make_entity_id(etype)
    while eid in pending_map or await tx.get_entity(eid) is not None:
        eid = make_entity_id(etype)
    ent = EntityRecord(
        entity_id=eid,
        entity_type=etype,
        canonical_name=norm_name,
        normalized_aliases=(
            [make_entity_owner_org_marker(eff_org)] if eff_org else []
        ),
        cert_no_hmac=None,
        cert_no_cipher=None,
        cert_no_masked=None,
        risk_status="正常",
        entity_status=EntityStatus.PROVISIONAL.value,
        merged_into_id=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        created_at=tx_now,
        updated_at=tx_now,
    )
    pending_map[eid] = ent
    return eid, ent


async def execute_review_decision_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    *,
    review_id: int,
    approve: bool,
    ontology_rules: dict[str, OntologySchemaRule],
    tx_now: datetime,
    modified_candidate: dict[str, Any] | None = None,
    caller_org: str | None = None,
    cert_hmac_key: bytes = b"0" * 32,
    cert_aes_key: bytes = b"1" * 32,
    kms_key_version: int = 1,
) -> ReviewStatus:
    item = await tx.get_review_item(review_id)
    if item is None:
        raise KanonError(
            code=ErrorCode.RESOURCE_NOT_FOUND, message=f"review_id {review_id} not found"
        )
    if item.status != ReviewStatus.PENDING.value:
        raise KanonError(
            code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
            message=f"review_id {review_id} is already decided with status={item.status!r}",
        )
    doc = await tx.get_document(item.doc_id) if item.doc_id else None
    item_orgs = [
        o for o in (item.candidate_json.get("owner_org_codes") or []) if isinstance(o, str) and o
    ]
    sub_org = item.candidate_json.get("submitter_org_code")
    if not item_orgs and isinstance(sub_org, str) and sub_org:
        item_orgs = [sub_org]
    if caller_org is not None:
        if doc is not None and doc.org_code != caller_org:
            raise KanonError(
                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                message=f"Caller org_code {caller_org!r} cannot decide review belonging to {doc.org_code!r}",
            )
        if doc is None and item_orgs and caller_org not in item_orgs:
            raise KanonError(
                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                message=f"Caller org_code {caller_org!r} cannot decide review belonging to {item_orgs!r}",
            )

    if not approve:
        await tx.update_review_status(review_id, ReviewStatus.REJECTED.value)
        return ReviewStatus.REJECTED

    if modified_candidate is not None:
        try:
            validate_modified_candidate_fields(modified_candidate)
        except ValueError as exc:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=str(exc),
            ) from exc

    cand = copy.deepcopy(item.candidate_json)
    doc_vis = (doc.visibility_tier, [doc.org_code], list(doc.acl_roles)) if doc else None
    cand_orgs = [o for o in (cand.get("owner_org_codes") or []) if isinstance(o, str) and o]
    eff_caller_org = (
        doc.org_code if doc is not None else (cand_orgs[0] if cand_orgs else caller_org)
    )
    if modified_candidate:
        clean_mod = {
            k: copy.deepcopy(v)
            for k, v in modified_candidate.items()
            if k not in ("effective_visibility_tier", "owner_org_codes", "effective_acl_roles")
        }
        if (
            any(k in clean_mod for k in ("subj_name", "subj_type", "subj_cert_no"))
            and "subj_entity_id" not in clean_mod
        ):
            orig_sid = cand.pop("subj_entity_id", None)
            if isinstance(orig_sid, str) and orig_sid:
                raw_orig_s = await tx.get_entity(orig_sid)
                orig_sent = await tx.get_entity(await resolve_tx_merge_chain(tx, orig_sid))
                s_allowed = True
                for chk_s in (raw_orig_s, orig_sent):
                    if chk_s is None:
                        continue
                    if chk_s.entity_type in (
                        EntityType.POLICY_DOC.value,
                        EntityType.CLAUSE.value,
                    ) and not await _is_policy_entity_allowed_for_doc(
                        tx, chk_s, doc, caller_org=eff_caller_org
                    ):
                        s_allowed = False
                        break
                    if chk_s.entity_type in (
                        EntityType.COMPANY.value,
                        EntityType.PERSON.value,
                    ) and not await is_provisional_entity_allowed_for_org_in_tx(
                        tx, chk_s, eff_caller_org
                    ):
                        s_allowed = False
                        break
                if not s_allowed:
                    if "subj_name" not in clean_mod:
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org non-public entity reference forbidden in review",
                        )
                    cand.pop("subj_name", None)
                    cand.pop("subj_type", None)
                    cand.pop("subj_cert_no", None)
                elif orig_sent is not None:
                    cand.setdefault("subj_type", orig_sent.entity_type)
                    cand.setdefault("subj_name", orig_sent.canonical_name)
        if (
            any(k in clean_mod for k in ("obj_name", "obj_type", "obj_cert_no"))
            and "obj_entity_id" not in clean_mod
        ):
            orig_oid = cand.pop("obj_entity_id", None)
            if isinstance(orig_oid, str) and orig_oid:
                raw_orig_o = await tx.get_entity(orig_oid)
                orig_oent = await tx.get_entity(await resolve_tx_merge_chain(tx, orig_oid))
                o_allowed = True
                for chk_o in (raw_orig_o, orig_oent):
                    if chk_o is None:
                        continue
                    if chk_o.entity_type in (
                        EntityType.POLICY_DOC.value,
                        EntityType.CLAUSE.value,
                    ) and not await _is_policy_entity_allowed_for_doc(
                        tx, chk_o, doc, caller_org=eff_caller_org
                    ):
                        o_allowed = False
                        break
                    if chk_o.entity_type in (
                        EntityType.COMPANY.value,
                        EntityType.PERSON.value,
                    ) and not await is_provisional_entity_allowed_for_org_in_tx(
                        tx, chk_o, eff_caller_org
                    ):
                        o_allowed = False
                        break
                if not o_allowed:
                    if "obj_name" not in clean_mod:
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org non-public entity reference forbidden in review",
                        )
                    cand.pop("obj_name", None)
                    cand.pop("obj_type", None)
                    cand.pop("obj_cert_no", None)
                elif orig_oent is not None:
                    cand.setdefault("obj_type", orig_oent.entity_type)
                    cand.setdefault("obj_name", orig_oent.canonical_name)
        cand.update(clean_mod)

    raw_co_orgs = cand.get("co_occurring_org_entity_ids")
    if raw_co_orgs is not None and (
        not isinstance(raw_co_orgs, list)
        or not all(isinstance(x, str) and bool(x.strip()) for x in raw_co_orgs)
    ):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="co_occurring_org_entity_ids in review candidate must be a list of non-empty strings",
        )
    for sk in ("rel_sub_type", "external_biz_key", "verbatim_quote"):
        if cand.get(sk) is not None and not isinstance(cand.get(sk), str):
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"{sk} in review candidate must be a string or null",
            )
    if cand.get("table_cell_ref") is not None and not isinstance(cand.get("table_cell_ref"), dict):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="table_cell_ref in review candidate must be a JSON object or null",
        )

    co_orgs: set[str] = set(raw_co_orgs or [])
    s_is_uncert_person = (
        not cand.get("subj_entity_id")
        and not cand.get("subj_cert_no")
        and cand.get("subj_type") == EntityType.PERSON.value
    )
    o_is_uncert_person = (
        not cand.get("obj_entity_id")
        and not cand.get("obj_cert_no")
        and cand.get("obj_type") == EntityType.PERSON.value
    )

    subj_id: str | None = None
    subj_new: EntityRecord | None = None
    obj_id: str | None = None
    obj_new: EntityRecord | None = None
    pending_new: dict[str, EntityRecord] = {}

    if not s_is_uncert_person:
        subj_id, subj_new = await _prepare_review_endpoint_in_tx(
            tx,
            explicit_id=cand.get("subj_entity_id"),
            raw_name=cand.get("subj_name"),
            raw_type=cand.get("subj_type"),
            raw_cert=cand.get("subj_cert_no"),
            co_org_ids=co_orgs,
            src_doc=doc,
            caller_org=eff_caller_org,
            cert_hmac_key=cert_hmac_key,
            cert_aes_key=cert_aes_key,
            kms_key_version=kms_key_version,
            tx_now=tx_now,
            pending_new=pending_new,
        )
        s_ent_chk = subj_new or pending_new.get(subj_id) or await tx.get_entity(subj_id)
        if (
            s_ent_chk is not None
            and s_ent_chk.entity_type == EntityType.COMPANY.value
            and s_ent_chk.entity_status != EntityStatus.PROVISIONAL.value
        ):
            co_orgs.add(subj_id)

    if not o_is_uncert_person:
        obj_id, obj_new = await _prepare_review_endpoint_in_tx(
            tx,
            explicit_id=cand.get("obj_entity_id"),
            raw_name=cand.get("obj_name"),
            raw_type=cand.get("obj_type"),
            raw_cert=cand.get("obj_cert_no"),
            co_org_ids=co_orgs,
            src_doc=doc,
            caller_org=eff_caller_org,
            cert_hmac_key=cert_hmac_key,
            cert_aes_key=cert_aes_key,
            kms_key_version=kms_key_version,
            tx_now=tx_now,
            pending_new=pending_new,
        )
        o_ent_chk = obj_new or pending_new.get(obj_id) or await tx.get_entity(obj_id)
        if (
            o_ent_chk is not None
            and o_ent_chk.entity_type == EntityType.COMPANY.value
            and o_ent_chk.entity_status != EntityStatus.PROVISIONAL.value
        ):
            co_orgs.add(obj_id)

    if subj_id is None:
        subj_id, subj_new = await _prepare_review_endpoint_in_tx(
            tx,
            explicit_id=cand.get("subj_entity_id"),
            raw_name=cand.get("subj_name"),
            raw_type=cand.get("subj_type"),
            raw_cert=cand.get("subj_cert_no"),
            co_org_ids=co_orgs,
            src_doc=doc,
            caller_org=eff_caller_org,
            cert_hmac_key=cert_hmac_key,
            cert_aes_key=cert_aes_key,
            kms_key_version=kms_key_version,
            tx_now=tx_now,
            pending_new=pending_new,
        )
    if obj_id is None:
        obj_id, obj_new = await _prepare_review_endpoint_in_tx(
            tx,
            explicit_id=cand.get("obj_entity_id"),
            raw_name=cand.get("obj_name"),
            raw_type=cand.get("obj_type"),
            raw_cert=cand.get("obj_cert_no"),
            co_org_ids=co_orgs,
            src_doc=doc,
            caller_org=eff_caller_org,
            cert_hmac_key=cert_hmac_key,
            cert_aes_key=cert_aes_key,
            kms_key_version=kms_key_version,
            tx_now=tx_now,
            pending_new=pending_new,
        )

    for e_item in (subj_new, obj_new):
        if e_item is not None:
            pending_new.setdefault(e_item.entity_id, e_item)
    for new_eid in sorted(pending_new):
        await tx.insert_entity_if_absent(pending_new[new_eid])
    rev_lock_eids = await expand_transitive_policy_lock_eids_in_tx(
        tx, {subj_id, obj_id}, include_exclusive_neighbors=True
    )
    locked = await tx.lock_entities_ascending(sorted(rev_lock_eids))
    subj_created = subj_id in pending_new
    obj_created = obj_id in pending_new

    default_rank = 80 if (doc is None or doc.doc_category == DocCategory.POLICY.value) else 50
    raw_rank = cand.get("authority_rank", default_rank)
    if isinstance(raw_rank, bool):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message=f"Invalid authority_rank in review candidate: {raw_rank!r}",
        )
    try:
        rank = int(raw_rank)
    except (TypeError, ValueError) as exc:
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message=f"Invalid authority_rank in review candidate: {raw_rank!r}",
        ) from exc
    if not (1 <= rank <= 100):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message=f"authority_rank must be between 1 and 100; got {rank}",
        )
    raw_props = cand.get("rel_props")
    if raw_props is not None and not isinstance(raw_props, dict):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="rel_props in review candidate must be a JSON object",
        )
    fallback_date = doc.publish_date if doc is not None else tx_now.date()
    if modified_candidate and "valid_from" in modified_candidate:
        vf_raw = modified_candidate["valid_from"]
        if not isinstance(vf_raw, str) or not vf_raw.strip():
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"Invalid valid_from in modified_candidate: {vf_raw!r}",
            )
        try:
            vf = date.fromisoformat(vf_raw.strip())
        except ValueError as exc:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"Invalid valid_from in modified_candidate: {vf_raw!r}",
            ) from exc
    else:
        vf = _parse_review_date(cand.get("valid_from"), fallback_date)

    if modified_candidate and "valid_to" in modified_candidate:
        if modified_candidate["valid_to"] is None:
            vt = None
        else:
            vt_raw = modified_candidate["valid_to"]
            if not isinstance(vt_raw, str) or not vt_raw.strip():
                raise KanonError(
                    code=ErrorCode.INVALID_ARGUMENT,
                    message=f"Invalid valid_to in modified_candidate: {vt_raw!r}",
                )
            try:
                vt = date.fromisoformat(vt_raw.strip())
            except ValueError as exc:
                raise KanonError(
                    code=ErrorCode.INVALID_ARGUMENT,
                    message=f"Invalid valid_to in modified_candidate: {vt_raw!r}",
                ) from exc
            if vt <= vf:
                raise KanonError(
                    code=ErrorCode.INVALID_ARGUMENT,
                    message=f"valid_to ({vt}) must be > valid_from ({vf})",
                )
    else:
        vt = _parse_review_date(cand.get("valid_to"), fallback_date) if cand.get("valid_to") else None
        if vt is not None and vt <= vf:
            if modified_candidate and "valid_from" in modified_candidate:
                raise KanonError(
                    code=ErrorCode.INVALID_ARGUMENT,
                    message=f"valid_to ({vt}) must be > valid_from ({vf})",
                )
            vt = None

    if "rel_type" not in cand or not isinstance(cand["rel_type"], str) or not cand["rel_type"]:
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="Review candidate must specify rel_type",
        )

    if item.trigger_reason == "AUTHORITY_RANK_SUPPRESSED":
        rule = ontology_rules.get(cand["rel_type"])
        excl = rule.resolve_exclusivity(cand.get("rel_sub_type") or "") if rule else "NONE"
        if excl == "NONE":
            ex = await tx.find_non_exclusive_fact(
                "",
                subj_id,
                obj_id,
                cand["rel_type"],
                cand.get("rel_sub_type") or "",
                cand.get("external_biz_key") or "",
                vf,
            )
            if ex is not None:
                rank = max(rank, ex.authority_rank)
            else:
                rank = max(rank, 100)
        else:
            scope = await tx.list_exclusive_scope_facts(
                excl, subj_id, obj_id, cand["rel_type"], cand.get("rel_sub_type") or ""
            )
            overlaps = [e for e in scope if intervals_overlap(vf, vt, e.valid_from, e.valid_to)]
            rank = max([rank, 100, *(e.authority_rank for e in overlaps)])

    if eff_caller_org is not None:
        chk_rule = ontology_rules.get(cand["rel_type"])
        chk_excl = (
            chk_rule.resolve_exclusivity(cand.get("rel_sub_type") or "")
            if chk_rule
            else "NONE"
        )
        ns_id, no_id = subj_id, obj_id
        if chk_excl == ExclusivityMode.SYMMETRIC_EXCLUSIVE.value and ns_id > no_id:
            ns_id, no_id = no_id, ns_id
        probe_facts = list(await tx.list_facts_for_entity(no_id))
        if ns_id != no_id:
            seen_pf = {pf.fact_id for pf in probe_facts}
            for pf in await tx.list_facts_for_entity(ns_id):
                if pf.fact_id not in seen_pf:
                    probe_facts.append(pf)
        for pf in probe_facts:
            if (
                pf.is_masked
                and pf.subj_entity_id == ns_id
                and pf.obj_entity_id == no_id
                and pf.rel_type == cand["rel_type"]
                and pf.rel_sub_type == (cand.get("rel_sub_type") or "")
                and pf.external_biz_key == (cand.get("external_biz_key") or "")
                and pf.valid_from == vf
                and requires_cross_org_masked_ownership_guard(pf)
            ):
                pf_owners = await collect_fact_owner_orgs_in_tx(tx, pf)
                if pf_owners and pf_owners != {eff_caller_org}:
                    raise KanonError(
                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                        message="Cross-org override of masked fact owned by another org forbidden",
                    )

    base_tier = (
        doc.visibility_tier
        if doc
        else str(cand.get("effective_visibility_tier") or VisibilityTier.PUBLIC_FULL.value)
    )
    base_orgs = [doc.org_code] if doc else list(cand.get("owner_org_codes") or [])
    base_roles = list(doc.acl_roles) if doc else list(cand.get("effective_acl_roles") or [])

    bitemp_impacted: set[str] = set()
    await apply_bitemporal_facts_in_tx(
        tx,
        op_counter,
        [
            CandidateFactInput(
                subj_entity_id=subj_id,
                obj_entity_id=obj_id,
                rel_type=cand["rel_type"],
                rel_sub_type=cand.get("rel_sub_type") or "",
                external_biz_key=cand.get("external_biz_key") or "",
                rel_props=cand.get("rel_props") or {},
                source_channel="REVIEW_APPROVED",
                authority_rank=rank,
                source_chunk_ids=[item.chunk_id] if item.chunk_id else [],
                verbatim_quote=cand.get("verbatim_quote"),
                table_cell_ref=cand.get("table_cell_ref"),
                report_publish_date=doc.publish_date if doc else None,
                confidence=float(item.nli_score or 0.90),
                valid_from=vf,
                valid_to=vt,
                base_visibility_tier=base_tier,
                base_owner_org_codes=base_orgs,
                base_acl_roles=base_roles,
                source_doc_id=item.doc_id,
                submitter_org_code=eff_caller_org,
            )
        ],
        locked,
        ontology_rules,
        tx_now,
        impacted_entity_ids_out=bitemp_impacted,
    )

    _, impacted_pol_eids = await recap_dependent_policy_facts_in_tx(
        tx, op_counter, locked, bitemp_impacted | {subj_id, obj_id}
    )

    emitted_ep: set[str] = set()
    for eid, created in ((subj_id, subj_created), (obj_id, obj_created)):
        if eid in emitted_ep:
            continue
        emitted_ep.add(eid)
        le = locked[eid]
        is_unindexed_policy = (
            eid in impacted_pol_eids
            or await is_policy_entity_fact_dependent_in_tx(tx, le)
        )
        if created or le.entity_status == EntityStatus.PROVISIONAL.value or is_unindexed_policy:
            efacts = await tx.list_facts_for_entity(eid)
            await emit_entity_cdc_with_backing_doc_in_tx(
                tx,
                op_counter,
                le,
                efacts,
                fallback_non_policy_doc_vis=doc_vis,
            )

    for extra_eid in sorted((bitemp_impacted | impacted_pol_eids) - emitted_ep):
        extra_ent = locked.get(extra_eid) or await tx.get_entity(extra_eid)
        if extra_ent is None or extra_ent.entity_status == EntityStatus.MERGED.value:
            continue
        is_dep_pol = (
            extra_eid in impacted_pol_eids
            or await is_policy_entity_fact_dependent_in_tx(tx, extra_ent)
        )
        if extra_ent.entity_status == EntityStatus.PROVISIONAL.value or is_dep_pol:
            efacts = await tx.list_facts_for_entity(extra_eid)
            await emit_entity_cdc_with_backing_doc_in_tx(
                tx, op_counter, extra_ent, efacts
            )

    await tx.update_review_status(review_id, ReviewStatus.APPROVED.value)
    return ReviewStatus.APPROVED
