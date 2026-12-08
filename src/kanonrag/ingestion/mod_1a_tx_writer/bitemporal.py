"""Bi-temporal segmentation, authority rank arbitration, visibility aggregation & CDC helpers (SPEC-003 §4)."""

from __future__ import annotations

import copy
import hashlib
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Any

from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    compute_bucket_id,
    extract_entity_owner_orgs,
    extract_ext_or_prov_doc_owner_org,
    extract_marker_fact_ids,
    extract_policy_doc_ids,
    extract_unindexed_policy_markers,
    has_unindexed_policy_lineage,
    is_own_ext_or_prov_doc_id,
    jcs_canonicalize,
    make_entity_id,
    make_fact_id,
    normalize_policy_doc_id_aliases,
    parse_unindexed_policy_marker_specs,
    uuid7_hex,
)
from kanonrag.core.domain.enums import (
    VISIBILITY_RANK,
    CdcEventType,
    EntityStatus,
    EntityType,
    ExclusivityMode,
    ReviewTriggerReason,
    VisibilityTier,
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
from kanonrag.storage.ports.interfaces import RelationalStorePort, RelationalTxPort

DEFAULT_STRICT_FALLBACK_ROLES: tuple[str, ...] = (
    "ROLE_ANALYST",
    "ROLE_CREDIT_ANALYST",
    "ROLE_DATA_STEWARD",
    "ROLE_INGEST_WRITER",
    "ROLE_KG_GOVERNOR",
    "ROLE_SECRET_AUDIT",
)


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
    submitter_org_code: str | None = None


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


def _has_chunkless_baseline_support(cand: CandidateFactInput) -> bool:
    """Return True when candidate carries chunk-independent baseline support (`STRUCTURED_SYNC` or chunkless review)."""
    return cand.source_channel == "STRUCTURED_SYNC" or (
        not cand.source_chunk_ids
        and cand.source_channel in ("REVIEW_APPROVED", "MANUAL_REVIEW")
    )


def _merge_chunk_evidence_maps(
    existing_map: dict[str, dict[str, Any]] | None,
    cand: CandidateFactInput,
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = (
        copy.deepcopy(existing_map) if existing_map else {}
    )
    if cand.submitter_org_code:
        prev_sub = merged.get("__submitter_orgs__")
        prev_orgs = (
            [o for o in (prev_sub.get("orgs") or []) if isinstance(o, str) and o]
            if isinstance(prev_sub, dict)
            else []
        )
        merged["__submitter_orgs__"] = {
            "orgs": sorted(set(prev_orgs) | {cand.submitter_org_code})
        }
    if cand.verbatim_quote is None and cand.table_cell_ref is None:
        return merged

    if cand.source_chunk_ids and cand.source_channel != "STRUCTURED_SYNC":
        for cid in cand.source_chunk_ids:
            prev_raw = merged.get(cid)
            prev_ev = prev_raw if isinstance(prev_raw, dict) else {}
            slot: dict[str, Any] = {
                "verbatim_quote": cand.verbatim_quote
                if cand.verbatim_quote is not None
                else prev_ev.get("verbatim_quote"),
                "table_cell_ref": copy.deepcopy(cand.table_cell_ref)
                if cand.table_cell_ref is not None
                else copy.deepcopy(prev_ev.get("table_cell_ref")),
            }
            if cand.source_channel != "DOC_EXTRACT":
                slot["visibility_tier"] = (
                    cand.base_visibility_tier or VisibilityTier.PUBLIC_FULL.value
                )
                slot["owner_org_codes"] = sorted({o for o in cand.base_owner_org_codes if o})
                slot["acl_roles"] = sorted({r for r in cand.base_acl_roles if r})
            merged[cid] = slot
        return merged

    chan = cand.source_channel or "STRUCTURED_SYNC"
    tier = cand.base_visibility_tier or VisibilityTier.PUBLIC_FULL.value
    orgs = sorted({o for o in cand.base_owner_org_codes if o})
    roles = sorted({r for r in cand.base_acl_roles if r})
    sig_src = f"{chan}|{tier}|{','.join(orgs)}|{','.join(roles)}"
    sig_hex = hashlib.sha1(sig_src.encode("utf-8")).hexdigest()[:12]
    slot_key = f"__acl__:{chan}:{','.join(orgs) or '_'}:{tier}:{sig_hex}"
    prev_raw = merged.get(slot_key)
    prev_ev = prev_raw if isinstance(prev_raw, dict) else {}
    next_seq = (
        max(
            (int(v.get("seq", 0)) for v in merged.values() if isinstance(v, dict)),
            default=0,
        )
        + 1
    )
    merged[slot_key] = {
        "source_channel": chan,
        "visibility_tier": tier,
        "owner_org_codes": orgs,
        "acl_roles": roles,
        "verbatim_quote": cand.verbatim_quote
        if cand.verbatim_quote is not None
        else prev_ev.get("verbatim_quote"),
        "table_cell_ref": copy.deepcopy(cand.table_cell_ref)
        if cand.table_cell_ref is not None
        else copy.deepcopy(prev_ev.get("table_cell_ref")),
        "seq": next_seq,
    }
    return merged


def intersect_visibility_triplets(
    a: tuple[str, list[str], list[str]],
    b: tuple[str, list[str], list[str]],
) -> tuple[str, list[str], list[str]]:
    """Compute the stricter (least-permissive) intersection of two `(tier, orgs, roles)` ACL triplets."""
    tier_a, orgs_a, roles_a = a
    tier_b, orgs_b, roles_b = b
    tier = min((tier_a, tier_b), key=lambda t: VISIBILITY_RANK.get(t, 1))
    if tier == VisibilityTier.PUBLIC_FULL.value:
        return (
            tier,
            sorted({o for o in (*orgs_a, *orgs_b) if o}),
            sorted({r for r in (*roles_a, *roles_b) if r}),
        )
    if tier_a == VisibilityTier.PUBLIC_FULL.value:
        return tier, sorted({o for o in orgs_b if o}), sorted({r for r in roles_b if r})
    if tier_b == VisibilityTier.PUBLIC_FULL.value:
        return tier, sorted({o for o in orgs_a if o}), sorted({r for r in roles_a if r})
    return (
        tier,
        sorted({o for o in orgs_a if o} & {o for o in orgs_b if o}),
        sorted({r for r in roles_a if r} & {r for r in roles_b if r}),
    )


def intersect_document_visibility(
    doc_a: DocumentRecord, doc_b: DocumentRecord
) -> tuple[str, list[str], list[str]]:
    """Intersect ACL visibility across two endpoint documents so edge visibility never exceeds either end."""
    return intersect_visibility_triplets(
        (doc_a.visibility_tier, [doc_a.org_code], list(doc_a.acl_roles)),
        (doc_b.visibility_tier, [doc_b.org_code], list(doc_b.acl_roles)),
    )


def _derive_fact_pool_union_visibility(
    facts: list[FactRecord],
) -> tuple[str, list[str], list[str]]:
    unmasked = [f for f in facts if not f.is_masked]
    pool = [f for f in unmasked if f.valid_to is None] or unmasked
    if not pool:
        return VisibilityTier.STRICT_ISOLATED.value, [], []
    best_tier = max(
        (f.effective_visibility_tier for f in pool),
        key=lambda t: VISIBILITY_RANK.get(t, 1),
    )
    orgs = sorted({o for f in pool for o in f.owner_org_codes if o})
    roles = sorted({r for f in pool for r in f.effective_acl_roles if r})
    return best_tier, orgs, roles


def _extract_fact_fallback_orgs(f: FactRecord) -> set[str]:
    orgs = {o for o in (*f.owner_org_codes, *f.base_owner_org_codes) if o}
    if not orgs and f.chunk_evidence_map:
        sub = f.chunk_evidence_map.get("__submitter_orgs__")
        if isinstance(sub, dict):
            orgs.update(
                o for o in (sub.get("orgs") or []) if isinstance(o, str) and o
            )
    return orgs


def resolve_primary_owner_orgs_for_entity(
    entity: EntityRecord,
    docs_map: Mapping[str, DocumentRecord] | None = None,
    related_facts: Iterable[FactRecord] | None = None,
    *,
    explicit_owner_orgs: Iterable[str] | None = None,
) -> tuple[list[str], bool]:
    """Resolve primary owner orgs via the 4-tier rule:
    (1) `docs_map` `org_code`, (2) `OWNER_ORG:`, (3) `ext_`/`prov_` prefix,
    (4) all-facts fallback ONLY when tiers 1-3 (and self marker lineage) are empty.
    """
    if explicit_owner_orgs is not None:
        exp = sorted({o for o in explicit_owner_orgs if o})
        if exp:
            return exp, True
    if entity.entity_type in ("PolicyDoc", "Clause") and docs_map:
        cand_dids = extract_policy_doc_ids(entity.normalized_aliases)
        doc_orgs = sorted(
            {
                docs_map[did].org_code
                for did in cand_dids
                if did in docs_map and docs_map[did].org_code
            }
        )
        if not doc_orgs:
            stub_chk = extract_entity_owner_orgs(entity.normalized_aliases)
            det_orgs = sorted(
                {
                    d.org_code
                    for d in docs_map.values()
                    if d.org_code
                    and make_entity_id("PolicyDoc", doc_id=d.doc_id) == entity.entity_id
                    and (not stub_chk or set(stub_chk) == {d.org_code})
                }
            )
            if det_orgs:
                doc_orgs = det_orgs
        if doc_orgs:
            return doc_orgs, True
    stub_owners = extract_entity_owner_orgs(entity.normalized_aliases)
    if stub_owners:
        return sorted(set(stub_owners)), True
    if entity.entity_type in ("PolicyDoc", "Clause"):
        cand_dids = extract_policy_doc_ids(entity.normalized_aliases)
        ext_orgs: list[str] = []
        for did in cand_dids:
            if did.startswith(("ext_", "prov_")) and (not docs_map or did not in docs_map):
                p_org = extract_ext_or_prov_doc_owner_org(did)
                if p_org and p_org not in ext_orgs:
                    ext_orgs.append(p_org)
        if ext_orgs:
            return sorted(ext_orgs), True
        fact_list = list(related_facts) if related_facts is not None else []
        for meid, m_tr, m_fids in parse_unindexed_policy_marker_specs(
            entity.normalized_aliases
        ):
            if meid == entity.entity_id:
                mtr_orgs = [o for o in m_tr[1] if o] if m_tr is not None else []
                if mtr_orgs:
                    return sorted(set(mtr_orgs)), True
                if m_fids and fact_list:
                    mf_set = set(m_fids)
                    mf_orgs = sorted(
                        {
                            o
                            for f in fact_list
                            if f.fact_id in mf_set
                            for o in _extract_fact_fallback_orgs(f)
                            if o
                        }
                    )
                    if mf_orgs:
                        return mf_orgs, True
    if related_facts is not None:
        fb_orgs = sorted(
            {o for f in related_facts for o in _extract_fact_fallback_orgs(f) if o}
        )
        return fb_orgs, False
    return [], False


def filter_facts_for_entity_owners(
    related_facts: list[FactRecord],
    owner_orgs: Iterable[str] | None,
    *,
    claimed_marker_fids: set[str] | None = None,
) -> list[FactRecord]:
    """Exclude purely foreign incident citations (where no primary owner org appears in `_extract_fact_fallback_orgs(f)`)."""
    owners = {o for o in (owner_orgs or ()) if o}
    if not owners or not related_facts:
        return related_facts
    claimed = claimed_marker_fids or set()
    return [
        f
        for f in related_facts
        if f.fact_id in claimed
        or not (f_orgs := _extract_fact_fallback_orgs(f))
        or not f_orgs.isdisjoint(owners)
    ]


def derive_marker_spec_visibility(
    marker_spec: tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None],
    related_facts: list[FactRecord],
    *,
    fallback_roles: Iterable[str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Resolve current `(tier, orgs, roles)` for a single `UNINDEXED_POL:` lineage marker."""
    _, m_tr, m_fids = marker_spec
    if m_fids is not None:
        fid_set = set(m_fids)
        m_related = [f for f in related_facts if f.fact_id in fid_set]
        m_unmasked = [f for f in m_related if not f.is_masked]
        if m_unmasked:
            dyn_vis = _derive_fact_pool_union_visibility(m_unmasked)
            return intersect_visibility_triplets(m_tr, dyn_vis) if m_tr is not None else dyn_vis
        has_any_gov_mask = any(
            bool((f.chunk_evidence_map or {}).get("__gov_masked__"))
            for f in m_related
        )
        m_pub_or_clue_self = [
            f
            for f in m_related
            if f.is_masked
            and not has_any_gov_mask
            and (
                bool((f.chunk_evidence_map or {}).get("__merge_self_masked__"))
                or (
                    bool((f.chunk_evidence_map or {}).get("__archived_evicted__"))
                    and (
                        not isinstance(
                            (ae := (f.chunk_evidence_map or {}).get("__archived_evicted__")),
                            dict,
                        )
                        or not ae.get("superseded_by")
                        or ae.get("superseded_by") not in fid_set
                    )
                )
            )
            and f.effective_visibility_tier
            in (
                VisibilityTier.CROSS_ORG_CLUE.value,
                VisibilityTier.PUBLIC_FULL.value,
            )
        ]
        if (
            m_tr is not None
            and m_tr[0]
            in (
                VisibilityTier.CROSS_ORG_CLUE.value,
                VisibilityTier.PUBLIC_FULL.value,
            )
            and m_pub_or_clue_self
        ):
            dyn_self = _derive_fact_pool_union_visibility(
                [replace(f, is_masked=False) for f in m_pub_or_clue_self]
            )
            return intersect_visibility_triplets(m_tr, dyn_self)
        fb_orgs = sorted(
            {o for f in m_related for o in _extract_fact_fallback_orgs(f)}
            | ({o for o in m_tr[1] if o} if m_tr is not None else set())
        )
        fb_roles = sorted(
            {r for f in m_related for r in (*f.effective_acl_roles, *f.base_acl_roles) if r}
            | ({r for r in m_tr[2] if r} if m_tr is not None else set())
        )
        if fb_orgs and not fb_roles:
            fb_roles = sorted(
                {r for f in related_facts for r in (*f.effective_acl_roles, *f.base_acl_roles) if r}
                | {r for r in (fallback_roles or ()) if r}
                | set(DEFAULT_STRICT_FALLBACK_ROLES)
            )
        dyn_empty = (VisibilityTier.STRICT_ISOLATED.value, fb_orgs, fb_roles)
        if m_tr is not None:
            eff_mtr = (
                (m_tr[0], m_tr[1], fb_roles)
                if m_tr[0] != VisibilityTier.PUBLIC_FULL.value and not m_tr[2] and fb_roles
                else m_tr
            )
            return intersect_visibility_triplets(eff_mtr, dyn_empty)
        return dyn_empty
    if m_tr is not None:
        return m_tr[0], list(m_tr[1]), list(m_tr[2])
    return derive_strictest_policy_fact_visibility(
        related_facts, marker_specs=None, fallback_roles=fallback_roles
    )


def is_marker_spec_allowed_for_org(
    marker_spec: tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None],
    all_entity_facts: list[FactRecord],
    eff_org: str | None,
) -> bool:
    """Check whether `eff_org` may attach facts/documents to an entity carrying `marker_spec`."""
    _, m_tr, m_fids = marker_spec
    m_tier, m_orgs, _ = derive_marker_spec_visibility(marker_spec, all_entity_facts)
    if m_tier == VisibilityTier.PUBLIC_FULL.value:
        return True
    if m_fids is not None:
        fid_set = set(m_fids)
        m_unmasked = [
            f for f in all_entity_facts if not f.is_masked and f.fact_id in fid_set
        ]
        if m_unmasked or m_tier != VisibilityTier.STRICT_ISOLATED.value:
            return bool(eff_org) and eff_org in m_orgs
        if not eff_org:
            return False
        m_all = [f for f in all_entity_facts if f.fact_id in fid_set]
        if m_tr is not None and m_tr[1] and eff_org not in m_tr[1]:
            return False
        if m_all:
            mtr_orgs = {o for o in m_tr[1] if o} if m_tr is not None else set()
            return all(
                eff_org in (_extract_fact_fallback_orgs(f) | mtr_orgs)
                for f in m_all
            )
        return bool(m_tr is not None and eff_org in m_tr[1])
    return bool(eff_org) and eff_org in m_orgs


def expand_marker_specs_for_entity(
    marker_specs: list[
        tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None]
    ],
    related_facts: list[FactRecord],
    owner_entity_id: str | None = None,
    *,
    owner_orgs: Iterable[str] | None = None,
) -> list[tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None]]:
    """Follow canonical-ID transitions (`superseded_by`) on marker fact lists and include own post-merge facts."""
    if not marker_specs or not related_facts:
        return marker_specs
    explicit_owners = {o for o in (owner_orgs or ()) if o}
    by_fid = {f.fact_id: f for f in related_facts}
    resolved_specs: list[
        tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None]
    ] = []
    for meid, m_tr, m_fids in marker_specs:
        if m_fids is None:
            resolved_specs.append((meid, m_tr, None))
            continue
        mtr_orgs = {o for o in m_tr[1] if o} if m_tr is not None else set()
        mfid_orgs = {
            o
            for fid in m_fids
            if (f0 := by_fid.get(fid)) is not None
            for o in _extract_fact_fallback_orgs(f0)
            if o
        }
        m_lineage_orgs = mtr_orgs or mfid_orgs or explicit_owners
        exp_fids = list(m_fids)
        seen_fids = set(exp_fids)
        idx = 0
        while idx < len(exp_fids):
            cur_f = by_fid.get(exp_fids[idx])
            idx += 1
            if cur_f is None:
                continue
            ae = (cur_f.chunk_evidence_map or {}).get("__archived_evicted__")
            sup_id = ae.get("superseded_by") if isinstance(ae, dict) else None
            if isinstance(sup_id, str) and sup_id and sup_id not in seen_fids:
                sup_f = by_fid.get(sup_id)
                if sup_f is not None and (
                    not m_lineage_orgs
                    or not (sup_orgs := _extract_fact_fallback_orgs(sup_f))
                    or not sup_orgs.isdisjoint(m_lineage_orgs)
                ):
                    seen_fids.add(sup_id)
                    exp_fids.append(sup_id)
        resolved_specs.append((meid, m_tr, exp_fids))

    if not owner_entity_id or not any(
        meid == owner_entity_id for meid, _, _ in resolved_specs
    ):
        return resolved_specs
    claimed_fids = {
        fid
        for _, _, m_fids in resolved_specs
        if m_fids is not None
        for fid in m_fids
    }
    raw_post_merge = [
        f
        for f in related_facts
        if f.fact_id not in claimed_fids
        and (f.subj_entity_id == owner_entity_id or f.obj_entity_id == owner_entity_id)
    ]
    if not raw_post_merge:
        return resolved_specs
    out: list[tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None]] = []
    for meid, m_tr, m_fids in resolved_specs:
        if meid == owner_entity_id:
            mtr_orgs = {o for o in m_tr[1] if o} if m_tr is not None else set()
            mfid_set = set(m_fids or ())
            mfid_orgs = (
                {
                    o
                    for f in related_facts
                    if f.fact_id in mfid_set
                    for o in _extract_fact_fallback_orgs(f)
                    if o
                }
                if mfid_set
                else set()
            )
            lineage_orgs = explicit_owners or mtr_orgs or mfid_orgs
            own_post = [
                f
                for f in raw_post_merge
                if not lineage_orgs
                or (
                    not (f_orgs := _extract_fact_fallback_orgs(f))
                    or not f_orgs.isdisjoint(lineage_orgs)
                )
            ]
            if not own_post:
                out.append((meid, m_tr, m_fids))
                continue
            post_merge_own_fids = [f.fact_id for f in own_post]
            post_unmasked_active = [
                f for f in own_post if not f.is_masked and f.valid_to is None
            ]
            if m_fids is not None or bool(post_unmasked_active):
                merged_fids = list(dict.fromkeys([*(m_fids or []), *post_merge_own_fids]))
                if m_tr is not None and post_unmasked_active:
                    post_union = _derive_fact_pool_union_visibility(post_unmasked_active)
                    eff_tier = max(
                        (m_tr[0], post_union[0]),
                        key=lambda t: VISIBILITY_RANK.get(t, 1),
                    )
                    if eff_tier == VisibilityTier.PUBLIC_FULL.value:
                        eff_orgs: list[str] = []
                        eff_roles: list[str] = []
                    else:
                        eff_orgs = (
                            sorted(lineage_orgs)
                            if lineage_orgs
                            else sorted(set(m_tr[1]) | set(post_union[1]))
                        )
                        eff_roles = sorted(set(m_tr[2]) | set(post_union[2]))
                    out.append((meid, (eff_tier, eff_orgs, eff_roles), merged_fids))
                else:
                    out.append((meid, m_tr, merged_fids))
            else:
                out.append((meid, m_tr, m_fids))
        else:
            out.append((meid, m_tr, m_fids))
    return out


def derive_strictest_policy_fact_visibility(
    related_facts: list[FactRecord],
    marker_specs: list[
        tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None]
    ]
    | None = None,
    *,
    owner_entity_id: str | None = None,
    owner_orgs: Iterable[str] | None = None,
    fallback_roles: Iterable[str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Intersect ACL visibility across merged/mixed unindexed policy facts and lineage markers."""
    extra_roles = {r for r in (fallback_roles or ()) if r}
    claimed_fids = {
        fid
        for _, _, m_fids in (marker_specs or ())
        if m_fids is not None
        for fid in m_fids
    }
    own_facts = filter_facts_for_entity_owners(
        related_facts, owner_orgs, claimed_marker_fids=claimed_fids
    )
    triplets: list[tuple[str, list[str], list[str]]] = []
    if marker_specs:
        eff_specs = expand_marker_specs_for_entity(
            marker_specs, own_facts, owner_entity_id, owner_orgs=owner_orgs
        )
        for ms in eff_specs:
            _, m_tr, m_fids = ms
            if m_tr is None and m_fids is None:
                unmasked = [f for f in own_facts if not f.is_masked]
                pool = [f for f in unmasked if f.valid_to is None] or unmasked
                if not pool:
                    fb_orgs = sorted(
                        {o for f in own_facts for o in _extract_fact_fallback_orgs(f)}
                    ) or sorted({o for o in (owner_orgs or ()) if o})
                    fb_roles = sorted(
                        {
                            r
                            for f in own_facts
                            for r in (*f.effective_acl_roles, *f.base_acl_roles)
                            if r
                        }
                    )
                    if fb_orgs and not fb_roles:
                        fb_roles = sorted(extra_roles | set(DEFAULT_STRICT_FALLBACK_ROLES))
                    triplets.append((VisibilityTier.STRICT_ISOLATED.value, fb_orgs, fb_roles))
                else:
                    for f in pool:
                        triplets.append(
                            (
                                f.effective_visibility_tier,
                                list(f.owner_org_codes),
                                list(f.effective_acl_roles),
                            )
                        )
            else:
                triplets.append(
                    derive_marker_spec_visibility(
                        ms, own_facts, fallback_roles=extra_roles
                    )
                )
    else:
        unmasked = [f for f in own_facts if not f.is_masked]
        pool = [f for f in unmasked if f.valid_to is None] or unmasked
        if not pool and (own_facts or owner_orgs):
            fb_orgs = sorted(
                {o for f in own_facts for o in _extract_fact_fallback_orgs(f)}
            ) or sorted({o for o in (owner_orgs or ()) if o})
            fb_roles = sorted(
                {
                    r
                    for f in own_facts
                    for r in (*f.effective_acl_roles, *f.base_acl_roles)
                    if r
                }
            )
            if fb_orgs and not fb_roles:
                fb_roles = sorted(extra_roles | set(DEFAULT_STRICT_FALLBACK_ROLES))
            triplets.append((VisibilityTier.STRICT_ISOLATED.value, fb_orgs, fb_roles))
        for f in pool:
            triplets.append(
                (
                    f.effective_visibility_tier,
                    list(f.owner_org_codes),
                    list(f.effective_acl_roles),
                )
            )
    if not triplets:
        return VisibilityTier.STRICT_ISOLATED.value, [], []
    cur = triplets[0]
    for nxt in triplets[1:]:
        cur = intersect_visibility_triplets(cur, nxt)
    return cur


async def extend_entity_facts_with_marker_fids_in_tx(
    tx: RelationalTxPort,
    ent: EntityRecord,
    base_facts: list[FactRecord],
) -> list[FactRecord]:
    """Include cross-entity `UNINDEXED_POL:` `m_fids` (e.g. `SELF_MASKED` facts) by primary key in `tx`."""
    by_fid: dict[str, FactRecord] = {f.fact_id: f for f in base_facts}
    for meid in extract_unindexed_policy_markers(ent.normalized_aliases):
        if meid != ent.entity_id:
            for mf in await tx.list_facts_for_entity(meid):
                by_fid.setdefault(mf.fact_id, mf)
    for fid in extract_marker_fact_ids(ent.normalized_aliases):
        if fid not in by_fid:
            mf = await tx.get_fact(fid)
            if mf is not None:
                by_fid[fid] = mf
    pending_sup = [
        sup_id
        for f in list(by_fid.values())
        if isinstance((ae := (f.chunk_evidence_map or {}).get("__archived_evicted__")), dict)
        and isinstance((sup_id := ae.get("superseded_by")), str)
        and sup_id
        and sup_id not in by_fid
    ]
    hops = 0
    while pending_sup and hops < 8:
        hops += 1
        nxt_pending: list[str] = []
        for sfid in pending_sup:
            if sfid in by_fid:
                continue
            sf = await tx.get_fact(sfid)
            if sf is not None:
                by_fid[sfid] = sf
                ae2 = (sf.chunk_evidence_map or {}).get("__archived_evicted__")
                sup2 = ae2.get("superseded_by") if isinstance(ae2, dict) else None
                if isinstance(sup2, str) and sup2 and sup2 not in by_fid:
                    nxt_pending.append(sup2)
        pending_sup = nxt_pending
    return list(by_fid.values())


async def load_policy_entity_facts_with_markers_ro(
    relational: RelationalStorePort,
    ent: EntityRecord,
    *,
    use_primary: bool = False,
) -> list[FactRecord]:
    """Load an entity's facts plus any cross-entity `m_fids` referenced in `UNINDEXED_POL:` markers."""
    query_eids = list(
        dict.fromkeys([ent.entity_id, *extract_unindexed_policy_markers(ent.normalized_aliases)])
    )
    loaded = await relational.list_facts_for_entities_ro(query_eids, use_primary=use_primary)
    by_fid: dict[str, FactRecord] = {f.fact_id: f for f in loaded}
    missing_fids = [
        fid for fid in extract_marker_fact_ids(ent.normalized_aliases) if fid not in by_fid
    ]
    if missing_fids:
        extra = await relational.get_facts_by_ids(missing_fids, use_primary=use_primary)
        for fid in missing_fids:
            if fid in extra:
                by_fid[fid] = extra[fid]
    pending_sup = [
        sup_id
        for f in list(by_fid.values())
        if isinstance((ae := (f.chunk_evidence_map or {}).get("__archived_evicted__")), dict)
        and isinstance((sup_id := ae.get("superseded_by")), str)
        and sup_id
        and sup_id not in by_fid
    ]
    hops = 0
    while pending_sup and hops < 8:
        hops += 1
        extra_sup = await relational.get_facts_by_ids(pending_sup, use_primary=use_primary)
        nxt_pending: list[str] = []
        for sfid in pending_sup:
            sf = extra_sup.get(sfid)
            if sf is not None and sfid not in by_fid:
                by_fid[sfid] = sf
                ae2 = (sf.chunk_evidence_map or {}).get("__archived_evicted__")
                sup2 = ae2.get("superseded_by") if isinstance(ae2, dict) else None
                if isinstance(sup2, str) and sup2 and sup2 not in by_fid:
                    nxt_pending.append(sup2)
        pending_sup = nxt_pending
    return list(by_fid.values())


async def populate_missing_marker_facts_for_entities_ro(
    relational: RelationalStorePort,
    entities: Iterable[EntityRecord],
    facts_by_ent: dict[str, list[FactRecord]],
    *,
    use_primary: bool = False,
) -> None:
    """Batch-fetch any cross-entity `m_fids` missing from `facts_by_ent[e.entity_id]` via `get_facts_by_ids`."""
    missing_by_eid: dict[str, list[str]] = {}
    all_missing: list[str] = []
    seen_missing: set[str] = set()
    for ent in entities:
        if ent.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
            continue
        m_fids = extract_marker_fact_ids(ent.normalized_aliases)
        if not m_fids and ent.entity_id not in facts_by_ent:
            continue
        cur_list = facts_by_ent.setdefault(ent.entity_id, [])
        loaded_set = {f.fact_id for f in cur_list}
        ent_miss = [fid for fid in m_fids if fid not in loaded_set]
        if ent_miss:
            missing_by_eid[ent.entity_id] = ent_miss
            for fid in ent_miss:
                if fid not in seen_missing:
                    seen_missing.add(fid)
                    all_missing.append(fid)
    if all_missing:
        fetched = await relational.get_facts_by_ids(all_missing, use_primary=use_primary)
        for eid, fids in missing_by_eid.items():
            target_list = facts_by_ent.setdefault(eid, [])
            have = {f.fact_id for f in target_list}
            for fid in fids:
                if fid in fetched and fid not in have:
                    target_list.append(fetched[fid])
                    have.add(fid)
    ent_list = [
        e
        for e in entities
        if e.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
        and e.entity_id in facts_by_ent
    ]
    hops = 0
    while hops < 8:
        hops += 1
        sup_by_eid: dict[str, list[str]] = {}
        sup_all: list[str] = []
        sup_seen: set[str] = set()
        for ent in ent_list:
            cur_list = facts_by_ent.get(ent.entity_id, [])
            have = {f.fact_id for f in cur_list}
            ent_sup = [
                sup_id
                for f in cur_list
                if isinstance((ae := (f.chunk_evidence_map or {}).get("__archived_evicted__")), dict)
                and isinstance((sup_id := ae.get("superseded_by")), str)
                and sup_id
                and sup_id not in have
            ]
            if ent_sup:
                sup_by_eid[ent.entity_id] = ent_sup
                for sfid in ent_sup:
                    if sfid not in sup_seen:
                        sup_seen.add(sfid)
                        sup_all.append(sfid)
        if not sup_all:
            break
        fetched_sup = await relational.get_facts_by_ids(sup_all, use_primary=use_primary)
        added_any = False
        for eid, sfids in sup_by_eid.items():
            target_list = facts_by_ent.setdefault(eid, [])
            have = {f.fact_id for f in target_list}
            for sfid in sfids:
                if sfid in fetched_sup and sfid not in have:
                    target_list.append(fetched_sup[sfid])
                    have.add(sfid)
                    added_any = True
        if not added_any:
            break


async def collect_fact_owner_orgs_in_tx(
    tx: RelationalTxPort,
    f: FactRecord,
) -> set[str]:
    """Collect all orgs owning `f` across live/base ACLs, backing chunks/docs, evidence slots, or chunkless submitter metadata."""
    owners: set[str] = {
        o for o in (*f.owner_org_codes, *f.base_owner_org_codes) if o
    }
    get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
    if f.source_chunk_ids:
        cmap = await tx.get_chunks_by_ids(f.source_chunk_ids)
        for chk in cmap.values():
            if chk.org_code:
                owners.add(chk.org_code)
            cdoc = await get_doc_fn(chk.doc_id)
            if cdoc is not None and cdoc.org_code:
                owners.add(cdoc.org_code)
    for dk in ("subj_doc_id", "obj_doc_id"):
        dv = (f.rel_props or {}).get(dk)
        if isinstance(dv, str) and dv:
            pdoc = await get_doc_fn(dv)
            if pdoc is not None and pdoc.org_code:
                owners.add(pdoc.org_code)
    if f.chunk_evidence_map:
        for sk, sv in f.chunk_evidence_map.items():
            if (
                not sk.startswith("__") or sk.startswith("__acl__:") or sk == "__structured__"
            ) and isinstance(sv, dict):
                owners.update(
                    o for o in (sv.get("owner_org_codes") or []) if isinstance(o, str) and o
                )
    if not owners and f.chunk_evidence_map:
        sub = f.chunk_evidence_map.get("__submitter_orgs__")
        if isinstance(sub, dict):
            owners.update(
                o for o in (sub.get("orgs") or []) if isinstance(o, str) and o
            )
    return owners


def requires_cross_org_masked_ownership_guard(f: FactRecord) -> bool:
    """Return True iff `f` was explicitly governance-redacted (`__gov_masked__`) or merge-self-masked (`__merge_self_masked__`)."""
    ev = f.chunk_evidence_map or {}
    return bool(ev.get("__gov_masked__")) or bool(ev.get("__merge_self_masked__"))


async def does_org_own_fact_in_tx(
    tx: RelationalTxPort,
    f: FactRecord,
    caller_org: str | None,
) -> bool:
    """Return True if `caller_org` is an explicit owner, base owner, backing chunk/doc owner, or submitter of `f`."""
    if not caller_org:
        return False
    return caller_org in await collect_fact_owner_orgs_in_tx(tx, f)


async def does_org_solely_own_fact_in_tx(
    tx: RelationalTxPort,
    f: FactRecord,
    caller_org: str | None,
) -> bool:
    """Return True iff `f` is owned exclusively by `caller_org` (blocks multi-org co-evidenced mask DoS & cross-org unmask)."""
    if not caller_org:
        return False
    return await collect_fact_owner_orgs_in_tx(tx, f) == {caller_org}


async def does_org_own_fact_ro(
    relational: RelationalStorePort,
    f: FactRecord,
    caller_org: str | None,
    *,
    use_primary: bool = True,
) -> bool:
    """Read-only `RelationalStorePort` counterpart to `does_org_own_fact_in_tx`."""
    if not caller_org:
        return False
    owners: set[str] = {
        o for o in (*f.owner_org_codes, *f.base_owner_org_codes) if o
    }
    if caller_org in owners:
        return True
    doc_ids_to_load: list[str] = []
    if f.source_chunk_ids:
        cmap = await relational.get_chunks_map(f.source_chunk_ids)
        for chk in cmap.values():
            if chk.org_code:
                owners.add(chk.org_code)
            if chk.doc_id:
                doc_ids_to_load.append(chk.doc_id)
    for dk in ("subj_doc_id", "obj_doc_id"):
        dv = (f.rel_props or {}).get(dk)
        if isinstance(dv, str) and dv:
            doc_ids_to_load.append(dv)
    if doc_ids_to_load:
        dmap = await relational.get_documents_map(
            list(dict.fromkeys(doc_ids_to_load)), use_primary=use_primary
        )
        for d in dmap.values():
            if d.org_code:
                owners.add(d.org_code)
    if f.chunk_evidence_map:
        for sk, sv in f.chunk_evidence_map.items():
            if (
                not sk.startswith("__") or sk.startswith("__acl__:") or sk == "__structured__"
            ) and isinstance(sv, dict):
                owners.update(
                    o for o in (sv.get("owner_org_codes") or []) if isinstance(o, str) and o
                )
    if caller_org in owners:
        return True
    if owners:
        return False
    if f.chunk_evidence_map:
        sub = f.chunk_evidence_map.get("__submitter_orgs__")
        if isinstance(sub, dict):
            sub_orgs = {o for o in (sub.get("orgs") or []) if isinstance(o, str) and o}
            if caller_org in sub_orgs:
                return True
    return False


async def is_provisional_entity_allowed_for_org_in_tx(
    tx: RelationalTxPort,
    ent: EntityRecord | None,
    caller_org: str | None,
    *,
    _visited: set[str] | None = None,
) -> bool:
    """Prevent cross-org hijack/upgrade/merge/split of another org's non-public uncertified/`PROVISIONAL` `Company`/`Person`."""
    if ent is None or caller_org is None:
        return True
    if ent.entity_type not in (EntityType.COMPANY.value, EntityType.PERSON.value):
        return True
    seen = set(_visited or ())
    if ent.entity_id in seen:
        return False
    seen.add(ent.entity_id)

    is_uncert = ent.entity_status == EntityStatus.PROVISIONAL.value or not ent.cert_no_hmac
    if is_uncert:
        stub_owners = extract_entity_owner_orgs(ent.normalized_aliases)
        is_primary_owner = (
            bool(stub_owners)
            and caller_org in stub_owners
            and all(o == caller_org for o in stub_owners)
        )
        if not is_primary_owner:
            efacts = await tx.list_facts_for_entity(ent.entity_id)
            primary_owners_p, _ = resolve_primary_owner_orgs_for_entity(ent, None, efacts)
            own_efacts = filter_facts_for_entity_owners(efacts, primary_owners_p)
            if own_efacts:
                unmasked = [f for f in own_efacts if not f.is_masked]
                if not any(
                    f.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                    for f in unmasked
                ):
                    if stub_owners:
                        return False
                    owned = False
                    for f in own_efacts:
                        if await does_org_own_fact_in_tx(tx, f, caller_org):
                            owned = True
                            break
                    if not owned:
                        return False
            elif stub_owners:
                if ent.entity_status != EntityStatus.MERGED.value:
                    return False
                find_latest_mrg_fn = getattr(tx, "find_latest_merge_for_source", None)
                if not callable(find_latest_mrg_fn):
                    return False
                latest_mrg = await find_latest_mrg_fn(ent.entity_id)
                mig_fids = (
                    [
                        tok.split(":", 1)[1]
                        for tok in latest_mrg.affected_fact_ids
                        if tok.startswith(
                            (
                                "SUBJ:",
                                "OBJ:",
                                "SWAP_SUBJ:",
                                "SWAP_OBJ:",
                                "SELF_MASKED:",
                            )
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
                        and mf.effective_visibility_tier
                        == VisibilityTier.PUBLIC_FULL.value
                    ):
                        has_pub_mig = True
                        break
                if not has_pub_mig:
                    return False

    if ent.entity_status == EntityStatus.MERGED.value:
        next_eid = ent.merged_into_id
        if not next_eid or next_eid == ent.entity_id:
            return False
        next_ent = await tx.get_entity(next_eid)
        if next_ent is None:
            return False
        return await is_provisional_entity_allowed_for_org_in_tx(
            tx, next_ent, caller_org, _visited=seen
        )
    return True


async def is_provisional_entity_allowed_for_org_ro(
    relational: RelationalStorePort,
    ent: EntityRecord | None,
    caller_org: str | None,
    *,
    use_primary: bool = True,
    _visited: set[str] | None = None,
) -> bool:
    """Read-only `RelationalStorePort` counterpart to `is_provisional_entity_allowed_for_org_in_tx`."""
    if ent is None or caller_org is None:
        return True
    if ent.entity_type not in (EntityType.COMPANY.value, EntityType.PERSON.value):
        return True
    seen = set(_visited or ())
    if ent.entity_id in seen:
        return False
    seen.add(ent.entity_id)

    is_uncert = ent.entity_status == EntityStatus.PROVISIONAL.value or not ent.cert_no_hmac
    if is_uncert:
        stub_owners = extract_entity_owner_orgs(ent.normalized_aliases)
        is_primary_owner = (
            bool(stub_owners)
            and caller_org in stub_owners
            and all(o == caller_org for o in stub_owners)
        )
        if not is_primary_owner:
            efacts = await relational.list_facts_for_entities_ro(
                [ent.entity_id], use_primary=use_primary
            )
            primary_owners_ro, _ = resolve_primary_owner_orgs_for_entity(ent, None, efacts)
            own_efacts_ro = filter_facts_for_entity_owners(efacts, primary_owners_ro)
            if own_efacts_ro:
                unmasked = [f for f in own_efacts_ro if not f.is_masked]
                if not any(
                    f.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                    for f in unmasked
                ):
                    if stub_owners:
                        return False
                    owned = False
                    for f in own_efacts_ro:
                        if await does_org_own_fact_ro(
                            relational, f, caller_org, use_primary=use_primary
                        ):
                            owned = True
                            break
                    if not owned:
                        return False
            elif stub_owners:
                if ent.entity_status != EntityStatus.MERGED.value:
                    return False
                find_mrg_ro_fn = getattr(
                    relational, "find_latest_merge_for_source_ro", None
                )
                latest_mrg_ro = None
                if callable(find_mrg_ro_fn):
                    try:
                        latest_mrg_ro = await find_mrg_ro_fn(
                            ent.entity_id, use_primary=use_primary
                        )
                    except TypeError:
                        latest_mrg_ro = await find_mrg_ro_fn(ent.entity_id)
                else:
                    lineages = getattr(relational, "lineages", None) or getattr(
                        relational, "merge_lineages", None
                    )
                    if isinstance(lineages, dict):
                        split_parents = {
                            r.parent_merge_id
                            for r in lineages.values()
                            if r.action_type == "SPLIT"
                        }
                        cand_mrgs = [
                            rec
                            for rec in lineages.values()
                            if rec.action_type == "MERGE"
                            and rec.source_entity_id == ent.entity_id
                            and rec.lineage_id not in split_parents
                        ]
                        latest_mrg_ro = (
                            max(cand_mrgs, key=lambda r: r.lineage_id)
                            if cand_mrgs
                            else None
                        )
                mig_fids_ro = (
                    [
                        tok.split(":", 1)[1]
                        for tok in latest_mrg_ro.affected_fact_ids
                        if tok.startswith(
                            (
                                "SUBJ:",
                                "OBJ:",
                                "SWAP_SUBJ:",
                                "SWAP_OBJ:",
                                "SELF_MASKED:",
                            )
                        )
                    ]
                    if latest_mrg_ro is not None
                    else []
                )
                fetched_mfs = (
                    await relational.get_facts_by_ids(mig_fids_ro, use_primary=use_primary)
                    if mig_fids_ro
                    else {}
                )
                if not any(
                    (
                        not mf.is_masked
                        or (
                            bool((mf.chunk_evidence_map or {}).get("__merge_self_masked__"))
                            and not bool((mf.chunk_evidence_map or {}).get("__gov_masked__"))
                        )
                    )
                    and mf.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                    for mf in fetched_mfs.values()
                ):
                    return False

    if ent.entity_status == EntityStatus.MERGED.value:
        next_eid = ent.merged_into_id
        if not next_eid or next_eid == ent.entity_id:
            return False
        next_map = await relational.get_entities_by_ids([next_eid], use_primary=use_primary)
        next_ent = next_map.get(next_eid)
        if next_ent is None:
            return False
        return await is_provisional_entity_allowed_for_org_ro(
            relational,
            next_ent,
            caller_org,
            use_primary=use_primary,
            _visited=seen,
        )
    return True


def compute_policy_entity_visibility_and_mask(
    entity: EntityRecord,
    docs_map: dict[str, DocumentRecord],
    related_facts: list[FactRecord],
) -> tuple[tuple[str, list[str], list[str]], str | None]:
    """Unified visibility & `masked_doc_title` resolver for indexed, unindexed, and mixed `PolicyDoc`/`Clause`."""
    if entity.entity_type not in ("PolicyDoc", "Clause"):
        return derive_entity_visibility(entity, related_facts, doc_visibility=None), None

    cand_dids = extract_policy_doc_ids(entity.normalized_aliases)
    e_docs = [docs_map[did] for did in cand_dids if did in docs_map]
    marker_specs = parse_unindexed_policy_marker_specs(entity.normalized_aliases)
    has_unindexed = has_unindexed_policy_lineage(
        entity.entity_type, entity.normalized_aliases, docs_map
    )
    is_merged_or_mixed = (
        bool(marker_specs)
        or (bool(e_docs) and has_unindexed)
        or (len(cand_dids) > 1 and has_unindexed)
    )

    doc_vis: tuple[str, list[str], list[str]] | None = None
    doc_masked_title: str | None = None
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
        chosen_doc = next(
            (
                d
                for d in e_docs
                if make_entity_id("PolicyDoc", doc_id=d.doc_id) == entity.entity_id
                and d.visibility_tier == doc_vis[0]
            ),
            next((d for d in e_docs if d.visibility_tier == doc_vis[0]), e_docs[0]),
        )
        doc_masked_title = chosen_doc.masked_doc_title

    default_mask = "内部条款" if entity.entity_type == "Clause" else "内部制度"
    if not has_unindexed and doc_vis is not None:
        return doc_vis, doc_masked_title

    ent_owner_orgs, _ = resolve_primary_owner_orgs_for_entity(
        entity, docs_map, related_facts
    )
    if is_merged_or_mixed:
        doc_fb_roles = [r for d in e_docs for r in d.acl_roles if r]
        unidx_vis = derive_strictest_policy_fact_visibility(
            related_facts,
            marker_specs or None,
            owner_entity_id=entity.entity_id,
            owner_orgs=ent_owner_orgs,
            fallback_roles=doc_fb_roles,
        )
        vis = intersect_visibility_triplets(doc_vis, unidx_vis) if doc_vis is not None else unidx_vis
        if doc_vis is not None and unidx_vis[0] == VisibilityTier.PUBLIC_FULL.value:
            masked_title = doc_masked_title
        else:
            masked_title = default_mask if vis[0] == VisibilityTier.CROSS_ORG_CLUE.value else None
        return vis, masked_title

    vis = derive_entity_visibility(
        entity, related_facts, doc_visibility=None, owner_orgs=ent_owner_orgs
    )
    masked_title = default_mask if vis[0] == VisibilityTier.CROSS_ORG_CLUE.value else None
    return vis, masked_title


async def _can_infer_backing_doc_for_aliasless_entity_in_tx(
    tx: RelationalTxPort,
    ent: EntityRecord,
    doc: DocumentRecord,
    related_facts: list[FactRecord] | None = None,
    *,
    _visited: set[str] | None = None,
) -> bool:
    """Ensure heuristic doc/chunk inference never hijacks an alias-less PolicyDoc/Clause owned by another org."""
    seen = set(_visited or ())
    if ent.entity_id in seen:
        return False
    seen.add(ent.entity_id)

    doc_org = doc.org_code
    stub_owners = extract_entity_owner_orgs(ent.normalized_aliases)
    if stub_owners and (doc_org not in stub_owners or any(o != doc_org for o in stub_owners)):
        return False
    get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
    for ref_did in extract_policy_doc_ids(ent.normalized_aliases):
        if ref_did.startswith(("ext_", "prov_")):
            if stub_owners:
                if doc_org not in stub_owners:
                    return False
            elif not is_own_ext_or_prov_doc_id(ref_did, doc_org):
                return False
        ref_doc = await get_doc_fn(ref_did)
        if ref_doc is not None and ref_doc.org_code != doc_org:
            return False

    own_facts = (
        list(related_facts)
        if related_facts is not None
        else await tx.list_facts_for_entity(ent.entity_id)
    )
    marker_specs = parse_unindexed_policy_marker_specs(ent.normalized_aliases)
    if marker_specs:
        own_facts = await extend_entity_facts_with_marker_fids_in_tx(tx, ent, own_facts)
        inf_owners, _ = resolve_primary_owner_orgs_for_entity(ent, None, own_facts)
        eff_specs = expand_marker_specs_for_entity(
            marker_specs, own_facts, ent.entity_id, owner_orgs=inf_owners
        )
        if any(not is_marker_spec_allowed_for_org(ms, own_facts, doc_org) for ms in eff_specs):
            return False

    if not stub_owners:
        unmasked = [f for f in own_facts if not f.is_masked]
        pool = [f for f in unmasked if f.valid_to is None] or unmasked
        if pool:
            if any(
                f.effective_visibility_tier != VisibilityTier.PUBLIC_FULL.value
                and doc_org not in f.owner_org_codes
                for f in pool
            ):
                return False
        elif own_facts and not all(doc_org in f.owner_org_codes for f in own_facts):
            return False

    if ent.entity_status == "MERGED":
        if not ent.merged_into_id or ent.merged_into_id == ent.entity_id:
            return False
        nxt = await tx.get_entity(ent.merged_into_id)
        if nxt is None:
            return False
        return await _can_infer_backing_doc_for_aliasless_entity_in_tx(
            tx, nxt, doc, None, _visited=seen
        )
    return True


async def resolve_policy_backing_doc_in_tx(
    tx: RelationalTxPort,
    ent: EntityRecord | None,
    *,
    related_facts: list[FactRecord] | None = None,
) -> tuple[tuple[str, list[str], list[str]] | None, str | None]:
    """Resolve an entity's own backing `kb_documents` (and mixed/merged unindexed lineage) visibility triplet and `masked_doc_title`.

    Returns `(None, None)` for non-policy entities or single unmerged unindexed (`ext_...` / `prov_...`) policy entities.
    """
    if ent is None or ent.entity_type not in ("PolicyDoc", "Clause"):
        return None, None

    ent.normalized_aliases = normalize_policy_doc_id_aliases(ent.normalized_aliases)
    get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
    cand_dids: list[str] = extract_policy_doc_ids(ent.normalized_aliases)
    cand_cids: list[str] = []
    for al in ent.normalized_aliases:
        if al.startswith("CHUNK_ID:"):
            cid = al.split(":", 1)[1]
            if cid and cid not in cand_cids:
                cand_cids.append(cid)

    found_docs: list[DocumentRecord] = []
    seen_doc_ids: set[str] = set()
    for did in cand_dids:
        doc = await get_doc_fn(did)
        if doc is not None and doc.doc_id not in seen_doc_ids:
            seen_doc_ids.add(doc.doc_id)
            found_docs.append(doc)

    if not found_docs and cand_cids:
        cmap = await tx.get_chunks_by_ids(cand_cids)
        for chk in cmap.values():
            if chk.doc_id not in seen_doc_ids:
                doc = await get_doc_fn(chk.doc_id)
                if doc is not None:
                    seen_doc_ids.add(doc.doc_id)
                    found_docs.append(doc)

    if not found_docs:
        find_by_eid_fn = getattr(tx, "find_document_by_policy_entity_id", None)
        if callable(find_by_eid_fn):
            doc = await find_by_eid_fn(ent.entity_id)
            if (
                doc is not None
                and doc.doc_id not in seen_doc_ids
                and await _can_infer_backing_doc_for_aliasless_entity_in_tx(
                    tx, ent, doc, related_facts
                )
            ):
                seen_doc_ids.add(doc.doc_id)
                found_docs.append(doc)

    if not found_docs:
        find_docs_fn = getattr(tx, "find_documents_by_no_or_title", None)
        if callable(find_docs_fn):
            tokens = [
                ent.canonical_name,
                *(
                    a
                    for a in ent.normalized_aliases
                    if not a.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
                ),
            ]
            for tok in tokens:
                if not tok:
                    continue
                for doc in await find_docs_fn(tok):
                    if (
                        make_entity_id("PolicyDoc", doc_id=doc.doc_id) == ent.entity_id
                        and doc.doc_id not in seen_doc_ids
                        and await _can_infer_backing_doc_for_aliasless_entity_in_tx(
                            tx, ent, doc, related_facts
                        )
                    ):
                        seen_doc_ids.add(doc.doc_id)
                        found_docs.append(doc)

    for d in found_docs:
        doc_tag = f"DOC_ID:{d.doc_id}"
        if doc_tag not in ent.normalized_aliases:
            ent.normalized_aliases.append(doc_tag)

    docs_map = {d.doc_id: d for d in found_docs}
    has_unindexed = has_unindexed_policy_lineage(
        ent.entity_type, ent.normalized_aliases, docs_map
    )
    marker_eids = extract_unindexed_policy_markers(ent.normalized_aliases)
    eff_cand_dids = extract_policy_doc_ids(ent.normalized_aliases)
    is_merged_or_mixed = (
        bool(marker_eids)
        or (bool(found_docs) and has_unindexed)
        or (len(eff_cand_dids) > 1 and has_unindexed)
    )

    if not found_docs and not is_merged_or_mixed:
        return None, None

    efacts: list[FactRecord] = []
    if has_unindexed:
        base_facts = (
            list(related_facts)
            if related_facts is not None
            else await tx.list_facts_for_entity(ent.entity_id)
        )
        efacts = await extend_entity_facts_with_marker_fids_in_tx(tx, ent, base_facts)

    return compute_policy_entity_visibility_and_mask(ent, docs_map, efacts)


async def is_policy_entity_fact_dependent_in_tx(
    tx: RelationalTxPort, ent: EntityRecord
) -> bool:
    """Return True when a `PolicyDoc`/`Clause` derives or caps its visibility from facts (unindexed or mixed)."""
    if ent.entity_type not in ("PolicyDoc", "Clause"):
        return False
    own_v, _ = await resolve_policy_backing_doc_in_tx(tx, ent)
    if own_v is None:
        return True
    if extract_unindexed_policy_markers(ent.normalized_aliases):
        return True
    get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
    for did in extract_policy_doc_ids(ent.normalized_aliases):
        if await get_doc_fn(did) is None:
            return True
    return False


async def cap_visibility_by_policy_endpoints(
    tx: RelationalTxPort,
    subj_ent: EntityRecord | None,
    obj_ent: EntityRecord | None,
    triplet: tuple[str, list[str], list[str]],
) -> tuple[str, list[str], list[str]]:
    """Cap fact visibility so edges touching `PolicyDoc`/`Clause` endpoints never exceed endpoint policy visibility."""
    cur = triplet
    for ent in (subj_ent, obj_ent):
        if ent is None or ent.entity_type not in ("PolicyDoc", "Clause"):
            continue
        ep_vis, _ = await resolve_policy_backing_doc_in_tx(tx, ent)
        if ep_vis is not None:
            if ep_vis[0] != VisibilityTier.PUBLIC_FULL.value:
                cur = intersect_visibility_triplets(cur, ep_vis)
            continue
        # Unmerged unindexed policy defense-in-depth: a cross-org citation cannot upgrade an existing
        # STRICT_ISOLATED / CROSS_ORG_CLUE policy's visibility to PUBLIC_FULL.
        efacts = [f for f in await tx.list_facts_for_entity(ent.entity_id) if not f.is_masked]
        if efacts:
            ep_owners, _ = resolve_primary_owner_orgs_for_entity(ent, None, efacts)
            existing_vis = derive_entity_visibility(
                ent, efacts, doc_visibility=None, owner_orgs=ep_owners
            )
            if (
                existing_vis[0] != VisibilityTier.PUBLIC_FULL.value
                and existing_vis[1]
                and not (set(cur[1]) & set(existing_vis[1]))
            ):
                cur = intersect_visibility_triplets(cur, existing_vis)
    return cur


def _resolve_existing_base_triplet(fact: FactRecord) -> tuple[str, list[str], list[str]]:
    """Return existing structured or chunkless baseline triplet without falsy-empty-list fallback."""
    if fact.base_visibility_tier is not None:
        return (
            fact.base_visibility_tier,
            list(fact.base_owner_org_codes),
            list(fact.base_acl_roles),
        )
    if not fact.source_chunk_ids and fact.chunk_evidence_map:
        acl_slots = [
            v
            for k, v in fact.chunk_evidence_map.items()
            if isinstance(k, str)
            and k.startswith("__acl__:")
            and isinstance(v, dict)
            and v.get("visibility_tier")
        ]
        if acl_slots:
            best_t = max(
                (str(v["visibility_tier"]) for v in acl_slots),
                key=lambda t: VISIBILITY_RANK.get(t, 1),
            )
            orgs = sorted(
                {o for v in acl_slots for o in (v.get("owner_org_codes") or []) if o}
            )
            roles = sorted(
                {r for v in acl_slots for r in (v.get("acl_roles") or []) if r}
            )
            return best_t, orgs, roles
    return (
        fact.effective_visibility_tier,
        list(fact.owner_org_codes),
        list(fact.effective_acl_roles),
    )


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
    *,
    owner_orgs: Iterable[str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Compute entity-level vector visibility triplet per SPEC-003 §4 Step 4."""
    explicit_owners = (
        owner_orgs
        if owner_orgs is not None
        else (doc_visibility[1] if (doc_visibility is not None and doc_visibility[1]) else None)
    )
    eff_owners, _ = resolve_primary_owner_orgs_for_entity(
        entity, None, related_facts, explicit_owner_orgs=explicit_owners
    )
    if entity.entity_type in ("PolicyDoc", "Clause"):
        marker_specs = parse_unindexed_policy_marker_specs(entity.normalized_aliases)
        if marker_specs:
            unidx_vis = derive_strictest_policy_fact_visibility(
                related_facts,
                marker_specs,
                owner_entity_id=entity.entity_id,
                owner_orgs=eff_owners,
                fallback_roles=doc_visibility[2] if doc_visibility is not None else None,
            )
            return (
                intersect_visibility_triplets(doc_visibility, unidx_vis)
                if doc_visibility is not None
                else unidx_vis
            )
        if doc_visibility is not None:
            return doc_visibility
        own_facts = filter_facts_for_entity_owners(related_facts, eff_owners)
        active_facts = [
            f for f in own_facts if not f.is_masked and f.valid_to is None
        ]
        pool = active_facts or [f for f in own_facts if not f.is_masked]
        if pool:
            best_tier = max(
                (f.effective_visibility_tier for f in pool),
                key=lambda t: VISIBILITY_RANK.get(t, 1),
            )
            orgs = sorted({o for f in pool for o in f.owner_org_codes if o})
            roles = sorted({r for f in pool for r in f.effective_acl_roles if r})
            return best_tier, orgs, roles
        return VisibilityTier.STRICT_ISOLATED.value, [], []

    if entity.entity_status == "PROVISIONAL":
        own_facts = filter_facts_for_entity_owners(related_facts, eff_owners)
        active_facts = [
            f for f in own_facts if not f.is_masked and f.valid_to is None
        ]
        pool = active_facts or [f for f in own_facts if not f.is_masked]
        if pool:
            best_tier = max(
                (f.effective_visibility_tier for f in pool),
                key=lambda t: VISIBILITY_RANK.get(t, 1),
            )
            orgs = sorted({o for f in pool for o in f.owner_org_codes if o})
            roles = sorted({r for f in pool for r in f.effective_acl_roles if r})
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
    masked_doc_title: str | None = None,
) -> CdcEventEnvelope:
    seq = op_counter.next_seq()
    tli, lsn_str, _, lsn_hex = tx.allocate_lsn(seq)
    entity.ver_tli, entity.ver_lsn, entity.ver_seq = tli, lsn_str, seq
    tier, orgs, roles = vis_triplet
    payload: dict[str, Any] = {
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
        "masked_doc_title": masked_doc_title,
        "bucket_id": compute_bucket_id(entity.entity_id),
        "scalar_only_change": scalar_only_change,
    }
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
        payload=payload,
    )


async def emit_entity_cdc_with_backing_doc_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    entity: EntityRecord,
    related_facts: list[FactRecord],
    *,
    scalar_only_change: bool = False,
    fallback_non_policy_doc_vis: tuple[str, list[str], list[str]] | None = None,
) -> CdcEventEnvelope:
    """Resolve an entity's own `kb_documents` backing row (if `PolicyDoc`/`Clause`), upsert & emit `ENTITY_UPSERT`."""
    eff_facts = list(related_facts)
    if (
        not eff_facts
        and entity.entity_type in ("PolicyDoc", "Clause")
        and (
            extract_unindexed_policy_markers(entity.normalized_aliases)
            or not extract_policy_doc_ids(entity.normalized_aliases)
        )
    ):
        eff_facts = await tx.list_facts_for_entity(entity.entity_id)
    if entity.entity_type in ("PolicyDoc", "Clause") and extract_unindexed_policy_markers(
        entity.normalized_aliases
    ):
        eff_facts = await extend_entity_facts_with_marker_fids_in_tx(tx, entity, eff_facts)
    own_doc_vis, own_masked_title = await resolve_policy_backing_doc_in_tx(
        tx, entity, related_facts=eff_facts if eff_facts else None
    )
    if entity.entity_type in ("PolicyDoc", "Clause") and own_doc_vis is None and not eff_facts:
        eff_facts = await tx.list_facts_for_entity(entity.entity_id)
    eff_doc_vis = (
        own_doc_vis
        if entity.entity_type in ("PolicyDoc", "Clause")
        else fallback_non_policy_doc_vis
    )
    cdc_dmap: dict[str, DocumentRecord] = {}
    if entity.entity_type in ("PolicyDoc", "Clause"):
        get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
        for did in extract_policy_doc_ids(entity.normalized_aliases):
            d_obj = await get_doc_fn(did)
            if d_obj is not None:
                cdc_dmap[did] = d_obj
    ent_owners_cdc, _ = resolve_primary_owner_orgs_for_entity(
        entity, cdc_dmap or None, eff_facts
    )
    if entity.entity_type in ("PolicyDoc", "Clause") and own_doc_vis is not None:
        vis = own_doc_vis
    else:
        vis = derive_entity_visibility(
            entity,
            eff_facts,
            doc_visibility=eff_doc_vis,
            owner_orgs=ent_owners_cdc,
        )
    if (
        entity.entity_type in ("PolicyDoc", "Clause")
        and own_masked_title is None
        and vis[0] == VisibilityTier.CROSS_ORG_CLUE.value
    ):
        own_masked_title = "内部条款" if entity.entity_type == "Clause" else "内部制度"
    env = build_entity_cdc_envelope(
        tx,
        op_counter,
        entity,
        vis,
        scalar_only_change=scalar_only_change,
        masked_doc_title=own_masked_title,
    )
    await tx.upsert_entity(entity)
    await tx.emit_cdc_event(env)
    return env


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
    if not isinstance(entity_id, str):
        raise TypeError(f"resolve_tx_merge_chain requires str entity_id, got {type(entity_id)!r}")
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


async def _archive_evicted_fact_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    victim: FactRecord,
    locked_entities: dict[str, EntityRecord],
    tx_now: datetime,
) -> FactRecord:
    """Persist an immutable `fca_...` bi-temporal archive row with fresh LSN and `FACT_ARCHIVE` CDC."""
    arch_fid = f"fca_{uuid7_hex()}{victim.fact_id[-12:]}"
    while await tx.get_fact(arch_fid) is not None:
        arch_fid = f"fca_{uuid7_hex()}{victim.fact_id[-12:]}"
    arch_rec = copy.deepcopy(victim)
    arch_rec.fact_id = arch_fid
    arch_rec.is_masked = True
    if arch_rec.invalidated_at is None or not victim.is_masked:
        arch_rec.invalidated_at = tx_now
    arch_ev = copy.deepcopy(victim.chunk_evidence_map or {})
    arch_ev.pop("__gov_masked__", None)
    arch_ev.pop("__merge_self_masked__", None)
    arch_ev["__archived_evicted__"] = {"archived": True}
    arch_rec.chunk_evidence_map = arch_ev
    as_ent = locked_entities.get(arch_rec.subj_entity_id) or await tx.get_entity(
        arch_rec.subj_entity_id
    )
    ao_ent = locked_entities.get(arch_rec.obj_entity_id) or await tx.get_entity(
        arch_rec.obj_entity_id
    )
    as_name = as_ent.canonical_name if as_ent else arch_rec.subj_entity_id
    ao_name = ao_ent.canonical_name if ao_ent else arch_rec.obj_entity_id
    env_arch = build_fact_cdc_envelope(tx, op_counter, arch_rec, as_name, ao_name)
    await tx.upsert_fact(arch_rec)
    await tx.emit_cdc_event(env_arch)
    return arch_rec


async def _close_noncanonical_fact_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    prev: FactRecord,
    locked_entities: dict[str, EntityRecord],
    tx_now: datetime,
    *,
    superseded_by_fact_id: str | None = None,
) -> None:
    """Close a pre-merge non-canonical `fid_prov` row in place (`is_masked=True, invalidated_at=tx_now`) with `FACT_ARCHIVE` CDC."""
    prev.is_masked = True
    prev.invalidated_at = tx_now
    ev_p = copy.deepcopy(prev.chunk_evidence_map or {})
    ev_p["__archived_evicted__"] = {
        "archived": True,
        **(
            {"superseded_by": superseded_by_fact_id}
            if superseded_by_fact_id
            else {}
        ),
    }
    prev.chunk_evidence_map = ev_p
    ps_ent = locked_entities.get(prev.subj_entity_id) or await tx.get_entity(prev.subj_entity_id)
    po_ent = locked_entities.get(prev.obj_entity_id) or await tx.get_entity(prev.obj_entity_id)
    ps_name = ps_ent.canonical_name if ps_ent else prev.subj_entity_id
    po_name = po_ent.canonical_name if po_ent else prev.obj_entity_id
    env_p = build_fact_cdc_envelope(tx, op_counter, prev, ps_name, po_name)
    await tx.upsert_fact(prev)
    await tx.emit_cdc_event(env_p)


async def _emit_right_split_clone_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    victim: FactRecord,
    right_start: date,
    orig_victim_to: date | None,
    es_name: str,
    eo_name: str,
    locked_entities: dict[str, EntityRecord],
    tx_now: datetime,
) -> None:
    """Emit `[right_start, orig_victim_to)` tail for `S-4`/`S-5` without ever overwriting/unmasking a guarded row."""
    cur_start = right_start
    while orig_victim_to is None or cur_start < orig_victim_to:
        right_fid = make_fact_id(
            victim.subj_entity_id,
            victim.rel_type,
            victim.rel_sub_type,
            victim.obj_entity_id,
            victim.external_biz_key,
            cur_start,
            victim.exclusivity_mode,
        )
        existing_right = await tx.get_fact(right_fid)
        target_fid = right_fid
        if existing_right is not None:
            er_ev = existing_right.chunk_evidence_map or {}
            is_er_gov = bool(er_ev.get("__gov_masked__"))
            is_er_self = bool(er_ev.get("__merge_self_masked__"))
            if is_er_gov or is_er_self:
                if is_er_gov:
                    v_owners = await collect_fact_owner_orgs_in_tx(tx, victim)
                    er_owners = await collect_fact_owner_orgs_in_tx(tx, existing_right)
                    gov_blocks_tail = (
                        victim.authority_rank < existing_right.authority_rank
                        or (bool(er_owners) and v_owners != er_owners)
                        or (
                            existing_right.invalidated_at is not None
                            and victim.ingested_at <= existing_right.invalidated_at
                        )
                        or (
                            existing_right.subj_entity_id == victim.subj_entity_id
                            and existing_right.obj_entity_id == victim.obj_entity_id
                            and existing_right.rel_type == victim.rel_type
                            and existing_right.rel_sub_type == victim.rel_sub_type
                            and existing_right.external_biz_key == victim.external_biz_key
                        )
                    )
                    if gov_blocks_tail:
                        if existing_right.valid_to is None or (
                            orig_victim_to is not None
                            and orig_victim_to <= existing_right.valid_to
                        ):
                            return
                        cur_start = existing_right.valid_to
                        continue
                target_fid = f"fct_{uuid7_hex()}{right_fid[-8:]}"
                while await tx.get_fact(target_fid) is not None:
                    target_fid = f"fct_{uuid7_hex()}{right_fid[-8:]}"
            elif existing_right.is_masked:
                await _archive_evicted_fact_in_tx(
                    tx, op_counter, existing_right, locked_entities, tx_now
                )

        right_clone = copy.deepcopy(victim)
        right_clone.fact_id = target_fid
        right_clone.is_masked = False
        if right_clone.chunk_evidence_map:
            rc_ev = copy.deepcopy(right_clone.chunk_evidence_map)
            rc_ev.pop("__gov_masked__", None)
            rc_ev.pop("__merge_self_masked__", None)
            rc_ev.pop("__archived_evicted__", None)
            right_clone.chunk_evidence_map = rc_ev
        right_clone.valid_from = cur_start
        right_clone.valid_to = orig_victim_to
        right_clone.ingested_at = tx_now
        right_clone.invalidated_at = None if orig_victim_to is None else tx_now
        env_r = build_fact_cdc_envelope(tx, op_counter, right_clone, es_name, eo_name)
        await tx.upsert_fact(right_clone)
        await tx.emit_cdc_event(env_r)
        return


async def apply_bitemporal_facts_in_tx(
    tx: RelationalTxPort,
    op_counter: TxOpCounter,
    candidates: list[CandidateFactInput],
    locked_entities: dict[str, EntityRecord],
    ontology_rules: dict[str, OntologySchemaRule],
    tx_now: datetime,
    *,
    renamed_entity_ids: set[str] | None = None,
    impacted_entity_ids_out: set[str] | None = None,
) -> tuple[int, int, int, int]:
    """Execute SPEC-003 §4 Step 2~4 bi-temporal segmentation & authority arbitration.

    Returns: (upserted_fact_count, truncated_fact_count, suppressed_to_review_count, actual_closed_preexisting)
    """
    renamed_ids = renamed_entity_ids or set()

    def _mark_impacted(*eids: str) -> None:
        if impacted_entity_ids_out is not None:
            impacted_entity_ids_out.update(eids)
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
            pk_canon_ne = await tx.get_fact(fid)
            existing = await tx.find_non_exclusive_fact(
                fid,
                subj_id,
                obj_id,
                cand.rel_type,
                cand.rel_sub_type,
                cand.external_biz_key,
                cand.valid_from,
            )
            if (
                existing is not None
                and existing.is_masked
                and bool((existing.chunk_evidence_map or {}).get("__archived_evicted__"))
            ):
                existing = None
            if existing is None or existing.is_masked:
                all_subj_facts = await tx.list_facts_for_entity(subj_id)
                unmasked_match = next(
                    (
                        ef
                        for ef in all_subj_facts
                        if not ef.is_masked
                        and ef.subj_entity_id == subj_id
                        and ef.obj_entity_id == obj_id
                        and ef.rel_type == cand.rel_type
                        and ef.rel_sub_type == cand.rel_sub_type
                        and ef.external_biz_key == cand.external_biz_key
                        and ef.valid_from == cand.valid_from
                    ),
                    None,
                )
                if unmasked_match is not None:
                    existing = unmasked_match
                elif existing is None:
                    existing = next(
                        (
                            ef
                            for ef in all_subj_facts
                            if ef.is_masked
                            and not bool((ef.chunk_evidence_map or {}).get("__archived_evicted__"))
                            and ef.subj_entity_id == subj_id
                            and ef.obj_entity_id == obj_id
                            and ef.rel_type == cand.rel_type
                            and ef.rel_sub_type == cand.rel_sub_type
                            and ef.external_biz_key == cand.external_biz_key
                            and ef.valid_from == cand.valid_from
                        ),
                        None,
                    )
            if (
                pk_canon_ne is not None
                and pk_canon_ne.is_masked
                and requires_cross_org_masked_ownership_guard(pk_canon_ne)
                and (existing is None or existing.fact_id != fid)
            ):
                pk_c_owners = (
                    await collect_fact_owner_orgs_in_tx(tx, pk_canon_ne)
                    if cand.submitter_org_code
                    else set()
                )
                if cand.authority_rank < pk_canon_ne.authority_rank or (
                    cand.submitter_org_code and pk_c_owners and pk_c_owners != {cand.submitter_org_code}
                ):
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
                            "verbatim_quote": cand.verbatim_quote,
                            "table_cell_ref": copy.deepcopy(cand.table_cell_ref),
                            "authority_rank": cand.authority_rank,
                            "valid_from": cand.valid_from.isoformat(),
                            "valid_to": cand.valid_to.isoformat() if cand.valid_to else None,
                            "effective_visibility_tier": cand.base_visibility_tier,
                            "owner_org_codes": list(cand.base_owner_org_codes),
                            "effective_acl_roles": list(cand.base_acl_roles),
                            **(
                                {"submitter_org_code": cand.submitter_org_code}
                                if cand.submitter_org_code
                                else {}
                            ),
                        },
                        nli_score=cand.confidence,
                        trigger_reason=ReviewTriggerReason.AUTHORITY_RANK_SUPPRESSED.value,
                    )
                    suppressed_cnt += 1
                    continue

            if existing is None:
                if pk_canon_ne is not None and pk_canon_ne.is_masked:
                    await _archive_evicted_fact_in_tx(
                        tx, op_counter, pk_canon_ne, locked_entities, tx_now
                    )
                is_struct = _has_chunkless_baseline_support(cand)
                keep_base = is_struct or not cand.source_chunk_ids
                eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
                    source_channel=cand.source_channel,
                    base_tier=cand.base_visibility_tier,
                    base_orgs=cand.base_owner_org_codes,
                    base_roles=cand.base_acl_roles,
                    active_chunks=active_chunks,
                    has_structured_support=is_struct,
                )
                eff_tier, eff_orgs, eff_roles = await cap_visibility_by_policy_endpoints(
                    tx, subj_ent, obj_ent, (eff_tier, eff_orgs, eff_roles)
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
                    base_visibility_tier=cand.base_visibility_tier if keep_base else None,
                    base_owner_org_codes=list(cand.base_owner_org_codes) if keep_base else [],
                    base_acl_roles=list(cand.base_acl_roles) if keep_base else [],
                    has_structured_support=is_struct,
                    chunk_evidence_map=_merge_chunk_evidence_maps(None, cand),
                )
                env = build_fact_cdc_envelope(
                    tx, op_counter, new_fact, subj_ent.canonical_name, obj_ent.canonical_name
                )
                await tx.upsert_fact(new_fact)
                await tx.emit_cdc_event(env)
                _mark_impacted(subj_id, obj_id)
                upserted_cnt += 1
            else:
                if cand.authority_rank < existing.authority_rank:
                    # Low-rank doc extraction merely adding supporting chunks without mutating props/valid_to
                    # (forbidden on masked facts so pre-mask history & mask state can never be leaked/altered!)
                    only_chunks = (
                        not existing.is_masked
                        and cand.source_channel != "STRUCTURED_SYNC"
                        and bool(cand.source_chunk_ids)
                        and (not cand.rel_props or cand.rel_props == existing.rel_props)
                        and (cand.valid_to is None or cand.valid_to == existing.valid_to)
                    )
                    if only_chunks:
                        has_struct = (
                            existing.has_structured_support
                            or existing.source_channel == "STRUCTURED_SYNC"
                        )
                        eb_tier, eb_orgs, eb_roles = _resolve_existing_base_triplet(existing)
                        merged_cids = sorted(set(existing.source_chunk_ids) | set(cand.source_chunk_ids))
                        all_chks = await tx.get_chunks_by_ids(merged_cids)
                        eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
                            source_channel=existing.source_channel,
                            base_tier=eb_tier,
                            base_orgs=eb_orgs,
                            base_roles=eb_roles,
                            active_chunks=[c for c in all_chks.values() if c.is_active],
                            has_structured_support=has_struct,
                        )
                        eff_tier, eff_orgs, eff_roles = await cap_visibility_by_policy_endpoints(
                            tx, subj_ent, obj_ent, (eff_tier, eff_orgs, eff_roles)
                        )
                        prev_triplet_co = (
                            existing.effective_visibility_tier,
                            list(existing.owner_org_codes),
                            list(existing.effective_acl_roles),
                        )
                        prev_eff_tier_co = existing.effective_visibility_tier
                        need_split_co = existing.fact_id != fid or (
                            existing.ingested_at < tx_now
                            and (eff_tier, eff_orgs, eff_roles) != prev_triplet_co
                        )
                        if need_split_co:
                            if existing.fact_id != fid:
                                await _close_noncanonical_fact_in_tx(
                                    tx,
                                    op_counter,
                                    copy.deepcopy(existing),
                                    locked_entities,
                                    tx_now,
                                    superseded_by_fact_id=fid,
                                )
                                if pk_canon_ne is not None and pk_canon_ne.is_masked:
                                    await _archive_evicted_fact_in_tx(
                                        tx, op_counter, pk_canon_ne, locked_entities, tx_now
                                    )
                            else:
                                await _archive_evicted_fact_in_tx(
                                    tx, op_counter, existing, locked_entities, tx_now
                                )
                            existing.fact_id = fid
                            existing.ingested_at = tx_now
                            existing.invalidated_at = (
                                tx_now if existing.valid_to is not None else None
                            )
                        existing.has_structured_support = has_struct
                        if existing.source_channel == "STRUCTURED_SYNC":
                            existing.source_channel = "STRUCTURED_SYNC"
                        existing.source_chunk_ids = merged_cids
                        ev_co = _merge_chunk_evidence_maps(existing.chunk_evidence_map, cand)
                        if need_split_co:
                            ev_co.pop("__pre_merge_snapshot__", None)
                        existing.chunk_evidence_map = ev_co
                        existing.verbatim_quote = existing.verbatim_quote or cand.verbatim_quote
                        existing.table_cell_ref = existing.table_cell_ref or copy.deepcopy(
                            cand.table_cell_ref
                        )
                        existing.effective_visibility_tier = eff_tier
                        existing.owner_org_codes = eff_orgs
                        existing.effective_acl_roles = eff_roles
                        scalar_only_co = (
                            not need_split_co
                            and subj_id not in renamed_ids
                            and obj_id not in renamed_ids
                            and prev_eff_tier_co == eff_tier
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
                        _mark_impacted(subj_id, obj_id)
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
                                "verbatim_quote": cand.verbatim_quote,
                                "table_cell_ref": copy.deepcopy(cand.table_cell_ref),
                                "authority_rank": cand.authority_rank,
                                "valid_from": cand.valid_from.isoformat(),
                                "valid_to": cand.valid_to.isoformat() if cand.valid_to else None,
                                "effective_visibility_tier": cand.base_visibility_tier,
                                "owner_org_codes": list(cand.base_owner_org_codes),
                                "effective_acl_roles": list(cand.base_acl_roles),
                                **(
                                    {"submitter_org_code": cand.submitter_org_code}
                                    if cand.submitter_org_code
                                    else {}
                                ),
                            },
                            nli_score=cand.confidence,
                            trigger_reason=ReviewTriggerReason.AUTHORITY_RANK_SUPPRESSED.value,
                        )
                        suppressed_cnt += 1
                elif existing.is_masked:
                    existing_owners = (
                        await collect_fact_owner_orgs_in_tx(tx, existing)
                        if (
                            cand.submitter_org_code
                            and requires_cross_org_masked_ownership_guard(existing)
                        )
                        else set()
                    )
                    if (
                        cand.submitter_org_code
                        and existing_owners
                        and existing_owners != {cand.submitter_org_code}
                    ):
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
                                "verbatim_quote": cand.verbatim_quote,
                                "table_cell_ref": copy.deepcopy(cand.table_cell_ref),
                                "authority_rank": cand.authority_rank,
                                "valid_from": cand.valid_from.isoformat(),
                                "valid_to": cand.valid_to.isoformat() if cand.valid_to else None,
                                "effective_visibility_tier": cand.base_visibility_tier,
                                "owner_org_codes": list(cand.base_owner_org_codes),
                                "effective_acl_roles": list(cand.base_acl_roles),
                                "submitter_org_code": cand.submitter_org_code,
                            },
                            nli_score=cand.confidence,
                            trigger_reason=ReviewTriggerReason.AUTHORITY_RANK_SUPPRESSED.value,
                        )
                        suppressed_cnt += 1
                    elif cand.valid_to is not None:
                        # Closing an already-masked fact must keep `is_masked=True`, preserve original `invalidated_at`,
                        # and preserve pre-mask visibility/evidence so `[t0, t_mask)` is not retro-leaked and `[t_mask, t_close)` is not resurrected!
                        existing.is_masked = True
                        if existing.invalidated_at is None:
                            existing.invalidated_at = tx_now
                        existing.valid_to = cand.valid_to
                        existing.authority_rank = max(existing.authority_rank, cand.authority_rank)
                        env = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            existing,
                            subj_ent.canonical_name,
                            obj_ent.canonical_name,
                            scalar_only_change=False,
                        )
                        await tx.upsert_fact(existing)
                        await tx.emit_cdc_event(env)
                        _mark_impacted(subj_id, obj_id)
                        upserted_cnt += 1
                    else:
                        # Open-ended reactivation by sole owning org with `r_new >= r_masked`: start a clean lifecycle at `tx_now`
                        # without rewriting `[t0, t_mask)` history or carrying over masked pre-mask evidence!
                        react_fid_ne = existing.fact_id
                        if (
                            existing.ingested_at < tx_now
                            and existing.invalidated_at is not None
                            and existing.invalidated_at > existing.ingested_at
                        ):
                            await _archive_evicted_fact_in_tx(
                                tx, op_counter, existing, locked_entities, tx_now
                            )
                        is_struct_re = _has_chunkless_baseline_support(cand)
                        keep_base_re = is_struct_re or not cand.source_chunk_ids
                        eff_tier_re, eff_orgs_re, eff_roles_re = aggregate_fact_visibility(
                            source_channel=cand.source_channel,
                            base_tier=cand.base_visibility_tier,
                            base_orgs=cand.base_owner_org_codes,
                            base_roles=cand.base_acl_roles,
                            active_chunks=active_chunks,
                            has_structured_support=is_struct_re,
                        )
                        eff_tier_re, eff_orgs_re, eff_roles_re = await cap_visibility_by_policy_endpoints(
                            tx, subj_ent, obj_ent, (eff_tier_re, eff_orgs_re, eff_roles_re)
                        )
                        re_fact = FactRecord(
                            fact_id=react_fid_ne,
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
                            valid_to=None,
                            is_masked=False,
                            effective_visibility_tier=eff_tier_re,
                            owner_org_codes=eff_orgs_re,
                            effective_acl_roles=eff_roles_re,
                            ver_tli=1,
                            ver_lsn="0/1",
                            ver_seq=1,
                            ingested_at=tx_now,
                            invalidated_at=None,
                            base_visibility_tier=(
                                cand.base_visibility_tier if keep_base_re else None
                            ),
                            base_owner_org_codes=(
                                list(cand.base_owner_org_codes) if keep_base_re else []
                            ),
                            base_acl_roles=list(cand.base_acl_roles) if keep_base_re else [],
                            has_structured_support=is_struct_re,
                            chunk_evidence_map=_merge_chunk_evidence_maps(None, cand),
                        )
                        env = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            re_fact,
                            subj_ent.canonical_name,
                            obj_ent.canonical_name,
                            scalar_only_change=False,
                        )
                        await tx.upsert_fact(re_fact)
                        await tx.emit_cdc_event(env)
                        _mark_impacted(subj_id, obj_id)
                        upserted_cnt += 1
                elif existing.fact_id != fid:
                    was_active_preexisting = (
                        existing.ingested_at < tx_now
                        and existing.valid_to is None
                        and not existing.is_masked
                    )
                    prev_nc_owners = (
                        await collect_fact_owner_orgs_in_tx(tx, existing)
                        if cand.submitter_org_code
                        else set()
                    )
                    same_org_nc = not cand.submitter_org_code or (
                        not prev_nc_owners or prev_nc_owners <= {cand.submitter_org_code}
                    )
                    carry_prev_nc = copy.deepcopy(existing) if same_org_nc else None
                    await _close_noncanonical_fact_in_tx(
                        tx,
                        op_counter,
                        existing,
                        locked_entities,
                        tx_now,
                        superseded_by_fact_id=fid,
                    )
                    if pk_canon_ne is not None and pk_canon_ne.is_masked:
                        await _archive_evicted_fact_in_tx(
                            tx, op_counter, pk_canon_ne, locked_entities, tx_now
                        )
                    if was_active_preexisting and cand.valid_to is not None:
                        truncated_cnt += 1
                        actual_closed_preexisting += 1
                    merged_cids_nc = sorted(
                        set(cand.source_chunk_ids)
                        | (set(carry_prev_nc.source_chunk_ids) if carry_prev_nc else set())
                    )
                    all_chks_nc = await tx.get_chunks_by_ids(merged_cids_nc)
                    is_struct_nc = _has_chunkless_baseline_support(cand) or bool(
                        carry_prev_nc
                        and (
                            carry_prev_nc.has_structured_support
                            or carry_prev_nc.source_channel == "STRUCTURED_SYNC"
                        )
                    )
                    keep_base_nc = is_struct_nc or not merged_cids_nc
                    eff_chan_nc = (
                        "STRUCTURED_SYNC"
                        if (
                            cand.source_channel == "STRUCTURED_SYNC"
                            or (
                                carry_prev_nc is not None
                                and carry_prev_nc.source_channel == "STRUCTURED_SYNC"
                            )
                        )
                        else cand.source_channel
                    )
                    eff_tier_nc, eff_orgs_nc, eff_roles_nc = aggregate_fact_visibility(
                        source_channel=eff_chan_nc,
                        base_tier=cand.base_visibility_tier,
                        base_orgs=cand.base_owner_org_codes,
                        base_roles=cand.base_acl_roles,
                        active_chunks=[c for c in all_chks_nc.values() if c.is_active],
                        has_structured_support=is_struct_nc,
                    )
                    eff_tier_nc, eff_orgs_nc, eff_roles_nc = await cap_visibility_by_policy_endpoints(
                        tx, subj_ent, obj_ent, (eff_tier_nc, eff_orgs_nc, eff_roles_nc)
                    )
                    ev_nc = _merge_chunk_evidence_maps(
                        carry_prev_nc.chunk_evidence_map if carry_prev_nc else None, cand
                    )
                    ev_nc.pop("__pre_merge_snapshot__", None)
                    ev_nc.pop("__archived_evicted__", None)
                    ev_nc.pop("__gov_masked__", None)
                    ev_nc.pop("__merge_self_masked__", None)
                    nc_fact = FactRecord(
                        fact_id=fid,
                        subj_entity_id=subj_id,
                        obj_entity_id=obj_id,
                        rel_type=cand.rel_type,
                        rel_sub_type=cand.rel_sub_type,
                        external_biz_key=cand.external_biz_key,
                        exclusivity_mode=excl_mode,
                        rel_props=copy.deepcopy(cand.rel_props),
                        source_channel=eff_chan_nc,
                        authority_rank=cand.authority_rank,
                        source_chunk_ids=merged_cids_nc,
                        verbatim_quote=cand.verbatim_quote
                        or (carry_prev_nc.verbatim_quote if carry_prev_nc else None),
                        table_cell_ref=copy.deepcopy(cand.table_cell_ref)
                        or (carry_prev_nc.table_cell_ref if carry_prev_nc else None),
                        confidence=cand.confidence,
                        report_publish_date=cand.report_publish_date
                        or (carry_prev_nc.report_publish_date if carry_prev_nc else None),
                        valid_from=cand.valid_from,
                        valid_to=cand.valid_to,
                        is_masked=False,
                        effective_visibility_tier=eff_tier_nc,
                        owner_org_codes=eff_orgs_nc,
                        effective_acl_roles=eff_roles_nc,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        ingested_at=tx_now,
                        invalidated_at=tx_now if cand.valid_to is not None else None,
                        base_visibility_tier=cand.base_visibility_tier if keep_base_nc else None,
                        base_owner_org_codes=list(cand.base_owner_org_codes) if keep_base_nc else [],
                        base_acl_roles=list(cand.base_acl_roles) if keep_base_nc else [],
                        has_structured_support=is_struct_nc,
                        chunk_evidence_map=ev_nc,
                    )
                    env_nc = build_fact_cdc_envelope(
                        tx, op_counter, nc_fact, subj_ent.canonical_name, obj_ent.canonical_name
                    )
                    await tx.upsert_fact(nc_fact)
                    await tx.emit_cdc_event(env_nc)
                    _mark_impacted(subj_id, obj_id)
                    upserted_cnt += 1
                else:
                    was_active_preexisting = (
                        existing.ingested_at < tx_now
                        and existing.valid_to is None
                        and not existing.is_masked
                    )
                    prev_eff_tier_ne = existing.effective_visibility_tier
                    prev_triplet_ne = (
                        existing.effective_visibility_tier,
                        list(existing.owner_org_codes),
                        list(existing.effective_acl_roles),
                    )
                    base_scalar_only = (
                        _is_scalar_only_fact_diff(existing, cand.rel_props, cand.valid_to)
                        and not existing.is_masked
                        and subj_id not in renamed_ids
                        and obj_id not in renamed_ids
                    )
                    merged_cids = sorted(set(existing.source_chunk_ids) | set(cand.source_chunk_ids))
                    all_chks = await tx.get_chunks_by_ids(merged_cids)
                    cand_is_struct = _has_chunkless_baseline_support(cand)
                    prev_is_struct = (
                        existing.has_structured_support
                        or existing.source_channel == "STRUCTURED_SYNC"
                    )
                    has_struct = cand_is_struct or prev_is_struct
                    if cand_is_struct and prev_is_struct:
                        prev_b_tier, prev_b_orgs, prev_b_roles = _resolve_existing_base_triplet(
                            existing
                        )
                        b_tier: str | None = max(
                            (prev_b_tier, cand.base_visibility_tier),
                            key=lambda t: VISIBILITY_RANK.get(t, 1),
                        )
                        b_orgs = sorted(set(prev_b_orgs) | set(cand.base_owner_org_codes))
                        b_roles = sorted(set(prev_b_roles) | set(cand.base_acl_roles))
                    elif cand_is_struct:
                        b_tier = cand.base_visibility_tier
                        b_orgs = list(cand.base_owner_org_codes)
                        b_roles = list(cand.base_acl_roles)
                    elif prev_is_struct:
                        b_tier, b_orgs, b_roles = _resolve_existing_base_triplet(existing)
                    elif not merged_cids:
                        b_tier = cand.base_visibility_tier
                        b_orgs = list(cand.base_owner_org_codes)
                        b_roles = list(cand.base_acl_roles)
                    else:
                        b_tier = None
                        b_orgs = []
                        b_roles = []
                    eff_channel = (
                        "STRUCTURED_SYNC"
                        if (
                            cand.source_channel == "STRUCTURED_SYNC"
                            or existing.source_channel == "STRUCTURED_SYNC"
                        )
                        else (existing.source_channel if prev_is_struct and not cand_is_struct else cand.source_channel)
                    )
                    eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
                        source_channel=eff_channel,
                        base_tier=b_tier if b_tier is not None else cand.base_visibility_tier,
                        base_orgs=b_orgs if b_tier is not None else cand.base_owner_org_codes,
                        base_roles=b_roles if b_tier is not None else cand.base_acl_roles,
                        active_chunks=[c for c in all_chks.values() if c.is_active],
                        has_structured_support=has_struct,
                    )
                    eff_tier, eff_orgs, eff_roles = await cap_visibility_by_policy_endpoints(
                        tx, subj_ent, obj_ent, (eff_tier, eff_orgs, eff_roles)
                    )
                    cross_org_ne = False
                    if cand.submitter_org_code and existing.ingested_at < tx_now:
                        prev_owners_ne = await collect_fact_owner_orgs_in_tx(tx, existing)
                        if prev_owners_ne and prev_owners_ne != {cand.submitter_org_code}:
                            cross_org_ne = True
                    archive_hist_ne = existing.ingested_at < tx_now and (
                        (eff_tier, eff_orgs, eff_roles) != prev_triplet_ne or cross_org_ne
                    )
                    if archive_hist_ne:
                        await _archive_evicted_fact_in_tx(
                            tx, op_counter, existing, locked_entities, tx_now
                        )
                    if existing.valid_to is None and cand.valid_to is not None:
                        existing.invalidated_at = tx_now
                        truncated_cnt += 1
                        if was_active_preexisting:
                            actual_closed_preexisting += 1
                    elif cand.valid_to is None:
                        existing.invalidated_at = None
                    if archive_hist_ne:
                        existing.ingested_at = tx_now
                        existing.invalidated_at = (
                            tx_now if cand.valid_to is not None else None
                        )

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

                    scalar_only = (
                        not archive_hist_ne
                        and base_scalar_only
                        and (prev_eff_tier_ne == eff_tier)
                    )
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
                    _mark_impacted(subj_id, obj_id)
                    upserted_cnt += 1
            continue

        # Branch B: Exclusive relations (`TARGET_EXCLUSIVE` / `SYMMETRIC_EXCLUSIVE`)
        n_from = cand.valid_from
        n_to = cand.valid_to
        canonical_n_fid = make_fact_id(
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
        guarded_masked_same: FactRecord | None = None
        masked_same_rows: list[FactRecord] = []
        pk_same = await tx.get_fact(canonical_n_fid)
        if (
            pk_same is not None
            and pk_same.is_masked
            and not bool((pk_same.chunk_evidence_map or {}).get("__archived_evicted__"))
        ):
            masked_same_rows.append(pk_same)
        scope_all = await tx.list_facts_for_entity(obj_id)
        if excl_mode == ExclusivityMode.SYMMETRIC_EXCLUSIVE.value and subj_id != obj_id:
            seen_sf = {sf.fact_id for sf in scope_all}
            for sf in await tx.list_facts_for_entity(subj_id):
                if sf.fact_id not in seen_sf:
                    scope_all.append(sf)
        seen_mf = {mf.fact_id for mf in masked_same_rows}
        for e in scope_all:
            if (
                e.fact_id not in seen_mf
                and e.is_masked
                and not bool((e.chunk_evidence_map or {}).get("__archived_evicted__"))
                and e.subj_entity_id == subj_id
                and e.obj_entity_id == obj_id
                and e.rel_type == cand.rel_type
                and e.rel_sub_type == cand.rel_sub_type
                and e.external_biz_key == cand.external_biz_key
                and e.valid_from == n_from
            ):
                masked_same_rows.append(e)
                seen_mf.add(e.fact_id)
        guarded_masked_rows = [
            m for m in masked_same_rows if requires_cross_org_masked_ownership_guard(m)
        ]
        if guarded_masked_rows:
            guarded_masked_same = max(
                guarded_masked_rows,
                key=lambda m: (m.authority_rank, m.fact_id == canonical_n_fid, m.fact_id),
            )
        s0_match_fid = (
            merged_same.fact_id
            if merged_same is not None
            else (
                guarded_masked_same.fact_id
                if guarded_masked_same is not None
                else canonical_n_fid
            )
        )

        # Historical backfill auto-capping condition (SPEC-003 §4 Step 2.2)
        auto_capped = False
        if n_to is None:
            succ_starts = [
                e.valid_from
                for e in scope_facts
                if e.valid_from > n_from and e.fact_id not in (canonical_n_fid, s0_match_fid)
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
        # (and no explicitly masked higher-rank fact guards `n_fid`), merge chunk evidence & visibility!
        if (
            guarded_masked_same is None
            and len(overlaps) == 1
            and overlaps[0].fact_id == s0_match_fid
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
            exb_tier, exb_orgs, exb_roles = _resolve_existing_base_triplet(existing_ex)
            merged_cids_ex = sorted(
                set(existing_ex.source_chunk_ids) | set(cand.source_chunk_ids)
            )
            all_chks_ex = await tx.get_chunks_by_ids(merged_cids_ex)
            eff_tier_ex, eff_orgs_ex, eff_roles_ex = aggregate_fact_visibility(
                source_channel="STRUCTURED_SYNC" if has_struct_ex else existing_ex.source_channel,
                base_tier=exb_tier,
                base_orgs=exb_orgs,
                base_roles=exb_roles,
                active_chunks=[c for c in all_chks_ex.values() if c.is_active],
                has_structured_support=has_struct_ex,
            )
            eff_tier_ex, eff_orgs_ex, eff_roles_ex = await cap_visibility_by_policy_endpoints(
                tx, subj_ent, obj_ent, (eff_tier_ex, eff_orgs_ex, eff_roles_ex)
            )
            prev_triplet_ex = (
                existing_ex.effective_visibility_tier,
                list(existing_ex.owner_org_codes),
                list(existing_ex.effective_acl_roles),
            )
            prev_eff_tier_ex = existing_ex.effective_visibility_tier
            need_split_ex = existing_ex.fact_id != canonical_n_fid or (
                existing_ex.ingested_at < tx_now
                and (eff_tier_ex, eff_orgs_ex, eff_roles_ex) != prev_triplet_ex
            )
            if need_split_ex:
                if existing_ex.fact_id != canonical_n_fid:
                    await _close_noncanonical_fact_in_tx(
                        tx,
                        op_counter,
                        copy.deepcopy(existing_ex),
                        locked_entities,
                        tx_now,
                        superseded_by_fact_id=canonical_n_fid,
                    )
                    if pk_same is not None and pk_same.is_masked:
                        await _archive_evicted_fact_in_tx(
                            tx, op_counter, pk_same, locked_entities, tx_now
                        )
                else:
                    await _archive_evicted_fact_in_tx(
                        tx, op_counter, existing_ex, locked_entities, tx_now
                    )
                existing_ex.fact_id = canonical_n_fid
                existing_ex.ingested_at = tx_now
                existing_ex.invalidated_at = (
                    tx_now if existing_ex.valid_to is not None else None
                )
            existing_ex.has_structured_support = has_struct_ex
            if has_struct_ex:
                if existing_ex.source_channel == "STRUCTURED_SYNC":
                    existing_ex.source_channel = "STRUCTURED_SYNC"
                if not existing_ex.base_visibility_tier:
                    existing_ex.base_visibility_tier = existing_ex.effective_visibility_tier
                    existing_ex.base_owner_org_codes = list(existing_ex.owner_org_codes)
                    existing_ex.base_acl_roles = list(existing_ex.effective_acl_roles)
            existing_ex.source_chunk_ids = merged_cids_ex
            ev_ex = _merge_chunk_evidence_maps(existing_ex.chunk_evidence_map, cand)
            if need_split_ex:
                ev_ex.pop("__pre_merge_snapshot__", None)
            existing_ex.chunk_evidence_map = ev_ex
            existing_ex.verbatim_quote = existing_ex.verbatim_quote or cand.verbatim_quote
            existing_ex.table_cell_ref = existing_ex.table_cell_ref or copy.deepcopy(
                cand.table_cell_ref
            )
            existing_ex.effective_visibility_tier = eff_tier_ex
            existing_ex.owner_org_codes = eff_orgs_ex
            existing_ex.effective_acl_roles = eff_roles_ex
            scalar_only_ex = (
                not need_split_ex
                and subj_id not in renamed_ids
                and obj_id not in renamed_ids
                and prev_eff_tier_ex == eff_tier_ex
            )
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
            _mark_impacted(subj_id, obj_id)
            upserted_cnt += 1
            continue

        masked_cross_org_blocked = False
        if cand.submitter_org_code and masked_same_rows:
            for m_row in masked_same_rows:
                if requires_cross_org_masked_ownership_guard(m_row):
                    masked_owners = await collect_fact_owner_orgs_in_tx(tx, m_row)
                    if masked_owners and masked_owners != {cand.submitter_org_code}:
                        masked_cross_org_blocked = True
                        break

        # Phase 1: Cross-all-overlaps & guarded masked `S-0` authority rank / cross-org ownership check (`S-1`)
        if (
            any(cand.authority_rank < e.authority_rank for e in overlaps)
            or (
                guarded_masked_same is not None
                and cand.authority_rank < guarded_masked_same.authority_rank
            )
            or masked_cross_org_blocked
        ):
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
                    "verbatim_quote": cand.verbatim_quote,
                    "table_cell_ref": copy.deepcopy(cand.table_cell_ref),
                    "authority_rank": cand.authority_rank,
                    "valid_from": n_from.isoformat(),
                    "valid_to": n_to.isoformat() if n_to else None,
                    "effective_visibility_tier": cand.base_visibility_tier,
                    "owner_org_codes": list(cand.base_owner_org_codes),
                    "effective_acl_roles": list(cand.base_acl_roles),
                    **(
                        {"submitter_org_code": cand.submitter_org_code}
                        if cand.submitter_org_code
                        else {}
                    ),
                },
                nli_score=cand.confidence,
                trigger_reason=ReviewTriggerReason.AUTHORITY_RANK_SUPPRESSED.value,
            )
            suppressed_cnt += 1
            continue

        # Closing (`cand.valid_to is not None`) an explicitly governance-masked or merge-self-masked `S-0`
        # exclusive fact must keep `is_masked=True` and preserve original `invalidated_at` & pre-mask visibility
        # without evicting active peers; `S-3`/`S-4`-evicted facts proceed through Phase 2 segmentation!
        if merged_same is None and guarded_masked_same is not None and cand.valid_to is not None:
            guarded_masked_same.is_masked = True
            if guarded_masked_same.invalidated_at is None:
                guarded_masked_same.invalidated_at = tx_now
            guarded_masked_same.valid_to = cand.valid_to
            guarded_masked_same.authority_rank = max(
                guarded_masked_same.authority_rank, cand.authority_rank
            )
            env_mc = build_fact_cdc_envelope(
                tx,
                op_counter,
                guarded_masked_same,
                subj_ent.canonical_name,
                obj_ent.canonical_name,
                scalar_only_change=False,
            )
            await tx.upsert_fact(guarded_masked_same)
            await tx.emit_cdc_event(env_mc)
            _mark_impacted(subj_id, obj_id)
            upserted_cnt += 1
            continue

        # Phase 2: Evict/segment non-matching overlapping records (`S-2` .. `S-5`), then upsert `N` (`S-0`)
        n_end = n_to or date.max
        for e in overlaps:
            if e.fact_id in (canonical_n_fid, s0_match_fid):
                continue
            _mark_impacted(e.subj_entity_id, e.obj_entity_id)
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
                await _emit_right_split_clone_in_tx(
                    tx,
                    op_counter,
                    e,
                    n_to,
                    orig_e_to,
                    es_name,
                    eo_name,
                    locked_entities,
                    tx_now,
                )

            # S-5: Interior split (e_from < n_from < n_to < e_end)
            elif n_to is not None and e_from < n_from < n_to < e_end:
                orig_e_to = e_to
                e.valid_to = n_from
                e.invalidated_at = tx_now
                env_l = build_fact_cdc_envelope(tx, op_counter, e, es_name, eo_name)
                await tx.upsert_fact(e)
                await tx.emit_cdc_event(env_l)
                truncated_cnt += 1
                await _emit_right_split_clone_in_tx(
                    tx,
                    op_counter,
                    e,
                    n_to,
                    orig_e_to,
                    es_name,
                    eo_name,
                    locked_entities,
                    tx_now,
                )

        # Upsert `N`:
        # - Close any pre-merge non-canonical `merged_same` (`fid_prov`) in place with its `[t0, tx_now)` visibility intact;
        # - Archive any overwritten `[t0, t1)` masked or visibility/org-changed row at `target_n_fid` to `fca_...` (`FACT_ARCHIVE` CDC).
        target_n_fid = (
            guarded_masked_same.fact_id
            if (merged_same is None and guarded_masked_same is not None)
            else canonical_n_fid
        )
        switched_from_noncanonical = False
        carry_prev_s0: FactRecord | None = None
        if merged_same is not None and merged_same.fact_id != canonical_n_fid:
            prev_ms_owners = (
                await collect_fact_owner_orgs_in_tx(tx, merged_same)
                if cand.submitter_org_code
                else set()
            )
            same_org_ms = not cand.submitter_org_code or (
                not prev_ms_owners or prev_ms_owners <= {cand.submitter_org_code}
            )
            if same_org_ms:
                carry_prev_s0 = copy.deepcopy(merged_same)
            if merged_same.ingested_at < tx_now and merged_same.valid_to is None and n_to is not None:
                actual_closed_preexisting += 1
                truncated_cnt += 1
            await _close_noncanonical_fact_in_tx(
                tx,
                op_counter,
                merged_same,
                locked_entities,
                tx_now,
                superseded_by_fact_id=target_n_fid,
            )
            switched_from_noncanonical = True

        pk_at_canon = await tx.get_fact(target_n_fid)
        if pk_at_canon is not None and pk_at_canon.is_masked:
            pk_ev = pk_at_canon.chunk_evidence_map or {}
            if (
                not bool(pk_ev.get("__gov_masked__"))
                and not bool(pk_ev.get("__merge_self_masked__"))
            ):
                prev_is_non_pub = (
                    pk_at_canon.effective_visibility_tier != VisibilityTier.PUBLIC_FULL.value
                    or (
                        pk_at_canon.base_visibility_tier
                        not in (None, VisibilityTier.PUBLIC_FULL.value)
                    )
                )
                prev_is_cross_org = False
                if cand.submitter_org_code and not prev_is_non_pub:
                    prev_owners = await collect_fact_owner_orgs_in_tx(tx, pk_at_canon)
                    if prev_owners and prev_owners != {cand.submitter_org_code}:
                        prev_is_cross_org = True
                if (
                    bool(pk_ev.get("__archived_evicted__"))
                    or prev_is_non_pub
                    or prev_is_cross_org
                    or pk_at_canon.ingested_at < tx_now
                ):
                    await _archive_evicted_fact_in_tx(
                        tx, op_counter, pk_at_canon, locked_entities, tx_now
                    )
            elif (
                pk_at_canon.ingested_at < tx_now
                and pk_at_canon.invalidated_at is not None
                and pk_at_canon.invalidated_at > pk_at_canon.ingested_at
            ):
                await _archive_evicted_fact_in_tx(
                    tx, op_counter, pk_at_canon, locked_entities, tx_now
                )

        prev_same = (
            carry_prev_s0
            if switched_from_noncanonical
            else (
                None
                if (pk_at_canon is None or pk_at_canon.is_masked)
                else pk_at_canon
            )
        )
        merged_cids = sorted(
            set(cand.source_chunk_ids)
            | (set(prev_same.source_chunk_ids) if prev_same else set())
        )
        all_chks = await tx.get_chunks_by_ids(merged_cids)
        cand_is_struct = _has_chunkless_baseline_support(cand)
        prev_is_struct = bool(
            prev_same
            and (
                prev_same.has_structured_support
                or prev_same.source_channel == "STRUCTURED_SYNC"
            )
        )
        has_struct = cand_is_struct or prev_is_struct
        if cand_is_struct and prev_is_struct and prev_same is not None:
            prev_b_tier_n, prev_b_orgs_n, prev_b_roles_n = _resolve_existing_base_triplet(
                prev_same
            )
            b_tier_n: str | None = max(
                (prev_b_tier_n, cand.base_visibility_tier),
                key=lambda t: VISIBILITY_RANK.get(t, 1),
            )
            b_orgs_n = sorted(set(prev_b_orgs_n) | set(cand.base_owner_org_codes))
            b_roles_n = sorted(set(prev_b_roles_n) | set(cand.base_acl_roles))
        elif cand_is_struct:
            b_tier_n = cand.base_visibility_tier
            b_orgs_n = list(cand.base_owner_org_codes)
            b_roles_n = list(cand.base_acl_roles)
        elif prev_is_struct and prev_same is not None:
            b_tier_n, b_orgs_n, b_roles_n = _resolve_existing_base_triplet(prev_same)
        elif not merged_cids:
            b_tier_n = cand.base_visibility_tier
            b_orgs_n = list(cand.base_owner_org_codes)
            b_roles_n = list(cand.base_acl_roles)
        else:
            b_tier_n = None
            b_orgs_n = []
            b_roles_n = []
        eff_channel_n = (
            "STRUCTURED_SYNC"
            if (
                cand.source_channel == "STRUCTURED_SYNC"
                or (prev_same is not None and prev_same.source_channel == "STRUCTURED_SYNC")
            )
            else (
                prev_same.source_channel
                if (prev_is_struct and not cand_is_struct and prev_same is not None)
                else cand.source_channel
            )
        )
        eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
            source_channel=eff_channel_n,
            base_tier=b_tier_n if b_tier_n is not None else cand.base_visibility_tier,
            base_orgs=b_orgs_n if b_tier_n is not None else cand.base_owner_org_codes,
            base_roles=b_roles_n if b_tier_n is not None else cand.base_acl_roles,
            active_chunks=[c for c in all_chks.values() if c.is_active],
            has_structured_support=has_struct,
        )
        eff_tier, eff_orgs, eff_roles = await cap_visibility_by_policy_endpoints(
            tx, subj_ent, obj_ent, (eff_tier, eff_orgs, eff_roles)
        )
        archive_hist_s0 = False
        if (
            not switched_from_noncanonical
            and prev_same is not None
            and prev_same.ingested_at < tx_now
        ):
            prev_triplet_s0 = (
                prev_same.effective_visibility_tier,
                list(prev_same.owner_org_codes),
                list(prev_same.effective_acl_roles),
            )
            cross_org_s0 = False
            if cand.submitter_org_code:
                prev_owners_s0 = await collect_fact_owner_orgs_in_tx(tx, prev_same)
                if prev_owners_s0 and prev_owners_s0 != {cand.submitter_org_code}:
                    cross_org_s0 = True
            if (eff_tier, eff_orgs, eff_roles) != prev_triplet_s0 or cross_org_s0:
                await _archive_evicted_fact_in_tx(
                    tx, op_counter, prev_same, locked_entities, tx_now
                )
                archive_hist_s0 = True

        if (
            not switched_from_noncanonical
            and prev_same
            and prev_same.ingested_at < tx_now
            and prev_same.valid_to is None
            and not prev_same.is_masked
            and n_to is not None
        ):
            actual_closed_preexisting += 1
            truncated_cnt += 1

        inv_at = tx_now if (n_to is not None or auto_capped) else None
        n_ingested_at = (
            tx_now
            if (switched_from_noncanonical or prev_same is None or archive_hist_s0)
            else prev_same.ingested_at
        )
        n_ev_map = _merge_chunk_evidence_maps(
            prev_same.chunk_evidence_map if prev_same else None, cand
        )
        if switched_from_noncanonical:
            n_ev_map.pop("__pre_merge_snapshot__", None)
        n_ev_map.pop("__archived_evicted__", None)
        n_ev_map.pop("__gov_masked__", None)
        n_ev_map.pop("__merge_self_masked__", None)
        n_record = FactRecord(
            fact_id=target_n_fid,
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
            ingested_at=n_ingested_at,
            invalidated_at=inv_at,
            base_visibility_tier=b_tier_n,
            base_owner_org_codes=b_orgs_n,
            base_acl_roles=b_roles_n,
            has_structured_support=has_struct,
            chunk_evidence_map=n_ev_map,
        )
        scalar_only = (
            not switched_from_noncanonical
            and not archive_hist_s0
            and _is_scalar_only_fact_diff(prev_same, cand.rel_props, n_to)
            and prev_same.effective_visibility_tier == eff_tier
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
        _mark_impacted(subj_id, obj_id)
        upserted_cnt += 1

    return upserted_cnt, truncated_cnt, suppressed_cnt, actual_closed_preexisting
