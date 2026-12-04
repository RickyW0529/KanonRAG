"""Four online data governance transactions: supersede, mask, merge/split & review decision (SPEC-003 §5)."""

from __future__ import annotations

import copy
import re
import time
import unicodedata
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Any

from kanonrag.core.codecs.crypto import (
    compute_cert_no_hmac,
    encrypt_cert_no,
    mask_cert_no,
    normalize_cert_no,
)
from kanonrag.core.codecs.ids import (
    compute_bucket_id,
    extract_policy_doc_ids,
    has_unindexed_policy_lineage,
    jcs_canonicalize,
    make_entity_id,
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
    CandidateFactInput,
    TxOpCounter,
    _resolve_existing_base_triplet,
    aggregate_fact_visibility,
    apply_bitemporal_facts_in_tx,
    build_entity_cdc_envelope,
    build_fact_cdc_envelope,
    cap_visibility_by_policy_endpoints,
    compute_policy_entity_visibility_and_mask,
    emit_entity_cdc_with_backing_doc_in_tx,
    intervals_overlap,
    is_marker_spec_allowed_for_org,
    is_policy_entity_fact_dependent_in_tx,
    resolve_policy_backing_doc_in_tx,
    resolve_tx_merge_chain,
)
from kanonrag.storage.ports.interfaces import RelationalTxPort


async def _recompute_and_cap_fact_visibility_in_tx(
    tx: RelationalTxPort,
    f: FactRecord,
    locked: dict[str, EntityRecord],
) -> tuple[str, list[str], list[str]]:
    cmap = await tx.get_chunks_by_ids(f.source_chunk_ids) if f.source_chunk_ids else {}
    active_chks = [c for c in cmap.values() if c.is_active]
    has_st = f.has_structured_support or f.source_channel == "STRUCTURED_SYNC"
    if f.valid_to is not None and not active_chks and not has_st and cmap:
        eff_chks = [replace(c, is_active=True) for c in cmap.values()]
    else:
        eff_chks = active_chks
    eb_tier, eb_orgs, eb_roles = _resolve_existing_base_triplet(f)
    eff_t, eff_o, eff_r = aggregate_fact_visibility(
        source_channel="STRUCTURED_SYNC" if has_st else f.source_channel,
        base_tier=eb_tier if has_st else None,
        base_orgs=eb_orgs if has_st else [],
        base_roles=eb_roles if has_st else [],
        active_chunks=eff_chks,
        fallback=(
            f.effective_visibility_tier,
            list(f.owner_org_codes),
            list(f.effective_acl_roles),
        ),
        has_structured_support=has_st,
    )
    eff_t, eff_o, eff_r = await cap_visibility_by_policy_endpoints(
        tx,
        locked.get(f.subj_entity_id),
        locked.get(f.obj_entity_id),
        (eff_t, eff_o, eff_r),
    )
    f.effective_visibility_tier = eff_t
    f.owner_org_codes = eff_o
    f.effective_acl_roles = eff_r
    return eff_t, eff_o, eff_r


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

    old_ent_id: str | None = None
    new_ent_id: str | None = None
    created_doc_ents: list[tuple[str, DocumentRecord]] = []
    pending_new_ents: dict[str, EntityRecord] = {}
    if new_doc is not None:
        old_ent_id = make_entity_id(EntityType.POLICY_DOC.value, doc_id=old_doc.doc_id)
        new_ent_id = make_entity_id(EntityType.POLICY_DOC.value, doc_id=new_doc.doc_id)
        for doc_obj, eid in ((old_doc, old_ent_id), (new_doc, new_ent_id)):
            existing_ent = await tx.get_entity(eid)
            if existing_ent is None:
                aliases = [f"DOC_ID:{doc_obj.doc_id}"]
                if doc_obj.doc_no:
                    aliases.append(doc_obj.doc_no)
                ent = EntityRecord(
                    entity_id=eid,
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
                pending_new_ents[eid] = ent
                created_doc_ents.append((eid, doc_obj))

    for eid in sorted(pending_new_ents):
        await tx.insert_entity_if_absent(pending_new_ents[eid])

    lock_eids: set[str] = {
        f.subj_entity_id for f in affected_facts
    } | {f.obj_entity_id for f in affected_facts}
    if old_ent_id is not None and new_ent_id is not None:
        lock_eids.update((old_ent_id, new_ent_id))
    locked_ents = await tx.lock_entities_ascending(sorted(lock_eids))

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
    if new_doc is not None and old_ent_id is not None and new_ent_id is not None:
        for eid, _doc_obj in created_doc_ents:
            ent_locked = locked_ents[eid]
            await emit_entity_cdc_with_backing_doc_in_tx(
                tx, op_counter, ent_locked, []
            )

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
                )
            ],
            locked_ents,
            ontology_rules,
            tx_now,
        )

    # 4. Recompute or close facts referencing dead chunks
    closed_orphan_cnt = 0
    recomputed_vis_cnt = 0
    dead_set = set(dead_chunk_ids)
    if affected_facts:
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
                prev_tier = f.effective_visibility_tier
                eff_tier, eff_orgs, eff_roles = aggregate_fact_visibility(
                    source_channel="STRUCTURED_SYNC" if has_structured else f.source_channel,
                    base_tier=f.base_visibility_tier,
                    base_orgs=f.base_owner_org_codes,
                    base_roles=f.base_acl_roles,
                    active_chunks=active_surviving,
                    has_structured_support=has_structured,
                )
                eff_tier, eff_orgs, eff_roles = await cap_visibility_by_policy_endpoints(
                    tx, s_ent, o_ent, (eff_tier, eff_orgs, eff_roles)
                )
                f.effective_visibility_tier = eff_tier
                f.owner_org_codes = eff_orgs
                f.effective_acl_roles = eff_roles
                env_f = build_fact_cdc_envelope(
                    tx,
                    op_counter,
                    f,
                    sname,
                    oname,
                    scalar_only_change=(prev_tier == eff_tier),
                )
                await tx.upsert_fact(f)
                await tx.emit_cdc_event(env_f)
                recomputed_vis_cnt += 1

        impacted_ep_eids = sorted(
            {
                eid
                for f in affected_facts
                for eid in (f.subj_entity_id, f.obj_entity_id)
                if eid in locked_ents
            }
        )
        for eid in impacted_ep_eids:
            ent_locked = locked_ents[eid]
            is_unindexed_policy = await is_policy_entity_fact_dependent_in_tx(
                tx, ent_locked
            )
            if ent_locked.entity_status == EntityStatus.PROVISIONAL.value or is_unindexed_policy:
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
        facts.append(f)
        entity_ids.add(f.subj_entity_id)
        entity_ids.add(f.obj_entity_id)

    locked_ents = await tx.lock_entities_ascending(list(entity_ids))
    updated_ids: list[str] = []

    for f in facts:
        sname = locked_ents[f.subj_entity_id].canonical_name
        oname = locked_ents[f.obj_entity_id].canonical_name
        if is_masked:
            f.is_masked = True
            if f.invalidated_at is None:
                f.invalidated_at = tx_now
            env = build_fact_cdc_envelope(tx, op_counter, f, sname, oname)
            await tx.upsert_fact(f)
            await tx.emit_cdc_event(env)
            updated_ids.append(f.fact_id)
        else:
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
            await _recompute_and_cap_fact_visibility_in_tx(tx, f, locked_ents)
            env = build_fact_cdc_envelope(tx, op_counter, f, sname, oname)
            await tx.upsert_fact(f)
            await tx.emit_cdc_event(env)
            updated_ids.append(f.fact_id)

    touched_fids = set(updated_ids)
    for eid, ent in sorted(locked_ents.items()):
        is_unindexed_policy = await is_policy_entity_fact_dependent_in_tx(tx, ent)
        if ent.entity_status == EntityStatus.PROVISIONAL.value or is_unindexed_policy:
            efacts = await tx.list_facts_for_entity(eid)
            if is_unindexed_policy:
                own_v, _ = await resolve_policy_backing_doc_in_tx(
                    tx, ent, related_facts=efacts
                )
                if own_v is not None:
                    for ef in efacts:
                        if ef.is_masked or ef.fact_id in touched_fids:
                            continue
                        other_eid = (
                            ef.obj_entity_id
                            if ef.subj_entity_id == eid
                            else ef.subj_entity_id
                        )
                        other_ent = locked_ents.get(other_eid) or await tx.get_entity(
                            other_eid
                        )
                        if other_ent is None:
                            continue
                        ep_map = {**locked_ents, other_eid: other_ent}
                        prev_tr = (
                            ef.effective_visibility_tier,
                            list(ef.owner_org_codes),
                            list(ef.effective_acl_roles),
                        )
                        new_tr = await _recompute_and_cap_fact_visibility_in_tx(
                            tx, ef, ep_map
                        )
                        if new_tr != prev_tr:
                            env_ef = build_fact_cdc_envelope(
                                tx,
                                op_counter,
                                ef,
                                ep_map[ef.subj_entity_id].canonical_name,
                                ep_map[ef.obj_entity_id].canonical_name,
                                scalar_only_change=False,
                            )
                            await tx.upsert_fact(ef)
                            await tx.emit_cdc_event(env_ef)
                            touched_fids.add(ef.fact_id)
            await emit_entity_cdc_with_backing_doc_in_tx(tx, op_counter, ent, efacts)

    return updated_ids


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

        lock_set = (
            {source_entity_id, target_entity_id}
            | {d.entity_id for d in downstream}
            | {f.subj_entity_id for f in s_facts}
            | {f.obj_entity_id for f in s_facts}
            | {f.subj_entity_id for f in t_facts}
            | {f.obj_entity_id for f in t_facts}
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
        s_pre_vis: tuple[str, list[str], list[str]] | None = None
        t_own_unidx = False
        t_pre_vis: tuple[str, list[str], list[str]] | None = None
        t_pre_unmasked_fids = {tf.fact_id for tf in t_facts if not tf.is_masked}
        if tgt.entity_type in ("PolicyDoc", "Clause"):
            await resolve_policy_backing_doc_in_tx(tx, src, related_facts=s_facts)
            await resolve_policy_backing_doc_in_tx(tx, tgt, related_facts=t_facts)
            get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
            s_dids = extract_policy_doc_ids(src.normalized_aliases)
            s_dmap = {
                did: d for did in s_dids if (d := await get_doc_fn(did)) is not None
            }
            s_own_unidx = (
                not s_dids or any(did not in s_dmap for did in s_dids)
            ) and not any(
                meid == src.entity_id
                for meid, _ in parse_unindexed_policy_markers(src.normalized_aliases)
            )
            if s_own_unidx:
                s_pre_vis, _ = compute_policy_entity_visibility_and_mask(
                    src, s_dmap, s_facts
                )
            t_dids = extract_policy_doc_ids(tgt.normalized_aliases)
            t_dmap = {
                did: d for did in t_dids if (d := await get_doc_fn(did)) is not None
            }
            t_own_unidx = (
                not t_dids or any(did not in t_dmap for did in t_dids)
            ) and not any(
                meid == tgt.entity_id
                for meid, _ in parse_unindexed_policy_markers(tgt.normalized_aliases)
            )
            if t_own_unidx:
                t_pre_vis, _ = compute_policy_entity_visibility_and_mask(
                    tgt, t_dmap, t_facts
                )

        existing_tgt_names = {tgt.canonical_name} | set(tgt.normalized_aliases)
        cand_names = [src.canonical_name, *src.normalized_aliases]
        for nm in cand_names:
            if nm and nm not in existing_tgt_names:
                tgt.normalized_aliases.append(nm)
                existing_tgt_names.add(nm)
                affected_tokens.append(f"ALIAS:{nm}")
        tgt.updated_at = tx_now
        await tx.upsert_entity(tgt)

        # 4. Rewrite endpoints of facts referencing source
        rewritten_fact_cnt = 0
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

            # Normal endpoint migration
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

        # Attach surviving unindexed policy lineage markers onto target, then re-cap
        # surviving migrated + pre-existing facts against the merged policy backing docs.
        s_fact_ids = {sf.fact_id for sf in s_facts}
        if tgt.entity_type in ("PolicyDoc", "Clause"):
            extra_policy_markers: list[str] = []
            if s_own_unidx and s_pre_vis is not None:
                s_surv_fids = sorted(sf.fact_id for sf in s_facts if not sf.is_masked)
                extra_policy_markers.append(
                    make_unindexed_policy_marker(
                        src.entity_id,
                        s_pre_vis,
                        migrated_fact_ids=s_surv_fids or None,
                    )
                )
            if t_own_unidx and t_pre_vis is not None:
                t_surv_fids: list[str] = []
                for tf_id in sorted(t_pre_unmasked_fids - s_fact_ids):
                    cur_tf = await tx.get_fact(tf_id)
                    if cur_tf is not None and not cur_tf.is_masked:
                        t_surv_fids.append(tf_id)
                extra_policy_markers.append(
                    make_unindexed_policy_marker(
                        tgt.entity_id,
                        t_pre_vis,
                        migrated_fact_ids=t_surv_fids or None,
                    )
                )
            if extra_policy_markers:
                for nm in extra_policy_markers:
                    if nm and nm not in existing_tgt_names:
                        tgt.normalized_aliases.append(nm)
                        existing_tgt_names.add(nm)
                        affected_tokens.append(f"ALIAS:{nm}")
                await tx.upsert_entity(tgt)

            for sf in s_facts:
                if sf.is_masked:
                    continue
                prev_s_tr = (
                    sf.effective_visibility_tier,
                    list(sf.owner_org_codes),
                    list(sf.effective_acl_roles),
                )
                new_s_tr = await _recompute_and_cap_fact_visibility_in_tx(
                    tx, sf, locked
                )
                if new_s_tr != prev_s_tr:
                    env_sf_cap = build_fact_cdc_envelope(
                        tx,
                        op_counter,
                        sf,
                        locked[sf.subj_entity_id].canonical_name,
                        locked[sf.obj_entity_id].canonical_name,
                        scalar_only_change=False,
                    )
                    await tx.upsert_fact(sf)
                    await tx.emit_cdc_event(env_sf_cap)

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
                    rewritten_fact_cnt += 1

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

        locked = await tx.lock_entities_ascending(list(extra_eids))
        src = locked[s_ent.entity_id]
        tgt = locked[t_ent.entity_id]

        # Restore source entity & downstream redirects & target aliases (CDC emitted after fact restoration)
        src.entity_status = merge_rec.prev_entity_status
        src.merged_into_id = None
        src.updated_at = tx_now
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

        if added_aliases:
            tgt.normalized_aliases = [a for a in tgt.normalized_aliases if a not in added_aliases]
            tgt.updated_at = tx_now
            await tx.upsert_entity(tgt)

        # Phase A: Revert endpoint migrations first to free exclusive slots on T
        endpoint_tokens = [
            tok for tok in fact_tokens if tok.startswith(("SUBJ:", "OBJ:", "SWAP_SUBJ:", "SWAP_OBJ:"))
        ]
        tgt_cap_tokens = [tok for tok in fact_tokens if tok.startswith("TGT_CAP:")]
        mask_tokens = [
            tok for tok in fact_tokens if tok.startswith(("SELF_MASKED:", "TARGET_MASKED:"))
        ]
        reverted_cnt = 0

        for tok in endpoint_tokens:
            prefix, fid = tok.split(":", 1)
            f = involved_facts.get(fid)
            if f is None:
                continue
            old_ep = (f.subj_entity_id, f.obj_entity_id)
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

            await _recompute_and_cap_fact_visibility_in_tx(tx, f, locked)
            env_f = build_fact_cdc_envelope(
                tx,
                op_counter,
                f,
                locked[f.subj_entity_id].canonical_name,
                locked[f.obj_entity_id].canonical_name,
                old_endpoints=old_ep,
            )
            await tx.upsert_fact(f)
            await tx.emit_cdc_event(env_f)
            reverted_cnt += 1

        handled_split_fids: set[str] = set()
        for tok in tgt_cap_tokens:
            _, fid = tok.split(":", 1)
            f = involved_facts.get(fid)
            if f is None or f.is_masked:
                continue
            handled_split_fids.add(f.fact_id)
            await _recompute_and_cap_fact_visibility_in_tx(tx, f, locked)
            env_f = build_fact_cdc_envelope(
                tx,
                op_counter,
                f,
                locked[f.subj_entity_id].canonical_name,
                locked[f.obj_entity_id].canonical_name,
            )
            await tx.upsert_fact(f)
            await tx.emit_cdc_event(env_f)
            reverted_cnt += 1

        if tgt.entity_type in ("PolicyDoc", "Clause"):
            ep_fids = {tok.split(":", 1)[1] for tok in endpoint_tokens}
            for tf in await tx.list_facts_for_entity(tgt.entity_id):
                if tf.is_masked or tf.fact_id in handled_split_fids or tf.fact_id in ep_fids:
                    continue
                prev_tr = (
                    tf.effective_visibility_tier,
                    list(tf.owner_org_codes),
                    list(tf.effective_acl_roles),
                )
                new_tr = await _recompute_and_cap_fact_visibility_in_tx(tx, tf, locked)
                if new_tr != prev_tr:
                    env_tf = build_fact_cdc_envelope(
                        tx,
                        op_counter,
                        tf,
                        locked[tf.subj_entity_id].canonical_name,
                        locked[tf.obj_entity_id].canonical_name,
                        scalar_only_change=False,
                    )
                    await tx.upsert_fact(tf)
                    await tx.emit_cdc_event(env_tf)
                    reverted_cnt += 1

        # Phase B: Unmask SELF_MASKED and TARGET_MASKED facts if no exclusivity overlap exists
        for tok in mask_tokens:
            _, fid = tok.split(":", 1)
            f = involved_facts.get(fid)
            if f is None:
                continue
            can_unmask = True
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
                await _recompute_and_cap_fact_visibility_in_tx(tx, f, locked)
                env_f = build_fact_cdc_envelope(
                    tx,
                    op_counter,
                    f,
                    locked[f.subj_entity_id].canonical_name,
                    locked[f.obj_entity_id].canonical_name,
                )
                await tx.upsert_fact(f)
                await tx.emit_cdc_event(env_f)
                reverted_cnt += 1

        # Emit restored entity CDC events with recomputed visibility after fact restoration
        src_facts_after = await tx.list_facts_for_entity(src.entity_id)
        await emit_entity_cdc_with_backing_doc_in_tx(
            tx, op_counter, src, src_facts_after
        )

        if (
            added_aliases
            or tgt.entity_status == EntityStatus.PROVISIONAL.value
            or tgt.entity_type in ("PolicyDoc", "Clause")
        ):
            tgt_facts_after = await tx.list_facts_for_entity(tgt.entity_id)
            await emit_entity_cdc_with_backing_doc_in_tx(
                tx, op_counter, tgt, tgt_facts_after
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
) -> bool:
    if ent.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
        return True
    eff_org = src_doc.org_code if src_doc is not None else caller_org
    await resolve_policy_backing_doc_in_tx(tx, ent)
    get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
    doc_ids = extract_policy_doc_ids(ent.normalized_aliases)
    dmap: dict[str, DocumentRecord] = {}
    for ref_doc_id in doc_ids:
        ref_doc = await get_doc_fn(ref_doc_id)
        if ref_doc is not None:
            dmap[ref_doc_id] = ref_doc

    for d in dmap.values():
        if not (
            (eff_org is not None and d.org_code == eff_org)
            or d.visibility_tier == VisibilityTier.PUBLIC_FULL.value
        ):
            return False

    for ref_doc_id in doc_ids:
        if ref_doc_id.startswith(("ext_", "prov_")) and (
            not eff_org
            or not ref_doc_id.startswith((f"ext_{eff_org}_", f"prov_{eff_org}_"))
        ):
            return False

    marker_specs = parse_unindexed_policy_marker_specs(ent.normalized_aliases)
    if marker_specs:
        all_efacts = await tx.list_facts_for_entity(ent.entity_id)
        for ms in marker_specs:
            if not is_marker_spec_allowed_for_org(ms, all_efacts, eff_org):
                return False

    if not marker_specs and has_unindexed_policy_lineage(
        ent.entity_type, ent.normalized_aliases, dmap
    ):
        all_efacts = await tx.list_facts_for_entity(ent.entity_id)
        efacts = [f for f in all_efacts if not f.is_masked]
        pool = [f for f in efacts if f.valid_to is None] or efacts
        if not pool:
            if all_efacts and bool(eff_org) and all(
                eff_org in f.owner_org_codes for f in all_efacts
            ):
                return True
            return (
                bool(doc_ids)
                and all(
                    did in dmap
                    or (bool(eff_org) and did.startswith((f"ext_{eff_org}_", f"prov_{eff_org}_")))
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
) -> tuple[str, EntityRecord | None]:
    """Resolve or prepare a new endpoint entity in memory (persisted in ascending order before lock)."""
    eff_org = src_doc.org_code if src_doc is not None else caller_org
    if explicit_id is not None:
        if not isinstance(explicit_id, str) or not explicit_id.strip():
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message="Explicit endpoint entity_id must be a non-empty string",
            )
        raw_exp = await tx.get_entity(explicit_id)
        if (
            raw_exp is not None
            and raw_exp.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
            and not await _is_policy_entity_allowed_for_doc(
                tx, raw_exp, src_doc, caller_org=eff_org
            )
        ):
            raise KanonError(
                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                message="Cross-org non-public PolicyDoc/Clause reference forbidden in review",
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
            return await resolve_tx_merge_chain(tx, found.entity_id), None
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
        return eid, ent

    if etype == EntityType.PERSON.value:
        # Bare Person name without cert_no MUST NOT bind VERIFIED Person without unique 1~2 hop co-org (#7)
        if co_org_ids:
            p_cands = await tx.find_entities_by_name_or_alias(EntityType.PERSON.value, norm_name)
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
        ent = EntityRecord(
            entity_id=eid,
            entity_type=EntityType.PERSON.value,
            canonical_name=norm_name,
            normalized_aliases=[],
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
        ext_doc_key = f"ext_{eff_org}_{norm_name}" if eff_org else f"ext_{norm_name}"
        if etype == EntityType.CLAUSE.value:
            eid = make_entity_id(
                EntityType.CLAUSE.value, doc_id=ext_doc_key, section_path=norm_name
            )
            ext_etype = EntityType.CLAUSE.value
        else:
            eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=ext_doc_key)
            ext_etype = EntityType.POLICY_DOC.value
        existing_ext = await tx.get_entity(eid)
        if existing_ext is not None:
            resolved_ext = await resolve_tx_merge_chain(tx, existing_ext.entity_id)
            resolved_ext_ent = await tx.get_entity(resolved_ext)
            if resolved_ext_ent is not None and await _is_policy_entity_allowed_for_doc(
                tx, resolved_ext_ent, src_doc, caller_org=eff_org
            ):
                return resolved_ext, None
            ext_doc_key = f"{ext_doc_key}_{uuid7_hex()[:8]}"
            if etype == EntityType.CLAUSE.value:
                eid = make_entity_id(
                    EntityType.CLAUSE.value, doc_id=ext_doc_key, section_path=norm_name
                )
            else:
                eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=ext_doc_key)
        ent = EntityRecord(
            entity_id=eid,
            entity_type=ext_etype,
            canonical_name=norm_name,
            normalized_aliases=[f"DOC_ID:{ext_doc_key}"],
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
        return eid, ent

    verified = [m for m in matches if m.entity_status == EntityStatus.VERIFIED.value]
    if len(verified) == 1:
        return verified[0].entity_id, None

    eid = make_entity_id(etype)
    ent = EntityRecord(
        entity_id=eid,
        entity_type=etype,
        canonical_name=norm_name,
        normalized_aliases=[],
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
                    if (
                        chk_s is not None
                        and chk_s.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                        and not await _is_policy_entity_allowed_for_doc(
                            tx, chk_s, doc, caller_org=eff_caller_org
                        )
                    ):
                        s_allowed = False
                        break
                if not s_allowed:
                    if (
                        "subj_name" not in clean_mod
                        and "subj_cert_no" not in clean_mod
                        and not cand.get("subj_name")
                        and not cand.get("subj_cert_no")
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org non-public PolicyDoc/Clause reference forbidden in review",
                        )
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
                    if (
                        chk_o is not None
                        and chk_o.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                        and not await _is_policy_entity_allowed_for_doc(
                            tx, chk_o, doc, caller_org=eff_caller_org
                        )
                    ):
                        o_allowed = False
                        break
                if not o_allowed:
                    if (
                        "obj_name" not in clean_mod
                        and "obj_cert_no" not in clean_mod
                        and not cand.get("obj_name")
                        and not cand.get("obj_cert_no")
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org non-public PolicyDoc/Clause reference forbidden in review",
                        )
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
        )
        s_ent_chk = subj_new or await tx.get_entity(subj_id)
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
        )
        o_ent_chk = obj_new or await tx.get_entity(obj_id)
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
        )

    pending_new = {e.entity_id: e for e in (subj_new, obj_new) if e is not None}
    for new_eid in sorted(pending_new):
        await tx.insert_entity_if_absent(pending_new[new_eid])
    locked = await tx.lock_entities_ascending(sorted({subj_id, obj_id}))
    subj_created = subj_new is not None
    obj_created = obj_new is not None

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

    base_tier = (
        doc.visibility_tier
        if doc
        else str(cand.get("effective_visibility_tier") or VisibilityTier.PUBLIC_FULL.value)
    )
    base_orgs = [doc.org_code] if doc else list(cand.get("owner_org_codes") or [])
    base_roles = list(doc.acl_roles) if doc else list(cand.get("effective_acl_roles") or [])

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
            )
        ],
        locked,
        ontology_rules,
        tx_now,
    )

    emitted_ep: set[str] = set()
    for eid, created in ((subj_id, subj_created), (obj_id, obj_created)):
        if eid in emitted_ep:
            continue
        emitted_ep.add(eid)
        le = locked[eid]
        is_unindexed_policy = await is_policy_entity_fact_dependent_in_tx(tx, le)
        if created or le.entity_status == EntityStatus.PROVISIONAL.value or is_unindexed_policy:
            efacts = await tx.list_facts_for_entity(eid)
            await emit_entity_cdc_with_backing_doc_in_tx(
                tx,
                op_counter,
                le,
                efacts,
                fallback_non_policy_doc_vis=doc_vis,
            )

    await tx.update_review_status(review_id, ReviewStatus.APPROVED.value)
    return ReviewStatus.APPROVED
