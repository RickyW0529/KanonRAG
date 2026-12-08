"""MOD-1A Unified Synchronous Transaction Writer Service (SPEC-003)."""

from __future__ import annotations

import asyncio
import copy
import logging
import secrets
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from difflib import SequenceMatcher
from typing import Any

from kanonrag.adapters.doc_parser.layout_merger import parse_structured_document_bytes
from kanonrag.core.codecs.crypto import compute_cert_no_hmac, encrypt_cert_no, mask_cert_no
from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    extract_entity_owner_orgs,
    extract_marker_fact_ids,
    extract_policy_doc_ids,
    has_internal_alias_prefix,
    is_own_ext_or_prov_doc_id,
    make_entity_id,
    make_entity_owner_org_marker,
    make_fact_id,
    normalize_policy_doc_id_aliases,
    parse_unindexed_policy_marker_specs,
    uuid7_hex,
)
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import (
    CdcEventType,
    ChunkType,
    EntityStatus,
    EntityType,
    IngestStatus,
    ProvenanceType,
    VisibilityTier,
)
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import (
    CdcEventEnvelope,
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    StepJournalRecord,
    WriteRequestContext,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    CandidateFactInput,
    TxOpCounter,
    _resolve_existing_base_triplet,
    aggregate_fact_visibility,
    apply_bitemporal_facts_in_tx,
    build_fact_cdc_envelope,
    cap_visibility_by_policy_endpoints,
    collect_fact_owner_orgs_in_tx,
    compute_policy_entity_visibility_and_mask,
    emit_entity_cdc_with_backing_doc_in_tx,
    extend_entity_facts_with_marker_fids_in_tx,
    intersect_visibility_triplets,
    intervals_overlap,
    is_policy_entity_fact_dependent_in_tx,
    is_provisional_entity_allowed_for_org_in_tx,
    resolve_policy_backing_doc_in_tx,
    resolve_tx_merge_chain,
)
from kanonrag.ingestion.mod_1a_tx_writer.circuit_breaker import SlidingWindowCircuitBreaker
from kanonrag.ingestion.mod_1a_tx_writer.governance import (
    _is_policy_entity_allowed_for_doc,
    _recompute_and_cap_fact_visibility_in_tx,
    build_chunk_cdc_envelope,
    execute_entity_merge_or_split_in_tx,
    execute_mask_edges_in_tx,
    execute_review_decision_in_tx,
    execute_supersede_in_tx,
    expand_transitive_policy_lock_eids_in_tx,
    recap_dependent_policy_facts_in_tx,
)
from kanonrag.ingestion.mod_1a_tx_writer.governance import (
    extract_sensitive_stems as _extract_sensitive_stems,
)
from kanonrag.ingestion.mod_1a_tx_writer.idempotency import (
    IdempotencyGuard,
    is_retryable_active_cert_conflict,
)
from kanonrag.storage.ports.interfaces import (
    EventBusPort,
    ObjectStorePort,
    RelationalStorePort,
    StateCachePort,
)

logger = logging.getLogger("kanonrag.ingestion.mod_1a")


def _is_safe_masked_title_for_raw(
    raw_title: str, doc_no: str | None, cand_mask: str
) -> bool:
    t_clean = raw_title.strip()
    m_clean = cand_mask.strip()
    if not m_clean:
        return False
    if m_clean.lower() == t_clean.lower():
        return False
    if doc_no and doc_no.strip() and doc_no.strip() in m_clean:
        return False
    for stem in _extract_sensitive_stems(t_clean):
        if stem in m_clean:
            return False
    if _extract_sensitive_stems(m_clean):
        return False
    return not (len(t_clean) >= 6 and SequenceMatcher(None, t_clean, m_clean).ratio() >= 0.65)


async def _ensure_tx_lsn_anchor(tx: Any) -> None:
    """Ensure outbox/pg_lsn transactions allocate a monotonic sequence/WAL anchor before `tx.allocate_lsn`."""
    if not getattr(tx, "_lsn_anchored", True):
        prep = getattr(tx, "prepare_lsn_anchor", None)
        if callable(prep):
            await prep()


async def _find_policy_entities_for_doc_in_tx(
    tx: Any, doc_id: str
) -> list[EntityRecord]:
    return list(await tx.find_policy_entities_by_doc_id(doc_id))


@dataclass(slots=True)
class InternalIngestionCommitBatch:
    doc_id: str
    min_page_ocr: float | None = None
    chunks: list[ChunkRecord] = field(default_factory=list)
    entities: list[EntityRecord] = field(default_factory=list)
    facts: list[CandidateFactInput] = field(default_factory=list)
    mark_doc_indexed: bool = False
    completed_step_journal: StepJournalRecord | None = None


class Mod1ATransactionService:
    """Single authoritative synchronous transactional entry point for Tables 1~6, 10, 12, 14."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        cache: StateCachePort,
        bus: EventBusPort,
        *,
        objects: ObjectStorePort | None = None,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._cache = cache
        self._bus = bus
        self._objects = objects
        self._idem = IdempotencyGuard(settings, relational)
        self._breaker = SlidingWindowCircuitBreaker(settings, relational, cache)

    async def _peek_candidate_clause_eids(self, doc_id: str, content_uri: str) -> list[str]:
        if self._objects is None:
            return []
        try:
            raw_bytes = await self._objects.get_uri_bytes(content_uri)
            parsed = parse_structured_document_bytes(raw_bytes, ocr_threshold=0.0)
            spaths: list[str] = []
            seen_sp: set[str] = set()
            for blk in parsed.get("blocks") or []:
                sp = str(blk.get("section_path") or "").strip()
                if sp and sp not in seen_sp:
                    seen_sp.add(sp)
                    spaths.append(sp)
            return [
                make_entity_id(EntityType.CLAUSE.value, doc_id=doc_id, section_path=sp)
                for sp in spaths
            ]
        except Exception:
            return []

    async def submit_document(
        self, ctx: WriteRequestContext, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        for doc_fld in ("doc_title", "masked_doc_title", "doc_no"):
            fld_val = payload.get(doc_fld)
            if isinstance(fld_val, str) and has_internal_alias_prefix(fld_val):
                raise KanonError(
                    code=ErrorCode.INVALID_ARGUMENT,
                    message=f"{doc_fld} cannot start with a reserved internal alias prefix",
                    trace_id=ctx.trace_id,
                )
        valid_from = date.fromisoformat(payload["valid_from"])
        valid_to = date.fromisoformat(payload["valid_to"]) if payload.get("valid_to") else None
        if valid_to is not None and valid_to <= valid_from:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message="valid_to must be strictly greater than valid_from",
            )
        publish_date = date.fromisoformat(payload["publish_date"])
        prov = payload["provenance_type"]
        doc_id = payload["doc_id"]
        doc_override_src = "DOC_GOV_OVERRIDE"
        used_doc_override = False
        if payload["org_code"] != ctx.org_code:
            if await self._breaker.try_reserve_override_token(
                ctx.governance_override_token,
                batch_source=doc_override_src,
                request_sha256=ctx.request_sha256,
                idempotency_key=ctx.idempotency_key,
            ):
                used_doc_override = True
            else:
                raise KanonError(
                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                    message=f"Caller org_code {ctx.org_code!r} cannot submit document on behalf of {payload['org_code']!r}",
                    trace_id=ctx.trace_id,
                )

        enqueue_parse_task: dict[str, Any] | None = None

        async def _tx_body(idem_date: date) -> tuple[int, dict[str, Any]]:
            nonlocal enqueue_parse_task, used_doc_override
            peeked_cls_eids = await self._peek_candidate_clause_eids(
                doc_id, payload["content_uri"]
            )
            tx_now = datetime.now(UTC)
            op_counter = TxOpCounter()

            async with self._relational.transaction() as tx:
                list_chunk_facts_fn = getattr(tx, "list_facts_referencing_chunks", None)
                existing = await tx.get_document(doc_id)
                if existing is not None and existing.org_code != ctx.org_code:
                    if used_doc_override or await self._breaker.try_reserve_override_token(
                        ctx.governance_override_token,
                        batch_source=doc_override_src,
                        request_sha256=ctx.request_sha256,
                        idempotency_key=ctx.idempotency_key,
                    ):
                        used_doc_override = True
                    else:
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message=f"Caller org_code {ctx.org_code!r} cannot overwrite document {doc_id!r} owned by {existing.org_code!r}",
                            trace_id=ctx.trace_id,
                        )
                pre_doc_eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=doc_id)
                pre_alias_ents = await _find_policy_entities_for_doc_in_tx(tx, doc_id)
                pre_direct_ent = await tx.get_entity(pre_doc_eid)
                pre_doc_chunks = await tx.list_chunks_by_doc(doc_id, active_only=False)
                cand_cls_eids = list(
                    dict.fromkeys(
                        [
                            *peeked_cls_eids,
                            *(
                                make_entity_id(
                                    EntityType.CLAUSE.value,
                                    doc_id=doc_id,
                                    section_path=c.section_path,
                                )
                                for c in pre_doc_chunks
                                if c.section_path
                            ),
                        ]
                    )
                )
                raw_cand_ents: list[EntityRecord] = [
                    e
                    for e in pre_alias_ents
                    if e.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                ]
                seen_raw_peids = {e.entity_id for e in raw_cand_ents}
                pre_direct_pol_ent: EntityRecord | None = None
                if (
                    pre_direct_ent is not None
                    and pre_direct_ent.entity_type == EntityType.POLICY_DOC.value
                ):
                    res_pdir_id = await resolve_tx_merge_chain(tx, pre_direct_ent.entity_id)
                    res_pdir = (
                        pre_direct_ent
                        if res_pdir_id == pre_direct_ent.entity_id
                        else await tx.get_entity(res_pdir_id)
                    )
                    if res_pdir is None or res_pdir.entity_type == EntityType.POLICY_DOC.value:
                        pre_direct_pol_ent = pre_direct_ent
                        if pre_direct_ent.entity_id not in seen_raw_peids:
                            raw_cand_ents.append(pre_direct_ent)
                            seen_raw_peids.add(pre_direct_ent.entity_id)
                for ceid in cand_cls_eids:
                    if ceid not in seen_raw_peids:
                        cent = await tx.get_entity(ceid)
                        if cent is not None and cent.entity_type == EntityType.CLAUSE.value:
                            res_c_id = await resolve_tx_merge_chain(tx, ceid)
                            res_cent = (
                                cent if res_c_id == ceid else await tx.get_entity(res_c_id)
                            )
                            if res_cent is None or res_cent.entity_type == EntityType.CLAUSE.value:
                                raw_cand_ents.append(cent)
                                seen_raw_peids.add(ceid)

                pre_owned_map: dict[str, EntityRecord] = {}
                pre_check_pairs: list[tuple[EntityRecord, EntityRecord | None]] = []
                for cand_pe in raw_cand_ents:
                    res_pe_eid = await resolve_tx_merge_chain(tx, cand_pe.entity_id)
                    res_pe = (
                        cand_pe
                        if res_pe_eid == cand_pe.entity_id
                        else await tx.get_entity(res_pe_eid)
                    )
                    if res_pe is not None and res_pe.entity_type != cand_pe.entity_type:
                        continue
                    pre_check_pairs.append((cand_pe, res_pe))

                pre_direct_allowed = False
                eff_doc_org = payload["org_code"]
                for raw_pe, res_pe in pre_check_pairs:
                    disallowed_pe = not await _is_policy_entity_allowed_for_doc(
                        tx,
                        raw_pe,
                        None,
                        caller_org=eff_doc_org,
                        for_doc_ownership=True,
                    ) or (
                        res_pe is not None
                        and not await _is_policy_entity_allowed_for_doc(
                            tx,
                            res_pe,
                            None,
                            caller_org=eff_doc_org,
                            for_doc_ownership=True,
                        )
                    )
                    if disallowed_pe and not used_doc_override:
                        if existing is None:
                            if await self._breaker.try_reserve_override_token(
                                ctx.governance_override_token,
                                batch_source=doc_override_src,
                                request_sha256=ctx.request_sha256,
                                idempotency_key=ctx.idempotency_key,
                            ):
                                used_doc_override = True
                            else:
                                raise KanonError(
                                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                    message=f"Caller org_code {ctx.org_code!r} cannot bind document {doc_id!r} owned by another org's non-public PolicyDoc/Clause",
                                    trace_id=ctx.trace_id,
                                )
                        else:
                            continue
                    if raw_pe.entity_id == pre_doc_eid and pre_direct_pol_ent is not None:
                        pre_direct_allowed = True
                    if (
                        res_pe is not None
                        and res_pe.entity_type
                        in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                        and res_pe.entity_status != EntityStatus.MERGED.value
                    ):
                        pre_owned_map[res_pe.entity_id] = res_pe

                if used_doc_override:
                    pre_direct_allowed = pre_direct_pol_ent is not None
                    for _, res_pe in pre_check_pairs:
                        if (
                            res_pe is not None
                            and res_pe.entity_type
                            in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                            and res_pe.entity_status != EntityStatus.MERGED.value
                        ):
                            pre_owned_map[res_pe.entity_id] = res_pe

                if prov == ProvenanceType.AI_DERIVED_SUMMARY.value:
                    b_tier = payload["visibility_tier"]
                    b_org = payload["org_code"]
                    b_roles = list(payload.get("acl_roles") or [])
                    b_title = payload["doc_title"]
                    b_masked_title = payload["masked_doc_title"]
                    b_doc_no = payload.get("doc_no")
                    if existing is not None:
                        eff_bt, eff_borgs, eff_broles = intersect_visibility_triplets(
                            (b_tier, [b_org], b_roles),
                            (
                                existing.visibility_tier,
                                [existing.org_code],
                                list(existing.acl_roles),
                            ),
                        )
                        b_tier = eff_bt
                        b_org = eff_borgs[0] if eff_borgs else existing.org_code
                        b_roles = eff_broles
                        b_title = existing.doc_title
                        b_doc_no = (
                            existing.doc_no
                            if existing.doc_no is not None
                            else payload.get("doc_no")
                        )
                        if existing.visibility_tier == VisibilityTier.CROSS_ORG_CLUE.value:
                            b_masked_title = existing.masked_doc_title
                        elif (
                            payload["visibility_tier"] == VisibilityTier.CROSS_ORG_CLUE.value
                            and _is_safe_masked_title_for_raw(
                                existing.doc_title, existing.doc_no, b_masked_title
                            )
                        ):
                            b_masked_title = payload["masked_doc_title"]
                        elif existing.masked_doc_title and _is_safe_masked_title_for_raw(
                            existing.doc_title, existing.doc_no, existing.masked_doc_title
                        ):
                            b_masked_title = existing.masked_doc_title
                        else:
                            b_masked_title = f"内部制度-{b_org}"
                    elif pre_owned_map:
                        for pre_ent in pre_owned_map.values():
                            pe_all_facts = await extend_entity_facts_with_marker_fids_in_tx(
                                tx,
                                pre_ent,
                                await tx.list_facts_for_entity(pre_ent.entity_id),
                            )
                            if pe_all_facts or extract_marker_fact_ids(pre_ent.normalized_aliases):
                                pe_vis, _ = compute_policy_entity_visibility_and_mask(
                                    pre_ent, {}, pe_all_facts
                                )
                                eff_bt, eff_borgs, eff_broles = intersect_visibility_triplets(
                                    (b_tier, [b_org], b_roles), pe_vis
                                )
                                b_tier = eff_bt
                                b_org = eff_borgs[0] if eff_borgs else b_org
                                b_roles = eff_broles
                        if pre_direct_pol_ent is not None and pre_direct_allowed:
                            if pre_direct_pol_ent.entity_status != EntityStatus.MERGED.value:
                                b_title = pre_direct_pol_ent.canonical_name
                            if not _is_safe_masked_title_for_raw(
                                pre_direct_pol_ent.canonical_name, b_doc_no, b_masked_title
                            ) or not _is_safe_masked_title_for_raw(
                                b_title, b_doc_no, b_masked_title
                            ):
                                b_masked_title = f"内部制度-{b_org}"

                    blocked_doc = DocumentRecord(
                        doc_id=doc_id,
                        doc_title=b_title,
                        masked_doc_title=b_masked_title,
                        doc_no=b_doc_no,
                        doc_category=payload["doc_category"],
                        provenance_type=prov,
                        visibility_tier=b_tier,
                        org_code=b_org,
                        acl_roles=b_roles,
                        ocr_confidence=0.00,
                        ingest_status=IngestStatus.BLOCKED.value,
                        publish_date=publish_date,
                        valid_from=valid_from,
                        valid_to=valid_to,
                        content_uri=payload["content_uri"],
                        content_sha256=payload["content_sha256"],
                        ingested_at=tx_now,
                        invalidated_at=tx_now,
                    )
                    b_chunks = await tx.list_chunks_by_doc(doc_id, active_only=False)
                    b_all_cids = [c.chunk_id for c in b_chunks]
                    if b_all_cids:
                        b_chunk_facts = (
                            await list_chunk_facts_fn(b_all_cids, active_only=False)
                            if callable(list_chunk_facts_fn)
                            else await tx.list_active_facts_referencing_chunks(b_all_cids)
                        )
                    else:
                        b_chunk_facts = []
                    b_owned_eids: set[str] = set(pre_owned_map.keys())
                    bf_map = {f.fact_id: f for f in b_chunk_facts}
                    for peid in sorted(b_owned_eids):
                        for ef in await tx.list_facts_for_entity(peid):
                            if not ef.is_masked:
                                bf_map.setdefault(ef.fact_id, ef)
                    b_facts = list(bf_map.values())
                    b_lock_set = await expand_transitive_policy_lock_eids_in_tx(
                        tx,
                        {f.subj_entity_id for f in b_facts}
                        | {f.obj_entity_id for f in b_facts}
                        | b_owned_eids,
                    )
                    await tx.upsert_document(blocked_doc)
                    b_locked = await tx.lock_entities_ascending(sorted(b_lock_set))

                    for peid in sorted(b_owned_eids):
                        if (
                            peid in b_locked
                            and b_locked[peid].entity_type
                            in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                            and b_locked[peid].entity_status != EntityStatus.MERGED.value
                        ):
                            b_pent = b_locked[peid]
                            if f"DOC_ID:{doc_id}" not in b_pent.normalized_aliases:
                                b_pent.normalized_aliases.insert(0, f"DOC_ID:{doc_id}")
                            b_pent.updated_at = tx_now
                            await tx.upsert_entity(b_pent)

                    b_dead_cids: set[str] = set()
                    for chk in b_chunks:
                        was_active = chk.is_active
                        chk.is_active = False
                        chk.doc_category = blocked_doc.doc_category
                        chk.org_code = blocked_doc.org_code
                        chk.visibility_tier = blocked_doc.visibility_tier
                        chk.acl_roles = list(blocked_doc.acl_roles)
                        chk.valid_from = blocked_doc.valid_from
                        chk.valid_to = blocked_doc.valid_to
                        if was_active:
                            b_dead_cids.add(chk.chunk_id)
                            env_bc = build_chunk_cdc_envelope(
                                tx, op_counter, chk, deactivate=True
                            )
                            await tx.upsert_chunk(chk)
                            await tx.emit_cdc_event(env_bc)
                        else:
                            await tx.upsert_chunk(chk)

                    for bf in b_facts:
                        if bf.valid_to is None and bf.source_chunk_ids and (
                            set(bf.source_chunk_ids) & b_dead_cids
                        ):
                            surv = [cid for cid in bf.source_chunk_ids if cid not in b_dead_cids]
                            smap = await tx.get_chunks_by_ids(surv) if surv else {}
                            act_s = [c for c in smap.values() if c.is_active]
                            has_st = (
                                bf.has_structured_support or bf.source_channel == "STRUCTURED_SYNC"
                            )
                            if not act_s and not has_st:
                                bf.valid_to = max(bf.valid_from + timedelta(days=1), tx_now.date())
                                bf.invalidated_at = tx_now
                                await tx.upsert_fact(bf)

                    for bf in b_facts:
                        await _recompute_and_cap_fact_visibility_in_tx(tx, bf, b_locked)
                        env_bf = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            bf,
                            b_locked[bf.subj_entity_id].canonical_name,
                            b_locked[bf.obj_entity_id].canonical_name,
                            scalar_only_change=False,
                        )
                        await tx.upsert_fact(bf)
                        await tx.emit_cdc_event(env_bf)

                    _, b_impacted_pols = await recap_dependent_policy_facts_in_tx(
                        tx,
                        op_counter,
                        b_locked,
                        set(b_locked.keys()),
                        force_policy_eids={peid for peid in b_owned_eids if peid in b_locked},
                    )

                    for eid in sorted(set(b_locked.keys()) | b_impacted_pols):
                        ent_l = b_locked.get(eid) or await tx.get_entity(eid)
                        if ent_l is None or ent_l.entity_status == EntityStatus.MERGED.value:
                            continue
                        if eid in b_owned_eids:
                            efacts = await tx.list_facts_for_entity(eid)
                            await emit_entity_cdc_with_backing_doc_in_tx(
                                tx, op_counter, ent_l, efacts, scalar_only_change=False
                            )
                        else:
                            is_unindexed_policy = (
                                eid in b_impacted_pols
                                or await is_policy_entity_fact_dependent_in_tx(tx, ent_l)
                            )
                            if (
                                ent_l.entity_status == EntityStatus.PROVISIONAL.value
                                or is_unindexed_policy
                            ):
                                efacts = await tx.list_facts_for_entity(eid)
                                await emit_entity_cdc_with_backing_doc_in_tx(
                                    tx, op_counter, ent_l, efacts, scalar_only_change=False
                                )

                    await _ensure_tx_lsn_anchor(tx)
                    _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
                    resp = {
                        "trace_id": ctx.trace_id,
                        "doc_id": doc_id,
                        "ingest_status": IngestStatus.BLOCKED.value,
                        "commit_lsn": commit_lsn,
                    }
                    await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 200, resp)
                    return 200, resp

                # Metadata-only update on already INDEXED document with identical SHA-256 (SPEC-003 §2.2)
                if (
                    existing is not None
                    and existing.content_sha256 == payload["content_sha256"]
                    and existing.ingest_status == IngestStatus.INDEXED.value
                ):
                    old_doc_title = existing.doc_title
                    old_doc_no = existing.doc_no
                    title_or_no_changed = (
                        existing.doc_title != payload["doc_title"]
                        or (existing.doc_no or None) != (payload.get("doc_no") or None)
                    )
                    masked_title_changed = existing.masked_doc_title != payload["masked_doc_title"]
                    vis_tier_changed = existing.visibility_tier != payload["visibility_tier"]
                    existing.doc_title = payload["doc_title"]
                    existing.masked_doc_title = payload["masked_doc_title"]
                    existing.doc_no = payload.get("doc_no")
                    existing.doc_category = payload["doc_category"]
                    existing.visibility_tier = payload["visibility_tier"]
                    existing.org_code = payload["org_code"]
                    existing.acl_roles = list(payload.get("acl_roles") or [])
                    existing.publish_date = publish_date
                    existing.valid_from = valid_from
                    existing.valid_to = valid_to
                    await tx.upsert_document(existing)

                    chunks = await tx.list_chunks_by_doc(doc_id, active_only=False)
                    all_doc_cids = [chk.chunk_id for chk in chunks]
                    active_cids = [chk.chunk_id for chk in chunks if chk.is_active]
                    chunk_facts = (
                        await list_chunk_facts_fn(all_doc_cids, active_only=False)
                        if callable(list_chunk_facts_fn)
                        else await tx.list_active_facts_referencing_chunks(active_cids)
                    )
                    doc_ent_id = make_entity_id(EntityType.POLICY_DOC.value, doc_id=doc_id)
                    clause_spath_by_eid: dict[str, str] = {}
                    for chk in chunks:
                        if chk.is_active and chk.chunk_type == ChunkType.CLAUSE_BODY.value:
                            cls_eid = make_entity_id(
                                EntityType.CLAUSE.value,
                                doc_id=doc_id,
                                section_path=chk.section_path,
                            )
                            clause_spath_by_eid.setdefault(cls_eid, chk.section_path)

                    alias_doc_ents = await _find_policy_entities_for_doc_in_tx(tx, doc_id)
                    direct_doc_ent = await tx.get_entity(doc_ent_id)
                    cand_meta_ents: list[EntityRecord] = [
                        e
                        for e in alias_doc_ents
                        if e.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                    ]
                    seen_meta_eids = {e.entity_id for e in cand_meta_ents}
                    if (
                        direct_doc_ent is not None
                        and direct_doc_ent.entity_type == EntityType.POLICY_DOC.value
                        and doc_ent_id not in seen_meta_eids
                    ):
                        cand_meta_ents.append(direct_doc_ent)
                        seen_meta_eids.add(doc_ent_id)
                    for cls_eid in clause_spath_by_eid:
                        if cls_eid not in seen_meta_eids:
                            ce = await tx.get_entity(cls_eid)
                            if ce is not None and ce.entity_type == EntityType.CLAUSE.value:
                                cand_meta_ents.append(ce)
                                seen_meta_eids.add(cls_eid)

                    existing_owned_eids: set[str] = set()
                    for cand_me in cand_meta_ents:
                        res_me_eid = await resolve_tx_merge_chain(tx, cand_me.entity_id)
                        res_me = (
                            cand_me
                            if res_me_eid == cand_me.entity_id
                            else await tx.get_entity(res_me_eid)
                        )
                        if (
                            cand_me.entity_type
                            in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                            and (res_me is None or res_me.entity_type == cand_me.entity_type)
                            and (
                                used_doc_override
                                or (
                                    await _is_policy_entity_allowed_for_doc(
                                        tx,
                                        cand_me,
                                        existing,
                                        caller_org=existing.org_code,
                                        for_doc_ownership=True,
                                    )
                                    and (
                                        res_me is None
                                        or await _is_policy_entity_allowed_for_doc(
                                            tx,
                                            res_me,
                                            existing,
                                            caller_org=existing.org_code,
                                            for_doc_ownership=True,
                                        )
                                    )
                                )
                            )
                        ):
                            existing_owned_eids.add(res_me_eid)

                    doc_owned_eids: set[str] = set(existing_owned_eids)
                    if direct_doc_ent is None:
                        doc_owned_eids.add(doc_ent_id)
                    for cls_eid in clause_spath_by_eid:
                        ce = await tx.get_entity(cls_eid)
                        if ce is None:
                            doc_owned_eids.add(cls_eid)
                    rel_facts_by_id = {f.fact_id: f for f in chunk_facts}
                    for peid in sorted(existing_owned_eids):
                        for ef in await tx.list_facts_for_entity(peid):
                            if not ef.is_masked:
                                rel_facts_by_id.setdefault(ef.fact_id, ef)
                    rel_facts = list(rel_facts_by_id.values())

                    meta_lock_set = await expand_transitive_policy_lock_eids_in_tx(
                        tx,
                        {f.subj_entity_id for f in rel_facts}
                        | {f.obj_entity_id for f in rel_facts}
                        | doc_owned_eids,
                    )
                    locked = await tx.lock_entities_ascending(sorted(meta_lock_set))

                    # Update PolicyDoc & Clause entity names & persist in-tx before FACT_UPSERT so fact
                    # capping & semantic vectors see updated canonical_name and DOC_ID: aliases (#20).
                    renamed_doc_eids: set[str] = set()
                    if (
                        doc_ent_id in locked
                        and doc_ent_id in doc_owned_eids
                        and locked[doc_ent_id].entity_type == EntityType.POLICY_DOC.value
                        and locked[doc_ent_id].entity_status != EntityStatus.MERGED.value
                    ):
                        d_ent = locked[doc_ent_id]
                        if d_ent.canonical_name != existing.doc_title:
                            renamed_doc_eids.add(doc_ent_id)
                        d_ent.canonical_name = existing.doc_title
                        stale_own = {
                            x
                            for x in (old_doc_title, old_doc_no)
                            if x and x not in (existing.doc_title, existing.doc_no)
                        }
                        aliases = [
                            a
                            for a in d_ent.normalized_aliases
                            if a not in stale_own
                            and not a.startswith(f"UNINDEXED_POL:{doc_ent_id}")
                        ]
                        if f"DOC_ID:{doc_id}" not in aliases:
                            aliases.insert(0, f"DOC_ID:{doc_id}")
                        if existing.doc_no and existing.doc_no not in aliases:
                            aliases.append(existing.doc_no)
                        d_ent.normalized_aliases = aliases
                        d_ent.updated_at = tx_now
                        await tx.upsert_entity(d_ent)
                    for cls_eid in sorted(doc_owned_eids - {doc_ent_id}):
                        if (
                            cls_eid in locked
                            and locked[cls_eid].entity_type
                            in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                            and locked[cls_eid].entity_status != EntityStatus.MERGED.value
                        ):
                            c_ent = locked[cls_eid]
                            if f"DOC_ID:{doc_id}" not in c_ent.normalized_aliases:
                                c_ent.normalized_aliases.insert(0, f"DOC_ID:{doc_id}")
                            if c_ent.entity_type == EntityType.CLAUSE.value:
                                spath = clause_spath_by_eid.get(cls_eid)
                                if spath is not None:
                                    new_cname = f"{existing.doc_title} {spath}"
                                elif old_doc_title and c_ent.canonical_name.startswith(old_doc_title):
                                    suffix = c_ent.canonical_name[len(old_doc_title) :].strip()
                                    new_cname = (
                                        f"{existing.doc_title} {suffix}".strip()
                                        if suffix
                                        else existing.doc_title
                                    )
                                else:
                                    new_cname = c_ent.canonical_name
                                if c_ent.canonical_name != new_cname:
                                    renamed_doc_eids.add(cls_eid)
                                c_ent.canonical_name = new_cname
                            else:
                                c_dids = extract_policy_doc_ids(c_ent.normalized_aliases)
                                is_sole_iso_doc = (
                                    c_dids == [doc_id]
                                    and not parse_unindexed_policy_marker_specs(
                                        c_ent.normalized_aliases
                                    )
                                )
                                if is_sole_iso_doc:
                                    if c_ent.canonical_name != existing.doc_title:
                                        renamed_doc_eids.add(cls_eid)
                                    c_ent.canonical_name = existing.doc_title
                                    c_stale_own = {
                                        x
                                        for x in (old_doc_title, old_doc_no)
                                        if x and x not in (existing.doc_title, existing.doc_no)
                                    }
                                    upd_al = [
                                        a
                                        for a in c_ent.normalized_aliases
                                        if a not in c_stale_own
                                    ]
                                else:
                                    upd_al = [
                                        (
                                            existing.doc_title
                                            if (old_doc_title and a == old_doc_title)
                                            else a
                                        )
                                        for a in c_ent.normalized_aliases
                                    ]
                                if existing.doc_no and existing.doc_no not in upd_al:
                                    upd_al.append(existing.doc_no)
                                c_ent.normalized_aliases = list(dict.fromkeys(upd_al))
                            c_ent.updated_at = tx_now
                            await tx.upsert_entity(c_ent)

                    extra_dict_terms: list[str] | None = None
                    if title_or_no_changed:
                        dict_fn = getattr(self._relational, "list_company_dictionary_terms", None)
                        if callable(dict_fn):
                            extra_dict_terms = await dict_fn()

                    for chk in chunks:
                        chk.doc_category = existing.doc_category
                        chk.org_code = existing.org_code
                        chk.visibility_tier = existing.visibility_tier
                        chk.acl_roles = list(existing.acl_roles)
                        chk.valid_from = existing.valid_from
                        chk.valid_to = existing.valid_to
                        if title_or_no_changed:
                            from kanonrag.ingestion.mod_1b_doc_pipeline.chunker import (
                                format_contextualized_text,
                                tokenize_for_tsv,
                            )

                            col_hdrs = (
                                list(chk.table_coord_meta.get("col_headers") or [])
                                if isinstance(chk.table_coord_meta, dict)
                                else None
                            )
                            chk.contextualized_text = format_contextualized_text(
                                existing.doc_no,
                                existing.doc_title,
                                chk.section_path,
                                col_hdrs,
                                chk.raw_text,
                            )
                            chk.tsv_tokens = tokenize_for_tsv(
                                chk.contextualized_text, extra_dict_terms=extra_dict_terms
                            )
                        if chk.is_active:
                            env_c = build_chunk_cdc_envelope(
                                tx,
                                op_counter,
                                chk,
                                scalar_only_change=(not title_or_no_changed),
                            )
                            await tx.upsert_chunk(chk)
                            await tx.emit_cdc_event(env_c)
                        else:
                            await tx.upsert_chunk(chk)

                    doc_cid_set = set(all_doc_cids)
                    if rel_facts:
                        for f in rel_facts:
                            if f.chunk_evidence_map and doc_cid_set:
                                changed_ev = False
                                for cid_k, ev_v in f.chunk_evidence_map.items():
                                    if cid_k in doc_cid_set and isinstance(ev_v, dict) and "visibility_tier" in ev_v:
                                        ev_v["visibility_tier"] = existing.visibility_tier
                                        ev_v["owner_org_codes"] = [existing.org_code]
                                        ev_v["acl_roles"] = list(existing.acl_roles)
                                        changed_ev = True
                                if changed_ev:
                                    await tx.upsert_fact(f)
                            if f.valid_to is not None:
                                prev_triplet = (
                                    f.effective_visibility_tier,
                                    list(f.owner_org_codes),
                                    list(f.effective_acl_roles),
                                )
                                new_triplet = await _recompute_and_cap_fact_visibility_in_tx(
                                    tx, f, locked
                                )
                                if new_triplet != prev_triplet:
                                    env_fh = build_fact_cdc_envelope(
                                        tx,
                                        op_counter,
                                        f,
                                        locked[f.subj_entity_id].canonical_name,
                                        locked[f.obj_entity_id].canonical_name,
                                        scalar_only_change=False,
                                    )
                                    await tx.upsert_fact(f)
                                    await tx.emit_cdc_event(env_fh)
                                continue

                            prev_fact_tier = f.effective_visibility_tier
                            eff_t, _, _ = await _recompute_and_cap_fact_visibility_in_tx(
                                tx, f, locked
                            )
                            endpoint_renamed = (
                                f.subj_entity_id in renamed_doc_eids
                                or f.obj_entity_id in renamed_doc_eids
                            )
                            fact_scalar_only = (
                                not endpoint_renamed
                                and prev_fact_tier == eff_t
                                and not vis_tier_changed
                                and not title_or_no_changed
                                and not masked_title_changed
                            )
                            env_f = build_fact_cdc_envelope(
                                tx,
                                op_counter,
                                f,
                                locked[f.subj_entity_id].canonical_name,
                                locked[f.obj_entity_id].canonical_name,
                                scalar_only_change=fact_scalar_only,
                            )
                            await tx.upsert_fact(f)
                            await tx.emit_cdc_event(env_f)

                    doc_vis_upd = (
                        existing.visibility_tier,
                        [existing.org_code],
                        list(existing.acl_roles),
                    )
                    _, meta_impacted_pols = await recap_dependent_policy_facts_in_tx(
                        tx,
                        op_counter,
                        locked,
                        set(locked.keys()),
                        force_policy_eids={eid for eid in doc_owned_eids if eid in locked},
                    )
                    for eid in sorted(set(locked.keys()) | meta_impacted_pols):
                        ent_locked = locked.get(eid) or await tx.get_entity(eid)
                        if ent_locked is None or ent_locked.entity_status == EntityStatus.MERGED.value:
                            continue
                        if eid in doc_owned_eids:
                            ent_scalar_only = (
                                not title_or_no_changed
                                and not masked_title_changed
                                and not vis_tier_changed
                            )
                            efacts = await tx.list_facts_for_entity(eid)
                            await emit_entity_cdc_with_backing_doc_in_tx(
                                tx,
                                op_counter,
                                ent_locked,
                                efacts,
                                scalar_only_change=ent_scalar_only,
                            )
                        else:
                            is_unindexed_policy = (
                                eid in meta_impacted_pols
                                or await is_policy_entity_fact_dependent_in_tx(tx, ent_locked)
                            )
                            if (
                                ent_locked.entity_status == EntityStatus.PROVISIONAL.value
                                or is_unindexed_policy
                            ):
                                efacts = await tx.list_facts_for_entity(eid)
                                await emit_entity_cdc_with_backing_doc_in_tx(
                                    tx,
                                    op_counter,
                                    ent_locked,
                                    efacts,
                                    scalar_only_change=(
                                        ent_locked.entity_type not in ("PolicyDoc", "Clause")
                                    ),
                                    fallback_non_policy_doc_vis=doc_vis_upd,
                                )

                    await _ensure_tx_lsn_anchor(tx)
                    _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
                    resp = {
                        "trace_id": ctx.trace_id,
                        "doc_id": doc_id,
                        "ingest_status": IngestStatus.INDEXED.value,
                        "commit_lsn": commit_lsn,
                    }
                    await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 200, resp)
                    return 200, resp

                # New document or content re-upload
                new_doc = DocumentRecord(
                    doc_id=doc_id,
                    doc_title=payload["doc_title"],
                    masked_doc_title=payload["masked_doc_title"],
                    doc_no=payload.get("doc_no"),
                    doc_category=payload["doc_category"],
                    provenance_type=prov,
                    visibility_tier=payload["visibility_tier"],
                    org_code=payload["org_code"],
                    acl_roles=list(payload.get("acl_roles") or []),
                    ocr_confidence=1.00,
                    ingest_status=IngestStatus.QUEUED.value,
                    publish_date=publish_date,
                    valid_from=valid_from,
                    valid_to=valid_to,
                    content_uri=payload["content_uri"],
                    content_sha256=payload["content_sha256"],
                    ingested_at=tx_now,
                    invalidated_at=None,
                )
                r_doc_eid = pre_doc_eid
                reupload_owned_eids: set[str] = set(pre_owned_map.keys())
                reupload_meta_changed = (
                    existing is not None
                    and (
                        existing.visibility_tier != new_doc.visibility_tier
                        or existing.org_code != new_doc.org_code
                        or list(existing.acl_roles) != list(new_doc.acl_roles)
                        or existing.doc_title != new_doc.doc_title
                        or existing.masked_doc_title != new_doc.masked_doc_title
                        or (existing.doc_no or None) != (new_doc.doc_no or None)
                    )
                ) or (existing is None and bool(reupload_owned_eids))
                old_reupload_title = existing.doc_title if existing is not None else ""
                old_reupload_no = existing.doc_no if existing is not None else None
                reupload_chunks: list[ChunkRecord] = []
                reupload_facts: list[Any] = []
                reupload_lock_eids: list[str] = []
                if reupload_meta_changed:
                    reupload_chunks = await tx.list_chunks_by_doc(doc_id, active_only=False)
                    all_rcids = [c.chunk_id for c in reupload_chunks]
                    act_rcids = [c.chunk_id for c in reupload_chunks if c.is_active]
                    if all_rcids:
                        r_chunk_facts = (
                            await list_chunk_facts_fn(all_rcids, active_only=False)
                            if callable(list_chunk_facts_fn)
                            else await tx.list_active_facts_referencing_chunks(act_rcids)
                        )
                    else:
                        r_chunk_facts = []
                    rf_map = {f.fact_id: f for f in r_chunk_facts}
                    for peid in sorted(reupload_owned_eids):
                        for ef in await tx.list_facts_for_entity(peid):
                            if not ef.is_masked:
                                rf_map.setdefault(ef.fact_id, ef)
                    reupload_facts = list(rf_map.values())
                    reupload_lock_eids = sorted(
                        await expand_transitive_policy_lock_eids_in_tx(
                            tx,
                            {f.subj_entity_id for f in reupload_facts}
                            | {f.obj_entity_id for f in reupload_facts}
                            | reupload_owned_eids,
                        )
                    )

                await tx.upsert_document(new_doc)
                reupload_locked = await tx.lock_entities_ascending(reupload_lock_eids)

                if reupload_meta_changed:
                    for peid in sorted(reupload_owned_eids):
                        if peid not in reupload_locked:
                            continue
                        pent = reupload_locked[peid]
                        if (
                            pent.entity_status == EntityStatus.MERGED.value
                            or pent.entity_type
                            not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                        ):
                            continue
                        if peid == r_doc_eid and pent.entity_type == EntityType.POLICY_DOC.value:
                            pent.canonical_name = new_doc.doc_title
                            r_stale_own = {
                                x
                                for x in (old_reupload_title, old_reupload_no)
                                if x and x not in (new_doc.doc_title, new_doc.doc_no)
                            }
                            p_aliases = [
                                a
                                for a in pent.normalized_aliases
                                if a not in r_stale_own
                                and not a.startswith(f"UNINDEXED_POL:{r_doc_eid}")
                            ]
                            if f"DOC_ID:{doc_id}" not in p_aliases:
                                p_aliases.insert(0, f"DOC_ID:{doc_id}")
                            if new_doc.doc_no and new_doc.doc_no not in p_aliases:
                                p_aliases.append(new_doc.doc_no)
                            pent.normalized_aliases = p_aliases
                        else:
                            if f"DOC_ID:{doc_id}" not in pent.normalized_aliases:
                                pent.normalized_aliases.insert(0, f"DOC_ID:{doc_id}")
                            if (
                                pent.entity_type == EntityType.CLAUSE.value
                                and old_reupload_title
                                and pent.canonical_name.startswith(old_reupload_title)
                            ):
                                sfx = pent.canonical_name[len(old_reupload_title) :].strip()
                                pent.canonical_name = (
                                    f"{new_doc.doc_title} {sfx}".strip()
                                    if sfx
                                    else new_doc.doc_title
                                )
                            elif pent.entity_type == EntityType.POLICY_DOC.value:
                                r_dids = extract_policy_doc_ids(pent.normalized_aliases)
                                if r_dids == [doc_id] and not parse_unindexed_policy_marker_specs(
                                    pent.normalized_aliases
                                ):
                                    pent.canonical_name = new_doc.doc_title
                                    r_stale_iso = {
                                        x
                                        for x in (old_reupload_title, old_reupload_no)
                                        if x and x not in (new_doc.doc_title, new_doc.doc_no)
                                    }
                                    upd_r_al = [
                                        a
                                        for a in pent.normalized_aliases
                                        if a not in r_stale_iso
                                    ]
                                else:
                                    upd_r_al = [
                                        (
                                            new_doc.doc_title
                                            if (old_reupload_title and a == old_reupload_title)
                                            else a
                                        )
                                        for a in pent.normalized_aliases
                                    ]
                                if new_doc.doc_no and new_doc.doc_no not in upd_r_al:
                                    upd_r_al.append(new_doc.doc_no)
                                pent.normalized_aliases = list(dict.fromkeys(upd_r_al))
                        pent.updated_at = tx_now
                        await tx.upsert_entity(pent)

                    for chk in reupload_chunks:
                        chk.doc_category = new_doc.doc_category
                        chk.org_code = new_doc.org_code
                        chk.visibility_tier = new_doc.visibility_tier
                        chk.acl_roles = list(new_doc.acl_roles)
                        chk.valid_from = new_doc.valid_from
                        chk.valid_to = new_doc.valid_to
                        if chk.is_active:
                            env_rc = build_chunk_cdc_envelope(
                                tx, op_counter, chk, scalar_only_change=False
                            )
                            await tx.upsert_chunk(chk)
                            await tx.emit_cdc_event(env_rc)
                        else:
                            await tx.upsert_chunk(chk)

                    for rf in reupload_facts:
                        if rf.valid_to is not None:
                            prev_tr = (
                                rf.effective_visibility_tier,
                                list(rf.owner_org_codes),
                                list(rf.effective_acl_roles),
                            )
                            new_tr = await _recompute_and_cap_fact_visibility_in_tx(
                                tx, rf, reupload_locked
                            )
                            if new_tr != prev_tr:
                                env_rfh = build_fact_cdc_envelope(
                                    tx,
                                    op_counter,
                                    rf,
                                    reupload_locked[rf.subj_entity_id].canonical_name,
                                    reupload_locked[rf.obj_entity_id].canonical_name,
                                    scalar_only_change=False,
                                )
                                await tx.upsert_fact(rf)
                                await tx.emit_cdc_event(env_rfh)
                            continue

                        await _recompute_and_cap_fact_visibility_in_tx(
                            tx, rf, reupload_locked
                        )
                        env_rf = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            rf,
                            reupload_locked[rf.subj_entity_id].canonical_name,
                            reupload_locked[rf.obj_entity_id].canonical_name,
                            scalar_only_change=False,
                        )
                        await tx.upsert_fact(rf)
                        await tx.emit_cdc_event(env_rf)

                    new_doc_vis = (
                        new_doc.visibility_tier,
                        [new_doc.org_code],
                        list(new_doc.acl_roles),
                    )
                    _, reup_impacted_pols = await recap_dependent_policy_facts_in_tx(
                        tx,
                        op_counter,
                        reupload_locked,
                        set(reupload_locked.keys()),
                        force_policy_eids={
                            peid for peid in reupload_owned_eids if peid in reupload_locked
                        },
                    )
                    for eid in sorted(set(reupload_locked.keys()) | reup_impacted_pols):
                        ent_locked = reupload_locked.get(eid) or await tx.get_entity(eid)
                        if ent_locked is None or ent_locked.entity_status == EntityStatus.MERGED.value:
                            continue
                        if eid in reupload_owned_eids:
                            efacts = await tx.list_facts_for_entity(eid)
                            await emit_entity_cdc_with_backing_doc_in_tx(
                                tx, op_counter, ent_locked, efacts, scalar_only_change=False
                            )
                        else:
                            is_unidx = (
                                eid in reup_impacted_pols
                                or await is_policy_entity_fact_dependent_in_tx(tx, ent_locked)
                            )
                            if (
                                ent_locked.entity_status == EntityStatus.PROVISIONAL.value
                                or is_unidx
                            ):
                                efacts = await tx.list_facts_for_entity(eid)
                                await emit_entity_cdc_with_backing_doc_in_tx(
                                    tx,
                                    op_counter,
                                    ent_locked,
                                    efacts,
                                    scalar_only_change=False,
                                    fallback_non_policy_doc_vis=new_doc_vis,
                                )

                seq = op_counter.next_seq()
                await _ensure_tx_lsn_anchor(tx)
                tli, lsn_str, _, commit_lsn = tx.allocate_lsn(seq)
                await tx.emit_cdc_event(
                    CdcEventEnvelope(
                        event_id=f"evt_{commit_lsn}",
                        event_type=CdcEventType.DOC_UPSERT.value,
                        routing_key=doc_id,
                        ver_tli=tli,
                        ver_lsn=lsn_str,
                        ver_seq=seq,
                        lsn_hex=commit_lsn,
                        force_idempotent_overwrite=False,
                        emitted_at_ms=int(time.time() * 1000),
                        payload={
                            "doc_id": doc_id,
                            "ingest_status": IngestStatus.QUEUED.value,
                            "visibility_tier": new_doc.visibility_tier,
                            "org_code": new_doc.org_code,
                        },
                    )
                )
                enqueue_parse_task = {
                    "doc_id": doc_id,
                    "content_uri": new_doc.content_uri,
                    "content_sha256": new_doc.content_sha256,
                    "doc_category": new_doc.doc_category,
                    "provenance_type": new_doc.provenance_type,
                    "trace_id": ctx.trace_id,
                }
                resp = {
                    "trace_id": ctx.trace_id,
                    "doc_id": doc_id,
                    "ingest_status": IngestStatus.QUEUED.value,
                    "commit_lsn": commit_lsn,
                }
                await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 202, resp)
                return 202, resp

        try:
            status_code, body = await self._idem.execute_idempotent(ctx, _tx_body)
        except Exception:
            if used_doc_override:
                await self._breaker.release_override_token(
                    ctx.governance_override_token,
                    batch_source=doc_override_src,
                    request_sha256=ctx.request_sha256,
                    idempotency_key=ctx.idempotency_key,
                )
            raise
        if used_doc_override:
            await self._breaker.finalize_override_token(
                ctx.governance_override_token,
                batch_source=doc_override_src,
                request_sha256=ctx.request_sha256,
                idempotency_key=ctx.idempotency_key,
            )
        if enqueue_parse_task is not None:
            await self._publish_parse_task_with_retry(enqueue_parse_task)
        return status_code, body

    async def _publish_parse_task_with_retry(self, task: dict[str, Any]) -> bool:
        """Publish `kb.doc.parse.v1` with 3 exponential-backoff attempts; fallback to 2min stuck scanner (#19)."""
        delays = (0.05, 0.15)
        for attempt in range(3):
            try:
                await self._bus.publish_doc_parse_task(task)
                return True
            except Exception:
                if attempt < len(delays):
                    await asyncio.sleep(delays[attempt])
                else:
                    logger.warning(
                        "Failed to publish parse task for doc_id=%s after 3 attempts; 2-min stuck scanner will recover.",
                        task.get("doc_id"),
                        exc_info=True,
                    )
        return False

    async def _estimate_batch_delta_edges(
        self,
        raw_facts: list[dict[str, Any]],
        ontology_rules: dict[str, Any],
        default_rank: int = 100,
    ) -> int:
        closed_existing_fids: set[str] = set()
        resolved_items: list[tuple[dict[str, Any], str, str, str, date, date | None, int]] = []
        lookup_eids: set[str] = set()

        for item in raw_facts:
            vf = date.fromisoformat(item["valid_from"])
            vt = date.fromisoformat(item["valid_to"]) if item.get("valid_to") else None
            rel_type = item["rel_type"]
            rel_sub_type = item.get("rel_sub_type") or ""
            r_new = int(item.get("authority_rank", default_rank))
            rule = ontology_rules.get(rel_type)
            if rule is None:
                continue
            excl = rule.resolve_exclusivity(rel_sub_type)

            subj_id = item.get("subj_entity_id")
            if not subj_id and item.get("subj_cert_no"):
                h = compute_cert_no_hmac(item["subj_cert_no"], self._settings.cert_hmac_key)
                e = await self._relational.find_entity_by_cert_hmac_ro(
                    item["subj_entity_type"], h, use_primary=True
                )
                subj_id = e.entity_id if e else make_entity_id(item["subj_entity_type"], cert_no_hmac=h)
            obj_id = item.get("obj_entity_id")
            if not obj_id and item.get("obj_cert_no"):
                h = compute_cert_no_hmac(item["obj_cert_no"], self._settings.cert_hmac_key)
                e = await self._relational.find_entity_by_cert_hmac_ro(
                    item["obj_entity_type"], h, use_primary=True
                )
                obj_id = e.entity_id if e else make_entity_id(item["obj_entity_type"], cert_no_hmac=h)

            if not subj_id or not obj_id:
                continue
            s_ent, _ = await self._relational.resolve_entity_chain(subj_id, use_primary=True)
            if s_ent is not None:
                subj_id = s_ent.entity_id
            o_ent, _ = await self._relational.resolve_entity_chain(obj_id, use_primary=True)
            if o_ent is not None:
                obj_id = o_ent.entity_id
            if excl == "SYMMETRIC_EXCLUSIVE":
                if subj_id == obj_id:
                    continue
                if subj_id > obj_id:
                    subj_id, obj_id = obj_id, subj_id
            lookup_eids.add(subj_id)
            lookup_eids.add(obj_id)
            resolved_items.append((item, excl, subj_id, obj_id, vf, vt, r_new))

        if not resolved_items:
            return 0

        existing_facts = await self._relational.list_facts_for_entities_ro(
            sorted(lookup_eids), use_primary=True
        )

        for item, excl, subj_id, obj_id, vf, vt, r_new in resolved_items:
            rel_type = item["rel_type"]
            rel_sub_type = item.get("rel_sub_type") or ""
            biz_key = item.get("external_biz_key") or ""

            if excl == "NONE":
                if vt is not None:
                    existing = next(
                        (
                            f
                            for f in existing_facts
                            if f.subj_entity_id == subj_id
                            and f.obj_entity_id == obj_id
                            and f.rel_type == rel_type
                            and f.rel_sub_type == rel_sub_type
                            and f.external_biz_key == biz_key
                            and f.valid_from == vf
                        ),
                        None,
                    )
                    if (
                        existing
                        and existing.valid_to is None
                        and not existing.is_masked
                        and r_new >= existing.authority_rank
                    ):
                        closed_existing_fids.add(existing.fact_id)
            else:
                if excl == "TARGET_EXCLUSIVE":
                    scope = [
                        f
                        for f in existing_facts
                        if f.obj_entity_id == obj_id
                        and f.rel_type == rel_type
                        and not f.is_masked
                    ]
                else:
                    scope = [
                        f
                        for f in existing_facts
                        if f.rel_type == rel_type
                        and f.rel_sub_type == rel_sub_type
                        and not f.is_masked
                        and (
                            f.subj_entity_id in (subj_id, obj_id)
                            or f.obj_entity_id in (subj_id, obj_id)
                        )
                    ]
                n_fid = make_fact_id(
                    subj_id, rel_type, rel_sub_type, obj_id, biz_key, vf, excl
                )
                merged_same = next(
                    (
                        e
                        for e in scope
                        if not e.is_masked
                        and e.subj_entity_id == subj_id
                        and e.obj_entity_id == obj_id
                        and e.rel_type == rel_type
                        and e.rel_sub_type == rel_sub_type
                        and e.external_biz_key == biz_key
                        and e.valid_from == vf
                    ),
                    None,
                )
                eff_fid = merged_same.fact_id if merged_same is not None else n_fid
                eff_vt = vt
                if eff_vt is None:
                    succ_starts = [
                        e.valid_from
                        for e in scope
                        if e.valid_from > vf and e.fact_id != eff_fid
                    ]
                    if succ_starts:
                        eff_vt = min(succ_starts)

                overlaps = [
                    e
                    for e in scope
                    if intervals_overlap(vf, eff_vt, e.valid_from, e.valid_to)
                ]
                # S-1 suppressed records close zero active edges (#8)
                if any(r_new < e.authority_rank for e in overlaps):
                    continue

                for e in overlaps:
                    if e.valid_to is not None or e.is_masked:
                        continue
                    if e.fact_id == eff_fid:
                        # S-0 same-tuple re-push only closes `e` when `eff_vt` caps it
                        if eff_vt is not None:
                            closed_existing_fids.add(e.fact_id)
                    elif eff_vt is None:
                        # S-2 / S-3 open-ended replacement closes active `e`
                        closed_existing_fids.add(e.fact_id)
        return len(closed_existing_fids)

    async def submit_facts_batch(
        self, ctx: WriteRequestContext, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        batch_source: str = payload["batch_source"]
        default_rank: int = int(payload["default_authority_rank"])
        raw_entities: list[dict[str, Any]] = payload.get("entities") or []
        raw_facts: list[dict[str, Any]] = payload["facts"]

        ontology_rules = await self._relational.list_active_ontology_rules()
        committed_closures = 0

        async def _tx_body(idem_date: date) -> tuple[int, dict[str, Any]]:
            nonlocal committed_closures
            estimated_delta = await self._estimate_batch_delta_edges(
                raw_facts, ontology_rules, default_rank
            )
            await self._breaker.check_before_commit(
                batch_source=batch_source,
                estimated_delta_edges=estimated_delta,
                override_token=ctx.governance_override_token,
                request_sha256=ctx.request_sha256,
                idempotency_key=ctx.idempotency_key,
            )

            tx_now = datetime.now(UTC)
            op_counter = TxOpCounter()

            async with self._relational.transaction() as tx:
                upserted_ent_cnt = 0
                involved_eids: set[str] = set()
                prepared_by_id: dict[str, EntityRecord] = {}
                new_entities_by_id: dict[str, EntityRecord] = {}
                batch_cert_to_eid: dict[tuple[str, str], str] = {}
                merged_redirect_certs: set[tuple[str, str]] = set()
                renamed_eids: set[str] = set()
                scalar_only_ent_ids: set[str] = set()

                # 1. Resolve & prepare input entities in memory (DO NOT lock/update unordered before step 3! #17)
                async def _assert_entity_batch_ownership(
                    chk_ent: EntityRecord,
                    e_payload: dict[str, Any],
                    incoming_aliases: list[str],
                    incoming_cert_hmac: str | None = None,
                ) -> None:
                    req_etype = e_payload.get("entity_type")
                    if req_etype and chk_ent.entity_type != req_etype:
                        raise KanonError(
                            code=ErrorCode.INVALID_ARGUMENT,
                            message=(
                                f"Entity {chk_ent.entity_id!r} has entity_type={chk_ent.entity_type!r}; "
                                f"cannot submit as {req_etype!r}"
                            ),
                            trace_id=ctx.trace_id,
                        )
                    if chk_ent.entity_type in (
                        "PolicyDoc",
                        "Clause",
                    ) and not await _is_policy_entity_allowed_for_doc(
                        tx,
                        chk_ent,
                        None,
                        caller_org=ctx.org_code,
                        for_doc_ownership=True,
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org modification of another org's PolicyDoc/Clause forbidden",
                            trace_id=ctx.trace_id,
                        )
                    if chk_ent.entity_type in (
                        "Company",
                        "Person",
                    ) and not await is_provisional_entity_allowed_for_org_in_tx(
                        tx, chk_ent, ctx.org_code
                    ):
                        raise KanonError(
                            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                            message="Cross-org modification of non-public PROVISIONAL entity forbidden",
                            trace_id=ctx.trace_id,
                        )
                    ent_owners = extract_entity_owner_orgs(chk_ent.normalized_aliases)
                    if ent_owners and (
                        ctx.org_code not in ent_owners
                        or any(o != ctx.org_code for o in ent_owners)
                    ):
                        is_unc_chk = (
                            chk_ent.entity_status == EntityStatus.PROVISIONAL.value
                            or not chk_ent.cert_no_hmac
                        )
                        eff_in_cert_hmac = incoming_cert_hmac
                        if eff_in_cert_hmac is None and e_payload.get("cert_no"):
                            try:
                                eff_in_cert_hmac = compute_cert_no_hmac(
                                    e_payload["cert_no"], self._settings.cert_hmac_key
                                )
                            except ValueError:
                                eff_in_cert_hmac = "__invalid__"
                        is_mutating = (
                            e_payload["canonical_name"] != chk_ent.canonical_name
                            or any(a not in chk_ent.normalized_aliases for a in incoming_aliases)
                            or (
                                eff_in_cert_hmac is not None
                                and eff_in_cert_hmac != chk_ent.cert_no_hmac
                            )
                            or e_payload.get("risk_status", "正常") != chk_ent.risk_status
                            or (
                                e_payload.get("entity_status") is not None
                                and e_payload.get("entity_status") != chk_ent.entity_status
                            )
                        )
                        if is_unc_chk or is_mutating:
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org mutation or certification of another org's entity forbidden",
                                trace_id=ctx.trace_id,
                            )
                    elif (
                        not ent_owners
                        and chk_ent.entity_type in ("Company", "Person")
                        and (
                            chk_ent.entity_status == EntityStatus.PROVISIONAL.value
                            or not chk_ent.cert_no_hmac
                        )
                    ):
                        chk_facts = await tx.list_facts_for_entity(chk_ent.entity_id)
                        for cf_chk in chk_facts:
                            cf_owners = await collect_fact_owner_orgs_in_tx(tx, cf_chk)
                            if not cf_owners or cf_owners != {ctx.org_code}:
                                raise KanonError(
                                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                    message="Cross-org mutation or certification of another org's PROVISIONAL entity forbidden",
                                    trace_id=ctx.trace_id,
                                )

                for e_in in raw_entities:
                    etype = e_in["entity_type"]
                    if etype not in ("Company", "Person", "PolicyDoc", "Clause"):
                        raise KanonError(
                            code=ErrorCode.INVALID_ARGUMENT,
                            message=f"Unsupported entity_type: {etype!r}",
                            trace_id=ctx.trace_id,
                        )
                    if has_internal_alias_prefix(e_in.get("canonical_name", "")):
                        raise KanonError(
                            code=ErrorCode.INVALID_ARGUMENT,
                            message="canonical_name cannot start with a reserved internal alias prefix",
                            trace_id=ctx.trace_id,
                        )
                    raw_in_aliases = list(e_in.get("normalized_aliases") or [])
                    in_aliases: list[str] = []
                    for al in raw_in_aliases:
                        if not isinstance(al, str):
                            continue
                        if has_internal_alias_prefix(
                            al, ("CHUNK_ID:", "UNINDEXED_POL:", "OWNER_ORG:")
                        ):
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="Reserved internal alias prefixes ('CHUNK_ID:', 'UNINDEXED_POL:', 'OWNER_ORG:') are forbidden in facts:batch",
                                trace_id=ctx.trace_id,
                            )
                        if etype in ("Company", "Person"):
                            if has_internal_alias_prefix(al):
                                raise KanonError(
                                    code=ErrorCode.INVALID_ARGUMENT,
                                    message=f"Reserved internal alias prefixes are forbidden for {etype} in facts:batch",
                                    trace_id=ctx.trace_id,
                                )
                            in_aliases.append(al)
                        else:
                            if has_internal_alias_prefix(al, ("DOC_ID:", "CLAUSE:")):
                                stripped_al = al.strip()
                                if not stripped_al.startswith(("DOC_ID:", "CLAUSE:")):
                                    raise KanonError(
                                        code=ErrorCode.INVALID_ARGUMENT,
                                        message="PolicyDoc/Clause DOC_ID:/CLAUSE: aliases must use exact ASCII uppercase prefix",
                                        trace_id=ctx.trace_id,
                                    )
                                if stripped_al.startswith("DOC_ID:"):
                                    if not stripped_al[7:].strip():
                                        raise KanonError(
                                            code=ErrorCode.INVALID_ARGUMENT,
                                            message="DOC_ID: alias must include a non-empty doc_id",
                                            trace_id=ctx.trace_id,
                                        )
                                else:
                                    cls_parts = stripped_al.split(":", 2)
                                    if len(cls_parts) < 2 or not cls_parts[1].strip():
                                        raise KanonError(
                                            code=ErrorCode.INVALID_ARGUMENT,
                                            message="CLAUSE: alias must include a non-empty doc_id",
                                            trace_id=ctx.trace_id,
                                        )
                                in_aliases.append(stripped_al)
                            else:
                                in_aliases.append(al)

                    cert_plain = e_in.get("cert_no")
                    cert_hmac: str | None = None
                    cert_cipher: bytes | None = None
                    cert_masked: str | None = None
                    raw_eid_val = e_in.get("entity_id")
                    raw_eid = (
                        raw_eid_val.strip() or None
                        if isinstance(raw_eid_val, str)
                        else None
                    )
                    eid = raw_eid

                    try:
                        if cert_plain:
                            if etype in ("PolicyDoc", "Clause"):
                                raise KanonError(
                                    code=ErrorCode.INVALID_ARGUMENT,
                                    message=f"{etype} entity cannot carry cert_no",
                                    trace_id=ctx.trace_id,
                                )
                            cert_hmac = compute_cert_no_hmac(
                                cert_plain, self._settings.cert_hmac_key
                            )
                            cert_cipher = encrypt_cert_no(
                                cert_plain,
                                self._settings.cert_aes_key,
                                self._settings.kms_cert_key_version,
                            )
                            cert_masked = mask_cert_no(cert_plain)
                    except ValueError as exc:
                        raise KanonError(
                            code=ErrorCode.INVALID_ARGUMENT,
                            message=str(exc),
                            trace_id=ctx.trace_id,
                        ) from exc

                    found_cert_ent: EntityRecord | None = None
                    res_cert_eid: str | None = None
                    is_merged_cert_redirect = False
                    if cert_hmac:
                        found_cert_ent = await tx.find_entity_by_cert_hmac(etype, cert_hmac)
                        if found_cert_ent is not None:
                            res_cert_eid = await resolve_tx_merge_chain(
                                tx, found_cert_ent.entity_id
                            )
                            is_merged_cert_redirect = (
                                found_cert_ent.entity_id != res_cert_eid
                            )
                        elif (etype, cert_hmac) in batch_cert_to_eid:
                            res_cert_eid = batch_cert_to_eid[(etype, cert_hmac)]
                            is_merged_cert_redirect = (
                                (etype, cert_hmac) in merged_redirect_certs
                            )

                    if raw_eid:
                        res_raw_eid = await resolve_tx_merge_chain(tx, raw_eid)
                        if (
                            cert_hmac is not None
                            and res_cert_eid is not None
                            and res_cert_eid != res_raw_eid
                        ):
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message=(
                                    f"Conflicting (entity_id={raw_eid!r}, cert_no): "
                                    f"cert_no is already registered to {res_cert_eid!r}"
                                ),
                                trace_id=ctx.trace_id,
                            )
                        raw_pre_ent = prepared_by_id.get(raw_eid) or await tx.get_entity(raw_eid)
                        if raw_pre_ent is not None:
                            if raw_pre_ent.entity_type != etype:
                                raise KanonError(
                                    code=ErrorCode.INVALID_ARGUMENT,
                                    message=(
                                        f"Entity {raw_pre_ent.entity_id!r} has entity_type={raw_pre_ent.entity_type!r}; "
                                        f"cannot submit as {etype!r}"
                                    ),
                                    trace_id=ctx.trace_id,
                                )
                            if (
                                cert_hmac is not None
                                and raw_pre_ent.cert_no_hmac is not None
                                and raw_pre_ent.cert_no_hmac != cert_hmac
                                and not (is_merged_cert_redirect and raw_eid == res_cert_eid)
                            ):
                                raise KanonError(
                                    code=ErrorCode.INVALID_ARGUMENT,
                                    message=(
                                        f"Entity {raw_pre_ent.entity_id!r} is already certified with an immutable cert_no"
                                    ),
                                    trace_id=ctx.trace_id,
                                )
                            if raw_eid not in new_entities_by_id:
                                chk_payload_raw = (
                                    {
                                        **e_in,
                                        "canonical_name": raw_pre_ent.canonical_name,
                                        "risk_status": raw_pre_ent.risk_status,
                                        "entity_status": raw_pre_ent.entity_status,
                                        "cert_no": None,
                                    }
                                    if is_merged_cert_redirect
                                    else e_in
                                )
                                await _assert_entity_batch_ownership(
                                    raw_pre_ent,
                                    chk_payload_raw,
                                    in_aliases,
                                    raw_pre_ent.cert_no_hmac
                                    if is_merged_cert_redirect
                                    else cert_hmac,
                                )
                        if res_raw_eid != raw_eid:
                            res_raw_ent = prepared_by_id.get(res_raw_eid) or await tx.get_entity(
                                res_raw_eid
                            )
                            if res_raw_ent is not None:
                                if res_raw_ent.entity_type != etype:
                                    raise KanonError(
                                        code=ErrorCode.INVALID_ARGUMENT,
                                        message=(
                                            f"Entity {res_raw_ent.entity_id!r} has entity_type={res_raw_ent.entity_type!r}; "
                                            f"cannot submit as {etype!r}"
                                        ),
                                        trace_id=ctx.trace_id,
                                    )
                                if (
                                    cert_hmac is not None
                                    and res_raw_ent.cert_no_hmac is not None
                                    and res_raw_ent.cert_no_hmac != cert_hmac
                                    and not is_merged_cert_redirect
                                ):
                                    raise KanonError(
                                        code=ErrorCode.INVALID_ARGUMENT,
                                        message=(
                                            f"Entity {res_raw_ent.entity_id!r} is already certified with an immutable cert_no"
                                        ),
                                        trace_id=ctx.trace_id,
                                    )
                                if res_raw_eid not in new_entities_by_id:
                                    chk_payload_res = (
                                        {
                                            **e_in,
                                            "canonical_name": res_raw_ent.canonical_name,
                                            "risk_status": res_raw_ent.risk_status,
                                            "entity_status": res_raw_ent.entity_status,
                                            "cert_no": None,
                                        }
                                        if is_merged_cert_redirect
                                        else e_in
                                    )
                                    await _assert_entity_batch_ownership(
                                        res_raw_ent,
                                        chk_payload_res,
                                        in_aliases,
                                        res_raw_ent.cert_no_hmac
                                        if is_merged_cert_redirect
                                        else cert_hmac,
                                    )

                    if cert_hmac:
                        if res_cert_eid is not None:
                            eid = res_cert_eid
                        elif eid:
                            eid = await resolve_tx_merge_chain(tx, eid)
                        else:
                            eid = make_entity_id(etype, cert_no_hmac=cert_hmac)
                            while (
                                eid in prepared_by_id
                                or await tx.get_entity(eid) is not None
                            ):
                                eid = f"ent_{uuid7_hex()}"
                    else:
                        if eid:
                            eid = await resolve_tx_merge_chain(tx, eid)
                        else:
                            eid = make_entity_id(etype)

                    db_existing_ent = await tx.get_entity(eid)
                    existing_ent = prepared_by_id.get(eid) or db_existing_ent
                    if existing_ent is not None:
                        if existing_ent.entity_type != etype:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message=(
                                    f"Entity {existing_ent.entity_id!r} has entity_type={existing_ent.entity_type!r}; "
                                    f"cannot submit as {etype!r}"
                                ),
                                trace_id=ctx.trace_id,
                            )
                        if (
                            cert_hmac is not None
                            and existing_ent.cert_no_hmac is not None
                            and existing_ent.cert_no_hmac != cert_hmac
                            and not is_merged_cert_redirect
                        ):
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message=(
                                    f"Entity {existing_ent.entity_id!r} is already certified with an immutable cert_no"
                                ),
                                trace_id=ctx.trace_id,
                            )
                        if eid not in new_entities_by_id:
                            chk_payload_ex = (
                                {
                                    **e_in,
                                    "canonical_name": existing_ent.canonical_name,
                                    "risk_status": existing_ent.risk_status,
                                    "entity_status": existing_ent.entity_status,
                                    "cert_no": None,
                                }
                                if is_merged_cert_redirect
                                else e_in
                            )
                            await _assert_entity_batch_ownership(
                                existing_ent,
                                chk_payload_ex,
                                in_aliases,
                                existing_ent.cert_no_hmac
                                if is_merged_cert_redirect
                                else cert_hmac,
                            )
                    if cert_hmac:
                        batch_cert_to_eid[(etype, cert_hmac)] = eid
                        if is_merged_cert_redirect:
                            merged_redirect_certs.add((etype, cert_hmac))

                    is_brand_new_ent = (
                        existing_ent is None and await tx.get_entity(eid) is None
                    )
                    if is_merged_cert_redirect and existing_ent is not None:
                        eff_cert_hmac = existing_ent.cert_no_hmac
                        eff_cert_cipher = existing_ent.cert_no_cipher
                        eff_cert_masked = existing_ent.cert_no_masked
                        eff_cname = existing_ent.canonical_name
                        new_risk = existing_ent.risk_status
                        resolved_status = existing_ent.entity_status
                        pub_redirect_aliases = [
                            al for al in in_aliases if not has_internal_alias_prefix(al)
                        ]
                        raw_merged_aliases = list(existing_ent.normalized_aliases) + pub_redirect_aliases
                        if (
                            etype in (EntityType.COMPANY.value, EntityType.PERSON.value)
                            and eff_cert_hmac
                            and resolved_status == EntityStatus.VERIFIED.value
                        ):
                            raw_merged_aliases = [
                                al
                                for al in raw_merged_aliases
                                if not has_internal_alias_prefix(al)
                            ]
                        merged_aliases = sorted(set(raw_merged_aliases))
                        if (
                            db_existing_ent is not None
                            and db_existing_ent.canonical_name == eff_cname
                            and db_existing_ent.risk_status == new_risk
                            and sorted(db_existing_ent.normalized_aliases) == merged_aliases
                        ):
                            scalar_only_ent_ids.add(eid)
                        else:
                            scalar_only_ent_ids.discard(eid)
                    else:
                        eff_cert_hmac = cert_hmac or (
                            existing_ent.cert_no_hmac if existing_ent else None
                        )
                        eff_cert_cipher = cert_cipher or (
                            existing_ent.cert_no_cipher if existing_ent else None
                        )
                        eff_cert_masked = cert_masked or (
                            existing_ent.cert_no_masked if existing_ent else None
                        )
                        eff_cname = e_in["canonical_name"]
                        if etype in (EntityType.COMPANY.value, EntityType.PERSON.value):
                            if (
                                not eff_cert_hmac
                                and e_in.get("entity_status") == EntityStatus.VERIFIED.value
                                and (
                                    not raw_eid
                                    or str(raw_eid).startswith("ent_prov_")
                                    or eid.startswith("ent_prov_")
                                )
                            ):
                                raise KanonError(
                                    code=ErrorCode.INVALID_ARGUMENT,
                                    message=(
                                        "Uncertified entity without canonical entity_id must have "
                                        "entity_status='PROVISIONAL'"
                                    ),
                                    trace_id=ctx.trace_id,
                                )
                            resolved_status = (
                                EntityStatus.VERIFIED.value
                                if bool(eff_cert_hmac)
                                else EntityStatus.PROVISIONAL.value
                            )
                        elif (
                            eff_cert_hmac is None
                            and (not raw_eid or eid.startswith("ent_prov_"))
                            and existing_ent is None
                        ):
                            resolved_status = EntityStatus.PROVISIONAL.value
                        else:
                            resolved_status = (
                                e_in.get("entity_status")
                                or (
                                    existing_ent.entity_status
                                    if existing_ent
                                    else (
                                        EntityStatus.VERIFIED.value
                                        if eff_cert_hmac or raw_eid
                                        else EntityStatus.PROVISIONAL.value
                                    )
                                )
                            )

                        raw_merged_aliases = (
                            (existing_ent.normalized_aliases if existing_ent else [])
                            + in_aliases
                        )
                        if (
                            etype in (EntityType.COMPANY.value, EntityType.PERSON.value)
                            and eff_cert_hmac
                            and resolved_status == EntityStatus.VERIFIED.value
                        ):
                            raw_merged_aliases = [
                                al
                                for al in raw_merged_aliases
                                if not has_internal_alias_prefix(al)
                            ]
                        elif (
                            is_brand_new_ent
                            and etype in (EntityType.COMPANY.value, EntityType.PERSON.value)
                            and not eff_cert_hmac
                        ):
                            raw_merged_aliases.append(
                                make_entity_owner_org_marker(ctx.org_code)
                            )
                        elif etype in ("PolicyDoc", "Clause"):
                            raw_merged_aliases = normalize_policy_doc_id_aliases(
                                raw_merged_aliases
                            )
                        merged_aliases = sorted(set(raw_merged_aliases))
                        new_risk = e_in.get("risk_status", "正常")
                        if existing_ent is not None:
                            if (
                                db_existing_ent is not None
                                and db_existing_ent.canonical_name != eff_cname
                            ) or existing_ent.canonical_name != eff_cname:
                                renamed_eids.add(eid)
                                scalar_only_ent_ids.discard(eid)
                            elif (
                                db_existing_ent is not None
                                and db_existing_ent.canonical_name == eff_cname
                                and sorted(db_existing_ent.normalized_aliases) == merged_aliases
                                and db_existing_ent.risk_status == new_risk
                            ):
                                scalar_only_ent_ids.add(eid)
                            else:
                                scalar_only_ent_ids.discard(eid)

                    ent_rec = EntityRecord(
                        entity_id=eid,
                        entity_type=etype,
                        canonical_name=eff_cname,
                        normalized_aliases=merged_aliases,
                        cert_no_hmac=eff_cert_hmac,
                        cert_no_cipher=eff_cert_cipher,
                        cert_no_masked=eff_cert_masked,
                        risk_status=new_risk,
                        entity_status=resolved_status,
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=existing_ent.created_at if existing_ent else tx_now,
                        updated_at=tx_now,
                    )
                    if etype in ("PolicyDoc", "Clause"):
                        if existing_ent is not None and not await _is_policy_entity_allowed_for_doc(
                            tx,
                            existing_ent,
                            None,
                            caller_org=ctx.org_code,
                            for_doc_ownership=True,
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org modification of another org's PolicyDoc/Clause forbidden",
                                trace_id=ctx.trace_id,
                            )
                        get_doc_fn = getattr(tx, "get_document_ro", tx.get_document)
                        caller_is_existing_primary_owner = False
                        trusted_existing_ext_dids: set[str] = set()
                        if existing_ent is not None:
                            ex_probe = copy.deepcopy(existing_ent)
                            await resolve_policy_backing_doc_in_tx(tx, ex_probe)
                            ex_dids = extract_policy_doc_ids(ex_probe.normalized_aliases)
                            ex_dmap: dict[str, DocumentRecord] = {}
                            for ex_did in ex_dids:
                                ex_d = await get_doc_fn(ex_did)
                                if ex_d is not None:
                                    ex_dmap[ex_did] = ex_d
                            ex_owners = extract_entity_owner_orgs(
                                ex_probe.normalized_aliases
                            )
                            ex_unidx_ext = [
                                ex_did
                                for ex_did in ex_dids
                                if ex_did.startswith(("ext_", "prov_"))
                                and ex_did not in ex_dmap
                            ]
                            caller_is_existing_primary_owner = (
                                (
                                    bool(ex_dmap)
                                    and all(
                                        d.org_code == ctx.org_code for d in ex_dmap.values()
                                    )
                                    and not any(o != ctx.org_code for o in ex_owners)
                                )
                                or (bool(ex_owners) and set(ex_owners) == {ctx.org_code})
                                or (
                                    not ex_dmap
                                    and not ex_owners
                                    and bool(ex_unidx_ext)
                                    and all(
                                        is_own_ext_or_prov_doc_id(ex_did, ctx.org_code)
                                        for ex_did in ex_unidx_ext
                                    )
                                )
                            )
                            if bool(ex_owners) and set(ex_owners) == {ctx.org_code}:
                                trusted_existing_ext_dids = {
                                    ex_did
                                    for ex_did in ex_dids
                                    if ex_did.startswith(("ext_", "prov_"))
                                }

                        own_b_vis, _ = await resolve_policy_backing_doc_in_tx(tx, ent_rec)
                        has_any_backing_kb_doc = False
                        has_own_backing_kb_doc = False
                        for did_chk in extract_policy_doc_ids(ent_rec.normalized_aliases):
                            d_chk = await get_doc_fn(did_chk)
                            if d_chk is not None:
                                has_any_backing_kb_doc = True
                                if d_chk.org_code == ctx.org_code:
                                    has_own_backing_kb_doc = True
                        if (
                            own_b_vis is not None
                            and own_b_vis[0] != VisibilityTier.PUBLIC_FULL.value
                            and ctx.org_code not in own_b_vis[1]
                            and not (
                                not own_b_vis[1]
                                and (
                                    caller_is_existing_primary_owner
                                    or (
                                        is_brand_new_ent
                                        and (has_own_backing_kb_doc or not has_any_backing_kb_doc)
                                    )
                                )
                            )
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org registration or alias attachment of non-public PolicyDoc/Clause forbidden",
                                trace_id=ctx.trace_id,
                            )
                        for did in extract_policy_doc_ids(ent_rec.normalized_aliases):
                            d_doc = await get_doc_fn(did)
                            if d_doc is not None and d_doc.org_code != ctx.org_code:
                                raise KanonError(
                                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                    message="Cross-org binding or alias attachment to another org's PolicyDoc/Clause forbidden",
                                    trace_id=ctx.trace_id,
                                )
                            if (
                                did.startswith(("ext_", "prov_"))
                                and did not in trusted_existing_ext_dids
                                and not is_own_ext_or_prov_doc_id(did, ctx.org_code)
                            ):
                                raise KanonError(
                                    code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                    message="Cross-org or sub-org external policy prefix forbidden",
                                    trace_id=ctx.trace_id,
                                )
                            pre_pol_eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=did)
                            pre_did_ents = await _find_policy_entities_for_doc_in_tx(tx, did)
                            pre_pol = await tx.get_entity(pre_pol_eid)
                            cand_did_ents: dict[str, EntityRecord] = {
                                pe.entity_id: pe
                                for pe in pre_did_ents
                                if pe.entity_id != eid
                                and pe.entity_type in ("PolicyDoc", "Clause")
                            }
                            if (
                                pre_pol is not None
                                and pre_pol_eid != eid
                                and pre_pol.entity_type == EntityType.POLICY_DOC.value
                            ):
                                cand_did_ents[pre_pol_eid] = pre_pol
                            for al in ent_rec.normalized_aliases:
                                if isinstance(al, str) and al.startswith(f"CLAUSE:{did}:"):
                                    parts = al.split(":", 2)
                                    if len(parts) == 3 and parts[2]:
                                        pre_cls_eid = make_entity_id(
                                            EntityType.CLAUSE.value,
                                            doc_id=did,
                                            section_path=parts[2],
                                        )
                                        if pre_cls_eid != eid and pre_cls_eid not in cand_did_ents:
                                            pre_cls = await tx.get_entity(pre_cls_eid)
                                            if (
                                                pre_cls is not None
                                                and pre_cls.entity_type == EntityType.CLAUSE.value
                                            ):
                                                cand_did_ents[pre_cls_eid] = pre_cls
                            for cand_pe in cand_did_ents.values():
                                res_pol_eid = await resolve_tx_merge_chain(tx, cand_pe.entity_id)
                                res_pol = (
                                    cand_pe
                                    if res_pol_eid == cand_pe.entity_id
                                    else await tx.get_entity(res_pol_eid)
                                )
                                if not await _is_policy_entity_allowed_for_doc(
                                    tx,
                                    cand_pe,
                                    None,
                                    caller_org=ctx.org_code,
                                    for_doc_ownership=True,
                                ) or (
                                    res_pol is not None
                                    and not await _is_policy_entity_allowed_for_doc(
                                        tx,
                                        res_pol,
                                        None,
                                        caller_org=ctx.org_code,
                                        for_doc_ownership=True,
                                    )
                                ):
                                    raise KanonError(
                                        code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                        message="Cross-org attachment to pre-existing PolicyDoc/Clause forbidden",
                                        trace_id=ctx.trace_id,
                                    )
                        if is_brand_new_ent and not has_any_backing_kb_doc:
                            owner_tag = make_entity_owner_org_marker(ctx.org_code)
                            if owner_tag not in ent_rec.normalized_aliases:
                                ent_rec.normalized_aliases = sorted(
                                    set(ent_rec.normalized_aliases) | {owner_tag}
                                )
                    if is_brand_new_ent:
                        new_entities_by_id[eid] = ent_rec
                    prepared_by_id[eid] = ent_rec
                    involved_eids.add(eid)

                # 2. Resolve fact endpoints (including inline cert_no references to batch or DB entities)
                cand_facts: list[CandidateFactInput] = []
                for f_in in raw_facts:
                    raw_s_id = f_in.get("subj_entity_id")
                    s_id = (
                        raw_s_id.strip() or None
                        if isinstance(raw_s_id, str)
                        else None
                    )
                    s_cert = f_in.get("subj_cert_no")
                    s_type = f_in.get("subj_entity_type")
                    if not s_id:
                        if not s_cert or not s_type:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="Fact must supply subj_entity_id or (subj_cert_no, subj_entity_type)",
                            )
                        sh = compute_cert_no_hmac(s_cert, self._settings.cert_hmac_key)
                        s_id = batch_cert_to_eid.get((s_type, sh))
                        if not s_id:
                            found_s = await tx.find_entity_by_cert_hmac(s_type, sh)
                            if found_s is None:
                                raise KanonError(
                                    code=ErrorCode.RESOURCE_NOT_FOUND,
                                    message="Subject entity with supplied cert_no not found in kb_entities",
                                )
                            s_id = found_s.entity_id
                    elif s_cert:
                        if not s_type:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="subj_entity_type is required when subj_cert_no is supplied",
                            )
                        sh = compute_cert_no_hmac(s_cert, self._settings.cert_hmac_key)
                        cert_sid = batch_cert_to_eid.get((s_type, sh))
                        if not cert_sid:
                            found_s = await tx.find_entity_by_cert_hmac(s_type, sh)
                            if found_s is not None:
                                cert_sid = await resolve_tx_merge_chain(tx, found_s.entity_id)
                        res_explicit_sid = await resolve_tx_merge_chain(tx, s_id)
                        if cert_sid is None or cert_sid != res_explicit_sid:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="Conflicting (subj_entity_id, subj_cert_no) on fact input",
                            )
                    raw_s_ent = await tx.get_entity(s_id) if s_id not in new_entities_by_id else None
                    if raw_s_ent is not None:
                        if raw_s_ent.entity_type in ("PolicyDoc", "Clause") and not await _is_policy_entity_allowed_for_doc(
                            tx, raw_s_ent, None, caller_org=ctx.org_code
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org attachment to non-public PolicyDoc/Clause forbidden",
                                trace_id=ctx.trace_id,
                            )
                        if raw_s_ent.entity_type in ("Company", "Person") and not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, raw_s_ent, ctx.org_code
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org attachment to non-public PROVISIONAL entity forbidden",
                                trace_id=ctx.trace_id,
                            )
                    s_id = await resolve_tx_merge_chain(tx, s_id)
                    res_s_ent = await tx.get_entity(s_id) if s_id not in new_entities_by_id else None
                    if res_s_ent is not None:
                        if res_s_ent.entity_type in ("PolicyDoc", "Clause") and not await _is_policy_entity_allowed_for_doc(
                            tx, res_s_ent, None, caller_org=ctx.org_code
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org attachment to non-public PolicyDoc/Clause forbidden",
                                trace_id=ctx.trace_id,
                            )
                        if res_s_ent.entity_type in ("Company", "Person") and not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, res_s_ent, ctx.org_code
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org attachment to non-public PROVISIONAL entity forbidden",
                                trace_id=ctx.trace_id,
                            )

                    raw_o_id = f_in.get("obj_entity_id")
                    o_id = (
                        raw_o_id.strip() or None
                        if isinstance(raw_o_id, str)
                        else None
                    )
                    o_cert = f_in.get("obj_cert_no")
                    o_type = f_in.get("obj_entity_type")
                    if not o_id:
                        if not o_cert or not o_type:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="Fact must supply obj_entity_id or (obj_cert_no, obj_entity_type)",
                            )
                        oh = compute_cert_no_hmac(o_cert, self._settings.cert_hmac_key)
                        o_id = batch_cert_to_eid.get((o_type, oh))
                        if not o_id:
                            found_o = await tx.find_entity_by_cert_hmac(o_type, oh)
                            if found_o is None:
                                raise KanonError(
                                    code=ErrorCode.RESOURCE_NOT_FOUND,
                                    message="Object entity with supplied cert_no not found in kb_entities",
                                )
                            o_id = found_o.entity_id
                    elif o_cert:
                        if not o_type:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="obj_entity_type is required when obj_cert_no is supplied",
                            )
                        oh = compute_cert_no_hmac(o_cert, self._settings.cert_hmac_key)
                        cert_oid = batch_cert_to_eid.get((o_type, oh))
                        if not cert_oid:
                            found_o = await tx.find_entity_by_cert_hmac(o_type, oh)
                            if found_o is not None:
                                cert_oid = await resolve_tx_merge_chain(tx, found_o.entity_id)
                        res_explicit_oid = await resolve_tx_merge_chain(tx, o_id)
                        if cert_oid is None or cert_oid != res_explicit_oid:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="Conflicting (obj_entity_id, obj_cert_no) on fact input",
                            )
                    raw_o_ent = await tx.get_entity(o_id) if o_id not in new_entities_by_id else None
                    if raw_o_ent is not None:
                        if raw_o_ent.entity_type in ("PolicyDoc", "Clause") and not await _is_policy_entity_allowed_for_doc(
                            tx, raw_o_ent, None, caller_org=ctx.org_code
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org attachment to non-public PolicyDoc/Clause forbidden",
                                trace_id=ctx.trace_id,
                            )
                        if raw_o_ent.entity_type in ("Company", "Person") and not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, raw_o_ent, ctx.org_code
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org attachment to non-public PROVISIONAL entity forbidden",
                                trace_id=ctx.trace_id,
                            )
                    o_id = await resolve_tx_merge_chain(tx, o_id)
                    res_o_ent = await tx.get_entity(o_id) if o_id not in new_entities_by_id else None
                    if res_o_ent is not None:
                        if res_o_ent.entity_type in ("PolicyDoc", "Clause") and not await _is_policy_entity_allowed_for_doc(
                            tx, res_o_ent, None, caller_org=ctx.org_code
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org attachment to non-public PolicyDoc/Clause forbidden",
                                trace_id=ctx.trace_id,
                            )
                        if res_o_ent.entity_type in ("Company", "Person") and not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, res_o_ent, ctx.org_code
                        ):
                            raise KanonError(
                                code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
                                message="Cross-org attachment to non-public PROVISIONAL entity forbidden",
                                trace_id=ctx.trace_id,
                            )

                    involved_eids.add(s_id)
                    involved_eids.add(o_id)
                    cand_facts.append(
                        CandidateFactInput(
                            subj_entity_id=s_id,
                            obj_entity_id=o_id,
                            rel_type=f_in["rel_type"],
                            rel_sub_type=f_in.get("rel_sub_type") or "",
                            external_biz_key=f_in.get("external_biz_key") or "",
                            rel_props=dict(f_in.get("rel_props") or {}),
                            source_channel=payload.get("source_channel", "STRUCTURED_SYNC"),
                            authority_rank=int(f_in.get("authority_rank", default_rank)),
                            source_chunk_ids=list(f_in.get("source_chunk_ids") or []),
                            verbatim_quote=f_in.get("verbatim_quote"),
                            table_cell_ref=f_in.get("table_cell_ref"),
                            confidence=float(f_in.get("confidence", 1.0)),
                            report_publish_date=date.fromisoformat(f_in["report_publish_date"])
                            if f_in.get("report_publish_date")
                            else None,
                            valid_from=date.fromisoformat(f_in["valid_from"]),
                            valid_to=date.fromisoformat(f_in["valid_to"])
                            if f_in.get("valid_to")
                            else None,
                            base_visibility_tier=f_in.get(
                                "effective_visibility_tier", VisibilityTier.PUBLIC_FULL.value
                            ),
                            base_owner_org_codes=list(f_in.get("owner_org_codes") or []),
                            base_acl_roles=list(f_in.get("effective_acl_roles") or []),
                            submitter_org_code=ctx.org_code,
                        )
                    )

                get_doc_stub_fn = getattr(tx, "get_document_ro", tx.get_document)
                owner_tag = make_entity_owner_org_marker(ctx.org_code)
                for new_eid, new_ent in new_entities_by_id.items():
                    need_owner_tag = False
                    if new_ent.entity_type in ("PolicyDoc", "Clause"):
                        new_dids = extract_policy_doc_ids(new_ent.normalized_aliases)
                        if not new_dids or any(
                            [(await get_doc_stub_fn(did)) is None for did in new_dids]
                        ):
                            need_owner_tag = True
                    elif new_ent.entity_type in ("Company", "Person") and (
                        new_ent.entity_status == EntityStatus.PROVISIONAL.value
                        or not new_ent.cert_no_hmac
                    ):
                        need_owner_tag = True
                    if need_owner_tag and owner_tag not in new_ent.normalized_aliases:
                        updated_al = sorted({*new_ent.normalized_aliases, owner_tag})
                        if new_ent.entity_type in ("PolicyDoc", "Clause"):
                            updated_al = sorted(normalize_policy_doc_id_aliases(updated_al))
                        new_ent.normalized_aliases = updated_al
                        if new_eid in prepared_by_id:
                            prepared_by_id[new_eid].normalized_aliases = list(updated_al)

                # If any existing entity changed `canonical_name`, include endpoints of its other active DB facts
                # in `involved_eids` so we can refresh their Table 8 semantic embeddings safely (#20).
                pre_renamed_facts: dict[str, Any] = {}
                for r_eid in sorted(renamed_eids):
                    for rf in await tx.list_facts_for_entity(r_eid):
                        if rf.valid_to is None and not rf.is_masked:
                            pre_renamed_facts[rf.fact_id] = rf
                            involved_eids.add(rf.subj_entity_id)
                            involved_eids.add(rf.obj_entity_id)

                # Pre-expand `involved_eids` transitively for any PolicyDoc/Clause endpoints and exclusive
                # relation neighbors so dependent peer fact endpoints are locked in the single ascending lock pass.
                involved_eids = await expand_transitive_policy_lock_eids_in_tx(
                    tx, involved_eids, include_exclusive_neighbors=True
                )

                # 3. Insert brand-new entities (`DO NOTHING`) in ascending order, then acquire ascending `FOR UPDATE` locks (#17)
                for new_eid in sorted(new_entities_by_id):
                    await tx.insert_entity_if_absent(new_entities_by_id[new_eid])
                locked_entities = await tx.lock_entities_ascending(sorted(involved_eids))

                # Apply prepared entity updates onto locked rows in ascending `entity_id` order
                for eid in sorted(prepared_by_id):
                    prep = prepared_by_id[eid]
                    le = locked_entities[eid]
                    if (
                        le.cert_no_hmac is not None
                        and prep.cert_no_hmac is not None
                        and prep.cert_no_hmac != le.cert_no_hmac
                    ):
                        raise KanonError(
                            code=ErrorCode.INVALID_ARGUMENT,
                            message=(
                                f"Entity {le.entity_id!r} is already certified with an immutable cert_no"
                            ),
                            trace_id=ctx.trace_id,
                        )
                    le.canonical_name = prep.canonical_name
                    le.cert_no_hmac = prep.cert_no_hmac or le.cert_no_hmac
                    le.cert_no_cipher = prep.cert_no_cipher or le.cert_no_cipher
                    le.cert_no_masked = prep.cert_no_masked or le.cert_no_masked
                    le.risk_status = prep.risk_status
                    if le.entity_type in (EntityType.COMPANY.value, EntityType.PERSON.value):
                        le.entity_status = (
                            EntityStatus.VERIFIED.value
                            if bool(le.cert_no_hmac)
                            else EntityStatus.PROVISIONAL.value
                        )
                    else:
                        le.entity_status = prep.entity_status
                    merged_le_al = sorted(
                        set(le.normalized_aliases) | set(prep.normalized_aliases)
                    )
                    if le.entity_type in ("Company", "Person"):
                        if (
                            le.cert_no_hmac
                            and le.entity_status == EntityStatus.VERIFIED.value
                        ):
                            merged_le_al = [
                                al
                                for al in merged_le_al
                                if not has_internal_alias_prefix(al)
                            ]
                        else:
                            merged_le_al = [
                                al
                                for al in merged_le_al
                                if not has_internal_alias_prefix(al)
                                or al.startswith("OWNER_ORG:")
                            ]
                    elif le.entity_type in ("PolicyDoc", "Clause"):
                        merged_le_al = sorted(normalize_policy_doc_id_aliases(merged_le_al))
                    le.normalized_aliases = merged_le_al
                    le.updated_at = tx_now
                    await tx.upsert_entity(le)

                # 4. Apply bi-temporal segmentation & authority rank rules FIRST so entity visibility reflects new facts
                ver_before_facts = {fid: (f.ver_lsn, f.ver_seq) for fid, f in pre_renamed_facts.items()}
                bitemp_impacted_eids: set[str] = set()
                (
                    upserted_fact_cnt,
                    truncated_fact_cnt,
                    suppressed_cnt,
                    committed_closures,
                ) = await apply_bitemporal_facts_in_tx(
                    tx,
                    op_counter,
                    cand_facts,
                    locked_entities,
                    ontology_rules,
                    tx_now,
                    renamed_entity_ids=renamed_eids,
                    impacted_entity_ids_out=bitemp_impacted_eids,
                )

                # Refresh semantic vectors for active DB facts of renamed entities not already touched in step 4 (#20)
                for fid, old_ver in sorted(ver_before_facts.items()):
                    cur_f = await tx.get_fact(fid)
                    if (
                        cur_f is not None
                        and cur_f.valid_to is None
                        and not cur_f.is_masked
                        and (cur_f.ver_lsn, cur_f.ver_seq) == old_ver
                    ):
                        env_rf = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            cur_f,
                            locked_entities[cur_f.subj_entity_id].canonical_name,
                            locked_entities[cur_f.obj_entity_id].canonical_name,
                            scalar_only_change=False,
                        )
                        await tx.upsert_fact(cur_f)
                        await tx.emit_cdc_event(env_rf)

                _, batch_impacted_pols = await recap_dependent_policy_facts_in_tx(
                    tx,
                    op_counter,
                    locked_entities,
                    bitemp_impacted_eids | set(locked_entities.keys()),
                )

                # 5. Emit entity CDC events with derived visibility (for prepared entities & impacted PROVISIONAL/unindexed-policy endpoints)
                prepared_ids = set(prepared_by_id.keys())
                extra_emit_eids: set[str] = set(batch_impacted_pols - prepared_ids)
                for eid, le in locked_entities.items():
                    if eid in prepared_ids or eid in extra_emit_eids:
                        continue
                    if le.entity_status == EntityStatus.PROVISIONAL.value:
                        extra_emit_eids.add(eid)
                    elif le.entity_type in ("PolicyDoc", "Clause"):
                        before_al = list(le.normalized_aliases)
                        fact_dep = await is_policy_entity_fact_dependent_in_tx(tx, le)
                        if fact_dep or le.normalized_aliases != before_al:
                            extra_emit_eids.add(eid)
                for extra_b_eid in sorted(bitemp_impacted_eids - prepared_ids - extra_emit_eids):
                    extra_b_ent = locked_entities.get(extra_b_eid) or await tx.get_entity(extra_b_eid)
                    if (
                        extra_b_ent is not None
                        and extra_b_ent.entity_status != EntityStatus.MERGED.value
                        and (
                            extra_b_ent.entity_status == EntityStatus.PROVISIONAL.value
                            or (
                                extra_b_ent.entity_type in ("PolicyDoc", "Clause")
                                and await is_policy_entity_fact_dependent_in_tx(tx, extra_b_ent)
                            )
                        )
                    ):
                        extra_emit_eids.add(extra_b_eid)
                emit_eids = sorted(prepared_ids | extra_emit_eids)
                for eid in emit_eids:
                    ent_locked = locked_entities.get(eid) or await tx.get_entity(eid)
                    if ent_locked is None or ent_locked.entity_status == EntityStatus.MERGED.value:
                        continue
                    efacts = await tx.list_facts_for_entity(eid)
                    is_scalar_only_ent = (
                        eid in scalar_only_ent_ids
                        and eid not in renamed_eids
                        and ent_locked.entity_type not in ("PolicyDoc", "Clause")
                    )
                    await emit_entity_cdc_with_backing_doc_in_tx(
                        tx,
                        op_counter,
                        ent_locked,
                        efacts,
                        scalar_only_change=is_scalar_only_ent,
                    )
                    if eid in prepared_ids:
                        upserted_ent_cnt += 1

                await _ensure_tx_lsn_anchor(tx)
                _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
                resp = {
                    "trace_id": ctx.trace_id,
                    "commit_lsn": commit_lsn,
                    "upserted_entity_count": upserted_ent_cnt,
                    "upserted_fact_count": upserted_fact_cnt,
                    "truncated_fact_count": truncated_fact_cnt,
                    "suppressed_to_review_count": suppressed_cnt,
                }
                await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 200, resp)
                return 200, resp

        try:
            status_code, body = await self._idem.execute_idempotent(ctx, _tx_body)
        except Exception:
            await self._breaker.release_override_token(
                ctx.governance_override_token,
                batch_source=batch_source,
                request_sha256=ctx.request_sha256,
                idempotency_key=ctx.idempotency_key,
            )
            raise
        await self._breaker.finalize_override_token(
            ctx.governance_override_token,
            batch_source=batch_source,
            request_sha256=ctx.request_sha256,
            idempotency_key=ctx.idempotency_key,
        )
        await self._breaker.record_committed_closures(batch_source, committed_closures)
        return status_code, body

    async def supersede_document_version(
        self, ctx: WriteRequestContext, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        ontology_rules = await self._relational.list_active_ontology_rules()
        eff_end = date.fromisoformat(payload["effective_end_date"])

        async def _tx_body(idem_date: date) -> tuple[int, dict[str, Any]]:
            tx_now = datetime.now(UTC)
            op_counter = TxOpCounter()
            async with self._relational.transaction() as tx:
                stats = await execute_supersede_in_tx(
                    tx,
                    op_counter,
                    old_doc_id=payload["old_doc_id"],
                    new_doc_id=payload.get("new_doc_id"),
                    effective_end_date=eff_end,
                    ontology_rules=ontology_rules,
                    tx_now=tx_now,
                    caller_org=ctx.org_code,
                )
                await _ensure_tx_lsn_anchor(tx)
                _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
                resp = {
                    "trace_id": ctx.trace_id,
                    "commit_lsn": commit_lsn,
                    **stats,
                }
                await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 200, resp)
                return 200, resp

        return await self._idem.execute_idempotent(ctx, _tx_body)

    async def mask_or_unmask_edges(
        self, ctx: WriteRequestContext, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        async def _tx_body(idem_date: date) -> tuple[int, dict[str, Any]]:
            tx_now = datetime.now(UTC)
            op_counter = TxOpCounter()
            async with self._relational.transaction() as tx:
                updated_ids = await execute_mask_edges_in_tx(
                    tx,
                    op_counter,
                    fact_ids=list(payload["fact_ids"]),
                    is_masked=bool(payload["is_masked"]),
                    tx_now=tx_now,
                    caller_org=ctx.org_code,
                )
                await _ensure_tx_lsn_anchor(tx)
                _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
                resp = {
                    "trace_id": ctx.trace_id,
                    "commit_lsn": commit_lsn,
                    "updated_fact_ids": updated_ids,
                }
                await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 200, resp)
                return 200, resp

        return await self._idem.execute_idempotent(ctx, _tx_body)

    async def merge_or_split_entities(
        self, ctx: WriteRequestContext, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        async def _tx_body(idem_date: date) -> tuple[int, dict[str, Any]]:
            tx_now = datetime.now(UTC)
            op_counter = TxOpCounter()
            async with self._relational.transaction() as tx:
                res = await execute_entity_merge_or_split_in_tx(
                    tx,
                    op_counter,
                    action_type=payload["action_type"],
                    source_entity_id=payload["source_entity_id"],
                    target_entity_id=payload.get("target_entity_id"),
                    parent_merge_id=payload.get("parent_merge_id"),
                    operator_id=payload["operator_id"],
                    reason=payload["reason"],
                    tx_now=tx_now,
                    caller_org=ctx.org_code,
                )
                await _ensure_tx_lsn_anchor(tx)
                _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
                resp = {
                    "trace_id": ctx.trace_id,
                    "lineage_id": res["lineage_id"],
                    "commit_lsn": commit_lsn,
                    "affected_fact_count": res["affected_fact_count"],
                    "compressed_redirect_count": res["compressed_redirect_count"],
                }
                await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 200, resp)
                return 200, resp

        return await self._idem.execute_idempotent(ctx, _tx_body)

    async def decide_review_ticket(
        self, ctx: WriteRequestContext, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        ontology_rules = await self._relational.list_active_ontology_rules()
        raw_decision = payload.get("decision")
        mod_cand = payload.get("modified_candidate")
        if raw_decision is not None:
            approve_bool = raw_decision in ("APPROVED", "MODIFIED")
            decision_label = str(raw_decision)
        else:
            approve_bool = bool(payload.get("approve"))
            decision_label = (
                ("MODIFIED" if mod_cand else "APPROVED") if approve_bool else "REJECTED"
            )

        async def _tx_body(idem_date: date) -> tuple[int, dict[str, Any]]:
            tx_now = datetime.now(UTC)
            op_counter = TxOpCounter()
            async with self._relational.transaction() as tx:
                status = await execute_review_decision_in_tx(
                    tx,
                    op_counter,
                    review_id=int(payload["review_id"]),
                    approve=approve_bool,
                    ontology_rules=ontology_rules,
                    tx_now=tx_now,
                    modified_candidate=mod_cand if approve_bool else None,
                    caller_org=ctx.org_code,
                    cert_hmac_key=self._settings.cert_hmac_key,
                    cert_aes_key=self._settings.cert_aes_key,
                    kms_key_version=self._settings.kms_cert_key_version,
                )
                await _ensure_tx_lsn_anchor(tx)
                _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
                resp = {
                    "trace_id": ctx.trace_id,
                    "review_id": int(payload["review_id"]),
                    "status": status.value,
                    "review_status": decision_label if approve_bool else status.value,
                    "commit_lsn": commit_lsn,
                }
                await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 200, resp)
                return 200, resp

        return await self._idem.execute_idempotent(ctx, _tx_body)

    async def commit_internal_ingestion_batch(
        self, batch: InternalIngestionCommitBatch
    ) -> str:
        """Internal callback from MOD-1B saving chunks, deactivating stale chunks, and writing disambiguated facts."""
        max_attempts = 3
        for attempt in range(max_attempts):
            work_batch = copy.deepcopy(batch)
            try:
                commit_lsn = await self._commit_internal_ingestion_batch_once(work_batch)
                if (
                    batch.completed_step_journal is not None
                    and work_batch.completed_step_journal is not None
                ):
                    batch.completed_step_journal.artifact_payload = (
                        work_batch.completed_step_journal.artifact_payload
                    )
                return commit_lsn
            except Exception as exc:
                if attempt + 1 < max_attempts and is_retryable_active_cert_conflict(exc):
                    continue
                raise
        raise RuntimeError("Unreachable internal batch retry exit")

    async def _commit_internal_ingestion_batch_once(
        self, batch: InternalIngestionCommitBatch
    ) -> str:
        ontology_rules = await self._relational.list_active_ontology_rules()
        tx_now = datetime.now(UTC)
        op_counter = TxOpCounter()

        async with self._relational.transaction() as tx:
            doc = await tx.get_document(batch.doc_id)
            if doc is None:
                raise KanonError(
                    code=ErrorCode.RESOURCE_NOT_FOUND,
                    message=f"Document {batch.doc_id} missing during MOD-1B commit",
                )
            if batch.min_page_ocr is not None:
                doc.ocr_confidence = batch.min_page_ocr

            # Pre-scan stale/retained chunks, existing policy/clause entities of `batch.doc_id`,
            # and incoming policy-endpoint facts BEFORE locking entities in ascending order.
            dead_chunks: list[ChunkRecord] = []
            dead_cids: list[str] = []
            orphan_candidates: list[Any] = []
            if batch.chunks:
                new_cids = {c.chunk_id for c in batch.chunks}
                old_active = await tx.list_chunks_by_doc(batch.doc_id, active_only=True)
                dead_chunks = [old_c for old_c in old_active if old_c.chunk_id not in new_cids]
                dead_cids = [old_c.chunk_id for old_c in dead_chunks]
                old_active_cids = [old_c.chunk_id for old_c in old_active]
                if old_active_cids:
                    orphan_candidates = await tx.list_active_facts_referencing_chunks(
                        old_active_cids
                    )

            doc_ent_id = make_entity_id(EntityType.POLICY_DOC.value, doc_id=batch.doc_id)
            existing_doc_pol_ents = await _find_policy_entities_for_doc_in_tx(tx, batch.doc_id)
            direct_doc_ent = await tx.get_entity(doc_ent_id)
            existing_doc_policy_eids: set[str] = set()
            for e_pol in existing_doc_pol_ents:
                if e_pol.entity_type not in (
                    EntityType.POLICY_DOC.value,
                    EntityType.CLAUSE.value,
                ):
                    continue
                res_epol_id = await resolve_tx_merge_chain(tx, e_pol.entity_id)
                res_epol = (
                    e_pol
                    if res_epol_id == e_pol.entity_id
                    else await tx.get_entity(res_epol_id)
                )
                if (
                    (res_epol is None or res_epol.entity_type == e_pol.entity_type)
                    and await _is_policy_entity_allowed_for_doc(
                        tx, e_pol, doc, caller_org=doc.org_code, for_doc_ownership=True
                    )
                    and (
                        res_epol is None
                        or await _is_policy_entity_allowed_for_doc(
                            tx, res_epol, doc, caller_org=doc.org_code, for_doc_ownership=True
                        )
                    )
                ):
                    existing_doc_policy_eids.add(res_epol_id)
            if (
                direct_doc_ent is not None
                and direct_doc_ent.entity_type == EntityType.POLICY_DOC.value
            ):
                res_dd_id = await resolve_tx_merge_chain(tx, doc_ent_id)
                res_dd = (
                    direct_doc_ent
                    if res_dd_id == doc_ent_id
                    else await tx.get_entity(res_dd_id)
                )
                if (
                    (res_dd is None or res_dd.entity_type == EntityType.POLICY_DOC.value)
                    and await _is_policy_entity_allowed_for_doc(
                        tx, direct_doc_ent, doc, caller_org=doc.org_code, for_doc_ownership=True
                    )
                    and (
                        res_dd is None
                        or await _is_policy_entity_allowed_for_doc(
                            tx, res_dd, doc, caller_org=doc.org_code, for_doc_ownership=True
                        )
                    )
                ):
                    existing_doc_policy_eids.add(res_dd_id)

            policy_ep_facts: dict[str, Any] = {}
            for peid in sorted(existing_doc_policy_eids):
                for pf in await tx.list_facts_for_entity(peid):
                    if not pf.is_masked:
                        policy_ep_facts[pf.fact_id] = pf

            doc_vis = (doc.visibility_tier, [doc.org_code], list(doc.acl_roles))
            involved_eids: set[str] = (
                {f.subj_entity_id for f in orphan_candidates}
                | {f.obj_entity_id for f in orphan_candidates}
                | existing_doc_policy_eids
                | {f.subj_entity_id for f in policy_ep_facts.values()}
                | {f.obj_entity_id for f in policy_ep_facts.values()}
            )
            pending_new_batch_ents: dict[str, EntityRecord] = {}
            batch_ents_by_id: dict[str, EntityRecord] = {}
            batch_entity_remap: dict[str, str] = {}
            batch_cert_hmac_to_eid: dict[tuple[str, str], str] = {}
            effective_batch_ent_ids: list[str] = []
            for ent in batch.entities:
                if ent.entity_type in ("PolicyDoc", "Clause"):
                    ent.normalized_aliases = normalize_policy_doc_id_aliases(
                        ent.normalized_aliases
                    )
                if ent.entity_type in ("Company", "Person") and ent.cert_no_hmac is not None:
                    in_batch_cert_eid = batch_cert_hmac_to_eid.get(
                        (ent.entity_type, ent.cert_no_hmac)
                    )
                    if in_batch_cert_eid is not None:
                        if ent.entity_id != in_batch_cert_eid:
                            batch_entity_remap[ent.entity_id] = in_batch_cert_eid
                        if in_batch_cert_eid in batch_ents_by_id:
                            cur_b_ent = batch_ents_by_id[in_batch_cert_eid]
                            extra_b_al = [
                                a
                                for a in ent.normalized_aliases
                                if not has_internal_alias_prefix(a)
                            ]
                            if (
                                ent.canonical_name
                                and ent.canonical_name != cur_b_ent.canonical_name
                                and not has_internal_alias_prefix(ent.canonical_name)
                            ):
                                extra_b_al.append(ent.canonical_name)
                            cur_b_ent.normalized_aliases = sorted(
                                {*cur_b_ent.normalized_aliases, *extra_b_al}
                            )
                        involved_eids.add(in_batch_cert_eid)
                        continue

                    found_cert = await tx.find_entity_by_cert_hmac(
                        ent.entity_type, ent.cert_no_hmac
                    )
                    if found_cert is not None:
                        real_eid = await resolve_tx_merge_chain(tx, found_cert.entity_id)
                        real_ent = (
                            found_cert
                            if real_eid == found_cert.entity_id
                            else await tx.get_entity(real_eid)
                        )
                        if real_ent is not None and not await is_provisional_entity_allowed_for_org_in_tx(
                            tx, real_ent, doc.org_code
                        ):
                            iso_c_eid = make_entity_id(ent.entity_type)
                            while (
                                iso_c_eid in pending_new_batch_ents
                                or await tx.get_entity(iso_c_eid) is not None
                            ):
                                iso_c_eid = make_entity_id(ent.entity_type)
                            iso_c_ent = EntityRecord(
                                entity_id=iso_c_eid,
                                entity_type=ent.entity_type,
                                canonical_name=ent.canonical_name,
                                normalized_aliases=[
                                    *[
                                        a
                                        for a in ent.normalized_aliases
                                        if not has_internal_alias_prefix(a)
                                    ],
                                    make_entity_owner_org_marker(doc.org_code),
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
                            batch_entity_remap[ent.entity_id] = iso_c_eid
                            pending_new_batch_ents[iso_c_eid] = iso_c_ent
                            batch_ents_by_id[iso_c_eid] = iso_c_ent
                            involved_eids.add(iso_c_eid)
                            effective_batch_ent_ids.append(iso_c_eid)
                            continue
                        batch_cert_hmac_to_eid[(ent.entity_type, ent.cert_no_hmac)] = real_eid
                        if ent.entity_id != real_eid:
                            batch_entity_remap[ent.entity_id] = real_eid
                        base_real = batch_ents_by_id.get(real_eid) or real_ent
                        if base_real is not None:
                            extra_pub_al = [
                                a
                                for a in ent.normalized_aliases
                                if not has_internal_alias_prefix(a)
                            ]
                            if (
                                ent.canonical_name
                                and ent.canonical_name != base_real.canonical_name
                                and not has_internal_alias_prefix(ent.canonical_name)
                            ):
                                extra_pub_al.append(ent.canonical_name)
                            merged_ver_al = sorted(
                                {
                                    *(
                                        a
                                        for a in base_real.normalized_aliases
                                        if not has_internal_alias_prefix(a)
                                    ),
                                    *extra_pub_al,
                                }
                            )
                            remapped_real = copy.deepcopy(base_real)
                            remapped_real.normalized_aliases = merged_ver_al
                            batch_ents_by_id[real_eid] = remapped_real
                        else:
                            batch_ents_by_id[real_eid] = ent
                        involved_eids.add(real_eid)
                        effective_batch_ent_ids.append(real_eid)
                        continue

                    existing_cert_slot = await tx.get_entity(ent.entity_id)
                    target_ver_eid = ent.entity_id
                    if (
                        existing_cert_slot is not None
                        or target_ver_eid in pending_new_batch_ents
                        or target_ver_eid.startswith("ent_prov_")
                    ):
                        target_ver_eid = f"ent_{uuid7_hex()}"
                        while (
                            target_ver_eid in pending_new_batch_ents
                            or await tx.get_entity(target_ver_eid) is not None
                        ):
                            target_ver_eid = f"ent_{uuid7_hex()}"
                        batch_entity_remap[ent.entity_id] = target_ver_eid
                    clean_ver_aliases = [
                        al
                        for al in ent.normalized_aliases
                        if not has_internal_alias_prefix(al)
                    ]
                    ver_ent = EntityRecord(
                        entity_id=target_ver_eid,
                        entity_type=ent.entity_type,
                        canonical_name=ent.canonical_name,
                        normalized_aliases=clean_ver_aliases,
                        cert_no_hmac=ent.cert_no_hmac,
                        cert_no_cipher=ent.cert_no_cipher,
                        cert_no_masked=ent.cert_no_masked,
                        risk_status=ent.risk_status or "正常",
                        entity_status=EntityStatus.VERIFIED.value,
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=ent.created_at or tx_now,
                        updated_at=tx_now,
                    )
                    batch_cert_hmac_to_eid[
                        (ent.entity_type, ent.cert_no_hmac)
                    ] = target_ver_eid
                    pending_new_batch_ents[target_ver_eid] = ver_ent
                    batch_ents_by_id[target_ver_eid] = ver_ent
                    involved_eids.add(target_ver_eid)
                    effective_batch_ent_ids.append(target_ver_eid)
                    continue

                existing_e = pending_new_batch_ents.get(
                    ent.entity_id
                ) or await tx.get_entity(ent.entity_id)
                if existing_e is None:
                    pending_new_batch_ents[ent.entity_id] = ent
                    batch_ents_by_id[ent.entity_id] = ent
                    involved_eids.add(ent.entity_id)
                    effective_batch_ent_ids.append(ent.entity_id)
                    continue

                res_be_id = await resolve_tx_merge_chain(tx, existing_e.entity_id)
                res_be = (
                    existing_e
                    if res_be_id == existing_e.entity_id
                    else await tx.get_entity(res_be_id)
                )
                if existing_e.entity_type in ("PolicyDoc", "Clause") or ent.entity_type in (
                    "PolicyDoc",
                    "Clause",
                ):
                    ent_dids_b = extract_policy_doc_ids(ent.normalized_aliases)
                    is_own_doc_ent = (
                        ent.entity_id == doc_ent_id
                        or batch.doc_id in ent_dids_b
                    )
                    req_raw_doc_ownership = is_own_doc_ent or (
                        existing_e.entity_status != EntityStatus.MERGED.value
                        and any(did.startswith(("ext_", "prov_")) for did in ent_dids_b)
                    )
                    allowed_be = (
                        existing_e.entity_type == ent.entity_type
                        and (res_be is None or res_be.entity_type == ent.entity_type)
                        and await _is_policy_entity_allowed_for_doc(
                            tx,
                            existing_e,
                            doc,
                            caller_org=doc.org_code,
                            for_doc_ownership=req_raw_doc_ownership,
                        )
                        and (
                            res_be is None
                            or await _is_policy_entity_allowed_for_doc(
                                tx,
                                res_be,
                                doc,
                                caller_org=doc.org_code,
                                for_doc_ownership=is_own_doc_ent,
                            )
                        )
                    )
                    if not allowed_be:
                        iso_etype_b = (
                            EntityType.CLAUSE.value
                            if ent.entity_type == EntityType.CLAUSE.value
                            else EntityType.POLICY_DOC.value
                        )
                        safe_b_name = (
                            ent.canonical_name
                            if is_own_doc_ent
                            else (
                                "内部条款"
                                if iso_etype_b == EntityType.CLAUSE.value
                                else "内部制度"
                            )
                        )
                        cls_b_spath = (
                            next(
                                (
                                    a.split(":", 2)[2]
                                    for a in ent.normalized_aliases
                                    if a.startswith(f"CLAUSE:{batch.doc_id}:")
                                    and len(a.split(":", 2)) == 3
                                ),
                                (
                                    ent.canonical_name[len(doc.doc_title) :].strip()
                                    if (
                                        is_own_doc_ent
                                        and doc.doc_title
                                        and ent.canonical_name.startswith(doc.doc_title)
                                    )
                                    else safe_b_name
                                ),
                            )
                            or safe_b_name
                        )
                        while True:
                            iso_b_key = f"ext_{doc.org_code}_{batch.doc_id}_{secrets.token_hex(4)}"
                            if iso_etype_b == EntityType.CLAUSE.value:
                                iso_b_eid = make_entity_id(
                                    EntityType.CLAUSE.value,
                                    doc_id=iso_b_key,
                                    section_path=cls_b_spath,
                                )
                            else:
                                iso_b_eid = make_entity_id(
                                    EntityType.POLICY_DOC.value, doc_id=iso_b_key
                                )
                            if (
                                iso_b_eid not in pending_new_batch_ents
                                and await tx.get_entity(iso_b_eid) is None
                            ):
                                break
                        eff_b_did = batch.doc_id if is_own_doc_ent else iso_b_key
                        if iso_etype_b == EntityType.CLAUSE.value:
                            iso_b_al = normalize_policy_doc_id_aliases(
                                [
                                    f"DOC_ID:{eff_b_did}",
                                    f"CLAUSE:{eff_b_did}:{cls_b_spath}",
                                    make_entity_owner_org_marker(doc.org_code),
                                    *(
                                        a
                                        for a in ent.normalized_aliases
                                        if a.startswith("CHUNK_ID:")
                                    ),
                                ]
                            )
                        else:
                            iso_b_al = [
                                f"DOC_ID:{eff_b_did}",
                                make_entity_owner_org_marker(doc.org_code),
                                *(
                                    [doc.doc_no]
                                    if (
                                        is_own_doc_ent
                                        and doc.doc_no
                                        and not has_internal_alias_prefix(doc.doc_no)
                                    )
                                    else []
                                ),
                            ]
                        iso_b_ent = EntityRecord(
                            entity_id=iso_b_eid,
                            entity_type=iso_etype_b,
                            canonical_name=safe_b_name,
                            normalized_aliases=iso_b_al,
                            cert_no_hmac=None,
                            cert_no_cipher=None,
                            cert_no_masked=None,
                            risk_status="正常",
                            entity_status=(
                                EntityStatus.VERIFIED.value
                                if is_own_doc_ent
                                else EntityStatus.PROVISIONAL.value
                            ),
                            merged_into_id=None,
                            ver_tli=1,
                            ver_lsn="0/1",
                            ver_seq=1,
                            created_at=tx_now,
                            updated_at=tx_now,
                        )
                        batch_entity_remap[ent.entity_id] = iso_b_eid
                        pending_new_batch_ents[iso_b_eid] = iso_b_ent
                        batch_ents_by_id[iso_b_eid] = iso_b_ent
                        involved_eids.add(iso_b_eid)
                        effective_batch_ent_ids.append(iso_b_eid)
                        if is_own_doc_ent:
                            existing_doc_policy_eids.add(iso_b_eid)
                        continue
                    if (
                        existing_e.entity_status == EntityStatus.MERGED.value
                        and res_be is not None
                        and res_be_id != ent.entity_id
                    ):
                        batch_entity_remap[ent.entity_id] = res_be_id
                        res_be_owned_by_doc_org = is_own_doc_ent or await _is_policy_entity_allowed_for_doc(
                            tx,
                            res_be,
                            doc,
                            caller_org=doc.org_code,
                            for_doc_ownership=True,
                        )
                        if res_be_owned_by_doc_org:
                            merged_tgt_al = list(res_be.normalized_aliases)
                            tgt_has_owner = bool(extract_entity_owner_orgs(merged_tgt_al))
                            for al in (
                                *(
                                    []
                                    if has_internal_alias_prefix(ent.canonical_name)
                                    else [ent.canonical_name]
                                ),
                                *ent.normalized_aliases,
                            ):
                                if has_internal_alias_prefix(al):
                                    if not al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES):
                                        continue
                                    if al.startswith("UNINDEXED_POL:"):
                                        continue
                                    if al.startswith("OWNER_ORG:") and (
                                        tgt_has_owner
                                        or al != make_entity_owner_org_marker(doc.org_code)
                                    ):
                                        continue
                                if al and al != res_be.canonical_name and al not in merged_tgt_al:
                                    merged_tgt_al.append(al)
                            res_be.normalized_aliases = normalize_policy_doc_id_aliases(
                                merged_tgt_al
                            )
                            batch_ents_by_id[res_be_id] = res_be
                            effective_batch_ent_ids.append(res_be_id)
                        involved_eids.add(res_be_id)
                        if is_own_doc_ent and res_be_id not in existing_doc_policy_eids:
                            existing_doc_policy_eids.add(res_be_id)
                            for pf in await tx.list_facts_for_entity(res_be_id):
                                if not pf.is_masked:
                                    policy_ep_facts[pf.fact_id] = pf
                                    involved_eids.add(pf.subj_entity_id)
                                    involved_eids.add(pf.obj_entity_id)
                        continue
                    if is_own_doc_ent and ent.entity_id not in existing_doc_policy_eids:
                        existing_doc_policy_eids.add(ent.entity_id)
                        for pf in await tx.list_facts_for_entity(ent.entity_id):
                            if not pf.is_masked:
                                policy_ep_facts[pf.fact_id] = pf
                                involved_eids.add(pf.subj_entity_id)
                                involved_eids.add(pf.obj_entity_id)
                elif existing_e.entity_type in ("Company", "Person") or ent.entity_type in (
                    "Company",
                    "Person",
                ):
                    in_prov_owners = extract_entity_owner_orgs(ent.normalized_aliases)
                    ex_prov_owners = extract_entity_owner_orgs(existing_e.normalized_aliases)
                    res_prov_owners = (
                        extract_entity_owner_orgs(res_be.normalized_aliases)
                        if res_be is not None
                        else []
                    )
                    has_foreign_prov_owner = bool(in_prov_owners) and (
                        (
                            bool(ex_prov_owners)
                            and any(o != doc.org_code for o in ex_prov_owners)
                        )
                        or (
                            bool(res_prov_owners)
                            and any(o != doc.org_code for o in res_prov_owners)
                        )
                    )
                    allowed_prov_be = (
                        existing_e.entity_type == ent.entity_type
                        and (res_be is None or res_be.entity_type == ent.entity_type)
                        and not has_foreign_prov_owner
                        and await is_provisional_entity_allowed_for_org_in_tx(
                            tx, existing_e, doc.org_code
                        )
                        and (
                            res_be is None
                            or await is_provisional_entity_allowed_for_org_in_tx(
                                tx, res_be, doc.org_code
                            )
                        )
                    )
                    if not allowed_prov_be:
                        iso_p_type = (
                            EntityType.PERSON.value
                            if ent.entity_type == EntityType.PERSON.value
                            else EntityType.COMPANY.value
                        )
                        iso_p_eid = make_entity_id(iso_p_type)
                        while (
                            iso_p_eid in pending_new_batch_ents
                            or await tx.get_entity(iso_p_eid) is not None
                        ):
                            iso_p_eid = make_entity_id(iso_p_type)
                        iso_p_ent = EntityRecord(
                            entity_id=iso_p_eid,
                            entity_type=iso_p_type,
                            canonical_name=ent.canonical_name,
                            normalized_aliases=[
                                *[
                                    a
                                    for a in ent.normalized_aliases
                                    if not has_internal_alias_prefix(a)
                                ],
                                make_entity_owner_org_marker(doc.org_code),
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
                        batch_entity_remap[ent.entity_id] = iso_p_eid
                        pending_new_batch_ents[iso_p_eid] = iso_p_ent
                        batch_ents_by_id[iso_p_eid] = iso_p_ent
                        involved_eids.add(iso_p_eid)
                        effective_batch_ent_ids.append(iso_p_eid)
                        continue

                batch_ents_by_id[ent.entity_id] = ent
                involved_eids.add(ent.entity_id)
                effective_batch_ent_ids.append(ent.entity_id)

            filtered_batch_facts: list[CandidateFactInput] = []
            fact_policy_mismatch_remap: dict[tuple[str, str], str] = {}
            for cf in batch.facts:
                if not cf.submitter_org_code:
                    cf.submitter_org_code = doc.org_code
                for attr in ("subj_entity_id", "obj_entity_id"):
                    raw_cf_ep = getattr(cf, attr)
                    orig_ep = batch_entity_remap.get(raw_cf_ep, raw_cf_ep)
                    raw_orig_ent = (
                        await tx.get_entity(orig_ep)
                        if orig_ep not in pending_new_batch_ents
                        else None
                    )
                    resolved_ep = await resolve_tx_merge_chain(tx, orig_ep)
                    if resolved_ep not in existing_doc_policy_eids:
                        ep_ent = await tx.get_entity(resolved_ep)
                        rule_cf = ontology_rules.get(cf.rel_type)
                        allowed_ep_types = (
                            (
                                rule_cf.allowed_subj_types
                                if attr == "subj_entity_id"
                                else rule_cf.allowed_obj_types
                            )
                            if rule_cf is not None
                            else []
                        )
                        expects_policy_ep = bool(allowed_ep_types) and set(
                            allowed_ep_types
                        ) <= {
                            EntityType.POLICY_DOC.value,
                            EntityType.CLAUSE.value,
                        }
                        policy_type_mismatch = (
                            expects_policy_ep
                            and ep_ent is not None
                            and ep_ent.entity_type not in allowed_ep_types
                        )
                        orig_disallowed = (
                            raw_orig_ent is not None
                            and raw_orig_ent.entity_type in ("PolicyDoc", "Clause")
                            and orig_ep not in existing_doc_policy_eids
                            and not await _is_policy_entity_allowed_for_doc(
                                tx, raw_orig_ent, doc, caller_org=doc.org_code
                            )
                        )
                        res_disallowed = policy_type_mismatch or (
                            ep_ent is not None
                            and ep_ent.entity_type in ("PolicyDoc", "Clause")
                            and resolved_ep not in pending_new_batch_ents
                            and not await _is_policy_entity_allowed_for_doc(
                                tx, ep_ent, doc, caller_org=doc.org_code
                            )
                        )
                        if (orig_disallowed or res_disallowed) and ep_ent is not None:
                            iso_etype = (
                                EntityType.CLAUSE.value
                                if (
                                    ep_ent.entity_type == EntityType.CLAUSE.value
                                    or (
                                        policy_type_mismatch
                                        and (
                                            allowed_ep_types == [EntityType.CLAUSE.value]
                                            or orig_ep.startswith("ent_cls_")
                                        )
                                    )
                                )
                                else EntityType.POLICY_DOC.value
                            )
                            if not policy_type_mismatch and orig_ep in batch_entity_remap:
                                resolved_ep = batch_entity_remap[orig_ep]
                            elif (
                                policy_type_mismatch
                                and (orig_ep, iso_etype) in fact_policy_mismatch_remap
                            ):
                                resolved_ep = fact_policy_mismatch_remap[(orig_ep, iso_etype)]
                            else:
                                safe_iso_name = (
                                    raw_orig_ent.canonical_name
                                    if (
                                        raw_orig_ent is not None
                                        and not orig_disallowed
                                        and not policy_type_mismatch
                                        and raw_orig_ent.entity_type == iso_etype
                                    )
                                    else (
                                        "内部条款"
                                        if iso_etype == EntityType.CLAUSE.value
                                        else "内部制度"
                                    )
                                )
                                while True:
                                    iso_key = f"ext_{doc.org_code}_{safe_iso_name}_{secrets.token_hex(4)}"
                                    if iso_etype == EntityType.CLAUSE.value:
                                        iso_eid = make_entity_id(
                                            EntityType.CLAUSE.value,
                                            doc_id=iso_key,
                                            section_path=safe_iso_name,
                                        )
                                        iso_aliases = [
                                            f"DOC_ID:{iso_key}",
                                            f"CLAUSE:{iso_key}:{safe_iso_name}",
                                            make_entity_owner_org_marker(doc.org_code),
                                        ]
                                    else:
                                        iso_eid = make_entity_id(
                                            EntityType.POLICY_DOC.value, doc_id=iso_key
                                        )
                                        iso_aliases = [
                                            f"DOC_ID:{iso_key}",
                                            make_entity_owner_org_marker(doc.org_code),
                                        ]
                                    if (
                                        iso_eid not in pending_new_batch_ents
                                        and (await tx.get_entity(iso_eid)) is None
                                    ):
                                        break
                                iso_ent = EntityRecord(
                                    entity_id=iso_eid,
                                    entity_type=iso_etype,
                                    canonical_name=safe_iso_name,
                                    normalized_aliases=iso_aliases,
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
                                if policy_type_mismatch:
                                    fact_policy_mismatch_remap[(orig_ep, iso_etype)] = iso_eid
                                else:
                                    batch_entity_remap[orig_ep] = iso_eid
                                    batch_entity_remap[raw_cf_ep] = iso_eid
                                pending_new_batch_ents[iso_eid] = iso_ent
                                batch_ents_by_id[iso_eid] = iso_ent
                                effective_batch_ent_ids.append(iso_eid)
                                resolved_ep = iso_eid
                        else:
                            orig_prov_disallowed = (
                                raw_orig_ent is not None
                                and raw_orig_ent.entity_type in ("Company", "Person")
                                and not await is_provisional_entity_allowed_for_org_in_tx(
                                    tx, raw_orig_ent, doc.org_code
                                )
                            )
                            res_prov_disallowed = (
                                ep_ent is not None
                                and ep_ent.entity_type in ("Company", "Person")
                                and resolved_ep not in pending_new_batch_ents
                                and not await is_provisional_entity_allowed_for_org_in_tx(
                                    tx, ep_ent, doc.org_code
                                )
                            )
                            if (orig_prov_disallowed or res_prov_disallowed) and ep_ent is not None:
                                iso_p_type = (
                                    EntityType.PERSON.value
                                    if ep_ent.entity_type == EntityType.PERSON.value
                                    else EntityType.COMPANY.value
                                )
                                safe_p_name = (
                                    raw_orig_ent.canonical_name
                                    if (raw_orig_ent is not None and not orig_prov_disallowed)
                                    else (
                                        "未认证自然人"
                                        if iso_p_type == EntityType.PERSON.value
                                        else "未认证企业"
                                    )
                                )
                                iso_p_eid = make_entity_id(iso_p_type)
                                while (
                                    iso_p_eid in pending_new_batch_ents
                                    or await tx.get_entity(iso_p_eid) is not None
                                ):
                                    iso_p_eid = make_entity_id(iso_p_type)
                                iso_p_ent = EntityRecord(
                                    entity_id=iso_p_eid,
                                    entity_type=iso_p_type,
                                    canonical_name=safe_p_name,
                                    normalized_aliases=[
                                        make_entity_owner_org_marker(doc.org_code)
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
                                batch_entity_remap[orig_ep] = iso_p_eid
                                batch_entity_remap[raw_cf_ep] = iso_p_eid
                                pending_new_batch_ents[iso_p_eid] = iso_p_ent
                                batch_ents_by_id[iso_p_eid] = iso_p_ent
                                effective_batch_ent_ids.append(iso_p_eid)
                                resolved_ep = iso_p_eid
                    setattr(cf, attr, resolved_ep)
                    involved_eids.add(resolved_ep)
                if cf.subj_entity_id != cf.obj_entity_id or cf.rel_type not in (
                    "REFERS_TO",
                    "SUPPLEMENTS",
                ):
                    filtered_batch_facts.append(cf)
            batch.facts = filtered_batch_facts

            involved_eids = await expand_transitive_policy_lock_eids_in_tx(
                tx, involved_eids, include_exclusive_neighbors=True
            )

            for new_eid in sorted(pending_new_batch_ents):
                await tx.insert_entity_if_absent(pending_new_batch_ents[new_eid])
            locked_ents = await tx.lock_entities_ascending(sorted(involved_eids))

            prev_doc_ent_cname = ""
            if (
                doc_ent_id in locked_ents
                and doc_ent_id in existing_doc_policy_eids
                and locked_ents[doc_ent_id].entity_type == EntityType.POLICY_DOC.value
            ):
                prev_doc_ent_cname = locked_ents[doc_ent_id].canonical_name
            else:
                for ex_peid in sorted(existing_doc_policy_eids):
                    if (
                        ex_peid in locked_ents
                        and locked_ents[ex_peid].entity_type == EntityType.POLICY_DOC.value
                    ):
                        prev_doc_ent_cname = locked_ents[ex_peid].canonical_name
                        break
            for eid in sorted(batch_ents_by_id):
                incoming = batch_ents_by_id[eid]
                le = locked_ents[eid]
                if le.entity_status == EntityStatus.MERGED.value:
                    continue
                le_dids = extract_policy_doc_ids(le.normalized_aliases)
                is_foreign_policy = (
                    eid not in pending_new_batch_ents
                    and le.entity_type in ("PolicyDoc", "Clause")
                    and batch.doc_id not in le_dids
                    and eid not in existing_doc_policy_eids
                    and (
                        any(not did.startswith(("ext_", "prov_")) for did in le_dids)
                        or not await _is_policy_entity_allowed_for_doc(
                            tx,
                            le,
                            doc,
                            caller_org=doc.org_code,
                            for_doc_ownership=True,
                        )
                    )
                )
                le_prov_owners = (
                    extract_entity_owner_orgs(le.normalized_aliases)
                    if le.entity_type in ("Company", "Person")
                    else []
                )
                is_foreign_prov = (
                    eid not in pending_new_batch_ents
                    and le.entity_type in ("Company", "Person")
                    and (
                        le.entity_status == EntityStatus.PROVISIONAL.value
                        or not le.cert_no_hmac
                    )
                    and bool(le_prov_owners)
                    and any(o != doc.org_code for o in le_prov_owners)
                )
                if not is_foreign_policy and not is_foreign_prov:
                    le.canonical_name = incoming.canonical_name
                    merged_b_al = sorted(
                        set(le.normalized_aliases) | set(incoming.normalized_aliases)
                    )
                    if le.entity_type in ("PolicyDoc", "Clause"):
                        merged_b_al = sorted(normalize_policy_doc_id_aliases(merged_b_al))
                    elif (
                        le.entity_type in ("Company", "Person")
                        and le.cert_no_hmac
                        and le.entity_status == EntityStatus.VERIFIED.value
                    ):
                        merged_b_al = [
                            al for al in merged_b_al if not has_internal_alias_prefix(al)
                        ]
                    le.normalized_aliases = merged_b_al
                    le.updated_at = tx_now
                    await tx.upsert_entity(le)

            # Keep `DOC_ID:{batch.doc_id}` & updated doc_title prefix on any prior-version PolicyDoc/Clause entities
            for stale_peid in sorted(existing_doc_policy_eids - set(batch_ents_by_id.keys())):
                if stale_peid not in locked_ents:
                    continue
                sle = locked_ents[stale_peid]
                if (
                    sle.entity_status == EntityStatus.MERGED.value
                    or sle.entity_type
                    not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                ):
                    continue
                if sle.entity_type == EntityType.POLICY_DOC.value and (
                    stale_peid == doc_ent_id
                    or (
                        extract_policy_doc_ids(sle.normalized_aliases) == [batch.doc_id]
                        and not parse_unindexed_policy_marker_specs(sle.normalized_aliases)
                    )
                ):
                    sle.canonical_name = doc.doc_title
                    s_stale_own = (
                        {prev_doc_ent_cname}
                        if prev_doc_ent_cname and prev_doc_ent_cname != doc.doc_title
                        else set()
                    )
                    s_aliases = [
                        a
                        for a in sle.normalized_aliases
                        if a not in s_stale_own
                        and not a.startswith(f"UNINDEXED_POL:{doc_ent_id}")
                    ]
                    if f"DOC_ID:{batch.doc_id}" not in s_aliases:
                        s_aliases.insert(0, f"DOC_ID:{batch.doc_id}")
                    if doc.doc_no and doc.doc_no not in s_aliases:
                        s_aliases.append(doc.doc_no)
                    sle.normalized_aliases = s_aliases
                    sle.updated_at = tx_now
                    await tx.upsert_entity(sle)
                elif (
                    sle.entity_type == EntityType.CLAUSE.value
                    and prev_doc_ent_cname
                    and sle.canonical_name.startswith(prev_doc_ent_cname)
                ):
                    sfx = sle.canonical_name[len(prev_doc_ent_cname) :].strip()
                    sle.canonical_name = f"{doc.doc_title} {sfx}".strip() if sfx else doc.doc_title
                    sle.updated_at = tx_now
                    await tx.upsert_entity(sle)

            ver_before_ep_facts = {
                fid: (pf.ver_lsn, pf.ver_seq) for fid, pf in policy_ep_facts.items()
            }

            # 1. If chunks provided (Stage 2 CHUNK_SAVE), deactivate superseded chunks on re-upload (SPEC-003 §2.2.3)
            if batch.chunks:
                for old_c in dead_chunks:
                    old_c.is_active = False
                    env_dead = build_chunk_cdc_envelope(tx, op_counter, old_c, deactivate=True)
                    await tx.upsert_chunk(old_c)
                    await tx.emit_cdc_event(env_dead)

                for c in batch.chunks:
                    env_c = build_chunk_cdc_envelope(tx, op_counter, c)
                    await tx.upsert_chunk(c)
                    await tx.emit_cdc_event(env_c)

                if orphan_candidates:
                    dead_set = set(dead_cids)
                    surviving_orphans: list[tuple[Any, list[ChunkRecord], bool]] = []
                    for f in orphan_candidates:
                        surv = [cid for cid in f.source_chunk_ids if cid not in dead_set]
                        smap = await tx.get_chunks_by_ids(surv) if surv else {}
                        act_s = [ch for ch in smap.values() if ch.is_active]
                        has_st = f.has_structured_support or f.source_channel == "STRUCTURED_SYNC"
                        if not act_s and not has_st:
                            f.valid_to = max(f.valid_from + timedelta(days=1), tx_now.date())
                            f.invalidated_at = tx_now
                            env_f = build_fact_cdc_envelope(
                                tx,
                                op_counter,
                                f,
                                locked_ents[f.subj_entity_id].canonical_name,
                                locked_ents[f.obj_entity_id].canonical_name,
                                scalar_only_change=False,
                            )
                            await tx.upsert_fact(f)
                            await tx.emit_cdc_event(env_f)
                        else:
                            surviving_orphans.append((f, act_s, has_st))

                    for f, act_s, has_st in surviving_orphans:
                        eb_t, eb_o, eb_r = _resolve_existing_base_triplet(f)
                        et, eo, er = aggregate_fact_visibility(
                            source_channel="STRUCTURED_SYNC" if has_st else f.source_channel,
                            base_tier=eb_t if has_st else None,
                            base_orgs=eb_o if has_st else [],
                            base_roles=eb_r if has_st else [],
                            active_chunks=act_s,
                            fallback=(
                                f.effective_visibility_tier,
                                list(f.owner_org_codes),
                                list(f.effective_acl_roles),
                            ),
                            has_structured_support=has_st,
                        )
                        et, eo, er = await cap_visibility_by_policy_endpoints(
                            tx,
                            locked_ents.get(f.subj_entity_id),
                            locked_ents.get(f.obj_entity_id),
                            (et, eo, er),
                        )
                        f.effective_visibility_tier = et
                        f.owner_org_codes = eo
                        f.effective_acl_roles = er
                        env_f = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            f,
                            locked_ents[f.subj_entity_id].canonical_name,
                            locked_ents[f.obj_entity_id].canonical_name,
                            scalar_only_change=False,
                        )
                        await tx.upsert_fact(f)
                        await tx.emit_cdc_event(env_f)

            # 2. If entities & facts provided (Stage 5 ENTITY_DISAMBIG), segment & emit CDC
            int_bitemp_impacted: set[str] = set()
            if batch.facts:
                await apply_bitemporal_facts_in_tx(
                    tx,
                    op_counter,
                    batch.facts,
                    locked_ents,
                    ontology_rules,
                    tx_now,
                    impacted_entity_ids_out=int_bitemp_impacted,
                )

            # 2b. Re-cap & re-emit incoming/outgoing facts touching `batch.doc_id`'s PolicyDoc/Clause entities
            # (e.g. `doc_caller -[REFERS_TO]-> doc_tgt` or `SUPERSEDES` with `source_chunk_ids=[]`) not touched above.
            for fid, old_ver in sorted(ver_before_ep_facts.items()):
                cur_f = await tx.get_fact(fid)
                if cur_f is None or cur_f.is_masked or (cur_f.ver_lsn, cur_f.ver_seq) != old_ver:
                    continue
                if cur_f.valid_to is not None:
                    prev_tr = (
                        cur_f.effective_visibility_tier,
                        list(cur_f.owner_org_codes),
                        list(cur_f.effective_acl_roles),
                    )
                    new_tr = await _recompute_and_cap_fact_visibility_in_tx(
                        tx, cur_f, locked_ents
                    )
                    if new_tr != prev_tr:
                        env_pfh = build_fact_cdc_envelope(
                            tx,
                            op_counter,
                            cur_f,
                            locked_ents[cur_f.subj_entity_id].canonical_name,
                            locked_ents[cur_f.obj_entity_id].canonical_name,
                            scalar_only_change=False,
                        )
                        await tx.upsert_fact(cur_f)
                        await tx.emit_cdc_event(env_pfh)
                    continue

                await _recompute_and_cap_fact_visibility_in_tx(
                    tx, cur_f, locked_ents
                )
                env_pf = build_fact_cdc_envelope(
                    tx,
                    op_counter,
                    cur_f,
                    locked_ents[cur_f.subj_entity_id].canonical_name,
                    locked_ents[cur_f.obj_entity_id].canonical_name,
                    scalar_only_change=False,
                )
                await tx.upsert_fact(cur_f)
                await tx.emit_cdc_event(env_pf)

            _, int_impacted_pols = await recap_dependent_policy_facts_in_tx(
                tx,
                op_counter,
                locked_ents,
                int_bitemp_impacted | set(locked_ents.keys()),
                force_policy_eids={eid for eid in existing_doc_policy_eids if eid in locked_ents},
            )

            batch_ent_ids = set(effective_batch_ent_ids)
            extra_batch_emit_eids: set[str] = set(
                (existing_doc_policy_eids | int_impacted_pols) - batch_ent_ids
            )
            for eid, le in locked_ents.items():
                if eid in batch_ent_ids or eid in extra_batch_emit_eids:
                    continue
                if le.entity_status == EntityStatus.PROVISIONAL.value or (
                    le.entity_type in ("PolicyDoc", "Clause")
                    and await is_policy_entity_fact_dependent_in_tx(tx, le)
                ):
                    extra_batch_emit_eids.add(eid)
            for extra_i_eid in sorted(int_bitemp_impacted - batch_ent_ids - extra_batch_emit_eids):
                extra_i_ent = locked_ents.get(extra_i_eid) or await tx.get_entity(extra_i_eid)
                if (
                    extra_i_ent is not None
                    and extra_i_ent.entity_status != EntityStatus.MERGED.value
                    and (
                        extra_i_ent.entity_status == EntityStatus.PROVISIONAL.value
                        or (
                            extra_i_ent.entity_type in ("PolicyDoc", "Clause")
                            and await is_policy_entity_fact_dependent_in_tx(tx, extra_i_ent)
                        )
                    )
                ):
                    extra_batch_emit_eids.add(extra_i_eid)
            emit_eids = list(effective_batch_ent_ids) + sorted(extra_batch_emit_eids)
            seen_emit: set[str] = set()
            for eid in emit_eids:
                if eid in seen_emit:
                    continue
                seen_emit.add(eid)
                le = locked_ents.get(eid) or await tx.get_entity(eid)
                if le is None or le.entity_status == EntityStatus.MERGED.value:
                    continue
                efacts = await tx.list_facts_for_entity(le.entity_id)
                await emit_entity_cdc_with_backing_doc_in_tx(
                    tx,
                    op_counter,
                    le,
                    efacts,
                    scalar_only_change=False,
                    fallback_non_policy_doc_vis=doc_vis if eid in batch_ent_ids else None,
                )

            if batch.mark_doc_indexed:
                doc.ingest_status = IngestStatus.INDEXED.value
                await tx.upsert_document(doc)
                seq_d = op_counter.next_seq()
                await _ensure_tx_lsn_anchor(tx)
                tli, lsn_str, _, lsn_hex = tx.allocate_lsn(seq_d)
                await tx.emit_cdc_event(
                    CdcEventEnvelope(
                        event_id=f"evt_{lsn_hex}",
                        event_type=CdcEventType.DOC_UPSERT.value,
                        routing_key=doc.doc_id,
                        ver_tli=tli,
                        ver_lsn=lsn_str,
                        ver_seq=seq_d,
                        lsn_hex=lsn_hex,
                        force_idempotent_overwrite=False,
                        emitted_at_ms=int(time.time() * 1000),
                        payload={"doc_id": doc.doc_id, "ingest_status": IngestStatus.INDEXED.value},
                    )
                )

            await _ensure_tx_lsn_anchor(tx)
            _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
            if batch.completed_step_journal is not None:
                sj = batch.completed_step_journal
                if isinstance(sj.artifact_payload, dict) and "__spillover_zst_uri__" not in sj.artifact_payload:
                    sj.artifact_payload = {**sj.artifact_payload, "commit_lsn": commit_lsn}
                await tx.upsert_step_journal(sj)
            return commit_lsn
