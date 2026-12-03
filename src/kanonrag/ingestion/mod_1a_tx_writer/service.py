"""MOD-1A Unified Synchronous Transaction Writer Service (SPEC-003)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from kanonrag.core.codecs.crypto import compute_cert_no_hmac, encrypt_cert_no, mask_cert_no
from kanonrag.core.codecs.ids import make_entity_id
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
    WriteRequestContext,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    CandidateFactInput,
    TxOpCounter,
    aggregate_fact_visibility,
    apply_bitemporal_facts_in_tx,
    build_entity_cdc_envelope,
    build_fact_cdc_envelope,
    derive_entity_visibility,
    intervals_overlap,
    resolve_tx_merge_chain,
)
from kanonrag.ingestion.mod_1a_tx_writer.circuit_breaker import SlidingWindowCircuitBreaker
from kanonrag.ingestion.mod_1a_tx_writer.governance import (
    build_chunk_cdc_envelope,
    execute_entity_merge_or_split_in_tx,
    execute_mask_edges_in_tx,
    execute_supersede_in_tx,
)
from kanonrag.ingestion.mod_1a_tx_writer.idempotency import IdempotencyGuard
from kanonrag.storage.ports.interfaces import EventBusPort, RelationalStorePort, StateCachePort


@dataclass(slots=True)
class InternalIngestionCommitBatch:
    doc_id: str
    min_page_ocr: float | None = None
    chunks: list[ChunkRecord] = field(default_factory=list)
    entities: list[EntityRecord] = field(default_factory=list)
    facts: list[CandidateFactInput] = field(default_factory=list)
    mark_doc_indexed: bool = False


class Mod1ATransactionService:
    """Single authoritative synchronous transactional entry point for Tables 1~6, 10, 12, 14."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        cache: StateCachePort,
        bus: EventBusPort,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._cache = cache
        self._bus = bus
        self._idem = IdempotencyGuard(settings, relational)
        self._breaker = SlidingWindowCircuitBreaker(settings, relational, cache)

    async def submit_document(
        self, ctx: WriteRequestContext, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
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

        enqueue_parse_task: dict[str, Any] | None = None

        async def _tx_body(idem_date: date) -> tuple[int, dict[str, Any]]:
            nonlocal enqueue_parse_task
            tx_now = datetime.now(UTC)
            op_counter = TxOpCounter()

            async with self._relational.transaction() as tx:
                if prov == ProvenanceType.AI_DERIVED_SUMMARY.value:
                    blocked_doc = DocumentRecord(
                        doc_id=doc_id,
                        doc_title=payload["doc_title"],
                        masked_doc_title=payload["masked_doc_title"],
                        doc_no=payload.get("doc_no"),
                        doc_category=payload["doc_category"],
                        provenance_type=prov,
                        visibility_tier=payload["visibility_tier"],
                        org_code=payload["org_code"],
                        acl_roles=list(payload.get("acl_roles") or []),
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
                    await tx.upsert_document(blocked_doc)
                    await tx.lock_entities_ascending([])
                    _, _, _, commit_lsn = tx.allocate_lsn(1)
                    resp = {
                        "trace_id": ctx.trace_id,
                        "doc_id": doc_id,
                        "ingest_status": IngestStatus.BLOCKED.value,
                        "commit_lsn": commit_lsn,
                    }
                    await tx.mark_idempotency_completed(idem_date, ctx.idempotency_key, 200, resp)
                    return 200, resp

                existing = await tx.get_document(doc_id)
                # Metadata-only update on already INDEXED document with identical SHA-256 (SPEC-003 §2.2)
                if (
                    existing is not None
                    and existing.content_sha256 == payload["content_sha256"]
                    and existing.ingest_status == IngestStatus.INDEXED.value
                ):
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
                    active_cids = [chk.chunk_id for chk in chunks if chk.is_active]
                    rel_facts = await tx.list_active_facts_referencing_chunks(active_cids)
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

                    eids = sorted(
                        {f.subj_entity_id for f in rel_facts}
                        | {f.obj_entity_id for f in rel_facts}
                        | {doc_ent_id}
                        | set(clause_spath_by_eid.keys())
                    )
                    locked = await tx.lock_entities_ascending(eids)

                    for chk in chunks:
                        chk.doc_category = existing.doc_category
                        chk.org_code = existing.org_code
                        chk.visibility_tier = existing.visibility_tier
                        chk.acl_roles = list(existing.acl_roles)
                        chk.valid_from = existing.valid_from
                        chk.valid_to = existing.valid_to
                        if chk.is_active:
                            env_c = build_chunk_cdc_envelope(
                                tx, op_counter, chk, scalar_only_change=True
                            )
                            await tx.upsert_chunk(chk)
                            await tx.emit_cdc_event(env_c)
                        else:
                            await tx.upsert_chunk(chk)

                    if rel_facts:
                        for f in rel_facts:
                            cmap = await tx.get_chunks_by_ids(f.source_chunk_ids)
                            eff_t, eff_o, eff_r = aggregate_fact_visibility(
                                source_channel=f.source_channel,
                                base_tier=f.base_visibility_tier,
                                base_orgs=f.base_owner_org_codes,
                                base_roles=f.base_acl_roles,
                                active_chunks=[c for c in cmap.values() if c.is_active],
                            )
                            f.effective_visibility_tier = eff_t
                            f.owner_org_codes = eff_o
                            f.effective_acl_roles = eff_r
                            env_f = build_fact_cdc_envelope(
                                tx,
                                op_counter,
                                f,
                                locked[f.subj_entity_id].canonical_name,
                                locked[f.obj_entity_id].canonical_name,
                                scalar_only_change=True,
                            )
                            await tx.upsert_fact(f)
                            await tx.emit_cdc_event(env_f)

                    doc_vis_upd = (
                        existing.visibility_tier,
                        [existing.org_code],
                        list(existing.acl_roles),
                    )
                    for eid, ent_locked in sorted(locked.items()):
                        if eid == doc_ent_id:
                            ent_locked.canonical_name = existing.doc_title
                            aliases = [
                                a
                                for a in ent_locked.normalized_aliases
                                if a.startswith("DOC_ID:")
                            ]
                            if f"DOC_ID:{doc_id}" not in aliases:
                                aliases.insert(0, f"DOC_ID:{doc_id}")
                            if existing.doc_no and existing.doc_no not in aliases:
                                aliases.append(existing.doc_no)
                            ent_locked.normalized_aliases = aliases
                            ent_locked.updated_at = tx_now
                            env_e = build_entity_cdc_envelope(
                                tx, op_counter, ent_locked, doc_vis_upd
                            )
                            await tx.upsert_entity(ent_locked)
                            await tx.emit_cdc_event(env_e)
                        elif eid in clause_spath_by_eid:
                            ent_locked.canonical_name = (
                                f"{existing.doc_title} {clause_spath_by_eid[eid]}"
                            )
                            ent_locked.updated_at = tx_now
                            env_e = build_entity_cdc_envelope(
                                tx, op_counter, ent_locked, doc_vis_upd
                            )
                            await tx.upsert_entity(ent_locked)
                            await tx.emit_cdc_event(env_e)
                        elif ent_locked.entity_status == EntityStatus.PROVISIONAL.value:
                            efacts = await tx.list_facts_for_entity(eid)
                            env_e = build_entity_cdc_envelope(
                                tx,
                                op_counter,
                                ent_locked,
                                derive_entity_visibility(
                                    ent_locked, efacts, doc_visibility=doc_vis_upd
                                ),
                            )
                            await tx.upsert_entity(ent_locked)
                            await tx.emit_cdc_event(env_e)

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
                await tx.upsert_document(new_doc)
                await tx.lock_entities_ascending([])
                seq = op_counter.next_seq()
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

        status_code, body = await self._idem.execute_idempotent(ctx, _tx_body)
        if enqueue_parse_task is not None:
            await self._bus.publish_doc_parse_task(enqueue_parse_task)
        return status_code, body

    async def _estimate_batch_delta_edges(
        self, raw_facts: list[dict[str, Any]], ontology_rules: dict[str, Any]
    ) -> int:
        delta = 0
        async with self._relational.transaction() as tx:
            for item in raw_facts:
                vf = date.fromisoformat(item["valid_from"])
                vt = date.fromisoformat(item["valid_to"]) if item.get("valid_to") else None
                rel_type = item["rel_type"]
                rule = ontology_rules.get(rel_type)
                if rule is None:
                    continue
                excl = rule.resolve_exclusivity(item.get("rel_sub_type") or "")

                subj_id = item.get("subj_entity_id")
                if not subj_id and item.get("subj_cert_no"):
                    h = compute_cert_no_hmac(item["subj_cert_no"], self._settings.cert_hmac_key)
                    e = await tx.find_entity_by_cert_hmac(item["subj_entity_type"], h)
                    subj_id = e.entity_id if e else make_entity_id(item["subj_entity_type"], cert_no_hmac=h)
                obj_id = item.get("obj_entity_id")
                if not obj_id and item.get("obj_cert_no"):
                    h = compute_cert_no_hmac(item["obj_cert_no"], self._settings.cert_hmac_key)
                    e = await tx.find_entity_by_cert_hmac(item["obj_entity_type"], h)
                    obj_id = e.entity_id if e else make_entity_id(item["obj_entity_type"], cert_no_hmac=h)

                if not subj_id or not obj_id:
                    continue
                subj_id = await resolve_tx_merge_chain(tx, subj_id)
                obj_id = await resolve_tx_merge_chain(tx, obj_id)

                if excl == "NONE":
                    if vt is not None:
                        existing = await tx.find_non_exclusive_fact(
                            "",
                            subj_id,
                            obj_id,
                            rel_type,
                            item.get("rel_sub_type") or "",
                            item.get("external_biz_key") or "",
                            vf,
                        )
                        if existing and existing.valid_to is None and not existing.is_masked:
                            delta += 1
                else:
                    scope = await tx.list_exclusive_scope_facts(
                        excl, subj_id, obj_id, rel_type, item.get("rel_sub_type") or ""
                    )
                    for e in scope:
                        if e.valid_to is None and not e.is_masked and intervals_overlap(
                            vf, vt, e.valid_from, e.valid_to
                        ):
                            delta += 1
        return delta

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
            estimated_delta = await self._estimate_batch_delta_edges(raw_facts, ontology_rules)
            await self._breaker.check_before_commit(
                batch_source=batch_source,
                estimated_delta_edges=estimated_delta,
                override_token=ctx.governance_override_token,
            )

            tx_now = datetime.now(UTC)
            op_counter = TxOpCounter()

            async with self._relational.transaction() as tx:
                upserted_ent_cnt = 0
                involved_eids: set[str] = set()
                prepared_entities: list[EntityRecord] = []

                # 1. Resolve & prepare input entities
                for e_in in raw_entities:
                    etype = e_in["entity_type"]
                    cert_plain = e_in.get("cert_no")
                    cert_hmac: str | None = None
                    cert_cipher: bytes | None = None
                    cert_masked: str | None = None
                    eid = e_in.get("entity_id")

                    if cert_plain:
                        cert_hmac = compute_cert_no_hmac(cert_plain, self._settings.cert_hmac_key)
                        cert_cipher = encrypt_cert_no(
                            cert_plain,
                            self._settings.cert_aes_key,
                            self._settings.kms_cert_key_version,
                        )
                        cert_masked = mask_cert_no(cert_plain)
                        found = await tx.find_entity_by_cert_hmac(etype, cert_hmac)
                        if found:
                            eid = await resolve_tx_merge_chain(tx, found.entity_id)
                        elif not eid:
                            eid = make_entity_id(etype, cert_no_hmac=cert_hmac)
                    else:
                        if eid:
                            eid = await resolve_tx_merge_chain(tx, eid)
                        else:
                            eid = make_entity_id(etype)

                    existing_ent = await tx.get_entity(eid)
                    ent_rec = EntityRecord(
                        entity_id=eid,
                        entity_type=etype,
                        canonical_name=e_in["canonical_name"],
                        normalized_aliases=sorted(
                            set(
                                (existing_ent.normalized_aliases if existing_ent else [])
                                + list(e_in.get("normalized_aliases") or [])
                            )
                        ),
                        cert_no_hmac=cert_hmac or (existing_ent.cert_no_hmac if existing_ent else None),
                        cert_no_cipher=cert_cipher
                        or (existing_ent.cert_no_cipher if existing_ent else None),
                        cert_no_masked=cert_masked
                        or (existing_ent.cert_no_masked if existing_ent else None),
                        risk_status=e_in.get("risk_status", "正常"),
                        entity_status=e_in.get(
                            "entity_status",
                            EntityStatus.VERIFIED.value
                            if cert_hmac
                            else EntityStatus.PROVISIONAL.value,
                        ),
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=existing_ent.created_at if existing_ent else tx_now,
                        updated_at=tx_now,
                    )
                    await tx.upsert_entity(ent_rec)
                    prepared_entities.append(ent_rec)
                    involved_eids.add(eid)

                # 2. Resolve fact endpoints (including inline cert_no references)
                cand_facts: list[CandidateFactInput] = []
                for f_in in raw_facts:
                    s_id = f_in.get("subj_entity_id")
                    if not s_id:
                        s_cert = f_in.get("subj_cert_no")
                        s_type = f_in.get("subj_entity_type")
                        if not s_cert or not s_type:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="Fact must supply subj_entity_id or (subj_cert_no, subj_entity_type)",
                            )
                        sh = compute_cert_no_hmac(s_cert, self._settings.cert_hmac_key)
                        found_s = await tx.find_entity_by_cert_hmac(s_type, sh)
                        if found_s is None:
                            raise KanonError(
                                code=ErrorCode.RESOURCE_NOT_FOUND,
                                message="Subject entity with supplied cert_no not found in kb_entities",
                            )
                        s_id = found_s.entity_id
                    s_id = await resolve_tx_merge_chain(tx, s_id)

                    o_id = f_in.get("obj_entity_id")
                    if not o_id:
                        o_cert = f_in.get("obj_cert_no")
                        o_type = f_in.get("obj_entity_type")
                        if not o_cert or not o_type:
                            raise KanonError(
                                code=ErrorCode.INVALID_ARGUMENT,
                                message="Fact must supply obj_entity_id or (obj_cert_no, obj_entity_type)",
                            )
                        oh = compute_cert_no_hmac(o_cert, self._settings.cert_hmac_key)
                        found_o = await tx.find_entity_by_cert_hmac(o_type, oh)
                        if found_o is None:
                            raise KanonError(
                                code=ErrorCode.RESOURCE_NOT_FOUND,
                                message="Object entity with supplied cert_no not found in kb_entities",
                            )
                        o_id = found_o.entity_id
                    o_id = await resolve_tx_merge_chain(tx, o_id)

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
                        )
                    )

                # 3. Ascending row-level lock over all involved entities
                locked_entities = await tx.lock_entities_ascending(list(involved_eids))

                # 4. Apply bi-temporal segmentation & authority rank rules FIRST so entity visibility reflects new facts
                (
                    upserted_fact_cnt,
                    truncated_fact_cnt,
                    suppressed_cnt,
                    committed_closures,
                ) = await apply_bitemporal_facts_in_tx(
                    tx, op_counter, cand_facts, locked_entities, ontology_rules, tx_now
                )

                # 5. Emit entity CDC events with derived visibility (for prepared entities & impacted PROVISIONAL endpoints)
                prepared_ids = {ent.entity_id for ent in prepared_entities}
                emit_eids = sorted(
                    prepared_ids
                    | {
                        eid
                        for eid, le in locked_entities.items()
                        if le.entity_status == EntityStatus.PROVISIONAL.value
                    }
                )
                for eid in emit_eids:
                    ent_locked = locked_entities[eid]
                    efacts = await tx.list_facts_for_entity(eid)
                    env_e = build_entity_cdc_envelope(
                        tx, op_counter, ent_locked, derive_entity_visibility(ent_locked, efacts)
                    )
                    await tx.upsert_entity(ent_locked)
                    await tx.emit_cdc_event(env_e)
                    if eid in prepared_ids:
                        upserted_ent_cnt += 1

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

        status_code, body = await self._idem.execute_idempotent(ctx, _tx_body)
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
                )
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
                )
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
                )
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

    async def commit_internal_ingestion_batch(
        self, batch: InternalIngestionCommitBatch
    ) -> str:
        """Internal callback from MOD-1B saving chunks, deactivating stale chunks, and writing disambiguated facts."""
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

            # Pre-scan stale chunks & orphan facts, prepare entities, and lock all involved
            # entities in ascending order BEFORE allocating LSNs or emitting any CDC events.
            dead_chunks: list[ChunkRecord] = []
            dead_cids: list[str] = []
            orphan_candidates: list[Any] = []
            if batch.chunks:
                new_cids = {c.chunk_id for c in batch.chunks}
                old_active = await tx.list_chunks_by_doc(batch.doc_id, active_only=True)
                dead_chunks = [old_c for old_c in old_active if old_c.chunk_id not in new_cids]
                dead_cids = [old_c.chunk_id for old_c in dead_chunks]
                if dead_cids:
                    orphan_candidates = await tx.list_active_facts_referencing_chunks(dead_cids)

            doc_vis = (doc.visibility_tier, [doc.org_code], list(doc.acl_roles))
            involved_eids: set[str] = {
                f.subj_entity_id for f in orphan_candidates
            } | {f.obj_entity_id for f in orphan_candidates}
            for ent in batch.entities:
                existing_e = await tx.get_entity(ent.entity_id)
                if existing_e is None:
                    await tx.upsert_entity(ent)
                else:
                    merged_al = sorted(
                        set(existing_e.normalized_aliases) | set(ent.normalized_aliases)
                    )
                    existing_e.normalized_aliases = merged_al
                    await tx.upsert_entity(existing_e)
                involved_eids.add(ent.entity_id)

            for cf in batch.facts:
                cf.subj_entity_id = await resolve_tx_merge_chain(tx, cf.subj_entity_id)
                cf.obj_entity_id = await resolve_tx_merge_chain(tx, cf.obj_entity_id)
                involved_eids.add(cf.subj_entity_id)
                involved_eids.add(cf.obj_entity_id)

            locked_ents = await tx.lock_entities_ascending(sorted(involved_eids))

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
                    for f in orphan_candidates:
                        surv = [cid for cid in f.source_chunk_ids if cid not in dead_set]
                        smap = await tx.get_chunks_by_ids(surv)
                        act_s = [ch for ch in smap.values() if ch.is_active]
                        has_st = f.source_channel == "STRUCTURED_SYNC"
                        if not act_s and not has_st:
                            f.valid_to = max(f.valid_from + timedelta(days=1), tx_now.date())
                            f.invalidated_at = tx_now
                        else:
                            et, eo, er = aggregate_fact_visibility(
                                source_channel=f.source_channel,
                                base_tier=f.base_visibility_tier,
                                base_orgs=f.base_owner_org_codes,
                                base_roles=f.base_acl_roles,
                                active_chunks=act_s,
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
                        )
                        await tx.upsert_fact(f)
                        await tx.emit_cdc_event(env_f)

            # 2. If entities & facts provided (Stage 5 ENTITY_DISAMBIG), segment & emit CDC
            if batch.facts:
                await apply_bitemporal_facts_in_tx(
                    tx, op_counter, batch.facts, locked_ents, ontology_rules, tx_now
                )

            batch_ent_ids = {ent.entity_id for ent in batch.entities}
            emit_eids = [ent.entity_id for ent in batch.entities] + sorted(
                eid
                for eid, le in locked_ents.items()
                if eid not in batch_ent_ids and le.entity_status == EntityStatus.PROVISIONAL.value
            )
            for eid in emit_eids:
                le = locked_ents[eid]
                efacts = await tx.list_facts_for_entity(le.entity_id)
                vis = derive_entity_visibility(
                    le,
                    efacts,
                    doc_visibility=doc_vis if eid in batch_ent_ids else None,
                )
                env_e = build_entity_cdc_envelope(tx, op_counter, le, vis)
                await tx.upsert_entity(le)
                await tx.emit_cdc_event(env_e)

            if batch.mark_doc_indexed:
                doc.ingest_status = IngestStatus.INDEXED.value
                await tx.upsert_document(doc)
                seq_d = op_counter.next_seq()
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

            _, _, _, commit_lsn = tx.allocate_lsn(max(1, op_counter.seq))
            return commit_lsn
