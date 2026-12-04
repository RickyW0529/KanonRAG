"""MOD-1B 6-Stage Resumable Document Parsing & Extraction Orchestrator (SPEC-004 §2)."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from typing import Any

from kanonrag.adapters.doc_parser.layout_merger import LayoutQualityGateError
from kanonrag.adapters.doc_parser.mineru_client import DocumentParserAdapter
from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import (
    IngestionStepName,
    IngestStatus,
    ProvenanceType,
    StepStatus,
)
from kanonrag.core.domain.models import ChunkRecord, DocumentRecord, StepJournalRecord
from kanonrag.ingestion.mod_1a_tx_writer.service import (
    InternalIngestionCommitBatch,
    Mod1ATransactionService,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.chunker import (
    build_chunks_and_doc_entities,
    entity_dict_to_record,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.disambiguator import (
    disambiguate_document_candidates,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.verifier import (
    filter_by_ontology_whitelist,
    verify_and_score_candidates,
)
from kanonrag.storage.ports.interfaces import EventBusPort, RelationalStorePort


def _chunk_to_dict(c: ChunkRecord) -> dict[str, Any]:
    d = asdict(c)
    d["valid_from"] = c.valid_from.isoformat()
    d["valid_to"] = c.valid_to.isoformat() if c.valid_to else None
    return d


def _dict_to_chunk(d: dict[str, Any]) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=d["chunk_id"],
        doc_id=d["doc_id"],
        parent_chunk_id=d["parent_chunk_id"],
        prev_chunk_id=d["prev_chunk_id"],
        chunk_type=d["chunk_type"],
        page_no=int(d["page_no"]),
        section_path=d["section_path"],
        raw_text=d["raw_text"],
        contextualized_text=d["contextualized_text"],
        table_coord_meta=d["table_coord_meta"],
        tsv_tokens=list(d["tsv_tokens"]),
        doc_category=d["doc_category"],
        org_code=d["org_code"],
        visibility_tier=d["visibility_tier"],
        acl_roles=list(d["acl_roles"]),
        is_active=bool(d["is_active"]),
        valid_from=date.fromisoformat(d["valid_from"]),
        valid_to=date.fromisoformat(d["valid_to"]) if d.get("valid_to") else None,
        ver_tli=int(d["ver_tli"]),
        ver_lsn=str(d["ver_lsn"]),
        ver_seq=int(d["ver_seq"]),
    )


class Mod1BDocumentOrchestrator:
    """Executes the 6-stage resumable ingestion state machine per `(doc_id, content_sha256)`."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        bus: EventBusPort,
        parser: DocumentParserAdapter,
        spi_client: ModelSPIClient,
        mod_1a: Mod1ATransactionService,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._bus = bus
        self._parser = parser
        self._spi = spi_client
        self._mod_1a = mod_1a

    async def _mark_step(
        self,
        doc_id: str,
        sha256: str,
        step_name: str,
        status: StepStatus,
        payload: dict[str, Any] | None = None,
    ) -> None:
        packed = (
            await self._parser.pack_step_artifact(doc_id, sha256, step_name, payload)
            if payload is not None
            else None
        )
        await self._relational.upsert_step_journal(
            StepJournalRecord(
                doc_id=doc_id,
                step_name=step_name,
                content_sha256=sha256,
                step_status=status.value,
                artifact_payload=packed,
                updated_at=datetime.now(UTC),
            )
        )

    async def _load_doc(self, doc_id: str) -> DocumentRecord | None:
        dmap = await self._relational.get_documents_map([doc_id], use_primary=True)
        return dmap.get(doc_id)

    async def process_task(self, task: dict[str, Any]) -> str:
        """Process a single `kb.doc.parse.v1` task, resuming from the first non-SUCCEEDED step."""
        doc_id: str = task["doc_id"]
        msg_sha: str = task["content_sha256"]

        doc = await self._load_doc(doc_id)
        if doc is None or doc.content_sha256 != msg_sha:
            # Stale message superseded by newer document version (SPEC-004 §3.1)
            return "STALE_SKIPPED"

        journals = await self._relational.list_step_journals(doc_id, msg_sha)

        # Stage 0: SOURCE_CHECK
        s0 = IngestionStepName.SOURCE_CHECK.value
        if journals.get(s0) is None or journals[s0].step_status != StepStatus.SUCCEEDED.value:
            await self._mark_step(doc_id, msg_sha, s0, StepStatus.RUNNING)
            if doc.provenance_type == ProvenanceType.AI_DERIVED_SUMMARY.value:
                async with self._relational.transaction() as tx:
                    d = await tx.get_document(doc_id)
                    if d:
                        d.ingest_status = IngestStatus.BLOCKED.value
                        await tx.upsert_document(d)
                await self._mark_step(
                    doc_id,
                    msg_sha,
                    s0,
                    StepStatus.SUCCEEDED,
                    {"provenance_type": doc.provenance_type, "blocked": True},
                )
                return IngestStatus.BLOCKED.value

            if doc.ingest_status == IngestStatus.QUEUED.value:
                async with self._relational.transaction() as tx:
                    d = await tx.get_document(doc_id)
                    if d and d.ingest_status == IngestStatus.QUEUED.value:
                        d.ingest_status = IngestStatus.PARSING.value
                        await tx.upsert_document(d)
            await self._mark_step(
                doc_id,
                msg_sha,
                s0,
                StepStatus.SUCCEEDED,
                {
                    "provenance_type": doc.provenance_type,
                    "visibility_tier": doc.visibility_tier,
                    "org_code": doc.org_code,
                },
            )
        else:
            art0 = await self._parser.unpack_step_artifact(journals[s0].artifact_payload)
            if art0.get("blocked"):
                return IngestStatus.BLOCKED.value

        # Stage 1: LAYOUT_PARSE
        s1 = IngestionStepName.LAYOUT_PARSE.value
        if journals.get(s1) is None or journals[s1].step_status != StepStatus.SUCCEEDED.value:
            await self._mark_step(doc_id, msg_sha, s1, StepStatus.RUNNING)
            try:
                layout_artifact = await self._parser.parse_document_uri(
                    doc.content_uri,
                    expected_sha256=doc.content_sha256,
                )
            except LayoutQualityGateError as qerr:
                async with self._relational.transaction() as tx:
                    d = await tx.get_document(doc_id)
                    if d:
                        d.ocr_confidence = qerr.min_ocr
                        d.ingest_status = IngestStatus.EXCEPTION_PENDING.value
                        await tx.upsert_document(d)
                await self._mark_step(
                    doc_id,
                    msg_sha,
                    s1,
                    StepStatus.FAILED,
                    {"reason": qerr.reason, "min_ocr": qerr.min_ocr},
                )
                return IngestStatus.EXCEPTION_PENDING.value
            except FileNotFoundError as fnf_err:
                async with self._relational.transaction() as tx:
                    d = await tx.get_document(doc_id)
                    if d:
                        d.ocr_confidence = 0.0
                        d.ingest_status = IngestStatus.EXCEPTION_PENDING.value
                        await tx.upsert_document(d)
                await self._mark_step(
                    doc_id,
                    msg_sha,
                    s1,
                    StepStatus.FAILED,
                    {"reason": "OBJECT_NOT_FOUND", "error": str(fnf_err)},
                )
                return IngestStatus.EXCEPTION_PENDING.value
            except Exception as exc:
                await self._mark_step(doc_id, msg_sha, s1, StepStatus.FAILED, {"error": str(exc)})
                raise
            await self._mark_step(doc_id, msg_sha, s1, StepStatus.SUCCEEDED, layout_artifact)
        else:
            layout_artifact = await self._parser.unpack_step_artifact(journals[s1].artifact_payload)

        # Stage 2: CHUNK_SAVE
        s2 = IngestionStepName.CHUNK_SAVE.value
        if journals.get(s2) is None or journals[s2].step_status != StepStatus.SUCCEEDED.value:
            await self._mark_step(doc_id, msg_sha, s2, StepStatus.RUNNING)
            try:
                now_iso = datetime.now(UTC).isoformat()
                dict_fn = getattr(self._relational, "list_company_dictionary_terms", None)
                extra_dict_terms = await dict_fn() if callable(dict_fn) else None
                chunks, doc_ent_dicts, _, ref_cands = build_chunks_and_doc_entities(
                    doc,
                    layout_artifact.get("blocks") or [],
                    now_iso,
                    extra_dict_terms=extra_dict_terms,
                )
                await self._mod_1a.commit_internal_ingestion_batch(
                    InternalIngestionCommitBatch(
                        doc_id=doc.doc_id,
                        min_page_ocr=float(layout_artifact.get("min_page_ocr", 1.0)),
                        chunks=chunks,
                    )
                )
                chunk_artifact = {
                    "chunks": [_chunk_to_dict(c) for c in chunks],
                    "doc_entities": doc_ent_dicts,
                    "ref_candidates": ref_cands,
                }
                await self._mark_step(doc_id, msg_sha, s2, StepStatus.SUCCEEDED, chunk_artifact)
            except Exception as exc:
                await self._mark_step(doc_id, msg_sha, s2, StepStatus.FAILED, {"error": str(exc)})
                raise
        else:
            chunk_artifact = await self._parser.unpack_step_artifact(journals[s2].artifact_payload)

        chunks_list = [_dict_to_chunk(cd) for cd in chunk_artifact.get("chunks", [])]
        chunks_by_id = {c.chunk_id: c for c in chunks_list}

        # Stage 3: ONTOLOGY_EXTRACT (bounded semaphore concurrency #33)
        s3 = IngestionStepName.ONTOLOGY_EXTRACT.value
        ontology_rules = await self._relational.list_active_ontology_rules()
        if journals.get(s3) is None or journals[s3].step_status != StepStatus.SUCCEEDED.value:
            await self._mark_step(doc_id, msg_sha, s3, StepStatus.RUNNING)
            try:
                doc_meta = {
                    "doc_id": doc.doc_id,
                    "doc_category": doc.doc_category,
                    "publish_date": doc.publish_date.isoformat(),
                }
                sem = asyncio.Semaphore(16)

                async def _extract_one(chk_item: ChunkRecord) -> list[dict[str, Any]]:
                    async with sem:
                        raw_items = await self._spi.extract_offline(
                            doc_meta, _chunk_to_dict(chk_item), ontology_rules
                        )
                    whitelisted = filter_by_ontology_whitelist(raw_items, ontology_rules)
                    return [
                        {"chunk_id": chk_item.chunk_id, "extraction": item}
                        for item in whitelisted
                    ]

                nested = await asyncio.gather(*(_extract_one(chk) for chk in chunks_list))
                candidates_with_chunk = [pair for sub in nested for pair in sub]
                extract_artifact = {"candidates": candidates_with_chunk}
                await self._mark_step(doc_id, msg_sha, s3, StepStatus.SUCCEEDED, extract_artifact)
            except Exception as exc:
                await self._mark_step(doc_id, msg_sha, s3, StepStatus.FAILED, {"error": str(exc)})
                raise
        else:
            extract_artifact = await self._parser.unpack_step_artifact(journals[s3].artifact_payload)

        # Stage 4: NLI_VERIFY
        s4 = IngestionStepName.NLI_VERIFY.value
        if journals.get(s4) is None or journals[s4].step_status != StepStatus.SUCCEEDED.value:
            await self._mark_step(doc_id, msg_sha, s4, StepStatus.RUNNING)
            try:
                verified_items = await verify_and_score_candidates(
                    doc_id=doc.doc_id,
                    candidates_with_chunk=extract_artifact.get("candidates") or [],
                    chunks_by_id=chunks_by_id,
                    ontology_rules=ontology_rules,
                    spi_client=self._spi,
                    relational=self._relational,
                    settings=self._settings,
                )
                nli_artifact = {"verified_extractions": verified_items}
                await self._mark_step(doc_id, msg_sha, s4, StepStatus.SUCCEEDED, nli_artifact)
            except Exception as exc:
                await self._mark_step(doc_id, msg_sha, s4, StepStatus.FAILED, {"error": str(exc)})
                raise
        else:
            nli_artifact = await self._parser.unpack_step_artifact(journals[s4].artifact_payload)

        # Stage 5: ENTITY_DISAMBIG
        s5 = IngestionStepName.ENTITY_DISAMBIG.value
        if journals.get(s5) is None or journals[s5].step_status != StepStatus.SUCCEEDED.value:
            await self._mark_step(doc_id, msg_sha, s5, StepStatus.RUNNING)
            try:
                now_dt = datetime.now(UTC)
                doc_ents = [
                    entity_dict_to_record(ed, now_dt)
                    for ed in (chunk_artifact.get("doc_entities") or [])
                ]
                all_entities, fact_inputs = await disambiguate_document_candidates(
                    doc=doc,
                    verified_extractions=nli_artifact.get("verified_extractions") or [],
                    doc_entities=doc_ents,
                    raw_ref_candidates=chunk_artifact.get("ref_candidates") or [],
                    relational=self._relational,
                    settings=self._settings,
                )
                packed_s5 = await self._parser.pack_step_artifact(
                    doc_id,
                    msg_sha,
                    s5,
                    {
                        "entity_count": len(all_entities),
                        "fact_count": len(fact_inputs),
                    },
                )
                s5_journal = StepJournalRecord(
                    doc_id=doc_id,
                    step_name=s5,
                    content_sha256=msg_sha,
                    step_status=StepStatus.SUCCEEDED.value,
                    artifact_payload=packed_s5,
                    updated_at=datetime.now(UTC),
                )
                await self._mod_1a.commit_internal_ingestion_batch(
                    InternalIngestionCommitBatch(
                        doc_id=doc.doc_id,
                        entities=all_entities,
                        facts=fact_inputs,
                        mark_doc_indexed=True,
                        completed_step_journal=s5_journal,
                    )
                )
            except Exception as exc:
                await self._mark_step(doc_id, msg_sha, s5, StepStatus.FAILED, {"error": str(exc)})
                raise

        return IngestStatus.INDEXED.value

    async def requeue_stuck_documents(
        self,
        *,
        max_age_seconds: int = 120,
        parsing_max_age_seconds: int = 600,
        limit: int = 50,
    ) -> int:
        """Scan documents stuck in `QUEUED` (> 2min) or stalled `PARSING` (> 10min) and republish (#19)."""
        list_stuck = getattr(self._relational, "list_stuck_queued_documents", None)
        if not callable(list_stuck):
            return 0
        now = datetime.now(UTC)
        cutoff = now - timedelta(seconds=max_age_seconds)
        parsing_cutoff = now - timedelta(seconds=parsing_max_age_seconds)
        try:
            stuck_docs = await list_stuck(
                cutoff, limit=limit, parsing_older_than=parsing_cutoff
            )
        except TypeError:
            stuck_docs = await list_stuck(cutoff, limit=limit)
        republished = 0
        for d in stuck_docs:
            await self._bus.publish_doc_parse_task(
                {
                    "doc_id": d.doc_id,
                    "content_uri": d.content_uri,
                    "content_sha256": d.content_sha256,
                    "doc_category": d.doc_category,
                    "provenance_type": d.provenance_type,
                    "trace_id": f"requeue_{d.doc_id}",
                }
            )
            republished += 1
        return republished

    async def drain_queue_once(self, max_tasks: int = 20) -> list[tuple[str, str]]:
        tasks = await self._bus.poll_doc_parse_tasks(max_records=max_tasks)
        results: list[tuple[str, str]] = []
        ack_fn = getattr(self._bus, "ack_doc_parse_task", None)
        nack_fn = getattr(self._bus, "nack_doc_parse_task", None)
        for idx, t in enumerate(tasks):
            try:
                status = await self.process_task(t)
            except Exception:
                if callable(nack_fn):
                    for rem in reversed(tasks[idx:]):
                        await nack_fn(rem)
                raise
            if callable(ack_fn):
                try:
                    await ack_fn(t)
                except Exception as ack_exc:
                    if ack_exc.__class__.__name__ not in ("CommitFailedError", "IllegalStateError"):
                        raise
            results.append((t["doc_id"], status))
        return results
