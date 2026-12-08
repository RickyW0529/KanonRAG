"""PostgreSQL 16 + pgvector asyncpg repository implementation (SPEC-003, SPEC-009, SPEC-012)."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import asyncpg

from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    extract_marker_fact_ids,
    extract_policy_doc_ids,
    has_internal_alias_prefix,
    has_unindexed_policy_lineage,
    make_entity_id,
    normalize_policy_doc_id_aliases,
)
from kanonrag.core.codecs.lsn import (
    ZERO_LSN_HEX,
    compare_lsn_hex,
    decode_lsn_hex,
    encode_lsn_hex,
    int_to_pg_lsn,
)
from kanonrag.core.domain.enums import ALL_ACTIVE_REL_TYPES
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import (
    AuditLogRecord,
    CdcEventEnvelope,
    ChunkEmbeddingRecord,
    ChunkRecord,
    CommunityRecord,
    DocumentRecord,
    EntityRecord,
    FactRecord,
    GraphEmbeddingRecord,
    IdempotencyRecord,
    MergeLineageRecord,
    OntologySchemaRule,
    ReviewQueueRecord,
    SecurityFilterPredicate,
    StepJournalRecord,
)
from kanonrag.storage.ports.interfaces import FORCE_PRIMARY_READ_VAR
from kanonrag.storage.postgres.partition_manager import PostgresPartitionManager

_TSV_LEXEME_RE = re.compile(r"'((?:''|[^'])+)'")


def _parse_tsvector_tokens(raw_tsv: Any) -> list[str]:
    if isinstance(raw_tsv, (list, tuple)):
        return [str(x) for x in raw_tsv if x]
    s = str(raw_tsv or "").strip()
    if not s:
        return []
    if "'" in s:
        return [m.replace("''", "'") for m in _TSV_LEXEME_RE.findall(s)]
    return s.split()


def _vec_to_pg(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def _row_to_entity(r: asyncpg.Record) -> EntityRecord:
    return EntityRecord(
        entity_id=r["entity_id"],
        entity_type=r["entity_type"],
        canonical_name=r["canonical_name"],
        normalized_aliases=list(r["normalized_aliases"] or []),
        cert_no_hmac=r["cert_no_hmac"],
        cert_no_cipher=bytes(r["cert_no_cipher"]) if r["cert_no_cipher"] is not None else None,
        cert_no_masked=r["cert_no_masked"],
        risk_status=r["risk_status"],
        entity_status=r["entity_status"],
        merged_into_id=r["merged_into_id"],
        ver_tli=int(r["ver_tli"]),
        ver_lsn=str(r["ver_lsn"]),
        ver_seq=int(r["ver_seq"]),
        created_at=r["created_at"],
        updated_at=r["updated_at"],
    )


def _row_to_fact(r: asyncpg.Record) -> FactRecord:
    props = r["rel_props"]
    tref = r["table_cell_ref"]
    is_struct_legacy = r["source_channel"] == "STRUCTURED_SYNC"
    has_struct = (
        bool(r["has_structured_support"])
        if "has_structured_support" in r and r["has_structured_support"] is not None
        else is_struct_legacy
    )
    b_tier = (
        r["base_visibility_tier"]
        if "base_visibility_tier" in r
        else (r["effective_visibility_tier"] if is_struct_legacy else None)
    )
    b_orgs = (
        list(r["base_owner_org_codes"] or [])
        if "base_owner_org_codes" in r and r["base_owner_org_codes"] is not None
        else (list(r["owner_org_codes"] or []) if is_struct_legacy else [])
    )
    b_roles = (
        list(r["base_acl_roles"] or [])
        if "base_acl_roles" in r and r["base_acl_roles"] is not None
        else (list(r["effective_acl_roles"] or []) if is_struct_legacy else [])
    )
    raw_ev_map = r.get("chunk_evidence_map", None)
    ev_map = (
        json.loads(raw_ev_map)
        if isinstance(raw_ev_map, str)
        else dict(raw_ev_map or {})
    )
    return FactRecord(
        fact_id=r["fact_id"],
        subj_entity_id=r["subj_entity_id"],
        obj_entity_id=r["obj_entity_id"],
        rel_type=r["rel_type"],
        rel_sub_type=r["rel_sub_type"],
        external_biz_key=r["external_biz_key"],
        exclusivity_mode=r["exclusivity_mode"],
        rel_props=json.loads(props) if isinstance(props, str) else dict(props or {}),
        source_channel=r["source_channel"],
        authority_rank=int(r["authority_rank"]),
        source_chunk_ids=list(r["source_chunk_ids"] or []),
        verbatim_quote=r["verbatim_quote"],
        table_cell_ref=json.loads(tref) if isinstance(tref, str) else tref,
        confidence=float(r["confidence"]),
        report_publish_date=r["report_publish_date"],
        valid_from=r["valid_from"],
        valid_to=r["valid_to"],
        is_masked=bool(r["is_masked"]),
        effective_visibility_tier=r["effective_visibility_tier"],
        owner_org_codes=list(r["owner_org_codes"] or []),
        effective_acl_roles=list(r["effective_acl_roles"] or []),
        ver_tli=int(r["ver_tli"]),
        ver_lsn=str(r["ver_lsn"]),
        ver_seq=int(r["ver_seq"]),
        ingested_at=r["ingested_at"],
        invalidated_at=r["invalidated_at"],
        base_visibility_tier=b_tier,
        base_owner_org_codes=b_orgs,
        base_acl_roles=b_roles,
        has_structured_support=has_struct,
        chunk_evidence_map=ev_map,
    )


def _row_to_chunk(r: asyncpg.Record) -> ChunkRecord:
    tmeta = r["table_coord_meta"]
    return ChunkRecord(
        chunk_id=r["chunk_id"],
        doc_id=r["doc_id"],
        parent_chunk_id=r["parent_chunk_id"],
        prev_chunk_id=r["prev_chunk_id"],
        chunk_type=r["chunk_type"],
        page_no=int(r["page_no"]),
        section_path=r["section_path"],
        raw_text=r["raw_text"],
        contextualized_text=r["contextualized_text"],
        table_coord_meta=json.loads(tmeta) if isinstance(tmeta, str) else tmeta,
        tsv_tokens=_parse_tsvector_tokens(r.get("tsv_tokens")),
        doc_category=r["doc_category"],
        org_code=r["org_code"],
        visibility_tier=r["visibility_tier"],
        acl_roles=list(r["acl_roles"] or []),
        is_active=bool(r["is_active"]),
        valid_from=r["valid_from"],
        valid_to=r["valid_to"],
        ver_tli=int(r["ver_tli"]),
        ver_lsn=str(r["ver_lsn"]),
        ver_seq=int(r["ver_seq"]),
    )


def _row_to_doc(r: asyncpg.Record) -> DocumentRecord:
    return DocumentRecord(
        doc_id=r["doc_id"],
        doc_title=r["doc_title"],
        masked_doc_title=r["masked_doc_title"],
        doc_no=r["doc_no"],
        doc_category=r["doc_category"],
        provenance_type=r["provenance_type"],
        visibility_tier=r["visibility_tier"],
        org_code=r["org_code"],
        acl_roles=list(r["acl_roles"] or []),
        ocr_confidence=float(r["ocr_confidence"]),
        ingest_status=r["ingest_status"],
        publish_date=r["publish_date"],
        valid_from=r["valid_from"],
        valid_to=r["valid_to"],
        content_uri=r["content_uri"],
        content_sha256=r["content_sha256"],
        ingested_at=r["ingested_at"],
        invalidated_at=r["invalidated_at"],
    )


class PostgresTxSession:
    """Single ACID transaction bound to an asyncpg connection."""

    def __init__(self, conn: asyncpg.Connection, cdc_mode: str = "pg_logical") -> None:
        self._conn = conn
        self._cdc_mode = cdc_mode
        self._cached_tli: int = 1
        self._cached_lsn: str = "0/1"
        self._cached_scn: int | None = None
        self._lsn_anchored: bool = False
        self._lsn_allocated: bool = False

    async def prepare_lsn_anchor(self) -> None:
        if self._cdc_mode == "outbox" and self._lsn_anchored:
            return
        if self._cdc_mode == "outbox":
            row = await self._conn.fetchrow("SELECT nextval('seq_kb_outbox_scn') AS scn")
            scn = int(row["scn"])
            self._cached_scn = scn
            self._cached_tli = 1
            self._cached_lsn = int_to_pg_lsn(scn)
        else:
            row = await self._conn.fetchrow(
                "SELECT timeline_id, pg_current_wal_insert_lsn()::text AS lsn FROM pg_control_checkpoint()"
            )
            self._cached_tli = int(row["timeline_id"])
            self._cached_lsn = str(row["lsn"])
        self._lsn_anchored = True

    def allocate_lsn(self, tx_op_seq: int) -> tuple[int, str, int, str]:
        self._lsn_allocated = True
        lsn_hex = encode_lsn_hex(self._cached_tli, self._cached_lsn, tx_op_seq)
        return self._cached_tli, self._cached_lsn, tx_op_seq, lsn_hex

    async def lock_entities_ascending(self, entity_ids: list[str]) -> dict[str, EntityRecord]:
        sorted_ids = sorted(set(entity_ids))
        rows = []
        if sorted_ids:
            rows = await self._conn.fetch(
                """
                SELECT * FROM kb_entities
                WHERE entity_id = ANY($1::varchar[])
                ORDER BY entity_id ASC
                FOR UPDATE
                """,
                sorted_ids,
            )
        await self.prepare_lsn_anchor()
        return {r["entity_id"]: _row_to_entity(r) for r in rows}

    async def get_entity(self, entity_id: str) -> EntityRecord | None:
        r = await self._conn.fetchrow("SELECT * FROM kb_entities WHERE entity_id = $1", entity_id)
        return _row_to_entity(r) if r else None

    async def find_entity_by_cert_hmac(self, entity_type: str, cert_no_hmac: str) -> EntityRecord | None:
        r = await self._conn.fetchrow(
            """
            SELECT * FROM kb_entities
            WHERE entity_type = $1 AND cert_no_hmac = $2
            ORDER BY (entity_status <> 'MERGED') DESC
            LIMIT 1
            """,
            entity_type,
            cert_no_hmac,
        )
        return _row_to_entity(r) if r else None

    async def find_entities_by_name_or_alias(
        self, entity_type: str, norm_name: str
    ) -> list[EntityRecord]:
        if not norm_name or has_internal_alias_prefix(norm_name):
            return []
        rows = await self._conn.fetch(
            """
            SELECT * FROM kb_entities
            WHERE entity_type = $1
              AND entity_status <> 'MERGED'
              AND (canonical_name = $2 OR normalized_aliases @> ARRAY[$2]::text[])
            """,
            entity_type,
            norm_name,
        )
        out: list[EntityRecord] = []
        for r in rows:
            ent = _row_to_entity(r)
            if has_internal_alias_prefix(ent.canonical_name):
                continue
            public_aliases = [
                al for al in ent.normalized_aliases if not has_internal_alias_prefix(al)
            ]
            if ent.canonical_name == norm_name or norm_name in public_aliases:
                out.append(ent)
        return out

    async def find_policy_entities_by_doc_id(self, doc_id: str) -> list[EntityRecord]:
        if not doc_id:
            return []
        pol_eid = make_entity_id("PolicyDoc", doc_id=doc_id)
        doc_alias = f"DOC_ID:{doc_id}"
        rows_gin = await self._conn.fetch(
            """
            SELECT * FROM kb_entities
            WHERE entity_type IN ('PolicyDoc', 'Clause')
              AND entity_status <> 'MERGED'
              AND (entity_id = $1 OR normalized_aliases @> ARRAY[$2]::text[])
            """,
            pol_eid,
            doc_alias,
        )
        esc = doc_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows_cls = await self._conn.fetch(
            """
            SELECT * FROM kb_entities
            WHERE entity_type = 'Clause'
              AND entity_status <> 'MERGED'
              AND NOT (normalized_aliases @> ARRAY[$1]::text[])
              AND EXISTS (
                  SELECT 1 FROM unnest(normalized_aliases) AS al
                  WHERE al LIKE $2 ESCAPE '\\'
              )
            """,
            doc_alias,
            f"CLAUSE:{esc}:%",
        )
        out: list[EntityRecord] = []
        seen: set[str] = set()
        for r in (*rows_gin, *rows_cls):
            e = _row_to_entity(r)
            if e.entity_id not in seen and (
                (e.entity_type == "PolicyDoc" and e.entity_id == pol_eid)
                or doc_id in extract_policy_doc_ids(e.normalized_aliases)
            ):
                seen.add(e.entity_id)
                out.append(e)
        return out

    async def find_downstream_merged_entities(self, target_entity_id: str) -> list[EntityRecord]:
        rows = await self._conn.fetch(
            "SELECT * FROM kb_entities WHERE merged_into_id = $1 ORDER BY entity_id ASC",
            target_entity_id,
        )
        return [_row_to_entity(r) for r in rows]

    async def insert_entity_if_absent(self, entity: EntityRecord) -> None:
        if entity.entity_type in ("PolicyDoc", "Clause"):
            entity.normalized_aliases = normalize_policy_doc_id_aliases(entity.normalized_aliases)
        await self._conn.execute(
            """
            INSERT INTO kb_entities (
                entity_id, entity_type, canonical_name, normalized_aliases,
                cert_no_hmac, cert_no_cipher, cert_no_masked, risk_status,
                entity_status, merged_into_id, ver_tli, ver_lsn, ver_seq,
                created_at, updated_at
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8,
                $9, $10, $11, $12::pg_lsn, $13, $14, $15
            )
            ON CONFLICT (entity_id) DO NOTHING
            """,
            entity.entity_id,
            entity.entity_type,
            entity.canonical_name,
            entity.normalized_aliases,
            entity.cert_no_hmac,
            entity.cert_no_cipher,
            entity.cert_no_masked,
            entity.risk_status,
            entity.entity_status,
            entity.merged_into_id,
            entity.ver_tli,
            entity.ver_lsn,
            entity.ver_seq,
            entity.created_at,
            entity.updated_at,
        )

    async def upsert_entity(self, entity: EntityRecord) -> None:
        if entity.entity_type in ("PolicyDoc", "Clause"):
            entity.normalized_aliases = normalize_policy_doc_id_aliases(entity.normalized_aliases)
        await self._conn.execute(
            """
            INSERT INTO kb_entities (
                entity_id, entity_type, canonical_name, normalized_aliases,
                cert_no_hmac, cert_no_cipher, cert_no_masked, risk_status,
                entity_status, merged_into_id, ver_tli, ver_lsn, ver_seq,
                created_at, updated_at
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8,
                $9, $10, $11, $12::pg_lsn, $13, $14, $15
            )
            ON CONFLICT (entity_id) DO UPDATE SET
                canonical_name = EXCLUDED.canonical_name,
                normalized_aliases = EXCLUDED.normalized_aliases,
                cert_no_hmac = COALESCE(EXCLUDED.cert_no_hmac, kb_entities.cert_no_hmac),
                cert_no_cipher = COALESCE(EXCLUDED.cert_no_cipher, kb_entities.cert_no_cipher),
                cert_no_masked = COALESCE(EXCLUDED.cert_no_masked, kb_entities.cert_no_masked),
                risk_status = EXCLUDED.risk_status,
                entity_status = EXCLUDED.entity_status,
                merged_into_id = EXCLUDED.merged_into_id,
                ver_tli = EXCLUDED.ver_tli,
                ver_lsn = EXCLUDED.ver_lsn,
                ver_seq = EXCLUDED.ver_seq,
                updated_at = EXCLUDED.updated_at
            """,
            entity.entity_id,
            entity.entity_type,
            entity.canonical_name,
            entity.normalized_aliases,
            entity.cert_no_hmac,
            entity.cert_no_cipher,
            entity.cert_no_masked,
            entity.risk_status,
            entity.entity_status,
            entity.merged_into_id,
            entity.ver_tli,
            entity.ver_lsn,
            entity.ver_seq,
            entity.created_at,
            entity.updated_at,
        )

    async def get_fact(self, fact_id: str) -> FactRecord | None:
        r = await self._conn.fetchrow(
            "SELECT * FROM kb_canonical_facts WHERE fact_id = $1 FOR UPDATE", fact_id
        )
        return _row_to_fact(r) if r else None

    async def find_non_exclusive_fact(
        self,
        fact_id: str,
        subj_id: str,
        obj_id: str,
        rel_type: str,
        rel_sub_type: str,
        external_biz_key: str,
        valid_from: date,
    ) -> FactRecord | None:
        r = await self._conn.fetchrow(
            """
            SELECT * FROM kb_canonical_facts
            WHERE fact_id = $1
               OR (subj_entity_id = $2 AND obj_entity_id = $3 AND rel_type = $4
                   AND rel_sub_type = $5 AND external_biz_key = $6
                   AND valid_from = $7 AND is_masked = FALSE)
            ORDER BY (NOT is_masked) DESC, (fact_id = $1) DESC
            LIMIT 1
            FOR UPDATE
            """,
            fact_id,
            subj_id,
            obj_id,
            rel_type,
            rel_sub_type,
            external_biz_key,
            valid_from,
        )
        return _row_to_fact(r) if r else None

    async def list_exclusive_scope_facts(
        self,
        exclusivity_mode: str,
        subj_id: str,
        obj_id: str,
        rel_type: str,
        rel_sub_type: str,
    ) -> list[FactRecord]:
        if exclusivity_mode == "TARGET_EXCLUSIVE":
            rows = await self._conn.fetch(
                """
                SELECT * FROM kb_canonical_facts
                WHERE obj_entity_id = $1 AND rel_type = $2 AND is_masked = FALSE
                FOR UPDATE
                """,
                obj_id,
                rel_type,
            )
        else:
            rows = await self._conn.fetch(
                """
                SELECT * FROM kb_canonical_facts
                WHERE rel_type = $1 AND rel_sub_type = $2 AND is_masked = FALSE
                  AND (subj_entity_id IN ($3, $4) OR obj_entity_id IN ($3, $4))
                FOR UPDATE
                """,
                rel_type,
                rel_sub_type,
                subj_id,
                obj_id,
            )
        return [_row_to_fact(r) for r in rows]

    async def list_facts_for_entity(self, entity_id: str) -> list[FactRecord]:
        rows = await self._conn.fetch(
            """
            SELECT * FROM kb_canonical_facts
            WHERE subj_entity_id = $1 OR obj_entity_id = $1
            FOR UPDATE
            """,
            entity_id,
        )
        return [_row_to_fact(r) for r in rows]

    async def list_active_facts_referencing_chunks(self, chunk_ids: list[str]) -> list[FactRecord]:
        return await self.list_facts_referencing_chunks(chunk_ids, active_only=True)

    async def list_facts_referencing_chunks(
        self, chunk_ids: list[str], *, active_only: bool = False
    ) -> list[FactRecord]:
        if not chunk_ids:
            return []
        cond = "valid_to IS NULL AND is_masked = FALSE" if active_only else "is_masked = FALSE"
        rows = await self._conn.fetch(
            f"""
            SELECT * FROM kb_canonical_facts
            WHERE source_chunk_ids && $1::text[] AND {cond}
            FOR UPDATE
            """,
            chunk_ids,
        )
        return [_row_to_fact(r) for r in rows]

    async def upsert_fact(self, fact: FactRecord) -> None:
        await self._conn.execute(
            """
            INSERT INTO kb_canonical_facts (
                fact_id, subj_entity_id, obj_entity_id, rel_type, rel_sub_type,
                external_biz_key, exclusivity_mode, rel_props, source_channel,
                authority_rank, source_chunk_ids, verbatim_quote, table_cell_ref,
                confidence, report_publish_date, valid_from, valid_to, is_masked,
                effective_visibility_tier, owner_org_codes, effective_acl_roles,
                ver_tli, ver_lsn, ver_seq, ingested_at, invalidated_at,
                base_visibility_tier, base_owner_org_codes, base_acl_roles,
                has_structured_support, chunk_evidence_map
            ) VALUES (
                $1, $2, $3, $4, $5,
                $6, $7, $8::jsonb, $9,
                $10, $11, $12, $13::jsonb,
                $14, $15, $16, $17, $18,
                $19, $20, $21,
                $22, $23::pg_lsn, $24, $25, $26,
                $27, $28, $29,
                $30, $31::jsonb
            )
            ON CONFLICT (fact_id) DO UPDATE SET
                subj_entity_id = EXCLUDED.subj_entity_id,
                obj_entity_id = EXCLUDED.obj_entity_id,
                rel_props = EXCLUDED.rel_props,
                source_channel = EXCLUDED.source_channel,
                authority_rank = EXCLUDED.authority_rank,
                source_chunk_ids = EXCLUDED.source_chunk_ids,
                verbatim_quote = EXCLUDED.verbatim_quote,
                table_cell_ref = EXCLUDED.table_cell_ref,
                confidence = EXCLUDED.confidence,
                report_publish_date = EXCLUDED.report_publish_date,
                valid_from = EXCLUDED.valid_from,
                valid_to = EXCLUDED.valid_to,
                is_masked = EXCLUDED.is_masked,
                effective_visibility_tier = EXCLUDED.effective_visibility_tier,
                owner_org_codes = EXCLUDED.owner_org_codes,
                effective_acl_roles = EXCLUDED.effective_acl_roles,
                ver_tli = EXCLUDED.ver_tli,
                ver_lsn = EXCLUDED.ver_lsn,
                ver_seq = EXCLUDED.ver_seq,
                ingested_at = EXCLUDED.ingested_at,
                invalidated_at = EXCLUDED.invalidated_at,
                base_visibility_tier = EXCLUDED.base_visibility_tier,
                base_owner_org_codes = EXCLUDED.base_owner_org_codes,
                base_acl_roles = EXCLUDED.base_acl_roles,
                has_structured_support = EXCLUDED.has_structured_support,
                chunk_evidence_map = EXCLUDED.chunk_evidence_map
            """,
            fact.fact_id,
            fact.subj_entity_id,
            fact.obj_entity_id,
            fact.rel_type,
            fact.rel_sub_type,
            fact.external_biz_key,
            fact.exclusivity_mode,
            json.dumps(fact.rel_props, ensure_ascii=False),
            fact.source_channel,
            fact.authority_rank,
            fact.source_chunk_ids,
            fact.verbatim_quote,
            json.dumps(fact.table_cell_ref, ensure_ascii=False) if fact.table_cell_ref else None,
            fact.confidence,
            fact.report_publish_date,
            fact.valid_from,
            fact.valid_to,
            fact.is_masked,
            fact.effective_visibility_tier,
            fact.owner_org_codes,
            fact.effective_acl_roles,
            fact.ver_tli,
            fact.ver_lsn,
            fact.ver_seq,
            fact.ingested_at,
            fact.invalidated_at,
            fact.base_visibility_tier,
            fact.base_owner_org_codes,
            fact.base_acl_roles,
            fact.has_structured_support,
            json.dumps(fact.chunk_evidence_map, ensure_ascii=False),
        )

    async def insert_merge_lineage(
        self,
        action_type: str,
        source_entity_id: str,
        target_entity_id: str,
        affected_fact_ids: list[str],
        prev_entity_status: str,
        parent_merge_id: int | None,
        operator_id: str,
        reason: str,
        commit_lsn: str,
    ) -> MergeLineageRecord:
        now = datetime.now(UTC)
        r = await self._conn.fetchrow(
            """
            INSERT INTO kb_entity_merge_lineage (
                action_type, source_entity_id, target_entity_id, affected_fact_ids,
                prev_entity_status, parent_merge_id, operator_id, reason, commit_lsn, created_at
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::pg_lsn, $10)
            RETURNING *
            """,
            action_type,
            source_entity_id,
            target_entity_id,
            affected_fact_ids,
            prev_entity_status,
            parent_merge_id,
            operator_id,
            reason,
            commit_lsn,
            now,
        )
        return MergeLineageRecord(
            lineage_id=int(r["lineage_id"]),
            action_type=r["action_type"],
            source_entity_id=r["source_entity_id"],
            target_entity_id=r["target_entity_id"],
            affected_fact_ids=list(r["affected_fact_ids"] or []),
            prev_entity_status=r["prev_entity_status"],
            parent_merge_id=int(r["parent_merge_id"]) if r["parent_merge_id"] is not None else None,
            operator_id=r["operator_id"],
            reason=r["reason"],
            commit_lsn=str(r["commit_lsn"]),
            created_at=r["created_at"],
        )

    async def get_merge_lineage(self, lineage_id: int) -> MergeLineageRecord | None:
        r = await self._conn.fetchrow(
            "SELECT * FROM kb_entity_merge_lineage WHERE lineage_id = $1 FOR UPDATE", lineage_id
        )
        if not r:
            return None
        return MergeLineageRecord(
            lineage_id=int(r["lineage_id"]),
            action_type=r["action_type"],
            source_entity_id=r["source_entity_id"],
            target_entity_id=r["target_entity_id"],
            affected_fact_ids=list(r["affected_fact_ids"] or []),
            prev_entity_status=r["prev_entity_status"],
            parent_merge_id=int(r["parent_merge_id"]) if r["parent_merge_id"] is not None else None,
            operator_id=r["operator_id"],
            reason=r["reason"],
            commit_lsn=str(r["commit_lsn"]),
            created_at=r["created_at"],
        )

    async def has_split_for_merge(self, parent_merge_id: int) -> bool:
        val = await self._conn.fetchval(
            "SELECT 1 FROM kb_entity_merge_lineage WHERE parent_merge_id = $1 AND action_type = 'SPLIT'",
            parent_merge_id,
        )
        return val is not None

    async def find_latest_merge_for_source(self, source_entity_id: str) -> MergeLineageRecord | None:
        r = await self._conn.fetchrow(
            """
            SELECT m.* FROM kb_entity_merge_lineage m
            WHERE m.source_entity_id = $1 AND m.action_type = 'MERGE'
              AND NOT EXISTS (
                  SELECT 1 FROM kb_entity_merge_lineage s
                  WHERE s.parent_merge_id = m.lineage_id AND s.action_type = 'SPLIT'
              )
            ORDER BY m.lineage_id DESC LIMIT 1
            """,
            source_entity_id,
        )
        if not r:
            return None
        return MergeLineageRecord(
            lineage_id=int(r["lineage_id"]),
            action_type=r["action_type"],
            source_entity_id=r["source_entity_id"],
            target_entity_id=r["target_entity_id"],
            affected_fact_ids=list(r["affected_fact_ids"] or []),
            prev_entity_status=r["prev_entity_status"],
            parent_merge_id=None,
            operator_id=r["operator_id"],
            reason=r["reason"],
            commit_lsn=str(r["commit_lsn"]),
            created_at=r["created_at"],
        )

    async def get_document(self, doc_id: str) -> DocumentRecord | None:
        r = await self._conn.fetchrow(
            "SELECT * FROM kb_documents WHERE doc_id = $1 FOR UPDATE", doc_id
        )
        return _row_to_doc(r) if r else None

    async def get_document_ro(self, doc_id: str) -> DocumentRecord | None:
        r = await self._conn.fetchrow(
            "SELECT * FROM kb_documents WHERE doc_id = $1", doc_id
        )
        return _row_to_doc(r) if r else None

    async def find_document_by_policy_entity_id(self, entity_id: str) -> DocumentRecord | None:
        if not entity_id.startswith(("ent_doc_", "ent_cls_")):
            return None

        async def _query() -> DocumentRecord | None:
            if entity_id.startswith("ent_doc_"):
                r = await self._conn.fetchrow(
                    """
                    SELECT * FROM kb_documents
                    WHERE ('ent_doc_' || substr(encode(sha256(convert_to('PolicyDoc|' || doc_id, 'UTF8')), 'hex'), 1, 32)) = $1
                    LIMIT 1
                    """,
                    entity_id,
                )
                return _row_to_doc(r) if r else None
            r = await self._conn.fetchrow(
                """
                SELECT d.* FROM kb_chunks c
                JOIN kb_documents d ON d.doc_id = c.doc_id
                WHERE ('ent_cls_' || substr(encode(sha256(convert_to('Clause|' || c.doc_id || '|' || c.section_path, 'UTF8')), 'hex'), 1, 32)) = $1
                LIMIT 1
                """,
                entity_id,
            )
            return _row_to_doc(r) if r else None

        tx_factory = getattr(self._conn, "transaction", None)
        try:
            if callable(tx_factory):
                async with tx_factory():
                    return await _query()
            return await _query()
        except Exception:
            return None

    async def find_documents_by_no_or_title(self, token: str) -> list[DocumentRecord]:
        rows = await self._conn.fetch(
            "SELECT * FROM kb_documents WHERE doc_no = $1 OR doc_title = $1", token
        )
        return [_row_to_doc(r) for r in rows]

    async def upsert_document(self, doc: DocumentRecord) -> None:
        await self._conn.execute(
            """
            INSERT INTO kb_documents (
                doc_id, doc_title, masked_doc_title, doc_no, doc_category,
                provenance_type, visibility_tier, org_code, acl_roles,
                ocr_confidence, ingest_status, publish_date, valid_from, valid_to,
                content_uri, content_sha256, ingested_at, invalidated_at
            ) VALUES (
                $1, $2, $3, $4, $5,
                $6, $7, $8, $9,
                $10, $11, $12, $13, $14,
                $15, $16, $17, $18
            )
            ON CONFLICT (doc_id) DO UPDATE SET
                doc_title = EXCLUDED.doc_title,
                masked_doc_title = EXCLUDED.masked_doc_title,
                doc_no = EXCLUDED.doc_no,
                doc_category = EXCLUDED.doc_category,
                provenance_type = EXCLUDED.provenance_type,
                visibility_tier = EXCLUDED.visibility_tier,
                org_code = EXCLUDED.org_code,
                acl_roles = EXCLUDED.acl_roles,
                ocr_confidence = EXCLUDED.ocr_confidence,
                ingest_status = EXCLUDED.ingest_status,
                publish_date = EXCLUDED.publish_date,
                valid_from = EXCLUDED.valid_from,
                valid_to = EXCLUDED.valid_to,
                content_uri = EXCLUDED.content_uri,
                content_sha256 = EXCLUDED.content_sha256,
                invalidated_at = EXCLUDED.invalidated_at
            """,
            doc.doc_id,
            doc.doc_title,
            doc.masked_doc_title,
            doc.doc_no,
            doc.doc_category,
            doc.provenance_type,
            doc.visibility_tier,
            doc.org_code,
            doc.acl_roles,
            doc.ocr_confidence,
            doc.ingest_status,
            doc.publish_date,
            doc.valid_from,
            doc.valid_to,
            doc.content_uri,
            doc.content_sha256,
            doc.ingested_at,
            doc.invalidated_at,
        )

    async def list_chunks_by_doc(self, doc_id: str, active_only: bool = False) -> list[ChunkRecord]:
        sql = "SELECT * FROM kb_chunks WHERE doc_id = $1"
        if active_only:
            sql += " AND is_active = TRUE"
        sql += " FOR UPDATE"
        rows = await self._conn.fetch(sql, doc_id)
        return [_row_to_chunk(r) for r in rows]

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        rows = await self._conn.fetch(
            "SELECT * FROM kb_chunks WHERE chunk_id = ANY($1::varchar[])", chunk_ids
        )
        return {r["chunk_id"]: _row_to_chunk(r) for r in rows}

    async def upsert_chunk(self, chunk: ChunkRecord) -> None:
        tsv_expr = " ".join(f"'{tok.replace(chr(39), '')}'" for tok in chunk.tsv_tokens)
        await self._conn.execute(
            """
            INSERT INTO kb_chunks (
                chunk_id, doc_id, parent_chunk_id, prev_chunk_id, chunk_type,
                page_no, section_path, raw_text, contextualized_text, table_coord_meta,
                tsv_tokens, doc_category, org_code, visibility_tier, acl_roles,
                is_active, valid_from, valid_to, ver_tli, ver_lsn, ver_seq
            ) VALUES (
                $1, $2, $3, $4, $5,
                $6, $7, $8, $9, $10::jsonb,
                to_tsvector('simple', $11), $12, $13, $14, $15,
                $16, $17, $18, $19, $20::pg_lsn, $21
            )
            ON CONFLICT (chunk_id) DO UPDATE SET
                parent_chunk_id = EXCLUDED.parent_chunk_id,
                prev_chunk_id = EXCLUDED.prev_chunk_id,
                chunk_type = EXCLUDED.chunk_type,
                page_no = EXCLUDED.page_no,
                section_path = EXCLUDED.section_path,
                raw_text = EXCLUDED.raw_text,
                contextualized_text = EXCLUDED.contextualized_text,
                table_coord_meta = EXCLUDED.table_coord_meta,
                tsv_tokens = EXCLUDED.tsv_tokens,
                doc_category = EXCLUDED.doc_category,
                org_code = EXCLUDED.org_code,
                visibility_tier = EXCLUDED.visibility_tier,
                acl_roles = EXCLUDED.acl_roles,
                is_active = EXCLUDED.is_active,
                valid_from = EXCLUDED.valid_from,
                valid_to = EXCLUDED.valid_to,
                ver_tli = EXCLUDED.ver_tli,
                ver_lsn = EXCLUDED.ver_lsn,
                ver_seq = EXCLUDED.ver_seq
            """,
            chunk.chunk_id,
            chunk.doc_id,
            chunk.parent_chunk_id,
            chunk.prev_chunk_id,
            chunk.chunk_type,
            chunk.page_no,
            chunk.section_path,
            chunk.raw_text,
            chunk.contextualized_text,
            json.dumps(chunk.table_coord_meta, ensure_ascii=False) if chunk.table_coord_meta else None,
            tsv_expr or chunk.contextualized_text,
            chunk.doc_category,
            chunk.org_code,
            chunk.visibility_tier,
            chunk.acl_roles,
            chunk.is_active,
            chunk.valid_from,
            chunk.valid_to,
            chunk.ver_tli,
            chunk.ver_lsn,
            chunk.ver_seq,
        )

    async def enqueue_review(
        self,
        doc_id: str | None,
        chunk_id: str | None,
        candidate_json: dict[str, Any],
        nli_score: float | None,
        trigger_reason: str,
    ) -> ReviewQueueRecord:
        cand_text = json.dumps(candidate_json, sort_keys=True, ensure_ascii=False)
        if doc_id and chunk_id:
            existing = await self._conn.fetchrow(
                """
                SELECT * FROM kb_extract_review_queue
                WHERE doc_id = $1 AND chunk_id = $2 AND md5(candidate_json::text) = md5($3::jsonb::text)
                LIMIT 1
                """,
                doc_id,
                chunk_id,
                cand_text,
            )
            if existing:
                return ReviewQueueRecord(
                    review_id=int(existing["review_id"]),
                    doc_id=existing["doc_id"],
                    chunk_id=existing["chunk_id"],
                    candidate_json=json.loads(existing["candidate_json"])
                    if isinstance(existing["candidate_json"], str)
                    else dict(existing["candidate_json"]),
                    nli_score=float(existing["nli_score"]) if existing["nli_score"] is not None else None,
                    trigger_reason=existing["trigger_reason"],
                    status=existing["status"],
                    created_at=existing["created_at"],
                )
        r = await self._conn.fetchrow(
            """
            INSERT INTO kb_extract_review_queue (
                doc_id, chunk_id, candidate_json, nli_score, trigger_reason, status
            ) VALUES ($1, $2, $3::jsonb, $4, $5, 'PENDING')
            RETURNING *
            """,
            doc_id,
            chunk_id,
            cand_text,
            nli_score,
            trigger_reason,
        )
        return ReviewQueueRecord(
            review_id=int(r["review_id"]),
            doc_id=r["doc_id"],
            chunk_id=r["chunk_id"],
            candidate_json=candidate_json,
            nli_score=nli_score,
            trigger_reason=trigger_reason,
            status=r["status"],
            created_at=r["created_at"],
        )

    async def get_review_item(self, review_id: int) -> ReviewQueueRecord | None:
        r = await self._conn.fetchrow(
            "SELECT * FROM kb_extract_review_queue WHERE review_id = $1 FOR UPDATE", review_id
        )
        if not r:
            return None
        cjson = r["candidate_json"]
        return ReviewQueueRecord(
            review_id=int(r["review_id"]),
            doc_id=r["doc_id"],
            chunk_id=r["chunk_id"],
            candidate_json=json.loads(cjson) if isinstance(cjson, str) else dict(cjson),
            nli_score=float(r["nli_score"]) if r["nli_score"] is not None else None,
            trigger_reason=r["trigger_reason"],
            status=r["status"],
            created_at=r["created_at"],
        )

    async def update_review_status(self, review_id: int, status: str) -> None:
        if self._cdc_mode == "outbox" and not self._lsn_anchored:
            await self.prepare_lsn_anchor()
        await self._conn.execute(
            "UPDATE kb_extract_review_queue SET status = $2 WHERE review_id = $1",
            review_id,
            status,
        )

    async def emit_cdc_event(self, envelope: CdcEventEnvelope) -> None:
        if self._cdc_mode == "outbox":
            if not self._lsn_anchored:
                await self.prepare_lsn_anchor()
            scn = self._cached_scn or decode_lsn_hex(envelope.lsn_hex).ver_lsn_int
            if self._cached_scn is not None and envelope.ver_lsn != self._cached_lsn:
                re_hex = encode_lsn_hex(self._cached_tli, self._cached_lsn, envelope.ver_seq)
                re_id = (
                    f"evt_{re_hex}"
                    if envelope.event_id.startswith("evt_")
                    else envelope.event_id
                )
                envelope = replace(
                    envelope,
                    event_id=re_id,
                    ver_tli=self._cached_tli,
                    ver_lsn=self._cached_lsn,
                    lsn_hex=re_hex,
                )
            text = json.dumps(envelope.to_dict(), ensure_ascii=False)
            await self._conn.execute(
                """
                INSERT INTO kb_outbox_events (
                    created_date, commit_scn, tx_op_seq, routing_key, event_type, payload
                ) VALUES (CURRENT_DATE, $1, $2, $3, $4, $5::jsonb)
                """,
                scn,
                envelope.ver_seq,
                envelope.routing_key,
                envelope.event_type,
                text,
            )
        else:
            text = json.dumps(envelope.to_dict(), ensure_ascii=False)
            await self._conn.execute(
                "SELECT pg_logical_emit_message(true, 'kb_cdc'::text, $1::text)", text
            )

    async def upsert_step_journal(self, record: StepJournalRecord) -> None:
        await self._conn.execute(
            """
            INSERT INTO kb_ingestion_step_journal (
                doc_id, step_name, content_sha256, step_status, artifact_payload, updated_at
            ) VALUES ($1, $2, $3, $4, $5::jsonb, $6)
            ON CONFLICT (doc_id, step_name, content_sha256) DO UPDATE SET
                step_status = EXCLUDED.step_status,
                artifact_payload = EXCLUDED.artifact_payload,
                updated_at = EXCLUDED.updated_at
            """,
            record.doc_id,
            record.step_name,
            record.content_sha256,
            record.step_status,
            json.dumps(record.artifact_payload, ensure_ascii=False)
            if record.artifact_payload is not None
            else None,
            record.updated_at,
        )

    async def mark_idempotency_completed(
        self,
        created_date: date,
        idempotency_key: str,
        http_status: int,
        response_json: dict[str, Any],
    ) -> None:
        await self._conn.execute(
            """
            UPDATE kb_idempotency_keys
            SET lock_status = 'COMPLETED', http_status = $3, response_json = $4::jsonb
            WHERE created_date = $1 AND idempotency_key = $2
            """,
            created_date,
            idempotency_key,
            http_status,
            json.dumps(response_json, ensure_ascii=False),
        )


class PostgresRelationalStore:
    """Production PostgreSQL 16 + pgvector primary/replica store."""

    def __init__(
        self,
        primary_pool: asyncpg.Pool,
        replica_pools: list[asyncpg.Pool] | None = None,
        cdc_mode: str = "pg_logical",
    ) -> None:
        self._primary = primary_pool
        self._replicas = replica_pools or []
        self._replica_rr_cursor: int = 0
        self._cdc_mode = cdc_mode
        self._partition_mgr = PostgresPartitionManager(primary_pool)
        self._last_flush_lsn_hex = ZERO_LSN_HEX
        self._last_replica_lsn_hex = ZERO_LSN_HEX
        self._lsn_history: list[tuple[int, str]] = []
        self._last_lsn_probe_ms: int = 0
        self._ontology_cache: tuple[float, dict[str, OntologySchemaRule]] | None = None
        self._all_ontology_rels_cache: tuple[float, list[str]] | None = None

    def invalidate_ontology_cache(self) -> None:
        self._ontology_cache = None
        self._all_ontology_rels_cache = None

    def _record_flush_lsn(self, now_ms: int, lsn_hex: str) -> None:
        norm_hex = lsn_hex.strip().upper()
        if compare_lsn_hex(norm_hex, self._last_flush_lsn_hex) <= 0:
            return
        self._last_flush_lsn_hex = norm_hex
        self._lsn_history.append((now_ms, norm_hex))
        if len(self._lsn_history) > 4096:
            del self._lsn_history[:-2048]

    def current_flush_lsn_hex(self) -> str:
        return self._last_flush_lsn_hex

    def cutoff_lsn_hex(self, quiet_window_ms: int = 0) -> str:
        if quiet_window_ms <= 0:
            return self._last_flush_lsn_hex
        target_ms = int(time.time() * 1000) - int(quiet_window_ms)
        eligible = [lhex for ts, lhex in self._lsn_history if ts <= target_ms]
        return eligible[-1] if eligible else ZERO_LSN_HEX

    def replica_replay_lsn_hex(self) -> str:
        return self._last_replica_lsn_hex

    @staticmethod
    async def _query_committed_outbox_scn(conn: asyncpg.Connection) -> int:
        recent_scn = await conn.fetchval(
            "SELECT COALESCE(MAX(commit_scn), 0) FROM kb_outbox_events WHERE created_date >= CURRENT_DATE - 1"
        )
        best = int(recent_scn or 0)
        if best <= 0:
            full_scn = await conn.fetchval(
                "SELECT COALESCE(MAX(commit_scn), 0) FROM kb_outbox_events"
            )
            best = max(best, int(full_scn or 0))
        try:
            cur_scn = await conn.fetchval(
                "SELECT COALESCE(MAX(last_scn), 0) FROM kb_outbox_consumer_cursor"
            )
            best = max(best, int(cur_scn or 0))
        except Exception as exc:
            logging.getLogger(__name__).debug(
                "kb_outbox_consumer_cursor probe skipped during SCN check: %s", exc
            )
        return best

    async def refresh_lsn_watermarks(self, min_interval_ms: int = 50) -> None:
        """Probe primary WAL flush LSN and min replica WAL replay LSN for read-after-write routing."""
        now_ms = int(time.time() * 1000)
        if now_ms - self._last_lsn_probe_ms < min_interval_ms:
            return
        self._last_lsn_probe_ms = now_ms
        try:
            async with self._primary.acquire() as conn:
                if self._cdc_mode == "outbox":
                    scn = await self._query_committed_outbox_scn(conn)
                    self._record_flush_lsn(
                        now_ms,
                        ZERO_LSN_HEX
                        if scn <= 0
                        else encode_lsn_hex(1, int_to_pg_lsn(scn), 0xFFFFF),
                    )
                else:
                    row = await conn.fetchrow(
                        "SELECT timeline_id, pg_current_wal_flush_lsn()::text AS lsn FROM pg_control_checkpoint()"
                    )
                    if row and row["lsn"]:
                        self._record_flush_lsn(
                            now_ms,
                            encode_lsn_hex(int(row["timeline_id"]), str(row["lsn"]), 0xFFFFF),
                        )
            if not self._replicas:
                self._last_replica_lsn_hex = self._last_flush_lsn_hex
            else:
                rep_lsns: list[str] = []
                for rpool in self._replicas:
                    async with rpool.acquire() as rconn:
                        if self._cdc_mode == "outbox":
                            rval = await self._query_committed_outbox_scn(rconn)
                            rep_lsns.append(
                                ZERO_LSN_HEX
                                if rval <= 0
                                else encode_lsn_hex(1, int_to_pg_lsn(rval), 0xFFFFF)
                            )
                        else:
                            rrow = await rconn.fetchrow(
                                """
                                SELECT timeline_id,
                                       CASE
                                           WHEN pg_is_in_recovery() THEN pg_last_wal_replay_lsn()::text
                                           ELSE pg_current_wal_flush_lsn()::text
                                       END AS lsn
                                FROM pg_control_checkpoint()
                                """
                            )
                            if rrow and rrow["lsn"]:
                                rep_lsns.append(
                                    encode_lsn_hex(
                                        int(rrow["timeline_id"]), str(rrow["lsn"]), 0xFFFFF
                                    )
                                )
                            else:
                                rep_lsns.append(ZERO_LSN_HEX)
                cand_min_rep = (
                    min(rep_lsns, key=lambda h: decode_lsn_hex(h))
                    if rep_lsns
                    else ZERO_LSN_HEX
                )
                if compare_lsn_hex(cand_min_rep, self._last_replica_lsn_hex) > 0:
                    self._last_replica_lsn_hex = cand_min_rep
        except Exception as exc:
            logging.getLogger(__name__).debug("Watermark LSN probe skipped: %s", exc)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[PostgresTxSession]:
        async with self._primary.acquire() as conn:
            async with conn.transaction(isolation="read_committed"):
                session = PostgresTxSession(conn, cdc_mode=self._cdc_mode)
                if self._cdc_mode != "outbox":
                    await session.prepare_lsn_anchor()
                yield session
                if session._lsn_allocated:
                    if not session._lsn_anchored:
                        await session.prepare_lsn_anchor()
                    self._record_flush_lsn(
                        int(time.time() * 1000), session.allocate_lsn(0xFFFFF)[3]
                    )

    async def acquire_idempotency_lease(
        self,
        idempotency_key: str,
        request_sha256: str,
        lease_seconds: int,
    ) -> tuple[str, IdempotencyRecord]:
        now = datetime.now(UTC)
        locked_until = now + timedelta(seconds=lease_seconds)
        async with self._primary.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                    idempotency_key,
                )
                row = await conn.fetchrow(
                    """
                    SELECT * FROM kb_idempotency_keys
                    WHERE created_date IN (CURRENT_DATE - 1, CURRENT_DATE)
                      AND idempotency_key = $1
                    ORDER BY created_date DESC
                    LIMIT 1
                    """,
                    idempotency_key,
                )
                if row is None:
                    ins = await conn.fetchrow(
                        """
                        INSERT INTO kb_idempotency_keys (
                            created_date, idempotency_key, request_sha256, lock_status, locked_until, created_at
                        ) VALUES (CURRENT_DATE, $1, $2, 'IN_PROGRESS', $3, $4)
                        RETURNING *
                        """,
                        idempotency_key,
                        request_sha256,
                        locked_until,
                        now,
                    )
                    return "ACQUIRED", IdempotencyRecord(
                        created_date=ins["created_date"],
                        idempotency_key=ins["idempotency_key"],
                        request_sha256=ins["request_sha256"],
                        lock_status=ins["lock_status"],
                        locked_until=ins["locked_until"],
                        http_status=None,
                        response_json=None,
                        created_at=ins["created_at"],
                    )

                if row["request_sha256"] != request_sha256:
                    raise KanonError(
                        code=ErrorCode.IDEMPOTENCY_PAYLOAD_MISMATCH,
                        message="Idempotency-Key payload SHA-256 does not match existing record.",
                    )

                rjson = row["response_json"]
                rec = IdempotencyRecord(
                    created_date=row["created_date"],
                    idempotency_key=row["idempotency_key"],
                    request_sha256=row["request_sha256"],
                    lock_status=row["lock_status"],
                    locked_until=row["locked_until"],
                    http_status=row["http_status"],
                    response_json=json.loads(rjson) if isinstance(rjson, str) else rjson,
                    created_at=row["created_at"],
                )
                if rec.lock_status == "COMPLETED":
                    return "COMPLETED", rec
                if rec.locked_until > now:
                    raise KanonError(
                        code=ErrorCode.IDEMPOTENCY_CONFLICT_IN_PROGRESS,
                        message="Idempotency-Key is currently held by an active execution lease.",
                        details={"locked_until": rec.locked_until.isoformat()},
                        headers={"Retry-After": "2"},
                    )
                await conn.execute(
                    """
                    UPDATE kb_idempotency_keys
                    SET locked_until = $3
                    WHERE created_date = $1 AND idempotency_key = $2
                    """,
                    rec.created_date,
                    idempotency_key,
                    locked_until,
                )
                rec.locked_until = locked_until
                return "ACQUIRED", rec

    async def release_idempotency_lease(self, created_date: date, idempotency_key: str) -> None:
        async with self._primary.acquire() as conn:
            await conn.execute(
                """
                DELETE FROM kb_idempotency_keys
                WHERE created_date = $1 AND idempotency_key = $2 AND lock_status = 'IN_PROGRESS'
                """,
                created_date,
                idempotency_key,
            )

    async def count_active_facts(self) -> int:
        async with self._read_pool().acquire() as conn:
            val = await conn.fetchval(
                "SELECT count(*) FROM kb_canonical_facts WHERE valid_to IS NULL AND is_masked = FALSE"
            )
            return int(val or 0)

    async def list_active_ontology_rules(self) -> dict[str, OntologySchemaRule]:
        now_mono = time.monotonic()
        if self._ontology_cache is not None and now_mono < self._ontology_cache[0]:
            return copy.deepcopy(self._ontology_cache[1])
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch("SELECT * FROM kb_ontology_schemas WHERE is_active = TRUE")
        out: dict[str, OntologySchemaRule] = {}
        for r in rows:
            schema = r["extract_json_schema"]
            out[r["rel_type"]] = OntologySchemaRule(
                ontology_version=r["ontology_version"],
                rel_type=r["rel_type"],
                allowed_subj_types=list(r["allowed_subj_types"]),
                allowed_obj_types=list(r["allowed_obj_types"]),
                exclusivity_policy=r["exclusivity_policy"],
                ppr_edge_weight=float(r["ppr_edge_weight"]),
                extract_json_schema=json.loads(schema) if isinstance(schema, str) else dict(schema),
                nli_hypothesis_tpl=r["nli_hypothesis_tpl"],
                is_active=True,
            )
        self._ontology_cache = (now_mono + 60.0, copy.deepcopy(out))
        return out

    async def list_all_ontology_rel_types(self) -> list[str]:
        all_cache: tuple[float, list[str]] | None = getattr(self, "_all_ontology_rels_cache", None)
        now_mono = time.monotonic()
        if all_cache is not None and now_mono < all_cache[0]:
            return list(all_cache[1])
        try:
            async with self._read_pool().acquire() as conn:
                rows = await conn.fetch("SELECT DISTINCT rel_type FROM kb_ontology_schemas")
            rels = sorted(
                {
                    *ALL_ACTIVE_REL_TYPES,
                    *(
                        str(r["rel_type"])
                        for r in rows
                        if isinstance(r.get("rel_type"), str) and str(r["rel_type"])
                    ),
                }
            )
        except Exception:
            active = await self.list_active_ontology_rules()
            rels = sorted({*ALL_ACTIVE_REL_TYPES, *active.keys()})
        self._all_ontology_rels_cache = (now_mono + 60.0, list(rels))
        return rels

    async def list_stuck_queued_documents(
        self,
        older_than: datetime,
        limit: int = 100,
        *,
        parsing_older_than: datetime | None = None,
    ) -> list[DocumentRecord]:
        async with self._primary.acquire() as conn:
            if parsing_older_than is None:
                rows = await conn.fetch(
                    """
                    SELECT * FROM kb_documents
                    WHERE ingest_status = 'QUEUED' AND ingested_at <= $1
                    ORDER BY ingested_at ASC
                    LIMIT $2
                    """,
                    older_than,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT d.*
                    FROM kb_documents d
                    WHERE (d.ingest_status = 'QUEUED' AND d.ingested_at <= $1)
                       OR (
                           d.ingest_status = 'PARSING'
                           AND COALESCE(
                               (SELECT MAX(j.updated_at)
                                FROM kb_ingestion_step_journal j
                                WHERE j.doc_id = d.doc_id
                                  AND j.content_sha256 = d.content_sha256),
                               d.ingested_at
                           ) <= $2
                       )
                    ORDER BY d.ingested_at ASC
                    LIMIT $3
                    """,
                    older_than,
                    parsing_older_than,
                    limit,
                )
        return [_row_to_doc(r) for r in rows]

    async def list_company_dictionary_terms(self, limit: int = 5000) -> list[str]:
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT canonical_name, normalized_aliases
                FROM kb_entities
                WHERE entity_type = 'Company' AND entity_status <> 'MERGED'
                LIMIT $1
                """,
                limit,
            )
        terms: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for cand in (r["canonical_name"], *(r["normalized_aliases"] or [])):
                t = str(cand).strip()
                if (
                    len(t) >= 2
                    and not t.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
                    and t not in seen
                ):
                    seen.add(t)
                    terms.append(t)
                    if len(terms) >= limit:
                        return terms
        return terms

    async def list_step_journals(self, doc_id: str, content_sha256: str) -> dict[str, StepJournalRecord]:
        async with self._primary.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM kb_ingestion_step_journal WHERE doc_id = $1 AND content_sha256 = $2",
                doc_id,
                content_sha256,
            )
        out: dict[str, StepJournalRecord] = {}
        for r in rows:
            ap = r["artifact_payload"]
            out[r["step_name"]] = StepJournalRecord(
                doc_id=r["doc_id"],
                step_name=r["step_name"],
                content_sha256=r["content_sha256"],
                step_status=r["step_status"],
                artifact_payload=json.loads(ap) if isinstance(ap, str) else ap,
                updated_at=r["updated_at"],
            )
        return out

    async def upsert_step_journal(self, record: StepJournalRecord) -> None:
        async with self._primary.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO kb_ingestion_step_journal (
                    doc_id, step_name, content_sha256, step_status, artifact_payload, updated_at
                ) VALUES ($1, $2, $3, $4, $5::jsonb, $6)
                ON CONFLICT (doc_id, step_name, content_sha256) DO UPDATE SET
                    step_status = EXCLUDED.step_status,
                    artifact_payload = EXCLUDED.artifact_payload,
                    updated_at = EXCLUDED.updated_at
                """,
                record.doc_id,
                record.step_name,
                record.content_sha256,
                record.step_status,
                json.dumps(record.artifact_payload, ensure_ascii=False)
                if record.artifact_payload is not None
                else None,
                record.updated_at,
            )

    async def ensure_embedding_model_partition(
        self, model_id: str, *, build_indexes: bool = True
    ) -> None:
        await self._partition_mgr.create_vector_model_partitions(
            model_id, build_indexes=build_indexes
        )

    async def build_embedding_model_indexes(self, model_id: str) -> None:
        await self._partition_mgr.build_vector_partition_indexes(model_id)

    async def drop_embedding_model_partition(self, model_id: str) -> None:
        await self._partition_mgr.detach_and_drop_vector_model_partitions(model_id)

    async def upsert_chunk_embeddings(
        self, records: list[ChunkEmbeddingRecord], force_overwrite: bool = False
    ) -> int:
        if not records:
            return 0
        cmp_op = ">=" if force_overwrite else ">"
        sql = f"""
        INSERT INTO kb_chunk_embeddings (
            model_id, chunk_id, embedding, doc_category, org_code,
            visibility_tier, acl_roles, is_active, ver_tli, ver_lsn, ver_seq, updated_at
        ) VALUES (
            $1, $2, $3::vector, $4, $5, $6, $7, $8, $9, $10::pg_lsn, $11, $12
        )
        ON CONFLICT (model_id, chunk_id) DO UPDATE SET
            embedding = EXCLUDED.embedding,
            doc_category = EXCLUDED.doc_category,
            org_code = EXCLUDED.org_code,
            visibility_tier = EXCLUDED.visibility_tier,
            acl_roles = EXCLUDED.acl_roles,
            is_active = EXCLUDED.is_active,
            ver_tli = EXCLUDED.ver_tli,
            ver_lsn = EXCLUDED.ver_lsn,
            ver_seq = EXCLUDED.ver_seq,
            updated_at = EXCLUDED.updated_at
        WHERE (EXCLUDED.ver_tli, EXCLUDED.ver_lsn, EXCLUDED.ver_seq)
              {cmp_op} (kb_chunk_embeddings.ver_tli, kb_chunk_embeddings.ver_lsn, kb_chunk_embeddings.ver_seq)
        """
        applied = 0
        async with self._primary.acquire() as conn:
            for r in records:
                tag = await conn.execute(
                    sql,
                    r.model_id,
                    r.chunk_id,
                    _vec_to_pg(r.embedding),
                    r.doc_category,
                    r.org_code,
                    r.visibility_tier,
                    r.acl_roles,
                    r.is_active,
                    r.ver_tli,
                    r.ver_lsn,
                    r.ver_seq,
                    r.updated_at,
                )
                if not tag.endswith(" 0"):
                    applied += 1
        return applied

    async def update_chunk_embedding_scalars(
        self,
        model_ids: list[str],
        chunk_id: str,
        *,
        is_active: bool | None,
        doc_category: str | None,
        org_code: str | None,
        visibility_tier: str | None,
        acl_roles: list[str] | None,
        ver_tli: int,
        ver_lsn: str,
        ver_seq: int,
        force_overwrite: bool = False,
    ) -> int:
        cmp_op = "<=" if force_overwrite else "<"
        async with self._primary.acquire() as conn:
            tag = await conn.execute(
                f"""
                UPDATE kb_chunk_embeddings
                SET is_active = COALESCE($3, is_active),
                    doc_category = COALESCE($4, doc_category),
                    org_code = COALESCE($5, org_code),
                    visibility_tier = COALESCE($6, visibility_tier),
                    acl_roles = COALESCE($7, acl_roles),
                    ver_tli = $8, ver_lsn = $9::pg_lsn, ver_seq = $10, updated_at = now()
                WHERE model_id = ANY($1::varchar[]) AND chunk_id = $2
                  AND (ver_tli, ver_lsn, ver_seq) {cmp_op} ($8, $9::pg_lsn, $10)
                """,
                model_ids,
                chunk_id,
                is_active,
                doc_category,
                org_code,
                visibility_tier,
                acl_roles,
                ver_tli,
                ver_lsn,
                ver_seq,
            )
            return int(tag.split()[-1])

    async def upsert_graph_embeddings(
        self, records: list[GraphEmbeddingRecord], force_overwrite: bool = False
    ) -> int:
        if not records:
            return 0
        cmp_op = ">=" if force_overwrite else ">"
        sql = f"""
        INSERT INTO kb_graph_embeddings (
            model_id, target_type, target_id, semantic_text, embedding,
            type_filter_code, visibility_tier, owner_org_codes, acl_roles,
            is_active, ver_tli, ver_lsn, ver_seq, updated_at, entity_status
        ) VALUES (
            $1, $2, $3, $4, $5::vector, $6, $7, $8, $9, $10, $11, $12::pg_lsn, $13, $14, $15
        )
        ON CONFLICT (model_id, target_type, target_id) DO UPDATE SET
            semantic_text = EXCLUDED.semantic_text,
            embedding = EXCLUDED.embedding,
            type_filter_code = EXCLUDED.type_filter_code,
            visibility_tier = EXCLUDED.visibility_tier,
            owner_org_codes = EXCLUDED.owner_org_codes,
            acl_roles = EXCLUDED.acl_roles,
            is_active = EXCLUDED.is_active,
            ver_tli = EXCLUDED.ver_tli,
            ver_lsn = EXCLUDED.ver_lsn,
            ver_seq = EXCLUDED.ver_seq,
            updated_at = EXCLUDED.updated_at,
            entity_status = EXCLUDED.entity_status
        WHERE (EXCLUDED.ver_tli, EXCLUDED.ver_lsn, EXCLUDED.ver_seq)
              {cmp_op} (kb_graph_embeddings.ver_tli, kb_graph_embeddings.ver_lsn, kb_graph_embeddings.ver_seq)
        """
        applied = 0
        async with self._primary.acquire() as conn:
            for r in records:
                tag = await conn.execute(
                    sql,
                    r.model_id,
                    r.target_type,
                    r.target_id,
                    r.semantic_text,
                    _vec_to_pg(r.embedding),
                    r.type_filter_code,
                    r.visibility_tier,
                    r.owner_org_codes,
                    r.acl_roles,
                    r.is_active,
                    r.ver_tli,
                    r.ver_lsn,
                    r.ver_seq,
                    r.updated_at,
                    r.entity_status,
                )
                if not tag.endswith(" 0"):
                    applied += 1
        return applied

    async def update_graph_embedding_scalars(
        self,
        model_ids: list[str],
        target_type: str,
        target_id: str,
        *,
        is_active: bool | None,
        visibility_tier: str | None,
        owner_org_codes: list[str] | None,
        acl_roles: list[str] | None,
        ver_tli: int,
        ver_lsn: str,
        ver_seq: int,
        force_overwrite: bool = False,
        entity_status: str | None = None,
    ) -> int:
        cmp_op = "<=" if force_overwrite else "<"
        async with self._primary.acquire() as conn:
            tag = await conn.execute(
                f"""
                UPDATE kb_graph_embeddings
                SET is_active = COALESCE($4, is_active),
                    visibility_tier = COALESCE($5, visibility_tier),
                    owner_org_codes = COALESCE($6, owner_org_codes),
                    acl_roles = COALESCE($7, acl_roles),
                    entity_status = COALESCE($11, entity_status),
                    ver_tli = $8, ver_lsn = $9::pg_lsn, ver_seq = $10, updated_at = now()
                WHERE model_id = ANY($1::varchar[]) AND target_type = $2 AND target_id = $3
                  AND (ver_tli, ver_lsn, ver_seq) {cmp_op} ($8, $9::pg_lsn, $10)
                """,
                model_ids,
                target_type,
                target_id,
                is_active,
                visibility_tier,
                owner_org_codes,
                acl_roles,
                ver_tli,
                ver_lsn,
                ver_seq,
                entity_status,
            )
            return int(tag.split()[-1])

    async def list_active_communities(
        self, doc_category: str | None = None, level: int | None = None
    ) -> list[CommunityRecord]:
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM kb_topic_communities
                WHERE is_active = TRUE
                  AND ($1::varchar IS NULL OR doc_category = $1)
                  AND ($2::smallint IS NULL OR community_level = $2)
                """,
                doc_category,
                level,
            )
        return [
            CommunityRecord(
                community_id=r["community_id"],
                parent_community_id=r["parent_community_id"],
                community_level=int(r["community_level"]),
                doc_category=r["doc_category"],
                community_label=r["community_label"],
                keyword_tags=list(r["keyword_tags"] or []),
                core_entity_ids=list(r["core_entity_ids"] or []),
                relation_stats=json.loads(r["relation_stats"])
                if isinstance(r["relation_stats"], str)
                else dict(r["relation_stats"] or {}),
                member_chunk_ids=list(r["member_chunk_ids"] or []),
                rep_chunk_ids=list(r["rep_chunk_ids"] or []),
                member_count=int(r["member_count"]),
                is_active=bool(r["is_active"]),
                ver_tli=int(r["ver_tli"]),
                ver_lsn=str(r["ver_lsn"]),
                ver_seq=int(r["ver_seq"]),
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    @staticmethod
    async def _upsert_community_on_conn(
        conn: asyncpg.Connection, community: CommunityRecord
    ) -> None:
        await conn.execute(
            """
            INSERT INTO kb_topic_communities (
                community_id, parent_community_id, community_level, doc_category,
                community_label, keyword_tags, core_entity_ids, relation_stats,
                member_chunk_ids, rep_chunk_ids, member_count, is_active,
                ver_tli, ver_lsn, ver_seq, updated_at
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11, $12,
                $13, $14::pg_lsn, $15, $16
            )
            ON CONFLICT (community_id) DO UPDATE SET
                parent_community_id = EXCLUDED.parent_community_id,
                community_label = EXCLUDED.community_label,
                keyword_tags = EXCLUDED.keyword_tags,
                core_entity_ids = EXCLUDED.core_entity_ids,
                relation_stats = EXCLUDED.relation_stats,
                member_chunk_ids = EXCLUDED.member_chunk_ids,
                rep_chunk_ids = EXCLUDED.rep_chunk_ids,
                member_count = EXCLUDED.member_count,
                is_active = EXCLUDED.is_active,
                ver_tli = EXCLUDED.ver_tli,
                ver_lsn = EXCLUDED.ver_lsn,
                ver_seq = EXCLUDED.ver_seq,
                updated_at = EXCLUDED.updated_at
            """,
            community.community_id,
            community.parent_community_id,
            community.community_level,
            community.doc_category,
            community.community_label,
            community.keyword_tags,
            community.core_entity_ids,
            json.dumps(community.relation_stats, ensure_ascii=False),
            community.member_chunk_ids,
            community.rep_chunk_ids,
            community.member_count,
            community.is_active,
            community.ver_tli,
            community.ver_lsn,
            community.ver_seq,
            community.updated_at,
        )

    async def upsert_community(self, community: CommunityRecord) -> None:
        async with self._primary.acquire() as conn:
            await self._upsert_community_on_conn(conn, community)

    async def replace_communities_for_category(
        self, doc_category: str, communities: list[CommunityRecord]
    ) -> None:
        keep_ids = [c.community_id for c in communities]
        async with self._primary.acquire() as conn, conn.transaction():
            for c in sorted(communities, key=lambda x: x.community_level):
                await self._upsert_community_on_conn(conn, c)
            await conn.execute(
                """
                    UPDATE kb_topic_communities
                    SET is_active = FALSE, updated_at = now()
                    WHERE doc_category = $1 AND NOT (community_id = ANY($2::varchar[]))
                    """,
                doc_category,
                keep_ids,
            )

    async def remove_chunk_from_communities(self, chunk_id: str) -> int:
        async with self._primary.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM kb_topic_communities WHERE is_active = TRUE AND member_chunk_ids @> ARRAY[$1]::text[]",
                chunk_id,
            )
            for r in rows:
                members = [m for m in (r["member_chunk_ids"] or []) if m != chunk_id]
                reps = [m for m in (r["rep_chunk_ids"] or []) if m != chunk_id]
                if members and not reps:
                    reps = members[:5]
                await conn.execute(
                    """
                    UPDATE kb_topic_communities
                    SET member_chunk_ids = $2,
                        rep_chunk_ids = $3,
                        member_count = $4,
                        is_active = $5,
                        updated_at = now()
                    WHERE community_id = $1
                    """,
                    r["community_id"],
                    members,
                    reps,
                    len(members),
                    bool(members),
                )
            return len(rows)

    def _read_pool(self, use_primary: bool = False) -> asyncpg.Pool:
        if use_primary or FORCE_PRIMARY_READ_VAR.get() or not self._replicas:
            return self._primary
        idx = self._replica_rr_cursor % len(self._replicas)
        self._replica_rr_cursor += 1
        return self._replicas[idx]

    async def get_entities_by_ids(
        self, entity_ids: list[str], use_primary: bool = False
    ) -> dict[str, EntityRecord]:
        if not entity_ids:
            return {}
        async with self._read_pool(use_primary).acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM kb_entities WHERE entity_id = ANY($1::varchar[])", entity_ids
            )
        return {r["entity_id"]: _row_to_entity(r) for r in rows}

    async def search_entities_lexical(
        self, mention: str, entity_type: str | None = None, limit: int = 10
    ) -> list[tuple[EntityRecord, float]]:
        norm_m = mention.strip()
        if not norm_m or has_internal_alias_prefix(norm_m):
            return []
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT *,
                       GREATEST(
                           similarity(canonical_name, $1),
                           CASE WHEN normalized_aliases @> ARRAY[$1]::text[] THEN 1.0 ELSE 0.0 END
                       ) AS lex_score
                FROM kb_entities
                WHERE (canonical_name % $1 OR canonical_name = $1 OR normalized_aliases @> ARRAY[$1]::text[])
                  AND entity_status <> 'MERGED'
                  AND ($2::varchar IS NULL OR entity_type = $2)
                ORDER BY lex_score DESC
                LIMIT $3
                """,
                norm_m,
                entity_type,
                limit,
            )
        out: list[tuple[EntityRecord, float]] = []
        for r in rows:
            ent = _row_to_entity(r)
            if not has_internal_alias_prefix(ent.canonical_name):
                out.append((ent, float(r["lex_score"])))
        return out

    async def find_entity_by_cert_hmac_ro(
        self, entity_type: str, cert_no_hmac: str, *, use_primary: bool = False
    ) -> EntityRecord | None:
        async with self._read_pool(use_primary).acquire() as conn:
            r = await conn.fetchrow(
                """
                SELECT * FROM kb_entities
                WHERE entity_type = $1 AND cert_no_hmac = $2
                ORDER BY (entity_status <> 'MERGED') DESC
                LIMIT 1
                """,
                entity_type,
                cert_no_hmac,
            )
        return _row_to_entity(r) if r else None

    async def find_entities_by_name_or_alias_ro(
        self, entity_type: str, norm_name: str, *, use_primary: bool = False
    ) -> list[EntityRecord]:
        if not norm_name or has_internal_alias_prefix(norm_name):
            return []
        async with self._read_pool(use_primary).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM kb_entities
                WHERE entity_type = $1
                  AND entity_status <> 'MERGED'
                  AND (canonical_name = $2 OR normalized_aliases @> ARRAY[$2]::text[])
                """,
                entity_type,
                norm_name,
            )
        out: list[EntityRecord] = []
        for r in rows:
            ent = _row_to_entity(r)
            if has_internal_alias_prefix(ent.canonical_name):
                continue
            public_aliases = [
                al for al in ent.normalized_aliases if not has_internal_alias_prefix(al)
            ]
            if ent.canonical_name == norm_name or norm_name in public_aliases:
                out.append(ent)
        return out

    async def find_policy_entities_by_doc_id_ro(
        self, doc_id: str, *, use_primary: bool = False
    ) -> list[EntityRecord]:
        if not doc_id:
            return []
        pol_eid = make_entity_id("PolicyDoc", doc_id=doc_id)
        doc_alias = f"DOC_ID:{doc_id}"
        esc = doc_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        async with self._read_pool(use_primary).acquire() as conn:
            rows_gin = await conn.fetch(
                """
                SELECT * FROM kb_entities
                WHERE entity_type IN ('PolicyDoc', 'Clause')
                  AND entity_status <> 'MERGED'
                  AND (entity_id = $1 OR normalized_aliases @> ARRAY[$2]::text[])
                """,
                pol_eid,
                doc_alias,
            )
            rows_cls = await conn.fetch(
                """
                SELECT * FROM kb_entities
                WHERE entity_type = 'Clause'
                  AND entity_status <> 'MERGED'
                  AND NOT (normalized_aliases @> ARRAY[$1]::text[])
                  AND EXISTS (
                      SELECT 1 FROM unnest(normalized_aliases) AS al
                      WHERE al LIKE $2 ESCAPE '\\'
                  )
                """,
                doc_alias,
                f"CLAUSE:{esc}:%",
            )
        out: list[EntityRecord] = []
        seen: set[str] = set()
        for r in (*rows_gin, *rows_cls):
            e = _row_to_entity(r)
            if e.entity_id not in seen and (
                (e.entity_type == "PolicyDoc" and e.entity_id == pol_eid)
                or doc_id in extract_policy_doc_ids(e.normalized_aliases)
            ):
                seen.add(e.entity_id)
                out.append(e)
        return out

    async def list_chunks_by_doc_ro(
        self, doc_id: str, active_only: bool = True, *, use_primary: bool = False
    ) -> list[ChunkRecord]:
        sql = "SELECT * FROM kb_chunks WHERE doc_id = $1"
        if active_only:
            sql += " AND is_active = TRUE"
        async with self._read_pool(use_primary).acquire() as conn:
            rows = await conn.fetch(sql, doc_id)
        return [_row_to_chunk(r) for r in rows]

    async def find_documents_by_no_or_title_ro(
        self, token: str, *, use_primary: bool = False
    ) -> list[DocumentRecord]:
        async with self._read_pool(use_primary).acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM kb_documents WHERE doc_no = $1 OR doc_title = $1", token
            )
        return [_row_to_doc(r) for r in rows]

    async def find_latest_merge_for_source_ro(
        self, source_entity_id: str, *, use_primary: bool = False
    ) -> MergeLineageRecord | None:
        sql = """
            SELECT m.* FROM kb_entity_merge_lineage m
            WHERE m.action_type = 'MERGE' AND m.source_entity_id = $1
              AND NOT EXISTS (
                  SELECT 1 FROM kb_entity_merge_lineage s
                  WHERE s.parent_merge_id = m.lineage_id AND s.action_type = 'SPLIT'
              )
            ORDER BY m.lineage_id DESC LIMIT 1
        """
        async with self._read_pool(use_primary).acquire() as conn:
            if hasattr(conn, "fetchrow"):
                r = await conn.fetchrow(sql, source_entity_id)
            else:
                rows = await conn.fetch(sql, source_entity_id)
                r = rows[0] if rows else None
        if not r:
            return None
        raw_pm = r.get("parent_merge_id")
        return MergeLineageRecord(
            lineage_id=int(r["lineage_id"]),
            action_type=r["action_type"],
            source_entity_id=r["source_entity_id"],
            target_entity_id=r["target_entity_id"],
            affected_fact_ids=list(r["affected_fact_ids"] or []),
            prev_entity_status=r["prev_entity_status"],
            parent_merge_id=int(raw_pm) if raw_pm is not None else None,
            operator_id=r["operator_id"],
            reason=r["reason"],
            commit_lsn=str(r["commit_lsn"]),
            created_at=r["created_at"],
        )

    async def list_facts_for_entities_ro(
        self, entity_ids: list[str], *, use_primary: bool = False
    ) -> list[FactRecord]:
        if not entity_ids:
            return []
        async with self._read_pool(use_primary).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM kb_canonical_facts
                WHERE subj_entity_id = ANY($1::varchar[]) OR obj_entity_id = ANY($1::varchar[])
                """,
                entity_ids,
            )
        return [_row_to_fact(r) for r in rows]

    async def list_active_facts_referencing_chunks_ro(
        self, chunk_ids: list[str], *, use_primary: bool = False
    ) -> list[FactRecord]:
        if not chunk_ids:
            return []
        async with self._read_pool(use_primary).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM kb_canonical_facts
                WHERE source_chunk_ids && $1::text[] AND valid_to IS NULL AND is_masked = FALSE
                """,
                chunk_ids,
            )
        return [_row_to_fact(r) for r in rows]

    async def resolve_entity_chain(
        self, entity_id: str, max_hops: int = 8, *, use_primary: bool = False
    ) -> tuple[EntityRecord | None, str | None]:
        cur_id = entity_id
        redirected_from: str | None = None
        seen: set[str] = set()
        for _ in range(max_hops + 1):
            if cur_id in seen:
                raise KanonError(
                    code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                    message=f"Cycle detected in entity merge chain at {cur_id}",
                )
            seen.add(cur_id)
            m = await self.get_entities_by_ids([cur_id], use_primary=use_primary)
            ent = m.get(cur_id)
            if ent is None:
                return None, redirected_from
            if ent.entity_status != "MERGED" or not ent.merged_into_id:
                return ent, redirected_from
            if redirected_from is None:
                redirected_from = ent.entity_id
            cur_id = ent.merged_into_id
        raise KanonError(
            code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
            message=f"Entity merge redirect chain exceeded {max_hops} hops",
        )

    async def find_active_1_to_2_hop_org_matches(
        self,
        candidate_person_ids: list[str],
        co_org_ids: list[str],
        *,
        caller_org: str | None = None,
        caller_roles: list[str] | frozenset[str] | None = None,
    ) -> list[str]:
        if not candidate_person_ids or not co_org_ids:
            return []
        roles_list = list(caller_roles) if caller_roles is not None else None
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                WITH visible_facts AS (
                    SELECT subj_entity_id, obj_entity_id
                    FROM kb_canonical_facts
                    WHERE valid_to IS NULL AND is_masked = FALSE
                      AND (
                          effective_visibility_tier IN ('PUBLIC_FULL', 'CROSS_ORG_CLUE')
                          OR (
                              ($3::varchar IS NULL OR $3 = ANY(owner_org_codes))
                              AND ($4::text[] IS NULL OR effective_acl_roles && $4::text[])
                          )
                      )
                ),
                active_edges AS (
                    SELECT subj_entity_id AS a, obj_entity_id AS b FROM visible_facts
                    UNION ALL
                    SELECT obj_entity_id AS a, subj_entity_id AS b FROM visible_facts
                )
                SELECT DISTINCT p_id FROM (
                    SELECT a AS p_id FROM active_edges
                    WHERE a = ANY($1::varchar[]) AND b = ANY($2::varchar[])
                    UNION
                    SELECT e1.a AS p_id
                    FROM active_edges e1 JOIN active_edges e2 ON e1.b = e2.a
                    WHERE e1.a = ANY($1::varchar[]) AND e2.b = ANY($2::varchar[])
                ) matched
                """,
                candidate_person_ids,
                co_org_ids,
                caller_org,
                roles_list,
            )
        return [r["p_id"] for r in rows]

    async def has_visible_fact_for_entity(
        self, entity_id: str, predicate: SecurityFilterPredicate
    ) -> bool:
        async with self._read_pool().acquire() as conn:
            val = await conn.fetchval(
                """
                SELECT 1 FROM kb_canonical_facts
                WHERE is_masked = FALSE
                  AND (subj_entity_id = $1 OR obj_entity_id = $1)
                  AND (
                      effective_visibility_tier IN ('PUBLIC_FULL', 'CROSS_ORG_CLUE')
                      OR ($2 = ANY(owner_org_codes) AND effective_acl_roles && $3::text[])
                  )
                LIMIT 1
                """,
                entity_id,
                predicate.caller_org,
                list(predicate.caller_roles),
            )
        return val is not None

    async def get_facts_by_ids(
        self, fact_ids: list[str], *, use_primary: bool = False
    ) -> dict[str, FactRecord]:
        if not fact_ids:
            return {}
        async with self._read_pool(use_primary=use_primary).acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM kb_canonical_facts WHERE fact_id = ANY($1::varchar[])", fact_ids
            )
        return {r["fact_id"]: _row_to_fact(r) for r in rows}

    async def query_bitemporal_facts(
        self,
        seed_entity_ids: list[str],
        candidate_fact_ids: list[str],
        as_of_valid_date: date,
        as_of_ingested_at: datetime,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
    ) -> list[tuple[FactRecord, bool]]:
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT *, (valid_to IS NOT NULL OR is_masked = TRUE) AS was_archived
                FROM kb_canonical_facts
                WHERE (fact_id = ANY($1::varchar[])
                       OR subj_entity_id = ANY($2::varchar[])
                       OR obj_entity_id = ANY($2::varchar[]))
                  AND ($3::varchar[] IS NULL OR rel_type = ANY($3::varchar[]))
                  AND ingested_at <= $4
                  AND valid_from <= $5
                  AND (is_masked = FALSE OR invalidated_at > $4)
                  AND (
                      valid_to IS NULL
                      OR valid_to > $5
                      OR (is_masked = FALSE AND invalidated_at IS NOT NULL
                          AND invalidated_at > ingested_at AND invalidated_at > $4)
                  )
                  AND (
                      effective_visibility_tier IN ('PUBLIC_FULL', 'CROSS_ORG_CLUE')
                      OR (effective_visibility_tier = 'STRICT_ISOLATED'
                          AND $6 = ANY(owner_org_codes)
                          AND effective_acl_roles && $7::text[])
                  )
                """,
                candidate_fact_ids,
                seed_entity_ids,
                rel_types,
                as_of_ingested_at,
                as_of_valid_date,
                predicate.caller_org,
                list(predicate.caller_roles),
            )
        return [(_row_to_fact(r), bool(r["was_archived"])) for r in rows]

    async def query_reference_facts_for_entities(
        self, clause_or_doc_entity_ids: list[str], predicate: SecurityFilterPredicate
    ) -> list[FactRecord]:
        if not clause_or_doc_entity_ids:
            return []
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM kb_canonical_facts
                WHERE valid_to IS NULL AND is_masked = FALSE
                  AND rel_type IN ('SUPPLEMENTS', 'REFERS_TO')
                  AND (subj_entity_id = ANY($1::varchar[]) OR obj_entity_id = ANY($1::varchar[]))
                  AND (effective_visibility_tier = 'PUBLIC_FULL'
                       OR (effective_visibility_tier IN ('CROSS_ORG_CLUE', 'STRICT_ISOLATED')
                           AND $2 = ANY(owner_org_codes)
                           AND effective_acl_roles && $3::text[]))
                """,
                clause_or_doc_entity_ids,
                predicate.caller_org,
                list(predicate.caller_roles),
            )
        return [_row_to_fact(r) for r in rows]

    async def search_chunks_lexical(
        self,
        query_terms: list[str],
        predicate: SecurityFilterPredicate,
        *,
        doc_categories: list[str] | None = None,
        doc_ids: list[str] | None = None,
        filter_org_codes: list[str] | None = None,
        as_of_valid_date: date | None = None,
        limit: int = 40,
    ) -> list[tuple[ChunkRecord, float]]:
        clean_terms = [t.strip() for t in query_terms if t.strip()]
        if not clean_terms:
            return []
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                WITH q AS (
                    SELECT COALESCE(
                        (SELECT string_agg(qpart::text, ' | ')::tsquery
                         FROM (
                             SELECT phraseto_tsquery('simple', term) AS qpart
                             FROM unnest($1::text[]) AS term
                         ) sub
                         WHERE qpart <> ''::tsquery),
                        ''::tsquery
                    ) AS query
                )
                SELECT c.*, ts_rank_cd(c.tsv_tokens, q.query, 32) AS bm25_like_score
                FROM kb_chunks c, q
                WHERE q.query <> ''::tsquery
                  AND (($2::date IS NULL AND c.is_active = TRUE)
                       OR ($2::date IS NOT NULL AND c.valid_from <= $2 AND (c.valid_to IS NULL OR c.valid_to > $2)))
                  AND c.tsv_tokens @@ q.query
                  AND ($3::varchar[] IS NULL OR c.doc_category = ANY($3::varchar[]))
                  AND ($4::varchar[] IS NULL OR c.doc_id = ANY($4::varchar[]))
                  AND ($5::varchar[] IS NULL OR c.org_code = ANY($5::varchar[]))
                  AND (c.visibility_tier = 'PUBLIC_FULL' OR (c.org_code = $6 AND c.acl_roles && $7::text[]))
                ORDER BY bm25_like_score DESC
                LIMIT $8
                """,
                clean_terms,
                as_of_valid_date,
                doc_categories,
                doc_ids,
                filter_org_codes,
                predicate.caller_org,
                list(predicate.caller_roles),
                limit,
            )
        return [(_row_to_chunk(r), float(r["bm25_like_score"])) for r in rows]

    async def estimate_chunk_vector_candidates(
        self,
        model_id: str,
        predicate: SecurityFilterPredicate,
        *,
        doc_categories: list[str] | None = None,
        filter_org_codes: list[str] | None = None,
        cap: int = 1500,
    ) -> int:
        async with self._read_pool().acquire() as conn:
            cnt = await conn.fetchval(
                """
                SELECT count(*) FROM (
                    SELECT 1 FROM kb_chunk_embeddings
                    WHERE model_id = $1 AND is_active = TRUE
                      AND ($2::varchar[] IS NULL OR doc_category = ANY($2::varchar[]))
                      AND ($3::varchar[] IS NULL OR org_code = ANY($3::varchar[]))
                      AND (visibility_tier = 'PUBLIC_FULL' OR (org_code = $4 AND acl_roles && $5::text[]))
                    LIMIT $6
                ) probe
                """,
                model_id,
                doc_categories,
                filter_org_codes,
                predicate.caller_org,
                list(predicate.caller_roles),
                cap,
            )
        return int(cnt or 0)

    async def search_chunk_embeddings(
        self,
        model_id: str,
        query_vec: list[float],
        predicate: SecurityFilterPredicate,
        *,
        exact_scan: bool,
        doc_categories: list[str] | None = None,
        filter_org_codes: list[str] | None = None,
        limit: int = 40,
    ) -> list[tuple[str, float]]:
        qvec = _vec_to_pg(query_vec)
        async with self._read_pool().acquire() as conn:
            if exact_scan:
                rows = await conn.fetch(
                    """
                    WITH filtered AS MATERIALIZED (
                        SELECT chunk_id, embedding
                        FROM kb_chunk_embeddings
                        WHERE model_id = $1 AND is_active = TRUE
                          AND ($2::varchar[] IS NULL OR doc_category = ANY($2::varchar[]))
                          AND ($3::varchar[] IS NULL OR org_code = ANY($3::varchar[]))
                          AND (visibility_tier = 'PUBLIC_FULL' OR (org_code = $4 AND acl_roles && $5::text[]))
                    )
                    SELECT chunk_id, 1.0 - (embedding <=> $6::vector) AS vec_sim
                    FROM filtered
                    ORDER BY vec_sim DESC
                    LIMIT $7
                    """,
                    model_id,
                    doc_categories,
                    filter_org_codes,
                    predicate.caller_org,
                    list(predicate.caller_roles),
                    qvec,
                    limit,
                )
            else:
                async with conn.transaction():
                    await conn.execute("SET LOCAL hnsw.ef_search = 80;")
                    await conn.execute("SET LOCAL hnsw.iterative_scan = strict_order;")
                    rows = await conn.fetch(
                        """
                        SELECT chunk_id, 1.0 - (embedding <=> $6::vector) AS vec_sim
                        FROM kb_chunk_embeddings
                        WHERE model_id = $1 AND is_active = TRUE
                          AND ($2::varchar[] IS NULL OR doc_category = ANY($2::varchar[]))
                          AND ($3::varchar[] IS NULL OR org_code = ANY($3::varchar[]))
                          AND (visibility_tier = 'PUBLIC_FULL' OR (org_code = $4 AND acl_roles && $5::text[]))
                        ORDER BY embedding <=> $6::vector ASC
                        LIMIT $7
                        """,
                        model_id,
                        doc_categories,
                        filter_org_codes,
                        predicate.caller_org,
                        list(predicate.caller_roles),
                        qvec,
                        limit,
                    )
        return [(r["chunk_id"], float(r["vec_sim"])) for r in rows]

    async def search_graph_embeddings(
        self,
        model_id: str,
        target_type: str,
        query_vec: list[float],
        predicate: SecurityFilterPredicate,
        *,
        rel_type_hints: list[str] | None = None,
        limit: int = 20,
    ) -> list[tuple[str, float]]:
        qvec = _vec_to_pg(query_vec)
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT target_id, 1.0 - (embedding <=> $5::vector) AS vec_sim
                FROM kb_graph_embeddings
                WHERE model_id = $1 AND target_type = $2 AND is_active = TRUE
                  AND ($3::varchar[] IS NULL OR type_filter_code = ANY($3::varchar[]))
                  AND (visibility_tier IN ('PUBLIC_FULL', 'CROSS_ORG_CLUE')
                       OR (visibility_tier = 'STRICT_ISOLATED'
                           AND $4 = ANY(owner_org_codes)
                           AND acl_roles && $6::text[]))
                ORDER BY embedding <=> $5::vector ASC
                LIMIT $7
                """,
                model_id,
                target_type,
                rel_type_hints,
                predicate.caller_org,
                qvec,
                list(predicate.caller_roles),
                limit,
            )
        return [(r["target_id"], float(r["vec_sim"])) for r in rows]

    async def search_communities(
        self,
        query_keywords: list[str],
        seed_entity_ids: list[str],
        doc_categories: list[str] | None = None,
        limit: int = 5,
    ) -> list[CommunityRecord]:
        kw_list = [k.strip() for k in query_keywords if k and k.strip()]
        ent_list = [e.strip() for e in seed_entity_ids if e and e.strip()]
        if not kw_list and not ent_list:
            return []
        label_patterns = [f"%{k}%" for k in kw_list[:12]]
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT *
                FROM kb_topic_communities
                WHERE is_active = TRUE
                  AND ($3::varchar[] IS NULL OR doc_category = ANY($3::varchar[]))
                  AND (
                      keyword_tags && $1::text[]
                      OR core_entity_ids && $2::text[]
                      OR ($4::text[] <> '{}'::text[] AND community_label ILIKE ANY($4::text[]))
                  )
                """,
                kw_list,
                ent_list,
                doc_categories,
                label_patterns,
            )
        scored: list[tuple[int, CommunityRecord]] = []
        kw_set = set(kw_list)
        ent_set = set(ent_list)
        for r in rows:
            c = CommunityRecord(
                community_id=r["community_id"],
                parent_community_id=r["parent_community_id"],
                community_level=int(r["community_level"]),
                doc_category=r["doc_category"],
                community_label=r["community_label"],
                keyword_tags=list(r["keyword_tags"] or []),
                core_entity_ids=list(r["core_entity_ids"] or []),
                relation_stats=json.loads(r["relation_stats"])
                if isinstance(r["relation_stats"], str)
                else dict(r["relation_stats"] or {}),
                member_chunk_ids=list(r["member_chunk_ids"] or []),
                rep_chunk_ids=list(r["rep_chunk_ids"] or []),
                member_count=int(r["member_count"]),
                is_active=bool(r["is_active"]),
                ver_tli=int(r["ver_tli"]),
                ver_lsn=str(r["ver_lsn"]),
                ver_seq=int(r["ver_seq"]),
                updated_at=r["updated_at"],
            )
            kw_hits = sum(
                1 for kw in kw_set if kw in c.keyword_tags or kw in c.community_label
            )
            overlap = kw_hits + 2 * len(ent_set.intersection(c.core_entity_ids))
            if overlap > 0:
                scored.append((overlap, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:limit]]

    async def get_chunks_map(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM kb_chunks WHERE chunk_id = ANY($1::varchar[])", chunk_ids
            )
        return {r["chunk_id"]: _row_to_chunk(r) for r in rows}

    async def get_documents_map(
        self, doc_ids: list[str], *, use_primary: bool = False
    ) -> dict[str, DocumentRecord]:
        if not doc_ids:
            return {}
        async with self._read_pool(use_primary).acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM kb_documents WHERE doc_id = ANY($1::varchar[])", doc_ids
            )
        return {r["doc_id"]: _row_to_doc(r) for r in rows}

    async def list_snapshot_for_backfill(
        self,
    ) -> tuple[str, list[ChunkRecord], list[EntityRecord], list[FactRecord]]:
        async with self._primary.acquire() as conn:
            async with conn.transaction(isolation="repeatable_read", readonly=True):
                if self._cdc_mode == "outbox":
                    scn = await self._query_committed_outbox_scn(conn)
                    snap_hex = (
                        ZERO_LSN_HEX
                        if scn <= 0
                        else encode_lsn_hex(1, int_to_pg_lsn(scn), 0xFFFFF)
                    )
                else:
                    row = await conn.fetchrow(
                        "SELECT timeline_id, pg_current_wal_flush_lsn()::text AS lsn FROM pg_control_checkpoint()"
                    )
                    snap_hex = encode_lsn_hex(int(row["timeline_id"]), str(row["lsn"]), 0)
                c_rows = await conn.fetch("SELECT * FROM kb_chunks WHERE is_active = TRUE")
                e_rows = await conn.fetch("SELECT * FROM kb_entities WHERE entity_status <> 'MERGED'")
                f_rows = await conn.fetch(
                    "SELECT * FROM kb_canonical_facts WHERE valid_to IS NULL AND is_masked = FALSE"
                )
        return (
            snap_hex,
            [_row_to_chunk(r) for r in c_rows],
            [_row_to_entity(r) for r in e_rows],
            [_row_to_fact(r) for r in f_rows],
        )

    async def iter_snapshot_batches_for_backfill(
        self, page_size: int = 500
    ) -> AsyncIterator[tuple[str, str, list[Any], dict[str, Any]]]:
        """Stream cursor-paginated repeatable-read snapshot batches on one primary connection (#25)."""
        step = max(1, int(page_size))
        async with self._primary.acquire() as conn:
            async with conn.transaction(isolation="repeatable_read", readonly=True):
                if self._cdc_mode == "outbox":
                    scn = await self._query_committed_outbox_scn(conn)
                    snap_hex = (
                        ZERO_LSN_HEX
                        if scn <= 0
                        else encode_lsn_hex(1, int_to_pg_lsn(scn), 0xFFFFF)
                    )
                else:
                    row = await conn.fetchrow(
                        "SELECT timeline_id, pg_current_wal_flush_lsn()::text AS lsn FROM pg_control_checkpoint()"
                    )
                    snap_hex = encode_lsn_hex(int(row["timeline_id"]), str(row["lsn"]), 0)
                yield "META", snap_hex, [], {}

                last_cid = ""
                while True:
                    c_rows = await conn.fetch(
                        """
                        SELECT * FROM kb_chunks
                        WHERE is_active = TRUE AND chunk_id > $1
                        ORDER BY chunk_id ASC LIMIT $2
                        """,
                        last_cid,
                        step,
                    )
                    if not c_rows:
                        break
                    last_cid = str(c_rows[-1]["chunk_id"])
                    yield "CHUNK", snap_hex, [_row_to_chunk(r) for r in c_rows], {}

                last_eid = ""
                while True:
                    e_rows = await conn.fetch(
                        """
                        SELECT * FROM kb_entities
                        WHERE entity_status <> 'MERGED' AND entity_id > $1
                        ORDER BY entity_id ASC LIMIT $2
                        """,
                        last_eid,
                        step,
                    )
                    if not e_rows:
                        break
                    last_eid = str(e_rows[-1]["entity_id"])
                    ents_page = [_row_to_entity(r) for r in e_rows]
                    ent_doc_ids = sorted(
                        {
                            did
                            for e in ents_page
                            for did in extract_policy_doc_ids(e.normalized_aliases)
                        }
                    )
                    ent_docs_map: dict[str, DocumentRecord] = {}
                    if ent_doc_ids:
                        d_rows = await conn.fetch(
                            "SELECT * FROM kb_documents WHERE doc_id = ANY($1::varchar[])",
                            ent_doc_ids,
                        )
                        ent_docs_map = {str(dr["doc_id"]): _row_to_doc(dr) for dr in d_rows}
                    need_fact_eids = [
                        e.entity_id
                        for e in ents_page
                        if e.entity_status == "PROVISIONAL"
                        or has_unindexed_policy_lineage(
                            e.entity_type, e.normalized_aliases, ent_docs_map
                        )
                    ]
                    facts_by_ent: dict[str, list[FactRecord]] = {
                        eid: [] for eid in need_fact_eids
                    }
                    if need_fact_eids:
                        pf_rows = await conn.fetch(
                            """
                            SELECT * FROM kb_canonical_facts
                            WHERE subj_entity_id = ANY($1::varchar[])
                               OR obj_entity_id = ANY($1::varchar[])
                            """,
                            need_fact_eids,
                        )
                        need_fact_set = set(need_fact_eids)
                        for pfr in pf_rows:
                            pf = _row_to_fact(pfr)
                            if pf.subj_entity_id in need_fact_set:
                                facts_by_ent[pf.subj_entity_id].append(pf)
                            if (
                                pf.obj_entity_id in need_fact_set
                                and pf.obj_entity_id != pf.subj_entity_id
                            ):
                                facts_by_ent[pf.obj_entity_id].append(pf)
                        missing_m_fids_by_eid: dict[str, list[str]] = {}
                        missing_m_fids: list[str] = []
                        seen_m_fids: set[str] = set()
                        for e in ents_page:
                            if e.entity_id not in facts_by_ent:
                                continue
                            loaded_fids = {f.fact_id for f in facts_by_ent[e.entity_id]}
                            e_miss = [
                                fid
                                for fid in extract_marker_fact_ids(e.normalized_aliases)
                                if fid not in loaded_fids
                            ]
                            if e_miss:
                                missing_m_fids_by_eid[e.entity_id] = e_miss
                                for fid in e_miss:
                                    if fid not in seen_m_fids:
                                        seen_m_fids.add(fid)
                                        missing_m_fids.append(fid)
                        if missing_m_fids:
                            mf_rows = await conn.fetch(
                                "SELECT * FROM kb_canonical_facts WHERE fact_id = ANY($1::varchar[])",
                                missing_m_fids,
                            )
                            mf_map = {str(mfr["fact_id"]): _row_to_fact(mfr) for mfr in mf_rows}
                            for eid_m, fids_m in missing_m_fids_by_eid.items():
                                for fid in fids_m:
                                    if fid in mf_map:
                                        facts_by_ent[eid_m].append(mf_map[fid])
                    yield "ENTITY", snap_hex, ents_page, {
                        "docs_map": ent_docs_map,
                        "facts_by_ent": facts_by_ent,
                    }

                last_fid = ""
                while True:
                    f_rows = await conn.fetch(
                        """
                        SELECT * FROM kb_canonical_facts
                        WHERE valid_to IS NULL AND is_masked = FALSE AND fact_id > $1
                        ORDER BY fact_id ASC LIMIT $2
                        """,
                        last_fid,
                        step,
                    )
                    if not f_rows:
                        break
                    last_fid = str(f_rows[-1]["fact_id"])
                    facts_page = [_row_to_fact(r) for r in f_rows]
                    ep_ids = sorted(
                        {f.subj_entity_id for f in facts_page}
                        | {f.obj_entity_id for f in facts_page}
                    )
                    ep_map: dict[str, EntityRecord] = {}
                    if ep_ids:
                        ep_rows = await conn.fetch(
                            "SELECT * FROM kb_entities WHERE entity_id = ANY($1::varchar[])",
                            ep_ids,
                        )
                        ep_map = {str(er["entity_id"]): _row_to_entity(er) for er in ep_rows}
                    pol_doc_ids = sorted(
                        {
                            *(
                                did
                                for e in ep_map.values()
                                if e.entity_type in ("PolicyDoc", "Clause")
                                for did in extract_policy_doc_ids(e.normalized_aliases)
                            ),
                            *(
                                dv
                                for f in facts_page
                                for dk in ("subj_doc_id", "obj_doc_id")
                                if isinstance((dv := (f.rel_props or {}).get(dk)), str) and dv
                            ),
                        }
                    )
                    pol_docs_map: dict[str, DocumentRecord] = {}
                    if pol_doc_ids:
                        pd_rows = await conn.fetch(
                            "SELECT * FROM kb_documents WHERE doc_id = ANY($1::varchar[])",
                            pol_doc_ids,
                        )
                        pol_docs_map = {str(dr["doc_id"]): _row_to_doc(dr) for dr in pd_rows}
                    need_ep_fact_ids = sorted(
                        e.entity_id
                        for e in ep_map.values()
                        if has_unindexed_policy_lineage(
                            e.entity_type, e.normalized_aliases, pol_docs_map
                        )
                    )
                    ep_facts_by_ent: dict[str, list[FactRecord]] = {
                        eid: [] for eid in need_ep_fact_ids
                    }
                    if need_ep_fact_ids:
                        epf_rows = await conn.fetch(
                            """
                            SELECT * FROM kb_canonical_facts
                            WHERE subj_entity_id = ANY($1::varchar[])
                               OR obj_entity_id = ANY($1::varchar[])
                            """,
                            need_ep_fact_ids,
                        )
                        need_ep_set = set(need_ep_fact_ids)
                        for epfr in epf_rows:
                            epf = _row_to_fact(epfr)
                            if epf.subj_entity_id in need_ep_set:
                                ep_facts_by_ent[epf.subj_entity_id].append(epf)
                            if (
                                epf.obj_entity_id in need_ep_set
                                and epf.obj_entity_id != epf.subj_entity_id
                            ):
                                ep_facts_by_ent[epf.obj_entity_id].append(epf)
                        missing_ep_fids_by_eid: dict[str, list[str]] = {}
                        missing_ep_fids: list[str] = []
                        seen_ep_fids: set[str] = set()
                        for e in ep_map.values():
                            if e.entity_id not in ep_facts_by_ent:
                                continue
                            loaded_fids = {f.fact_id for f in ep_facts_by_ent[e.entity_id]}
                            e_miss = [
                                fid
                                for fid in extract_marker_fact_ids(e.normalized_aliases)
                                if fid not in loaded_fids
                            ]
                            if e_miss:
                                missing_ep_fids_by_eid[e.entity_id] = e_miss
                                for fid in e_miss:
                                    if fid not in seen_ep_fids:
                                        seen_ep_fids.add(fid)
                                        missing_ep_fids.append(fid)
                        if missing_ep_fids:
                            mep_rows = await conn.fetch(
                                "SELECT * FROM kb_canonical_facts WHERE fact_id = ANY($1::varchar[])",
                                missing_ep_fids,
                            )
                            mep_map = {str(mfr["fact_id"]): _row_to_fact(mfr) for mfr in mep_rows}
                            for eid_m, fids_m in missing_ep_fids_by_eid.items():
                                for fid in fids_m:
                                    if fid in mep_map:
                                        ep_facts_by_ent[eid_m].append(mep_map[fid])
                    yield "FACT", snap_hex, facts_page, {
                        "ent_map": ep_map,
                        "docs_map": pol_docs_map,
                        "facts_by_ent": ep_facts_by_ent,
                    }

    async def iter_active_business_chunks(
        self, page_size: int = 500
    ) -> AsyncIterator[list[ChunkRecord]]:
        step = max(1, int(page_size))
        last_cid = ""
        while True:
            async with self._read_pool(use_primary=True).acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT * FROM kb_chunks
                    WHERE is_active = TRUE
                      AND chunk_type <> 'DIRECTORY_NODE'
                      AND chunk_id > $1
                    ORDER BY chunk_id ASC LIMIT $2
                    """,
                    last_cid,
                    step,
                )
            if not rows:
                break
            last_cid = str(rows[-1]["chunk_id"])
            yield [_row_to_chunk(r) for r in rows]

    async def list_snapshot_for_leiden(
        self, doc_category: str
    ) -> tuple[list[ChunkRecord], list[EntityRecord], list[FactRecord]]:
        async with self._read_pool().acquire() as conn:
            async with conn.transaction(isolation="repeatable_read", readonly=True):
                c_rows = await conn.fetch(
                    "SELECT * FROM kb_chunks WHERE is_active = TRUE AND doc_category = $1",
                    doc_category,
                )
                f_rows = await conn.fetch(
                    "SELECT * FROM kb_canonical_facts WHERE valid_to IS NULL AND is_masked = FALSE"
                )
                e_rows = await conn.fetch("SELECT * FROM kb_entities WHERE entity_status <> 'MERGED'")
        return (
            [_row_to_chunk(r) for r in c_rows],
            [_row_to_entity(r) for r in e_rows],
            [_row_to_fact(r) for r in f_rows],
        )

    async def scan_primary_bucket_fingerprints(
        self, kind: str, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]:
        comp = decode_lsn_hex(safe_lsn_hex)
        async with self._read_pool().acquire() as conn:
            if kind == "FACT":
                rows = await conn.fetch(
                    """
                    SELECT fact_id, subj_entity_id, rel_type, obj_entity_id, effective_visibility_tier,
                           fn_format_lsn_hex(ver_tli, ver_lsn, ver_seq) AS lsn_hex
                    FROM kb_canonical_facts
                    WHERE valid_to IS NULL AND is_masked = FALSE
                      AND get_byte(decode(md5(fact_id), 'hex'), 0) = $1
                      AND (ver_tli, ver_lsn, ver_seq) <= ($2, $3::pg_lsn, $4)
                    """,
                    bucket_id,
                    comp.ver_tli,
                    comp.pg_lsn,
                    comp.ver_seq,
                )
                return {
                    r["fact_id"]: (
                        hashlib.md5(
                            f"{r['fact_id']}|{r['subj_entity_id']}|{r['rel_type']}|{r['obj_entity_id']}|{r['effective_visibility_tier']}|{r['lsn_hex']}".encode()
                        ).hexdigest(),
                        r["lsn_hex"],
                    )
                    for r in rows
                }
            if kind == "FACT_VEC":
                rows = await conn.fetch(
                    """
                    SELECT fact_id, effective_visibility_tier,
                           fn_format_lsn_hex(ver_tli, ver_lsn, ver_seq) AS lsn_hex
                    FROM kb_canonical_facts
                    WHERE valid_to IS NULL AND is_masked = FALSE
                      AND get_byte(decode(md5(fact_id), 'hex'), 0) = $1
                      AND (ver_tli, ver_lsn, ver_seq) <= ($2, $3::pg_lsn, $4)
                    """,
                    bucket_id,
                    comp.ver_tli,
                    comp.pg_lsn,
                    comp.ver_seq,
                )
                return {
                    r["fact_id"]: (
                        hashlib.md5(
                            f"FACT|{r['fact_id']}|{r['effective_visibility_tier']}|{r['lsn_hex']}".encode()
                        ).hexdigest(),
                        r["lsn_hex"],
                    )
                    for r in rows
                }
            if kind == "CHUNK":
                rows = await conn.fetch(
                    """
                    SELECT chunk_id, visibility_tier, org_code,
                           fn_format_lsn_hex(ver_tli, ver_lsn, ver_seq) AS lsn_hex
                    FROM kb_chunks
                    WHERE is_active = TRUE
                      AND get_byte(decode(md5(chunk_id), 'hex'), 0) = $1
                      AND (ver_tli, ver_lsn, ver_seq) <= ($2, $3::pg_lsn, $4)
                    """,
                    bucket_id,
                    comp.ver_tli,
                    comp.pg_lsn,
                    comp.ver_seq,
                )
                return {
                    r["chunk_id"]: (
                        hashlib.md5(
                            f"{r['chunk_id']}|{r['visibility_tier']}|{r['org_code']}|{r['lsn_hex']}".encode()
                        ).hexdigest(),
                        r["lsn_hex"],
                    )
                    for r in rows
                }
            if kind == "ENTITY":
                rows = await conn.fetch(
                    """
                    SELECT entity_id, entity_status,
                           fn_format_lsn_hex(ver_tli, ver_lsn, ver_seq) AS lsn_hex
                    FROM kb_entities
                    WHERE entity_status <> 'MERGED'
                      AND get_byte(decode(md5(entity_id), 'hex'), 0) = $1
                      AND (ver_tli, ver_lsn, ver_seq) <= ($2, $3::pg_lsn, $4)
                    """,
                    bucket_id,
                    comp.ver_tli,
                    comp.pg_lsn,
                    comp.ver_seq,
                )
                return {
                    r["entity_id"]: (
                        hashlib.md5(
                            f"ENTITY|{r['entity_id']}|{r['entity_status']}|{r['lsn_hex']}".encode()
                        ).hexdigest(),
                        r["lsn_hex"],
                    )
                    for r in rows
                }
        raise ValueError(f"Unsupported bucket scan kind: {kind!r}")

    async def scan_vector_bucket_fingerprints(
        self, kind: str, model_id: str, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]:
        comp = decode_lsn_hex(safe_lsn_hex)
        async with self._read_pool().acquire() as conn:
            if kind == "CHUNK":
                rows = await conn.fetch(
                    """
                    SELECT chunk_id, visibility_tier, org_code,
                           fn_format_lsn_hex(ver_tli, ver_lsn, ver_seq) AS lsn_hex
                    FROM kb_chunk_embeddings
                    WHERE model_id = $1 AND is_active = TRUE
                      AND get_byte(decode(md5(chunk_id), 'hex'), 0) = $2
                      AND (ver_tli, ver_lsn, ver_seq) <= ($3, $4::pg_lsn, $5)
                    """,
                    model_id,
                    bucket_id,
                    comp.ver_tli,
                    comp.pg_lsn,
                    comp.ver_seq,
                )
                return {
                    r["chunk_id"]: (
                        hashlib.md5(
                            f"{r['chunk_id']}|{r['visibility_tier']}|{r['org_code']}|{r['lsn_hex']}".encode()
                        ).hexdigest(),
                        r["lsn_hex"],
                    )
                    for r in rows
                }
            target_type = "ENTITY" if kind == "ENTITY" else "FACT"
            rows = await conn.fetch(
                """
                SELECT target_id, visibility_tier, COALESCE(entity_status, 'VERIFIED') AS entity_status,
                       fn_format_lsn_hex(ver_tli, ver_lsn, ver_seq) AS lsn_hex
                FROM kb_graph_embeddings
                WHERE model_id = $1 AND target_type = $2 AND is_active = TRUE
                  AND get_byte(decode(md5(target_id), 'hex'), 0) = $3
                  AND (ver_tli, ver_lsn, ver_seq) <= ($4, $5::pg_lsn, $6)
                """,
                model_id,
                target_type,
                bucket_id,
                comp.ver_tli,
                comp.pg_lsn,
                comp.ver_seq,
            )
            if target_type == "ENTITY":
                # Independent derived-table verification without joining `kb_entities` (#27)
                return {
                    r["target_id"]: (
                        hashlib.md5(
                            f"ENTITY|{r['target_id']}|{r.get('entity_status') or 'VERIFIED'}|{r['lsn_hex']}".encode()
                        ).hexdigest(),
                        r["lsn_hex"],
                    )
                    for r in rows
                }
            return {
                r["target_id"]: (
                    hashlib.md5(
                        f"FACT|{r['target_id']}|{r['visibility_tier']}|{r['lsn_hex']}".encode()
                    ).hexdigest(),
                    r["lsn_hex"],
                )
                for r in rows
            }

    async def get_master_row_for_reconcile(self, kind: str, pk: str) -> Any | None:
        async with self._primary.acquire() as conn:
            if kind in ("FACT", "FACT_VEC"):
                r = await conn.fetchrow("SELECT * FROM kb_canonical_facts WHERE fact_id = $1", pk)
                return _row_to_fact(r) if r else None
            if kind == "CHUNK":
                r = await conn.fetchrow("SELECT * FROM kb_chunks WHERE chunk_id = $1", pk)
                return _row_to_chunk(r) if r else None
            if kind == "ENTITY":
                r = await conn.fetchrow("SELECT * FROM kb_entities WHERE entity_id = $1", pk)
                return _row_to_entity(r) if r else None
        return None

    async def insert_audit_logs(self, logs: list[AuditLogRecord]) -> None:
        if not logs:
            return
        async with self._primary.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO kb_query_audit_log (
                    created_at, trace_id, caller_id, org_code, access_roles,
                    endpoint, query_mode, request_payload, hit_fact_ids,
                    hit_chunk_ids, degraded_operators, graph_lsn, doc_lsn, latency_ms
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11, $12, $13, $14
                ) ON CONFLICT DO NOTHING
                """,
                [
                    (
                        item.created_at,
                        item.trace_id,
                        item.caller_id,
                        item.org_code,
                        item.access_roles,
                        item.endpoint,
                        item.query_mode,
                        json.dumps(item.request_payload, ensure_ascii=False),
                        item.hit_fact_ids,
                        item.hit_chunk_ids,
                        item.degraded_operators,
                        item.graph_lsn,
                        item.doc_lsn,
                        item.latency_ms,
                    )
                    for item in logs
                ],
            )

    async def list_audit_logs(self, limit: int = 100) -> list[AuditLogRecord]:
        async with self._read_pool().acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM kb_query_audit_log ORDER BY created_at DESC LIMIT $1", limit
            )
        return [
            AuditLogRecord(
                created_at=r["created_at"],
                trace_id=r["trace_id"],
                caller_id=r["caller_id"],
                org_code=r["org_code"],
                access_roles=list(r["access_roles"] or []),
                endpoint=r["endpoint"],
                query_mode=r["query_mode"],
                request_payload=json.loads(r["request_payload"])
                if isinstance(r["request_payload"], str)
                else dict(r["request_payload"]),
                hit_fact_ids=list(r["hit_fact_ids"] or []),
                hit_chunk_ids=list(r["hit_chunk_ids"] or []),
                degraded_operators=list(r["degraded_operators"] or []),
                graph_lsn=r["graph_lsn"],
                doc_lsn=r["doc_lsn"],
                latency_ms=int(r["latency_ms"]),
            )
            for r in rows
        ]
