"""Shared internal context, storage records, CDC envelopes, and pipeline bundles."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from kanonrag.core.codecs.lsn import ZERO_LSN_HEX


@dataclass(slots=True)
class ReadRequestContext:
    trace_id: str
    endpoint: str
    caller_id: str
    org_code: str
    access_roles: list[str]
    recv_epoch_ms: int
    deadline_epoch_ms: int
    graph_lsn: str = ZERO_LSN_HEX
    doc_lsn: str = ZERO_LSN_HEX
    degraded_operators: set[str] = field(default_factory=set)
    followup_executed: bool = False

    def remaining_ms(self) -> int:
        return self.deadline_epoch_ms - int(time.time() * 1000)

    def mark_degraded(self, op_code: str) -> None:
        self.degraded_operators.add(op_code)

    def sorted_degraded(self) -> list[str]:
        return sorted(self.degraded_operators)


@dataclass(slots=True)
class WriteRequestContext:
    trace_id: str
    endpoint: str
    caller_id: str
    org_code: str
    access_roles: list[str]
    idempotency_key: str
    request_sha256: str
    recv_epoch_ms: int
    deadline_epoch_ms: int
    governance_override_token: str | None = None

    def remaining_ms(self) -> int:
        return self.deadline_epoch_ms - int(time.time() * 1000)


@dataclass(slots=True)
class OntologySchemaRule:
    ontology_version: str
    rel_type: str
    allowed_subj_types: list[str]
    allowed_obj_types: list[str]
    exclusivity_policy: str
    ppr_edge_weight: float
    extract_json_schema: dict[str, Any]
    nli_hypothesis_tpl: str
    is_active: bool = True

    def resolve_exclusivity(self, rel_sub_type: str = "") -> str:
        if self.rel_type == "KINSHIP_WITH" and rel_sub_type in ("配偶", "SPOUSE"):
            return "SYMMETRIC_EXCLUSIVE"
        return self.exclusivity_policy


DEFAULT_ONTOLOGY_RULES: tuple[OntologySchemaRule, ...] = (
    OntologySchemaRule(
        ontology_version="v1.0",
        rel_type="LEGAL_REP_OF",
        allowed_subj_types=["Person"],
        allowed_obj_types=["Company"],
        exclusivity_policy="TARGET_EXCLUSIVE",
        ppr_edge_weight=1.000,
        extract_json_schema={"type": "object", "additionalProperties": True},
        nli_hypothesis_tpl="{valid_from_clause}{subj_name}担任{obj_name}的法定代表人。",
    ),
    OntologySchemaRule(
        ontology_version="v1.0",
        rel_type="KINSHIP_WITH",
        allowed_subj_types=["Person"],
        allowed_obj_types=["Person"],
        exclusivity_policy="NONE",
        ppr_edge_weight=0.950,
        extract_json_schema={"type": "object", "additionalProperties": True},
        nli_hypothesis_tpl="{valid_from_clause}{subj_name}与{obj_name}存在{rel_sub_type_or_default}亲属关系。",
    ),
    OntologySchemaRule(
        ontology_version="v1.0",
        rel_type="HOLDS_SHARE",
        allowed_subj_types=["Person", "Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="NONE",
        ppr_edge_weight=1.000,
        extract_json_schema={
            "type": "object",
            "properties": {"share_ratio": {"type": "number"}},
            "additionalProperties": True,
        },
        nli_hypothesis_tpl="{valid_from_clause}{subj_name}持有{obj_name}股权{formatted_rel_props}。",
    ),
    OntologySchemaRule(
        ontology_version="v1.0",
        rel_type="GUARANTEES",
        allowed_subj_types=["Person", "Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="NONE",
        ppr_edge_weight=1.000,
        extract_json_schema={
            "type": "object",
            "properties": {
                "amount_wanyuan": {"type": "number"},
                "currency": {"type": "string"},
            },
            "additionalProperties": True,
        },
        nli_hypothesis_tpl=(
            "{valid_from_clause}{subj_name}对{obj_name}承担{rel_sub_type_or_default}担保"
            "{biz_key_clause}{formatted_rel_props}。"
        ),
    ),
    OntologySchemaRule(
        ontology_version="v1.0",
        rel_type="IMPLICIT_ASSOC",
        allowed_subj_types=["Person", "Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="NONE",
        ppr_edge_weight=0.850,
        extract_json_schema={"type": "object", "additionalProperties": True},
        nli_hypothesis_tpl="{valid_from_clause}{subj_name}与{obj_name}存在隐性关联关系{formatted_rel_props}。",
    ),
    OntologySchemaRule(
        ontology_version="v1.0",
        rel_type="SUPERSEDES",
        allowed_subj_types=["PolicyDoc", "Clause"],
        allowed_obj_types=["PolicyDoc", "Clause"],
        exclusivity_policy="NONE",
        ppr_edge_weight=0.900,
        extract_json_schema={"type": "object", "additionalProperties": True},
        nli_hypothesis_tpl="{valid_from_clause}制度《{subj_name}》替代废止《{obj_name}》。",
    ),
    OntologySchemaRule(
        ontology_version="v1.0",
        rel_type="SUPPLEMENTS",
        allowed_subj_types=["PolicyDoc", "Clause"],
        allowed_obj_types=["PolicyDoc", "Clause"],
        exclusivity_policy="NONE",
        ppr_edge_weight=0.900,
        extract_json_schema={"type": "object", "additionalProperties": True},
        nli_hypothesis_tpl="{valid_from_clause}《{subj_name}》对《{obj_name}》作出补充修订。",
    ),
    OntologySchemaRule(
        ontology_version="v1.0",
        rel_type="REFERS_TO",
        allowed_subj_types=["PolicyDoc", "Clause"],
        allowed_obj_types=["PolicyDoc", "Clause"],
        exclusivity_policy="NONE",
        ppr_edge_weight=0.850,
        extract_json_schema={"type": "object", "additionalProperties": True},
        nli_hypothesis_tpl="{valid_from_clause}《{subj_name}》引用适用《{obj_name}》。",
    ),
)


@dataclass(slots=True)
class EntityRecord:
    entity_id: str
    entity_type: str
    canonical_name: str
    normalized_aliases: list[str]
    cert_no_hmac: str | None
    cert_no_cipher: bytes | None
    cert_no_masked: str | None
    risk_status: str
    entity_status: str
    merged_into_id: str | None
    ver_tli: int
    ver_lsn: str
    ver_seq: int
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class FactRecord:
    fact_id: str
    subj_entity_id: str
    obj_entity_id: str
    rel_type: str
    rel_sub_type: str
    external_biz_key: str
    exclusivity_mode: str
    rel_props: dict[str, Any]
    source_channel: str
    authority_rank: int
    source_chunk_ids: list[str]
    verbatim_quote: str | None
    table_cell_ref: dict[str, Any] | None
    confidence: float
    report_publish_date: date | None
    valid_from: date
    valid_to: date | None
    is_masked: bool
    effective_visibility_tier: str
    owner_org_codes: list[str]
    effective_acl_roles: list[str]
    ver_tli: int
    ver_lsn: str
    ver_seq: int
    ingested_at: datetime
    invalidated_at: datetime | None
    base_visibility_tier: str | None = None
    base_owner_org_codes: list[str] = field(default_factory=list)
    base_acl_roles: list[str] = field(default_factory=list)
    has_structured_support: bool = False
    chunk_evidence_map: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(slots=True)
class MergeLineageRecord:
    lineage_id: int
    action_type: str
    source_entity_id: str
    target_entity_id: str
    affected_fact_ids: list[str]
    prev_entity_status: str
    parent_merge_id: int | None
    operator_id: str
    reason: str
    commit_lsn: str
    created_at: datetime


@dataclass(slots=True)
class DocumentRecord:
    doc_id: str
    doc_title: str
    masked_doc_title: str
    doc_no: str | None
    doc_category: str
    provenance_type: str
    visibility_tier: str
    org_code: str
    acl_roles: list[str]
    ocr_confidence: float
    ingest_status: str
    publish_date: date
    valid_from: date
    valid_to: date | None
    content_uri: str
    content_sha256: str
    ingested_at: datetime
    invalidated_at: datetime | None


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    parent_chunk_id: str | None
    prev_chunk_id: str | None
    chunk_type: str
    page_no: int
    section_path: str
    raw_text: str
    contextualized_text: str
    table_coord_meta: dict[str, Any] | None
    tsv_tokens: list[str]
    doc_category: str
    org_code: str
    visibility_tier: str
    acl_roles: list[str]
    is_active: bool
    valid_from: date
    valid_to: date | None
    ver_tli: int
    ver_lsn: str
    ver_seq: int


@dataclass(slots=True)
class ChunkEmbeddingRecord:
    model_id: str
    chunk_id: str
    embedding: list[float]
    doc_category: str
    org_code: str
    visibility_tier: str
    acl_roles: list[str]
    is_active: bool
    ver_tli: int
    ver_lsn: str
    ver_seq: int
    updated_at: datetime


@dataclass(slots=True)
class GraphEmbeddingRecord:
    model_id: str
    target_type: str
    target_id: str
    semantic_text: str
    embedding: list[float]
    type_filter_code: str
    visibility_tier: str
    owner_org_codes: list[str]
    acl_roles: list[str]
    is_active: bool
    ver_tli: int
    ver_lsn: str
    ver_seq: int
    updated_at: datetime
    entity_status: str | None = None


@dataclass(slots=True)
class CommunityRecord:
    community_id: str
    parent_community_id: str | None
    community_level: int
    doc_category: str
    community_label: str
    keyword_tags: list[str]
    core_entity_ids: list[str]
    relation_stats: dict[str, int]
    member_chunk_ids: list[str]
    rep_chunk_ids: list[str]
    member_count: int
    is_active: bool
    ver_tli: int
    ver_lsn: str
    ver_seq: int
    updated_at: datetime


@dataclass(slots=True)
class IdempotencyRecord:
    created_date: date
    idempotency_key: str
    request_sha256: str
    lock_status: str
    locked_until: datetime
    http_status: int | None
    response_json: dict[str, Any] | None
    created_at: datetime


@dataclass(slots=True)
class StepJournalRecord:
    doc_id: str
    step_name: str
    content_sha256: str
    step_status: str
    artifact_payload: dict[str, Any] | None
    updated_at: datetime


@dataclass(slots=True)
class ReviewQueueRecord:
    review_id: int
    doc_id: str | None
    chunk_id: str | None
    candidate_json: dict[str, Any]
    nli_score: float | None
    trigger_reason: str
    status: str
    created_at: datetime


@dataclass(slots=True)
class AuditLogRecord:
    created_at: datetime
    trace_id: str
    caller_id: str
    org_code: str
    access_roles: list[str]
    endpoint: str
    query_mode: str
    request_payload: dict[str, Any]
    hit_fact_ids: list[str]
    hit_chunk_ids: list[str]
    degraded_operators: list[str]
    graph_lsn: str
    doc_lsn: str
    latency_ms: int


@dataclass(slots=True)
class CdcEventEnvelope:
    event_id: str
    event_type: str
    routing_key: str
    ver_tli: int
    ver_lsn: str
    ver_seq: int
    lsn_hex: str
    force_idempotent_overwrite: bool
    emitted_at_ms: int
    payload: dict[str, Any]
    partition_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "routing_key": self.routing_key,
            "ver_tli": self.ver_tli,
            "ver_lsn": self.ver_lsn,
            "ver_seq": self.ver_seq,
            "lsn_hex": self.lsn_hex,
            "force_idempotent_overwrite": self.force_idempotent_overwrite,
            "emitted_at_ms": self.emitted_at_ms,
            "payload": self.payload,
        }


@dataclass(slots=True)
class SecurityFilterPredicate:
    caller_org: str
    caller_roles: frozenset[str]

    def allow_graph_or_fact(
        self,
        visibility_tier: str,
        owner_org_codes: list[str] | tuple[str, ...],
        acl_roles: list[str] | tuple[str, ...],
    ) -> bool:
        if visibility_tier in ("PUBLIC_FULL", "CROSS_ORG_CLUE"):
            return True
        if visibility_tier == "STRICT_ISOLATED":
            return self.caller_org in owner_org_codes and bool(self.caller_roles.intersection(acl_roles))
        return False

    def allow_chunk(
        self,
        visibility_tier: str,
        org_code: str,
        acl_roles: list[str] | tuple[str, ...],
    ) -> bool:
        if visibility_tier == "PUBLIC_FULL":
            return True
        if visibility_tier in ("CROSS_ORG_CLUE", "STRICT_ISOLATED"):
            return org_code == self.caller_org and bool(self.caller_roles.intersection(acl_roles))
        return False

    def auth_fact_full_detail(
        self,
        visibility_tier: str,
        owner_org_codes: list[str] | tuple[str, ...],
        acl_roles: list[str] | tuple[str, ...],
    ) -> bool:
        if visibility_tier == "PUBLIC_FULL":
            return True
        return self.caller_org in owner_org_codes and bool(self.caller_roles.intersection(acl_roles))


@dataclass(slots=True)
class SubQuerySpec:
    sub_id: str
    text: str
    rel_filter: list[str] = field(default_factory=list)
    as_of_valid_date: date | None = None


@dataclass(slots=True)
class QueryPlan:
    trace_id: str
    endpoint: str
    query_mode: str
    rewritten_query: str
    extracted_cert_nos_hmac: list[str] = field(default_factory=list)
    extracted_doc_nos: list[str] = field(default_factory=list)
    extracted_entity_mentions: list[dict[str, str | None]] = field(default_factory=list)
    seed_entity_ids: list[str] = field(default_factory=list)
    rel_type_hints: list[str] = field(default_factory=list)
    doc_categories: list[str] | None = None
    filter_org_codes: list[str] | None = None
    doc_ids: list[str] | None = None
    historical_enabled: bool = False
    as_of_valid_date: date | None = None
    as_of_ingested_at: datetime | None = None
    global_summary_intent: bool = False
    sub_queries: list[SubQuerySpec] = field(default_factory=list)
    security_predicate: SecurityFilterPredicate = field(
        default_factory=lambda: SecurityFilterPredicate("", frozenset())
    )
    use_primary_fallback: bool = False


@dataclass(slots=True)
class CandidateEntitySeed:
    entity: EntityRecord
    source: str  # "EXACT" | "TRGM" | "VECTOR"
    score: float


@dataclass(slots=True)
class RawRecallBundle:
    seed_candidates: dict[str, CandidateEntitySeed] = field(default_factory=dict)
    entities: dict[str, EntityRecord] = field(default_factory=dict)
    facts: dict[str, FactRecord] = field(default_factory=dict)
    fact_vector_scores: dict[str, float] = field(default_factory=dict)
    one_hop_fact_ids: set[str] = field(default_factory=set)
    bridge_fact_ids: set[str] = field(default_factory=set)
    truncated_supernode_ids: list[str] = field(default_factory=list)
    was_archived_map: dict[str, bool] = field(default_factory=dict)
    lexical_chunks: list[tuple[ChunkRecord, float]] = field(default_factory=list)
    vector_chunks: list[tuple[ChunkRecord, float]] = field(default_factory=list)
    community_rep_chunk_ids: set[str] = field(default_factory=set)
    matched_communities: list[CommunityRecord] = field(default_factory=list)
    parent_community_labels: dict[str, str] = field(default_factory=dict)
    parent_chunks: dict[str, ChunkRecord] = field(default_factory=dict)
    chunks_by_id: dict[str, ChunkRecord] = field(default_factory=dict)


@dataclass(slots=True)
class RankedSubgraphBundle:
    entities: list[tuple[EntityRecord, float]] = field(default_factory=list)
    facts: list[tuple[FactRecord, float]] = field(default_factory=list)
    chunks: list[tuple[ChunkRecord, float, str]] = field(default_factory=list)  # (chunk, score, expansion_source)
    parent_chunks: dict[str, ChunkRecord] = field(default_factory=dict)
    matched_communities: list[CommunityRecord] = field(default_factory=list)
    parent_community_labels: dict[str, str] = field(default_factory=dict)
    was_archived_map: dict[str, bool] = field(default_factory=dict)
    truncated_supernode_ids: list[str] = field(default_factory=list)
