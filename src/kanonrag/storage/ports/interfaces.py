"""Storage layer abstract port interfaces (MOD-4 / SPEC-012)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

FORCE_PRIMARY_READ_VAR: ContextVar[bool] = ContextVar("kanon_force_primary_read", default=False)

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


@dataclass(slots=True)
class WatermarkAdvanceResult:
    applied: bool
    status: str  # "STALE_EPOCH" | "NON_MONOTONIC_SKIPPED" | "WAITING_ALL_PARTITIONS" | "ADVANCED" | "UNCHANGED"
    global_lsn_hex: str


@dataclass(slots=True)
class GraphEdgeView:
    fact_id: str
    subj_entity_id: str
    obj_entity_id: str
    rel_type: str
    rel_sub_type: str
    external_biz_key: str
    rel_props: dict[str, Any]
    authority_rank: int
    confidence: float
    valid_from: date
    valid_to: date | None
    is_masked: bool
    effective_visibility_tier: str
    owner_org_codes: list[str]
    effective_acl_roles: list[str]
    lsn_hex: str
    bucket_id: int
    is_historical: bool = False


class RelationalTxPort(Protocol):
    """Transactional primary relational operations (ACID + row-level lock ordering)."""

    def allocate_lsn(self, tx_op_seq: int) -> tuple[int, str, int, str]: ...
    async def lock_entities_ascending(self, entity_ids: list[str]) -> dict[str, EntityRecord]: ...
    async def get_entity(self, entity_id: str) -> EntityRecord | None: ...
    async def find_entity_by_cert_hmac(self, entity_type: str, cert_no_hmac: str) -> EntityRecord | None: ...
    async def find_entities_by_name_or_alias(
        self, entity_type: str, norm_name: str
    ) -> list[EntityRecord]: ...
    async def find_policy_entities_by_doc_id(self, doc_id: str) -> list[EntityRecord]: ...
    async def find_downstream_merged_entities(self, target_entity_id: str) -> list[EntityRecord]: ...
    async def insert_entity_if_absent(self, entity: EntityRecord) -> None: ...
    async def upsert_entity(self, entity: EntityRecord) -> None: ...

    async def get_fact(self, fact_id: str) -> FactRecord | None: ...
    async def find_non_exclusive_fact(
        self,
        fact_id: str,
        subj_id: str,
        obj_id: str,
        rel_type: str,
        rel_sub_type: str,
        external_biz_key: str,
        valid_from: date,
    ) -> FactRecord | None: ...
    async def list_exclusive_scope_facts(
        self,
        exclusivity_mode: str,
        subj_id: str,
        obj_id: str,
        rel_type: str,
        rel_sub_type: str,
    ) -> list[FactRecord]: ...
    async def list_facts_for_entity(self, entity_id: str) -> list[FactRecord]: ...
    async def list_active_facts_referencing_chunks(self, chunk_ids: list[str]) -> list[FactRecord]: ...
    async def upsert_fact(self, fact: FactRecord) -> None: ...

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
    ) -> MergeLineageRecord: ...
    async def get_merge_lineage(self, lineage_id: int) -> MergeLineageRecord | None: ...
    async def has_split_for_merge(self, parent_merge_id: int) -> bool: ...
    async def find_latest_merge_for_source(self, source_entity_id: str) -> MergeLineageRecord | None: ...

    async def get_document(self, doc_id: str) -> DocumentRecord | None: ...
    async def find_documents_by_no_or_title(self, token: str) -> list[DocumentRecord]: ...
    async def upsert_document(self, doc: DocumentRecord) -> None: ...
    async def list_chunks_by_doc(self, doc_id: str, active_only: bool = False) -> list[ChunkRecord]: ...
    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]: ...
    async def upsert_chunk(self, chunk: ChunkRecord) -> None: ...

    async def enqueue_review(
        self,
        doc_id: str | None,
        chunk_id: str | None,
        candidate_json: dict[str, Any],
        nli_score: float | None,
        trigger_reason: str,
    ) -> ReviewQueueRecord: ...
    async def get_review_item(self, review_id: int) -> ReviewQueueRecord | None: ...
    async def update_review_status(self, review_id: int, status: str) -> None: ...

    async def emit_cdc_event(self, envelope: CdcEventEnvelope) -> None: ...
    async def upsert_step_journal(self, record: StepJournalRecord) -> None: ...
    async def mark_idempotency_completed(
        self,
        created_date: date,
        idempotency_key: str,
        http_status: int,
        response_json: dict[str, Any],
    ) -> None: ...


class RelationalStorePort(Protocol):
    """Relational primary + replica store covering all 14 physical tables."""

    def transaction(self) -> AbstractAsyncContextManager[RelationalTxPort]: ...
    def current_flush_lsn_hex(self) -> str: ...
    def replica_replay_lsn_hex(self) -> str: ...
    def cutoff_lsn_hex(self, quiet_window_ms: int = 0) -> str: ...

    async def acquire_idempotency_lease(
        self,
        idempotency_key: str,
        request_sha256: str,
        lease_seconds: int,
    ) -> tuple[str, IdempotencyRecord]: ...
    async def release_idempotency_lease(self, created_date: date, idempotency_key: str) -> None: ...

    async def count_active_facts(self) -> int: ...
    async def list_active_ontology_rules(self) -> dict[str, OntologySchemaRule]: ...
    async def list_all_ontology_rel_types(self) -> list[str]: ...
    async def list_stuck_queued_documents(
        self,
        older_than: datetime,
        limit: int = 100,
        *,
        parsing_older_than: datetime | None = None,
    ) -> list[DocumentRecord]: ...
    async def list_company_dictionary_terms(self, limit: int = 5000) -> list[str]: ...

    # Step journal (Table 11)
    async def list_step_journals(self, doc_id: str, content_sha256: str) -> dict[str, StepJournalRecord]: ...
    async def upsert_step_journal(self, record: StepJournalRecord) -> None: ...

    # Derived vector tables (Tables 7 & 8) & model partitions
    async def ensure_embedding_model_partition(
        self, model_id: str, *, build_indexes: bool = True
    ) -> None: ...
    async def build_embedding_model_indexes(self, model_id: str) -> None: ...
    async def drop_embedding_model_partition(self, model_id: str) -> None: ...
    async def upsert_chunk_embeddings(
        self, records: list[ChunkEmbeddingRecord], force_overwrite: bool = False
    ) -> int: ...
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
    ) -> int: ...
    async def upsert_graph_embeddings(
        self, records: list[GraphEmbeddingRecord], force_overwrite: bool = False
    ) -> int: ...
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
    ) -> int: ...

    # Topic communities (Table 9)
    async def list_active_communities(
        self, doc_category: str | None = None, level: int | None = None
    ) -> list[CommunityRecord]: ...
    async def replace_communities_for_category(
        self, doc_category: str, communities: list[CommunityRecord]
    ) -> None: ...
    async def upsert_community(self, community: CommunityRecord) -> None: ...
    async def remove_chunk_from_communities(self, chunk_id: str) -> int: ...

    # Read / Query operations (Subsystem 3 & 1B disambiguation)
    async def get_entities_by_ids(
        self, entity_ids: list[str], use_primary: bool = False
    ) -> dict[str, EntityRecord]: ...
    async def search_entities_lexical(
        self, mention: str, entity_type: str | None = None, limit: int = 10
    ) -> list[tuple[EntityRecord, float]]: ...
    async def find_entity_by_cert_hmac_ro(
        self, entity_type: str, cert_no_hmac: str, *, use_primary: bool = False
    ) -> EntityRecord | None: ...
    async def find_entities_by_name_or_alias_ro(
        self, entity_type: str, norm_name: str, *, use_primary: bool = False
    ) -> list[EntityRecord]: ...
    async def find_policy_entities_by_doc_id_ro(
        self, doc_id: str, *, use_primary: bool = False
    ) -> list[EntityRecord]: ...
    async def list_chunks_by_doc_ro(
        self, doc_id: str, active_only: bool = True, *, use_primary: bool = False
    ) -> list[ChunkRecord]: ...
    async def find_documents_by_no_or_title_ro(
        self, token: str, *, use_primary: bool = False
    ) -> list[DocumentRecord]: ...
    async def resolve_entity_chain(
        self, entity_id: str, max_hops: int = 8, *, use_primary: bool = False
    ) -> tuple[EntityRecord | None, str | None]: ...
    async def find_latest_merge_for_source_ro(
        self, source_entity_id: str, *, use_primary: bool = False
    ) -> MergeLineageRecord | None: ...
    async def list_facts_for_entities_ro(
        self, entity_ids: list[str], *, use_primary: bool = False
    ) -> list[FactRecord]: ...
    async def list_active_facts_referencing_chunks_ro(
        self, chunk_ids: list[str], *, use_primary: bool = False
    ) -> list[FactRecord]: ...
    async def find_active_1_to_2_hop_org_matches(
        self,
        candidate_person_ids: list[str],
        co_org_ids: list[str],
        *,
        caller_org: str | None = None,
        caller_roles: list[str] | frozenset[str] | None = None,
    ) -> list[str]: ...
    async def has_visible_fact_for_entity(
        self, entity_id: str, predicate: SecurityFilterPredicate
    ) -> bool: ...
    async def get_facts_by_ids(
        self, fact_ids: list[str], *, use_primary: bool = False
    ) -> dict[str, FactRecord]: ...
    async def query_bitemporal_facts(
        self,
        seed_entity_ids: list[str],
        candidate_fact_ids: list[str],
        as_of_valid_date: date,
        as_of_ingested_at: datetime,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
    ) -> list[tuple[FactRecord, bool]]: ...
    async def query_reference_facts_for_entities(
        self, clause_or_doc_entity_ids: list[str], predicate: SecurityFilterPredicate
    ) -> list[FactRecord]: ...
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
    ) -> list[tuple[ChunkRecord, float]]: ...
    async def estimate_chunk_vector_candidates(
        self,
        model_id: str,
        predicate: SecurityFilterPredicate,
        *,
        doc_categories: list[str] | None = None,
        filter_org_codes: list[str] | None = None,
        cap: int = 1500,
    ) -> int: ...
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
    ) -> list[tuple[str, float]]: ...
    async def search_graph_embeddings(
        self,
        model_id: str,
        target_type: str,
        query_vec: list[float],
        predicate: SecurityFilterPredicate,
        *,
        rel_type_hints: list[str] | None = None,
        limit: int = 20,
    ) -> list[tuple[str, float]]: ...
    async def search_communities(
        self,
        query_keywords: list[str],
        seed_entity_ids: list[str],
        doc_categories: list[str] | None = None,
        limit: int = 5,
    ) -> list[CommunityRecord]: ...
    async def get_chunks_map(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]: ...
    async def get_documents_map(
        self, doc_ids: list[str], *, use_primary: bool = False
    ) -> dict[str, DocumentRecord]: ...
    async def list_snapshot_for_backfill(
        self,
    ) -> tuple[str, list[ChunkRecord], list[EntityRecord], list[FactRecord]]: ...
    def iter_snapshot_batches_for_backfill(
        self, page_size: int = 500
    ) -> AsyncIterator[tuple[Any, ...]]: ...
    def iter_active_business_chunks(
        self, page_size: int = 500
    ) -> AsyncIterator[list[ChunkRecord]]: ...
    async def list_snapshot_for_leiden(
        self, doc_category: str
    ) -> tuple[list[ChunkRecord], list[EntityRecord], list[FactRecord]]: ...

    # Reconciliation bucket scanners (MOD-2C)
    async def scan_primary_bucket_fingerprints(
        self, kind: str, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]: ...
    async def scan_vector_bucket_fingerprints(
        self, kind: str, model_id: str, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]: ...
    async def get_master_row_for_reconcile(self, kind: str, pk: str) -> Any | None: ...

    # Audit log batch insert (Table 13)
    async def insert_audit_logs(self, logs: list[AuditLogRecord]) -> None: ...
    async def list_audit_logs(self, limit: int = 100) -> list[AuditLogRecord]: ...


class GraphStorePort(Protocol):
    """Property graph store port (Neo4j 5.x / TuGraph / Standalone dual-layer graph)."""

    async def apply_entity_upsert(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool: ...
    async def apply_fact_upsert(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool: ...
    async def apply_fact_archive(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool: ...
    async def get_active_degrees(self, entity_ids: list[str]) -> dict[str, int]: ...
    async def traverse_active_subgraph(
        self,
        start_entity_ids: list[str],
        max_hops: int,
        rel_types: list[str] | None,
        direction: str,
        predicate: SecurityFilterPredicate,
        supernode_degree_threshold: int = 2000,
        max_edges: int = 300,
    ) -> tuple[list[GraphEdgeView], set[str]]: ...
    async def reverse_intersect_supernodes(
        self,
        peer_entity_ids: list[str],
        hub_entity_ids: list[str],
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
        supernode_degree_threshold: int = 2000,
        max_hops: int = 2,
    ) -> tuple[list[GraphEdgeView], set[str]]: ...
    async def sample_supernode_top_edges(
        self,
        hub_entity_id: str,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
        limit: int = 50,
    ) -> list[GraphEdgeView]: ...
    async def query_historical_coarse_edges(
        self,
        seed_entity_ids: list[str],
        as_of_valid_date: date,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
    ) -> list[str]: ...
    async def scan_active_edge_bucket_fingerprints(
        self, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]: ...


class StateCachePort(Protocol):
    """Redis 7.x / TongRDS state cache port (Lua watermarks, circuit breaker, sessions)."""

    async def register_partition_epoch(self, domain: str, partition_id: int) -> int: ...
    async def get_partition_epoch(self, domain: str, partition_id: int) -> int: ...
    async def advance_watermark(
        self,
        domain: str,
        partition_id: int,
        worker_epoch: int,
        new_lsn_hex: str,
        total_partitions: int = 64,
    ) -> WatermarkAdvanceResult: ...
    async def get_dual_watermarks(self) -> tuple[str, str]: ...
    async def get_breaker_window_sum(self, batch_source: str, minute_keys: list[str]) -> int: ...
    async def incr_breaker_bucket(
        self, batch_source: str, minute_key: str, delta: int, ttl_seconds: int = 3900
    ) -> int: ...
    async def consume_override_token_once(
        self, token_digest: str, ttl_seconds: int = 3600
    ) -> bool: ...
    async def reserve_override_token(
        self, token_digest: str, idempotency_key: str, ttl_seconds: int = 3600
    ) -> bool: ...
    async def finalize_override_token(
        self, token_digest: str, ttl_seconds: int = 3600
    ) -> None: ...
    async def release_override_token(self, token_digest: str, idempotency_key: str) -> None: ...
    async def get_outbox_cursor(self) -> tuple[int, int]: ...
    async def set_outbox_cursor(self, last_scn: int, last_seq: int) -> None: ...
    async def read_session_turns(
        self, caller_id: str, org_code: str, session_id: str, max_turns: int = 5, ttl_seconds: int = 1800
    ) -> list[dict[str, Any]]: ...
    async def append_session_turn(
        self,
        caller_id: str,
        org_code: str,
        session_id: str,
        turn_summary: dict[str, Any],
        max_turns: int = 5,
        ttl_seconds: int = 1800,
    ) -> None: ...


class EventBusPort(Protocol):
    """Ordered 64-partition CDC stream (`kb.cdc.events.v1`) and doc parse queue (`kb.doc.parse.v1`)."""

    async def publish_cdc_event(self, partition_id: int, envelope: CdcEventEnvelope) -> None: ...
    async def poll_cdc_partition(
        self, consumer_group: str, partition_id: int, max_records: int = 100
    ) -> list[CdcEventEnvelope]: ...
    async def ack_cdc_partition(self, consumer_group: str, partition_id: int) -> None: ...
    async def reset_consumer_group_to_lsn(self, consumer_group: str, min_lsn_hex: str) -> None: ...
    async def publish_doc_parse_task(self, task: dict[str, Any]) -> None: ...
    async def poll_doc_parse_tasks(self, max_records: int = 10) -> list[dict[str, Any]]: ...
    async def ack_doc_parse_task(self, task: dict[str, Any]) -> None: ...
    async def nack_doc_parse_task(self, task: dict[str, Any]) -> None: ...


class ObjectStorePort(Protocol):
    """S3 / MinIO compatible raw document & Zstd step-journal payload storage."""

    async def put_object(self, bucket: str, key: str, data: bytes) -> str: ...
    async def get_object(self, bucket: str, key: str) -> bytes: ...
    async def get_uri_bytes(self, uri: str) -> bytes: ...


@dataclass(slots=True)
class StorageBundle:
    relational: RelationalStorePort
    graph: GraphStorePort
    cache: StateCachePort
    bus: EventBusPort
    objects: ObjectStorePort
