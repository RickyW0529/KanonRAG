"""Controlled domain enumerations and ordering maps (SPEC-000 §3.3)."""

from __future__ import annotations

import re
from enum import StrEnum


class EntityType(StrEnum):
    COMPANY = "Company"
    PERSON = "Person"
    POLICY_DOC = "PolicyDoc"
    CLAUSE = "Clause"


class EntityStatus(StrEnum):
    VERIFIED = "VERIFIED"
    PROVISIONAL = "PROVISIONAL"
    MERGED = "MERGED"


class RelationType(StrEnum):
    LEGAL_REP_OF = "LEGAL_REP_OF"
    KINSHIP_WITH = "KINSHIP_WITH"
    HOLDS_SHARE = "HOLDS_SHARE"
    GUARANTEES = "GUARANTEES"
    IMPLICIT_ASSOC = "IMPLICIT_ASSOC"
    SUPERSEDES = "SUPERSEDES"
    SUPPLEMENTS = "SUPPLEMENTS"
    REFERS_TO = "REFERS_TO"


ALL_ACTIVE_REL_TYPES: tuple[str, ...] = tuple(r.value for r in RelationType)
SAFE_REL_TYPE_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
RESERVED_GRAPH_REL_TYPES: frozenset[str] = frozenset({"HIST_REL", "MERGED_INTO"})


def is_safe_rel_type(rel_type: str) -> bool:
    """Validate relation type identifier for dynamic ontology rules while preventing Cypher injection."""
    return (
        isinstance(rel_type, str)
        and rel_type not in RESERVED_GRAPH_REL_TYPES
        and bool(SAFE_REL_TYPE_RE.fullmatch(rel_type))
    )


class ExclusivityMode(StrEnum):
    NONE = "NONE"
    TARGET_EXCLUSIVE = "TARGET_EXCLUSIVE"
    SYMMETRIC_EXCLUSIVE = "SYMMETRIC_EXCLUSIVE"


class DocCategory(StrEnum):
    POLICY = "POLICY"
    REPORT = "REPORT"
    AUDIT = "AUDIT"
    EXTERNAL = "EXTERNAL"


class ProvenanceType(StrEnum):
    POLICY_ORIGINAL = "POLICY_ORIGINAL"
    REPORT_ORIGINAL = "REPORT_ORIGINAL"
    AUDIT_ARCHIVE = "AUDIT_ARCHIVE"
    EXTERNAL_FILING = "EXTERNAL_FILING"
    AI_DERIVED_SUMMARY = "AI_DERIVED_SUMMARY"


class IngestStatus(StrEnum):
    QUEUED = "QUEUED"
    PARSING = "PARSING"
    INDEXED = "INDEXED"
    EXCEPTION_PENDING = "EXCEPTION_PENDING"
    BLOCKED = "BLOCKED"


class ChunkType(StrEnum):
    DIRECTORY_NODE = "DIRECTORY_NODE"
    CLAUSE_BODY = "CLAUSE_BODY"
    TABLE_BLOCK = "TABLE_BLOCK"
    FOOTNOTE = "FOOTNOTE"


class VisibilityTier(StrEnum):
    PUBLIC_FULL = "PUBLIC_FULL"
    CROSS_ORG_CLUE = "CROSS_ORG_CLUE"
    STRICT_ISOLATED = "STRICT_ISOLATED"


VISIBILITY_RANK: dict[str, int] = {
    VisibilityTier.PUBLIC_FULL.value: 3,
    VisibilityTier.CROSS_ORG_CLUE.value: 2,
    VisibilityTier.STRICT_ISOLATED.value: 1,
}

RANK_TO_VISIBILITY: dict[int, str] = {v: k for k, v in VISIBILITY_RANK.items()}


class IngestionStepName(StrEnum):
    SOURCE_CHECK = "SOURCE_CHECK"
    LAYOUT_PARSE = "LAYOUT_PARSE"
    CHUNK_SAVE = "CHUNK_SAVE"
    ONTOLOGY_EXTRACT = "ONTOLOGY_EXTRACT"
    NLI_VERIFY = "NLI_VERIFY"
    ENTITY_DISAMBIG = "ENTITY_DISAMBIG"


ORDERED_INGESTION_STEPS: tuple[str, ...] = (
    IngestionStepName.SOURCE_CHECK.value,
    IngestionStepName.LAYOUT_PARSE.value,
    IngestionStepName.CHUNK_SAVE.value,
    IngestionStepName.ONTOLOGY_EXTRACT.value,
    IngestionStepName.NLI_VERIFY.value,
    IngestionStepName.ENTITY_DISAMBIG.value,
)


class StepStatus(StrEnum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class DegradedOperator(StrEnum):
    EMBEDDING_BACKUP_USED = "EMBEDDING_BACKUP_USED"
    EMBEDDING_RECALL_SKIPPED = "EMBEDDING_RECALL_SKIPPED"
    FOLLOWUP_RECALL = "FOLLOWUP_RECALL"
    RERANK = "RERANK"
    REPLICA_FALLBACK = "REPLICA_FALLBACK"


class CdcEventType(StrEnum):
    ENTITY_UPSERT = "ENTITY_UPSERT"
    FACT_UPSERT = "FACT_UPSERT"
    FACT_ARCHIVE = "FACT_ARCHIVE"
    DOC_UPSERT = "DOC_UPSERT"
    CHUNK_UPSERT = "CHUNK_UPSERT"
    CHUNK_DEACTIVATE = "CHUNK_DEACTIVATE"
    RECONCILE_REPAIR = "RECONCILE_REPAIR"
    HEARTBEAT = "HEARTBEAT"


class QueryMode(StrEnum):
    SINGLE_HOP_FACT = "SINGLE_HOP_FACT"
    COMPOSITE_MULTI_ENTITY = "COMPOSITE_MULTI_ENTITY"
    CROSS_PERIOD_COMPARE = "CROSS_PERIOD_COMPARE"
    GLOBAL_TOPIC_INDUCTION = "GLOBAL_TOPIC_INDUCTION"
    HISTORICAL_SNAPSHOT = "HISTORICAL_SNAPSHOT"
    ENTITY_RESOLVE = "ENTITY_RESOLVE"
    SUBGRAPH_TRAVERSE = "SUBGRAPH_TRAVERSE"
    DOC_HYBRID = "DOC_HYBRID"


class MergeActionType(StrEnum):
    MERGE = "MERGE"
    SPLIT = "SPLIT"


class IdempotencyLockStatus(StrEnum):
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"


class ReviewTriggerReason(StrEnum):
    NLI_GRAY_ZONE = "NLI_GRAY_ZONE"
    AUTHORITY_RANK_SUPPRESSED = "AUTHORITY_RANK_SUPPRESSED"


class ReviewStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ModelSwitchStage(StrEnum):
    CREATING = "CREATING"
    SNAPSHOT_BACKFILL = "SNAPSHOT_BACKFILL"
    INDEX_BUILDING = "INDEX_BUILDING"
    DELTA_CATCHUP = "DELTA_CATCHUP"
    ACTIVE_SERVING = "ACTIVE_SERVING"
    DETACHED_DROPPED = "DETACHED_DROPPED"


GOVERNANCE_ALLOWED_ROLES: frozenset[str] = frozenset(
    {"ROLE_KG_GOVERNOR", "ROLE_DATA_STEWARD"}
)
