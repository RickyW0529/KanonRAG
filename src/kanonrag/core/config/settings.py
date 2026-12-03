"""Global runtime configuration table (SPEC-000 §5)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class KanonSettings(BaseSettings):
    """Runtime settings aligned with SPEC-000 §5 global parameter table."""

    model_config = SettingsConfigDict(
        env_prefix="KANONRAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Runtime deployment mode:
    # - "standalone": zero external infrastructure required (in-memory MVCC/Graph/Vector/CDC + local deterministic SPI)
    # - "production": PostgreSQL 16 + pgvector + Neo4j 5.x + Redis 7.x + Kafka/Outbox + remote Model SPI
    runtime_mode: Literal["standalone", "production"] = "standalone"
    cdc_capture_mode: Literal["pg_logical", "outbox"] = "pg_logical"
    gateway_role: Literal["all", "read", "write"] = "all"

    # Gateway & deadline parameters
    gateway_min_remaining_budget_ms: int = Field(default=150, ge=10)
    gateway_default_read_budget_ms: int = Field(default=2000, ge=200)
    gateway_default_write_budget_ms: int = Field(default=10000, ge=500)
    gateway_read_max_body_bytes: int = 256 * 1024
    gateway_write_max_body_bytes: int = 16 * 1024 * 1024
    gateway_caller_qps_limit: float = Field(default=200.0, gt=0.0)
    gateway_caller_max_inflight: int = Field(default=64, ge=1)

    # Security & KMS keys (override in production via environment / KMS)
    kms_cert_hmac_key_hex: str = (
        "4b616e6f6e5241475f436572745f484d41435f4b65795f56315f333242797465"
    )
    kms_cert_aes_key_hex: str = (
        "3031323334353637383961626364656630313233343536373839616263646566"
    )
    kms_cert_key_version: int = Field(default=1, ge=1, le=255)
    governance_override_secret: str = "kanonrag-gov-override-secret-v1"

    # Subsystem 1A: Idempotency & sliding-window circuit breaker
    write_idempotency_lease_seconds: int = Field(default=60, ge=5)
    write_breaker_window_minutes: int = Field(default=60, ge=1)
    write_breaker_ttl_seconds: int = Field(default=3900, ge=60)
    write_breaker_steady_edge_threshold: int = Field(default=10000, ge=1)
    write_breaker_max_change_ratio: float = Field(default=0.05, gt=0.0, le=1.0)
    write_breaker_coldstart_max_edges: int = Field(default=500, ge=1)

    # Subsystem 1B: Document parsing, ontology extraction & NLI verification
    ingest_ocr_min_page_confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    ingest_nli_micro_batch_size: int = Field(default=24, ge=16, le=32)
    ingest_nli_pass_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    ingest_nli_review_floor: float = Field(default=0.60, ge=0.0, le=1.0)
    ingest_journal_inline_max_bytes: int = 256 * 1024

    # Subsystem 2: Async CDC, views, watermarks & 256-bucket reconciliation
    sync_cdc_partitions: int = Field(default=64, ge=1)
    sync_kafka_retention_days: int = Field(default=7, ge=1)
    sync_idle_partition_heartbeat_ms: int = Field(default=200, ge=20)
    sync_outbox_gap_timeout_ms: int = Field(default=3000, ge=100)
    sync_reconcile_bucket_count: int = 256
    sync_reconcile_max_auto_repair: int = Field(default=2000, ge=1)
    active_embedding_model_id: str = "emb-zh-v1"
    active_rerank_model_id: str = "rerank-zh-v1"
    active_nli_model_id: str = "nli-zh-v1"
    embedding_dimensions: int = 1024

    # Subsystem 3: Online hybrid retrieval engine
    query_session_ttl_minutes: int = Field(default=30, ge=1)
    query_session_max_turns: int = Field(default=5, ge=1)
    query_embedding_hedge_delay_ms: int = Field(default=120, ge=10)
    query_supernode_active_degree: int = Field(default=2000, ge=2)
    query_reverse_intersect_max_seeds: int = Field(default=50, ge=1)
    query_vector_exact_scan_threshold: int = Field(default=1500, ge=1)
    query_tripartite_max_nodes: int = Field(default=800, ge=10)
    query_followup_min_remaining_ms: int = Field(default=700, ge=100)
    query_followup_hard_timeout_ms: int = Field(default=80, ge=10)
    query_rerank_min_remaining_ms: int = Field(default=400, ge=50)
    audit_spillover_path: str = ".kanonrag/audit_spillover.jsonl"

    # Production storage & external endpoint DSNs
    postgres_primary_dsn: str = "postgresql://kanon:kanon@localhost:5432/kanonrag"
    postgres_replica_dsns: list[str] = Field(default_factory=list)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "kanonrag_graph"
    redis_url: str = "redis://localhost:6379/0"
    kafka_bootstrap_servers: str = "localhost:9092"
    minio_endpoint: str = "http://localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadminpassword"
    minio_region: str = "us-east-1"
    mineru_endpoint: str = "http://localhost:8090"
    model_spi_base_url: str = "http://localhost:8088"

    @property
    def cert_hmac_key(self) -> bytes:
        return bytes.fromhex(self.kms_cert_hmac_key_hex)

    @property
    def cert_aes_key(self) -> bytes:
        raw = bytes.fromhex(self.kms_cert_aes_key_hex)
        if len(raw) not in (16, 24, 32):
            raise ValueError("kms_cert_aes_key_hex must decode to 16, 24, or 32 bytes")
        return raw


@lru_cache(maxsize=1)
def get_settings() -> KanonSettings:
    return KanonSettings()
