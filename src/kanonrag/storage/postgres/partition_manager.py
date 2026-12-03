"""Declarative range/list partition lifecycle manager for PostgreSQL 16 (SPEC-012 §2.6)."""

from __future__ import annotations

import re
from datetime import date, timedelta

import asyncpg

_SAFE_MODEL_IDENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")


def sanitize_model_partition_suffix(model_id: str) -> str:
    if not _SAFE_MODEL_IDENT_RE.fullmatch(model_id):
        raise ValueError(f"Unsafe model_id for SQL partition identifier: {model_id!r}")
    return re.sub(r"[^a-z0-9_]", "_", model_id.lower())


class PostgresPartitionManager:
    """Manages daily/monthly range partitions and LIST(model_id) vector partitions."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def precreate_daily_partitions(
        self, base_date: date | None = None, days_ahead: int = 7
    ) -> list[str]:
        anchor = base_date or date.today()
        created: list[str] = []
        async with self._pool.acquire() as conn:
            for offset in range(-1, days_ahead + 1):
                day = anchor + timedelta(days=offset)
                nxt = day + timedelta(days=1)
                suffix = day.strftime("%Y%m%d")
                for tbl in ("kb_idempotency_keys", "kb_outbox_events"):
                    part_name = f"{tbl}_p{suffix}"
                    sql = (
                        f"CREATE TABLE IF NOT EXISTS {part_name} "
                        f"PARTITION OF {tbl} FOR VALUES FROM ('{day.isoformat()}') TO ('{nxt.isoformat()}');"
                    )
                    await conn.execute(sql)
                    created.append(part_name)
        return created

    async def precreate_monthly_audit_partitions(
        self, base_date: date | None = None, months_ahead: int = 3
    ) -> list[str]:
        anchor = base_date or date.today()
        created: list[str] = []
        year, month = anchor.year, anchor.month
        async with self._pool.acquire() as conn:
            for i in range(months_ahead + 1):
                m_total = (year * 12 + (month - 1)) + i
                y1, m1 = divmod(m_total, 12)
                m1 += 1
                y2, m2 = divmod(m_total + 1, 12)
                m2 += 1
                part_name = f"kb_query_audit_log_p{y1:04d}{m1:02d}"
                sql = (
                    f"CREATE TABLE IF NOT EXISTS {part_name} "
                    f"PARTITION OF kb_query_audit_log "
                    f"FOR VALUES FROM ('{y1:04d}-{m1:02d}-01 00:00:00+00') "
                    f"TO ('{y2:04d}-{m2:02d}-01 00:00:00+00');"
                )
                await conn.execute(sql)
                created.append(part_name)
        return created

    async def create_vector_model_partitions(
        self, model_id: str, build_indexes: bool = False
    ) -> tuple[str, str]:
        sfx = sanitize_model_partition_suffix(model_id)
        escaped_model = model_id.replace("'", "''")
        chunk_part = f"kb_chunk_embeddings_{sfx}"
        graph_part = f"kb_graph_embeddings_{sfx}"
        async with self._pool.acquire() as conn:
            await conn.execute(
                f"CREATE TABLE IF NOT EXISTS {chunk_part} "
                f"PARTITION OF kb_chunk_embeddings FOR VALUES IN ('{escaped_model}');"
            )
            await conn.execute(
                f"CREATE TABLE IF NOT EXISTS {graph_part} "
                f"PARTITION OF kb_graph_embeddings FOR VALUES IN ('{escaped_model}');"
            )
            if build_indexes:
                await self.build_vector_partition_indexes(model_id)
        return chunk_part, graph_part

    async def build_vector_partition_indexes(self, model_id: str) -> None:
        sfx = sanitize_model_partition_suffix(model_id)
        chunk_part = f"kb_chunk_embeddings_{sfx}"
        graph_part = f"kb_graph_embeddings_{sfx}"
        async with self._pool.acquire() as conn:
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_chunk_emb_{sfx}_hnsw_active "
                f"ON {chunk_part} USING hnsw (embedding vector_cosine_ops) "
                f"WITH (m = 16, ef_construction = 128) WHERE is_active = TRUE;"
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_chunk_emb_{sfx}_narrow_filter "
                f"ON {chunk_part} (org_code, doc_category, visibility_tier) WHERE is_active = TRUE;"
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_graph_emb_{sfx}_entity_hnsw "
                f"ON {graph_part} USING hnsw (embedding vector_cosine_ops) "
                f"WITH (m = 16, ef_construction = 128) WHERE target_type = 'ENTITY' AND is_active = TRUE;"
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_graph_emb_{sfx}_fact_hnsw "
                f"ON {graph_part} USING hnsw (embedding vector_cosine_ops) "
                f"WITH (m = 16, ef_construction = 128) WHERE target_type = 'FACT' AND is_active = TRUE;"
            )
            await conn.execute(f"ANALYZE {chunk_part};")
            await conn.execute(f"ANALYZE {graph_part};")

    async def detach_and_drop_vector_model_partitions(self, model_id: str) -> None:
        sfx = sanitize_model_partition_suffix(model_id)
        for parent, part in (
            ("kb_chunk_embeddings", f"kb_chunk_embeddings_{sfx}"),
            ("kb_graph_embeddings", f"kb_graph_embeddings_{sfx}"),
        ):
            async with self._pool.acquire() as conn:
                await conn.execute(f"ALTER TABLE {parent} DETACH PARTITION {part} CONCURRENTLY;")
                await conn.execute(f"DROP TABLE IF EXISTS {part};")
