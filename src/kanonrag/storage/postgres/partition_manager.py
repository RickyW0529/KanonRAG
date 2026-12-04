"""Declarative range/list partition lifecycle manager for PostgreSQL 16 (SPEC-012 §2.6)."""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta

import asyncpg

logger = logging.getLogger("kanonrag.storage.partition_manager")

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
                await self._build_indexes_on_conn(conn, model_id)
        return chunk_part, graph_part

    @staticmethod
    async def _build_indexes_on_conn(conn: asyncpg.Connection, model_id: str) -> None:
        sfx = sanitize_model_partition_suffix(model_id)
        chunk_part = f"kb_chunk_embeddings_{sfx}"
        graph_part = f"kb_graph_embeddings_{sfx}"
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
            f"CREATE INDEX IF NOT EXISTS idx_chunk_emb_{sfx}_vis_cat "
            f"ON {chunk_part} (visibility_tier, doc_category) WHERE is_active = TRUE;"
        )
        await conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_chunk_emb_{sfx}_bucket256 "
            f"ON {chunk_part} ((get_byte(decode(md5(chunk_id), 'hex'), 0))) WHERE is_active = TRUE;"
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
        await conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_graph_emb_{sfx}_bucket256 "
            f"ON {graph_part} (target_type, (get_byte(decode(md5(target_id), 'hex'), 0))) WHERE is_active = TRUE;"
        )
        await conn.execute(f"ANALYZE {chunk_part};")
        await conn.execute(f"ANALYZE {graph_part};")

    async def build_vector_partition_indexes(self, model_id: str) -> None:
        sanitize_model_partition_suffix(model_id)
        async with self._pool.acquire() as conn:
            await self._build_indexes_on_conn(conn, model_id)

    async def drop_expired_daily_partitions(
        self,
        base_date: date | None = None,
        retention_days: int = 7,
        max_consumed_scn: int | None = None,
    ) -> list[str]:
        """Drop daily `kb_idempotency_keys` & `kb_outbox_events` partitions older than `retention_days` (SPEC-012 §2.6)."""
        anchor = base_date or date.today()
        cutoff = anchor - timedelta(days=retention_days)
        cutoff_sfx = cutoff.strftime("%Y%m%d")
        dropped: list[str] = []
        async with self._pool.acquire() as conn:
            for tbl in ("kb_idempotency_keys", "kb_outbox_events"):
                rows = await conn.fetch(
                    """
                    SELECT c.relname AS part_name
                    FROM pg_inherits i
                    JOIN pg_class p ON p.oid = i.inhparent
                    JOIN pg_class c ON c.oid = i.inhrelid
                    WHERE p.relname = $1
                      AND c.relname ~ ('^' || $1 || '_p[0-9]{8}$')
                    ORDER BY c.relname ASC
                    """,
                    tbl,
                )
                for r in rows:
                    pname = str(r["part_name"])
                    if not pname.startswith(f"{tbl}_p"):
                        continue
                    sfx = pname.rsplit("_p", 1)[-1]
                    if sfx >= cutoff_sfx:
                        continue
                    if tbl == "kb_outbox_events":
                        try:
                            part_max_scn = await conn.fetchval(
                                f"SELECT MAX(commit_scn) FROM {pname};"
                            )
                        except Exception:
                            logger.warning(
                                "Skipping drop of outbox partition %s: failed to query MAX(commit_scn)",
                                pname,
                                exc_info=True,
                            )
                            continue
                        if part_max_scn is not None:
                            consumed_scn = max_consumed_scn
                            cursor_max_scn: int | None = None
                            if consumed_scn is None:
                                try:
                                    cursor_max_scn = await conn.fetchval(
                                        "SELECT COALESCE(MAX(last_scn), 0) FROM kb_outbox_consumer_cursor;"
                                    )
                                except Exception:
                                    logger.warning(
                                        "Skipping drop of outbox partition %s: failed to query kb_outbox_consumer_cursor",
                                        pname,
                                        exc_info=True,
                                    )
                                    continue
                                consumed_scn = cursor_max_scn
                            if consumed_scn is None or int(part_max_scn) > int(consumed_scn):
                                continue
                            if int(part_max_scn) == int(consumed_scn):
                                try:
                                    if cursor_max_scn is None:
                                        cursor_max_scn = await conn.fetchval(
                                            "SELECT COALESCE(MAX(last_scn), 0) FROM kb_outbox_consumer_cursor;"
                                        )
                                    if cursor_max_scn is None or int(cursor_max_scn) < int(
                                        part_max_scn
                                    ):
                                        continue
                                    if int(cursor_max_scn) == int(part_max_scn):
                                        part_max_seq = await conn.fetchval(
                                            f"SELECT MAX(tx_op_seq) FROM {pname} WHERE commit_scn = $1;",
                                            int(part_max_scn),
                                        )
                                        cursor_seq = await conn.fetchval(
                                            "SELECT MAX(last_seq) FROM kb_outbox_consumer_cursor WHERE last_scn = $1;",
                                            int(part_max_scn),
                                        )
                                        if (
                                            part_max_seq is None
                                            or cursor_seq is None
                                            or int(part_max_seq) > int(cursor_seq)
                                        ):
                                            continue
                                except Exception:
                                    logger.warning(
                                        "Skipping drop of outbox partition %s: failed to verify intra-SCN cursor seq",
                                        pname,
                                        exc_info=True,
                                    )
                                    continue
                    await conn.execute(
                        f"ALTER TABLE {tbl} DETACH PARTITION {pname} CONCURRENTLY;"
                    )
                    await conn.execute(f"DROP TABLE IF EXISTS {pname};")
                    dropped.append(pname)
        return dropped

    async def drop_expired_monthly_audit_partitions(
        self,
        base_date: date | None = None,
        retention_months: int = 12,
    ) -> list[str]:
        """Detach & drop monthly `kb_query_audit_log` partitions older than `retention_months` (SPEC-012 §2.6)."""
        anchor = base_date or date.today()
        cutoff_total = (anchor.year * 12 + (anchor.month - 1)) - retention_months
        cy, cm = divmod(cutoff_total, 12)
        cm += 1
        cutoff_sfx = f"{cy:04d}{cm:02d}"
        dropped: list[str] = []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT c.relname AS part_name
                FROM pg_inherits i
                JOIN pg_class p ON p.oid = i.inhparent
                JOIN pg_class c ON c.oid = i.inhrelid
                WHERE p.relname = 'kb_query_audit_log'
                  AND c.relname ~ '^kb_query_audit_log_p[0-9]{6}$'
                ORDER BY c.relname ASC
                """
            )
            for r in rows:
                pname = str(r["part_name"])
                sfx = pname.rsplit("_p", 1)[-1]
                if sfx < cutoff_sfx:
                    await conn.execute(
                        f"ALTER TABLE kb_query_audit_log DETACH PARTITION {pname} CONCURRENTLY;"
                    )
                    await conn.execute(f"DROP TABLE IF EXISTS {pname};")
                    dropped.append(pname)
        return dropped

    async def detach_and_drop_vector_model_partitions(self, model_id: str) -> None:
        sfx = sanitize_model_partition_suffix(model_id)
        async with self._pool.acquire() as conn:
            for parent, part in (
                ("kb_chunk_embeddings", f"kb_chunk_embeddings_{sfx}"),
                ("kb_graph_embeddings", f"kb_graph_embeddings_{sfx}"),
            ):
                await conn.execute(f"ALTER TABLE {parent} DETACH PARTITION {part} CONCURRENTLY;")
                await conn.execute(f"DROP TABLE IF EXISTS {part};")
