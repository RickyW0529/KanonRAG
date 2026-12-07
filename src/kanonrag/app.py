"""KanonRAG Application Runtime Container & FastAPI Factory."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from kanonrag.adapters.doc_parser.mineru_client import DocumentParserAdapter
from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.adapters.model_spi.pools import DualModelConnectionPools
from kanonrag.core.codecs.lsn import ZERO_LSN_HEX
from kanonrag.core.config.settings import KanonSettings, get_settings
from kanonrag.core.domain.errors import KanonError
from kanonrag.gateway.middleware.guards import (
    GatewayRateLimiter,
    build_kanon_error_response,
    build_validation_error_response,
)
from kanonrag.gateway.read_gateway.router import create_read_gateway_router
from kanonrag.gateway.write_gateway.router import create_write_gateway_router
from kanonrag.ingestion.mod_1a_tx_writer.service import Mod1ATransactionService
from kanonrag.ingestion.mod_1b_doc_pipeline.orchestrator import Mod1BDocumentOrchestrator
from kanonrag.retrieval.pipeline.service import OnlineRetrievalPipeline
from kanonrag.storage.kafka_s3.production_bus import KafkaEventBus, MinioHttpObjectStore
from kanonrag.storage.memory.standalone_stores import create_standalone_storage_bundle
from kanonrag.storage.neo4j.graph_store import Neo4jGraphStore
from kanonrag.storage.ports.interfaces import StorageBundle
from kanonrag.storage.postgres.partition_manager import PostgresPartitionManager
from kanonrag.storage.postgres.repositories import PostgresRelationalStore
from kanonrag.storage.redis_cache.state_store import RedisStateStore
from kanonrag.synchronization.mod_2a_cdc_dispatcher.capture import (
    OutboxGapBarrierScanner,
    PostgresLogicalSlotScanner,
)
from kanonrag.synchronization.mod_2a_cdc_dispatcher.dispatcher import (
    CdcBatchScannerPort,
    Mod2ACdcDispatcher,
)
from kanonrag.synchronization.mod_2b_view_sync.community_builder import TopicCommunityBuilder
from kanonrag.synchronization.mod_2b_view_sync.graph_consumer import GraphAndCommunityConsumer
from kanonrag.synchronization.mod_2b_view_sync.model_switcher import VectorModelSwitcher
from kanonrag.synchronization.mod_2b_view_sync.vector_consumer import DualVectorConsumer
from kanonrag.synchronization.mod_2c_reconciler.reconciler import BucketReconciler
from kanonrag.synchronization.mod_2c_reconciler.watermark import WatermarkController

logger = logging.getLogger("kanonrag.app")


async def build_production_storage_bundle(
    settings: KanonSettings,
) -> tuple[StorageBundle, list[object], CdcBatchScannerPort]:
    """Connect PostgreSQL 16 (`asyncpg`), Neo4j 5.x, Redis 7.x Lua, Kafka KRaft & MinIO."""
    primary_pool = await asyncpg.create_pool(dsn=settings.postgres_primary_dsn, min_size=2, max_size=16)
    replica_pools = [
        await asyncpg.create_pool(dsn=dsn, min_size=1, max_size=16)
        for dsn in settings.postgres_replica_dsns
    ]
    rel_store = PostgresRelationalStore(
        primary_pool=primary_pool,
        replica_pools=replica_pools,
        cdc_mode=settings.cdc_capture_mode,
    )
    await rel_store.refresh_lsn_watermarks(min_interval_ms=0)

    graph_store = Neo4jGraphStore.from_credentials(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
    )
    redis_store = RedisStateStore.from_url(settings.redis_url)
    cdc_scanner: CdcBatchScannerPort
    if settings.cdc_capture_mode == "outbox":
        cdc_scanner = OutboxGapBarrierScanner(
            primary_pool,
            gap_timeout_ms=settings.sync_outbox_gap_timeout_ms,
            state_cache=redis_store,
        )
    else:
        cdc_scanner = PostgresLogicalSlotScanner(primary_pool)
    kafka_bus = KafkaEventBus(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        num_partitions=settings.sync_cdc_partitions,
    )
    await kafka_bus.start()
    minio_store = MinioHttpObjectStore(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        region=settings.minio_region,
    )

    closables: list[object] = [
        cdc_scanner,
        primary_pool,
        *replica_pools,
        graph_store,
        redis_store,
        kafka_bus,
        minio_store,
    ]
    bundle = StorageBundle(
        relational=rel_store,
        graph=graph_store,
        cache=redis_store,
        bus=kafka_bus,
        objects=minio_store,
    )
    return bundle, closables, cdc_scanner


class KanonRuntime:
    """Wires all four subsystems (`MOD-1`, `MOD-2`, `MOD-3`, `MOD-4`) and outbound adapters."""

    def __init__(
        self,
        settings: KanonSettings | None = None,
        *,
        storage: StorageBundle | None = None,
        spi_client: ModelSPIClient | None = None,
        auto_sync_in_standalone: bool | None = None,
    ) -> None:
        self.settings = settings or KanonSettings()
        self.storage = storage or create_standalone_storage_bundle(
            active_model_id=self.settings.active_embedding_model_id,
            num_partitions=self.settings.sync_cdc_partitions,
        )
        if spi_client is not None:
            self.spi_client = spi_client
        elif self.settings.runtime_mode == "production":
            pools = DualModelConnectionPools(self.settings.model_spi_base_url)
            self.spi_client = ModelSPIClient(self.settings, pools=pools)
        else:
            self.spi_client = ModelSPIClient(self.settings)

        self.auto_sync_in_standalone = (
            (self.settings.runtime_mode == "standalone")
            if auto_sync_in_standalone is None
            else auto_sync_in_standalone
        )

        self.rate_limiter = GatewayRateLimiter(
            qps_limit=self.settings.gateway_caller_qps_limit,
            max_inflight=self.settings.gateway_caller_max_inflight,
        )
        self.doc_parser = DocumentParserAdapter(
            self.settings,
            self.storage.objects,
            use_remote_mineru=(self.settings.runtime_mode == "production"),
        )

        # Subsystem 1 (MOD-1A & MOD-1B)
        self.mod_1a = Mod1ATransactionService(
            self.settings,
            self.storage.relational,
            self.storage.cache,
            self.storage.bus,
            objects=self.storage.objects,
        )
        self.mod_1b = Mod1BDocumentOrchestrator(
            self.settings,
            self.storage.relational,
            self.storage.bus,
            self.doc_parser,
            self.spi_client,
            self.mod_1a,
        )

        # Subsystem 2 (MOD-2A, MOD-2B-1, MOD-2B-2, MOD-2C)
        self.mod_2a = Mod2ACdcDispatcher(
            self.settings, self.storage.relational, self.storage.bus
        )
        self.watermarks = WatermarkController(self.settings, self.storage.cache)
        attach_rebal = getattr(self.storage.bus, "attach_rebalance_callback", None)
        if callable(attach_rebal):
            attach_rebal(self.watermarks.on_partitions_assigned)
        self.community_builder = TopicCommunityBuilder(self.storage.relational)
        self.graph_consumer = GraphAndCommunityConsumer(
            self.settings,
            self.storage.bus,
            self.storage.graph,
            self.community_builder,
            self.watermarks,
            relational=self.storage.relational,
        )
        self.vector_consumer = DualVectorConsumer(
            self.settings,
            self.storage.bus,
            self.storage.relational,
            self.spi_client,
            self.watermarks,
        )
        self.reconciler = BucketReconciler(
            self.settings,
            self.storage.relational,
            self.storage.graph,
            self.storage.cache,
            self.mod_2a,
            self.community_builder,
            recheck_delay_ms=0 if self.settings.runtime_mode == "standalone" else 1500,
        )
        self.model_switcher = VectorModelSwitcher(
            self.settings,
            self.storage.relational,
            self.storage.bus,
            self.spi_client,
            self.vector_consumer,
            self.reconciler,
        )

        # Subsystem 3 (MOD-3A, MOD-3B, MOD-3C, MOD-3D)
        self.retrieval = OnlineRetrievalPipeline(
            self.settings,
            self.storage.relational,
            self.storage.graph,
            self.storage.cache,
            self.spi_client,
        )

    async def close(self) -> None:
        """Flush buffered audit records and close outbound HTTP/2 connection pools."""
        await self.retrieval.audit.flush_audit_batch(max_items=8192)
        pools = getattr(self.spi_client, "_pools", None)
        if pools is not None:
            await pools.close()

    async def sync_once(self, *, run_leiden: bool = False) -> dict[str, int | str]:
        """Run one full pass of MOD-1B -> MOD-2A (+ idle heartbeats) -> MOD-2B-1 & MOD-2B-2 -> MOD-2C watermarks."""
        refresh_fn = getattr(self.storage.relational, "refresh_lsn_watermarks", None)
        if callable(refresh_fn):
            await refresh_fn(min_interval_ms=0)
        parsed_docs = await self.mod_1b.drain_queue_once(max_tasks=50)
        cdc_dispatched = await self.mod_2a.poll_and_dispatch_once()
        heartbeats = await self.mod_2a.emit_idle_heartbeats(force_all=True)
        graph_events = await self.graph_consumer.poll_all_partitions_once(max_per_partition=500)
        vec_events = await self.vector_consumer.poll_all_partitions_once(max_per_partition=500)
        if run_leiden:
            for cat in ("POLICY", "REPORT", "AUDIT", "EXTERNAL"):
                await self.community_builder.recompute_leiden_for_category(cat)
        elif self.settings.runtime_mode == "standalone" and (
            len(parsed_docs) > 0 or bool(self.community_builder.dirty_categories)
        ):
            doc_map = (
                await self.storage.relational.get_documents_map(
                    [doc_id for doc_id, _ in parsed_docs]
                )
                if parsed_docs
                else {}
            )
            categories = list(
                dict.fromkeys(
                    [
                        *(
                            doc_map[doc_id].doc_category
                            for doc_id, _ in parsed_docs
                            if doc_id in doc_map
                        ),
                        *sorted(self.community_builder.dirty_categories),
                    ]
                )
            )
            for cat in categories:
                await self.community_builder.recompute_leiden_for_category(cat)
        await self.retrieval.audit.flush_audit_batch(max_items=500)
        await self.retrieval.audit.replay_spillover_to_db(max_items=500)
        g_lsn, d_lsn = await self.storage.cache.get_dual_watermarks()
        return {
            "parsed_docs": len(parsed_docs),
            "cdc_dispatched": cdc_dispatched,
            "heartbeats": heartbeats,
            "graph_events": graph_events,
            "vector_events": vec_events,
            "graph_lsn": g_lsn,
            "doc_lsn": d_lsn,
        }

    async def run_partition_maintenance_once(self) -> dict[str, int]:
        """Pre-create upcoming daily/monthly partitions and detach+drop expired partitions (#25)."""
        primary_pool = getattr(self.storage.relational, "_primary", None)
        if primary_pool is None:
            return {"precreated": 0, "dropped": 0}
        pmgr = PostgresPartitionManager(primary_pool)
        daily = await pmgr.precreate_daily_partitions()
        monthly = await pmgr.precreate_monthly_audit_partitions()
        dropped_daily = await pmgr.drop_expired_daily_partitions(
            retention_days=self.settings.sync_kafka_retention_days,
            max_consumed_scn=self.mod_2a.max_consumed_outbox_scn(),
        )
        dropped_monthly = await pmgr.drop_expired_monthly_audit_partitions()
        return {
            "precreated": len(daily) + len(monthly),
            "dropped": len(dropped_daily) + len(dropped_monthly),
        }

    async def run_background_workers(
        self,
        stop_event: asyncio.Event | None = None,
        *,
        poll_interval_ms: int = 100,
        partition_maint_interval_ms: int = 3_600_000,
        stuck_doc_scan_interval_ms: int = 30_000,
    ) -> None:
        """Continuous daemon loop driving MOD-1B, MOD-2A, MOD-2B, MOD-2C, partitions & spillover replay."""
        reconcile_bucket_cursor = 0
        last_reconcile_ms = 0
        last_leiden_ms = 0
        last_partition_maint_ms = 0
        last_stuck_scan_ms = 0

        while stop_event is None or not stop_event.is_set():
            try:
                scanner = getattr(self.mod_2a, "_outbox_scanner", None)
                start_leader = getattr(scanner, "start_leader_session", None)
                if callable(start_leader):
                    await start_leader()
                now_ms = int(time.time() * 1000)
                if (
                    last_stuck_scan_ms == 0
                    or now_ms - last_stuck_scan_ms >= stuck_doc_scan_interval_ms
                ):
                    last_stuck_scan_ms = now_ms
                    await self.mod_1b.requeue_stuck_documents()

                refresh_fn = getattr(self.storage.relational, "refresh_lsn_watermarks", None)
                if callable(refresh_fn):
                    await refresh_fn()
                await self.mod_1b.drain_queue_once(max_tasks=10)
                await self.mod_2a.poll_and_dispatch_once(limit=500)
                await self.mod_2a.emit_idle_heartbeats(force_all=False)
                await self.graph_consumer.poll_all_partitions_once(max_per_partition=200)
                await self.vector_consumer.poll_all_partitions_once(max_per_partition=200)
                await self.retrieval.audit.flush_audit_batch(max_items=200)
                await self.retrieval.audit.replay_spillover_to_db(max_items=100)

                if (
                    last_partition_maint_ms == 0
                    or now_ms - last_partition_maint_ms >= partition_maint_interval_ms
                ):
                    last_partition_maint_ms = now_ms
                    await self.run_partition_maintenance_once()

                now_ms = int(time.time() * 1000)
                if now_ms - last_reconcile_ms >= 5000:
                    last_reconcile_ms = now_ms
                    b_id = reconcile_bucket_cursor % self.settings.sync_reconcile_bucket_count
                    reconcile_bucket_cursor += 1
                    for lk in ("GRAPH_FACT", "VEC_CHUNK", "VEC_ENTITY", "VEC_FACT"):
                        await self.reconciler.reconcile_single_bucket(lk, b_id)
                    if b_id == 0:
                        await self.reconciler.reconcile_community_coverage()

                if now_ms - last_leiden_ms >= 900_000:
                    last_leiden_ms = now_ms
                    for cat in ("POLICY", "REPORT", "AUDIT", "EXTERNAL"):
                        await self.community_builder.recompute_leiden_for_category(cat)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Background worker iteration encountered transient error; continuing.")

            await asyncio.sleep(poll_interval_ms / 1000.0)


def create_app(
    runtime: KanonRuntime | None = None,
    settings: KanonSettings | None = None,
    *,
    enable_background_workers: bool = False,
) -> FastAPI:
    cfg = settings or (runtime.settings if runtime else get_settings())
    explicit_runtime = runtime is not None

    @asynccontextmanager
    async def _lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        closables: list[object] = []
        worker_stop = asyncio.Event()
        worker_task: asyncio.Task[None] | None = None
        if not explicit_runtime and cfg.runtime_mode == "production":
            prod_bundle, closables, cdc_scanner = await build_production_storage_bundle(cfg)
            prod_rt = KanonRuntime(settings=cfg, storage=prod_bundle)
            if enable_background_workers:
                start_leader = getattr(cdc_scanner, "start_leader_session", None)
                if callable(start_leader):
                    await start_leader()
                prod_rt.mod_2a.attach_outbox_scanner(cdc_scanner)
            app_inst.state.kanon_runtime = prod_rt
        if enable_background_workers:
            worker_task = asyncio.create_task(
                app_inst.state.kanon_runtime.run_background_workers(worker_stop)
            )
        try:
            yield
        finally:
            if worker_task is not None:
                worker_stop.set()
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
            active_rt: KanonRuntime | None = getattr(app_inst.state, "kanon_runtime", None)
            if active_rt is not None and not explicit_runtime:
                await active_rt.close()
            for res in closables:
                close_fn = getattr(res, "close", None)
                if callable(close_fn):
                    await close_fn()

    app = FastAPI(
        title="KanonRAG Engine",
        version="0.1.0",
        description="Enterprise bi-temporal knowledge graph and hybrid document retrieval engine",
        lifespan=_lifespan,
    )
    if runtime is not None:
        app.state.kanon_runtime = runtime
    elif cfg.runtime_mode == "standalone":
        app.state.kanon_runtime = KanonRuntime(settings=cfg)

    @app.exception_handler(KanonError)
    async def _handle_kanon_error(request: Request, exc: KanonError) -> JSONResponse:
        return build_kanon_error_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return build_validation_error_response(request, exc)

    @app.get("/healthz", tags=["System"])
    async def healthz(request: Request) -> dict[str, str]:
        cur_rt: KanonRuntime = request.app.state.kanon_runtime
        # GW-WRITE healthz must not hard-depend on Redis availability (#31)
        if cur_rt.settings.gateway_role == "write":
            try:
                g_lsn, d_lsn = await cur_rt.storage.cache.get_dual_watermarks()
            except Exception:
                g_lsn, d_lsn = ZERO_LSN_HEX, ZERO_LSN_HEX
        else:
            g_lsn, d_lsn = await cur_rt.storage.cache.get_dual_watermarks()
        return {
            "status": "ok",
            "runtime_mode": cur_rt.settings.runtime_mode,
            "gateway_role": cur_rt.settings.gateway_role,
            "active_embedding_model_id": cur_rt.settings.active_embedding_model_id,
            "graph_lsn": g_lsn,
            "doc_lsn": d_lsn,
        }

    if cfg.gateway_role in ("all", "read"):
        app.include_router(create_read_gateway_router())
    if cfg.gateway_role in ("all", "write"):
        app.include_router(create_write_gateway_router())

    return app
