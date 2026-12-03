"""KanonRAG Application Runtime Container & FastAPI Factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from kanonrag.adapters.doc_parser.mineru_client import DocumentParserAdapter
from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.adapters.model_spi.pools import DualModelConnectionPools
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
from kanonrag.storage.postgres.repositories import PostgresRelationalStore
from kanonrag.storage.redis_cache.state_store import RedisStateStore
from kanonrag.synchronization.mod_2a_cdc_dispatcher.dispatcher import Mod2ACdcDispatcher
from kanonrag.synchronization.mod_2b_view_sync.community_builder import TopicCommunityBuilder
from kanonrag.synchronization.mod_2b_view_sync.graph_consumer import GraphAndCommunityConsumer
from kanonrag.synchronization.mod_2b_view_sync.model_switcher import VectorModelSwitcher
from kanonrag.synchronization.mod_2b_view_sync.vector_consumer import DualVectorConsumer
from kanonrag.synchronization.mod_2c_reconciler.reconciler import BucketReconciler
from kanonrag.synchronization.mod_2c_reconciler.watermark import WatermarkController


async def build_production_storage_bundle(
    settings: KanonSettings,
) -> tuple[StorageBundle, list[object]]:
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
    graph_store = Neo4jGraphStore.from_credentials(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
    )
    redis_store = RedisStateStore.from_url(settings.redis_url)
    kafka_bus = KafkaEventBus(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        num_partitions=settings.sync_cdc_partitions,
    )
    await kafka_bus.start()
    minio_store = MinioHttpObjectStore(settings.minio_endpoint)

    closables: list[object] = [primary_pool, *replica_pools, graph_store, redis_store, kafka_bus, minio_store]
    bundle = StorageBundle(
        relational=rel_store,
        graph=graph_store,
        cache=redis_store,
        bus=kafka_bus,
        objects=minio_store,
    )
    return bundle, closables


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
        self.community_builder = TopicCommunityBuilder(self.storage.relational)
        self.graph_consumer = GraphAndCommunityConsumer(
            self.settings,
            self.storage.bus,
            self.storage.graph,
            self.community_builder,
            self.watermarks,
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

    async def sync_once(self, *, run_leiden: bool = False) -> dict[str, int | str]:
        """Run one full pass of MOD-1B -> MOD-2A (+ idle heartbeats) -> MOD-2B-1 & MOD-2B-2 -> MOD-2C watermarks."""
        parsed_docs = await self.mod_1b.drain_queue_once(max_tasks=50)
        cdc_dispatched = await self.mod_2a.drain_standalone_outbox()
        heartbeats = await self.mod_2a.emit_idle_heartbeats(force_all=True)
        graph_events = await self.graph_consumer.poll_all_partitions_once(max_per_partition=500)
        vec_events = await self.vector_consumer.poll_all_partitions_once(max_per_partition=500)
        if run_leiden:
            for cat in ("POLICY", "REPORT", "AUDIT", "EXTERNAL"):
                await self.community_builder.recompute_leiden_for_category(cat)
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


def create_app(
    runtime: KanonRuntime | None = None,
    settings: KanonSettings | None = None,
) -> FastAPI:
    cfg = settings or (runtime.settings if runtime else get_settings())
    explicit_runtime = runtime is not None

    @asynccontextmanager
    async def _lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        closables: list[object] = []
        if not explicit_runtime and cfg.runtime_mode == "production":
            prod_bundle, closables = await build_production_storage_bundle(cfg)
            app_inst.state.kanon_runtime = KanonRuntime(settings=cfg, storage=prod_bundle)
        try:
            yield
        finally:
            for res in closables:
                close_fn = getattr(res, "close", None)
                if callable(close_fn):
                    await close_fn()

    rt = runtime or KanonRuntime(settings=cfg)

    app = FastAPI(
        title="KanonRAG Engine",
        version="0.1.0",
        description="Enterprise bi-temporal knowledge graph and hybrid document retrieval engine",
        lifespan=_lifespan,
    )
    app.state.kanon_runtime = rt

    @app.exception_handler(KanonError)
    async def _handle_kanon_error(request: Request, exc: KanonError) -> JSONResponse:
        return build_kanon_error_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return build_validation_error_response(request, exc)

    @app.get("/healthz", tags=["System"])
    async def healthz() -> dict[str, str]:
        g_lsn, d_lsn = await rt.storage.cache.get_dual_watermarks()
        return {
            "status": "ok",
            "runtime_mode": rt.settings.runtime_mode,
            "gateway_role": rt.settings.gateway_role,
            "active_embedding_model_id": rt.settings.active_embedding_model_id,
            "graph_lsn": g_lsn,
            "doc_lsn": d_lsn,
        }

    if cfg.gateway_role in ("all", "read"):
        app.include_router(create_read_gateway_router())
    if cfg.gateway_role in ("all", "write"):
        app.include_router(create_write_gateway_router())

    return app
