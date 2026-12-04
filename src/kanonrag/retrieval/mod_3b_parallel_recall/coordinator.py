"""MOD-3B Structured 3-Channel Parallel Recall Coordinator (SPEC-009 §1)."""

from __future__ import annotations

import asyncio

from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import ALL_ACTIVE_REL_TYPES, DegradedOperator
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import QueryPlan, RawRecallBundle, ReadRequestContext
from kanonrag.retrieval.mod_3b_parallel_recall.channel_a_graph import ChannelAGraphRecall
from kanonrag.retrieval.mod_3b_parallel_recall.channel_b_lexical import ChannelBLexicalRecall
from kanonrag.retrieval.mod_3b_parallel_recall.channel_c_vector import ChannelCVectorRecall
from kanonrag.storage.ports.interfaces import GraphStorePort, RelationalStorePort


class Mod3BParallelRecallCoordinator:
    """Runs query embedding + Channels A, B, C concurrently within stage budget."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        graph: GraphStorePort,
        spi_client: ModelSPIClient,
    ) -> None:
        self._settings = settings
        self.channel_a = ChannelAGraphRecall(settings, relational, graph)
        self.channel_b = ChannelBLexicalRecall(relational)
        self.channel_c = ChannelCVectorRecall(settings, relational)
        self._spi = spi_client

    async def recall_all_channels(
        self, ctx: ReadRequestContext, plan: QueryPlan
    ) -> RawRecallBundle:
        bundle = RawRecallBundle()
        stage_budget_sec = max(0.05, min(0.320, (ctx.remaining_ms() - 160) / 1000.0))

        # Launch online query embedding concurrently so A1 symbolic & Channel B lexical never wait!
        embed_task: asyncio.Task[list[float] | None] = asyncio.create_task(
            self._spi.embed_query_online(
                plan.rewritten_query, self._settings.active_embedding_model_id, ctx
            )
        )
        c_attempted = False

        async def _await_embed() -> list[float] | None:
            try:
                return await asyncio.shield(embed_task)
            except Exception:
                ctx.mark_degraded(DegradedOperator.EMBEDDING_RECALL_SKIPPED.value)
                return None

        async def _expand_with_custom_rels(hints: list[str] | None) -> list[str] | None:
            if not hints:
                return None
            list_all_fn = getattr(self.channel_a._relational, "list_all_ontology_rel_types", None)
            extra_custom = (
                [r for r in await list_all_fn() if r not in ALL_ACTIVE_REL_TYPES]
                if callable(list_all_fn)
                else []
            )
            return list(dict.fromkeys([*hints, *extra_custom]))

        async def _run_a() -> None:
            await self.channel_a.locate_seeds_symbolic(plan, bundle)
            q_vec = await _await_embed()
            await self.channel_a.locate_seeds_vector(plan, q_vec, bundle)
            seeds = self.channel_a.select_ordered_seeds(bundle)
            has_hist_subq = any(sq.as_of_valid_date is not None for sq in plan.sub_queries)
            if plan.historical_enabled and plan.as_of_valid_date is not None:
                await self.channel_a.execute_historical_snapshot(
                    seed_ids=seeds,
                    as_of_valid_date=plan.as_of_valid_date,
                    as_of_ingested_at=plan.as_of_ingested_at,
                    rel_types=await _expand_with_custom_rels(plan.rel_type_hints),
                    hops=2,
                    predicate=plan.security_predicate,
                    bundle=bundle,
                )
            else:
                await self.channel_a.execute_active_traversal(
                    seed_ids=seeds,
                    max_hops=2,
                    rel_types=None,
                    direction="BOTH",
                    counterpart_entity_ids=None,
                    predicate=plan.security_predicate,
                    bundle=bundle,
                    max_edges=300,
                )
                if has_hist_subq:
                    for sq in plan.sub_queries:
                        if sq.as_of_valid_date is not None:
                            await self.channel_a.execute_historical_snapshot(
                                seed_ids=seeds,
                                as_of_valid_date=sq.as_of_valid_date,
                                as_of_ingested_at=None,
                                rel_types=await _expand_with_custom_rels(sq.rel_filter),
                                hops=1,
                                predicate=plan.security_predicate,
                                bundle=bundle,
                            )

        async def _run_b() -> None:
            await self.channel_b.execute(plan, bundle)

        async def _run_c() -> None:
            nonlocal c_attempted
            q_vec = await _await_embed()
            if q_vec is None:
                return
            c_attempted = True
            await self.channel_c.execute(plan, q_vec, bundle)

        task_a = asyncio.create_task(_run_a())
        task_b = asyncio.create_task(_run_b())
        task_c = asyncio.create_task(_run_c())
        tasks = [task_a, task_b, task_c]

        done, pending = await asyncio.wait(tasks, timeout=stage_budget_sec)
        storage_errors: list[BaseException] = []
        for t in done:
            exc = t.exception()
            if exc is not None and not isinstance(exc, (asyncio.CancelledError, asyncio.TimeoutError)):
                storage_errors.append(exc)

        for p in pending:
            p.cancel()
        if not embed_task.done():
            embed_task.cancel()
            ctx.mark_degraded(DegradedOperator.EMBEDDING_RECALL_SKIPPED.value)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if embed_task.cancelled() or embed_task.done():
            await asyncio.gather(embed_task, return_exceptions=True)

        attempted_count = 2 + (1 if c_attempted else 0)
        if storage_errors and len(storage_errors) >= attempted_count:
            first_err = storage_errors[0]
            if isinstance(first_err, KanonError):
                raise first_err
            raise KanonError(
                code=ErrorCode.STORAGE_OR_UPSTREAM_UNAVAILABLE,
                message="All recall storage channels failed.",
                details={"reason": str(first_err)},
                trace_id=ctx.trace_id,
            ) from first_err

        return bundle

    async def recall_documents_hybrid(
        self,
        ctx: ReadRequestContext,
        plan: QueryPlan,
        *,
        include_topic_communities: bool = True,
    ) -> RawRecallBundle:
        bundle = RawRecallBundle()
        stage_budget_sec = max(0.05, min(0.320, (ctx.remaining_ms() - 160) / 1000.0))
        embed_task: asyncio.Task[list[float] | None] = asyncio.create_task(
            self._spi.embed_query_online(
                plan.rewritten_query, self._settings.active_embedding_model_id, ctx
            )
        )
        c_attempted = False

        async def _run_b() -> None:
            await self.channel_b.execute(
                plan, bundle, include_communities=include_topic_communities
            )

        async def _run_c() -> None:
            nonlocal c_attempted
            try:
                q_vec = await asyncio.shield(embed_task)
            except Exception:
                ctx.mark_degraded(DegradedOperator.EMBEDDING_RECALL_SKIPPED.value)
                q_vec = None
            if q_vec is None:
                return
            c_attempted = True
            await self.channel_c.execute(plan, q_vec, bundle)

        task_b = asyncio.create_task(_run_b())
        task_c = asyncio.create_task(_run_c())
        done, pending = await asyncio.wait([task_b, task_c], timeout=stage_budget_sec)

        storage_errors: list[BaseException] = []
        for t in done:
            exc = t.exception()
            if exc is not None and not isinstance(exc, (asyncio.CancelledError, asyncio.TimeoutError)):
                storage_errors.append(exc)

        for p in pending:
            p.cancel()
        if not embed_task.done():
            embed_task.cancel()
            ctx.mark_degraded(DegradedOperator.EMBEDDING_RECALL_SKIPPED.value)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if embed_task.cancelled() or embed_task.done():
            await asyncio.gather(embed_task, return_exceptions=True)

        attempted_count = 1 + (1 if c_attempted else 0)
        if storage_errors and len(storage_errors) >= attempted_count:
            first_err = storage_errors[0]
            if isinstance(first_err, KanonError):
                raise first_err
            raise KanonError(
                code=ErrorCode.STORAGE_OR_UPSTREAM_UNAVAILABLE,
                message="All document hybrid recall channels failed.",
                details={"reason": str(first_err)},
                trace_id=ctx.trace_id,
            ) from first_err

        return bundle
