"""MOD-3B Structured 3-Channel Parallel Recall Coordinator (SPEC-009 §1)."""

from __future__ import annotations

import asyncio

from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.config.settings import KanonSettings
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

        q_vec = await self._spi.embed_query_online(
            plan.rewritten_query, self._settings.active_embedding_model_id, ctx
        )

        async def _run_a() -> None:
            seeds = await self.channel_a.locate_seeds(plan, q_vec, bundle)
            has_hist_subq = any(sq.as_of_valid_date is not None for sq in plan.sub_queries)
            if plan.historical_enabled and plan.as_of_valid_date is not None:
                await self.channel_a.execute_historical_snapshot(
                    seed_ids=seeds,
                    as_of_valid_date=plan.as_of_valid_date,
                    as_of_ingested_at=plan.as_of_ingested_at,
                    rel_types=plan.rel_type_hints or None,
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
                                rel_types=sq.rel_filter or None,
                                hops=1,
                                predicate=plan.security_predicate,
                                bundle=bundle,
                            )

        async def _run_b() -> None:
            await self.channel_b.execute(plan, bundle)

        async def _run_c() -> None:
            await self.channel_c.execute(plan, q_vec, bundle)

        tasks = [
            asyncio.create_task(_run_a()),
            asyncio.create_task(_run_b()),
            asyncio.create_task(_run_c()),
        ]
        done, pending = await asyncio.wait(tasks, timeout=stage_budget_sec)
        for d in done:
            _ = d.exception()
        for p in pending:
            p.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        return bundle

    async def recall_documents_hybrid(
        self,
        ctx: ReadRequestContext,
        plan: QueryPlan,
        *,
        include_topic_communities: bool = True,
    ) -> RawRecallBundle:
        bundle = RawRecallBundle()
        q_vec = await self._spi.embed_query_online(
            plan.rewritten_query, self._settings.active_embedding_model_id, ctx
        )
        await asyncio.gather(
            self.channel_b.execute(plan, bundle, include_communities=include_topic_communities),
            self.channel_c.execute(plan, q_vec, bundle),
        )
        return bundle
