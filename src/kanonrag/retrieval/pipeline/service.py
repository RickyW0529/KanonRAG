"""Subsystem 3 End-to-End Online Retrieval Pipeline Orchestrator (SPEC-008 ~ SPEC-011)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import ALL_ACTIVE_REL_TYPES, QueryMode
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import RawRecallBundle, ReadRequestContext
from kanonrag.retrieval.mod_3a_query_planner.planner import (
    Mod3AQueryPlanner,
    check_remaining_budget_or_503,
)
from kanonrag.retrieval.mod_3a_query_planner.security import build_security_predicate
from kanonrag.retrieval.mod_3a_query_planner.session_watermarks import bind_watermarks_and_replica
from kanonrag.retrieval.mod_3b_parallel_recall.coordinator import (
    Mod3BParallelRecallCoordinator,
)
from kanonrag.retrieval.mod_3c_subgraph_ranker.followup_recall import Mod3CSubgraphRanker
from kanonrag.retrieval.mod_3d_rerank_guard.audit_session import AuditAndSessionPostProcessor
from kanonrag.retrieval.mod_3d_rerank_guard.masking import VisibilityMaskingGuard
from kanonrag.retrieval.mod_3d_rerank_guard.reranker import rerank_and_select_chunks
from kanonrag.storage.ports.interfaces import (
    GraphStorePort,
    RelationalStorePort,
    StateCachePort,
)


class OnlineRetrievalPipeline:
    """Wires MOD-3A -> MOD-3B -> MOD-3C -> MOD-3D across all 5 read endpoints."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        graph: GraphStorePort,
        cache: StateCachePort,
        spi_client: ModelSPIClient,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._graph = graph
        self._cache = cache
        self._spi = spi_client
        self.mod_3a = Mod3AQueryPlanner(settings, relational, cache)
        self.mod_3b = Mod3BParallelRecallCoordinator(settings, relational, graph, spi_client)
        self.mod_3c = Mod3CSubgraphRanker(settings, relational)
        self.masking = VisibilityMaskingGuard(relational)
        self.audit = AuditAndSessionPostProcessor(settings, relational, cache)

    async def _sync_graph_known_rel_types(self, *, include_inactive: bool = False) -> None:
        reg_fn = getattr(self._graph, "register_known_rel_types", None)
        if not callable(reg_fn):
            return
        if include_inactive:
            list_all_fn = getattr(self._relational, "list_all_ontology_rel_types", None)
            if callable(list_all_fn):
                reg_fn(await list_all_fn())
                return
        active_rules = await self._relational.list_active_ontology_rules()
        reg_fn(active_rules.keys())

    async def retrieve_evidence(
        self, ctx: ReadRequestContext, payload: dict[str, Any]
    ) -> dict[str, Any]:
        await self._sync_graph_known_rel_types(include_inactive=True)
        plan = await self.mod_3a.build_evidence_query_plan(ctx, payload)
        raw_bundle = await self.mod_3b.recall_all_channels(ctx, plan)
        ranked = await self.mod_3c.rank_recall_bundle(ctx, plan, raw_bundle)

        top_k_chunks = int(payload.get("top_k_chunks", 12))
        top_k_facts = int(payload.get("top_k_facts", 30))

        selected_chunks = await rerank_and_select_chunks(
            query=plan.rewritten_query,
            ranked=ranked,
            top_k_chunks=top_k_chunks,
            ctx=ctx,
            spi_client=self._spi,
        )
        chunks_out = await self.masking.serialize_authorized_chunks(
            selected_chunks,
            ranked.parent_chunks,
            plan.security_predicate,
            include_expansion_source=False,
        )

        raw_entities_map = {e.entity_id: e for e, _ in ranked.entities}
        raw_entities_map.update(raw_bundle.entities)
        entities_map = await self.masking.sanitize_entities_for_caller(
            raw_entities_map, plan.security_predicate
        )
        sanitized_ranked_ents = [
            (entities_map[e.entity_id], sc)
            for e, sc in ranked.entities
            if e.entity_id in entities_map
        ]

        verified_facts, cross_org_clues, req_eids = await self.masking.partition_and_mask_facts(
            ranked.facts,
            entities_map,
            plan.security_predicate,
            top_k_facts=top_k_facts,
            include_relevance_score=True,
        )
        entities_out = self.masking.assemble_entities_output(
            sanitized_ranked_ents, req_eids, entities_map, include_score=True
        )

        resp = self.masking.attach_envelope_meta(
            ctx,
            {
                "entities": entities_out,
                "verified_facts": verified_facts,
                "cross_org_clues": cross_org_clues,
                "chunks": chunks_out,
            },
        )
        await self.audit.record_post_query(
            ctx,
            query_mode=plan.query_mode,
            raw_request=payload,
            response_body=resp,
            session_id=payload.get("session_id"),
            as_of_valid_date=plan.as_of_valid_date,
        )
        return resp

    async def resolve_entities(
        self, ctx: ReadRequestContext, payload: dict[str, Any]
    ) -> dict[str, Any]:
        results = await self.mod_3a.resolve_entities_direct(
            ctx,
            payload["items"],
            min_watermark_lsn=payload.get("min_watermark_lsn"),
        )
        resp = {
            "trace_id": ctx.trace_id,
            "graph_lsn": ctx.graph_lsn,
            "doc_lsn": ctx.doc_lsn,
            "degraded_operators": ctx.sorted_degraded(),
            "results": results,
        }
        await self.audit.record_post_query(
            ctx,
            query_mode=QueryMode.ENTITY_RESOLVE.value,
            raw_request=payload,
            response_body=resp,
        )
        return resp

    async def _validate_rel_types_or_400(
        self,
        rel_types: list[str] | None,
        trace_id: str,
        *,
        allow_inactive: bool = False,
    ) -> None:
        if not rel_types:
            return
        builtin = set(ALL_ACTIVE_REL_TYPES)
        unknown = [r for r in rel_types if r not in builtin]
        if not unknown:
            return
        if allow_inactive:
            list_all_fn = getattr(self._relational, "list_all_ontology_rel_types", None)
            if callable(list_all_fn):
                allowed_set = set(await list_all_fn())
            else:
                allowed_set = set((await self._relational.list_active_ontology_rules()).keys())
        else:
            active_rules = await self._relational.list_active_ontology_rules()
            allowed_set = set(active_rules.keys())
        disallowed = [r for r in unknown if r not in allowed_set]
        if disallowed:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"Unsupported or inactive rel_types: {disallowed}",
                trace_id=trace_id,
            )

    async def traverse_subgraph(
        self, ctx: ReadRequestContext, payload: dict[str, Any]
    ) -> dict[str, Any]:
        check_remaining_budget_or_503(ctx, self._settings)
        await self._validate_rel_types_or_400(
            payload.get("rel_types"), ctx.trace_id, allow_inactive=True
        )
        await self._sync_graph_known_rel_types(include_inactive=True)
        await bind_watermarks_and_replica(
            ctx, payload.get("min_watermark_lsn"), self._relational, self._cache
        )
        predicate = build_security_predicate(ctx)

        resolved_starts: list[str] = []
        bundle = RawRecallBundle()
        for sid in payload["start_entity_ids"]:
            ent, _ = await self._relational.resolve_entity_chain(sid)
            if ent and await self.mod_3b.channel_a.is_entity_visible(ent, predicate):
                safe_ent = await self.mod_3b.channel_a.sanitize_entity_for_caller(ent, predicate)
                if safe_ent is not None:
                    resolved_starts.append(safe_ent.entity_id)
                    bundle.entities[safe_ent.entity_id] = safe_ent

        max_edges = int(payload.get("max_edges", 200))
        await self.mod_3b.channel_a.execute_active_traversal(
            seed_ids=resolved_starts,
            max_hops=int(payload["max_hops"]),
            rel_types=payload.get("rel_types"),
            direction=payload.get("direction", "BOTH"),
            counterpart_entity_ids=payload.get("counterpart_entity_ids"),
            predicate=predicate,
            bundle=bundle,
            max_edges=max_edges,
        )

        safe_bundle_ents = await self.masking.sanitize_entities_for_caller(
            bundle.entities, predicate
        )
        scored_facts = sorted(
            [(f, f.confidence) for f in bundle.facts.values()],
            key=lambda x: (x[0].authority_rank, x[1]),
            reverse=True,
        )
        verified_edges, clue_edges, req_eids = await self.masking.partition_and_mask_facts(
            scored_facts,
            safe_bundle_ents,
            predicate,
            top_k_facts=max_edges,
            include_relevance_score=False,
        )
        # Strip extra document-quote fields on verified_edges per SPEC-001 §3.3
        for ve in verified_edges:
            for k in ("report_publish_date", "source_chunk_ids", "verbatim_quote", "table_cell_ref", "doc_title"):
                ve.pop(k, None)

        req_eids.update(resolved_starts)
        scored_ents = [
            (safe_bundle_ents[eid], 1.0)
            for eid in resolved_starts
            if eid in safe_bundle_ents
        ]
        nodes_out = self.masking.assemble_entities_output(
            scored_ents, req_eids, safe_bundle_ents, include_score=False
        )

        resp = {
            "trace_id": ctx.trace_id,
            "graph_lsn": ctx.graph_lsn,
            "doc_lsn": ctx.doc_lsn,
            "degraded_operators": ctx.sorted_degraded(),
            "truncated_supernode_ids": bundle.truncated_supernode_ids,
            "nodes": nodes_out,
            "verified_edges": verified_edges,
            "cross_org_clue_edges": clue_edges,
        }
        await self.audit.record_post_query(
            ctx,
            query_mode=QueryMode.SUBGRAPH_TRAVERSE.value,
            raw_request=payload,
            response_body=resp,
        )
        return resp

    async def query_documents_hybrid(
        self, ctx: ReadRequestContext, payload: dict[str, Any]
    ) -> dict[str, Any]:
        plan = await self.mod_3a.build_doc_hybrid_plan(ctx, payload)
        inc_comm = bool(payload.get("include_topic_communities", True))
        exp_ref = bool(payload.get("expand_references", True))
        top_k = int(payload.get("top_k", 15))

        raw_bundle = await self.mod_3b.recall_documents_hybrid(
            ctx, plan, include_topic_communities=inc_comm
        )
        ranked = await self.mod_3c.rank_recall_bundle(
            ctx, plan, raw_bundle, expand_references=exp_ref
        )
        selected_chunks = await rerank_and_select_chunks(
            query=plan.rewritten_query,
            ranked=ranked,
            top_k_chunks=top_k,
            ctx=ctx,
            spi_client=self._spi,
        )
        chunks_out = await self.masking.serialize_authorized_chunks(
            selected_chunks,
            ranked.parent_chunks,
            plan.security_predicate,
            include_expansion_source=True,
        )
        matched_comms_out = [
            {
                "community_id": c.community_id,
                "community_level": c.community_level,
                "community_label": c.community_label,
                "parent_community_id": c.parent_community_id,
                "parent_community_label": ranked.parent_community_labels.get(c.community_id),
                "keyword_tags": list(c.keyword_tags),
                "core_entity_ids": list(c.core_entity_ids),
            }
            for c in ranked.matched_communities
        ]

        resp = {
            "trace_id": ctx.trace_id,
            "graph_lsn": ctx.graph_lsn,
            "doc_lsn": ctx.doc_lsn,
            "degraded_operators": ctx.sorted_degraded(),
            "matched_communities": matched_comms_out,
            "chunks": chunks_out,
        }
        await self.audit.record_post_query(
            ctx,
            query_mode=plan.query_mode,
            raw_request=payload,
            response_body=resp,
        )
        return resp

    async def query_snapshot_history(
        self, ctx: ReadRequestContext, payload: dict[str, Any]
    ) -> dict[str, Any]:
        check_remaining_budget_or_503(ctx, self._settings)
        await self._validate_rel_types_or_400(
            payload.get("rel_types"), ctx.trace_id, allow_inactive=True
        )
        await self._sync_graph_known_rel_types(include_inactive=True)
        await bind_watermarks_and_replica(
            ctx, payload.get("min_watermark_lsn"), self._relational, self._cache
        )
        predicate = build_security_predicate(ctx)

        v_date = date.fromisoformat(payload["as_of_valid_date"])
        if payload.get("as_of_ingested_at"):
            i_str = str(payload["as_of_ingested_at"]).replace("Z", "+00:00")
            i_ts = datetime.fromisoformat(i_str)
            if i_ts.tzinfo is None:
                i_ts = i_ts.replace(tzinfo=UTC)
            out_i_str = payload["as_of_ingested_at"]
        else:
            i_ts = datetime.now(UTC)
            out_i_str = i_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

        bundle = RawRecallBundle()
        await self.mod_3b.channel_a.execute_historical_snapshot(
            seed_ids=list(payload["entity_ids"]),
            as_of_valid_date=v_date,
            as_of_ingested_at=i_ts,
            rel_types=payload.get("rel_types"),
            hops=int(payload.get("hops", 1)),
            predicate=predicate,
            bundle=bundle,
        )

        safe_bundle_ents = await self.masking.sanitize_entities_for_caller(
            bundle.entities, predicate
        )
        scored_facts = sorted(
            [(f, f.confidence) for f in bundle.facts.values()],
            key=lambda x: (x[0].authority_rank, x[0].valid_from),
            reverse=True,
        )
        verified_facts, cross_org_clues, req_eids = await self.masking.partition_and_mask_facts(
            scored_facts,
            safe_bundle_ents,
            predicate,
            top_k_facts=200,
            include_relevance_score=False,
            was_archived_map=bundle.was_archived_map,
        )
        req_eids.update(safe_bundle_ents.keys())
        scored_ents = [
            (e, 1.0) for e in safe_bundle_ents.values() if e.entity_status != "MERGED"
        ]
        entities_out = self.masking.assemble_entities_output(
            scored_ents, req_eids, safe_bundle_ents, include_score=False
        )

        resp = {
            "trace_id": ctx.trace_id,
            "as_of_valid_date": v_date.isoformat(),
            "as_of_ingested_at": out_i_str,
            "graph_lsn": ctx.graph_lsn,
            "doc_lsn": ctx.doc_lsn,
            "degraded_operators": ctx.sorted_degraded(),
            "entities": entities_out,
            "verified_facts": verified_facts,
            "cross_org_clues": cross_org_clues,
        }
        await self.audit.record_post_query(
            ctx,
            query_mode=QueryMode.HISTORICAL_SNAPSHOT.value,
            raw_request=payload,
            response_body=resp,
            as_of_valid_date=v_date,
        )
        return resp
