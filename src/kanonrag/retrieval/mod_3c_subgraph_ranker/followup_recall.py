"""MOD-3C Single-Round Budget-Gated Followup Recall & Ranker Service (SPEC-010 §4)."""

from __future__ import annotations

import asyncio
import re

import numpy as np

from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import DegradedOperator
from kanonrag.core.domain.models import (
    ChunkRecord,
    OntologySchemaRule,
    QueryPlan,
    RankedSubgraphBundle,
    RawRecallBundle,
    ReadRequestContext,
)
from kanonrag.retrieval.mod_3c_subgraph_ranker.fusion_expander import (
    compute_rrf_core_chunks,
    expand_chunks_and_references,
    filter_seed_priors,
)
from kanonrag.retrieval.mod_3c_subgraph_ranker.tripartite_ppr import run_tripartite_appr
from kanonrag.storage.ports.interfaces import RelationalStorePort

_FOLLOWUP_DOC_NO_RE = re.compile(r"[\u4e00-\u9fffA-Za-z]{1,12}[〔\[（(]20\d{2}[〕\]）)]\d+号")


class Mod3CSubgraphRanker:
    """Executes seed filtering, RRF + 1-hop expansion, 800-node APPR, and optional >700ms followup recall."""

    def __init__(self, settings: KanonSettings, relational: RelationalStorePort) -> None:
        self._settings = settings
        self._relational = relational

    async def rank_recall_bundle(
        self,
        ctx: ReadRequestContext,
        plan: QueryPlan,
        bundle: RawRecallBundle,
        *,
        expand_references: bool = True,
    ) -> RankedSubgraphBundle:
        ontology_rules: dict[str, OntologySchemaRule] = (
            await self._relational.list_active_ontology_rules()
        )
        seed_priors, fact_priors = filter_seed_priors(bundle)
        core_chunks, rrf_scores = compute_rrf_core_chunks(bundle, max_core=60)
        ordered_chunks, exp_src, struct_edges = await expand_chunks_and_references(
            plan,
            bundle,
            core_chunks,
            rrf_scores,
            self._relational,
            expand_references=expand_references,
        )

        ranked, converged_r = run_tripartite_appr(
            bundle=bundle,
            ordered_chunks=ordered_chunks,
            expansion_source=exp_src,
            chunk_struct_edges=struct_edges,
            seed_priors=seed_priors,
            fact_priors=fact_priors,
            rrf_scores=rrf_scores,
            ontology_rules=ontology_rules,
            max_iters=15,
        )

        # Evaluate 4 admission conditions for single-round followup recall (SPEC-010 §4.1)
        if (
            plan.endpoint == "/v1/query/evidence:retrieve"
            and not ctx.followup_executed
            and ctx.remaining_ms() > self._settings.query_followup_min_remaining_ms
        ):
            timeout_sec = self._settings.query_followup_hard_timeout_ms / 1000.0
            try:
                async def _execute_bounded_followup() -> list[tuple[ChunkRecord, float]]:
                    followup_terms = await self._detect_novel_followup_clues(
                        plan, bundle, ranked
                    )
                    if not followup_terms:
                        return []
                    ctx.followup_executed = True
                    hits = await self._relational.search_chunks_lexical(
                        followup_terms,
                        plan.security_predicate,
                        doc_categories=plan.doc_categories,
                        limit=15,
                    )
                    missing_pids = [
                        nchk.parent_chunk_id
                        for nchk, _ in hits
                        if nchk.parent_chunk_id and nchk.parent_chunk_id not in bundle.parent_chunks
                    ]
                    if missing_pids:
                        pmap = await self._relational.get_chunks_map(list(set(missing_pids)))
                        bundle.parent_chunks.update(pmap)
                    return hits

                new_hits = await asyncio.wait_for(
                    _execute_bounded_followup(), timeout=timeout_sec
                )
                if new_hits:
                    existing_cids = {c.chunk_id for c in ordered_chunks}
                    novel_chunks: list[ChunkRecord] = []
                    for nchk, _lscore in new_hits:
                        if nchk.chunk_id not in existing_cids:
                            existing_cids.add(nchk.chunk_id)
                            novel_chunks.append(nchk)
                            bundle.chunks_by_id[nchk.chunk_id] = nchk
                            exp_src[nchk.chunk_id] = "FOLLOWUP_RECALL"
                            rrf_scores[nchk.chunk_id] = 0.012
                            if nchk.parent_chunk_id and nchk.parent_chunk_id in bundle.parent_chunks:
                                struct_edges.append((nchk.chunk_id, nchk.parent_chunk_id, 0.60))
                    if novel_chunks:
                        merged_chunks = [
                            *ordered_chunks[: max(0, 200 - len(novel_chunks))],
                            *novel_chunks,
                        ]
                        ranked, _ = run_tripartite_appr(
                            bundle=bundle,
                            ordered_chunks=merged_chunks,
                            expansion_source=exp_src,
                            chunk_struct_edges=struct_edges,
                            seed_priors=seed_priors,
                            fact_priors=fact_priors,
                            rrf_scores=rrf_scores,
                            ontology_rules=ontology_rules,
                            max_iters=10,
                            warm_start_r=(
                                converged_r if isinstance(converged_r, np.ndarray) else None
                            ),
                        )
            except Exception:
                ctx.followup_executed = True
                ctx.mark_degraded(DegradedOperator.FOLLOWUP_RECALL.value)

        return ranked

    async def _detect_novel_followup_clues(
        self, plan: QueryPlan, bundle: RawRecallBundle, ranked: RankedSubgraphBundle
    ) -> list[str]:
        known_names = {
            m["name"] for m in plan.extracted_entity_mentions if m.get("name")
        }
        known_eids = set(plan.seed_entity_ids) | {
            eid for eid, seed in bundle.seed_candidates.items() if seed.source == "EXACT"
        }
        ent_score_map = {e.entity_id: (e, sc) for e, sc in ranked.entities}

        novel_names: list[tuple[float, str]] = []
        for f, _ in ranked.facts[:10]:
            for eid in (f.subj_entity_id, f.obj_entity_id):
                if eid in known_eids or eid not in ent_score_map:
                    continue
                ent, esc = ent_score_map[eid]
                if ent.entity_status != "MERGED" and ent.canonical_name not in known_names:
                    novel_names.append((esc, ent.canonical_name))
                    known_eids.add(eid)

        novel_names.sort(reverse=True)
        clues = [nm for _, nm in novel_names[:3]]

        present_doc_ids = {c.doc_id for c, _, _ in ranked.chunks}
        cand_doc_nos: list[str] = []
        for c, _, _ in ranked.chunks[:10]:
            for dn in _FOLLOWUP_DOC_NO_RE.findall(c.raw_text):
                if dn not in cand_doc_nos:
                    cand_doc_nos.append(dn)

        for dn in cand_doc_nos[:3]:
            async with self._relational.transaction() as tx:
                matched_docs = await tx.find_documents_by_no_or_title(dn)
            auth_docs = [
                d
                for d in matched_docs
                if plan.security_predicate.allow_chunk(
                    d.visibility_tier, d.org_code, d.acl_roles
                )
            ]
            if (
                any(d.doc_id not in present_doc_ids for d in auth_docs) or not auth_docs
            ) and dn not in clues:
                clues.append(dn)

        return clues
