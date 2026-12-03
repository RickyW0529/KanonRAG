"""MOD-3B Channel C: Active Chunk Vector Recall & Narrow-Filter Exact Scan Switch (SPEC-009 §4)."""

from __future__ import annotations

from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.models import QueryPlan, RawRecallBundle
from kanonrag.storage.ports.interfaces import RelationalStorePort


class ChannelCVectorRecall:
    """Executes `< 1500` exact cosine scan vs `>= 1500` partial HNSW scan over Table 7."""

    def __init__(self, settings: KanonSettings, relational: RelationalStorePort) -> None:
        self._settings = settings
        self._relational = relational
        self.last_used_exact_scan: bool | None = None

    async def execute(
        self, plan: QueryPlan, query_vec: list[float] | None, bundle: RawRecallBundle
    ) -> None:
        if query_vec is None:
            return
        model_id = self._settings.active_embedding_model_id
        threshold = self._settings.query_vector_exact_scan_threshold

        est_cnt = await self._relational.estimate_chunk_vector_candidates(
            model_id,
            plan.security_predicate,
            doc_categories=plan.doc_categories,
            filter_org_codes=plan.filter_org_codes,
            cap=threshold,
        )
        exact_scan = est_cnt < threshold
        self.last_used_exact_scan = exact_scan

        vec_hits = await self._relational.search_chunk_embeddings(
            model_id,
            query_vec,
            plan.security_predicate,
            exact_scan=exact_scan,
            doc_categories=plan.doc_categories,
            filter_org_codes=plan.filter_org_codes,
            limit=40,
        )
        if not vec_hits:
            return

        missing_cids = [cid for cid, _ in vec_hits if cid not in bundle.chunks_by_id]
        if missing_cids:
            fetched = await self._relational.get_chunks_map(missing_cids)
            bundle.chunks_by_id.update(fetched)

        parent_to_fetch: list[str] = []
        for cid, vsim in vec_hits:
            chk = bundle.chunks_by_id.get(cid)
            if chk is None:
                continue
            if plan.doc_ids and chk.doc_id not in plan.doc_ids:
                continue
            if plan.historical_enabled and plan.as_of_valid_date is not None:
                vd = plan.as_of_valid_date
                if chk.valid_from > vd or (chk.valid_to is not None and chk.valid_to <= vd):
                    continue
            elif not chk.is_active:
                continue
            if not plan.security_predicate.allow_chunk(
                chk.visibility_tier, chk.org_code, chk.acl_roles
            ):
                continue
            bundle.vector_chunks.append((chk, vsim))
            if chk.parent_chunk_id and chk.parent_chunk_id not in bundle.parent_chunks:
                parent_to_fetch.append(chk.parent_chunk_id)

        if parent_to_fetch:
            pmap = await self._relational.get_chunks_map(list(set(parent_to_fetch)))
            bundle.parent_chunks.update(pmap)
