"""MOD-3B Channel B: Lexical Inverted Index, Topic Communities & Directory Parent Prefetch (SPEC-009 §3)."""

from __future__ import annotations

import re

from kanonrag.core.domain.models import QueryPlan, RawRecallBundle
from kanonrag.ingestion.mod_1b_doc_pipeline.chunker import tokenize_for_tsv
from kanonrag.storage.ports.interfaces import RelationalStorePort

_WORD_SPLIT_RE = re.compile(r"[\u4e00-\u9fff]{2,8}|[A-Za-z0-9_.-]{2,32}")


class ChannelBLexicalRecall:
    """Scans `kb_chunks.tsv_tokens`, `kb_topic_communities`, and prefetches `parent_chunk_id`."""

    def __init__(self, relational: RelationalStorePort) -> None:
        self._relational = relational

    async def execute(
        self,
        plan: QueryPlan,
        bundle: RawRecallBundle,
        *,
        include_communities: bool | None = None,
    ) -> None:
        terms = list(
            dict.fromkeys(
                [
                    *plan.extracted_doc_nos,
                    *[m["name"] for m in plan.extracted_entity_mentions if m.get("name")],
                    *tokenize_for_tsv(plan.rewritten_query)[:20],
                ]
            )
        )
        lex_hits = await self._relational.search_chunks_lexical(
            terms,
            plan.security_predicate,
            doc_categories=plan.doc_categories,
            doc_ids=plan.doc_ids,
            filter_org_codes=plan.filter_org_codes,
            as_of_valid_date=plan.as_of_valid_date if plan.historical_enabled else None,
            limit=40,
        )
        bundle.lexical_chunks.extend(lex_hits)
        for chk, _ in lex_hits:
            bundle.chunks_by_id[chk.chunk_id] = chk

        run_comm = (
            plan.global_summary_intent if include_communities is None else include_communities
        )
        if run_comm:
            comms = await self._relational.search_communities(
                query_keywords=terms,
                seed_entity_ids=list(
                    dict.fromkeys([*bundle.seed_candidates.keys(), *plan.seed_entity_ids])
                ),
                doc_categories=plan.doc_categories,
                limit=5,
            )
            all_comm_cids = list(
                dict.fromkeys(
                    cid
                    for c in comms
                    for cid in [*c.rep_chunk_ids[:5], *c.member_chunk_ids]
                )
            )
            comm_chunk_map = (
                await self._relational.get_chunks_map(all_comm_cids) if all_comm_cids else {}
            )
            visible_comms = []
            for c in comms:
                auth_cids: list[str] = []
                for cid in dict.fromkeys([*c.rep_chunk_ids[:5], *c.member_chunk_ids]):
                    rchk = comm_chunk_map.get(cid)
                    if (
                        rchk is not None
                        and rchk.is_active
                        and plan.security_predicate.allow_chunk(
                            rchk.visibility_tier, rchk.org_code, rchk.acl_roles
                        )
                    ):
                        if plan.doc_ids and rchk.doc_id not in plan.doc_ids:
                            continue
                        if plan.filter_org_codes and rchk.org_code not in plan.filter_org_codes:
                            continue
                        auth_cids.append(cid)
                if auth_cids:
                    visible_comms.append(c)
                    for cid in auth_cids[:5]:
                        bundle.community_rep_chunk_ids.add(cid)
                        bundle.chunks_by_id.setdefault(cid, comm_chunk_map[cid])
            bundle.matched_communities = visible_comms

        parent_ids = [
            c.parent_chunk_id
            for c in bundle.chunks_by_id.values()
            if c.parent_chunk_id and c.parent_chunk_id not in bundle.parent_chunks
        ]
        if parent_ids:
            pmap = await self._relational.get_chunks_map(list(set(parent_ids)))
            bundle.parent_chunks.update(pmap)
