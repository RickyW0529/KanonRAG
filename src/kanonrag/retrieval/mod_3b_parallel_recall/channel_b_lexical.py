"""MOD-3B Channel B: Lexical Inverted Index, Topic Communities & Directory Parent Prefetch (SPEC-009 §3)."""

from __future__ import annotations

import copy
import math
import re
from collections import Counter

from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    extract_policy_doc_ids,
    has_unindexed_policy_lineage,
)
from kanonrag.core.domain.enums import EntityStatus, EntityType
from kanonrag.core.domain.models import (
    ChunkRecord,
    CommunityRecord,
    FactRecord,
    QueryPlan,
    RawRecallBundle,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    populate_missing_marker_facts_for_entities_ro,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.chunker import tokenize_for_tsv
from kanonrag.retrieval.mod_3d_rerank_guard.masking import sanitize_policy_entity_for_caller
from kanonrag.storage.ports.interfaces import RelationalStorePort

_WORD_SPLIT_RE = re.compile(r"[\u4e00-\u9fff]{2,8}|[A-Za-z0-9_.-]{2,32}")


def _extract_authorized_tfidf_tags(chunks: list[ChunkRecord], top_k: int = 12) -> list[str]:
    if not chunks:
        return []
    doc_freq: Counter[str] = Counter()
    tf_total: Counter[str] = Counter()
    for c in chunks:
        sec_terms = [
            s.strip()
            for s in c.section_path.replace(">", " ").split()
            if len(s.strip()) >= 2
        ]
        toks = list(c.tsv_tokens[:25]) + sec_terms
        tf_total.update(toks)
        doc_freq.update(set(toks))
    n_docs = len(chunks)
    scored: list[tuple[float, str]] = []
    for term, tf in tf_total.items():
        if term.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES) or len(term) < 2:
            continue
        idf = math.log(1.0 + n_docs / float(doc_freq[term]))
        scored.append((tf * idf, term))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [term for _, term in scored[:top_k]]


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
            seed_eids = list(
                dict.fromkeys([*bundle.seed_candidates.keys(), *plan.seed_entity_ids])
            )
            comms = await self._relational.search_communities(
                query_keywords=terms,
                seed_entity_ids=seed_eids,
                doc_categories=plan.doc_categories,
                limit=50,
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
            all_core_eids = list(dict.fromkeys(eid for c in comms for eid in c.core_entity_ids))
            comm_ent_map = (
                await self._relational.get_entities_by_ids(all_core_eids)
                if all_core_eids
                else {}
            )
            doc_alias_ids = list(
                dict.fromkeys(
                    did
                    for ent in comm_ent_map.values()
                    if ent.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                    for did in extract_policy_doc_ids(ent.normalized_aliases)
                )
            )
            comm_doc_map = (
                await self._relational.get_documents_map(doc_alias_ids)
                if doc_alias_ids
                else {}
            )
            comm_unindexed_pol_eids = [
                eid
                for eid, ent in comm_ent_map.items()
                if has_unindexed_policy_lineage(
                    ent.entity_type, ent.normalized_aliases, comm_doc_map
                )
            ]
            comm_pol_facts_by_eid: dict[str, list[FactRecord]] = {
                eid: [] for eid in comm_unindexed_pol_eids
            }
            if comm_unindexed_pol_eids:
                for pf in await self._relational.list_facts_for_entities_ro(
                    comm_unindexed_pol_eids
                ):
                    if pf.subj_entity_id in comm_pol_facts_by_eid:
                        comm_pol_facts_by_eid[pf.subj_entity_id].append(pf)
                    if (
                        pf.obj_entity_id in comm_pol_facts_by_eid
                        and pf.obj_entity_id != pf.subj_entity_id
                    ):
                        comm_pol_facts_by_eid[pf.obj_entity_id].append(pf)
                await populate_missing_marker_facts_for_entities_ro(
                    self._relational,
                    [comm_ent_map[eid] for eid in comm_unindexed_pol_eids],
                    comm_pol_facts_by_eid,
                )

            kw_set = set(terms)
            ent_set = set(seed_eids)
            scored_visible: list[tuple[float, CommunityRecord, list[str]]] = []

            for c in comms:
                ordered_cids = list(dict.fromkeys([*c.rep_chunk_ids[:5], *c.member_chunk_ids]))
                auth_cids: list[str] = []
                auth_chunks: list[ChunkRecord] = []
                for cid in ordered_cids:
                    rchk = comm_chunk_map.get(cid)
                    if rchk is None or not rchk.is_active or rchk.doc_category != c.doc_category:
                        continue
                    if plan.doc_categories and rchk.doc_category not in plan.doc_categories:
                        continue
                    if plan.doc_ids and rchk.doc_id not in plan.doc_ids:
                        continue
                    if plan.filter_org_codes and rchk.org_code not in plan.filter_org_codes:
                        continue
                    if not plan.security_predicate.allow_chunk(
                        rchk.visibility_tier, rchk.org_code, rchk.acl_roles
                    ):
                        continue
                    auth_cids.append(cid)
                    auth_chunks.append(rchk)

                if not auth_chunks:
                    continue

                all_members_authorized = len(auth_chunks) == len(ordered_cids)
                safe_core_eids: list[str] = []
                for eid in c.core_entity_ids:
                    ent = comm_ent_map.get(eid)
                    if ent is None or ent.entity_status == EntityStatus.MERGED.value:
                        continue
                    if ent.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
                        safe_pol = sanitize_policy_entity_for_caller(
                            ent,
                            comm_doc_map,
                            plan.security_predicate,
                            related_facts=comm_pol_facts_by_eid.get(eid),
                            disallow_secret_probe=True,
                        )
                        if safe_pol is None:
                            continue
                    if ent.entity_status == EntityStatus.PROVISIONAL.value and not (
                        await self._relational.has_visible_fact_for_entity(
                            eid, plan.security_predicate
                        )
                    ):
                        continue
                    if not all_members_authorized and not any(
                        ent.canonical_name in chk.contextualized_text
                        or any(
                            al in chk.contextualized_text
                            for al in ent.normalized_aliases
                            if not al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
                        )
                        for chk in auth_chunks
                    ):
                        continue
                    safe_core_eids.append(eid)

                if all_members_authorized and safe_core_eids == list(c.core_entity_ids):
                    out_comm = c
                else:
                    safe_tags = _extract_authorized_tfidf_tags(auth_chunks, top_k=12)
                    top2_ents = [
                        comm_ent_map[eid].canonical_name
                        for eid in safe_core_eids[:2]
                        if eid in comm_ent_map
                    ]
                    sec_counter: Counter[str] = Counter()
                    for cn in auth_chunks:
                        for seg in cn.section_path.split(" > "):
                            if seg.strip():
                                sec_counter[seg.strip()] += 1
                    top2_secs = [s for s, _ in sec_counter.most_common(2)] or safe_tags[:2]
                    ent_part = "、".join(top2_ents) if top2_ents else "综合条款"
                    sec_part = " / ".join(top2_secs) if top2_secs else "通用规范"
                    safe_label = f"{c.doc_category} | {ent_part} | {sec_part}"[:256]
                    out_comm = copy.deepcopy(c)
                    out_comm.community_label = safe_label
                    out_comm.keyword_tags = safe_tags
                    out_comm.core_entity_ids = safe_core_eids
                    out_comm.member_chunk_ids = list(auth_cids)
                    out_comm.rep_chunk_ids = auth_cids[:5]
                    out_comm.member_count = len(auth_cids)

                kw_hits = sum(
                    1
                    for kw in kw_set
                    if kw in out_comm.keyword_tags or kw in out_comm.community_label
                )
                ent_hits = len(ent_set.intersection(out_comm.core_entity_ids))
                score = kw_hits + 2.0 * ent_hits
                if score <= 0.0:
                    continue
                scored_visible.append((score, out_comm, auth_cids))

            scored_visible.sort(key=lambda x: x[0], reverse=True)
            visible_comms: list[CommunityRecord] = []
            for _, out_comm, auth_cids in scored_visible[:5]:
                visible_comms.append(out_comm)
                for cid in auth_cids[:5]:
                    bundle.community_rep_chunk_ids.add(cid)
                    bundle.chunks_by_id.setdefault(cid, comm_chunk_map[cid])
            bundle.matched_communities = visible_comms

            # Attach Level-1 parent community top-level label for matched Level-2 communities (SPEC-009 §3.2)
            l2_comms = [
                c for c in visible_comms if c.community_level == 2 and c.parent_community_id
            ]
            if l2_comms:
                parent_map: dict[str, CommunityRecord] = {}
                for cat in dict.fromkeys(c.doc_category for c in l2_comms):
                    for pcomm in await self._relational.list_active_communities(
                        doc_category=cat, level=1
                    ):
                        parent_map[pcomm.community_id] = pcomm
                parent_cids_to_fetch = list(
                    dict.fromkeys(
                        cid
                        for c in l2_comms
                        if c.parent_community_id in parent_map
                        for cid in parent_map[c.parent_community_id].member_chunk_ids
                        if cid not in comm_chunk_map
                    )
                )
                if parent_cids_to_fetch:
                    comm_chunk_map.update(
                        await self._relational.get_chunks_map(parent_cids_to_fetch)
                    )
                missing_p_eids = list(
                    dict.fromkeys(
                        eid
                        for c in l2_comms
                        if c.parent_community_id in parent_map
                        for eid in parent_map[c.parent_community_id].core_entity_ids
                        if eid not in comm_ent_map
                    )
                )
                if missing_p_eids:
                    new_p_ents = await self._relational.get_entities_by_ids(missing_p_eids)
                    comm_ent_map.update(new_p_ents)
                    missing_p_dids = [
                        did
                        for ent in new_p_ents.values()
                        if ent.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                        for did in extract_policy_doc_ids(ent.normalized_aliases)
                        if did not in comm_doc_map
                    ]
                    if missing_p_dids:
                        comm_doc_map.update(
                            await self._relational.get_documents_map(
                                list(dict.fromkeys(missing_p_dids))
                            )
                        )
                    new_p_unidx = [
                        eid
                        for eid, ent in new_p_ents.items()
                        if has_unindexed_policy_lineage(
                            ent.entity_type, ent.normalized_aliases, comm_doc_map
                        )
                        and eid not in comm_pol_facts_by_eid
                    ]
                    if new_p_unidx:
                        for eid in new_p_unidx:
                            comm_pol_facts_by_eid[eid] = []
                        for pf in await self._relational.list_facts_for_entities_ro(new_p_unidx):
                            if pf.subj_entity_id in comm_pol_facts_by_eid:
                                comm_pol_facts_by_eid[pf.subj_entity_id].append(pf)
                            if (
                                pf.obj_entity_id in comm_pol_facts_by_eid
                                and pf.obj_entity_id != pf.subj_entity_id
                            ):
                                comm_pol_facts_by_eid[pf.obj_entity_id].append(pf)
                        await populate_missing_marker_facts_for_entities_ro(
                            self._relational,
                            [new_p_ents[eid] for eid in new_p_unidx],
                            comm_pol_facts_by_eid,
                        )
                for c in l2_comms:
                    pid = c.parent_community_id
                    if not pid or pid not in parent_map:
                        continue
                    pcomm = parent_map[pid]
                    p_ordered = list(
                        dict.fromkeys([*pcomm.rep_chunk_ids[:5], *pcomm.member_chunk_ids])
                    )
                    p_auth_chunks = [
                        comm_chunk_map[cid]
                        for cid in p_ordered
                        if cid in comm_chunk_map
                        and comm_chunk_map[cid].is_active
                        and plan.security_predicate.allow_chunk(
                            comm_chunk_map[cid].visibility_tier,
                            comm_chunk_map[cid].org_code,
                            comm_chunk_map[cid].acl_roles,
                        )
                    ]
                    if not p_auth_chunks:
                        continue
                    p_all_authorized = bool(p_ordered) and len(p_auth_chunks) == len(p_ordered)
                    safe_p_core_eids: list[str] = []
                    for peid in pcomm.core_entity_ids:
                        pent = comm_ent_map.get(peid)
                        if pent is None or pent.entity_status == EntityStatus.MERGED.value:
                            continue
                        if pent.entity_type in (
                            EntityType.POLICY_DOC.value,
                            EntityType.CLAUSE.value,
                        ):
                            safe_ppol = sanitize_policy_entity_for_caller(
                                pent,
                                comm_doc_map,
                                plan.security_predicate,
                                related_facts=comm_pol_facts_by_eid.get(peid),
                                disallow_secret_probe=True,
                            )
                            if safe_ppol is None:
                                continue
                        if pent.entity_status == EntityStatus.PROVISIONAL.value and not (
                            await self._relational.has_visible_fact_for_entity(
                                peid, plan.security_predicate
                            )
                        ):
                            continue
                        if not p_all_authorized and not any(
                            pent.canonical_name in pchk.contextualized_text
                            or any(
                                al in pchk.contextualized_text
                                for al in pent.normalized_aliases
                                if not al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
                            )
                            for pchk in p_auth_chunks
                        ):
                            continue
                        safe_p_core_eids.append(peid)

                    if p_all_authorized and safe_p_core_eids == list(pcomm.core_entity_ids):
                        bundle.parent_community_labels[c.community_id] = pcomm.community_label
                    else:
                        p_tags = _extract_authorized_tfidf_tags(p_auth_chunks, top_k=6)
                        p_top2_ents = [
                            comm_ent_map[peid].canonical_name
                            for peid in safe_p_core_eids[:2]
                            if peid in comm_ent_map
                        ]
                        p_sec_counter: Counter[str] = Counter()
                        for cn in p_auth_chunks:
                            for seg in cn.section_path.split(" > "):
                                if seg.strip():
                                    p_sec_counter[seg.strip()] += 1
                        p_secs = [s for s, _ in p_sec_counter.most_common(2)] or p_tags[:2]
                        p_ent_str = "、".join(p_top2_ents) if p_top2_ents else "综合条款"
                        sec_str = " / ".join(p_secs) if p_secs else "通用规范"
                        bundle.parent_community_labels[c.community_id] = (
                            f"{pcomm.doc_category} | {p_ent_str} | {sec_str}"[:256]
                        )

        parent_ids = [
            c.parent_chunk_id
            for c in bundle.chunks_by_id.values()
            if c.parent_chunk_id and c.parent_chunk_id not in bundle.parent_chunks
        ]
        if parent_ids:
            pmap = await self._relational.get_chunks_map(list(set(parent_ids)))
            bundle.parent_chunks.update(pmap)
