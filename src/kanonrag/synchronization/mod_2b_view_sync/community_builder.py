"""MOD-2B-1 Structured Topic Community Incremental Mount & Two-Level Leiden Clustering (SPEC-006 §3)."""

from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import igraph as ig
import leidenalg

from kanonrag.core.codecs.ids import make_community_id
from kanonrag.core.codecs.lsn import decode_lsn_hex
from kanonrag.core.domain.enums import ChunkType
from kanonrag.core.domain.models import ChunkRecord, CommunityRecord, EntityRecord, FactRecord
from kanonrag.storage.ports.interfaces import RelationalStorePort


class TopicCommunityBuilder:
    """Maintains Table 9 `kb_topic_communities` via streaming mounts and two-level Leiden clustering."""

    def __init__(
        self, relational: RelationalStorePort, *, auto_recompute_staging_threshold: int = 2000
    ) -> None:
        self._relational = relational
        self._auto_recompute_threshold = auto_recompute_staging_threshold
        # Unclustered staging bucket: (doc_category, top_section_title) -> set[chunk_id]
        self.staging_buckets: dict[tuple[str, str], set[str]] = {}
        self.dirty_categories: set[str] = set()

    def is_chunk_covered(self, chunk_id: str, communities: list[CommunityRecord]) -> bool:
        for c in communities:
            if c.is_active and chunk_id in c.member_chunk_ids:
                return True
        return any(chunk_id in bucket for bucket in self.staging_buckets.values())

    async def _evict_from_other_categories(self, chunk_id: str, new_category: str) -> bool:
        migrated = False
        for (cat, _), bucket in self.staging_buckets.items():
            if cat != new_category and chunk_id in bucket:
                bucket.discard(chunk_id)
                self.dirty_categories.update((cat, new_category))
                migrated = True
        all_comms = await self._relational.list_active_communities()
        stale_cats = {
            c.doc_category
            for c in all_comms
            if c.doc_category != new_category and chunk_id in c.member_chunk_ids
        }
        if stale_cats:
            await self._relational.remove_chunk_from_communities(chunk_id)
            self.dirty_categories.update(stale_cats)
            self.dirty_categories.add(new_category)
            migrated = True
        return migrated

    async def handle_chunk_scalar_update(self, payload: dict[str, Any], lsn_hex: str) -> None:
        ctype = payload.get("chunk_type")
        if ctype not in (ChunkType.CLAUSE_BODY.value, ChunkType.TABLE_BLOCK.value):
            return
        chunk_id: str = payload["chunk_id"]
        doc_cat: str = payload["doc_category"]
        if await self._evict_from_other_categories(chunk_id, doc_cat):
            await self.mount_chunk_incremental(payload, lsn_hex)

    async def mount_chunk_incremental(
        self, payload: dict[str, Any], lsn_hex: str
    ) -> str | None:
        """Mount active CLAUSE_BODY / TABLE_BLOCK chunk when `mount_score >= 3` (SPEC-006 §3.1)."""
        ctype = payload.get("chunk_type")
        if ctype not in (ChunkType.CLAUSE_BODY.value, ChunkType.TABLE_BLOCK.value):
            return None

        chunk_id: str = payload["chunk_id"]
        doc_cat: str = payload["doc_category"]
        await self._evict_from_other_categories(chunk_id, doc_cat)
        top_tokens = list(payload.get("tsv_tokens") or [])[:10]
        k_chk = set(top_tokens)

        # Find entities linked to this chunk via active facts (read-only without FOR UPDATE, #36)
        e_chk: set[str] = set()
        rel_facts = await self._relational.list_active_facts_referencing_chunks_ro(
            [chunk_id], use_primary=True
        )
        for f in rel_facts:
            e_chk.add(f.subj_entity_id)
            e_chk.add(f.obj_entity_id)

        l2_communities = await self._relational.list_active_communities(
            doc_category=doc_cat, level=2
        )
        best_comm: CommunityRecord | None = None
        best_score = -1
        for comm in l2_communities:
            score = 3 * len(e_chk.intersection(comm.core_entity_ids)) + len(
                k_chk.intersection(comm.keyword_tags)
            )
            if score > best_score:
                best_score = score
                best_comm = comm

        comp = decode_lsn_hex(lsn_hex)
        now = datetime.now(UTC)

        if best_comm is not None and best_score >= 3:
            if chunk_id not in best_comm.member_chunk_ids:
                best_comm.member_chunk_ids.append(chunk_id)
                best_comm.member_count = len(best_comm.member_chunk_ids)
                if len(best_comm.rep_chunk_ids) < 5:
                    best_comm.rep_chunk_ids.append(chunk_id)
                best_comm.ver_tli, best_comm.ver_lsn, best_comm.ver_seq = (
                    comp.ver_tli,
                    comp.pg_lsn,
                    comp.ver_seq,
                )
                best_comm.updated_at = now
                await self._relational.upsert_community(best_comm)

            if best_comm.parent_community_id:
                l1_list = await self._relational.list_active_communities(
                    doc_category=doc_cat, level=1
                )
                for pcomm in l1_list:
                    if pcomm.community_id == best_comm.parent_community_id:
                        if chunk_id not in pcomm.member_chunk_ids:
                            pcomm.member_chunk_ids.append(chunk_id)
                            pcomm.member_count = len(pcomm.member_chunk_ids)
                            pcomm.ver_tli, pcomm.ver_lsn, pcomm.ver_seq = (
                                comp.ver_tli,
                                comp.pg_lsn,
                                comp.ver_seq,
                            )
                            pcomm.updated_at = now
                            await self._relational.upsert_community(pcomm)
                        break
            return best_comm.community_id

        top_title = str(payload.get("section_path") or "正文").split(" > ")[0]
        self.staging_buckets.setdefault((doc_cat, top_title), set()).add(chunk_id)
        staged_in_cat = sum(
            len(bucket) for (cat, _), bucket in self.staging_buckets.items() if cat == doc_cat
        )
        if staged_in_cat >= self._auto_recompute_threshold:
            await self.recompute_leiden_for_category(doc_cat, lsn_hex=lsn_hex)
        return None

    async def deactivate_chunk(self, chunk_id: str) -> int:
        for bucket in self.staging_buckets.values():
            bucket.discard(chunk_id)
        return await self._relational.remove_chunk_from_communities(chunk_id)

    @staticmethod
    def _run_leiden_partition(
        num_nodes: int, edges: list[tuple[int, int]], weights: list[float], gamma: float
    ) -> list[list[int]]:
        if num_nodes == 0:
            return []
        if num_nodes == 1 or not edges or sum(weights) <= 0.0:
            return [list(range(num_nodes))]
        g = ig.Graph(n=num_nodes, edges=edges, directed=False)
        g.es["weight"] = weights
        g.simplify(combine_edges={"weight": "max"})
        if g.ecount() == 0:
            return [list(range(num_nodes))]
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=gamma,
            seed=42,
        )
        return [list(cluster) for cluster in part if cluster]

    @staticmethod
    def _extract_tfidf_tags(chunks: list[ChunkRecord], top_k: int = 12) -> list[str]:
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
            if term.startswith(("DOC_ID:", "CHUNK_ID:")) or len(term) < 2:
                continue
            idf = math.log(1.0 + n_docs / float(doc_freq[term]))
            scored.append((tf * idf, term))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [term for _, term in scored[:top_k]]

    async def recompute_leiden_for_category(
        self, doc_category: str, lsn_hex: str | None = None
    ) -> list[CommunityRecord]:
        """Run two-level Leiden clustering (`gamma=0.5` L1, `gamma=1.2` L2) per SPEC-006 §3.2."""
        raw_chunks, entities, facts = await self._relational.list_snapshot_for_leiden(doc_category)
        biz_chunks = [
            c
            for c in raw_chunks
            if c.chunk_type in (ChunkType.CLAUSE_BODY.value, ChunkType.TABLE_BLOCK.value)
        ]
        if not biz_chunks:
            await self._relational.replace_communities_for_category(doc_category, [])
            for key in [k for k in self.staging_buckets if k[0] == doc_category]:
                self.staging_buckets.pop(key, None)
            self.dirty_categories.discard(doc_category)
            return []

        snap_lsn = lsn_hex or self._relational.current_flush_lsn_hex()
        comp = decode_lsn_hex(snap_lsn)
        ver_tli = max(1, comp.ver_tli)
        ver_lsn = comp.pg_lsn if comp.ver_tli > 0 else "0/1"
        ver_seq = comp.ver_seq

        chunk_ids_set = {c.chunk_id for c in biz_chunks}
        ent_map: dict[str, EntityRecord] = {e.entity_id: e for e in entities}

        # Filter relevant facts that touch chunks in this category or entities mentioned in these chunks
        relevant_facts: list[FactRecord] = []
        involved_eids: set[str] = set()
        for f in facts:
            if chunk_ids_set.intersection(f.source_chunk_ids):
                relevant_facts.append(f)
                involved_eids.add(f.subj_entity_id)
                involved_eids.add(f.obj_entity_id)

        for c in biz_chunks:
            for eid, ent in ent_map.items():
                if len(ent.canonical_name) >= 2 and ent.canonical_name in c.contextualized_text:
                    involved_eids.add(eid)

        for f in facts:
            if (
                f.subj_entity_id in involved_eids
                and f.obj_entity_id in involved_eids
                and f not in relevant_facts
            ):
                relevant_facts.append(f)

        # Build vertex index: [0 .. C-1] chunks, [C .. C+E-1] entities
        node_keys: list[tuple[str, str]] = [("CHUNK", c.chunk_id) for c in biz_chunks] + [
            ("ENTITY", eid) for eid in sorted(involved_eids) if eid in ent_map
        ]
        idx_of: dict[tuple[str, str], int] = {nk: i for i, nk in enumerate(node_keys)}
        chunks_by_id = {c.chunk_id: c for c in biz_chunks}

        edge_weights: dict[tuple[int, int], float] = {}

        def _add_edge(u: int, v: int, w: float) -> None:
            if u == v:
                return
            a, b = (u, v) if u < v else (v, u)
            edge_weights[(a, b)] = max(edge_weights.get((a, b), 0.0), w)

        # 1. Entity -- active fact -- Entity (weight 2.0) + Chunk -- supports -- Entity (weight 1.5)
        for f in relevant_facts:
            su = idx_of.get(("ENTITY", f.subj_entity_id))
            ou = idx_of.get(("ENTITY", f.obj_entity_id))
            if su is not None and ou is not None:
                _add_edge(su, ou, 2.0)
            for cid in f.source_chunk_ids:
                cu = idx_of.get(("CHUNK", cid))
                if cu is not None:
                    if su is not None:
                        _add_edge(cu, su, 1.5)
                    if ou is not None:
                        _add_edge(cu, ou, 1.5)

        # Entity mention links to chunks (weight 1.5)
        for c in biz_chunks:
            cu = idx_of[("CHUNK", c.chunk_id)]
            for eid in involved_eids:
                ent = ent_map.get(eid)
                eu = idx_of.get(("ENTITY", eid))
                if ent and eu is not None and len(ent.canonical_name) >= 2 and ent.canonical_name in c.contextualized_text:
                    _add_edge(cu, eu, 1.5)

        # 2. Same-section / sibling chunks (weight 1.0)
        by_parent: dict[tuple[str, str | None], list[int]] = {}
        for c in biz_chunks:
            cu = idx_of[("CHUNK", c.chunk_id)]
            by_parent.setdefault((c.doc_id, c.parent_chunk_id), []).append(cu)
            if c.prev_chunk_id and ("CHUNK", c.prev_chunk_id) in idx_of:
                _add_edge(cu, idx_of[("CHUNK", c.prev_chunk_id)], 1.0)
        for sibs in by_parent.values():
            for i in range(len(sibs) - 1):
                _add_edge(sibs[i], sibs[i + 1], 1.0)

        # 3. Cross-document / intra-document clause reference edges (`SUPPLEMENTS` / `REFERS_TO`, weight 1.0, #36)
        for f in facts:
            if f.rel_type not in ("SUPPLEMENTS", "REFERS_TO"):
                continue
            subj_cids: set[str] = set()
            obj_cids: set[str] = set()
            if f.rel_props.get("subj_chunk_id"):
                subj_cids.add(str(f.rel_props["subj_chunk_id"]))
            else:
                subj_cids.update(f.source_chunk_ids)
            for oc in f.rel_props.get("obj_chunk_ids") or []:
                obj_cids.add(str(oc))
            s_ent = ent_map.get(f.subj_entity_id)
            if s_ent is not None:
                for al in s_ent.normalized_aliases:
                    if al.startswith("CHUNK_ID:"):
                        subj_cids.add(al.split(":", 1)[1])
                if not subj_cids:
                    s_dids = {
                        al.split(":", 1)[1]
                        for al in s_ent.normalized_aliases
                        if al.startswith("DOC_ID:") and al.split(":", 1)[1]
                    }
                    subj_cids.update(c.chunk_id for c in biz_chunks if c.doc_id in s_dids)
            o_ent = ent_map.get(f.obj_entity_id)
            if o_ent is not None:
                for al in o_ent.normalized_aliases:
                    if al.startswith("CHUNK_ID:"):
                        obj_cids.add(al.split(":", 1)[1])
                if not obj_cids:
                    o_dids = {
                        al.split(":", 1)[1]
                        for al in o_ent.normalized_aliases
                        if al.startswith("DOC_ID:") and al.split(":", 1)[1]
                    }
                    obj_cids.update(c.chunk_id for c in biz_chunks if c.doc_id in o_dids)
            for sc in subj_cids:
                su_idx = idx_of.get(("CHUNK", sc))
                if su_idx is None:
                    continue
                for oc in obj_cids:
                    ou_idx = idx_of.get(("CHUNK", oc))
                    if ou_idx is not None:
                        _add_edge(su_idx, ou_idx, 1.0)

        edges_list = list(edge_weights.keys())
        weights_list = [edge_weights[k] for k in edges_list]

        weighted_deg: list[float] = [0.0] * len(node_keys)
        for (u, v), w in edge_weights.items():
            weighted_deg[u] += w
            weighted_deg[v] += w

        l1_clusters = self._run_leiden_partition(
            len(node_keys), edges_list, weights_list, gamma=0.5
        )
        now = datetime.now(UTC)
        built_communities: list[CommunityRecord] = []

        def _build_record(
            cluster_indices: list[int],
            level: int,
            parent_id: str | None,
            cluster_salt: int,
        ) -> CommunityRecord | None:
            c_nodes = [
                chunks_by_id[node_keys[i][1]]
                for i in cluster_indices
                if node_keys[i][0] == "CHUNK"
            ]
            if not c_nodes:
                return None
            e_indices = [i for i in cluster_indices if node_keys[i][0] == "ENTITY"]
            e_indices.sort(key=lambda i: (-weighted_deg[i], node_keys[i][1]))
            core_eids = [node_keys[i][1] for i in e_indices[:8]]

            # Deterministic ID per SPEC-000 §3.2 (include fallback chunk anchor if core_eids empty)
            id_seeds = core_eids if core_eids else [c_nodes[0].chunk_id, f"s{cluster_salt}"]
            comm_id = make_community_id(doc_category, level, id_seeds)

            c_indices = [i for i in cluster_indices if node_keys[i][0] == "CHUNK"]
            c_indices.sort(key=lambda i: (-weighted_deg[i], node_keys[i][1]))
            member_cids = [node_keys[i][1] for i in c_indices]
            rep_cids = member_cids[:5]

            kw_tags = self._extract_tfidf_tags(c_nodes, top_k=12)
            core_set = set(core_eids)
            member_set = set(member_cids)
            rel_counter: Counter[str] = Counter()
            for f in relevant_facts:
                if (
                    f.subj_entity_id in core_set
                    or f.obj_entity_id in core_set
                    or member_set.intersection(f.source_chunk_ids)
                ):
                    rel_counter[f.rel_type] += 1

            top2_ents = [ent_map[eid].canonical_name for eid in core_eids[:2] if eid in ent_map]
            sec_counter: Counter[str] = Counter()
            for cn in c_nodes:
                for seg in cn.section_path.split(" > "):
                    if seg.strip():
                        sec_counter[seg.strip()] += 1
            top2_secs = [s for s, _ in sec_counter.most_common(2)] or kw_tags[:2]
            top1_rel = rel_counter.most_common(1)[0][0] if rel_counter else "GENERAL"
            ent_part = "、".join(top2_ents) if top2_ents else "综合条款"
            sec_part = " / ".join(top2_secs) if top2_secs else "通用规范"
            label = f"{doc_category} | {ent_part} | {sec_part} ({top1_rel})"[:256]

            return CommunityRecord(
                community_id=comm_id,
                parent_community_id=parent_id,
                community_level=level,
                doc_category=doc_category,
                community_label=label,
                keyword_tags=kw_tags,
                core_entity_ids=core_eids,
                relation_stats=dict(rel_counter),
                member_chunk_ids=member_cids,
                rep_chunk_ids=rep_cids,
                member_count=len(member_cids),
                is_active=True,
                ver_tli=ver_tli,
                ver_lsn=ver_lsn,
                ver_seq=ver_seq,
                updated_at=now,
            )

        used_ids: set[str] = set()
        for l1_idx, cluster in enumerate(l1_clusters):
            l1_rec = _build_record(cluster, level=1, parent_id=None, cluster_salt=l1_idx)
            if l1_rec is None:
                continue
            if l1_rec.community_id in used_ids:
                l1_rec.community_id = make_community_id(
                    doc_category, 1, [*l1_rec.core_entity_ids, f"l1_{l1_idx}"]
                )
            used_ids.add(l1_rec.community_id)
            built_communities.append(l1_rec)

            # Sub-graph induced on L1 cluster for Level-2 Leiden (`gamma = 1.2`)
            local_map = {orig_i: sub_i for sub_i, orig_i in enumerate(cluster)}
            sub_edges: list[tuple[int, int]] = []
            sub_weights: list[float] = []
            for (u, v), w in edge_weights.items():
                if u in local_map and v in local_map:
                    sub_edges.append((local_map[u], local_map[v]))
                    sub_weights.append(w)

            l2_subclusters = self._run_leiden_partition(
                len(cluster), sub_edges, sub_weights, gamma=1.2
            )
            for l2_idx, sub_c in enumerate(l2_subclusters):
                orig_indices = [cluster[si] for si in sub_c]
                l2_rec = _build_record(
                    orig_indices,
                    level=2,
                    parent_id=l1_rec.community_id,
                    cluster_salt=l1_idx * 100 + l2_idx,
                )
                if l2_rec is None:
                    continue
                if l2_rec.community_id in used_ids:
                    l2_rec.community_id = make_community_id(
                        doc_category, 2, [*l2_rec.core_entity_ids, f"l2_{l1_idx}_{l2_idx}"]
                    )
                used_ids.add(l2_rec.community_id)
                built_communities.append(l2_rec)

        await self._relational.replace_communities_for_category(doc_category, built_communities)
        # Clear staging buckets for this category now that full clustering completed
        for key in [k for k in self.staging_buckets if k[0] == doc_category]:
            self.staging_buckets.pop(key, None)
        self.dirty_categories.discard(doc_category)
        return built_communities
