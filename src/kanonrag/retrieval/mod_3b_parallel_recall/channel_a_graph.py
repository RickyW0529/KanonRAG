"""MOD-3B Channel A: Dual-Channel Graph Seed Location, Supernode Reverse Intersect & History (SPEC-009 §2)."""

from __future__ import annotations

from datetime import UTC, date, datetime

from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    extract_policy_doc_ids,
    has_internal_alias_prefix,
    has_unindexed_policy_lineage,
)
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import ALL_ACTIVE_REL_TYPES, EntityStatus, EntityType
from kanonrag.core.domain.models import (
    CandidateEntitySeed,
    EntityRecord,
    FactRecord,
    QueryPlan,
    RawRecallBundle,
    SecurityFilterPredicate,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    load_policy_entity_facts_with_markers_ro,
)
from kanonrag.retrieval.mod_3d_rerank_guard.masking import sanitize_policy_entity_for_caller
from kanonrag.storage.ports.interfaces import GraphStorePort, RelationalStorePort


class ChannelAGraphRecall:
    """Executes A1 lexical/cert seed location + A2 graph vector location + bounded/reverse/history traversal."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        graph: GraphStorePort,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._graph = graph

    async def is_entity_visible(
        self, ent: EntityRecord, predicate: SecurityFilterPredicate
    ) -> bool:
        """Enforce PROVISIONAL & PolicyDoc/Clause strict-isolation visibility guard across all read entrypoints."""
        if ent.entity_status == EntityStatus.MERGED.value:
            return False
        if ent.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
            safe_pol = await self.sanitize_entity_for_caller(ent, predicate)
            if safe_pol is None:
                return False
            if ent.entity_status == EntityStatus.PROVISIONAL.value:
                return await self._relational.has_visible_fact_for_entity(
                    ent.entity_id, predicate
                )
            return True
        if ent.entity_status == EntityStatus.PROVISIONAL.value:
            return await self._relational.has_visible_fact_for_entity(ent.entity_id, predicate)
        return True

    async def sanitize_entity_for_caller(
        self,
        ent: EntityRecord,
        predicate: SecurityFilterPredicate,
        *,
        disallow_secret_probe: bool = False,
    ) -> EntityRecord | None:
        if ent.entity_status == EntityStatus.MERGED.value:
            return None
        if ent.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
            return ent
        doc_ids = extract_policy_doc_ids(ent.normalized_aliases)
        dmap = await self._relational.get_documents_map(doc_ids) if doc_ids else {}
        rel_facts: list[FactRecord] | None = None
        if has_unindexed_policy_lineage(ent.entity_type, ent.normalized_aliases, dmap):
            rel_facts = await load_policy_entity_facts_with_markers_ro(self._relational, ent)
        return sanitize_policy_entity_for_caller(
            ent,
            dmap,
            predicate,
            related_facts=rel_facts,
            disallow_secret_probe=disallow_secret_probe,
        )

    async def locate_seeds_symbolic(self, plan: QueryPlan, bundle: RawRecallBundle) -> None:
        # Sub-channel A1: Exact cert_no_hmac, explicit seed_entity_ids, and lexical trigram search
        for eid in plan.seed_entity_ids:
            ent, _ = await self._relational.resolve_entity_chain(eid)
            if ent is not None and await self.is_entity_visible(ent, plan.security_predicate):
                safe_ent = await self.sanitize_entity_for_caller(ent, plan.security_predicate)
                if safe_ent is not None:
                    bundle.seed_candidates[safe_ent.entity_id] = CandidateEntitySeed(
                        entity=safe_ent, source="EXACT", score=1.0
                    )
                    bundle.entities[safe_ent.entity_id] = safe_ent

        for chmac in plan.extracted_cert_nos_hmac:
            for etype in (EntityType.COMPANY.value, EntityType.PERSON.value):
                found = await self._relational.find_entity_by_cert_hmac_ro(etype, chmac)
                if found:
                    ent, _ = await self._relational.resolve_entity_chain(found.entity_id)
                    if ent and await self.is_entity_visible(ent, plan.security_predicate):
                        safe_ent = await self.sanitize_entity_for_caller(
                            ent, plan.security_predicate
                        )
                        if safe_ent is not None:
                            bundle.seed_candidates[safe_ent.entity_id] = CandidateEntitySeed(
                                entity=safe_ent, source="EXACT", score=1.0
                            )
                            bundle.entities[safe_ent.entity_id] = safe_ent

        for mention in plan.extracted_entity_mentions:
            m_name = mention.get("name") or ""
            if not m_name or has_internal_alias_prefix(m_name):
                continue
            m_type = mention.get("type_hint")
            hits = await self._relational.search_entities_lexical(
                m_name, entity_type=m_type, limit=10
            )
            mention_cands: list[tuple[EntityRecord, str, float]] = []
            for ent, lscore in hits:
                if not await self.is_entity_visible(ent, plan.security_predicate):
                    continue
                safe_ent = await self.sanitize_entity_for_caller(ent, plan.security_predicate)
                if safe_ent is None:
                    continue
                public_safe_aliases = [
                    al
                    for al in safe_ent.normalized_aliases
                    if not al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
                ]
                # Reject matches induced only by internal aliases or masked secret raw doc_title
                if (
                    m_name not in safe_ent.canonical_name
                    and not any(m_name in al for al in public_safe_aliases)
                    and (
                        safe_ent.canonical_name != ent.canonical_name
                        or any(
                            m_name in al
                            for al in safe_ent.normalized_aliases
                            if al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
                        )
                    )
                ):
                    continue
                is_exact = (safe_ent.canonical_name == m_name) or (
                    m_name in public_safe_aliases
                )
                src = "EXACT" if is_exact else "TRGM"
                mention_cands.append((safe_ent, src, 1.0 if is_exact else lscore))

            # When a mention hits visible EXACT entities, do not pollute seeds with fuzzy TRGM siblings
            if any(src == "EXACT" for _, src, _ in mention_cands):
                mention_cands = [mc for mc in mention_cands if mc[1] == "EXACT"]

            for safe_ent, src, eff_score in mention_cands:
                prev = bundle.seed_candidates.get(safe_ent.entity_id)
                if prev is None or (src == "EXACT" and prev.source != "EXACT") or eff_score > prev.score:
                    bundle.seed_candidates[safe_ent.entity_id] = CandidateEntitySeed(
                        entity=safe_ent, source=src, score=eff_score
                    )
                bundle.entities[safe_ent.entity_id] = safe_ent

    async def locate_seeds_vector(
        self, plan: QueryPlan, query_vec: list[float] | None, bundle: RawRecallBundle
    ) -> None:
        # Sub-channel A2: Graph semantic vector kNN over Table 8 (`ENTITY` top-20 & `FACT` top-30)
        if query_vec is None:
            return
        model_id = self._settings.active_embedding_model_id
        ent_vec_hits = await self._relational.search_graph_embeddings(
            model_id,
            "ENTITY",
            query_vec,
            plan.security_predicate,
            limit=20,
        )
        if ent_vec_hits:
            emap = await self._relational.get_entities_by_ids(
                [eid for eid, _ in ent_vec_hits], use_primary=plan.use_primary_fallback
            )
            for eid, vsim in ent_vec_hits:
                ent = emap.get(eid)
                if ent is None or not await self.is_entity_visible(ent, plan.security_predicate):
                    continue
                safe_ent = await self.sanitize_entity_for_caller(
                    ent, plan.security_predicate, disallow_secret_probe=True
                )
                if safe_ent is None:
                    continue
                bundle.entities.setdefault(eid, safe_ent)
                prev = bundle.seed_candidates.get(eid)
                if prev is None or (prev.source == "VECTOR" and vsim > prev.score):
                    bundle.seed_candidates[eid] = CandidateEntitySeed(
                        entity=safe_ent, source="VECTOR", score=vsim
                    )

        eff_fact_hints: list[str] | None = None
        if plan.rel_type_hints:
            list_all_fn = getattr(self._relational, "list_all_ontology_rel_types", None)
            extra_custom = (
                [r for r in await list_all_fn() if r not in ALL_ACTIVE_REL_TYPES]
                if callable(list_all_fn)
                else []
            )
            eff_fact_hints = list(dict.fromkeys([*plan.rel_type_hints, *extra_custom]))

        fact_vec_hits = await self._relational.search_graph_embeddings(
            model_id,
            "FACT",
            query_vec,
            plan.security_predicate,
            rel_type_hints=eff_fact_hints,
            limit=30,
        )
        if fact_vec_hits:
            fmap = await self._relational.get_facts_by_ids([fid for fid, _ in fact_vec_hits])
            cand_fact_items: list[tuple[str, FactRecord, float]] = []
            cand_ep_ids: set[str] = set()
            for fid, vsim in fact_vec_hits:
                if vsim < 0.60:
                    continue
                f = fmap.get(fid)
                if f is None or f.is_masked or f.valid_to is not None:
                    continue
                if not plan.security_predicate.allow_graph_or_fact(
                    f.effective_visibility_tier, f.owner_org_codes, f.effective_acl_roles
                ):
                    continue
                cand_fact_items.append((fid, f, vsim))
                cand_ep_ids.add(f.subj_entity_id)
                cand_ep_ids.add(f.obj_entity_id)

            if cand_fact_items:
                ep_map = await self._relational.get_entities_by_ids(
                    list(cand_ep_ids), use_primary=plan.use_primary_fallback
                )
                safe_ep_cache: dict[str, EntityRecord | None] = {}
                for eid, ent in ep_map.items():
                    if not await self.is_entity_visible(ent, plan.security_predicate):
                        safe_ep_cache[eid] = None
                    else:
                        # Block secret-title probing via Table-8 FACT semantic_text on unauthorized CROSS_ORG_CLUE PolicyDoc/Clause (#2)
                        safe_ep_cache[eid] = await self.sanitize_entity_for_caller(
                            ent, plan.security_predicate, disallow_secret_probe=True
                        )

                endpoint_max_vsim: dict[str, float] = {}
                for fid, f, vsim in cand_fact_items:
                    s_safe = safe_ep_cache.get(f.subj_entity_id)
                    o_safe = safe_ep_cache.get(f.obj_entity_id)
                    if s_safe is None or o_safe is None:
                        continue
                    bundle.facts[fid] = f
                    bundle.fact_vector_scores[fid] = vsim
                    endpoint_max_vsim[f.subj_entity_id] = max(
                        endpoint_max_vsim.get(f.subj_entity_id, 0.0), vsim
                    )
                    endpoint_max_vsim[f.obj_entity_id] = max(
                        endpoint_max_vsim.get(f.obj_entity_id, 0.0), vsim
                    )

                for eid, ep_vsim in endpoint_max_vsim.items():
                    safe_ent = safe_ep_cache.get(eid)
                    if safe_ent is None:
                        continue
                    bundle.entities.setdefault(eid, safe_ent)
                    prev = bundle.seed_candidates.get(eid)
                    if prev is None or (prev.source == "VECTOR" and ep_vsim > prev.score):
                        bundle.seed_candidates[eid] = CandidateEntitySeed(
                            entity=safe_ent, source="VECTOR", score=ep_vsim
                        )

    @staticmethod
    def select_ordered_seeds(bundle: RawRecallBundle) -> list[str]:
        ordered_seeds = sorted(
            [
                s
                for s in bundle.seed_candidates.values()
                if s.source != "VECTOR" or s.score >= 0.62
            ],
            key=lambda s: (s.source == "EXACT", s.score),
            reverse=True,
        )[:30]
        if not ordered_seeds and bundle.seed_candidates:
            ordered_seeds = sorted(
                bundle.seed_candidates.values(), key=lambda s: s.score, reverse=True
            )[:3]
        return [s.entity.entity_id for s in ordered_seeds]

    async def locate_seeds(
        self, plan: QueryPlan, query_vec: list[float] | None, bundle: RawRecallBundle
    ) -> list[str]:
        await self.locate_seeds_symbolic(plan, bundle)
        await self.locate_seeds_vector(plan, query_vec, bundle)
        return self.select_ordered_seeds(bundle)

    async def execute_active_traversal(
        self,
        seed_ids: list[str],
        *,
        max_hops: int,
        rel_types: list[str] | None,
        direction: str,
        counterpart_entity_ids: list[str] | None,
        predicate: SecurityFilterPredicate,
        bundle: RawRecallBundle,
        max_edges: int = 300,
    ) -> None:
        if not seed_ids:
            return
        deg_cap = self._settings.query_supernode_active_degree
        degs = await self._graph.get_active_degrees(seed_ids)
        s_normal = [sid for sid in seed_ids if degs.get(sid, 0) < deg_cap]
        s_hub: set[str] = {sid for sid in seed_ids if degs.get(sid, 0) >= deg_cap}

        collected_fids: set[str] = set()

        if s_normal:
            fwd_edges, mid_hubs = await self._graph.traverse_active_subgraph(
                start_entity_ids=s_normal,
                max_hops=max_hops,
                rel_types=rel_types,
                direction=direction,
                predicate=predicate,
                supernode_degree_threshold=deg_cap,
                max_edges=max_edges,
            )
            s_hub.update(mid_hubs)
            seed_set = set(s_normal)
            for ev in fwd_edges:
                collected_fids.add(ev.fact_id)
                if ev.subj_entity_id in seed_set or ev.obj_entity_id in seed_set:
                    bundle.one_hop_fact_ids.add(ev.fact_id)

        # Supernode >= 2000 reverse intersection (SPEC-009 §2.3)
        if s_hub:
            peer_cands: list[str] = []
            if counterpart_entity_ids:
                for cid in counterpart_entity_ids:
                    ent, _ = await self._relational.resolve_entity_chain(cid)
                    if ent:
                        peer_cands.append(ent.entity_id)
            else:
                peer_cands.extend(s_normal)
                for f in bundle.facts.values():
                    peer_cands.extend([f.subj_entity_id, f.obj_entity_id])

            dedup_peers = [p for p in dict.fromkeys(peer_cands) if p not in s_hub]
            if dedup_peers:
                pdegs = await self._graph.get_active_degrees(dedup_peers)
                low_deg_peers = [
                    p for p in dedup_peers if pdegs.get(p, 0) < deg_cap
                ][: self._settings.query_reverse_intersect_max_seeds]
            else:
                low_deg_peers = []

            if low_deg_peers:
                rev_edges, bridge_fids = await self._graph.reverse_intersect_supernodes(
                    peer_entity_ids=low_deg_peers,
                    hub_entity_ids=list(s_hub),
                    rel_types=rel_types,
                    predicate=predicate,
                    supernode_degree_threshold=deg_cap,
                    max_hops=max_hops,
                )
                for ev in rev_edges:
                    collected_fids.add(ev.fact_id)
                bundle.bridge_fact_ids.update(bridge_fids)
            else:
                # Single-point supernode query without peer candidates: sample top-50 1-hop edges
                for hid in sorted(s_hub):
                    sampled = await self._graph.sample_supernode_top_edges(
                        hid, rel_types=rel_types, predicate=predicate, limit=50
                    )
                    for ev in sampled:
                        collected_fids.add(ev.fact_id)
                        bundle.one_hop_fact_ids.add(ev.fact_id)
                    bundle.truncated_supernode_ids.append(hid)

        if collected_fids:
            fmap = await self._relational.get_facts_by_ids(list(collected_fids))
            cand_facts: dict[str, FactRecord] = {}
            ep_ids: set[str] = set()
            for fid, f in fmap.items():
                if f.valid_to is None and not f.is_masked and predicate.allow_graph_or_fact(
                    f.effective_visibility_tier, f.owner_org_codes, f.effective_acl_roles
                ):
                    cand_facts[fid] = f
                    ep_ids.add(f.subj_entity_id)
                    ep_ids.add(f.obj_entity_id)
            if ep_ids:
                emap = await self._relational.get_entities_by_ids(list(ep_ids))
                safe_eps: dict[str, EntityRecord] = {}
                for eid, ent in emap.items():
                    if not await self.is_entity_visible(ent, predicate):
                        continue
                    safe_ent = await self.sanitize_entity_for_caller(ent, predicate)
                    if safe_ent is not None:
                        safe_eps[eid] = safe_ent
                for fid, f in cand_facts.items():
                    if f.subj_entity_id in safe_eps and f.obj_entity_id in safe_eps:
                        bundle.facts[fid] = f
                        bundle.entities[f.subj_entity_id] = safe_eps[f.subj_entity_id]
                        bundle.entities[f.obj_entity_id] = safe_eps[f.obj_entity_id]
                    else:
                        bundle.one_hop_fact_ids.discard(fid)
                        bundle.bridge_fact_ids.discard(fid)

    async def execute_historical_snapshot(
        self,
        seed_ids: list[str],
        as_of_valid_date: date,
        as_of_ingested_at: datetime | None,
        rel_types: list[str] | None,
        hops: int,
        predicate: SecurityFilterPredicate,
        bundle: RawRecallBundle,
    ) -> None:
        i_ts = as_of_ingested_at or datetime.now(UTC)
        resolved_seeds: list[str] = []
        for sid in seed_ids:
            ent, _ = await self._relational.resolve_entity_chain(sid)
            if ent and await self.is_entity_visible(ent, predicate):
                safe_ent = await self.sanitize_entity_for_caller(ent, predicate)
                if safe_ent is not None:
                    resolved_seeds.append(safe_ent.entity_id)
                    bundle.entities[safe_ent.entity_id] = safe_ent
        if not resolved_seeds:
            return

        coarse_fids = await self._graph.query_historical_coarse_edges(
            resolved_seeds, as_of_valid_date, rel_types, predicate
        )
        hop1_rows = await self._relational.query_bitemporal_facts(
            resolved_seeds, coarse_fids, as_of_valid_date, i_ts, rel_types, predicate
        )
        hop1_ep_ids = {
            ep for f, _ in hop1_rows for ep in (f.subj_entity_id, f.obj_entity_id)
        }
        hop1_emap = (
            await self._relational.get_entities_by_ids(list(hop1_ep_ids))
            if hop1_ep_ids
            else {}
        )
        safe_hop1_eps: dict[str, EntityRecord] = {}
        for eid, ent in hop1_emap.items():
            safe_ent = await self.sanitize_entity_for_caller(ent, predicate)
            if safe_ent is not None:
                safe_hop1_eps[eid] = safe_ent

        hop2_cand_eids: set[str] = set()
        seed_set = set(resolved_seeds)
        for f, was_arch in hop1_rows:
            if f.subj_entity_id not in safe_hop1_eps or f.obj_entity_id not in safe_hop1_eps:
                continue
            bundle.facts[f.fact_id] = f
            bundle.was_archived_map[f.fact_id] = was_arch
            bundle.one_hop_fact_ids.add(f.fact_id)
            bundle.entities[f.subj_entity_id] = safe_hop1_eps[f.subj_entity_id]
            bundle.entities[f.obj_entity_id] = safe_hop1_eps[f.obj_entity_id]
            for ep in (f.subj_entity_id, f.obj_entity_id):
                if ep not in seed_set:
                    hop2_cand_eids.add(ep)

        if hops >= 2 and hop2_cand_eids:
            degs = await self._graph.get_active_degrees(list(hop2_cand_eids))
            low_deg_hop2 = [
                eid
                for eid in hop2_cand_eids
                if degs.get(eid, 0) < self._settings.query_supernode_active_degree
            ][:50]
            if low_deg_hop2:
                coarse2 = await self._graph.query_historical_coarse_edges(
                    low_deg_hop2, as_of_valid_date, rel_types, predicate
                )
                hop2_rows = await self._relational.query_bitemporal_facts(
                    low_deg_hop2, coarse2, as_of_valid_date, i_ts, rel_types, predicate
                )
                hop2_ep_ids = {
                    ep for f, _ in hop2_rows for ep in (f.subj_entity_id, f.obj_entity_id)
                }
                hop2_emap = (
                    await self._relational.get_entities_by_ids(list(hop2_ep_ids))
                    if hop2_ep_ids
                    else {}
                )
                safe_hop2_eps: dict[str, EntityRecord] = dict(safe_hop1_eps)
                for eid, ent in hop2_emap.items():
                    if eid not in safe_hop2_eps:
                        safe_ent = await self.sanitize_entity_for_caller(ent, predicate)
                        if safe_ent is not None:
                            safe_hop2_eps[eid] = safe_ent
                for f, was_arch in hop2_rows:
                    if (
                        f.subj_entity_id not in safe_hop2_eps
                        or f.obj_entity_id not in safe_hop2_eps
                    ):
                        continue
                    bundle.facts[f.fact_id] = f
                    bundle.was_archived_map[f.fact_id] = was_arch
                    bundle.entities[f.subj_entity_id] = safe_hop2_eps[f.subj_entity_id]
                    bundle.entities[f.obj_entity_id] = safe_hop2_eps[f.obj_entity_id]
