"""MOD-3C Seed Threshold Filtering, RRF Fusion & 1-Hop Reference Expansion (SPEC-010 §2)."""

from __future__ import annotations

from kanonrag.core.codecs.ids import make_entity_id
from kanonrag.core.domain.enums import EntityType
from kanonrag.core.domain.models import ChunkRecord, QueryPlan, RawRecallBundle
from kanonrag.storage.ports.interfaces import RelationalStorePort

K_RRF = 60


def filter_seed_priors(bundle: RawRecallBundle) -> tuple[dict[str, float], dict[str, float]]:
    """Filter noisy graph seeds and compute `seed_prior(e)` & `fact_prior(f)` per SPEC-010 §2.1."""
    seed_priors: dict[str, float] = {}
    vec_fallbacks: list[tuple[float, str]] = []

    for eid, cand in bundle.seed_candidates.items():
        if cand.source == "EXACT":
            seed_priors[eid] = 1.00
        elif cand.source == "TRGM":
            if cand.score >= 0.55:
                seed_priors[eid] = 0.80 * cand.score
        elif cand.source == "VECTOR":
            vec_fallbacks.append((cand.score, eid))
            if cand.score >= 0.62:
                seed_priors[eid] = cand.score

    # Non-empty fallback rule: if filtered seed set is empty but A2 returned candidates, keep top 3
    if not seed_priors and vec_fallbacks:
        vec_fallbacks.sort(reverse=True)
        for vsim, eid in vec_fallbacks[:3]:
            seed_priors[eid] = max(0.01, vsim)

    fact_priors: dict[str, float] = {}
    to_drop_fids: list[str] = []
    pruned_seed_eids = set(bundle.seed_candidates.keys()) - set(seed_priors.keys())

    for fid, vsim in bundle.fact_vector_scores.items():
        if vsim >= 0.60:
            fact_priors[fid] = vsim
        elif fid not in bundle.one_hop_fact_ids and fid not in bundle.bridge_fact_ids:
            to_drop_fids.append(fid)

    # Prune single-line edges induced solely by sub-threshold (< 0.62) vector seed entities (SPEC-010 §2.1.2)
    for fid, f in list(bundle.facts.items()):
        if fid in fact_priors:
            continue
        if (
            f.subj_entity_id in pruned_seed_eids or f.obj_entity_id in pruned_seed_eids
        ) and f.subj_entity_id not in seed_priors and f.obj_entity_id not in seed_priors:
            to_drop_fids.append(fid)

    for fid in set(to_drop_fids):
        bundle.facts.pop(fid, None)

    referenced_by_facts = {
        eid for f in bundle.facts.values() for eid in (f.subj_entity_id, f.obj_entity_id)
    }
    for peid in pruned_seed_eids:
        if peid not in referenced_by_facts:
            bundle.entities.pop(peid, None)

    return seed_priors, fact_priors


def compute_rrf_core_chunks(
    bundle: RawRecallBundle, max_core: int = 60
) -> tuple[list[ChunkRecord], dict[str, float]]:
    """Fuse lexical (Channel B), vector (Channel C) and community rep chunks via RRF (k=60)."""
    rrf_scores: dict[str, float] = {}
    for rank_idx, (chk, _) in enumerate(bundle.lexical_chunks, start=1):
        rrf_scores[chk.chunk_id] = rrf_scores.get(chk.chunk_id, 0.0) + 1.0 / (K_RRF + rank_idx)
    for rank_idx, (chk, _) in enumerate(bundle.vector_chunks, start=1):
        rrf_scores[chk.chunk_id] = rrf_scores.get(chk.chunk_id, 0.0) + 1.0 / (K_RRF + rank_idx)
    for cid in bundle.community_rep_chunk_ids:
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 0.008

    ordered_ids = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)[:max_core]
    core_chunks = [bundle.chunks_by_id[cid] for cid in ordered_ids if cid in bundle.chunks_by_id]
    return core_chunks, rrf_scores


async def expand_chunks_and_references(
    plan: QueryPlan,
    bundle: RawRecallBundle,
    core_chunks: list[ChunkRecord],
    rrf_scores: dict[str, float],
    relational: RelationalStorePort,
    *,
    expand_references: bool = True,
) -> tuple[
    list[ChunkRecord],
    dict[str, str],
    list[tuple[str, str, float]],
]:
    """Expand parent sections, 1-hop SUPPLEMENTS/REFERS_TO clauses, and fact supporting chunks (SPEC-010 §2.3)."""
    expansion_source: dict[str, str] = {}
    for c in core_chunks:
        expansion_source[c.chunk_id] = (
            "TOPIC_COMMUNITY" if c.chunk_id in bundle.community_rep_chunk_ids else "DIRECT_HIT"
        )

    c_parent: list[ChunkRecord] = []
    c_ref: list[ChunkRecord] = []
    c_support: list[ChunkRecord] = []
    struct_edges: list[tuple[str, str, float]] = []
    seen_ids: set[str] = {c.chunk_id for c in core_chunks}

    if expand_references:
        # 1. Parent section backfill
        missing_parents = [
            c.parent_chunk_id
            for c in core_chunks
            if c.parent_chunk_id and c.parent_chunk_id not in bundle.parent_chunks
        ]
        if missing_parents:
            bundle.parent_chunks.update(await relational.get_chunks_map(list(set(missing_parents))))

        for c in core_chunks:
            pid = c.parent_chunk_id
            if pid and pid in bundle.parent_chunks:
                pchk = bundle.parent_chunks[pid]
                struct_edges.append((c.chunk_id, pid, 0.60))
                if pid not in seen_ids and pchk.is_active and plan.security_predicate.allow_chunk(
                    pchk.visibility_tier, pchk.org_code, pchk.acl_roles
                ):
                    seen_ids.add(pid)
                    c_parent.append(pchk)
                    expansion_source[pid] = "PARENT_SECTION"

        # 2. 1-hop SUPPLEMENTS / REFERS_TO expansion
        clause_to_src_chunk: dict[str, ChunkRecord] = {}
        for c in core_chunks:
            cls_eid = make_entity_id(
                EntityType.CLAUSE.value, doc_id=c.doc_id, section_path=c.section_path
            )
            doc_eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=c.doc_id)
            clause_to_src_chunk.setdefault(cls_eid, c)
            clause_to_src_chunk.setdefault(doc_eid, c)

        if clause_to_src_chunk:
            raw_ref_facts = await relational.query_reference_facts_for_entities(
                list(clause_to_src_chunk.keys()),
                plan.security_predicate,
            )
            ref_facts = [
                rf
                for rf in raw_ref_facts
                if plan.security_predicate.auth_fact_full_detail(
                    rf.effective_visibility_tier,
                    rf.owner_org_codes,
                    rf.effective_acl_roles,
                )
            ]
            fallback_target_eids: list[str] = []
            for rf in ref_facts:
                props = rf.rel_props or {}
                if not props.get("obj_chunk_ids") and not props.get("subj_chunk_id"):
                    for ep in (rf.subj_entity_id, rf.obj_entity_id):
                        if ep not in clause_to_src_chunk and ep not in fallback_target_eids:
                            fallback_target_eids.append(ep)
            fallback_ent_map = (
                await relational.get_entities_by_ids(fallback_target_eids)
                if fallback_target_eids
                else {}
            )

            cand_ref_specs: list[tuple[float, str, str, str]] = []  # (src_rrf, src_cid, tgt_cid, rel_type)
            for rf in ref_facts:
                src_c = clause_to_src_chunk.get(rf.subj_entity_id) or clause_to_src_chunk.get(
                    rf.obj_entity_id
                )
                if src_c is None:
                    continue
                src_rrf = rrf_scores.get(src_c.chunk_id, 0.01)
                props = rf.rel_props or {}
                target_cids: list[str] = list(props.get("obj_chunk_ids") or [])
                if props.get("subj_chunk_id") and props["subj_chunk_id"] != src_c.chunk_id:
                    target_cids.append(str(props["subj_chunk_id"]))
                if not target_cids:
                    other_eid = (
                        rf.obj_entity_id
                        if rf.subj_entity_id in clause_to_src_chunk
                        else rf.subj_entity_id
                    )
                    tent = fallback_ent_map.get(other_eid)
                    if tent is not None:
                        for al in tent.normalized_aliases:
                            if al.startswith("CHUNK_ID:") and al.split(":", 1)[1]:
                                cid_val = al.split(":", 1)[1]
                                if cid_val != src_c.chunk_id and cid_val not in target_cids:
                                    target_cids.append(cid_val)
                        if not target_cids:
                            doc_ids = [
                                al.split(":", 1)[1]
                                for al in tent.normalized_aliases
                                if al.startswith("DOC_ID:") and al.split(":", 1)[1]
                            ]
                            if doc_ids:
                                for did in doc_ids[:2]:
                                    d_chunks = await relational.list_chunks_by_doc_ro(
                                        did, active_only=True
                                    )
                                    for dchk in d_chunks:
                                        if (
                                            dchk.chunk_type != "DIRECTORY_NODE"
                                            and dchk.chunk_id != src_c.chunk_id
                                            and dchk.chunk_id not in target_cids
                                            and plan.security_predicate.allow_chunk(
                                                dchk.visibility_tier,
                                                dchk.org_code,
                                                dchk.acl_roles,
                                            )
                                        ):
                                            target_cids.append(dchk.chunk_id)
                                            bundle.chunks_by_id.setdefault(
                                                dchk.chunk_id, dchk
                                            )
                                            if len(target_cids) >= 3:
                                                break
                for tcid in target_cids:
                    cand_ref_specs.append((src_rrf, src_c.chunk_id, tcid, rf.rel_type))

            cand_ref_specs.sort(key=lambda x: x[0], reverse=True)
            to_fetch = list({tcid for _, _, tcid, _ in cand_ref_specs if tcid not in bundle.chunks_by_id})
            if to_fetch:
                bundle.chunks_by_id.update(await relational.get_chunks_map(to_fetch))

            for src_rrf, src_cid, tcid, rtype in cand_ref_specs:
                if len(c_ref) >= 20:
                    break
                tchk = bundle.chunks_by_id.get(tcid)
                if tchk is None or not tchk.is_active:
                    continue
                if not plan.security_predicate.allow_chunk(
                    tchk.visibility_tier, tchk.org_code, tchk.acl_roles
                ):
                    continue
                struct_edges.append((src_cid, tcid, 0.75))
                if tcid not in seen_ids:
                    seen_ids.add(tcid)
                    c_ref.append(tchk)
                    rrf_scores[tcid] = max(rrf_scores.get(tcid, 0.0), 0.75 * src_rrf)
                    expansion_source[tcid] = (
                        "SUPPLEMENTS_1HOP" if rtype == "SUPPLEMENTS" else "REFERS_TO_1HOP"
                    )

    # 3. Supporting chunks for top-50 recalled facts (`C_support`)
    top_facts = sorted(
        bundle.facts.values(),
        key=lambda f: (f.authority_rank, f.confidence),
        reverse=True,
    )[:50]
    supp_ids: list[str] = []
    for f in top_facts:
        for cid in f.source_chunk_ids:
            if cid not in seen_ids and cid not in supp_ids:
                supp_ids.append(cid)
            if len(supp_ids) >= 30:
                break
        if len(supp_ids) >= 30:
            break

    if supp_ids:
        smap = await relational.get_chunks_map(supp_ids)
        for cid in supp_ids:
            schk = smap.get(cid)
            if schk and schk.is_active and plan.security_predicate.allow_chunk(
                schk.visibility_tier, schk.org_code, schk.acl_roles
            ):
                seen_ids.add(cid)
                bundle.chunks_by_id[cid] = schk
                c_support.append(schk)
                expansion_source[cid] = "FACT_SUPPORT"

    ordered_all = [*core_chunks, *c_ref, *c_parent, *c_support]
    return ordered_all, expansion_source, struct_edges
