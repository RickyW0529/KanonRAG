"""MOD-3C 800-Node Sparse Tripartite Graph & SciPy CSR Approximate Personalized PageRank (SPEC-010 §3)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from kanonrag.core.domain.models import (
    ChunkRecord,
    EntityRecord,
    FactRecord,
    OntologySchemaRule,
    RankedSubgraphBundle,
    RawRecallBundle,
)


def run_tripartite_appr(
    bundle: RawRecallBundle,
    ordered_chunks: list[ChunkRecord],
    expansion_source: dict[str, str],
    chunk_struct_edges: list[tuple[str, str, float]],
    seed_priors: dict[str, float],
    fact_priors: dict[str, float],
    rrf_scores: dict[str, float],
    ontology_rules: dict[str, OntologySchemaRule],
    *,
    max_iters: int = 15,
    warm_start_r: np.ndarray | None = None,
) -> tuple[RankedSubgraphBundle, np.ndarray]:
    """Build `<= 800` node tripartite CSR matrix and compute Personalized PageRank (`alpha=0.85`)."""
    # 1. Rigid quota truncation (`<= 250` entities, `<= 350` facts, `<= 200` chunks => `<= 800`)
    deg_in_bundle: dict[str, int] = {}
    for f in bundle.facts.values():
        deg_in_bundle[f.subj_entity_id] = deg_in_bundle.get(f.subj_entity_id, 0) + 1
        deg_in_bundle[f.obj_entity_id] = deg_in_bundle.get(f.obj_entity_id, 0) + 1

    v_entities: list[EntityRecord] = sorted(
        [e for e in bundle.entities.values() if e.entity_status != "MERGED"],
        key=lambda e: (e.entity_id in seed_priors, deg_in_bundle.get(e.entity_id, 0)),
        reverse=True,
    )[:250]

    v_facts: list[FactRecord] = sorted(
        bundle.facts.values(),
        key=lambda f: (
            (f.fact_id in bundle.one_hop_fact_ids) or (f.fact_id in bundle.bridge_fact_ids),
            f.authority_rank * f.confidence,
        ),
        reverse=True,
    )[:350]

    v_chunks: list[ChunkRecord] = ordered_chunks[:200]

    n_e = len(v_entities)
    n_f = len(v_facts)
    n_c = len(v_chunks)
    n_total = n_e + n_f + n_c

    # 0. Empty graph short-circuit (SPEC-010 §3.3.0)
    if n_total == 0:
        return (
            RankedSubgraphBundle(
                parent_chunks=dict(bundle.parent_chunks),
                matched_communities=list(bundle.matched_communities),
                parent_community_labels=dict(bundle.parent_community_labels),
                was_archived_map=dict(bundle.was_archived_map),
                truncated_supernode_ids=list(bundle.truncated_supernode_ids),
            ),
            np.zeros(0, dtype=np.float64),
        )

    ent_idx = {e.entity_id: i for i, e in enumerate(v_entities)}
    fact_idx = {f.fact_id: n_e + i for i, f in enumerate(v_facts)}
    chunk_idx = {c.chunk_id: n_e + n_f + i for i, c in enumerate(v_chunks)}

    # 2. Construct undirected weighted adjacency `W[i, j] = max(W[i, j], w)`
    weights_map: dict[tuple[int, int], float] = {}

    def _link(i: int, j: int, w: float) -> None:
        if i == j or w <= 0.0:
            return
        for a, b in ((i, j), (j, i)):
            prev = weights_map.get((a, b), 0.0)
            if w > prev:
                weights_map[(a, b)] = w

    # Edge Class 1 & 2: Entity-Fact & Fact-Chunk
    for f in v_facts:
        fi = fact_idx[f.fact_id]
        rule = ontology_rules.get(f.rel_type)
        base_w = rule.ppr_edge_weight if rule else 1.000
        w_ef = base_w * float(f.confidence) * (0.5 + 0.5 * (float(f.authority_rank) / 100.0))
        si = ent_idx.get(f.subj_entity_id)
        oi = ent_idx.get(f.obj_entity_id)
        if si is not None:
            _link(si, fi, w_ef)
        if oi is not None:
            _link(oi, fi, w_ef)
        for cid in f.source_chunk_ids:
            ci = chunk_idx.get(cid)
            if ci is not None:
                _link(fi, ci, 0.85)

    # Edge Class 3: Chunk-Chunk structural / reference edges
    for cid_a, cid_b, w_cc in chunk_struct_edges:
        ia = chunk_idx.get(cid_a)
        ib = chunk_idx.get(cid_b)
        if ia is not None and ib is not None:
            _link(ia, ib, w_cc)

    # Edge Class 4: Entity-Chunk exact canonical_name mention edges (`w = 0.50`)
    named_ents = [(ent_idx[e.entity_id], e.canonical_name) for e in v_entities if len(e.canonical_name) >= 2]
    for c in v_chunks:
        ci = chunk_idx[c.chunk_id]
        txt = c.raw_text
        for ei, cname in named_ents:
            if cname in txt:
                _link(ei, ci, 0.50)

    # 3. Row-normalized transition matrix `P` and `P^T` CSR sparse matrix
    row_sums = np.zeros(n_total, dtype=np.float64)
    for (i, _), w in weights_map.items():
        row_sums[i] += w

    rows_pt: list[int] = []
    cols_pt: list[int] = []
    vals_pt: list[float] = []
    for (i, j), w in weights_map.items():
        if row_sums[i] > 0.0:
            # Entry (j, i) in P^T equals P[i, j] = W[i, j] / d_i
            rows_pt.append(j)
            cols_pt.append(i)
            vals_pt.append(w / row_sums[i])

    for i in range(n_total):
        if row_sums[i] == 0.0:
            # Isolated node self-loop P[i, i] = 1.0 (SPEC-010 §3.3.1)
            rows_pt.append(i)
            cols_pt.append(i)
            vals_pt.append(1.0)

    p_transpose = sparse.csr_matrix(
        (np.asarray(vals_pt, dtype=np.float64), (rows_pt, cols_pt)),
        shape=(n_total, n_total),
    )

    # 4. Personalized restart distribution vector `s` (`0.50` E / `0.20` F / `0.30` C)
    e_raw = np.array([seed_priors.get(e.entity_id, 0.0) for e in v_entities], dtype=np.float64)
    f_raw = np.array([fact_priors.get(f.fact_id, 0.0) for f in v_facts], dtype=np.float64)
    c_raw = np.array([rrf_scores.get(c.chunk_id, 0.0) for c in v_chunks], dtype=np.float64)

    class_masses = [
        (0.50 if e_raw.sum() > 0 else 0.0),
        (0.20 if f_raw.sum() > 0 else 0.0),
        (0.30 if c_raw.sum() > 0 else 0.0),
    ]
    mass_total = sum(class_masses)

    s = np.zeros(n_total, dtype=np.float64)
    if mass_total > 0.0:
        if class_masses[0] > 0:
            s[:n_e] = (class_masses[0] / mass_total) * (e_raw / e_raw.sum())
        if class_masses[1] > 0:
            s[n_e : n_e + n_f] = (class_masses[1] / mass_total) * (f_raw / f_raw.sum())
        if class_masses[2] > 0:
            s[n_e + n_f :] = (class_masses[2] / mass_total) * (c_raw / c_raw.sum())
    else:
        s[:] = 1.0 / float(n_total)

    # 5. Power iteration (`alpha = 0.85`, max 15 iterations, L1 residual < 1e-5)
    alpha = 0.85
    if warm_start_r is not None and len(warm_start_r) <= n_total:
        r = np.zeros(n_total, dtype=np.float64)
        r[: len(warm_start_r)] = warm_start_r
        r_sum = r.sum()
        r = (r / r_sum) if r_sum > 0 else s.copy()
    else:
        r = s.copy()

    for _ in range(max_iters):
        r_next = (1.0 - alpha) * s + alpha * (p_transpose @ r)
        if float(np.abs(r_next - r).sum()) < 1e-5:
            r = r_next
            break
        r = r_next

    # 6. Per-class max normalization with zero-denominator protection (SPEC-010 §3.3.4)
    def _norm_slice(arr: np.ndarray) -> list[float]:
        if len(arr) == 0:
            return []
        m = float(arr.max())
        if m <= 0.0:
            return [0.0 for _ in arr]
        return [round(float(x / m), 3) for x in arr]

    e_scores = _norm_slice(r[:n_e])
    f_scores = _norm_slice(r[n_e : n_e + n_f])
    c_scores = _norm_slice(r[n_e + n_f :])

    ranked_ents = sorted(
        zip(v_entities, e_scores, strict=True), key=lambda x: x[1], reverse=True
    )
    ranked_facts = sorted(
        zip(v_facts, f_scores, strict=True), key=lambda x: x[1], reverse=True
    )
    ranked_chunks = sorted(
        [
            (c, sc, expansion_source.get(c.chunk_id, "DIRECT_HIT"))
            for c, sc in zip(v_chunks, c_scores, strict=True)
        ],
        key=lambda x: x[1],
        reverse=True,
    )

    return (
        RankedSubgraphBundle(
            entities=ranked_ents,
            facts=ranked_facts,
            chunks=ranked_chunks,
            parent_chunks=dict(bundle.parent_chunks),
            matched_communities=list(bundle.matched_communities),
            parent_community_labels=dict(bundle.parent_community_labels),
            was_archived_map=dict(bundle.was_archived_map),
            truncated_supernode_ids=list(bundle.truncated_supernode_ids),
        ),
        r,
    )
