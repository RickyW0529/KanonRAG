"""MOD-3D Budget-Gated Cross-Encoder Reranker & Score Fusion (SPEC-011 §2)."""

from __future__ import annotations

from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.domain.enums import ChunkType
from kanonrag.core.domain.models import ChunkRecord, RankedSubgraphBundle, ReadRequestContext


async def rerank_and_select_chunks(
    query: str,
    ranked: RankedSubgraphBundle,
    top_k_chunks: int,
    ctx: ReadRequestContext,
    spi_client: ModelSPIClient,
) -> list[tuple[ChunkRecord, float, str]]:
    """Exclude DIRECTORY_NODE, optionally rerank when remaining_ms > 400, and fuse `0.35*ppr + 0.65*rerank`."""
    non_dir = [
        (chk, ppr, exp_src)
        for chk, ppr, exp_src in ranked.chunks
        if chk.chunk_type != ChunkType.DIRECTORY_NODE.value
    ]
    if not non_dir:
        return []

    cand_limit = min(40, max(24, 2 * top_k_chunks))
    c_cand = non_dir[:cand_limit]

    docs_payload = [
        {"id": chk.chunk_id, "text": chk.contextualized_text} for chk, _, _ in c_cand
    ]
    rerank_scores = await spi_client.rerank_online(
        query=query, documents=docs_payload, top_n=top_k_chunks, ctx=ctx
    )

    if rerank_scores is None:
        return c_cand[:top_k_chunks]

    fused: list[tuple[ChunkRecord, float, str]] = []
    for chk, ppr, exp_src in c_cand:
        r_score = rerank_scores.get(chk.chunk_id, ppr)
        rel_score = round(0.35 * ppr + 0.65 * r_score, 3)
        fused.append((chk, rel_score, exp_src))

    fused.sort(key=lambda x: x[1], reverse=True)
    return fused[:top_k_chunks]
