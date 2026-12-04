"""Outbound Model Adapter Client (`ADP-OUT` / SPEC-002): embeddings, rerank, extract, nli-score."""

from __future__ import annotations

import asyncio
import math
from typing import Any

import jsonschema

from kanonrag.adapters.model_spi.local_provider import LocalModelSPIProvider
from kanonrag.adapters.model_spi.pools import (
    DualModelConnectionPools,
    PoolExhaustedError,
    UpstreamModelUnavailableError,
)
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import ChunkType, DegradedOperator
from kanonrag.core.domain.models import OntologySchemaRule, ReadRequestContext

EXTRACTION_TOP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["extractions"],
    "properties": {
        "extractions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "subj_name",
                    "subj_type",
                    "rel_type",
                    "obj_name",
                    "obj_type",
                    "evidence_type",
                ],
                "properties": {
                    "subj_name": {"type": "string", "minLength": 1},
                    "subj_type": {"enum": ["Company", "Person", "PolicyDoc", "Clause"]},
                    "subj_cert_no": {"type": ["string", "null"]},
                    "rel_type": {
                        "enum": [
                            "LEGAL_REP_OF",
                            "KINSHIP_WITH",
                            "HOLDS_SHARE",
                            "GUARANTEES",
                            "IMPLICIT_ASSOC",
                            "SUPERSEDES",
                            "SUPPLEMENTS",
                            "REFERS_TO",
                        ]
                    },
                    "rel_sub_type": {"type": "string"},
                    "obj_name": {"type": "string", "minLength": 1},
                    "obj_type": {"enum": ["Company", "Person", "PolicyDoc", "Clause"]},
                    "obj_cert_no": {"type": ["string", "null"]},
                    "external_biz_key": {"type": "string"},
                    "valid_from": {"type": ["string", "null"]},
                    "valid_to": {"type": ["string", "null"]},
                    "rel_props": {"type": "object"},
                    "evidence_type": {"enum": ["TEXT_QUOTE", "TABLE_CELL"]},
                    "verbatim_quote": {"type": ["string", "null"]},
                    "table_cell_ref": {"type": ["object", "null"]},
                },
            },
        }
    },
}


def build_dynamic_extraction_schema(
    ontology_rules: dict[str, OntologySchemaRule],
) -> dict[str, Any]:
    """Assemble `/spi/v1/extract` top-level JSON schema dynamically from active Table 1 rules."""
    active_rules = [r for r in ontology_rules.values() if r.is_active] or list(
        ontology_rules.values()
    )
    rel_enum = sorted({r.rel_type for r in active_rules}) or [
        "LEGAL_REP_OF",
        "KINSHIP_WITH",
        "HOLDS_SHARE",
        "GUARANTEES",
        "IMPLICIT_ASSOC",
        "SUPERSEDES",
        "SUPPLEMENTS",
        "REFERS_TO",
    ]
    subj_enum = sorted({t for r in active_rules for t in r.allowed_subj_types}) or [
        "Company",
        "Person",
        "PolicyDoc",
        "Clause",
    ]
    obj_enum = sorted({t for r in active_rules for t in r.allowed_obj_types}) or [
        "Company",
        "Person",
        "PolicyDoc",
        "Clause",
    ]
    return {
        "type": "object",
        "required": ["extractions"],
        "properties": {
            "extractions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "subj_name",
                        "subj_type",
                        "rel_type",
                        "obj_name",
                        "obj_type",
                        "evidence_type",
                    ],
                    "properties": {
                        "subj_name": {"type": "string", "minLength": 1},
                        "subj_type": {"enum": subj_enum},
                        "subj_cert_no": {"type": ["string", "null"]},
                        "rel_type": {"enum": rel_enum},
                        "rel_sub_type": {"type": "string"},
                        "obj_name": {"type": "string", "minLength": 1},
                        "obj_type": {"enum": obj_enum},
                        "obj_cert_no": {"type": ["string", "null"]},
                        "external_biz_key": {"type": "string"},
                        "valid_from": {"type": ["string", "null"]},
                        "valid_to": {"type": ["string", "null"]},
                        "rel_props": {"type": "object"},
                        "evidence_type": {"enum": ["TEXT_QUOTE", "TABLE_CELL"]},
                        "verbatim_quote": {"type": ["string", "null"]},
                        "table_cell_ref": {"type": ["object", "null"]},
                    },
                },
            }
        },
    }


def validate_and_normalize_vector(vec: list[float], expected_dim: int = 1024) -> list[float]:
    """Validate dimension & L2 unit norm; renormalize if |norm - 1.0| > 1e-3, reject zero/null/NaN/Inf."""
    if not isinstance(vec, (list, tuple)) or len(vec) != expected_dim:
        got = len(vec) if isinstance(vec, (list, tuple)) else type(vec).__name__
        raise ValueError(f"Expected {expected_dim}-dim vector, got {got}")
    floats: list[float] = []
    sq_sum = 0.0
    for x in vec:
        if x is None or isinstance(x, bool):
            raise ValueError("Null or boolean element in embedding vector rejected by ADP-OUT")
        fx = float(x)
        if not math.isfinite(fx):
            raise ValueError("Non-finite (NaN/Inf) element in embedding vector rejected by ADP-OUT")
        floats.append(fx)
        sq_sum += fx * fx
    norm = math.sqrt(sq_sum)
    if norm < 1e-9 or not math.isfinite(norm):
        raise ValueError("Zero or non-finite embedding vector rejected by ADP-OUT contract")
    if abs(norm - 1.0) > 1e-3:
        return [fx / norm for fx in floats]
    return floats


class ModelSPIClient:
    """Unified outbound adapter supporting remote HTTP/2 pools and local standalone SPI."""

    def __init__(
        self,
        settings: KanonSettings,
        *,
        pools: DualModelConnectionPools | None = None,
        local_provider: LocalModelSPIProvider | None = None,
    ) -> None:
        self._settings = settings
        self._pools = pools
        self._local = local_provider or (
            LocalModelSPIProvider() if pools is None else None
        )

    @property
    def uses_remote_pools(self) -> bool:
        return self._pools is not None

    async def embed_query_online(
        self,
        query_text: str,
        model_id: str,
        ctx: ReadRequestContext,
    ) -> list[float] | None:
        """Execute online query embedding with 120ms hedged backup request (SPEC-002 §3.1)."""
        dims = self._settings.embedding_dimensions
        if self._pools is None:
            assert self._local is not None
            raw = self._local.embed([query_text], model_id=model_id, dimensions=dims)[0]
            return validate_and_normalize_vector(raw, dims)

        rem_ms = ctx.remaining_ms()
        if rem_ms <= 90:
            ctx.mark_degraded(DegradedOperator.EMBEDDING_RECALL_SKIPPED.value)
            return None

        primary_timeout_ms = min(300, max(20, rem_ms - 80))
        req_body = {
            "model_id": model_id,
            "input_type": "query",
            "dimensions": dims,
            "normalize": True,
            "texts": [query_text],
        }
        hedge_delay_sec = self._settings.query_embedding_hedge_delay_ms / 1000.0
        allow_hedge = rem_ms > 200 and self._pools.online_free_slots >= 64

        async def _call(is_backup: bool) -> tuple[list[float], bool]:
            hdrs = {"X-Hedged-Attempt": "1"} if is_backup else None
            t_ms = min(300, max(20, ctx.remaining_ms() - 80)) if is_backup else primary_timeout_ms
            resp = await self._pools.post_online(
                "/spi/v1/embeddings", req_body, timeout_ms=t_ms, extra_headers=hdrs
            )
            if resp.get("model_id") != model_id or resp.get("dimensions") != dims:
                raise ValueError("Embedding SPI response model_id/dimensions contract mismatch")
            embs = resp.get("embeddings") or []
            if len(embs) != 1:
                raise ValueError("Expected single query embedding")
            return validate_and_normalize_vector(embs[0], dims), is_backup

        primary_task = asyncio.create_task(_call(False))
        backup_task: asyncio.Task[tuple[list[float], bool]] | None = None
        try:
            if not allow_hedge:
                vec, _ = await primary_task
                return vec

            done, _ = await asyncio.wait(
                {primary_task}, timeout=hedge_delay_sec, return_when=asyncio.FIRST_COMPLETED
            )
            if primary_task in done:
                exc = primary_task.exception()
                if exc is None:
                    vec, _ = primary_task.result()
                    return vec
                # Primary failed fast; attempt backup if budget permits
                if ctx.remaining_ms() > 160 and self._pools.online_free_slots >= 64:
                    vec, _ = await _call(True)
                    ctx.mark_degraded(DegradedOperator.EMBEDDING_BACKUP_USED.value)
                    return vec
                ctx.mark_degraded(DegradedOperator.EMBEDDING_RECALL_SKIPPED.value)
                return None

            # Primary still in-flight at 120ms: fire hedged backup if budget & slots permit
            if ctx.remaining_ms() > 160 and self._pools.online_free_slots >= 64:
                backup_task = asyncio.create_task(_call(True))
                tasks = {primary_task, backup_task}
                while tasks:
                    finished, tasks = await asyncio.wait(
                        tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in finished:
                        if t.exception() is None:
                            vec, used_backup = t.result()
                            for other in tasks:
                                other.cancel()
                            if used_backup:
                                ctx.mark_degraded(DegradedOperator.EMBEDDING_BACKUP_USED.value)
                            return vec
                ctx.mark_degraded(DegradedOperator.EMBEDDING_RECALL_SKIPPED.value)
                return None
            else:
                vec, _ = await primary_task
                return vec
        except (Exception, PoolExhaustedError):
            ctx.mark_degraded(DegradedOperator.EMBEDDING_RECALL_SKIPPED.value)
            return None
        finally:
            for task in (primary_task, backup_task):
                if task is not None and not task.done():
                    task.cancel()

    async def embed_passages_offline(
        self, texts: list[str], model_id: str
    ) -> list[list[float]]:
        """Generate normalized passage embeddings in micro-batches (<= 64 items & <= 32,768 chars)."""
        if not texts:
            return []
        dims = self._settings.embedding_dimensions
        results: list[list[float]] = []

        batches: list[list[str]] = []
        cur_batch: list[str] = []
        cur_chars = 0
        for txt in texts:
            if cur_batch and (len(cur_batch) >= 64 or cur_chars + len(txt) > 32768):
                batches.append(cur_batch)
                cur_batch = []
                cur_chars = 0
            cur_batch.append(txt)
            cur_chars += len(txt)
        if cur_batch:
            batches.append(cur_batch)

        for batch in batches:
            if self._pools is None:
                assert self._local is not None
                raw_vecs = self._local.embed(batch, model_id=model_id, dimensions=dims)
            else:
                resp = await self._pools.post_offline(
                    "embeddings",
                    "/spi/v1/embeddings",
                    {
                        "model_id": model_id,
                        "input_type": "passage",
                        "dimensions": dims,
                        "normalize": True,
                        "texts": batch,
                    },
                )
                if resp.get("model_id") != model_id or resp.get("dimensions") != dims:
                    raise UpstreamModelUnavailableError("Embedding SPI contract mismatch")
                raw_vecs = resp.get("embeddings") or []
                if len(raw_vecs) != len(batch):
                    raise UpstreamModelUnavailableError("Embedding SPI batch length mismatch")
            for v in raw_vecs:
                try:
                    results.append(validate_and_normalize_vector(v, dims))
                except (TypeError, ValueError) as exc:
                    raise UpstreamModelUnavailableError(
                        f"Embedding SPI returned invalid vector: {exc}"
                    ) from exc
        return results

    async def rerank_online(
        self,
        query: str,
        documents: list[dict[str, str]],
        top_n: int,
        ctx: ReadRequestContext,
    ) -> dict[str, float] | None:
        """Call `/spi/v1/rerank` only when remaining_ms > 400ms (SPEC-002 §3.2 & SPEC-011 §2)."""
        if not documents:
            return {}
        rem_ms = ctx.remaining_ms()
        if rem_ms <= self._settings.query_rerank_min_remaining_ms:
            ctx.mark_degraded(DegradedOperator.RERANK.value)
            return None

        bounded_docs = [
            {"id": d["id"], "text": d["text"][:1024]} for d in documents[:40]
        ]
        model_id = self._settings.active_rerank_model_id
        if self._pools is None:
            assert self._local is not None
            ranked = self._local.rerank(query=query, documents=bounded_docs, top_n=len(bounded_docs))
            return {r["id"]: float(r["rerank_score"]) for r in ranked}

        timeout_ms = min(350, max(20, rem_ms - 100))
        try:
            resp = await self._pools.post_online(
                "/spi/v1/rerank",
                {
                    "model_id": model_id,
                    "query": query,
                    "documents": bounded_docs,
                    "top_n": min(top_n, len(bounded_docs)),
                },
                timeout_ms=timeout_ms,
            )
            if resp.get("model_id") != model_id:
                raise ValueError("Rerank SPI model_id contract mismatch")
            items = resp.get("results") or []
            parsed_scores: dict[str, float] = {}
            for it in items:
                if not isinstance(it, dict) or it.get("id") is None:
                    raise ValueError("Malformed rerank result item")
                raw_sc = it.get("rerank_score")
                if raw_sc is None or isinstance(raw_sc, bool):
                    raise ValueError("Null rerank_score rejected")
                sc_val = float(raw_sc)
                if not math.isfinite(sc_val):
                    raise ValueError("Non-finite rerank_score rejected")
                parsed_scores[str(it["id"])] = sc_val
            return parsed_scores
        except Exception:
            ctx.mark_degraded(DegradedOperator.RERANK.value)
            return None

    async def extract_offline(
        self,
        doc_metadata: dict[str, Any],
        chunk_dict: dict[str, Any],
        ontology_rules: dict[str, OntologySchemaRule],
    ) -> list[dict[str, Any]]:
        """Call `/spi/v1/extract` and validate top-level + per-item ontology JSON Schema (SPEC-002 §3.3)."""
        ctype = chunk_dict.get("chunk_type")
        raw_text = chunk_dict.get("raw_text", "")
        if ctype == ChunkType.DIRECTORY_NODE.value:
            return []
        if ctype == ChunkType.FOOTNOTE.value and len(raw_text.strip()) < 12:
            return []
        if len(raw_text.strip()) < 12 and ctype != ChunkType.TABLE_BLOCK.value:
            return []

        dynamic_schema = build_dynamic_extraction_schema(ontology_rules)
        req_body = {
            "schema_version": next(
                (r.ontology_version for r in ontology_rules.values() if r.is_active),
                next((r.ontology_version for r in ontology_rules.values()), "v1.0"),
            ),
            "doc_metadata": doc_metadata,
            "chunk": {
                "chunk_id": chunk_dict["chunk_id"],
                "chunk_type": ctype,
                "contextualized_text": chunk_dict["contextualized_text"],
                "table_coord_meta": chunk_dict.get("table_coord_meta"),
            },
            "allowed_relations_schema": dynamic_schema,
        }

        resp: dict[str, Any] | None = None
        for attempt in range(2):
            if self._pools is None:
                assert self._local is not None
                cand = self._local.extract(req_body)
            else:
                cand = await self._pools.post_offline("extract", "/spi/v1/extract", req_body)
            try:
                jsonschema.validate(instance=cand, schema=dynamic_schema)
                resp = cand
                break
            except jsonschema.ValidationError as err:
                if attempt == 1:
                    raise UpstreamModelUnavailableError(
                        f"Extract response violated top-level JSON schema: {err.message}"
                    ) from err

        assert resp is not None
        valid_items: list[dict[str, Any]] = []
        for item in resp.get("extractions", []):
            rel_type = item.get("rel_type")
            rule = ontology_rules.get(rel_type)
            if rule is None or not rule.is_active:
                continue
            if (
                item.get("subj_type") not in rule.allowed_subj_types
                or item.get("obj_type") not in rule.allowed_obj_types
            ):
                continue
            rel_props = item.get("rel_props") or {}
            try:
                jsonschema.validate(instance=rel_props, schema=rule.extract_json_schema)
            except jsonschema.ValidationError:
                # Per SPEC-002 §3.3: discard only the offending single item, retain valid siblings
                continue
            valid_items.append(item)
        return valid_items

    async def nli_score_offline(
        self, pairs: list[dict[str, str]]
    ) -> dict[str, float]:
        """Call `/spi/v1/nli-score` in micro-batches of 24 (16..32) with missing pair retry (SPEC-002 §3.4)."""
        if not pairs:
            return {}
        mb_size = self._settings.ingest_nli_micro_batch_size
        model_id = self._settings.active_nli_model_id
        out: dict[str, float] = {}

        for idx in range(0, len(pairs), mb_size):
            batch = pairs[idx : idx + mb_size]
            expected_ids = {p["pair_id"] for p in batch}

            async def _invoke(sub_batch: list[dict[str, str]]) -> list[dict[str, Any]]:
                if self._pools is None:
                    assert self._local is not None
                    return self._local.nli_score(sub_batch, model_id=model_id)
                resp = await self._pools.post_offline(
                    "nli-score",
                    "/spi/v1/nli-score",
                    {"model_id": model_id, "pairs": sub_batch},
                )
                if resp.get("model_id") != model_id:
                    raise UpstreamModelUnavailableError("NLI SPI model_id contract mismatch")
                return resp.get("scores") or []

            def _collect_valid_scores(
                raw_scores: list[dict[str, Any]], allowed: set[str]
            ) -> set[str]:
                accepted: set[str] = set()
                for sc in raw_scores:
                    if not isinstance(sc, dict):
                        continue
                    pid = str(sc.get("pair_id", ""))
                    raw_prob = sc.get("entailment_prob")
                    if raw_prob is None or isinstance(raw_prob, bool):
                        continue
                    try:
                        prob = float(raw_prob)
                    except (TypeError, ValueError):
                        continue
                    if pid in allowed and math.isfinite(prob) and 0.0 <= prob <= 1.0:
                        out[pid] = round(prob, 3)
                        accepted.add(pid)
                return accepted

            scores = await _invoke(batch)
            got_ids = _collect_valid_scores(scores, expected_ids)

            missing_ids = expected_ids - got_ids
            if missing_ids:
                retry_batch = [p for p in batch if p["pair_id"] in missing_ids]
                retry_scores = await _invoke(retry_batch)
                _collect_valid_scores(retry_scores, missing_ids)

            still_missing = expected_ids - set(out.keys())
            if still_missing:
                raise UpstreamModelUnavailableError(
                    f"NLI score missing pair_ids after retry: {sorted(still_missing)}"
                )
        return out
