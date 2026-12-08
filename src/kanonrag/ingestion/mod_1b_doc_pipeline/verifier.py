"""Ontology whitelist filtering, verbatim quote / table cell verification & NLI 3-zone routing (SPEC-004 §3.4~3.5)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from kanonrag.adapters.model_spi.client import ModelSPIClient
from kanonrag.core.codecs.ids import has_internal_alias_prefix
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import ChunkType, ReviewTriggerReason
from kanonrag.core.domain.models import ChunkRecord, OntologySchemaRule
from kanonrag.storage.ports.interfaces import RelationalStorePort

_WS_RE = re.compile(r"[\s\u3000]+")

_BIZ_ENTITY_REL_TYPES = frozenset(
    {"LEGAL_REP_OF", "KINSHIP_WITH", "HOLDS_SHARE", "GUARANTEES", "IMPLICIT_ASSOC"}
)

_GENERIC_ROLE_PLACEHOLDERS = frozenset(
    {
        "集团客户",
        "集团客户成员企业",
        "成员企业",
        "授信申请人",
        "申请人",
        "借款人",
        "担保人",
        "被担保方",
        "被担保人",
        "保证人",
        "经办行",
        "主办行",
        "授信行",
        "隐性关联方",
        "关联方",
        "关联企业",
        "下游关联企业",
        "上游关联企业",
        "下游供应链或物流关联方",
        "高端装备制造核心企业",
        "核心企业",
        "员工持股平台",
        "持股平台",
        "本行",
        "本公司",
        "本集团",
        "该公司",
    }
)

_HARD_COMMERCIAL_NEGATION_RE = re.compile(
    r"(?:董事会|股东会|投委会|风控会|审议)(?:[^，,；;。]{0,10})?否决"
    r"|(?:正式|已遭|遭到|予以)否决"
    r"|未获(?:通过|批准)"
    r"|未签署(?:任何)?(?:正式)?(?:担保|保证|抵押|质押|股权|收购|借款)?(?:合同|协议)"
    r"|不承担(?:任何)?(?:担保|保证|连带|偿还)?责任"
    r"|无约束力(?:的)?(?:保密协议|意向书|框架协议|备忘录)"
    r"|(?:纯属|仅系|市场)传闻"
    r"|尚未(?:持有|签署|达成|形成|生效)"
)
_NEG_LEGAL_REP_RE = re.compile(r"不担任[^，,；;。]{0,18}法定代表人")
_NEG_HOLDS_SHARE_RE = re.compile(r"(?:未持有|不持有|尚未持有)[^，,；;。]{0,18}(?:股份|股权)")
_TERMINATED_GUARANTEE_RE = re.compile(
    r"(?:担保|保证责任|抵押|质押|主债务)[^；;。]{0,32}(?:依法解除|保证责任解除|已解除|均已解除)"
    r"|不存在(?:任何)?存续(?:的)?(?:担保|保证)(?:义务|责任)"
)


def norm_quote(text: str) -> str:
    """NFKC normalize, fold all whitespace to empty string, and unify brackets (SPEC-004 §3.5.1)."""
    s = unicodedata.normalize("NFKC", text)
    s = _WS_RE.sub("", s)
    return s.replace("（", "(").replace("）", ")")


def filter_by_ontology_whitelist(
    extractions: list[dict[str, Any]],
    ontology_rules: dict[str, OntologySchemaRule],
) -> list[dict[str, Any]]:
    passed: list[dict[str, Any]] = []
    for item in extractions:
        rel_t = str(item.get("rel_type", ""))
        rule = ontology_rules.get(rel_t)
        if rule is None:
            continue
        if item.get("subj_type") not in rule.allowed_subj_types:
            continue
        if item.get("obj_type") not in rule.allowed_obj_types:
            continue
        raw_s = str(item.get("subj_name") or "")
        raw_o = str(item.get("obj_name") or "")
        if has_internal_alias_prefix(raw_s) or has_internal_alias_prefix(raw_o):
            continue
        if rel_t in _BIZ_ENTITY_REL_TYPES:
            ns = norm_quote(raw_s)
            no = norm_quote(raw_o)
            if not ns or not no or ns == no:
                continue
            if ns in _GENERIC_ROLE_PLACEHOLDERS or no in _GENERIC_ROLE_PLACEHOLDERS:
                continue
        passed.append(item)
    return passed


def has_commercial_polarity_conflict(item: dict[str, Any], chunk: ChunkRecord) -> bool:
    """Detect explicit commercial veto/non-execution/revocation in the grounding sentence for active claims."""
    rel_t = str(item.get("rel_type") or "")
    if rel_t not in _BIZ_ENTITY_REL_TYPES:
        return False
    if item.get("evidence_type") != "TEXT_QUOTE":
        return False
    # Historical records carrying an explicit end date (`valid_to`) are valid archived facts, not false active claims
    if item.get("valid_to") is not None:
        return False

    nq = norm_quote(str(item.get("verbatim_quote") or ""))
    obj_norm = norm_quote(str(item.get("obj_name") or ""))
    if not nq:
        return False

    matched_clauses: list[str] = []
    for sent in re.split(r"[。！？!?\n]+", chunk.raw_text):
        ns = norm_quote(sent)
        if not ns:
            continue
        if nq in ns or ns in nq:
            subclauses = [norm_quote(sc) for sc in re.split(r"[；;]+", sent) if norm_quote(sc)]
            if len(subclauses) > 1 and obj_norm:
                rel_subs = [sc for sc in subclauses if obj_norm in sc or nq in sc]
                matched_clauses.extend(rel_subs or [ns])
            else:
                matched_clauses.append(ns)

    target_text = "；".join(matched_clauses) if matched_clauses else nq
    if _HARD_COMMERCIAL_NEGATION_RE.search(target_text):
        return True
    if rel_t == "LEGAL_REP_OF" and _NEG_LEGAL_REP_RE.search(target_text):
        return True
    if rel_t == "HOLDS_SHARE" and _NEG_HOLDS_SHARE_RE.search(target_text):
        return True
    return bool(rel_t == "GUARANTEES" and _TERMINATED_GUARANTEE_RE.search(target_text))


def verify_exact_evidence_in_chunk(item: dict[str, Any], chunk: ChunkRecord) -> bool:
    """Perform exact substring or table coordinate verification before NLI model scoring."""
    ev_type = item.get("evidence_type")
    if ev_type == "TEXT_QUOTE":
        vq = item.get("verbatim_quote") or ""
        nq = norm_quote(vq)
        if len(nq) < 6:
            return False
        n_raw = norm_quote(chunk.raw_text)
        if nq not in n_raw:
            return False
        n_ctx = norm_quote(chunk.contextualized_text)
        subj_norm = norm_quote(str(item.get("subj_name", "")))
        obj_norm = norm_quote(str(item.get("obj_name", "")))
        pronouns = ("本公司", "本集团", "本行", "申请人", "借款人", "该公司")
        subj_stem = re.sub(
            r"(?:集团有限公司|股份有限公司|有限责任公司|有限公司|集团|公司)$", "", subj_norm
        )
        subj_ok = bool(subj_norm) and (
            subj_norm in n_ctx
            or (
                any(p in n_raw for p in pronouns)
                and len(subj_stem) >= 2
                and subj_stem in n_ctx
            )
        )
        obj_ok = bool(obj_norm) and (obj_norm in n_ctx)
        return subj_ok and obj_ok

    if ev_type == "TABLE_CELL":
        if chunk.chunk_type != ChunkType.TABLE_BLOCK.value or not chunk.table_coord_meta:
            return False
        tref = item.get("table_cell_ref")
        if not isinstance(tref, dict):
            return False
        r_idx = tref.get("row_idx")
        c_idx = tref.get("col_idx")
        col_hdr = unicodedata.normalize("NFKC", str(tref.get("col_header", ""))).strip()
        row_hdr = unicodedata.normalize("NFKC", str(tref.get("row_header", ""))).strip()
        raw_val = unicodedata.normalize("NFKC", str(tref.get("cell_raw_value", ""))).strip()
        if not raw_val:
            return False
        for cell in chunk.table_coord_meta.get("cells") or []:
            if int(cell.get("r", -1)) == r_idx and int(cell.get("c", -1)) == c_idx:
                c_col = unicodedata.normalize("NFKC", str(cell.get("col_hdr", ""))).strip()
                c_row = unicodedata.normalize("NFKC", str(cell.get("row_hdr", ""))).strip()
                c_val = unicodedata.normalize("NFKC", str(cell.get("val", ""))).strip()
                return c_col == col_hdr and c_row == row_hdr and c_val == raw_val
        return False

    return False


def render_nli_hypothesis(item: dict[str, Any], rule: OntologySchemaRule) -> str:
    vf = item.get("valid_from")
    vf_clause = f"自{vf}起，" if vf else ""
    sub = item.get("rel_sub_type") or ""
    biz = item.get("external_biz_key") or ""
    biz_clause = f"，担保合同号为{biz}" if biz else ""
    props = item.get("rel_props") or {}
    prop_parts: list[str] = []
    if "amount_wanyuan" in props:
        amt = props["amount_wanyuan"]
        amt_str = str(int(amt)) if isinstance(amt, float) and amt.is_integer() else str(amt)
        prop_parts.append(f"金额{amt_str}万元")
    if "share_ratio" in props:
        prop_parts.append(f"比例{props['share_ratio']}%")
    for k, v in sorted(props.items()):
        if k not in ("amount_wanyuan", "share_ratio", "currency"):
            prop_parts.append(f"{k}:{v}")
    fmt_props = f"，{'，'.join(prop_parts)}" if prop_parts else ""
    return rule.nli_hypothesis_tpl.format(
        valid_from_clause=vf_clause,
        subj_name=item["subj_name"],
        obj_name=item["obj_name"],
        rel_sub_type=sub,
        rel_sub_type_or_default=sub,
        biz_key_clause=biz_clause,
        formatted_rel_props=fmt_props,
    )


async def verify_and_score_candidates(
    doc_id: str,
    candidates_with_chunk: list[dict[str, Any]],
    chunks_by_id: dict[str, ChunkRecord],
    ontology_rules: dict[str, OntologySchemaRule],
    spi_client: ModelSPIClient,
    relational: RelationalStorePort,
    settings: KanonSettings,
) -> list[dict[str, Any]]:
    """Run exact evidence verification + micro-batched NLI scoring with 3-zone routing (SPEC-004 §3.5)."""
    exact_passed: list[tuple[str, dict[str, Any], ChunkRecord]] = []
    for idx, entry in enumerate(candidates_with_chunk):
        cid = entry["chunk_id"]
        chk = chunks_by_id.get(cid)
        item = entry["extraction"]
        if chk is None:
            continue
        if verify_exact_evidence_in_chunk(item, chk):
            exact_passed.append((f"cand_{idx:04d}", item, chk))

    # Zero-candidate short-circuit: skip `/spi/v1/nli-score` network call per SPEC-004 §3.5.2
    if not exact_passed:
        return []

    pairs: list[dict[str, str]] = []
    for pair_id, item, chk in exact_passed:
        rule = ontology_rules[item["rel_type"]]
        hyp = render_nli_hypothesis(item, rule)
        pairs.append(
            {
                "pair_id": pair_id,
                "premise": chk.contextualized_text,
                "hypothesis": hyp,
            }
        )

    score_map = await spi_client.nli_score_offline(pairs)
    high_conf_passed: list[dict[str, Any]] = []
    gray_queue: list[tuple[str, dict[str, Any], float]] = []

    for pair_id, item, chk in exact_passed:
        score = score_map[pair_id]
        if has_commercial_polarity_conflict(item, chk):
            score = min(score, 0.10)
        if score >= settings.ingest_nli_pass_threshold:
            enriched = dict(item)
            enriched["chunk_id"] = chk.chunk_id
            enriched["confidence"] = score
            high_conf_passed.append(enriched)
        elif score >= settings.ingest_nli_review_floor:
            gray_queue.append((chk.chunk_id, item, score))
        # score < 0.60 is discarded directly

    if gray_queue:
        async with relational.transaction() as tx:
            for cid, item, score in gray_queue:
                await tx.enqueue_review(
                    doc_id=doc_id,
                    chunk_id=cid,
                    candidate_json=item,
                    nli_score=score,
                    trigger_reason=ReviewTriggerReason.NLI_GRAY_ZONE.value,
                )

    return high_conf_passed
