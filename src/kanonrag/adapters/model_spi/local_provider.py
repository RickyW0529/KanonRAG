"""Zero-infra deterministic local SPI provider for standalone quickstart and offline testing."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from functools import lru_cache
from typing import Any

import numpy as np

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,8}|[A-Za-z0-9_.-]{2,32}")
_LEGAL_REP_RE = re.compile(
    r"(?P<subj>[\u4e00-\u9fff]{2,6})担任(?P<obj>[\u4e00-\u9fffA-Za-z0-9（）()]{4,32})的?法定代表人"
)
_GUARANTEE_RE = re.compile(
    r"(?P<subj>[\u4e00-\u9fffA-Za-z0-9（）()]{4,32})为(?:关联方)?(?P<obj>[\u4e00-\u9fffA-Za-z0-9（）()]{4,32})提供(?P<sub>连带责任保证|一般保证|抵押|质押)?担保(?:(?P<amt>[\d,]+(?:\.\d+)?)万元)?"
)
_CONTRACT_NO_RE = re.compile(r"合同号[：:]\s*([A-Za-z0-9_-]+)")
_DATE_RE = re.compile(r"(20\d{2})[-年](\d{1,2})[-月](\d{1,2})日?")
_SHARE_RE = re.compile(
    r"(?P<subj>[\u4e00-\u9fffA-Za-z0-9（）()]{2,32})持有(?P<obj>[\u4e00-\u9fffA-Za-z0-9（）()]{4,32})(?P<pct>\d+(?:\.\d+)?)%股权"
)
_IMPLICIT_RE = re.compile(
    r"(?P<subj>[\u4e00-\u9fffA-Za-z0-9（）()]{2,32})与(?P<obj>[\u4e00-\u9fffA-Za-z0-9（）()]{4,32})存在(?P<sub>[\u4e00-\u9fff]{0,10})?隐性关联"
)


def _extract_ngrams(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    cleaned = re.sub(r"\s+", " ", norm).strip()
    feats: list[str] = []
    # Character 2-grams and 3-grams preserve CJK sub-word semantics deterministically
    compact = re.sub(r"[\s|\[\]()（），。、：；！？,.!?;:]", "", cleaned)
    for n in (2, 3):
        for i in range(max(0, len(compact) - n + 1)):
            feats.append(compact[i : i + n])
    feats.extend(_TOKEN_RE.findall(cleaned))
    if not feats:
        feats.append(cleaned or "_empty_")
    return feats


@lru_cache(maxsize=65536)
def _hash_ngram_slot(feat: str, salt64: bytes, dimensions: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feat.encode("utf-8"), key=salt64, digest_size=8).digest()
    h = int.from_bytes(digest, "little")
    idx = h % dimensions
    sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
    return idx, sign


class LocalModelSPIProvider:
    """Deterministic local implementation of the 4 `/spi/v1/*` model interfaces."""

    def embed(self, texts: list[str], model_id: str, dimensions: int = 1024) -> list[list[float]]:
        out: list[list[float]] = []
        salt64 = model_id.encode("utf-8")[:64]
        for text in texts:
            vec = np.zeros(dimensions, dtype=np.float64)
            for feat in _extract_ngrams(text):
                idx, sign = _hash_ngram_slot(feat, salt64, dimensions)
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            if norm < 1e-12:
                vec[0] = 1.0
                norm = 1.0
            vec /= norm
            out.append(np.round(vec, 7).tolist())
        return out

    def rerank(
        self, query: str, documents: list[dict[str, str]], top_n: int
    ) -> list[dict[str, Any]]:
        q_grams = set(_extract_ngrams(query))
        scored: list[dict[str, Any]] = []
        for doc in documents:
            d_grams = set(_extract_ngrams(doc.get("text", "")))
            if not q_grams or not d_grams:
                score = 0.01
            else:
                inter = len(q_grams & d_grams)
                recall_q = inter / len(q_grams)
                jacc = inter / len(q_grams | d_grams)
                score = min(0.999, round(0.15 + 0.65 * recall_q + 0.20 * jacc, 4))
            scored.append({"id": doc["id"], "rerank_score": score})
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_n]

    @staticmethod
    def _parse_iso_date(text: str) -> str | None:
        m = _DATE_RE.search(text)
        if not m:
            return None
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"

    def extract(self, request_body: dict[str, Any]) -> dict[str, Any]:
        chunk = request_body["chunk"]
        ctx_text: str = chunk.get("contextualized_text", "")
        raw_text = ctx_text.split("] ", 1)[-1] if "] " in ctx_text else ctx_text
        table_meta = chunk.get("table_coord_meta")
        extractions: list[dict[str, Any]] = []

        # 1. Table cell structured guarantee extraction when TABLE_BLOCK has guarantee columns
        if chunk.get("chunk_type") == "TABLE_BLOCK" and isinstance(table_meta, dict):
            doc_title = ""
            if ctx_text.startswith("["):
                header_parts = ctx_text[1:].split("]", 1)[0].split("|")
                if len(header_parts) >= 2:
                    doc_title = header_parts[1].strip()
            subj_company = re.sub(r"(授信尽调报告|尽调报告|审计报告).*$", "", doc_title).strip()
            cells = table_meta.get("cells") or []
            rows_by_r: dict[int, dict[str, dict[str, Any]]] = {}
            for cell in cells:
                rows_by_r.setdefault(int(cell["r"]), {})[str(cell["col_hdr"])] = cell
            for r_idx, col_map in rows_by_r.items():
                if "被担保方名称" in col_map and subj_company:
                    target_cell = col_map["被担保方名称"]
                    mode_val = col_map.get("担保方式", {}).get("val", "")
                    date_val = col_map.get("担保起始日", {}).get("val")
                    extractions.append(
                        {
                            "subj_name": subj_company,
                            "subj_type": "Company",
                            "subj_cert_no": None,
                            "rel_type": "GUARANTEES",
                            "rel_sub_type": str(mode_val),
                            "obj_name": str(target_cell["val"]),
                            "obj_type": "Company",
                            "obj_cert_no": None,
                            "external_biz_key": f"TBL_ROW_{r_idx}",
                            "valid_from": self._parse_iso_date(str(date_val)) if date_val else None,
                            "valid_to": None,
                            "rel_props": {},
                            "evidence_type": "TABLE_CELL",
                            "verbatim_quote": None,
                            "table_cell_ref": {
                                "row_header": str(target_cell["row_hdr"]),
                                "col_header": str(target_cell["col_hdr"]),
                                "row_idx": int(target_cell["r"]),
                                "col_idx": int(target_cell["c"]),
                                "cell_raw_value": str(target_cell["val"]),
                            },
                        }
                    )

        # 2. Prose sentence extraction
        for sent in re.split(r"[。；\n]+", raw_text):
            s = sent.strip()
            if len(s) < 6:
                continue
            quote = s + ("。" if f"{s}。" in raw_text else "")
            m_guar = _GUARANTEE_RE.search(s)
            if m_guar:
                c_no = _CONTRACT_NO_RE.search(s)
                amt_str = m_guar.group("amt")
                props: dict[str, Any] = {"currency": "CNY"}
                if amt_str:
                    props["amount_wanyuan"] = float(amt_str.replace(",", ""))
                extractions.append(
                    {
                        "subj_name": m_guar.group("subj"),
                        "subj_type": "Company",
                        "subj_cert_no": None,
                        "rel_type": "GUARANTEES",
                        "rel_sub_type": m_guar.group("sub") or "",
                        "obj_name": m_guar.group("obj"),
                        "obj_type": "Company",
                        "obj_cert_no": None,
                        "external_biz_key": c_no.group(1) if c_no else "",
                        "valid_from": self._parse_iso_date(s),
                        "valid_to": None,
                        "rel_props": props,
                        "evidence_type": "TEXT_QUOTE",
                        "verbatim_quote": quote,
                        "table_cell_ref": None,
                    }
                )
            m_lr = _LEGAL_REP_RE.search(s)
            if m_lr:
                extractions.append(
                    {
                        "subj_name": m_lr.group("subj"),
                        "subj_type": "Person",
                        "subj_cert_no": None,
                        "rel_type": "LEGAL_REP_OF",
                        "rel_sub_type": "",
                        "obj_name": m_lr.group("obj"),
                        "obj_type": "Company",
                        "obj_cert_no": None,
                        "external_biz_key": "",
                        "valid_from": self._parse_iso_date(s),
                        "valid_to": None,
                        "rel_props": {},
                        "evidence_type": "TEXT_QUOTE",
                        "verbatim_quote": quote,
                        "table_cell_ref": None,
                    }
                )
            m_sh = _SHARE_RE.search(s)
            if m_sh:
                subj_name = m_sh.group("subj")
                subj_type = "Company" if ("公司" in subj_name or "集团" in subj_name or "企业" in subj_name) else "Person"
                extractions.append(
                    {
                        "subj_name": subj_name,
                        "subj_type": subj_type,
                        "subj_cert_no": None,
                        "rel_type": "HOLDS_SHARE",
                        "rel_sub_type": "",
                        "obj_name": m_sh.group("obj"),
                        "obj_type": "Company",
                        "obj_cert_no": None,
                        "external_biz_key": "",
                        "valid_from": self._parse_iso_date(s),
                        "valid_to": None,
                        "rel_props": {"share_ratio": float(m_sh.group("pct"))},
                        "evidence_type": "TEXT_QUOTE",
                        "verbatim_quote": quote,
                        "table_cell_ref": None,
                    }
                )
            m_imp = _IMPLICIT_RE.search(s)
            if m_imp:
                subj_name = m_imp.group("subj")
                subj_type = "Company" if ("公司" in subj_name or "集团" in subj_name) else "Person"
                extractions.append(
                    {
                        "subj_name": subj_name,
                        "subj_type": subj_type,
                        "subj_cert_no": None,
                        "rel_type": "IMPLICIT_ASSOC",
                        "rel_sub_type": m_imp.group("sub") or "",
                        "obj_name": m_imp.group("obj"),
                        "obj_type": "Company",
                        "obj_cert_no": None,
                        "external_biz_key": "",
                        "valid_from": self._parse_iso_date(s),
                        "valid_to": None,
                        "rel_props": {},
                        "evidence_type": "TEXT_QUOTE",
                        "verbatim_quote": quote,
                        "table_cell_ref": None,
                    }
                )

        return {
            "schema_version": request_body.get("schema_version", "v1.0"),
            "extractions": extractions,
        }

    def nli_score(self, pairs: list[dict[str, str]], model_id: str) -> list[dict[str, Any]]:
        scores: list[dict[str, Any]] = []
        for item in pairs:
            premise = unicodedata.normalize("NFKC", item["premise"])
            hyp = unicodedata.normalize("NFKC", item["hypothesis"])
            # Normalize ISO dates (YYYY-MM-DD -> YYYY年M月D日) so date formatting differences don't penalize entailment
            norm_p = re.sub(
                r"(20\d{2})年0?(\d{1,2})月0?(\d{1,2})日", r"\1-\2-\3", premise
            )
            norm_h = re.sub(
                r"(20\d{2})-0?(\d{1,2})-0?(\d{1,2})", r"\1-\2-\3", hyp
            )
            h_grams = set(_extract_ngrams(norm_h))
            p_grams = set(_extract_ngrams(norm_p))
            coverage = len(h_grams & p_grams) / max(1, len(h_grams))
            if "不承担" in premise or "已解除" in premise or "不存在" in premise:
                ent_p = round(max(0.05, 0.30 * coverage), 3)
                con_p = round(min(0.90, 1.0 - ent_p - 0.05), 3)
            else:
                ent_p = round(min(0.985, 0.65 + 0.40 * coverage), 3)
                con_p = 0.005
            neu_p = round(max(0.0, 1.0 - ent_p - con_p), 3)
            scores.append(
                {
                    "pair_id": item["pair_id"],
                    "entailment_prob": ent_p,
                    "contradiction_prob": con_p,
                    "neutral_prob": neu_p,
                }
            )
        return scores
