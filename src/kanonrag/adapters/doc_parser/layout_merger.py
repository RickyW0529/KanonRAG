"""Cross-page table continuous merger, OCR quality gate & local layout parser (SPEC-004 §3.2)."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any


class LayoutQualityGateError(Exception):
    """Raised when single-page OCR < 0.90 or cross-page table columns misalign."""

    def __init__(self, reason: str, min_ocr: float = 1.0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.min_ocr = min_ocr


@dataclass(slots=True)
class RawTableFragment:
    page_no: int
    is_page_bottom: bool
    is_page_top: bool
    has_continuation_marker: bool
    col_widths: list[float]
    rows: list[list[str]]  # rows[0] may be header or continuation data row
    section_path: str = ""
    span_overflow: bool = False


@dataclass(slots=True)
class ParsedBlock:
    block_type: str  # "HEADING" | "PARAGRAPH" | "TABLE" | "FOOTNOTE"
    page_no: int
    heading_level: int = 0
    section_path: str = ""
    raw_text: str = ""
    table_coord_meta: dict[str, Any] | None = None


def _nfkc_row(row: list[str]) -> list[str]:
    return [unicodedata.normalize("NFKC", str(c)).strip() for c in row]


def _cell_pattern(val: str) -> str:
    s = unicodedata.normalize("NFKC", val).strip()
    if re.fullmatch(r"[\d,]+(?:\.\d+)?%?", s):
        return "NUM"
    if re.fullmatch(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?", s):
        return "DATE"
    return "STR"


def build_table_coord_meta(
    page_span: list[int], col_headers: list[str], data_rows: list[list[str]]
) -> tuple[str, dict[str, Any]]:
    row_headers: list[str] = []
    cells: list[dict[str, Any]] = []
    lines = [" | ".join(col_headers)]
    for r_idx, row in enumerate(data_rows):
        rh = str(row[0]) if row else str(r_idx + 1)
        row_headers.append(rh)
        lines.append(" | ".join(str(v) for v in row))
        for c_idx, val in enumerate(row):
            ch = col_headers[c_idx] if c_idx < len(col_headers) else f"col_{c_idx}"
            cells.append(
                {
                    "r": r_idx,
                    "c": c_idx,
                    "row_hdr": rh,
                    "col_hdr": ch,
                    "val": str(val),
                }
            )
    return "\n".join(lines), {
        "page_span": page_span,
        "col_headers": col_headers,
        "row_headers": row_headers,
        "cells": cells,
    }


def merge_cross_page_tables(fragments: list[RawTableFragment]) -> list[ParsedBlock]:
    """Merge consecutive cross-page table fragments per SPEC-004 §3.2 3-rule check."""
    if not fragments:
        return []
    merged_blocks: list[ParsedBlock] = []
    idx = 0
    while idx < len(fragments):
        cur = fragments[idx]
        if cur.span_overflow:
            raise LayoutQualityGateError("TABLE_COLUMN_MISALIGNMENT")
        if not cur.rows:
            idx += 1
            continue
        col_headers = _nfkc_row(cur.rows[0])
        col_cnt = len(col_headers)
        norm_widths = cur.col_widths or ([1.0 / max(1, col_cnt)] * col_cnt)
        w_sum = sum(norm_widths) or 1.0
        cur_w = [w / w_sum for w in norm_widths]
        data_rows = [_nfkc_row(r) for r in cur.rows[1:]]
        start_page = cur.page_no
        end_page = cur.page_no
        last_bottom = cur.is_page_bottom

        while idx + 1 < len(fragments):
            nxt = fragments[idx + 1]
            if nxt.span_overflow:
                raise LayoutQualityGateError("TABLE_COLUMN_MISALIGNMENT")
            if not (last_bottom and nxt.is_page_top and nxt.page_no == end_page + 1):
                break
            if not nxt.rows:
                break
            nxt_first = _nfkc_row(nxt.rows[0])
            nxt_col_cnt = len(nxt_first)
            if nxt.has_continuation_marker and nxt_col_cnt != col_cnt:
                raise LayoutQualityGateError("TABLE_COLUMN_MISALIGNMENT")
            if nxt_col_cnt != col_cnt:
                break

            nxt_raw_w = nxt.col_widths or ([1.0 / max(1, nxt_col_cnt)] * nxt_col_cnt)
            nw_sum = sum(nxt_raw_w) or 1.0
            nxt_w = [w / nw_sum for w in nxt_raw_w]
            max_w_diff = max(abs(cur_w[j] - nxt_w[j]) for j in range(col_cnt))
            if max_w_diff > 0.08:
                if nxt.has_continuation_marker:
                    raise LayoutQualityGateError("TABLE_COLUMN_MISALIGNMENT")
                break

            same_header = nxt_first == col_headers
            same_data_mode = bool(data_rows) and (
                [_cell_pattern(v) for v in nxt_first] == [_cell_pattern(v) for v in data_rows[-1]]
            )
            if same_header:
                data_rows.extend(_nfkc_row(r) for r in nxt.rows[1:])
            elif nxt.has_continuation_marker and (same_data_mode or not data_rows):
                data_rows.extend(_nfkc_row(r) for r in nxt.rows)
            elif nxt.has_continuation_marker:
                raise LayoutQualityGateError("TABLE_COLUMN_MISALIGNMENT")
            else:
                break

            end_page = nxt.page_no
            last_bottom = nxt.is_page_bottom
            idx += 1

        raw_txt, coord_meta = build_table_coord_meta([start_page, end_page], col_headers, data_rows)
        merged_blocks.append(
            ParsedBlock(
                block_type="TABLE",
                page_no=start_page,
                section_path=cur.section_path or "表格",
                raw_text=raw_txt,
                table_coord_meta=coord_meta,
            )
        )
        idx += 1
    return merged_blocks


def check_ocr_quality(page_ocr_confidences: list[float], threshold: float = 0.90) -> float:
    """Validate single-page OCR confidence >= threshold; return min_page_ocr."""
    if not page_ocr_confidences:
        return 1.00
    raw_min = min(float(c) for c in page_ocr_confidences)
    if raw_min < threshold:
        floored = math.floor(raw_min * 100.0 + 1e-9) / 100.0
        raise LayoutQualityGateError("LOW_OCR_CONFIDENCE", min_ocr=floored)
    return round(raw_min, 2)


_CN_CHAPTER_RE = re.compile(r"^(第[一二三四五六七八九十百零\d]+章)\s*(.*)$")
_CN_SECTION_RE = re.compile(r"^(第[一二三四五六七八九十百零\d]+节|[一二三四五六七八九十]+、)\s*(.*)$")
_CN_CLAUSE_RE = re.compile(r"^(第[一二三四五六七八九十百零\d]+条)\s*(.*)$")
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


def parse_structured_document_bytes(
    raw_bytes: bytes, ocr_threshold: float = 0.90
) -> dict[str, Any]:
    """Parse JSON layout payload (from MinerU/test) or Markdown/Plaintext document bytes."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()

    # Case 1: Pre-structured MinerU / JSON layout payload
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if "pages_ocr" in obj or "blocks" in obj or "table_fragments" in obj:
                min_ocr = check_ocr_quality(obj.get("pages_ocr") or [1.0], threshold=ocr_threshold)
                out_blocks: list[dict[str, Any]] = list(obj.get("blocks") or [])
                raw_frags = [
                    RawTableFragment(
                        page_no=int(f["page_no"]),
                        is_page_bottom=bool(f.get("is_page_bottom", True)),
                        is_page_top=bool(f.get("is_page_top", True)),
                        has_continuation_marker=bool(f.get("has_continuation_marker", False)),
                        col_widths=list(f.get("col_widths") or []),
                        rows=list(f.get("rows") or []),
                        section_path=str(f.get("section_path") or "附表"),
                        span_overflow=bool(f.get("span_overflow", False)),
                    )
                    for f in (obj.get("table_fragments") or [])
                ]
                for tb in merge_cross_page_tables(raw_frags):
                    out_blocks.append(
                        {
                            "block_type": tb.block_type,
                            "page_no": tb.page_no,
                            "heading_level": 0,
                            "section_path": tb.section_path,
                            "raw_text": tb.raw_text,
                            "table_coord_meta": tb.table_coord_meta,
                        }
                    )
                return {"min_page_ocr": min_ocr, "blocks": out_blocks}
        except json.JSONDecodeError:
            pass

    # Case 2: Markdown / Chinese policy & report plaintext
    blocks: list[dict[str, Any]] = []
    heading_stack: list[tuple[int, str]] = []
    lines = text.splitlines()
    i = 0
    page_no = 1

    def _current_path() -> str:
        return " > ".join(title for _, title in heading_stack) if heading_stack else "正文"

    def _push_heading(level: int, title: str, full_line: str) -> None:
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))
        blocks.append(
            {
                "block_type": "HEADING",
                "page_no": page_no,
                "heading_level": level,
                "section_path": _current_path(),
                "raw_text": full_line,
                "table_coord_meta": None,
            }
        )

    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "---PAGE---":
            page_no += 1
            i += 1
            continue

        # Markdown pipe table detection
        if line.startswith("|") and line.endswith("|"):
            tbl_lines: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_str = lines[i].strip().strip("|")
                cells = [c.strip() for c in row_str.split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                    tbl_lines.append(cells)
                i += 1
            if len(tbl_lines) >= 2:
                raw_txt, coord_meta = build_table_coord_meta(
                    [page_no, page_no], tbl_lines[0], tbl_lines[1:]
                )
                blocks.append(
                    {
                        "block_type": "TABLE",
                        "page_no": page_no,
                        "heading_level": 0,
                        "section_path": _current_path(),
                        "raw_text": raw_txt,
                        "table_coord_meta": coord_meta,
                    }
                )
            continue

        m_md = _MD_HEADING_RE.match(line)
        if m_md:
            lvl = min(3, len(m_md.group(1)))
            title = m_md.group(2).strip()
            _push_heading(lvl, title, title)
            i += 1
            continue

        m_ch = _CN_CHAPTER_RE.match(line)
        if m_ch:
            _push_heading(1, m_ch.group(1), line)
            i += 1
            continue

        m_sec = _CN_SECTION_RE.match(line)
        if m_sec:
            _push_heading(2, line.split()[0], line)
            i += 1
            continue

        m_cls = _CN_CLAUSE_RE.match(line)
        if m_cls:
            cls_no = m_cls.group(1)
            body = m_cls.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= 3:
                heading_stack.pop()
            heading_stack.append((3, cls_no))
            blocks.append(
                {
                    "block_type": "HEADING",
                    "page_no": page_no,
                    "heading_level": 3,
                    "section_path": _current_path(),
                    "raw_text": cls_no,
                    "table_coord_meta": None,
                }
            )
            if body:
                blocks.append(
                    {
                        "block_type": "PARAGRAPH",
                        "page_no": page_no,
                        "heading_level": 0,
                        "section_path": _current_path(),
                        "raw_text": f"{cls_no} {body}",
                        "table_coord_meta": None,
                    }
                )
            i += 1
            continue

        if line.startswith(("注：", "脚注：", "[注")):
            blocks.append(
                {
                    "block_type": "FOOTNOTE",
                    "page_no": page_no,
                    "heading_level": 0,
                    "section_path": _current_path(),
                    "raw_text": line,
                    "table_coord_meta": None,
                }
            )
        else:
            blocks.append(
                {
                    "block_type": "PARAGRAPH",
                    "page_no": page_no,
                    "heading_level": 0,
                    "section_path": _current_path(),
                    "raw_text": line,
                    "table_coord_meta": None,
                }
            )
        i += 1

    return {"min_page_ocr": 1.00, "blocks": blocks}
