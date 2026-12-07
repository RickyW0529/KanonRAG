"""Hierarchical chunking, contextualized prefix, tokenizer & cross-reference parser (SPEC-004 §3.3)."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from kanonrag.adapters.doc_parser.layout_merger import build_table_coord_meta
from kanonrag.core.codecs.ids import has_internal_alias_prefix, make_chunk_id, make_entity_id
from kanonrag.core.domain.enums import ChunkType, EntityStatus, EntityType, RelationType
from kanonrag.core.domain.models import ChunkRecord, DocumentRecord, EntityRecord

_DOC_NO_TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z]{1,12}[〔\[（(]20\d{2}[〕\]）)]\d+号")
_WORD_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,8}|[A-Za-z0-9_-]{2,32}")
_INTERNAL_REF_RE = re.compile(r"(?:依照|根据|按照|参见)本(?:办法|细则|规定|制度|通知)(第[一二三四五六七八九十百零\d]+条)")
_EXTERNAL_REF_RE = re.compile(
    r"(?P<verb>详见|参见|依照|根据|按照|对)《(?P<title>[^》]{2,64})》"
    r"(?:[（(](?P<doc_no>[^）)]{4,32}号)[）)])?"
    r"(?:(?P<clause>第[一二三四五六七八九十百零\d]+条)|(?P<supp>作如下补充修改|予以补充修订|补充规定))?"
)


def format_contextualized_text(
    doc_no: str | None,
    doc_title: str,
    section_path: str,
    col_headers: list[str] | None,
    raw_text: str,
) -> str:
    """Build 4-slot bracketed prefix per SPEC-004 §3.3.2."""
    joined_cols = ", ".join(col_headers) if col_headers else ""
    return f"[{doc_no or ''} | {doc_title} | {section_path} | {joined_cols}] {raw_text}"


def tokenize_for_tsv(text: str, extra_dict_terms: list[str] | None = None) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for dn in _DOC_NO_TOKEN_RE.findall(text):
        if dn not in seen:
            seen.add(dn)
            tokens.append(dn)
    if extra_dict_terms:
        for term in extra_dict_terms:
            if term and term in text and term not in seen:
                seen.add(term)
                tokens.append(term)
    for m in _WORD_TOKEN_RE.findall(text):
        # Emit both full phrase and sliding 2/4-char sub-terms for CJK recall without external C extensions
        for sub in (m, *(m[i : i + 2] for i in range(max(0, len(m) - 1))), *(m[i : i + 4] for i in range(max(0, len(m) - 3)))):
            if len(sub) >= 2 and sub not in seen:
                seen.add(sub)
                tokens.append(sub)
    return tokens


def _split_long_clause_text(raw_text: str, max_chars: int = 1200) -> list[str]:
    if len(raw_text) <= max_chars:
        return [raw_text]
    sentences = re.split(r"(?<=[。；！？\n])", raw_text)
    atomic_pieces: list[str] = []
    for sent in sentences:
        if not sent:
            continue
        if len(sent) <= max_chars:
            atomic_pieces.append(sent)
            continue
        # Secondary comma/whitespace split, followed by hard length slice if still > max_chars (#34)
        for sub in re.split(r"(?<=[，、, ])", sent):
            if not sub:
                continue
            if len(sub) <= max_chars:
                atomic_pieces.append(sub)
            else:
                for start in range(0, len(sub), max_chars):
                    atomic_pieces.append(sub[start : start + max_chars])

    segments: list[str] = []
    cur = ""
    for piece in atomic_pieces:
        if cur and len(cur) + len(piece) > max_chars:
            segments.append(cur.strip() or cur)
            cur = piece
        else:
            cur += piece
    if cur.strip():
        segments.append(cur.strip())
    elif cur:
        segments.append(cur)
    return segments or [raw_text[:max_chars]]


def _split_large_table_meta(
    table_meta: dict[str, Any], max_rows: int = 40, split_size: int = 25
) -> list[tuple[str, dict[str, Any]]]:
    col_headers: list[str] = list(table_meta.get("col_headers") or [])
    cells: list[dict[str, Any]] = list(table_meta.get("cells") or [])
    page_span: list[int] = list(table_meta.get("page_span") or [1, 1])
    rows_map: dict[int, list[str]] = {}
    for c in cells:
        r_idx = int(c["r"])
        c_idx = int(c["c"])
        row_arr = rows_map.setdefault(r_idx, [""] * max(len(col_headers), c_idx + 1))
        if c_idx >= len(row_arr):
            row_arr.extend([""] * (c_idx + 1 - len(row_arr)))
        row_arr[c_idx] = str(c["val"])
    ordered_rows = [rows_map[k] for k in sorted(rows_map)]
    if len(ordered_rows) <= max_rows:
        return [build_table_coord_meta(page_span, col_headers, ordered_rows)]
    slices: list[tuple[str, dict[str, Any]]] = []
    for start in range(0, len(ordered_rows), split_size):
        slices.append(
            build_table_coord_meta(
                page_span, col_headers, ordered_rows[start : start + split_size]
            )
        )
    return slices


def build_chunks_and_doc_entities(
    doc: DocumentRecord,
    layout_blocks: list[dict[str, Any]],
    tx_now_iso: str,
    extra_dict_terms: list[str] | None = None,
) -> tuple[list[ChunkRecord], list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
    """Construct `kb_chunks`, `PolicyDoc` + `Clause` entities, and raw cross-reference descriptors."""
    chunks: list[ChunkRecord] = []
    seq_by_section: dict[tuple[str, str], int] = {}
    heading_chunk_stack: list[tuple[int, str]] = []
    last_sibling_by_parent: dict[str | None, str] = {}
    clause_primary_chunk_by_tag: dict[str, tuple[str, str]] = {}  # clause_no -> (section_path, chunk_id)

    def _next_seq(ctype: str, spath: str) -> int:
        key = (ctype, spath)
        val = seq_by_section.get(key, 0)
        seq_by_section[key] = val + 1
        return val

    for blk in layout_blocks:
        btype = blk["block_type"]
        page_no = int(blk.get("page_no", 1))
        spath = str(blk.get("section_path") or "正文")
        raw_text = str(blk.get("raw_text") or "").strip()

        if btype == "HEADING":
            lvl = int(blk.get("heading_level") or 1)
            while heading_chunk_stack and heading_chunk_stack[-1][0] >= lvl:
                heading_chunk_stack.pop()
            parent_cid = heading_chunk_stack[-1][1] if heading_chunk_stack else None
            prev_cid = last_sibling_by_parent.get(parent_cid)
            seq = _next_seq(ChunkType.DIRECTORY_NODE.value, spath)
            cid = make_chunk_id(doc.doc_id, ChunkType.DIRECTORY_NODE.value, spath, seq)
            ctx_text = format_contextualized_text(doc.doc_no, doc.doc_title, spath, None, raw_text)
            chk = ChunkRecord(
                chunk_id=cid,
                doc_id=doc.doc_id,
                parent_chunk_id=parent_cid,
                prev_chunk_id=prev_cid,
                chunk_type=ChunkType.DIRECTORY_NODE.value,
                page_no=page_no,
                section_path=spath,
                raw_text=raw_text,
                contextualized_text=ctx_text,
                table_coord_meta=None,
                tsv_tokens=tokenize_for_tsv(ctx_text, extra_dict_terms),
                doc_category=doc.doc_category,
                org_code=doc.org_code,
                visibility_tier=doc.visibility_tier,
                acl_roles=list(doc.acl_roles),
                is_active=True,
                valid_from=doc.valid_from,
                valid_to=doc.valid_to,
                ver_tli=1,
                ver_lsn="0/1",
                ver_seq=1,
            )
            chunks.append(chk)
            last_sibling_by_parent[parent_cid] = cid
            heading_chunk_stack.append((lvl, cid))
            continue

        parent_cid = heading_chunk_stack[-1][1] if heading_chunk_stack else None

        if btype == "TABLE":
            tmeta = blk.get("table_coord_meta") or {"page_span": [page_no, page_no], "col_headers": [], "row_headers": [], "cells": []}
            for sub_raw, sub_meta in _split_large_table_meta(tmeta):
                prev_cid = last_sibling_by_parent.get(parent_cid)
                seq = _next_seq(ChunkType.TABLE_BLOCK.value, spath)
                cid = make_chunk_id(doc.doc_id, ChunkType.TABLE_BLOCK.value, spath, seq)
                ctx_text = format_contextualized_text(
                    doc.doc_no,
                    doc.doc_title,
                    spath,
                    list(sub_meta.get("col_headers") or []),
                    sub_raw,
                )
                chk = ChunkRecord(
                    chunk_id=cid,
                    doc_id=doc.doc_id,
                    parent_chunk_id=parent_cid,
                    prev_chunk_id=prev_cid,
                    chunk_type=ChunkType.TABLE_BLOCK.value,
                    page_no=page_no,
                    section_path=spath,
                    raw_text=sub_raw,
                    contextualized_text=ctx_text,
                    table_coord_meta=sub_meta,
                    tsv_tokens=tokenize_for_tsv(ctx_text, extra_dict_terms),
                    doc_category=doc.doc_category,
                    org_code=doc.org_code,
                    visibility_tier=doc.visibility_tier,
                    acl_roles=list(doc.acl_roles),
                    is_active=True,
                    valid_from=doc.valid_from,
                    valid_to=doc.valid_to,
                    ver_tli=1,
                    ver_lsn="0/1",
                    ver_seq=1,
                )
                chunks.append(chk)
                last_sibling_by_parent[parent_cid] = cid
            continue

        if btype == "FOOTNOTE":
            prev_cid = last_sibling_by_parent.get(parent_cid)
            seq = _next_seq(ChunkType.FOOTNOTE.value, spath)
            cid = make_chunk_id(doc.doc_id, ChunkType.FOOTNOTE.value, spath, seq)
            ctx_text = format_contextualized_text(doc.doc_no, doc.doc_title, spath, None, raw_text)
            chk = ChunkRecord(
                chunk_id=cid,
                doc_id=doc.doc_id,
                parent_chunk_id=parent_cid,
                prev_chunk_id=prev_cid,
                chunk_type=ChunkType.FOOTNOTE.value,
                page_no=page_no,
                section_path=spath,
                raw_text=raw_text,
                contextualized_text=ctx_text,
                table_coord_meta=None,
                tsv_tokens=tokenize_for_tsv(ctx_text, extra_dict_terms),
                doc_category=doc.doc_category,
                org_code=doc.org_code,
                visibility_tier=doc.visibility_tier,
                acl_roles=list(doc.acl_roles),
                is_active=True,
                valid_from=doc.valid_from,
                valid_to=doc.valid_to,
                ver_tli=1,
                ver_lsn="0/1",
                ver_seq=1,
            )
            chunks.append(chk)
            last_sibling_by_parent[parent_cid] = cid
            continue

        # Default: CLAUSE_BODY (with 1200-char sentence boundary split)
        for seg_text in _split_long_clause_text(raw_text, max_chars=1200):
            prev_cid = last_sibling_by_parent.get(parent_cid)
            seq = _next_seq(ChunkType.CLAUSE_BODY.value, spath)
            cid = make_chunk_id(doc.doc_id, ChunkType.CLAUSE_BODY.value, spath, seq)
            ctx_text = format_contextualized_text(doc.doc_no, doc.doc_title, spath, None, seg_text)
            chk = ChunkRecord(
                chunk_id=cid,
                doc_id=doc.doc_id,
                parent_chunk_id=parent_cid,
                prev_chunk_id=prev_cid,
                chunk_type=ChunkType.CLAUSE_BODY.value,
                page_no=page_no,
                section_path=spath,
                raw_text=seg_text,
                contextualized_text=ctx_text,
                table_coord_meta=None,
                tsv_tokens=tokenize_for_tsv(ctx_text, extra_dict_terms),
                doc_category=doc.doc_category,
                org_code=doc.org_code,
                visibility_tier=doc.visibility_tier,
                acl_roles=list(doc.acl_roles),
                is_active=True,
                valid_from=doc.valid_from,
                valid_to=doc.valid_to,
                ver_tli=1,
                ver_lsn="0/1",
                ver_seq=1,
            )
            chunks.append(chk)
            last_sibling_by_parent[parent_cid] = cid
            leaf_tag = spath.split(" > ")[-1].strip()
            if leaf_tag.startswith("第") and leaf_tag.endswith("条"):
                clause_primary_chunk_by_tag.setdefault(leaf_tag, (spath, cid))

    # Build deterministic PolicyDoc + Clause entity descriptors & cross-reference candidates
    doc_entities: list[dict[str, Any]] = []
    ref_candidates: list[dict[str, Any]] = []

    doc_ent_id = make_entity_id(EntityType.POLICY_DOC.value, doc_id=doc.doc_id)
    doc_aliases = [f"DOC_ID:{doc.doc_id}"]
    if doc.doc_no and not has_internal_alias_prefix(doc.doc_no):
        doc_aliases.append(doc.doc_no)
    doc_entities.append(
        {
            "entity_id": doc_ent_id,
            "entity_type": EntityType.POLICY_DOC.value,
            "canonical_name": doc.doc_title,
            "normalized_aliases": doc_aliases,
            "entity_status": EntityStatus.VERIFIED.value,
            "created_at": tx_now_iso,
        }
    )

    primary_by_spath: dict[str, str] = {}
    for chk in chunks:
        if chk.chunk_type == ChunkType.CLAUSE_BODY.value:
            primary_by_spath.setdefault(chk.section_path, chk.chunk_id)

    clause_ent_by_spath: dict[str, str] = {}
    for spath, prim_cid in primary_by_spath.items():
        cls_eid = make_entity_id(EntityType.CLAUSE.value, doc_id=doc.doc_id, section_path=spath)
        clause_ent_by_spath[spath] = cls_eid
        doc_entities.append(
            {
                "entity_id": cls_eid,
                "entity_type": EntityType.CLAUSE.value,
                "canonical_name": f"{doc.doc_title} {spath}",
                "normalized_aliases": [f"DOC_ID:{doc.doc_id}", f"CHUNK_ID:{prim_cid}"],
                "entity_status": EntityStatus.VERIFIED.value,
                "created_at": tx_now_iso,
            }
        )

    # Scan CLAUSE_BODY chunks for explicit internal & external references
    for chk in chunks:
        if chk.chunk_type != ChunkType.CLAUSE_BODY.value:
            continue
        subj_cls_eid = clause_ent_by_spath.get(chk.section_path, doc_ent_id)
        for m_int in _INTERNAL_REF_RE.finditer(chk.raw_text):
            target_tag = m_int.group(1)
            if target_tag in clause_primary_chunk_by_tag:
                tgt_spath, tgt_cid = clause_primary_chunk_by_tag[target_tag]
                tgt_cls_eid = clause_ent_by_spath.get(tgt_spath)
                if tgt_cls_eid and tgt_cls_eid != subj_cls_eid:
                    ref_candidates.append(
                        {
                            "kind": "INTERNAL",
                            "subj_entity_id": subj_cls_eid,
                            "obj_entity_id": tgt_cls_eid,
                            "rel_type": RelationType.REFERS_TO.value,
                            "source_chunk_id": chk.chunk_id,
                            "verbatim_quote": m_int.group(0),
                            "rel_props": {
                                "subj_doc_id": doc.doc_id,
                                "subj_chunk_id": chk.chunk_id,
                                "obj_doc_id": doc.doc_id,
                                "obj_chunk_ids": [tgt_cid],
                            },
                        }
                    )

        for m_ext in _EXTERNAL_REF_RE.finditer(chk.raw_text):
            ext_title = m_ext.group("title").strip()
            if not ext_title or has_internal_alias_prefix(ext_title):
                continue
            ext_doc_no = (m_ext.group("doc_no") or "").strip() or None
            if ext_doc_no and has_internal_alias_prefix(ext_doc_no):
                ext_doc_no = None
            ext_clause = (m_ext.group("clause") or "").strip() or None
            if ext_clause and has_internal_alias_prefix(ext_clause):
                ext_clause = None
            rel_t = (
                RelationType.SUPPLEMENTS.value
                if (m_ext.group("verb") == "对" or m_ext.group("supp"))
                else RelationType.REFERS_TO.value
            )
            ref_candidates.append(
                {
                    "kind": "EXTERNAL",
                    "subj_entity_id": subj_cls_eid,
                    "subj_chunk_id": chk.chunk_id,
                    "target_title": ext_title,
                    "target_doc_no": ext_doc_no,
                    "target_clause": ext_clause,
                    "rel_type": rel_t,
                    "verbatim_quote": m_ext.group(0),
                }
            )

    return chunks, doc_entities, clause_ent_by_spath, ref_candidates


def entity_dict_to_record(d: dict[str, Any], now_dt: Any) -> EntityRecord:
    return EntityRecord(
        entity_id=d["entity_id"],
        entity_type=d["entity_type"],
        canonical_name=d["canonical_name"],
        normalized_aliases=list(d.get("normalized_aliases") or []),
        cert_no_hmac=None,
        cert_no_cipher=None,
        cert_no_masked=None,
        risk_status="正常",
        entity_status=d.get("entity_status", EntityStatus.VERIFIED.value),
        merged_into_id=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        created_at=now_dt,
        updated_at=now_dt,
    )


def safe_parse_valid_from(raw: str | None, fallback: date) -> date:
    if not raw:
        return fallback
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return fallback
