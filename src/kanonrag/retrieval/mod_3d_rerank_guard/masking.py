"""MOD-3D 3-Tier Visibility Verification & Cross-Org Clue Field-Level Masking (SPEC-011 §3)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from kanonrag.core.domain.enums import EntityType, VisibilityTier
from kanonrag.core.domain.models import (
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    FactRecord,
    ReadRequestContext,
    SecurityFilterPredicate,
)
from kanonrag.storage.ports.interfaces import RelationalStorePort


def sanitize_policy_entity_for_caller(
    ent: EntityRecord,
    dmap: dict[str, DocumentRecord],
    predicate: SecurityFilterPredicate,
) -> EntityRecord | None:
    """Mask raw `doc_title` on `PolicyDoc` / `Clause` entities when caller lacks chunk-level access."""
    if ent.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
        return ent
    doc_ids = [
        al.split(":", 1)[1]
        for al in ent.normalized_aliases
        if al.startswith("DOC_ID:") and al.split(":", 1)[1]
    ]
    if not doc_ids:
        return ent
    docs = [dmap[did] for did in doc_ids if did in dmap]
    if not docs:
        return ent

    if not any(
        predicate.allow_graph_or_fact(d.visibility_tier, [d.org_code], d.acl_roles)
        for d in docs
    ):
        return None

    if any(predicate.allow_chunk(d.visibility_tier, d.org_code, d.acl_roles) for d in docs):
        return ent

    # Caller only has `CROSS_ORG_CLUE` visibility — replace sensitive `doc_title` with `masked_doc_title`
    clue_doc = next(
        (
            d
            for d in docs
            if predicate.allow_graph_or_fact(d.visibility_tier, [d.org_code], d.acl_roles)
        ),
        docs[0],
    )
    masked_base = clue_doc.masked_doc_title or f"跨机构制度线索-{clue_doc.org_code}"
    if ent.entity_type == EntityType.POLICY_DOC.value:
        safe_name = masked_base
    else:
        suffix = ""
        if clue_doc.doc_title and ent.canonical_name.startswith(clue_doc.doc_title):
            suffix = ent.canonical_name[len(clue_doc.doc_title) :].strip()
        if not suffix:
            suffix = next(
                (
                    al
                    for al in ent.normalized_aliases
                    if not al.startswith(("DOC_ID:", "CHUNK_ID:"))
                    and al not in {clue_doc.doc_title, clue_doc.doc_no or ""}
                ),
                "",
            )
        safe_name = f"{masked_base} {suffix}".strip() if suffix else masked_base

    forbidden_raw = {
        x
        for d in docs
        for x in (d.doc_title, d.doc_no)
        if x
    }
    safe_aliases = [
        al
        for al in ent.normalized_aliases
        if al not in forbidden_raw
        and not any(raw_t and raw_t in al for raw_t in (d.doc_title for d in docs if d.doc_title))
    ]
    if masked_base not in safe_aliases:
        safe_aliases.append(masked_base)
    return replace(ent, canonical_name=safe_name, normalized_aliases=safe_aliases)


class VisibilityMaskingGuard:
    """Enforces defense-in-depth authorization checks and cross-org clue field stripping."""

    def __init__(self, relational: RelationalStorePort) -> None:
        self._relational = relational
        self.sec_isolated_blocked_total: int = 0

    async def sanitize_entities_for_caller(
        self,
        entities_by_id: dict[str, EntityRecord],
        predicate: SecurityFilterPredicate,
    ) -> dict[str, EntityRecord]:
        doc_ids = list(
            dict.fromkeys(
                al.split(":", 1)[1]
                for ent in entities_by_id.values()
                if ent.entity_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value)
                for al in ent.normalized_aliases
                if al.startswith("DOC_ID:") and al.split(":", 1)[1]
            )
        )
        dmap = await self._relational.get_documents_map(doc_ids) if doc_ids else {}
        out: dict[str, EntityRecord] = {}
        for eid, ent in entities_by_id.items():
            safe_ent = sanitize_policy_entity_for_caller(ent, dmap, predicate)
            if safe_ent is not None:
                out[eid] = safe_ent
        return out

    async def partition_and_mask_facts(
        self,
        scored_facts: list[tuple[FactRecord, float]],
        entities_by_id: dict[str, EntityRecord],
        predicate: SecurityFilterPredicate,
        *,
        top_k_facts: int,
        include_relevance_score: bool = True,
        was_archived_map: dict[str, bool] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
        support_cids = list(
            dict.fromkeys(cid for f, _ in scored_facts for cid in f.source_chunk_ids)
        )
        chunk_map: dict[str, ChunkRecord] = (
            await self._relational.get_chunks_map(support_cids) if support_cids else {}
        )
        doc_ids = list({c.doc_id for c in chunk_map.values()})
        doc_map: dict[str, DocumentRecord] = (
            await self._relational.get_documents_map(doc_ids) if doc_ids else {}
        )

        verified_out: list[dict[str, Any]] = []
        clues_out: list[dict[str, Any]] = []
        referenced_eids: set[str] = set()

        for f, score in scored_facts:
            if len(verified_out) + len(clues_out) >= top_k_facts:
                break

            is_authorized = predicate.auth_fact_full_detail(
                f.effective_visibility_tier, f.owner_org_codes, f.effective_acl_roles
            )

            # Defense-in-depth drop for unauthorized STRICT_ISOLATED records
            if (
                f.effective_visibility_tier == VisibilityTier.STRICT_ISOLATED.value
                and not is_authorized
            ):
                self.sec_isolated_blocked_total += 1
                continue

            if is_authorized:
                allowed_cids: list[str] = []
                doc_title: str | None = None
                for cid in f.source_chunk_ids:
                    chk = chunk_map.get(cid)
                    if chk and chk.is_active and predicate.allow_chunk(
                        chk.visibility_tier, chk.org_code, chk.acl_roles
                    ):
                        allowed_cids.append(cid)
                        if doc_title is None:
                            d = doc_map.get(chk.doc_id)
                            if d:
                                doc_title = d.doc_title

                ev_map = f.chunk_evidence_map or {}
                quote_out: str | None = None
                tref_out: str | None = None
                resolved_from_allowed = False
                for cid in allowed_cids:
                    ev = ev_map.get(cid)
                    if isinstance(ev, dict) and (
                        ev.get("verbatim_quote") is not None or ev.get("table_cell_ref") is not None
                    ):
                        quote_out = ev.get("verbatim_quote")
                        tref_out = ev.get("table_cell_ref")
                        resolved_from_allowed = True
                        break

                if not resolved_from_allowed and "__structured__" in ev_map and (
                    not f.base_visibility_tier
                    or predicate.auth_fact_full_detail(
                        f.base_visibility_tier, f.base_owner_org_codes, f.base_acl_roles
                    )
                ):
                    sev = ev_map["__structured__"]
                    if isinstance(sev, dict):
                        quote_out = sev.get("verbatim_quote")
                        tref_out = sev.get("table_cell_ref")
                        resolved_from_allowed = True

                if not resolved_from_allowed and len(allowed_cids) == len(f.source_chunk_ids):
                    if not f.source_chunk_ids:
                        if not f.base_visibility_tier or predicate.auth_fact_full_detail(
                            f.base_visibility_tier, f.base_owner_org_codes, f.base_acl_roles
                        ):
                            quote_out = f.verbatim_quote
                            tref_out = f.table_cell_ref
                    else:
                        quote_out = f.verbatim_quote
                        tref_out = f.table_cell_ref

                entry: dict[str, Any] = {
                    "fact_id": f.fact_id,
                    "subj_entity_id": f.subj_entity_id,
                    "obj_entity_id": f.obj_entity_id,
                    "rel_type": f.rel_type,
                    "rel_sub_type": f.rel_sub_type,
                    "rel_props": dict(f.rel_props),
                    "authority_rank": f.authority_rank,
                    "confidence": round(float(f.confidence), 3),
                    "valid_from": f.valid_from.isoformat(),
                    "valid_to": f.valid_to.isoformat() if f.valid_to else None,
                }
                if was_archived_map is not None:
                    entry["was_archived_in_current_view"] = bool(
                        was_archived_map.get(f.fact_id, False)
                    )
                else:
                    entry["report_publish_date"] = (
                        f.report_publish_date.isoformat() if f.report_publish_date else None
                    )
                    entry["source_chunk_ids"] = allowed_cids
                    entry["verbatim_quote"] = quote_out
                    entry["table_cell_ref"] = tref_out
                    entry["doc_title"] = doc_title
                if include_relevance_score:
                    entry["relevance_score"] = round(float(score), 3)

                verified_out.append(entry)
                referenced_eids.update((f.subj_entity_id, f.obj_entity_id))
                continue

            # Unauthorized CROSS_ORG_CLUE: strip verbatim_quote, table_cell_ref, rel_props & source_chunk_ids
            if f.effective_visibility_tier == VisibilityTier.CROSS_ORG_CLUE.value:
                masked_title: str | None = None
                for cid in f.source_chunk_ids:
                    chk = chunk_map.get(cid)
                    if chk and chk.doc_id in doc_map:
                        masked_title = doc_map[chk.doc_id].masked_doc_title
                        break
                if not masked_title:
                    org_tag = f.owner_org_codes[0] if f.owner_org_codes else "未知机构"
                    masked_title = f"跨机构业务台账线索-{org_tag}"

                obj_ent = entities_by_id.get(f.obj_entity_id)
                target_risk = obj_ent.risk_status if obj_ent else "正常"

                clue_entry: dict[str, Any] = {
                    "fact_id": f.fact_id,
                    "subj_entity_id": f.subj_entity_id,
                    "obj_entity_id": f.obj_entity_id,
                    "target_risk_status": target_risk,
                    "rel_type": f.rel_type,
                    "rel_sub_type": f.rel_sub_type,
                    "valid_from": f.valid_from.isoformat(),
                    "valid_to": f.valid_to.isoformat() if f.valid_to else None,
                    "masked_doc_title": masked_title,
                }
                if was_archived_map is None and include_relevance_score:
                    clue_entry["verbatim_quote"] = None
                    clue_entry["table_cell_ref"] = None
                if include_relevance_score:
                    clue_entry["relevance_score"] = round(float(score), 3)

                clues_out.append(clue_entry)
                referenced_eids.update((f.subj_entity_id, f.obj_entity_id))

        return verified_out, clues_out, referenced_eids

    async def serialize_authorized_chunks(
        self,
        scored_chunks: list[tuple[ChunkRecord, float, str]],
        parent_chunks: dict[str, ChunkRecord],
        predicate: SecurityFilterPredicate,
        *,
        include_expansion_source: bool = False,
    ) -> list[dict[str, Any]]:
        doc_ids = list({c.doc_id for c, _, _ in scored_chunks})
        doc_map = await self._relational.get_documents_map(doc_ids) if doc_ids else {}
        out: list[dict[str, Any]] = []

        for chk, score, exp_src in scored_chunks:
            if not predicate.allow_chunk(chk.visibility_tier, chk.org_code, chk.acl_roles):
                self.sec_isolated_blocked_total += 1
                continue
            doc = doc_map.get(chk.doc_id)
            pchk = parent_chunks.get(chk.parent_chunk_id) if chk.parent_chunk_id else None
            item: dict[str, Any] = {
                "chunk_id": chk.chunk_id,
                "doc_id": chk.doc_id,
                "doc_title": doc.doc_title if doc else "",
                "doc_no": doc.doc_no if doc else None,
                "doc_category": chk.doc_category,
                "chunk_type": chk.chunk_type,
                "page_no": chk.page_no,
                "section_path": chk.section_path,
                "parent_chunk_id": chk.parent_chunk_id,
                "parent_raw_text": pchk.raw_text if pchk else None,
                "raw_text": chk.raw_text,
                "table_coord_meta": chk.table_coord_meta,
            }
            if include_expansion_source:
                item["expansion_source"] = exp_src
            item["valid_from"] = chk.valid_from.isoformat()
            item["valid_to"] = chk.valid_to.isoformat() if chk.valid_to else None
            item["relevance_score"] = round(float(score), 3)
            out.append(item)
        return out

    @staticmethod
    def assemble_entities_output(
        scored_entities: list[tuple[EntityRecord, float]],
        required_entity_ids: set[str],
        all_entities_map: dict[str, EntityRecord],
        *,
        include_score: bool = True,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Format entity list strictly without `cert_no_cipher` or `cert_no_hmac` (SPEC-011 §3.3)."""
        selected: list[tuple[EntityRecord, float]] = []
        seen: set[str] = set()
        for ent, sc in scored_entities:
            if ent.entity_id in required_entity_ids or sc > 0.0:
                selected.append((ent, sc))
                seen.add(ent.entity_id)
                if len(selected) >= limit:
                    break
        for eid in sorted(required_entity_ids):
            if eid not in seen and eid in all_entities_map and len(selected) < limit:
                selected.append((all_entities_map[eid], 0.500))
                seen.add(eid)

        out: list[dict[str, Any]] = []
        for ent, sc in selected:
            row: dict[str, Any] = {
                "entity_id": ent.entity_id,
                "entity_type": ent.entity_type,
                "canonical_name": ent.canonical_name,
                "cert_no_masked": ent.cert_no_masked,
                "risk_status": ent.risk_status,
                "entity_status": ent.entity_status,
            }
            if include_score:
                row["relevance_score"] = round(float(sc), 3)
            out.append(row)
        return out

    @staticmethod
    def attach_envelope_meta(ctx: ReadRequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "trace_id": ctx.trace_id,
            "graph_lsn": ctx.graph_lsn,
            "doc_lsn": ctx.doc_lsn,
            "degraded_operators": ctx.sorted_degraded(),
            **payload,
        }
