"""MOD-3D 3-Tier Visibility Verification & Cross-Org Clue Field-Level Masking (SPEC-011 §3)."""

from __future__ import annotations

from typing import Any

from kanonrag.core.domain.enums import VisibilityTier
from kanonrag.core.domain.models import (
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    FactRecord,
    ReadRequestContext,
    SecurityFilterPredicate,
)
from kanonrag.storage.ports.interfaces import RelationalStorePort


class VisibilityMaskingGuard:
    """Enforces defense-in-depth authorization checks and cross-org clue field stripping."""

    def __init__(self, relational: RelationalStorePort) -> None:
        self._relational = relational
        self.sec_isolated_blocked_total: int = 0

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
                doc_title: str | None = None
                for cid in f.source_chunk_ids:
                    chk = chunk_map.get(cid)
                    if chk and chk.is_active and predicate.allow_chunk(
                        chk.visibility_tier, chk.org_code, chk.acl_roles
                    ):
                        d = doc_map.get(chk.doc_id)
                        if d:
                            doc_title = d.doc_title
                            break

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
                    entry["source_chunk_ids"] = list(f.source_chunk_ids)
                    entry["verbatim_quote"] = f.verbatim_quote
                    entry["table_cell_ref"] = f.table_cell_ref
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
