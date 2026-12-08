"""Pydantic input validation schemas for the 6 Write & Governance endpoints (`GW-WRITE` / SPEC-001 §4)."""

from __future__ import annotations

import re
from datetime import date
from difflib import SequenceMatcher
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kanonrag.core.codecs.crypto import normalize_cert_no
from kanonrag.core.codecs.ids import has_internal_alias_prefix, parse_and_validate_s3_uri
from kanonrag.core.domain.enums import (
    DocCategory,
    ProvenanceType,
    VisibilityTier,
    is_safe_rel_type,
)
from kanonrag.ingestion.mod_1a_tx_writer.governance import (
    extract_sensitive_stems as _extract_sensitive_stems,
)
from kanonrag.ingestion.mod_1a_tx_writer.governance import validate_modified_candidate_fields

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BATCH_SRC_RE = re.compile(r"^[A-Za-z0-9_:-]{2,32}$")
_ALLOWED_CATS = {c.value for c in DocCategory}
_ALLOWED_PROVS = {p.value for p in ProvenanceType}
_ALLOWED_VIS = {v.value for v in VisibilityTier}


class DocumentSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=64)
    doc_title: str = Field(min_length=1, max_length=512)
    masked_doc_title: str = Field(min_length=1, max_length=256)
    doc_no: str | None = Field(default=None, max_length=128)
    doc_category: str
    provenance_type: str
    visibility_tier: str
    org_code: str = Field(min_length=2, max_length=32)
    acl_roles: list[str] = Field(default_factory=list)
    publish_date: str
    valid_from: str
    valid_to: str | None = None
    content_uri: str = Field(min_length=1, max_length=512)
    content_sha256: str
    sensitive_entity_names: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("content_uri")
    @classmethod
    def _chk_content_uri(cls, v: str) -> str:
        parse_and_validate_s3_uri(v, allowed_buckets=("kb-raw-docs",))
        return v

    @field_validator("doc_title", "masked_doc_title")
    @classmethod
    def _non_blank_titles(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Document titles must not be blank")
        if has_internal_alias_prefix(v):
            raise ValueError("Document titles cannot start with a reserved internal alias prefix")
        return v

    @field_validator("doc_no")
    @classmethod
    def _chk_doc_no(cls, v: str | None) -> str | None:
        if v is not None and has_internal_alias_prefix(v):
            raise ValueError("doc_no cannot start with a reserved internal alias prefix")
        return v

    @field_validator("doc_category")
    @classmethod
    def _chk_cat(cls, v: str) -> str:
        if v not in _ALLOWED_CATS:
            raise ValueError(f"Invalid doc_category: {v}")
        return v

    @field_validator("provenance_type")
    @classmethod
    def _chk_prov(cls, v: str) -> str:
        if v not in _ALLOWED_PROVS:
            raise ValueError(f"Invalid provenance_type: {v}")
        return v

    @field_validator("visibility_tier")
    @classmethod
    def _chk_vis(cls, v: str) -> str:
        if v not in _ALLOWED_VIS:
            raise ValueError(f"Invalid visibility_tier: {v}")
        return v

    @field_validator("content_sha256")
    @classmethod
    def _chk_sha(cls, v: str) -> str:
        if not _SHA256_RE.fullmatch(v):
            raise ValueError("content_sha256 must be 64-char lowercase hex")
        return v

    @model_validator(mode="after")
    def _chk_dates_and_mask(self) -> DocumentSubmitRequest:
        date.fromisoformat(self.publish_date)
        vf = date.fromisoformat(self.valid_from)
        if self.valid_to is not None:
            vt = date.fromisoformat(self.valid_to)
            if vt <= vf:
                raise ValueError("valid_to must be > valid_from")
        if self.visibility_tier == VisibilityTier.CROSS_ORG_CLUE.value:
            t_clean = self.doc_title.strip()
            m_clean = self.masked_doc_title.strip()
            if m_clean.lower() == t_clean.lower():
                raise ValueError(
                    "masked_doc_title must not expose raw doc_title when visibility_tier is CROSS_ORG_CLUE"
                )
            if self.doc_no and len(self.doc_no.strip()) >= 3 and self.doc_no.strip() in m_clean:
                raise ValueError(
                    "masked_doc_title must not leak doc_no when visibility_tier is CROSS_ORG_CLUE"
                )
            for raw_ent in self.sensitive_entity_names:
                ent_clean = raw_ent.strip()
                if len(ent_clean) >= 2 and ent_clean in m_clean:
                    raise ValueError(
                        f"masked_doc_title leaks explicit sensitive entity name {ent_clean!r}"
                    )
                for stem in _extract_sensitive_stems(ent_clean):
                    if stem in m_clean:
                        raise ValueError(
                            f"masked_doc_title leaks sensitive entity stem {stem!r}"
                        )
            for stem in _extract_sensitive_stems(t_clean):
                if stem in m_clean:
                    raise ValueError(
                        f"masked_doc_title leaks core proper-noun stem {stem!r} from doc_title"
                    )
            if _extract_sensitive_stems(m_clean):
                raise ValueError(
                    "masked_doc_title must not contain unmasked corporate proper names for CROSS_ORG_CLUE"
                )
            if len(t_clean) >= 6 and SequenceMatcher(None, t_clean, m_clean).ratio() >= 0.65:
                raise ValueError(
                    "masked_doc_title overlaps too closely with raw doc_title for CROSS_ORG_CLUE"
                )
        return self


class BatchEntityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str | None = Field(default=None, max_length=64)
    entity_type: Literal["Company", "Person", "PolicyDoc", "Clause"]
    canonical_name: str = Field(min_length=1, max_length=256)
    normalized_aliases: list[str] = Field(default_factory=list)
    cert_no: str | None = Field(default=None, min_length=4, max_length=64)
    risk_status: str = Field(default="正常", max_length=32)
    entity_status: Literal["VERIFIED", "PROVISIONAL"] | None = None

    @field_validator("entity_id")
    @classmethod
    def _normalize_optional_entity_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        stripped = v.strip()
        return stripped or None

    @field_validator("canonical_name")
    @classmethod
    def _forbid_internal_canonical_name(cls, v: str) -> str:
        if has_internal_alias_prefix(v):
            raise ValueError(
                "canonical_name cannot start with a reserved internal alias prefix"
            )
        return v

    @field_validator("cert_no")
    @classmethod
    def _valid_cert_no(cls, v: str | None) -> str | None:
        if v is not None:
            norm = normalize_cert_no(v)
            if len(norm) < 4:
                raise ValueError("Normalized cert_no must be at least 4 characters")
        return v

    @field_validator("normalized_aliases")
    @classmethod
    def _forbid_internal_merge_markers(cls, v: list[str]) -> list[str]:
        for al in v:
            if isinstance(al, str) and has_internal_alias_prefix(
                al, ("CHUNK_ID:", "UNINDEXED_POL:", "OWNER_ORG:")
            ):
                raise ValueError(
                    "Reserved internal alias prefixes ('CHUNK_ID:', 'UNINDEXED_POL:', 'OWNER_ORG:') are forbidden in external input"
                )
        return v

    @model_validator(mode="after")
    def _chk_entity_id_and_status(self) -> BatchEntityInput:
        cleaned_aliases: list[str] = []
        for al in self.normalized_aliases:
            if self.entity_type in ("Company", "Person"):
                if has_internal_alias_prefix(al):
                    raise ValueError(
                        f"Reserved internal alias prefixes are forbidden for {self.entity_type}"
                    )
                cleaned_aliases.append(al)
            else:
                if has_internal_alias_prefix(al, ("DOC_ID:", "CLAUSE:")):
                    stripped_al = al.strip()
                    if not stripped_al.startswith(("DOC_ID:", "CLAUSE:")):
                        raise ValueError(
                            "PolicyDoc/Clause DOC_ID:/CLAUSE: aliases must use exact ASCII uppercase prefix"
                        )
                    if stripped_al.startswith("DOC_ID:"):
                        if not stripped_al[7:].strip():
                            raise ValueError("DOC_ID: alias must include a non-empty doc_id")
                    else:
                        cls_parts = stripped_al.split(":", 2)
                        if len(cls_parts) < 2 or not cls_parts[1].strip():
                            raise ValueError("CLAUSE: alias must include a non-empty doc_id")
                    cleaned_aliases.append(stripped_al)
                else:
                    cleaned_aliases.append(al)
        self.normalized_aliases = cleaned_aliases

        if self.entity_type in ("PolicyDoc", "Clause"):
            if self.cert_no is not None:
                raise ValueError(f"{self.entity_type} entity cannot carry cert_no")
            if not (self.entity_id and self.entity_id.strip()):
                raise ValueError(f"entity_id is required when entity_type is {self.entity_type!r}")
        if self.entity_type in ("Company", "Person"):
            is_uncertified_new = self.cert_no is None and not self.entity_id
            if is_uncertified_new:
                if self.entity_status == "VERIFIED":
                    raise ValueError(
                        "Uncertified entity without canonical entity_id must have entity_status='PROVISIONAL'"
                    )
                self.entity_status = "PROVISIONAL"
            elif self.cert_no is not None and self.entity_status is None:
                self.entity_status = "VERIFIED"
        elif self.entity_status is None:
            self.entity_status = "VERIFIED"
        return self


class BatchFactInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subj_entity_id: str | None = Field(default=None, max_length=64)
    subj_cert_no: str | None = Field(default=None, min_length=4, max_length=64)
    subj_entity_type: Literal["Company", "Person"] | None = None
    obj_entity_id: str | None = Field(default=None, max_length=64)
    obj_cert_no: str | None = Field(default=None, min_length=4, max_length=64)
    obj_entity_type: Literal["Company", "Person"] | None = None
    rel_type: str
    rel_sub_type: str = Field(default="", max_length=64)
    external_biz_key: str = Field(default="", max_length=128)
    rel_props: dict[str, Any] = Field(default_factory=dict)
    source_chunk_ids: list[str] = Field(default_factory=list)
    verbatim_quote: str | None = None
    table_cell_ref: dict[str, Any] | None = None
    authority_rank: int | None = Field(default=None, ge=1, le=100)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    report_publish_date: str | None = None
    valid_from: str
    valid_to: str | None = None
    effective_visibility_tier: str = "PUBLIC_FULL"
    owner_org_codes: list[str] = Field(default_factory=list)
    effective_acl_roles: list[str] = Field(default_factory=list)

    @field_validator("subj_entity_id", "obj_entity_id")
    @classmethod
    def _normalize_optional_endpoint_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        stripped = v.strip()
        return stripped or None

    @field_validator("subj_cert_no", "obj_cert_no")
    @classmethod
    def _valid_endpoint_cert_no(cls, v: str | None) -> str | None:
        if v is not None:
            norm = normalize_cert_no(v)
            if len(norm) < 4:
                raise ValueError("Normalized endpoint cert_no must be at least 4 characters")
        return v

    @field_validator("rel_type")
    @classmethod
    def _chk_rel(cls, v: str) -> str:
        if not is_safe_rel_type(v):
            raise ValueError(f"Invalid rel_type: {v}")
        return v

    @field_validator("effective_visibility_tier")
    @classmethod
    def _chk_vis(cls, v: str) -> str:
        if v not in _ALLOWED_VIS:
            raise ValueError(f"Invalid effective_visibility_tier: {v}")
        return v

    @model_validator(mode="after")
    def _chk_endpoints_and_dates(self) -> BatchFactInput:
        if not self.subj_entity_id and not (self.subj_cert_no and self.subj_entity_type):
            raise ValueError("Provide subj_entity_id or (subj_cert_no, subj_entity_type)")
        if not self.obj_entity_id and not (self.obj_cert_no and self.obj_entity_type):
            raise ValueError("Provide obj_entity_id or (obj_cert_no, obj_entity_type)")
        vf = date.fromisoformat(self.valid_from)
        if self.valid_to is not None:
            vt = date.fromisoformat(self.valid_to)
            if vt <= vf:
                raise ValueError("valid_to must be > valid_from")
        if self.report_publish_date is not None:
            date.fromisoformat(self.report_publish_date)
        return self


class FactsBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_source: str
    source_channel: Literal["STRUCTURED_SYNC"]
    default_authority_rank: int = Field(ge=1, le=100)
    entities: list[BatchEntityInput] = Field(default_factory=list, max_length=1000)
    facts: list[BatchFactInput] = Field(min_length=1, max_length=2000)

    @field_validator("batch_source")
    @classmethod
    def _chk_bsrc(cls, v: str) -> str:
        if not _BATCH_SRC_RE.fullmatch(v):
            raise ValueError("batch_source must match ^[A-Za-z0-9_:-]{2,32}$")
        return v


class VersionsSupersedeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    old_doc_id: str = Field(min_length=1, max_length=64)
    new_doc_id: str | None = Field(default=None, min_length=1, max_length=64)
    effective_end_date: str
    operator_id: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=256)

    @field_validator("effective_end_date")
    @classmethod
    def _chk_date(cls, v: str) -> str:
        date.fromisoformat(v)
        return v


class EdgesMaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_ids: list[str] = Field(min_length=1, max_length=200)
    is_masked: bool
    operator_id: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=256)


class EntitiesMergeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["MERGE", "SPLIT"]
    source_entity_id: str = Field(min_length=1, max_length=64)
    target_entity_id: str | None = Field(default=None, min_length=1, max_length=64)
    parent_merge_id: int | None = None
    operator_id: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def _chk_action_fields(self) -> EntitiesMergeRequest:
        if self.action_type == "MERGE" and not self.target_entity_id:
            raise ValueError("target_entity_id is required when action_type == 'MERGE'")
        if self.action_type == "SPLIT" and self.parent_merge_id is None:
            raise ValueError("parent_merge_id is required when action_type == 'SPLIT'")
        return self


class ReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: int = Field(ge=1)
    approve: bool | None = None
    decision: Literal["APPROVED", "MODIFIED", "REJECTED"] | None = None
    modified_candidate: dict[str, Any] | None = None
    operator_id: str | None = Field(default=None, min_length=1, max_length=64)
    reviewer_id: str | None = Field(default=None, min_length=1, max_length=64)
    reason: str | None = Field(default=None, min_length=1, max_length=256)
    review_note: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def _chk_review_decision_contract(self) -> ReviewDecisionRequest:
        if self.approve is None and self.decision is None:
            raise ValueError("Either 'decision' or 'approve' must be supplied")
        if self.approve is not None and self.decision is not None:
            if self.approve and self.decision == "REJECTED":
                raise ValueError("Conflicting 'approve=True' and 'decision=\"REJECTED\"'")
            if not self.approve and self.decision in ("APPROVED", "MODIFIED"):
                raise ValueError(f"Conflicting 'approve=False' and 'decision={self.decision!r}'")

        op_val = (self.operator_id or "").strip() or (self.reviewer_id or "").strip()
        if not op_val:
            raise ValueError("At least one non-empty 'operator_id' or 'reviewer_id' is required")

        note_val = (self.reason or "").strip() or (self.review_note or "").strip()
        if not note_val:
            raise ValueError("At least one non-empty 'reason' or 'review_note' is required")

        eff_decision = self.decision
        if eff_decision is None:
            eff_decision = (
                ("MODIFIED" if self.modified_candidate is not None else "APPROVED")
                if self.approve
                else "REJECTED"
            )
        if self.modified_candidate is not None:
            if eff_decision == "REJECTED":
                raise ValueError("modified_candidate cannot be supplied when rejecting a review")
            if self.decision == "APPROVED":
                raise ValueError("Use decision='MODIFIED' when supplying modified_candidate")
            validate_modified_candidate_fields(self.modified_candidate)

        self.operator_id = self.operator_id or op_val
        self.reviewer_id = self.reviewer_id or op_val
        self.reason = self.reason or note_val
        self.review_note = self.review_note or note_val
        return self
