"""Pydantic input validation schemas for the 5 Write & Governance endpoints (`GW-WRITE` / SPEC-001 §4)."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kanonrag.core.codecs.crypto import normalize_cert_no
from kanonrag.core.domain.enums import (
    ALL_ACTIVE_REL_TYPES,
    DocCategory,
    ProvenanceType,
    VisibilityTier,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BATCH_SRC_RE = re.compile(r"^[A-Za-z0-9_:-]{2,32}$")
_ALLOWED_CATS = {c.value for c in DocCategory}
_ALLOWED_PROVS = {p.value for p in ProvenanceType}
_ALLOWED_VIS = {v.value for v in VisibilityTier}
_ALLOWED_RELS = set(ALL_ACTIVE_REL_TYPES)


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

    @field_validator("doc_title", "masked_doc_title")
    @classmethod
    def _non_blank_titles(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Document titles must not be blank")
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
        if (
            self.visibility_tier == VisibilityTier.CROSS_ORG_CLUE.value
            and self.masked_doc_title.strip() == self.doc_title.strip()
        ):
            raise ValueError(
                "masked_doc_title must not expose raw doc_title when visibility_tier is CROSS_ORG_CLUE"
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
    entity_status: Literal["VERIFIED", "PROVISIONAL"] = "VERIFIED"

    @field_validator("cert_no")
    @classmethod
    def _valid_cert_no(cls, v: str | None) -> str | None:
        if v is not None:
            norm = normalize_cert_no(v)
            if len(norm) < 4:
                raise ValueError("Normalized cert_no must be at least 4 characters")
        return v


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
        if v not in _ALLOWED_RELS:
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
