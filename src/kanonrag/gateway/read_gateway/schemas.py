"""Pydantic input validation schemas for the 5 Read Gateway endpoints (`GW-READ` / SPEC-001 §3)."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kanonrag.core.codecs.crypto import normalize_cert_no
from kanonrag.core.domain.enums import ALL_ACTIVE_REL_TYPES, DocCategory

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_:-]{4,64}$")
_LSN_HEX_RE = re.compile(r"^[0-9A-F]{25}$")
_ALLOWED_CATS = {c.value for c in DocCategory}
_ALLOWED_RELS = set(ALL_ACTIVE_REL_TYPES)


class EvidenceRetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    seed_entity_ids: list[str] | None = Field(default=None, max_length=20)
    doc_categories: list[str] | None = None
    as_of_valid_date: str | None = None
    min_watermark_lsn: str | None = None
    top_k_chunks: int = Field(default=12, ge=1, le=50)
    top_k_facts: int = Field(default=30, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def _non_blank_query(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v

    @field_validator("session_id")
    @classmethod
    def _valid_session_id(cls, v: str | None) -> str | None:
        if v is not None and not _SESSION_ID_RE.fullmatch(v):
            raise ValueError("session_id must match ^[A-Za-z0-9_:-]{4,64}$")
        return v

    @field_validator("doc_categories")
    @classmethod
    def _valid_cats(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and any(c not in _ALLOWED_CATS for c in v):
            raise ValueError(f"doc_categories must be subset of {sorted(_ALLOWED_CATS)}")
        return v

    @field_validator("as_of_valid_date")
    @classmethod
    def _valid_date(cls, v: str | None) -> str | None:
        if v is not None:
            date.fromisoformat(v)
        return v

    @field_validator("min_watermark_lsn")
    @classmethod
    def _valid_lsn(cls, v: str | None) -> str | None:
        if v is not None and not _LSN_HEX_RE.fullmatch(v):
            raise ValueError("min_watermark_lsn must match ^[0-9A-F]{25}$")
        return v


class EntityResolveItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mention_key: str = Field(min_length=1, max_length=64)
    entity_type: Literal["Company", "Person"] | None = None
    name: str | None = Field(default=None, min_length=1, max_length=256)
    cert_no: str | None = Field(default=None, min_length=4, max_length=64)
    co_occurring_org_entity_ids: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("cert_no")
    @classmethod
    def _valid_cert_no(cls, v: str | None) -> str | None:
        if v is not None:
            norm = normalize_cert_no(v)
            if len(norm) < 4:
                raise ValueError("Normalized cert_no must be at least 4 characters")
        return v

    @model_validator(mode="after")
    def _require_name_or_cert(self) -> EntityResolveItem:
        if not self.name and not self.cert_no:
            raise ValueError("At least one of name or cert_no must be provided")
        return self


class EntitiesResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[EntityResolveItem] = Field(min_length=1, max_length=100)
    min_watermark_lsn: str | None = None

    @field_validator("min_watermark_lsn")
    @classmethod
    def _valid_lsn(cls, v: str | None) -> str | None:
        if v is not None and not _LSN_HEX_RE.fullmatch(v):
            raise ValueError("min_watermark_lsn must match ^[0-9A-F]{25}$")
        return v


class SubgraphTraverseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_entity_ids: list[str] = Field(min_length=1, max_length=20)
    max_hops: int = Field(ge=1, le=3)
    rel_types: list[str] | None = None
    direction: Literal["OUTBOUND", "INBOUND", "BOTH"] = "BOTH"
    counterpart_entity_ids: list[str] | None = Field(default=None, max_length=50)
    max_edges: int = Field(default=200, ge=1, le=500)
    min_watermark_lsn: str | None = None

    @field_validator("rel_types")
    @classmethod
    def _valid_rels(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and any(r not in _ALLOWED_RELS for r in v):
            raise ValueError("rel_types contains unsupported relation code")
        return v

    @field_validator("min_watermark_lsn")
    @classmethod
    def _valid_lsn(cls, v: str | None) -> str | None:
        if v is not None and not _LSN_HEX_RE.fullmatch(v):
            raise ValueError("min_watermark_lsn must match ^[0-9A-F]{25}$")
        return v


class DocumentsHybridRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    doc_categories: list[str] | None = None
    filter_org_codes: list[str] | None = Field(default=None, min_length=1, max_length=50)
    doc_ids: list[str] | None = Field(default=None, min_length=1, max_length=100)
    include_topic_communities: bool = True
    expand_references: bool = True
    top_k: int = Field(default=15, ge=1, le=50)
    min_watermark_lsn: str | None = None

    @field_validator("query")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v

    @field_validator("doc_categories")
    @classmethod
    def _valid_cats(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and any(c not in _ALLOWED_CATS for c in v):
            raise ValueError("Invalid doc_category")
        return v

    @field_validator("min_watermark_lsn")
    @classmethod
    def _valid_lsn(cls, v: str | None) -> str | None:
        if v is not None and not _LSN_HEX_RE.fullmatch(v):
            raise ValueError("min_watermark_lsn must match ^[0-9A-F]{25}$")
        return v


class SnapshotHistoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_ids: list[str] = Field(min_length=1, max_length=20)
    as_of_valid_date: str
    as_of_ingested_at: str | None = None
    rel_types: list[str] | None = None
    hops: int = Field(default=1, ge=1, le=2)
    min_watermark_lsn: str | None = None

    @field_validator("as_of_valid_date")
    @classmethod
    def _valid_vdate(cls, v: str) -> str:
        date.fromisoformat(v)
        return v

    @field_validator("as_of_ingested_at")
    @classmethod
    def _valid_ingested_at(cls, v: str | None) -> str | None:
        if v is not None:
            datetime.fromisoformat(v)
        return v

    @field_validator("rel_types")
    @classmethod
    def _valid_rels(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and any(r not in _ALLOWED_RELS for r in v):
            raise ValueError("rel_types contains unsupported relation code")
        return v

    @field_validator("min_watermark_lsn")
    @classmethod
    def _valid_lsn(cls, v: str | None) -> str | None:
        if v is not None and not _LSN_HEX_RE.fullmatch(v):
            raise ValueError("min_watermark_lsn must match ^[0-9A-F]{25}$")
        return v
