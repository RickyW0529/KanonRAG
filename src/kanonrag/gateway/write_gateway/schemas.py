"""Pydantic input validation schemas for the 6 Write & Governance endpoints (`GW-WRITE` / SPEC-001 §4)."""

from __future__ import annotations

import re
from datetime import date
from difflib import SequenceMatcher
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kanonrag.core.codecs.crypto import normalize_cert_no
from kanonrag.core.codecs.ids import parse_and_validate_s3_uri
from kanonrag.core.domain.enums import (
    DocCategory,
    ProvenanceType,
    VisibilityTier,
    is_safe_rel_type,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BATCH_SRC_RE = re.compile(r"^[A-Za-z0-9_:-]{2,32}$")
_COMPANY_SUFFIX_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9]{2,24}?)(?:股份有限公司|有限责任公司|集团有限公司|控股有限公司|有限公司|集团)"
)
_ABOUT_PROPER_RE = re.compile(
    r"关于([\u4e00-\u9fffA-Za-z0-9]{2,20}?)(?:项目|授信|贷款|担保|尽调|稽核|调查|风险|违约|的)"
)
_GENERIC_STEMS = frozenset({"企业", "公司", "客户", "机构", "商业银行", "本行", "关联方", "集团授信"})
_ALLOWED_CATS = {c.value for c in DocCategory}
_ALLOWED_PROVS = {p.value for p in ProvenanceType}
_ALLOWED_VIS = {v.value for v in VisibilityTier}


def _extract_sensitive_stems(text: str) -> list[str]:
    stems: list[str] = []
    for rx in (_COMPANY_SUFFIX_RE, _ABOUT_PROPER_RE):
        for m in rx.finditer(text):
            cand = m.group(1).strip()
            for prefix in ("关于", "针对", "对"):
                if cand.startswith(prefix) and len(cand) - len(prefix) >= 2:
                    cand = cand[len(prefix) :]
            if len(cand) >= 2 and not cand.startswith("某") and cand not in _GENERIC_STEMS:
                stems.append(cand)
                if len(cand) >= 4:
                    stems.append(cand[:4])
    return stems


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

    @field_validator("cert_no")
    @classmethod
    def _valid_cert_no(cls, v: str | None) -> str | None:
        if v is not None:
            norm = normalize_cert_no(v)
            if len(norm) < 4:
                raise ValueError("Normalized cert_no must be at least 4 characters")
        return v

    @model_validator(mode="after")
    def _chk_entity_id_and_status(self) -> BatchEntityInput:
        if self.entity_type in ("PolicyDoc", "Clause") and not (
            self.entity_id and self.entity_id.strip()
        ):
            raise ValueError(f"entity_id is required when entity_type is {self.entity_type!r}")
        if self.entity_type in ("Company", "Person"):
            is_uncertified_new_or_prov = self.cert_no is None and (
                not self.entity_id or self.entity_id.startswith("ent_prov_")
            )
            if is_uncertified_new_or_prov:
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
            if len(self.modified_candidate) == 0:
                raise ValueError("modified_candidate must be a non-empty JSON object")
            if eff_decision == "REJECTED":
                raise ValueError("modified_candidate cannot be supplied when rejecting a review")
            if self.decision == "APPROVED":
                raise ValueError("Use decision='MODIFIED' when supplying modified_candidate")
            forbidden_acl = {
                "effective_visibility_tier",
                "owner_org_codes",
                "effective_acl_roles",
            } & set(self.modified_candidate.keys())
            if forbidden_acl:
                raise ValueError(
                    f"modified_candidate cannot override ACL security fields: {sorted(forbidden_acl)}"
                )
            for ck in ("subj_cert_no", "obj_cert_no"):
                if ck in self.modified_candidate and self.modified_candidate[ck] is not None:
                    raw_c = self.modified_candidate[ck]
                    if not isinstance(raw_c, str):
                        raise ValueError(f"{ck} in modified_candidate must be a string")
                    norm_c = normalize_cert_no(raw_c)
                    if not (4 <= len(norm_c) <= 64):
                        raise ValueError(
                            f"Normalized {ck} in modified_candidate must be 4..64 characters"
                        )
            for tk in ("subj_type", "obj_type"):
                if (
                    tk in self.modified_candidate
                    and self.modified_candidate[tk] is not None
                    and self.modified_candidate[tk]
                    not in ("Company", "Person", "PolicyDoc", "Clause")
                ):
                    raise ValueError(
                        f"Invalid {tk} in modified_candidate: {self.modified_candidate[tk]!r}"
                    )
            if "rel_type" in self.modified_candidate:
                rt = self.modified_candidate["rel_type"]
                if not isinstance(rt, str) or not is_safe_rel_type(rt):
                    raise ValueError(f"Invalid rel_type in modified_candidate: {rt!r}")
            if (
                "rel_props" in self.modified_candidate
                and self.modified_candidate["rel_props"] is not None
                and not isinstance(self.modified_candidate["rel_props"], dict)
            ):
                raise ValueError("rel_props in modified_candidate must be a JSON object")
            if (
                "authority_rank" in self.modified_candidate
                and self.modified_candidate["authority_rank"] is not None
            ):
                ar = self.modified_candidate["authority_rank"]
                if isinstance(ar, bool) or not isinstance(ar, int) or not (1 <= ar <= 100):
                    raise ValueError("authority_rank in modified_candidate must be an integer 1..100")
            if (
                "valid_from" in self.modified_candidate
                and self.modified_candidate["valid_from"] is not None
            ):
                vf_m = date.fromisoformat(str(self.modified_candidate["valid_from"]).strip()[:10])
                if (
                    "valid_to" in self.modified_candidate
                    and self.modified_candidate["valid_to"] is not None
                ):
                    vt_m = date.fromisoformat(str(self.modified_candidate["valid_to"]).strip()[:10])
                    if vt_m <= vf_m:
                        raise ValueError("valid_to must be > valid_from in modified_candidate")
            elif (
                "valid_to" in self.modified_candidate
                and self.modified_candidate["valid_to"] is not None
            ):
                date.fromisoformat(str(self.modified_candidate["valid_to"]).strip()[:10])

        self.operator_id = self.operator_id or op_val
        self.reviewer_id = self.reviewer_id or op_val
        self.reason = self.reason or note_val
        self.review_note = self.review_note or note_val
        return self
