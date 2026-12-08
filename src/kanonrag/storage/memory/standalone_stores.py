"""Spec-exact standalone in-memory multi-engine storage bundle (zero-infra quickstart & deep testing)."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import heapq
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np

from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    compute_bucket_id,
    extract_marker_fact_ids,
    extract_policy_doc_ids,
    has_internal_alias_prefix,
    has_unindexed_policy_lineage,
    make_entity_id,
    normalize_policy_doc_id_aliases,
    parse_and_validate_s3_uri,
)
from kanonrag.core.codecs.lsn import (
    ZERO_LSN_HEX,
    CompositeLSN,
    compare_lsn_hex,
    encode_lsn_hex,
    int_to_pg_lsn,
    validate_lsn_hex,
)
from kanonrag.core.domain.enums import is_safe_rel_type
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import (
    DEFAULT_ONTOLOGY_RULES,
    AuditLogRecord,
    CdcEventEnvelope,
    ChunkEmbeddingRecord,
    ChunkRecord,
    CommunityRecord,
    DocumentRecord,
    EntityRecord,
    FactRecord,
    GraphEmbeddingRecord,
    IdempotencyRecord,
    MergeLineageRecord,
    OntologySchemaRule,
    ReviewQueueRecord,
    SecurityFilterPredicate,
    StepJournalRecord,
)
from kanonrag.storage.ports.interfaces import (
    GraphEdgeView,
    StorageBundle,
    WatermarkAdvanceResult,
)


def _dates_overlap(a_from: date, a_to: date | None, b_from: date, b_to: date | None) -> bool:
    a_end = a_to or date.max
    b_end = b_to or date.max
    return max(a_from, b_from) < min(a_end, b_end)


def _trigrams(text: str) -> set[str]:
    padded = f"  {text.lower().strip()} "
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _trgm_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ta, tb = _trigrams(a), _trigrams(b)
    union = len(ta | tb)
    return len(ta & tb) / union if union else 0.0


_CORP_STRICT_SUFFIX_RE = re.compile(
    r"(?:控股集团有限公司|集团有限公司|控股有限公司|股份有限公司|有限责任公司|有限公司|合伙企业[（(]有限合伙[)）])$"
)
_CORP_SINGLE_QUALIFIER_RE = re.compile(
    r"(?:管理|科技|技术|网络|信息|精密|智能|产业|股权|创业|资产|资本|金融|供应链|物流|装备|制造|新材料|新能源|半导体|电子|机械|实业|商贸|贸易|投资|控股|集团)$"
)


def derive_company_stems(name: str) -> list[str]:
    """Derive unambiguous corporate-suffix-stripped stems (>= 4 chars) layer-by-layer."""
    n = name.strip()
    if len(n) < 5:
        return []
    stems: list[str] = []
    cur = _CORP_STRICT_SUFFIX_RE.sub("", n).strip()
    if len(cur) >= 4 and cur != n:
        stems.append(cur)
    for _ in range(2):
        nxt = _CORP_SINGLE_QUALIFIER_RE.sub("", cur).strip()
        if len(nxt) < 4 or nxt == cur:
            break
        if nxt not in stems and nxt != n:
            stems.append(nxt)
        cur = nxt
    return stems


class _TrackedDict(dict):  # type: ignore[type-arg]
    """dict subclass tracking structural mutations so derived indexes auto-invalidate."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.ver: int = 1

    def __deepcopy__(self, memo: dict[int, Any]) -> _TrackedDict:
        dup = _TrackedDict()
        memo[id(self)] = dup
        for k, v in self.items():
            super(_TrackedDict, dup).__setitem__(copy.deepcopy(k, memo), copy.deepcopy(v, memo))
        dup.ver = self.ver
        return dup

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        self.ver += 1

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        self.ver += 1

    def pop(self, *args: Any) -> Any:
        before = len(self)
        res = super().pop(*args)
        if len(self) != before:
            self.ver += 1
        return res

    def popitem(self) -> tuple[Any, Any]:
        res = super().popitem()
        self.ver += 1
        return res

    def clear(self) -> None:
        if len(self) > 0:
            super().clear()
            self.ver += 1

    def update(self, *args: Any, **kwargs: Any) -> None:
        super().update(*args, **kwargs)
        self.ver += 1

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            self.ver += 1
        return super().setdefault(key, default)


class _StandaloneTx:
    """ACID transactional workspace with COW tables, secondary indexes, and constraint checking on commit."""

    def __init__(self, store: InMemoryRelationalStore, tx_lsn_int: int) -> None:
        self._store = store
        self._tli = 1
        self._lsn_str = int_to_pg_lsn(tx_lsn_int)
        self.entities: dict[str, EntityRecord] = _TrackedDict(store.entities)
        self.facts: dict[str, FactRecord] = _TrackedDict(store.facts)
        self.lineages: dict[int, MergeLineageRecord] = _TrackedDict(store.lineages)
        self.documents: dict[str, DocumentRecord] = _TrackedDict(store.documents)
        self.chunks: dict[str, ChunkRecord] = _TrackedDict(store.chunks)
        self.reviews: dict[int, ReviewQueueRecord] = _TrackedDict(store.reviews)
        self.idempotency: dict[tuple[date, str], IdempotencyRecord] = _TrackedDict(store.idempotency)
        self.step_journals: dict[tuple[str, str, str], StepJournalRecord] = _TrackedDict(
            store.step_journals
        )
        self.staged_cdc: list[CdcEventEnvelope] = []
        self.tx_ops_log: list[str] = []
        self._max_seq = 0
        self._ent_idx_ver = -1
        self._by_cert: dict[tuple[str, str], set[str]] = {}
        self._by_name: dict[tuple[str, str], set[str]] = {}
        self._fact_idx_ver = -1
        self._fact_by_ent: dict[str, set[str]] = {}
        self._fact_by_chunk: dict[str, set[str]] = {}
        self._fact_by_non_excl: dict[tuple[str, str, str, str, str, date], set[str]] = {}

    def _index_entity_row(self, e: EntityRecord) -> None:
        if e.cert_no_hmac:
            self._by_cert.setdefault((e.entity_type, e.cert_no_hmac), set()).add(e.entity_id)
        if e.entity_status != "MERGED" and not has_internal_alias_prefix(e.canonical_name):
            self._by_name.setdefault((e.entity_type, e.canonical_name), set()).add(e.entity_id)
            for al in e.normalized_aliases:
                if not has_internal_alias_prefix(al):
                    self._by_name.setdefault((e.entity_type, al), set()).add(e.entity_id)

    def _unindex_entity_row(self, e: EntityRecord) -> None:
        if e.cert_no_hmac:
            s = self._by_cert.get((e.entity_type, e.cert_no_hmac))
            if s:
                s.discard(e.entity_id)
        s_cn = self._by_name.get((e.entity_type, e.canonical_name))
        if s_cn:
            s_cn.discard(e.entity_id)
        for al in e.normalized_aliases:
            s_al = self._by_name.get((e.entity_type, al))
            if s_al:
                s_al.discard(e.entity_id)

    def _ensure_tx_ent_idx(self) -> None:
        cur_ver = getattr(self.entities, "ver", -1)
        if self._ent_idx_ver == cur_ver and cur_ver != -1:
            return
        self._by_cert.clear()
        self._by_name.clear()
        for e in self.entities.values():
            self._index_entity_row(e)
        self._ent_idx_ver = cur_ver

    def _index_fact_row(self, f: FactRecord) -> None:
        self._fact_by_ent.setdefault(f.subj_entity_id, set()).add(f.fact_id)
        self._fact_by_ent.setdefault(f.obj_entity_id, set()).add(f.fact_id)
        for cid in f.source_chunk_ids:
            self._fact_by_chunk.setdefault(cid, set()).add(f.fact_id)
        if not f.is_masked:
            sig = (
                f.subj_entity_id,
                f.obj_entity_id,
                f.rel_type,
                f.rel_sub_type,
                f.external_biz_key,
                f.valid_from,
            )
            self._fact_by_non_excl.setdefault(sig, set()).add(f.fact_id)

    def _unindex_fact_row(self, f: FactRecord) -> None:
        for eid in (f.subj_entity_id, f.obj_entity_id):
            s = self._fact_by_ent.get(eid)
            if s:
                s.discard(f.fact_id)
        for cid in f.source_chunk_ids:
            sc = self._fact_by_chunk.get(cid)
            if sc:
                sc.discard(f.fact_id)
        sig = (
            f.subj_entity_id,
            f.obj_entity_id,
            f.rel_type,
            f.rel_sub_type,
            f.external_biz_key,
            f.valid_from,
        )
        sn = self._fact_by_non_excl.get(sig)
        if sn:
            sn.discard(f.fact_id)

    def _ensure_tx_fact_idx(self) -> None:
        cur_ver = getattr(self.facts, "ver", -1)
        if self._fact_idx_ver == cur_ver and cur_ver != -1:
            return
        self._fact_by_ent.clear()
        self._fact_by_chunk.clear()
        self._fact_by_non_excl.clear()
        for f in self.facts.values():
            self._index_fact_row(f)
        self._fact_idx_ver = cur_ver

    def allocate_lsn(self, tx_op_seq: int) -> tuple[int, str, int, str]:
        if tx_op_seq > self._max_seq and tx_op_seq < 0xFFFFF:
            self._max_seq = tx_op_seq
        return self._tli, self._lsn_str, tx_op_seq, encode_lsn_hex(self._tli, self._lsn_str, tx_op_seq)

    @property
    def commit_lsn_hex(self) -> str:
        return encode_lsn_hex(self._tli, self._lsn_str, max(self._max_seq, 1))

    def validate_physical_constraints(self) -> None:
        # 1. Entity merge pointer constraint & active cert_no_hmac uniqueness (skip when untouched)
        if getattr(self.entities, "ver", 2) > 1:
            active_certs: set[tuple[str, str]] = set()
            for ent in self.entities.values():
                if ent.entity_status == "MERGED":
                    if not ent.merged_into_id or ent.merged_into_id == ent.entity_id:
                        raise KanonError(
                            code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                            message=f"chk_ent_merge_ptr violated for {ent.entity_id}",
                        )
                else:
                    if ent.merged_into_id is not None:
                        raise KanonError(
                            code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                            message=f"Non-MERGED entity {ent.entity_id} cannot carry merged_into_id",
                        )
                    if ent.cert_no_hmac:
                        key = (ent.entity_type, ent.cert_no_hmac)
                        if key in active_certs:
                            raise KanonError(
                                code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                                message=f"Duplicate active cert_no_hmac for {ent.entity_type}",
                            )
                        active_certs.add(key)

        # 2. Canonical fact constraints (skip when facts untouched in this transaction)
        if getattr(self.facts, "ver", 2) <= 1:
            return

        target_groups: dict[tuple[str, str], list[FactRecord]] = {}
        sym_ep_groups: dict[tuple[str, str, str], list[FactRecord]] = {}
        for f in self.facts.values():
            if f.valid_to is not None and f.valid_to <= f.valid_from:
                raise KanonError(
                    code=ErrorCode.INVALID_ARGUMENT,
                    message=f"valid_to ({f.valid_to}) must be > valid_from ({f.valid_from})",
                )
            if f.exclusivity_mode == "SYMMETRIC_EXCLUSIVE" and f.subj_entity_id >= f.obj_entity_id:
                raise KanonError(
                    code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                    message=f"SYMMETRIC_EXCLUSIVE requires subj_entity_id < obj_entity_id ({f.fact_id})",
                )
            if not f.is_masked:
                if f.exclusivity_mode == "TARGET_EXCLUSIVE":
                    target_groups.setdefault((f.obj_entity_id, f.rel_type), []).append(f)
                elif f.exclusivity_mode == "SYMMETRIC_EXCLUSIVE":
                    sym_ep_groups.setdefault((f.rel_type, f.rel_sub_type, f.subj_entity_id), []).append(f)
                    if f.obj_entity_id != f.subj_entity_id:
                        sym_ep_groups.setdefault((f.rel_type, f.rel_sub_type, f.obj_entity_id), []).append(f)

        for grp in target_groups.values():
            if len(grp) > 1:
                grp.sort(key=lambda x: x.valid_from)
                for i in range(len(grp) - 1):
                    if _dates_overlap(
                        grp[i].valid_from, grp[i].valid_to, grp[i + 1].valid_from, grp[i + 1].valid_to
                    ):
                        raise KanonError(
                            code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                            message="TARGET_EXCLUSIVE temporal overlap violation",
                            details={"conflicting_fact_ids": [grp[i].fact_id, grp[i + 1].fact_id]},
                        )

        for grp in sym_ep_groups.values():
            if len(grp) > 1:
                grp.sort(key=lambda x: x.valid_from)
                for i in range(len(grp) - 1):
                    if _dates_overlap(
                        grp[i].valid_from, grp[i].valid_to, grp[i + 1].valid_from, grp[i + 1].valid_to
                    ):
                        raise KanonError(
                            code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                            message="SYMMETRIC_EXCLUSIVE temporal overlap violation",
                            details={"conflicting_fact_ids": [grp[i].fact_id, grp[i + 1].fact_id]},
                        )

    async def lock_entities_ascending(self, entity_ids: list[str]) -> dict[str, EntityRecord]:
        sorted_ids = sorted(set(entity_ids))
        self.tx_ops_log.append(f"LOCK_ENTITIES:{','.join(sorted_ids)}")
        out: dict[str, EntityRecord] = {}
        for eid in sorted_ids:
            if eid in self.entities:
                out[eid] = copy.deepcopy(self.entities[eid])
        return out

    async def get_entity(self, entity_id: str) -> EntityRecord | None:
        ent = self.entities.get(entity_id)
        return copy.deepcopy(ent) if ent is not None else None

    async def find_entity_by_cert_hmac(self, entity_type: str, cert_no_hmac: str) -> EntityRecord | None:
        if getattr(self.entities, "ver", -1) == 1:
            return await self._store.find_entity_by_cert_hmac_ro(entity_type, cert_no_hmac)
        self._ensure_tx_ent_idx()
        eids = self._by_cert.get((entity_type, cert_no_hmac))
        if not eids:
            return None
        matches = [self.entities[eid] for eid in eids if eid in self.entities]
        if not matches:
            return None
        matches.sort(key=lambda e: e.entity_status != "MERGED", reverse=True)
        return copy.deepcopy(matches[0])

    async def find_entities_by_name_or_alias(
        self, entity_type: str, norm_name: str
    ) -> list[EntityRecord]:
        if not norm_name or has_internal_alias_prefix(norm_name):
            return []
        if getattr(self.entities, "ver", -1) == 1:
            return await self._store.find_entities_by_name_or_alias_ro(entity_type, norm_name)
        self._ensure_tx_ent_idx()
        eids = self._by_name.get((entity_type, norm_name))
        if not eids:
            return []
        return [
            copy.deepcopy(self.entities[eid])
            for eid in sorted(eids)
            if eid in self.entities and self.entities[eid].entity_status != "MERGED"
        ]

    async def find_policy_entities_by_doc_id(self, doc_id: str) -> list[EntityRecord]:
        if not doc_id:
            return []
        pol_eid = make_entity_id("PolicyDoc", doc_id=doc_id)
        return [
            copy.deepcopy(e)
            for e in self.entities.values()
            if e.entity_type in ("PolicyDoc", "Clause")
            and e.entity_status != "MERGED"
            and (
                (e.entity_type == "PolicyDoc" and e.entity_id == pol_eid)
                or doc_id in extract_policy_doc_ids(e.normalized_aliases)
            )
        ]

    async def find_downstream_merged_entities(self, target_entity_id: str) -> list[EntityRecord]:
        return [
            copy.deepcopy(e)
            for e in self.entities.values()
            if e.merged_into_id == target_entity_id
        ]

    async def insert_entity_if_absent(self, entity: EntityRecord) -> None:
        self.tx_ops_log.append(f"INSERT_IF_ABSENT:{entity.entity_id}")
        if entity.entity_id not in self.entities:
            stored = copy.deepcopy(entity)
            if stored.entity_type in ("PolicyDoc", "Clause"):
                stored.normalized_aliases = normalize_policy_doc_id_aliases(
                    stored.normalized_aliases
                )
                entity.normalized_aliases = list(stored.normalized_aliases)
            prev_ver = getattr(self.entities, "ver", -1)
            self.entities[entity.entity_id] = stored
            if self._ent_idx_ver == prev_ver and prev_ver != -1:
                self._index_entity_row(stored)
                self._ent_idx_ver = getattr(self.entities, "ver", -1)

    async def upsert_entity(self, entity: EntityRecord) -> None:
        self.tx_ops_log.append(f"UPSERT_ENTITY:{entity.entity_id}")
        stored = copy.deepcopy(entity)
        if stored.entity_type in ("PolicyDoc", "Clause"):
            stored.normalized_aliases = normalize_policy_doc_id_aliases(
                stored.normalized_aliases
            )
            entity.normalized_aliases = list(stored.normalized_aliases)
        existing = self.entities.get(entity.entity_id)
        if existing:
            if stored.cert_no_hmac is None:
                stored.cert_no_hmac = existing.cert_no_hmac
            if stored.cert_no_cipher is None:
                stored.cert_no_cipher = existing.cert_no_cipher
            if stored.cert_no_masked is None:
                stored.cert_no_masked = existing.cert_no_masked
        prev_ver = getattr(self.entities, "ver", -1)
        self.entities[entity.entity_id] = stored
        if self._ent_idx_ver == prev_ver and prev_ver != -1:
            if existing is not None:
                self._unindex_entity_row(existing)
            self._index_entity_row(stored)
            self._ent_idx_ver = getattr(self.entities, "ver", -1)

    async def get_fact(self, fact_id: str) -> FactRecord | None:
        f = self.facts.get(fact_id)
        return copy.deepcopy(f) if f is not None else None

    async def find_non_exclusive_fact(
        self,
        fact_id: str,
        subj_id: str,
        obj_id: str,
        rel_type: str,
        rel_sub_type: str,
        external_biz_key: str,
        valid_from: date,
    ) -> FactRecord | None:
        if fact_id in self.facts and not self.facts[fact_id].is_masked:
            return copy.deepcopy(self.facts[fact_id])
        sig = (subj_id, obj_id, rel_type, rel_sub_type, external_biz_key, valid_from)
        if getattr(self.facts, "ver", -1) == 1:
            fids = self._store._ensure_fact_idx()["by_non_excl"].get(sig)
            if fids:
                for fid in fids:
                    f = self.facts.get(fid)
                    if f is not None and not f.is_masked:
                        return copy.deepcopy(f)
        else:
            self._ensure_tx_fact_idx()
            fids_set = self._fact_by_non_excl.get(sig)
            if fids_set:
                for fid in fids_set:
                    f = self.facts.get(fid)
                    if f is not None and not f.is_masked:
                        return copy.deepcopy(f)
        if fact_id in self.facts:
            return copy.deepcopy(self.facts[fact_id])
        return None

    async def list_exclusive_scope_facts(
        self,
        exclusivity_mode: str,
        subj_id: str,
        obj_id: str,
        rel_type: str,
        rel_sub_type: str,
    ) -> list[FactRecord]:
        if getattr(self.facts, "ver", -1) == 1:
            by_ent = self._store._ensure_fact_idx()["by_ent"]
            if exclusivity_mode == "TARGET_EXCLUSIVE":
                cand_ids = set(by_ent.get(obj_id, ()))
            else:
                cand_ids = set(by_ent.get(subj_id, ())) | set(by_ent.get(obj_id, ()))
        else:
            self._ensure_tx_fact_idx()
            if exclusivity_mode == "TARGET_EXCLUSIVE":
                cand_ids = set(self._fact_by_ent.get(obj_id, ()))
            else:
                cand_ids = set(self._fact_by_ent.get(subj_id, ())) | set(
                    self._fact_by_ent.get(obj_id, ())
                )
        if exclusivity_mode == "TARGET_EXCLUSIVE":
            return [
                copy.deepcopy(self.facts[fid])
                for fid in cand_ids
                if fid in self.facts
                and not self.facts[fid].is_masked
                and self.facts[fid].obj_entity_id == obj_id
                and self.facts[fid].rel_type == rel_type
            ]
        return [
            copy.deepcopy(self.facts[fid])
            for fid in cand_ids
            if fid in self.facts
            and not self.facts[fid].is_masked
            and self.facts[fid].rel_type == rel_type
            and self.facts[fid].rel_sub_type == rel_sub_type
        ]

    async def list_facts_for_entity(self, entity_id: str) -> list[FactRecord]:
        if getattr(self.facts, "ver", -1) == 1:
            cand_ids = self._store._ensure_fact_idx()["by_ent"].get(entity_id, ())
        else:
            self._ensure_tx_fact_idx()
            cand_ids = self._fact_by_ent.get(entity_id, ())
        return [
            copy.deepcopy(self.facts[fid])
            for fid in cand_ids
            if fid in self.facts
        ]

    async def list_active_facts_referencing_chunks(self, chunk_ids: list[str]) -> list[FactRecord]:
        return await self.list_facts_referencing_chunks(chunk_ids, active_only=True)

    async def list_facts_referencing_chunks(
        self, chunk_ids: list[str], *, active_only: bool = False
    ) -> list[FactRecord]:
        cset = set(chunk_ids)
        if not cset:
            return []
        cand_ids: set[str] = set()
        if getattr(self.facts, "ver", -1) == 1:
            by_chk = self._store._ensure_fact_idx()["by_chunk"]
            for cid in cset:
                cand_ids.update(by_chk.get(cid, ()))
        else:
            self._ensure_tx_fact_idx()
            for cid in cset:
                cand_ids.update(self._fact_by_chunk.get(cid, ()))
        return [
            copy.deepcopy(self.facts[fid])
            for fid in cand_ids
            if fid in self.facts
            and not self.facts[fid].is_masked
            and (not active_only or self.facts[fid].valid_to is None)
        ]

    async def upsert_fact(self, fact: FactRecord) -> None:
        existing = self.facts.get(fact.fact_id)
        stored = copy.deepcopy(fact)
        prev_ver = getattr(self.facts, "ver", -1)
        self.facts[fact.fact_id] = stored
        if self._fact_idx_ver == prev_ver and prev_ver != -1:
            if existing is not None:
                self._unindex_fact_row(existing)
            self._index_fact_row(stored)
            self._fact_idx_ver = getattr(self.facts, "ver", -1)

    async def insert_merge_lineage(
        self,
        action_type: str,
        source_entity_id: str,
        target_entity_id: str,
        affected_fact_ids: list[str],
        prev_entity_status: str,
        parent_merge_id: int | None,
        operator_id: str,
        reason: str,
        commit_lsn: str,
    ) -> MergeLineageRecord:
        lid = self._store.next_lineage_id()
        rec = MergeLineageRecord(
            lineage_id=lid,
            action_type=action_type,
            source_entity_id=source_entity_id,
            target_entity_id=target_entity_id,
            affected_fact_ids=list(affected_fact_ids),
            prev_entity_status=prev_entity_status,
            parent_merge_id=parent_merge_id,
            operator_id=operator_id,
            reason=reason,
            commit_lsn=commit_lsn,
            created_at=datetime.now(UTC),
        )
        self.lineages[lid] = rec
        return copy.deepcopy(rec)

    async def get_merge_lineage(self, lineage_id: int) -> MergeLineageRecord | None:
        rec = self.lineages.get(lineage_id)
        return copy.deepcopy(rec) if rec is not None else None

    async def has_split_for_merge(self, parent_merge_id: int) -> bool:
        return any(
            r.action_type == "SPLIT" and r.parent_merge_id == parent_merge_id
            for r in self.lineages.values()
        )

    async def find_latest_merge_for_source(self, source_entity_id: str) -> MergeLineageRecord | None:
        split_parents = {
            r.parent_merge_id for r in self.lineages.values() if r.action_type == "SPLIT"
        }
        cands = [
            r
            for r in self.lineages.values()
            if r.action_type == "MERGE"
            and r.source_entity_id == source_entity_id
            and r.lineage_id not in split_parents
        ]
        if not cands:
            return None
        cands.sort(key=lambda r: r.lineage_id, reverse=True)
        return copy.deepcopy(cands[0])

    async def get_document(self, doc_id: str) -> DocumentRecord | None:
        doc = self.documents.get(doc_id)
        return copy.deepcopy(doc) if doc is not None else None

    async def get_document_ro(self, doc_id: str) -> DocumentRecord | None:
        doc = self.documents.get(doc_id)
        return copy.deepcopy(doc) if doc is not None else None

    async def find_document_by_policy_entity_id(self, entity_id: str) -> DocumentRecord | None:
        if entity_id.startswith("ent_doc_"):
            for d in self.documents.values():
                if make_entity_id("PolicyDoc", doc_id=d.doc_id) == entity_id:
                    return copy.deepcopy(d)
        elif entity_id.startswith("ent_cls_"):
            for c in self.chunks.values():
                if make_entity_id("Clause", doc_id=c.doc_id, section_path=c.section_path) == entity_id:
                    doc = self.documents.get(c.doc_id)
                    return copy.deepcopy(doc) if doc is not None else None
        return None

    async def find_documents_by_no_or_title(self, token: str) -> list[DocumentRecord]:
        return [
            copy.deepcopy(d)
            for d in self.documents.values()
            if d.doc_no == token or d.doc_title == token
        ]

    async def upsert_document(self, doc: DocumentRecord) -> None:
        self.documents[doc.doc_id] = copy.deepcopy(doc)

    async def list_chunks_by_doc(self, doc_id: str, active_only: bool = False) -> list[ChunkRecord]:
        return [
            copy.deepcopy(c)
            for c in self.chunks.values()
            if c.doc_id == doc_id and (not active_only or c.is_active)
        ]

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        return {
            cid: copy.deepcopy(self.chunks[cid])
            for cid in chunk_ids
            if cid in self.chunks
        }

    async def upsert_chunk(self, chunk: ChunkRecord) -> None:
        self.chunks[chunk.chunk_id] = copy.deepcopy(chunk)

    async def enqueue_review(
        self,
        doc_id: str | None,
        chunk_id: str | None,
        candidate_json: dict[str, Any],
        nli_score: float | None,
        trigger_reason: str,
    ) -> ReviewQueueRecord:
        cand_sig = hashlib.md5(
            json.dumps(candidate_json, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if doc_id and chunk_id:
            for r in self.reviews.values():
                existing_sig = hashlib.md5(
                    json.dumps(r.candidate_json, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                if r.doc_id == doc_id and r.chunk_id == chunk_id and existing_sig == cand_sig:
                    return copy.deepcopy(r)
        rid = self._store.next_review_id()
        rec = ReviewQueueRecord(
            review_id=rid,
            doc_id=doc_id,
            chunk_id=chunk_id,
            candidate_json=copy.deepcopy(candidate_json),
            nli_score=nli_score,
            trigger_reason=trigger_reason,
            status="PENDING",
            created_at=datetime.now(UTC),
        )
        self.reviews[rid] = rec
        return copy.deepcopy(rec)

    async def get_review_item(self, review_id: int) -> ReviewQueueRecord | None:
        rec = self.reviews.get(review_id)
        return copy.deepcopy(rec) if rec is not None else None

    async def update_review_status(self, review_id: int, status: str) -> None:
        if review_id in self.reviews:
            rec = copy.deepcopy(self.reviews[review_id])
            rec.status = status
            self.reviews[review_id] = rec

    async def emit_cdc_event(self, envelope: CdcEventEnvelope) -> None:
        self.staged_cdc.append(copy.deepcopy(envelope))

    async def upsert_step_journal(self, record: StepJournalRecord) -> None:
        self.step_journals[(record.doc_id, record.step_name, record.content_sha256)] = (
            copy.deepcopy(record)
        )

    async def mark_idempotency_completed(
        self,
        created_date: date,
        idempotency_key: str,
        http_status: int,
        response_json: dict[str, Any],
    ) -> None:
        key = (created_date, idempotency_key)
        if key in self.idempotency:
            rec = copy.deepcopy(self.idempotency[key])
            rec.lock_status = "COMPLETED"
            rec.http_status = http_status
            rec.response_json = copy.deepcopy(response_json)
            self.idempotency[key] = rec


class InMemoryRelationalStore:
    """In-memory implementation of all 14 relational tables with MVCC & pgvector cosine parity."""

    def __init__(self, active_model_id: str = "emb-zh-v1") -> None:
        self._lock = asyncio.Lock()
        self._idem_locks: dict[str, asyncio.Lock] = {}
        self._lsn_counter = 0x1000
        self._lineage_seq = 10000
        self._review_seq = 1

        self.ontology_rules: dict[str, OntologySchemaRule] = {
            r.rel_type: copy.deepcopy(r) for r in DEFAULT_ONTOLOGY_RULES
        }
        self.entities: dict[str, EntityRecord] = _TrackedDict()
        self.facts: dict[str, FactRecord] = _TrackedDict()
        self.lineages: dict[int, MergeLineageRecord] = _TrackedDict()
        self.documents: dict[str, DocumentRecord] = _TrackedDict()
        self.chunks: dict[str, ChunkRecord] = _TrackedDict()
        self.chunk_embeddings: dict[str, dict[str, ChunkEmbeddingRecord]] = {
            active_model_id: _TrackedDict()
        }
        self.graph_embeddings: dict[str, dict[tuple[str, str], GraphEmbeddingRecord]] = {
            active_model_id: _TrackedDict()
        }
        self.communities: dict[str, CommunityRecord] = {}
        self.idempotency: dict[tuple[date, str], IdempotencyRecord] = _TrackedDict()
        self.step_journals: dict[tuple[str, str, str], StepJournalRecord] = _TrackedDict()
        self.reviews: dict[int, ReviewQueueRecord] = _TrackedDict()
        self.audit_logs: list[AuditLogRecord] = []
        self.committed_outbox: list[CdcEventEnvelope] = []
        self._outbox_read_cursor: int = 0

        self._ent_idx_stamp: tuple[int, int] = (-1, -1)
        self._ent_idx_cache: dict[str, Any] = {}
        self._fact_idx_stamp: tuple[int, int] = (-1, -1)
        self._fact_idx_cache: dict[str, Any] = {}
        self._chunk_vec_cache: dict[
            str, tuple[int, int, list[ChunkEmbeddingRecord], np.ndarray | None]
        ] = {}
        self._graph_vec_cache: dict[
            str, tuple[int, int, dict[str, tuple[list[GraphEmbeddingRecord], np.ndarray | None]]]
        ] = {}
        self._chunk_tok_stamp: tuple[int, int] = (-1, -1)
        self._chunk_tok_sets: dict[str, frozenset[str]] = {}

        self._flush_lsn_hex: str = ZERO_LSN_HEX
        self._lsn_history: list[tuple[int, str]] = []
        self._simulated_replica_lag_lsn: str | None = None
        self.last_tx_ops_log: list[str] = []

    def set_simulated_replica_lsn(self, lsn_hex: str | None) -> None:
        self._simulated_replica_lag_lsn = lsn_hex

    def _record_flush_lsn(self, now_ms: int, lsn_hex: str) -> None:
        norm_hex = lsn_hex.strip().upper()
        if compare_lsn_hex(norm_hex, self._flush_lsn_hex) <= 0:
            return
        self._flush_lsn_hex = norm_hex
        self._lsn_history.append((now_ms, norm_hex))
        if len(self._lsn_history) > 4096:
            del self._lsn_history[:-2048]

    def record_lsn_sample_at(self, ts_ms: int, lsn_hex: str) -> None:
        self._lsn_history.append((int(ts_ms), lsn_hex))
        self._lsn_history.sort(key=lambda x: x[0])

    def current_flush_lsn_hex(self) -> str:
        return self._flush_lsn_hex

    def cutoff_lsn_hex(self, quiet_window_ms: int = 0) -> str:
        if quiet_window_ms <= 0:
            return self._flush_lsn_hex
        target_ms = int(time.time() * 1000) - int(quiet_window_ms)
        eligible = [lhex for ts, lhex in self._lsn_history if ts <= target_ms]
        return eligible[-1] if eligible else ZERO_LSN_HEX

    def replica_replay_lsn_hex(self) -> str:
        if self._simulated_replica_lag_lsn is not None:
            return self._simulated_replica_lag_lsn
        return self._flush_lsn_hex

    def next_lineage_id(self) -> int:
        self._lineage_seq += 1
        return self._lineage_seq

    def next_review_id(self) -> int:
        self._review_seq += 1
        return self._review_seq

    def drain_committed_cdc(self, max_items: int = 1000) -> list[CdcEventEnvelope]:
        batch = self.committed_outbox[self._outbox_read_cursor : self._outbox_read_cursor + max_items]
        self._outbox_read_cursor += len(batch)
        return batch

    def _ensure_ent_idx(self) -> dict[str, Any]:
        ver = getattr(self.entities, "ver", -1)
        stamp = (ver, len(self.entities))
        if ver != -1 and self._ent_idx_stamp == stamp and self._ent_idx_cache:
            return self._ent_idx_cache

        by_cert: dict[tuple[str, str], list[str]] = {}
        by_name: dict[tuple[str, str], list[str]] = {}
        by_name_any: dict[str, list[str]] = {}
        trgm_postings: dict[str, list[str]] = {}
        trgm_sets: dict[str, set[str]] = {}
        short_eids: list[str] = []
        company_terms: list[str] = []
        company_seen: set[str] = set()
        company_match_set: set[str] = set()

        for eid, e in self.entities.items():
            if e.cert_no_hmac:
                by_cert.setdefault((e.entity_type, e.cert_no_hmac), []).append(eid)
            if e.entity_status == "MERGED" or has_internal_alias_prefix(e.canonical_name):
                continue
            by_name.setdefault((e.entity_type, e.canonical_name), []).append(eid)
            by_name_any.setdefault(e.canonical_name, []).append(eid)
            tset = _trigrams(e.canonical_name)
            trgm_sets[eid] = tset
            for tg in tset:
                trgm_postings.setdefault(tg, []).append(eid)
            if len(e.canonical_name.strip()) < 3:
                short_eids.append(eid)

            for al in e.normalized_aliases:
                if not has_internal_alias_prefix(al):
                    by_name.setdefault((e.entity_type, al), []).append(eid)
                    by_name_any.setdefault(al, []).append(eid)

            if e.entity_type == "Company":
                for cand in (e.canonical_name, *e.normalized_aliases):
                    t = cand.strip()
                    if len(t) >= 2 and not t.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES):
                        company_match_set.add(t)
                        if t not in company_seen:
                            company_seen.add(t)
                            company_terms.append(t)
                        for stem in derive_company_stems(t):
                            company_match_set.add(stem)

        self._ent_idx_cache = {
            "by_cert": by_cert,
            "by_name": by_name,
            "by_name_any": by_name_any,
            "trgm_postings": trgm_postings,
            "trgm_sets": trgm_sets,
            "short_eids": short_eids,
            "company_terms": company_terms,
            "company_match_set": frozenset(company_match_set),
        }
        self._ent_idx_stamp = stamp
        return self._ent_idx_cache

    def get_company_lookup_set(self) -> frozenset[str]:
        return self._ensure_ent_idx()["company_match_set"]

    def _ensure_fact_idx(self) -> dict[str, Any]:
        ver = getattr(self.facts, "ver", -1)
        stamp = (ver, len(self.facts))
        if ver != -1 and self._fact_idx_stamp == stamp and self._fact_idx_cache:
            return self._fact_idx_cache

        by_ent: dict[str, list[str]] = {}
        by_chunk: dict[str, list[str]] = {}
        by_non_excl: dict[tuple[str, str, str, str, str, date], list[str]] = {}
        for fid, f in self.facts.items():
            by_ent.setdefault(f.subj_entity_id, []).append(fid)
            if f.obj_entity_id != f.subj_entity_id:
                by_ent.setdefault(f.obj_entity_id, []).append(fid)
            for cid in f.source_chunk_ids:
                by_chunk.setdefault(cid, []).append(fid)
            if not f.is_masked:
                sig = (
                    f.subj_entity_id,
                    f.obj_entity_id,
                    f.rel_type,
                    f.rel_sub_type,
                    f.external_biz_key,
                    f.valid_from,
                )
                by_non_excl.setdefault(sig, []).append(fid)

        self._fact_idx_cache = {
            "by_ent": by_ent,
            "by_chunk": by_chunk,
            "by_non_excl": by_non_excl,
        }
        self._fact_idx_stamp = stamp
        return self._fact_idx_cache

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[_StandaloneTx]:
        async with self._lock:
            self._lsn_counter += 0x10
            tx = _StandaloneTx(self, self._lsn_counter)
            yield tx
            tx.validate_physical_constraints()
            for attr in (
                "entities",
                "facts",
                "lineages",
                "documents",
                "chunks",
                "reviews",
                "idempotency",
                "step_journals",
            ):
                tx_tbl = getattr(tx, attr)
                tx_ver = getattr(tx_tbl, "ver", 2)
                if tx_ver > 1:
                    prev_ver = getattr(getattr(self, attr), "ver", 1)
                    tx_tbl.ver = prev_ver + tx_ver
                    setattr(self, attr, tx_tbl)
            self.committed_outbox.extend(tx.staged_cdc)
            self.last_tx_ops_log = list(tx.tx_ops_log)
            self._record_flush_lsn(int(time.time() * 1000), tx.commit_lsn_hex)

    async def acquire_idempotency_lease(
        self,
        idempotency_key: str,
        request_sha256: str,
        lease_seconds: int,
    ) -> tuple[str, IdempotencyRecord]:
        key_lock = self._idem_locks.setdefault(idempotency_key, asyncio.Lock())
        async with key_lock, self._lock:
            now = datetime.now(UTC)
            today = now.date()
            yesterday = today - timedelta(days=1)
            locked_until = now + timedelta(seconds=lease_seconds)

            rec: IdempotencyRecord | None = None
            for d in (today, yesterday):
                if (d, idempotency_key) in self.idempotency:
                    rec = self.idempotency[(d, idempotency_key)]
                    break

            if rec is None:
                new_rec = IdempotencyRecord(
                    created_date=today,
                    idempotency_key=idempotency_key,
                    request_sha256=request_sha256,
                    lock_status="IN_PROGRESS",
                    locked_until=locked_until,
                    http_status=None,
                    response_json=None,
                    created_at=now,
                )
                self.idempotency[(today, idempotency_key)] = new_rec
                return "ACQUIRED", copy.deepcopy(new_rec)

            if rec.request_sha256 != request_sha256:
                raise KanonError(
                    code=ErrorCode.IDEMPOTENCY_PAYLOAD_MISMATCH,
                    message="Idempotency-Key payload SHA-256 mismatch.",
                )

            if rec.lock_status == "COMPLETED":
                return "COMPLETED", copy.deepcopy(rec)

            if rec.locked_until > now:
                raise KanonError(
                    code=ErrorCode.IDEMPOTENCY_CONFLICT_IN_PROGRESS,
                    message="Idempotency-Key is currently held by an active execution lease.",
                    details={"locked_until": rec.locked_until.isoformat()},
                    headers={"Retry-After": "2"},
                )

            rec.locked_until = locked_until
            return "ACQUIRED", copy.deepcopy(rec)

    async def release_idempotency_lease(self, created_date: date, idempotency_key: str) -> None:
        async with self._lock:
            rec = self.idempotency.get((created_date, idempotency_key))
            if rec and rec.lock_status == "IN_PROGRESS":
                del self.idempotency[(created_date, idempotency_key)]

    async def count_active_facts(self) -> int:
        return sum(1 for f in self.facts.values() if f.valid_to is None and not f.is_masked)

    async def list_active_ontology_rules(self) -> dict[str, OntologySchemaRule]:
        return {k: copy.deepcopy(v) for k, v in self.ontology_rules.items() if v.is_active}

    async def list_all_ontology_rel_types(self) -> list[str]:
        return sorted(self.ontology_rules.keys())

    async def list_stuck_queued_documents(
        self,
        older_than: datetime,
        limit: int = 100,
        *,
        parsing_older_than: datetime | None = None,
    ) -> list[DocumentRecord]:
        stuck: list[DocumentRecord] = []
        for d in self.documents.values():
            if d.ingest_status == "QUEUED" and d.ingested_at <= older_than:
                stuck.append(copy.deepcopy(d))
            elif parsing_older_than is not None and d.ingest_status == "PARSING":
                j_times = [
                    rec.updated_at
                    for (jdid, _, jsha), rec in self.step_journals.items()
                    if jdid == d.doc_id and jsha == d.content_sha256
                ]
                last_upd = max(j_times) if j_times else d.ingested_at
                if last_upd <= parsing_older_than:
                    stuck.append(copy.deepcopy(d))
        stuck.sort(key=lambda d: d.ingested_at)
        return stuck[:limit]

    async def list_company_dictionary_terms(self, limit: int = 5000) -> list[str]:
        return list(self._ensure_ent_idx()["company_terms"][:limit])

    async def list_step_journals(self, doc_id: str, content_sha256: str) -> dict[str, StepJournalRecord]:
        return {
            rec.step_name: copy.deepcopy(rec)
            for (d, _, sha), rec in self.step_journals.items()
            if d == doc_id and sha == content_sha256
        }

    async def upsert_step_journal(self, record: StepJournalRecord) -> None:
        self.step_journals[(record.doc_id, record.step_name, record.content_sha256)] = copy.deepcopy(
            record
        )

    async def ensure_embedding_model_partition(
        self, model_id: str, *, build_indexes: bool = True
    ) -> None:
        self.chunk_embeddings.setdefault(model_id, _TrackedDict())
        self.graph_embeddings.setdefault(model_id, _TrackedDict())

    async def build_embedding_model_indexes(self, model_id: str) -> None:
        self.chunk_embeddings.setdefault(model_id, _TrackedDict())
        self.graph_embeddings.setdefault(model_id, _TrackedDict())

    async def drop_embedding_model_partition(self, model_id: str) -> None:
        self.chunk_embeddings.pop(model_id, None)
        self.graph_embeddings.pop(model_id, None)
        self._chunk_vec_cache.pop(model_id, None)
        self._graph_vec_cache.pop(model_id, None)

    @staticmethod
    def _lsn_cmp(
        tli_a: int, lsn_a: str, seq_a: int, tli_b: int, lsn_b: str, seq_b: int, allow_eq: bool
    ) -> bool:
        ca = CompositeLSN.from_parts(tli_a, lsn_a, seq_a)
        cb = CompositeLSN.from_parts(tli_b, lsn_b, seq_b)
        return ca >= cb if allow_eq else ca > cb

    async def upsert_chunk_embeddings(
        self, records: list[ChunkEmbeddingRecord], force_overwrite: bool = False
    ) -> int:
        applied = 0
        for rec in records:
            part = self.chunk_embeddings.setdefault(rec.model_id, _TrackedDict())
            cur = part.get(rec.chunk_id)
            if cur is None or self._lsn_cmp(
                rec.ver_tli,
                rec.ver_lsn,
                rec.ver_seq,
                cur.ver_tli,
                cur.ver_lsn,
                cur.ver_seq,
                force_overwrite,
            ):
                part[rec.chunk_id] = copy.deepcopy(rec)
                applied += 1
        return applied

    async def update_chunk_embedding_scalars(
        self,
        model_ids: list[str],
        chunk_id: str,
        *,
        is_active: bool | None,
        doc_category: str | None,
        org_code: str | None,
        visibility_tier: str | None,
        acl_roles: list[str] | None,
        ver_tli: int,
        ver_lsn: str,
        ver_seq: int,
        force_overwrite: bool = False,
    ) -> int:
        updated = 0
        for mid in model_ids:
            part = self.chunk_embeddings.get(mid)
            if not part or chunk_id not in part:
                continue
            cur = part[chunk_id]
            if self._lsn_cmp(
                ver_tli, ver_lsn, ver_seq, cur.ver_tli, cur.ver_lsn, cur.ver_seq, force_overwrite
            ):
                if is_active is not None:
                    cur.is_active = is_active
                if doc_category is not None:
                    cur.doc_category = doc_category
                if org_code is not None:
                    cur.org_code = org_code
                if visibility_tier is not None:
                    cur.visibility_tier = visibility_tier
                if acl_roles is not None:
                    cur.acl_roles = list(acl_roles)
                cur.ver_tli, cur.ver_lsn, cur.ver_seq = ver_tli, ver_lsn, ver_seq
                cur.updated_at = datetime.now(UTC)
                updated += 1
        return updated

    async def upsert_graph_embeddings(
        self, records: list[GraphEmbeddingRecord], force_overwrite: bool = False
    ) -> int:
        applied = 0
        for rec in records:
            part = self.graph_embeddings.setdefault(rec.model_id, _TrackedDict())
            key = (rec.target_type, rec.target_id)
            cur = part.get(key)
            if cur is None or self._lsn_cmp(
                rec.ver_tli,
                rec.ver_lsn,
                rec.ver_seq,
                cur.ver_tli,
                cur.ver_lsn,
                cur.ver_seq,
                force_overwrite,
            ):
                part[key] = copy.deepcopy(rec)
                applied += 1
        return applied

    async def update_graph_embedding_scalars(
        self,
        model_ids: list[str],
        target_type: str,
        target_id: str,
        *,
        is_active: bool | None,
        visibility_tier: str | None,
        owner_org_codes: list[str] | None,
        acl_roles: list[str] | None,
        ver_tli: int,
        ver_lsn: str,
        ver_seq: int,
        force_overwrite: bool = False,
        entity_status: str | None = None,
    ) -> int:
        updated = 0
        key = (target_type, target_id)
        for mid in model_ids:
            part = self.graph_embeddings.get(mid)
            if not part or key not in part:
                continue
            cur = part[key]
            if self._lsn_cmp(
                ver_tli, ver_lsn, ver_seq, cur.ver_tli, cur.ver_lsn, cur.ver_seq, force_overwrite
            ):
                if is_active is not None:
                    cur.is_active = is_active
                if visibility_tier is not None:
                    cur.visibility_tier = visibility_tier
                if owner_org_codes is not None:
                    cur.owner_org_codes = list(owner_org_codes)
                if acl_roles is not None:
                    cur.acl_roles = list(acl_roles)
                if entity_status is not None:
                    cur.entity_status = entity_status
                cur.ver_tli, cur.ver_lsn, cur.ver_seq = ver_tli, ver_lsn, ver_seq
                cur.updated_at = datetime.now(UTC)
                updated += 1
        return updated

    async def list_active_communities(
        self, doc_category: str | None = None, level: int | None = None
    ) -> list[CommunityRecord]:
        return [
            copy.deepcopy(c)
            for c in self.communities.values()
            if c.is_active
            and (doc_category is None or c.doc_category == doc_category)
            and (level is None or c.community_level == level)
        ]

    async def upsert_community(self, community: CommunityRecord) -> None:
        self.communities[community.community_id] = copy.deepcopy(community)

    async def replace_communities_for_category(
        self, doc_category: str, communities: list[CommunityRecord]
    ) -> None:
        keep_ids = {c.community_id for c in communities}
        for c in self.communities.values():
            if c.doc_category == doc_category and c.community_id not in keep_ids:
                c.is_active = False
        for c in communities:
            self.communities[c.community_id] = copy.deepcopy(c)

    async def remove_chunk_from_communities(self, chunk_id: str) -> int:
        touched = 0
        for c in self.communities.values():
            if c.is_active and chunk_id in c.member_chunk_ids:
                c.member_chunk_ids = [m for m in c.member_chunk_ids if m != chunk_id]
                c.rep_chunk_ids = [m for m in c.rep_chunk_ids if m != chunk_id]
                c.member_count = len(c.member_chunk_ids)
                if c.member_count == 0:
                    c.is_active = False
                elif not c.rep_chunk_ids:
                    c.rep_chunk_ids = c.member_chunk_ids[:5]
                touched += 1
        return touched

    async def get_entities_by_ids(
        self, entity_ids: list[str], use_primary: bool = False
    ) -> dict[str, EntityRecord]:
        return {
            eid: copy.deepcopy(self.entities[eid])
            for eid in entity_ids
            if eid in self.entities
        }

    async def search_entities_lexical(
        self, mention: str, entity_type: str | None = None, limit: int = 10
    ) -> list[tuple[EntityRecord, float]]:
        norm_m = mention.strip()
        if not norm_m or has_internal_alias_prefix(norm_m):
            return []

        idx = self._ensure_ent_idx()
        trgm_sets: dict[str, set[str]] = idx["trgm_sets"]
        m_trgms = _trigrams(norm_m)

        if len(norm_m) >= 3:
            cand_eids: set[str] = set(idx["short_eids"])
            cand_eids.update(idx["by_name_any"].get(norm_m, ()))
            postings: dict[str, list[str]] = idx["trgm_postings"]
            for tg in m_trgms:
                if tg in postings:
                    cand_eids.update(postings[tg])
            iter_eids = list(cand_eids)
        else:
            iter_eids = list(trgm_sets.keys())

        scored: list[tuple[EntityRecord, float]] = []
        for eid in iter_eids:
            e = self.entities.get(eid)
            if e is None or e.entity_status == "MERGED" or has_internal_alias_prefix(e.canonical_name):
                continue
            if entity_type and e.entity_type != entity_type:
                continue
            public_aliases = [
                al
                for al in e.normalized_aliases
                if not has_internal_alias_prefix(al)
            ]
            alias_exact = 1.0 if norm_m in public_aliases else 0.0
            name_exact = 1.0 if norm_m == e.canonical_name else 0.0
            if name_exact == 1.0:
                sim = 1.0
            else:
                e_trgms = trgm_sets.get(eid) or _trigrams(e.canonical_name)
                inter = len(e_trgms & m_trgms)
                union = len(e_trgms) + len(m_trgms) - inter
                sim = inter / union if union else 0.0
                # Substring boost for Chinese abbreviated company names (e.g. 华东装备集团 vs 华东装备制造集团有限公司)
                if norm_m in e.canonical_name or e.canonical_name in norm_m:
                    sim = max(sim, 0.72)
            lex = max(sim, alias_exact, name_exact)
            if lex >= 0.30:
                scored.append((e, lex))
        if len(scored) > limit:
            top_scored = heapq.nlargest(limit, scored, key=lambda x: x[1])
        else:
            scored.sort(key=lambda x: x[1], reverse=True)
            top_scored = scored
        return [(copy.deepcopy(ent_ref), sc) for ent_ref, sc in top_scored]

    async def find_entity_by_cert_hmac_ro(
        self, entity_type: str, cert_no_hmac: str, *, use_primary: bool = False
    ) -> EntityRecord | None:
        _ = use_primary
        eids = self._ensure_ent_idx()["by_cert"].get((entity_type, cert_no_hmac))
        if not eids:
            return None
        matches = [self.entities[eid] for eid in eids if eid in self.entities]
        if not matches:
            return None
        matches.sort(key=lambda e: e.entity_status != "MERGED", reverse=True)
        return copy.deepcopy(matches[0])

    async def find_entities_by_name_or_alias_ro(
        self, entity_type: str, norm_name: str, *, use_primary: bool = False
    ) -> list[EntityRecord]:
        _ = use_primary
        if not norm_name or has_internal_alias_prefix(norm_name):
            return []
        eids = self._ensure_ent_idx()["by_name"].get((entity_type, norm_name))
        if not eids:
            return []
        return [
            copy.deepcopy(self.entities[eid])
            for eid in eids
            if eid in self.entities and self.entities[eid].entity_status != "MERGED"
        ]

    async def find_policy_entities_by_doc_id_ro(
        self, doc_id: str, *, use_primary: bool = False
    ) -> list[EntityRecord]:
        _ = use_primary
        if not doc_id:
            return []
        pol_eid = make_entity_id("PolicyDoc", doc_id=doc_id)
        return [
            copy.deepcopy(e)
            for e in self.entities.values()
            if e.entity_type in ("PolicyDoc", "Clause")
            and e.entity_status != "MERGED"
            and (
                (e.entity_type == "PolicyDoc" and e.entity_id == pol_eid)
                or doc_id in extract_policy_doc_ids(e.normalized_aliases)
            )
        ]

    async def list_chunks_by_doc_ro(
        self, doc_id: str, active_only: bool = True, *, use_primary: bool = False
    ) -> list[ChunkRecord]:
        return [
            copy.deepcopy(c)
            for c in self.chunks.values()
            if c.doc_id == doc_id and (not active_only or c.is_active)
        ]

    async def find_documents_by_no_or_title_ro(
        self, token: str, *, use_primary: bool = False
    ) -> list[DocumentRecord]:
        return [
            copy.deepcopy(d)
            for d in self.documents.values()
            if d.doc_no == token or d.doc_title == token
        ]

    async def resolve_entity_chain(
        self, entity_id: str, max_hops: int = 8, *, use_primary: bool = False
    ) -> tuple[EntityRecord | None, str | None]:
        cur_id = entity_id
        redirected_from: str | None = None
        seen: set[str] = set()
        for _ in range(max_hops + 1):
            if cur_id in seen:
                raise KanonError(
                    code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
                    message=f"Cycle detected in entity merge chain at {cur_id}",
                )
            seen.add(cur_id)
            ent = self.entities.get(cur_id)
            if ent is None:
                return None, redirected_from
            if ent.entity_status != "MERGED" or not ent.merged_into_id:
                return copy.deepcopy(ent), redirected_from
            if redirected_from is None:
                redirected_from = ent.entity_id
            cur_id = ent.merged_into_id
        raise KanonError(
            code=ErrorCode.DOMAIN_CONSTRAINT_VIOLATION,
            message=f"Entity merge chain exceeded {max_hops} hops",
        )

    async def find_latest_merge_for_source_ro(
        self, source_entity_id: str, *, use_primary: bool = False
    ) -> MergeLineageRecord | None:
        _ = use_primary
        split_parents = {
            r.parent_merge_id for r in self.lineages.values() if r.action_type == "SPLIT"
        }
        cands = [
            r
            for r in self.lineages.values()
            if r.action_type == "MERGE"
            and r.source_entity_id == source_entity_id
            and r.lineage_id not in split_parents
        ]
        if not cands:
            return None
        cands.sort(key=lambda r: r.lineage_id, reverse=True)
        return copy.deepcopy(cands[0])

    async def list_facts_for_entities_ro(
        self, entity_ids: list[str], *, use_primary: bool = False
    ) -> list[FactRecord]:
        _ = use_primary
        if not entity_ids:
            return []
        by_ent = self._ensure_fact_idx()["by_ent"]
        fids: set[str] = set()
        for eid in entity_ids:
            fids.update(by_ent.get(eid, ()))
        return [copy.deepcopy(self.facts[fid]) for fid in fids if fid in self.facts]

    async def list_active_facts_referencing_chunks_ro(
        self, chunk_ids: list[str], *, use_primary: bool = False
    ) -> list[FactRecord]:
        _ = use_primary
        if not chunk_ids:
            return []
        by_chk = self._ensure_fact_idx()["by_chunk"]
        fids: set[str] = set()
        for cid in chunk_ids:
            fids.update(by_chk.get(cid, ()))
        return [
            copy.deepcopy(self.facts[fid])
            for fid in fids
            if fid in self.facts
            and self.facts[fid].valid_to is None
            and not self.facts[fid].is_masked
        ]

    async def find_active_1_to_2_hop_org_matches(
        self,
        candidate_person_ids: list[str],
        co_org_ids: list[str],
        *,
        caller_org: str | None = None,
        caller_roles: list[str] | frozenset[str] | None = None,
    ) -> list[str]:
        if not candidate_person_ids or not co_org_ids:
            return []
        role_set = set(caller_roles) if caller_roles is not None else None
        adj: dict[str, set[str]] = {}
        for f in self.facts.values():
            if f.valid_to is not None or f.is_masked:
                continue
            if f.effective_visibility_tier == "STRICT_ISOLATED":
                if caller_org is not None and caller_org not in f.owner_org_codes:
                    continue
                if role_set is not None and not role_set.intersection(f.effective_acl_roles):
                    continue
            adj.setdefault(f.subj_entity_id, set()).add(f.obj_entity_id)
            adj.setdefault(f.obj_entity_id, set()).add(f.subj_entity_id)
        org_set = set(co_org_ids)
        matched: list[str] = []
        for pid in candidate_person_ids:
            n1 = adj.get(pid, set())
            if n1 & org_set:
                matched.append(pid)
                continue
            hit_2 = any((adj.get(mid, set()) & org_set) for mid in n1)
            if hit_2:
                matched.append(pid)
        return matched

    async def has_visible_fact_for_entity(
        self, entity_id: str, predicate: SecurityFilterPredicate
    ) -> bool:
        for fid in self._ensure_fact_idx()["by_ent"].get(entity_id, ()):
            f = self.facts.get(fid)
            if f is None or f.is_masked:
                continue
            if predicate.allow_graph_or_fact(
                f.effective_visibility_tier, f.owner_org_codes, f.effective_acl_roles
            ):
                return True
        return False

    async def get_facts_by_ids(
        self, fact_ids: list[str], *, use_primary: bool = False
    ) -> dict[str, FactRecord]:
        _ = use_primary
        return {fid: copy.deepcopy(self.facts[fid]) for fid in fact_ids if fid in self.facts}

    async def query_bitemporal_facts(
        self,
        seed_entity_ids: list[str],
        candidate_fact_ids: list[str],
        as_of_valid_date: date,
        as_of_ingested_at: datetime,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
    ) -> list[tuple[FactRecord, bool]]:
        by_ent = self._ensure_fact_idx()["by_ent"]
        cand_fids: set[str] = set(candidate_fact_ids)
        for sid in seed_entity_ids:
            cand_fids.update(by_ent.get(sid, ()))
        rset = set(rel_types) if rel_types else None
        results: list[tuple[FactRecord, bool]] = []
        for fid in cand_fids:
            f = self.facts.get(fid)
            if f is None:
                continue
            if rset is not None and f.rel_type not in rset:
                continue
            if f.ingested_at > as_of_ingested_at:
                continue
            if f.valid_from > as_of_valid_date:
                continue
            if f.is_masked and (f.invalidated_at is None or f.invalidated_at <= as_of_ingested_at):
                continue
            valid_cond = (
                f.valid_to is None
                or f.valid_to > as_of_valid_date
                or (
                    not f.is_masked
                    and f.invalidated_at is not None
                    and f.invalidated_at > f.ingested_at
                    and f.invalidated_at > as_of_ingested_at
                )
            )
            if not valid_cond:
                continue
            if not predicate.allow_graph_or_fact(
                f.effective_visibility_tier, f.owner_org_codes, f.effective_acl_roles
            ):
                continue
            was_archived = (f.valid_to is not None) or f.is_masked
            results.append((copy.deepcopy(f), was_archived))
        return results

    async def query_reference_facts_for_entities(
        self, clause_or_doc_entity_ids: list[str], predicate: SecurityFilterPredicate
    ) -> list[FactRecord]:
        if not clause_or_doc_entity_ids:
            return []
        by_ent = self._ensure_fact_idx()["by_ent"]
        fids: set[str] = set()
        for eid in clause_or_doc_entity_ids:
            fids.update(by_ent.get(eid, ()))
        return [
            copy.deepcopy(self.facts[fid])
            for fid in fids
            if fid in self.facts
            and self.facts[fid].valid_to is None
            and not self.facts[fid].is_masked
            and self.facts[fid].rel_type in ("SUPPLEMENTS", "REFERS_TO")
            and predicate.auth_fact_full_detail(
                self.facts[fid].effective_visibility_tier,
                self.facts[fid].owner_org_codes,
                self.facts[fid].effective_acl_roles,
            )
        ]

    def _ensure_chunk_tok_sets(self) -> dict[str, frozenset[str]]:
        ver = getattr(self.chunks, "ver", -1)
        stamp = (ver, len(self.chunks))
        if ver != -1 and self._chunk_tok_stamp == stamp:
            return self._chunk_tok_sets
        self._chunk_tok_sets = {cid: frozenset(c.tsv_tokens) for cid, c in self.chunks.items()}
        self._chunk_tok_stamp = stamp
        return self._chunk_tok_sets

    async def search_chunks_lexical(
        self,
        query_terms: list[str],
        predicate: SecurityFilterPredicate,
        *,
        doc_categories: list[str] | None = None,
        doc_ids: list[str] | None = None,
        filter_org_codes: list[str] | None = None,
        as_of_valid_date: date | None = None,
        limit: int = 40,
    ) -> list[tuple[ChunkRecord, float]]:
        terms = [t.strip() for t in query_terms if t.strip()]
        if not terms:
            return []
        tok_sets = self._ensure_chunk_tok_sets()
        cat_set = set(doc_categories) if doc_categories else None
        did_set = set(doc_ids) if doc_ids else None
        org_set = set(filter_org_codes) if filter_org_codes else None
        acl_memo: dict[tuple[str, str, tuple[str, ...]], bool] = {}
        scored: list[tuple[ChunkRecord, float]] = []
        for cid, c in self.chunks.items():
            if as_of_valid_date is None:
                if not c.is_active:
                    continue
            else:
                if c.valid_from > as_of_valid_date or (
                    c.valid_to is not None and c.valid_to <= as_of_valid_date
                ):
                    continue
            if cat_set is not None and c.doc_category not in cat_set:
                continue
            if did_set is not None and c.doc_id not in did_set:
                continue
            if org_set is not None and c.org_code not in org_set:
                continue
            akey = (c.visibility_tier, c.org_code, tuple(c.acl_roles))
            allowed = acl_memo.get(akey)
            if allowed is None:
                allowed = predicate.allow_chunk(c.visibility_tier, c.org_code, c.acl_roles)
                acl_memo[akey] = allowed
            if not allowed:
                continue
            tok_set = tok_sets.get(cid) or frozenset(c.tsv_tokens)
            score = 0.0
            ctx_txt = c.contextualized_text
            for t in terms:
                if t in tok_set:
                    score += 1.5
                elif t in ctx_txt:
                    score += 1.0
            if score > 0.0:
                norm_score = score / (1.0 + 0.001 * len(ctx_txt))
                scored.append((c, norm_score))
        if len(scored) > limit:
            top_scored = heapq.nlargest(limit, scored, key=lambda x: x[1])
        else:
            scored.sort(key=lambda x: x[1], reverse=True)
            top_scored = scored
        return [(copy.deepcopy(chk_ref), sc) for chk_ref, sc in top_scored]

    async def estimate_chunk_vector_candidates(
        self,
        model_id: str,
        predicate: SecurityFilterPredicate,
        *,
        doc_categories: list[str] | None = None,
        filter_org_codes: list[str] | None = None,
        cap: int = 1500,
    ) -> int:
        part = self.chunk_embeddings.get(model_id, {})
        cnt = 0
        for rec in part.values():
            if not rec.is_active:
                continue
            if doc_categories and rec.doc_category not in doc_categories:
                continue
            if filter_org_codes and rec.org_code not in filter_org_codes:
                continue
            if not predicate.allow_chunk(rec.visibility_tier, rec.org_code, rec.acl_roles):
                continue
            cnt += 1
            if cnt >= cap:
                break
        return cnt

    def _get_chunk_vec_matrix(
        self, model_id: str, part: dict[str, ChunkEmbeddingRecord]
    ) -> tuple[list[ChunkEmbeddingRecord], np.ndarray | None]:
        ver = getattr(part, "ver", -1)
        cached = self._chunk_vec_cache.get(model_id)
        if ver != -1 and cached is not None and cached[0] == ver and cached[1] == len(part):
            return cached[2], cached[3]
        recs = list(part.values())
        mat: np.ndarray | None = None
        if recs:
            try:
                arr = np.asarray([r.embedding for r in recs], dtype=np.float32)
                if arr.ndim == 2:
                    mat = np.ascontiguousarray(arr)
            except (ValueError, TypeError):
                mat = None
        if ver != -1:
            self._chunk_vec_cache[model_id] = (ver, len(part), recs, mat)
        return recs, mat

    def _get_graph_vec_matrix(
        self, model_id: str, target_type: str, part: dict[tuple[str, str], GraphEmbeddingRecord]
    ) -> tuple[list[GraphEmbeddingRecord], np.ndarray | None]:
        ver = getattr(part, "ver", -1)
        cached = self._graph_vec_cache.get(model_id)
        if ver != -1 and cached is not None and cached[0] == ver and cached[1] == len(part):
            return cached[2].get(target_type, ([], None))
        by_tt: dict[str, list[GraphEmbeddingRecord]] = {"ENTITY": [], "FACT": []}
        for (tt, _), rec in part.items():
            by_tt.setdefault(tt, []).append(rec)
        built: dict[str, tuple[list[GraphEmbeddingRecord], np.ndarray | None]] = {}
        for tt, rlist in by_tt.items():
            mat: np.ndarray | None = None
            if rlist:
                try:
                    arr = np.asarray([r.embedding for r in rlist], dtype=np.float32)
                    if arr.ndim == 2:
                        mat = np.ascontiguousarray(arr)
                except (ValueError, TypeError):
                    mat = None
            built[tt] = (rlist, mat)
        if ver != -1:
            self._graph_vec_cache[model_id] = (ver, len(part), built)
        return built.get(target_type, ([], None))

    async def search_chunk_embeddings(
        self,
        model_id: str,
        query_vec: list[float],
        predicate: SecurityFilterPredicate,
        *,
        exact_scan: bool,
        doc_categories: list[str] | None = None,
        filter_org_codes: list[str] | None = None,
        limit: int = 40,
    ) -> list[tuple[str, float]]:
        _ = exact_scan
        part = self.chunk_embeddings.get(model_id, {})
        if not part:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        recs, mat = self._get_chunk_vec_matrix(model_id, part)
        cat_set = set(doc_categories) if doc_categories else None
        org_set = set(filter_org_codes) if filter_org_codes else None
        acl_memo: dict[tuple[str, str, tuple[str, ...]], bool] = {}

        if mat is not None and mat.shape[1] == q.shape[0]:
            sims = (mat @ q).tolist()
            scored: list[tuple[str, float]] = []
            for rec, sim in zip(recs, sims):
                if not rec.is_active:
                    continue
                if cat_set is not None and rec.doc_category not in cat_set:
                    continue
                if org_set is not None and rec.org_code not in org_set:
                    continue
                akey = (rec.visibility_tier, rec.org_code, tuple(rec.acl_roles))
                allowed = acl_memo.get(akey)
                if allowed is None:
                    allowed = predicate.allow_chunk(rec.visibility_tier, rec.org_code, rec.acl_roles)
                    acl_memo[akey] = allowed
                if allowed:
                    scored.append((rec.chunk_id, float(sim)))
        else:
            scored = []
            for rec in recs:
                if not rec.is_active:
                    continue
                if cat_set is not None and rec.doc_category not in cat_set:
                    continue
                if org_set is not None and rec.org_code not in org_set:
                    continue
                if not predicate.allow_chunk(rec.visibility_tier, rec.org_code, rec.acl_roles):
                    continue
                sim = float(np.dot(np.asarray(rec.embedding, dtype=np.float32), q))
                scored.append((rec.chunk_id, sim))

        if len(scored) <= limit:
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored
        return heapq.nlargest(limit, scored, key=lambda x: x[1])

    async def search_graph_embeddings(
        self,
        model_id: str,
        target_type: str,
        query_vec: list[float],
        predicate: SecurityFilterPredicate,
        *,
        rel_type_hints: list[str] | None = None,
        limit: int = 20,
    ) -> list[tuple[str, float]]:
        part = self.graph_embeddings.get(model_id, {})
        if not part:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        recs, mat = self._get_graph_vec_matrix(model_id, target_type, part)
        if not recs:
            return []
        hint_set = set(rel_type_hints) if rel_type_hints else None
        acl_memo: dict[tuple[str, tuple[str, ...], tuple[str, ...]], bool] = {}

        if mat is not None and mat.shape[1] == q.shape[0]:
            sims = (mat @ q).tolist()
            scored: list[tuple[str, float]] = []
            for rec, sim in zip(recs, sims):
                if not rec.is_active:
                    continue
                if hint_set is not None and rec.type_filter_code not in hint_set:
                    continue
                akey = (rec.visibility_tier, tuple(rec.owner_org_codes), tuple(rec.acl_roles))
                allowed = acl_memo.get(akey)
                if allowed is None:
                    allowed = predicate.allow_graph_or_fact(
                        rec.visibility_tier, rec.owner_org_codes, rec.acl_roles
                    )
                    acl_memo[akey] = allowed
                if allowed:
                    scored.append((rec.target_id, float(sim)))
        else:
            scored = []
            for rec in recs:
                if not rec.is_active:
                    continue
                if hint_set is not None and rec.type_filter_code not in hint_set:
                    continue
                if not predicate.allow_graph_or_fact(
                    rec.visibility_tier, rec.owner_org_codes, rec.acl_roles
                ):
                    continue
                sim = float(np.dot(np.asarray(rec.embedding, dtype=np.float32), q))
                scored.append((rec.target_id, sim))

        if len(scored) <= limit:
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored
        return heapq.nlargest(limit, scored, key=lambda x: x[1])

    async def search_communities(
        self,
        query_keywords: list[str],
        seed_entity_ids: list[str],
        doc_categories: list[str] | None = None,
        limit: int = 5,
    ) -> list[CommunityRecord]:
        scored: list[tuple[float, CommunityRecord]] = []
        kw_set = set(query_keywords)
        ent_set = set(seed_entity_ids)
        for c in self.communities.values():
            if not c.is_active:
                continue
            if doc_categories and c.doc_category not in doc_categories:
                continue
            kw_hits = sum(
                1 for kw in kw_set if kw in c.keyword_tags or kw in c.community_label
            )
            ent_hits = len(ent_set.intersection(c.core_entity_ids))
            s = kw_hits + 2.0 * ent_hits
            if s > 0:
                scored.append((s, copy.deepcopy(c)))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:limit]]

    async def get_chunks_map(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        return {cid: copy.deepcopy(self.chunks[cid]) for cid in chunk_ids if cid in self.chunks}

    async def get_documents_map(
        self, doc_ids: list[str], *, use_primary: bool = False
    ) -> dict[str, DocumentRecord]:
        return {
            did: copy.deepcopy(self.documents[did]) for did in doc_ids if did in self.documents
        }

    async def list_snapshot_for_backfill(
        self,
    ) -> tuple[str, list[ChunkRecord], list[EntityRecord], list[FactRecord]]:
        async with self._lock:
            snap_lsn = self._flush_lsn_hex
            chunks = [copy.deepcopy(c) for c in self.chunks.values() if c.is_active]
            ents = [copy.deepcopy(e) for e in self.entities.values() if e.entity_status != "MERGED"]
            facts = [
                copy.deepcopy(f)
                for f in self.facts.values()
                if f.valid_to is None and not f.is_masked
            ]
        return snap_lsn, chunks, ents, facts

    async def iter_snapshot_batches_for_backfill(
        self, page_size: int = 500
    ) -> AsyncIterator[tuple[str, str, list[Any], dict[str, Any]]]:
        """Yield bounded cursor pages `(kind, snap_lsn, batch, aux)` to avoid full-table OOM (#25)."""
        step = max(1, int(page_size))
        async with self._lock:
            snap_lsn = self._flush_lsn_hex
            c_ids = sorted(cid for cid, c in self.chunks.items() if c.is_active)
            e_ids = sorted(eid for eid, e in self.entities.items() if e.entity_status != "MERGED")
            f_ids = sorted(
                fid
                for fid, f in self.facts.items()
                if f.valid_to is None and not f.is_masked
            )
            c_snap = {cid: copy.deepcopy(self.chunks[cid]) for cid in c_ids}
            all_e_snap = {eid: copy.deepcopy(e) for eid, e in self.entities.items()}
            e_snap = {eid: all_e_snap[eid] for eid in e_ids}
            all_f_snap = [copy.deepcopy(f) for f in self.facts.values()]
            all_f_by_id = {f.fact_id: f for f in all_f_snap}
            f_snap = {fid: copy.deepcopy(self.facts[fid]) for fid in f_ids}
            d_snap = {did: copy.deepcopy(d) for did, d in self.documents.items()}
        yield "META", snap_lsn, [], {}
        for i in range(0, len(c_ids), step):
            yield "CHUNK", snap_lsn, [c_snap[cid] for cid in c_ids[i : i + step]], {}
        for i in range(0, len(e_ids), step):
            epage = [e_snap[eid] for eid in e_ids[i : i + step]]
            edids = {
                did
                for e in epage
                for did in extract_policy_doc_ids(e.normalized_aliases)
            }
            edocs = {did: d_snap[did] for did in edids if did in d_snap}
            need_fact_set = {
                e.entity_id
                for e in epage
                if e.entity_status == "PROVISIONAL"
                or has_unindexed_policy_lineage(e.entity_type, e.normalized_aliases, edocs)
            }
            f_by_ent: dict[str, list[FactRecord]] = {eid: [] for eid in need_fact_set}
            if need_fact_set:
                for pf in all_f_snap:
                    if pf.subj_entity_id in need_fact_set:
                        f_by_ent[pf.subj_entity_id].append(pf)
                    if pf.obj_entity_id in need_fact_set and pf.obj_entity_id != pf.subj_entity_id:
                        f_by_ent[pf.obj_entity_id].append(pf)
                for e in epage:
                    if e.entity_id not in f_by_ent:
                        continue
                    loaded_fids = {f.fact_id for f in f_by_ent[e.entity_id]}
                    for fid in extract_marker_fact_ids(e.normalized_aliases):
                        if fid not in loaded_fids and fid in all_f_by_id:
                            f_by_ent[e.entity_id].append(all_f_by_id[fid])
                            loaded_fids.add(fid)
            yield "ENTITY", snap_lsn, epage, {"docs_map": edocs, "facts_by_ent": f_by_ent}
        for i in range(0, len(f_ids), step):
            fpage = [f_snap[fid] for fid in f_ids[i : i + step]]
            ep_ids = {f.subj_entity_id for f in fpage} | {f.obj_entity_id for f in fpage}
            ep_map = {eid: all_e_snap[eid] for eid in ep_ids if eid in all_e_snap}
            pdids = {
                *(
                    did
                    for e in ep_map.values()
                    if e.entity_type in ("PolicyDoc", "Clause")
                    for did in extract_policy_doc_ids(e.normalized_aliases)
                ),
                *(
                    dv
                    for f in fpage
                    for dk in ("subj_doc_id", "obj_doc_id")
                    if isinstance((dv := (f.rel_props or {}).get(dk)), str) and dv
                ),
            }
            pdocs = {did: d_snap[did] for did in pdids if did in d_snap}
            need_f_eps = {
                e.entity_id
                for e in ep_map.values()
                if has_unindexed_policy_lineage(e.entity_type, e.normalized_aliases, pdocs)
            }
            ep_facts: dict[str, list[FactRecord]] = {eid: [] for eid in need_f_eps}
            if need_f_eps:
                for pf in all_f_snap:
                    if pf.subj_entity_id in need_f_eps:
                        ep_facts[pf.subj_entity_id].append(pf)
                    if pf.obj_entity_id in need_f_eps and pf.obj_entity_id != pf.subj_entity_id:
                        ep_facts[pf.obj_entity_id].append(pf)
                for e in ep_map.values():
                    if e.entity_id not in ep_facts:
                        continue
                    loaded_fids = {f.fact_id for f in ep_facts[e.entity_id]}
                    for fid in extract_marker_fact_ids(e.normalized_aliases):
                        if fid not in loaded_fids and fid in all_f_by_id:
                            ep_facts[e.entity_id].append(all_f_by_id[fid])
                            loaded_fids.add(fid)
            yield "FACT", snap_lsn, fpage, {
                "ent_map": ep_map,
                "docs_map": pdocs,
                "facts_by_ent": ep_facts,
            }

    async def iter_active_business_chunks(
        self, page_size: int = 500
    ) -> AsyncIterator[list[ChunkRecord]]:
        step = max(1, int(page_size))
        c_ids = sorted(
            cid
            for cid, c in self.chunks.items()
            if c.is_active and c.chunk_type != "DIRECTORY_NODE"
        )
        for i in range(0, len(c_ids), step):
            batch = [
                copy.deepcopy(self.chunks[cid])
                for cid in c_ids[i : i + step]
                if cid in self.chunks and self.chunks[cid].is_active
            ]
            if batch:
                yield batch

    async def list_snapshot_for_leiden(
        self, doc_category: str
    ) -> tuple[list[ChunkRecord], list[EntityRecord], list[FactRecord]]:
        async with self._lock:
            chunks = [
                copy.deepcopy(c)
                for c in self.chunks.values()
                if c.is_active and c.doc_category == doc_category
            ]
            ents = [copy.deepcopy(e) for e in self.entities.values() if e.entity_status != "MERGED"]
            facts = [
                copy.deepcopy(f)
                for f in self.facts.values()
                if f.valid_to is None and not f.is_masked
            ]
        return chunks, ents, facts

    async def scan_primary_bucket_fingerprints(
        self, kind: str, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]:
        out: dict[str, tuple[str, str]] = {}
        if kind in ("FACT", "FACT_VEC"):
            for f in self.facts.values():
                if f.valid_to is not None or f.is_masked:
                    continue
                if compute_bucket_id(f.fact_id) != bucket_id:
                    continue
                lhex = encode_lsn_hex(f.ver_tli, f.ver_lsn, f.ver_seq)
                if lhex > safe_lsn_hex:
                    continue
                if kind == "FACT":
                    raw = f"{f.fact_id}|{f.subj_entity_id}|{f.rel_type}|{f.obj_entity_id}|{f.effective_visibility_tier}|{lhex}"
                else:
                    raw = f"FACT|{f.fact_id}|{f.effective_visibility_tier}|{lhex}"
                out[f.fact_id] = (hashlib.md5(raw.encode("utf-8")).hexdigest(), lhex)
            return out
        if kind == "CHUNK":
            for c in self.chunks.values():
                if not c.is_active or compute_bucket_id(c.chunk_id) != bucket_id:
                    continue
                lhex = encode_lsn_hex(c.ver_tli, c.ver_lsn, c.ver_seq)
                if lhex > safe_lsn_hex:
                    continue
                raw = f"{c.chunk_id}|{c.visibility_tier}|{c.org_code}|{lhex}"
                out[c.chunk_id] = (hashlib.md5(raw.encode("utf-8")).hexdigest(), lhex)
            return out
        if kind == "ENTITY":
            for e in self.entities.values():
                if e.entity_status == "MERGED" or compute_bucket_id(e.entity_id) != bucket_id:
                    continue
                lhex = encode_lsn_hex(e.ver_tli, e.ver_lsn, e.ver_seq)
                if lhex > safe_lsn_hex:
                    continue
                raw = f"ENTITY|{e.entity_id}|{e.entity_status}|{lhex}"
                out[e.entity_id] = (hashlib.md5(raw.encode("utf-8")).hexdigest(), lhex)
            return out
        raise ValueError(f"Unknown primary scan kind: {kind!r}")

    async def scan_vector_bucket_fingerprints(
        self, kind: str, model_id: str, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]:
        out: dict[str, tuple[str, str]] = {}
        if kind == "CHUNK":
            for rec in self.chunk_embeddings.get(model_id, {}).values():
                if not rec.is_active or compute_bucket_id(rec.chunk_id) != bucket_id:
                    continue
                lhex = encode_lsn_hex(rec.ver_tli, rec.ver_lsn, rec.ver_seq)
                if lhex > safe_lsn_hex:
                    continue
                raw = f"{rec.chunk_id}|{rec.visibility_tier}|{rec.org_code}|{lhex}"
                out[rec.chunk_id] = (hashlib.md5(raw.encode("utf-8")).hexdigest(), lhex)
            return out
        tt = "ENTITY" if kind == "ENTITY" else "FACT"
        for (rtype, tid), rec in self.graph_embeddings.get(model_id, {}).items():
            if rtype != tt or not rec.is_active or compute_bucket_id(tid) != bucket_id:
                continue
            lhex = encode_lsn_hex(rec.ver_tli, rec.ver_lsn, rec.ver_seq)
            if lhex > safe_lsn_hex:
                continue
            if tt == "ENTITY":
                # Verify derived table's own `entity_status` without joining `kb_entities` (#27)
                st = rec.entity_status or "VERIFIED"
                raw = f"ENTITY|{tid}|{st}|{lhex}"
            else:
                raw = f"FACT|{tid}|{rec.visibility_tier}|{lhex}"
            out[tid] = (hashlib.md5(raw.encode("utf-8")).hexdigest(), lhex)
        return out

    async def get_master_row_for_reconcile(self, kind: str, pk: str) -> Any | None:
        if kind in ("FACT", "FACT_VEC"):
            f = self.facts.get(pk)
            return copy.deepcopy(f) if f else None
        if kind == "CHUNK":
            c = self.chunks.get(pk)
            return copy.deepcopy(c) if c else None
        if kind == "ENTITY":
            e = self.entities.get(pk)
            return copy.deepcopy(e) if e else None
        return None

    async def insert_audit_logs(self, logs: list[AuditLogRecord]) -> None:
        existing_keys = {(x.created_at, x.trace_id) for x in self.audit_logs}
        for item in logs:
            key = (item.created_at, item.trace_id)
            if key not in existing_keys:
                existing_keys.add(key)
                self.audit_logs.append(copy.deepcopy(item))

    async def list_audit_logs(self, limit: int = 100) -> list[AuditLogRecord]:
        await asyncio.sleep(0)
        return [copy.deepcopy(x) for x in reversed(self.audit_logs[-limit:])]


class InMemoryGraphStore:
    """In-memory dual-layer property graph store mirroring Neo4j 5.x active edges + `:HIST_REL`."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.merged_into: dict[str, str] = {}
        self.active_edges: dict[str, GraphEdgeView] = _TrackedDict()
        self.hist_edges: dict[str, GraphEdgeView] = _TrackedDict()
        self._active_adj_stamp: tuple[int, int] = (-1, -1)
        self._out_adj: dict[str, set[str]] = {}
        self._in_adj: dict[str, set[str]] = {}
        self._hist_adj_stamp: tuple[int, int] = (-1, -1)
        self._hist_by_ent: dict[str, set[str]] = {}

    def _ensure_active_adj(self) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        ver = getattr(self.active_edges, "ver", -1)
        stamp = (ver, len(self.active_edges))
        if ver != -1 and self._active_adj_stamp == stamp:
            return self._out_adj, self._in_adj
        self._out_adj.clear()
        self._in_adj.clear()
        for fid, e in self.active_edges.items():
            self._out_adj.setdefault(e.subj_entity_id, set()).add(fid)
            self._in_adj.setdefault(e.obj_entity_id, set()).add(fid)
        self._active_adj_stamp = stamp
        return self._out_adj, self._in_adj

    def _ensure_hist_adj(self) -> dict[str, set[str]]:
        ver = getattr(self.hist_edges, "ver", -1)
        stamp = (ver, len(self.hist_edges))
        if ver != -1 and self._hist_adj_stamp == stamp:
            return self._hist_by_ent
        self._hist_by_ent.clear()
        for fid, e in self.hist_edges.items():
            self._hist_by_ent.setdefault(e.subj_entity_id, set()).add(fid)
            self._hist_by_ent.setdefault(e.obj_entity_id, set()).add(fid)
        self._hist_adj_stamp = stamp
        return self._hist_by_ent

    def _max_stored_edge_lsn(self, fact_id: str) -> str:
        a = self.active_edges.get(fact_id)
        h = self.hist_edges.get(fact_id)
        lsns = [ZERO_LSN_HEX]
        if a:
            lsns.append(a.lsn_hex)
        if h:
            lsns.append(h.lsn_hex)
        return max(lsns)

    async def apply_entity_upsert(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool:
        eid = payload["entity_id"]
        cur = self.nodes.get(eid)
        cur_lsn = cur["lsn_hex"] if cur else ZERO_LSN_HEX
        if not (lsn_hex > cur_lsn or (force_overwrite and lsn_hex == cur_lsn)):
            return False
        self.nodes[eid] = {
            "entity_id": eid,
            "entity_type": payload["entity_type"],
            "canonical_name": payload["canonical_name"],
            "cert_no_masked": payload.get("cert_no_masked"),
            "risk_status": payload.get("risk_status", "正常"),
            "entity_status": payload["entity_status"],
            "merged_into_id": payload.get("merged_into_id"),
            "lsn_hex": lsn_hex,
            "bucket_id": payload.get("bucket_id", compute_bucket_id(eid)),
        }
        if payload["entity_status"] == "MERGED" and payload.get("merged_into_id"):
            tid = payload["merged_into_id"]
            self.nodes.setdefault(
                tid,
                {"entity_id": tid, "lsn_hex": ZERO_LSN_HEX, "entity_status": "VERIFIED"},
            )
            self.merged_into[eid] = tid
        else:
            self.merged_into.pop(eid, None)
        return True

    async def apply_fact_upsert(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool:
        if not is_safe_rel_type(payload["rel_type"]):
            raise ValueError(f"Invalid active rel_type: {payload['rel_type']}")
        fid = payload["fact_id"]
        max_lsn = self._max_stored_edge_lsn(fid)
        if not (lsn_hex > max_lsn or (force_overwrite and lsn_hex == max_lsn)):
            return False
        for nid in (payload["subj_entity_id"], payload["obj_entity_id"]):
            self.nodes.setdefault(
                nid,
                {"entity_id": nid, "lsn_hex": ZERO_LSN_HEX, "entity_status": "PROVISIONAL"},
            )
        prev_hist_stamp = (getattr(self.hist_edges, "ver", -1), len(self.hist_edges))
        old_hist = self.hist_edges.pop(fid, None)
        if old_hist is not None and self._hist_adj_stamp == prev_hist_stamp and prev_hist_stamp[0] != -1:
            for heid in (old_hist.subj_entity_id, old_hist.obj_entity_id):
                hs = self._hist_by_ent.get(heid)
                if hs:
                    hs.discard(fid)
            self._hist_adj_stamp = (getattr(self.hist_edges, "ver", -1), len(self.hist_edges))

        prev_act_stamp = (getattr(self.active_edges, "ver", -1), len(self.active_edges))
        old_act = self.active_edges.get(fid)
        vf = payload["valid_from"]
        new_edge = GraphEdgeView(
            fact_id=fid,
            subj_entity_id=payload["subj_entity_id"],
            obj_entity_id=payload["obj_entity_id"],
            rel_type=payload["rel_type"],
            rel_sub_type=payload.get("rel_sub_type", ""),
            external_biz_key=payload.get("external_biz_key", ""),
            rel_props=copy.deepcopy(payload.get("rel_props") or {}),
            authority_rank=int(payload.get("authority_rank", 50)),
            confidence=float(payload.get("confidence", 1.0)),
            valid_from=vf if isinstance(vf, date) else date.fromisoformat(str(vf)),
            valid_to=None,
            is_masked=False,
            effective_visibility_tier=payload["effective_visibility_tier"],
            owner_org_codes=list(payload.get("owner_org_codes") or []),
            effective_acl_roles=list(payload.get("effective_acl_roles") or []),
            lsn_hex=lsn_hex,
            bucket_id=int(payload.get("bucket_id", compute_bucket_id(fid))),
            is_historical=False,
        )
        self.active_edges[fid] = new_edge
        if self._active_adj_stamp == prev_act_stamp and prev_act_stamp[0] != -1:
            if old_act is not None:
                so = self._out_adj.get(old_act.subj_entity_id)
                if so:
                    so.discard(fid)
                si = self._in_adj.get(old_act.obj_entity_id)
                if si:
                    si.discard(fid)
            self._out_adj.setdefault(new_edge.subj_entity_id, set()).add(fid)
            self._in_adj.setdefault(new_edge.obj_entity_id, set()).add(fid)
            self._active_adj_stamp = (getattr(self.active_edges, "ver", -1), len(self.active_edges))
        return True

    async def apply_fact_archive(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool:
        fid = payload["fact_id"]
        max_lsn = self._max_stored_edge_lsn(fid)
        if not (lsn_hex > max_lsn or (force_overwrite and lsn_hex == max_lsn)):
            return False
        prev_act_stamp = (getattr(self.active_edges, "ver", -1), len(self.active_edges))
        if payload.get("rel_type") == "*" or "subj_entity_id" not in payload:
            removed = self.active_edges.pop(fid, None)
            if removed is not None and self._active_adj_stamp == prev_act_stamp and prev_act_stamp[0] != -1:
                so = self._out_adj.get(removed.subj_entity_id)
                if so:
                    so.discard(fid)
                si = self._in_adj.get(removed.obj_entity_id)
                if si:
                    si.discard(fid)
                self._active_adj_stamp = (getattr(self.active_edges, "ver", -1), len(self.active_edges))
            if fid in self.hist_edges:
                self.hist_edges[fid].is_masked = True
                self.hist_edges[fid].lsn_hex = lsn_hex
                return True
            return removed is not None
        for nid in (payload["subj_entity_id"], payload["obj_entity_id"]):
            self.nodes.setdefault(
                nid,
                {"entity_id": nid, "lsn_hex": ZERO_LSN_HEX, "entity_status": "PROVISIONAL"},
            )
        removed = self.active_edges.pop(fid, None)
        if removed is not None and self._active_adj_stamp == prev_act_stamp and prev_act_stamp[0] != -1:
            so = self._out_adj.get(removed.subj_entity_id)
            if so:
                so.discard(fid)
            si = self._in_adj.get(removed.obj_entity_id)
            if si:
                si.discard(fid)
            self._active_adj_stamp = (getattr(self.active_edges, "ver", -1), len(self.active_edges))

        prev_hist_stamp = (getattr(self.hist_edges, "ver", -1), len(self.hist_edges))
        old_hist = self.hist_edges.get(fid)
        vf = payload["valid_from"]
        vt = payload.get("valid_to")
        new_hist = GraphEdgeView(
            fact_id=fid,
            subj_entity_id=payload["subj_entity_id"],
            obj_entity_id=payload["obj_entity_id"],
            rel_type=payload["rel_type"],
            rel_sub_type=payload.get("rel_sub_type", ""),
            external_biz_key=payload.get("external_biz_key", ""),
            rel_props=copy.deepcopy(payload.get("rel_props") or {}),
            authority_rank=int(payload.get("authority_rank", 50)),
            confidence=float(payload.get("confidence", 1.0)),
            valid_from=vf if isinstance(vf, date) else date.fromisoformat(str(vf)),
            valid_to=(vt if isinstance(vt, date) else date.fromisoformat(str(vt))) if vt else None,
            is_masked=bool(payload.get("is_masked", False)),
            effective_visibility_tier=payload["effective_visibility_tier"],
            owner_org_codes=list(payload.get("owner_org_codes") or []),
            effective_acl_roles=list(payload.get("effective_acl_roles") or []),
            lsn_hex=lsn_hex,
            bucket_id=int(payload.get("bucket_id", compute_bucket_id(fid))),
            is_historical=True,
        )
        self.hist_edges[fid] = new_hist
        if self._hist_adj_stamp == prev_hist_stamp and prev_hist_stamp[0] != -1:
            if old_hist is not None:
                for heid in (old_hist.subj_entity_id, old_hist.obj_entity_id):
                    hs = self._hist_by_ent.get(heid)
                    if hs:
                        hs.discard(fid)
            self._hist_by_ent.setdefault(new_hist.subj_entity_id, set()).add(fid)
            self._hist_by_ent.setdefault(new_hist.obj_entity_id, set()).add(fid)
            self._hist_adj_stamp = (getattr(self.hist_edges, "ver", -1), len(self.hist_edges))
        return True

    async def get_active_degrees(self, entity_ids: list[str]) -> dict[str, int]:
        # Counts ONLY the 8 active native relation groups, never :HIST_REL
        out_adj, in_adj = self._ensure_active_adj()
        counts: dict[str, int] = {}
        for eid in entity_ids:
            o_set = out_adj.get(eid)
            i_set = in_adj.get(eid)
            if not o_set and not i_set:
                counts[eid] = 0
            elif not i_set:
                counts[eid] = len(o_set)  # type: ignore[arg-type]
            elif not o_set:
                counts[eid] = len(i_set)
            else:
                counts[eid] = len(o_set | i_set)
        return counts

    async def traverse_active_subgraph(
        self,
        start_entity_ids: list[str],
        max_hops: int,
        rel_types: list[str] | None,
        direction: str,
        predicate: SecurityFilterPredicate,
        supernode_degree_threshold: int = 2000,
        max_edges: int = 300,
    ) -> tuple[list[GraphEdgeView], set[str]]:
        if rel_types:
            if any(not is_safe_rel_type(r) for r in rel_types):
                raise ValueError(f"Disallowed relation type in {rel_types!r}")
            allowed_rels: set[str] | None = set(rel_types)
        else:
            allowed_rels = None
        out_adj, in_adj = self._ensure_active_adj()
        frontier = set(start_entity_ids)
        visited = set(start_entity_ids)
        collected: dict[str, GraphEdgeView] = {}
        encountered_hubs: set[str] = set()

        for _hop in range(max_hops):
            if not frontier or len(collected) >= max_edges:
                break
            degs = await self.get_active_degrees(list(frontier))
            normal_frontier: set[str] = set()
            for nid in frontier:
                if degs.get(nid, 0) >= supernode_degree_threshold:
                    encountered_hubs.add(nid)
                else:
                    normal_frontier.add(nid)
            if not normal_frontier:
                break

            next_frontier: set[str] = set()
            for nid in normal_frontier:
                if direction in ("OUTBOUND", "BOTH"):
                    for fid in out_adj.get(nid, ()):
                        edge = self.active_edges.get(fid)
                        if edge is None:
                            continue
                        if allowed_rels is not None and edge.rel_type not in allowed_rels:
                            continue
                        if not predicate.allow_graph_or_fact(
                            edge.effective_visibility_tier,
                            edge.owner_org_codes,
                            edge.effective_acl_roles,
                        ):
                            continue
                        collected.setdefault(fid, copy.deepcopy(edge))
                        if edge.obj_entity_id not in visited:
                            visited.add(edge.obj_entity_id)
                            next_frontier.add(edge.obj_entity_id)
                if direction in ("INBOUND", "BOTH"):
                    for fid in in_adj.get(nid, ()):
                        edge = self.active_edges.get(fid)
                        if edge is None:
                            continue
                        if allowed_rels is not None and edge.rel_type not in allowed_rels:
                            continue
                        if not predicate.allow_graph_or_fact(
                            edge.effective_visibility_tier,
                            edge.owner_org_codes,
                            edge.effective_acl_roles,
                        ):
                            continue
                        collected.setdefault(fid, copy.deepcopy(edge))
                        if edge.subj_entity_id not in visited:
                            visited.add(edge.subj_entity_id)
                            next_frontier.add(edge.subj_entity_id)

            if next_frontier and (_hop + 1 < max_hops):
                ndegs = await self.get_active_degrees(list(next_frontier))
                frontier = set()
                for nid in next_frontier:
                    if ndegs.get(nid, 0) >= supernode_degree_threshold:
                        encountered_hubs.add(nid)
                    else:
                        frontier.add(nid)
            else:
                frontier = set()

        ordered = sorted(
            collected.values(),
            key=lambda e: (e.authority_rank, e.confidence),
            reverse=True,
        )[:max_edges]
        return ordered, encountered_hubs

    async def reverse_intersect_supernodes(
        self,
        peer_entity_ids: list[str],
        hub_entity_ids: list[str],
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
        supernode_degree_threshold: int = 2000,
        max_hops: int = 2,
    ) -> tuple[list[GraphEdgeView], set[str]]:
        if not peer_entity_ids or not hub_entity_ids:
            return [], set()
        if rel_types:
            if any(not is_safe_rel_type(r) for r in rel_types):
                raise ValueError(f"Disallowed relation type in {rel_types!r}")
            allowed_rels: set[str] | None = set(rel_types)
        else:
            allowed_rels = None
        peers = set(peer_entity_ids[:50])
        hubs = set(hub_entity_ids)
        out_adj, in_adj = self._ensure_active_adj()

        def _incident_visible(nid: str) -> list[tuple[str, GraphEdgeView]]:
            fids = (out_adj.get(nid) or set()) | (in_adj.get(nid) or set())
            res: list[tuple[str, GraphEdgeView]] = []
            for fid in fids:
                e = self.active_edges.get(fid)
                if e is None:
                    continue
                if allowed_rels is not None and e.rel_type not in allowed_rels:
                    continue
                if not predicate.allow_graph_or_fact(
                    e.effective_visibility_tier, e.owner_org_codes, e.effective_acl_roles
                ):
                    continue
                nbr = e.obj_entity_id if e.subj_entity_id == nid else e.subj_entity_id
                res.append((nbr, e))
            return res

        peer_inc: dict[str, list[tuple[str, GraphEdgeView]]] = {
            p: _incident_visible(p) for p in peers
        }
        hit_edges: dict[str, GraphEdgeView] = {}
        bridge_fids: set[str] = set()

        # 1-hop direct peer <-> hub (limit 100)
        one_hop_cnt = 0
        for p in peers:
            for nbr, edge in peer_inc[p]:
                if nbr in hubs:
                    hit_edges[edge.fact_id] = copy.deepcopy(edge)
                    one_hop_cnt += 1
                    if one_hop_cnt >= 100:
                        break
            if one_hop_cnt >= 100:
                break

        if max_hops < 2:
            return list(hit_edges.values()), bridge_fids

        # 2-hop peer - mid - hub where active_degree(mid) < supernode_degree_threshold (limit 200)
        cand_mids = {
            nbr
            for p in peers
            for nbr, _ in peer_inc[p]
            if nbr not in peers and nbr not in hubs
        }
        mid_degs = await self.get_active_degrees(list(cand_mids))
        mid_inc_cache: dict[str, list[tuple[str, GraphEdgeView]]] = {}
        two_hop_cnt = 0
        for p in peers:
            for mid, ra in peer_inc[p]:
                if mid in peers or mid in hubs:
                    continue
                if mid_degs.get(mid, 0) >= supernode_degree_threshold:
                    continue
                m_edges = mid_inc_cache.get(mid)
                if m_edges is None:
                    m_edges = _incident_visible(mid)
                    mid_inc_cache[mid] = m_edges
                for nbr2, rb in m_edges:
                    if nbr2 in hubs:
                        hit_edges[ra.fact_id] = copy.deepcopy(ra)
                        hit_edges[rb.fact_id] = copy.deepcopy(rb)
                        bridge_fids.add(ra.fact_id)
                        bridge_fids.add(rb.fact_id)
                        two_hop_cnt += 1
                        if two_hop_cnt >= 200:
                            break
                if two_hop_cnt >= 200:
                    break
            if two_hop_cnt >= 200:
                break

        return list(hit_edges.values()), bridge_fids

    async def sample_supernode_top_edges(
        self,
        hub_entity_id: str,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
        limit: int = 50,
    ) -> list[GraphEdgeView]:
        if rel_types:
            if any(not is_safe_rel_type(r) for r in rel_types):
                raise ValueError(f"Disallowed relation type in {rel_types!r}")
            allowed_rels: set[str] | None = set(rel_types)
        else:
            allowed_rels = None
        out_adj, in_adj = self._ensure_active_adj()
        fids = (out_adj.get(hub_entity_id) or set()) | (in_adj.get(hub_entity_id) or set())
        cands = [
            copy.deepcopy(self.active_edges[fid])
            for fid in fids
            if fid in self.active_edges
            and (allowed_rels is None or self.active_edges[fid].rel_type in allowed_rels)
            and predicate.allow_graph_or_fact(
                self.active_edges[fid].effective_visibility_tier,
                self.active_edges[fid].owner_org_codes,
                self.active_edges[fid].effective_acl_roles,
            )
        ]
        cands.sort(key=lambda e: (e.authority_rank, e.confidence), reverse=True)
        return cands[:limit]

    async def query_historical_coarse_edges(
        self,
        seed_entity_ids: list[str],
        as_of_valid_date: date,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
    ) -> list[str]:
        if rel_types:
            if any(not is_safe_rel_type(r) for r in rel_types):
                raise ValueError(f"Disallowed relation type in {rel_types!r}")
            allowed_rels: set[str] | None = set(rel_types)
        else:
            allowed_rels = None
        out_adj, in_adj = self._ensure_active_adj()
        hist_adj = self._ensure_hist_adj()
        act_fids: set[str] = set()
        hist_fids: set[str] = set()
        for sid in seed_entity_ids:
            act_fids.update(out_adj.get(sid, ()))
            act_fids.update(in_adj.get(sid, ()))
            hist_fids.update(hist_adj.get(sid, ()))
        fids: set[str] = set()
        for fid in act_fids:
            edge = self.active_edges.get(fid)
            if edge is None:
                continue
            if allowed_rels is not None and edge.rel_type not in allowed_rels:
                continue
            if edge.valid_from > as_of_valid_date:
                continue
            if not predicate.allow_graph_or_fact(
                edge.effective_visibility_tier, edge.owner_org_codes, edge.effective_acl_roles
            ):
                continue
            fids.add(fid)
        for fid in hist_fids:
            edge = self.hist_edges.get(fid)
            if edge is None:
                continue
            if allowed_rels is not None and edge.rel_type not in allowed_rels:
                continue
            if edge.valid_from > as_of_valid_date:
                continue
            if not predicate.allow_graph_or_fact(
                edge.effective_visibility_tier, edge.owner_org_codes, edge.effective_acl_roles
            ):
                continue
            fids.add(fid)
        return list(fids)

    async def scan_active_edge_bucket_fingerprints(
        self, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]:
        out: dict[str, tuple[str, str]] = {}
        for e in self.active_edges.values():
            if e.bucket_id != bucket_id or e.lsn_hex > safe_lsn_hex:
                continue
            raw = f"{e.fact_id}|{e.subj_entity_id}|{e.rel_type}|{e.obj_entity_id}|{e.effective_visibility_tier}|{e.lsn_hex}"
            out[e.fact_id] = (hashlib.md5(raw.encode("utf-8")).hexdigest(), e.lsn_hex)
        return out


class InMemoryStateCache:
    """In-memory port of Redis Lua dual-watermarks, sliding circuit breaker & 3-tier sessions."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.epochs: dict[str, dict[int, int]] = {"graph": {}, "doc": {}}
        self.lsns: dict[str, dict[int, str]] = {"graph": {}, "doc": {}}
        self.global_lsns: dict[str, str] = {"graph": "", "doc": ""}
        self.breaker_counts: dict[tuple[str, str], int] = {}
        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self.consumed_override_tokens: dict[str, int] = {}
        self.outbox_cursor: tuple[int, int] = (0, 0)

    def clear_for_restart_simulation(self) -> None:
        self.epochs = {"graph": {}, "doc": {}}
        self.lsns = {"graph": {}, "doc": {}}
        self.global_lsns = {"graph": "", "doc": ""}

    async def register_partition_epoch(self, domain: str, partition_id: int) -> int:
        async with self._lock:
            nxt = self.epochs[domain].get(partition_id, 0) + 1
            self.epochs[domain][partition_id] = nxt
            return nxt

    async def get_partition_epoch(self, domain: str, partition_id: int) -> int:
        async with self._lock:
            return int(self.epochs[domain].get(partition_id, 0))

    async def advance_watermark(
        self,
        domain: str,
        partition_id: int,
        worker_epoch: int,
        new_lsn_hex: str,
        total_partitions: int = 64,
    ) -> WatermarkAdvanceResult:
        if not validate_lsn_hex(new_lsn_hex):
            raise ValueError(f"ERR_INVALID_LSN_HEX_FORMAT: {new_lsn_hex!r}")
        async with self._lock:
            cur_epoch = self.epochs[domain].get(partition_id, 0)
            prev_global = self.global_lsns[domain]
            if worker_epoch != cur_epoch:
                return WatermarkAdvanceResult(
                    applied=False,
                    status="STALE_EPOCH",
                    global_lsn_hex=prev_global or ZERO_LSN_HEX,
                )
            old_lsn = self.lsns[domain].get(partition_id)
            if old_lsn is not None and old_lsn >= new_lsn_hex:
                return WatermarkAdvanceResult(
                    applied=False,
                    status="NON_MONOTONIC_SKIPPED",
                    global_lsn_hex=prev_global or ZERO_LSN_HEX,
                )
            self.lsns[domain][partition_id] = new_lsn_hex
            if len(self.lsns[domain]) < total_partitions:
                return WatermarkAdvanceResult(
                    applied=True,
                    status="WAITING_ALL_PARTITIONS",
                    global_lsn_hex=prev_global or ZERO_LSN_HEX,
                )
            min_lsn = min(self.lsns[domain].values())
            if not prev_global or min_lsn > prev_global:
                self.global_lsns[domain] = min_lsn
                return WatermarkAdvanceResult(
                    applied=True, status="ADVANCED", global_lsn_hex=min_lsn
                )
            return WatermarkAdvanceResult(
                applied=True, status="UNCHANGED", global_lsn_hex=prev_global
            )

    async def get_dual_watermarks(self) -> tuple[str, str]:
        return (
            self.global_lsns["graph"] or ZERO_LSN_HEX,
            self.global_lsns["doc"] or ZERO_LSN_HEX,
        )

    async def get_breaker_window_sum(self, batch_source: str, minute_keys: list[str]) -> int:
        return sum(self.breaker_counts.get((batch_source, mk), 0) for mk in minute_keys)

    async def incr_breaker_bucket(
        self, batch_source: str, minute_key: str, delta: int, ttl_seconds: int = 3900
    ) -> int:
        key = (batch_source, minute_key)
        self.breaker_counts[key] = self.breaker_counts.get(key, 0) + delta
        return self.breaker_counts[key]

    async def consume_override_token_once(
        self, token_digest: str, ttl_seconds: int = 3600
    ) -> bool:
        now_sec = int(time.time())
        async with self._lock:
            expired = [k for k, exp in self.consumed_override_tokens.items() if exp <= now_sec]
            for k in expired:
                self.consumed_override_tokens.pop(k, None)
            if token_digest in self.consumed_override_tokens:
                return False
            self.consumed_override_tokens[token_digest] = now_sec + max(1, int(ttl_seconds))
            return True

    async def reserve_override_token(
        self, token_digest: str, idempotency_key: str, ttl_seconds: int = 3600
    ) -> bool:
        now_sec = int(time.time())
        pending_map: dict[str, tuple[str, int]] = getattr(self, "_pending_override_tokens", {})
        self._pending_override_tokens = pending_map
        async with self._lock:
            expired = [k for k, exp in self.consumed_override_tokens.items() if exp <= now_sec]
            for k in expired:
                self.consumed_override_tokens.pop(k, None)
            exp_pend = [k for k, (_, exp) in pending_map.items() if exp <= now_sec]
            for k in exp_pend:
                pending_map.pop(k, None)
            if token_digest in self.consumed_override_tokens:
                return False
            prev = pending_map.get(token_digest)
            if prev is not None and prev[0] != idempotency_key:
                return False
            pending_map[token_digest] = (idempotency_key, now_sec + max(1, int(ttl_seconds)))
            return True

    async def finalize_override_token(
        self, token_digest: str, ttl_seconds: int = 3600
    ) -> None:
        now_sec = int(time.time())
        pending_map: dict[str, tuple[str, int]] = getattr(self, "_pending_override_tokens", {})
        async with self._lock:
            pending_map.pop(token_digest, None)
            self.consumed_override_tokens[token_digest] = now_sec + max(1, int(ttl_seconds))

    async def release_override_token(self, token_digest: str, idempotency_key: str) -> None:
        pending_map: dict[str, tuple[str, int]] = getattr(self, "_pending_override_tokens", {})
        async with self._lock:
            prev = pending_map.get(token_digest)
            if prev is not None and prev[0] == idempotency_key:
                pending_map.pop(token_digest, None)

    async def get_outbox_cursor(self) -> tuple[int, int]:
        return self.outbox_cursor

    async def set_outbox_cursor(self, last_scn: int, last_seq: int) -> None:
        self.outbox_cursor = (int(last_scn), int(last_seq))

    async def read_session_turns(
        self,
        caller_id: str,
        org_code: str,
        session_id: str,
        max_turns: int = 5,
        ttl_seconds: int = 1800,
    ) -> list[dict[str, Any]]:
        skey = f"sess:{caller_id}:{org_code}:{session_id}"
        return copy.deepcopy(self.sessions.get(skey, [])[:max_turns])

    async def append_session_turn(
        self,
        caller_id: str,
        org_code: str,
        session_id: str,
        turn_summary: dict[str, Any],
        max_turns: int = 5,
        ttl_seconds: int = 1800,
    ) -> None:
        skey = f"sess:{caller_id}:{org_code}:{session_id}"
        cur = self.sessions.setdefault(skey, [])
        cur.insert(0, copy.deepcopy(turn_summary))
        del cur[max_turns:]


class InMemoryEventBus:
    """64-partition FIFO CDC event log (no compaction, 7-day retention semantics) & doc queue."""

    def __init__(self, num_partitions: int = 64) -> None:
        self.num_partitions = num_partitions
        self.partitions: dict[int, list[CdcEventEnvelope]] = {
            p: [] for p in range(num_partitions)
        }
        self.offsets: dict[tuple[str, int], int] = {}
        self.acked_offsets: dict[tuple[str, int], int] = {}
        self.doc_parse_queue: list[dict[str, Any]] = []
        self._doc_cursor = 0
        self._doc_acked_indices: set[int] = set()
        self._doc_task_obj_to_idx: dict[int, int] = {}
        self._doc_docid_to_indices: dict[str, list[int]] = {}

    async def publish_cdc_event(self, partition_id: int, envelope: CdcEventEnvelope) -> None:
        env_copy = copy.deepcopy(envelope)
        env_copy.partition_id = partition_id
        self.partitions[partition_id].append(env_copy)

    async def poll_cdc_partition(
        self, consumer_group: str, partition_id: int, max_records: int = 100
    ) -> list[CdcEventEnvelope]:
        key = (consumer_group, partition_id)
        cur = self.offsets.get(key, 0)
        log = self.partitions[partition_id]
        batch = log[cur : cur + max_records]
        self.offsets[key] = cur + len(batch)
        return [copy.deepcopy(e) for e in batch]

    async def ack_cdc_partition(self, consumer_group: str, partition_id: int) -> None:
        key = (consumer_group, partition_id)
        if key in self.offsets:
            self.acked_offsets[key] = self.offsets[key]

    async def reset_consumer_group_to_lsn(self, consumer_group: str, min_lsn_hex: str) -> None:
        for p in range(self.num_partitions):
            log = self.partitions[p]
            idx = 0
            for i, ev in enumerate(log):
                if ev.lsn_hex >= min_lsn_hex:
                    idx = i
                    break
            else:
                idx = len(log)
            self.offsets[(consumer_group, p)] = idx

    async def publish_doc_parse_task(self, task: dict[str, Any]) -> None:
        self.doc_parse_queue.append(copy.deepcopy(task))

    def _pop_doc_queue_idx(self, task: dict[str, Any]) -> int | None:
        idx = self._doc_task_obj_to_idx.pop(id(task), None)
        doc_id = str(task.get("doc_id", ""))
        id_list = self._doc_docid_to_indices.get(doc_id)
        if idx is not None:
            if id_list and idx in id_list:
                id_list.remove(idx)
                if not id_list:
                    self._doc_docid_to_indices.pop(doc_id, None)
            return idx
        if id_list:
            popped = id_list.pop(0)
            if not id_list:
                self._doc_docid_to_indices.pop(doc_id, None)
            for obj_key, mapped_idx in list(self._doc_task_obj_to_idx.items()):
                if mapped_idx == popped:
                    self._doc_task_obj_to_idx.pop(obj_key, None)
            return popped
        return None

    async def poll_doc_parse_tasks(self, max_records: int = 10) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while self._doc_cursor < len(self.doc_parse_queue) and len(out) < max_records:
            idx = self._doc_cursor
            self._doc_cursor += 1
            if idx in self._doc_acked_indices:
                continue
            item = copy.deepcopy(self.doc_parse_queue[idx])
            self._doc_task_obj_to_idx[id(item)] = idx
            self._doc_docid_to_indices.setdefault(str(item.get("doc_id", "")), []).append(idx)
            out.append(item)
        return out

    async def ack_doc_parse_task(self, task: dict[str, Any]) -> None:
        idx = self._pop_doc_queue_idx(task)
        if idx is not None:
            self._doc_acked_indices.add(idx)

    async def nack_doc_parse_task(self, task: dict[str, Any]) -> None:
        idx = self._pop_doc_queue_idx(task)
        if idx is not None and idx < self._doc_cursor:
            self._doc_cursor = idx


class InMemoryObjectStore:
    """In-memory S3/MinIO object store adapter enforcing strict bucket whitelist (#4)."""

    _ALLOWED_BUCKETS = ("kb-raw-docs", "kb-step-journal")

    def __init__(self) -> None:
        self.buckets: dict[str, dict[str, bytes]] = {}

    async def put_object(self, bucket: str, key: str, data: bytes) -> str:
        norm_bucket, norm_key = parse_and_validate_s3_uri(
            f"s3://{bucket}/{key.lstrip('/')}",
            allowed_buckets=self._ALLOWED_BUCKETS,
        )
        self.buckets.setdefault(norm_bucket, {})[norm_key] = bytes(data)
        return f"s3://{norm_bucket}/{norm_key}"

    async def get_object(self, bucket: str, key: str) -> bytes:
        norm_bucket, norm_key = parse_and_validate_s3_uri(
            f"s3://{bucket}/{key.lstrip('/')}",
            allowed_buckets=self._ALLOWED_BUCKETS,
        )
        b = self.buckets.get(norm_bucket, {})
        if norm_key not in b:
            raise FileNotFoundError(f"Object not found: s3://{norm_bucket}/{norm_key}")
        return b[norm_key]

    async def get_uri_bytes(self, uri: str) -> bytes:
        bucket, key = parse_and_validate_s3_uri(uri, allowed_buckets=self._ALLOWED_BUCKETS)
        return await self.get_object(bucket, key)


def create_standalone_storage_bundle(
    active_model_id: str = "emb-zh-v1", num_partitions: int = 64
) -> StorageBundle:
    return StorageBundle(
        relational=InMemoryRelationalStore(active_model_id=active_model_id),
        graph=InMemoryGraphStore(),
        cache=InMemoryStateCache(),
        bus=InMemoryEventBus(num_partitions=num_partitions),
        objects=InMemoryObjectStore(),
    )
