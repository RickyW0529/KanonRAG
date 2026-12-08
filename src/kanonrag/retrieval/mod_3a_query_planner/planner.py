"""MOD-3A Deadline Guard, Composite Query Decomposer & Direct Entity Resolution (SPEC-008 §2, §5)."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from typing import Any

from kanonrag.core.codecs.crypto import compute_cert_no_hmac
from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    extract_policy_doc_ids,
    has_internal_alias_prefix,
    has_unindexed_policy_lineage,
)
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import EntityStatus, EntityType, QueryMode, RelationType
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import (
    EntityRecord,
    QueryPlan,
    ReadRequestContext,
    SubQuerySpec,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    load_policy_entity_facts_with_markers_ro,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.disambiguator import normalize_entity_name
from kanonrag.retrieval.mod_3a_query_planner.security import build_security_predicate
from kanonrag.retrieval.mod_3a_query_planner.session_watermarks import (
    bind_watermarks_and_replica,
    resolve_session_coreference,
)
from kanonrag.retrieval.mod_3d_rerank_guard.masking import sanitize_policy_entity_for_caller
from kanonrag.storage.memory.standalone_stores import derive_company_stems
from kanonrag.storage.ports.interfaces import RelationalStorePort, StateCachePort

_CERT_IN_QUERY_RE = re.compile(
    r"(?<![A-Za-z0-9])([0-9A-HJ-NPQRTUWXYa-hj-npqrtuwxy]{2}\d{6}[0-9A-HJ-NPQRTUWXYa-hj-npqrtuwxy]{10}|\d{17}[\dXx])(?![A-Za-z0-9])"
)
_DOC_NO_RE = re.compile(r"[\u4e00-\u9fffA-Za-z]{1,12}[〔\[（(]20\d{2}[〕\]）)]\d+号")
_HIST_DATE_RE = re.compile(
    r"(?:截至|在|于)?\s*(20\d{2})\s*[-年/]\s*(\d{1,2})\s*(?:[-月/]\s*(\d{1,2})\s*日?)?"
)
_COMPANY_SUFFIX_PAT = (
    r"(?:集团有限公司|集团|股份有限公司|有限责任公司|有限公司|合伙企业(?:[（(]有限合伙[)）])?"
    r"|供应链|物流|装备|新材料|半导体|储能|贸易|银行|科技|制造|实业)"
)
_COMPANY_MENTION_RE = re.compile(
    rf"[\u4e00-\u9fffA-Za-z0-9]{{2,32}}{_COMPANY_SUFFIX_PAT}"
)
_COMPANY_SUFFIX_END_RE = re.compile(rf"{_COMPANY_SUFFIX_PAT}$")
_CLAUSE_CONNECTOR_SPLIT_RE = re.compile(
    r"(?:是否存在|是否有|是否|通过|向违约企业|向违约方|向关联方|为关联方|关联的|控制的|旗下的|[，,。；;：:！？!?、\s])+"
)
_STOP_PREFIX_RE = re.compile(
    r"^(?:请问|查询|核查|分析|排查|目前|当前|关于|针对|以及|或者|违约企业|违约方|关联方|与|和|及|跟|同|对|向|为|由|被|给)+"
)

_REL_KEYWORD_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("法定代表人", "法人代表", "法人"), RelationType.LEGAL_REP_OF.value),
    (("担保", "保证", "抵押", "质押"), RelationType.GUARANTEES.value),
    (("股东", "持股", "股权", "出资"), RelationType.HOLDS_SHARE.value),
    (("亲属", "配偶", "夫妻", "子女"), RelationType.KINSHIP_WITH.value),
    (("隐性关联", "关联方", "实际控制", "代持"), RelationType.IMPLICIT_ASSOC.value),
    (("废止", "替代", "换版"), RelationType.SUPERSEDES.value),
    (("补充", "修订"), RelationType.SUPPLEMENTS.value),
    (("引用", "依照", "适用"), RelationType.REFERS_TO.value),
)

_GLOBAL_SUMMARY_CUES = ("哪些规则", "准入要求", "核算规则", "总体要求", "制度规定", "风险特征", "审查标准", "管理办法")


def check_remaining_budget_or_503(ctx: ReadRequestContext, settings: KanonSettings) -> int:
    rem = ctx.remaining_ms()
    if rem < settings.gateway_min_remaining_budget_ms:
        raise KanonError(
            code=ErrorCode.DEADLINE_BUDGET_EXHAUSTED,
            message=f"Remaining deadline budget ({rem}ms) < {settings.gateway_min_remaining_budget_ms}ms minimum.",
            headers={"Retry-After": "1"},
            trace_id=ctx.trace_id,
        )
    return rem


def _extract_rel_hints(text: str) -> list[str]:
    hints: list[str] = []
    for kws, rel in _REL_KEYWORD_MAP:
        if any(k in text for k in kws) and rel not in hints:
            hints.append(rel)
    return hints


def _split_conjoined_companies(span: str) -> list[str]:
    """Split 'A集团与B贸易' only when left segment already ends in a corporate suffix (protects '中和科技')."""
    out: list[str] = []
    cur_start = 0
    for m in re.finditer(r"[与和及跟同]", span):
        left = span[cur_start : m.start()].strip()
        right = span[m.end() :].strip()
        if len(left) >= 3 and len(right) >= 3 and _COMPANY_SUFFIX_END_RE.search(left):
            out.append(left)
            cur_start = m.end()
    tail = span[cur_start:].strip()
    if len(tail) >= 3:
        out.append(tail)
    return out


def _extract_company_mentions(
    text: str, known_company_set: frozenset[str] | set[str] | None = None
) -> list[dict[str, str | None]]:
    found: list[dict[str, str | None]] = []
    seen: set[str] = set()

    # 1. Exact O(L^2) maximal-span lookup against registered company names, aliases & stems
    if known_company_set:
        n = len(text)
        max_w = min(44, n)
        raw_spans: list[tuple[int, int, str]] = []
        for i in range(n):
            for w in range(min(max_w, n - i), 1, -1):
                sub = text[i : i + w]
                if sub in known_company_set:
                    if not any(bad in sub for bad in ("制度", "办法", "细则", "规定", "报告")):
                        raw_spans.append((i, i + w, sub))
                    break
        kept_spans: list[tuple[int, int, str]] = []
        for s_i, e_i, sub in sorted(raw_spans, key=lambda x: (-(x[1] - x[0]), x[0])):
            if any(ks <= s_i and e_i <= ke for ks, ke, _ in kept_spans):
                continue
            kept_spans.append((s_i, e_i, sub))
        for _, _, sub in sorted(kept_spans, key=lambda x: x[0]):
            if sub not in seen:
                seen.add(sub)
                found.append({"name": sub, "type_hint": EntityType.COMPANY.value})

    # 2. Structural clause-split + regex fallback for unseen/unregistered company mentions
    for seg in _CLAUSE_CONNECTOR_SPLIT_RE.split(text):
        if not seg:
            continue
        for raw in _COMPANY_MENTION_RE.findall(seg):
            cleaned = _STOP_PREFIX_RE.sub("", raw).strip()
            for p in _split_conjoined_companies(cleaned):
                p_clean = _STOP_PREFIX_RE.sub("", p).strip()
                if len(p_clean) < 3:
                    continue
                if any(bad in p_clean for bad in ("制度", "办法", "细则", "规定", "报告")):
                    continue
                if p_clean in seen or any(p_clean in ex or ex in p_clean for ex in seen):
                    continue
                seen.add(p_clean)
                found.append({"name": p_clean, "type_hint": EntityType.COMPANY.value})
    return found


def _parse_query_dates(text: str) -> list[date]:
    dates: list[date] = []
    for m in _HIST_DATE_RE.finditer(text):
        y = int(m.group(1))
        mo = int(m.group(2))
        d = int(m.group(3)) if m.group(3) else 28
        if 1 <= mo <= 12 and 1 <= d <= 31:
            try:
                dates.append(date(y, mo, d))
            except ValueError:
                dates.append(date(y, mo, 28))
    return dates


class Mod3AQueryPlanner:
    """Orchestrates budget verification, security predicate construction, QueryPlan, and `entities:resolve`."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        cache: StateCachePort,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._cache = cache

    async def _load_known_company_set(self) -> frozenset[str] | set[str]:
        fast_fn = getattr(self._relational, "get_company_lookup_set", None)
        if callable(fast_fn):
            return fast_fn()
        dict_fn = getattr(self._relational, "list_company_dictionary_terms", None)
        if callable(dict_fn):
            terms = await dict_fn(limit=5000)
            out: set[str] = set()
            for t in terms:
                out.add(t)
                for stem in derive_company_stems(t):
                    out.add(stem)
            return out
        return frozenset()

    async def build_evidence_query_plan(
        self, ctx: ReadRequestContext, payload: dict[str, Any]
    ) -> QueryPlan:
        check_remaining_budget_or_503(ctx, self._settings)
        predicate = build_security_predicate(ctx)
        use_primary = await bind_watermarks_and_replica(
            ctx, payload.get("min_watermark_lsn"), self._relational, self._cache
        )

        raw_query: str = payload["query"].strip()
        known_co_set = await self._load_known_company_set()
        initial_mentions = _extract_company_mentions(raw_query, known_co_set)
        parsed_dates = _parse_query_dates(raw_query)
        explicit_as_of = (
            date.fromisoformat(payload["as_of_valid_date"])
            if payload.get("as_of_valid_date")
            else None
        )

        rewritten, sess_eids, sess_doc_nos, inherited_date = await resolve_session_coreference(
            query=raw_query,
            session_id=payload.get("session_id"),
            has_explicit_company=bool(initial_mentions or payload.get("seed_entity_ids")),
            has_explicit_date=bool(explicit_as_of or parsed_dates),
            ctx=ctx,
            cache=self._cache,
            settings=self._settings,
        )

        mentions = _extract_company_mentions(rewritten, known_co_set) or initial_mentions
        cert_hmacs = [
            compute_cert_no_hmac(m.group(1), self._settings.cert_hmac_key)
            for m in _CERT_IN_QUERY_RE.finditer(rewritten)
        ]
        doc_nos = list(dict.fromkeys([*_DOC_NO_RE.findall(rewritten), *sess_doc_nos]))
        seed_eids = list(dict.fromkeys([*(payload.get("seed_entity_ids") or []), *sess_eids]))
        rel_hints = _extract_rel_hints(rewritten)

        eff_as_of = explicit_as_of or inherited_date
        if eff_as_of is None and len(parsed_dates) == 1 and any(
            k in rewritten for k in ("截至", "当时", "历史", "曾任", "原")
        ):
            eff_as_of = parsed_dates[0]

        # Classify query_mode & build up to 4 sub_queries (SPEC-008 §5.2)
        sub_queries: list[SubQuerySpec] = []
        global_intent = False

        if eff_as_of is not None:
            q_mode = QueryMode.HISTORICAL_SNAPSHOT.value
            sub_queries.append(
                SubQuerySpec(
                    sub_id="sq_1",
                    text=rewritten,
                    rel_filter=rel_hints,
                    as_of_valid_date=eff_as_of,
                )
            )
        elif len(parsed_dates) >= 2 or (
            len(parsed_dates) == 1 and any(k in rewritten for k in ("当前", "目前", "变化", "对比"))
        ):
            q_mode = QueryMode.CROSS_PERIOD_COMPARE.value
            hist_d = parsed_dates[0]
            sub_queries.append(
                SubQuerySpec(
                    sub_id="sq_1",
                    text=rewritten,
                    rel_filter=rel_hints,
                    as_of_valid_date=hist_d,
                )
            )
            sub_queries.append(
                SubQuerySpec(
                    sub_id="sq_2",
                    text=rewritten,
                    rel_filter=rel_hints,
                    as_of_valid_date=None,
                )
            )
        elif len(mentions) >= 2 or len([c for c in re.split(r"[，,；;？?]", rewritten) if c.strip()]) >= 2 and len(rel_hints) >= 2:
            q_mode = QueryMode.COMPOSITE_MULTI_ENTITY.value
            clauses = [c.strip() for c in re.split(r"[，,；;？?]", rewritten) if c.strip()][:4]
            for idx, cl in enumerate(clauses, start=1):
                sub_queries.append(
                    SubQuerySpec(
                        sub_id=f"sq_{idx}",
                        text=cl,
                        rel_filter=_extract_rel_hints(cl) or rel_hints,
                        as_of_valid_date=None,
                    )
                )
        elif not mentions and not seed_eids and any(cue in rewritten for cue in _GLOBAL_SUMMARY_CUES):
            q_mode = QueryMode.GLOBAL_TOPIC_INDUCTION.value
            global_intent = True
            sub_queries.append(SubQuerySpec(sub_id="sq_1", text=rewritten, rel_filter=rel_hints))
        else:
            q_mode = QueryMode.SINGLE_HOP_FACT.value
            sub_queries.append(SubQuerySpec(sub_id="sq_1", text=rewritten, rel_filter=rel_hints))

        return QueryPlan(
            trace_id=ctx.trace_id,
            endpoint=ctx.endpoint,
            query_mode=q_mode,
            rewritten_query=rewritten,
            extracted_cert_nos_hmac=cert_hmacs,
            extracted_doc_nos=doc_nos,
            extracted_entity_mentions=mentions,
            seed_entity_ids=seed_eids,
            rel_type_hints=rel_hints,
            doc_categories=payload.get("doc_categories"),
            historical_enabled=eff_as_of is not None,
            as_of_valid_date=eff_as_of,
            as_of_ingested_at=datetime.now(UTC) if eff_as_of else None,
            global_summary_intent=global_intent,
            sub_queries=sub_queries,
            security_predicate=predicate,
            use_primary_fallback=use_primary,
        )

    async def build_doc_hybrid_plan(
        self, ctx: ReadRequestContext, payload: dict[str, Any]
    ) -> QueryPlan:
        check_remaining_budget_or_503(ctx, self._settings)
        predicate = build_security_predicate(ctx)
        use_primary = await bind_watermarks_and_replica(
            ctx, payload.get("min_watermark_lsn"), self._relational, self._cache
        )
        q_text = payload["query"].strip()
        known_co_set = await self._load_known_company_set()
        inc_comm = bool(payload.get("include_topic_communities", True))
        is_inductive = inc_comm and any(cue in q_text for cue in _GLOBAL_SUMMARY_CUES)
        mode = (
            QueryMode.GLOBAL_TOPIC_INDUCTION.value
            if is_inductive
            else QueryMode.DOC_HYBRID.value
        )
        return QueryPlan(
            trace_id=ctx.trace_id,
            endpoint=ctx.endpoint,
            query_mode=mode,
            rewritten_query=q_text,
            extracted_doc_nos=_DOC_NO_RE.findall(q_text),
            extracted_entity_mentions=_extract_company_mentions(q_text, known_co_set),
            doc_categories=payload.get("doc_categories"),
            filter_org_codes=payload.get("filter_org_codes"),
            doc_ids=payload.get("doc_ids"),
            global_summary_intent=inc_comm,
            security_predicate=predicate,
            use_primary_fallback=use_primary,
        )

    async def resolve_entities_direct(
        self,
        ctx: ReadRequestContext,
        items: list[dict[str, Any]],
        *,
        min_watermark_lsn: str | None = None,
    ) -> list[dict[str, Any]]:
        """Execute `/v1/query/entities:resolve` with replica watermark fallback and strict isolation guards."""
        check_remaining_budget_or_503(ctx, self._settings)
        await bind_watermarks_and_replica(ctx, min_watermark_lsn, self._relational, self._cache)
        predicate = build_security_predicate(ctx)
        results: list[dict[str, Any]] = []

        async def _sanitize_and_check_visible(
            cand_ent: EntityRecord, *, probed_norm_name: str | None
        ) -> EntityRecord | None:
            if cand_ent.entity_status == EntityStatus.MERGED.value:
                return None
            if probed_norm_name and probed_norm_name.upper().startswith(
                INTERNAL_ENTITY_ALIAS_PREFIXES
            ):
                return None
            out_ent: EntityRecord | None = cand_ent
            if cand_ent.entity_type in (
                EntityType.POLICY_DOC.value,
                EntityType.CLAUSE.value,
            ):
                doc_ids = extract_policy_doc_ids(cand_ent.normalized_aliases)
                dmap = await self._relational.get_documents_map(doc_ids) if doc_ids else {}
                rel_facts = (
                    await load_policy_entity_facts_with_markers_ro(self._relational, cand_ent)
                    if has_unindexed_policy_lineage(
                        cand_ent.entity_type, cand_ent.normalized_aliases, dmap
                    )
                    else None
                )
                out_ent = sanitize_policy_entity_for_caller(
                    cand_ent, dmap, predicate, related_facts=rel_facts
                )
                if out_ent is None:
                    return None
                if probed_norm_name:
                    public_norm_aliases = {
                        normalize_entity_name(al)
                        for al in out_ent.normalized_aliases
                        if not al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
                    }
                    if (
                        probed_norm_name != normalize_entity_name(out_ent.canonical_name)
                        and probed_norm_name not in public_norm_aliases
                    ):
                        return None
            elif probed_norm_name:
                public_norm_aliases = {
                    normalize_entity_name(al)
                    for al in out_ent.normalized_aliases
                    if not al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES)
                }
                if (
                    probed_norm_name != normalize_entity_name(out_ent.canonical_name)
                    and probed_norm_name not in public_norm_aliases
                    and out_ent.entity_type != EntityType.COMPANY.value
                ):
                    return None
            if (
                out_ent is not None
                and out_ent.entity_status == EntityStatus.PROVISIONAL.value
                and not await self._relational.has_visible_fact_for_entity(
                    out_ent.entity_id, predicate
                )
            ):
                return None
            return out_ent

        for item in items:
            mkey: str = item["mention_key"]
            etype: str | None = item.get("entity_type")
            raw_name: str | None = item.get("name")
            raw_cert: str | None = item.get("cert_no")
            co_orgs: list[str] = list(item.get("co_occurring_org_entity_ids") or [])

            if not raw_name and not raw_cert:
                raise KanonError(
                    code=ErrorCode.INVALID_ARGUMENT,
                    message=f"Item {mkey!r} must provide at least one of name or cert_no",
                )

            resolved_ent: EntityRecord | None = None
            redirected_from: str | None = None
            match_type = "UNRESOLVED"

            # 1. Exact certificate HMAC lookup (via replica-aware read pool)
            if raw_cert:
                chmac = compute_cert_no_hmac(raw_cert, self._settings.cert_hmac_key)
                search_types = [etype] if etype else [EntityType.COMPANY.value, EntityType.PERSON.value]
                for st in search_types:
                    found = await self._relational.find_entity_by_cert_hmac_ro(st, chmac)
                    if found is not None:
                        cand_resolved, cand_redir = await self._relational.resolve_entity_chain(
                            found.entity_id
                        )
                        if cand_resolved is not None:
                            safe_cert_ent = await _sanitize_and_check_visible(
                                cand_resolved, probed_norm_name=None
                            )
                            if safe_cert_ent is not None:
                                resolved_ent = safe_cert_ent
                                redirected_from = cand_redir
                                match_type = "EXACT_CERT"
                                break

            # 2. Name / Alias / Co-occurring Org 1~2 hop disambiguation
            norm_n = normalize_entity_name(raw_name) if raw_name else ""
            if (
                resolved_ent is None
                and raw_name
                and norm_n
                and not has_internal_alias_prefix(norm_n)
            ):
                search_types = [etype] if etype else [EntityType.COMPANY.value, EntityType.PERSON.value]
                raw_cands: list[EntityRecord] = []
                for st in search_types:
                    raw_cands.extend(
                        await self._relational.find_entities_by_name_or_alias_ro(st, norm_n)
                    )

                cands: list[EntityRecord] = []
                for rc in raw_cands:
                    sc = await _sanitize_and_check_visible(rc, probed_norm_name=norm_n)
                    if sc is not None:
                        cands.append(sc)

                if cands:
                    person_cands = [c for c in cands if c.entity_type == EntityType.PERSON.value]
                    if person_cands and co_orgs:
                        matched_ids = await self._relational.find_active_1_to_2_hop_org_matches(
                            [p.entity_id for p in person_cands],
                            co_orgs,
                            caller_org=ctx.org_code,
                            caller_roles=ctx.access_roles,
                        )
                        if len(matched_ids) == 1:
                            resolved_ent = next(
                                p for p in person_cands if p.entity_id == matched_ids[0]
                            )
                            match_type = "CO_ORG_DISAMBIGUATED"

                    if (
                        resolved_ent is None
                        and len(cands) == 1
                        and cands[0].entity_type != EntityType.PERSON.value
                    ):
                        resolved_ent = cands[0]
                        match_type = (
                            "EXACT_NAME"
                            if resolved_ent.canonical_name == norm_n
                            else "ALIAS_MATCH"
                        )
                elif etype in (None, EntityType.COMPANY.value):
                    # Trigram / abbreviated company match fallback when unambiguous (>= 0.70)
                    lex_hits = await self._relational.search_entities_lexical(
                        norm_n, entity_type=EntityType.COMPANY.value, limit=2
                    )
                    vis_lex: list[tuple[EntityRecord, float]] = []
                    for lent, lsc in lex_hits:
                        slent = await _sanitize_and_check_visible(lent, probed_norm_name=None)
                        if slent is not None:
                            vis_lex.append((slent, lsc))
                    if len(vis_lex) == 1 and vis_lex[0][1] >= 0.70:
                        resolved_ent = vis_lex[0][0]
                        match_type = "ALIAS_MATCH"

            if resolved_ent is None:
                redirected_from = None
                match_type = "UNRESOLVED"

            results.append(
                {
                    "mention_key": mkey,
                    "match_type": match_type,
                    "redirected_from_id": redirected_from,
                    "canonical_entity": (
                        {
                            "entity_id": resolved_ent.entity_id,
                            "entity_type": resolved_ent.entity_type,
                            "canonical_name": resolved_ent.canonical_name,
                            "cert_no_masked": resolved_ent.cert_no_masked,
                            "risk_status": resolved_ent.risk_status,
                            "entity_status": resolved_ent.entity_status,
                        }
                        if resolved_ent is not None
                        else None
                    ),
                }
            )
        return results
