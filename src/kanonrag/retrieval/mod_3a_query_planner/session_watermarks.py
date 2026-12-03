"""MOD-3A 3-Tier Session Coreference Resolution, Dual Watermarks & Replica Binding (SPEC-008 §4)."""

from __future__ import annotations

import asyncio
import re
from datetime import date
from typing import Any

from kanonrag.core.codecs.lsn import ZERO_LSN_HEX
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import DegradedOperator
from kanonrag.core.domain.models import ReadRequestContext
from kanonrag.storage.ports.interfaces import (
    FORCE_PRIMARY_READ_VAR,
    RelationalStorePort,
    StateCachePort,
)

_COMPANY_PRONOUNS = ("该公司", "这家企业", "上述公司", "目标集团", "借款人", "申请人")
_PERSON_PRONOUNS = ("其本人", "该自然人", "原法人")
_DOC_PRONOUNS = ("该办法", "上述细则", "原通知")
_BARE_CLAUSE_RE = re.compile(r"(?<![》）)])第[一二三四五六七八九十百零\d]+条")
_DATE_CARRY_PRONOUNS = ("同期", "同一时点")


async def bind_watermarks_and_replica(
    ctx: ReadRequestContext,
    min_watermark_lsn: str | None,
    relational: RelationalStorePort,
    cache: StateCachePort,
) -> bool:
    """Read `graph_lsn` & `doc_lsn` and decide whether to fall back from replica to primary (SPEC-008 §4.2)."""
    refresh_fn = getattr(relational, "refresh_lsn_watermarks", None)
    if callable(refresh_fn):
        await refresh_fn()

    g_lsn, d_lsn = await cache.get_dual_watermarks()
    ctx.graph_lsn = g_lsn or ZERO_LSN_HEX
    ctx.doc_lsn = d_lsn or ZERO_LSN_HEX

    required_lsn = max(min_watermark_lsn or ZERO_LSN_HEX, ctx.graph_lsn, ctx.doc_lsn)
    if required_lsn == ZERO_LSN_HEX:
        FORCE_PRIMARY_READ_VAR.set(False)
        return False

    # Compare target (tli, lsn) prefix [0:20] against replica replay position
    replica_lsn = relational.replica_replay_lsn_hex()
    if replica_lsn[:20] < required_lsn[:20]:
        ctx.mark_degraded(DegradedOperator.REPLICA_FALLBACK.value)
        FORCE_PRIMARY_READ_VAR.set(True)
        return True
    FORCE_PRIMARY_READ_VAR.set(False)
    return False


async def resolve_session_coreference(
    query: str,
    session_id: str | None,
    has_explicit_company: bool,
    has_explicit_date: bool,
    ctx: ReadRequestContext,
    cache: StateCachePort,
    settings: KanonSettings,
) -> tuple[str, list[str], list[str], date | None]:
    """Read recent 5 turns (15ms hard cap) and resolve pronouns deterministically (SPEC-008 §4.1)."""
    if not session_id:
        return query, [], [], None

    try:
        turns: list[dict[str, Any]] = await asyncio.wait_for(
            cache.read_session_turns(
                ctx.caller_id,
                ctx.org_code,
                session_id,
                max_turns=settings.query_session_max_turns,
                ttl_seconds=settings.query_session_ttl_minutes * 60,
            ),
            timeout=0.015,
        )
    except Exception:
        return query, [], [], None

    if not turns:
        return query, [], [], None

    rewritten = query
    resolved_entity_ids: list[str] = []
    resolved_doc_nos: list[str] = []
    inherited_date: date | None = None

    # 1. Company pronoun binding
    if not has_explicit_company and any(p in query for p in _COMPANY_PRONOUNS):
        for turn in turns:
            comp = next(
                (e for e in (turn.get("entities") or []) if e.get("type") == "Company"),
                None,
            )
            if comp:
                resolved_entity_ids.append(comp["id"])
                for p in _COMPANY_PRONOUNS:
                    if p in rewritten:
                        rewritten = rewritten.replace(p, comp["name"])
                break

    # 2. Person pronoun binding
    if any(p in query for p in _PERSON_PRONOUNS):
        for turn in turns:
            pers = next(
                (e for e in (turn.get("entities") or []) if e.get("type") == "Person"),
                None,
            )
            if pers:
                resolved_entity_ids.append(pers["id"])
                for p in _PERSON_PRONOUNS:
                    if p in rewritten:
                        rewritten = rewritten.replace(p, pers["name"])
                break

    # 3. Policy doc_no pronoun / bare clause binding
    if any(p in query for p in _DOC_PRONOUNS) or (
        _BARE_CLAUSE_RE.search(query) and "号" not in query and "《" not in query
    ):
        for turn in turns:
            dnos = turn.get("doc_nos") or []
            if dnos:
                doc_no = dnos[0]
                resolved_doc_nos.append(doc_no)
                for p in _DOC_PRONOUNS:
                    if p in rewritten:
                        rewritten = rewritten.replace(p, doc_no)
                if doc_no not in rewritten:
                    rewritten = f"{doc_no} {rewritten}"
                break

    # 4. Date carryover
    if not has_explicit_date and any(p in query for p in _DATE_CARRY_PRONOUNS):
        for turn in turns:
            ad = turn.get("as_of_date")
            if ad:
                try:
                    inherited_date = date.fromisoformat(str(ad))
                    break
                except ValueError:
                    pass

    return rewritten, resolved_entity_ids, resolved_doc_nos, inherited_date
