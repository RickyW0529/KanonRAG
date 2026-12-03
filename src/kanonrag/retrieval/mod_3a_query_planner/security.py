"""MOD-3A Security Filter Predicate Builder (SPEC-008 §3)."""

from __future__ import annotations

from kanonrag.core.domain.models import ReadRequestContext, SecurityFilterPredicate


def build_security_predicate(ctx: ReadRequestContext) -> SecurityFilterPredicate:
    return SecurityFilterPredicate(
        caller_org=ctx.org_code,
        caller_roles=frozenset(ctx.access_roles),
    )
