"""Idempotent execution lease state machine (`TX-IDEM-ACQUIRE` / SPEC-003 §2.1)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.models import WriteRequestContext
from kanonrag.storage.ports.interfaces import RelationalStorePort


def is_retryable_active_cert_conflict(exc: BaseException) -> bool:
    """Return True if `exc` is a transient `uq_kb_entities_cert_active` race across concurrent writers."""
    sqlstate = getattr(exc, "sqlstate", None)
    constraint = getattr(exc, "constraint_name", None)
    msg = f"{exc} {getattr(exc, 'message', '')}"
    if sqlstate == "23505" and (
        constraint == "uq_kb_entities_cert_active"
        or "uq_kb_entities_cert_active" in msg
    ):
        return True
    return (
        "uq_kb_entities_cert_active" in msg
        or "Duplicate active cert_no_hmac" in msg
    )


class IdempotencyGuard:
    """Acquires 60s IN_PROGRESS lease before TX-MAIN and cleans up on rollback."""

    def __init__(self, settings: KanonSettings, relational: RelationalStorePort) -> None:
        self._settings = settings
        self._relational = relational

    async def execute_idempotent(
        self,
        ctx: WriteRequestContext,
        tx_runner: Callable[[Any], Awaitable[tuple[int, dict[str, Any]]]],
    ) -> tuple[int, dict[str, Any]]:
        state, idem_rec = await self._relational.acquire_idempotency_lease(
            idempotency_key=ctx.idempotency_key,
            request_sha256=ctx.request_sha256,
            lease_seconds=self._settings.write_idempotency_lease_seconds,
        )
        if state == "COMPLETED" and idem_rec.response_json is not None:
            return int(idem_rec.http_status or 200), idem_rec.response_json

        try:
            max_attempts = 3
            for attempt in range(max_attempts):
                try:
                    return await tx_runner(idem_rec.created_date)
                except Exception as exc:
                    if attempt + 1 < max_attempts and is_retryable_active_cert_conflict(exc):
                        continue
                    raise
            raise RuntimeError("Unreachable idempotency retry exit")
        except Exception:
            await self._relational.release_idempotency_lease(
                created_date=idem_rec.created_date,
                idempotency_key=ctx.idempotency_key,
            )
            raise
