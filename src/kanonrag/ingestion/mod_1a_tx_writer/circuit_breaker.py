"""60-minute sliding-window change-ratio circuit breaker per batch_source (SPEC-003 §3)."""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime, timedelta

from kanonrag.core.codecs.crypto import verify_governance_override_token
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.storage.ports.interfaces import RelationalStorePort, StateCachePort


class SlidingWindowCircuitBreaker:
    """Enforces 5% steady-state and 500-edge cold-start limits over 60 minute buckets."""

    def __init__(
        self,
        settings: KanonSettings,
        relational: RelationalStorePort,
        cache: StateCachePort,
    ) -> None:
        self._settings = settings
        self._relational = relational
        self._cache = cache
        self._local_consumed_tokens: dict[str, int] = {}

    def recent_minute_keys(self, now: datetime | None = None) -> list[str]:
        anchor = now or datetime.now(UTC)
        win = self._settings.write_breaker_window_minutes
        return [(anchor - timedelta(minutes=i)).strftime("%Y%m%d%H%M") for i in range(win)]

    async def _try_consume_token_once(self, token: str, now_sec: int) -> bool:
        expired = [k for k, exp in self._local_consumed_tokens.items() if exp < now_sec]
        for k in expired:
            self._local_consumed_tokens.pop(k, None)
        parts = token.strip().split(".")
        exp_sec = int(parts[2])
        ttl = max(1, exp_sec - now_sec + 60)
        digest = hashlib.sha256(token.strip().encode("utf-8")).hexdigest()
        consume_fn = getattr(self._cache, "consume_override_token_once", None)
        if callable(consume_fn):
            ok = await consume_fn(digest, ttl)
            if not ok:
                return False
        elif digest in self._local_consumed_tokens:
            return False
        self._local_consumed_tokens[digest] = exp_sec + 60
        return True

    async def check_before_commit(
        self,
        batch_source: str,
        estimated_delta_edges: int,
        override_token: str | None = None,
        now: datetime | None = None,
        *,
        request_sha256: str = "",
    ) -> None:
        if estimated_delta_edges <= 0:
            return
        now_sec = int(now.timestamp()) if now is not None else int(time.time())
        if verify_governance_override_token(
            override_token,
            batch_source=batch_source,
            secret=self._settings.governance_override_secret,
            request_sha256=request_sha256,
            now_sec=now_sec,
        ):
            assert override_token is not None
            if await self._try_consume_token_once(override_token, now_sec):
                return

        active_total = await self._relational.count_active_facts()
        mkeys = self.recent_minute_keys(now)
        window_closed = await self._cache.get_breaker_window_sum(batch_source, mkeys)

        if active_total >= self._settings.write_breaker_steady_edge_threshold:
            ratio = (window_closed + estimated_delta_edges) / float(active_total)
            if ratio > self._settings.write_breaker_max_change_ratio:
                raise KanonError(
                    code=ErrorCode.CIRCUIT_BREAKER_TRIPPED,
                    message=(
                        f"Batch source {batch_source!r} exceeded 60-minute 5% active-edge "
                        f"closure threshold (ratio={ratio:.4f})."
                    ),
                    details={
                        "batch_source": batch_source,
                        "window_closed_edges": window_closed,
                        "delta_edges": estimated_delta_edges,
                        "active_edge_total": active_total,
                    },
                )
        else:
            if estimated_delta_edges > self._settings.write_breaker_coldstart_max_edges:
                raise KanonError(
                    code=ErrorCode.CIRCUIT_BREAKER_TRIPPED,
                    message=(
                        f"Batch source {batch_source!r} exceeded cold-start single-batch "
                        f"closure limit ({estimated_delta_edges} > "
                        f"{self._settings.write_breaker_coldstart_max_edges})."
                    ),
                    details={
                        "batch_source": batch_source,
                        "window_closed_edges": window_closed,
                        "delta_edges": estimated_delta_edges,
                        "active_edge_total": active_total,
                    },
                )

    async def record_committed_closures(
        self, batch_source: str, actual_closed_count: int, now: datetime | None = None
    ) -> None:
        if actual_closed_count <= 0:
            return
        cur_min = (now or datetime.now(UTC)).strftime("%Y%m%d%H%M")
        await self._cache.incr_breaker_bucket(
            batch_source=batch_source,
            minute_key=cur_min,
            delta=actual_closed_count,
            ttl_seconds=self._settings.write_breaker_ttl_seconds,
        )
