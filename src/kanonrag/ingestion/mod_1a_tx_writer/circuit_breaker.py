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
        # digest -> (status: "pending" | "committed", idempotency_key, exp_epoch_sec)
        self._local_consumed_tokens: dict[str, tuple[str, str, int]] = {}

    def recent_minute_keys(self, now: datetime | None = None) -> list[str]:
        anchor = now or datetime.now(UTC)
        win = self._settings.write_breaker_window_minutes
        return [(anchor - timedelta(minutes=i)).strftime("%Y%m%d%H%M") for i in range(win)]

    def _evict_expired_local(self, now_sec: int) -> None:
        expired = [k for k, (_, _, exp) in self._local_consumed_tokens.items() if exp < now_sec]
        for k in expired:
            self._local_consumed_tokens.pop(k, None)

    @staticmethod
    def _token_digest_and_ttl(token: str, now_sec: int) -> tuple[str, int, int]:
        clean = token.strip()
        exp_sec = int(clean.split(".")[2])
        ttl = max(1, exp_sec - now_sec + 60)
        digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        return digest, ttl, exp_sec + 60

    async def _try_reserve_or_consume_token(
        self, token: str, now_sec: int, idempotency_key: str
    ) -> bool:
        self._evict_expired_local(now_sec)
        digest, ttl, exp_bound = self._token_digest_and_ttl(token, now_sec)

        if idempotency_key:
            reserve_fn = getattr(self._cache, "reserve_override_token", None)
            if callable(reserve_fn):
                ok = await reserve_fn(digest, idempotency_key, ttl)
                if not ok:
                    return False
                self._local_consumed_tokens[digest] = ("pending", idempotency_key, exp_bound)
                return True
            prev = self._local_consumed_tokens.get(digest)
            if prev is not None:
                prev_state, prev_idem, _ = prev
                if prev_state == "committed" or prev_idem != idempotency_key:
                    return False
            self._local_consumed_tokens[digest] = ("pending", idempotency_key, exp_bound)
            return True

        # Direct call without idempotency_key: consume immediately
        consume_fn = getattr(self._cache, "consume_override_token_once", None)
        if callable(consume_fn):
            ok = await consume_fn(digest, ttl)
            if not ok:
                return False
        elif digest in self._local_consumed_tokens:
            return False
        self._local_consumed_tokens[digest] = ("committed", "", exp_bound)
        return True

    async def try_reserve_override_token(
        self,
        override_token: str | None,
        *,
        batch_source: str,
        request_sha256: str,
        idempotency_key: str = "",
        now: datetime | None = None,
    ) -> bool:
        """Verify and reserve a single-use administrative `gov2` override token."""
        if not override_token:
            return False
        now_sec = int(now.timestamp()) if now is not None else int(time.time())
        if not verify_governance_override_token(
            override_token,
            batch_source=batch_source,
            secret=self._settings.governance_override_secret,
            request_sha256=request_sha256,
            now_sec=now_sec,
        ):
            return False
        return await self._try_reserve_or_consume_token(
            override_token, now_sec, idempotency_key
        )

    async def finalize_override_token(
        self,
        override_token: str | None,
        *,
        batch_source: str,
        request_sha256: str,
        idempotency_key: str = "",
        now: datetime | None = None,
    ) -> None:
        """Finalize single-use override token consumption ONLY after `TX-MAIN` commits (#22 / P2-2)."""
        if not override_token:
            return
        now_sec = int(now.timestamp()) if now is not None else int(time.time())
        if not verify_governance_override_token(
            override_token,
            batch_source=batch_source,
            secret=self._settings.governance_override_secret,
            request_sha256=request_sha256,
            now_sec=now_sec,
        ):
            return
        digest, ttl, exp_bound = self._token_digest_and_ttl(override_token, now_sec)
        finalize_fn = getattr(self._cache, "finalize_override_token", None)
        if callable(finalize_fn):
            await finalize_fn(digest, ttl)
        else:
            consume_fn = getattr(self._cache, "consume_override_token_once", None)
            if callable(consume_fn):
                await consume_fn(digest, ttl)
        self._local_consumed_tokens[digest] = ("committed", idempotency_key, exp_bound)

    async def release_override_token(
        self,
        override_token: str | None,
        *,
        batch_source: str,
        request_sha256: str,
        idempotency_key: str = "",
        now: datetime | None = None,
    ) -> None:
        """Release a `PENDING:{idempotency_key}` reservation on `TX-MAIN` rollback without burning the nonce."""
        if not override_token or not idempotency_key:
            return
        now_sec = int(now.timestamp()) if now is not None else int(time.time())
        if not verify_governance_override_token(
            override_token,
            batch_source=batch_source,
            secret=self._settings.governance_override_secret,
            request_sha256=request_sha256,
            now_sec=now_sec,
        ):
            return
        digest, _, _ = self._token_digest_and_ttl(override_token, now_sec)
        release_fn = getattr(self._cache, "release_override_token", None)
        if callable(release_fn):
            await release_fn(digest, idempotency_key)
        prev = self._local_consumed_tokens.get(digest)
        if prev is not None and prev[0] == "pending" and prev[1] == idempotency_key:
            self._local_consumed_tokens.pop(digest, None)

    async def check_before_commit(
        self,
        batch_source: str,
        estimated_delta_edges: int,
        override_token: str | None = None,
        now: datetime | None = None,
        *,
        request_sha256: str = "",
        idempotency_key: str = "",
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
            if await self._try_reserve_or_consume_token(override_token, now_sec, idempotency_key):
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
