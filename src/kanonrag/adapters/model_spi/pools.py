"""Physically isolated dual HTTP/2 connection pools and flow control (SPEC-002 §2)."""

from __future__ import annotations

import asyncio
import random
from typing import Any

import httpx


class PoolExhaustedError(RuntimeError):
    """Raised when POOL-ONLINE concurrency semaphore (256) is saturated."""


class UpstreamModelUnavailableError(RuntimeError):
    """Raised when POOL-OFFLINE exhausts retries or upstream model gateway fails."""


class DualModelConnectionPools:
    """Isolated ONLINE_CRITICAL and OFFLINE_BATCH HTTP/2 client pools."""

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._online_sem_limit = 256
        self._online_inflight = 0
        self._extract_sem = asyncio.Semaphore(16)
        self._nli_sem = asyncio.Semaphore(24)
        self._embed_offline_sem = asyncio.Semaphore(32)

        self._online_client = httpx.AsyncClient(
            base_url=self.base_url,
            http2=transport is None,
            transport=transport,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
            headers={"X-Traffic-Priority": "ONLINE_CRITICAL"},
        )
        self._offline_client = httpx.AsyncClient(
            base_url=self.base_url,
            http2=transport is None,
            transport=transport,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
            headers={"X-Traffic-Priority": "OFFLINE_BATCH"},
        )

    @property
    def online_free_slots(self) -> int:
        return max(0, self._online_sem_limit - self._online_inflight)

    async def post_online(
        self,
        path: str,
        json_body: dict[str, Any],
        timeout_ms: int,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if self._online_inflight >= self._online_sem_limit:
            raise PoolExhaustedError("POOL-ONLINE semaphore limit (256) reached")
        self._online_inflight += 1
        try:
            read_sec = max(0.01, timeout_ms / 1000.0)
            timeout = httpx.Timeout(connect=0.05, read=read_sec, write=read_sec, pool=0.05)
            resp = await self._online_client.post(
                path, json=json_body, headers=extra_headers, timeout=timeout
            )
            resp.raise_for_status()
            return resp.json()
        finally:
            self._online_inflight -= 1

    def _select_offline_sem(self, op_kind: str) -> asyncio.Semaphore:
        if op_kind == "extract":
            return self._extract_sem
        if op_kind == "nli-score":
            return self._nli_sem
        return self._embed_offline_sem

    @staticmethod
    def _default_offline_read_timeout_sec(op_kind: str) -> float:
        if op_kind == "extract":
            return 45.0
        if op_kind == "nli-score":
            return 8.0
        return 5.0

    async def post_offline(
        self,
        op_kind: str,
        path: str,
        json_body: dict[str, Any],
        *,
        max_retries: int = 3,
        base_backoff_ms: float = 400.0,
    ) -> dict[str, Any]:
        sem = self._select_offline_sem(op_kind)
        read_sec = self._default_offline_read_timeout_sec(op_kind)
        timeout = httpx.Timeout(connect=0.5, read=read_sec, write=read_sec, pool=2.0)

        async with sem:
            last_exc: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    resp = await self._offline_client.post(path, json=json_body, timeout=timeout)
                    if resp.status_code in (429, 502, 503, 504):
                        if attempt < max_retries:
                            retry_after_hdr = resp.headers.get("Retry-After")
                            cap_ms = min(8000.0, base_backoff_ms * (2 ** (attempt + 1)))
                            sleep_ms = random.uniform(0.0, cap_ms)
                            if retry_after_hdr:
                                try:
                                    sleep_ms = max(sleep_ms, float(retry_after_hdr) * 1000.0)
                                except ValueError:
                                    pass
                            await asyncio.sleep(sleep_ms / 1000.0)
                            continue
                        raise UpstreamModelUnavailableError(
                            f"Offline SPI {path} failed with HTTP {resp.status_code}"
                        )
                    resp.raise_for_status()
                    return resp.json()
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    last_exc = exc
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500 and exc.response.status_code != 429:
                        raise UpstreamModelUnavailableError(str(exc)) from exc
                    if attempt < max_retries:
                        cap_ms = min(8000.0, base_backoff_ms * (2 ** (attempt + 1)))
                        await asyncio.sleep(random.uniform(0.0, cap_ms) / 1000.0)
                        continue
                    break
            raise UpstreamModelUnavailableError(
                f"Offline SPI {path} exhausted {max_retries} retries: {last_exc}"
            ) from last_exc

    async def close(self) -> None:
        await self._online_client.aclose()
        await self._offline_client.aclose()
