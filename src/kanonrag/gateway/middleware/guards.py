"""5-Step Gateway Pre-Processing Pipeline, Sliding Token Bucket & Desensitized Access Log (SPEC-001 §2)."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from kanonrag.core.codecs.ids import compute_request_sha256, make_trace_id
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import GOVERNANCE_ALLOWED_ROLES
from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import ReadRequestContext, WriteRequestContext

logger = logging.getLogger("kanonrag.gateway.access")

_CALLER_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{2,64}$")
_ORG_CODE_RE = re.compile(r"^[A-Za-z0-9_-]{2,32}$")
_ROLE_RE = re.compile(r"^[A-Za-z0-9_:-]{2,64}$")
_IDEM_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]{8,128}$")
_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")

GOVERNANCE_PATHS: frozenset[str] = frozenset(
    {
        "/v1/governance/versions:supersede",
        "/v1/governance/edges:mask",
        "/v1/governance/entities:merge",
        "/v1/governance/reviews:decide",
    }
)


@dataclass(slots=True)
class _CallerQuotaState:
    tokens: float
    last_refill_sec: float
    inflight: int = 0


@dataclass(slots=True)
class GatewayRateLimiter:
    """Per `(pool, caller_id, endpoint)` token bucket & max in-flight concurrency limiter."""

    qps_limit: float
    max_inflight: int
    buckets: dict[tuple[str, str, str], _CallerQuotaState] = field(default_factory=dict)

    def try_acquire(self, pool: str, caller_id: str, endpoint: str) -> None:
        now_sec = time.monotonic()
        key = (pool, caller_id, endpoint)
        state = self.buckets.get(key)
        burst = max(1.0, self.qps_limit)
        if state is None:
            state = _CallerQuotaState(tokens=burst, last_refill_sec=now_sec, inflight=0)
            self.buckets[key] = state
        else:
            elapsed = max(0.0, now_sec - state.last_refill_sec)
            state.tokens = min(burst, state.tokens + elapsed * self.qps_limit)
            state.last_refill_sec = now_sec

        if state.inflight >= self.max_inflight or state.tokens < 1.0:
            deficit = max(0.0, 1.0 - state.tokens)
            reset_ms = max(50, int((deficit / max(0.1, self.qps_limit)) * 1000))
            retry_sec = max(1, math.ceil(reset_ms / 1000.0))
            raise KanonError(
                code=ErrorCode.CALLER_RATE_LIMITED,
                message=f"Caller {caller_id!r} exceeded rate or concurrency quota.",
                headers={
                    "Retry-After": str(retry_sec),
                    "X-RateLimit-Reset-Ms": str(reset_ms),
                },
            )

        state.tokens -= 1.0
        state.inflight += 1

    def release(self, pool: str, caller_id: str, endpoint: str) -> None:
        key = (pool, caller_id, endpoint)
        st = self.buckets.get(key)
        if st and st.inflight > 0:
            st.inflight -= 1


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden by RFC 8259 / RFC 8785")


def extract_or_generate_trace_id(request: Request) -> str:
    raw = request.headers.get("X-Trace-Id")
    if not raw:
        return make_trace_id()
    val = raw.strip()
    if not _TRACE_ID_RE.fullmatch(val):
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="X-Trace-Id must match ^[A-Za-z0-9_-]{16,64}$",
        )
    return val


def _extract_auth_headers(request: Request, trace_id: str) -> tuple[str, str, list[str]]:
    caller_id = (request.headers.get("X-Caller-Id") or "").strip()
    org_code = (request.headers.get("X-Org-Code") or "").strip()
    raw_roles = (request.headers.get("X-Access-Roles") or "").strip()

    if not caller_id or not _CALLER_ID_RE.fullmatch(caller_id):
        raise KanonError(
            code=ErrorCode.MISSING_AUTH_HEADERS,
            message="Missing or malformed X-Caller-Id header.",
            trace_id=trace_id,
        )
    if not org_code or not _ORG_CODE_RE.fullmatch(org_code):
        raise KanonError(
            code=ErrorCode.MISSING_AUTH_HEADERS,
            message="Missing or malformed X-Org-Code header.",
            trace_id=trace_id,
        )
    if not raw_roles:
        raise KanonError(
            code=ErrorCode.MISSING_AUTH_HEADERS,
            message="Missing X-Access-Roles header.",
            trace_id=trace_id,
        )
    roles: list[str] = []
    for part in raw_roles.split(","):
        r = part.strip()
        if not r:
            continue
        if not _ROLE_RE.fullmatch(r):
            raise KanonError(
                code=ErrorCode.MISSING_AUTH_HEADERS,
                message=f"Invalid role token in X-Access-Roles: {r!r}",
                trace_id=trace_id,
            )
        if r not in roles:
            roles.append(r)
    if not roles:
        raise KanonError(
            code=ErrorCode.MISSING_AUTH_HEADERS,
            message="X-Access-Roles resolved to empty role list.",
            trace_id=trace_id,
        )
    return caller_id, org_code, roles


async def prepare_gateway_request(
    request: Request,
    settings: KanonSettings,
    limiter: GatewayRateLimiter,
) -> tuple[ReadRequestContext | WriteRequestContext, dict[str, Any], tuple[str, str, str]]:
    """Execute Steps 1~4 in fixed order per SPEC-001 §2.2."""
    path = request.url.path
    is_read = path.startswith("/v1/query/")
    pool_name = "GW-READ" if is_read else "GW-WRITE"

    # Step 1: Receive timing & remaining deadline budget check
    recv_ms = int(time.time() * 1000)
    trace_id = extract_or_generate_trace_id(request)
    request.state.trace_id = trace_id
    request.state.recv_epoch_ms = recv_ms

    raw_deadline = request.headers.get("X-Request-Deadline-Ms")
    if raw_deadline is not None and raw_deadline.strip() != "":
        try:
            deadline_ms = int(raw_deadline.strip())
            if deadline_ms <= 0:
                raise ValueError("non-positive deadline")
        except ValueError as exc:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message="X-Request-Deadline-Ms must be a 64-bit positive integer.",
                trace_id=trace_id,
            ) from exc
        rem_at_entry = deadline_ms - int(time.time() * 1000)
        request.state.remaining_ms_at_entry = rem_at_entry
        if rem_at_entry < settings.gateway_min_remaining_budget_ms:
            raise KanonError(
                code=ErrorCode.DEADLINE_BUDGET_EXHAUSTED,
                message=(
                    f"Entry remaining budget ({rem_at_entry}ms) is below "
                    f"{settings.gateway_min_remaining_budget_ms}ms threshold."
                ),
                headers={"Retry-After": "1"},
                trace_id=trace_id,
            )
    else:
        default_budget = (
            settings.gateway_default_read_budget_ms
            if is_read
            else settings.gateway_default_write_budget_ms
        )
        deadline_ms = recv_ms + default_budget
        request.state.remaining_ms_at_entry = default_budget

    # Step 2: Identity header extraction & governance role check
    caller_id, org_code, roles = _extract_auth_headers(request, trace_id)
    request.state.caller_id = caller_id
    request.state.org_code = org_code

    if path in GOVERNANCE_PATHS and not GOVERNANCE_ALLOWED_ROLES.intersection(roles):
        raise KanonError(
            code=ErrorCode.INSUFFICIENT_ROLE_PERMISSION,
            message="Governance endpoint requires ROLE_KG_GOVERNOR or ROLE_DATA_STEWARD.",
            trace_id=trace_id,
        )

    # Step 3: Per-caller rate & in-flight quota check
    limiter.try_acquire(pool_name, caller_id, path)
    quota_ticket = (pool_name, caller_id, path)

    try:
        # Step 4: Body size limit, JSON parse & RFC 8785 SHA-256
        max_bytes = (
            settings.gateway_read_max_body_bytes
            if is_read
            else settings.gateway_write_max_body_bytes
        )
        raw_body = await request.body()
        if len(raw_body) > max_bytes:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"Request body size ({len(raw_body)} bytes) exceeds {max_bytes} bytes limit.",
                trace_id=trace_id,
            )
        try:
            body_obj = (
                json.loads(
                    raw_body.decode("utf-8"),
                    parse_constant=_reject_nonfinite_json_constant,
                )
                if raw_body
                else {}
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"Malformed or non-finite JSON request body: {exc}",
                trace_id=trace_id,
            ) from exc
        if not isinstance(body_obj, dict):
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message="Top-level JSON body must be an object.",
                trace_id=trace_id,
            )

        if is_read:
            r_ctx = ReadRequestContext(
                trace_id=trace_id,
                endpoint=path,
                caller_id=caller_id,
                org_code=org_code,
                access_roles=roles,
                recv_epoch_ms=recv_ms,
                deadline_epoch_ms=deadline_ms,
            )
            return r_ctx, body_obj, quota_ticket

        idem_key = (request.headers.get("Idempotency-Key") or "").strip()
        if not idem_key or not _IDEM_KEY_RE.fullmatch(idem_key):
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message="Write/Governance endpoints require Idempotency-Key matching ^[A-Za-z0-9_.:-]{8,128}$.",
                trace_id=trace_id,
            )
        try:
            req_sha = compute_request_sha256(body_obj)
        except (ValueError, TypeError) as exc:
            raise KanonError(
                code=ErrorCode.INVALID_ARGUMENT,
                message=f"Request JSON contains unsupported or non-finite values: {exc}",
                trace_id=trace_id,
            ) from exc
        w_ctx = WriteRequestContext(
            trace_id=trace_id,
            endpoint=path,
            caller_id=caller_id,
            org_code=org_code,
            access_roles=roles,
            idempotency_key=idem_key,
            request_sha256=req_sha,
            recv_epoch_ms=recv_ms,
            deadline_epoch_ms=deadline_ms,
            governance_override_token=request.headers.get("X-Governance-Override-Token"),
        )
        return w_ctx, body_obj, quota_ticket
    except Exception:
        limiter.release(*quota_ticket)
        raise


def log_desensitized_access(request: Request, http_status: int) -> None:
    """Step 5: Log only metadata; never log request body or plaintext certificate numbers."""
    recv_ms = getattr(request.state, "recv_epoch_ms", int(time.time() * 1000))
    latency_ms = max(0, int(time.time() * 1000) - recv_ms)
    logger.info(
        "access trace_id=%s endpoint=%s caller_id=%s org_code=%s http_status=%d latency_ms=%d remaining_ms_at_entry=%s",
        getattr(request.state, "trace_id", "-"),
        request.url.path,
        getattr(request.state, "caller_id", "-"),
        getattr(request.state, "org_code", "-"),
        http_status,
        latency_ms,
        getattr(request.state, "remaining_ms_at_entry", "-"),
    )


def build_kanon_error_response(request: Request, err: KanonError) -> JSONResponse:
    trace_id = err.trace_id or getattr(request.state, "trace_id", None) or make_trace_id()
    hdrs = {"X-Trace-Id": trace_id, **err.headers}
    log_desensitized_access(request, err.http_status)
    safe_body = jsonable_encoder(
        err.to_response_body(trace_id), custom_encoder={Exception: str}
    )
    return JSONResponse(
        status_code=err.http_status,
        content=safe_body,
        headers=hdrs,
    )


def build_validation_error_response(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    err = KanonError(
        code=ErrorCode.INVALID_ARGUMENT,
        message="Request body failed schema or constraint validation.",
        details={"validation_errors": exc.errors()},
    )
    return build_kanon_error_response(request, err)
