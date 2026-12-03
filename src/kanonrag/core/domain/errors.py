"""Global unified error code dictionary and HTTP exception envelope (SPEC-000 §4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    MISSING_AUTH_HEADERS = "MISSING_AUTH_HEADERS"
    INSUFFICIENT_ROLE_PERMISSION = "INSUFFICIENT_ROLE_PERMISSION"
    RESOURCE_NOT_FOUND = "RESOURCE_NOT_FOUND"
    IDEMPOTENCY_CONFLICT_IN_PROGRESS = "IDEMPOTENCY_CONFLICT_IN_PROGRESS"
    IDEMPOTENCY_PAYLOAD_MISMATCH = "IDEMPOTENCY_PAYLOAD_MISMATCH"
    CIRCUIT_BREAKER_TRIPPED = "CIRCUIT_BREAKER_TRIPPED"
    DOMAIN_CONSTRAINT_VIOLATION = "DOMAIN_CONSTRAINT_VIOLATION"
    CALLER_RATE_LIMITED = "CALLER_RATE_LIMITED"
    DEADLINE_BUDGET_EXHAUSTED = "DEADLINE_BUDGET_EXHAUSTED"
    STORAGE_OR_UPSTREAM_UNAVAILABLE = "STORAGE_OR_UPSTREAM_UNAVAILABLE"


ERROR_META: dict[ErrorCode, tuple[int, bool]] = {
    ErrorCode.INVALID_ARGUMENT: (400, False),
    ErrorCode.MISSING_AUTH_HEADERS: (401, False),
    ErrorCode.INSUFFICIENT_ROLE_PERMISSION: (403, False),
    ErrorCode.RESOURCE_NOT_FOUND: (404, False),
    ErrorCode.IDEMPOTENCY_CONFLICT_IN_PROGRESS: (409, True),
    ErrorCode.IDEMPOTENCY_PAYLOAD_MISMATCH: (409, False),
    ErrorCode.CIRCUIT_BREAKER_TRIPPED: (422, False),
    ErrorCode.DOMAIN_CONSTRAINT_VIOLATION: (422, False),
    ErrorCode.CALLER_RATE_LIMITED: (429, True),
    ErrorCode.DEADLINE_BUDGET_EXHAUSTED: (503, True),
    ErrorCode.STORAGE_OR_UPSTREAM_UNAVAILABLE: (503, True),
}


@dataclass(slots=True)
class KanonError(Exception):
    """Structured domain/gateway error converted to SPEC-000 §4 JSON envelope."""

    code: ErrorCode
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    trace_id: str | None = None

    @property
    def http_status(self) -> int:
        return ERROR_META[self.code][0]

    @property
    def retryable(self) -> bool:
        return ERROR_META[self.code][1]

    def to_response_body(self, fallback_trace_id: str) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code.value,
                "message": self.message,
                "http_status": self.http_status,
                "trace_id": self.trace_id or fallback_trace_id,
                "retryable": self.retryable,
                "details": self.details,
            }
        }
