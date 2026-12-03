"""FastAPI Router for `GW-READ` (5 Read-Only Query Endpoints / SPEC-001 §3)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import ReadRequestContext
from kanonrag.gateway.middleware.guards import log_desensitized_access, prepare_gateway_request
from kanonrag.gateway.read_gateway.schemas import (
    DocumentsHybridRequest,
    EntitiesResolveRequest,
    EvidenceRetrieveRequest,
    SnapshotHistoryRequest,
    SubgraphTraverseRequest,
)


def _validate_model(model_cls: type, raw: dict[str, Any], trace_id: str) -> Any:
    try:
        return model_cls.model_validate(raw)
    except ValidationError as exc:
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="Request payload validation failed.",
            details={
                "errors": exc.errors(
                    include_url=False, include_context=False, include_input=False
                )
            },
            trace_id=trace_id,
        ) from exc


def create_read_gateway_router() -> APIRouter:
    router = APIRouter(tags=["GW-READ"])

    @router.post("/v1/query/evidence:retrieve")
    async def retrieve_evidence(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, ReadRequestContext)
        try:
            validated = _validate_model(EvidenceRetrieveRequest, raw_body, ctx.trace_id)
            resp = await rt.retrieval.retrieve_evidence(
                ctx, validated.model_dump(exclude_none=True)
            )
            log_desensitized_access(request, 200)
            return JSONResponse(
                status_code=200, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/query/entities:resolve")
    async def resolve_entities(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, ReadRequestContext)
        try:
            validated = _validate_model(EntitiesResolveRequest, raw_body, ctx.trace_id)
            resp = await rt.retrieval.resolve_entities(ctx, validated.model_dump())
            log_desensitized_access(request, 200)
            return JSONResponse(
                status_code=200, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/query/subgraph:traverse")
    async def traverse_subgraph(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, ReadRequestContext)
        try:
            validated = _validate_model(SubgraphTraverseRequest, raw_body, ctx.trace_id)
            resp = await rt.retrieval.traverse_subgraph(
                ctx, validated.model_dump(exclude_none=True)
            )
            log_desensitized_access(request, 200)
            return JSONResponse(
                status_code=200, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/query/documents:hybrid")
    async def documents_hybrid(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, ReadRequestContext)
        try:
            validated = _validate_model(DocumentsHybridRequest, raw_body, ctx.trace_id)
            resp = await rt.retrieval.query_documents_hybrid(
                ctx, validated.model_dump(exclude_none=True)
            )
            log_desensitized_access(request, 200)
            return JSONResponse(
                status_code=200, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/query/snapshot:history")
    async def snapshot_history(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, ReadRequestContext)
        try:
            validated = _validate_model(SnapshotHistoryRequest, raw_body, ctx.trace_id)
            resp = await rt.retrieval.query_snapshot_history(
                ctx, validated.model_dump(exclude_none=True)
            )
            log_desensitized_access(request, 200)
            return JSONResponse(
                status_code=200, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    return router
