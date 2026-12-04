"""FastAPI Router for `GW-WRITE` (6 Ingestion & Governance Endpoints / SPEC-001 §4)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from kanonrag.core.domain.errors import ErrorCode, KanonError
from kanonrag.core.domain.models import WriteRequestContext
from kanonrag.gateway.middleware.guards import log_desensitized_access, prepare_gateway_request
from kanonrag.gateway.write_gateway.schemas import (
    DocumentSubmitRequest,
    EdgesMaskRequest,
    EntitiesMergeRequest,
    FactsBatchRequest,
    ReviewDecisionRequest,
    VersionsSupersedeRequest,
)

logger = logging.getLogger("kanonrag.gateway.write")


def _validate_write_model(model_cls: type, raw: dict[str, Any], trace_id: str) -> Any:
    try:
        return model_cls.model_validate(raw)
    except ValidationError as exc:
        raise KanonError(
            code=ErrorCode.INVALID_ARGUMENT,
            message="Write/Governance request payload validation failed.",
            details={
                "errors": exc.errors(
                    include_url=False, include_context=False, include_input=False
                )
            },
            trace_id=trace_id,
        ) from exc


def create_write_gateway_router() -> APIRouter:
    router = APIRouter(tags=["GW-WRITE"])

    @router.post("/v1/ingestion/documents")
    async def ingest_document(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, WriteRequestContext)
        try:
            validated = _validate_write_model(DocumentSubmitRequest, raw_body, ctx.trace_id)
            status_code, resp = await rt.mod_1a.submit_document(ctx, validated.model_dump())
            if rt.auto_sync_in_standalone:
                try:
                    await rt.sync_once()
                except Exception:
                    logger.warning(
                        "Standalone post-commit sync encountered error for doc_id=%s",
                        validated.doc_id,
                        exc_info=True,
                    )
            log_desensitized_access(request, status_code)
            return JSONResponse(
                status_code=status_code, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/ingestion/facts:batch")
    async def ingest_facts_batch(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, WriteRequestContext)
        try:
            validated = _validate_write_model(FactsBatchRequest, raw_body, ctx.trace_id)
            status_code, resp = await rt.mod_1a.submit_facts_batch(
                ctx, validated.model_dump(exclude_none=True)
            )
            if rt.auto_sync_in_standalone:
                await rt.sync_once()
            log_desensitized_access(request, status_code)
            return JSONResponse(
                status_code=status_code, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/governance/versions:supersede")
    async def governance_supersede(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, WriteRequestContext)
        try:
            validated = _validate_write_model(VersionsSupersedeRequest, raw_body, ctx.trace_id)
            status_code, resp = await rt.mod_1a.supersede_document_version(
                ctx, validated.model_dump()
            )
            if rt.auto_sync_in_standalone:
                await rt.sync_once()
            log_desensitized_access(request, status_code)
            return JSONResponse(
                status_code=status_code, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/governance/edges:mask")
    async def governance_mask_edges(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, WriteRequestContext)
        try:
            validated = _validate_write_model(EdgesMaskRequest, raw_body, ctx.trace_id)
            status_code, resp = await rt.mod_1a.mask_or_unmask_edges(ctx, validated.model_dump())
            if rt.auto_sync_in_standalone:
                await rt.sync_once()
            log_desensitized_access(request, status_code)
            return JSONResponse(
                status_code=status_code, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/governance/entities:merge")
    async def governance_merge_entities(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, WriteRequestContext)
        try:
            validated = _validate_write_model(EntitiesMergeRequest, raw_body, ctx.trace_id)
            status_code, resp = await rt.mod_1a.merge_or_split_entities(
                ctx, validated.model_dump()
            )
            if rt.auto_sync_in_standalone:
                await rt.sync_once()
            log_desensitized_access(request, status_code)
            return JSONResponse(
                status_code=status_code, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    @router.post("/v1/governance/reviews:decide")
    async def governance_decide_review(request: Request) -> JSONResponse:
        rt = request.app.state.kanon_runtime
        ctx, raw_body, ticket = await prepare_gateway_request(request, rt.settings, rt.rate_limiter)
        assert isinstance(ctx, WriteRequestContext)
        try:
            validated = _validate_write_model(ReviewDecisionRequest, raw_body, ctx.trace_id)
            status_code, resp = await rt.mod_1a.decide_review_ticket(
                ctx, validated.model_dump(exclude_none=True)
            )
            if rt.auto_sync_in_standalone:
                await rt.sync_once()
            log_desensitized_access(request, status_code)
            return JSONResponse(
                status_code=status_code, content=resp, headers={"X-Trace-Id": ctx.trace_id}
            )
        finally:
            rt.rate_limiter.release(*ticket)

    return router
