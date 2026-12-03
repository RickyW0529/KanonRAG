"""Tests for SPEC-001 Gateway pre-pipeline, SPEC-002 Hedged SPI pools & SPEC-004 layout/Zstd adapters."""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from kanonrag.adapters.doc_parser import (
    DocumentParserAdapter,
    LayoutQualityGateError,
    RawTableFragment,
    check_ocr_quality,
    merge_cross_page_tables,
)
from kanonrag.adapters.model_spi import (
    DualModelConnectionPools,
    ModelSPIClient,
    validate_and_normalize_vector,
)
from kanonrag.app import create_app
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.models import ReadRequestContext
from kanonrag.storage.memory import InMemoryObjectStore


@pytest.mark.asyncio
async def test_gateway_deadline_auth_role_and_rate_limit_guards() -> None:
    cfg = KanonSettings(
        runtime_mode="standalone",
        gateway_caller_qps_limit=2.0,
        gateway_caller_max_inflight=2,
    )
    app = create_app(settings=cfg)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Step 1: < 150ms remaining deadline rejected with 503 BEFORE auth check
        expired_deadline = int(time.time() * 1000) + 50
        r_503 = await client.post(
            "/v1/query/evidence:retrieve",
            headers={"X-Request-Deadline-Ms": str(expired_deadline)},
            json={"query": "测试超时拦截"},
        )
        assert r_503.status_code == 503
        assert r_503.json()["error"]["code"] == "DEADLINE_BUDGET_EXHAUSTED"
        assert r_503.headers.get("Retry-After") == "1"

        # 2. Step 2: Missing auth headers -> 401 MISSING_AUTH_HEADERS
        r_401 = await client.post("/v1/query/evidence:retrieve", json={"query": "测试鉴权"})
        assert r_401.status_code == 401
        assert r_401.json()["error"]["code"] == "MISSING_AUTH_HEADERS"

        # 3. Step 2: Governance endpoint without ROLE_KG_GOVERNOR / ROLE_DATA_STEWARD -> 403
        r_403 = await client.post(
            "/v1/governance/edges:mask",
            headers={
                "X-Caller-Id": "caller-normal",
                "X-Org-Code": "ORG_01",
                "X-Access-Roles": "ROLE_CREDIT_ANALYST",
                "Idempotency-Key": "idem-gov-403-check",
            },
            json={
                "fact_ids": ["fct_123"],
                "is_masked": True,
                "operator_id": "op1",
                "reason": "unauthorized",
            },
        )
        assert r_403.status_code == 403
        assert r_403.json()["error"]["code"] == "INSUFFICIENT_ROLE_PERMISSION"

        # 4. Step 4: Missing Idempotency-Key on write -> 400 INVALID_ARGUMENT
        r_400 = await client.post(
            "/v1/ingestion/facts:batch",
            headers={
                "X-Caller-Id": "caller-writer",
                "X-Org-Code": "ORG_01",
                "X-Access-Roles": "ROLE_CREDIT_ANALYST",
            },
            json={
                "batch_source": "SRC_1",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "facts": [],
            },
        )
        assert r_400.status_code == 400
        assert r_400.json()["error"]["code"] == "INVALID_ARGUMENT"

        # 5. Step 3: Per-caller token bucket rate limit -> 429 CALLER_RATE_LIMITED
        valid_headers = {
            "X-Caller-Id": "burst-caller",
            "X-Org-Code": "ORG_01",
            "X-Access-Roles": "ROLE_CREDIT_ANALYST",
        }
        statuses = []
        for _ in range(4):
            resp = await client.post(
                "/v1/query/evidence:retrieve",
                headers=valid_headers,
                json={"query": "测试限流"},
            )
            statuses.append(resp.status_code)
            if resp.status_code == 429:
                assert resp.json()["error"]["code"] == "CALLER_RATE_LIMITED"
                assert "Retry-After" in resp.headers
                assert "X-RateLimit-Reset-Ms" in resp.headers
        assert 429 in statuses


@pytest.mark.asyncio
async def test_adp_out_hedged_embedding_and_offline_retry() -> None:
    attempts: list[dict[str, str]] = []
    offline_calls = 0

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal offline_calls
        if request.url.path == "/spi/v1/embeddings":
            is_hedged = request.headers.get("X-Hedged-Attempt") == "1"
            prio = request.headers.get("X-Traffic-Priority", "")
            attempts.append({"hedged": str(is_hedged), "prio": prio})
            if prio == "OFFLINE_BATCH":
                offline_calls += 1
                if offline_calls == 1:
                    return httpx.Response(503, headers={"Retry-After": "0.01"})
            elif not is_hedged:
                # Primary online request stalls for 220ms so backup wins
                await asyncio.sleep(0.220)
            vec = [2.0] + [0.0] * 1023  # Non-unit norm=2.0 to test renormalization
            return httpx.Response(
                200,
                json={
                    "model_id": "emb-zh-v1",
                    "dimensions": 1024,
                    "embeddings": [vec],
                },
            )
        return httpx.Response(404)

    cfg = KanonSettings(query_embedding_hedge_delay_ms=40)
    pools = DualModelConnectionPools(
        "http://mock-spi", transport=httpx.MockTransport(mock_handler)
    )
    spi = ModelSPIClient(cfg, pools=pools)

    now_ms = int(time.time() * 1000)
    ctx = ReadRequestContext(
        trace_id="trc_hedge_test_0001",
        endpoint="/v1/query/evidence:retrieve",
        caller_id="c1",
        org_code="ORG_1",
        access_roles=["R1"],
        recv_epoch_ms=now_ms,
        deadline_epoch_ms=now_ms + 2000,
    )
    vec = await spi.embed_query_online("测试对冲备份请求", "emb-zh-v1", ctx)
    assert vec is not None
    assert abs(vec[0] - 1.0) < 1e-6  # Renormalized from 2.0 to 1.0
    assert "EMBEDDING_BACKUP_USED" in ctx.degraded_operators

    # Offline retry on 503 succeeds on 2nd attempt
    p_vecs = await spi.embed_passages_offline(["离线微批测试"], model_id="emb-zh-v1")
    assert len(p_vecs) == 1 and abs(p_vecs[0][0] - 1.0) < 1e-6
    assert offline_calls == 2

    with pytest.raises(ValueError):
        validate_and_normalize_vector([0.0] * 1024, 1024)

    await pools.close()


@pytest.mark.asyncio
async def test_cross_page_table_merger_ocr_gate_and_zstd_spillover() -> None:
    # Continuous 2-page table with repeated header deduplicated
    frags = [
        RawTableFragment(
            page_no=4,
            is_page_bottom=True,
            is_page_top=False,
            has_continuation_marker=False,
            col_widths=[0.2, 0.5, 0.3],
            rows=[
                ["序号", "被担保方名称", "担保金额(万元)"],
                ["1", "星海贸易有限公司", "3,500.00"],
            ],
            section_path="附表一",
        ),
        RawTableFragment(
            page_no=5,
            is_page_bottom=False,
            is_page_top=True,
            has_continuation_marker=True,
            col_widths=[0.21, 0.49, 0.30],
            rows=[
                ["序号", "被担保方名称", "担保金额(万元)"],
                ["2", "远航物流有限公司", "1,200.00"],
            ],
            section_path="附表一",
        ),
    ]
    merged = merge_cross_page_tables(frags)
    assert len(merged) == 1
    meta = merged[0].table_coord_meta
    assert meta is not None
    assert meta["page_span"] == [4, 5]
    assert meta["row_headers"] == ["1", "2"]

    # Continuation marker with mismatched column count raises TABLE_COLUMN_MISALIGNMENT
    bad_frags = [
        frags[0],
        RawTableFragment(
            page_no=5,
            is_page_bottom=False,
            is_page_top=True,
            has_continuation_marker=True,
            col_widths=[0.5, 0.5],
            rows=[["2", "远航物流有限公司"]],
        ),
    ]
    with pytest.raises(LayoutQualityGateError) as exc_info:
        merge_cross_page_tables(bad_frags)
    assert exc_info.value.reason == "TABLE_COLUMN_MISALIGNMENT"

    # Single-page OCR < 0.90 rejected
    with pytest.raises(LayoutQualityGateError) as ocr_exc:
        check_ocr_quality([0.98, 0.86, 0.95], threshold=0.90)
    assert ocr_exc.value.reason == "LOW_OCR_CONFIDENCE"
    assert ocr_exc.value.min_ocr == 0.86

    # > 256 KB Zstandard step-journal spillover roundtrip
    cfg = KanonSettings(ingest_journal_inline_max_bytes=1024)
    obj_store = InMemoryObjectStore()
    adapter = DocumentParserAdapter(cfg, obj_store)
    big_payload = {"blob": "华东装备担保核查" * 500}
    packed = await adapter.pack_step_artifact("doc_zst", "a" * 64, "LAYOUT_PARSE", big_payload)
    assert "__spillover_zst_uri__" in packed
    unpacked = await adapter.unpack_step_artifact(packed)
    assert unpacked == big_payload
