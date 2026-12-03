"""Tests for SPEC-005 (MOD-2A), SPEC-006 (MOD-2B Leiden & 6-stage Model Switch) & SPEC-007 (MOD-2C)."""

from __future__ import annotations

import hashlib

import httpx
import pytest

from kanonrag.app import KanonRuntime, create_app
from kanonrag.core.codecs import compute_bucket_id, encode_lsn_hex
from kanonrag.core.config.settings import KanonSettings


@pytest.mark.asyncio
async def test_lua_watermark_state_machine_and_redis_restart_self_healing() -> None:
    cfg = KanonSettings(runtime_mode="standalone", sync_cdc_partitions=4)
    rt = KanonRuntime(settings=cfg, auto_sync_in_standalone=False)

    lsn_1 = encode_lsn_hex(1, 100, 1)
    lsn_2 = encode_lsn_hex(1, 200, 1)

    # Report partitions 0..2 -> WAITING_ALL_PARTITIONS
    for p in range(3):
        res = await rt.watermarks.report_partition_lsn("graph", p, lsn_2)
        assert res.status == "WAITING_ALL_PARTITIONS"

    # Report partition 3 with smaller lsn_1 -> global advances to min(lsn_1, lsn_2) == lsn_1
    res_3 = await rt.watermarks.report_partition_lsn("graph", 3, lsn_1)
    assert res_3.status == "ADVANCED"
    assert res_3.global_lsn_hex == lsn_1

    # Non-monotonic LSN on partition 3 is skipped
    res_dup = await rt.watermarks.report_partition_lsn("graph", 3, lsn_1)
    assert res_dup.status == "NON_MONOTONIC_SKIPPED"

    # Simulate Redis volatile memory wipe -> self-healing re-registers epoch automatically
    rt.storage.cache.clear_for_restart_simulation()  # type: ignore[attr-defined]
    for p in range(4):
        r_heal = await rt.watermarks.report_partition_lsn("graph", p, lsn_2)
        assert r_heal.applied is True
    g_wm, _ = await rt.storage.cache.get_dual_watermarks()
    assert g_wm == lsn_2


@pytest.mark.asyncio
async def test_leiden_clustering_256_bucket_reconciliation_and_6_stage_model_switch() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)

    doc_text = (
        "第一章 制造业授信准入\n\n"
        "第一条 专精特新企业授信审查应核实核心技术专利与上下游结算流水。\n\n"
        "第二章 关联担保敞口管理\n\n"
        "第二条 跨集团连带责任保证担保应纳入统一授信敞口限额管理。\n"
    ).encode()
    doc_sha = hashlib.sha256(doc_text).hexdigest()
    doc_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/pol_comm.md", doc_text)

    headers = {
        "X-Caller-Id": "sync-tester",
        "X-Org-Code": "ORG_HQ_0001",
        "X-Access-Roles": "ROLE_CREDIT_ANALYST,ROLE_KG_GOVERNOR",
    }

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-sync-f1"},
            json={
                "batch_source": "SYNC_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_type": "Company", "canonical_name": "华芯微电子有限公司", "cert_no": "913100005555666677"},
                    {"entity_type": "Company", "canonical_name": "长三角创投集团", "cert_no": "913100005555666688"},
                ],
                "facts": [
                    {
                        "subj_cert_no": "913100005555666688",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "913100005555666677",
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "rel_sub_type": "连带责任保证",
                        "external_biz_key": "GUAR-SYNC-01",
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers={**headers, "Idempotency-Key": "idem-sync-d1"},
            json={
                "doc_id": "doc_pol_leiden_01",
                "doc_title": "制造业专精特新授信与关联担保管理办法",
                "masked_doc_title": "内部制度",
                "doc_no": "管发〔2026〕11号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_HQ_0001",
                "acl_roles": ["ROLE_CREDIT_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": doc_uri,
                "content_sha256": doc_sha,
            },
        )

    # 1. Two-level Leiden community clustering (`gamma=0.5` L1 & `gamma=1.2` L2)
    built_comms = await rt.community_builder.recompute_leiden_for_category("POLICY")
    assert any(c.community_level == 1 for c in built_comms)
    assert any(c.community_level == 2 and c.parent_community_id is not None for c in built_comms)

    # 2. Inject corruption in Graph Store (drop active edge) -> MOD-2C bucket reconciler detects & repairs!
    active_fact = next(f for f in rt.storage.relational.facts.values() if f.rel_type == "GUARANTEES")
    target_bucket = compute_bucket_id(active_fact.fact_id)
    rt.storage.graph.active_edges.pop(active_fact.fact_id)  # type: ignore[attr-defined]
    assert active_fact.fact_id not in rt.storage.graph.active_edges  # type: ignore[attr-defined]

    rec_res = await rt.reconciler.reconcile_single_bucket("GRAPH_FACT", target_bucket)
    assert rec_res["repaired_count"] == 1

    # Drain repair event through MOD-2B-1 -> active edge restored!
    await rt.graph_consumer.poll_all_partitions_once()
    assert active_fact.fact_id in rt.storage.graph.active_edges  # type: ignore[attr-defined]

    # 3. Verify In_Flight_Skip: an existing fact updated in primary DB to L2 > cur_wm while CDC is paused
    #    causes source scan (<= safe_lsn) to omit L2 while graph still holds L1, and Step 3 skips it as in-flight!
    rt.auto_sync_in_standalone = False
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_upd = await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-sync-inflight"},
            json={
                "batch_source": "SYNC_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "facts": [
                    {
                        "subj_cert_no": "913100005555666688",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "913100005555666677",
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "rel_sub_type": "连带责任保证",
                        "external_biz_key": "GUAR-SYNC-01",
                        "rel_props": {"amount_wanyuan": 5000},
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        assert r_upd.status_code == 200
    skip_res = await rt.reconciler.reconcile_single_bucket("GRAPH_FACT", target_bucket)
    assert skip_res["skipped_inflight"] == 1
    assert skip_res["repaired_count"] == 0

    # Flush everything cleanly before model switch
    await rt.sync_once()

    # 4. Zero-downtime 6-stage vector model switch (`emb-zh-v1` -> `emb-zh-v2`)
    sw_res = await rt.model_switcher.switch_to_model("emb-zh-v2", drop_old_immediately=True)
    assert sw_res["active_model_id"] == "emb-zh-v2"
    assert sw_res["verified_buckets"] == 256
    assert sw_res["stages"] == [
        "CREATING",
        "SNAPSHOT_BACKFILL",
        "INDEX_BUILDING",
        "DELTA_CATCHUP",
        "ACTIVE_SERVING",
        "DETACHED_DROPPED",
    ]
    assert "emb-zh-v1" not in rt.storage.relational.chunk_embeddings  # type: ignore[attr-defined]
    assert len(rt.storage.relational.chunk_embeddings["emb-zh-v2"]) > 0  # type: ignore[attr-defined]
