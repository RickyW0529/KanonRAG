"""Adversarial regression tests for security, ordering, schema, reconciler, and production driver paths."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from kanonrag.adapters.doc_parser.layout_merger import (
    LayoutQualityGateError,
    RawTableFragment,
    check_ocr_quality,
    merge_cross_page_tables,
)
from kanonrag.app import KanonRuntime, create_app
from kanonrag.core.codecs.ids import compute_bucket_id, jcs_canonicalize
from kanonrag.core.codecs.lsn import encode_lsn_hex
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import CdcEventType, EntityType, VisibilityTier
from kanonrag.core.domain.models import (
    CdcEventEnvelope,
    ChunkEmbeddingRecord,
    ChunkRecord,
    CommunityRecord,
    DocumentRecord,
    GraphEmbeddingRecord,
    SecurityFilterPredicate,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import TxOpCounter
from kanonrag.ingestion.mod_1a_tx_writer.governance import execute_review_decision_in_tx
from kanonrag.ingestion.mod_1b_doc_pipeline.disambiguator import disambiguate_document_candidates
from kanonrag.ingestion.mod_1b_doc_pipeline.verifier import verify_exact_evidence_in_chunk
from kanonrag.storage.kafka_s3.production_bus import MinioHttpObjectStore
from kanonrag.storage.memory.standalone_stores import GraphEdgeView
from kanonrag.storage.neo4j.graph_store import Neo4jGraphStore
from kanonrag.storage.ports.interfaces import FORCE_PRIMARY_READ_VAR
from kanonrag.storage.postgres.partition_manager import PostgresPartitionManager
from kanonrag.storage.postgres.repositories import (
    PostgresRelationalStore,
    _parse_tsvector_tokens,
    _row_to_fact,
)
from kanonrag.storage.redis_cache.state_store import RedisStateStore
from kanonrag.synchronization.mod_2a_cdc_dispatcher.capture import (
    OutboxGapBarrierScanner,
    PostgresLogicalSlotScanner,
)


@pytest.mark.asyncio
async def test_provisional_strict_isolated_security_across_batch_split_and_all_read_endpoints() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    model_id = rt.settings.active_embedding_model_id

    org_a_headers = {
        "X-Caller-Id": "caller-a",
        "X-Org-Code": "ORG_A",
        "X-Access-Roles": "ROLE_SEC,ROLE_KG_GOVERNOR",
    }
    org_b_headers = {
        "X-Caller-Id": "caller-b",
        "X-Org-Code": "ORG_B",
        "X-Access-Roles": "ROLE_PUBLIC",
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sec"
    ) as client:
        r_b = await client.post(
            "/v1/ingestion/facts:batch",
            headers={**org_a_headers, "Idempotency-Key": "idem-sec-prov-001"},
            json={
                "batch_source": "SEC_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_id": "ent_prov_sec_1",
                        "entity_type": "Company",
                        "canonical_name": "绝密空壳企业甲有限公司",
                        "entity_status": "PROVISIONAL",
                    },
                    {
                        "entity_id": "ent_prov_sec_2",
                        "entity_type": "Company",
                        "canonical_name": "绝密空壳企业乙有限公司",
                        "entity_status": "PROVISIONAL",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_prov_sec_1",
                        "obj_entity_id": "ent_prov_sec_2",
                        "rel_type": "IMPLICIT_ASSOC",
                        "valid_from": "2025-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SEC"],
                    }
                ],
            },
        )
        assert r_b.status_code == 200

        # 1. Table 8 graph embeddings must record STRICT_ISOLATED, never PUBLIC_FULL
        ge1 = rt.storage.relational.graph_embeddings[model_id][("ENTITY", "ent_prov_sec_1")]  # type: ignore[attr-defined]
        assert ge1.visibility_tier == VisibilityTier.STRICT_ISOLATED.value
        assert ge1.owner_org_codes == ["ORG_A"]

        # 2. Unauthorized ORG_B cannot leak canonical_name via ANY of the read endpoints
        r_hist = await client.post(
            "/v1/query/snapshot:history",
            headers=org_b_headers,
            json={"entity_ids": ["ent_prov_sec_1"], "as_of_valid_date": "2025-06-01"},
        )
        assert r_hist.status_code == 200
        assert r_hist.json()["entities"] == []

        r_trav = await client.post(
            "/v1/query/subgraph:traverse",
            headers=org_b_headers,
            json={"start_entity_ids": ["ent_prov_sec_1"], "max_hops": 1},
        )
        assert r_trav.status_code == 200
        assert r_trav.json()["nodes"] == []

        r_ev_id = await client.post(
            "/v1/query/evidence:retrieve",
            headers=org_b_headers,
            json={"query": "调查关联关系", "seed_entity_ids": ["ent_prov_sec_1"]},
        )
        assert r_ev_id.status_code == 200
        assert r_ev_id.json()["entities"] == []

        r_ev_name = await client.post(
            "/v1/query/evidence:retrieve",
            headers=org_b_headers,
            json={"query": "绝密空壳企业甲有限公司是否存在隐性关联？"},
        )
        assert r_ev_name.status_code == 200
        assert r_ev_name.json()["entities"] == []

        # 3. Authorized ORG_A sees the provisional entities; MERGE + SPLIT preserves STRICT_ISOLATED
        r_hist_ok = await client.post(
            "/v1/query/snapshot:history",
            headers=org_a_headers,
            json={"entity_ids": ["ent_prov_sec_1"], "as_of_valid_date": "2025-06-01"},
        )
        assert len(r_hist_ok.json()["entities"]) == 2

        # Add a third provisional entity and merge/split ent_prov_sec_1 -> ent_prov_sec_3
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**org_a_headers, "Idempotency-Key": "idem-sec-prov-002"},
            json={
                "batch_source": "SEC_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_id": "ent_prov_sec_3",
                        "entity_type": "Company",
                        "canonical_name": "绝密归并目标企业有限公司",
                        "entity_status": "PROVISIONAL",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_prov_sec_3",
                        "obj_entity_id": "ent_prov_sec_2",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "SEC-G1",
                        "valid_from": "2025-02-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SEC"],
                    }
                ],
            },
        )
        r_merge = await client.post(
            "/v1/governance/entities:merge",
            headers={**org_a_headers, "Idempotency-Key": "idem-sec-merge-1"},
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_prov_sec_1",
                "target_entity_id": "ent_prov_sec_3",
                "operator_id": "gov-1",
                "reason": "test merge",
            },
        )
        assert r_merge.status_code == 200
        lid = r_merge.json()["lineage_id"]

        r_split = await client.post(
            "/v1/governance/entities:merge",
            headers={**org_a_headers, "Idempotency-Key": "idem-sec-split-1"},
            json={
                "action_type": "SPLIT",
                "source_entity_id": "ent_prov_sec_1",
                "parent_merge_id": lid,
                "operator_id": "gov-1",
                "reason": "revert merge",
            },
        )
        assert r_split.status_code == 200
        ge1_after = rt.storage.relational.graph_embeddings[model_id][("ENTITY", "ent_prov_sec_1")]  # type: ignore[attr-defined]
        assert ge1_after.visibility_tier == VisibilityTier.STRICT_ISOLATED.value


@pytest.mark.asyncio
async def test_vector_consumer_preserves_intra_batch_event_order() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    model_id = rt.settings.active_embedding_model_id
    l1 = encode_lsn_hex(1, "0/10", 1)
    l2 = encode_lsn_hex(1, "0/20", 1)

    batch = [
        CdcEventEnvelope(
            event_id=f"evt_{l1}_f",
            event_type=CdcEventType.FACT_UPSERT.value,
            routing_key="ent_1",
            ver_tli=1,
            ver_lsn="0/10",
            ver_seq=1,
            lsn_hex=l1,
            force_idempotent_overwrite=False,
            emitted_at_ms=1000,
            payload={
                "fact_id": "fct_order_1",
                "subj_entity_id": "ent_1",
                "subj_canonical_name": "甲公司",
                "obj_entity_id": "ent_2",
                "obj_canonical_name": "乙公司",
                "rel_type": "GUARANTEES",
                "rel_sub_type": "一般保证",
                "rel_props": {},
                "valid_from": "2025-01-01",
                "valid_to": None,
                "is_masked": False,
                "effective_visibility_tier": "PUBLIC_FULL",
                "owner_org_codes": ["ORG_1"],
                "effective_acl_roles": ["R1"],
            },
        ),
        CdcEventEnvelope(
            event_id=f"evt_{l2}_f",
            event_type=CdcEventType.FACT_ARCHIVE.value,
            routing_key="ent_1",
            ver_tli=1,
            ver_lsn="0/20",
            ver_seq=1,
            lsn_hex=l2,
            force_idempotent_overwrite=False,
            emitted_at_ms=1001,
            payload={
                "fact_id": "fct_order_1",
                "rel_type": "GUARANTEES",
                "valid_to": "2025-06-01",
                "is_masked": True,
                "effective_visibility_tier": "PUBLIC_FULL",
                "owner_org_codes": ["ORG_1"],
                "effective_acl_roles": ["R1"],
            },
        ),
        CdcEventEnvelope(
            event_id=f"evt_{l1}_c",
            event_type=CdcEventType.CHUNK_UPSERT.value,
            routing_key="doc_1",
            ver_tli=1,
            ver_lsn="0/10",
            ver_seq=2,
            lsn_hex=encode_lsn_hex(1, "0/10", 2),
            force_idempotent_overwrite=False,
            emitted_at_ms=1000,
            payload={
                "chunk_id": "chk_order_1",
                "doc_id": "doc_1",
                "chunk_type": "CLAUSE_BODY",
                "section_path": "第一条",
                "contextualized_text": "[文档：测试] 第一条 内容",
                "doc_category": "POLICY",
                "org_code": "ORG_1",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["R1"],
                "is_active": True,
            },
        ),
        CdcEventEnvelope(
            event_id=f"evt_{l2}_c",
            event_type=CdcEventType.CHUNK_DEACTIVATE.value,
            routing_key="doc_1",
            ver_tli=1,
            ver_lsn="0/20",
            ver_seq=2,
            lsn_hex=encode_lsn_hex(1, "0/20", 2),
            force_idempotent_overwrite=False,
            emitted_at_ms=1001,
            payload={"chunk_id": "chk_order_1", "is_active": False},
        ),
    ]
    await rt.vector_consumer.process_batch_for_models(batch, [model_id])

    f_rec = rt.storage.relational.graph_embeddings[model_id][("FACT", "fct_order_1")]  # type: ignore[attr-defined]
    c_rec = rt.storage.relational.chunk_embeddings[model_id]["chk_order_1"]  # type: ignore[attr-defined]
    assert f_rec.is_active is False and f_rec.ver_lsn == "0/20"
    assert c_rec.is_active is False and c_rec.ver_lsn == "0/20"


@pytest.mark.asyncio
async def test_review_decision_handles_nli_gray_zone_and_merged_suppressed_endpoints() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    rules = await rt.storage.relational.list_active_ontology_rules()
    now = datetime.now(UTC)

    async with rt.storage.relational.transaction() as tx:
        await tx.upsert_document(
            DocumentRecord(
                doc_id="doc_gray_1",
                doc_title="灰区尽调报告",
                masked_doc_title="脱敏报告",
                doc_no=None,
                doc_category="REPORT",
                provenance_type="REPORT_ORIGINAL",
                visibility_tier="STRICT_ISOLATED",
                org_code="ORG_GRAY",
                acl_roles=["ROLE_SEC"],
                ocr_confidence=0.99,
                ingest_status="INDEXED",
                publish_date=date(2026, 3, 15),
                valid_from=date(2026, 3, 15),
                valid_to=None,
                content_uri="mem://gray",
                content_sha256="a" * 64,
                ingested_at=now,
                invalidated_at=None,
            )
        )
        gray_item = await tx.enqueue_review(
            doc_id="doc_gray_1",
            chunk_id=None,
            candidate_json={
                "subj_name": "灰区担保方有限公司",
                "subj_type": "Company",
                "obj_name": "灰区被担保方有限公司",
                "obj_type": "Company",
                "rel_type": "GUARANTEES",
                "rel_sub_type": "一般保证",
                "external_biz_key": "GRAY-01",
                "rel_props": {"amount_wanyuan": 500},
                "valid_from": None,
                "verbatim_quote": "灰区担保方有限公司为灰区被担保方有限公司提供一般保证500万元",
            },
            nli_score=0.72,
            trigger_reason="NLI_GRAY_ZONE",
        )

    async with rt.storage.relational.transaction() as tx:
        st = await execute_review_decision_in_tx(
            tx,
            TxOpCounter(),
            review_id=gray_item.review_id,
            approve=True,
            ontology_rules=rules,
            tx_now=now,
            cert_hmac_key=rt.settings.cert_hmac_key,
            cert_aes_key=rt.settings.cert_aes_key,
        )
        assert st.value == "APPROVED"

    await rt.sync_once()
    facts = list(rt.storage.relational.facts.values())  # type: ignore[attr-defined]
    assert len(facts) == 1
    assert facts[0].valid_from == date(2026, 3, 15)
    assert facts[0].effective_visibility_tier == "STRICT_ISOLATED"


@pytest.mark.asyncio
async def test_gateway_validation_400_for_bad_ingested_at_and_cert_no_and_lowercase_scrub() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    headers = {
        "X-Caller-Id": "val-caller",
        "X-Org-Code": "ORG_1",
        "X-Access-Roles": "ROLE_CREDIT_ANALYST",
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://val"
    ) as client:
        r_bad_ts = await client.post(
            "/v1/query/snapshot:history",
            headers=headers,
            json={
                "entity_ids": ["ent_1"],
                "as_of_valid_date": "2025-01-01",
                "as_of_ingested_at": "not-an-iso-timestamp",
            },
        )
        assert r_bad_ts.status_code == 400
        assert r_bad_ts.json()["error"]["code"] == "INVALID_ARGUMENT"

        r_bad_cert = await client.post(
            "/v1/query/entities:resolve",
            headers=headers,
            json={"items": [{"mention_key": "m1", "cert_no": "----"}]},
        )
        assert r_bad_cert.status_code == 400
        assert r_bad_cert.json()["error"]["code"] == "INVALID_ARGUMENT"

        r_bad_batch_cert = await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-bad-cert-001"},
            json={
                "batch_source": "SRC_1",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_type": "Company", "canonical_name": "测试公司", "cert_no": " - - "}
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_1",
                        "obj_entity_id": "ent_2",
                        "rel_type": "GUARANTEES",
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        assert r_bad_batch_cert.status_code == 400

        # Lowercase unified social credit code must be scrubbed in audit logs and extracted in planner
        r_lc = await client.post(
            "/v1/query/evidence:retrieve",
            headers=headers,
            json={"query": "请查询社会信用代码 91310000ma1fl8832x 的关联企业"},
        )
        assert r_lc.status_code == 200
        logs = await rt.storage.relational.list_audit_logs(limit=5)
        assert "91310000ma1fl8832x" not in json.dumps(logs[0].request_payload, ensure_ascii=False)
        assert "913100********832X" in logs[0].request_payload["query"]


def test_rfc8785_jcs_float_and_utf16_key_canonicalization() -> None:
    assert jcs_canonicalize(0.0) == "0"
    assert jcs_canonicalize(-0.0) == "0"
    assert jcs_canonicalize(1e-5) == "0.00001"
    assert jcs_canonicalize(1e-6) == "0.000001"
    assert jcs_canonicalize(1e-7) == "1e-7"
    assert jcs_canonicalize(1e20) == "100000000000000000000"
    assert jcs_canonicalize(1e21) == "1e+21"
    # RFC 8785 §3.2.3 UTF-16 code unit ordering: U+10000 (0xD800 0xDC00) < U+E000 (0xE000)
    canon = jcs_canonicalize({"\ue000": 1, "\U00010000": 2})
    assert canon.index("\U00010000") < canon.index("\ue000")


def test_cross_page_table_merger_strict_3_rules_and_unrounded_ocr_gate() -> None:
    # 1. Two independent 3-column tables on consecutive pages without continuation marker must NOT merge
    frags_distinct = [
        RawTableFragment(
            page_no=1,
            is_page_bottom=True,
            is_page_top=False,
            has_continuation_marker=False,
            col_widths=[0.3, 0.3, 0.4],
            rows=[["股东名称", "类型", "备注"], ["甲公司", "法人", "正常"]],
        ),
        RawTableFragment(
            page_no=2,
            is_page_bottom=False,
            is_page_top=True,
            has_continuation_marker=False,
            col_widths=[0.3, 0.3, 0.4],
            rows=[["担保人", "币种", "状态"], ["乙公司", "CNY", "关注"]],
        ),
    ]
    blocks = merge_cross_page_tables(frags_distinct)
    assert len(blocks) == 2

    # 2. Explicit continuation marker with mismatched row pattern raises TABLE_COLUMN_MISALIGNMENT
    frags_bad_cont = [
        RawTableFragment(
            page_no=1,
            is_page_bottom=True,
            is_page_top=False,
            has_continuation_marker=False,
            col_widths=[0.5, 0.5],
            rows=[["科目", "金额"], ["短期借款", "1200.50"]],
        ),
        RawTableFragment(
            page_no=2,
            is_page_bottom=False,
            is_page_top=True,
            has_continuation_marker=True,
            col_widths=[0.5, 0.5],
            rows=[["完全不同的表头", "非数值文本列"]],
        ),
    ]
    with pytest.raises(LayoutQualityGateError) as exc_tbl:
        merge_cross_page_tables(frags_bad_cont)
    assert exc_tbl.value.reason == "TABLE_COLUMN_MISALIGNMENT"

    # 3. OCR 0.896 < 0.90 must NOT round up to 0.90 and bypass quality gate
    with pytest.raises(LayoutQualityGateError) as exc_ocr:
        check_ocr_quality([0.98, 0.896], threshold=0.90)
    assert exc_ocr.value.reason == "LOW_OCR_CONFIDENCE"
    assert exc_ocr.value.min_ocr == 0.89


@pytest.mark.asyncio
async def test_bucket_reconciler_purges_phantom_records_in_graph_and_vector_views() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    model_id = rt.settings.active_embedding_model_id
    headers = {
        "X-Caller-Id": "rec-caller",
        "X-Org-Code": "ORG_1",
        "X-Access-Roles": "ROLE_KG_GOVERNOR",
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://rec"
    ) as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-rec-seed"},
            json={
                "batch_source": "SEED",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_r1", "entity_type": "Company", "canonical_name": "对账甲"},
                    {"entity_id": "ent_r2", "entity_type": "Company", "canonical_name": "对账乙"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r1",
                        "obj_entity_id": "ent_r2",
                        "rel_type": "GUARANTEES",
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )

    # Inject phantom active edge in graph store + phantom chunk/entity/fact vectors at old LSN 0/1
    old_lsn = encode_lsn_hex(1, "0/1", 1)
    phantom_fid = "fct_phantom_999"
    phantom_cid = "chk_phantom_999"
    phantom_eid = "ent_phantom_999"

    rt.storage.graph.active_edges[phantom_fid] = GraphEdgeView(  # type: ignore[attr-defined]
        fact_id=phantom_fid,
        subj_entity_id="ent_r1",
        obj_entity_id="ent_r2",
        rel_type="GUARANTEES",
        rel_sub_type="",
        external_biz_key="",
        rel_props={},
        authority_rank=50,
        confidence=1.0,
        valid_from=date(2025, 1, 1),
        valid_to=None,
        is_masked=False,
        effective_visibility_tier="PUBLIC_FULL",
        owner_org_codes=[],
        effective_acl_roles=[],
        lsn_hex=old_lsn,
        bucket_id=compute_bucket_id(phantom_fid),
    )
    rt.storage.relational.chunk_embeddings[model_id][phantom_cid] = ChunkEmbeddingRecord(  # type: ignore[attr-defined]
        model_id=model_id,
        chunk_id=phantom_cid,
        embedding=[0.0] * 1024,
        doc_category="POLICY",
        org_code="ORG_1",
        visibility_tier="PUBLIC_FULL",
        acl_roles=[],
        is_active=True,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        updated_at=datetime.now(UTC),
    )
    rt.storage.relational.graph_embeddings[model_id][("ENTITY", phantom_eid)] = GraphEmbeddingRecord(  # type: ignore[attr-defined]
        model_id=model_id,
        target_type="ENTITY",
        target_id=phantom_eid,
        semantic_text="phantom",
        embedding=[0.0] * 1024,
        type_filter_code="Company",
        visibility_tier="PUBLIC_FULL",
        owner_org_codes=[],
        acl_roles=[],
        is_active=True,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        updated_at=datetime.now(UTC),
    )

    res_gf = await rt.reconciler.reconcile_single_bucket("GRAPH_FACT", compute_bucket_id(phantom_fid))
    res_vc = await rt.reconciler.reconcile_single_bucket("VEC_CHUNK", compute_bucket_id(phantom_cid))
    res_ve = await rt.reconciler.reconcile_single_bucket("VEC_ENTITY", compute_bucket_id(phantom_eid))
    assert res_gf["repaired_count"] == 1
    assert res_vc["repaired_count"] == 1
    assert res_ve["repaired_count"] == 1

    await rt.sync_once()
    assert phantom_fid not in rt.storage.graph.active_edges  # type: ignore[attr-defined]
    assert rt.storage.relational.chunk_embeddings[model_id][phantom_cid].is_active is False  # type: ignore[attr-defined]
    assert rt.storage.relational.graph_embeddings[model_id][("ENTITY", phantom_eid)].is_active is False  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_subgraph_traverse_max_hops_1_never_leaks_2hop_supernode_edges() -> None:
    cfg = KanonSettings(runtime_mode="standalone", query_supernode_active_degree=3)
    rt = KanonRuntime(settings=cfg)
    app = create_app(runtime=rt)
    headers = {
        "X-Caller-Id": "hop-caller",
        "X-Org-Code": "ORG_1",
        "X-Access-Roles": "ROLE_CREDIT_ANALYST",
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://hop"
    ) as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-hop-1"},
            json={
                "batch_source": "HOP",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_start", "entity_type": "Company", "canonical_name": "起点企业"},
                    {"entity_id": "ent_hub", "entity_type": "Company", "canonical_name": "枢纽超级节点"},
                    {"entity_id": "ent_far", "entity_type": "Company", "canonical_name": "远端二跳企业"},
                    {"entity_id": "ent_pad1", "entity_type": "Company", "canonical_name": "填充一"},
                    {"entity_id": "ent_pad2", "entity_type": "Company", "canonical_name": "填充二"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_start", "obj_entity_id": "ent_hub", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"},
                    {"subj_entity_id": "ent_hub", "obj_entity_id": "ent_far", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"},
                    {"subj_entity_id": "ent_hub", "obj_entity_id": "ent_pad1", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"},
                    {"subj_entity_id": "ent_hub", "obj_entity_id": "ent_pad2", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"},
                ],
            },
        )

        # Case A: Normal start -> supernode neighbor with max_hops=1 must NOT return (ent_hub, ent_far)
        r_1hop = await client.post(
            "/v1/query/subgraph:traverse",
            headers=headers,
            json={
                "start_entity_ids": ["ent_start"],
                "max_hops": 1,
                "counterpart_entity_ids": ["ent_far"],
            },
        )
        assert r_1hop.status_code == 200
        pairs_1hop = {(e["subj_entity_id"], e["obj_entity_id"]) for e in r_1hop.json()["verified_edges"]}
        assert pairs_1hop == {("ent_start", "ent_hub")}

        # Case B: Supernode itself as start with max_hops=1 and 2-hop counterpart must NOT return 2-hop bridge
        r_hub_1hop = await client.post(
            "/v1/query/subgraph:traverse",
            headers=headers,
            json={
                "start_entity_ids": ["ent_hub"],
                "max_hops": 1,
                "counterpart_entity_ids": ["ent_start"],
            },
        )
        pairs_hub_1 = {(e["subj_entity_id"], e["obj_entity_id"]) for e in r_hub_1hop.json()["verified_edges"]}
        assert pairs_hub_1 == {("ent_start", "ent_hub")}

        # Case C: With max_hops=2, the 2-hop supernode bridge IS returned
        r_2hop = await client.post(
            "/v1/query/subgraph:traverse",
            headers=headers,
            json={
                "start_entity_ids": ["ent_start"],
                "max_hops": 2,
                "counterpart_entity_ids": ["ent_far"],
            },
        )
        pairs_2hop = {(e["subj_entity_id"], e["obj_entity_id"]) for e in r_2hop.json()["verified_edges"]}
        assert ("ent_hub", "ent_far") in pairs_2hop


@pytest.mark.asyncio
async def test_verifier_pronoun_gate_and_clause_crossref_type_and_merge_historical_ts() -> None:
    chk = ChunkRecord(
        chunk_id="chk_pron_1",
        doc_id="doc_pron_1",
        parent_chunk_id=None,
        prev_chunk_id=None,
        chunk_type="CLAUSE_BODY",
        page_no=1,
        section_path="担保核查",
        raw_text="本公司为上海星河贸易有限公司提供连带责任保证担保1000万元。",
        contextualized_text="[文档：华东重工授信调查报告 | 章节：担保核查] 本公司为上海星河贸易有限公司提供连带责任保证担保1000万元。",
        table_coord_meta=None,
        tsv_tokens=[],
        doc_category="REPORT",
        org_code="ORG_1",
        visibility_tier="PUBLIC_FULL",
        acl_roles=[],
        is_active=True,
        valid_from=date(2026, 1, 1),
        valid_to=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
    )
    assert (
        verify_exact_evidence_in_chunk(
            {
                "evidence_type": "TEXT_QUOTE",
                "subj_name": "宇宙幻觉科技有限公司",
                "obj_name": "上海星河贸易有限公司",
                "verbatim_quote": "本公司为上海星河贸易有限公司提供连带责任保证担保1000万元",
            },
            chk,
        )
        is False
    )
    assert (
        verify_exact_evidence_in_chunk(
            {
                "evidence_type": "TEXT_QUOTE",
                "subj_name": "华东重工有限公司",
                "obj_name": "上海星河贸易有限公司",
                "verbatim_quote": "本公司为上海星河贸易有限公司提供连带责任保证担保1000万元",
            },
            chk,
        )
        is True
    )

    # External cross-reference to a Clause creates EntityType.CLAUSE, not PolicyDoc
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    now = datetime.now(UTC)
    target_doc = DocumentRecord(
        doc_id="doc_base_pol",
        doc_title="基础授信管理办法",
        masked_doc_title="基础办法",
        doc_no="总发〔2025〕1号",
        doc_category="POLICY",
        provenance_type="POLICY_ORIGINAL",
        visibility_tier="PUBLIC_FULL",
        org_code="ORG_1",
        acl_roles=[],
        ocr_confidence=1.0,
        ingest_status="INDEXED",
        publish_date=date(2025, 1, 1),
        valid_from=date(2025, 1, 1),
        valid_to=None,
        content_uri="mem://base",
        content_sha256="b" * 64,
        ingested_at=now,
        invalidated_at=None,
    )
    async with rt.storage.relational.transaction() as tx:
        await tx.upsert_document(target_doc)
        await tx.upsert_chunk(
            ChunkRecord(
                chunk_id="chk_base_c8",
                doc_id="doc_base_pol",
                parent_chunk_id=None,
                prev_chunk_id=None,
                chunk_type="CLAUSE_BODY",
                page_no=1,
                section_path="第一章 > 第八条",
                raw_text="第八条 基础规定",
                contextualized_text="第八条 基础规定",
                table_coord_meta=None,
                tsv_tokens=[],
                doc_category="POLICY",
                org_code="ORG_1",
                visibility_tier="PUBLIC_FULL",
                acl_roles=[],
                is_active=True,
                valid_from=date(2025, 1, 1),
                valid_to=None,
                ver_tli=1,
                ver_lsn="0/1",
                ver_seq=1,
            )
        )
    src_doc = DocumentRecord(
        doc_id="doc_new_pol",
        doc_title="实施细则",
        masked_doc_title="细则",
        doc_no="总发〔2026〕2号",
        doc_category="POLICY",
        provenance_type="POLICY_ORIGINAL",
        visibility_tier="PUBLIC_FULL",
        org_code="ORG_1",
        acl_roles=[],
        ocr_confidence=1.0,
        ingest_status="PARSING",
        publish_date=date(2026, 1, 1),
        valid_from=date(2026, 1, 1),
        valid_to=None,
        content_uri="mem://new",
        content_sha256="c" * 64,
        ingested_at=now,
        invalidated_at=None,
    )
    ents, _ = await disambiguate_document_candidates(
        doc=src_doc,
        verified_extractions=[],
        doc_entities=[],
        raw_ref_candidates=[
            {
                "kind": "EXTERNAL",
                "subj_entity_id": "ent_cls_src",
                "subj_chunk_id": "chk_src_1",
                "rel_type": "REFERS_TO",
                "target_title": "基础授信管理办法",
                "target_doc_no": "总发〔2025〕1号",
                "target_clause": "第八条",
                "verbatim_quote": "依照《基础授信管理办法》（总发〔2025〕1号）第八条执行",
            }
        ],
        relational=rt.storage.relational,
        settings=rt.settings,
    )
    cls_ents = [e for e in ents if e.entity_id.startswith("ent_cls_")]
    assert len(cls_ents) == 1 and cls_ents[0].entity_type == EntityType.CLAUSE.value


@pytest.mark.asyncio
async def test_production_postgres_neo4j_redis_cdc_and_minio_drivers_with_fakes(
    tmp_path: Path,
) -> None:
    # 1. TSVECTOR lexeme parser & _row_to_fact STRUCTURED_SYNC base visibility preservation
    assert _parse_tsvector_tokens("'2026':2 '管发(2026)3号':3 '授信':1") == [
        "2026",
        "管发(2026)3号",
        "授信",
    ]
    fact_row: dict[str, Any] = {
        "fact_id": "fct_pg_1",
        "subj_entity_id": "ent_1",
        "obj_entity_id": "ent_2",
        "rel_type": "GUARANTEES",
        "rel_sub_type": "",
        "external_biz_key": "",
        "exclusivity_mode": "NONE",
        "rel_props": "{}",
        "source_channel": "STRUCTURED_SYNC",
        "authority_rank": 100,
        "source_chunk_ids": ["chk_1"],
        "verbatim_quote": None,
        "table_cell_ref": None,
        "confidence": 1.0,
        "report_publish_date": None,
        "valid_from": date(2025, 1, 1),
        "valid_to": None,
        "is_masked": False,
        "effective_visibility_tier": "CROSS_ORG_CLUE",
        "owner_org_codes": ["ORG_HQ"],
        "effective_acl_roles": ["ROLE_A"],
        "ver_tli": 1,
        "ver_lsn": "0/100",
        "ver_seq": 1,
        "ingested_at": datetime.now(UTC),
        "invalidated_at": None,
    }
    parsed_fact = _row_to_fact(fact_row)  # type: ignore[arg-type]
    assert parsed_fact.base_visibility_tier == "CROSS_ORG_CLUE"
    assert parsed_fact.base_owner_org_codes == ["ORG_HQ"]

    # 2. Fake asyncpg pool verifying single-connection atomic community replace, phraseto_tsquery, and REPLICA_FALLBACK
    class _FakePgConn:
        def __init__(self, label: str) -> None:
            self.label = label
            self.executed: list[tuple[str, tuple[Any, ...]]] = []

        @asynccontextmanager
        async def transaction(self, **_kwargs: Any):
            yield

        async def execute(self, sql: str, *args: Any) -> str:
            self.executed.append((sql, args))
            return "UPDATE 1"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            self.executed.append((sql, args))
            if "pg_inherits" in sql and "kb_query_audit_log" in sql:
                return [{"part_name": "kb_query_audit_log_p202401"}, {"part_name": "kb_query_audit_log_p202612"}]
            if "pg_inherits" in sql:
                tbl = args[0]
                return [{"part_name": f"{tbl}_p20260101"}, {"part_name": f"{tbl}_p20261203"}]
            if "pg_logical_slot_get_changes" in sql:
                env_json = json.dumps(
                    {
                        "event_id": "evt_slot_1",
                        "event_type": "DOC_UPSERT",
                        "routing_key": "doc_1",
                        "ver_tli": 1,
                        "ver_lsn": "0/50",
                        "ver_seq": 1,
                        "lsn_hex": encode_lsn_hex(1, "0/50", 1),
                        "payload": {"doc_id": "doc_1"},
                    }
                )
                return [{"lsn": "0/50", "data": f"message: transactional: 1 prefix: kb_cdc, sz: 99 content:{env_json}"}]
            if "FROM kb_outbox_events" in sql:
                return [
                    {
                        "created_date": date(2026, 12, 3),
                        "event_id": 1,
                        "commit_scn": 10,
                        "tx_op_seq": 1,
                        "routing_key": "doc_ob_1",
                        "event_type": "DOC_UPSERT",
                        "payload": {"doc_id": "doc_ob_1"},
                    }
                ]
            return []

        async def fetchval(self, sql: str, *args: Any) -> Any:
            self.executed.append((sql, args))
            if "MAX(commit_scn)" in sql:
                return 500  # > max_consumed_scn when testing guard
            return None

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            self.executed.append((sql, args))
            if self.label == "primary":
                return {"timeline_id": 1, "lsn": "0/200"}
            return {"timeline_id": 1, "lsn": "0/100"}

    class _FakePgPool:
        def __init__(self, label: str, max_conns: int = 1) -> None:
            self.label = label
            self.conn = _FakePgConn(label)
            self._sem = asyncio.Semaphore(max_conns)
            self.acquire_count = 0

        @asynccontextmanager
        async def acquire(self):
            # max_conns=1 proves replace_communities_for_category does NOT deadlock via nested acquire()!
            await asyncio.wait_for(self._sem.acquire(), timeout=0.5)
            self.acquire_count += 1
            try:
                yield self.conn
            finally:
                self._sem.release()

    prim_pool = _FakePgPool("primary", max_conns=1)
    rep_pool = _FakePgPool("replica", max_conns=1)
    pg_store = PostgresRelationalStore(prim_pool, [rep_pool], cdc_mode="pg_logical")  # type: ignore[arg-type]

    # Single-connection atomic community replacement (would deadlock before fix with max_conns=1!)
    await pg_store.replace_communities_for_category(
        "POLICY",
        [
            CommunityRecord(
                community_id="comm_policy_l1_abc",
                parent_community_id=None,
                community_level=1,
                doc_category="POLICY",
                community_label="担保规则",
                keyword_tags=["担保"],
                core_entity_ids=["ent_1"],
                relation_stats={"GUARANTEES": 1},
                member_chunk_ids=["chk_1"],
                rep_chunk_ids=["chk_1"],
                member_count=1,
                is_active=True,
                ver_tli=1,
                ver_lsn="0/10",
                ver_seq=1,
                updated_at=datetime.now(UTC),
            )
        ],
    )

    # Lexical chunk search uses phraseto_tsquery over text[] parameter (safe for punctuation/doc_no)
    pred = SecurityFilterPredicate(caller_org="ORG_1", caller_roles=frozenset({"R1"}))
    FORCE_PRIMARY_READ_VAR.set(False)
    await pg_store.search_chunks_lexical(["管发(2026)3号", "A & B !"], pred)
    last_rep_sql, last_rep_args = rep_pool.conn.executed[-1]
    assert "phraseto_tsquery('simple', term)" in last_rep_sql
    assert last_rep_args[0] == ["管发(2026)3号", "A & B !"]

    # LSN probe + FORCE_PRIMARY_READ_VAR routes reads to primary pool when replica lags
    await pg_store.refresh_lsn_watermarks(min_interval_ms=0)
    assert pg_store.current_flush_lsn_hex() > pg_store.replica_replay_lsn_hex()
    prev_prim_cnt = prim_pool.acquire_count
    FORCE_PRIMARY_READ_VAR.set(True)
    try:
        await pg_store.get_facts_by_ids(["fct_1"])
        assert prim_pool.acquire_count == prev_prim_cnt + 1
    finally:
        FORCE_PRIMARY_READ_VAR.set(False)

    # 3. Partition manager: 7 vector indexes + daily/monthly retention with max_consumed_scn guard
    pmgr = PostgresPartitionManager(prim_pool)  # type: ignore[arg-type]
    prim_pool.conn.executed.clear()
    await pmgr.build_vector_partition_indexes("emb-zh-v2")
    idx_sqls = "\n".join(s for s, _ in prim_pool.conn.executed)
    assert "idx_chunk_emb_emb_zh_v2_vis_cat" in idx_sqls
    assert "idx_chunk_emb_emb_zh_v2_bucket256" in idx_sqls
    assert "idx_graph_emb_emb_zh_v2_bucket256" in idx_sqls

    dropped_guarded = await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 3), retention_days=7, max_consumed_scn=100
    )
    # kb_idempotency_keys_p20260101 dropped, kb_outbox_events_p20260101 spared because MAX(commit_scn)=500 > 100!
    assert dropped_guarded == ["kb_idempotency_keys_p20260101"]

    dropped_monthly = await pmgr.drop_expired_monthly_audit_partitions(
        base_date=date(2026, 12, 3), retention_months=12
    )
    assert dropped_monthly == ["kb_query_audit_log_p202401"]

    # 4. Logical slot & Outbox CDC scanners
    slot_scanner = PostgresLogicalSlotScanner(prim_pool)  # type: ignore[arg-type]
    slot_envs = await slot_scanner.poll_ordered_batch()
    assert len(slot_envs) == 1 and slot_envs[0].event_id == "evt_slot_1"

    ob_scanner = OutboxGapBarrierScanner(prim_pool)  # type: ignore[arg-type]
    ob_envs = await ob_scanner.poll_ordered_batch()
    assert len(ob_envs) == 1 and ob_envs[0].routing_key == "doc_ob_1"

    # 5. Neo4j wildcard archive & max_hops=1 Cypher verification
    class _FakeNeoRes:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        async def single(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

        async def data(self) -> list[dict[str, Any]]:
            return self._rows

    class _FakeNeoDriver:
        def __init__(self) -> None:
            self.cyphers: list[str] = []

        @asynccontextmanager
        async def session(self, **_kwargs: Any):
            drv = self

            class _Sess:
                async def run(self, cypher: str, **_params: Any) -> _FakeNeoRes:
                    drv.cyphers.append(cypher)
                    if "purged_fid" in cypher:
                        return _FakeNeoRes([{"purged_fid": "fct_phantom"}])
                    if "active_degree" in cypher:
                        return _FakeNeoRes([{"entity_id": "ent_1", "active_degree": 1}])
                    return _FakeNeoRes([])

            yield _Sess()

    fake_neo = _FakeNeoDriver()
    neo_store = Neo4jGraphStore(fake_neo)  # type: ignore[arg-type]
    purged = await neo_store.apply_fact_archive(
        {"fact_id": "fct_phantom", "rel_type": "*"},
        encode_lsn_hex(1, "0/99", 1),
        force_overwrite=True,
    )
    assert purged is True
    await neo_store.reverse_intersect_supernodes(["ent_p"], ["ent_h"], None, pred, max_hops=1)
    assert "UNION ALL" not in fake_neo.cyphers[-1]

    # 6. MinIO AWS SigV4 header signing & Audit spillover JSONL replay + background worker cancellation
    minio = MinioHttpObjectStore(
        "http://localhost:9000", access_key="minioadmin", secret_key="minioadminpassword"
    )
    sig_headers = minio._build_s3_headers(
        "PUT", "http://localhost:9000/kb-raw-docs/a/b.pdf", b"hello"
    )
    assert sig_headers["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=minioadmin/")
    await minio.close()

    # Redis hash-tag check
    assert RedisStateStore._wm_keys("graph") == (
        "wm:{graph}:epoch",
        "wm:{graph}:lsn_hex",
        "wm:{graph}:global_lsn_hex",
    )

    # Audit JSONL spillover replay & background worker clean stop
    spill_path = tmp_path / "spill_replay.jsonl"
    rt = KanonRuntime(
        settings=KanonSettings(runtime_mode="standalone", audit_spillover_path=str(spill_path))
    )
    rt.retrieval.audit._max_queue_size = 0
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://spill"
    ) as client:
        await client.post(
            "/v1/query/evidence:retrieve",
            headers={
                "X-Caller-Id": "c1",
                "X-Org-Code": "O1",
                "X-Access-Roles": "R1",
            },
            json={"query": "测试溢出回放"},
        )
    assert spill_path.exists()
    replayed = await rt.retrieval.audit.replay_spillover_to_db()
    assert replayed == 1 and not spill_path.exists()
    assert len(await rt.storage.relational.list_audit_logs()) == 1

    stop_ev = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop_ev.set()

    await asyncio.gather(
        rt.run_background_workers(stop_ev, poll_interval_ms=10),
        _stop_soon(),
    )
    await rt.close()
