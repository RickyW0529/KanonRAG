"""Adversarial regression tests for security, ordering, schema, reconciler, and production driver paths."""

from __future__ import annotations

import asyncio
import hashlib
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
from kanonrag.core.codecs.crypto import sign_governance_override_token
from kanonrag.core.codecs.ids import compute_bucket_id, jcs_canonicalize
from kanonrag.core.codecs.lsn import decode_lsn_hex, encode_lsn_hex
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import CdcEventType, EntityType, VisibilityTier
from kanonrag.core.domain.models import (
    DEFAULT_ONTOLOGY_RULES,
    CdcEventEnvelope,
    ChunkEmbeddingRecord,
    ChunkRecord,
    CommunityRecord,
    DocumentRecord,
    GraphEmbeddingRecord,
    SecurityFilterPredicate,
    WriteRequestContext,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import TxOpCounter
from kanonrag.ingestion.mod_1a_tx_writer.governance import execute_review_decision_in_tx
from kanonrag.ingestion.mod_1a_tx_writer.service import (
    InternalIngestionCommitBatch,
    Mod1ATransactionService,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.disambiguator import disambiguate_document_candidates
from kanonrag.ingestion.mod_1b_doc_pipeline.verifier import verify_exact_evidence_in_chunk
from kanonrag.storage.kafka_s3.production_bus import MinioHttpObjectStore
from kanonrag.storage.memory.standalone_stores import (
    GraphEdgeView,
    create_standalone_storage_bundle,
)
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
            if "pg_logical_slot_peek_changes" in sql:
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
            if "pg_try_advisory_lock" in sql:
                return True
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


@pytest.mark.asyncio
async def test_submit_document_metadata_update_and_supersede_single_post_lock_scn_anchor() -> None:
    """Verify outbox SCN / LSN anchor is acquired AFTER FOR UPDATE entity locks and BEFORE any CDC event."""
    now = datetime.now(UTC)
    doc_sha = "d" * 64

    class _StatefulOutboxPgConn:
        def __init__(self) -> None:
            self.scn_seq = 100
            self.ops_log: list[str] = []
            self.outbox_rows: list[tuple[int, int, str, str]] = []
            self.docs: dict[str, dict[str, Any]] = {
                "doc_meta_1": {
                    "doc_id": "doc_meta_1",
                    "doc_title": "原始尽调报告",
                    "masked_doc_title": "脱敏标题A",
                    "doc_no": None,
                    "doc_category": "REPORT",
                    "provenance_type": "REPORT_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_A",
                    "acl_roles": ["ROLE_PUBLIC"],
                    "ocr_confidence": 0.99,
                    "ingest_status": "INDEXED",
                    "publish_date": date(2026, 1, 10),
                    "valid_from": date(2026, 1, 10),
                    "valid_to": None,
                    "content_uri": "mem://meta1",
                    "content_sha256": doc_sha,
                    "ingested_at": now,
                    "invalidated_at": None,
                },
                "doc_meta_2": {
                    "doc_id": "doc_meta_2",
                    "doc_title": "新版尽调报告",
                    "masked_doc_title": "脱敏标题B",
                    "doc_no": "报发〔2026〕2号",
                    "doc_category": "REPORT",
                    "provenance_type": "REPORT_ORIGINAL",
                    "visibility_tier": "STRICT_ISOLATED",
                    "org_code": "ORG_SEC",
                    "acl_roles": ["ROLE_SEC"],
                    "ocr_confidence": 0.99,
                    "ingest_status": "INDEXED",
                    "publish_date": date(2026, 6, 1),
                    "valid_from": date(2026, 6, 1),
                    "valid_to": None,
                    "content_uri": "mem://meta2",
                    "content_sha256": "e" * 64,
                    "ingested_at": now,
                    "invalidated_at": None,
                },
            }
            self.chunks: dict[str, dict[str, Any]] = {
                "chk_meta_active": {
                    "chunk_id": "chk_meta_active",
                    "doc_id": "doc_meta_1",
                    "parent_chunk_id": None,
                    "prev_chunk_id": None,
                    "chunk_type": "CLAUSE_BODY",
                    "page_no": 1,
                    "section_path": "担保条款",
                    "raw_text": "甲公司为乙公司提供担保。",
                    "contextualized_text": "甲公司为乙公司提供担保。",
                    "table_coord_meta": None,
                    "tsv_tokens": "'担保':1",
                    "doc_category": "REPORT",
                    "org_code": "ORG_A",
                    "visibility_tier": "PUBLIC_FULL",
                    "acl_roles": ["ROLE_PUBLIC"],
                    "is_active": True,
                    "valid_from": date(2026, 1, 10),
                    "valid_to": None,
                    "ver_tli": 1,
                    "ver_lsn": "0/1",
                    "ver_seq": 1,
                },
                "chk_meta_inactive": {
                    "chunk_id": "chk_meta_inactive",
                    "doc_id": "doc_meta_1",
                    "parent_chunk_id": None,
                    "prev_chunk_id": None,
                    "chunk_type": "CLAUSE_BODY",
                    "page_no": 2,
                    "section_path": "旧附录",
                    "raw_text": "历史失效切片",
                    "contextualized_text": "历史失效切片",
                    "table_coord_meta": None,
                    "tsv_tokens": "'历史':1",
                    "doc_category": "REPORT",
                    "org_code": "ORG_A",
                    "visibility_tier": "PUBLIC_FULL",
                    "acl_roles": ["ROLE_PUBLIC"],
                    "is_active": False,
                    "valid_from": date(2026, 1, 10),
                    "valid_to": None,
                    "ver_tli": 1,
                    "ver_lsn": "0/1",
                    "ver_seq": 2,
                },
            }
            self.entities: dict[str, dict[str, Any]] = {
                "ent_meta_subj": {
                    "entity_id": "ent_meta_subj",
                    "entity_type": "Company",
                    "canonical_name": "锚定甲公司",
                    "normalized_aliases": [],
                    "cert_no_hmac": "1" * 64,
                    "cert_no_cipher": b"\x01" * 32,
                    "cert_no_masked": "913100********0001",
                    "risk_status": "正常",
                    "entity_status": "VERIFIED",
                    "merged_into_id": None,
                    "ver_tli": 1,
                    "ver_lsn": "0/1",
                    "ver_seq": 1,
                    "created_at": now,
                    "updated_at": now,
                },
                "ent_meta_obj": {
                    "entity_id": "ent_meta_obj",
                    "entity_type": "Company",
                    "canonical_name": "锚定临时乙公司",
                    "normalized_aliases": [],
                    "cert_no_hmac": None,
                    "cert_no_cipher": None,
                    "cert_no_masked": None,
                    "risk_status": "正常",
                    "entity_status": "PROVISIONAL",
                    "merged_into_id": None,
                    "ver_tli": 1,
                    "ver_lsn": "0/1",
                    "ver_seq": 1,
                    "created_at": now,
                    "updated_at": now,
                },
            }
            self.facts: dict[str, dict[str, Any]] = {
                "fct_meta_1": {
                    "fact_id": "fct_meta_1",
                    "subj_entity_id": "ent_meta_subj",
                    "obj_entity_id": "ent_meta_obj",
                    "rel_type": "GUARANTEES",
                    "rel_sub_type": "一般保证",
                    "external_biz_key": "META-G1",
                    "exclusivity_mode": "NONE",
                    "rel_props": "{}",
                    "source_channel": "DOC_EXTRACT",
                    "authority_rank": 50,
                    "source_chunk_ids": ["chk_meta_active"],
                    "verbatim_quote": "甲公司为乙公司提供担保",
                    "table_cell_ref": None,
                    "confidence": 0.95,
                    "report_publish_date": date(2026, 1, 10),
                    "valid_from": date(2026, 1, 10),
                    "valid_to": None,
                    "is_masked": False,
                    "effective_visibility_tier": "PUBLIC_FULL",
                    "owner_org_codes": ["ORG_A"],
                    "effective_acl_roles": ["ROLE_PUBLIC"],
                    "ver_tli": 1,
                    "ver_lsn": "0/1",
                    "ver_seq": 1,
                    "ingested_at": now,
                    "invalidated_at": None,
                }
            }

        @asynccontextmanager
        async def transaction(self, **_kwargs: Any):
            yield

        async def execute(self, sql: str, *args: Any) -> str:
            if "INSERT INTO kb_outbox_events" in sql:
                scn, seq, rkey, etype, _payload = args
                self.ops_log.append(f"OUTBOX_EMIT:{scn}:{seq}:{etype}")
                self.outbox_rows.append((int(scn), int(seq), str(rkey), str(etype)))
            elif "INSERT INTO kb_documents" in sql:
                did = args[0]
                self.docs[did] = {
                    "doc_id": did,
                    "doc_title": args[1],
                    "masked_doc_title": args[2],
                    "doc_no": args[3],
                    "doc_category": args[4],
                    "provenance_type": args[5],
                    "visibility_tier": args[6],
                    "org_code": args[7],
                    "acl_roles": list(args[8] or []),
                    "ocr_confidence": float(args[9]),
                    "ingest_status": args[10],
                    "publish_date": args[11],
                    "valid_from": args[12],
                    "valid_to": args[13],
                    "content_uri": args[14],
                    "content_sha256": args[15],
                    "ingested_at": args[16],
                    "invalidated_at": args[17],
                }
            elif "INSERT INTO kb_chunks" in sql:
                cid = args[0]
                self.chunks[cid] = {
                    "chunk_id": cid,
                    "doc_id": args[1],
                    "parent_chunk_id": args[2],
                    "prev_chunk_id": args[3],
                    "chunk_type": args[4],
                    "page_no": int(args[5]),
                    "section_path": args[6],
                    "raw_text": args[7],
                    "contextualized_text": args[8],
                    "table_coord_meta": args[9],
                    "tsv_tokens": "'担保':1",
                    "doc_category": args[11],
                    "org_code": args[12],
                    "visibility_tier": args[13],
                    "acl_roles": list(args[14] or []),
                    "is_active": bool(args[15]),
                    "valid_from": args[16],
                    "valid_to": args[17],
                    "ver_tli": int(args[18]),
                    "ver_lsn": str(args[19]),
                    "ver_seq": int(args[20]),
                }
            elif "INSERT INTO kb_entities" in sql:
                eid = args[0]
                self.entities[eid] = {
                    "entity_id": eid,
                    "entity_type": args[1],
                    "canonical_name": args[2],
                    "normalized_aliases": list(args[3] or []),
                    "cert_no_hmac": args[4],
                    "cert_no_cipher": args[5],
                    "cert_no_masked": args[6],
                    "risk_status": args[7],
                    "entity_status": args[8],
                    "merged_into_id": args[9],
                    "ver_tli": int(args[10]),
                    "ver_lsn": str(args[11]),
                    "ver_seq": int(args[12]),
                    "created_at": args[13],
                    "updated_at": args[14],
                }
            elif "INSERT INTO kb_canonical_facts" in sql:
                fid = args[0]
                self.facts[fid] = {
                    "fact_id": fid,
                    "subj_entity_id": args[1],
                    "obj_entity_id": args[2],
                    "rel_type": args[3],
                    "rel_sub_type": args[4],
                    "external_biz_key": args[5],
                    "exclusivity_mode": args[6],
                    "rel_props": args[7],
                    "source_channel": args[8],
                    "authority_rank": int(args[9]),
                    "source_chunk_ids": list(args[10] or []),
                    "verbatim_quote": args[11],
                    "table_cell_ref": args[12],
                    "confidence": float(args[13]),
                    "report_publish_date": args[14],
                    "valid_from": args[15],
                    "valid_to": args[16],
                    "is_masked": bool(args[17]),
                    "effective_visibility_tier": args[18],
                    "owner_org_codes": list(args[19] or []),
                    "effective_acl_roles": list(args[20] or []),
                    "ver_tli": int(args[21]),
                    "ver_lsn": str(args[22]),
                    "ver_seq": int(args[23]),
                    "ingested_at": args[24],
                    "invalidated_at": args[25],
                }
            return "OK"

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            if "nextval('seq_kb_outbox_scn')" in sql:
                self.scn_seq += 1
                self.ops_log.append(f"NEXTVAL_SCN:{self.scn_seq}")
                return {"scn": self.scn_seq}
            if "FROM kb_idempotency_keys" in sql and "SELECT" in sql:
                return None
            if "INSERT INTO kb_idempotency_keys" in sql:
                return {
                    "created_date": date.today(),
                    "idempotency_key": args[0],
                    "request_sha256": args[1],
                    "lock_status": "IN_PROGRESS",
                    "locked_until": args[2],
                    "http_status": None,
                    "response_json": None,
                    "created_at": args[3],
                }
            if "FROM kb_documents WHERE doc_id" in sql:
                return self.docs.get(args[0])
            if "FROM kb_entities WHERE entity_id = $1" in sql:
                return self.entities.get(args[0])
            if "FROM kb_canonical_facts" in sql and "LIMIT 1" in sql:
                fid = args[0]
                return self.facts.get(fid)
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if "FROM kb_ontology_schemas" in sql:
                return [
                    {
                        "ontology_version": r.ontology_version,
                        "rel_type": r.rel_type,
                        "allowed_subj_types": list(r.allowed_subj_types),
                        "allowed_obj_types": list(r.allowed_obj_types),
                        "exclusivity_policy": r.exclusivity_policy,
                        "ppr_edge_weight": r.ppr_edge_weight,
                        "extract_json_schema": json.dumps(r.extract_json_schema),
                        "nli_hypothesis_tpl": r.nli_hypothesis_tpl,
                        "is_active": r.is_active,
                    }
                    for r in DEFAULT_ONTOLOGY_RULES
                ]
            if "FROM kb_entities" in sql and "FOR UPDATE" in sql:
                ids = sorted(args[0])
                self.ops_log.append(f"LOCK_ENTITIES:{','.join(ids)}")
                return [self.entities[eid] for eid in ids if eid in self.entities]
            if "FROM kb_chunks WHERE doc_id = $1" in sql:
                active_only = "is_active = TRUE" in sql
                return [
                    c
                    for c in self.chunks.values()
                    if c["doc_id"] == args[0] and (not active_only or c["is_active"])
                ]
            if "FROM kb_chunks WHERE chunk_id = ANY" in sql:
                return [self.chunks[cid] for cid in args[0] if cid in self.chunks]
            if "FROM kb_canonical_facts" in sql and "source_chunk_ids &&" in sql:
                cset = set(args[0])
                return [
                    f
                    for f in self.facts.values()
                    if f["valid_to"] is None and bool(cset.intersection(f["source_chunk_ids"]))
                ]
            if "FROM kb_canonical_facts" in sql and "subj_entity_id = $1 OR obj_entity_id = $1" in sql:
                eid = args[0]
                return [
                    f
                    for f in self.facts.values()
                    if f["subj_entity_id"] == eid or f["obj_entity_id"] == eid
                ]
            return []

    class _StatefulOutboxPool:
        def __init__(self, conn: _StatefulOutboxPgConn) -> None:
            self.conn = conn

        @asynccontextmanager
        async def acquire(self):
            yield self.conn

    conn = _StatefulOutboxPgConn()
    pool = _StatefulOutboxPool(conn)
    cfg = KanonSettings(
        runtime_mode="production",
        cdc_capture_mode="outbox",
        kms_cert_hmac_key_hex="aa" * 32,
        kms_cert_aes_key_hex="bb" * 32,
        governance_override_secret="prod-custom-gov-secret-v2",
    )
    pg_store = PostgresRelationalStore(pool, cdc_mode="outbox")  # type: ignore[arg-type]
    mem_bundle = create_standalone_storage_bundle()
    mod_1a = Mod1ATransactionService(cfg, pg_store, mem_bundle.cache, mem_bundle.bus)

    # 1. Metadata-only update on already INDEXED document with identical SHA-256
    upd_payload = {
        "doc_id": "doc_meta_1",
        "doc_title": "升级密级后的尽调报告",
        "masked_doc_title": "绝密报告脱敏名",
        "doc_no": None,
        "doc_category": "AUDIT",
        "provenance_type": "REPORT_ORIGINAL",
        "visibility_tier": "STRICT_ISOLATED",
        "org_code": "ORG_SEC",
        "acl_roles": ["ROLE_SEC"],
        "publish_date": "2026-01-10",
        "valid_from": "2026-01-10",
        "valid_to": None,
        "content_uri": "mem://meta1",
        "content_sha256": doc_sha,
    }
    upd_req_sha = hashlib.sha256(json.dumps(upd_payload, sort_keys=True).encode()).hexdigest()
    ctx_upd = WriteRequestContext(
        trace_id="trc_meta_upd",
        endpoint="/v1/ingestion/documents",
        caller_id="ingestor",
        org_code="ORG_SEC",
        access_roles=["ROLE_SEC"],
        idempotency_key="idem-meta-upd-1",
        request_sha256=upd_req_sha,
        recv_epoch_ms=1000,
        deadline_epoch_ms=9999999999999,
        governance_override_token=sign_governance_override_token(
            batch_source="DOC_GOV_OVERRIDE",
            secret="prod-custom-gov-secret-v2",
            request_sha256=upd_req_sha,
        ),
    )
    code, resp = await mod_1a.submit_document(ctx_upd, upd_payload)
    assert code == 200
    assert resp["ingest_status"] == "INDEXED"

    # LOCK_ENTITIES + post-lock NEXTVAL_SCN must precede every OUTBOX_EMIT, and all events share ONE commit_scn
    # with ZERO wasted sequence allocations!
    lock_idx = next(i for i, op in enumerate(conn.ops_log) if op.startswith("LOCK_ENTITIES:"))
    first_emit_idx = next(i for i, op in enumerate(conn.ops_log) if op.startswith("OUTBOX_EMIT:"))
    assert lock_idx < first_emit_idx
    assert [op for op in conn.ops_log if op.startswith("NEXTVAL_SCN:")] == ["NEXTVAL_SCN:101"]
    assert len({scn for scn, _, _, _ in conn.outbox_rows}) == 1
    post_lock_scn = conn.outbox_rows[0][0]
    assert post_lock_scn == 101
    assert [seq for _, seq, _, _ in conn.outbox_rows] == [1, 2, 3]
    assert [etype for _, _, _, etype in conn.outbox_rows] == [
        "CHUNK_UPSERT",
        "FACT_UPSERT",
        "ENTITY_UPSERT",
    ]
    comp_commit = decode_lsn_hex(resp["commit_lsn"])
    assert comp_commit.ver_lsn_int == post_lock_scn and comp_commit.ver_seq == 3
    assert conn.chunks["chk_meta_inactive"]["visibility_tier"] == "STRICT_ISOLATED"

    # Read-only transactions must consume ZERO SCNs and must not clobber current_flush_lsn_hex
    flush_before_ro = pg_store.current_flush_lsn_hex()
    conn.ops_log.clear()
    async with pg_store.transaction() as ro_tx:
        _ = await ro_tx.get_document("doc_meta_1")
        _ = await ro_tx.find_downstream_merged_entities("ent_meta_subj")
    assert [op for op in conn.ops_log if op.startswith("NEXTVAL_SCN:")] == []
    assert pg_store.current_flush_lsn_hex() == flush_before_ro

    # 2. Governance supersede in outbox mode: single ascending lock pass + single commit_scn (102, contiguous!)
    conn.ops_log.clear()
    conn.outbox_rows.clear()
    sup_payload = {
        "old_doc_id": "doc_meta_1",
        "new_doc_id": "doc_meta_2",
        "effective_end_date": "2026-06-01",
        "operator_id": "gov_1",
        "reason": "制度换版",
    }
    ctx_sup = WriteRequestContext(
        trace_id="trc_sup_anchor",
        endpoint="/v1/governance/versions:supersede",
        caller_id="gov",
        org_code="ORG_SEC",
        access_roles=["ROLE_KG_GOVERNOR"],
        idempotency_key="idem-sup-anchor-1",
        request_sha256=hashlib.sha256(json.dumps(sup_payload, sort_keys=True).encode()).hexdigest(),
        recv_epoch_ms=1000,
        deadline_epoch_ms=9999999999999,
    )
    s_code, s_resp = await mod_1a.supersede_document_version(ctx_sup, sup_payload)
    assert s_code == 200
    lock_ops = [op for op in conn.ops_log if op.startswith("LOCK_ENTITIES:")]
    assert len(lock_ops) == 1
    assert [op for op in conn.ops_log if op.startswith("NEXTVAL_SCN:")] == ["NEXTVAL_SCN:102"]
    assert conn.ops_log.index(lock_ops[0]) < next(
        i for i, op in enumerate(conn.ops_log) if op.startswith("OUTBOX_EMIT:")
    )
    assert len({scn for scn, _, _, _ in conn.outbox_rows}) == 1
    assert conn.outbox_rows[0][0] == 102
    assert any(etype == "ENTITY_UPSERT" for _, _, _, etype in conn.outbox_rows)
    assert decode_lsn_hex(s_resp["commit_lsn"]).ver_lsn_int == 102

    # 3. Re-upload chunk replacement in commit_internal_ingestion_batch: single post-lock commit_scn (103, contiguous!)
    conn.docs["doc_meta_2"]["valid_to"] = None
    conn.chunks["chk_rep_old"] = {
        **conn.chunks["chk_meta_active"],
        "chunk_id": "chk_rep_old",
        "doc_id": "doc_meta_2",
        "is_active": True,
    }
    conn.facts["fct_rep_old"] = {
        **conn.facts["fct_meta_1"],
        "fact_id": "fct_rep_old",
        "source_chunk_ids": ["chk_rep_old"],
        "valid_to": None,
        "invalidated_at": None,
    }
    conn.ops_log.clear()
    conn.outbox_rows.clear()
    new_chunk = ChunkRecord(
        chunk_id="chk_rep_new",
        doc_id="doc_meta_2",
        parent_chunk_id=None,
        prev_chunk_id=None,
        chunk_type="CLAUSE_BODY",
        page_no=1,
        section_path="新章节",
        raw_text="新正文",
        contextualized_text="新正文",
        table_coord_meta=None,
        tsv_tokens=["新正文"],
        doc_category="REPORT",
        org_code="ORG_SEC",
        visibility_tier="STRICT_ISOLATED",
        acl_roles=["ROLE_SEC"],
        is_active=True,
        valid_from=date(2026, 6, 1),
        valid_to=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
    )
    c_lsn = await mod_1a.commit_internal_ingestion_batch(
        InternalIngestionCommitBatch(doc_id="doc_meta_2", chunks=[new_chunk])
    )
    assert [op for op in conn.ops_log if op.startswith("NEXTVAL_SCN:")] == ["NEXTVAL_SCN:103"]
    assert len({scn for scn, _, _, _ in conn.outbox_rows}) == 1
    assert decode_lsn_hex(c_lsn).ver_lsn_int == 103


@pytest.mark.asyncio
async def test_standalone_http_submit_document_auto_builds_leiden_communities_and_enforces_visibility() -> None:
    """Verify standalone HTTP document submission populates kb_topic_communities without manual sync_once(run_leiden=True)."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)

    leiden_calls: list[str] = []
    orig_recompute = rt.community_builder.recompute_leiden_for_category

    async def _spy_recompute(doc_category: str, lsn_hex: str | None = None):
        leiden_calls.append(doc_category)
        return await orig_recompute(doc_category, lsn_hex=lsn_hex)

    rt.community_builder.recompute_leiden_for_category = _spy_recompute  # type: ignore[method-assign]

    org_a_headers = {
        "X-Caller-Id": "caller-a",
        "X-Org-Code": "ORG_A",
        "X-Access-Roles": "ROLE_ANALYST,ROLE_AUDIT_SEC",
    }
    org_b_headers = {
        "X-Caller-Id": "caller-b",
        "X-Org-Code": "ORG_B",
        "X-Access-Roles": "ROLE_ANALYST",
    }

    pol_bytes = (
        "第一章 供应链保理授信规范\n\n"
        "第一条 核心企业应收账款池融资应当核验中登网质押登记编号与贸易背景发票。\n\n"
        "第二条 跨区域保理额度审批须执行双人穿透核查。\n"
    ).encode()
    pol_sha = hashlib.sha256(pol_bytes).hexdigest()
    pol_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/pol_auto.md", pol_bytes)

    aud_bytes = (
        "# 专项绝密稽核底稿\n\n"
        "## 一、违规资金回流核查\n\n"
        "截至2026年8月，暗影壳贸易有限公司为天穹控股有限公司提供连带责任保证担保9000万元，2026年2月1日生效。\n"
    ).encode()
    aud_sha = hashlib.sha256(aud_bytes).hexdigest()
    aud_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/aud_auto.md", aud_bytes)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://standalone"
    ) as client:
        # 1. Structured batch write has parsed_docs == [] -> Leiden NOT triggered unnecessarily
        r_batch = await client.post(
            "/v1/ingestion/facts:batch",
            headers={**org_a_headers, "Idempotency-Key": "idem-auto-leiden-b1"},
            json={
                "batch_source": "AUTO_TEST",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_auto_1", "entity_type": "Company", "canonical_name": "保理甲方有限公司"},
                    {"entity_id": "ent_auto_2", "entity_type": "Company", "canonical_name": "保理乙方有限公司"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_auto_1",
                        "obj_entity_id": "ent_auto_2",
                        "rel_type": "GUARANTEES",
                        "valid_from": "2026-01-01",
                    }
                ],
            },
        )
        assert r_batch.status_code == 200
        assert leiden_calls == []

        # 2. Submit PUBLIC_FULL POLICY document via HTTP -> Leiden auto-runs for "POLICY"
        r_pol = await client.post(
            "/v1/ingestion/documents",
            headers={**org_a_headers, "Idempotency-Key": "idem-auto-leiden-d1"},
            json={
                "doc_id": "doc_pol_auto_01",
                "doc_title": "供应链保理授信审查管理办法",
                "masked_doc_title": "保理制度",
                "doc_no": "保发〔2026〕8号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-03-01",
                "valid_from": "2026-03-01",
                "content_uri": pol_uri,
                "content_sha256": pol_sha,
            },
        )
        assert r_pol.status_code == 202
        assert leiden_calls == ["POLICY"]
        pol_comms = await rt.storage.relational.list_active_communities(doc_category="POLICY")
        assert any(c.community_level == 1 for c in pol_comms)
        assert any(c.community_level == 2 for c in pol_comms)

        # 3. Immediately query `/v1/query/documents:hybrid` without manual sync_once -> matched_communities populated!
        r_hyb_pol = await client.post(
            "/v1/query/documents:hybrid",
            headers=org_b_headers,
            json={
                "query": "供应链保理应收账款质押登记核验",
                "doc_categories": ["POLICY"],
                "include_topic_communities": True,
            },
        )
        assert r_hyb_pol.status_code == 200
        assert len(r_hyb_pol.json()["matched_communities"]) >= 1
        assert len(r_hyb_pol.json()["chunks"]) >= 1

        # 4. Submit STRICT_ISOLATED AUDIT document -> Leiden auto-runs for "AUDIT", but unauthorized ORG_B cannot see its community!
        r_aud = await client.post(
            "/v1/ingestion/documents",
            headers={**org_a_headers, "Idempotency-Key": "idem-auto-leiden-d2"},
            json={
                "doc_id": "doc_aud_auto_01",
                "doc_title": "专项绝密稽核底稿",
                "masked_doc_title": "稽核归档",
                "doc_no": None,
                "doc_category": "AUDIT",
                "provenance_type": "AUDIT_ARCHIVE",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_AUDIT_SEC"],
                "publish_date": "2026-08-01",
                "valid_from": "2026-08-01",
                "content_uri": aud_uri,
                "content_sha256": aud_sha,
            },
        )
        assert r_aud.status_code == 202
        assert leiden_calls == ["POLICY", "AUDIT"]

        r_hyb_unauth = await client.post(
            "/v1/query/documents:hybrid",
            headers=org_b_headers,
            json={
                "query": "暗影壳贸易有限公司违规资金回流核查",
                "include_topic_communities": True,
            },
        )
        assert r_hyb_unauth.status_code == 200
        assert r_hyb_unauth.json()["matched_communities"] == []
        assert all(c["doc_id"] != "doc_aud_auto_01" for c in r_hyb_unauth.json()["chunks"])

        r_hyb_unauth_aud = await client.post(
            "/v1/query/documents:hybrid",
            headers=org_b_headers,
            json={
                "query": "暗影壳贸易有限公司违规资金回流核查",
                "doc_categories": ["AUDIT"],
                "include_topic_communities": True,
            },
        )
        assert r_hyb_unauth_aud.status_code == 200
        assert r_hyb_unauth_aud.json()["matched_communities"] == []
        assert r_hyb_unauth_aud.json()["chunks"] == []

        r_hyb_auth = await client.post(
            "/v1/query/documents:hybrid",
            headers=org_a_headers,
            json={
                "query": "暗影壳贸易有限公司违规资金回流核查",
                "doc_categories": ["AUDIT"],
                "include_topic_communities": True,
            },
        )
        assert r_hyb_auth.status_code == 200
        assert len(r_hyb_auth.json()["matched_communities"]) >= 1
        assert len(r_hyb_auth.json()["chunks"]) >= 1

        # 5. Metadata-only re-submit of doc_pol_auto_01 upgrading visibility to STRICT_ISOLATED locks & updates all views cleanly
        r_pol_meta = await client.post(
            "/v1/ingestion/documents",
            headers={**org_a_headers, "Idempotency-Key": "idem-auto-leiden-d1-meta"},
            json={
                "doc_id": "doc_pol_auto_01",
                "doc_title": "供应链保理授信审查管理办法（内控绝密版）",
                "masked_doc_title": "保理内控制度",
                "doc_no": "保发〔2026〕8号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_AUDIT_SEC"],
                "publish_date": "2026-03-01",
                "valid_from": "2026-03-01",
                "content_uri": pol_uri,
                "content_sha256": pol_sha,
            },
        )
        assert r_pol_meta.status_code == 200
        assert r_pol_meta.json()["ingest_status"] == "INDEXED"

        r_hyb_after_lockdown = await client.post(
            "/v1/query/documents:hybrid",
            headers=org_b_headers,
            json={
                "query": "供应链保理应收账款质押登记核验",
                "doc_categories": ["POLICY"],
                "include_topic_communities": True,
            },
        )
        assert r_hyb_after_lockdown.status_code == 200
        assert r_hyb_after_lockdown.json()["matched_communities"] == []
        assert r_hyb_after_lockdown.json()["chunks"] == []

        # PolicyDoc & Clause entities of locked-down doc_pol_auto_01 must ALSO be STRICT_ISOLATED across all read endpoints & vector views!
        model_id = rt.settings.active_embedding_model_id
        locked_doc_ents = [
            e
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if any(a == "DOC_ID:doc_pol_auto_01" for a in e.normalized_aliases)
        ]
        assert len(locked_doc_ents) >= 3  # 1 PolicyDoc + 2 Clause entities
        for de in locked_doc_ents:
            ge = rt.storage.relational.graph_embeddings[model_id][("ENTITY", de.entity_id)]  # type: ignore[attr-defined]
            assert ge.visibility_tier == "STRICT_ISOLATED"
            assert ge.owner_org_codes == ["ORG_A"]
            assert "供应链保理授信审查管理办法（内控绝密版）" in de.canonical_name

        locked_eids = {de.entity_id for de in locked_doc_ents}
        r_ev_after_lockdown = await client.post(
            "/v1/query/evidence:retrieve",
            headers=org_b_headers,
            json={
                "query": "供应链保理授信审查管理办法应收账款池融资",
                "seed_entity_ids": list(locked_eids),
            },
        )
        assert r_ev_after_lockdown.status_code == 200
        assert locked_eids.isdisjoint(
            {e["entity_id"] for e in r_ev_after_lockdown.json()["entities"]}
        )

        r_trav_after_lockdown = await client.post(
            "/v1/query/subgraph:traverse",
            headers=org_b_headers,
            json={"start_entity_ids": [locked_doc_ents[0].entity_id], "max_hops": 1},
        )
        assert r_trav_after_lockdown.status_code == 200
        assert r_trav_after_lockdown.json()["nodes"] == []

        r_hist_after_lockdown = await client.post(
            "/v1/query/snapshot:history",
            headers=org_b_headers,
            json={
                "entity_ids": [locked_doc_ents[0].entity_id],
                "as_of_valid_date": "2026-04-01",
            },
        )
        assert r_hist_after_lockdown.status_code == 200
        assert r_hist_after_lockdown.json()["entities"] == []


@pytest.mark.asyncio
async def test_mixed_visibility_leiden_sanitization_category_migration_and_starvation_guard() -> None:
    """Attack mixed-visibility same-category Leiden clusters, 5+ isolated community starvation, and metadata category migration."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)

    sec_headers = {
        "X-Caller-Id": "sec-ingestor",
        "X-Org-Code": "ORG_SEC",
        "X-Access-Roles": "ROLE_SEC,ROLE_ANALYST",
    }
    pub_headers = {
        "X-Caller-Id": "pub-caller",
        "X-Org-Code": "ORG_PUB",
        "X-Access-Roles": "ROLE_ANALYST",
    }

    rep_pub_bytes = (
        "# 华东装备制造集团有限公司公开授信综述\n\n"
        "## 一、公开主营业务与产能概况\n\n"
        "华东装备制造集团有限公司与园区绿能配套有限公司联合推进智能数控机床研发与园区绿色制造项目。\n"
    ).encode()
    rep_pub_sha = hashlib.sha256(rep_pub_bytes).hexdigest()
    rep_pub_uri = await rt.storage.objects.put_object(
        "kb-raw-docs", "raw/rep_mix_pub.md", rep_pub_bytes
    )

    rep_sec_bytes = (
        "# 华东装备关联反洗钱专案底稿\n\n"
        "## 绝密反洗钱移送结论\n\n"
        "截至2026年9月，暗影离岸空壳有限公司为华东装备制造集团有限公司提供连带责任保证担保6800万元，2026年4月1日生效，并涉及园区绿能配套有限公司反洗钱移送专案线索。\n"
    ).encode()
    rep_sec_sha = hashlib.sha256(rep_sec_bytes).hexdigest()
    rep_sec_uri = await rt.storage.objects.put_object(
        "kb-raw-docs", "raw/rep_mix_sec.md", rep_sec_bytes
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://mix"
    ) as client:
        # Register shared verified entity so both REPORT docs bridge into a single Leiden cluster
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**sec_headers, "Idempotency-Key": "idem-mix-ent-1"},
            json={
                "batch_source": "MIX_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_id": "ent_mix_huadong",
                        "entity_type": "Company",
                        "canonical_name": "华东装备制造集团有限公司",
                        "cert_no": "913100007777888899",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_mix_partner",
                        "entity_type": "Company",
                        "canonical_name": "园区绿能配套有限公司",
                        "cert_no": "913100007777888800",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_mix_huadong",
                        "obj_entity_id": "ent_mix_partner",
                        "rel_type": "GUARANTEES",
                        "valid_from": "2025-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )

        r1 = await client.post(
            "/v1/ingestion/documents",
            headers={**pub_headers, "Idempotency-Key": "idem-mix-doc-pub"},
            json={
                "doc_id": "doc_rep_mix_pub",
                "doc_title": "华东装备制造集团有限公司公开授信综述",
                "masked_doc_title": "公开综述",
                "doc_no": None,
                "doc_category": "REPORT",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_PUB",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-09-01",
                "valid_from": "2026-09-01",
                "content_uri": rep_pub_uri,
                "content_sha256": rep_pub_sha,
            },
        )
        assert r1.status_code == 202

        r2 = await client.post(
            "/v1/ingestion/documents",
            headers={**sec_headers, "Idempotency-Key": "idem-mix-doc-sec"},
            json={
                "doc_id": "doc_rep_mix_sec",
                "doc_title": "华东装备关联反洗钱专案底稿",
                "masked_doc_title": "专案底稿",
                "doc_no": None,
                "doc_category": "REPORT",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_SEC",
                "acl_roles": ["ROLE_SEC"],
                "publish_date": "2026-09-15",
                "valid_from": "2026-09-15",
                "content_uri": rep_sec_uri,
                "content_sha256": rep_sec_sha,
            },
        )
        assert r2.status_code == 202

        # Confirm raw Leiden community bridged both chunks and contains the secret PROVISIONAL entity
        rep_comms = await rt.storage.relational.list_active_communities(doc_category="REPORT")
        assert any(len(c.member_chunk_ids) == 2 for c in rep_comms)
        secret_prov_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if "暗影离岸空壳" in e.canonical_name
        )

        # Also add 6 pure STRICT_ISOLATED communities in REPORT with high keyword overlap to test anti-starvation
        sec_only_cid = next(
            c.chunk_id
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_rep_mix_sec" and c.chunk_type == "CLAUSE_BODY"
        )
        now = datetime.now(UTC)
        for idx in range(6):
            await rt.storage.relational.upsert_community(
                CommunityRecord(
                    community_id=f"comm_sec_starve_{idx}",
                    parent_community_id=None,
                    community_level=2,
                    doc_category="REPORT",
                    community_label=f"REPORT | 华东装备制造集团有限公司 | 绝密专案子簇{idx}",
                    keyword_tags=["华东装备制造集团有限公司", "数控机床", "园区绿色制造"],
                    core_entity_ids=["ent_mix_huadong", secret_prov_eid],
                    relation_stats={"GUARANTEES": 1},
                    member_chunk_ids=[sec_only_cid],
                    rep_chunk_ids=[sec_only_cid],
                    member_count=1,
                    is_active=True,
                    ver_tli=1,
                    ver_lsn="0/999",
                    ver_seq=idx + 1,
                    updated_at=now,
                )
            )

        # 1. Probing secret-only keyword as unauthorized ORG_PUB must NOT match mixed community!
        r_probe = await client.post(
            "/v1/query/documents:hybrid",
            headers=pub_headers,
            json={
                "query": "暗影离岸反洗钱移送专案线索",
                "doc_categories": ["REPORT"],
                "include_topic_communities": True,
            },
        )
        assert r_probe.status_code == 200
        assert r_probe.json()["matched_communities"] == []
        assert all(c["doc_id"] != "doc_rep_mix_sec" for c in r_probe.json()["chunks"])

        # 2. Querying public shared entity as ORG_PUB succeeds (not starved by 6 secret communities!)
        #    AND returned community metadata is strictly sanitized (zero secret labels/tags/entity IDs)!
        r_pub_q = await client.post(
            "/v1/query/documents:hybrid",
            headers=pub_headers,
            json={
                "query": "华东装备制造集团有限公司数控机床园区绿色制造",
                "doc_categories": ["REPORT"],
                "include_topic_communities": True,
            },
        )
        assert r_pub_q.status_code == 200
        pub_comms_out = r_pub_q.json()["matched_communities"]
        assert len(pub_comms_out) >= 1
        for mc in pub_comms_out:
            assert "暗影离岸空壳" not in mc["community_label"]
            assert "绝密反洗钱" not in mc["community_label"]
            assert secret_prov_eid not in mc["core_entity_ids"]
            assert all("反洗钱" not in tag and "暗影" not in tag for tag in mc["keyword_tags"])

        # 3. Authorized ORG_SEC sees full unsanitized community
        r_sec_q = await client.post(
            "/v1/query/documents:hybrid",
            headers=sec_headers,
            json={
                "query": "暗影离岸空壳有限公司反洗钱移送专案线索",
                "doc_categories": ["REPORT"],
                "include_topic_communities": True,
            },
        )
        assert r_sec_q.status_code == 200
        assert len(r_sec_q.json()["matched_communities"]) >= 1

        # 4. Metadata-only doc_category migration (REPORT -> EXTERNAL) cleans old category & auto-builds new category!
        r_cat_mig = await client.post(
            "/v1/ingestion/documents",
            headers={**pub_headers, "Idempotency-Key": "idem-mix-doc-pub-catmig"},
            json={
                "doc_id": "doc_rep_mix_pub",
                "doc_title": "华东装备制造集团有限公司外部公开披露",
                "masked_doc_title": "外部披露",
                "doc_no": None,
                "doc_category": "EXTERNAL",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_PUB",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-09-01",
                "valid_from": "2026-09-01",
                "content_uri": rep_pub_uri,
                "content_sha256": rep_pub_sha,
            },
        )
        assert r_cat_mig.status_code == 200
        assert r_cat_mig.json()["ingest_status"] == "INDEXED"

        # Old REPORT category now has ONLY STRICT_ISOLATED chunks -> ORG_PUB sees 0 REPORT communities & 0 chunks
        r_old_cat = await client.post(
            "/v1/query/documents:hybrid",
            headers=pub_headers,
            json={
                "query": "华东装备制造集团有限公司数控机床园区绿色制造",
                "doc_categories": ["REPORT"],
                "include_topic_communities": True,
            },
        )
        assert r_old_cat.status_code == 200
        assert r_old_cat.json()["matched_communities"] == []
        assert r_old_cat.json()["chunks"] == []

        # New EXTERNAL category was automatically clustered in standalone mode -> ORG_PUB sees EXTERNAL community!
        r_new_cat = await client.post(
            "/v1/query/documents:hybrid",
            headers=pub_headers,
            json={
                "query": "华东装备制造集团有限公司数控机床园区绿色制造",
                "doc_categories": ["EXTERNAL"],
                "include_topic_communities": True,
            },
        )
        assert r_new_cat.status_code == 200
        assert len(r_new_cat.json()["matched_communities"]) >= 1
        assert len(r_new_cat.json()["chunks"]) >= 1


def test_repository_hygiene_apache2_license_and_dockerfile_packaging() -> None:
    import re
    import tomllib

    repo_root = Path(__file__).resolve().parents[1]

    license_bytes = (repo_root / "LICENSE").read_bytes()
    license_text = license_bytes.decode("utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in license_text
    assert "END OF TERMS AND CONDITIONS" in license_text
    assert len(license_text.splitlines()) >= 200
    assert (
        hashlib.sha256(license_bytes).hexdigest()
        == "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
    )

    uv_lock = tomllib.loads((repo_root / "uv.lock").read_text(encoding="utf-8"))
    dockerfile_text = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim-bookworm AS builder" in dockerfile_text
    assert "FROM python:3.11-slim-bookworm AS runtime" in dockerfile_text
    assert "uv sync --frozen" in dockerfile_text
    assert "libstdc++6" in dockerfile_text
    assert "ca-certificates" in dockerfile_text
    assert "USER kanon" in dockerfile_text
    assert "EXPOSE 8000" in dockerfile_text

    m = re.search(r"FROM\s+ghcr\.io/astral-sh/uv:(\d+)\.(\d+)\.(\d+)", dockerfile_text)
    assert m is not None
    uv_ver = tuple(int(x) for x in m.groups())
    if int(uv_lock.get("revision", 1)) >= 5:
        assert uv_ver >= (0, 13, 0), f"Dockerfile uv {uv_ver} too old for uv.lock revision {uv_lock.get('revision')}"

    gitignore_text = (repo_root / ".gitignore").read_text(encoding="utf-8")
    assert ".Codex-goal" not in gitignore_text
    assert not (repo_root / ".Codex-goal.md").exists()
