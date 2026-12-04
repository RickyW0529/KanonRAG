"""Comprehensive 42-boundary verification suite covering Audit Fixes #1~#40 and Scenarios (1)~(42)."""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from kanonrag.adapters.doc_parser.mineru_client import (
    DocumentParserAdapter,
    LayoutQualityGateError,
)
from kanonrag.adapters.model_spi.client import (
    ModelSPIClient,
    UpstreamModelUnavailableError,
    build_dynamic_extraction_schema,
)
from kanonrag.app import KanonRuntime, create_app
from kanonrag.core.codecs.crypto import (
    scrub_sensitive_text,
    sign_governance_override_token,
)
from kanonrag.core.codecs.ids import (
    compute_request_sha256,
    make_entity_id,
    parse_and_validate_s3_uri,
)
from kanonrag.core.codecs.lsn import ZERO_LSN_HEX, encode_lsn_hex
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.models import (
    AuditLogRecord,
    CdcEventEnvelope,
    ChunkRecord,
    OntologySchemaRule,
    QueryPlan,
    RawRecallBundle,
    ReadRequestContext,
    SecurityFilterPredicate,
    WriteRequestContext,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.chunker import (
    build_chunks_and_doc_entities,
    entity_dict_to_record,
    tokenize_for_tsv,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.disambiguator import (
    disambiguate_document_candidates,
)
from kanonrag.retrieval.mod_3d_rerank_guard.audit_session import (
    AuditAndSessionPostProcessor,
    sanitize_audit_request_payload,
)
from kanonrag.storage.kafka_s3.production_bus import KafkaEventBus, MinioHttpObjectStore
from kanonrag.storage.memory.standalone_stores import (
    InMemoryObjectStore,
    create_standalone_storage_bundle,
)
from kanonrag.storage.postgres.partition_manager import PostgresPartitionManager
from kanonrag.storage.postgres.repositories import (
    PostgresRelationalStore,
    PostgresTxSession,
    _row_to_fact,
)
from kanonrag.synchronization.mod_2a_cdc_dispatcher.capture import (
    OutboxGapBarrierScanner,
    PostgresLogicalSlotScanner,
)
from kanonrag.synchronization.mod_2a_cdc_dispatcher.dispatcher import Mod2ACdcDispatcher
from kanonrag.synchronization.mod_2b_view_sync.community_builder import TopicCommunityBuilder
from kanonrag.synchronization.mod_2b_view_sync.model_switcher import VectorModelSwitcher
from kanonrag.synchronization.mod_2c_reconciler.watermark import WatermarkController


def _headers(
    org: str = "ORG_A",
    roles: str = "ROLE_ANALYST,ROLE_KG_GOVERNOR,ROLE_SECRET_AUDIT",
    caller: str = "tester",
    idem: str | None = None,
    override_token: str | None = None,
) -> dict[str, str]:
    h = {
        "X-Caller-Id": caller,
        "X-Org-Code": org,
        "X-Access-Roles": roles,
    }
    if idem:
        h["Idempotency-Key"] = idem if len(idem) >= 8 else f"idem-{idem}"
    if override_token:
        h["X-Governance-Override-Token"] = override_token
    return h


# ==============================================================================
# Group 1: Security & Cross-Org Isolation Boundaries — Scenarios (1) ~ (10)
# ==============================================================================


@pytest.mark.asyncio
async def test_b01_coevidence_public_upgrade_masks_unauthorized_chunk_quote_and_table_ref() -> None:
    """Scenario (1) / Fix #1: Co-evidenced PUBLIC_FULL fact never leaks ORG_A confidential quote/table_cell_ref/chunk_id to ORG_B."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    sec_md = (
        "# 绝密授信尽调表\n\n"
        "| 担保方 | 被担保方 | 金额 |\n"
        "| --- | --- | --- |\n"
        "| 华海制造有限公司 | 远航物流有限公司 | 5000万 |\n\n"
        "华海制造有限公司对远航物流有限公司提供连带担保5000万元。\n"
    ).encode()
    sec_sha = hashlib.sha256(sec_md).hexdigest()
    sec_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b01_sec.md", sec_md)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b01-seed-ents"),
            json={
                "batch_source": "CORE_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_comp_huahai", "entity_type": "Company", "canonical_name": "华海制造有限公司", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_comp_yuanhang", "entity_type": "Company", "canonical_name": "远航物流有限公司", "cert_no": "913101009876548832"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_comp_huahai",
                        "obj_entity_id": "ent_comp_yuanhang",
                        "rel_type": "HOLDS_SHARE",
                        "external_biz_key": "SH-B01",
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        assert r_seed.status_code == 200
        # 1. Ingest STRICT_ISOLATED doc fact via internal commit (simulating confidential extracted quote & table cell)
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b01-sec-doc"),
            json={
                "doc_id": "doc_b01_sec",
                "doc_title": "内部绝密尽调底稿",
                "masked_doc_title": "内部归档材料",
                "doc_category": "AUDIT",
                "provenance_type": "AUDIT_ARCHIVE",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_SECRET_AUDIT"],
                "publish_date": "2026-01-10",
                "valid_from": "2026-01-10",
                "content_uri": sec_uri,
                "content_sha256": sec_sha,
            },
        )
        async with rt.storage.relational.transaction() as tx:
            sec_chunks = await tx.list_chunks_by_doc("doc_b01_sec", active_only=True)
        sec_cid = next(c.chunk_id for c in sec_chunks if c.chunk_type != "DIRECTORY_NODE")

        # Attach confidential doc-extracted fact with verbatim_quote and table_cell_ref
        from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
        from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_b01_sec",
                facts=[
                    CandidateFactInput(
                        subj_entity_id="ent_comp_huahai",
                        obj_entity_id="ent_comp_yuanhang",
                        rel_type="GUARANTEES",
                        rel_sub_type="连带责任保证",
                        external_biz_key="G-B01",
                        rel_props={"amount": 5000},
                        source_channel="DOC_EXTRACT",
                        source_chunk_ids=[sec_cid],
                        verbatim_quote="机密底稿原文：秘密授信批复担保5000万元",
                        table_cell_ref={"cell": "p1_t0_r1_c2"},
                        authority_rank=60,
                        confidence=0.92,
                        valid_from=date(2026, 1, 10),
                        base_visibility_tier="STRICT_ISOLATED",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_SECRET_AUDIT"],
                    )
                ],
            )
        )
        # 2. Co-evidence the exact same fact with PUBLIC_FULL STRUCTURED_SYNC (upgrading fact tier to PUBLIC_FULL)
        r_pub = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_HQ", idem="b01-pub-coev"),
            json={
                "batch_source": "PUBLIC_REGISTRY",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_comp_huahai",
                        "obj_entity_id": "ent_comp_yuanhang",
                        "rel_type": "GUARANTEES",
                        "rel_sub_type": "连带责任保证",
                        "external_biz_key": "G-B01",
                        "rel_props": {"amount": 5000},
                        "valid_from": "2026-01-10",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_HQ"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_pub.status_code == 200
        await rt.sync_once()

        # 3. External ORG_B sees the PUBLIC_FULL fact, but confidential quote/cell/chunk_id/doc_title are masked!
        r_b = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", caller="ext-b"),
            json={"query": "华海制造有限公司对外担保情况"},
        )
        assert r_b.status_code == 200
        vf_b = next(f for f in r_b.json()["verified_facts"] if f["rel_type"] == "GUARANTEES")
        assert vf_b["source_chunk_ids"] == []
        assert vf_b["verbatim_quote"] is None
        assert vf_b["table_cell_ref"] is None
        assert vf_b["doc_title"] is None

        # 4. Authorized ORG_A with ROLE_SECRET_AUDIT still receives its confidential quote & chunk reference
        r_a = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_A", roles="ROLE_ANALYST,ROLE_SECRET_AUDIT", caller="int-a"),
            json={"query": "华海制造有限公司对外担保情况"},
        )
        vf_a = next(f for f in r_a.json()["verified_facts"] if f["rel_type"] == "GUARANTEES")
        assert sec_cid in vf_a["source_chunk_ids"]
        assert "机密底稿原文" in (vf_a["verbatim_quote"] or "")
        assert vf_a["table_cell_ref"] == {"cell": "p1_t0_r1_c2"}

        # 5. Reverse co-evidence: STRICT_ISOLATED structured quote/cell co-evidenced by PUBLIC_FULL doc without quote
        # must NEVER fall back to leaking the STRICT_ISOLATED structured quote to ORG_B!
        pub_md = "第一章 公开披露\n\n第一条 华海制造向远航物流提供补充担保。\n".encode()
        pub_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b01_pub.md", pub_md)
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b01-sec-struct-quote"),
            json={
                "batch_source": "CORE_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_comp_huahai",
                        "obj_entity_id": "ent_comp_yuanhang",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-B01-REV",
                        "rel_props": {"amount": 2000},
                        "verbatim_quote": "ORG_A机密台账内部风控批注：关注类隐性代持",
                        "table_cell_ref": {"secret_sheet": "S1"},
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    }
                ],
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", idem="b01-pub-doc"),
            json={
                "doc_id": "doc_b01_pub",
                "doc_title": "公开担保披露",
                "masked_doc_title": "披露",
                "doc_category": "REPORT",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": pub_uri,
                "content_sha256": hashlib.sha256(pub_md).hexdigest(),
            },
        )
        async with rt.storage.relational.transaction() as tx:
            pub_cid = next(
                c.chunk_id
                for c in await tx.list_chunks_by_doc("doc_b01_pub", active_only=True)
                if c.chunk_type != "DIRECTORY_NODE"
            )
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_b01_pub",
                facts=[
                    CandidateFactInput(
                        subj_entity_id="ent_comp_huahai",
                        obj_entity_id="ent_comp_yuanhang",
                        rel_type="GUARANTEES",
                        rel_sub_type="",
                        external_biz_key="G-B01-REV",
                        rel_props={"amount": 2000},
                        source_channel="DOC_EXTRACT",
                        source_chunk_ids=[pub_cid],
                        verbatim_quote=None,
                        table_cell_ref=None,
                        authority_rank=60,
                        confidence=0.90,
                        valid_from=date(2026, 2, 1),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                    )
                ],
            )
        )
        await rt.sync_once()
        r_b2 = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", caller="ext-b2"),
            json={"query": "华海制造有限公司对外担保情况"},
        )
        vf_b_rev = [
            f
            for f in r_b2.json()["verified_facts"]
            if f["rel_type"] == "GUARANTEES" and f["rel_props"].get("amount") == 2000
        ]
        assert len(vf_b_rev) == 1
        assert vf_b_rev[0]["source_chunk_ids"] == [pub_cid]
        assert vf_b_rev[0]["verbatim_quote"] is None
        assert vf_b_rev[0]["table_cell_ref"] is None


@pytest.mark.asyncio
async def test_b02_cross_org_clue_policy_and_clause_entities_mask_raw_doc_title_and_block_probe() -> None:
    """Scenario (2) / Fix #2: CROSS_ORG_CLUE PolicyDoc/Clause entities mask raw doc_title and block secret title probing."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    clue_md = "第一章 专项管控\n\n第一条 严格限制新增敞口。\n".encode()
    clue_sha = hashlib.sha256(clue_md).hexdigest()
    clue_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b02_clue.md", clue_md)

    secret_title = "关于黑曜石集团重大违规代持的专项制度"
    masked_title = "跨机构风控专项制度线索"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_doc = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b02-clue-doc"),
            json={
                "doc_id": "doc_b02_clue",
                "doc_title": secret_title,
                "masked_doc_title": masked_title,
                "doc_no": "沪控〔2026〕77号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "CROSS_ORG_CLUE",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": clue_uri,
                "content_sha256": clue_sha,
            },
        )
        assert r_doc.status_code == 202
        await rt.sync_once()

        pol_eid = make_entity_id("PolicyDoc", doc_id="doc_b02_clue")
        # External ORG_B traverses from PolicyDoc entity ID -> sees masked_doc_title, NEVER secret_title!
        r_trav = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pol_eid], "max_hops": 1},
        )
        assert r_trav.status_code == 200
        body_str = r_trav.text
        assert secret_title not in body_str
        assert masked_title in body_str

        # External ORG_B probing `entities:resolve` (both HTTP and direct PolicyDoc planner) with secret_title MUST get UNRESOLVED!
        r_probe = await client.post(
            "/v1/query/entities:resolve",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"items": [{"mention_key": "p1", "name": secret_title}]},
        )
        assert r_probe.status_code == 200
        assert r_probe.json()["results"][0]["match_type"] == "UNRESOLVED"

        now_ms = int(time.time() * 1000)
        direct_res = await rt.retrieval.mod_3a.resolve_entities_direct(
            ReadRequestContext("tr_b02", "/v1/query/entities:resolve", "ext", "ORG_B", ["ROLE_ANALYST"], now_ms, now_ms + 2000),
            [{"mention_key": "p_pol", "entity_type": "PolicyDoc", "name": secret_title}],
        )
        assert direct_res[0]["match_type"] == "UNRESOLVED"

        # Sub-channel A2 FACT vector search also blocks probing unauthorized CROSS_ORG_CLUE PolicyDoc/Clause endpoints
        clue2_md = "第一章 总则\n\n第一条 参见本办法第二条执行。\n\n第二条 内部敞口管控。\n".encode()
        clue2_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b02_clue2.md", clue2_md)
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b02-clue2-doc"),
            json={
                "doc_id": "doc_b02_clue2",
                "doc_title": secret_title,
                "masked_doc_title": masked_title,
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "CROSS_ORG_CLUE",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-02",
                "valid_from": "2026-02-02",
                "content_uri": clue2_uri,
                "content_sha256": hashlib.sha256(clue2_md).hexdigest(),
            },
        )
        await rt.sync_once()
        mid = rt.settings.active_embedding_model_id
        clue_fids = [
            tid
            for (tt, tid) in rt.storage.relational.graph_embeddings[mid]  # type: ignore[attr-defined]
            if tt == "FACT"
        ]
        assert len(clue_fids) >= 1
        orig_search = rt.storage.relational.search_graph_embeddings

        async def _force_fact_hit(model_id: str, target_type: str, *a: Any, **k: Any) -> list[tuple[str, float]]:
            return [(clue_fids[0], 0.92)] if target_type == "FACT" else []

        rt.storage.relational.search_graph_embeddings = _force_fact_hit  # type: ignore[method-assign]
        probe_bundle = RawRecallBundle()
        probe_plan = QueryPlan(
            trace_id="tr_b02_vec",
            endpoint="/v1/query/evidence:retrieve",
            query_mode="SINGLE_HOP_FACT",
            rewritten_query=secret_title,
            security_predicate=SecurityFilterPredicate("ORG_B", frozenset({"ROLE_ANALYST"})),
        )
        await rt.retrieval.mod_3b.channel_a.locate_seeds_vector(probe_plan, [0.1] * 1024, probe_bundle)
        assert probe_bundle.facts == {}
        assert probe_bundle.seed_candidates == {}
        rt.storage.relational.search_graph_embeddings = orig_search  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_b03_cross_doc_reference_isolates_other_org_strict_isolated_policy() -> None:
    """Scenario (3) / Fix #3: External public doc mentioning ORG_A's STRICT_ISOLATED doc_no cannot bind its PolicyDoc/Clause."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    sec_doc_bytes = "第一章 绝密细则\n\n第一条 内部底线参数。\n".encode()
    pub_doc_bytes = "第一章 公开指引\n\n第一条 参照《内部绝密风控细则》（密发〔2026〕99号）第一条执行。\n".encode()
    u1 = await rt.storage.objects.put_object("kb-raw-docs", "raw/b03_sec.md", sec_doc_bytes)
    u2 = await rt.storage.objects.put_object("kb-raw-docs", "raw/b03_pub.md", pub_doc_bytes)

    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b03-sec"),
            json={
                "doc_id": "doc_b03_sec",
                "doc_title": "内部绝密风控细则",
                "masked_doc_title": "内部归档制度",
                "doc_no": "密发〔2026〕99号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_SECRET_AUDIT"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u1,
                "content_sha256": hashlib.sha256(sec_doc_bytes).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST,ROLE_KG_GOVERNOR", idem="b03-pub"),
            json={
                "doc_id": "doc_b03_pub",
                "doc_title": "公开通用业务指引",
                "masked_doc_title": "公开指引",
                "doc_no": "公发〔2026〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": u2,
                "content_sha256": hashlib.sha256(pub_doc_bytes).hexdigest(),
            },
        )

    sec_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_b03_sec")
    async with rt.storage.relational.transaction() as tx:
        sec_facts = await tx.list_facts_for_entity(sec_pol_eid)
    # ORG_B's public document must NEVER attach a REFERS_TO / SUPPLEMENTS edge onto ORG_A's STRICT_ISOLATED PolicyDoc!
    assert all("ORG_B" not in f.owner_org_codes for f in sec_facts)


@pytest.mark.asyncio
async def test_b04_content_uri_rejects_local_file_path_traversal_and_http_ssrf() -> None:
    """Scenario (4) / Fix #4: Reject local paths, file://, http(s):// SSRF, wrong buckets, and .. traversal."""
    for bad_uri in (
        "/etc/passwd",
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data/",
        "https://evil.example.com/doc.pdf",
        "s3://evil-bucket/doc.md",
        "s3://kb-raw-docs/../secret.md",
    ):
        with pytest.raises(ValueError):
            parse_and_validate_s3_uri(bad_uri, allowed_buckets=("kb-raw-docs",))

    mem_obj = InMemoryObjectStore()
    minio_obj = MinioHttpObjectStore("http://localhost:9000")
    try:
        for bad_uri in ("/etc/passwd", "http://127.0.0.1:8080/secret", "s3://other/x.md"):
            with pytest.raises(ValueError):
                await mem_obj.get_uri_bytes(bad_uri)
            with pytest.raises(ValueError):
                await minio_obj.get_uri_bytes(bad_uri)
    finally:
        await minio_obj.close()

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b04-ssrf"),
            json={
                "doc_id": "doc_b04_bad",
                "doc_title": "测试文档",
                "masked_doc_title": "测试",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": "http://169.254.169.254/latest/meta-data",
                "content_sha256": "a" * 64,
            },
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "INVALID_ARGUMENT"


@pytest.mark.asyncio
async def test_b05_entities_resolve_empty_co_orgs_blocks_bare_person_and_isolated_1hop_oracle() -> None:
    """Scenario (5) / Fix #7: Bare Person name with empty co_orgs or STRICT_ISOLATED co_org edge stays UNRESOLVED."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b05-seed"),
            json={
                "batch_source": "CORE_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_p_lone", "entity_type": "Person", "canonical_name": "陈孤名", "cert_no": "31010419850618291X"},
                    {"entity_id": "ent_c_sec", "entity_type": "Company", "canonical_name": "秘影投资有限公司", "cert_no": "913100001234564821"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_p_lone",
                        "obj_entity_id": "ent_c_sec",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2025-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    }
                ],
            },
        )
        # 1. Empty co_occurring_org_entity_ids=[] must NOT resolve single VERIFIED Person or leak cert_no_masked!
        r_empty = await client.post(
            "/v1/query/entities:resolve",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"items": [{"mention_key": "m_empty", "entity_type": "Person", "name": "陈孤名"}]},
        )
        assert r_empty.status_code == 200
        assert r_empty.json()["results"][0]["match_type"] == "UNRESOLVED"
        assert r_empty.json()["results"][0]["canonical_entity"] is None

        # 2. Passing `ent_c_sec` connected ONLY via ORG_A's STRICT_ISOLATED edge must NOT resolve for ORG_B!
        r_iso = await client.post(
            "/v1/query/entities:resolve",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={
                "items": [
                    {
                        "mention_key": "m_iso",
                        "entity_type": "Person",
                        "name": "陈孤名",
                        "co_occurring_org_entity_ids": ["ent_c_sec"],
                    }
                ]
            },
        )
        assert r_iso.json()["results"][0]["match_type"] == "UNRESOLVED"


@pytest.mark.asyncio
async def test_b06_review_approval_bare_person_requires_visible_co_org_match() -> None:
    """Scenario (6) / Fix #7: Manual review approval of bare Person without co-org match creates PROVISIONAL instead of merging into homonym."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b06-seed"),
            json={
                "batch_source": "CORE_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_lin_ver", "entity_type": "Person", "canonical_name": "林重名", "cert_no": "31010419780512291X"},
                    {"entity_id": "ent_org_1", "entity_type": "Company", "canonical_name": "甲辰实业有限公司", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_org_2", "entity_type": "Company", "canonical_name": "乙巳贸易有限公司", "cert_no": "913101009876548832"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_lin_ver",
                        "obj_entity_id": "ent_org_1",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2024-01-01",
                    }
                ],
            },
        )
        from kanonrag.core.domain.models import DocumentRecord
        from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import TxOpCounter
        from kanonrag.ingestion.mod_1a_tx_writer.governance import execute_review_decision_in_tx

        now = datetime.now(UTC)
        rules = await rt.storage.relational.list_active_ontology_rules()
        async with rt.storage.relational.transaction() as tx:
            await tx.upsert_document(
                DocumentRecord(
                    doc_id="doc_b06",
                    doc_title="重名核查报告",
                    masked_doc_title="核查报告",
                    doc_no=None,
                    doc_category="REPORT",
                    provenance_type="REPORT_ORIGINAL",
                    visibility_tier="PUBLIC_FULL",
                    org_code="ORG_A",
                    acl_roles=["ROLE_ANALYST"],
                    ocr_confidence=1.0,
                    ingest_status="INDEXED",
                    publish_date=date(2026, 1, 1),
                    valid_from=date(2026, 1, 1),
                    valid_to=None,
                    content_uri="s3://kb-raw-docs/raw/b06.md",
                    content_sha256="f" * 64,
                    ingested_at=now,
                    invalidated_at=None,
                )
            )
            rev_item = await tx.enqueue_review(
                doc_id="doc_b06",
                chunk_id=None,
                candidate_json={
                    "subj_name": "林重名",
                    "subj_type": "Person",
                    "obj_name": "乙巳贸易有限公司",
                    "obj_type": "Company",
                    "rel_type": "HOLDS_SHARE",
                    "valid_from": "2026-01-01",
                },
                nli_score=0.72,
                trigger_reason="NLI_GRAY_ZONE",
            )
        async with rt.storage.relational.transaction() as tx:
            st = await execute_review_decision_in_tx(
                tx,
                TxOpCounter(),
                review_id=rev_item.review_id,
                approve=True,
                ontology_rules=rules,
                tx_now=now,
                cert_hmac_key=rt.settings.cert_hmac_key,
                cert_aes_key=rt.settings.cert_aes_key,
            )
            assert st.value == "APPROVED"
            org2_facts = await tx.list_facts_for_entity("ent_org_2")
        assert len(org2_facts) == 1
        assert org2_facts[0].subj_entity_id != "ent_lin_ver"
        assert org2_facts[0].subj_entity_id.startswith("ent_prov_")


@pytest.mark.asyncio
async def test_b07_governance_override_token_enforces_expiry_request_sha256_and_anti_replay() -> None:
    """Scenario (7) / Fix #22: Override token requires exp + request_sha256 + single-use nonce."""
    cfg = KanonSettings(runtime_mode="standalone", write_breaker_coldstart_max_edges=1)
    rt = KanonRuntime(settings=cfg)
    app = create_app(runtime=rt)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b07-init"),
            json={
                "batch_source": "SRC_B07",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_p1", "entity_type": "Person", "canonical_name": "张一"},
                    {"entity_id": "ent_p2", "entity_type": "Person", "canonical_name": "李二"},
                    {"entity_id": "ent_p3", "entity_type": "Person", "canonical_name": "王三"},
                    {"entity_id": "ent_p4", "entity_type": "Person", "canonical_name": "赵四"},
                    {"entity_id": "ent_c1", "entity_type": "Company", "canonical_name": "公司甲"},
                    {"entity_id": "ent_c2", "entity_type": "Company", "canonical_name": "公司乙"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_p1", "obj_entity_id": "ent_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2024-01-01"},
                    {"subj_entity_id": "ent_p2", "obj_entity_id": "ent_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2024-01-01"},
                ],
            },
        )
        batch_a = {
            "batch_source": "SRC_B07",
            "source_channel": "STRUCTURED_SYNC",
            "default_authority_rank": 100,
            "entities": [],
            "facts": [
                {"subj_entity_id": "ent_p3", "obj_entity_id": "ent_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2025-01-01"},
                {"subj_entity_id": "ent_p4", "obj_entity_id": "ent_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2025-01-01"},
            ],
        }
        req_sha_a = compute_request_sha256(batch_a)

        # 1. Expired token -> 422 CIRCUIT_BREAKER_TRIPPED
        expired_tok = sign_governance_override_token(
            "SRC_B07", cfg.governance_override_secret, request_sha256=req_sha_a, expires_at_sec=int(time.time()) - 20
        )
        r_exp = await client.post("/v1/ingestion/facts:batch", headers=_headers("ORG_A", idem="b07-exp", override_token=expired_tok), json=batch_a)
        assert r_exp.status_code == 422

        # 2. Mismatched request_sha256 -> 422 CIRCUIT_BREAKER_TRIPPED
        wrong_sha_tok = sign_governance_override_token(
            "SRC_B07", cfg.governance_override_secret, request_sha256="0" * 64
        )
        r_wrong = await client.post("/v1/ingestion/facts:batch", headers=_headers("ORG_A", idem="b07-wrong", override_token=wrong_sha_tok), json=batch_a)
        assert r_wrong.status_code == 422

        # 3. Valid token succeeds once
        valid_tok = sign_governance_override_token(
            "SRC_B07", cfg.governance_override_secret, request_sha256=req_sha_a, nonce="nonce_b07_once"
        )
        r_ok = await client.post("/v1/ingestion/facts:batch", headers=_headers("ORG_A", idem="b07-ok", override_token=valid_tok), json=batch_a)
        assert r_ok.status_code == 200

        # 4. Replaying the exact same consumed token is rejected by single-use nonce guard -> raises CIRCUIT_BREAKER_TRIPPED!
        from kanonrag.core.domain.errors import KanonError

        with pytest.raises(KanonError) as exc_replay:
            await rt.mod_1a._breaker.check_before_commit(
                batch_source="SRC_B07",
                estimated_delta_edges=2,
                override_token=valid_tok,
                request_sha256=req_sha_a,
            )
        assert exc_replay.value.http_status == 422


def test_b08_gw_read_strips_cert_aes_key_and_production_forbids_default_weak_keys() -> None:
    """Scenario (8) / Fix #23: GW-READ wipes AES decryption key; production mode rejects hardcoded defaults."""
    read_cfg = KanonSettings(runtime_mode="standalone", gateway_role="read")
    assert read_cfg.kms_cert_aes_key_hex == ""
    with pytest.raises(PermissionError):
        _ = read_cfg.cert_aes_key

    with pytest.raises(ValidationError):
        KanonSettings(runtime_mode="production")

    prod_read_cfg = KanonSettings(
        runtime_mode="production",
        gateway_role="read",
        kms_cert_hmac_key_hex="11" * 32,
        governance_override_secret="custom-prod-secret-xyz",
    )
    assert prod_read_cfg.kms_cert_aes_key_hex == ""


def test_b09_audit_log_scrubs_spaced_hyphenated_and_fullwidth_cert_numbers() -> None:
    """Scenario (9) / Fix #31: Scrub ID cards & USCCs containing spaces, hyphens, or full-width characters."""
    raw = (
        "核查身份证 310104 19850618 291X、连字符信用代码 913100-00123456-4821 "
        "以及全角 ３１０１０４１９８５０６１８２９１Ｘ 的关联方"
    )
    scrubbed = scrub_sensitive_text(raw)
    assert "19850618" not in scrubbed
    assert "00123456" not in scrubbed
    assert "１９８５０６１８" not in scrubbed

    sanitized = sanitize_audit_request_payload(
        {
            "query": raw,
            "items": [{"mention_key": "m1", "cert_no": "310104-19850618-291X"}],
        }
    )
    assert "19850618" not in str(sanitized)

    # Preceding 8-char tokens / ISO dates must NEVER steal the prefix of a spaced/hyphenated ID card!
    tricky_alpha = scrub_sensitive_text("员工工号 EMPABCDE 3101041985 0618291X 的授信审批")
    assert "EMPABCDE" in tricky_alpha
    assert "1985" not in tricky_alpha and "0618291X" not in tricky_alpha
    assert "310104********291X" in tricky_alpha

    tricky_alnum = scrub_sensitive_text("编号 AB123456 3101041985 0618291X 的授信审批")
    assert "AB123456" in tricky_alnum
    assert "1985" not in tricky_alnum and "0618291X" not in tricky_alnum
    assert "310104********291X" in tricky_alnum

    tricky_date = scrub_sensitive_text("日期 2026-12-04 1101011990-0307-123X 核查")
    assert "2026-12-04" in tricky_date
    assert "1990" not in tricky_date and "0307" not in tricky_date
    assert "110101********123X" in tricky_date

    tricky_num_date = scrub_sensitive_text("单号 20260101 1101011990 0307123X 核查")
    assert "20260101" in tricky_num_date
    assert "1990" not in tricky_num_date and "0307123X" not in tricky_num_date
    assert "110101********123X" in tricky_num_date


@pytest.mark.asyncio
async def test_b10_masked_doc_title_rejects_sensitive_entity_names_doc_no_and_high_overlap() -> None:
    """Scenario (10) / Fix #32: CROSS_ORG_CLUE masked_doc_title rejects sensitive_entity_names, doc_no, company stem, or high overlap."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    base_doc = {
        "doc_id": "doc_b10",
        "doc_title": "关于海天重工专项授信风险核查报告",
        "doc_no": "沪核〔2026〕12号",
        "doc_category": "REPORT",
        "provenance_type": "REPORT_ORIGINAL",
        "visibility_tier": "CROSS_ORG_CLUE",
        "org_code": "ORG_A",
        "acl_roles": ["ROLE_ANALYST"],
        "publish_date": "2026-01-01",
        "valid_from": "2026-01-01",
        "content_uri": "s3://kb-raw-docs/raw/b10.md",
        "content_sha256": "b" * 64,
        "sensitive_entity_names": ["海天重工"],
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        for idx, bad_masked in enumerate(
            [
                "海天重工风险线索",  # contains explicit sensitive_entity_names
                "星辰科技有限公司担保线索",  # contains raw company entity suffix
                "线索-沪核〔2026〕12号",  # contains raw doc_no
                "关于海天重工专项授信风险线索",  # >55% overlap / 4-gram substring of doc_title
            ]
        ):
            r = await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", idem=f"b10-bad-{idx}"),
                json={**base_doc, "masked_doc_title": bad_masked},
            )
            assert r.status_code == 400, f"Expected 400 for {bad_masked!r}, got {r.status_code}"


# ==============================================================================
# Group 2: Gateway Contracts & SPI Fault Tolerance — Scenarios (11) ~ (16)
# ==============================================================================


@pytest.mark.asyncio
async def test_b11_json_nan_and_infinity_rejected_with_400_invalid_argument() -> None:
    """Scenario (11) / Fix #9: JSON NaN / Infinity / -Infinity rejected with HTTP 400 instead of 500."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        for raw_json in (
            b'{"query": "test", "top_k_chunks": NaN}',
            b'{"batch_source":"S","source_channel":"STRUCTURED_SYNC","default_authority_rank":100,"entities":[],"facts":[{"subj_entity_id":"a","obj_entity_id":"b","rel_type":"GUARANTEES","valid_from":"2025-01-01","confidence":Infinity}]}',
        ):
            ep = "/v1/query/evidence:retrieve" if b"query" in raw_json else "/v1/ingestion/facts:batch"
            r = await client.post(
                ep,
                headers={**_headers("ORG_A", idem="b11-nan"), "Content-Type": "application/json"},
                content=raw_json,
            )
            assert r.status_code == 400
            assert r.json()["error"]["code"] == "INVALID_ARGUMENT"


@pytest.mark.asyncio
async def test_b12_policy_or_clause_without_entity_id_in_facts_batch_returns_400() -> None:
    """Scenario (12) / Fix #9: PolicyDoc/Clause without entity_id returns HTTP 400 instead of ValueError 500."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        for etype in ("PolicyDoc", "Clause"):
            r = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", idem=f"b12-{etype}"),
                json={
                    "batch_source": "SRC",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [{"entity_type": etype, "canonical_name": "无主键制度实体"}],
                    "facts": [],
                },
            )
            assert r.status_code == 400
            assert r.json()["error"]["code"] == "INVALID_ARGUMENT"


@pytest.mark.asyncio
async def test_b13_missing_s3_object_marks_exception_pending_without_crashing_gateway_or_worker() -> None:
    """Scenario (13) / Fix #9: Missing S3 object isolates error, marks doc EXCEPTION_PENDING, and keeps background worker alive."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b13-missing"),
            json={
                "doc_id": "doc_b13_missing",
                "doc_title": "缺失对象文档",
                "masked_doc_title": "缺失对象线索",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": "s3://kb-raw-docs/raw/does_not_exist.md",
                "content_sha256": "c" * 64,
            },
        )
        assert r.status_code == 202

    dmap = await rt.storage.relational.get_documents_map(["doc_b13_missing"])
    assert dmap["doc_b13_missing"].ingest_status == "EXCEPTION_PENDING"

    # Also verify run_background_workers survives unexpected task errors cleanly
    stop_evt = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop_evt.set()

    stopper = asyncio.create_task(_stop_soon())
    await rt.run_background_workers(stop_evt)
    await stopper


@pytest.mark.asyncio
async def test_b14_mod_1b_sha256_mismatch_blocks_ingestion_as_exception_pending() -> None:
    """Scenario (14) / Fix #10: Downloaded bytes SHA-256 mismatch raises CONTENT_SHA256_MISMATCH -> EXCEPTION_PENDING."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    actual_bytes = "第一章 真实内容\n\n第一条 内容被篡改。\n".encode()
    uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b14_tampered.md", actual_bytes)
    wrong_sha = "d" * 64

    with pytest.raises(LayoutQualityGateError, match="CONTENT_SHA256_MISMATCH"):
        await DocumentParserAdapter(KanonSettings(), rt.storage.objects).parse_document_uri(
            uri, expected_sha256=wrong_sha
        )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b14-tampered"),
            json={
                "doc_id": "doc_b14_tampered",
                "doc_title": "哈希篡改文档",
                "masked_doc_title": "篡改线索",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": uri,
                "content_sha256": wrong_sha,
            },
        )
        assert r.status_code == 202

    dmap = await rt.storage.relational.get_documents_map(["doc_b14_tampered"])
    assert dmap["doc_b14_tampered"].ingest_status == "EXCEPTION_PENDING"
    async with rt.storage.relational.transaction() as tx:
        assert await tx.list_chunks_by_doc("doc_b14_tampered") == []


@pytest.mark.asyncio
async def test_b15_model_spi_rejects_null_nan_scores_and_mismatched_model_id() -> None:
    """Scenario (15) / Fix #12: ModelSPIClient intercepts mismatched model_id, null/NaN embeddings, rerank & NLI scores."""
    cfg = KanonSettings(
        runtime_mode="production",
        kms_cert_hmac_key_hex="11" * 32,
        kms_cert_aes_key_hex="22" * 32,
        governance_override_secret="prod-custom-governance-secret-b15-strong",
    )

    from kanonrag.adapters.model_spi.pools import DualModelConnectionPools

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/embeddings"):
            # Return wrong model_id or null component
            return httpx.Response(200, json={"model_id": "wrong-emb-model", "dimensions": 1024, "embeddings": [[0.1] * 1024]})
        if path.endswith("/rerank"):
            return httpx.Response(200, json={"results": [{"id": "c1", "relevance_score": None}]})
        if path.endswith("/nli-score"):
            return httpx.Response(200, json={"scores": [{"pair_id": "p1", "entailment_score": None}]})
        return httpx.Response(500)

    pools = DualModelConnectionPools("http://spi", transport=httpx.MockTransport(_mock_handler))
    spi = ModelSPIClient(cfg, pools=pools)
    try:
        now_ms = int(time.time() * 1000)
        ctx = ReadRequestContext("tr_b15", "/v1/query/evidence:retrieve", "u1", "ORG_A", ["R"], now_ms, now_ms + 2000)
        q_vec = await spi.embed_query_online("测试", "emb-zh-v1", ctx)
        assert q_vec is None
        assert "EMBEDDING_RECALL_SKIPPED" in ctx.degraded_operators

        rr = await spi.rerank_online("测试", [{"id": "c1", "text": "t"}], 5, ctx)
        assert rr is None
        assert "RERANK" in ctx.degraded_operators

        with pytest.raises((UpstreamModelUnavailableError, ValueError)):
            await spi.embed_passages_offline(["文本"], "emb-zh-v1")
        with pytest.raises((UpstreamModelUnavailableError, ValueError)):
            await spi.nli_score_offline([{"pair_id": "p1", "premise": "a", "hypothesis": "b"}])
    finally:
        await pools.close()


@pytest.mark.asyncio
async def test_b16_dynamic_extract_schema_stage3_concurrency_and_company_dict_tokenizer() -> None:
    """Scenario (16) / Fix #33: Dynamic Table-1 extraction JSON schema, Stage-3 semaphore, and dynamic company dictionary."""
    custom_rule = OntologySchemaRule(
        ontology_version="v1.1",
        rel_type="CONTROLS_TRUST",
        allowed_subj_types=["Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="NONE",
        ppr_edge_weight=1.1,
        extract_json_schema={"type": "object", "properties": {"trust_code": {"type": "string"}}},
        nli_hypothesis_tpl="{subj_name}控制{obj_name}信托。",
        is_active=True,
    )
    dyn_schema = build_dynamic_extraction_schema({"CONTROLS_TRUST": custom_rule})
    rel_enum = dyn_schema["properties"]["extractions"]["items"]["properties"]["rel_type"]["enum"]
    assert rel_enum == ["CONTROLS_TRUST"]

    tokens = tokenize_for_tsv(
        "关于前海星云跨境供应链有限公司及星云供应链的核查",
        extra_dict_terms=["前海星云跨境供应链有限公司", "星云供应链"],
    )
    assert "前海星云跨境供应链有限公司" in tokens
    assert "星云供应链" in tokens

    # Verify Stage-3 concurrent extraction obeys Semaphore(16) and passes dynamic ontology_rules
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    rt.auto_sync_in_standalone = False
    inflight = 0
    peak_inflight = 0
    saw_rules = False
    orig_ext = rt.spi_client.extract_offline

    async def _spy_extract(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal inflight, peak_inflight, saw_rules
        if len(args) >= 3 and args[2]:
            saw_rules = True
        inflight += 1
        peak_inflight = max(peak_inflight, inflight)
        try:
            await asyncio.sleep(0.01)
            return await orig_ext(*args, **kwargs)
        finally:
            inflight -= 1

    rt.spi_client.extract_offline = _spy_extract  # type: ignore[method-assign]
    clauses_md = ("第一章 并发测试\n\n" + "\n\n".join(f"第{i}条 合规条款内容测试。" for i in range(1, 22))).encode()
    c_sha = hashlib.sha256(clauses_md).hexdigest()
    c_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b16_conc.md", clauses_md)
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b16-conc-doc"),
            json={
                "doc_id": "doc_b16_conc",
                "doc_title": "并发抽取制度",
                "masked_doc_title": "制度",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": c_uri,
                "content_sha256": c_sha,
            },
        )
    await rt.mod_1b.drain_queue_once()
    assert saw_rules is True
    assert 2 <= peak_inflight <= 16


# ==============================================================================
# Group 3: Bi-Temporal, Co-Evidence, Merge & Doc Re-Upload — Scenarios (17) ~ (27)
# ==============================================================================


@pytest.mark.asyncio
async def test_b17_postgres_upsert_chunk_updates_all_9_content_and_structure_columns_on_conflict() -> None:
    """Scenario (17) / Fix #5: PostgresTxSession.upsert_chunk updates all 9 text/structure columns on conflict."""
    captured_sqls: list[str] = []

    class _RecConn:
        async def execute(self, sql: str, *args: Any) -> str:
            captured_sqls.append(sql)
            return "INSERT 0 1"

    tx = PostgresTxSession(_RecConn(), cdc_mode="pg_logical")  # type: ignore[arg-type]
    await tx.upsert_chunk(
        ChunkRecord(
            chunk_id="chk_1",
            doc_id="doc_1",
            parent_chunk_id="chk_parent",
            prev_chunk_id="chk_prev",
            chunk_type="CLAUSE_BODY",
            page_no=2,
            section_path="第一章 > 第二条",
            raw_text="新正文",
            contextualized_text="新上下文正文",
            table_coord_meta={"row": 1},
            tsv_tokens=["新正文"],
            doc_category="POLICY",
            org_code="ORG_A",
            visibility_tier="PUBLIC_FULL",
            acl_roles=["ROLE_ANALYST"],
            is_active=True,
            valid_from=date(2026, 1, 1),
            valid_to=None,
            ver_tli=1,
            ver_lsn="0/10",
            ver_seq=1,
        )
    )
    conflict_clause = captured_sqls[0].split("DO UPDATE SET", 1)[1]
    for col in (
        "parent_chunk_id",
        "prev_chunk_id",
        "chunk_type",
        "page_no",
        "section_path",
        "raw_text",
        "contextualized_text",
        "table_coord_meta",
        "tsv_tokens",
    ):
        assert f"{col} = EXCLUDED.{col}" in conflict_clause


@pytest.mark.asyncio
async def test_b18_coevidenced_structured_fact_survives_doc_supersede_and_restores_strict_tier() -> None:
    """Scenario (18) / Fix #6: STRUCTURED_SYNC fact co-evidenced by PUBLIC_FULL doc stays active on doc supersede and reverts to STRICT_ISOLATED."""
    ddl_sql = Path("/Users/ricky/Desktop/日常/KanonRAG/src/kanonrag/storage/ddl/postgres_schema.sql").read_text(encoding="utf-8")
    spec_012 = Path("/Users/ricky/Desktop/日常/graphrag-architecture-design/specs/12-子系统四_多引擎数据存储层物理规格说明书.md").read_text(encoding="utf-8")
    docs_md = Path("/Users/ricky/Desktop/日常/KanonRAG/docs/storage-and-deployment.md").read_text(encoding="utf-8")
    for col in ("base_visibility_tier", "base_owner_org_codes", "base_acl_roles", "has_structured_support", "chunk_evidence_map"):
        assert col in ddl_sql
        assert col in spec_012
        assert col in docs_md

    row = {
        "fact_id": "fct_b18",
        "subj_entity_id": "ent_1",
        "obj_entity_id": "ent_2",
        "rel_type": "GUARANTEES",
        "rel_sub_type": "",
        "external_biz_key": "K1",
        "exclusivity_mode": "NONE",
        "rel_props": {},
        "source_channel": "STRUCTURED_SYNC",
        "has_structured_support": True,
        "source_chunk_ids": [],
        "chunk_evidence_map": {},
        "verbatim_quote": None,
        "table_cell_ref": None,
        "authority_rank": 100,
        "confidence": 1.0,
        "report_publish_date": None,
        "effective_visibility_tier": "STRICT_ISOLATED",
        "owner_org_codes": ["ORG_A"],
        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
        "base_visibility_tier": "STRICT_ISOLATED",
        "base_owner_org_codes": ["ORG_A"],
        "base_acl_roles": ["ROLE_SECRET_AUDIT"],
        "is_masked": False,
        "mask_reason": None,
        "valid_from": date(2025, 1, 1),
        "valid_to": None,
        "ver_tli": 1,
        "ver_lsn": "0/10",
        "ver_seq": 1,
        "ingested_at": datetime.now(UTC),
        "invalidated_at": None,
    }
    parsed = _row_to_fact(row)  # type: ignore[arg-type]
    assert parsed.has_structured_support is True
    assert parsed.base_visibility_tier == "STRICT_ISOLATED"

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    pub_md = "第一章 公告\n\n第一条 盛世集团担任瀚海贸易的法定代表人关联。\n".encode()
    new_md = "第一章 新版公告\n\n第一条 无上述事项。\n".encode()
    u_old = await rt.storage.objects.put_object("kb-raw-docs", "raw/b18_old.md", pub_md)
    u_new = await rt.storage.objects.put_object("kb-raw-docs", "raw/b18_new.md", new_md)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # 1. Seed STRICT_ISOLATED STRUCTURED_SYNC fact
        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b18-seed"),
            json={
                "batch_source": "CORE_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b18_p", "entity_type": "Person", "canonical_name": "沈正刚", "cert_no": "31010419800101291X"},
                    {"entity_id": "ent_b18_c", "entity_type": "Company", "canonical_name": "盛世控股有限公司", "cert_no": "913100001234564821"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_b18_p",
                        "obj_entity_id": "ent_b18_c",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2025-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    }
                ],
            },
        )
        assert r_seed.status_code == 200

        # 2. Ingest PUBLIC_FULL doc & co-evidence the same fact via DOC_EXTRACT
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", idem="b18-pub-old"),
            json={
                "doc_id": "doc_b18_old",
                "doc_title": "公开年报披露",
                "masked_doc_title": "年报",
                "doc_category": "REPORT",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2025-06-01",
                "valid_from": "2025-01-01",
                "content_uri": u_old,
                "content_sha256": hashlib.sha256(pub_md).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", idem="b18-pub-new"),
            json={
                "doc_id": "doc_b18_new",
                "doc_title": "更正后年报",
                "masked_doc_title": "更正年报",
                "doc_category": "REPORT",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_new,
                "content_sha256": hashlib.sha256(new_md).hexdigest(),
            },
        )
        async with rt.storage.relational.transaction() as tx:
            old_chunks = await tx.list_chunks_by_doc("doc_b18_old", active_only=True)
        pub_cid = next(c.chunk_id for c in old_chunks if c.chunk_type != "DIRECTORY_NODE")

        from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
        from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_b18_old",
                facts=[
                    CandidateFactInput(
                        subj_entity_id="ent_b18_p",
                        obj_entity_id="ent_b18_c",
                        rel_type="LEGAL_REP_OF",
                        rel_sub_type="",
                        external_biz_key="",
                        rel_props={},
                        source_channel="DOC_EXTRACT",
                        source_chunk_ids=[pub_cid],
                        verbatim_quote="沈正刚担任盛世控股有限公司法定代表人",
                        table_cell_ref=None,
                        authority_rank=60,
                        confidence=0.95,
                        valid_from=date(2025, 1, 1),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                    )
                ],
            )
        )
        # While doc_b18_old is active, effective tier is upgraded to PUBLIC_FULL
        async with rt.storage.relational.transaction() as tx:
            active_before = [f for f in await tx.list_facts_for_entity("ent_b18_c") if f.rel_type == "LEGAL_REP_OF"]
        assert active_before[0].effective_visibility_tier == "PUBLIC_FULL"
        assert active_before[0].has_structured_support is True

        # 3. Supersede doc_b18_old -> core ledger fact MUST stay active AND revert to STRICT_ISOLATED!
        r_sup = await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_B", idem="b18-sup"),
            json={
                "old_doc_id": "doc_b18_old",
                "new_doc_id": "doc_b18_new",
                "effective_end_date": "2026-01-01",
                "operator_id": "op_b18",
                "reason": "annual_replace",
            },
        )
        assert r_sup.status_code == 200
        async with rt.storage.relational.transaction() as tx:
            active_after = [f for f in await tx.list_facts_for_entity("ent_b18_c") if f.rel_type == "LEGAL_REP_OF"]
        assert active_after[0].valid_to is None
        assert active_after[0].effective_visibility_tier == "STRICT_ISOLATED"


@pytest.mark.asyncio
async def test_b19_exclusive_s0_update_preserves_public_base_visibility_without_downgrade() -> None:
    """Scenario (19) / Fix #14: Exclusive S-0 update from STRICT_ISOLATED batch never downgrades existing PUBLIC_FULL fact."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_HQ", idem="b19-pub"),
            json={
                "batch_source": "REG_PUBLIC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b19_p", "entity_type": "Person", "canonical_name": "韩立"},
                    {"entity_id": "ent_b19_c", "entity_type": "Company", "canonical_name": "天南制造有限公司"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_b19_p",
                        "obj_entity_id": "ent_b19_c",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2025-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_HQ"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        # Re-push same exclusive fact with STRICT_ISOLATED -> S-0 must preserve PUBLIC_FULL!
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b19-sec-s0"),
            json={
                "batch_source": "INTERNAL_NOTE",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_b19_p",
                        "obj_entity_id": "ent_b19_c",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2025-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    }
                ],
            },
        )
    async with rt.storage.relational.transaction() as tx:
        facts = await tx.list_facts_for_entity("ent_b19_c")
    assert facts[0].base_visibility_tier == "PUBLIC_FULL"
    assert facts[0].effective_visibility_tier == "PUBLIC_FULL"

    # Also verify empty `base_owner_org_codes=[]` & `base_acl_roles=[]` on PUBLIC_FULL are NEVER polluted
    # by falsy-list `or` fallback when co-evidenced by STRICT_ISOLATED chunk + MANUAL_REVIEW S-0 update!
    sec_md19 = "第一章 底稿\n\n第一条 内容。\n".encode()
    sec_uri19 = await rt.storage.objects.put_object("kb-raw-docs", "raw/b19_sec.md", sec_md19)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client2:
        await client2.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_HQ", idem="b19-empty-base"),
            json={
                "batch_source": "REG_PUBLIC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b19_p2", "entity_type": "Person", "canonical_name": "南宫婉"},
                    {"entity_id": "ent_b19_c2", "entity_type": "Company", "canonical_name": "掩月实业有限公司"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_b19_p2",
                        "obj_entity_id": "ent_b19_c2",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2025-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": [],
                        "effective_acl_roles": [],
                    }
                ],
            },
        )
        await client2.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b19-sec-doc"),
            json={
                "doc_id": "doc_b19_sec",
                "doc_title": "内部底稿",
                "masked_doc_title": "底稿",
                "doc_category": "AUDIT",
                "provenance_type": "AUDIT_ARCHIVE",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_SECRET_AUDIT"],
                "publish_date": "2025-02-01",
                "valid_from": "2025-01-01",
                "content_uri": sec_uri19,
                "content_sha256": hashlib.sha256(sec_md19).hexdigest(),
            },
        )
    async with rt.storage.relational.transaction() as tx:
        cid19 = next(
            c.chunk_id
            for c in await tx.list_chunks_by_doc("doc_b19_sec")
            if c.chunk_type != "DIRECTORY_NODE"
        )
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

    await rt.mod_1a.commit_internal_ingestion_batch(
        InternalIngestionCommitBatch(
            doc_id="doc_b19_sec",
            facts=[
                CandidateFactInput(
                    subj_entity_id="ent_b19_p2",
                    obj_entity_id="ent_b19_c2",
                    rel_type="LEGAL_REP_OF",
                    rel_sub_type="",
                    external_biz_key="",
                    rel_props={},
                    source_channel="DOC_EXTRACT",
                    source_chunk_ids=[cid19],
                    verbatim_quote="q",
                    table_cell_ref=None,
                    authority_rank=60,
                    confidence=0.9,
                    valid_from=date(2025, 1, 1),
                    base_visibility_tier="STRICT_ISOLATED",
                    base_owner_org_codes=["ORG_A"],
                    base_acl_roles=["ROLE_SECRET_AUDIT"],
                ),
                CandidateFactInput(
                    subj_entity_id="ent_b19_p2",
                    obj_entity_id="ent_b19_c2",
                    rel_type="LEGAL_REP_OF",
                    rel_sub_type="",
                    external_biz_key="",
                    rel_props={"note": "rev"},
                    source_channel="MANUAL_REVIEW",
                    source_chunk_ids=[cid19],
                    verbatim_quote="q",
                    table_cell_ref=None,
                    authority_rank=100,
                    confidence=1.0,
                    valid_from=date(2025, 1, 1),
                    base_visibility_tier="STRICT_ISOLATED",
                    base_owner_org_codes=["ORG_A"],
                    base_acl_roles=["ROLE_SECRET_AUDIT"],
                ),
            ],
        )
    )
    async with rt.storage.relational.transaction() as tx:
        facts2 = await tx.list_facts_for_entity("ent_b19_c2")
    assert facts2[0].base_visibility_tier == "PUBLIC_FULL"
    assert facts2[0].base_owner_org_codes == []
    assert facts2[0].base_acl_roles == []


@pytest.mark.asyncio
async def test_b20_circuit_breaker_ignores_s0_idempotent_repush_and_s1_suppressed_low_rank_facts() -> None:
    """Scenario (20) / Fix #8: Zero-change S-0 repush & S-1 suppressed low-rank records do NOT trip circuit breaker."""
    cfg = KanonSettings(runtime_mode="standalone", ingest_circuit_breaker_coldstart_max_edges=1)
    rt = KanonRuntime(settings=cfg)
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b20-seed"),
            json={
                "batch_source": "CB_B20",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b20_p1", "entity_type": "Person", "canonical_name": "甲"},
                    {"entity_id": "ent_b20_p2", "entity_type": "Person", "canonical_name": "乙"},
                    {"entity_id": "ent_b20_p3", "entity_type": "Person", "canonical_name": "丙"},
                    {"entity_id": "ent_b20_c1", "entity_type": "Company", "canonical_name": "公司一"},
                    {"entity_id": "ent_b20_c2", "entity_type": "Company", "canonical_name": "公司二"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_b20_p1", "obj_entity_id": "ent_b20_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2024-01-01"},
                    {"subj_entity_id": "ent_b20_p2", "obj_entity_id": "ent_b20_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2024-01-01"},
                ],
            },
        )
        # Re-push S-0 identical facts + S-1 lower-authority (rank=40 < 100) facts: must NOT trip coldstart cap 1!
        r_repush = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b20-s0-s1"),
            json={
                "batch_source": "CB_B20",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 40,
                "entities": [],
                "facts": [
                    {"subj_entity_id": "ent_b20_p1", "obj_entity_id": "ent_b20_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2024-01-01", "authority_rank": 100},
                    {"subj_entity_id": "ent_b20_p3", "obj_entity_id": "ent_b20_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2025-01-01", "authority_rank": 40},
                    {"subj_entity_id": "ent_b20_p3", "obj_entity_id": "ent_b20_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2025-01-01", "authority_rank": 40},
                ],
            },
        )
        assert r_repush.status_code == 200
        assert r_repush.json()["suppressed_to_review_count"] == 2


@pytest.mark.asyncio
async def test_b21_entity_locks_acquired_in_strict_ascending_order_before_upsert_entity() -> None:
    """Scenario (21) / Fix #17: insert_entity_if_absent + lock_entities_ascending precede any upsert_entity call."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    op_log: list[tuple[str, Any]] = []
    orig_tx = rt.storage.relational.transaction

    @asynccontextmanager
    async def _traced_tx():
        async with orig_tx() as tx:
            orig_lock = tx.lock_entities_ascending
            orig_upsert = tx.upsert_entity

            async def _lock(eids: list[str]):
                op_log.append(("LOCK", sorted(set(eids))))
                return await orig_lock(eids)

            async def _upsert(ent: Any):
                op_log.append(("UPSERT", ent.entity_id))
                return await orig_upsert(ent)

            tx.lock_entities_ascending = _lock  # type: ignore[method-assign]
            tx.upsert_entity = _upsert  # type: ignore[method-assign]
            yield tx

    rt.storage.relational.transaction = _traced_tx  # type: ignore[method-assign]
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b21-lock-order"),
            json={
                "batch_source": "LOCK_TEST",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_zzz", "entity_type": "Company", "canonical_name": "Z公司"},
                    {"entity_id": "ent_aaa", "entity_type": "Company", "canonical_name": "A公司"},
                    {"entity_id": "ent_mmm", "entity_type": "Person", "canonical_name": "M自然人"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_mmm", "obj_entity_id": "ent_zzz", "rel_type": "LEGAL_REP_OF", "valid_from": "2025-01-01"}
                ],
            },
        )
        assert r.status_code == 200

    lock_idx = next(i for i, (k, _) in enumerate(op_log) if k == "LOCK")
    first_upsert_idx = next(i for i, (k, _) in enumerate(op_log) if k == "UPSERT")
    assert lock_idx < first_upsert_idx
    assert op_log[lock_idx][1] == ["ent_aaa", "ent_mmm", "ent_zzz"]


@pytest.mark.asyncio
async def test_b22_post_merge_exclusive_fact_repush_hits_s0_and_preserves_source_chunk_ids() -> None:
    """Scenario (22) / Fix #18: After MERGE rewrites exclusive edge endpoint, repushing merged endpoint hits S-0 and preserves source_chunk_ids."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    doc_md = "第一章 报告\n\n第一条 王强担任腾飞工业有限公司法定代表人。\n".encode()
    doc_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b22.md", doc_md)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b22-doc"),
            json={
                "doc_id": "doc_b22",
                "doc_title": "尽调报告",
                "masked_doc_title": "报告",
                "doc_category": "REPORT",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2025-01-01",
                "valid_from": "2025-01-01",
                "content_uri": doc_uri,
                "content_sha256": hashlib.sha256(doc_md).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b22-seed"),
            json={
                "batch_source": "CORE_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_prov_wang", "entity_type": "Person", "canonical_name": "王强", "entity_status": "PROVISIONAL"},
                    {"entity_id": "ent_ver_wang", "entity_type": "Person", "canonical_name": "王强", "cert_no": "31010419820101291X"},
                    {"entity_id": "ent_comp_tengfei", "entity_type": "Company", "canonical_name": "腾飞工业有限公司", "cert_no": "913100001234564821"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_ver_wang", "obj_entity_id": "ent_comp_tengfei", "rel_type": "HOLDS_SHARE", "external_biz_key": "SH-B22", "valid_from": "2024-01-01"}
                ],
            },
        )
        async with rt.storage.relational.transaction() as tx:
            cid = next(c.chunk_id for c in await tx.list_chunks_by_doc("doc_b22") if c.chunk_type != "DIRECTORY_NODE")

        from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
        from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_b22",
                facts=[
                    CandidateFactInput(
                        subj_entity_id="ent_prov_wang",
                        obj_entity_id="ent_comp_tengfei",
                        rel_type="LEGAL_REP_OF",
                        rel_sub_type="",
                        external_biz_key="",
                        rel_props={},
                        source_channel="DOC_EXTRACT",
                        source_chunk_ids=[cid],
                        verbatim_quote="王强担任腾飞工业有限公司法定代表人",
                        table_cell_ref=None,
                        authority_rank=60,
                        confidence=0.95,
                        valid_from=date(2025, 1, 1),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_ANALYST"],
                    )
                ],
            )
        )
        # Merge provisional -> verified
        r_mg = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", idem="b22-merge"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_prov_wang",
                "target_entity_id": "ent_ver_wang",
                "operator_id": "op_b22",
                "reason": "verified",
            },
        )
        assert r_mg.status_code == 200

        # Re-push same exclusive fact under `ent_ver_wang` -> must hit S-0 (masked_fact_count == 0) & preserve `cid`!
        r_repush = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b22-repush"),
            json={
                "batch_source": "CORE_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_ver_wang",
                        "obj_entity_id": "ent_comp_tengfei",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        assert r_repush.status_code == 200
        assert r_repush.json().get("masked_fact_count", 0) == 0
        async with rt.storage.relational.transaction() as tx:
            active_facts = [
                f
                for f in await tx.list_facts_for_entity("ent_comp_tengfei")
                if not f.is_masked and f.rel_type == "LEGAL_REP_OF"
            ]
        assert len(active_facts) == 1
        assert cid in active_facts[0].source_chunk_ids


@pytest.mark.asyncio
async def test_b23_parse_task_publish_retry_stuck_queued_requeue_and_atomic_stage5_journal() -> None:
    """Scenario (23) / Fix #19: 3-attempt publish backoff, >2min stuck QUEUED scanner, and atomic Stage-5 journal commit."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    doc_md = "第一章 制度\n\n第一条 合规审查规则。\n".encode()
    doc_sha = hashlib.sha256(doc_md).hexdigest()
    doc_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b23.md", doc_md)

    # 1. Fail first 2 publish attempts, succeed on 3rd
    attempts = 0
    orig_pub = rt.storage.bus.publish_doc_parse_task

    async def _flaky_pub(task: dict[str, Any]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("transient broker error")
        await orig_pub(task)

    rt.storage.bus.publish_doc_parse_task = _flaky_pub  # type: ignore[method-assign]
    now_ms = int(time.time() * 1000)
    wctx = WriteRequestContext("tr_b23", "/v1/ingestion/documents", "u1", "ORG_A", ["ROLE_KG_GOVERNOR"], "idem-b23-1", "a" * 64, now_ms, now_ms + 5000)
    sc, _ = await rt.mod_1a.submit_document(
        wctx,
        {
            "doc_id": "doc_b23",
            "doc_title": "重试测试制度",
            "masked_doc_title": "制度",
            "doc_category": "POLICY",
            "provenance_type": "POLICY_ORIGINAL",
            "visibility_tier": "PUBLIC_FULL",
            "org_code": "ORG_A",
            "acl_roles": ["ROLE_ANALYST"],
            "publish_date": "2026-01-01",
            "valid_from": "2026-01-01",
            "content_uri": doc_uri,
            "content_sha256": doc_sha,
        },
    )
    assert sc == 202
    assert attempts == 3

    # Drain & verify Stage-5 journal committed atomically with INDEXED status
    rt.storage.bus.publish_doc_parse_task = orig_pub  # type: ignore[method-assign]
    await rt.mod_1b.drain_queue_once()
    journals = await rt.storage.relational.list_step_journals("doc_b23", doc_sha)
    assert journals["ENTITY_DISAMBIG"].step_status == "SUCCEEDED"
    assert "commit_lsn" in (journals["ENTITY_DISAMBIG"].artifact_payload or {})

    # 2. Simulate >2min stuck QUEUED doc and verify `requeue_stuck_documents` republishes it
    rt.storage.relational.documents["doc_b23"].ingest_status = "QUEUED"  # type: ignore[attr-defined]
    rt.storage.relational.documents["doc_b23"].ingested_at = datetime.now(UTC) - timedelta(minutes=5)  # type: ignore[attr-defined]
    requeued = await rt.mod_1b.requeue_stuck_documents(max_age_seconds=120)
    assert requeued == 1


@pytest.mark.asyncio
async def test_b24_same_sha_title_change_and_entity_rename_recompute_contextualized_text_and_vectors() -> None:
    """Scenario (24) / Fix #20: Same-SHA doc_title/doc_no update & entity rename recompute contextualized_text, tsv_tokens, and vectors."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    md = "第一章 准入\n\n第一条 涉及前海星云跨境供应链有限公司专项额度管理。\n".encode()
    sha = hashlib.sha256(md).hexdigest()
    uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b24.md", md)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b24-dict-seed"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b24_dict", "entity_type": "Company", "canonical_name": "前海星云跨境供应链有限公司", "cert_no": "914403001234564829"},
                    {"entity_id": "ent_b24_dict_peer", "entity_type": "Company", "canonical_name": "星云合作银行有限公司", "cert_no": "914403009876548830"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_b24_dict", "obj_entity_id": "ent_b24_dict_peer", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"}
                ],
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b24-v1"),
            json={
                "doc_id": "doc_b24",
                "doc_title": "旧版专项授信规定",
                "masked_doc_title": "规定",
                "doc_no": "旧发〔2025〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2025-01-01",
                "valid_from": "2025-01-01",
                "content_uri": uri,
                "content_sha256": sha,
            },
        )
        await rt.sync_once()
        model_id = rt.settings.active_embedding_model_id
        async with rt.storage.relational.transaction() as tx:
            c_before = next(c for c in await tx.list_chunks_by_doc("doc_b24") if c.chunk_type != "DIRECTORY_NODE")
        vec_before = list(rt.storage.relational.chunk_embeddings[model_id][c_before.chunk_id].embedding)  # type: ignore[attr-defined]

        # Update doc_title & doc_no with identical content_sha256
        r_upd = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b24-v2"),
            json={
                "doc_id": "doc_b24",
                "doc_title": "全新跨境绿色金融总则",
                "masked_doc_title": "总则",
                "doc_no": "新绿〔2026〕88号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": uri,
                "content_sha256": sha,
            },
        )
        assert r_upd.status_code == 200
        await rt.sync_once()
        async with rt.storage.relational.transaction() as tx:
            c_after = next(c for c in await tx.list_chunks_by_doc("doc_b24") if c.chunk_type != "DIRECTORY_NODE")
        assert "全新跨境绿色金融总则" in c_after.contextualized_text
        assert "新绿〔2026〕88号" in c_after.contextualized_text
        assert "前海星云跨境供应链有限公司" in c_after.tsv_tokens
        vec_after = list(rt.storage.relational.chunk_embeddings[model_id][c_after.chunk_id].embedding)  # type: ignore[attr-defined]
        assert vec_after != vec_before

        # Entity rename also forces Table-8 vector re-embedding (scalar_only_change=False)
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b24-ent-1"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b24_co", "entity_type": "Company", "canonical_name": "原名实业有限公司", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_b24_p", "entity_type": "Company", "canonical_name": "对手公司", "cert_no": "913101009876548832"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_b24_co", "obj_entity_id": "ent_b24_p", "rel_type": "GUARANTEES", "external_biz_key": "G24", "valid_from": "2025-01-01"}
                ],
            },
        )
        await rt.sync_once()
        evec_1 = list(rt.storage.relational.graph_embeddings[model_id][("ENTITY", "ent_b24_co")].embedding)  # type: ignore[attr-defined]
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b24-ent-2"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b24_co", "entity_type": "Company", "canonical_name": "更名航天集团股份有限公司", "cert_no": "913100001234564821"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_b24_co", "obj_entity_id": "ent_b24_p", "rel_type": "GUARANTEES", "external_biz_key": "G24", "valid_from": "2025-01-01"}
                ],
            },
        )
        await rt.sync_once()
        evec_2 = list(rt.storage.relational.graph_embeddings[model_id][("ENTITY", "ent_b24_co")].embedding)  # type: ignore[attr-defined]
        assert evec_2 != evec_1


@pytest.mark.asyncio
async def test_b25_facts_batch_uncertified_new_entity_forced_to_provisional_status() -> None:
    """Scenario (25) / Fix #21: New entity without cert_no or existing verified entity_id is forced to PROVISIONAL."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # 1. Passing entity_status='VERIFIED' on an uncertified new entity is rejected at GW-WRITE (400)!
        r_bad = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b25-prov-bad"),
            json={
                "batch_source": "EXT_FEED",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 80,
                "entities": [
                    {"entity_type": "Company", "canonical_name": "无证新设贸易商行", "entity_status": "VERIFIED"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_prov_x", "obj_entity_id": "ent_prov_y", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"}
                ],
            },
        )
        assert r_bad.status_code == 400

        # 2. Omitting entity_status on an uncertified new entity defaults to PROVISIONAL (never VERIFIED)!
        r_ok = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b25-prov-ok"),
            json={
                "batch_source": "EXT_FEED",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 80,
                "entities": [
                    {"entity_id": "ent_prov_new_shop", "entity_type": "Company", "canonical_name": "无证新设贸易商行"},
                    {"entity_id": "ent_ver_bank", "entity_type": "Company", "canonical_name": "授信银行有限公司", "cert_no": "913100001234564821"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_prov_new_shop", "obj_entity_id": "ent_ver_bank", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"}
                ],
            },
        )
        assert r_ok.status_code == 200

    async with rt.storage.relational.transaction() as tx:
        found = await tx.find_entities_by_name_or_alias("Company", "无证新设贸易商行")
    assert len(found) == 1
    assert found[0].entity_status == "PROVISIONAL"


@pytest.mark.asyncio
async def test_b26_long_punctuationless_clause_hard_split_and_external_clause_alias_prefix() -> None:
    """Scenario (26) / Fix #34: >1200 char punctuation-less clause hard-splits <=1200; external clause uses DOC_ID: alias."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    from kanonrag.core.domain.models import DocumentRecord

    now_dt = datetime.now(UTC)
    doc = DocumentRecord(
        doc_id="doc_b26",
        doc_title="超长无标点测试办法",
        masked_doc_title="办法",
        doc_no="测发〔2026〕1号",
        doc_category="POLICY",
        provenance_type="POLICY_ORIGINAL",
        visibility_tier="PUBLIC_FULL",
        org_code="ORG_A",
        acl_roles=["ROLE_ANALYST"],
        ocr_confidence=1.0,
        ingest_status="QUEUED",
        publish_date=date(2026, 1, 1),
        valid_from=date(2026, 1, 1),
        valid_to=None,
        content_uri="s3://kb-raw-docs/raw/b26.md",
        content_sha256="e" * 64,
        ingested_at=now_dt,
        invalidated_at=None,
    )
    long_no_punct = "授信风控合规核验要素" * 280  # 2,800 chars with zero sentence-ending punctuation!
    blocks = [
        {
            "block_type": "PARAGRAPH",
            "page_no": 1,
            "heading_level": 0,
            "section_path": "第一章",
            "raw_text": f"第一条 {long_no_punct} 详见《未入库外部指引》（外银发〔2024〕3号）第五条",
            "table_coord_meta": None,
        }
    ]
    chunks, doc_ent_dicts, _, ref_cands = build_chunks_and_doc_entities(
        doc, blocks, now_dt.isoformat()
    )
    body_chunks = [c for c in chunks if c.chunk_type == "CLAUSE_BODY"]
    assert len(body_chunks) >= 3
    assert all(len(c.raw_text) <= 1200 for c in body_chunks)

    doc_ents = [entity_dict_to_record(ed, now_dt) for ed in doc_ent_dicts]
    ents, _ = await disambiguate_document_candidates(
        doc=doc,
        verified_extractions=[],
        doc_entities=doc_ents,
        raw_ref_candidates=ref_cands,
        relational=rt.storage.relational,
        settings=rt.settings,
    )
    ext_pols = [e for e in ents if e.entity_type == "PolicyDoc" and "未入库外部指引" in e.canonical_name]
    assert len(ext_pols) == 1
    assert any(al.startswith("DOC_ID:") for al in ext_pols[0].normalized_aliases)
    assert all(not al.startswith("CLAUSE:") for al in ext_pols[0].normalized_aliases)


@pytest.mark.asyncio
async def test_b27_review_ticket_rejects_duplicate_decision_under_new_idempotency_key() -> None:
    """Scenario (27) / Fix #35: Non-PENDING review ticket rejects second approval with 409 conflict."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    from kanonrag.core.domain.errors import KanonError
    from kanonrag.core.domain.models import DocumentRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import TxOpCounter
    from kanonrag.ingestion.mod_1a_tx_writer.governance import execute_review_decision_in_tx

    now = datetime.now(UTC)
    rules = await rt.storage.relational.list_active_ontology_rules()
    async with rt.storage.relational.transaction() as tx:
        await tx.upsert_document(
            DocumentRecord(
                doc_id="doc_b27",
                doc_title="复核工单测试",
                masked_doc_title="测试",
                doc_no=None,
                doc_category="REPORT",
                provenance_type="REPORT_ORIGINAL",
                visibility_tier="PUBLIC_FULL",
                org_code="ORG_A",
                acl_roles=["ROLE_ANALYST"],
                ocr_confidence=1.0,
                ingest_status="INDEXED",
                publish_date=date(2026, 1, 1),
                valid_from=date(2026, 1, 1),
                valid_to=None,
                content_uri="s3://kb-raw-docs/raw/b27.md",
                content_sha256="a" * 64,
                ingested_at=now,
                invalidated_at=None,
            )
        )
        rev = await tx.enqueue_review(
            doc_id="doc_b27",
            chunk_id=None,
            candidate_json={"subj_name": "公司A", "subj_type": "Company", "obj_name": "公司B", "obj_type": "Company", "rel_type": "GUARANTEES"},
            nli_score=0.71,
            trigger_reason="NLI_GRAY_ZONE",
        )
        st1 = await execute_review_decision_in_tx(
            tx,
            TxOpCounter(),
            review_id=rev.review_id,
            approve=False,
            ontology_rules=rules,
            tx_now=now,
            cert_hmac_key=rt.settings.cert_hmac_key,
            cert_aes_key=rt.settings.cert_aes_key,
        )
        assert st1.value == "REJECTED"
        with pytest.raises(KanonError) as exc_info:
            await execute_review_decision_in_tx(
                tx,
                TxOpCounter(),
                review_id=rev.review_id,
                approve=True,
                ontology_rules=rules,
                tx_now=now,
                cert_hmac_key=rt.settings.cert_hmac_key,
                cert_aes_key=rt.settings.cert_aes_key,
            )
        assert exc_info.value.code.value == "DOMAIN_CONSTRAINT_VIOLATION"
        assert exc_info.value.http_status == 422


# ==============================================================================
# Group 4: CDC, Outbox, Watermarks, Reconcile, Model Switch & Partitions — (28) ~ (35)
# ==============================================================================


@pytest.mark.asyncio
async def test_b28_logical_slot_scanner_peeks_before_kafka_and_advances_only_after_ack_with_advisory_lock() -> None:
    """Scenario (28) / Fix #11: PostgresLogicalSlotScanner uses peek_changes + post-Kafka slot_advance + advisory lock."""
    import json as _json

    executed_sqls: list[str] = []
    lock_granted = True

    class _SlotConn:
        async def execute(self, sql: str, *args: Any) -> str:
            executed_sqls.append(sql)
            return "OK"

        async def fetchval(self, sql: str, *args: Any) -> Any:
            executed_sqls.append(sql)
            if "pg_try_advisory_lock" in sql:
                return lock_granted
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            executed_sqls.append(sql)
            if "pg_logical_slot_peek_changes" in sql:
                env = {
                    "event_id": "evt_b28",
                    "event_type": "DOC_UPSERT",
                    "routing_key": "doc_b28",
                    "ver_tli": 1,
                    "ver_lsn": "0/90",
                    "ver_seq": 1,
                    "lsn_hex": encode_lsn_hex(1, "0/90", 1),
                    "payload": {"doc_id": "doc_b28"},
                }
                return [
                    {
                        "lsn": "0/90",
                        "data": f"message: transactional: 1 prefix: kb_cdc, sz: 99 content:{_json.dumps(env)}",
                    }
                ]
            return []

    class _SlotPool:
        @asynccontextmanager
        async def acquire(self):
            yield _SlotConn()

    # 1. Standby instance fails advisory lock -> polls 0 events
    lock_granted = False
    standby = PostgresLogicalSlotScanner(_SlotPool())  # type: ignore[arg-type]
    assert await standby.poll_ordered_batch() == []

    # 2. Primary instance: Kafka fails on run 1 -> slot MUST NOT advance; succeeds on run 2 -> slot advances!
    lock_granted = True
    scanner = PostgresLogicalSlotScanner(_SlotPool())  # type: ignore[arg-type]
    mem = create_standalone_storage_bundle()
    fail_kafka = True
    orig_pub = mem.bus.publish_cdc_event

    async def _cond_pub(pid: int, env: CdcEventEnvelope) -> None:
        if fail_kafka:
            raise RuntimeError("Kafka broker down")
        await orig_pub(pid, env)

    mem.bus.publish_cdc_event = _cond_pub  # type: ignore[method-assign]
    disp = Mod2ACdcDispatcher(KanonSettings(), mem.relational, mem.bus, outbox_scanner=scanner)

    executed_sqls.clear()
    with pytest.raises(RuntimeError, match="Kafka broker down"):
        await disp.poll_and_dispatch_once()
    assert any("pg_logical_slot_peek_changes" in s for s in executed_sqls)
    assert all("pg_logical_slot_get_changes" not in s for s in executed_sqls)
    assert all("pg_replication_slot_advance" not in s for s in executed_sqls)

    fail_kafka = False
    executed_sqls.clear()
    cnt = await disp.poll_and_dispatch_once()
    assert cnt == 1
    assert any("pg_replication_slot_advance" in s for s in executed_sqls)


@pytest.mark.asyncio
async def test_b29_outbox_scanner_persists_cursor_across_restart_and_enforces_multi_gap_barrier() -> None:
    """Scenario (29) / Fix #24: OutboxGapBarrierScanner persists cursor only after Kafka ack and blocks at young second gap."""
    persisted_cursor: dict[str, tuple[int, int]] = {}
    outbox_rows = [
        # Gap 1 at scn=11 (aged > 3000ms -> allowed to skip), rows 12 & 13 contiguous, Gap 2 at scn=14 (fresh < 3000ms -> MUST WAIT!)
        {"created_date": date(2026, 12, 3), "event_id": 1, "commit_scn": 12, "tx_op_seq": 1, "routing_key": "r12", "event_type": "DOC_UPSERT", "payload": {"doc_id": "d12"}},
        {"created_date": date(2026, 12, 3), "event_id": 2, "commit_scn": 13, "tx_op_seq": 1, "routing_key": "r13", "event_type": "DOC_UPSERT", "payload": {"doc_id": "d13"}},
        {"created_date": date(2026, 12, 3), "event_id": 3, "commit_scn": 15, "tx_op_seq": 1, "routing_key": "r15", "event_type": "DOC_UPSERT", "payload": {"doc_id": "d15"}},
    ]

    class _ObConn:
        async def execute(self, sql: str, *args: Any) -> str:
            if "INSERT INTO kb_outbox_consumer_cursor" in sql:
                persisted_cursor[str(args[0])] = (int(args[1]), int(args[2]))
            return "OK"

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "pg_try_advisory_lock" in sql:
                return True
            if "FROM pg_stat_activity" in sql:
                return 1
            return None

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            if "FROM kb_outbox_consumer_cursor" in sql:
                cur = persisted_cursor.get(str(args[0]))
                return {"last_scn": cur[0], "last_seq": cur[1]} if cur else None
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            scn_floor, seq_floor = int(args[0]), int(args[1])
            return [r for r in outbox_rows if (r["commit_scn"], r["tx_op_seq"]) > (scn_floor, seq_floor)]

    class _ObPool:
        @asynccontextmanager
        async def acquire(self):
            yield _ObConn()

    persisted_cursor["ob_test"] = (10, 1)
    scanner = OutboxGapBarrierScanner(_ObPool(), gap_timeout_ms=3000, scanner_id="ob_test")  # type: ignore[arg-type]
    # First poll sees gap at scn=11 -> starts barrier, returns []
    assert await scanner.poll_ordered_batch() == []
    # Age ONLY gap scn=11 past 3000ms; gap scn=14 has NOT aged -> must emit scn=12, 13 and STOP before scn=15!
    scanner._gap_first_seen_ms[11] = int(time.time() * 1000) - 4000
    batch1 = await scanner.poll_ordered_batch()
    assert [e.routing_key for e in batch1] == ["r12", "r13"]
    # Before ack_dispatched, cursor is still (10, 1)
    assert scanner.last_scn == 10
    await scanner.ack_dispatched(len(batch1))
    assert scanner.last_scn == 13
    assert persisted_cursor["ob_test"] == (13, 1)

    # Restart a brand-new scanner instance -> loads persisted (13, 1) cursor instead of rescanning from 0!
    restarted = OutboxGapBarrierScanner(_ObPool(), gap_timeout_ms=3000, scanner_id="ob_test")  # type: ignore[arg-type]
    assert await restarted.poll_ordered_batch() == []
    assert restarted.last_scn == 13


@pytest.mark.asyncio
async def test_b30_cold_start_watermark_blocks_zombie_worker_epoch_self_heal_hijack() -> None:
    """Scenario (30) / Fix #15: During cold start (global_lsn == 0), stale zombie worker cannot self-heal/hijack epoch."""
    mem = create_standalone_storage_bundle()
    cfg = KanonSettings(sync_cdc_partitions=2)
    worker_zombie = WatermarkController(cfg, mem.cache)
    worker_active = WatermarkController(cfg, mem.cache)

    await worker_zombie.on_partitions_assigned("graph", [0])
    await worker_active.on_partitions_assigned("graph", [0])
    assert worker_zombie._assigned_epochs["graph"][0] == 1
    assert worker_active._assigned_epochs["graph"][0] == 2
    g_lsn, _ = await mem.cache.get_dual_watermarks()
    assert g_lsn == ZERO_LSN_HEX

    # Zombie Worker 1 (epoch=1 < cur_epoch=2) reports progress during cold start -> MUST stay STALE_EPOCH!
    res_zombie = await worker_zombie.report_partition_lsn("graph", 0, encode_lsn_hex(1, "0/50", 1))
    assert res_zombie.status == "STALE_EPOCH"
    assert await mem.cache.get_partition_epoch("graph", 0) == 2  # type: ignore[attr-defined]

    # Active Worker 2 (epoch=2) still owns partition 0 cleanly (WAITING_ALL_PARTITIONS until partition 1 reports)
    res_owner = await worker_active.report_partition_lsn("graph", 0, encode_lsn_hex(1, "0/60", 1))
    assert res_owner.status in ("OK", "WAITING_ALL_PARTITIONS")


@pytest.mark.asyncio
async def test_b31_kafka_event_bus_manual_commit_dynamic_subscribe_and_rebalance_epoch_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario (31) / Fix #16: KafkaEventBus uses enable_auto_commit=False, dynamic rebalance epoch fencing, manual ack, and timestamp seek."""
    created_consumers: list[Any] = []

    class _FakeMsg:
        def __init__(self, offset: int, value: bytes) -> None:
            self.offset = offset
            self.value = value

    class _FakeOffsetAndTs:
        def __init__(self, offset: int) -> None:
            self.offset = offset

    class _FakeConsumer:
        def __init__(self, *topics: Any, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.listener: Any = None
            self.committed: list[dict[Any, int]] = []
            self.sought: list[tuple[Any, int]] = []
            self._assigned: set[Any] = set()
            self._polled = False
            created_consumers.append(self)

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        def subscribe(self, topics: list[str], listener: Any = None) -> None:
            from aiokafka import TopicPartition

            self.listener = listener
            self._assigned = {TopicPartition(topics[0], 0)}

        def assign(self, partitions: list[Any]) -> None:
            self._assigned = set(partitions)

        def assignment(self) -> set[Any]:
            return self._assigned

        async def getmany(self, tp: Any = None, **_kw: Any) -> dict[Any, list[_FakeMsg]]:
            if self._polled:
                return {}
            self._polled = True
            import json as _json

            env = CdcEventEnvelope("e1", "ENTITY_UPSERT", "ent_1", 1, "0/20", 1, encode_lsn_hex(1, "0/20", 1), False, 1000, {"entity_id": "ent_1", "entity_type": "Company", "canonical_name": "A", "entity_status": "VERIFIED"})
            return {tp: [_FakeMsg(41, _json.dumps(env.to_dict()).encode())]}

        async def commit(self, offsets: dict[Any, int]) -> None:
            from aiokafka.errors import IllegalStateError

            for tp in offsets:
                if tp not in self._assigned:
                    raise IllegalStateError(f"Partition {tp} is not assigned")
            self.committed.append(offsets)

        async def offsets_for_times(self, ts_map: dict[Any, int]) -> dict[Any, _FakeOffsetAndTs]:
            return {tp: _FakeOffsetAndTs(12) for tp in ts_map}

        def seek(self, tp: Any, offset: int) -> None:
            from aiokafka.errors import IllegalStateError

            if tp not in self._assigned:
                raise IllegalStateError(f"Partition {tp} is not assigned")
            self.sought.append((tp, offset))

    monkeypatch.setattr("kanonrag.storage.kafka_s3.production_bus.AIOKafkaConsumer", _FakeConsumer)
    rebalanced: list[tuple[str, list[int]]] = []

    async def _on_reb(domain: str, pids: list[int]) -> None:
        rebalanced.append((domain, pids))

    bus = KafkaEventBus("localhost:9092", num_partitions=4, rebalance_callback=_on_reb)
    batch = await bus.poll_cdc_partition("cg-graph-sync", 0)
    assert len(batch) == 1
    c = created_consumers[0]
    assert c.kwargs["enable_auto_commit"] is False
    # Trigger rebalance listener -> fires epoch callback
    await c.listener.on_partitions_assigned(c.assignment())
    assert rebalanced == [("graph", [0])]
    # Offset is NOT committed until ack_cdc_partition is called
    assert c.committed == []
    await bus.ack_cdc_partition("cg-graph-sync", 0)
    assert len(c.committed) == 1 and list(c.committed[0].values()) == [42]

    # Partition revocation clears pending offset & prevents IllegalStateError on post-rebalance ack!
    from aiokafka import TopicPartition

    tp0 = TopicPartition("kb.cdc.events.v1", 0)
    bus._last_polled_offsets[("cg-graph-sync", 0)] = 99
    await c.listener.on_partitions_revoked({tp0})
    c._assigned.discard(tp0)
    assert ("cg-graph-sync", 0) not in bus._last_polled_offsets
    await bus.ack_cdc_partition("cg-graph-sync", 0)  # no-op, never raises IllegalStateError

    await bus.reset_consumer_group_to_lsn("cg-vector-catchup-v2", encode_lsn_hex(1, "0/10", 1), snapshot_epoch_ms=20000)
    assert len(created_consumers[-1].sought) == 4
    assert created_consumers[-1].sought[0][1] == 12


@pytest.mark.asyncio
async def test_b32_reconciler_enforces_5s_quiet_cutoff_lsn_and_zero_replica_replay_guard() -> None:
    """Scenario (32) / Fix #26: Unreplayed replica (ZERO_LSN_HEX) yields 0 safe watermark; 5s quiet window caps safe watermark."""
    rt = KanonRuntime(
        settings=KanonSettings(runtime_mode="standalone", sync_reconcile_quiet_window_ms=5000)
    )
    lsn_old = encode_lsn_hex(1, "0/100", 1)
    lsn_new = encode_lsn_hex(1, "0/900", 1)
    await rt.storage.cache.register_partition_epoch("graph", 0)
    await rt.storage.cache.register_partition_epoch("doc", 0)
    # Seed watermark to lsn_new across all 64 partitions
    for p in range(rt.settings.sync_cdc_partitions):
        e_g = await rt.storage.cache.register_partition_epoch("graph", p)
        e_d = await rt.storage.cache.register_partition_epoch("doc", p)
        await rt.storage.cache.advance_watermark("graph", p, e_g, lsn_new, rt.settings.sync_cdc_partitions)
        await rt.storage.cache.advance_watermark("doc", p, e_d, lsn_new, rt.settings.sync_cdc_partitions)

    # 1. Replica at ZERO_LSN_HEX -> safe bounds MUST be (ZERO_LSN_HEX, ZERO_LSN_HEX)!
    rt.storage.relational.set_simulated_replica_lsn(ZERO_LSN_HEX)  # type: ignore[attr-defined]
    sg0, sd0 = await rt.reconciler.compute_safe_watermarks()
    assert (sg0, sd0) == (ZERO_LSN_HEX, ZERO_LSN_HEX)

    # 2. Replica caught up, but LSN history shows lsn_old at now-6s and lsn_new at now-1s -> capped at lsn_old!
    rt.storage.relational.set_simulated_replica_lsn(lsn_new)  # type: ignore[attr-defined]
    now_ms = int(time.time() * 1000)
    rt.storage.relational._lsn_history = [(now_ms - 6000, lsn_old), (now_ms - 500, lsn_new)]  # type: ignore[attr-defined]
    sg, sd = await rt.reconciler.compute_safe_watermarks()
    assert sg == lsn_old
    assert sd == lsn_old


@pytest.mark.asyncio
async def test_b33_table8_entity_vector_bucket_fingerprint_detects_derived_entity_status_drift_without_join() -> None:
    """Scenario (33) / Fix #27: Table-8 fingerprint uses ge.entity_status without LEFT JOIN kb_entities and repairs drift."""
    repo_src = Path("/Users/ricky/Desktop/日常/KanonRAG/src/kanonrag/storage/postgres/repositories.py").read_text(encoding="utf-8")
    assert "LEFT JOIN kb_entities" not in repo_src

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b33-ent"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b33", "entity_type": "Company", "canonical_name": "漂移检测有限公司", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_b33_peer", "entity_type": "Company", "canonical_name": "对手企业有限公司", "cert_no": "913101009876548832"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_b33", "obj_entity_id": "ent_b33_peer", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"}
                ],
            },
        )
    await rt.sync_once()
    mid = rt.settings.active_embedding_model_id
    # Corrupt ONLY derived Table-8 `entity_status` (master `kb_entities` still has `VERIFIED`)
    rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_b33")].entity_status = "PROVISIONAL"  # type: ignore[attr-defined]
    from kanonrag.core.codecs.ids import compute_bucket_id

    res = await rt.reconciler.reconcile_single_bucket("VEC_ENTITY", compute_bucket_id("ent_b33"))
    assert res["repaired_count"] >= 1
    await rt.sync_once()
    assert rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_b33")].entity_status == "VERIFIED"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_b34_vector_model_switcher_paginates_backfill_registers_dual_write_before_catchup_and_seeks_snapshot_lsn() -> None:
    """Scenario (34) / Fix #12 & #25: Paginated backfill, dual-write registered before catchup, no DEFAULT partitions, and DETACH CONCURRENTLY."""
    ddl_sql = Path("/Users/ricky/Desktop/日常/KanonRAG/src/kanonrag/storage/ddl/postgres_schema.sql").read_text(encoding="utf-8")
    assert "PARTITION OF kb_query_audit_log DEFAULT" not in ddl_sql
    assert "PARTITION OF kb_idempotency_keys DEFAULT" not in ddl_sql
    assert "PARTITION OF kb_outbox_events DEFAULT" not in ddl_sql

    pm_sqls: list[str] = []

    class _PmConn:
        async def execute(self, sql: str, *args: Any) -> str:
            pm_sqls.append(sql)
            return "OK"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            return [{"part_name": "kb_idempotency_keys_p20250101"}]

        async def fetchval(self, sql: str, *args: Any) -> Any:
            return 0

    class _PmPool:
        @asynccontextmanager
        async def acquire(self):
            yield _PmConn()

    pm = PostgresPartitionManager(_PmPool())  # type: ignore[arg-type]
    await pm.drop_expired_daily_partitions(base_date=date(2026, 12, 3), retention_days=7)
    assert any("DETACH PARTITION" in s and "CONCURRENTLY" in s for s in pm_sqls)

    # Verify paginated backfill (page_size=1) and dual-write registration during catchup
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b34-seed"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b34_1", "entity_type": "Company", "canonical_name": "换模企业一"},
                    {"entity_id": "ent_b34_2", "entity_type": "Company", "canonical_name": "换模企业二"},
                ],
                "facts": [],
            },
        )
    await rt.sync_once()

    observed_dual_write_during_catchup = False
    orig_reset = rt.storage.bus.reset_consumer_group_to_lsn

    async def _spy_reset(group: str, min_lsn: str, **kw: Any) -> None:
        nonlocal observed_dual_write_during_catchup
        if "emb-zh-v2" in rt.vector_consumer.write_model_ids:
            observed_dual_write_during_catchup = True
        await orig_reset(group, min_lsn, **kw)

    rt.storage.bus.reset_consumer_group_to_lsn = _spy_reset  # type: ignore[method-assign]
    switcher = VectorModelSwitcher(rt.settings, rt.storage.relational, rt.storage.bus, rt.spi_client, rt.vector_consumer, rt.reconciler)
    out = await switcher.switch_to_model("emb-zh-v2", backfill_page_size=1)
    assert observed_dual_write_during_catchup is True
    assert out["active_model_id"] == "emb-zh-v2"


@pytest.mark.asyncio
async def test_b35_leiden_auto_triggers_at_2000_staged_chunks_and_weights_cross_doc_ref_edges() -> None:
    """Scenario (35) / Fix #36: TopicCommunityBuilder auto-triggers Leiden at staging threshold and weights SUPPLEMENTS/REFERS_TO."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    d1 = "第一章 基础规范\n\n第一条 集团授信准入核心指标管理办法。\n".encode()
    d2 = "第一章 补充细则\n\n第一条 对《基础办法》（总发〔2025〕10号）第一条作补充规定。\n".encode()
    u1 = await rt.storage.objects.put_object("kb-raw-docs", "raw/b35_1.md", d1)
    u2 = await rt.storage.objects.put_object("kb-raw-docs", "raw/b35_2.md", d2)

    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b35-1"),
            json={
                "doc_id": "doc_b35_1",
                "doc_title": "基础办法",
                "masked_doc_title": "基础办法",
                "doc_no": "总发〔2025〕10号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2025-01-01",
                "valid_from": "2025-01-01",
                "content_uri": u1,
                "content_sha256": hashlib.sha256(d1).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b35-2"),
            json={
                "doc_id": "doc_b35_2",
                "doc_title": "补充通知",
                "masked_doc_title": "补充通知",
                "doc_no": "总发〔2026〕11号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u2,
                "content_sha256": hashlib.sha256(d2).hexdigest(),
            },
        )

    # Set staging threshold=2 (exercising the exact >= threshold auto-recompute path configured to 2000 by default)
    builder = TopicCommunityBuilder(rt.storage.relational, auto_recompute_staging_threshold=2)
    assert TopicCommunityBuilder(rt.storage.relational)._auto_recompute_threshold == 2000
    await rt.storage.relational.replace_communities_for_category("POLICY", [])
    async with rt.storage.relational.transaction() as tx:
        c1 = next(c for c in await tx.list_chunks_by_doc("doc_b35_1") if c.chunk_type == "CLAUSE_BODY")
        c2 = next(c for c in await tx.list_chunks_by_doc("doc_b35_2") if c.chunk_type == "CLAUSE_BODY")

    lsn = encode_lsn_hex(1, "0/500", 1)
    await builder.mount_chunk_incremental(
        {"chunk_id": c1.chunk_id, "chunk_type": c1.chunk_type, "doc_category": "POLICY", "section_path": "甲", "tsv_tokens": c1.tsv_tokens},
        lsn,
    )
    await builder.mount_chunk_incremental(
        {"chunk_id": c2.chunk_id, "chunk_type": c2.chunk_type, "doc_category": "POLICY", "section_path": "乙", "tsv_tokens": c2.tsv_tokens},
        lsn,
    )
    l1_comms = await rt.storage.relational.list_active_communities(doc_category="POLICY", level=1)
    assert any(c1.chunk_id in cm.member_chunk_ids and c2.chunk_id in cm.member_chunk_ids for cm in l1_comms)


# ==============================================================================
# Group 5: Online Retrieval Degradation & Primary/Replica Consistency — (36) ~ (42)
# ==============================================================================


@pytest.mark.asyncio
async def test_b36_redis_append_session_failure_and_slow_audit_db_do_not_fail_or_block_read_response() -> None:
    """Scenario (36) / Fix #13, #28, #31: Broken Redis session write & slow audit flush never fail/block HTTP 200; GW-WRITE /healthz ignores Redis."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))

    async def _broken_append(**_kw: Any) -> None:
        raise RuntimeError("Redis connection reset")

    async def _slow_audit(logs: list[AuditLogRecord]) -> None:
        await asyncio.sleep(0.35)

    rt.storage.cache.append_session_turn = _broken_append  # type: ignore[method-assign]
    rt.storage.relational.insert_audit_logs = _slow_audit  # type: ignore[method-assign]

    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        t0 = time.perf_counter()
        r = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_A"),
            json={"query": "查询授信情况", "session_id": "sess_b36"},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert r.status_code == 200
        # Non-blocking background audit flush returns well before the 350ms slow DB insert!
        assert elapsed_ms < 250.0

    # GW-WRITE `/healthz` returns 200 even when Redis `ping()` returns False
    w_rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone", gateway_role="write"))

    async def _dead_redis_ping() -> bool:
        raise ConnectionError("Redis unreachable")

    w_rt.storage.cache.ping = _dead_redis_ping  # type: ignore[method-assign]
    w_app = create_app(runtime=w_rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=w_app), base_url="http://w") as wclient:
        rh = await wclient.get("/healthz")
        assert rh.status_code == 200


@pytest.mark.asyncio
async def test_b37_audit_spillover_replay_preserves_concurrent_appends_without_lost_lines(tmp_path: Path) -> None:
    """Scenario (37) / Fix #31: Concurrent _spillover_to_disk during replay_spillover_to_db never loses newly appended lines."""
    spill_file = tmp_path / "audit_spillover.jsonl"
    cfg = KanonSettings(runtime_mode="standalone", audit_spillover_path=str(spill_file))
    mem = create_standalone_storage_bundle()
    proc = AuditAndSessionPostProcessor(cfg, mem.relational, mem.cache)

    def _mk_rec(tid: str) -> AuditLogRecord:
        return AuditLogRecord(
            created_at=datetime.now(UTC),
            trace_id=tid,
            caller_id="c",
            org_code="ORG_A",
            access_roles=["R"],
            endpoint="/v1/query/evidence:retrieve",
            query_mode="SINGLE_HOP_FACT",
            request_payload={"query": "q"},
            hit_fact_ids=[],
            hit_chunk_ids=[],
            degraded_operators=[],
            graph_lsn=ZERO_LSN_HEX,
            doc_lsn=ZERO_LSN_HEX,
            latency_ms=5,
        )

    for tid in ("tr_1", "tr_2", "tr_3"):
        proc._spillover_to_disk(_mk_rec(tid))

    orig_insert = mem.relational.insert_audit_logs

    async def _insert_with_concurrent_append(batch: list[AuditLogRecord]) -> None:
        # Simulate concurrent spillover append while DB insert is in-flight!
        proc._spillover_to_disk(_mk_rec("tr_4_concurrent"))
        await orig_insert(batch)

    mem.relational.insert_audit_logs = _insert_with_concurrent_append  # type: ignore[method-assign]
    replayed_1 = await proc.replay_spillover_to_db(max_items=2)
    assert replayed_1 == 2

    mem.relational.insert_audit_logs = orig_insert  # type: ignore[method-assign]
    replayed_2 = await proc.replay_spillover_to_db(max_items=10)
    assert replayed_2 == 2
    all_tids = {lg.trace_id for lg in await mem.relational.list_audit_logs(limit=10)}
    assert {"tr_1", "tr_2", "tr_3", "tr_4_concurrent"}.issubset(all_tids)
    assert not spill_file.exists()

    # Cross-process OS `fcntl.flock` test: two separate child Python processes append concurrently while parent replays!
    import sys

    worker_code = (
        "import sys; "
        "from datetime import datetime, UTC; "
        "from kanonrag.core.config.settings import KanonSettings; "
        "from kanonrag.core.domain.models import AuditLogRecord; "
        "from kanonrag.storage.memory.standalone_stores import create_standalone_storage_bundle; "
        "from kanonrag.retrieval.mod_3d_rerank_guard.audit_session import AuditAndSessionPostProcessor; "
        "p, pfx = sys.argv[1], sys.argv[2]; "
        "b = create_standalone_storage_bundle(); "
        "proc = AuditAndSessionPostProcessor(KanonSettings(audit_spillover_path=p), b.relational, b.cache); "
        "[proc._spillover_to_disk(AuditLogRecord(datetime.now(UTC), f'{pfx}_{i}', 'c', 'ORG_A', ['R'], '/v1/query/evidence:retrieve', 'SINGLE_HOP_FACT', {}, [], [], [], '0'*25, '0'*25, 1)) for i in range(15)]"
    )
    proc_a = await asyncio.create_subprocess_exec(sys.executable, "-c", worker_code, str(spill_file), "mpA")
    proc_b = await asyncio.create_subprocess_exec(sys.executable, "-c", worker_code, str(spill_file), "mpB")
    while proc_a.returncode is None or proc_b.returncode is None:
        await proc.replay_spillover_to_db(max_items=4)
        await asyncio.sleep(0.005)
        if proc_a.returncode is None and proc_b.returncode is None:
            await asyncio.wait(
                [asyncio.create_task(proc_a.wait()), asyncio.create_task(proc_b.wait())],
                timeout=0.01,
            )
    await proc_a.wait()
    await proc_b.wait()
    while spill_file.exists():
        await proc.replay_spillover_to_db(max_items=20)
    mp_tids = {lg.trace_id for lg in await mem.relational.list_audit_logs(limit=100)}
    expected_mp = {f"mpA_{i}" for i in range(15)} | {f"mpB_{i}" for i in range(15)}
    assert expected_mp.issubset(mp_tids)


@pytest.mark.asyncio
async def test_b38_channel_a2_filters_sub_060_fact_vectors_merged_endpoints_and_runs_a1_b_parallel_to_embed() -> None:
    """Scenario (38) / Fix #28: A2 drops <0.60 fact vectors & MERGED endpoints; A1 & Channel B start before embed_query_online finishes."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b38-seed"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b38_old", "entity_type": "Company", "canonical_name": "旧壳实业有限公司"},
                    {"entity_id": "ent_b38_new", "entity_type": "Company", "canonical_name": "新核实业有限公司"},
                    {"entity_id": "ent_b38_obj", "entity_type": "Company", "canonical_name": "关联标的公司"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_b38_new", "obj_entity_id": "ent_b38_obj", "rel_type": "GUARANTEES", "valid_from": "2025-01-01"}
                ],
            },
        )
        r_mg38 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", idem="b38-merge"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_b38_old",
                "target_entity_id": "ent_b38_new",
                "operator_id": "op_b38",
                "reason": "m",
            },
        )
        assert r_mg38.status_code == 200
    await rt.sync_once()

    # 1. Verify A2 sub-0.60 fact vector hit (0.55) does NOT inject endpoints into seed_candidates
    async with rt.storage.relational.transaction() as tx:
        fid = (await tx.list_facts_for_entity("ent_b38_new"))[0].fact_id

    orig_search_ge = rt.storage.relational.search_graph_embeddings

    async def _low_fact_vec(model_id: str, target_type: str, *args: Any, **kw: Any) -> list[tuple[str, float]]:
        if target_type == "ENTITY":
            return [("ent_b38_old", 0.90)]  # MERGED entity -> must be skipped!
        return [(fid, 0.55)]  # < 0.60 -> must be skipped!

    rt.storage.relational.search_graph_embeddings = _low_fact_vec  # type: ignore[method-assign]
    plan = QueryPlan(
        trace_id="tr_b38",
        endpoint="/v1/query/evidence:retrieve",
        query_mode="SINGLE_HOP_FACT",
        rewritten_query="测试",
        security_predicate=SecurityFilterPredicate("ORG_A", frozenset({"ROLE_ANALYST"})),
    )
    bundle = RawRecallBundle()
    await rt.retrieval.mod_3b.channel_a.locate_seeds_vector(plan, [0.1] * 1024, bundle)
    assert "ent_b38_old" not in bundle.seed_candidates
    assert "ent_b38_new" not in bundle.seed_candidates
    rt.storage.relational.search_graph_embeddings = orig_search_ge  # type: ignore[method-assign]

    # 2. Verify Channel B lexical executes BEFORE slow `embed_query_online` finishes!
    events: list[str] = []
    orig_embed = rt.spi_client.embed_query_online
    orig_b_exec = rt.retrieval.mod_3b.channel_b.execute

    async def _slow_embed(*args: Any, **kw: Any) -> list[float] | None:
        await asyncio.sleep(0.06)
        events.append("embed_done")
        return await orig_embed(*args, **kw)

    async def _tracked_b(*args: Any, **kw: Any) -> None:
        events.append("channel_b_started")
        await orig_b_exec(*args, **kw)

    rt.spi_client.embed_query_online = _slow_embed  # type: ignore[method-assign]
    rt.retrieval.mod_3b.channel_b.execute = _tracked_b  # type: ignore[method-assign]
    now_ms = int(time.time() * 1000)
    rctx = ReadRequestContext("tr_b38_p", "/v1/query/evidence:retrieve", "u1", "ORG_A", ["ROLE_ANALYST"], now_ms, now_ms + 2000)
    await rt.retrieval.mod_3b.recall_all_channels(rctx, plan)
    assert events.index("channel_b_started") < events.index("embed_done")


@pytest.mark.asyncio
async def test_b39_min_watermark_lsn_triggers_primary_fallback_on_resolve_traverse_and_snapshot_history() -> None:
    """Scenario (39) / Fix #29: min_watermark_lsn triggers REPLICA_FALLBACK on entities:resolve, subgraph:traverse, documents:hybrid, snapshot:history."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    rt.storage.relational.set_simulated_replica_lsn("0000000000000000000000000")  # type: ignore[attr-defined]
    req_lsn = encode_lsn_hex(1, "0/500", 1)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_res = await client.post(
            "/v1/query/entities:resolve",
            headers=_headers("ORG_A"),
            json={"min_watermark_lsn": req_lsn, "items": [{"mention_key": "m1", "name": "不存在公司"}]},
        )
        assert r_res.status_code == 200
        assert "REPLICA_FALLBACK" in r_res.json()["degraded_operators"]

        r_tr = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A"),
            json={"min_watermark_lsn": req_lsn, "start_entity_ids": ["ent_none"], "max_hops": 1},
        )
        assert r_tr.status_code == 200
        assert "REPLICA_FALLBACK" in r_tr.json()["degraded_operators"]

        r_dh = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_A"),
            json={"min_watermark_lsn": req_lsn, "query": "授信规定"},
        )
        assert r_dh.status_code == 200
        assert "REPLICA_FALLBACK" in r_dh.json()["degraded_operators"]

        r_sh = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_A"),
            json={"min_watermark_lsn": req_lsn, "entity_ids": ["ent_none"], "as_of_valid_date": "2025-01-01"},
        )
        assert r_sh.status_code == 200
        assert "REPLICA_FALLBACK" in r_sh.json()["degraded_operators"]


@pytest.mark.asyncio
async def test_b40_all_channels_storage_failure_returns_503_while_single_channel_fault_degrades_gracefully() -> None:
    """Scenario (40) / Fix #30: Total storage outage returns HTTP 503; single-channel failure in documents:hybrid degrades to surviving channel."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    md = "第一章 细则\n\n第一条 流动性覆盖率风控红线要求。\n".encode()
    uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b40.md", md)
    app = create_app(runtime=rt)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b40-doc"),
            json={
                "doc_id": "doc_b40",
                "doc_title": "流动性风险办法",
                "masked_doc_title": "办法",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": uri,
                "content_sha256": hashlib.sha256(md).hexdigest(),
            },
        )
        await rt.sync_once()

        # 1. Fail ONLY Channel C vector search in `documents:hybrid` -> Channel B lexical still returns 200 with chunks!
        orig_c = rt.retrieval.mod_3b.channel_c.execute

        async def _fail_c(*_a: Any, **_k: Any) -> None:
            raise ConnectionError("pgvector replica broken")

        rt.retrieval.mod_3b.channel_c.execute = _fail_c  # type: ignore[method-assign]
        r_partial = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_A"),
            json={"query": "流动性覆盖率风控红线"},
        )
        assert r_partial.status_code == 200
        assert len(r_partial.json()["chunks"]) >= 1

        # 2. Fail ALL channels (A, B, C) -> MUST return HTTP 503 STORAGE_OR_UPSTREAM_UNAVAILABLE!
        async def _fail_a(*_a: Any, **_k: Any) -> None:
            raise ConnectionError("Neo4j down")

        async def _fail_b(*_a: Any, **_k: Any) -> None:
            raise ConnectionError("Postgres down")

        rt.retrieval.mod_3b.channel_a.locate_seeds_symbolic = _fail_a  # type: ignore[method-assign]
        rt.retrieval.mod_3b.channel_b.execute = _fail_b  # type: ignore[method-assign]
        r_503 = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_A"),
            json={"query": "流动性覆盖率"},
        )
        assert r_503.status_code == 503
        assert r_503.json()["error"]["code"] == "STORAGE_OR_UPSTREAM_UNAVAILABLE"

        r_dh_503 = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_A"),
            json={"query": "流动性覆盖率"},
        )
        assert r_dh_503.status_code == 503
        rt.retrieval.mod_3b.channel_c.execute = orig_c  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_b41_postgres_read_pool_round_robin_ontology_ttl_cache_gin_pushdown_and_level2_parent_label() -> None:
    """Scenario (41) / Fix #37, #38, #39: Multi-replica round-robin, 60s ontology TTL cache, GIN `&&` SQL pushdown, and Level-2 parent_community_label."""
    class _RConn:
        def __init__(self, name: str) -> None:
            self.name = name
            self.sqls: list[str] = []

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            self.sqls.append(sql)
            if "FROM kb_ontology_schemas" in sql:
                return [
                    {
                        "ontology_version": "v1.0",
                        "rel_type": "GUARANTEES",
                        "allowed_subj_types": ["Company"],
                        "allowed_obj_types": ["Company"],
                        "exclusivity_policy": "NONE",
                        "ppr_edge_weight": 1.0,
                        "extract_json_schema": "{}",
                        "nli_hypothesis_tpl": "{subj_name}担保{obj_name}",
                        "is_active": True,
                        "updated_at": datetime.now(UTC),
                    }
                ]
            return []

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            self.sqls.append(sql)
            if "FROM kb_entities" in sql:
                return None
            return {"timeline_id": 1, "lsn": "0/100"}

    class _RPool:
        def __init__(self, name: str) -> None:
            self.conn = _RConn(name)
            self.hits = 0

        @asynccontextmanager
        async def acquire(self):
            self.hits += 1
            yield self.conn

    prim = _RPool("prim")
    rep1 = _RPool("rep1")
    rep2 = _RPool("rep2")
    store = PostgresRelationalStore(prim, [rep1, rep2])  # type: ignore[arg-type]

    # 1. Read helpers round-robin across rep1 and rep2 (0 hits on primary!)
    await store.get_documents_map(["d1"])
    await store.get_documents_map(["d2"])
    assert prim.hits == 0
    assert rep1.hits == 1 and rep2.hits == 1
    await store.resolve_entity_chain("ent_missing_on_replica")
    await store.find_entity_by_cert_hmac_ro("Company", "0" * 64)
    await store.find_entities_by_name_or_alias_ro("Company", "某公司")
    await store.list_chunks_by_doc_ro("doc_1", active_only=True)
    await store.find_documents_by_no_or_title_ro("沪发〔2026〕1号")
    assert prim.hits == 0

    # 2. Ontology rules cached for 60s TTL (second call hits 0 extra SQL queries)
    await store.list_active_ontology_rules()
    hits_after_first = rep1.hits + rep2.hits
    await store.list_active_ontology_rules()
    assert (rep1.hits + rep2.hits) == hits_after_first

    # 3. `search_communities` pushes GIN `&&` down into SQL
    await store.search_communities(["担保"], ["ent_1"], doc_categories=["POLICY"])
    all_rep_sqls = "\n".join([*rep1.conn.sqls, *rep2.conn.sqls])
    assert "keyword_tags && $1::text[]" in all_rep_sqls
    assert "core_entity_ids && $2::text[]" in all_rep_sqls

    # 4. Level-2 community hit in `documents:hybrid` carries Level-1 `parent_community_id` & `parent_community_label`
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    md = "第一章 担保总则\n\n第一条 集团对外担保审批标准与限额管理规定。\n".encode()
    uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b41.md", md)
    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b41-doc"),
            json={
                "doc_id": "doc_b41",
                "doc_title": "集团对外担保管理办法",
                "masked_doc_title": "担保办法",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": uri,
                "content_sha256": hashlib.sha256(md).hexdigest(),
            },
        )
        await rt.sync_once(run_leiden=True)
        r_dh = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_A"),
            json={"query": "对外担保审批标准有哪些规则", "doc_categories": ["POLICY"], "include_topic_communities": True},
        )
        assert r_dh.status_code == 200
        l2_hits = [c for c in r_dh.json()["matched_communities"] if c["community_level"] == 2]
        assert len(l2_hits) >= 1
        assert l2_hits[0]["parent_community_id"] is not None
        assert l2_hits[0]["parent_community_label"] is not None


@pytest.mark.asyncio
async def test_b42_followup_recall_caps_clue_detection_within_80ms_backfills_parent_and_expands_alias_refs() -> None:
    """Scenario (42) / Fix #40: Followup clue detection obeys 80ms hard cap, backfills parent_raw_text, and fusion expands CHUNK_ID:/DOC_ID: aliases."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone", query_followup_hard_timeout_ms=50))
    d_main = "第一章 主制度\n\n第一条 关联核查请同时查阅文号 银规〔2026〕33号 的细则。\n".encode()
    d_ref = "第一章 细则母章\n\n第一条 穿透式受益所有人核验标准细则。\n".encode()
    u_main = await rt.storage.objects.put_object("kb-raw-docs", "raw/b42_main.md", d_main)
    u_ref = await rt.storage.objects.put_object("kb-raw-docs", "raw/b42_ref.md", d_ref)

    app = create_app(runtime=rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b42-main"),
            json={
                "doc_id": "doc_b42_main",
                "doc_title": "主制度",
                "masked_doc_title": "主制度",
                "doc_no": "银规〔2026〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_main,
                "content_sha256": hashlib.sha256(d_main).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b42-ref"),
            json={
                "doc_id": "doc_b42_ref",
                "doc_title": "细则办法",
                "masked_doc_title": "细则办法",
                "doc_no": "银规〔2026〕33号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_ref,
                "content_sha256": hashlib.sha256(d_ref).hexdigest(),
            },
        )
        await rt.sync_once()

        # 1. Successful followup recall brings in `doc_b42_ref` WITH `parent_raw_text` backfilled!
        r_ok = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_A"),
            json={"query": "银规〔2026〕1号关联核查"},
        )
        assert r_ok.status_code == 200
        ref_hits = [c for c in r_ok.json()["chunks"] if c["doc_id"] == "doc_b42_ref"]
        assert len(ref_hits) >= 1
        assert ref_hits[0]["parent_raw_text"] is not None

        # 2. Add a REFERS_TO fact with empty `rel_props={}` -> `fusion_expander` resolves target via `DOC_ID:` alias!
        pol_main_eid = make_entity_id("PolicyDoc", doc_id="doc_b42_main")
        pol_ref_eid = make_entity_id("PolicyDoc", doc_id="doc_b42_ref")
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b42-empty-props-ref"),
            json={
                "batch_source": "GOV",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": pol_main_eid,
                        "obj_entity_id": pol_ref_eid,
                        "rel_type": "REFERS_TO",
                        "rel_props": {},
                        "valid_from": "2026-01-01",
                    }
                ],
            },
        )
        r_hyb = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_A"),
            json={"query": "银规〔2026〕1号", "doc_ids": ["doc_b42_main"], "expand_references": True},
        )
        assert r_hyb.status_code == 200
        assert any(
            c["doc_id"] == "doc_b42_ref" and c["expansion_source"] == "REFERS_TO_1HOP"
            for c in r_hyb.json()["chunks"]
        )

        # 2b. Verify `fusion_expander` never inserts unauthorized `DOC_ID:` chunks into `bundle.chunks_by_id`
        sec_ref_md = "第一章 机密内参\n\n第一条 严禁对外提供的内部风控参数。\n".encode()
        u_sec_ref = await rt.storage.objects.put_object("kb-raw-docs", "raw/b42_sec_ref.md", sec_ref_md)
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b42-sec-ref"),
            json={
                "doc_id": "doc_b42_sec_ref",
                "doc_title": "机密内参办法",
                "masked_doc_title": "内参",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_SECRET_AUDIT"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_sec_ref,
                "content_sha256": hashlib.sha256(sec_ref_md).hexdigest(),
            },
        )
        pol_sec_eid = make_entity_id("PolicyDoc", doc_id="doc_b42_sec_ref")
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b42-sec-ref-edge"),
            json={
                "batch_source": "GOV",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": pol_main_eid,
                        "obj_entity_id": pol_sec_eid,
                        "rel_type": "REFERS_TO",
                        "rel_props": {},
                        "valid_from": "2026-01-01",
                    }
                ],
            },
        )
        from kanonrag.retrieval.mod_3c_subgraph_ranker.fusion_expander import (
            expand_chunks_and_references,
        )

        main_chks = await rt.storage.relational.list_chunks_by_doc_ro("doc_b42_main", active_only=True)
        sec_chks = await rt.storage.relational.list_chunks_by_doc_ro("doc_b42_sec_ref", active_only=True)
        core_main = [c for c in main_chks if c.chunk_type != "DIRECTORY_NODE"]
        exp_bundle = RawRecallBundle(
            lexical_chunks=[(c, 1.0) for c in core_main],
            chunks_by_id={c.chunk_id: c for c in core_main},
        )
        ext_plan = QueryPlan(
            trace_id="tr_b42_iso",
            endpoint="/v1/query/documents:hybrid",
            query_mode="DOC_HYBRID",
            rewritten_query="银规〔2026〕1号",
            security_predicate=SecurityFilterPredicate("ORG_B", frozenset({"ROLE_ANALYST"})),
        )
        await expand_chunks_and_references(
            ext_plan,
            exp_bundle,
            core_main,
            {c.chunk_id: 0.02 for c in core_main},
            rt.storage.relational,
            expand_references=True,
        )
        assert all(sc.chunk_id not in exp_bundle.chunks_by_id for sc in sec_chks)

        # 3. Slow `_detect_novel_followup_clues` (>50ms hard cap) is cut off and marks `FOLLOWUP_RECALL` degraded!
        async def _slow_clues(*_a: Any, **_k: Any) -> list[str]:
            await asyncio.sleep(0.20)
            return ["银规〔2026〕33号"]

        rt.retrieval.mod_3c._detect_novel_followup_clues = _slow_clues  # type: ignore[method-assign]
        r_timeout = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_A"),
            json={"query": "银规〔2026〕1号关联核查"},
        )
        assert r_timeout.status_code == 200
        assert "FOLLOWUP_RECALL" in r_timeout.json()["degraded_operators"]
