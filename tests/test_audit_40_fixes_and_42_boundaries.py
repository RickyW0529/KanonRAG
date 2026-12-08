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

        # 6. Dual STRUCTURED_SYNC co-evidence (P0-1): ORG_A STRICT_ISOLATED structured quote/cell
        # + ORG_HQ PUBLIC_FULL structured batch without quote -> ORG_B NEVER sees ORG_A's quote/cell,
        # while ORG_A (with ROLE_SECRET_AUDIT) still receives its confidential quote/cell!
        r_s1 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b01-dual-struct-a"),
            json={
                "batch_source": "ORG_A_LEDGER",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_comp_huahai",
                        "obj_entity_id": "ent_comp_yuanhang",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-B01-DUAL-STRUCT",
                        "rel_props": {"amount": 3300},
                        "verbatim_quote": "ORG_A双结构化绝密批注：内部风险缓释金3300万",
                        "table_cell_ref": {"secret_ledger_row": 88},
                        "valid_from": "2026-02-10",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    }
                ],
            },
        )
        assert r_s1.status_code == 200
        r_s2 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_HQ", idem="b01-dual-struct-hq"),
            json={
                "batch_source": "HQ_PUB_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_comp_huahai",
                        "obj_entity_id": "ent_comp_yuanhang",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-B01-DUAL-STRUCT",
                        "rel_props": {"amount": 3300},
                        "valid_from": "2026-02-10",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_HQ"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_s2.status_code == 200

        # 7. REVIEW_APPROVED (chunk_id=None) + PUBLIC_FULL STRUCTURED_SYNC co-evidence (P0-1):
        # Must NEVER hit a bare `0 == 0` fallback leaking ORG_A's manual review quote to ORG_B!
        async with rt.storage.relational.transaction() as tx:
            rev_sec = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": "ent_comp_huahai",
                    "obj_entity_id": "ent_comp_yuanhang",
                    "rel_type": "GUARANTEES",
                    "external_biz_key": "G-B01-REV-COEV",
                    "rel_props": {"amount": 4400},
                    "verbatim_quote": "ORG_A人工复核绝密核查意见：禁止外传4400万",
                    "table_cell_ref": {"review_sheet": "R44"},
                    "valid_from": "2026-02-15",
                    "effective_visibility_tier": "STRICT_ISOLATED",
                    "owner_org_codes": ["ORG_A"],
                    "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                },
                nli_score=0.95,
                trigger_reason="MANUAL_ESCALATION",
            )
        r_rev_dec = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", idem="b01-rev-approve"),
            json={
                "review_id": rev_sec.review_id,
                "approve": True,
                "operator_id": "auditor_a",
                "reason": "verified_internal",
            },
        )
        assert r_rev_dec.status_code == 200
        r_rev_hq = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_HQ", idem="b01-rev-coev-hq"),
            json={
                "batch_source": "HQ_PUB_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_comp_huahai",
                        "obj_entity_id": "ent_comp_yuanhang",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-B01-REV-COEV",
                        "rel_props": {"amount": 4400},
                        "valid_from": "2026-02-15",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_HQ"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_rev_hq.status_code == 200
        await rt.sync_once()

        r_b_p01 = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", caller="ext-b-p01"),
            json={"query": "华海制造有限公司对外担保情况", "top_k_facts": 50},
        )
        assert r_b_p01.status_code == 200
        b_dual = next(
            f
            for f in r_b_p01.json()["verified_facts"]
            if f["rel_props"].get("amount") == 3300
        )
        assert b_dual["verbatim_quote"] is None
        assert b_dual["table_cell_ref"] is None
        b_revc = next(
            f
            for f in r_b_p01.json()["verified_facts"]
            if f["rel_props"].get("amount") == 4400
        )
        assert b_revc["verbatim_quote"] is None
        assert b_revc["table_cell_ref"] is None

        r_a_p01 = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_A", roles="ROLE_ANALYST,ROLE_SECRET_AUDIT", caller="int-a-p01"),
            json={"query": "华海制造有限公司对外担保情况", "top_k_facts": 50},
        )
        a_dual = next(
            f
            for f in r_a_p01.json()["verified_facts"]
            if f["rel_props"].get("amount") == 3300
        )
        assert a_dual["verbatim_quote"] == "ORG_A双结构化绝密批注：内部风险缓释金3300万"
        assert a_dual["table_cell_ref"] == {"secret_ledger_row": 88}
        a_revc = next(
            f
            for f in r_a_p01.json()["verified_facts"]
            if f["rel_props"].get("amount") == 4400
        )
        assert a_revc["verbatim_quote"] == "ORG_A人工复核绝密核查意见：禁止外传4400万"
        assert a_revc["table_cell_ref"] == {"review_sheet": "R44"}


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

        # Same-org PUBLIC_FULL doc referencing same-org CROSS_ORG_CLUE doc + SUPERSEDES (P0-3):
        # Edge visibility must be capped to CROSS_ORG_CLUE, and Table 8 FACT semantic_text MUST use masked_title!
        pub_ref_md = (
            f"第一章 公开衔接规则\n\n第一条 依照《{secret_title}》（沪控〔2026〕77号）第一条执行。\n"
        ).encode()
        pub_ref_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/b02_pub_ref.md", pub_ref_md)
        r_pub_ref = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b02-pub-ref-clue"),
            json={
                "doc_id": "doc_b02_pub_ref",
                "doc_title": "公开业务衔接通知",
                "masked_doc_title": "公开通知",
                "doc_no": "沪公〔2026〕88号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-10",
                "valid_from": "2026-02-10",
                "content_uri": pub_ref_uri,
                "content_sha256": hashlib.sha256(pub_ref_md).hexdigest(),
            },
        )
        assert r_pub_ref.status_code == 202

        r_sup_clue = await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_A", idem="b02-sup-clue"),
            json={
                "old_doc_id": "doc_b02_clue2",
                "new_doc_id": "doc_b02_pub_ref",
                "effective_end_date": "2026-03-01",
                "operator_id": "gov_a",
                "reason": "replace_with_public_notice",
            },
        )
        assert r_sup_clue.status_code == 200
        await rt.sync_once()

        for (tt, tid), grec in rt.storage.relational.graph_embeddings[mid].items():  # type: ignore[attr-defined]
            if tt == "FACT" and grec.is_active:
                assert secret_title not in grec.semantic_text
                assert "doc_b02_clue" not in grec.semantic_text

        pub_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_b02_pub_ref")
        sup_facts = [
            f
            for f in await rt.storage.relational.list_facts_for_entities_ro([pub_pol_eid], use_primary=True)
            if f.rel_type == "SUPERSEDES"
        ]
        assert len(sup_facts) == 1
        assert sup_facts[0].effective_visibility_tier == "CROSS_ORG_CLUE"
        assert sup_facts[0].owner_org_codes == ["ORG_A"]


@pytest.mark.asyncio
async def test_b03_cross_doc_reference_isolates_other_org_strict_isolated_policy() -> None:
    """Scenario (3) / Fix #3: Real _EXTERNAL_REF_RE verb ('依照《...》') blocks cross-org binding AND isolates same-org PUBLIC->STRICT edges + MOD-3C expansion."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    sec_doc_bytes = "第一章 绝密细则\n\n第一条 内部底线参数9999。\n".encode()
    # Use `依照《...》` which ACTUALLY matches `_EXTERNAL_REF_RE` (`详见|参见|依照|根据|按照|对`)!
    pub_org_b_bytes = "第一章 公开指引\n\n第一条 依照《内部绝密风控细则》（密发〔2026〕99号）第一条执行。\n".encode()
    pub_org_a_bytes = "第一章 本机构公开总则\n\n第一条 依照《内部绝密风控细则》（密发〔2026〕99号）第一条执行。\n".encode()
    u1 = await rt.storage.objects.put_object("kb-raw-docs", "raw/b03_sec.md", sec_doc_bytes)
    u2 = await rt.storage.objects.put_object("kb-raw-docs", "raw/b03_pub_b.md", pub_org_b_bytes)
    u3 = await rt.storage.objects.put_object("kb-raw-docs", "raw/b03_pub_a.md", pub_org_a_bytes)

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
                "content_sha256": hashlib.sha256(pub_org_b_bytes).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="b03-pub-same-org"),
            json={
                "doc_id": "doc_b03_pub_a",
                "doc_title": "本行公开通用总则",
                "masked_doc_title": "本行总则",
                "doc_no": "公发〔2026〕2号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-02",
                "valid_from": "2026-02-02",
                "content_uri": u3,
                "content_sha256": hashlib.sha256(pub_org_a_bytes).hexdigest(),
            },
        )
        await rt.sync_once()

        sec_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_b03_sec")
        sec_cls_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.entity_type == "Clause" and "DOC_ID:doc_b03_sec" in e.normalized_aliases
        )
        org_b_cls_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.entity_type == "Clause" and "DOC_ID:doc_b03_pub" in e.normalized_aliases
        )
        org_a_pub_cls_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.entity_type == "Clause" and "DOC_ID:doc_b03_pub_a" in e.normalized_aliases
        )

        # 1. Prove `_EXTERNAL_REF_RE` ACTUALLY matched ORG_B's `依照《...》` text and routed to an isolated PROVISIONAL entity!
        org_b_ref_facts = await rt.storage.relational.list_facts_for_entities_ro(
            [org_b_cls_eid], use_primary=True
        )
        assert len(org_b_ref_facts) == 1
        assert org_b_ref_facts[0].rel_type == "REFERS_TO"
        assert org_b_ref_facts[0].obj_entity_id not in {sec_pol_eid, sec_cls_eid}
        assert rt.storage.relational.entities[org_b_ref_facts[0].obj_entity_id].entity_status == "PROVISIONAL"  # type: ignore[attr-defined]

        # 2. Same-org ORG_A `PUBLIC_FULL -> STRICT_ISOLATED` reference edge MUST inherit `STRICT_ISOLATED` + `ROLE_SECRET_AUDIT`!
        org_a_ref_facts = await rt.storage.relational.list_facts_for_entities_ro(
            [org_a_pub_cls_eid], use_primary=True
        )
        assert len(org_a_ref_facts) == 1
        assert org_a_ref_facts[0].obj_entity_id == sec_cls_eid
        assert org_a_ref_facts[0].effective_visibility_tier == "STRICT_ISOLATED"
        assert org_a_ref_facts[0].owner_org_codes == ["ORG_A"]
        assert org_a_ref_facts[0].effective_acl_roles == ["ROLE_SECRET_AUDIT"]

        # 3. External ORG_B traversing or running `documents:hybrid` (`MOD-3C` reference expansion) NEVER sees the STRICT_ISOLATED edge or chunks!
        r_trav_b = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [org_a_pub_cls_eid], "max_hops": 2},
        )
        assert r_trav_b.status_code == 200
        assert r_trav_b.json()["verified_edges"] == []
        assert r_trav_b.json()["cross_org_clue_edges"] == []
        assert "doc_b03_sec" not in r_trav_b.text

        r_hyb_b = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"query": "本行公开通用总则 公发〔2026〕2号", "expand_references": True},
        )
        assert r_hyb_b.status_code == 200
        assert all(c["doc_id"] != "doc_b03_sec" for c in r_hyb_b.json()["chunks"])

        # Authorized ORG_A with ROLE_SECRET_AUDIT DOES expand into `doc_b03_sec`!
        r_hyb_a = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_A", roles="ROLE_ANALYST,ROLE_SECRET_AUDIT"),
            json={"query": "本行公开通用总则 公发〔2026〕2号", "expand_references": True},
        )
        assert r_hyb_a.status_code == 200
        assert any(c["doc_id"] == "doc_b03_sec" for c in r_hyb_a.json()["chunks"])

        # Verify `PostgresRelationalStore.query_reference_facts_for_entities` SQL also pushes down SecurityFilterPredicate!
        pg_captured: list[tuple[str, tuple[Any, ...]]] = []

        class _RefConn:
            async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
                pg_captured.append((sql, args))
                return []

        class _RefPool:
            @asynccontextmanager
            async def acquire(self):
                yield _RefConn()

        pg_rel = PostgresRelationalStore(_RefPool(), [])  # type: ignore[arg-type]
        await pg_rel.query_reference_facts_for_entities(
            [org_a_pub_cls_eid], SecurityFilterPredicate("ORG_B", frozenset({"ROLE_ANALYST"}))
        )
        assert len(pg_captured) == 1
        assert "STRICT_ISOLATED" in pg_captured[0][0]
        assert "owner_org_codes" in pg_captured[0][0]
        assert "effective_acl_roles" in pg_captured[0][0]
        assert pg_captured[0][1][1] == "ORG_B"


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

        # 5. P2-2: If TX-MAIN rolls back AFTER `check_before_commit`, retrying with the SAME `Idempotency-Key`
        # still honors the single-use override token, and only finalizes consumption after commit!
        batch_retry = {
            "batch_source": "SRC_B07",
            "source_channel": "STRUCTURED_SYNC",
            "default_authority_rank": 100,
            "entities": [],
            "facts": [
                {"subj_entity_id": "ent_p1", "obj_entity_id": "ent_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2026-01-01"},
                {"subj_entity_id": "ent_p2", "obj_entity_id": "ent_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2026-01-01"},
            ],
        }
        sha_retry = compute_request_sha256(batch_retry)
        retry_tok = sign_governance_override_token(
            "SRC_B07", cfg.governance_override_secret, request_sha256=sha_retry, nonce="nonce_b07_rollback_safe"
        )
        orig_tx_fn = rt.storage.relational.transaction
        fail_once = True

        @asynccontextmanager
        async def _fail_first_tx():
            nonlocal fail_once
            if fail_once:
                fail_once = False
                raise RuntimeError("simulated transient DB failure before TX-MAIN commit")
            async with orig_tx_fn() as tx:
                yield tx

        rt.storage.relational.transaction = _fail_first_tx  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", idem="b07-same-idem-retry", override_token=retry_tok),
                json=batch_retry,
            )
        rt.storage.relational.transaction = orig_tx_fn  # type: ignore[method-assign]
        # Same Idempotency-Key retry MUST succeed because `retry_tok` was only reserved, not finalized!
        r_retry_ok = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b07-same-idem-retry", override_token=retry_tok),
            json=batch_retry,
        )
        assert r_retry_ok.status_code == 200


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

    # Adjacent ASCII/fullwidth letter prefixes ("ID310104...", "No913100...", "CodeN13100...") MUST also be scrubbed (#31 / P1-4b)!
    glued_letters = scrub_sensitive_text(
        "查询ID31010419850618291X与No913100001234564821及CodeN13100001234564821的授信记录"
    )
    assert "19850618" not in glued_letters
    assert "12345648" not in glued_letters
    assert "查询ID310104********291X" in glued_letters
    assert "No913100********4821" in glued_letters
    assert "CodeN13100********4821" in glued_letters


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
    """Scenario (20) / Fix #8: Zero-change S-0 repush & S-1 suppressed low-rank records do NOT trip circuit breaker; Redis keys share one CRC16 slot."""
    cfg = KanonSettings(runtime_mode="standalone", write_breaker_coldstart_max_edges=1)
    assert cfg.write_breaker_coldstart_max_edges == 1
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

        # Prove `write_breaker_coldstart_max_edges=1` IS genuinely active: replacing 2 active edges with rank=100 trips 422!
        r_trip = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b20-real-trip"),
            json={
                "batch_source": "CB_B20",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {"subj_entity_id": "ent_b20_p3", "obj_entity_id": "ent_b20_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2025-06-01", "authority_rank": 100},
                    {"subj_entity_id": "ent_b20_p3", "obj_entity_id": "ent_b20_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2025-06-01", "authority_rank": 100},
                ],
            },
        )
        assert r_trip.status_code == 422
        assert r_trip.json()["error"]["code"] == "CIRCUIT_BREAKER_TRIPPED"

    # P1-6: Verify RedisStateStore uses `{batch_source}` Hash Tag so all 60 minute buckets hash to ONE Redis Cluster CRC16 slot!
    from kanonrag.storage.redis_cache.state_store import RedisStateStore

    def _redis_cluster_slot(key: str) -> int:
        # Redis Cluster CRC16-XMODEM over `{tag}` if non-empty tag between first `{` and next `}`, else full key
        lb = key.find("{")
        if lb != -1:
            rb = key.find("}", lb + 1)
            if rb != -1 and rb > lb + 1:
                key = key[lb + 1 : rb]
        crc = 0
        for b in key.encode("utf-8"):
            crc ^= b << 8
            for _ in range(8):
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
        return crc % 16384

    captured_mget_keys: list[str] = []
    captured_incr_keys: list[str] = []

    class _FakePipe:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a: object) -> None:
            return None

        def incrby(self, k: str, d: int) -> None:
            captured_incr_keys.append(k)

        def expire(self, k: str, ttl: int) -> None:
            return None

        async def execute(self) -> list[int]:
            return [3, 1]

    class _FakeRedis:
        def register_script(self, s: str) -> Any:
            return s

        async def mget(self, keys: list[str]) -> list[str | None]:
            captured_mget_keys.extend(keys)
            return ["1"] * len(keys)

        def pipeline(self, transaction: bool = False) -> _FakePipe:
            return _FakePipe()

    rstore = RedisStateStore(_FakeRedis())  # type: ignore[arg-type]
    mkeys = rt.mod_1a._breaker.recent_minute_keys()
    assert len(mkeys) == 60
    total_w = await rstore.get_breaker_window_sum("CB_B20", mkeys)
    assert total_w == 60
    await rstore.incr_breaker_bucket("CB_B20", mkeys[0], 3)
    assert all("{CB_B20}" in k for k in captured_mget_keys)
    assert captured_incr_keys == [f"breaker:chg:{{CB_B20}}:{mkeys[0]}"]
    slots = {_redis_cluster_slot(k) for k in [*captured_mget_keys, *captured_incr_keys]}
    assert len(slots) == 1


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

    # 3. P1-4a: Custom `entity_id` WITHOUT `cert_no` (even if caller passes `entity_status='VERIFIED'`)
    # AND re-upserting an existing `PROVISIONAL` entity WITHOUT `cert_no` MUST stay `PROVISIONAL`!
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client2:
        r_custom = await client2.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b25-custom-nocert"),
            json={
                "batch_source": "EXT_FEED",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 80,
                "entities": [
                    {
                        "entity_id": "ent_custom_nocert_co",
                        "entity_type": "Company",
                        "canonical_name": "无证自定义编码商行",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_custom_nocert_person",
                        "entity_type": "Person",
                        "canonical_name": "无证自定义自然人",
                    },
                    {
                        "entity_id": "ent_ver_bank",
                        "entity_type": "Company",
                        "canonical_name": "授信银行有限公司",
                        "risk_status": "关注",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_custom_nocert_person",
                        "obj_entity_id": "ent_custom_nocert_co",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2025-02-01",
                    }
                ],
            },
        )
        assert r_custom.status_code == 200
        # Attempt to promote existing PROVISIONAL `ent_custom_nocert_co` to VERIFIED without `cert_no`
        r_promote = await client2.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b25-promote-attempt"),
            json={
                "batch_source": "EXT_FEED",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 80,
                "entities": [
                    {
                        "entity_id": "ent_custom_nocert_co",
                        "entity_type": "Company",
                        "canonical_name": "无证自定义编码商行",
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_custom_nocert_co",
                        "obj_entity_id": "ent_ver_bank",
                        "rel_type": "GUARANTEES",
                        "valid_from": "2025-03-01",
                    }
                ],
            },
        )
        assert r_promote.status_code == 200

    emap25 = await rt.storage.relational.get_entities_by_ids(
        ["ent_custom_nocert_co", "ent_custom_nocert_person", "ent_ver_bank"], use_primary=True
    )
    assert emap25["ent_custom_nocert_co"].entity_status == "PROVISIONAL"
    assert emap25["ent_custom_nocert_person"].entity_status == "PROVISIONAL"
    # Existing VERIFIED entity WITH cert_no_hmac (`ent_ver_bank`) retains VERIFIED on cert-less attribute update!
    assert emap25["ent_ver_bank"].entity_status == "VERIFIED"
    assert emap25["ent_ver_bank"].risk_status == "关注"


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
    """Scenario (27) / Fix #35: Non-PENDING review ticket rejects second decision under new Idempotency-Key via HTTP gateway with 422."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    from kanonrag.core.domain.models import DocumentRecord

    now = datetime.now(UTC)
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
            candidate_json={
                "subj_name": "公司A",
                "subj_type": "Company",
                "obj_name": "公司B",
                "obj_type": "Company",
                "rel_type": "GUARANTEES",
            },
            nli_score=0.71,
            trigger_reason="NLI_GRAY_ZONE",
        )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r1 = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", idem="idem-b27-first"),
            json={
                "review_id": rev.review_id,
                "approve": False,
                "operator_id": "gov_1",
                "reason": "insufficient_evidence",
            },
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "REJECTED"

        # Same Idempotency-Key replays cached 200 response
        r1_replay = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", idem="idem-b27-first"),
            json={
                "review_id": rev.review_id,
                "approve": False,
                "operator_id": "gov_1",
                "reason": "insufficient_evidence",
            },
        )
        assert r1_replay.status_code == 200
        assert r1_replay.json()["status"] == "REJECTED"

        # Duplicate decision under a NEW Idempotency-Key MUST be rejected at HTTP gateway with 422!
        r2 = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", idem="idem-b27-second"),
            json={
                "review_id": rev.review_id,
                "approve": True,
                "operator_id": "gov_2",
                "reason": "late_override_attempt",
            },
        )
        assert r2.status_code == 422
        assert r2.json()["error"]["code"] == "DOMAIN_CONSTRAINT_VIOLATION"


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

    # P1-1a: >200 historical `< min_lsn` records on a catchup partition MUST NOT return `[]` early!
    import json as _json

    old_lsn = encode_lsn_hex(1, "0/5", 1)
    snap_min_lsn = encode_lsn_hex(1, "0/50", 1)
    new_lsn_1 = encode_lsn_hex(1, "0/51", 1)
    new_lsn_2 = encode_lsn_hex(1, "0/52", 1)
    stream_msgs = [
        _FakeMsg(
            i,
            _json.dumps(
                CdcEventEnvelope(
                    f"old_{i}",
                    "HEARTBEAT",
                    "0",
                    1,
                    "0/5",
                    1,
                    old_lsn,
                    False,
                    1000,
                    {},
                ).to_dict()
            ).encode(),
        )
        for i in range(450)
    ] + [
        _FakeMsg(
            450,
            _json.dumps(
                CdcEventEnvelope(
                    "delta_1",
                    "ENTITY_UPSERT",
                    "ent_d1",
                    1,
                    "0/51",
                    1,
                    new_lsn_1,
                    False,
                    2000,
                    {"entity_id": "ent_d1", "entity_type": "Company", "canonical_name": "D1", "entity_status": "VERIFIED"},
                ).to_dict()
            ).encode(),
        ),
        _FakeMsg(
            451,
            _json.dumps(
                CdcEventEnvelope(
                    "delta_2",
                    "ENTITY_UPSERT",
                    "ent_d2",
                    1,
                    "0/52",
                    1,
                    new_lsn_2,
                    False,
                    2001,
                    {"entity_id": "ent_d2", "entity_type": "Company", "canonical_name": "D2", "entity_status": "VERIFIED"},
                ).to_dict()
            ).encode(),
        ),
    ]
    catchup_c = created_consumers[-1]
    cu_cursor = 0

    async def _catchup_getmany(tp_arg: Any = None, max_records: int = 200, **_kw: Any) -> dict[Any, list[_FakeMsg]]:
        nonlocal cu_cursor
        if tp_arg is not None and tp_arg.partition != 0:
            return {}
        chunk = stream_msgs[cu_cursor : cu_cursor + max_records]
        cu_cursor += len(chunk)
        return {tp_arg: chunk} if chunk else {}

    catchup_c.getmany = _catchup_getmany  # type: ignore[method-assign]
    await bus.reset_consumer_group_to_lsn("cg-vector-catchup-v2", snap_min_lsn)
    cu_batch = await bus.poll_cdc_partition("cg-vector-catchup-v2", 0, max_records=200)
    assert [e.event_id for e in cu_batch] == ["delta_1", "delta_2"]
    assert await bus.poll_cdc_partition("cg-vector-catchup-v2", 0, max_records=200) == []

    # P1-1b: 64-partition normal consumer group sweep performs ONE bulk `getmany` instead of 64 x 25ms serial polls!
    bulk_getmany_calls = 0

    class _Bulk64Consumer(_FakeConsumer):
        def subscribe(self, topics: list[str], listener: Any = None) -> None:
            self.listener = listener
            self._assigned = {TopicPartition(topics[0], p) for p in range(64)}

        async def getmany(self, tp: Any = None, **_kw: Any) -> dict[Any, list[_FakeMsg]]:
            nonlocal bulk_getmany_calls
            bulk_getmany_calls += 1
            if bulk_getmany_calls == 1:
                ev63 = CdcEventEnvelope(
                    "e63", "HEARTBEAT", "63", 1, "0/60", 1, encode_lsn_hex(1, "0/60", 1), False, 3000, {}
                )
                return {TopicPartition("kb.cdc.events.v1", 63): [_FakeMsg(0, _json.dumps(ev63.to_dict()).encode())]}
            return {}

    monkeypatch.setattr("kanonrag.storage.kafka_s3.production_bus.AIOKafkaConsumer", _Bulk64Consumer)
    bus64 = KafkaEventBus("localhost:9092", num_partitions=64)
    got_63 = []
    for pid in range(64):
        res_p = await bus64.poll_cdc_partition("cg-vector-v1", pid, max_records=100)
        if pid == 63:
            got_63 = res_p
        else:
            assert res_p == []
    assert len(got_63) == 1 and got_63[0].event_id == "e63"
    assert bulk_getmany_calls == 1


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
        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b34-seed"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b34_1", "entity_type": "Company", "canonical_name": "换模企业一", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_b34_2", "entity_type": "Company", "canonical_name": "换模企业二", "cert_no": "913101009876548832"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_b34_1",
                        "obj_entity_id": "ent_b34_2",
                        "rel_type": "GUARANTEES",
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        assert r_seed.status_code == 200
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

    # P1-5 & P1-1: Drive `VectorModelSwitcher` over `PostgresRelationalStore` (primary + replica) + `KafkaEventBus`
    # with >200 `< snap_lsn` historical events + post-snapshot delta event, verifying:
    # 1) Stage 1 creates empty partitions (`build_indexes=False`), Stage 3 builds HNSW indexes AFTER Stage 2 backfill;
    # 2) Stage 2 reads ONLY from primary in `REPEATABLE READ` `readonly=True` (zero replica reads during backfill, zero `FOR UPDATE`);
    # 3) Single-connection `create_vector_model_partitions(..., build_indexes=True)` never deadlocks a 1-conn pool;
    # 4) Outbox SCN watermark parity (`CACHE 1` + committed `MAX(commit_scn)` on primary & replica).
    assert "CACHE 1" in ddl_sql

    pm_1conn_acquires = 0

    class _SingleConnPool:
        def __init__(self) -> None:
            self._sem = asyncio.Semaphore(1)

        @asynccontextmanager
        async def acquire(self):
            nonlocal pm_1conn_acquires
            await asyncio.wait_for(self._sem.acquire(), timeout=0.3)
            pm_1conn_acquires += 1
            try:
                yield _PmConn()
            finally:
                self._sem.release()

    pm_single = PostgresPartitionManager(_SingleConnPool())  # type: ignore[arg-type]
    await pm_single.create_vector_model_partitions("emb-single-conn", build_indexes=True)
    assert pm_1conn_acquires == 1

    pg_ops: list[tuple[str, str]] = []
    replica_reads_during_stage2 = 0
    upserted_graph_models: list[str] = []
    snap_hex_pg = encode_lsn_hex(1, "0/00000100", 0)
    delta_hex_pg = encode_lsn_hex(1, "0/00000105", 1)

    ent_row_pg = {
        "entity_id": "ent_pg_prov",
        "entity_type": "Company",
        "canonical_name": "主库快照待核验企业",
        "normalized_aliases": [],
        "cert_no_hmac": None,
        "cert_no_cipher": None,
        "cert_no_masked": None,
        "risk_status": "正常",
        "entity_status": "PROVISIONAL",
        "merged_into_id": None,
        "ver_tli": 1,
        "ver_lsn": "0/90",
        "ver_seq": 1,
        "created_at": datetime.now(UTC),
        "updated_at": datetime.now(UTC),
    }

    class _PgSwitchConn:
        def __init__(self, role: str) -> None:
            self.role = role

        @asynccontextmanager
        async def transaction(self, **kwargs: Any):
            pg_ops.append((self.role, f"TX:{kwargs}"))
            yield

        async def execute(self, sql: str, *args: Any) -> str:
            pg_ops.append((self.role, sql.strip()))
            if "INSERT INTO kb_graph_embeddings" in sql:
                upserted_graph_models.append(str(args[0]))
            return "INSERT 0 1"

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            pg_ops.append((self.role, sql.strip()))
            if "pg_control_checkpoint" in sql:
                return {"timeline_id": 1, "lsn": "0/100"}
            return None

        async def fetchval(self, sql: str, *args: Any) -> Any:
            pg_ops.append((self.role, sql.strip()))
            if "kb_outbox_events" in sql:
                return 42
            return 0

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            nonlocal replica_reads_during_stage2
            assert "FOR UPDATE" not in sql, f"Unexpected FOR UPDATE in read-only switch/reconcile SQL: {sql}"
            pg_ops.append((self.role, sql.strip()))
            if self.role == "replica" and pg_switcher.current_stage and pg_switcher.current_stage.value == "SNAPSHOT_BACKFILL":
                replica_reads_during_stage2 += 1
            if "FROM kb_entities" in sql and "entity_id > $1" in sql:
                return [ent_row_pg] if args[0] == "" else []
            if "FROM kb_entities WHERE entity_id = ANY" in sql:
                return [ent_row_pg] if "ent_pg_prov" in (args[0] or []) else []
            return []

    class _PgSwitchPool:
        def __init__(self, role: str) -> None:
            self.role = role

        @asynccontextmanager
        async def acquire(self):
            yield _PgSwitchConn(self.role)

    pg_store_sw = PostgresRelationalStore(
        _PgSwitchPool("primary"),  # type: ignore[arg-type]
        [_PgSwitchPool("replica")],  # type: ignore[arg-type]
        cdc_mode="pg_logical",
    )
    pg_settings = KanonSettings(runtime_mode="standalone", sync_cdc_partitions=2, sync_reconcile_bucket_count=4)
    pg_bus = create_standalone_storage_bundle(num_partitions=2)

    # Also test KafkaEventBus catchup with 250 `< snap_lsn` events + 1 `>= snap_lsn` event inside VectorModelSwitcher!
    import json as _json2

    class _SwMsg:
        def __init__(self, offset: int, value: bytes) -> None:
            self.offset = offset
            self.value = value

    old_sw_lsn = encode_lsn_hex(1, "0/00000010", 1)
    p0_msgs = [
        _SwMsg(
            i,
            _json2.dumps(
                CdcEventEnvelope(f"sw_old_{i}", "HEARTBEAT", "0", 1, "0/10", 1, old_sw_lsn, False, 1000, {}).to_dict()
            ).encode(),
        )
        for i in range(250)
    ] + [
        _SwMsg(
            250,
            _json2.dumps(
                CdcEventEnvelope(
                    "sw_delta_new",
                    "ENTITY_UPSERT",
                    "ent_pg_delta",
                    1,
                    "0/105",
                    1,
                    delta_hex_pg,
                    False,
                    2000,
                    {
                        "entity_id": "ent_pg_delta",
                        "entity_type": "Company",
                        "canonical_name": "增量追赶企业",
                        "entity_status": "VERIFIED",
                    },
                ).to_dict()
            ).encode(),
        )
    ]

    class _SwCatchupConsumer:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self._assigned: set[Any] = set()
            self._pos = {0: 0, 1: 0}

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        def assign(self, parts: list[Any]) -> None:
            self._assigned = set(parts)

        def assignment(self) -> set[Any]:
            return self._assigned

        async def seek_to_beginning(self, tp: Any) -> None:
            self._pos[tp.partition] = 0

        def seek(self, tp: Any, off: int) -> None:
            self._pos[tp.partition] = off

        async def offsets_for_times(self, ts_map: dict[Any, int]) -> dict[Any, Any]:
            return {}

        async def getmany(self, tp: Any = None, max_records: int = 200, **_kw: Any) -> dict[Any, list[_SwMsg]]:
            if tp is None or tp.partition != 0:
                return {}
            cur = self._pos[0]
            sl = p0_msgs[cur : cur + max_records]
            self._pos[0] = cur + len(sl)
            return {tp: sl} if sl else {}

    orig_aiokafka_c = __import__(
        "kanonrag.storage.kafka_s3.production_bus", fromlist=["AIOKafkaConsumer"]
    ).AIOKafkaConsumer
    __import__(
        "kanonrag.storage.kafka_s3.production_bus", fromlist=["AIOKafkaConsumer"]
    ).AIOKafkaConsumer = _SwCatchupConsumer
    try:
        kbus_sw = KafkaEventBus("localhost:9092", num_partitions=2)
        wm_ctrl = WatermarkController(pg_settings, pg_bus.cache)
        from kanonrag.synchronization.mod_2b_view_sync.vector_consumer import DualVectorConsumer
        from kanonrag.synchronization.mod_2c_reconciler.reconciler import BucketReconciler

        vcons_sw = DualVectorConsumer(pg_settings, kbus_sw, pg_store_sw, rt.spi_client, wm_ctrl)
        disp_sw = Mod2ACdcDispatcher(pg_settings, pg_store_sw, kbus_sw)
        comm_sw = TopicCommunityBuilder(pg_store_sw)
        rec_sw = BucketReconciler(pg_settings, pg_store_sw, pg_bus.graph, pg_bus.cache, disp_sw, comm_sw)
        pg_switcher = VectorModelSwitcher(pg_settings, pg_store_sw, kbus_sw, rt.spi_client, vcons_sw, rec_sw)
        sw_res = await pg_switcher.switch_to_model("emb-pg-v3", backfill_page_size=1)
    finally:
        __import__(
            "kanonrag.storage.kafka_s3.production_bus", fromlist=["AIOKafkaConsumer"]
        ).AIOKafkaConsumer = orig_aiokafka_c

    assert sw_res["snapshot_lsn_hex"] == snap_hex_pg
    assert replica_reads_during_stage2 == 0
    # Stage 1 PARTITION OF precedes Stage 2 INSERT INTO kb_graph_embeddings, which precedes Stage 3 USING hnsw!
    sql_seq = [s for _, s in pg_ops]
    part_idx = next(i for i, s in enumerate(sql_seq) if "PARTITION OF kb_chunk_embeddings" in s)
    backfill_idx = next(i for i, s in enumerate(sql_seq) if "INSERT INTO kb_graph_embeddings" in s)
    hnsw_idx = next(i for i, s in enumerate(sql_seq) if "USING hnsw" in s)
    assert part_idx < backfill_idx < hnsw_idx
    # Both Stage 2 snapshot entity (`ent_pg_prov`) AND Stage 4 post-250-old-events delta (`ent_pg_delta`) were embedded!
    assert upserted_graph_models.count("emb-pg-v3") == 2

    # Verify outbox SCN parity between primary and replica (`MAX(commit_scn) == 42` -> identical LSN!)
    pg_outbox_store = PostgresRelationalStore(
        _PgSwitchPool("primary"),  # type: ignore[arg-type]
        [_PgSwitchPool("replica")],  # type: ignore[arg-type]
        cdc_mode="outbox",
    )
    await pg_outbox_store.refresh_lsn_watermarks(min_interval_ms=0)
    assert pg_outbox_store.current_flush_lsn_hex() == pg_outbox_store.replica_replay_lsn_hex()
    assert pg_outbox_store.current_flush_lsn_hex() != ZERO_LSN_HEX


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
    c1 = next(
        c
        for c in await rt.storage.relational.list_chunks_by_doc_ro("doc_b35_1")
        if c.chunk_type == "CLAUSE_BODY"
    )
    c2 = next(
        c
        for c in await rt.storage.relational.list_chunks_by_doc_ro("doc_b35_2")
        if c.chunk_type == "CLAUSE_BODY"
    )

    observed_leiden_weights: list[list[float]] = []
    orig_run_leiden = builder._run_leiden_partition

    def _spy_leiden(num_nodes: int, edges: list[tuple[int, int]], weights: list[float], gamma: float) -> list[list[int]]:
        observed_leiden_weights.append(list(weights))
        return orig_run_leiden(num_nodes, edges, weights, gamma)

    builder._run_leiden_partition = _spy_leiden  # type: ignore[method-assign]
    rt.storage.relational.last_tx_ops_log.clear()  # type: ignore[attr-defined]

    lsn = encode_lsn_hex(1, "0/500", 1)
    await builder.mount_chunk_incremental(
        {"chunk_id": c1.chunk_id, "chunk_type": c1.chunk_type, "doc_category": "POLICY", "section_path": "甲", "tsv_tokens": c1.tsv_tokens},
        lsn,
    )
    await builder.mount_chunk_incremental(
        {"chunk_id": c2.chunk_id, "chunk_type": c2.chunk_type, "doc_category": "POLICY", "section_path": "乙", "tsv_tokens": c2.tsv_tokens},
        lsn,
    )
    # P1-5: `mount_chunk_incremental` did NOT open a write transaction!
    assert rt.storage.relational.last_tx_ops_log == []  # type: ignore[attr-defined]
    # P2-1: Cross-doc `SUPPLEMENTS`/`REFERS_TO` chunk-to-chunk edge weight MUST be `1.0` per SPEC-006 §3.2!
    assert len(observed_leiden_weights) >= 1
    assert 1.0 in observed_leiden_weights[0]
    assert all(w <= 2.0 for w in observed_leiden_weights[0])
    # Only two chunks (0, 1) and PolicyDoc/Clause entities exist; the direct chunk (0, 1) edge weight must be 1.0!
    l1_comms = await rt.storage.relational.list_active_communities(doc_category="POLICY", level=1)
    assert any(c1.chunk_id in cm.member_chunk_ids and c2.chunk_id in cm.member_chunk_ids for cm in l1_comms)

    # Verify exact `1.0` weight on `(chunk_1, chunk_2)` when no shared entity edge exists + P2-1 dynamic ontology + P2-3 Neo4j union index
    rt.storage.relational.ontology_rules["CONTROLS_ACTUAL"] = OntologySchemaRule(  # type: ignore[attr-defined]
        ontology_version="v1.1",
        rel_type="CONTROLS_ACTUAL",
        allowed_subj_types=["Person", "Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="TARGET_EXCLUSIVE",
        ppr_edge_weight=1.0,
        extract_json_schema={"type": "object"},
        nli_hypothesis_tpl="{subj_name}实际控制{obj_name}。",
        is_active=True,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client2:
        r_dyn = await client2.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="b35-dyn-rel"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_b35_ctrl_p", "entity_type": "Person", "canonical_name": "实控人张某", "cert_no": "31010419800101291X"},
                    {"entity_id": "ent_b35_ctrl_c", "entity_type": "Company", "canonical_name": "被控实业有限公司", "cert_no": "913100001234564821"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_b35_ctrl_p",
                        "obj_entity_id": "ent_b35_ctrl_c",
                        "rel_type": "CONTROLS_ACTUAL",
                        "valid_from": "2026-01-01",
                    }
                ],
            },
        )
        assert r_dyn.status_code == 200
        await rt.sync_once()
        r_trav_dyn = await client2.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A"),
            json={"start_entity_ids": ["ent_b35_ctrl_p"], "max_hops": 1, "rel_types": ["CONTROLS_ACTUAL"]},
        )
        assert r_trav_dyn.status_code == 200
        assert len(r_trav_dyn.json()["verified_edges"]) == 1
        assert r_trav_dyn.json()["verified_edges"][0]["rel_type"] == "CONTROLS_ACTUAL"

        # Cypher injection in `rel_types` is rejected at schema validation (400)!
        r_inj = await client2.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A"),
            json={"start_entity_ids": ["ent_b35_ctrl_p"], "max_hops": 1, "rel_types": ["LEGAL_REP_OF]->() DETACH DELETE n //"]},
        )
        assert r_inj.status_code == 400

    # P2-3: Neo4j wildcard active-edge purge MUST specify relationship union `:LEGAL_REP_OF|...|CONTROLS_ACTUAL` to hit indexes!
    from kanonrag.storage.neo4j.graph_store import Neo4jGraphStore

    neo_cyphers: list[str] = []

    class _NeoRes35:
        async def single(self) -> dict[str, Any]:
            return {"ok": 1}

    class _NeoDrv35:
        @asynccontextmanager
        async def session(self, **_kw: Any):
            class _S:
                async def run(self, cyp: str, **_p: Any) -> _NeoRes35:
                    neo_cyphers.append(cyp)
                    return _NeoRes35()

            yield _S()

    neo_store = Neo4jGraphStore(_NeoDrv35())  # type: ignore[arg-type]
    await neo_store.apply_fact_upsert(
        {
            "fact_id": "fct_dyn_35",
            "subj_entity_id": "ent_b35_ctrl_p",
            "obj_entity_id": "ent_b35_ctrl_c",
            "rel_type": "CONTROLS_ACTUAL",
            "valid_from": "2026-01-01",
            "effective_visibility_tier": "PUBLIC_FULL",
        },
        encode_lsn_hex(1, "0/600", 1),
    )
    await neo_store.apply_fact_archive({"fact_id": "fct_dyn_35", "rel_type": "*"}, encode_lsn_hex(1, "0/601", 1))
    assert "OPTIONAL MATCH ()-[r_act:LEGAL_REP_OF|" in neo_cyphers[-1]
    assert "CONTROLS_ACTUAL" in neo_cyphers[-1]
    assert "OPTIONAL MATCH ()-[r_act {fact_id: $fact_id}]->()" not in neo_cyphers[-1]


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

    # GW-WRITE `/healthz` returns 200 even when Redis `get_dual_watermarks()` (the REAL method called by `/healthz`!) raises!
    w_rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone", gateway_role="write"))
    wm_probe_calls = 0

    async def _dead_get_dual_watermarks() -> tuple[str, str]:
        nonlocal wm_probe_calls
        wm_probe_calls += 1
        raise ConnectionError("Redis unreachable")

    w_rt.storage.cache.get_dual_watermarks = _dead_get_dual_watermarks  # type: ignore[method-assign]
    w_app = create_app(runtime=w_rt)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=w_app), base_url="http://w") as wclient:
        rh = await wclient.get("/healthz")
        assert rh.status_code == 200
        assert wm_probe_calls == 1
        assert rh.json()["graph_lsn"] == ZERO_LSN_HEX
        assert rh.json()["doc_lsn"] == ZERO_LSN_HEX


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

    # P1-3: Dual concurrent `replay_spillover_to_db` coroutines (across two separate processor instances!)
    # + concurrent mid-flight appends MUST produce ZERO duplicate DB insert attempts and ZERO lost lines!
    spill_dual = tmp_path / "audit_dual_replay.jsonl"
    cfg_dual = KanonSettings(runtime_mode="standalone", audit_spillover_path=str(spill_dual))
    mem_dual = create_standalone_storage_bundle()
    replayer_1 = AuditAndSessionPostProcessor(cfg_dual, mem_dual.relational, mem_dual.cache)
    replayer_2 = AuditAndSessionPostProcessor(cfg_dual, mem_dual.relational, mem_dual.cache)

    for i in range(20):
        replayer_1._spillover_to_disk(_mk_rec(f"dual_init_{i}"))

    raw_inserted_trace_ids: list[str] = []
    orig_dual_insert = mem_dual.relational.insert_audit_logs
    append_counter = 0

    async def _slow_dual_insert(batch: list[AuditLogRecord]) -> None:
        nonlocal append_counter
        raw_inserted_trace_ids.extend(r.trace_id for r in batch)
        await asyncio.sleep(0.03)
        if append_counter < 5:
            replayer_2._spillover_to_disk(_mk_rec(f"dual_live_{append_counter}"))
            append_counter += 1
        await orig_dual_insert(batch)

    mem_dual.relational.insert_audit_logs = _slow_dual_insert  # type: ignore[method-assign]
    c1_cnt, c2_cnt = await asyncio.gather(
        replayer_1.replay_spillover_to_db(max_items=12),
        replayer_2.replay_spillover_to_db(max_items=12),
    )
    assert c1_cnt + c2_cnt >= 20
    while spill_dual.exists():
        await asyncio.gather(
            replayer_1.replay_spillover_to_db(max_items=10),
            replayer_2.replay_spillover_to_db(max_items=10),
        )
    expected_dual = {f"dual_init_{i}" for i in range(20)} | {f"dual_live_{j}" for j in range(append_counter)}
    # ZERO duplicate DB writes across concurrent replayers AND ZERO lost lines!
    assert len(raw_inserted_trace_ids) == len(set(raw_inserted_trace_ids))
    assert set(raw_inserted_trace_ids) == expected_dual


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


# ==============================================================================
# Group 6: Dedicated Regression Suites for P0-2, P0-4, and P1-2
# ==============================================================================


@pytest.mark.asyncio
async def test_p0_2_gateway_never_grabs_cdc_leader_lock_and_multi_worker_holds_session_lock_across_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-2 (#11/#24): GW-READ/GW-WRITE never acquire PG advisory locks; `_run_worker_cli` & `serve --with-workers` hold persistent session locks across Kafka publish & ack."""
    from kanonrag.cli import _run_worker_cli

    held_locks: dict[int, int] = {}
    outbox_rows = [
        {
            "created_date": date.today(),
            "event_id": 1,
            "commit_scn": 1,
            "tx_op_seq": 1,
            "routing_key": "ent_lock_1",
            "event_type": "ENTITY_UPSERT",
            "payload": {
                "entity_id": "ent_lock_1",
                "entity_type": "Company",
                "canonical_name": "锁测试企业一",
                "entity_status": "VERIFIED",
            },
        },
        {
            "created_date": date.today(),
            "event_id": 2,
            "commit_scn": 2,
            "tx_op_seq": 1,
            "routing_key": "ent_lock_2",
            "event_type": "ENTITY_UPSERT",
            "payload": {
                "entity_id": "ent_lock_2",
                "entity_type": "Company",
                "canonical_name": "锁测试企业二",
                "entity_status": "VERIFIED",
            },
        },
    ]
    cursor_db: dict[str, tuple[int, int]] = {}

    class _AdvisoryConn:
        _next_pid = 100

        def __init__(self) -> None:
            _AdvisoryConn._next_pid += 1
            self.pid = _AdvisoryConn._next_pid
            self.closed = False

        def is_closed(self) -> bool:
            return self.closed

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "pg_try_advisory_lock" in sql:
                lk = int(args[0])
                owner = held_locks.get(lk)
                if owner is None or owner == self.pid:
                    held_locks[lk] = self.pid
                    return True
                return False
            if "pg_stat_activity" in sql:
                return None
            return None

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            if "FROM kb_outbox_consumer_cursor" in sql:
                sid = str(args[0])
                if sid in cursor_db:
                    return {"last_scn": cursor_db[sid][0], "last_seq": cursor_db[sid][1]}
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if "FROM kb_outbox_events" in sql:
                last_scn, last_seq, lim = int(args[0]), int(args[1]), int(args[2])
                return [
                    r
                    for r in outbox_rows
                    if (r["commit_scn"], r["tx_op_seq"]) > (last_scn, last_seq)
                ][:lim]
            return []

        async def execute(self, sql: str, *args: Any) -> str:
            if "pg_advisory_unlock" in sql:
                lk = int(args[0])
                if held_locks.get(lk) == self.pid:
                    held_locks.pop(lk, None)
            elif "INSERT INTO kb_outbox_consumer_cursor" in sql:
                cursor_db[str(args[0])] = (int(args[1]), int(args[2]))
            return "OK"

    class _AdvisoryPool:
        @asynccontextmanager
        async def acquire(self):
            c = _AdvisoryConn()
            try:
                yield c
            finally:
                c.closed = True
                for lk, owner in list(held_locks.items()):
                    if owner == c.pid:
                        held_locks.pop(lk, None)

    pool = _AdvisoryPool()

    # 1. Verify production GW-READ / GW-WRITE (`enable_background_workers=False`) NEVER grab the advisory lock!
    prod_cfg = KanonSettings(
        runtime_mode="production",
        gateway_role="write",
        sync_cdc_partitions=4,
        kms_cert_hmac_key_hex="22" * 32,
        kms_cert_aes_key_hex="33" * 32,
        governance_override_secret="prod-secret-p02-xyz",
    )

    async def _fake_build_prod(cfg: KanonSettings):
        b = create_standalone_storage_bundle(num_partitions=cfg.sync_cdc_partitions)
        sc = OutboxGapBarrierScanner(pool)  # type: ignore[arg-type]
        return b, [sc], sc

    monkeypatch.setattr("kanonrag.app.build_production_storage_bundle", _fake_build_prod)
    monkeypatch.setattr("kanonrag.cli.build_production_storage_bundle", _fake_build_prod)
    monkeypatch.setattr("kanonrag.app.DualModelConnectionPools", lambda _url: None)

    gw_app = create_app(settings=prod_cfg, enable_background_workers=False)
    async with gw_app.router.lifespan_context(gw_app):
        # While GW-WRITE is alive and serving, lock 90481002 MUST be completely free!
        assert held_locks == {}
        # A standalone CLI worker running concurrently while GW-WRITE is up MUST acquire leadership & drain events!
        worker_summary = await _run_worker_cli(prod_cfg, once=True)
        assert worker_summary is not None
        assert int(worker_summary["cdc_dispatched"]) == 2
    assert held_locks == {}
    cursor_db.clear()

    # 2. Verify two concurrent workers with slow Kafka publishing NEVER double-pull or prematurely unlock before `ack_dispatched`!
    shared_bus = create_standalone_storage_bundle(num_partitions=4)
    published_ids: list[str] = []
    orig_pub = shared_bus.bus.publish_cdc_event

    async def _slow_kafka_pub(pid: int, env: CdcEventEnvelope) -> None:
        # Yield to event loop BEFORE ack_dispatched so Worker 2 runs mid-flight!
        await asyncio.sleep(0.03)
        if env.event_type != "HEARTBEAT":
            published_ids.append(env.routing_key)
        await orig_pub(pid, env)

    shared_bus.bus.publish_cdc_event = _slow_kafka_pub  # type: ignore[method-assign]
    sc_1 = OutboxGapBarrierScanner(pool, state_cache=shared_bus.cache)  # type: ignore[arg-type]
    sc_2 = OutboxGapBarrierScanner(pool, state_cache=shared_bus.cache)  # type: ignore[arg-type]
    assert await sc_1.start_leader_session() is True
    assert await sc_2.start_leader_session() is False

    w_cfg = KanonSettings(runtime_mode="standalone", sync_cdc_partitions=4)
    disp_1 = Mod2ACdcDispatcher(w_cfg, shared_bus.relational, shared_bus.bus, outbox_scanner=sc_1)
    disp_2 = Mod2ACdcDispatcher(w_cfg, shared_bus.relational, shared_bus.bus, outbox_scanner=sc_2)

    d1, d2 = await asyncio.gather(
        disp_1.poll_and_dispatch_once(limit=10),
        disp_2.poll_and_dispatch_once(limit=10),
    )
    assert (d1, d2) == (2, 0)
    assert published_ids == ["ent_lock_1", "ent_lock_2"]
    # Non-leader disp_2 MUST emit 0 heartbeats!
    assert await disp_2.emit_idle_heartbeats(force_all=True) == 0
    await sc_1.close()
    await sc_2.close()


@pytest.mark.asyncio
async def test_p0_4_idle_heartbeats_never_advance_past_uncommitted_gap_or_undrained_backlog() -> None:
    """P0-4 (#11/#24/#26/#29): `emit_idle_heartbeats` pauses during `<3000ms` gap wait or undrained batch limit, and uses `safe_dispatched_lsn_hex` rather than primary `current_flush_lsn_hex()`."""
    gap_active = True
    outbox_rows: list[dict[str, Any]] = [
        {
            "created_date": date.today(),
            "event_id": 1,
            "commit_scn": 1,
            "tx_op_seq": 1,
            "routing_key": "ent_1",
            "event_type": "ENTITY_UPSERT",
            "payload": {"entity_id": "ent_1"},
        },
        # SCN=2 is still uncommitted in an active PG transaction; SCN=3 committed early!
        {
            "created_date": date.today(),
            "event_id": 3,
            "commit_scn": 3,
            "tx_op_seq": 1,
            "routing_key": "ent_3",
            "event_type": "ENTITY_UPSERT",
            "payload": {"entity_id": "ent_3"},
        },
    ]

    class _GapConn:
        def is_closed(self) -> bool:
            return False

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "pg_try_advisory_lock" in sql:
                return True
            if "pg_stat_activity" in sql:
                return 1 if gap_active else None
            return None

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            last_scn, last_seq, lim = int(args[0]), int(args[1]), int(args[2])
            rows = [
                r
                for r in sorted(outbox_rows, key=lambda x: (x["commit_scn"], x["tx_op_seq"]))
                if (r["commit_scn"], r["tx_op_seq"]) > (last_scn, last_seq)
            ]
            return rows[:lim]

        async def execute(self, sql: str, *args: Any) -> str:
            return "OK"

    class _GapPool:
        @asynccontextmanager
        async def acquire(self):
            yield _GapConn()

    bundle = create_standalone_storage_bundle(num_partitions=4)
    # Simulate primary `current_flush_lsn_hex()` WAY ahead at SCN=50!
    inflated_primary_lsn = encode_lsn_hex(1, 50, 0xFFFFF)
    bundle.relational._flush_lsn_hex = inflated_primary_lsn  # type: ignore[attr-defined]

    scanner = OutboxGapBarrierScanner(_GapPool(), gap_timeout_ms=3000, state_cache=bundle.cache)  # type: ignore[arg-type]
    await scanner.start_leader_session()
    cfg = KanonSettings(runtime_mode="standalone", sync_cdc_partitions=4)
    disp = Mod2ACdcDispatcher(cfg, bundle.relational, bundle.bus, outbox_scanner=scanner)

    # 1. Poll 1: SCN=1 is dispatched, then scanner hits `<3000ms` gap at SCN=2 -> `is_drained` MUST be False!
    d1 = await disp.poll_and_dispatch_once(limit=10)
    assert d1 == 1
    assert scanner.is_drained is False
    # `emit_idle_heartbeats` MUST return 0 and NEVER broadcast `inflated_primary_lsn`!
    assert await disp.emit_idle_heartbeats(force_all=True) == 0

    # 2. SCN=2 commits + SCN=4, 5 arrive -> poll with `limit=2` dispatches SCN=2, 3 (`len(rows) == limit` -> backlog remains!)
    gap_active = False
    outbox_rows.extend(
        [
            {"created_date": date.today(), "event_id": 2, "commit_scn": 2, "tx_op_seq": 1, "routing_key": "ent_2", "event_type": "ENTITY_UPSERT", "payload": {"entity_id": "ent_2"}},
            {"created_date": date.today(), "event_id": 4, "commit_scn": 4, "tx_op_seq": 1, "routing_key": "ent_4", "event_type": "ENTITY_UPSERT", "payload": {"entity_id": "ent_4"}},
            {"created_date": date.today(), "event_id": 5, "commit_scn": 5, "tx_op_seq": 1, "routing_key": "ent_5", "event_type": "ENTITY_UPSERT", "payload": {"entity_id": "ent_5"}},
        ]
    )
    d2 = await disp.poll_and_dispatch_once(limit=2)
    assert d2 == 2
    assert scanner.is_drained is False
    assert await disp.emit_idle_heartbeats(force_all=True) == 0

    # 3. Drain remaining SCN=4, 5 with `limit=10` (`len(rows)=2 < 10`, no gap, acked -> `is_drained == True`!)
    d3 = await disp.poll_and_dispatch_once(limit=10)
    assert d3 == 2
    assert scanner.is_drained is True
    hb_sent = await disp.emit_idle_heartbeats(force_all=True)
    assert hb_sent == 4
    expected_safe_lsn = encode_lsn_hex(1, 5, 1)
    assert scanner.safe_dispatched_lsn_hex == expected_safe_lsn
    for p in range(4):
        last_ev = bundle.bus.partitions[p][-1]  # type: ignore[attr-defined]
        assert last_ev.event_type == "HEARTBEAT"
        # Heartbeat MUST carry `safe_dispatched_lsn_hex` (SCN=5), NEVER `inflated_primary_lsn` (SCN=50)!
        assert last_ev.lsn_hex == expected_safe_lsn
        assert last_ev.lsn_hex < inflated_primary_lsn
    await scanner.close()


@pytest.mark.asyncio
async def test_p1_2_doc_parse_crash_before_ack_preserves_offset_and_recovers_stalled_parsing_docs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2 (#9/#16/#19): `poll_doc_parse_tasks` never commits before `ack_doc_parse_task`; stalled `PARSING` docs (>10min) are recovered."""
    import json as _json3

    from aiokafka import TopicPartition

    class _DocMsg:
        def __init__(self, offset: int, value: bytes) -> None:
            self.offset = offset
            self.value = value

    doc_tp = TopicPartition("kb.doc.parse.v1", 0)
    committed_offsets: list[dict[Any, int]] = []
    sought_offsets: list[tuple[Any, int]] = []
    doc_stream = [
        _DocMsg(
            7,
            _json3.dumps(
                {
                    "doc_id": "doc_p12_crash",
                    "content_uri": "s3://kb-raw-docs/raw/p12.md",
                    "content_sha256": "",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "trace_id": "tr_p12",
                }
            ).encode(),
        )
    ]

    class _DocConsumer:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self._pos = 0

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def getmany(self, **_kw: Any) -> dict[Any, list[_DocMsg]]:
            if self._pos >= len(doc_stream):
                return {}
            m = doc_stream[self._pos]
            self._pos += 1
            return {doc_tp: [m]}

        async def commit(self, offsets: dict[Any, int]) -> None:
            committed_offsets.append(offsets)

        def seek(self, tp: Any, off: int) -> None:
            sought_offsets.append((tp, off))
            self._pos = 0

    monkeypatch.setattr("kanonrag.storage.kafka_s3.production_bus.AIOKafkaConsumer", _DocConsumer)

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    md_bytes = "第一章 崩溃恢复规范\n\n第一条 严禁提前提交偏移量。\n".encode()
    md_sha = hashlib.sha256(md_bytes).hexdigest()
    md_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/p12.md", md_bytes)
    doc_stream[0] = _DocMsg(
        7,
        _json3.dumps(
            {
                "doc_id": "doc_p12_crash",
                "content_uri": md_uri,
                "content_sha256": md_sha,
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "trace_id": "tr_p12",
            }
        ).encode(),
    )

    from kanonrag.core.domain.models import (
        DocumentRecord,
        StepJournalRecord,
    )

    now = datetime.now(UTC)
    async with rt.storage.relational.transaction() as tx:
        await tx.upsert_document(
            DocumentRecord(
                doc_id="doc_p12_crash",
                doc_title="崩溃恢复测试制度",
                masked_doc_title="测试制度",
                doc_no="崩发〔2026〕1号",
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
                content_uri=md_uri,
                content_sha256=md_sha,
                ingested_at=now,
                invalidated_at=None,
            )
        )

    kbus = KafkaEventBus("localhost:9092", num_partitions=4)
    rt.mod_1b._bus = kbus
    orig_extract = rt.spi_client.extract_offline
    crash_first = True

    async def _crash_mid_parsing(*a: Any, **kw: Any) -> list[dict[str, Any]]:
        nonlocal crash_first
        if crash_first:
            crash_first = False
            raise RuntimeError("worker OOM crash mid-PARSING")
        return await orig_extract(*a, **kw)

    rt.spi_client.extract_offline = _crash_mid_parsing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        await rt.mod_1b.drain_queue_once()

    # Document entered PARSING, crashed in Stage 3, and Kafka offset was NEVER committed!
    assert rt.storage.relational.documents["doc_p12_crash"].ingest_status == "PARSING"  # type: ignore[attr-defined]
    assert committed_offsets == []
    assert sought_offsets == [(doc_tp, 7)]

    # Retry `drain_queue_once()` -> resumes from Stage 3, completes INDEXED, and NOW commits `{doc_tp: 8}`!
    res_retry = await rt.mod_1b.drain_queue_once()
    assert res_retry == [("doc_p12_crash", "INDEXED")]
    assert committed_offsets == [{doc_tp: 8}]

    # Also verify `requeue_stuck_documents` recovers stalled `PARSING` (>10min) while sparing active `PARSING` (1min ago)!
    stale_ts = datetime.now(UTC) - timedelta(minutes=15)
    fresh_ts = datetime.now(UTC) - timedelta(minutes=1)
    async with rt.storage.relational.transaction() as tx:
        for did, ts in (("doc_p12_stale_parsing", stale_ts), ("doc_p12_fresh_parsing", fresh_ts)):
            await tx.upsert_document(
                DocumentRecord(
                    doc_id=did,
                    doc_title=did,
                    masked_doc_title=did,
                    doc_no=None,
                    doc_category="POLICY",
                    provenance_type="POLICY_ORIGINAL",
                    visibility_tier="PUBLIC_FULL",
                    org_code="ORG_A",
                    acl_roles=["ROLE_ANALYST"],
                    ocr_confidence=1.0,
                    ingest_status="PARSING",
                    publish_date=date(2026, 1, 1),
                    valid_from=date(2026, 1, 1),
                    valid_to=None,
                    content_uri=md_uri,
                    content_sha256=md_sha,
                    ingested_at=ts,
                    invalidated_at=None,
                )
            )
            await tx.upsert_step_journal(
                StepJournalRecord(
                    doc_id=did,
                    step_name="SOURCE_CHECK",
                    content_sha256=md_sha,
                    step_status="SUCCEEDED",
                    artifact_payload={},
                    updated_at=ts,
                )
            )

    mem_bus = create_standalone_storage_bundle().bus
    rt.mod_1b._bus = mem_bus
    recovered = await rt.mod_1b.requeue_stuck_documents(
        max_age_seconds=120, parsing_max_age_seconds=600
    )
    assert recovered == 1
    polled_requeued = await mem_bus.poll_doc_parse_tasks()
    assert [t["doc_id"] for t in polled_requeued] == ["doc_p12_stale_parsing"]

    # Verify PostgresRelationalStore SQL includes `ingest_status = 'PARSING'` and `kb_ingestion_step_journal` check
    pg_stuck_sqls: list[str] = []

    class _StuckConn:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            pg_stuck_sqls.append(sql)
            return []

    class _StuckPool:
        @asynccontextmanager
        async def acquire(self):
            yield _StuckConn()

    pg_stuck_store = PostgresRelationalStore(_StuckPool(), [])  # type: ignore[arg-type]
    await pg_stuck_store.list_stuck_queued_documents(
        datetime.now(UTC) - timedelta(minutes=2),
        parsing_older_than=datetime.now(UTC) - timedelta(minutes=10),
    )
    assert len(pg_stuck_sqls) == 1
    assert "d.ingest_status = 'PARSING'" in pg_stuck_sqls[0]
    assert "kb_ingestion_step_journal" in pg_stuck_sqls[0]


@pytest.mark.asyncio
async def test_review_round_chunkless_review_survival_legacy_evidence_and_override_rollback() -> None:
    """Verify chunkless REVIEW_APPROVED baseline survival, legacy `__structured__` fail-closed masking, hyphen-letter cert scrub, and rollback token release."""
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch
    # 1. Hyphen-preceded letter-prefixed cert numbers MUST be scrubbed without false positives on dates
    scrub_h = scrub_sensitive_text(
        "工单-ID31010419850618291X 与 2026-No913100001234564821 及日期 2026-12-04"
    )
    assert "19850618" not in scrub_h
    assert "12345648" not in scrub_h
    assert "工单-ID310104********291X" in scrub_h
    assert "2026-No913100********4821" in scrub_h
    assert "2026-12-04" in scrub_h

    cfg = KanonSettings(runtime_mode="standalone", write_breaker_coldstart_max_edges=1)
    rt = KanonRuntime(settings=cfg)
    app = create_app(runtime=rt)
    pub_md = "第一章 公开披露\n\n第一条 甲公司对乙公司提供担保。\n".encode()
    pub_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/rev_surv_pub.md", pub_md)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="rr-seed-ents"),
            json={
                "batch_source": "RR_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_rr_c1", "entity_type": "Company", "canonical_name": "甲制造有限公司", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_rr_c2", "entity_type": "Company", "canonical_name": "乙物流有限公司", "cert_no": "913100009876543210"},
                    {"entity_id": "ent_rr_p1", "entity_type": "Person", "canonical_name": "甲法人", "cert_no": "31010419850618291X"},
                    {"entity_id": "ent_rr_p2", "entity_type": "Person", "canonical_name": "乙法人", "cert_no": "11010119900307123X"},
                    {"entity_id": "ent_rr_p3", "entity_type": "Person", "canonical_name": "丙法人", "cert_no": "31010419800101291X"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_rr_p1", "obj_entity_id": "ent_rr_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2024-01-01"},
                    {"subj_entity_id": "ent_rr_p2", "obj_entity_id": "ent_rr_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2024-01-01"},
                ],
            },
        )

        # 2. Chunkless `REVIEW_APPROVED` (`STRICT_ISOLATED` ORG_A) + `ORG_B` `PUBLIC_FULL` doc co-evidence ->
        # superseding `ORG_B`'s doc MUST NOT orphan-close `ORG_A`'s approved fact and MUST restore `STRICT_ISOLATED`!
        async with rt.storage.relational.transaction() as tx:
            rev_item = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": "ent_rr_c1",
                    "obj_entity_id": "ent_rr_c2",
                    "rel_type": "GUARANTEES",
                    "external_biz_key": "RR-REV-SURV",
                    "rel_props": {"amount": 7700},
                    "verbatim_quote": "ORG_A复核绝密纪要7700万",
                    "authority_rank": 100,
                    "valid_from": "2026-01-10",
                    "effective_visibility_tier": "STRICT_ISOLATED",
                    "owner_org_codes": ["ORG_A"],
                    "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                },
                nli_score=0.96,
                trigger_reason="MANUAL_ESCALATION",
            )
            rev_pub_hq = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": "ent_rr_c1",
                    "obj_entity_id": "ent_rr_c2",
                    "rel_type": "GUARANTEES",
                    "external_biz_key": "RR-REV-NODOWNGRADE",
                    "rel_props": {"amount": 8800},
                    "authority_rank": 80,
                    "valid_from": "2026-01-12",
                    "effective_visibility_tier": "PUBLIC_FULL",
                    "owner_org_codes": ["ORG_HQ"],
                    "effective_acl_roles": ["ROLE_ANALYST"],
                },
                nli_score=0.95,
                trigger_reason="MANUAL_ESCALATION",
            )

        assert (
            await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_A", idem="rr-rev-1"),
                json={"review_id": rev_item.review_id, "approve": True, "operator_id": "op_a", "reason": "ok"},
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_HQ", idem="rr-rev-2"),
                json={"review_id": rev_pub_hq.review_id, "approve": True, "operator_id": "op_hq", "reason": "ok"},
            )
        ).status_code == 200

        # Subsequent STRICT_ISOLATED structured sync on `RR-REV-NODOWNGRADE` MUST NOT downgrade `PUBLIC_FULL`!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", idem="rr-no-downgrade"),
                json={
                    "batch_source": "RR_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_rr_c1",
                            "obj_entity_id": "ent_rr_c2",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "RR-REV-NODOWNGRADE",
                            "rel_props": {"amount": 8800},
                            "valid_from": "2026-01-12",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_B"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200

        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", idem="rr-pub-doc"),
            json={
                "doc_id": "doc_rr_pub",
                "doc_title": "外部公开披露报告",
                "masked_doc_title": "公开报告",
                "doc_category": "REPORT",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-15",
                "valid_from": "2026-01-15",
                "content_uri": pub_uri,
                "content_sha256": hashlib.sha256(pub_md).hexdigest(),
            },
        )
        pub_cid = next(
            c.chunk_id
            for c in await rt.storage.relational.list_chunks_by_doc_ro("doc_rr_pub", active_only=True)
            if c.chunk_type != "DIRECTORY_NODE"
        )
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_rr_pub",
                facts=[
                    CandidateFactInput(
                        subj_entity_id="ent_rr_c1",
                        obj_entity_id="ent_rr_c2",
                        rel_type="GUARANTEES",
                        external_biz_key="RR-REV-SURV",
                        rel_props={"amount": 7700},
                        source_channel="DOC_EXTRACT",
                        authority_rank=50,
                        source_chunk_ids=[pub_cid],
                        valid_from=date(2026, 1, 10),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                    )
                ],
            )
        )
        r_sup = await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_B", idem="rr-sup-pub-doc"),
            json={
                "old_doc_id": "doc_rr_pub",
                "new_doc_id": None,
                "effective_end_date": "2026-02-01",
                "operator_id": "gov_b",
                "reason": "retract_public_report",
            },
        )
        assert r_sup.status_code == 200
        assert r_sup.json()["closed_orphan_fact_count"] == 0
        await rt.sync_once()

        all_rr_facts = await rt.storage.relational.list_facts_for_entities_ro(["ent_rr_c1"], use_primary=True)
        f_surv = next(f for f in all_rr_facts if f.external_biz_key == "RR-REV-SURV")
        assert f_surv.valid_to is None
        assert f_surv.effective_visibility_tier == "STRICT_ISOLATED"
        assert f_surv.owner_org_codes == ["ORG_A"]
        f_nodown = next(f for f in all_rr_facts if f.external_biz_key == "RR-REV-NODOWNGRADE")
        assert f_nodown.effective_visibility_tier == "PUBLIC_FULL"

        # 3. Legacy persisted row with bare `"__structured__"` lacking `visibility_tier` MUST fail closed!
        f_nodown.chunk_evidence_map["__structured__"] = {
            "verbatim_quote": "LEGACY_PRE_MIGRATION_SECRET_QUOTE",
            "table_cell_ref": {"legacy_cell": "A1"},
        }
        rt.storage.relational.facts[f_nodown.fact_id] = f_nodown  # type: ignore[attr-defined]
        r_leg = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_C", roles="ROLE_ANALYST"),
            json={"query": "甲制造有限公司对外担保", "top_k_facts": 20},
        )
        assert "LEGACY_PRE_MIGRATION_SECRET_QUOTE" not in r_leg.text

        # 4. P2-2: If TX-MAIN rolls back, `release_override_token` frees the single-use nonce so retrying with a NEW Idempotency-Key succeeds!
        batch_ov = {
            "batch_source": "RR_SRC",
            "source_channel": "STRUCTURED_SYNC",
            "default_authority_rank": 100,
            "entities": [],
            "facts": [
                {"subj_entity_id": "ent_rr_p3", "obj_entity_id": "ent_rr_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2026-03-01"},
                {"subj_entity_id": "ent_rr_p3", "obj_entity_id": "ent_rr_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2026-03-01"},
            ],
        }
        tok_ov = sign_governance_override_token(
            "RR_SRC",
            cfg.governance_override_secret,
            request_sha256=compute_request_sha256(batch_ov),
            nonce="nonce_rr_new_idem",
        )
        orig_tx = rt.storage.relational.transaction
        fail_first = True

        @asynccontextmanager
        async def _boom_once():
            nonlocal fail_first
            if fail_first:
                fail_first = False
                raise RuntimeError("transient connection drop inside TX-MAIN")
            async with orig_tx() as t:
                yield t

        rt.storage.relational.transaction = _boom_once  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", idem="rr-ov-idem-1", override_token=tok_ov),
                json=batch_ov,
            )
        rt.storage.relational.transaction = orig_tx  # type: ignore[method-assign]
        # Retry with a BRAND-NEW Idempotency-Key (`rr-ov-idem-2`) MUST succeed!
        r_ov_ok = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="rr-ov-idem-2", override_token=tok_ov),
            json=batch_ov,
        )
        assert r_ov_ok.status_code == 200
        # Subsequent replay with `rr-ov-idem-3` AFTER commit MUST be blocked (422)!
        batch_ov_2 = {
            **batch_ov,
            "facts": [
                {"subj_entity_id": "ent_rr_p1", "obj_entity_id": "ent_rr_c1", "rel_type": "LEGAL_REP_OF", "valid_from": "2026-04-01"},
                {"subj_entity_id": "ent_rr_p2", "obj_entity_id": "ent_rr_c2", "rel_type": "LEGAL_REP_OF", "valid_from": "2026-04-01"},
            ],
        }
        from kanonrag.core.domain.errors import KanonError

        with pytest.raises(KanonError) as exc_ov:
            await rt.mod_1a._breaker.check_before_commit(
                batch_source="RR_SRC",
                estimated_delta_edges=2,
                override_token=tok_ov,
                request_sha256=compute_request_sha256(batch_ov),
                idempotency_key="rr-ov-idem-3",
            )
        assert exc_ov.value.http_status == 422
        _ = batch_ov_2


@pytest.mark.asyncio
async def test_review_round_ddl_cursor_multitask_nack_kafka_bulk_cap_slot_sync_and_gw_read_custom_rel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DDL `scanner_id` SQL parity, multi-task nack rewind, Kafka bulk_cap & idle timestamp seek, slot confirmed_flush_lsn sync, and GW-READ custom rel sync."""
    import importlib.resources
    import json as _json_rr
    import re
    import sqlite3

    from aiokafka import TopicPartition
    from aiokafka.errors import CommitFailedError

    # 1. Execute `postgres_schema.sql`'s `kb_outbox_consumer_cursor` DDL + `capture.py` UPSERT/SELECT against real sqlite3 SQL engine!
    ddl_text = (
        importlib.resources.files("kanonrag.storage.ddl")
        .joinpath("postgres_schema.sql")
        .read_text(encoding="utf-8")
    )
    m_ddl = re.search(
        r"CREATE TABLE IF NOT EXISTS kb_outbox_consumer_cursor\s*\(.*?\);",
        ddl_text,
        flags=re.DOTALL,
    )
    assert m_ddl is not None
    sqlite_ddl = m_ddl.group(0).replace("TIMESTAMPTZ", "TEXT").replace("now()", "CURRENT_TIMESTAMP")
    sq = sqlite3.connect(":memory:")
    sq.execute(sqlite_ddl)
    sq.execute(
        """
        INSERT INTO kb_outbox_consumer_cursor (scanner_id, last_scn, last_seq, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT (scanner_id) DO UPDATE SET
            last_scn = excluded.last_scn,
            last_seq = excluded.last_seq
        """,
        ("default", 99, 3),
    )
    row_sq = sq.execute(
        "SELECT last_scn, last_seq FROM kb_outbox_consumer_cursor WHERE scanner_id = ?",
        ("default",),
    ).fetchone()
    assert row_sq == (99, 3)
    sq.close()

    # 2. Multi-task `nack_doc_parse_task` rewind (`[7, 8, 9]` where offset `7` crashes MUST seek to `7`, NEVER `9`!)
    #    AND `CommitFailedError` during rebalance on `ack_doc_parse_task` MUST NOT abort subsequent tasks!
    doc_tp = TopicPartition("kb.doc.parse.v1", 0)
    sought_list: list[int] = []
    commit_calls = 0

    class _MDocMsg:
        def __init__(self, offset: int, doc_id: str, sha: str, uri: str) -> None:
            self.offset = offset
            self.value = _json_rr.dumps(
                {
                    "doc_id": doc_id,
                    "content_uri": uri,
                    "content_sha256": sha,
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "trace_id": f"tr_{doc_id}",
                }
            ).encode()

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    b_raw = "第一章 多任务回退\n\n第一条 验证偏移量回退。\n".encode()
    b_sha = hashlib.sha256(b_raw).hexdigest()
    b_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/mt.md", b_raw)
    from kanonrag.core.domain.models import DocumentRecord, EntityRecord, FactRecord

    now = datetime.now(UTC)
    async with rt.storage.relational.transaction() as tx:
        for did in ("doc_mt_7", "doc_mt_8", "doc_mt_9"):
            await tx.upsert_document(
                DocumentRecord(
                    doc_id=did,
                    doc_title=did,
                    masked_doc_title=did,
                    doc_no=None,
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
                    content_uri=b_uri,
                    content_sha256=b_sha,
                    ingested_at=now,
                    invalidated_at=None,
                )
            )

    mt_msgs = [
        _MDocMsg(7, "doc_mt_7", b_sha, b_uri),
        _MDocMsg(8, "doc_mt_8", b_sha, b_uri),
        _MDocMsg(9, "doc_mt_9", b_sha, b_uri),
    ]

    class _MultiDocConsumer:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self.pos = 0

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def getmany(self, **_kw: Any) -> dict[Any, list[_MDocMsg]]:
            sl = [m for m in mt_msgs if m.offset >= self.pos]
            if sl:
                self.pos = sl[-1].offset + 1
                return {doc_tp: sl}
            return {}

        async def commit(self, offsets: dict[Any, int]) -> None:
            nonlocal commit_calls
            commit_calls += 1
            if commit_calls == 1:
                raise CommitFailedError("simulated rebalance mid-batch")

        def seek(self, tp: Any, off: int) -> None:
            sought_list.append(off)
            self.pos = off

    monkeypatch.setattr("kanonrag.storage.kafka_s3.production_bus.AIOKafkaConsumer", _MultiDocConsumer)
    kbus_mt = KafkaEventBus("localhost:9092", num_partitions=2)
    rt.mod_1b._bus = kbus_mt
    orig_proc = rt.mod_1b.process_task
    fail_7_once = True

    async def _fail_7(task: dict[str, Any]) -> str:
        nonlocal fail_7_once
        if fail_7_once and task["doc_id"] == "doc_mt_7":
            fail_7_once = False
            raise RuntimeError("crash on first task of 3-task batch")
        return await orig_proc(task)

    rt.mod_1b.process_task = _fail_7  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        await rt.mod_1b.drain_queue_once(max_tasks=10)
    # Final consumer seek position MUST be offset 7 (NOT overwritten by 8 or 9)!
    assert sought_list[-1] == 7
    res_all_3 = await rt.mod_1b.drain_queue_once(max_tasks=10)
    assert [d for d, _ in res_all_3] == ["doc_mt_7", "doc_mt_8", "doc_mt_9"]

    # 3. Kafka `bulk_cap` non-starvation + `offsets_for_times` `{tp1: None}` `seek_to_end`
    tp0 = TopicPartition("kb.cdc.events.v1", 0)
    tp1 = TopicPartition("kb.cdc.events.v1", 1)
    ended_tps: list[Any] = []
    begun_tps: list[Any] = []

    class _BulkMsg:
        def __init__(self, off: int, lsn: str) -> None:
            self.offset = off
            self.value = _json_rr.dumps(
                CdcEventEnvelope(f"ev_{off}", "HEARTBEAT", "0", 1, "0/1", 1, lsn, False, 1000, {}).to_dict()
            ).encode()

    class _BulkCdcConsumer:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self._assigned = {tp0, tp1}
            self.calls = 0
            self.sought: dict[Any, int] = {}

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        def subscribe(self, *a: Any, **kw: Any) -> None:
            return None

        def assign(self, parts: list[Any]) -> None:
            self._assigned = set(parts)

        def assignment(self) -> set[Any]:
            return self._assigned

        async def getmany(self, *a: Any, max_records: int = 100, **_kw: Any) -> dict[Any, list[_BulkMsg]]:
            self.calls += 1
            lsn = encode_lsn_hex(1, "0/20", 1)
            if self.calls == 1:
                # Fill `bulk_cap` completely from tp0 alone!
                return {tp0: [_BulkMsg(i, lsn) for i in range(max_records)]}
            if self.calls == 2:
                return {tp1: [_BulkMsg(0, lsn)]}
            return {}

        async def offsets_for_times(self, ts_map: dict[Any, int]) -> dict[Any, Any]:
            class _OT:
                offset = 55

            return {tp0: _OT(), tp1: None}

        def seek(self, tp: Any, off: int) -> None:
            self.sought[tp] = off

        async def seek_to_end(self, tp: Any) -> None:
            ended_tps.append(tp)

        async def seek_to_beginning(self, tp: Any) -> None:
            begun_tps.append(tp)

    monkeypatch.setattr("kanonrag.storage.kafka_s3.production_bus.AIOKafkaConsumer", _BulkCdcConsumer)
    kbus_bulk = KafkaEventBus("localhost:9092", num_partitions=2)
    b_p0 = await kbus_bulk.poll_cdc_partition("cg-vector-v1", 0, max_records=10)
    assert len(b_p0) == 10
    # Because call 1 hit `bulk_cap` (80 records), tp1 was NOT falsely marked empty!
    b_p1 = await kbus_bulk.poll_cdc_partition("cg-vector-v1", 1, max_records=10)
    assert len(b_p1) == 1

    await kbus_bulk.reset_consumer_group_to_lsn(
        "cg-vector-catchup-idle", encode_lsn_hex(1, "0/30", 1), snapshot_epoch_ms=20000
    )
    assert ended_tps == [tp1]
    assert begun_tps == []
    await kbus_bulk.close_consumer_group("cg-vector-catchup-idle")
    assert "cg-vector-catchup-idle" not in kbus_bulk._cdc_group_consumers

    # 4. `PostgresLogicalSlotScanner` restores `safe_dispatched_lsn_hex` from `confirmed_flush_lsn` when idle on restart
    class _IdleSlotConn:
        def is_closed(self) -> bool:
            return False

        async def execute(self, sql: str, *args: Any) -> str:
            return "OK"

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "pg_try_advisory_lock" in sql:
                return True
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if "pg_logical_slot_peek_changes" in sql:
                return []
            if "confirmed_flush_lsn" in sql:
                return [{"tli": 1, "lsn": "0/700"}]
            return []

    class _IdleSlotPool:
        @asynccontextmanager
        async def acquire(self):
            yield _IdleSlotConn()

    slot_sc = PostgresLogicalSlotScanner(_IdleSlotPool())  # type: ignore[arg-type]
    await slot_sc.start_leader_session()
    assert slot_sc.is_drained is False  # Not drained before first poll!
    assert await slot_sc.poll_ordered_batch() == []
    assert slot_sc.is_drained is True
    assert slot_sc.safe_dispatched_lsn_hex == encode_lsn_hex(1, "0/700", 0)
    await slot_sc.close()

    # 5. Separate `GW-READ` `Neo4jGraphStore` (`rel_types=None`) & `BucketReconciler` (after `is_active=False`) sync custom relations!
    from kanonrag.storage.neo4j.graph_store import Neo4jGraphStore
    from kanonrag.synchronization.mod_2c_reconciler.reconciler import BucketReconciler

    neo_queries: list[str] = []

    class _NeoDataRes:
        async def data(self) -> list[dict[str, Any]]:
            return []

        async def single(self) -> dict[str, Any]:
            return {"ok": 1}

    class _NeoDrvSep:
        @asynccontextmanager
        async def session(self, **_kw: Any):
            class _S:
                async def run(self, cyp: str, **_p: Any) -> _NeoDataRes:
                    neo_queries.append(cyp)
                    return _NeoDataRes()

            yield _S()

    sep_neo = Neo4jGraphStore(_NeoDrvSep())  # type: ignore[arg-type]
    sep_bundle = create_standalone_storage_bundle()
    sep_bundle.graph = sep_neo
    sep_bundle.relational.ontology_rules["CONTROLS_LEGACY"] = OntologySchemaRule(  # type: ignore[attr-defined]
        ontology_version="v1.2",
        rel_type="CONTROLS_LEGACY",
        allowed_subj_types=["Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="NONE",
        ppr_edge_weight=1.0,
        extract_json_schema={"type": "object"},
        nli_hypothesis_tpl="{subj_name}->{obj_name}",
        is_active=True,
    )
    async with sep_bundle.relational.transaction() as tx:
        await tx.insert_entity_if_absent(
            EntityRecord("ent_sep_1", "Company", "独立网关企业", [], "h1", b"c1", "91****", "正常", "VERIFIED", None, 1, "0/1", 1, now, now)
        )
    sep_rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"), storage=sep_bundle)
    now_ms = int(time.time() * 1000)
    await sep_rt.retrieval.traverse_subgraph(
        ReadRequestContext("tr_sep", "/v1/query/subgraph:traverse", "u", "ORG_A", ["ROLE_ANALYST"], now_ms, now_ms + 3000),
        {"start_entity_ids": ["ent_sep_1"], "max_hops": 1},
    )
    assert any("CONTROLS_LEGACY" in q for q in neo_queries)

    # Disable `CONTROLS_LEGACY` (`is_active=False`) on a fresh Neo4jGraphStore in restarted Worker -> reconciler STILL includes `CONTROLS_LEGACY`!
    sep_bundle.relational.ontology_rules["CONTROLS_LEGACY"].is_active = False  # type: ignore[attr-defined]
    restarted_neo = Neo4jGraphStore(_NeoDrvSep())  # type: ignore[arg-type]
    neo_queries.clear()
    await sep_bundle.cache.register_partition_epoch("graph", 0)
    await sep_bundle.cache.advance_watermark("graph", 0, 1, encode_lsn_hex(1, "0/10", 1), total_partitions=1)
    sep_bundle.relational._flush_lsn_hex = encode_lsn_hex(1, "0/10", 1)  # type: ignore[attr-defined]
    rec_sep = BucketReconciler(
        KanonSettings(runtime_mode="standalone", sync_cdc_partitions=1),
        sep_bundle.relational,
        restarted_neo,
        sep_bundle.cache,
        sep_rt.mod_2a,
        sep_rt.community_builder,
    )
    await rec_sep.reconcile_single_bucket("GRAPH_FACT", 0)
    assert any("CONTROLS_LEGACY" in q for q in neo_queries)

    # 6. `query_reference_facts_for_entities` blocks unauthorized `CROSS_ORG_CLUE` reference facts in both stores,
    #    and `outbox` mode `iter_snapshot_batches_for_backfill` encodes `snap_hex` with `ver_seq = 0xFFFFF`!
    clue_ref_fact = FactRecord(
        fact_id="fct_clue_ref_rr",
        subj_entity_id="ent_pol_a",
        obj_entity_id="ent_pol_b",
        rel_type="REFERS_TO",
        rel_sub_type="",
        external_biz_key="",
        exclusivity_mode="NONE",
        rel_props={"obj_doc_id": "doc_secret_clue", "obj_chunk_ids": ["chk_sec_1"]},
        source_channel="DOC_EXTRACT",
        authority_rank=80,
        source_chunk_ids=["chk_src_1"],
        verbatim_quote="依照《线索制度》执行",
        table_cell_ref=None,
        confidence=1.0,
        report_publish_date=date(2026, 1, 1),
        valid_from=date(2026, 1, 1),
        valid_to=None,
        is_masked=False,
        effective_visibility_tier="CROSS_ORG_CLUE",
        owner_org_codes=["ORG_A"],
        effective_acl_roles=["ROLE_ANALYST"],
        ver_tli=1,
        ver_lsn="0/10",
        ver_seq=1,
        ingested_at=now,
        invalidated_at=None,
    )
    sep_bundle.relational.facts["fct_clue_ref_rr"] = clue_ref_fact  # type: ignore[attr-defined]
    assert (
        await sep_bundle.relational.query_reference_facts_for_entities(
            ["ent_pol_a"], SecurityFilterPredicate("ORG_B", frozenset({"ROLE_ANALYST"}))
        )
        == []
    )
    assert (
        len(
            await sep_bundle.relational.query_reference_facts_for_entities(
                ["ent_pol_a"], SecurityFilterPredicate("ORG_A", frozenset({"ROLE_ANALYST"}))
            )
        )
        == 1
    )

    class _OutboxSnapConn:
        @asynccontextmanager
        async def transaction(self, **_kw: Any):
            yield

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "kb_outbox_events" in sql:
                return 10
            return 0

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            return []

    class _OutboxSnapPool:
        @asynccontextmanager
        async def acquire(self):
            yield _OutboxSnapConn()

    pg_ob_snap = PostgresRelationalStore(_OutboxSnapPool(), [], cdc_mode="outbox")  # type: ignore[arg-type]
    ob_batches = [b async for b in pg_ob_snap.iter_snapshot_batches_for_backfill(page_size=10)]
    assert ob_batches[0][1] == encode_lsn_hex(1, 10, 0xFFFFF)


@pytest.mark.asyncio
async def test_new_p0_1_policy_downgrade_same_and_diff_sha_merge_cap_and_table8_redesensitization() -> None:
    """NEW-P0-1: Incoming policy-endpoint facts cap & Table 8 re-desensitizes across same-SHA, diff-SHA re-upload, MERGE/SPLIT, and bitemporal tier changes."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    secret_title = "星曜集团绝密代持处置实施细则"
    secret_no = "沪密〔2026〕777号"
    old_body = "第一章 总则\n\n第一条 内部代持处置标准。\n\n第二条 旧版附属条款。\n".encode()
    old_sha = hashlib.sha256(old_body).hexdigest()
    old_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/np01_tgt_v1.md", old_body)

    older_body = "第一章 历史总则\n\n第一条 旧规。\n".encode()
    older_sha = hashlib.sha256(older_body).hexdigest()
    older_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/np01_older.md", older_body)

    caller_body = (
        f"第一章 衔接指引\n\n第一条 依照《{secret_title}》（{secret_no}）第二条执行。\n"
    ).encode()
    caller_sha = hashlib.sha256(caller_body).hexdigest()
    caller_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/np01_caller.md", caller_body)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # 1. Seed older doc + target doc (initially PUBLIC_FULL) + cross-org caller doc (PUBLIC_FULL) + SUPERSEDES
        for did, title, mtitle, dno, uri, sha, org in (
            ("doc_np01_older", "早期通用旧规", "早期旧规", "沪公〔2025〕1号", older_uri, older_sha, "ORG_A"),
            ("doc_np01_tgt", secret_title, "跨机构制度线索初版", secret_no, old_uri, old_sha, "ORG_A"),
            ("doc_np01_caller", "外部公开业务指引", "公开指引", "外公〔2026〕2号", caller_uri, caller_sha, "ORG_B"),
        ):
            r = await client.post(
                "/v1/ingestion/documents",
                headers=_headers(org, idem=f"np01-seed-{did}"),
                json={
                    "doc_id": did,
                    "doc_title": title,
                    "masked_doc_title": mtitle,
                    "doc_no": dno,
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": org,
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-10",
                    "valid_from": "2026-01-10",
                    "content_uri": uri,
                    "content_sha256": sha,
                },
            )
            assert r.status_code == 202

        r_sup = await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_A", idem="np01-sup-init"),
            json={
                "old_doc_id": "doc_np01_older",
                "new_doc_id": "doc_np01_tgt",
                "effective_end_date": "2026-02-01",
                "operator_id": "gov_a",
                "reason": "supersede_older",
            },
        )
        assert r_sup.status_code == 200
        await rt.sync_once()

        tgt_doc_eid = make_entity_id("PolicyDoc", doc_id="doc_np01_tgt")
        tgt_cls2_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.entity_type == "Clause"
            and "DOC_ID:doc_np01_tgt" in e.normalized_aliases
            and "第二条" in e.canonical_name
        )
        caller_cls_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.entity_type == "Clause" and "DOC_ID:doc_np01_caller" in e.normalized_aliases
        )

        # Verify incoming REFERS_TO (on Clause 2) and SUPERSEDES (chunkless) initially PUBLIC_FULL
        f_ref_before = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == caller_cls_eid and f.obj_entity_id == tgt_cls2_eid
        )
        f_sup_before = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == tgt_doc_eid and f.rel_type == "SUPERSEDES"
        )
        assert f_ref_before.effective_visibility_tier == "PUBLIC_FULL"
        assert f_sup_before.effective_visibility_tier == "PUBLIC_FULL"

        # 2. Same-SHA downgrade of `doc_np01_tgt`: PUBLIC_FULL -> CROSS_ORG_CLUE (and updated masked_doc_title)
        r_down_clue = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="np01-same-sha-clue"),
            json={
                "doc_id": "doc_np01_tgt",
                "doc_title": secret_title,
                "masked_doc_title": "跨机构脱敏专项线索V2",
                "doc_no": secret_no,
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "CROSS_ORG_CLUE",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-10",
                "valid_from": "2026-01-10",
                "content_uri": old_uri,
                "content_sha256": old_sha,
            },
        )
        assert r_down_clue.status_code == 200

        f_ref_clue = rt.storage.relational.facts[f_ref_before.fact_id]  # type: ignore[attr-defined]
        f_sup_clue = rt.storage.relational.facts[f_sup_before.fact_id]  # type: ignore[attr-defined]
        assert f_ref_clue.effective_visibility_tier == "CROSS_ORG_CLUE"
        assert f_ref_clue.owner_org_codes == ["ORG_A"]
        assert f_sup_clue.effective_visibility_tier == "CROSS_ORG_CLUE"
        assert f_sup_clue.owner_org_codes == ["ORG_A"]

        # Table 8 FACT & ENTITY rows MUST re-desensitize (`scalar_only_change=False`): no raw secret_title or secret_no!
        for key in (("FACT", f_ref_before.fact_id), ("FACT", f_sup_before.fact_id), ("ENTITY", tgt_doc_eid), ("ENTITY", tgt_cls2_eid)):
            grec = rt.storage.relational.graph_embeddings[mid][key]  # type: ignore[attr-defined]
            assert grec.visibility_tier == "CROSS_ORG_CLUE"
            assert secret_title not in grec.semantic_text
            assert secret_no not in grec.semantic_text
            assert "跨机构脱敏专项线索V2" in grec.semantic_text

        # External ORG_B cannot leak verbatim_quote, secret_title, or secret_no via subgraph:traverse or evidence:retrieve!
        r_trav_b = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [caller_cls_eid], "max_hops": 1},
        )
        assert r_trav_b.status_code == 200
        assert r_trav_b.json()["verified_edges"] == []
        assert len(r_trav_b.json()["cross_org_clue_edges"]) == 1
        assert secret_title not in r_trav_b.text
        assert secret_no not in r_trav_b.text

        # 3. Different-SHA re-upload downgrade to STRICT_ISOLATED where Clause 2 (`第二条`) is REMOVED in v2!
        new_secret_title = "星曜集团核心绝密资产重组办法"
        v2_body = "第一章 总则\n\n第一条 仅保留第一条绝密内容。\n".encode()
        v2_sha = hashlib.sha256(v2_body).hexdigest()
        v2_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/np01_tgt_v2.md", v2_body)

        r_reup_sec = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="np01-diff-sha-strict"),
            json={
                "doc_id": "doc_np01_tgt",
                "doc_title": new_secret_title,
                "masked_doc_title": "内部归档制度V3",
                "doc_no": secret_no,
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_SECRET"],
                "publish_date": "2026-02-15",
                "valid_from": "2026-02-15",
                "content_uri": v2_uri,
                "content_sha256": v2_sha,
            },
        )
        assert r_reup_sec.status_code == 202
        await rt.sync_once()

        # Old Clause 2 is no longer in v2, yet both `tgt_cls2_eid` AND incoming `f_ref` to `tgt_cls2_eid` are STRICT_ISOLATED!
        f_ref_sec = rt.storage.relational.facts[f_ref_before.fact_id]  # type: ignore[attr-defined]
        f_sup_sec = rt.storage.relational.facts[f_sup_before.fact_id]  # type: ignore[attr-defined]
        assert f_ref_sec.effective_visibility_tier == "STRICT_ISOLATED"
        assert f_ref_sec.owner_org_codes == ["ORG_A"]
        assert f_ref_sec.effective_acl_roles == ["ROLE_A_SECRET"]
        assert f_sup_sec.effective_visibility_tier == "STRICT_ISOLATED"
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", tgt_cls2_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        assert rt.storage.relational.graph_embeddings[mid][("FACT", f_ref_before.fact_id)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]

        r_trav_b_sec = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [caller_cls_eid], "max_hops": 1},
        )
        assert r_trav_b_sec.json()["verified_edges"] == []
        assert r_trav_b_sec.json()["cross_org_clue_edges"] == []

        # 4. `entities:merge` (`MERGE` & `SPLIT`): merging external `PROVISIONAL` PolicyDoc with `PUBLIC_FULL` incoming edge
        #    onto `STRICT_ISOLATED` `tgt_doc_eid` immediately caps the edge, and `SPLIT` restores `PUBLIC_FULL`!
        ext_caller_body = "第一章 外部指引\n\n第一条 依照《待并入未入库外规》（外引〔2026〕9号）执行。\n".encode()
        ext_caller_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/np01_ext_caller.md", ext_caller_body)
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="np01-ext-caller"),
            json={
                "doc_id": "doc_np01_ext_caller",
                "doc_title": "公开衔接细则",
                "masked_doc_title": "公开细则",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-20",
                "valid_from": "2026-02-20",
                "content_uri": ext_caller_uri,
                "content_sha256": hashlib.sha256(ext_caller_body).hexdigest(),
            },
        )
        await rt.sync_once()
        ext_pol_ent = next(
            e
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.entity_type == "PolicyDoc" and e.canonical_name == "待并入未入库外规"
        )
        f_ext_ref = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.obj_entity_id == ext_pol_ent.entity_id
        )
        assert f_ext_ref.effective_visibility_tier == "PUBLIC_FULL"

        r_merge = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", idem="np01-merge-pol"),
            json={
                "action_type": "MERGE",
                "source_entity_id": ext_pol_ent.entity_id,
                "target_entity_id": tgt_doc_eid,
                "operator_id": "gov_a",
                "reason": "merge_provisional_policy_into_strict_doc",
            },
        )
        assert r_merge.status_code == 200
        assert rt.storage.relational.facts[f_ext_ref.fact_id].effective_visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_ext_ref.fact_id].effective_acl_roles == ["ROLE_A_SECRET"]  # type: ignore[attr-defined]
        assert rt.storage.relational.graph_embeddings[mid][("FACT", f_ext_ref.fact_id)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]

        r_split = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", idem="np01-split-pol"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": ext_pol_ent.entity_id,
                "parent_merge_id": r_merge.json()["lineage_id"],
                "operator_id": "gov_a",
                "reason": "undo_policy_merge",
            },
        )
        assert r_split.status_code == 200
        assert rt.storage.relational.facts[f_ext_ref.fact_id].effective_visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]

        # 5. `bitemporal.py` S-0 tier transition (`STRICT_ISOLATED -> CROSS_ORG_CLUE`) forces Table 8 re-desensitization!
        clue_pol_body = "第一章 线索制度\n\n第一条 线索条款。\n".encode()
        clue_pol_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/np01_clue_pol.md", clue_pol_body)
        raw_clue_pol_title = "黑天鹅控股绝密调查办法"
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="np01-clue-pol"),
            json={
                "doc_id": "doc_np01_clue_pol",
                "doc_title": raw_clue_pol_title,
                "masked_doc_title": "跨机构风控线索办法",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "CROSS_ORG_CLUE",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": clue_pol_uri,
                "content_sha256": hashlib.sha256(clue_pol_body).hexdigest(),
            },
        )
        await rt.sync_once()
        clue_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_np01_clue_pol")
        older_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_np01_older")

        # First push STRICT_ISOLATED SUPERSEDES edge (unmasked in Table 8 because STRICT_ISOLATED), then S-0 upgrade to CROSS_ORG_CLUE!
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="np01-s0-strict"),
            json={
                "batch_source": "POL_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": clue_pol_eid,
                        "obj_entity_id": older_pol_eid,
                        "rel_type": "SUPERSEDES",
                        "valid_from": "2026-02-05",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SECRET"],
                    }
                ],
            },
        )
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="np01-s0-clue-up"),
            json={
                "batch_source": "POL_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 95,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": clue_pol_eid,
                        "obj_entity_id": older_pol_eid,
                        "rel_type": "SUPERSEDES",
                        "valid_from": "2026-02-05",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        await rt.sync_once()
        s0_fact = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == clue_pol_eid and f.obj_entity_id == older_pol_eid
        )
        assert s0_fact.effective_visibility_tier == "CROSS_ORG_CLUE"
        s0_grec = rt.storage.relational.graph_embeddings[mid][("FACT", s0_fact.fact_id)]  # type: ignore[attr-defined]
        assert s0_grec.visibility_tier == "CROSS_ORG_CLUE"
        assert raw_clue_pol_title not in s0_grec.semantic_text
        assert "跨机构风控线索办法" in s0_grec.semantic_text


@pytest.mark.asyncio
async def test_new_p1_1_policy_entity_acl_preserved_across_cross_doc_citation_batch_merge_and_review_ext_scoping() -> None:
    """NEW-P1-1: PolicyDoc/Clause ACLs in Table 8 always come from own kb_documents row, and review ext_ IDs scope by org_code."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    pub_a_md = "第一章 公开标准\n\n第一条 公开准入规则。\n".encode()
    sec_b_md = "第一章 内部底稿\n\n第一条 依照《集团公开授信总则》（公总〔2026〕1号）第一条执行。\n".encode()
    sec_a_md = "第一章 绝密参数\n\n第一条 绝密授信系数。\n".encode()
    pub_a2_md = "第一章 公开通知\n\n第一条 依照《本行绝密参数细则》（密参〔2026〕9号）第一条执行。\n".encode()

    u_pub_a = await rt.storage.objects.put_object("kb-raw-docs", "raw/np11_pub_a.md", pub_a_md)
    u_sec_b = await rt.storage.objects.put_object("kb-raw-docs", "raw/np11_sec_b.md", sec_b_md)
    u_sec_a = await rt.storage.objects.put_object("kb-raw-docs", "raw/np11_sec_a.md", sec_a_md)
    u_pub_a2 = await rt.storage.objects.put_object("kb-raw-docs", "raw/np11_pub_a2.md", pub_a2_md)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # 1. ORG_A uploads PUBLIC_FULL policy; ORG_B uploads STRICT_ISOLATED doc citing ORG_A's policy -> ORG_A policy stays PUBLIC_FULL!
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="np11-pub-a"),
            json={
                "doc_id": "doc_np11_pub_a",
                "doc_title": "集团公开授信总则",
                "masked_doc_title": "公开总则",
                "doc_no": "公总〔2026〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_PUB"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_pub_a,
                "content_sha256": hashlib.sha256(pub_a_md).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_B_SECRET,ROLE_KG_GOVERNOR", idem="np11-sec-b"),
            json={
                "doc_id": "doc_np11_sec_b",
                "doc_title": "分行绝密审批细则",
                "masked_doc_title": "内部细则",
                "doc_no": "分密〔2026〕2号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_B_SECRET"],
                "publish_date": "2026-01-05",
                "valid_from": "2026-01-05",
                "content_uri": u_sec_b,
                "content_sha256": hashlib.sha256(sec_b_md).hexdigest(),
            },
        )

        # 2. Same-org ORG_A uploads STRICT_ISOLATED policy, then ORG_A uploads PUBLIC_FULL doc citing it -> stays STRICT_ISOLATED!
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="np11-sec-a"),
            json={
                "doc_id": "doc_np11_sec_a",
                "doc_title": "本行绝密参数细则",
                "masked_doc_title": "内部参数",
                "doc_no": "密参〔2026〕9号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_SECRET"],
                "publish_date": "2026-01-06",
                "valid_from": "2026-01-06",
                "content_uri": u_sec_a,
                "content_sha256": hashlib.sha256(sec_a_md).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_ANALYST,ROLE_KG_GOVERNOR", idem="np11-pub-a2"),
            json={
                "doc_id": "doc_np11_pub_a2",
                "doc_title": "本行公开通知",
                "masked_doc_title": "公开通知",
                "doc_no": "公通〔2026〕3号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-08",
                "valid_from": "2026-01-08",
                "content_uri": u_pub_a2,
                "content_sha256": hashlib.sha256(pub_a2_md).hexdigest(),
            },
        )
        await rt.sync_once()

        for de in rt.storage.relational.entities.values():  # type: ignore[attr-defined]
            if "DOC_ID:doc_np11_pub_a" in de.normalized_aliases:
                ge = rt.storage.relational.graph_embeddings[mid][("ENTITY", de.entity_id)]  # type: ignore[attr-defined]
                assert (ge.visibility_tier, ge.owner_org_codes, ge.acl_roles) == (
                    "PUBLIC_FULL",
                    ["ORG_A"],
                    ["ROLE_A_PUB"],
                )
            if "DOC_ID:doc_np11_sec_a" in de.normalized_aliases:
                ge = rt.storage.relational.graph_embeddings[mid][("ENTITY", de.entity_id)]  # type: ignore[attr-defined]
                assert (ge.visibility_tier, ge.owner_org_codes, ge.acl_roles) == (
                    "STRICT_ISOLATED",
                    ["ORG_A"],
                    ["ROLE_A_SECRET"],
                )

        # 3. `facts:batch` touching `STRICT_ISOLATED` PolicyDoc MUST NOT upgrade it to PUBLIC_FULL!
        sec_a_eid = make_entity_id("PolicyDoc", doc_id="doc_np11_sec_a")
        pub_a_eid = make_entity_id("PolicyDoc", doc_id="doc_np11_pub_a")
        r_batch = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="np11-batch-pol"),
            json={
                "batch_source": "POL_BATCH",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": sec_a_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "本行绝密参数细则",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": pub_a_eid,
                        "obj_entity_id": sec_a_eid,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-15",
                    }
                ],
            },
        )
        assert r_batch.status_code == 200
        ge_sec_after_batch = rt.storage.relational.graph_embeddings[mid][("ENTITY", sec_a_eid)]  # type: ignore[attr-defined]
        assert (
            ge_sec_after_batch.visibility_tier,
            ge_sec_after_batch.owner_org_codes,
            ge_sec_after_batch.acl_roles,
        ) == ("STRICT_ISOLATED", ["ORG_A"], ["ROLE_A_SECRET"])

        # 4. `reviews:decide` external PolicyDoc IDs are scoped by `org_code` (`ext_{org_code}_{norm_name}`) with zero cross-org collision!
        async with rt.storage.relational.transaction() as tx:
            rev_a = await tx.enqueue_review(
                doc_id="doc_np11_sec_a",
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": sec_a_eid,
                    "obj_name": "外部监管保密函件",
                    "obj_type": "PolicyDoc",
                    "rel_type": "REFERS_TO",
                    "valid_from": "2026-01-20",
                },
                nli_score=0.80,
                trigger_reason="NLI_GRAY_ZONE",
            )
            sec_b_eid = make_entity_id("PolicyDoc", doc_id="doc_np11_sec_b")
            rev_b = await tx.enqueue_review(
                doc_id="doc_np11_sec_b",
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": sec_b_eid,
                    "obj_name": "外部监管保密函件",
                    "obj_type": "PolicyDoc",
                    "rel_type": "REFERS_TO",
                    "valid_from": "2026-01-21",
                },
                nli_score=0.82,
                trigger_reason="NLI_GRAY_ZONE",
            )

        assert (
            await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="np11-rev-a"),
                json={"review_id": rev_a.review_id, "approve": True, "operator_id": "gov_a", "reason": "ok"},
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_B", roles="ROLE_B_SECRET,ROLE_KG_GOVERNOR", idem="np11-rev-b"),
                json={"review_id": rev_b.review_id, "approve": True, "operator_id": "gov_b", "reason": "ok"},
            )
        ).status_code == 200

        ext_eid_a = make_entity_id("PolicyDoc", doc_id="ext_ORG_A_外部监管保密函件")
        ext_eid_b = make_entity_id("PolicyDoc", doc_id="ext_ORG_B_外部监管保密函件")
        assert ext_eid_a != ext_eid_b
        assert ext_eid_a in rt.storage.relational.entities  # type: ignore[attr-defined]
        assert ext_eid_b in rt.storage.relational.entities  # type: ignore[attr-defined]
        ge_ext_a = rt.storage.relational.graph_embeddings[mid][("ENTITY", ext_eid_a)]  # type: ignore[attr-defined]
        ge_ext_b = rt.storage.relational.graph_embeddings[mid][("ENTITY", ext_eid_b)]  # type: ignore[attr-defined]
        assert (ge_ext_a.visibility_tier, ge_ext_a.owner_org_codes, ge_ext_a.acl_roles) == (
            "STRICT_ISOLATED",
            ["ORG_A"],
            ["ROLE_A_SECRET"],
        )
        assert (ge_ext_b.visibility_tier, ge_ext_b.owner_org_codes, ge_ext_b.acl_roles) == (
            "STRICT_ISOLATED",
            ["ORG_B"],
            ["ROLE_B_SECRET"],
        )


@pytest.mark.asyncio
async def test_new_p1_2_deactivated_custom_ontology_relation_in_snapshot_history_evidence_and_graph_consumer() -> None:
    """NEW-P1-2: Deactivated custom ontology relations succeed in snapshot:history, historical retrieve_evidence, and multi-process GraphAndCommunityConsumer."""
    from kanonrag.storage.neo4j.graph_store import Neo4jGraphStore
    from kanonrag.synchronization.mod_2b_view_sync.community_builder import TopicCommunityBuilder
    from kanonrag.synchronization.mod_2b_view_sync.graph_consumer import GraphAndCommunityConsumer
    from kanonrag.synchronization.mod_2c_reconciler.watermark import WatermarkController

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    rt.storage.relational.ontology_rules["CONTROLS_LEGACY"] = OntologySchemaRule(  # type: ignore[attr-defined]
        ontology_version="v1.2",
        rel_type="CONTROLS_LEGACY",
        allowed_subj_types=["Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="NONE",
        ppr_edge_weight=1.0,
        extract_json_schema={"type": "object"},
        nli_hypothesis_tpl="{subj_name}历史控制{obj_name}",
        is_active=True,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_ing = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="np12-ing"),
            json={
                "batch_source": "HIST_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_np12_s", "entity_type": "Company", "canonical_name": "星河母公司集团有限公司", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_np12_o", "entity_type": "Company", "canonical_name": "星河子企业有限公司", "cert_no": "913101009876548832"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_np12_s",
                        "obj_entity_id": "ent_np12_o",
                        "rel_type": "CONTROLS_LEGACY",
                        "valid_from": "2024-01-01",
                        "valid_to": "2025-01-01",
                    }
                ],
            },
        )
        assert r_ing.status_code == 200
        await rt.sync_once()

        # Deactivate `CONTROLS_LEGACY` (`is_active=False`)
        rt.storage.relational.ontology_rules["CONTROLS_LEGACY"].is_active = False  # type: ignore[attr-defined]

        # 1. `snapshot:history` with `rel_types=["CONTROLS_LEGACY"]` MUST return 200 (not 400!) and include the historical fact!
        r_hist = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_A"),
            json={
                "entity_ids": ["ent_np12_s"],
                "as_of_valid_date": "2024-06-01",
                "rel_types": ["CONTROLS_LEGACY"],
            },
        )
        assert r_hist.status_code == 200
        assert len(r_hist.json()["verified_facts"]) == 1
        assert r_hist.json()["verified_facts"][0]["rel_type"] == "CONTROLS_LEGACY"

        # Registered inactive `rel_types` on `subgraph:traverse` succeeds (R3-P1-3), while unregistered rel_types return 400
        r_trav_inact = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A"),
            json={
                "start_entity_ids": ["ent_np12_s"],
                "max_hops": 1,
                "rel_types": ["CONTROLS_LEGACY"],
            },
        )
        assert r_trav_inact.status_code == 200
        assert r_trav_inact.json()["verified_edges"] == []

        r_trav_unknown = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A"),
            json={
                "start_entity_ids": ["ent_np12_s"],
                "max_hops": 1,
                "rel_types": ["UNREGISTERED_REL_XYZ"],
            },
        )
        assert r_trav_unknown.status_code == 400

    # 2. Separate gateway process (`OnlineRetrievalPipeline`) + separate `MOD-2B-1` worker (`GraphAndCommunityConsumer`)
    #    with fresh `Neo4jGraphStore` sync `include_inactive=True` (`CONTROLS_LEGACY`) into Cypher patterns!
    neo_cyphers: list[str] = []

    class _NeoMockRes:
        async def data(self) -> list[dict[str, Any]]:
            return []

        async def single(self) -> dict[str, Any]:
            return {"purged_fid": "fct_phantom_legacy"}

    class _NeoMockDrv:
        @asynccontextmanager
        async def session(self, **_kw: Any):
            class _S:
                async def run(self, cyp: str, **params: Any) -> _NeoMockRes:
                    neo_cyphers.append(f"{cyp} || {params.get('rel_list')}")
                    return _NeoMockRes()

            yield _S()

    fresh_read_neo = Neo4jGraphStore(_NeoMockDrv())  # type: ignore[arg-type]
    sep_read_bundle = create_standalone_storage_bundle()
    sep_read_bundle.relational = rt.storage.relational
    sep_read_bundle.graph = fresh_read_neo
    sep_read_rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"), storage=sep_read_bundle)
    now_ms = int(time.time() * 1000)
    await sep_read_rt.retrieval.retrieve_evidence(
        ReadRequestContext("tr_np12_ev", "/v1/query/evidence:retrieve", "u", "ORG_A", ["ROLE_ANALYST"], now_ms, now_ms + 3000),
        {"query": "截至2024年6月1日星河母公司集团有限公司历史情况", "seed_entity_ids": ["ent_np12_s"], "as_of_valid_date": "2024-06-01"},
    )
    assert any("CONTROLS_LEGACY" in q for q in neo_cyphers)

    neo_cyphers.clear()
    fresh_worker_neo = Neo4jGraphStore(_NeoMockDrv())  # type: ignore[arg-type]
    worker_consumer = GraphAndCommunityConsumer(
        rt.settings,
        rt.storage.bus,
        fresh_worker_neo,
        TopicCommunityBuilder(rt.storage.relational),
        WatermarkController(rt.settings, rt.storage.cache),
        relational=rt.storage.relational,
    )
    await worker_consumer.handle_event(
        CdcEventEnvelope(
            event_id="rep_purge_legacy",
            event_type="RECONCILE_REPAIR",
            routing_key="fct_phantom_legacy",
            ver_tli=1,
            ver_lsn="0/999",
            ver_seq=1,
            lsn_hex=encode_lsn_hex(1, "0/999", 1),
            force_idempotent_overwrite=True,
            emitted_at_ms=now_ms,
            payload={
                "inner_event_type": "FACT_ARCHIVE",
                "inner_payload": {"fact_id": "fct_phantom_legacy", "rel_type": "*", "is_masked": True},
            },
        )
    )
    assert any("CONTROLS_LEGACY" in q for q in neo_cyphers)


@pytest.mark.asyncio
async def test_new_p1_3_drop_expired_daily_partitions_fails_closed_on_startup_and_standby_workers() -> None:
    """NEW-P1-3: drop_expired_daily_partitions never drops unconsumed kb_outbox_events partitions when max_consumed_scn is None or cursor fails."""
    from kanonrag.storage.postgres.partition_manager import PostgresPartitionManager

    state: dict[str, Any] = {
        "outbox_max_scn": 500,
        "cursor_max_scn": 0,
        "cursor_raise": False,
        "executed": [],
    }

    class _GuardConn:
        async def execute(self, sql: str, *args: Any) -> str:
            state["executed"].append(sql)
            return "OK"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            tbl = args[0]
            return [{"part_name": f"{tbl}_p20250101"}]

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "SELECT MAX(commit_scn)" in sql:
                return state["outbox_max_scn"]
            if "FROM kb_outbox_consumer_cursor" in sql:
                if state["cursor_raise"]:
                    raise RuntimeError("cursor table unreachable")
                return state["cursor_max_scn"]
            return None

    class _GuardPool:
        @asynccontextmanager
        async def acquire(self):
            yield _GuardConn()

    pmgr = PostgresPartitionManager(_GuardPool())  # type: ignore[arg-type]

    # 1. Startup / standby worker (`max_consumed_scn=None`) with cursor=0 and outbox_max_scn=500 -> SPARED!
    dropped_1 = await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4), retention_days=7, max_consumed_scn=None
    )
    assert dropped_1 == ["kb_idempotency_keys_p20250101"]

    # 2. Cursor lookup raises or returns None -> strictly fail-closed (SPARED)!
    state["cursor_raise"] = True
    dropped_2 = await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4), retention_days=7, max_consumed_scn=None
    )
    assert dropped_2 == ["kb_idempotency_keys_p20250101"]

    state["cursor_raise"] = False
    state["cursor_max_scn"] = None
    dropped_3 = await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4), retention_days=7, max_consumed_scn=None
    )
    assert dropped_3 == ["kb_idempotency_keys_p20250101"]

    # 3. Partial SCN batch in memory (`last_scn=500`, pending `(500, 2)`) -> `max_consumed_outbox_scn()` reports 499 -> SPARED!
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))

    class _PartialScanner:
        def __init__(self) -> None:
            self.last_scn = 500
            self._pending_positions = [(500, 2, "000100000000000001F400002")]

        async def poll_ordered_batch(self, limit: int = 1000) -> list[CdcEventEnvelope]:
            return []

        async def ack_dispatched(self, count: int) -> None:
            return None

    rt.mod_2a.attach_outbox_scanner(_PartialScanner())
    assert rt.mod_2a.max_consumed_outbox_scn() == 499
    dropped_partial = await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4),
        retention_days=7,
        max_consumed_scn=rt.mod_2a.max_consumed_outbox_scn(),
    )
    assert dropped_partial == ["kb_idempotency_keys_p20250101"]

    # 4. Standby worker sees DB cursor=600 >= outbox_max_scn=500 (or empty partition `outbox_max_scn=None`) -> safely dropped!
    state["cursor_max_scn"] = 600
    dropped_4 = await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4), retention_days=7, max_consumed_scn=None
    )
    assert dropped_4 == ["kb_idempotency_keys_p20250101", "kb_outbox_events_p20250101"]


@pytest.mark.asyncio
async def test_new_p2_1_reviews_decide_supports_both_contracts_modified_candidate_and_endpoint_counts() -> None:
    """NEW-P2-1: POST /v1/governance/reviews:decide accepts both documented & boolean contracts, applies modified_candidate, and aligns 6-endpoint docs."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)

    async with rt.storage.relational.transaction() as tx:
        t_mod = await tx.enqueue_review(
            doc_id=None,
            chunk_id=None,
            candidate_json={
                "subj_name": "华信装备集团有限公司",
                "subj_type": "Company",
                "obj_name": "原草稿对象有限公司",
                "obj_type": "Company",
                "rel_type": "GUARANTEES",
                "external_biz_key": "MOD-G1",
                "rel_props": {"amount_wanyuan": 100},
                "valid_from": "2026-01-10",
            },
            nli_score=0.78,
            trigger_reason="NLI_GRAY_ZONE",
        )
        t_app = await tx.enqueue_review(
            doc_id=None,
            chunk_id=None,
            candidate_json={
                "subj_name": "华信装备集团有限公司",
                "subj_type": "Company",
                "obj_name": "审定担保方有限公司",
                "obj_type": "Company",
                "rel_type": "GUARANTEES",
                "external_biz_key": "APP-G2",
                "rel_props": {"amount_wanyuan": 200},
                "valid_from": "2026-01-11",
            },
            nli_score=0.81,
            trigger_reason="NLI_GRAY_ZONE",
        )
        t_rej = await tx.enqueue_review(
            doc_id=None,
            chunk_id=None,
            candidate_json={
                "subj_name": "误报企业有限公司",
                "subj_type": "Company",
                "obj_name": "无关企业有限公司",
                "obj_type": "Company",
                "rel_type": "GUARANTEES",
                "valid_from": "2026-01-12",
            },
            nli_score=0.65,
            trigger_reason="NLI_GRAY_ZONE",
        )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # 1. Validation rejections (`400`) on invalid contract combinations
        for idx, bad_payload in enumerate(
            (
                {"review_id": t_mod.review_id, "decision": "MODIFIED", "modified_candidate": {}, "reviewer_id": "r1", "review_note": "empty"},
                {"review_id": t_mod.review_id, "approve": True, "decision": "REJECTED", "reviewer_id": "r1", "review_note": "conflict"},
                {"review_id": t_mod.review_id, "decision": "REJECTED", "modified_candidate": {"rel_props": {"x": 1}}, "reviewer_id": "r1", "review_note": "bad"},
                {"review_id": t_mod.review_id, "decision": "APPROVED", "review_note": "missing_reviewer"},
                {"review_id": t_mod.review_id, "decision": "APPROVED", "reviewer_id": "r1"},
            )
        ):
            r_bad = await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_A", idem=f"np21-bad-{idx}"),
                json=bad_payload,
            )
            assert r_bad.status_code == 400

        # 2. Documented `MODIFIED` shape merges `modified_candidate`, persists DB status='APPROVED', returns review_status='MODIFIED'
        r_mod = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", idem="np21-mod-ok"),
            json={
                "review_id": t_mod.review_id,
                "decision": "MODIFIED",
                "modified_candidate": {
                    "obj_name": "人工修正后担保接收方有限公司",
                    "obj_type": "Company",
                    "rel_props": {"amount_wanyuan": 8888},
                },
                "reviewer_id": "rev_user_01",
                "review_note": "核对原始担保合同修正金额与对象名称",
            },
        )
        assert r_mod.status_code == 200
        b_mod = r_mod.json()
        assert b_mod["status"] == "APPROVED"
        assert b_mod["review_status"] == "MODIFIED"
        assert rt.storage.relational.reviews[t_mod.review_id].status == "APPROVED"  # type: ignore[attr-defined]
        mod_fact = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "MOD-G1"
        )
        assert mod_fact.rel_props["amount_wanyuan"] == 8888
        assert rt.storage.relational.entities[mod_fact.obj_entity_id].canonical_name == "人工修正后担保接收方有限公司"  # type: ignore[attr-defined]

        # 3. Documented `APPROVED` & `REJECTED` shapes
        r_app = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", idem="np21-app-ok"),
            json={
                "review_id": t_app.review_id,
                "decision": "APPROVED",
                "reviewer_id": "rev_user_01",
                "review_note": "复核无误通过",
            },
        )
        assert r_app.status_code == 200
        assert r_app.json()["status"] == "APPROVED"
        assert r_app.json()["review_status"] == "APPROVED"

        r_rej = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", idem="np21-rej-ok"),
            json={
                "review_id": t_rej.review_id,
                "decision": "REJECTED",
                "reviewer_id": "rev_user_02",
                "review_note": "证据不足驳回",
            },
        )
        assert r_rej.status_code == 200
        assert r_rej.json()["status"] == "REJECTED"
        assert r_rej.json()["review_status"] == "REJECTED"

    # 4. Verify write-governance endpoint count unified to 6 across code & docs
    repo_root = Path("/Users/ricky/Desktop/日常/KanonRAG")
    assert "6 Ingestion & Governance Endpoints" in (repo_root / "src/kanonrag/gateway/write_gateway/router.py").read_text(encoding="utf-8")
    assert "6 Write & Governance endpoints" in (repo_root / "src/kanonrag/gateway/write_gateway/schemas.py").read_text(encoding="utf-8")
    assert "6 个写入与治理接口" in (repo_root / "README.md").read_text(encoding="utf-8")
    assert "6 个写入治理接口" in (repo_root / "docs/api-reference.md").read_text(encoding="utf-8")
    assert "6 个 `/v1/ingestion/*`" in (repo_root / "docs/architecture.md").read_text(encoding="utf-8")
    assert "6 个 /v1/ingestion/*" in (repo_root / "docs/storage-and-deployment.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_reviewer_adversarial_multihop_policy_merge_ai_overwrite_and_supersede_upgrade() -> None:
    """Adversarial regression: merged PolicyDoc intersection across read/vector paths, AI_DERIVED_SUMMARY overwrite, facts:batch DOC_ID backfill, and SUPERSEDES upgrade."""
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    pub_md = "第一章 总则\n\n第一条 公开规则。\n".encode()
    clue_md = "第一章 总则\n\n第一条 线索规则。\n".encode()
    sec_md = "第一章 总则\n\n第一条 绝密规则。\n".encode()
    u_pub = await rt.storage.objects.put_object("kb-raw-docs", "raw/adv_pub.md", pub_md)
    u_clue = await rt.storage.objects.put_object("kb-raw-docs", "raw/adv_clue.md", clue_md)
    u_sec = await rt.storage.objects.put_object("kb-raw-docs", "raw/adv_sec.md", sec_md)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="adv-pub-1"),
            json={
                "doc_id": "doc_adv_pub",
                "doc_title": "星曜公开总则",
                "masked_doc_title": "公开总则",
                "doc_no": "公字〔2026〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_pub,
                "content_sha256": hashlib.sha256(pub_md).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="adv-clue-1"),
            json={
                "doc_id": "doc_adv_clue",
                "doc_title": "星曜未脱敏敏感线索细则",
                "masked_doc_title": "跨机构风控线索细则",
                "doc_no": "线字〔2026〕88号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "CROSS_ORG_CLUE",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-02",
                "valid_from": "2026-01-02",
                "content_uri": u_clue,
                "content_sha256": hashlib.sha256(clue_md).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-sec-1"),
            json={
                "doc_id": "doc_adv_sec",
                "doc_title": "星曜绝密代持黑名单细则",
                "masked_doc_title": "内部绝密细则",
                "doc_no": "密字〔2026〕99号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_SECRET"],
                "publish_date": "2026-01-03",
                "valid_from": "2026-01-03",
                "content_uri": u_sec,
                "content_sha256": hashlib.sha256(sec_md).hexdigest(),
            },
        )
        await rt.sync_once()
        pub_eid = make_entity_id("PolicyDoc", doc_id="doc_adv_pub")
        clue_eid = make_entity_id("PolicyDoc", doc_id="doc_adv_clue")
        sec_eid = make_entity_id("PolicyDoc", doc_id="doc_adv_sec")

        # 1. Multi-hop PolicyDoc merge chain (`PUB -> CLUE -> STRICT`) + post-merge fact + LIFO `SPLIT`
        m1 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", idem="adv-mrg-1"),
            json={
                "action_type": "MERGE",
                "source_entity_id": pub_eid,
                "target_entity_id": clue_eid,
                "operator_id": "gov",
                "reason": "pub_into_clue",
            },
        )
        assert m1.status_code == 200
        sem_clue = rt.storage.relational.graph_embeddings[mid][("ENTITY", clue_eid)].semantic_text  # type: ignore[attr-defined]
        assert "星曜未脱敏敏感线索细则" not in sem_clue
        assert "线字〔2026〕88号" not in sem_clue
        assert "跨机构风控线索细则" in sem_clue

        r_trav_clue = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [clue_eid], "max_hops": 1},
        )
        assert r_trav_clue.json()["nodes"][0]["canonical_name"] == "跨机构风控线索细则"

        m2 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-mrg-2"),
            json={
                "action_type": "MERGE",
                "source_entity_id": clue_eid,
                "target_entity_id": sec_eid,
                "operator_id": "gov",
                "reason": "clue_into_sec",
            },
        )
        assert m2.status_code == 200
        r_trav_sec = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [sec_eid], "max_hops": 1},
        )
        assert r_trav_sec.json()["nodes"] == []

        # Create a post-merge incoming fact onto `clue_eid` after splitting `m2` (`CLUE`), then split `m1`
        await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-spl-2"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": clue_eid,
                "parent_merge_id": m2.json()["lineage_id"],
                "operator_id": "gov",
                "reason": "undo_m2",
            },
        )
        m_sec_into_pub_prep = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", idem="adv-spl-1"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": pub_eid,
                "parent_merge_id": m1.json()["lineage_id"],
                "operator_id": "gov",
                "reason": "undo_m1",
            },
        )
        assert m_sec_into_pub_prep.status_code == 200

        # Merge `sec_eid -> pub_eid`, ingest a post-merge edge onto `pub_eid` (capped to STRICT_ISOLATED), then SPLIT -> uncapped to PUBLIC_FULL!
        m3 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-mrg-3"),
            json={
                "action_type": "MERGE",
                "source_entity_id": sec_eid,
                "target_entity_id": pub_eid,
                "operator_id": "gov",
                "reason": "sec_into_pub",
            },
        )
        assert m3.status_code == 200
        other_pub_md = "第一章 外部公开\n\n第一条 公开。\n".encode()
        u_opub = await rt.storage.objects.put_object("kb-raw-docs", "raw/adv_opub.md", other_pub_md)
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="adv-opub-1"),
            json={
                "doc_id": "doc_adv_opub",
                "doc_title": "独立公开制度",
                "masked_doc_title": "独立公开",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-04",
                "valid_from": "2026-01-04",
                "content_uri": u_opub,
                "content_sha256": hashlib.sha256(other_pub_md).hexdigest(),
            },
        )
        await rt.sync_once()
        opub_eid = make_entity_id("PolicyDoc", doc_id="doc_adv_opub")
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-post-mrg-f"),
            json={
                "batch_source": "POL",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": opub_eid,
                        "obj_entity_id": pub_eid,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-10",
                    }
                ],
            },
        )
        f_post = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == opub_eid and f.obj_entity_id == pub_eid
        )
        assert f_post.effective_visibility_tier == "STRICT_ISOLATED"

        await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-spl-3"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": sec_eid,
                "parent_merge_id": m3.json()["lineage_id"],
                "operator_id": "gov",
                "reason": "undo_m3",
            },
        )
        assert rt.storage.relational.facts[f_post.fact_id].effective_visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]

        # 2. `AI_DERIVED_SUMMARY` overwrite of existing `PUBLIC_FULL` policy deactivates chunks & caps incoming facts
        ai_tgt_md = "第一章 原文\n\n第一条 原公开条款。\n".encode()
        ai_cal_md = "第一章 指引\n\n第一条 依照《待阻断公开制度》（公阻〔2026〕5号）第一条执行。\n".encode()
        u_ait = await rt.storage.objects.put_object("kb-raw-docs", "raw/adv_ait.md", ai_tgt_md)
        u_aic = await rt.storage.objects.put_object("kb-raw-docs", "raw/adv_aic.md", ai_cal_md)
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="adv-ait-1"),
            json={
                "doc_id": "doc_adv_ait",
                "doc_title": "待阻断公开制度",
                "masked_doc_title": "公开制度",
                "doc_no": "公阻〔2026〕5号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_ait,
                "content_sha256": hashlib.sha256(ai_tgt_md).hexdigest(),
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", idem="adv-aic-1"),
            json={
                "doc_id": "doc_adv_aic",
                "doc_title": "外部引用指引",
                "masked_doc_title": "引用指引",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-02",
                "valid_from": "2026-01-02",
                "content_uri": u_aic,
                "content_sha256": hashlib.sha256(ai_cal_md).hexdigest(),
            },
        )
        await rt.sync_once()
        r_block = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-ait-block"),
            json={
                "doc_id": "doc_adv_ait",
                "doc_title": "绝密AI摘要",
                "masked_doc_title": "内部摘要",
                "doc_category": "POLICY",
                "provenance_type": "AI_DERIVED_SUMMARY",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_SECRET"],
                "publish_date": "2026-01-05",
                "valid_from": "2026-01-05",
                "content_uri": u_ait,
                "content_sha256": hashlib.sha256(b"ai_summary").hexdigest(),
            },
        )
        assert r_block.status_code == 200
        assert [
            c
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_adv_ait" and c.is_active
        ] == []
        ait_refs = [
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.rel_props.get("obj_doc_id") == "doc_adv_ait"
        ]
        assert ait_refs and all(f.effective_visibility_tier == "STRICT_ISOLATED" for f in ait_refs)

        # 3. `facts:batch` PolicyDoc without `DOC_ID:` alias backfills `DOC_ID:` and blocks cross-org read!
        rt.auto_sync_in_standalone = False
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-qdoc-1"),
            json={
                "doc_id": "doc_adv_queued_sec",
                "doc_title": "排队中绝密制度",
                "masked_doc_title": "排队制度",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_SECRET"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_sec,
                "content_sha256": hashlib.sha256(sec_md).hexdigest(),
            },
        )
        qsec_eid = make_entity_id("PolicyDoc", doc_id="doc_adv_queued_sec")
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-qbat-1"),
            json={
                "batch_source": "POL",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {"entity_id": qsec_eid, "entity_type": "PolicyDoc", "canonical_name": "排队中绝密制度"}
                ],
                "facts": [
                    {
                        "subj_entity_id": qsec_eid,
                        "obj_entity_id": pub_eid,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-06",
                    }
                ],
            },
        )
        await rt.mod_2a.poll_and_dispatch_once()
        await rt.graph_consumer.poll_all_partitions_once()
        await rt.vector_consumer.poll_all_partitions_once()
        assert "DOC_ID:doc_adv_queued_sec" in rt.storage.relational.entities[qsec_eid].normalized_aliases  # type: ignore[attr-defined]
        r_qtrav = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [qsec_eid], "max_hops": 1},
        )
        assert r_qtrav.json()["nodes"] == []
        rt.auto_sync_in_standalone = True
        await rt.sync_once()

        # 4. `versions:supersede` with `STRICT_ISOLATED` new_doc upgrades `SUPERSEDES` to `PUBLIC_FULL` when new_doc upgrades,
        #    and historical (`valid_to IS NOT NULL`) chunk-backed facts downgrade/upgrade in `snapshot:history`!
        await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-sup-up"),
            json={
                "old_doc_id": "doc_adv_opub",
                "new_doc_id": "doc_adv_sec",
                "effective_end_date": "2026-02-01",
                "operator_id": "gov",
                "reason": "sup",
            },
        )
        sup_f = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == sec_eid and f.obj_entity_id == opub_eid and f.rel_type == "SUPERSEDES"
        )
        assert sup_f.effective_visibility_tier == "STRICT_ISOLATED"

        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", idem="adv-sec-upgrade-pub"),
            json={
                "doc_id": "doc_adv_sec",
                "doc_title": "星曜原隔离现公开细则",
                "masked_doc_title": "公开细则",
                "doc_no": "密字〔2026〕99号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-03",
                "valid_from": "2026-01-03",
                "content_uri": u_sec,
                "content_sha256": hashlib.sha256(sec_md).hexdigest(),
            },
        )
        assert rt.storage.relational.facts[sup_f.fact_id].effective_visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]

        # Historical (`valid_to IS NOT NULL`) fact referencing `doc_adv_pub` chunk caps in `snapshot:history` upon downgrade!
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="adv-hist-ents"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_adv_c1", "entity_type": "Company", "canonical_name": "历史甲企业有限公司", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_adv_c2", "entity_type": "Company", "canonical_name": "历史乙企业有限公司", "cert_no": "913101009876548832"},
                ],
                "facts": [
                    {"subj_entity_id": "ent_adv_c1", "obj_entity_id": "ent_adv_c2", "rel_type": "IMPLICIT_ASSOC", "valid_from": "2023-01-01", "valid_to": "2023-06-01"}
                ],
            },
        )
        pub_cid = next(
            c.chunk_id
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_adv_pub" and c.is_active and c.chunk_type != "DIRECTORY_NODE"
        )
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_adv_pub",
                facts=[
                    CandidateFactInput(
                        subj_entity_id="ent_adv_c1",
                        obj_entity_id="ent_adv_c2",
                        rel_type="GUARANTEES",
                        external_biz_key="HIST-CHUNK-1",
                        source_channel="DOC_EXTRACT",
                        authority_rank=60,
                        source_chunk_ids=[pub_cid],
                        valid_from=date(2024, 1, 1),
                        valid_to=date(2024, 12, 31),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_ANALYST"],
                    )
                ],
            )
        )
        await rt.sync_once()
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-pub-downgrade-sec"),
            json={
                "doc_id": "doc_adv_pub",
                "doc_title": "星曜公开总则",
                "masked_doc_title": "公开总则",
                "doc_no": "公字〔2026〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_SECRET"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_pub,
                "content_sha256": hashlib.sha256(pub_md).hexdigest(),
            },
        )
        r_hist_b = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"entity_ids": ["ent_adv_c1"], "as_of_valid_date": "2024-06-01"},
        )
        assert r_hist_b.json()["verified_facts"] == []


@pytest.mark.asyncio
async def test_reviewer_adversarial_reviews_modified_inactive_rel_hints_outbox_intrascn_and_pg_savepoint() -> None:
    """Adversarial regression: MODIFIED AUTHORITY_RANK_SUPPRESSED Person cert override & validation, custom rel keyword hints, standby intra-SCN split guard, and PG savepoint."""
    from kanonrag.core.domain.models import EntityRecord
    from kanonrag.storage.postgres.partition_manager import PostgresPartitionManager
    from kanonrag.storage.postgres.repositories import PostgresTxSession

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    rt.storage.relational.ontology_rules["CONTROLS_LEGACY"] = OntologySchemaRule(  # type: ignore[attr-defined]
        ontology_version="v1.2",
        rel_type="CONTROLS_LEGACY",
        allowed_subj_types=["Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="NONE",
        ppr_edge_weight=1.0,
        extract_json_schema={"type": "object"},
        nli_hypothesis_tpl="{subj_name}实际控制{obj_name}",
        is_active=True,
    )

    async with rt.storage.relational.transaction() as tx:
        p1 = make_entity_id("Person", cert_no_hmac="a" * 64)
        c1 = make_entity_id("Company", cert_no_hmac="b" * 64)
        c2 = make_entity_id("Company", cert_no_hmac="c" * 64)
        now = datetime.now(UTC)
        await tx.upsert_entity(EntityRecord(p1, "Person", "张三", [], "a" * 64, None, "110***11", "正常", "VERIFIED", None, 1, "0/1", 1, now, now))
        await tx.upsert_entity(EntityRecord(c1, "Company", "目标企业有限公司", [], "b" * 64, None, "913***21", "正常", "VERIFIED", None, 1, "0/1", 1, now, now))
        await tx.upsert_entity(EntityRecord(c2, "Company", "天枢控股集团有限公司", [], "c" * 64, None, "913***32", "正常", "VERIFIED", None, 1, "0/1", 1, now, now))
        sup_rev = await tx.enqueue_review(
            doc_id=None,
            chunk_id=None,
            candidate_json={
                "subj_entity_id": p1,
                "obj_entity_id": c1,
                "rel_type": "LEGAL_REP_OF",
                "rel_sub_type": "",
                "external_biz_key": "",
                "rel_props": {},
                "authority_rank": 50,
                "valid_from": "2025-06-01",
                "valid_to": None,
                "effective_visibility_tier": "STRICT_ISOLATED",
                "owner_org_codes": ["ORG_A"],
                "effective_acl_roles": ["ROLE_A_SECRET"],
            },
            nli_score=0.88,
            trigger_reason="AUTHORITY_RANK_SUPPRESSED",
        )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # 1. Malformed cert_no or ACL privilege escalation in `modified_candidate` rejected with 400 (never 500 or ACL leak!)
        for idx, bad_mc in enumerate(
            (
                {"subj_cert_no": "   ", "subj_name": "王五"},
                {"subj_cert_no": " - - ", "subj_name": "王五"},
                {"effective_visibility_tier": "PUBLIC_FULL"},
                {"authority_rank": 999},
                {"rel_props": "not_a_dict"},
            )
        ):
            r_bad = await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem=f"adv-rev-bad-{idx}"),
                json={
                    "review_id": sup_rev.review_id,
                    "decision": "MODIFIED",
                    "modified_candidate": bad_mc,
                    "reviewer_id": "rev_1",
                    "review_note": "check_400",
                },
            )
            assert r_bad.status_code == 400

        # 2. Valid `MODIFIED` on `AUTHORITY_RANK_SUPPRESSED` `LEGAL_REP_OF` overriding `subj_cert_no` without `subj_type`
        #    inherits `Person` from `p1` and succeeds with 200!
        r_ok = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET,ROLE_KG_GOVERNOR", idem="adv-rev-ok"),
            json={
                "review_id": sup_rev.review_id,
                "decision": "MODIFIED",
                "modified_candidate": {"subj_cert_no": "310101198808083452", "subj_name": "王五"},
                "reviewer_id": "rev_1",
                "review_note": "修正法人身份证与姓名",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "APPROVED"
        assert r_ok.json()["review_status"] == "MODIFIED"

        # 3. Deactivated custom ontology relation `CONTROLS_LEGACY` recalled in historical `retrieve_evidence` even when query contains '实际控制'
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="adv-hist-ctrl"),
            json={
                "batch_source": "DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": c2,
                        "obj_entity_id": c1,
                        "rel_type": "CONTROLS_LEGACY",
                        "valid_from": "2024-01-01",
                        "valid_to": "2024-12-31",
                    }
                ],
            },
        )
        await rt.sync_once()
        rt.storage.relational.ontology_rules["CONTROLS_LEGACY"].is_active = False  # type: ignore[attr-defined]
        r_ev = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_A"),
            json={
                "query": "截至2024年6月1日天枢控股集团有限公司实际控制情况",
                "seed_entity_ids": [c2],
                "as_of_valid_date": "2024-06-01",
            },
        )
        assert r_ev.status_code == 200
        assert any(f["rel_type"] == "CONTROLS_LEGACY" for f in r_ev.json()["verified_facts"])

    # 4. Standby worker `drop_expired_daily_partitions` spares intra-SCN split (`(500, 2)` vs `(500, 5)`) and drops once `(500, 5)` consumed
    seq_state = {"cursor_seq": 2}

    class _IntraScnConn:
        async def execute(self, sql: str, *args: Any) -> str:
            return "OK"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            return [{"part_name": f"{args[0]}_p20250101"}]

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "SELECT MAX(commit_scn)" in sql:
                return 500
            if "SELECT MAX(tx_op_seq)" in sql:
                return 5
            if "SELECT MAX(last_seq)" in sql:
                return seq_state["cursor_seq"]
            if "FROM kb_outbox_consumer_cursor" in sql:
                return 500
            return None

    class _IntraScnPool:
        @asynccontextmanager
        async def acquire(self):
            yield _IntraScnConn()

    pm_intra = PostgresPartitionManager(_IntraScnPool())  # type: ignore[arg-type]
    assert await pm_intra.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4), retention_days=7, max_consumed_scn=None
    ) == ["kb_idempotency_keys_p20250101"]
    seq_state["cursor_seq"] = 5
    assert await pm_intra.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4), retention_days=7, max_consumed_scn=None
    ) == ["kb_idempotency_keys_p20250101", "kb_outbox_events_p20250101"]

    # 5. `PostgresTxSession.find_document_by_policy_entity_id` wraps SQL in a SAVEPOINT so `sha256()` failure never aborts outer PG tx
    savepoint_entered = False
    outer_aborted = False

    class _SavepointConn:
        @asynccontextmanager
        async def transaction(self):
            nonlocal savepoint_entered
            savepoint_entered = True
            yield

        async def fetchrow(self, sql: str, *args: Any) -> Any:
            nonlocal outer_aborted
            if "sha256(" in sql:
                if not savepoint_entered:
                    outer_aborted = True
                raise RuntimeError("function sha256(bytea) does not exist")
            if outer_aborted:
                raise RuntimeError("InFailedSqlTransactionError")
            return {"timeline_id": 1, "lsn": "0/10"}

    pg_tx = PostgresTxSession(_SavepointConn())  # type: ignore[arg-type]
    assert await pg_tx.find_document_by_policy_entity_id("ent_doc_deadbeef") is None
    assert savepoint_entered is True
    assert outer_aborted is False
    await pg_tx.prepare_lsn_anchor()


@pytest.mark.asyncio
async def test_r3_p0_1_unindexed_policy_and_clause_strict_isolation_clue_masking_and_cross_org_hijack_guard() -> None:
    """R3-P0-1: Unindexed VERIFIED/PROVISIONAL PolicyDoc & Clause enforce STRICT_ISOLATED, mask CROSS_ORG_CLUE, strip internal aliases, and block cross-org hijack."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    sec_pol_title = "星曜绝密内部并购办法"
    sec_cls_title = "星曜绝密内部并购办法 第九条"
    clue_pol_title = "星曜跨机构受限授信指引"
    clue_cls_title = "星曜跨机构受限授信指引 第三条"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # 1. Seed VERIFIED unindexed STRICT_ISOLATED & CROSS_ORG_CLUE PolicyDoc + Clause in ORG_A via facts:batch
        r_batch = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="r3-p01-seed"),
            json={
                "batch_source": "POL_REG",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_doc_sec_u",
                        "entity_type": "PolicyDoc",
                        "canonical_name": sec_pol_title,
                        "normalized_aliases": ["DOC_ID:unidx_sec_pol", "星曜绝密并购简称"],
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_cls_sec_u",
                        "entity_type": "Clause",
                        "canonical_name": sec_cls_title,
                        "normalized_aliases": ["CLAUSE:unidx_sec_pol:第九条", "第九条绝密条款"],
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_doc_clue_u",
                        "entity_type": "PolicyDoc",
                        "canonical_name": clue_pol_title,
                        "normalized_aliases": ["DOC_ID:unidx_clue_pol", "授信指引内部简称"],
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_cls_clue_u",
                        "entity_type": "Clause",
                        "canonical_name": clue_cls_title,
                        "normalized_aliases": ["CLAUSE:unidx_clue_pol:第三条", "第三条内部细则"],
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_doc_pub_anchor",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "外部公开基准办法",
                        "normalized_aliases": ["DOC_ID:unidx_pub_anchor"],
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_cls_sec_u",
                        "obj_entity_id": "ent_doc_sec_u",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                    {
                        "subj_entity_id": "ent_doc_pub_anchor",
                        "obj_entity_id": "ent_doc_clue_u",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-02",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_doc_pub_anchor",
                        "obj_entity_id": "ent_cls_clue_u",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-03",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_doc_pub_anchor",
                        "obj_entity_id": "ent_doc_sec_u",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-04",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                ],
            },
        )
        assert r_batch.status_code == 200
        await rt.sync_once()

        # Table-8 semantic_text for CROSS_ORG_CLUE PolicyDoc/Clause MUST NOT contain raw titles or aliases!
        for t_id, expected_mask in (("ent_doc_clue_u", "内部制度"), ("ent_cls_clue_u", "内部条款")):
            grec = rt.storage.relational.graph_embeddings[mid][("ENTITY", t_id)]  # type: ignore[attr-defined]
            assert grec.visibility_tier == "CROSS_ORG_CLUE"
            assert expected_mask in grec.semantic_text
            assert clue_pol_title not in grec.semantic_text
            assert clue_cls_title not in grec.semantic_text
            assert "授信指引内部简称" not in grec.semantic_text
            assert "第三条内部细则" not in grec.semantic_text
            assert "CLAUSE:" not in grec.semantic_text

        # 2. ORG_B cannot resolve STRICT_ISOLATED or secret-probe CROSS_ORG_CLUE or internal CLAUSE:/DOC_ID: aliases
        now_ms = int(time.time() * 1000)
        b_ctx = ReadRequestContext(
            "tr_r3_p01_b", "/v1/query/entities:resolve", "b_user", "ORG_B", ["ROLE_ANALYST"], now_ms, now_ms + 3000
        )
        res_b = await rt.retrieval.mod_3a.resolve_entities_direct(
            b_ctx,
            [
                {"mention_key": "m_sec_pol", "entity_type": "PolicyDoc", "name": sec_pol_title},
                {"mention_key": "m_sec_cls", "entity_type": "Clause", "name": sec_cls_title},
                {"mention_key": "m_clue_pol", "entity_type": "PolicyDoc", "name": clue_pol_title},
                {"mention_key": "m_clue_alias", "entity_type": "PolicyDoc", "name": "授信指引内部简称"},
                {"mention_key": "m_clue_cls", "entity_type": "Clause", "name": clue_cls_title},
                {"mention_key": "m_internal_cls", "entity_type": "Clause", "name": "CLAUSE:unidx_clue_pol:第三条"},
                {"mention_key": "m_internal_doc", "entity_type": "PolicyDoc", "name": "DOC_ID:unidx_pub_anchor"},
            ],
        )
        assert all(item["match_type"] == "UNRESOLVED" and item["canonical_entity"] is None for item in res_b)

        # 3. ORG_B traversing from ent_doc_sec_u / ent_cls_sec_u sees NOTHING; traversing from ent_doc_pub_anchor
        #    sees ONLY masked CROSS_ORG_CLUE nodes ("内部制度" / "内部条款") and zero STRICT_ISOLATED nodes!
        r_trav_sec_b = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": ["ent_doc_sec_u", "ent_cls_sec_u"], "max_hops": 1},
        )
        assert r_trav_sec_b.status_code == 200
        assert r_trav_sec_b.json()["nodes"] == []
        assert r_trav_sec_b.json()["verified_edges"] == []
        assert r_trav_sec_b.json()["cross_org_clue_edges"] == []

        r_trav_pub_b = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": ["ent_doc_pub_anchor"], "max_hops": 1},
        )
        assert r_trav_pub_b.status_code == 200
        nodes_by_id = {n["entity_id"]: n for n in r_trav_pub_b.json()["nodes"]}
        assert "ent_doc_sec_u" not in nodes_by_id
        assert nodes_by_id["ent_doc_clue_u"]["canonical_name"] == "内部制度"
        assert nodes_by_id["ent_cls_clue_u"]["canonical_name"] == "内部条款"
        for secret_s in (sec_pol_title, sec_cls_title, clue_pol_title, clue_cls_title, "授信指引内部简称"):
            assert secret_s not in r_trav_pub_b.text

        # Authorized ORG_A sees real names
        r_trav_a = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST"),
            json={"start_entity_ids": ["ent_doc_pub_anchor"], "max_hops": 1},
        )
        a_nodes = {n["entity_id"]: n for n in r_trav_a.json()["nodes"]}
        assert a_nodes["ent_doc_sec_u"]["canonical_name"] == sec_pol_title
        assert a_nodes["ent_doc_clue_u"]["canonical_name"] == clue_pol_title
        assert a_nodes["ent_cls_clue_u"]["canonical_name"] == clue_cls_title

        # 4. Cross-org ACL hijack defense across facts:batch, document ingestion, and reviews:decide (even across merge chain!)
        r_hijack_batch = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r3-p01-hijack-batch"),
            json={
                "batch_source": "ATK_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_doc_pub_anchor",
                        "obj_entity_id": "ent_doc_sec_u",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_hijack_batch.status_code == 403

        # Merge a redirect stub `ent_doc_sec_alias` -> `ent_doc_sec_u` in ORG_A, then test ORG_B hijacking via redirect ID!
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC", idem="r3-p01-stub"),
            json={
                "batch_source": "POL_REG",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_doc_sec_stub",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "并购办法历史代号",
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_doc_sec_stub",
                        "obj_entity_id": "ent_doc_sec_u",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-05",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    }
                ],
            },
        )
        r_m_stub = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_KG_GOVERNOR", idem="r3-p01-mrg-stub"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_doc_sec_stub",
                "target_entity_id": "ent_doc_sec_u",
                "operator_id": "gov_a",
                "reason": "merge_stub",
            },
        )
        assert r_m_stub.status_code == 200

        # ORG_B submits PUBLIC_FULL policy citing `《星曜绝密内部并购办法》`: disambiguator MUST NOT attach to ent_doc_sec_u!
        b_pol_bytes = f"第一章 公开规则\n\n第一条 参照《{sec_pol_title}》执行。\n".encode()
        b_pol_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r3_p01_b_pol.md", b_pol_bytes)
        r_b_doc = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r3-p01-b-doc"),
            json={
                "doc_id": "doc_r3_p01_b_pub",
                "doc_title": "乙机构公开管理办法",
                "masked_doc_title": "乙机构公开办法",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-10",
                "valid_from": "2026-02-10",
                "content_uri": b_pol_uri,
                "content_sha256": hashlib.sha256(b_pol_bytes).hexdigest(),
            },
        )
        assert r_b_doc.status_code == 202
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_doc_sec_u")].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]

        # ORG_B review decision attempting to bind merged `ent_doc_sec_stub` -> `ent_doc_sec_u` is rejected with 403!
        async with rt.storage.relational.transaction() as tx:
            rev_rec = await tx.enqueue_review(
                doc_id="doc_r3_p01_b_pub",
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": make_entity_id("PolicyDoc", doc_id="doc_r3_p01_b_pub"),
                    "obj_name": sec_pol_title,
                    "obj_type": "PolicyDoc",
                    "rel_type": "REFERS_TO",
                    "valid_from": "2026-02-10",
                },
                nli_score=0.72,
                trigger_reason="NLI_GRAY_ZONE",
            )
        r_rev_hijack_id = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_B", roles="ROLE_KG_GOVERNOR", idem="r3-p01-rev-hijack-id"),
            json={
                "review_id": rev_rec.review_id,
                "decision": "MODIFIED",
                "modified_candidate": {"obj_entity_id": "ent_doc_sec_stub"},
                "reviewer_id": "rev_b",
                "review_note": "attempt_redirect_hijack",
            },
        )
        assert r_rev_hijack_id.status_code == 403

        # Approving by name isolates into ORG_B's own ext_ORG_B_... node without touching ent_doc_sec_u!
        r_rev_safe = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_B", roles="ROLE_KG_GOVERNOR", idem="r3-p01-rev-safe"),
            json={
                "review_id": rev_rec.review_id,
                "decision": "APPROVED",
                "reviewer_id": "rev_b",
                "review_note": "approve_isolated_ext",
            },
        )
        assert r_rev_safe.status_code == 200
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_doc_sec_u")].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_r3_p0_2_cross_org_doc_overwrite_403_same_org_ai_summary_acl_preservation_and_mixed_policy_merge_split() -> None:
    """R3-P0-2: Cross-org doc overwrite returns 403, same-org AI_DERIVED_SUMMARY never relaxes ACL, and mixed indexed+unindexed policy merge preserves strictest ACL & masks clues."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    sec_doc_title = "星曜绝密投委会否决细则"
    sec_md = "第一章 否决权\n\n第一条 一票否决。\n".encode()
    sec_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r3_p02_sec.md", sec_md)

    pub_doc_title = "行业通用公开授信总则"
    pub_md = "第一章 总则\n\n第一条 公开规范。\n".encode()
    pub_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r3_p02_pub.md", pub_md)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_s1 = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SEC", idem="r3-p02-sec-1"),
            json={
                "doc_id": "doc_r3_sec_ai",
                "doc_title": sec_doc_title,
                "masked_doc_title": "内部绝密制度A",
                "doc_no": "星密〔2026〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_SEC"],
                "publish_date": "2026-01-10",
                "valid_from": "2026-01-10",
                "content_uri": sec_uri,
                "content_sha256": hashlib.sha256(sec_md).hexdigest(),
            },
        )
        assert r_s1.status_code == 202
        r_p1 = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_ANALYST", idem="r3-p02-pub-1"),
            json={
                "doc_id": "doc_r3_pub_base",
                "doc_title": pub_doc_title,
                "masked_doc_title": "公开总则",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-10",
                "valid_from": "2026-01-10",
                "content_uri": pub_uri,
                "content_sha256": hashlib.sha256(pub_md).hexdigest(),
            },
        )
        assert r_p1.status_code == 202
        await rt.sync_once()

        # 1. Cross-org overwrite / impersonation / supersede MUST return 403!
        r_cross_imp = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r3-p02-cross-imp"),
            json={
                "doc_id": "doc_r3_new_imp",
                "doc_title": "伪造甲机构文档",
                "masked_doc_title": "伪造文档",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-15",
                "valid_from": "2026-01-15",
                "content_uri": pub_uri,
                "content_sha256": hashlib.sha256(pub_md).hexdigest(),
            },
        )
        assert r_cross_imp.status_code == 403

        r_cross_ai = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r3-p02-cross-ai"),
            json={
                "doc_id": "doc_r3_sec_ai",
                "doc_title": "外部摘要覆盖",
                "masked_doc_title": "外部摘要",
                "doc_category": "POLICY",
                "provenance_type": "AI_DERIVED_SUMMARY",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-15",
                "valid_from": "2026-01-15",
                "content_uri": "s3://kb-raw-docs/ai.md",
                "content_sha256": "a" * 64,
            },
        )
        assert r_cross_ai.status_code == 403

        r_cross_sup = await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_B", roles="ROLE_KG_GOVERNOR", idem="r3-p02-cross-sup"),
            json={
                "old_doc_id": "doc_r3_sec_ai",
                "new_doc_id": None,
                "effective_end_date": "2026-03-01",
                "operator_id": "gov_b",
                "reason": "cross_org_supersede",
            },
        )
        assert r_cross_sup.status_code == 403

        # 2. Same-org AI_DERIVED_SUMMARY with PUBLIC_FULL MUST NOT declassify doc_r3_sec_ai or leak secret title!
        r_same_ai = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_ANALYST", idem="r3-p02-same-ai"),
            json={
                "doc_id": "doc_r3_sec_ai",
                "doc_title": "大模型生成公开摘要",
                "masked_doc_title": "公开摘要脱敏",
                "doc_category": "POLICY",
                "provenance_type": "AI_DERIVED_SUMMARY",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_A_SEC", "ROLE_ANALYST"],
                "publish_date": "2026-01-20",
                "valid_from": "2026-01-20",
                "content_uri": "s3://kb-raw-docs/same_ai.md",
                "content_sha256": "b" * 64,
            },
        )
        assert r_same_ai.status_code == 200
        assert r_same_ai.json()["ingest_status"] == "BLOCKED"
        await rt.sync_once()

        stored_sec_doc = rt.storage.relational.documents["doc_r3_sec_ai"]  # type: ignore[attr-defined]
        assert stored_sec_doc.visibility_tier == "STRICT_ISOLATED"
        assert stored_sec_doc.acl_roles == ["ROLE_A_SEC"]
        sec_doc_eid = make_entity_id("PolicyDoc", doc_id="doc_r3_sec_ai")
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", sec_doc_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]

        r_probe_b_after_ai = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [sec_doc_eid], "max_hops": 1},
        )
        assert r_probe_b_after_ai.json()["nodes"] == []
        assert sec_doc_title not in r_probe_b_after_ai.text

        # 3. Mixed Indexed (`doc_r3_pub_base`) + Unindexed (`STRICT_ISOLATED` & `CROSS_ORG_CLUE`) Policy Merge & Split!
        pub_eid = make_entity_id("PolicyDoc", doc_id="doc_r3_pub_base")
        u_sec_title = "星曜绝密内部并购否决办法"
        u_clue_title = "星曜跨机构受限尽调规程"
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="r3-p02-unidx-seed"),
            json={
                "batch_source": "POL_MIX",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_doc_sec_u1",
                        "entity_type": "PolicyDoc",
                        "canonical_name": u_sec_title,
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_doc_clue_u1",
                        "entity_type": "PolicyDoc",
                        "canonical_name": u_clue_title,
                        "normalized_aliases": ["尽调规程内参简称"],
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_doc_sec_u1",
                        "obj_entity_id": pub_eid,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-12",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                    {
                        "subj_entity_id": "ent_doc_clue_u1",
                        "obj_entity_id": pub_eid,
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-13",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        await rt.sync_once()

        # 3a. Merge `ent_doc_sec_u1` (sole fact becomes SELF_MASKED self-loop!) into `pub_eid`
        r_m_sec = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_KG_GOVERNOR", idem="r3-p02-mrg-sec"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_doc_sec_u1",
                "target_entity_id": pub_eid,
                "operator_id": "gov_a",
                "reason": "merge_unindexed_sec_into_pub",
            },
        )
        assert r_m_sec.status_code == 200
        await rt.sync_once()

        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        r_b_mixed_sec = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pub_eid], "max_hops": 1},
        )
        assert r_b_mixed_sec.json()["nodes"] == []
        assert u_sec_title not in r_b_mixed_sec.text

        # Reconciler actively rebuilds deleted Table-8 row with STRICT_ISOLATED on mixed policy!
        from kanonrag.core.codecs.ids import compute_bucket_id

        rt.storage.relational.graph_embeddings[mid].pop(("ENTITY", pub_eid))  # type: ignore[attr-defined]
        await rt.reconciler.reconcile_single_bucket("VEC_ENTITY", compute_bucket_id(pub_eid))
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]

        # SPLIT restores `pub_eid` to PUBLIC_FULL and `ent_doc_sec_u1` to STRICT_ISOLATED!
        r_sp_sec = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_KG_GOVERNOR", idem="r3-p02-spl-sec"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": "ent_doc_sec_u1",
                "parent_merge_id": r_m_sec.json()["lineage_id"],
                "operator_id": "gov_a",
                "reason": "split_unindexed_sec",
            },
        )
        assert r_sp_sec.status_code == 200
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)].visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]
        assert not any(a.startswith("UNINDEXED_POL:") for a in rt.storage.relational.entities[pub_eid].normalized_aliases)  # type: ignore[attr-defined]

        # 3b. Merge `ent_doc_clue_u1` into `pub_eid`: tier becomes CROSS_ORG_CLUE and secret title/aliases are masked!
        r_m_clue = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_ANALYST,ROLE_KG_GOVERNOR", idem="r3-p02-mrg-clue"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_doc_clue_u1",
                "target_entity_id": pub_eid,
                "operator_id": "gov_a",
                "reason": "merge_unindexed_clue_into_pub",
            },
        )
        assert r_m_clue.status_code == 200
        await rt.sync_once()

        g_mixed_clue = rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)]  # type: ignore[attr-defined]
        assert g_mixed_clue.visibility_tier == "CROSS_ORG_CLUE"
        assert u_clue_title not in g_mixed_clue.semantic_text
        assert "尽调规程内参简称" not in g_mixed_clue.semantic_text

        r_b_mixed_clue = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pub_eid], "max_hops": 1},
        )
        assert r_b_mixed_clue.json()["nodes"][0]["canonical_name"] == "内部制度"
        assert u_clue_title not in r_b_mixed_clue.text

        await rt.model_switcher.switch_to_model("kanon-embed-r3-mixed")
        g_sw = rt.storage.relational.graph_embeddings["kanon-embed-r3-mixed"][("ENTITY", pub_eid)]  # type: ignore[attr-defined]
        assert g_sw.visibility_tier == "CROSS_ORG_CLUE"
        assert u_clue_title not in g_sw.semantic_text
        assert "尽调规程内参简称" not in g_sw.semantic_text


@pytest.mark.asyncio
async def test_r3_p1_1_active_leader_and_standby_preserve_outbox_partition_mid_scn_batch() -> None:
    """R3-P1-1: Active leader and standby workers never drop expired outbox partition mid-SCN batch (`(500, 2)` vs `(500, 5)`)."""
    import json

    from kanonrag.storage.postgres.partition_manager import PostgresPartitionManager
    from kanonrag.synchronization.mod_2a_cdc_dispatcher.capture import OutboxGapBarrierScanner
    from kanonrag.synchronization.mod_2a_cdc_dispatcher.dispatcher import Mod2ACdcDispatcher

    outbox_rows = [
        {
            "created_date": date(2025, 1, 1),
            "event_id": f"ev_500_{seq}",
            "commit_scn": 500,
            "tx_op_seq": seq,
            "routing_key": f"rk_{seq}",
            "event_type": "ENTITY_UPSERT",
            "payload": json.dumps({"entity_id": f"e_{seq}"}),
        }
        for seq in range(1, 6)
    ]
    cursor_state: dict[str, int] = {"last_scn": 0, "last_seq": 0}

    class _LeaderOutboxConn:
        def is_closed(self) -> bool:
            return False

        async def execute(self, sql: str, *args: Any) -> str:
            if "INSERT INTO kb_outbox_consumer_cursor" in sql:
                cursor_state["last_scn"] = int(args[1])
                cursor_state["last_seq"] = int(args[2])
            return "OK"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if "FROM kb_outbox_events" in sql:
                last_scn, last_seq, lim = int(args[0]), int(args[1]), int(args[2])
                eligible = [
                    r
                    for r in outbox_rows
                    if r["commit_scn"] > last_scn
                    or (r["commit_scn"] == last_scn and r["tx_op_seq"] > last_seq)
                ]
                return eligible[:lim]
            if "pg_inherits" in sql:
                return [{"part_name": f"{args[0]}_p20250101"}]
            return []

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            if "FROM kb_outbox_consumer_cursor WHERE scanner_id" in sql:
                if cursor_state["last_scn"] == 0:
                    return None
                return dict(cursor_state)
            return None

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "pg_try_advisory_lock" in sql:
                return True
            if "SELECT MAX(commit_scn)" in sql:
                return 500
            if "SELECT MAX(tx_op_seq)" in sql:
                return 5
            if "SELECT MAX(last_seq)" in sql:
                return cursor_state["last_seq"] if cursor_state["last_scn"] == int(args[0]) else None
            if "FROM kb_outbox_consumer_cursor" in sql:
                return cursor_state["last_scn"]
            return None

    class _LeaderOutboxPool:
        @asynccontextmanager
        async def acquire(self):
            yield _LeaderOutboxConn()

    pool = _LeaderOutboxPool()
    bundle = create_standalone_storage_bundle()
    scanner = OutboxGapBarrierScanner(pool)  # type: ignore[arg-type]
    dispatcher = Mod2ACdcDispatcher(
        KanonSettings(runtime_mode="standalone"), bundle.relational, bundle.bus, outbox_scanner=scanner
    )
    pmgr = PostgresPartitionManager(pool)  # type: ignore[arg-type]

    # Poll 2 of 5 ops in SCN 500: scanner is at (500, 2) with `_hit_batch_limit == True`
    dispatched_1 = await dispatcher.poll_and_dispatch_once(limit=2)
    assert dispatched_1 == 2
    assert (scanner.last_scn, scanner.last_seq) == (500, 2)
    assert scanner._hit_batch_limit is True
    assert dispatcher.max_consumed_outbox_scn() == 499

    # Layer 1 + Layer 2: BOTH `max_consumed_outbox_scn()` (499) AND forced `max_consumed_scn=500` spare outbox partition!
    assert await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4),
        retention_days=7,
        max_consumed_scn=dispatcher.max_consumed_outbox_scn(),
    ) == ["kb_idempotency_keys_p20250101"]
    assert await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4),
        retention_days=7,
        max_consumed_scn=500,
    ) == ["kb_idempotency_keys_p20250101"]

    # Drain remaining 3 ops (`(500, 3..5)`) with limit=10 -> `_hit_batch_limit == False`, `cursor_seq == 5` -> drop succeeds!
    dispatched_2 = await dispatcher.poll_and_dispatch_once(limit=10)
    assert dispatched_2 == 3
    assert (scanner.last_scn, scanner.last_seq) == (500, 5)
    assert scanner._hit_batch_limit is False
    assert dispatcher.max_consumed_outbox_scn() == 500
    assert await pmgr.drop_expired_daily_partitions(
        base_date=date(2026, 12, 4),
        retention_days=7,
        max_consumed_scn=dispatcher.max_consumed_outbox_scn(),
    ) == ["kb_idempotency_keys_p20250101", "kb_outbox_events_p20250101"]
    await scanner.close()


@pytest.mark.asyncio
async def test_r3_p1_2_model_switcher_preserves_unindexed_public_and_historical_policy_visibility_and_fact_names() -> None:
    """R3-P1-2: VectorModelSwitcher preserves unindexed PUBLIC_FULL (active & closed historical) policy visibility, and desensitize_fact_for_semantic_index keeps PUBLIC_FULL law names."""
    from kanonrag.storage.postgres.repositories import PostgresRelationalStore

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid_v1 = rt.settings.active_embedding_model_id

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_b = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="r3-p12-seed"),
            json={
                "batch_source": "LAW_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 95,
                "entities": [
                    {
                        "entity_id": "ent_law_pub_active",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "中华人民共和国公司法",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_law_pub_closed",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "中华人民共和国担保法",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_pol_clue_u",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "星曜内部授信风控暂行规定",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_pol_sec_u",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "星曜绝密高管问责细则",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_cls_pub_caller",
                        "entity_type": "Clause",
                        "canonical_name": "公开指引 第一条",
                        "normalized_aliases": ["CLAUSE:unidx_pub_guide:第一条"],
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_cls_pub_caller",
                        "obj_entity_id": "ent_law_pub_active",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2024-07-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_law_pub_active",
                        "obj_entity_id": "ent_law_pub_closed",
                        "rel_type": "SUPERSEDES",
                        "valid_from": "2020-01-01",
                        "valid_to": "2024-07-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_cls_pub_caller",
                        "obj_entity_id": "ent_pol_clue_u",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_cls_pub_caller",
                        "obj_entity_id": "ent_pol_sec_u",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-02",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                ],
            },
        )
        assert r_b.status_code == 200
        await rt.sync_once()

        f_pub = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.obj_entity_id == "ent_law_pub_active" and f.valid_to is None
        )
        f_clue = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.obj_entity_id == "ent_pol_clue_u"
        )
        f_sec = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.obj_entity_id == "ent_pol_sec_u"
        )

        # Verify v1 AND switched v2 models preserve PUBLIC_FULL law names & closed-historical PUBLIC_FULL visibility!
        await rt.model_switcher.switch_to_model("kanon-embed-v2-r3")
        for check_mid in (mid_v1, "kanon-embed-v2-r3"):
            gmap = rt.storage.relational.graph_embeddings[check_mid]  # type: ignore[attr-defined]
            assert gmap[("ENTITY", "ent_law_pub_active")].visibility_tier == "PUBLIC_FULL"
            assert "中华人民共和国公司法" in gmap[("ENTITY", "ent_law_pub_active")].semantic_text
            assert gmap[("ENTITY", "ent_law_pub_closed")].visibility_tier == "PUBLIC_FULL"
            assert "中华人民共和国担保法" in gmap[("ENTITY", "ent_law_pub_closed")].semantic_text

            assert gmap[("FACT", f_pub.fact_id)].visibility_tier == "PUBLIC_FULL"
            assert "中华人民共和国公司法" in gmap[("FACT", f_pub.fact_id)].semantic_text
            assert "公开指引 第一条" in gmap[("FACT", f_pub.fact_id)].semantic_text
            assert "内部制度" not in gmap[("FACT", f_pub.fact_id)].semantic_text

            assert gmap[("ENTITY", "ent_pol_clue_u")].visibility_tier == "CROSS_ORG_CLUE"
            assert "星曜内部授信风控暂行规定" not in gmap[("ENTITY", "ent_pol_clue_u")].semantic_text
            assert "星曜内部授信风控暂行规定" not in gmap[("FACT", f_clue.fact_id)].semantic_text
            assert "内部制度" in gmap[("FACT", f_clue.fact_id)].semantic_text

            assert gmap[("ENTITY", "ent_pol_sec_u")].visibility_tier == "STRICT_ISOLATED"
            assert "星曜绝密高管问责细则" in gmap[("FACT", f_sec.fact_id)].semantic_text

        # Also verify PostgresRelationalStore.iter_snapshot_batches_for_backfill loads facts for VERIFIED unindexed PolicyDoc!
        ent_row = {
            "entity_id": "ent_law_pub_active",
            "entity_type": "PolicyDoc",
            "canonical_name": "中华人民共和国公司法",
            "normalized_aliases": ["CLAUSE:missing_doc_1:第一条"],
            "cert_no_hmac": None,
            "cert_no_cipher": None,
            "cert_no_masked": None,
            "risk_status": "正常",
            "entity_status": "VERIFIED",
            "merged_into_id": None,
            "ver_tli": 1,
            "ver_lsn": "0/10",
            "ver_seq": 1,
            "created_at": datetime.now(UTC),
            "updated_at": datetime.now(UTC),
        }
        fact_row = {
            "fact_id": f_pub.fact_id,
            "subj_entity_id": "ent_cls_pub_caller",
            "obj_entity_id": "ent_law_pub_active",
            "rel_type": "REFERS_TO",
            "rel_sub_type": "",
            "external_biz_key": "",
            "exclusivity_mode": "NONE",
            "rel_props": "{}",
            "source_channel": "STRUCTURED_SYNC",
            "authority_rank": 95,
            "source_chunk_ids": [],
            "chunk_evidence_map": "{}",
            "verbatim_quote": None,
            "table_cell_ref": None,
            "confidence": 1.0,
            "report_publish_date": None,
            "valid_from": date(2024, 7, 1),
            "valid_to": None,
            "is_masked": False,
            "base_visibility_tier": "PUBLIC_FULL",
            "base_owner_org_codes": ["ORG_A"],
            "base_acl_roles": ["ROLE_ANALYST"],
            "has_structured_support": True,
            "effective_visibility_tier": "PUBLIC_FULL",
            "owner_org_codes": ["ORG_A"],
            "effective_acl_roles": ["ROLE_ANALYST"],
            "ver_tli": 1,
            "ver_lsn": "0/10",
            "ver_seq": 2,
            "ingested_at": datetime.now(UTC),
            "invalidated_at": None,
        }

        class _BackfillPgConn:
            @asynccontextmanager
            async def transaction(self, **_kw: Any):
                yield

            async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
                return {"timeline_id": 1, "lsn": "0/10"}

            async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
                if "FROM kb_chunks" in sql:
                    return []
                if "FROM kb_entities" in sql and "entity_id >" in sql:
                    return [ent_row] if args[0] == "" else []
                if "FROM kb_documents" in sql:
                    return []
                if "FROM kb_canonical_facts" in sql and "subj_entity_id = ANY" in sql:
                    return [fact_row] if "ent_law_pub_active" in args[0] else []
                if "FROM kb_canonical_facts" in sql and "fact_id >" in sql:
                    return []
                return []

        class _BackfillPgPool:
            @asynccontextmanager
            async def acquire(self):
                yield _BackfillPgConn()

        pg_bf = PostgresRelationalStore(_BackfillPgPool())  # type: ignore[arg-type]
        batches = [b async for b in pg_bf.iter_snapshot_batches_for_backfill(page_size=10)]
        ent_batches = [b for b in batches if b[0] == "ENTITY"]
        assert len(ent_batches) == 1
        assert len(ent_batches[0][3]["facts_by_ent"]["ent_law_pub_active"]) == 1


@pytest.mark.asyncio
async def test_r3_p1_3_subgraph_traverse_filters_active_edges_of_deactivated_custom_rel_and_pg_cache_invalidation() -> None:
    """R3-P1-3: subgraph:traverse allows filtering active edges of deactivated custom rel_types, and invalidate_ontology_cache clears _all_ontology_rels_cache."""
    from kanonrag.storage.postgres.repositories import PostgresRelationalStore

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    rt.storage.relational.ontology_rules["STRATEGIC_ALLY"] = OntologySchemaRule(  # type: ignore[attr-defined]
        ontology_version="v1.3",
        rel_type="STRATEGIC_ALLY",
        allowed_subj_types=["Company"],
        allowed_obj_types=["Company"],
        exclusivity_policy="NONE",
        ppr_edge_weight=1.0,
        extract_json_schema={"type": "object"},
        nli_hypothesis_tpl="{subj_name}与{obj_name}战略合作",
        is_active=True,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_ing = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", idem="r3-p13-ing"),
            json={
                "batch_source": "ALLY_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_ally_1", "entity_type": "Company", "canonical_name": "星瀚科技集团有限公司", "cert_no": "913100001234564821"},
                    {"entity_id": "ent_ally_2", "entity_type": "Company", "canonical_name": "云澜智能装备有限公司", "cert_no": "913101009876548832"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_ally_1",
                        "obj_entity_id": "ent_ally_2",
                        "rel_type": "STRATEGIC_ALLY",
                        "valid_from": "2025-05-01",
                    }
                ],
            },
        )
        assert r_ing.status_code == 200
        await rt.sync_once()

        # Deactivate custom ontology rule while active edge (`valid_to=None`) remains in graph
        rt.storage.relational.ontology_rules["STRATEGIC_ALLY"].is_active = False  # type: ignore[attr-defined]

        r_trav_filtered = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A"),
            json={
                "start_entity_ids": ["ent_ally_1"],
                "max_hops": 1,
                "rel_types": ["STRATEGIC_ALLY"],
            },
        )
        assert r_trav_filtered.status_code == 200
        assert len(r_trav_filtered.json()["verified_edges"]) == 1
        assert r_trav_filtered.json()["verified_edges"][0]["rel_type"] == "STRATEGIC_ALLY"

    # Verify PostgresRelationalStore.invalidate_ontology_cache() clears _all_ontology_rels_cache immediately
    db_rels = [{"rel_type": "CUSTOM_REL_V1"}]

    class _OntConn:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            return list(db_rels)

    class _OntPool:
        @asynccontextmanager
        async def acquire(self):
            yield _OntConn()

    pg_ont = PostgresRelationalStore(_OntPool())  # type: ignore[arg-type]
    rels_before = await pg_ont.list_all_ontology_rel_types()
    assert "CUSTOM_REL_V1" in rels_before
    assert "CUSTOM_REL_V2" not in rels_before

    db_rels.append({"rel_type": "CUSTOM_REL_V2"})
    # Cached before invalidation, immediately refreshed after invalidation!
    assert "CUSTOM_REL_V2" not in await pg_ont.list_all_ontology_rel_types()
    pg_ont.invalidate_ontology_cache()
    assert "CUSTOM_REL_V2" in await pg_ont.list_all_ontology_rel_types()


@pytest.mark.asyncio
async def test_r3_p2_1_reviews_decide_rejects_all_malformed_modified_candidate_types_with_400() -> None:
    """R3-P2-1: Malformed field types or unknown keys in modified_candidate always return 400 INVALID_ARGUMENT (never 500 or DB corruption)."""
    from kanonrag.core.domain.errors import ErrorCode, KanonError
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import TxOpCounter
    from kanonrag.ingestion.mod_1a_tx_writer.governance import execute_review_decision_in_tx

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)

    async with rt.storage.relational.transaction() as tx:
        rev = await tx.enqueue_review(
            doc_id=None,
            chunk_id=None,
            candidate_json={
                "subj_name": "甲科技集团有限公司",
                "subj_type": "Company",
                "obj_name": "乙贸易有限公司",
                "obj_type": "Company",
                "rel_type": "GUARANTEES",
                "valid_from": "2026-01-10",
                "valid_to": "2026-12-31",
                "owner_org_codes": ["ORG_A"],
                "effective_visibility_tier": "PUBLIC_FULL",
                "effective_acl_roles": ["ROLE_ANALYST"],
            },
            nli_score=0.75,
            trigger_reason="NLI_GRAY_ZONE",
        )

    malformed_cases: list[dict[str, Any]] = [
        {"subj_name": 12345},
        {"obj_name": ["bad_list"]},
        {"subj_entity_id": True},
        {"obj_entity_id": ""},
        {"subj_type": 99},
        {"subj_cert_no": 310101199001011234},
        {"rel_sub_type": 999},
        {"external_biz_key": ["k"]},
        {"verbatim_quote": {"q": 1}},
        {"co_occurring_org_entity_ids": 12345},
        {"co_occurring_org_entity_ids": [12345]},
        {"co_occurring_org_entity_ids": [""]},
        {"table_cell_ref": "bad_str"},
        {"table_cell_ref": [1, 2]},
        {"rel_props": "not_a_dict"},
        {"authority_rank": True},
        {"authority_rank": None},
        {"valid_from": 20260101},
        {"valid_to": False},
        {"valid_from": "2027-01-01"},  # >= existing valid_to 2026-12-31
        {"unknown_extra_field": "unexpected"},
    ]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        for idx, bad_mc in enumerate(malformed_cases):
            r = await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem=f"r3-p21-bad-{idx}"),
                json={
                    "review_id": rev.review_id,
                    "decision": "MODIFIED",
                    "modified_candidate": bad_mc,
                    "reviewer_id": "op_gov",
                    "review_note": "test_bad_mc",
                },
            )
            assert r.status_code == 400, f"Case #{idx} ({bad_mc}) returned {r.status_code}: {r.text}"
            assert r.json()["error"]["code"] == "INVALID_ARGUMENT"

        # Also test direct TX guard bypassing Pydantic schema
        rules = await rt.storage.relational.list_active_ontology_rules()
        for bad_mc in ({"subj_name": 123}, {"co_occurring_org_entity_ids": [999]}, {"table_cell_ref": "bad"}):
            with pytest.raises(KanonError) as exc_info:
                async with rt.storage.relational.transaction() as tx:
                    await execute_review_decision_in_tx(
                        tx,
                        TxOpCounter(),
                        review_id=rev.review_id,
                        approve=True,
                        ontology_rules=rules,
                        tx_now=datetime.now(UTC),
                        modified_candidate=bad_mc,
                        caller_org="ORG_A",
                    )
            assert exc_info.value.code == ErrorCode.INVALID_ARGUMENT

        # Review remains PENDING and succeeds with valid MODIFIED payload
        r_ok = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="r3-p21-good"),
            json={
                "review_id": rev.review_id,
                "decision": "MODIFIED",
                "modified_candidate": {"rel_props": {"amount_wanyuan": 880}},
                "reviewer_id": "op_gov",
                "review_note": "valid_mod",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["review_status"] == "MODIFIED"


def test_r3_p2_2_readme_and_docs_document_all_11_inbound_http_endpoints() -> None:
    """R3-P2-2: README.md and docs/*.md accurately list all 11 inbound HTTP endpoints including reviews:decide with zero stale 10-endpoint counts."""
    repo_root = Path(__file__).resolve().parents[1]
    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")

    assert "11 个 /v1/* 接口" in readme_text
    assert "### 入站 HTTP 接口（11 个）" in readme_text
    assert "11 个入站接口" in readme_text
    for expected_ep in (
        "POST /v1/query/evidence:retrieve",
        "POST /v1/query/entities:resolve",
        "POST /v1/query/subgraph:traverse",
        "POST /v1/query/documents:hybrid",
        "POST /v1/query/snapshot:history",
        "POST /v1/ingestion/documents",
        "POST /v1/ingestion/facts:batch",
        "POST /v1/governance/versions:supersede",
        "POST /v1/governance/edges:mask",
        "POST /v1/governance/entities:merge",
        "POST /v1/governance/reviews:decide",
    ):
        assert expected_ep in readme_text, f"Missing {expected_ep} in README.md"

    for md_path in [repo_root / "README.md", *sorted((repo_root / "docs").glob("*.md"))]:
        txt = md_path.read_text(encoding="utf-8")
        for stale in ("10 个 /v1/*", "入站 HTTP 接口（10 个）", "10 个入站接口", "5 个写入"):
            assert stale not in txt, f"Stale count {stale!r} found in {md_path}"


@pytest.mark.asyncio
async def test_r4_post_merge_fact_masking_and_preexisting_doc_id_acl_preservation() -> None:
    """R4-1..3: Post-merge edge masking downgrades mixed UNINDEXED_POL: visibility, pre-existing PolicyDoc doc_id blocks cross-org & AI_DERIVED_SUMMARY declassification, and facts:batch blocks alias injection & UNINDEXED_POL: spoofing."""
    from kanonrag.core.codecs.ids import compute_bucket_id

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    raw_pub = "第一章 总则\n\n第一条 公开基准合规规定。\n".encode()
    pub_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r4_pub.md", raw_pub)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_doc = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_ANALYST", idem="r4-b1-doc-001"),
            json={
                "doc_id": "doc_r4_pub",
                "doc_title": "公开基准合规总则R4",
                "masked_doc_title": "公开总则R4",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_A",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-10",
                "valid_from": "2026-01-10",
                "content_uri": pub_uri,
                "content_sha256": hashlib.sha256(raw_pub).hexdigest(),
            },
        )
        assert r_doc.status_code == 202
        await rt.sync_once()

        pub_eid = make_entity_id("PolicyDoc", doc_id="doc_r4_pub")
        u_secret = "星曜特批授信秘密内参R4"
        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="r4-b1-seed-001"),
            json={
                "batch_source": "R4_B1",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_unidx_r4",
                        "entity_type": "PolicyDoc",
                        "canonical_name": u_secret,
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_other_pub_r4",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "外部公开指引R4",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_unidx_r4",
                        "obj_entity_id": "ent_other_pub_r4",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-10",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_unidx_r4",
                        "obj_entity_id": "ent_other_pub_r4",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-11",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_seed.status_code == 200
        await rt.sync_once()

        f_pub_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_unidx_r4" and f.rel_type == "REFERS_TO"
        )
        f_clue_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_unidx_r4" and f.rel_type == "SUPPLEMENTS"
        )

        # Merge while PUBLIC_FULL fact is active, then mask PUBLIC_FULL fact -> drops to CROSS_ORG_CLUE
        r_mrg = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_KG_GOVERNOR", idem="r4-b1-mrg-001"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_unidx_r4",
                "target_entity_id": pub_eid,
                "operator_id": "gov_a",
                "reason": "merge_r4",
            },
        )
        assert r_mrg.status_code == 200
        await rt.sync_once()

        r_mask_pub = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="r4-b1-mask-001"),
            json={"fact_ids": [f_pub_id], "is_masked": True, "operator_id": "gov_a", "reason": "mask_pub_leak"},
        )
        assert r_mask_pub.status_code == 200
        await rt.sync_once()
        g_clue = rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)]  # type: ignore[attr-defined]
        assert g_clue.visibility_tier == "CROSS_ORG_CLUE"
        assert u_secret not in g_clue.semantic_text
        rb_clue = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pub_eid], "max_hops": 1},
        )
        assert rb_clue.json()["nodes"][0]["canonical_name"] == "内部制度"
        assert u_secret not in rb_clue.text

        # Mask remaining migrated fact -> drops to STRICT_ISOLATED fail-closed!
        r_mask_all = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="r4-b1-mask-002"),
            json={"fact_ids": [f_clue_id], "is_masked": True, "operator_id": "gov_a", "reason": "mask_all"},
        )
        assert r_mask_all.status_code == 200
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        rb_sec = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pub_eid], "max_hops": 1},
        )
        assert rb_sec.json()["nodes"] == []
        assert u_secret not in rb_sec.text

        rt.storage.relational.graph_embeddings[mid].pop(("ENTITY", pub_eid))  # type: ignore[attr-defined]
        await rt.reconciler.reconcile_single_bucket("VEC_ENTITY", compute_bucket_id(pub_eid))
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        await rt.model_switcher.switch_to_model("kanon-embed-r4-m1")
        mid = "kanon-embed-r4-m1"
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]

        # ORG_B cannot hijack pub_eid via facts:batch (403), while ORG_A (sole owner) can attach!
        rb_hijack = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r4-b1-orgb-hijack"),
            json={
                "batch_source": "R4_HIJACK",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r4_b_probe",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "乙机构探测挂载",
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r4_b_probe",
                        "obj_entity_id": pub_eid,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-12",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert rb_hijack.status_code == 403

        # Pre-existing unindexed PolicyDoc matching doc_id (kb_documents absent): cross-org 403 & same-org AI_DERIVED_SUMMARY keeps STRICT_ISOLATED
        pre_doc_id = "doc_r4_pre_sec"
        pre_pol_eid = make_entity_id("PolicyDoc", doc_id=pre_doc_id)
        pre_sec_title = "星曜绝密未入库否决办法R4"
        r_pre = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="r4-b2-seed-001"),
            json={
                "batch_source": "R4_B2",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": pre_pol_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": pre_sec_title,
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r4_pub_anchor",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "外部公开锚点制度R4",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r4_pub_peer",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "外部公开配套指引R4",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": pre_pol_eid,
                        "obj_entity_id": "ent_r4_pub_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-15",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                    {
                        "subj_entity_id": "ent_r4_pub_anchor",
                        "obj_entity_id": "ent_r4_pub_peer",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-15",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_r4_pub_peer",
                        "obj_entity_id": pub_eid,
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-15",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                ],
            },
        )
        assert r_pre.status_code == 200
        await rt.sync_once()

        r_orgb_ai = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r4-b2-orgb-ai"),
            json={
                "doc_id": pre_doc_id,
                "doc_title": "公开摘要覆盖",
                "masked_doc_title": "公开摘要",
                "doc_category": "POLICY",
                "provenance_type": "AI_DERIVED_SUMMARY",
                "org_code": "ORG_B",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-16",
                "valid_from": "2026-01-16",
                "content_uri": pub_uri,
                "content_sha256": hashlib.sha256(raw_pub).hexdigest(),
            },
        )
        assert r_orgb_ai.status_code == 403

        r_orga_ai = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_ANALYST,ROLE_A_SEC", idem="r4-b2-orga-ai"),
            json={
                "doc_id": pre_doc_id,
                "doc_title": "公开摘要同机构",
                "masked_doc_title": "公开摘要同机构",
                "doc_category": "POLICY",
                "provenance_type": "AI_DERIVED_SUMMARY",
                "org_code": "ORG_A",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-16",
                "valid_from": "2026-01-16",
                "content_uri": pub_uri,
                "content_sha256": hashlib.sha256(raw_pub).hexdigest(),
            },
        )
        assert r_orga_ai.status_code == 200
        await rt.sync_once()
        assert rt.storage.relational.documents[pre_doc_id].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", pre_pol_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        r_probe_b2 = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pre_pol_eid], "max_hops": 1},
        )
        assert r_probe_b2.json()["nodes"] == []
        assert pre_sec_title not in r_probe_b2.text

        # UNINDEXED_POL: spoofing (400) & cross-org DOC_ID: alias injection on existing entity (403)
        r_spoof = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r4-b3-spoof-01"),
            json={
                "batch_source": "R4_B3",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r4_b_spoof",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "乙机构普通制度",
                        "normalized_aliases": ["UNINDEXED_POL:ent_fake|PUBLIC_FULL|ORG_B|ROLE_ANALYST"],
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r4_b_spoof",
                        "obj_entity_id": "ent_r4_pub_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-16",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_spoof.status_code == 400

        r_b_pol = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r4-b3-creat-01"),
            json={
                "batch_source": "R4_B3",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r4_b_pol",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "乙机构公开制度R4",
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r4_b_pol",
                        "obj_entity_id": "ent_r4_pub_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-16",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_b_pol.status_code == 200

        r_b_inject = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r4-b3-injct-01"),
            json={
                "batch_source": "R4_B3",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r4_b_pol",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "乙机构公开制度R4",
                        "normalized_aliases": [f"DOC_ID:{pre_doc_id}"],
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r4_b_pol",
                        "obj_entity_id": "ent_r4_pub_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-16",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_b_inject.status_code == 403


@pytest.mark.asyncio
async def test_r4_review_modified_title_oracle_parent_community_scrub_and_clause_isolation() -> None:
    """R4-4..6: reviews:decide MODIFIED blocks cross-org secret title oracle, documents:hybrid scrubs parent_community_label, and CLAUSE:<doc_id>:... entities cap & isolate safely."""
    from kanonrag.core.domain.models import CommunityRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        sec_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_r4_sec_oracle")
        sec_pol_title = "星曜绝密军工名单制度R4"
        cls_doc_id = "doc_r4_cls_sec"
        cls_pre_eid = "ent_cls_pre_r4"
        cls_sec_cname = "星曜秘密草案R4 第九条"

        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="r4-456-seed-01"),
            json={
                "batch_source": "R4_456",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": sec_pol_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": sec_pol_title,
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": cls_pre_eid,
                        "entity_type": "Clause",
                        "canonical_name": cls_sec_cname,
                        "normalized_aliases": [f"CLAUSE:{cls_doc_id}:第九条"],
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r4_pub_law",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "外部公开法律基准R4",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": sec_pol_eid,
                        "obj_entity_id": "ent_r4_pub_law",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-15",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                    {
                        "subj_entity_id": cls_pre_eid,
                        "obj_entity_id": "ent_r4_pub_law",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-18",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_seed.status_code == 200
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", cls_pre_eid)].visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]

        raw_orgb = "第一章 总则\n\n第一条 乙机构常规说明R4。\n".encode()
        orgb_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r4_orgb.md", raw_orgb)
        r_up_b = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="r4-orgb-doc-01"),
            json={
                "doc_id": "doc_r4_orgb",
                "doc_title": "乙机构常规制度R4",
                "masked_doc_title": "乙机构制度R4",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_B",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-20",
                "valid_from": "2026-01-20",
                "content_uri": orgb_uri,
                "content_sha256": hashlib.sha256(raw_orgb).hexdigest(),
            },
        )
        assert r_up_b.status_code == 202
        await rt.sync_once()

        orgb_chk_id = next(
            c.chunk_id
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_r4_orgb"
        )
        orgb_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_r4_orgb")

        # Bug 4: reviews:decide MODIFIED oracle attempting to extract sec_pol_eid's canonical_name via obj_type-only patch
        async with rt.storage.relational.transaction() as tx:
            rev = await tx.enqueue_review(
                doc_id="doc_r4_orgb",
                chunk_id=orgb_chk_id,
                candidate_json={
                    "subj_entity_id": orgb_pol_eid,
                    "obj_entity_id": sec_pol_eid,
                    "rel_type": "REFERS_TO",
                    "valid_from": "2026-01-20",
                },
                nli_score=0.75,
                trigger_reason="NLI_GRAY_ZONE",
            )
        r_oracle = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_B", roles="ROLE_KG_GOVERNOR", idem="r4-b4-oracle-01"),
            json={
                "review_id": rev.review_id,
                "decision": "MODIFIED",
                "reviewer_id": "rev_b",
                "review_note": "attempt_title_oracle",
                "modified_candidate": {"obj_type": "PolicyDoc"},
            },
        )
        assert r_oracle.status_code == 403

        # Bug 5: ChannelBLexicalRecall scrubs parent_community_label when L1 core_entity_ids holds secret policy
        pcomm_id = "comm_r4_l1_leak"
        l2_comm_id = "comm_r4_l2_child"
        rt.storage.relational.communities[pcomm_id] = CommunityRecord(  # type: ignore[attr-defined]
            community_id=pcomm_id,
            parent_community_id=None,
            community_level=1,
            doc_category="POLICY",
            community_label=f"POLICY | {sec_pol_title} | 第一章 / 第一条 (REFERS_TO)",
            keyword_tags=["常规说明R4", "综述"],
            core_entity_ids=[sec_pol_eid],
            relation_stats={"REFERS_TO": 1},
            member_chunk_ids=[orgb_chk_id],
            rep_chunk_ids=[orgb_chk_id],
            member_count=1,
            is_active=True,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            updated_at=datetime.now(UTC),
        )
        rt.storage.relational.communities[l2_comm_id] = CommunityRecord(  # type: ignore[attr-defined]
            community_id=l2_comm_id,
            parent_community_id=pcomm_id,
            community_level=2,
            doc_category="POLICY",
            community_label=f"POLICY | {sec_pol_title} | 第一章 / 第一条 (REFERS_TO)",
            keyword_tags=["常规说明R4", "综述"],
            core_entity_ids=[sec_pol_eid],
            relation_stats={"REFERS_TO": 1},
            member_chunk_ids=[orgb_chk_id],
            rep_chunk_ids=[orgb_chk_id],
            member_count=1,
            is_active=True,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            updated_at=datetime.now(UTC),
        )
        r_hyb = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"query": "全局总结 常规说明R4 综述", "include_topic_communities": True, "top_k": 5},
        )
        assert r_hyb.status_code == 200
        l2_matches = [c for c in r_hyb.json()["matched_communities"] if c["community_id"] == l2_comm_id]
        assert len(l2_matches) == 1
        assert l2_matches[0]["parent_community_label"].startswith("POLICY | 综合条款 |")
        assert sec_pol_title not in r_hyb.text

        # Bug 6: Uploading cls_doc_id as STRICT_ISOLATED caps pre-existing CLAUSE:<doc_id>:... entity,
        # and Clause->Clause isolation in commit_internal_ingestion_batch preserves Clause type & masks name!
        raw_cls_sec = "第一章 总则\n\n第九条 星曜绝密限制条款。\n".encode()
        cls_sec_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r4_cls_sec.md", raw_cls_sec)
        r_up_cls = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SEC", idem="r4-b6-doc-001"),
            json={
                "doc_id": cls_doc_id,
                "doc_title": "星曜秘密草案R4",
                "masked_doc_title": "星曜内部草案R4",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_A",
                "visibility_tier": "STRICT_ISOLATED",
                "acl_roles": ["ROLE_A_SEC"],
                "publish_date": "2026-01-19",
                "valid_from": "2026-01-19",
                "content_uri": cls_sec_uri,
                "content_sha256": hashlib.sha256(raw_cls_sec).hexdigest(),
            },
        )
        assert r_up_cls.status_code == 202
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", cls_pre_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]

        orgb_chk_rec = rt.storage.relational.chunks[orgb_chk_id]  # type: ignore[attr-defined]
        orgb_cls_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.entity_type == "Clause" and any("doc_r4_orgb" in a for a in e.normalized_aliases)
        )
        rt.storage.relational.ontology_rules["CLAUSE_PEER_LINK"] = OntologySchemaRule(  # type: ignore[attr-defined]
            ontology_version="v_r4_cls",
            rel_type="CLAUSE_PEER_LINK",
            allowed_subj_types=["Clause"],
            allowed_obj_types=["Clause"],
            exclusivity_policy="NONE",
            ppr_edge_weight=1.0,
            extract_json_schema={"type": "object"},
            nli_hypothesis_tpl="{subj_name}关联{obj_name}。",
            is_active=True,
        )
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_r4_orgb",
                chunks=[orgb_chk_rec],
                entities=[],
                facts=[
                    CandidateFactInput(
                        subj_entity_id=orgb_cls_eid,
                        obj_entity_id=cls_pre_eid,
                        rel_type="CLAUSE_PEER_LINK",
                        rel_sub_type="",
                        external_biz_key="",
                        rel_props={},
                        source_channel="DOC_EXTRACT",
                        authority_rank=80,
                        source_chunk_ids=[orgb_chk_id],
                        verbatim_quote="引用第九条",
                        table_cell_ref=None,
                        confidence=0.95,
                        report_publish_date=date(2026, 1, 20),
                        valid_from=date(2026, 1, 20),
                        valid_to=None,
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                    )
                ],
                mark_doc_indexed=True,
            )
        )
        await rt.sync_once()
        r_trav_b = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [orgb_cls_eid], "max_hops": 1},
        )
        assert cls_sec_cname not in r_trav_b.text


@pytest.mark.asyncio
async def test_r4_vector_desensitize_fail_closed_and_outbox_cursor_crash_and_lag_safety() -> None:
    """R4-7: desensitize_fact_for_semantic_index fails closed when san is None, sanitize_policy_entity_for_caller checks ext_ doc_ids, and OutboxGapBarrierScanner / PostgresPartitionManager fail closed on cursor error or lag."""
    from contextlib import asynccontextmanager

    from kanonrag.core.domain.models import (
        DocumentRecord,
        EntityRecord,
        FactRecord,
        SecurityFilterPredicate,
    )
    from kanonrag.retrieval.mod_3d_rerank_guard.masking import sanitize_policy_entity_for_caller
    from kanonrag.storage.postgres.partition_manager import PostgresPartitionManager
    from kanonrag.synchronization.mod_2a_cdc_dispatcher.capture import OutboxGapBarrierScanner
    from kanonrag.synchronization.mod_2b_view_sync.vector_consumer import (
        desensitize_fact_for_semantic_index,
    )

    now = datetime.now(UTC)
    sec_doc_obj = DocumentRecord(
        doc_id="doc_r4_sec7",
        doc_title="星曜绝密原名R4",
        masked_doc_title="",
        doc_no="XY-SEC-77",
        doc_category="POLICY",
        provenance_type="POLICY_ORIGINAL",
        visibility_tier="STRICT_ISOLATED",
        org_code="ORG_A",
        acl_roles=["ROLE_A_SEC"],
        ocr_confidence=1.0,
        ingest_status="INDEXED",
        publish_date=date(2026, 1, 1),
        valid_from=date(2026, 1, 1),
        valid_to=None,
        content_uri="s3://kb-raw-docs/x.md",
        content_sha256="a" * 64,
        ingested_at=now,
        invalidated_at=None,
    )
    sec_pol_ent = EntityRecord(
        entity_id=make_entity_id("PolicyDoc", doc_id="doc_r4_sec7"),
        entity_type="PolicyDoc",
        canonical_name="星曜绝密原名R4",
        normalized_aliases=["DOC_ID:doc_r4_sec7"],
        cert_no_hmac=None,
        cert_no_cipher=None,
        cert_no_masked=None,
        risk_status="正常",
        entity_status="VERIFIED",
        merged_into_id=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        created_at=now,
        updated_at=now,
    )
    s_out, _, _ = desensitize_fact_for_semantic_index(
        subj_id=sec_pol_ent.entity_id,
        subj_name=sec_pol_ent.canonical_name,
        obj_id="ent_other",
        obj_name="其他主体",
        rel_props={},
        fact_visibility_tier="CROSS_ORG_CLUE",
        ent_map={sec_pol_ent.entity_id: sec_pol_ent},
        docs_map={"doc_r4_sec7": sec_doc_obj},
    )
    assert s_out == "内部制度"

    # Cross-org ext_ORG_A_... doc_id on ent_doc_... entity is still masked when caller is ORG_B
    ext_ent = EntityRecord(
        entity_id=make_entity_id("PolicyDoc", doc_id="ext_ORG_A_星曜外联密件"),
        entity_type="PolicyDoc",
        canonical_name="星曜外联密件",
        normalized_aliases=["DOC_ID:ext_ORG_A_星曜外联密件"],
        cert_no_hmac=None,
        cert_no_cipher=None,
        cert_no_masked=None,
        risk_status="正常",
        entity_status="PROVISIONAL",
        merged_into_id=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        created_at=now,
        updated_at=now,
    )
    shared_clue_fact = FactRecord(
        fact_id="fct_" + "b" * 40,
        subj_entity_id=ext_ent.entity_id,
        obj_entity_id="ent_other",
        rel_type="REFERS_TO",
        rel_sub_type="",
        external_biz_key="",
        exclusivity_mode="NONE",
        rel_props={},
        source_channel="STRUCTURED_SYNC",
        authority_rank=80,
        source_chunk_ids=[],
        verbatim_quote=None,
        table_cell_ref=None,
        confidence=1.0,
        report_publish_date=date(2026, 1, 1),
        valid_from=date(2026, 1, 1),
        valid_to=None,
        is_masked=False,
        effective_visibility_tier="CROSS_ORG_CLUE",
        owner_org_codes=["ORG_A", "ORG_B"],
        effective_acl_roles=["ROLE_ANALYST"],
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        ingested_at=now,
        invalidated_at=None,
    )
    pred_b = SecurityFilterPredicate(caller_org="ORG_B", caller_roles=frozenset({"ROLE_ANALYST"}))
    san_ext = sanitize_policy_entity_for_caller(
        ext_ent, {}, pred_b, related_facts=[shared_clue_fact]
    )
    assert san_ext is not None and san_ext.canonical_name == "内部制度"

    # OutboxGapBarrierScanner.ack_dispatched does not mutate last_scn or _pending_positions if DB cursor write fails
    class _FailCursorConn:
        def is_closed(self) -> bool:
            return False

        async def fetchval(self, sql: str, *args: Any) -> Any:
            return True

        async def execute(self, sql: str, *args: Any) -> str:
            if "INSERT INTO kb_outbox_consumer_cursor" in sql:
                raise RuntimeError("cursor_upsert_failed")
            return "OK"

    class _FailCursorPool:
        @asynccontextmanager
        async def acquire(self):
            yield _FailCursorConn()

    scanner = OutboxGapBarrierScanner(_FailCursorPool())  # type: ignore[arg-type]
    scanner._pending_positions = [(500, 1, "000100000000000001F400001")]
    with pytest.raises(RuntimeError, match="cursor_upsert_failed"):
        await scanner.ack_dispatched(1)
    assert scanner.last_scn == 0
    assert scanner.last_seq == 0
    assert scanner.safe_dispatched_lsn_hex == "0" * 25

    # PostgresPartitionManager verifies DB cursor even when max_consumed_scn > part_max_scn
    dropped: list[str] = []

    class _LagConn:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if args and args[0] == "kb_outbox_events":
                return [{"part_name": "kb_outbox_events_p20250101"}]
            return []

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "SELECT MAX(commit_scn) FROM kb_outbox_events_p20250101" in sql:
                return 500
            if "FROM kb_outbox_consumer_cursor" in sql:
                return 499
            return 0

        async def execute(self, sql: str, *args: Any) -> str:
            dropped.append(sql)
            return "OK"

    class _LagPool:
        @asynccontextmanager
        async def acquire(self):
            yield _LagConn()

    pm = PostgresPartitionManager(_LagPool())  # type: ignore[arg-type]
    res_drop = await pm.drop_expired_daily_partitions(
        base_date=date(2025, 2, 1), retention_days=7, max_consumed_scn=505
    )
    assert res_drop == [] and dropped == []


@pytest.mark.asyncio
async def test_r5_copy_on_read_standalone_tx_and_p01_preexisting_policydoc_facts_batch() -> None:
    """Step 0 & R4-P0-1: _StandaloneTx enforces copy-on-read, and submit_facts_batch validates pre-existing PolicyDoc (and merged target) without TypeError 500."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        did = "doc_r5_p01_unidx"
        pre_pol_eid = make_entity_id("PolicyDoc", doc_id=did)

        r1 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="p01-1"),
            json={
                "batch_source": "R5_P01",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": pre_pol_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲机构绝密内控纲要P01",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r5_p01_anchor",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "公开外部法规锚点P01",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": pre_pol_eid,
                        "obj_entity_id": "ent_r5_p01_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    }
                ],
            },
        )
        assert r1.status_code == 200

        # Step 0 check: mutating returned objects from _StandaloneTx must NEVER mutate stored tx state without upsert_*
        async with rt.storage.relational.transaction() as tx:
            ent_copy = await tx.get_entity(pre_pol_eid)
            assert ent_copy is not None
            ent_copy.canonical_name = "MUTATED_IN_MEMORY"
            ent_copy.normalized_aliases.append("MUTATED_ALIAS")
            locked_copy = await tx.lock_entities_ascending([pre_pol_eid])
            locked_copy[pre_pol_eid].canonical_name = "MUTATED_LOCKED"
            still_clean = await tx.get_entity(pre_pol_eid)
            assert still_clean is not None
            assert still_clean.canonical_name == "甲机构绝密内控纲要P01"
            assert "MUTATED_ALIAS" not in still_clean.normalized_aliases

            flist = await tx.list_facts_for_entity(pre_pol_eid)
            assert len(flist) == 1
            orig_fid = flist[0].fact_id
            flist[0].is_masked = True
            flist[0].effective_visibility_tier = "PUBLIC_FULL"
            f_clean = await tx.get_fact(orig_fid)
            assert f_clean is not None
            assert f_clean.is_masked is False
            assert f_clean.effective_visibility_tier == "STRICT_ISOLATED"

        # R4-P0-1: cross-org p01-2 returns 403 (never 500 TypeError!)
        cls_b_eid = make_entity_id("Clause", doc_id=did, section_path="第一章 > 第一条")
        r2 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="p01-2"),
            json={
                "batch_source": "R5_P01",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": cls_b_eid,
                        "entity_type": "Clause",
                        "canonical_name": "乙机构伪造挂载条款",
                        "normalized_aliases": [f"DOC_ID:{did}"],
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": cls_b_eid,
                        "obj_entity_id": "ent_r5_p01_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-02",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r2.status_code == 403

        # R4-P0-1: same-org p01-3 returns 200 and normalizes CLAUSE:<did>:... -> DOC_ID:<did>
        cls_a_eid = make_entity_id("Clause", doc_id=did, section_path="第一章 > 第二条")
        r3 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="p01-3"),
            json={
                "batch_source": "R5_P01",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": cls_a_eid,
                        "entity_type": "Clause",
                        "canonical_name": "甲机构内控纲要 第二条",
                        "normalized_aliases": [f"CLAUSE:{did}:第二条"],
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": cls_a_eid,
                        "obj_entity_id": "ent_r5_p01_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-02",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    }
                ],
            },
        )
        assert r3.status_code == 200
        stored_cls_a = rt.storage.relational.entities[cls_a_eid]  # type: ignore[attr-defined]
        assert f"DOC_ID:{did}" in stored_cls_a.normalized_aliases

        # Also verify when pre_pol_eid is MERGED into another ORG_A STRICT_ISOLATED PolicyDoc: ORG_B gets 403, ORG_A gets 200
        peer_a_eid = "ent_r5_p01_peer_a"
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC", idem="p01-4"),
            json={
                "batch_source": "R5_P01",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": peer_a_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲机构主密件P01",
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": peer_a_eid,
                        "obj_entity_id": "ent_r5_p01_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-02",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    }
                ],
            },
        )
        r_mrg = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p01-5"),
            json={
                "action_type": "MERGE",
                "source_entity_id": pre_pol_eid,
                "target_entity_id": peer_a_eid,
                "operator_id": "gov_a",
                "reason": "merge_p01",
            },
        )
        assert r_mrg.status_code == 200

        r_b_mrg = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="p01-6"),
            json={
                "batch_source": "R5_P01",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r5_p01_b_try2",
                        "entity_type": "Clause",
                        "canonical_name": "乙机构再次挂载",
                        "normalized_aliases": [f"DOC_ID:{did}"],
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r5_p01_b_try2",
                        "obj_entity_id": "ent_r5_p01_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-03",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_b_mrg.status_code == 403

        r_a_mrg = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC", idem="p01-7"),
            json={
                "batch_source": "R5_P01",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r5_p01_a_cls3",
                        "entity_type": "Clause",
                        "canonical_name": "甲机构内控纲要 第三条",
                        "normalized_aliases": [f"DOC_ID:{did}"],
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r5_p01_a_cls3",
                        "obj_entity_id": "ent_r5_p01_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-03",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    }
                ],
            },
        )
        assert r_a_mrg.status_code == 200


@pytest.mark.asyncio
async def test_r5_p02_merged_policydoc_and_aliasless_clause_hijack_and_same_org_capping() -> None:
    """R4-P0-2: Blocks cross-org submit_document (403) on merged PolicyDoc & alias-less Clause, prevents title/alias leaks, and caps merged target on same-org upload."""
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch
    from kanonrag.ingestion.mod_1b_doc_pipeline.chunker import (
        build_chunks_and_doc_entities,
        entity_dict_to_record,
    )

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # Part A: Merged PolicyDoc ("绝密预案2026")
        sdid = "doc_r5_p02_sec_mrg"
        pre_pol_mrg = make_entity_id("PolicyDoc", doc_id=sdid)
        peer_a = "ent_r5_p02_peer_a"
        pub_anchor = "ent_r5_p02_pub_anchor"

        r_p02_1 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="p02-1"),
            json={
                "batch_source": "R5_P02",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": pre_pol_mrg,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "绝密预案2026",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": peer_a,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲机构核心应急总纲",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": pub_anchor,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "公开上位法P02",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": pre_pol_mrg,
                        "obj_entity_id": pub_anchor,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                    {
                        "subj_entity_id": peer_a,
                        "obj_entity_id": pub_anchor,
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                ],
            },
        )
        assert r_p02_1.status_code == 200

        r_p02_2 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p02-2"),
            json={
                "action_type": "MERGE",
                "source_entity_id": pre_pol_mrg,
                "target_entity_id": peer_a,
                "operator_id": "gov_a",
                "reason": "merge_sec_plan",
            },
        )
        assert r_p02_2.status_code == 200
        mrg_lid = r_p02_2.json()["lineage_id"]

        raw_hijack = "第一章 总则\n\n第一条 乙机构公开制度内容。\n".encode()
        hijack_uri = await rt.storage.objects.put_object(
            "kb-raw-docs", "raw/r5_p02_hijack.md", raw_hijack
        )
        r_p02_3 = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="p02-3"),
            json={
                "doc_id": sdid,
                "doc_title": "乙机构公开覆盖P02",
                "masked_doc_title": "乙机构公开P02",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_B",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-05",
                "valid_from": "2026-02-05",
                "content_uri": hijack_uri,
                "content_sha256": hashlib.sha256(raw_hijack).hexdigest(),
            },
        )
        assert r_p02_3.status_code == 403

        r_p02_4 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p02-4"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": pre_pol_mrg,
                "parent_merge_id": mrg_lid,
                "operator_id": "gov_a",
                "reason": "split_sec_plan",
            },
        )
        assert r_p02_4.status_code == 200
        await rt.sync_once()
        g_pre = rt.storage.relational.graph_embeddings[mid][("ENTITY", pre_pol_mrg)]  # type: ignore[attr-defined]
        assert g_pre.visibility_tier == "STRICT_ISOLATED"
        r_probe_b = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pre_pol_mrg], "max_hops": 1},
        )
        assert r_probe_b.json()["nodes"] == []
        assert "绝密预案2026" not in r_probe_b.text

        # Same-org STRICT_ISOLATED upload onto a MERGED PUBLIC_FULL PolicyDoc must cap active target + its facts
        sdid_same = "doc_r5_p02_same_mrg"
        same_mrg_eid = make_entity_id("PolicyDoc", doc_id=sdid_same)
        same_tgt_eid = "ent_r5_p02_same_tgt"
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="p02-same-1"),
            json={
                "batch_source": "R5_P02",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": same_mrg_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲机构草案P02",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": same_tgt_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲机构合并目标P02",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": same_mrg_eid,
                        "obj_entity_id": pub_anchor,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": same_tgt_eid,
                        "obj_entity_id": pub_anchor,
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        r_same_mrg = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p02-same-2"),
            json={
                "action_type": "MERGE",
                "source_entity_id": same_mrg_eid,
                "target_entity_id": same_tgt_eid,
                "operator_id": "gov_a",
                "reason": "merge_same_org",
            },
        )
        assert r_same_mrg.status_code == 200
        same_lid = r_same_mrg.json()["lineage_id"]
        raw_same_sec = "第一章 总则\n\n第一条 甲机构提级绝密文本。\n".encode()
        same_sec_uri = await rt.storage.objects.put_object(
            "kb-raw-docs", "raw/r5_p02_same_sec.md", raw_same_sec
        )
        r_same_up = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SEC", idem="p02-same-3"),
            json={
                "doc_id": sdid_same,
                "doc_title": "甲机构正式绝密制度P02",
                "masked_doc_title": "甲机构内部制度P02",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_A",
                "visibility_tier": "STRICT_ISOLATED",
                "acl_roles": ["ROLE_A_SEC"],
                "publish_date": "2026-02-06",
                "valid_from": "2026-02-06",
                "content_uri": same_sec_uri,
                "content_sha256": hashlib.sha256(raw_same_sec).hexdigest(),
            },
        )
        assert r_same_up.status_code == 202
        await rt.sync_once()
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", same_tgt_eid)].visibility_tier  # type: ignore[attr-defined]
            == "STRICT_ISOLATED"
        )
        tgt_facts = [
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if not f.is_masked and (f.subj_entity_id == same_tgt_eid or f.obj_entity_id == same_tgt_eid)
        ]
        assert tgt_facts and all(f.effective_visibility_tier == "STRICT_ISOLATED" for f in tgt_facts)

        r_same_split = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p02-same-4"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": same_mrg_eid,
                "parent_merge_id": same_lid,
                "operator_id": "gov_a",
                "reason": "split_after_same_org_upload",
            },
        )
        assert r_same_split.status_code == 200
        await rt.sync_once()
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", same_mrg_eid)].visibility_tier  # type: ignore[attr-defined]
            == "STRICT_ISOLATED"
        )
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", same_tgt_eid)].visibility_tier  # type: ignore[attr-defined]
            == "PUBLIC_FULL"
        )

        # 2-hop chained MERGE (A -> B -> C) + same-org STRICT_ISOLATED upload onto A + LIFO SPLIT(B), SPLIT(A)
        hop_did = "doc_r5_p02_hop3"
        hop_a = make_entity_id("PolicyDoc", doc_id=hop_did)
        hop_b = "ent_r5_p02_hop_b"
        hop_c = "ent_r5_p02_hop_c"
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="p02-hop-1"),
            json={
                "batch_source": "R5_P02",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {"entity_id": hop_a, "entity_type": "PolicyDoc", "canonical_name": "三跳源A", "entity_status": "VERIFIED"},
                    {"entity_id": hop_b, "entity_type": "PolicyDoc", "canonical_name": "三跳中继B", "entity_status": "VERIFIED"},
                    {"entity_id": hop_c, "entity_type": "PolicyDoc", "canonical_name": "三跳目标C", "entity_status": "VERIFIED"},
                ],
                "facts": [
                    {
                        "subj_entity_id": e_hop,
                        "obj_entity_id": pub_anchor,
                        "rel_type": "REFERS_TO",
                        "external_biz_key": f"hop_{e_hop}",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                    for e_hop in (hop_a, hop_b, hop_c)
                ],
            },
        )
        r_hab = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p02-hop-2"),
            json={"action_type": "MERGE", "source_entity_id": hop_a, "target_entity_id": hop_b, "operator_id": "gov_a", "reason": "m_hab"},
        )
        r_hbc = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p02-hop-3"),
            json={"action_type": "MERGE", "source_entity_id": hop_b, "target_entity_id": hop_c, "operator_id": "gov_a", "reason": "m_hbc"},
        )
        assert r_hab.status_code == 200 and r_hbc.status_code == 200
        r_hop_up = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_A_SEC", idem="p02-hop-4"),
            json={
                "doc_id": hop_did,
                "doc_title": "三跳正式绝密件A",
                "masked_doc_title": "三跳内部制度A",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_A",
                "visibility_tier": "STRICT_ISOLATED",
                "acl_roles": ["ROLE_A_SEC"],
                "publish_date": "2026-02-07",
                "valid_from": "2026-02-07",
                "content_uri": same_sec_uri,
                "content_sha256": hashlib.sha256(raw_same_sec).hexdigest(),
            },
        )
        assert r_hop_up.status_code == 202
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", hop_c)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p02-hop-5"),
            json={"action_type": "SPLIT", "source_entity_id": hop_b, "parent_merge_id": r_hbc.json()["lineage_id"], "operator_id": "gov_a", "reason": "s_hbc"},
        )
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", hop_c)].visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", hop_b)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p02-hop-6"),
            json={"action_type": "SPLIT", "source_entity_id": hop_a, "parent_merge_id": r_hab.json()["lineage_id"], "operator_id": "gov_a", "reason": "s_hab"},
        )
        await rt.sync_once()
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", hop_b)].visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", hop_a)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]

        # Part B: Alias-less Clause collision ("绝密暗语Z9")
        cdid = "doc_r5_p02_cls_collide"
        cls_eid = make_entity_id("Clause", doc_id=cdid, section_path="第一章 > 第一条")
        r_p02_5 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_A_SEC,ROLE_ANALYST", idem="p02-5"),
            json={
                "batch_source": "R5_P02",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": cls_eid,
                        "entity_type": "Clause",
                        "canonical_name": "甲机构绝密首条",
                        "normalized_aliases": ["绝密暗语Z9"],
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": cls_eid,
                        "obj_entity_id": pub_anchor,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-02-05",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    }
                ],
            },
        )
        assert r_p02_5.status_code == 200
        await rt.sync_once()

        r_p02_6 = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="p02-6"),
            json={
                "doc_id": cdid,
                "doc_title": "乙机构公开撞库制度",
                "masked_doc_title": "乙机构公开制度",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_B",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-06",
                "valid_from": "2026-02-06",
                "content_uri": hijack_uri,
                "content_sha256": hashlib.sha256(raw_hijack).hexdigest(),
            },
        )
        assert r_p02_6.status_code == 403

        # Defense-in-depth check: even if commit_internal_ingestion_batch is invoked directly for an ORG_B doc
        # whose batch.entities collides on cls_eid, cls_eid MUST NOT be overwritten and "绝密暗语Z9" NEVER leaks!
        b_doc_id = "doc_r5_p02_b_own"
        await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles="ROLE_ANALYST", idem="p02-7"),
            json={
                "doc_id": b_doc_id,
                "doc_title": "乙机构自有公开制度",
                "masked_doc_title": "乙机构自有制度",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_B",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-06",
                "valid_from": "2026-02-06",
                "content_uri": hijack_uri,
                "content_sha256": hashlib.sha256(raw_hijack).hexdigest(),
            },
        )
        await rt.sync_once()
        b_doc_rec = rt.storage.relational.documents[b_doc_id]  # type: ignore[attr-defined]
        b_chunks, b_ent_dicts, _, _ = build_chunks_and_doc_entities(
            b_doc_rec,
            [{"block_type": "PARAGRAPH", "page_no": 1, "section_path": "第一章 > 第一条", "raw_text": "第一条 公开内容。"}],
            datetime.now(UTC).isoformat(),
        )
        colliding_cls = entity_dict_to_record(
            {
                "entity_id": cls_eid,
                "entity_type": "Clause",
                "canonical_name": "乙机构自有公开制度 第一章 > 第一条",
                "normalized_aliases": [f"DOC_ID:{b_doc_id}"],
                "entity_status": "VERIFIED",
            },
            datetime.now(UTC),
        )
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id=b_doc_id,
                chunks=b_chunks,
                entities=[
                    *(entity_dict_to_record(d, datetime.now(UTC)) for d in b_ent_dicts),
                    colliding_cls,
                ],
                facts=[
                    CandidateFactInput(
                        subj_entity_id=cls_eid,
                        obj_entity_id=pub_anchor,
                        rel_type="REFERS_TO",
                        source_channel="DOC_EXTRACT",
                        authority_rank=80,
                        source_chunk_ids=[b_chunks[0].chunk_id],
                        verbatim_quote="公开内容。",
                        valid_from=date(2026, 2, 6),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                        source_doc_id=b_doc_id,
                    )
                ],
                mark_doc_indexed=True,
            )
        )
        await rt.sync_once()
        assert rt.storage.relational.entities[cls_eid].canonical_name == "甲机构绝密首条"  # type: ignore[attr-defined]
        assert rt.storage.relational.graph_embeddings[mid][("ENTITY", cls_eid)].visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        for grec in rt.storage.relational.graph_embeddings[mid].values():  # type: ignore[attr-defined]
            if grec.visibility_tier != "STRICT_ISOLATED":
                assert "绝密暗语Z9" not in grec.semantic_text
                assert "绝密预案2026" not in grec.semantic_text


@pytest.mark.asyncio
async def test_r5_p11_dependent_policy_fact_recap_across_paths_vector_masking_and_merge_chunkless() -> None:
    """R4-P1-1: versions:supersede, facts:batch, and reviews:decide re-cap dependent policy peer facts, mask restricted policy titles in Table-8 FACT semantic_text, strip rel_props/verbatim_quote for ORG_B, and preserve chunkless DOC_EXTRACT PUBLIC_FULL on MERGE."""
    from kanonrag.core.codecs.ids import compute_bucket_id
    from kanonrag.core.domain.models import EntityRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # 1. Upload old_doc (PUBLIC_FULL, ORG_A) and pub_supp_doc (PUBLIC_FULL, ORG_A)
        raw_old = "第一章 总则\n\n第一条 公开过渡衔接规定。\n".encode()
        old_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r5_p11_old.md", raw_old)
        r_old = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_ANALYST", idem="p11-doc-old"),
            json={
                "doc_id": "doc_r5_p11_old",
                "doc_title": "公开过渡规定P11",
                "masked_doc_title": "过渡规定P11",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_A",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-10",
                "valid_from": "2026-01-10",
                "content_uri": old_uri,
                "content_sha256": hashlib.sha256(raw_old).hexdigest(),
            },
        )
        assert r_old.status_code == 202

        raw_supp_doc = "第一章 补充\n\n第一条 公开补充衔接基准条款。\n".encode()
        supp_uri = await rt.storage.objects.put_object(
            "kb-raw-docs", "raw/r5_p11_supp.md", raw_supp_doc
        )
        r_supp_doc = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles="ROLE_ANALYST", idem="p11-doc-supp"),
            json={
                "doc_id": "doc_r5_p11_supp",
                "doc_title": "公开补充通知P11",
                "masked_doc_title": "补充通知P11",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "org_code": "ORG_A",
                "visibility_tier": "PUBLIC_FULL",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-12",
                "valid_from": "2026-01-12",
                "content_uri": supp_uri,
                "content_sha256": hashlib.sha256(raw_supp_doc).hexdigest(),
            },
        )
        assert r_supp_doc.status_code == 202
        await rt.sync_once()

        old_chk_id = next(
            c.chunk_id
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_r5_p11_old" and c.chunk_type == "CLAUSE_BODY"
        )
        supp_chk_id = next(
            c.chunk_id
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_r5_p11_supp" and c.chunk_type == "CLAUSE_BODY"
        )

        # Create s9_pol ("受限内参S9") with chunk-backed DOC_EXTRACT PUBLIC_FULL fact (via old_chk_id) + CROSS_ORG_CLUE fact,
        # and peer_pub with SUPPLEMENTS fact `supp` ("内参8000万", "补充额度8000万。"), then MERGE peer_pub -> s9_pol!
        s9_eid = "ent_r5_p11_s9"
        peer_pub_eid = "ent_r5_p11_peer_pub"
        ext_law_eid = "ent_r5_p11_ext_law"
        now_p11 = datetime.now(UTC)
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_r5_p11_old",
                entities=[
                    EntityRecord(
                        entity_id=s9_eid,
                        entity_type="PolicyDoc",
                        canonical_name="受限内参S9",
                        normalized_aliases=[],
                        cert_no_hmac=None,
                        cert_no_cipher=None,
                        cert_no_masked=None,
                        risk_status="正常",
                        entity_status="VERIFIED",
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=now_p11,
                        updated_at=now_p11,
                    ),
                    EntityRecord(
                        entity_id=peer_pub_eid,
                        entity_type="PolicyDoc",
                        canonical_name="配套公开细则P11",
                        normalized_aliases=[],
                        cert_no_hmac=None,
                        cert_no_cipher=None,
                        cert_no_masked=None,
                        risk_status="正常",
                        entity_status="VERIFIED",
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=now_p11,
                        updated_at=now_p11,
                    ),
                    EntityRecord(
                        entity_id=ext_law_eid,
                        entity_type="PolicyDoc",
                        canonical_name="商业银行授信通则P11",
                        normalized_aliases=[],
                        cert_no_hmac=None,
                        cert_no_cipher=None,
                        cert_no_masked=None,
                        risk_status="正常",
                        entity_status="VERIFIED",
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=now_p11,
                        updated_at=now_p11,
                    ),
                ],
                facts=[
                    CandidateFactInput(
                        subj_entity_id=s9_eid,
                        obj_entity_id=ext_law_eid,
                        rel_type="REFERS_TO",
                        external_biz_key="pub_link",
                        source_channel="DOC_EXTRACT",
                        authority_rank=85,
                        source_chunk_ids=[old_chk_id],
                        verbatim_quote="公开过渡衔接规定。",
                        valid_from=date(2026, 1, 10),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_ANALYST"],
                        source_doc_id="doc_r5_p11_old",
                    ),
                    CandidateFactInput(
                        subj_entity_id=peer_pub_eid,
                        obj_entity_id=ext_law_eid,
                        rel_type="SUPPLEMENTS",
                        external_biz_key="supp_8000",
                        rel_props={"quota_note": "内参8000万"},
                        source_channel="DOC_EXTRACT",
                        authority_rank=85,
                        source_chunk_ids=[supp_chk_id],
                        verbatim_quote="内参特批补充额度8000万。",
                        valid_from=date(2026, 1, 12),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_ANALYST"],
                        source_doc_id="doc_r5_p11_supp",
                    ),
                ],
                mark_doc_indexed=True,
            )
        )

        r_seed_clue = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_ANALYST,ROLE_A_SEC", idem="p11-seed-2"),
            json={
                "batch_source": "R5_P11",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "facts": [
                    {
                        "subj_entity_id": s9_eid,
                        "obj_entity_id": ext_law_eid,
                        "rel_type": "REFERS_TO",
                        "external_biz_key": "clue_link",
                        "valid_from": "2026-01-11",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_seed_clue.status_code == 200

        r_mrg_p11 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p11-mrg-1"),
            json={
                "action_type": "MERGE",
                "source_entity_id": peer_pub_eid,
                "target_entity_id": s9_eid,
                "operator_id": "gov_a",
                "reason": "merge_peer_into_s9",
            },
        )
        assert r_mrg_p11.status_code == 200
        await rt.sync_once()

        supp_fact = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "supp_8000"
        )
        assert supp_fact.effective_visibility_tier == "PUBLIC_FULL"

        # Supersede old_doc -> closes pub_link -> s9_eid drops to CROSS_ORG_CLUE -> supp MUST cap to CROSS_ORG_CLUE!
        r_sup = await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p11-sup-1"),
            json={
                "old_doc_id": "doc_r5_p11_old",
                "effective_end_date": "2026-03-01",
                "operator_id": "gov_a",
                "reason": "abolish_old_doc",
            },
        )
        assert r_sup.status_code == 200
        await rt.sync_once()

        supp_after = rt.storage.relational.facts[supp_fact.fact_id]  # type: ignore[attr-defined]
        assert supp_after.effective_visibility_tier == "CROSS_ORG_CLUE"
        fg = rt.storage.relational.graph_embeddings[mid][("FACT", supp_fact.fact_id)]  # type: ignore[attr-defined]
        assert fg.visibility_tier == "CROSS_ORG_CLUE"
        assert "受限内参S9" not in fg.semantic_text
        assert "内部制度" in fg.semantic_text

        # Verify BucketReconciler & VectorModelSwitcher preserve masked semantic_text too
        rt.storage.relational.graph_embeddings[mid].pop(("FACT", supp_fact.fact_id))  # type: ignore[attr-defined]
        await rt.reconciler.reconcile_single_bucket("VEC_FACT", compute_bucket_id(supp_fact.fact_id))
        await rt.sync_once()
        fg_rep = rt.storage.relational.graph_embeddings[mid][("FACT", supp_fact.fact_id)]  # type: ignore[attr-defined]
        assert "受限内参S9" not in fg_rep.semantic_text
        await rt.model_switcher.switch_to_model("emb-r5-p11-v2")
        mid = "emb-r5-p11-v2"
        fg_sw = rt.storage.relational.graph_embeddings[mid][("FACT", supp_fact.fact_id)]  # type: ignore[attr-defined]
        assert "受限内参S9" not in fg_sw.semantic_text

        # ORG_B must NEVER see rel_props "内参8000万", verbatim_quote "补充额度8000万。", or "受限内参S9"
        r_trav_b = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [ext_law_eid], "max_hops": 1},
        )
        assert r_trav_b.status_code == 200
        assert "内参8000万" not in r_trav_b.text
        assert "受限内参S9" not in r_trav_b.text

        r_ev_b = await client.post(
            "/v1/query/evidence:retrieve",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"query": "商业银行授信通则P11 补充额度", "top_k_chunks": 5, "top_k_facts": 10},
        )
        assert r_ev_b.status_code == 200
        assert supp_fact.fact_id not in [vf["fact_id"] for vf in r_ev_b.json()["verified_facts"]]
        assert "内参8000万" not in r_ev_b.text
        assert "内参特批补充额度8000万。" not in r_ev_b.text
        assert "受限内参S9" not in r_ev_b.text

        # Now close clue_link via facts:batch (valid_to) and add STRICT_ISOLATED fact -> supp caps to STRICT_ISOLATED!
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_ANALYST,ROLE_A_SEC", idem="p11-drop-si"),
            json={
                "batch_source": "R5_P11",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 95,
                "facts": [
                    {
                        "subj_entity_id": s9_eid,
                        "obj_entity_id": ext_law_eid,
                        "rel_type": "REFERS_TO",
                        "external_biz_key": "clue_link",
                        "valid_from": "2026-01-11",
                        "valid_to": "2026-02-01",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": s9_eid,
                        "obj_entity_id": ext_law_eid,
                        "rel_type": "REFERS_TO",
                        "external_biz_key": "sec_only",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_A_SEC"],
                    },
                ],
            },
        )
        await rt.sync_once()
        assert (
            rt.storage.relational.facts[supp_fact.fact_id].effective_visibility_tier  # type: ignore[attr-defined]
            == "STRICT_ISOLATED"
        )

        # Also verify reviews:decide re-caps dependent policy peer facts in both directions!
        async with rt.storage.relational.transaction() as tx:
            rev_up = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": s9_eid,
                    "subj_name": "受限内参S9",
                    "subj_type": "PolicyDoc",
                    "obj_entity_id": ext_law_eid,
                    "obj_name": "商业银行授信通则P11",
                    "obj_type": "PolicyDoc",
                    "rel_type": "REFERS_TO",
                    "external_biz_key": "rev_pub_temp",
                    "valid_from": "2026-02-05",
                    "owner_org_codes": ["ORG_A"],
                    "effective_visibility_tier": "PUBLIC_FULL",
                    "effective_acl_roles": ["ROLE_ANALYST"],
                },
                nli_score=0.80,
                trigger_reason="NLI_GRAY_ZONE",
            )
            rev_down = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": s9_eid,
                    "subj_name": "受限内参S9",
                    "subj_type": "PolicyDoc",
                    "obj_entity_id": ext_law_eid,
                    "obj_name": "商业银行授信通则P11",
                    "obj_type": "PolicyDoc",
                    "rel_type": "REFERS_TO",
                    "external_biz_key": "rev_pub_temp",
                    "valid_from": "2026-02-05",
                    "valid_to": "2026-02-10",
                    "owner_org_codes": ["ORG_A"],
                    "effective_visibility_tier": "PUBLIC_FULL",
                    "effective_acl_roles": ["ROLE_ANALYST"],
                },
                nli_score=0.80,
                trigger_reason="NLI_GRAY_ZONE",
            )
        r_rev_up = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p11-rev-up"),
            json={
                "review_id": rev_up.review_id,
                "decision": "APPROVED",
                "reviewer_id": "gov_a",
                "review_note": "open_pub_link",
            },
        )
        assert r_rev_up.status_code == 200
        await rt.sync_once()
        assert (
            rt.storage.relational.facts[supp_fact.fact_id].effective_visibility_tier  # type: ignore[attr-defined]
            == "PUBLIC_FULL"
        )
        r_rev_down = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p11-rev-down"),
            json={
                "review_id": rev_down.review_id,
                "decision": "APPROVED",
                "reviewer_id": "gov_a",
                "review_note": "close_pub_link",
            },
        )
        assert r_rev_down.status_code == 200
        await rt.sync_once()
        assert (
            rt.storage.relational.facts[supp_fact.fact_id].effective_visibility_tier  # type: ignore[attr-defined]
            == "STRICT_ISOLATED"
        )

        # 2. Premature MERGE capping check on chunkless DOC_EXTRACT facts:
        # (a) s_m has CC fact + chunkless DOC_EXTRACT PF fact (s_m union is PF) -> MERGE into t_pub preserves PF on dfid!
        s_m = "ent_r5_p11_sm"
        t_pub = "ent_r5_p11_tpub"
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_r5_p11_supp",
                entities=[
                    EntityRecord(
                        entity_id=s_m,
                        entity_type="PolicyDoc",
                        canonical_name="甲机构外部规范SM",
                        normalized_aliases=[],
                        cert_no_hmac=None,
                        cert_no_cipher=None,
                        cert_no_masked=None,
                        risk_status="正常",
                        entity_status="VERIFIED",
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=now_p11,
                        updated_at=now_p11,
                    ),
                    EntityRecord(
                        entity_id=t_pub,
                        entity_type="PolicyDoc",
                        canonical_name="甲机构公开主制度TPUB",
                        normalized_aliases=[],
                        cert_no_hmac=None,
                        cert_no_cipher=None,
                        cert_no_masked=None,
                        risk_status="正常",
                        entity_status="VERIFIED",
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=now_p11,
                        updated_at=now_p11,
                    ),
                ],
                facts=[
                    CandidateFactInput(
                        subj_entity_id=s_m,
                        obj_entity_id=ext_law_eid,
                        rel_type="REFERS_TO",
                        external_biz_key="sm_pf_doc_extract",
                        source_channel="DOC_EXTRACT",
                        authority_rank=85,
                        source_chunk_ids=[],
                        valid_from=date(2026, 1, 15),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_ANALYST"],
                    ),
                    CandidateFactInput(
                        subj_entity_id=s_m,
                        obj_entity_id=ext_law_eid,
                        rel_type="SUPPLEMENTS",
                        external_biz_key="sm_cc_fact",
                        source_channel="STRUCTURED_SYNC",
                        authority_rank=90,
                        source_chunk_ids=[],
                        valid_from=date(2026, 1, 15),
                        base_visibility_tier="CROSS_ORG_CLUE",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_ANALYST"],
                    ),
                    CandidateFactInput(
                        subj_entity_id=t_pub,
                        obj_entity_id=ext_law_eid,
                        rel_type="REFERS_TO",
                        external_biz_key="tpub_pf",
                        source_channel="DOC_EXTRACT",
                        authority_rank=85,
                        source_chunk_ids=[],
                        valid_from=date(2026, 1, 15),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_ANALYST"],
                    ),
                ],
                mark_doc_indexed=True,
            )
        )
        r_mrg_sm = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p11-m-2"),
            json={
                "action_type": "MERGE",
                "source_entity_id": s_m,
                "target_entity_id": t_pub,
                "operator_id": "gov_a",
                "reason": "merge_sm_into_tpub",
            },
        )
        assert r_mrg_sm.status_code == 200
        dfid_rec = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "sm_pf_doc_extract"
        )
        assert dfid_rec.effective_visibility_tier == "PUBLIC_FULL"

        # (b) s_c has ONLY CC fact (effective visibility CC) -> MERGE into t_pub caps dfid to CC, and SPLIT restores PF!
        s_c = "ent_r5_p11_sc"
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles="ROLE_ANALYST", idem="p11-m-3"),
            json={
                "batch_source": "R5_P11",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": s_c,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲机构受限线索SC",
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": s_c,
                        "obj_entity_id": ext_law_eid,
                        "rel_type": "REFERS_TO",
                        "external_biz_key": "sc_only_cc",
                        "valid_from": "2026-01-16",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        r_mrg_sc = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p11-m-4"),
            json={
                "action_type": "MERGE",
                "source_entity_id": s_c,
                "target_entity_id": t_pub,
                "operator_id": "gov_a",
                "reason": "merge_sc_into_tpub",
            },
        )
        assert r_mrg_sc.status_code == 200
        sc_lid = r_mrg_sc.json()["lineage_id"]
        assert (
            rt.storage.relational.facts[dfid_rec.fact_id].effective_visibility_tier  # type: ignore[attr-defined]
            == "CROSS_ORG_CLUE"
        )

        r_spl_sc = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles="ROLE_KG_GOVERNOR", idem="p11-m-5"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": s_c,
                "parent_merge_id": sc_lid,
                "operator_id": "gov_a",
                "reason": "split_sc_from_tpub",
            },
        )
        assert r_spl_sc.status_code == 200
        assert (
            rt.storage.relational.facts[dfid_rec.fact_id].effective_visibility_tier  # type: ignore[attr-defined]
            == "PUBLIC_FULL"
        )

        # Direct dynamic marker check on desensitize_fact_for_semantic_index even when fact_visibility_tier=="PUBLIC_FULL"
        from kanonrag.synchronization.mod_2b_view_sync.vector_consumer import (
            desensitize_fact_for_semantic_index,
        )

        s9_ent_cur = rt.storage.relational.entities[s9_eid]  # type: ignore[attr-defined]
        s9_facts_cur = [
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == s9_eid or f.obj_entity_id == s9_eid
        ]
        safe_dyn_s, _, _ = desensitize_fact_for_semantic_index(
            subj_id=s9_eid,
            obj_id=ext_law_eid,
            subj_name=s9_ent_cur.canonical_name,
            obj_name="商业银行授信通则P11",
            rel_props={},
            fact_visibility_tier="PUBLIC_FULL",
            ent_map={
                s9_eid: s9_ent_cur,
                ext_law_eid: rt.storage.relational.entities[ext_law_eid],  # type: ignore[attr-defined]
            },
            docs_map={},
            facts_by_ent={s9_eid: s9_facts_cur},
        )
        assert safe_dyn_s == "内部制度"


@pytest.mark.asyncio
async def test_r5_p12_postgres_tx_session_unmask_split_multihop_lifo_and_p21_sql_gin_lexical() -> None:
    """R4-P1-2 & R4-P2-1: PostgresTxSession (_PgSim) unmask & SPLIT & A->B->C LIFO SPLIT preserve (PF, [OA], [RA]), find_policy_entities_by_doc_id avoids GIN SeqScan, and search_entities_lexical binds stripped mention."""
    import copy as _copy
    import json as _json
    from contextlib import asynccontextmanager

    from kanonrag.core.domain.errors import KanonError
    from kanonrag.core.domain.models import EntityRecord, FactRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import TxOpCounter
    from kanonrag.ingestion.mod_1a_tx_writer.governance import (
        execute_entity_merge_or_split_in_tx,
        execute_mask_edges_in_tx,
    )
    from kanonrag.storage.postgres.repositories import (
        PostgresRelationalStore,
        PostgresTxSession,
    )

    class _PgSimConn:
        def __init__(self) -> None:
            self.entities: dict[str, dict[str, Any]] = {}
            self.facts: dict[str, dict[str, Any]] = {}
            self.lineages: dict[int, dict[str, Any]] = {}
            self.docs: dict[str, dict[str, Any]] = {}
            self.chunks: dict[str, dict[str, Any]] = {}
            self.sql_log: list[tuple[str, tuple[Any, ...]]] = []
            self._scn = 500
            self._lid = 2000

        @asynccontextmanager
        async def transaction(self, **kwargs: Any):
            yield

        async def fetchval(self, sql: str, *args: Any) -> Any:
            self.sql_log.append((sql, args))
            if "FROM kb_entity_merge_lineage WHERE parent_merge_id = $1 AND action_type = 'SPLIT'" in sql:
                pmid = int(args[0])
                return 1 if any(
                    r["action_type"] == "SPLIT" and r["parent_merge_id"] == pmid
                    for r in self.lineages.values()
                ) else None
            return None

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            self.sql_log.append((sql, args))
            if "nextval('seq_kb_outbox_scn')" in sql:
                self._scn += 1
                return {"scn": self._scn}
            if "FROM pg_control_checkpoint()" in sql:
                self._scn += 1
                return {"timeline_id": 1, "lsn": f"0/{self._scn:X}"}
            if "SELECT * FROM kb_entities WHERE entity_id = $1" in sql:
                e = self.entities.get(str(args[0]))
                return _copy.deepcopy(e) if e else None
            if "SELECT * FROM kb_canonical_facts WHERE fact_id = $1" in sql:
                f = self.facts.get(str(args[0]))
                return _copy.deepcopy(f) if f else None
            if "SELECT * FROM kb_documents WHERE doc_id = $1" in sql:
                d = self.docs.get(str(args[0]))
                return _copy.deepcopy(d) if d else None
            if "INSERT INTO kb_entity_merge_lineage" in sql:
                self._lid += 1
                rec = {
                    "lineage_id": self._lid,
                    "action_type": args[0],
                    "source_entity_id": args[1],
                    "target_entity_id": args[2],
                    "affected_fact_ids": list(args[3]),
                    "prev_entity_status": args[4],
                    "parent_merge_id": args[5],
                    "operator_id": args[6],
                    "reason": args[7],
                    "commit_lsn": args[8],
                    "created_at": args[9],
                }
                self.lineages[self._lid] = _copy.deepcopy(rec)
                return _copy.deepcopy(rec)
            if "SELECT * FROM kb_entity_merge_lineage WHERE lineage_id = $1" in sql:
                r = self.lineages.get(int(args[0]))
                return _copy.deepcopy(r) if r else None
            if "SELECT m.* FROM kb_entity_merge_lineage m" in sql:
                sid = str(args[0])
                split_parents = {
                    r["parent_merge_id"]
                    for r in self.lineages.values()
                    if r["action_type"] == "SPLIT"
                }
                cands = [
                    r
                    for r in self.lineages.values()
                    if r["action_type"] == "MERGE"
                    and r["source_entity_id"] == sid
                    and r["lineage_id"] not in split_parents
                ]
                if not cands:
                    return None
                cands.sort(key=lambda x: x["lineage_id"], reverse=True)
                return _copy.deepcopy(cands[0])
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            self.sql_log.append((sql, args))
            if "FROM kb_entities" in sql and "WHERE entity_id = ANY($1::varchar[])" in sql:
                ids = sorted(set(args[0]))
                return [_copy.deepcopy(self.entities[i]) for i in ids if i in self.entities]
            if "FROM kb_entities WHERE merged_into_id = $1" in sql:
                tid = str(args[0])
                return [
                    _copy.deepcopy(e)
                    for _, e in sorted(self.entities.items())
                    if e["merged_into_id"] == tid
                ]
            if "FROM kb_entities" in sql and "entity_id = $1 OR normalized_aliases @> ARRAY[$2]::text[]" in sql:
                peid, dal = str(args[0]), str(args[1])
                return [
                    _copy.deepcopy(e)
                    for e in self.entities.values()
                    if e["entity_type"] in ("PolicyDoc", "Clause")
                    and e["entity_status"] != "MERGED"
                    and (e["entity_id"] == peid or dal in e["normalized_aliases"])
                ]
            if "FROM kb_entities" in sql and "WHERE entity_type = 'Clause'" in sql and "unnest(normalized_aliases)" in sql:
                dal = str(args[0])
                raw_pat = str(args[1])[:-1]  # strip trailing '%'
                unesc_prefix = (
                    raw_pat.replace("\\_", "_").replace("\\%", "%").replace("\\\\", "\\")
                )
                return [
                    _copy.deepcopy(e)
                    for e in self.entities.values()
                    if e["entity_type"] == "Clause"
                    and e["entity_status"] != "MERGED"
                    and dal not in e["normalized_aliases"]
                    and any(al.startswith(unesc_prefix) for al in e["normalized_aliases"])
                ]
            if "FROM kb_entities" in sql and "AS lex_score" in sql:
                q_m = str(args[0])
                etype = args[1]
                lim = int(args[2])
                out_rows: list[dict[str, Any]] = []
                for e in self.entities.values():
                    if e["entity_status"] == "MERGED":
                        continue
                    if etype is not None and e["entity_type"] != etype:
                        continue
                    exact_al = 1.0 if q_m in e["normalized_aliases"] else 0.0
                    exact_nm = 1.0 if q_m == e["canonical_name"] else 0.0
                    sc = max(exact_al, exact_nm)
                    if sc > 0.0:
                        row = _copy.deepcopy(e)
                        row["lex_score"] = sc
                        out_rows.append(row)
                out_rows.sort(key=lambda r: r["lex_score"], reverse=True)
                return out_rows[:lim]
            if "FROM kb_canonical_facts" in sql and "WHERE subj_entity_id = $1 OR obj_entity_id = $1" in sql:
                eid = str(args[0])
                return [
                    _copy.deepcopy(f)
                    for f in self.facts.values()
                    if f["subj_entity_id"] == eid or f["obj_entity_id"] == eid
                ]
            if "FROM kb_canonical_facts" in sql and "WHERE obj_entity_id = $1 AND rel_type = $2 AND is_masked = FALSE" in sql:
                oid, rt_s = str(args[0]), str(args[1])
                return [
                    _copy.deepcopy(f)
                    for f in self.facts.values()
                    if not f["is_masked"] and f["obj_entity_id"] == oid and f["rel_type"] == rt_s
                ]
            if "FROM kb_chunks WHERE chunk_id = ANY($1::varchar[])" in sql:
                return [_copy.deepcopy(self.chunks[c]) for c in args[0] if c in self.chunks]
            if "FROM kb_documents WHERE doc_no = $1 OR doc_title = $1" in sql:
                tok = str(args[0])
                return [
                    _copy.deepcopy(d)
                    for d in self.docs.values()
                    if d["doc_no"] == tok or d["doc_title"] == tok
                ]
            return []

        async def execute(self, sql: str, *args: Any) -> str:
            self.sql_log.append((sql, args))
            if "INSERT INTO kb_entities" in sql:
                eid = str(args[0])
                existing = self.entities.get(eid)
                if "DO NOTHING" in sql and existing is not None:
                    return "INSERT 0 0"
                self.entities[eid] = {
                    "entity_id": eid,
                    "entity_type": args[1],
                    "canonical_name": args[2],
                    "normalized_aliases": list(args[3] or []),
                    "cert_no_hmac": args[4] if args[4] is not None else (existing["cert_no_hmac"] if existing else None),
                    "cert_no_cipher": args[5] if args[5] is not None else (existing["cert_no_cipher"] if existing else None),
                    "cert_no_masked": args[6] if args[6] is not None else (existing["cert_no_masked"] if existing else None),
                    "risk_status": args[7],
                    "entity_status": args[8],
                    "merged_into_id": args[9],
                    "ver_tli": args[10],
                    "ver_lsn": args[11],
                    "ver_seq": args[12],
                    "created_at": existing["created_at"] if existing else args[13],
                    "updated_at": args[14],
                }
                return "INSERT 0 1"
            if "INSERT INTO kb_canonical_facts" in sql:
                fid = str(args[0])
                self.facts[fid] = {
                    "fact_id": fid,
                    "subj_entity_id": args[1],
                    "obj_entity_id": args[2],
                    "rel_type": args[3],
                    "rel_sub_type": args[4],
                    "external_biz_key": args[5],
                    "exclusivity_mode": args[6],
                    "rel_props": _json.loads(args[7]) if isinstance(args[7], str) else dict(args[7] or {}),
                    "source_channel": args[8],
                    "authority_rank": args[9],
                    "source_chunk_ids": list(args[10] or []),
                    "verbatim_quote": args[11],
                    "table_cell_ref": _json.loads(args[12]) if isinstance(args[12], str) else args[12],
                    "confidence": args[13],
                    "report_publish_date": args[14],
                    "valid_from": args[15],
                    "valid_to": args[16],
                    "is_masked": bool(args[17]),
                    "effective_visibility_tier": args[18],
                    "owner_org_codes": list(args[19] or []),
                    "effective_acl_roles": list(args[20] or []),
                    "ver_tli": args[21],
                    "ver_lsn": args[22],
                    "ver_seq": args[23],
                    "ingested_at": args[24],
                    "invalidated_at": args[25],
                    "base_visibility_tier": args[26],
                    "base_owner_org_codes": list(args[27] or []),
                    "base_acl_roles": list(args[28] or []),
                    "has_structured_support": bool(args[29]),
                    "chunk_evidence_map": _json.loads(args[30]) if isinstance(args[30], str) else dict(args[30] or {}),
                }
                return "INSERT 0 1"
            return "OK"

    class _PgSimPool:
        def __init__(self, c: _PgSimConn) -> None:
            self._c = c

        @asynccontextmanager
        async def acquire(self):
            yield self._c

    conn = _PgSimConn()
    tx = PostgresTxSession(conn, cdc_mode="outbox")  # type: ignore[arg-type]
    now = datetime.now(UTC)

    def _mk_pol(eid: str, cname: str, aliases: list[str] | None = None) -> EntityRecord:
        return EntityRecord(
            entity_id=eid,
            entity_type="PolicyDoc",
            canonical_name=cname,
            normalized_aliases=list(aliases or []),
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status="VERIFIED",
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=now,
            updated_at=now,
        )

    def _mk_fact(fid: str, s: str, o: str) -> FactRecord:
        return FactRecord(
            fact_id=fid,
            subj_entity_id=s,
            obj_entity_id=o,
            rel_type="REFERS_TO",
            rel_sub_type="",
            external_biz_key=fid,
            exclusivity_mode="NONE",
            rel_props={},
            source_channel="STRUCTURED_SYNC",
            authority_rank=90,
            source_chunk_ids=[],
            verbatim_quote=None,
            table_cell_ref=None,
            confidence=1.0,
            report_publish_date=date(2026, 2, 1),
            valid_from=date(2026, 2, 1),
            valid_to=None,
            is_masked=False,
            effective_visibility_tier="PUBLIC_FULL",
            owner_org_codes=["ORG_A"],
            effective_acl_roles=["ROLE_A"],
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            ingested_at=now,
            invalidated_at=None,
            base_visibility_tier="PUBLIC_FULL",
            base_owner_org_codes=["ORG_A"],
            base_acl_roles=["ROLE_A"],
            has_structured_support=True,
        )

    # Seed A, B, C + anchor for chained multi-hop A -> B -> C + unmask + LIFO SPLIT on PostgresTxSession
    for eid, nm in (
        ("ent_pg_pol_a", "政策节点A"),
        ("ent_pg_pol_b", "政策节点B"),
        ("ent_pg_pol_c", "政策节点C"),
        ("ent_pg_anchor", "外部上位法基准"),
    ):
        await tx.upsert_entity(_mk_pol(eid, nm))
    await tx.upsert_fact(_mk_fact("fct_pg_a", "ent_pg_pol_a", "ent_pg_anchor"))
    await tx.upsert_fact(_mk_fact("fct_pg_ac_self", "ent_pg_pol_a", "ent_pg_pol_c"))
    await tx.upsert_fact(_mk_fact("fct_pg_b", "ent_pg_pol_b", "ent_pg_anchor"))
    await tx.upsert_fact(_mk_fact("fct_pg_c", "ent_pg_pol_c", "ent_pg_anchor"))

    # Merge A -> B
    m1 = await execute_entity_merge_or_split_in_tx(
        tx,
        TxOpCounter(),
        action_type="MERGE",
        source_entity_id="ent_pg_pol_a",
        target_entity_id="ent_pg_pol_b",
        parent_merge_id=None,
        operator_id="gov",
        reason="m_ab",
        tx_now=now,
    )
    # Mask & Unmask fct_pg_a on merged PolicyDoc B -> peer fct_pg_b caps to STRICT_ISOLATED while masked,
    # and BOTH fct_pg_a and fct_pg_b restore ("PUBLIC_FULL", ["ORG_A"], ["ROLE_A"]) upon unmask!
    await execute_mask_edges_in_tx(
        tx, TxOpCounter(), fact_ids=["fct_pg_a", "fct_pg_ac_self"], is_masked=True, tx_now=now
    )
    f_b_while_masked = await tx.get_fact("fct_pg_b")
    assert f_b_while_masked is not None
    assert f_b_while_masked.effective_visibility_tier == "STRICT_ISOLATED"

    await execute_mask_edges_in_tx(
        tx, TxOpCounter(), fact_ids=["fct_pg_a", "fct_pg_ac_self"], is_masked=False, tx_now=now
    )
    for fid_unm in ("fct_pg_a", "fct_pg_ac_self", "fct_pg_b"):
        f_unm = await tx.get_fact(fid_unm)
        assert f_unm is not None
        assert (
            f_unm.effective_visibility_tier,
            f_unm.owner_org_codes,
            f_unm.effective_acl_roles,
        ) == ("PUBLIC_FULL", ["ORG_A"], ["ROLE_A"])

    # Merge B -> C (chained 2-hop merge; fct_pg_ac_self becomes SELF_MASKED on C!)
    m2 = await execute_entity_merge_or_split_in_tx(
        tx,
        TxOpCounter(),
        action_type="MERGE",
        source_entity_id="ent_pg_pol_b",
        target_entity_id="ent_pg_pol_c",
        parent_merge_id=None,
        operator_id="gov",
        reason="m_bc",
        tx_now=now,
    )
    assert (await tx.get_entity("ent_pg_pol_a")).merged_into_id == "ent_pg_pol_c"  # type: ignore[union-attr]
    assert (await tx.get_fact("fct_pg_ac_self")).is_masked is True  # type: ignore[union-attr]

    # Out-of-order SPLIT(A) before SPLIT(B) must fail with LIFO error
    with pytest.raises(KanonError) as exc_lifo:
        await execute_entity_merge_or_split_in_tx(
            tx,
            TxOpCounter(),
            action_type="SPLIT",
            source_entity_id="ent_pg_pol_a",
            target_entity_id=None,
            parent_merge_id=m1["lineage_id"],
            operator_id="gov",
            reason=" premature_split_a",
            tx_now=now,
        )
    assert "LIFO" in exc_lifo.value.message

    # LIFO SPLIT(B) -> restores fct_pg_a, fct_pg_b, fct_pg_ac_self, and fct_pg_c to ("PUBLIC_FULL", ["ORG_A"], ["ROLE_A"])!
    await execute_entity_merge_or_split_in_tx(
        tx,
        TxOpCounter(),
        action_type="SPLIT",
        source_entity_id="ent_pg_pol_b",
        target_entity_id=None,
        parent_merge_id=m2["lineage_id"],
        operator_id="gov",
        reason="split_bc",
        tx_now=now,
    )
    assert (await tx.get_entity("ent_pg_pol_a")).merged_into_id == "ent_pg_pol_b"  # type: ignore[union-attr]
    for fid_chk in ("fct_pg_a", "fct_pg_ac_self", "fct_pg_b", "fct_pg_c"):
        fc = await tx.get_fact(fid_chk)
        assert fc is not None and fc.is_masked is False
        assert (
            fc.effective_visibility_tier,
            fc.owner_org_codes,
            fc.effective_acl_roles,
        ) == ("PUBLIC_FULL", ["ORG_A"], ["ROLE_A"])

    # LIFO SPLIT(A) -> restores A, B, C completely!
    await execute_entity_merge_or_split_in_tx(
        tx,
        TxOpCounter(),
        action_type="SPLIT",
        source_entity_id="ent_pg_pol_a",
        target_entity_id=None,
        parent_merge_id=m1["lineage_id"],
        operator_id="gov",
        reason="split_ab",
        tx_now=now,
    )
    for eid_chk in ("ent_pg_pol_a", "ent_pg_pol_b", "ent_pg_pol_c"):
        ec = await tx.get_entity(eid_chk)
        assert ec is not None and ec.entity_status == "VERIFIED" and ec.merged_into_id is None
        assert not any(al.startswith("UNINDEXED_POL:") for al in ec.normalized_aliases)
    for fid_chk in ("fct_pg_a", "fct_pg_ac_self", "fct_pg_b", "fct_pg_c"):
        fc = await tx.get_fact(fid_chk)
        assert fc is not None and fc.is_masked is False
        assert (
            fc.effective_visibility_tier,
            fc.owner_org_codes,
            fc.effective_acl_roles,
        ) == ("PUBLIC_FULL", ["ORG_A"], ["ROLE_A"])

    # R4-P2-1 (1): find_policy_entities_by_doc_id main GIN query has NO OR EXISTS(... unnest ...)
    ddl_sql = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "kanonrag"
        / "storage"
        / "ddl"
        / "postgres_schema.sql"
    ).read_text(encoding="utf-8")
    assert "idx_kb_entities_clause_type" in ddl_sql

    did_gin = "doc_gin_50%_test"
    pol_gin_eid = make_entity_id("PolicyDoc", doc_id=did_gin)
    await tx.upsert_entity(_mk_pol(pol_gin_eid, "GIN测试制度", [f"DOC_ID:{did_gin}"]))
    # Simulate a legacy Clause row in SQL that lacks DOC_ID: and only has CLAUSE:
    conn.entities["ent_cls_legacy_gin"] = {
        "entity_id": "ent_cls_legacy_gin",
        "entity_type": "Clause",
        "canonical_name": "遗留条款",
        "normalized_aliases": [f"CLAUSE:{did_gin}:第一条"],
        "cert_no_hmac": None,
        "cert_no_cipher": None,
        "cert_no_masked": None,
        "risk_status": "正常",
        "entity_status": "VERIFIED",
        "merged_into_id": None,
        "ver_tli": 1,
        "ver_lsn": "0/1",
        "ver_seq": 1,
        "created_at": now,
        "updated_at": now,
    }
    conn.sql_log.clear()
    found_pols = await tx.find_policy_entities_by_doc_id(did_gin)
    assert {e.entity_id for e in found_pols} == {pol_gin_eid, "ent_cls_legacy_gin"}
    gin_queries = [
        sql
        for sql, _ in conn.sql_log
        if "normalized_aliases @> ARRAY[$2]::text[]" in sql
    ]
    assert len(gin_queries) == 1
    assert "unnest" not in gin_queries[0].lower()
    assert "or exists" not in gin_queries[0].lower()

    # R4-P2-1 (2): search_entities_lexical("  星瀚科技  ") binds stripped "星瀚科技" to $1
    conn.entities["ent_comp_xh"] = {
        "entity_id": "ent_comp_xh",
        "entity_type": "Company",
        "canonical_name": "星瀚科技股份有限公司",
        "normalized_aliases": ["星瀚科技"],
        "cert_no_hmac": None,
        "cert_no_cipher": None,
        "cert_no_masked": None,
        "risk_status": "正常",
        "entity_status": "VERIFIED",
        "merged_into_id": None,
        "ver_tli": 1,
        "ver_lsn": "0/1",
        "ver_seq": 1,
        "created_at": now,
        "updated_at": now,
    }
    pg_store = PostgresRelationalStore(_PgSimPool(conn))  # type: ignore[arg-type]
    conn.sql_log.clear()
    lex_hits = await pg_store.search_entities_lexical("  星瀚科技  ", entity_type="Company", limit=5)
    assert len(lex_hits) == 1 and lex_hits[0][0].entity_id == "ent_comp_xh" and lex_hits[0][1] == 1.0
    lex_sql_calls = [(sql, args) for sql, args in conn.sql_log if "AS lex_score" in sql]
    assert len(lex_sql_calls) == 1
    assert lex_sql_calls[0][1][0] == "星瀚科技"
    assert await tx.find_policy_entities_by_doc_id("") == []
    assert await pg_store.search_entities_lexical("   ") == []
    assert await pg_store.search_entities_lexical(f"  DOC_ID:{did_gin}  ") == []


@pytest.mark.asyncio
async def test_r5_review_binary_pdf_clause_isolation_merged_supersede_masked_bitemporal_3hop_locks_and_company_merge_recap() -> None:
    """Round 5 adversarial regression suite:
    1. Binary-PDF Stage-2 alias-less Clause collision & CLAUSE:{did}:{sp} / cert_no facts:batch guards.
    2. versions:supersede on MERGED PolicyDoc + dependent policy recapping when affected_facts is empty.
    3. Post-facto masked fact bitemporal history preservation across versions:supersede.
    4. 3-hop transitive policy chain ascending FOR UPDATE lock ordering & full recapping.
    5. Company MERGE/SPLIT dependent policy recapping across SELF_MASKED exclusivity conflicts.
    6. Fail-closed desensitize_fact_for_semantic_index(..., facts_by_ent=None) on dynamic m_fids markers.
    """
    from kanonrag.adapters.doc_parser.layout_merger import parse_structured_document_bytes
    from kanonrag.core.domain.models import EntityRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch
    from kanonrag.synchronization.mod_2b_view_sync.vector_consumer import (
        desensitize_fact_for_semantic_index,
    )

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST,ROLE_SECRET_AUDIT"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # ------------------------------------------------------------------
        # 1. Binary PDF Stage-2 alias-less Clause collision + CLAUSE: & cert_no guards
        # ------------------------------------------------------------------
        bad_cert_resp = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-bad-cert-01"),
            json={
                "batch_source": "B_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_pol_bad_cert_01",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "非法证件号制度",
                        "cert_no": "91310000777788889A",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_pol_bad_cert_01",
                        "obj_entity_id": "ent_pol_bad_cert_01",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-01",
                    }
                ],
            },
        )
        assert bad_cert_resp.status_code == 400
        assert "cert_no" in bad_cert_resp.text

        pdf_did = "doc_pdf_collide_r5"
        cls_pdf_eid = make_entity_id("Clause", doc_id=pdf_did, section_path="第一章 > 第一条")
        r_seed_cls = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-pdf-seed-01"),
            json={
                "batch_source": "B_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": cls_pdf_eid,
                        "entity_type": "Clause",
                        "canonical_name": "甲机构绝密首条",
                        "normalized_aliases": ["绝密暗语PDF99"],
                    },
                    {
                        "entity_id": "ent_pol_orga_sec_anchor",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲秘密母法",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_sec_anchor"],
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": cls_pdf_eid,
                        "obj_entity_id": "ent_pol_orga_sec_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    }
                ],
            },
        )
        assert r_seed_cls.status_code == 200
        await rt.sync_once()

        # ORG_B attempts to attach CLAUSE:doc_pdf_collide_r5:第一章 > 第一条 onto a fresh Clause ID via facts:batch
        r_cls_hijack = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r5rev-cls-hijack-01"),
            json={
                "batch_source": "B_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_cls_orgb_probe_01",
                        "entity_type": "Clause",
                        "canonical_name": "乙探测条款",
                        "normalized_aliases": [f"CLAUSE:{pdf_did}:第一章 > 第一条"],
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_cls_orgb_probe_01",
                        "obj_entity_id": "ent_cls_orgb_probe_01",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-01",
                    }
                ],
            },
        )
        assert r_cls_hijack.status_code == 403

        # ORG_B uploads an opaque binary PDF (%PDF-1.4) whose Stage-1 parsed layout produces "第一章 > 第一条"
        orig_parse_uri = rt.doc_parser.parse_document_uri

        async def _fake_pdf_parse_uri(
            content_uri: str, *, expected_sha256: str | None = None
        ) -> dict[str, Any]:
            raw_bytes = await rt.storage.objects.get_uri_bytes(content_uri)
            if raw_bytes.startswith(b"%PDF-1.4"):
                if expected_sha256 is not None:
                    assert hashlib.sha256(raw_bytes).hexdigest() == expected_sha256.strip().lower()
                return parse_structured_document_bytes(
                    "# 第一章\n\n第一条 乙机构公开PDF条款正文。\n".encode(),
                    ocr_threshold=0.8,
                )
            return await orig_parse_uri(content_uri, expected_sha256=expected_sha256)

        rt.doc_parser.parse_document_uri = _fake_pdf_parse_uri  # type: ignore[method-assign]
        try:
            pdf_v1 = b"%PDF-1.4\n%opaque-binary-v1\n"
            uri_pdf1 = await rt.storage.objects.put_object(
                "kb-raw-docs", "raw/r5_collide_v1.pdf", pdf_v1
            )
            r_pdf1 = await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev-pdf-up-01"),
                json={
                    "doc_id": pdf_did,
                    "doc_title": "乙机构公开PDF制度",
                    "masked_doc_title": "公开制度",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-02-01",
                    "valid_from": "2026-02-01",
                    "content_uri": uri_pdf1,
                    "content_sha256": hashlib.sha256(pdf_v1).hexdigest(),
                },
            )
            assert r_pdf1.status_code in (200, 202)
            await rt.sync_once()

            # Same-SHA metadata update by ORG_B after Stage-2 chunks exist in kb_chunks
            r_pdf_meta = await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev-pdf-meta-02"),
                json={
                    "doc_id": pdf_did,
                    "doc_title": "乙机构公开PDF制度V2",
                    "masked_doc_title": "公开制度V2",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-02-01",
                    "valid_from": "2026-02-01",
                    "content_uri": uri_pdf1,
                    "content_sha256": hashlib.sha256(pdf_v1).hexdigest(),
                },
            )
            assert r_pdf_meta.status_code == 200
            await rt.sync_once()

            # Diff-SHA re-upload by ORG_B
            pdf_v3 = b"%PDF-1.4\n%opaque-binary-v3\n"
            uri_pdf3 = await rt.storage.objects.put_object(
                "kb-raw-docs", "raw/r5_collide_v3.pdf", pdf_v3
            )
            r_pdf_reup = await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev-pdf-reup-03"),
                json={
                    "doc_id": pdf_did,
                    "doc_title": "乙机构公开PDF制度V3",
                    "masked_doc_title": "公开制度V3",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-02-02",
                    "valid_from": "2026-02-02",
                    "content_uri": uri_pdf3,
                    "content_sha256": hashlib.sha256(pdf_v3).hexdigest(),
                },
            )
            assert r_pdf_reup.status_code in (200, 202)
            await rt.sync_once()
        finally:
            rt.doc_parser.parse_document_uri = orig_parse_uri  # type: ignore[method-assign]

        cls_after = rt.storage.relational.entities[cls_pdf_eid]  # type: ignore[attr-defined]
        assert cls_after.canonical_name == "甲机构绝密首条"
        assert f"DOC_ID:{pdf_did}" not in cls_after.normalized_aliases
        cls_emb = rt.storage.relational.graph_embeddings[mid][("ENTITY", cls_pdf_eid)]  # type: ignore[attr-defined]
        assert cls_emb.visibility_tier == "STRICT_ISOLATED"
        assert cls_emb.owner_org_codes == ["ORG_A"]
        for emb_row in rt.storage.relational.graph_embeddings[mid].values():  # type: ignore[attr-defined]
            if emb_row.visibility_tier != "STRICT_ISOLATED" or "ORG_B" in emb_row.owner_org_codes:
                assert "绝密暗语PDF99" not in emb_row.semantic_text

        # ------------------------------------------------------------------
        # 2 & 3. versions:supersede on MERGED PolicyDoc (with empty affected_facts recapping)
        #        AND post-facto masked fact bitemporal history preservation
        # ------------------------------------------------------------------
        sup_old_md = "# 第一章 总则\n\n第一条 旧版公开规定。\n".encode()
        sup_new_md = "# 第一章 总则\n\n第一条 新版公开规定。\n".encode()
        u_sold = await rt.storage.objects.put_object("kb-raw-docs", "raw/r5_sold.md", sup_old_md)
        u_snew = await rt.storage.objects.put_object("kb-raw-docs", "raw/r5_snew.md", sup_new_md)
        for did_s, title_s, uri_s, raw_s, idem_s in [
            ("doc_r5_sup_old", "旧版待废止制度", u_sold, sup_old_md, "r5rev-sup-old-01"),
            ("doc_r5_sup_new", "新版替代制度", u_snew, sup_new_md, "r5rev-sup-new-01"),
        ]:
            rs = await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", roles=w_roles, idem=idem_s),
                json={
                    "doc_id": did_s,
                    "doc_title": title_s,
                    "masked_doc_title": "公开制度",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_A",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-05",
                    "valid_from": "2026-01-05",
                    "content_uri": uri_s,
                    "content_sha256": hashlib.sha256(raw_s).hexdigest(),
                },
            )
            assert rs.status_code in (200, 202)
        await rt.sync_once()

        old_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_r5_sup_old")
        new_pol_eid = make_entity_id("PolicyDoc", doc_id="doc_r5_sup_new")
        old_chunks = [
            c
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_r5_sup_old" and c.is_active
        ]
        assert old_chunks

        # Create a pure DOC_EXTRACT chunk-backed fact on old_doc, mask it post-facto, and record t_between
        mrg_tgt_eid = make_entity_id("PolicyDoc", doc_id="ext_ORG_A_r5_mrg_tgt")
        law_peer_eid = make_entity_id("PolicyDoc", doc_id="ext_ORG_A_r5_law_peer")
        r_mk_mrg = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-sup-batch-01"),
            json={
                "batch_source": "B_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 60,
                "entities": [
                    {
                        "entity_id": mrg_tgt_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "合并目标外部制度",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_r5_mrg_tgt"],
                    },
                    {
                        "entity_id": law_peer_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "上位外部基准法",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_r5_law_peer"],
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": law_peer_eid,
                        "obj_entity_id": law_peer_eid,
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-05",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_mk_mrg.status_code == 200
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_r5_sup_old",
                entities=[],
                facts=[
                    CandidateFactInput(
                        subj_entity_id=old_pol_eid,
                        obj_entity_id=law_peer_eid,
                        rel_type="REFERS_TO",
                        external_biz_key="old_doc_chk_only",
                        source_channel="DOC_EXTRACT",
                        authority_rank=80,
                        source_chunk_ids=[old_chunks[0].chunk_id],
                        verbatim_quote="旧版公开规定。",
                        valid_from=date(2026, 1, 5),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_A"],
                        base_acl_roles=["ROLE_ANALYST"],
                        source_doc_id="doc_r5_sup_old",
                    )
                ],
                mark_doc_indexed=True,
            )
        )
        f_old_chk = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "old_doc_chk_only"
        )

        # Mask f_old_chk post-facto -> now old_doc has ZERO active unmasked chunk-referencing facts!
        await asyncio.sleep(0.02)
        r_mask_old = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-mask-old-01"),
            json={
                "fact_ids": [f_old_chk.fact_id],
                "is_masked": True,
                "reason": "compliance_redact",
                "operator_id": "gov_1",
            },
        )
        assert r_mask_old.status_code == 200
        masked_inv_ts = rt.storage.relational.facts[f_old_chk.fact_id].invalidated_at  # type: ignore[attr-defined]
        assert masked_inv_ts is not None
        await asyncio.sleep(0.02)
        t_between = datetime.now(UTC)
        await asyncio.sleep(0.02)

        # Merge old_pol_eid -> mrg_tgt_eid, then run versions:supersede with affected_facts == []!
        r_mrg_old = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-mrg-old-01"),
            json={
                "action_type": "MERGE",
                "source_entity_id": old_pol_eid,
                "target_entity_id": mrg_tgt_eid,
                "operator_id": "gov_1",
                "reason": "consolidate_old_policy",
            },
        )
        assert r_mrg_old.status_code == 200

        r_sup = await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-sup-exec-01"),
            json={
                "old_doc_id": "doc_r5_sup_old",
                "new_doc_id": "doc_r5_sup_new",
                "effective_end_date": "2026-03-01",
                "reason": "2026_revision",
                "operator_id": "gov_1",
            },
        )
        assert r_sup.status_code == 200
        await rt.sync_once()

        # SUPERSEDES edge must land on active mrg_tgt_eid, NOT on MERGED tombstone old_pol_eid!
        sup_facts = [
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.rel_type == "SUPERSEDES" and f.subj_entity_id == new_pol_eid
        ]
        assert len(sup_facts) == 1
        assert sup_facts[0].obj_entity_id == mrg_tgt_eid
        assert rt.storage.relational.entities[old_pol_eid].entity_status == "MERGED"  # type: ignore[attr-defined]

        # Post-facto masked fact f_old_chk must preserve its earlier invalidated_at and NOT resurrect at t_between!
        assert rt.storage.relational.facts[f_old_chk.fact_id].invalidated_at == masked_inv_ts  # type: ignore[attr-defined]
        r_hist = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_A", roles=w_roles),
            json={
                "entity_ids": [old_pol_eid, mrg_tgt_eid, law_peer_eid],
                "as_of_valid_date": "2026-02-01",
                "as_of_ingested_at": t_between.isoformat(),
            },
        )
        assert r_hist.status_code == 200
        hist_fids = {item["fact_id"] for item in r_hist.json()["verified_facts"]}
        assert f_old_chk.fact_id not in hist_fids

        # ------------------------------------------------------------------
        # 4. 3-Hop Transitive Policy Chain Lock Ordering & Full Recapping
        # ------------------------------------------------------------------
        r_3hop_init = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-3hop-init-01"),
            json={
                "batch_source": "B_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_anc1",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "公开锚点1",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_anc1"],
                    },
                    {
                        "entity_id": "ent_anc3",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "公开锚点3",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_anc3"],
                    },
                    {
                        "entity_id": "ent_p1",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "P1目标",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_p1"],
                    },
                    {
                        "entity_id": "ent_p1_src",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "P1源秘密",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_p1s"],
                    },
                    {
                        "entity_id": "ent_p2",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "P2目标",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_p2"],
                    },
                    {
                        "entity_id": "ent_p2_src",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "P2源秘密",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_p2s"],
                    },
                    {
                        "entity_id": "ent_p3",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "P3目标",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_p3"],
                    },
                    {
                        "entity_id": "ent_p3_src",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "P3源秘密",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_p3s"],
                    },
                    {
                        "entity_id": "ent_pol_3hop_sec_hub",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "三跳秘密锚点",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_3hop_sec"],
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_anc1",
                        "obj_entity_id": "ent_anc1",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_anc3",
                        "obj_entity_id": "ent_anc3",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_pol_3hop_sec_hub",
                        "obj_entity_id": "ent_p1_src",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    },
                    {
                        "subj_entity_id": "ent_p1_src",
                        "obj_entity_id": "ent_anc1",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_pol_3hop_sec_hub",
                        "obj_entity_id": "ent_p2_src",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    },
                    {
                        "subj_entity_id": "ent_pol_3hop_sec_hub",
                        "obj_entity_id": "ent_p3_src",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    },
                ],
            },
        )
        assert r_3hop_init.status_code == 200

        for idx_m, (s_m, t_m, prev_hub) in enumerate(
            [
                ("ent_p1_src", "ent_p1", None),
                ("ent_p2_src", "ent_p2", "ent_p1"),
                ("ent_p3_src", "ent_p3", "ent_p2"),
            ]
        ):
            if prev_hub is not None:
                r_pre_link = await client.post(
                    "/v1/ingestion/facts:batch",
                    headers=_headers("ORG_A", roles=w_roles, idem=f"r5rev-3hop-link-{idx_m}"),
                    json={
                        "batch_source": "B_SRC",
                        "source_channel": "STRUCTURED_SYNC",
                        "default_authority_rank": 90,
                        "entities": [],
                        "facts": [
                            {
                                "subj_entity_id": s_m,
                                "obj_entity_id": prev_hub,
                                "rel_type": "REFERS_TO",
                                "valid_from": "2026-01-02",
                                "effective_visibility_tier": "PUBLIC_FULL",
                                "owner_org_codes": ["ORG_A"],
                                "effective_acl_roles": ["ROLE_ANALYST"],
                            }
                        ],
                    },
                )
                assert r_pre_link.status_code == 200
            rm = await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem=f"r5rev-3hop-mrg-{idx_m}"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": s_m,
                    "target_entity_id": t_m,
                    "operator_id": "gov_1",
                    "reason": "setup_3hop",
                },
            )
            assert rm.status_code == 200

        r_3hop_edges = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-3hop-edges-01"),
            json={
                "batch_source": "B_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_p3",
                        "obj_entity_id": "ent_anc3",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-02",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_3hop_edges.status_code == 200

        f_p1_pub = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_p1" and f.obj_entity_id == "ent_anc1"
        )
        f_21 = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_p2" and f.obj_entity_id == "ent_p1"
        )
        f_32 = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_p3" and f.obj_entity_id == "ent_p2"
        )
        f_3anc = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_p3" and f.obj_entity_id == "ent_anc3"
        )
        assert f_21.effective_visibility_tier == "PUBLIC_FULL"
        assert f_32.effective_visibility_tier == "PUBLIC_FULL"
        assert f_3anc.effective_visibility_tier == "PUBLIC_FULL"

        # Mask f_p1_pub -> cascades across all 3 hops AND locks all 5 entities ascending first!
        r_3hop_mask = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-3hop-mask-01"),
            json={
                "fact_ids": [f_p1_pub.fact_id],
                "is_masked": True,
                "reason": "cascade_3hop",
                "operator_id": "gov_1",
            },
        )
        assert r_3hop_mask.status_code == 200
        ops_mask = list(rt.storage.relational.last_tx_ops_log)  # type: ignore[attr-defined]
        lock_entries = [op for op in ops_mask if op.startswith("LOCK_ENTITIES:")]
        assert len(lock_entries) == 1
        locked_csv = lock_entries[0].split(":", 1)[1].split(",")
        assert locked_csv == sorted(locked_csv)
        for req_eid in ("ent_anc1", "ent_anc3", "ent_p1", "ent_p2", "ent_p3"):
            assert req_eid in locked_csv
        first_upsert_idx = next(
            i for i, op in enumerate(ops_mask) if op.startswith("UPSERT_ENTITY:")
        )
        assert ops_mask.index(lock_entries[0]) < first_upsert_idx
        for op in ops_mask:
            if op.startswith("UPSERT_ENTITY:"):
                assert op.split(":", 1)[1] in locked_csv

        assert rt.storage.relational.facts[f_21.fact_id].effective_visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_21.fact_id].owner_org_codes == ["ORG_A"]  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_32.fact_id].effective_visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_32.fact_id].owner_org_codes == ["ORG_A"]  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_3anc.fact_id].effective_visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_3anc.fact_id].owner_org_codes == ["ORG_A"]  # type: ignore[attr-defined]

        # Unmask f_p1_pub -> restores all 3 hops to PUBLIC_FULL with strict ascending pre-locking
        r_3hop_unmask = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-3hop-unmask-01"),
            json={
                "fact_ids": [f_p1_pub.fact_id],
                "is_masked": False,
                "reason": "restore_3hop",
                "operator_id": "gov_1",
            },
        )
        assert r_3hop_unmask.status_code == 200
        assert rt.storage.relational.facts[f_21.fact_id].effective_visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_32.fact_id].effective_visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_3anc.fact_id].effective_visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]

        # ------------------------------------------------------------------
        # 5. Company MERGE & SPLIT recaps dependent policy facts across exclusive conflict
        # ------------------------------------------------------------------
        rt.storage.relational.ontology_rules["GOVERNED_BY_MAIN_POL"] = OntologySchemaRule(  # type: ignore[attr-defined]
            ontology_version="v1.0",
            rel_type="GOVERNED_BY_MAIN_POL",
            allowed_subj_types=["PolicyDoc"],
            allowed_obj_types=["Company"],
            exclusivity_policy="TARGET_EXCLUSIVE",
            ppr_edge_weight=0.9,
            extract_json_schema={"type": "object", "additionalProperties": True},
            nli_hypothesis_tpl="{subj_name}主要规制{obj_name}。",
        )
        r_comp_init = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-comp-init-01"),
            json={
                "batch_source": "B_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 60,
                "entities": [
                    {
                        "entity_type": "Company",
                        "canonical_name": "合并源企业S9",
                        "cert_no": "91310000999900011C",
                    },
                    {
                        "entity_type": "Company",
                        "canonical_name": "合并目标企业S9",
                        "cert_no": "91310000999900022D",
                    },
                    {
                        "entity_id": "ent_pol_s9_src",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "S9敏感源制度",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_s9_src"],
                    },
                    {
                        "entity_id": "ent_pol_s9_tgt",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "S9合并制度",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_s9_tgt"],
                    },
                    {
                        "entity_id": "ent_pol_s9_law",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "S9公开基准法",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_s9_law"],
                    },
                    {
                        "entity_id": "ent_pol_s9_sec_anchor",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "S9秘密锚点",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_s9_sec"],
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_pol_s9_law",
                        "obj_entity_id": "ent_pol_s9_law",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    # TARGET_EXCLUSIVE edge: Pol_S9_src -> CompA (PUBLIC_FULL, rank 60)
                    {
                        "subj_entity_id": "ent_pol_s9_src",
                        "obj_cert_no": "91310000999900011C",
                        "obj_entity_type": "Company",
                        "rel_type": "GOVERNED_BY_MAIN_POL",
                        "authority_rank": 60,
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    # STRICT_ISOLATED edge on Pol_S9_src -> Pol_S9_sec_anchor
                    {
                        "subj_entity_id": "ent_pol_s9_sec_anchor",
                        "obj_entity_id": "ent_pol_s9_src",
                        "rel_type": "REFERS_TO",
                        "authority_rank": 60,
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    },
                    # TARGET_EXCLUSIVE edge: Pol_S9_law -> CompB (STRICT_ISOLATED, rank 95)
                    {
                        "subj_entity_id": "ent_pol_s9_law",
                        "obj_cert_no": "91310000999900022D",
                        "obj_entity_type": "Company",
                        "rel_type": "GOVERNED_BY_MAIN_POL",
                        "authority_rank": 95,
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    },
                ],
            },
        )
        assert r_comp_init.status_code == 200
        comp_a_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "合并源企业S9"
        )
        comp_b_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "合并目标企业S9"
        )

        # Merge ent_pol_s9_src -> ent_pol_s9_tgt, then add PUBLIC_FULL peer edge f_s9_supp (ent_pol_s9_tgt -> ent_pol_s9_law)
        r_mrg_s9_pol = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-s9-pol-mrg-01"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_pol_s9_src",
                "target_entity_id": "ent_pol_s9_tgt",
                "operator_id": "gov_1",
                "reason": "merge_s9_pol",
            },
        )
        assert r_mrg_s9_pol.status_code == 200

        r_s9_peer = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-s9-peer-01"),
            json={
                "batch_source": "B_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_pol_s9_tgt",
                        "obj_entity_id": "ent_pol_s9_law",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-02",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_s9_peer.status_code == 200
        f_s9_supp = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_pol_s9_tgt"
            and f.obj_entity_id == "ent_pol_s9_law"
            and f.rel_type == "SUPPLEMENTS"
        )
        assert f_s9_supp.effective_visibility_tier == "PUBLIC_FULL"

        # Now MERGE CompA -> CompB: CompB's rank-95 PARTNERS_WITH suppresses CompA's rank-60 PARTNERS_WITH
        # to ent_pol_s9_tgt, leaving ent_pol_s9_tgt's merged marker with ONLY STRICT_ISOLATED facts!
        r_mrg_comp = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-s9-comp-mrg-01"),
            json={
                "action_type": "MERGE",
                "source_entity_id": comp_a_eid,
                "target_entity_id": comp_b_eid,
                "operator_id": "gov_1",
                "reason": "merge_comp_s9",
            },
        )
        assert r_mrg_comp.status_code == 200
        await rt.sync_once()
        assert rt.storage.relational.facts[f_s9_supp.fact_id].effective_visibility_tier == "STRICT_ISOLATED"  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_s9_supp.fact_id].owner_org_codes == ["ORG_A"]  # type: ignore[attr-defined]

        # ORG_B cannot hijack ORG_A's STRICT_ISOLATED PolicyDoc via entities:merge either
        r_cross_mrg = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_B", roles=w_roles, idem="r5rev-cross-mrg-01"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_pol_s9_tgt",
                "target_entity_id": "ent_pol_s9_law",
                "operator_id": "gov_b",
                "reason": "cross_org_hijack_attempt",
            },
        )
        assert r_cross_mrg.status_code == 403

        # SPLIT CompA from CompB -> restores CompA's PUBLIC_FULL PARTNERS_WITH and uncaps f_s9_supp!
        r_spl_comp = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev-s9-comp-spl-01"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": comp_a_eid,
                "parent_merge_id": r_mrg_comp.json()["lineage_id"],
                "operator_id": "gov_1",
                "reason": "split_comp_s9",
            },
        )
        assert r_spl_comp.status_code == 200
        await rt.sync_once()
        assert rt.storage.relational.facts[f_s9_supp.fact_id].effective_visibility_tier == "PUBLIC_FULL"  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # 6. Fail-closed desensitize_fact_for_semantic_index(..., facts_by_ent=None)
    # ------------------------------------------------------------------
    now_dt = datetime.now(UTC)
    dyn_pol = EntityRecord(
        entity_id="ent_dyn_pol_1",
        entity_type="PolicyDoc",
        canonical_name="绝密动态合并制度原名",
        normalized_aliases=[
            "DOC_ID:ext_ORG_A_dyn1",
            "UNINDEXED_POL:ent_dyn_src|PUBLIC_FULL|ORG_A|ROLE_ANALYST|fct_closed_pub",
        ],
        cert_no_hmac=None,
        cert_no_cipher=None,
        cert_no_masked=None,
        risk_status="正常",
        entity_status="VERIFIED",
        merged_into_id=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        created_at=now_dt,
        updated_at=now_dt,
    )
    safe_s, safe_o, _ = desensitize_fact_for_semantic_index(
        fact_visibility_tier="PUBLIC_FULL",
        subj_id="ent_dyn_pol_1",
        obj_id="ent_other",
        subj_name="绝密动态合并制度原名",
        obj_name="公开对象",
        rel_props={},
        ent_map={"ent_dyn_pol_1": dyn_pol},
        docs_map={},
        facts_by_ent=None,
    )
    assert safe_s == "内部制度"
    assert "绝密动态合并制度原名" not in safe_s
    assert safe_o == "公开对象"



@pytest.mark.asyncio
async def test_r5_p0_1_cross_org_edges_mask_guard_and_provisional_company_person_hijack_isolation() -> None:
    """R5-P0-1:
    1. edges:mask enforces caller_org fact ownership and policy/provisional endpoint org ownership (blocks cross-org unmask leak & mask DoS with 403).
    2. PROVISIONAL/uncertified Company & Person (cert_no_hmac is None) block cross-org MERGE, SPLIT, facts:batch (entities[] incl. cert-stuffing & facts[], before & after merge chain), and reviews:decide (APPROVED & MODIFIED canonical_name copy), and isolate in MOD-1B disambiguator + commit_internal_ingestion_batch.
    """
    from kanonrag.core.domain.models import DocumentRecord, EntityRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST,ROLE_SECRET_AUDIT"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # ------------------------------------------------------------------
        # Part 1: edges:mask Cross-Org Unmask Leak & Mask DoS
        # ------------------------------------------------------------------
        sec_md = "第一章 绝密风控\n\n第一条 甲机构绝密内部底线。\n".encode()
        sec_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r5_p01_sec.md", sec_md)
        r_doc_a = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p01-doc-a-01"),
            json={
                "doc_id": "doc_r5p01_sec_a",
                "doc_title": "甲机构绝密风控底稿R5",
                "masked_doc_title": "内部制度A",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                "publish_date": "2026-01-10",
                "valid_from": "2026-01-10",
                "content_uri": sec_uri,
                "content_sha256": hashlib.sha256(sec_md).hexdigest(),
            },
        )
        assert r_doc_a.status_code in (200, 202)
        await rt.sync_once()
        pol_sec_eid = make_entity_id("PolicyDoc", doc_id="doc_r5p01_sec_a")

        # Seed unindexed policy in ORG_A with a PUBLIC_FULL edge (owner_org_codes omitted -> []!)
        # and an active STRICT_ISOLATED edge in ORG_A
        r_seed_pol = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p01-seed-pol-01"),
            json={
                "batch_source": "R5_P01",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r5p01_unidx_a",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲绝密过渡预案R5",
                    },
                    {
                        "entity_id": "ent_r5p01_pub_pol_ref",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "外部公开基准规范R5",
                    },
                    {
                        "entity_id": "ent_r5p01_pub_comp",
                        "entity_type": "Company",
                        "canonical_name": "华夏公开实业股份有限公司",
                        "cert_no": "91310000123456789A",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r5p01_unidx_a",
                        "obj_entity_id": "ent_r5p01_pub_pol_ref",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-10",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    },
                    {
                        "subj_entity_id": pol_sec_eid,
                        "obj_entity_id": "ent_r5p01_pub_pol_ref",
                        "rel_type": "SUPPLEMENTS",
                        "external_biz_key": "ACTIVE_A",
                        "valid_from": "2026-01-11",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_seed_pol.status_code == 200
        await rt.sync_once()

        pub_comp_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "华夏公开实业股份有限公司"
        )
        f_pub_unidx = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_r5p01_unidx_a"
        )
        f_active_a = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "ACTIVE_A"
        )

        # ORG_B cannot DoS-mask ORG_A's edges (neither chunkless PUBLIC_FULL nor STRICT_ISOLATED)
        for idx_b, target_fid in enumerate((f_pub_unidx, f_active_a)):
            r_dos = await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_B", roles=w_roles, idem=f"r5p01-orgb-dos-{idx_b}"),
                json={
                    "fact_ids": [target_fid],
                    "is_masked": True,
                    "operator_id": "gov_b",
                    "reason": "cross_org_dos_attempt",
                },
            )
            assert r_dos.status_code == 403
            assert rt.storage.relational.facts[target_fid].is_masked is False  # type: ignore[attr-defined]

        # ORG_A merges ent_r5p01_unidx_a into pol_sec_eid and masks f_pub_unidx
        r_mrg_pol = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p01-mrg-pol-01"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r5p01_unidx_a",
                "target_entity_id": pol_sec_eid,
                "operator_id": "gov_a",
                "reason": "merge_into_sec_pol",
            },
        )
        assert r_mrg_pol.status_code == 200
        r_mask_a = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p01-orga-mask-01"),
            json={
                "fact_ids": [f_pub_unidx],
                "is_masked": True,
                "operator_id": "gov_a",
                "reason": "mask_orga_edge",
            },
        )
        assert r_mask_a.status_code == 200
        assert rt.storage.relational.facts[f_pub_unidx].is_masked is True  # type: ignore[attr-defined]

        # ORG_B attempts to unmask f_pub_unidx -> 403 INSUFFICIENT_ROLE_PERMISSION
        r_unmask_b = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_B", roles=w_roles, idem="r5p01-orgb-unmask-01"),
            json={
                "fact_ids": [f_pub_unidx],
                "is_masked": False,
                "operator_id": "gov_b",
                "reason": "cross_org_unmask_leak",
            },
        )
        assert r_unmask_b.status_code == 403
        assert rt.storage.relational.facts[f_pub_unidx].is_masked is True  # type: ignore[attr-defined]

        # ------------------------------------------------------------------
        # Part 2: PROVISIONAL Company / Person Cross-Org Hijack Guards
        # ------------------------------------------------------------------
        r_seed_prov = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p01-seed-prov-01"),
            json={
                "batch_source": "R5_P01_PROV",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_prov_comp_a1",
                        "entity_type": "Company",
                        "canonical_name": "甲绝密空壳控股公司",
                        "normalized_aliases": ["甲暗影项目代号K9"],
                    },
                    {
                        "entity_id": "ent_prov_comp_a2",
                        "entity_type": "Company",
                        "canonical_name": "甲绝密空壳二号公司",
                    },
                    {
                        "entity_id": "ent_prov_pers_a1",
                        "entity_type": "Person",
                        "canonical_name": "张绝密代持人",
                        "normalized_aliases": ["代持暗语P7"],
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_prov_comp_a1",
                        "obj_entity_id": pub_comp_eid,
                        "rel_type": "GUARANTEES",
                        "valid_from": "2026-01-12",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_prov_comp_a2",
                        "obj_entity_id": pub_comp_eid,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G_A2",
                        "valid_from": "2026-01-12",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_prov_pers_a1",
                        "obj_entity_id": pub_comp_eid,
                        "rel_type": "IMPLICIT_ASSOC",
                        "valid_from": "2026-01-12",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_seed_prov.status_code == 200

        # ORG_B seeds its own PUBLIC_FULL VERIFIED Companies
        r_seed_orgb = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r5p01-seed-orgb-01"),
            json={
                "batch_source": "R5_P01_ORGB",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_ver_comp_b1",
                        "entity_type": "Company",
                        "canonical_name": "乙公开集团股份有限公司",
                        "cert_no": "91110000987654321B",
                    },
                    {
                        "entity_id": "ent_ver_comp_b2",
                        "entity_type": "Company",
                        "canonical_name": "乙公开子公司有限公司",
                        "cert_no": "91110000876543210C",
                    },
                ],
                "facts": [
                    {
                        "subj_cert_no": "91110000987654321B",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "91110000876543210C",
                        "obj_entity_type": "Company",
                        "rel_type": "HOLDS_SHARE",
                        "rel_props": {"share_ratio": 0.60},
                        "valid_from": "2026-01-10",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_seed_orgb.status_code == 200
        await rt.sync_once()
        comp_b_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "乙公开集团股份有限公司"
        )
        comp_b2_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "乙公开子公司有限公司"
        )

        # 2a. Cross-org MERGE (both S->T and T->S) rejected with 403
        for m_idx, (m_src, m_tgt) in enumerate(
            [("ent_prov_comp_a1", comp_b_eid), (comp_b_eid, "ent_prov_comp_a1")]
        ):
            r_xm = await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem=f"r5p01-xm-{m_idx}"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": m_src,
                    "target_entity_id": m_tgt,
                    "operator_id": "gov_b",
                    "reason": "hijack_merge",
                },
            )
            assert r_xm.status_code == 403

        # ORG_A merges ent_prov_comp_a1 -> ent_prov_comp_a2 (valid same-org merge),
        # then ORG_B attempts SPLIT -> 403!
        r_mrg_a12 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p01-mrg-a12"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_prov_comp_a1",
                "target_entity_id": "ent_prov_comp_a2",
                "operator_id": "gov_a",
                "reason": "same_org_prov_merge",
            },
        )
        assert r_mrg_a12.status_code == 200
        lid_a12 = r_mrg_a12.json()["lineage_id"]

        r_xspl = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_B", roles=w_roles, idem="r5p01-xspl-01"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": "ent_prov_comp_a1",
                "parent_merge_id": lid_a12,
                "operator_id": "gov_b",
                "reason": "hijack_split",
            },
        )
        assert r_xspl.status_code == 403

        # 2b. Cross-org facts:batch hijacks (entities[] raw, merged, cert-stuffing; facts[] raw & merged) -> 403
        dummy_b_fact = {
            "subj_entity_id": comp_b_eid,
            "obj_entity_id": comp_b2_eid,
            "rel_type": "IMPLICIT_ASSOC",
            "valid_from": "2026-02-01",
            "effective_visibility_tier": "PUBLIC_FULL",
        }
        for fb_idx, fb_payload in enumerate(
            [
                {
                    "entities": [
                        {
                            "entity_id": "ent_prov_comp_a1",
                            "entity_type": "Company",
                            "canonical_name": "乙篡改名称",
                        }
                    ],
                    "facts": [dummy_b_fact],
                },
                {
                    "entities": [
                        {
                            "entity_id": "ent_prov_comp_a2",
                            "entity_type": "Company",
                            "canonical_name": "乙篡改合并目标",
                        }
                    ],
                    "facts": [dummy_b_fact],
                },
                {
                    "entities": [
                        {
                            "entity_id": "ent_prov_comp_a2",
                            "entity_type": "Company",
                            "canonical_name": "乙注证夺取",
                            "cert_no": "91440300555566667C",
                        }
                    ],
                    "facts": [dummy_b_fact],
                },
                {
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_prov_comp_a1",
                            "obj_entity_id": comp_b_eid,
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-02-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
                {
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_prov_pers_a1",
                            "obj_entity_id": comp_b_eid,
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-02-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            ]
        ):
            r_xfb = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem=f"r5p01-xfb-{fb_idx}"),
                json={
                    "batch_source": "R5_HIJACK",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    **fb_payload,
                },
            )
            assert r_xfb.status_code == 403

        # 2c. Cross-org reviews:decide (APPROVED & MODIFIED canonical_name copy / cert injection, raw & merged) -> 403
        async with rt.storage.relational.transaction() as tx:
            rev_app = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": "ent_prov_comp_a1",
                    "obj_entity_id": comp_b_eid,
                    "rel_type": "GUARANTEES",
                    "valid_from": "2026-02-05",
                    "effective_visibility_tier": "PUBLIC_FULL",
                    "owner_org_codes": ["ORG_B"],
                },
                nli_score=0.80,
                trigger_reason="NLI_GRAY_ZONE",
            )
            rev_mod = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": "ent_prov_comp_a1",
                    "obj_entity_id": comp_b_eid,
                    "rel_type": "GUARANTEES",
                    "valid_from": "2026-02-05",
                    "effective_visibility_tier": "PUBLIC_FULL",
                    "owner_org_codes": ["ORG_B"],
                },
                nli_score=0.80,
                trigger_reason="NLI_GRAY_ZONE",
            )

        r_rev_app = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_B", roles=w_roles, idem="r5p01-rev-app-01"),
            json={
                "review_id": rev_app.review_id,
                "decision": "APPROVED",
                "reviewer_id": "gov_b",
                "review_note": "approve_hijack",
            },
        )
        assert r_rev_app.status_code == 403

        r_rev_mod = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_B", roles=w_roles, idem="r5p01-rev-mod-01"),
            json={
                "review_id": rev_mod.review_id,
                "decision": "MODIFIED",
                "modified_candidate": {"subj_cert_no": "91440300111122223D"},
                "reviewer_id": "gov_b",
                "review_note": "copy_secret_cname_onto_new_verified_entity",
            },
        )
        assert r_rev_mod.status_code == 403

        # 2d. MOD-1B disambiguator & commit_internal_ingestion_batch isolate cross-org PROVISIONAL mentions
        now_dt = datetime.now(UTC)
        doc_b = DocumentRecord(
            doc_id="doc_r5p01_orgb_rep",
            doc_title="乙机构公开研报",
            masked_doc_title="公开研报",
            doc_no=None,
            doc_category="REPORT",
            provenance_type="REPORT_ORIGINAL",
            visibility_tier="PUBLIC_FULL",
            org_code="ORG_B",
            acl_roles=["ROLE_ANALYST"],
            ocr_confidence=0.99,
            ingest_status="QUEUED",
            publish_date=date(2026, 2, 10),
            valid_from=date(2026, 2, 10),
            valid_to=None,
            content_uri="s3://kb-raw-docs/r5_b.md",
            content_sha256="c" * 64,
            ingested_at=now_dt,
            invalidated_at=None,
        )
        async with rt.storage.relational.transaction() as tx:
            await tx.upsert_document(doc_b)

        chk_b = ChunkRecord(
            chunk_id="chk_r5p01_orgb_01",
            doc_id=doc_b.doc_id,
            parent_chunk_id=None,
            prev_chunk_id=None,
            chunk_type="CLAUSE_BODY",
            page_no=1,
            section_path="一、人事与担保",
            raw_text="张绝密代持人在华夏公开实业股份有限公司任职，并与甲绝密空壳二号公司协作。",
            contextualized_text="[乙机构公开研报] 张绝密代持人在华夏公开实业股份有限公司任职。",
            table_coord_meta=None,
            tsv_tokens=["张绝密代持人", "华夏公开实业股份有限公司"],
            doc_category="REPORT",
            org_code="ORG_B",
            visibility_tier="PUBLIC_FULL",
            acl_roles=["ROLE_ANALYST"],
            is_active=True,
            valid_from=date(2026, 2, 10),
            valid_to=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
        )
        dis_ents, dis_facts = await disambiguate_document_candidates(
            doc=doc_b,
            verified_extractions=[
                {
                    "subj_name": "张绝密代持人",
                    "subj_type": "Person",
                    "obj_name": "华夏公开实业股份有限公司",
                    "obj_type": "Company",
                    "obj_cert_no": "91310000123456789A",
                    "rel_type": "IMPLICIT_ASSOC",
                    "chunk_id": chk_b.chunk_id,
                    "confidence": 0.95,
                    "valid_from": "2026-02-10",
                },
                {
                    "subj_name": "甲绝密空壳二号公司",
                    "subj_type": "Company",
                    "obj_name": "华夏公开实业股份有限公司",
                    "obj_type": "Company",
                    "obj_cert_no": "91310000123456789A",
                    "rel_type": "GUARANTEES",
                    "chunk_id": chk_b.chunk_id,
                    "confidence": 0.95,
                    "valid_from": "2026-02-10",
                },
            ],
            doc_entities=[],
            raw_ref_candidates=[],
            relational=rt.storage.relational,
            settings=rt.settings,
        )
        dis_eids = {e.entity_id for e in dis_ents}
        assert "ent_prov_pers_a1" not in dis_eids
        assert "ent_prov_comp_a1" not in dis_eids
        assert "ent_prov_comp_a2" not in dis_eids

        # Defense-in-depth: even if a raced MOD-1B batch passes ORG_A's provisional IDs directly,
        # commit_internal_ingestion_batch isolates them to fresh ORG_B PROVISIONAL entities!
        stale_race_ent = EntityRecord(
            entity_id="ent_prov_comp_a2",
            entity_type="Company",
            canonical_name="乙竞态同名公司",
            normalized_aliases=[],
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status="PROVISIONAL",
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=now_dt,
            updated_at=now_dt,
        )
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id=doc_b.doc_id,
                min_page_ocr=0.99,
                chunks=[chk_b],
                entities=[*dis_ents, stale_race_ent],
                facts=[
                    *dis_facts,
                    CandidateFactInput(
                        subj_entity_id="ent_prov_comp_a2",
                        obj_entity_id=pub_comp_eid,
                        rel_type="GUARANTEES",
                        external_biz_key="RACE_B",
                        source_channel="DOC_EXTRACT",
                        authority_rank=50,
                        source_chunk_ids=[chk_b.chunk_id],
                        confidence=0.9,
                        valid_from=date(2026, 2, 10),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                        source_doc_id=doc_b.doc_id,
                    ),
                ],
                mark_doc_indexed=True,
            )
        )
        await rt.sync_once()

        assert (
            rt.storage.relational.entities["ent_prov_comp_a2"].canonical_name  # type: ignore[attr-defined]
            == "甲绝密空壳二号公司"
        )
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_prov_comp_a2")].visibility_tier  # type: ignore[attr-defined]
            == "STRICT_ISOLATED"
        )
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_prov_pers_a1")].visibility_tier  # type: ignore[attr-defined]
            == "CROSS_ORG_CLUE"
        )
        for g_rec in rt.storage.relational.graph_embeddings[mid].values():  # type: ignore[attr-defined]
            if g_rec.visibility_tier == "PUBLIC_FULL":
                assert "甲暗影项目代号K9" not in g_rec.semantic_text
                assert "代持暗语P7" not in g_rec.semantic_text


@pytest.mark.asyncio
async def test_r5_p0_2_and_r5_p1_1_self_masked_marker_fids_10_sites_and_owner_lockout_prevention() -> None:
    """R5-P0-2 & R5-P1-1:
    1. 5-part empty `UNINDEXED_POL:...|` parses as `m_fids=[]` (distinct from 4-part `m_fids=None`) and downgrades to STRICT_ISOLATED.
    2. 1-hop & 2-hop MERGE(A -> B), MERGE(B -> C) where all facts of A become SELF_MASKED / TARGET_MASKED preserves `m_fids` (never coercing `[]` to `None`), loads cross-entity `m_fids` by PK across all 10 sites + reconciler, and never leaks `"甲绝密预案A77"` to ORG_B.
    3. Owning ORG_A is NOT locked out when `S`'s `m_fids` are all masked while `T`'s facts remain active, when `SUPERSEDES` (`acl_roles=[]`) edges are masked (fallback roles populated), or when a 0-fact unindexed policy stub `S` is merged into `T`.
    """
    import copy as _copy

    from kanonrag.core.codecs.ids import (
        compute_bucket_id,
        make_unindexed_policy_marker,
        parse_unindexed_policy_marker_specs,
    )
    from kanonrag.core.domain.models import CommunityRecord, DocumentRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
        TxOpCounter,
        derive_marker_spec_visibility,
    )
    from kanonrag.ingestion.mod_1a_tx_writer.governance import (
        _is_policy_entity_allowed_for_doc,
    )
    from kanonrag.ingestion.mod_1b_doc_pipeline.disambiguator import (
        _is_policy_entity_allowed,
    )

    # 1. Codec distinction: 5-part empty `m_fids=[]` vs 4-part `m_fids=None`
    m5_empty = make_unindexed_policy_marker(
        "ent_pol_a77",
        ("PUBLIC_FULL", ["ORG_A"], ["ROLE_ANALYST"]),
        migrated_fact_ids=[],
    )
    m4_static = make_unindexed_policy_marker(
        "ent_pol_a77",
        ("PUBLIC_FULL", ["ORG_A"], ["ROLE_ANALYST"]),
        migrated_fact_ids=None,
    )
    assert m5_empty.endswith("|")
    p5 = parse_unindexed_policy_marker_specs([m5_empty])
    p4 = parse_unindexed_policy_marker_specs([m4_static])
    assert p5[0][2] == []
    assert p4[0][2] is None
    assert derive_marker_spec_visibility(p5[0], []) == (
        "STRICT_ISOLATED",
        ["ORG_A"],
        ["ROLE_ANALYST"],
    )

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST,ROLE_SECRET_AUDIT"

    pub_c_md = "第一章 公开合规基准\n\n第一条 甲机构公开基准细则C。\n".encode()
    pub_c_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r5_p02_c.md", pub_c_md)
    orgb_md = "第一章 乙机构公开说明\n\n第一条 公开基准说明条款。\n".encode()
    orgb_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r5_p02_orgb.md", orgb_md)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for did, title, org_c, uri, raw_b in (
            ("doc_r5p02_c", "甲公开基准制度C", "ORG_A", pub_c_uri, pub_c_md),
            ("doc_r5p02_orgb", "乙公开说明制度", "ORG_B", orgb_uri, orgb_md),
        ):
            r_up = await client.post(
                "/v1/ingestion/documents",
                headers=_headers(org_c, roles=w_roles, idem=f"r5p02-up-{did}"),
                json={
                    "doc_id": did,
                    "doc_title": title,
                    "masked_doc_title": "公开制度",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": org_c,
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-10",
                    "valid_from": "2026-01-10",
                    "content_uri": uri,
                    "content_sha256": hashlib.sha256(raw_b).hexdigest(),
                },
            )
            assert r_up.status_code in (200, 202)
        await rt.sync_once()

        pol_c_eid = make_entity_id("PolicyDoc", doc_id="doc_r5p02_c")
        secret_a_name = "甲绝密预案A77"
        secret_a_alias = "A77绝密暗语"

        # Register TARGET_EXCLUSIVE policy relation `PRIMARY_POLICY_FOR` so MERGE(A -> B) -> MERGE(B -> C)
        # causes A's migrated edge `f_ax: (B, X)` to become SELF_MASKED on exclusive conflict with `(C, X)`
        # while retaining endpoints `(B, X)` where NEITHER endpoint is `C` (`get_facts_for_entities([C])` omits `f_ax`!)
        rt.storage.relational.ontology_rules["PRIMARY_POLICY_FOR"] = OntologySchemaRule(  # type: ignore[attr-defined]
            ontology_version="v1.0",
            rel_type="PRIMARY_POLICY_FOR",
            allowed_subj_types=["PolicyDoc"],
            allowed_obj_types=["PolicyDoc"],
            exclusivity_policy="TARGET_EXCLUSIVE",
            ppr_edge_weight=0.90,
            extract_json_schema={"type": "object", "additionalProperties": True},
            nli_hypothesis_tpl="{subj_name}为主适用制度{obj_name}。",
        )

        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p02-seed-01"),
            json={
                "batch_source": "R5_P02",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r5p02_a",
                        "entity_type": "PolicyDoc",
                        "canonical_name": secret_a_name,
                        "normalized_aliases": [secret_a_alias],
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r5p02_b",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲过渡制度B",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r5p02_d",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "外部公开上位法D",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r5p02_x",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "专享作用域主体X",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r5p02_y",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "专享作用域主体Y",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r5p02_x",
                        "obj_entity_id": "ent_r5p02_a",
                        "rel_type": "PRIMARY_POLICY_FOR",
                        "authority_rank": 80,
                        "valid_from": "2026-01-12",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_r5p02_y",
                        "obj_entity_id": pol_c_eid,
                        "rel_type": "PRIMARY_POLICY_FOR",
                        "authority_rank": 95,
                        "valid_from": "2026-01-12",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_r5p02_b",
                        "obj_entity_id": pol_c_eid,
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-01-13",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": pol_c_eid,
                        "obj_entity_id": "ent_r5p02_d",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-14",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_seed.status_code == 200
        await rt.sync_once()

        f_ab_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_r5p02_x" and f.obj_entity_id == "ent_r5p02_a"
        )
        f_cd_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == pol_c_eid and f.obj_entity_id == "ent_r5p02_d"
        )

        # Hop 1: MERGE(A -> B) -> f_ab_id migrates to (ent_r5p02_x, ent_r5p02_b)
        r_m1 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p02-mrg-ab"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r5p02_a",
                "target_entity_id": "ent_r5p02_b",
                "operator_id": "gov_a",
                "reason": "hop1_a_to_b",
            },
        )
        assert r_m1.status_code == 200

        # Hop 2: MERGE(B -> C) -> f_ab_id hits TARGET_EXCLUSIVE conflict on obj=C and becomes SELF_MASKED
        # while retaining endpoints (ent_r5p02_x, ent_r5p02_b) where NEITHER endpoint is pol_c_eid (C)!
        r_m2 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p02-mrg-bc"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r5p02_b",
                "target_entity_id": pol_c_eid,
                "operator_id": "gov_a",
                "reason": "hop2_b_to_c",
            },
        )
        assert r_m2.status_code == 200
        await rt.sync_once()

        assert rt.storage.relational.facts[f_ab_id].is_masked is True  # type: ignore[attr-defined]
        assert (
            rt.storage.relational.facts[f_ab_id].subj_entity_id,  # type: ignore[attr-defined]
            rt.storage.relational.facts[f_ab_id].obj_entity_id,  # type: ignore[attr-defined]
        ) == ("ent_r5p02_x", "ent_r5p02_b")
        assert pol_c_eid not in (
            rt.storage.relational.facts[f_ab_id].subj_entity_id,  # type: ignore[attr-defined]
            rt.storage.relational.facts[f_ab_id].obj_entity_id,  # type: ignore[attr-defined]
        )

        c_ent = rt.storage.relational.entities[pol_c_eid]  # type: ignore[attr-defined]
        c_specs = {
            meid: (mtr, mfids)
            for meid, mtr, mfids in parse_unindexed_policy_marker_specs(c_ent.normalized_aliases)
        }
        assert c_specs["ent_r5p02_a"][1] == [f_ab_id]

        # Site 5: vector_consumer Table 8 ENTITY & FACT rows
        g_c_ent = rt.storage.relational.graph_embeddings[mid][("ENTITY", pol_c_eid)]  # type: ignore[attr-defined]
        assert g_c_ent.visibility_tier == "STRICT_ISOLATED"
        assert g_c_ent.owner_org_codes == ["ORG_A"]
        g_fcd = rt.storage.relational.graph_embeddings[mid][("FACT", f_cd_id)]  # type: ignore[attr-defined]
        assert g_fcd.visibility_tier == "STRICT_ISOLATED"

        # Site 1, 2, 3: ORG_B is completely blocked across subgraph:traverse & entities:resolve (zero leak!)
        rb_trav = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pol_c_eid, "ent_r5p02_d"], "max_hops": 1},
        )
        assert rb_trav.status_code == 200
        assert secret_a_name not in rb_trav.text
        assert secret_a_alias not in rb_trav.text
        assert all(n["entity_id"] != pol_c_eid for n in rb_trav.json()["nodes"])

        rb_res = await client.post(
            "/v1/query/entities:resolve",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={
                "items": [
                    {"mention_key": "m1", "name": secret_a_name},
                    {"mention_key": "m2", "name": "甲公开基准制度C"},
                ]
            },
        )
        assert rb_res.status_code == 200
        assert secret_a_name not in rb_res.text

        # Also directly exercise MOD-3A planner.resolve_entities with entity_type="PolicyDoc" (Site 2!)
        ctx_b_res = ReadRequestContext(
            trace_id="trc_r5p02_b_res",
            endpoint="/v1/query/entities:resolve",
            caller_id="orgb_user",
            org_code="ORG_B",
            access_roles=["ROLE_ANALYST"],
            recv_epoch_ms=1000,
            deadline_epoch_ms=int(time.time() * 1000) + 30000,
        )
        b_pol_res = await rt.retrieval.mod_3a.resolve_entities_direct(
            ctx_b_res,
            [
                {"mention_key": "m_sec", "entity_type": "PolicyDoc", "name": secret_a_name},
                {"mention_key": "m_c", "entity_type": "PolicyDoc", "name": "甲公开基准制度C"},
            ],
        )
        assert all(item["canonical_entity"] is None for item in b_pol_res)

        ctx_a_res = ReadRequestContext(
            trace_id="trc_r5p02_a_res",
            endpoint="/v1/query/entities:resolve",
            caller_id="orga_user",
            org_code="ORG_A",
            access_roles=["ROLE_ANALYST"],
            recv_epoch_ms=1000,
            deadline_epoch_ms=int(time.time() * 1000) + 30000,
        )
        a_pol_res = await rt.retrieval.mod_3a.resolve_entities_direct(
            ctx_a_res,
            [{"mention_key": "m_c", "entity_type": "PolicyDoc", "name": "甲公开基准制度C"}],
        )
        assert a_pol_res[0]["canonical_entity"]["entity_id"] == pol_c_eid

        # R5-P1-1: Owning ORG_A (ROLE_ANALYST) is NOT locked out of pol_c_eid or its active edge f_cd_id!
        ra_trav = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [pol_c_eid], "max_hops": 1},
        )
        assert ra_trav.status_code == 200
        ra_node_ids = {n["entity_id"] for n in ra_trav.json()["nodes"]}
        ra_edge_ids = {e["fact_id"] for e in ra_trav.json()["verified_edges"]}
        assert pol_c_eid in ra_node_ids
        assert f_cd_id in ra_edge_ids

        # Site 4: ChannelBLexicalRecall (both L2 community_label and L1 parent_community_label)
        orgb_chk_id = next(
            c.chunk_id
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_r5p02_orgb"
        )
        rt.storage.relational.communities["comm_r5_l1"] = CommunityRecord(  # type: ignore[attr-defined]
            community_id="comm_r5_l1",
            parent_community_id=None,
            community_level=1,
            doc_category="POLICY",
            community_label=f"POLICY | {secret_a_name} | 总则",
            keyword_tags=["公开基准说明条款"],
            core_entity_ids=[pol_c_eid],
            relation_stats={"REFERS_TO": 1},
            member_chunk_ids=[orgb_chk_id],
            rep_chunk_ids=[orgb_chk_id],
            member_count=1,
            is_active=True,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            updated_at=datetime.now(UTC),
        )
        rt.storage.relational.communities["comm_r5_l2"] = CommunityRecord(  # type: ignore[attr-defined]
            community_id="comm_r5_l2",
            parent_community_id="comm_r5_l1",
            community_level=2,
            doc_category="POLICY",
            community_label=f"POLICY | {secret_a_name} / {secret_a_alias} | 第一条",
            keyword_tags=["公开基准说明条款"],
            core_entity_ids=[pol_c_eid],
            relation_stats={"REFERS_TO": 1},
            member_chunk_ids=[orgb_chk_id],
            rep_chunk_ids=[orgb_chk_id],
            member_count=1,
            is_active=True,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            updated_at=datetime.now(UTC),
        )
        rb_hyb = await client.post(
            "/v1/query/documents:hybrid",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"query": "公开基准说明条款", "include_topic_communities": True},
        )
        assert rb_hyb.status_code == 200
        assert secret_a_name not in rb_hyb.text
        assert secret_a_alias not in rb_hyb.text

        # Site 9 & Site 10: disambiguator._is_policy_entity_allowed & governance._is_policy_entity_allowed_for_doc
        doc_orgb_rec = rt.storage.relational.documents["doc_r5p02_orgb"]  # type: ignore[attr-defined]
        doc_orga_rec = rt.storage.relational.documents["doc_r5p02_c"]  # type: ignore[attr-defined]
        assert await _is_policy_entity_allowed(rt.storage.relational, c_ent, doc_orgb_rec) is False
        assert await _is_policy_entity_allowed(rt.storage.relational, c_ent, doc_orga_rec) is True
        async with rt.storage.relational.transaction() as tx:
            assert (
                await _is_policy_entity_allowed_for_doc(tx, c_ent, None, caller_org="ORG_B")
                is False
            )
            assert (
                await _is_policy_entity_allowed_for_doc(tx, c_ent, None, caller_org="ORG_A")
                is True
            )

        # Reconciler + Site 6 (model_switcher) + Site 8 (InMemory iter_snapshot_batches_for_backfill)
        rt.storage.relational.graph_embeddings[mid].pop(("ENTITY", pol_c_eid))  # type: ignore[attr-defined]
        await rt.reconciler.reconcile_single_bucket("VEC_ENTITY", compute_bucket_id(pol_c_eid))
        await rt.sync_once()
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", pol_c_eid)].visibility_tier  # type: ignore[attr-defined]
            == "STRICT_ISOLATED"
        )

        await rt.model_switcher.switch_to_model("kanon-embed-r5-p02")
        mid = "kanon-embed-r5-p02"
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", pol_c_eid)].visibility_tier  # type: ignore[attr-defined]
            == "STRICT_ISOLATED"
        )

        # Site 7: PostgresRelationalStore.iter_snapshot_batches_for_backfill loads cross-entity m_fids by PK
        class _SnapConn:
            @asynccontextmanager
            async def transaction(self, **kwargs: Any):
                yield

            async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
                return {"timeline_id": 1, "lsn": "0/5"}

            async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
                if "FROM kb_entities" in sql and "entity_id > $1" in sql:
                    if str(args[0]) == "":
                        return [
                            {
                                "entity_id": c_ent.entity_id,
                                "entity_type": c_ent.entity_type,
                                "canonical_name": c_ent.canonical_name,
                                "normalized_aliases": list(c_ent.normalized_aliases),
                                "cert_no_hmac": None,
                                "cert_no_cipher": None,
                                "cert_no_masked": None,
                                "risk_status": c_ent.risk_status,
                                "entity_status": c_ent.entity_status,
                                "merged_into_id": None,
                                "ver_tli": 1,
                                "ver_lsn": "0/5",
                                "ver_seq": 1,
                                "created_at": c_ent.created_at,
                                "updated_at": c_ent.updated_at,
                            }
                        ]
                    return []
                if "FROM kb_entities" in sql and "WHERE entity_id = ANY" in sql:
                    out_e = []
                    for req_id in args[0]:
                        er = rt.storage.relational.entities.get(req_id)  # type: ignore[attr-defined]
                        if er:
                            out_e.append(
                                {
                                    "entity_id": er.entity_id,
                                    "entity_type": er.entity_type,
                                    "canonical_name": er.canonical_name,
                                    "normalized_aliases": list(er.normalized_aliases),
                                    "cert_no_hmac": None,
                                    "cert_no_cipher": None,
                                    "cert_no_masked": None,
                                    "risk_status": er.risk_status,
                                    "entity_status": er.entity_status,
                                    "merged_into_id": er.merged_into_id,
                                    "ver_tli": 1,
                                    "ver_lsn": "0/5",
                                    "ver_seq": 1,
                                    "created_at": er.created_at,
                                    "updated_at": er.updated_at,
                                }
                            )
                    return out_e
                if "FROM kb_documents" in sql:
                    out_d = []
                    for req_did in args[0]:
                        dr: DocumentRecord | None = rt.storage.relational.documents.get(req_did)  # type: ignore[attr-defined]
                        if dr:
                            out_d.append(
                                {
                                    "doc_id": dr.doc_id,
                                    "doc_title": dr.doc_title,
                                    "masked_doc_title": dr.masked_doc_title,
                                    "doc_no": dr.doc_no,
                                    "doc_category": dr.doc_category,
                                    "provenance_type": dr.provenance_type,
                                    "visibility_tier": dr.visibility_tier,
                                    "org_code": dr.org_code,
                                    "acl_roles": list(dr.acl_roles),
                                    "ocr_confidence": dr.ocr_confidence,
                                    "ingest_status": dr.ingest_status,
                                    "publish_date": dr.publish_date,
                                    "valid_from": dr.valid_from,
                                    "valid_to": dr.valid_to,
                                    "content_uri": dr.content_uri,
                                    "content_sha256": dr.content_sha256,
                                    "ingested_at": dr.ingested_at,
                                    "invalidated_at": dr.invalidated_at,
                                }
                            )
                    return out_d
                if "FROM kb_canonical_facts" in sql:
                    def _f_dict(fr: Any) -> dict[str, Any]:
                        return {
                            "fact_id": fr.fact_id,
                            "subj_entity_id": fr.subj_entity_id,
                            "obj_entity_id": fr.obj_entity_id,
                            "rel_type": fr.rel_type,
                            "rel_sub_type": fr.rel_sub_type,
                            "external_biz_key": fr.external_biz_key,
                            "exclusivity_mode": fr.exclusivity_mode,
                            "rel_props": _copy.deepcopy(fr.rel_props),
                            "source_channel": fr.source_channel,
                            "authority_rank": fr.authority_rank,
                            "source_chunk_ids": list(fr.source_chunk_ids),
                            "verbatim_quote": fr.verbatim_quote,
                            "table_cell_ref": _copy.deepcopy(fr.table_cell_ref),
                            "confidence": fr.confidence,
                            "report_publish_date": fr.report_publish_date,
                            "valid_from": fr.valid_from,
                            "valid_to": fr.valid_to,
                            "is_masked": fr.is_masked,
                            "effective_visibility_tier": fr.effective_visibility_tier,
                            "owner_org_codes": list(fr.owner_org_codes),
                            "effective_acl_roles": list(fr.effective_acl_roles),
                            "ver_tli": 1,
                            "ver_lsn": "0/5",
                            "ver_seq": 1,
                            "ingested_at": fr.ingested_at,
                            "invalidated_at": fr.invalidated_at,
                            "base_visibility_tier": fr.base_visibility_tier,
                            "base_owner_org_codes": list(fr.base_owner_org_codes),
                            "base_acl_roles": list(fr.base_acl_roles),
                            "has_structured_support": fr.has_structured_support,
                            "chunk_evidence_map": _copy.deepcopy(fr.chunk_evidence_map),
                        }

                    if "fact_id > $1" in sql:
                        if str(args[0]) == "":
                            return [_f_dict(rt.storage.relational.facts[f_cd_id])]  # type: ignore[attr-defined]
                        return []
                    if "WHERE fact_id = ANY" in sql:
                        return [
                            _f_dict(rt.storage.relational.facts[fid])  # type: ignore[attr-defined]
                            for fid in args[0]
                            if fid in rt.storage.relational.facts  # type: ignore[attr-defined]
                        ]
                    if "WHERE subj_entity_id = ANY" in sql:
                        e_set = set(args[0])
                        return [
                            _f_dict(fr)
                            for fr in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
                            if fr.subj_entity_id in e_set or fr.obj_entity_id in e_set
                        ]
                return []

        class _SnapPool:
            @asynccontextmanager
            async def acquire(self):
                yield _SnapConn()

        pg_snap_store = PostgresRelationalStore(_SnapPool())  # type: ignore[arg-type]
        snap_batches = [
            b async for b in pg_snap_store.iter_snapshot_batches_for_backfill(page_size=10)
        ]
        ent_aux = next(aux for kind, _, _, aux in snap_batches if kind == "ENTITY")
        fact_aux = next(aux for kind, _, _, aux in snap_batches if kind == "FACT")
        assert f_ab_id in {f.fact_id for f in ent_aux["facts_by_ent"][pol_c_eid]}
        assert f_ab_id in {f.fact_id for f in fact_aux["facts_by_ent"][pol_c_eid]}

        # R5-P1-1: SUPERSEDES edge (`acl_roles=[]`) masked -> fallback roles prevent ORG_A lockout!
        old_sup_md = "第一章 旧版公开制度\n\n第一条 旧版内容。\n".encode()
        old_sup_uri = await rt.storage.objects.put_object(
            "kb-raw-docs", "raw/r5_p11_sup_old.md", old_sup_md
        )
        new_sup_md = "第一章 新版公开制度\n\n第一条 新版内容。\n".encode()
        new_sup_uri = await rt.storage.objects.put_object(
            "kb-raw-docs", "raw/r5_p11_sup_new.md", new_sup_md
        )
        for did, title, uri, raw_b in (
            ("doc_r5p11_sup_old", "甲旧版公开制度", old_sup_uri, old_sup_md),
            ("doc_r5p11_sup_new", "甲新版公开制度", new_sup_uri, new_sup_md),
        ):
            r_sd = await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", roles=w_roles, idem=f"r5p11-up-{did}"),
                json={
                    "doc_id": did,
                    "doc_title": title,
                    "masked_doc_title": "公开制度",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_A",
                    "acl_roles": [],
                    "publish_date": "2026-01-10",
                    "valid_from": "2026-01-10",
                    "content_uri": uri,
                    "content_sha256": hashlib.sha256(raw_b).hexdigest(),
                },
            )
            assert r_sd.status_code in (200, 202)
        await rt.sync_once()

        # Also create an unindexed policy S_sup whose ONLY fact is a PUBLIC_FULL edge with effective_acl_roles=[],
        # merge S_sup into doc_r5p11_sup_new (which also has an active PUBLIC_FULL edge), and mask S_sup's edge!
        sup_new_eid = make_entity_id("PolicyDoc", doc_id="doc_r5p11_sup_new")
        r_sup = await client.post(
            "/v1/governance/versions:supersede",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p11-sup-01"),
            json={
                "old_doc_id": "doc_r5p11_sup_old",
                "new_doc_id": "doc_r5p11_sup_new",
                "effective_end_date": "2026-02-01",
                "operator_id": "gov_a",
                "reason": "supersede_with_empty_roles",
            },
        )
        assert r_sup.status_code == 200
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p11-ssup-seed"),
            json={
                "batch_source": "R5_P11",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r5p11_ssup",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲无角色补充预案",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_id": "ent_r5p11_zero_stub",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲零事实空壳制度存根",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r5p11_ssup",
                        "obj_entity_id": "ent_r5p02_d",
                        "rel_type": "SUPERSEDES",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": [],
                    }
                ],
            },
        )
        f_ssup_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_r5p11_ssup"
        )
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r5p11-mrg-ssup"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r5p11_ssup",
                    "target_entity_id": sup_new_eid,
                    "operator_id": "gov_a",
                    "reason": "merge_empty_role_pol",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=w_roles, idem="r5p11-mask-ssup"),
                json={
                    "fact_ids": [f_ssup_id],
                    "is_masked": True,
                    "operator_id": "gov_a",
                    "reason": "mask_empty_role_edge",
                },
            )
        ).status_code == 200
        await rt.sync_once()

        g_sup_new = rt.storage.relational.graph_embeddings[mid][("ENTITY", sup_new_eid)]  # type: ignore[attr-defined]
        assert g_sup_new.visibility_tier == "STRICT_ISOLATED"
        assert "ROLE_ANALYST" in g_sup_new.acl_roles

        ra_sup_trav = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [sup_new_eid], "max_hops": 1},
        )
        assert sup_new_eid in {n["entity_id"] for n in ra_sup_trav.json()["nodes"]}
        rb_sup_trav = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [sup_new_eid], "max_hops": 1},
        )
        assert rb_sup_trav.json()["nodes"] == []

        # R5-P1-1: Merging a completely 0-fact unindexed policy stub `ent_r5p11_zero_stub` into `ent_r5p02_d`
        # (which has active PUBLIC_FULL facts!) blocks cross-org ORG_B (403) and for owning ORG_A does NOT
        # stamp a restrictive STRICT_ISOLATED acl_roles=[] marker!
        r_mrg_zero_orgb = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_B", roles=w_roles, idem="r5p11-mrg-zero-orgb"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r5p11_zero_stub",
                "target_entity_id": "ent_r5p02_d",
                "operator_id": "gov_b",
                "reason": "cross_org_hijack_zero_fact_stub",
            },
        )
        assert r_mrg_zero_orgb.status_code == 403
        r_mrg_zero = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p11-mrg-zero"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r5p11_zero_stub",
                "target_entity_id": "ent_r5p02_d",
                "operator_id": "gov_a",
                "reason": "merge_zero_fact_stub",
            },
        )
        assert r_mrg_zero.status_code == 200
        await rt.sync_once()

        d_after = rt.storage.relational.entities["ent_r5p02_d"]  # type: ignore[attr-defined]
        assert not any(
            al.startswith("UNINDEXED_POL:ent_r5p11_zero_stub")
            for al in d_after.normalized_aliases
        )
        # Seed a separate PUBLIC_FULL edge on ent_r5p02_d to verify ORG_A & ORG_B can still traverse ent_r5p02_d
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p11-d-pub-edge"),
            json={
                "batch_source": "R5_P11",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r5p11_d_peer",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "公开配套条例E",
                        "entity_status": "VERIFIED",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r5p02_d",
                        "obj_entity_id": "ent_r5p11_d_peer",
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-02-02",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        await rt.sync_once()
        ra_d_trav = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A", roles="ROLE_ANALYST"),
            json={"start_entity_ids": ["ent_r5p02_d"], "max_hops": 1},
        )
        assert "ent_r5p02_d" in {n["entity_id"] for n in ra_d_trav.json()["nodes"]}
        assert TxOpCounter is not None


@pytest.mark.asyncio
async def test_r5_p1_2_masked_fact_bitemporal_low_rank_block_closure_preservation_and_exclusive_s0() -> None:
    """R5-P1-2:
    1. Branch A (`r_new < r_old`) blocks low-rank DOC_EXTRACT co-evidencing/upgrade on masked facts (zero pre-mask retro-leak in snapshot:history).
    2. Branch A (`r_new >= r_old` closure `valid_to is not None`) keeps `is_masked=True` and preserves original `invalidated_at = t_mask` (zero resurrection at `t_mid`).
    3. Branch B Exclusive `S-0` (both same-PK `n_fid` and post-merge `fact_id != n_fid`) blocks `r_new < r_masked` unmask/downgrade, preserves `is_masked=True` & `invalidated_at = t_mask` on `r_new >= r_masked` closure, and starts a clean lifecycle at `ingested_at = tx_now` on open-ended `r_new >= r_masked` reactivation.
    """
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST,ROLE_SECRET_AUDIT"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Seed verified companies & persons
        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p12-seed-01"),
            json={
                "batch_source": "R5_P12",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_type": "Company",
                        "canonical_name": "甲核心控股集团",
                        "cert_no": "91310000111111111A",
                    },
                    {
                        "entity_type": "Company",
                        "canonical_name": "乙担保合作企业",
                        "cert_no": "91310000222222222B",
                    },
                    {
                        "entity_id": "ent_r5p12_pers_pre",
                        "entity_type": "Person",
                        "canonical_name": "王旧码法人",
                    },
                    {
                        "entity_type": "Person",
                        "canonical_name": "王法定代表人",
                        "cert_no": "11010119850101123X",
                    },
                ],
                "facts": [
                    {
                        "subj_cert_no": "91310000111111111A",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "91310000222222222B",
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G_SEC_01",
                        "rel_props": {"amount_wanyuan": 5000},
                        "verbatim_quote": "甲绝密担保底稿原文5000万",
                        "authority_rank": 90,
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_r5p12_pers_pre",
                        "obj_cert_no": "91310000111111111A",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "verbatim_quote": "甲绝密法人任命底稿",
                        "authority_rank": 100,
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_seed.status_code == 200
        await rt.sync_once()

        comp_a = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "甲核心控股集团"
        )
        comp_b = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "乙担保合作企业"
        )
        pers_ver = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "王法定代表人"
        )
        f_guar_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.rel_type == "GUARANTEES" and f.external_biz_key == "G_SEC_01"
        )
        f_lrep_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.rel_type == "LEGAL_REP_OF"
        )

        # Merge ent_r5p12_pers_pre -> pers_ver so f_lrep_id has post-merge endpoints (pers_ver, comp_a)
        # while retaining its pre-merge PK `f_lrep_id != make_fact_id(pers_ver, ...)`!
        r_mrg_p = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p12-mrg-pers"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r5p12_pers_pre",
                "target_entity_id": pers_ver,
                "operator_id": "gov_a",
                "reason": "merge_pre_person",
            },
        )
        assert r_mrg_p.status_code == 200

        await asyncio.sleep(0.02)
        t_pre = datetime.now(UTC)
        await asyncio.sleep(0.02)

        # Mask both f_guar_id (Branch A) and f_lrep_id (Branch B post-merge exclusive) at t_mask
        r_mask = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p12-mask-both"),
            json={
                "fact_ids": [f_guar_id, f_lrep_id],
                "is_masked": True,
                "operator_id": "gov_a",
                "reason": "mask_at_t1",
            },
        )
        assert r_mask.status_code == 200
        t_mask_guar = rt.storage.relational.facts[f_guar_id].invalidated_at  # type: ignore[attr-defined]
        t_mask_lrep = rt.storage.relational.facts[f_lrep_id].invalidated_at  # type: ignore[attr-defined]
        assert t_mask_guar is not None and t_mask_lrep is not None

        await asyncio.sleep(0.02)
        t_mid = datetime.now(UTC)
        await asyncio.sleep(0.02)

        # Seed a PUBLIC_FULL active chunk in ORG_B to attempt low-rank DOC_EXTRACT co-evidence/unmask
        now_b = datetime.now(UTC)
        async with rt.storage.relational.transaction() as tx:
            from kanonrag.core.domain.models import DocumentRecord

            await tx.upsert_document(
                DocumentRecord(
                    doc_id="doc_r5p12_orgb_pub",
                    doc_title="乙公开摘录",
                    masked_doc_title="公开摘录",
                    doc_no=None,
                    doc_category="REPORT",
                    provenance_type="REPORT_ORIGINAL",
                    visibility_tier="PUBLIC_FULL",
                    org_code="ORG_B",
                    acl_roles=["ROLE_ANALYST"],
                    ocr_confidence=1.0,
                    ingest_status="INDEXED",
                    publish_date=date(2026, 2, 1),
                    valid_from=date(2026, 2, 1),
                    valid_to=None,
                    content_uri="s3://kb-raw-docs/r5p12_b.md",
                    content_sha256="d" * 64,
                    ingested_at=now_b,
                    invalidated_at=None,
                )
            )
            chk_b_pub = ChunkRecord(
                chunk_id="chk_r5p12_orgb_pub",
                doc_id="doc_r5p12_orgb_pub",
                parent_chunk_id=None,
                prev_chunk_id=None,
                chunk_type="CLAUSE_BODY",
                page_no=1,
                section_path="一",
                raw_text="公开传闻摘录",
                contextualized_text="公开传闻摘录",
                table_coord_meta=None,
                tsv_tokens=["公开传闻"],
                doc_category="REPORT",
                org_code="ORG_B",
                visibility_tier="PUBLIC_FULL",
                acl_roles=["ROLE_ANALYST"],
                is_active=True,
                valid_from=date(2026, 2, 1),
                valid_to=None,
                ver_tli=1,
                ver_lsn="0/1",
                ver_seq=1,
            )
            await tx.upsert_chunk(chk_b_pub)

        # 1 & 3a: ORG_B submits lower-rank (50 < 90 and 50 < 100) PUBLIC_FULL DOC_EXTRACT
        # (and STRUCTURED_SYNC) on BOTH masked facts!
        from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
        from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

        reviews_before_doc = len(rt.storage.relational.reviews)  # type: ignore[attr-defined]
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_r5p12_orgb_pub",
                min_page_ocr=1.0,
                chunks=[chk_b_pub],
                entities=[],
                facts=[
                    CandidateFactInput(
                        subj_entity_id=comp_a,
                        obj_entity_id=comp_b,
                        rel_type="GUARANTEES",
                        external_biz_key="G_SEC_01",
                        rel_props={"amount_wanyuan": 5000},
                        source_channel="DOC_EXTRACT",
                        authority_rank=50,
                        source_chunk_ids=["chk_r5p12_orgb_pub"],
                        verbatim_quote="乙公开传闻摘录",
                        confidence=0.90,
                        valid_from=date(2026, 1, 1),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                        source_doc_id="doc_r5p12_orgb_pub",
                    ),
                    CandidateFactInput(
                        subj_entity_id=pers_ver,
                        obj_entity_id=comp_a,
                        rel_type="LEGAL_REP_OF",
                        source_channel="DOC_EXTRACT",
                        authority_rank=50,
                        source_chunk_ids=["chk_r5p12_orgb_pub"],
                        verbatim_quote="乙公开法人传闻",
                        confidence=0.90,
                        valid_from=date(2026, 1, 1),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                        source_doc_id="doc_r5p12_orgb_pub",
                    ),
                ],
                mark_doc_indexed=True,
            )
        )
        assert len(rt.storage.relational.reviews) == reviews_before_doc + 2  # type: ignore[attr-defined]

        r_low = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r5p12-low-rank-attack"),
            json={
                "batch_source": "R5_P12_LOW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 50,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": comp_a,
                        "obj_entity_id": comp_b,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G_SEC_01",
                        "rel_props": {"amount_wanyuan": 5000},
                        "authority_rank": 50,
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": pers_ver,
                        "obj_entity_id": comp_a,
                        "rel_type": "LEGAL_REP_OF",
                        "authority_rank": 50,
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_low.status_code == 200
        assert r_low.json()["suppressed_to_review_count"] == 2
        assert r_low.json()["upserted_fact_count"] == 0

        fg_after_low = rt.storage.relational.facts[f_guar_id]  # type: ignore[attr-defined]
        fl_after_low = rt.storage.relational.facts[f_lrep_id]  # type: ignore[attr-defined]
        assert fg_after_low.is_masked is True
        assert fg_after_low.effective_visibility_tier == "STRICT_ISOLATED"
        assert fg_after_low.invalidated_at == t_mask_guar
        assert fl_after_low.is_masked is True
        assert fl_after_low.authority_rank == 100
        assert fl_after_low.effective_visibility_tier == "STRICT_ISOLATED"
        assert fl_after_low.invalidated_at == t_mask_lrep

        # Zero retro-leak to ORG_B at t_pre (< t_mask)!
        rb_hist_pre = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={
                "entity_ids": [comp_a],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_pre.isoformat(),
            },
        )
        assert rb_hist_pre.status_code == 200
        assert rb_hist_pre.json()["verified_facts"] == []
        assert rb_hist_pre.json()["cross_org_clues"] == []
        assert "甲绝密担保底稿原文5000万" not in rb_hist_pre.text
        assert "甲绝密法人任命底稿" not in rb_hist_pre.text

        # 2 & 3b: Higher/equal-rank closure (`valid_to` set) at t3 > t_mid > t_mask keeps `is_masked=True`
        # and preserves original `invalidated_at = t_mask` (zero resurrection at `t_mid`!)
        r_close = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p12-high-close"),
            json={
                "batch_source": "R5_P12_CLOSE",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": comp_a,
                        "obj_entity_id": comp_b,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G_SEC_01",
                        "rel_props": {"amount_wanyuan": 5000},
                        "authority_rank": 95,
                        "valid_from": "2026-01-01",
                        "valid_to": "2026-06-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": pers_ver,
                        "obj_entity_id": comp_a,
                        "rel_type": "LEGAL_REP_OF",
                        "authority_rank": 100,
                        "valid_from": "2026-01-01",
                        "valid_to": "2026-06-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_close.status_code == 200
        assert rt.storage.relational.facts[f_guar_id].is_masked is True  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_guar_id].invalidated_at == t_mask_guar  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_lrep_id].is_masked is True  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[f_lrep_id].invalidated_at == t_mask_lrep  # type: ignore[attr-defined]

        ra_hist_mid = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_A", roles=w_roles),
            json={
                "entity_ids": [comp_a],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_mid.isoformat(),
            },
        )
        assert ra_hist_mid.status_code == 200
        assert ra_hist_mid.json()["verified_facts"] == []
        assert ra_hist_mid.json()["cross_org_clues"] == []

        # 3c: Open-ended reactivation with `r_new >= r_masked` at t4 > t_mid advances `ingested_at = tx_now`
        # without resurrecting at `t_mid` or retro-leaking `[t0, t_mask)`!
        await asyncio.sleep(0.02)
        t_before_react = datetime.now(UTC)
        r_react = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r5p12-high-react"),
            json={
                "batch_source": "R5_P12_REACT",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": pers_ver,
                        "obj_entity_id": comp_a,
                        "rel_type": "LEGAL_REP_OF",
                        "verbatim_quote": "公开重新公告法人任命",
                        "authority_rank": 100,
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_react.status_code == 200
        fl_react = rt.storage.relational.facts[f_lrep_id]  # type: ignore[attr-defined]
        assert fl_react.is_masked is False
        assert fl_react.ingested_at >= t_before_react
        assert fl_react.verbatim_quote == "公开重新公告法人任命"

        # Still empty at t_pre (for ORG_B) and at t_mid (for both ORG_A & ORG_B)!
        rb_hist_pre_after = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={
                "entity_ids": [comp_a],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_pre.isoformat(),
            },
        )
        assert rb_hist_pre_after.json()["verified_facts"] == []
        assert rb_hist_pre_after.json()["cross_org_clues"] == []
        ra_hist_mid_after = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_A", roles=w_roles),
            json={
                "entity_ids": [comp_a],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_mid.isoformat(),
            },
        )
        assert ra_hist_mid_after.json()["verified_facts"] == []
        assert ra_hist_mid_after.json()["cross_org_clues"] == []


@pytest.mark.asyncio
async def test_r5_p1_3_postgres_outbox_lsn_monotonic_on_rejected_review_and_no_rewind() -> None:
    """R5-P1-3:
    1. In `cdc_mode="outbox"`, `reviews:decide(REJECTED)` allocates a monotonic SCN via `nextval('seq_kb_outbox_scn')` (`SCN=501` after `SCN=500`), never rewinding `commit_lsn` or `current_flush_lsn_hex()` to `SCN=1`.
    2. `_record_flush_lsn` (and `refresh_lsn_watermarks` probing `MAX(commit_scn)=500`) on both `PostgresRelationalStore` and `InMemoryRelationalStore` strictly enforces `compare_lsn_hex > 0` so `_last_flush_lsn_hex` and `_lsn_history` never rewind backwards.
    """
    import json as _json

    from kanonrag.core.codecs.lsn import compare_lsn_hex, decode_lsn_hex, int_to_pg_lsn
    from kanonrag.ingestion.mod_1a_tx_writer.service import Mod1ATransactionService

    class _OutboxRejectConn:
        def __init__(self) -> None:
            self.scn_seq = 500
            self.max_outbox_scn = 500
            self.review_status = "PENDING"
            self.nextval_calls = 0

        @asynccontextmanager
        async def transaction(self, **kwargs: Any):
            yield

        async def execute(self, sql: str, *args: Any) -> str:
            if "UPDATE kb_extract_review_queue SET status" in sql:
                self.review_status = str(args[1])
            return "OK"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if "FROM kb_ontology_schemas" in sql:
                return [
                    {
                        "ontology_version": "v1.0",
                        "rel_type": "GUARANTEES",
                        "allowed_subj_types": ["Company"],
                        "allowed_obj_types": ["Company"],
                        "exclusivity_policy": "NONE",
                        "ppr_edge_weight": 1.0,
                        "extract_json_schema": {"type": "object", "additionalProperties": True},
                        "nli_hypothesis_tpl": "{subj_name}担保{obj_name}。",
                        "is_active": True,
                    }
                ]
            return []

        async def fetchval(self, sql: str, *args: Any) -> Any:
            if "MAX(commit_scn)" in sql or "MAX(last_scn)" in sql:
                return self.max_outbox_scn
            return 0

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            if "nextval('seq_kb_outbox_scn')" in sql:
                self.scn_seq += 1
                self.nextval_calls += 1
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
            if "FROM kb_extract_review_queue WHERE review_id" in sql:
                return {
                    "review_id": 77,
                    "doc_id": None,
                    "chunk_id": None,
                    "candidate_json": _json.dumps(
                        {
                            "subj_name": "甲测试企业",
                            "subj_type": "Company",
                            "obj_name": "乙测试企业",
                            "obj_type": "Company",
                            "rel_type": "GUARANTEES",
                            "valid_from": "2026-02-01",
                            "owner_org_codes": ["ORG_A"],
                        }
                    ),
                    "nli_score": 0.72,
                    "trigger_reason": "NLI_GRAY_ZONE",
                    "status": self.review_status,
                    "created_at": datetime.now(UTC),
                }
            return None

    class _OutboxRejectPool:
        def __init__(self, c: _OutboxRejectConn) -> None:
            self._c = c

        @asynccontextmanager
        async def acquire(self):
            yield self._c

    conn = _OutboxRejectConn()
    pool = _OutboxRejectPool(conn)
    cfg = KanonSettings(
        runtime_mode="production",
        cdc_capture_mode="outbox",
        kms_cert_hmac_key_hex="aa" * 32,
        kms_cert_aes_key_hex="bb" * 32,
        governance_override_secret="prod-custom-gov-secret-r5",
    )
    pg_store = PostgresRelationalStore(pool, cdc_mode="outbox")  # type: ignore[arg-type]
    mem_bundle = create_standalone_storage_bundle()
    mod_1a = Mod1ATransactionService(cfg, pg_store, mem_bundle.cache, mem_bundle.bus)

    # Seed store flush watermark at SCN = 500
    lsn_500 = encode_lsn_hex(1, int_to_pg_lsn(500), 0xFFFFF)
    pg_store._record_flush_lsn(1000, lsn_500)
    assert decode_lsn_hex(pg_store.current_flush_lsn_hex()).ver_lsn_int == 500

    rej_payload = {
        "review_id": 77,
        "decision": "REJECTED",
        "reviewer_id": "gov_a",
        "review_note": "reject_noise",
    }
    rej_sha = compute_request_sha256(rej_payload)
    ctx_rej = WriteRequestContext(
        trace_id="trc_r5_p13_rej",
        endpoint="/v1/governance/reviews:decide",
        caller_id="gov_a",
        org_code="ORG_A",
        access_roles=["ROLE_KG_GOVERNOR"],
        idempotency_key="idem-r5-p13-rej-01",
        request_sha256=rej_sha,
        recv_epoch_ms=2000,
        deadline_epoch_ms=9999999999999,
    )
    code, resp = await mod_1a.decide_review_ticket(ctx_rej, rej_payload)
    assert code == 200
    assert resp["status"] == "REJECTED"
    assert conn.review_status == "REJECTED"
    assert conn.nextval_calls == 1
    assert decode_lsn_hex(resp["commit_lsn"]).ver_lsn_int == 501
    flush_501 = pg_store.current_flush_lsn_hex()
    assert decode_lsn_hex(flush_501).ver_lsn_int == 501
    assert compare_lsn_hex(flush_501, lsn_500) > 0

    # Refreshing watermarks when kb_outbox_events MAX(commit_scn) is still 500 (or feeding SCN=1)
    # must NEVER rewind _last_flush_lsn_hex or _lsn_history!
    await pg_store.refresh_lsn_watermarks(min_interval_ms=0)
    assert pg_store.current_flush_lsn_hex() == flush_501
    lsn_scn1 = encode_lsn_hex(1, "0/1", 1)
    pg_store._record_flush_lsn(9999, lsn_scn1)
    assert pg_store.current_flush_lsn_hex() == flush_501

    mem_rel = mem_bundle.relational
    mem_rel._record_flush_lsn(1000, flush_501)  # type: ignore[attr-defined]
    mem_rel._record_flush_lsn(2000, lsn_scn1)  # type: ignore[attr-defined]
    assert mem_rel.current_flush_lsn_hex() == flush_501


@pytest.mark.asyncio
async def test_r5_reviewer_adversarial_stub_dos_prefix_collision_custom_roles_coev_mask_tombstone_and_outbox_json() -> None:
    """R5 Reviewer Adversarial Suite covering 12 post-attempt defects & edge cases:
    1. 0-fact PolicyDoc stub later gaining PUBLIC_FULL facts & merging into ORG_B's PUBLIC_FULL PolicyDoc never locks ORG_B out of its own PolicyDoc.
    2. Exact `OWNER_ORG:` delimiter blocks `ORG_A` vs `ORG_A_SUB` prefix-collision hijacks, forbids external `OWNER_ORG:` injection (400), and avoids underscore self-masking (`ORG_A` reading `DOC_ID:prov_ORG_A_...` CROSS_ORG_CLUE sees its own real title).
    3. Pre-masked empty-role (`acl_roles=[]`) edge merged into a custom-role (`ROLE_A_SECRET`) STRICT_ISOLATED PolicyDoc preserves `ROLE_A_SECRET` in Table-8 & read sanitization without locking out custom-role owners.
    4. Cross-org high-rank (`rank=100`) `facts:batch` and `reviews:decide(APPROVED)` cannot unmask, steal ownership of, or wipe `[t0, t_mask)` history of another org's governance-masked fact (Branch A & Branch B).
    5. Multi-org co-evidenced fact cannot be unilaterally DoS-masked or unmasked via `edges:mask` by a non-sole co-evidencing org (403).
    6. Chunkless PUBLIC_FULL suppressed review tickets enforce `submitter_org_code` against cross-org `reviews:decide` hijack (403); 0-fact PROVISIONAL Company/Person stubs block cross-org hijack (403); owning ORG_A can unmask its own masked edge on a PROVISIONAL entity even after ORG_B attached an edge while public (200).
    7. `edges:mask(is_masked=False)` rejects unmasking `SELF_MASKED` edges on `MERGED` tombstone entities before `SPLIT`, and `SPLIT` preserves explicit governance redactions (`edges:mask(is_masked=True)`).
    8. `PostgresTxSession.emit_cdc_event` in `outbox` mode anchors SCN before serializing `payload` JSONB so `commit_scn` and `payload.lsn_hex` never diverge.
    """
    import json as _json

    from kanonrag.core.codecs.lsn import decode_lsn_hex
    from kanonrag.core.domain.models import CdcEventEnvelope, DocumentRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import CandidateFactInput
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch
    from kanonrag.storage.postgres.repositories import PostgresTxSession

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    mid = rt.settings.active_embedding_model_id
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST,ROLE_SECRET_AUDIT"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. External `OWNER_ORG:` alias prefix rejected with 400
        r_bad_owner_al = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-bad-owner-al"),
            json={
                "batch_source": "R5_REV2",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_bad_owner_al",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "伪造归属",
                        "normalized_aliases": ["OWNER_ORG:ORG_A"],
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_bad_owner_al",
                        "obj_entity_id": "ent_bad_owner_al",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                    }
                ],
            },
        )
        assert r_bad_owner_al.status_code == 400

        # 2. 0-fact PolicyDoc stub -> PUBLIC_FULL fact -> MERGE into ORG_B's PUBLIC_FULL PolicyDoc T (zero DoS lockout on ORG_B!)
        md_b = "第一章 总则\n\n第一条 乙公开规则。\n".encode()
        u_b = await rt.storage.objects.put_object("kb-raw-docs", "raw/r5rev2_b.md", md_b)
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-b-doc-01"),
                json={
                    "doc_id": "doc_r5rev2_b_pub",
                    "doc_title": "乙公开总则R5",
                    "masked_doc_title": "公开总则",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": u_b,
                    "content_sha256": hashlib.sha256(md_b).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        t_b_eid = make_entity_id("PolicyDoc", doc_id="doc_r5rev2_b_pub")

        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-stub-01"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r5rev2_s_stub",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "公开指引S",
                        },
                        {
                            "entity_id": "ent_r5rev2_d1",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "公开锚点1",
                        },
                        {
                            "entity_id": "ent_r5rev2_d2",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "公开锚点2",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r5rev2_d1",
                            "obj_entity_id": "ent_r5rev2_d2",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-stub-02"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r5rev2_s_stub",
                            "obj_entity_id": "ent_r5rev2_d1",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-b-cite-s"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": t_b_eid,
                            "obj_entity_id": "ent_r5rev2_s_stub",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-mrg-tb"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r5rev2_s_stub",
                    "target_entity_id": t_b_eid,
                    "operator_id": "gov_a",
                    "reason": "merge_pub_stub",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-b-use-own-t"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": t_b_eid,
                            "obj_entity_id": "ent_r5rev2_d2",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-02",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 3. `ORG_A` vs `ORG_A_SUB` prefix-collision guard (403) + `ORG_A` underscore org reading own `prov_ORG_A_...` CROSS_ORG_CLUE
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A_SUB", roles=w_roles, idem="r5rev2-asub-stub"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r5rev2_pol_asub",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "子公司绝密空壳制度",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r5rev2_d1",
                            "obj_entity_id": "ent_r5rev2_d2",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-hijack-asub"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r5rev2_pol_asub",
                    "target_entity_id": "ent_r5rev2_d1",
                    "operator_id": "gov_a",
                    "reason": "prefix_collision_hijack",
                },
            )
        ).status_code == 403

        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-clue-prov"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r5rev2_clue_prov_a",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲本机构应可见真名指引",
                            "normalized_aliases": ["DOC_ID:prov_ORG_A_clue1"],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r5rev2_clue_prov_a",
                            "obj_entity_id": "ent_r5rev2_d2",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "CROSS_ORG_CLUE",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        await rt.sync_once()
        r_own_clue = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A", roles="ROLE_ANALYST"),
            json={"start_entity_ids": ["ent_r5rev2_clue_prov_a"], "max_hops": 1},
        )
        assert (
            next(
                n["canonical_name"]
                for n in r_own_clue.json()["nodes"]
                if n["entity_id"] == "ent_r5rev2_clue_prov_a"
            )
            == "甲本机构应可见真名指引"
        )

        # 4. Pre-masked empty-role edge merged into custom-role (`ROLE_A_SECRET`) STRICT_ISOLATED PolicyDoc
        md_s = "第一章 密\n\n第一条 密。\n".encode()
        u_s = await rt.storage.objects.put_object("kb-raw-docs", "raw/r5rev2_s.md", md_s)
        cust_w = "ROLE_A_SECRET,ROLE_KG_GOVERNOR,ROLE_INGEST_WRITER"
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", roles=cust_w, idem="r5rev2-cust-doc"),
                json={
                    "doc_id": "doc_r5rev2_cust_sec",
                    "doc_title": "甲自定义角色绝密制度",
                    "masked_doc_title": "内部制度",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "STRICT_ISOLATED",
                    "org_code": "ORG_A",
                    "acl_roles": ["ROLE_A_SECRET"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": u_s,
                    "content_sha256": hashlib.sha256(md_s).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        t_cust_eid = make_entity_id("PolicyDoc", doc_id="doc_r5rev2_cust_sec")
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=cust_w, idem="r5rev2-cust-facts"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r5rev2_empty_role_src",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "无角色边预案",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r5rev2_empty_role_src",
                            "obj_entity_id": "ent_r5rev2_d2",
                            "rel_type": "SUPERSEDES",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": [],
                        },
                        {
                            "subj_entity_id": t_cust_eid,
                            "obj_entity_id": "ent_r5rev2_d2",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_A_SECRET"],
                        },
                    ],
                },
            )
        ).status_code == 200
        f_empty_role = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_r5rev2_empty_role_src"
        )
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=cust_w, idem="r5rev2-cust-premask"),
                json={
                    "fact_ids": [f_empty_role],
                    "is_masked": True,
                    "operator_id": "gov_a",
                    "reason": "pre_mask",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=cust_w, idem="r5rev2-cust-mrg"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r5rev2_empty_role_src",
                    "target_entity_id": t_cust_eid,
                    "operator_id": "gov_a",
                    "reason": "merge_premasked_empty_role",
                },
            )
        ).status_code == 200
        await rt.sync_once()
        g_cust = rt.storage.relational.graph_embeddings[mid][("ENTITY", t_cust_eid)]  # type: ignore[attr-defined]
        assert g_cust.acl_roles == ["ROLE_A_SECRET"]
        r_trav_cust = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_A", roles="ROLE_A_SECRET"),
            json={"start_entity_ids": [t_cust_eid], "max_hops": 1},
        )
        assert t_cust_eid in {n["entity_id"] for n in r_trav_cust.json()["nodes"]}

        # 5. Cross-org high-rank facts:batch & reviews:decide(APPROVED) blocked from unmasking/stealing ORG_A masked facts,
        #    plus multi-org co-evidenced mask DoS guard, review submitter_org_code guard, 0-fact PROVISIONAL guard, and PROVISIONAL unmask
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-comp-seed"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_type": "Company",
                            "canonical_name": "甲复核核心企",
                            "cert_no": "91310000666677771A",
                        },
                        {
                            "entity_type": "Company",
                            "canonical_name": "乙复核对手企",
                            "cert_no": "91310000666677772B",
                        },
                        {
                            "entity_type": "Person",
                            "canonical_name": "李复核法人",
                            "cert_no": "11010119860202333X",
                        },
                        {
                            "entity_id": "ent_r5rev2_prov_zero_a",
                            "entity_type": "Company",
                            "canonical_name": "甲零事实绝密壳公司",
                        },
                        {
                            "entity_id": "ent_r5rev2_prov_lock_a",
                            "entity_type": "Company",
                            "canonical_name": "甲暂公开未认证壳企",
                        },
                    ],
                    "facts": [
                        {
                            "subj_cert_no": "91310000666677771A",
                            "subj_entity_type": "Company",
                            "obj_cert_no": "91310000666677772B",
                            "obj_entity_type": "Company",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G_STEAL_R5",
                            "verbatim_quote": "甲绝密担保核销底稿",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                        },
                        {
                            "subj_cert_no": "11010119860202333X",
                            "subj_entity_type": "Person",
                            "obj_cert_no": "91310000666677771A",
                            "obj_entity_type": "Company",
                            "rel_type": "LEGAL_REP_OF",
                            "verbatim_quote": "甲绝密法人核销底稿",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_SECRET_AUDIT", "ROLE_ANALYST"],
                        },
                        {
                            "subj_cert_no": "91310000666677771A",
                            "subj_entity_type": "Company",
                            "obj_cert_no": "91310000666677772B",
                            "obj_entity_type": "Company",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G_COEV_R5",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                        {
                            "subj_cert_no": "91310000666677771A",
                            "subj_entity_type": "Company",
                            "obj_cert_no": "91310000666677772B",
                            "obj_entity_type": "Company",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G_PUB_REV_R5",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_r5rev2_prov_lock_a",
                            "obj_cert_no": "91310000666677771A",
                            "obj_entity_type": "Company",
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        ca_id = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "甲复核核心企"
        )
        cb_id = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "乙复核对手企"
        )
        fg_steal = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "G_STEAL_R5"
        )
        fl_steal = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.rel_type == "LEGAL_REP_OF" and f.obj_entity_id == ca_id
        )
        f_coev = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "G_COEV_R5"
        )

        await asyncio.sleep(0.01)
        t_pre_steal = datetime.now(UTC)
        await asyncio.sleep(0.01)
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-mask-steal"),
                json={
                    "fact_ids": [fg_steal, fl_steal],
                    "is_masked": True,
                    "operator_id": "gov_a",
                    "reason": "mask_orga_secrets",
                },
            )
        ).status_code == 200

        # ORG_B attacks both Branch A and Branch B with rank=100 -> suppressed, ORG_A's masked facts & [t0, t_mask) history untouched!
        r_b_steal = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-b-steal-100"),
            json={
                "batch_source": "R5_REV2_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_cert_no": "91310000666677771A",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "91310000666677772B",
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G_STEAL_R5",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                    },
                    {
                        "subj_cert_no": "11010119860202333X",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "91310000666677771A",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_B"],
                    },
                ],
            },
        )
        assert r_b_steal.status_code == 200
        assert r_b_steal.json()["upserted_fact_count"] == 0
        assert r_b_steal.json()["suppressed_to_review_count"] == 2
        assert rt.storage.relational.facts[fg_steal].is_masked is True  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[fg_steal].owner_org_codes == ["ORG_A"]  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[fl_steal].is_masked is True  # type: ignore[attr-defined]
        assert rt.storage.relational.facts[fl_steal].owner_org_codes == ["ORG_A"]  # type: ignore[attr-defined]

        # ORG_A's [t0, t_mask) audit history at t_pre_steal is STILL intact for ORG_A's own auditor!
        ra_hist_audit = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_A", roles=w_roles),
            json={
                "entity_ids": [ca_id],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_pre_steal.isoformat(),
            },
        )
        audit_fids = {f["fact_id"] for f in ra_hist_audit.json()["verified_facts"]}
        assert fg_steal in audit_fids and fl_steal in audit_fids

        # ORG_B trying to approve those suppressed tickets via reviews:decide -> 403!
        for s_rid in sorted(rt.storage.relational.reviews.keys())[-2:]:  # type: ignore[attr-defined]
            r_b_app = await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_B", roles=w_roles, idem=f"r5rev2-b-app-{s_rid}"),
                json={
                    "review_id": s_rid,
                    "decision": "APPROVED",
                    "reviewer_id": "gov_b",
                    "review_note": "attempt_unmask_steal",
                },
            )
            assert r_b_app.status_code == 403

        # Multi-org co-evidenced fact: ORG_B co-evidences f_coev, then ORG_B attempts edges:mask(is_masked=True) -> 403!
        now_dt = datetime.now(UTC)
        chk_coev_b = ChunkRecord(
            chunk_id="chk_r5rev2_coev_b",
            doc_id="doc_r5rev2_coev_b",
            parent_chunk_id=None,
            prev_chunk_id=None,
            chunk_type="CLAUSE_BODY",
            page_no=1,
            section_path="一",
            raw_text="公开共证担保",
            contextualized_text="公开共证担保",
            table_coord_meta=None,
            tsv_tokens=["担保"],
            doc_category="REPORT",
            org_code="ORG_B",
            visibility_tier="PUBLIC_FULL",
            acl_roles=["ROLE_ANALYST"],
            is_active=True,
            valid_from=date(2026, 1, 1),
            valid_to=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
        )
        async with rt.storage.relational.transaction() as tx:
            await tx.upsert_document(
                DocumentRecord(
                    doc_id="doc_r5rev2_coev_b",
                    doc_title="乙共证研报",
                    masked_doc_title="研报",
                    doc_no=None,
                    doc_category="REPORT",
                    provenance_type="REPORT_ORIGINAL",
                    visibility_tier="PUBLIC_FULL",
                    org_code="ORG_B",
                    acl_roles=["ROLE_ANALYST"],
                    ocr_confidence=1.0,
                    ingest_status="INDEXED",
                    publish_date=date(2026, 1, 1),
                    valid_from=date(2026, 1, 1),
                    valid_to=None,
                    content_uri="s3://kb-raw-docs/r5rev2_coev.md",
                    content_sha256="f" * 64,
                    ingested_at=now_dt,
                    invalidated_at=None,
                )
            )
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_r5rev2_coev_b",
                min_page_ocr=1.0,
                chunks=[chk_coev_b],
                entities=[],
                facts=[
                    CandidateFactInput(
                        subj_entity_id=ca_id,
                        obj_entity_id=cb_id,
                        rel_type="GUARANTEES",
                        external_biz_key="G_COEV_R5",
                        source_channel="DOC_EXTRACT",
                        authority_rank=50,
                        source_chunk_ids=["chk_r5rev2_coev_b"],
                        valid_from=date(2026, 1, 1),
                        base_visibility_tier="PUBLIC_FULL",
                        base_owner_org_codes=["ORG_B"],
                        base_acl_roles=["ROLE_ANALYST"],
                        source_doc_id="doc_r5rev2_coev_b",
                    )
                ],
                mark_doc_indexed=True,
            )
        )
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-b-coev-dos"),
                json={
                    "fact_ids": [f_coev],
                    "is_masked": True,
                    "operator_id": "gov_b",
                    "reason": "coev_dos",
                },
            )
        ).status_code == 403
        assert rt.storage.relational.facts[f_coev].is_masked is False  # type: ignore[attr-defined]

        # Chunkless PUBLIC_FULL review ticket from ORG_A rejects ORG_B decision (403); 0-fact PROVISIONAL blocks ORG_B (403); ORG_A can unmask own PROVISIONAL fact (200)
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-pub-sup"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 40,
                    "entities": [],
                    "facts": [
                        {
                            "subj_cert_no": "91310000666677771A",
                            "subj_entity_type": "Company",
                            "obj_cert_no": "91310000666677772B",
                            "obj_entity_type": "Company",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G_PUB_REV_R5",
                            "rel_props": {"amt": 88},
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        pub_rev_id = max(rt.storage.relational.reviews.keys())  # type: ignore[attr-defined]
        assert (
            await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-b-pub-rev-hj"),
                json={
                    "review_id": pub_rev_id,
                    "decision": "REJECTED",
                    "reviewer_id": "gov_b",
                    "review_note": "hijack_reject",
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-b-zprov-hj"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r5rev2_prov_zero_a",
                    "target_entity_id": cb_id,
                    "operator_id": "gov_b",
                    "reason": "hijack_zero_fact_prov",
                },
            )
        ).status_code == 403

        f_prov_lock = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_r5rev2_prov_lock_a"
        )
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r5rev2-b-prov-att"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r5rev2_prov_lock_a",
                            "obj_entity_id": cb_id,
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-02",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_B"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-prov-msk"),
                json={
                    "fact_ids": [f_prov_lock],
                    "is_masked": True,
                    "operator_id": "gov_a",
                    "reason": "mask_own_pub",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-a-prov-unm"),
                json={
                    "fact_ids": [f_prov_lock],
                    "is_masked": False,
                    "operator_id": "gov_a",
                    "reason": "unmask_own_pub",
                },
            )
        ).status_code == 200

        # 6. SELF_MASKED edge on MERGED tombstone cannot be unmasked via edges:mask(is_masked=False),
        #    and explicit governance mask (`edges:mask(is_masked=True)`) stays masked across SPLIT!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-sm-seed"),
                json={
                    "batch_source": "R5_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r5rev2_sm_1",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "自环合并源1",
                        },
                        {
                            "entity_id": "ent_r5rev2_sm_2",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "自环合并目标2",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r5rev2_sm_1",
                            "obj_entity_id": "ent_r5rev2_sm_2",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "CROSS_ORG_CLUE",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        f_sm_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_r5rev2_sm_1"
        )
        rm_sm = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-sm-mrg"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r5rev2_sm_1",
                "target_entity_id": "ent_r5rev2_sm_2",
                "operator_id": "gov_a",
                "reason": "m",
            },
        )
        assert rm_sm.status_code == 200
        r_unm_tomb = await client.post(
            "/v1/governance/edges:mask",
            headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-sm-unm-tomb"),
            json={
                "fact_ids": [f_sm_id],
                "is_masked": False,
                "operator_id": "gov_a",
                "reason": "unmask_tombstone",
            },
        )
        assert r_unm_tomb.status_code in (409, 422)
        assert rt.storage.relational.facts[f_sm_id].is_masked is True  # type: ignore[attr-defined]

        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-sm-gov-mask"),
                json={
                    "fact_ids": [f_sm_id],
                    "is_masked": True,
                    "operator_id": "gov_a",
                    "reason": "explicit_compliance_redact",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r5rev2-sm-spl"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r5rev2_sm_1",
                    "parent_merge_id": rm_sm.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "split_preserves_gov_mask",
                },
            )
        ).status_code == 200
        assert rt.storage.relational.facts[f_sm_id].is_masked is True  # type: ignore[attr-defined]

    # 7. PostgresTxSession.emit_cdc_event in outbox mode anchors SCN BEFORE serializing JSONB payload
    captured_outbox: list[tuple[Any, ...]] = []

    class _PreAnchorOutboxConn:
        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
            return {"scn": 501}

        async def execute(self, sql: str, *args: Any) -> str:
            captured_outbox.append(args)
            return "OK"

    raw_sess = PostgresTxSession(_PreAnchorOutboxConn(), cdc_mode="outbox")  # type: ignore[arg-type]
    tli_0, lsn_0, seq_0, lhex_0 = raw_sess.allocate_lsn(1)
    await raw_sess.emit_cdc_event(
        CdcEventEnvelope(
            event_id=f"evt_{lhex_0}",
            event_type="ENTITY_UPSERT",
            routing_key="ent_1",
            ver_tli=tli_0,
            ver_lsn=lsn_0,
            ver_seq=seq_0,
            lsn_hex=lhex_0,
            force_idempotent_overwrite=False,
            emitted_at_ms=1000,
            payload={"entity_id": "ent_1"},
        )
    )
    assert len(captured_outbox) == 1
    assert captured_outbox[0][0] == 501
    serialized_env = _json.loads(captured_outbox[0][4])
    assert decode_lsn_hex(serialized_env["lsn_hex"]).ver_lsn_int == 501
    assert serialized_env["event_id"] == f"evt_{serialized_env['lsn_hex']}"


@pytest.mark.asyncio
async def test_r6_p0_1_internal_alias_prefix_sanitization_nfkc_fullwidth_and_mod1b_external_ref_guard() -> None:
    """R6-P0-1: Block internal alias prefix injection & CHUNK_ID: existence oracle across schemas, MOD-1B _EXTERNAL_REF_RE, and MERGE alias copy."""
    from kanonrag.core.codecs.ids import has_internal_alias_prefix
    from kanonrag.core.domain.models import EntityRecord

    for spoof in (
        "DOC_ID:doc_1",
        "  doc_id:doc_1 ",
        "ＤＯＣ＿ＩＤ：doc_1",
        "CLAUSE:doc_1:第一条",
        "ＣＬＡＵＳＥ:doc_1:第一条",
        "CHUNK_ID:chk_1",
        "ＣＨＵＮＫ_ＩＤ:chk_1",
        "UNINDEXED_POL:ent_1",
        "ＵＮＩＮＤＥＸＥＤ_ＰＯＬ:ent_1",
        "OWNER_ORG:ORG_A",
        "ＯＷＮＥＲ_ＯＲＧ:ORG_A",
    ):
        assert has_internal_alias_prefix(spoof) is True
    assert has_internal_alias_prefix("正常企业名称") is False

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"
    md_ok = "第一章 总则\n\n第一条 合规正文。\n".encode()
    u_ok = await rt.storage.objects.put_object("kb-raw-docs", "raw/r6_p01_ok.md", md_ok)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. DocumentSubmitRequest rejects doc_title, masked_doc_title, doc_no with ASCII & NFKC fullwidth internal prefixes
        for idx, bad_doc_fields in enumerate(
            [
                {"doc_title": "DOC_ID:doc_spoof", "masked_doc_title": "合规制度"},
                {"doc_title": "ＵＮＩＮＤＥＸＥＤ_ＰＯＬ:ent_1", "masked_doc_title": "合规制度"},
                {"doc_title": "正常制度", "masked_doc_title": "ＯＷＮＥＲ_ＯＲＧ:ORG_A"},
                {"doc_title": "正常制度", "masked_doc_title": "合规制度", "doc_no": "CHUNK_ID:chk_99"},
                {"doc_title": "正常制度", "masked_doc_title": "合规制度", "doc_no": "ＤＯＣ_ＩＤ:doc_99"},
            ]
        ):
            r_bad_doc = await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", roles=w_roles, idem=f"r6-p01-baddoc-{idx}"),
                json={
                    "doc_id": f"doc_r6_p01_bad_{idx}",
                    "doc_title": "正常制度",
                    "masked_doc_title": "合规制度",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_A",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": u_ok,
                    "content_sha256": hashlib.sha256(md_ok).hexdigest(),
                    **bad_doc_fields,
                },
            )
            assert r_bad_doc.status_code == 400

        # 2. BatchEntityInput rejects canonical_name & normalized_aliases internal prefixes (including CHUNK_ID: & NFKC fullwidth)
        for idx, bad_ent in enumerate(
            [
                {
                    "entity_id": "ent_r6_bad_cname_1",
                    "entity_type": "Company",
                    "canonical_name": "ＵＮＩＮＤＥＸＥＤ_ＰＯＬ:ent_1",
                },
                {
                    "entity_id": "ent_r6_bad_cname_2",
                    "entity_type": "PolicyDoc",
                    "canonical_name": "ＯＷＮＥＲ_ＯＲＧ:ORG_A",
                },
                {
                    "entity_id": "ent_r6_bad_al_1",
                    "entity_type": "PolicyDoc",
                    "canonical_name": "试图探测分块",
                    "normalized_aliases": ["CHUNK_ID:chk_secret_a"],
                },
                {
                    "entity_id": "ent_r6_bad_al_2",
                    "entity_type": "PolicyDoc",
                    "canonical_name": "全角归属伪造",
                    "normalized_aliases": ["ＯＷＮＥＲ_ＯＲＧ:ORG_A"],
                },
                {
                    "entity_id": "ent_r6_bad_al_3",
                    "entity_type": "PolicyDoc",
                    "canonical_name": "全角未索引标记伪造",
                    "normalized_aliases": ["ＵＮＩＮＤＥＸＥＤ_ＰＯＬ:ent_1|PUBLIC_FULL||"],
                },
                {
                    "entity_id": "ent_r6_bad_al_4",
                    "entity_type": "Company",
                    "canonical_name": "企业伪造文档别名",
                    "normalized_aliases": ["DOC_ID:doc_a_1"],
                },
                {
                    "entity_id": "ent_r6_bad_al_5",
                    "entity_type": "Person",
                    "canonical_name": "自然人伪造条款别名",
                    "normalized_aliases": ["CLAUSE:doc_a_1:第一条"],
                },
                {
                    "entity_id": "ent_r6_bad_al_6",
                    "entity_type": "PolicyDoc",
                    "canonical_name": "小写绕过尝试",
                    "normalized_aliases": ["doc_id:doc_a_1"],
                },
                {
                    "entity_id": "ent_r6_bad_al_7",
                    "entity_type": "PolicyDoc",
                    "canonical_name": "全角DOC_ID绕过尝试",
                    "normalized_aliases": ["ＤＯＣ_ＩＤ:doc_a_1"],
                },
            ]
        ):
            r_bad_batch = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem=f"r6-p01-badent-{idx}"),
                json={
                    "batch_source": "R6_P01",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [bad_ent],
                    "facts": [
                        {
                            "subj_entity_id": bad_ent["entity_id"],
                            "obj_entity_id": bad_ent["entity_id"],
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-01",
                        }
                    ],
                },
            )
            assert r_bad_batch.status_code == 400

        # 3. ReviewDecisionRequest.modified_candidate rejects internal prefixes on subj_name / obj_name (400)
        async with rt.storage.relational.transaction() as tx:
            rev = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_name": "正常主体公司",
                    "subj_type": "Company",
                    "obj_name": "正常客体公司",
                    "obj_type": "Company",
                    "rel_type": "GUARANTEES",
                    "valid_from": "2026-01-01",
                    "owner_org_codes": ["ORG_A"],
                },
                nli_score=0.75,
                trigger_reason="NLI_GRAY_ZONE",
            )
        for idx, bad_mc in enumerate(
            [
                {"subj_name": "DOC_ID:doc_secret"},
                {"obj_name": "ＵＮＩＮＤＥＸＥＤ_ＰＯＬ:ent_x"},
                {"subj_name": "ＯＷＮＥＲ_ＯＲＧ:ORG_A"},
            ]
        ):
            r_bad_rev = await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_A", roles=w_roles, idem=f"r6-p01-badrev-{idx}"),
                json={
                    "review_id": rev.review_id,
                    "decision": "MODIFIED",
                    "modified_candidate": bad_mc,
                    "operator_id": "gov_a",
                    "reason": "test_spoof_mc",
                },
            )
            assert r_bad_rev.status_code == 400

        # 4. MOD-1B body `_EXTERNAL_REF_RE` must strip spoofed `(DOC_ID:doc_a_9号)` and skip `《DOC_ID:...》`
        md_body_inject = (
            "第一章 引用\n\n"
            "第一条 参见《外部合规指引》（DOC_ID:doc_a_9号）执行。同时参见《ＤＯＣ_ＩＤ:doc_a_8》（沪规2026第1号）执行。\n"
        ).encode()
        u_inject = await rt.storage.objects.put_object(
            "kb-raw-docs", "raw/r6_p01_inject.md", md_body_inject
        )
        r_inj_doc = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_B", roles=w_roles, idem="r6-p01-body-inject"),
            json={
                "doc_id": "doc_r6_p01_body_b",
                "doc_title": "乙外部引用正文测试制度",
                "masked_doc_title": "外部引用制度",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_B",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": u_inject,
                "content_sha256": hashlib.sha256(md_body_inject).hexdigest(),
            },
        )
        assert r_inj_doc.status_code in (200, 202)
        await rt.sync_once()

        ext_ref_ent = next(
            e
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "外部合规指引"
        )
        assert not any(
            "doc_a_9" in al for al in ext_ref_ent.normalized_aliases
        ), f"Spoofed DOC_ID leaked into aliases: {ext_ref_ent.normalized_aliases}"
        assert not any(
            "doc_a_8" in e.canonical_name
            or any("doc_a_8" in al for al in e.normalized_aliases)
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
        )

        # 5. MERGE must never copy a legacy internal-prefix canonical_name into target normalized_aliases
        now_dt = datetime.now(UTC)
        rt.storage.relational.entities["ent_r6_legacy_src"] = EntityRecord(  # type: ignore[attr-defined]
            entity_id="ent_r6_legacy_src",
            entity_type="Company",
            canonical_name="DOC_ID:legacy_spoof_doc",
            normalized_aliases=["合法旧简称", "OWNER_ORG:ORG_A"],
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status="PROVISIONAL",
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=now_dt,
            updated_at=now_dt,
        )
        rt.storage.relational.entities["ent_r6_legacy_tgt"] = EntityRecord(  # type: ignore[attr-defined]
            entity_id="ent_r6_legacy_tgt",
            entity_type="Company",
            canonical_name="甲合法目标企业",
            normalized_aliases=["OWNER_ORG:ORG_A"],
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status="PROVISIONAL",
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=now_dt,
            updated_at=now_dt,
        )
        r_mrg_leg = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r6-p01-leg-mrg"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r6_legacy_src",
                "target_entity_id": "ent_r6_legacy_tgt",
                "operator_id": "gov_a",
                "reason": "legacy_sanitize",
            },
        )
        assert r_mrg_leg.status_code == 200
        tgt_after = rt.storage.relational.entities["ent_r6_legacy_tgt"]  # type: ignore[attr-defined]
        assert "DOC_ID:legacy_spoof_doc" not in tgt_after.normalized_aliases
        assert "合法旧简称" in tgt_after.normalized_aliases

        # 6. Direct MOD-1A service defense-in-depth (bypassing gateway Pydantic schemas)
        from kanonrag.core.domain.errors import KanonError
        from kanonrag.core.domain.models import WriteRequestContext

        direct_ctx = WriteRequestContext(
            trace_id="trc_r6_direct",
            endpoint="/v1/ingestion/documents",
            caller_id="op_b",
            org_code="ORG_B",
            access_roles=["ROLE_INGEST_WRITER"],
            idempotency_key="r6-direct-01",
            request_sha256="b" * 64,
            recv_epoch_ms=1000,
            deadline_epoch_ms=9999999999999,
            governance_override_token=None,
        )
        with pytest.raises(KanonError) as exc_doc:
            await rt.mod_1a.submit_document(
                direct_ctx,
                {
                    "doc_id": "doc_r6_direct_bad",
                    "doc_title": "ＯＷＮＥＲ_ＯＲＧ:ORG_A",
                    "masked_doc_title": "制度",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": u_ok,
                    "content_sha256": hashlib.sha256(md_ok).hexdigest(),
                },
            )
        assert exc_doc.value.http_status == 400

        direct_ctx2 = WriteRequestContext(
            trace_id="trc_r6_direct2",
            endpoint="/v1/ingestion/facts:batch",
            caller_id="op_b",
            org_code="ORG_B",
            access_roles=["ROLE_INGEST_WRITER"],
            idempotency_key="r6-direct-02",
            request_sha256="c" * 64,
            recv_epoch_ms=1000,
            deadline_epoch_ms=9999999999999,
            governance_override_token=None,
        )
        with pytest.raises(KanonError) as exc_fb:
            await rt.mod_1a.submit_facts_batch(
                direct_ctx2,
                {
                    "batch_source": "R6_DIRECT",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6_direct_bad",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "正常外规",
                            "normalized_aliases": ["ＣＨＵＮＫ_ＩＤ:chk_1"],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6_direct_bad",
                            "obj_entity_id": "ent_r6_direct_bad",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                        }
                    ],
                },
            )
        assert exc_fb.value.http_status == 400


@pytest.mark.asyncio
async def test_r6_p0_2_prefix_free_cross_org_policy_and_mixed_provisional_ownership_theft_and_batch_tampering() -> None:
    """R6-P0-2: Block cross-org PolicyDoc/Clause & mixed-PROVISIONAL ownership theft, tombstoning, and facts:batch title/alias/cert tampering."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST,ROLE_SECRET_AUDIT"

    md_a = "第一章 总则\n\n第一条 甲公开制度条款。\n".encode()
    u_a = await rt.storage.objects.put_object("kb-raw-docs", "raw/r6_p02_a.md", md_a)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p02-doc-a"),
                json={
                    "doc_id": "doc_r6_a_pub",
                    "doc_title": "甲机构公开基准办法",
                    "masked_doc_title": "公开基准办法",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_A",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": u_a,
                    "content_sha256": hashlib.sha256(md_a).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        t_a1 = make_entity_id("PolicyDoc", doc_id="doc_r6_a_pub")

        # ORG_A seeds a prefix-free PUBLIC_FULL PolicyDoc stub + mixed PROVISIONAL Company (1 PUBLIC_FULL + 1 STRICT_ISOLATED)
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p02-a-seed"),
                json={
                    "batch_source": "R6_P02",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6_a_pub_stub",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲无前缀公开外规指引",
                        },
                        {
                            "entity_id": "ent_prov_r6_a_mix",
                            "entity_type": "Company",
                            "canonical_name": "甲混合可见度未认证商行",
                        },
                        {
                            "entity_id": "ent_r6_a_ver_c",
                            "entity_type": "Company",
                            "canonical_name": "甲认证锚点企业有限公司",
                            "cert_no": "91310000888877776X",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6_a_pub_stub",
                            "obj_entity_id": t_a1,
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_prov_r6_a_mix",
                            "obj_entity_id": "ent_r6_a_ver_c",
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_prov_r6_a_mix",
                            "obj_entity_id": "ent_r6_a_ver_c",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-SEC-A1",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                        },
                    ],
                },
            )
        ).status_code == 200

        # ORG_B seeds its own STRICT_ISOLATED & PUBLIC_FULL entities
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r6-p02-b-seed"),
                json={
                    "batch_source": "R6_P02",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_b_sec_1",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙绝密内部指引",
                        },
                        {
                            "entity_id": "ent_b_pub_1",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙公开指引",
                        },
                        {
                            "entity_id": "ent_prov_r6_b_sec",
                            "entity_type": "Company",
                            "canonical_name": "乙绝密未认证商行",
                        },
                        {
                            "entity_id": "ent_prov_r6_b_pub",
                            "entity_type": "Company",
                            "canonical_name": "乙公开未认证商行",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_b_sec_1",
                            "obj_entity_id": "ent_b_pub_1",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_B"],
                            "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                        },
                        {
                            "subj_entity_id": "ent_b_pub_1",
                            "obj_entity_id": t_a1,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_prov_r6_b_sec",
                            "obj_entity_id": "ent_r6_a_ver_c",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-SEC-B1",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_B"],
                            "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                        },
                        {
                            "subj_entity_id": "ent_prov_r6_b_pub",
                            "obj_entity_id": "ent_r6_a_ver_c",
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200

        # 1. Cross-org PolicyDoc & mixed-PROVISIONAL MERGE ownership theft / clamping / tombstoning -> all 403!
        for idx, (m_src, m_tgt) in enumerate(
            [
                ("ent_b_sec_1", t_a1),  # clamping ORG_A's PUBLIC_FULL t_a1 with ORG_B STRICT_ISOLATED!
                (t_a1, "ent_b_pub_1"),  # tombstoning ORG_A's kb_documents PolicyDoc t_a1!
                ("ent_r6_a_pub_stub", "ent_b_pub_1"),  # tombstoning ORG_A's unindexed PolicyDoc stub!
                ("ent_b_sec_1", "ent_r6_a_pub_stub"),  # clamping ORG_A's unindexed PolicyDoc stub!
                ("ent_prov_r6_a_mix", "ent_prov_r6_b_pub"),  # tombstoning ORG_A's mixed PROVISIONAL!
                ("ent_prov_r6_b_pub", "ent_prov_r6_a_mix"),  # merging into ORG_A's mixed PROVISIONAL!
                ("ent_prov_r6_b_sec", "ent_prov_r6_a_mix"),  # non-public PROVISIONAL cross-org merge!
            ]
        ):
            r_m = await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem=f"r6-p02-xmrg-{idx}"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": m_src,
                    "target_entity_id": m_tgt,
                    "operator_id": "gov_b",
                    "reason": "cross_org_hijack",
                },
            )
            assert r_m.status_code == 403, f"Case {idx} ({m_src} -> {m_tgt}) expected 403, got {r_m.status_code}"

        # 2. Cross-org facts:batch `entities[]` title tampering, DOC_ID binding, & PROVISIONAL certification -> all 403!
        for idx, hijack_ent in enumerate(
            [
                {
                    "entity_id": t_a1,
                    "entity_type": "PolicyDoc",
                    "canonical_name": "被乙篡改的甲制度标题",
                },
                {
                    "entity_id": "ent_b_bind_a_doc",
                    "entity_type": "PolicyDoc",
                    "canonical_name": "乙盗绑甲公开文档",
                    "normalized_aliases": ["DOC_ID:doc_r6_a_pub"],
                },
                {
                    "entity_id": "ent_r6_a_pub_stub",
                    "entity_type": "PolicyDoc",
                    "canonical_name": "被乙篡改的甲外规存根",
                },
                {
                    "entity_id": "ent_prov_r6_a_mix",
                    "entity_type": "Company",
                    "canonical_name": "被乙抢注认证的甲商行",
                    "cert_no": "91310000111122223X",
                },
            ]
        ):
            r_fb = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem=f"r6-p02-xfb-{idx}"),
                json={
                    "batch_source": "R6_P02",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [hijack_ent],
                    "facts": [
                        {
                            "subj_entity_id": "ent_prov_r6_b_pub",
                            "obj_entity_id": "ent_r6_a_ver_c",
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-02",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
            assert r_fb.status_code == 403, f"Batch hijack {idx} expected 403, got {r_fb.status_code}"

        assert rt.storage.relational.entities[t_a1].canonical_name == "甲机构公开基准办法"  # type: ignore[attr-defined]
        assert rt.storage.relational.entities["ent_prov_r6_a_mix"].cert_no_hmac is None  # type: ignore[attr-defined]

        # 3. Referencing PUBLIC_FULL entity IDs in `facts[]` (without mutating them in `entities[]`) still succeeds (200)!
        r_ref_ok = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r6-p02-ref-ok"),
            json={
                "batch_source": "R6_P02",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_b_pub_1",
                        "obj_entity_id": "ent_r6_a_pub_stub",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-03",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    },
                    {
                        "subj_entity_id": "ent_prov_r6_b_pub",
                        "obj_entity_id": "ent_prov_r6_a_mix",
                        "rel_type": "IMPLICIT_ASSOC",
                        "valid_from": "2026-01-03",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    },
                ],
            },
        )
        assert r_ref_ok.status_code == 200


@pytest.mark.asyncio
async def test_r6_p1_1_find_entities_internal_prefix_isolation_tx_port_and_sub_org_prefix_squat_guard() -> None:
    """R6-P1-1: RelationalTxPort.find_policy_entities_by_doc_id, 4x find_entities_by_name_or_alias* prefix isolation, OWNER_ORG stamping, and ext_<org>_<SUB>_ squat guard."""
    from contextlib import asynccontextmanager

    from kanonrag.core.domain.models import DocumentRecord, EntityRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
        _can_infer_backing_doc_for_aliasless_entity_in_tx,
    )
    from kanonrag.storage.ports.interfaces import RelationalTxPort
    from kanonrag.storage.postgres.repositories import (
        PostgresRelationalStore,
        PostgresTxSession,
    )

    # 1. Protocol contract check on RelationalTxPort
    assert "find_policy_entities_by_doc_id" in RelationalTxPort.__dict__

    # 2. All 4 find_entities_by_name_or_alias* implementations isolate internal prefixes & legacy rows
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    now_dt = datetime.now(UTC)
    rt.storage.relational.entities["ent_r6_norm_c"] = EntityRecord(  # type: ignore[attr-defined]
        entity_id="ent_r6_norm_c",
        entity_type="PolicyDoc",
        canonical_name="正常制度名称",
        normalized_aliases=["DOC_ID:doc_r6_1", "CHUNK_ID:chk_r6_1", "OWNER_ORG:ORG_A", "公开简称R6"],
        cert_no_hmac=None,
        cert_no_cipher=None,
        cert_no_masked=None,
        risk_status="正常",
        entity_status="VERIFIED",
        merged_into_id=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        created_at=now_dt,
        updated_at=now_dt,
    )
    rt.storage.relational.entities["ent_r6_legacy_bad"] = EntityRecord(  # type: ignore[attr-defined]
        entity_id="ent_r6_legacy_bad",
        entity_type="PolicyDoc",
        canonical_name="DOC_ID:legacy_bad_cname",
        normalized_aliases=["公开简称R6"],
        cert_no_hmac=None,
        cert_no_cipher=None,
        cert_no_masked=None,
        risk_status="正常",
        entity_status="VERIFIED",
        merged_into_id=None,
        ver_tli=1,
        ver_lsn="0/1",
        ver_seq=1,
        created_at=now_dt,
        updated_at=now_dt,
    )
    for bad_q in (
        "DOC_ID:doc_r6_1",
        "CHUNK_ID:chk_r6_1",
        "OWNER_ORG:ORG_A",
        "ＯＷＮＥＲ_ＯＲＧ:ORG_A",
        "DOC_ID:legacy_bad_cname",
    ):
        assert await rt.storage.relational.find_entities_by_name_or_alias_ro("PolicyDoc", bad_q) == []
    ro_hits = await rt.storage.relational.find_entities_by_name_or_alias_ro("PolicyDoc", "公开简称R6")
    assert [e.entity_id for e in ro_hits] == ["ent_r6_norm_c"]

    async with rt.storage.relational.transaction() as tx:
        for bad_q in ("DOC_ID:doc_r6_1", "CHUNK_ID:chk_r6_1", "ＵＮＩＮＤＥＸＥＤ_ＰＯＬ:x"):
            assert await tx.find_entities_by_name_or_alias("PolicyDoc", bad_q) == []
        tx_hits = await tx.find_entities_by_name_or_alias("PolicyDoc", "公开简称R6")
        assert [e.entity_id for e in tx_hits] == ["ent_r6_norm_c"]
        pol_by_did = await tx.find_policy_entities_by_doc_id("doc_r6_1")
        assert [e.entity_id for e in pol_by_did] == ["ent_r6_norm_c"]

        # `_can_infer_backing_doc_for_aliasless_entity_in_tx` rejects foreign OWNER_ORG:
        doc_a_rec = DocumentRecord(
            doc_id="doc_r6_infer_a",
            doc_title="推演测试",
            masked_doc_title="制度",
            doc_no=None,
            doc_category="POLICY",
            provenance_type="POLICY_ORIGINAL",
            visibility_tier="PUBLIC_FULL",
            org_code="ORG_A",
            acl_roles=["ROLE_ANALYST"],
            ocr_confidence=1.0,
            ingest_status="INDEXED",
            publish_date=date(2026, 1, 1),
            valid_from=date(2026, 1, 1),
            valid_to=None,
            content_uri="s3://kb-raw-docs/raw/a.md",
            content_sha256="a" * 64,
            ingested_at=now_dt,
            invalidated_at=None,
        )
        foreign_owner_ent = EntityRecord(
            entity_id=make_entity_id("PolicyDoc", doc_id="doc_r6_infer_a"),
            entity_type="PolicyDoc",
            canonical_name="推演测试",
            normalized_aliases=["OWNER_ORG:ORG_B"],
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status="PROVISIONAL",
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=now_dt,
            updated_at=now_dt,
        )
        assert (
            await _can_infer_backing_doc_for_aliasless_entity_in_tx(
                tx, foreign_owner_ent, doc_a_rec, []
            )
            is False
        )

    class _PgPrefixConn:
        def __init__(self) -> None:
            self.calls = 0

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            self.calls += 1
            return [
                {
                    "entity_id": "ent_pg_ok",
                    "entity_type": "Company",
                    "canonical_name": "华东实业",
                    "normalized_aliases": ["OWNER_ORG:ORG_A", "华东简称"],
                    "cert_no_hmac": None,
                    "cert_no_cipher": None,
                    "cert_no_masked": None,
                    "risk_status": "正常",
                    "entity_status": "PROVISIONAL",
                    "merged_into_id": None,
                    "ver_tli": 1,
                    "ver_lsn": "0/1",
                    "ver_seq": 1,
                    "created_at": now_dt,
                    "updated_at": now_dt,
                },
                {
                    "entity_id": "ent_pg_bad_legacy",
                    "entity_type": "Company",
                    "canonical_name": "OWNER_ORG:LEGACY_BAD",
                    "normalized_aliases": ["华东简称"],
                    "cert_no_hmac": None,
                    "cert_no_cipher": None,
                    "cert_no_masked": None,
                    "risk_status": "正常",
                    "entity_status": "PROVISIONAL",
                    "merged_into_id": None,
                    "ver_tli": 1,
                    "ver_lsn": "0/1",
                    "ver_seq": 1,
                    "created_at": now_dt,
                    "updated_at": now_dt,
                },
            ]

    class _PgPrefixPool:
        def __init__(self, conn: _PgPrefixConn) -> None:
            self.conn = conn

        @asynccontextmanager
        async def acquire(self):
            yield self.conn

    pg_conn = _PgPrefixConn()
    pg_tx = PostgresTxSession(pg_conn)  # type: ignore[arg-type]
    pg_store = PostgresRelationalStore(_PgPrefixPool(pg_conn), [])  # type: ignore[arg-type]
    assert await pg_tx.find_entities_by_name_or_alias("Company", "OWNER_ORG:ORG_A") == []
    assert await pg_store.find_entities_by_name_or_alias_ro("Company", "ＯＷＮＥＲ_ＯＲＧ:ORG_A") == []
    assert pg_conn.calls == 0
    assert [e.entity_id for e in await pg_tx.find_entities_by_name_or_alias("Company", "华东简称")] == [
        "ent_pg_ok"
    ]
    assert [
        e.entity_id for e in await pg_store.find_entities_by_name_or_alias_ro("Company", "华东简称")
    ] == ["ent_pg_ok"]

    # 3. Sub-org prefix-squat guard (`ORG_A` squatting `DOC_ID:ext_ORG_A_SUB_...` / `DOC_ID:prov_ORG_A_SUB_...` -> 403)
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for idx, bad_did in enumerate(
            [
                "DOC_ID:ext_ORG_A_SUB_靶标制度",
                "DOC_ID:prov_ORG_A_SUB_靶标制度",
                "DOC_ID:ext_ORG_A_BRANCH2_制度",
            ]
        ):
            r_squat = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem=f"r6-p11-squat-{idx}"),
                json={
                    "batch_source": "R6_P11",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": f"ent_r6_squat_{idx}",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "试图抢注子机构外规",
                            "normalized_aliases": [bad_did],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": f"ent_r6_squat_{idx}",
                            "obj_entity_id": "ent_r6_norm_c",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
            assert r_squat.status_code == 403

        r_sub_ok = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A_SUB", roles=w_roles, idem="r6-p11-sub-own-ok"),
            json={
                "batch_source": "R6_P11",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_r6_sub_own",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "子机构合法外规",
                        "normalized_aliases": ["DOC_ID:ext_ORG_A_SUB_靶标制度"],
                    },
                    {
                        "entity_id": "ent_r6_sub_anchor",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "子机构公开锚点制度",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_r6_sub_own",
                        "obj_entity_id": "ent_r6_sub_anchor",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_sub_ok.status_code == 200


@pytest.mark.asyncio
async def test_r6_p1_2_cross_org_split_blocked_on_merged_zero_fact_provisional_and_policy_stubs() -> None:
    """R6-P1-2: Block cross-org SPLIT on merged 0-fact PROVISIONAL Company/Person & PolicyDoc/Clause stubs while preserving own PUBLIC_FULL stub undo."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"

    md_a = "第一章 总则\n\n第一条 甲公开规定。\n".encode()
    u_a = await rt.storage.objects.put_object("kb-raw-docs", "raw/r6_p12_a.md", md_a)
    md_b = "第一章 总则\n\n第一条 乙公开规定。\n".encode()
    u_b = await rt.storage.objects.put_object("kb-raw-docs", "raw/r6_p12_b.md", md_b)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for org_c, did_c, uri_c, raw_c in (
            ("ORG_A", "doc_r6_p12_a", u_a, md_a),
            ("ORG_B", "doc_r6_p12_b", u_b, md_b),
        ):
            assert (
                await client.post(
                    "/v1/ingestion/documents",
                    headers=_headers(org_c, roles=w_roles, idem=f"r6-p12-doc-{org_c}"),
                    json={
                        "doc_id": did_c,
                        "doc_title": f"{org_c}公开规定R6",
                        "masked_doc_title": "公开规定",
                        "doc_category": "POLICY",
                        "provenance_type": "POLICY_ORIGINAL",
                        "visibility_tier": "PUBLIC_FULL",
                        "org_code": org_c,
                        "acl_roles": ["ROLE_ANALYST"],
                        "publish_date": "2026-01-01",
                        "valid_from": "2026-01-01",
                        "content_uri": uri_c,
                        "content_sha256": hashlib.sha256(raw_c).hexdigest(),
                    },
                )
            ).status_code in (200, 202)
        await rt.sync_once()
        pol_a_eid = make_entity_id("PolicyDoc", doc_id="doc_r6_p12_a")
        pol_b_eid = make_entity_id("PolicyDoc", doc_id="doc_r6_p12_b")

        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p12-seed-a"),
                json={
                    "batch_source": "R6_P12",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_prov_r6_zero_c",
                            "entity_type": "Company",
                            "canonical_name": "甲零事实未认证企业",
                        },
                        {
                            "entity_id": "ent_r6_ver_c",
                            "entity_type": "Company",
                            "canonical_name": "甲已认证目标企业有限公司",
                            "cert_no": "91310000999988887X",
                        },
                        {
                            "entity_id": "ent_r6_zero_pol_a",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲零事实制度存根",
                        },
                        {
                            "entity_id": "ent_r6_pub_stub_a",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲有公开事实外规存根",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6_pub_stub_a",
                            "obj_entity_id": pol_a_eid,
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 1. ORG_A merges 0-fact PROVISIONAL Company -> VERIFIED Company; ORG_B SPLIT -> 403; ORG_A SPLIT -> 200
        rm_c = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r6-p12-mrg-c"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_prov_r6_zero_c",
                "target_entity_id": "ent_r6_ver_c",
                "operator_id": "gov_a",
                "reason": "merge_zero_prov_c",
            },
        )
        assert rm_c.status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r6-p12-spl-c-orgb"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_prov_r6_zero_c",
                    "parent_merge_id": rm_c.json()["lineage_id"],
                    "operator_id": "gov_b",
                    "reason": "cross_org_split_zero_prov",
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p12-spl-c-orga"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_prov_r6_zero_c",
                    "parent_merge_id": rm_c.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "own_split_zero_prov",
                },
            )
        ).status_code == 200

        # 2. ORG_A merges 0-fact PolicyDoc stub -> ORG_A's PUBLIC_FULL PolicyDoc; ORG_B SPLIT -> 403; ORG_A SPLIT -> 200
        rm_p = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r6-p12-mrg-p"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r6_zero_pol_a",
                "target_entity_id": pol_a_eid,
                "operator_id": "gov_a",
                "reason": "merge_zero_pol_a",
            },
        )
        assert rm_p.status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r6-p12-spl-p-orgb"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r6_zero_pol_a",
                    "parent_merge_id": rm_p.json()["lineage_id"],
                    "operator_id": "gov_b",
                    "reason": "cross_org_split_zero_pol",
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p12-spl-p-orga"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r6_zero_pol_a",
                    "parent_merge_id": rm_p.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "own_split_zero_pol",
                },
            )
        ).status_code == 200

        # 3. ORG_A merges 100% PUBLIC_FULL stub -> ORG_B's PUBLIC_FULL PolicyDoc: ORG_C SPLIT -> 403, ORG_A SPLIT -> 200!
        rm_pub = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r6-p12-mrg-pub-tb"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r6_pub_stub_a",
                "target_entity_id": pol_b_eid,
                "operator_id": "gov_a",
                "reason": "consolidate_pub_stub",
            },
        )
        assert rm_pub.status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_C", roles=w_roles, idem="r6-p12-spl-pub-orgc"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r6_pub_stub_a",
                    "parent_merge_id": rm_pub.json()["lineage_id"],
                    "operator_id": "gov_c",
                    "reason": "third_org_split",
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p12-spl-pub-orga"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r6_pub_stub_a",
                    "parent_merge_id": rm_pub.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "undo_own_pub_stub_merge",
                },
            )
        ).status_code == 200


@pytest.mark.asyncio
async def test_r6_p1_3_s3_s4_evicted_exclusive_facts_cross_org_public_restore_and_bounded_s4_backfill() -> None:
    """R6-P1-3: Distinguish S-3/S-4 bitemporal exclusive eviction from __gov_masked__ redactions across cross-org PUBLIC_FULL updates and bounded S-4 historical backfills."""
    from kanonrag.core.codecs.ids import make_fact_id

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Part A: Cross-org PUBLIC_FULL S-3 eviction -> rank=100 restoration across orgs without review deadlock
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p13-a-p1"),
                json={
                    "batch_source": "R6_P13",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6_p1",
                            "entity_type": "Person",
                            "canonical_name": "周原代表",
                            "cert_no": "31010419800101601X",
                        },
                        {
                            "entity_id": "ent_r6_p2",
                            "entity_type": "Person",
                            "canonical_name": "郑新代表",
                            "cert_no": "31010419820202602X",
                        },
                        {
                            "entity_id": "ent_r6_c1",
                            "entity_type": "Company",
                            "canonical_name": "鼎盛航运股份有限公司",
                            "cert_no": "91310000666655554X",
                        },
                        {
                            "entity_id": "ent_r6_c2",
                            "entity_type": "Company",
                            "canonical_name": "宏达制造股份有限公司",
                            "cert_no": "91310000666655553X",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6_p1",
                            "obj_entity_id": "ent_r6_c1",
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 90,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # S-3 overwrite with P2 -> C1 at rank=95 (sets P1 -> C1 is_masked=True WITHOUT __gov_masked__)
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p13-a-p2"),
                json={
                    "batch_source": "R6_P13",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 95,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6_p2",
                            "obj_entity_id": "ent_r6_c1",
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 95,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        f_p1_c1 = make_fact_id(
            "ent_r6_p1", "LEGAL_REP_OF", "", "ent_r6_c1", "", "2026-01-01", "TARGET_EXCLUSIVE"
        )
        assert rt.storage.relational.facts[f_p1_c1].is_masked is True  # type: ignore[attr-defined]
        assert "__gov_masked__" not in (rt.storage.relational.facts[f_p1_c1].chunk_evidence_map or {})  # type: ignore[attr-defined]

        # ORG_B restores P1 -> C1 at rank=100 directly (0 suppressed reviews, P1 -> C1 active again!)
        r_b_restore = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r6-p13-b-restore"),
            json={
                "batch_source": "R6_P13_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_r6_p1",
                        "obj_entity_id": "ent_r6_c1",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2026-01-01",
                        "authority_rank": 100,
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_b_restore.status_code == 200
        assert r_b_restore.json()["suppressed_to_review_count"] == 0
        assert r_b_restore.json()["upserted_fact_count"] == 1
        assert rt.storage.relational.facts[f_p1_c1].is_masked is False  # type: ignore[attr-defined]

        # Also verify low-rank submission -> reviews:decide(APPROVED) across orgs on S-3-evicted PUBLIC_FULL fact (P2 -> C1 was just S-3-evicted by ORG_B's P1 -> C1 at rank=100!)
        r_a_low_p2 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r6-p13-a-low-p2"),
            json={
                "batch_source": "R6_P13_A",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 80,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_r6_p2",
                        "obj_entity_id": "ent_r6_c1",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2026-01-01",
                        "authority_rank": 80,
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_a_low_p2.status_code == 200
        assert r_a_low_p2.json()["suppressed_to_review_count"] == 1
        pending_rev = max(
            rt.storage.relational.reviews.values(),  # type: ignore[attr-defined]
            key=lambda rv: rv.review_id,
        )
        r_a_approve_p2 = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", roles=w_roles, idem="r6-p13-a-approve-p2"),
            json={
                "review_id": pending_rev.review_id,
                "decision": "APPROVED",
                "operator_id": "gov_a",
                "reason": "approve_s3_evicted_public_fact",
            },
        )
        assert r_a_approve_p2.status_code == 200
        f_p2_c1 = make_fact_id(
            "ent_r6_p2", "LEGAL_REP_OF", "", "ent_r6_c1", "", "2026-01-01", "TARGET_EXCLUSIVE"
        )
        assert rt.storage.relational.facts[f_p2_c1].is_masked is False  # type: ignore[attr-defined]

        # Part B: Single-org SPEC-003 S-4 bounded historical backfill after S-3 eviction
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p13-s4-step1"),
                json={
                    "batch_source": "R6_P13",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6_p1",
                            "obj_entity_id": "ent_r6_c2",
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 90,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6-p13-s4-step2"),
                json={
                    "batch_source": "R6_P13",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 95,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6_p2",
                            "obj_entity_id": "ent_r6_c2",
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 95,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        r_s4_backfill = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r6-p13-s4-step3"),
            json={
                "batch_source": "R6_P13",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_r6_p1",
                        "obj_entity_id": "ent_r6_c2",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2026-01-01",
                        "valid_to": "2026-03-01",
                        "authority_rank": 100,
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_s4_backfill.status_code == 200
        assert r_s4_backfill.json()["truncated_fact_count"] == 1
        assert r_s4_backfill.json()["upserted_fact_count"] == 1
        await rt.sync_once()

        f_p1_c2 = make_fact_id(
            "ent_r6_p1", "LEGAL_REP_OF", "", "ent_r6_c2", "", "2026-01-01", "TARGET_EXCLUSIVE"
        )
        f_p2_c2_right = make_fact_id(
            "ent_r6_p2", "LEGAL_REP_OF", "", "ent_r6_c2", "", "2026-03-01", "TARGET_EXCLUSIVE"
        )
        p1_c2_rec = rt.storage.relational.facts[f_p1_c2]  # type: ignore[attr-defined]
        p2_c2_rec = rt.storage.relational.facts[f_p2_c2_right]  # type: ignore[attr-defined]
        assert p1_c2_rec.is_masked is False
        assert (p1_c2_rec.valid_from, p1_c2_rec.valid_to) == (
            date(2026, 1, 1),
            date(2026, 3, 1),
        )
        assert p2_c2_rec.is_masked is False
        assert (p2_c2_rec.valid_from, p2_c2_rec.valid_to) == (date(2026, 3, 1), None)

        snap_feb = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"entity_ids": ["ent_r6_c2"], "as_of_valid_date": "2026-02-01"},
        )
        assert [e["subj_entity_id"] for e in snap_feb.json()["verified_facts"]] == ["ent_r6_p1"]

        snap_apr = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"entity_ids": ["ent_r6_c2"], "as_of_valid_date": "2026-04-01"},
        )
        assert [e["subj_entity_id"] for e in snap_apr.json()["verified_facts"]] == ["ent_r6_p2"]


@pytest.mark.asyncio
async def test_r6_rev2_cross_org_stub_consolidation_owner_preservation_type_smuggle_and_multihop_selfloop_split() -> None:
    """R6-Rev2: Block type-mismatch DOC_ID:/CLAUSE: smuggling, preserve target owner on cross-org PUBLIC_FULL stub consolidation, and support multi-hop A->B->C self-loop MERGE/SPLIT + SYMMETRIC_EXCLUSIVE S-4/S-5."""
    from kanonrag.core.domain.models import EntityRecord
    from kanonrag.ingestion.mod_1a_tx_writer.service import InternalIngestionCommitBatch

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    rt.storage.relational.ontology_rules["SPOUSE_EXCLUSIVE"] = OntologySchemaRule(  # type: ignore[attr-defined]
        ontology_version="v1.0",
        rel_type="SPOUSE_EXCLUSIVE",
        allowed_subj_types=["Person"],
        allowed_obj_types=["Person"],
        exclusivity_policy="SYMMETRIC_EXCLUSIVE",
        ppr_edge_weight=0.95,
        extract_json_schema={"type": "object", "additionalProperties": True},
        nli_hypothesis_tpl="{subj_name}与{obj_name}为配偶关系。",
    )
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. Empty DOC_ID:/CLAUSE: aliases and entity_type mismatch DOC_ID:/CLAUSE: smuggling onto Company -> 400
        for idx, bad_empty_al in enumerate(["DOC_ID:", "DOC_ID:   ", "CLAUSE:", "CLAUSE::第一条"]):
            r_emp = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem=f"r6rev2-emp-al-{idx}"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": f"ent_r6rev2_emp_{idx}",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "空文档标识测试",
                            "normalized_aliases": [bad_empty_al],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": f"ent_r6rev2_emp_{idx}",
                            "obj_entity_id": f"ent_r6rev2_emp_{idx}",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                        }
                    ],
                },
            )
            assert r_emp.status_code == 400

        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-comp-seed"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6rev2_comp",
                            "entity_type": "Company",
                            "canonical_name": "甲基准实业有限公司",
                            "cert_no": "91310000123456789A",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6rev2_comp",
                            "obj_entity_id": "ent_r6rev2_comp",
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-01",
                        }
                    ],
                },
            )
        ).status_code == 200
        comp_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "甲基准实业有限公司"
        )
        r_smuggle = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-type-smuggle"),
            json={
                "batch_source": "R6_REV2",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": comp_eid,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲基准实业有限公司",
                        "normalized_aliases": [
                            "DOC_ID:ext_ORG_B_smuggled",
                            "CLAUSE:ext_ORG_B_smuggled:第一条",
                        ],
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": comp_eid,
                        "obj_entity_id": comp_eid,
                        "rel_type": "IMPLICIT_ASSOC",
                        "valid_from": "2026-01-02",
                    }
                ],
            },
        )
        assert r_smuggle.status_code == 400
        assert rt.storage.relational.entities[comp_eid].entity_type == "Company"  # type: ignore[attr-defined]
        assert rt.storage.relational.entities[comp_eid].normalized_aliases == []  # type: ignore[attr-defined]

        # 2. Cross-org MERGE into ORG_B unindexed PUBLIC_FULL PolicyDoc strips foreign DOC_ID: and preserves ORG_B ownership
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-b-unidx-seed"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6rev2_b_unidx",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙公开未索引制度1",
                        },
                        {
                            "entity_id": "ent_r6rev2_b_anc",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙公开未索引锚点",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6rev2_b_unidx",
                            "obj_entity_id": "ent_r6rev2_b_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-a-poison-seed"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6rev2_a_poison",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲外规存根",
                            "normalized_aliases": ["DOC_ID:ext_ORG_A_poison"],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6rev2_a_poison",
                            "obj_entity_id": "ent_r6rev2_b_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-a-mrg-unidx"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r6rev2_a_poison",
                    "target_entity_id": "ent_r6rev2_b_unidx",
                    "operator_id": "gov_a",
                    "reason": "consolidate_into_unidx",
                },
            )
        ).status_code == 200
        assert (
            "DOC_ID:ext_ORG_A_poison"
            not in rt.storage.relational.entities["ent_r6rev2_b_unidx"].normalized_aliases  # type: ignore[attr-defined]
        )
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-b-unidx-upd"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6rev2_b_unidx",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙公开未索引制度1（修订）",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6rev2_b_unidx",
                            "obj_entity_id": "ent_r6rev2_b_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-02",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 3. ORG_B indexed PolicyDoc after ORG_A MOD-1B PUBLIC_FULL stub merge still updates in-place (0 exile) & passes facts:batch
        md_b = "第一章 总则\n\n第一条 乙公开规定。\n".encode()
        ub = await rt.storage.objects.put_object("kb-raw-docs", "raw/r6rev2_b.md", md_b)
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-docb-v1"),
                json={
                    "doc_id": "doc_r6rev2_b",
                    "doc_title": "乙核心公开办法",
                    "masked_doc_title": "公开办法",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": ub,
                    "content_sha256": hashlib.sha256(md_b).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        pol_b = make_entity_id("PolicyDoc", doc_id="doc_r6rev2_b")

        md_a1 = "第一章 总则\n\n第一条 参见《乙核心公开办法外引名》执行。\n".encode()
        ua1 = await rt.storage.objects.put_object("kb-raw-docs", "raw/r6rev2_a1.md", md_a1)
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-doca-v1"),
                json={
                    "doc_id": "doc_r6rev2_a1",
                    "doc_title": "甲外引办法一",
                    "masked_doc_title": "外引办法一",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_A",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": ua1,
                    "content_sha256": hashlib.sha256(md_a1).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        prov_a_eid = make_entity_id("PolicyDoc", doc_id="prov_ORG_A_乙核心公开办法外引名")
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-mrg-prov-polb"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": prov_a_eid,
                    "target_entity_id": pol_b,
                    "operator_id": "gov_a",
                    "reason": "consolidate_mod1b_stub",
                },
            )
        ).status_code == 200

        md_b2 = "第一章 总则\n\n第一条 乙公开规定修订版。\n".encode()
        ub2 = await rt.storage.objects.put_object("kb-raw-docs", "raw/r6rev2_b2.md", md_b2)
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-docb-v2"),
                json={
                    "doc_id": "doc_r6rev2_b",
                    "doc_title": "乙核心公开办法（2026修订）",
                    "masked_doc_title": "公开办法修订",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-02-01",
                    "valid_from": "2026-02-01",
                    "content_uri": ub2,
                    "content_sha256": hashlib.sha256(md_b2).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        assert rt.storage.relational.entities[pol_b].canonical_name == "乙核心公开办法（2026修订）"  # type: ignore[attr-defined]
        assert not any(
            "ext_ORG_B_doc_r6rev2_b" in " ".join(e.normalized_aliases)
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
        )
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-b-own-polb-fb"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": pol_b,
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙核心公开办法（2026修订）",
                            "normalized_aliases": ["乙核心办法简称"],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": pol_b,
                            "obj_entity_id": "ent_r6rev2_b_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-02-02",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 4. Concurrent commit_internal_ingestion_batch race on merged foreign stub never overwrites ORG_B unindexed PolicyDoc
        now_dt = datetime.now(UTC)
        chks_a1 = [
            c
            for c in rt.storage.relational.chunks.values()  # type: ignore[attr-defined]
            if c.doc_id == "doc_r6rev2_a1"
        ]
        await rt.mod_1a.commit_internal_ingestion_batch(
            InternalIngestionCommitBatch(
                doc_id="doc_r6rev2_a1",
                min_page_ocr=1.0,
                chunks=chks_a1,
                entities=[
                    EntityRecord(
                        entity_id="ent_r6rev2_a_poison",
                        entity_type="PolicyDoc",
                        canonical_name="甲并发篡改标题",
                        normalized_aliases=["DOC_ID:prov_ORG_A_race", "OWNER_ORG:ORG_A"],
                        cert_no_hmac=None,
                        cert_no_cipher=None,
                        cert_no_masked=None,
                        risk_status="正常",
                        entity_status="PROVISIONAL",
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=now_dt,
                        updated_at=now_dt,
                    )
                ],
                facts=[],
                mark_doc_indexed=True,
            )
        )
        eb_unidx = rt.storage.relational.entities["ent_r6rev2_b_unidx"]  # type: ignore[attr-defined]
        assert eb_unidx.canonical_name == "乙公开未索引制度1（修订）"
        assert "OWNER_ORG:ORG_A" not in eb_unidx.normalized_aliases
        assert "DOC_ID:prov_ORG_A_race" not in eb_unidx.normalized_aliases

        # 5. Multi-hop A (0-fact ORG_A) -> B (PUBLIC_FULL ORG_A citing pol_b) -> C (pol_b ORG_B) self-loop MERGE & LIFO SPLIT
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-mh-seed"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6rev2_mh_a0",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲多跳零事实A",
                        },
                        {
                            "entity_id": "ent_r6rev2_mh_bpub",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲多跳公开外规B",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6rev2_mh_bpub",
                            "obj_entity_id": pol_b,
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        rm_ab = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-mh-mrg-ab"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r6rev2_mh_a0",
                "target_entity_id": "ent_r6rev2_mh_bpub",
                "operator_id": "gov_a",
                "reason": "mh_a_to_b",
            },
        )
        assert rm_ab.status_code == 200
        rm_bc = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-mh-mrg-bc"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r6rev2_mh_bpub",
                "target_entity_id": pol_b,
                "operator_id": "gov_a",
                "reason": "mh_b_to_c_selfloop",
            },
        )
        assert rm_bc.status_code == 200
        await rt.sync_once()
        mid = rt.settings.active_embedding_model_id
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", pol_b)].visibility_tier  # type: ignore[attr-defined]
            == "PUBLIC_FULL"
        )
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_C", roles=w_roles, idem="r6rev2-mh-spl-bc-c"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r6rev2_mh_bpub",
                    "parent_merge_id": rm_bc.json()["lineage_id"],
                    "operator_id": "gov_c",
                    "reason": "unauthorized_third_org",
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-mh-spl-bc-a"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r6rev2_mh_bpub",
                    "parent_merge_id": rm_bc.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "undo_bc",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-mh-spl-ab-b"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r6rev2_mh_a0",
                    "parent_merge_id": rm_ab.json()["lineage_id"],
                    "operator_id": "gov_b",
                    "reason": "unauthorized_orgb_on_ab",
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-mh-spl-ab-a"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r6rev2_mh_a0",
                    "parent_merge_id": rm_ab.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "undo_ab",
                },
            )
        ).status_code == 200

        # 6. SYMMETRIC_EXCLUSIVE endpoint-swapped S-3 eviction -> cross-org rank=100 bounded S-4 backfill & S-5 interior split
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-sym-s1"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r6rev2_pz",
                            "entity_type": "Person",
                            "canonical_name": "周某Z",
                            "cert_no": "31010419800101701X",
                        },
                        {
                            "entity_id": "ent_r6rev2_pa",
                            "entity_type": "Person",
                            "canonical_name": "安某A",
                            "cert_no": "31010419800101702X",
                        },
                        {
                            "entity_id": "ent_r6rev2_pm",
                            "entity_type": "Person",
                            "canonical_name": "马某M",
                            "cert_no": "31010419800101703X",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6rev2_pz",
                            "obj_entity_id": "ent_r6rev2_pa",
                            "rel_type": "SPOUSE_EXCLUSIVE",
                            "valid_from": "2026-01-01",
                            "authority_rank": 90,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r6rev2-sym-s2"),
                json={
                    "batch_source": "R6_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 95,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r6rev2_pm",
                            "obj_entity_id": "ent_r6rev2_pz",
                            "rel_type": "SPOUSE_EXCLUSIVE",
                            "valid_from": "2026-01-01",
                            "authority_rank": 95,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        r_sym_s4 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-sym-s4"),
            json={
                "batch_source": "R6_REV2",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_r6rev2_pa",
                        "obj_entity_id": "ent_r6rev2_pz",
                        "rel_type": "SPOUSE_EXCLUSIVE",
                        "valid_from": "2026-01-01",
                        "valid_to": "2026-03-01",
                        "authority_rank": 100,
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_sym_s4.status_code == 200
        assert r_sym_s4.json()["truncated_fact_count"] == 1
        assert r_sym_s4.json()["suppressed_to_review_count"] == 0
        # S-5 interior split on [2026-03-01, None) by [2026-05-01, 2026-07-01)
        r_sym_s5 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r6rev2-sym-s5"),
            json={
                "batch_source": "R6_REV2",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": "ent_r6rev2_pz",
                        "obj_entity_id": "ent_r6rev2_pa",
                        "rel_type": "SPOUSE_EXCLUSIVE",
                        "valid_from": "2026-05-01",
                        "valid_to": "2026-07-01",
                        "authority_rank": 100,
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_sym_s5.status_code == 200
        assert r_sym_s5.json()["truncated_fact_count"] == 1
        await rt.sync_once()
        for q_date, exp_peer in (
            ("2026-02-01", "安某A"),
            ("2026-04-01", "马某M"),
            ("2026-06-01", "安某A"),
            ("2026-08-01", "马某M"),
        ):
            pz_eid = next(
                e.entity_id
                for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
                if e.canonical_name == "周某Z"
            )
            snap = await client.post(
                "/v1/query/snapshot:history",
                headers=_headers("ORG_C", roles="ROLE_ANALYST"),
                json={"entity_ids": [pz_eid], "as_of_valid_date": q_date},
            )
            vf_list = snap.json()["verified_facts"]
            assert len(vf_list) == 1
            ep_names = {
                rt.storage.relational.entities[vf_list[0]["subj_entity_id"]].canonical_name,  # type: ignore[attr-defined]
                rt.storage.relational.entities[vf_list[0]["obj_entity_id"]].canonical_name,  # type: ignore[attr-defined]
            }
            assert exp_peer in ep_names


# ==============================================================================
# Round 7: Primary Ownership vs. Cross-Org Citations, Trojan Stub MERGE Guard,
# Immutable cert_no & OWNER_ORG Strip, Deterministic ext_/prov_ Pre-Squat Guard,
# and Non-Public S-3/S-4 Historical Archiving + PG find_latest_merge_for_source_ro
# ==============================================================================


@pytest.mark.asyncio
async def test_r7_p0_1_block_provisional_cross_org_merge_and_trojan_policy_stub_hijack_and_dual_owner_split() -> None:
    """R7-P0-1:
    1. Forbid cross-org MERGE into a foreign `OWNER_ORG:` `PROVISIONAL` Company/Person (403 on `ent_pa -> ent_pb`).
    2. Eliminate 1-step self-loop & 2-step Trojan (`MERGE` + `edges:mask`) cross-org stub hijacks on foreign `PolicyDoc`/`Clause` by omitting foreign `UNINDEXED_POL:` markers & aliases when `t_has_foreign_target_owner == True`.
    3. Align `is_marker_spec_allowed_for_org` with `derive_marker_spec_visibility` on same-org `__merge_self_masked__` `PUBLIC_FULL` self-loop merges.
    4. Permit both source stub owner (`ORG_A`) and target primary owner (`ORG_B`) to `SPLIT` a cross-org policy stub merge (200 for `ORG_A` and `ORG_B`, 403 for unrelated `ORG_C`).
    """
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"
    mid = rt.settings.active_embedding_model_id

    md_tb = "第一章 总则\n\n第一条 乙核心公开制度条款。\n".encode()
    u_tb = await rt.storage.objects.put_object("kb-raw-docs", "raw/r7_p01_tb.md", md_tb)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. Cross-org MERGE between ORG_A and ORG_B PROVISIONAL Company/Person (even 100% PUBLIC_FULL) -> 403!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p01-seed-pa"),
                json={
                    "batch_source": "R7_P01",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_pa",
                            "entity_type": "Company",
                            "canonical_name": "甲未认证公开企业",
                        },
                        {
                            "entity_id": "ent_r7_pera",
                            "entity_type": "Person",
                            "canonical_name": "甲未认证自然人",
                        },
                        {
                            "entity_id": "ent_r7_vc",
                            "entity_type": "Company",
                            "canonical_name": "全局认证锚点企业有限公司",
                            "cert_no": "91310000777711112X",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_pa",
                            "obj_entity_id": "ent_r7_vc",
                            "rel_type": "GUARANTEES",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_r7_pera",
                            "obj_entity_id": "ent_r7_vc",
                            "rel_type": "GUARANTEES",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        vc_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "全局认证锚点企业有限公司"
        )
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p01-seed-pb"),
                json={
                    "batch_source": "R7_P01",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_pb",
                            "entity_type": "Company",
                            "canonical_name": "乙未认证公开企业",
                        },
                        {
                            "entity_id": "ent_r7_perb",
                            "entity_type": "Person",
                            "canonical_name": "乙未认证自然人",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_pb",
                            "obj_entity_id": vc_eid,
                            "rel_type": "GUARANTEES",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_r7_perb",
                            "obj_entity_id": vc_eid,
                            "rel_type": "GUARANTEES",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        for idx, (caller_o, s_id, t_id) in enumerate(
            [
                ("ORG_A", "ent_r7_pa", "ent_r7_pb"),
                ("ORG_B", "ent_r7_pb", "ent_r7_pa"),
                ("ORG_A", "ent_r7_pera", "ent_r7_perb"),
            ]
        ):
            r_xm = await client.post(
                "/v1/governance/entities:merge",
                headers=_headers(caller_o, roles=w_roles, idem=f"r7-p01-xm-{idx}"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": s_id,
                    "target_entity_id": t_id,
                    "operator_id": "gov_x",
                    "reason": "cross_org_prov_hijack",
                },
            )
            assert r_xm.status_code == 403

        # 2. 1-step self-loop & 2-step Trojan (`MERGE` + `edges:mask`) cross-org stub hijacks on ORG_B's PolicyDoc T_B
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p01-doc-tb"),
                json={
                    "doc_id": "doc_r7_tb",
                    "doc_title": "乙公开主制度T_B",
                    "masked_doc_title": "公开制度",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": u_tb,
                    "content_sha256": hashlib.sha256(md_tb).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        tb_eid = make_entity_id("PolicyDoc", doc_id="doc_r7_tb")

        # 2a. 1-step self-loop cross-org merge: S_A1 -> T_B where S_A1's only edge is S_A1 -[REFERS_TO]-> T_B
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p01-sa-stubs"),
                json={
                    "batch_source": "R7_P01",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_sa1_self",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲自环毒化存根一",
                            "normalized_aliases": ["甲自环毒化简称1"],
                        },
                        {
                            "entity_id": "ent_r7_sa2_trojan",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲特洛伊毒化存根二",
                            "normalized_aliases": ["甲特洛伊毒化简称2"],
                        },
                        {
                            "entity_id": "ent_r7_sa3_split",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲可拆分外规存根三",
                        },
                        {
                            "entity_id": "ent_r7_anc_a",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲公开锚点制度",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_sa1_self",
                            "obj_entity_id": tb_eid,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_r7_sa2_trojan",
                            "obj_entity_id": "ent_r7_anc_a",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_r7_sa3_split",
                            "obj_entity_id": "ent_r7_anc_a",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        f_trojan_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_r7_sa2_trojan"
        )

        rm_sa1 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r7-p01-mrg-sa1"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r7_sa1_self",
                "target_entity_id": tb_eid,
                "operator_id": "gov_a",
                "reason": "self_loop_stub_consolidate",
            },
        )
        assert rm_sa1.status_code == 200

        # 2b. 2-step Trojan merge + edges:mask by ORG_A
        rm_sa2 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r7-p01-mrg-sa2"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r7_sa2_trojan",
                "target_entity_id": tb_eid,
                "operator_id": "gov_a",
                "reason": "trojan_stub_consolidate",
            },
        )
        assert rm_sa2.status_code == 200
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p01-mask-trojan"),
                json={
                    "fact_ids": [f_trojan_id],
                    "is_masked": True,
                    "operator_id": "gov_a",
                    "reason": "attempt_trojan_clamp",
                },
            )
        ).status_code == 200
        await rt.sync_once()

        tb_rec = rt.storage.relational.entities[tb_eid]  # type: ignore[attr-defined]
        assert not any(a.startswith("UNINDEXED_POL:") for a in tb_rec.normalized_aliases)
        assert "甲自环毒化存根一" not in tb_rec.normalized_aliases
        assert "甲自环毒化简称1" not in tb_rec.normalized_aliases
        assert "甲特洛伊毒化存根二" not in tb_rec.normalized_aliases
        assert "甲特洛伊毒化简称2" not in tb_rec.normalized_aliases
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", tb_eid)].visibility_tier  # type: ignore[attr-defined]
            == "PUBLIC_FULL"
        )

        # ORG_B still fully owns T_B; ORG_C can still cite T_B!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p01-b-upd-tb"),
                json={
                    "batch_source": "R7_P01",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": tb_eid,
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙公开主制度T_B",
                            "normalized_aliases": ["乙官方简称"],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": tb_eid,
                            "obj_entity_id": tb_eid,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-05",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 3. Same-org self-loop merge on T_B (`ORG_B` merging `S_B_self -> T_B`) keeps `is_marker_spec_allowed_for_org` PUBLIC_FULL for ORG_C!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p01-sb-self-seed"),
                json={
                    "batch_source": "R7_P01",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_sb_self",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙自有公开自环存根",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_sb_self",
                            "obj_entity_id": tb_eid,
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-06",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p01-mrg-sb-self"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r7_sb_self",
                    "target_entity_id": tb_eid,
                    "operator_id": "gov_b",
                    "reason": "same_org_self_loop",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_C", roles=w_roles, idem="r7-p01-c-cite-tb"),
                json={
                    "batch_source": "R7_P01",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_pc",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "丙机构引用制度",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_pc",
                            "obj_entity_id": tb_eid,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-07",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 4. Dual-owner SPLIT: ORG_C -> 403; target owner ORG_B -> 200 (kicks off S_A2); source owner ORG_A -> 200 (on S_A3)
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_C", roles=w_roles, idem="r7-p01-spl-sa2-c"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r7_sa2_trojan",
                    "parent_merge_id": rm_sa2.json()["lineage_id"],
                    "operator_id": "gov_c",
                    "reason": "third_org_forbidden",
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p01-spl-sa2-b"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r7_sa2_trojan",
                    "parent_merge_id": rm_sa2.json()["lineage_id"],
                    "operator_id": "gov_b",
                    "reason": "target_owner_eject_foreign_stub",
                },
            )
        ).status_code == 200

        rm_sa3 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r7-p01-mrg-sa3"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r7_sa3_split",
                "target_entity_id": tb_eid,
                "operator_id": "gov_a",
                "reason": "consolidate_sa3",
            },
        )
        assert rm_sa3.status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_C", roles=w_roles, idem="r7-p01-spl-sa3-c"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r7_sa3_split",
                    "parent_merge_id": rm_sa3.json()["lineage_id"],
                    "operator_id": "gov_c",
                    "reason": "third_org_forbidden",
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p01-spl-sa3-a"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r7_sa3_split",
                    "parent_merge_id": rm_sa3.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "source_owner_undo",
                },
            )
        ).status_code == 200


@pytest.mark.asyncio
async def test_r7_p0_2_primary_entity_ownership_preserved_under_foreign_strict_isolated_citations() -> None:
    """R7-P0-2: Foreign STRICT_ISOLATED citation facts attached by ORG_C to ORG_B's PUBLIC_FULL PolicyDoc/Clause or PROVISIONAL Company/Person never strip ORG_B's primary ownership across MERGE, supersede, facts:batch, and document re-upload."""
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"
    mid = rt.settings.active_embedding_model_id

    md_b1 = "第一章 总则\n\n第一条 乙一代公开制度。\n".encode()
    md_b2 = "第一章 总则\n\n第一条 乙二代公开制度。\n".encode()
    md_b2_v2 = "第一章 总则\n\n第一条 乙二代公开制度（修订换文）。\n".encode()
    u_b1 = await rt.storage.objects.put_object("kb-raw-docs", "raw/r7_p02_b1.md", md_b1)
    u_b2 = await rt.storage.objects.put_object("kb-raw-docs", "raw/r7_p02_b2.md", md_b2)
    u_b2_v2 = await rt.storage.objects.put_object("kb-raw-docs", "raw/r7_p02_b2_v2.md", md_b2_v2)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for did, title, uri, raw in (
            ("doc_r7_b1", "乙一代公开制度", u_b1, md_b1),
            ("doc_r7_b2", "乙二代公开制度", u_b2, md_b2),
        ):
            assert (
                await client.post(
                    "/v1/ingestion/documents",
                    headers=_headers("ORG_B", roles=w_roles, idem=f"r7-p02-seed-{did}"),
                    json={
                        "doc_id": did,
                        "doc_title": title,
                        "masked_doc_title": "公开制度",
                        "doc_category": "POLICY",
                        "provenance_type": "POLICY_ORIGINAL",
                        "visibility_tier": "PUBLIC_FULL",
                        "org_code": "ORG_B",
                        "acl_roles": ["ROLE_ANALYST"],
                        "publish_date": "2026-01-01",
                        "valid_from": "2026-01-01",
                        "content_uri": uri,
                        "content_sha256": hashlib.sha256(raw).hexdigest(),
                    },
                )
            ).status_code in (200, 202)
        await rt.sync_once()
        pb1 = make_entity_id("PolicyDoc", doc_id="doc_r7_b1")
        pb2 = make_entity_id("PolicyDoc", doc_id="doc_r7_b2")

        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p02-seed-b-ents"),
                json={
                    "batch_source": "R7_P02",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_bu",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙未入库公开指引",
                        },
                        {
                            "entity_id": "ent_r7_pb2_comp",
                            "entity_type": "Company",
                            "canonical_name": "乙未认证公开企业二号",
                        },
                        {
                            "entity_id": "ent_r7_vb2_seed",
                            "entity_type": "Company",
                            "canonical_name": "乙已认证目标企业二号有限公司",
                            "cert_no": "91310000888822223Y",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_bu",
                            "obj_entity_id": pb2,
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_r7_pb2_comp",
                            "obj_entity_id": "ent_r7_vb2_seed",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "PUB_B_GUAR",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        vb2 = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "乙已认证目标企业二号有限公司"
        )

        # ORG_C attaches STRICT_ISOLATED citation & business edges onto pb2, ent_r7_bu, and ent_r7_pb2_comp!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_C", roles=w_roles, idem="r7-p02-c-strict-cites"),
                json={
                    "batch_source": "R7_P02_C",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_cs",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "丙绝密内控细则C77",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_cs",
                            "obj_entity_id": pb2,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-03",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                        {
                            "subj_entity_id": "ent_r7_cs",
                            "obj_entity_id": "ent_r7_bu",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-03",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                        {
                            "subj_entity_id": "ent_r7_pb2_comp",
                            "obj_entity_id": vb2,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "SEC_C_SECRET_99",
                            "verbatim_quote": "丙机构绝密授信底稿9900万",
                            "valid_from": "2026-01-03",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                    ],
                },
            )
        ).status_code == 200
        fc_comp_id = next(
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "SEC_C_SECRET_99"
        )

        # 1. ORG_B updates ent_bu, pb2, and ent_pb2 in facts:batch `entities[]` -> 200 OK (ORG_C -> 403)
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_C", roles=w_roles, idem="r7-p02-c-hijack-bu"),
                json={
                    "batch_source": "R7_P02_C",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_bu",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "丙越权篡改乙指引",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_cs",
                            "obj_entity_id": "ent_r7_bu",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-04",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p02-b-upd-own"),
                json={
                    "batch_source": "R7_P02",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_bu",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙未入库公开指引（官方更新）",
                        },
                        {
                            "entity_id": pb2,
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙二代公开制度",
                            "normalized_aliases": ["乙二代简称"],
                        },
                        {
                            "entity_id": "ent_r7_pb2_comp",
                            "entity_type": "Company",
                            "canonical_name": "乙未认证公开企业二号（更名）",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_bu",
                            "obj_entity_id": pb2,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-04",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 2. ORG_B re-uploads doc_r7_b2 in-place -> 200/202, 0 exiled `ext_ORG_B_doc_r7_b2` entities!
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p02-reup-b2"),
                json={
                    "doc_id": "doc_r7_b2",
                    "doc_title": "乙二代公开制度（2026修订版）",
                    "masked_doc_title": "公开制度修订",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-02-01",
                    "valid_from": "2026-02-01",
                    "content_uri": u_b2_v2,
                    "content_sha256": hashlib.sha256(md_b2_v2).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        assert rt.storage.relational.entities[pb2].canonical_name == "乙二代公开制度（2026修订版）"  # type: ignore[attr-defined]
        assert not any(
            "ext_ORG_B_doc_r7_b2" in " ".join(e.normalized_aliases)
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
        )

        # 3. ORG_B calls versions:supersede on doc_r7_b1 -> doc_r7_b2 -> 200 OK!
        assert (
            await client.post(
                "/v1/governance/versions:supersede",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p02-sup-b1-b2"),
                json={
                    "old_doc_id": "doc_r7_b1",
                    "new_doc_id": "doc_r7_b2",
                    "effective_end_date": "2026-02-01",
                    "operator_id": "gov_b",
                    "reason": "v2_replaces_v1",
                },
            )
        ).status_code == 200

        # 4. ORG_B calls MERGE(pb1 -> pb2) -> 200 OK!
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p02-mrg-pb1-pb2"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": pb1,
                    "target_entity_id": pb2,
                    "operator_id": "gov_b",
                    "reason": "merge_own_policies",
                },
            )
        ).status_code == 200

        # 5. ORG_B calls MERGE(ent_r7_pb2_comp -> vb2) -> 200 OK, keeping ORG_C's STRICT_ISOLATED fact strictly private to ORG_C!
        rm_comp = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_B", roles=w_roles, idem="r7-p02-mrg-comp"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r7_pb2_comp",
                "target_entity_id": vb2,
                "operator_id": "gov_b",
                "reason": "merge_own_prov_into_verified",
            },
        )
        assert rm_comp.status_code == 200
        assert "丙机构绝密授信底稿9900万" not in rm_comp.text
        await rt.sync_once()

        fc_after = rt.storage.relational.facts[fc_comp_id]  # type: ignore[attr-defined]
        assert fc_after.effective_visibility_tier == "STRICT_ISOLATED"
        assert fc_after.owner_org_codes == ["ORG_C"]
        ge_fc = rt.storage.relational.graph_embeddings[mid][("FACT", fc_comp_id)]  # type: ignore[attr-defined]
        assert ge_fc.visibility_tier == "STRICT_ISOLATED"
        assert ge_fc.owner_org_codes == ["ORG_C"]

        q_org_b = await client.post(
            "/v1/query/subgraph:traverse",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={"start_entity_ids": [vb2], "max_hops": 1},
        )
        assert "丙机构绝密授信底稿9900万" not in q_org_b.text
        assert "SEC_C_SECRET_99" not in q_org_b.text


@pytest.mark.asyncio
async def test_r7_p0_3_immutable_cert_no_rejects_overwrite_400_and_strips_owner_org_upon_certification() -> None:
    """R7-P0-3:
    1. Reject `cert_no` overwrite on already-certified Company/Person with `400 INVALID_ARGUMENT` (cross-org, same-org, via MERGED redirect, and intra-batch), never wiping original `cert_no_hmac`.
    2. Strip `OWNER_ORG:*` when a `PROVISIONAL` Company/Person becomes `VERIFIED` certified in `submit_facts_batch`, and require `not tgt.cert_no_hmac` in `t_is_empty_stub` during `MERGE` so `VERIFIED` certified entities remain accessible across orgs by `cert_no` (200 OK).
    """
    from kanonrag.core.codecs.crypto import compute_cert_no_hmac

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"

    cert_c1 = "91310000111122223X"
    cert_c2 = "91310000333344445Y"
    cert_unused = "91310000999988887Z"
    cert_prov_up = "91310000555566667A"
    cert_empty_ver = "91310000666677778B"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p03-seed"),
                json={
                    "batch_source": "R7_P03",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [
                        {
                            "entity_type": "Company",
                            "canonical_name": "甲已认证一号有限公司",
                            "cert_no": cert_c1,
                        },
                        {
                            "entity_type": "Company",
                            "canonical_name": "甲已认证二号有限公司",
                            "cert_no": cert_c2,
                        },
                        {
                            "entity_id": "ent_r7_prov_redirect",
                            "entity_type": "Company",
                            "canonical_name": "甲待合并存根",
                        },
                        {
                            "entity_id": "ent_r7_prov_to_cert",
                            "entity_type": "Company",
                            "canonical_name": "甲待转正未认证企业",
                        },
                        {
                            "entity_type": "Company",
                            "canonical_name": "零事实已认证目标企业有限公司",
                            "cert_no": cert_empty_ver,
                        },
                        {
                            "entity_id": "ent_r7_prov_zero_stub",
                            "entity_type": "Company",
                            "canonical_name": "甲零事实合并源存根",
                        },
                    ],
                    "facts": [
                        {
                            "subj_cert_no": cert_c1,
                            "subj_entity_type": "Company",
                            "obj_cert_no": cert_c2,
                            "obj_entity_type": "Company",
                            "rel_type": "GUARANTEES",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        hmac_c1 = compute_cert_no_hmac(cert_c1, rt.settings.cert_hmac_key)
        eid_c1 = make_entity_id("Company", cert_no_hmac=hmac_c1)
        hmac_empty_ver = compute_cert_no_hmac(cert_empty_ver, rt.settings.cert_hmac_key)
        eid_empty_ver = make_entity_id("Company", cert_no_hmac=hmac_empty_ver)

        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p03-mrg-redir"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r7_prov_redirect",
                    "target_entity_id": eid_c1,
                    "operator_id": "gov_a",
                    "reason": "setup_redirect",
                },
            )
        ).status_code == 200

        # 1. All attempts to overwrite cert_no on eid_c1 (unused cert, existing cert_c2, via merged redirect, or intra-batch) -> 400!
        for idx, (org_caller, bad_entities) in enumerate(
            [
                (
                    "ORG_B",
                    [
                        {
                            "entity_id": eid_c1,
                            "entity_type": "Company",
                            "canonical_name": "篡改证号一",
                            "cert_no": cert_unused,
                        }
                    ],
                ),
                (
                    "ORG_A",
                    [
                        {
                            "entity_id": eid_c1,
                            "entity_type": "Company",
                            "canonical_name": "同机构篡改证号",
                            "cert_no": cert_unused,
                        }
                    ],
                ),
                (
                    "ORG_A",
                    [
                        {
                            "entity_id": eid_c1,
                            "entity_type": "Company",
                            "canonical_name": "串用他企证号",
                            "cert_no": cert_c2,
                        }
                    ],
                ),
                (
                    "ORG_A",
                    [
                        {
                            "entity_id": "ent_r7_prov_redirect",
                            "entity_type": "Company",
                            "canonical_name": "经合并链篡改证号",
                            "cert_no": cert_unused,
                        }
                    ],
                ),
                (
                    "ORG_A",
                    [
                        {
                            "entity_id": "ent_r7_intrabatch_c",
                            "entity_type": "Company",
                            "canonical_name": "批内首注企业",
                            "cert_no": "91310000121212121C",
                        },
                        {
                            "entity_id": "ent_r7_intrabatch_c",
                            "entity_type": "Company",
                            "canonical_name": "批内二次篡改",
                            "cert_no": "91310000343434343D",
                        },
                    ],
                ),
            ]
        ):
            r_bad = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers(org_caller, roles=w_roles, idem=f"r7-p03-bad-cert-{idx}"),
                json={
                    "batch_source": "R7_P03",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": bad_entities,
                    "facts": [
                        {
                            "subj_entity_id": eid_c1,
                            "obj_entity_id": eid_c1,
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-05",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
            assert r_bad.status_code == 400, f"Case {idx} expected 400, got {r_bad.status_code}"

        assert rt.storage.relational.entities[eid_c1].cert_no_hmac == hmac_c1  # type: ignore[attr-defined]
        found_c1 = await rt.storage.relational.find_entity_by_cert_hmac_ro(
            "Company", hmac_c1, use_primary=True
        )
        assert found_c1 is not None and found_c1.entity_id == eid_c1

        # 2a. Certifying `ent_r7_prov_to_cert` in facts:batch strips `OWNER_ORG:ORG_A` so ORG_B can access/update by `cert_no` (200 OK)!
        assert "OWNER_ORG:ORG_A" in rt.storage.relational.entities["ent_r7_prov_to_cert"].normalized_aliases  # type: ignore[attr-defined]
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p03-certify-prov"),
                json={
                    "batch_source": "R7_P03",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [
                        {
                            "entity_id": "ent_r7_prov_to_cert",
                            "entity_type": "Company",
                            "canonical_name": "甲已转正认证企业有限公司",
                            "cert_no": cert_prov_up,
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_prov_to_cert",
                            "obj_entity_id": eid_c1,
                            "rel_type": "IMPLICIT_ASSOC",
                            "valid_from": "2026-01-10",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        up_ent = rt.storage.relational.entities["ent_r7_prov_to_cert"]  # type: ignore[attr-defined]
        assert up_ent.entity_status == "VERIFIED"
        assert not any(a.startswith("OWNER_ORG:") for a in up_ent.normalized_aliases)

        r_bs_1 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r7-p03-orgb-use-cert-1"),
            json={
                "batch_source": "R7_P03_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_type": "Company",
                        "canonical_name": "甲已转正认证企业有限公司",
                        "normalized_aliases": ["乙侧补充简称"],
                        "cert_no": cert_prov_up,
                    }
                ],
                "facts": [
                    {
                        "subj_cert_no": cert_prov_up,
                        "subj_entity_type": "Company",
                        "obj_cert_no": cert_c1,
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_bs_1.status_code == 200

        # 2b. Merging `OWNER_ORG:ORG_A` PROVISIONAL stub into 0-fact `VERIFIED` certified `eid_empty_ver` NEVER copies `OWNER_ORG:`!
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p03-mrg-into-empty-ver"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r7_prov_zero_stub",
                    "target_entity_id": eid_empty_ver,
                    "operator_id": "gov_a",
                    "reason": "merge_prov_into_empty_verified",
                },
            )
        ).status_code == 200
        assert not any(
            a.startswith("OWNER_ORG:")
            for a in rt.storage.relational.entities[eid_empty_ver].normalized_aliases  # type: ignore[attr-defined]
        )

        r_bs_2 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r7-p03-orgb-use-cert-2"),
            json={
                "batch_source": "R7_P03_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_type": "Company",
                        "canonical_name": "零事实已认证目标企业有限公司",
                        "normalized_aliases": ["乙侧工商简称"],
                        "cert_no": cert_empty_ver,
                    }
                ],
                "facts": [
                    {
                        "subj_cert_no": cert_empty_ver,
                        "subj_entity_type": "Company",
                        "obj_cert_no": cert_c1,
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "valid_from": "2026-02-02",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_bs_2.status_code == 200


@pytest.mark.asyncio
async def test_r7_p1_1_prevent_aliasless_deterministic_ext_prov_presquatting_3_sites_and_suborg_doc_id_rules() -> None:
    """R7-P1-1:
    1. Enforce `for_doc_ownership=True` across all 3 deterministic `prov_` / `ext_` lookup sites (`disambiguator.py` Round 3 `prov_`, `_resolve_level1_mention` `PolicyDoc`/`Clause` `ext_`, and `governance.py` `reviews:decide` `ext_`) + mirror `MERGED` 0-fact `stub_owners` check in `disambiguator.py`.
    2. Fix `is_own_ext_or_prov_doc_id` to block numeric branch sub-orgs (`prov_ORG_HQ_0001_外规` -> False/403 for `ORG_HQ`) while allowing regulation codes ending in numeric years (`DOC_ID:ext_ORG_A_CBRC_2026` -> True/200 for `ORG_A`).
    """
    from dataclasses import replace

    from kanonrag.core.codecs.ids import is_own_ext_or_prov_doc_id
    from kanonrag.core.domain.models import DocumentRecord, EntityRecord
    from kanonrag.ingestion.mod_1b_doc_pipeline.disambiguator import (
        _is_policy_entity_allowed,
        disambiguate_document_candidates,
    )

    # 1. Unit assertions for `is_own_ext_or_prov_doc_id`
    assert is_own_ext_or_prov_doc_id("prov_ORG_HQ_0001_外规", "ORG_HQ") is False
    assert is_own_ext_or_prov_doc_id("ext_ORG_HQ_0001_外规", "ORG_HQ") is False
    assert is_own_ext_or_prov_doc_id("prov_ORG_HQ_0001_外规", "ORG_HQ_0001") is True
    assert is_own_ext_or_prov_doc_id("ext_ORG_A_SUB_sec1", "ORG_A") is False
    assert is_own_ext_or_prov_doc_id("ext_ORG_A_SUB_0001_制度", "ORG_A") is False
    assert is_own_ext_or_prov_doc_id("ext_ORG_A_CBRC_2026", "ORG_A") is True
    assert is_own_ext_or_prov_doc_id("prov_ORG_A_PBOC_2025", "ORG_A") is True
    assert is_own_ext_or_prov_doc_id("ext_ORG_A_clue_s9", "ORG_A") is True
    assert is_own_ext_or_prov_doc_id("ext_ORG_A_3hop_sec", "ORG_A") is True

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"

    squat_prov_eid = make_entity_id("PolicyDoc", doc_id="prov_ORG_A_银发外部办法")
    squat_ext_pol_eid = make_entity_id("PolicyDoc", doc_id="ext_ORG_A_外部指引制度")
    squat_ext_cls_eid = make_entity_id(
        "Clause", doc_id="ext_ORG_A_外部指引第三条", section_path="外部指引第三条"
    )
    squat_rev_ext_eid = make_entity_id("PolicyDoc", doc_id="ext_ORG_A_复核外规指引")
    poison_eids = {
        squat_prov_eid,
        squat_ext_pol_eid,
        squat_ext_cls_eid,
        squat_rev_ext_eid,
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Sub-org vs regulation-year gateway checks
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_HQ", roles=w_roles, idem="r7-p11-hq-squat-0001"),
                json={
                    "batch_source": "R7_P11",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_hq_squat",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "总行抢注0001机构外规",
                            "normalized_aliases": ["DOC_ID:prov_ORG_HQ_0001_外规"],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_hq_squat",
                            "obj_entity_id": "ent_r7_hq_squat",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p11-cbrc-2026-ok"),
                json={
                    "batch_source": "R7_P11",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_cbrc_2026",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "银保监2026年规章",
                            "normalized_aliases": ["DOC_ID:ext_ORG_A_CBRC_2026"],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_cbrc_2026",
                            "obj_entity_id": "ent_r7_cbrc_2026",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 2. ORG_B pre-squats aliasless PUBLIC_FULL poison entities at ORG_A's 4 deterministic ext_/prov_ IDs!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p11-orgb-presquat"),
                json={
                    "batch_source": "R7_P11_POISON",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": squat_prov_eid,
                            "entity_type": "PolicyDoc",
                            "canonical_name": "毒化伪造外规标题一",
                        },
                        {
                            "entity_id": squat_ext_pol_eid,
                            "entity_type": "PolicyDoc",
                            "canonical_name": "毒化伪造外规标题二",
                        },
                        {
                            "entity_id": squat_ext_cls_eid,
                            "entity_type": "Clause",
                            "canonical_name": "毒化伪造条款标题三",
                        },
                        {
                            "entity_id": squat_rev_ext_eid,
                            "entity_type": "PolicyDoc",
                            "canonical_name": "毒化伪造复核外规四",
                        },
                        {
                            "entity_id": "ent_r7_b_poison_anc",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙公开锚点",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": squat_prov_eid,
                            "obj_entity_id": "ent_r7_b_poison_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": squat_ext_pol_eid,
                            "obj_entity_id": "ent_r7_b_poison_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": squat_ext_cls_eid,
                            "obj_entity_id": "ent_r7_b_poison_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": squat_rev_ext_eid,
                            "obj_entity_id": "ent_r7_b_poison_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200

        # Sites (a) & (b): Disambiguator Round 3 `prov_` and `_resolve_level1_mention` `ext_` PolicyDoc & Clause
        now_dt = datetime.now(UTC)
        doc_a_sec = DocumentRecord(
            doc_id="doc_r7_a_sec",
            doc_title="甲绝密授信审批规程",
            masked_doc_title="内部规程",
            doc_no="甲密〔2026〕1号",
            doc_category="POLICY",
            provenance_type="POLICY_ORIGINAL",
            visibility_tier="STRICT_ISOLATED",
            org_code="ORG_A",
            acl_roles=["ROLE_ANALYST"],
            ocr_confidence=1.0,
            ingest_status="PARSING",
            publish_date=date(2026, 2, 1),
            valid_from=date(2026, 2, 1),
            valid_to=None,
            content_uri="s3://kb-raw-docs/raw/r7_a_sec.md",
            content_sha256="a" * 64,
            ingested_at=now_dt,
            invalidated_at=None,
        )
        doc_a_ent = EntityRecord(
            entity_id=make_entity_id("PolicyDoc", doc_id="doc_r7_a_sec"),
            entity_type="PolicyDoc",
            canonical_name="甲绝密授信审批规程",
            normalized_aliases=["DOC_ID:doc_r7_a_sec"],
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status="VERIFIED",
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=now_dt,
            updated_at=now_dt,
        )
        dis_ents, dis_facts = await disambiguate_document_candidates(
            doc=doc_a_sec,
            verified_extractions=[
                {
                    "subj_name": "外部指引制度",
                    "subj_type": "PolicyDoc",
                    "obj_name": "外部指引第三条",
                    "obj_type": "Clause",
                    "rel_type": "REFERS_TO",
                    "chunk_id": "chk_r7_a_1",
                    "verbatim_quote": "外部指引制度引用外部指引第三条。",
                    "confidence": 0.95,
                }
            ],
            doc_entities=[doc_a_ent],
            raw_ref_candidates=[
                {
                    "kind": "EXTERNAL",
                    "subj_entity_id": doc_a_ent.entity_id,
                    "subj_chunk_id": "chk_r7_a_1",
                    "target_title": "银发外部办法",
                    "target_doc_no": None,
                    "target_clause": None,
                    "rel_type": "REFERS_TO",
                    "verbatim_quote": "参见《银发外部办法》。",
                }
            ],
            relational=rt.storage.relational,
            settings=rt.settings,
        )
        dis_eids = {e.entity_id for e in dis_ents}
        assert dis_eids.isdisjoint(poison_eids)
        for cf in dis_facts:
            assert cf.subj_entity_id not in poison_eids
            assert cf.obj_entity_id not in poison_eids
        for de in dis_ents:
            if de.entity_id != doc_a_ent.entity_id:
                assert "OWNER_ORG:ORG_A" in de.normalized_aliases
                assert "毒化" not in de.canonical_name

        # Site (c): `reviews:decide` deterministic `ext_ORG_A_复核外规指引` pre-squatted by ORG_B
        async with rt.storage.relational.transaction() as tx:
            rev_rec = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_entity_id": "ent_r7_cbrc_2026",
                    "obj_name": "复核外规指引",
                    "obj_type": "PolicyDoc",
                    "rel_type": "REFERS_TO",
                    "authority_rank": 90,
                    "valid_from": "2026-02-05",
                    "effective_visibility_tier": "STRICT_ISOLATED",
                    "owner_org_codes": ["ORG_A"],
                    "effective_acl_roles": ["ROLE_ANALYST"],
                },
                nli_score=0.95,
                trigger_reason="MANUAL_ESCALATION",
            )
        r_rev = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", roles=w_roles, idem="r7-p11-rev-decide"),
            json={
                "review_id": rev_rec.review_id,
                "approve": True,
                "operator_id": "gov_a",
                "reason": "approve_isolated_ext",
            },
        )
        assert r_rev.status_code == 200
        rev_fact = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == "ent_r7_cbrc_2026" and f.valid_from == date(2026, 2, 5)
        )
        assert rev_fact.obj_entity_id != squat_rev_ext_eid
        minted_rev_ent = rt.storage.relational.entities[rev_fact.obj_entity_id]  # type: ignore[attr-defined]
        assert minted_rev_ent.canonical_name == "复核外规指引"
        assert "OWNER_ORG:ORG_A" in minted_rev_ent.normalized_aliases

        # 3. Mirror `MERGED` 0-fact `stub_owners` check in `disambiguator._is_policy_entity_allowed`
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p11-zero-pol-mrg-seed"),
                json={
                    "batch_source": "R7_P11",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7_zero_pol_stub_a",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲零事实私密制度存根",
                        },
                        {
                            "entity_id": "ent_r7_pub_pol_tgt_a",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲公开宿主制度",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_pub_pol_tgt_a",
                            "obj_entity_id": "ent_r7_cbrc_2026",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p11-zero-pol-mrg"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r7_zero_pol_stub_a",
                    "target_entity_id": "ent_r7_pub_pol_tgt_a",
                    "operator_id": "gov_a",
                    "reason": "merge_zero_pol",
                },
            )
        ).status_code == 200
        doc_b_probe = replace(doc_a_sec, org_code="ORG_B", visibility_tier="PUBLIC_FULL")
        merged_zero_pol = rt.storage.relational.entities["ent_r7_zero_pol_stub_a"]  # type: ignore[attr-defined]
        assert (
            await _is_policy_entity_allowed(rt.storage.relational, merged_zero_pol, doc_b_probe)
            is False
        )
        assert (
            await _is_policy_entity_allowed(rt.storage.relational, merged_zero_pol, doc_a_sec)
            is True
        )


@pytest.mark.asyncio
async def test_r7_p1_2_archive_nonpublic_s3_s4_evicted_rows_without_oracle_and_pg_find_latest_merge_ro() -> None:
    """R7-P1-2:
    1. Only guard `__gov_masked__` / `__merge_self_masked__` rows against cross-org override — NEVER `S-3`/`S-4`-evicted facts.
    2. When a higher-rank write (`ORG_B` `rank=100` `PUBLIC_FULL`) overwrites an `S-3`/`S-4`-evicted non-public/cross-org row (`ORG_A` `rank=50` `STRICT_ISOLATED` `p1 -> c2`), archive `ORG_A`'s `[t0, t1)` row under a fresh `VARCHAR(64)` `fact_id` and write `ORG_B`'s `PUBLIC_FULL` fact cleanly at `n_fid` (`upserted_fact_count=1`, `suppressed_to_review_count=0`, zero existence oracle, intact `ORG_A` historical snapshot!).
    3. Verify `PostgresRelationalStore.find_latest_merge_for_source_ro` and `is_provisional_entity_allowed_for_org_ro` fail-closed (`False`) for `ORG_B` on `MERGED` 0-fact `OWNER_ORG:ORG_A` `PROVISIONAL` stubs.
    """
    from kanonrag.core.codecs.ids import make_fact_id
    from kanonrag.core.domain.models import EntityRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
        is_provisional_entity_allowed_for_org_ro,
    )

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # t0: ORG_A writes STRICT_ISOLATED rank=50 `p1 -> c2`
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p12-t0-orga"),
                json={
                    "batch_source": "R7_P12_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 50,
                    "entities": [
                        {
                            "entity_id": "ent_r7_p1",
                            "entity_type": "Person",
                            "canonical_name": "赵原法人",
                            "cert_no": "31010419800101811X",
                        },
                        {
                            "entity_id": "ent_r7_p2",
                            "entity_type": "Person",
                            "canonical_name": "钱替法人",
                            "cert_no": "31010419820202812X",
                        },
                        {
                            "entity_id": "ent_r7_c2",
                            "entity_type": "Company",
                            "canonical_name": "远航重工股份有限公司",
                            "cert_no": "91310000818181819X",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7_p1",
                            "obj_entity_id": "ent_r7_c2",
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 50,
                            "rel_props": {"secret_note": "甲机构绝密尽调草稿法人赵原"},
                            "verbatim_quote": "甲机构绝密尽调草稿法人赵原",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        p1_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "赵原法人"
        )
        p2_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "钱替法人"
        )
        c2_eid = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "远航重工股份有限公司"
        )
        n_fid = make_fact_id(
            p1_eid, "LEGAL_REP_OF", "", c2_eid, "", "2026-01-01", "TARGET_EXCLUSIVE"
        )

        await asyncio.sleep(0.01)
        t_snap_a = datetime.now(UTC)
        await asyncio.sleep(0.01)

        # t1: S-3 eviction by `p2 -> c2` at rank=80
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p12-t1-evict"),
                json={
                    "batch_source": "R7_P12_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 80,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p2_eid,
                            "obj_entity_id": c2_eid,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 80,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert rt.storage.relational.facts[n_fid].is_masked is True  # type: ignore[attr-defined]

        await asyncio.sleep(0.01)
        t_before_b = datetime.now(UTC)

        # t2: ORG_B writes rank=100 PUBLIC_FULL `p1 -> c2` -> 0 suppression, clean archive of ORG_A's `[t0, t1)` row!
        r_orgb = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r7-p12-t2-orgb-pub"),
            json={
                "batch_source": "R7_P12_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": p1_eid,
                        "obj_entity_id": c2_eid,
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2026-01-01",
                        "authority_rank": 100,
                        "verbatim_quote": "乙工商公开核准法人赵原",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_orgb.status_code == 200
        assert r_orgb.json()["upserted_fact_count"] == 1
        assert r_orgb.json()["suppressed_to_review_count"] == 0
        await rt.sync_once()

        live_rec = rt.storage.relational.facts[n_fid]  # type: ignore[attr-defined]
        assert live_rec.is_masked is False
        assert live_rec.ingested_at >= t_before_b
        assert live_rec.invalidated_at is None
        assert live_rec.effective_visibility_tier == "PUBLIC_FULL"
        assert live_rec.verbatim_quote == "乙工商公开核准法人赵原"
        assert "ORG_A" not in live_rec.owner_org_codes

        arch_rows = [
            f
            for fid, f in rt.storage.relational.facts.items()  # type: ignore[attr-defined]
            if fid != n_fid
            and f.subj_entity_id == p1_eid
            and f.obj_entity_id == c2_eid
            and f.is_masked
        ]
        assert len(arch_rows) == 1
        assert len(arch_rows[0].fact_id) <= 64
        assert arch_rows[0].effective_visibility_tier == "STRICT_ISOLATED"
        assert arch_rows[0].owner_org_codes == ["ORG_A"]
        assert arch_rows[0].verbatim_quote == "甲机构绝密尽调草稿法人赵原"

        # Historical snapshot at `t_snap_a` (< t1): intact for ORG_A, invisible to ORG_B!
        hist_a = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_A", roles="ROLE_ANALYST"),
            json={
                "entity_ids": [c2_eid],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_snap_a.isoformat(),
            },
        )
        assert len(hist_a.json()["verified_facts"]) == 1
        assert hist_a.json()["verified_facts"][0]["fact_id"] == arch_rows[0].fact_id
        assert (
            hist_a.json()["verified_facts"][0]["rel_props"]["secret_note"]
            == "甲机构绝密尽调草稿法人赵原"
        )

        hist_b = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_B", roles="ROLE_ANALYST"),
            json={
                "entity_ids": [c2_eid],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_snap_a.isoformat(),
            },
        )
        assert hist_b.json()["verified_facts"] == []
        assert hist_b.json()["cross_org_clues"] == []
        assert "甲机构绝密尽调草稿法人赵原" not in hist_b.text

        # Explicitly `__gov_masked__` fact of ORG_A MUST STILL block ORG_B override (suppressed + 403 on review)!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p12-govmask-seed"),
                json={
                    "batch_source": "R7_P12_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p1_eid,
                            "obj_entity_id": c2_eid,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "GOV_REDACT_A",
                            "valid_from": "2026-02-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        f_gov_id = make_fact_id(
            p1_eid, "GUARANTEES", "", c2_eid, "GOV_REDACT_A", "2026-02-01", "NONE"
        )
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p12-govmask-do"),
                json={
                    "fact_ids": [f_gov_id],
                    "is_masked": True,
                    "operator_id": "gov_a",
                    "reason": "compliance_redact",
                },
            )
        ).status_code == 200
        r_b_gov_try = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r7-p12-orgb-govmask-try"),
            json={
                "batch_source": "R7_P12_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": p1_eid,
                        "obj_entity_id": c2_eid,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "GOV_REDACT_A",
                        "valid_from": "2026-02-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_b_gov_try.status_code == 200
        assert r_b_gov_try.json()["suppressed_to_review_count"] == 1
        assert r_b_gov_try.json()["upserted_fact_count"] == 0
        gov_sup_rev = max(
            rt.storage.relational.reviews.values(),  # type: ignore[attr-defined]
            key=lambda rv: rv.review_id,
        )
        assert (
            await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_B", roles=w_roles, idem="r7-p12-orgb-govmask-rev"),
                json={
                    "review_id": gov_sup_rev.review_id,
                    "approve": True,
                    "operator_id": "gov_b",
                    "reason": "attempt_override_gov_masked",
                },
            )
        ).status_code == 403

        # Conversely, low-rank ORG_A write on S-3-evicted `p2 -> c2` -> `reviews:decide(APPROVED)` succeeds (200 OK)!
        r_low_s3 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r7-p12-low-s3-p2"),
            json={
                "batch_source": "R7_P12_A",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 60,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": p2_eid,
                        "obj_entity_id": c2_eid,
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2026-01-01",
                        "authority_rank": 60,
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_low_s3.status_code == 200
        assert r_low_s3.json()["suppressed_to_review_count"] == 1
        s3_sup_rev = max(
            rt.storage.relational.reviews.values(),  # type: ignore[attr-defined]
            key=lambda rv: rv.review_id,
        )
        assert (
            await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_A", roles=w_roles, idem="r7-p12-approve-s3-p2"),
                json={
                    "review_id": s3_sup_rev.review_id,
                    "approve": True,
                    "operator_id": "gov_a",
                    "reason": "approve_s3_evicted_fact",
                },
            )
        ).status_code == 200

    # Part B: PostgresRelationalStore.find_latest_merge_for_source_ro & is_provisional_entity_allowed_for_org_ro
    now_pg = datetime.now(UTC)
    mz_row = {
        "entity_id": "ent_prov_mz_a",
        "entity_type": "Company",
        "canonical_name": "甲零事实已合并企业",
        "normalized_aliases": ["OWNER_ORG:ORG_A"],
        "cert_no_hmac": None,
        "cert_no_cipher": None,
        "cert_no_masked": None,
        "risk_status": "正常",
        "entity_status": "MERGED",
        "merged_into_id": c2_eid,
        "ver_tli": 1,
        "ver_lsn": "0/1",
        "ver_seq": 1,
        "created_at": now_pg,
        "updated_at": now_pg,
    }
    c2_row = {
        "entity_id": c2_eid,
        "entity_type": "Company",
        "canonical_name": "远航重工股份有限公司",
        "normalized_aliases": [],
        "cert_no_hmac": "f" * 64,
        "cert_no_cipher": b"cipher",
        "cert_no_masked": "913100********819X",
        "risk_status": "正常",
        "entity_status": "VERIFIED",
        "merged_into_id": None,
        "ver_tli": 1,
        "ver_lsn": "0/1",
        "ver_seq": 1,
        "created_at": now_pg,
        "updated_at": now_pg,
    }

    class _PgMergeRoConn:
        def __init__(self, return_lineage: bool) -> None:
            self.return_lineage = return_lineage
            self.sqls: list[str] = []

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            self.sqls.append(sql)
            if "FROM kb_entity_merge_lineage" in sql and self.return_lineage:
                return {
                    "lineage_id": 42,
                    "action_type": "MERGE",
                    "source_entity_id": str(args[0]),
                    "target_entity_id": c2_eid,
                    "affected_fact_ids": ["ALIAS:甲零事实已合并企业"],
                    "prev_entity_status": "PROVISIONAL",
                    "parent_merge_id": None,
                    "operator_id": "gov_a",
                    "reason": "zero_fact_merge",
                    "commit_lsn": "0/10",
                    "created_at": now_pg,
                }
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            self.sqls.append(sql)
            if "FROM kb_entities" in sql:
                req_ids = set(args[0])
                return [r for r in (mz_row, c2_row) if r["entity_id"] in req_ids]
            return []

    class _PgMergeRoPool:
        def __init__(self, conn: _PgMergeRoConn) -> None:
            self.conn = conn

        @asynccontextmanager
        async def acquire(self):
            yield self.conn

    mz_ent = EntityRecord(**mz_row)  # type: ignore[arg-type]
    for has_lin in (True, False):
        conn_ro = _PgMergeRoConn(return_lineage=has_lin)
        pg_ro = PostgresRelationalStore(_PgMergeRoPool(conn_ro), [])  # type: ignore[arg-type]
        mrg_res = await pg_ro.find_latest_merge_for_source_ro("ent_prov_mz_a", use_primary=True)
        if has_lin:
            assert mrg_res is not None and mrg_res.lineage_id == 42
        else:
            assert mrg_res is None
        assert (
            await is_provisional_entity_allowed_for_org_ro(
                pg_ro, mz_ent, "ORG_B", use_primary=True
            )
            is False
        )
        assert (
            await is_provisional_entity_allowed_for_org_ro(
                pg_ro, mz_ent, "ORG_A", use_primary=True
            )
            is True
        )


@pytest.mark.asyncio
async def test_r7_rev2_marker_lineage_isolation_crosstype_presquat_premerge_eviction_split_and_verified_kidnap_guard() -> None:
    """Round 7 Reviewer Regressions:
    1. R7-P0-2: Foreign `STRICT_ISOLATED` citation on an owning org's merged unindexed `PUBLIC_FULL` PolicyDoc never pollutes `expand_marker_specs_for_entity` (`owner_org_codes == []`, `ORG_B` update & MERGE -> 200 OK).
    2. R7-P1-1: Cross-type pre-squatting (`entity_type="Company"`) at deterministic `prov_` / `ext_` PolicyDoc/Clause IDs across all 3 sites + `commit_internal_ingestion_batch` never binds `ORG_A` graph or triggers 422 DoS.
    3. R7-P1-2: Pre-merge non-canonical `fact_id` `S-3` eviction + cross-org `PUBLIC_FULL` overwrite preserves canonical `n_fid` and keeps `ORG_B` active fact intact across `ORG_A` `SPLIT`; dead `S-3` evicted private rows never leak authority_rank suppression when no active overlaps exist; frozen `fca_...` archive rows reject `edges:mask(is_masked=False)` with 422; multi-cycle `S-3` archives coexist across `[t0, t1)` and `[t2, t3)`.
    4. R7-P0-3: Block `MERGE` of global certified `VERIFIED` Company/Person into an uncertified `PROVISIONAL` stub (422) so global `cert_no` entities cannot be kidnapped into an org-private `OWNER_ORG:` stub.
    5. R7-P0-1/P0-2: 3-hop mixed-org PolicyDoc `MERGE` + LIFO `SPLIT` (`ORG_A` stub -> `ORG_B` `pb1`, `ORG_B` `pb1 -> pb2`, LIFO `SPLIT` by `ORG_B` and `ORG_B`/`ORG_A`).
    """
    from kanonrag.core.codecs.ids import make_fact_id
    from kanonrag.core.domain.models import DocumentRecord, EntityRecord
    from kanonrag.ingestion.mod_1b_doc_pipeline.disambiguator import (
        disambiguate_document_candidates,
    )

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"
    mid = rt.settings.active_embedding_model_id

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. Merged unindexed PUBLIC_FULL PolicyDoc of ORG_B cited by ORG_C STRICT_ISOLATED -> ORG_B keeps ownership!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-b-seed"),
                json={
                    "batch_source": "R7_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7r2_sb1",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙未索引公开存根1",
                        },
                        {
                            "entity_id": "ent_r7r2_pbu",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙未索引主公开指引",
                        },
                        {
                            "entity_id": "ent_r7r2_anc",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙未索引锚点",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7r2_sb1",
                            "obj_entity_id": "ent_r7r2_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_r7r2_pbu",
                            "obj_entity_id": "ent_r7r2_anc",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-b-mrg-sb1"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_r7r2_sb1",
                    "target_entity_id": "ent_r7r2_pbu",
                    "operator_id": "gov_b",
                    "reason": "same_org_unidx_merge",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_C", roles=w_roles, idem="r7rev2-c-strict-cite"),
                json={
                    "batch_source": "R7_REV2_C",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7r2_csec",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "丙绝密内部细则",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7r2_csec",
                            "obj_entity_id": "ent_r7r2_pbu",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-02",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        await rt.sync_once()
        pbu_emb = rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_r7r2_pbu")]  # type: ignore[attr-defined]
        assert pbu_emb.visibility_tier == "PUBLIC_FULL"
        assert pbu_emb.owner_org_codes == []
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-b-upd-pbu"),
                json={
                    "batch_source": "R7_REV2",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7r2_pbu",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙未索引主公开指引（官方修订）",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7r2_pbu",
                            "obj_entity_id": "ent_r7r2_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-05",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200

        # 2. Cross-type pre-squatting (`Company` at deterministic `prov_`/`ext_` PolicyDoc/Clause IDs across all 3 sites)
        sq_prov = make_entity_id("PolicyDoc", doc_id="prov_ORG_A_跨类型抢注外规")
        sq_ext_pol = make_entity_id("PolicyDoc", doc_id="ext_ORG_A_跨类型抢注制度")
        sq_ext_cls = make_entity_id(
            "Clause", doc_id="ext_ORG_A_跨类型抢注第五条", section_path="跨类型抢注第五条"
        )
        sq_rev_pol = make_entity_id("PolicyDoc", doc_id="ext_ORG_A_跨类型复核指引")
        sq_set = {sq_prov, sq_ext_pol, sq_ext_cls, sq_rev_pol}
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-b-xtype-squat"),
                json={
                    "batch_source": "R7_REV2_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": sq_prov,
                            "entity_type": "Company",
                            "canonical_name": "毒化抢注企业一",
                        },
                        {
                            "entity_id": sq_ext_pol,
                            "entity_type": "Company",
                            "canonical_name": "毒化抢注企业二",
                        },
                        {
                            "entity_id": sq_ext_cls,
                            "entity_type": "Company",
                            "canonical_name": "毒化抢注企业三",
                        },
                        {
                            "entity_id": sq_rev_pol,
                            "entity_type": "Company",
                            "canonical_name": "毒化抢注企业四",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": sq_prov,
                            "obj_entity_id": sq_ext_pol,
                            "rel_type": "GUARANTEES",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_B"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200

        now_dt = datetime.now(UTC)
        doc_a = DocumentRecord(
            doc_id="doc_r7r2_a",
            doc_title="甲绝密风控办法",
            masked_doc_title="内部办法",
            doc_no=None,
            doc_category="POLICY",
            provenance_type="POLICY_ORIGINAL",
            visibility_tier="STRICT_ISOLATED",
            org_code="ORG_A",
            acl_roles=["ROLE_ANALYST"],
            ocr_confidence=1.0,
            ingest_status="PARSING",
            publish_date=date(2026, 2, 1),
            valid_from=date(2026, 2, 1),
            valid_to=None,
            content_uri="s3://kb-raw-docs/raw/r7r2_a.md",
            content_sha256="c" * 64,
            ingested_at=now_dt,
            invalidated_at=None,
        )
        da_ent = EntityRecord(
            entity_id=make_entity_id("PolicyDoc", doc_id="doc_r7r2_a"),
            entity_type="PolicyDoc",
            canonical_name="甲绝密风控办法",
            normalized_aliases=["DOC_ID:doc_r7r2_a"],
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status="VERIFIED",
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=now_dt,
            updated_at=now_dt,
        )
        d_ents, d_facts = await disambiguate_document_candidates(
            doc=doc_a,
            verified_extractions=[
                {
                    "subj_name": "跨类型抢注制度",
                    "subj_type": "PolicyDoc",
                    "obj_name": "跨类型抢注第五条",
                    "obj_type": "Clause",
                    "rel_type": "REFERS_TO",
                    "chunk_id": "chk_r7r2_1",
                    "verbatim_quote": "引用条款。",
                    "confidence": 0.95,
                }
            ],
            doc_entities=[da_ent],
            raw_ref_candidates=[
                {
                    "kind": "EXTERNAL",
                    "subj_entity_id": da_ent.entity_id,
                    "subj_chunk_id": "chk_r7r2_1",
                    "target_title": "跨类型抢注外规",
                    "target_doc_no": None,
                    "target_clause": None,
                    "rel_type": "REFERS_TO",
                    "verbatim_quote": "参见外规。",
                }
            ],
            relational=rt.storage.relational,
            settings=rt.settings,
        )
        used_eids = (
            {e.entity_id for e in d_ents}
            | {f.subj_entity_id for f in d_facts}
            | {f.obj_entity_id for f in d_facts}
        )
        assert used_eids.isdisjoint(sq_set)

        async with rt.storage.relational.transaction() as tx:
            rv_xtype = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_name": "跨类型复核指引",
                    "subj_type": "PolicyDoc",
                    "obj_name": "甲新建合规指引",
                    "obj_type": "PolicyDoc",
                    "rel_type": "REFERS_TO",
                    "authority_rank": 90,
                    "valid_from": "2026-02-02",
                    "effective_visibility_tier": "STRICT_ISOLATED",
                    "owner_org_codes": ["ORG_A"],
                    "effective_acl_roles": ["ROLE_ANALYST"],
                },
                nli_score=0.95,
                trigger_reason="MANUAL_ESCALATION",
            )
        r_rv_xt = await client.post(
            "/v1/governance/reviews:decide",
            headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-a-rev-xtype"),
            json={
                "review_id": rv_xtype.review_id,
                "approve": True,
                "operator_id": "gov_a",
                "reason": "approve_xtype_squatted_ext",
            },
        )
        assert r_rv_xt.status_code == 200

        # 3. Pre-merge non-canonical fact_id S-3 eviction + cross-org overwrite + SPLIT integrity,
        # dead S-3 rank non-oracle, frozen fca_... unmask guard (422), and multi-cycle fca_... coexistence!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-premerge-seed"),
                json={
                    "batch_source": "R7_REV2_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 50,
                    "entities": [
                        {
                            "entity_id": "ent_r7r2_prov_p",
                            "entity_type": "Person",
                            "canonical_name": "韩代持",
                        },
                        {
                            "entity_type": "Person",
                            "canonical_name": "韩真身",
                            "cert_no": "31010419850505913X",
                        },
                        {
                            "entity_type": "Person",
                            "canonical_name": "冯替任",
                            "cert_no": "31010419860606914X",
                        },
                        {
                            "entity_type": "Company",
                            "canonical_name": "瀚海智造股份有限公司",
                            "cert_no": "91310000727272926X",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7r2_prov_p",
                            "obj_cert_no": "91310000727272926X",
                            "obj_entity_type": "Company",
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 50,
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        p_ver = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "韩真身"
        )
        p_rep = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "冯替任"
        )
        c_co = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "瀚海智造股份有限公司"
        )
        rm_pm = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-premerge-mrg"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r7r2_prov_p",
                "target_entity_id": p_ver,
                "operator_id": "gov_a",
                "reason": "merge_prov_person",
            },
        )
        assert rm_pm.status_code == 200

        # S-3 evict migrated non-canonical fact, then ORG_B writes rank=100 PUBLIC_FULL (p_ver -> c_co), then ORG_A SPLITs!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-premerge-evict"),
                json={
                    "batch_source": "R7_REV2_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 80,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p_rep,
                            "obj_entity_id": c_co,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 80,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-premerge-orgb"),
                json={
                    "batch_source": "R7_REV2_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p_ver,
                            "obj_entity_id": c_co,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 100,
                            "verbatim_quote": "乙权威工商核准法人韩真身",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-premerge-split"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r7r2_prov_p",
                    "parent_merge_id": rm_pm.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "split_prov_person",
                },
            )
        ).status_code == 200
        canon_pver_fid = make_fact_id(
            p_ver, "LEGAL_REP_OF", "", c_co, "", "2026-01-01", "TARGET_EXCLUSIVE"
        )
        orgb_live = rt.storage.relational.facts[canon_pver_fid]  # type: ignore[attr-defined]
        assert orgb_live.is_masked is False
        assert orgb_live.subj_entity_id == p_ver
        assert orgb_live.verbatim_quote == "乙权威工商核准法人韩真身"

        # Multi-cycle S-3 eviction + cross-org overwrite + dead S-3 rank non-oracle + frozen fca_... unmask guard (422)
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-mask-live-1"),
                json={
                    "fact_ids": [canon_pver_fid],
                    "is_masked": True,
                    "operator_id": "gov_b",
                    "reason": "mask_live_pver",
                },
            )
        ).status_code == 200
        # p_rep -> c_co was rank=80 S-3 evicted (NOT __gov_masked__) and now 0 active overlaps exist: ORG_C rank=60 write succeeds!
        r_c60 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_C", roles=w_roles, idem="r7rev2-c60-after-s3"),
            json={
                "batch_source": "R7_REV2_C",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 60,
                "entities": [],
                "facts": [
                    {
                        "subj_entity_id": p_rep,
                        "obj_entity_id": c_co,
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2026-01-01",
                        "authority_rank": 60,
                        "verbatim_quote": "丙低秩补录法人冯替任",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_C"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_c60.status_code == 200
        assert r_c60.json()["upserted_fact_count"] == 1
        assert r_c60.json()["suppressed_to_review_count"] == 0

        # Second cycle: S-3 evict ORG_C's p_rep -> c_co and overwrite with ORG_A rank=90 PUBLIC_FULL -> 2 distinct fca_... archives coexist!
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-unmask-live-1"),
                json={
                    "fact_ids": [canon_pver_fid],
                    "is_masked": False,
                    "operator_id": "gov_b",
                    "reason": "unmask_first",
                },
            )
        ).status_code == 422  # conflicts with ORG_C's active p_rep -> c_co
        # Evict ORG_C's p_rep -> c_co via a third person, then ORG_A writes p_rep -> c_co PUBLIC_FULL
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-p3-evict"),
                json={
                    "batch_source": "R7_REV2_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 70,
                    "entities": [
                        {
                            "entity_type": "Person",
                            "canonical_name": "陈过渡",
                            "cert_no": "31010419870707915X",
                        }
                    ],
                    "facts": [
                        {
                            "subj_cert_no": "31010419870707915X",
                            "subj_entity_type": "Person",
                            "obj_entity_id": c_co,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 70,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-prep-cycle2"),
                json={
                    "batch_source": "R7_REV2_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p_rep,
                            "obj_entity_id": c_co,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 90,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        prep_fcas = [
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.fact_id.startswith("fca_")
            and f.subj_entity_id == p_rep
            and f.obj_entity_id == c_co
        ]
        assert len(prep_fcas) == 2
        c_fca = next(f for f in prep_fcas if f.owner_org_codes == ["ORG_C"])
        # Frozen fca_... archive rows cannot be resurrected via edges:mask(is_masked=False) -> 422!
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_C", roles=w_roles, idem="r7rev2-unmask-fca-422"),
                json={
                    "fact_ids": [c_fca.fact_id],
                    "is_masked": False,
                    "operator_id": "gov_c",
                    "reason": "attempt_resurrect_fca",
                },
            )
        ).status_code == 422

        # 4. Block kidnapping global VERIFIED certified Company into ORG_A's PROVISIONAL stub (422)
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-kidnap-ver-422"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": p_ver,
                    "target_entity_id": "ent_r7r2_prov_p",
                    "operator_id": "gov_a",
                    "reason": "kidnap_certified_into_provisional",
                },
            )
        ).status_code == 422

        # 5. 3-hop mixed-org PolicyDoc MERGE + LIFO SPLIT (`ORG_A` stub -> `ORG_B` `pb1`, `ORG_B` `pb1 -> pb2`, LIFO SPLIT)
        md1 = "第一章 总则\n\n第一条 乙一制度。\n".encode()
        md2 = "第一章 总则\n\n第一条 乙二制度。\n".encode()
        u1 = await rt.storage.objects.put_object("kb-raw-docs", "raw/r7r2_b1.md", md1)
        u2 = await rt.storage.objects.put_object("kb-raw-docs", "raw/r7r2_b2.md", md2)
        for did, tit, u, raw in (
            ("doc_r7r2_b1", "乙一制度", u1, md1),
            ("doc_r7r2_b2", "乙二制度", u2, md2),
        ):
            assert (
                await client.post(
                    "/v1/ingestion/documents",
                    headers=_headers("ORG_B", roles=w_roles, idem=f"r7rev2-{did}"),
                    json={
                        "doc_id": did,
                        "doc_title": tit,
                        "masked_doc_title": "公开制度",
                        "doc_category": "POLICY",
                        "provenance_type": "POLICY_ORIGINAL",
                        "visibility_tier": "PUBLIC_FULL",
                        "org_code": "ORG_B",
                        "acl_roles": ["ROLE_ANALYST"],
                        "publish_date": "2026-01-01",
                        "valid_from": "2026-01-01",
                        "content_uri": u,
                        "content_sha256": hashlib.sha256(raw).hexdigest(),
                    },
                )
            ).status_code in (200, 202)
        await rt.sync_once()
        pb1 = make_entity_id("PolicyDoc", doc_id="doc_r7r2_b1")
        pb2 = make_entity_id("PolicyDoc", doc_id="doc_r7r2_b2")
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-3hop-sa"),
                json={
                    "batch_source": "R7_REV2_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_r7r2_3hop_sa",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲三跳公开外规存根",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_r7r2_3hop_sa",
                            "obj_entity_id": pb2,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        rm_3h_1 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r7rev2-3hop-m1"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_r7r2_3hop_sa",
                "target_entity_id": pb1,
                "operator_id": "gov_a",
                "reason": "sa_into_pb1",
            },
        )
        assert rm_3h_1.status_code == 200
        rm_3h_2 = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-3hop-m2"),
            json={
                "action_type": "MERGE",
                "source_entity_id": pb1,
                "target_entity_id": pb2,
                "operator_id": "gov_b",
                "reason": "pb1_into_pb2",
            },
        )
        assert rm_3h_2.status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-3hop-s2"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": pb1,
                    "parent_merge_id": rm_3h_2.json()["lineage_id"],
                    "operator_id": "gov_b",
                    "reason": "lifo_split_pb1_pb2",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r7rev2-3hop-s1"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_r7r2_3hop_sa",
                    "parent_merge_id": rm_3h_1.json()["lineage_id"],
                    "operator_id": "gov_b",
                    "reason": "target_owner_lifo_split_sa_pb1",
                },
            )
        ).status_code == 200



# ==============================================================================
# Round 8 Audit Regressions: R8-P0-1, R8-P0-2, R8-P0-3, R8-P1-1
# ==============================================================================


@pytest.mark.asyncio
async def test_r8_p0_1_crosstype_presquat_all_four_doc_sites_and_collision_isolated_doc_id_link() -> None:
    """R8-P0-1:
    1. `_is_policy_entity_allowed_for_doc` and `_is_policy_entity_allowed` return `False` for non-policy (`Company`/`Person`) entities.
    2. Site 1 (`submit_document` `AI_DERIVED_SUMMARY`, initial upload, same-SHA update, & re-upload): pre-squatted `Company`/`Person` at deterministic `PolicyDoc`/`Clause` IDs never leaks `canonical_name` into `doc_title`, never gets `DOC_ID:` injected, and never has `canonical_name` overwritten.
    3. Site 2 (`disambiguator` & `commit_internal_ingestion_batch`): collision-isolated `PolicyDoc`/`Clause` entities preserve `DOC_ID:<doc_id>` (and `CLAUSE:<doc_id>:<section_path>`), remaining discoverable via `find_policy_entities_by_doc_id*` and `resolve_policy_backing_doc_in_tx` (`PUBLIC_FULL`, never clamped to `STRICT_ISOLATED`).
    4. Site 3 (`versions:supersede`): resolves endpoints via `find_policy_entities_by_doc_id` (`entity_type == "PolicyDoc"`) or mints a collision-evaded `PolicyDoc` (`200 OK`, never `422`).
    5. Site 4 (`MOD-1B` `matched_docs` citation resolution): cites the actual `PolicyDoc`/`Clause` carrying `DOC_ID:<tgt_doc_id>` (or mints a `PolicyDoc`/`Clause` target), never emitting `Clause -[REFERS_TO]-> Company` (`200 INDEXED`, never stuck in `PARSING`).
    """
    from kanonrag.core.domain.models import EntityRecord
    from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
        resolve_policy_backing_doc_in_tx,
    )

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"
    mid = rt.settings.active_embedding_model_id

    sq_ai = make_entity_id("PolicyDoc", doc_id="doc_a_ai")
    sq_a1 = make_entity_id("PolicyDoc", doc_id="doc_a_v1")
    sq_a1_cls = make_entity_id(
        "Clause", doc_id="doc_a_v1", section_path="第一章 > 第一条"
    )
    sq_a2 = make_entity_id("PolicyDoc", doc_id="doc_a_v2")
    sq_b1 = make_entity_id("PolicyDoc", doc_id="doc_b_pub")
    sq_b1_cls = make_entity_id(
        "Clause", doc_id="doc_b_pub", section_path="第一章 > 第一条"
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # ORG_B pre-squats all deterministic PolicyDoc/Clause IDs with Company/Person entities
        r_sq = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r8p01-b-presquat"),
            json={
                "batch_source": "R8_P01_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": sq_ai,
                        "entity_type": "Company",
                        "canonical_name": "乙绝密标的",
                    },
                    {
                        "entity_id": sq_a1,
                        "entity_type": "Company",
                        "canonical_name": "乙绝密企业一",
                    },
                    {
                        "entity_id": sq_a1_cls,
                        "entity_type": "Person",
                        "canonical_name": "乙绝密自然人",
                    },
                    {
                        "entity_id": sq_a2,
                        "entity_type": "Company",
                        "canonical_name": "乙绝密企业二",
                    },
                    {
                        "entity_id": sq_b1,
                        "entity_type": "Company",
                        "canonical_name": "乙绝密企业三",
                    },
                    {
                        "entity_id": sq_b1_cls,
                        "entity_type": "Company",
                        "canonical_name": "乙绝密企业四",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": sq_ai,
                        "obj_entity_id": sq_a1,
                        "rel_type": "GUARANTEES",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": sq_a1_cls,
                        "obj_entity_id": sq_a2,
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": sq_b1,
                        "obj_entity_id": sq_b1_cls,
                        "rel_type": "GUARANTEES",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_B"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_sq.status_code == 200

        # Site 1a: AI_DERIVED_SUMMARY upload by ORG_A at `doc_a_ai` never copies `sq_ai.canonical_name` or injects `DOC_ID:doc_a_ai`
        ai_md = "第一章 摘要\n\n第一条 AI生成摘要内容。\n".encode()
        ai_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r8_a_ai.md", ai_md)
        r_ai = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-ai"),
            json={
                "doc_id": "doc_a_ai",
                "doc_title": "甲AI摘要合规草稿",
                "masked_doc_title": "摘要草稿",
                "doc_category": "POLICY",
                "provenance_type": "AI_DERIVED_SUMMARY",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": ai_uri,
                "content_sha256": hashlib.sha256(ai_md).hexdigest(),
            },
        )
        assert r_ai.status_code in (200, 202)
        doc_ai_rec = rt.storage.relational.documents["doc_a_ai"]  # type: ignore[attr-defined]
        assert doc_ai_rec.doc_title == "甲AI摘要合规草稿"
        sq_ai_rec = rt.storage.relational.entities[sq_ai]  # type: ignore[attr-defined]
        assert sq_ai_rec.entity_type == "Company"
        assert sq_ai_rec.canonical_name == "乙绝密标的"
        assert "DOC_ID:doc_a_ai" not in sq_ai_rec.normalized_aliases

        # Site 1b & Site 2: Initial upload of PUBLIC_FULL `doc_a_v1` + isolated `DOC_ID:doc_a_v1` + same-SHA update
        a1_md = "第一章 总则\n\n第一条 甲公开制度第一版规范。\n".encode()
        a1_sha = hashlib.sha256(a1_md).hexdigest()
        a1_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r8_a_v1.md", a1_md)
        r_a1 = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-v1"),
            json={
                "doc_id": "doc_a_v1",
                "doc_title": "甲公开制度V1",
                "masked_doc_title": "公开制度",
                "doc_no": "甲规〔2026〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": a1_uri,
                "content_sha256": a1_sha,
            },
        )
        assert r_a1.status_code in (200, 202)
        await rt.sync_once()
        assert rt.storage.relational.documents["doc_a_v1"].ingest_status == "INDEXED"  # type: ignore[attr-defined]

        # Pre-squatted Company/Person rows remain completely untouched
        assert rt.storage.relational.entities[sq_a1].canonical_name == "乙绝密企业一"  # type: ignore[attr-defined]
        assert "DOC_ID:doc_a_v1" not in rt.storage.relational.entities[sq_a1].normalized_aliases  # type: ignore[attr-defined]
        assert rt.storage.relational.entities[sq_a1_cls].canonical_name == "乙绝密自然人"  # type: ignore[attr-defined]
        assert "DOC_ID:doc_a_v1" not in rt.storage.relational.entities[sq_a1_cls].normalized_aliases  # type: ignore[attr-defined]

        # Collision-isolated PolicyDoc & Clause carry `DOC_ID:doc_a_v1` (and `CLAUSE:doc_a_v1:...`) and derive PUBLIC_FULL!
        pol_ents_ro = await rt.storage.relational.find_policy_entities_by_doc_id_ro(
            "doc_a_v1", use_primary=True
        )
        iso_a1 = next(e for e in pol_ents_ro if e.entity_type == "PolicyDoc")
        iso_a1_cls = next(e for e in pol_ents_ro if e.entity_type == "Clause")
        assert iso_a1.entity_id != sq_a1
        assert iso_a1_cls.entity_id != sq_a1_cls
        assert "DOC_ID:doc_a_v1" in iso_a1.normalized_aliases
        assert "OWNER_ORG:ORG_A" in iso_a1.normalized_aliases
        assert "DOC_ID:doc_a_v1" in iso_a1_cls.normalized_aliases
        assert "OWNER_ORG:ORG_A" in iso_a1_cls.normalized_aliases
        assert "CLAUSE:doc_a_v1:第一章 > 第一条" in iso_a1_cls.normalized_aliases
        async with rt.storage.relational.transaction() as tx:
            tx_pols = await tx.find_policy_entities_by_doc_id("doc_a_v1")
            assert {e.entity_id for e in tx_pols} == {iso_a1.entity_id, iso_a1_cls.entity_id}
            b_vis, _ = await resolve_policy_backing_doc_in_tx(tx, iso_a1)
            assert b_vis is not None and b_vis[0] == "PUBLIC_FULL"
        iso_a1_emb = rt.storage.relational.graph_embeddings[mid][("ENTITY", iso_a1.entity_id)]  # type: ignore[attr-defined]
        assert iso_a1_emb.visibility_tier == "PUBLIC_FULL"

        # Same-SHA update on `doc_a_v1` updates `iso_a1` and NEVER overwrites `sq_a1`
        r_a1_upd = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-v1-samesha"),
            json={
                "doc_id": "doc_a_v1",
                "doc_title": "甲越权覆盖测试修订版",
                "masked_doc_title": "公开制度",
                "doc_no": "甲规〔2026〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": a1_uri,
                "content_sha256": a1_sha,
            },
        )
        assert r_a1_upd.status_code in (200, 202)
        assert rt.storage.relational.entities[sq_a1].canonical_name == "乙绝密企业一"  # type: ignore[attr-defined]
        assert rt.storage.relational.entities[iso_a1.entity_id].canonical_name == "甲越权覆盖测试修订版"  # type: ignore[attr-defined]

        # Site 3: `versions:supersede` where `doc_a_v1` has isolated `iso_a1` and `doc_a_v2` is still QUEUED (not yet indexed, `sq_a2` occupied by Company)
        rt.auto_sync_in_standalone = False
        try:
            a2_md = "第一章 总则\n\n第一条 甲公开制度第二版规范。\n".encode()
            a2_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r8_a_v2.md", a2_md)
            r_a2 = await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-v2"),
                json={
                    "doc_id": "doc_a_v2",
                    "doc_title": "甲公开制度V2",
                    "masked_doc_title": "公开制度",
                    "doc_no": "甲规〔2026〕2号",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_A",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-02-10",
                    "valid_from": "2026-02-10",
                    "content_uri": a2_uri,
                    "content_sha256": hashlib.sha256(a2_md).hexdigest(),
                },
            )
            assert r_a2.status_code in (200, 202)
            assert rt.storage.relational.documents["doc_a_v2"].ingest_status == "QUEUED"  # type: ignore[attr-defined]
            # Call supersede BEFORE `sync_once()` indexes `doc_a_v2` so supersede itself must mint collision-evaded PolicyDoc for `doc_a_v2`!
            r_sup = await client.post(
                "/v1/governance/versions:supersede",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-supersede"),
                json={
                    "old_doc_id": "doc_a_v1",
                    "new_doc_id": "doc_a_v2",
                    "effective_end_date": "2026-02-10",
                    "operator_id": "gov_a",
                    "reason": "v2_supersedes_v1",
                },
            )
            assert r_sup.status_code == 200
        finally:
            rt.auto_sync_in_standalone = True
        await rt.sync_once()
        assert rt.storage.relational.documents["doc_a_v2"].ingest_status == "INDEXED"  # type: ignore[attr-defined]
        sup_facts = [
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.rel_type == "SUPERSEDES" and not f.is_masked
        ]
        assert len(sup_facts) == 1
        assert sup_facts[0].obj_entity_id == iso_a1.entity_id
        assert sup_facts[0].subj_entity_id not in (sq_a1, sq_a2)
        iso_a2 = rt.storage.relational.entities[sup_facts[0].subj_entity_id]  # type: ignore[attr-defined]
        assert iso_a2.entity_type == "PolicyDoc"
        assert "DOC_ID:doc_a_v2" in iso_a2.normalized_aliases
        assert rt.storage.relational.entities[sq_a2].entity_type == "Company"  # type: ignore[attr-defined]

        # Site 4: MOD-1B `matched_docs` citation resolution when `ORG_B`'s indexed `PUBLIC_FULL` `doc_b_pub` has `sq_b1` & `sq_b1_cls` occupied by Company
        b_pub_md = "第一章 总则\n\n第一条 乙公开基准指引核心要求。\n".encode()
        b_pub_uri = await rt.storage.objects.put_object(
            "kb-raw-docs", "raw/r8_b_pub.md", b_pub_md
        )
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p01-b-pub"),
                json={
                    "doc_id": "doc_b_pub",
                    "doc_title": "乙公开基准指引",
                    "masked_doc_title": "公开指引",
                    "doc_no": "乙公〔2026〕9号",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-15",
                    "valid_from": "2026-01-15",
                    "content_uri": b_pub_uri,
                    "content_sha256": hashlib.sha256(b_pub_md).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        assert rt.storage.relational.documents["doc_b_pub"].ingest_status == "INDEXED"  # type: ignore[attr-defined]
        b_pols = await rt.storage.relational.find_policy_entities_by_doc_id_ro(
            "doc_b_pub", use_primary=True
        )
        iso_b1 = next(e for e in b_pols if e.entity_type == "PolicyDoc")
        iso_b1_cls = next(e for e in b_pols if e.entity_type == "Clause")

        cite_md = (
            "第一章 执行\n\n"
            "第一条 本细则根据《乙公开基准指引》及依照《乙公开基准指引》第一条制定。\n"
        ).encode()
        cite_uri = await rt.storage.objects.put_object(
            "kb-raw-docs", "raw/r8_a_cite.md", cite_md
        )
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-cite"),
                json={
                    "doc_id": "doc_a_cite",
                    "doc_title": "甲引用公开指引细则",
                    "masked_doc_title": "引用细则",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_A",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-02-12",
                    "valid_from": "2026-02-12",
                    "content_uri": cite_uri,
                    "content_sha256": hashlib.sha256(cite_md).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        assert rt.storage.relational.documents["doc_a_cite"].ingest_status == "INDEXED"  # type: ignore[attr-defined]
        cite_pols = await rt.storage.relational.find_policy_entities_by_doc_id_ro(
            "doc_a_cite", use_primary=True
        )
        cite_eids = {e.entity_id for e in cite_pols}
        cite_refs = [
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id in cite_eids and f.rel_type == "REFERS_TO"
        ]
        assert cite_refs
        ref_targets = {f.obj_entity_id for f in cite_refs}
        assert ref_targets.isdisjoint({sq_b1, sq_b1_cls})
        assert ref_targets <= {iso_b1.entity_id, iso_b1_cls.entity_id}

        # Site 4b: Multi-clause citation to a QUEUED (unindexed) PUBLIC_FULL `doc_b_q` whose deterministic PolicyDoc ID
        # is squatted by a Company deduplicates intra-batch AND is reused when `doc_b_q` finishes indexing!
        sq_bq = make_entity_id("PolicyDoc", doc_id="doc_b_q")
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p01-b-squat-bq"),
                json={
                    "batch_source": "R8_P01_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": sq_bq,
                            "entity_type": "Company",
                            "canonical_name": "乙抢注待索引公开制度槽位企业",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": sq_bq,
                            "obj_entity_id": sq_b1,
                            "rel_type": "GUARANTEES",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_B"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        rt.auto_sync_in_standalone = False
        try:
            bq_md = "第一章 总则\n\n第一条 乙延迟索引公开通告。\n".encode()
            bq_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r8_b_q.md", bq_md)
            assert (
                await client.post(
                    "/v1/ingestion/documents",
                    headers=_headers("ORG_B", roles=w_roles, idem="r8p01-b-q-upload"),
                    json={
                        "doc_id": "doc_b_q",
                        "doc_title": "乙延迟索引公开通告",
                        "masked_doc_title": "公开通告",
                        "doc_category": "POLICY",
                        "provenance_type": "POLICY_ORIGINAL",
                        "visibility_tier": "PUBLIC_FULL",
                        "org_code": "ORG_B",
                        "acl_roles": ["ROLE_ANALYST"],
                        "publish_date": "2026-01-20",
                        "valid_from": "2026-01-20",
                        "content_uri": bq_uri,
                        "content_sha256": hashlib.sha256(bq_md).hexdigest(),
                    },
                )
            ).status_code in (200, 202)
            cite_q_md = (
                "第一章 执行\n\n"
                "第一条 本细则根据《乙延迟索引公开通告》办理。\n\n"
                "第二条 复核流程同样依照《乙延迟索引公开通告》执行。\n"
            ).encode()
            cite_q_uri = await rt.storage.objects.put_object(
                "kb-raw-docs", "raw/r8_a_cite_q.md", cite_q_md
            )
            assert (
                await client.post(
                    "/v1/ingestion/documents",
                    headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-cite-q"),
                    json={
                        "doc_id": "doc_a_cite_q",
                        "doc_title": "甲双条款引用待索引通告",
                        "masked_doc_title": "双条款引用",
                        "doc_category": "POLICY",
                        "provenance_type": "POLICY_ORIGINAL",
                        "visibility_tier": "PUBLIC_FULL",
                        "org_code": "ORG_A",
                        "acl_roles": ["ROLE_ANALYST"],
                        "publish_date": "2026-02-15",
                        "valid_from": "2026-02-15",
                        "content_uri": cite_q_uri,
                        "content_sha256": hashlib.sha256(cite_q_md).hexdigest(),
                    },
                )
            ).status_code in (200, 202)
        finally:
            rt.auto_sync_in_standalone = True
        await rt.sync_once()
        assert rt.storage.relational.documents["doc_a_cite_q"].ingest_status == "INDEXED"  # type: ignore[attr-defined]
        assert rt.storage.relational.documents["doc_b_q"].ingest_status == "INDEXED"  # type: ignore[attr-defined]
        bq_pols = [
            e
            for e in await rt.storage.relational.find_policy_entities_by_doc_id_ro(
                "doc_b_q", use_primary=True
            )
            if e.entity_type == "PolicyDoc"
        ]
        assert len(bq_pols) == 1
        assert bq_pols[0].entity_id != sq_bq

        # Cross-policy-subtype pre-squat: foreign/own `Clause` (without DOC_ID:) squatted at deterministic `PolicyDoc` ID
        # never triggers 403 DoS on `submit_document` and never gets `DOC_ID:` injected on `AI_DERIVED_SUMMARY`!
        sq_cls_pol = make_entity_id("PolicyDoc", doc_id="doc_a_cls_squat")
        sq_own_cls_ai = make_entity_id("PolicyDoc", doc_id="doc_a_ai_cls_squat")
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p01-b-squat-cls-at-pol"),
                json={
                    "batch_source": "R8_P01_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": sq_cls_pol,
                            "entity_type": "Clause",
                            "canonical_name": "乙条款抢注制度确定性主键",
                        },
                        {
                            "entity_id": "ent_b_cls_sq_anc",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙条款抢注锚点",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": sq_cls_pol,
                            "obj_entity_id": "ent_b_cls_sq_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_B"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-own-cls-at-pol"),
                json={
                    "batch_source": "R8_P01_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": sq_own_cls_ai,
                            "entity_type": "Clause",
                            "canonical_name": "甲无关条款撞摘要确定性主键",
                        },
                        {
                            "entity_id": "ent_a_cls_sq_anc",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲条款锚点",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": sq_own_cls_ai,
                            "obj_entity_id": "ent_a_cls_sq_anc",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        r_cls_sq_up = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-upload-over-cls-sq"),
            json={
                "doc_id": "doc_a_cls_squat",
                "doc_title": "甲防跨子类型抢注公开制度",
                "masked_doc_title": "公开制度",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-18",
                "valid_from": "2026-02-18",
                "content_uri": a1_uri,
                "content_sha256": a1_sha,
            },
        )
        assert r_cls_sq_up.status_code in (200, 202)
        await rt.sync_once()
        assert (
            rt.storage.relational.documents["doc_a_cls_squat"].ingest_status  # type: ignore[attr-defined]
            == "INDEXED"
        )
        assert (
            "DOC_ID:doc_a_cls_squat"
            not in rt.storage.relational.entities[sq_cls_pol].normalized_aliases  # type: ignore[attr-defined]
        )
        r_cls_ai = await client.post(
            "/v1/ingestion/documents",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p01-a-ai-over-own-cls"),
            json={
                "doc_id": "doc_a_ai_cls_squat",
                "doc_title": "甲防错型注入AI摘要",
                "masked_doc_title": "摘要草稿",
                "doc_category": "POLICY",
                "provenance_type": "AI_DERIVED_SUMMARY",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-18",
                "valid_from": "2026-02-18",
                "content_uri": ai_uri,
                "content_sha256": hashlib.sha256(ai_md).hexdigest(),
            },
        )
        assert r_cls_ai.status_code in (200, 202)
        assert (
            "DOC_ID:doc_a_ai_cls_squat"
            not in rt.storage.relational.entities[sq_own_cls_ai].normalized_aliases  # type: ignore[attr-defined]
        )

    # Verify PostgresRelationalStore.find_policy_entities_by_doc_id_ro SQL filtering
    now_pg = datetime.now(UTC)

    class _PgPolByDocConn:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if "entity_type IN ('PolicyDoc', 'Clause')" in sql:
                return [
                    {
                        "entity_id": sq_b1,
                        "entity_type": "Clause",
                        "canonical_name": "错型条款抢注制度主键",
                        "normalized_aliases": ["OWNER_ORG:ORG_B"],
                        "cert_no_hmac": None,
                        "cert_no_cipher": None,
                        "cert_no_masked": None,
                        "risk_status": "正常",
                        "entity_status": "VERIFIED",
                        "merged_into_id": None,
                        "ver_tli": 1,
                        "ver_lsn": "0/1",
                        "ver_seq": 1,
                        "created_at": now_pg,
                        "updated_at": now_pg,
                    },
                    {
                        "entity_id": iso_b1.entity_id,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "乙公开基准指引",
                        "normalized_aliases": ["DOC_ID:doc_b_pub", "OWNER_ORG:ORG_B"],
                        "cert_no_hmac": None,
                        "cert_no_cipher": None,
                        "cert_no_masked": None,
                        "risk_status": "正常",
                        "entity_status": "VERIFIED",
                        "merged_into_id": None,
                        "ver_tli": 1,
                        "ver_lsn": "0/1",
                        "ver_seq": 1,
                        "created_at": now_pg,
                        "updated_at": now_pg,
                    },
                ]
            return []

    class _PgPolByDocPool:
        @asynccontextmanager
        async def acquire(self):
            yield _PgPolByDocConn()

    pg_store = PostgresRelationalStore(_PgPolByDocPool(), [])  # type: ignore[arg-type]
    pg_found = await pg_store.find_policy_entities_by_doc_id_ro("doc_b_pub", use_primary=True)
    assert [e.entity_id for e in pg_found] == [iso_b1.entity_id]
    assert isinstance(pg_found[0], EntityRecord)


@pytest.mark.asyncio
async def test_r8_p0_2_s4_s5_gov_masked_right_clone_guard_fca_hist_rel_cdc_and_postmerge_bitemporal_split() -> None:
    """R8-P0-2:
    1. `2a`: `S-4` and `S-5` `right_clone` inspect `existing_right = await tx.get_fact(right_fid)` and NEVER overwrite or unmask `__gov_masked__` / `__merge_self_masked__` rows (`fid_feb.is_masked` remains `True`); unguarded `S-3`/`S-4`-evicted rows at `right_fid` are archived to `fca_...` first.
    2. `2b`: Every `fca_...` archive row gets fresh transaction `(ver_tli, ver_lsn, ver_seq)` and emits a `FACT_ARCHIVE` CDC event into Neo4j `:HIST_REL` (`rt.storage.graph.hist_edges`).
    3. `2c`: Post-merge writes (`NONE` and `TARGET_EXCLUSIVE` `S-0`) on `fid_prov != canonical_n_fid` (or visibility/org-changing updates across `tx_now > prev.ingested_at`) preserve `prev`'s `[t0, tx_now)` `STRICT_ISOLATED ['ORG_A']` snapshot (`ORG_C` sees 0 facts at `as_of_ingested_at = t_mid`), write active facts at `canonical_n_fid` with `ingested_at = tx_now`, and keep `ORG_B`'s active `PUBLIC_FULL` facts on `p1` across `ORG_A`'s `SPLIT` (including retained post-merge chunk co-evidence!).
    """
    from kanonrag.core.codecs.ids import make_fact_id
    from kanonrag.core.codecs.lsn import encode_lsn_hex

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Seed certified entities for 2a / 2b / 2c
        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p02-seed"),
            json={
                "batch_source": "R8_P02_A",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_type": "Person",
                        "canonical_name": "周原任法人",
                        "cert_no": "31010419800101701X",
                    },
                    {
                        "entity_type": "Person",
                        "canonical_name": "吴临时代任",
                        "cert_no": "31010419810202702X",
                    },
                    {
                        "entity_type": "Company",
                        "canonical_name": "星海装备制造有限公司",
                        "cert_no": "91310000707070701X",
                    },
                    {
                        "entity_type": "Company",
                        "canonical_name": "星海装备二厂有限公司",
                        "cert_no": "91310000707070702X",
                    },
                    {
                        "entity_id": "ent_prov_p1",
                        "entity_type": "Person",
                        "canonical_name": "郑未核验法人",
                    },
                    {
                        "entity_type": "Person",
                        "canonical_name": "郑权威真身",
                        "cert_no": "31010419830303703X",
                    },
                    {
                        "entity_type": "Company",
                        "canonical_name": "苍穹科技股份有限公司",
                        "cert_no": "91310000707070703X",
                    },
                ],
                "facts": [
                    {
                        "subj_cert_no": "91310000707070701X",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "91310000707070702X",
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-R8P02-SEED",
                        "valid_from": "2024-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_seed.status_code == 200
        ents_map = {
            e.canonical_name: e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
        }
        p_zhou = ents_map["周原任法人"]
        p_wu = ents_map["吴临时代任"]
        c1 = ents_map["星海装备制造有限公司"]
        c2 = ents_map["星海装备二厂有限公司"]
        p1 = ents_map["郑权威真身"]
        c3 = ents_map["苍穹科技股份有限公司"]

        # 2a (S-5 interior split & S-4 front truncation against `__gov_masked__` `fid_feb`)
        for co_target, split_from, tag in (
            (c1, "2026-01-15", "s5"),
            (c2, "2026-01-01", "s4"),
        ):
            assert (
                await client.post(
                    "/v1/ingestion/facts:batch",
                    headers=_headers("ORG_A", roles=w_roles, idem=f"r8p02-{tag}-feb"),
                    json={
                        "batch_source": "R8_P02_A",
                        "source_channel": "STRUCTURED_SYNC",
                        "default_authority_rank": 90,
                        "entities": [],
                        "facts": [
                            {
                                "subj_entity_id": p_zhou,
                                "obj_entity_id": co_target,
                                "rel_type": "LEGAL_REP_OF",
                                "valid_from": "2026-02-01",
                                "authority_rank": 90,
                                "effective_visibility_tier": "STRICT_ISOLATED",
                                "owner_org_codes": ["ORG_A"],
                                "effective_acl_roles": ["ROLE_ANALYST"],
                            }
                        ],
                    },
                )
            ).status_code == 200
            fid_feb = make_fact_id(
                p_zhou, "LEGAL_REP_OF", "", co_target, "", "2026-02-01", "TARGET_EXCLUSIVE"
            )
            assert (
                await client.post(
                    "/v1/governance/edges:mask",
                    headers=_headers("ORG_A", roles=w_roles, idem=f"r8p02-{tag}-mask-feb"),
                    json={
                        "fact_ids": [fid_feb],
                        "is_masked": True,
                        "operator_id": "gov_a",
                        "reason": "gov_mask_feb_segment",
                    },
                )
            ).status_code == 200

            # Active [2026-01-01, None) edge on `p_zhou -> co_target`, then `p_wu -> co_target` on `[split_from, 2026-02-01)`
            assert (
                await client.post(
                    "/v1/ingestion/facts:batch",
                    headers=_headers("ORG_B", roles=w_roles, idem=f"r8p02-{tag}-jan"),
                    json={
                        "batch_source": "R8_P02_B",
                        "source_channel": "STRUCTURED_SYNC",
                        "default_authority_rank": 80,
                        "entities": [],
                        "facts": [
                            {
                                "subj_entity_id": p_zhou,
                                "obj_entity_id": co_target,
                                "rel_type": "LEGAL_REP_OF",
                                "valid_from": "2026-01-01",
                                "authority_rank": 80,
                                "effective_visibility_tier": "PUBLIC_FULL",
                            }
                        ],
                    },
                )
            ).status_code == 200
            assert (
                await client.post(
                    "/v1/ingestion/facts:batch",
                    headers=_headers("ORG_B", roles=w_roles, idem=f"r8p02-{tag}-split"),
                    json={
                        "batch_source": "R8_P02_B",
                        "source_channel": "STRUCTURED_SYNC",
                        "default_authority_rank": 85,
                        "entities": [],
                        "facts": [
                            {
                                "subj_entity_id": p_wu,
                                "obj_entity_id": co_target,
                                "rel_type": "LEGAL_REP_OF",
                                "valid_from": split_from,
                                "valid_to": "2026-02-01",
                                "authority_rank": 85,
                                "effective_visibility_tier": "PUBLIC_FULL",
                            }
                        ],
                    },
                )
            ).status_code == 200
            feb_after = rt.storage.relational.facts[fid_feb]  # type: ignore[attr-defined]
            assert feb_after.is_masked is True
            assert "__gov_masked__" in (feb_after.chunk_evidence_map or {})
            assert feb_after.effective_visibility_tier == "STRICT_ISOLATED"

        # 2b: S-3 eviction + overwrite archives `fca_...` with fresh LSN AND syncs `fca_...` into `rt.storage.graph.hist_edges`
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2b-t0"),
                json={
                    "batch_source": "R8_P02_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 60,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p_zhou,
                            "obj_entity_id": c1,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2025-01-01",
                            "valid_to": "2025-06-01",
                            "authority_rank": 60,
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        fid_2025 = make_fact_id(
            p_zhou, "LEGAL_REP_OF", "", c1, "", "2025-01-01", "TARGET_EXCLUSIVE"
        )
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2b-t1-evict"),
                json={
                    "batch_source": "R8_P02_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 70,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p_wu,
                            "obj_entity_id": c1,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2025-01-01",
                            "valid_to": "2025-06-01",
                            "authority_rank": 70,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        evicted_lsn_hex = encode_lsn_hex(
            rt.storage.relational.facts[fid_2025].ver_tli,  # type: ignore[attr-defined]
            rt.storage.relational.facts[fid_2025].ver_lsn,  # type: ignore[attr-defined]
            rt.storage.relational.facts[fid_2025].ver_seq,  # type: ignore[attr-defined]
        )
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p02-2b-t2-overwrite"),
                json={
                    "batch_source": "R8_P02_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 95,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p_zhou,
                            "obj_entity_id": c1,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2025-01-01",
                            "valid_to": "2025-06-01",
                            "authority_rank": 95,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        await rt.sync_once()
        fca_2025 = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.fact_id.startswith("fca_")
            and f.subj_entity_id == p_zhou
            and f.obj_entity_id == c1
            and f.valid_from == date(2025, 1, 1)
        )
        fca_lsn_hex = encode_lsn_hex(fca_2025.ver_tli, fca_2025.ver_lsn, fca_2025.ver_seq)
        assert fca_lsn_hex > evicted_lsn_hex
        assert fca_2025.fact_id in rt.storage.graph.hist_edges  # type: ignore[attr-defined]
        assert rt.storage.graph.hist_edges[fca_2025.fact_id].is_masked is True  # type: ignore[attr-defined]

        # 2c: Post-merge NONE & TARGET_EXCLUSIVE cross-org PUBLIC_FULL write -> 0 retro-leak at `t_mid` + `SPLIT` preserves ORG_B active facts on `p1`!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-t0-prov"),
                json={
                    "batch_source": "R8_P02_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 60,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_prov_p1",
                            "obj_entity_id": c3,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 60,
                            "verbatim_quote": "甲绝密未核验法人底稿",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                        {
                            "subj_entity_id": "ent_prov_p1",
                            "obj_entity_id": c3,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G1",
                            "rel_props": {"amount": 3000},
                            "valid_from": "2026-01-01",
                            "authority_rank": 60,
                            "verbatim_quote": "甲绝密未核验担保底稿",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                    ],
                },
            )
        ).status_code == 200
        rm_2c = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-merge"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_prov_p1",
                "target_entity_id": p1,
                "operator_id": "gov_a",
                "reason": "merge_prov_p1_into_p1",
            },
        )
        assert rm_2c.status_code == 200

        await asyncio.sleep(0.02)
        t_mid = datetime.now(UTC)
        await asyncio.sleep(0.02)

        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p02-2c-t2-orgb"),
                json={
                    "batch_source": "R8_P02_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p1,
                            "obj_entity_id": c3,
                            "rel_type": "LEGAL_REP_OF",
                            "valid_from": "2026-01-01",
                            "authority_rank": 100,
                            "verbatim_quote": "乙工商公开核准法人郑权威真身",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": p1,
                            "obj_entity_id": c3,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G1",
                            "rel_props": {"amount": 3000},
                            "valid_from": "2026-01-01",
                            "authority_rank": 100,
                            "verbatim_quote": "乙公开披露担保公告G1",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        await rt.sync_once()

        # At `as_of_ingested_at = t_mid`, ORG_C sees 0 facts (zero retroactive leak!), while ORG_A still sees its 2 STRICT_ISOLATED facts!
        r_hist_c = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_C", roles="ROLE_ANALYST"),
            json={
                "entity_ids": [p1, c3],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_mid.isoformat(),
            },
        )
        assert r_hist_c.status_code == 200
        assert r_hist_c.json()["verified_facts"] == []
        assert r_hist_c.json()["cross_org_clues"] == []

        r_hist_a = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_A", roles=w_roles),
            json={
                "entity_ids": [p1, c3],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_mid.isoformat(),
            },
        )
        assert r_hist_a.status_code == 200
        assert len(r_hist_a.json()["verified_facts"]) == 2

        # ORG_A executes SPLIT: ORG_B's active PUBLIC_FULL facts MUST stay on `p1 -> c3` at canonical fact IDs!
        r_spl_2c = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-split"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": "ent_prov_p1",
                "parent_merge_id": rm_2c.json()["lineage_id"],
                "operator_id": "gov_a",
                "reason": "split_prov_p1",
            },
        )
        assert r_spl_2c.status_code == 200
        canon_lrep_fid = make_fact_id(
            p1, "LEGAL_REP_OF", "", c3, "", "2026-01-01", "TARGET_EXCLUSIVE"
        )
        canon_guar_fid = make_fact_id(
            p1, "GUARANTEES", "", c3, "G1", "2026-01-01", "NONE"
        )
        live_lrep = rt.storage.relational.facts[canon_lrep_fid]  # type: ignore[attr-defined]
        live_guar = rt.storage.relational.facts[canon_guar_fid]  # type: ignore[attr-defined]
        assert live_lrep.is_masked is False
        assert live_lrep.subj_entity_id == p1
        assert live_lrep.effective_visibility_tier == "PUBLIC_FULL"
        assert live_guar.is_masked is False
        assert live_guar.subj_entity_id == p1
        assert live_guar.effective_visibility_tier == "PUBLIC_FULL"
        prov_guar_fid = make_fact_id(
            "ent_prov_p1", "GUARANTEES", "", c3, "G1", "2026-01-01", "NONE"
        )
        restored_prov_guar = rt.storage.relational.facts[prov_guar_fid]  # type: ignore[attr-defined]
        assert restored_prov_guar.is_masked is False
        assert restored_prov_guar.subj_entity_id == "ent_prov_p1"
        assert restored_prov_guar.effective_visibility_tier == "STRICT_ISOLATED"
        assert restored_prov_guar.owner_org_codes == ["ORG_A"]

        # Pre-masked canonical `NONE` fact + MERGE of unmasked `fid_prov` + repush closes `fid_prov` (zero duplicate unmasked facts!)
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-dupguard-seed"),
                json={
                    "batch_source": "R8_P02_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 60,
                    "entities": [
                        {
                            "entity_id": "ent_prov_dup_2c",
                            "entity_type": "Person",
                            "canonical_name": "郑重复防护临时主体",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": p1,
                            "obj_entity_id": c3,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-DUP-2C",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                        {
                            "subj_entity_id": "ent_prov_dup_2c",
                            "obj_entity_id": c3,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-DUP-2C",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                    ],
                },
            )
        ).status_code == 200
        canon_dup_fid = make_fact_id(
            p1, "GUARANTEES", "", c3, "G-DUP-2C", "2026-01-01", "NONE"
        )
        assert (
            await client.post(
                "/v1/governance/edges:mask",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-dupguard-mask"),
                json={
                    "fact_ids": [canon_dup_fid],
                    "is_masked": True,
                    "operator_id": "gov_a",
                    "reason": "mask_canon_before_merge",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-dupguard-mrg"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_prov_dup_2c",
                    "target_entity_id": p1,
                    "operator_id": "gov_a",
                    "reason": "merge_dup_prov",
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-dupguard-repush"),
                json={
                    "batch_source": "R8_P02_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 95,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p1,
                            "obj_entity_id": c3,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-DUP-2C",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        unm_dup = [
            f.fact_id
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "G-DUP-2C" and not f.is_masked
        ]
        assert unm_dup == [canon_dup_fid]

        # 2c-sym: SYMMETRIC_EXCLUSIVE (`KINSHIP_WITH` / `配偶`) post-merge cross-org PUBLIC_FULL write also has 0 retro-leak & survives SPLIT!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-sym-t0"),
                json={
                    "batch_source": "R8_P02_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 60,
                    "entities": [
                        {
                            "entity_id": "ent_prov_sp",
                            "entity_type": "Person",
                            "canonical_name": "孙未核验配偶",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_prov_sp",
                            "obj_entity_id": p_wu,
                            "rel_type": "KINSHIP_WITH",
                            "rel_sub_type": "配偶",
                            "valid_from": "2026-01-01",
                            "authority_rank": 60,
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        rm_sym = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-sym-merge"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_prov_sp",
                "target_entity_id": p_zhou,
                "operator_id": "gov_a",
                "reason": "merge_prov_sp_into_zhou",
            },
        )
        assert rm_sym.status_code == 200
        await asyncio.sleep(0.02)
        t_mid_sym = datetime.now(UTC)
        await asyncio.sleep(0.02)
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p02-2c-sym-orgb"),
                json={
                    "batch_source": "R8_P02_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 95,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": p_zhou,
                            "obj_entity_id": p_wu,
                            "rel_type": "KINSHIP_WITH",
                            "rel_sub_type": "配偶",
                            "valid_from": "2026-01-01",
                            "authority_rank": 95,
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        r_hist_sym_c = await client.post(
            "/v1/query/snapshot:history",
            headers=_headers("ORG_C", roles="ROLE_ANALYST"),
            json={
                "entity_ids": [p_zhou, p_wu],
                "as_of_valid_date": "2026-01-15",
                "as_of_ingested_at": t_mid_sym.isoformat(),
            },
        )
        assert r_hist_sym_c.status_code == 200
        assert [
            vf
            for vf in r_hist_sym_c.json()["verified_facts"]
            if vf["rel_type"] == "KINSHIP_WITH"
        ] == []
        assert r_hist_sym_c.json()["cross_org_clues"] == []
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p02-2c-sym-split"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_prov_sp",
                    "parent_merge_id": rm_sym.json()["lineage_id"],
                    "operator_id": "gov_a",
                    "reason": "split_prov_sp",
                },
            )
        ).status_code == 200
        s_pair, o_pair = sorted((p_zhou, p_wu))
        canon_mar_fid = make_fact_id(
            s_pair, "KINSHIP_WITH", "配偶", o_pair, "", "2026-01-01", "SYMMETRIC_EXCLUSIVE"
        )
        live_mar = rt.storage.relational.facts[canon_mar_fid]  # type: ignore[attr-defined]
        assert live_mar.is_masked is False
        assert live_mar.effective_visibility_tier == "PUBLIC_FULL"
        assert {live_mar.subj_entity_id, live_mar.obj_entity_id} == {p_zhou, p_wu}


@pytest.mark.asyncio
async def test_r8_p0_3_foreign_citation_isolation_owner_zero_fact_doc_id_and_collision_evaded_ext_merge() -> None:
    """R8-P0-3:
    1. `3a`: Primary owner `ORG_B` attaching unclaimed unindexed `DOC_ID:pol_b_u` onto 0-fact indexed `pb` succeeds with `200 OK`.
    2. `3b`: Foreign `STRICT_ISOLATED ['ORG_C']` citation on mixed `pb` never hijacks `pb`'s Table 8 visibility (`PUBLIC_FULL`), never triggers `MOD-3D` `seed_entity_ids=[pb]` blackout for `ORG_B`/`ORG_D`, and allows `ORG_D` citing `pb` (`200 OK`).
    3. `3c`: After `ORG_B`'s `PUBLIC_FULL` facts close `valid_to` while `ORG_C`'s `STRICT_ISOLATED` citations remain active, `ent_pbu`, `ent_bu_unm`, and `ent_b_co` remain `PUBLIC_FULL []` (never flipping to `STRICT_ISOLATED ['ORG_C']`), and `ORG_D` citing them succeeds with `200 OK`.
    4. `3d`: Entities carrying `OWNER_ORG:ORG_A` trust pre-existing collision-evaded `DOC_ID:ext_ORG_A_IFRS9_<8hex>` aliases in `facts:batch` (`200 OK`) and preserve them across same-org unindexed `MERGE` (`idid` retained on `ent_at`, subsequent `ORG_A` `facts:batch` on `ent_at` -> `200 OK`).
    """
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"
    mid = rt.settings.active_embedding_model_id

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 3a: ORG_B indexes 0-fact PUBLIC_FULL `doc_b_3a` (`pb`), then attaches unclaimed `DOC_ID:pol_b_u` onto 0-fact `pb` -> 200 OK!
        pb_md = "第一章 总则\n\n第一条 乙机构公开基础通则。\n".encode()
        pb_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/r8_doc_b_3a.md", pb_md)
        assert (
            await client.post(
                "/v1/ingestion/documents",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-3a-docb"),
                json={
                    "doc_id": "doc_b_3a",
                    "doc_title": "乙机构公开基础通则",
                    "masked_doc_title": "公开通则",
                    "doc_category": "POLICY",
                    "provenance_type": "POLICY_ORIGINAL",
                    "visibility_tier": "PUBLIC_FULL",
                    "org_code": "ORG_B",
                    "acl_roles": ["ROLE_ANALYST"],
                    "publish_date": "2026-01-01",
                    "valid_from": "2026-01-01",
                    "content_uri": pb_uri,
                    "content_sha256": hashlib.sha256(pb_md).hexdigest(),
                },
            )
        ).status_code in (200, 202)
        await rt.sync_once()
        pb = make_entity_id("PolicyDoc", doc_id="doc_b_3a")
        assert [
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.subj_entity_id == pb or f.obj_entity_id == pb
        ] == []

        # Foreign ORG_C still gets 403 trying to attach DOC_ID: onto ORG_B's 0-fact `pb`
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_C", roles=w_roles, idem="r8p03-3a-orgc-403"),
                json={
                    "batch_source": "R8_P03_C",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": pb,
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙机构公开基础通则",
                            "normalized_aliases": ["DOC_ID:pol_c_hijack"],
                        },
                        {
                            "entity_id": "ent_c_dummy_3a",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "丙辅助锚点",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_c_dummy_3a",
                            "obj_entity_id": pb,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 403

        # Primary owner ORG_B attaches `DOC_ID:pol_b_u` onto 0-fact `pb` -> 200 OK!
        r_3a = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r8p03-3a-orgb-attach"),
            json={
                "batch_source": "R8_P03_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": pb,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "乙机构公开基础通则",
                        "normalized_aliases": ["DOC_ID:pol_b_u"],
                    },
                    {
                        "entity_id": "ent_b_helper_1",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "乙辅助制度一",
                    },
                    {
                        "entity_id": "ent_b_helper_2",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "乙辅助制度二",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_b_helper_1",
                        "obj_entity_id": "ent_b_helper_2",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_3a.status_code == 200
        assert "DOC_ID:pol_b_u" in rt.storage.relational.entities[pb].normalized_aliases  # type: ignore[attr-defined]
        # Before ORG_B adds any facts onto 0-fact mixed `pb`, primary owner ORG_B retains Table 8 & MOD-3D access!
        await rt.sync_once()
        pb_zero_emb = rt.storage.relational.graph_embeddings[mid][("ENTITY", pb)]  # type: ignore[attr-defined]
        assert pb_zero_emb.owner_org_codes == ["ORG_B"]
        from kanonrag.core.domain.models import SecurityFilterPredicate
        from kanonrag.retrieval.mod_3d_rerank_guard.masking import (
            sanitize_policy_entity_for_caller,
        )

        pb_zero_dmap = {"doc_b_3a": rt.storage.relational.documents["doc_b_3a"]}  # type: ignore[attr-defined]
        assert (
            sanitize_policy_entity_for_caller(
                rt.storage.relational.entities[pb],  # type: ignore[attr-defined]
                pb_zero_dmap,
                SecurityFilterPredicate(
                    caller_org="ORG_B", caller_roles=frozenset({"ROLE_ANALYST"})
                ),
                related_facts=[],
            )
            is not None
        )
        assert (
            sanitize_policy_entity_for_caller(
                rt.storage.relational.entities[pb],  # type: ignore[attr-defined]
                pb_zero_dmap,
                SecurityFilterPredicate(
                    caller_org="ORG_D", caller_roles=frozenset({"ROLE_ANALYST"})
                ),
                related_facts=[],
            )
            is None
        )

        # 3b: ORG_B adds an active PUBLIC_FULL fact on mixed `pb`, then ORG_C cites `pb` with STRICT_ISOLATED ['ORG_C']
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-3b-b-pub-fact"),
                json={
                    "batch_source": "R8_P03_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_b_anc_3b",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙公开上位法锚点",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": pb,
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-02",
                            "verbatim_quote": "乙公开基础通则遵循上位法锚点",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_C", roles=w_roles, idem="r8p03-3b-c-strict-cite"),
                json={
                    "batch_source": "R8_P03_C",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_c_sec_3b",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "丙绝密内部口径",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_c_sec_3b",
                            "obj_entity_id": pb,
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-03",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        await rt.sync_once()

        pb_emb = rt.storage.relational.graph_embeddings[mid][("ENTITY", pb)]  # type: ignore[attr-defined]
        assert pb_emb.visibility_tier == "PUBLIC_FULL"

        # MOD-3D `evidence:retrieve` with `seed_entity_ids=[pb]` returns `pb`'s verified facts for BOTH ORG_B and ORG_D!
        for q_org in ("ORG_B", "ORG_D"):
            r_ev = await client.post(
                "/v1/query/evidence:retrieve",
                headers=_headers(q_org, roles="ROLE_ANALYST"),
                json={"query": "乙机构公开基础通则", "seed_entity_ids": [pb]},
            )
            assert r_ev.status_code == 200
            assert any(
                vf["subj_entity_id"] == pb and vf["obj_entity_id"] == "ent_b_anc_3b"
                for vf in r_ev.json()["verified_facts"]
            )
            assert not any(
                vf["subj_entity_id"] == "ent_c_sec_3b"
                for vf in r_ev.json()["verified_facts"]
            )

        # Brand-new unindexed PolicyDoc carrying multiple unindexed `DOC_ID:` aliases in `facts:batch` succeeds & stamps OWNER_ORG
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-3a-multi-unidx-docid"),
                json={
                    "batch_source": "R8_P03_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_b_multi_unidx",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙多编号未索引公开制度",
                            "normalized_aliases": ["DOC_ID:pol_b_m1", "DOC_ID:pol_b_m2"],
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_b_multi_unidx",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-02",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            "OWNER_ORG:ORG_B"
            in rt.storage.relational.entities["ent_b_multi_unidx"].normalized_aliases  # type: ignore[attr-defined]
        )

        # ORG_D citing ORG_B's PUBLIC_FULL `pb` succeeds with 200 OK!
        r_d_cite_pb = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_D", roles=w_roles, idem="r8p03-3b-d-cite-pb"),
            json={
                "batch_source": "R8_P03_D",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_d_pol_3b",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "丁外部合规细则",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_d_pol_3b",
                        "obj_entity_id": pb,
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-04",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_D"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_d_cite_pb.status_code == 200

        # 3c: `ent_pbu` (merged unindexed PolicyDoc), `ent_bu_unm` (unmerged unindexed PolicyDoc), `ent_b_co` (PROVISIONAL Company)
        # remain `PUBLIC_FULL []` even AFTER ORG_B closes `valid_to` while ORG_C's STRICT_ISOLATED citations stay active!
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-3c-b-seed"),
                json={
                    "batch_source": "R8_P03_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_sb_3c",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙待合并公开存根",
                        },
                        {
                            "entity_id": "ent_pbu",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙已合并主公开未索引制度",
                        },
                        {
                            "entity_id": "ent_bu_unm",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙未合并公开未索引制度",
                        },
                        {
                            "entity_id": "ent_b_co",
                            "entity_type": "Company",
                            "canonical_name": "乙未核验公开企业",
                        },
                        {
                            "entity_type": "Company",
                            "canonical_name": "乙认证基准企业",
                            "cert_no": "91310000737373731X",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_sb_3c",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_pbu",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_bu_unm",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_b_co",
                            "obj_cert_no": "91310000737373731X",
                            "obj_entity_type": "Company",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-3C-B",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        b_ver_co = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "乙认证基准企业"
        )
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-3c-b-merge"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": "ent_sb_3c",
                    "target_entity_id": "ent_pbu",
                    "operator_id": "gov_b",
                    "reason": "merge_sb_into_pbu",
                },
            )
        ).status_code == 200

        # ORG_C attaches active STRICT_ISOLATED ['ORG_C'] facts touching `ent_pbu`, `ent_bu_unm`, and `ent_b_co`
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_C", roles=w_roles, idem="r8p03-3c-c-cites"),
                json={
                    "batch_source": "R8_P03_C",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_c_co_3c",
                            "entity_type": "Company",
                            "canonical_name": "丙私密企业",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_c_sec_3b",
                            "obj_entity_id": "ent_pbu",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-03",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                        {
                            "subj_entity_id": "ent_c_sec_3b",
                            "obj_entity_id": "ent_bu_unm",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-03",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                        {
                            "subj_entity_id": "ent_c_co_3c",
                            "obj_entity_id": "ent_b_co",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-3C-C",
                            "valid_from": "2026-01-03",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        },
                    ],
                },
            )
        ).status_code == 200

        # ORG_B closes `valid_to` on ALL of ORG_B's PUBLIC_FULL facts on `ent_pbu`, `ent_bu_unm`, and `ent_b_co`
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-3c-b-close"),
                json={
                    "batch_source": "R8_P03_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 95,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_pbu",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "valid_to": "2026-01-20",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_pbu",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "valid_to": "2026-01-20",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_bu_unm",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "valid_to": "2026-01-20",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                        {
                            "subj_entity_id": "ent_b_co",
                            "obj_entity_id": b_ver_co,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-3C-B",
                            "valid_from": "2026-01-01",
                            "valid_to": "2026-01-20",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        },
                    ],
                },
            )
        ).status_code == 200
        await rt.sync_once()

        for pub_eid in ("ent_pbu", "ent_bu_unm", "ent_b_co"):
            ge_pub = rt.storage.relational.graph_embeddings[mid][("ENTITY", pub_eid)]  # type: ignore[attr-defined]
            assert ge_pub.visibility_tier == "PUBLIC_FULL", f"{pub_eid} flipped to {ge_pub.visibility_tier}"
            assert ge_pub.owner_org_codes == [], f"{pub_eid} leaked orgs {ge_pub.owner_org_codes}"

        # Reconciler repair envelope & VectorModelSwitcher backfill also keep all 3 as PUBLIC_FULL []
        for pub_eid in ("ent_pbu", "ent_bu_unm", "ent_b_co"):
            rep_env = await rt.reconciler._build_repair_envelope(
                "ENTITY",
                pub_eid,
                rt.storage.relational.entities[pub_eid],  # type: ignore[attr-defined]
                None,
                "0" * 36,
            )
            assert rep_env is not None
            assert rep_env.payload["inner_payload"]["visibility_tier"] == "PUBLIC_FULL"
            assert rep_env.payload["inner_payload"]["owner_org_codes"] == []

        shadow_mid = f"{mid}-r8-shadow"
        await rt.model_switcher._backfill_entity_page(
            shadow_mid,
            [
                rt.storage.relational.entities[pub_eid]  # type: ignore[attr-defined]
                for pub_eid in ("ent_pbu", "ent_bu_unm", "ent_b_co")
            ],
            datetime.now(UTC),
        )
        for pub_eid in ("ent_pbu", "ent_bu_unm", "ent_b_co"):
            ge_shadow = rt.storage.relational.graph_embeddings[shadow_mid][("ENTITY", pub_eid)]  # type: ignore[attr-defined]
            assert ge_shadow.visibility_tier == "PUBLIC_FULL"
            assert ge_shadow.owner_org_codes == []

        # ORG_D citing `ent_pbu`, `ent_bu_unm`, and `ent_b_co` succeeds with 200 OK!
        r_d_3c = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_D", roles=w_roles, idem="r8p03-3c-d-cites"),
            json={
                "batch_source": "R8_P03_D",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": "ent_d_co_3c",
                        "entity_type": "Company",
                        "canonical_name": "丁合规核查企业",
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_d_pol_3b",
                        "obj_entity_id": "ent_pbu",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-25",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_D"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_d_pol_3b",
                        "obj_entity_id": "ent_bu_unm",
                        "rel_type": "REFERS_TO",
                        "valid_from": "2026-01-25",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_D"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_entity_id": "ent_d_co_3c",
                        "obj_entity_id": "ent_b_co",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-3C-D",
                        "valid_from": "2026-01-25",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_D"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                ],
            },
        )
        assert r_d_3c.status_code == 200

        # 3d: Collision-evaded `DOC_ID:ext_ORG_A_IFRS9_<8hex>` trusted via `OWNER_ORG:ORG_A` in `facts:batch` AND retained across `MERGE`!
        sq_ifrs = make_entity_id("PolicyDoc", doc_id="ext_ORG_A_IFRS9")
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-3d-b-squat-ifrs"),
                json={
                    "batch_source": "R8_P03_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": sq_ifrs,
                            "entity_type": "Company",
                            "canonical_name": "乙抢注IFRS9槽位企业",
                        },
                        {
                            "entity_id": "ent_b_ifrs_peer",
                            "entity_type": "Company",
                            "canonical_name": "乙抢注关联企业",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": sq_ifrs,
                            "obj_entity_id": "ent_b_ifrs_peer",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-3D-SQUAT",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_B"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        async with rt.storage.relational.transaction() as tx:
            rv_ifrs = await tx.enqueue_review(
                doc_id=None,
                chunk_id=None,
                candidate_json={
                    "subj_name": "IFRS9",
                    "subj_type": "PolicyDoc",
                    "obj_name": "甲会计准则衔接细则",
                    "obj_type": "PolicyDoc",
                    "rel_type": "REFERS_TO",
                    "authority_rank": 90,
                    "valid_from": "2026-02-01",
                    "effective_visibility_tier": "STRICT_ISOLATED",
                    "owner_org_codes": ["ORG_A"],
                    "effective_acl_roles": ["ROLE_ANALYST"],
                },
                nli_score=0.95,
                trigger_reason="MANUAL_ESCALATION",
            )
        assert (
            await client.post(
                "/v1/governance/reviews:decide",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p03-3d-a-approve-ifrs"),
                json={
                    "review_id": rv_ifrs.review_id,
                    "approve": True,
                    "operator_id": "gov_a",
                    "reason": "mint_collision_evaded_ifrs9",
                },
            )
        ).status_code == 200
        ent_ifrs_iso = next(
            e
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.entity_type == "PolicyDoc"
            and e.canonical_name == "IFRS9"
            and "OWNER_ORG:ORG_A" in e.normalized_aliases
        )
        idid = next(
            a.split(":", 1)[1]
            for a in ent_ifrs_iso.normalized_aliases
            if a.startswith("DOC_ID:ext_ORG_A_IFRS9_")
        )

        # ORG_A updates `ent_ifrs_iso` in `facts:batch` -> 200 OK (not 403!)
        r_38 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p03-3d-a-upd-ifrs"),
            json={
                "batch_source": "R8_P03_A",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 90,
                "entities": [
                    {
                        "entity_id": ent_ifrs_iso.entity_id,
                        "entity_type": "PolicyDoc",
                        "canonical_name": "IFRS9（国际财务报告准则第9号）",
                        "normalized_aliases": ["国际准则9号"],
                    },
                    {
                        "entity_id": "ent_at_3d",
                        "entity_type": "PolicyDoc",
                        "canonical_name": "甲国际准则主条目",
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_at_3d",
                        "obj_entity_id": ent_ifrs_iso.entity_id,
                        "rel_type": "SUPPLEMENTS",
                        "valid_from": "2026-02-02",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r_38.status_code == 200

        # ORG_A merges `ent_ifrs_iso -> ent_at_3d` -> `DOC_ID:{idid}` retained on `ent_at_3d`, and subsequent update succeeds!
        r_mrg_3d = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p03-3d-a-merge"),
            json={
                "action_type": "MERGE",
                "source_entity_id": ent_ifrs_iso.entity_id,
                "target_entity_id": "ent_at_3d",
                "operator_id": "gov_a",
                "reason": "merge_ifrs_iso_into_at",
            },
        )
        assert r_mrg_3d.status_code == 200
        ent_at = rt.storage.relational.entities["ent_at_3d"]  # type: ignore[attr-defined]
        assert f"DOC_ID:{idid}" in ent_at.normalized_aliases
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p03-3d-a-upd-at"),
                json={
                    "batch_source": "R8_P03_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_at_3d",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲国际准则主条目（合并定稿）",
                        },
                        {
                            "entity_id": "ent_a_3d_ref",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲配套细则",
                        },
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_a_3d_ref",
                            "obj_entity_id": "ent_at_3d",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-02-03",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_A"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200

        # `extract_ext_or_prov_doc_owner_org` handles uppercase regulation codes + 8-hex collision suffixes,
        # foreign STRICT_ISOLATED citations never block cross-org PUBLIC_FULL stub MERGE, and PolicyDoc SPLIT restores PUBLIC_FULL!
        from kanonrag.core.codecs.ids import extract_ext_or_prov_doc_owner_org

        assert extract_ext_or_prov_doc_owner_org("ext_ORG_A_IFRS9_1a2b3c4d") == "ORG_A"
        assert (
            extract_ext_or_prov_doc_owner_org("ext_ORG_A_SUB_IFRS9_1a2b3c4d")
            == "ORG_A_SUB"
        )
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-pubstub-b-seed"),
                json={
                    "batch_source": "R8_P03_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_b_pub_stub_3b",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "乙公开待跨机构合并存根",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_b_pub_stub_3b",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_C", roles=w_roles, idem="r8p03-pubstub-c-cite"),
                json={
                    "batch_source": "R8_P03_C",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_c_sec_3b",
                            "obj_entity_id": "ent_b_pub_stub_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-02",
                            "effective_visibility_tier": "STRICT_ISOLATED",
                            "owner_org_codes": ["ORG_C"],
                            "effective_acl_roles": ["ROLE_ANALYST"],
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p03-pubstub-a-tgt"),
                json={
                    "batch_source": "R8_P03_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": "ent_a_pub_host_3b",
                            "entity_type": "PolicyDoc",
                            "canonical_name": "甲公开合并宿主制度",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": "ent_a_pub_host_3b",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "SUPPLEMENTS",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        rm_pubstub = await client.post(
            "/v1/governance/entities:merge",
            headers=_headers("ORG_B", roles=w_roles, idem="r8p03-pubstub-b-mrg"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_b_pub_stub_3b",
                "target_entity_id": "ent_a_pub_host_3b",
                "operator_id": "gov_b",
                "reason": "merge_pub_stub_despite_foreign_c_cite",
            },
        )
        assert rm_pubstub.status_code == 200
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_D", roles=w_roles, idem="r8p03-pubstub-d-repush"),
                json={
                    "batch_source": "R8_P03_D",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 95,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_a_pub_host_3b",
                            "obj_entity_id": "ent_b_anc_3b",
                            "rel_type": "REFERS_TO",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_B", roles=w_roles, idem="r8p03-pubstub-b-split"),
                json={
                    "action_type": "SPLIT",
                    "source_entity_id": "ent_b_pub_stub_3b",
                    "parent_merge_id": rm_pubstub.json()["lineage_id"],
                    "operator_id": "gov_b",
                    "reason": "split_pub_stub_restores_pub_vis",
                },
            )
        ).status_code == 200
        await rt.sync_once()
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_b_pub_stub_3b")].visibility_tier  # type: ignore[attr-defined]
            == "PUBLIC_FULL"
        )
        assert (
            rt.storage.relational.graph_embeddings[mid][("ENTITY", "ent_a_pub_host_3b")].visibility_tier  # type: ignore[attr-defined]
            == "PUBLIC_FULL"
        )


@pytest.mark.asyncio
async def test_r8_p1_1_facts_batch_merged_cert_no_redirect_and_conflicting_eid_cert_rejection() -> None:
    """R8-P1-1:
    1. `4-2` & `4-2b`: Supplying BOTH `entity_id` (`raw_eid`, existing or brand-new) AND `cert_no` where `find_entity_by_cert_hmac` (or `batch_cert_to_eid`) resolves to a different entity ID than `res_raw_eid` rejects immediately with `400 INVALID_ARGUMENT` (never split-brain or `404`).
    2. `4-4`: When `find_entity_by_cert_hmac` hits a `MERGED` certified entity `eid1` (merged into `eid2`) and `raw_eid is None` (or `res_raw_eid == eid2`), `submit_facts_batch` transparently redirects to `eid2` (`200 OK`), preserves `eid2`'s own `canonical_name`, `risk_status`, and immutable `cert_no_*` (merging only public aliases), and maps `batch_cert_to_eid[(etype, cert_hmac)] = eid2` so `facts[]` using `subj_cert_no = c1` resolve cleanly to `eid2`.
    """
    from kanonrag.core.codecs.crypto import compute_cert_no_hmac

    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    w_roles = "ROLE_INGEST_WRITER,ROLE_KG_GOVERNOR,ROLE_ANALYST"

    c1 = "91310000747474741X"
    c2 = "91310000747474742X"
    c3 = "91310000747474743X"
    c_same_batch = "91310000747474744X"
    c_unused = "91310000747474745X"
    hmac_c2 = compute_cert_no_hmac(c2, rt.settings.cert_hmac_key)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p11-seed"),
                json={
                    "batch_source": "R8_P11_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [
                        {
                            "entity_type": "Company",
                            "canonical_name": "甲原吸收合并前企业",
                            "cert_no": c1,
                        },
                        {
                            "entity_type": "Company",
                            "canonical_name": "甲存续主认证集团",
                            "cert_no": c2,
                        },
                        {
                            "entity_type": "Company",
                            "canonical_name": "甲交易对手企业",
                            "cert_no": c3,
                        },
                        {
                            "entity_id": "ent_prov_42",
                            "entity_type": "Company",
                            "canonical_name": "甲未核验临时主体",
                        },
                    ],
                    "facts": [
                        {
                            "subj_cert_no": c2,
                            "subj_entity_type": "Company",
                            "obj_cert_no": c3,
                            "obj_entity_type": "Company",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-R8P11-SEED",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        by_name = {
            e.canonical_name: e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
        }
        eid1 = by_name["甲原吸收合并前企业"]
        eid2 = by_name["甲存续主认证集团"]
        eid3 = by_name["甲交易对手企业"]

        # 4-2: Existing `ent_prov_42` + `cert_no=c1` (registered to `eid1`) -> 400 INVALID_ARGUMENT
        r_42 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p11-4-2-existing"),
            json={
                "batch_source": "R8_P11_A",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_id": "ent_prov_42",
                        "entity_type": "Company",
                        "canonical_name": "企图覆盖已存在认证主体名",
                        "cert_no": c1,
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_prov_42",
                        "obj_entity_id": eid3,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-42",
                        "valid_from": "2026-02-01",
                    }
                ],
            },
        )
        assert r_42.status_code == 400
        assert rt.storage.relational.entities["ent_prov_42"].cert_no_hmac is None  # type: ignore[attr-defined]
        assert rt.storage.relational.entities[eid1].canonical_name == "甲原吸收合并前企业"  # type: ignore[attr-defined]

        # 4-2b: Brand-new `entity_id` + `cert_no=c1` + `facts[]` referencing that brand-new `entity_id` -> 400 (NOT 404!)
        r_42b = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p11-4-2b-brandnew"),
            json={
                "batch_source": "R8_P11_A",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_id": "ent_brand_new_42b",
                        "entity_type": "Company",
                        "canonical_name": "新ID撞已存在证号",
                        "cert_no": c1,
                    }
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_brand_new_42b",
                        "obj_entity_id": eid3,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-42B",
                        "valid_from": "2026-02-01",
                    }
                ],
            },
        )
        assert r_42b.status_code == 400
        assert "ent_brand_new_42b" not in rt.storage.relational.entities  # type: ignore[attr-defined]

        # Same-batch conflicting `(raw_eid, cert_no)` across two distinct IDs -> 400
        r_42c = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_A", roles=w_roles, idem="r8p11-4-2c-samebatch"),
            json={
                "batch_source": "R8_P11_A",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_id": "ent_same_b1",
                        "entity_type": "Company",
                        "canonical_name": "同批一号",
                        "cert_no": c_same_batch,
                    },
                    {
                        "entity_id": "ent_same_b2",
                        "entity_type": "Company",
                        "canonical_name": "同批二号",
                        "cert_no": c_same_batch,
                    },
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_same_b1",
                        "obj_entity_id": eid3,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-42C",
                        "valid_from": "2026-02-01",
                    }
                ],
            },
        )
        assert r_42c.status_code == 400

        # 4-4: Merge `eid1 -> eid2`, then submit `cert_no=c1` (with `raw_eid=None`, `raw_eid=eid1`, and `raw_eid=eid2`) -> 200 OK!
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p11-4-4-merge"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": eid1,
                    "target_entity_id": eid2,
                    "operator_id": "gov_a",
                    "reason": "absorption_merger_c1_into_c2",
                },
            )
        ).status_code == 200

        r_44 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r8p11-4-4-redirect"),
            json={
                "batch_source": "R8_P11_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_type": "Company",
                        "canonical_name": "旧被吸收企业异名上报",
                        "normalized_aliases": ["旧证号c1补充简称"],
                        "risk_status": "违约",
                        "cert_no": c1,
                    }
                ],
                "facts": [
                    {
                        "subj_cert_no": c1,
                        "subj_entity_type": "Company",
                        "obj_entity_id": eid3,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-R8-44",
                        "valid_from": "2026-02-05",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_44.status_code == 200
        e2_after = rt.storage.relational.entities[eid2]  # type: ignore[attr-defined]
        assert e2_after.canonical_name == "甲存续主认证集团"
        assert e2_after.risk_status == "正常"
        assert e2_after.cert_no_hmac == hmac_c2
        assert "旧证号c1补充简称" in e2_after.normalized_aliases
        g44 = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "G-R8-44"
        )
        assert g44.subj_entity_id == eid2

        # Explicit `(entity_id=eid1, cert_no=c1)` and `(entity_id=eid2, cert_no=c1)` also redirect cleanly to `eid2` (200 OK)
        for explicit_eid, idem_sfx in ((eid1, "eid1"), (eid2, "eid2")):
            r_44_exp = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_B", roles=w_roles, idem=f"r8p11-4-4-{idem_sfx}"),
                json={
                    "batch_source": "R8_P11_B",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [
                        {
                            "entity_id": explicit_eid,
                            "entity_type": "Company",
                            "canonical_name": "旧企业异名2",
                            "normalized_aliases": [f"简称_{idem_sfx}"],
                            "risk_status": "关注",
                            "cert_no": c1,
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": explicit_eid,
                            "obj_entity_id": eid3,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": f"G-R8-44-{idem_sfx}",
                            "valid_from": "2026-02-06",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
            assert r_44_exp.status_code == 200

        e2_final = rt.storage.relational.entities[eid2]  # type: ignore[attr-defined]
        assert e2_final.canonical_name == "甲存续主认证集团"
        assert e2_final.risk_status == "正常"
        assert e2_final.cert_no_hmac == hmac_c2
        assert "简称_eid1" in e2_final.normalized_aliases
        assert "简称_eid2" in e2_final.normalized_aliases

        # Meanwhile, genuinely mismatched cert_no overwrites `(eid1, c2)` and `(eid2, c_unused)` still reject with 400!
        for bad_eid, bad_cert, bad_tag in ((eid1, c2, "eid1-c2"), (eid2, c_unused, "eid2-unused")):
            r_bad = await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem=f"r8p11-bad-{bad_tag}"),
                json={
                    "batch_source": "R8_P11_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [
                        {
                            "entity_id": bad_eid,
                            "entity_type": "Company",
                            "canonical_name": "非法篡改证号",
                            "cert_no": bad_cert,
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": bad_eid,
                            "obj_entity_id": eid3,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": f"G-BAD-{bad_tag}",
                            "valid_from": "2026-02-07",
                        }
                    ],
                },
            )
            assert r_bad.status_code == 400

        # Conflicting `(subj_entity_id, subj_cert_no)` on `facts[]` also rejects with 400 INVALID_ARGUMENT
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p11-bad-fact-ep-conflict"),
                json={
                    "batch_source": "R8_P11_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [],
                    "facts": [
                        {
                            "subj_entity_id": "ent_prov_42",
                            "subj_cert_no": c1,
                            "subj_entity_type": "Company",
                            "obj_entity_id": eid3,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-BAD-FACT-EP",
                            "valid_from": "2026-02-08",
                        }
                    ],
                },
            )
        ).status_code == 400

        # 2-hop MERGED `cert_no` redirect (`eid1 -> eid2 -> eid3`): submitting `cert_no=c1` redirects 2 hops to `eid3`!
        c4 = "91310000747474746X"
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p11-4-4-c4-seed"),
                json={
                    "batch_source": "R8_P11_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 100,
                    "entities": [
                        {
                            "entity_type": "Company",
                            "canonical_name": "甲独立对手企业四",
                            "cert_no": c4,
                        }
                    ],
                    "facts": [
                        {
                            "subj_cert_no": c3,
                            "subj_entity_type": "Company",
                            "obj_cert_no": c4,
                            "obj_entity_type": "Company",
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-R8P11-C4",
                            "valid_from": "2026-01-01",
                        }
                    ],
                },
            )
        ).status_code == 200
        eid4 = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()  # type: ignore[attr-defined]
            if e.canonical_name == "甲独立对手企业四"
        )
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p11-4-4-merge-2hop"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": eid2,
                    "target_entity_id": eid3,
                    "operator_id": "gov_a",
                    "reason": "2hop_absorption_c2_into_c3",
                },
            )
        ).status_code == 200
        r_44_2hop = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r8p11-4-4-2hop-redirect"),
            json={
                "batch_source": "R8_P11_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_type": "Company",
                        "canonical_name": "二跳被吸收旧名",
                        "normalized_aliases": ["二跳旧证号简称"],
                        "cert_no": c1,
                    }
                ],
                "facts": [
                    {
                        "subj_cert_no": c1,
                        "subj_entity_type": "Company",
                        "obj_entity_id": eid4,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-R8-44-2HOP",
                        "valid_from": "2026-02-09",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_44_2hop.status_code == 200
        e3_after = rt.storage.relational.entities[eid3]  # type: ignore[attr-defined]
        assert e3_after.canonical_name == "甲交易对手企业"
        assert "二跳旧证号简称" in e3_after.normalized_aliases
        g44_2hop = next(
            f
            for f in rt.storage.relational.facts.values()  # type: ignore[attr-defined]
            if f.external_biz_key == "G-R8-44-2HOP"
        )
        assert g44_2hop.subj_entity_id == eid3

        # Brand-new `cert_no` (`raw_eid=None`) whose deterministic `make_entity_id(etype, cert_no_hmac=...)` slot was
        # previously pre-squatted by a PROVISIONAL entity & MERGED mints a clean non-colliding ID (`200 OK`, never `422`)!
        c5_fresh = "91310000747474747X"
        det_c5 = make_entity_id(
            "Company", cert_no_hmac=compute_cert_no_hmac(c5_fresh, rt.settings.cert_hmac_key)
        )
        assert (
            await client.post(
                "/v1/ingestion/facts:batch",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p11-squat-det-c5"),
                json={
                    "batch_source": "R8_P11_A",
                    "source_channel": "STRUCTURED_SYNC",
                    "default_authority_rank": 90,
                    "entities": [
                        {
                            "entity_id": det_c5,
                            "entity_type": "Company",
                            "canonical_name": "甲抢注证号确定性槽位临时主体",
                        }
                    ],
                    "facts": [
                        {
                            "subj_entity_id": det_c5,
                            "obj_entity_id": eid4,
                            "rel_type": "GUARANTEES",
                            "external_biz_key": "G-R8P11-DET-SQUAT",
                            "valid_from": "2026-01-01",
                            "effective_visibility_tier": "PUBLIC_FULL",
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/v1/governance/entities:merge",
                headers=_headers("ORG_A", roles=w_roles, idem="r8p11-merge-det-c5"),
                json={
                    "action_type": "MERGE",
                    "source_entity_id": det_c5,
                    "target_entity_id": eid4,
                    "operator_id": "gov_a",
                    "reason": "merge_squatted_det_c5",
                },
            )
        ).status_code == 200
        r_c5_real = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_headers("ORG_B", roles=w_roles, idem="r8p11-submit-real-c5"),
            json={
                "batch_source": "R8_P11_B",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_type": "Company",
                        "canonical_name": "乙真实新持证企业五",
                        "cert_no": c5_fresh,
                    }
                ],
                "facts": [
                    {
                        "subj_cert_no": c5_fresh,
                        "subj_entity_type": "Company",
                        "obj_entity_id": eid4,
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "G-R8P11-REAL-C5",
                        "valid_from": "2026-02-10",
                        "effective_visibility_tier": "PUBLIC_FULL",
                    }
                ],
            },
        )
        assert r_c5_real.status_code == 200
        assert rt.storage.relational.entities[det_c5].entity_status == "MERGED"  # type: ignore[attr-defined]
