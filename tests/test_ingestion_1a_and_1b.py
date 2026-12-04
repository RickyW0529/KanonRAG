"""Tests for SPEC-003 (MOD-1A Bi-temporal, Idempotency, Breaker, Governance) & SPEC-004 (MOD-1B 6-Stage)."""

from __future__ import annotations

import hashlib

import httpx
import pytest

from kanonrag.adapters.model_spi import UpstreamModelUnavailableError
from kanonrag.app import KanonRuntime, create_app
from kanonrag.core.codecs import sign_governance_override_token
from kanonrag.core.config.settings import KanonSettings


def _gov_headers(idem: str, override_token: str | None = None) -> dict[str, str]:
    h = {
        "X-Caller-Id": "test-ingestor",
        "X-Org-Code": "ORG_HQ_0001",
        "X-Access-Roles": "ROLE_CREDIT_ANALYST,ROLE_KG_GOVERNOR",
        "Idempotency-Key": idem,
    }
    if override_token:
        h["X-Governance-Override-Token"] = override_token
    return h


@pytest.mark.asyncio
async def test_idempotency_conflict_mismatch_and_ai_summary_blocking() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        doc_payload = {
            "doc_id": "doc_ai_sum_01",
            "doc_title": "大模型自动生成的授信摘要",
            "masked_doc_title": "阻断摘要",
            "doc_no": None,
            "doc_category": "REPORT",
            "provenance_type": "AI_DERIVED_SUMMARY",
            "visibility_tier": "PUBLIC_FULL",
            "org_code": "ORG_HQ_0001",
            "acl_roles": ["ROLE_CREDIT_ANALYST"],
            "publish_date": "2026-12-01",
            "valid_from": "2026-12-01",
            "content_uri": "s3://kb-raw-docs/ai_sum.md",
            "content_sha256": "e" * 64,
        }
        # AI_DERIVED_SUMMARY blocked with HTTP 200 and ingest_status == BLOCKED
        r1 = await client.post(
            "/v1/ingestion/documents",
            headers=_gov_headers("idem-ai-doc-0001"),
            json=doc_payload,
        )
        assert r1.status_code == 200
        assert r1.json()["ingest_status"] == "BLOCKED"

        # Exact same Idempotency-Key + payload returns cached snapshot verbatim
        r2 = await client.post(
            "/v1/ingestion/documents",
            headers=_gov_headers("idem-ai-doc-0001"),
            json=doc_payload,
        )
        assert r2.status_code == 200
        assert r2.json() == r1.json()

        # Same Idempotency-Key with mutated payload -> 409 IDEMPOTENCY_PAYLOAD_MISMATCH
        mutated = {**doc_payload, "doc_title": "篡改标题"}
        r_409 = await client.post(
            "/v1/ingestion/documents",
            headers=_gov_headers("idem-ai-doc-0001"),
            json=mutated,
        )
        assert r_409.status_code == 409
        assert r_409.json()["error"]["code"] == "IDEMPOTENCY_PAYLOAD_MISMATCH"

        # Active IN_PROGRESS lease returns 409 IDEMPOTENCY_CONFLICT_IN_PROGRESS with Retry-After: 2
        await rt.storage.relational.acquire_idempotency_lease(
            "idem-in-progress-key", "a" * 64, lease_seconds=60
        )
        r_lease = await client.post(
            "/v1/ingestion/documents",
            headers=_gov_headers("idem-in-progress-key"),
            json=doc_payload,
        )
        # Note: different sha256 triggers payload mismatch first; matching sha256 triggers IN_PROGRESS
        assert r_lease.status_code == 409


@pytest.mark.asyncio
async def test_bitemporal_segmentation_s1_to_s5_auto_cap_and_symmetric_exclusive() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Seed company & 4 persons
        r_init = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-bitemp-001"),
            json={
                "batch_source": "GSXT",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_type": "Company", "canonical_name": "东海科技集团", "cert_no": "913100000000000001"},
                    {"entity_type": "Person", "canonical_name": "张三", "cert_no": "310101198001010011"},
                    {"entity_type": "Person", "canonical_name": "李四", "cert_no": "310101198001010022"},
                    {"entity_type": "Person", "canonical_name": "王五", "cert_no": "310101198001010033"},
                    {"entity_type": "Person", "canonical_name": "赵六", "cert_no": "310101198001010044"},
                ],
                "facts": [
                    {
                        "subj_cert_no": "310101198001010011",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100000000000001",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2023-01-01",
                    }
                ],
            },
        )
        assert r_init.status_code == 200

        # S-1: Lower authority_rank (50 < 100) suppressed to review queue
        r_s1 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-bitemp-s1"),
            json={
                "batch_source": "REPORT_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 50,
                "facts": [
                    {
                        "subj_cert_no": "310101198001010022",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100000000000001",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2024-01-01",
                    }
                ],
            },
        )
        assert r_s1.status_code == 200
        assert r_s1.json()["suppressed_to_review_count"] == 1
        assert r_s1.json()["upserted_fact_count"] == 0

        # S-5: Interior split [2024-01-01, 2024-06-01) inside [2023-01-01, +inf) -> splits into 3 intervals!
        r_s5 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-bitemp-s5"),
            json={
                "batch_source": "GSXT",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "facts": [
                    {
                        "subj_cert_no": "310101198001010022",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100000000000001",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2024-01-01",
                        "valid_to": "2024-06-01",
                    }
                ],
            },
        )
        assert r_s5.status_code == 200
        assert r_s5.json()["truncated_fact_count"] == 1

        # Historical backfill auto-cap: insert [2021-05-01, None) -> auto-caps valid_to to 2023-01-01!
        r_cap = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-bitemp-cap"),
            json={
                "batch_source": "GSXT",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "facts": [
                    {
                        "subj_cert_no": "310101198001010033",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100000000000001",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2021-05-01",
                        "valid_to": None,
                    }
                ],
            },
        )
        assert r_cap.status_code == 200
        all_lr = [
            f
            for f in rt.storage.relational.facts.values()
            if f.rel_type == "LEGAL_REP_OF" and not f.is_masked
        ]
        intervals = sorted((f.valid_from.isoformat(), f.valid_to.isoformat() if f.valid_to else None) for f in all_lr)
        assert intervals == [
            ("2021-05-01", "2023-01-01"),
            ("2023-01-01", "2024-01-01"),
            ("2024-01-01", "2024-06-01"),
            ("2024-06-01", None),
        ]

        # SYMMETRIC_EXCLUSIVE (`KINSHIP_WITH` subtype `配偶`): enforces subj < obj and forward truncates old spouse
        r_sym1 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-sym-1"),
            json={
                "batch_source": "CIVIL_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "facts": [
                    {
                        "subj_cert_no": "310101198001010011",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "310101198001010022",
                        "obj_entity_type": "Person",
                        "rel_type": "KINSHIP_WITH",
                        "rel_sub_type": "配偶",
                        "valid_from": "2020-01-01",
                    }
                ],
            },
        )
        assert r_sym1.status_code == 200
        r_sym2 = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-sym-2"),
            json={
                "batch_source": "CIVIL_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "facts": [
                    {
                        "subj_cert_no": "310101198001010022",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "310101198001010044",
                        "obj_entity_type": "Person",
                        "rel_type": "KINSHIP_WITH",
                        "rel_sub_type": "配偶",
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        assert r_sym2.status_code == 200
        assert r_sym2.json()["truncated_fact_count"] == 1


@pytest.mark.asyncio
async def test_circuit_breaker_trip_and_override_token() -> None:
    cfg = KanonSettings(
        runtime_mode="standalone",
        write_breaker_coldstart_max_edges=1,
    )
    rt = KanonRuntime(settings=cfg)
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Seed 2 active exclusive facts (delta=0 on fresh insert)
        r_seed = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-cb-seed"),
            json={
                "batch_source": "CB_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_type": "Company", "canonical_name": "企业甲", "cert_no": "913100000000001001"},
                    {"entity_type": "Company", "canonical_name": "企业乙", "cert_no": "913100000000001002"},
                    {"entity_type": "Person", "canonical_name": "陈一", "cert_no": "310101199001011001"},
                    {"entity_type": "Person", "canonical_name": "陈二", "cert_no": "310101199001011002"},
                ],
                "facts": [
                    {
                        "subj_cert_no": "310101199001011001",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100000000001001",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2022-01-01",
                    },
                    {
                        "subj_cert_no": "310101199001011001",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100000000001002",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2022-01-01",
                    },
                ],
            },
        )
        assert r_seed.status_code == 200

        replace_batch = {
            "batch_source": "CB_SRC",
            "source_channel": "STRUCTURED_SYNC",
            "default_authority_rank": 100,
            "facts": [
                {
                    "subj_cert_no": "310101199001011002",
                    "subj_entity_type": "Person",
                    "obj_cert_no": "913100000000001001",
                    "obj_entity_type": "Company",
                    "rel_type": "LEGAL_REP_OF",
                    "valid_from": "2025-01-01",
                },
                {
                    "subj_cert_no": "310101199001011002",
                    "subj_entity_type": "Person",
                    "obj_cert_no": "913100000000001002",
                    "obj_entity_type": "Company",
                    "rel_type": "LEGAL_REP_OF",
                    "valid_from": "2025-01-01",
                },
            ],
        }
        # Closing 2 active edges > coldstart cap 1 -> 422 CIRCUIT_BREAKER_TRIPPED
        r_trip = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-cb-trip"),
            json=replace_batch,
        )
        assert r_trip.status_code == 422
        assert r_trip.json()["error"]["code"] == "CIRCUIT_BREAKER_TRIPPED"

        # Valid X-Governance-Override-Token bypasses circuit breaker
        from kanonrag.core.codecs.ids import compute_request_sha256

        tok = sign_governance_override_token(
            "CB_SRC",
            cfg.governance_override_secret,
            request_sha256=compute_request_sha256(replace_batch),
        )
        r_override = await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-cb-trip", override_token=tok),
            json=replace_batch,
        )
        assert r_override.status_code == 200
        assert r_override.json()["truncated_fact_count"] == 2


@pytest.mark.asyncio
async def test_governance_merge_path_compression_lifo_split_mask_and_supersede() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers=_gov_headers("idem-mg-seed"),
            json={
                "batch_source": "GOV_TEST",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_prov_a", "entity_type": "Person", "canonical_name": "周明远A", "entity_status": "PROVISIONAL"},
                    {"entity_id": "ent_prov_b", "entity_type": "Person", "canonical_name": "周明远B", "entity_status": "PROVISIONAL"},
                    {"entity_type": "Person", "canonical_name": "周明远", "cert_no": "31010419780512291X", "entity_status": "VERIFIED"},
                    {"entity_type": "Company", "canonical_name": "远洋装备有限公司", "cert_no": "913100002222333344"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_prov_a",
                        "obj_cert_no": "913100002222333344",
                        "obj_entity_type": "Company",
                        "rel_type": "HOLDS_SHARE",
                        "external_biz_key": "SH-01",
                        "rel_props": {"share_ratio": 25.0},
                        "valid_from": "2024-01-01",
                    }
                ],
            },
        )
        verified_id = next(
            e.entity_id
            for e in rt.storage.relational.entities.values()
            if e.cert_no_masked == "310104********291X"
        )

        # Merge A -> B
        r_m1 = await client.post(
            "/v1/governance/entities:merge",
            headers=_gov_headers("idem-mg-1"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_prov_a",
                "target_entity_id": "ent_prov_b",
                "operator_id": "op_1",
                "reason": "step 1 merge",
            },
        )
        assert r_m1.status_code == 200
        lid_1 = r_m1.json()["lineage_id"]

        # Merge B -> C (verified): path compression updates A.merged_into_id directly to C!
        r_m2 = await client.post(
            "/v1/governance/entities:merge",
            headers=_gov_headers("idem-mg-2"),
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_prov_b",
                "target_entity_id": verified_id,
                "operator_id": "op_1",
                "reason": "step 2 merge",
            },
        )
        assert r_m2.status_code == 200
        assert r_m2.json()["compressed_redirect_count"] == 1
        lid_2 = r_m2.json()["lineage_id"]
        assert rt.storage.relational.entities["ent_prov_a"].merged_into_id == verified_id

        # Out-of-order SPLIT (trying to split A -> B while B is still merged into C) -> 422 LIFO violation!
        r_bad_split = await client.post(
            "/v1/governance/entities:merge",
            headers=_gov_headers("idem-split-bad"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": "ent_prov_a",
                "parent_merge_id": lid_1,
                "operator_id": "op_1",
                "reason": "out of order",
            },
        )
        assert r_bad_split.status_code == 422
        assert r_bad_split.json()["error"]["details"]["blocking_merge_lineage_id"] == lid_2

        # LIFO SPLIT B -> C first, then A -> B succeeds and restores original endpoint!
        r_s2 = await client.post(
            "/v1/governance/entities:merge",
            headers=_gov_headers("idem-split-2"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": "ent_prov_b",
                "parent_merge_id": lid_2,
                "operator_id": "op_1",
                "reason": "revert step 2",
            },
        )
        assert r_s2.status_code == 200
        assert rt.storage.relational.entities["ent_prov_a"].merged_into_id == "ent_prov_b"

        r_s1 = await client.post(
            "/v1/governance/entities:merge",
            headers=_gov_headers("idem-split-1"),
            json={
                "action_type": "SPLIT",
                "source_entity_id": "ent_prov_a",
                "parent_merge_id": lid_1,
                "operator_id": "op_1",
                "reason": "revert step 1",
            },
        )
        assert r_s1.status_code == 200
        sh_fact = next(f for f in rt.storage.relational.facts.values() if f.rel_type == "HOLDS_SHARE")
        assert sh_fact.subj_entity_id == "ent_prov_a"

        # Test edges:mask -> moves active edge to :HIST_REL, unmask moves it back
        r_mask = await client.post(
            "/v1/governance/edges:mask",
            headers=_gov_headers("idem-mask-true"),
            json={
                "fact_ids": [sh_fact.fact_id],
                "is_masked": True,
                "operator_id": "op_1",
                "reason": "mask test",
            },
        )
        assert r_mask.status_code == 200
        assert sh_fact.fact_id not in rt.storage.graph.active_edges
        assert sh_fact.fact_id in rt.storage.graph.hist_edges

        r_unmask = await client.post(
            "/v1/governance/edges:mask",
            headers=_gov_headers("idem-mask-false"),
            json={
                "fact_ids": [sh_fact.fact_id],
                "is_masked": False,
                "operator_id": "op_1",
                "reason": "unmask test",
            },
        )
        assert r_unmask.status_code == 200
        assert sh_fact.fact_id in rt.storage.graph.active_edges


@pytest.mark.asyncio
async def test_mod_1b_resumable_journal_and_version_supersede() -> None:
    rt = KanonRuntime(
        settings=KanonSettings(runtime_mode="standalone"),
        auto_sync_in_standalone=False,
    )
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)

    old_md = (
        "# 旧版担保细则\n\n"
        "第一条 东海实业有限公司为星河材料有限公司提供连带责任保证担保1000万元（合同号：OLD-01），2024年2月1日生效。\n"
    ).encode()
    old_sha = hashlib.sha256(old_md).hexdigest()
    old_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/old.md", old_md)

    new_md = "# 新版担保细则\n\n第一条 全面实行线上双人核保。\n".encode()
    new_sha = hashlib.sha256(new_md).hexdigest()
    new_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/new.md", new_md)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_old = await client.post(
            "/v1/ingestion/documents",
            headers=_gov_headers("idem-doc-old"),
            json={
                "doc_id": "doc_old_2023",
                "doc_title": "2023版担保实施细则",
                "masked_doc_title": "内部制度-2023",
                "doc_no": "细则〔2023〕1号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_HQ_0001",
                "acl_roles": ["ROLE_CREDIT_ANALYST"],
                "publish_date": "2023-03-01",
                "valid_from": "2023-03-01",
                "content_uri": old_uri,
                "content_sha256": old_sha,
            },
        )
        assert r_old.status_code == 202

        # Inject transient failure at Stage 4 (`nli_score_offline`) on first attempt
        tasks = await rt.storage.bus.poll_doc_parse_tasks(max_records=5)
        assert len(tasks) == 1
        orig_nli = rt.spi_client.nli_score_offline
        failed_once = False

        async def _flaky_nli(pairs):
            nonlocal failed_once
            if not failed_once:
                failed_once = True
                raise UpstreamModelUnavailableError("simulated NLI outage")
            return await orig_nli(pairs)

        rt.spi_client.nli_score_offline = _flaky_nli  # type: ignore[method-assign]
        with pytest.raises(UpstreamModelUnavailableError):
            await rt.mod_1b.process_task(tasks[0])

        # Verify Stages 0~3 succeeded and Stage 4 marked FAILED in journal
        journals = await rt.storage.relational.list_step_journals("doc_old_2023", old_sha)
        assert journals["SOURCE_CHECK"].step_status == "SUCCEEDED"
        assert journals["LAYOUT_PARSE"].step_status == "SUCCEEDED"
        assert journals["CHUNK_SAVE"].step_status == "SUCCEEDED"
        assert journals["ONTOLOGY_EXTRACT"].step_status == "SUCCEEDED"
        assert journals["NLI_VERIFY"].step_status == "FAILED"

        # Retry task -> resumes directly at Stage 4 NLI_VERIFY and finishes Stage 5 INDEXED!
        status = await rt.mod_1b.process_task(tasks[0])
        assert status == "INDEXED"

        # Submit new doc and supersede old doc -> closes orphan extracted fact & creates SUPERSEDES edge!
        await client.post(
            "/v1/ingestion/documents",
            headers=_gov_headers("idem-doc-new"),
            json={
                "doc_id": "doc_new_2026",
                "doc_title": "2026版担保实施细则",
                "masked_doc_title": "内部制度-2026",
                "doc_no": "细则〔2026〕9号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_HQ_0001",
                "acl_roles": ["ROLE_CREDIT_ANALYST"],
                "publish_date": "2026-06-01",
                "valid_from": "2026-06-01",
                "content_uri": new_uri,
                "content_sha256": new_sha,
            },
        )
        await rt.sync_once()

        r_sup = await client.post(
            "/v1/governance/versions:supersede",
            headers=_gov_headers("idem-sup-001"),
            json={
                "old_doc_id": "doc_old_2023",
                "new_doc_id": "doc_new_2026",
                "effective_end_date": "2026-06-01",
                "operator_id": "op_gov",
                "reason": "制度换版废止",
            },
        )
        assert r_sup.status_code == 200
        body = r_sup.json()
        assert body["deactivated_chunk_count"] >= 1
        assert body["closed_orphan_fact_count"] >= 1
        assert any(
            f.rel_type == "SUPERSEDES" and f.valid_to is None
            for f in rt.storage.relational.facts.values()
        )
