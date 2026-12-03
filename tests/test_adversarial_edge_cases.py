"""Adversarial & boundary edge-case tests across Subsystems 1, 2, 3, and 4."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from kanonrag.app import KanonRuntime, create_app
from kanonrag.core.codecs import compute_bucket_id
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.models import (
    ChunkRecord,
    DocumentRecord,
    EntityRecord,
    FactRecord,
    RawRecallBundle,
)
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import TxOpCounter
from kanonrag.ingestion.mod_1a_tx_writer.governance import execute_review_decision_in_tx
from kanonrag.ingestion.mod_1b_doc_pipeline.chunker import build_chunks_and_doc_entities
from kanonrag.retrieval.mod_3c_subgraph_ranker.tripartite_ppr import run_tripartite_appr


@pytest.mark.asyncio
async def test_tripartite_appr_empty_graph_isolated_nodes_and_800_node_rigid_quota() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    rules = await rt.storage.relational.list_active_ontology_rules()

    # 1. Empty graph short-circuit -> no ZeroDivisionError
    empty_bundle = RawRecallBundle()
    ranked_empty, r_empty = run_tripartite_appr(
        bundle=empty_bundle,
        ordered_chunks=[],
        expansion_source={},
        chunk_struct_edges=[],
        seed_priors={},
        fact_priors={},
        rrf_scores={},
        ontology_rules=rules,
    )
    assert ranked_empty.entities == []
    assert ranked_empty.facts == []
    assert ranked_empty.chunks == []
    assert len(r_empty) == 0

    # 2. > 800 total candidates (300 entities + 400 facts + 250 chunks = 950) -> truncated to 800 (250/350/200)
    now = datetime.now(UTC)
    big_bundle = RawRecallBundle()
    for i in range(300):
        eid = f"ent_q_{i:04d}"
        big_bundle.entities[eid] = EntityRecord(
            entity_id=eid,
            entity_type="Company",
            canonical_name=f"测试公司{i}",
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
            created_at=now,
            updated_at=now,
        )
    for i in range(400):
        fid = f"fct_q_{i:04d}"
        big_bundle.facts[fid] = FactRecord(
            fact_id=fid,
            subj_entity_id=f"ent_q_{i % 250:04d}",
            obj_entity_id=f"ent_q_{(i + 1) % 250:04d}",
            rel_type="GUARANTEES",
            rel_sub_type="",
            external_biz_key=str(i),
            exclusivity_mode="NONE",
            rel_props={},
            source_channel="STRUCTURED_SYNC",
            authority_rank=80,
            source_chunk_ids=[],
            verbatim_quote=None,
            table_cell_ref=None,
            confidence=0.9,
            report_publish_date=None,
            valid_from=date(2025, 1, 1),
            valid_to=None,
            is_masked=False,
            effective_visibility_tier="PUBLIC_FULL",
            owner_org_codes=[],
            effective_acl_roles=[],
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            ingested_at=now,
            invalidated_at=None,
        )
    chunks_in: list[ChunkRecord] = []
    for i in range(250):
        cid = f"chk_q_{i:04d}"
        chunks_in.append(
            ChunkRecord(
                chunk_id=cid,
                doc_id="doc_q",
                parent_chunk_id=None,
                prev_chunk_id=None,
                chunk_type="CLAUSE_BODY",
                page_no=1,
                section_path="正文",
                raw_text="孤立切片文本无实体提及",
                contextualized_text="[ | 制度 | 正文 | ] 孤立切片文本无实体提及",
                table_coord_meta=None,
                tsv_tokens=["孤立切片"],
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

    # All-zero priors trigger uniform restart fallback `1/N`
    ranked_big, r_vec = run_tripartite_appr(
        bundle=big_bundle,
        ordered_chunks=chunks_in,
        expansion_source={},
        chunk_struct_edges=[],
        seed_priors={},
        fact_priors={},
        rrf_scores={},
        ontology_rules=rules,
    )
    assert len(ranked_big.entities) == 250
    assert len(ranked_big.facts) == 350
    assert len(ranked_big.chunks) == 200
    assert len(r_vec) == 800
    assert abs(float(r_vec.sum()) - 1.0) < 1e-6


@pytest.mark.asyncio
async def test_s4_front_truncation_and_symmetric_exclusive_merge_swap_revert() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)
    headers = {
        "X-Caller-Id": "edge-tester",
        "X-Org-Code": "ORG_HQ",
        "X-Access-Roles": "ROLE_KG_GOVERNOR",
    }

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. S-4 Right-side front truncation:
        #    Existing E = [2023-06-01, None), insert N = [2023-01-01, 2024-01-01)
        #    -> E masked, right clone [2024-01-01, None) created, N [2023-01-01, 2024-01-01) created!
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-s4-1"},
            json={
                "batch_source": "S4_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_comp_s4", "entity_type": "Company", "canonical_name": "前截断测试公司"},
                    {"entity_id": "ent_p_old", "entity_type": "Person", "canonical_name": "旧法人"},
                    {"entity_id": "ent_p_front", "entity_type": "Person", "canonical_name": "前段法人"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_p_old",
                        "obj_entity_id": "ent_comp_s4",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2023-06-01",
                    }
                ],
            },
        )
        r_s4 = await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-s4-2"},
            json={
                "batch_source": "S4_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "facts": [
                    {
                        "subj_entity_id": "ent_p_front",
                        "obj_entity_id": "ent_comp_s4",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2023-01-01",
                        "valid_to": "2024-01-01",
                    }
                ],
            },
        )
        assert r_s4.status_code == 200
        s4_intervals = sorted(
            (f.subj_entity_id, f.valid_from.isoformat(), f.valid_to.isoformat() if f.valid_to else None)
            for f in rt.storage.relational.facts.values()
            if f.obj_entity_id == "ent_comp_s4" and not f.is_masked
        )
        assert s4_intervals == [
            ("ent_p_front", "2023-01-01", "2024-01-01"),
            ("ent_p_old", "2024-01-01", None),
        ]

        # 2. SYMMETRIC_EXCLUSIVE merge with endpoint swap (`ent_a_src` < `ent_m_spouse` < `ent_z_tgt`)
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-swap-seed"},
            json={
                "batch_source": "SWAP_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_a_src", "entity_type": "Person", "canonical_name": "林一", "entity_status": "PROVISIONAL"},
                    {"entity_id": "ent_m_spouse", "entity_type": "Person", "canonical_name": "林配偶", "entity_status": "VERIFIED"},
                    {"entity_id": "ent_z_tgt", "entity_type": "Person", "canonical_name": "林一正式", "entity_status": "VERIFIED"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_a_src",
                        "obj_entity_id": "ent_m_spouse",
                        "rel_type": "KINSHIP_WITH",
                        "rel_sub_type": "配偶",
                        "valid_from": "2022-05-20",
                    }
                ],
            },
        )
        r_merge = await client.post(
            "/v1/governance/entities:merge",
            headers={**headers, "Idempotency-Key": "idem-swap-merge"},
            json={
                "action_type": "MERGE",
                "source_entity_id": "ent_a_src",
                "target_entity_id": "ent_z_tgt",
                "operator_id": "op_swap",
                "reason": "test symmetric swap",
            },
        )
        assert r_merge.status_code == 200
        spouse_fact = next(
            f for f in rt.storage.relational.facts.values() if f.rel_type == "KINSHIP_WITH"
        )
        # Because ent_z_tgt > ent_m_spouse, endpoints swapped to (ent_m_spouse, ent_z_tgt)
        assert (spouse_fact.subj_entity_id, spouse_fact.obj_entity_id) == (
            "ent_m_spouse",
            "ent_z_tgt",
        )

        # SPLIT restores original (ent_a_src, ent_m_spouse)!
        r_split = await client.post(
            "/v1/governance/entities:merge",
            headers={**headers, "Idempotency-Key": "idem-swap-split"},
            json={
                "action_type": "SPLIT",
                "source_entity_id": "ent_a_src",
                "parent_merge_id": r_merge.json()["lineage_id"],
                "operator_id": "op_swap",
                "reason": "revert symmetric swap",
            },
        )
        assert r_split.status_code == 200
        spouse_restored = next(
            f for f in rt.storage.relational.facts.values() if f.rel_type == "KINSHIP_WITH"
        )
        assert (spouse_restored.subj_entity_id, spouse_restored.obj_entity_id) == (
            "ent_a_src",
            "ent_m_spouse",
        )


@pytest.mark.asyncio
async def test_bitemporal_snapshot_late_reporting_and_post_facto_masking() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)
    headers = {
        "X-Caller-Id": "hist-tester",
        "X-Org-Code": "ORG_HQ",
        "X-Access-Roles": "ROLE_KG_GOVERNOR",
    }

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Ingest open-ended fact at T1
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-late-1"},
            json={
                "batch_source": "HIST_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_c_hist", "entity_type": "Company", "canonical_name": "历史回溯公司"},
                    {"entity_id": "ent_p_1", "entity_type": "Person", "canonical_name": "前任甲"},
                    {"entity_id": "ent_p_2", "entity_type": "Person", "canonical_name": "继任乙"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_p_1",
                        "obj_entity_id": "ent_c_hist",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2023-01-01",
                    }
                ],
            },
        )
        t_after_ingest = datetime.now(UTC) + timedelta(milliseconds=20)
        await asyncio.sleep(0.05)

        # Late-reported replacement arrives at T2 > T1, backdating change to valid_from=2024-01-01
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-late-2"},
            json={
                "batch_source": "HIST_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "facts": [
                    {
                        "subj_entity_id": "ent_p_2",
                        "obj_entity_id": "ent_c_hist",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2024-01-01",
                    }
                ],
            },
        )
        t_after_truncate = datetime.now(UTC) + timedelta(milliseconds=20)

        # Query valid_date=2024-06-01 AS OF T1 (before late report arrived) -> returns ent_p_1!
        r_before = await client.post(
            "/v1/query/snapshot:history",
            headers=headers,
            json={
                "entity_ids": ["ent_c_hist"],
                "as_of_valid_date": "2024-06-01",
                "as_of_ingested_at": t_after_ingest.isoformat(),
                "rel_types": ["LEGAL_REP_OF"],
            },
        )
        assert r_before.status_code == 200
        assert [f["subj_entity_id"] for f in r_before.json()["verified_facts"]] == ["ent_p_1"]

        # Query valid_date=2024-06-01 AS OF T2 (after late report arrived) -> returns ent_p_2!
        r_after = await client.post(
            "/v1/query/snapshot:history",
            headers=headers,
            json={
                "entity_ids": ["ent_c_hist"],
                "as_of_valid_date": "2024-06-01",
                "as_of_ingested_at": t_after_truncate.isoformat(),
                "rel_types": ["LEGAL_REP_OF"],
            },
        )
        assert r_after.status_code == 200
        assert [f["subj_entity_id"] for f in r_after.json()["verified_facts"]] == ["ent_p_2"]


@pytest.mark.asyncio
async def test_long_chunk_splitting_review_approval_followup_timeout_and_gateway_isolation(
    tmp_path: Path,
) -> None:
    # 1. Gateway physical role isolation (`read` vs `write`)
    read_only_app = create_app(settings=KanonSettings(gateway_role="read"))
    write_only_app = create_app(settings=KanonSettings(gateway_role="write"))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=read_only_app), base_url="http://ro"
    ) as ro_client:
        r_404 = await ro_client.post("/v1/ingestion/documents", json={})
        assert r_404.status_code == 404

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=write_only_app), base_url="http://wo"
    ) as wo_client:
        r_404_q = await wo_client.post("/v1/query/evidence:retrieve", json={})
        assert r_404_q.status_code == 404

    # 2. > 1200 char clause sentence split & > 40 row table split
    doc = DocumentRecord(
        doc_id="doc_split_test",
        doc_title="超长条款与大表切分测试制度",
        masked_doc_title="测试制度",
        doc_no="测发〔2026〕1号",
        doc_category="POLICY",
        provenance_type="POLICY_ORIGINAL",
        visibility_tier="PUBLIC_FULL",
        org_code="ORG_1",
        acl_roles=["R1"],
        ocr_confidence=1.0,
        ingest_status="PARSING",
        publish_date=date(2026, 1, 1),
        valid_from=date(2026, 1, 1),
        valid_to=None,
        content_uri="s3://kb-raw-docs/split.md",
        content_sha256="1" * 64,
        ingested_at=datetime.now(UTC),
        invalidated_at=None,
    )
    long_prose = "。".join(["本条款规定制造业长期授信敞口管理要求" * 20 for _ in range(5)]) + "。"
    assert len(long_prose) > 1200
    cells = [
        {"r": r, "c": 0, "row_hdr": str(r), "col_hdr": "序号", "val": str(r)}
        for r in range(45)
    ]
    blocks = [
        {"block_type": "PARAGRAPH", "page_no": 1, "section_path": "第一条", "raw_text": long_prose},
        {
            "block_type": "TABLE",
            "page_no": 2,
            "section_path": "附表",
            "raw_text": "",
            "table_coord_meta": {
                "page_span": [2, 3],
                "col_headers": ["序号"],
                "row_headers": [str(r) for r in range(45)],
                "cells": cells,
            },
        },
    ]
    chunks, _, _, _ = build_chunks_and_doc_entities(doc, blocks, datetime.now(UTC).isoformat())
    clause_chunks = [c for c in chunks if c.chunk_type == "CLAUSE_BODY"]
    table_chunks = [c for c in chunks if c.chunk_type == "TABLE_BLOCK"]
    assert len(clause_chunks) >= 2 and clause_chunks[1].prev_chunk_id == clause_chunks[0].chunk_id
    assert len(table_chunks) == 2  # 45 rows split into 25 + 20 rows

    # 3. Audit spillover file & followup recall hard timeout (`FOLLOWUP_RECALL` degraded operator) & review queue approval
    spill_file = tmp_path / "audit_spill.jsonl"
    cfg = KanonSettings(
        runtime_mode="standalone",
        query_followup_hard_timeout_ms=15,
        audit_spillover_path=str(spill_file),
        sync_reconcile_max_auto_repair=1,
    )
    rt = KanonRuntime(settings=cfg)
    rt.retrieval.audit._max_queue_size = 0  # Force immediate disk spillover
    app = create_app(runtime=rt)
    headers = {
        "X-Caller-Id": "adv-caller",
        "X-Org-Code": "ORG_1",
        "X-Access-Roles": "ROLE_KG_GOVERNOR",
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-adv-1"},
            json={
                "batch_source": "ADV_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_id": "ent_adv_1", "entity_type": "Company", "canonical_name": "领航制造有限公司"},
                    {"entity_id": "ent_adv_2", "entity_type": "Company", "canonical_name": "远航供应链有限公司"},
                ],
                "facts": [
                    {
                        "subj_entity_id": "ent_adv_1",
                        "obj_entity_id": "ent_adv_2",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "ADV-G1",
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        # Trigger AUTHORITY_RANK_SUPPRESSED review item and approve it via governance transaction
        await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-adv-low"},
            json={
                "batch_source": "ADV_LOW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 50,
                "facts": [
                    {
                        "subj_entity_id": "ent_adv_1",
                        "obj_entity_id": "ent_adv_2",
                        "rel_type": "GUARANTEES",
                        "external_biz_key": "ADV-G1",
                        "rel_props": {"amount_wanyuan": 999},
                        "valid_from": "2025-01-01",
                    }
                ],
            },
        )
        review_id = next(iter(rt.storage.relational.reviews.keys()))  # type: ignore[attr-defined]
        rules = await rt.storage.relational.list_active_ontology_rules()
        async with rt.storage.relational.transaction() as tx:
            st = await execute_review_decision_in_tx(
                tx, TxOpCounter(), review_id=review_id, approve=True, ontology_rules=rules, tx_now=datetime.now(UTC)
            )
            assert st.value == "APPROVED"

        # Simulate slow followup lexical search (> 15ms) -> records `FOLLOWUP_RECALL` degradation & writes spillover JSONL!
        orig_search = rt.storage.relational.search_chunks_lexical
        call_cnt = 0

        async def _slow_on_second_call(*args, **kwargs):
            nonlocal call_cnt
            call_cnt += 1
            if call_cnt >= 2:
                await asyncio.sleep(0.060)
            return await orig_search(*args, **kwargs)

        rt.storage.relational.search_chunks_lexical = _slow_on_second_call  # type: ignore[method-assign]
        r_q = await client.post(
            "/v1/query/evidence:retrieve",
            headers=headers,
            json={"query": "领航制造有限公司对外担保情况"},
        )
        assert r_q.status_code == 200
        assert "FOLLOWUP_RECALL" in r_q.json()["degraded_operators"]
        assert spill_file.exists() and len(spill_file.read_text().splitlines()) == 1

    # 4. MOD-2C auto-repair safety cap (> sync_reconcile_max_auto_repair == 1) pauses & raises ops alert
    await rt.sync_once()
    # Add two facts sharing the same bucket and corrupt both in Graph Store
    f_exist = next(iter(rt.storage.relational.facts.values()))  # type: ignore[attr-defined]
    b_target = compute_bucket_id(f_exist.fact_id)
    i = 0
    while True:
        cand_fid = f"fct_same_bucket_{i}"
        if compute_bucket_id(cand_fid) == b_target:
            break
        i += 1
    clone_f = FactRecord(
        fact_id=cand_fid,
        subj_entity_id="ent_adv_2",
        obj_entity_id="ent_adv_1",
        rel_type="HOLDS_SHARE",
        rel_sub_type="",
        external_biz_key="BKT",
        exclusivity_mode="NONE",
        rel_props={},
        source_channel="STRUCTURED_SYNC",
        authority_rank=100,
        source_chunk_ids=[],
        verbatim_quote=None,
        table_cell_ref=None,
        confidence=1.0,
        report_publish_date=None,
        valid_from=date(2025, 1, 1),
        valid_to=None,
        is_masked=False,
        effective_visibility_tier="PUBLIC_FULL",
        owner_org_codes=[],
        effective_acl_roles=[],
        ver_tli=f_exist.ver_tli,
        ver_lsn=f_exist.ver_lsn,
        ver_seq=f_exist.ver_seq,
        ingested_at=f_exist.ingested_at,
        invalidated_at=None,
    )
    rt.storage.relational.facts[cand_fid] = clone_f  # type: ignore[attr-defined]
    rt.storage.graph.active_edges.pop(f_exist.fact_id, None)  # type: ignore[attr-defined]

    cap_res = await rt.reconciler.reconcile_single_bucket("GRAPH_FACT", b_target)
    assert cap_res.get("paused_by_cap") is True
    assert len(rt.reconciler.ops_alerts) == 1


@pytest.mark.asyncio
async def test_ddl_resources_completeness_healthz_and_interactive_demo() -> None:
    from importlib import resources

    from kanonrag.cli import run_interactive_demo

    pg_sql = (
        resources.files("kanonrag.storage.ddl")
        .joinpath("postgres_schema.sql")
        .read_text(encoding="utf-8")
    )
    expected_tables = [
        "kb_ontology_schemas",
        "kb_entities",
        "kb_canonical_facts",
        "kb_entity_merge_lineage",
        "kb_documents",
        "kb_chunks",
        "kb_chunk_embeddings",
        "kb_graph_embeddings",
        "kb_topic_communities",
        "kb_idempotency_keys",
        "kb_ingestion_step_journal",
        "kb_extract_review_queue",
        "kb_query_audit_log",
        "kb_outbox_events",
    ]
    for tbl in expected_tables:
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in pg_sql

    cypher_ddl = (
        resources.files("kanonrag.storage.ddl")
        .joinpath("neo4j_schema.cypher")
        .read_text(encoding="utf-8")
    )
    assert "CREATE CONSTRAINT uq_entity_id" in cypher_ddl
    assert cypher_ddl.count("CREATE INDEX") == 20

    xc_sql = (
        resources.files("kanonrag.storage.ddl")
        .joinpath("xinchuang_schema.sql")
        .read_text(encoding="utf-8")
    )
    assert "active_target_key" in xc_sql

    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://health"
    ) as client:
        r_h = await client.get("/healthz")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "ok"

    demo_out = await run_interactive_demo()
    cross_ev = demo_out["hybrid_evidence_from_cross_org_caller"]  # type: ignore[index]
    assert len(cross_ev["verified_facts"]) == 1  # type: ignore[index]
    assert len(cross_ev["cross_org_clues"]) == 1  # type: ignore[index]
    assert len(demo_out["bitemporal_snapshot_2024_05_01"]) == 1  # type: ignore[arg-type]
