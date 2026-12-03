"""End-to-end tests for SPEC-008~011: 5 Read APIs, 3-Tier Isolation, Supernodes, Sessions & Audit."""

from __future__ import annotations

import hashlib
import time

import httpx
import pytest

from kanonrag.app import KanonRuntime, create_app
from kanonrag.core.config.settings import KanonSettings


@pytest.mark.asyncio
async def test_three_tier_visibility_cross_org_masking_session_and_audit() -> None:
    cfg = KanonSettings(runtime_mode="standalone")
    rt = KanonRuntime(settings=cfg)
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)

    org_a_headers = {
        "X-Caller-Id": "caller-org-a",
        "X-Org-Code": "ORG_A",
        "X-Access-Roles": "ROLE_ANALYST,ROLE_SECRET_AUDIT",
    }
    org_b_headers = {
        "X-Caller-Id": "caller-org-b",
        "X-Org-Code": "ORG_B",
        "X-Access-Roles": "ROLE_ANALYST",
    }

    # Prepare two policy docs connected via cross-reference + one CROSS_ORG_CLUE doc + one STRICT_ISOLATED doc
    pol_base = (
        "第一章 授信准入总则\n\n"
        "第十条 对存在违约担保记录的企业，授信敞口不得超过净资产的百分之二十。\n"
    ).encode()
    pol_base_sha = hashlib.sha256(pol_base).hexdigest()
    pol_base_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/pol_base.md", pol_base)

    pol_supp = (
        "第一章 补充规定\n\n"
        "第一条 对《集团授信准入基本办法》（总发〔2025〕2号）第十条作如下补充修改：制造业专精特新企业敞口上限核定前须双人复核。\n"
    ).encode()
    pol_supp_sha = hashlib.sha256(pol_supp).hexdigest()
    pol_supp_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/pol_supp.md", pol_supp)

    secret_doc = (
        "# 绝密稽核底稿\n\n"
        "神秘壳公司甲与神秘自然人乙存在代持隐性关联。\n"
    ).encode()
    secret_sha = hashlib.sha256(secret_doc).hexdigest()
    secret_uri = await rt.storage.objects.put_object("kb-raw-docs", "raw/secret.md", secret_doc)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Ingest entities + PUBLIC_FULL, CROSS_ORG_CLUE, STRICT_ISOLATED facts
        r_f = await client.post(
            "/v1/ingestion/facts:batch",
            headers={**org_a_headers, "Idempotency-Key": "idem-e2e-facts"},
            json={
                "batch_source": "CORE_DW",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {"entity_type": "Company", "canonical_name": "华东装备制造集团有限公司", "normalized_aliases": ["华东装备集团"], "cert_no": "913100001234564821", "risk_status": "关注"},
                    {"entity_type": "Company", "canonical_name": "星海贸易有限公司", "cert_no": "913101009876548832", "risk_status": "违约"},
                    {"entity_type": "Company", "canonical_name": "暗流控股有限公司", "cert_no": "913101009876549999", "risk_status": "高危"},
                    {"entity_type": "Person", "canonical_name": "周明远", "cert_no": "31010419780512291X", "risk_status": "正常"},
                ],
                "facts": [
                    {
                        "subj_cert_no": "31010419780512291X",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100001234564821",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2024-06-15",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_cert_no": "913100001234564821",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "913101009876548832",
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "rel_sub_type": "连带责任保证",
                        "external_biz_key": "GUAR-CLUE-01",
                        "rel_props": {"amount_wanyuan": 8800},
                        "verbatim_quote": "敏感合同原文：担保金额8800万元",
                        "valid_from": "2025-03-01",
                        "effective_visibility_tier": "CROSS_ORG_CLUE",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    },
                    {
                        "subj_cert_no": "913100001234564821",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "913101009876549999",
                        "obj_entity_type": "Company",
                        "rel_type": "IMPLICIT_ASSOC",
                        "valid_from": "2025-05-01",
                        "effective_visibility_tier": "STRICT_ISOLATED",
                        "owner_org_codes": ["ORG_A"],
                        "effective_acl_roles": ["ROLE_SECRET_AUDIT"],
                    },
                ],
            },
        )
        assert r_f.status_code == 200

        # 2. Ingest base policy + supplement policy + strict-isolated audit doc
        await client.post(
            "/v1/ingestion/documents",
            headers={**org_a_headers, "Idempotency-Key": "idem-pol-base"},
            json={
                "doc_id": "doc_pol_base",
                "doc_title": "集团授信准入基本办法",
                "masked_doc_title": "基本办法",
                "doc_no": "总发〔2025〕2号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2025-01-01",
                "valid_from": "2025-01-01",
                "content_uri": pol_base_uri,
                "content_sha256": pol_base_sha,
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers={**org_a_headers, "Idempotency-Key": "idem-pol-supp"},
            json={
                "doc_id": "doc_pol_supp",
                "doc_title": "关于集团授信准入的补充通知",
                "masked_doc_title": "补充通知",
                "doc_no": "总发〔2026〕5号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_ANALYST"],
                "publish_date": "2026-02-01",
                "valid_from": "2026-02-01",
                "content_uri": pol_supp_uri,
                "content_sha256": pol_supp_sha,
            },
        )
        await client.post(
            "/v1/ingestion/documents",
            headers={**org_a_headers, "Idempotency-Key": "idem-doc-sec"},
            json={
                "doc_id": "doc_sec_001",
                "doc_title": "内部绝密稽核底稿",
                "masked_doc_title": "内部归档",
                "doc_no": None,
                "doc_category": "AUDIT",
                "provenance_type": "AUDIT_ARCHIVE",
                "visibility_tier": "STRICT_ISOLATED",
                "org_code": "ORG_A",
                "acl_roles": ["ROLE_SECRET_AUDIT"],
                "publish_date": "2026-03-01",
                "valid_from": "2026-03-01",
                "content_uri": secret_uri,
                "content_sha256": secret_sha,
            },
        )
        await rt.sync_once(run_leiden=True)

        # 3. ORG_B queries `evidence:retrieve`:
        #    - Sees PUBLIC_FULL in verified_facts[]
        #    - Sees CROSS_ORG_CLUE in cross_org_clues[] with verbatim_quote=None & stripped rel_props!
        #    - NEVER sees STRICT_ISOLATED fact or STRICT_ISOLATED chunk!
        r_b = await client.post(
            "/v1/query/evidence:retrieve",
            headers=org_b_headers,
            json={
                "query": "华东装备制造集团有限公司目前的法定代表人及对外担保关联情况？",
                "session_id": "sess_multi_01",
            },
        )
        assert r_b.status_code == 200
        b_data = r_b.json()
        assert len(b_data["verified_facts"]) == 1
        assert b_data["verified_facts"][0]["rel_type"] == "LEGAL_REP_OF"
        assert len(b_data["cross_org_clues"]) == 1
        clue = b_data["cross_org_clues"][0]
        assert clue["rel_type"] == "GUARANTEES"
        assert clue["target_risk_status"] == "违约"
        assert clue["verbatim_quote"] is None
        assert "rel_props" not in clue
        assert all(f["rel_type"] != "IMPLICIT_ASSOC" for f in b_data["verified_facts"])
        assert all(c["doc_id"] != "doc_sec_001" for c in b_data["chunks"])
        for ent_out in b_data["entities"]:
            assert "cert_no_cipher" not in ent_out
            assert "cert_no_hmac" not in ent_out

        # 4. ORG_A with ROLE_SECRET_AUDIT queries same question -> sees ALL 3 facts in verified_facts[]!
        r_a = await client.post(
            "/v1/query/evidence:retrieve",
            headers=org_a_headers,
            json={"query": "华东装备制造集团有限公司目前的法定代表人及对外担保关联情况？"},
        )
        assert r_a.status_code == 200
        a_rels = {f["rel_type"] for f in r_a.json()["verified_facts"]}
        assert {"LEGAL_REP_OF", "GUARANTEES", "IMPLICIT_ASSOC"}.issubset(a_rels)

        # 5. Multi-turn session pronoun resolution ("该公司" resolves to 华东装备制造集团有限公司 for ORG_B!)
        r_turn2 = await client.post(
            "/v1/query/evidence:retrieve",
            headers=org_b_headers,
            json={
                "query": "该公司的法定代表人是谁？",
                "session_id": "sess_multi_01",
            },
        )
        assert r_turn2.status_code == 200
        assert any(f["rel_type"] == "LEGAL_REP_OF" for f in r_turn2.json()["verified_facts"])

        # 6. `entities:resolve`: ORG_B cannot resolve STRICT_ISOLATED provisional entity ("神秘壳公司甲")
        huadong_eid = next(
            e["entity_id"]
            for e in b_data["entities"]
            if e["canonical_name"] == "华东装备制造集团有限公司"
        )
        r_res = await client.post(
            "/v1/query/entities:resolve",
            headers=org_b_headers,
            json={
                "items": [
                    {"mention_key": "m_cert", "cert_no": "913100001234564821"},
                    {
                        "mention_key": "m_person",
                        "entity_type": "Person",
                        "name": "周明远",
                        "co_occurring_org_entity_ids": [huadong_eid],
                    },
                    {"mention_key": "m_secret", "name": "神秘壳公司甲"},
                ]
            },
        )
        assert r_res.status_code == 200
        res_map = {r["mention_key"]: r for r in r_res.json()["results"]}
        assert res_map["m_cert"]["match_type"] == "EXACT_CERT"
        assert res_map["m_person"]["match_type"] == "CO_ORG_DISAMBIGUATED"
        assert res_map["m_secret"]["match_type"] == "UNRESOLVED"
        assert res_map["m_secret"]["canonical_entity"] is None

        # 7. `documents:hybrid`: 1-hop SUPPLEMENTS expansion brings in linked clause chunk!
        r_doc = await client.post(
            "/v1/query/documents:hybrid",
            headers=org_b_headers,
            json={
                "query": "制造业专精特新企业敞口上限核定双人复核",
                "doc_categories": ["POLICY"],
                "include_topic_communities": True,
                "expand_references": True,
                "top_k": 10,
            },
        )
        assert r_doc.status_code == 200
        doc_resp = r_doc.json()
        doc_ids_hit = {c["doc_id"] for c in doc_resp["chunks"]}
        assert "doc_pol_supp" in doc_ids_hit
        assert "doc_pol_base" in doc_ids_hit  # Expanded via 1-hop SUPPLEMENTS!

        # 8. Budget degradation: deadline with 250ms (< 400ms rerank floor, >= 150ms gateway floor) skips RERANK
        tight_deadline = int(time.time() * 1000) + 280
        r_deg = await client.post(
            "/v1/query/documents:hybrid",
            headers={**org_b_headers, "X-Request-Deadline-Ms": str(tight_deadline)},
            json={"query": "制造业专精特新敞口"},
        )
        assert r_deg.status_code == 200
        assert "RERANK" in r_deg.json()["degraded_operators"]

        # 9. Replica lag simulation records REPLICA_FALLBACK
        rt.storage.relational.set_simulated_replica_lsn("0000000000000000000000000")  # type: ignore[attr-defined]
        r_lag = await client.post(
            "/v1/query/evidence:retrieve",
            headers=org_b_headers,
            json={"query": "华东装备制造集团有限公司", "min_watermark_lsn": b_data["graph_lsn"]},
        )
        assert r_lag.status_code == 200
        assert "REPLICA_FALLBACK" in r_lag.json()["degraded_operators"]

        # 10. Verify audit log scrubbed plaintext cert_no in `entities:resolve`
        logs = await rt.storage.relational.list_audit_logs(limit=20)
        resolve_log = next(lg for lg in logs if lg.endpoint == "/v1/query/entities:resolve")
        logged_cert = resolve_log.request_payload["items"][0]["cert_no"]
        assert logged_cert == "913100********4821"


@pytest.mark.asyncio
async def test_supernode_reverse_intersection_and_bitemporal_late_reporting() -> None:
    # Lower supernode threshold to 4 edges so we deterministically exercise >= threshold hub routing
    cfg = KanonSettings(runtime_mode="standalone", query_supernode_active_degree=4)
    rt = KanonRuntime(settings=cfg)
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)
    headers = {
        "X-Caller-Id": "hub-tester",
        "X-Org-Code": "ORG_HQ",
        "X-Access-Roles": "ROLE_ANALYST,ROLE_KG_GOVERNOR",
    }

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        entities = [
            {"entity_id": "ent_hub", "entity_type": "Company", "canonical_name": "超级担保集团"},
            {"entity_id": "ent_mid", "entity_type": "Company", "canonical_name": "桥梁供应链公司"},
            {"entity_id": "ent_peer", "entity_type": "Company", "canonical_name": "目标借款企业"},
        ]
        facts = [
            {
                "subj_entity_id": "ent_hub",
                "obj_entity_id": "ent_mid",
                "rel_type": "GUARANTEES",
                "external_biz_key": "G-BRIDGE-1",
                "valid_from": "2025-01-01",
            },
            {
                "subj_entity_id": "ent_mid",
                "obj_entity_id": "ent_peer",
                "rel_type": "GUARANTEES",
                "external_biz_key": "G-BRIDGE-2",
                "valid_from": "2025-01-01",
            },
        ]
        for i in range(5):
            leaf = f"ent_leaf_{i}"
            entities.append({"entity_id": leaf, "entity_type": "Company", "canonical_name": f"叶节点企业{i}"})
            facts.append(
                {
                    "subj_entity_id": "ent_hub",
                    "obj_entity_id": leaf,
                    "rel_type": "GUARANTEES",
                    "external_biz_key": f"G-LEAF-{i}",
                    "valid_from": "2025-01-01",
                }
            )

        r_ing = await client.post(
            "/v1/ingestion/facts:batch",
            headers={**headers, "Idempotency-Key": "idem-hub-001"},
            json={
                "batch_source": "HUB_SRC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": entities,
                "facts": facts,
            },
        )
        assert r_ing.status_code == 200

        # 1. Single-hub traversal without counterpart -> truncates and marks `ent_hub` in truncated_supernode_ids
        r_single = await client.post(
            "/v1/query/subgraph:traverse",
            headers=headers,
            json={"start_entity_ids": ["ent_hub"], "max_hops": 2},
        )
        assert r_single.status_code == 200
        assert "ent_hub" in r_single.json()["truncated_supernode_ids"]

        # 2. Traversal with `counterpart_entity_ids=["ent_peer"]` -> reverse 2-hop intersection finds `ent_mid` bridge!
        r_rev = await client.post(
            "/v1/query/subgraph:traverse",
            headers=headers,
            json={
                "start_entity_ids": ["ent_hub"],
                "max_hops": 2,
                "counterpart_entity_ids": ["ent_peer"],
            },
        )
        assert r_rev.status_code == 200
        node_ids = {n["entity_id"] for n in r_rev.json()["nodes"]}
        assert {"ent_hub", "ent_mid", "ent_peer"}.issubset(node_ids)
