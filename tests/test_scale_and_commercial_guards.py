"""Regression tests for standalone BLAS vector/COW/adjacency acceleration, stem resolution, and polarity guards."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from kanonrag.app import KanonRuntime, create_app
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.models import (
    DEFAULT_ONTOLOGY_RULES,
    ChunkRecord,
    GraphEmbeddingRecord,
    SecurityFilterPredicate,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.verifier import (
    filter_by_ontology_whitelist,
    has_commercial_polarity_conflict,
)
from kanonrag.retrieval.mod_3a_query_planner.planner import _extract_company_mentions
from kanonrag.storage.memory.standalone_stores import derive_company_stems


def _make_chunk(raw_text: str) -> ChunkRecord:
    now = datetime.now(UTC)
    return ChunkRecord(
        chunk_id="chk_pol_test_01",
        doc_id="doc_pol_test",
        parent_chunk_id=None,
        prev_chunk_id=None,
        chunk_type="CLAUSE_BODY",
        page_no=1,
        section_path="第三章 > 担保与股权核查",
        raw_text=raw_text,
        contextualized_text=f"[REPORT | 尽调报告 | 第三章] {raw_text}",
        table_coord_meta=None,
        tsv_tokens=["担保", "股权"],
        doc_category="REPORT",
        org_code="ORG_HQ",
        visibility_tier="PUBLIC_FULL",
        acl_roles=["ROLE_ANALYST"],
        is_active=True,
        valid_from=now.date(),
        valid_to=None,
        ver_tli=1,
        ver_lsn="0/10",
        ver_seq=1,
    )


def test_company_stem_and_connector_boundary_extraction() -> None:
    stems = derive_company_stems("上海润泽供应链管理有限公司")
    assert "上海润泽供应链" in stems
    assert "星瀚精密装备" in derive_company_stems("星瀚精密装备股份有限公司")

    known = frozenset(
        {
            "星瀚精密装备股份有限公司",
            "星瀚精密装备",
            "上海润泽供应链管理有限公司",
            "上海润泽供应链",
            "无锡弘达物流有限公司",
            "无锡弘达物流",
            "华为技术有限公司",
            "北京中和科技有限公司",
        }
    )
    q_short = "星瀚精密装备通过上海润泽供应链是否存在向违约企业无锡弘达物流传导的连环担保和循环贸易风险？"
    got_short = [m["name"] for m in _extract_company_mentions(q_short, known)]
    assert got_short == ["星瀚精密装备", "上海润泽供应链", "无锡弘达物流"]

    # Unseen long company names after connectors ('通过', '是否存在向违约方') must not swallow prefixes or truncate
    q_unseen = (
        "南京鼎泰Y04汽车电子科技有限公司通过中国宏远金融控股集团股份有限公司"
        "是否存在向违约方南京鼎泰O09工业机器人科技有限公司传导的连环担保风险？"
    )
    got_unseen = [m["name"] for m in _extract_company_mentions(q_unseen)]
    assert got_unseen == [
        "南京鼎泰Y04汽车电子科技有限公司",
        "中国宏远金融控股集团股份有限公司",
        "南京鼎泰O09工业机器人科技有限公司",
    ]

    # Must NOT split inside company names containing characters like '为', '和', '同', '向'
    q_protected = "华为技术有限公司与北京中和科技有限公司及万向集团有限公司的担保情况"
    got_prot = [m["name"] for m in _extract_company_mentions(q_protected)]
    assert "华为技术有限公司" in got_prot
    assert "北京中和科技有限公司" in got_prot
    assert "万向集团有限公司" in got_prot


def test_commercial_polarity_and_generic_role_guards() -> None:
    rules = {r.rel_type: r for r in DEFAULT_ONTOLOGY_RULES}

    # 1. Generic placeholders & business self-loops filtered; real named entities like '乙抢注关联企业' kept
    cands: list[dict[str, Any]] = [
        {
            "subj_name": "集团客户成员企业",
            "subj_type": "Company",
            "obj_name": "集团客户成员企业",
            "obj_type": "Company",
            "rel_type": "GUARANTEES",
        },
        {
            "subj_name": "集团客户",
            "subj_type": "Company",
            "obj_name": "隐性关联方",
            "obj_type": "Company",
            "rel_type": "IMPLICIT_ASSOC",
        },
        {
            "subj_name": "员工持股平台",
            "subj_type": "Company",
            "obj_name": "星瀚精密装备股份有限公司",
            "obj_type": "Company",
            "rel_type": "HOLDS_SHARE",
        },
        {
            "subj_name": "星瀚精密装备股份有限公司",
            "subj_type": "Company",
            "obj_name": "乙抢注关联企业",
            "obj_type": "Company",
            "rel_type": "GUARANTEES",
        },
    ]
    kept = filter_by_ontology_whitelist(cands, rules)
    assert len(kept) == 1
    assert kept[0]["obj_name"] == "乙抢注关联企业"

    # 2. Truncated quote before board veto ('但该方案已遭董事会正式否决') still caught via full sentence check
    chk_veto = _make_chunk(
        "星瀚精密装备股份有限公司曾拟为宁波博远电子科技有限公司提供3000万元担保，"
        "但因对方未落实足额反担保措施，该方案已遭董事会正式否决，双方未签署任何担保合同。"
    )
    veto_cand = {
        "subj_name": "星瀚精密装备股份有限公司",
        "obj_name": "宁波博远电子科技有限公司",
        "rel_type": "GUARANTEES",
        "valid_to": None,
        "evidence_type": "TEXT_QUOTE",
        "verbatim_quote": "星瀚精密装备股份有限公司曾拟为宁波博远电子科技有限公司提供3000万元担保",
    }
    assert has_commercial_polarity_conflict(veto_cand, chk_veto) is True

    # 3. Released historical guarantee claimed as active (valid_to=None) caught; valid archived (valid_to set) kept
    chk_rel = _make_chunk(
        "星瀚精密装备股份有限公司早年为杭州捷通机械有限公司提供的1200万元流动资金贷款担保，"
        "已于2024年12月31日主债务清偿完毕后依法解除，目前不存在任何存续担保义务。"
    )
    rel_active_claim = {
        "subj_name": "星瀚精密装备股份有限公司",
        "obj_name": "杭州捷通机械有限公司",
        "rel_type": "GUARANTEES",
        "valid_to": None,
        "evidence_type": "TEXT_QUOTE",
        "verbatim_quote": "早年为杭州捷通机械有限公司提供的1200万元流动资金贷款担保",
    }
    assert has_commercial_polarity_conflict(rel_active_claim, chk_rel) is True

    rel_archived_claim = dict(rel_active_claim, valid_to="2024-12-31")
    assert has_commercial_polarity_conflict(rel_archived_claim, chk_rel) is False

    # 4. Positive sentence in the same chunk as an unrelated negative sentence must NOT be falsely flagged
    chk_mixed = _make_chunk(
        "陈志远自2024年6月15日起担任星瀚精密装备股份有限公司法定代表人。"
        "独立董事林建国不担任星瀚精密装备股份有限公司法定代表人，亦未持有任何股份。"
    )
    pos_lr = {
        "subj_name": "陈志远",
        "obj_name": "星瀚精密装备股份有限公司",
        "rel_type": "LEGAL_REP_OF",
        "valid_to": None,
        "evidence_type": "TEXT_QUOTE",
        "verbatim_quote": "陈志远自2024年6月15日起担任星瀚精密装备股份有限公司法定代表人",
    }
    neg_lr = {
        "subj_name": "林建国",
        "obj_name": "星瀚精密装备股份有限公司",
        "rel_type": "LEGAL_REP_OF",
        "valid_to": None,
        "evidence_type": "TEXT_QUOTE",
        "verbatim_quote": "独立董事林建国不担任星瀚精密装备股份有限公司法定代表人",
    }
    assert has_commercial_polarity_conflict(pos_lr, chk_mixed) is False
    assert has_commercial_polarity_conflict(neg_lr, chk_mixed) is True


@pytest.mark.asyncio
async def test_blas_vector_cache_coherence_and_cow_rollback_isolation() -> None:
    rt = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"), auto_sync_in_standalone=False)
    app = create_app(runtime=rt)
    hdr = {
        "X-Caller-Id": "t_vec",
        "X-Org-Code": "ORG_HQ",
        "X-Access-Roles": "ROLE_INGEST_WRITER,ROLE_ANALYST",
        "Idempotency-Key": "idem-vec-01",
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t.local") as client:
        r = await client.post(
            "/v1/ingestion/facts:batch",
            headers=hdr,
            json={
                "batch_source": "CORE",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 95,
                "entities": [
                    {"entity_type": "Company", "canonical_name": "甲测试控股有限公司", "cert_no": "91310115MA1K00001X"},
                    {"entity_type": "Company", "canonical_name": "乙测试制造有限公司", "cert_no": "91310115MA1K00002X"},
                ],
                "facts": [
                    {
                        "subj_cert_no": "91310115MA1K00001X",
                        "subj_entity_type": "Company",
                        "obj_cert_no": "91310115MA1K00002X",
                        "obj_entity_type": "Company",
                        "rel_type": "GUARANTEES",
                        "rel_sub_type": "连带责任保证",
                        "external_biz_key": "T-001",
                        "rel_props": {"amount_wanyuan": 1000},
                        "valid_from": "2025-01-01",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_HQ"],
                        "effective_acl_roles": ["ROLE_ANALYST"],
                    }
                ],
            },
        )
        assert r.status_code == 200
        await rt.sync_once()

    rel = rt.storage.relational
    mid = rt.settings.active_embedding_model_id
    pred = SecurityFilterPredicate("ORG_HQ", frozenset({"ROLE_ANALYST"}))
    q_vec = [0.0] * 1024
    q_vec[0] = 1.0

    # Prime the BLAS matrix cache
    hits_before = await rel.search_graph_embeddings(mid, "ENTITY", q_vec, pred, limit=10)
    assert len(hits_before) == 2

    # Direct dictionary injection must auto-invalidate the cached matrix
    now = datetime.now(UTC)
    inj_vec = [0.0] * 1024
    inj_vec[0] = 1.0
    rel.graph_embeddings[mid][("ENTITY", "ent_injected_01")] = GraphEmbeddingRecord(  # type: ignore[attr-defined]
        model_id=mid,
        target_type="ENTITY",
        target_id="ent_injected_01",
        semantic_text="injected",
        embedding=inj_vec,
        type_filter_code="Company",
        visibility_tier="PUBLIC_FULL",
        owner_org_codes=["ORG_HQ"],
        acl_roles=["ROLE_ANALYST"],
        is_active=True,
        ver_tli=1,
        ver_lsn="0/99",
        ver_seq=1,
        updated_at=now,
    )
    hits_after = await rel.search_graph_embeddings(mid, "ENTITY", q_vec, pred, limit=10)
    assert hits_after[0][0] == "ent_injected_01"

    # COW rollback must leave committed store entities completely unmodified
    before_count = len(rel.entities)  # type: ignore[attr-defined]
    sample_eid = next(iter(rel.entities))  # type: ignore[attr-defined]
    orig_name = rel.entities[sample_eid].canonical_name  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError):
        async with rel.transaction() as tx:
            ent_copy = await tx.get_entity(sample_eid)
            assert ent_copy is not None
            ent_copy.canonical_name = "回滚脏写名称"
            await tx.upsert_entity(ent_copy)
            raise RuntimeError("abort tx")
    assert len(rel.entities) == before_count  # type: ignore[attr-defined]
    assert rel.entities[sample_eid].canonical_name == orig_name  # type: ignore[attr-defined]
    await rt.close()
