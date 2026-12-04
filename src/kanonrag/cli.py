"""KanonRAG Command-Line Interface: `serve`, `demo` (zero-infra walkthrough), and `print-ddl`."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from importlib import resources

import httpx
import uvicorn

from kanonrag.app import KanonRuntime, build_production_storage_bundle, create_app
from kanonrag.core.config.settings import KanonSettings


async def run_interactive_demo() -> dict[str, object]:
    """Run an end-to-end zero-infrastructure walkthrough covering ingestion, sync, governance & hybrid retrieval."""
    runtime = KanonRuntime(settings=KanonSettings(runtime_mode="standalone"))
    app = create_app(runtime=runtime)

    policy_content = (
        "第三章 跨企业集团担保准入与敞口核算\n\n"
        "第十四条 对存在存量违约担保对手方的授信申请人，应当双人现场核查底层贸易合同。\n\n"
        "第十五条 制造业专精特新授信准入与关联担保敞口核算规则依照本办法第十四条执行。\n"
    ).encode()
    policy_sha = hashlib.sha256(policy_content).hexdigest()
    policy_uri = await runtime.storage.objects.put_object(
        "kb-raw-docs", f"raw/2026/12/doc_pol_2026_003/{policy_sha}.md", policy_content
    )

    report_content = (
        "# 华东装备制造集团有限公司授信尽调报告\n\n"
        "## 四、对外担保核查\n\n"
        "截至2026年9月末，华东装备制造集团有限公司为关联方星海贸易有限公司提供连带责任保证担保3500万元（合同号：DB-2025-019），2025年3月1日生效。\n"
    ).encode()
    report_sha = hashlib.sha256(report_content).hexdigest()
    report_uri = await runtime.storage.objects.put_object(
        "kb-raw-docs", f"raw/2026/12/doc_rep_2026_881/{report_sha}.md", report_content
    )

    hq_headers = {
        "X-Caller-Id": "demo-cli",
        "X-Org-Code": "ORG_HQ_0001",
        "X-Access-Roles": "ROLE_CREDIT_ANALYST,ROLE_KG_GOVERNOR",
    }
    branch_headers = {
        "X-Caller-Id": "demo-branch-02",
        "X-Org-Code": "ORG_BR_0201",
        "X-Access-Roles": "ROLE_CREDIT_ANALYST",
    }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://kanonrag.local") as client:
        # 1. Batch ingest structured entities & legal representative fact
        r_batch = await client.post(
            "/v1/ingestion/facts:batch",
            headers={**hq_headers, "Idempotency-Key": "idem-demo-facts-001"},
            json={
                "batch_source": "DW_GSXT_SYNC",
                "source_channel": "STRUCTURED_SYNC",
                "default_authority_rank": 100,
                "entities": [
                    {
                        "entity_type": "Company",
                        "canonical_name": "华东装备制造集团有限公司",
                        "normalized_aliases": ["华东装备集团"],
                        "cert_no": "913100001234564821",
                        "risk_status": "关注",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_type": "Company",
                        "canonical_name": "星海贸易有限公司",
                        "normalized_aliases": ["星海贸易"],
                        "cert_no": "913101009876548832",
                        "risk_status": "违约",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_type": "Person",
                        "canonical_name": "陈建国",
                        "cert_no": "310101197001011024",
                        "risk_status": "正常",
                        "entity_status": "VERIFIED",
                    },
                    {
                        "entity_type": "Person",
                        "canonical_name": "周明远",
                        "cert_no": "31010419780512291X",
                        "risk_status": "正常",
                        "entity_status": "VERIFIED",
                    },
                ],
                "facts": [
                    {
                        "subj_cert_no": "310101197001011024",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100001234564821",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2023-01-10",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_HQ_0001"],
                        "effective_acl_roles": ["ROLE_CREDIT_ANALYST"],
                    },
                    {
                        "subj_cert_no": "31010419780512291X",
                        "subj_entity_type": "Person",
                        "obj_cert_no": "913100001234564821",
                        "obj_entity_type": "Company",
                        "rel_type": "LEGAL_REP_OF",
                        "valid_from": "2024-06-15",
                        "effective_visibility_tier": "PUBLIC_FULL",
                        "owner_org_codes": ["ORG_HQ_0001"],
                        "effective_acl_roles": ["ROLE_CREDIT_ANALYST"],
                    },
                ],
            },
        )
        r_batch.raise_for_status()

        # 2. Submit public policy document + cross-org due diligence report
        r_pol = await client.post(
            "/v1/ingestion/documents",
            headers={**hq_headers, "Idempotency-Key": "idem-demo-doc-pol"},
            json={
                "doc_id": "doc_pol_2026_003",
                "doc_title": "集团关联担保业务授信审查管理办法",
                "masked_doc_title": "内部授信管理办法-总行",
                "doc_no": "管发〔2026〕3号",
                "doc_category": "POLICY",
                "provenance_type": "POLICY_ORIGINAL",
                "visibility_tier": "PUBLIC_FULL",
                "org_code": "ORG_HQ_0001",
                "acl_roles": ["ROLE_CREDIT_ANALYST"],
                "publish_date": "2026-01-01",
                "valid_from": "2026-01-01",
                "content_uri": policy_uri,
                "content_sha256": policy_sha,
            },
        )
        r_pol.raise_for_status()

        r_rep = await client.post(
            "/v1/ingestion/documents",
            headers={
                "X-Caller-Id": "org0102-ingestor",
                "X-Org-Code": "ORG_BR_0102",
                "X-Access-Roles": "ROLE_CREDIT_ANALYST",
                "Idempotency-Key": "idem-demo-doc-rep",
            },
            json={
                "doc_id": "doc_rep_2026_881",
                "doc_title": "华东装备制造集团有限公司授信尽调报告",
                "masked_doc_title": "跨机构尽调报告-机构0102",
                "doc_no": None,
                "doc_category": "REPORT",
                "provenance_type": "REPORT_ORIGINAL",
                "visibility_tier": "CROSS_ORG_CLUE",
                "org_code": "ORG_BR_0102",
                "acl_roles": ["ROLE_CREDIT_ANALYST"],
                "publish_date": "2026-10-15",
                "valid_from": "2026-10-15",
                "content_uri": report_uri,
                "content_sha256": report_sha,
            },
        )
        r_rep.raise_for_status()

        # Run Leiden clustering so topic communities are populated
        await runtime.sync_once(run_leiden=True)

        # 3. Query from another branch (`ORG_BR_0201`): sees verified legal rep + masked cross-org guarantee clue + public policy chunk!
        r_query = await client.post(
            "/v1/query/evidence:retrieve",
            headers=branch_headers,
            json={
                "query": "华东装备制造集团目前的法定代表人是谁，与星海贸易是否存在担保关联？",
                "session_id": "sess_demo_0001",
                "doc_categories": ["POLICY", "REPORT"],
                "top_k_chunks": 5,
                "top_k_facts": 10,
            },
        )
        r_query.raise_for_status()
        evidence = r_query.json()

        # 4. Query historical bi-temporal snapshot (`2024-05-01` -> returns former legal rep 陈建国!)
        huadong_id = next(
            e["entity_id"]
            for e in evidence["entities"]
            if "华东装备" in e["canonical_name"]
        )
        r_hist = await client.post(
            "/v1/query/snapshot:history",
            headers=branch_headers,
            json={
                "entity_ids": [huadong_id],
                "as_of_valid_date": "2024-05-01",
                "rel_types": ["LEGAL_REP_OF"],
                "hops": 1,
            },
        )
        r_hist.raise_for_status()
        history = r_hist.json()

    summary = {
        "batch_ingestion": r_batch.json(),
        "hybrid_evidence_from_cross_org_caller": {
            "graph_lsn": evidence["graph_lsn"],
            "doc_lsn": evidence["doc_lsn"],
            "entity_count": len(evidence["entities"]),
            "verified_facts": evidence["verified_facts"],
            "cross_org_clues": evidence["cross_org_clues"],
            "top_chunks": [
                {
                    "section_path": c["section_path"],
                    "raw_text": c["raw_text"],
                    "relevance_score": c["relevance_score"],
                }
                for c in evidence["chunks"][:2]
            ],
        },
        "bitemporal_snapshot_2024_05_01": history["verified_facts"],
    }
    return summary


async def _run_worker_cli(cfg: KanonSettings, *, once: bool) -> dict[str, int | str] | None:
    closables: list[object] = []
    if cfg.runtime_mode == "production":
        bundle, closables, cdc_scanner = await build_production_storage_bundle(cfg)
        start_leader = getattr(cdc_scanner, "start_leader_session", None)
        if callable(start_leader):
            await start_leader()
        rt = KanonRuntime(settings=cfg, storage=bundle)
        rt.mod_2a.attach_outbox_scanner(cdc_scanner)
    else:
        rt = KanonRuntime(settings=cfg)
    try:
        if once:
            return await rt.sync_once(run_leiden=True)
        await rt.run_background_workers()
        return None
    finally:
        await rt.close()
        for res in closables:
            close_fn = getattr(res, "close", None)
            if callable(close_fn):
                await close_fn()


def main() -> None:
    parser = argparse.ArgumentParser(prog="kanonrag", description="KanonRAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start KanonRAG HTTP API server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument(
        "--mode", choices=["standalone", "production"], default=None
    )
    serve_p.add_argument(
        "--gateway-role", choices=["all", "read", "write"], default=None
    )
    serve_p.add_argument(
        "--with-workers",
        action="store_true",
        help="Run MOD-1B/2A/2B/2C background workers inside the gateway process",
    )

    worker_p = sub.add_parser(
        "worker",
        help="Run asynchronous MOD-1B ingestion, MOD-2A/2B CDC view sync, and MOD-2C reconciliation worker",
    )
    worker_p.add_argument("--mode", choices=["standalone", "production"], default=None)
    worker_p.add_argument(
        "--once", action="store_true", help="Execute one full sync + Leiden pass and exit"
    )

    sub.add_parser("demo", help="Run zero-infrastructure end-to-end hybrid retrieval walkthrough")

    ddl_p = sub.add_parser("print-ddl", help="Print physical SQL / Cypher schema DDL")
    ddl_p.add_argument(
        "--target", choices=["postgres", "neo4j", "xinchuang"], default="postgres"
    )

    args = parser.parse_args()

    if args.command == "demo":
        res = asyncio.run(run_interactive_demo())
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "print-ddl":
        fname = {
            "postgres": "postgres_schema.sql",
            "neo4j": "neo4j_schema.cypher",
            "xinchuang": "xinchuang_schema.sql",
        }[args.target]
        ddl_text = (
            resources.files("kanonrag.storage.ddl").joinpath(fname).read_text(encoding="utf-8")
        )
        print(ddl_text)
        return

    if args.command == "worker":
        overrides = {"runtime_mode": args.mode} if args.mode is not None else {}
        cfg = KanonSettings(**overrides)
        out = asyncio.run(_run_worker_cli(cfg, once=bool(args.once)))
        if out is not None:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    if args.command == "serve":
        overrides = {}
        if args.mode is not None:
            overrides["runtime_mode"] = args.mode
        if args.gateway_role is not None:
            overrides["gateway_role"] = args.gateway_role
        cfg = KanonSettings(**overrides)
        app = create_app(settings=cfg, enable_background_workers=bool(args.with_workers))
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
