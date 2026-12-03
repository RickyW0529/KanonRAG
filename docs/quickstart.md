# 快速上手指南

本文说明如何在不额外部署外部数据库的条件下快速运行 KanonRAG，并通过标准 HTTP 接口体验双时态事实写入、跨机构线索脱敏与历史时点回溯。

---

## 1. 环境准备

需要 Python 3.11 或更高版本以及 `uv` 包管理器：

```bash
git clone https://github.com/RickyW0529/KanonRAG.git
cd KanonRAG
uv sync --python 3.11 --extra dev
```

---

## 2. 一键运行内置端到端演示

直接运行 `demo` 子命令：

```bash
uv run kanonrag demo
```

该命令在进程内启动单机运行时，自动按顺序完成四步操作并输出结构化 JSON 结果：
1. 调用 `POST /v1/ingestion/facts:batch` 写入企业与自然人实体，以及两条前后接续的法定代表人任职记录（`2023-01-10` 与 `2024-06-15`），验证前任记录被自动截断闭合。
2. 调用 `POST /v1/ingestion/documents` 分别提交一份 `PUBLIC_FULL` 公开授信管理办法和一份 `CROSS_ORG_CLUE` 机构尽调报告，经 6 阶段流水线抽取连带责任保证担保关系并运行 Leiden 社区聚类。
3. 以另一家分支机构身份调用 `POST /v1/query/evidence:retrieve`，验证返回结果中同时包含公开已核实事实（`verified_facts`）、剥离了合同金额与原文引句的跨机构风险线索（`cross_org_clues`）以及制度条款切片（`chunks`）。
4. 调用 `POST /v1/query/snapshot:history` 传入基准日 `2024-05-01`，还原换届前的历史法定代表人快照。

---

## 3. 启动本地 HTTP 服务并手动调用

在一个终端启动单机模式服务：

```bash
uv run kanonrag serve --host 127.0.0.1 --port 8000 --mode standalone
```

### 3.1 批量同步实体与双时态事实

所有写入与治理接口必须携带 `X-Caller-Id`、`X-Org-Code`、`X-Access-Roles` 和 `Idempotency-Key` 请求头：

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/ingestion/facts:batch \
  -H "Content-Type: application/json" \
  -H "X-Caller-Id: dw-sync-job" \
  -H "X-Org-Code: ORG_HQ_0001" \
  -H "X-Access-Roles: ROLE_CREDIT_ANALYST" \
  -H "Idempotency-Key: idem-batch-20261203-001" \
  -d '{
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
        "entity_status": "VERIFIED"
      },
      {
        "entity_type": "Company",
        "canonical_name": "星海贸易有限公司",
        "cert_no": "913101009876548832",
        "risk_status": "违约",
        "entity_status": "VERIFIED"
      },
      {
        "entity_type": "Person",
        "canonical_name": "周明远",
        "cert_no": "31010419780512291X",
        "risk_status": "正常",
        "entity_status": "VERIFIED"
      }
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
        "owner_org_codes": ["ORG_HQ_0001"],
        "effective_acl_roles": ["ROLE_CREDIT_ANALYST"]
      },
      {
        "subj_cert_no": "913100001234564821",
        "subj_entity_type": "Company",
        "obj_cert_no": "913101009876548832",
        "obj_entity_type": "Company",
        "rel_type": "GUARANTEES",
        "rel_sub_type": "连带责任保证",
        "external_biz_key": "DB-2025-019",
        "rel_props": {"amount_wanyuan": 3500, "currency": "CNY"},
        "valid_from": "2025-03-01",
        "effective_visibility_tier": "CROSS_ORG_CLUE",
        "owner_org_codes": ["ORG_HQ_0001"],
        "effective_acl_roles": ["ROLE_CREDIT_ANALYST"]
      }
    ]
  }'
```

### 3.2 发起跨机构混合证据检索

模拟分支机构 `ORG_BR_0201` 查询上述主体关系：

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/query/evidence:retrieve \
  -H "Content-Type: application/json" \
  -H "X-Caller-Id: credit-portal" \
  -H "X-Org-Code: ORG_BR_0201" \
  -H "X-Access-Roles: ROLE_CREDIT_ANALYST" \
  -d '{
    "query": "华东装备制造集团有限公司目前的法定代表人是谁，与星海贸易有限公司是否存在担保关联？",
    "session_id": "sess_credit_1001"
  }'
```

由于 `ORG_BR_0201` 不在担保事实的 `owner_org_codes` 内，响应会将法定代表人事实放入 `verified_facts`，而将该笔担保关系放入 `cross_org_clues`，保留 `target_risk_status: "违约"` 风险提示并剥离 `amount_wanyuan: 3500` 合同金额明细。

### 3.3 多轮会话省略指代追问

携带相同 `(X-Caller-Id, X-Org-Code, session_id)` 继续追问时，可直接使用指代词：

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/query/evidence:retrieve \
  -H "Content-Type: application/json" \
  -H "X-Caller-Id: credit-portal" \
  -H "X-Org-Code: ORG_BR_0201" \
  -H "X-Access-Roles: ROLE_CREDIT_ANALYST" \
  -d '{
    "query": "该公司的法定代表人是谁？",
    "session_id": "sess_credit_1001"
  }'
```

---

## 4. 导出数据库建表与图索引脚本

准备切换到生产环境时，可通过 CLI 直接输出物理建表脚本：

```bash
# 输出 PostgreSQL 16 + pgvector 全部 14 张物理表 DDL
uv run kanonrag print-ddl --target postgres > postgres_init.sql

# 输出 Neo4j 5.x 唯一约束与索引 Cypher 脚本
uv run kanonrag print-ddl --target neo4j > neo4j_init.cypher

# 输出 OceanBase / GaussDB 等效排他索引与触发器脚本
uv run kanonrag print-ddl --target xinchuang > xinchuang_patch.sql
```
