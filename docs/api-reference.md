# 接口参考手册

所有入站接口采用 UTF-8 JSON 通信，统一挂载在 `/v1` 路径前缀下。

---

## 1. 标准 HTTP 请求头

| 请求头名称 | 适用范围 | 必填 | 格式约束与处理规则 |
| :--- | :--- | :--- | :--- |
| `X-Caller-Id` | 全部接口 | 是 | `^[A-Za-z0-9_.:-]{2,64}$`，标识上游服务账号，缺失或格式错误返回 `401` |
| `X-Org-Code` | 全部接口 | 是 | `^[A-Za-z0-9_-]{2,32}$`，标识调用方归属机构编码，缺失返回 `401` |
| `X-Access-Roles` | 全部接口 | 是 | 逗号分隔角色列表（单角色 `^[A-Za-z0-9_:-]{2,64}$`），为空返回 `401` |
| `X-Request-Deadline-Ms` | 全部接口 | 条件 | Unix 毫秒时间戳；未传时只读接口按 `recv_ms + 2000`、写入接口按 `recv_ms + 10000` 计算；入口剩余 `< 150ms` 直接返回 `503` |
| `Idempotency-Key` | 6 个写入治理接口 | 是 | `^[A-Za-z0-9_.:-]{8,128}$`，缺失或越界返回 `400` |
| `X-Trace-Id` | 全部接口 | 否 | `^[A-Za-z0-9_-]{16,64}$`，未传时服务端按 `"trc_" + uuid7_hex` 生成并回写响应头 |
| `X-Governance-Override-Token` | `facts:batch` | 否 | 治理管理员签发的 `gov2` HMAC 临时放行令牌（绑定 `batch_source`、过期时间戳、规范化请求 `request_sha256` 与一次性 `nonce`），用于核查确认后单次跳过本批滑动窗比例熔断 |

---

## 2. 统一错误响应格式与状态码

非 `2xx` 返回统一采用如下结构：

```json
{
  "error": {
    "code": "IDEMPOTENCY_CONFLICT_IN_PROGRESS",
    "message": "Idempotency-Key is currently held by an active execution lease.",
    "http_status": 409,
    "trace_id": "trc_01938e4a7c2b70008123456789abcdef",
    "retryable": true,
    "details": {
      "locked_until": "2026-12-03T08:03:35+00:00"
    }
  }
}
```

| HTTP 状态码 | `error.code` | `retryable` | 触发条件 |
| :--- | :--- | :--- | :--- |
| `400` | `INVALID_ARGUMENT` | `false` | JSON 非法、必填字段缺失、枚举越界、`valid_to <= valid_from`、跳数越界或缺少 `Idempotency-Key` |
| `401` | `MISSING_AUTH_HEADERS` | `false` | 缺失或格式非法的 `X-Caller-Id`、`X-Org-Code`、`X-Access-Roles` |
| `403` | `INSUFFICIENT_ROLE_PERMISSION` | `false` | 调用治理接口但未携带 `ROLE_KG_GOVERNOR` 或 `ROLE_DATA_STEWARD` |
| `404` | `RESOURCE_NOT_FOUND` | `false` | 换版文档、待屏蔽事实或待归并拆分实体在主库中不存在 |
| `409` | `IDEMPOTENCY_CONFLICT_IN_PROGRESS` | `true` | 同幂等键处于 60 秒执行租约期内（附响应头 `Retry-After: 2`） |
| `409` | `IDEMPOTENCY_PAYLOAD_MISMATCH` | `false` | 同幂等键传入的规范化请求摘要 `request_sha256` 与已记录值不一致 |
| `422` | `CIRCUIT_BREAKER_TRIPPED` | `false` | 单数据源 60 分钟闭合与覆盖边超 `5%`（活跃边 `>= 10,000`）或冷启动单批超 `500` 条 |
| `422` | `DOMAIN_CONSTRAINT_VIOLATION` | `false` | 自环合并、跨实体类型合并、非 LIFO 越级拆分或排他区间冲突 |
| `429` | `CALLER_RATE_LIMITED` | `true` | 超出调用方速率或并发配额（附 `Retry-After` 与 `X-RateLimit-Reset-Ms`） |
| `503` | `DEADLINE_BUDGET_EXHAUSTED` | `true` | 入口或调度队列等待后剩余时限 `< 150ms`（附 `Retry-After: 1`） |
| `503` | `STORAGE_OR_UPSTREAM_UNAVAILABLE` | `true` | 主库或必需存储不可达 |

---

## 3. 只读查询接口（`GW-READ`）

### 3.1 `POST /v1/query/evidence:retrieve`
综合证据混合检索入口。
- **请求字段**：`query`（必填，`1..2000` 字符）、`session_id`（选填）、`seed_entity_ids`（选填，最多 `20` 个）、`doc_categories`（选填：`POLICY`/`REPORT`/`AUDIT`/`EXTERNAL`）、`as_of_valid_date`（选填，`YYYY-MM-DD`）、`min_watermark_lsn`（选填，25 位大写十六进制）、`top_k_chunks`（默认 `12`，`1..50`）、`top_k_facts`（默认 `30`，`1..100`）。
- **响应字段**：`trace_id`、`graph_lsn`、`doc_lsn`、`degraded_operators[]`、`entities[]`、`verified_facts[]`、`cross_org_clues[]`、`chunks[]`。

### 3.2 `POST /v1/query/entities:resolve`
主体名称与证件号消歧。
- **请求字段**：`items[]`（`1..100` 项，每项含 `mention_key`、可选 `entity_type`、`name` 与 `cert_no` 至少填一项、可选 `co_occurring_org_entity_ids`）、`min_watermark_lsn`（选填，25 位大写十六进制）。
- **响应字段**：`trace_id`、`graph_lsn`、`doc_lsn`、`degraded_operators[]`、`results[]`（含 `mention_key`、`match_type`、`redirected_from_id`、`canonical_entity`）。仅关联未授权 `STRICT_ISOLATED` 事实的 `PROVISIONAL` 主体及无共现机构核验的裸姓名自然人统一返回 `UNRESOLVED`。

### 3.3 `POST /v1/query/subgraph:traverse`
受限多跳现行子图遍历。
- **请求字段**：`start_entity_ids`（`1..20` 个）、`max_hops`（`1..3`）、`rel_types`（8 类关系子集）、`direction`（`OUTBOUND`/`INBOUND`/`BOTH`）、`counterpart_entity_ids`（`1..50` 个，用于活跃度数 `>= 2000` 大节点的反向邻接求交）、`max_edges`（默认 `200`，`1..500`）、`min_watermark_lsn`（选填，25 位大写十六进制）。
- **响应字段**：`trace_id`、`graph_lsn`、`doc_lsn`、`degraded_operators[]`、`truncated_supernode_ids[]`、`nodes[]`、`verified_edges[]`、`cross_org_clue_edges[]`。

### 3.4 `POST /v1/query/documents:hybrid`
目录树、主题社区与交叉引用扩展文档检索。
- **请求字段**：`query`、`doc_categories`、`filter_org_codes`、`doc_ids`、`include_topic_communities`（默认 `true`）、`expand_references`（默认 `true`）、`top_k`（默认 `15`，`1..50`）、`min_watermark_lsn`（选填，25 位大写十六进制）。
- **响应字段**：`trace_id`、`graph_lsn`、`doc_lsn`、`degraded_operators[]`、`matched_communities[]`（二级社区命中时附带 `parent_community_id` 与脱敏后的 `parent_community_label`）、`chunks[]`（附带 `expansion_source` 标识：`DIRECT_HIT`、`TOPIC_COMMUNITY`、`PARENT_SECTION`、`SUPPLEMENTS_1HOP`、`REFERS_TO_1HOP`）。

### 3.5 `POST /v1/query/snapshot:history`
双时态历史时点回溯。
- **请求字段**：`entity_ids`（`1..20` 个）、`as_of_valid_date`（必填，`YYYY-MM-DD`）、`as_of_ingested_at`（选填 ISO-8601 时间戳，默认取当前服务器时刻）、`rel_types`、`hops`（默认 `1`，`1..2`）、`min_watermark_lsn`（选填，25 位大写十六进制）。
- **响应字段**：`trace_id`、`as_of_valid_date`、`as_of_ingested_at`、`graph_lsn`、`doc_lsn`、`degraded_operators[]`、`entities[]`、`verified_facts[]`（含 `was_archived_in_current_view` 布尔标记）、`cross_org_clues[]`。

---

## 4. 写入与治理接口（`GW-WRITE`）

### 4.1 `POST /v1/ingestion/documents`
提交原始非结构化文档元数据与对象存储地址（`content_uri` 须为合法 `s3://kb-raw-docs/<key>` 对象路径；`CROSS_ORG_CLUE` 可选传 `sensitive_entity_names[]` 执行脱敏标题强校验）。
- 合格原始凭证（`POLICY_ORIGINAL` / `REPORT_ORIGINAL` / `AUDIT_ARCHIVE` / `EXTERNAL_FILING`）登记为 `QUEUED` 并返回 HTTP `202 Accepted`；同 `doc_id` 且同 `content_sha256` 的已索引文档修改权限、文号或标题时原地联动刷新切片与事实可见性（标题或文号变更时同步重算 `contextualized_text`、`tsv_tokens` 与表 7/表 8 向量）并返回 HTTP `200 OK`；`AI_DERIVED_SUMMARY` 置为 `BLOCKED` 并返回 HTTP `200 OK`。

### 4.2 `POST /v1/ingestion/facts:batch`
结构化实体与双时态事实批量同步。
- **请求字段**：`batch_source`、`source_channel`（固定 `"STRUCTURED_SYNC"`）、`default_authority_rank`（`1..100`）、`entities`（`0..1000` 条）、`facts`（`1..2000` 条，支持直接传 `entity_id` 或传 `cert_no` + `entity_type`）。
- **响应字段**：`trace_id`、`commit_lsn`、`upserted_entity_count`、`upserted_fact_count`、`truncated_fact_count`、`suppressed_to_review_count`。

### 4.3 `POST /v1/governance/versions:supersede`
制度文件废止换版确认。
- **请求字段**：`old_doc_id`、`new_doc_id`（单纯废止可传 `null`）、`effective_end_date`（须 `> old_doc.valid_from`）、`operator_id`、`reason`。
- **响应字段**：`trace_id`、`commit_lsn`、`deactivated_chunk_count`、`closed_orphan_fact_count`、`recomputed_visibility_fact_count`。

### 4.4 `POST /v1/governance/edges:mask`
错误关系边在线屏蔽与恢复。
- **请求字段**：`fact_ids`（`1..200` 个）、`is_masked`（`true`/`false`）、`operator_id`、`reason`。
- **响应字段**：`trace_id`、`commit_lsn`、`updated_fact_ids`。

### 4.5 `POST /v1/governance/entities:merge`
实体归并与可逆拆分。
- **请求字段**：`action_type`（`MERGE` 或 `SPLIT`）、`source_entity_id`、`target_entity_id`（`MERGE` 必填）、`parent_merge_id`（`SPLIT` 必填）、`operator_id`、`reason`。
- **响应字段**：`trace_id`、`lineage_id`、`commit_lsn`、`affected_fact_count`、`compressed_redirect_count`。

### 4.6 `POST /v1/governance/reviews:decide`
待复核事实工单审批与修正（同时兼容枚举决策契约与布尔快捷契约）。
- **请求字段**：`review_id`（必填，正整数）；决策字段二选一传入 `decision`（`APPROVED`、`MODIFIED` 或 `REJECTED`）或 `approve`（`true`/`false`）；`modified_candidate`（`decision = "MODIFIED"` 或 `approve = true` 时选填，必须为非空 JSON 对象，合并覆盖原 `candidate_json` 对应属性）；操作人字段二选一传入 `reviewer_id` 或 `operator_id`（`1..64` 字符）；审批说明字段二选一传入 `review_note` 或 `reason`（`1..256` 字符）。
- **响应字段**：`trace_id`、`review_id`、`status`（`kb_extract_review_queue` 持久化状态：`APPROVED` 或 `REJECTED`；`MODIFIED` 修正通过时落库状态为 `APPROVED`）、`review_status`（本次裁定动作结果：`APPROVED`、`MODIFIED` 或 `REJECTED`）、`commit_lsn`。

---

## 5. 出站模型服务 SPI 契约（`ADP-OUT`）

生产模式下由外部统一模型网关提供以下 4 个 HTTP 接口：
1. `POST /spi/v1/embeddings`：输入 `{model_id, input_type, dimensions: 1024, normalize: true, texts[]}`，返回 `{model_id, dimensions: 1024, embeddings: float[][]}`。
2. `POST /spi/v1/rerank`：输入 `{model_id, query, documents: [{id, text}], top_n}`，返回 `{model_id, results: [{id, rerank_score}]}`。
3. `POST /spi/v1/extract`：输入 `{schema_version, doc_metadata, chunk, allowed_relations_schema}`，返回 `{schema_version, extractions[]}`。
4. `POST /spi/v1/nli-score`：输入 `{model_id, pairs: [{pair_id, premise, hypothesis}]}`，返回 `{model_id, scores: [{pair_id, entailment_prob, contradiction_prob, neutral_prob}]}`。
