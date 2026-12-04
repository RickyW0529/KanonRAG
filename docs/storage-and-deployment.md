# 存储模型与生产部署

KanonRAG 的存储层（子系统四）由关系型权威数据库、属性图数据库、Redis 状态缓存、64 分区顺序消息队列和 S3 兼容对象存储组成。

---

## 1. 关系型数据库 14 张物理表划分

完整建表脚本位于 [src/kanonrag/storage/ddl/postgres_schema.sql](../src/kanonrag/storage/ddl/postgres_schema.sql)，按职责分为四个表域：

### 1.1 本体与核心图谱域（权威表 1 ~ 4）
1. `kb_ontology_schemas`：注册 8 类受控关系（`LEGAL_REP_OF`、`KINSHIP_WITH`、`HOLDS_SHARE`、`GUARANTEES`、`IMPLICIT_ASSOC`、`SUPERSEDES`、`SUPPLEMENTS`、`REFERS_TO`）的主客体白名单、排他策略、PageRank 边权重、抽取属性 Schema 与蕴含命题模板。
2. `kb_entities`：存储 `Company`、`Person`、`PolicyDoc`、`Clause` 四类实体。包含非归并状态下的 `(entity_type, cert_no_hmac)` 条件唯一索引、`pg_trgm` 名称模糊索引、别名 GIN 索引与 256 分桶表达式索引。
3. `kb_canonical_facts`：存储双时态权威事实，持久化共证前的结构化基线密级与权限列（`base_visibility_tier`、`base_owner_org_codes`、`base_acl_roles`、`has_structured_support`）以及逐切片原文引文映射（`chunk_evidence_map`）。通过 `btree_gist` 排他约束保证 `TARGET_EXCLUSIVE` 未屏蔽记录的 `daterange(valid_from, valid_to, '[)')` 不重叠，并通过行级触发器保证 `SYMMETRIC_EXCLUSIVE` 跨主客体列区间不重叠。
4. `kb_entity_merge_lineage`：记录 `MERGE` 与 `SPLIT` 血缘及受影响令牌数组，条件唯一索引限制同一 `parent_merge_id` 仅允许执行一次 `SPLIT`。

### 1.2 文档与层级切片域（权威表 5 ~ 6）
5. `kb_documents`：记录文档标题、跨机构脱敏标题、发文字号、来源类型、可见性等级、OCR 置信度与双时态时间戳。
6. `kb_chunks`：存储目录节点、正文条款、跨页合并表格与页脚切片（不含向量列，无指向派生表的外键），建立有效切片 `tsv_tokens` GIN 索引、目录树索引与 256 分桶索引。

### 1.3 异步派生视图域（派生表 7 ~ 9）
7. `kb_chunk_embeddings`：按 `LIST(model_id)` 列表分区的 `1024` 维切片向量表，各模型子分区建立 `WHERE is_active = TRUE` 的局部有效 HNSW 索引与窄过滤复合 B-Tree 索引。
8. `kb_graph_embeddings`：按 `LIST(model_id)` 列表分区的实体与事实语义向量表（冗余保存派生 `entity_status` 供 256 分桶对账独立核验标量漂移），分别对有效 `ENTITY` 与有效 `FACT` 建立局部 HNSW 索引。
9. `kb_topic_communities`：存储两层 Leiden 聚类生成的结构化主题社区、核心实体、TF-IDF 标签、关系分布与代表性切片主键。

### 1.4 运行管控、断点、复核、审计与发件箱域（表 10 ~ 14）
10. `kb_idempotency_keys`：按 `RANGE(created_date)` 自然日分区的写入幂等租约与响应缓存表。
11. `kb_ingestion_step_journal`：文档 6 阶段步骤级断点续跑表。
12. `kb_extract_review_queue`：NLI 灰区（`[0.60, 0.85)`）与低可信等级压制候选的人工复核工单表。
13. `kb_query_audit_log`：按 `RANGE(created_at)` 自然月分区的在线查询合规审计表。
14. `kb_outbox_events`：按 `RANGE(created_date)` 自然日分区的事务发件箱表（供国产信创数据库环境按 `(commit_scn, tx_op_seq)` 顺序消费）。

范围分区表（表 10、13、14）不设置 `DEFAULT` 分区，由守护循环定时提前预建未来日/月分区；过期日分区与月分区统一通过 `PostgresPartitionManager` 执行 `DETACH PARTITION CONCURRENTLY`（避免 PG16 存在 `DEFAULT` 分区时的 `55000` 锁冲突报错）后直接 `DROP TABLE` 回收空间，不产生全表 `VACUUM` 抖动。

---

## 2. 属性图数据库双层边模型与 Redis 键值

### 2.1 Neo4j 5.x 双层关系结构
索引脚本位于 [src/kanonrag/storage/ddl/neo4j_schema.cypher](../src/kanonrag/storage/ddl/neo4j_schema.cypher)：
- **现行有效层**：仅保存 `valid_to IS NULL AND is_masked = FALSE` 的事实，映射为 8 类原生关系类型。在线查询读取节点活跃度数时直接汇总这 8 个原生关系组头部计数，不扫描历史边。
- **历史归档层（`:HIST_REL`）**：事实到期闭合或被在线屏蔽时，消费器原子删除现行原生边并写入 `:HIST_REL` 归档边（记录 `orig_rel_type`、`valid_to`、`is_masked`、`closed_at_lsn`），仅供历史时点回溯分支联查。

### 2.2 Redis 状态缓存与集群 Hash Tag
- `wm:{graph}:epoch` / `wm:{graph}:lsn_hex` / `wm:{graph}:global_lsn_hex`（及 `{doc}` 同构键）：保留花括号 Hash Tag 确保同一域的 3 个键落在同一 Redis Cluster 哈希槽，满足 Lua 脚本多键原子执行约束。
- `breaker:chg:{{batch_source}}:{yyyyMMddHHmm}`（运行时实际键形如 `breaker:chg:{SRC_A}:202612041200`）：保留 `{<batch_source>}` 花括号 Hash Tag 确保同一数据源的 60 个分钟桶落在同一 Redis Cluster 哈希槽以支持单槽 `MGET`，按分钟桶统计闭合与覆盖边数，固定 `3900s`（65 分钟）过期。
- `sess:{caller_id}:{org_code}:{session_id}`：按调用方、机构、会话三级隔离保存最近 5 轮对话摘要，滑动 `1800s`（30 分钟）过期。

---

## 3. 生产环境部署流程

### 3.1 使用 Docker Compose 启动基础设施

仓库根目录提供了 [docker-compose.yml](../docker-compose.yml)，包含开启 `wal_level=logical` 并自动挂载 14 表建表脚本的 PostgreSQL 16 + `pgvector`、Neo4j 5.25、Redis 7.4、64 分区 Kafka 3.8（KRaft 模式，关闭日志压缩，保留 168 小时）与 MinIO：

```bash
cp .env.example .env
docker compose up -d
```

在 Neo4j 容器就绪后导入图约束与索引：

```bash
uv run kanonrag print-ddl --target neo4j | docker exec -i kanonrag-neo4j cypher-shell -u neo4j -p kanonrag_graph
```

### 3.2 分离启动读写网关与后台同步消费进程

生产环境可将只读查询网关、写入治理网关与异步派生同步进程拆分为独立进程组部署：

```bash
# 启动只读查询网关池（仅暴露 5 个 /v1/query/* 接口）
uv run kanonrag serve --mode production --gateway-role read --host 0.0.0.0 --port 8001

# 启动写入与治理网关池（仅暴露 5 个 /v1/ingestion/* 与 /v1/governance/* 接口）
uv run kanonrag serve --mode production --gateway-role write --host 0.0.0.0 --port 8002

# 启动文档异步管线（MOD-1B）、CDC 顺序分发与双视图消费（MOD-2A/2B）、256 分桶对账（MOD-2C）守护进程
uv run kanonrag worker --mode production
```

### 3.3 构建容器镜像与容器化运行

仓库根目录提供了基于 Python 3.11 与 `uv` 的多阶段 [Dockerfile](../Dockerfile)，以只读虚拟环境与非 `root` 用户（`kanon`）打包生产运行时镜像：

```bash
# 构建应用镜像
docker build -t kanonrag:0.1.0 .

# 单机零依赖模式容器验证
docker run --rm -p 8000:8000 kanonrag:0.1.0

# 生产模式下分别启动只读网关、写入网关与后台同步 Worker
docker run -d --name kanonrag-gw-read --env-file .env -p 8001:8001 \
  kanonrag:0.1.0 kanonrag serve --mode production --gateway-role read --host 0.0.0.0 --port 8001

docker run -d --name kanonrag-gw-write --env-file .env -p 8002:8002 \
  kanonrag:0.1.0 kanonrag serve --mode production --gateway-role write --host 0.0.0.0 --port 8002

docker run -d --name kanonrag-worker --env-file .env \
  kanonrag:0.1.0 kanonrag worker --mode production
```

---

## 4. 国产信创环境等效映射

当底层切换至信创基础设施时，保持上层业务代码与 HTTP 接口不变，按以下配置切换存储适配：

| 组件层次 | 开源标准配置 | 信创等效配置 |
| :--- | :--- | :--- |
| 关系型权威主库 | PostgreSQL 16（`btree_gist` + 逻辑复制槽） | OceanBase 4.x 或 GaussDB：执行 [xinchuang_schema.sql](../src/kanonrag/storage/ddl/xinchuang_schema.sql) 建立 `active_target_key` 生成列唯一索引与历史重叠触发器，设置 `KANONRAG_CDC_CAPTURE_MODE=outbox` 启用 `kb_outbox_events` 顺序扫描 |
| 向量存储 | `pgvector 0.8+` 列表分区 + 局部 HNSW | OceanBase 4.3+ 原生向量分区索引，或 GaussDB 配合按 `model_id` 独立建集合的 Milvus 2.4+ 集群 |
| 属性图数据库 | Neo4j 5.x | TuGraph 企业版（定义 `Entity` 顶点表、8 张现行原生边表、`HIST_REL` 边表与 `MERGED_INTO` 边表） |
| 缓存与顺序队列 | Redis 7.x + Kafka 3.x | TongRDS（直接兼容 Lua 水位线脚本）+ RocketMQ 5.x（64 队列 FIFO 顺序主题，保留 168 小时） |
