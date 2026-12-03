# 系统架构说明

KanonRAG 在接入网关层与出站模型适配层之间划分为四个职责独立的一级子系统。所有权威数据写入集中于关系型主数据库的单一本地事务，图数据库、向量分区表和主题社区表全部作为单向引用的异步派生视图维护。

---

## 1. 接入网关层（`gateway/`）

网关支持按 `--gateway-role read` 与 `--gateway-role write` 拆分为物理隔离的两套实例池：
- **只读查询网关（`GW-READ`）**：承载 5 个 `/v1/query/*` 接口，单请求体上限 `256 KB`，未显式传入截止时间戳时默认总预算 `2000ms`。
- **写入与治理网关（`GW-WRITE`）**：承载 5 个 `/v1/ingestion/*` 与 `/v1/governance/*` 接口，单请求体上限 `16 MB`，强制要求 `Idempotency-Key` 并按 RFC 8785 规范化 JSON 计算 `request_sha256`。

每个入站请求按固定五步前置管线执行：
1. **剩余时限快速拒绝**：到达入口立即计算 `remaining_ms = X-Request-Deadline-Ms - now_ms()`，若 `< 150ms` 直接返回 HTTP `503 DEADLINE_BUDGET_EXHAUSTED`（`Retry-After: 1`）。
2. **身份与治理角色校验**：校验 `X-Caller-Id`、`X-Org-Code`、`X-Access-Roles`；3 个治理接口额外要求角色包含 `ROLE_KG_GOVERNOR` 或 `ROLE_DATA_STEWARD`。
3. **调用方配额限流**：按 `(网关池, X-Caller-Id, 接口路径)` 维护滑动令牌桶与最大在途并发度，超限返回 HTTP `429 CALLER_RATE_LIMITED`。
4. **体积核验与规范摘要**：校验字节上限、解析 JSON 并计算 `request_sha256`。
5. **脱敏访问日志**：仅记录 `trace_id`、接口路径、调用方、机构编码、状态码、总耗时和入口剩余时限，禁止打印请求体或明文证件号。

---

## 2. 出站模型适配层（`adapters/`）

出站模型客户端通过两套独立 HTTP/2 连接池访问外部模型网关：
- **在线高优连接池（`POOL-ONLINE`）**：最大连接数 `16`，注入 `X-Traffic-Priority: ONLINE_CRITICAL`，本地并发信号量上限 `256`（超限立即快速失败触发检索侧算子降级）。在线查询向量化首请求满 `120ms` 未返回、剩余预算 `> 160ms` 且空闲信号量槽位 `>= 64` 时，自动在另一连接并发发送带 `X-Hedged-Attempt: 1` 的备份请求，采纳先返回结果并在备份胜出时向 `degraded_operators` 记录 `EMBEDDING_BACKUP_USED`。
- **离线低优连接池（`POOL-OFFLINE`）**：最大连接数 `8`，注入 `X-Traffic-Priority: OFFLINE_BATCH`，按接口设置独立信号量（`extract: 16`、`nli-score: 24`、`embeddings: 32`），对 HTTP `429/502/503/504` 执行最多 `3` 次全抖动指数退避重试。

所有返回的 `1024` 维向量均执行 L2 范数校验：若 `|norm - 1.0| > 1e-3` 在本地归一化，零向量直接按契约异常丢弃。

---

## 3. 子系统一：数据接入与知识构建（`ingestion/`）

### 3.1 模块 1A：同步事务写入、变更熔断与双时态分段（`mod_1a_tx_writer/`）

1. **幂等租约控制**：写请求先在独立短事务内按幂等键获取咨询锁，跨昨日与今日日分区核查 `kb_idempotency_keys`。已完成且请求摘要一致直接原样返回缓存响应；摘要不一致返回 `409 IDEMPOTENCY_PAYLOAD_MISMATCH`；处于 60 秒租约期内返回 `409 IDEMPOTENCY_CONFLICT_IN_PROGRESS`；后续主事务异常回滚时自动清理未完成租约。
2. **文档来源门禁**：`provenance_type = 'AI_DERIVED_SUMMARY'` 的文档直接写入 `BLOCKED` 状态并返回 HTTP `200`，不发出变更流事件，也不进入解析队列。
3. **60 分钟滑动窗口变更熔断**：按 `batch_source` 与分钟桶统计闭合及覆盖的存量现行边条数。全库现行有效边 `>= 10,000` 条时限制 60 分钟累计变更比例 `<= 5%`；`< 10,000` 条时限制单批次 `<= 500` 条。超限返回 `422 CIRCUIT_BREAKER_TRIPPED`，治理管理员核查确认后可签发 HMAC 令牌通过 `X-Governance-Override-Token` 放行。
4. **升序行锁与双时态分段**：事务内先沿 `merged_into_id` 解析合并链，收集涉及的全部去重实体编号按 UTF-8 字节升序加 `FOR UPDATE` 行锁，避免并发死锁。对 `TARGET_EXCLUSIVE`（如法定代表人）与 `SYMMETRIC_EXCLUSIVE`（如配偶亲属关系，强制起点编号小于终点编号）：
   - 若存量重叠记录存在更高 `authority_rank`，新记录转入 `kb_extract_review_queue`（`AUTHORITY_RANK_SUPPRESSED`）；
   - 当传入无截止日的历史补录记录且存在更大起点的后继记录时，自动取最小后继生效日封顶 `valid_to`；
   - 按重叠拓扑自动执行正向截断、全覆盖屏蔽、右侧前截断克隆或区间内部切分克隆。
5. **动态可见性聚合与在线治理**：事实的 `effective_visibility_tier` 按全部有效支撑源取最宽松等级（`PUBLIC_FULL > CROSS_ORG_CLUE > STRICT_ISOLATED`）。支持三类治理事务：
   - **制度换版废止（`versions:supersede`）**：闭合旧制度、失活下属切片、建立 `SUPERSEDES` 边，并自动闭合仅由该旧制度支撑的孤儿抽取事实；
   - **关系在线屏蔽与恢复（`edges:mask`）**：屏蔽边迁入 `:HIST_REL`，取消屏蔽前校验排他区间无冲突；
   - **实体归并与可逆拆分（`entities:merge`）**：归并时将下游重定向指针统一压缩为 1 跳并记录端点变更凭证，拆分时强制按后进先出（LIFO）逆序还原。

### 3.2 模块 1B：6 阶段断点续跑文档流水线（`mod_1b_doc_pipeline/`）

按 `(doc_id, step_name, content_sha256)` 在 `kb_ingestion_step_journal` 记录状态（单步产物超过 `256 KB` 时使用 Zstandard 压缩卸载至对象存储）：
1. `SOURCE_CHECK`：复核文档哈希与来源，状态切为 `PARSING`。
2. `LAYOUT_PARSE`：解析目录大纲、正文段落、页脚注释与表格；当跨页表格满足物理列数相同、列宽最大偏差 `<= 0.08` 且重复表头或续表标记匹配时自动合并；单页最低 OCR 置信度 `< 0.90` 或续表列错位时转入 `EXCEPTION_PENDING`。
3. `CHUNK_SAVE`：按章节构建 `DIRECTORY_NODE`、超 `1200` 字符按句切分的 `CLAUSE_BODY`、超 `40` 行按 `25` 行保留表头分块的 `TABLE_BLOCK` 及 `FOOTNOTE`，前置拼接 `[发文字号 | 文档标题 | 章节路径 | 表格列头]` 生成 `contextualized_text`，提取显式条文交叉引用后回调模块 1A 先行落盘切片。
4. `ONTOLOGY_EXTRACT`：跳过目录节点与短于 `12` 字符的页脚，按当前启用本体 Schema 调用 `/spi/v1/extract` 并执行主客体类型白名单硬过滤。
5. `NLI_VERIFY`：先执行正文 `NFKC` 去空白连续子串核对或表格行列坐标原值核对，未命中直接丢弃；通过项按 `24` 条微批调用 `/spi/v1/nli-score`：`>= 0.85` 放行，`[0.60, 0.85)` 去重写入人工复核表，`< 0.60` 丢弃。
6. `ENTITY_DISAMBIG`：直查主库 `kb_entities` 与 `kb_canonical_facts` 完成两级消歧（不读异步图库或向量表），回调模块 1A 本地事务入库并将文档置为 `INDEXED`。

---

## 4. 子系统二：多存储异步同步与分桶对账（`synchronization/`）

1. **模块 2A（变更捕获与保序分发）**：消费 PostgreSQL 逻辑复制槽或发件箱表（具备 `3000ms` 未提交序列号空洞等待屏障），将三元复合位点 `(ver_tli, ver_lsn, ver_seq)` 编码为 25 位大写十六进制 `lsn_hex`，按 `murmur2_unsigned(routing_key) % 64` 投递至 64 个顺序分区（`TARGET_EXCLUSIVE` 事实按 `obj_entity_id` 路由，其余事实按 `subj_entity_id` 路由，文档与切片按 `doc_id` 路由）。对空闲超过 `200ms` 的分区自动注入 `HEARTBEAT` 事件。
2. **模块 2B-1（图拓扑与主题社区消费器）**：在属性图数据库维护 `:Entity`、`:MERGED_INTO`、8 类现行有效原生关系边与 `:HIST_REL` 历史归档边，每次写入跨现行层与归档层核对 `lsn_hex` 单调递增。同时对新增业务切片按 `mount_score >= 3` 实时挂载至二级主题社区，后台按文档大类运行两层 Leiden 聚类（一级分辨率 `0.5`，二级分辨率 `1.2`），以确定性规则提取核心实体、TF-IDF 标签、关系计数与代表性切片。
3. **模块 2B-2（双向量消费器与零停机换模）**：更新切片向量表 `kb_chunk_embeddings` 与图元素语义向量表 `kb_graph_embeddings`；失活事件与纯权限标量变更直接原地更新标量列，不重复调用向量接口。更换向量模型时按 `CREATING -> SNAPSHOT_BACKFILL -> INDEX_BUILDING -> DELTA_CATCHUP -> ACTIVE_SERVING -> DETACHED_DROPPED` 六阶段推进，切换前核验新模型分区 `256/256` 桶校验和全部对齐。
4. **模块 2C（Lua 双水位线与 256 分桶对账）**：通过保留 `{graph}`、`{doc}` Hash Tag 的 Redis Lua 脚本校验消费批次号 `epoch` 并重算全 64 分区最小位点。后台对账器在安全水位线下界内按 `MD5(pk)[0]` 扫描 256 个桶，发现不一致时经二次复核、主库最新行比对（过滤 `master_lsn > cur_wm` 的正常在途变更）后，向原顺序分区投递 `RECONCILE_REPAIR` 修复事件（单桶单轮自动修复上限 `2,000` 条）。

---

## 5. 子系统三：在线混合检索引擎（`retrieval/`）

1. **模块 3A（会话补全、水位线绑定与问题拆解）**：复核 `< 150ms` 预算门槛，构造图边、图元素向量、切片与切片向量三套底层权限下推谓词；在 `15ms` 上限内按 `sess:{caller_id}:{org_code}:{session_id}` 读取最近 5 轮记录补全企业、自然人、文号与时间指代；比对 `required_lsn_hex` 与从库回放位点，从库滞后时自动切回主库只读池并记录 `REPLICA_FALLBACK`；将输入问题分类拆解为 `QueryPlan`。
2. **模块 3B（三路并行召回）**：
   - **通道 A**：结合证件哈希/三元组词法匹配与图元素向量近邻定位种子；常规节点（现行原生关系度数 `< 2000`）正向受限遍历，遇到 `>= 2000` 度大节点立即停止正向展开，改从最多 `50` 个低度数对端节点执行一跳与二跳桥接反向求交；携带历史基准日时切换至现行边与 `:HIST_REL` 双层粗筛加主库双时态精确核验。
   - **通道 B**：扫描有效切片倒排词元索引与主题社区表，批量预取上级父章节节点。
   - **通道 C**：探测窄过滤有效候选数，`< 1500` 条走精确余弦距离计算，`>= 1500` 条走局部有效 HNSW 迭代扫描。
3. **模块 3C（稀疏三部图排序与限时补检）**：裁剪低相似度图种子（剔除 `< 0.62` 的纯向量实体种子及其单线引出边），对全文与向量切片执行 RRF（`k=60`）融合并沿父章节及 `SUPPLEMENTS` / `REFERS_TO` 展开一跳条款；按 `250 实体 + 350 事实 + 200 切片 <= 800` 配额构建内存稀疏三部图，运行阻尼系数 `0.85`、上限 `15` 次幂迭代的近似个性化 PageRank；当剩余时限 `> 700ms` 且高分二跳发现新主体或新文号时，触发最多 1 轮 `< 80ms` 硬超时的定向补充检索。
4. **模块 3D（限时重排、跨机构脱敏与审计）**：排除纯目录节点后，在剩余时限 `> 400ms` 时调用 `/spi/v1/rerank` 按 `0.35 * ppr + 0.65 * rerank` 融合排序（否则保留拓扑分并标记 `RERANK`）；按调用方机构与角色将事实分流为完整 `verified_facts` 或剥离敏感字段的 `cross_org_clues`；响应返回后异步更新 Redis 会话，并对证件号掩码处理后批量写入按月分区的 `kb_query_audit_log`（内存队列满 `8,192` 条时自动溢出写入本地滚动 JSONL 文件）。
