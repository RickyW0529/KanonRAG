# KanonRAG

KanonRAG 是一个面向严肃业务场景的企业级双时态知识图谱与混合文档检索引擎，使用 Python 3.11+（`uv` + `FastAPI` + `asyncpg` + `SciPy` + `leidenalg`）构建。

引擎向上游智能体编排服务、审批辅助后端与搜索门户提供结构化证据包检索，不直接面向终端用户生成自由文本回答；底层以关系型主数据库作为唯一权威写入源，异步同步属性图数据库、双向量分区表与多层级主题社区表，并在查询出口执行机构级与角色级的可见性过滤及字段脱敏。

项目内置两套运行模式：
- **单机零依赖模式（`standalone`）**：无需安装外部数据库或显卡服务，克隆仓库后一条命令即可跑通结构化入库、文档解析抽取、图与向量同步、跨机构脱敏检索和历史时点回溯。
- **生产多引擎模式（`production`）**：完整对接 PostgreSQL 16 + `pgvector`、Neo4j 5.x、Redis 7.x、Kafka 3.x、MinIO 及外部统一模型服务网关，同时提供国产信创环境（OceanBase / GaussDB + TuGraph + TongRDS + RocketMQ）等效 DDL 与适配结构。

---

## 30 秒快速启动

确保本地已安装 Python 3.11+ 与 [uv](https://docs.astral.sh/uv/)：

```bash
# 1. 安装依赖（含开发与测试组件）
uv sync --python 3.11 --extra dev

# 2. 运行零外部依赖端到端演示（覆盖双时态入库、文档抽取、跨机构线索脱敏与历史快照回溯）
uv run kanonrag demo

# 3. 启动本地 HTTP 接口服务（默认监听 http://127.0.0.1:8000，挂载全部 11 个 /v1/* 接口）
uv run kanonrag serve --host 127.0.0.1 --port 8000

# 4. 运行自动化测试套件
uv run pytest -v
```

服务启动后可访问 `http://127.0.0.1:8000/healthz` 查看当前启用的向量模型编号以及 `graph_lsn`、`doc_lsn` 双同步水位线。更多请求示例见 [快速上手指南](docs/quickstart.md)。

---

## 核心工程特性

- **单一权威源与双时态区间分段**：所有实体、双时态事实、文档与切片统一在关系型主库单个本地事务内加升序行锁写入。系统独立记录信息披露日、业务生效区间 `[valid_from, valid_to)` 与系统认知区间 `[ingested_at, invalidated_at)`，自动处理正向换届截断、区间内部切分、历史补录封顶及来源可信等级仲裁（工商登记 `100`、正式制度 `80`、报告抽取 `50`）。
- **受控文档抽取与两级实体消歧**：文档流水线按 6 个步骤（来源核查、版面与跨页表格还原、层级切片落盘、本体白名单抽取、原文子串/表格坐标精确核对与语义蕴含评分、主库两级消歧）维护断点日志，失败重试直接从首个未完成步骤续跑。无证件自然人仅在标准名一致且与同篇共现机构存在唯一 1~2 跳现行关联时才复用存量实体。
- **64 分区保序同步与 256 分桶自愈对账**：主库事务变更附加 25 位定长十六进制复合位点 `lsn_hex`，按主体或文档哈希路由至 64 个顺序分区，空闲分区每 `200ms` 发送心跳对齐。Redis Lua 原子脚本实时推进 `graph_lsn` 与 `doc_lsn` 双水位线；后台对账器按主键 `MD5` 首字节切分 256 个桶核对主库与图库、向量表的校验和，自动剔除队列在途变更并对确认差异单桶投递修复事件。
- **三路并行召回、大节点反向求交与稀疏三部图排序**：在线查询并发执行图谱双通道定位、全文词元与 Leiden 主题社区检索、有效切片向量检索（窄过滤候选 `< 1500` 条时切换精确余弦距离计算）。图遍历遇到活跃度数 `>= 2000` 的超级大节点时停止正向全量展开，改从最多 `50` 个低度数对端节点反向求交；随后在最多 `800` 节点的“实体—事实—切片”稀疏三部图上运行近似个性化 PageRank（`SciPy CSR`），并在剩余时限 `> 700ms` 时支持最多 1 轮 `< 80ms` 的定向补充检索。
- **三级可见性与跨机构线索字段级脱敏**：支持 `PUBLIC_FULL`、`CROSS_ORG_CLUE`、`STRICT_ISOLATED` 三级可见性。跨机构调用方命中未获原文授权的 `CROSS_ORG_CLUE` 事实时，系统保留关系拓扑与对端风险状态，自动置空原文引句、表格坐标与合同金额属性并替换为脱敏文档标题；未授权的 `STRICT_ISOLATED` 事实、切片及临时主体在扫描层与输出层双重拦截。证件号明文仅在内存瞬时计算 `HMAC-SHA256` 与 `AES-256-GCM` 密文，不写入任何日志或审计表。

---

## 目录结构（大模块 / 小模块 / 具体实现）

源码位于 `src/kanonrag/`，严格按 `大模块 / 小模块 / 具体实现` 三层组织：

```text
src/kanonrag/
├── app.py                              # 运行时装配容器与 FastAPI 应用工厂
├── cli.py                              # 命令行入口（serve / worker / demo / print-ddl）
├── core/                               # 大模块：全局公共契约
│   ├── config/settings.py              #   小模块：运行配置 / 全局参数表
│   ├── codecs/                         #   小模块：编码与密码学工具
│   │   ├── lsn.py                      #     25 位复合日志位点编解码与字典序比较
│   │   ├── ids.py                      #     确定性业务主键、RFC 8785 摘要、256 分桶与 Murmur2
│   │   └── crypto.py                   #     证件 NFKC 归一化、HMAC-SHA256、AES-256-GCM 与掩码
│   └── domain/                         #   小模块：领域模型与错误契约
│       ├── enums.py                    #     受控枚举字典与可见性偏序
│       ├── errors.py                   #     标准错误码与统一异常 JSON 信封
│       └── models.py                   #     跨模块数据记录与流水线载荷
├── gateway/                            # 大模块：入站读写接入网关层
│   ├── middleware/guards.py            #   小模块：前置管线 / 时限预算、鉴权、限流与脱敏访问日志
│   ├── read_gateway/                   #   小模块：只读查询网关（5 个 /v1/query/* 接口）
│   │   ├── schemas.py
│   │   └── router.py
│   └── write_gateway/                  #   小模块：写入与治理网关（6 个写入与治理接口）
│       ├── schemas.py
│       └── router.py
├── adapters/                           # 大模块：出站模型与文档解析适配层
│   ├── model_spi/                      #   小模块：统一模型服务客户端
│   │   ├── pools.py                    #     在线高优与离线低优物理隔离双 HTTP/2 连接池
│   │   ├── client.py                   #     4 个 /spi/v1/* 接口、120ms 对冲备份请求与 Schema 校验
│   │   └── local_provider.py           #     单机模式内置确定性向量、重排、抽取与蕴含评分实现
│   └── doc_parser/                     #   小模块：版面解析与断点载荷压缩
│       ├── layout_merger.py            #     跨页表格三条件合并、OCR 质检门禁与结构化版面解析
│       └── mineru_client.py            #     解析容器客户端与 >256KB Zstandard 对象存储卸载
├── ingestion/                          # 大模块：子系统一（数据接入与知识构建）
│   ├── mod_1a_tx_writer/               #   小模块：1A 同步事务写入与治理
│   │   ├── idempotency.py              #     60 秒幂等执行租约状态机
│   │   ├── circuit_breaker.py          #     按数据源 60 分钟滑动窗口变更比例熔断器
│   │   ├── bitemporal.py               #     升序行锁、可信等级仲裁、双时态分段与可见性聚合
│   │   ├── governance.py               #     制度换版废止、错误边屏蔽恢复、实体归并路径压缩与 LIFO 拆分
│   │   └── service.py                  #     权威主库统一事务提交服务
│   └── mod_1b_doc_pipeline/            #   小模块：1B 文档解析、受控抽取与两级消歧
│       ├── chunker.py                  #     目录层级切片、四段式上下文前缀、分词与条文引用提取
│       ├── verifier.py                 #     本体白名单过滤、原文/单元格精确核对与 NLI 三区间分流
│       ├── disambiguator.py            #     直查主库两级实体消歧（证件哈希 + 共现机构 1~2 跳关联）
│       └── orchestrator.py             #     6 阶段可断点续跑编排器
├── synchronization/                    # 大模块：子系统二（多存储异步同步与分桶对账）
│   ├── mod_2a_cdc_dispatcher/          #   小模块：2A 变更捕获与保序分发
│   │   ├── capture.py                  #     逻辑复制槽与发件箱连续序号空洞等待扫描器
│   │   └── dispatcher.py               #     64 分区固定哈希路由与 200ms 空闲分区心跳发生器
│   ├── mod_2b_view_sync/               #   小模块：2B 多视图派生同步与换模
│   │   ├── graph_consumer.py           #     现行原生边与 :HIST_REL 归档边跨层单调位点同步
│   │   ├── community_builder.py        #     实时切片增量挂载与双层 Leiden 社区聚类
│   │   ├── vector_consumer.py          #     切片与图元素语义向量微批生成及标量原地快更
│   │   └── model_switcher.py           #     零停机 6 阶段向量模型分区切换器
│   └── mod_2c_reconciler/              #   小模块：2C 双水位线与分桶对账
│       ├── watermark.py                #     分区批次号注册、Lua 水位线推进与 Redis 重启自愈
│       └── reconciler.py               #     256 分桶双回路校验和比对、在途过滤与单桶修复
├── retrieval/                          # 大模块：子系统三（在线混合检索引擎）
│   ├── mod_3a_query_planner/           #   小模块：3A 时限复核、会话补全与问题拆解
│   │   ├── security.py                 #     底层扫描权限下推谓词构造
│   │   ├── session_watermarks.py       #     三级键 5 轮指代消解、双水位线读取与从库位点绑定
│   │   └── planner.py                  #     复合问题五分类拆解与主库直查实体消歧
│   ├── mod_3b_parallel_recall/         #   小模块：3B 三路并行召回
│   │   ├── channel_a_graph.py          #     图谱双通道定位、>=2000 度反向求交与历史时点双层联查
│   │   ├── channel_b_lexical.py        #     全文词元、主题社区代表切片与上级父章节预取
│   │   ├── channel_c_vector.py         #     <1500 窄过滤精确余弦扫描与局部 HNSW 自适应切换
│   │   └── coordinator.py              #     三通道结构化并发编排
│   ├── mod_3c_subgraph_ranker/         #   小模块：3C 关联图统一排序与限时补检
│   │   ├── fusion_expander.py          #     种子阈值裁剪、RRF 融合与引用条款一跳展开
│   │   ├── tripartite_ppr.py           #     800 节点内存稀疏三部图构建与近似个性化 PageRank
│   │   └── followup_recall.py          #     >700ms 准入与 <80ms 硬超时的单轮定向补充检索
│   ├── mod_3d_rerank_guard/            #   小模块：3D 限时重排、脱敏与合规审计
│   │   ├── reranker.py                 #     >400ms 交叉重排调度与拓扑得分融合
│   │   ├── masking.py                  #     三级可见性核验与跨机构线索字段级剥离
│   │   └── audit_session.py            #     异步会话更新与 8192 有界审计队列（支持本地溢出落盘）
│   └── pipeline/service.py             #   小模块：5 个只读查询接口统一编排入口
└── storage/                            # 大模块：子系统四（多引擎数据存储层）
    ├── ports/interfaces.py             #   小模块：关系库、图库、状态缓存、事件总线与对象存储抽象端口
    ├── ddl/                            #   小模块：物理数据库与图索引 DDL
    │   ├── postgres_schema.sql         #     PostgreSQL 16 + pgvector 全部 14 张物理表与触发器
    │   ├── neo4j_schema.cypher         #     Neo4j 5.x 节点唯一约束与 20 个节点、关系及分桶索引
    │   └── xinchuang_schema.sql        #     OceanBase / GaussDB 等效排他索引与历史重叠触发器
    ├── postgres/                       #   小模块：PostgreSQL 16 生产存储与分区生命周期管理
    ├── neo4j/graph_store.py            #   小模块：Neo4j 5.x 双层图存储驱动
    ├── redis_cache/state_store.py      #   小模块：Redis 7.x Lua 原子脚本与缓存驱动
    ├── kafka_s3/production_bus.py      #   小模块：Kafka 64 分区事件总线与 S3/MinIO 客户端
    └── memory/standalone_stores.py     #   小模块：单机模式内存事务、双层图、向量与队列引擎
```

---

## 入站与出站接口总览

### 入站 HTTP 接口（11 个）

| 网关池 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| `GW-READ` | `POST /v1/query/evidence:retrieve` | 综合证据混合检索主入口，返回实体、已核实事实、跨机构脱敏线索、切片与双水位线 |
| `GW-READ` | `POST /v1/query/entities:resolve` | 企业与自然人名称、证件号消歧，自动沿合并链跳转现行主实体 |
| `GW-READ` | `POST /v1/query/subgraph:traverse` | `1..3` 跳受限现行子图遍历，支持大节点对端反向邻接求交 |
| `GW-READ` | `POST /v1/query/documents:hybrid` | 全文词元、有效切片向量与主题社区混合检索，支持父章节回填与一跳条文引用展开 |
| `GW-READ` | `POST /v1/query/snapshot:history` | 按业务生效基准日 `as_of_valid_date` 与系统认知截止时刻 `as_of_ingested_at` 回溯历史快照 |
| `GW-WRITE` | `POST /v1/ingestion/documents` | 原始文档幂等登记与来源核验（阻断 `AI_DERIVED_SUMMARY`），投递异步解析流水线 |
| `GW-WRITE` | `POST /v1/ingestion/facts:batch` | 结构化实体与双时态事实批量同步，含 60 分钟滑动窗熔断与区间自动分段 |
| `GW-WRITE` | `POST /v1/governance/versions:supersede` | 制度文件换版废止，单事务失活旧切片、建立 `SUPERSEDES` 边并重算或闭合关联事实 |
| `GW-WRITE` | `POST /v1/governance/edges:mask` | 错误关系在线屏蔽（迁入 `:HIST_REL` 归档层）与排他冲突核验恢复 |
| `GW-WRITE` | `POST /v1/governance/entities:merge` | 实体正向归并（含单跳路径压缩）与按 LIFO 顺序校验的可逆拆分 |
| `GW-WRITE` | `POST /v1/governance/reviews:decide` | 灰区待复核候选关系人工审批（通过、修正通过或驳回），单事务落库或关闭工单 |

### 出站模型服务 SPI（4 个）

系统通过物理隔离的在线高优连接池与离线低优连接池调用外部模型服务网关：`POST /spi/v1/embeddings`、`POST /spi/v1/rerank`、`POST /spi/v1/extract`、`POST /spi/v1/nli-score`。

---

## 项目文档索引

- [快速上手指南](docs/quickstart.md)：本地单机启动、CLI 工具与完整 `curl` 调用示例。
- [系统架构说明](docs/architecture.md)：网关层、出站适配层与四大一级子系统的内部机制与参数边界。
- [接口参考手册](docs/api-reference.md)：请求头规范、统一错误码、11 个入站接口与 4 个出站 SPI 报文结构。
- [存储模型与生产部署](docs/storage-and-deployment.md)：14 张关系表、Neo4j 双层边结构、Redis Lua 水位线、零停机换模及信创部署配置。

---

## 开源许可

本项目采用 [Apache License 2.0](LICENSE) 许可协议。
