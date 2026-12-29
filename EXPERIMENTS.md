# ResearchRAG-Eval 实验记录

## 真实链路

本机 PostgreSQL 19、Redis 7.4.2，Windows 原生进程。Docker Desktop 启动失败，本轮未使用 Compose。FastAPI TestClient 调用提交、回放和 SSE 接口，数据库事务发件箱经 Redis Streams 驱动四个并发 Worker。每题启动独立的本地 V4 子进程，加载本仓库 src/unified.py 和本地 V4 依赖、只读 MCP 与私有论文库。不是远程 HTTP 压测。全套运行需要自备语料、模型、知识卡片及兼容的 V4 支持模块。

- run_da6d43487875，冻结 52 题回归，lexical，每题 16 次调用预算。完成 52/52，208 个评测步骤，组内 pending 0。36 道正例中 26 道满足全部文档与页码配对要求。16 道负例全部拒答。未对所有答案进行人工正确性判定。
- 耗时 137.67 秒（开始消费至完成回放和续传检查），图内执行时间中位数 3918.87 ms，不含进程启动。38 次词法检索、13 次定位未找到、1 次定位歧义。SSE 根据第二个事件 ID 重连，返回序列等于原序列剩余部分。
- 旧版本仅凭工具名猜测路由，本版从实际检索节点读取请求模式、实际模式、轮次与候选数。未采集节点耗时的步骤使用 0 占位，汇总用真实图耗时。旧的 3 题 smoke 测试有意配置了一条期望 hybrid、执行 lexical 的偏差样例，不能解读为模型路由准确率。
- 初次诊断发现相对路径生成 file URI 触发异常，历史桥接层未区分图异常和正常返回。已修正并重新运行，废弃诊断批次。

## 故障注入

在独立进程写入第二步后强制退出，验证租约有效时不能提前 ACK。测试主动使数据库租约过期，再以 XAUTOCLAIM 接管。run_56e71ceaa971 从开始接管到完成 9.53 秒，不含等待租约时间。另一题模拟数据库提交后丢失 ACK。两题合计持久化 8 步，接管者复用 2 步，重复投递跳过 1 次，过期版本写入被拒绝，pending 0。恢复重跑整题，不能保证外部模型或副作用只执行一次。

## 检索消融与并发

从目录按论文名去掉翻译版后排除 eval100、p35、blind10、blind52 中已出现的文档，自动取 12 篇的含数值段落，依次做关键词探针和英文改写探针。改写与关键词共享目标页。没有人工逐条验证问答语义，未覆盖全部历史训练资料，不能作为独立人工盲测。指标为前 5 个块包含指定文档和页码的题数。

| 查询 | FTS5 BM25 | MiniLM | RRF | RRF + Cross-Encoder |
|---|---:|---:|---:|---:|
| 原文关键词 | 11 | 2 | 11 | 11 |
| 英文改写 | 2 | 4 | 3 | 4 |

改写探针每题重复 5 次。下表为本地 FTS5 微基准，线程独立连接，256 项 LRU 仅在该次测试内有效。单位为请求/秒和单次查询 P95 毫秒，不含排队。逐项验证缓存结果与未缓存一致。缓存未启用于线上查询，真实收益依赖重复率。

| 线程 | 无缓存 QPS / P95 | 有缓存 QPS / P95 |
|---:|---:|---:|
| 1 | 15.3 / 92.76 | 69.4 / 83.18 |
| 2 | 25.1 / 106.55 | 111.8 / 93.05 |
| 4 | 45.4 / 115.05 | 166.5 / 98.23 |
| 8 | 72.0 / 138.38 | 186.0 / 141.03 |

## 复现

从仓库根目录运行。先安装 eval/requirements.txt，设置 PYTHONPATH 指向 eval，PG_DSN、REDIS_URL 指向专用测试实例，RESEARCHRAG_V4_DIR 和 RESEARCHRAG_PYTHON 指向本地运行时和解释器。按需设置 RAG_SITE_PACKAGES、RAG_ROOT、RAG_ORIGINALS_DIR、RAG_DENSE_INDEX 和 RAG_TORCH_PY。不要使用生产数据库。评测数据仅保留在本地。

    python -m pytest tests eval/tests
    python eval/scripts/live_bench.py <blind52_frozen.json> 52 lexical 4
    python eval/scripts/live_fault.py
    python eval/scripts/ablation.py eval/docs/paraphrase12.json

回归文件包含 cases 数组，每题提供 id、user、answerable、slots。每个 slot 提供 doc 前缀和 pages 数组。回归题与原始 PDF 不随仓库发布。本地存储包含问题与引用片段。公开改写探针只含问题、文档指纹和页号。
