# 第 20 章：性能剖析、基准与可观测性

前面十九章都在讲"系统怎么工作"。这一章讲"你怎么知道它工作得好不好"。三件事：
**指标**（系统自己报的数字，语义必须精确）、**基准**（你主动施加负载量出来的数字，
必须可比）、**剖析**（数字不对时，怎么定位到某一行代码）。

先记住一条贯穿全章的分界线：**指标和基准测的不是同一个东西**。指标是服务端在
真实流量下自我记录的直方图；基准是客户端用合成流量打进去、在**客户端**一侧量的
端到端时间。两者都有 TTFT，但一个从"请求到达引擎"算起，一个从"客户端发出 HTTP"
算起，中间隔着网络、tokenize、排队、detokenize。混用这两个数字是性能排查里最常见的
错误来源。

vLLM 的指标设计文档 `docs/design/metrics.md` 有一句关键的自述：v1 的指标在
**前端（API server）进程**里计算，不在 engine core 循环里，理由是"to minimize the
time between each forward pass"（`docs/design/metrics.md:153-167`）。这条决定解释了
后面所有看起来别扭的地方：为什么时间戳要在两个进程之间传、为什么某些间隔必须在
engine core 里打点、为什么多 API server 时日志会缺一段。

## 本课定位

### 你将学会

- 写出 TTFT / TPOT / ITL / queue / prefill / decode / inference 六个时间的定义式，
  并指出各自在源码里的**计算行**与**观测行**。
- 说清 `SchedulerStats`、`RequestStateStats`、`IterationStats` 三个统计对象的分工，
  以及一次 `record()` 里数据是怎么流动的。
- 解释 v1 指标为什么在前端算、什么时候会退化（`--api-server-count > 1`）。
- 用 `vllm bench serve` 的正确参数构造可复现负载，并说明为什么不同 benchmark 的
  吞吐数字不能直接比。
- 接入 torch profiler / nsys，区分"CPU bound"与"GPU bound"两类症状。
- 用一张"病症 → 证据 → 处置"的表定位七类常见问题。
- 说清仓库当前性能 CI 的真实形态（哪些是自动的、哪些要手工触发）。

### 前置知识

- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)：`EngineCoreOutputs`
  怎么从 engine core 回到前端。本章的指标就是挂在这条回程上的。
- [第 8 章 调度器与请求生命周期](../08-scheduler/README.md)：`EngineCoreEventType`
  （`QUEUED` / `SCHEDULED` / `PREEMPTED`）产生在哪、抢占意味着什么。
- [第 12 章 GPU ModelRunner 与一次 forward](../12-model-runner/README.md)：一次
  `execute_model` 覆盖什么范围，`--enforce-eager` 与 CUDA Graph 各改变哪一段。
- [第 14 章 torch.compile 与 CUDA Graph](../14-compile-cudagraph/README.md)：
  分段图与图捕获命中率，是本章"GPU bound 还是 CPU bound"判断的另一半依据。

### 本章不深入

- KV cache 容量怎么算、`gpu_memory_utilization` 怎么切 → [第 9 章](../09-kv-cache/README.md)。
- 抢占策略本身的实现 → [第 8 章](../08-scheduler/README.md)。
- 连接器与离载产生的指标名（`vllm:nixl_*`、`vllm:kv_block_*`）的语义细节 →
  [第 19 章](../19-disaggregated-kv/README.md)；本章只讲它们怎么被采集与聚合。
- OpenTelemetry 分布式追踪：`docs/design/metrics.md:664-718` 明确把它当独立话题。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码落点 |
|---|---|---|---|
| 首 token 时间 | TTFT | 请求进入前端到第一个输出 token 的时间 | `vllm/v1/metrics/stats.py:550` |
| 输出 token 间隔 | ITL | 相邻两次流式输出之间的墙钟间隔 | `stats.py:584` |
| 每输出 token 时间 | TPOT | `decode_time / (num_generation_tokens - 1)`，每请求一个样本（`(e2e-TTFT)/(n-1)` 是它的近似写法） | `stats.py:640` |
| 排队时间 | queue time | 首次 `QUEUED` 到首次 `SCHEDULED` | `stats.py:625` |
| 预填充时间 | prefill time | 首次 `SCHEDULED` 到首个 `NEW_TOKENS` | `stats.py:629` |
| 解码时间 | decode time | 首个到最后一个 `NEW_TOKENS` | `stats.py:633` |
| 推理时间 | inference time | 首次 `SCHEDULED` 到最后一个 `NEW_TOKENS`（= prefill + decode） | `stats.py:637` |
| 调度器统计 | `SchedulerStats` | 每步的 running/waiting/KV 使用率/缓存命中 | `stats.py:227` |
| 迭代统计 | `IterationStats` | 一次 `EngineCoreOutputs` 里所有请求的增量与间隔 | `stats.py:500` |

## 一、模块总览：它在系统里的位置

`vllm/v1/metrics/` 只做两件事：**收集**（把 engine core 与前端观察到的事件变成
数字）与**发布**（写到日志或 `/metrics`）。它不做采样决策、不做限流、不做告警。
模块边界很清楚：

```text
  engine core 进程                     前端（API server）进程
  ┌──────────────────────┐            ┌────────────────────────────────┐
  │ Scheduler            │            │ OutputProcessor                │
  │  record_event(...)   │            │  → IterationStats.update_*()   │
  │  make_stats()        │            │                                │
  │   └─ SchedulerStats ─┼── ZMQ ────►│ StatLoggerManager.record()     │
  │ EngineCoreOutputs    │            │   ├─ LoggingStatLogger   → 日志 │
  │  .scheduler_stats    │            │   └─ PrometheusStatLogger→ /metrics
  │  .timestamp (单调钟) │            │                                │
  └──────────────────────┘            └────────────────────────────────┘
```

它不负责：**不判断"好不好"**（阈值是 SRE 的事）、**不做跨实例聚合**（Prometheus 的
事）、**不采样 GPU kernel**（profiler 的事，见第四节）。`StatLoggerManager` 的 docstring
把多引擎的展开方式写得很直白（`vllm/v1/metrics/loggers.py:1372-1382`）：

> Logging happens at the level of the EngineCore (per scheduler).
> * DP: >1 EngineCore per AsyncLLM - loggers for each EngineCore.
> * With Local Logger, just make N copies for N EngineCores.
> * With Prometheus, we need a single logger with N "labels"

也就是说 DP=4 时日志会有四行（`Engine 000:` / `Engine 001:` …），而 Prometheus 只有
一份序列，靠 `engine` 标签区分。

## 二、关键数据结构

### 2.1 三个统计对象的分工

`SchedulerStats`（`vllm/v1/metrics/stats.py:227`）是**系统状态快照**，每步一份：

| 字段 | 含义 | 谁写 |
|---|---|---|
| `num_running_reqs` / `num_waiting_reqs` | running 数 / 未被延迟的 waiting 数 | `Scheduler.get_request_counts()` |
| `num_skipped_waiting_reqs` | 因临时约束或阻塞状态被推迟的 waiting 数 | 调度器 `deferred_waiting` |
| `num_preempted_reqs` | 距上次统计的抢占次数（在抢占时计数） | 调度器累加器 |
| `kv_cache_usage` | KV 块使用率，0—1 | `kv_cache_manager.usage` |
| `prefix_cache_stats` | 本地前缀缓存查询/命中 | `kv_cache_manager.make_prefix_cache_stats()` |
| `connector_prefix_cache_stats` | 外部（连接器/离载）命中 | 连接器 `get_external_cache_hit_sources` |
| `iteration_records` | 本批要上报的迭代明细（可含 GPU 耗时） | worker 侧 `IterationTimer` |
| `kv_cache_eviction_events` | 采样到的块淘汰事件（生命周期/空闲/重用间隔） | `kv_metrics_collector` |

`SchedulerStats` 的构造入参不止调度器自己的账。`make_stats()` 的签名
（`vllm/v1/core/sched/scheduler.py:3566-3572`）收了五个由别的子系统算好的统计包，
为 `None` 就不填对应字段：

| 入参 | 来自哪个子系统 | 填进 `SchedulerStats` 的哪个字段 |
|---|---|---|
| `spec_decoding_stats` | 投机解码（[第 16 章](../16-speculative-decoding/README.md)） | `spec_decoding_stats` |
| `kv_connector_stats` | KV 连接器（[第 19 章](../19-disaggregated-kv/README.md)） | `kv_connector_stats` |
| `ec_connector_stats` | EC 连接器（encoder cache 传输，见第 19 章 §4.7） | `ec_connector_stats` |
| `cudagraph_stats` | CUDA Graph 日志（`vllm/compilation/cuda_graph.py:32-37`） | `cudagraph_stats` |
| `perf_stats` | MFU 估算（`vllm/v1/metrics/perf.py`，需 `--enable-mfu-metrics`） | `perf_stats` |

`RequestStateStats`（`stats.py:271`）是**跨步累积的单请求状态**，只活在
`IterationStats.update_from_output` 的生命周期里：`num_generation_tokens`、
`num_preemptions`、`arrival_time`、`queued_ts`、`scheduled_ts`、`first_token_ts`、
`last_token_ts`。注意注释里的时钟域（`stats.py:277-285`）：

```python
    # This is an engine frontend timestamp (wall-clock)
    arrival_time: float = 0.0

    # These are engine core timestamps (monotonic)
    queued_ts: float = 0.0
    scheduled_ts: float = 0.0
    first_token_ts: float = 0.0
    last_token_ts: float = 0.0
```

`arrival_time` 是**前端墙钟**，后四个是 **engine core 单调钟**。两组时钟不能混算——
这正是 `docs/design/metrics.md:169-183` 强调的："monotonic clocks differ between
processes - each process has its own reference point. So it is meaningless to compare
monotonic timestamps from different processes."

`FinishedRequestStats`（`stats.py:300`）是**请求结束时的结算单**，一次性产出全部间隔，
Prometheus 的七个直方图全部从这里取数。

### 2.2 `IterationStats`：一次输出的容器

`IterationStats`（`stats.py:500`）在一次 `EngineCoreOutputs` 上创建，把该批里所有请求
的增量收进来。它的字段按用途分三类：token 计数（`num_generation_tokens`、
`prompt_token_stats`）、延迟样本（`time_to_first_tokens_iter`、
`inter_token_latencies_iter`）、以及待结算请求（`finished_requests`）。
`__init__` 里读一次环境变量（`stats.py:505-510`）并注释了原因：`update_from_output`
每个请求每步都跑，而 `envs` 属性访问在每个进程里都会重读环境。

### 2.3 命中率是滑动窗，不是累计值

`CachingMetrics`（`stats.py:40`）保存最近 `max_recent_requests`（默认 1000）个请求的
`(requests, queries, hits)` 三元组，用 `deque` 滑出旧样本：

```python
        while (
            len(self.query_queue) > 1
            and self.aggregated_requests > self.max_recent_requests
        ):
            old_requests, old_queries, old_hits = self.query_queue.popleft()
```

为什么不用累计值：`docs/design/metrics.md:421-448` 解释得很清楚——累计命中率会被历史
稀释，刚改完配置根本看不出变化。而 Prometheus 侧**故意不提供**命中率指标，只提供
`vllm:prefix_cache_queries` / `vllm:prefix_cache_hits` 两个计数器，让用户自己写
`rate(hit[5m]) / rate(query[5m])`，因为只有用户知道该用多长的窗口。

> 上面那行是 **PromQL**，粘到 Prometheus 的查询框里用，不是 shell 命令。两条规则：
> `rate()` 只接受 **counter**（所以命中率必须由两个 counter 相除得出，不能直接报一个
> gauge）；`/metrics` 上 counter 的名字带 `_total` 后缀，查询时写
> `rate(vllm:prefix_cache_hits_total[5m])`。后缀的来历见 §五 最后一条。

## 三、主流程逐步拆解

### 3.1 时间戳在 engine core 打点

指标的原料是事件时间戳。`REQUEST` 生命周期的三个事件由 `record_event` 写入
`request.events`，类型是 `EngineCoreEventType` 的 `QUEUED` / `SCHEDULED` / `PREEMPTED`。
只有 `collect_stats` 为真才记录（`vllm/v1/core/sched/scheduler.py:1631-1634`），
而 `collect_stats` 来自 `log_stats`——这就是 `--disable-log-stats` 的开关链：
`AsyncLLM(log_stats=not disable_log_stats)` → `Scheduler(collect_stats=...)`。

另一个时间戳是**批级**的：每个 `EngineCoreOutputs` 上的 `timestamp`，代表"这批新
token 是什么时候生成的"。批级而非逐请求的理由见 `docs/design/metrics.md:205-208`：
同一迭代里所有 token 是同一批 forward 产出的，逐请求采样只引入噪声。

### 3.2 engine core 汇总本步统计

`Scheduler.make_stats()` 是唯一的汇总出口（`vllm/v1/core/sched/scheduler.py:3566-3618`）：

```python
    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
        ec_connector_stats: ECConnectorStats | None = None,
    ) -> SchedulerStats | None:
        if not self.collect_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        # …
        num_running, num_waiting = self.get_request_counts()
        num_deferred = len(self.deferred_waiting)
        num_preempted_reqs, self._num_preempted_reqs = self._num_preempted_reqs, 0
```

两个细节值得注意。第一，`if not self.collect_stats: return None` 在最前面——
关掉统计后**整个对象的构造成本也省了**，不只是省日志 IO。第二，
`num_preempted_reqs` 是"读并清零"（`x, self._num_preempted_reqs = ... , 0`），
所以它是**增量计数器**，前端拿到的永远是"上一份统计以来新增的抢占数"，
Prometheus 侧用 `counter.inc()` 累加。这也意味着**两份统计之间如果丢了包，数字就永久少了**
——这是后面 4.2 节讨论的丢统计问题的根源。

`num_waiting_reqs` 的算法是 `num_waiting - num_deferred`：把"因临时约束被推迟"的请求
从 waiting 里扣掉，另存进 `num_skipped_waiting_reqs`。这个划分是为了让
`vllm:num_requests_waiting_by_reason` 能区分"容量不足"与"被延迟"。

### 3.3 前端把增量变成区间

`IterationStats.update_from_output` 处理每个请求的增量（`stats.py:550-551`、`580-587`）：

```python
        # Process the batch-level "new tokens" engine core event
        if is_prefilling:
            req_stats.first_token_ts = engine_core_timestamp
        else:
            itl = engine_core_timestamp - req_stats.last_token_ts
            self.inter_token_latencies_iter.append(itl)
```

注意 `IterationStats.iteration_timestamp` 取的是 `time.time()`（**墙钟**，
`stats.py:504`），而 `engine_core_timestamp` 是 engine core 的**单调钟**。两者只在这个
类里被分别与同域的时间戳相减，从不相减（`_time_since` 的入参永远是墙钟的
`arrival_time`）——这是全章"不许混算时钟域"的具体落实点。

`is_prefilling` 决定这个时间戳是"首 token 时刻"还是"一次 ITL 样本"。TTFT 在更早几行
算（`stats.py:550`）：`first_token_latency = self._time_since(req_stats.arrival_time)`，
其中 `_time_since` 是 `self.iteration_timestamp - start`，而 `arrival_time` 是前端墙钟。
所以 **TTFT 的终点是"前端处理这批输出的时刻"，不是"GPU 产出这个 token 的时刻"**，
两者差一个 IPC 往返加前端排队。这是 TTFT 无法小于"引擎步长 + 前端开销"的原因。

请求结束时一次性结清所有区间：

`vllm/v1/metrics/stats.py:622-644`

```python
        e2e_latency = self._time_since(req_stats.arrival_time)

        # Queued interval is from first QUEUED event to first SCHEDULED
        queued_time = req_stats.scheduled_ts - req_stats.queued_ts

        # Prefill interval is from first SCHEDULED to first NEW_TOKEN
        # Any preemptions during prefill is included in the interval
        prefill_time = req_stats.first_token_ts - req_stats.scheduled_ts

        # Decode interval is from first NEW_TOKEN to last NEW_TOKEN
        # Any preemptions during decode are included
        decode_time = req_stats.last_token_ts - req_stats.first_token_ts

        # Inference interval is from first SCHEDULED to last NEW_TOKEN
        # Any preemptions during prefill or decode are included
        inference_time = req_stats.last_token_ts - req_stats.scheduled_ts

        # Do not count the token generated by the prefill phase
        mean_time_per_output_token = (
            decode_time / (req_stats.num_generation_tokens - 1)
            if req_stats.num_generation_tokens - 1 > 0
            else 0
        )
```

**这十行就是本课最重要的一段代码**。它同时定义了四个区间与一个比值，而且注释里
三次出现 "Any preemptions ... are included"：抢占的时间被算进了区间，不做剔除。
这与设计文档一致（`docs/design/metrics.md:231-243`）：解码期被抢占用"已生成 token
可复用"来论证它影响 ITL/decode/inference，预填充期被抢占影响 TTFT/prefill。

**TPOT 只有一个正式口径**：`mean_time_per_output_token = decode_time / (n - 1)`，
即本片段的写法，也就是 `vllm:request_time_per_output_token_seconds` 观测到的那个数。
`docs/design/metrics.md:55` 与不少博客写 `(e2e - TTFT) / (n - 1)`，那是**等价形式**：
把 `e2e = 前端末刻 - arrival`、`TTFT = 前端首刻 - arrival` 相减，`arrival` 消掉，
剩下 `前端末刻 - 前端首刻`，数值上就是 `decode_time`。两种写法的差别只在采样时刻
（前端构建 `IterationStats` 的瞬间 vs engine core 打点的瞬间），量级是微秒，
但**报数时应当说明用的是哪一种**，因为排障时你可能在比对服务端直方图与
`vllm bench` 的 TPOT，而后者是客户端口径（见 §4.4）。

分母是 `num_generation_tokens - 1`，减掉的是预填充产出的那一个 token；
`num_generation_tokens <= 1` 时**记 0** 而不是除零或跳过。
这一点在 `docs/design/metrics.md:76-81` 有专门说明：Prometheus 里录 0，而
`vllm bench serve` 会把这类请求排除在 TPOT 统计之外，所以**两边的 TPOT 数字本来就会
不一样**，不是 bug。

### 3.4 发布：日志与 Prometheus

`LoggingStatLogger.log()`（`vllm/v1/metrics/loggers.py:284-330`）拼一行人类可读的摘要：

```python
        log_parts = [
            "Avg prompt throughput: %.1f tokens/s",
            "Avg generation throughput: %.1f tokens/s",
            "Running: %d reqs",
            "Waiting: %d reqs",
        ]
        # …
        log_parts.append("%s KV cache usage: %.1f%%")
        # …
        if not self.prefix_caching_metrics.empty:
            log_parts.append("Prefix cache hit rate: %.1f%%")
```

这段代码的写法本身是个提示：**每一段都是条件追加**。`Deferred:` 只在有延迟请求时
出现，`Preemptions:` 只在有抢占时出现，`Prefix cache hit rate:` 只在有样本时出现。
所以"日志里没有 Preemptions 这一项"等价于"这段时间没有抢占"，而不是"没实现"。

按上面的格式化串顺序拼出来，一行完整的日志长这样（数值是构造的）：

```text
INFO 11-30 21:14:07 [loggers.py:352] Engine 000: Avg prompt throughput: 4821.3 tokens/s, Avg generation throughput: 641.7 tokens/s, Running: 32 reqs, Waiting: 6 reqs, Finished: 118 reqs, Preemptions: 3, GPU KV cache usage: 87.4%, Prefix cache hit rate: 62.5%
```

读法：`Running` / `Waiting` 是**瞬时**量（gauge 语义）；`Avg ... throughput` 是
**过去一个间隔的均值**（间隔由 `VLLM_LOG_STATS_INTERVAL` 控制，见下文）；
`Finished` / `Preemptions` 是**本间隔增量**（不是累计值）。`GPU KV cache usage` 是
**百分数**，而 `/metrics` 上的 `vllm:kv_cache_usage_perc` 是 **0—1 的小数**——同一个量
两种量纲，是"日志和面板对不上"最常见的原因。

缺字段即结论：无 `Preemptions:` = 本间隔零抢占；无 `Prefix cache hit rate:` =
本间隔无缓存查询（`CachingMetrics.empty`）；无 `Deferred:` = 无被推迟的 waiting 请求。

调用频率不是设计文档说的 5 秒。`docs/design/metrics.md:298-299` 写 "every 5 seconds"，
而实际由 `envs.VLLM_LOG_STATS_INTERVAL` 控制，默认 **10.0** 秒
（`vllm/envs.py:48`、`vllm/v1/engine/llm_engine.py:488-495`）。读文档时要按代码为准。

Prometheus 侧是另一套对象。`PrometheusStatLogger.record()`（`loggers.py:1152-1215`）
把同一个 `SchedulerStats` 拆到不同 metric：

```python
        if scheduler_stats is not None:
            self.counter_num_preempted_reqs[engine_idx].inc(
                scheduler_stats.num_preempted_reqs
            )
            self.gauge_scheduler_running[engine_idx].set(
                scheduler_stats.num_running_reqs
            )
            # …
            self.gauge_kv_cache_usage[engine_idx].set(scheduler_stats.kv_cache_usage)

            self.counter_prefix_cache_queries[engine_idx].inc(
                scheduler_stats.prefix_cache_stats.queries
            )
            self.counter_prefix_cache_hits[engine_idx].inc(
                scheduler_stats.prefix_cache_stats.hits
            )
```

`counter` 用 `inc()`、`gauge` 用 `set()`，一一对应 2.1 的表格：
凡是"读并清零"的字段必须配 counter，凡是"绝对状态"的必须配 gauge。搞错的话，
要么计数不涨，要么形成锯齿。

延迟直方图的观测分两处：迭代级的 `time_to_first_tokens_iter` /
`inter_token_latencies_iter` 在 `loggers.py:1298-1301` 观测；请求级的
`finished_requests` 在 `loggers.py:1303-1340` 观测七个直方图
（e2e / queue / prefill / inference / decode / prefill_kv_computed /
request_time_per_output_token）。这个"迭代级 + 请求级"的双轨结构是理解
TTFT 与 TPOT 语义差异的关键：**TTFT 是迭代级样本（每次预填充完成一个），
TPOT 是请求级样本（每个请求一个）**，两者的样本数与聚合权重都不同。

### 3.5 `/metrics` 与多进程注册表

`/metrics` 的挂载在 FastAPI 侧（`vllm/entrypoints/serve/instrumentator/metrics.py:56-80`）：
`Instrumentator(...).add().instrument(app).expose(app, ...)` 负责 HTTP 层指标，
然后 `Mount("/metrics", make_asgi_app(registry=registry))` 把 Prometheus 的 ASGI app
挂上去。`registry` 从 `get_prometheus_registry()` 取（`vllm/v1/metrics/prometheus.py:39-53`）：

```python
def get_prometheus_registry() -> CollectorRegistry:
    if os.getenv("PROMETHEUS_MULTIPROC_DIR") is not None:
        logger.debug("Using multiprocess registry for prometheus metrics")
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return registry

    return REGISTRY
```

先说清它解决什么问题。`prometheus_client` 的 counter / histogram 是**进程内**累加的
内存结构；一旦 DP>1 或多 API server，就有多份互不相通的内存计数。多进程模式让每个
进程把 mmap 计数文件写进 `PROMETHEUS_MULTIPROC_DIR`，抓取时 `MultiProcessCollector`
读出并**求和**成一份序列。所以"残留文件 = 上一轮的数字被再加一次"。

只有显式设置了 `PROMETHEUS_MULTIPROC_DIR` 才走多进程收集器。而 vLLM 自己会在这个
env 不存在时创建一个临时目录（`prometheus.py:17-36`），并警告用户：如果这个 env 是
用户自己设的，"This directory must be wiped between vLLM runs or you will find
inaccurate metrics"——残留的 `.db` 文件会让 `_count` / `_sum` 凭空变大。

## 四、实现细节与设计取舍

### 4.1 一次请求的时间切片与指标映射

```text
 时刻轴（示意，刻度不等距）
 arrival      QUEUED        SCHEDULED      首 token            末 token
    │           │              │              │                   │
    ├─ 前端 ────┤              │              │                   │
    │  HTTP/鉴权 │              │              │                   │
    │  tokenize  │              │              │                   │
    │           ├── queue ─────┤              │                   │
    │           │              ├── prefill ───┤                   │
    │           │              │              ├──── decode ───────┤
    │           │              │              │   （每个间隔一个 ITL 样本）
    │           │              │              │                   ├─ detokenize + SSE
    ▼           ▼              ▼              ▼                   ▼
    ├────────────────── TTFT ──────────────────┤                   │
    │           │              ├── prefill ────┤                   │
    │           │              ├──────── inference_time ───────────┤
    │           │              │              ├─── decode_time ─────┤
    ├─────────────────── e2e_request_latency ───────────────────────┤
```

三个起止点必须记准：

- `queue_time` = `SCHEDULED − QUEUED`。**起点是 `QUEUED`（不是 `arrival`），
  终点是 `SCHEDULED`**，两端都在 engine core 的单调钟里，**不含** HTTP 与 tokenize。
- `TTFT` 与 `e2e_request_latency` 的起点是 `arrival_time`（前端墙钟），**含**前端。
- 因此 `TTFT ≥ queue_time + prefill_time`，差额正好是前端开销（见下面的算例：30ms）。
  若不成立，说明出现了跨进程时钟混用——那是 bug，不是配置问题。

### 4.1.1 一组自洽的算例

把 `stats.py:622-644` 的六条公式代进去。设 `arrival_time = 0 ms`；engine core 单调钟上
`queued_ts = 30`、`scheduled_ts = 180`、`first_token_ts = 520`、`last_token_ts = 2520`；
输出 **101** 个 token（预填充 1 个，解码 100 个）。四个区间都在同一根毫秒轴上取值——
现实中 arrival 与 engine core 是两个时钟，数值对齐只为算例可读。

| 量 | 公式 | 代入 | 结果 |
|---|---|---|---|
| 前端开销 | `queued_ts − arrival` | 30 − 0 | 30 ms |
| `queue_time` | `scheduled_ts − queued_ts` | 180 − 30 | **150 ms** |
| `TTFT` | `first_token_latency = iteration_ts − arrival` | 520 − 0 | **520 ms** |
| `prefill_time` | `first_token_ts − scheduled_ts` | 520 − 180 | **340 ms** |
| `decode_time` | `last_token_ts − first_token_ts` | 2520 − 520 | **2000 ms** |
| `inference_time` | `last_token_ts − scheduled_ts` | 2520 − 180 | **2340 ms** |
| `e2e_latency` | `iteration_ts − arrival` | 2520 − 0 | **2520 ms** |
| `TPOT` | `decode_time / (101 − 1)` | 2000 / 100 | **20.0 ms** |
| `ITL`（均值） | `≈ decode_time / 100` | 2000 / 100 | **≈20.0 ms** |

三条交叉校验（应能独立复算，而不是背公式）：

1. `TTFT = 前端开销 + queue_time + prefill_time = 30 + 150 + 340 = 520` ✓
2. `inference_time = prefill_time + decode_time = 340 + 2000 = 2340` ✓
3. `e2e − inference_time = 2520 − 2340 = 180 = queue_time + 前端开销` ✓ ——这条同时
   说明了两者的真正区别：`e2e` 从前端收到请求算起，`inference_time` 从引擎开始算起。

量级直觉：**标准解码下 TPOT 与 ITL 几乎相等**（都是 20ms），因为每个输出只含一个
token；一旦开投机解码、一次输出多个 token，ITL 样本变少而 TPOT 被摊薄，两者分叉——
这就是 §4.4 那条"不可比"的算术来源。占比上，上例 `queue_time` 占 `TTFT` 的 29%、
`prefill_time` 占 65%；交互式服务（prompt 短、并发高）常常反过来，`queue_time` 吃掉
TTFT 一半以上。所以"TTFT 高"先看 `queue_time`，这是 §4.6 表的依据。

### 4.2 指标的采集点到日志 / Prometheus 的流向

```text
 Scheduler.record_event(QUEUED/SCHEDULED/PREEMPTED)
        │  collect_stats=true 才记
        ▼
 Scheduler.make_stats() ──► SchedulerStats ──┐
        │  (读并清零 num_preempted_reqs)      │
        ▼                                     │
 EngineCoreOutputs{outputs, scheduler_stats,  │
                   timestamp(单调钟)}          │
        │  ZMQ                               │
        ▼                                     ▼
 OutputProcessor → IterationStats ──► StatLoggerManager.record()
   update_from_output (TTFT/ITL)          │
   update_from_events  (4 个 ts)          ├─► LoggingStatLogger
   update_from_finished_request           │     → logger.info 一行摘要
     (queue/prefill/decode/inference)     │     (VLLM_LOG_STATS_INTERVAL=10s)
                                          └─► PrometheusStatLogger
                                                → counter.inc() / gauge.set()
                                                → histogram.observe()
                                                    │
                                          prometheus_client 注册表
                                                    │
                                            :8000/metrics  (ASGI Mount)
                                                    │
                                            Prometheus 抓取 → Grafana
```

一个必须知道的退化：`--api-server-count > 1` 时，**默认的日志统计会被关掉**。代码在
`loggers.py:1398-1403` 里直接警告：

> AsyncLLM created with api_server_count more than 1; disabling stats logging to avoid
> incomplete stats.

原因在 `vllm/config/observability.py` 对 `enable_logging_iteration_details` 的说明里：
多个 API server 时，每个 engine core 的每一步统计只发给**其中一个** API server，
所以任何单个 server 的 stat logger 只看到一部分迭代。Prometheus 侧不受影响
（多进程注册表跨进程汇总），但**日志会缺**。排查时看到"日志里吞吐比实际低一半"，
先查 `--api-server-count`。

还有一个更隐蔽的丢数据：`num_preempted_reqs` 是读并清零的计数器，如果某一步的
`EngineCoreOutputs` 在 ZMQ 上丢了（例如客户端超时后引擎继续发、而前端已不再读），
那一步的抢占计数就永久丢失。这不是指标系统的 bug，而是"增量计数器 + 不可靠通道"
的固有代价；换成"绝对累计值"就要求 engine core 维护永不重置的计数器，两者各有代价。

### 4.3 指标语义对照表

| 指标（Prometheus 名，`vllm:` 前缀） | 类型 | 定义式 | 采集点 |
|---|---|---|---|
| `num_requests_running` | Gauge | 当前 running 队列长度 | `loggers.py:542`，取 `SchedulerStats.num_running_reqs` |
| `num_requests_waiting` | Gauge | waiting + deferred | `loggers.py:552`，`num_waiting_reqs + num_skipped_waiting_reqs` |
| `num_requests_waiting_by_reason` | Gauge | 按 `capacity` / `deferred` 拆 | `loggers.py:562` |
| `kv_cache_usage_perc` | Gauge | 已用块 / 总块，0—1 | `loggers.py:634`，`kv_cache_manager.usage` |
| `num_preemptions` | Counter | 累计抢占次数 | `loggers.py:753`，每次 `inc(num_preempted_reqs)` |
| `prefix_cache_queries` | Counter | 累计查询 token 数 | `loggers.py:676` |
| `prefix_cache_hits` | Counter | 累计命中 token 数 | `loggers.py:687` |
| `external_prefix_cache_queries` | Counter | 连接器/离载层的查询 token 数 | `loggers.py:700` |
| `prompt_tokens` / `generation_tokens` | Counter | 累计 token 数 | `loggers.py:762` / `:813` |
| `request_success` | Counter | 按 `finished_reason` 分组 | `loggers.py:823` |
| `time_to_first_token_seconds` | Histogram | 每请求一个 TTFT 样本 | 定义 `:945`，观测 `:1298-1299` |
| `inter_token_latency_seconds` | Histogram | 每次流式输出的间隔样本 | 定义 `:955`，观测 `:1300-1301` |
| `request_time_per_output_token_seconds` | Histogram | 每请求一个 TPOT 样本 | 定义 `:965`，观测 `:1338-1340` |
| `e2e_request_latency_seconds` | Histogram | 每请求一个端到端样本 | 定义 `:975`，观测 `:1307-1309` |
| `request_queue_time_seconds` | Histogram | 每请求一个排队样本 | 定义 `:985`，观测 `:1310-1312` |
| `request_prefill_time_seconds` | Histogram | 每请求一个预填充样本 | 定义 `:1005`，观测 `:1313-1315` |
| `request_inference_time_seconds` | Histogram | 每请求一个推理区间样本（`SCHEDULED`→末 token） | 定义 `:995`，观测 `:1316-1318` |
| `request_decode_time_seconds` | Histogram | 每请求一个解码样本 | 定义 `:1015`，观测 `:1319-1321` |
| `request_num_preemptions` | Histogram | 每请求被抢占次数分布 | 定义 `:1025`，观测 `:1322-1324` |
| `request_prefill_kv_computed_tokens` | Histogram | 每请求**实际重算**的 prompt token 数（**单位是 token，不是秒**） | 定义 `:1035`，观测 `:1329-1331` |

表中"定义"与"观测"分两列是刻意的：`PrometheusStatLogger.__init__` 里定义了三十多个
metric 对象（`loggers.py:496-1140`），而 `record()` 才决定哪些真的被写。定义一个
metric 不等于它一定有数据——比如 `kv_block_lifetime_seconds` 只在
`--kv-cache-metrics` 打开时才有样本。

分桶边界来自 `vllm/v1/metrics/buckets.py`，每个直方图家族一份：`request_latency`
从 0.3s 到 7680s（`buckets.py:30-53`，注释写明"Sub-second scheduling delays through
multi-hour batch requests"），`time_to_first_token` 从 1ms 起。想改就用
`--custom-histogram-buckets '{"request_latency": [...]}'`，代价是"every extra bucket
adds one time series per metric and label set"（`vllm/config/observability.py:87-95`）。

### 4.4 基准：`vllm bench` 的三条路

`vllm bench` 下面有 `serve` / `latency` / `throughput` / `sweep` / `startup` /
`mm_processor` / `forward` 七个子命令（`vllm/entrypoints/cli/benchmark/main.py:42-49`）。
`benchmarks/benchmark_serving.py` 这类老脚本已经变成一行提示，指向 `vllm bench serve`
（`benchmarks/benchmark_serving.py:1-17`），而且还有一条 Rust 旁路：
`VLLM_USE_RUST_BENCH=1` 会把 `vllm bench serve` 整个 `execv` 到 Rust 二进制
（`main.py:23-33`）。看到 Rust 实现的行为差异，先确认这个 env。

`vllm bench serve` 的关键参数只有几个（`vllm/benchmarks/serve.py`）：

| 参数 | 作用 | 默认 |
|---|---|---|
| `--request-rate` | 每秒请求数；`inf` 表示全部在第 0 秒发出 | `inf` |
| `--burstiness` | 到达间隔的 Gamma 分布形状；1 = 泊松，<1 更突发，>1 更均匀 | 1.0 |
| `--max-concurrency` | 同时在飞的最大请求数 | 未设 |
| `--num-prompts` / `--dataset-name` | 请求数与数据集（`random` / `sharegpt` / …） | 1000 / `random` |
| `--random-input-len` / `--random-output-len` | 合成长度分布的中心值 | 见 `--help` |
| `--percentile-metrics` / `--metric-percentiles` | 报哪些百分位 | `ttft,tpot,itl` / `99` |

`--request-rate` 与 `--burstiness` 是配对的（`serve.py:1821-1841`）：`burstiness == 1`
时用泊松（指数间隔），否则用 Gamma 分布，`inf` 则退化成常数间隔。这个细节决定了
两个"同样 QPS"的实验可以完全不同：泊松的尾部长，固定间隔几乎没有排队抖动。
**报结果时必须一起报 burstiness**，否则数字不可复现。

输出字段（`serve.py:1288-1305`）与含义：

```text
============ Serving Benchmark Result ============
Successful requests / Failed requests
Benchmark duration (s):        整轮压测墙钟
Total input tokens / Total generated tokens
Request throughput (req/s):    完成请求数 / duration
Output token throughput (tok/s):  生成 token 总数 / duration
Total token throughput (tok/s):   输入 + 输出 token 数 / duration
Peak concurrent requests:      观测到的最大并发
--------------- Time to First Token --------------
Mean/Median/P99 TTFT (ms)
----- Time per Output Token (excl. 1st token) ----
Mean/Median/P99 TPOT (ms)
--------------- Inter-token Latency ---------------
Mean/Median/P99 ITL (ms)
```

为什么不同 benchmark 的吞吐不能直接比，有四条独立原因：

1. **分母不同**。`Request throughput` 的分母是整轮 duration（含首尾空档），
   `Output token throughput` 的分母也是 duration 但分子只算输出 token。同一轮压测
   这两个数可以差好几倍。跨工具比"吞吐"时必须先对齐分子分母。
2. **缓存状态不同**。`docs/benchmarking/cli.md:185-192` 明确警告：对同一台服务器
   重复跑 `vllm bench serve` 会复用前缀缓存从而虚高。合成数据集在固定 `--seed`
   （默认 0）下可复现，但**同一轮内部**共享前缀也会产生命中。
3. **TTFT 的起点不同**。基准在**客户端**量（发出请求 → 收到首个流式块），包含网络与
   前端；服务端指标从引擎收到请求起算。两者之差是"前端/网络开销"，近似关系是
   `ttft ≈ server_queue_time + server_ttft + 前端与网络开销`（`docs/benchmarking/cli.md:283`）。
4. **TPOT 的样本不同**：服务端把 `num_generation_tokens <= 1` 的请求记 0，基准把它们
   排除（见 3.3），两者均值天然不等。

`vllm bench latency` 是另一类工具：固定 batch size、固定输入输出长度、跑
`--num-iters` 次，测单次迭代的端到端延迟（参数见 `vllm/benchmarks/latency.py:35-70`：
`--input-len` / `--output-len` / `--batch-size` / `--num-iters-warmup` / `--num-iters` /
`--profile`）。它回答"这个配置下一次 forward 要多久"，不回答"服务能扛多少 QPS"。
`vllm bench throughput` 回答"离线批处理能跑多快"，用的是 `LLM.generate` 而不是 HTTP。
三个工具的分母分别是"迭代"、"秒"、"整批"，这就是它们不可比的根本原因。

### 4.5 Profiling：从"数字不对"到"哪一行"

三条接入路径，都在 `vllm/profiler/wrapper.py` 里：

- `TorchProfilerWrapper`（`:228`）：torch profiler，trace 落盘到
  `profiler_config.torch_profiler_dir`。支持 `record_shapes` / `profile_memory` /
  `with_stack` / `with_flops`，以及 `wait` / `warmup` / `active` 迭代调度。
- `CudaProfilerWrapper`（`:682-698`）：只调 `torch.cuda.profiler.start()/stop()`，
  配合 `nsys profile` 用；它把 NVTX range 留给 `torch.cuda.nvtx.range`：
  `annotate_context_manager(name)` 直接返回 `torch.cuda.nvtx.range(name)`。
- `ProtonProfilerWrapper`（`:468`）：Triton Proton，只在 CUDA 平台上可选。

**重要澄清**：网上大量教程里的 `VLLM_TORCH_PROFILER_DIR` 环境变量在当前 commit 里
**已经不存在**（`grep -rn "VLLM_TORCH_PROFILER_DIR" .` 无命中）。现在要用
`--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/abs/path`
（`vllm/config/profiler.py:76-82`，注释明确要求绝对路径），`--enforce-eager` 时
worker 侧还会提示这一点（`vllm/v1/worker/gpu_worker.py:1599`）。运行时开关是 HTTP 端点
`POST /start_profile` / `POST /stop_profile`（`vllm/entrypoints/serve/profile/api_router.py:38-54`），
不是环境变量。

怎么区分 CPU bound 与 GPU bound？仓库里有一个直接为你准备好的一等公民：
`vllm/v1/worker/iteration_timing.py`。文件开头（`:1-14`）写清了它测什么：

> An iteration is timed between two CUDA events recorded on the output worker's
> stream: one before `execute_model`, one after `sample_tokens` returns. The
> interval covers the model forward pass, sampling and speculative drafting,
> including host submission gaps.

关键短语是 "including host submission gaps"：这是 **GPU 时间轴上的间隔**，
如果 CPU 提交跟不上，GPU 的事件间隔会变长，这一段也被计入。所以：

先解决"怎么让它出现"：**`--enable-logging-iteration-details`** 打开后，日志里才会有
`Engine 000: Iteration(1234): ... , iteration elapsed time: 12.34 ms, GPU KV cache
usage: ...`（`vllm/config/observability.py:100-115` 描述了它的副产物；格式串见
`loggers.py:205-225`）。不开这个开关，`iteration_records` 里就没有 `elapsed_ms`，
日志里那一行整个消失。

再解决"怎么估理论值"。没有它，`X ≈ 理论值` 这个判据对你是失效的。两个粗估式：

- **prefill / 大 batch**（算力受限）：`t ≈ 2 × 激活参数量 × 本步 token 数 / (峰值 FLOPS × 有效利用率)`。
  系数 2 来自乘加各算一次；利用率经验值 0.3—0.5。
- **decode / 小 batch**（带宽受限）：`t ≈ (权重量 + KV 字节) / HBM 带宽`。这就是
  batch=1 时 GPU 利用率很低却仍"满速"的原因——它卡在带宽上。

不想手算就用内置的：`--enable-mfu-metrics` 会让 `vllm/v1/metrics/perf.py` 按
attention / FFN 分别解析式估算 FLOPs 与访存并输出 MFU，**那就是"理论值"的现成来源**。

判读规则（日志里会出现 `iteration elapsed time: X ms`）：`X ≈ 单步理论 GPU 时间`
→ GPU bound（算力/带宽打满）；`X >> 理论值` 且开 `--enforce-eager` 后**更大** →
CPU bound（Python/调度/kernel launch）；`X >> 理论值` 但 eager 与 graph 差不多 →
同步点（`.item()` / allreduce / 采样回读）。三个对照实验：

1. **`--enforce-eager`**：`vllm/config/model.py:298-305` 说得很清楚，它同时关掉
   `torch.compile` 与 CUDA Graph，等价于 `-cc.mode=none -cc.cudagraph_mode=none`。
   如果 eager 与默认的差距很大，说明收益来自编译/图；如果两者一样慢，问题不在
   launch 开销。
2. **CUDA Graph 命中率**：`--observability-config.cudagraph-metrics`（字段
   `cudagraph_metrics`）打开后，`CUDAGraphLogging` 会输出
   `CUDAGraphStat{num_unpadded_tokens, num_padded_tokens, num_paddings, runtime_mode}`
   （`vllm/compilation/cuda_graph.py:32-37`）。`num_paddings` 高意味着 batch 形状
   经常对不上捕获尺寸，图被 padding 到更大的 size，白烧算力——这是"吞吐不达标但
   GPU 利用率看起来满"的典型原因。
3. **抢占与 KV 不足**：`kv_cache_usage_perc` 长期贴 1.0 + `num_preemptions` 单调上升
   = KV 不够。处置顺序是"先降 `--max-num-seqs`，再看 `--max-model-len` 是否设得过大，
   最后才考虑换卡"——因为降并发不损失正确性，而 KV 不足导致的抢占会**重算**，
   直接表现为 TPOT 抖动。

### 4.6 病症 → 证据 → 处置

| 病症 | 证据（看哪个指标/日志） | 处置 |
|---|---|---|
| 吞吐低 | `generation_tokens` 速率平；`iteration elapsed time` 大；`num_running_reqs` 远小于 `--max-num-seqs` | 先看是不是 CPU bound（开 eager 对比）；再查 `num_paddings` 是否高；最后查是否被 `max_num_batched_tokens` 卡住 |
| TTFT 高 | `time_to_first_token_seconds` p99 高，但 `request_queue_time_seconds` 也高 | 排队时间主导 → 加副本/降并发；若 queue 低而 prefill 高 → 看 prefill 的 chunk 大小与输入长度分布 |
| TPOT 抖动 | `inter_token_latency_seconds` 方差大；`num_preemptions` 在涨 | KV 不足触发抢占重算。降 `--max-num-seqs` 或提高 `gpu_memory_utilization`；确认前缀缓存命中率没掉 |
| 显存不足（启动失败） | 启动日志里 `determine_available_memory` 之后的块数偏小 | 降 `--max-model-len`、降 `--gpu-memory-utilization` 的对手（`--kv-cache-memory`）、关掉不必要的 CUDA Graph 尺寸 |
| 频繁抢占 | `request_num_preemptions` 直方图右移；`num_requests_waiting` 持续高 | 见 TPOT 抖动。注意 `num_preemptions` 是累计 counter，要看**斜率**不是绝对值 |
| cache 命中率低 | `prefix_cache_queries` 涨但 `prefix_cache_hits` 不涨；日志里 `Prefix cache hit rate` 低 | 确认请求确实有公共前缀；确认 `block_size` 与哈希粒度；多租户场景注意 `cache_salt` 会隔离缓存 |
| CPU 占用高 | 进程 CPU 打满而 GPU 利用率低；`iteration elapsed time` 大于理论值 | 开 `torch.compile` / CUDA Graph；减少 `--max-num-seqs` 带来的 Python 循环；查是否被 profiler 或调试日志拖慢 |

用法：先在第一列找到病症，再用第二列确认证据，最后才执行第三列。跳过第二步直接
改配置，会让你同时改动多个变量，最后什么也学不到。

### 4.7 性能测试与 CI 的真实形态

这一节必须以仓库现状为准，因为网上关于"vLLM 有 nightly perf CI"的说法容易误导。

- **`tests/benchmarks/` 测的是基准工具本身，不是性能**。目录里是
  `test_serve_cli.py` / `test_latency_cli.py` / `test_throughput_cli.py` /
  `test_random_dataset.py` 这类 CLI 与数据集单测，保证"参数能解析、数据集能构造、
  计时逻辑正确"，没有任何吞吐断言。
- **性能套件在 `.buildkite/performance-benchmarks/`，当前需要手工触发**。
  README 第一段就写 "The benchmark needs to be triggered manually"，命令是
  `bash .buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh`。
  测试矩阵是 JSON，放在 `.buildkite/performance-benchmarks/tests/` 下：`latency-tests.json` /
  `serving-tests.json` / `throughput-tests.json`，另有 CPU / HPU / arm64 / nightly 变体。
  每个 case 是一段 `parameters`，
  `run-performance-benchmarks.sh` 会把下划线换成短横再喂给 `vllm bench`。
- **回归判定靠 `scripts/compare-json-results.py`**：把两次运行的 JSON 读进 pandas，
  按 `Model / Dataset Name / Input Len / Output Len / qps` 对齐后画对比图——是**人看的
  对比**，不是自动 pass/fail 门禁。
- **持续数据在外部**：README 提到 perf.vllm.ai（托管在 PyTorch CI HUD）上有连续曲线。
  仓库里只有跑测的脚本与矩阵。

结论：这个 commit 上**没有**基于性能阈值的自动回归拦截。性能退化靠人工跑套件 +
对比图发现。这一点在评估"为什么某个 PR 合并后变慢了"时很重要——它不会被 CI 挡住。

## 五、边界与常见陷阱

**多 API server 丢日志**。见 4.2。`--api-server-count > 1` 时默认日志统计被关闭，
只有 Prometheus 完整。

**`--disable-log-stats` 会连带关掉指标**。开关链是
`disable_log_stats → log_stats=False → collect_stats=False → Scheduler.make_stats()
返回 None`。所以它不只是"不打印日志"，而是**整个统计通路不工作**，`/metrics` 上
那些 gauge 会停在最后一次的值。想保留指标只压日志噪音，应该调
`VLLM_LOG_STATS_INTERVAL` 而不是关统计。

**直方图的桶是可配置但不可事后修正的**。默认桶边界（`buckets.py`）覆盖 0.3s—7680s。
如果你的 SLO 是 p99 < 80ms，而 `time_to_first_token` 的前几个桶是
0.001/0.005/0.01/0.02/0.04/0.06/0.08/0.1，那正好够用；但如果 SLO 是 p99 < 3ms，
0.001→0.005 之间的分辨率就不够了，只能靠 `--custom-histogram-buckets` 提前改。

**指标名与文档名不一致**。`docs/design/metrics.md:30` 写 `vllm:prompt_tokens_total`，
源码注册的是 `vllm:prompt_tokens`（`loggers.py:762`）——`prometheus_client` 会给
counter 自动加 `_total`（`docs/design/metrics.md:633-638`）。所以 `/metrics` 里看到
`_total`，代码里 grep 不到。真实输出长这样（摘自 `docs/design/metrics.md:339-363`）：

```text
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="meta-llama/Llama-3.1-8B-Instruct"} 8.0
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="meta-llama/Llama-3.1-8B-Instruct"} 27453.0
vllm:time_to_first_token_seconds_bucket{le="0.08",model_name="…"} 138.0
vllm:time_to_first_token_seconds_count{model_name="…"} 140.0
```

三处细节：gauge 不带 `_total`；counter 注册名不带、输出带；直方图一定展开成
`_bucket{le="…"}` / `_count` / `_sum` 三条序列，**`le` 是上界且包含等号**
（`le="0.08"` 的 138 表示 138 个请求 TTFT ≤ 80ms）。`rate()` 不能直接套在直方图上，
要套 `_count` / `_sum`（回见 §2.3 的 PromQL 说明）。

**`arrival_time` 是墙钟**。跨进程比较单调钟会得到负数或天文数字。如果看到
`queued_time` 为负，第一嫌疑是时钟域混用，不是 NTP 跳变。

**`num_preemptions` 的斜率才是信号**。它是累计 counter，绝对值取决于实例活了多久。
排查时用 `rate(vllm:num_preemptions[5m])`。

**`--num-prompts` / `--max-concurrency` / `--request-rate` 三者同设时**，并发上限先
到就先卡住，`--request-rate` 只影响到达时间。结果是"你以为在测 QPS、其实在测并发"。

**profiler 会改变被测对象**。`record_shapes` / `with_stack` / `profile_memory` 都有
可观开销，`--collect-detailed-traces` 文档明确标注"may have a performance impact"。
剖析数据只能用来看**相对**占比。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/metrics/stats.py` | 732 行 | 全部统计对象与区间计算（本章第一手依据） |
| `vllm/v1/metrics/loggers.py` | 1467 行 | 日志与 Prometheus 两个发布器、`StatLoggerManager` |
| `vllm/v1/worker/iteration_timing.py` | 210 行 | CUDA event 打点的迭代计时 |
| `vllm/v1/core/sched/scheduler.py` | — | `make_stats()`、`record_event()`、`collect_stats` |
| `vllm/profiler/wrapper.py` | ~800 行 | torch / CUDA / Proton 三种 profiler 包装 |
| `.buildkite/performance-benchmarks/README.md` | ~80 行 | 性能套件怎么触发、有哪些环境变量 |
| `docs/design/metrics.md` | 718 行 | 指标语义的第一手材料 |

## 常见误读

**误读 1：TTFT 是"GPU 产出第一个 token 的时刻"。** 它是
`iteration_timestamp - arrival_time`，终点是**前端处理这批输出**的时刻，里面包含
IPC 往返与前端排队；起点是前端开始 tokenize。所以 TTFT 天然大于一次 forward。

**误读 2：ITL 和 TPOT 是同一个东西。** 标准解码下两者数值接近，但语义不同：ITL 是
**每次流式输出**一个样本（投机解码时一次输出可能含多个 token，只记一个样本）；
TPOT 是**每请求**一个样本，用 `decode_time / (num_generation_tokens - 1)` 摊平。
`docs/design/metrics.md:69-81` 专门用一段解释为什么这两个数会不一致。

**误读 3：`--disable-log-stats` 只是少打印几行日志。** 它把 `collect_stats` 关掉，
`make_stats()` 直接返回 `None`，`/metrics` 上的 gauge 与 counter 全部停更。

**误读 4：`vllm bench serve` 跑两遍取更好的那个。** 不行。第二遍会命中第一遍留下的
前缀缓存，吞吐虚高（`docs/benchmarking/cli.md:185-192`）。要么 `--seed` 换一个，
要么重启服务，要么用 `vllm bench sweep serve`（它在两次之间重置缓存）。

**误读 5：仓库里有性能回归 CI，变慢会被挡住。** 当前 commit 上性能套件要手工触发，
回归对比靠 `compare-json-results.py` 出图给人看，没有阈值门禁；`tests/benchmarks/`
只是基准工具的单元测试。

**误读 6：`VLLM_TORCH_PROFILER_DIR` 设了就能出 trace。** 这个环境变量已经不存在。
用 `--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=<绝对路径>`
加 `POST /start_profile`。

## 自测

**1.** 用 `RequestStateStats` 里的时间戳写出 `queue_time`、`prefill_time`、
`decode_time`、`inference_time` 四个式子；再说明 `inference_time` 为什么**不等于**
`e2e_latency`，并指出两个量的时钟域边界在哪里。

<details>
<summary>答案</summary>

`queue_time = scheduled_ts - queued_ts`；`prefill_time = first_token_ts - scheduled_ts`；
`decode_time = last_token_ts - first_token_ts`；
`inference_time = last_token_ts - scheduled_ts`。

`inference_time ≠ e2e_latency` 的原因有两层，都必须说到：

1. **起点不同**。`inference_time` 从 `scheduled_ts`（引擎开始为这个请求干活）算起；
   `e2e_latency` 从 `arrival_time`（前端开始 tokenize）算起。差额 =
   `queue_time + 前端开销`。用 §4.1.1 的算例验证：`2520 − 2340 = 180 = 150 + 30`。
2. **时钟域不同**。`inference_time` 两端都是 engine core 的单调钟；`e2e_latency` 两端
   都是前端墙钟（`iteration_timestamp = time.time()`，`stats.py:504`）。两个进程的
   单调钟没有共同原点，所以**不能用 `inference_time` 去减任何前端时刻**。

顺带能证出一个恒等式：`prefill_time + decode_time = (first − scheduled) +
(last − first) = last − scheduled = inference_time`。它严格成立，是上面四个式子的
直接推论，不是"陷阱"。
</details>

**2.** 一个请求只生成了 1 个 token。它在 `vllm:request_time_per_output_token_seconds`
里贡献什么样本？在 `vllm bench serve` 的 TPOT 统计里呢？为什么这会导致两边数字不同？

<details>
<summary>答案</summary>

服务端记 **0**（`stats.py:640-644`，分母为 0 时走 `else 0`）；基准**排除**这类请求
（`docs/design/metrics.md:76-81`）。所以直方图里多了一堆 0 样本，均值被拉低，
而基准的均值只统计有效请求。两边都"对"，只是定义与筛选不同。
</details>

**3.** 日志里 `Prefix cache hit rate` 突然从 60% 掉到 5%，但 `prefix_cache_queries`
的增速没变。列出两条可能原因和各自的验证方法。

<details>
<summary>答案</summary>

(1) 负载变了：请求之间不再共享前缀。验证：看 `request_prompt_tokens` 分布是否变化，
或对比输入的实际内容。(2) 缓存被反复重置：`reset_prefix_cache` 会把
`PrefixCacheStats.reset` 置真，`CachingMetrics.observe` 里 `if stats.reset: self.reset()`
（`stats.py:71-73`）直接清空滑动窗。验证：查日志里有没有 reset 记录、有没有
`kv_cache_usage_perc` 突然归零。此外 `cache_salt` 会让不同租户的缓存互相隔离，
也是第三候选。
</details>

**4.** `vllm:num_preemptions` 一直是 0，但用户抱怨 TPOT 抖动。先排除哪种可能，
接下来看什么？

<details>
<summary>答案</summary>

先排除"抢占"这个原因：counter 为 0，且日志里 `Preemptions:` 那一段**根本不会出现**
（`loggers.py:322-324` 是条件追加）。注意 counter 是累计值，还要看斜率
（`rate(vllm:num_preemptions[5m])`）——实例刚重启时绝对值必然很小。

接下来按"抖动是全局的还是局部的"分两路：

- **全局**（`inter_token_latency_seconds` 的 p99 高、TTFT 正常）：先看
  `--enable-logging-iteration-details` 的 `iteration elapsed time` 分布，判断是不是
  batch 形状频繁变化导致 CUDA Graph padding（看 `num_paddings`）；再查是不是有长
  prefill 请求混在 decode 步里抢带宽（`--enable-chunked-prefill` 的 chunk 大小）。
- **局部**（少数请求特别慢）：看 `request_num_preemptions` 直方图——它是**每请求**粒度，
  即使累计 counter 被清零过也能看出"有没有少数请求被抢"；再对那几条请求查
  `request_decode_time_seconds` 与 `request_time_per_output_token_seconds`。
</details>

**5.** 同一台机器上，`vllm bench serve --request-rate 8` 与
`--request-rate 8 --burstiness 100` 得到的 TTFT p99 差别很大。哪个更高，为什么？

<details>
<summary>答案</summary>

`--burstiness 100` 更均匀（Gamma 形状参数大 → 间隔方差小），`--burstiness 1`
是泊松（指数间隔，方差大）。均匀到达的 p99 更低：排队论的经典结论——同样的平均
到达率下，到达间隔方差越小，队列长度分布越窄。所以默认 `burstiness=1` 得到的
p99 会是两者中较高的那个。这也说明报 TTFT 时必须同时报 burstiness。
</details>

**6.** 你把 `--api-server-count` 从 1 改成 4 之后，日志里那行
`Avg generation throughput` **整段消失**，而 `/metrics` 上 `generation_tokens` 的速率
正常。解释这两件事为什么会同时发生。

<details>
<summary>答案</summary>

**日志消失是设计行为，不是故障。** `StatLoggerManager.__init__` 里，只有
`if enable_default_loggers and logger.isEnabledFor(logging.INFO)` 且
`client_count` **不大于 1** 才会把 `LoggingStatLogger` 加进工厂列表；`client_count > 1`
时走的是 `logger.warning("AsyncLLM created with api_server_count more than 1;
disabling stats logging to avoid incomplete stats.")` 这一支，**根本不 append**
（`loggers.py:1398-1410`）。所以不是"数字变小"，而是那一行日志不再存在。

**`/metrics` 正常也是设计行为。** 指标走的是 Prometheus 而不是日志：每个 API server
各自累加自己那份，`MultiProcessCollector` 在抓取时从 `PROMETHEUS_MULTIPROC_DIR` 读所有
进程的 mmap 文件**求和**（见 §3.5），所以速率是全局的。

两件事的共同原因是一句话：**每个 engine core 的迭代统计只发给其中一个 API server**
（`vllm/config/observability.py:114-116` 明说"任何单个 server 只收到一部分迭代"），
因此单进程日志必然不完整，于是被直接关掉；而 Prometheus 的聚合发生在抓取端，
天然跨进程。结论：多 API server 部署只能信 Prometheus。
</details>

**7.** 判断"CPU bound"还是"GPU bound"，除了看 GPU 利用率，仓库里有什么现成的、
更可靠的数据源？

<details>
<summary>答案</summary>

`--enable-logging-iteration-details` 打开后，`IterationTimer`
（`vllm/v1/worker/iteration_timing.py`）用两个 CUDA event 夹住
`execute_model` 与 `sample_tokens`，日志里输出 `iteration elapsed time: X ms`。
这段是 **GPU 时间轴上的间隔**，且明确包含 "host submission gaps"——CPU 提交跟不上时
GPU 事件间隔会被拉长，所以它同时反映两侧。配合 `--enforce-eager` 做 A/B，
以及 `--observability-config.cudagraph-metrics` 看 `num_paddings`，三者一起就能定性。
</details>

## 延伸阅读

- `docs/design/metrics.md`：指标语义的第一手材料。重点读
  "Interval Calculations"、"Metrics Collection"、"Prefix Cache metrics" 三节，
  以及末尾对"加指标的成本"的讨论——那是一份很少见的、作者自己反思设计取舍的文本。
- `docs/benchmarking/cli.md`：`vllm bench` 全量用法，第 200—290 行的
  "Understanding the Latency Metrics" 是本章 4.4 节的主要依据。
- `.buildkite/performance-benchmarks/`：性能矩阵 JSON 与对比脚本，读
  `performance-benchmarks-descriptions.md` 能知道官方到底在测哪些组合。
- `vllm/v1/worker/iteration_timing.py` 与 `vllm/compilation/cuda_graph.py`：
  定位 CPU/GPU bound 的两个直接抓手。
- `vllm/v1/metrics/perf.py`：MFU（Model FLOPs Utilization）的解析式估算，
  `--enable-mfu-metrics` 打开。它按组件（attention / FFN）分别估 FLOPs 与访存，
  是"算力到底用了多少"的唯一内置答案。
- 上一站：[第 19 章 分离式 P/D、KV 连接器与容错](../19-disaggregated-kv/README.md)
  产生的 `finished_sending`、租约过期、离载命中计数，最终都从本章的
  `StatLoggerManager.record()` 流出去。
