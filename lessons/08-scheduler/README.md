# 第 8 章：调度器与请求生命周期

第 7 章把 `EngineCore.step()` 拆成"调度 → 执行 → 输出处理"三段，每一段还是黑盒。本章打开第一段：`Scheduler.schedule()`。它只回答三个问题——**这一步让哪些请求跑**、**每个请求跑几个 token**、**KV 不够时牺牲谁**。三个答案拼起来，就是连续批处理（continuous batching）在 vLLM 里的具体形状。

值得单独用一章，是因为体量：`vllm/v1/core/sched/scheduler.py` 有 4118 行，`schedule()` 一个方法占 732-1857 共 1126 行，`update_from_output()` 占 2392-2865 共 474 行。这 1126 行里还塞满了为多模态编码器、KV connector、投机解码（speculative decoding）、流水线并行（pipeline parallel）准备的分支，不带骨架图直接读很容易在第三个 `if` 之后失去方向。

不读它的代价很具体：看到 p99 抖动分不清是排队还是抢占；看到 `vllm:num_preemptions` 上升说不出牺牲了谁；读到 `num_computed_tokens` 和日志里的 token 数对不上时，会误以为有 bug。

分工先说清：块的物理布局与前缀缓存哈希是第 9 章，本章只把 `KVCacheManager.allocate_slots()` 当接口用；一次 forward 里 `InputBatch` 怎么消费 `SchedulerOutput` 是第 12 章；stop string 判定在第 10 章。本章关心状态怎么在调度器里流动。源码锚点：`/home/zhaochen/learning/.vllm-src`，commit `607c592b`（2026-11-30，0.34.x 开发版）。

## 本课定位

### 你将学会

- 说清"token 预算调度"与"prefill 阶段 + decode 阶段"两种模型的差别，指出 `max_num_batched_tokens` 在 `schedule()` 里被拆成哪两个变量。
- 复述 `schedule()` 的骨架：先 running、再 waiting，以及两条路径上各自的闸门。
- 解释 `num_computed_tokens` / `num_tokens_with_spec` / `num_output_placeholders` / `num_in_flight_tokens` 的关系，以及谁在什么时候改它们。
- 说明 FCFS 与 PRIORITY 下抢占选谁、被抢占为什么是"重算"而不是"从 CPU 换回"。
- 逐个字段说明 `SchedulerOutput` 的用途、填充点与消费方。
- 走通 `update_from_output()`：谁判定 stop、KV 何时释放、`EngineCoreOutputs` 怎么发出。
- 说明 `AsyncScheduler` 的占位 token 让哪些计数短暂"超前"，以及哪些输出会被丢弃。

### 前置知识

- [第 7 章 EngineCore](../07-engine-core/README.md)：`step()` 的调用顺序，尤其 `schedule()` 与 `update_from_output()` 是成对出现的。
- 第 3 章端到端时序：`EngineCoreRequest` 如何变成 `Request` 对象；第 6 章：`Request` 构造时 `num_computed_tokens` 为 0、`max_tokens` 从哪来。
- PagedAttention 的基本概念（块、block table），细节由第 9 章补。

### 本章不深入

块池、前缀缓存哈希、`KVCacheCoordinator` 内部实现 → [第 9 章](../09-kv-cache/README.md)；`InputBatch` 如何把 `num_scheduled_tokens` 变成 query 长度、CUDA Graph 怎么选 → 第 12 章；stop string、增量反分词、`RequestOutput` 组装 → 第 10 章；投机解码的草稿生成与验证算法 → 第 16 章（本章只讲调度器为它预留了什么）；KV connector 传输协议 → 第 19 章（本章只讲它对调度顺序的影响）。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 调度步 | scheduling step | 一次 `schedule()` + 一次 forward + 一次 `update_from_output()` | `vllm/v1/engine/core.py:713-736` |
| token 预算 | token budget | 一个调度步最多能安排多少 token 参与计算 | `vllm/v1/core/sched/scheduler.py:757-761` |
| 已计算 token | computed tokens | 该请求已有 KV 落在块里的 token 数 | `vllm/v1/core/sched/scheduler.py:1931-1934` |
| 分块预填充 | chunked prefill | 长 prompt 被预算切成多步，逐步推进 | `vllm/v1/core/sched/scheduler.py:1403-1417` |
| 抢占 | preemption | 收回 running 请求的块，把它退回等待队列 | `vllm/v1/core/sched/scheduler.py:1872-1918` |
| 重算 | recompute | 被抢占请求重跑已生成的 token，而不是换出到 CPU | 同上，`num_computed_tokens = 0` |
| 占位 token | placeholder token | 异步调度下为未产出 token 预占的位置（值 `-1`） | `vllm/v1/core/sched/async_scheduler.py:18-56` |
| 准入 | admission | waiting 请求第一次进入 running 集合 | `vllm/v1/core/sched/scheduler.py:1625-1662` |
| 运行集合 | running | 已准入、本步可能被调度的请求列表（有序） | `vllm/v1/core/sched/scheduler.py:269` |
| 调度策略 | scheduling policy | FCFS 或 PRIORITY，决定取谁与抢占谁 | `vllm/v1/core/sched/request_queue.py:14-18` |

## 一、模块总览：它在系统里的位置

调度器跑在 EngineCore 进程内（`docs/design/arch_overview.md:79-83` 写明 engine core "runs the scheduler, manages KV cache"）。它**不**做四件事：不 tokenize、不碰 GPU、不解码文本、不决定块的物理布局。它维护一份账本：每个请求算到第几个 token、占着哪些块、下一步该谁动。调用关系是固定的四步循环：

```text
EngineCore.step()                                  vllm/v1/engine/core.py:713-736
   ├─ 1. scheduler.schedule(throttle_prefills) ──► SchedulerOutput
   │        ├─ kv_cache_manager.allocate_slots()    只当接口用（第 9 章）
   │        └─ 抢占 / 准入 / 记账
   ├─ 2. model_executor.execute_model(scheduler_output)    worker 侧（第 12 章）
   ├─ 3. scheduler.get_grammar_bitmask(scheduler_output)   结构化输出（第 17 章）
   └─ 4. scheduler.update_from_output(...) ──► dict[client_index, EngineCoreOutputs]
```

四个入口的契约写在 `vllm/v1/core/sched/interface.py`。其中 `schedule()` 的文档字符串把"返回值是什么"说得最直白：

`vllm/v1/core/sched/interface.py:61-67`

```python
        Essentially, the scheduler produces a dictionary of {req_id: num_tokens}
        that specifies how many tokens to process for each request in this
        scheduling step. For example, num_tokens can be as large as the number
        of prompt tokens for new requests, or it can be 1 for the requests that
        are auto-regressively generating new tokens one by one. Otherwise, it
        can be somewhere in between in case of chunked prefills, prefix caching,
        speculative decoding, etc.
```

注意措辞：**一个 `{req_id: num_tokens}` 字典**。调度器不输出"prefill 批"或"decode 批"，它输出每个请求各跑多少 token 的映射。V1 调度器的设计都从这条约定长出来。

### 1.1 为什么没有独立的 prefill / decode 阶段

官方设计文档在 Scheduler 一节给了结论：

`docs/design/arch_overview.md:140-145`

```text
The scheduler is **token-budget-based**: each step, it fills a budget of
`max_num_batched_tokens` across both running and waiting requests. There are no
separate prefill and decode phases. Each request tracks how many of its tokens
have been computed, and the scheduler assigns it tokens to close the gap. This
single loop handles chunked prefill, prefix caching and speculative decoding.
```

源码在 `schedule()` 开头用注释复述同一个模型：

`vllm/v1/core/sched/scheduler.py:734-743`

```python
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.
```

在此之前需要三个关于 KV cache 的事实（本章只用这三个，其余交给 [第 9 章](../09-kv-cache/README.md)）：

- **块（block）**：KV cache 的最小分配单位，一块装 `block_size` 个 token 的 KV（`block_size` 默认由平台决定，下文按 16 举例）。
- **块表（block table）**：每个请求一张"逻辑块号 → 物理块号"的数组；请求只看到自己从 0 开始的逻辑块，物理块由块池统一派发。
- **块池（block pool）**：全部空闲物理块的集合。`allocate_slots()` 从池里取块，请求结束或被抢占时把块还回池里。

由此有一条在本章反复用到的推论：**前缀缓存命中以块为单位，所以命中的 token 数一定是 `block_size` 的整数倍**（并且最后一个 token 必须重算，见第 9 章 §3.3）。这句就是下面第 2 条的"n"为什么总是 16 的倍数。

推出两个直接后果：

1. **chunked prefill 不是一条分支，而是"预算不够"的自然结果**。新请求的待补差额是 `num_tokens - num_computed_tokens`，可能几千；它只会被分到 `request_token_budget = min(token_budget, input_budget - draft_slots)`（`vllm/v1/core/sched/scheduler.py:1366-1417`）。被截断后本步先算前一段，`_update_after_schedule()` 推进 `num_computed_tokens`（1920-1940），下一步继续补。`Request.is_prefill_chunk` 是**事后**算出来的描述性布尔值，不是调度器的输入。
2. **前缀缓存命中直接改变差额**：命中 n 个 token 就等于 `num_computed_tokens` 从 n 起步（1168-1271），本步只需补剩下的。

## 二、关键数据结构

### 2.1 `Request` 上的计数器

调度器的所有判断都建立在这几个整数上（`vllm/v1/request.py`，定义分散，按语义列出）：

| 字段 | 含义 | 谁写 | 不变量 |
|---|---|---|---|
| `num_tokens` | prompt + 已生成 token 总数（不含草稿） | `append_output_token_ids()` | 单调不减（流式续轮/截断除外） |
| `num_tokens_with_spec` | 上式 + `len(spec_token_ids)` | 派生属性（341-343） | — |
| `num_computed_tokens` | 已有 KV 的 token 数 | `_update_after_schedule()` 加、`update_from_output()` 减、`_preempt_request()` 归零 | `0 ≤ · ≤ num_tokens + placeholders` |
| `num_output_placeholders` | 异步下已"预订"但未落地的输出 token 数 | `AsyncScheduler._update_after_schedule()` 加、`_update_request_with_output()` 减 | 只有异步调度时非零；包含在 `num_computed_tokens` 里 |
| `num_in_flight_tokens` | 已计入 `num_computed_tokens`、但对应输出还没处理 | 同上 | 异步/PP 下可以大于 0 |
| `num_output_placeholder_steps` | 有几个在飞步为它加了占位 | 同上 | 用于估算"至少还会产出几个 token" |

把它看成一个请求的四个数（异步调度、投机 K=2、prompt 100、已生成 3、草稿 2、上一个在飞步还会追加 1 个 token）：

| 量 | 值 | 怎么来的 |
|---|---|---|
| `num_tokens` | 103 | 100 prompt + 3 已生成 |
| `num_tokens_with_spec` | 105 | 103 + 2 个草稿 |
| `num_computed_tokens` | 102 | 乐观值：比真正算完的多 1，因为上一个在飞步的 token 已记账 |
| `num_output_placeholders` | 1 | 在飞步将追加 1 个输出 token 的位置 |
| `num_in_flight_tokens` | 1 | 这 1 个 token 的输出还没处理 |

于是本步的待补差额是 `105 + 1 − 102 = 4`：其中 3 个是"已知但还没算"的位置（`with_spec − computed`），1 个是在飞步即将追加的位置。`schedule()` 先记账、后执行，`update_from_output()` 再用真实结果修正（被拒草稿要减回去，2517-2527）——所以 `num_computed_tokens` 会"跑得比 GPU 快"。

### 2.2 五个队列/集合

`Scheduler.__init__` 建的队列不止 `waiting` 一个（`vllm/v1/core/sched/scheduler.py:257-269`）：

| 结构 | 类型 | 放什么 |
|---|---|---|
| `self.waiting` | `RequestQueue` | 普通等待请求，按策略排序 |
| `self.kv_holding_waiting` | `RequestQueue` | **已持有 KV 块**的等待者（被抢占的、流式续轮的、远程 KV 已到的） |
| `self.async_kv_waiting` | `RequestQueue` | 可能触发异步 KV 加载的请求（有 connector 且配置了加载上限时） |
| `self.deferred_waiting` | `set[Request]` | 本轮被跳过请求的**记账集合**，不是队列 |
| `self.running` | `list[Request]` | 已准入的请求，**按到达顺序**排列 |

`kv_holding_waiting` 必须先于 `waiting` 扫描，源码给了理由（259-261）：持有块却排在队尾，会被后面那些"分配失败就停扫描"的新请求堵死。

这张图只画**容器**（请求在这些容器之间搬），状态机单独放在 §5.1（图 2a），两张图不要混读：

```text
（图 2b：五个容器与请求的移动方向。方框是容器，箭头是一次显式调用）

  add_request()                    schedule() 的 waiting 循环
   ──────────►  waiting  ─────────────────────────────────┐
                  ▲ │                                    │ 准入成功
       prepend_    │ │ pop_request()（队首失败则 break）   ▼
       request()   │ └──────────────────────────────►  running（list）
                  │                                      │
                  │                                      │ 要新块但池空
                  │    _preempt_request()：释放块、       │
                  └──── 计数归零、插回队首 ◄──────────────┘

  另两个同构队列（扫描优先级高于 waiting，因为它们的成员已持有 KV）：
   kv_holding_waiting  ← 被抢占者 / 流式续轮 / 远程 KV 已到
   async_kv_waiting    ← 可异步加载 KV 者（有 connector 且配了加载上限）

  deferred_waiting（set，不是队列）：本轮被跳过的请求在这里记账，
  用于统计与 throttle 判断；请求本身会被插回它原来的队列。
```

### 2.3 `SchedulerOutput`：调度器唯一的输出

字段定义在 `vllm/v1/core/sched/output.py`。设计原则写在注释里：新请求的完整数据每个 worker 只收一次并缓存，之后每步只发增量——所以有 `scheduled_new_reqs` 与 `scheduled_cached_reqs` 两个字段。

`vllm/v1/core/sched/output.py:244-268`

```python
@dataclass
class SchedulerOutput:
    # list of the requests that are scheduled for the first time.
    # We cache the request's data in each worker process, so that we don't
    # need to re-send it every scheduling step.
    scheduled_new_reqs: list[NewRequestData]
    # list of the requests that have been scheduled before.
    # Since the request's data is already cached in the worker processes,
    # we only send the diff to minimize the communication cost.
    scheduled_cached_reqs: CachedRequestData

    # req_id -> num_scheduled_tokens
    # Number of tokens scheduled for each request.
    num_scheduled_tokens: dict[str, int]
    # Total number of tokens scheduled for all requests.
    # Equal to sum(num_scheduled_tokens.values())
    total_num_scheduled_tokens: int
    # req_id -> spec_token_ids
    # If a request does not have any spec decode tokens, it will not be
    # included in the dictionary.
    scheduled_spec_decode_tokens: dict[str, list[int]]
    # req_id -> encoder input indices that need processing.
    # E.g., if a request has [0, 1], it could mean the vision encoder needs
    # to process that the request's 0-th and 1-th images in the current step.
    scheduled_encoder_inputs: dict[str, list[int]]
```

完整字段表（"谁填"指 `schedule()` 或其子调用）：

| 字段 | 谁填 / 谁读 | 说明 |
|---|---|---|
| `scheduled_new_reqs` | 填：1642 行 append，1716-1724 打包；读：`model_runner.add_requests()`（`vllm/v1/worker/gpu/model_runner.py:1315-1317`） | 首次调度**与重抢占后恢复**都走这里 |
| `scheduled_cached_reqs` | 填：`_make_cached_request_data()`（2029-2081）；读：worker 更新 block table 与 query 长度 | 只带增量：`new_block_ids`、`num_computed_tokens`、`num_output_tokens` |
| `num_scheduled_tokens` | 填：running 循环 1019、waiting 循环 1649；读：worker 切 query 行、`update_from_output()` 遍历（2465） | 主索引：**只有出现在这里的请求本步才跑** |
| `total_num_scheduled_tokens` | 填：1702 求和；读：`EngineCore.step()` 判断是否真执行（`vllm/v1/engine/core.py:721-723`）、worker 分配缓冲 | 空步等于 0 |
| `scheduled_spec_decode_tokens` | 填：1027-1043，异步补齐时填 `[-1] * num_spec_tokens`（1658-1662）；读：drafter 与 `update_from_output()`（2498-2518） | `-1` 表示"位置留好，token 待 GPU 填" |
| `scheduled_encoder_inputs` | 填：1046-1049、1672-1675；读：多模态编码器路径 | `req_id -> 输入下标列表` |
| `finished_req_ids` | 填：取 `self.finished_req_ids`（1804，由 `_free_request()` 填充、`_update_after_schedule()` 清空）；读：worker 释放缓存状态 | 含义是"上一步到现在之间结束的" |
| `preempted_req_ids` | 填：取 `reset_preempted_req_ids`（1799）；读：注释标注"Only used for v2 model runner"（`vllm/v1/core/sched/output.py:288-290`） | 新版 runner 用它丢弃被抢占请求的行 |
| `free_encoder_mm_hashes` | 填：1805；读：`model_runner.free_states()`（`vllm/v1/worker/gpu/model_runner.py:1302-1306`） | 编码器缓存回收 |
| `encoder_input_updates` | 填：`_get_encoder_input_updates()`（1808）；读：多模态输入缓存 | `None` 表示这份输入用完了 |
| `iteration_details` | 填：仅在开统计/剖析时构造（749-754、1735-1751）；读：EngineCore 转 `SchedulerIterationDetails` | 计数 prefill/decode 请求与 token |
| `has_structured_output_requests` 等三个标志 | 填：`_update_after_schedule()`（1941-1943）与异步调度器（57-62）；读：`get_grammar_bitmask()` | 结构化输出，第 17 章 |
| `kv_connector_metadata` | 填：构造后由 connector 生成（`vllm/v1/core/sched/scheduler.py:1819-1825`）；读：worker 侧 connector | 装载/保存远端 KV 的指令，第 19 章 |
| `new_block_ids_to_zero` | 填：`_get_new_block_ids_to_zero()`（1864-1870）；读：worker 零化新块 | 防止残留数据污染 attention |
| `kv_connector_block_state` | 填：1767-1771；**不发 worker**：1842 行在返回前置 `None` | 只在调度器与 connector 之间用 |
| `num_spec_tokens_to_schedule` / `skip_drafts` | 填：1784-1789、1816（由 `_drafts_unused()` 汇总）；读：drafter | 动态投机解码的 K；`skip_drafts` 为真时 drafter 可整步跳过 |
| `kv_cache_block_copies` / `has_sync_kv_loads` | 填：1773-1782、780；读：worker | CoW 拷贝与同步远端加载 |

必须点出一个坑：**本 commit 没有 `scheduled_resumed_reqs` 字段**。被抢占后恢复的请求由 waiting 循环重新走一遍准入，注释明确写了"像新请求一样整份重发"：

`vllm/v1/core/sched/scheduler.py:1635-1642`

```python
                # A resumed request is re-sent in full, like a new one: its
                # blocks were freed and its worker state dropped at preemption.
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    raise RuntimeError(f"Invalid request status: {request.status}")
                scheduled_new_reqs.append(request)
```

### 2.4 `NewRequestData` 与 `CachedRequestData`

`NewRequestData`（`vllm/v1/core/sched/output.py:42-57`）带"worker 第一次见这个请求所需的全部信息"：`prompt_token_ids`、`mm_features`、`sampling_params`、`block_ids`（按 KV cache group 分组）、`num_computed_tokens`、`prefill_token_ids`（prompt + 恢复时已生成的 token）。

`CachedRequestData`（同文件 140-149）是并行数组：`req_ids` / `new_token_ids` / `new_block_ids` / `num_computed_tokens` / `num_output_tokens`。用并行数组而非对象列表，是为了每步少建对象——注释里 "can be up to 1K or more"（`vllm/v1/core/sched/scheduler.py:2454-2456`）说的是同一件事：这条路径每步都跑。

## 三、主流程逐步拆解

`schedule()` 很长，但控制流只有四个阶段。先用一个能算出数的例子走一遍，再把例子抽象成骨架（图 1，**示意**，省略编码器、connector、流式输入等分支）。

### 先看一个能算的例子：2048 的预算怎么被三个请求分掉

假设一份**最小配置**（默认值就有这些数）：`block_size=16`、`max_num_batched_tokens=2048`
（`vllm/config/scheduler.py:40` 的 `DEFAULT_MAX_NUM_BATCHED_TOKENS`）、
`max_num_scheduled_tokens` 未配置所以也等于 2048（`vllm/v1/core/sched/scheduler.py:157-161`）、
无投机解码（`draft_slots=0`）、无 PP、FCFS、`long_prefill_token_threshold=0`
（`vllm/config/scheduler.py:104` 的默认值，即不限制单个长 prompt）。为了让块先成为瓶颈，
把块池压到 **40 块 = 640 token**（真实部署是几千块，见第 9 章 §3.1）。

三个请求，第 1 步开始时的账本：

| 请求 | 状态 | `num_tokens` | `num_computed_tokens` | 待补差额 | 已占块 |
|---|---|---|---|---|---|
| A | running，decode | 225 | 224 | 1 | 14（224 = 14×16，正好满块） |
| B | 新到，prompt 320 | 320 | 0 | 320 | 0（要 20 块） |
| C | 新到，prompt 160 | 160 | 0 | 160 | 0（要 10 块） |

40 块里 A 占 14，剩 26。逐步演出（每行的数字都能从上表与 `schedule()` 的三条规则推出来：
`need = with_spec + placeholders − computed`、`need ≤ min(token_budget, input_budget − draft_slots)`、
`allocate_slots(need) is None` 时的动作）：

| 步 | A（decode） | B（prompt 320） | C（prompt 160） | 空闲块 | 本步实质 |
|---|---|---|---|---|---|
| 1 | need=1，224 已满 14 块 → 占第 15 块 | need=min(320, 2047)=320 → 20 块，成功 | need=160 → 要 10 块，只剩 5 → 失败，留在队列 | 5 | running 拿到 1+320=321 token；预算还剩 1727，但 C 卡在块上 |
| 2 | need=1，落在第 15 块的空槽（224..239）里 | 采样出新 token → need=1，320 已满 20 块 → 占第 21 块 | 仍失败（要 10 块，剩 4） | 4 | A 不吃新块、B 吃 1 块：**跨块边界才要块** |
| 3–16 | 每步 1，扫 226..239 | 每步 1，扫 321..334 | 仍失败 | 4 | 这 14 步一次 `allocate_slots` 都只是"原地加 slot" |
| 17 | need=1 → 240 进入第 16 块，**要新块** | need=1 → 335，还在第 21 块（320..335）里 | 仍失败（剩 3 < 10） | 4→3 | A 跨边界吃 1 块，B 没有：两个请求的块边界错开一步 |
| 18 | need=1 → 241，第 16 块内 | need=1 → 336 进入第 22 块，**要新块** | 仍失败 | 3→2 | B 晚一步跨边界 |
| 19–32 | 每步 1，扫 242..255 | 每步 1，扫 337..350 | 仍失败 | 2 | 这 14 步都不吃新块 |
| 33 | need=1 → 256 进入第 17 块，**要新块** | need=1 → 351，第 22 块内 | 仍失败 | 2→1 | |
| 34–48 | 每步 1，扫 257..271 | 第 34 步进第 23 块（352），之后 353..366 在块内 | 仍失败 | 1→0 | 池在这 15 步里被吃干净 |
| 49 | need=1 → 272 要第 18 块，**池空** | 367 仍在第 23 块（352..367）内 | 仍失败 | 0 | 见 §4.2：这一格才是"KV 不够"的真实入口 |

这张表要读出三件事：

1. **token 预算几乎没用完**（每步 2–4 个 token，远低于 2048），但请求照样排队。瓶颈是块，不是预算——所以调大 `max_num_batched_tokens` 对这种局面无效。
2. **decode 的差额恒为 1**，一个请求一步只吃 1 个 token；长 prompt 才是一次吃掉几百上千的那个。
3. **第一个被卡住的永远是"要的块最多、又排在队首"的请求**：C 每步都在队首失败，`waiting` 循环直接 `break`（`vllm/v1/core/sched/scheduler.py:1537-1544`），排在 C 后面的请求连被看一眼的机会都没有。这就是 FCFS 的队头阻塞；§3.3 提到的 `_reorder_waiting_by_cached_prefix()` 只在"缓存命中"这个维度上做局部换位，救不了这种情况。

下面把这张表抽象成控制流：

```text
（示意：Scheduler.schedule() 控制流，标号对应下文小节；上表的每一步都在 2/3 两段里转一圈）

1  预算初始化：token_budget ← max_num_scheduled_tokens，input_budget ← max_num_batched_tokens
   （每请求再从 input_budget 里预留 draft_slots；PAUSED_ALL 时 token_budget ← 0）

2  for request in running:                       # 先跑运行集合
       四道跳过闸门（异步无用步 / PP 节奏 / 延后预填充 / 等编码器）任一命中则 continue
       need ← with_spec + placeholders − computed，再被阈值/预算/模型长度裁小
       if need == 0: continue                    # 是 continue，不是 break
       while allocate_slots(request, need) is None:
           victim ← 策略选出的牺牲者；若它本轮不能立即回收则 break
           _preempt_request(victim)              # 释放块、计数归零、插回 waiting 队首
           if victim is request: break           # 只剩自己可抢 → 放弃
       if 仍拿不到块: break                       # 本步不再给 running 分配
       记账：num_scheduled_tokens[req]=need；两个预算各扣；登记投机草稿

3  if 本步没有发生抢占:                            # 抢占过的步不再准入
       for request in waiting（kv_holding_waiting 优先）:
           无运行位或预算用尽 → 只放"异步 KV 加载"类请求，否则 break
           阻塞态 / LoRA 名额不够 → 跳过
           need ← num_tokens − 前缀命中数 h（仅 computed==0 时才查缓存）
           need 被阈值与 request_token_budget 裁小；为 0 则跳过
           if allocate_slots(...) is None: break  # waiting 阶段不抢占
           准入：running.append；computed ← h；登记 need；扣预算

4  收尾：断言预算非负、running 不超 max_num_running_reqs
        构造 SchedulerOutput；connector 生成 kv_connector_metadata
        _update_after_schedule()：把 num_scheduled_tokens 累加进 num_computed_tokens
        return SchedulerOutput
```

### 3.1 阶段一：预算初始化（`vllm/v1/core/sched/scheduler.py:756-808`）

`vllm/v1/core/sched/scheduler.py:756-761`

```python
        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        input_budget = self.scheduler_config.max_num_batched_tokens
```

这里只报事实（为什么不能合并成一个预算见 §4.1）：

- `token_budget` 初值 `max_num_scheduled_tokens`；该字段默认 `None`，此时就取 `max_num_batched_tokens`（157-161 行）。它是**本步能安排多少 token 参与计算**的硬上限，收尾有断言（1702-1705）。
- `input_budget` 初值 `max_num_batched_tokens`（默认 2048，`vllm/config/scheduler.py:40`），语义是**本步能塞多少输入行**。扣减规则不同：每调度一个请求，`input_budget` 扣 `num_new_tokens + draft_slots`（1021、1651），`token_budget` 只扣 `num_new_tokens`（1020、1650）。
- `draft_slots` 来自 `SpeculativeConfig.max_num_new_slots_for_drafting`（`vllm/config/speculative.py:2080-2089`）：自回归草稿模型为 1，DFlash/DSpark 这类另开 query pass 的方法为 0。

由此得到一条可以直接用于排查的结论：**默认部署（无投机、无 PP）里 `draft_slots = 0`，两个预算初值都是 2048、每步扣减数也相同——它们其实是同一个数**。只有开了投机解码（自回归草稿），`input_budget` 才会每请求多扣 1，于是它会比 `token_budget` 更早见底。

随后几道一次性闸门：`PAUSED_ALL` 把 `token_budget` 置 0（762-764）；PP 微批上限再压一次（765-766）；`long_prefill_token_threshold`（793-808）限制单个长 prompt 一次吃掉的预算，避免饿死同批其他请求——但"队列里只有它一个"时阈值被置 0，没有别人会被饿死时不该自我限制。

### 3.2 阶段二：先处理 running（`vllm/v1/core/sched/scheduler.py:810-1067`）

循环条件是"还有请求"且"预算还有"：`while req_index < len(self.running) and token_budget > 0`。每个请求过四道跳过闸门，每道都有明确原因：

| 行 | 条件 | 为什么跳过 | 默认部署会触发吗（单机、无投机、无 connector、`interval=1`） |
|---|---|---|---|
| 817-822 | `_needs_no_more_steps(request)` | 异步下在飞的步足够达到 `max_tokens`，再排一步是浪费（3444-3454） | **会**，但只在"该请求在飞步已凑够 `max_tokens`"时；异步调度默认开启（§4.4），没有异步就没有占位，这个分支恒假 |
| 824-828 | `current_step < next_decode_eligible_step` | PP + 异步：同一请求两次 decode 要隔 `pp_size` 步，才能与 worker 侧采样广播槽对齐 | 不会：需要 `PP>1`（第 12 章） |
| 830-834 | `defer_prefills and request.is_prefill_chunk` | DP 预填充平衡：在飞预填充块推迟到对齐步，decode 照跑 | 不会：需要 `prefill_schedule_interval>1`（§4.3） |
| 836-840 | `_ec_transfer_pending(...)` | 需要的编码器输入还在传输 | 不会：需要 EC connector（多模态分离部署，第 18 章） |

最后这一列的意思是：读第一遍只需要确认"这些闸门在我的部署里不会触发"，就可以把它们当成不存在；真遇到再回来查对应章节。

跳过用 `continue` 而非 `break`，源码专门注释了（908-912）：这样后面预算友好的短请求仍能上，代价是 FCFS 变成"近似 FCFS"。核心的补差额计算：

`vllm/v1/core/sched/scheduler.py:842-860`

```python
            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            num_new_tokens = min(
                num_new_tokens, token_budget, input_budget - draft_slots
            )

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len
                - request.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )
```

第一行是全章最重要的等式：`待补差额 = 已知 token + 占位 − 已算`。加占位是因为异步调度下这些位置已经"算过"，不能重复安排。后面三道 `min` 分别来自阈值、预算、模型长度上限。

差额出来后要过两个对齐处理：Mamba 的块对齐切分（863-866，实现见 583-695）和多模块 MTP 的预填充前瞻保留（890-892）。差额为 0 时 `continue`（894-912），注释列了五种原因，从"PP 下 prompt 已排完但没算完"到"混合模型块对齐后预算不够一个块"。然后是 KV 分配与抢占的内层循环：

`vllm/v1/core/sched/scheduler.py:914-941`

```python
            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    if (
                        self.connector is not None
                        and self.connector.has_pending_block_frees()
                    ):
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]
```

`allocate_slots()` 的完整签名在 `vllm/v1/core/kv_cache_manager.py:428-442`，二十多个参数里只有前两个是本章需要的；其余（`new_computed_blocks`、`num_external_computed_tokens`、`delay_cache_blocks`、`reserved_blocks`……）服务于前缀缓存、KV connector、分离式部署，第 9、19 章各自展开。返回 `KVCacheBlocks | None`：`None` 就是"分不到"，调度器必须自己处理而不是抛异常。

牺牲者的选法就是策略本身：FCFS 取 `running[-1]`，即最后被准入的那个（running 按准入顺序 append，1627 行）；PRIORITY 取 `max(running, key=(priority, arrival_time))`——`priority` 数值越大越低优（`vllm/v1/core/sched/request_queue.py:132-139`），`arrival_time` 用大的打破平局，即同级里最晚来的先死。

抢占后还有收尾判断：牺牲者若在本步已被排进 `scheduled_running_reqs`，要连同记账回滚（966-986，PRIORITY 分支）；若牺牲者就是当前请求，说明没得抢了（996-998）；若仍分不到块，`break` 结束 running 阶段（1000-1012），PRIORITY 分支特判了"自己抢占自己"后继续扫描后续更高优先级请求的情况。成功之后进入记账（1014-1056）：登记块、token 数、扣两个预算、`req_index += 1`，并把越过已知 token 的那部分登记成投机 token——`num_scheduled_spec_tokens = num_new_tokens + num_computed_tokens - num_tokens - num_output_placeholders`（1029-1034），含义是"本步安排的位置里有多少落在已知序列之外"。这些位置作为 `scheduled_spec_decode_tokens` 发下去，并从请求上清空（1041-1043），等 `update_draft_token_ids()` 在下一步前送来新的。

### 3.3 阶段三：再处理 waiting（`vllm/v1/core/sched/scheduler.py:1069-1699`）

整个阶段被一个总开关包住：

`vllm/v1/core/sched/scheduler.py:1069-1072`

```python
        # Next, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
            if self.cache_aware_window and not defer_prefills:
                self._reorder_waiting_by_cached_prefix()
```

这里判断的 `preempted_reqs` 是 running 阶段收集的局部列表（747 行声明、995 行 append），它在本方法里**只有一个消费点**：这个闸门——真正发给 worker 的是另一个集合 `preempted_req_ids`（1799）。**本步只要发生过抢占，就不准入任何新请求**。这条规则很关键：抢占说明 KV 已紧张，此时再放新请求只会引发下一轮抢占，让抖动放大。它也是"抢占 → 吞吐下降"的直接机制。`_reorder_waiting_by_cached_prefix()`（2929-2967）是只在 FCFS + 前缀缓存 + KV 使用率超过阈值时启用的优化：在队首窗口内把"缓存命中更深"的请求往前提，但只在普通 WAITING 请求之间交换位置，不越过阻塞请求或已部分计算的请求。

等待循环的闸门分两层。第一层决定"这一步还允不允许准入"：

`vllm/v1/core/sched/scheduler.py:1099-1125`

```python
            while True:
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                loads_only = (
                    num_running >= self.max_num_active_reqs or token_budget <= 0
                )
                if not loads_only:
                    # Requests holding KV blocks are always drained first, and are
                    # the only ones admitted under PAUSED_NEW (e.g. async KV loads).
                    request_queue = self.kv_holding_waiting
                    if not request_queue and self._pause_state == PauseState.UNPAUSED:
                        request_queue = self._next_waiting_queue(take_async_kv)
                elif (
                    take_async_kv
                    and self.scheduler_config.max_num_inflight_kv_loads
                    and self._pause_state == PauseState.UNPAUSED
                ):
                    # No running slot or token budget left: start async KV loads
                    # only, which take neither until their KV has arrived.
                    request_queue = self.async_kv_waiting
                else:
                    break
                if not request_queue or (
                    not loads_only and input_budget <= draft_slots
                ):
                    break
```

这里有两个名字相近但不同的上限：`self.max_num_running_reqs = max_num_seqs`（149 行）是 model runner 的**请求槽位数**；`self.max_num_active_reqs = max_num_active_seqs`，未配置时等于前者（152-156），是**准入**上限。分开是为了让"只加载 KV、不占前向槽位"的异步加载请求被单独放进来（1112-1119）：它们要等 KV 到了才参与计算，既不吃 token 预算也不吃运行槽位。`loads_only` 为真时也只放这一类，其余 `break`。

第二层是逐请求检查，顺序为：阻塞状态（`_handle_blocked_waiting_request()`，3849-3886，等语法编译/远程 KV/流式输入都返回 `False` 被跳过，远程 KV 已到的在此提升回 WAITING 或 PREEMPTED）→ "可交付的过期输出"（1135-1140，异步下抢先恢复会重复采样同一位置）→ `max_loras` 名额（1143-1153）→ 前缀缓存查询。查询只在 `num_computed_tokens == 0` 时进行（1160-1178）。这就是被抢占请求能"免费拿回一部分进度"的地方——`_preempt_request()` 把计数清零，重新准入时再查一次。

命中之后，待补差额用的是 `num_tokens` 而不是 `num_prompt_tokens`：

`vllm/v1/core/sched/scheduler.py:1373-1377`

```python
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
```

这一行同时覆盖三种情况：全新请求（`num_tokens == num_prompt_tokens`）、被抢占后恢复（差额 = prompt + 已生成）、流式续轮（prompt 被新输入延长）。之后几道闸门按顺序收窄：`long_prefill_token_threshold` 再截一次（1403-1404）；**`enable_chunked_prefill` 关闭时一次装不下就 `break`**（1408-1415）——这是"不开分块预填充"在**调度器侧**的唯一实际含义：长 prompt 必须整段一次算完，装不下就排队等。`enable_chunked_prefill` 还有另外两处读者，其中一处决定向客户端回 400（[第 5 章](../05-config-system/README.md)）；与 `request_token_budget` 取 min（1417）；Mamba 对齐（1421-1441）；编码器输入（1444-1457）；预填充前瞻（1461-1463）。分配调用比 running 阶段长得多：

`vllm/v1/core/sched/scheduler.py:1515-1544`

```python
                # Replayed tokens are already counted in the adopted hit; a
                # chunk that ends inside the replayed range needs no new slots.
                num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_tokens_past_hit,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    skip_zeroing_group_ids=(
                        self.connector.get_loaded_kv_cache_group_ids(request)
                        if load_kv_async and self.connector is not None
                        else ()
                    ),
                    num_encoder_tokens=num_encoder_tokens,
                    full_sequence_must_fit=self.scheduler_reserve_full_isl,
                    reserved_blocks=reserved_blocks,
                    has_scheduled_reqs=bool(self.running),
                )

                if new_blocks is None:
                    # The request cannot be scheduled.
                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    break
```

**waiting 阶段分配失败不抢占，直接 `break`**，与 running 阶段形成对称：running 里的请求已有 KV、有进度，值得为它牺牲别人；waiting 里的还没开始，为它抢别人的块不划算，而且顺序扫描已选中队首，再往下试会破坏策略语义。接手前先回答"那它会不会永远排不上"：会，只要块池一直不够。块只能由 running 结束或被抢占**产生**，waiting 阶段自己不创造块；持续不足时请求就一直躺在队列里，唯一的兜底在前端——第 7 章的 `max_num_queued_reqs` / `max_num_queued_tokens` 给排队设上限并返回 503。所以"请求凭空消失"或"永久 503"都说明块池太小，而不是调度器卡死。

`full_sequence_must_fit`（`--scheduler-reserve-full-isl`，默认开启，见 `vllm/config/scheduler.py:231`）是整条序列的准入闸门：分块预填充本身只检查"这一块装不装得下"，这个开关额外要求整条序列都装得下才准入，避免超发；`reserved_blocks`（1503-1513）是给异步加载留的安全垫。

准入（本课程只有这里把"waiting 第一次进入 running"叫准入，别章的同名词指别的事）成功后是一段密集赋值（1625-1662）：`pop_request()` → `running.append()` → 状态合法性检查 → `scheduled_new_reqs.append()` → 登记块与 token → 扣预算 → `request.status = RUNNING` → `request.num_computed_tokens = num_computed_tokens`。状态检查那段直接抛 `RuntimeError`（1637-1641）：waiting 里出现 RUNNING / FINISHED 的请求说明队列维护出了 bug，代码选择立刻炸掉。循环结束后，被跳过的请求按来源插回各自队首（1685-1693）；最后记录"上一个对齐步是否已经把等待队列吃干净"（1697-1699），供 `throttle_prefills` 判断是否该继续延后预填充。

### 3.4 阶段四：收尾与状态推进（`vllm/v1/core/sched/scheduler.py:1701-1857`）

收尾做四件事：断言预算与槽位没被突破（1701-1713，注意 `len(scheduled_new_reqs) + len(scheduled_running_reqs) <= len(self.running)`——running 里可以有本步没被调度的请求）；构造 `SchedulerOutput`（1715-1817）；让 connector 生成元数据（1819-1842，然后把 `kv_connector_block_state` 置 `None`，它是调度器内部对象，不能发给 worker）；`_update_after_schedule()` 推进计数（1849-1850）。第四步单独看，它解释了很多"看起来超前"的现象：

`vllm/v1/core/sched/scheduler.py:1920-1940`

```python
    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
            if self.defer_block_free:
                # Record the in-flight step, to fence deferred block freeing.
                request.last_sched_seq = self.sched_step_seq
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
```

三个后果：`scheduler_output` 里存的是**推进前**的 `num_computed_tokens`（`CachedRequestData` 在 2066 行读旧值），worker 靠它定位输入；生产者可在下一步立刻再次调度同一请求，不必等 GPU 回来，这是异步调度的基础；`is_prefill_chunk` 是"推进之后差额还有没有剩"的事后判断，所以一个请求的 prefill/decode 身份是每步算出来的，不是创建时打上的标签。

### 3.5 `update_from_output()`：把结果写回账本（`vllm/v1/core/sched/scheduler.py:2392-2865`）

按代码顺序八个步骤：

1. **推进释放栅栏**：有 token 的步把 `processed_step_seq += 1`，排空延迟释放的块与延迟的异步加载（2418-2423）；顺手处理 connector 报来的失败接收、无效块、mrope 偏移（2434-2453）。
3. **遍历 `num_scheduled_tokens`**（2465）：每个请求先核销在飞计数（`num_in_flight_tokens -= num_tokens_scheduled`，2470）。请求已结束（被 abort）就跳过（2479-2487）；输出属于"过期份额"且处于 drop 模式就整条丢弃（2489-2491）。
4. **结算投机草稿**（2506-2541）：接受数 = `len(generated_token_ids) - num_sampled`，拒绝数 = 本步草稿数 − 接受数；拒绝的那些要把 `num_computed_tokens` 和 `num_output_placeholders` 一起减回去（2517-2527）。
5. **判定 stop 并更新状态**：

`vllm/v1/core/sched/scheduler.py:2558-2581`

```python
            # Check for stop and update request status.
            if new_token_ids:
                has_output_placeholders = request.num_output_placeholders > 0
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids, is_stale=output_is_stale
                )
                if (
                    not output_is_stale
                    and status_before_stop == RequestStatus.RUNNING
                    and (
                        has_output_placeholders
                        or self.num_spec_tokens > 0
                        or (
                            self.has_mamba_layers
                            and not self.scheduler_config.async_scheduling
                            and self.cache_config.enable_prefix_caching
                        )
                    )
                ):
                    # Publish finalized states before retirement or completion.
                    self.kv_cache_manager.cache_blocks(
                        request,
                        request.num_computed_tokens - request.num_in_flight_tokens,
                    )
```

`_update_request_with_output()` 逐个 token 调 `check_stop()`（3019-3045），命中就截断返回的 token 列表并把 `num_computed_tokens` 调回"除最后一个都要算"的状态。stop 之后 `request.get_finished_reason()` 在**重置状态之前**取走（2644-2649），因为流式请求可能被 `_handle_stopped_request()` 改回 WAITING。

6. **释放或保留**：`_handle_stopped_request()` 返回 True 表示真结束，调 `_free_request()`（3307-3344）：

`vllm/v1/core/sched/scheduler.py:3328-3344`

```python
        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        request_id = request.request_id
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params, ec_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self._free_request_blocks(request)
        del self.requests[request.request_id]
```

块回收的时机就在这里：立刻释放（可能被 `defer_block_free` 栅栏推迟，3354-3370），是否留在前缀缓存里由 `kv_cache_manager.free()` 决定（第 9 章）。返回 `False` 的是可续轮请求：它被放回等待队列、保留块（`_enqueue_waiting_request()`，2912-2927）。

7. **清理队列**：从 running / 各等待队列移除结束的请求，再把继续的请求重新入队（2717-2727）。
8. **发出去**：把每个请求的 `EngineCoreOutput` 按 `client_index` 分组，包成 `EngineCoreOutputs`（2829-2832）；补上 `finished_requests` 集合（2834-2846）；把统计挂到**任意一个**前端上（2848-2863，注释说明"只回给一个前端"）。

stop 的三种来源必须分清：stop token、`max_tokens`、`max_model_len`、重复检测都由 `check_stop()` 在调度器内判定（`vllm/v1/core/sched/utils.py:98-119`）；**stop string 由前端进程反分词后判定**，再回调 `finish_requests()`（`vllm/v1/core/sched/interface.py:160-167`），调度器只负责终止与释放。

## 四、实现细节与设计取舍

### 4.1 预算为什么被拆成两个

事实部分（初值、扣减规则、默认部署下两者相等）已在 §3.1 给出，这里只讲为什么需要两个变量。不能合并的原因是物理约束不同：`token_budget` 对应"本步要算多少个位置"（attention 的 query 行数）；`input_budget` 对应"本步要准备多少行输入"，而投机解码的 drafter 需要额外一行输入（`vllm/config/speculative.py:2082-2088`）。混为一谈，要么在开启投机解码时超发输入行，要么在不开时浪费预算。`pp_microbatch_cap`（765-766）是第三层限制：PP 下每个 micro-batch 的 token 数还要再压一次，以匹配 worker 侧的批大小假设。

### 4.2 抢占：选谁，以及"重算"怎么算

设计文档先给策略层结论：

`docs/design/arch_overview.md:162-168`（节选）

```text
1. The preempted request's KV cache blocks are freed.
2. Its progress is reset and it returns to the waiting queue. Under FCFS it
    goes to the front of the queue; under Priority it is reinserted by
    `(priority, arrival_time)`.
3. When re-admitted, it is recomputed rather than swapped back from CPU
    memory. Prefix caching or a KV connector can restore part of its progress
    immediately.
```

源码比文档多做几件事：

`vllm/v1/core/sched/scheduler.py:1890-1911`

```python
        self._free_request_blocks(request)
        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        self._inflight_prefills.discard(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        # Async scheduling: mark all in-flight output as stale. Its tokens are
        # still delivered on return (dropping them would perturb spec-decode
        # acceptance) but must not mutate the reset counters; each step drains
        # its share in update_from_output. num_in_flight_tokens already
        # includes any undrained stale share, so assign rather than accumulate.
        # An undrained drop-mode share stays dropped: its positions have
        # already been resampled.
        # …
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_output_placeholder_steps = 0
        request.num_preemptions += 1
```

逐条读，能看到"抢占"在这个版本里是四件事的组合：

1. **放块**：`_free_request_blocks()`（3361-3370）。若开了 `defer_block_free`（异步/PP 且有 consumer connector），释放被推迟到"可能还在写这些块的步"完成之后，用 `last_sched_seq` 与 `processed_step_seq` 做栅栏。
2. **计数归零**：`num_computed_tokens = 0`。这就是"重算"的字面含义——没有任何地方把 KV 拷到 CPU 再拷回来，V1 没有 swap 路径。
3. **异步下的账要平**：在飞输出会照常返回，但对应位置已被重算，所以只能"交付但不入账"：`num_stale_output_tokens` 记下要吞掉多少，占位清零。
4. **回队列**：`self.waiting.prepend_request(request)`（1917）。FCFS 插队首（`deque.appendleft`，`vllm/v1/core/sched/request_queue.py:93-95`），PRIORITY "没有队首概念，按 (priority, arrival_time) 重排"（同文件 160-165）。

#### 一次抢占的完整算术

先纠正一个常见说法：**新请求进来不会踢人**。抢占只在 running 阶段发生——是某个已经在跑的请求要新块、`allocate_slots()` 返回 `None` 时拿别人开刀（914-941）。排在 waiting 里的请求再大也只会"排不上"，不会触发抢占（1537-1544）。

沿用 §3.0 的配置（`block_size=16`、池 40 块），换一个池已满的现场。FCFS 的 running 顺序就是到达顺序 `[A, B, C, D]`：

| 请求 | 已算 token | 占块 | 本步 |
|---|---|---|---|
| A | 192 | 12（满块） | need=1 |
| B | 176 | 11（满块） | need=1 |
| C | 144 | 9（满块） | need=1 |
| D | 128 | 8（满块） | need=1；prompt 96 + 已生成 32 |

12+11+9+8 = 40，空闲块 0。第 1 步按 `_preempt_request()` 的语句顺序发生：

1. A 要第 13 块 → `allocate_slots()` 返回 `None`。
2. 选牺牲者：FCFS 取 `running[-1]` = **D**（941 行）；PRIORITY 会取 `max(priority, arrival_time)`，即优先级最低、同级里最晚到的那个。
3. `_preempt_request(D)`：放掉 D 的 8 块（空闲变 8）、`D.num_computed_tokens = 0`、`num_preemptions += 1`，D 插回 `waiting` 队首（异步下还会把在飞输出标记为过期，1905-1910）。
4. A 重试成功，占 1 块（空闲 7），本步算 1 个 token。
5. B、C 依次跨块边界，各占 1 块（空闲 5）。
6. **waiting 阶段整段跳过**（1069-1070）：D 本步不会被立刻重新准入，尽管池里还有 5 块。
7. 下一步 D 重新准入要重算 129 个位置（128 已算 + 1 个待算 = 129，向上取整 **9 块**），只剩 5 块 → 继续排队。而 A/B/C 的新块里各有 15 个空槽，要到第 16 步才会再撞一次块边界。

代价换算：D 丢掉了 129 个位置的 KV，恢复时要重新前向 129 个 token（全部代价就是那句 `num_computed_tokens = 0`，1895 行）。129/2048 ≈ **0.06 个满预算步**，不痛。痛的是长上下文：总长 4200 的请求（prompt 4000 + 已生成 200）被抢一次，要重算 4200 个位置 ≈ **2.05 个满预算步**，这两步里它一个 token 都不产出，TPOT 直接劣化两步的时间。若同批有四五个这样的请求同时被抢，一个 step 的有效吞吐就掉一半——这就是 `vllm:num_preemptions` 一涨、p99 就抖的原因（指标读法见 [第 20 章](../20-performance-observability/README.md)）。

那为什么不把 KV 换出到 CPU？设计文档的措辞是 "recomputed rather than swapped back from CPU memory"（`docs/design/arch_overview.md:156-172`），V1 的 `_preempt_request()` 里也确实只有"释放 + 归零"，没有搬运路径。粗略比较（假设 32 层、8 个 KV 头、head_dim 128、fp16，算法同第 9 章 §2.2）：每 token 的 KV = 2×32×8×128×2 B = 128 KiB，4200 token ≈ 525 MiB；换出再换回要搬约 1 GiB，按 PCIe 4.0 x16 实测 20 GB/s 量级（假设）是 **50–60 ms** 的纯搬运，而且每个这样的请求还要占 525 MiB 主机内存。重算的代价随上下文线性增长、但与主机内存和 PCIe 带宽无关——V1 用"长上下文抢占更贵"换掉了 swap 的复杂度与主机内存上限。推论：长上下文场景下真正该做的不是优化重算，而是别让它被抢（调大 `--gpu-memory-utilization`、限制并发）。

重算的代价由前缀缓存兜底：恢复时 `num_computed_tokens == 0` 触发一次缓存查询（1161-1178），命中 n 个就少算 n 个。所以开启前缀缓存时"抢占"不等于"从零开始"，只是"从最后一个可命中边界开始"；这也解释了为什么关闭前缀缓存后抢占的伤害显著更大。

### 4.3 `throttle_prefills`：为什么允许"故意不排预填充"

接口文档写明语义（`vllm/v1/core/sched/interface.py:73-78`）：引擎在未对齐的步上要求把新的预填充计算推迟。

`vllm/v1/core/sched/scheduler.py:787-791`

```python
        # DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
        # all prefill compute unless saturated.
        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)
```

三个条件与一个"除非"：引擎要求延后；上一次对齐步**没有**把等待队列吃干净（吃干净说明预填充是瓶颈，延后只会更慢）；running 里确实有请求还没进入预填充块状态（已经在分块推进的不延后，它已"付过费"）。作用范围有两处：running 循环跳过 `is_prefill_chunk` 的请求（830-834），waiting 循环直接 `break`（1358-1364）。

它存在的原因是 DP 部署下多个 rank 的预填充若随机散布在时间轴上会互相拖慢同步；把预填充集中到固定节奏（`prefill_schedule_interval` 的整数倍）上，能让所有 rank 同时做重活。节奏由 `EngineCore._should_throttle_prefills()` 计算（`vllm/v1/engine/core.py:704-712`，DP 版本在 2834-2841）。代价是**单请求延迟**：只有一个请求且它还没开始预填充时，它会被延后到下一个对齐步。这是显式取舍，由 `--prefill-schedule-interval` 控制（默认 1，即不启用）。

### 4.4 异步调度：占位 token 如何让 CPU 跑在 GPU 前面

异步调度的开关是三态 `bool | None`，由配置阶段推断（判据见 [第 5 章](../05-config-system/README.md)），结论是**默认开启**：`vllm/config/vllm.py:1798-1828` 依次排除 pooling 模型、不支持异步的执行器后端、ROCm DeepEP DBO 组合，其余情况把 `scheduler_config.async_scheduling` 置 `True`；`SchedulerConfig.get_scheduler_cls()`（`vllm/config/scheduler.py:302-320`）据此返回 `AsyncScheduler`。它只覆写一个方法，但那是整个机制的支点：

`vllm/v1/core/sched/async_scheduler.py:34-51`

```python
            # The request will generate num_sampled_tokens_per_step new tokens
            # plus num_spec_tokens in this scheduling step. Diffusion has no AR
            # bonus token (num_sampled_tokens_per_step == 0) — only the canvas
            # (spec) tokens.
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            if (
                scheduler_output.has_structured_output_requests
                and request.use_structured_output
            ):
                pending_structured_output_tokens |= request.num_output_placeholders > 0
                structured_output_spec_decode |= cur_num_spec_tokens > 0
            request.num_output_placeholders += (
                self.num_sampled_tokens_per_step + cur_num_spec_tokens
            )
            request.num_output_placeholder_steps += 1
            # Add placeholders for the new draft/spec tokens.
            # We will update the actual spec token ids in the worker process.
            request.spec_token_ids = spec_token_placeholders
```

把这一步在账本上走一遍（不投机，K=0，prompt 100）：

| 时刻 | `computed` | `num_tokens` | `with_spec` | `placeholders` | `in_flight` | 本步 need |
|---|---|---|---|---|---|---|
| 第 N 步调度前 | 100 | 101 | 101 | 0 | 0 | 101+0−100 = **1** |
| 第 N 步调度后（异步补占位） | 101 | 101 | 101 | 1 | 1 | — |
| 第 N+1 步调度时（GPU 还在跑第 N 步） | 101 | 101 | 101 | 1 | 1 | 101+1−101 = **1** |
| 第 N 步输出回来 | 101 | 102 | 102 | 0 | 0 | — |
| 第 N+2 步调度时 | 101 | 102 | 102 | 0 | 0 | 102+0−101 = **1** |

关键是第 3 行：`placeholders = 1` 把 need 撑在 1 —— 它要算的是"第 N 步即将产出的那 1 个 token"的位置，而不是把第 N 步算过的位置再算一遍。如果没有占位，need 会算成 `101 − 101 = 0`，调度器就以为本步无事可做，CPU 只能停下来等 GPU 回来，重叠就没了。

机制可以这么理解：第 N 步调度完**立刻**为第 N 步将产出的 token 登记占位（预填充块跳过，因为分块预填充不采样）；下一步调度时补差额公式里的 `+ num_output_placeholders` 让这些位置算成"已在处理"，不重复安排（842-846）；下一步的草稿位置先填 `-1`（第 22 行 `spec_token_placeholders`，长度取 `num_spec_tokens_to_schedule`），真实草稿 id 由 worker 直接写进 GPU 缓冲，不再绕回 CPU 调度器；第 N 步输出回来时核销占位（3041-3044），被拒草稿再减（2517-2527）。

收益是 CPU 侧"输出处理 + 调度 + 输入准备"与 GPU 下一步计算重叠。代价是状态变成乐观值，于是多了几处补偿：`num_in_flight_tokens` 单独记账；`_needs_no_more_steps()`（3444-3454）避免"再排一步肯定浪费"；抢占时区分"交付但作废"与"直接丢弃"两种过期输出（1889-1908）；结构化输出必须等占位落地才能算 bitmask（57-62，第 17 章）。

官方文档把"丢弃"的判据说成一句话：

`docs/design/arch_overview.md:180-184`

```text
If a request is preempted while it still has output in flight, that output is
normally still delivered when it arrives. It is dropped instead when delivering
it would be invalid, for example when `reset_prefix_cache` preempts and resumes
requests within the same step.
```

风险点都能在注释里找到对应：**过期输出不能改计数**——若让抢占后返回的旧 token 去改已重置的 `num_computed_tokens`，草稿验收统计与位置都会错乱（1898-1904）；**同一步内抢占又恢复必须丢输出**——`reset_prefix_cache` 会这样操作，`drop_stale_output` 就是为它准备的（1878-1884 的 docstring，消费点在 2489-2491）；**PP + 异步多一个节奏约束**——`next_decode_eligible_step`（`vllm/v1/core/sched/async_scheduler.py:53-55`）强制同一请求两次 decode 相隔 `pp_size` 步，否则 worker 侧采样广播槽会错位。

### 4.5 两个变体调度器

`Scheduler` 不是唯一实现。`SchedulerConfig.get_scheduler_cls()` 可返回子类，框架自己也会选两个变体。

**`PrefixLMScheduler`**（`vllm/v1/core/sched/prefix_lm_scheduler.py`）服务于"prefix LM"类模型（双向可见前缀 + 因果后缀）。差异集中在缓存语义：每个前缀按**前缀内容摘要**加盐（`prefix_lm_salt()`，46-52 行），因为前缀里每个 token 的 KV 都依赖整个前缀，不能与其他请求共用；命中长度被 `min(prefix_len, num_tokens - 1)` 截断（106-122 行），后缀依赖完整 prompt 不能命中；模型配置会强制关掉分块预填充并抬高 `max_num_batched_tokens`，让每条 prompt 一步算完（`vllm/model_executor/models/config.py:1800-1836`），文件头注释写明了这条因果（`vllm/v1/core/sched/prefix_lm_scheduler.py:1-7`）。

**`DiffusionScheduler`**（`vllm/v1/core/sched/diffusion_scheduler.py`）服务于扩散语言模型。它把"草稿 token"当成**画布**（canvas）：宽度由请求的 `diffusion_canvas_length` 决定，实际用作 spec token 数（17-22 行）；扩散模型没有"每步一个 bonus token"，所以 `num_sampled_tokens_per_step` 为 0（`vllm/v1/core/sched/scheduler.py:170-179`）；只读请求在最后一个去噪步吐画布后即结束，多排一步是浪费，异步子类用 `next_decode_eligible_step` 主动跳过（105-120 行）；prompt logprobs 要暂存到第一张画布出现再交付（59-89 行）。

它们的共同点：**只改调度器的边界行为，不改主循环结构**。这正是把 `Scheduler` 设计成可继承的价值——预填充/解码的统一循环足够通用，特殊模型只需调整"谁可以命中缓存"和"一步产出几个 token"。

## 五、边界、并发与错误路径

### 5.1 请求状态与 KV 动作（图 2a 是状态机，图 3 是逐状态表）

`RequestStatus` 定义在 `vllm/v1/request.py:427-450`，用"`> PREEMPTED`"表示已结束（`is_finished()`，448-450）。先看状态机，再看表：

```text
（图 2a：状态机。任意状态都可能被 abort 直接推到 FINISHED_ABORTED/ERROR，这类边省略）

  add_request()
       │
       ▼
    WAITING ──准入成功──► RUNNING ──stop / 长度上限 / 重复──► FINISHED_*
       ▲                    │
       │                    │ 要新块但池空且被策略选中
       │                    ▼
       └────重新准入──── PREEMPTED（块已释放、计数归零）

  WAITING  ──提交时语法未就绪──► WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR ──就绪──► WAITING
  WAITING  ──选中做异步 KV 加载──► WAITING_FOR_REMOTE_KVS ──加载完成──► WAITING / PREEMPTED
  RUNNING  ──可续轮请求本轮结束──► WAITING_FOR_STREAMING_REQ ──下一段输入到达──► WAITING
```

| 状态 | 进入条件 | 此时 KV | 离开方式 |
|---|---|---|---|
| `WAITING` | 新请求入队；远程 KV 到达后提升；流式续轮 | 一般无 | 准入 → `RUNNING` |
| `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` | 结构化输出语法还在编译 | 无 | 语法就绪 → `WAITING` |
| `WAITING_FOR_REMOTE_KVS` | 异步 KV 加载已启动（1597-1601） | **已分配并占住**，等数据写入 | 加载完成 → `WAITING`/`PREEMPTED` |
| `WAITING_FOR_STREAMING_REQ` | 可续轮请求本轮结束、等下一段输入（3015-3017） | **保留**（`_holds_kv_blocks()` 为真） | 新输入到达 → `WAITING` |
| `RUNNING` | waiting 循环准入成功（1652） | 持有，可能继续增长 | 被抢占 → `PREEMPTED`；结束 → `FINISHED_*` |
| `PREEMPTED` | running 阶段分配失败被选中（1894） | **立即释放**（受 `defer_block_free` 栅栏约束） | 重新准入 → `RUNNING` |
| `FINISHED_STOPPED` / `FINISHED_LENGTH_CAPPED` / `FINISHED_REPETITION` | eos 或 stop token / 达到 `max_tokens` 或 `max_model_len` / 重复检测（`vllm/v1/core/sched/utils.py:104-138`） | 先 `cache_blocks()` 再释放 | 终态 |
| `FINISHED_ABORTED` | 客户端断开、流式会话关闭（`finish_requests()`，3237-3305） | 释放（等远程 KV 时延迟） | 终态 |
| `FINISHED_ERROR` | 语法编译失败、编码器缓存不匹配、KV 加载失败（2729-2755） | 释放 | 终态 |
| `FINISHED_IGNORED` | — | — | v1 调度器不设置，仅存在于 finish reason 映射（`vllm/v1/request.py:461-469`） |

### 5.2 KV 不足时的三条路径

同一个"分不到块"，在三个位置有三种处理，而且从监控上能区分开：

| 走的路径 | 代码 | 现象/证据 |
|---|---|---|
| running 内 → 抢占 | 914-1012：释放牺牲者的块后再试 | `vllm:num_preemptions` 持续增长（`vllm/v1/metrics/loggers.py:753`，数据源是 `SchedulerStats.num_preempted_reqs`，`vllm/v1/core/sched/scheduler.py:3590-3598`），同时 `vllm:kv_cache_usage_perc` 贴住 1.0（`loggers.py:634`） |
| waiting 内 → 停止准入 | 1537-1544：直接 `break`，不抢占 | `vllm:num_requests_waiting` 单调上升（`loggers.py:552`）而 KV 使用率不高；`SchedulerStats` 里 `num_skipped_waiting_reqs` 与 `num_waiting_reqs` 分开统计，前者是"被本轮跳过"、后者是"真在排队" |
| 异步 KV 加载 → 预留安全垫 | 1503-1513：`reserved_blocks` = 其他在飞预填充的剩余块需求 + 一个投机步的块，避免准入即死锁 | 请求停在 `WAITING_FOR_REMOTE_KVS`，`SchedulerStats.num_kv_fetch_reqs_by_stage` 有非零项，KV 使用率不到 1.0 却仍排队 |

还有一条隐藏路径：`allocate_slots()` 内部可能因为块池空了而让请求等下一轮而不是失败，这属于第 9 章。

### 5.3 并发：异步与 PP 下的"在飞"状态

三个计数器构成一个栅栏：`schedule()` 里有 token 的步让 `sched_step_seq += 1`（1846-1847）；`update_from_output()` 处理完对应输出后 `processed_step_seq += 1` 并排空延迟释放（2418-2423）；释放块之前必须保证"写它的步已经跑完"（`_request_blocks_can_be_freed()`，3354-3359）。这条栅栏只在 `defer_block_free` 为真时生效，而它只在"多批在飞 + 消费者型 KV connector"时打开（207-213）——为分离式部署付的复杂度，普通单机部署走直接释放。

abort 的时序值得记一笔：`EngineCore.step()` 在执行模型之后、调用 `update_from_output()` 之前处理 abort 队列（`vllm/v1/engine/core.py:730-733`）。因此后者会遇到"请求已结束但输出刚回来"的情况，处理方式是跳过（2479-2487）而不是报错。

### 5.4 错误路径

- **语法编译失败**：`grammar_compile_error_reqs` 收集，在 `update_from_output()` 里用 `finish_requests(FINISHED_ERROR)` 统一收尾并把 `RequestError` 塞进 `EngineCoreOutput`（2729-2755）。
- **编码器缓存不匹配**：客户端复用 mm UUID 但内容不同，记入 `encoder_cache_mismatch_reqs`（2083-2104），同样走 `FINISHED_ERROR`。
- **KV 加载失败**：默认重算而非报错（`recompute_kv_load_failures` 默认真，186 行），只有显式配置才升级为请求错误（2734-2735）。
- **非法状态**：等待队列里出现 RUNNING / FINISHED 直接抛 `RuntimeError`（1637-1641）；对非 RUNNING 请求调用 `_preempt_request()` 触发断言（1885-1887）。这类断言是刻意留的，只有不变量被破坏时才会触发。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/core/sched/scheduler.py` | 4118 行 | `__init__` 148-532、`schedule()` 732-1857、`_preempt_request()` 1872-1918、`_update_after_schedule()` 1920-1957、`update_from_output()` 2392-2865、`add_request()` 3198-3235、`finish_requests()` 3237-3305、`_free_request()` 3307-3344 |
| `vllm/v1/core/sched/output.py` | 366 行 | `NewRequestData` 42-137、`CachedRequestData` 140-193、`IterationDetails` 196-224、`SchedulerOutput` 244-358 |
| `vllm/v1/core/sched/interface.py` | 281 行 | `PauseState` 24-35、`SchedulerInterface` 38-281（`schedule()` 契约 53-84） |
| `vllm/v1/core/sched/request_queue.py` | 264 行 | `SchedulingPolicy` 14-18、FCFS 76-129、Priority 132-198、工厂 250-263 |
| `vllm/v1/core/sched/async_scheduler.py` | 62 行 | 占位 token 与 PP 节奏，18-62 |
| `vllm/v1/core/sched/prefix_lm_scheduler.py` | 125 行 | 前缀加盐与命中上限，59-122 |
| `vllm/v1/core/sched/diffusion_scheduler.py` | 120 行 | 画布宽度与只读去噪，17-120 |
| `vllm/v1/core/sched/utils.py` | 140 行 | `check_stop()` 98-119、`remove_all()` 65-95 |
| `vllm/v1/request.py` | — | `RequestStatus` 427-450、计数器 172-190、`num_tokens_with_spec` 341-343 |
| `vllm/v1/core/kv_cache_manager.py` | — | `allocate_slots()` 签名 428-442（实现见第 9 章） |
| `vllm/v1/engine/core.py` | — | `step()` 713-736、`_should_throttle_prefills()` 704-712 |
| `docs/design/arch_overview.md` | — | Scheduler 一节 134-184 |

## 常见误读

1. **"调度器先把 prefill 排完，再排 decode"**。实际是 `running` 先、`waiting` 后：在跑的请求（多在 decode）先吃预算，新请求（在 prefill）只能吃剩下的（810-812、1069-1070）。这个顺序就是"decode 优先"的全部实现，不需要额外的优先级参数。

    **为什么应该 decode 优先？** decode 每步只算 1 个 token，看起来最不划算，但它决定的是一批**在跑请求**的 TPOT（相邻输出 token 的间隔）；prefill 可以被切块延后，代价只落在新请求的 TTFT 上。一条长 prompt 插队会同时拖慢几十个在跑的请求，而它自己只早了一点点。反过来说：如果你的瓶颈是 TPOT，把 `max_num_batched_tokens` 调小是有害的——它不会让 decode 更快，只会让每个请求的预填充占用更多步数。
2. **"被抢占的请求会被换出到 CPU，之后换回来"**。V1 没有这条路径：`num_computed_tokens = 0`（1895）就是全部，恢复时靠重算 + 前缀缓存命中兜底。
3. **"`scheduled_resumed_reqs` 是 `SchedulerOutput` 的一个字段"**。本 commit 没有这个字段。被抢占后恢复的请求和全新请求走同一条路，都进 `scheduled_new_reqs`（1635-1642 注释写得很明确）。旧博客或旧版本代码里出现过的类似命名，不能套用到本 commit 的 `output.py`。
4. **"`num_computed_tokens` 等于 GPU 算完的 token 数"**。它在 `schedule()` 之后就推进了（1920-1940），异步下还包含占位与在飞；真实值要减去 `num_in_flight_tokens` 与 `num_output_placeholders`。
5. **"`total_num_scheduled_tokens == 0` 的步没有意义"**。空步仍要跑 `update_from_output()`：它清理 `finished_req_ids` / `preempted_req_ids` 并把统计发回去（2397-2402、2829-2865）。`skip_idle_steps` 只在 PP 单机场景下才把空步挂起（1851-1856）。
6. **"抢占总是挑最晚到达的请求"**。只有 FCFS 是这样（941）。PRIORITY 挑 `max(priority, arrival_time)`，即优先级最低者，同级里最晚到达的（935-939）。
7. **"前缀缓存命中是在 `allocate_slots()` 里查的"**。查询发生在 `schedule()`（1168-1178），`allocate_slots()` 只是接收 `new_computed_blocks` 并接管这些块（1518-1525）。

## 自测

1. `token_budget` 与 `input_budget` 的初值分别是什么？为什么扣减幅度不同？
2. 一个请求 `num_tokens = 5000`、`num_computed_tokens = 0`，`max_num_batched_tokens = 2048`，`enable_chunked_prefill = True`。本步为它安排多少 token？若 `enable_chunked_prefill = False` 呢？
3. running 阶段分配失败会怎样？waiting 阶段分配失败又会怎样？为什么不对称？
4. 被抢占的请求恢复了哪些进度？说出两条"找回进度"的机制。
5. `scheduled_spec_decode_tokens` 里出现 `-1` 表示什么？谁会替换成真实 token id？
6. stop token 与 stop string 分别由谁判定？调度器在两者中各自扮演什么角色？
7. `AsyncScheduler` 为什么要给还没产出的 token 登记占位？不登记会出什么问题？
8. `throttle_prefills=True` 时，什么情况下预填充仍会被正常安排？

<details>
<summary>参考答案</summary>

1. `token_budget = max_num_scheduled_tokens`（未配置时等于 `max_num_batched_tokens`），`input_budget = max_num_batched_tokens`（`vllm/v1/core/sched/scheduler.py:756-761`）。每调度一个请求，前者扣 `num_new_tokens`，后者扣 `num_new_tokens + draft_slots`：前者是"要算多少位置"，后者是"要准备多少输入行"，投机解码的 drafter 每请求还要多一行。
2. 差额 5000 被 `min(token_budget, input_budget - draft_slots)` 截到 2048，本步安排 2048，剩下 2952 留到后续步（1366-1417）。若 `enable_chunked_prefill = False`，装不下就 `break`（1408-1415），本步不安排它，继续排队等一个能一次装下的机会。
3. running 阶段会抢占别的 running 请求来腾块（914-1012），因为该请求已有 KV 与进度；waiting 阶段直接 `break`（1537-1544），因为还没开始，为它抢别人的块不划算，且会破坏"按策略选队首"的语义。另外本步一旦发生过抢占，waiting 阶段整个被跳过（1070）。
4. 两条机制：重算（必须把 KV 重新算出来，没有 swap）和前缀缓存命中（恢复时 `num_computed_tokens == 0` 会查一次缓存，1161-1178，命中 n 个就少算 n 个）。有 KV connector 时还能从远端恢复（第 19 章）。
5. `-1` 是异步调度的占位：位置已留好，草稿 token id 由 worker 直接在 GPU 侧写入，不走 CPU 调度器（`vllm/v1/core/sched/async_scheduler.py:49-51`）。投机补齐时用 `[-1] * num_spec_tokens`（`vllm/v1/core/sched/scheduler.py:1658-1662`），之后由 `update_draft_token_ids()` 替换。
6. stop token（eos 与 `stop_token_ids`）、`max_tokens`、`max_model_len`、重复检测都由 `check_stop()` 在调度器内判定（`vllm/v1/core/sched/utils.py:98-119`），由 `update_from_output()` 调用。stop string 需要反分词，由前端判定后回调 `finish_requests()`（`vllm/v1/core/sched/interface.py:160-167`）。
7. 因为要让 CPU 在 GPU 还没返回第 N 步结果时就开始调度第 N+1 步（`vllm/v1/core/sched/async_scheduler.py:18-56`）。占位让补差额公式把尚未落地的位置也算进去，避免同一区间被重复安排。不登记会重复采样同一位置，且草稿验收计数全部错位。
8. 三种情况：上一个对齐步把等待队列吃干净了（`prefill_capacity_bound` 为真，预填充是瓶颈，不该再延后）、running 里已有正在推进的预填充块（`is_prefill_chunk` 为真，已付费不延后）、`--prefill-schedule-interval` 为 1（不启用限流）。见 `vllm/v1/core/sched/scheduler.py:787-791` 与 1697-1699。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`：Scheduler / Scheduling Policies / Preemption / Async Scheduling 四节（134-184 行），本章多处引用。
- `docs/configuration/optimization.md`：`#preemption` 一节讲工程上如何减少抢占。
- `docs/design/prefix_caching.md`：理解"抢占后靠缓存恢复"为什么成立。
- 测试是最好的规格说明：`tests/v1/core/test_scheduler.py`、`tests/v1/core/test_async_scheduler.py`、`tests/v1/core/test_priority_scheduler_random.py`、`tests/v1/core/test_deferred_block_free.py`。后两个专门覆盖策略与延迟释放的边界。
