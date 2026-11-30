# 第 2 章：架构亮点——V1 的分层、进程模型与六个关键设计

第 1 章给了地图，这一章给"为什么地图长这样"。vLLM V1 的每个结构选择都可以追溯到
同一个目标：**在请求持续变化的前提下，把 GPU 喂满，同时不浪费 KV 显存**。围绕这个
目标，它做了六个决定：拆进程、token 预算调度、分页 KV、前缀缓存、异步调度与
CUDA Graph、四层执行栈。

本章按"从上到下"的顺序讲这六个设计，每个都给出动机、源码落点和对后续章节的指向。
读完你应该能判断：某个新特性应该加在哪一层，以及为什么要付什么代价。

## 本课定位

### 你将学会

- 画出 V1 的进程拓扑，并解释 API server / engine core / worker 各自不能合并的理由。
- 用"补 token"的视角解释 token 预算调度，以及它如何统一分块预填充、前缀缓存、
  投机解码三件看似无关的事。
- 说清 PagedAttention 解决的是"碎片"而不是"注意力算法"，以及块表如何把逻辑位置
  映射到物理块。
- 解释前缀缓存为什么基本免费、代价在哪。
- 说清异步调度与 CUDA Graph 各填掉哪一段空转。
- 说明 Executor / Worker / ModelRunner / AttentionBackend 四层各自的可替换边界。

### 前置知识

第 0、1 章。KV cache 的概念（每层每 token 存 K/V）、TP/PP 的粗浅含义。

### 本章不深入

不逐行讲实现。`schedule()` 的每一个分支在第 8 章，块池在第 9 章，图捕获在第 14 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 调度步 | scheduling step | 一次 `schedule()` + 一次执行 + 一次 `update_from_output()` | `vllm/v1/engine/core.py:710` |
| token 预算 | token budget | 每步最多排入多少 token | `Scheduler.schedule` |
| 抢占 | preemption | KV 不够时踢掉正在跑的请求 | `v1/core/sched/scheduler.py` |
| 分块预填充 | chunked prefill | 长 prompt 切成多步算 | 调度器自动产生 |
| 块 | block | KV cache 的固定大小分配单位 | `v1/core/block_pool.py` |
| 块表 | block table | 逻辑块号 → 物理块号的映射 | `v1/worker/gpu/block_table.py` |
| 前缀缓存 | 相同前缀的 KV 块跨请求复用 |
| 分段图 | piecewise graph | 把 forward 图在动态算子处切开分别编译 | `vllm/compilation/piecewise_backend.py` |
| 图捕获 | graph capture | 录制 kernel 序列供重放 | `vllm/compilation/cuda_graph.py` |
| 执行器 | executor | 决定"怎么把模型调用发到 worker" | `vllm/v1/executor/abstract.py` |
| 后端 | attention backend | 某类 attention 的具体 kernel 实现 | `vllm/v1/attention/backends/` |

## 一、进程模型：为什么必须拆成三类进程

官方文档把 V1 的进程分成四类（`docs/design/arch_overview.md` 第 67 行起）：

| 进程 | 数量 | 职责 | 代码 |
|---|---|---|---|
| API server | 默认 = DP，可 `--api-server-count` 覆盖 | HTTP、tokenize、mm 加载、流式回包 | `vllm/entrypoints/launchers/api_server` |
| Engine core | = DP | 调度、KV 管理、协调 worker | `vllm/v1/engine/core.py` |
| GPU worker | = DP × PP × TP（每 GPU 一个） | 加载权重、执行 forward、采样 | `vllm/v1/worker/gpu_worker.py` |
| DP coordinator | DP>1 时 1 个 | DP 间负载均衡、同步前向 | `vllm/v1/engine/coordinator.py` |

单机 4 卡 TP=4：1 + 1 + 4 = 6 个进程；8 卡 TP=2、DP=4：4 + 4 + 8 + 1 = 17 个。

这张表里的 `DP × PP × TP` 与"每 GPU 一个"之间差一步机制：**TP 切同一层的权重、
PP 切层、DP 复制整份模型**。前两者相乘 = 一个模型副本占的卡数，再乘 DP = 总进程数。
所以 8 卡 TP=2/DP=4 是 2×4=8 个 worker，而不是 2+4 个。

> **最小必要知识：ZMQ 是什么**
>
> ZMQ 是一个消息队列库（不是 HTTP 框架）。vLLM 用它做"前端↔引擎核心"的跨进程消息。
> 只需要记住三点：
> 1. socket 是**单向管道**，`bind` 的一方占住地址、`connect` 的一方连过来；
> 2. `ROUTER/DEALER` 能在一条连接上按第一帧的 `identity` 把消息投给某个对端——
>    这是 DP>1 时"把请求发给指定 rank"的前提；
> 3. `PUSH/PULL` 没有回包，天然适合"多对一汇聚"。
>
> 第 7 章讲具体通道与握手；本节和下一章只需要这三条。

为什么不能一个进程搞定？

1. **GIL 与阻塞**：调度循环是 CPU 密集的**忙循环**（没有请求时也在转圈 poll，
   不让出 CPU，为的是把"请求到达→开始调度"压到微秒级；代价是空载也吃满一个核），
   而 tokenize 与 detokenize 是 I/O/CPU 混合；放在一个进程里会互相拖慢。分开后
   API server 可以用多线程加载图片，engine core 专心调度。
2. **故障隔离**：worker OOM 不应该带走 HTTP 服务；API server 重启不应重建 KV cache。
3. **多副本伸缩**：DP 时 API server 与 engine core 都按 DP 复制，请求可以落到任意
   engine core（多对多 ZMQ 拓扑）。若合并，复制粒度会被迫绑定。

代价也很真实：跨进程要序列化（msgpack），所有请求/输出都要过一遍 ZMQ；调试时
要同时看多个进程的日志；`SchedulerOutput` 这种大对象在多卡场景下会被广播多次。
第 7 章会具体讲消息格式与握手。

## 二、调度：没有 prefill 阶段，只有"补 token"

这是 V1 最反直觉、也最关键的设计。`Scheduler.schedule()` 开头的注释值得完整读：

```python
# NOTE(woosuk) on the scheduling algorithm:
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. num_tokens_with_spec =
# len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec.
```

### 2.1 一种账本：补 token

拆开看：

- 每个请求只有一个"欠账"：`num_tokens_with_spec - num_computed_tokens`。
  新请求欠整个 prompt；decode 中的请求欠 1 个（或投机解码的 k 个）。
- 每一步，调度器在 `max_num_batched_tokens` 的预算内给请求分配 token，直到预算用完
  或没有欠账可补。
- **分块预填充不是独立功能**：长 prompt 的欠账太大，一步补不完，自然被切成多步——
  这就是 chunked prefill。
- **前缀缓存也不是独立分支**：命中缓存后 `num_computed_tokens` 直接跳到命中长度，
  欠账变小。
- **投机解码同样只是欠账**：草稿 token 先记在 `num_tokens_with_spec` 里，验证后
  决定哪些算数。

一个机制统一三件事，这是 V1 相对 V0（有独立的 prefill/decode 调度）最大的简化。
代价是调度器必须精确维护每个请求的 token 账本，任何一处记账错误都会表现为
"输出重复/丢失/错位"——第 8 章会逐个字段核对。

### 2.2 产出物：只发差分

产出物是 `SchedulerOutput`（`vllm/v1/core/sched/output.py:245`），它把"这一步
要算什么"编码成几组数据：新建请求、续跑请求、缓存命中请求、每个请求分配到的
token 数、投机 token、要加载的 KV 连接器数据等。worker 不需要理解调度策略，
只按这张清单执行。

这里有一个容易被忽略的设计：worker 侧**缓存了请求数据**，所以每步只发差分。

```python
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
```

这解释了为什么多进程架构没有想象中那么贵：跨进程传的不是"完整请求"，而是
"新请求 + 老请求的增量"。代价是 worker 与 engine core 必须对请求缓存保持一致，
一旦某步消息丢失或乱序，worker 的缓存就会与调度器脱节——第 7 章讲 ZMQ 通道时
会回到这一点。

### 2.3 请求状态机

调度的对象是 `Request`，它有一个显式状态机（`vllm/v1/request.py:427-445`）：

```python
class RequestStatus(enum.IntEnum):
    """Status of a request."""

    WAITING = enum.auto()
    WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR = enum.auto()
    WAITING_FOR_REMOTE_KVS = enum.auto()
    WAITING_FOR_STREAMING_REQ = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    # Note: anything after PREEMPTED will be considered
    # as a finished status.
    FINISHED_STOPPED = enum.auto()
    ...
```

三个信息量很大的点：

1. "等待"被拆成四种：等结构化输出的 grammar 编译、等远端 KV（分离式部署）、
   等流式请求、普通等待。这说明"等待"不是单一原因，排查排队问题要先看子状态。
2. `PREEMPTED` 之后全是终态，`is_finished()` 直接用 `status > PREEMPTED` 判断——
   用枚举顺序编码语义，省掉一个集合判断。
3. 抢占是"回到等待重算"，不是"暂停后恢复"，所以它被放在 running 与 finished
   之间，而不是一个独立的暂停态。

## 三、PagedAttention：把 KV cache 变成页表

### 3.1 问题

如果每个请求独占一段连续显存并按最大长度预留，会有两种浪费：

- **内部碎片**：预留 8K 但只用 300 token，剩下的空着。
- **外部碎片**：请求长度不一，释放后留下的空洞无法被新请求利用。

SOSP'23 的 PagedAttention 借鉴操作系统分页：把 KV cache 切成固定大小的块
（如 16 个 token 一块），按需分配，物理上不连续，用块表索引。

### 3.2 三个部件

| 部件 | 作用 | 源码 |
|---|---|---|
| 块池 | 管理所有物理块的空闲/占用/引用计数 | `vllm/v1/core/block_pool.py:107` |
| KV 管理器 | 决定给哪个请求分配哪些块、命中哪些缓存块 | `vllm/v1/core/kv_cache_manager.py:132` |
| 块表 | GPU 上的 `int32[req, max_blocks]`，attention kernel 按它取 K/V | `vllm/v1/worker/gpu/block_table.py` |

一个 token 在 KV cache 中的物理位置是：

```text
slot = block_id * block_size + offset_in_block
```

- `block_id` 来自块表；
- `offset_in_block = position % block_size`；
- 这个 slot 号就是 kernel 写 K/V 的地址（第 9、12 章会给出真实张量形状）。

### 3.3 为什么这是 vLLM 的起点

因为它同时改善了三件事：显存利用率（碎片→按需）、批处理能力（更多请求同时驻留）、
前缀共享（块可以被多个请求引用）。后面所有优化——前缀缓存、copy-on-write、
KV 离载、分离式部署——都建立在这个块抽象上。第 9 章会讲透，这里只需要记住：
**PagedAttention 首先是数据结构与分配策略，kernel 只是消费者**。

## 四、前缀缓存：块哈希 + 引用计数

前缀缓存回答一个问题：两个请求的前缀完全相同时，KV 能不能只算一次？

vLLM 的做法（`docs/design/prefix_caching.md`）：给每个写满的块算一个哈希，
哈希的组成部分是

1. **父块哈希**（parent hash）：把前缀信息串起来；
2. **本块 token**：减少碰撞；
3. **额外键**（extra hashes）：LoRA id、多模态输入哈希、cache salt 等。

因为哈希包含父哈希，块的身份就等价于"从序列开头到本块末尾的完整前缀"。两个请求
只要某一块哈希相同，就说明它们在该块之前的全部 token 都相同，块可以直接复用，
引用计数 +1，不必重算。

好处是"免费加速"：多轮对话、few-shot 模板、系统提示词、代码补全都天然命中。
代价有三个：哈希计算与查表的 CPU 开销；块只有写满才能被缓存（尾部不满的块不能
复用）；缓存需要在显存紧张时按 LRU 淘汰，淘汰策略不当会让命中率骤降。这些细节
在第 9 章。

## 五、异步调度与 CUDA Graph：填掉三段空转

### 5.1 CPU 等 GPU：异步调度

同步流程是"调度 → 执行 → 拿结果 → 再调度"。GPU 执行时 CPU 在等，CPU 调度时
GPU 在等。异步调度（`vllm/v1/core/sched/async_scheduler.py`）让 CPU 在 GPU 执行
第 N 步时就把第 N+1 步排好，用**占位 token** 表示"这一步将要产出的 token"：

```python
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
request.num_output_placeholder_steps += 1
# Add placeholders for the new draft/spec tokens.
# We will update the actual spec token ids in the worker process.
request.spec_token_ids = spec_token_placeholders
```

风险是"预测失败"：如果第 N 步实际产出的 token 数与占位不符（例如请求被抢占、
结构化输出拒绝、投机 token 被拒），就要丢弃或修正。官方文档明确说，被抢占但仍有
输出在途的请求，输出通常会照常送达，只在"送达会破坏语义"时丢弃
（`docs/design/arch_overview.md` 的 Async Scheduling 一节）。

### 5.2 kernel launch 开销：CUDA Graph

decode 阶段每步只算一个 token，GPU 上 kernel 很多但每个都很短，launch 开销占比高。
CUDA Graph 把整段 kernel 序列录成图，之后一次 replay。难点是**图要求静态形状**，
而 batch 大小每步都在变，所以 vLLM 预捕获若干尺寸（如 1、2、4、8…），运行时把
实际 batch padding 到最近的已捕获尺寸。

更进一步是 `torch.compile` 的分段图（`vllm/compilation/piecewise_backend.py:86`）：
模型 forward 里 attention 是动态的（序列长度变化），不能整图编译，于是在 attention
处切开，两侧分别编译成静态图，中间动态执行。第 14 章讲。

padding 是有代价的，这点很容易被忽略：**多出来的空行同样走完整前向**，所以一步的
成本按"档位"而不是按真实 token 数付——9 条请求会按 16 条付；多出来的行采样后被
丢弃。档位越密浪费越少，但要捕获更多图、占更多显存。这就是"为什么要捕获
1/2/4/8… 而不是任意尺寸"的答案。

### 5.3 三段空转的账

| 空转 | 原因 | 手段 | 章节 |
|---|---|---|---|
| GPU 等 CPU | 调度/采样/序列化 | 异步调度、多进程、减少同步点 | 7、8 |
| GPU 等 launch | 小 kernel 太多 | CUDA Graph、编译融合 | 14 |
| CPU 等 GPU | 采样回传、阻塞调用 | 异步执行、pipeline | 7、12 |

## 六、四层执行栈：可替换的接缝

从"一个请求"到"一次 kernel"，中间有四层：

```text
Executor          怎么把模型调用发到 worker（单进程/多进程/Ray）
  └ Worker        哪个设备、权重怎么加载、显存怎么管
      └ ModelRunner   输入张量怎么组、graph 怎么选、采样怎么做
          └ AttentionBackend  用哪个 kernel 算 attention
```

每层都是一个"接缝"，换硬件或换优化时只动一层：

- 换硬件（CUDA→ROCm/CPU/TPU）：主要动 `platforms/` 与 `AttentionBackend`；
- 换并行方式（单机→多机 Ray）：动 `Executor`；
- 换 kernel（FlashAttention→FlashInfer）：动 `AttentionBackend` 与 selector；
- 换编译策略：动 `ModelRunner` 里的 graph 分派与 `compilation/`。

代价是抽象税：每层都要传配置（`VllmConfig` 贯穿始终）、都要处理动态形状、
都要为 CUDA Graph 留接口。读代码时你会频繁看到"为了图捕获/为了 TP"的补丁式
分支，这不是设计混乱，而是抽象与性能的折中。

第 11—13 章会逐层展开。这里只需要建立一个判断：**看到一个新需求，先定位它属于
哪一层**。比如"支持新的 attention kernel"属于最底层；"支持新的批处理策略"属于
调度器；"支持新的 API 协议"属于入口层。

## 七、这些设计的代价

把六个亮点列完，也要把账算清：

| 设计 | 代价（谁还账） |
|---|---|
| 多进程 | 序列化、调试难、启动慢 |
| token 预算调度 | 记账复杂，错误表现为输出错位 |
| 分页 KV | 块表间接寻址、kernel 更复杂 |
| 前缀缓存 | CPU 哈希开销、淘汰策略敏感 |
| 异步调度 | 占位预测失败要回滚 |
| CUDA Graph | 静态形状约束、显存占用增加 |

理解了这张表，你在第 3 章看端到端时序时就不会把"为什么这里要分两步/为什么要
拷贝"当成偶然。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `docs/design/arch_overview.md` | 352 行 | 进程模型、调度、引擎的官方说明 |
| `docs/design/paged_attention.md` | 507 行 | 分页 KV 的动机与设计 |
| `docs/design/prefix_caching.md` | 236 行 | 块哈希与前缀命中 |
| `vllm/v1/engine/core.py` | 3242 行 | 引擎循环；`step()` 在第 710 行 |
| `vllm/v1/core/sched/scheduler.py` | 4118 行 | token 预算调度；设计注释在 732 行起 |
| `vllm/v1/core/sched/async_scheduler.py` | 62 行 | 占位 token 与异步调度 |
| `vllm/v1/core/sched/output.py` | 366 行 | `SchedulerOutput`（第 245 行） |
| `vllm/v1/core/block_pool.py` | 961 行 | 块池（第 107 行）、`get_new_blocks`（第 681 行） |
| `vllm/v1/core/kv_cache_manager.py` | 1000 行 | 分配与命中（`allocate_slots` 第 428 行） |
| `vllm/v1/attention/selector.py` | 255 行 | 后端选择（`get_attn_backend` 第 111 行） |
| `vllm/compilation/piecewise_backend.py` | 379 行 | 分段图（`PiecewiseBackend` 第 86 行） |
| `vllm/v1/worker/gpu/model_runner.py` | 2683 行 | `execute_model` 第 1865 行 |

## 常见误读

**误读 1：连续批处理 = 把多个请求拼成一个 batch 跑完。**
实际：连续批处理是"每一步重新组批"，请求随到随走；一个请求可能在第 N 步被加入、
第 N+5 步被抢占、第 N+9 步重新加入。

**误读 2：前缀缓存需要显式开启"缓存模式"并预热。**
实际：默认就按块哈希自动复用；`--enable-prefix-caching` 之类的开关控制的是策略
细节（不同版本默认值不同，以源码为准）。也不需要预热——第一次请求自然把块写进
缓存。

**误读 3：CUDA Graph 一旦捕获就永远用同一张图。**
实际：按每步要算的**token 数**分档捕获（decode 下约等于 batch 大小），运行时
padding 到最近的档位；超出最大档位时回退到 eager。

**误读 4：异步调度让吞吐翻倍。**
实际：它主要隐藏 CPU 开销，适合 CPU 成为瓶颈的场景（小模型、高 QPS、复杂后处理）；
GPU 已经饱和时收益有限。

**误读 5：PagedAttention 的"页"越大越好（块越大，间接寻址越少）。**
实际：块越大，内部碎片越多、前缀缓存粒度越粗；块大小的默认值与取舍在第 9 章。

## 自测

**1.** 为什么 V1 调度器可以没有 prefill/decode 分支，却仍然能正确处理长 prompt？
用"欠账"解释。

<details><summary>参考答案</summary>

每个请求维护 `num_tokens_with_spec - num_computed_tokens` 的欠账；预算有限时长
prompt 的欠账一步补不完，就分多步补，等价于 chunked prefill；decode 请求的欠账
是 1（或投机 k），每步补 1。没有阶段，只有欠账。

</details>

**2.** 三个请求的前缀分别是 `[A,B,C]`、`[A,B,D]`、`[A,B,C,E]`，块大小 2。
哪些块可能被共享？为什么第 2 块不能直接共享？

<details><summary>参考答案</summary>

第 1 块（`[A,B]`）三者相同，可共享。第 2 块：请求 1 只有 `[C]`，**没写满，
根本不进缓存**；请求 2 的 `[D,?]` 与请求 3 的 `[C,E]` 内容不同，哈希也不同。
所以三者的第 2 块两两不可共享——前缀缓存只对"写满且哈希相同"的块生效。

</details>

**3.** 异步调度里的"占位 token"如果估错了（例如实际只产出 0 个 token），会发生什么？

<details><summary>参考答案</summary>

调度器按占位推进了账本，但实际输出少一个 token，需要在收到输出时修正/丢弃占位，
并回退相应的 `num_output_placeholders`；否则下一步的 token 会错位。官方文档说明
被抢占请求的在途输出通常仍会送达，只在语义不允许时丢弃。

</details>

**4.** 为什么 attention 被排除在 `torch.compile` 的整图之外？

<details><summary>参考答案</summary>

attention 的序列长度、KV 块布局、后端调用在运行时变化，无法静态化；整图编译会
反复重编译或直接失败。分段图在 attention 处切开，两侧静态编译，attention 动态
执行。

</details>

**5.** 一个"新硬件后端"的移植，主要动哪几层？为什么不是全部重写？

<details><summary>参考答案</summary>

主要动 `vllm/platforms/`（设备能力）、`AttentionBackend`（kernel 与 metadata）、
部分 native 层；`Executor`/`Worker` 与调度器基本不动，因为它们只依赖接口。
这就是四层接缝的价值。

</details>

**6.** 用一句话说明"进程拆分"和"异步调度"分别在优化什么。

<details><summary>参考答案</summary>

进程拆分优化的是并行度与故障隔离（让 HTTP、调度、执行同时进行）；异步调度优化的
是 CPU 与 GPU 之间的等待（用占位 token 让两边重叠）。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`：本章的主要二手来源。
- `docs/design/paged_attention.md`、`docs/design/prefix_caching.md`。
- `docs/design/multiprocessing.md`：进程间通信与 ZMQ 的选择理由。
- `docs/design/optimization_levels.md`：编译等级与图模式的取舍。
- 下一章：[第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)。
