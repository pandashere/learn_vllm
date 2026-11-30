# 第 16 章：投机解码

[第 8 章](../08-scheduler/README.md) 留下的伏笔在这里收：`schedule()` 里有一句
`num_tokens_with_spec = len(prompt) + len(output) + len(spec_token_ids)`，调度器
"补差额"的时候把草稿 token 也算成待计算的 token。为什么要为一个还没被确认的 token 分配
KV 槽位？[第 12 章](../12-model-runner/README.md) 里 `InputBatch` 的 query 长度为什么
可能是 `1 + k` 而不是 1？这两个问题是同一件事。

出发点是一个观察：**解码阶段是 memory-bound 的**。生成一个 token 要把全部权重从显存读
一遍，算力闲着、带宽用满。既然读一次的成本固定，就让这一次 forward 多算几个位置：先
"猜"后面 k 个 token（草稿，draft），再让目标模型（target model）一次 forward 把这 k+1 个
位置全算出来，逐个验证，接受前缀、丢弃后缀。听起来像"用质量换速度"，实际不是——
**标准的投机采样与直接用目标模型采样同分布**（§4.1）。所以本章分两半：工程（谁产草稿、
KV 怎么回滚）与那个必须成立的等式，以及哪些开关会把它破坏。

分工：[第 8 章](../08-scheduler/README.md) 的调度预算与抢占这里只讲它给投机留的字段；
[第 12 章](../12-model-runner/README.md) 的 `InputBatch` 剪枝这里只讲 `logits_indices` 为什么
被拉长；attention kernel 怎么处理 `k+1` 长度的 query 是
[第 13 章](../13-attention-backends/README.md)，这里当黑盒。源码锚点 `.vllm-src`，commit
`607c592b`（2026-11-30，0.34.x 开发版）。

## 本课定位

### 你将学会

- 用"每步接受 token 数 / 每步成本"推导加速比公式，说明 k 增大后收益为什么会饱和。
- 列出 `SpeculativeConfig` 的主要字段，说清 `method` 的合法取值来自源码哪几处 `Literal`。
- 分清"无草稿模型"（ngram / suffix / ngram_gpu）与"有草稿模型"（EAGLE / MTP / DFlash /
  DSpark / draft_model）两类提议器，指出各自的 `propose()` 落在哪个文件。
- 走通一次投机 step 的五个动作：产草稿、分配草稿位、target forward、拒收采样、回写回滚。
- 说明 `scheduled_spec_decode_tokens` 与 `num_scheduled_tokens` 在投机下的确切含义，以及
  `num_computed_tokens` 为什么先加后减。
- 指出本版本里"`SpecDecodeMetadata` 的语义"实际由哪些结构承载（`InputBatch` +
  `ModelRunnerOutput`），每个字段谁写谁读。
- 证明"贪心草稿 + 拒收采样"仍与目标分布同分布，指出 `synthetic` / `fly` 为何放弃它。
- 说清自适应验证如何按"期望接受 token 数 / 成本"选草稿预算。

### 前置知识

- [第 8 章 调度器](../08-scheduler/README.md)：`num_scheduled_tokens`、
  `num_computed_tokens`、`num_output_placeholders` 的语义。
- [第 12 章 GPU ModelRunner](../12-model-runner/README.md)：`logits_indices`、`query_start_loc`、
  CUDA Graph 的 padding。
- [第 9 章 KV cache](../09-kv-cache/README.md)：只需"槽位号由位置算出"；外加概率论基础
  （重要性采样、全变差距离、`softmax(logits - logsumexp)`）。

### 本章不深入

draft 模型的网络结构（EAGLE-3 的 aux hidden states、DFlash 的非因果 attention）→
[第 15 章](../15-model-layers/README.md)；验证 kernel 的 Triton 调优 → 只讲算法；投机与 P/D
分离 → [第 19 章](../19-disaggregated-kv/README.md)；指标口径 →
[第 20 章](../20-performance-observability/README.md)；与结构化输出的联合约束 →
[第 17 章](../17-structured-output/README.md)。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 草稿模型 | draft model | 猜后续 token 的便宜模型或头 | `vllm/config/speculative.py:450-452` |
| 目标模型 | target model | 真正决定输出的模型，负责验证 | `vllm/config/speculative.py:559-560` |
| 草稿 token | draft token | 候选 token，可能被拒 | `vllm/v1/core/sched/output.py:261-264` |
| 草稿长度 | `num_speculative_tokens` | 每步提几个草稿，记为 k | `vllm/config/speculative.py:447` |
| 接受率 | acceptance rate α | 某一位草稿被接受的概率 | `vllm/v1/spec_decode/metrics.py:23-33` |
| bonus token | bonus token | 草稿全被接受后目标模型多送的一个 | `vllm/v1/worker/gpu/input_batch.py:485` |
| 拒收采样 | rejection sampling | 用比值 `p/q` 判定接受 | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:520` |
| 残差分布 | residual distribution | `max(p - q, 0)` 归一化后的分布 | 同上 `rejection_sampler_utils.py:980-1003` |

## 一、模块总览：它在系统里的位置

投机代码散在四处，各做一件事：

```text
配置层      vllm/config/speculative.py            SpeculativeConfig + 方法枚举
方法注册表  vllm/v1/worker/gpu/spec_decode/speculator_config.py
                    _CONFIG_BY_METHOD[method] -> SpeculatorConfig 子类
提议器      vllm/v1/worker/gpu/spec_decode/<method>/speculator.py   propose()
验证        vllm/v1/worker/gpu/spec_decode/rejection_sampler.py     RejectionSampler
                    └─ rejection_sampler_utils.py  _rejection/_resample kernel
记账        vllm/v1/core/sched/scheduler.py   update_from_output / update_draft_token_ids
            vllm/v1/worker/gpu/input_batch.py post_update
```

它只负责产草稿、验证草稿、抹平账本——不决定放哪些请求（第 8 章）、不实现 attention（第 13
章）、不做 detokenize（第 10 章）。一个最容易忽略的时序事实：`sample_tokens()` 在采完这一步
后**顺手**调 `speculator.propose()` 把下一轮草稿算出来，`EngineCore` 取走交给调度器，调度器
在下一步 `schedule()` 时塞进 `scheduled_spec_decode_tokens`：**草稿永远提前一步算好。**

### 1.1 收益模型：为什么能快

设 k 为草稿数，α 为逐位置（per-position）接受率（为写出闭式假设各位独立同分布；真实模型里
它随位置衰减，见 `SpecDecodingStats.num_accepted_tokens_per_pos`），`t_d` 为生成一个草稿
token 的耗时，`t_v(k+1)` 为一次验证 forward 的耗时。

一步产出 token 数 `A` 的期望是"接受 i 个草稿"对 i 求和，再加末尾 bonus：

```text
E[A] = 1 + α + α² + … + α^k = (1 - α^(k+1)) / (1 - α)          (α ≠ 1)
```

一步成本近似 `t_v(k+1) + k·t_d`。解码是 memory-bound，故 `t_v(k+1) ≈ t_v(1)`。令
`ρ = t_d / t_v(1)`：

```text
S(k) = E[A] / (1 + k·ρ) = [(1 - α^(k+1)) / (1 - α)] / (1 + k·ρ)
```

三件事从式子里读出来：

1. **α 决定上限**。k→∞ 时 `E[A] → 1/(1-α)`。α=0.6 的天花板 2.5，α=0.9 是 10。
2. **k 增大后分子指数饱和、分母线性涨**。`k*` 随 `1/ρ` 走：草稿极便宜（n-gram 查表）时
   `k*` 大，草稿与 target 同量级（`ρ≈1`）时 `k*` 只有 2—4。
3. **`t_v(k+1) ≈ t_v(1)` 只在 k 不大时成立**：k+1 个 query 共享权重读取，但 attention 与
   MLP 的算力随 k 线性涨，k 大到成瓶颈时加速比提前见顶。

代入一组具体数字（`t_v(1) = 12 ms`、`t_d = 1.5 ms` → `ρ = 0.125`、α = 0.75，即算例取
`vllm bench` 上常见的一档），`S(k)` 随 k 的变化是：

| k | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| `E[A]` | 1.75 | 2.31 | 2.73 | 3.05 | 3.29 | 3.47 | 3.70 |
| `1 + kρ` | 1.13 | 1.25 | 1.38 | 1.50 | 1.63 | 1.75 | 2.00 |
| `S(k)` | 1.56 | 1.85 | 1.99 | **2.03** | 2.02 | 1.98 | 1.85 |

最优点在 k = 4（2.03×），再往上加草稿只赚到 `E[A]` 的小数点后两位，却要多付一份 `ρ`。
这张表就是"k 不是越大越好"的量化版本：从 k=4 加到 k=8，`E[A]` 只从 3.05 涨到 3.70
（+21%），成本却从 1.5 涨到 2.0（+33%）。

默认值来自各方法的 `configure()`，例如 suffix 默认
`min(8, suffix_decoding_max_tree_depth)`
（`vllm/v1/worker/gpu/spec_decode/suffix/config.py:24-31`）。α 是可测量的：
`SpecDecodingStats` 每步累加 `num_draft_tokens` / `num_accepted_tokens` 并分位置记
`num_accepted_tokens_per_pos`，第 i 位接受率由相邻前缀计数相除得到。§4.5 的自适应验证就
拿逐位置信度当输入。

## 二、关键数据结构

### 2.1 `SpeculativeConfig`

`vllm/config/speculative.py:441-481`

```python
class SpeculativeConfig:
    """Configuration for speculative decoding."""

    num_speculative_tokens: int = Field(default=None, gt=0)  # type: ignore[assignment]
    """The number of speculative tokens, if provided. It will default to the
    number in the draft model config if present, otherwise, it is required."""
    model: str | None = None
    """The name of the draft model, eagle head, or additional weights, if
    provided."""
    subfolder: str | None = None
    """…
    this subfolder is downloaded from the Hugging Face Hub. Cannot be combined
    with `model`. …"""
    # …
    draft_tensor_parallel_size: int | None = Field(default=None, ge=1)
    """The degree of the tensor parallelism for the draft model. Can only be 1
    or the same as the target model's tensor parallel size."""
```

三个字段容易被混填。`model` 与 `subfolder` **互斥**（docstring 明写 "Cannot be combined
with `model`"）：`model` 指外部仓库（走 `--spec-model`），`subfolder` 指"draft checkpoint 就
打在目标模型仓库里"那类，只下载该子目录。都不给时按方法名去目标模型的同名子目录找
（`<model>/<method>/`）。CLI 上三者都从同一个 JSON 注入（`--speculative-config` / `-sc`，
短横线会转成下划线，见 `vllm/engine/arg_utils.py:2146-2163`），所以 EAGLE-3 的典型写法是：

```text
vllm serve meta-llama/Llama-3.3-70B-Instruct \
  -sc '{"method": "eagle3", "subfolder": "eagle3", "num_speculative_tokens": 3}'
```

`method` 与 `model` 都给时会交叉校验（"`mtp` requires an MTP draft, and `draft_model`
rejects one"）；填错通常是配置期 `ValueError`，不是运行到一半才发现。
`draft_tensor_parallel_size` 只能是 1 或等于目标 TP（`speculative.py:1680-1703` 强制）：
TP 不同则权重切分与通信域都对不上。

### 2.2 方法枚举与实际支持的方法

`vllm/config/speculative.py:113-121`

```python
SpeculativeMethod = Literal[
    "ngram",
    "draft_model",
    "dfly",
    "suffix",
    EagleModelTypes,
    NgramGPUTypes,
    DSparkModelTypes,
]
```

其中 `EagleModelTypes`（110-112 行）= `"eagle" | "eagle3" | "extract_hidden_states" |
MTPModelTypes | DFlashModelTypes`；`NgramGPUTypes = Literal["ngram_gpu"]`；
`DFlashModelTypes = Literal["dflash"]`；`DSparkModelTypes = Literal["dspark"]`。
`MTPModelTypes`（76-107 行）有 30 个成员（含通用名 `"mtp"`），从 `"deepseek_mtp"`、
`"qwen3_next_mtp"` 到 `"glm5_next_mtp"`，都是"模型自带 MTP 头"这一族的型号名。

方法名到实现的映射：

`vllm/v1/worker/gpu/spec_decode/speculator_config.py:359-373`

```python
_CONFIG_BY_METHOD: dict[str, str] = {
    "extract_hidden_states": _builtin(
        "extract_hidden_states_config", "ExtractHiddenStatesSpeculatorConfig"
    ),
    "draft_model": _builtin("standalone_ar.config", "StandaloneARSpeculatorConfig"),
    "ngram": _builtin("ngram.config", "NgramSpeculatorConfig"),
    "ngram_gpu": _builtin("ngram.config", "NgramGPUSpeculatorConfig"),
    "suffix": _builtin("suffix.config", "SuffixSpeculatorConfig"),
    "eagle": _builtin("eagle.config", "EagleSpeculatorConfig"),
    "eagle3": _builtin("eagle.config", "Eagle3SpeculatorConfig"),
    "mtp": _builtin("mtp.config", "MTPSpeculatorConfig"),
    "dflash": _builtin("dflash.config", "DFlashSpeculatorConfig"),
    "dspark": _builtin("dspark.config", "DSparkSpeculatorConfig"),
    "dfly": _builtin("dfly.config", "DFlySpeculatorConfig"),
}
```

表里只有 11 个 key，而把 `SpeculativeMethod` 的 `Literal` 分支展开后是 **40** 个取值：单列
6 个（`ngram` / `ngram_gpu` / `draft_model` / `dfly` / `suffix` / `dspark`）、`dflash` 1 个、
`eagle` / `eagle3` / `extract_hidden_states` 3 个、MTP 族 30 个（含 `mtp` 本身）。方法名与
实现是**多对一**的：
`MTPModelTypes` 那 29 个型号统一走 `mtp`，再由 `_CONFIG_BY_TARGET_MODEL_TYPE`（377-386 行）
按目标模型的 `model_type` 二级分派；`ngram` 与 `ngram_gpu` 指向同一模块的两个类，`suffix`
的实现则在 `suffix/speculator.py`。

### 2.3 `Request` 与 `SchedulerOutput` 上的投机字段

| 字段 | 位置 | 谁写 | 谁读 | 含义 |
|---|---|---|---|---|
| `spec_token_ids` | `vllm/v1/request.py:195` | `update_draft_token_ids()` | `schedule()` | 待验证草稿；被调度后清空 |
| `num_tokens_with_spec` | `vllm/v1/request.py:342-343` | 由 `spec_token_ids` 派生 | `schedule()` | `all_token_ids + 草稿` 长度 |
| `scheduled_spec_decode_tokens` | `vllm/v1/core/sched/output.py:261-264` | `schedule()` | worker、结构化输出 | 本步要验证的草稿 |
| `num_spec_tokens_to_schedule` | `vllm/v1/core/sched/output.py:329` | `schedule()` | `propose()` | 本步该提多少草稿（动态 k 时改小） |
| `skip_drafts` | `vllm/v1/core/sched/output.py:333-335` | `schedule()` | worker | 没有请求能用上草稿，可跳过提议 |

`scheduled_spec_decode_tokens` 注释只有两行，但带着一个不变量：**它的长度必须等于这一步
为该请求多算的 token 数**——因为 KV 槽位与 logits 行数都按 `num_scheduled_tokens` 开（§3.2、
§3.3），少一个就整体错位。填它的代码：

`vllm/v1/core/sched/scheduler.py:1027-1043`

```python
            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []
```

这里的 `num_new_tokens` 是**截断之后**的值。它先取一个上界（842-846 行）：

```text
U = num_tokens_with_spec + num_output_placeholders − num_computed_tokens
```

再被三处 `min` 砍（849-860 行）：`token_budget`、`input_budget − draft_slots`、以及
`max_model_len − num_computed_tokens − num_sampled_tokens_per_step`。把 `num_new_tokens = U − c`
（c 是被砍掉的 token 数）代进 `schedule()` 里那个减法：

```text
num_new_tokens + computed − num_tokens − placeholders
  = (U − c) + computed − num_tokens − placeholders
  = len(spec_token_ids) − c            （因为 U − num_tokens − placeholders = len(spec)）
```

所以它恒等于"`len(spec)` 减去被预算砍掉的那部分"，只有 c = 0 时才等于 k。这就是 1037-1038
行截断草稿的依据；被截掉的草稿作废，下次 `propose()` 重算。c 甚至可能超过 `len(spec)`（预填充
块、异步占位符场景），这时上式 ≤ 0，靠 1035 行的 `if num_scheduled_spec_tokens > 0` 兜住——
本步不给该请求排草稿。

`draft_slots` 是第三份额度，在 `scheduler.py:760` 取
`spec.max_num_new_slots_for_drafting`：**每个被调度的请求要从输入预算里额外扣掉的草稿位**。
它由具体提议器决定（`vllm/v1/worker/gpu/spec_decode/speculator_config.py:167-169` 默认 0；
`standalone_ar/config.py:24-27` 的自回归草稿模型返回 1，因为它的输入要多留一个未切片的
token）。它只压 `input_budget` 这一项，**不会**自己改 `num_scheduled_tokens`；但一旦
`input_budget − draft_slots` 成为三处 `min` 里最小的那个，c > 0，被砍的通常是序列尾部的
草稿位（decode 请求的草稿正排在末尾），这一步的 k+1 才会变小。

## 三、主流程逐步拆解

### 3.1 步骤零：上一步末尾产出草稿

`vllm/v1/worker/gpu/model_runner.py:2435-2458`

```python
            with self.draft_context():
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    # … last_sampled / next_prefill_tokens / temperature / seeds
                    num_speculative_tokens=num_spec_tokens,
                )
            # … pcp_manager.sync_drafts()
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

参数里有 `num_sampled` 与 `num_rejected`——提议器要知道**上一步真的接受了几个**，好从被
接受的位置往后猜。`-1` 填充无效槽位是重要约定：`-1` 在验证时被当作"必然被拒"的占位，故
填充值不影响正确性，只影响效率。

草稿经 `DraftTokensHandler` 异步拷回主机、由 `EngineCore` 取走：

`vllm/v1/engine/core.py:765-771`

```python
    def post_step(self, model_executed: bool) -> None:
        # When using async scheduling we can't get draft token ids in advance,
        # so we update draft token ids in the worker process and don't
        # need to update draft token ids here.
        if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
            draft_token_ids = self.model_executor.take_draft_token_ids()
            if draft_token_ids is not None:
                self.scheduler.update_draft_token_ids(draft_token_ids)
```

### 3.2 步骤一：调度器把草稿算成"待计算的 token"

`vllm/v1/core/sched/scheduler.py:1920-1934`

```python
    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # …
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
```

第 3 条是关键：调度器**乐观**地把 k 个草稿位算成已计算，否则下一步 `schedule()` 会把同样的
位置再算一遍；错了等 `update_from_output()` 回滚（§3.5）。这种"先假定成功、失败再退"与
异步调度的占位 token 同源。KV 分配跟着受益：`allocate_slots(request,
num_tokens_past_hit, ...)`（`scheduler.py:1518-1525`）拿到的就是要算的 token 数，其中已含
草稿位——**k 个草稿位置的 slot 随正常分配一起拿到**，没有独立的"draft KV"路径。

（`num_tokens_past_hit` = 本步要算的 token 里"超出前缀缓存命中部分"的数量。命中前缀的 token
不需要新块，草稿位永远是未命中的新 token，所以它们全额进这个计数。）

### 3.3 步骤二：target forward 一次算出 k+1 行 logits

验证的前提是目标模型在这 k+1 个位置上都算过，靠把 query 长度拉到 `k+1` 实现：
`logits_indices` 由 `combine_sampled_and_draft_tokens()` 生成，每请求预留 `k +
num_bonus_tokens` 行（`vllm/v1/worker/gpu/model_runner.py:1616-1624`）。

为什么一次 forward 就能拿到 k+1 个**都正确**的 logits？因为因果 mask 让这 k+1 行互不依赖：
位置 t 的输出只依赖 ≤ t 的输入，所以把 `[已接受前缀, d1…dk]` 拼成一个长度 k+1 的 query 喂进去，
等价于做了一次小 prefill；第 i 行 logits 正是"给定 d1…d_{i−1} 之后对第 i 个位置的预测"，
恰好是验证 d_i 需要的东西。这也解释了为什么不能复用上一次 decode 的那一行 logits——那时上下文
只到 d0，看不到 d1…d_{i−1}。

不显眼但影响很大：**草稿 forward 的输入长度对齐目标模型的 query 长度**，不裁到"实际接受数"。

`vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:142-147`

```python
        # NOTE(woosuk): To avoid CPU-GPU synchronization without CPU knowing the
        # number of rejected tokens, we maintain the size of input_ids and
        # hidden_states the same as the target model's. This means, we pad each
        # request's query length to include any rejected positions. By doing so,
        # we can also reuse the attention metadata (e.g., query_start_loc,
        # seq_lens) of the target model.
```

一句话：**接受数是 GPU 才知道的量**。按它裁剪就要先拷回 CPU，一步一次同步，几十微秒没了；
padding 反而免费，因为 attention metadata 可整个复用。这是"用算力换同步"，也是[第 12 章](../12-model-runner/README.md) 里 CUDA Graph 能覆盖投机
路径的原因（形状固定）。

### 3.4 步骤三：拒收采样

核心在 `_rejection_kernel`：一个请求一个 program，在请求内顺序扫 k 个草稿位，三个分支
（贪心 / 块验证 / 标准）。**贪心**：温度 0 时接受条件即"草稿等于目标 argmax"。

下面的片段里 `SYNTHETIC_MODE` / `synthetic_conditional_rates_ptr` 是**压测专用**分支，先忽略；
它为什么破坏分布等价放在 §4.2。

`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:617-635`

```python
            if is_greedy:
                # Greedy sampling. Accept IFF draft matches target argmax.
                # NOTE: Target argmax is stored directly so that resampling
                # can be skipped upon rejection.
                target_argmax = _compute_global_target_argmax(
                    target_local_max_ptr,   # … 与 target_local_argmax / sumexp 指针
                    target_local_max_stride,
                    target_local_argmax_ptr,
                    target_local_argmax_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_argmax == draft_sampled
                accepted &= is_valid_draft
```

`accepted &= is_valid_draft` 把 `-1` 占位并进同一条判定，省掉一条分支。拒绝时也不用重采样
——目标 argmax 已经算出来了（619-620 行注释）。

**标准**：温度大于 0 时按概率比接受。

`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:710-716`

```python
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    # Probability ratio test: p(x) > u * q(x)
                    # Equivalent log form: log_p(x) > log(u) + log_q(x)
                    accepted = target_logprob > tl.log(u) + draft_logprob
```

其中 `u ~ U(0,1)`，`p`/`q` 是目标与草稿分布（都在 temperature / top-k / top-p 之后，见
`rejection_sampler.py:264-286` 的 `apply_sampling_params`）。这是 `u ≤ p(x)/q(x)` 的对数
形式，§4.1 那个等式的一半。另一半：拒绝后必须从残差 `max(p-q,0)` 归一化后采样。

`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:980-991`

```python
        # Compute the residual:
        #   r(x) = max(p(x) - q(x), 0)
        # Gumbel sampling needs logits, so we compute it in log space:
        #   log(r(x)) = log(max(exp(log_p(x)) - exp(log_q(x)), 0))
        # The more numerically stable form is:
        #   log(max(exp(a) - exp(b), 0)) = a + log(max(1 - exp(b - a), 0))
        ratio = tl.exp(draft_log_probs - target_log_probs)
        residual_logits = tl.where(
            ratio < 1.0,
            target_log_probs + tldevice.log1p(-ratio),
            float("-inf"),
        ).to(tl.float32)
```

`ratio ≥ 1` 的位置残差为零 → `-inf`；否则用 `log1p(-ratio)` 避免 `exp(a)-exp(b)` 在 a、b
接近时丢精度。这段是"为什么必须上 kernel"的直接理由：整个词表逐元素，每步每请求一次。

贪心草稿（`draft_sample_method="greedy"`，默认）走另一分支：把草稿分布当 one-hot，残差
退化成"目标分布把被拒 token 挖掉"——`residual_logits = where(block !=
rejected_draft_token, target_logits, -inf)`（同文件 992-1003 行）。§4.1 会证明这对 one-hot
的 q 仍给出精确的 p。

### 3.5 步骤四：回写账本（GPU 与 CPU 各记一次）

worker 侧改 GPU 上的 `num_computed_tokens`：

`vllm/v1/worker/gpu/input_batch.py:628-633`

```python
    num_rejected = tl.load(num_rejected_ptr + req_id)

    computed_delta = query_len - num_rejected
    if computed_delta != 0:
        num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
        tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta)
```

`query_len` 是真正跑了的位置数（`k+1`），`num_rejected` 是被拒草稿数（`k-m`），增量是
`m+1`。**被拒位置的 KV 不删、不释放**：它们落在同一批块里，槽位号由位置算出，下一步从这里
重写就覆盖了——"回滚是记账而非释放"。调度器侧做同一笔账的镜像，并算出计数给指标：

`vllm/v1/core/sched/scheduler.py:2516-2527`

```python
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = len(scheduled_spec_token_ids) - num_accepted
                # Rejections roll back num_computed_tokens (and, under async
                # scheduling, num_output_placeholders, which covers the spec
                # tokens). A stale rejection count predates the preemption
                # rollback and must not apply.
                if not output_is_stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected
```

`num_sampled` 是"每步必采的 token 数"（AR 为 1，pooling / diffusion 为 0，见
`scheduler.py:171-180`），故 `len(generated_token_ids) - num_sampled` 就是从草稿白赚的部分。

**两本账的净效果相同，但记法不同**：

| | 调度器（CPU，Python int） | worker（GPU 缓冲） |
|---|---|---|
| 何时 | 调度时 `_update_after_schedule`；出结果后 `update_from_output` | 采样完 `post_update` |
| 怎么记 | 先 **+ (k+1)**，再 **− (k−m)** | 一次 **+ (m+1)** |
| 净增 | `(k+1) − (k−m) = m+1` | `(k+1) − (k−m) = m+1` |

差别来自动机：调度器必须**乐观预支**才能让下一步的 `schedule()` 不再重复算这些位置（§3.2），
所以它先把草稿位当成已计算，事后按真实的拒绝数修正；worker 是**事后记账**，它手上已经有
`num_rejected`，一次加到位即可。**两个计数器不是同一个变量**——这是排查投机 bug 第一个该看
的地方：任何一侧漏减/漏加，都会表现为"调度器认为的已生成文本"与"模型实际读到的上下文"分叉。

### 3.6 时序图

```text
  Scheduler (CPU)                        Worker (GPU)
  ──────────────────────────────────────────────────────────────────────
  step N-1 末尾
    post_step() 取回草稿 ◄────────────  sample_tokens(): 采样 → postprocess
    update_draft_token_ids()              → speculator.propose() → draft[k]
    request.spec_token_ids = [d1..dk]   （草稿 D2H 异步拷贝）
  step N
    schedule(): num_scheduled_tokens[req]=k+1 ──►
      scheduled_spec_decode_tokens=[d1..dk]     execute_model(): q 长度 k+1 → k+1 行 logits
      allocate_slots(k+1 个位置)                sample_tokens():
                                                  rejection_sampler(logits, draft)
                                                    i=1..k 逐位接受；末位 bonus / 残差重采样
                                                post_update(): computed += (k+1)-rej
    update_from_output() ◄───────────  ModelRunnerOutput
      num_accepted=m, num_rejected=k-m    sampled[0..m] + bonus
      num_computed_tokens -= (k-m)        num_drafted / num_verified
      accept_tokens(grammar) → EngineCoreOutputs（m+1 个 token）
```

### 3.7 一次投机 step 的 token / KV 账本

以 k=5、实际接受 m=2 为例（`num_sampled_tokens_per_step = 1`）：

| 时刻 | `num_computed_tokens` | 本步产出 token | KV 有效行 | 记账动作 |
|---|---|---|---|---|
| 调度前 | T | — | T | — |
| `_update_after_schedule` 后 | T+6 | 0 | T（6 槽已分配未写） | `scheduler.py:1933` 加 6 |
| forward 后 | T+6 | 6 行 logits | 写 6 行（后 3 行是脏的） | — |
| 验证结果 | T+6 | 3（d1、d2、bonus） | 前 3 行有效 | 拒 d3—d5 |
| worker `post_update` | T+3 | — | — | 一次 `+ (m+1) = 3` |
| scheduler `update_from_output` | T+3 | 3 | 后 3 行下次覆盖 | 先 +6、再 `− (k−m) = 3` |
| 下一步 `allocate_slots` | T+3 起 | — | 从 T+3 起要新槽 | 脏行不单独回收 |

三件容易困惑的事：

1. **`num_scheduled_tokens` 含草稿**，所以 `total_num_scheduled_tokens` 会大于"实际产出的
   token 数"，监控面板上两者对不上是正常的。
2. **KV 槽位按最坏情况分配**：被拒位置在块内形成"洞"，但洞不需回收，会被下次写覆盖；代价
   是瞬时 KV 占用偏高，这就是 `_spec_decode_step_blocks`（`scheduler.py:403-411`）的由来。
3. **产出 token 数 = m+1**：bonus 是目标模型在第 k+1 个位置自己采的，m=k 时一步出 k+1 个。

## 四、实现细节与设计取舍

### 4.1 正确性：分布等价的证明要点

命题：设目标分布 `p`、草稿分布 `q`，按"以 `min(1, p(x)/q(x))` 接受、拒绝后从
`r(x) ∝ max(p(x)-q(x), 0)` 采样"产出的 `X` 满足 `P(X=x) = p(x)`。两行即可：

```text
P(X = x) = q(x)·min(1, p(x)/q(x)) + P(拒绝)·r(x)
```

第一项 = `q(x)·min(1, p/q) = min(q(x), p(x))`（草稿采到 x 且被接受）。

第二项要把 `P(拒绝)` 算出来。用 `Σ_y q(y) = 1` 逐步展开：

```text
P(拒绝) = 1 − Σ_y min(q(y), p(y))
        = Σ_y q(y) − Σ_y min(q(y), p(y))
        = Σ_y max(q(y) − p(y), 0)          （逐项 q − min(q,p) = max(q−p,0)）
        = Σ_y max(p(y) − q(y), 0)          （见下一行）
```

最后一步用了"两边和为 1"：`Σ_y (q−p) = 0`，而 `max(a,0) − max(−a,0) = a` 逐项成立并求和，
得到 `Σmax(q−p,0) = Σmax(p−q,0)`。这正是 `r(x)` 的归一化分母，所以第二项 =
`max(p(x)−q(x), 0)`。

相加：`min(q,p) + max(p−q,0) = p`。多步串联也对：第 i+1 步的条件分布 `p(·|已接受前缀)` 与
"直接用 p 逐 token 采到该前缀"相同——归纳即可。这解释了为什么验证必须**从左到右、遇到第一个
拒绝就停**：后面位置的条件分布建立在"前面都被接受"之上。

**贪心草稿为什么也精确**：`q` 是 argmax 处的 one-hot。第一项在 `x=a` 时是 `p(a)`、其他 x
为 0；第二项在 `x=a` 时为 `max(p(a)-1,0)=0`、其他 x 为 `p(x)`。加起来正好 `p`。代码把它
写成 `draft_logprob = 0` 加 `accepted = target_logprob > log(u)`，等价于以概率 `p(a)` 接受。

### 4.2 破坏等价性的开关

- `rejection_sample_method="synthetic"`（`speculative.py:605-612`）：按预设的逐位无条件接受
  率接受草稿，绕开 `p/q` 比值。**产出分布不是 p**。
- `rejection_sample_method="fly"`（同段 docstring）：FLy 的"有损、熵门控延迟窗口"，在高熵
  位置把拒绝推迟一个窗口再判，注释直接写 `lossy`。

合法取值是 `Literal["standard", "synthetic", "block", "fly"]`（`speculative.py:122`）。
`"block"`（Sun et al. 2024）是精确的另一种实现，把草稿块当整体做一次联合检验
（`rejection_sampler_utils.py:645-679`）。默认 `"standard"`。另有一处容易误判的差异：draft
与 target 词表不一致时无法做比值检验，`SpeculatorConfig.draft_has_own_vocab` 显式声明并
要求词表一致（`speculator_config.py:63-65`）——这是拒绝服务，不是近似。

### 4.3 草稿生成：两条路线

**路线一：不跑草稿模型，纯查表**（`ngram` / `ngram_gpu` / `suffix`）。

`vllm/v1/worker/gpu/spec_decode/ngram/speculator.py:233-240`

```python
        num_reqs = input_batch.num_reqs
        if dummy_run:
            return self.drafts[:num_reqs]

        req_states = self.req_states
        token_ids = req_states.all_token_ids.gpu
        idx_mapping = input_batch.idx_mapping
```

背后两个 Triton kernel：`_ngram_scan_kernel` 找"最长 n（n ∈ [prompt_lookup_min,
prompt_lookup_max]）后缀匹配 + 最右出现位置"，把 `(n, pos)` 打包成一个 int64 让一次 `max`
得到字典序最优（84-92 行）；`_ngram_finalize_kernel` 再从匹配位置往后 gather k 个 token。
`suffix` 是增强版：加跨请求语料与变长匹配（`suffix/speculator.py:4-19`）。这类方法的 α 靠
输入文本自身的重复性（代码补全、摘要、多轮复述），自由创作时接近零；但 `ρ ≈ 0`，k 可开大。

**路线二：跑草稿模型**（`eagle` / `eagle3` / `mtp` / `dflash` / `dspark` / `draft_model`），
共同基类 `DraftModelSpeculator`。`propose()` 做三件事：给草稿模型建自己的 attention
metadata（能复用就复用，§3.3）、跑一次 prefill 把 target hidden states 喂进去、逐步
decode。EAGLE 系是**自回归**的——第 i 个草稿依赖第 i-1 个
（`autoregressive/speculator.py:227-275` 的 `for step in range(1,
num_speculative_steps)`），k 大时草稿成本线性涨。DFlash / DSpark 走"并行草稿"：一次
forward 出全部 k 个位置，再用轻量顺序头注入块内依赖（`dspark/speculator.py:4-24` 的模块
docstring 列了两条与 DFlash 的差别）。这条路线把 `ρ` 压低，同样 α 下能吃更大的 k。

### 4.4 logits 分块：1GB 的硬上限

标准分支要做 `p - q`，中间结果是 fp32 的 `[num_logits, V]`。词表 128K、500 行 logits 就是
256MB，再大就爆。代码按字节反推块大小：

`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:31-50`

```python
# Cap on the FP32 target-logits buffer materialized by apply_sampling_params.
# TODO(mgoin): Chunking is a workaround. The rejection kernels already upcast
# per vocab block on load and apply ops like temperature and gumbel, so folding
# sampling-param application into those kernels would remove this buffer and
# its traffic entirely.
MAX_CHUNK_BYTES = 2**30  # 1GB
_FP32_BYTES = 4


def get_max_chunk_logits(vocab_size: int) -> int:
    """Largest number of logits rows one verification chunk may hold."""
    return max(1, MAX_CHUNK_BYTES // (vocab_size * _FP32_BYTES))
```

`TODO(mgoin)` 承认这是临时方案。切块不切碎请求（`_iter_request_chunks` 只按请求边界切，
`rejection_sampler.py:53-68`），因为一个请求的 k+1 行必须一起验证；这也是 §4.5 给"总
logits 行数"设上限的原因：保证压缩后的批装得进一个块。

### 4.5 自适应验证：按"期望接受 / 成本"选预算

`AdaptiveVerificationManager.get_num_tokens()` 每步给调度器一个"本步总 token 数"（含
草稿），调度器据此改 `num_spec_tokens_to_schedule`：

`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:453-471`

```python
        costs = (
            draft_cost_ms[len(req_ids)]
            + verify_cost_ms[
                num_non_draft_tokens_total : num_non_draft_tokens_total
                + max_draft_budget + 1
            ]
        )
        …
        draft_budget = int(np.argmax(num_tokens_to_estimated_accepted_tokens / costs))
        # Rank-local confidences must not select different TP execution sizes.
        draft_budget = get_tp_group().broadcast_object(draft_budget, src=0)
```

分子是"预计能拿到的 token 数"：把每个（请求，位置）槽位的**存活概率**（逐位置置信度的
累乘）从大到小排序，取前 B 个做累积和（429-452 行）。分母是草稿成本 + 验证成本，两张表在
启动时按尺寸采样得到（`build_cost_tables_from_curves()`，163-211 行；CUDA Graph 覆盖范围
内是阶跃函数、之外是插值）。取比值最大的 B——这是 §1.1 的 `S(k)` 在真实成本曲线上的数值
版，只是优化变量从 k 换成"全局草稿槽位数"。三个细节：按存活概率排序（接受是前缀性质，槽位
价值是累乘）；`argmax` 结果必须 `broadcast_object(src=0)`（各 rank 置信度有微小差异，不广播
会选到不同执行尺寸，collective 死锁）；只在 `method="dspark"` 可用（`speculative.py:628-630`）。

其他方法拿不到这条在线预算，k 由各自的 `configure()` 给静态默认值：suffix 是
`min(8, suffix_decoding_max_tree_depth)`（`suffix/config.py:24-31`），MTP 系按 draft 配置里
的 `n_predict`（`speculator_config.py:333-352`），ngram 走 `num_speculative_tokens` 本身。

置信度来自 `OnlineAcceptanceEstimator`（`acceptance_estimator.py`）：把置信度当特征在线拟合
logistic 回归（`_accumulate_kernel` 攒正规方程的 `XᵀWX`、`Xᵀr`），冷启动系数
`_INIT_SLOPE = 0.5`、`_INIT_BIAS = -0.2` 是跨多个模型拟合的中位数（11-18 行注释）。

不想在线学习时有静态方案：`num_speculative_tokens_per_batch_size`
（`speculative.py:564-570`）每项 `(range_start, range_end, k)`，调度器在 `schedule()` 末尾
直接查表：

`vllm/v1/core/sched/scheduler.py:1785-1788`

```python
        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]
```

`dynamic_sd_lookup` 是启动时把区间展开的"batch_size → k"稠密数组
（`vllm/v1/spec_decode/dynamic/utils.py:77-88`）。动机：并发高时 GPU 已算力饱和，加草稿
只会拖慢，故 batch 大就把 k 调小。

## 五、边界、并发与错误路径

### 5.1 长度、预算与抢占

投机让"一步产出的 token 数"变成 `k+1`，所有"还剩几个 token 可算"的判断都要留余量：
`max_model_len` 检查减 `num_sampled_tokens_per_step`（`scheduler.py:856-860`）；准入预留
`_spec_decode_step_blocks` 个块（`scheduler.py:403-411`，即
`cdiv(1 + k + num_lookahead_tokens, block_size)`）；预算不够时草稿被截断（§2.3）。

抢占路径上还多一个坑：请求被抢占再复活时身上可能带着上一轮的 `num_rejected`。
`update_from_output()` 用 `output_is_stale` 整个跳过这类输出（`scheduler.py:2523`），注释
写明"A stale rejection count predates the preemption rollback and must not apply." 这是
[第 8 章](../08-scheduler/README.md) 抢占语义在投机下的新分支。

### 5.2 与结构化输出的交互

两层处理：**草稿侧**，`StructuredOutputManager.trim_spec_tokens()` 截掉 grammar 无法验证
的草稿后缀（`vllm/v1/structured_output/__init__.py:328-351`），但不改写违规草稿——注释说
"Preserve draft slots; rejection sampling handles grammar violations"。**验证侧**，grammar
bitmask 在 `sample()` 里对 logits 施加（`model_runner.py:1773-1781`），违规草稿的
`target_logprob = -inf`，比值检验必然拒绝。**靠拒绝采样兜底、不靠提前过滤**，是两者能叠加
的关键。代价是草稿 id 要拷回 CPU（grammar 状态机在 CPU 侧），且只在必要批次做：

`vllm/v1/worker/gpu/spec_decode/utils.py:77-90`

```python
        if not input_batch.has_structured_output_reqs:
            # No draft token validation needs to be performed by
            # the scheduler for this batch. Record draft token widths only.
            num_draft_tokens = draft_tokens.shape[1]
            for req_id in input_batch.req_ids:
                self._draft_tokens_by_req[req_id] = num_draft_tokens
            return

        # For spec decoding + structured outputs, we must transfer the
        # draft tokens back to the scheduler for grammar validation.
```

细节见 [第 17 章](../17-structured-output/README.md)：**支持，但每步多一次 D2H 拷贝**。

### 5.3 池化与 diffusion、错误路径

`num_sampled_tokens_per_step = 0` 的两类模型（pooling / diffusion）不走 bonus 逻辑：调度器
在 2507 行用 `or self.num_sampled_tokens_per_step == 0` 兼容，验证 kernel 的
`num_bonus_tokens` 也按 0 处理。投机语义在这两类模型上被复用成"一次出多个 token"，与 AR
的接受/拒绝不是同一件事。错误路径按发生顺序：

- **草稿词表不匹配**：配置期拒绝（§4.2）；**`num_speculative_tokens` 与 MTP 头
  `n_predict` 不整除**：`resolve_num_speculative_tokens()` 抛 `ValueError`
  （`speculator_config.py:333-352`），理由是 MTP 模块复用。
- **`method` 不在 `_CONFIG_BY_METHOD`**：`ValueError("Unsupported speculative method")`
  （`speculator_config.py:441-443`）；若 config 的 `speculator_class` 为空，
  `init_speculator()` 抛 `NotImplementedError`（`spec_decode/__init__.py:41-42`）。
- **验证维度不够**：`num_verified = min(num_in_forward, num_drafted)`
  （`model_runner.py:2520-2521`），"被验证的草稿"可能少于"提出的草稿"（如 prefill chunk
  的步骤），此时 `num_verified_tokens` 与 `num_draft_tokens` 会分叉。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/config/speculative.py` | 2131 行 | `SpeculativeConfig`、方法 `Literal`、draft config 校验 |
| `vllm/v1/worker/gpu/spec_decode/speculator_config.py` | 529 行 | `SpeculatorConfig`、`_CONFIG_BY_METHOD`、注册 API |
| `vllm/v1/worker/gpu/spec_decode/speculator.py` | 810 行 | `BaseSpeculator.propose()` 契约、`DraftModelSpeculator` |
| `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` | 483 行 | `RejectionSampler`、分块、logprobs 组装 |
| `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | 1468 行 | `_rejection_kernel` / `_resample_kernel` 与全部归约 |
| `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py` | 659 行 | 草稿预算选择、成本表、批压缩 |
| `vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py` | 547 行 | 在线 logistic 接受率估计 |
| `vllm/v1/worker/gpu/spec_decode/ngram/speculator.py` | 276 行 | n-gram 扫描与 finalize kernel |
| `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py` | 724 行 | 吃 target hidden states 的 `propose()` 主实现 |
| `vllm/v1/spec_decode/metrics.py` | 342 行 | `SpecDecodingStats` 与逐位计数 |

## 常见误读

- **"投机解码是有损加速"** → `standard` / `block` 下精确同分布；只有 `synthetic` 与 `fly`
  有损，且 docstring 明说。
- **"草稿是当前 step 现算的"** → 上一步 `sample_tokens()` 末尾就算好了，下一步只是取。
- **"`num_scheduled_tokens` 是这一步要产出的 token 数"** → 它是**计算**的数，含 k 个草稿；
  产出只有 `m+1` 个。
- **"draft 模型的 TP 可随便设"** → 只能是 1 或等于 target 的 TP（§2.1）；**"贪心草稿
  （one-hot q）会让分布偏"** → 不会，残差恰好补回 p（§4.1）。

## 自测

**1.** 沿用 §1.1 的表（α=0.75、ρ=0.125，最优点 k=4）。若把草稿换成一个大一档的模型，使
`t_d` 变成 6 ms（`ρ = 0.5`），最优点移到哪？k=4 的加速比还剩多少？

<details>
<summary>答案</summary>

`ρ = 6/12 = 0.5`，分母变成 `1 + 0.5k`。逐点算：k=1 → 1.75/1.5 = 1.17；k=2 → 2.31/2.0 =
1.16；k=3 → 2.73/2.5 = 1.09；k=4 → 3.05/3.0 = 1.02；k≥4 继续降。**最优点移到 k=1**，k=4 只剩
1.02×（几乎白干）。结论：ρ 翻 4 倍，最优 k 从 4 掉到 1——草稿变贵时"少提多验"才是对的，这也
是 §4.5 要按成本曲线动态选预算的原因。
</details>

**2.** `num_scheduled_tokens[req] = 6` 而这一步只吐了 3 个 token，正常吗？另外 3 个位置的
KV 去哪了？

<details>
<summary>答案</summary>

正常。6 = 1 + k（k=5），接受 m=2 故产出 m+1=3。另外 3 个位置被拒，其 KV 写进同一批块的
对应 slot，没释放也没清零；下一步 `num_computed_tokens` 从 T+3 起算，位置 T+3 及其后的
slot 被重写覆盖（§3.7）。
</details>

**3.** 为什么 `-1` 占位只需 `accepted &= is_valid_draft`，不必单独"遇到占位就 break"？

<details>
<summary>答案</summary>

因为 `accepted` 为 False 时循环本就等价于结束验证：后续位不再改变 `accepted_length`，
`verifying` 被置 False（非 FLy 路径）。把 `-1` 判成"不接受"与"提前结束"结果等价，却省掉
一条 GPU 上昂贵的分支。贪心路径例外——它靠 `accepted` 判，故注释专门说明 "Greedy is
excluded …"。
</details>

**4.** 若 `q(x) > p(x)`，接受概率多少？被拒后残差采样能把 x 的概率补回来吗？

<details>
<summary>答案</summary>

接受概率 `min(1, p/q) = p/q < 1`。被拒时 `max(p(x)-q(x),0) = 0`，x 不会从残差被采到，
总概率 `q·p/q + 0 = p`。可见"q 比 p 高的位置"完全靠第一项，残差只负责"p 比 q 高"的位置。
</details>

**5.** 自适应验证为何按"存活概率"（累乘）排序，而不是按"该位置置信度"？

<details>
<summary>答案</summary>

接受是前缀性质：第 i 位要被用上必须前 i-1 位都被接受，故其期望价值是 `conf_1×…×conf_i`。
按单点置信度排序会高估靠后位置，把预算浪费在"前面很可能已被拒"的槽位上。代码用
`np.cumprod` 正是这件事（`adaptive_verification.py:429-431`）。
</details>

**6.** 若把 `post_update()` 的 `computed_delta` 写成 `query_len`（漏减 `num_rejected`），
现象是什么？

<details>
<summary>答案</summary>

worker 侧 `num_computed_tokens` 每步多算 `k-m`，下一步草稿 forward 的输入位置整体前移、
读到没被验证的 token，输出变乱码；调度器侧计数却是对的，两边账本分叉。不崩，只让接受率与
输出质量莫名下降——这就是 §3.5 强调两块计数器必须对齐的原因。
</details>

**7.** `synthetic` 模式在什么场景下合理，尽管破坏分布等价？

<details>
<summary>答案</summary>

压测与容量规划。想回答"α=0.8 时能跑多少吞吐"，用真实模型得先找一个 α≈0.8 的草稿模型；
`synthetic` 直接把逐位接受率钉在目标值上（`_resolve_synthetic_acceptance_rates`），成本
曲线形状可控。它不适合线上服务，因为采样分布偏离 p。
</details>

## 延伸阅读

- `docs/design/arch_overview.md` 的 Scheduler 一节："token 预算"模型是草稿位调度的前提。
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*
  （arXiv:2211.17192）——§4.1 的原始证明，kernel 注释直接引用了它。
- Chen et al. 的 *Speculative Sampling* 是同一算法的独立提出；Sun et al., arXiv:2403.10444
  是 `rejection_sample_method="block"` 的依据（`rejection_sampler_utils.py:646`）。
- `vllm/v1/worker/gpu/spec_decode/suffix/speculator.py` 模块 docstring 指向 SuffixDecoding
  （arXiv:2411.04975）；相关 PR 主题是 `SpecDecodeMetadata` 并入 `InputBatch`。
