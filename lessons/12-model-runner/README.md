# 第 12 章：GPU ModelRunner 与一次 forward

[第 11 章](../11-executor-worker/README.md) 把请求送到了 worker 进程的门口：
`GPUWorker.execute_model(scheduler_output)` 是一次 RPC，参数是一个
`SchedulerOutput`，返回一个 `ModelRunnerOutput`。这一章进门，看那 2600 行
`vllm/v1/worker/gpu/model_runner.py` 把这两端之间的东西做成了什么形状。

先交代两件与直觉不符的事，它们决定了整章的骨架。

第一，**forward 和采样是两次调用**：`execute_model` 在最后一个 pipeline stage 上返回
`None`，真正的采样发生在紧接着的 `sample_tokens` 里。这不是随手拆的——grammar
bitmask 依赖上一步已提交的 token，采样又需要 bitmask，只有拆成两段 RPC 才能把 bitmask
的计算插进中间而不阻塞 forward。代价是模型现场（hidden states、metadata、input
buffers 的引用）要跨 RPC 存活，所以 `execute_model` 用一个单槽的
`ExecuteModelState` 把它存下来（步骤 7）。

第二，**没有一个"持久批次"对象在每步被搬来搬去**。持久的是 `RequestState` 里按
`req_state_idx` 排好的行，每步的 `InputBatch` 是照着本步调度结果**新 gather 出来的
视图**（`docs/design/model_runner_v2.md:31-42`）。所以"请求结束要把它从批次里删掉并前
移后面的行"这件事根本不存在。

（如果你读过 V1 时代的资料：`_update_states`、`prune`、`condense` 在本 commit 已经不
存在，原因见 4.3。）不读本章会卡在哪：第 13 章的 attention 后端接口全部以这里产出的
`CommonAttentionMetadata` 为输入；第 14 章的捕获循环由这里的 `_dummy_run` 驱动；
第 16 章的投机解码在这一章的张量里加宽了 `query_len` 与 `cu_num_logits`。

## 本课定位

### 你将学会

- 说出 `GPUModelRunner` 的成员分别在 `__init__` / `load_model` /
  `initialize_kv_cache` 哪一段构造，各自依赖哪个配置项。
- 按顺序复述 `execute_model` 的十个步骤，并指出每一步为什么不放到别处。
- 画出 `InputBatch` 的张量布局：哪些"每请求一行"、哪些"每 token 一格"。
- 从 `positions` 与 `block_table` 手算某个 token 的 KV 地址，并说清 `-1` 的含义。
- 解释采样器内部的处理顺序，指出 greedy 与随机采样在 kernel 里是哪一行分岔。
- 判断一个批次走 FULL CUDA Graph、PIECEWISE 还是 eager，padding 是谁加的。
- 说清 DBO 微批与 DP 同步为什么必须所有 rank 同时决定，不这样会死在哪。

### 前置知识

- [第 8 章 调度器](../08-scheduler/README.md)：`SchedulerOutput` 的字段语义，本章
  当作输入。
- [第 9 章 KV cache](../09-kv-cache/README.md)：块、块表、`allocate_slots`；本章只讲
  块号如何变成 GPU 上的地址。
- [第 11 章 Executor 与 Worker](../11-executor-worker/README.md)：RPC 边界、PP 的
  stage 划分、`initialize_kv_cache` 的调用时机。
- PyTorch 异步执行语义：kernel 入队即返回、`non_blocking` 拷贝、`torch.Event`。

### 本章不深入

- attention 后端如何选、metadata 每个字段的 kernel 语义 → 第 13 章。
- CUDA Graph 如何捕获、编译产物与 piecewise 切分 → 第 14 章。
- 投机解码 → 第 16 章；结构化输出 bitmask → 第 17 章；LoRA / 多模态 → 第 18 章；
  KV connector 协议 → 第 19 章。本章只看挂点。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| model runner | model runner | 一个 GPU 进程里"把调度结果变成张量、跑模型、采样"的那层 | `GPUModelRunner`（`vllm/v1/worker/gpu/model_runner.py:209`） |
| 请求槽位 | `req_state_idx` | 请求在持久状态张量里占的固定行号，生命周期内不变 | `RequestState.req_id_to_index`（`vllm/v1/worker/gpu/states.py:28`） |
| 批内映射 | `idx_mapping` | 本步第 i 个请求 → 它的 `req_state_idx`；`-1` 表示该行是 padding | `InputBatch.idx_mapping`（`vllm/v1/worker/gpu/input_batch.py:50`） |
| 查询起点 | `query_start_loc` | 长度 `num_reqs+1` 的前缀和，把扁平 token 轴切成每请求一段 | `InputBatch.query_start_loc`（`vllm/v1/worker/gpu/input_batch.py:67`） |
| 块表 | block table | 每请求一行的 `int32` 数组：逻辑块号 → 物理块号 | `BlockTables.block_tables`（`vllm/v1/worker/gpu/block_table.py:86`） |
| 槽 | slot | 扁平 KV 张量里的一个 token 位置；`-1` 表示"别写" | `PAD_SLOT_ID`（`vllm/v1/attention/backends/utils.py`） |
| attention metadata | attention metadata | 每层一份、由 builder 从公共输入派生的 kernel 参数包 | `build_attn_metadata`（`vllm/v1/worker/gpu/attn_utils.py:464`） |
| 批描述符 | `BatchExecutionDescriptor` | 这一步要跑的形状与图模式，是捕获/复用的匹配键 | `vllm/v1/worker/gpu/cudagraph_utils.py:75` |
| 图模式 | `CUDAGraphMode` | `NONE` / `PIECEWISE` / `FULL` 三种执行路径 | `vllm/config/compilation.py` |
| 微批 | ubatch / microbatch | DBO 把一批切成两半，让通信与计算重叠 | `UBatchRunner`（`vllm/v1/worker/gpu/ubatch_utils.py:308`） |

## 一、模块总览：它在系统里的位置

`GPUModelRunner` 是 worker 内部唯一持有模型、KV 张量、采样器状态的对象。它**负责**
四件事：把 `SchedulerOutput` 变成本步张量、跑一次模型、采样、打包
`ModelRunnerOutput`。它**不负责**：决定调度（第 8 章）、分配块（第 9 章）、选择
attention 后端（第 13 章）、决定图的形状（第 14 章）。

```text
 EngineCore.step()                         vllm/v1/engine/core.py:710
   |  scheduler.schedule()  -> SchedulerOutput
   +-> model_executor.execute_model(sched_out, non_block=True)     core.py:723
   |      +-> GPUWorker.execute_model                              gpu_worker.py:1517
   |             +-> GPUModelRunner.execute_model(...)             model_runner.py:1865
   |                    : 状态更新 / 组 batch / 建 metadata / 跑模型
   |                    : 最后一个 PP stage 返回 None
   |  grammar_output = scheduler.get_grammar_bitmask(...)
   +-> _wait_for_output(future)
   +-> 若拿到 None: model_executor.sample_tokens(grammar_output)   core.py:728
          +-> GPUModelRunner.sample_tokens(...)  model_runner.py:2279
                 : compute_logits / sampler / 异步 D2H / postprocess -> AsyncOutput
   +-> scheduler.update_from_output(sched_out, output)             scheduler.py:2392
```

vllm/v1/engine/core.py:723-728

```python
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
        with self.log_error_detail(scheduler_output):
            model_output = self._wait_for_output(future)
            if model_output is None:
                model_output = self.model_executor.sample_tokens(grammar_output)
```

`execute_model` 的返回值有三种：`ModelRunnerOutput`（pooling 模型或空批次）、
`IntermediateTensors`（非最后 PP stage）、`None`（最后 stage，等 `sample_tokens`），
`gpu_worker.py:1549-1560` 按这三类分派。拆成两次 RPC 是为了把 bitmask 的计算插进
两段之间而不阻塞 forward；PP 下 `sample_tokens` 还要把采样结果广播给其他 stage
（`model_runner.py:2334-2341`）。

## 二、关键数据结构

### 2.1 成员与构造顺序：三段，各有各的前置条件

| 成员 | 构造于 | 依赖什么 | 谁读 |
|---|---|---|---|
| `req_states`（`RequestState`） | `__init__`（`model_runner.py:311-320`） | `max_num_seqs`、`max_model_len`、`max_num_batched_tokens`、词表大小 | 全文；每步被 `add_requests`/`update_requests` 改 |
| `input_buffers`（`InputBuffers`） | `__init__`（`model_runner.py:357-361`） | `max_num_reqs`、`max_num_batched_tokens` | `prepare_inputs` 写，`prepare_attn`/`sample` 读 |
| `model`、`model_state` | `load_model`（`model_runner.py:407-618`） | 权重加载器、`VllmConfig` | 前向、`prepare_inputs`、采样 logits |
| `sampler` / `rejection_sampler` | `load_model`（`model_runner.py:494-585`） | `model_state`（要用 `decode_query_len`） | `sample_tokens` |
| `attn_groups`（含 metadata builder） | `initialize_kv_cache`（`model_runner.py:739-752`） | `KVCacheConfig` 的分组与 `kv_cache_spec` | `model_state.prepare_attn` |
| `block_tables` | `initialize_kv_cache`（`model_runner.py:778-791`） | 每组 `block_size`、`max_num_blocks`、`sliding_window_reach` | 块表写入、gather、slot mapping |
| `cudagraph_manager` | `initialize_kv_cache`（`model_runner.py:826-834`） | attention 后端的图支持度 + 编译可用性 | `dispatch` 与 replay |
| `kv_caches` | `initialize_kv_cache`（`model_runner.py:869-881`） | 已确定的 `kernel_block_sizes` | attention kernel |

顺序不是风格问题，每一步都被上一步的输出卡着：`load_model` 之前不能建采样器，因为
`Sampler` 的 `num_speculative_tokens` 传的是 `decode_query_len`，而它由
`model_state.num_new_sampled_tokens_per_step` 决定（`model_runner.py:475-478`）；
`initialize_kv_cache` 之前不能建 `BlockTables`，因为块表列宽来自 `KVCacheConfig`，
而后者由 worker 在 profiling 之后按实际显存算出（第 11 章）；`cudagraph_manager` 在
attention 后端就绪之后，先问 `init_attn_backend` 要 `attn_cg_support`，再
`resolve_cudagraph_mode_and_sizes` 把配置里的图模式降级到后端真正支持的模式
（`model_runner.py:809-825`，规则见 `docs/design/cuda_graphs.md:79-84`）；
`block_tables` 先于 KV 张量，因为分配 KV 张量时要按 `kernel_block_size` 做视图映射
（`attn_utils.py:397-435`）。

### 2.2 `InputBatch`：每步重建的视图，不是持久批次

vllm/v1/worker/gpu/input_batch.py:43-66

```python
@dataclass(slots=True)
class InputBatch:
    # batch_idx -> req_id
    req_ids: list[str]
    num_reqs: int
    num_reqs_after_padding: int

    # batch_idx -> req_state_idx
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    # Identical to idx_mapping except for spec decoding.
    expanded_idx_mapping: torch.Tensor
    # [total_num_logits] position within request for each logit
    expanded_local_pos: torch.Tensor

    # [num_reqs]
    # batch_idx -> num_scheduled_tokens, (upper bound when using adaptive verification)
    num_scheduled_tokens: np.ndarray
    # number of tokens in the batch,
    #  may be < sum(num_scheduled_tokens) when using adaptive verification
    num_tokens: int
    num_tokens_after_padding: int
```

其余字段（`input_batch.py:66-100`）：`query_start_loc(_np)`（`[num_reqs+1]`）、
`seq_lens`、`seq_lens_cpu_upper_bound`、`num_computed_tokens_np`、`prefill_len_np`、
`is_prefilling_np`、`has_prefill`、`decode_graph_eligible`、`input_ids` /
`positions` / `is_padding`（`[num_tokens_after_padding]`）、`logits_indices`
（`[total_num_logits]`）、`cu_num_logits(_np)`。

| 类 | 字段 | 形状 | 写者 | 读者 |
|---|---|---|---|---|
| 批几何（CPU 算完） | `req_ids`、`num_reqs`、`num_scheduled_tokens`、`idx_mapping` | 长度 `num_reqs` | `gather_batch_req_state` + `prepare_inputs` | 几乎所有人 |
| 每 token 一格 | `input_ids`、`positions`、`is_padding` | `[num_tokens_after_padding]` | Triton：`prepare_prefill_inputs`、`prepare_pos_seq_lens`、`combine_sampled_and_draft_tokens` | 模型 forward |
| 每请求一行 | `seq_lens`、`query_start_loc`、`seq_lens_cpu_upper_bound` | `[num_reqs]` / `[num_reqs+1]` | 同上的 kernel + `async_tensor_h2d` | metadata builder |
| 采样定位 | `logits_indices`、`cu_num_logits`、`expanded_idx_mapping` | `[total_num_logits]` | `combine_sampled_and_draft_tokens`、`expand_idx_mapping` | `Sampler` |

`total_num_logits` 与 `num_tokens` 是两个轴，别混：**非投机**时
`total_num_logits = num_reqs`（每请求一行 logits，`model_runner.py:1520-1526`），
所以 2048 token 的预填充批也只有 `num_reqs` 行；**投机**时是
`num_reqs * num_bonus_tokens + 草稿总数`（`model_runner.py:1527-1541`），因为每个草稿
token 也要一行 logits 供拒绝采样比概率。这也是 `logits_indices` 存在的理由：它把
`total_num_logits` 行映射回扁平 token 轴上的位置。

两个容易忽略的点：`idx_mapping_np` 是 numpy 版，被采样器用来做"哪些请求这步需要
处理 logits"这类 CPU 分支（`sample/sampler.py:136-143`），必须与 GPU 版一致；
`seq_lens_cpu_upper_bound` 是**上界**而非精确值，因为 CPU 侧
`num_computed_tokens_np` 只是乐观镜像，真值在 GPU 上被 `post_update` 改
（`input_batch.py:566-632`）。为什么不直接读 GPU 上的真值？因为读一个标量要
D2H 同步，而整条路径的设计前提是"没有 CPU 同步点"（`docs/design/model_runner_v2.md:43-50`），
一次同步就把异步调度与图 replay 的重叠全部打断。于是 CPU 按"本步调度的 token 全部
算完、草稿全部被接受"乐观推进，真值稍后由 GPU 侧 `post_update` 用
`query_len - num_rejected` 修正。这个假设在投机解码拒绝草稿后**不成立**，此时 CPU 值
只是上界——所以凡是用到它的地方都叫 `upper_bound`：它只被拿去定上界（buffer 大小、
metadata 的 `max_seq_len`），不当精确长度参与结果计算。

### 2.3 `RequestState`：真正的持久行

`RequestState` 持 `max_num_reqs` 行状态，请求在生命周期内占一个固定行。
`free_indices` 是普通 list：`add_request` 用 `pop()` 取尾、`remove_request` 用
`append()` 放尾（`states.py:99-100`、`states.py:127-134`），是 **LIFO**——为缓存
局部性，刚释放的行最可能还在缓存里。代价是行号与"请求年龄"无关。

## 三、主流程逐步拆解

以下按 `execute_model` 的源码顺序走。`sample_tokens` 还多一层 `@step_eplb_after()`
（`model_runner.py:2277-2278`）：EPLB 的权重更新要等采样把本步 token 分布统计完再做。

### 步骤 1：状态更新四连

vllm/v1/worker/gpu/model_runner.py:1876-1899

```python
        if not dummy_run:
            self.draft_tokens_handler.begin_step(scheduler_output)
            # Update the request states.
            self.update_pp_decode_requests()
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            # …（encoder cache 与 RoPE 位置更新）
            self.block_tables.apply_staged_writes()
            # …（aux output connector 的 begin_step）
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )
```

顺序不可交换。`finish_requests` 先跑，把结束与被抢占的请求摘掉
（`model_runner.py:1286-1303`），腾出的槽位立刻可被 `add_requests` 复用；反过来
"本步结束 + 本步新请求"的步会撞上 `assert len(free_indices) > 0`。它对 id 做了
`sorted()`：TP 各 rank 必须以相同顺序释放槽位，否则 batch-sharded sampling 按槽位
决定的"哪个 rank 拥有哪些请求"会错位。这里要点明一个默认前提：**默认每个 TP rank 都
算完整词表 logits、采样结果与 rank 无关**，这正是
[第 11 章 §4.4](../11-executor-worker/README.md) 说的"TP 组内采样结果相同"。
batch-sharded sampling 是显式 opt-in（`enable_batch_sharded_sampling` 默认 `None` →
关闭，`vllm/config/parallel.py:310-314`）：开启后每个 rank 只采样自己那部分请求，再用
all-to-all 把 logits/采样结果汇总（`model_runner.py:1739-1820` 里的 `batch_sharder`
分支与 `gather_sampler_output`）。两章不矛盾，只是默认与例外。`add_requests` 必须在 `update_requests`
之前：新请求是 `overwrite=True` 的整行写，存量请求是 `overwrite=False` 的追加
（`model_runner.py:1357-1359`、`1381-1392`），顺序反了新请求会冲掉刚追加的块号。
`apply_staged_writes` 在所有 CPU 写入之后、forward 之前，是把攒下的 diff 一次刷进
GPU 的唯一时机；`total == 0` 早退仍要调 `kv_connector.no_forward`，因为 KV 传输与
forward 无关。

### 步骤 2：按 attention 后端偏好的顺序组批

vllm/v1/worker/gpu/model_runner.py:1431-1444

```python
        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(
            num_tokens_per_req, draft_tokens, self.decode_query_len
        )

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)
        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np.any())
```

排序规则在文件末尾（`model_runner.py:2671-2683`）：**验证/解码 → 单 token 扩展 →
预填充**，同类按 token 数升序；注释给的理由是 `split_decodes_and_prefills` 依赖
"decode 类请求在前"。这里的"单 token 扩展"就是**分块预填充的最后一块**：上下文已有
`num_computed_tokens > 0`、本步只再喂 1 个 prompt token，计算形态与 decode 完全相同
（步骤 3 会把这类行标成 `prefill_runs_as_decode`）。这段代码同时暴露一个重要事实：**批内顺序与持久行号无关**，
`idx_mapping` 是二者唯一的桥——所以"某个请求被移出批次"不需要动别人的数据。

### 步骤 3：定形状、定图模式、跨 DP 对齐

vllm/v1/worker/gpu/model_runner.py:1933-1949

```python
        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
            # …（parallel_config 等）
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count == self.decode_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
        )
```

`batch_desc` 是这一步的"形状合同"：`num_tokens`、`num_reqs`、`cg_mode`、
`num_ubatches`，后面所有分配都服从它；`dp_sync_state` 是各 rank 的共识，每个字段
在每个 rank 上完全一样（`dp_utils.py:22-49`）。`uniform_tok_count` 只在整批
每请求 token 数都相同、且够格走解码图时才非空。`decode_graph_eligible` 里有一条
容易看漏的规则：**只有一个新 prompt token、且已有上下文**的预填充请求形态与 decode
一样，因此被算作 decode
（`model_runner.py:1459-1470`）——"分块预填充最后一块"能复用解码图就是这个原因。

### 步骤 4：把调度结果写成张量

vllm/v1/worker/gpu/model_runner.py:1501-1507

```python
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        assert num_tokens > 0
        is_padding = self.input_buffers.is_padding[:num_tokens_after_padding]
        if envs.VLLM_MOE_SKIP_PADDING:
            is_padding[:num_tokens].fill_(False)
            is_padding[num_tokens:].fill_(True)
```

这里的 `max` 就是"padding 从哪来"的答案：`batch_desc.num_tokens` 来自
`CudaGraphManager.dispatch`（`cudagraph_utils.py:553-598`），是"能覆盖本批 token 数
的最小已捕获图"。本批 17 个 token、最近一张图 24 个 token 就补齐到 24；补齐的部分
不是数据，是给图用的占位。`is_padding` 默认不重写（初值全 0），只有
`VLLM_MOE_SKIP_PADDING` 打开时才标注，供 MoE 跳过这些 token。

`query_start_loc` 由 `np.cumsum(num_scheduled_tokens_np)` 得到，写进**复用缓冲**
（`input_buffers.query_start_loc`，`model_runner.py:1566-1576`），用
`async_tensor_h2d(..., out=...)` 原地覆盖而不新建张量——整条 forward 路径上几乎所有
输入都这样，地址固定、内容每步变，CUDA Graph 记的就是这些地址。padding 行的
`query_start_loc` 全等于 `num_tokens`，因此"查询长度"为 0，attention 按它切段时自然
什么都不算，不需要额外 mask。随后三个 Triton kernel 填内容：
`prepare_prefill_inputs`（`input_batch.py:329-355`）写 `input_ids`、
`prepare_pos_seq_lens`（`input_batch.py:402-425`）写 `positions` 与 `seq_lens`、
`combine_sampled_and_draft_tokens`（`input_batch.py:493-525`）写 `logits_indices`。
用 kernel 而非 Python 循环，是因为 `max_model_len` 可达 32K、每步 `num_tokens`
上千，逐 token 写会直接把 CPU 变成瓶颈（`docs/design/model_runner_v2.md:132-143`）。

### 步骤 5：块表 gather 与 slot mapping

vllm/v1/worker/gpu/model_runner.py:1701-1721

```python
    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        # …（PCP 管理器存在时改走 pcp_manager.prepare_attn）
        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            num_computed_tokens=self.req_states.num_computed_tokens.gpu,
        )
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings
```

两个张量解决两个不同问题：**块表给 attention 读 KV**，按"第几个逻辑块"索引，第二维
是 `ceil(max_model_len / block_size)`（由 `block_table_width` 给出，
`model_runner.py:727-730`）；**slot mapping 给 KV 写入**，逐 token 给出"写到哪个
槽"，因为一批里不同请求的 token 交织，按请求的索引表达不了。`slot_mapping` 的 dtype 是 `int64`（`block_table.py:18-29` 的分配处只写了
`torch.int64` 与"行首 128 字节对齐"的动机——某些 kernel 假设对齐基址，DeepSeek-V4 的
CuTe DSL compressor 要求 64 字节）。选 int64 而不用 int32 的确切原因在分配处没有写明，
按代码推断更可能来自 Triton 的偏移/索引类型统一，而不是"槽位数会溢出 int32"：2^31 个
slot 按每 token 4 KB 算是 8 TB KV，现实部署到不了。

### 步骤 6：metadata、forward context、跑模型

`slot_mappings` 先按 KV cache group 展开成"每层一份"（同组所有层共享一张，
`attn_utils.py:453-461`）；`model_state.prepare_attn` 再为每组建 metadata，按层名
铺平成 `attn_metadata: dict[layer_name -> metadata]`（`attn_utils.py:563-594`）。
按层名而非按组，是因为一层拿到的 metadata 类型可以不同（MLA 的 prefill 与 decode
是两套 builder），而模型代码在层里只知道自己的层名。

vllm/v1/worker/gpu/model_runner.py:2172-2219

```python
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # NOTE(woosuk): we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            # For piecewise and eager mode, just call model().
            # …（先构造 batch_descriptor：num_tokens / num_active_loras）
            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                # …（num_tokens / cudagraph_runtime_mode / batch_descriptor 等）
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
            ):
                # …（ubatch_state 非空时先走 ubatch_runner.run）
                if batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    model_output = self.cudagraph_manager.run_pw_graph(
                        self.model, model_inputs
                    )
                else:
                    # Eager (NONE): call the raw model directly.
                    model_output = self.model(**model_inputs)
```

三个分支的差别不只是快慢。**FULL** 一次 `replay()`，Python 完全不参与。所谓"图"，
是捕获时把这一批 kernel launch 连同它们的参数（**包括张量指针与标量实参的地址**）记
下来；replay 只是重新提交这批 launch，参数值从那些地址里重新读，但地址本身不能变。
所以 replay 时不能改任何 Python 侧参数、所有输入必须已在固定地址上，`input_ids` 这类
参数连传都不用传——传了也没用，图里写的是捕获那一刻的地址。**PIECEWISE** 仍是 `model(**model_inputs)`，但模型内部被编译成若干段
图，attention 等动态算子留在段外：段与段之间会回到 Python，所以段间的 Python 参数可
以每步变，段内的不行——这就是它"既吃 Python 参数也吃图"的确切含义；`run_pw_graph` 默认
实现就是直接调模型（`cudagraph_utils.py:625-631`）——piecewise 的图在
`torch.compile` 的 wrapper 里。**eager** 覆盖捕获之前的每一步、profile 运行，以及
encoder-decoder 处理 encoder 输入的步（`model_runner.py:1927-1931`）。而
`forward_context` 把 `attn_metadata`、`slot_mapping`、`num_tokens_across_dp` 变成
"进程内当前批次"，模型层据此取参数而不必层层传参，同一份模型代码因此在三种模式下
都不用改。

### 步骤 7：把"还没采样"的现场存下来

vllm/v1/worker/gpu/model_runner.py:2249-2262

```python
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            dp_sync_state=dp_sync_state,
            finished_req_ids=finished_req_ids,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=cudagraph_stats,
            num_spec_tokens_to_schedule=(
                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
            ),
        )
```

`execute_model` 最后返回 `None`（`model_runner.py:2275`）——不是"没干活"，而是把
现场交给下一次 RPC。这份状态是**单槽**的，同一 runner 上不能交错两个
`execute_model`；`sample_tokens` 见它是 `None` 说明上次抛过异常，直接返回 `None`
（`model_runner.py:2282-2284`）。

### 步骤 8：采样与组输出

`sample_tokens` 先调 `self.sample(hidden_states, input_batch, grammar_output)`
（`model_runner.py:2330-2332`），PP 下再把结果广播给非最后 stage
（`model_runner.py:2334-2341`）。`sample` 只对 `logits_indices` 指定的行做
`compute_logits`（`model_runner.py:1765-1766`）：2048 token 的预填充批只有最后一段
要出 token，把整批 hidden states 投到词表是纯浪费。

vllm/v1/worker/gpu/model_runner.py:2361-2387

```python
        # Prepare the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=None,  # type: ignore
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
            cudagraph_stats=cudagraph_stats,
        )
        # …（aux output、drafted/verified 计数）
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
            check_ep_fault=self.check_ep_fault,
            pending_aux_output=pending_aux_output,
            num_drafted_tokens_per_req=num_drafted_tokens_per_req,
            num_verified_tokens_per_req=num_verified_tokens_per_req,
        )
```

`sampled_token_ids=None` 是故意的：此刻 token 还在 GPU 上。`AsyncOutput` 在旁路
copy stream 上发起 D2H 并记录 event，调用方真要用结果时才 `copy_event.synchronize()`
（`async_utils.py:147-193`）；这个重叠窗口里 GPU 去跑草稿模型或下一个请求的 forward。
`postprocess_sampled`（`model_runner.py:2418-2425`）在 `AsyncOutput` 构造**之后**
调用，注释说明了原因：先记录 copy event，让 D2H 不必等 postprocess 的 kernel。
`post_update` 做的事是：把采样到的 token 追加进 `all_token_ids`、更新
`last_sampled_tokens`、按 `query_len - num_rejected` 推进 `num_computed_tokens`、
维护频次惩罚的 `output_bin_counts`（`input_batch.py:568-640`）。

### 本步调用顺序清单

```text
 [ ]  1. draft_tokens_handler.begin_step
 [ ]  2. update_pp_decode_requests      (非最后 PP stage 回收上上步的采样结果)
 [ ]  3. finish_requests / free_states  (释放槽位与 encoder cache)
 [ ]  4. add_requests                   (新请求: 槽位/块表/采样参数)
 [ ]  5. update_requests                (存量: 追加块、num_computed_tokens、块清零、CoW)
 [ ]  6. block_tables.apply_staged_writes
 [ ]  7. total==0 ? -> kv_connector.no_forward 并返回
 [ ]  8. gather_batch_req_state         (排序 + idx_mapping + prefill 判定)
 [ ]  9. dispatch_cg_and_sync_dp        (图模式 + DP 对齐 + 微批决策)
 [ ] 10. prepare_inputs / prepare_attn  (张量、块表、slot mapping)
 [ ] 11. model_state.preprocess_state   (Mamba 状态跨块迁移)
 [ ] 12. build metadata + forward_context
 [ ] 13. 跑模型 (FULL replay / PIECEWISE / eager / ubatch)
 [ ] 14. ExecuteModelState := 现场        -> execute_model 返回 None
 [ ] 15. sample_tokens: compute_logits -> sampler -> AsyncOutput
 [ ] 16. postprocess_sampled           (推进 num_computed_tokens、写回 token)
 [ ] 17. speculator.propose (可选)     -> 返回 AsyncOutput
```

## 四、实现细节与设计取舍

### 4.1 slot = block_id × block_size + offset

| 张量 | 形状 | dtype | 每步写者 |
|---|---|---|---|
| `block_tables[i]`（权威） | `[max_num_reqs, max_num_blocks]` | int32 | `append_block_ids` |
| `input_block_tables[i]`（前向） | `[max_num_reqs, max_num_blocks]` | int32 | `gather_block_tables` |
| `slot_mappings` | `[num_groups, max_num_batched_tokens]` | int64 | `compute_slot_mappings` |
| `positions` | `[num_tokens_after_padding]` | int64 | `prepare_pos_seq_lens` |
| `seq_lens` | `[max_num_reqs]` | int32 | `prepare_pos_seq_lens` |

`BlockTables` 里有两份块表（`block_table.py:80-110`）：权威副本按 `req_state_idx`
索引、增量写入；前向副本 `input_block_tables` 按批内行号索引，每步 gather 过来，且
是 CUDA Graph 捕获的固定地址，只能原地改写（`block_table.py:226-241`）。

vllm/v1/worker/gpu/block_table.py:420-431

```python
        block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)
        block_offsets = local_positions % kv_block_size
        block_numbers = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + block_indices,
            mask=is_local & is_real_req,
            other=0,
        )
        slot_ids = block_numbers * kv_block_size + block_offsets
        if CP_SIZE != 1:
            slot_ids = tl.where(is_local, slot_ids, PAD_ID)

        slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offset, slot_ids, mask=offset < end_idx)
```

`local_positions` 是 token 在请求内的**逻辑位置**（就是 `positions`，上下文并行时
映射成本地位置）：`// block_size` 得逻辑块号并当索引进块表行取到**物理块号**，
`% block_size` 得块内偏移。两段式，缺一不可：

写成式子就是 `slot = block_table[req_idx][position // block_size] * block_size +
position % block_size`。举一个具体例子，`block_size = 16`，某请求已算 40 token，
本步再算 3 个：

```text
positions:        40      41      42
logical_block:     2       2       2
offset_in_blk:     8       9      10
block_table[2]:   91      91      91      该请求第 3 个逻辑块在物理块 91
slot:           1464    1465    1466      = 91*16 + 8..10
```

`-1`（`PAD_SLOT_ID`）是"这个 token 别写 KV"，出现在三种场合：padding 段、
`idx_mapping == -1` 的占位行、上下文并行下不归本 rank 的位置；kernel 见 `-1` 就跳过
写入，因此绝不会污染别人的块。

`slot_mapping` 与 `block_table` 是**冗余**的：给定 `positions` 与块表，slot 完全可
推导。预先算一遍是因为这个推导在 kernel 里要随机访问按指针数组传递的块表，每层
attention 都重算会让 KV 写入路径多一次 gather。

### 4.2 `InputBatch` 张量布局

`max_num_batched_tokens = 32`、`max_num_reqs = 4`、`block_size = 4`。本步 3 个请求，
分别调度 3、1、2 个 token，`batch_desc.num_tokens` 要求 padding 到 8：

```text
 扁平 token 轴 (长度 8 = 6 真实 + 2 padding)
 idx        0    1    2    3    4    5    6    7
          +----+----+----+----+----+----+----+----+
input_ids | t0 | t1 | t2 | t3 | t4 | t5 | pp | pp |   <- pp = padding，内容无意义
positions |  8 |  9 | 10 |  4 | 20 | 21 |  ? |  ? |
          +----+----+----+----+----+----+----+----+
 slot     | 28 | 29 | 30 | 48 |  8 |  9 | -1 | -1 |   <- is_padding 仅 MoE 跳过时用
          +----+----+----+----+----+----+----+----+
            \______req A_____/  B  \__req C__/ \_pad_/

 query_start_loc = [0, 3, 4, 6, 6, 6, ...]   前 num_reqs_padded+1 项有效
                    A  B  C  pad   其后全等于真实 num_tokens（这里 6）

 每请求一行:  请求      A     B     C
              query     3     1     2     由 query_start_loc 相邻两项之差得到
              computed  8     4    20     上一步结束时的 num_computed_tokens
              seq_lens 11     5    22     = computed + query（seq_lens = num_computed + query_len）

 块表 (num_groups=1, block_size=4, max_num_blocks=8)
           逻辑块 0   1   2   3   4   5   6   7
 req A  [   5,  6,  7,  0,  0,  0,  0,  0 ]   物理块 5,6,7；本步写逻辑块 2
 req B  [   9, 12,  0,  0,  0,  0,  0,  0 ]   本步写逻辑块 1
 req C  [  30, 31, 32, 33, 34,  2,  0,  0 ]   本步写逻辑块 5
 pad    [   0,  0,  0,  0,  0,  0,  0,  0 ]   整行清零
```

`query_start_loc` 的 padding 项写**真实 `num_tokens`**（这里 6），不是 padding 后的
`num_tokens_after_padding`（8）：源码就是 `query_start_loc_np[num_reqs + 1 :] =
num_tokens`（`model_runner.py:1572-1574`）。写成 8 会让 padding 行拿到长度 2 的
query，attention 把 padding 当成真实 token 算——既不报错，结果也不对，属于最难查的
一类 bug。

三处对照代码确认：padding 段的 slot 是 `-1`，由 kernel 末尾的填充循环从
`query_start_loc[num_reqs]` 填到 buffer 末尾（`block_table.py:381-389`），所以不需要
知道真实 token 数也能覆盖干净（"chunked prefill 残留在 padding 区的旧 slot 也要被
冲掉"）；`seq_lens` 的 padding 行是 0（`input_batch.py:368-373`）；块表 padding 行
整行清零（`block_table.py:314-320`），防止旧块号指向已被复用的块。

### 4.3 `prune` / `condense` 的真相

很多资料讲"完成的请求通过 `prune` 从 `InputBatch` 摘除，再用 `condense` 压实张量"。
在本 commit 里**这两个方法都不存在**：`vllm/v1/worker/gpu/` 下 grep `prune` 与
`condense` 无结果，`InputBatch` 也没有原地删除接口。

原因在 2.2 节已经埋下：`InputBatch` 每步新建。"移除一个已完成的请求"于是退化成
两件互不相关的事：**释放持久行**——`finish_requests` → `_remove_request` →
`RequestState.remove_request` 把 `req_state_idx` 还回 `free_indices`
（`model_runner.py:1267-1303`、`states.py:127-134`）；以及**下一份 `idx_mapping`
少一项**——本步没被调度的请求自然不出现在 `batch_req_state.req_ids` 里，"打乱索引"
的可能从根上不存在，因为批内索引本来就每步重编。

"压缩"这个动作确实存在，只是搬到了 GPU 上、以 gather 的形式：`gather_block_tables`
按 `idx_mapping` 把持久行拷到前向行（`block_table.py:173-225`），
`prepare_pos_seq_lens` 按同样顺序写 `seq_lens`。请求结束后后续请求的前向行号自动
前移，而它在持久张量里的行原地不动（`docs/design/model_runner_v2.md:21-30` 把 V1 的
`CachedRequestState` 与"整张量重排"列为被替换掉的设计）。代价是每步都要拷一遍块表，
但 `1024 × 128` 也就 128K 个 `int32`，一个 kernel 完事。

### 4.4 什么时候走图，padding 从哪来

判断顺序（`model_runner.py:1933` → `dp_utils.py:232-369` →
`cudagraph_utils.py:553-598`）：

```text
1. need_eager? (profile / encoder-decoder 处理 encoder 输入 / DP 有人要先 eager)
      -> NONE，用真实 num_tokens，不 padding
2. cudagraph_manager 已捕获图? (num_tokens > 0 且 _graphs_captured)
      -> 在 (num_tokens, num_active_loras) 候选表里找"最小的、够大的、兼容的"
3. 是 uniform decode（每请求 token 数相同且等于 decode_query_len）?
      -> 先试同 query_len 的解码图，按请求数查表
4. 都不匹配 -> NONE（eager），num_tokens 不 padding
```

"兼容"由 `_is_compatible` 判定（`cudagraph_utils.py:106-135`）：除 `num_tokens` 还要
看请求数是否装得下、`max_query_len` 是否在图承诺的上界内、LoRA 数是否匹配（不同
LoRA 数的捕获图里 kernel 分支不同）。

padding 有两个维度：**token padding** 是
`num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)`
（`model_runner.py:1502`），为的是 kernel grid 与捕获时一致；**request padding** 是
`num_reqs_padded = batch_desc.num_reqs or num_reqs`（`model_runner.py:1568`），只在
FULL 图下存在（PIECEWISE 把请求数当动态维度）。padding 无害靠三条：`slot = -1`
（不写 KV）、`query_start_loc` 长度为 0（不算 attention）、块表行清零。

### 4.5 ubatching 与 DP 同步为什么必须"点名"

DBO（dual batch overlap）把一批切成两个微批各跑一个线程，在 MoE 的 all-to-all 处
交接：一个微批通信时另一个在计算（`docs/design/dbo.md:7-28`）。它解决的是 DP+EP
部署里**专家 all-to-all 暴露的延迟**——这段通信没有计算可掩盖，只能靠另一个微批填；
TP 无 EP 时对应 `all-reduce-overlap`。

关键约束在 `sync_cudagraph_and_dp_padding`（`dp_utils.py:59-226`）：用长度 7 的
int32 张量做 `cpu_all_reduce_`，把"每个 rank 想怎么跑"合成共识：

七行字段各自怎么合成、为什么不能各 rank 不同：

| 行 | 字段 | 合成规则 | 为什么必须一致 |
|---|---|---|---|
| 0 | `num_tokens` | **max**（`dp_utils.py:206`） | 全体 padding 到同一个 token 数，否则集合通信的分片数不同 |
| 1 | `cg_mode` | **min**（`dp_utils.py:181-188`） | 有人要 eager 就全体 eager；混跑图与 eager 的 launch 序列不同 |
| 2 | `uniform_token_count` | 全等才采用，否则 None（`dp_utils.py:109-116`） | 变长解码图的上界必须是各 rank 都认可的同一个值 |
| 3 | `max_query_len` | 全员非 -1 时取 max，否则 None（`dp_utils.py:117-121`） | 同上：图的 `max_query_len` 承诺是全局属性 |
| 4 | `allow_ubatching` | **all**（全 1 才切，`dp_utils.py:127`） | 切微批要各 rank 同时切，否则一半在等一半在发 |
| 5 | `num_reqs` | max（只上报，见 `dp_utils.py:227`） | 不参与形状选择；本地 dispatch 仍用本地 `num_reqs` |
| 6 | `allow_skip_drafts` | **all**（`dp_utils.py:108`） | 草稿相关的集合通信要么全做要么全不做 |

不是为了公平，而是因为专家 all-to-all 是集合通信：rank 0 按 24 token 的图跑、rank 1
按 32 token 跑，两者发出的分片数不同，集合通信直接挂死。所以"什么时候切微批"必须每个
rank 点头，`batch_desc.num_ubatches` 是共识的结果而非本地决定。`dp_size == 1` 时这段
整个跳过（`dp_utils.py:313-329`）。

### 4.6 采样器：一次调用里塞进了多少东西

`Sampler.__call__` 只有两个入参：`logits`（`[total_num_logits, vocab_size]`）与
`input_batch`。per-request 采样参数都不在参数表里，而是通过 `idx_mapping` 从
`SamplingStates` 索引出来——即 `docs/design/model_runner_v2.md:161-163` 说的"用
间接寻址代替按 logit 展开状态"。

#### 4.6.1 参数处理顺序

vllm/v1/worker/gpu/sample/sampler.py:251-265

```python
        # Apply logits processors (native + any custom).
        for processor in self.logits_processors:
            logits = processor.apply(logits, ctx)

        # Forcing runs last so no stage can overwrite the forced end marker
        # or weaken it by scaling.
        self.thinking_budget_state.apply(logits, ctx)

        # Apply temperature in place.
        self.sampling_states.apply_temperature(
            logits, expanded_idx_mapping, idx_mapping_np
        )

        # Apply min_p in place.
        self.sampling_states.apply_min_p(logits, expanded_idx_mapping, idx_mapping_np)
```

`logits_processors` 的顺序在构造时就固定：`logit_bias` → `penalties` → `bad_words`
→ 自定义（`sample/sampler.py:70-76`）。注释说前两者不可交换：bias 是加法、penalties
是乘法。`thinking_budget` 放在所有 processor 之后，因为它要强制下一个 token 是推理
结束标记，任何后续缩放都可能削弱它；实现上**不是** mask（不是把别的 token 打成
`-inf`），而是把目标 token 的 logit 置成 `1.0e9`（`thinking_budget.py:358-366`），
这样 temperature 再大、top-k 再宽它也必然是 argmax，代价是它的 logprob 是假的。
temperature、min_p、top_k/top_p 依次作用，`apply_temperature` 有快速路径：整批
temperature 都 ∈ {0, 1} 时跳过 kernel（`sample/states.py:81-92`）。

#### 4.6.2 采样分岔与噪声

分岔在 Gumbel kernel，**greedy 与随机只差一个 `if`**：

vllm/v1/worker/gpu/sample/gumbel.py:189-212

```python
    if temp != 0.0 and APPLY_TEMPERATURE:
        # Match the behavior of _temperature_kernel: if that kernel uses
        # tl.div_rn, this must too.
        logits = logits / temp

    # fp32 is the default reduction dtype; fp64 is ~1/32-1/64x the throughput
    # on H100/Ada/Blackwell and empirically indistinguishable for Gumbel-max.
    if USE_FP64:
        logits = logits.to(tl.float64)
    if temp != 0.0:
        if IS_DRAFTING:
            pos = pos + _DRAFT_NOISE_SALT
        if USE_FP64:
            u = murmur3_uniform64(seed, pos, keys)
            gumbel_noise = -tl.log(-tl.log(u))
        else:
            u = murmur3_uniform32(seed, pos, keys)
            # Draw the large-noise tail (which decides the argmax winner) from
            # u -> 0, where fp32 has fine resolution. Avoid backend-specific
            # log1p while preserving precision in the winning tail.
            gumbel_noise = -tl.log(-_log1p_neg_stable(u))
        logits = tl.where(mask, logits + gumbel_noise, float("-inf"))

    return tl.max(logits, axis=0, return_indices=True)
```

`temp == 0` 时既不做除法也不加噪声，最后那行 `tl.max` 就是纯 argmax——这就是
greedy。`temp != 0` 时给每个 token 加 Gumbel 噪声再 argmax，等价于按 softmax 概率
采样。噪声由 `murmur3(seed, pos, token_id)` 生成，**无状态**：同一请求、同一位置、
同一 token id 永远抽到同一噪声，这是投机解码的草稿与验证能对上的前提（第 16 章）。

#### 4.6.3 logprob、融合采样器与输出契约

融合采样器（FlashInfer / XPU）有一个前提：**批里不能有 greedy 请求或显式 seed**
（`sampler.py:302-312` 的 `fused_sampler_eligible`），因为融合 kernel 不区分逐请求的
零温度。`logprobs` 走另一条路：`compute_topk_scores` 只对选中的 token 与 top-k 候选
算 logprob，不 materialize 整个词表的 log-softmax（`sampler.py:162-180`、
`docs/design/model_runner_v2.md:153-155`）。

这里补齐[第 10 章](../10-output-processing/README.md)留下的"第 0 列契约"：返回的
logprob 张量第 0 列永远是**实际采样到的那个 token**，top-k 候选从第 1 列起。写入点
就是 `sample/logprob.py:125-130` 的 `logprob_token_ids =
sampled_token_ids.unsqueeze(-1)` 再 `cat((logprob_token_ids, topk_indices))`——先采样
结果、后 top-k。所以下游读 `logprobs[:, 0]` 拿采样 token 的分数是安全的；至于后面几列
是 top-k 还是用户自选 token，取决于该请求的 `logprobs` 参数。

`SamplerOutput` 还带 `num_sampled` 与 `num_rejected`（`sampler.py:214-223`）：前者
在分块预填充时被 kernel 改成 0（`input_batch.py:530-560`），这就是"prefill 不产生
输出 token"在张量层面的实现；投机解码下这两个数决定接受/拒绝几个草稿。

### 4.7 输出字段与消费者

| 字段 | 类型 | 谁填 | 谁消费 |
|---|---|---|---|
| `req_ids` | `list[str]` | `sample_tokens` | `Scheduler.update_from_output` 把批内行对回请求（`scheduler.py:2463`） |
| `sampled_token_ids` | `list[list[int]]` | `AsyncOutput.get_output` | 调度器 → `EngineCoreOutputs` → 输出处理（第 10 章） |
| `logprobs` | `LogprobsLists` | 同上 | 输出处理与 OpenAI 响应 |
| `prompt_logprobs_dict` | `dict[str, LogprobsTensors]` | `prompt_logprobs_worker` | 同上（仅 `prompt_logprobs>0`） |
| `prompt_token_id_logprobs_dict` | `dict[str, Tensor]` | 同上 | 同上 |
| `kv_connector_output` | `KVConnectorOutput` | `kv_connector.post_forward` | 调度器处理失败接收、无效块与 mRoPE delta（`scheduler.py:2435-2452`） |
| `cudagraph_stats` | `CUDAGraphStat` | `make_cudagraph_stats` | 指标（第 20 章） |
| `num_drafted/verified_tokens_per_req` | `list[int]` | `_get_num_drafted_and_verified` | 投机解码统计（第 16 章） |

`sampled_token_ids` 是"每请求一个列表"而非二维张量（投机解码下各请求本步产出的
token 数不同）；`AsyncOutput.get_output` 里 `del token_ids[num_tokens:]`
（`async_utils.py:199-203`）就是在裁掉多出来的 padding 列。

## 五、边界、并发与错误路径

### 5.1 本步没有 token：三条早退路径

`total_num_scheduled_tokens == 0` 时，状态更新做完后直接 `kv_connector.no_forward`
并返回（`model_runner.py:1894-1899`）；`batch_desc.num_tokens == 0`（DP 下所有 rank
都没排到东西）时同样（`model_runner.py:1951-1954`）。这两条必须仍调 connector，
因为 KV 传输与 forward 无关。`execute_model_state is None`（上次抛过异常）时
`sample_tokens` 返回 `None`（`model_runner.py:2282-2284`），让引擎不至于崩在
`AttributeError` 上。

### 5.2 抢占：worker 侧看起来就是"删除 + 重新添加"

调度器抢占一个请求时把它放进 `preempted_req_ids`，`finish_requests` 把它与
`finished_req_ids` 合并后一起删除（`model_runner.py:1296-1303`）。所以对被抢占的
请求，worker 侧看到的是"结束"而不是"暂停"；下次它以 `scheduled_new_reqs` 的身份
回来，走 `add_requests` 的同一条路径（`model_runner.py:1319-1323`）。即行被释放、
`all_token_ids` 被覆盖，重算从位置 0 重新 prefill；保留现场做换出就要维护"哪一行还
属于一个不在批次里的请求"，正是 `docs/design/model_runner_v2.md:36-41` 想甩掉的。

### 5.3 分块预填充：一批里同时有 prefill 和 decode

`has_prefill` 为真才跑 `prepare_prefill_inputs`（`model_runner.py:1592-1602`）；
有 prefill 的批通常不能进解码图（`decode_graph_eligible = not has_prefill`，例外是
"单 token 扩展"，`model_runner.py:1459-1470`）；采样时 `num_sampled` 被置 0、不产出
token，但**已算过的 KV 保留**、`num_computed_tokens` 照常前进，这是分块预填充能跨步
推进的关键。

### 5.4 pipeline parallel：forward 与采样在不同 stage

非最后 stage 的 `execute_model` 返回 `IntermediateTensors`
（`model_runner.py:2264-2274`），由 `GPUWorker` 收/发，最后一个 stage 采样后广播回来。
两处容易错：只发送 `num_tokens`（未 padding）的部分，否则下一 stage 会多算；非最后
stage 的 `sample_tokens` 只做 `pp_handler.receive(...)` 与状态推进
（`model_runner.py:2293-2316`），完全不碰模型。

### 5.5 DP 不一致 = 死锁，不是慢

`sync_cudagraph_and_dp_padding` 里的 `cpu_all_reduce_` 是集合操作。若某 rank 因本地
异常提前返回、或走了 `total == 0` 的早退分支，而其他 rank 进入这个 all-reduce，
集合通信就会一直等。对策是把"是否参与"也变成共识：`should_skip_dp_coordination()`
时把张量广播成自己的值（`dp_utils.py:77-80`），保证全员要么都做、要么都不做。
`DPSyncState` 的字段注释里有一条硬约束："**Never add a per-rank value here**"
（`dp_utils.py:26-28`）：per-rank 值混进来，上层就会有人按它分支，分支结果在 rank
间不一致，下一步的集合通信形状就不同了。

### 5.6 异常与显存

`execute_model_state` 单槽且只在 `execute_model` 最后赋值，中途抛异常会留下"状态已
改、现场未存"的局面；真正的一致性靠上层，`EngineCore` 捕获异常后走 abort/重启路径
（第 7 章）。三处容易忽略的显存开销：`output_bin_counts` 是
`[max_num_reqs, vocab_size]` 的 int32（`sample/penalties.py:43-47`），1024 × 128K 时是 512 MiB，代码里有 TODO 承认
它"很少用但可能占几 GB"（公式是 `4 × max_num_reqs × vocab_size` 字节：1024 × 128K
= 512 MiB，2048 × 256K ≈ 2 GiB）；`all_token_ids` 默认放 UVA 而非显存
（`states.py:37-46`）；
`input_block_tables` 与各类输入缓冲按上界常驻、不随批次缩小——CUDA Graph 要求固定
地址的直接代价。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/worker/gpu/model_runner.py` | 2683 行 | `GPUModelRunner`：状态更新、组批、forward、采样、输出、图捕获入口 |
| `vllm/v1/worker/gpu/input_batch.py` | 759 行 | `InputBuffers`、`InputBatch`，以及填 `input_ids`/`positions`/`logits_indices` 的 kernel |
| `vllm/v1/worker/gpu/block_table.py` | 432 行 | 块表（权威/前向两份）、append、gather、slot mapping kernel |
| `vllm/v1/worker/gpu/cudagraph_utils.py` | 1175 行 | `BatchExecutionDescriptor`、`CudaGraphManager.dispatch`、捕获与 replay |
| `vllm/v1/worker/gpu/dp_utils.py` | 369 行 | `DPSyncState`、`sync_cudagraph_and_dp_padding`、`dispatch_cg_and_sync_dp` |
| `vllm/v1/worker/gpu/sample/sampler.py` | 357 行 | `Sampler`：参数处理顺序、融合采样器选择、`SamplerOutput` |
| `vllm/v1/worker/gpu/sample/gumbel.py` | 489 行 | Gumbel-max 采样 kernel（greedy 即 temp=0） |
| `docs/design/model_runner_v2.md` | 206 行 | MRV2 设计：持久状态与输入解耦、`StagedWriteTensor`、GPU 原生输入准备 |

## 常见误读

1. **"`execute_model` 返回的就是采样结果。"** 最后 PP stage 上它返回 `None`，采样在
   `sample_tokens` 里（`model_runner.py:2275`、`core.py:723-728`）。有些版本合成
   一次调用，读代码时先确认是哪种。
2. **"有一个持久批次对象，请求结束时要把后面的行前移 / `prune()`+`condense()` 负责
   压缩。"** 本 commit 这两个方法都不存在：持久的是 `RequestState` 的行，`InputBatch`
   每步按 `idx_mapping` 新建；移除 = 释放 `req_state_idx` + 下一份映射少一项。
3. **"padding 的 token 会污染结果。"** 它的 `slot = -1`、`query_start_loc` 长度为 0、
   块表行清零，三条保证它既不写 KV 也不参与 attention；`is_padding` 只影响 MoE 是否
   跳过这些 token。
4. **"`thinking_budget` 用 `-inf` 屏蔽其他 token。"** 它把目标 token 的 logit 置成
   `1.0e9`（`thinking_budget.py:366`），不是 mask，所以它输出的 logprob 不可信。
5. **"微批是每个 rank 自己决定的优化。"** 切的时机必须跨 DP rank 一致
   （`cpu_all_reduce_`），否则专家 all-to-all 的分片数不匹配，直接挂死。

## 自测

1. 某请求已算 40 token，`block_size=16`，块表第 2 项是 91。本步调度它算 3 个 token
   （位置 40、41、42）。写出三个 `slot`。若 `block_table[2]` 被误置为 0 且 0 是
   null block，会发生什么？
2. `query_start_loc` 为什么必须非递减？padding 行把它设成与最后一个请求的结尾相等，
   这依赖哪个前提？
3. `num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)` 在什么模式下
   两者会不同？eager 下为什么总相同？
4. 某请求第 5 步被调度、第 6 步被抢占、第 9 步重新调度。它的 `req_state_idx` 还和
   第 5 步一样吗？`all_token_ids` 里的内容还在吗？
5. 批里既有 greedy 请求又有 `temperature=0.8` 的请求。`fused_sampler_eligible`
   为什么是 `False`？两条请求各走 kernel 的哪条分支？
6. 一批 `num_tokens=100`、`num_reqs=7`（混合批），最近的图是 `(128 tokens, 8 reqs)`
   与 `(96 tokens, None)`。走哪张？若这 7 个请求各只有 1 个 token（纯解码），答案
   会变吗？
7. 分块预填充第 k 块（非最后一块）跑完，`Sampler` 的 `num_sampled` 是多少？
   `num_computed_tokens` 会前进吗？`sampled_token_ids` 里该请求对应什么？

<details>
<summary>答案</summary>

1. `40 // 16 = 2`、`40 % 16 = 8`，三个 token 都在逻辑块 2 内，偏移 8/9/10，
   `slot = 91*16 + {8,9,10} = {1464, 1465, 1466}`。若 `block_table[2] = 0` 且 0 是
   null block，它们会**写进 null block**、互相覆盖——这正是 `get_dummy_block_tables`
   要清零块表的原因。
2. attention 后端靠相邻两项之差得到每请求的 query 长度，递减会产生负长度，FA3 之类
   的 kernel 直接假设非递减（`model_runner.py:1572-1574`）；padding 行填 `num_tokens`
   依赖"最后一个真实请求的结尾就是 `num_tokens`"，即 `cumsum` 之和等于该值。
3. FULL CUDA Graph 下会不同：`batch_desc.num_tokens` 是"能覆盖本批的最小已捕获图"
   的大小，通常大于真实 token 数；eager 与 PIECEWISE 下 `dispatch` 返回的 descriptor
   用的就是真实 `num_tokens`（`cudagraph_utils.py:592-598`）。例外是 DP 同步时全体
   padding 到最大 rank 的 token 数，那次在 eager 下也发生。
4. 不一定一样。抢占 = 删除：第 6 步把槽位还回 `free_indices`，第 9 步 `add_request`
   用 `pop()` 取尾，中间若有别的请求进出，取到的可能是另一个槽位。`all_token_ids`
   的行没被清零，内容物理上还在，但**语义上已作废**：重新 `add_request` 会用调度器
   给的 `prefill_token_ids` 整行覆盖（`states.py:111`），因为重算从位置 0 开始。
5. 融合采样器（FlashInfer / XPU）不区分逐请求的零温度。关掉之后 greedy 请求走
   `temp == 0` 分支（纯 argmax），其余走 `temp != 0` 分支（除温度 + 加 Gumbel 噪声再
   argmax），两条分支在同一 kernel 内按请求取值分歧（`gumbel.py:189-212`）。
6. `(128, 8)`：`(96, None)` 覆盖不了 100 个 token；128 够大、8 个请求也装得下 7 个。
   若这 7 个请求各只有 1 个 token，`num_tokens` 就变成 7、`uniform_token_count=1`，
   于是先查"同 query_len 的解码图表"，索引 `n = ceil(num_tokens / query_len) = 7`
   （向上取整，源码里写作 `cdiv`，`cudagraph_utils.py:568-582`）。解码图表是按
   **请求数**建的索引（每张图承诺"我能装下 n 个请求"），所以命中的通常是 token 数远
   小于 128 的图——答案会变，而且更省。
7. `num_sampled = 0`（`_get_num_sampled_and_rejected_kernel` 在
   `seq_len < prefill_len` 时清零）。`num_computed_tokens` **会**前进：`post_update`
   里 `computed_delta = query_len - num_rejected`，`num_rejected` 也为 0，前进的是
   整段 query。`sampled_token_ids` 里该请求对应一个空列表。

</details>

## 延伸阅读

- `docs/design/model_runner_v2.md`：本章几乎所有"为什么"的出处。重点读第 1 节
  （持久批次与输入解耦）、第 3 节（去掉异步屏障）、第 4 节（`StagedWriteTensor`）。
- `docs/design/cuda_graphs.md`：五种图模式的取舍与降级规则；捕获与编译细节在
  [第 14 章](../14-compile-cudagraph/README.md)。
- `docs/design/dbo.md`：两种重叠调度（专家 all-to-all / TP all-reduce）、与 LoRA、
  PP、多模态的互斥限制。
- `vllm/v1/worker/gpu/model_runner.py` 前 20 行的文件头注释值得单独读：它要求这个
  文件"只放所有模型共用的代码"。这解释了为什么 2600 行里几乎看不到
  `if model_type == ...`——它们都在 `model_states/` 里。
- 上一站：[第 11 章 Executor、Worker 与分布式并行](../11-executor-worker/README.md)；
  下一站：[第 13 章 Attention 后端与自定义算子](../13-attention-backends/README.md)，
  那里的 `CommonAttentionMetadata` 就是本章步骤 6 产出的东西。
