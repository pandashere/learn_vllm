# 第 18 章：LoRA 与多模态

前 17 章里，模型权重是"一份"，输入是"一串 token"。本章两个特性都打破了这个前提：
LoRA 让同一部署里有多份"差量权重"，并且**按请求**选择用哪一份；多模态让输入里出现
不属于词表的东西（像素、波形），要先过另一个网络再进语言模型。

它们的共同点不是"都属于高级特性"，而是：**都在主模型之外挂东西，而且挂载物的生命
周期归引擎管理**。LoRA 挂的是线性层的低秩旁路，多模态挂的是 encoder 塔和它产出的
embedding。引擎要回答同样三个问题：请求里带什么、挂载物在显存里怎么放、一个 batch
里混着多个不同请求时怎么互不干扰。

不读这一章会卡住的地方有三个：`_try_schedule_encoder_inputs` 看着像多模态的额外校验，
其实在**改 token 预算**；`LoRAConfig.max_loras` 不是"最多能加载多少 adapter"；
`inputs_embeds` 里的多模态 embedding 并没有进 KV cache 的独立分区。

与相邻章节的分工：[第 6 章](../06-input-processing/README.md)讲到 `Request` 构造完为
止，本章接着讲它产出的 `mm_features` 被谁消费；[第 9 章](../09-kv-cache/README.md)讲
KV cache 分池，本章只讲 encoder cache 与它的关系；
[第 12 章](../12-model-runner/README.md)讲 `execute_model` 主干，本章只讲主干里多出来
的那几步。

## 本课定位

### 你将学会

- 区分 `LoRAConfig`（部署级容量）与适配器自身的 rank/alpha，说清 `max_loras` 与
  `max_cpu_loras` 各自约束什么。
- 复述适配器从"被请求"到"权重落进每层 stacked buffer"的路径，指出两级 LRU 各淘汰
  什么、为什么先加载后淘汰。
- 解释 `BaseLayerWithLoRA` 前向里 base GEMM 与 LoRA 支路的顺序，以及 punica 的
  shrink / expand 为什么这样切。
- 说清一个 batch 里 3 个请求用 3 个不同适配器（外加 1 个不用）时，kernel 怎么被一次
  launch 覆盖。
- 画出"文本 + 图片"请求从 renderer 到 decoder 的端到端图，指出 `PlaceholderRange`、
  `mm_features`、encoder cache、`inputs_embeds` 各自的位置。
- 解释 `EncoderCacheManager` 的记账口径（embeddings 而非 tokens）、淘汰时机，以及
  `free_encoder_mm_hashes` 如何把释放通知到 worker。
- 列出 LoRA 与量化 / CUDA Graph / 前缀缓存 / 投机解码的边界，以及多模态的预算边界。

### 前置知识

- [第 6 章 输入处理](../06-input-processing/README.md)：`EngineCoreRequest`、`Request`
  的字段，`mm_features` 在那里首次出现。
- [第 9 章 KV cache](../09-kv-cache/README.md)：块、显存池、前缀缓存的哈希链。
- [第 12 章 GPU ModelRunner](../12-model-runner/README.md)：`InputBatch`、
  `inputs_embeds`、CUDA Graph 接入点；以及 LoRA 的形式 `y = Wx + (alpha/r)·B(Ax)` 与
  SGMV（Segmented Gather Matrix-Vector）要解决的"一个 batch 内多组权重"问题。

### 本章不深入

- 支持哪些多模态模型、哪些架构能开 encoder CUDA Graph：只给机制与结论，清单见
  `docs/design/cuda_graphs_multimodal.md`。
- LoRA 的 MoE 变体（2D/3D 布局、EP 切分）属
  [第 15 章](../15-model-layers/README.md)。
- **EPD（encode–prefill–decode 分离）与 EC connector 本课程不展开**，这里只给定位：
  EPD 把 encoder 塔单独跑成一个 `--mm-encoder-only` 实例
  （`vllm/config/multimodal.py:413-418`），prefill/decode 实例不再加载视觉塔；两段之间
  传的是 **encoder 输出（embedding）而不是 KV**，走 EC connector
  （`vllm/distributed/ec_transfer/ec_transfer_state.py:26-40`，producer/consumer 两侧；
  与第 19 章的 KV connector 是两套接口）。
  背景见 `docs/features/disagg_encoder.md`。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 适配器 | adapter | 一份 LoRA 差量权重，含每层的 A/B | `vllm/lora/lora_model.py:58` |
| 秩 | rank (`r`) | A/B 的中间维度，决定表达力与显存 | `vllm/lora/peft_helper.py:28` |
| LoRA 槽位 | lora slot | GPU 上同时活跃的适配器编号 | `vllm/lora/model_manager.py:121` |
| 解析器 | resolver | 由名字查路径的插件 | `vllm/lora/resolver.py:14` |
| 占位符 | placeholder token | `<image>` 之类，tokenize 后展开成 N 个 token | `vllm/multimodal/inputs.py:121` |
| 占位符区间 | `PlaceholderRange` | 一个 item 在 prompt 里占的区间 | 同上 |
| 多模态特征 | mm feature | 一个 item 的模态 + 哈希 + 区间 + 数据 | `vllm/multimodal/inputs.py:343` |
| 多模态哈希 | `identifier` | 内容哈希；开塔 LoRA 时加适配器前缀 | `vllm/v1/engine/input_processor.py:313-333` |
| encoder cache | encoder cache | 按 item 缓存 encoder 输出 | `vllm/v1/core/encoder_cache_manager.py:25` |

## 一、模块总览：它在系统里的位置

`vllm/lora/` 负责：读适配器权重、把它塞进预分配的显存槽、在每次 forward 前把
"哪个 token 用哪个槽"喂给 kernel。它**不**负责：决定请求用哪个适配器（那是请求字段）、
决定淘汰谁（那是 LRU + 容量参数）、改写 base 权重（从不改写）。

`vllm/multimodal/` 负责：媒体解码与预处理（在 API server 进程）、占位符与 item 的对应
关系、按 item 缓存预处理结果。`vllm/v1/worker/gpu/mm/` 负责：跑 encoder、缓存输出、把
输出拼进 `inputs_embeds`。它**不**负责决定什么时候编码（那是调度器的预算与容量）。

谁在哪个进程、管哪一层，用一张表说清（括号里是本章对应小节）：

| 层 | LoRA | 多模态 |
|---|---|---|
| 请求级（API server） | 请求字段带 `LoRARequest`；解析器插件按名字找路径（§3.3） | renderer 跑 processor，产出 `mm_features`（§3.4） |
| 调度器（engine core） | 不参与：只把请求的 `lora_request` 带下去 | `EncoderCacheManager` 记账/淘汰，决定本步排哪些 encoder 输入（§3.5/§3.6） |
| worker（GPU） | `LoRAModelManager` 槽表 + 包装层的 stacked buffer，forward 时 punica 叠加（§3.1/§3.2） | `EncoderRunner` 跑 ViT，`EncoderCache` 存输出，拼进 `inputs_embeds`（§3.7） |

跨进程传的东西很少：`mm_features`（API server → engine core → worker）、
`free_encoder_mm_hashes`（engine core → worker，告诉它可以删哪些 encoder 输出）、
`NewRequestData.lora_request`（engine core → worker，
`vllm/v1/core/sched/output.py:51`；worker 在 `vllm/v1/worker/gpu/model_runner.py:1360`
把它塞进 `LoraState`）。`LoRAMapping` 不走这条线，它由 worker 按本步调度结果现算。

## 二、关键数据结构

### 2.1 `LoRAConfig`：部署级容量，不是适配器属性

`vllm/config/lora.py:35-55`

```python
    max_lora_rank: MaxLoRARanks = 16
    """Max LoRA rank."""
    max_loras: int = Field(default=1, ge=1)
    """Max number of LoRAs in a single batch."""
    split_k_reduction: Literal["atomic", "kernel"] = "atomic"
    """Triton LoRA linear shrink split-K reduction. `atomic` (default):
    accumulate partial results using atomic adds in one kernel.
    `kernel` sums FP32 partials in a separate fixed-order kernel.
    # …
    """
    fully_sharded_loras: bool = False
    """By default, only half of the LoRA computation is sharded with tensor
    parallelism. Enabling this will use the fully sharded layers. At high
    sequence length, max rank or tensor parallel size, this is likely faster.
    """
    max_cpu_loras: int | None = None
    """Maximum number of LoRAs to store in CPU memory. Must be >= than
    `max_loras`."""
```

这张表里没有 `r`，也没有 `alpha`——**rank 与 alpha 属于适配器（`adapter_config.json`），
`LoRAConfig` 只声明"我给得起多大的槽"**。

| 字段 | 主要读者 | 约束什么 |
|---|---|---|
| `max_lora_rank` | `create_lora_weights`、`validate_legal` | 缓冲区秩宽；适配器秩超过即拒绝加载 |
| `max_loras` | `lora_slots` → 槽表、punica 活跃数上界 | 一次 forward 里同时活跃的适配器数 |
| `max_cpu_loras` | `LoRAModelManager.capacity` | 常驻 CPU 内存的适配器数（默认 = `max_loras`） |
| `fully_sharded_loras` | `can_replace_layer` 装饰器、切分维度 | A/B 在 TP 上切多少 |

rank 与缩放来自 PEFT 配置：`vllm/lora/peft_helper.py:124-127` 里 `use_rslora` 决定用
`alpha/sqrt(r)` 还是 `alpha/r`；`:195-205` 的 `validate_legal` 对比 `max_lora_rank`，
顺便拒绝 bias、DoRA 等未支持特性。**校验在加载时**，不会拖到第一次 forward。

### 2.2 `LoRARequest`：请求级携带

`vllm/lora/request.py:26-44`

```python
    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    base_model_name: str | None = msgspec.field(default=None)
    load_inplace: bool = False
    is_3d_lora_weight: bool = False
    # …
    def __post_init__(self):
        if self.lora_int_id < 1:
            raise ValueError(f"id must be > 0, got {self.lora_int_id}")

        # Ensure lora_path is not empty
        assert self.lora_path, "lora_path cannot be empty"
```

它是 `msgspec.Struct` + `array_like=True`（要跟 `EngineCoreRequest` 跨进程，数组编码
省字段名）；`lora_int_id >= 1` 是因为 `0` 被征用为"无 LoRA"
（`vllm/v1/worker/gpu/lora_utils.py:17`）；`__eq__` 只看 `(lora_name, lora_int_id)`，
因为同名适配器被重新加载会拿到新 id，而旧请求可能还在跑。

### 2.3 `PlaceholderRange` 与 `MultiModalFeatureSpec`

`vllm/multimodal/inputs.py:137-147`

```python
    offset: int
    """The start index of the placeholder in the prompt."""

    length: int
    """The length of the placeholder."""

    is_embed: "torch.Tensor | None" = None
    """
    A boolean mask of shape `(length,)` indicating which positions
    between `offset` and `offset + length` to assign embeddings to.
    """
```

`offset`/`length` 是**展开后**的 feature token 区间，不是原始 `<image>` 那一个 token。
`is_embed` 服务"区间内只有部分位置真的吃 embedding"的模型（音视频交错的 Omni 类）；
`get_num_embeds()` 数的是 mask 里 True 的个数而非 `length`
（`vllm/multimodal/inputs.py:154-158`）。这个差别会一路传到 cache 记账口径，是本章最
容易读错的地方之一。

包着它的是 `MultiModalFeatureSpec`（`vllm/multimodal/inputs.py:343-396`）。五个字段按
"三个身份 / 一个位置 / 一份数据"记：

- **三个身份**：`modality` 决定走哪个 encoder、怎么分批；`identifier` 是**唯一的缓存键**；
  `mm_hash` 是纯内容哈希（两者关系见下表）。
- **一个位置**：`mm_position`，就是上面的 `PlaceholderRange`。调度器用它判断"本步要不要
  编码这个 item"，worker 用它把 encoder 输出切到正确行（§3.7）。
- **一份数据**：`data`，一个 `MultiModalKwargsItem`，键如 `pixel_values`。它是"一批 item"
  的 kwargs 拆开后属于**这一个** item 的那份，拆分规则由 `MultiModalFieldConfig` 决定
  （`flat` / `batched` / `shared` 等）：同一请求里两张尺寸不同的图，HF processor 会先把
  它们拼成一个 `pixel_values` 批张量并记下每张占哪几行
  （`vllm/multimodal/inputs.py:566-600`），拆出来的才是能单独喂给 ViT 的那块。命中
  receiver cache 时 `data=None`，tensor 不必再跨进程传一遍。

`identifier` 与 `mm_hash` 在源码里都出现过，口径必须钉死：

| 字段 | 是什么 | 谁生成 | 用途 |
|---|---|---|---|
| `identifier` | 内容哈希；开 `enable_tower_connector_lora` 时再拼适配器前缀 | `InputProcessor._get_mm_identifier`（`vllm/v1/engine/input_processor.py:313-333`） | **所有缓存的键**：encoder cache、前缀缓存额外键、worker 的 `encoder_outputs` |
| `mm_hash` | 纯内容哈希，不含适配器前缀 | 渲染器算，`InputProcessor` 原样带入 | 诊断、与远端/外部缓存对齐、跨适配器比较"是不是同一张图" |

源码里有几处变量名叫 `mm_hash`、值却取自 `mm_feature.identifier`（例如 §3.6 里
`mm_hash = mm_feature.identifier`），那是历史命名：**作为键的值永远是 `identifier`**。

配置侧对应 `MultiModalConfig`（`vllm/config/multimodal.py:333-383`）：
`limit_per_prompt` 是准入上限，也是估算"最大 item 多大"、决定 encoder cache 容量的
基准；`mm_processor_kwargs` 只影响处理器行为（`num_crops`、`min_pixels`），不影响调度；
`mm_device_do_normalize` 决定归一化在 CPU 还是 GPU 做
（`docs/design/mm_processing.md` 第 43-71 行），它会让 `pixel_values` 变成 `uint8`。

## 三、主流程逐步拆解

### 3.1 LoRA：从加载到挂进线性层

**装载**。入口是 `WorkerLoRAManager._load_adapter`（`vllm/lora/worker_manager.py:106-206`）：
用模型的 `supported_lora_modules` 与 `packed_modules_mapping` 算出"期望哪些模块有
LoRA"，读 `adapter_config.json` 得 `PEFTHelper` 并 `validate_legal`，再由
`LoRAModel.from_local_checkpoint` 读成 `{module: LoRALayerWeights(lora_a, lora_b)}`。
权重先落在 **CPU**（`device="cpu"`，同文件 `:171-183`）——这是两级 LRU 的前提。

**改模型结构（一次性，加载后、捕图前）**。`GPUModelRunner` 在
`vllm/v1/worker/gpu/model_runner.py:430-433` 创建 manager，manager 遍历
`named_modules()`，命中就用 `from_layer` 造一个 `BaseLayerWithLoRA` 子类并
`replace_submodule`（`vllm/lora/model_manager.py:588-595`）。所以"挂进线性层"的真相是：
**把 `LinearBase` 换成一个包装器**，包装器持有 `base_layer` 引用和一份形状固定的显存，
base 权重一个字节没动。

**权重进槽**。请求带着 `LoRARequest` 进来后，worker 先注册再激活：

`vllm/lora/model_manager.py:355-373`

```python
    def activate_adapter(
        self,
        lora_id: int,
    ) -> bool:
        """Move LoRA into a GPU buffer to be used in the forward pass."""
        if lora_id in self._active_adapters:
            return False
        first_free_slot = next(
            (
                (i, lora_id)
                for i, lora_id in enumerate(self.lora_index_to_id)
                if lora_id is None
            ),
            None,
        )
        if first_free_slot is None:
            raise ValueError("No free lora slots")
        index, _ = first_free_slot
        lora_model = self._registered_adapters[lora_id]
        # …
```

后面是"遍历 `self.modules`、对每层 `set_lora(index, A, B)`、没权重就 `reset_lora`"，
最后写 `self._active_adapters[lora_id] = None` 与
`self.lora_index_to_id[index] = lora_model.id`（同文件 `:410-412`）。两个不变量：
`lora_index_to_id` 长度恰为 `max_loras`；同一适配器最多占一个槽。`set_lora` 是
`copy_(non_blocking=True)` 到 stacked buffer 的子视图（`vllm/lora/layers/base_linear.py:165-191`），
不重新分配显存。缓冲区形状是 `(max_loras, 1, max_lora_rank, in)` 与
`(max_loras, 1, out, max_lora_rank)`（同文件 `:136-157`），所以单层静态开销约
`max_loras × max_lora_rank × (in + out) × dtype_bytes`，与"当前加载了几个适配器"无关。

代进数量级：Llama-7B、hidden=4096、fp16、`max_loras=16`、`max_lora_rank=16`，一个
4096×4096 投影的槽位是 `16×16×(4096+4096)×2B ≈ 4 MB`；一层按 Q/K/V/O + gate/up/down
七个投影算约 28 MB，32 层合计约 0.9 GB。这就是"把 `max_loras` 从 1 调到 16"的真实代价，
也是为什么默认值只有 1。

`fully_sharded_loras` 只改"切哪一刀"：默认各切一半，开启后两者都在 TP 上切满。
`split_k_reduction` 决定 shrink 的分片结果怎么归约：`atomic` 在同一个 kernel 里用原子加
累加（快，但浮点求和顺序不定）；`kernel` 另起一个固定顺序的求和 kernel（结果可复现，
`VLLM_BATCH_INVARIANT=1` 会选它）。

**forward 里拼接**：

`vllm/lora/layers/base_linear.py:211-246`

```python
    def _apply_sync(
        self, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        apply = partial(self._get_quant_method().apply, self.base_layer, bias=bias)
        output = apply_flattened(apply, x)
        return self._apply_lora_to_output(x, output)
    # …（下面已是另一个函数：_apply_lora_to_output，同文件 :223 起）
        if x.ndim == 3 and output.ndim == 3:
            output = output.flatten(0, 1)
            x = x.flatten(0, 1)

        lora_output: torch.Tensor | None = self.punica_wrapper.add_lora_linear(
            output, x, self.lora_a_stacked, self.lora_b_stacked, 1.0, self.output_slices
        )
        if not current_platform.can_update_inplace():
            output = lora_output
```

顺序是"先 base 后 LoRA"：`quant_method.apply` 算 `Wx`（可能已是量化 kernel），punica
再把 `scale·B(Ax)` 加上去；GPU 实现在 `output` 上原地累加（返回 `None`），只有
`can_update_inplace()` 为假时才换成新张量。扁平化两行是为兼容要求 3 维输入的多模态
encoder，末尾会 `reshape` 回去（同文件 `:241-244`）。

这条支路还解释了"LoRA 能叠在量化 base 上"：包装层声明
`requires_unquantized_input = True`（同文件 `:73-76`），上游的激活量化融合看到这个标志
就返回 `None`（`vllm/model_executor/layers/fusion/quant_activation.py:82-86`），从而把
浮点 `x` 交给包装层——base kernel 自己在内部量化，LoRA 支路要浮点算 `x@A`。**不是把
A/B 也量化**。

**punica 的 shrink / expand**（`vllm/lora/punica_wrapper/punica_gpu.py:246-274`）：先
`x@Aᵀ → (tokens, r)`，再 `buffer@Bᵀ → (tokens, out)` 加回输出，中间 buffer 用 fp32。
不直接算 `B@A` 是因为那等于把差量物化成 `(out, in)` 大矩阵，既费显存又丢掉"按秩省算力"
的意义；传入的 `scale` 是 `1.0`，因为 `alpha/r` 在加载时已折进权重。

### 3.2 一个 batch 里多个适配器：三级映射 + 一次 launch

三层映射逐级收窄：请求 → 适配器 id（`LoraState.lora_ids[req_index]`，无 LoRA 记 `0`，
`vllm/v1/worker/gpu/lora_utils.py:84-99`）；id → 槽号（`convert_mapping` 映到
`0..max_loras-1`，无 LoRA 记 `-1`，`vllm/lora/punica_wrapper/utils.py:94-111`）；
token → 槽号（`make_lora_inputs` 用 `lora_ids[idx_mapping].repeat(num_scheduled_tokens)`
展开，`vllm/v1/worker/gpu/lora_utils.py:103-116`）。kernel 只认"第几行 stacked buffer"，
所以这一层必需。`_set_active_loras` 把它包成 `LoRAMapping` 交给 manager
（`vllm/v1/worker/lora_model_runner_mixin.py:58-64`），后者再更新 punica 元数据：

`vllm/lora/ops/triton_ops/lora_kernel_metadata.py:132-165`

```python
        # token_indices_sorted_by_lora_ids
        _, token_indices_sorted_by_lora_ids = torch.sort(
            token_lora_mapping, stable=True
        )
        # start gpu transfer
        self.token_indices_sorted_by_lora_ids[:num_tokens].copy_(
            token_indices_sorted_by_lora_ids, non_blocking=True
        )

        # active_lora_ids, num_tokens_per_lora
        lora_ids, num_tokens_per_lora = torch.unique(
            token_lora_mapping, sorted=True, return_counts=True
        )
        self.active_lora_ids[: lora_ids.size(0)].copy_(lora_ids, non_blocking=True)
        self.num_tokens_per_lora[: num_tokens_per_lora.size(0)].copy_(
            num_tokens_per_lora, non_blocking=True
        )
        # …（num_active_loras 会向上取整到已捕获的档位，见第五节）
        # lora_token_start_loc
        lora_token_start_loc = torch.cumsum(num_tokens_per_lora, dim=0)
        self.lora_token_start_loc[1 : 1 + lora_token_start_loc.size(0)].copy_(
            lora_token_start_loc, non_blocking=True
        )
```

它把"每个 token 属于哪个槽"变成"按槽分段的连续 token 序列"：稳定排序给出重排索引，
`num_tokens_per_lora` + `lora_token_start_loc` 给出每段在重排序列里的起止。于是
kernel 的 grid 第 3 维就是 `lora_idx`，一次 launch 覆盖所有适配器：

`vllm/lora/ops/triton_ops/lora_shrink_op.py:154-167`

```python
    slice_id = tl.program_id(axis=1)
    lora_idx = tl.program_id(axis=2)

    lora_id = tl.load(lora_ids + lora_idx)
    if lora_id == -1:
        # Early exit for the no-lora case.
        return

    lora_m_size = tl.load(num_tokens_per_lora + lora_idx)

    cta_m_offset = pid_m * BLOCK_M
    if cta_m_offset >= lora_m_size:
        # Early exit CTA.
        return
```

每个 CTA 只处理自己槽的那一段，行索引从
`token_indices_sorted_by_lora_ids + lora_token_start_loc[lora_idx]` 开始取。这就是 SGMV
落到 GPU 上的样子：不是每个适配器一次 kernel（那样 3 个适配器要 3 次 launch），而是一次
launch 用 grid 维区分。没有适配器的 token 被归到 `-1` 这个桶，它的 CTA 立刻退出。
prefill 路径上还有个前置优化：`compute_meta` 把**相邻且同 LoRA 的请求合并**成一段
（`vllm/lora/punica_wrapper/utils.py:15-48`）。

### 3.3 LoRA 的内存管理与 resolver

manager 里有两个 LRU（`vllm/lora/model_manager.py:114-119`）：`_registered_adapters`
容量 `max_cpu_loras`，装 CPU 上的 `LoRAModel`，淘汰时回调 `deactivate_adapter` 顺带释放
GPU 槽；`_active_adapters` 容量 `lora_slots`，淘汰时把 `lora_index_to_id` 对应位置置
`None`。换入换出在 `LRUCacheLoRAModelManager.activate_adapter`（同文件 `:1489-1501`）：
槽满先 `remove_oldest()` 再找空槽。加载顺序是"先加载、后淘汰"
（`vllm/lora/worker_manager.py:327-348`），代价是注册表短暂超容量一个——**正确性优先于
容量精确**。

"从哪找适配器"是扩展点：`LoRAResolver.resolve_lora(base_model_name, lora_name)`
（`vllm/lora/resolver.py:14-41`）+ 模块级注册表（同文件 `:44-95`）。调用方在 API server
的 `OpenAIServingModels.resolve_lora`（`vllm/entrypoints/openai/models/serving.py:303-349`）
按注册顺序逐个尝试，命中后分配新 `lora_int_id` 再 `engine_client.add_lora`；某个
resolver 找到但加载失败会继续试下一个。前提是 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=true`
且 `VLLM_PLUGINS` 里列出插件（`docs/design/lora_resolver_plugins.md` 第 17-41 行）；
不设 `VLLM_PLUGINS` 时全部加载，设空串则一个都不加载。内置 `filesystem_resolver`
（要求 `VLLM_LORA_RESOLVER_CACHE_DIR`）与 `hf_hub_resolver`。

### 3.4 多模态：processor 在哪一侧，产出什么

先把"在哪做"钉死：**预处理在 API server 进程，encoder 前向在 worker**。`InputProcessor`
构造时用 `MultiModalBudget` 只为拿 `encoder_cache_size` 做准入校验
（`vllm/v1/engine/input_processor.py:84-90`），真正跑 HF processor 的是 renderer 持有的
`BaseMultiModalProcessor`。

为什么 tokenize 与 mm 处理要分两步？`docs/design/mm_processing.md` 第 3-5 行说得很直接：
vLLM 先 tokenize 再做多模态处理，所以处理器**看不到原始文本**。而 HF 的 processor 本来
要"读文本、把 `<image>` 换成 N 个 feature token"。vLLM 用两条补丁补回这个信息：
**Dummy Input Text**（每个模型定义"给定 item 个数时假文本长什么样"，只为拿到处理后的
张量与 token 数，同文档第 7-20 行）和 **Prompt Update Detection**（用 `PromptUpdate`
声明"该替换成多少个 feature token"，由 vLLM 自己在已 tokenize 的 id 序列上复制，同文档
第 22-33 行）。净效果：`prompt_token_ids` 里那段本来就是 N 个重复 token，vLLM 只需记住
"从第几个到第几个"——这就是 `PlaceholderRange`。

**占位符 → `mm_features`**：

`vllm/v1/engine/input_processor.py:563-590`

```python
            # …（把三个字典拉平，并按 item 在输入序列中的位置排序）
            sorted_mm_idxs = argsort_mm_positions(decoder_mm_positions)

            mm_features = []
            for modality, idx in sorted_mm_idxs:
                base_mm_hash = decoder_mm_hashes[modality][idx]
                mm_item = decoder_mm_inputs[modality][idx]
                # …
                mm_features.append(
                    MultiModalFeatureSpec(
                        data=mm_item,
                        modality=modality,
                        identifier=self._get_mm_identifier(
                            base_mm_hash,
                            lora_request,
                        ),
                        mm_position=decoder_mm_positions[modality][idx],
                        mm_hash=base_mm_hash,
                        # …
                    )
                )
```

排序是必需的：后面所有窗口查询都假设按 `offset` 有序，用二分
（`vllm/multimodal/utils.py:138-158`）。`_get_mm_identifier`
（`vllm/v1/engine/input_processor.py:313-333`）是两条链的交点：开
`enable_tower_connector_lora` 时，同一个 `mm_hash` 会加上
`hash(lora_name, lora_path)` 前缀，因为塔的 LoRA 改变了 embedding 内容，不同适配器不能
共享 encoder 输出。

**随请求下发：三层 cache 别混**。"receiver cache" 是相对"发送方"说的：API server 渲染
完把 `mm_features` 发给 engine core，engine core 记下"这个 item（按 `mm_hash` 认）我发
过"，下次再遇到就把 `data` 置 `None`——这就是它省的 IPC：**预处理结果只传一次**。它缓存
的是"下发的 mm kwargs（或其共享内存句柄）"，不是 ViT 输出。

| cache | 在哪个进程 | 键 | 存什么 | 命中省掉什么 |
|---|---|---|---|---|
| `renderer.mm_processor_cache` | API server 每个进程 | `mm_hash` | HF processor 的产出（`pixel_values` 等） | 重跑 processor（Qwen2-VL 那类很慢，`docs/design/mm_processing.md:35-39`） |
| `EngineCore.mm_receiver_cache` | engine core（每 DP 一份） | `mm_hash` | "已下发过"这一事实 / 共享内存句柄 | 再一次跨进程传 tensor（`vllm/v1/engine/core.py:224`、`:1304-1307`） |
| `WorkerBase.mm_receiver_cache` | worker | `mm_hash` | 仅 `mm_processor_cache_type=shm` 时存在，指向共享内存 | 反序列化（`vllm/v1/worker/worker_base.py:387-390`；`lru` 模式下 worker 侧为 `None`，见 `vllm/multimodal/cache/factories.py:90-98`） |
| `EncoderCache` | worker 显存 | `identifier` | ViT 输出张量 | 重跑 encoder（`vllm/v1/worker/gpu/mm/encoder_cache.py:10-18`） |

前三个都在主机内存里，按 `mm_processor_cache_gb` 计量（`shm` 模式另有
`mm_shm_cache_max_object_size_mb` 等参数），总占用是
`mm_processor_cache_gb × (api_server_count + data_parallel_size)`
（`vllm/config/multimodal.py:388-399`）。TP>1 时还要多一层：大张量按现有通道会向
每个本地 reader 各发一次（约 N 次拷贝），`docs/design/shm_tensor_arena.md:25-33` 描述的
共享内存 arena 就是把它降到"1 次拷贝 + 固定页 DMA"。真正让 worker 能复用的是
`identifier` 稳定：`data` 只在**要算** ViT 输出时有用，算过之后存在 `EncoderCache` 里。

### 3.5 调度：预算与容量如何反作用于 token 预算

调度器为多模态请求多做四件事，全在 `_try_schedule_encoder_inputs`
（`vllm/v1/core/sched/scheduler.py:2153-2366`）：算本步窗口
`[num_computed_tokens, +num_new_tokens)` 并用二分找出相交的 item；逐个判"已缓存？
能分配？"；能分配就**从 `encoder_compute_budget` 扣掉该 item 的 embedding 数**；不能
分配就**把 `num_new_tokens` 截到该 item 之前**。

片段里出现的局部量都有明确来历，且**每个调度步重新初始化**
（`vllm/v1/core/sched/scheduler.py:768-771`）：`num_new_tokens` 的上限来自本步剩余 token
预算（`max_num_batched_tokens` 减去已排的），`encoder_compute_budget` 初值是
`self.max_num_encoder_input_tokens`，`num_embeds_to_schedule` 是**本请求**在**本步**
已排的 embedding 累计，`mm_hashes_to_schedule` 只用于本步内去重（同一张图在一个请求里
出现两次，不重复编码）。

`vllm/v1/core/sched/scheduler.py:2322-2358`

```python
            if needs_readmission or not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input. …
                    num_new_tokens = min(
                        num_new_tokens, start_pos - num_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break
            # …
            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
            encoder_inputs_to_schedule.append(i)
```

两个分支的区别：正常情况截到 item 之前（本步仍推进）；若前缀缓存已算过 item **之后**
的 token 就没得退，本步只能排 0 个 token——这正是 `scheduler.py:894-912` 那个
`continue` 分支注释"2. The encoder budget is exhausted. 3. The encoder cache is
exhausted."的来源。

代进数字。设 `max_num_batched_tokens=1024`、模型最大 item 是 576 个 embedding（于是启动
时 `max_num_encoder_input_tokens` 被抬到 576、`encoder_cache_size` 至少 576）；一个请求
的 prompt 是 300 个文本 token + 一张 576 的图：

- **命中**（同一张图已有别的请求在跑）：`check_and_update_cache` 返回 True，本步不算
  encoder，`num_new_tokens` 可以是 876（文本 + 图一起），encoder 预算一点不扣。
- **未命中且放得下**：`can_allocate` 通过，本步排 876 个 token，`encoder_compute_budget`
  从 576 扣到 0——**同一步里第二个新图**就会被预算挡住，只能下步再排。
- **未命中且放不下**（`encoder_cache_size=600`，已被另一个请求占着 576）：本步
  `num_new_tokens` 截到 300（只排图之前的文本）；下一步窗口从图开头开始、cache 仍满，
  于是走 `else` 排 0，请求在 waiting 里等别人 `free()`（§3.6）。

顺带解释一条"不会发生"的配置：若 `max_num_encoder_input_tokens` 比单个 item 还小，这个
请求永远排不进去。`compute_mm_encoder_budget` 在启动期就把它抬到最大 item，所以线上不会
出现这种死锁；关掉分块预填充时同理（§3.5 末段）。

预算分两个量（`vllm/config/scheduler.py:176-198`）：`max_num_encoder_input_tokens`
（一步能做多少 encoder 工作，字段 TODO 明写 "not currently configurable"，默认等于
`max_num_batched_tokens`）与 `encoder_cache_size`（能存多少 embedding）。后者由
`compute_mm_encoder_budget` 抬到"至少装得下一个最大 item"，并在
`disable_chunked_mm_input=True` 且单 item 大于 `max_num_batched_tokens` 时启动期
`ValueError`（`vllm/v1/core/encoder_cache_manager.py:436-463`）。

### 3.6 encoder cache：键、记账与淘汰

`EncoderCacheManager` 在调度器进程里记账，显存由 worker 的 `EncoderCache` 持有
（`vllm/v1/worker/gpu/mm/encoder_cache.py:10-18`），两边用同一个 `identifier` 对齐。
所有权是引用集合：

```text
 cached:            mm_hash -> {req_id, ...}     # 空集 = 还在，但无人引用
 num_embeds_by_hash mm_hash -> embedding 数
 freeable:          OrderedDict(mm_hash -> n)    # 零引用、可立即回收，按插入序淘汰
 freed:             [mm_hash, ...]               # 本步真的被淘汰的，发给 worker
```

**分配**（`vllm/v1/core/encoder_cache_manager.py:288-310`）：

```python
        mm_hash = request.mm_features[input_id].identifier
        request_id = request.request_id
        if mm_hash not in self.cached:
            self.cached[mm_hash] = set()

        num_encoder_embeds = request.get_num_encoder_embeds(input_id)
        # …（同一 mm_hash 的 embedding 数必须与已记录的一致）

        # …（淘汰已在 can_allocate() 完成，所以这里一定装得下）
        assert self.num_free_slots >= num_encoder_embeds
        assert self.num_freeable_slots >= num_encoder_embeds

        self.cached[mm_hash].add(request_id)
        self._add_cached_input_id(request_id, input_id, mm_hash)
        self.num_free_slots -= num_encoder_embeds
        self.num_freeable_slots -= num_encoder_embeds
```

这些断言把不变量写死了：容量一定够、同哈希的 embedding 数稳定（被省略的那条）、
`allocate` 只能在 `can_allocate` 返回 True 之后调（docstring 原话："This method assumes
can_allocate() returned True for the same input."）。**淘汰不在这里做**——`can_allocate` 返回前已把
零引用老条目从 `freeable` 弹出并记进 `freed`（同文件 `:268-275`），注释明说
"physical memory is not freed until model runner is notified by the scheduler output"。

**释放**（`vllm/v1/core/encoder_cache_manager.py:353-377`）：

```python
        # …（同一请求重复的同一张图只算一份引用，要等最后一次出现释放）
        if mm_hash in self.request_hash_refs.get(req_id, ()):
            return
        self.cached[mm_hash].discard(req_id)
        if not self.cached[mm_hash]:
            num_encoder_embeds = self.num_embeds_by_hash[mm_hash]
            self.freeable[mm_hash] = num_encoder_embeds
            self.num_freeable_slots += num_encoder_embeds

    def free(self, request: Request) -> None:
        """Free all encoder input cache reference held by *request*.
        # …
        """
        for input_id in list(self.get_cached_input_ids(request)):
            self.free_encoder_input(request, input_id)
```

`free` **不释放显存**，只摘引用并挂进 `freeable`；真正的回收等下一次 `can_allocate`
需要空间。延迟是有意的：同一请求的多个 item 可能在不同 chunk 被访问，立即释放会逼后面
几步重新编码。`get_freed_mm_hashes()`（同文件 `:379-404`）把"本步真的死掉"的键交给
调度器，经 `SchedulerOutput.free_encoder_mm_hashes`
（`vllm/v1/core/sched/output.py:274-276`）下发到 worker 的 `free_states`
（`vllm/v1/worker/gpu/model_runner.py:1302-1305`）；同一步里"先淘汰又立刻重新分配"的
键不会被下发。

记账口径是 embedding 数而非 token 数（`vllm/v1/core/encoder_cache_manager.py:49-53` 的
类注释）：区间里可能夹着文本/分隔 token，按 token 记账会低估可缓存量。

这套机制全部押在 `identifier` 一致上：调度器按它记账、worker 按它取输出、前缀缓存按它算
块哈希。任何自定义 processor 改了哈希的算法，都会在 worker 侧以
`RuntimeError("Encoder cache miss for ...")` 炸出来（§3.7），而不是静默变慢。

### 3.7 encoder 执行与 embedding 拼接

**编码**：

`vllm/v1/worker/gpu/mm/encoder_runner.py:186-210`

```python
        self, mm_kwargs: list[tuple[str, MultiModalKwargsItem]]
    ) -> list[torch.Tensor]:
        # Stable-sort items by modality so each modality is encoded in as few
        # batches as possible. The returned outputs are restored to input order.
        order = sorted(range(len(mm_kwargs)), key=lambda i: mm_kwargs[i][0])
        encoder_outputs: list[torch.Tensor] = []
        for modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(
            [mm_kwargs[i] for i in order], device=self.device, pin_memory=PIN_MEMORY
        ):
            cg_manager = self.cudagraph_manager
            cudagraph_output = (
                cg_manager.execute(mm_kwargs_batch)
                if cg_manager is not None
                and cg_manager.is_captured()
                and cg_manager.supports_batch(modality, mm_kwargs_batch)
                else None
            )
            batch_outputs = (
                cudagraph_output
                if cudagraph_output is not None
                else self.model.embed_multimodal(**mm_kwargs_batch)
            )
            sanity_check_mm_encoder_outputs(batch_outputs, expected_num_items=num_items)
            encoder_outputs.extend(batch_outputs)
        return [encoder_outputs[i] for i in np.argsort(order)]
```

三个只在片段里出现一次的名字：`pin_memory=PIN_MEMORY` 指把 host 侧张量放进固定页内存，
让 H2D 走 DMA（否则驱动要先拷进临时缓冲）；`group_and_batch_mm_kwargs` 把同模态的多个
item 合成一个 batch 一次前向；`sanity_check_mm_encoder_outputs` 断言"返回的 item 数 ==
请求的 item 数"，防止模型少吐/多吐一块。编码后按原顺序还回去，返回**每个 item 一个
张量**（`[num_embeds, hidden]`），不是拼好的大张量。

**拼接**（`vllm/v1/worker/gpu/mm/encoder_runner.py:307-322`）：

```python
                mm_hash = mm_feature.identifier
                encoder_output = self.encoder_cache.encoder_outputs.get(mm_hash, None)
                if encoder_output is None:
                    # A feature starting at/after the processed boundary is only
                    # reached via the drafter's +1 look-ahead and might not be
                    # encoded yet; …
                    raise RuntimeError(f"Encoder cache miss for {mm_hash}.")

                if (is_embed := pos_info.is_embed) is not None:
                    is_embed = is_embed[start_idx:end_idx]
                    mm_embeds_item = encoder_output[curr_embeds_start:curr_embeds_end]
                else:
                    mm_embeds_item = encoder_output[start_idx:end_idx]
```

同函数前几行（`encoder_runner.py:296-306`）已做过两次坐标换算：把**本步窗口**映到
**item 内偏移**，再把 item 内偏移映到 **encoder 输出行号**
（`get_embeds_indices_in_range` 处理 `is_embed` 造成的空洞）。所以分块预填充把一张图切成
两步算时，每步只取自己那段。

最后一步是"替换"不是"相加"：`prepare_inputs_embeds`
（`vllm/v1/worker/gpu/model_states/default.py:151-192`）先 `execute_mm_encoder`，再
`gather_mm_embeddings`，最后调 `get_inputs_embeds`
（`vllm/v1/worker/gpu/mm/encoder_runner.py:337-349`），后者执行
`model.embed_input_ids(input_ids, multimodal_embeddings=mm_embeds,
is_multimodal=is_mm_embed)`：文本位置照常查表，被 mask 标 True 的位置用 ViT 输出覆盖，
结果写进预分配的 `inputs_embeds`（CUDA Graph 要固定输入地址）。

**这就是"encoder 输出如何与 decoder 拼接"的答案**：不拼接 KV cache，也不往 KV cache
里插一段；encoder 输出变成 `inputs_embeds` 里对应那几行，decoder 在**同一次 prefill
forward** 里为这些位置算 attention、写 KV。encoder cache 只是 ViT 输出的暂存区。

这条结论与分离式 P/D（[第 19 章](../19-disaggregated-kv/README.md)）拼在一起有个推论：
P/D 分离搬的是 **KV 块**，不含 ViT 输出。所以 decode 实例收到一个多模态请求时，要么自己
有 encoder 塔、重新编码一遍（等于多花一次 ViT），要么走 EPD——由 encoder 实例把 embedding
经 EC connector 交给它（本节开头「本章不深入」）。同一个 KV 前缀配不同适配器时
`identifier` 不同，encoder 输出也不共享，这一点在 §2.3 的表里。

### 3.8 一张"文本 + 图片"请求的端到端图

```text
 客户端（OpenAI 兼容）
   │ {"content":[{"type":"text","text":"这张图里是什么"},{"type":"image_url",...}]}
   ▼
┌─ API server 进程 ──────────────────────────────────────────────────────┐
│ renderer: chat template → 文本（含 <image>）→ tokenize                 │
│   ├─ BaseMultiModalProcessor（dummy text + PromptUpdate 检测）         │
│   │    ├─ 得到该 item 占 N 个 feature token                            │
│   │    ├─ HF processor → pixel_values（uint8 或 float）               │
│   │    └─ 占位符展开：<image> 处已是 N 个重复 token（vLLM 自己复制）   │
│   └─ MultiModalFeatureSpec(modality="image", identifier=mm_hash,       │
│        mm_position=PlaceholderRange(offset=5, length=576),            │
│        data=MultiModalKwargsItem(pixel_values=...))                   │
└──────────────────────────────┬─────────────────────────────────────────┘
                               │ EngineCoreRequest(prompt_token_ids, mm_features)
                               ▼
┌─ EngineCore 进程 ──────────────────────────────────────────────────────┐
│ mm_receiver_cache.get_and_update_features() ← 命中则 data=None（省 IPC）│
│ Scheduler: _try_schedule_encoder_inputs → scheduled_encoder_inputs     │
│   · 窗口相交？未缓存？预算够？cache 放得下？放不下就截到 offset 前      │
└──────────────────────────────┬─────────────────────────────────────────┘
                               ▼
┌─ Worker（每 GPU） ─────────────────────────────────────────────────────┐
│ EncoderRunner.execute_mm_encoder()                                     │
│   pixel_values → ViT（可能 replay encoder CUDA Graph）→ [576,hidden]   │
│   EncoderCache.encoder_outputs[mm_hash] = 该张量                       │
│ gather_mm_embeddings()：按窗口切片 → mm_embeds + is_mm_embed 掩码      │
│ get_inputs_embeds()：embed_input_ids(ids, mm_embeds, mask)            │
└──────────────────────────────┬─────────────────────────────────────────┘
                               ▼
 decoder forward：inputs_embeds → attention → 为这 576 个位置写 KV → 采样
```

### 3.9 对照表：两者各自挂在哪一层

| 维度 | LoRA | 多模态 |
|---|---|---|
| 挂载点 | 每个线性层/MoE 层外包一层 `BaseLayerWithLoRA` | forward 之前的 encoder 塔 + embedding 替换 |
| 请求里带什么 | `LoRARequest`（name/int_id/path） | `mm_features`（modality/identifier/区间/data） |
| 引擎侧状态 | `lora_index_to_id` 槽表 + 两级 LRU | `EncoderCacheManager`（记账）+ `EncoderCache`（张量） |
| 容量参数 | `max_loras`、`max_cpu_loras`、`max_lora_rank` | `max_num_encoder_input_tokens`、`encoder_cache_size` |
| 显存/复用键 | 每层 `max_loras×max_lora_rank×(in+out)`；前缀键 `("lora",name,path)` | `encoder_cache_size×hidden`；前缀键 `("mm",identifier,offset)` |
| 与 CUDA Graph | 按活跃适配器数特化 | encoder 独立一套按 token 预算捕获的图 |

## 四、实现细节与设计取舍

**为什么 LoRA 是"预分配 + 拷贝"而不是"每请求加载"。** 一次 forward 有几十个线性层，
若每层每步都判断"这请求要什么适配器、拼张量"，CPU 开销会吃掉 LoRA 省下的算力。预分配
stacked buffer 把成本挪到激活时的一次 `copy_(non_blocking=True)`，forward 时只剩几个
索引张量。

**塔 / 连接器 LoRA 为什么要单独一套映射。** encoder 的 token 数是 patch 数，与语言
模型无关，且一次 forward 只编码少数 item。`set_active_mm_loras`
（`vllm/v1/worker/gpu/mm/lora.py:66-91`）用 `model.get_mm_lora_token_counts()` 问模型
"该 item 在塔里/连接器里各产生多少 token"，分别建 `TOWER` 与 `CONNECTOR` 映射。

越界的机制要说清：塔的 punica wrapper 是按 `num_encoder_tokens` ×
`max_num_seqs*limit_per_prompt` **预建**的（`vllm/lora/model_manager.py:303-311`），而
`token_lora_mapping` 是按"本步要编码的 item"逐个 `extend([lora_id] * tower_tokens)`
拼出来的（`vllm/v1/worker/gpu/mm/lora.py:75-78`）。SGMV 用这份映射算出
`lora_token_start_loc` 去切 la 缓冲；若把"已缓存、这步不会重编码"或 `data=None` 的 item
也写进去，映射的行数就超过 `EncoderRunner` 实际产出的 embedding 行数，kernel 会按多出来
的段去读写缓冲区。所以那段过滤不是优化，是安全边界。

**多模态与 CUDA Graph 的结论（不展开）。** encoder 图与 decoder 图互相独立、可同时
开启（`docs/design/cuda_graphs_multimodal.md` 第 7-8 行）。做法是按 token 预算捕获多套
图，运行时选能装下整个 batch 的最小一套 replay，装不下就 eager（第 126-137 行）；捕获缓冲
按前缀视图共享，显存约等于最大预算的一倍（第 90 行）。开关是
`CompilationConfig.cudagraph_mm_encoder`，默认关；视频 token 剪枝开启时自动禁用视频图，
因为剪枝让 token 数变成数据相关（第 147-148 行）。

## 五、边界、并发与错误路径

**LoRA 与量化。** 允许：base 是 GPTQ/AWQ/compressed-tensors/marlin 时 LoRA 仍以浮点支路
叠加（`_get_lora_device` 认得 `qweight`/`weight_packed`/`B`，`vllm/lora/layers/utils.py:45-73`）。
不允许：MegaMoE 后端直接拒绝 LoRA（`vllm/config/lora.py:159-166`）；MoE 适配器的 2D/3D
布局要匹配，混用需显式开 `enable_mixed_moe_lora_format` 并声明 `is_3d_lora_weight`。

**LoRA 与 CUDA Graph。** `cudagraph_specialize_lora` 默认 True，分别为"无活跃适配器"
和"最坏情况（`max_loras` 个适配器 + 无适配器桶）"捕获两套图
（`vllm/config/compilation.py:861-868`）；`specialize_active_lora` 再细到 2 的幂
（`vllm/lora/utils.py:60-73`）。`prepare_tensors` 会把实际活跃数**向上取整到已捕获的
档位**（`lora_kernel_metadata.py:150-158`），否则 grid 维度与图不一致；捕获期用 dummy
适配器，所以"没加载任何适配器"也必须能捕到带 LoRA 的图。

**LoRA 与前缀缓存。** 块哈希带上 `("lora", lora_name, lora_path)` 三元组
（`vllm/v1/core/kv_cache_utils.py:630-647`）。带 path 的理由注释写得很直白：
"re-pointing a LoRA name at a different adapter does not reuse KV computed with the
previous one"。反过来，**同名同路径换权重会复用旧 KV**——`_TensorLoRARequest` 的警告
就在讲这个坑（`vllm/lora/request.py:80-86`）。

**LoRA 与投机解码。** drafter **不跑**适配器：加载时按 `runner_type == "draft"` 跳过
`is_lora_supported` 检查（`vllm/config/lora.py:168-176`），共享 target 的 embedding 时
会剥掉 LoRA 包装取 `base_layer`（`vllm/v1/worker/gpu/spec_decode/eagle/utils.py:96-98`，
注释原文 "The drafter does not use the target's LoRA adapter"）。adaptive verification
与 LoRA 不兼容，DFly 直接拒绝 LoRA
（`docs/features/speculative_decoding/adaptive_verification.md:58`、`dfly.md:55`）。

**多模态与分块预填充。** 默认允许一个 item 跨 chunk（`is_embed` 掩码切片保证每步只取
自己那段）；`disable_chunked_mm_input=True` 时把 chunk 边界对齐到 item，装不下就退到
`offset` 之前（`scheduler.py:2243-2264`），它与"单 item 大于 `max_num_batched_tokens`"
冲突，启动期报错。**准入失败是 400**：`_validate_model_input` 检查单 item 的 embedding
数是否超过 `encoder_cache_size`（`vllm/v1/engine/input_processor.py:684-702`），并在关
闭分块预填充时检查整 prompt 的 item 之和（同文件 `:704-718`）。

**cache miss 是硬错误。** `gather_mm_embeddings` 找不到输出直接
`RuntimeError("Encoder cache miss for ...")`，唯一例外是投机解码的 look-ahead 越过尚未
编码的 item 时退化成 token embedding（`encoder_runner.py:309-315`）。抢占时若被抢占请求
的 item 输出还被本步别的请求依赖，`try_rollback_allocations` 会拒绝回滚，抢占退化成
"让这次 encode 跑完"（`scheduler.py:947-960`）。

## 源码坐标

| 文件 | 行数 | 内容 |
|---|---|---|
| `vllm/config/lora.py` | 194 | `LoRAConfig`：容量、秩上限、TP 切分、塔 LoRA |
| `vllm/lora/request.py` | 97 | `LoRARequest` / `_TensorLoRARequest` |
| `vllm/lora/lora_model.py` | 372 | `LoRAModel`：checkpoint → 每模块 A/B |
| `vllm/lora/model_manager.py` | 1555 | 模块包装、槽分配、两级 LRU、MoE 变体 |
| `vllm/lora/worker_manager.py` | 357 | worker 侧加载/淘汰入口 |
| `vllm/lora/layers/base_linear.py` | 337 | LoRA 线性层包装：buffer、`set_lora`、forward |
| `vllm/lora/punica_wrapper/punica_gpu.py` | 772 | shrink / expand / MoE 的 GPU 实现 |
| `vllm/lora/ops/triton_ops/lora_kernel_metadata.py` | 205 | 按槽排序的 kernel 元数据 |
| `vllm/config/multimodal.py` | 802 | `MultiModalConfig`：限额、processor kwargs、缓存 |
| `vllm/multimodal/inputs.py` | 1056 | `PlaceholderRange`、`MultiModalFeatureSpec` |
| `vllm/v1/core/encoder_cache_manager.py` | 530 | encoder cache 记账、淘汰、预算计算 |
| `vllm/v1/core/sched/scheduler.py` | 4118 | `_try_schedule_encoder_inputs` 与预算扣减 |
| `vllm/v1/worker/gpu/mm/encoder_runner.py` | 349 | 编码、缓存写入、embedding 切片 |
| `docs/design/mm_processing.md` | 128 | 为什么 tokenize 与 mm 处理分两步 |
| `docs/design/cuda_graphs_multimodal.md` | 332 | encoder CUDA Graph 的预算式捕获 |

## 常见误读

1. **`LoRAConfig` 里有 `r` / `alpha`。** 见 §2.1：只有上界 `max_lora_rank`，rank/alpha 在
   适配器里。
2. **`max_loras` 是"最多能加载多少适配器"。** 它是**同时活跃**的槽数；常驻上限是
   `max_cpu_loras`。两者默认相等，所以最容易混。
3. **加载 LoRA 会改动 base 权重。** 见 §3.1：权重从不变，只是前向多算一条 `scale·B(Ax)`。
4. **一个 batch 有 3 个适配器就要 3 次 LoRA kernel。** 一次 launch，grid 第 3 维区分
   适配器；`-1` 那个桶的 CTA 立刻 `return`，只有整个 batch 都没适配器时才不启动 kernel。
5. **多模态 processor 在 worker 里跑。** 在 API server 进程跑；engine core 与 worker
   只有 receiver cache，命中时 `data=None` 省掉 IPC。
6. **`<image>` 这个 token 本身带图像信息。** 它被复制成 N 个占位 token，
   `PlaceholderRange` 只记位置，embedding 在 `inputs_embeds` 阶段才被替换。
7. **encoder 输出会进 KV cache 的独立区域供 decoder 读取。** 它进 `inputs_embeds`，
   decoder 在同一次 prefill 里为这些位置算 KV；encoder cache 只是 ViT 输出的暂存。

## 自测

**1.** 把 `--max-cpu-loras` 设得比 `--max-loras` 小，会在哪一步、以什么形式失败？

<details>
<summary>答案</summary>

启动期就失败：`LoRAConfig.__post_init__`（`vllm/config/lora.py:140-148`）直接抛
`ValueError`，因为 CPU 池必须装得下 GPU 池。它不是运行期错误，不存在"先跑起来、换入时
才发现放不下"的路径——这正是 §3.3 里"先加载后淘汰"敢短暂超容量的前提。
</details>

**2.** 为什么 `allocate()` 敢断言 `num_free_slots >= num_encoder_embeds`？

<details>
<summary>答案</summary>

因为淘汰前移到了 `can_allocate()`：它在返回 True 前已从 `freeable` 弹出足够的零引用
条目并加回 `num_free_slots`。`allocate()` 的前置条件就是"前者刚对同一 input 返回 True"。
</details>

**3.** prompt = 10 个文本 token + 一张占 576 embedding 的图 + 10 个文本 token，
`max_num_batched_tokens=1024`、`disable_chunked_mm_input=True`。第一步排多少 token？

<details>
<summary>答案</summary>

若预算与 cache 都允许，排 `10 + 576 = 586`（item 必须整块调度），后 10 个文本留到下一步；
若预算/cache 不够则截到 `offset=10`；若图本身大于 `max_num_batched_tokens`，启动期报错。
</details>

**4.** token→slot 是 `[-1, -1, 0, 0, 1]`，`prepare_tensors` 产出什么？

<details>
<summary>答案</summary>

稳定排序后 `active_lora_ids=[-1,0,1]`、`num_tokens_per_lora=[2,2,1]`、
`lora_token_start_loc=[0,2,4,5]`、`num_active_loras=3`。grid 第 3 维是 3，其中
`lora_idx=0` 读到 `-1` 立刻 return。
</details>

**5.** 前缀缓存的额外键为什么带 `lora_path` 而不只带 `lora_name`？另外，一张图已被在跑
的请求占着 cache，新请求带同一张图，会重编码吗？

<details>
<summary>答案</summary>

前者：同一个名字可以被重新指向另一个适配器，只带名字会让新权重复用旧 KV；但带 path 仍
不覆盖"同名同路径、内容变了"。后者：不会。`check_and_update_cache` 发现 `identifier` 已在
`cached` 里，直接把新请求加进引用集合并返回 True，本步不排 encoder 输入。
</details>

**6.** 为什么 `requires_unquantized_input = True` 是 LoRA 配量化 base 的关键？一次多模态
请求"卡在图片前不动"，又该先看哪三个量？

<details>
<summary>答案</summary>

它让上游的激活量化融合在看到该层时返回 `None`（`get_input_quant_key`），把浮点 `x` 交给
包装层：base kernel 自己在内部量化，LoRA 支路要浮点算 `x@A`。"卡住"则依次看
`encoder_compute_budget`、`EncoderCacheManager.num_free_slots`/`num_freeable_slots`、
单 item embedding 是否超过 `encoder_cache_size`；前两者会让 `num_new_tokens` 被截断。
</details>

## 延伸阅读

- `docs/design/cuda_graphs_multimodal.md`：encoder CUDA Graph 的预算式捕获、多路径图、
  ViT DP 模式；本章只取结论。
- `docs/design/lora_resolver_plugins.md`：resolver 的环境变量、目录结构与自定义实现；
  `docs/design/shm_tensor_arena.md` 讲多模态 tensor 在 engine→worker 之间的零拷贝通道
  （TP 下 N 次拷贝的问题），属 IPC 优化，本章未展开。
- `docs/features/lora.md`：离线/在线用法、`--lora-modules` 新旧格式、动态加载 API。
- 论文 Punica: Multi-Tenant LoRA Serving（arXiv 2310.18547）：SGMV 与 shrink/expand 拆分
  来自它，vLLM 的实现文件头直接引用了这篇。
- 前后章：[第 17 章 结构化输出与解析器族](../17-structured-output/README.md)、[第 19 章
  分离式 P/D、KV 连接器与容错](../19-disaggregated-kv/README.md)。
