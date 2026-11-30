# 第 13 章：Attention 后端与自定义算子

[第 12 章](../12-model-runner/README.md) 讲 model runner 时，attention 是一个黑盒：`forward_context` 里塞进 `attn_metadata`，一次 `model(**model_inputs)` 之后 KV cache 就更新了、输出就出来了。这一章把黑盒打开，回答三个问题：谁决定用哪个 attention 实现、那个实现需要什么形状的元数据、它最后调到哪个 kernel。

先给一个反直觉的结论：在 vLLM v1 里**没有一个叫 attention 的模块**。有的是一个 `nn.Module`（`Attention`）持有 KV cache 并触发算子，一个**只由类方法组成的纯类**（`AttentionBackend`）申报能力并生产两个类，还有一批实现类（`AttentionImpl`）各自调自己的 kernel；三者唯一的契约是 `AttentionMetadata` —— 每个后端自己定义的 dataclass。把这三层分清，后面"为什么这层不能直接调那层"的问题会自己消失。

第二件事是"选后端"。这不是 `if-else`，而是一次**带优先级的能力匹配**：平台给出一张候选表，每个候选自己回答"我能不能服务这个 head size / 这个 KV dtype / 这个 block size / 这个注意力类型"，第一个全部答 yes 的胜出。理解了这套匹配，才能解释为什么同一个模型换张卡、换一个 `--kv-cache-dtype`，attention 就跑在另一个 kernel 上。

第三件事是元数据。`seq_lens`、`query_start_loc`、`slot_mapping` 在 [第 9 章](../09-kv-cache/README.md) 与第 12 章都出现过，但归属很清楚：调度器算 token 数与块号，model runner 把它们翻译成张量，attention 后端再翻译成 kernel 参数。本章给出一张"谁填谁读"的账本，因为多数 attention 相关 bug 都出在这本账上。第四件事是编译边界：attention 是被刻意排除在 `torch.compile` 图之外的那个大算子，被包成不透明的 `torch.ops.vllm.unified_attention_with_output`。为什么必须这样、付出了什么代价、`custom_op.py` 与 `vllm/ir/` 两套算子机制各解决什么问题，是第 4 节的内容，也是下一章的引子。

## 本课定位

### 你将学会

- 画出 `Attention` 层 → `AttentionBackend`（类）→ builder → `AttentionMetadata` → `AttentionImpl` → kernel 这条链，并说出每层各自持有什么状态。
- 说出 `AttentionBackend` 的三个"产物"（`get_name` / `get_impl_cls` / `get_builder_cls`），并解释 metadata 构造为何必须与 forward 分离。
- 复述 `get_attn_backend` 的决策输入，并解释同一模型里不同层为何可能选到不同后端。
- 说明它在什么时刻、在哪个进程里被调用，以及 `_cached_get_attn_backend` 缓存的是什么。
- 对照 FlashAttention / FlashInfer / Triton / MLA，说清四种后端的 metadata 结构、kernel 调用形态与适用条件。
- 读懂 `CommonAttentionMetadata` 的字段与"谁填谁读"，并解释 varlen / paged KV / GQA 各靠什么表达。
- 说明 `csrc/attention` 下的 kernel 如何被 Python 调到，`CustomOp` 与 `IrOp` 的分工。
- 解释 attention 为什么被包成不透明 custom op，以及这为 CUDA Graph 留出了什么空间。

### 前置知识

- [第 9 章 KV cache、PagedAttention 与前缀缓存](../09-kv-cache/README.md)：块、块表、slot 映射、`AttentionSpec`。本章默认你知道 `slot_mapping` 是"每个 token 写到哪个槽"。
- [第 12 章 GPU ModelRunner 与一次 forward](../12-model-runner/README.md)：`InputBatch`、`forward_context`、`num_scheduled_tokens`。本章从"attention metadata 已被构造出来"那一刻接上。
- 概念层面：prefill / decode、GQA / MQA、chunked prefill、MLA（DeepSeek 的压缩 latent 注意力）。不需要读过 FA 或 FlashInfer 源码。

### 本章不深入

- 调度器为什么给出这个 batch 形状 → 第 8、12 章。块分配与前缀缓存哈希链 → 第 9 章；本章只消费 `block_table`。
- `torch.compile` 的分段、`splitting_ops`、CUDA Graph 的捕获与 replay → [第 14 章](../14-compile-cudagraph/README.md)。
- kernel 内部的 tile 划分、warp 调度、shared memory 用量不在本课程范围；本章只到"调了哪个函数、传了哪些参数"。
- 线性层、量化、MoE 的算子 → [第 15 章](../15-model-layers/README.md)。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 后端 | backend | 只有类方法的类：申报能力 + 交出 impl 类与 builder 类 | `AttentionBackend`（`vllm/v1/attention/backend.py:57`） |
| 实现 | impl | 持有 `num_heads`/`scale` 等实例状态、实现 `forward` 的类 | `AttentionImpl`（`vllm/v1/attention/backend.py:885`） |
| 构建器 | builder | 把批级元数据翻译成某后端私有的 metadata | `AttentionMetadataBuilder`（`vllm/v1/attention/backend.py:603`） |
| 公共元数据 | `CommonAttentionMetadata` | 跨层、跨后端共享的批级元数据，builder 的输入 | `vllm/v1/attention/backend.py:409` |
| 注意力组 | `AttentionGroup` | 后端 + spec + Q 头数都相同的一组层，共享 builder | `vllm/v1/worker/utils.py:262` |
| 槽映射 | slot mapping | 每个 query token 的 K/V 要写入的扁平槽号 | `CommonAttentionMetadata.slot_mapping` |
| 变长 | varlen | 一次调用里每个请求 query 长度不同，用 `query_start_loc` 表达 | FA 的 `cu_seqlens_q`、FlashInfer 的 `qo_indptr` |
| CG 支持度 | `AttentionCGSupport` | 后端能被 CUDA Graph 捕获到什么程度 | `vllm/v1/attention/backend.py:567` |
| 不透明算子 | opaque custom op | 对 Dynamo 不可见、被当成单个节点的算子 | `torch.ops.vllm.unified_attention_with_output` |
| IR 算子 | IR op | 按 provider 优先级分派、带 schema 的算子 | `IrOp`（`vllm/ir/op.py:153`） |
| 状态空间模型 | SSM | Mamba 这类用递归状态而非 KV cache 的层；`is_ssm()` 为真的后端按 CPU 侧请求边界做规划 | `AttentionBackend.is_ssm`（`vllm/v1/attention/backend.py:398`） |
| 多模态前缀 | `mm_prefix` | 图片 token 之间的双向（非因果）注意力区间；需要后端支持"部分 token 全注意力" | `supports_mm_prefix`、`CommonAttentionMetadata.mm_req_doc_ranges` |
| 参考滑动窗口 | R-SWA | 一份"前缀全局可见 + 生成段只看固定窗口"的掩码策略（Unlimited-OCR 类模型） | `supports_rswa`、`rswa_prefix_lens` |
| 解码上下文并行 | DCP | 把**已算出的 KV** 按序列维切给多个 rank 的并行方式，需要 softmax lse 做跨 rank 归约 | `supports_dcp`、`CommonAttentionMetadata.dcp_local_seq_lens` |
| 预填充上下文并行 | PCP | 把**本次 prefill 的 query** 切给多个 rank 的并行方式 | `supports_pcp` |

## 一、模块总览：它在系统里的位置

### 1.1 三层与三个产物

```text
模型代码  self.attn = Attention(num_heads, head_size, scale, num_kv_heads, ...)
    |
    |  __init__ 里选一次后端、造一个 impl 实例
    v
Attention（nn.Module + AttentionLayerBase）   .../layers/attention/attention.py
    attn_backend : type[AttentionBackend]  <- get_attn_backend(...) 返回“类”而非实例
    impl         : AttentionImpl           <- attn_backend.get_impl_cls()(...)
    kv_cache     : torch.Tensor            <- runner 绑定的本层 KV 视图
    forward() -> torch.ops.vllm.unified_attention_with_output(q, k, v, output, layer_name)
    |
    v
AttentionBackend（ABC，全 classmethod，无实例状态）
    get_name() / get_impl_cls() / get_builder_cls()      <- 三个产物
    supports_*() / validate_configuration()              <- 只服务“选后端”
    |                                        |
    builder 造 metadata                impl 用 metadata 算 attention
    v                                        v
AttentionMetadataBuilder（每 AttentionGroup 一个实例）
    build(common_prefix_len, common_attn_metadata, fast_build) -> M
    |                                        |
    +---- AttentionMetadata（每后端一个 dataclass）----+
                                             |
             AttentionImpl.forward(layer, q, k, v, kv_cache, attn_metadata, output, ...)
                                             |
                  flash_attn_varlen_func / FI wrapper.run / triton kernel
```

三条边界值得记住：

- **层不碰 kernel**。`Attention.forward` 里没有任何 `flash_attn_*` 或 `flashinfer.*` 调用，只调一个 `torch.ops.vllm.*`。
- **后端类不持有状态**。子类全是 `@staticmethod`/`@classmethod`，唯一的类级状态是几个 `ClassVar`。所以"用哪个后端"是**类**级决定，"怎么算"才是实例级。
- **builder 与 impl 互不认识**。两者由同一个 backend 类交出，但互不 import，只共享那个 metadata dataclass。

### 1.3 为什么必须分三层

这一节回答"为什么不能只有 impl"—— 它是全章所有"为什么"的根。答案是三个生命周期不同：

| 阶段 | 发生时机 | 只需要什么信息 | 于是落在哪一层 |
|---|---|---|---|
| 选型 | 建模期（`Attention.__init__`） | 类型级信息：head size、dtype、KV dtype、head 数、算力 | `AttentionBackend`，全 classmethod、无实例状态 |
| 计算 | 每次 forward | 实例级常量：`num_heads`、`head_size`、`scale`、`sliding_window` | `AttentionImpl` 实例 |
| 编译/捕获 | 建模之后、每步调度中 | 一个**字符串** `layer_name`（图里能传的只有标量/张量） | `static_forward_context` 字典 + 不透明 custom op |

把三者合成一层会立刻撞上两个硬约束。**合成"选型 + 计算"**：选型在还没有 KV cache、甚至还没有实例的时候就发生，而 `num_heads` 这类常量要到实例化才有——若把选型做成实例方法，同一个后端类就无法服务头数不同的两层（自测 2 就是考这一点）。**合成"计算 + 编译"**：编译器只认图里能表达的东西（张量与标量），而 attention 的 host 分支（AOT 调度、`plan()`、2D/3D 选择）和图外对象（wrapper、metadata）都表达不了，所以计算必须留在 eager 段、只把一个字符串交给图（第 4.6 节）。

一句话：**分层不是审美，是把"什么时候需要什么信息"对齐到"哪一层持有它"**。

### 1.2 层的统一接口

`Attention` 与 `MLAAttention` 是两类很不一样的层（MLA 的 KV 是压缩 latent、forward 分 MHA/MQA 两条路），但 runner 必须能一视同仁地遍历。所以有一个 47 行的抽象基类把接口收敛到"两个抽象方法 + 一个带默认实现的方法"：

`vllm/model_executor/layers/attention_layer_base.py:22-27`

```python
    impl: "AttentionImpl"
    supports_dcp: bool = True
    # Set by the speculator on its draft model's layers.
    is_draft_layer: bool = False
    # Name of the layer whose KV cache this layer reads instead of owning one.
    kv_sharing_target_layer_name: str | None = None
```

抽象方法只有两个：`get_attn_backend()`（分组用）与 `get_kv_cache_config()`（第 9 章的 spec 分组用）。`bind_kv_cache()` 是**带默认实现**的第三个方法 —— 它把第 11 章分配到的显存绑到 `self.kv_cache`，默认直接存引用。Mamba 层的 KV 由多个状态张量组成，所以它重写这个方法，把一块原始 buffer 拆成"每状态的视图"（注释原文：unpack the raw buffer into per-state views）。基类叫 `AttentionLayerBase` 而不是 `AttentionBase` 也是这个原因：Mamba 层走同一套状态管理层，runner 用同一个循环遍历它们。

## 二、关键数据结构

### 2.1 三个产物

`vllm/v1/attention/backend.py:89-106`

```python
    @staticmethod
    @abstractmethod
    def get_name() -> str:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_impl_cls() -> type["AttentionImplBase"]:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_builder_cls():  # -> Type["AttentionMetadataBuilder"]:
        raise NotImplementedError

    @classmethod
    def full_cls_name(cls) -> tuple[str, str]:
        return (cls.__module__, cls.__qualname__)
```

`get_name()` 返回的字符串同时被用作两件事：人类可读的后端名，以及枚举键 —— `Attention.__init__` 里有 `self.backend = AttentionBackendEnum[self.attn_backend.get_name()]`。所以新后端必须在 `vllm/v1/attention/backends/registry.py` 的 `AttentionBackendEnum` 里有同名成员，否则建模时就抛 `Unknown attention backend`。

`full_cls_name()` 是**分组键**的一半（见 2.4）。`subclass_attention_backend_with_overrides` 在动态子类化时刻意保留原类的 `__module__` 与 `__qualname__`，注释写明原因：分组按 `full_cls_name()` 做键，同名但不同模块的两个后端不能共享一组。

围绕三个产物的是三类"能力申报"：

| 类别 | 成员 | 谁读 |
|---|---|---|
| 静态能力 | `supported_dtypes`、`supported_kv_cache_dtypes`、`forward_includes_kv_cache_update`、`supports_kv_cache_update_bypass` | 选择器、`Attention.forward` |
| 谓词 | `supports_head_size`、`supports_kv_cache_dtype`、`supports_block_size`、`supports_sliding_window`、`supports_sink`、`supports_non_causal`、`supports_batch_invariance`、`supports_mm_prefix`、`supports_rswa`、`is_mla`、`is_sparse`、`supports_pcp`、`supports_dcp`、`supports_compute_capability`、`supports_attn_type` | `validate_configuration` |
| 组合约束 | `supports_combination(...) -> str \| None` | `validate_configuration` |
| CUDA Graph | builder 的 `get_cudagraph_support` | 第 14 章的 mode 降级 |

两个容易忽略的细节：`supports_block_size` 用的是**整除**而非相等（`block_size % supported_size == 0`），注释给了理由 —— hybrid blocks 下框架级 block size 只要是指令要求的整数倍即可，所以 FA 申报 `MultipleOf(16)` 时 32、64、128 都合法；`supports_combination` 是唯一的"组合约束"入口，单个谓词都通过、组合却不成立的例子写在 FlashInfer 里（NVFP4 KV cache 配 head_size 64 时 "fa2 prefill misreads an NVFP4 KV cache"）。

### 2.2 一次完整的自检

所有谓词最终被一个方法汇总，返回值是**原因列表**（空列表 = 可用）：

`vllm/v1/attention/backend.py:319-351`（节选）

```python
        invalid_reasons = []
        if not cls.supports_head_size(head_size):
            invalid_reasons.append("head_size not supported")
        if not cls.supports_dtype(dtype):
            invalid_reasons.append("dtype not supported")
        if not cls.supports_kv_cache_dtype(kv_cache_dtype):
            invalid_reasons.append("kv_cache_dtype not supported")
        if not cls.supports_block_size(block_size):
            invalid_reasons.append("block_size not supported")
        if use_mm_prefix and not cls.supports_mm_prefix():
            invalid_reasons.append(
                "partial multimodal token full attention not supported"
            )
        if use_mla != cls.is_mla():
            if use_mla:
                invalid_reasons.append("MLA not supported")
            else:
                invalid_reasons.append("non-MLA not supported")
        if has_sink and not cls.supports_sink():
            invalid_reasons.append("attention sinks not supported")
        # …（稀疏、per-head 量化、算力、注意力类型、R-SWA、DCP 等判定）
        if has_sliding_window and not cls.supports_sliding_window():
            invalid_reasons.append("sliding window not supported")

```

返回原因列表而非布尔值，是为了让用户在 `--attention-backend FLASHMLA` 用错时看到 `Reason: ['compute capability not supported']` 这样的具体信息。`docs/design/attention_backends.md` 里那些能力表就是按这套判定逻辑自动生成的。

三个判定值得单独记：`use_mla != cls.is_mla()` 与 `use_sparse != cls.is_sparse()` 都是**双向**的（配置与后端必须同类），且稀疏与 MLA 是两个独立谓词；`supports_device_cpu_query_lens_mismatch()` 默认返回 `not cls.is_ssm()`。

最后这一条要读懂得知道 SSM 是什么：**状态空间模型**（Mamba 这类层）不存 KV cache，而是维护一个递归状态，每一步的切片位置由"每个请求算到第几个 token"决定 —— 所以它必须从 **CPU 侧**的请求边界做规划，一旦 device 侧裁掉几个 draft token 导致 CPU/GPU 的 `query_start_loc` 不一致，它就会算错。这个默认值只在这种场景（投机解码的自适应验证）下起作用；同一批 `supports_*` 里还有 `supports_mm_prefix()`（多模态前缀的双向区间）、`supports_rswa()`、`supports_dcp()` / `supports_pcp()`（两种上下文并行），术语表给了它们各自一句话。

### 2.3 `CommonAttentionMetadata` 与私有 metadata

`CommonAttentionMetadata` 是唯一一个**跨后端共享**的 metadata，由 model runner 侧填好喂给每个 builder：

`vllm/v1/attention/backend.py:417-437`

```python
    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor
    """(batch_size + 1,), the start location of each request in query Tensor"""

    seq_lens: torch.Tensor
    """(batch_size,), the number of computed tokens for each request"""

    num_reqs: int
    """Number of requests"""
    # TODO(lucas): rename to num_tokens since it may be padded and this is misleading
    num_actual_tokens: int
    """Total number of tokens in batch"""
    max_query_len: int
    """Longest query in batch"""
    max_seq_len: int
    """Longest context length (may be an upper bound)"""

    block_table_tensor: torch.Tensor
    slot_mapping: torch.Tensor

    causal: bool | torch.Tensor = True
```

"GPU 和 CPU 各留一份"是这份结构最重要的设计，一句话版理由是：**kernel 要 GPU 张量，而 host 侧决策（要不要重排、走不走 varlen、`plan()` 的参数、AOT 调度）要 Python 标量；从 GPU 读标量会触发同步，既慢又会破坏 CUDA Graph 的重放**（第 4.1 节的"理由一"与第 5.2 节会用到这条）。三个定义上的坑：`seq_lens` 是"已计算 token 数"而不是 prompt 长度（chunked prefill 下每步都在涨）；`max_seq_len` 可能是**上界**而不是真值；`causal` 的类型是 `bool | torch.Tensor`，张量形态用于"同批里有的请求因果、有的双向"的模型。

私有 metadata 则各后端自己定。并排看公共部分与扩展部分（省略号表示还有更多字段）：

| 字段 | FlashAttention | FlashInfer | Triton |
|---|---|---|---|
| `query_start_loc` / `seq_lens` | 有 | 只在 prefill/decode 子结构里 | 有 |
| `block_table` / `slot_mapping` | 有 | 子结构里（只含 prefill 或 decode 行） | 有 |
| 拆分数 | `num_decode_reqs` / `num_prefill_reqs` / `num_decode_tokens` / `num_prefill_tokens`（注释注明仅 GQA-DCP 用） | `num_decodes` / `num_decode_tokens` / `num_prefills` / `num_prefill_tokens` | 无 |

注意"拆分数"这一行：三个后端有三个不同命名，且 `TritonAttentionMetadata` 一个都没有（它靠 2D/3D kernel 自己处理）。另外 Triton 的 `softmax_segm_*` 是**持久化 scratch**，在 builder 的 `__init__` 里一次性分配、`build()` 时挂进 metadata —— 这提醒一件事：metadata 不只描述批，还可以携带 workspace。

FlashInfer 的结构最能说明"为什么 builder 要独立"：它的 `prefill` / `decode` 是一个已经 `plan()` 过的 wrapper 对象（`FIPrefill` / `FIDecode` / `TRTLLMPrefill` / `FlashInferTrtllmAPIDecode`），不是张量；两者都是可空字段，为 `None` 表示该段为空。这个**并集类型**意味着同一个后端在同一模型上可能 prefill 用 TRT-LLM、decode 用 XQA，或两个都走 FlashInfer 原生 wrapper —— 选择发生在 builder 的 `build()` 里，而不是选后端时。

### 2.4 谁填、谁读

本章最该背下来的表。字段的写入者都在三处之一：调度器 / `InputBatch`（第 8、12 章）、`BlockTables`（第 9、12 章）、builder 自己。

| 字段 | 写入者 | 读取者与用途 |
|---|---|---|
| `num_actual_tokens` | model runner（padding 之前的 token 数） | impl 用 `query[:num_actual_tokens]` 排除 padding |
| `query_start_loc` / `_cpu` | model runner（各请求 query 长度累加） | FA 作 `cu_seqlens_q`；FlashInfer 作 `qo_indptr`；Triton 算 grid |
| `seq_lens` | model runner（`num_computed_tokens + query_len`） | FA/Triton 作 `seqused_k`；FlashInfer 作 `plan()` 的 `seq_lens` 参数；builder 算 context 长度 |
| `max_query_len` / `max_seq_len` | model runner（host 标量） | kernel 的 `max_seqlen_q`/`max_seqlen_k`；也是 CG 支持度判定输入 |
| `block_table_tensor` | `BlockTables` | kernel 把逻辑块号翻成物理块地址 |
| `slot_mapping` | `BlockTables` | KV 写入路径（独立 op 或 kernel 内部） |
| `causal` | model runner（默认 True，可按 KV 组/chunk 覆盖） | 因果开关；也是 R-SWA / mm_prefix 是否生效的条件 |
| `scheduler_metadata` / `max_num_splits` | FA builder（AOT scheduler；后者仅 full CUDA Graph + 小批时非 0） | FA 的 split 方案与 `num_splits` |
| `prefill.wrapper` / `decode` | FlashInfer builder（`plan()` 阶段） | impl 直接 `wrapper.run(...)` |

最后两行的差别就是 FlashInfer 与传统后端的分野：**它的 metadata 构造包含"规划"这一步**，规划结果是一个可调用的 wrapper。

## 三、主流程逐步拆解

### 3.1 建模期：每层选一次

`vllm/model_executor/layers/attention/attention.py:383-394`

```python
        if attn_backend is None:
            self.attn_backend = get_attn_backend(
                head_size,
                dtype,
                kv_cache_dtype,
                use_mla=False,
                has_sink=self.has_sink,
                use_mm_prefix=self.use_mm_prefix,
                use_per_head_quant_scales=use_per_head_quant_scales,
                attn_type=attn_type,
                has_sliding_window=sliding_window is not None,
            )
```

三个观察：

1. **每层每 worker 进程调一次**。它在 `Attention.__init__` 里，而每层 attention 构造一次 `Attention`；模型又在每个 worker 里构建（第 11 章），所以 32 层 × 4 个 TP worker = 128 次，只是 `functools.cache` 是进程内的。
2. **`use_mla=False` 是硬编码的**：普通 `Attention` 层永远申报不是 MLA，MLA 走另一个类 `MLAAttention`（那里传 `use_mla=True`）。
3. **可以外部注入**：模型可指定 `attn_backend=`，此时完全跳过选择逻辑 —— 也跳过 `validate_configuration`，这是"以源码为准"的一个具体坑。

`dtype` 取的是 `torch.get_default_dtype()`（`attention.py:381`），因为建模期间 vLLM 会把权重 dtype 设成默认 dtype。所以"选后端用的 dtype"是**模型 dtype**，KV cache dtype 由 `kv_cache_dtype` 参数单独传入。

选完之后还有三步：`impl_cls = self.attn_backend.get_impl_cls()` 造出 impl 实例并把 `num_heads`/`head_size`/`scale`/`kv_cache_dtype` 等实参传进去；`self.backend = AttentionBackendEnum[self.attn_backend.get_name()]` 把名字转回枚举；然后是下面这段。

`vllm/model_executor/layers/attention/attention.py:479-488`

```python
        # For cuda-alike (CUDA and ROCM) and cpu platforms, we control how
        # torch.compile works by registering the attention as one giant
        # opaque custom op. For other platforms, we directly call them
        # and let torch.compile handle them.
        self.use_direct_call = not current_platform.opaque_attention_op()

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
```

`static_forward_context[prefix] = self` 是整章最容易被跳过的一行：**attention 层把自己注册进编译配置的一个字典**。后面算子只传一个字符串 `layer_name`，内部靠这个字典反查层对象。这也是第 14 章分段图能在 attention 处切开的前提 —— 切口两侧传递的不是几十个张量，而是一个字符串。

`use_direct_call` 决定两条 forward 路径：CUDA/ROCm/CPU 上 `opaque_attention_op()` 返回 True（`vllm/platforms/cuda.py:637-638`），于是走 `torch.ops.vllm.*`；其他平台直接调 Python 函数，让平台自己的编译栈处理。

### 3.2 选后端：优先级 × 能力匹配

`get_attn_backend` 本身不做匹配，它只把散落的配置收成一个 `AttentionSelectorConfig`、应用 per-kind 覆盖、交给平台：

`vllm/v1/attention/selector.py:186-197`（节选）

```python
    # A per-KV-group override (keyed by KVCacheSpecKind) takes precedence over
    # the global backend; kinds not present in the map fall back to it.
    attention_config = vllm_config.attention_config
    backend = attention_config.backend
    if attention_config.backend_per_kind:
        kind = get_attn_spec_kind(
            use_mla=use_mla,
            has_sliding_window=has_sliding_window,
            attn_type=attn_type,
        )
        backend = attention_config.backend_per_kind.get(kind.value, backend)

    # The KV cache layout is resolved across all of the model's backends at once
    # in the engine core; a single selection cannot see its peers.
    return _cached_get_attn_backend(
        backend=backend,
        attn_selector_config=attn_selector_config,
        num_heads=num_heads,
        _run_kv_cache_dtype=(
            cache_config.cache_dtype if cache_config is not None else None
        ),
    )
```

决策输入分三层：

| 层次 | 输入 |
|---|---|
| 用户显式指定 | `attention_config.backend`、`attention_config.backend_per_kind[kind]` |
| 层的几何 | `head_size`、`dtype`、`kv_cache_dtype`、`block_size`（**仅当用户显式设过 `--block-size`**）、`num_heads` |
| 运行形态 | `use_mla`、`has_sink`、`use_sparse`、`use_mm_prefix`、`use_per_head_quant_scales`、`attn_type`、`has_sliding_window`、`use_non_causal`、`use_batch_invariant`（环境变量）、`use_kv_connector`、`use_pcp`、`use_dcp`、`use_adaptive_verification`、`use_rswa`、`use_hisparse` |

**per-kind 覆盖什么时候用得上。** `backend_per_kind` 的键是 `get_attn_spec_kind()` 从层信号推出来的 KV 组种类（`FULL_ATTENTION`、`SLIDING_WINDOW`、`MLA_ATTENTION`、`SLIDING_WINDOW_MLA`、`CROSS_ATTENTION`、`ENCODER_ONLY_ATTENTION`）。典型场景是**同一个模型里既有全注意力层又有滑动窗口层，而两类层的最优后端不同** —— 例如全注意力层想用 FlashInfer、滑动窗口层想用 FlashAttention（窗口语义在 FA 的 `window_size` 里是原生支持）。此时给一个全局 `--attention-backend` 必然有一类层吃亏，于是按 kind 分开指定：

```bash
vllm serve <model> -ac.backend=FLASHINFER \
    -ac '{"backend_per_kind": {"sliding_window": "FLASH_ATTN"}}'
```

（`-ac` 是 `--attention-config` 的简写，见 `vllm/engine/arg_utils.py:1930-1932`。）代码里的规则就是注释那句：**映射里有的 kind 用映射值，没有的回落到全局 `backend`**。

`block_size` 那行的条件是 `if cache_config is not None and cache_config.user_specified_block_size`：**只有用户显式指定过 block size 才把它当约束**，为了让 vLLM 能自由选后端偏好的块大小；反过来，硬指定导致高优先级后端被排除时平台会打 warning 建议去掉 `--block-size`。缓存键是 `(backend, attn_selector_config, num_heads, _run_kv_cache_dtype)`，而 `AttentionSelectorConfig` 是 `NamedTuple` —— 这是一条硬约束：**给选择器加输入字段必须同时加进这个 NamedTuple**，否则两次不同的选择会命中同一缓存项。

### 3.3 平台的优先级表

真正"比较"的地方在平台类：先按 `(use_mla, device_capability, num_heads, kv_cache_dtype, use_non_causal, head_size, use_mm_prefix)` 算出有序候选表，再逐个 `validate_configuration`，取 `priority` 最小者。

`vllm/platforms/cuda.py:167-179`

```python
        else:
            return [
                *(
                    [AttentionBackendEnum.TRITON_FLASH_ATTN]
                    if device_capability.major == 9 and use_mm_prefix
                    else []
                ),
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.FLASHINFER,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.FLEX_ATTENTION,
                AttentionBackendEnum.TURBOQUANT,
            ]
```

三件事从这段读出来：**优先级是"平台 × 算力 × 特殊需求"的函数**，不是固定表（SM100 上 FlashInfer 第一，见 `cuda.py:158-166`；其他卡上 FlashAttention 第一）；**特殊需求会插队**，`use_mm_prefix` 在 SM90 把 `TRITON_FLASH_ATTN` 插到最前、SM100 插入 `TRITON_FLASHINFER`，因为复合后端能在"需要双向的那部分 query"上用 Triton、其余用 FA/FlashInfer；**优先级表是 benchmark 的固化**，MLA 表里 `TOKENSPEED_MLA` 后面留着注释 "wins past bs≈8, regresses at bs≤2"，选后端没有任何运行期测速。

选中后取 `min(valid_backends_priorities, key=lambda c: c.priority)`（`cuda.py:521-524`）：数字越小优先级越高（`enumerate` 的下标）。

### 3.4 worker 启动：分组、造 builder、算最弱 CG 支持度

层选完后端，worker 侧要把**同构的层聚成组**，因为一个 builder 可以服务一组层 —— 同组层的 metadata 完全一样：

`vllm/v1/worker/gpu/attn_utils.py:258-271`

```python
            # Split on per-rank num_heads_q so layers with different Q-head
            # counts (e.g. a spec-decode draft head and its target) get separate
            # metadata builders.
            num_heads_q = getattr(attn_layers[layer_name], "num_heads", 0)
            key = (attn_backend.full_cls_name(), layer_kv_cache_spec, num_heads_q)
            if key not in group_map:
                group_map[key] = AttentionGroup(
                    attn_backend, [layer_name], layer_kv_cache_spec, kv_cache_group_id
                )
                group_order.append(key)
            else:
                group_map[key].layer_names.append(layer_name)

        attn_groups.append([group_map[key] for key in group_order])
```

分组键是三元组：**后端类全名 + KV cache spec + 本 rank 的 Q 头数**，任一不同就拆组。`KV cache spec` 是 dataclass（带 `__eq__`），所以"块大小、头数、量化模式都相同"的层会落到一组。

这就回答了"为什么可能 per-layer 不同"：

| 原因 | 例子 | 后果 |
|---|---|---|
| 滑动窗口 | 一部分层全局、一部分层局部 | `has_sliding_window` 不同 → 可能选到不同后端；同后端也分属不同 KV 组 |
| 注意力类型 | encoder-decoder 的 cross attention | 只有支持 `ENCODER_DECODER` 的后端可用 |
| 量化 KV 的例外层 | `kv_cache_dtype_skip_layers` 命中 | `kv_cache_dtype` 变回 `auto`，可能选到不同后端 |
| MLA 与非 MLA 混用 | 少见，但 draft 头可能与 target 不同 | 后端族完全不同 |
| Q 头数不同 | draft 层与 target 层 | 同后端也拆成两个组、两个 builder |

分组与选后端都完成后，四种主流后端在关键能力上的分布如下（数值全部来自各后端类的 `supports_*` 实现与 `AttentionCGSupport` 声明）。

**怎么读这张表**：不需要背。按三行的顺序看就够 —— 先看"算力要求"排除你机器上根本装不上的后端；再看"head size"与"KV dtype"判断你的模型 + `--kv-cache-dtype` 组合是否被服务；最后看"CG 支持度"决定第 14 章的 `cudagraph_mode` 能开到哪一档。其余行（滑动窗口、MLA、KV 写入形态）是解释"为什么高优先级后端被否掉"时才回头查的细节，选择器本身会替你逐条判定。

| 能力 | `FLASH_ATTN` | `FLASHINFER` | `TRITON_ATTN` | MLA 后端（`MLACommonBackend` 族） |
|---|---|---|---|---|
| 算力要求 | ≥ SM80（`supports_compute_capability`） | SM80–SM121 | 任意（恒 `True`） | 各子类各异（`FLASH_ATTN_MLA`/`FLASHMLA`/`TRITON_MLA`…） |
| head size | 8 的倍数且 ≤256；FA4 或 XPU 可到 512 | `[64, 128, 256, 512]` | ≥32 | `[320, 512, 576]` |
| KV dtype | auto/fp16/bf16/fp8/fp8_e4m3 | 以上 + fp8_e5m2/nvfp4 | auto/fp16/bf16/fp8 等 | 含 MLA 专用的 `fp8_ds_mla`、`nvfp4_ds_mla` |
| 滑动窗口 / 非因果 | ✓ / ✓ | ✓ / ✓（个别组合受限） | ✓ / ✓ | ✗ 滑动窗口（`Attention.get_kv_cache_config` 里断言） |
| MLA / 稀疏 | ✗ / ✗ | ✗ / ✗ | ✗ / ✗ | ✓ / 子类 `is_sparse()` |
| CG 支持度 | FA3/FA4/XPU：`ALWAYS`；FA2：`UNIFORM_BATCH` | `UNIFORM_BATCH` 或 `UNIFORM_SINGLE_TOKEN_DECODE` | `ALWAYS` | `UNIFORM_BATCH` 等 |
| KV 写入是否在同一次调用里 | 否（`forward_includes_kv_cache_update = False`） | 是 | 否 | 由 `do_kv_cache_update` 单独做 |

分组完成后立刻算**整模型最弱的 CUDA Graph 支持度**：`get_attn_cg_support` 遍历所有组的 builder，取 `AttentionCGSupport` 的最小值（`ALWAYS=3 > UNIFORM_BATCH=2 > UNIFORM_SINGLE_TOKEN_DECODE=1 > NEVER=0`）。这个最小值是第 14 章 `cudagraph_mode` 降级的输入 —— 混合模型里只要有一层用 `NEVER` 的后端，整模型的 FULL CUDA Graph 就得放弃。

### 3.5 每步：从公共元数据到每层 metadata

一个调度步里，runner 先造一份 `CommonAttentionMetadata`，再逐组构造：

`vllm/v1/worker/gpu/attn_utils.py:563-582`（节选）

```python
        for attn_group in groups:
            attn_metadata_builder = attn_group.get_metadata_builder(ubatch_idx)
            # …（Mamba 组用 update_block_table 复用上一份 metadata）
            if reuse_key in cached_metadata:
                metadata = attn_metadata_builder.update_block_table(
                    cached_metadata[reuse_key], block_table, slot_mapping
                )
            elif for_cudagraph_capture:
                metadata = attn_group.build_metadata_for_cudagraph_capture(
                    common_attn_metadata, ubatch_idx
                )
            else:
                # …（模型特有的额外参数，见 model_specific_attn_metadata）
                metadata = attn_group.build_metadata(
                    common_attn_metadata, ubatch_idx, **attn_metadata_extra_kwargs
                )
            if reuse_key is not None and reuse_key not in cached_metadata:
                cached_metadata[reuse_key] = metadata
            for layer_name in attn_group.layer_names:
                attn_metadata[layer_name] = metadata
```

最后两行是"一份 metadata 服务整组层"的落点：同一个对象被塞进 `attn_metadata[layer_name]` 多次。所以同组的两层，metadata 是**同一个 Python 对象**，改一个就是改另一个。这是实现新后端时容易踩的坑：不要往 metadata 上写"本层私有"的可变状态。

`ubatch_idx` 是微批（ubatch / DBO）编号，机制见 [第 12 章](../12-model-runner/README.md)的 DBO 一节；这里只需要知道两点：同一时刻只有一个微批在跑（**串行**共用一条计算流），所以大块 workspace 可以共享；但 builder 可能用**内部持久缓冲**保存与本微批绑定的中间量，多个微批共用一个 builder 会互相覆盖。`AttentionGroup.metadata_builders` 因此是**列表**，长度等于微批数 —— 注释给的理由是 builder 可能用内部持久缓冲，多微批共享会互相踩；配套地 `init_attn_backend` 把第一个 builder 的 workspace 通过 `set_workspace_buffer` 分发给其余 builder（`attn_utils.py:302-309`），因为微批**串行**使用同一条计算流。

### 3.6 forward：custom op 里的最后一步

`vllm/model_executor/layers/attention/attention.py:840-867`（节选）

```python
def unified_attention_with_output(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
    output_scale: torch.Tensor | None = None,
    output_block_scale: torch.Tensor | None = None,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    # kv_cache_dummy_dep is not used but accepting it creates a data dependency
    # that ensures torch.compile preserves ordering between KV cache update and
    # attention forward.
    del kv_cache_dummy_dep
    layer_name = _resolve_layer_name(layer_name)
    attn_metadata, self, kv_cache, _ = get_attention_context(layer_name)

    self.impl.forward(
        self,
        query,
        key,
        # …（value、kv_cache、attn_metadata）
        output=output,
        output_scale=output_scale,
        output_block_scale=output_block_scale,
    )
```

（它上面还有两个装饰器 `@eager_break_during_capture` 与 `@maybe_transfer_kv_layer`。）四个设计点：

1. **`output` 是入参，不是返回值**。理由在 `docs/design/torch_compile.md` 的 "Cudagraph Capture" 节：让输出显存在图外分配，CUDA Graph 才能把"分配 + 逐 token 计算"留在图里、只把 attention kernel 排除在外。第 14 章会用到这条。
2. **`layer_name` 是字符串**。反查逻辑在 `get_attention_context`：依次读 `forward_context.attn_metadata`、`no_compile_layers`、`slot_mapping` 三个字典。
3. **`kv_cache_dummy_dep` 是数据依赖 hack**。KV 写入与 attention 被拆成两个 op（FA 与 Triton 的 `forward_includes_kv_cache_update = False`），编译器不知道两者有先后，于是用一个 0 元素张量串起来。它上面还有两个装饰器：`@maybe_transfer_kv_layer` 是 PD 分离的 KV 传输钩子，`@eager_break_during_capture` 是 breakable CUDA Graph 的断点标记（其注释要求它必须是**最外层**）。

注册只用一次调用（`attention.py:870-874`）：`direct_register_custom_op(op_name="unified_attention_with_output", op_func=..., mutates_args=["output", "output_block_scale"])`。`mutates_args` 必须如实申报，否则 `torch.compile` 会把写入优化掉；注意它没有列 KV cache —— KV cache 是通过 `layer_name` 反查到的，这是"不透明算子"的典型特征：**副作用超出了 schema 能描述的范围**。

## 四、实现细节与设计取舍

### 4.1 为什么 metadata 构造要与 forward 分离

三条理由，每条都能在源码里指到具体行。

**理由一：metadata 构造里有 host 分支。** FlashAttention 的 builder 会决定要不要跑 AOT 调度：

`vllm/v1/attention/backends/flash_attn.py:915-932`（节选）

```python
        """fast_build disables AOT scheduling, used when there will be few
        iterations i.e. spec-decode
        """
        # …（把 common_attn_metadata 的字段逐个取出；批不变模式下
        #     max_seq_len 直接取 max_model_len）
        # Disable AOT schedule for spec-decode proposer (not worth the overhead)
        # and for batch invariance (schedule varies with max_seqlen_q/k).
        aot_schedule = (
            self.aot_schedule and not fast_build and not envs.VLLM_BATCH_INVARIANT
        )
```

`aot_schedule` 是 Python 布尔，后面据此调或不调 FA 的调度函数。这个分支必须在 host 上、在图外完成：放进 `forward` 会让 Dynamo 试图追踪 host 决策。

这条也顺带解释了 2.3 那个"GPU 与 CPU 各留一份"的设计：host 分支要读的是**标量**（批里有几个请求、最长 query 多长、要不要重排），而 kernel 要的是**张量**。如果让 host 从 GPU 张量上取标量，一次 `.item()` 就是一次设备同步：既慢（每步多几微秒到几十微秒），又会让 CUDA Graph 无法重放（重放期间不允许这种同步点）。所以 `query_start_loc`、`seq_lens`、`encoder_seq_lens` 都各有 CPU 副本，专门喂给 host 决策。

**理由二：builder 可以承担"每步只跑一次的重活"。** FlashInfer 的 `plan()` 就是典型：

`vllm/v1/attention/backends/flashinfer.py:2173-2193`（节选）

```python
                    prefill_wrapper.plan(
                        qo_indptr=qo_indptr_prefill_cpu,
                        paged_kv_indptr=paged_kv_indptr_prefill_cpu,
                        paged_kv_indices=paged_kv_indices,
                        paged_kv_last_page_len=paged_kv_last_page_len_prefill_cpu,
                        seq_lens=kv_lens_prefill_cpu,
                        num_qo_heads=self.num_qo_heads,
                        num_kv_heads=self.num_kv_heads,
                        # …（head_dim / page_size / causal / sm_scale /
                        #     window_left / logits_soft_cap / dtype 等）
                    )
                attn_metadata.prefill = FIPrefill(wrapper=prefill_wrapper)
```

`plan()` 是 FlashInfer 的两段式 API：先在 CPU 上算分块方案（要读 `qo_indptr`、`paged_kv_last_page_len` 的 CPU 副本），`run()` 时只执行。如果允许在 `forward` 里 `plan()`，每一步都要在 GPU kernel 边界上过一遍 CPU 张量。所以 `plan()` 落在 builder，`run()` 落在 impl，中间用 `metadata.prefill` 传 wrapper 对象。

**理由三：builder 可以按批形状预分配 workspace。** Triton 的 scratch 大小取决于 `max_num_seqs`、`max_num_batched_tokens` 甚至 `cudagraph_capture_sizes`（阈值要对齐捕获尺寸），都是启动期信息。三条合起来一句话：**metadata 是慢路径的产物，forward 是快路径。**

顺带解释仍留在签名里的 `common_prefix_len`：docstring 写着 `common_prefix_len: Deprecated and always 0. Kept for compatibility with out-of-tree builders.` —— 这是外部插件兼容性留下的化石参数。

### 4.2 三种后端的 kernel 调用形态

**FlashAttention：一次 varlen 调用打天下。**

`vllm/v1/attention/backends/flash_attn.py:1496-1521`（节选）

```python
            _FA4_DENSE_ATTENTION_KERNEL(
                q=query[:num_actual_tokens],
                k=key_cache,
                v=value_cache,
                out=output[:num_actual_tokens],
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_query_len,
                seqused_k=seqused_k,
                max_seqlen_k=max_seq_len,
                # …（softmax_scale / causal / window_size / block_table /
                #     softcap / scheduler_metadata / descale / dynamic_causal）
                num_splits=attn_metadata.max_num_splits,
                mask_mod=rswa_mask_mod_fn or mm_mask_mod,
                aux_tensors=rswa_aux or mm_aux,
            )
            return output
```

形态上是 **varlen + paged KV**：`cu_seqlens_q` 描述 query 怎么分给各请求，`seqused_k` + `block_table` 描述每个请求的 KV 在哪。

"KV cache 最后一维是 `2*head_size`"值得单独解释：vLLM 把 K 与 V **打包进同一块显存**，前 `head_size` 是 K、后 `head_size` 是 V（等价于 `[num_blocks, num_kv_heads, block_size, 2, head_size]`）。所以 `key_cache` 与 `value_cache` 不是两个张量，而是同一块显存的两个切片 —— FA 就是这样切开的：

`vllm/v1/attention/backends/flash_attn.py:1358-1359`

```python
        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
```

这个布局的直接影响写在 `AttentionSpec` 的页大小公式里：每个 (head, state) 单元占 `(head_size + head_size_v)` 个元素（`vllm/v1/kv_cache_interface.py:498-503`，`head_size_v` 缺省等于 `head_size`，于是就是 `2*head_size`）。打包带来的好处是**一个 `slot_mapping` 就够**：K 与 V 用同一个槽号，写入时按偏移量分开写；若是两个独立张量，就需要两套槽映射或一次二维间接寻址。GQA 在 FA 里是隐式的 —— `q` 是 `[num_tokens, num_heads, head_size]`，`k`/`v` 是 `[num_blocks, num_kv_heads, block_size, 2*head_size]`，头数不同由 kernel 内部处理。`num_splits` 只在 full CUDA Graph 且批小时非 0，注释解释了原因：`num_splits > 1` 会增加显存占用（中间缓冲是 `[num_splits, num_heads, num_tokens, head_size]`）。

**FlashInfer：一次调用处理两段。**

`vllm/v1/attention/backends/flashinfer.py:2717-2721`

```python
        # Regular attention (common case).
        # Decodes are at the front and prefills are at the back.
        if num_prefill_tokens > 0:
            prefill_query = query[num_decode_tokens:]
            assert prefill_query.shape[0] == num_prefill_tokens
```

"decode 在前、prefill 在后"是 FlashInfer 后端的**不变量**，由 builder 侧重排保证。机制是一个阈值 `reorder_batch_threshold`：builder 在构造时声明"query 长度不超过此值的请求可以当 decode 处理"，runner 据此把 decode 行挪到批前部；带投机解码时阈值由 `max_decode_query_len()` 抬到 `1 + num_speculative_tokens`（`vllm/v1/attention/backend.py:582-600`），因为验证请求的 query 长度不是 1。必须重排的原因是 FlashInfer 的 prefill 与 decode 是两个不同 API，同一批里两段必须各自连续。

**Triton：自己决定 2D 还是 3D kernel。** 它的 `build()` 只做字段搬运（`TritonAttentionMetadata` 的字段见 2.3 的表），真正的决策在 builder 的 `__init__` 里：`seq_threshold_3D` 的来历写在那里：2D kernel 的 launch grid 是 `(num_q_blocks, num_heads_kv)`，为了让 grid 填满 SM，序列数不能太少；太少时改用 3D kernel。开了 CUDA Graph 之后阈值还要对齐最近的捕获尺寸，否则同一张图里可能走到另一条执行路径。

| 维度 | FlashAttention | FlashInfer | Triton |
|---|---|---|---|
| 调用次数/步 | 1 次 varlen | prefill 1 次 + decode 1 次（可能再加 mm_prefix 路径） | 1 次（2D 或 3D） |
| 批内顺序要求 | 无 | **decode 必须在前** | 无 |
| 预规划 | `scheduler_metadata`（AOT split） | `plan()` 生成 wrapper | 阈值 + scratch 预分配 |

### 4.3 varlen / paged KV / GQA / MLA 的处理差异

| 特性 | 在数据里怎么表达 | 谁负责 |
|---|---|---|
| varlen | `query_start_loc`（GPU）+ CPU 副本 | runner 填；FA 作 `cu_seqlens_q`；FI 作 `qo_indptr`；Triton 算 grid |
| paged KV | `block_table` + `seq_lens` + `block_size` | 第 9 章分配；第 12 章下发；kernel 按块寻址 |
| slot 写入 | `slot_mapping` | `BlockTables` 算；FA/Triton 用独立 op 写，FlashInfer 在同一批里写 |
| GQA / MQA | **不额外表达**，靠 `num_heads` 与 `num_kv_heads` 的整数比 | impl 的 `__init__` 断言整除；kernel 内部按比值分组 |
| MLA | KV cache 是压缩 latent（`kv_lora_rank + qk_rope_head_dim`） | `MLAAttentionImpl.forward_mqa` / `forward_mha` 两条路 |

整章没有"GQA 专用字段"，因为 GQA 是**形状问题**而非**寻址问题**；MLA 相反 —— KV 的**语义**变了，所以必须换一套 impl 接口。

### 4.4 MLA 为什么再分一层 prefill backend

`vllm/model_executor/layers/attention/mla_attention.py:2114-2128`

```python
    # New for MLA (compared to FlashAttention)
    # For handling prefill decode split
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int

    causal: bool = True

    # The dimension of the attention heads
    head_dim: int | None = None

    prefill: MLACommonPrefillMetadata | None = None
    decode: D | None = None
```

`prefill` 的类型是基类 `MLACommonPrefillMetadata`（内含 `chunked_context`：一块 workspace 张量 + 若干 `ContextChunk`），`decode` 的类型是类型参数 `D`（各后端自定义，例如 `FlashAttnMLADecodeMetadata` 加了 `scheduler_metadata` 与 `max_num_splits`）。

为什么 prefill 还要挂一个独立的 `prefill_backend`？因为 MLA 的 prefill 与 decode 在计算上不是同一件事：decode 是 MQA 形态的矩阵-向量、KV 是压缩 latent，走 `forward_mqa`；prefill 的 query 多，要么把 latent 上投影回完整 K/V，要么用专门的 ragged kernel。于是 vLLM 允许多个 prefill 后端共存，由 `-ac.mla_prefill_backend` 或自动优先级（`vllm/v1/attention/backends/mla/prefill/selector.py`）选一个。`-ac` 是 `--attention-config` 的简写（`vllm/engine/arg_utils.py:1930-1932`），所以这一项等价于 `--attention-config '{"mla_prefill_backend": "FLASH_ATTN"}'`；不设时走自动优先级（默认先试 FlashAttention），字段定义见 `vllm/config/attention.py` 的 `AttentionConfig.mla_prefill_backend`。

`vllm/v1/attention/backends/mla/flashattn_mla.py:358-377`（节选）

```python
        assert kv_c_and_k_pe_cache.numel() > 0
        assert attn_metadata.decode is not None

        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError("FP8 FlashAttention MLA not yet supported")

        kv_c_cache = kv_c_and_k_pe_cache[..., : self.kv_lora_rank]
        k_pe_cache = kv_c_and_k_pe_cache[..., self.kv_lora_rank :]

        # NOTE(matt): During CUDA graph capture, max_query_len can be 0, but the
        # kernel uses this to calculate grid dimensions. Ensure it's at least 1
        # to prevent invalid grid configuration during graph capture.
        max_seqlen_q = max(attn_metadata.decode.max_query_len, 1)
```

两个细节。其一，`k_pe_cache.unsqueeze(-2)` 把 head 维变成 1、再配 `q_v=q_nope`，让 kernel 知道 V 的 head dim 与 K 不同 —— MLA 的 K 是 `qk_nope_head_dim + qk_rope_head_dim`、V 是 `v_head_dim`，两者不等，这正是 `supports_head_size_v()` 存在的原因。其二，`max(..., 1)` 的注释是"捕获期与运行期语义不同"的第一个例子：捕获时 `max_query_len` 可能是 0，而 kernel 拿它算 grid。

### 4.5 两套自定义算子机制

**机制一：`CustomOp`（`vllm/model_executor/custom_op.py`）—— 按平台分派。**

`vllm/model_executor/custom_op.py:194-205`

```python
        if current_platform.is_rocm():
            return self.forward_hip
        elif current_platform.is_cpu():
            return self.forward_cpu
        elif current_platform.is_tpu():
            return self.forward_tpu
        elif current_platform.is_xpu():
            return self.forward_xpu
        elif current_platform.is_out_of_tree():
            return self.forward_oot
        else:
            return self.forward_cuda
```

模型是"一个算子多种实现，建模期决定用哪个"：`dispatch_forward` 在 `__init__` 里跑一次，结果存进 `self._forward_method`。它先问 `enabled()`（读 `CompilationConfig.custom_ops`，即 `['all']` / `['none']` / `['-op1']` 之类的就地开关），再把自己登记进 `enabled_custom_ops` 或 `disabled_custom_ops`。同文件里 `PluggableLayer` 是另一回事：它支持整类替换（OOT）而非按平台换 forward。

**机制二：`vllm/ir/` —— 带 schema、按 provider 优先级分派。**

`vllm/ir/op.py:216-224`

```python
        lib = vllm_ir_torch_lib
        lib.define(self.name + self._schema_str)
        # CompositeExplicitAutograd is not decomposed
        # by ATen IR normalization in AOTAutograd
        lib.impl(self.name, self._inner_call, dispatch_key="CompositeExplicitAutograd")
        lib._register_fake(self.name, self._fake_call)
        torch_ops = _torch_ops_subtree(lib)
        assert hasattr(torch_ops, name)
        self.torch_op: torch._ops.OpOverload = getattr(torch_ops, name).default
```

它把 Python 原生实现注册成 `torch.ops.vllm_ir.<name>`，schema 由 `infer_schema` 从签名推出。三个编译期名词各用半句解释：**fake tensor** 是只有形状与 dtype、没有真实数据的"元数据张量"，编译期用它推图而不占显存；**AOTAutograd** 是 `torch.compile` 里负责把前向图在编译期拆成前向/反向两部分的组件；`dispatch_key` 特意选 `CompositeExplicitAutograd`，是因为带这个 key 的算子不会被 AOTAutograd 在图规范化阶段拆开内部 —— 一旦被拆开，fusion pass 就再也认不出 `rms_norm + quant` 这个整体模式了。`vllm/ir/ops/layernorm.py` 里的 `@register_op def rms_norm(...)` 写的是**纯 PyTorch**（fp32 上算方差、乘权重、转回原 dtype）；加速实现由别处以 `@rms_norm.register_impl("flashinfer", ...)` 注册进 `impls`。启动时 `IrOp.set_priority([...])` 定下优先级链，`dispatch()` 沿链找第一个 `supported` 且 `supports_args(*args)` 为真的实现。

| 维度 | `CustomOp` | `IrOp` |
|---|---|---|
| 分派依据 | 平台 + 启用开关 | provider 优先级链 + 参数级 `supports_args` |
| 决定时机 | `__init__` 时一次 | 每次调用（`dispatch` 在热路径上） |
| 配套 | 无 | `register_fake`、`register_input_generator`、`get_tolerance` |
| 典型用途 | `RMSNorm`、`SiluAndMul`、`FusedMoE` 这类整层 | `rms_norm`、`silu_and_mul`、`rotary_embedding` 这类可被 fusion pass 重写的原子算子 |

`IrOp` 的动机与 fusion pass 直接相关：pass 要在图里认出 `rms_norm` + `quant` 这个模式再换成融合 kernel。如果 `rms_norm` 是不透明 torch op，pass 看不见；如果是纯 Python，Dynamo 又保不住边界。IR 的做法是"注册成 torch op 但保留 schema 与 provider 表"，让 pass 按名字匹配、在 lowering 时换成目标 provider。

### 4.6 为什么把 attention 排除在编译图外

`docs/design/torch_compile.md` 给了官方答案，这里拆成四条可验证的理由。一是**形状不可静态推导**：KV cache 是 `[num_blocks, num_kv_heads, block_size, 2*head_size]`，`num_blocks` 来自启动时 profiling，`block_table` 内容每步都变；符号形状能表达"token 数可变"，表达不了"寻址模式每步变"。二是**metadata 是 Python 对象**：`FlashInferMetadata.prefill` 是 wrapper 实例，还可能是 dict/list，追踪时要么失败要么被当常量。三是**host 决策无法进图**：4.1 的 `aot_schedule`、`plan()`、2D/3D 选择都是 Python 分支。四是 **CUDA Graph 需要"图外有 eager 段"**：所谓 piecewise（分段图）就是"把整图按算子切成若干段、段与段之间回到 eager 执行，再对每段单独做 CUDA Graph 捕获"，attention 正是那个切点。它的全部意义就是"attention 跑 eager、其余跑图"；attention 若在图内，任何一个后端能力不足就会让整模型的图都不可用（第 14 章展开）。

代价同样明确：**attention 边界处有 Python 开销** —— `flash_attn.py`、`flashinfer.py`、`triton_attn.py` 的 `forward` 里逐字重复着同一段注释：

> IMPORTANT! NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in eager-mode PyTorch. Thus, we need to be careful about any CPU overhead in this method. For example, `view` and `slice` (or `[:n]`) operations are surprisingly slow even in the case they do not invoke any GPU ops.

这是本章最值得记住的一句话：**attention 的 forward 是 eager 段，每个 Python op 都是成本。**

配套机制是 `splitting_ops`。`CompilationConfig._attention_ops` 把"在哪切开编译图"写成算子名清单：

`vllm/config/compilation.py:971-978`（节选）

```python
    _attention_ops: ClassVar[list[str]] = [
        "vllm::unified_attention_with_output",
        "vllm::unified_mla_attention_with_output",
        "vllm::mamba_mixer2",
        "vllm::short_conv",
        "vllm::zaya_cca",
        # Qwen4Exp's AMD backend still uses these splitting ops.
        "vllm::qwen4_exp_ple_short_conv",
        # …（另有约 15 项：线性注意力、稀疏 indexer、DeepSeek V4 等）
```

（完整清单共 24 项，权威来源就是这个 `_attention_ops` 类变量：`vllm/config/compilation.py:971-995`。要核对某个算子算不算"attention 切点"，直接看它是否在这 24 行里，不要从名字猜。）

这张表同时是"哪些算子算 attention"的权威定义。第 14 章讲它怎么被用；本章只需记住：**建模范式上，attention 是一个"图节点"，不是"一段图"**。

### 4.7 kernel 怎么被 Python 调到

`csrc/attention` 下的 kernel 有两种暴露方式。主流是 `torch.library` 直接绑定：

`csrc/torch_bindings.cpp:350-361`

```cpp
  // Merge attn states
  // Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005
  // can be used to combine partial attention results (in the split-KV case)
  ops.def(
      "merge_attn_states("
      "    Tensor! output,"
      "    Tensor!? output_lse,"
      "    Tensor prefix_output,"
      "    Tensor prefix_lse,"
      // …（suffix_output / suffix_lse / prefill_tokens_with_context）

      "    Tensor? output_scale=None) -> ()");
```

`Tensor!` 表示会被原地修改，`Tensor!?` 是"可能原地修改且可为空"。Python 侧通过 `vllm._custom_ops` 间接调用。另一种是独立 `TORCH_LIBRARY` 片段：ROCm 的 Octave 系列注意力有自己的 `csrc/attention/octave_torch_bindings.cpp`，用 `TORCH_LIBRARY_EXPAND` 单独注册，因为这类 kernel 只在特定硬件编译。

真正"调 kernel"的位置在 impl 的 `forward` 里，形态有三种：直接调 `_custom_ops` 里的函数（多数 KV cache 写入、量化）；调 Python 封装再转 torch op；调第三方库的 Python API（`flash_attn_varlen_func`、`flashinfer.*Wrapper.run`、triton launcher）。第三种最常见也最容易误判：**"vLLM 用了 FlashAttention"不等于"vLLM 里有 FlashAttention kernel"**，很多后端调的是上游库。

## 五、边界、并发与错误路径

**没有可用后端。** 候选表全被否时抛 `ValueError: No valid attention backend found for <device> with <config>. Reasons: {FLASH_ATTN: [...], ...}`。它在**建模期**抛出，表现为启动失败而非请求失败。排查顺序：先看 `head_size not supported`（模型形状），再看 `compute capability not supported`（硬件档次），最后看 `kv_cache_dtype not supported`（你设的 `--kv-cache-dtype` 没人支持）；显式指定后端时错误更直接（`Selected backend X is not valid for this configuration. Reason: [...]`）。

**metadata 与层不匹配。** `get_attention_context` 用 `layer_name` 反查；某层没注册进 `static_forward_context` 会 `KeyError`。建模期防重复注册的断言是 `if prefix in compilation_config.static_forward_context: raise ValueError(...)` —— 报 "Duplicate layer name" 通常是模型代码里两个 attention 层复用了同一个 `prefix`。

**padding 与 `num_actual_tokens`。** CUDA Graph 会把批 padding 到捕获尺寸，之后 `num_actual_tokens` 仍是真实 token 数（impl 靠它切片）、`seq_lens` 的 padding 行必须清零、`slot_mapping` 的 padding 项填 `PAD_SLOT_ID`（`cudagraph_utils.py:934`）使写入被丢弃。这三条是第 14 章"捕获期要传 `for_capture=True`"的前置知识。

**后端的"不支持"常在运行期才暴露。** 例如 `forward_mqa` 里的 `raise NotImplementedError("FP8 FlashAttention MLA not yet supported")`。这类检查放在 `forward` 而不是 `supports_*` 里，意味着选择器可能选到在特定路径下不支持的后端组合，错误要到第一次 forward 才出现。读源码时不要假设 `supports_*` 覆盖了所有路径。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/attention/backend.py` | 1167 行 | `AttentionBackend` / `AttentionMetadataBuilder` / `AttentionImpl` / `MLAAttentionImpl` / `CommonAttentionMetadata` / `AttentionCGSupport` |
| `vllm/v1/attention/selector.py` | 255 行 | `AttentionSelectorConfig`、`get_attn_backend`、`_cached_get_attn_backend`、`get_attn_spec_kind` |
| `vllm/v1/attention/backends/flash_attn.py` | 1970 行 | FA2/3/4 后端；`FlashAttentionMetadata`、builder、impl、FA4 JIT kernel 封装 |
| `vllm/v1/attention/backends/flashinfer.py` | 3427 行 | FlashInfer + TRT-LLM + XQA 三条路径，`plan()`/`run()` 两段式 |
| `vllm/v1/attention/backends/mla/` | 20+ 文件 | MLA 各后端；`prefill/` 下是独立的 prefill 后端族 |
| `vllm/model_executor/layers/attention/attention.py` | 874 行 | `Attention` 层、`unified_attention_with_output` 及其注册 |
| `vllm/ir/op.py` | 681 行 | `register_op`、`IrOp`、`IrOpImpl`、provider 优先级 |
| `vllm/v1/worker/gpu/attn_utils.py` | 595 行 | `init_attn_backend`、`build_attn_metadata`、`get_attn_cg_support` |
| `csrc/attention/` | — | `merge_attn_states`、MLA/CUTLASS MLA、Octave、DCP utils、DSA topk |
| `docs/design/attention_backends.md` | 253 行 | 自动生成的能力表与优先级表（讲"是什么"，不讲"为什么"） |

## 常见误读

**误读一："`AttentionBackend` 是一个实例，每层持有一个；而且一个进程只选一次后端。"**
实际是：`get_attn_backend` 返回**类**（`type[AttentionBackend]`），`Attention` 存的是类引用，后端类没有实例状态（真正的实例是 `AttentionImpl`）；调用粒度是**每层每 worker 进程一次**，32 层 × 4 个 TP worker = 128 次，只是 `@cache` 让重复输入命中缓存、不再走平台匹配。

**误读二："metadata 是每层一份。"**
实际是：一份 metadata 服务一个 `AttentionGroup`（后端 + spec + Q 头数都相同的一组层），同组 N 层共享**同一个 Python 对象**。写本层私有状态会污染整组。

**误读三："`num_prefills` / `num_decode_tokens` 是公共字段。"**
实际是：`CommonAttentionMetadata` 里没有它们。FA 有 `num_decode_reqs`/`num_prefill_reqs`/`num_decode_tokens`/`num_prefill_tokens`（注释注明仅 GQA-DCP 用），FlashInfer 有 `num_decodes`/`num_prefills`/…，Triton 一个都没有。

**误读四："选后端是看哪个后端最快。"**
实际是：能力匹配 + 固定优先级，没有任何运行期测速。优先级表是 benchmark 的固化结果，对特定负载可能不是最优；要换只能显式 `--attention-backend`。同理 `--block-size` 也不只是性能旋钮 —— 它**参与后端选择**（但仅当显式设置过，`user_specified_block_size`），设了高优先级后端不支持的块大小会让选择器降级。

**误读五："attention 被编译了，只是包成 custom op 所以快了。"**
实际是：attention **不在编译图里**。`splitting_ops` 在它前后把图切开，attention 本身在 eager 模式执行（piecewise CUDA Graph 的 eager 段）。包成 custom op 是为了让 Dynamo 能"跳过去"、从而捕获出前后两段完整图，不是为加速它。另外 `unified_attention_with_output` 返回的是 `None`，输出写进入参 `output` —— 这个反直觉设计是为了让显存分配留在编译图里（见 4.6 与第 14 章）。

## 自测

**1. 一个 24 层模型，`--kv-cache-dtype fp8`，第 0、1 层被 `kv_cache_dtype_skip_layers` 跳过。`get_attn_backend` 被调几次？可能选出几个不同的后端类？**

<details>
<summary>答案</summary>

调用次数 = 24 × worker 进程数（每层每进程一次）。可能选出**至多 2 个**不同后端类：被跳过的两层 `kv_cache_dtype` 回到 `"auto"`，其余层是 `"fp8"`，而它是 `AttentionSelectorConfig` 的字段。这两组还会被拆成不同的 `AttentionGroup`，因为分组键含 spec，spec 含 `kv_quant_mode`。
</details>

**2. 假设要给某个后端新增一个能力（例如"支持 head_size 与 head_size_v 不等"），按 1.3 的三层分工，最少要改哪一层？为什么另外两层不用动？**

<details>
<summary>答案</summary>

只改 `AttentionBackend` 这一层：加一个 `supports_head_size_v()` 之类的 classmethod 返回值（`validate_configuration` 与选择器都会自动吃到它）。不用改 impl，因为这个能力是**选型信息**，答案对同配置的所有层都一样、在建模期就能给出，不需要实例状态；不用改编译层，因为编译层只认 `layer_name` 这个字符串，不关心后端支持什么。反过来，如果某项改动要求 impl 提供新的实例状态（比如新增一种 KV 布局需要记住每层的 stride），那才必须动 impl —— 判据始终是"这份信息属于哪个生命周期"。
</details>

**3. 说出 `CommonAttentionMetadata` 里同时存在 GPU 与 CPU 两份的字段，并解释原因。**

<details>
<summary>答案</summary>

`query_start_loc` / `query_start_loc_cpu`、`encoder_seq_lens` / `encoder_seq_lens_cpu`，另有只有 CPU 上界的 `seq_lens_cpu_upper_bound`。原因：kernel 要 GPU 张量；host 侧决策（重排、varlen 切分、`plan()` 的参数、AOT schedule）要 Python 标量。从 GPU 读标量会触发同步，既慢又会破坏 CUDA Graph 的捕获与重放。
</details>

**4. FlashInfer 要求"decode 在前、prefill 在后"。谁保证这个不变量？违反会怎样？**

<details>
<summary>答案</summary>

builder 保证：`build()` 里调 `split_decodes_and_prefills(...)` 得到四个计数，重排由 `reorder_batch_threshold` 驱动（model runner 侧）。forward 时 impl 用 `query[num_decode_tokens:]` 切 prefill 并断言 `prefill_query.shape[0] == num_prefill_tokens`。违反时这个断言会失败；更隐蔽的错误是 block table 行切片与 query 切片错位，算错但不报错。
</details>

**5. 为什么 `unified_attention_with_output` 把 `output` 做成入参，而不是返回新张量？**

<details>
<summary>答案</summary>

为了让输出张量的分配发生在编译图内、attention kernel 之外。piecewise CUDA Graph 要把"分配 + 逐 token 计算"关进图里，只把 attention 留在 eager。若 attention 返回新张量，下游图段的输入地址每步都会变，图就无法 replay。`docs/design/torch_compile.md` 的 "Cudagraph Capture" 节写了这一点。
</details>

**6. `CustomOp` 与 `IrOp` 都能"换实现"，为什么需要两套？**

<details>
<summary>答案</summary>

分派粒度与时机不同。`CustomOp` 在 `__init__` 里按平台一次性决定 forward 用哪个方法，粒度是"整个层/算子"，不暴露 schema，适合 `RMSNorm`、`FusedMoE` 这类整块替换。`IrOp` 是带 schema 的 torch 算子，有 provider 优先级链与参数级 `supports_args`，还配了 `register_fake`／`register_input_generator`／`get_tolerance`，目的是让编译期 fusion pass 按名字匹配模式、在 lowering 时把 `native` 换成具体 provider。前者解决"平台差异"，后者解决"编译期算子替换"。
</details>

**7. 某后端申报 `_cudagraph_support = AttentionCGSupport.NEVER`，会发生什么？**

<details>
<summary>答案</summary>

`get_attn_cg_support` 取全模型最小值，于是最小值是 `NEVER`。第 14 章的 `resolve_cudagraph_mode_and_sizes` 会：若配置是 `FULL`/`FULL_AND_PIECEWISE` 且注意力是分段编译的，降级为 `PIECEWISE`；若注意力不是分段编译的，降级为 `NONE`。若降级后仍有 full CUDA Graph 需求，直接抛 `ValueError` 提示改用 `PIECEWISE`。
</details>

## 延伸阅读

- `docs/design/attention_backends.md`：自动生成的能力表与优先级表。本章讲它们**怎么被算出来**；查具体模型时直接看这张表更快。
- [第 12 章 GPU ModelRunner 与一次 forward](../12-model-runner/README.md)：metadata 的输入端。
- [第 14 章 torch.compile 与 CUDA Graph](../14-compile-cudagraph/README.md)：`splitting_ops` 与 piecewise 的另一半；[第 15 章 模型层](../15-model-layers/README.md)：`CustomOp` 在量化路径上的实际用法。
