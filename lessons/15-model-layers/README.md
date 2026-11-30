# 第 15 章：模型层：线性层、量化与 MoE

[第 12 章](../12-model-runner/README.md) 里，`execute_model()` 对一个 `nn.Module`
调了一次 `forward`；[第 14 章](../14-compile-cudagraph/README.md) 里这个 `forward`
被切成若干段图。但那个 `nn.Module` 是什么、参数长什么样、为什么和 HuggingFace 的
`state_dict` 名字不一样、`--tensor-parallel-size 8` 切的是哪一维，都没打开。它是
仓库里体量最大的一块：老目录 `vllm/model_executor/models/`（314 个 `.py`，历史实现）
与新目录 `vllm/models/`（1160 个 `.py`，新模型放这里；两者为何并存见 §2.1）——但逐个
读没有意义，都是同一套骨架的实例化。本章只讲骨架：注册表怎么把 `architectures` 变成
类、这个类必须长什么样、它用哪几个线性层拼出来、切分与量化何时发生、MoE 为什么不能复
用 MLP 的写法、权重怎么从 safetensors 名字落到切分好的参数上。代表模型只取 Llama
（dense）与 Qwen3-MoE（稀疏）。

先纠一个预期：这里的"模型层"不是"加载权重然后跑前向"的普通 PyTorch 模型，而是
**构造期就与并行度、量化格式、流水线切分绑定死的结构**：
`LlamaForCausalLM(vllm_config=..., prefix="")` 执行完，权重形状已由 TP 决定、量化
方法已选定，不属于本 rank 的层已是 `PPMissingLayer`，运行时只剩 GEMM 和通信。

## 本课定位

### 你将学会

- 说清 `architectures` 到模型类的五级解析顺序，以及 `model_impl`、`convert_type`、
  `runner_type` 各在哪一步介入。
- 解释 `def __init__(self, *, vllm_config, prefix)` 为何是硬约定，`prefix` 承担的
  三种语义（权重名 / 量化分派 / 子模型区分）。
- 手算五种并行线性层在本 rank 上的权重形状，指出哪一层做通信、做哪种通信。
- 读懂 `LinearMethodBase` 的两个钩子，追踪量化配置的四条来源与 `get_quant_method`
  的按类型分派。
- 画出 `FusedMoEFactory` 造出的三件套，说清 `prepare` → `experts` → `finalize`
  各做什么、token 在哪里被重排；并据此判断几类权重加载报错的成因。

### 前置知识

- [第 11 章 Executor 与分布式并行](../11-executor-worker/README.md)：
  `get_tensor_model_parallel_world_size()`、进程组、all-reduce 落点。
- [第 13 章 Attention 后端](../13-attention-backends/README.md)：`qkv_proj` 的输出
  喂给 `Attention`，但那部分不展开；[第 12 章 GPU ModelRunner](../12-model-runner/README.md)
  则是 `apply` 被调用时的上下文。
- PyTorch 的 `named_parameters()` 命名规则——理解 `prefix` 的前提。

### 本章不深入

- attention 计算与 KV cache 摆放 → 第 9、13 章；各量化 kernel（Cutlass / Marlin /
  DeepGEMM / Triton）内部的 MMA 与 scale 布局 → 只做表格式对比。
- 图捕获、编译缓存 → 第 14 章（本章的模块是那些图的被捕获对象）；LoRA 与多模态
  encoder → 第 18 章；draft 模型 → [第 16 章](../16-speculative-decoding/README.md)；
  all2all 后端逐个对比只给表格位置。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 架构名 | architecture | `config.json` 的 `architectures[0]`，注册表的键 | `_VLLM_MODELS`（`vllm/model_executor/models/registry.py:903`） |
| 前缀 | prefix | 模块在 checkpoint `state_dict` 里的名字前缀 | `maybe_prefix`（`vllm/model_executor/models/utils.py:1152`） |
| 线性方法 | linear method | 线性层的"建权重 + 算 GEMM"策略 | `LinearMethodBase`（`vllm/model_executor/layers/linear.py:127`） |
| 量化配置 / 量化方法 | quantization config / quantize method | 前者全模型共享，后者是单个模块的实现 | `QuantizationConfig`（`vllm/model_executor/layers/quantization/base_config.py:121`）、`QuantizeMethodBase`（同文件 26） |
| 列并行 | column parallel | 切输出维，各 rank 输出不同列，无通信 | `ColumnParallelLinear`（`vllm/model_executor/layers/linear.py:447`） |
| 行并行 | row parallel | 切输入维，输出部分和，需 all-reduce | `RowParallelLinear`（`vllm/model_executor/layers/linear.py:1722`） |
| 打包权重 | packed weight | 把 q/k/v 或 gate/up 拼成一个参数 | `MergedColumnParallelLinear`（`vllm/model_executor/layers/linear.py:754`） |
| 专家 | expert | 被 top-k 选中的子 MLP | `RoutedExperts`（`vllm/model_executor/layers/fused_moe/routed_experts.py:81`） |
| 路由 | router | 算出每 token 的 top-k 专家与权重 | `FusedMoERouter`（`vllm/model_executor/layers/fused_moe/router/fused_moe_router.py:13`） |
| 专家并行 | expert parallel (EP) | 专家集合切给不同 rank，token 需 all2all | `FusedMoEParallelConfig`（`vllm/model_executor/layers/fused_moe/config.py:1067`） |
| 专家映射 | expert map | 全局专家号 → 本 rank 局部号，非本 rank 为 `-1` | `determine_expert_map`（`vllm/model_executor/layers/fused_moe/expert_map_manager.py:26`） |
| 全归约 | all-reduce | 各 rank 持有一部分和，逐元素相加后每卡都得到完整结果 | `tensor_model_parallel_all_reduce`（`vllm/model_executor/layers/linear.py:1887`） |
| 关并行 | `disable_tp` | 让一层按单卡形状建参数（不切分、不通信），用于权重已被别处切好的场景 | `LinearBase.__init__`（`vllm/model_executor/layers/linear.py:311-316`） |
| 置换 / 对齐分块 | permute / align block size | 按专家号重排 token 行；把每专家的 token 补齐到 GEMM 块大小 | `moe_permute`（`vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py:145`）、`moe_align_block_size`（同目录 `moe_align_block_size.py:55`） |

## 一、模块总览：它在系统里的位置

模型层做三件事：把配置翻译成模块树、在构造期完成切分与量化、把 checkpoint 名字
对齐到参数名；它不做调度、不碰 KV cache、不写 kernel。

```text
config.json  architectures: ["LlamaForCausalLM"]
   |  查表 + 归一化 + transformers 回退
   v
ModelRegistry (registry.py)     441 条 架构名 -> (模块名, 类名)
   |  load_model_cls(): import_module + getattr
   v
LlamaForCausalLM                          models/llama.py
  +-- model: LlamaModel                   prefix="model"
  |    +-- embed_tokens: VocabParallelEmbedding   词表维切分
  |    +-- layers[i]: LlamaDecoderLayer     prefix="model.layers.i"
  |    |     +-- self_attn.qkv_proj: QKVParallelLinear   头维切分
  |    |     +-- self_attn.o_proj:   RowParallelLinear   输入维切分 + AR
  |    |     +-- mlp.gate_up_proj:   MergedColumnParallelLinear
  |    |     +-- mlp.down_proj:      RowParallelLinear
  +-- lm_head: ParallelLMHead              prefix="lm_head"
   |  每个 LinearBase.__init__ 里的一次分派
   v
quant_config 为 None ? UnquantizedLinearMethod
                     : resolve_quant_method(quant_config, layer, prefix)
```

关键：图里**没有运行时分支**——层在哪儿、权重什么形状、用哪个量化方法，全在
`__init__` 里定好。规模来自"架构多"而非"骨架多"：`_VLLM_MODELS` 由 10 个字典合并，共
441 条 `架构名 -> (模块名, 类名)`，其中 decoder-only 只有 110 条、多模态 135 条、
投机解码 73 条（`vllm/model_executor/models/registry.py:75-903`）。

## 二、关键数据结构

决定"用哪个类"的只有四个字段：

| 字段 | 取值 | 谁写 | 谁读 |
|---|---|---|---|
| `hf_config.architectures` | `list[str]` | transformers 加载 | `_get_model_architecture`（`vllm/model_executor/model_loader/utils.py:314`） |
| `model_impl` | `auto`/`vllm`/`transformers`/`terratorch` | `--model-impl` | `resolve_model_cls` |
| `convert_type` | `none`/`embed`/`classify` | 由 `runner_type` 与 `--convert` 推出 | `_normalize_arch`、`convert_model_cls` |
| `runner_type` | `generate`/`pooling`/`draft` | `--runner` | 同上 |

### 2.1 注册表里存的是字符串

表里存的不是类，是 `(module_name, class_name)` 两个字符串
（`vllm/model_executor/models/registry.py:1107-1113`）。`register_model` 的
docstring 写了原因：传字符串可以懒加载，"避免 import 模型时就初始化 CUDA，进而触发
`RuntimeError: Cannot re-initialize CUDA in forked subprocess`"。

`vllm/model_executor/models/registry.py:1307-1316`

```python
        """Register an external model to be used in vLLM.

        `model_cls` can be either:

        - A [`torch.nn.Module`][] class directly referencing the model.
        - A string in the format `<module>:<class>` which can be used to
          lazily import the model. This is useful to avoid initializing CUDA
          when importing the model and thus the related error
          `RuntimeError: Cannot re-initialize CUDA in forked subprocess`.
        """
```

函数体其余部分（同文件 1325-1345）：传字符串按 `:` 切成两段建
`_LazyRegisteredModel`；传类则走 `_RegisteredModel.from_model_cls` 立刻反射读出接口
标记（`_ModelInfo`，同文件 999-1029）。重名**直接覆盖**，只打 debug 日志——
`--model-class-overrides` 就靠这条语义（`vllm/config/model.py:1251-1276`）。

vLLM 自己的表全用字符串：`ModelRegistry` 是
`_ModelRegistry({arch: _LazyRegisteredModel(...) for arch, (mod, cls) in _VLLM_MODELS.items()})`
（`vllm/model_executor/models/registry.py:1668-1676`），而模块名由
`_resolve_module_name`（同文件 1659-1665）决定：以 `vllm.` 开头的原样返回，否则加上
`vllm.model_executor.models.` 前缀。于是
`"LlamaForCausalLM": ("llama", "LlamaForCausalLM")` 展开成
`vllm.model_executor.models.llama:LlamaForCausalLM`，而
`"DeepseekV4ForCausalLM": ("vllm.models.deepseek_v4", ...)` 走新目录布局——新模型
可以放在 `vllm/models/` 下，这就是这套机制存在的原因。

真正 import 的两行在 `load_model_cls`（同文件 1240-1242），外面包了 `lru_cache` 与
`current_platform.verify_model_arch`（后者是"该架构在当前平台不支持"的来源）；异常被
吞、返回 `None`，最终由 `_raise_for_unsupported` 统一报错（同文件 1347-1382）。
`_ModelInfo` 首次计算在**子进程**里做（同文件 1226-1238，注释写明
`to avoid initializing CUDA`），因为 `ModelConfig.__init__` 就要调它
（`vllm/config/model.py:785`），那时进程模型还没定。

### 2.2 `LinearBase` 的字段与五种并行线性层

| 字段 | 含义 | 谁写 | 谁读 |
|---|---|---|---|
| `input_size`/`output_size` | **全局**输入/输出维（未切分） | 构造参数 | `create_weights` 的 total 实参 |
| `tp_rank`/`tp_size` | 本层并行位置；`disable_tp=True` 时改成 `0`/`1` | `__init__` | `weight_loader` 算切分偏移 |
| `disable_tp` | 让本层按单卡形状建参数、不切分也不通信 | 模型实现 | `LinearBase.__init__`（`vllm/model_executor/layers/linear.py:311-316`） |
| `quant_method` | 策略对象 | `__init__` 里分派 | `forward` 里调 `quant_method.apply` |
| `prefix` | 本层在 checkpoint 里的名字 | 父模块拼好传入 | 量化方法判断"这层要不要量化" |
| `skip_bias_add`/`return_bias` | bias 是否延后/一并返回 | 模型实现 | `forward` 的返回形状 |

`prefix` 是**功能性**的：`Fp8Config.get_quant_method` 用它调 `is_layer_skipped(...)`
决定这层走量化还是退回 `UnquantizedLinearMethod`，checkpoint 的 `ignored_layers`
就靠这个名字匹配。`disable_tp` 则用于"权重已由别的机制切好、本层不能再切"的场景：
例如 `qwen3_dflash.py:601` 的注释是 `holds this rank's K/V rows`（每卡只持有自己的
那几行），`deepseek_v2.py:905` 的 fused-A-GEMM 包装层也这么建。

| 类 | 本 rank 权重形状（H 输入 / N 输出 / T=`tp_size`） | 通信 |
|---|---|---|
| `ReplicatedLinear` | `[N, H]`，每 rank 一份完整副本 | 无 |
| `ColumnParallelLinear` | `[N/T, H]` | 无；`gather_output=True` 时 all-gather |
| `MergedColumnParallelLinear` | `[Σ(Nᵢ/T), H]`，每段 Nᵢ 分别除 T | 无 |
| `QKVParallelLinear` | `T ≤ n_kv`：`[Hq/T + 2·Hkv/T, H]`；`T > n_kv`：`[Hq/T + 2·Hkv, H]`（KV 头复制） | 无 |
| `RowParallelLinear` | `[N, H/T]` | `reduce_results=True` 时 all-reduce |
| `VocabParallelEmbedding` / `ParallelLMHead` | 词表维切分 | 输出前 all-reduce（`vllm/model_executor/layers/vocab_parallel_embedding.py:583-585`） |

表里 `T = tp_size`；`n_q`/`n_kv` 是 Q/KV 的**头数**（32 与 8），`Hq = n_q × head_size`、
`Hkv = n_kv × head_size` 是**宽度**（4096 与 1024）——注意条件比的是头数 `n_kv`，
不是宽度 `Hkv`。`T ≤ n_kv` 时 KV 头按 `T` 切；`T > n_kv` 时每个 rank 分不到一个完整
KV 头，于是 `num_kv_heads=1`、`num_kv_head_replicas = T / n_kv`，**每卡持整份 KV**
（`vllm/model_executor/layers/linear.py:1150-1155`）。拿 `T=16`、`n_kv=8` 代进第一行
会得错形状，这是本章最容易算错的一格（自测 1 就是这个情形）。

**本章后文复用这组假设**：`hidden=4096`、`intermediate=14336`、32 个 Q 头、8 个 KV
头、`head_size=128`、bf16（2 B/元素）、`TP=2`、32 层。于是 `Hq=4096`、`Hkv=1024`，
每卡 16 个 Q 头、4 个 KV 头：

| 层 | 每卡权重形状 | 每卡字节 | 32 层合计 | 切分/通信 |
|---|---|---|---|---|
| `qkv_proj` | `[16×128 + 4×128 + 4×128, 4096] = [3072, 4096]` | 24 MiB | 768 MiB | 切输出维，无通信 |
| `o_proj` | `[4096, 32×128/2] = [4096, 2048]` | 16 MiB | 512 MiB | 切输入维，all-reduce |
| `gate_up_proj` | `[2×14336/2, 4096] = [14336, 4096]` | 112 MiB | 3.5 GiB | 切输出维，无通信 |
| `down_proj` | `[4096, 14336/2] = [4096, 7168]` | 56 MiB | 1.75 GiB | 切输入维，all-reduce |

四者合计 208 MiB/层、**约 6.5 GiB/卡**；同一模型在 `TP=1` 下是 416 MiB/层、约 13 GiB
——这就是 §4.1 "构造期切分省掉一半峰值"的具体数字（乘层数后还要加 embed/lm_head
与 KV cache，见第 9 章）。字节数算法：`元素个数 × 2 B`，例如
`3072 × 4096 × 2 B ≈ 24 MiB`。

## 三、主流程逐步拆解

### 3.1 架构名归一化，然后五级回退

`architectures` 里的名字未必是注册表的键：可能带任务后缀要映射回基类，也可能用户
指定 `--convert embed` 该找 embedding 版本。这就是 `_normalize_arch`
（`vllm/model_executor/models/registry.py:1476-1500`）：先直接查表，未命中就
`try_match_architecture_defaults(...)` 取 `runner_type`/`convert_type` 需要的后缀，
再枚举替换找第一个在表里的基类名。注释第 1483-1484 行承认了自我指涉：这两个字段本身
由 `inspect_model_cls` 推出（`vllm/config/model.py:746-757`），首次调用时还不存在，
所以用 `getattr(..., None)` 取默认匹配。`model_impl` 默认 `"auto"`
（`vllm/config/model.py:425`）——所以 `resolve_model_cls` 不是纯查表。

`resolve_model_cls` 的实际顺序（同文件 1555-1607）：

1. `model_impl == "transformers"`：只找 transformers 后端类，找不到不降级。
2. `model_impl == "terratorch"`：直接取 `"Terratorch"`。
3. `model_impl == "auto"` **且**所有架构名都不在 vLLM 表里 **且**
   `convert_type == "none"`：试 transformers 后端。
4. 遍历 `architectures`，逐个归一化后查表——唯一真正加载 vLLM 实现的路径。
5. 再试一次 transformers 后端（这次不要求 `convert_type == "none"`），最后
   `_raise_for_unsupported`。

第 3 与第 5 步的差别是刻意的：带 convert 的模型必须走 vLLM 适配器，不能悄悄退回
transformers。命中后还要经 `convert_model_cls` 包装
（`vllm/model_executor/model_loader/utils.py:332-348`）；返回值第二个元素是"实际用到
的架构名"，日志里 `Resolved architecture: xxx` 就来自它（`vllm/config/model.py:787`）。

### 3.2 构造约定与 `prefix`

`initialize_model` 是唯一构造入口，它先反射检查签名：

`vllm/model_executor/model_loader/utils.py:105-113`

```python
    signatures = inspect.signature(model_class.__init__)
    all_params = [param.name for param in signatures.parameters.values()]
    if "vllm_config" in all_params and "prefix" in all_params:
        # new-style model class
        with set_current_vllm_config(vllm_config, check_compile=True, prefix=prefix):
            model = model_class(vllm_config=vllm_config, prefix=prefix)
            record_metadata_for_reloading(model)
            return model
```

`set_current_vllm_config(...)` 把 `VllmConfig` 塞进 contextvar，构造函数内部任何
地方都能 `get_current_vllm_config()` 取到全局配置——`FusedMoEFactory` 就靠它拿
`kernel_config.moe_backend`（`vllm/model_executor/layers/fused_moe/layer.py:272`）。
`check_compile=True` 是"构造期禁止触发编译"的保护。

`prefix` 一般等于"该模块在 checkpoint 里的 `state_dict` 名字"
（`docs/design/arch_overview.md:333-339`），被三处消费：**子模块命名**（逐层拼成
`model.layers.0.self_attn.qkv_proj`）、**量化分派**（`ignored_layers` 与
`expert_substitution.targets` 都按它匹配）、**子模型区分**（多模态用
`"vision"`/`"language"`；`LlamaForCausalLM` 用 `maybe_prefix(prefix, "model")` 隔开
内层模型与 `lm_head`）。`maybe_prefix`（同目录 `utils.py:1164`）只有一行：处理
"prefix 为空时不产生前导点"。

### 3.3 线性层内部：切分尺寸，然后交给量化方法建权重

Llama 的 MLP 是最常见的组合：`gate_up_proj` 用 `MergedColumnParallelLinear`
（`output_sizes=[intermediate_size] * 2`），`down_proj` 用 `RowParallelLinear`
（`vllm/model_executor/models/llama.py:86-103`）。前者把 gate 与 up 拼成一个
`[2I, H]` 权重，SwiGLU 的 `act(gate) * up` 由紧随其后的 `SiluAndMul` 在这块拼好的
输出上完成——**前 I 列是 gate、后 I 列是 up**：`SiluAndMul` 的定义就是
`silu(x[..., :d]) * x[..., d:]`（`vllm/model_executor/layers/activation.py:116-124`），
这也是 `orig_to_new_stacked` 把 `gate_proj` 映成 `shard_id=0`、`up_proj` 映成 `1`
的原因，两段必须等宽（SwiGLU 要逐元素相乘）。attention 侧是 `QKVParallelLinear` +
`RowParallelLinear`（同文件 169-186）。而 `LinearBase.__init__` 只做一件事：决定
`quant_method` 是谁。

`vllm/model_executor/layers/linear.py:300-307`

```python
        self.quant_method: QuantizeMethodBase
        if quant_config is None:
            self.quant_method = UnquantizedLinearMethod()
        elif quant_method := resolve_quant_method(quant_config, self, prefix=prefix):
            self.quant_method = quant_method
        else:
            raise ValueError("All linear layers should support quant method.")
```

`resolve_quant_method` 负责"checkpoint 方法 + online 量化配置"的组合
（`vllm/model_executor/layers/quantization/base_config.py:311-436`）：无 online 配置
时直接返回 `quant_config.get_quant_method(layer, prefix)`。本章只用结论：没有
online 量化时，一层用什么方法完全由 `QuantizationConfig.get_quant_method` 按 layer
类型与 prefix 决定。

子类在 `super().__init__()` 之后自己算切分尺寸（列并行把输出维按 `tp_size` 除，
`vllm/model_executor/layers/linear.py:501-514`），再把尺寸交给量化方法建参数：

`vllm/model_executor/layers/linear.py:547-555`

```python
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=weight_loader,
        )
```

`weight_loader` 的选择也在这里：`quant_method.__class__.__name__` 若在
`WEIGHT_LOADER_V2_SUPPORTED` 里就用 typed 的 `weight_loader_v2`，否则用老的
`weight_loader`（同文件 525-540）；两者语义相同——把 checkpoint 的完整张量裁出本
rank 那一片（同文件 600-617）。

列并行的 `forward` 里只有 GEMM 与可选的 all-gather，没有 all-reduce：

`vllm/model_executor/layers/linear.py:634-639`

```python
        apply = partial(self.quant_method.apply, self, bias=bias)
        output_parallel = apply_flattened(apply, input_)

        if self.gather_output and self.tp_size > 1:
            # All-gather across the partitions.
            output = tensor_model_parallel_all_gather(output_parallel)
```

行并行正相反：输入切分、权重按输入维切、输出 all-reduce：

`vllm/model_executor/layers/linear.py:1881-1888`

```python
        # Only fuse bias add into GEMM for rank 0 (this ensures that
        # bias will not get added more than once in TP>1 case)
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        apply = partial(self.quant_method.apply, self, bias=bias_)
        output_parallel = apply_flattened(apply, input_parallel)

        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output_parallel)
```

那一步 all-reduce 在做什么：每个 rank 只算出了**一部分和**（rank0 拿 `x` 的前一半列
乘 `W` 的前一半行，rank1 拿后一半，两个部分和形状相同，都是 `[B, N]`，`B` 是这一步的
token 数），all-reduce 把它们**逐元素相加**，于是每张卡都拿到完整结果。通信量约为输出
字节的 `2×(TP−1)/TP`（ring 实现里每卡发、收各 `(TP−1)/TP` 份），TP=2 时正好等于输出
大小（§2.2 那组数字下是 `B×4096×2B`）。代价是一次跨卡同步、延迟 µs 级且随 TP 增大
——§4.3 论证"MoE 不能按专家循环"就靠这个成本直觉。

```text
   rank0                                   rank1
   x[:, :H/2] @ W[:H/2, :]                 x[:, H/2:] @ W[H/2:, :]
        |                                       |
   partial0 [B, N]                         partial1 [B, N]
        \                                      /
         +---- all-reduce：逐元素相加 ----------+
                          |
             y [B, N]（两张卡各持一份完整结果）
```

`bias_` 只在 rank 0 上非空，也是同一个理由：all-reduce 会把各卡的贡献加总，若每张卡
都加一次 bias，结果就是 `TP × bias`。`QKVParallelLinear` 的特殊之处在头数切分
（`vllm/model_executor/layers/linear.py:1148-1161`）：当
`tp_size >= total_num_kv_heads` 时 KV 头**不切分而是复制**，`weight_loader` 用
`_get_shard_offset_mapping` 让多个 rank 裁出同一片（同文件 1177-1193）；它的
`output_sizes` 存**全局宽度**（乘了 `tp_size`），父类据此除完再交给 `create_weights`。

### 3.4 量化配置：推断的四条来源 + 加载时的三个校验

`VllmConfig.quant_config`（`vllm/config/vllm.py:500`）是全局唯一一份：

`vllm/config/vllm.py:988-999`

```python
    @staticmethod
    def _get_quantization_config(
        model_config: ModelConfig, load_config: LoadConfig
    ) -> QuantizationConfig | None:
        """Get the quantization config."""
        if model_config.quantization is not None:
            from vllm.model_executor.model_loader.weight_utils import get_quant_config

            quant_config = get_quant_config(model_config, load_config)
            capability_tuple = current_platform.get_device_capability()

            if capability_tuple is not None:
                # …
```

这个函数做三件事：拿配置、验平台（算力 + 激活 dtype，同文件 1000-1014）、允许配置自
更新（`maybe_update_config`，同文件 1015-1019）。`model_config.quantization`
（`vllm/config/model.py:286`）来自 `--quantization`；没指定时由 `get_quant_config`
按四条来源依次推断：`hf_config.quantization_config` → `text_config.quantization_config`
→ compressed-tensors 的 `compression_config` → `hf_overrides` 里的
`quantization_config_file`（`vllm/model_executor/model_loader/weight_utils.py:171-300`）。

方法名到配置类是一张显式字典：名字先写成 `QuantizationMethods` 这个 `Literal`
（40 余个，含 online 简写），再 `QUANTIZATION_METHODS = list(get_args(...))` 变成
运行期列表（`vllm/model_executor/layers/quantization/__init__.py:15-55`）；
`get_quantization_config(name)` 先用它做白名单校验，再查 `method_to_config`（同文件
113-216）。`"awq"`/`"awq_marlin"`/`"auto_awq"` 指向同一个 `AutoAWQConfig`——**方法名
不等于 kernel**；外挂方法用 `@register_quantization_config("my_quant")` 注册。

按 layer 类型分派的样板：

`vllm/model_executor/layers/quantization/fp8.py:179-190`

```python
    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                # …
            ):
                return UnquantizedLinearMethod()
            return Fp8LinearMethod(self)
```

后续分支：`RoutedExperts` → `Fp8MoEMethod`，`Attention` → `Fp8KVCacheMethod`
（同文件 197-218）。attention 那个不改权重，只为 KV cache 提供 `k_scale`/`v_scale`。
`packed_modules_mapping` 让 `q_proj` 被跳过时 `qkv_proj` 整块也跳过。

### 3.5 两个钩子：`create_weights` 与 `apply`

`LinearMethodBase` 只有两个抽象方法，这是整个量化体系的插槽：

`vllm/model_executor/layers/linear.py:127-166`

```python
class LinearMethodBase(QuantizeMethodBase):
    """Base class for different (maybe quantized) linear methods."""

    @abstractmethod
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        # …
    ):
        # …
    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # …
```

注意 `create_weights` 的实参**同时有 per-partition 和 total**：前者切分后、后者切分
前——FP8 block-wise 要判断"权重块边界是否落在切分点上"。非量化版只注册一个参数，形状
`[sum(output_partition_sizes), input_size_per_partition]`，`input_dim=1`/`output_dim=0`
告诉 loader 切哪一维（`vllm/model_executor/layers/linear.py:181-205`）。

`vllm/model_executor/layers/quantization/fp8.py:300-341`

```python
        weight = create_fp8_weight_parameter(
            output_size_per_partition, input_size_per_partition, weight_loader
        )
        layer.register_parameter("weight", weight)

        # WEIGHT SCALE
        if not self.block_quant:
            # …
        else:
            scale = create_fp8_scale_parameter(
                BlockQuantScaleParameter,
                output_partition_sizes,
                input_size_per_partition,
                self.weight_block_size,
                weight_loader,
                scale_dtype=(torch.float8_e8m0fnu if self.is_scale_e8m0 else None),
            )
            # The weight_scale_inv name is intentional for deepseekv3
            layer.register_parameter("weight_scale_inv", scale)
```

差异一目了然：per-tensor/per-channel 只有一个 `weight_scale`，block-wise（DeepSeek 系）
每 `[128,128]` 块一个、参数名故意叫 `weight_scale_inv` 以匹配 checkpoint；**scale 也是
parameter**，同样要吃 TP 切分。INT4 系还多一个 zero-point：GPTQ 会
`register_parameter("qzeros", ...)`，与 `scales` 按同样的 group 布局建
（`vllm/model_executor/layers/quantization/auto_gptq.py:437-459`），MoE 侧对应
`w1_zp`/`w2_zp`（`vllm/model_executor/layers/fused_moe/modular_kernel.py:898-903`）。

`apply` 里才决定用哪个 GEMM：正常路径只有末尾的
`return self.fp8_linear.apply_weights(layer, x, bias)`（同文件 424-467）；kernel 选择
全部发生在构造期的 `init_fp8_linear_kernel(...)`（同文件 352-361），**运行时不再选
kernel**，这是能进 CUDA Graph 的前提。

### 3.6 MoE 的三件套

先给一个容易踩的事实：**这个 commit 里没有 `FusedMoE` 类**。grep 全仓库只有
`FusedMoEFactory`、`FusedMoEConfig` 等，`__all__` 里也没有 `FusedMoE`
（`vllm/model_executor/layers/fused_moe/__init__.py:65-95`）——历史上的 `FusedMoE`
层已拆成工厂 + 运行器。工厂的 docstring（`vllm/model_executor/layers/fused_moe/layer.py:155-161`）
写的正是这三件套，外加一句"专家权重是打包的 gate_up_proj/w13 加行并行的 down_proj/w2"。

| 组件 | 职责 | 关键成员 |
|---|---|---|
| `FusedMoERouter` | 由 router logits 算 top-k 专家号与权重 | `select_experts()`（`vllm/model_executor/layers/fused_moe/router/fused_moe_router.py:72`） |
| `RoutedExperts` | 持专家权重、跑专家 GEMM | `w13_weight`/`w2_weight`、`weight_loader`、`forward_modular` |
| `MoERunner` | 编排 gate → route → experts → shared expert → all-reduce | `forward()`（`vllm/model_executor/layers/fused_moe/runner/moe_runner.py:743`） |

专家权重的形状直接暴露切分点：

`vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py:86-117`

```python
        # Fused gate_up_proj (column parallel)
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_up_dim,
                hidden_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
```

`w2_weight` 同构造，形状 `[num_experts, hidden_size, intermediate_size_per_partition]`。
三维是 `[本 rank 专家数, 输出维, 输入维]`：第一维由 `moe_config.num_local_experts` 定
（EP），中间维由 TP 切。**一个 Parameter 装下本 rank 所有专家**——它不是
`nn.ModuleList`，而是供 grouped GEMM 按专家号索引的三维张量。

同一组数字再加上 `E=64`、`top_k=8`，就能看出 TP 与 EP 各管哪一维（单层、每卡 MiB）：

| 并行配置 | `w13_weight` | 每卡 | `w2_weight` | 每卡 |
|---|---|---|---|---|
| TP=1, EP=1 | `[64, 28672, 4096]` | 14336 MiB | `[64, 4096, 14336]` | 7168 MiB |
| TP=8, EP=1 | `[64, 3584, 4096]` | 1792 MiB | `[64, 4096, 1792]` | 896 MiB |
| TP=1, EP=8 | `[8, 28672, 4096]` | 1792 MiB | `[8, 4096, 14336]` | 896 MiB |
| TP=8, EP=8 | `[8, 3584, 4096]` | 224 MiB | `[8, 4096, 1792]` | 112 MiB |

两个方向都能把第一维或中间维除小，且互不干扰：TP 除的是中间维（`2I/T`、`I/T`），
EP 除的是专家数（`E/EP`）。全层总量固定（`w13` 64×28672×4096×2B = 14 GiB，
`w2` 7 GiB），切分只决定它怎么摊到卡上。

### 3.7 MoE 的一次 forward

`MoERunner.forward`（`vllm/model_executor/layers/fused_moe/runner/moe_runner.py:743-860`）
做编排：可选 routed 输入变换、padding、调 `_forward_entry`（一个 custom op，为 CUDA
Graph 服务）、在 `_forward_impl` 里跑真计算、最后做 shared expert 加法与 all-reduce。
关键分叉在 `_apply_quant_method`：

`vllm/model_executor/layers/fused_moe/runner/moe_runner.py:681-697`

```python
        else:
            assert hidden_states_scale is None
            # Modular kernels: select experts first, then call routed_experts
            topk_weights, topk_ids = self.router.select_experts(
                hidden_states=hidden_states,
                router_logits=router_logits,
                topk_indices_dtype=self._quant_method.topk_indices_dtype,
                input_ids=input_ids,
            )

            fused_out = self.routed_experts.forward_modular(
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                # …
            )
```

上面的 `if` 分支（同文件 666-679）是 **monolithic kernel** 路径：`router_logits`
直接交给 kernel，**路由也在 kernel 内部完成**；下面这个 `else` 是 **modular** 路径：
Python 先 `select_experts` 拿到 `topk_weights`/`topk_ids`，再带着它们调 kernel。
两条路的区别就是"谁负责 top-k"。选哪条不由用户指定：工厂在 router 不支持
monolithic、或启用了 expert substitution 时置 `require_decomposed_backend=True`
强制走 modular（`vllm/model_executor/layers/fused_moe/layer.py:401-403`），其余情况
由 `--moe-backend` 选中的 kernel 自己声明 `is_monolithic()`。
`topk_indices_dtype` 由 prepare/finalize 实现决定（某些 all2all kernel 只接受
int32），所以要从下往上问。

Qwen3-MoE 的 block 是典型使用者（`vllm/model_executor/models/qwen3_moe.py:210-222`）：
它把 `gate=self.gate` 与 `shared_experts=self.shared_expert` 一起交给工厂。陷阱在于
gate 归 runner 所有时，`_forward_impl` 会用 `router_logits, _ = self.gate(...)` 覆盖
调用方传进来的值（同文件 999-1004），所以 block 里那句
`self.experts(..., router_logits=hidden_states)`（同文件 245）是占位而非 bug。

### 3.8 modular kernel 的三段

`modular_kernel.py` 开头的注释把动机写得比任何二手材料都清楚：

`vllm/model_executor/layers/fused_moe/modular_kernel.py:59-65`

```python
# The fused moe kernels are broken down into the following components:
#
# [Router] → [Quantize-Dispatch] → [Permute-Experts-Unpermute] → [Combine]
#
# Each component will be independent of (but may inform) the others except for
# [Quantize-Dispatch] and `[Combine] (see below). The components can then be
# mixed and matched with so that DP+EP can be supported easily for multiple
# MoE kernel implementations.
```

四段对应四个抽象：`FusedMoERouter`、`FusedMoEPrepareAndFinalizeModular`（量化 +
dispatch/combine）、`FusedMoEExpertsModular`（permute/GEMM/unpermute）、
`TopKWeightAndReduce`（weight 应用与归约）；它们由 `FusedMoEKernel`（同文件 1897）串
起来，`FusedMoEKernelModularImpl.apply()` 就是三段式：

`vllm/model_executor/layers/fused_moe/modular_kernel.py:1702-1758`

```python
        a1q, a1q_scale, expert_tokens_meta, topk_ids, topk_weights = self._prepare(
            hidden_states,
            topk_weights,
            topk_ids,
            # …
        )
        # …（_fused_experts 的调用、LoRA 上下文、deferred 分支略）
        return self._finalize(
            output,
            fused_out,
            hidden_states,
            # …
        )
```

1. **prepare** 做输入量化与 all2all dispatch。没有 EP 时退化成"只量化"：例如
   `MoEPrepareAndFinalizeNoDPEPModular.prepare`
   （`vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py:63-84`）返回
   `(a1q, a1q_scale, None, None, None)`，三个 `None` 表示没有跨 rank 的 token 元数据。
2. **experts** 做 permute → GEMM1 → act+mul → 量化 → GEMM2 → unpermute，可选地在
   内部应用 top-k 权重并归约。
3. **finalize** 做 combine（EP 下回收）+ 可能负责 top-k 归约：
   `experts.finalize_weight_and_reduce_impl()` 返回 `TopKWeightAndReduceNoOp` 表示
   experts 已做完（`docs/design/fused_moe_modular_kernel.md:43-53`）。

### 3.9 token 重排与 block 对齐

重排的原因：grouped GEMM 要求"同一专家的 token 连续"，而路由输出是"每个 token 各
挑了 top-k 个专家"。`moe_align_block_size` 的 docstring 给了手算例子（注意末尾的
12 是补进去的哨兵 token）：

`vllm/model_executor/layers/fused_moe/moe_align_block_size.py:112-122`

```python
    Example:
    Given topk_ids = [[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]],
    block_size = 4, and num_experts = 4:
    - We initially have 12 tokens (after repeating 'top_k' times) and 4 experts,
        with each expert needing to process 3 tokens.
    - As block_size is 4, we pad 1 token for each expert.
    - Then append padding tokens [12, 12, 12, 12] for each block.
    - After sorting by expert index, we obtain token_ids
        [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12].
```

逐步走一遍：`top_k=3`，12 个 `(token, slot)` 拉平后第 `i` 行属于第 `i // 3` 个 token。
按专家号分组，每组恰好 3 行，各补 1 行哨兵（行号 12 = 原始行数，永远无效）：

| 块 | `expert_ids[b]` | `sorted_token_ids[4b:4b+4]` | 这 4 个行号分别是谁 |
|---|---|---|---|
| 0 | 1 | `3, 6, 9, 12` | token1/2/3 各自的第 0 个选择 |
| 1 | 2 | `0, 4, 10, 12` | token0 第 0 个、token1 第 1 个、token3 第 1 个 |
| 2 | 3 | `1, 7, 11, 12` | token0 第 1 个、token2 第 1 个、token3 第 2 个 |
| 3 | 4 | `2, 5, 8, 12` | token0/1/2 各自的第 2 个选择 |

`num_tokens_post_padded = 4 块 × 4 = 16`，有效行仍是 12。`expert_ids` 之所以是
"每块一个专家"，就是为了让下面这次 GEMM 能按 block 取不同的 `B[e]`。

EP 下 `expert_ids` 里非本 rank 的专家被标 `-1`（同文件 68-72 的 note）。因此 GEMM 的
"M" 不是 token 数而是 `token 数 × top_k`
（`vllm/model_executor/layers/fused_moe/fused_moe.py:951`）——这就是"一个 kernel 算完
所有专家"的实现方式。

### 3.10 权重加载：迭代器 → 映射 → loader

三段流水：迭代器产出 `(checkpoint 名字, 张量)` → mapper 改名 → 模块树的 `load_weights`
塞进参数（必要时切分）。迭代器有多种（safetensors、pt、runai、tensorizer、
sharded_state），签名统一为 `Generator[tuple[str, torch.Tensor], None, None]`
（safetensors 版见 `vllm/model_executor/model_loader/weight_utils.py:1060-1075`），其中
`local_expert_ids` 让 EP 下非本 rank 的专家权重在**出磁盘之前**就被跳过。

映射层是 `WeightsMapper`。Llama 的 mapper 只有 5 条"打包规则"：

`vllm/model_executor/models/llama.py:348-357`

```python
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            # weight_name: (param_name, shard_id)
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        }
    )
```

`orig_to_new_stacked` 是最后执行的一类规则（`vllm/model_executor/models/utils.py:66-71`），
它不只改名还附带 `shard_id`。于是 `...self_attn.q_proj.weight` 变成
`...self_attn.qkv_proj.weight` + `shard_id="q"`，
`QKVParallelLinear.weight_loader` 就知道该填进 `qkv_proj` 的哪一段
（`vllm/model_executor/layers/linear.py:1287-1415`）。

模型侧的 `load_weights` 往往只有三行（`vllm/model_executor/models/llama.py:456-458`）：
建 `AutoWeightsLoader(self)` 然后
`loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)`。

`vllm/model_executor/models/utils.py:470-486`

```python
        modules = (self.module, *self.module.children())
        iterator = (m.quant_config for m in modules if hasattr(m, "quant_config"))
        if quant_config := next(iterator, None):
            # Apply mappings for quantization-specific checkpoint tensors.
            mapper |= quant_config.get_cache_scale_mapper()
            mapper |= quant_config.get_checkpoint_weight_mapper()
            # …
        mapper |= self.REMOVE_UNUSED_ROTARY_EMBEDS_MAPPER

        weights = mapper.apply(weights)
        weights = self._filter_skipped(weights)

        return set(self._load_module("", self.module, weights))
```

`_load_module` 是"按前缀分组递归"：把权重名按第一个 `.` 切开，与
`named_children()` / `named_parameters(recurse=False)` 对照——命中子模块就递归，命中
参数就调它的 `weight_loader`，都没命中就报错。这正是 `prefix` 必须在构造期正确的
原因：**目录树和权重名必须是同一棵树**。`BaseModelLoader.load_model` 把整个过程排成
固定顺序（`vllm/model_executor/model_loader/base_loader.py:130-183`）：
`create_model()`（切分 + 建参数）→ `load_weights()` → `empty_cache()`（清逐张量读入的
临时张量，否则峰值叠加）→ `process_weights_after_loading()`（转置/打包/量化到 kernel
布局）。最后一步"改语义"：跑完之后 `layer.weight` 与 checkpoint 张量已不能一一对应
（`vllm/model_executor/model_loader/reload/`）。

## 四、实现细节与设计取舍

### 4.1 为什么必须在 `__init__` 里切分、量化、打包

官方文档写成一段容量推算（`docs/design/arch_overview.md:320-339`）：405B 模型约
810GB 权重、16 张 H100 80GB，理想是每卡只加载 50GB；若先构造再切分，每卡要先装下
810GB 再裁，显存直接爆掉；构造期切分则每层只建自己那一片。量化同理。可拆成三条：

1. **峰值显存**：先全量后切分是 `O(全量)`，构造期切分是 `O(全量/tp)`；对单卡装
   不下的模型前者不是"慢"而是不可行。
2. **量化不可逆**：FP8/INT4 的 checkpoint 在磁盘上就是量化格式，只能直接建量化形状
   的参数（online 量化是有意设计的例外）。
3. **参数形状即契约**：`state_dict` 的键与形状由构造期决定；允许事后改形状，权重
   加载、CUDA Graph 捕获、`sleep/wake_up` 都要处理形状变化。

代价官方也承认：单测变难，每个组件都要完整 `VllmConfig`（同文档 341-349）。同一理由
也解释了 `prefix` 为何不能事后补：它在构造期被写进 `self.prefix`（量化豁免要用）与
`FusedMoEFactory` 的 `layer_name`（`expert_substitution` 靠它匹配层号，
`docs/design/expert_substitution.md:79-88`）。

**打包 q/k/v 与 gate/up** 有三个理由：一次 GEMM 而不是三次（`[3H, H] @ [H, T]` 的
算术强度高于三个 `[H, H] @ [H, T]`，decode 时 M 很小）；一次量化（per-tensor
scale 从 3 个变 1 个）；一次加载（`orig_to_new_stacked` 按 `shard_id` 拼进去）。
代价是 `weight_loader` 复杂度爆炸（`vllm/model_executor/layers/linear.py:1287-1414`
要处理"checkpoint 已经融合"与 KV 头复制），`MergedColumnParallelLinear` 还多
`padding_size` 参数给不整除的中间维补零行（同文件 783-830）。

### 4.2 量化的表格式对比（不展开 kernel）

| 方法名（`--quantization`） | 配置类 | 权重格式 | scale 粒度 | 典型来源 |
|---|---|---|---|---|
| `fp8` | `Fp8Config` | FP8 E4M3 | per-tensor 或 block `[128,128]` | llm-compressor / DeepSeek 系 |
| `awq` / `awq_marlin` / `auto_awq` | `AutoAWQConfig` | INT4，group 128 | per-group | AutoAWQ |
| `gptq` / `gptq_marlin` / `auto_gptq` | `AutoGPTQConfig` | INT4/INT8 | per-group / per-channel | GPTQModel |
| `compressed-tensors` | `CompressedTensorsConfig` | 由 `config_groups` 声明 | 由声明决定 | llm-compressor |
| `mxfp4` / `gpt_oss_mxfp4` | `Mxfp4Config` / `GptOssMxfp4Config` | MXFP4（block 32） | per-block | GPT-OSS |
| `modelopt_*` | `ModelOpt*Config` | NVFP4 / MXFP8 / INT8 | 由声明决定 | NVIDIA ModelOpt |
| `quark` / `torchao` / `inc` | 各自 Config | 多种 | 由声明决定 | AMD Quark / TorchAO / Intel |
| `online` 及简写（`fp8_per_tensor` 等） | `OnlineQuantizationConfig` | 加载时现场量化 | 由 spec 决定 | `--quantization-config` |

同一组数字下（`down_proj` 的全局权重 `[N=4096, K=14336]`），四种粒度的 scale 个数差
三个数量级：per-tensor 1 个；per-channel 4096 个；per-group(128) 4096×112 = 458,752
个；block `[128,128]` 则 32×112 = 3584 个。fp16 存时 per-group 那份自己就有 0.88 MiB
（`458752 × 2 B`），相对 112 MiB 的权重已不可忽略——这就是"scale 也要吃 TP 切分"的实际
含义。

映射见 `vllm/model_executor/layers/quantization/__init__.py:165-207`，平台矩阵见
`docs/features/quantization/README.md:89-105`。

### 4.3 为什么 MoE 要独立 kernel，而不是循环调 MLP

直觉方案是"对每个被选中的专家跑一次 `LlamaMLP.forward`"，代码最省，但三处代价
无法接受：

1. **GEMM 形状太差**。decode 时一个 batch 可能只有几十个 token，top-8 之后每个专家
   几个 token，"每专家一次 GEMM"就是几百次 M=1~4 的小 GEMM，全是 memory-bound。
   fused kernel 合成一个 grouped GEMM：M = `token 数 × top_k`
   （`vllm/model_executor/layers/fused_moe/fused_moe.py:951`）。
2. **通信次数**。dense MLP 的 `down_proj` 是 row-parallel，一次 all-reduce；按专家
   循环就变成 E 次，每次只有几个 token 参与，NCCL 延迟无法摊薄。fused 路径整层一次
   （`TopKWeightAndReduce`，`vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py`）。
3. **launch 与 Python 开销**。E=128、top_k=8 的一层上千次 launch，126 层在 decode
   时是纯开销；fused 变成常数个 launch 才能进 CUDA Graph。

### 4.4 专家并行的权重切分，以及"不丢弃 token"

EP 与 TP 是两个方向的切分：TP 下每 rank 有全部专家、但每个专家的 `w13`/`w2` 沿中间维
切（`intermediate_size_per_partition`）；EP 下每 rank 只有一部分专家、专家内部权重不切
（二者可叠加）。专家数由 `determine_expert_map` 均分，余数给最后一个 rank
（`vllm/model_executor/layers/fused_moe/expert_map_manager.py:26-60`）。

`expert_map` 是长度 `global_num_experts` 的 `int32` 张量，本 rank 没有的专家填 `-1`：
加载时跳过非本地专家、执行时让 `expert_ids` 里非本地专家的 block 被跳过；EP 下
`num_experts` 参数即 `moe_config.num_local_experts`。`FusedMoEParallelConfig` 里
`tp_size`/`ep_size`/`dp_size`/`pcp_size`/`sp_size` 并列
（`vllm/model_executor/layers/fused_moe/config.py:1067-1083`），可任意组合。

关于"容量因子 + 丢弃"：vLLM **没有**这套。全仓库搜 `capacity_factor` 只命中
`vllm/models/dots3_note/nvidia/vision.py`。推理必须保证输出与训练时的路由一致，丢
token 会改输出；容量由调度器 `max_num_batched_tokens` 控制，层内只做 padding。

## 五、边界、并发与错误路径

### 5.1 加载失败：症状与根因

| 报错 | 根因 | 代码位置 |
|---|---|---|
| `There is no module or parameter named 'xxx' in Yyy` | 权重名与模块树对不上：改了 prefix，或 mapper 少一条规则 | `vllm/model_executor/models/utils.py:447-458` |
| `Attempted to load nested weight 'a.b' into a single parameter 'a'` | mapper 产生了多余层级（如 `weight.weight`） | `vllm/model_executor/models/utils.py:325-329` |
| `Attempted to load weight ... with dtype ...`（warning） | dtype 不匹配；fp16→fp32 的精确加宽只打 debug | `vllm/model_executor/models/utils.py:331-346` |
| `Tried to load weights of size ... to a parameter of size ...` | TP 切分点与 checkpoint 形状不符 | `vllm/model_executor/layers/linear.py:415-420` |
| `Model architecture X is not supported for now` + 支持列表 | 架构名不在 441 条表里，且无 transformers 回退 | `vllm/model_executor/models/registry.py:1376-1382` |
| `was supported in vLLM until vY` / `not supported in-tree anymore` | 落在 `_PREVIOUSLY_SUPPORTED_MODELS`（61 条）或 `_OOT_SUPPORTED_MODELS`（5 条） | `vllm/model_executor/models/registry.py:1347-1370` |

第一条报错由 `_load_module` 抛出，模板就是这段 f-string：

`vllm/model_executor/models/utils.py:451-457`

```python
                msg = (
                    f"There is no module or parameter named {prefix!r} "
                    f"in {self.module._get_name()}. "
                    f"The available parameters belonging to {base_prefix} "
                    f"({module._get_name()}) are: {desc_param_keys}"
                )
```

把实际值代入后长这样（示例）：`There is no module or parameter named
'model.layers.0.mlp.gate_proj.weight' in LlamaForCausalLM. The available parameters
belonging to model.layers.0.mlp (LlamaMLP) are: {'model.layers.0.mlp.gate_up_proj.weight',
'model.layers.0.mlp.down_proj.weight'}`。要读的是**最后那个集合**：checkpoint 叫
`gate_proj`、vLLM 里已拼成 `gate_up_proj`，说明缺的是 `orig_to_new_stacked` 那条规则
（或它的 `shard_id`）。

排查时用 `VLLM_LOGGING_LEVEL=DEBUG` 打开逐条日志（由 `_load_param` 打印，同文件 354
行 `logger.debug("Loaded weight %s with shape %s", ...)`），输出形如 `Loaded weight
model.layers.0.mlp.gate_up_proj.weight with shape torch.Size([14336, 4096])`（示例）。
先看最后一条成功日志，紧跟其后就是出问题的名字；`shape` 还能顺手验 TP 切分。

### 5.2 并行度与模型结构的硬约束

这些约束在构造期就 `raise`：`ColumnParallelLinear` 要求 `output_size` 能被 `tp_size`
整除（`divide()`，`vllm/model_executor/layers/linear.py:510`）；
`MergedColumnParallelLinear` 要求**每个** `output_sizes[i]` 都能被整除（同文件 806
行）；`QKVParallelLinear` 要求 Q 头能整除、KV 头要么能整除要么 `tp_size` 能被 KV 头数
整除；MoE 要求 `tp_size <= num_experts`（`vllm/model_executor/models/qwen3_moe.py:161-165`），
EPLB 要求专家数能被 `ep_size` 整除（`vllm/model_executor/layers/fused_moe/layer.py:287-291`）。
中间维不整除时模型实现自己补零，`intermediate_pad` 就是为此存在（同文件 101）。

违反时的表现：TP=3 加载 Llama-3-8B（32 个 Q 头、`intermediate=14336`）会先在 attention
侧炸，最先命中的是模型自己的裸断言 `assert self.total_num_heads % tp_size == 0`
（`vllm/model_executor/models/llama.py:145`，没有消息、只报 `AssertionError`）；若模型没
这层保护，`QKVParallelLinear` 里 `divide(total_num_heads, tp_size)` 会给带消息的
`AssertionError: 32 is not divisible by 3`（`vllm/model_executor/layers/linear.py:1149` +
`vllm/distributed/utils.py:52-56`）。头数能除尽时，
`MergedColumnParallelLinear` 还会检查 `14336 % 3`（同文件 806）。**不能**靠补零绕过：
`padding_size`（同文件 797-806）加的是"每卡额外的补零输出行"（对齐量化块边界用），不
会让原本不整除的维变整除；补出来的行永远是 0——`_zero_output_padding` 每次加载前清零
它们，`weight_loader_numel` 只统计真实部分（同文件 821-833），对输出无贡献。

### 5.3 量化不支持的组合与静默降级

`_get_quantization_config` 拦两种情况：GPU 的 compute capability 低于
`get_min_capability()`（FP8 返回 75，`vllm/model_executor/layers/quantization/fp8.py:146-148`；
该值的含义在基类 docstring 里：70=Volta、75=Turing(7.5)、80=Ampere，
`vllm/model_executor/layers/quantization/base_config.py:154-159`），或
`model_config.dtype` 不在 `get_supported_act_dtypes()` 里（FP8 支持 bf16/fp16）；
两者都在 `VllmConfig` 构造期抛 `ValueError`。常见卡：T4=7.5、A100=8.0、L40S=8.9、
H100=9.0——V100(7.0) 连门槛都过不了，而 T4 过门槛只代表不报错，能否真跑 FP8 kernel 还
看后端（官方硬件表把 llm-compressor FP8 标在 Ada/Hopper 起，
`docs/features/quantization/README.md:89-105`）。另有一类静默降级：请求 W8A8 但激活量化
kernel 不可用时默认退回 weight-only（W8A8 跑成 W8A16），只打一次警告；设
`VLLM_STRICT_QUANT_SCHEME=1` 可禁止（`docs/features/quantization/README.md:53-63`）。

### 5.4 并发与多进程

模型构造在**每个 worker 进程各做一次**，不共享 Python 对象：注册表是进程级单例
（`--model-class-overrides` 在每个 worker 各注册一次，
`vllm/config/model.py:1258-1276` 解释了为何不信任 pickle 过去的标志位）；`_ModelInfo`
缓存跨进程共享磁盘、并发写用 `atomic_writer`；权重加载是多进程同读同一批文件，
`get_lock` 避免重复下载（`vllm/model_executor/model_loader/weight_utils.py:103-113`）。
各 rank 权重形状可以不同，但**模块树必须同构**，否则 loader 的切分偏移会错位。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/model_executor/models/registry.py` | 1747 行 | 441 条架构注册、懒加载、`resolve_model_cls`、`_ModelInfo` 缓存 |
| `vllm/model_executor/models/utils.py` | — | `WeightsMapper`、`AutoWeightsLoader`、`make_layers`、`maybe_prefix` |
| `vllm/model_executor/models/llama.py` | 582 行 | Llama：`LlamaMLP`、`LlamaAttention`、`load_weights` |
| `vllm/model_executor/models/qwen3_moe.py` | — | MoE 代表：`Qwen3MoeSparseMoeBlock` 如何调 `FusedMoEFactory` |
| `vllm/model_executor/layers/linear.py` | 1903 行 | `LinearBase` 与五种并行线性层、两套 weight loader |
| `vllm/model_executor/layers/quantization/base_config.py` | 436 行 | `QuantizeMethodBase`、`QuantizationConfig`、`resolve_quant_method` |
| `vllm/model_executor/layers/quantization/fp8.py` | 900+ 行 | FP8 的 config / linear / MoE / KV 四个方法 |
| `vllm/model_executor/layers/fused_moe/layer.py` | 511 行 | `FusedMoEFactory`：装配 router + RoutedExperts + MoERunner |
| `vllm/model_executor/layers/fused_moe/routed_experts.py` | 1545 行 | 专家参数、`weight_loader`、`load_weights`、专家映射 |
| `vllm/model_executor/layers/fused_moe/modular_kernel.py` | 2075 行 | prepare / experts / finalize 三段抽象与组合 |
| `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` | 1136 行 | `MoERunner.forward`：gate → route → experts → reduce |
| `vllm/model_executor/model_loader/weight_utils.py` | 1962 行 | 各格式迭代器、`get_quant_config`、loader 工具 |

## 常见误读

1. **"注册表里存的是模型类。"** 存的是 `(模块名, 类名)` 两个字符串
   （`vllm/model_executor/models/registry.py:1107-1113`），import 才会发生在第一次
   `load_model_cls()`。
2. **"`architectures[0]` 直接查表。"** 中间有归一化、五级回退、`convert_model_cls`
   包装；日志里 `Resolved architecture:` 才是最终答案。
3. **"`ColumnParallelLinear` 有一个 `apply` 方法。"** 没有。GEMM 由
   `self.quant_method.apply(layer, x, bias)` 完成，线性层只负责切尺寸、建参数、做通信；
   找某个量化格式的 GEMM 实现要去对应的 `LinearMethodBase` 子类。
4. **"`prefix` 只是日志里的名字。"** 它决定量化豁免（`is_layer_skipped`）与
   `expert_substitution` 的匹配；写错会加载报错或整层被静默跳过量化。
5. **"MoE 层叫 `FusedMoE`。"** 这个 commit 里没有这个类。用户侧 API 是
   `FusedMoEFactory(...)`，返回 `MoERunner`；专家权重在 `RoutedExperts` 里；GEMM
   在 `FusedMoEKernel` 里。
6. **"`MoERunner` 的 `router_logits` 参数真的被用了。"** 工厂收到 `gate=` 时 runner
   会用 `self.gate(hidden_states)` 覆盖它（见 3.7，`moe_runner.py:999-1004`）。
7. **"MoE 会丢弃超出容量的 token。"** 不会，只有 padding（3.9、4.4）。

## 自测

1. 沿用 §2.2 的假设组（`hidden=4096`、`intermediate=14336`、32 Q 头 / 8 KV 头 /
   `head=128`、bf16），把 TP 改成 **16**。给出 `qkv_proj`、`gate_up_proj`、
   `o_proj` 在本 rank 上的形状与 MiB，并说明 `o_proj` 的 all-reduce 发生在哪一步。
2. `architectures = ["Qwen2ForCausalLM"]`，用户加了 `--convert embed` 与
   `--model-impl auto`。`resolve_model_cls` 会走哪几级？为什么第 3 级被跳过？
3. `Fp8Config.get_quant_method` 对 `LinearBase`、`RoutedExperts`、`Attention`
   分别返回什么？为什么 attention 那个不建 `weight` 参数？
4. FP8 block-wise（`weight_block_size=[128,128]`）且 TP=8 时，
   `MergedColumnParallelLinear` 在什么情况下会置 `allow_fp8_block_shape_mismatch=True`？
5. EP=8、E=64、top_k=8。`w13_weight` 第一维是多少？`expert_map` 里有多少个 `-1`？
6. `AutoWeightsLoader.load_weights` 为什么要把 `quant_config.get_cache_scale_mapper()`
   合并进来？

<details>
<summary>答案</summary>

1. TP=16 > 8 个 KV 头，所以走复制分支：Q 头每 rank `32/16 = 2` 个，KV 头
   `num_kv_heads=1`（整份，`num_kv_head_replicas = 16/8 = 2`）。`qkv_proj` 输出维
   `2*128 + 128 + 128 = 512`，形状 `[512, 4096]`（4 MiB）；`gate_up_proj`
   `[2*14336/16, 4096] = [1792, 4096]`（14 MiB）；`o_proj` `[4096, 32*128/16] =
   [4096, 256]`（2 MiB）。`o_proj` 的归约点是 `forward` 里的
   `tensor_model_parallel_all_reduce(output_parallel)`
   （`vllm/model_executor/layers/linear.py:1887-1888`）。注意 KV 部分**不是** 1024/16 而是
   整份 256——用 `[Hq/T + 2Hkv/T, H]` 会算错。
2. 第 1 级要求 `model_impl == "transformers"`、第 2 级要求 `terratorch`，都不满足；
   第 3 级额外要求 `convert_type == "none"`，而 `--convert embed` 使其为 `"embed"`，
   所以跳过；第 4 级归一化后查表，表里没有则落第 5 级 transformers 回退。带 convert 的
   模型被刻意禁止退回 transformers（`as_embedding_model` 只包 vLLM 的类）。
3. 分别是 `Fp8LinearMethod`、`Fp8MoEMethod`、`Fp8KVCacheMethod`
   （`vllm/model_executor/layers/quantization/fp8.py:179-218`）。KV cache 那个不改权重，
   只提供 `k_scale`/`v_scale` 供 attention 写 KV 时量化，所以不建 `weight`。
4. 当某段 `output_partition_sizes[i]`（某逻辑权重宽度除以 TP）不是 `block_n=128` 的
   整数倍时，块边界落不到切分点、块 scale 无法按 rank 对齐；开关让这种层跳过 FP8
   block shape 校验并把权重 padding 到块对齐
   （`vllm/model_executor/layers/linear.py:573-598`）。
5. `64/8 = 8` 个本地专家，`w13_weight` 第一维是 8；`expert_map` 长度 64，本 rank 占
   8 个，其余 56 个是 `-1`。
6. 部分量化 checkpoint 把 KV cache scale 存在注意力投影旁边，名字形如
   `.k_proj.output_scale`，而模块树里它挂在 `attn.k_scale`；不合并 mapper 就会命中
   "no module or parameter named" 报错
   （`vllm/model_executor/layers/quantization/fp8.py:221-233`）。

</details>

## 延伸阅读

- `docs/design/arch_overview.md:253-350`：三条设计原则，重点是 "Uniformity"（签名
  为何必须统一）与 "Sharding and Quantization at Initialization"；
  `docs/design/huggingface_integration.md` 则是 31 行的端到端对照。
- `docs/design/fused_moe_modular_kernel.md` 与 `docs/design/moe_kernel_features.md`：
  三段式 MoE 的组件划分与契约、all2all 后端表、experts kernel 与 "family" 兼容
  矩阵——选 kernel 时查后者。
- `docs/design/expert_substitution.md`：MoNE 用常量向量替换冗余专家，也解释了
  `FusedMoEFactory` 为何按 prefix 里的层号匹配配置。
- `docs/features/quantization/README.md`：方法列表、硬件矩阵、激活量化回退与
  `VLLM_STRICT_QUANT_SCHEME`、外挂量化方法的示例代码。
- 上一站：[第 14 章 torch.compile 与 CUDA Graph](../14-compile-cudagraph/README.md)；
  下一站：[第 16 章 投机解码](../16-speculative-decoding/README.md)——那里会看到本章
  的模型类被第二次实例化（draft 模型），以及 `prefix` 如何区分两个模型。
