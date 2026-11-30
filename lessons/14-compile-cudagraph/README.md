# 第 14 章：torch.compile 与 CUDA Graph

[第 13 章](../13-attention-backends/README.md) 花了很大篇幅解释"attention 为什么不进编译图"。这一章回答反面：**进了图的那部分是什么，怎么进去的，运行时又怎么被分派到三条不同的执行路径上**。

先把最容易混淆的一点说清：vLLM 的 compile 不是"给 `torch.compile` 加几个参数"。它是一套自建的编译管线 —— 用 Dynamo 抽一张整图，自己按算子清单把图切成若干段，逐段交给 Inductor，再给每段套上 CUDA Graph 包装，最后在每步 `execute_model` 里按批的形状决定走图还是走 eager。官方文档在 `docs/design/debug_vllm_compile.md` 里有一句很准确的话："vLLM-compile is NOT torch.compile, it is a custom compiler built using internal PyTorch Compile APIs." 这一章就按这句话展开。

读这一章的现实收益是：**启动慢、编译报错、CUDA Graph 捕获失败、图重放后结果不对** —— 这四类问题占了 vLLM 部署问题的一多半，而它们全部落在这条管线的某一段上。知道每个闸门在哪，才能用最小的代价把出问题的那一段关掉（`docs/design/debug_vllm_compile.md` 给的正是一张"关哪个闸门"的对照表）。

第二件事是 CUDA Graph 与编译的**正交性**。这在 v1 里是一个刻意的重构结果：`cudagraph_mode` 决定捕获什么形状的图，`mode` 决定编译什么，两者可以任意组合 —— 你可以只编译不捕获（`--compilation-config.mode=3 --compilation-config.cudagraph_mode=NONE`，简写 `-cc.mode=3 -cc.cudagraph_mode=NONE`；`-cc` 就是 `--compilation-config` 的别名，见 `vllm/engine/arg_utils.py:1927-1929`），也可以不编译只捕获部分图。`docs/design/cuda_graphs.md` 开头就写明旧版把两者绑在一起导致"all-or-nothing experience"，本章第 5 节会看到解耦之后的结构。

第三件事是一个具体的工程约束：**CUDA Graph 要求静态形状，而推理的批大小每步都变**。vLLM 的解法不是"重新捕获"，而是"事先捕获一批尺寸，运行时把批 padding 到最近的已捕获尺寸"。这个 padding 会影响到 attention metadata、`seq_lens`、`slot_mapping` 的写法，第 13 章第 5 节已经埋了伏笔。

## 本课定位

### 你将学会

- 说清 `torch.compile` 在 vLLM 里编译了什么、没编译什么，以及 `mode` 四个取值的差别。
- 逐字段解释 `CompilationConfig` 的 `mode` / `backend` / `custom_ops` / `splitting_ops` / `cudagraph_mode` / 捕获尺寸族，并指出哪些有默认值、默认值从哪来。
- 复述 `-O0` 到 `-O3` 各启用什么，并说明"用户显式设置优先于优化等级"是怎么实现的。
- 走一遍 `support_torch_compile` → Dynamo → `VllmBackend` → Inductor → `PiecewiseBackend` 的完整管线。
- 解释 `splitting_ops` 如何把图切成段、切点两侧分别编译、运行时按 `num_tokens` 分派。
- 说清 `CUDAGraphMode` 的五个成员里那两个"元组值"是什么意思，以及 `FULL` 与 `PIECEWISE` 包装器如何嵌套共存。
- 复现 CUDA Graph 的捕获流程（捕获尺寸、memory pool、输入缓冲、warmup）与 replay 时序，并解释 padding 策略。
- 用 `VLLM_LOGGING_LEVEL` / `TORCH_TRACE` / `TORCH_LOGS` / 编译缓存目录定位四类常见故障。

### 前置知识

- [第 12 章 GPU ModelRunner 与一次 forward](../12-model-runner/README.md)：`execute_model` 的主干、`InputBatch`、`forward_context`、`BatchDescriptor`。
- [第 13 章 Attention 后端与自定义算子](../13-attention-backends/README.md)：`splitting_ops` 里那些算子名、`unified_attention_with_output` 的入参形态。
- 概念层面：`torch.compile` 的基本心智模型（Dynamo 抽图 → 编译器生成 kernel → guard）、CUDA Graph 是什么（把一串 kernel launch 录制成一次重放）。

### 本章不深入

- Inductor 内部怎么选 tile、怎么生成 Triton kernel：不在本课程范围。各个 fusion pass 的匹配细节也不展开，只讲清"pass 在哪一步跑、被谁排序"。
- attention 后端能力与 metadata：第 13 章。
- 指标与压测读数：第 20 章。本章只在"怎么判断编译没白做"处提一句。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 编译等级 | `CompilationMode` | 0/1/2/3 四档，决定走哪套编译管线 | `vllm/config/compilation.py:36` |
| 分段图 | piecewise graph | 按 `splitting_ops` 切开的每段 FX 图，各自独立编译 | `PiecewiseBackend`（`vllm/compilation/piecewise_backend.py:86`） |
| 切分算子 | `splitting_ops` | 在哪些算子处把图切开（形如 `vllm::xxx`） | `CompilationConfig.splitting_ops` |
| 图模式 | `CUDAGraphMode` | 捕获什么形状的图：不捕 / 分段 / 整图 / 只 decode | `vllm/config/compilation.py:163` |
| 选图键 | `BatchExecutionDescriptor` | manager 选图的键：`cg_mode` + token 数 + 请求数 + 每请求 query 长 + LoRA/微批 | `vllm/v1/worker/gpu/cudagraph_utils.py:74` |
| 捕获键 | `BatchDescriptor` | wrapper 缓存图的键：只有 `num_tokens`、`num_reqs`、`uniform`、`num_active_loras` | `vllm/forward_context.py:30` |
| 可断图 | breakable CUDA graph | 不用 FX 切分，改为在 stream 捕获中途"断开"跑 eager | `vllm/compilation/breakable_cudagraph.py` |
| 编译缓存 | compile cache | 按 env/config/code/compiler 四类因素哈希的产物目录 | `VllmBackend.__call__`（`vllm/compilation/backends.py:1007`） |
| 编译器接口 | `CompilerInterface` | `compile` / `load` / `compile_factors` 三件套 | `vllm/compilation/compiler_interface.py:43` |

## 一、动机：编译掉的到底是什么

### 1.1 三个开销

decode 一步的计算量很小，但每步要走完整个模型的 Python 路径。开销有三块：

| 开销 | 谁消除 |
|---|---|
| Python 解释与 `nn.Module.__call__` 逐层调用（每层几十 µs 量级） | `torch.compile` 把 forward 变成一段生成的 Python + 一张图 |
| 每个算子一次 kernel launch（每层 5—10 个算子） | Inductor 融合算子（RMSNorm+Quant、SiLU+Mul+Quant…） |
| 动态 shape 导致的重复分派与显存重分配 | 编译期特化 + CUDA Graph 复用静态缓冲 |

三块是**叠加**关系：`-O0`（全关）要把三块全付，`-O2`（全开）把前两块消掉、第三块靠静态缓冲摊薄。具体能拿回多少取决于模型大小与 batch —— 模型越小、batch 越小时 Python 与 launch 的占比越高，收益越明显；本课程不在这里给倍数，读数方法见 [第 20 章](../20-performance-observability/README.md)。这也是为什么 vLLM 从 v1 起把 `torch.compile` 设为默认开启，而不是可选加速项。

### 1.2 编译什么、不编译什么

| 部分 | 是否进图 | 原因 |
|---|---|---|
| 模型 forward（embedding → 每层 linear/norm/rope → 最终 hidden states） | **是** | 形状随 token 数变化，其余全静态 |
| attention 计算 | **否** | 见第 13 章 4.6；被包成不透明 custom op 当作切点 |
| KV cache 写入 | **否**（默认） | `unified_kv_cache_update` 默认也在 `splitting_ops` 里 |
| 采样 / logits 处理 | 否 | 在 model runner 里、图之后执行 |

`docs/design/torch_compile.md` 里还有一句常被忽略的话：图里**没有 lm head 与采样**，输出是最终 hidden states。所以"编译一张图"覆盖的是"每 token 的稠密计算"，不含"决定下一个 token"的部分。

### 1.3 一个容易被误解的前提

vLLM 要求模型的 forward 能被 Dynamo **一次性抽成整图**（fullgraph），且**只对 batch 维动态**。这带来两条硬约束：`forward` 里不能出现依赖张量值的 Python 分支（`if x.sum() > 0`），否则 Dynamo 报 graph break；可选参数不能时有时无 —— `support_torch_compile` 的 docstring 明写 `NOTE: if an argument is None, it should always be passed as None during the lifetime of the model, otherwise, it cannot be captured as a single computation graph.` 这两条限制解释了模型代码里很多看着别扭的写法（把可选输入塞进一个 dict、用恒定标志位代替 `None` 判断）。

## 二、`CompilationConfig`：四组旋钮

`CompilationConfig` 是 `VllmConfig` 的子配置，字段按用途分四组：顶层编译控制、CUDA Graph、Inductor 特化、pass 配置。本节只讲最常被问到的几个。

### 2.1 `mode`：走哪套编译管线

`vllm/config/compilation.py:36-50`

```python
class CompilationMode(enum.IntEnum):
    """The compilation approach used for torch.compile-based compilation of the
    model."""

    NONE = 0
    """No torch.compile compilation is applied, model runs in fully eager pytorch mode.
    The model runs as-is."""
    STOCK_TORCH_COMPILE = 1
    """The standard `torch.compile` compilation pipeline."""
    DYNAMO_TRACE_ONCE = 2
    """Single Dynamo trace through the model, avoiding recompilation."""
    VLLM_COMPILE = 3
    """Custom vLLM Inductor-based backend with caching, piecewise compilation,
    shape specialization, and custom passes."""
```

四个取值的实际差别：

- `NONE`：完全 eager。但 CUDA Graph 可以独立开启，所以"不编译 + 分段图"不是有效组合（分段图需要分段编译）。
- `STOCK_TORCH_COMPILE`：用 PyTorch 原版管线，vLLM 不切图、不加 pass、不做 AOT 缓存。它的用途是**定位"问题在 vLLM 的定制还是在 torch.compile 本身"**。
- `DYNAMO_TRACE_ONCE`：只抽一次图、去掉守卫，不重复编译。适合形状确实会变的场景。
- `VLLM_COMPILE`：v1 的默认值。本章 3—5 节讲的都是它。

### 2.2 `splitting_ops`：在哪儿切

`splitting_ops` 的语义随 `use_inductor_graph_partition` 变化（字段 docstring 写得很清楚）：默认 `False` 时它是 **Dynamo/FX 层的切分点**，图在送进 Inductor 之前就被切开；`True` 时它是 **Inductor 的 partition 规则**，切分发生在所有 pass 与融合之后。

默认值来自 `_attention_ops`（第 13 章 4.6 引过），并在这里被定型：

`vllm/config/compilation.py:1345-1364`（节选）

```python
        if self.pass_config.fuse_attn_quant and not self.use_inductor_graph_partition:
            self.set_splitting_ops_for_attn_fusion()
        else:
            if self.splitting_ops is None:
                # NOTE: When using full cudagraph, instead of setting an empty
                # list and capture the full cudagraph inside the flattened fx
                # graph, we keep the piecewise fx graph structure but capture
                # the full cudagraph outside the fx graph. This reduces some
                # cpu overhead when the runtime batch_size is not cudagraph
                # captured. see https://github.com/vllm-project/vllm/pull/20059
                # for details. Make a copy to avoid mutating the class-level
                # list via reference.
                self.splitting_ops = list(self._attention_ops)
```

三个分支值得记。用户传 `[]` 表示不切分（等价于整图编译），此时 `cudagraph_mode` 会被降级：

`vllm/config/compilation.py:1388-1414`（节选）

```python
            elif len(self.splitting_ops) == 0:
                # …（先 warning_once："Using piecewise cudagraph with empty
                #     splitting_ops"）
                if self.cudagraph_mode == CUDAGraphMode.PIECEWISE:
                    # …（warning_once 说明"没有分段图可捕"，并提示改 FULL）
                    self.cudagraph_mode = CUDAGraphMode.NONE
                elif self.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE:
                    # …（同构的 warning_once）
                    self.cudagraph_mode = CUDAGraphMode.FULL
```

即：`PIECEWISE` → `NONE`，`FULL_AND_PIECEWISE` → `FULL`，两条都会打 `warning_once`。另一处是 `fuse_attn_quant` 触发的那条路径，函数在 `set_splitting_ops_for_attn_fusion()`（`vllm/config/compilation.py:1433-1452`），警告原文以 "fuse_attn_quant is incompatible with piecewise cudagraph when use_inductor_graph_partition is off" 开头，然后把 `splitting_ops` 置空、`cudagraph_mode` 改成 `FULL`。用户传 `None`（默认）时取 `_attention_ops`，并在 Dynamo 切分路径下追加 `vllm::unified_kv_cache_update` 与 `vllm::unified_mla_kv_cache_update` —— 理由写在注释里：`unified_kv_cache_update` 的字符串参数会让 Inductor 无法复用分段图（issue #33267）。同一段里还会因为"KV 写入被切出去"而**关掉两个融合**（`fuse_rope_kvcache`、`fuse_qk_norm_rope_kvcache`），因为它们要求 RoPE 与 KV 写入同段。

### 2.3 `cudagraph_mode`：捕获什么形状的图

`vllm/config/compilation.py:163-172`

```python
class CUDAGraphMode(enum.Enum):
    """Constants for the cudagraph mode in CompilationConfig.
    Meanwhile, the subset enum `NONE`, `PIECEWISE` and `FULL` are also
    treated as concrete runtime mode for cudagraph runtime dispatching.
    """

    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = (FULL, NONE)
    FULL_AND_PIECEWISE = (FULL, PIECEWISE)
```

后两个成员的**值是元组**，这是本章最需要理解的一个设计：一个"配置模式"其实打包了两个"运行模式"，分别服务两类批：

- `decode_mode()`（元组第一项）用于**统一 decode 批**（每请求 query 长度相同）；
- `mixed_mode()`（元组第二项）用于**其余批**（有 prefill，或每请求 query 长度不同）。

`separate_routine()` 就是 `isinstance(self.value, tuple)`。把五个配置模式摊成两列，就不会再把 `FULL_AND_PIECEWISE` 当成运行期会出现的一个值：

| 配置模式（`cudagraph_mode`） | `decode_mode()`（统一 decode 批） | `mixed_mode()`（其余批） |
|---|---|---|
| `NONE` | `NONE` | `NONE` |
| `PIECEWISE` | `PIECEWISE` | `PIECEWISE` |
| `FULL` | `FULL` | `FULL` |
| `FULL_DECODE_ONLY` | `FULL` | `NONE` |
| `FULL_AND_PIECEWISE` | `FULL` | `PIECEWISE` |

右两列才是运行模式，而 `valid_runtime_modes()` 只含 `{NONE, PIECEWISE, FULL}` 三种 —— 也就是说每个 `CUDAGraphWrapper` 的 `runtime_mode` 只可能是这三者之一，元组成员在进 forward context 之前就被拆开了。

### 2.4 捕获尺寸族

历史字段是 `cudagraph_capture_sizes`，但它在 model runner V2 下已废弃，改成两套独立的网格：

| 字段 | 单位 | 含义 |
|---|---|---|
| `prefill_cudagraph_capture_token_sizes` / `max_prefill_cudagraph_capture_tokens` | token | 有 prefill 的批、以及各请求 query 长度不一的批，走 token 键图 |
| `decode_cudagraph_capture_request_sizes` / `max_decode_cudagraph_capture_requests` | request | 统一 decode 批走"请求数 × 每请求 query 长度"的图 |

默认网格不是"1,2,4,8…"这种等比数列，而是按"越大越稀"的经验曲线生成：

`vllm/config/compilation.py:87-98`

```python
def prefill_cudagraph_capture_grid(
    max_tokens: int, dense_head: bool = False
) -> list[int]:
    """The token-count grid up to `max_tokens`: 1, 2, 4, every 8 up to 64, four
    sizes per doubling up to 1024 (every count up to 32 with `dense_head`), then
    every 256 tokens, and every 512 once 7% of the size exceeds 512: 54 sizes at
    8192."""
    grid = _walk_grid(max_tokens, lambda t: min(t, max(8, t / 4), 0.07 * max(t, 4096)))
    if dense_head:
        grid = sorted({*grid, *(t for t in range(1, 33) if t < max_tokens)})
    return grid
```

`_walk_grid` 的规则是"步长取不超过 `step(size)` 的最大 2 的幂"。所以小尺寸密、大尺寸稀 —— 因为 padding 的浪费比例随尺寸增大而下降，而捕获成本随图数量线性上升。8192 上限下是 54 个尺寸。

decode 那套网格（`decode_cudagraph_capture_grid`，`vllm/config/compilation.py:120-125`）用的是另一条曲线：**前 6 档逐档（1,2,3,4,5,6），之后步长按 `0.65·n^(2/3)` 取 2 的幂**（n≥8 步长 2、n≥16 步长 4、n≥48 步长 8、n≥128 步长 16、n≥352 步长 32），1024 个请求时是 64 档。所以 7 个请求的 decode 会 pad 到 8（不是 7、也不是 12）。

两条曲线形状不同是有原因的：decode 的批**以请求数计**，典型就是 1—8，档位粗一档就浪费 10% 以上的算力，所以必须逐档；prefill 的 token 数动辄几百上千，多算 64 个 token 只占几个百分点，密网格反而是白花的捕获时间。

### 2.5 `-O0` 到 `-O3`

优化等级不是"编译器的优化级别"，而是**一组默认值的打包**：

`vllm/config/vllm.py:305-325`（节选）

```python
OPTIMIZATION_LEVEL_00 = {
    "compilation_config": {
        "pass_config": {
            "fuse_norm_quant": False,
            "fuse_act_quant": False,
            "fuse_allreduce_rms": False,
            # …（fuse_attn_quant / fuse_act_padding / fuse_mla_dual_rms_norm /
            #     fuse_rope_kvcache / fuse_qk_norm_rope_kvcache 等全为 False）
            "fuse_rope_kvcache_cat_mla": False,
        },
        "cudagraph_mode": CUDAGraphMode.NONE,
        "use_inductor_graph_partition": False,
    },
    "kernel_config": {
        "enable_flashinfer_autotune": False,
    },
}
```

四个等级的差异可以压成一张表（值来自同一文件里的四个 dict）：

| | `cudagraph_mode` | 融合 | FlashInfer autotune |
|---|---|---|---|
| `-O0` | `NONE` | 全关 | 关 |
| `-O1` | `PIECEWISE` | `fuse_norm_quant`/`fuse_act_quant`（条件开启）、ROCm 的 `fuse_act_padding`/`fuse_mla_dual_rms_norm` | 开 |
| `-O2`（默认） | `FULL_AND_PIECEWISE` | 在 O1 基础上加 `fuse_allreduce_rms`、`fuse_rope_kvcache`、`fuse_qk_norm_rope_kvcache`、`fuse_rope_kvcache_cat_mla` | 开 |
| `-O3` | 同 O2 | 同 O2 | 开 |

几个精确的点：

- 默认是 `O2`（`VllmConfig.optimization_level: OptimizationLevel = OptimizationLevel.O2`）。
- `"fuse_norm_quant": enable_norm_fusion` 这类不是布尔值而是**函数**，在被应用时以 `VllmConfig` 为参数求值 —— 例如 `enable_norm_fusion` 检查是否用了 `rms_norm`/`quant_fp8` 的 custom op，`enable_allreduce_rms_fusion` 检查 TP>1、Hopper/Blackwell、有 flashinfer、且没开批不变模式。
- `fuse_attn_quant` 在 O2/O3 里写成 `IS_QUANTIZED`，而 `IS_QUANTIZED = False` 是一个**常量**，旁边注释指向 issue #25689 说明该优化当前在所有情况下都关。所以 `docs/design/fusions.md` 把它标为 "Off by default"，这与代码一致。
- 用户显式设置优先：`_apply_optimization_level_defaults` 只对 **值为 `None`** 的字段写默认值（`if getattr(config_obj, key) is None`）。所以 `-O2 -cc.pass_config.fuse_allreduce_rms=False` 是有效的关掉方式。

## 三、编译管线

### 3.1 装饰器：把 forward 换成编译入口

模型类上一行 `@support_torch_compile`，效果是把类的 `__call__` 替换掉（图 14-1）：

```text
模型 forward  →  support_torch_compile 生成的 __call__  →  torch.compile(forward, backend=VllmBackend)
```

`support_torch_compile` 会从 `forward` 的类型标注**推断**哪些参数的第 0 维是动态的（`torch.Tensor` / `Optional[torch.Tensor]` / `IntermediateTensors`），推断不到就报错要求显式传 `dynamic_arg_dims`。然后进入运行时入口：

`vllm/compilation/decorators.py:525-537`

```python
    def __call__(self: type[_T], *args: Any, **kwargs: Any) -> Any:
        # torch.compiler.is_compiling() means we are inside the compilation
        # e.g. TPU has the compilation logic in model runner, so we don't
        # need to compile the model inside.
        if self.do_not_compile or torch.compiler.is_compiling():
            return self.forward(*args, **kwargs)

        # If skip_compiled is set, bypass compiled model call. This is used e.g. for
        # enc-dec models where tensor shapes/types vary across invocations, preventing
        # the capture of a single computational graph.
        if is_forward_context_available() and get_forward_context().skip_compiled:
            return self.forward(*args, **kwargs)
```

三条提前返回构成"不编译"的三个理由：模型被标记为不该编译（`do_not_compile`）、当前已在编译流程里、或 forward context 要求跳过（encoder-decoder 模型这类形状会变的场景）。

第一次调用时它会：标记动态维、注册 `traced_files`（Dynamo 内联过的每个文件都记下来，用于缓存失效）、尝试从磁盘加载 AOT 产物，全部失败后才真正触发 `torch.compile`。

这里有两个启动流程的黑话要落地。**profiling run** 是 worker 启动时用 dummy 请求跑几步的那一次运行 —— 它同时干两件事：量显存以决定 KV 块数（[第 9 章](../09-kv-cache/README.md)、[第 11 章](../11-executor-worker/README.md)），以及触发编译与图捕获（本章）。**AOT 产物**是"ahead-of-time"编译好的整模型工件：上一次启动把编译结果序列化到 `torch_compile_cache/torch_aot_compile/<hash>/model`，这一次直接反序列化，跳过 Dynamo 与 Inductor。

顺序是：profiling run 里先编译（因为要跑 forward 才能量显存），捕获在其后（5.3 节）。**所以这个时机不是第一个用户请求** —— vLLM 保证 serve 之前编译全部完成，否则第一个请求会有秒级尖刺。

### 3.2 `CompilerInterface`：编译器插槽

`vllm/compilation/compiler_interface.py:43-116` 定义了编译器必须提供的三件事：

| 方法 | 职责 |
|---|---|
| `compile_factors(vllm_config) -> CompileFactors` | 返回**编译器特有**的缓存键因素（PyTorch/Inductor 版本、config 等） |
| `compile(graph, example_inputs, compiler_config, compile_range, key) -> (fn, handle)` | 编译一张（已切分的）图；`compile_range` 指定这张图服务哪段 token 数；返回可调用对象与可缓存句柄 |
| `load(handle, graph, example_inputs, graph_index, compile_range) -> fn` | 从句柄恢复编译产物 |

文件里有三个实现：`InductorAdaptor`（默认）、`EagerAdaptor`（`backend="eager"` 时用，`compile` 直接返回 FX 图、不支持缓存）与 `InductorStandaloneAdaptor`（`VLLM_USE_STANDALONE_COMPILE` 开关）。`compile_range` 这个参数是理解"为什么同一张图要编译多次"的关键：vLLM 会为符号形状编译一份，再为 `compile_sizes` 里的每个具体尺寸各编译一份（具体尺寸能做 autotune 与完全静态的 kernel）。

同一文件里还有一段解释得很清楚的"为什么需要假 shape 环境"：

`vllm/compilation/compiler_interface.py:133-158`

```python
class AlwaysHitShapeEnv:
    """Why do we need this class:

    For normal `torch.compile` usage, every compilation will have
    one Dynamo bytecode compilation and one Inductor compilation.
    ...

    For our use case, we only run Dynamo bytecode compilation once,
    and run Inductor compilation multiple times with different shapes
    plus a general shape. The compilation for specific shapes happens
    outside of the context of the Dynamo bytecode compilation. At that
    time, we don't have shape environment to provide to Inductor, and
    it will fail the Inductor code cache lookup.

    By providing a dummy shape environment that always hits, we can
    make the Inductor code cache lookup always hit, and we can
    compile the graph for different shapes as needed.
    """
```

这段注释是整章最有信息量的一段：vLLM 把"Dynamo 抽图"与"Inductor 编译"拆成两步，前者一次、后者多次，于是需要一个**假的 shape 环境**来让 Inductor 的 code cache 每次都命中。这也解释了为什么 vLLM 敢说"我们丢弃 torch.compile 加的 guard" —— 守卫由 `AlwaysHitShapeEnv` 的三个桩方法（`evaluate_guards_expression` 恒返回 `True` 等）统一短路。

### 3.3 `VllmBackend.__call__`：一次编译的完整动作

`VllmBackend` 就是传给 `torch.compile` 的 `backend` 参数。它被 Dynamo 调用一次，依次做六件事（图 14-2，本章的编译期管线图）：

```text
VllmBackend.__call__(graph, example_inputs)
  1. 算缓存键：env / config / code / compiler 四类因素 → 十六进制前缀 → cache_dir
  2. configure_post_pass()：装 IR functionalization（pre-grad）与 PostGradPassManager（post-grad）
  3. split_graph(graph, splitting_ops) → submod_0, submod_1, ...
  4. PiecewiseCompileInterpreter：每个非切分 submod 造 PiecewiseBackend、编译全部 compile_range
  5. save_to_file() 写缓存；6. 写 computation_graph.py、codegen 生成执行函数
```

缓存键的四类因素在代码里很清楚：

`vllm/compilation/backends.py:1014-1040`（节选）

```python
        (
            env_hash,
            config_hash,
            env_factors,
            config_factors,
        ) = compute_env_and_config_hashes(vllm_config)
        compiler_factors = self.compiler_manager.compile_factors(vllm_config)
        compiler_hash = hash_factors(compiler_factors)
        traced_files = self.compilation_config.traced_files
        logger.debug(
            "Traced files (to be considered for compilation cache):\n%s",
            lazy(lambda: "\n".join(sorted(map(str, traced_files)))),
        )
        code_factors = get_code_factors(read_code_files(traced_files))
        code_hash = hash_factors({"files": code_factors})
        all_factors: dict[str, object] = {
            "env": env_factors,
            "config": config_factors,
            "code": {"files": code_factors},
            "compiler": compiler_factors,
        }
```

`code` 那一类就是"Dynamo 内联过的所有文件的源码哈希"。它解释了 `docs/design/torch_compile.md` 里那条实用建议：改任何被追踪的 Python 文件（包括 `vllm/` 自己的层实现）都会导致缓存失效并重新编译。缓存目录布局是 `~/.cache/vllm/torch_compile_cache/<hash10>/rank_<r>_<dp>/<prefix>/`，`CompilerManager.initialize_cache` 的 docstring 里画了布局（`backends.py:140-152`）。

### 3.4 `passes/`：图变换

pass 分两个钩子挂进 Inductor：

- **pre-grad**：`configure_post_pass` 把 `VllmIRInplaceFunctionalizationPass` 装到 `pre_grad_custom_pass`。它负责 vLLM IR 算子的原地化改写（让 `register_op(allow_inplace=True)` 的算子复用输入缓冲、少分配中间张量）。
- **post-grad**：`PostGradPassManager` 装到 `post_grad_custom_post_pass`，里面按顺序装着一批融合 pass。

顺序不是随手写的，`pass_manager.py:152-190` 的 `configure` 按依赖关系排：先 `NoOpEliminationPass`，再按 `PassConfig` 逐个追加。为什么顺序重要：多个融合会**抢同一个模式** —— `fuse_act_padding` 与 AR+RMS 都消费 `fused_add_rms_norm`，谁先匹配谁就吃掉那个子图，所以前者必须排在前面；`RMSNormReshapeFusionPass` 则必须让 AR+RMS 先匹配完再动 reshape。

`docs/design/fusions.md` 给了每个融合的收益与前提，三条必读的结论：融合默认**有开关**（`PassConfig`），默认值按 `-O` 等级设定；有些融合要求**看到整图**（`fuse_attn_quant`、`fuse_rope_kvcache` 在 Dynamo 切分路径下都不成立），因此与分段图互斥；收益与 `num_tokens` 强相关 —— `fuse_allreduce_rms` 只在小 batch 有收益，pass 内部还会按张量字节数（`PassConfig.fi_allreduce_fusion_max_size_mb`）决定是否真的融合。

### 3.5 `PiecewiseBackend`：一段图的运行时外壳

每段非切分图最终被替换成一个 `PiecewiseBackend` 实例。它持有这段图的所有编译产物，按 `compile_range` 组织成 `range_entries`：

`vllm/compilation/piecewise_backend.py:357-379`

```python
    def __call__(self, *args: Any) -> Any:
        if self.sym_shape_indices:
            runtime_shape = args[self.sym_shape_indices[0]]
            range_entry = self._find_range_for_shape(runtime_shape)
            assert range_entry is not None, (
                f"Shape: {runtime_shape} out of considered ranges: "
                f"{self.compile_ranges}"
            )
        else:
            # All inputs have static shapes; use the only compiled range_entry
            compiled_entries = [re for re in self.range_entries.values() if re.compiled]
            assert len(compiled_entries) == 1, (
                f"Expected exactly one compiled range_entry for static shape "
                f"compilation, but found {len(compiled_entries)}"
            )
            range_entry = compiled_entries[0]

        assert range_entry.compiled, (
            "All ranges should be compiled or loaded up front in "
            "PiecewiseBackend.__init__. "
            f"range_entry={range_entry.compile_range}"
        )
        return range_entry.runnable(*args)
```

三个设计点：

1. **分派键是 `args[sym_shape_indices[0]]`**，也就是那个动态维（通常是 token 数）；取它的开销是一次 Python 索引，没有 GPU 同步。
2. **所有 range 在 `__init__` 里就编译/加载完**（`compile_all_ranges()` / `load_all_ranges()`），运行期只做查表 —— 那条 `assert` 的注释就写着 "All ranges should be compiled or loaded up front"。
3. **`compile_sizes` 的具体尺寸优先于区间**：`_find_range_for_shape` 先查"精确尺寸"条目，再查包含该形状的区间。

`compile_ranges` 由 `compile_ranges_endpoints` 决定（`get_compile_ranges` 把端点两两配对成 `Range`），最后一段的上界是 `max_num_batched_tokens`；encoder 编译则把上界改成 `int32` 最大值，因为视觉输入长度不可预测。

三者关系值得一次说清，因为很容易以为它们同源：

| 名字 | 默认值 | 作用 |
|---|---|---|
| `compile_ranges_endpoints` | `None`（即一条 `[1, max_num_batched_tokens]` 区间） | Inductor 的编译区间划分 |
| `compile_sizes` | 空（`post_init_cudagraph_sizes` 把 `None` 变成 `[]`） | 要额外做**具体尺寸**特化的 token 数 |
| 捕获网格（2.4 的两套） | 由平台默认值生成 | CUDA Graph 要捕获哪些形状 |

**默认情况下 `compile_sizes` 是空的，它和捕获网格不是同一组数**。只有用户显式写 `compile_sizes=[...]`、或者写字符串 `"cudagraph_capture_sizes"` 让它展开成捕获网格时，两者才重合（展开逻辑在 `post_init_cudagraph_sizes`，`vllm/config/compilation.py:1309-1333`）。所以不会 miss：区间覆盖 `1..max_num_batched_tokens`，任何合法批都落在某个区间里；`assert range_entry is not None` 只在你手改配置把区间弄出洞时才会触发。

## 四、分段图：切点、编译、分派

### 4.1 怎么切

切分逻辑在 `split_graph`，判定谓词在 `partition_rules.py`：

`vllm/compilation/partition_rules.py:14-34`

```python
def should_split(node: torch.fx.Node, splitting_ops: list[str]) -> bool:
    """Check if a node should be split for dynamo graph partition.
    It operates on dynamo graph, so the node.target can be anything.
    We need to check and split only on OpOverload and OpOverloadPacket.
    """
    if node.op != "call_function":
        return False

    target = node.target

    # …（OpOverloadPacket 分支：按 target._qualified_op_name 匹配）
    if isinstance(target, torch._ops.OpOverload):
        # Example: "aten::add"
        packet_name = target.name()

        # Example: "aten::add.default"
        op_overload_name = f"{packet_name}.{target._overloadname}"
        return op_overload_name in splitting_ops or packet_name in splitting_ops

    return False
```

注意它接受 `aten::add`（packet 名）与 `aten::add.default`（overload 名）两种粒度；`splitting_ops` 里写的是 `vllm::unified_attention_with_output` 这种 packet 名，所以命中 packet 一级。

`split_graph` 里还有两条规则值得知道：

- **连续的切分算子留在同一段**（`if should_split(node.next, ...): subgraph_id -= 1`）。所以 attention 与紧邻的 KV 写入不会被拆成两段各自编译。
- **`getitem` 跟随它的输入**（`if node.target == operator.getitem: 赋给输入的 subgraph_id`）。这是为了不把整个 tuple 当作跨段输入，因为独立编译与 AOTAutograd 都要求输入是张量而不是元组。

切出来的图上每个子模块编号 `submod_N`，被 `torch.fx.passes.split_module.split_module` 拼接成一个"缝合图"。缝合图本身不编译，它的执行由 codegen 生成一个普通 Python 函数来代替 FX 解释器：

`vllm/compilation/codegen.py:131-152`（节选）

```python
def generate_execution_code(
    split_gm: torch.fx.GraphModule,
) -> tuple[str, list[str], list[Any]]:
    """Generate Python source code from a split_gm's stitching graph.

    Walks split_gm.graph.nodes and produces a function that calls
    submodules via a __vllm_submods__ list, avoiding FX GraphModule overhead
    and dict lookup cost.
    ...
    """
    code, submod_names, consts = generate_execution_code_with_name(
        split_gm, "execution_fn", with_submod=True
    )
    return "import torch\nimport operator\n" + code, submod_names, consts
```

这是"把 Python 开销压到底"的典型手法：连 FX 的 `GraphModule.__call__` 与按名字查子模块的 dict 开销都不放过，直接生成一个按下标调用 `__vllm_submods__[i]` 的函数。

### 4.2 切点两侧分别编译

切完之后，每段图独立走一遍 Inductor，独立得到自己的 `range_entries`。两个直接结果：**编译产物可以复用** —— `docs/design/torch_compile.md` 举的例子是 16 个 attention 切出的 17 段里只有 3 个唯一子图（首段、中间段、尾段），Inductor 缓存键相同所以只真正编译 3 次，日志里 1-th 与 15-th 图共享同一个 key 就是这个现象；**attention 段不编译** —— 切分算子本身**不进任何子图**（`submod_names_to_compile` 只收 `not item.is_splitting_graph` 的），它们留在缝合图里由生成代码直接调用，这正是"attention 在 eager 模式下跑"的机械实现。

### 4.3 对 padding 与 full graph 的影响

`splitting_ops` 与 `cudagraph_mode` 的交互有明确规则（2.2 与 2.3 已提到），汇总成一张表：

| `splitting_ops` | 可用的 `cudagraph_mode` | 说明 |
|---|---|---|
| 非空（默认） | `PIECEWISE` / `FULL_AND_PIECEWISE` / `FULL` / `NONE` | 有分段图可捕获；`FULL` 在 FX 图外层捕获整图 |
| `[]`（不切） | `FULL` / `NONE` | 分段图不存在，`PIECEWISE` 会被降级 |
| `None` + `mode != VLLM_COMPILE` | 只能是 `NONE` | 没有编译就没有分段图 |

一个反直觉的细节：即使 `cudagraph_mode` 是 `FULL`，默认仍然保留分段 FX 图结构，只是把整图捕获放在 FX 图**外面**。源码注释解释了原因（2.2 引的那段）：运行期批大小没被捕获时，分段结构能减少一些 CPU 开销。

而"full graph"这个词在本章有两层意思，必须分清：

- **Dynamo 层的 full graph**：`torch.compile(..., fullgraph=True)` 意义上的一次抽图，不允许多张子图。vLLM 靠把 attention 包成不透明算子做到这一点（第 13 章）。
- **CUDA Graph 的 full graph**：把整个模型的 forward 录成**一张** CUDA Graph（`CUDAGraphMode.FULL`）。它要求 attention 后端本身可被捕获（`AttentionCGSupport.ALWAYS` 或至少 `UNIFORM_*`）。

## 五、CUDA Graph

### 5.1 为什么要静态 shape

CUDA Graph 录制的是**具体的 kernel launch 序列与显存地址**，重放时驱动不再走 launch 逻辑而是重新提交录制好的命令。所以两条是硬性的：每个 kernel 的 grid/block 维度在录制时被固化 → **张量形状必须与录制时一致**；每个 kernel 读写的是录制时的显存地址 → **输入输出缓冲地址必须不变**。这两条就是"必须 padding 到已捕获尺寸 + 必须复用持久输入缓冲"的全部原因。vLLM 的做法是：**事先捕获一组尺寸的图，运行时把批 padding 到最近的已捕获尺寸，并把输入拷进持久缓冲**。换句话说，**运行期不会捕获任何新形状** —— 所有 descriptor 在启动期就定死了，运行期只做"查表 + replay"或"查不到就走 eager"。

### 5.2 两个层次：包装器与管理者

CUDA Graph 在 vLLM 里分两层：

**`CUDAGraphWrapper`（编译包一层）** —— 包住一个可调用对象，按 forward context 里的运行模式决定捕获/重放/直调：

`vllm/compilation/cuda_graph.py:240-255`

```python
        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode

        if (
            cudagraph_runtime_mode == CUDAGraphMode.NONE
            or cudagraph_runtime_mode != self.runtime_mode
        ):
            # CUDAGraphMode.NONE could mean the profile run, a warmup run, or
            # running without cudagraphs.
            # We do not trigger capture/replay if the runtime mode is not
            # matches. This enables properly dispatching to the correct
            # CUDAGraphWrapper when nesting multiple instances with different
            # runtime modes.
            return self.runnable(*args, **kwargs)
```

关键是"**盲目相信 forward context**"：wrapper 自己不判断该用什么模式，只看 `cudagraph_runtime_mode` 是否等于自己的 `runtime_mode`。这样同一个类既能做 FULL 又能做 PIECEWISE，嵌套也不会互相踩 —— 这正是 `docs/design/cuda_graphs.md` 里 "nested wrapper design" 的实现基础：

图 14-3 运行期三条执行路径（**全部发生在捕获完成之后**）：

```text
model_runner.execute_model
  └─ cudagraph_manager.dispatch(num_reqs, num_tokens, uniform_token_count, ...)
     ↓ 只在【已捕获集合】里找；找不到就返回 cg_mode=NONE（不会现场捕获）
       ├─ 命中 FULL 图      cg_mode = FULL
       │    run_fullgraph(desc) → graphs[desc].replay()
       │    ← 直接重放整图，不进入 Python 模型代码，因此也不经过任何 wrapper
       ├─ 命中 PIECEWISE 图 cg_mode = PIECEWISE
       │    set_forward_context(runtime_mode=PIECEWISE, batch_descriptor=…)
       │    model(**inputs)
       │      └─ 每段外的 PIECEWISE wrapper：按 batch_descriptor 查表 → replay
       │         （外层 FULL wrapper 看到 runtime_mode≠FULL → 直调）
       └─ 都没命中          cg_mode = NONE
            model(**inputs) → 所有 wrapper 直调，纯 eager
```

这张图有个最容易读错的地方，必须点明：**"首次见某个 descriptor 就捕获"只发生在捕获期，不在运行期**。运行期 `dispatch` 的候选集是启动期捕获好的那些 descriptor（`vllm/v1/worker/gpu/cudagraph_utils.py:553-593`），选不到就退化成 `NONE`；`run_fullgraph` 也只是 `graphs[desc].replay()`（`cudagraph_utils.py:599-612`），它不调用模型、不进 Python 代码，所以"PIECEWISE wrapper 看到模式不匹配就直调"只可能出现在**捕获期**（manager 用 FULL 模式驱动 forward 一遍以便录图），而不是运行期。

两个"批描述符"不要混：`BatchExecutionDescriptor` 是 **manager 的选图键**（含 `cg_mode`、`max_query_len`、`num_ubatches`），`BatchDescriptor` 是 **wrapper 缓存图的键**（只有四个字段 —— 它不需要 `cg_mode`，因为键本来就按模式分池）。两者的转换在 runner 里：

`vllm/v1/worker/gpu/model_runner.py:2183-2196`（节选）

```python
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                num_active_loras=batch_desc.num_active_loras,
            )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                # …（num_tokens_across_dp / batch_descriptor / slot_mapping 等）
            ):
```

PIECEWISE wrapper 是在切图时挂上去的：

`vllm/compilation/backends.py:652-668`

```python
    # Always assign PIECEWISE runtime mode to the
    # CUDAGraphWrapper for piecewise_backend, to distinguish
    # it from the FULL cudagraph runtime mode, no matter it
    # is wrapped on a full or piecewise fx graph.
    return static_graph_wrapper_class(
        runnable=piecewise_backend,
        vllm_config=vllm_config,
        runtime_mode=CUDAGraphMode.PIECEWISE,
        cudagraph_options=CUDAGraphOptions(
            debug_log_enable=is_first_graph,
            gc_disable=not is_first_graph,
            weak_ref_output=is_last_graph,
        ),
    )
```

三个 `CUDAGraphOptions` 都是为捕获速度与显存服务的：只有第一段图打日志；非第一段图在捕获期间禁掉 `gc.collect` 与 `empty_cache`（否则每层都跑一遍 gc，捕获会慢到不可接受）；只有最后一段图的输出用弱引用（其余段的输出还要被下一段读）。

**`CudaGraphManager`（runner 层管理者）** —— 一个 runner 一个，负责按批形状选图、捕获、重放。

### 5.3 捕获

捕获的主体是 `CudaGraphManager.capture`：先 PIECEWISE 再 FULL，逐个"批描述符"捕获。每个描述符对应一次 `(num_tokens, num_reqs, uniform_token_count, …)`：

`vllm/v1/worker/gpu/cudagraph_utils.py:74-81`

```python
@dataclass(frozen=True)
class BatchExecutionDescriptor:
    """Describes the shape of the batch and CG mode to run; this is used to make shape
    matches between the capture and runtime."""

    cg_mode: CUDAGraphMode
    num_tokens: int
    num_reqs: int | None  # None means no request padding is needed (PIECEWISE graphs)
```

这里要把"捕获"这个词的两层含义对齐，否则很容易以为运行期还能补捕获：

- **PIECEWISE 的图不是 manager 直接录的**。manager 只是用 `PIECEWISE` 模式把整个模型 forward 跑一遍，每一段外面那个 `CUDAGraphWrapper` 在这次 forward 里走它自己的"首次见该 `BatchDescriptor` → 捕获"分支。也就是说，**"首次见"只在这一遍里发生**，而且每个 descriptor 只发生一次。
- **FULL 的图是 manager 自己录的**。它用 `FULL` 模式在 `torch.cuda.graph(...)` 里跑一遍 forward；这一次 PIECEWISE wrapper 全部直调（模式不匹配），于是整模型的命令序列被录进一张图。

图 14-4 捕获与重放的时序：

```text
捕获（启动期，逐 descriptor 一次）
  create_forward_fn(desc)      → 持久输入缓冲 + dummy InputBatch + attention metadata
  _warmup_for_capture(...)     → 用 NONE 模式跑一遍：lazy init / JIT / autotune
  torch.cuda.graph(graph, pool, stream):
      forward_fn(FULL | PIECEWISE)     → 录制命令序列
  graphs[desc] = graph                → 之后这个 descriptor 永不重捕获

重放（每个调度步，dispatch 命中后）
  1. 真实输入拷进同一批持久缓冲          ← 地址必须与录制时一致
  2. padding 到 desc.num_tokens，登记 is_padding / 清 seq_lens / PAD_SLOT_ID
  3. FULL：run_fullgraph(desc) → graph.replay()
     PIECEWISE：进模型，各段 wrapper 按 batch_descriptor 查表 → replay
  4. 输出仍落在录制时那块静态缓冲上
```

`run_fullgraph` 本体极短，正好用来确认"运行期不碰模型代码"：

`vllm/v1/worker/gpu/cudagraph_utils.py:599-612`

```python
    def run_fullgraph(self, desc: BatchExecutionDescriptor):
        """Replay a captured FULL cudagraph."""
        assert desc.cg_mode == CUDAGraphMode.FULL, (
            f"Expected FULL mode, got {desc.cg_mode}"
        )
        assert desc in self.graphs, f"No cudagraph for {desc}"
        # …（同步 offloader 的 copy stream）
        get_offloader().sync_prev_onload()
        self.graphs[desc].replay()
```

两层循环的动机不同，别合并成一句：**外层按模式**（`[PIECEWISE, FULL]`）是为了图池复用 —— FULL 图不比最宽的 PIECEWISE 图更宽时，可以直接用后者已分配的那块图池显存（源码注释："FULL graphs no wider than the widest PIECEWISE graph fit in its already allocated buffers in the graph pool"）；**内层按尺寸升序**只是遍历顺序，没有性能含义。`_warmup_for_capture` 用 `NONE` 模式跑一遍则是捕获可靠的**必要条件**：捕获期间不允许任何隐式同步、内存分配或首次 kernel 加载（JIT 编译），warmup 把这些"第一次"提前做掉。`docs/design/cuda_graphs.md` 也强调："When warming up for a full CUDA Graph, it is also important to explicitly run attention during the warmup `dummy_run` call."

### 5.4 分派与 padding

运行期入口是 `CudaGraphManager.dispatch`，它按批形状找一张图，找不到就退化成 eager：

`vllm/v1/worker/gpu/cudagraph_utils.py:562-593`（节选）

```python
        effective_loras = self._resolve_effective_loras(num_active_loras)
        if self._graphs_captured and num_tokens > 0:
            candidates = self._candidates.get((num_tokens, effective_loras), [])
            if uniform_token_count is not None:
                decode_descs = self._decode_descs.get(
                    (uniform_token_count, effective_loras, num_ubatches), []
                )
                n = cdiv(num_tokens, uniform_token_count)
                if n < len(decode_descs):
                    candidates = [decode_descs[n], *candidates]
            for desc in candidates:
                if _is_compatible(
                    desc,
                    num_reqs,
                    num_tokens,
                    uniform_token_count,
                    effective_loras,
                    max_query_len,
                    num_ubatches,
                ):
                    return desc
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=effective_loras,
            num_ubatches=num_ubatches,
        )
```

"兼容"的定义在 `_is_compatible`：`desc.num_tokens >= num_tokens`、`desc.num_reqs` 为 `None` 或 `>= num_reqs`、`uniform_token_count` 相等（若图有要求）、`max_query_len` 不超上界、LoRA 数与微批数相等。**所以选图就是选"能装下这个批的最小已捕获形状"**，选定后 `prepare_inputs` 用图的大小来 padding：

`vllm/v1/worker/gpu/model_runner.py:1502-1504`

```python
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        assert num_tokens > 0
```

padding 之后有三处必须同步改：`is_padding` 标志（供 MoE 等算子跳过）、`seq_lens` 的 padding 行清零、`slot_mapping` 的 padding 项写 `PAD_SLOT_ID`。把两套网格各走一遍，这三个字段就有着落了。

**算例 A：3 个 token 的 prefill。** token 网格是 `1, 2, 4, 8, …`（没有 3），所以 `dispatch` 选中 `desc(num_tokens=4, num_reqs=None)`：

| 字段 | 真实 3 行 | padding 后第 4 行 |
|---|---|---|
| `is_padding` | `False` | `True` |
| `seq_lens` | 按请求填好 | `0` |
| `slot_mapping` | 真实槽号 | `PAD_SLOT_ID`（= `-1`，`vllm/v1/attention/backends/utils.py:55`） |
| 计算量 | 3 行 | **4 行**（多算 1 行，纯浪费） |

**算例 B：3 个请求的 uniform decode。** request 网格是 `1, 2, 3, 4, 5, 6, …`（前 6 档逐档），3 个请求正好命中 3，`desc.num_tokens == 3 == num_tokens`，**不产生 padding**，`is_padding` 全为 `False`。这就是"按档位付算力"的含义：小 batch 的 decode 落在密网格上，几乎不浪费；而 prefill 的 token 数落在稀网格上，越大的批相对浪费越小。

多算的那一行为什么不需要额外清理？因为它的 KV 根本不写：`slot_mapping` 的负值在 cache kernel 里是被显式跳过的。

`csrc/cache_kernels.cu:278-281`

```cpp
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return;
  }
```

同一个守卫在 `reshape_and_cache` 的每个变体里都有一份（`cache_kernels.cu` 里多处 `if (slot_idx < 0) return;`），所以"多算一行"只花算力，不留垃圾数据。

**捕获期与运行期如何"同形"**，靠 `prepare_inputs_to_capture`（`vllm/v1/worker/gpu/cudagraph_utils.py:903-917`）：它用 `InputBatch.make_dummy` 造一个"假批"（请求数、token 数、每请求 query 长度都由描述符指定），block table 与 slot mapping 用 dummy 值，attention metadata 照常构造（但 `for_capture` 标志不同）。代码里那句 `if full_cudagraph and max_query_len is None: max_query_len = num_tokens` 是关键：混合图的假批可能把 token 平均分给每个请求，而真实批可能是一个请求占满整批，所以混合图一律按"最长 query = 整批 token 数"造 metadata。这样捕获期 kernel 走的分支与真实运行期一致 —— 否则录下来的图在重放时会走错路径。

### 5.5 `breakable_cudagraph`：绕开 FX 切分的另一条路

分段图依赖 `splitting_ops` 精确命中 attention 算子；模型自实现的注意力（如某个自定义线性注意力层）算子名不在清单里就切不开。`breakable_cudagraph` 给出另一条路：**不做 FX 切分，改在 stream 捕获过程中"断开"**。

`vllm/compilation/breakable_cudagraph.py:10-20`

```python
"""Breakable CUDA graph capture/replay.

This is an alternative to `CUDAGraphWrapper` that replaces vLLM's
torch.compile-based FX graph splitting with runtime stream-capture
breaks.

The idea (inspired by sgl-project/sglang#19102): instead of pre-splitting
the model into many pieces at attention boundaries, a
single capture context drives the whole forward and intercepts
attention / kv-cache custom ops at the dispatcher to end the current
stream capture, run the op eagerly, and resume capture.
```

机制在 `add_eager` 里：

`vllm/compilation/breakable_cudagraph.py:204-223`（节选）

```python
    def add_eager(self, fn: Callable[[], Any]) -> Any:
        """End the current capture segment, run `fn` eagerly on the
        capture stream, record `fn` for replay, and start a new segment.

        Returns whatever `fn` returned during this (capture-time) call.
        Replay does not return values; callers should propagate any
        downstream dependencies via static output buffers.
        """
        self._end_segment()
        result = fn()
        self.segments.append(fn)
        self._num_eager_breaks += 1
        self._begin_segment()
        return result

    def replay(self) -> None:
        for r in self.segments:
            r()
```

捕获产物是一个"段列表"：每个元素要么是 `CUDAGraph.replay`（图段），要么是那个 eager 函数（eager 段）；重放就是按序执行。它与分段图的关键差别有三条：不需要 `splitting_ops` 命中任何名字，靠 `@eager_break_during_capture` 装饰器显式标记断点（第 13 章 3.6 提到的那个）；eager 段必须写进调用方提供的输出张量（docstring 里强调 "In-place output buffer required"），否则地址每步都变、后续图段读到错内存；装饰器顺序有硬要求 —— `@eager_break_during_capture` 必须在 `@maybe_transfer_kv_layer` **外层**，否则 PD 分离的 KV 等待/保存会被录进图里并在重放时挂住。

## 六、缓存与调试

### 6.1 缓存键与目录

缓存键的四类因素见 3.3，实践中有三件事要知道。**缓存可以整目录搬运** —— `docs/design/torch_compile.md` 建议把 `~/.cache/vllm/torch_compile_cache` 拷到部署机以省掉启动编译时间。**Triton 的缓存是另一个目录**（`TRITON_CACHE_DIR`），要一起搬，否则 Triton 那层仍会重编。**想看生成的代码**就把 `compile_cache_save_format` 设成 `unpacked`（默认 `binary` 是多进程安全的二进制包），`unpacked` 目录里能看到 `computation_graph.py`、`transformed_code.py` 与 Inductor 产出的 kernel 源文件。

`caching.py` 里的 `VllmSerializableFunction` 是"编译产物可序列化"的载体：它保存图、示例输入、执行代码、以及各子模块的产物句柄，从而让下一次启动可以直接反序列化而不是重编。AOT 路径还会把它写到 `VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile/<hash>/model`。

### 6.2 调试闸门

`docs/design/debug_vllm_compile.md` 给了一张"关哪个子系统"的对照表，摘其要点：

| 想关掉 | 在线 flag | 结果 |
|---|---|---|
| 全部（含 CUDA Graph） | `--enforce-eager` | 纯 eager |
| 只关 torch.compile | `-cc.mode=0` | 只剩 FULL 形态的 CUDA Graph（分段图需要分段编译） |
| 只关 CUDA Graph | `-cc.cudagraph_mode=NONE` | 编译仍在，跑 eager |
| 关掉 Inductor | `-cc.backend=eager` | Inductor 不生成 kernel，直接跑 FX 图 |
| 关掉 vLLM IR 包装 | `-cc.ir_enable_torch_wrap=False` | 便于定位 IR 相关错误 |

一条可以直接复制的例子（`-cc` 与长写法等价，二选一）：

```bash
# 只关 CUDA Graph，保留编译
vllm serve meta-llama/Llama-3.2-1B -cc.cudagraph_mode=NONE
# 等价的长写法
vllm serve meta-llama/Llama-3.2-1B \
    --compilation-config '{"cudagraph_mode": "NONE"}'
```

排障手段按"由外到内"排列：

| 手段 | 用途 |
|---|---|
| `VLLM_LOGGING_LEVEL=DEBUG` | 看到 cache 目录、切图日志、每个子图用了哪个 handle |
| `TORCH_TRACE=<dir>` + `tlparse` | 看完整编译产物：Dynamo 图、Inductor 图、生成的 kernel、`compilation_metrics` |
| `-cc.dynamic_shapes_config.type=unbacked` / `backed_size_oblivious` | 收紧动态形状假设，定位"守卫被错误丢弃" |

### 6.3 常见失败原因

| 现象 | 常见原因 | 定位手段 |
|---|---|---|
| Dynamo 抽图失败 / graph break | forward 里有依赖张量值的 Python 分支、`None` 时有时无 | 报错栈直接指到模型代码；把分支包进 custom op |
| 编译成功但结果错 | 动态形状假设被破坏（guard 被丢但实际形状受限）、自定义算子未申报 `mutates_args` | `TORCH_LOGS=+dynamic`、tlparse 的 `compilation_metrics` 看是否有形状约束 |
| CUDA Graph 捕获失败 | 捕获期出现显存分配/同步、某个后端 `AttentionCGSupport.NEVER` | `-cc.cudagraph_mode=PIECEWISE` 或 `NONE` 二分 |
| 重放后结果错 | 输入缓冲地址变了（wrapper 在 debug 模式下会断言）、padding 后 `seq_lens`/`slot_mapping` 没同步 | 用 `VLLM_LOGGING_LEVEL=DEBUG` 看 wrapper 的地址断言 |

最后一行的工具值得单独强调：`CUDAGraphWrapper` 在 debug 模式会记录捕获时的输入地址，重放时逐个比对、不一致就断言失败（`cuda_graph.py:334-341`）。这是排查"重放结果错"最有效的手段，但只在 `DEBUG` 级别生效。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/config/compilation.py` | 1733 行 | `CompilationMode`、`CUDAGraphMode`、`PassConfig`、`CompilationConfig`、捕获网格、mode 降级 |
| `vllm/compilation/backends.py` | 1268 行 | `VllmBackend`、`split_graph`、`wrap_with_cudagraph_if_needed`、缓存键与目录 |
| `vllm/compilation/breakable_cudagraph.py` | 439 行 | 可断图捕获：`eager_break_during_capture`、段列表与重放 |
| `vllm/v1/worker/gpu/cudagraph_utils.py` | 1175 行 | `CudaGraphManager`、`BatchExecutionDescriptor`、捕获与分派、显存 profiling |
| `vllm/v1/worker/gpu/model_runner.py` | — | padding、`set_forward_context`、三条执行路径的分叉 |
| `docs/design/torch_compile.md` | 285 行 | 编译管线、缓存、动态形状、分段图的官方说明 |
| `docs/design/cuda_graphs.md` | 216 行 | `CUDAGraphMode`、嵌套 wrapper、后端兼容表 |
| `docs/design/debug_vllm_compile.md` | 373 行 | 四类故障的定位手册与"关闸门"表 |

## 常见误读

**误读一："`mode=3` 就是 `torch.compile` 的最高优化档。"**
实际是：`CompilationMode` 是"走哪套管线"，不是优化强度。`3`（`VLLM_COMPILE`）意味着启用 vLLM 自建的分段编译、pass 与缓存；优化强度由 `-O` 等级与 `PassConfig` 决定。`1`（`STOCK_TORCH_COMPILE`）恰恰是**去掉 vLLM 定制**的档位，用于排障。

**误读二："`-O2` 会覆盖我传的 `pass_config`。"**
实际是：`_apply_optimization_level_defaults` 只对值为 `None` 的字段写默认值，用户显式设置优先。但要注意"显式"的判定是 `is None` —— 传 `False` 算显式，不传才算没设。

**误读三："`FULL` 和 `FULL_AND_PIECEWISE` 的区别是捕获多少层。"**
实际是：区别在**服务哪类批**。`FULL` 是单一模式（所有批都走整图，uniform decode 批复用同尺寸的非均匀图）；`FULL_AND_PIECEWISE` 是双模式（decode 走整图、其余走分段图），由 `decode_mode()` / `mixed_mode()` 拆开。

**误读四：CUDA Graph 捕获就是「把模型跑一遍录下来」。**
实际是：捕获前必须 warmup（`NONE` 模式跑一遍）把所有 lazy init、JIT 编译、autotune、显存分配清掉；捕获期间禁 `gc.collect` 与 `empty_cache`；捕获后输出常常转成弱引用以省显存。任何一处没做，捕获就会失败或重放出错。同样地，padding 也不只是"补到固定大小"——它改变 `seq_lens`、`slot_mapping`、`is_padding` 的语义，padding 行的 KV 写入必须被丢弃、`seq_lens` 必须清零（第 13 章第 5 节与本章 5.4）。

**误读五："编译缓存永远可以复用。"**
实际是：缓存键包含"被 Dynamo 追踪过的所有源文件"的哈希，改 `vllm/` 里的层实现、改模型代码、升级 torch 都会失效；`VLLM_DISABLE_COMPILE_CACHE=1` 会绕过缓存，排查"错误结果是否来自旧产物"时应先试它。

**误读六："`splitting_ops=[]` 能让编译更快。"**
实际是：它让"整图编译"成立（也才能启用需要全图的融合），但会**关掉分段图**（`cudagraph_mode` 被降级）。想同时要全图融合与 CUDA Graph，应改用 `use_inductor_graph_partition=True`（实验性）。

## 自测

**1. `-cc.mode=0 -cc.cudagraph_mode=FULL` 这个组合成立吗？为什么？**

<details>
<summary>答案</summary>

`FULL` 成立、`PIECEWISE` 不成立。`FULL` 的捕获放在 FX 图外层，不要求分段编译（`docs/design/cuda_graphs.md` 明说 "full cudagraphs are supported with and without compilation"），但它要求 attention 后端可被捕获。`PIECEWISE` 依赖分段编译（`requires_piecewise_compilation()`），而 `mode=0` 不编译，所以平台会把 `PIECEWISE` 降级成 `NONE`。
</details>

**2. 为什么同一张 Dynamo 图会被 Inductor 编译多次，而多次编译又不会重复跑 Dynamo？**

<details>
<summary>答案</summary>

因为 vLLM 要为"符号形状"编译一份通用产物，再为 `compile_sizes` 里的每个具体尺寸各编译一份（具体尺寸能做完全静态的 kernel 与 autotune）。Dynamo 只跑一次，后续 Inductor 编译发生在 Dynamo 上下文之外，所以没有 shape env 可用 —— 这就是需要 `AlwaysHitShapeEnv` 这个"永远命中的假 shape 环境"的原因（`compiler_interface.py:133-158`）。
</details>

**3. `splitting_ops` 里列出的算子，最终在运行时是"编译过的"还是"eager 的"？**

<details>
<summary>答案</summary>

eager。`split_graph` 会把它们标成 `is_splitting_graph`，而 `PiecewiseCompileInterpreter` 只编译 `not item.is_splitting_graph` 的子模块；切分算子留在缝合图里，由 codegen 生成的 `execution_fn` 直接调用。在 `PIECEWISE` 模式下，它们恰好落在两次图重放之间，所以是 eager 执行。
</details>

**4. 为什么捕获要按 `[PIECEWISE, FULL]` 的顺序，而不是反过来？**

<details>
<summary>答案</summary>

图池复用。源码注释写着 "Capture in order: PIECEWISE first, then FULL. FULL graphs no wider than the widest PIECEWISE graph fit in its already allocated buffers in the graph pool." 先捕获分段图会先占用图池显存，之后不比它宽的整图可以直接复用那块显存，省下 KV cache 的空间。
</details>

**5. `breakable_cudagraph` 相比分段图解决了什么问题？它的代价是什么？**

<details>
<summary>答案</summary>

解决"attention 算子没被 `splitting_ops` 覆盖到"的问题：它不靠算子名切图，而是在 stream 捕获过程中靠 `@eager_break_during_capture` 显式打断、跑 eager、再续捕获。代价是 eager 段必须写进调用方提供的输出张量（否则地址变化会让后续图段读到错内存）、装饰器顺序有硬要求（必须在 `@maybe_transfer_kv_layer` 外层）、并且捕获产物是"段列表"而不是单一 FX 图，因此与依赖全图的 fusion pass 更难共存。
</details>

**6. 排查"编译成功但结果错"时，你会依次看哪三样东西？**

<details>
<summary>答案</summary>

先 `VLLM_DISABLE_COMPILE_CACHE=1` 重跑，排除缓存里的旧产物；再 `TORCH_LOGS=+dynamic` 看 Dynamo 是否加了不该加的形状 guard（`[guard added]`），或用 `-cc.dynamic_shapes_config.type=unbacked` 收紧假设；最后用 `TORCH_TRACE` + `tlparse` 看 `compilation_metrics` 里的形状约束与生成的 kernel。若怀疑是自定义算子的副作用，再用 `-cc.ir_enable_torch_wrap=False` 或 `-cc.mode=1` 二分。
</details>

## 延伸阅读

- `docs/design/torch_compile.md`：编译管线与缓存的官方说明，含动态形状三种模式的取舍；`docs/design/cuda_graphs.md`：`CUDAGraphMode` 的设计动机、嵌套 wrapper、后端兼容表。
- `docs/design/optimization_levels.md`：`-O0`..`-O3` 的官方对照，与本章 2.5 的表互相印证；`docs/design/fusions.md` 则是每个融合的开关、收益与平台矩阵，读 pass 代码前先看它。
- `docs/design/debug_vllm_compile.md`：四类故障的定位手册，本章 6.2 的表是它的浓缩。
- [第 12 章 GPU ModelRunner 与一次 forward](../12-model-runner/README.md)：`execute_model` 里三条执行路径的分叉点。
- [第 13 章 Attention 后端与自定义算子](../13-attention-backends/README.md)：`splitting_ops` 里的算子与 `AttentionCGSupport`。
- [第 20 章 性能剖析、基准与可观测性](../20-performance-observability/README.md)：判断编译与图捕获到底赚回了多少。
