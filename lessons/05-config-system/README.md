# 第 5 章：配置系统：VllmConfig、EngineArgs 与 CLI

你用 `vllm serve Qwen/Qwen3-0.6B --max-model-len 8192` 起一个服务，这一行字符串在
进入第一个 attention kernel 之前，会被拆成三十个互相约束的 dataclass。本章要回答：
这些子配置各管什么、谁改谁、以及"我传的参数最后落到了哪个类的哪个字段上"。

不读本章会卡在三类地方。第一类，读第 8 章时看到 `--enable-chunked-prefill` 影响预算，
却不知道这个值在启动时已经被改写过两次。第二类，读第 14 章时看到编译缓存目录名是一串
哈希，以为是路径哈希，实际是"配置因子 + 环境变量因子"的摘要。第三类，调参时改了
`--gpu-memory-utilization` 却没效果，因为 KV cache 容量在默认模式下由实测显存决定。

与第 4 章的分工：第 4 章讲请求进来之后协议层怎么装配，本章讲进程起来之前配置怎么被
构造。与第 7 章的分工：本章只到 `VllmConfig` 被交给 `EngineCore` 为止，之后怎么建
KV cache、怎么起 worker 属于第 7 章。

## 本课定位

### 你将学会

- 分清 `VllmConfig` 的字段里哪 8 个与任何部署相关、其余 22 个什么时候才需要看。
- 判断一个 `--flag` 落在哪个子配置的哪个字段，并知道中间哪一步会改写它。
- 按"默认推断 / 降级覆盖 / 升级报错 / 跨配置派生"四种模式读出 `__post_init__`。
- 说清配置哈希的三个消费者，以及"混用哈希"具体会在哪一步出错。
- 走通 `vllm serve` 从 argparse 到 `VllmConfig` 的链路，包括 `-cc.mode=3` 的展开机制。
- 用三条 grep 命令判定任意字段的优先级，并追出 `--enable-chunked-prefill` 的完整坐标链。

### 前置知识

- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)、
  [第 4 章 OpenAI 兼容服务层](../04-openai-server/README.md)：知道 `EngineCoreRequest`
  在链路里的位置与 `vllm serve` 的进程拓扑。
- 熟悉 `dataclasses` 与 pydantic `Field(default_factory=...)`。本章不需要分布式背景；
  唯一涉及 DP 的地方（§三）已就地解释。

### 本章不深入

- `CompilationConfig` 的等级语义与分段图（[第 14 章](../14-compile-cudagraph/)）、
  进程组与 TP/PP/DP 通信（[第 11 章](../11-executor-worker/)）。
- token 预算怎么花（[第 8 章](../08-scheduler/README.md)）、`SamplingParams` 的请求级
  校验（[第 6 章](../06-input-processing/README.md)）。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 子配置 | sub-config | `VllmConfig` 里一个字段对应的配置 dataclass | `vllm/config/vllm.py:446-560` |
| 引擎参数 | engine args | CLI 解析结果的 dataclass，字段名与子配置高度重合 | `vllm/engine/arg_utils.py:465-878` |
| 默认推断 | default resolution | 用户没传（`None`）时按模型或平台能力填值 | `vllm/engine/arg_utils.py:3102-3171` |
| 互改 | cross-rewrite | 一个子配置的字段被另一个子配置改掉 | `vllm/config/vllm.py:1888-1910` |
| 编译因子 | compile factors | 影响计算图结构的字段集合，取 SHA-256 当缓存键 | `vllm/config/vllm.py:561-620` |
| 配置哈希 | config hash | `hash_factors(vllm_config.compile_factors())` 的结果 | `vllm/config/utils.py:228-231` |
| 可扩展 KV cache | extensible KV cache | 用实测显存定容量，使显存比例的语义变化 | `vllm/config/cache.py:493-499` |
| 优化等级 | optimization level | `-O0`〜`-O3`，决定编译模式与融合 pass 默认值 | `vllm/config/vllm.py:180-199` |
| 平台钩子 | platform hook | `check_and_update_config()`，对配置有最后一票 | `vllm/config/vllm.py:2186` |
| 环境变量表 | env table | `environment_variables` 字典，值一律是 `lambda` | `vllm/envs.py:632-2462` |
| 简写展开 | shorthand expansion | `-cc.mode=3` 被重写成 `-cc '{"mode": 3}'` | `vllm/utils/argparse_utils.py:456-505` |

## 一、模块总览：它在系统里的位置

配置系统负责三件事：把四种外部输入（命令行、`--config` 的 YAML、环境变量、模型的
`config.json`）收敛成一份 `VllmConfig`；在构造期做不需要 GPU 的交叉校验，让用户在
端口开放之前看到失败原因；提供进程内可全局取用的句柄，使模型层、算子层、attention
层不必各自收参数。

它不负责：运行期动态调参（LoRA 加载是白名单例外）、请求级参数（`SamplingParams`，
见 [第 6 章](../06-input-processing/README.md)）、以及 KV cache 实际容量（由第 7 章
的显存剖析决定）。

```text
  argv/yaml -> cli/main.py:36 main() -> FlexibleArgumentParser.parse_args()
            -> ServeSubcommand.subparser_init()  [argparse.Namespace]
            -> EngineArgs.from_cli_args()  arg_utils:2008  （只做字段搬家，不校验）
            -> EngineArgs.create_engine_config()  :2279
                 1 ModelConfig（读 HF config.json，解析 max_model_len）
                 2 按模型能力推断 chunked prefill / 前缀缓存
                 3 CacheConfig / ParallelConfig / ... / SchedulerConfig
                 4 VllmConfig(...)  <-- 校验在这里第一次发生
            -> VllmConfig（序列化后分发）-> API server / EngineCore / Worker
```

图里那句"只做字段搬家，不校验"的边界值得记住：`from_cli_args` 只是把
`argparse.Namespace` 的同名字段塞进 dataclass（`vllm/engine/arg_utils.py:2008-2017`），
真正的校验发生在最后一步 `VllmConfig(...)`——包括 `__post_init__` 与三个 pydantic
`model_validator`。所以"我在 CLI 上拼错了组合"的报错一定出现在引擎启动阶段，而不是
参数解析阶段。

## 二、关键数据结构：先看哪 8 个字段

字段从 451 行排到 560 行，共 36 个。开头一段：

`vllm/config/vllm.py:451-462`

```python
    # TODO: use default_factory once default constructing ModelConfig doesn't
    # try to download a model
    model_config: ModelConfig = None  # type: ignore[assignment]
    """Model configuration."""
    cache_config: CacheConfig = Field(default_factory=CacheConfig)
    """Cache configuration."""
    parallel_config: ParallelConfig = Field(default_factory=ParallelConfig)
    """Parallel configuration."""
    scheduler_config: SchedulerConfig = Field(
        default_factory=SchedulerConfig.default_factory,
    )
    """Scheduler configuration."""
```

`model_config` 没有 `default_factory`，注释说明了原因：构造 `ModelConfig` 会去下载
模型，不敢给默认值。`scheduler_config` 用 `SchedulerConfig.default_factory` 而不是
类本身，因为它的 `__post_init__` 需要 `max_model_len` 与 `is_encoder_decoder`。

**只想调超参的话，看三个就够：`model_config`、`cache_config`、`scheduler_config`。**
下表另加 5 个任何部署都会碰到的，共 8 个。

| 字段 | 子配置 | 它决定什么 | 主要读者 |
|---|---|---|---|
| `model_config` | `ModelConfig` | 模型身份、dtype、`max_model_len`、多模态能力 | 几乎所有模块 |
| `cache_config` | `CacheConfig` | block 大小、KV dtype、前缀缓存、显存比例 | KV 管理、调度器 |
| `parallel_config` | `ParallelConfig` | TP/PP/DP/DCP/EP 尺寸、all2all 与 executor 后端 | executor、worker |
| `scheduler_config` | `SchedulerConfig` | token 预算、chunked prefill、抢占策略、异步调度 | 调度器 |
| `device_config` | `DeviceConfig` | 设备类型与设备号 | worker、平台层 |
| `load_config` | `LoadConfig` | 权重格式、下载与分片策略 | model loader |
| `compilation_config` | `CompilationConfig` | 编译模式、CUDA Graph 模式、pass 开关 | 编译 |
| `observability_config` | `ObservabilityConfig` | 指标、trace、迭代级日志开关 | metrics |

另有 22 个特性开关子配置（`lora`、`speculative`、`kv_transfer`、`structured_outputs`、
`attention`、`kernel`、`mamba`、`engram`、`watermark`、`diffusion`、`ec_*`、`profiler`、
`reasoning`、`weight_transfer`、`watchdog` 等），**不用一开始读完**：它们绝大多数只在
你启用对应特性时才被填值，且各自在后面的章节展开（LoRA 第 18 章、投机第 16 章、
KV 连接器第 19 章）。判断方法：字段默认 `None` 的就是"特性未启用"。

这 12 个子配置默认就是 `None`：

1. `engram_config`：N-gram embedding 表分片，只有 DeepSeek-V4.1 系列用。
2. `lora_config`：LoRA adapter 池；不开 LoRA 就是 `None`。
3. `speculative_config`：投机解码方法、草稿模型。
4. `watermark_config`：文本水印算法。
5. `diffusion_config`：dLLM 的画布长度与采样参数。
6. `quant_config`：量化方法与超参——**唯一一个由 `__post_init__` 派生的字段**。
7. `kv_transfer_config`：KV 连接器名字与角色（P/D 分离才用）。
8. `kv_events_config`：KV 事件发布端点。
9. `ec_events_config`：encoder cache 事件发布。
10. `ec_transfer_config`：encoder cache 跨实例传输。
11. `reasoning_config`：thinking 起止 token id 与解析器。
12. `weight_transfer_config`：RL 训练中的权重传输通道。

`quant_config` 的例外之处：`create_engine_config` 构造 `VllmConfig` 时并不传它，
它由 `__post_init__` 从 `model_config` 与 `load_config` 推导；推导前它是 `None`，
所以既算"默认 `None`"也算"派生字段"。另一处容易扑空的是多模态配置——它不在一级字段，
挂在 `model_config.multimodal_config` 下，搜 `vllm_config.multimodal_config` 一定
搜不到（`vllm/config/vllm.py:1729-1733`）。

## 三、`__post_init__`：校验与互相改写

`__post_init__` 占据 1625 到 2461 行、约 830 行，开头一段已示范四条规则：

`vllm/config/vllm.py:1625-1652`

```python
    def __post_init__(self):
        """Verify configs are valid & consistent with each other."""
        # To give each torch profile run a unique instance name.
        self.instance_id = f"{time.time_ns()}"

        if self.model_config is not None and self.model_config.is_submodel_config:
            # Derived view: the parent config was already validated. The code below
            # …
            self.num_hash_lookahead_tokens = self._resolve_num_hash_lookahead_tokens()
            return

        self._resolve_specialized_decode_switch()
        self._resolve_mm_encoder_only()

        if self.is_mm_encoder_only and self.cache_config.enable_prefix_caching:
            # Such an instance publishes encoder embeddings and runs no language
            # …
            # `try_verify_and_update_config` so model config hooks (e.g. the
            # hybrid mamba hook setting `mamba_block_size`) already see prefix
            # caching as disabled.
            self.cache_config.enable_prefix_caching = False
```

四条规则：① **派生视图直接返回**——`is_submodel_config` 为真时跳过全部校验，因为父
配置已校验过；② **先关能力再跑钩子**——mm-encoder-only 实例没有 KV cache，先关前缀
缓存再调钩子；③ **顺序即依赖**——函数调用的先后就是数据依赖的先后；④ **改写只做
一次**——`try_verify_and_update_config()` 用 `model_config.config_updated` 防重入。

第 ③ 条的具体顺序（这 5 个调用的次序不能换）：

```text
  1 _resolve_mm_encoder_only()          -> 决定 is_mm_encoder_only
  2 _limit_max_model_len_to_draft()     -> 用草稿模型压小 max_model_len
  3 try_verify_and_update_config()      -> 模型钩子，从 max_model_len 派生其它字段
  4 _reject_mismatched_float_kv_cache() -> 校验 KV dtype（钩子可能刚改过它）
  5 _set_max_num_scheduled_tokens()     -> 由投机配置算调度上限
```

三条主要依赖链：

```text
  optimization_level --> compilation_config.mode/cudagraph_mode/pass 开关
         |                            ^ enforce_eager 覆盖
         v                            |
  kernel_config.op_priority    model_config.enforce_eager

  speculative_config --> scheduler_config.max_num_scheduled_tokens
                     +--> model_config.max_model_len（草稿模型更短时下调）
  scheduler_config.async_scheduling --> parallel_config.disable_nccl_for_dp_sync
```

### 谁改谁：一张速查表

| 谁（写者） | 改了什么（被写者） | 触发条件 | 坐标 |
|---|---|---|---|
| `model_config.enforce_eager` | `compilation_config.mode` / `cudagraph_mode` / `kernel_config.enable_jit_warmup` | 用户传 `--enforce-eager` | `vllm/config/vllm.py:1888-1910` |
| `scheduler_config.async_scheduling` | `parallel_config.disable_nccl_for_dp_synchronization` | 异步调度为真 | `vllm/config/vllm.py:1830-1841` |
| `speculative_config` | `scheduler_config.max_num_scheduled_tokens`、`model_config.max_model_len` | 开了投机 | `vllm/config/vllm.py:2465-2473` |
| `optimization_level` | `compilation_config.pass_config.*`、`cudagraph_mode` | 字段仍为 `None` | `vllm/config/vllm.py:1979-1981` |
| `kv_transfer_config` | `compilation_config.cudagraph_mode` | 连接器要求分段图 | `vllm/config/vllm.py:2098-2112` |
| `platform hook` | 任意子配置 | 平台特有约束 | `vllm/config/vllm.py:2186` |
| `EngineCore`（运行期） | `cache_config.block_size` / `num_gpu_blocks` | 显存剖析完成 | `vllm/v1/engine/core.py:376-383` |

### 非法组合：两类，位置不同

第一类在 `__post_init__` 函数体内抛（行号落在 1625—2461）：

| 组合 | 坐标 |
|---|---|
| `--language-model-only` + `cudagraph_mm_encoder=True`（mm encoder 永不运行） | `vllm/config/vllm.py:1678-1689` |
| `--per-request-spec-decode-metrics` 但没开投机解码 | `vllm/config/vllm.py:1856-1863` |
| `mm_tensor_ipc=torch_shm` 且 worker 启动方式不是 spawn | `vllm/config/vllm.py:1865-1874` |
| 显式开异步调度但 executor 不支持 | `vllm/config/vllm.py:1789-1800` |
| Mamba 随机舍入但 SSM cache dtype 非 float16 | `vllm/config/vllm.py:1718-1726` |

第二类写成 pydantic `model_validator(mode="after")`，**不在 `__post_init__` 体内**，
由 pydantic 在构造 `VllmConfig(...)` 时调用。按 §三 标题去 1625—2461 找会扑空：

| 校验 | 规则 | 坐标 |
|---|---|---|
| `validate_nvfp4_kv_cache_with_mla` | nvfp4 KV cache 不能配 MLA 模型 | `vllm/config/vllm.py:3810-3826` |
| `validate_mamba_block_size` | 设了 `--mamba-block-size` 必须开前缀缓存 | `vllm/config/vllm.py:3829-3841` |
| `validate_mamba_cached_kernel` | ReplaySSM 下按架构推导 `use_kda_recoverssm` | `vllm/config/vllm.py:3843-3862` |

第三类发生在子配置自己的构造期，比如 `SchedulerConfig.__post_init__` 里
"`max_num_batched_tokens < max_model_len` 且关了 chunked prefill"
（`vllm/config/scheduler.py:396-407`）。

### 改写样例：`async_scheduling` 的三态，以及它为何能改通信

`async_scheduling` 是 `bool | None`。`None` 表示"你没表态"，按以下顺序推断：pooling
模型 → `False`；executor 不支持 → `False` 加 `warning_once`；ROCm DeepEP 高吞吐 DBO
→ `False` 加 `warning_once`；其余 → `True`
（`vllm/config/vllm.py:1801-1829`）。`True` 表示"我要求开"，不满足条件直接报错
（`vllm/config/vllm.py:1789-1800`）。

`pooling` 那条分支不是非法组合而是"默认不建议"：同一个字段上并存硬错误与软降级，
差别只在用户有没有显式表态。这种三态设计在 `VllmConfig` 里反复出现，
`disable_hybrid_kv_cache_manager` 与 `enable_extensible_kv_cache` 同理。

紧接着还有一处跨配置派生，对没有分布式背景的读者需要展开说明：异步调度为真时
`parallel_config.disable_nccl_for_dp_synchronization` 被置为 `True`
（`vllm/config/vllm.py:1830-1841`）。

原因链条是这样的。**DP（数据并行）> 1 时，一个模型被复制到多组 GPU 上，每组各跑各的
请求，但每步必须就"这一步算多少 token"达成一致**——因为要 padding 到同一个形状才能
做跨组通信与 CUDA Graph 复用。这个"对齐"通过一次小张量 all-reduce 实现，张量里装的是
各 rank 本步的 token 数（`num_tokens_across_dp`，见
`vllm/v1/worker/gpu/dp_utils.py`）。走 NCCL 的 all-reduce 要求参与者按固定节奏进入
集合通信；异步调度让步长不再统一，于是 vLLM 改成在 CPU 组上做这次 all-reduce：

`vllm/v1/worker/dp_utils.py:39-54`

```python
def _get_device_and_group(parallel_config: ParallelConfig):
    # Use the actual device assigned to the DP group, not just the device type
    device = get_dp_group().device
    group = get_dp_group().device_group

    # Transferring this tensor from GPU to CPU will introduce a GPU sync
    # point that could adversely affect performance of vllm with asynch
    # scheduling. This environment variable exists to quickly disable
    # this optimization if we run into this case.
    if parallel_config.disable_nccl_for_dp_synchronization:
        logger.info_once(
            "Using CPU all reduce to synchronize DP padding between ranks.",
        )
        device = "cpu"
        group = get_dp_group().cpu_group
    return device, group
```

**结论先行：单机 TP=1、DP=1 的部署里这个字段永远不重要。** 只有你起
`--data-parallel-size > 1` 时才需要关心它，而且默认值已经被正确推断了，不需要手调。

## 四、配置哈希：`compute_hash` 已改名，用途没变

> 旧文里的 `VllmConfig.compute_hash()` 在本 commit 已不存在，取代它的是
> `compile_factors()`；子类若仍定义 `compute_hash` 会被
> `CompilerInterface.__init_subclass__` 直接 `raise TypeError`，提示
> "Implement `compile_factors` instead"（`vllm/compilation/compiler_interface.py:50-56`）。

`VllmConfig.compile_factors()` 把每个子配置的因子拼进一个字典，开头如下：

`vllm/config/vllm.py:574-600`

```python
        def get_factors(config_obj: SupportsCompileFactors | None) -> CompileFactors:
            return {} if config_obj is None else config_obj.compile_factors()

        factors: CompileFactors = {
            "model": get_factors(self.model_config),
            "cache": get_factors(self.cache_config),
            "parallel": get_factors(self.parallel_config),
            "scheduler": get_factors(self.scheduler_config),
            # …（其余 15 个子配置键）
        }
        # … version / multimodal / additional 三块在后半段追加
```

版本号默认参与哈希（`include_version=True`），所以升级 vLLM 会让编译缓存全部失效，
这是有意的安全选择。`multimodal` 只在 `compile_mm_encoder` 打开时计入，因为不编译
mm encoder 时它的参数不影响任何计算图。

被省略的 15 个键是 `device`、`load`、`offload`、`attention`、`engram`、`lora`、
`speculative`、`structured_outputs`、`profiler`、`observability`、`compilation`、
`kernel`、`kv_transfer`、`ec_transfer`、`aux_output`——名字与子配置字段一一对应，
需要核对时按字段名搜即可。

子配置的默认实现是"所有 dataclass 字段减去忽略清单"。`SchedulerConfig` 把
`enable_chunked_prefill`、`policy`、`async_scheduling` 等 20 个字段排除在外
（`vllm/config/scheduler.py:348-380`）；理由写在清单上方的注释里：这些字段只影响
"调度哪些 token"，不影响"给定输入 id 后计算图长什么样"。反之
`max_num_batched_tokens` 必须留在哈希里，因为它会影响 Inductor 选 32 位还是 64 位
索引。

### 三个消费者，三种哈希

| 消费者 | 用的哈希 | 用途 | 坐标 |
|---|---|---|---|
| torch.compile 缓存 | 配置因子哈希 + 环境变量因子哈希 | 判断能否复用编译产物 | `vllm/compilation/caching.py:431-443` |
| 前缀缓存 | **不是**配置哈希，而是逐 block 的 token-id 哈希链 | 判断两个请求前缀是否相同 | `vllm/v1/engine/core.py:255-272` |
| KV 连接器握手 | 手工挑出的兼容性因子（模型、dtype、KV head 数、cache_dtype、传输方向） | 保证 P 端与 D 端 KV 布局一致 | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py:200-213` |

第三行的人话版：**"P/D 分离部署"**指把预填充（prefill）和解码（decode）拆到两个进程
甚至两台机器上跑，中间要传 KV cache；传之前两边先交换一串因子并各自算哈希，
**哈希相同才敢开始传**，这一步就叫握手（handshake）。细节见
[第 19 章](../19-disaggregated-kv/)。

混用三种哈希会立刻出错，具体错在哪一步：

| 如果把……混用 | 会在哪一步错 |
|---|---|
| 用配置哈希当前缀缓存键 | 前缀命中变成"整机配置相同就命中"，不同 prompt 共享块，输出直接错乱 |
| 用 token 哈希当编译缓存键 | 输入变了但图没变时缓存失效（只是变慢）；反过来把 `max_num_batched_tokens` 移出因子，则会复用错误形状的图而崩溃 |
| 用编译哈希当连接器握手 | 两边 `block_size` 不同但因子没覆盖该字段，KV 传过去后按错误布局读取 |

编译缓存那一处代码很短：

`vllm/compilation/caching.py:431-443`

```python
def compute_env_and_config_hashes(
    vllm_config: VllmConfig,
) -> tuple[str, str, dict[str, object], dict[str, object]]:
    """Return the hashed environment factors, config hash, and raw factors.
    Both AOT and JIT cache paths rely on this helper to ensure their cache keys
    stay in sync.
    """
    env_factors = envs.compile_factors()
    env_hash = hash_factors(env_factors)
    config_factors = vllm_config.compile_factors()
    config_hash = hash_factors(config_factors)
    return env_hash, config_hash, env_factors, config_factors
```

关键认识：**环境变量也进编译缓存键**。`envs.compile_factors()` 遍历
`environment_variables` 全部声明，只跳过 `ignored_factors` 白名单（含
`VLLM_CACHE_ROOT`、日志级别、密钥类）。同模型同配置在 `VLLM_BATCH_INVARIANT=1` 与
不设时编译产物不共享，这是正确性要求而非保守。

前缀缓存那条常被误解为"配置哈希"。实际键是 token id，配置只决定**用哪个哈希函数
与多大的 block**：`EngineCore` 用 `cache_config.prefix_caching_hash_algo` 取哈希
函数，配合 `hash_block_size` 与 `num_hash_lookahead_tokens` 造出
`PrefixHashConfig` 和一个逐请求的 block hasher
（`vllm/v1/engine/core.py:255-268`）。哈希链细节见 [第 9 章](../09-kv-cache/README.md)。

### 为什么设计成"引擎级全局状态"

`docs/design/arch_overview.md:252-266` 给了三条理由，起点是"All classes in the
hierarchy accept a configuration object containing all the necessary information"：
① **可扩展性**——类层次很深，每层只关心自己那几个字段，配置收进一个对象后加新特性
只需往 `VllmConfig` 加字段；② **一致性**——支持 50 多个模型，构造签名必须统一成
`def __init__(self, *, vllm_config: VllmConfig, prefix: str = "")`，否则 model
runner 得靠反射猜怎么调用；③ **初始化期分片与量化**——权重必须边加载边切分/量化，
否则 405B 模型在 16 卡上每卡都得先装 810GB 再切。

文档也承认代价（`docs/design/arch_overview.md:337-350`）：单测难写，因为任何组件
初始化都需要完整配置；缓解办法是提供"字段全为 `None` 的默认配置"。

工程上这个"全局状态"是模块级变量加上下文管理器 `set_current_vllm_config()`
（`vllm/config/vllm.py:3955-3979`）。`get_current_vllm_config()` 在变量为空时抛
`AssertionError`，提示"你可能在模块导入期或 forward 期实例化了 CustomOp"——这条
错误信息本身就是设计约束的说明：配置只在"模型初始化"这一上下文里保证可用。

## 五、主流程：`EngineArgs` → `VllmConfig` 的真实链路

入口是 `create_engine_config()`。开头几行先把日志建好并生效，此后所有"我把你的配置
改成了 X"的 warning 才有人看：

`vllm/engine/arg_utils.py:2286-2296`

```python
        logging_config = self.create_logging_config()
        configure_logging_if_needed(logging_config)

        current_platform.pre_register_and_update()

        device_config = DeviceConfig(device=cast(Device, current_platform.device_type))

        current_platform.validate_environ(self.fail_on_environ_validation)
```

之后是 8 个步骤：

| # | 步骤 | 产物 | 坐标 |
|---|---|---|---|
| 1 | speculator 检测，可能改写 model/tokenizer | 三个字段就地覆盖 | `vllm/engine/arg_utils.py:2296-2314` |
| 2 | `create_model_config()`：读 HF config.json，解析 `max_model_len` | `ModelConfig` | `vllm/engine/arg_utils.py:2316` |
| 3 | 按模型能力推断 chunked prefill / 前缀缓存 | 两个 `bool` | `vllm/engine/arg_utils.py:2318-2319` |
| 4 | 解析滑动窗口与 `kv_cache_dtype=auto`；建 `CacheConfig` | 第 1 个子配置 | `vllm/engine/arg_utils.py:2319-2365` |
| 5 | DP 拓扑推断（rank / local size / LB 模式） | 若干标量 | `vllm/engine/arg_utils.py:2390-2601` |
| 6 | 建 `ParallelConfig`；推断 batch 预算后建 `SchedulerConfig` | 第 2、3 个子配置 | `vllm/engine/arg_utils.py:2602-2742` |
| 7 | 建 LoRA/Attention/Mamba/Kernel/Compilation/Offload | 其余子配置 | `vllm/engine/arg_utils.py:2743-2942` |
| 8 | `VllmConfig(...)`，触发 `__post_init__` 与 pydantic 校验 | 终态 | `vllm/engine/arg_utils.py:2943-2981` |

第 5 步是本章唯一会让无分布式背景读者卡住的地方，先给你可以跳过的结论：**单机单卡
（TP=1、PP=1、DP=1）时，这 200 多行只做一件事——把 `data_parallel_size=1`、
`data_parallel_size_local=1`、`data_parallel_rank=0` 填进去，所有分支都走
"默认值"路径。** 需要它的时候只有三种场景：多机（`--nnodes > 1`）、DP > 1 的内部/
外部 LB、以及 DP 分组的具体形状。这些属于第 11 章。

第 6 步里建 `SchedulerConfig` 时带一组"必须先有值"的断言：`max_num_batched_tokens`、
`max_num_seqs`、`enable_chunked_prefill`、`max_model_len` 到这一步都不能是 `None`
（`vllm/engine/arg_utils.py:2697-2705`）。第 7 步的 6 个子配置是**彼此独立地构造**，
顺序无关，不要以为它们共享什么逻辑。

装进 `VllmConfig` 时**没有**传 `quant_config`（它是派生字段），也没传
`num_hash_lookahead_tokens`（它是 `init=False`）。

### 四个代表性 flag 的映射

| CLI | `EngineArgs` 字段 | 落到子配置 | 中间发生了什么 |
|---|---|---|---|
| `--max-model-len 8192` | `max_model_len: int = None` | `ModelConfig.max_model_len` | 允许 `auto`/`-1`（`human_readable_int_or_auto`）；构造时与 HF config 推导值比较，超限报错 |
| `--gpu-memory-utilization 0.9` | `gpu_memory_utilization: float = None` | `CacheConfig.gpu_memory_utilization` | 原样搬运；`None` 时由 `resolved_gpu_memory_utilization` 决定（extensible 模式 1.0，否则 0.92） |
| `-tp 4` | `tensor_parallel_size: int = 1` | `ParallelConfig.tensor_parallel_size` | 原样搬运；随后校验 `num_attention_heads % tp == 0`（`vllm/config/model.py:1685-1692`） |
| `--enable-prefix-caching` | `enable_prefix_caching: bool = None` | `CacheConfig.enable_prefix_caching` | `None` 时按 `model_config.is_prefix_caching_supported` 推断；mm-encoder-only 实例被强制关闭 |
| `-O3` | `optimization_level = O2` | `VllmConfig.optimization_level` | argparse 层把 `-O3` 展开成 `--optimization-level 3`；`__post_init__` 再翻译成编译与 kernel 默认值 |

`--max-model-len` 同时受"参数 / 环境变量 / 模型默认"三方约束：参数缺失或为 `-1`
时用 HF config 推导值；参数超过推导值时，除非设了
`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`，否则直接 `ValueError`
（`vllm/config/model.py:2904-2919`）。注意环境变量在这里**只是闸门**，不提供数值。

`-O` 的翻译分两段：先把等级映射到一张默认值字典，再递归填空位
（`vllm/config/vllm.py:1979-1981`）。核心是 `_set_config_default`：只有当前值为
`None` 才写。这解释了为什么 `-cc.mode=3 -O0` 合法：`-cc.mode` 已占位，`-O0` 只补
其余空位。

## 六、CLI 层：argparse 定义与简写展开

先澄清一件容易被当成"标准 argparse 功能"的事：**`--help=<关键字>` 是 vLLM 打的补丁，
标准 argparse 没有这个语法。** `FlexibleArgumentParser.parse_args` 会把
`--help=ModelConfig` 改写成 `--help`，同时把 `ModelConfig` 记成搜索关键词，由
`format_help` 按关键词过滤输出（`vllm/utils/argparse_utils.py:384-386`、
`:241-273`）。理解这一点之后，"组标题=子配置类名"就不是巧合，而是刻意让搜索能命中。

`vllm serve` 的子命令解析器只有 14 行（`vllm/entrypoints/cli/serve.py:162-175`）：
`ServeSubcommand.subparser_init()` 建 `add_parser`、调 `make_arg_parser()` 挂参数、
设 epilog。`make_arg_parser` 做三件事：加 `model_tag` 位置参数与 serve 专属开关、调
`FrontendArgs.add_cli_args`（端口/SSL/CORS）、调 `AsyncEngineArgs.add_cli_args`
（全部引擎参数，按子配置分组并`add_argument_group`）。

`-cc` 本身没有逻辑，只是第二个 option string：

`vllm/engine/arg_utils.py:1926-1929`

```python
        vllm_group.add_argument(
            "--compilation-config", "-cc", **vllm_kwargs["compilation_config"]
        )
```

真正的展开在 `FlexibleArgumentParser.parse_args`，它做四件事：① `--help=xxx` 变成
`--help` 并把 `xxx` 记成搜索关键词；② 第一个 `--` 之后的 `_` 换成 `-`
（`--max_model_len` 与 `--max-model-len` 等价）；③ `-O3` / `-O=3` / `-O 3` 统一改写
成 `--optimization-level 3`；④ 任何带 `.` 的短选项折叠成一个 JSON 参数。

第 ③ 步的实现是 `elif arg.startswith("-O") and arg != "-O":` 后取 `arg[2:]` 或
`arg[3:]`，再 `processed_args += ["--optimization-level", optimization_level]`
（`vllm/utils/argparse_utils.py:395-399`）。第 ④ 步把 `-cc.mode=3` 拆成
`key="cc"`、`keys=["mode"]`、`value=3`，构造嵌套字典 `{"mode": 3}`，最后以
`["-cc", '{"mode": 3}']` 交回 argparse：

`vllm/utils/argparse_utils.py:476-493`

```python
                key, *keys = processed_arg.split(".")
                try:
                    value = json.loads(value_str)
                except json.decoder.JSONDecodeError:
                    # Support human-readable suffixes (e.g. 1k, 80g) for
                    # dotted config args like --config.field 80g
                    try:
                        value = human_readable_int(value_str)  # type: ignore[assignment]
                    except (ValueError, ArgumentTypeError):
                        value = value_str

                # Merge all values with the same key into a single dict
                arg_dict = create_nested_dict(keys, value)
                arg_duplicates = recursive_dict_update(dict_args[key], arg_dict)
                duplicates |= {f"{key}.{d}" for d in arg_duplicates}
                delete.add(i)
```

展开后 `-cc` 收到的是 JSON 字符串，由 `_compute_kwargs` 生成的 `parse_dataclass`
解析成对象。`_compute_kwargs`（`vllm/engine/arg_utils.py:326-442`）是整章只出现一次的
名字，它的作用值得一句话记住：**遍历某个子配置的 dataclass 字段，为每个字段生成
`add_argument` 需要的 `type` / `default` / `help`；字段是 dataclass 时就用
`TypeAdapter(cls).validate_json` 当 type。** 所以 `-cc.mode=3`、`-cc '{"mode": 3}'`、
`-cc.mode 3` 走的是同一个 pydantic 入口。

副作用：`recursive_dict_update` 会检测重复键并 `logger.warning`，
`-cc.mode=3 -cc.mode=4` 不会静默取后者。

## 七、环境变量系统：声明、时机与优先级

`vllm/envs.py` 前部是 `if TYPE_CHECKING` 的类型桩（让 IDE 有类型），632 到 2462 行
是唯一真相来源 `environment_variables` 字典，共 342 条声明。每条形如
`"VLLM_TARGET_DEVICE": lambda: os.getenv("VLLM_TARGET_DEVICE", "cuda").lower()`
（`vllm/envs.py:632-641`）。

声明形态有三种：`lambda`（最常见，自己处理默认值与类型转换）、`env_with_choices`
（枚举型，越界直接报错）、少量具名函数（需要复杂解析，如
`VLLM_RUST_FRONTEND_PATH`）。值一律是 `Callable`，读取时才执行，读取靠模块级
`__getattr__`（`vllm/envs.py:2468-2476`）：命中字典就调用 getter，否则 `AttributeError`。

### 读取时机：`enable_envs_cache()` 是一个"停止响应"的开关

惰性读取意味着每次 `envs.VLLM_XXX` 都重读 `os.environ`，热路径上太贵。所以服务
初始化完成时会调用 `enable_envs_cache()`（`vllm/envs.py:2485-2504`）：它把
`__getattr__` 换成 `functools.cache(__getattr__)`，并预热全部声明。docstring 里写明
"environment variables should NOT be updated after the service is initialized"。
调用点在 `EngineCore` 初始化尾部（`vllm/v1/engine/core.py:294`）与 multiproc executor
里。实践含义：**`EngineCore` 起来之后 `export` 环境变量不会生效**。

### 优先级：三个例子

**例一：环境变量赢过命令行参数。** `VLLM_DEBUG_DUMP_PATH` 覆盖
`-cc.debug_dump_path` 并打 warning：

`vllm/config/vllm.py:2442-2450`

```python
        if envs.VLLM_DEBUG_DUMP_PATH is not None:
            env_path = Path(envs.VLLM_DEBUG_DUMP_PATH).absolute().expanduser()
            if self.compilation_config.debug_dump_path:
                logger.warning(
                    "Config-specified debug dump path is overridden"
                    " by VLLM_DEBUG_DUMP_PATH to %s",
                    env_path,
                )
            self.compilation_config.debug_dump_path = env_path
```

**例二：环境变量只是闸门。** `VLLM_ALLOW_LONG_MAX_MODEL_LEN` 只决定"参数超过模型
推导值时是报错还是警告"，不改变数值。

**例三：三级都有值，参数优先。** 渲染层的 `max_tokenize_tokens` 是干净的三级结构：

`vllm/renderers/params.py:651-660`

```python
def resolve_max_tokenize_tokens(
    max_tokenize_tokens: int | None,
    max_model_len: int,
) -> int | None:
    if max_tokenize_tokens is not None:
        return None if max_tokenize_tokens <= 0 else max_tokenize_tokens
    env_limit = envs.VLLM_MAX_TOKENIZE_TOKENS
    if env_limit is not None:
        return None if env_limit <= 0 else env_limit
    return max(max_model_len * 2, 131072)
```

参数 > 环境变量 > 默认值。三个例子说明：**"参数优先"不是架构保证，而是每个字段自己
实现的约定**。

### 判定任意字段优先级的三步法

拿到一个你不确定的字段（比如 `block_size`），按顺序做三件事，一般 10 分钟内能定性：

1. `grep -n "self\.<字段名>\s*=" vllm/config/vllm.py`——若出现在 `__post_init__`
   的赋值左侧，说明它**会被改写**，参数不是终值。
2. `grep -rn "envs\.VLLM_" vllm/config/ | grep -i <关键词>`——若找到同名闸门，
   说明环境变量参与判断（注意区分"提供值"与"只是允许"两种角色）。
3. `grep -n "def resolved_<字段名>\|def effective_<字段名>" vllm/config/*.py`——若
   存在 `resolved_*` / `effective_*` 属性，说明这个字段可以为空、真实值由属性按当前
   模式算出来（本章的 `resolved_gpu_memory_utilization` 就是这种）。

## 八、一个 flag 的完整旅程：`--enable-chunked-prefill`

按源码现状，chunked prefill 在这个 commit **默认开启**。`SchedulerConfig` 的
dataclass 默认值就是 `True`（`vllm/config/scheduler.py:165`），但真正决定值的是
`EngineArgs` 那条推断链。下面 8 站。

**第 1—2 站：字段声明与注册 CLI。** `EngineArgs.enable_chunked_prefill` 的类型是
`bool | None = None`（`vllm/engine/arg_utils.py:703`），`None` 表示"用户没表态"。
注册 CLI 时特意用 `"default": None` 覆盖掉子配置的 `True`——若沿用默认值，argparse
就无法区分"没传"与"传了 True"，推断会失效：

`vllm/engine/arg_utils.py:1805-1811`

```python
        scheduler_group.add_argument(
            "--enable-chunked-prefill",
            **{
                **scheduler_kwargs["enable_chunked_prefill"],
                "default": None,
            },
        )
```

因为字段类型含 `bool`，`_compute_kwargs` 配的是 `argparse.BooleanOptionalAction`，于是
同时存在 `--enable-chunked-prefill` 与 `--no-enable-chunked-prefill`。

**第 3 站：按模型能力推断。** 唯一给 `None` 填值的地方：

`vllm/engine/arg_utils.py:3102-3114`

```python
    def _set_default_chunked_prefill_and_prefix_caching_args(
        self, model_config: ModelConfig
    ) -> None:
        default_chunked_prefill = model_config.is_chunked_prefill_supported
        default_prefix_caching = model_config.is_prefix_caching_supported

        if self.enable_chunked_prefill is None:
            self.enable_chunked_prefill = default_chunked_prefill
```

紧跟的 `elif` 分支处理"用户显式关闭官方支持的模型"：只 warning 不阻止
（`vllm/engine/arg_utils.py:3116-3124`）——vLLM 在这类地方选"警告而非禁止"，因为确
有用户需要逐 token 的确定性调度。

**第 4 站：影响 batch 预算。** 关闭时 `max_num_batched_tokens` 必须能装下完整
prompt，会被抬到 `max_model_len`（`vllm/engine/arg_utils.py:3252-3258`）。给一组数字
感受后果：某模型 `max_model_len=8192`、默认 `max_num_batched_tokens=2048`；一旦关掉
chunked prefill，预算变成 8192 而不是 2048，于是**单步 attention 的 query 行数变成
4 倍**、KV cache 的临时需求同比例放大、且一个 decode 请求必须等这一整步跑完才能被
插入——单步延迟随之上台阶。这是"关掉它更慢"的量化原因，不是配置洁癖。

**第 5 站：进入子配置。** `arg_utils.py:2714` 一行
`enable_chunked_prefill=self.enable_chunked_prefill,`。

**第 6 站：子配置的否决权。** `SchedulerConfig.__post_init__` 第一步就是
`if is_encoder_decoder:`，把 `disable_chunked_mm_input` 置 `True`、
`enable_chunked_prefill` 置 `False`、`long_prefill_token_threshold` 置 `0`，并记一条
"Encoder-decoder models do not support chunked prefill nor prefix caching"
的 info 日志（`vllm/config/scheduler.py:376-384`）。用户意见在这里被忽略。

**第 7 站：平台钩子二次改写。** CPU 平台会再覆盖一次，**覆盖成 `False`**
（`vllm/platforms/cpu.py:567`，同段还把前缀缓存一并关掉）。所以：在 CUDA 上读这段
对你无影响；只有在 CPU/XPU 上跑才会看到"我明明传了 `--enable-chunked-prefill` 却是
关的"。最终值要看平台钩子之后的状态。

**第 8 站：调度器真正读它的地方。** 主循环里有两处，都在 waiting 队列处理段。
第一处决定"预算不够时要不要停"：

`vllm/v1/core/sched/scheduler.py:1406-1417`

```python
                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > request_token_budget
                        and not self.is_mm_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, request_token_budget)
```

第二处处理"encoder cache 压力不得切开必须整段 prefill 的请求"
（`vllm/v1/core/sched/scheduler.py:1465-1475`）：条件里同样是
`not ...enable_chunked_prefill`，动作是把 `num_new_tokens` 归零并释放 encoder cache。

还有第三个"远距离读者"在输入校验里：关掉 chunked prefill 后，一个请求的全部多模态
item 必须在同一调度步编码完，embedding token 总数不能超过 encoder cache。对应断言
在 `vllm/v1/engine/input_processor.py:704-718`，条件里同样有
`not self.scheduler_config.enable_chunked_prefill`，动作是抛 `VLLMValidationError`，
消息以 "They must fit together when chunked prefill is disabled." 收尾。

值得记住的形态：**一个 flag 的最终值要在 `__post_init__` 之后看**；读点分散在调度器
与输入校验两处，后者决定用户收到 400 还是慢慢跑。

## 九、边界、并发与错误路径

**启动期 vs 运行期。** 配置错误全部发生在启动期，形态三种：`ValueError`（非法组合，
用户可修正）、`AssertionError`（内部不变量被破坏，如
`_set_max_num_scheduled_tokens` 里的 `assert`）、`TypeError`（用了已删除 API，如
`compute_hash`）。pydantic 的 `extra="forbid"` 额外拦住 `--block-szie` 这类手误。

**平台钩子是最后一票。** `__post_init__` 中途调用
`current_platform.check_and_update_config(self)`（`vllm/config/vllm.py:2186`），
之后还有 `_set_compile_ranges()` 重算。同一份配置在 CUDA 与 XPU 上可能得到不同的
`compilation_config`；调试跨平台问题不能只靠 `--help` 推断。

**改写不可逆，且运行期仍有变化。** `__post_init__` 是就地修改，没有原始值备份，排查
"谁改了我的配置"只能靠日志。构造之后 `EngineCore` 在显存剖析时还会把
`cache_config.num_gpu_blocks` 写成实测值并可能重写 `block_size`（见误读 1），所以
`VllmConfig` 并非严格不可变。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/config/vllm.py` | 4055 行 | `VllmConfig`、`OptimizationLevel`、优化等级默认表、`compile_factors`、`__post_init__`、pydantic validator |
| `vllm/config/utils.py` | 540 行 | `config` 装饰器、`normalize_value`、`hash_factors`、`hash_config` |
| `vllm/config/scheduler.py` / `model.py` | 446 / 2919 行 | `SchedulerConfig` 与预算校验；`ModelConfig`、`max_model_len` 推导 |
| `vllm/config/parallel.py` / `cache.py` / `compilation.py` | 1574 / 533 / 1733 行 | 并行拓扑；KV cache 与显存比例；编译模式与 capture sizes |
| `vllm/engine/arg_utils.py` | 3340 行 | `EngineArgs`、`add_cli_args`、`_compute_kwargs`、`create_engine_config` |
| `vllm/envs.py` | 2686 行 | `environment_variables` 表（342 条）、`__getattr__`、`enable_envs_cache`、`compile_factors` |
| `vllm/utils/argparse_utils.py` | 673 行 | `FlexibleArgumentParser`、`--help=` 过滤、`-O` 展开、点号折叠 |
| `vllm/entrypoints/cli/serve.py` / `common/cli_args.py` | 430 / 667 行 | `ServeSubcommand`、`make_arg_parser`、serve 参数预校验 |
| `vllm/compilation/caching.py` / `vllm/v1/engine/core.py` | — | 编译缓存键；显存剖析后重写 `num_gpu_blocks` / `block_size` |
| `vllm/v1/worker/dp_utils.py` | — | DP padding 的同步设备与进程组选择 |
| `docs/design/arch_overview.md` | — | 类层次的三条设计理由与"引擎级全局状态"的结论 |

## 常见误读

**误读 1：`block_size` 是用户参数，构造完就不变。**
实际是：它在 `EngineCore` 初始化时被改写两次。先由
`Platform.update_block_size_for_backend()` 按 attention 后端支持的块大小重选（用户
显式指定时跳过），再由 KV cache 剖析结果收敛：从各 `kv_cache_groups` 里挑出
`prefix_cacheable` 的组，取最小 `block_size` 写回
（`vllm/v1/engine/core.py:376-383`）。所以 `--help` 里的默认值（64）与运行时真实值
可能不同；`CacheConfig.user_specified_block_size` 是唯一能区分"用户指定"与"默认"的
依据。

**误读 2：`gpu_memory_utilization` 决定 KV cache 大小。**
实际是：默认开启 extensible KV cache（CUDA/ROCm）时容量由**实测**显存决定，该比例
只在显式设置时作为上限。默认值也因此不是常量：`resolved_gpu_memory_utilization`
在字段为 `None` 时按模式返回，extensible 模式 1.0、否则 0.92
（`vllm/config/cache.py:493-499`）。

**误读 3：`--enforce-eager` 等价于 `-O0`。**
实际是：`-O0` 只把 `compilation_config.mode` 设成 `NONE`；`--enforce-eager` 还关
`cudagraph_mode`，且未开容错时连 `kernel_config.enable_jit_warmup` 一起关
（`vllm/config/vllm.py:1888-1910`）。

**误读 4：并行配置只影响通信，调度配置只影响调度。**
实际是两者互相派生：`max_concurrent_batches` 把 `pipeline_parallel_size` 与
`async_scheduling_depth` 相加（`vllm/config/vllm.py:655-662`）；反过来
`disable_nccl_for_dp_synchronization` 由 `async_scheduling` 决定
（`vllm/config/vllm.py:1830-1841`）。

**误读 5：配置里的 `None` 就是"不启用"。**
实际是：`None` 通常表示"你还没表态，我来推断"。`async_scheduling`、
`disable_hybrid_kv_cache_manager`、`enable_extensible_kv_cache` 都是三态，当成布尔
值会得出相反结论。

**误读 6：环境变量一定让位于命令行参数。**
实际是：多数字段参数优先，但 `VLLM_DEBUG_DUMP_PATH` 明确覆盖参数，而
`VLLM_ALLOW_LONG_MAX_MODEL_LEN` 只是闸门不是值。用 §七 的三步法逐字段确认。

## 自测

**1.** `VllmConfig` 的 36 个字段里，哪 8 个是"任何部署都会碰到"的？其余 22 个怎么判断
要不要看？

<details>
<summary>答案</summary>

8 个：`model_config`、`cache_config`、`parallel_config`、`scheduler_config`、
`device_config`、`load_config`、`compilation_config`、`observability_config`。
其余 22 个是特性开关，判断方法看默认值：默认 `None` 的 12 个（见 §二 的编号列表）
表示特性未启用；剩下 10 个即使有默认值也只在对应特性章节（LoRA/投机/编译/多模态）
才会读。

</details>

**2.** 你传了 `--enable-chunked-prefill`，最终值仍可能是 `False` 的路径有哪些？

<details>
<summary>答案</summary>

① encoder-decoder 模型，`SchedulerConfig.__post_init__` 强制关
（`vllm/config/scheduler.py:376-384`）；② CPU 平台钩子覆盖成 `False`
（`vllm/platforms/cpu.py:567`）；③ RISC-V CPU 在
`_set_default_chunked_prefill_and_prefix_caching_args` 尾部强制关
（`vllm/engine/arg_utils.py:3160-3171`）。注意本版本默认就是开启，真正需要显式表态的
是"关闭"。

</details>

**3.** 为什么 `enable_chunked_prefill` 被排除在编译因子之外，而
`max_num_batched_tokens` 必须在其中？

<details>
<summary>答案</summary>

编译缓存键代表"从 input ids 到 hidden states 的图结构"。chunked prefill 只决定一次
调度多少 token，不改图；`max_num_batched_tokens` 改变张量形状，进而影响 Inductor
选 32 位还是 64 位索引（理由写在忽略清单上方，
`vllm/config/scheduler.py:340-347`）。

</details>

**4.** `-cc.mode=3` 到 `CompilationConfig.mode` 之间经过几次格式转换？

<details>
<summary>答案</summary>

三次。① 解析器把 `-cc.mode=3` 折叠成 `["-cc", '{"mode": 3}']`
（`vllm/utils/argparse_utils.py:456-505`）；② `parse_dataclass` 用
`TypeAdapter(CompilationConfig).validate_json` 解析；③ `EngineArgs.__post_init__`
里若仍是 dict 会再 `CompilationConfig(**dict)`（`vllm/engine/arg_utils.py:883-884`）。

</details>

**5.** 三种哈希混用，最坏的情况会错在哪一步？举一个例子。

<details>
<summary>答案</summary>

举前缀缓存：若用"配置哈希"当前缀缓存键，命中条件退化成"整机配置相同"，两个不同
prompt 会共享同一批 KV 块，读出来的上下文是别人的，输出直接错乱且不报错。反过来，
把 token-id 哈希当编译缓存键只会让缓存失效（变慢），不会算错。这也是为什么编译缓存
宁可变慢也要把 `max_num_batched_tokens` 纳入因子。

</details>

**6.** 编译缓存键里为什么包含环境变量？

<details>
<summary>答案</summary>

`compute_env_and_config_hashes` 同时算 `hash_factors(envs.compile_factors())` 与
配置哈希。`VLLM_BATCH_INVARIANT=1` 会改变算子实现（例如禁用 fused
all-reduce + RMSNorm），若共用编译产物，非确定性实现会被复用进要求确定性的服务。

</details>

**7.** 为什么 `EngineCore` 起来之后 `export VLLM_XXX=1` 不再生效？

<details>
<summary>答案</summary>

因为 `enable_envs_cache()` 在 `EngineCore` 初始化尾部被调用
（`vllm/v1/engine/core.py:294`），它把 `__getattr__` 包成 `functools.cache` 并预热
全部声明（`vllm/envs.py:2485-2504`）。此后读到的是缓存值。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`：类层次、三条设计理由、"引擎级全局状态"的结论。
- `docs/design/optimization_levels.md`：`-O0..3` 的语义与默认值表。
- `docs/design/torch_compile.md`：编译模式与缓存键的动机（细节见
  [第 14 章](../14-compile-cudagraph/)）。
- `docs/configuration/serve_args.md`：`--config` 的 YAML 字段全集。
- `docs/configuration/env_vars.md`：环境变量文档；与 `vllm/envs.py` 表对照读，文档
  落后于代码时以代码为准。
- 建议阅读顺序：`vllm/config/vllm.py` 的字段块与 `try_verify_and_update_config`
  调用点 → `arg_utils.py` 的 `create_engine_config` → `envs.py` 的表。
