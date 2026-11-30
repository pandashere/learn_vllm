# 第 1 章：项目全景——定位、仓库地图与工程骨架

第 0 章给了你读码方法，这一章给你"地图"。vLLM 的仓库有近 4000 个 Python 文件，
但真正决定系统形状的只有几层：入口层、配置层、引擎层、执行层、模型层，以及
底下两套 native 代码（CUDA/C++ 与 Rust）。把这些层的边界看清楚，你后面每读一个
文件都能立刻回答两个问题：它属于哪一层？它和谁说话？

本章按"从外到内"的顺序走：先说 vLLM 卖的是什么，再给仓库与服务包的目录表，
然后看 native 代码与安装构建链，最后指出版本演进在目录里留下的地层，并给出
五条进入源码的路线。

## 本课定位

### 你将学会

- 用一句话说清 vLLM 在 2026 年的定位，以及它和"推理框架""推理服务"的关系。
- 读懂仓库顶层目录与 `vllm/` 下 20 多个子包的分工表，知道每个包该在哪一章读。
- 解释一次 `pip install vllm` 背后编译了什么：CMake 扩展、Rust 组件、预编译 wheel。
- 从目录痕迹判断代码的"年龄"：V0 已删除、`vllm/v1` 是唯一引擎、模型代码正在从
  `model_executor/models/` 迁往 `vllm/models/`。
- 按五种入口（离线 LLM、在线 API、引擎循环、调度器、model runner）各走一遍。

### 前置知识

读完 [第 0 章](../00-reading-guide/README.md)。知道 `nn.Module`、KV cache、
TP/PP 的基本含义即可。

### 本章不深入

不展开任何一个模块的实现。调度、KV、执行分别在第 8、9、11—12 章；构建链只讲
"有哪些产物"，不讲 CMake 语法。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 包 / 子包 | package / subpackage | `vllm/` 下的目录，决定 import 路径 | 全仓库 |
| 入口点 | entry point | `pyproject.toml` 里声明的命令行入口 | `pyproject.toml:42-43` |
| CMake 扩展 | CMake extension | 用 CMake 构建、被 Python import 的原生模块 | `CMakeLists.txt`、`setup.py` |
| 预编译 wheel | precompiled wheel | 官方发布的、已含 `.so` 的安装包，`VLLM_USE_PRECOMPILED` 控制 | `setup.py` |
| CUDA Graph | CUDA Graph | 把 N 次 kernel launch 的 **CPU 提交**合并成 1 次 submit；GPU 计算不变，省的是每步几十微秒的提交/同步开销；代价是输入必须固定地址与固定形状，所以要先按尺寸捕获多张图 | `vllm/compilation/` |
| 惰性导入 | lazy import | 顶层 `__init__` 只声明映射，用到时才 import | `vllm/__init__.py:16-72` |
| 别名文件 | alias / shim | 只做 re-export 的兼容文件 | `vllm/engine/llm_engine.py` |
| 注册表 | registry | 架构名 → 模型类的映射表 | `vllm/model_executor/models/registry.py` |
| 离载 | offload | 把权重/KV 放到 CPU 或磁盘，用时再取回 | `vllm/v1/kv_offload/`、`config/offload.py` |
| 前端 | frontend | 协议、模板、tokenize、流式等"北向"逻辑 | `vllm/entrypoints/`、`rust/` |

## 一、vLLM 到底卖什么

vLLM 不是"推理框架"（那是 PyTorch/TensorRT-LLM 的定位），也不是"模型库"（那是
transformers 的定位）。它更像一个**推理操作系统**，有四个"管"：

| 管什么 | 手段 | 源码落点 |
|---|---|---|
| 内存 | 分页 KV cache：块池 + 块表，按需分配、可共享 | `vllm/v1/core/block_pool.py` |
| 进程 | API server / engine core / worker 三类进程 + 进程间消息 | `vllm/v1/engine/`、`vllm/v1/executor/` |
| 调度 | token 预算 + 抢占 + 前缀缓存命中 | `vllm/v1/core/sched/scheduler.py` |
| 设备 | TP/PP/DP/EP 与通信组 | `vllm/distributed/` |

模型只是被调度的负载。理解这一点，后面每章都在回答"这个'管'具体怎么管"。

2026 年的两个新变量值得知道：

1. **Rust 前端**：`rust/` 下是一个 Cargo workspace（`vllm-frontend-rs`），把
   "北向"的 HTTP/模板/tokenize 用 Rust 重写，仍然通过 ZMQ 与 Python 引擎通信。
   它默认不参与构建，属于实验性路径。
2. **分离式部署**：prefill 与 decode 拆到不同实例，KV 通过 NIXL/mooncake 等
   connector 传输（第 19 章）。

## 二、仓库顶层：五类东西

| 目录 | 性质 | 说明 |
|---|---|---|
| `vllm/` | Python 主包 | 20+ 子包，见下一节的表 |
| `csrc/` | C++/CUDA 扩展源码 | attention、cache、moe、quant、custom all-reduce 等 |
| `cmake/` | 构建脚本 | CUDA/HIP 双栈、hipify、外部工程（flashmla、deepgemm…） |
| `rust/` | Rust 前端 | `vllm-rs`、`vllm-server`、`vllm-engine-core-client` 等 crate |
| `tests/` `benchmarks/` `examples/` | 验证与示例 | 2687 / 125 / 159 个 Python 文件 |
| `docs/` | 文档 | `docs/design/` 是架构设计文档，254 个 Markdown |

```text
$ find vllm -name '*.py' | wc -l          # 3740
$ find vllm -name '*.py' | xargs cat | wc -l   # 约 1,476,000
$ find csrc \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' \) | wc -l  # 293
```

规模本身也是信息：Python 占绝对多数，说明"逻辑在 Python、性能热点在 native"。
你排查性能问题时，先判断瓶颈在 Python 侧（调度、采样、序列化）还是 native 侧
（attention、GEMM、通信）。

## 三、`vllm/` 子包地图

这张表按"你要找什么"组织，最后一列是对应章节。

| 子包 | 文件数 | 职责 | 章节 |
|---|---|---|---|
| `vllm/models/` | 1160 | 新式模型实现，按模型族分目录（`deepseek_v4/`、`qwen3_5/`…） | 15 |
| `vllm/model_executor/` | 895 | 执行骨架：`layers/`、`quantization/`、`fused_moe/`、`model_loader/` | 15 |
| `vllm/v1/` | 498 | 引擎：`core/`（调度+KV）、`engine/`（循环+通信）、`worker/`、`executor/` | 7—12 |
| `vllm/entrypoints/` | 249 | `LLM` 类、CLI、OpenAI/gRPC 服务、launcher、协议 | 3—4 |
| `vllm/distributed/` | 240 | 并行状态、通信算子、KV transfer、EPLB | 11、19 |
| `vllm/transformers_utils/` | 97 | HF 配置/tokenizer/权重适配 | 6 |
| `vllm/tool_parsers/` | 63 | 工具调用解析（按模型族） | 17 |
| `vllm/parser/` | 49 | 通用 parser 框架 | 17 |
| `vllm/compilation/` | 47 | `torch.compile` 接入、分段图、CUDA Graph | 14 |
| `vllm/utils/` | 46 | 平台/内存/张量/序列化工具 | — |
| `vllm/reasoning/` | 44 | 推理内容（thinking）解析 | 17 |
| `vllm/lora/` | 44 | LoRA 适配器 | 18 |
| `vllm/multimodal/` | 39 | 多模态预处理与缓存 | 18 |
| `vllm/config/` | 39 | 全部配置 dataclass（`VllmConfig` 及子配置） | 5 |
| `vllm/renderers/` | 29 | chat template 与输入渲染 | 6、17 |
| `vllm/kernels/` | 22 | Triton/aiter/helion kernel 的 Python 封装 | 13 |
| `vllm/ir/` | 8 | 自定义算子的 IR 与注册 | 13 |
| `vllm/engine/` | 5 | 对外门面与 `arg_utils`（CLI 参数） | 5 |
| `vllm/platforms/` | 9 | CUDA/ROCm/CPU/TPU/XPU 适配 | 11 |

三张"第一次打开就会踩"的清单：

- `vllm/model_executor/models/`：291 个平铺文件，**不要从第一个读**。从注册表反查：
  `registry.py:1555` 的 `resolve_model_cls` 按架构名返回类，再打开那个文件。
- `vllm/models/`：每个族目录下有 `common/`、`nvidia/`、`amd/` 等平台子目录；先读
  `__init__.py` 找到导出的模型类，再进子目录。
- `vllm/utils/`、`vllm/kernels/`、`vllm/ir/`：无状态工具与封装，**不要通读**，
  读别的模块遇到再查。

几个容易忽略但很有信息量的点：

- `vllm/models/` 与 `vllm/model_executor/models/` **并存**。前者是新结构，一个模型
  族一个目录，内含 `common/`、`nvidia/`、`amd/` 等子目录；后者是老的平铺结构
  （291 个平铺 `.py`）。注册表里两种路径混着写：

  ```python
  "DeepseekV32ForCausalLM": (
      "vllm.models.deepseek_v32",
      "DeepseekV32ForCausalLM",
  ),
  "DeepseekV4ForCausalLM": ("vllm.models.deepseek_v4", "DeepseekV4ForCausalLM"),
  "BailingMoeForCausalLM": ("bailing_moe", "BailingMoeForCausalLM"),
  ```

  看到这种混写不要困惑：这是迁移进行中的地层。为什么迁：官方没有在仓库里写明
  动机（课程未找到 RFC），从目录形态推测是为按模型族拆 `CODEOWNERS`、按目录跑
  定向 CI，并给每族留出平台子目录（`common/`、`nvidia/`、`amd/`）。这一条是
  推测，判断"新老"请以注册表为准。

- `vllm/entrypoints/` 里有 `openai/`、`anthropic/`、`cohere/`、`grpc_server.py`、
  `mcp/`、`speech_to_text/` —— 说明"OpenAI 兼容"只是对外协议中的一种。
- `vllm/v1/` 里 `core/` 与 `engine/` 是两个不同的东西：`core/` 管"怎么调度、
  KV 怎么分块"，`engine/` 管"进程怎么跑、消息怎么传"。第 7、8、9 章分别对应它们。

## 四、`vllm/__init__.py`：惰性导入的边界

`vllm` 顶层 `__init__` 不在 import 时加载任何重模块。它只维护一张字符串映射表，
真正用到时才 import：

```python
MODULE_ATTRS = {
    "AsyncEngineArgs": ".engine.arg_utils:AsyncEngineArgs",
    "AsyncLLMEngine": ".engine.async_llm_engine:AsyncLLMEngine",
    "LLMEngine": ".engine.llm_engine:LLMEngine",
    "LLM": ".entrypoints.llm:LLM",
    ...
}

def __getattr__(name: str) -> typing.Any:
    from importlib import import_module

    if name in MODULE_ATTRS:
        module_name, attr_name = MODULE_ATTRS[name].split(":")
        module = import_module(module_name, __package__)
        return getattr(module, attr_name)
```

这样设计的原因很实际：`import vllm` 会被大量下游工具（包括模型库、评测框架）
无条件执行，如果顺手 import 了 torch、CUDA 扩展与整个引擎，启动时间和故障面都会
被放大。惰性导入把"拿到一个符号"和"初始化一个系统"分开了。

读源码时这也给了一个提示：**`vllm.LLM` 是入口，但它背后是一条很长的 import 链**。
第一次 `LLM(...)` 会花几秒，不是卡住了。

## 五、native 代码：CUDA/C++ 与 Rust

### 5.1 `csrc/`：性能热点的去处

```text
csrc/
  attention/         paged attention、MLA、各种 attention kernel 与绑定
  cache_kernels*.cu  KV cache 的读写/搬运 kernel（另有 nvfp4_kv_cache_kernels.cu）
  core/              只有公共头文件与工具（cuda_compat.h、registration.h 等），不含 kernel
  moe/               fused MoE 的 routing/GEMM 组合
  quantization/      FP8/INT4 等量化的 GEMM 与反量化
  cutlass_extensions/ CUTLASS 的定制扩展
  mamba/ gdn/        SSM / 线性注意力的 kernel
  rocm/              HIP 版本
  cpu/               CPU 后端的 kernel
```

这些源码通过 CMake 编成若干 Python 扩展模块，再由 `vllm/_custom_ops.py`、
`vllm/_aiter_ops.py` 之类的文件包装成 `torch.ops` 调用。**Python 侧只负责选
kernel 与传张量**，真正的性能在 `csrc/`。

### 5.2 `rust/`：北向前端的另一种语言选择

`rust/README.md` 写得很清楚：

```text
This is a Rust drop-in alternative frontend for vLLM. The current goal is to
rebuild the northbound serving layer in Rust while still talking to the core
Python vLLM engine process(es) via ZMQ over the existing engine boundary.
```

它的 crate 分层是 `vllm-rs`（CLI）→ `vllm-server`（axum HTTP）→ `vllm-chat`
（模板/解析）→ `vllm-text`（tokenizer）→ `vllm-llm`（token-in/token-out 门面）→
`vllm-engine-core-client`（ZMQ + MessagePack）。注意它复用了同一个引擎边界
（ZMQ），这意味着**前端换语言不需要动引擎**——这正是第 2 章要讲的"分层收益"。

默认构建不包含它，属于实验特性；读它可以对照理解"哪些逻辑属于前端"。

## 六、安装与构建：一次 `pip install` 发生了什么

`pyproject.toml` 的构建依赖说明了构建链的全貌：

```toml
[build-system]
requires = [
    "cmake>=3.26.1",
    "ninja",
    "packaging>=24.2",
    "setuptools>=77.0.3,<81.0.0",
    "setuptools-scm>=8.0",
    "setuptools-rust>=1.9.0",
    "torch == 2.14.0",
    "wheel",
    "jinja2",
]
build-backend = "setuptools.build_meta"
```

四个关键点：

1. **cmake + ninja**：`setup.py` 里的 `cmake_build_ext` 类接管扩展构建，按
   `VLLM_TARGET_DEVICE`（默认 `cuda`）选择目标平台（`CMakeLists.txt:33`）。
2. **setuptools-scm**：版本号来自 git tag/commit，这就是第 0 章 `"dev"` 的来源。
3. **setuptools-rust**：构建 `vllm/_rust_*.so`；`VLLM_USE_PRECOMPILED` 时可以跳过
   编译，直接用 wheel 里带好的 `.so`。
4. **torch == 2.14.0**：vLLM 与特定 torch 版本强绑定（自定义算子依赖 torch 的
   C++ ABI），这也是"装 vLLM 先对齐 torch"的原因。

产物形态：

```text
site-packages/vllm/
  *.py                  Python 源码
  _C.abi3.so            CMake 扩展（CUDA/HIP）
  _rust_*.so            Rust 组件
  vllm_flash_attn/      内置的 flash-attention 绑定
```

读源码时不需要构建。只有要改 kernel 或验证行为时才需要 `pip install -e .`
（首次编译可能几十分钟）。

## 七、版本演进在目录里留下的地层

读一个快速演进的仓库，最省力的方法是先认地层。vLLM 现在的地层大致是：

| 地层 | 痕迹 | 现状 |
|---|---|---|
| V0 引擎 | `vllm/core/`、`vllm/executor/`、`vllm/worker/` | **已删除**；`ls` 会报 no such file |
| V1 引擎 | `vllm/v1/core/`、`v1/engine/`、`v1/worker/`、`v1/executor/` | 唯一引擎实现 |
| 兼容别名 | `vllm/engine/llm_engine.py`（7 行）、`async_llm_engine.py`（7 行） | 只 re-export V1 类 |
| 老模型布局 | `vllm/model_executor/models/*.py`（292 个平铺文件） | 仍在服役 |
| 新模型布局 | `vllm/models/<family>/`（22 个族目录） | 新模型优先放这里 |
| 新前端 | `rust/` | 实验性，默认不构建 |

判断代码新旧的一个实用技巧：**看 import 路径**。`from vllm.model_executor.models.llama
import LlamaForCausalLM` 是老式；`from vllm.models.deepseek_v4 import ...` 是新式。
两者都能工作，因为注册表把它们统一成了 `(module, class)` 二元组。

## 八、测试与基准（选读）

> 本节与下一节没有依赖关系；只想找读码入口的话可以跳到第九节。

读源码时最容易被忽略的两个目录，其实是理解行为最快的入口：

```text
tests/                   2687 个 Python 文件
  v1/core/               调度、KV cache 的单测（策略、抢占、异步调度）
  v1/attention/          后端参数化测试（同一接口在不同后端上的行为）
  v1/e2e/                端到端生成正确性
  distributed/           多卡/多进程
  kernels/               算子级测试
benchmarks/              125 个脚本，`vllm bench` 的后端
  benchmark_latency.py   单请求延迟
  benchmark_throughput.py 离线吞吐
  benchmark_serving.py   在线服务（request rate / burstiness）
```

为什么值得先看测试：

1. **测试是行为的可执行规格**。比如"抢占后重算从 0 开始"，
   `tests/v1/core/test_prefix_caching.py` 里反复出现 `assert num_computed_tokens == 0`；
   而"前缀缓存能找回进度"是相邻用例里对命中块数的另一组断言——两条分开看，别当成一条。
2. **参数化测试暴露接口契约**。attention 后端的测试会列出每个后端必须满足的
   metadata 字段与输出形状，是第 13 章最好的对照表。
3. **benchmark 的默认参数决定数字的可比性**。第 20 章会讲为什么两个吞吐数字
   经常不可比。

读法建议：读完一章后，去对应测试目录 grep 本章的核心类名，看它被怎么构造、
断言了什么。这比再读一遍正文有效。

## 九、五条进入源码的路线

不要从"最底层"开始读。按目的选入口：

| 目的 | 入口（`文件:行`） | 下一步 |
|---|---|---|
| 离线批量推理怎么跑 | `vllm/entrypoints/llm.py:63`（`class LLM`）→ `vllm/entrypoints/llm.py:442`（`generate`） | 第 3、7 章 |
| 在线服务怎么起 | `vllm/entrypoints/cli/serve.py:49`（`ServeSubcommand`）→ launcher | 第 4、7 章 |
| 一次 step 里发生了什么 | `vllm/v1/engine/core.py:710`（`EngineCore.step`） | 第 7、8 章 |
| 一个请求怎么被调度 | `vllm/v1/core/sched/scheduler.py:732`（`schedule`） | 第 8、9 章 |
| 一次 forward 怎么执行 | `vllm/v1/worker/gpu/model_runner.py:1865`（`execute_model`） | 第 12、13 章 |

读一个类之前，先执行两步：

```bash
grep -rn "class LLM\b" vllm/entrypoints/llm.py            # 确认定义位置
grep -rn "LLM(" vllm/ --include=*.py | grep -v "def \|class " | head
```

第二步（找调用者）通常比第一步更有信息量：谁构造了 `LLM`、传了什么配置，
决定了你接下来该读哪条路径。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `pyproject.toml` | — | 构建系统、依赖、入口点（第 1—13 行、34 行、42—43 行） |
| `vllm/__init__.py` | ~110 行 | 惰性导出的映射表与 `__getattr__` |
| `vllm/model_executor/models/registry.py` | 1600+ 行 | 架构名 → (模块, 类)；混合新旧两种路径 |
| `vllm/engine/llm_engine.py` | 7 行 | V0 名称对 V1 类的别名 |
| `vllm/entrypoints/llm.py` | 948 行 | 离线入口 `LLM` |
| `setup.py` | 1770 行 | `cmake_build_ext` 与 Rust 构建集成（读 `cmake_build_ext` 即可，其余可跳） |
| `CMakeLists.txt` | 1970 行 | 扩展目标与平台开关 |
| `rust/README.md` | 60+ 行 | Rust 前端的分层与定位 |
| `docs/design/arch_overview.md` | 352 行 | 进程模型与引擎总览 |

## 常见误读

**误读 1：`vllm/models/` 是"模型定义"，`vllm/model_executor/models/` 是"模型执行"。**
实际：两者都是模型定义，只是布局不同。`model_executor/` 是整个执行骨架包（含
layers、quantization、model_loader），它的 `models/` 子目录是老式平铺的模型实现；
`vllm/models/` 是新式的按族分目录。

**误读 2：`import vllm` 会加载全部代码。**
实际：顶层 `__init__` 只建了一张字符串映射；真正的 import 发生在首次访问属性时。

**误读 3：Rust 前端意味着"引擎也搬到 Rust 了"。**
实际：Rust 只重写了北向（协议/模板/tokenize），引擎仍通过 ZMQ 与 Python 进程通信。

**误读 4：`pip install vllm` 能拿到全部源码。**
实际：wheel 里没有 `csrc/`、`tests/`、`docs/design/`，也没有 git 历史。

**误读 5：`vllm/v1/` 是"版本 1"，所以还有 `vllm/v2/`。**
实际：没有 `v2`；V1 指的是"第二代引擎设计"，当前仍在 `v1/` 下迭代。

## 自测

**1.** 为什么 `vllm/__init__.py` 要写 `MODULE_ATTRS` 而不是直接 `from ... import LLM`？

<details><summary>参考答案</summary>

因为 `import vllm` 会被大量下游无条件执行。直接 import 会把 torch、CUDA 扩展、
整个引擎都拉起来，抬高启动时间与故障面。字符串映射 + `__getattr__` 让符号只在
真正被访问时加载。

</details>

**2.** 你要找"MLA 的 attention kernel 实现在哪"，应该去哪个目录？为什么不是
`vllm/v1/attention/`？

<details><summary>参考答案</summary>

先看 `csrc/attention/`（kernel 的 C++/CUDA 实现）；`vllm/v1/attention/backends/`
是 Python 侧的后端选择、metadata 构造与调用封装，本身不实现 kernel。两个目录要
配合读（第 13 章）。

</details>

**3.** 一个模型同时出现在 `vllm/models/` 与 `vllm/model_executor/models/` 的
注册表条目里，运行时会冲突吗？

<details><summary>参考答案</summary>

不会。注册表的键是架构名（如 `DeepseekV4ForCausalLM`），值是唯一的 `(模块, 类)`。
新式路径写全 `vllm.models.xxx`，老式路径写模块短名，解析时统一到同一个类上。

</details>

**4.** 构建时 `VLLM_TARGET_DEVICE` 起什么作用？在哪定义？

<details><summary>参考答案</summary>

它选择编译哪套后端（cuda/rocm/cpu/xpu/tpu）。定义在 `CMakeLists.txt` 第 33 行的
cache 变量，`setup.py` 的 `cmake_build_ext` 把它传给 CMake。

</details>

**5.** 想确认"这个仓库里已经没有 V0 引擎"，用一条命令怎么验证？

<details><summary>参考答案</summary>

`ls vllm/core vllm/executor vllm/worker` 会报 no such file；同时
`cat vllm/engine/llm_engine.py` 只有别名。两者结合即可确认实现已迁走。

</details>

**6.** 为什么说"解决吞吐问题时先判断瓶颈在 Python 还是 native"？

<details><summary>参考答案</summary>

Python 侧有调度、采样、序列化、进程通信等大量 CPU 工作，native 侧是 attention/GEMM/
通信。两者的优化手段完全不同（前者靠 CUDA Graph、异步调度、减少拷贝；后者靠
kernel 与并行），判断错方向会白改。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`：进程模型、入口、调度总览的官方版本。
- `docs/design/multiprocessing.md`：为什么不共享内存、为什么用 ZMQ。
- `docs/contributing/`：构建环境、测试组织与 PR 规范。
- `rust/README.md`：Rust 前端的 crate 分层。
- 下一章：[第 2 章 架构亮点](../02-architecture-highlights/README.md)。
