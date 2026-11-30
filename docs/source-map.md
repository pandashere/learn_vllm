# 源码坐标地图

本课程所有引用锚定在同一份源码副本上：

| 项 | 值 |
|---|---|
| 路径 | `/home/zhaochen/learning/.vllm-src` |
| commit | `607c592b7ac680f7693fbc392e2dbd9b23a495f2` |
| commit 日期 | 2026-11-30 |
| 分支 | `main`（shallow clone，depth=1） |
| 对应发布线 | PyPI `vllm 0.34.0` 之后的开发版 |
| Python | `>=3.11,<3.15`（`pyproject.toml`） |
| torch 构建依赖 | `torch==2.14.0`（`pyproject.toml` 的 `[build-system]`） |
| 规模 | 3740 个 `.py`，约 147.6 万行；`csrc/` 下 293 个 `.cu/.cuh/.cpp` |

更换版本后，先跑 `python3 tools/check_refs.py`（全课程）或
`python3 tools/check_refs.py lessons/09-kv-cache/README.md`（单章），
它会逐条校验正文里的 `路径:行` 引用是否仍然存在且行号在文件范围内。
行号漂移但文件还在时，按类名 / 函数名重新定位即可，这就是"相近版本可兼容"的做法。

## 一、顶层目录

| 目录 | 作用 |
|---|---|
| `vllm/` | 主 Python 包（引擎、模型、入口、分布式、编译…） |
| `csrc/` | CUDA / HIP / C++ 扩展：attention、cache、moe、quant、custom all-reduce 等 |
| `cmake/` | 扩展构建脚本（CUDA/HIP 双栈、外部工程、hipify） |
| `rust/` | Rust 组件（Cargo workspace，生成 `vllm._rust` 之类扩展，供 tokenizer/工具链使用） |
| `tests/` | 单测 + 分布式 + 端到端（`tests/v1`、`tests/distributed`…） |
| `benchmarks/` | 吞吐/延迟基准脚本，`vllm bench` 的后端 |
| `docs/` | 官方文档；`docs/design/` 是架构设计文档（本课程重要的第二手材料） |
| `examples/` | 用法示例（offline、online、disaggregated…） |
| `requirements/` | 分平台依赖（cuda/rocm/cpu/tpu…） |

## 二、`vllm/` 子包

文件数来自 `find vllm/<pkg> -name '*.py' | wc -l`，用于判断"哪个体量大"。

| 子包 | 文件数 | 职责 |
|---|---|---|
| `vllm/models/` | 1160 | 模型定义（按模型族分目录） |
| `vllm/model_executor/` | 895 | 模型执行骨架：layers、quantization、fused_moe、model_loader、warmup |
| `vllm/v1/` | 498 | V1 引擎：core（调度/KV）、engine（核心循环/通信）、worker、executor、attention、spec_decode |
| `vllm/entrypoints/` | 249 | LLM 类、CLI、OpenAI/gRPC 服务、launcher、协议解析 |
| `vllm/distributed/` | 240 | 并行状态、通信算子、device communicator、KV transfer、EPLB |
| `vllm/transformers_utils/` | 97 | HF 配置/tokenizer/权重适配 |
| `vllm/tool_parsers/` | 63 | 工具调用解析器（按模型族） |
| `vllm/parser/` | 49 | 通用 parser 框架（chat parsing / engine） |
| `vllm/compilation/` | 47 | torch.compile 接入、piecewise 图、CUDA Graph、passes |
| `vllm/utils/` | 46 | 平台、内存、张量、序列化等工具 |
| `vllm/reasoning/` | 44 | 推理内容（thinking）解析 |
| `vllm/lora/` | 44 | LoRA 适配器加载与管理 |
| `vllm/multimodal/` | 39 | 多模态预处理与缓存 |
| `vllm/config/` | 39 | 全部配置 dataclass（`VllmConfig` 及其子配置） |
| `vllm/renderers/` | 29 | chat template / 输入渲染 |
| `vllm/kernels/` | 22 | Python 侧 kernel 封装（triton / aiter / helion） |
| `vllm/ir/` | 8 | 自定义算子的 IR 与注册（`op.py`、`ops/`） |
| `vllm/engine/` | 5 | 对外 `LLMEngine` 门面与 `arg_utils`（CLI 参数） |
| `vllm/platforms/` | 9 | CUDA / ROCm / CPU / TPU / XPU 平台适配 |

## 三、进程模型（来自 `docs/design/arch_overview.md`）

| 进程 | 数量 | 代码 |
|---|---|---|
| API server | 默认 = DP，可用 `--api-server-count` 覆盖 | `vllm/entrypoints/launchers/api_server`、`vllm/v1/utils.py` |
| Engine core | = DP | `vllm/v1/engine/core.py`、`vllm/v1/engine/utils.py` |
| GPU worker | = DP × PP × TP（每 GPU 一个） | `vllm/v1/executor/multiproc_executor.py`、`vllm/v1/worker/gpu_worker.py` |
| DP coordinator | DP>1 时 1 个 | `vllm/v1/engine/coordinator.py` |

单机 4 卡 TP=4：1 API server + 1 engine core + 4 worker = 6 个进程。

## 四、一条请求的主干（第 3 章要展开）

```text
HTTP  ─► entrypoints/openai/api_server.py
      ─► entrypoints/openai/chat_completion/serving.py
      ─► entrypoints/openai/chat_completion/protocol.py   (协议 → 内部请求)
      ─► v1/engine/async_llm.py  (AsyncLLM.generate)
      ─► v1/engine/input_processor.py  (tokenize / mm / SamplingParams)
      ─► v1/request.py  Request
      ─► [ZMQ] v1/engine/core_client.py ─► v1/engine/core.py (EngineCore.step)
      ─► v1/core/sched/scheduler.py  schedule()
      ─► v1/core/kv_cache_manager.py  allocate_slots()
      ─► v1/executor/abstract.py → v1/worker/gpu_worker.py
      ─► v1/worker/gpu/model_runner.py  execute_model()
      ─► v1/worker/gpu/sample/sampler.py
      ─► v1/engine/output_processor.py → v1/engine/detokenizer.py
      ─► v1/outputs.py  RequestOutput → SSE
```

## 五、各章主入口

| 章 | 主入口文件 |
|---|---|
| 3 | `vllm/entrypoints/openai/api_server.py`、`vllm/v1/engine/async_llm.py`、`vllm/v1/engine/core.py` |
| 4 | `vllm/entrypoints/openai/`（`chat_completion/`、`completion/`、`responses/`、`models/`）、`vllm/entrypoints/launchers/` |
| 5 | `vllm/config/vllm.py`、`vllm/config/*.py`、`vllm/engine/arg_utils.py`、`vllm/entrypoints/cli/main.py` |
| 6 | `vllm/v1/engine/input_processor.py`、`vllm/v1/request.py`、`vllm/renderers/`、`vllm/transformers_utils/` |
| 7 | `vllm/v1/engine/core.py`、`core_client.py`、`async_llm.py`、`llm_engine.py`、`coordinator.py`、`utils.py` |
| 8 | `vllm/v1/core/sched/scheduler.py`、`async_scheduler.py`、`request_queue.py`、`output.py`、`interface.py` |
| 9 | `vllm/v1/core/block_pool.py`、`kv_cache_manager.py`、`single_type_kv_cache_manager.py`、`kv_cache_coordinator.py`、`kv_cache_planning.py`、`kv_cache_utils.py` |
| 10 | `vllm/v1/engine/output_processor.py`、`detokenizer.py`、`v1/engine/logprobs.py`、`v1/outputs.py` |
| 11 | `vllm/v1/executor/*.py`、`vllm/v1/worker/gpu_worker.py`、`worker_base.py`、`vllm/distributed/parallel_state.py`、`device_communicators/` |
| 12 | `vllm/v1/worker/gpu/model_runner.py`、`input_batch.py`、`attn_utils.py`、`cudagraph_utils.py`、`block_table.py` |
| 13 | `vllm/v1/attention/backend.py`、`selector.py`、`backends/*.py`、`vllm/model_executor/layers/attention/`、`csrc/attention/` |
| 14 | `vllm/compilation/*.py`、`vllm/config/compilation.py`、`docs/design/torch_compile.md`、`docs/design/cuda_graphs.md` |
| 15 | `vllm/model_executor/models/`、`layers/linear.py`、`layers/quantization/`、`layers/fused_moe/`、`model_loader/` |
| 16 | `vllm/config/speculative.py`、`vllm/v1/worker/gpu/spec_decode/`、`vllm/model_executor/models/*eagle*`、`vllm/v1/spec_decode/` |
| 17 | `vllm/v1/structured_output/`、`vllm/parser/`、`vllm/tool_parsers/`、`vllm/reasoning/`、`vllm/renderers/` |
| 18 | `vllm/lora/`、`vllm/multimodal/`、`vllm/v1/worker/gpu/mm/`、`vllm/config/multimodal.py` |
| 19 | `vllm/distributed/kv_transfer/`、`vllm/v1/kv_offload/`、`vllm/v1/fault_tolerance/`、`vllm/entrypoints/serve/`（disagg） |
| 20 | `vllm/v1/metrics/`、`vllm/v1/worker/gpu/metrics/`、`benchmarks/`、`vllm/benchmarks/`、`docs/design/metrics.md` |

## 六、官方设计文档索引（`docs/design/`）

优先读这些，它们讲"为什么"，源码讲"怎么做"：

`arch_overview.md`（进程与调度总览）、`paged_attention.md`、`prefix_caching.md`、
`hybrid_kv_cache_manager.md`、`multiprocessing.md`、`model_runner_v2.md`、
`torch_compile.md`、`cuda_graphs.md`、`attention_backends.md`、`custom_op.md`、
`vllm_ir.md`、`fusions.md`、`fused_moe_modular_kernel.md`、`moe_kernel_features.md`、
`quantization`（见 `docs/features/quantization/`）、`metrics.md`、`plugin_system.md`、
`nixl_kv_push_connector.md`、`shm_tensor_arena.md`、`optimization_levels.md`。
