# vLLM 源码解读课程目录

本课程只读**源码**，不读二手笔记。所有章节锚定同一份源码基线：

| 基线项 | 值 |
|---|---|
| commit | `607c592b7ac680f7693fbc392e2dbd9b23a495f2` |
| 日期 | 2026-11-30（main 分支） |
| 发布线 | PyPI `vllm 0.34.0` 之后的开发版 |
| 构建依赖 | `torch==2.14.0`、Python `>=3.11,<3.15` |
| 源码副本 | `/home/zhaochen/learning/.vllm-src`（可用 `VLLM_SRC` 覆盖） |

完整说明与复现命令见 [项目 README 的"源码基线"一节](../README.md#源码基线source-baseline)。

阅读顺序是**自顶向下**：先用四章建立全局地图与端到端时序，再沿一条请求的
真实路径（HTTP → 输入处理 → 引擎核心 → 调度 → KV cache → 执行 → 输出）逐层
下钻，最后读模型层、高级特性与运维工具。

## 怎么用这套课

- 第 0 章告诉你源码怎么放、版本怎么锚、引用怎么核对。
- 每一章都是自包含的讲义：术语表 → 模块总览 → 数据结构 → 主流程 → 实现细节 →
  边界与错误路径 → 源码坐标 → 常见误读 → 自测。
- 每章末尾的"源码坐标"表可以直接当导航用；改版本后运行
  `python3 tools/check_refs.py` 检查哪些坐标漂移了。

## 第一部分 · 全局视角

### 0. [阅读指南：版本锚定、源码地图与读码方法](00-reading-guide/README.md)

源码怎么放、commit 怎么锚、`文件:行` 引用怎么复核、本课程的四条读码方法
（入口反查、数据结构优先、时序图、边界穷举）、以及 vLLM 与你熟悉的
`transformers` 推理脚本在结构上的根本差别。

### 1. [项目全景：定位、仓库地图与工程骨架](01-project-map/README.md)

vLLM 解决什么问题；`vllm/` 下 20 多个子包各自负责什么；`csrc/`、`rust/`、
`cmake/`、`tests/`、`benchmarks/` 的角色；一次 `pip install` 背后编译了哪些
扩展；版本演进（V0 引擎 → V1 引擎）留下的目录痕迹；从哪里开始读最省力。

### 2. [架构亮点：V1 的分层、进程模型与六个关键设计](02-architecture-highlights/README.md)

为什么要把系统拆成 API server / engine core / worker 三类进程；为什么调度
是"token 预算"而不是"prefill 阶段 + decode 阶段"；PagedAttention 到底解决
什么；前缀缓存为什么能免费加速；异步调度与 CUDA Graph 各优化掉哪一段
CPU/GPU 空转；以及这些设计分别在源码里的落点（指向后续章节）。

### 3. [一次请求的完整旅程（端到端时序）](03-request-lifecycle/README.md)

从 `POST /v1/chat/completions` 进来到 SSE 最后一个 `data: [DONE]`，把
协议解析、tokenize、`EngineCoreRequest` 构造、ZMQ 通信、调度、KV 分配、
model runner、采样、detokenize、流式回包串成一条线。本章只给"主干和接口"，
每一站的内部实现留给后续章节。

## 第二部分 · 服务与输入

### 4. [OpenAI 兼容服务层](04-openai-server/README.md)

`vllm serve` 启动了什么；FastAPI 应用如何装配（路由、生命周期、中间件、
鉴权、CORS）；`chat/completion/responses` 三套协议模型与适配层；
流式响应的生成器如何把引擎增量转成 SSE；错误码与 `finish_reason` 的映射；
batch serving 与 `--api-server-count` 多进程。

### 5. [配置系统：VllmConfig、EngineArgs 与 CLI](05-config-system/README.md)

`VllmConfig` 为什么被当作"引擎级全局状态"；30 多个子配置的职责边界；
`EngineArgs` → `VllmConfig` 的转换与校验；`--flag` / 环境变量 / 配置哈希
（prefix cache 与编译缓存的键）之间的关系；`-cc` 之类的简写如何展开。

### 6. [输入处理：从协议对象到调度请求](06-input-processing/README.md)

`InputProcessor` 的职责链：prompt/token 互转、chat template 渲染、
多模态占位符、`SamplingParams` 校验、`Request` 的构造与初始状态；
tokenizer 缓存与 `transformers_utils`；引擎侧 `Request` 与调度器
`Request` 的字段差异。

## 第三部分 · 引擎核心

### 7. [EngineCore 进程模型与前后端通信](07-engine-core/README.md)

`EngineCore` 的构造与初始化顺序（设备、KV cache、warmup）；`step()` 循环；
`core_client` 的 ZMQ 通道与 `EngineCoreProc`；`AsyncLLM` 如何把异步请求
投递给引擎核心并回收增量；`step_with_batch_queue` / DP 协调 / 暂停与睡眠
（`sleep`、`wake_up`）的实现。

### 8. [调度器与请求生命周期](08-scheduler/README.md)

token 预算调度：`Scheduler.schedule()` 的每一步；running / waiting /
skipped 三队列；抢占策略（FCFS 与 priority）与重算语义；`SchedulerOutput`
里 KV 分配、token 分配、`num_scheduled_tokens` 的编码；异步调度器
（`AsyncScheduler`）如何用占位 token 重叠 CPU 与 GPU。

### 9. [KV cache、PagedAttention 与前缀缓存](09-kv-cache/README.md)

块池（`BlockPool`）、`KVCacheManager`、`SingleTypeKVCacheManager`、
`KVCacheCoordinator` 的分工；block table 与 slot 映射；前缀缓存的哈希链与
命中判定；KV cache 容量估算与 `kv_cache_planning`；混合模型（MLA / Mamba /
滑动窗口）如何处理多种 KV 结构；显存不足时的分配失败路径。

### 10. [输出处理、反分词与流式返回](10-output-processing/README.md)

`EngineCoreOutputs` → `RequestOutput` 的转换；`OutputProcessor` 里
stop string / stop token / max_tokens / 增量文本的判定顺序；
`Detokenizer` 的增量解码与乱码规避；logprobs、prompt logprobs 的组装；
`RequestOutputKind`（cumulative / delta / final_only）与中断语义。

## 第四部分 · 执行与算子

### 11. [Executor、Worker 与分布式并行](11-executor-worker/README.md)

`Executor` 抽象与 `UniProcExecutor` / `MultiprocExecutor` / Ray 实现；
worker 的启动、握手与 `execute_model` RPC；TP/PP/DP/EP 的进程组与
`parallel_state`；`gpu_worker` 的显存剖析、KV cache 初始化与 `warm_up`；
worker 挂掉时引擎如何感知。

### 12. [GPU ModelRunner 与一次 forward](12-model-runner/README.md)

`GPUModelRunner.execute_model` 的完整路径：`InputBatch` 的字段与
行压缩、attention metadata 的构造、block table 下发、
`forward_context`、按 `num_scheduled_tokens` 切分、采样、返回
`ModelRunnerOutput`；CUDA Graph 的接入点；ubatching（微批）与 DP 同步。

### 13. [Attention 后端与自定义算子](13-attention-backends/README.md)

`Attention` 抽象层与 `AttentionBackend` 的接口契约（metadata、impl、
builder）；`selector` 如何按平台/模型/量化选后端；FlashAttention、
FlashInfer、Triton、MLA 后端的差异与适用条件；`csrc/attention` 下的
kernel 与 Python 侧的绑定；自定义算子的注册（`custom_op`、`ir`）。

### 14. [torch.compile 与 CUDA Graph](14-compile-cudagraph/README.md)

为什么要编译：Python 开销与 kernel launch；`CompilationConfig` 的等级；
分段图（piecewise）如何把 attention 等动态算子排除在编译图外；
`compiler_interface` / `backends` / `passes` 的插件化；CUDA Graph 的
捕获、复用与 padding 策略；编译缓存与 `codegen`；调试手段。

## 第五部分 · 模型与高级特性

### 15. [模型层：线性层、量化与 MoE](15-model-layers/README.md)

`model_executor/models` 的注册与 `__init__(*, vllm_config, prefix)` 约定；
`LinearBase` 与各种 linear 实现的分派；量化配置如何一路传到 layer
（`quant_config`、`marlin`、`compressed-tensors`）；MoE 的
`FusedMoEFactory` / `MoERunner` 与 modular kernel（本版本已无 `FusedMoE` 类）；权重加载与 `prefix` 命名。

### 16. [投机解码](16-speculative-decoding/README.md)

草稿-验证框架：`SpeculativeConfig` 的方法枚举（n-gram / EAGLE / MTP /
DFlash…）；draft 模型与 target 模型的 KV 交互；验证所需的元数据（本版本由 `InputBatch`
承载，而不是旧的 `SpecDecodeMetadata`）与验证 kernel；接受率的统计与自适应；拒收后的回滚。

### 17. [结构化输出与解析器族](17-structured-output/README.md)

`StructuredOutputsConfig` 与三种后端（xgrammar / guidance / outlines）的
接入点；`StructuredOutputManager` 如何在采样前施加 bitmask；工具调用
解析（`tool_parsers`）、推理内容解析（`reasoning`）、chat template 渲染
（`renderers`）与 `parser` 子包的关系。

## 第六部分 · 部署运维与工程

### 18. [LoRA 与多模态](18-lora-multimodal/README.md)

LoRA 的请求级适配器管理（`LoRARequest`、resolver 插件、显存池化）；
多模态输入的预处理流水线（processor、encoder cache、`mm` 相关
budget 计算）；encoder 的独立执行与 CUDA Graph；多模态请求在调度器中的
额外约束。

### 19. [分离式 P/D、KV 连接器与容错](19-disaggregated-kv/README.md)

为什么要拆 prefill 与 decode；`kv_transfer` 的 connector 抽象与
NIXL / mooncake 实现；KV 缓存离载（offload）与分层存储；故障容错
（`fault_tolerance`、checkpoint executor）与弹性扩缩容；权重传输。

### 20. [性能剖析、基准与可观测性](20-performance-observability/README.md)

`v1/metrics` 的指标定义与暴露路径；`docs/design/metrics.md` 的指标语义；
`benchmarks/` 与 `vllm bench` 的用法与读数；profiler 接入（torch profiler /
nsys / 自定义 trace）；如何定位"吞吐低/延迟高/显存爆"的常见成因；
性能回归测试与 CI 基准。

## 附录

- [术语表（全课程统一）](../notes/glossary.md)：200 条左右，按主题分组。
- [源码坐标地图](../docs/source-map.md)：模块 ↔ 路径 ↔ 关键类。
- [写作规范](../docs/course-style.md)：本课程的结构与引用规则。
