# 源码勘误与"旧认知 vs 当前实现"

写课程过程中发现的、与网上多数文章或旧版本印象不一致的地方。每条都给出可复核的
坐标（锚定 commit `607c592b`）。这些不是花边，它们直接影响你该去哪个文件读实现。

## 1. `vllm/entrypoints/openai/api_server.py` 已经是废弃兼容层

`vllm/entrypoints/openai/api_server.py` 只有 59 行，开头 `warnings.warn(...)`，
把 `vllm/entrypoints/launchers/` 里的 `run_server`、`build_app`、
`register_api_routers` 等重新导出，并声明"v0.37.0 会删除本文件"。

影响：读"服务怎么装配"要去 `vllm/entrypoints/launchers/api_server/entry.py`、
`launchers/app.py`、`launchers/api_server/routers.py`。"api_server.py 里有
`build_app`" 这类结论在当前版本是错的。

## 2. `docs/design/paged_attention.md` 是历史文档

该文档开头即有 `!!! warning`："This is a historical document based on the original
paper... It no longer describes the code used in vLLM today."，并明确指出
`csrc/attention/attention_kernels.cu` 已不存在；分页 attention 现在由各 attention
后端（如 `TritonAttentionImpl`）直接消费调度器 KV 管理器产出的 block table，
`vllm/v1/attention/ops/paged_attn.py` 只提供 `split_kv_cache`、
`write_to_paged_cache` 这类布局辅助函数。

影响：想读"PagedAttention kernel"的人会扑空。要读的是
`vllm/v1/core/`（分配）+ `vllm/v1/attention/backends/`（消费）。

## 3. V0 引擎的实现已从主线删除

`vllm/core/`、`vllm/executor/`、`vllm/worker/` 都不存在；`vllm/engine/llm_engine.py`
与 `vllm/engine/async_llm_engine.py` 各只有 7 行，是 `vllm.v1.*` 类的别名。

影响：任何"V0 的 `Scheduler` / `BlockSpaceManager`"的文章都不能直接套用；V1 的
调度器在 `vllm/v1/core/sched/scheduler.py`，KV 在 `vllm/v1/core/`。

## 4. 采样器在 worker 侧，不在 `vllm/v1/sample/`

`vllm/v1/sample/` 只剩 `ops/`（`topk_topp_sampler.py` 等）；真正的采样入口是
`vllm/v1/worker/gpu/sample/sampler.py`（GPU）与 `vllm/v1/worker/cpu/sampler.py`。
采样与 logits 处理被拆到 `gpu/sample/` 下的多个小模块（penalties、logit_bias、
min_p、thinking_budget、watermark…）。

影响：找"temperature/top_p 在哪生效"要去 worker 的 sample 目录；找"采样在哪个
进程"答案是 worker 进程，不是 engine core。

## 5. 投机解码的实现在 worker，配置在 config

`vllm/v1/spec_decode/` 只剩 `dynamic/`；草稿生成/验证的主体在
`vllm/v1/worker/gpu/spec_decode/`（含 `eagle/`、`dflash/`、`dspark/` 等），
`vllm/config/speculative.py` 只负责配置与预算（如
`max_num_new_slots_for_drafting`）。

影响：读"EAGLE 怎么跑"应当从 worker 的 spec_decode 目录入手，再看调度器如何把
`num_spec_tokens` 编进预算。

## 6. 模型代码正在从平铺迁移到按族目录

`vllm/model_executor/models/` 有 292 个平铺文件，`vllm/models/` 有 22 个族目录
（`deepseek_v4/`、`qwen3_5/`、`kimi_k3/`…）。注册表里两种路径混写：

```python
"DeepseekV4ForCausalLM": ("vllm.models.deepseek_v4", "DeepseekV4ForCausalLM"),
"BailingMoeForCausalLM": ("bailing_moe", "BailingMoeForCausalLM"),
```

影响：`ModelRegistry` 的键是架构名，值是 `(模块, 类)`；不要按目录名推断"新/旧"，
以注册表为准。新模型优先去 `vllm/models/` 找。

## 7. `max_concurrent_batches` 不由 PP 单独决定

`vllm/config/vllm.py:653-662`：`max_concurrent_batches` = `pp_size`，但当异步调度
开启时变成 `pp_size + async_scheduling_depth - 1`。也就是说异步调度会额外占用
batch 槽位，而不只是"让 CPU 先跑"。

影响：调 `--async-scheduling-depth` 会改变显存/调度行为，不只是延迟优化。

## 8. `--api-server-count` 的默认值是推出来的，且对 Rust 前端无效

`vllm/entrypoints/cli/serve.py:108-131`：多端口/外部 LB/Rust 前端时默认 1；hybrid
LB 时取本地 DP 大小；否则等于 DP 大小。使用 Rust 前端时该参数被忽略并打 warning。

影响：看到"默认等于 DP"的说法要补上这些分支；部署多 API server 前先确认 LB 模式。

## 9. 配置哈希只对"编译因子"取哈希

`vllm/config/utils.py:228-231` 的 `hash_config()` =
`hash_factors(config.compile_factors())`；`compile_factors` 在
`vllm/config/vllm.py:561`。它不是对整个 `VllmConfig` 做哈希，因此"改一个与图无关的
字段不会让编译缓存失效"。

影响：排查"改了参数但缓存没刷新"时，先看该字段是否在 `compile_factors` 里。

## 10. 前缀缓存的哈希包含父哈希与额外键

`docs/design/prefix_caching.md` 明确：块哈希 = `hash(父哈希, 本块 token, 额外键)`，
额外键包括 LoRA id、多模态输入哈希、cache salt；v0.11 起默认算法是 `sha256`，
可通过 `--prefix-caching-hash-algo` 选择 `sha256_cbor` 等。

影响："相同 token 的块一定能共享"是错的：LoRA/多模态/salt 不同则哈希不同；
跨进程/跨租户共享要先统一算法。

## 11. `_version.py` 缺失时版本号是 `"dev"`

`vllm/version.py` 在 import `_version` 失败时 `warnings.warn` 并回退
`__version__ = "dev"`；`_version.py` 由 setuptools-scm 在构建时生成。

影响：直接 clone 的源码树里 `vllm.__version__ == "dev"`，判断版本用 `git log -1`。

## 12. Rust 前端是"换前端、不换引擎"

`rust/README.md`：Rust 侧重写北向（HTTP、模板、tokenize），通过 ZMQ 与 Python
引擎进程通信；Python 仍负责进程启动与引擎边界。

影响：不要把 `rust/` 当成"vLLM 用 Rust 重写了"。它验证的是第 2 章说的分层收益：
引擎边界（ZMQ + msgpack）一旦稳定，前端语言可替换。

## 13. `InputBatch.prune()` / `condense()` 在当前版本不存在

`vllm/v1/worker/gpu/input_batch.py` 里 `InputBatch` 没有 `prune`、`condense`
这两个方法；`grep -rn "def prune" vllm/` 无命中。第 12 章据此改写了"请求结束时
如何从批次里摘除"的实现（靠每步重建 `InputBatch` 的状态，而不是原地压缩）。

影响：网上大量"prune 后 condense 压实张量"的描述来自更早的版本；照抄会把读者
引到一个不存在的函数。

## 14. `SpecDecodeMetadata` 不再作为独立结构存在

当前版本把投机解码所需的元数据并入 `InputBatch`（`vllm/v1/worker/gpu/input_batch.py`）
与 `SchedulerOutput.scheduled_spec_decode_tokens`；`vllm/v1/spec_decode/` 只剩
`dynamic/`。第 16 章因此用"本版本由 `InputBatch` 承载"来替代旧名字。

影响：读到旧文章里的 `SpecDecodeMetadata` 时，要按"输入批次里的投机字段"去理解。

## 15. KV transfer 的配置字段改名了

`KVTransferConfig`（`vllm/config/kv_transfer.py`）里没有 `kv_buffer_size`、
`kv_parallel_size`；现行字段是 `kv_buffer_device`（第 95 行）、`kv_port`
（第 104 行）、`kv_connector_extra_config`（第 107 行）。旧字段名来自 V0 时代的
配置。

影响：照着老教程写 `--kv-transfer-config '{"kv_buffer_size": ...}'` 会被忽略或报错；
以 `KVTransferConfig` 的字段为准。

## 16. `VLLM_TORCH_PROFILER_DIR` 已移除

当前版本没有这个环境变量；profiling 走 `--profiler-config.profiler=torch` +
`--profiler-config.torch_profiler_dir`，配合 `POST /start_profile`、`/stop_profile`。

影响：第 20 章的 profiling 一节按现行方式写，并把旧变量列进"常见误读"。

## 17. 指标日志间隔的文档与代码不一致

`docs/design/metrics.md` 说统计日志每 5 秒一次，代码实际由
`envs.VLLM_LOG_STATS_INTERVAL` 控制，默认 `10.0` 秒（`vllm/envs.py:48`）。

影响：以代码为准。这类"文档滞后于代码"的地方，本文档优先信源码，并在章节里
标注偏差，而不是悄悄二选一。

## 18. `LoRAConfig` 里没有 rank / alpha

`vllm/config/lora.py` 的 `LoRAConfig` 只有 `max_lora_rank` 这类"上界"字段；
每个适配器自己的 rank / alpha 来自 `adapter_config.json`，由
`vllm/lora/peft_helper.py` 的 `PEFTHelper` 读取。

影响：`LoRAConfig(max_lora_rank=..., r=8)` 这种写法不存在；调 LoRA 的"rank"是
适配器属性，"能开到多大"才是引擎配置。第 18 章把它列为常见误读 #1。

## 19. `FusedMoE` 类已拆成工厂 + runner

`vllm/model_executor/layers/fused_moe/` 的 `__all__` 里没有 `FusedMoE`，
`grep -rn "class FusedMoE\b" vllm/` 无命中；入口是 `FusedMoEFactory`、
`MoERunner`、`FusedMoEExpertsModular` 等。模型层构造 MoE 时走工厂，执行时有
独立的 runner 负责 prepare / expert / finalize 三段。

影响：`FusedMoE(...)` 这种旧写法在当前版本不成立；读 MoE 代码从
`fused_moe/__init__.py` 的导出表开始最省力（第 15 章）。

## 20. `allocate_slots()` 是"整笔成功或返回 None"，不做缩量分配

`vllm/v1/core/kv_cache_manager.py:428` 的 `allocate_slots` 在空闲块不够时直接
`return None`（例如 `full_sequence_must_fit` 下 `full_sequence_shortfall > 0`），
不会"先给一半块、剩下的下一步再说"。

影响：调度器的抢占算例不能写成"这个请求这一步只分到 647 个 token、块刚好够"——
请求要么整笔拿到它这次需要的块、要么分配失败进入抢占/排队。第 8 章的数字算例按
这个语义写过，才与代码一致。

## 21. prefill 步本身就会产出第 1 个 token

`Scheduler.update_from_output` 对 prefill 与 decode 一视同仁：拿到
`EngineCoreOutputs.new_token_ids` 后追加进请求（`scheduler.py:2550-2562`）。
所以"prompt 512 + 输出 64"在单步装得下 prompt 时是 **1 个 prefill + 63 个 decode
= 64 个调度步**，不是 65；把 prefill 当成"不产 token"会多算一步。

影响：第 3 章的端到端算例、第 10 章的 SSE 帧数、第 20 章的 TPOT 分母都依赖这个
语义。算例里要写明"prefill 步产出第一个 token"。

## 22. `-ac` 是 `--attention-config`，不是 `--compilation-config`

`vllm/engine/arg_utils.py:1930` 把 `"-ac"` 绑给 `--attention-config`；编译配置的
简写是 `-cc` / `-O`。两者都出现在启动命令里，极易看混。

影响：调 `mla_prefill_backend` 这类字段属于 `AttentionConfig`，要用 `-ac`；
`-cc` 管的是 `mode`、`cudagraph_mode`、`splitting_ops`。

## 23. EPD（分离式编码）传的是 embedding，不是 KV

`docs/features/disagg_encoder.md` 与 `vllm/distributed/ec_transfer/`：
disaggregated encoder 把视觉塔单独跑成一个实例（`--mm-encoder-only`），
两个阶段之间传的是 **encoder 输出（embedding / mm kwargs）**，由 EC connector
搬运；这与第 19 章的 KV connector 是两套接口、两种载荷。

影响：不要把"分离式 P/D 的 KV 传输"和"分离式 encoder 的 embedding 传输"混成
同一个 connector；看配置字段时先分清 `kv_transfer_config` 与 EC 相关的路径。
