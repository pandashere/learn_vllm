# vLLM 源码解读课程 · 统一术语表

按主题分 10 组；组内顺序是"从外到内"——先是你从 HTTP、CLI 或配置文件能直接摸到的东西，
再是引擎内部的对象，最后是 kernel 与计算图。

**怎么用**

- 查词两条路：中文名查下面目录；英文名 / 缩写直接翻文末「英文名 / 缩写 → 词条」反查表
  （`lease`、`kv_role`、`slot`、`rank`、`tier` 这类词都能命中）。
- 与每章「术语先行」的关系：那张表只收本章要用的 8—15 条。**跨章反复出现的词本表都有**
  （第 18—20 章术语先行的 24 条已全部收进来）；只在某一章出现一次的细粒度词（如
  `BatchExecutionDescriptor`、`DeltaMessage`）以那一章为准，本表不重复。两处说法冲突时
  改章节，不改本表。
- 每条只回答"是什么 / 在这套系统里干什么"，机制细节在章节里。本表**不带行号**、章节带
  行号：行号随 commit 漂移，路径与类名活得更久。同名不同义的词（如 `slot`、`rank`、
  `角色`）在词条里都写了消歧句。
- 查到词后按本表写法使用，不要在笔记里再造同义词。

**译名约定**（与 `docs/course-style.md` 第五节一致）

- `KV cache` 不译；`block` 译"块（逻辑块）"，逻辑块在单层的那一段译"页"，块池里的对象
  译"物理块"。
- prefill / decode 译"预填充 / 解码"；`chunked prefill` 固定"分块预填充"，
  `continuous batching` 固定"连续批处理"，`prefix caching` 固定"前缀缓存"。
- `preemption` 译"抢占"，`admission` 译"准入"，`scheduling step` 译"调度步"。
- `worker`、`model runner` 不译；`connector` 译"连接器"；`draft / target model` 译
  "草稿模型 / 目标模型"；`graph capture` 译"图捕获"。

**目录**（每组条数）

1. 协议与服务（22 条）
2. 引擎与调度（37 条）
3. KV cache（27 条）
4. 执行与并行（26 条）
5. 模型与算子（20 条）
6. 编译与图（14 条）
7. 投机解码与结构化输出（20 条）
8. 多模态与 LoRA（19 条）
9. 部署与传输（17 条）
10. 可观测与压测（11 条）

## 一、协议与服务

**OpenAI 兼容服务（OpenAI-compatible API server）** — vLLM 对外的 HTTP 层，实现 `/v1/chat/completions`、`/v1/completions`、`/v1/models` 等 OpenAI 形状的端点，让现成 SDK 不改代码即可接入。
`源码落点`：`vllm/entrypoints/openai/api_server.py` → [第 4 章](../lessons/04-openai-server/README.md)

**API server 进程（API server process）** — 处理 HTTP、tokenize、反分词与 SSE 拼包的进程，不加载模型权重；默认数量等于 DP 规模，可用 `--api-server-count` 覆盖。
`源码落点`：`vllm/entrypoints/launchers/api_server/` → [第 4 章](../lessons/04-openai-server/README.md)

**协议模型（protocol models）** — 用 pydantic 描述的请求/响应结构（`ChatCompletionRequest`、`CompletionRequest` 等），负责字段校验与默认值填充；引擎不直接消费它，而是先转成 `EngineCoreRequest`。
`源码落点`：`vllm/entrypoints/openai/chat_completion/protocol.py` → [第 4 章](../lessons/04-openai-server/README.md)

**Chat Completions 端点（chat completion serving）** — 收 messages 数组、渲染成 prompt、调引擎、把增量 token 包成 chunk；流式与非流式是同一个生成器的两种包装。
`源码落点`：`vllm/entrypoints/openai/chat_completion/serving.py` → [第 4 章](../lessons/04-openai-server/README.md)

**Completions 端点（completion serving）** — 直接收 prompt 字符串或 token id 的旧式接口，不渲染 chat template；`vllm bench` 与 legacy 客户端主要走它。
`源码落点`：`vllm/entrypoints/openai/completion/serving.py` → [第 4 章](../lessons/04-openai-server/README.md)

**Responses API** — OpenAI 新一代偏"有状态"的接口（`/v1/responses`），把对话历史、工具结果当服务器端对象管理，vLLM 为它单独实现了 protocol 与 serving。
`源码落点`：`vllm/entrypoints/openai/responses/serving.py` → [第 4 章](../lessons/04-openai-server/README.md)

**SSE（Server-Sent Events）** — 流式回包的线格式：每帧 `data: {json}\n\n`，最后一帧固定 `data: [DONE]`；客户端按空行切帧即可增量解析，不需要 Content-Length。
`源码落点`：`vllm/entrypoints/openai/chat_completion/serving.py` → [第 3 章](../lessons/03-request-lifecycle/README.md)

**batch serving** — 离线批量推理：`run_batch.py` 从 JSONL 读请求、并发投给同一个引擎、把结果写回 JSONL，省掉 HTTP 往返与逐条客户端。
`源码落点`：`vllm/entrypoints/openai/run_batch.py` → [第 4 章](../lessons/04-openai-server/README.md)

**负载感知调用（@load_aware_call）** — 路由处理器的装饰器：只在开了 `--enable-server-load-tracking` 时维护"在飞请求数"（进入 +1、结束 −1），**不限流、不排队、不拒绝**；计数只是让观测与调度看得到前端压力。
`源码落点`：`vllm/entrypoints/serve/utils/api_utils.py` → [第 3 章](../lessons/03-request-lifecycle/README.md)

**DP supervisor（api-server-count 多进程）** — `--api-server-count > 1` 时由一个 supervisor 进程拉起并监管多个 API server 进程，它们共用同一批 engine core。
`源码落点`：`vllm/entrypoints/launchers/dp_supervisor.py` → [第 4 章](../lessons/04-openai-server/README.md)

**离线入口（LLM）** — 在同一个进程里直接调引擎的类（`LLM.generate`、`LLM.chat`），不起服务、不做 HTTP 解析，是读源码时最短的一条调用链。
`源码落点`：`vllm/entrypoints/llm.py` → [第 0 章](../lessons/00-reading-guide/README.md)

**chat template 渲染** — 按 tokenizer 自带的 Jinja 模板把 messages 拼成一个字符串再 tokenize；模板负责角色标记、BOS、工具调用格式这些模型侧约定。
`源码落点`：`vllm/renderers/hf.py` → [第 6 章](../lessons/06-input-processing/README.md)

**渲染器（renderer）** — `renderers/` 下按模型族分派的组件，负责"协议对象 ↔ 模型输入"的双向转换，chat template 只是其中一步。
`源码落点`：`vllm/renderers/registry.py` → [第 6 章](../lessons/06-input-processing/README.md)

**反渲染（online derenderer）** — 生成结束后按模板把 token 流反向拆成结构化字段（工具调用、推理段、正文），供 Responses/chat 协议返回。
`源码落点`：`vllm/renderers/online_derenderer.py` → [第 17 章](../lessons/17-structured-output/README.md)

**工具调用解析（tool parser）** — 从模型输出里认出函数名与参数 JSON，转成 OpenAI 的 `tool_calls`；每个模型族一个解析器，因为各家标签格式不同。
`源码落点`：`vllm/tool_parsers/abstract_tool_parser.py` → [第 17 章](../lessons/17-structured-output/README.md)

**推理内容解析（reasoning parser）** — 按模型族的起止标记（如 `<think>...</think>`、`<seed:think>...</seed:think>`）把思考段与最终答案切开，映射到 `reasoning_content` 字段；流式下还要处理"标记被切在两个 chunk 里"。
`源码落点`：`vllm/reasoning/abs_reasoning_parsers.py` → [第 17 章](../lessons/17-structured-output/README.md)

**思考预算（thinking budget）** — 限制思考段最多生成多少 token，超了就强制结束思考并转入正文；判定发生在采样侧，按请求已生成 token 数计。
`源码落点`：`vllm/v1/worker/gpu/sample/thinking_budget.py` → [第 17 章](../lessons/17-structured-output/README.md)

**增量解析引擎（parser engine）** — 面向流式的解析框架：把 token 增量喂进词法/语法状态机，边生成边产出事件，而不是等整段生成完再解析。
`源码落点`：`vllm/parser/engine/parser_engine.py` → [第 17 章](../lessons/17-structured-output/README.md)

**token id 扫描器（token id scanner）** — 把"待匹配的字符串"预编译成可能的分词前缀集合，流式解析时按 token id 命中，避免每来一个 token 就重新 decode 一段文本。
`源码落点`：`vllm/parser/engine/token_id_scanner.py` → [第 17 章](../lessons/17-structured-output/README.md)

**结束原因（finish_reason）** — 请求结束的内部枚举：stop / length / abort / error / repetition；服务层再映射成 OpenAI 的 `stop`、`length` 等字符串。
`源码落点`：`vllm/v1/engine/__init__.py` → [第 10 章](../lessons/10-output-processing/README.md)

**采样参数（SamplingParams）** — 一次请求的采样配置（temperature、top_p、top_k、stop、max_tokens、logprobs…），引擎按请求各存一份，采样器与输出处理都读它。
`源码落点`：`vllm/sampling_params.py` → [第 6 章](../lessons/06-input-processing/README.md)

**logprobs 组装** — 把采样器返回的 top-k 分数整理成 OpenAI 的形状（token、logprob、`top_logprobs`，非 UTF-8 边界时给 bytes），prompt logprobs 走另一条路径。
`源码落点`：`vllm/v1/engine/logprobs.py` → [第 10 章](../lessons/10-output-processing/README.md)

## 二、引擎与调度

**引擎配置（VllmConfig）** — 引擎级全局状态：把模型、缓存、并行、编译、调度、可观测等子配置装进一个 dataclass，构造后基本只读，并被 engine core 与所有 worker 共享。
`源码落点`：`vllm/config/vllm.py` → [第 5 章](../lessons/05-config-system/README.md)

**引擎参数（EngineArgs）** — CLI/关键字参数的解析结果：字段名与子配置高度重合，`create_engine_config()` 把它校验、推断、跨字段改写后变成 `VllmConfig`。
`源码落点`：`vllm/engine/arg_utils.py` → [第 5 章](../lessons/05-config-system/README.md)

**配置哈希（config hash）** — 把影响计算图结构的字段（量化、并行度、编译选项…）序列化后取 SHA-256，作为编译缓存与前缀缓存相关缓存的键；改一个因子就换一份缓存。
`源码落点`：`vllm/config/utils.py` → [第 5 章](../lessons/05-config-system/README.md)

**环境变量表（envs）** — 所有 `VLLM_*` 环境变量的集中声明，值一律写成 `lambda` 延迟求值；它决定了许多"隐式默认值"，排查行为差异时要先看它。
`源码落点`：`vllm/envs.py` → [第 5 章](../lessons/05-config-system/README.md)

**rank（并行组内的编号）** — 进程在某个分布式组里的下标：`world_size = 8` 就是 0—7 号，集合通信按它决定"我是谁、发去哪"。三个易混的兄弟：`local_rank` 是进程在本机的设备序号（决定绑哪张卡），`rank_in_group` 是在某个并行组内的名次，`data_parallel_rank` 是它在 DP 维度上的编号（决定连哪个协调器与前端分片）。不要与第 18 章的 LoRA 秩 `r` 混。
`源码落点`：`vllm/distributed/parallel_state.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**忙循环（busy loop）** — 引擎核心的主循环 `run_busy_loop`：没有请求时也持续 poll 输入 socket 与 batch queue，不 sleep、不等事件，用"烧掉一个 CPU 核"换微秒级响应。正因为它是纯 CPU 忙等加密集的 Python 调用，engine core 才必须独占一个进程，不能和 API server 的事件循环挤在一起。
`源码落点`：`vllm/v1/engine/core.py` → [第 7 章](../lessons/07-engine-core/README.md)

**前端 / 后端（frontend / backend）** — 前端是 API server 进程里**除引擎循环以外**的部分：协议解析、模板渲染、tokenize、反分词、SSE 拼包；它不碰模型也不碰调度。后端指 `vllm/v1/` 的调度与执行，两侧只通过 `EngineCoreRequest`/`EngineCoreOutputs` 加 ZMQ 交换数据。
`源码落点`：`vllm/v1/engine/async_llm.py` → [第 0 章](../lessons/00-reading-guide/README.md)

**AsyncLLM** — 前端唯一的在线推理门面：接 `generate()` 的异步请求，做准入与输入处理，投递给 engine core，再把 `EngineCoreOutputs` 转成 `RequestOutput` 从队列里吐出去。
`源码落点`：`vllm/v1/engine/async_llm.py` → [第 7 章](../lessons/07-engine-core/README.md)

**EngineCore** — 引擎循环的对象形态：持有 Scheduler、KVCacheManager 与 Executor，`step()` 一次就是"调度 → 执行 → 回写"；不含 HTTP、tokenize、反分词。
`源码落点`：`vllm/v1/engine/core.py` → [第 7 章](../lessons/07-engine-core/README.md)

**EngineCoreProc** — 给 `EngineCore` 套上 ZMQ socket、输入队列与信号处理的进程外壳，在独立进程里跑 GPU 侧循环；DP>1 时还负责与其他 rank 做全局同步。
`源码落点`：`vllm/v1/engine/core.py` → [第 7 章](../lessons/07-engine-core/README.md)

**引擎请求（EngineCoreRequest）** — 前端发给引擎核心的线格式（`msgspec.Struct`）：token ids、采样参数、KV 传输参数、多模态特征、LoRA 请求号等，跨进程只传它。
`源码落点`：`vllm/v1/engine/__init__.py` → [第 3 章](../lessons/03-request-lifecycle/README.md)

**请求（Request）** — 引擎核心内部的可变状态对象：已算 token 数、块表、状态机、输出 token 列表；调度器的所有操作都以它为单位。
`源码落点`：`vllm/v1/request.py` → [第 3 章](../lessons/03-request-lifecycle/README.md)

**ZMQ 通道（socket 对）** — 前端与引擎核心之间的消息层（ZeroMQ，不是 HTTP）。方向由 bind/connect 定：前端 `bind` 住地址、引擎侧 `connect` 过来。`ROUTER`/`DEALER` 是请求-应答对，`ROUTER` 按第一帧 identity 选连接（identity 就是收件地址）；`PUSH`/`PULL` 是单向管道、无回包，天然适合把 A 个引擎的输出汇聚到一个前端。vLLM 用两条独立通道：input 走 `ADD`/`ABORT`/`UTILITY`，output 走 `EngineCoreOutputs`，各自一组线程。
`源码落点`：`vllm/v1/engine/core_client.py` → [第 7 章](../lessons/07-engine-core/README.md)

**调度步（scheduling step）** — 引擎循环的最小单位，三段：`schedule()` 决定这一步算什么 → 执行（`execute_model`，可能经 batch queue 延后回收）→ `update_from_output()` 把结果写回调度器与 KV 账本。全课程的吞吐/延迟换算都以它计。
`源码落点`：`vllm/v1/engine/core.py` → [第 3 章](../lessons/03-request-lifecycle/README.md)

**调度器（Scheduler）** — 每个调度步决定"这一步让哪些请求各算多少 token"，并把结果编码成 `SchedulerOutput`；它不碰显存，也不执行 kernel。
`源码落点`：`vllm/v1/core/sched/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**token 预算（token budget）** — 一个调度步内所有请求能安排的计算 token 总数上限（`max_num_batched_tokens`）；调度器按剩余预算给请求切 prefill 块、发 decode token。
`源码落点`：`vllm/config/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**最大并发序列数（max_num_seqs）** — 一个调度步里最多同时有多少个请求参与计算；它限制的是"批内序列数"，与 token 预算一起决定这一步的形状。
`源码落点`：`vllm/config/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**分块预填充（chunked prefill）** — 长 prompt 不再一步算完，而是按剩余预算切成若干块跨步推进；代价是 TTFT 变长，收益是长 prompt 不再独占整步、decode 请求不被饿死。
`源码落点`：`vllm/v1/core/sched/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**长预填充阈值（long_prefill_token_threshold）** — 单个请求一步最多吃多少 prefill token；为 0 表示不额外限制，只受 token 预算约束。它用来防止一个超长 prompt 把整步预算吃光。
`源码落点`：`vllm/config/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**抢占（preemption）** — running 请求这一步分不到块时，调度器收回它的全部块、把它退回等待队列并标记被抢占；V1 只做重算，不把 KV 换出到 CPU。
`源码落点`：`vllm/v1/core/sched/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**重算（recompute）** — 被抢占请求回到 waiting 后 `num_computed_tokens` 归零，下次重新从前缀算起；前缀缓存命中时这部分重算会被块复用抵掉一部分。
`源码落点`：`vllm/v1/core/sched/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**准入（admission）** — waiting 里的请求第一次被放进 running 集合；准入要同时过三关：token 预算够、KV 块够、序列数没超上限。
`源码落点`：`vllm/v1/core/sched/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**排队上限（max_num_queued_reqs / tokens）** — 前端入队前的准入闸门：未完成请求数或 prefill 中的 prompt token 数超限就抛错，映射成 HTTP 503 让上游换实例重试，用于守住 TTFT。
`源码落点`：`vllm/config/scheduler.py` → [第 7 章](../lessons/07-engine-core/README.md)

**三个队列（running / waiting / skipped）** — running 是本步要推进的请求，waiting 是还没准入或刚被抢占的请求，skipped 是本步被主动跳过的请求（如等 KV 传输）；三者都是有序列表。
`源码落点`：`vllm/v1/core/sched/scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**调度策略（scheduling policy）** — FCFS 按到达顺序取请求、按反向顺序抢占；PRIORITY 按 `priority` 字段排序，值小的先跑。策略只影响"取谁"和"抢谁"，不影响预算算法。
`源码落点`：`vllm/v1/core/sched/request_queue.py` → [第 8 章](../lessons/08-scheduler/README.md)

**调度输出（SchedulerOutput）** — 调度器给 worker 的"这一步要算什么"：每请求的 `num_scheduled_tokens`、新请求的块表、被缓存请求的增量块、投机 token、语法位掩码等。
`源码落点`：`vllm/v1/core/sched/output.py` → [第 8 章](../lessons/08-scheduler/README.md)

**异步调度器（AsyncScheduler）** — 在 `schedule()` 之后立刻给每个请求补占位 token，使下一步调度不必等上一步的采样结果；它把 CPU 排程与 GPU 计算重叠起来。
`源码落点`：`vllm/v1/core/sched/async_scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**占位 token（placeholder token）** — 异步调度下为"还没算出来"的输出 token 预占的位置，值是 `-1`；worker 拿到真实 token 后原地替换，调度账本因此可以先行推进。
`源码落点`：`vllm/v1/core/sched/async_scheduler.py` → [第 8 章](../lessons/08-scheduler/README.md)

**批次队列（batch queue）** — 存放"已发出、结果未回收"的调度批，深度由 `max_concurrent_batches` 决定；它让多个调度步同时在飞而不互相阻塞。
`源码落点`：`vllm/v1/engine/core.py` → [第 7 章](../lessons/07-engine-core/README.md)

**带批次队列的步进（step_with_batch_queue）** — 把"排下一步"与"收上一步"拆开的循环：先从队列取已完成的结果，再发下一批；异步调度与 PP 都依赖它制造多步在飞。
`源码落点`：`vllm/v1/engine/core.py` → [第 7 章](../lessons/07-engine-core/README.md)

**DP 协调器（DP coordinator）** — DP>1 时单独的一个进程：汇总各 DP rank 的队列长度与运行态，广播给所有前端做负载均衡，并维护全局"请求波次"编号。
`源码落点`：`vllm/v1/engine/coordinator.py` → [第 7 章](../lessons/07-engine-core/README.md)

**请求波次（request wave）** — DP 各 rank 集体从 running 转入 paused 记一次波次；空闲的 rank 收到新请求后上报协调器，由它广播 `START_DP_WAVE` 把所有人拉回运行态。
`源码落点`：`vllm/v1/engine/coordinator.py` → [第 7 章](../lessons/07-engine-core/README.md)

**睡眠与唤醒（sleep / wake_up）** — RL 训练等场景用的显存让位：level 0 只暂停调度，level 1 把权重换到 CPU 并丢弃 KV cache，level 2 连权重也丢弃；唤醒时按 tag 恢复。
`源码落点`：`vllm/v1/engine/core.py` → [第 7 章](../lessons/07-engine-core/README.md)

**共享准入计数（SharedAdmissionStats）** — 多个 API server 进程共用的无锁计数：每个进程只写自己那条 cache line 对齐的槽位，读时求和，避免请求路径上加跨进程锁。
`源码落点`：`vllm/v1/engine/admission_control.py` → [第 7 章](../lessons/07-engine-core/README.md)

**输出处理器（OutputProcessor）** — 前端侧的请求状态表：保存 `RequestState`，把引擎回来的 token 累加、判停、交给反分词，并生成 `RequestOutput`。
`源码落点`：`vllm/v1/engine/output_processor.py` → [第 10 章](../lessons/10-output-processing/README.md)

**反分词器（Detokenizer）** — 把 token id 增量还原成文本；难点是 UTF-8 字符可能跨 token、stop string 可能跨 chunk，所以要暂存不完整字节并做增量比对。
`源码落点`：`vllm/v1/engine/detokenizer.py` → [第 10 章](../lessons/10-output-processing/README.md)

**请求输出（RequestOutput）** — 对外暴露的输出对象：累计 token、增量文本、`finish_reason`、耗时统计；`RequestOutputKind` 决定每次给全量、给增量还是只给最后一条。
`源码落点`：`vllm/outputs.py` → [第 10 章](../lessons/10-output-processing/README.md)

## 三、KV cache

**KV cache** — 把每层算过的 key/value 张量留在显存里，使 decode 每一步只需为新 token 算一份 K/V；没有它，生成长度 n 的代价是 O(n²) 次前向。
`源码落点`：`vllm/v1/kv_cache_interface.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**块（block / 逻辑块）** — 调度器的最小分配单位：`block_size` 个 token 位置在**该组所有层**上的 KV 之和，`num_gpu_blocks` 数的是它。它在单层上的那一段叫页（page），块表把逻辑块号映射到物理块；不要拿"某一层的一段"当块去算容量，会多乘一次层数。
`源码落点`：`vllm/v1/kv_cache_interface.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**块大小（block_size）** — 一个块装多少 token；配置里允许写 `None` 表示"用平台默认值"，构造后一定被解析成整数。块表宽度、槽号计算、哈希粒度都按它换算。
`源码落点`：`vllm/config/cache.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV 槽（slot）** — 扁平 KV 张量里的一个 token 位置，`槽 = 物理块号 × block_size + 块内偏移`；model runner 每步算出每个 token 的槽号写进 `slot_mapping`。与第 18 章的「LoRA 槽位」不是一回事：这里指显存里的 token 位置，那里指 GPU buffer 的行号。
`源码落点`：`vllm/v1/worker/gpu/block_table.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**块表（block table）** — 每请求每组一张 `int32` 数组，把逻辑块号映射到物理块号；kernel 通过它做二级寻址，块因此可以离散存放。
`源码落点`：`vllm/v1/worker/gpu/block_table.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**块池（BlockPool）** — 启动时一次性创建的 `num_gpu_blocks` 个块对象加一个空闲队列；分配就是出队、释放就是入队，永不 `cudaMalloc`。
`源码落点`：`vllm/v1/core/block_pool.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**物理块（physical block / KVCacheBlock）** — 块池里的一个块对象：`block_id ∈ [0, num_gpu_blocks)`、`ref_cnt`、`block_hash`、空闲链表前后指针。逻辑块经块表指向它，多个请求可以共享同一个物理块。
`源码落点`：`vllm/v1/core/kv_cache_utils.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**引用计数（ref_cnt）** — 有多少请求正在用这个块（共享前缀会加计数）；只有归零且哈希仍被登记时才进空闲队列，这是前缀共享不冲突的关键。
`源码落点`：`vllm/v1/core/kv_cache_utils.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**空闲队列（FreeKVCacheBlockQueue）** — 用块对象内嵌双向链表实现的队列，队首是最该被复用的块（近似 LRU）；出队/入队都是 O(1)，不额外分配节点。
`源码落点`：`vllm/v1/core/kv_cache_utils.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**块哈希（block hash）** — 对 `(父块哈希, 本块 token ids, 额外键)` 求哈希，链式结构保证"前缀相同才算同块"。额外键目前四类：`("lora", name, path)` 三元组（改名指向另一份适配器就不许复用）、`("mm", 多模态标识, 块内偏移)`、首块的 `("cache_salt", salt)`、`("prompt_embeds", 每块嵌入哈希)`——每一类都是一条"缓存不该共享"的边界（另见第 18、20 章）。
`源码落点`：`vllm/v1/core/kv_cache_utils.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**前缀缓存（prefix caching）** — 把已算满的块按哈希登记起来，新请求若前缀相同就直接复用这些块，省掉 prefill；命中是"免费"的，代价只是哈希与查表。
`源码落点`：`vllm/v1/core/block_pool.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**缓存命中（cache hit / find_longest_cache_hit）** — 沿请求的哈希链逐块查池子，遇到第一个查不到就停，返回"最长可复用前缀"对应的块列表与该前缀的 token 数。
`源码落点`：`vllm/v1/core/single_type_kv_cache_manager.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV cache 管理器（KVCacheManager）** — 调度器背后的 KV 门面：查命中前缀、算需要多少块、分配、释放、重置；分配失败返回 `None`，由调度器决定抢占谁。
`源码落点`：`vllm/v1/core/kv_cache_manager.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**分配槽位（allocate_slots）** — 一次调度步里给请求补块的入口：先扣掉已命中的块，再为新 token 要块，同时给下一条 decode 预留空间，块不够就返回 `None`。
`源码落点`：`vllm/v1/core/kv_cache_manager.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV 块集合（KVCacheBlocks）** — 一次分配的产物：按 group 分组的块 id 列表；它既是给 worker 的输入，也是释放时的凭据。
`源码落点`：`vllm/v1/core/kv_cache_manager.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**单类型管理器（SingleTypeKVCacheManager）** — 按 KV 结构拆开的实现：全注意力、滑动窗口、Mamba 各自给出"哪些块可复用、怎么释放、窗口外的块何时丢"的规则，对外接口统一。
`源码落点`：`vllm/v1/core/single_type_kv_cache_manager.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV 协调器（KVCacheCoordinator）** — 把多个 KV 组的"查命中 / 分配 / 释放"合成一次调用的对象，保证各组块号一致地增减：纯全注意力用 `UnitaryKVCacheCoordinator`，混合模型用 `HybridKVCacheCoordinator`，关掉前缀缓存换成 `NoPrefixCache` 版本。
`源码落点`：`vllm/v1/core/kv_cache_coordinator.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV cache 组（KV cache group）** — 共享同一张块表的一组层；组内层数可以很多，但必须块大小一致，调度器与 worker 都按组下发块表。
`源码落点`：`vllm/v1/kv_cache_interface.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV 规格（KVCacheSpec）** — 描述"一层 KV 长什么样"：类型、头数、头维、块大小、每块字节数；容量估算与块表宽度都由它推出来。
`源码落点`：`vllm/v1/kv_cache_interface.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV 全局配置（KVCacheConfig）** — 全局唯一的内存账本：一共多少块、分成哪些组、每组页大小、层到组的映射；引擎启动时算一次，之后只读。
`源码落点`：`vllm/v1/kv_cache_interface.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**页（page）** — 逻辑块在**单一层**上占的那一段字节（`KVCacheSpec.page_size_bytes`）；`KVCacheGroup.page_size_bytes` 是组内各层页之和，也就是逻辑块字节数。所以一个逻辑块 = 组内层数个页。
`源码落点`：`vllm/v1/kv_cache_interface.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**混合模型 KV（hybrid KV cache）** — 同一模型里全注意力、滑动窗口、Mamba 层混用；它们的页大小必须统一到同一粒度，否则无法共用块表与块池。
`源码落点`：`vllm/v1/core/kv_cache_coordinator.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**水位（watermark）** — 预留的块比例，换算成 `watermark_blocks = watermark × num_blocks`；准入 waiting 或被抢占的请求时，要求分配后仍剩这么多块，running 请求的扩张不受它限制。
`源码落点`：`vllm/v1/core/kv_cache_manager.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**块数估算（num_gpu_blocks）** — KV 池容量的确定过程：先跑一次 profiling 量出权重与激活占用，把分给 KV 的剩余显存按每个逻辑块字节数除，得到可以创建多少个物理块；分多少给 KV 由 `gpu_memory_utilization` 决定。
`源码落点`：`vllm/v1/core/kv_cache_planning.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV 物理布局（KVCacheLayout）** — 5 维逻辑形状 `[L, B, H, N, C]` 到物理内存顺序的置换（如 `LBHNC`、`BLHNC`）；换布局是为了让某类 kernel 的访存连续。
`源码落点`：`vllm/v1/kv_cache_layout.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**重置前缀缓存（reset_prefix_cache）** — 清空块池里的哈希登记，让后续请求不再命中旧前缀；只有除保留块外所有块都已归还时才会成功，否则返回 `False` 并告警。
`源码落点`：`vllm/v1/core/kv_cache_manager.py` → [第 9 章](../lessons/09-kv-cache/README.md)

**KV cache 量化（kv_cache_dtype）** — 把 KV 以 FP8 等低精度存储：块数不变但每块字节数减半，等于同样显存装更多 token；代价是精度损失与 attention kernel 里的反量化开销。
`源码落点`：`vllm/model_executor/layers/quantization/kv_cache.py` → [第 13 章](../lessons/13-attention-backends/README.md)

## 四、执行与并行

**执行器（Executor）** — 引擎核心与 worker 之间的抽象：把 `SchedulerOutput` 派给一个或多个 worker、收集 `ModelRunnerOutput`，并负责 worker 的创建与生命周期。
`源码落点`：`vllm/v1/executor/abstract.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**单进程执行器（UniProcExecutor）** — 只有一个 worker、就在当前进程里跑的实现；TP=1 且不开 Ray 时的默认选择，调试时最好用。
`源码落点`：`vllm/v1/executor/uniproc_executor.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**多进程执行器（MultiprocExecutor）** — 每 GPU 一个子进程的默认实现：通过共享内存与 pipe 下发命令、收集结果，进程挂掉能被父进程感知。
`源码落点`：`vllm/v1/executor/multiproc_executor.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**Ray 执行器（RayExecutor）** — 把 worker 作为 Ray actor 拉起，支持跨节点部署与弹性；代价是多一层调度与序列化。
`源码落点`：`vllm/v1/executor/ray_executor_v2.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**worker** — 一个 GPU 一个进程：加载权重、初始化 KV cache、跑 `execute_model`；它不知道自己被谁调度，只按 `SchedulerOutput` 干活。
`源码落点`：`vllm/v1/worker/gpu_worker.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**worker 握手（handshake）** — 启动时 worker 把自身地址、设备号、可用显存回传给父进程，父进程汇总后再下发最终配置；握手失败通常表现为启动卡住而不是报错。
`源码落点`：`vllm/v1/executor/multiproc_executor.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**GPU model runner（GPUModelRunner）** — worker 里真正跑模型的对象：把 `SchedulerOutput` 变成 `InputBatch`，构造 attention metadata，跑前向、采样、返回 `ModelRunnerOutput`。
`源码落点`：`vllm/v1/worker/gpu/model_runner.py` → [第 12 章](../lessons/12-model-runner/README.md)

**执行一次模型（execute_model）** — model runner 的主入口：准备输入 → 进入 `forward_context` → 模型前向 → 采样 → 组输出；CUDA Graph 的重放就发生在前向这一段。
`源码落点`：`vllm/v1/worker/gpu/model_runner.py` → [第 12 章](../lessons/12-model-runner/README.md)

**输入批（InputBatch）** — 一步 forward 的连续张量视图：token ids、位置、序列长度、槽映射、块表、采样索引等；请求进出的增删只改索引映射，不搬数据。
`源码落点`：`vllm/v1/worker/gpu/input_batch.py` → [第 12 章](../lessons/12-model-runner/README.md)

**注意力元数据（attention metadata）** — 每步构造给 attention 后端的参数包：序列长度、块表指针、槽映射、是否 prefill；后端 kernel 只认它，不认调度器。
`源码落点`：`vllm/v1/worker/gpu/attn_utils.py` → [第 12 章](../lessons/12-model-runner/README.md)

**前向上下文（forward_context）** — 一次 forward 的全局上下文（attention metadata、DP 元数据、batch 描述符），用 contextvar 传给每一层，层里不必层层传参。
`源码落点`：`vllm/forward_context.py` → [第 12 章](../lessons/12-model-runner/README.md)

**模型执行输出（ModelRunnerOutput）** — worker 回给引擎核心的结果：每请求本步新采到的 token（可能多个，来自投机/跳步）、logprobs、prompt logprobs 等。
`源码落点`：`vllm/v1/outputs.py` → [第 12 章](../lessons/12-model-runner/README.md)

**预热（warmup）** — 启动时先用假数据跑几步：触发 kernel 编译、CUDA Graph 捕获、内存池扩张；预热不做，第一个真实请求会把延迟全吃进去。
`源码落点`：`vllm/v1/worker/gpu/warmup.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**微批重叠（ubatching）** — 把一步的计算拆成两个微批，各用一条 compute stream 与一条 comm stream，让一个微批的集合通信与另一个微批的计算重叠。
`源码落点`：`vllm/v1/worker/ubatching.py` → [第 12 章](../lessons/12-model-runner/README.md)

**DP 同步（DP sync）** — DP>1 时各 rank 每步要就"做多少 token/请求"达成一致，否则集合通信会错位；实现上是把本 rank 的步长广播后取最大值，不足的补空。
`源码落点`：`vllm/v1/worker/gpu/dp_utils.py` → [第 12 章](../lessons/12-model-runner/README.md)

**PP 微批（PP microbatch）** — 流水线并行下把一步再切成微批逐段推进，使不同 stage 同时有活干；调度器侧对应的是"每步给 PP 微批留多少 token"的上限。
`源码落点`：`vllm/v1/worker/gpu/pp_utils.py` → [第 8 章](../lessons/08-scheduler/README.md)

**并行状态（parallel_state）** — 全局的进程组注册表：world / TP / PP / DP / EP 各组的 rank 与 size 在初始化时确定，算子按组名取通信域。
`源码落点`：`vllm/distributed/parallel_state.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**组协调器（GroupCoordinator）** — 一个进程组加上它上面的通信算子封装（all-reduce、all-gather、reduce-scatter、发送/接收），并负责选择后端。
`源码落点`：`vllm/distributed/parallel_state.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**张量并行（tensor parallel, TP）** — 把同一层的权重切到多卡，层内做 all-reduce；列并行切输出维、行并行切输入维，两者配对才能让每张卡只算一部分。
`源码落点`：`vllm/distributed/parallel_state.py` → [第 0 章](../lessons/00-reading-guide/README.md)

**流水线并行（pipeline parallel, PP）** — 按层切分到多卡，卡间只传激活；需要把批切成微批做流水，否则同一时刻只有一张卡在算。
`源码落点`：`vllm/distributed/parallel_state.py` → [第 0 章](../lessons/00-reading-guide/README.md)

**数据并行（data parallel, DP）** — 复制整份模型，请求分散到不同副本；副本之间只在"全局是否还有活"这类判断上同步，不传梯度也不传 KV。
`源码落点`：`vllm/v1/engine/coordinator.py` → [第 0 章](../lessons/00-reading-guide/README.md)

**专家并行（expert parallel, EP）** — MoE 的专家分散到不同卡，token 按路由结果 all-to-all 到持有该专家的卡上算，再 all-to-all 回来。
`源码落点`：`vllm/distributed/eplb/` → [第 0 章](../lessons/00-reading-guide/README.md)

**全归约（all-reduce）** — 各卡贡献一份张量、结果每卡一份（求和/取最大）；TP 的行并行层末尾、DP 的步长对齐都靠它。
`源码落点`：`vllm/distributed/communication_op.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**NCCL / PyNCCL** — 底层集合通信库；vLLM 用 ctypes 直接调 NCCL（PyNCCL）以避开 `torch.distributed` 的部分 Python 开销与限制，例如在图捕获中创建通信器。
`源码落点`：`vllm/distributed/device_communicators/pynccl.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**自定义全归约（custom all-reduce）** — 小张量走 IPC/对称内存直接读写对端显存，省掉 NCCL kernel 的启动开销；超过阈值就退回 NCCL，避免带宽吃亏。
`源码落点`：`vllm/distributed/device_communicators/custom_all_reduce.py` → [第 11 章](../lessons/11-executor-worker/README.md)

**对称内存（symmetric memory）** — 一组 GPU 上地址相同、彼此可直连访问的显存窗口；用它做 all-reduce 可以省掉中间缓冲拷贝，是 custom all-reduce 的新底座。
`源码落点`：`vllm/distributed/device_communicators/symm_mem.py` → [第 11 章](../lessons/11-executor-worker/README.md)

## 五、模型与算子

**模型注册表（ModelRegistry）** — 架构名（HF `architectures` 字段）到模型类的映射，还记录每个实现支持哪些任务；`resolve_model_cls()` 是构造模型的起点。
`源码落点`：`vllm/model_executor/models/registry.py` → [第 15 章](../lessons/15-model-layers/README.md)

**可插拔层（PluggableLayer）** — 允许整层被外部实现替换的基类：实例化时按注册表换成 OOT 版本，换的是"类"而不是某个 `forward_*`，适合要改子模块组合的场景。
`源码落点`：`vllm/model_executor/custom_op.py` → [第 13 章](../lessons/13-attention-backends/README.md)

**线性层基类（LinearBase）** — 挂住三样东西的公共骨架：这一层用哪个量化方法（怎么算）、`forward` 走哪条实现路径、权重怎么读进来；切分与通信方式由子类决定。
`源码落点`：`vllm/model_executor/layers/linear.py` → [第 15 章](../lessons/15-model-layers/README.md)

**列并行线性层（ColumnParallelLinear）** — 沿输出维切权重，每卡算出输出的一段，后续往往不需要立刻通信；QKV、gate/up 这类层用它。
`源码落点`：`vllm/model_executor/layers/linear.py` → [第 15 章](../lessons/15-model-layers/README.md)

**行并行线性层（RowParallelLinear）** — 沿输入维切权重，每卡算部分和，末尾做一次 all-reduce；它与列并行配对，形成"切进去、合出来"的 TP 结构。
`源码落点`：`vllm/model_executor/layers/linear.py` → [第 15 章](../lessons/15-model-layers/README.md)

**QKV 并行层（QKVParallelLinear）** — 把 q/k/v 三个投影拼成一次矩阵乘再按头切分；GQA 下 k/v 头数少于 q，切分时要按头重复而不是按张量均分。
`源码落点`：`vllm/model_executor/layers/linear.py` → [第 15 章](../lessons/15-model-layers/README.md)

**量化配置（QuantizationConfig）** — 一次部署的量化方案描述（方法名、权重/激活位宽、分组大小、是否仅 KV 量化）；由它决定每层用哪个 `LinearMethod`。
`源码落点`：`vllm/model_executor/layers/quantization/base_config.py` → [第 15 章](../lessons/15-model-layers/README.md)

**量化方法（QuantizeMethodBase / LinearMethodBase）** — "怎么算这一层"的策略对象：`create_weights` 注册量化权重，`apply` 选反量化 GEMM 或融合 kernel；同一模型不同层可以挂不同方法。
`源码落点`：`vllm/model_executor/layers/quantization/base_config.py` → [第 15 章](../lessons/15-model-layers/README.md)

**融合 MoE（FusedMoE）** — 一个模块里完成路由、排布、专家 GEMM、加权求和；避免在 Python 层逐个专家调用，才能把几百个专家塞进一次 kernel 发射。
`源码落点`：`vllm/model_executor/layers/fused_moe/layer.py` → [第 15 章](../lessons/15-model-layers/README.md)

**专家（expert）** — MoE 里被路由选中的子 FFN；权重按专家编号分片存储，EP 下每个 rank 只持有其中一部分。
`源码落点`：`vllm/model_executor/layers/fused_moe/experts/` → [第 15 章](../lessons/15-model-layers/README.md)

**路由器（router）** — MoE 里给每个 token 打分、选 top-k 专家并归一化权重的部分；它的输出决定后面的 token 排布（permutation）。
`源码落点`：`vllm/model_executor/layers/fused_moe/router/` → [第 15 章](../lessons/15-model-layers/README.md)

**模块化 kernel（modular kernel）** — 把 MoE 拆成"准备 → 专家计算 → 收尾"三段可替换实现的框架，让不同后端（Triton、DeepGEMM、FlashInfer）只替换其中一段。
`源码落点`：`vllm/model_executor/layers/fused_moe/modular_kernel.py` → [第 15 章](../lessons/15-model-layers/README.md)

**MLA（multi-head latent attention）** — DeepSeek 系的低秩注意力：把 K/V 压成一个 latent 向量、用时再上投影，KV cache 只存 latent，因此同样显存能装更长上下文。
`源码落点`：`vllm/v1/attention/backends/mla/` → [第 13 章](../lessons/13-attention-backends/README.md)

**GQA（grouped-query attention）** — 多个 query 头共享一组 K/V 头；KV cache 大小按 KV 头数而非 query 头数算，因此它同时是显存优化手段。
`源码落点`：`vllm/config/model.py` → [第 15 章](../lessons/15-model-layers/README.md)

**旋转位置编码（RoPE）** — 用与位置相关的旋转矩阵改写出 q/k，使注意力分数只依赖相对距离；`rotary_embedding/` 下按缩放策略（linear、NTK、YaRN、mrope）各有一个实现。
`源码落点`：`vllm/model_executor/layers/rotary_embedding/base.py` → [第 15 章](../lessons/15-model-layers/README.md)

**RMSNorm** — 只做均方根归一化、不减均值的层归一化；实现上常把残差加法融进同一个 kernel（fused add + norm），省一次显存往返。
`源码落点`：`vllm/model_executor/layers/layernorm.py` → [第 15 章](../lessons/15-model-layers/README.md)

**自定义算子（CustomOp）** — 一个算子在不同平台上有多个 `forward_*` 实现，由 `dispatch_key` 在运行时选；它也是融合 pass 与 torch.compile 的接入点。
`源码落点`：`vllm/model_executor/custom_op.py` → [第 13 章](../lessons/13-attention-backends/README.md)

**算子 IR（vllm.ir）** — vLLM 自己的算子中间表示：每个 op 声明实现提供者、形状与容差，用来做算子级替换、精度校验与图捕获兼容性检查。
`源码落点`：`vllm/ir/op.py` → [第 13 章](../lessons/13-attention-backends/README.md)

**torch.ops 绑定** — Python 侧的算子入口：`vllm/_custom_ops.py` 把 C++/CUDA 扩展包成 `torch.ops._C.*`，同时注册 fake/meta 实现以支持编译与图捕获。
`源码落点`：`vllm/_custom_ops.py` → [第 13 章](../lessons/13-attention-backends/README.md)

**权重加载（model loader）** — 从 HF 权重文件读到模型参数的过程：处理分片、dtype 转换、量化权重的反打包，并做"是否所有参数都被加载"的校验。
`源码落点`：`vllm/model_executor/model_loader/` → [第 15 章](../lessons/15-model-layers/README.md)

## 六、编译与图

**torch.compile 接入（support_torch_compile）** — 类装饰器：给模型类装上 `torch.compile` 所需的钩子（动态维度、编译后 forward、图捕获入口），被装饰的模型才会走编译路径。
`源码落点`：`vllm/compilation/decorators.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**编译模式（CompilationMode）** — 四级开关：0 不编译（eager）、1 原生 `torch.compile`、2 Dynamo 只追踪一次、3 vLLM 自己的 Inductor 后端（含分段图与自定义 pass）；V1 默认 3。
`源码落点`：`vllm/config/compilation.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**优化等级（optimization level）** — 面向用户的 `-O0`〜`-O3`：O0 全关、O1 开编译与分段图、O2 再加整图、O3 目前等同 O2；它决定各子配置的默认值，而不是另一套实现。
`源码落点`：`vllm/config/vllm.py` → [第 5 章](../lessons/05-config-system/README.md)

**分段图（piecewise graph）** — 把整模型切成若干段分别编译，段与段之间留出"动态算子"（attention、采样等）在 eager 下执行；这样既能吃到编译收益，又不被动态形状卡死。
`源码落点`：`vllm/compilation/piecewise_backend.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**切分算子（splitting ops）** — 分段图的边界名单：编译到这些 op 时结束当前子图、把它们留在 eager 里执行（默认是 attention 相关的 op）；改名单等于改图结构。
`源码落点`：`vllm/config/compilation.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**vLLM 编译后端（VllmBackend）** — 包在 Inductor 外的一层：负责按形状分档编译、注入自定义 pass、对接 CUDA Graph 捕获与编译缓存。
`源码落点`：`vllm/compilation/backends.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**CUDA Graph** — 把一段 kernel 序列录成一张图，之后一次 `replay` 提交，省的是 **CPU 侧逐个 kernel 的提交/launch 开销**，GPU 上的计算量一点没少。代价是形状必须固定：所以要按批次尺寸各捕获一张（`cudagraph_capture_sizes`），运行时向上取最近一档并 padding，空行照付算力。
`源码落点`：`vllm/compilation/cuda_graph.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**图捕获（graph capture）** — 在专用内存池里把一次真实前向录下来的过程：捕获期间不能有 CPU 同步、不能分配新显存，所以输入要用固定缓冲、采样要延后。
`源码落点`：`vllm/compilation/cuda_graph.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**CUDA Graph 模式（CUDAGraphMode）** — `NONE` / `PIECEWISE`（只捕获分段图的各段）/ `FULL`（整模型一张图），以及 `FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE` 两种组合；decode 与 prefill 可以取不同模式。
`源码落点`：`vllm/config/compilation.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**捕获尺寸（cudagraph_capture_sizes）** — 预先要捕获哪些批次尺寸（如 1、2、4、8…）；运行时不匹配就向上取最近一档并 padding，所以尺寸表决定命中率与浪费的算力。
`源码落点`：`vllm/config/compilation.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**CUDA Graph 包装器（CUDAGraphWrapper）** — 运行时按 batch 尺寸查表、拷贝输入到捕获缓冲、replay、再读回输出；没捕获到的尺寸会退回普通执行并计数。
`源码落点`：`vllm/compilation/cuda_graph.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**Inductor** — PyTorch 的编译后端：把 FX 图降到 Triton/C++ kernel；vLLM 通过它生成前向代码，`inductor_compile_config` 用来改它的默认选项。
`源码落点`：`vllm/compilation/passes/inductor_pass.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**编译缓存（compile cache）** — 首次编译的产物按"配置哈希 + 图结构"落盘，下次启动直接加载；缓存键里包含量化、并行度等影响图结构的因子，改了就一定失效。
`源码落点`：`vllm/compilation/caching.py` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

**融合 pass** — 编译期把相邻算子合成一个 kernel 的重写规则（RMSNorm+量化、SiLU+乘法等）；它们只在图里生效，eager 路径需要另写融合 kernel。
`源码落点`：`vllm/compilation/passes/fusion/` → [第 14 章](../lessons/14-compile-cudagraph/README.md)

## 七、投机解码与结构化输出

**投机解码（speculative decoding）** — 用便宜的草稿先猜若干 token，再用目标模型一次前向并行验证，接受最长的正确前缀；它把"多次小前向"换成"一次大前向"，在显存带宽受限时提速。
`源码落点`：`vllm/config/speculative.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**草稿模型 / 目标模型（draft / target model）** — 草稿负责猜（小模型或 n-gram），目标模型负责验（真正要输出的那个）；两者共享同一份分词器，否则 token 无法对齐。
`源码落点`：`vllm/config/speculative.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**投机方法（speculative method）** — 草稿从哪里来：`ngram`、`eagle`、`mtp`、`draft_model` 等枚举值，以及插件注册的自定义方法；方法决定草稿的生成方式与可用的并行配置。
`源码落点`：`vllm/config/speculative.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**投机 token 数（num_speculative_tokens）** — 每步让草稿猜几个 token；太小收益不够，太大浪费验证算力，最佳值取决于模型与负载，因此有自适应机制去调它。
`源码落点`：`vllm/config/speculative.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**n-gram 投机** — 不用草稿模型：在 prompt 与已生成文本里找当前后缀的最长匹配，把匹配后面的 token 当草稿；重复性强的任务（摘要、代码改写）命中率高。
`源码落点`：`vllm/v1/worker/gpu/spec_decode/ngram/speculator.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**EAGLE** — 用目标模型的隐状态训练一个轻量草稿头，草稿在特征空间自回归；比独立小模型更省显存，也更贴近目标模型的分布。
`源码落点`：`vllm/v1/worker/gpu/spec_decode/eagle/speculator.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**MTP（multi-token prediction）** — 模型自带的多步预测头，一步给出多个位置的分布，直接当草稿用；DeepSeek 系与部分新模型的常见形态。
`源码落点`：`vllm/v1/worker/gpu/spec_decode/mtp/` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**拒绝采样（rejection sampling）** — 验证阶段的判定规则：对每个草稿 token 用 `min(1, p_target/p_draft)` 接受，拒掉的那个位置按修正后的分布重采样，保证输出分布与目标模型一致。
`源码落点`：`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**接受率（acceptance rate）** — 一步里被验证接受的草稿 token 数 ÷ 草稿 token 总数（也可按请求累计）；它决定投机的净收益，也是自适应调 `num_speculative_tokens` 的输入。
`源码落点`：`vllm/v1/spec_decode/metrics.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**自适应验证（adaptive verification）** — 按请求维度动态决定"这次验几个草稿 token"：接受率高的请求多猜，低的少猜，避免为低质量草稿白付验证算力。
`源码落点`：`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**接受率预估器（acceptance estimator）** — 用在线拟合的模型（特征是对数几率）预测当前请求这一步的接受概率，给自适应验证提供依据；冷启动用一组固定系数。
`源码落点`：`vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**草稿 token（scheduled_spec_decode_tokens）** — `SchedulerOutput` 里按请求列出的待验证草稿，worker 拿它拼验证输入；异步调度下这部分位置可能是占位值。
`源码落点`：`vllm/v1/core/sched/output.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**回滚（rejected tokens）** — 验证后只保留被接受的前缀，被拒位置的 KV 与账本要撤回；实现上靠"采样几个、拒了几个"的计数把状态回退到分叉点。
`源码落点`：`vllm/v1/worker/gpu/input_batch.py` → [第 16 章](../lessons/16-speculative-decoding/README.md)

**语法约束（grammar）** — 用 JSON Schema、正则或 EBNF 描述"下一个 token 允许是什么"；每步把允许集合编译成状态，交给后端生成位掩码。
`源码落点`：`vllm/v1/structured_output/request.py` → [第 17 章](../lessons/17-structured-output/README.md)

**位掩码（grammar bitmask）** — 每个请求一行、每个词表位一 bit（用 `int32` 打包，宽度是 `ceil(vocab/32)`）；采样前把不允许的 token 的 logits 置为 `-inf`。
`源码落点`：`vllm/v1/worker/gpu/structured_outputs.py` → [第 17 章](../lessons/17-structured-output/README.md)

**xgrammar** — 默认的结构化输出后端：把语法编译成下推自动机，支持 JSON Schema 与 EBNF，按 token 增量推进状态并给出可接受 token 集合。
`源码落点`：`vllm/v1/structured_output/backend_xgrammar.py` → [第 17 章](../lessons/17-structured-output/README.md)

**guidance** — 另一种结构化输出后端：把语法对象 + 词表编译成每步的允许集合（掩码），语法用它的模板/正则方言书写；递归结构的表达能力弱于 xgrammar、强于 outlines。
`源码落点`：`vllm/v1/structured_output/backend_guidance.py` → [第 17 章](../lessons/17-structured-output/README.md)

**outlines** — 第三种后端：把正则/JSON Schema 编成索引，查表得到每步允许的 token；编译简单，但对需要递归结构的语法支持有限。
`源码落点`：`vllm/v1/structured_output/backend_outlines.py` → [第 17 章](../lessons/17-structured-output/README.md)

**结构化输出管理器（StructuredOutputManager）** — 按后端类型创建语法对象、缓存编译结果、在每步调度前给出需要更新掩码的请求集合，并把掩码同步给 worker。
`源码落点`：`vllm/v1/structured_output/__init__.py` → [第 17 章](../lessons/17-structured-output/README.md)

**结构化输出配置（StructuredOutputsConfig）** — 选择后端、限制编译缓存大小、指定回退行为；它属于引擎级配置，因为语法编译器的资源要在所有请求间共享。
`源码落点`：`vllm/config/structured_outputs.py` → [第 17 章](../lessons/17-structured-output/README.md)

## 八、多模态与 LoRA

**多模态注册表（MultiModalRegistry）** — 模型架构 → 处理器工厂的登记表：按模型与平台选出 `ProcessingInfo`、`DummyInputsBuilder` 与 `MultiModalProcessor`，模型代码里因此不用写预处理分支。
`源码落点`：`vllm/multimodal/registry.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**多模态处理器（processor）** — 预处理流水线：解析原始输入 → 调 HF processor 得到像素张量等 kwargs → 算出占位符长度与替换区间 → 产出多模态特征，供 worker 跑 encoder。
`源码落点`：`vllm/multimodal/processing/processor.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**占位符（placeholder）** — prompt 里代表一张图/一段音频的 token 区间；调度器把它当普通 token 计预算，worker 在执行时用 encoder 输出替换这些位置的嵌入。
`源码落点`：`vllm/multimodal/processing/processor.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**多模态预算（MultiModalBudget）** — 按模型与平台决定每个多模态项最多占多少 token（图片按 patch 数、视频按帧数），超了要裁剪或报错。
`源码落点`：`vllm/multimodal/encoder_budget.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**多模态标识（identifier）** — 多模态缓存真正用的键：内容哈希；开 tower connector LoRA 时再拼上适配器前缀（`InputProcessor._get_mm_identifier`）。encoder cache、前缀缓存额外键、worker 的 `encoder_outputs` 都由它索引。
`源码落点`：`vllm/v1/engine/input_processor.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**多模态特征（mm feature）** — 一个多模态 item 的自描述元组：模态、`identifier`、占位符区间、原始数据或预处理结果；请求跨进程时随 `EngineCoreRequest` 一起走。
`源码落点`：`vllm/multimodal/inputs.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**占位符区间（PlaceholderRange）** — 一个多模态 item 在 prompt token 序列里占的 `[offset, offset + length)` 区间；调度器按它算 encoder 预算，worker 按它把 encoder 输出盖回对应位置。
`源码落点`：`vllm/multimodal/inputs.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**编码器缓存管理器（EncoderCacheManager）** — 引擎侧账本：记录哪些 `mm_hash` 的 encoder 输出还在缓存、各占多少 token；空间不够时按"最老优先"淘汰可回收条目，仍不够就返回 `False` 让调度器推迟该请求。
`源码落点`：`vllm/v1/core/encoder_cache_manager.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**GPU 编码器缓存（EncoderCache）** — worker 侧存放 encoder 输出张量的表，按 `mm_hash` 索引；同一张图在同一批里出现多次时只算一次。
`源码落点`：`vllm/v1/worker/gpu/mm/encoder_cache.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**多模态内容哈希（mm_hash）** — 纯内容哈希、不含适配器前缀：用来跨适配器比较"是不是同一张图"、与远端/外部缓存对齐。它**不是**缓存键（键是下面的 `identifier`）；源码里有变量名叫 `mm_hash` 而值取自 `identifier`，那是历史命名。
`源码落点`：`vllm/multimodal/hasher.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**LoRA（low-rank adaptation）** — 冻结基座权重，只加一对低秩矩阵 `B·A` 做增量；推理时把增量加到原权重上，因此可以在同一份基座权重上服务多个适配器。
`源码落点`：`vllm/lora/` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**适配器（adapter）** — 一份 LoRA 差量权重：每层一对 A/B 矩阵，由 `LoRARequest` 指定并加载进槽位；基座权重不动，所以一份基座能同时服务多个适配器。
`源码落点`：`vllm/lora/lora_model.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**秩（rank / r）** — LoRA 里 A/B 的中间维度：`B·A` 的秩就是 r，决定表达力与显存（每层多 `2·r·(in+out)` 个元素）。`max_lora_rank` 是缓冲区上限，适配器 r 超过即拒绝加载。不要与并行组的 rank 混。
`源码落点`：`vllm/lora/peft_helper.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**LoRA 槽位（lora slot）** — GPU 上同时活跃的适配器编号（`0…max_loras−1`）：权重按槽位 stack 进 buffer，`lora_index_to_id` 把槽位映射到适配器 id，槽位不够时按 LRU 复用。它是 buffer 的行号，不是 KV 槽。
`源码落点`：`vllm/lora/model_manager.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**LoRA 请求（LoRARequest）** — 请求级的适配器描述：名字、本地路径或张量、整数 id；调度器与 worker 用这个 id 找对应权重，所以它是哈希链的一部分。
`源码落点`：`vllm/lora/request.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**LoRA 模型管理器（LoRAModelManager）** — 管理已加载适配器的槽位与 LRU：`max_loras` 个槽位、每个槽位存一个适配器，槽位复用时要把权重换掉并让旧请求失效。
`源码落点`：`vllm/lora/model_manager.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**punica** — 批量 LoRA 的算子层：用 SGMV（分段 gather-matmul）一次为批内不同适配器的 token 算 **LoRA 增量那一半**，base GEMM 仍走原权重/量化 kernel；避免逐请求调用小 kernel。
`源码落点`：`vllm/lora/punica_wrapper/punica_gpu.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**LoRA 解析器（resolver）** — 插件：请求只给名字时，由它决定从哪里取适配器（本地目录、对象存储、模型仓库）；返回 `None` 表示这个请求不归它管。
`源码落点`：`vllm/lora/resolver.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

**EPD（encode–prefill–decode 分离）** — 把多模态 encoder 单独跑成一种实例（`--mm-encoder-only`），embedding 经 EC connector 传给 prefill / decode 实例；省掉每个 P/D 实例各存一份 ViT 与重复编码。
`源码落点`：`vllm/v1/worker/gpu/ec_connector.py` → [第 18 章](../lessons/18-lora-multimodal/README.md)

## 九、部署与传输

**分离式预填充 / 解码（disaggregated prefill / decode）** — 把 prefill 与 decode 放到两组实例上：prefill（P）实例算完把 KV 传给 decode（D）实例，各自按自己的瓶颈选硬件与并行度；同一实例也可以用 `kv_both` 双向复用。
`源码落点`：`vllm/config/kv_transfer.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**连接器角色（kv_role，生产者 / 消费者）** — 一个实例在 KV 传输里发还是收：`kv_producer`（生产者）只发、`kv_consumer`（消费者）只收、`kv_both` 双向。**必填**，缺了直接 `ValueError`，因为它决定协议方向与 `requires_kv_delivery` 的默认值。不要与下面的「连接器侧」混。
`源码落点`：`vllm/config/kv_transfer.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**KV 连接器（KV connector）** — 分离式部署里搬 KV 的抽象：`start_load_kv` / `wait_for_layer_load` / `save_kv_layer` / `wait_for_save` 四个钩子嵌在 forward 过程里，按层做流水，前端只负责建连与元数据。
`源码落点`：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**连接器侧（KVConnectorRole）** — 同一个连接器类在两个进程里各实例化一次：`SCHEDULER` 侧只处理调度元数据与块分配，`WORKER` 侧真正读写显存。它是"实例在哪一侧"，不是上面那个"发还是收"。
`源码落点`：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**连接器工厂（connector factory）** — 按 `kv_transfer_config` 里的名字动态实例化连接器，并允许"多连接器组合"（如先查本地再查远端）；HMA 等能力检查也在这里做，不满足就启动失败。
`源码落点`：`vllm/distributed/kv_transfer/kv_connector/factory.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**握手元数据（handshake metadata）** — 建连前交换的可序列化对端描述（层名、块布局、端口、实例 id）；两侧键必须对得上，多 worker 时要先归并成一份，否则拿不到对方地址。
`源码落点`：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**远端预填充（remote prefill）** — D 侧在请求上打 `kv_transfer_params["do_remote_prefill"]=True`，告诉调度器"这段 KV 不在本地、去 P 侧取"：该请求先挂起等传输，而不是自己重算一遍。
`源码落点`：`vllm/distributed/kv_transfer/kv_connector/v1/base.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**租约（lease）** — P 侧为 D 保留 KV 块的时间窗（默认 30s），D 用心跳续期、到期就释放。它解决"P 不知道 D 还要不要这份 KV"的所有权问题；`remote_blocks_expiry_time` 是握手时测得时钟偏移后换算到 P 时钟域的截止时刻。
`源码落点`：`docs/design/nixl_kv_cache_lease.md` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**NIXL** — NVIDIA 的显存直连传输库：注册 KV 块地址后，对端可以 RDMA/IB 直接读写，不需要先拷到 host；vLLM 用它实现跨实例的 KV 搬运。
`源码落点`：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**Mooncake** — 另一套 KV 传输/存储实现（面向分离式部署的传输引擎），vLLM 以连接器形式接入，语义与 NIXL 连接器一致但后端不同。
`源码落点`：`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**KV 离载（KV offload）** — 把 GPU 上的块搬到更慢更大的层（CPU pinned 内存、盘、对象存储），命中时再搬回；扩展的是"能缓存多少前缀"，代价是搬运延迟。二级层不能直接访问显存，存取一律经 CPU primary tier 中转。
`源码落点`：`vllm/v1/kv_offload/base.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**离载管理器（OffloadingManager）** — 离载的策略层：`lookup` 判断命中、`prepare_load/store` 安排搬运、`on_schedule_end` 回收，具体介质由 backend 实现。
`源码落点`：`vllm/v1/kv_offload/base.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**二级层（secondary tier）** — 离载体系里 CPU 之下的慢层（本地盘、对象存储、P2P）。硬约束是它**不能直接访问 GPU 显存**：写入一律 GPU → CPU primary → 二级层，取回反向级联，所以上行必须经过 CPU 中转。
`源码落点`：`vllm/v1/kv_offload/tiering/base.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**HMA（hybrid memory allocator）** — 混合模型下把不同 KV 结构（全注意力 / 滑动窗口 / Mamba）放进同一个块池的分配器，v1 默认开启；连接器必须显式声明支持 HMA，否则启动直接失败而不是跑出错乱结果。
`源码落点`：`vllm/distributed/kv_transfer/kv_connector/factory.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**容错哨兵（EngineCoreSentinel）** — 引擎核心里的看护者：监控 executor 与 worker 的故障，收到故障后清理被污染的块、重试或缩容，并把状态报给前端。
`源码落点`：`vllm/v1/fault_tolerance/engine_core_sentinel.py` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**EPLB（expert parallel load balancer）** — 专家级负载均衡：统计各专家的 token 数，把热点专家复制成冗余副本、冷门专家合并，再把副本重新分配到各卡。
`源码落点`：`vllm/distributed/eplb/` → [第 19 章](../lessons/19-disaggregated-kv/README.md)

**权重传输（weight transfer）** — 训练侧把最新权重推给推理侧的通道，用于 RL rollout 后的权重热更新；`weight_transfer_config` 是它的配置入口，不启用时整块特性不参与启动。
`源码落点`：`vllm/distributed/weight_transfer/` → [第 5 章](../lessons/05-config-system/README.md)

## 十、可观测与压测

**指标统计（stats）** — 引擎核心每步产出的结构化计数：队列长度、KV 使用率、前缀命中、投机接受率、各阶段耗时；它是 Prometheus 与日志两种出口的共同数据源。
`源码落点`：`vllm/v1/metrics/stats.py` → [第 20 章](../lessons/20-performance-observability/README.md)

**调度器统计（SchedulerStats）** — 引擎每步结束时采一次的快照：running / waiting 队列长度、KV 使用率、前缀缓存命中、投机接受与被抢占数；回答"这一步系统有多忙"只看它。
`源码落点`：`vllm/v1/metrics/stats.py` → [第 20 章](../lessons/20-performance-observability/README.md)

**迭代统计（IterationStats）** — 一次 `EngineCoreOutputs` 里所有请求的增量：本步新 token 的时间戳、ITL 样本、完成请求的统计；TTFT / TPOT 都是按请求把它分组后算出来的。
`源码落点`：`vllm/v1/metrics/stats.py` → [第 20 章](../lessons/20-performance-observability/README.md)

**四段时间（queue / prefill / decode / inference time）** — 排队时间 = 首次 `QUEUED` → 首次 `SCHEDULED`；预填充时间 = 首次 `SCHEDULED` → 首个 `NEW_TOKENS`；解码时间 = 首个 → 最后一个 `NEW_TOKENS`；推理时间 = 首次 `SCHEDULED` → 最后一个 `NEW_TOKENS`，即预填充 + 解码。
`源码落点`：`vllm/v1/metrics/stats.py` → [第 20 章](../lessons/20-performance-observability/README.md)

**TTFT（time to first token）** — 请求进入前端到**前端处理完第一个输出 token** 的时间；终点不是 GPU 产出该 token 的时刻，两者差一次 IPC 往返加前端排队，所以 TTFT 恒大于一次 forward，且包含 queue + prefill + 前端开销。
`源码落点`：`vllm/v1/metrics/stats.py` → [第 20 章](../lessons/20-performance-observability/README.md)

**TPOT（time per output token）** — 每请求一个样本：`decode_time / (num_generation_tokens − 1)`；`(端到端 − TTFT)/(n − 1)` 是它的近似写法（服务端差首 token 的前端处理段），`vllm bench` 又排除 n ≤ 1 的请求，两处数字本来就不等。
`源码落点`：`vllm/v1/metrics/stats.py` → [第 20 章](../lessons/20-performance-observability/README.md)

**ITL（inter-token latency）** — 相邻两次流式输出之间的墙钟间隔；一次输出只含一个 token 时约等于 TPOT，输出含多个 token（投机、跳步）时会与 TPOT 分叉。
`源码落点`：`vllm/v1/metrics/stats.py` → [第 20 章](../lessons/20-performance-observability/README.md)

**Prometheus 日志器（PrometheusStatLogger）** — 把 `IterationStats` 翻译成 Prometheus 的 Counter/Histogram/Gauge 并注册到 registry，由 `/metrics` 端点暴露。
`源码落点`：`vllm/v1/metrics/loggers.py` → [第 20 章](../lessons/20-performance-observability/README.md)

**性能剖析（profiler）** — 把 torch profiler / nsys / 自定义 trace 挂到 worker 上抓一段 forward：用来区分"kernel 慢"与"没活干（空转等调度）"。
`源码落点`：`vllm/profiler/` → [第 20 章](../lessons/20-performance-observability/README.md)

**基准（vllm bench）** — 官方压测入口：`bench serve` 打在线吞吐与延迟，`bench throughput` 测离线批处理；读数要连同并发、输入输出长度与到达突发度一起看。
`源码落点`：`vllm/benchmarks/` → [第 20 章](../lessons/20-performance-observability/README.md)

**突发度（burstiness）** — 请求到达过程偏离泊松的程度：1.0 是泊松到达，>1 表示请求成簇到达；同样 QPS 下两者给出完全不同的 TTFT 与队列长度，所以 bench 读数必须带上它。
`源码落点`：`vllm/benchmarks/serve.py` → [第 20 章](../lessons/20-performance-observability/README.md)

## 符号与缩写

| 缩写 | 全称 | 一句话 |
|---|---|---|
| TP | tensor parallel | 张量并行：同层权重切多卡，层内 all-reduce |
| PP | pipeline parallel | 流水线并行：按层切卡，卡间传激活 |
| DP | data parallel | 数据并行：复制整份模型，请求分给副本 |
| EP | expert parallel | 专家并行：MoE 专家分散到不同卡 |
| DCP | decode context parallel | 解码上下文并行：decode 时把 KV 序列维切多卡 |
| KV | key / value | 注意力里的键值对，也是 KV cache 的简称 |
| MLA | multi-head latent attention | 低秩压缩 KV 的注意力结构 |
| GQA | grouped-query attention | 多个 query 头共享一组 KV 头 |
| MoE | mixture of experts | 稀疏专家混合：每 token 只走 top-k 个 FFN |
| SSE | server-sent events | 流式回包格式，`data: {...}\n\n` |
| TTFT | time to first token | 首 token 延迟（秒） |
| TPOT | time per output token | 每输出 token 平均耗时（秒） |
| ITL | inter-token latency | 相邻流式输出间隔（秒） |
| MM | multi-modal | 多模态（图/音/视频） |
| EPLB | expert parallel load balancer | 专家并行下的负载均衡与冗余专家 |
| NIXL | NVIDIA inference transfer library | 显存直连的 KV 传输库 |
| max_num_batched_tokens | — | 调度步的 token 预算 |
| max_num_seqs | — | 调度步内最大并发请求数 |

## 英文名 / 缩写 → 词条

按英文字母序排；`grep`/Ctrl-F 命中英文词后直接跳右侧中文词条（同一格里用 `·` 分隔多个词条）。

| 英文 / 缩写 | 对应词条 |
|---|---|
| adapter | 适配器（adapter） |
| admission | 准入（admission） |
| bind / connect · identity | ZMQ 通道（socket 对） |
| block · page | 块（block / 逻辑块） · 页（page） · 物理块（physical block / KVCacheBlock） |
| block hash | 块哈希（block hash） |
| burstiness | 突发度（burstiness） |
| busy loop | 忙循环（busy loop） |
| chunked prefill | 分块预填充（chunked prefill） |
| connector | KV 连接器（KV connector） · 连接器工厂（connector factory） |
| CUDA Graph · capture | CUDA Graph · 图捕获（graph capture） · 捕获尺寸（cudagraph_capture_sizes） |
| EAGLE · MTP · n-gram | EAGLE · MTP（multi-token prediction） · n-gram 投机 |
| EPD | EPD（encode–prefill–decode 分离） |
| EPLB | EPLB（expert parallel load balancer） |
| handshake metadata | 握手元数据（handshake metadata） |
| HMA | HMA（hybrid memory allocator） |
| identifier · mm_hash · mm feature | 多模态标识（identifier） · 多模态内容哈希（mm_hash） · 多模态特征（mm feature） |
| ITL · TTFT · TPOT | ITL（inter-token latency） · TTFT（time to first token） · TPOT（time per output token） |
| kv_role · kv_producer · kv_consumer · kv_both | 连接器角色（kv_role，生产者 / 消费者） |
| KVConnectorRole | 连接器侧（KVConnectorRole） |
| lease | 租约（lease） |
| lora slot · rank (r) | LoRA 槽位（lora slot） · 秩（rank / r） |
| offload · tier | KV 离载（KV offload） · 二级层（secondary tier） · 离载管理器（OffloadingManager） |
| PlaceholderRange | 占位符区间（PlaceholderRange） |
| punica | punica |
| queue / prefill / decode / inference time | 四段时间（queue / prefill / decode / inference time） |
| rank · local_rank · data_parallel_rank | rank（并行组内的编号） |
| resolver | LoRA 解析器（resolver） |
| slot | KV 槽（slot） · LoRA 槽位（lora slot） |
| xgrammar · guidance · outlines | xgrammar · guidance · outlines |
