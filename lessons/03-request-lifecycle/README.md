# 第 3 章：一次请求的完整旅程（端到端时序）

前两章给了静态地图：有哪些进程、为什么这么分层。这一章把地图连成线——一条
`POST /v1/chat/completions` 从进入 uvicorn 到最后一个 SSE 帧 `data: [DONE]`，中间
经过哪些函数、跨了几次进程边界、每次对象形态变化留下了什么、丢掉了什么。本章**只写
主干与接口**，每一站的内部实现只给一句话点名并链接到后续章节：端到端时序最容易记错
的不是细节，而是**顺序与边界**。

## 本课定位

### 你将学会

- 说出 `/v1/chat/completions` 的完整路由注册链，并指出
  `vllm/entrypoints/openai/api_server.py` 在本 commit 只是废弃兼容层。
- 复述四种对象形态（`ChatCompletionRequest` → `EngineInput` →
  `EngineCoreRequest` → `Request`）各自新增与丢弃的字段。
- 说清 `AsyncLLM` 与 `EngineCore` 各在哪个进程、用哪对 ZMQ socket、以哪种消息类型
  通信，以及增量怎么回到前端。
- 逐步复述 `EngineCore.step()` 的动作顺序，指出 KV 分配、grammar bitmask、采样、
  KV 释放的位置；追踪一个 token 从 `EngineCoreOutputs.new_token_ids` 到 SSE 帧
  `delta.content` 的中间对象，并指出谁写 `data: [DONE]`。
- 画出客户端断连后 abort 的双通道路径，并用一张表说明每一跳的代价。

### 前置知识

- [第 1 章 项目全景](../01-project-map/README.md)：`vllm/entrypoints` 与 `vllm/v1`
  的分工。
- [第 2 章 架构亮点](../02-architecture-highlights/README.md)：三类进程与"调度按
  token 预算而非阶段"的结论，本章把它们落到行号。
- 概念：ASGI 与 `StreamingResponse`、SSE。**ZMQ 不需要预先学过**：第六节开头有
  一个十行左右的"最小知识"小框（三句话 + 一个结论），读完就够用。

### 本章不深入

| 内容 | 留给 |
|---|---|
| 路由、中间件、鉴权、错误码、`--api-server-count` | [第 4 章](../04-openai-server/README.md) |
| chat template、多模态占位符、`SamplingParams` 校验 | [第 6 章](../06-input-processing/README.md) |
| `EngineCore` 构造、握手、DP 协调、`sleep`/`wake_up` | [第 7 章](../07-engine-core/README.md) |
| token 预算、三队列、抢占策略 | [第 8 章](../08-scheduler/README.md) |
| `BlockPool`、block table、前缀缓存哈希链 | [第 9 章](../09-kv-cache/README.md) |
| stop 判定顺序、`RequestOutputKind` 语义 | [第 10 章](../10-output-processing/README.md) |
| `collective_rpc`、TP/PP 通信组、`InputBatch`、CUDA Graph | [第 11](../11-executor-worker/README.md) / [12](../12-model-runner/README.md) 章 |
| `StructuredOutputManager` 与 grammar 后端 | [第 17 章](../17-structured-output/README.md) |

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码落点 |
|---|---|---|---|
| 前端 | frontend | API server 进程里**除引擎循环以外**的部分：协议、模板渲染、tokenize、反分词、SSE 拼包 | `vllm/v1/engine/async_llm.py` |
| 引擎核心 | engine core | 跑调度器与 KV 管理、向 worker 派活的独立进程 | `vllm/v1/engine/core.py` |
| 忙循环 | busy loop | 引擎核心的主循环，没请求时也 poll 而不让出 CPU | `vllm/v1/engine/core.py:1860` |
| IO 线程 | IO thread | 引擎核心里两个只做 socket↔队列搬运的线程，与 busy loop 并行 | `vllm/v1/engine/core.py:1467` |
| ZMQ | ZeroMQ | 前端↔引擎核心之间的消息库；本节第六节只用它的四种 socket | `vllm/v1/engine/core_client.py` |
| 引擎内队列 | `input_queue`/`output_queue`/`aborts_queue` | 引擎核心内部三个线程安全队列 | `vllm/v1/engine/core.py:1391` |
| worker | worker | 每 GPU 一个进程，加载权重并 forward | `vllm/v1/worker/gpu_worker.py` |
| 引擎请求 | `EngineCoreRequest` | 前端发给引擎核心的线格式（`msgspec.Struct`） | `vllm/v1/engine/__init__.py` |
| 请求 | `Request` | 引擎核心内部可变状态对象，调度器的操作单位 | `vllm/v1/request.py` |
| 调度步 | scheduling step | 一次 `schedule()` + 一次执行 + 一次 `update_from_output()` | `vllm/v1/engine/core.py` |
| 调度输出 | `SchedulerOutput` | 调度器给 worker 的"这一步要算什么" | `vllm/v1/core/sched/output.py` |
| 中断 | abort | 请求在引擎侧标 `FINISHED_ABORTED` 并释放 KV | `vllm/v1/core/sched/scheduler.py` |
| 反分词 | detokenize | token id → 文本；增量式，需防乱码与 stop string 漏判 | `vllm/v1/engine/detokenizer.py` |
| 语法位掩码 | grammar bitmask | 结构化输出在采样前施加的 logits 掩码 | `vllm/v1/core/sched/output.py` |
| 负载感知调用 | `@load_aware_call` | 只在开 `--enable-server-load-tracking` 时维护在飞请求计数，**不做限流** | `vllm/entrypoints/serve/utils/api_utils.py:186` |

## 一、全景：三类进程与一条请求的横向时序

进程数公式见 `docs/design/arch_overview.md:103-113`。API server 侧是 uvicorn +
`OpenAIServingChat` + `AsyncLLM`（含渲染、`InputProcessor`、`OutputProcessor`、
`Detokenizer`、`AsyncMPClient`）；worker 侧是 `WorkerProc` → `GPUModelRunner` →
`Sampler`；引擎核心侧的结构见本节末尾的循环说明。

```text
 client             API server (AsyncLLM)          engine core                  worker
   |                       |                           |                             |
   |-- POST /v1/chat ----->|                           |                             |
   |                       | 1 pydantic 校验            |                             |
   |                       | 2 render + tokenize (CPU)  |                             |
   |                       | 3 process_inputs → EngineCoreRequest                     |
   |                       | 4 add_request_async ═ZMQ ROUTER→DEALER═>                 |
   |<== (可选) 首帧 role ==|                           | 5 输入线程解码              |
   |                       |                           | 6 Request + grammar_init    |
   |                       |                           | 7 schedule() → SchedulerOutput
   |                       |                           | 8 execute_model
   |                       |                           |      ═rpc_broadcast_mq═> forward
   |                       |                           | 9 get_grammar_bitmask       |
   |                       |                           |10 sample_tokens
   |                       |                           |      ═rpc_broadcast_mq═> sampler
   |                       |                           |<═ ModelRunnerOutput ═       |
   |                       |<═ZMQ PUSH/PULL═ EngineCoreOutputs                         |
   |                       |12 detokenize → RequestOutput|                            |
   |<== data: {...}\n\n ===|                           |                             |
   |    …… 后续每个调度步重复 5—12 ……                    |                             |
   |<== data: [DONE]\n\n ==|                          |                             |
```

这张图画的是**默认情形**（`max_concurrent_batches == 1`，即没有批队列、没有 PP）。
若异步调度开启（`max_concurrent_batches > 1`），引擎核心改走
`step_with_batch_queue`，同一时刻可能有两三步在飞，"一步一收"的节奏随之改变。

图里有两条进程边界、两种完全不同的通道：**前端↔引擎核心是 ZMQ**（第 4、11 步）；
**引擎核心↔worker 不是 ZMQ**，是 `multiprocessing` 之上的共享内存广播队列
`rpc_broadcast_mq`（实现在 `vllm/distributed/device_communicators/shm_broadcast.py:498`
的 `MessageQueue`），第 8、10 步的请求与结果都从这里走，细节见第 11 章。

引擎核心里其实是**一个忙循环加两个 IO 线程**（`vllm/v1/engine/core.py:1467`）：

- 输入 IO 线程 poll ZMQ，把解出来的消息塞进 `input_queue`（`core.py:1391`）；
- 忙循环（`core.py:1860` 的 `run_busy_loop`）消费 `input_queue`，调 `step()`；
- 输出 IO 线程把 `output_queue`（`core.py:1392`）里的 `EngineCoreOutputs` 写回 ZMQ；
- 另有 `aborts_queue`（`core.py:283`），让中断抢在下一步 forward 之前被处理。

## 二、第一站：HTTP 从哪个 ASGI 路由进入

`vllm/entrypoints/openai/api_server.py` 只有 59 行，第 24-30 行先发
`DeprecationWarning`：它现在只把 `vllm/entrypoints/launchers/` 里的函数重新导出。
真正的装配在 launchers 里，这是本 commit 与旧文章差别最大的地方。

```text
vllm serve → cli/serve.py:157              uvloop.run(run_server(args))
  launchers/api_server/entry.py:164        run_server → run_server_worker
    ├─ entry.py:94                         AsyncLLM.from_vllm_config
    ├─ entry.py:136  build_app → launchers/app.py:45  register_api_routers
    │    └─ routers.py:55-60 → generate/api_router.py:29
    │         └─ openai/chat_completion/api_router.py:116  include_router
    └─ entry.py:137                        init_app_state（构造 OpenAIServingChat）
```

两个容易漏的细节。其一，路由不是无条件注册的：`routers.py:55` 只在
`"generate" in supported_tasks` 时装这组路由，纯 pooling 模型的进程里
`/v1/chat/completions` 根本不存在。其二，handler 是查 `app.state` 拿 serving 对象的
（`api_router.py:35-36`），对象由 `init_app_state` 放进
`app.state.openai_serving_chat`（`generate/api_router.py:148-152`）——这是
`--api-server-count > 1` 时每个进程各持有一个引擎客户端的基础。

`vllm/entrypoints/openai/chat_completion/api_router.py:43-85`（省略错误码表与
`metrics_header`）

```python
@router.post(
    "/v1/chat/completions",
    dependencies=[Depends(validate_json_request)],
    **json_or_sse_responses(ChatCompletionResponse, ChatCompletionStreamResponse, {…}),
)
@with_cancellation
@load_aware_call
async def create_chat_completion(request: ChatCompletionRequest, raw_request: Request):
    handler = chat(raw_request)
    if handler is None:
        raise NotImplementedError("The model does not support Chat Completions API")

    generator = await handler.create_chat_completion(request, raw_request)

    if isinstance(generator, ErrorResponse):
        return JSONResponse(
            content=generator.model_dump(), status_code=generator.error.code
        )
    elif isinstance(generator, ChatCompletionResponse):
        return JSONResponse(
            content=generator.model_dump(),
            headers=metrics_header(metrics_header_format),
        )

    args = getattr(raw_request.app.state, "args", None)
    keep_alive_interval = getattr(args, "sse_keep_alive_interval", 0)
    return StreamingResponse(
        content=with_sse_keep_alive(generator, float(keep_alive_interval)),
        media_type="text/event-stream",
    )
```

`@load_aware_call`（`vllm/entrypoints/serve/utils/api_utils.py:186-232`）**不做限流、
也不拒绝请求**：它只在开启 `--enable-server-load-tracking` 时给
`app.state.server_load_metrics` 做 +1/−1（`/load` 端点读这个数），开关没开时是个透明
包装（`api_utils.py:196-197` 直接 `return await func(...)`）。真正会拒绝请求的是第 8 章
的排队上限。

装饰器顺序比三段返回分支更重要：`@with_cancellation` 紧贴 handler，把 handler 跑成
task，同时并行跑 `listen_for_disconnect`，谁先完成就取消另一个
（`vllm/entrypoints/serve/utils/api_utils.py:68-110`）。**断连感知在这里发生，不在
引擎里**；返回 `StreamingResponse` 之后改由响应对象自己监听（`api_utils.py:85-88`），
这决定了第九节 abort 的触发者。返回 `StreamingResponse` 也意味着此刻生成器一行都没
执行，循环要等 uvicorn 第一次 `send()` 才被驱动。

## 三、第二站：协议对象 → 渲染后的输入（`EngineInput`）

`create_chat_completion` 是薄壳（只校验 `messages` 非空），随后进入
`_create_chat_completion`（`serving.py:316`）：渲染、决定采样参数、拿到
`AsyncGenerator[RequestOutput, None]`。

采样参数由 `request.to_sampling_params(max_tokens, self.default_sampling_params)`
产生（`serving.py:374-381`，实现在
`vllm/entrypoints/openai/chat_completion/protocol.py:779`）：它把 OpenAI 的
`temperature/top_p/stop/logit_bias/…` 摊平成 `vllm/sampling_params.py` 的
`SamplingParams`，并把 `response_format` 翻译成结构化输出的 grammar 配置（见
[第 17 章](../17-structured-output/README.md)），所以引擎核心拿到的不是 JSON
schema，而是"这条请求要不要 grammar"。生成器来自
`self.engine_client.generate(engine_input, sampling_params, sub_request_id, ...)`
（`serving.py:411-423`），`priority`/`data_parallel_rank`/`session_id` 也在这里从
请求头与 args 读出。

`engine_input` 的类型是 `EngineInput`（`vllm/inputs/engine.py:283`），文本请求落到
`TokensInput`，字段只有 `type`、`prompt_token_ids`、可选 `prompt`、`cache_salt`、
`prompt_echo_mask`、`prompt_token_offsets`（`vllm/inputs/engine.py:36-50`）。

**这一步丢了什么。** `messages` 的嵌套结构被 chat template 压平后就不存在了；
`tools` 的语义被拆到 prompt 文本与 `SamplingParams`（grammar）两处；`stream`、
`model` 这些纯 HTTP 概念留在前端。多模态请求例外：`MultiModalInput` 会带
`mm_kwargs`/`mm_hashes`/`mm_placeholders`（`vllm/inputs/engine.py:135-160`），是跨
进程传输里最贵的部分。渲染与 tokenize 都在 **API server 进程**完成
（`serving.py:268-288`）：引擎核心没有 tokenizer。

## 四、第三站：`EngineInput` → `EngineCoreRequest`

`AsyncLLM.add_request` 区分两种入参：已渲染的 dict 走同步 `process_inputs`，原始
prompt 走 `process_inputs_async`（`vllm/v1/engine/async_llm.py:508-540`）；chat 路径
永远是前者。

`vllm/v1/engine/input_processor.py:592-609`

```python
        return EngineCoreRequest(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids,
            prompt_embeds=prompt_embeds,
            prompt_is_token_ids=prompt_is_token_ids,
            mm_features=mm_features,
            sampling_params=sampling_params,
            pooling_params=pooling_params,
            arrival_time=arrival_time,
            lora_request=lora_request,
            cache_salt=decoder_input.get("cache_salt"),
            priority=priority,
            data_parallel_rank=data_parallel_rank,
            trace_headers=trace_headers,
            resumable=resumable,
            session_id=session_id,
            kv_hints=kv_hints,
        )
```

构造之前有四类动作：参数校验与补全（`input_processor.py:417-541`，含 `max_tokens`
补成 `max_model_len - prompt_len`、合入 generation config 与 tokenizer 的 eos）；
`sampling_params` 克隆（`:486`，注释写着
`# TODO: can we avoid cloning here in multiproc case?`）；多模态特征摊平
（`:547-590`）；请求 ID 随机化（`:375-392`，外部 ID 存进 `external_req_id`，
`request_id` 改成 `f"{external}-{uuid8}"`，使两个客户端用同一 ID 也不撞车）。

| 方向 | 字段 | 为什么 |
|---|---|---|
| 新增 | `request_id` / `external_req_id` | 内部唯一 ID 与对外 ID 分离，abort 需要双寻址 |
| 新增 | `arrival_time`、`priority`、`client_index`、`trace_headers` | 调度与路由元数据，只在前端产生 |
| 新增 | `abort_immediately`、`resumable`、`session_id`、`kv_hints` | 控制面字段，与推理本身无关 |
| 丢弃 | `messages`、`tools`、`stream`、`stream_options`、`model` | 前端概念，引擎不需要 |
| 丢弃 | `prompt_token_offsets`、`prompt_echo_mask` | 只用于文本回显，留在渲染结果里 |
| 换结构保留 | `prompt_token_ids` | 前端把 `list[int]` 打包成 `int32` ndarray 走出带帧，引擎侧解成 numpy 视图，不为每个 token 构造 Python int（第六节 `_with_packed_prompt`） |

完整字段见 `vllm/v1/engine/__init__.py:186-256`。它是
`msgspec.Struct(array_like=True, omit_defaults=True, gc=False)`：`array_like` 让它
按位置序列化成 msgpack 数组（省掉 key 字符串），`gc=False` 让它不进循环 GC。

## 五、第四站：`EngineCoreRequest` → `Request`

`EngineCoreRequest` 到达引擎核心后先被转成 `Request`，且是在 **输入 IO 线程**里完成，
不是 busy loop：

`vllm/v1/engine/core.py:1295-1340`（省略注释与 watermark 分支）

```python
    def preprocess_add_request(self, request: EngineCoreRequest) -> tuple[Request, int]:
        """Preprocess the request.

        This function could be directly used in input processing thread to allow
        request initialization running in parallel with Model forward
        """
        # …
        if self.mm_receiver_cache is not None and request.mm_features:
            request.mm_features = self.mm_receiver_cache.get_and_update_features(
                request.mm_features
            )
        # …
        frontend_hashes = frontend_block_hashes(request, self.prefix_hash_config)
        req = Request.from_engine_core_request(
            request, self.request_block_hasher, frontend_hashes
        )
        if req.use_structured_output:
            # …
            self.structured_output_manager.grammar_init(req)
        return req, request.current_wave
```

三个动作值得记住。**多模态接收缓存**：前端算过的哈希在这里换成引擎侧缓存句柄。
**前缀缓存哈希**：接上前端按 `PrefixHashConfig` 算好的块哈希，其余由
`Request.update_block_hashes()` 增量补齐（`vllm/v1/request.py:305-308`）；为什么哈希
在前端算见 [第 9 章](../09-kv-cache/README.md)。**grammar 初始化是异步的**：
`grammar_init` 只把编译任务丢出去，请求初始状态因此是
`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（`vllm/v1/request.py:123-124`），调度器每步
检查编译完没有（`vllm/v1/core/sched/scheduler.py:3868-3879`），没好就跳过。

`Request.from_engine_core_request`（`vllm/v1/request.py:261-290`）是"哪些字段活到
调度器"的唯一权威清单。**没传的三个**最值得记：`data_parallel_rank`、
`current_wave`（DP 路由用，在 `EngineCore.add_request(request, request_wave)` 参数里
就地消费，`vllm/v1/engine/core.py:561-605`）、`external_req_id`（只活在前端）。

`Request.__init__`（`vllm/v1/request.py:64-259`）新增的字段很多，本章只记四个（其余
在用到它们的章节讲）：`num_computed_tokens`（调度器写、worker 读，"这条请求算到哪了"）、
`_all_token_ids`（追加式 token 账本，前缀缓存哈希的输入）、`block_hashes`（每步增量
补齐）、`num_output_placeholders`（异步调度下"在飞但还没落地"的输出占位数）。另有一处
结构替换：`prompt_token_ids` 被包成 `TokenBuffer`（`request.py:142-144`），定长数组支撑
的只读序列，比 `list[int]` 少一层指针。

## 六、第五站：跨进程投递（ZMQ 双通道）

> **最小必要知识：ZMQ 的四种 socket**
>
> ZMQ 是消息库，不是 HTTP 框架。本节只用它两对 socket，记住三条就够：
> 1. socket 是**单向管道**，`bind` 的一方占住地址、`connect` 的一方连过来——
>    所以"前端 bind"意味着前端先创建地址，引擎核心后连；
> 2. `ROUTER/DEALER` 能在一条连接上按第一帧的 `identity` 把消息投给**指定**对端，
>    这是 DP>1 时"把这个请求发给 rank 3"的前提；
> 3. `PUSH/PULL` 没有回包，天然适合"多对一汇聚"。
>
> 结论：入方向要定址 → 用 ①②（前端 `ROUTER`、引擎核心 `DEALER`）；出方向只要汇聚
> → 用 ③（引擎核心 `PUSH`、前端 `PULL`）。第 7 章讲握手与故障处理。

前端与引擎核心之间只有两条单向通道，都是**前端 bind、引擎核心 connect**：

| 方向 | socket 组合 | 地址 | 消息 |
|---|---|---|---|
| 入 | `ROUTER`（前端）↔ `DEALER`（引擎核心） | `ipc://` 或 `tcp://` | 首帧是 `EngineCoreRequestType` 单字节，其后是 msgspec 帧 |
| 出 | `PUSH`（引擎核心）↔ `PULL`（前端） | 同上 | `EngineCoreOutputs` 的 msgpack 帧 |

前端 bind 在 `vllm/v1/engine/core_client.py:716-725`；地址由
`get_engine_zmq_bind_addresses` 决定，同机是 `ipc://`（Unix domain socket），跨机
DP 是 `tcp://host:0`（`vllm/v1/engine/utils.py:1170-1178`）。引擎核心侧 connect 在
`vllm/v1/engine/core.py:2266-2273`（`DEALER`，带 `identity`）与 `core.py:2374-2379`
（`PUSH`）。入方向用 ROUTER/DEALER 是因为要按 engine 身份定址（DP>1 时一个前端要发
给特定 rank）；出方向是多对一汇聚，PUSH/PULL 的负载均衡语义正好，且不需回包。

**`:0` 只是声明，connect 方拿到的从来不是 0。** 端口在子进程启动**之前**就已定下，
有两条路：

- 单前端进程（默认）：`MPClient` 先 bind，再用 `getsockopt(zmq.LAST_ENDPOINT)` 把内核
  分配的端口读回来（`core_client.py:729-736`），把**解析后的地址**传给
  `launch_core_engines`（`core_client.py:738`），子进程才 connect。
- 多 API server：CLI supervisor 在 `launch_core_engines` **之前**调
  `bind_engine_zmq_listeners`（`vllm/entrypoints/cli/serve.py:355-357`）。它建的是原始
  `socket.socket` listener，`getsockname()` 拿到真实端口后改写地址
  （`vllm/utils/network_utils.py:446-448`）；监听 fd 随进程启动传给**前端进程**，前端
  建 ZMQ socket 时用 `ZMQ_USE_FD` 接管它而不是重新 bind（`network_utils.py:403-404`，
  `core_client.py:695-708` 传入 `listener=`）。这条链路第 4 章 9.3 会再走一遍。

`ipc://` 路径由 `get_open_zmq_ipc_path()` 生成：`ipc://{VLLM_RPC_BASE_PATH}/{uuid4()}`
（`vllm/utils/network_utils.py:175-177`），`VLLM_RPC_BASE_PATH` 默认是系统临时目录
（`vllm/envs.py:752-754`）；文件由 listener 的 `cleanup()` 在退出时 unlink
（`network_utils.py:39-43`），进程被 kill 时残留的 socket 文件是无害的，下次用新 uuid。

`vllm/v1/engine/core_client.py:1323-1342`

```python
    def _send_input(
        self,
        request_type: EngineCoreRequestType,
        request: Any,
        engine: EngineIdentity | None = None,
    ) -> Awaitable[Any]:
        if engine is None:
            engine = self.core_engine

        message = (request_type.value, *self.encoder.encode(request))
        return self._send_input_message(message, engine)

    def _send_input_message(
        self, message: tuple[bytestr, ...], engine: EngineIdentity
    ) -> Awaitable[Any]:
        self.ensure_alive()
        # Any zero-copy tensor/ndarray frames are kept alive by zmq itself
        # until it's finished sending them (there is a ref chain from the underlying
        # memoryview back to the original owning tensor/ndarray).
        return self.input_socket.send_multipart((engine,) + message, copy=False)
```

`message` 是**帧元组**：第一帧是单字节类型，其余来自 `encoder.encode()`；`copy=False`
让 zmq 直接引用 Python 侧 buffer，所以发送方在 zmq 报告完成前不能释放它（注释里那条
引用链就是这个意思）。

`vllm/v1/engine/core_client.py:1381-1388`

```python
    async def add_request_async(self, request: EngineCoreRequest) -> None:
        request.client_index = self.client_index
        await self._send_input(EngineCoreRequestType.ADD, _with_packed_prompt(request))
        self._ensure_output_queue_task()

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        if request_ids and not self.resources.engine_dead:
            await self._send_input(EngineCoreRequestType.ABORT, request_ids)
```

`_with_packed_prompt`（`core_client.py:87-94`）把 `list[int]` 的 prompt id 转成
`np.frombuffer(array("i", ...), dtype=np.int32)`：长 prompt 走出带帧，引擎侧解码后是
一个视图，不必为每个 token 建 Python int。消息类型定义在
`vllm/v1/engine/__init__.py:388-400`，用单字节而非枚举整数是为省一次编码。

引擎核心侧收消息在输入 IO 线程：

`vllm/v1/engine/core.py:2307-2356`（省略部分注释与错误分支）

```python
            while True:
                for input_socket, _ in poller.poll():
                    # (RequestType, RequestData)
                    type_frame, *data_frames = input_socket.recv_multipart(copy=False)
                    # …
                    request_type = EngineCoreRequestType(bytes(type_frame.buffer))

                    # Deserialize the request data.
                    request: Any
                    if request_type == EngineCoreRequestType.ADD:
                        req: EngineCoreRequest = add_request_decoder.decode(data_frames)
                        try:
                            request = self.preprocess_add_request(req)
                        except MultiModalCacheMissError as e:
                            # …
                            self._handle_mm_cache_miss(req, e)
                            continue
                        except VLLMValidationError as e:
                            # …
                            self._handle_request_validation_error(req, e)
                            continue
                        # …
                    else:
                        request = generic_decoder.decode(data_frames)

                        if request_type == EngineCoreRequestType.ABORT:
                            # Aborts are added to *both* queues, allows us to eagerly
                            # process aborts while also ensuring ordering in the input
                            # queue to avoid leaking requests. This is ok because
                            # aborting in the scheduler is idempotent.
                            self.aborts_queue.put_nowait(request)

                    # Push to input queue for core busy loop.
                    self.input_queue.put_nowait((request_type, request))
```

`ADD` 分支在 IO 线程里就做完了 `preprocess_add_request`，所以进 `input_queue` 的是
`(Request, wave)` 元组——这正是 `_handle_client_request` 里
`req, request_wave = request`（`core.py:2043`）能解包的原因。ABORT 同时进
`aborts_queue`（抢先：`core.py:733` 让它在当前 step 的 forward 结束前就被处理）与
`input_queue`（保序：不因队列顺序而泄漏）——注意这里的"两个队列"指这两个，不含
`output_queue`。

回收侧由输出 IO 线程与前端两段循环对接。引擎核心侧
（`vllm/v1/engine/core.py:2392-2419`）从 `output_queue` 取
`(client_index, outputs)`，用 `encode_into(outputs, buffer)` 写进可复用的 bytearray
再按 `client_index` 发出；`pending`/`reuse_buffers` 是手写缓冲池——每个 step 都产生
一份 `EngineCoreOutputs`，每步新分配会把 GC 压力变成尾延迟抖动。

前端侧先由 `AsyncMPClient._ensure_output_queue_task`
（`core_client.py:1256-1310`）的 ZMQ 读循环 `recv_multipart(copy=False)` →
`decoder.decode` → `outputs_queue.put_nowait`，再由 `output_handler` 消费：

`vllm/v1/engine/async_llm.py:905-950`（省略缓存与统计分支）

```python
                while True:
                    # 1) Pull EngineCoreOutputs from the EngineCore.
                    outputs = await engine_core.get_output_async()
                    num_outputs = len(outputs.outputs)
                    # …
                    engine_core_outputs = outputs.outputs
                    for start in range(0, num_outputs, chunk_size):
                        end = start + chunk_size
                        outputs_slice = engine_core_outputs[start:end]
                        # 2) Process EngineCoreOutputs.
                        processed_outputs = output_processor.process_outputs(
                            outputs_slice, outputs.timestamp, iteration_stats,
                            weight_version=outputs.weight_version,
                        )
                        # NOTE: RequestOutputs are pushed to their queues.
                        assert not processed_outputs.request_outputs

                        # Allow other asyncio tasks to run between chunks
                        if end < num_outputs:
                            await asyncio.sleep(0)

                        # 3) Abort any reqs that finished due to stop strings.
                        if processed_outputs.reqs_to_abort:
                            await engine_core.abort_requests_async(
                                processed_outputs.reqs_to_abort
                            )
```

## 七、第六站：`EngineCore.step()` 的一个调度步

busy loop 是 `EngineCoreProc.run_busy_loop`（`core.py:1860-1871`）：
`_process_input_queue()` → `_process_engine_step()`，后者调 `self.step_fn()` 并把
`(engine_index, outputs)` 塞进 `output_queue`（`core.py:1928-1946`）。`step_fn` 在构造
时选定：无批队列是 `step`，有批队列（PP 或异步调度）是 `step_with_batch_queue`
（`core.py:274-275`）。本节只讲 `step`。

`vllm/v1/engine/core.py:710-740`

```python
    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        """Schedule, execute, and make output.

        Returns tuple of outputs and a flag indicating whether the model
        was executed.
        """
        # Check for any requests remaining in the scheduler - unfinished,
        # or finished and not yet removed from the batch.
        if not self.scheduler.has_requests():
            return {}, False
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        if scheduler_output.total_num_scheduled_tokens > 0:
            self.num_executed_steps += 1
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
        with self.log_error_detail(scheduler_output):
            model_output = self._wait_for_output(future)
            if model_output is None:
                model_output = self.model_executor.sample_tokens(grammar_output)
        iteration_details = self._untimed_iteration_details(scheduler_output)

        # Before processing the model output, process any aborts that happened
        # during the model execution.
        self._process_aborts_queue()
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self._attach_iteration_details(engine_core_outputs, iteration_details)
        self._attach_weight_version(engine_core_outputs)

        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

| # | 动作 | 行 | 说明 |
|---|---|---|---|
| 1 | `scheduler.has_requests()` | 718 | 空转判断，没请求直接返回，不碰 GPU |
| 2 | `scheduler.schedule()` | 720 | 本步唯一的"计划"来源，返回 `SchedulerOutput` |
| 3 | `execute_model(non_block=True)` | 723 | 立刻返回 `Future`，不阻塞 |
| 4 | `get_grammar_bitmask()` | 724 | grammar 掩码在 **forward 期间**用 CPU 算；本步无结构化输出请求时返回 `None`，零开销 |
| 5 | `_wait_for_output(future)` | 726 | **真正的同步点**，等 worker 回 `ModelRunnerOutput` |
| 6 | `sample_tokens(grammar_output)` | 728 | 只有 forward 没顺带采样（`Future` 为 `None`）才走 |
| 7 | `_process_aborts_queue()` | 733 | forward 期间到达的 abort 在这里落地 |
| 8 | `update_from_output()` | 734 | 追加 token、判停、释放 KV、生成 `EngineCoreOutputs` |
| 9 | `_attach_iteration_details` / `_attach_weight_version` | 737-738 | 给统计与权重版本打标 |

**KV 分配在第 2 步内部**，不在 step 自己的函数体：

`vllm/v1/core/sched/scheduler.py:914-925`

```python
            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break
```

`allocate_slots` 返回 `None` 就进入抢占分支（`scheduler.py:935-969`）：priority 策略
取优先级最低者，FCFS 取 `self.running[-1]`，移出 running 并回收配额。**分配与抢占在
同一个 while 循环里**，这是"KV 不足不报错、只降级"的结构性原因；块的内部管理见
[第 9 章](../09-kv-cache/README.md)。

**KV 释放在第 8 步内部**：正常结束在 `update_from_output` 判停后调 `_free_request`
（`scheduler.py:2651`），abort 在 `finish_requests` 里调（`scheduler.py:3301`），两者
都落到 `_free_request_blocks`（`scheduler.py:3361-3370`）。它不一定立刻归还块池：若
"某一步 GPU 可能还在写这些块"，块会进 `deferred_frees` 等 fence 的 step 完成——异步
调度下这是必须的正确性措施。

**结构化输出在两处更新**：采样前取 bitmask（`get_grammar_bitmask`，
`scheduler.py:2368-2390`），采样后校验并推进状态（`accept_tokens`，
`scheduler.py:2598-2609`）；后者失败会把请求标成 `FINISHED_ERROR`——bitmask 只是
"引导"，不是"保证"。worker 侧执行与采样掩码见
[第 12 章](../12-model-runner/README.md)：`step()` 里唯一的阻塞点是等 worker。

## 八、第七站：token 回到前端并变成 SSE

`EngineCoreOutputs` 里每条 `EngineCoreOutput` 带 `new_token_ids: list[int]`、可选
`new_logprobs`、`finish_reason`、`stop_reason`（`vllm/v1/engine/__init__.py:286-339`），
到 SSE 帧之间有三步。

`vllm/v1/engine/output_processor.py:849-910`（省略 logprobs 与 streaming 分支）

```python
                # 2) Detokenize the token ids into text and perform stop checks.
                num_prev_tokens = req_state.detokenizer.num_output_tokens()
                stop_string = req_state.detokenizer.update(
                    new_token_ids, finish_reason == FinishReason.STOP
                )
                if stop_string:
                    finish_reason = FinishReason.STOP
                    stop_reason = stop_string
                    self._trim_surplus_tokens(
                        req_state, engine_core_output, num_prev_tokens
                    )
                # …
            # 4) Create and handle RequestOutput objects.
            if request_output := req_state.make_request_output(
                new_token_ids, pooling_output, finish_reason, stop_reason,
                kv_transfer_params, ec_transfer_params, error=request_error,
            ):
                if req_state.queue is not None:
                    # AsyncLLM: put into queue for handling by generate().
                    req_state.queue.put(request_output)
            # Free completed requests.
            if finish_reason is not None:
                # …
                    self._finish_request(req_state)
                    if req_state.streaming_input or not engine_core_output.finished:
                        # EngineCore may still have the request: a stop string
                        # was detected here, or an in-flight streaming-input
                        # chunk may re-create the session.
                        reqs_to_abort.append(req_id)
```

三个关键点。**stop string 是前端判的**：引擎只判 stop token / `max_tokens` 这类
token 级条件，字符串级条件需要文本，只有前端有 tokenizer；判出时引擎可能已在生成下
一批 token，于是把 `req_id` 放进 `reqs_to_abort`，由 output handler 立刻发 ABORT
（`async_llm.py:946-949`）——这个回路初读时最容易漏。**detokenizer 是增量且要扣尾巴**：
有 stop string 且不包含它时 `stop_buffer_length = max(len(s) for s in stop) - 1`
（`detokenizer.py:131-136`），`get_next_output_text` 每次只返回到"已确认安全"的位置
（`detokenizer.py:207-222`）——这是流式输出偶尔"最后一字慢半拍"的原因。**`text` 是增
量还是累计由 `output_kind` 决定**：默认 `DELTA`，所以 `delta_text = output.text`
（`serving.py:718`）直接当增量用（`output_processor.py:511-524`）。

第三步是 SSE 序列化，只有这一段真正写出 `data:` 前缀：

`vllm/entrypoints/openai/chat_completion/serving.py:485-520`

```python
    async def chat_completion_stream_generator(
        self,
        request: ChatCompletionRequest,
        result_generator: AsyncIterator[RequestOutput],
        # …
    ) -> AsyncGenerator[str, None]:
        try:
            async for chunk in self.chat_completion_stream_generator_raw(
                request, result_generator, # …
            ):
                if isinstance(chunk, ErrorResponse):
                    data = chunk.model_dump_json()
                else:
                    data = chunk.model_dump_json(
                        exclude_unset=True, exclude_none=not chunk.choices
                    )
                yield f"data: {data}\n\n"
        except Exception as e:
            logger.exception("Error serializing chat completion stream.")
            data = self.create_streaming_error_response(e)
            yield f"data: {data}\n\n"
        yield "data: [DONE]\n\n"
```

**`data: [DONE]` 由这个 generator 写**：它在 `for` 循环之后无条件 `yield`，不在
`finally` 里。所以中途抛异常时顺序是"若干正常帧 → 一条错误帧 → `[DONE]`"（异常分支
在 try 内，`[DONE]` 在 try 外）。引擎、ZMQ、FastAPI 都不写这一行；
`StreamingResponse` 只负责把生成的字符串按 `text/event-stream` 刷给客户端；
`with_sse_keep_alive`（`api_router.py:83`）只在两层之间插心跳帧，不改变 `[DONE]` 的
产生位置。

## 九、断连、`abort` 与清理

一条请求可能以三种方式消失：正常判停、客户端断连、内部判停（stop string），三者都
收敛到 `Scheduler.finish_requests`。断连的传播链是：uvicorn 收到 `http.disconnect` →
`StreamingResponse` 取消正在迭代 generator 的 task → generator 被打断 → `generate` 的
`except (asyncio.CancelledError, GeneratorExit)` 里
`await self.abort(q.request_id, internal=True)`（`async_llm.py:818-836`）。abort 先本地
再远端（`async_llm.py:980-991`）：

```python
        request_ids = (
            (request_id,) if isinstance(request_id, str) else as_list(request_id)
        )
        all_request_ids = self.output_processor.abort_requests(request_ids, internal)
        await self.engine_core.abort_requests_async(all_request_ids)
```

`OutputProcessor.abort_requests`（`output_processor.py:635-697`）摘掉
`request_states` 里的状态、给队列塞一个 `finish_reason=ABORT` 的终态 `RequestOutput`
（让还在 `await q.get()` 的调用者干净退出），并处理 `n>1` 的父子关系与"外部 ID →
一组内部 ID"的映射。

**为什么先本地**（把反面走一遍）：

1. 先发 ABORT 的话，引擎可能在本地的 `request_states` 还在时就把终态
   `EngineCoreOutputs` 发回来；
2. 这份终态会走正常的 `process_outputs` 分支：`_finish_request`
   （`output_processor.py:945-961`）抢先 `pop` 掉本地状态，并按引擎给的
   `finish_reason` 推一条终态给调用者；
3. 本地 `abort_requests` 随后才执行，此时 `request_states.pop(..., None)`
   （`output_processor.py:669`）返回 `None`，它那句 `lora_states.request_finished`
   （`:671`）与按父请求 ID 的扇出清理（`:689-695`）就被跳过了——前者正常路径只在
   开启统计（`iteration_stats` 非空）时才补做（`:1071`），后者**只存在于 abort 路径**；
4. 先本地则相反：终态由本地合成，随后到达的远端输出命中
   `if req_state is None: continue`（`:795-798`）被丢弃，本地清理一定执行过。

注意一个容易想反的点：**反序并不会"丢掉终态"**（第 2 步里调用者照样收到了），代价是
终态由谁合成、本地清理跑没跑变成看时序。

引擎核心侧，ABORT 进
`aborts_queue` 与 `input_queue`（`core.py:2348-2356`），落地有两条路径：
`_handle_client_request`（`core.py:2047-2048`）→ `abort_requests` →
`finish_requests(..., FINISHED_ABORTED)`（`core.py:607-612`）；以及 `step()` 里的
`_process_aborts_queue()`（`core.py:733`，实现在 `core.py:903-911`）。`finish_requests`
对每个请求走 `_free_request` → KV 释放（`scheduler.py:3301-3303`），所以 abort 的
延迟直接决定 KV 复用率。

**chat 没有取消接口**，但在本 commit 里能通过 HTTP 触发 abort 的路径有**三处**，
别把其中任何一处当成"chat 的 cancel"：

| 端点 | 适用条件 | 触发方式 |
|---|---|---|
| `POST /v1/responses/{response_id}/cancel`（`vllm/entrypoints/openai/responses/api_router.py:110-123`） | **仅 `background=true` 的 responses** | `handler.cancel_responses` 把该响应对应的 asyncio task `cancel()`（`responses/serving.py:1232-1233`），task 里跑的正是流式生成器 → 生成器关闭 → `AsyncLLM.generate` 的 `GeneratorExit` 分支 → `abort()` |
| `POST /inference/v1/abort_requests`（`vllm/entrypoints/scale_out/token_in_token_out/api_router.py:98-130`） | scale-out / RL 部署 | 一行 `asyncio.create_task(engine_client(...).abort(request.request_ids))` |
| `POST /abort_requests`（同文件） | 仅在 `--tokens-only` 下注册，且**不鉴权** | 同上 |

第一条的边界要说清：`cancel_responses` 先去 `response_store` 查这条 id，查不到或状态
不是 `queued`/`in_progress` 就返回 `invalid_request_error: Cannot cancel a synchronous
response.`（`responses/serving.py:1216-1226`）——同步 responses 根本不在 store 里，所以
"cancel"对它们无效。第 4 章 4.3 会给出这张路由清单的完整版。

## 十、每一跳的代价

这张表是性能章节的坐标系，[第 20 章](../20-performance-observability/README.md)
会把每一跳对应到具体指标。

| # | 跳 | 载体 | 序列化 | 切换 | 同步点 / 放大因素 |
|---|---|---|---|---|---|
| 1 | client → API server | TCP/TLS + HTTP | JSON → pydantic 校验 | 无 | 等 body；`messages` 越长越贵，流式请求多一个 task |
| 2 | 渲染 + tokenize + `process_inputs` | 纯 CPU | chat template → tokenizer | 无 | 同步占住事件循环；长 prompt、多模态预处理、`SamplingParams.clone()` |
| 3 | 前端 → 引擎核心 → `input_queue` | ZMQ `ipc://`/`tcp://` + `queue.Queue` | msgpack；prompt id 打包成 int32 走出带帧 | 跨进程 + zmq 线程 + GIL | `await send_multipart`；`input_queue.get(block=True)`；grammar 初始化在输入线程 |
| 4 | `schedule()` | 纯 CPU | 无 | 无 | 与 running+waiting 数量相关；每个候选都可能分配或抢占 |
| 5 | 引擎核心 → worker | `rpc_broadcast_mq` | `SchedulerOutput` 序列化 | 跨进程 | `future.result()`（`core.py:726`）；TP/PP 越大参与的 worker 越多 |
| 6 | forward + 采样 → 回程 | GPU + numpy 数组 | `ModelRunnerOutput` | 跨进程回程 | 真正的算力成本；回到核心后 `update_from_output` 做 O(batch) 的判停、KV 释放与组装 |
| 7 | 引擎核心 → 前端 | ZMQ `PUSH`/`PULL` | `encode_into` 复用 bytearray | 跨进程 + zmq 线程 | 每 step 一条消息，与请求数无关 |
| 8 | 反分词 → `RequestOutput` → SSE | 纯 CPU + TCP/TLS | `model_dump_json` + SSE 帧 | asyncio 队列 + `sleep(0)` | 每 token 一次增量解码；`await send()` 与 TCP 背压；`stream_interval` 决定每帧合并多少 token |

表里没有单列 grammar 计算：它只在"本步有结构化输出请求"时才存在（第七节表第 4 行），
没开结构化输出时这一步是 `return None`，零开销，不要把它算进固定成本。

两条结论：**同步点只有一个半**（引擎核心侧 `_wait_for_output`，`core.py:726`；前端
侧等 `outputs_queue`），其余全异步或重叠，所以"GPU 利用率上不去、CPU 也没满"通常是
同步点位置问题而不是算力不够；**跨进程的代价在两端**——收发便宜，贵的是序列化与反序列
化后的 Python 对象构造。CPU 工作被分到两个进程：前端不够表现为 TTFT 抖动，引擎核心
不够表现为 GPU 空转。

### 一个真实规模：512 token 输入 + 64 token 输出

假设 `--max-num-batched-tokens 2048`、`--block-size 16`、客户端 `stream=true`、
`stream_interval=1`、没有结构化输出、也没有批队列（第一节图的前提）。所有数字都能从
前文的规则推出来：

1. **步数**：prefill 步把 512 个 token 一次吃完（512 < 2048，不触发分块预填充），
   **并且这一步就采样出第 1 个输出 token**——V1 的 `update_from_output` 对 prefill 与
   decode 一视同仁地追加 `new_token_ids`；之后每步再出 1 个 token，共 `1+(64-1)=64` 步，
   即 64 次 `step()`。（若你以为 prefill 不采样，会算成 65——这是本章最容易错的算术。）
2. **`SchedulerOutput`**：64 份，每步一份，经 `rpc_broadcast_mq` 广播给 worker；
   第 1 份带 512 个 token 与 32 个新块（512/16），后 63 份各带 1 个 token。
3. **`EngineCoreOutputs`**：同样是 **64 条**（每步一条，与请求数无关地被打包），
   前端到引擎核心的 `EngineCoreRequest` 只有 **1 条**（512 个 int32 token id 走带外帧）。
4. **detokenize**：64 次（每步一次 `detokenizer.update`），stop string 检查同样 64 次。
5. **SSE 帧**：64 个内容 chunk → 64 个 `data:` 帧，外加 1 个 chat 首帧 role 空帧
   （`if first_iteration` 分支，`serving.py:601-640`），再加 1 个 `data: [DONE]`，
   共 **66 个 SSE 事件**。若开了 `stream_options.include_usage`，结尾会多 1 帧
   只带 usage 的 chunk（`serving.py:892-904`）。

跨进程的大对象只有第 1 条 `EngineCoreRequest`；反方向的 64 条 `EngineCoreOutputs` 每条
只带几个 token id，这才是"代价在两端（序列化/对象构造）而不在中间"的具体含义。

## 源码坐标

正文引用过的文件都在这里（按请求经过的顺序排，不按目录）：

| 文件 | 规模 | 内容 | 本章坐标 |
|---|---|---|---|
| `vllm/entrypoints/cli/serve.py` | 430 行 | `vllm serve` 子命令；supervisor 先 bind listener 再起引擎 | 355-357 |
| `vllm/entrypoints/launchers/api_server/entry.py` | 230 行 | `run_server` / `build_async_engine_client` / `build_and_serve` | 94、136、164 |
| `vllm/entrypoints/launchers/api_server/routers.py` | 97 行 | `register_api_routers`：按任务类型装路由 | 55-60 |
| `vllm/entrypoints/launchers/app.py` | 56 行 | `build_app`：FastAPI、路由、异常、中间件 | 45 |
| `vllm/entrypoints/serve/utils/api_utils.py` | 315 行 | `with_cancellation` / `listen_for_disconnect` / `load_aware_call` | 68-110、186-232 |
| `vllm/entrypoints/openai/chat_completion/api_router.py` | 117 行 | 路由与 handler、`attach_router` | 43-85 |
| `vllm/entrypoints/openai/chat_completion/serving.py` | 1301 行 | 渲染、`SamplingParams`、流式 generator、`data: [DONE]` | 316、374-381、485-520、601-640 |
| `vllm/entrypoints/openai/chat_completion/protocol.py` | 1294 行 | `ChatCompletionRequest`、`to_sampling_params` | 779 |
| `vllm/inputs/engine.py` | 400 行 | `TokensInput` / `MultiModalInput` / `EngineInput` | 36-50、135-160、283 |
| `vllm/v1/engine/async_llm.py` | 1579 行 | `add_request` / `generate` / `abort` / `_run_output_handler` | 508-540、818-836、903-978、980-991 |
| `vllm/v1/engine/input_processor.py` | 732 行 | `process_inputs`：校验、补全、`EngineCoreRequest` 构造 | 375-392、417-541、592-609 |
| `vllm/v1/engine/__init__.py` | 425 行 | `EngineCoreRequest`、`EngineCoreOutput(s)`、`RequestType` | 186-256、286-339、388-400 |
| `vllm/v1/engine/core_client.py` | 2271 行 | ZMQ 建链、收发、输出队列 | 716-725、1323-1342、1381-1388 |
| `vllm/v1/engine/core.py` | 3242 行 | `step`、IO 线程、busy loop、`preprocess_add_request` | 283、710-740、1295-1340、1860-1871、2307-2356 |
| `vllm/v1/request.py` | 469 行 | `Request`、`RequestStatus`、`from_engine_core_request` | 64-259、261-290、305-308、427-443 |
| `vllm/v1/engine/output_processor.py` | 1075 行 | `process_outputs`、`abort_requests` | 511-524、635-697、795-798、849-910 |
| `vllm/v1/engine/detokenizer.py` | 423 行 | 增量反分词、stop buffer | 131-136、207-222 |
| `vllm/v1/core/sched/scheduler.py` | 4118 行 | `schedule`、KV 分配与释放、`update_from_output` | 914-925、2368-2390、2598-2609、2651、3301、3361-3370 |
| `vllm/v1/executor/abstract.py` | 511 行 | `execute_model` / `sample_tokens` 的 RPC 包装 | 291-296 |
| `vllm/distributed/device_communicators/shm_broadcast.py` | 1198 行 | `MessageQueue`：引擎核心→worker 的共享内存广播 | 498 |
| `vllm/utils/network_utils.py` | 485 行 | ZMQ listener 绑定与 `USE_FD` 接管、ipc 路径与清理 | 39-43、175-177、403-404、446-448 |
| `vllm/envs.py` | 2686 行 | `VLLM_RPC_BASE_PATH` 默认值 | 752-754 |
| `vllm/entrypoints/openai/responses/api_router.py` | 128 行 | `/{response_id}/cancel` 路由 | 110-123 |
| `vllm/entrypoints/openai/responses/serving.py` | 1510 行 | `cancel_responses`：取消 background task | 1211-1238 |
| `vllm/entrypoints/scale_out/token_in_token_out/api_router.py` | 139 行 | `/inference/v1/abort_requests` 与旧 `/abort_requests` | 98-130 |
| `docs/design/arch_overview.md` | 352 行 | 三类进程与进程数公式 | 67-113 |

## 常见误读

**误读 1：`entrypoints/openai/api_server.py` 是服务入口。** 它只有 59 行，第 24-30
行发弃用警告，说该文件在 v0.37.0 会被删。真入口是 `vllm/entrypoints/cli/serve.py`，
装配在 `vllm/entrypoints/launchers/`。

**误读 2：对象只变三次形态。** 按"协议 → 引擎请求 → 调度请求"数确实三次转换，但
中间还夹着 `EngineInput`（`vllm/inputs/engine.py:283`）。漏掉它会得出两个错结论：
以为 tokenize 在引擎进程（实际在 API server），以为 `InputProcessor` 会重新
tokenize（chat 路径不会，`input_processor.py:423-427` 只在拿到原始 prompt 时才渲染）。

**误读 3：`AsyncLLM` 跑在引擎核心进程里。** 它是前端对象，与 HTTP handler 同进程
（`entry.py:94` 在 API server 进程内构造），引擎核心是通过 `AsyncMPClient` 连过去
的另一个进程。判据很简单：若它真在引擎核心，就不需要 ZMQ。

**误读 4：`EngineCore` 是"GPU 进程"。** `step()` 里没有一行 forward，它调
`model_executor.execute_model`（`core.py:723`），后者是 `collective_rpc`
（`abstract.py:291-296`）；forward 在 worker 进程。

**误读 5：`data: [DONE]` 是引擎或框架写的。** 它是 chat serving generator 在 for
循环后无条件 `yield` 的（`serving.py:520`）。completion 接口有各自独立的 `[DONE]`
（`vllm/entrypoints/openai/completion/serving.py:379`、`:697`）。

**误读 6：abort 走 `request_tracker`。** 本 commit 没有叫这个名字的组件。前端记账在
`OutputProcessor.request_states` 与 `external_req_ids` 两个字典里
（`output_processor.py:635-697`），远端状态在 `Scheduler.requests`。

## 自测

**1.** 一条 `POST /v1/chat/completions` 从 `vllm serve` 到 `OpenAIServingChat`，按
顺序经过哪些文件？`api_server.py` 在其中扮演什么角色？

<details><summary>参考答案</summary>

`cli/serve.py:157` → `entry.py:164`（`run_server`）→ `entry.py:136`
（`build_and_serve`/`build_app`）→ `launchers/app.py:45`（`register_api_routers`）→
`routers.py:56` → `generate/api_router.py:29` → `chat_completion/api_router.py:116`
（`include_router`）→ handler 用 `request.app.state.openai_serving_chat`
（`api_router.py:35-36`）。`api_server.py` 只做再导出并在 import 时发弃用警告
（`api_server.py:24-30`）。

</details>

**2.** 说出 chat 路径上四种对象形态，并各举一个"上一步有、下一步没有"的字段。

<details><summary>参考答案</summary>

`ChatCompletionRequest` → `EngineInput`（文本是 `TokensInput`）→
`EngineCoreRequest` → `Request`。例：`messages` 渲染后压平，`TokensInput` 没有；
`prompt_token_offsets` 在 `EngineCoreRequest` 处不传（`input_processor.py:592-609`）；
`data_parallel_rank`/`current_wave` 在 `Request.from_engine_core_request` 处不传
（`request.py:268-290`）。

</details>

**3.** 前端与引擎核心之间用哪两对 socket？为什么入方向不用 PUSH/PULL？

<details><summary>参考答案</summary>

入：前端 bind `ROUTER`（`core_client.py:716-722`），引擎核心 connect `DEALER`
（`core.py:2266-2273`）；出：前端 bind `PULL`（`core_client.py:723-725`），引擎核心
connect `PUSH`（`core.py:2374-2379`）。入方向要按 engine identity 定址，`ROUTER` 的
第一帧就是 identity（`core_client.py:1342`）。

</details>

**4.** `step()` 里哪一行是真正的阻塞点？`get_grammar_bitmask` 为什么放在
`execute_model` 与 `_wait_for_output` 之间？

<details><summary>参考答案</summary>

`self._wait_for_output(future)`（`core.py:726`）。`execute_model(..., non_block=True)`
只返回 `Future`（`core.py:723`），所以第 724 行的 grammar 计算发生在"GPU 正在
forward"的窗口内，不与 forward 串行。

</details>

**5.** 正常结束的请求，KV 块在哪一步、哪个函数里释放？客户端断连时呢？

<details><summary>参考答案</summary>

正常结束：`step()` 调 `update_from_output`（`core.py:734`），判停后走
`_free_request`（`scheduler.py:2651`）→ `_free_request_blocks`
（`scheduler.py:3361-3370`）。断连：`generate` 捕获取消后 `abort`
（`async_llm.py:834-839`）→ 发 ABORT → `abort_requests`（`core.py:607-612`）→
`finish_requests(FINISHED_ABORTED)` → `_free_request`（`scheduler.py:3301-3303`）。
两条路径都可能把块放进 `deferred_frees`。

</details>

**6.** `data: [DONE]` 是谁写的？生成中途抛异常时客户端收到的帧顺序是什么？

<details><summary>参考答案</summary>

由 `chat_completion_stream_generator` 在 for 循环之后写（`serving.py:520`）。异常时
先走 `except` 分支发一条错误帧（`create_streaming_error_response`），然后照样执行到
循环后的 `[DONE]`：若干正常帧 → 错误帧 → `[DONE]`。

</details>

**7.** 为什么 stop string 的判定在前端，而且判出后还要反向 abort 引擎？

<details><summary>参考答案</summary>

stop string 是字符串级条件，需要文本；文本只在前端有（tokenizer 在 API server
进程）。判定在 `OutputProcessor.process_outputs`（`output_processor.py:852-861`）。
判出时引擎可能已采样出下一批 token，于是把 `req_id` 放进 `reqs_to_abort`
（`output_processor.py:906-910`），由 output handler 立刻发 ABORT
（`async_llm.py:946-949`）。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`（第 67-113 行）：V1 三类进程与进程数公式；
  `vllm/v1/serial_utils.py`：msgpack 编解码与带外帧（张量零拷贝）的实现。
- 下一章：[第 4 章 OpenAI 兼容服务层](../04-openai-server/README.md)；上一章：
  [第 2 章 架构亮点](../02-architecture-highlights/README.md)。
