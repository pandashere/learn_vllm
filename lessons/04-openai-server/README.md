# 第 4 章：OpenAI 兼容服务层

[第 3 章](../03-request-lifecycle/README.md)把一条请求从 HTTP 到 `data: [DONE]` 走了一遍，
刻意只画主干。本章回到第一站：`vllm serve` 到底起了什么、FastAPI 应用是谁拼的、OpenAI 的
JSON 字段在哪一行变成 `SamplingParams`。

按直觉打开 `vllm/entrypoints/openai/api_server.py` 会看到 59 行，全是 import 和一句
`warnings.warn`。文件名最像入口，里面却没有装配逻辑——这是整套源码里最容易让人以为"找错
文件"的地方。实体在 `vllm/entrypoints/launchers/` 与 `vllm/entrypoints/serve/` 两个目录。

另外两个卡点：协议与引擎的边界（`temperature` 与 `SamplingParams.temperature` 之间还夹一层
服务端默认值，三者优先级不同而字段名大多一样）；错误码（0.34 之后有 `VLLMError` 异常树，但
路由里还留着"返回 `ErrorResponse` 值"的老路径）。

范围：`AsyncLLM.generate()` 之后的一切只点名，见 [第 7 章](../07-engine-core/README.md)、
[第 8 章](../08-scheduler/README.md)、[第 10 章](../10-output-processing/README.md)；
消息到 prompt 的模板渲染见 [第 6 章](../06-input-processing/README.md)。

## 本课定位

### 你将学会

- 画出 `vllm serve` 从 console script 到 uvicorn 的启动链，指出 `AsyncLLM` 在哪一行创建、
  在 uvicorn 之前还是之后。
- 解释 `openai/api_server.py` 为什么只有 59 行，这个壳是怎么形成的。
- 列出全部 HTTP 路由及其 `APIRouter` 定义文件与挂载函数。
- 把任意一个 OpenAI 字段追到 `SamplingParams` 字段和最终消费者。
- 指出 `stream=True/False` 的代码分叉点，以及 `finish_reason`、`usage`、`[DONE]` 的产出位置。
- 判断一次失败会变成哪个状态码、error body 的 `type` 填什么。
- 说明 `--api-key`、CORS、`--api-server-count`、batch serving 各在哪一层。

### 前置知识

[第 2 章](../02-architecture-highlights/README.md) 的三类进程分工；
[第 3 章](../03-request-lifecycle/README.md) 的端到端时序；以及
`vllm/engine/protocol.py:43` 里的 `EngineClient` 抽象类。

一个命名坑先点掉：本章会同时用到两个 `protocol.py`。`vllm/engine/protocol.py` 是**引擎接口**
（`EngineClient`，HTTP 层唯一的下游）；`vllm/entrypoints/serve/engine/protocol.py` 是**协议模型
基类**（`OpenAIBaseModel`、`ErrorInfo`、`ErrorResponse`、`UsageInfo`），跟引擎没有关系。两份文件
名字像、职责不同，看到 `protocol.py` 时要先确认是哪一份。

### 本章不深入

`AsyncLLM` 与 ZMQ（第 7 章）；调度与准入（第 8 章）；KV 与前缀缓存（第 9 章）；stop string、
增量 detokenize、logprobs 组装（第 10 章）；chat template 与多模态占位符（第 6 章）；结构化
输出与 tool parser（第 17 章）；`EngineArgs` → `VllmConfig`（第 5 章）。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 路由 | router | `APIRouter` 实例，只声明路径、依赖、响应模型 | `vllm/entrypoints/openai/chat_completion/api_router.py:31` |
| 服务处理器 | serving handler | 持有引擎客户端与渲染器、真正干活的类 | `vllm/entrypoints/openai/chat_completion/serving.py:127` |
| 协议模型 | protocol model | Pydantic 请求/响应类，承担校验与字段翻译 | `vllm/entrypoints/openai/chat_completion/protocol.py:262` |
| 应用状态 | `app.state` | Starlette 挂在 app 上的可变状态，serving 对象都放这 | `vllm/entrypoints/launchers/api_server/app_state.py:63` |
| 引擎客户端 | `EngineClient` | HTTP 层看到的引擎抽象，只有 `generate`/`encode`/`abort` | `vllm/engine/protocol.py:43` |
| 结束原因 | `finish_reason` | 引擎侧枚举 `FinishReason`（`STOP`/`LENGTH`/`ABORT`/`ERROR`/`REPETITION`），服务层再映射成 OpenAI 字符串并做 `tool_calls` 改写 | `vllm/v1/engine/__init__.py:77` + `vllm/entrypoints/serve/utils/tool_calls_utils.py:53-59` |
| 服务端默认值 | default sampling params | 模型目录 `generation_config.json` 里的采样默认值，由 `--generation-config` 决定读不读 | `vllm/config/model.py:2079-2096` |
| 端口复用 | `SO_REUSEPORT` | 让 N 个进程 bind 同一端口、内核把新连接分给其中一个 | `vllm/entrypoints/launchers/launcher.py:359-360` |
| 应用服务器 | ASGI / uvicorn | uvicorn 把 HTTP 字节流翻成 ASGI 调用，FastAPI 应用就是一个 ASGI app | `vllm/entrypoints/launchers/launcher.py:229-245` |
| 批量运行 | batch serving | 不起 HTTP，直接把 JSONL 的行喂给 serving 对象 | `vllm/entrypoints/launchers/run_batch.py:834` |
| 错误体 | `ErrorResponse` | `{"error": {"message", "type", "param", "code"}}` | `vllm/entrypoints/serve/engine/protocol.py:86` |

## 一、这一层负责什么，不负责什么

HTTP 部分只负责四件事：字节变对象（读 body、校验 content-type、Pydantic 解析，
`vllm/entrypoints/serve/utils/api_utils.py:309-315`）；协议字段变引擎字段
（`to_sampling_params()`）；引擎增量变响应（SSE 帧或 JSON body）；失败变状态码。

它不负责 tokenize 与 chat template（`OnlineRenderer`，第 6 章）、排队与调度（第 8 章）、
KV 分配（第 9 章）、采样（第 12 章）、增量 detokenize（第 10 章）。可验证的判据：全章所有
"往下调"的动作最终都收束成对 `EngineClient.generate()` / `encode()` 的调用，签名见
`vllm/engine/protocol.py:94-130`。

```text
  HTTP / SSE 字节流
        |
  +------------------------------------------------------------------+
  | uvicorn —— 把 HTTP 字节流翻成 ASGI 调用
  |                                     launchers/launcher.py:229-245
  +------------------------------------------------------------------+
        |  ASGI scope（path / headers / body）
  +------------------------------------------------------------------+
  | middleware 链 —— 用户插件 > 鉴权 > X-Request-Id > CORS
  | 后注册的在外层                      serve/middleware/register.py:21-75
  +------------------------------------------------------------------+
        |  Request
  +------------------------------------------------------------------+
  | APIRouter —— 路径 + 依赖 + 装饰器
  | validate_json_request / with_cancellation / load_aware_call
  |                                            openai/*/api_router.py
  +------------------------------------------------------------------+
        |  JSON → Pydantic 校验（失败即 400，不再往下走）
  +------------------------------------------------------------------+
  | 协议模型 —— 请求类 / 响应类 / 校验器
  | 字段翻译 —— to_sampling_params()
  |                       openai/chat_completion/protocol.py:784-854
  +------------------------------------------------------------------+
        |  SamplingParams + EngineInput
  +------------------------------------------------------------------+
  | serving handler —— stream ? 流式生成器 : 聚合后返回
  | stream=False 时在这里 await 整个生成
  |                                   openai/chat_completion/serving.py:290
  +------------------------------------------------------------------+
        |  engine_client.generate(...)
  +------------------------------------------------------------------+
  | EngineClient —— 抽象接口（HTTP 层唯一的下游）
  |                                        vllm/engine/protocol.py:43
  +------------------------------------------------------------------+
        |
  ======|=====  进程边界（ZMQ），第 7 章
        v
   EngineCore
```

## 二、关键数据结构

### 2.1 `OpenAIBaseModel`：宽进 + 静默丢

所有协议类继承同一个基类（`vllm/entrypoints/serve/engine/protocol.py:37-76`）：
`extra="allow"` 允许未知字段，一个 `mode="wrap"` 校验器在校验完成后比较请求 key 与类字段集合，
多出来的只进 `logger.debug`（`protocol.py:72-75`）。唯一提升到 warning 的是一组历史字段
（`guided_json`、`guided_regex` 等，`protocol.py:25-34`）——它们曾经真的生效，静默丢弃会让调
用方误以为输出仍被约束。

由此得到本章必须记住的行为：**写错字段名不报错，只被丢掉**。把 `max_completion_tokens` 拼
错，请求照样 200，只是按默认长度生成；唯一线索是 `--uvicorn-log-level debug`。

### 2.2 `ErrorResponse` 与 `UsageInfo`

`ErrorResponse`（`serve/engine/protocol.py:79-87`）是普通响应模型：
`ErrorInfo{message, type, param, code}`。`code` 声明为 `int`，同时被当 HTTP 状态码用
（`chat_completion/api_router.py:70-72`），所以 body 里的 `error.code` 与状态行始终一致。

`UsageInfo`（`protocol.py:121-142`）的 `prompt_tokens` 含编码器侧 token，因为 serving 层把
`len(prompt_token_ids) + len(encoder_prompt_token_ids)` 相加
（`chat_completion/serving.py:593-596`）；`prompt_tokens_details.cached_tokens` 来自
`RequestOutput.num_cached_tokens`（前缀缓存命中，第 9 章）。

### 2.3 `app.state`：serving 对象的唯一注册表

`init_app_state()`（`launchers/api_server/app_state.py:24-183`）往 `app.state` 挂属性，每个
对应一个 router 里的取值函数：

| 属性 | 写入 | 读取者 |
|---|---|---|
| `online_renderer` / `online_derenderer` | `app_state.py:90-126` | 传给各 serving 类 |
| `serving_tokenization` | `app_state.py:128-137` | `tokenize/api_router.py:29` |
| `openai_serving_chat` / `_chat_batch` | `generate/api_router.py:149-156` | `chat_completion/api_router.py:35,39` |
| `server_load_metrics` | `app_state.py:183` | `basic.py:30-51`、`api_utils.py:182` |

不变量：**这些属性全部允许为 `None`**。路由取到 `None` 时一律抛
`NotImplementedError("The model does not support ... API")`，由异常处理器转成 501。这就是"同
一个二进制 serve 生成模型和 embedding 模型"的实现方式——路由集合与 serving 对象由同一个
`supported_tasks` 布尔门控制。

## 三、启动链：从 `vllm serve` 到 uvicorn

### 3.1 命令行

console script 在 `pyproject.toml:42-43` 声明为 `vllm.entrypoints.cli.main:main`。
`vllm/entrypoints/cli/main.py:39-119` 是纯调度：惰性 import 九个子命令模块，把每个
`CLISubcommand.cmd` 挂成 `dispatch_function`（原因见 `cli/main.py:5-6`：避免 eager import 断裂）。
`vllm/entrypoints/cli/serve.py:54-157` 的 `ServeSubcommand.cmd()` 先算 `--api-server-count`
默认值（多端口/外部 LB/rust frontend 取 1，`serve.py:115-116`；混合 LB 取本地 DP size，
`serve.py:117-124`；默认取 `data_parallel_size`，`serve.py:125-131`），再四路分支
（`serve.py:148-157`）：多端口走 `run_dp_supervisor`；`< 1` 走 `run_headless`（只起引擎，供
外部 frontend 连）；`> 1` 走 `run_multi_api_server`；其余是 `uvloop.run(run_server(args))`。

### 3.2 `AsyncLLM` 在这里被创建

```text
vllm/entrypoints/launchers/api_server/entry.py:93-107
    try:
        async_llm = AsyncLLM.from_vllm_config(
            vllm_config=vllm_config,
            usage_context=usage_context,
            enable_log_requests=engine_args.enable_log_requests,
            aggregate_engine_logging=engine_args.aggregate_engine_logging,
            disable_log_stats=engine_args.disable_log_stats,
            client_addresses=client_config,
            client_count=client_count,
            client_index=client_index,
        )

        # Don't keep the dummy data in memory
        assert async_llm is not None
        await async_llm.reset_mm_cache()
```

**这段代码在 uvicorn 启动之前执行。** `build_async_engine_client` 是个
`@asynccontextmanager`（`entry.py:34-65`），在 `run_server_worker`（`entry.py:179-201`）的
`async with` 里被进入，之后才轮到 `build_and_serve` 建 app、起 uvicorn。第一个常见误读就源于
此：引擎是在 HTTP 服务器**之前**建好的，`lifespan` 里没有任何创建引擎的动作。

`client_count` / `client_index` 是 `--api-server-count > 1` 时唯一能区分"我是第几个 API
进程"的信息，由 `APIServerProcessManager` 注入（9.3 节）。`reset_mm_cache()` 那两行也值得注
意：`from_vllm_config` 期间为探测多模态能力加载了一份 dummy data，这里主动清掉。

另一个顺序约束：`setup_server(...)` 建监听 socket 发生在加载模型**之前**
（`launcher.py:380-382`：先绑端口可以避开与 ray 的竞态）；`build_and_serve` 里
`get_supported_tasks()` → `build_app()` → `init_app_state()` → `serve_http()` 四步不能换
（`entry.py:132-141`），因为 `include_router` 一旦开始接收请求就不能再调用。

### 3.3 `build_app`：路由先挂上，状态后填

`launchers/app.py:34-56` 按 `--disable-fastapi-docs` / `--enable-offline-docs` 建 `FastAPI`
（决定是否暴露 `/docs`、`/redoc`、`/openapi.json`），然后四步：`register_api_routers(...)`
（`app.py:45`）→ `attach_endpoint_plugins(...)`（在核心路由之后挂，因此可以 inspect 已有
路由）→ `init_exception_handler(app)` → `init_entrypoints_middleware(...)`，最后过一道
sagemaker 兜底。

关键点：**第 1 步发生在 `init_app_state` 之前**。所以 router 里取 serving 对象不能靠闭包，只
能靠一个普通函数在请求到来时去 `app.state` 上取：

```text
vllm/entrypoints/openai/chat_completion/api_router.py:35-36
def chat(request: Request) -> OpenAIServingChat | None:
    return request.app.state.openai_serving_chat
```

这是最轻的一种依赖注入：注册期与初始化期解耦，代价是"少了一个对象"只能等第一个请求才炸，
错误形式是 500 而不是启动失败。

### 3.4 `lifespan` 只做三件事

`launchers/utils/server_utils.py:73-107` 只做三件事：

1. 按 `--disable-log-stats` 决定是否起定时 `do_log_stats()` 的后台任务
   （`server_utils.py:76-88`）。
2. `freeze_gc_heap()`（`server_utils.py:92`）。它的实现是
   `vllm/utils/gc_utils.py:122-133`：先 `gc.collect()`、再 `gc.collect(0)`，最后
   **`gc.freeze()`**——把当前所有被 GC 跟踪的对象挪进一个"永久代"，之后的分代扫描直接跳过
   它们。这不是把对象标记成"永不释放"的泄漏，而是"以后回收时不再检查它们"：启动期建好的
   配置表、tokenizer 映射、模型元数据本来就长寿，冻结后最老一代的扫描成本从
   O(启动期对象数) 降到 0。代价是这些对象如果之后变成垃圾，只能靠引用计数回收（它们通常没有
   环，所以没问题）。
3. 退出时 `del app.state`（`server_utils.py:106-107`），主动断开引擎引用链以便回收。

## 四、路由装配

### 4.1 薄壳

`vllm/entrypoints/openai/api_server.py` 只做两件事：把 `vllm/entrypoints.launchers.*` 里的
14 个符号重新导出，然后发一条弃用告警：

```text
vllm/entrypoints/openai/api_server.py:24-30
warnings.warn(
    "`vllm.entrypoints.openai.api_server` is deprecated and we will remove"
    "this file in v0.37.0. Use the corresponding function from"
    "`vllm.entrypoints.launchers` instead.",
    DeprecationWarning,
    stacklevel=1,
)
```

`__all__`（`api_server.py:33-48`）这份清单可以逐条数出来：14 个名字，来自 7 条 import 语句
（`register_api_routers` 单独占一行，容易漏数）。`if __name__ == "__main__"` 分支
（`api_server.py:50-59`）只是转调 `launchers.api_server.entry.main()`。成因：历史上的
`api_server.py` 是上千行单体文件，0.34 之后被拆到 `launchers/`（进程与 app 装配）和
`serve/`（通用路由与中间件），`openai/` 只保留各协议的 `api_router.py` / `protocol.py` /
`serving.py` 三件套。**读这层应从 `launchers/` 进。**

### 4.2 装配树

`register_api_routers`（`launchers/api_server/routers.py:12-97`）是唯一装配入口：先
`register_vllm_serve_api_routers(app)`（health / version / metrics / tokenize / lora / profile），
再依次挂 models、structured_decisions、decisions、sagemaker；`VLLM_SERVER_DEV_MODE` 打开时追加
dev 与 RL 路由；`"generate" in supported_tasks` 时调 `register_generate_api_routers`（后者再挂
scale_out 与容错）；`transcription`/`realtime` 挂语音；命中 `POOLING_TASKS` 挂 pooling 一组。
所有 import 写在函数体内是有意的——只跑 embedding 的进程不该 import 语音模块。

`register_generate_api_routers`（`generate/api_router.py:21-55`）再向下挂 chat、responses、
completion 三个 `openai/*/api_router.py`，以及 anthropic、cohere 两个同级线格式。目录名有一处
错位值得记住：`vllm/entrypoints/generate/` 是"生成类能力"的聚合层，`vllm/entrypoints/openai/`
是"OpenAI 线格式"的实现层，anthropic / cohere 与 `openai/*` 平级地被 `generate/` 收拢。

### 4.3 路由清单

| 路径 | 方法 | 定义 | 挂载者 |
|---|---|---|---|
| `/health` `/health_generate` | GET | `serve/instrumentator/health.py:24` | `register_vllm_serve_api_routers` |
| `/version` `/load` `/kv_event_sources` | GET | `serve/instrumentator/basic.py:53` | 同上 |
| `/metrics` | Mount | `serve/instrumentator/metrics.py:78` | 同上 |
| `/tokenize` `/detokenize` | POST | `serve/tokenize/api_router.py:36` | 同上 |
| `/v1/load_lora_adapter` `/v1/unload_lora_adapter` | POST | `serve/lora/api_router.py:63` | 同上 |
| `/v1/models` | GET | `openai/models/api_router.py:20` | `register_models_api_router` |
| `/v1/chat/completions` | POST | `openai/chat_completion/api_router.py:44` | `register_generate_api_routers` |
| `/v1/chat/completions/batch` | POST | `openai/chat_completion/api_router.py:89` | 同上 |
| `/v1/completions` | POST | `openai/completion/api_router.py:38` | 同上 |
| `/v1/responses` `/{id}` `/{id}/cancel` | POST/GET/POST | `openai/responses/api_router.py:49` | 同上 |
| `/v1/embeddings` `/v2/embed` | POST | `pooling/embed/api_router.py:29` | `register_pooling_api_routers` |
| `/pooling` `/classify` | POST | `pooling/pooling/api_router.py:28` | 同上 |
| `/score` `/v1/score` `/rerank` `/v1/rerank` `/v2/rerank` | POST | `pooling/scoring/api_router.py:38` | 同上 |

口径先说清：这张表有 13 行、按合并写法共 26 个端点，**行数不是端点数**。表格按"定义文件"归
并，所以 `/v1/responses` 一行其实含 `POST /v1/responses`、`GET /v1/responses/{id}`、
`POST /v1/responses/{id}/cancel` 三个端点，`/health` 与 `/tokenize` 两行各含两个。真要数端点
数以启动日志为准——`serve_http` 会把每条路由打出来（"Available routes are:"，
`launcher.py:189-215`）。

三点补充。`/v1/embeddings` 出现在 `pooling/embed/api_router.py:29` 与
`pooling/token_embed/api_router.py:26` 两处，`register_pooling_api_routers` 用 `if
pooling_task == "token_embed" ... elif "embed" in supported_tasks` 保证只挂一个。`/metrics`
不是 `include_router` 而是 `app.routes.append(Mount(...))`，因为 Prometheus 客户端要接管子路
径。鉴权只覆盖四个路径前缀，见 9.2，这里不重复列。`VLLM_SERVER_DEV_MODE=1` 时
`register_vllm_dev_api_routers`（`vllm/entrypoints/serve/__init__.py:43-65`）会额外挂
`/reset_prefix_cache`、`/reset_mm_cache`、`/reset_encoder_cache`、`/collective_rpc`、
`/server_info`、`/sleep`、`/release_kv_cache_memory`、`/wake_up`、`/is_sleeping`，并打一条
SECURITY WARNING；这组端点用于调试与权重热更新、**没有鉴权**，不能在生产打开。

## 五、协议 → `SamplingParams`

### 5.1 请求类的三段式布局

`ChatCompletionRequest`（`openai/chat_completion/protocol.py:262`）用注释块切开：
`protocol.py:263-311` 是按 OpenAI 文档顺序排的原生字段（`user` 上挂着一行
`# NOTE this will be ignored by vLLM`，`protocol.py:309-310`）；`protocol.py:312-349` 是
`# --8<-- [start:chat-completion-sampling-params]` 标记的采样参数区，整段直接对应
`SamplingParams` 字段（`top_k`、`min_p`、`repetition_penalty`、`stop_token_ids`、
`ignore_eos`、`min_tokens`、`logprob_token_ids`、`bad_words` 都不属于 OpenAI 原生 API）；
`protocol.py:351-591` 是 vLLM 扩展区（`echo`、`chat_template_kwargs`、`priority`、
`request_id`、`cache_salt`…）。两个 `--8<--` 标记块被文档脚本单独摘出来用，就是
`docs/serving/online_serving/openai_compatible_server.md` 里那两张参数表的来源。

### 5.2 三级优先级

```text
vllm/entrypoints/openai/chat_completion/protocol.py:784-796
        # Priority: user -> server default -> OpenAI default
        sampling_params = {
            name: (
                value
                if (value := getattr(self, name)) is not None
                else default_sampling_params.get(name, default)
            )
            for name, default in self._DEFAULT_SAMPLING_PARAMS.items()
        }
        if (skip_special_tokens := self.skip_special_tokens) is None:
            skip_special_tokens = default_sampling_params.get(
                "skip_special_tokens", True
            )
```

优先级是**请求字段 → 服务端默认值 → OpenAI 默认值**。`_DEFAULT_SAMPLING_PARAMS`
（`protocol.py:736-744`）只有 7 项：`repetition_penalty=1.0`、`presence_penalty=0.0`、
`frequency_penalty=0.0`、`temperature=1.0`、`top_p=1.0`、`top_k=0`、`min_p=0.0`。判断条件是
`is not None`，所以 `temperature=0` 会被当真值传下去。

**"服务端默认值"到底是哪来的**——这是线上最常见的困惑（"我没传 `temperature`，为什么拿到
0.6 而不是 1.0"）。链条只有三环：`OpenAIServingChat.__init__` 在构造时执行
`self.default_sampling_params = self.model_config.get_diff_sampling_param()`
（`vllm/entrypoints/openai/chat_completion/serving.py:184`）；`get_diff_sampling_param()`
（`vllm/config/model.py:2079-2096`）按 `ModelConfig.generation_config` 分三种情况——
`"auto"`（默认）读模型目录里的 `generation_config.json`，`"vllm"` 完全不读、这一级为空，
显式目录则读指定路径；最后再叠 `--override-generation-config` 的键值对
（`vllm/config/model.py:2096-2099`）。而 `--generation-config` 这个 flag 的定义在
`vllm/engine/arg_utils.py:1034`，字段本身的文档在 `vllm/config/model.py:377-384`。方法名里的
`diff` 是关键：它只返回**与 vLLM 中性默认不同**的那些键（`model.py:2101-2110` 的
`available_params` 白名单），所以模型只声明 `temperature: 0.6` 时，`top_p` 仍然落到 5.3 的
1.0。命中时还会打一条 warning，提示"如果不想要这个覆盖，用 `--generation-config vllm` 重
启"（`model.py:2125-2134`）——看到这条日志就知道该查哪里了。

两个细节不是简单覆盖：`stop_token_ids` 与服务端默认值取**并集**（`protocol.py:798-808`，用
`dict.fromkeys` 保序去重），因为某些模型族（如 gpt-oss）依赖特定 token 才能正确断句，不能被
请求清空；`echo=True` 且未显式给 `prompt_logprobs` 时退化为用 `top_logprobs`
（`protocol.py:810-812`），以兼容 OpenAI completions 的 `echo` 语义。

### 5.3 落成 `SamplingParams`

```text
vllm/entrypoints/openai/chat_completion/protocol.py:839-854
            spaces_between_special_tokens=self.spaces_between_special_tokens,
            include_stop_str_in_output=self.include_stop_str_in_output,
            output_kind=(
                RequestOutputKind.DELTA if self.stream else RequestOutputKind.FINAL_ONLY
            ),
            stream_interval=self.stream_interval,
            structured_outputs=self.extract_structured_outputs(),
            logit_bias=self.logit_bias,
            bad_words=self.bad_words,
            thinking_token_budget=self.thinking_token_budget,
            allowed_token_ids=self.allowed_token_ids,
            extra_args=extra_args or None,
            skip_clone=True,  # Created fresh per request, safe to skip clone
            repetition_detection=self.repetition_detection,
            routed_experts_prompt_start=self.routed_experts_prompt_start,
        )
```

三个要点。**`output_kind` 由 `stream` 决定**（`protocol.py:841-843`）：`stream=True` 得
`DELTA`，引擎每个增量产出一个 `RequestOutput`；`stream=False` 得 `FINAL_ONLY`，引擎只在结束
时产出一个。责任划分可以说得更死一点——**服务层按 `stream` 选值，引擎照此执行**；第 3 章从
引擎视角说"输出频率由 `output_kind` 决定"、本章从协议视角说"`output_kind` 由 `stream` 决
定"，两句话说的是同一条链的两端，不是两种说法。它解释了为什么非流式请求在长生成期间没有任
何 `RequestOutput` 可读：不是 serving 层在攒，而是**下推到引擎的输出策略**
（[第 10 章](../10-output-processing/README.md)）。`logprobs` 只在没有 `logprob_token_ids` 时
设置（`protocol.py:828-832`），两者并存时以显式 token 列表为准。`skip_clone=True`
（`protocol.py:851`）：`SamplingParams` 默认会被克隆以防跨请求共享可变状态，这里对象是每请求
现造的，跳过省一次深拷贝。

### 5.4 字段映射表

| OpenAI 字段 | 协议类处理 | 落到哪里 | 谁消费 |
|---|---|---|---|
| `temperature` | 三级优先级合并 | `SamplingParams.temperature` | 采样器，第 12 章；`< 1e-5` 判贪心（`vllm/sampling_params.py:649`） |
| `top_p` / `top_k` / `min_p` | 同上（后两个是扩展） | 同名 `SamplingParams` 字段 | 采样器 |
| `n` | 直接透传 | `SamplingParams.n` | 引擎内部并行采样，**不是**发多次请求（`serving.py:427` 的 `assert len(generators) == 1`） |
| `max_tokens` / `max_completion_tokens` | 经 `get_max_tokens` 与模型、平台上限取 min | `SamplingParams.max_tokens` | 输出处理与调度，第 8/10 章 |
| `stop` / `stop_token_ids` | 后者与服务端默认取并集 | 同名 `SamplingParams` 字段 | stop string 匹配，第 10 章 |
| `seed` | `Field(ge=_INT64_MIN, le=_INT64_MAX)` | `SamplingParams.seed` | 采样器；`--batch-invariant` 下缺失会告警 |
| `logprobs` / `top_logprobs` / `prompt_logprobs` | `top_logprobs: null` 当 0；`echo` 时回填 | `SamplingParams.logprobs` 等 | logprobs 组装，第 10 章 |
| `tools` / `tool_choice` | **不进** `SamplingParams` | 进 chat template；`tool_choice` 另参与 `finish_reason` | 渲染器（第 6 章）、tool parser（第 17 章） |
| `stream` | 决定 `output_kind` | `DELTA` / `FINAL_ONLY` | `AsyncLLM` 与输出处理器，第 7/10 章 |
| `priority` | `Field(ge=PRIORITY_MIN, le=PRIORITY_MAX)` | `generate(priority=...)` | 调度器，第 8 章 |
| `request_id` | 缺省 `random_uuid()` | `generate(request_id=...)` | 全链路 |
| `kv_transfer_params` / `ec_transfer_params` / `vllm_xargs` | 塞进 `extra_args` | `SamplingParams.extra_args` | KV 连接器（第 19 章）、自定义扩展 |
| `reasoning_effort` | `map_reasoning_effort` 换成模板变量 | 不进 `SamplingParams` | 渲染器，第 17 章 |
| `user` / `suffix` | 声明但不消费 | — | — |

最后一行是仅有的可以断言"被忽略"的字段：`user` 有源码注释背书（`protocol.py:309-310`）；
`suffix` 在 `CompletionRequest` 里声明后，整个 `vllm/entrypoints/` 没有 `request.suffix` 的读
取点。其余未知字段走 2.1 的 `extra="allow"` 被静默丢弃，没有白名单。

## 六、chat 请求的 serving 主流程

### 6.1 路由函数：三种出口

路由（`openai/chat_completion/api_router.py:59-85`）里没有业务逻辑，只有一次 `isinstance`
分发：`handler.create_chat_completion(request, raw_request)` 返回 `ErrorResponse` 时走
`JSONResponse(..., status_code=generator.error.code)`；返回 `ChatCompletionResponse` 时走
`JSONResponse(...)`；返回异步生成器时走
`StreamingResponse(with_sse_keep_alive(generator, interval), media_type="text/event-stream")`。
`handler` 取到 `None` 则抛 `NotImplementedError`，被转成 501。状态码规律是：`error.code` 直接当
HTTP 状态码；SSE 分支恒为 200，错误只能在流里出现。

### 6.2 渲染与生成

`_create_chat_completion`（`serving.py:316-453`）是这条路径的主体，六步：

1. **取 tokenizer 与 chat template kwargs**（`serving.py:322-324`）。`tokenizer` 来自
   `self.renderer.tokenizer`，`skip_tokenizer_init=True` 时是 `None`，后续用 parser 会当场报错。
2. **按需构造 `Parser`**（`serving.py:325-327`）。条件是 `self.parser_cls is not None`——
   只有配置了 tool / reasoning parser（`--tool-call-parser`、`--reasoning-parser`）才会进来，
   否则 `parser = None`，后面不做工具调用与推理内容切分。
3. **渲染请求**：`render_chat_request(request)`（`serving.py:328-332`）先 `_check_model()`
   校验模型名（错则返回 `ErrorResponse`，直接短路），再 `_preflight()`，最后委托
   `OnlineRenderer.render_chat()` 返回 `(conversation, engine_inputs)`。
4. **定 id 与请求上下文**（`serving.py:334-340`）：`request_id` 加 `chatcmpl-` 前缀，把
   `RequestResponseMetadata` 挂到 `raw_request.state`，中间件与日志后面从这里取。
5. **解析 LoRA / 模型别名 / `data_parallel_rank`**（`serving.py:342-347`）。
6. **造 `SamplingParams` 并调 `engine_client.generate(...)`**（`serving.py:351-425`）：
   先 `get_max_tokens()` 夹紧 `max_tokens`，再按 `use_beam_search` 走
   `to_beam_search_params()` 或 `to_sampling_params()`，最后交给引擎客户端。

第 3 步里的 `_preflight()`（`vllm/entrypoints/generate/base/serving.py:159-171`）值得单独一句：
它只有两行——引擎已死则抛 `dead_error`，否则 `engine_client.check_admission(n)`。**这是第 8 章
的排队上限在服务层的入口**：`check_admission`（`vllm/v1/engine/async_llm.py:339-370`）比较
`max_num_queued_reqs` 与 `max_num_queued_tokens`，超限抛 `QueueOverflowError` /
`MaxQueuedTokensError`（都是 `GracefulHTTPError` 子类，`vllm/exceptions.py:164-190`），服务层
照搬成 503，让上游 LB 换实例重试。为什么非要在这里查：流式请求一旦回了 200，就再也没机会返
回错误状态码了（`_preflight` 的 docstring 原话是"required for the streaming case"）。

**消息列表到 prompt 的模板渲染、多模态占位符替换全在 `OnlineRenderer` 里，见
[第 6 章](../06-input-processing/README.md)。** `max_tokens` 走 `get_max_tokens()`
（`api_utils.py:234-270`），把"模型上下文剩余量、请求值、服务端 `--override-max-tokens`、平台
上限"取 min，`truncate_prompt_tokens` 在这里折算成 `input_length` 的上限。`generate()` 的实参
还带 `lora_request`、`trace_headers`、`priority`、`data_parallel_rank`、`session_id`
（`serving.py:411-423`）——**HTTP 层决定了这次请求落在哪个 DP rank、带什么优先级、属于哪个
会话**，引擎只负责执行。

### 6.3 `stream` 的代码分叉

```text
vllm/entrypoints/openai/chat_completion/serving.py:430-441
        if request.stream:
            return self.chat_completion_stream_generator(
                request,
                result_generator,
                request_id,
                model_name,
                conversation,
                tokenizer,
                request_metadata,
                chat_template_kwargs=chat_template_kwargs,
                mm_token_counts=mm_token_counts,
            )
```

`else` 分支是 `return await self.chat_completion_full_generator(...)`
（`serving.py:443-453`）。差别很大：

| | `stream=True` | `stream=False` |
|---|---|---|
| 返回 | 生成器（未求值），路由立刻回 200 | 已完成的 `ChatCompletionResponse` 对象 |
| `output_kind` | `DELTA` | `FINAL_ONLY` |
| 谁遍历 `RequestOutput` | 路由返回的 `StreamingResponse` | `full_generator` 内部 `async for` |
| 错误形态 | 200 + SSE 错误帧 | 4xx/5xx + JSON error body |

### 6.4 `[DONE]`、`finish_reason`、`usage` 的产出点

**`[DONE]`** 只在流式路径产生，且只有一处：

```text
vllm/entrypoints/openai/chat_completion/serving.py:497-520
        try:
            async for chunk in self.chat_completion_stream_generator_raw(
                request,
                result_generator,
                request_id,
                model_name,
                conversation,
                tokenizer,
                request_metadata,
                chat_template_kwargs=chat_template_kwargs,
                mm_token_counts=mm_token_counts,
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

这是纯 SSE 编码层：内层 `..._raw`（`serving.py:522`）产出协议对象，这层序列化成
`data: <json>\n\n`，无论中途是否抛异常都补一帧 `[DONE]`。`except` 分支把异常改写成
`data: {...error...}\n\n`——因为 200 状态行早在 `StreamingResponse` 构造时就发出去了。
`exclude_none=not chunk.choices` 的用意是：末尾只带 `usage` 的 chunk `choices` 为空，此时不能
省掉 `None` 字段；普通增量 chunk 则尽量省略 `None` 以减小帧体积。

**`finish_reason`** 由输出处理层给出（`stop` / `length` / `abort`，第 10 章），serving 层只做
一次改写，因为 OpenAI 的 `tool_calls` 语义在引擎里不存在：

```text
vllm/entrypoints/serve/utils/tool_calls_utils.py:53-59
    finish_reason = engine_finish_reason or "stop"
    forced_named_tool = request is not None and isinstance(
        request.tool_choice, ChatCompletionNamedToolChoiceParam
    )
    if tool_calls_made and finish_reason == "stop" and not forced_named_tool:
        return "tool_calls"
    return finish_reason
```

三个条件必须同时成立：真的产出了 tool call；引擎原因本身是 `stop`（被 `length` 截断的调用保
持 `length`，客户端才能区分"调用完整"与"调用被截"）；调用方没有把 `tool_choice` 指定成某个
具名函数（那种情况 OpenAI 报 `stop`）。调用点在 `serving.py:1093-1095`。

**`usage`**：非流式在 `serving.py:1123-1140` 一次算完挂到响应上；流式在生成结束后补一个
`choices: []` 的 chunk（`serving.py:892-943`），`completion_tokens` 取
`sum(p.num_output_tokens for p in processors)`。`include_usage` 来自
`should_include_usage()`（`api_utils.py:273-285`），只有 `stream_options.include_usage=True`
或服务端开了 `--enable-force-include-usage` 才为真。**流式下没有第二个地方发 `usage`**，客户
端要么在这个尾帧里取，要么拿不到。

## 七、`responses` API 与 chat 的结构差异

`responses` 是唯一有状态的一族路由，三个端点：创建、按 id 取回（可续流）、取消
（`openai/responses/api_router.py:49,80,110`）。四处差异。

**（1）请求体形状。** `ResponsesRequest`（`openai/responses/protocol.py:491`）用 `input` +
`instructions` 而不是 `messages`；用 `max_output_tokens` 而不是 `max_tokens`；用 `text` 而不
是 `response_format`；多了 `reasoning`、`store`、`previous_response_id`、`background`、
`truncation`。它的 `to_sampling_params()`（`responses/protocol.py:845-905`）是逐字段
`if x is None: x = default` 的手写展开，没有 chat 那种一个字典批量合并的写法。

**（2）SSE 线格式。** chat 只有一个对象类型 `chat.completion.chunk`；responses 是带事件名的
多类型流（`event: response.output_text.delta` + `data: {...}`），编码在
`openai/responses/api_router.py:32-43`，事件类型散在 `openai/responses/streaming_events.py`
（1435 行），共二十多种，从 `response.created` 到 `response.function_call_arguments.delta`。

**（3）有状态，但默认关。** `OpenAIServingResponses.__init__`
（`openai/responses/serving.py:186-197`）建三个进程内字典加一把 `asyncio.Lock`：
`response_store` 存已完成响应（供 `GET /v1/responses/{id}`）；`msg_store` 存本轮输入消息（供
下一轮 `previous_response_id` 拼接历史）；`event_store` 存 `(deque, asyncio.Event)` 对（供
`GET ...?starting_after=N` 续流）。`store` 是否真正生效由 `VLLM_ENABLE_RESPONSES_API_STORE`
决定（`responses/serving.py:168`）；未开启时代码把 `request.store` 改回 `False` 继续处理
（`responses/serving.py:349-356`），注释（`responses/serving.py:160-168`）承认这与 OpenAI
默认行为不同。三处 `FIXME` 都指向同一件事：没有淘汰策略，开了 `store` 就是内存泄漏——**默认
配置下 `previous_response_id` 拿不到历史**。

**（4）harmony 分支。** gpt-oss 系（`model_type == "gpt_oss"`，
`responses/serving.py:178`）会自动走 harmony 分支并忽略 `--enable-auto-tool-choice`。细节见
[第 17 章](../17-structured-output/README.md)，这里只需记住一句：**行为由模型配置决定，不在
请求里选**，所以同一个 `/v1/responses` 在不同模型上行为不同。

## 八、边界与错误路径

### 8.1 异常树与状态码

`vllm/exceptions.py:10-26` 定义三层：`VLLMError` 是根，`VLLMClientError` 表示请求方造成
（4xx），`VLLMServerError` 表示服务端造成（5xx）。映射由一条 `elif` 链给出
（`serve/exception_handling/error_response.py:39-96`）：

| 异常 | HTTP | `error.type` |
|---|---|---|
| `VLLMValidationError` | 400 | `BadRequestError`（`param` 填字段名） |
| `VLLMUnprocessableEntityError` | 422 | `UnprocessableEntityError` |
| `VLLMNotFoundError` | 404 | `NotFoundError` |
| `GenerationError` / `RetryableRequestError` | 由 `exc.status_code` | `InternalServerError` / `ServiceUnavailableError` |
| `EngineDeadError` | 500 | `InternalServerError`（body 用 `CLIENT_MESSAGE`） |

`GenerationError` 那一行的 `status_code` 不是配置项，而是**异常自己在构造时设好的**：
`GenerationError.__init__` 里 `self.status_code = HTTPStatus.INTERNAL_SERVER_ERROR`
（`vllm/exceptions.py:135-140`），子类 `RetryableRequestError` 覆盖成
`HTTPStatus.SERVICE_UNAVAILABLE`（`vllm/exceptions.py:143-149`）。`error_response.py` 只是照搬
这个值。语义上的分工是：`InternalServerError` 表示"这台机器坏了、重试同一台也没用"，
`ServiceUnavailableError` 表示"这次失败是瞬时的、上游 LB 应该换一台实例重试"——后者才是
SDK 该自动重试的。同一条规则也适用于 9.2 之外那组 `GracefulHTTPError` 子类：
`QueueOverflowError`、`MaxQueuedTokensError`、`EngineFaultedError` 都写死 503
（`vllm/exceptions.py:164-219`），理由在注释里写得很直白——"so that load balancers and client
SDKs retry on a different instance"。

顺序有意义：子类必须排在父类之前，否则更宽的分支先命中。文件末尾还留了一段 fallback
（`error_response.py:78-96`），把 `ValueError` / `TypeError` / `OverflowError` 折成 400、
`NotImplementedError` 折成 501，带一句
`TODO(zqzten): remove these fallback handlers after migration to VLLMError`。

### 8.2 典型失败路径

| 场景 | 触发点 | 走哪条路 | 结果 |
|---|---|---|---|
| 请求体校验失败 | FastAPI 在进入 handler 前做 Pydantic 校验 | `RequestValidationError` | 400，`type="Bad Request"` |
| 模型名不存在 | `_check_model()` 返回 `ErrorResponse`（`serve/engine/serving.py:79-87`） | 作为**返回值**冒到路由 | 404，`type="NotFoundError"`，`param="model"` |
| 上下文超长 | `get_max_tokens()` 抛 `ValueError`（`api_utils.py:248-252`） | ValueError fallback handler | 400，`type="BadRequestError"` |
| 客户端断连 | `with_cancellation` 取消 handler task | 生成器关闭 → `AsyncLLM.generate` 收 `GeneratorExit` → `abort()` | 无响应体 |
| 引擎死了 | `AsyncLLM` 抛 `EngineDeadError` | `engine_error_handler` | 500 + 置 `server.should_exit` |

"模型名不存在"这一行值得强调：它是**返回值**而不是异常。`_check_model` 的返回类型是
`ErrorResponse | None`，所以它跟成功结果走同一条 `isinstance` 分发，不经过任何
`/exception_handler`。两种错误风格并存，是这套代码最需要习惯的地方。

### 8.3 客户端断连与引擎死亡

`with_cancellation`（`serve/utils/api_utils.py:68-111`）用两个 task 赛跑：`handler_task` 与
`listen_for_disconnect(request)`，谁先完成就取消另一个。注释写清了为什么不用
`request.is_disconnected()`："which does not work with middleware"（`api_utils.py:72-73`）。
三种收尾：handler 先完成则取消监听（若返回 `StreamingResponse`，改由它自己监听，
`api_utils.py:85-87`）；客户端先断则返回一个空的 `Response()`，注释说是为了跳过
`response_model` 校验（`api_utils.py:108-109`）；`listen_for_disconnect` 顺带把
`app.state.server_load_metrics` 减 1（`api_utils.py:58-65`），这就是 `/load` 的数据来源。

取消 handler task 之后，下游靠**生成器关闭**收尾：`async for` 被中断，
`AsyncLLM.generate` 的 `except (asyncio.CancelledError, GeneratorExit)` 分支调到
`self.abort(...)`（`vllm/v1/engine/async_llm.py:833-838`）。细节归
[第 7 章](../07-engine-core/README.md)，这里只需记住 **HTTP 层不显式调用 `abort`**。

引擎死掉（不是断连）走的是另一条路：8.2 表里那句"置 `server.should_exit`"来自 `serve_http`
起的 5 秒轮询 watchdog（`launcher.py:322-330`）。判据是
`engine.errored and not engine.is_running`，满足且未开 `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH` 时
置 `server.should_exit = True`（`launcher.py:340-345`）。为什么不在异常处理器里直接退出：注释
写明了原因（`launcher.py:333-339`）——`StreamingResponse` 里抛的异常根本冒不到 uvicorn（200
状态行早就发出去了），只能靠外部任务观测引擎状态。

## 九、鉴权、CORS、多进程与 batch

### 9.1 中间件注册顺序

`serve/middleware/register.py:26-36` 先 `add_middleware(CORSMiddleware, ...)`，再在有
`args.api_key` 或 `VLLM_API_KEY` 时 `add_middleware(AuthenticationMiddleware, tokens=tokens)`，
之后依次是 X-Request-Id、scaling、realtime，最后是 `--middleware` 指定的用户中间件
（`register.py:68-75`）。`app.add_middleware` 的语义是**后注册的在外层**（Starlette 的
`user_middleware.insert(0, ...)`），所以实际调用顺序是反的：用户插件最外层，CORS 最内层。这
解释了为什么鉴权要显式放过 `OPTIONS`（`authenticate.py:49-55`）：它在 CORS 外层，浏览器预检
请求不带 `Authorization` 头，会在到达 CORS 之前撞上鉴权。

### 9.2 `--api-key` 的保护范围

`AuthenticationMiddleware` 是纯 ASGI 中间件（`authenticate.py:15-64`），把每个 token 与请求
token 各做一次 SHA-256 再 `secrets.compare_digest`（`authenticate.py:29-46`），定长时间比较。
边界写死在 `authenticate.py:12` 的
`GUARDED_PREFIX = ("/v1", "/v2", "/inference", "/cohere")`。只有这四个前缀被保护；
`/health`、`/metrics`、`/version`、`/tokenize`、`/detokenize`、`/pooling`、`/classify`、
`/score`、`/rerank`、`/start_profile` 全部裸奔。帮助文本自己也写了这条警告
（`vllm/entrypoints/common/cli_args.py:350-362`），并明确说不要把 `--api-key` 当成保护 vLLM
的唯一手段。

### 9.3 `--api-server-count`：同一 socket 上的多进程

`run_multi_api_server`（`cli/serve.py:281-430`）的顺序是：`setup_multiprocess_prometheus()`
（`serve.py:297`，多进程写同一 Prometheus 目录才能合并指标）→
`setup_server(args, reuse_port=num_api_servers > 1)`（`serve.py:312`，**一个**监听 socket 加
`SO_REUSEPORT`）→ `bind_engine_zmq_listeners(vllm_config, num_api_servers)`（`serve.py:355`，
为每个 API 进程预备一对 ZMQ 地址与 listener）→ `launch_core_engines(...)` 起引擎 →
`APIServerProcessManager(...)`（`serve.py:391-400`）spawn N 个 API 进程，每个拿到
`client_count=N`、`client_index=i` 与自己的 listener fd（`vllm/v1/utils.py:231-255`）。

先补一句关于 `SO_REUSEPORT` 的最小常识，因为这里叠了两套机制。`SO_REUSEPORT`
（`launcher.py:359-360` 的 `setsockopt`）让 N 个进程可以 bind **同一个** `(ip, port)`，内核
在内核态把每个新连接交给其中一个进程——默认按四元组哈希分流。这样多进程共享一个监听端口，
不需要任何用户态代理。

但内核**不看你忙不忙**：一个正卡在长 SSE 流上的 worker 照样会被分到新连接。所以 vLLM 在内核
分流之上又加了一层用户态延迟：每个 worker 把自己的连接数写进一块共享内存数组
（`app.state` 之外的 `spawn_context.RawArray`，`vllm/v1/utils.py:219-223`），抢到一个连接前先
比一次 `_least_loaded()`，不是最闲的就等 1 ms 再看，最多看 5 次
（`_ACCEPT_DEFER_CHECKS`，`launcher.py:42`）——这就是下面这段：

```text
vllm/entrypoints/launchers/launcher.py:104-117
    async def _accept(self, sock: socket.socket) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await _readable(loop, sock)
            # Connections closed since the last accept; peers refresh likewise.
            self._publish_load()
            for _ in range(_ACCEPT_DEFER_CHECKS):
                if self._least_loaded():
                    break
                await asyncio.sleep(0.001)
            try:
                conn, _ = sock.accept()
            except (BlockingIOError, InterruptedError, ConnectionAbortedError):
                continue  # another worker took it
```

`_least_loaded()` 是 `loads[index] <= min(loads)`（`launcher.py:80-83`），未就绪的 worker 在数
组里是 `_NOT_ACCEPTING = 2**31 - 1`（`launcher.py:45`），永远不会被选中。**它按连接数而不是
请求数均衡**：一条 SSE 流只算 1 个连接，所以 N 个 API 进程上并发流式请求的分布可能很不均。要
按请求均衡需要外部 LB，或者用 `vllm/v1/utils.py:208-215` 那个共享准入计数器（仅在设了
`--max-num-queued-reqs` 时启用）。

### 9.4 batch serving 在两个地方

**（a）`POST /v1/chat/completions/batch`**：复用 `OpenAIServingChat` 的子类
`OpenAIServingChatBatch`（`openai/chat_completion/batch_serving.py:52`），请求体是
`BatchChatCompletionRequest`（`protocol.py:1165`），一个 HTTP 请求里放多条 messages。

**（b）`vllm run-batch`**：完全离线，不起 HTTP（CLI 侧 `cli/run_batch.py:22-41`，实现
`launchers/run_batch.py`，1182 行）。它复用同一套 serving 对象的做法很直接：

```text
vllm/entrypoints/launchers/run_batch.py:834-843
    # Create a state object to hold serving objects
    state = State()

    # Initialize all serving objects using init_app_state
    # This provides full functionality including chat template processing,
    # LoRA support, tool servers, etc.
    await init_app_state(engine_client, state, args, supported_tasks)

    # Get serving objects from state (defaulting to None if not set)
    openai_serving_chat = getattr(state, "openai_serving_chat", None)
```

用一个**裸的 `starlette.datastructures.State()`** 代替 `app.state` 后调用同一个
`init_app_state`；之后 `build_endpoint_registry`（`run_batch.py:818-917`）把
`"/v1/chat/completions"` 映射到 `openai_serving_chat.create_chat_completion`，
`run_request`（`run_batch.py:642-700`）逐行读 JSONL、调用、写出——它就是一个"没有 FastAPI 的
路由函数"。这是本章最有说服力的架构证据：**serving 层不依赖 FastAPI**。

## 十、设计取舍

**为什么 router 与 serving 分文件。** router 只声明"路径 + 依赖 + 响应模型"，serving 持有引
擎与渲染器。分开后同一个 serving 类可被 HTTP、batch、gRPC 复用，也可被只换线格式的子类继承
（`chat_completion/serving.py:458-467` 的 `_create_chat_message` 就是为这种替换留的钩子）。
代价是读代码要跳两次文件。

**想让本章的内容变成可操作的东西，可以拿这个清单练手。** 想加一个端点（比如
`POST /v1/rerank_v2`），要动的正好是四层各一处：

1. `openai/<协议>/protocol.py`：加请求/响应 Pydantic 类（字段校验、`to_sampling_params` /
   `to_pooling_params` 这类翻译方法）。
2. `openai/<协议>/api_router.py`：`APIRouter()` + `@router.post(...)` + `attach_router(app)`，
   把 `isinstance` 三出口照抄一遍。
3. `openai/<协议>/serving.py`：持有 `engine_client` 的类，负责渲染与调 `generate()` /
   `encode()`。
4. `launchers/api_server/routers.py`（或在 `generate/api_router.py` 这一层）把
   `attach_router` 挂进去，并在 `init_app_state` / `init_generate_state` 里造出这个 serving 对
   象塞进 `app.state`。

不需要改引擎、不需要改 `launchers/` 的其它文件——这就是第三节那条"顺序约束"换来的收益。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/entrypoints/openai/api_server.py` | 59 行 | 兼容壳：14 个符号 re-export + 弃用告警 |
| `vllm/entrypoints/launchers/app.py` | 56 行 | `build_app()`：建 FastAPI、挂路由、装异常与中间件 |
| `vllm/entrypoints/launchers/api_server/entry.py` | 230 行 | `run_server` / `run_server_worker` / `build_and_serve` |
| `vllm/entrypoints/launchers/api_server/app_state.py` | 183 行 | `init_app_state()`：serving 对象挂到 `app.state` |
| `vllm/entrypoints/launchers/api_server/routers.py` | 97 行 | `register_api_routers()`：全部路由的唯一装配入口 |
| `vllm/entrypoints/launchers/launcher.py` | 400 行 | `setup_server` / `serve_http` / 最闲接受 / watchdog |
| `vllm/entrypoints/cli/serve.py` | 430 行 | `ServeSubcommand`：`--api-server-count` 决策 + 四条分支 |
| `vllm/entrypoints/openai/chat_completion/protocol.py` | 1294 行 | 请求/响应类、`to_sampling_params`、校验器 |
| `vllm/entrypoints/openai/chat_completion/serving.py` | 1301 行 | 渲染、generate、流式与整包两条生成器 |
| `vllm/entrypoints/openai/responses/` | 6933 行 | 有状态 responses：protocol / serving / streaming_events / harmony |
| `vllm/entrypoints/serve/exception_handling/` | 490 行 | 异常 → 状态码的四层注册与各 handler |
| `vllm/v1/utils.py` | — | `APIServerProcessManager`：spawn N 个 API 进程并注入 ZMQ listener |

## 常见误读

**误读 1：`vllm/entrypoints/openai/api_server.py` 是 API server 本体。**
实际是 59 行兼容壳，只有 import、`__all__` 和 `DeprecationWarning`。装配在
`vllm/entrypoints/launchers/`，通用路由与中间件在 `vllm/entrypoints/serve/`。

**误读 2：`AsyncLLM` 在 `lifespan` 里创建。**
`AsyncLLM.from_vllm_config` 在 `launchers/api_server/entry.py:94`，早于 `build_and_serve`、更
早于 uvicorn 启动；`lifespan`（`server_utils.py:73-107`）只起日志统计任务、冻结 GC 堆、退出时
清引用。顺序颠倒会让"多进程时谁创建引擎"的答案完全错掉。

**误读 3：路由是 `init_app_state` 之后才挂上的。**
反过来。`build_app` 里的 `register_api_routers`（`app.py:45`）先执行，`init_app_state`
（`entry.py:137`）后执行。所以 router 里禁止在模块作用域捕获 serving 对象。

**误读 4：Pydantic 校验失败返回 422。**
FastAPI 默认 422，vLLM 统一改写成 400（`handlers/validation.py:190-195`）。而且 `type` 填的是
`HTTPStatus.BAD_REQUEST.phrase`，即 `"Bad Request"`，与 `create_error_response` 的
`"BadRequestError"` 不一致。按 `type` 分支的客户端两个值都要认。

**误读 5：`stream=True` 时所有错误都以 SSE 帧返回。**
只有"200 已发出之后"的错误才这样。上下文超长、模型不存在、Pydantic 校验失败都发生在
`StreamingResponse` 构造之前，仍是普通 JSON 错误体。判断标准是"错误发生时状态行发了没有"，
不是 `stream` 的值。

## 自测

**Q1.** 单进程模式下，`AsyncLLM` 与 uvicorn 的 `Server` 谁先被创建？给两个坐标。

<details>
<summary>答案</summary>

`AsyncLLM` 先。`run_server_worker` 先进入 `async with build_async_engine_client(...)`，里面
`AsyncLLM.from_vllm_config(...)` 在 `launchers/api_server/entry.py:94`；之后
`build_and_serve` 才在 `entry.py:141` 调 `serve_http`，uvicorn 的 `NoSignalServer` 在
`launcher.py:234` 构造。`lifespan` 更晚，要等 `server.serve()` 走到 startup。
</details>

**Q2.** 客户端发 `stream=true` 且没设 `stream_options.include_usage`，最后能拿到 `usage` 吗？

<details>
<summary>答案</summary>

拿不到。流式的 `usage` 只在 `include_usage` 为真时发一个 `choices: []` 的尾帧
（`chat_completion/serving.py:892-943`），而它来自
`should_include_usage(stream_options, enable_force_include_usage)`
（`api_utils.py:273-285`），三个输入都为假时返回 `(False, False)`；想强制拿到需服务端开
`--enable-force-include-usage`。
</details>

**Q3.** `temperature` 在请求体、模型 `generation_config`、`_DEFAULT_SAMPLING_PARAMS` 里都有，
最终取哪个？传 `temperature: 0` 会怎样？

<details>
<summary>答案</summary>

优先级是"请求字段 → 服务端默认 → OpenAI 默认"，实现在
`chat_completion/protocol.py:785-792` 的字典推导，判断条件是 `is not None`，所以传 `0` 会被
当真值传下去。`SamplingParams` 里 `temperature < _SAMPLING_EPS`（1e-5）判为贪心
（`vllm/sampling_params.py:649`），此时 `n` 必须为 1，否则 `_verify_greedy_sampling` 报错
（`sampling_params.py:804-808`）。
</details>

**Q4.** 模型名写错的 `POST /v1/chat/completions`（`stream=false`）返回什么？经过
`@app.exception_handler` 吗？

<details>
<summary>答案</summary>

返回 404，`type="NotFoundError"`、`param="model"`、`code=404`。**不**经过任何 exception
handler：`_check_model` 返回一个 `ErrorResponse` 值（`serve/engine/serving.py:79-87`），作为
返回值冒到路由，`chat_completion/api_router.py:69-72` 用 `isinstance` 命中后直接
`JSONResponse(status_code=generator.error.code)`。
</details>

**Q5.** `--api-server-count=4` 时，一条 20 秒的 SSE 流和随后 200 条短请求会怎么分布？

<details>
<summary>答案</summary>

分布在 4 个进程间，但均衡粒度是**连接数**：每个进程在 `_accept` 前读共享内存里的 peer load
（`launcher.py:104-117`、`75-83`），只在 `loads[index] <= min(loads)` 时 accept。一条 SSE 流
只算 1 个连接，所以 4 个客户端各开一条长连接时 4 个进程各分 1 条，之后的 200 条短请求在这 4
条连接上复用，不会重新均衡。
</details>

**Q6.** `vllm run-batch` 没起 FastAPI，为什么能复用 chat 的全部功能（chat template、LoRA、
tool server）？

<details>
<summary>答案</summary>

它复用的不是 app 而是 `init_app_state`。`launchers/run_batch.py:834-843` 造一个裸的
`starlette.datastructures.State()` 当 `app.state` 传给同一份
`init_app_state(engine_client, state, args, supported_tasks)`，于是 `openai_serving_chat` 等
对象被同样地创建；之后 `build_endpoint_registry`（`run_batch.py:818-917`）把 URL 映射到 serving
方法，`run_request`（`run_batch.py:642-700`）逐行调用。
</details>

## 延伸阅读

- `docs/design/arch_overview.md`：进程模型与"为什么 API server 与 engine core 分开"。
- `docs/serving/online_serving/openai_compatible_server.md`：面向用户的端点与参数说明，可当
  本章路由清单的"对外版本"。
- `docs/serving/online_serving/README.md`、`docs/serving/online_serving/derenderer.md`：
  `OnlineRenderer` / `OnlineDerenderer` 的设计，第 6 章的前置材料。
- `docs/usage/security.md`：`--api-key` 的能力边界与 TLS 配置。
- `examples/basic/online_serving/openai_chat_completion_client.py`：最小流式客户端。

