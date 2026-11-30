# 第 6 章：输入处理：从协议对象到调度请求

`POST /v1/chat/completions` 的 body 里，用户给的是消息数组、采样参数、可选的图片和
tools。调度器要的却是一串 token id、一个 token 预算、一个停止条件集合。这中间的
翻译全部发生在 API server 进程里，产物是一个 `EngineCoreRequest`，经 ZMQ 送到
`EngineCore` 后再变成 `Request`。

本章回答四个问题：这一步做了哪些转换、哪些校验、在哪里可能失败；`Request` 的每个
字段谁写谁读；`SamplingParams` 的语义边界在哪（哪些由引擎执行、哪些只影响文本输出）；
以及为什么"tokenize 在 API server 进程做"会产生并发约束。

与第 5 章的分工：第 5 章讲进程启动前配置怎么来，本章讲请求到达后数据怎么变。与第 8
章的分工：本章只到 `Request` 被塞进调度器 waiting 队列为止。

一个提前纠正：这个 commit 的 `Request` **没有** `block_ids` 字段。KV block 由
`KVCacheManager` 独占管理，调度器只在 `SchedulerOutput` 里按请求 id 取块表。读到旧
资料里"Request.block_ids"的说法时，按此纠正。

## 本课定位

### 你将学会

- 划定 `InputProcessor` 的职责边界，说清"渲染在哪做"这个容易被绕晕的问题。
- 复述 `process_inputs` 的**八步**流程，并指出每步的失败路径。
- 用一个具体请求把 messages、token 数、`max_tokens` 三者的算术关系算一遍。
- 解释 `SamplingParams` 的两级校验（构造期 vs 引擎侧）以及五组关键语义。
- 逐个说明 `Request` 字段的写者与读者，用转移表复述 `RequestStatus`。
- 说清 `renderers` 与 `parser` 的分工、tokenizer 缓存与两套线程池的并发含义。
- 判断一次输入校验失败会返回 400 还是 500，以及 `param` 字段从哪来。

### 前置知识

- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)、
  [第 5 章 配置系统](../05-config-system/README.md)：本章反复用到
  `model_config.max_model_len` 与 `scheduler_config.enable_chunked_prefill`。
- 知道 msgspec / pydantic 的基本用法即可；**不需要**调度器、KV 管理或分布式背景，
  涉及的地方本章都就地解释。

### 本章不深入

- chat template 的语法与 tools 注入细节（[第 17 章](../17-structured-output/)）。
- 多模态 processor 与 encoder cache（[第 18 章](../18-lora-multimodal/)）、
  stop string 的增量检测（[第 10 章](../10-output-processing/)）。
- 块池、块表怎么用（[第 9 章](../09-kv-cache/README.md)）、`Request` 被调度之后
  （[第 8 章](../08-scheduler/README.md)）。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 输入处理器 | input processor | API server 进程里把 prompt + 参数变成引擎请求的类 | `vllm/v1/engine/input_processor.py` |
| 引擎请求 | engine core request | 跨进程传输的请求形态，msgspec 结构 | `vllm/v1/engine/__init__.py:186-256` |
| 调度请求 | request | 引擎进程内的请求对象，带状态机与计数器 | `vllm/v1/request.py:63-360` |
| 渲染器 | renderer | 把文本/消息/token 统一成 `EngineInput`，含 tokenize 与 mm 占位符 | `vllm/renderers/base.py` |
| 解析器 | parser | 把模型输出文本解析成 reasoning / tool_calls | `vllm/parser/abstract_parser.py:112` |
| 多模态特征 | mm feature | 一个多模态 item 的位置、哈希与预处理结果 | `vllm/multimodal/inputs.py` |
| 逻辑块 | logical block | KV cache 的最小分配单位，装 `block_size` 个 token；物理块号 `0..num_gpu_blocks-1` | `vllm/v1/core/kv_cache_utils.py:160-166` |
| 块表 | block table | 每请求一张"逻辑块号 → 物理块号"的整数数组 | `vllm/v1/core/sched/output.py:49` |
| 停止串 / 停止 token | stop string / stop token id | 前者在 detokenize 后匹配，后者在采样后立即判定 | `vllm/v1/engine/detokenizer.py:119-136`、`vllm/v1/core/sched/utils.py:109-112` |
| 引擎侧校验 | validation | `verify()` 那一层：需要模型信息的参数检查 | `vllm/v1/engine/core.py:1300-1336` |
| 校验错误 | validation error | 客户端原因导致的错误，映射到 HTTP 400 | `vllm/exceptions.py:28-56` |

## 一、职责边界：它做什么、不做什么

先回答"渲染到底谁做"，因为这是本章最容易绕晕的一点。**新式路径下，渲染发生在
serving 层**：`OpenAIServingChat` 调 `preprocess_chat` → `renderer.render_chat_async`
→ 得到 `EngineInput`（一个带 `type` 字段的 dict），然后把这个 dict 交给
`AsyncLLM.add_request`。`InputProcessor` 拿到 dict 后只做校验与打包，不再渲染：

`vllm/v1/engine/input_processor.py:423-452`

```python
        if isinstance(prompt, dict) and "type" in prompt:
            if arrival_time is None:
                arrival_time = prompt.get("arrival_time", time.time())  # type: ignore[assignment]

            engine_input: EngineInput = prompt  # type: ignore[assignment]
        else:
            if self.lora_config is not None and isinstance(params, SamplingParams):
                self.lora_config.validate_prompt_logprobs(params)

            logger.warning_once(
                "Passing raw prompts to InputProcessor is deprecated "
                "and will be removed in the future. You should instead pass "
                "the outputs of Renderer.render_cmpl() or Renderer.render_chat()."
            )
            # … arrival_time / renderer / tok_params 的取值
            parsed_prompt = parse_model_prompt(model_config, prompt)
            (engine_input,) = renderer.render_cmpl(
                [parsed_prompt],
                tok_params,
            )
```

**旧式路径**（裸 prompt，已 deprecated）才在 `process_inputs` 内部调
`render_cmpl`。所以准确的说法是：`InputProcessor` **持有** renderer（`self.renderer`），
但**常规渲染不由它发起**——它只在收到裸 prompt 时兜底，并打一条 deprecation warning。

```text
  HTTP body
     |
     v  protocol（第 4 章）: pydantic 校验 + build_chat_params / build_tok_params
  ChatCompletionRequest
     |
     v  serving 层（第 4 章）: preprocess_chat -> renderer.render_chat_async
     |     chat template -> 文本 -> tokenize -> mm 占位符与哈希
  EngineInput（dict，带 type 字段：token / text / embeds / multimodal）
     |
     v  InputProcessor.process_inputs（本进程，只校验与打包）
  EngineCoreRequest  ──[ZMQ]──>  EngineCore.add_request
     |                              |  mm receiver cache 命中、watermark 补写
     |                              v  Request.from_engine_core_request
     |                           Request  ──> Scheduler.add_request
     v
  仍在 API server 进程：Detokenizer / OutputProcessor（第 10 章）
```

它做：校验参数与 LoRA/DP rank；校验 prompt 长度与多模态 item 大小；合并 generation
config；把多模态占位符排序成 `mm_features`；构造 `EngineCoreRequest`。
它不做：HTTP 层校验（protocol）；**常规** chat template 渲染（serving 层已做）；
视觉编码（worker 里 `vllm/v1/worker/gpu/mm/encoder_runner.py`，由调度器的 encoder
cache 预算触发）；终止判定与输出生成。

### 一个具体请求的算术

抽象流程配一个能算的例子。假设某 chat 模型，用户发三条消息（system / user / user），
服务端 chat template 渲染后是 128 个文本 token；请求里还有一张图，模板占位符展开后
占 256 个 token 位。那么：

```text
  prompt_len = 128（文本）+ 256（图像占位符）= 384
  max_model_len = 8192
  用户没传 max_tokens  ->  InputProcessor 填 max_tokens = 8192 - 384 = 7808
  若用户传了 max_tokens=512 -> 不覆盖，仍是 512
```

三条推论：① 图的 256 个 token 位**算进 prompt 长度**，所以"图片太大"的报错是
prompt 超长，不是"图片格式错误"；② `max_tokens` 缺省值是"剩余上下文"，不是某个固定
默认值——同样是 384 token 的 prompt，`max_model_len=8192` 得 7808，
`max_model_len=32768` 得 32384；③ 你在日志里看到的 prompt 长度与
`tokenizer.encode(文本)` 的长度**不相等**，差值就是模板开销与多模态占位符。这三条分别
由 `_validate_prompt_len`、`process_inputs` 第 5 步、以及 mm 占位符展开决定
（坐标见 §四）。

## 二、三个形态：`EngineCoreRequest` → `Request` → 调度器视角

### 2.1 `EngineCoreRequest`：跨进程的扁平结构

`vllm/v1/engine/__init__.py:186-207`

```python
class EngineCoreRequest(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,
):  # type: ignore[call-arg]
    request_id: str
    if TYPE_CHECKING:
        prompt_token_ids: list[int] | None
    else:
        # Both frontends send a 32-bit int ndarray, out of band when long, which
        # decodes as a view of the received frame; Request copies it into a
        # TokenBuffer. In-process clients pass the list.
        prompt_token_ids: np.ndarray | None
    mm_features: list[MultiModalFeatureSpec] | None
    sampling_params: SamplingParams | None
    pooling_params: PoolingParams | None
    arrival_time: float
    lora_request: LoRARequest | None
    cache_salt: str | None
    data_parallel_rank: int | None
    prompt_embeds: torch.Tensor | None = None
```

三个 msgspec 开关值得各给一句人话：`array_like=True` 按数组而不是按"字段名+值"编码，
省掉每个字段的名字；`omit_defaults=True` 让等于默认值的字段不占字节；`gc=False`
表示不参与 Python 的循环垃圾回收——请求对象由引擎显式管理，交给 GC 只会增加停顿。
`prompt_embeds` 之后的字段都带默认值，所以跨版本新增字段不会破坏旧客户端的解码。

### 2.2 `Request`：引擎内的状态载体

`Request` 是普通 Python 类（不是 dataclass），字段在 `__init__` 里逐个赋值。它由
`EngineCore` 在准入时用 `Request.from_engine_core_request(request, block_hasher,
frontend_hashes)` 构造，随后若带结构化输出再调
`structured_output_manager.grammar_init(req)`（`vllm/v1/engine/core.py:1330-1339`）。

| 字段 | 谁写 | 谁读 | 生命周期 |
|---|---|---|---|
| `request_id` | `InputProcessor.assign_request_id`（加 8 位随机后缀） | 全链路、日志、abort | 全程 |
| `sampling_params` / `pooling_params` | 准入前 clone 一次 | 调度器、采样器、输出层 | 全程 |
| `prompt_token_ids` | `__init__`（包成 `TokenBuffer`） | 调度器算 token 预算、block hasher | 全程只读 |
| `_all_token_ids` | `append_output_token_ids` | 调度器算 `num_tokens` | 单调增长 |
| `num_computed_tokens` | 调度器 `_update_after_schedule` / 抢占时归零 | 调度器算剩余量、KV 管理 | 每步变化 |
| `num_in_flight_tokens` | 调度器的 `_update_after_schedule` | 调度器与输出层 | 每步变化，异步/PP 下可大于 0 |
| `num_output_placeholders` | 异步调度器 | 调度器、output processor | 每步变化 |
| `status` | 调度器与 `check_stop` | `is_finished()`、输出层 | 状态机 |
| `max_tokens` | `__init__`（从 `sampling_params` 取） | `check_stop` 判长度 | 全程 |
| `mm_features` | `__init__` | 调度器 encoder 预算、worker | 全程只读 |
| `block_hashes` / `spec_token_ids` | 前端或 hasher / 投机解码 | KV 管理层做前缀命中 / 调度器 | 随 token 增长 / 每步 |
| `stop_reason` | `check_stop` | output processor 报 `finish_reason` | 终止时 |
| `kv_transfer_params` / `num_preemptions` | `sampling_params.extra_args` / `_preempt` | 连接器；指标与抢占策略 | 全程 / 单调增长 |

`num_computed_tokens` 是最容易读错的字段。它由调度器在**调度之后**立即推进
（`vllm/v1/core/sched/scheduler.py:1931-1934` 的
`request.num_computed_tokens += num_scheduled_token`），而不是等 GPU 算完。注释解释了
原因：`SchedulerOutput` 里的 `num_scheduled_tokens` 必须是调度前的原值（worker 用它
切输入），而调度器需要在下一步就能再调度这个请求，所以计数必须提前推进；如果投机
token 被拒，`update_from_output` 再把它调回去。抢占时直接归零
（`vllm/v1/core/sched/scheduler.py:1895`），因为 block 已被释放、KV 需要重算。

### 2.3 `RequestStatus` 状态机

`RequestStatus` 是 `IntEnum`（`vllm/v1/request.py:427-446`），成员顺序有意义：
`WAITING` / `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` / `WAITING_FOR_REMOTE_KVS` /
`WAITING_FOR_STREAMING_REQ` / `RUNNING` / `PREEMPTED`，然后是六个 `FINISHED_*`。
`is_finished()` 的实现是 `status > PREEMPTED`——用枚举序号而不是集合判断，所以
"PREEMPTED 之后的都是终态"是一条必须靠注释维护的约定，新增状态时只能往后追加。

转移表（每行都能在源码里找到唯一写者）：

| 当前状态 | 触发事件 | 下一状态 | 谁写的 |
|---|---|---|---|
| （构造） | 普通请求 | `WAITING` | `Request.__init__`（`vllm/v1/request.py:104`） |
| （构造） | 带结构化输出 | `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` | `vllm/v1/request.py:124` |
| `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` | 语法编译完成 | `RUNNING` | 调度器（`vllm/v1/core/sched/scheduler.py:1652`） |
| `WAITING` / `WAITING_FOR_REMOTE_KVS` | 被调度上 GPU | `RUNNING` | 同上 |
| `RUNNING` | KV 不足被抢 | `PREEMPTED` | `_preempt`（`:1894`） |
| `PREEMPTED` | 重新被调度 | `RUNNING` | 同 `:1652` |
| `RUNNING` | EOS / `stop_token_ids` | `FINISHED_STOPPED` | `check_stop`（`vllm/v1/core/sched/utils.py:105-112`） |
| `RUNNING` | 达 `max_tokens` 或 `max_model_len` | `FINISHED_LENGTH_CAPPED` | `check_stop`（`:118`） |
| `RUNNING` | 重复检测命中 | `FINISHED_REPETITION` | `check_stop`（`:136`） |
| 任意 | 用户 abort | `FINISHED_ABORTED` | `finish_requests` |

注意 `PREEMPTED` 不是终态：它回到 `WAITING` 队列的队首，靠重算恢复；真正的终态只有
六个 `FINISHED_*`。

### 2.4 两种形态的对照

| 信息 | `EngineCoreRequest` 有？ | `Request` 有？ | 说明 |
|---|---|---|---|
| 请求标识 | 有（`request_id` + `external_req_id`） | 有（只留内部 id） | 内部 id 由 `assign_request_id` 生成 |
| token / 嵌入 | 有 | 有（包成 `TokenBuffer`） | 引擎内只认 token id 与嵌入 |
| 多模态特征 | 有（已排序） | 有 | 构造期产物，运行期只读 |
| 采样参数 | 有 | 有 | 准入前 clone，之后请求私有 |
| `num_computed_tokens` | **无** | 有 | 运行期才有"算到哪了" |
| `status` | **无** | 有 | 状态机只存在于引擎进程 |
| 块表 | **无** | **无** | 由 `KVCacheManager` 按请求 id 持有 |
| 输出 token | **无** | 有（`output_token_ids` 只读视图） | 逐 token 增长 |

这张表说明一件事：**跨进程形态只带"请求是什么"，运行期形态才带"请求到哪了"**。
所以 `EngineCoreRequest` 里没有 `status`，也说明 `Request` 不能直接序列化回前端。

关于"块表不存在"这一行，需要补一句它长什么样，否则你会带着空洞往下读：**块表是每
请求、每组一张 int32 数组，第 i 项存"第 i 个逻辑块落在哪个物理块上"**；调度器不看它，
只在 `SchedulerOutput` 里把 `KVCacheManager.get_block_ids(req_id)` 的结果转发给 worker
（`vllm/v1/core/sched/output.py:49`）。本章只回答"谁持有"，怎么分配与回收见
[第 9 章](../09-kv-cache/README.md)。

## 三、`SamplingParams`：字段、校验与语义

`SamplingParams` 是 `msgspec.Struct`（`vllm/sampling_params.py:271`），约 40 个字段，
分五组：

| 组 | 字段 | 语义要点 |
|---|---|---|
| 采样 | `temperature` `top_p` `top_k` `min_p` `seed` `n` | `temperature < 1e-5` 视为贪心，并强制清空 `top_p/top_k/min_p` |
| 惩罚 | `presence_penalty` `frequency_penalty` `repetition_penalty` | 范围 `[-2,2]`；`repetition_penalty > 0` |
| 停止 | `stop` `stop_token_ids` `ignore_eos` `min_tokens` `max_tokens` | 语义见 3.3 |
| 输出 | `logprobs` `prompt_logprobs` `logprob_token_ids` `include_stop_str_in_output` `detokenize` `skip_special_tokens` `output_kind` | `-1` 表示全词表 |
| 约束 | `structured_outputs` `logit_bias` `allowed_token_ids` `bad_words` | 影响 logits 或构造 logits processor |

### 3.1 构造期校验：`__post_init__` 与 `_verify_args`

`__post_init__` 先把输入归一化再校验：`stop` 与 `stop_token_ids` 都去重成 list，并
各自受环境变量 `VLLM_MAX_STOP_STRINGS`（默认 4）与 `VLLM_MAX_STOP_TOKEN_IDS`
（默认 128）约束，超限抛 `VLLMValidationError(..., parameter="stop")`，于是客户端拿到的
HTTP `param` 直接是 `stop`（`vllm/sampling_params.py:585-611`）。`stop` 非空且不含
停止串时还会算出 `output_text_buffer_length = max(len(s)) - 1`，供流式输出回退字符。

这两个上限取值是经验值而非推导：4 个停止串、128 个停止 token 覆盖了绝大多数模板与
对话协议的用法，再多通常是调用方在拼 Prompt 而不是设停止条件。

接着 `_verify_args()` 做纯参数域检查（`vllm/sampling_params.py:669-685`）：
`presence_penalty` 与 `frequency_penalty` 必须在 `[-2, 2]`，`repetition_penalty` 必须
是有限正数，`temperature` 必须在 `[0, 2]`，`top_p ∈ (0,1]`，`min_p ∈ [0,1]`，
`max_tokens >= 1` 且 `min_tokens <= max_tokens`，`logprobs` 非负或 `-1`，
`stop` 不能含空串，且 `stop` 与 `detokenize=False` 不能同时出现。

### 3.2 引擎侧校验：`verify()` 需要模型信息

构造期拿不到 `model_config`，所以凡是"要查词表大小、要查后端支持"的检查都留给引擎
侧的 `verify()`（也就是"引擎侧校验"，不要和"调度器准入"混为一谈）：

| 检查 | 需要的信息 | 方法 |
|---|---|---|
| `logprobs <= max_logprobs` | `ModelConfig.max_logprobs`、词表大小 | `_validate_logprobs` |
| `logit_bias` 的 key 在词表内 | 词表大小 | `_validate_logit_bias` |
| `stop_token_ids` 在词表内 | 词表大小 | `_validate_stop_token_ids` |
| `allowed_token_ids` 数量上限 | 词表大小 | `_validate_allowed_token_ids` |
| 结构化输出后端可用 | `StructuredOutputsConfig`、tokenizer | `_validate_structured_outputs` |

`InputProcessor._validate_params` 是这层的入口，它先检查任务类型（
`This model does not support generation`），再调 `params.verify(...)`，最后跑自定义
logits processor 的参数校验。

### 3.3 五组关键语义

| 参数 | 语义 | 谁执行 | 是否影响 `finish_reason` |
|---|---|---|---|
| `stop`（字符串） | detokenize 之后匹配子串，命中即停 | API server 进程的 `Detokenizer` | 是，报 `stop` 且 `stop_reason` 是命中的串 |
| `stop_token_ids` | 采样出的 token id 命中即停 | 引擎进程的 `check_stop` | 是，报 `stop` 且 `stop_reason` 是该 id |
| `include_stop_str_in_output` | 命中的停止串是否保留在输出文本里 | `Detokenizer` | 否，只影响文本 |
| `ignore_eos` | 不把主 EOS 当停止条件（仍受 `max_tokens` 约束） | 由 `update_from_generation_config` 实现 | 间接，长度到上限才停 |
| `logprobs` | 每个输出 token 返回 top-k 对数概率 | 采样器 + `LogprobsProcessor` | 否 |

`check_stop` 不到 50 行，判断顺序很关键：

`vllm/v1/core/sched/utils.py:104-119`

```python
    last_token_id = request.output_token_ids[-1]
    if last_token_id == sampling_params.eos_token_id:
        request.status = RequestStatus.FINISHED_STOPPED
        return True

    if last_token_id in sampling_params.stop_token_ids_set:
        request.status = RequestStatus.FINISHED_STOPPED
        request.stop_reason = last_token_id
        return True

    if (
        request.num_tokens >= max_model_len
        or request.num_output_tokens >= request.max_tokens
    ):
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True
```

注意 `min_tokens` 的检查放在长度检查**之后**（`:126`），源码留了注释指向三个 PR 说明
不能重排：`min_tokens` 只能压制 EOS/停止 token 造成的终止，不能反过来延长已经撞到
`max_tokens` 的请求。

`ignore_eos` 的实现不看 `check_stop`，而在生成配置合并时把 EOS id 置空：

`vllm/sampling_params.py:810-827`

```python
    def update_from_generation_config(
        self,
        generation_config: dict[str, Any],
        eos_token_id: int | None = None,
    ) -> None:
        """Update if there are non-default values from generation_config."""
        if not self.ignore_eos:
            self._eos_token_id = eos_token_id

        if eos_token_id is not None:
            # Add the eos token id into the sampling_params to support
            # min_tokens processing.
            self._all_stop_token_ids.add(eos_token_id)

        # Update eos_token_id for generation
        if (eos_ids := generation_config.get("eos_token_id")) is not None:
            # it can be either int or list of int
            eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
```

仔细读：`_eos_token_id`（`check_stop` 用的那个）在 `ignore_eos` 时不被赋值，但
`_all_stop_token_ids` 里**仍然**加入 EOS——后者是给 `min_tokens` 与结构化解码用的。
所以"忽略 EOS"不等于"从停止集合里删掉 EOS"，这是同一字段被两套逻辑读的例子。

### 3.4 `SamplingParams` → `LogitsProcessor` 列表

`LogitsProcessor` 列表在 worker 初始化时构造一次，不是每请求构造。顺序就是执行顺序：

`vllm/v1/worker/gpu/sample/sampler.py:69-76`

```python
        # List order is pipeline order: bias adds, penalties scale, so the
        # two do not commute.
        self.logits_processors: list[LogitsProcessor] = [
            logit_bias_state,
            self.penalties_state,
            bad_words_state,
            *custom_logits_processors,
        ]
```

顺序不能换的理由写在注释里：bias 是加法、penalty 是乘法，两者不可交换。每请求通过
`Sampler.add_request(req_idx, sampling_params)` 把参数写进各 processor 的 GPU 张量，
并在 `needs_logits_processing` 里标记这一步要不要跑 logits 处理。`allowed_token_ids`
没有独立 processor，它与 `logit_bias` 在 `LogitBiasState` 里共享同一条 triton kernel；
结构化输出不在此列表，由 `StructuredOutputManager` 生成 bitmask 后单独施加（见
[第 17 章](../17-structured-output/)）。

## 四、`process_inputs` 逐步拆解

签名有 13 个参数，其中 4 个必填（`request_id` / `prompt` / `params` /
`supported_tasks`），其余 9 个有默认值：

`vllm/v1/engine/input_processor.py:394-409`

```python
    def process_inputs(
        self,
        request_id: str,
        prompt: PromptType | EngineInput,
        params: SamplingParams | PoolingParams,
        supported_tasks: tuple[SupportedTask, ...],
        arrival_time: float | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        resumable: bool = False,
        session_id: str | None = None,
        kv_hints: KvHintsEnvelope | None = None,
    ) -> EngineCoreRequest:
```

**八步**如下。参数校验（第 1 步）在长度校验（第 4 步）之前，所以既非法又超长的请求
先收到参数错误。

| # | 步骤 | 失败路径 | 坐标 |
|---|---|---|---|
| 1 | `_validate_params`（任务类型 + `verify()` + 自定义 processor）与 `_validate_lora` | `VLLMValidationError` | `input_processor.py:410-411` |
| 2 | DP rank 范围检查 | `VLLMValidationError` | `input_processor.py:413-421` |
| 3 | 归一 prompt 形态（裸 prompt 才会走 renderer） | `TypeError`（形态不对） | `input_processor.py:423-452` |
| 4 | 平台校验 + 模型输入校验（长度/多模态/词表） | `VLLMValidationError` | `input_processor.py:454-457` |
| 5 | clone 参数、填 `max_tokens`、合并 generation config | `VLLMValidationError` | `input_processor.py:486-538` |
| 6 | 排序多模态占位符，构造 `mm_features` | `ValueError` | `input_processor.py:545-590` |
| 7 | 构造 `EngineCoreRequest` | — | `input_processor.py:592-609` |
| 8 | 调用方 `assign_request_id` 换内部 id | `ValueError` | `input_processor.py:376-392` |

第 4 步的失败处理值得注意：renderer 已经把多模态 item 记进了"已发送"集合，而被拒的
请求从不会真的发送，所以 `except` 分支会调
`renderer.queue_mm_cache_invalidations(...)`，把这些 `mm_hash` 标记为"下次重发"
（`vllm/v1/engine/input_processor.py:454-470`）。少了这一步，processor 缓存会永久
认为 item 已在引擎里。

第 5 步是"参数改写"最集中的地方。注意代码块第一行就是 `params.clone()`——所有改写都
发生在请求私有的副本上，调用方传进来的 `SamplingParams` 不会被污染：

`vllm/v1/engine/input_processor.py:486-538`

```python
            sampling_params = params.clone()
            # Resolve on the request-local copy: `params` may be shared across
            # prompts, requests and even engines by the caller.
            # …
            prompt_len = length_from_prompt_token_ids_or_embeds(
                prompt_token_ids, prompt_embeds
            )
            # …
            # If unset max tokens, then generate up to the max_model_len.
            if sampling_params.max_tokens is None:
                sampling_params.max_tokens = (
                    self.model_config.max_model_len - prompt_len
                )
                # min_tokens is not checked while max_tokens is unset.
                if sampling_params.min_tokens > sampling_params.max_tokens:
                    raise VLLMValidationError(
                        f"min_tokens must be less than or equal to "
                        f"max_tokens={sampling_params.max_tokens}, got "
                        f"{sampling_params.min_tokens}."
                    )

            sampling_params.update_from_generation_config(
                self.generation_config_fields,
                self.renderer.get_eos_token_id(),
            )
            if self.tokenizer is not None:
                sampling_params.update_from_tokenizer(self.tokenizer)
```

这段就是 §一 那个算术例子的实现：`prompt_len` 由 token id 或 embeds 的长度给出
（多模态占位符已经展开进 token 序列，所以自动计入），`max_tokens` 缺省填剩余上下文。
这也是 `SamplingParams.skip_clone` 这个内部开关存在的原因——确实存在"参数只属于这个
请求"的场景时可以跳过深拷贝。

第 6 步把"按模态分组的字典"压平成"按位置排序的列表"，因为调度器和 worker 都按序列
位置处理：

`vllm/v1/engine/input_processor.py:563-590`

```python
            sorted_mm_idxs = argsort_mm_positions(decoder_mm_positions)
            mm_features = []
            for modality, idx in sorted_mm_idxs:
                base_mm_hash = decoder_mm_hashes[modality][idx]
                # …
                mm_features.append(
                    MultiModalFeatureSpec(
                        data=mm_item,
                        modality=modality,
                        identifier=self._get_mm_identifier(
                            base_mm_hash,
                            lora_request,
                        ),
                        mm_position=decoder_mm_positions[modality][idx],
                        mm_hash=base_mm_hash,
                        skip_mm_cache=item_skip_mm_cache or is_metadata_only,
                        is_metadata_only=is_metadata_only,
                    )
                )
```

`identifier` 与 `mm_hash` 是两个不同的东西：`mm_hash` 是内容哈希（缓存键），
`identifier` 在启用 tower-connector LoRA 时会被替换成
`"<adapter_hash>:<mm_hash>"`，因为同一个 LoRA 名从不同路径加载时视觉嵌入不同。

第 7 步一次性构造完 `EngineCoreRequest`：把 `prompt_token_ids` / `prompt_embeds` /
`prompt_is_token_ids` / `mm_features` / `sampling_params` / `arrival_time` /
`cache_salt` 等字段按构造签名填好（`vllm/v1/engine/input_processor.py:592-609`），
其中 `cache_salt` 来自 `decoder_input` 而不是参数——它由 renderer 从请求里取出。

### 4.1 长度校验的两条边界

`_validate_prompt_len` 有三条分支，第三条最易忽略：prompt 长度**等于** `max_model_len`
时也报错，因为生成至少要 1 个 token。

`vllm/v1/engine/input_processor.py:619-628`

```python
        if prompt_len == 0 and prompt_type == "decoder":
            raise VLLMValidationError(f"The {prompt_type} prompt cannot be empty")

        model_config = self.model_config
        max_prompt_len = (
            model_config.max_model_len
            if prompt_type == "decoder"
            else self.mm_encoder_cache_size
        )
        if prompt_len > max_prompt_len:
```

encoder prompt 的上限不是 `max_model_len` 而是 `mm_encoder_cache_size`，且当
processor 声明"跳过长度检查"时整段跳过——这解释了为什么超长图片有时在输入阶段不报错，
而是到 encoder 阶段才失败。

## 五、渲染层：`renderers` 与 `parser` 的分工

两个包都在 `vllm/` 下，名字相近，职责相反：

| 维度 | `vllm/renderers/` | `vllm/parser/` |
|---|---|---|
| 方向 | 输入侧：消息/文本 → prompt | 输出侧：文本 → reasoning / tool_calls |
| 主要动作 | 应用 chat template、tokenize、展开 mm 占位符 | 状态机解析、增量输出、结构化标签 |
| 关键类 | `BaseRenderer`、`HfRenderer`、`OnlineRenderer` | `Parser`、`ParserEngine`、`DelegatingParser` |
| 何时调用 | `preprocess_chat` / `render_cmpl`，请求入口 | 采样流每来一批 token 就调一次 |
| 谁持有 | serving 层的 renderer（`InputProcessor` 也持有同一对象） | serving 层每请求一个 |

chat template 的应用点在 `safe_apply_chat_template`：它先解析模板（请求级 > 服务级 >
checkpoint 自带），再调 `tokenizer.apply_chat_template`，并把模板内部抛出的异常
包装成 `VLLMValidationError`，从而变成 400 而不是 500。

tools 走的是 chat template 的 `tools` 参数，链路是：协议层把 `request.tools` 转成
`tool_dicts`，`preprocess_chat` 把它们塞进 `chat_template_kwargs`，最后由
`safe_apply_chat_template` 传给 tokenizer：

`vllm/renderers/online_renderer.py:874-883`

```python
        default_template_kwargs = merge_kwargs(
            default_template_kwargs,
            dict(
                tools=tool_dicts,
                tokenize=(
                    is_mistral_tokenizer(renderer.tokenizer)
                    or self.model_config.enable_prompt_embeds
                ),
            ),
        )
```

`tool_dicts` 有一道开关：`--exclude-tools-when-tool-choice-none` 打开时，
`tool_choice="none"` 的请求不带 tools 进模板（`vllm/renderers/online_renderer.py:310-315`），
所以同一批消息在不同配置下 tokenize 结果不同——这也是 §一 那个算术例子里"128 个文本
token"会随配置浮动的部分原因。

`parser` 也不是纯输出侧：请求入口的 `adjust_request` 会在 `tool_choice="required"` 或
指定函数时把结构约束写进 `structured_outputs`，在采样阶段就限制格式。两者的接缝是
prompt 边界：**prompt 之内的文本归 renderer，prompt 之外的约束与输出归 parser**
（细节见 [第 17 章](../17-structured-output/)）。

## 六、tokenizer 获取与并发含义

为什么 tokenize 放在 API server 进程，而不是引擎进程？这是一个明确的取舍，本章开头
承诺要回答它：

| 维度 | 放前端（现状） | 放引擎进程（另一种设计） |
|---|---|---|
| 水平扩展 | 加 `--api-server-count` 就能加 tokenize 并行度 | 受 engine core 进程数限制 |
| 坏输入 | 在进引擎前变成 400，引擎不背锅 | 引擎要处理"渲染失败"这种非推理错误 |
| 内存 | 每个前端各自一份 tokenizer | 引擎进程更大、更重 |
| 代价 | 每进程一份 tokenizer；mm 预处理成为单点 | 引擎变成"什么都干"的巨进程 |

这也解释了 `EngineCoreRequest` 里为什么没有字符串字段：**引擎只认 token id**，文本在
前端就已经消失。真要改这条边界，改的是协议而不是某个函数。

tokenizer 由 renderer 持有，来源是 `vllm/tokenizers/registry.py`。获取走三层：
`cached_tokenizer_from_config`（按配置取，`skip_tokenizer_init` 时直接返回 `None`）→
`cached_get_tokenizer`（`lru_cache(get_tokenizer)`，按参数记忆）→ `get_tokenizer`
（真正加载，`vllm/tokenizers/registry.py:299-312`）。

两层 `lru_cache` 的意义：同一进程内多次 `renderer_from_config` 不会重复加载 tokenizer，
而是拿到同一个对象。这也意味着 **tokenizer 的状态是进程级共享的**，任何对它的修改
（例如池化）对所有请求生效。

因为 tokenize 在 API server 进程做，而一个进程可能同时处理成百个请求，vLLM 用两套
线程池隔离阻塞操作（`vllm/renderers/base.py:173-185`）：`self._executor` 是
`_SwappableExecutor(max_workers=renderer_num_workers)`，负责文本 tokenize；
`self._mm_executor` 是 `ThreadPoolExecutor(max_workers=1)`，专门跑多模态预处理。

三个并发约束，每个按"现象 → 原因 → 后果"写：

**约束一：文本 tokenize 的并行度是配置项。** 现象：并发上来后 tokenize 变慢。
原因：文本 tokenize 全部排进 `_executor`，其大小由 `--renderer-num-workers` 决定
（`vllm/v1/engine/input_processor.py:91-97` 把整个 `process_inputs` 丢进池）。
后果：这个值小于并发数时，请求会在池里排队，表现为 TTFT 抖动而 GPU 不忙。

**约束二：多模态预处理是单线程。** 现象：多模态请求的吞吐上不去，但文本请求不受影响。
原因：`_mm_executor` 固定 1 个 worker，注释写明"must stay single-worker per #38418
(P0/P1 order)"——内部有优先级顺序，并发会乱序。后果：**多模态请求的吞吐上限 = 单
线程**，这是刻意的取舍；因为两套池分离，它不会拖慢文本请求。

**约束三：fast tokenizer 必须池化副本。** 现象：并发下偶发出现"截断长度用了别人的
值"。原因：HF fast tokenizer 在 truncation/padding 时会修改共享的 Rust 后端状态。
后果：渲染器最后调 `maybe_make_thread_pool(tokenizer, pool_workers + 1)`，给每个工作
线程一份拷贝，代价是内存乘以线程数。

还有一个"每个 API server 各一份"的倍增效应：`lru_cache` 是进程级的，
`--api-server-count=4` 时是**4 份 tokenizer、4 个 `_executor`、4 个 `_mm_executor`**
（即 4 个单线程 mm worker，不是全局 1 个），内存随进程数线性增长。所以这个参数不能
随意调大。

## 七、输入校验失败如何变成 400

`InputProcessor` 只抛异常，不构造 HTTP 响应。转换发生在 serving 层的
`create_error_response`：它按异常类型决定 `status_code` 与 `param`，其中
`VLLMValidationError` 分支把 `status_code` 置为 `HTTPStatus.BAD_REQUEST`、把
`param` 取成 `exc.parameter`（`vllm/entrypoints/serve/exception_handling/error_response.py:43-46`）。

映射规则：

| 异常 | HTTP | `type` 字段 | `param` |
|---|---|---|---|
| `VLLMValidationError` | 400 | `BadRequestError` | 异常的 `parameter` |
| `VLLMUnprocessableEntityError` | 422 | `UnprocessableEntityError` | 同上 |
| 其他 `VLLMClientError`（含 `NotFoundError`） | 400 / 404 | `BadRequestError` / `NotFoundError` | `None` |
| `EngineDeadError` | 500 | `InternalServerError` | `None` |
| `ValueError` / `TypeError` / `OverflowError` | 400 | `BadRequestError` | `None` |
| 其他未分类 | 500 | `InternalServerError` | `None` |

`VLLMValidationError` 的 `parameter` 与 `value` 会被写进响应的 `param`，所以校验代码里
那些 `parameter="top_p"` 是有意义的：客户端能直接定位出错字段；`str(exc)` 还会把
`(parameter=..., value=...)` 附在消息尾部（`vllm/exceptions.py:49-56`）。

注意 `ValueError` 也映射到 400。这条兜底让历史代码不必改写，但也意味着内部 bug 抛
`ValueError` 时客户端会收到 400 而误以为是自己的错——排查要看服务端日志堆栈。

## 八、边界、并发与错误路径

**空 prompt。** decoder prompt 长度为 0 直接 `VLLMValidationError`；encoder prompt
为空是合法的。

**mm encoder cache 不足。** 单个 item 超过 `mm_encoder_cache_size` 时报错并提示调
`--limit-mm-per-prompt`；关闭 chunked prefill 时还要求所有 item 之和放得下（见
[第 5 章](../05-config-system/README.md) 第八节）。

**请求 id 冲突。** `assign_request_id` 默认追加 8 位随机串保证内部唯一；设了
`VLLM_DISABLE_REQUEST_ID_RANDOMIZATION` 就退化成"可能冲突"，并打一条 "will be
removed" 的 warning。

**跨进程拷贝。** `prompt_token_ids` 可能是前端发来的 ndarray 视图，`Request.__init__`
必须把它复制进 `TokenBuffer`——那块内存属于 ZMQ 收包缓冲区，下一帧到达就会被覆盖。

**结构化输出的语法编译是异步的。** `grammar_init` 只提交编译，请求停在
`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 直到就绪，所以带 JSON Schema 的首包延迟
通常高于普通请求。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/engine/input_processor.py` | 732 行 | `InputProcessor`、`process_inputs`、参数与长度校验、`mm_features` 构造 |
| `vllm/v1/request.py` | 469 行 | `Request` 全部字段、`RequestStatus`、`from_engine_core_request` |
| `vllm/v1/engine/__init__.py` | — | `EngineCoreRequest`、`EngineCoreEvent`、请求类型枚举 |
| `vllm/sampling_params.py` | 1548 行 | `SamplingParams`、`_verify_args`、`verify`、`update_from_generation_config` |
| `vllm/v1/core/sched/utils.py` | 140 行 | `check_stop`（EOS / stop token / 长度 / 重复检测） |
| `vllm/v1/engine/detokenizer.py` / `vllm/v1/worker/gpu/sample/sampler.py` | 423 行 / — | 增量反分词与 stop string 匹配；`LogitsProcessor` 顺序与参数写入 |
| `vllm/renderers/base.py` | 1636 行 | `BaseRenderer`、`render_cmpl` / `render_chat`、线程池、tokenizer 池化 |
| `vllm/renderers/hf.py` / `online_renderer.py` | 1628 行 / — | `render_messages`、`safe_apply_chat_template`；serve 侧 tools 注入与 parser 选择 |
| `vllm/parser/abstract_parser.py` / `vllm/tokenizers/registry.py` | — / 322 行 | `Parser` 接口（`adjust_request` / `parse` / `parse_delta`）；tokenizer 加载与两级 `lru_cache` |
| `vllm/exceptions.py` / `entrypoints/serve/exception_handling/error_response.py` | 219 / 105 行 | `VLLMValidationError` 与分类；异常 → HTTP 状态码与 `param` 映射 |

## 常见误读

**误读 1：`Request` 有 `block_ids` 字段。**
实际是：没有。块表由 `KVCacheManager` 按请求 id 持有，调度器取来放进
`SchedulerOutput.new_block_ids` 下发给 worker（`vllm/v1/core/sched/output.py:49`）。
`Request` 上只有 `block_hashes`（前缀缓存的内容哈希）。

**误读 2：`stop` 字符串由引擎判定。**
实际是：`check_stop` 只看 token id；`stop` 字符串要在 detokenize 之后才能匹配，
所以它在 API server 进程的 `Detokenizer.update` 里判定，命中后把
`finish_reason` 改成 `stop`。这也是为什么 `stop` 需要 `detokenize=True`。

**误读 3：`process_inputs` 会跑多模态编码。**
实际是：它只调 HF processor 做占位符展开、算 hash、查/写 processor 缓存。视觉编码在
worker 侧 `vllm/v1/worker/gpu/mm/encoder_runner.py`，由调度器的 encoder 预算决定何时跑。

**误读 4：`ignore_eos=True` 会把 EOS 从停止集合里删掉。**
实际是：`_eos_token_id` 不被赋值（`check_stop` 因此不再按 EOS 停），但 EOS 仍会被加进
`_all_stop_token_ids`，供 `min_tokens` 与结构化解码使用
（`vllm/sampling_params.py:810-827`）。

**误读 5：tokenize 发生在 engine core 进程。**
实际是：在 API server 进程，且 `--api-server-count` 个进程各做各的。引擎只收 token id。
后果：tokenizer 内存随 API server 数倍增；多模态预处理在每个前端各有一个单线程池。

## 自测

**1.** `EngineCoreRequest` 为什么没有 `status` 字段？

<details>
<summary>答案</summary>

它是跨进程的"请求是什么"载体，在引擎准入时被 `Request.from_engine_core_request`
一次性消费掉；`status` 是引擎内运行期状态，只在 `Request` 上存在。
`num_computed_tokens`、`output_token_ids` 同理不跨进程。

</details>

**2.** 一个 3 条消息 + 1 张图的请求，用户没传 `max_tokens`，`max_model_len=8192`。
如果渲染后文本是 128 token、图像占位符 256 token，`max_tokens` 是多少？如果框架把
图像换成 1024 token 的更大分辨率呢？

<details>
<summary>答案</summary>

prompt 长度 = 128 + 256 = 384，`max_tokens = 8192 - 384 = 7808`。换成 1024 token 后
prompt = 1152，`max_tokens = 7040`。注意 prompt 超过 `max_model_len` 时不会"自动截断"，
而是 `VLLMValidationError`；长度恰好等于 `max_model_len` 也报错（至少要留 1 个 token）。

</details>

**3.** `stop_token_ids` 命中时 `finish_reason` 是什么？`stop` 命中时呢？

<details>
<summary>答案</summary>

`stop_token_ids` 由 `check_stop` 处理（`FINISHED_STOPPED`，`stop_reason` 是该 id）；
`stop` 字符串由 `Detokenizer` 处理（`finish_reason` 改为 `STOP`，`stop_reason` 是该串）。
两者都可能命中时引擎侧先返回，输出层只做最后一次文本裁剪。

</details>

**4.** 为什么 `SamplingParams` 的校验要分两级？

<details>
<summary>答案</summary>

构造期只有参数本身，能查范围（`top_p ∈ (0,1]`、`min_tokens <= max_tokens`）；词表与
后端相关的检查需要 `ModelConfig` / `StructuredOutputsConfig` / tokenizer，只能在引擎
侧做。所以 `__post_init__` → `_verify_args`，引擎侧 `verify()`。

</details>

**5.** `--api-server-count=4` 时，多模态预处理是 4 个单线程池还是全局 1 个？为什么？

<details>
<summary>答案</summary>

4 个。`_mm_executor` 是 `BaseRenderer` 的实例属性，每个 API server 进程各有一个
renderer，所以是"每进程单 worker"。全局并行度 = `--api-server-count`，但每个请求的
mm 预处理仍然是串行的。这也是为什么多模态吞吐随前端数线性增长，而不是单点。

</details>

**6.** `num_computed_tokens` 与 `num_in_flight_tokens` 有什么区别？

<details>
<summary>答案</summary>

前者是调度器认为"已算"的位置（调度后立即推进，投机被拒再回退）；后者记录其中"还没
结算"的部分，异步调度与 PP 下可以大于 0。没有后者就无法区分"已算且已回收"与"已算但
结果未回"。

</details>

**7.** 一次工具调用请求，`tools` 从哪个字段进入 chat template？在哪一步决定要不要带？

<details>
<summary>答案</summary>

`ChatParams` 本身不带 `tools`；`preprocess_chat` 把 `tool_dicts` 合并进
`default_template_kwargs`（`vllm/renderers/online_renderer.py:874-883`），经
`ChatParams.chat_template_kwargs` 传给 `safe_apply_chat_template`，最终成为
`tokenizer.apply_chat_template(tools=...)` 的参数。是否带由两处决定：
`request.tools is None`，或 `tool_choice="none"` 且开了
`--exclude-tools-when-tool-choice-none`（`:310-315`）。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`：`InputProcessor` 在进程拓扑中的位置。
- `docs/design/prefix_caching.md`：`block_hashes` 如何被下游消费（本章只到字段）。
- [第 4 章](../04-openai-server/README.md)：协议对象与 serving 层如何调用 renderer。
- [第 8 章](../08-scheduler/README.md)：`Request` 进入三队列之后的完整生命周期。
- [第 9 章](../09-kv-cache/README.md)：逻辑块、块表、块池的完整定义。
- [第 10 章](../10-output-processing/)：`stop` 字符串的增量匹配与裁剪细节。
- [第 17 章](../17-structured-output/)：`parser` 与结构化解码的接缝。
