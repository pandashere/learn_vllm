# 第 10 章：输出处理、反分词与流式返回

[第 9 章](../09-kv-cache/README.md) 结束时，一个请求已经拿到 KV 块、算完 forward、采样出下一个
token id。但从 token id 到用户在浏览器里看到的一个字符，中间还有三站：engine core 把采样结果
打包成 `EngineCoreOutputs`，前端进程里的 `OutputProcessor` 把它变成带文本、带 logprobs、带结束
原因的 `RequestOutput`，同一进程的协议层再把它折成 SSE 帧。

这三站里有一个容易漏掉的结构性事实：vLLM 的"停止"有**两个互不相同的判定层**。token 层
（EOS / `stop_token_ids` / `max_tokens` / `max_model_len`）在 engine core 里、采样之后立刻判；
字符层（`stop` 字符串）只能等 detokenize 之后判，而 detokenize 在另一个进程里。两层之间隔着
一次消息传递，于是存在"前端已经认为请求停了、engine core 还在为它排下一步"的窗口。

第二个坑是**不能把每个 token 单独 detokenize**。byte-level BPE 与 byte-fallback 词表里，一个
token 可能只是某个 UTF-8 字符的一半，单独解码得到替换字符 U+FFFD（`�`）。增量解码因此要保留
一个前缀窗口，必要时把这一轮的输出压成空串，等字节到齐再吐。

第三个坑是 `RequestOutputKind`：同一个 `OutputProcessor` 要同时服务三类消费者——离线
`LLM.generate` 只要最后一条、线上流式要增量、非流式要一份全量。三种语义编码在一个枚举里，靠
`make_request_output` 的几个分支实现。

边界先说清：sampler 怎么算出 logprobs 张量留给 [第 12 章](../12-model-runner/README.md)；HTTP
协议模型、鉴权、错误码留给 [第 4 章](../04-openai-server/README.md)，本章只走到"SSE 帧怎么拼
出来"；投机解码一次吐多个 token 带来的裁切问题只在与停串相关处提一句。

## 本课定位

### 你将学会

- 画出 `EngineCoreOutputs → RequestOutput → SSE` 三段的职责边界，说出每段结束时数据形态变了什么。
- 读懂 `process_outputs` 的逐条处理顺序，指出哪一行是"找状态"、哪一行是停止判定、哪一行是清理。
- 解释为什么 `check_stop` 里 EOS 必须排在 `min_tokens` 之前，以及 `stop` 字符串为什么永远晚于它。
- 手推 `detokenize_incrementally` 的 `(prefix_offset, read_offset)`，说明 U+FFFD 时为什么返回空串且不推进 offset。
- 说出 `stop_buffer_length = max(len(stop)) - 1` 那个减一的来历。
- 从 `logprobs[:, 0]` 与 `ranks` 复原"采样 token 的 logprob 为什么总在第一个"。
- 为三种消费场景选 `RequestOutputKind`，说明客户端断连时输出以什么形态收尾。

### 前置知识

- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)：本章是那条主干上"输出"这一站的展开。
- [第 7 章 EngineCore 进程模型](../07-engine-core/README.md)：`EngineCore.step()` 的返回值与输出 socket 线程。
- [第 8 章 调度器](../08-scheduler/README.md)：`update_from_output` 是产出 `EngineCoreOutput` 的地方。
- 采样参数基本语义：`max_tokens`、`min_tokens`、`stop`、`stop_token_ids`、`ignore_eos`、`logprobs`。

### 本章不深入

- `SamplingParams` 全部字段与校验 → [第 6 章](../06-input-processing/README.md)。
- SSE 之外的协议细节（chat template 渲染、tool parser、reasoning parser 分流）→ [第 4 章](../04-openai-server/README.md)。
- logprobs 张量在 GPU 上怎么算、怎么做 top-k → [第 12 章](../12-model-runner/README.md)。
- 统计口径（TTFT、TPOT、`IterationStats`）与指标暴露 → 第 20 章。
- 分离式 P/D 下 `kv_transfer_params` 的语义 → 第 19 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码落点 |
|---|---|---|---|
| 前端进程 | frontend / API server | 跑 `AsyncLLM` 与 `OutputProcessor` 的进程，与 engine core 分属两端 | `vllm/v1/engine/async_llm.py:104` |
| 输出处理器 | output processor | 前端侧状态机：把每步的 engine core 输出变成 `RequestOutput` | `vllm/v1/engine/output_processor.py:587` |
| 请求状态 | `RequestState` | 一个请求在输出侧的全部状态：已吐 token、已吐字符、logprobs、队列 | `vllm/v1/engine/output_processor.py:185` |
| 增量反分词 | incremental detokenization | 只解新 token、但带一小段前缀上下文以避开 tokenizer 的清理规则 | `vllm/tokenizers/detokenizer_utils.py:176` |
| 解码流 | `DecodeStream` | HuggingFace tokenizers 的原生增量解码器，快路径用它 | `vllm/v1/engine/detokenizer.py:225` |
| 停串 | stop string | 字符层停止条件，只在解码出文本后才能判 | `vllm/v1/engine/detokenizer.py:371` |
| 回退缓冲 | stop buffer | 流式时故意压住末尾 `len(stop)-1` 个字符，防止停串被完整吐出 | `vllm/v1/engine/detokenizer.py:133` |
| 输出种类 | `RequestOutputKind` | 每条 `RequestOutput` 装全量 / 增量 / 只装最后一条 | `vllm/sampling_params.py:208` |
| 结束原因 | `FinishReason` | STOP / LENGTH / ABORT / ERROR / REPETITION，`str()` 即 OpenAI 的 `finish_reason` | `vllm/v1/engine/__init__.py:77` |
| 输出收集器 | `RequestOutputCollector` | 每请求一个单槽队列，生产快于消费时合并 | `vllm/v1/engine/output_processor.py:55` |

## 一、三段流水线：谁产出什么

每段结束时数据形态都变了。这是理解后面所有细节的骨架：

```text
  ┌─ 段 1：engine core 进程 ─────────────────────────────────────────┐
  │ Scheduler.update_from_output(SchedulerOutput, ModelRunnerOutput) │
  │   → 逐请求 check_stop()：EOS / stop_token_ids / max_tokens       │
  │   → EngineCoreOutput{request_id, new_token_ids, finish_reason,   │
  │                       new_logprobs, stop_reason, ...}            │
  │ EngineCore.step() → dict[client_index, EngineCoreOutputs]        │
  │   → output_queue → msgpack → ZMQ PUSH                            │
  └──────────────────── 数据形态：token id + 张量 ───────────────────┘
                                  │ ZMQ
  ┌─ 段 2：前端进程（API server，本章主体）──────────────────────────┐
  │ OutputProcessor.process_outputs():                               │
  │   按 request_id 找 RequestState                                  │
  │   IncrementalDetokenizer.update()：追加 token + 判停串           │
  │   LogprobsProcessor.update_from_output()：追加 logprobs          │
  │   make_request_output()：按 output_kind 裁剪                     │
  │ → RequestOutput{outputs=[CompletionOutput{text, token_ids, ...}]} │
  └───────────────── 数据形态：文本 + logprobs + finished ───────────┘
                                  │ 每请求单槽队列 / 直接返回列表
  ┌─ 段 3：同一前端进程的协议层 ─────────────────────────────────────┐
  │ ChatStreamProcessor.step() 做协议/parser 映射                    │
  │   → ChatCompletionStreamResponse → model_dump_json()             │
  │   → "data: {...}\n\n" … 最后 "data: [DONE]\n\n"                  │
  └──────────────────── 数据形态：UTF-8 JSON 文本帧 ─────────────────┘
```

**段 2 与段 3 在同一个进程里**（前端进程，默认就是 API server 进程）；分它们的是"引擎抽象"与
"HTTP 协议"这条代码边界，不是进程边界。全章只用两个进程名：**engine core 进程**与**前端进程
（API server）**，下文简称前端。

一句话概括边界：**engine core 只认 token，前端认字符，协议层只认 JSON**。为什么不把
detokenize 放进 engine core？改用"如果放进去会付出什么代价"来对照，每条都能落到代码上：

- **调度步时延**：core 是单线程忙循环（`vllm/v1/engine/core.py:1860-1871`），`step()` 的耗时
  直接决定吞吐；detokenize 是纯 Python 字符串操作，放进去就是每一步多一段不可并行的工作。
- **重复解码**：文本只有"最终回包的那个前端"需要；core 服务多个前端时，在 core 里解码等于解
  一遍再丢掉（`--api-server-count > 1` 的主机就是这样）。
- **想不要文本的部署**：`detokenize=False` 时 tokenizer 被置为 `None`
  （`vllm/v1/engine/output_processor.py:321-322`），detokenizer 退化成只收 token id
  （`vllm/v1/engine/detokenizer.py:103-105`）；core 里没有"文本可选"这一层。

反方向同理：`max_tokens` 与 `stop_token_ids` 只看最后一个 token id，不需要文本，所以留在最便宜
的 engine core 里判。

## 二、关键数据结构

### 2.1 `EngineCoreOutput`：engine core 的一句话汇报

`vllm/v1/engine/__init__.py:286-299`

```python
class EngineCoreOutput(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,
):  # type: ignore[call-arg]
    request_id: str
    new_token_ids: list[int]

    new_logprobs: LogprobsLists | None = None
    new_prompt_logprobs_tensors: LogprobsTensors | None = None

    pooling_output: torch.Tensor | None = None

    finish_reason: FinishReason | None = None
    stop_reason: int | str | None = None
```

`msgspec` 是带 schema 的序列化库，用法像 dataclass、编解码比 pickle 快。三个类参数各有后果：
`array_like=True` 表示**按字段顺序序列化成数组而非 map**——省掉每个对象的 key，代价是字段顺序
就是线格式，所以新字段只能追加在尾部（源码多处写着 "Appended last so `array_like` positional
serialization stays backward compatible"）；`omit_defaults=True` 表示等于默认值的字段不占位，
尾部追加可选字段因此安全；`gc=False` 表示不注册进循环垃圾回收——量级是"每步每请求一个 ×
DP rank × batch"，1K 请求、4 个 DP rank 就是每步 4000 个，注册成本比泄漏风险更值得省。

上面只截了前 6 个字段，完整定义到 `stop_reason` 之后还有 `events`、`kv_transfer_params`、
`spec_decode_metrics`、`mm_cache_miss_hashes` 等十余个（`vllm/v1/engine/__init__.py:300-340`）。
按"谁写谁读"分四组：

- `new_token_ids`：`Scheduler._update_request_with_output` 写，detokenizer 读。
- `finish_reason` / `stop_reason` / `events`：`check_stop` 的结果与 `_free_request` 写，
  `make_request_output` 与统计读。`events` 是调度事件（`QUEUED` / `SCHEDULED` /
  `PREEMPTED`，`vllm/v1/engine/__init__.py:259-283`），只用于算排队与抢占的时长。
- `new_logprobs` 系列：`scheduler.update_from_output` 从 `ModelRunnerOutput` 切出、
  `LogprobsProcessor` 读；`kv_transfer_params` / `spec_decode_metrics` / `mm_cache_miss_hashes`
  是旁路，原样透传给 `RequestOutput` 或触发重试。

`finished` 是派生属性（`vllm/v1/engine/__init__.py:337-339`）：
`return self.finish_reason is not None`。没有独立字段，也就不存在两个字段互相矛盾的可能。

### 2.2 `EngineCoreOutputs`：一步一批

字段不多（`vllm/v1/engine/__init__.py:354-386`）：`engine_index`、`outputs: list[EngineCoreOutput]`
（注释标着 `[num_reqs]`）、`scheduler_stats`、`timestamp`、`utility_output`、`finished_requests`、
DP 用的 `wave_complete` / `start_wave`，以及 `weight_version`。

三个要点：`outputs` 只含**这一步产出了东西**的请求（纯 prefill 步、被抢占的请求都不在里面），
所以 `process_outputs` 不能假设它覆盖全部在跑的请求；`timestamp` 是 engine core 的
`time.monotonic()`（`__post_init__` 里补），用来算 TTFT/TPOT，跨进程只用差值；`wave_complete`
/ `start_wave` 是 DP 波次信号，由 [第 7 章](../07-engine-core/README.md) 的 coordinator 消费。

### 2.3 `RequestState`：前端的唯一状态机

构造函数有 20 多个参数，影响输出语义的是这几个：

| 字段 | 含义 | 不变量 |
|---|---|---|
| `request_id` | engine core 内部 id（随机生成） | 是 `OutputProcessor.request_states` 的键 |
| `external_req_id` | 用户给的 id | 一个 external 可对应多个 internal（`n>1`），反之不行 |
| `output_kind` | 全量/增量/只最后一条 | 构造后不变 |
| `prompt_token_ids` | prompt 的 id 列表 | 与其它持有者共享同一个 list 且只原地追加 |
| `detokenizer` | 增量解码器 | 用不到时为"空实现"，永不为 `None` |
| `logprobs_processor` | 概率累积器 | 只有 pooling 请求才是 `None` |
| `is_prefilling` | 是否还在 prefill | 第一条输出到达后置 `False` |
| `sent_tokens_offset` | DELTA + `stream_interval` 下已发出的 token 数 | 单调不减 |
| `queue` | 单槽收集器 | `AsyncLLM` 路径非空，`LLMEngine` 路径为 `None` |

两条不变量：`request_states` 用**内部 id** 作键，对外暴露 `external_req_id`，映射表是
`external_req_ids`（`vllm/v1/engine/output_processor.py:604`）；`queue` 是否为 `None` 决定
走"队列"还是"返回列表"两条出口。

### 2.4 `CompletionOutput` 与 `RequestOutput.add`

`vllm/outputs.py:87-101`

```python
    index: int
    text: str
    token_ids: GenericSequence[int]
    cumulative_logprob: float | None
    logprobs: SampleLogprobs | None
    routed_experts: np.ndarray | None = None  # [seq_len,layer_num,topk]
    finish_reason: str | None = None
    stop_reason: int | str | None = None
    lora_request: LoRARequest | None = None
    sampling_mask: SamplingMask | None = None
    spec_decode_metrics: RequestSpecDecodeMetrics | None = None
    weight_versions: list[WeightVersionSpan] | None = None

    def finished(self) -> bool:
        return self.finish_reason is not None
```

`finish_reason` 在这里已是**字符串**（枚举 `__str__` 返回 `FINISH_REASON_STRINGS[value]`），
转换在 `_new_completion_output`（`vllm/v1/engine/output_processor.py:561`）——对外 API 的边界。

`RequestOutput.add` 决定"多条输出怎么合并"（`vllm/outputs.py:211-226`）：`finished` 取或、
`kv_transfer_params` / `metrics` 取新值，然后按 `CompletionOutput.index` 找到同一条候选；
`aggregate=True` 时做 `completion.text += next_completion.text` 与
`token_ids.extend(...)`，否则整条替换。`aggregate` 只在 DELTA 下为真
（`vllm/v1/engine/output_processor.py:64`：`self.aggregate = output_kind == DELTA`），含义是
生产端快于消费端时 DELTA 输出可以拼接而不丢内容。按 `index` 匹配保证 `n>1` 时不同候选不互相
覆盖。

## 三、主流程逐步拆解

### 3.1 engine core 组包

`update_from_output` 是唯一产出 `EngineCoreOutput` 的地方：`should_emit_output` 为真时，它按
`request.client_index` 分组 append 一个 `EngineCoreOutput`
（`vllm/v1/core/sched/scheduler.py:2684-2711`）。`should_emit_output` 是
`bool(new_token_ids or pooler_output is not None or stopped)`
（`vllm/v1/core/sched/scheduler.py:2612-2614`）——纯 prefill 步不发输出，但"停了却没吐 token"
（abort、encoder-only 走完）要发，否则前端永远等不到结束。

返回的 dict 键是 `client_index`（哪个前端）、值是一批输出；`EngineCoreProc._process_engine_step`
把它逐项塞进 `output_queue`（`vllm/v1/engine/core.py:1933-1936`），输出 socket 线程再 msgpack
编码后 PUSH（`vllm/v1/engine/core.py:2392-2419`）。

### 3.2 前端拉取与切块

`AsyncLLM` 的后台任务（`vllm/v1/engine/async_llm.py:906-920`）先
`await engine_core.get_output_async()` 拿一批，再按 `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` 切片逐片
调 `process_outputs`，片间 `await asyncio.sleep(0)`——源码注释说这是为了"don't block the event
loop for too long"。`LLMEngine` 则同步调 `get_output()`
（`vllm/v1/engine/llm_engine.py:337-363`）。两条路径都在 `process_outputs` 之后立刻处理
`reqs_to_abort`（`llm_engine.py:374-376`、`async_llm.py:945-949`），原因见 3.5。

### 3.3 `process_outputs`：逐条状态迁移

入口注释是这个函数最重要的文档（`vllm/v1/engine/output_processor.py:782-790`），原文大意：
vLLM V1 尽量不写遍历整个 batch 的 Python 循环，"this is the only function that should loop
over EngineCoreOutputs"。这句约束解释了为什么统计、spec-decode 累积、多模态 cache-miss 重试
这几件事全挤在同一个 `for` 里而不各写一个 pass（后两者在下面几段里有代码）。

循环第一件事是**按 request_id 找状态**（`vllm/v1/engine/output_processor.py:793-798`）：
`req_state = self.request_states.get(req_id)`，拿到 `None` 就 `continue`，注释是
"Ignore output for already-aborted request"。

"already-aborted"是唯一合法的找不到状态的情况：前端 abort 时删了 `request_states` 里的条目，
而 engine core 里排队的那一步仍会为它产出输出。**这是必须容忍的竞态，不是 bug**。

接下来 800-844 行是三条旁路，都在输出组装之前：`engine_core_output.error` 非空（到达即被拒，
如引擎 paused）→ 异常塞队列、`_finish_request`、id 加进 `reqs_to_abort`；多模态缓存 miss +
`finish_reason == ERROR` → 翻译成 `retryable=True` 的 `RequestError` 并把 `pooling_output`
换成空张量以走 pooling 分支；统计与 spec-decode 累积。

### 3.4 detokenize、停串与 logprobs

真正的文本在这 25 行里产生（`vllm/v1/engine/output_processor.py:846-870`）：

```python
            if pooling_output is None:
                assert req_state.detokenizer is not None
                assert req_state.logprobs_processor is not None
                if new_token_ids and weight_version is not None:
                    req_state.track_weight_version(weight_version)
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
                # …（此处还有 new_sampling_mask 的累积）
                # 3) Compute sample and prompt logprobs for request,
                # if required.
                req_state.logprobs_processor.update_from_output(engine_core_output)
```

三个细节：

- `num_prev_tokens` 在 `update` 前记录、停串命中后传给 `_trim_surplus_tokens`。因为 `update`
  内部可能把已追加的 token 又删掉（4.4 讲），而 `engine_core_output.new_token_ids` 还是原始的。
  `_trim_surplus_tokens`（`vllm/v1/engine/output_processor.py:924-943`）把 `new_token_ids`、
  `new_logprobs`、`new_sampling_mask`、`routed_experts` 一起裁到 detokenizer 实际保留的长度。
- **先 trim，后 logprobs**：trim 在 859 行、`update_from_output` 在 870 行。反过来的话
  logprobs 会多一行，`text` 与 `logprobs` 长度不一致。
- 停串可以覆盖 `finish_reason`：engine core 可能已判 `LENGTH`，文本层又命中停串，这里无条件
  改成 `STOP` 并把 `stop_reason` 写成字符串。优先级见第六节。

### 3.5 组装输出、分发与清理

`vllm/v1/engine/output_processor.py:876-910`：

```python
            # 4) Create and handle RequestOutput objects.
            if request_output := req_state.make_request_output(
                new_token_ids,
                pooling_output,
                finish_reason,
                stop_reason,
                kv_transfer_params,
                ec_transfer_params,
                error=request_error,
            ):
                if streaming_chunk_boundary:
                    request_output.finished = False

                if req_state.queue is not None:
                    # AsyncLLM: put into queue for handling by generate().
                    req_state.queue.put(request_output)
                else:
                    # LLMEngine: return list of RequestOutputs.
                    request_outputs.append(request_output)

            # Free completed requests.
            if finish_reason is not None:
                if streaming_chunk_boundary:
                    # …（流式输入：接下一个 chunk）
                else:
                    self._finish_request(req_state)
                    if req_state.streaming_input or not engine_core_output.finished:
                        # EngineCore may still have the request: a stop string
                        # was detected here, or an in-flight streaming-input
                        # chunk may re-create the session.
                        reqs_to_abort.append(req_id)
```

`# …（…）` 是省略标注，其余为原文。

三件事：**`make_request_output` 可能返回 `None`**，此时什么也不发，但清理逻辑照跑——"返回
None 却仍然结束"是容易读漏的组合。三种成因里有一种需要先补背景：

- FINAL_ONLY 且未结束（`vllm/v1/engine/output_processor.py:388-393`）；
- `stream_interval` 还没攒够 N 个新 token（`:405-418`）；
- `n>1` 且当前不是最后一个子请求。

**`n>1` 的父子结构**：`n` 是在**前端**拆开的，不是调度器。`LLMEngine.add_request` 建一个
`ParentRequest`（`vllm/v1/engine/parallel_sampling.py:13-47`）再 fan out 出 `n` 个子请求
（`vllm/v1/engine/llm_engine.py:321-330`），子请求 id 是 `f"{index}_{parent_id}"`
（`parallel_sampling.py:92-103`），每个子请求有自己的 `RequestState` 与队列（`request_index`
即候选序号）。收结果时 `make_request_output` 调 `parent_req.get_outputs(...)`
（`output_processor.py:434-443`）：流式模式各发各的；FINAL_ONLY 下只要还有子请求没结束就返回
空列表（`parallel_sampling.py:130-136`），于是 `None`——这就是"全量输出要等齐 `n` 个候选"。

**`reqs_to_abort` 是最反直觉的一段。** `finish_reason` 由前端停串给出时，engine core 里的
`Request` 通常还活着（它不知道文本匹配了）。`_finish_request` 只清前端状态，KV 块和调度
队列条目要靠 `reqs_to_abort` 传回 engine core 才释放。`not engine_core_output.finished` 正是
"engine core 以为它还活着"的判据。

**`streaming_chunk_boundary`**（`vllm/v1/engine/output_processor.py:872-874`）：流式输入时一个
`finish_reason` 可能只意味着"这段输入算完了"，所以 887 行把 `finished` 改回 `False` 并接上
下一个输入 chunk。这是全章唯一"`finish_reason` 非空但 `finished` 为假"的合法组合。

## 四、Detokenizer 的增量解码

### 4.1 为什么不能逐 token 解码

byte-level BPE（GPT-2 系）把字节映射成可见字符，一个 token 对应若干字节；byte-fallback
（SentencePiece 的 `<0xE4>` 之类）更直接，一个 token 就是一个字节。于是"字符"和"token"的边界
根本不对齐：

```text
  字符：        好
  UTF-8 字节:   E5 A5 BD
  切分方式 A:   [E5 A5] [BD]          ← 两个 token
  切分方式 B:   [E5] [A5] [BD]        ← 三个 token

  decode([E5])        -> "�"   （半个字符）
  decode([E5,A5])     -> "�"   （还是半个）
  decode([E5,A5,BD])  -> "好"  （齐了）
```

所以解码器必须能表达"这一轮凑不出字符"：**返回空串**，同时**不推进读取位置**。

### 4.2 慢路径：`detokenize_incrementally`

这个方法的存在意义是**绕开 tokenizer 的上下文相关清理规则**。它解两次再相减
（`vllm/tokenizers/detokenizer_utils.py:233-254`）：

```python
    output_token_count = len(prev_tokens) + len(new_tokens)
    window_start = (
        0 if is_first_iter else min(prefix_offset, read_offset, len(prev_tokens))
    )
    output_tokens = (
        prev_tokens[window_start:] if window_start else prev_tokens
    ) + new_tokens
    # …（首轮 is_first_iter 时这里把 new_tokens 换成整个窗口）
    # The prefix text is necessary only to defeat cleanup algorithms in
    # the decode which decide to add a space or not depending on the
    # surrounding ids.
    if tokenizer.is_fast or not tokenizer.get_added_vocab():
        prefix_text = tokenizer.convert_tokens_to_string(
            output_tokens[prefix_offset - window_start : read_offset - window_start]
        )
```

注释是答案本身：SentencePiece 系 tokenizer 会根据上下文决定加不加空格，单独解一个新 token
得到的字符串，和"跟在前面文本后面"时不一样；带上一个 token 的前缀一起解，再把前缀贡献的部分
减掉，才是真正该追加的字符。

返回值是四元组（`vllm/tokenizers/detokenizer_utils.py:277`）：
`return new_tokens, new_text, read_offset, output_token_count`。它同时是**下一次调用的输入**，这是最容易读漏的一点：

| | 本轮作为输入 | 本轮返回 | 下一轮变成 |
|---|---|---|---|
| `prefix_offset` | 上轮的 `read_offset` | 旧 `read_offset` | 下一轮的 `prefix_offset` |
| `read_offset` | 上轮的 `output_token_count` | `output_token_count` | 下一轮的 `read_offset` |

两个指针**整体右移一格**，中间夹着"刚生成的那个 token"。拿 4.1 的 `[E5][A5][BD]` 走一遍
（设 `prefix_offset=5`、`read_offset=6`）：

```text
  第 1 轮 [E5]         → "�"  → 返回 ""，offset 不动
  第 2 轮 [E5, A5]     → "�"  → 返回 ""，offset 不动
  第 3 轮 [E5, A5, BD] → "好" → 返回 "好"，两个指针右移
```

前两轮窗口越来越长，正是因为失败路径不推进 offset；第三轮成功后窗口又回到只夹一个 token。

半个字符的处理在函数末尾（`vllm/tokenizers/detokenizer_utils.py:269-274`）：

```python
    if len(new_text) <= len(prefix_text) or new_text.endswith("�"):
        # utf-8 char at the end means it's a potential unfinished byte sequence
        # from byte fallback tokenization.
        # If it's in the middle, it's probably a real invalid id generated
        # by the model
        return new_tokens, "", prefix_offset, read_offset
```

两个条件：没有新增字符，或末尾是替换字符。两种都返回**旧的** `prefix_offset` /
`read_offset`，即**不推进**。于是下一轮 `window_start` 仍在老位置，`output_tokens` 会包含上轮
那个字节 token，窗口自动增长，直到凑出完整字符。这就是"暂不输出、等下一个 token 合并"的全部
机制——没有额外缓冲队列，靠 offset 不动实现。

`new_tokens` 仍然返回并被 `SlowIncrementalDetokenizer.decode_next` 追加进 `self.tokens`
（`vllm/v1/engine/detokenizer.py:353-368`），所以 token 记账不受影响，只有文本被推迟。

### 4.3 快路径：`DecodeStream`

tokenizer 是 HuggingFace `TokenizersBackend` 时走快路径（`vllm/v1/engine/detokenizer.py:71-73`、
`107-112`），直接用 tokenizers 库的 `DecodeStream`，省掉"解两次再相减"的 Python 开销。构造时
它不喂整个 prompt，只喂一小段尾巴：`DecodeStream(ids=get_decode_stream_seed(...),
skip_special_tokens=...)`（`vllm/v1/engine/detokenizer.py:241-246`）。

`get_decode_stream_seed`（`vllm/v1/engine/detokenizer.py:36-68`）的取舍：种子只影响第一段
delta，但有些 decoder（Metaspace / SentencePiece 系）对"文本开头"特殊处理——开头会吞掉或补上
一个空格，所以种子必须是**能独立解出非空文本**的若干个 token，这个数就是
`INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET = 5`
（`vllm/tokenizers/detokenizer_utils.py:57-59`，注释自认 "arbitrary value"，取"比 1 大得多"的
保守值）。它之外还有两个兜底常数（`detokenizer.py:27-33`）：**3** 对应"一个 UTF-8 字符最多
4 字节"，用来在种子末尾仍是 U+FFFD 时向前补齐；**256** 防病态 tokenizer（比如一长串被跳过的
special token 解不出任何文本），超过就退回用整个 prompt。三个数合起来就是"短尾巴优先，解不出
就扩大，实在不行才全解"。

快路径也要处理半字符与非法前缀：`_protected_step`（`vllm/v1/engine/detokenizer.py:283-307`）
捕获 tokenizers 抛的 `Invalid prefix encountered` 并重建 `DecodeStream`（upstream issue
17448：某些 tokenizer 产生非单调 UTF-8 输出会搞坏 DecodeStream 内部状态）。**这是已知的、
接受了的降级**：重建后该请求后续文本可能不如慢路径准，但比整个请求失败好。

### 4.4 停串与回退缓冲

停串判定在 `BaseIncrementalDetokenizer.update`（`vllm/v1/engine/detokenizer.py:178-201`）：

```python
        # 2) Evaluate stop strings.
        stop_string = None
        if token_offsets is not None and self.num_output_tokens() > self.min_tokens:
            # Support min_tokens, see https://github.com/vllm-project/vllm/pull/22014
            stop_check_offset = token_offsets[max(self.min_tokens - num_prev_tokens, 0)]
            stop = check_stop_strings(
                output_text=self.output_text,
                new_char_count=len(self.output_text) - stop_check_offset,
                stop=self.stop,
                include_in_output=self.include_stop_str_in_output,
            )
            if stop is not None:
                stop_string, truncate_to = stop
                # …（按 truncate_to 截断 output_text；再按
                #    bisect_left(token_offsets, …) 反查该保留几个 token）
```

要点：`token_offsets` 只在**有停串时**才建立（`vllm/v1/engine/detokenizer.py:165`），是"每个
新 token 结束后文本总长度"，也是按字符位置反查 token 边界的唯一依据；`min_tokens` 在这里又出现
一次，用 `token_offsets[max(min_tokens - num_prev_tokens, 0)]` 把搜索起点推到受保护区间之外
——这是**与 engine core 独立的第二处实现**；`bisect_left(token_offsets, stop_end, lo=1)` 把
"文本截断位置"换算成"保留几个 token"，投机解码一步多 token 时必须有，否则 `token_ids` 会比
`text` 长。

`update` 开头还有一段处理 engine core 已判停的情况（`vllm/v1/engine/detokenizer.py:153-159`）：
`stop_terminated` 为真且不允许停串入输出时，把最后一个 token 从解码输入里摘掉，随后再补回
`self.token_ids`（172-176 行）。所以语义是"`text` 里没有、`token_ids` 里有"。

### 4.5 回退缓冲：`max(len(stop)) - 1` 的来历

`get_next_output_text`（`vllm/v1/engine/detokenizer.py:207-222`）决定这一轮该吐多少字符：

```python
        # We return the full output text if the sequence is finished.
        buffer_length = 0 if finished else self.stop_buffer_length
        if not delta:
            if not buffer_length:
                return self.output_text
            return self.output_text[:-buffer_length]
```

`stop_buffer_length = max(len(s) for s in self.stop) - 1`，只在
`include_stop_str_in_output=False` 时非零（`vllm/v1/engine/detokenizer.py:133-136`）。

为什么减一？下面用**归谬**推一遍，索引全部按 0 起。设最长停串长度为 L，压住末尾
b = L-1 个字符：文本长度为 n 时，这一轮能发出去的是前缀 `text[0 : n-b]`，即索引
`0 … n-b-1`。

先确定危险发生在哪一轮。它**不在命中的那一轮**：`update()` 先追加 token、再判停串、命中就
截断，而 `get_next_output_text` 是在这之后由 `make_request_output` 调用的
（`vllm/v1/engine/output_processor.py:852-877`），所以命中那一轮发出去的已经是截断后的文本。
危险在**上一轮**——停串的前半截可能已经被发走，而客户端收到的字符收不回来。

于是要求是：任何停串（长度 L' ≤ L）在完成的上一轮，都还没有被发出过。设它在文本长度 m 的那
一轮完成，占索引 `[p, p+L'-1]`（末字符索引 `m-1`，所以 `p = m-L'`）。最后这个 token 最少只
贡献 1 个字符（换行符这种单字节 token），所以上一轮文本长度最坏是 `m-1`，当时能发出的前缀
长度是 `(m-1)-b`。要求停串首字符 p 还没被发出，即 `(m-1)-b ≤ p = m-L'`，解得 **b ≥ L'-1**；
取最长的 `L'=L`，就是 `b = L-1`。

归谬检查"为什么不能再少压一个"：若 `b = L-2`，则上一轮已发出的前缀长度是
`(m-1)-(L-2) = m-L+1 = p+1 > p`，停串首字符已经发给了客户端——之后无论怎么截断都收不回来。
所以 L-1 是**下界且可取**，这就是那个 `-1`。

## 五、logprobs 与 prompt logprobs

### 5.1 `LogprobsProcessor` 收什么

`LogprobsProcessor` 是 `@dataclass(slots=True)`，只有八个字段
（`vllm/v1/engine/logprobs.py:30-45`）：`tokenizer`（`detokenize=False` 时为 `None`）、
`logprobs`、`prompt_logprobs`、`cumulative_logprob`、`num_logprobs`、`num_prompt_logprobs`、
`prompt_token_id_logprobs`（"set once on the final prefill chunk"）、
`detokenize_sample_logprobs`（"False keeps sample logprobs without decoded token strings"）。

`from_new_request`（`vllm/v1/engine/logprobs.py:47-75`）决定形态：`num_logprobs is None` 时
整条概率链路关闭（`logprobs=None`、`cumulative_logprob=None`）；开了 prompt logprobs 会建容器
并按 `prompt_logprob_start` 在前面补 `None` 占位；`cumulative_logprob` 初始化为 `0.0` 表示
"开启累积"。

### 5.2 采样 token 的 logprob 在哪儿

`_update_sample_logprobs`（`vllm/v1/engine/logprobs.py:91-94`）：

```python
        token_ids, logprobs, ranks, _ = logprobs_lists
        # Sampler puts the sampled logprob in first.
        for sampled_token_logprob in logprobs[:, 0].tolist():
            self.cumulative_logprob += sampled_token_logprob
```

**采样器保证"被选中的那个 token 的 logprob 排在第 0 列"**，这是一个跨进程隐式契约：engine
core 侧 sampler（[第 12 章](../12-model-runner/README.md)）必须遵守，前端没有任何断言
校验。`cumulative_logprob` 是纯累加，没有下溢保护。

`_append_rows`（`vllm/v1/engine/logprobs.py:140-141`）做宽度裁剪：
`width = token_ids.shape[1] if num_logprobs == -1 else num_logprobs + 1`。这里有两个约定：

- **`-1` 是"返回全词表"的哨兵值**，不是"负数截断"。校验在
  `vllm/sampling_params.py:749`（"logprobs must be non-negative or -1"），所以取值只有
  `None`（关闭）、`0`、正整数、`-1` 四种。`num_logprobs = -1` 时宽度取张量本身的列数
  （全词表）；`num_logprobs = 0` 时宽度是 `0 + 1 = 1`，只留采样 token 自己那一项。
- **`+1` 是 OpenAI 约定**：除 top-N 之外还要给采样 token 留一格，即使它不在 top-N 里。

`ranks` 是采样 token 的排名，由 `append_logprobs_for_next_position`
（`vllm/logprobs.py:576-577`）插成字典第一项。

每个 logprob 项还有 `decoded_token` 字段。候选 token 是半个字符时单独解码会得到 `�`；
`_decode_rows`（`vllm/v1/engine/logprobs.py:162-188`）用同行之前的位置与本批更早的行拼上下文
重算，上限 4 个 token。修的是**展示字符串**，不参与停止判定。

### 5.3 prompt logprobs 的 DELTA 语义

`pop_prompt_logprobs`（`vllm/v1/engine/logprobs.py:190-208`）的 docstring 说明了为什么需要
"弹出"：分块预填充让 prompt logprobs 分批到达并累积，而 DELTA 要求它们**只发一次**且在
prefill 结束时发——靠"弹出即清空"实现。CUMULATIVE 模式则每轮重发全量
（`vllm/v1/engine/output_processor.py:485-493`）。

### 5.4 `RequestOutput` 里的结构

| 字段 | 类型 | 语义 |
|---|---|---|
| `RequestOutput.prompt_logprobs` | `list[dict[int, Logprob] | None] | None` | 每个 prompt 位置一项，未打分是 `None` |
| `RequestOutput.prompt_token_id_logprobs` | `np.ndarray` | `[prompt_len-1-start, num_ids]`，打分指定 id 而非 top-k |
| `CompletionOutput.logprobs` | `list[dict[int, Logprob]] | FlatLogprobs | None` | 每个输出位置一项 |
| `CompletionOutput.cumulative_logprob` | `float | None` | 采样 token 的 logprob 累加 |

`flat_logprobs=True` 时两个容器都变成 `FlatLogprobs`（几个并列数组）；源码注释说 "GC costs of
FlatLogprobs is significantly smaller"，因为 `list[dict]` 每个位置一个字典。

## 六、stop 条件判定优先级

| # | 判定点 | 触发条件 | 结果 | 在哪判 |
|---|---|---|---|---|
| 1 | EOS | `last_token_id == sampling_params.eos_token_id` | `FINISHED_STOPPED` | engine core |
| 2 | `stop_token_ids` | `last_token_id in sampling_params.stop_token_ids_set` | `FINISHED_STOPPED`，`stop_reason` = 该 id | engine core |
| 3 | 长度上限 | `num_tokens >= max_model_len` 或 `num_output_tokens >= max_tokens` | `FINISHED_LENGTH_CAPPED` | engine core |
| 4 | `min_tokens` 闸门 | 采样期已屏蔽停止 token；这里 `num_output_tokens < min_tokens` → `return False` | 不停止 | 采样器（主）+ engine core（保险） |
| 5 | 重复检测 | `repetition_detection` 匹配 | `FINISHED_REPETITION` | engine core |
| 6 | `stop` 字符串 | 解码后的文本里出现 | `finish_reason` 覆写为 `STOP` | 前端 |
| 7 | abort | 客户端断连 / 显式 abort | `FINISHED_ABORTED` → `ABORT` | 前端发起，engine core 执行 |
| 8 | error | 请求级错误 | `FINISHED_ERROR` → `ERROR` | 两侧都可能 |

顺序即表序，`min_tokens` 在的位置是**刻意**的，源码有注释
（`vllm/v1/core/sched/utils.py:121-127`）：

```python
    # Note(arpera):
    # Order of checks is important for min_tokens
    # If you decide to change the order, first look at these PRs please:
    # 47489, 49521, and 51299
    # These PRs show some reasoning about the order of checks
    if request.num_output_tokens < sampling_params.min_tokens:
        return False
```

`min_tokens` 有**两层实现**，主闸门在采样器，不在 `check_stop`。

**第一层（主闸门）** 在 `logit_bias` 这个 logits processor 里。`add_request` 先算
`min_len = prompt_len + min_tokens`，并把 `all_stop_token_ids`（EOS 也在里面，见
`vllm/sampling_params.py:819-822`）写进 UVA 张量（`vllm/v1/worker/gpu/sample/logit_bias.py:93-110`）；kernel 里
`pos + 1 < min_len` 成立时，把这些 id 的 logit 直接写成 `-inf`
（`vllm/v1/worker/gpu/sample/logit_bias.py:238-297`）。所以这段区间内**根本采不出**停止 token，包括 EOS。

**第二层（保险）** 是 `check_stop` 里那个 `return False`：它排在长度判定之后
（`vllm/v1/core/sched/utils.py:126-127`），兜住不经过该 processor 的路径。注释提醒改动顺序要
先看三个 PR，就是因为这里的顺序与 `min_tokens` 语义耦合。

唯一的**例外**是开了 structured output：语法可能要求下一个 token 必须是停止 token，把它 mask
掉会让整行 logit 变全 `-inf`，采样器无从下手。此时 `restore_when_all_masked` 为真（建表时等于
`structured_outputs is not None`，`vllm/v1/worker/gpu/sample/logit_bias.py:107-109`），kernel
在发现整行全 `-inf` 后把停止 token 的原值恢复回来（同文件 `:248-288`）。logits processor 的
先后顺序见 [第 12 章](../12-model-runner/README.md) §4.6。

由此可推：`check_stop` 里的第 4 条**挡不住** EOS 与 `stop_token_ids`（它们在前面），而
`ignore_eos=True` 时 `eos_token_id` 是 `None`（`vllm/sampling_params.py:816-817`），第 1 条
永不成立。所以在正常路径上，`min_tokens` 期间唯一能停的仍然是第 3 条长度上限——"minimum
tokens"不是靠让判定失效实现的，而是靠采样期让停止 token 概率为 0。

第 6 条永远晚于 1—5 条，因为它需要文本。**因此一个请求可能同时满足"`max_tokens` 用尽"和"匹配
停串"**，此时 `process_outputs` 把 `finish_reason` 改成 `STOP`
（`vllm/v1/engine/output_processor.py:856-858`）——字符层覆盖 token 层。停串之间还有"最早完成
者优先"规则（`vllm/v1/engine/detokenizer.py:398-410`）：都命中时选文本里结束位置最靠前的，
平手按 `stop` 列表顺序，目的是让"一步追加多个 token"与"一个 token 一个 token 追加"结果一致。

最终映射：`FinishReason.__str__` 查 `FINISH_REASON_STRINGS = ("stop", "length", "abort",
"error", "repetition")`（`vllm/v1/engine/__init__.py:37`）；`RequestStatus` → `FinishReason`
的表在 `vllm/v1/request.py:461-469`，其中 `FINISHED_IGNORED`（prompt 超长被丢弃）也映射成
`LENGTH`，为对齐 OpenAI API 语义。

## 七、中断、abort 与没人消费

### 7.1 客户端断连的三段链路

```text
  浏览器关连接
    → Uvicorn 收到 http.disconnect
    → with_cancellation 的 cancellation_task 先完成，取消 handler_task
      （vllm/entrypoints/serve/utils/api_utils.py:70-113）
    → StreamingResponse 生成器被关闭 → GeneratorExit
    → AsyncLLM.generate 的 except (CancelledError, GeneratorExit) 分支
      → await self.abort(q.request_id, internal=True)
```

最后一段在 `vllm/v1/engine/async_llm.py:831-839`：

```python
        # If the request is disconnected by the client, generate()
        # is cancelled or the generator is garbage collected. So,
        # we abort the request if we end up here.
        except (asyncio.CancelledError, GeneratorExit):
            if q is not None:
                await self.abort(q.request_id, internal=True)
```

`with_cancellation` 的 docstring 解释了为什么不用 `request.is_disconnected`（中间件会让它
失效），以及它借用的 Starlette `StreamingResponse` 做法——两个任务赛跑，谁先完成就取消另一个
（ASGI 服务端的标准写法）。

**为什么 `GeneratorExit` 等价于"客户端断开"**：异步生成器被 `close()` 时，Python 会在它当前
暂停的 `yield` 处抛一个 `GeneratorExit`；只有"消费者不再要后续元素"时才会有人调 `close()`
（生成器被回收、或上层任务被取消）。所以 `generate()` 捕获它，就等价于"没有人在等这条流了"。
`asyncio.CancelledError` 是同一个意思的另一条来路（任务被直接 cancel）。

### 7.2 `abort_requests`：双入口与收尾

`abort_requests`（`vllm/v1/engine/output_processor.py:650-666`）先解析 id 空间：
`internal=True` 时把传入的 id 当内部 id，并把它从 `external_req_ids` 的反向映射里摘掉；
`internal=False` 时把传入的 id 当 external id，用 `self.external_req_ids.pop(request_id, [])`
展开成它对应的全部内部 id（`n>1` 时有多个）。两路的结果汇进 `internal_req_ids`，后面统一处理。

收尾时给每个请求造一条**最终 abort 输出**（`vllm/v1/engine/output_processor.py:673-688`）：
`finish_reason=FinishReason.ABORT`、`new_token_ids=[]`。pooling 请求额外塞一个空 CPU 张量，
因为 pooling 分支要求 `pooling_output is not None`（注释："Set pooling_output is not None to
correctly enter the abort pooling branch"）。这条输出保证 `generate()` 的
`while not finished` 能退出——**abort 不是取消，而是"用一个 ABORT 结束原因收尾"**。

之后才通知 engine core（`vllm/v1/engine/async_llm.py:987-988`）。顺序很重要：**先清前端状态，
再通知 engine core**；反过来 engine core 可能在这一步产出输出并被当成正常输出吐给已断开的
客户端。

### 7.3 引擎已完成但没人消费

三种情况分开。**慢于生产者**：`RequestOutputCollector` 是单槽的
（`vllm/v1/engine/output_processor.py:71-85`），槽满时 `put` 不阻塞而是 `add` 合并，所以慢
客户端只会让 DELTA 粒度变粗——**没有无界队列**。**消费者消失**：`generate()` 的 `finally`
会 `q.close()`（`vllm/v1/engine/async_llm.py:879-881`）；更极端时
`RequestOutputCollector.__del__`（`output_processor.py:112-115`）取消挂着的输入流任务。
**没人消费但没断连**：engine core 继续算到自然结束并释放 KV 块，因为"还有没有人要"它不知道。

三种情形按代价排序：**慢消费**只浪费内存里的一个槽位；**断连**会立刻 abort，浪费最多一步；
**挂住**最贵——同时白算 token、占 KV 块、占 batch 槽位，且拒绝让位。量级：按 50 token/s 算，
挂 60 秒就是 3000 个白算 token 加这段时间的全部 KV；`max_num_seqs` 个这样的请求挂满，等于
吞吐归零而 GPU 满载。

引擎自己崩了是另一条路：`output_handler` 捕获异常后调 `propagate_error`
（`vllm/v1/engine/async_llm.py:963-976`），把异常塞进**每个**还活着的请求的队列
（`vllm/v1/engine/output_processor.py:629-633`），于是每个 `generate()` 都抛异常而不是静默挂住。

## 八、一个 token 的完整时序

假设 `stream=True`（DELTA）、单卡：

```text
  ── 进程：worker（第 11 章）──────────────────────────────────────────
  sampler 采样出 id=1234，logprob 在第 0 列
     ModelRunnerOutput{sampled_token_ids, logprobs, …}        ← 第 12 章

  ── 进程：engine core ───────────────────────────────────────────────
  append_output_token_ids(1234) → check_stop()
     EOS? no  stop_token_ids? no  max_tokens? no
     EngineCoreOutput{request_id, new_token_ids=[1234], finish_reason=None}
     EngineCoreOutputs{outputs=[…], timestamp=t} → msgpack → ZMQ PUSH
     ───────────────── 进程边界（ZMQ）─────────────────
  ── 进程：前端进程（API server）─────────────────────────────────────
  [前端·引擎抽象] get_output_async() → 按 CHUNK_SIZE 切块
     request_states["req-abc"] → RequestState
     detokenizer.update([1234], stop_terminated=False)
         decode_next(1234) → "好"（半个字符则返回 ""，offset 不动）
         check_stop_strings → None
     logprobs_processor.update_from_output → cumulative_logprob += lp
     make_request_output: DELTA → 只切新 token
     → RequestOutput{outputs=[CompletionOutput{text="好", …}], finished=False}
     queue.put(…)      ← 单槽，槽满则 add 合并
  [前端·协议层] generate(): q.get_nowait() or await q.get() → yield
     ChatStreamProcessor.step(delta_text, token_ids, finish_reason)
     → ChatCompletionStreamResponse(object="chat.completion.chunk", …)
     → yield f"data: {data}\n\n"

  ── 客户端 ──────────────────────────────────────────────────────────
  收到一帧 SSE，渲染出"好"
```

最后一段的代码只有几行，却决定 SSE 帧的形状
（`vllm/entrypoints/openai/chat_completion/serving.py:509-520`）：

```python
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

三个细节：异常也在流内以 `data:` 帧回（HTTP 200 已发出，改不了状态码）；
`exclude_none=not chunk.choices` 让"只有 usage 的尾帧"保留 `null` 字段而普通 chunk 不保留；
`[DONE]` 无条件发，即使前面已发过 error 帧。

### 8.1 `RequestOutputKind` 的三个消费者

| 模式 | 每条装什么 | 谁用 | 依据 |
|---|---|---|---|
| `CUMULATIVE`（默认） | 从开头到现在的**全量**文本与 token | 离线脚本或自建服务里直接调 `LLMEngine` 的调用方（写自己的协议层时也会用到） | `vllm/sampling_params.py:390` |
| `DELTA` | 只装**本轮新增** | OpenAI 流式（`stream=true`） | `vllm/entrypoints/openai/chat_completion/protocol.py:841-844` |
| `FINAL_ONLY` | 前面全丢，只在结束时发一条全量 | 离线 `LLM.generate`、OpenAI 非流式 | `vllm/entrypoints/common/offline.py:575-579` |

`FINAL_ONLY` 的实现就在 `make_request_output` 开头
（`vllm/v1/engine/output_processor.py:388-393`）：

```python
        finished = finish_reason is not None
        final_only = self.output_kind == RequestOutputKind.FINAL_ONLY

        if not finished and final_only:
            # Only the final output is required in FINAL_ONLY mode.
            return None
```

所以离线推理每步没有 `RequestOutput` 构造开销，只有 detokenizer 在跑（它必须跑，因为要判停串）。
这也解释了为什么非流式也能拿到 logprobs：它们一直在累积，最后一次性给出。

`DELTA` 的切片在 `_new_completion_output`（`vllm/v1/engine/output_processor.py:523-534`）：

```python
        text = self.detokenizer.get_next_output_text(finished, delta)
        if not delta:
            token_ids = self.detokenizer.output_token_ids

        # Prepare logprobs, based on delta mode
        logprobs = self.logprobs_processor.logprobs
        if delta and logprobs:
            num_new_tokens = len(token_ids)
            # Avoid [-0:], which returns the full accumulated history when a
            # delta contains no new token IDs. [:0] preserves the concrete
            # list or FlatLogprobs representation while returning no entries.
            logprobs = logprobs[-num_new_tokens:] if num_new_tokens else logprobs[:0]
```

那个 `[-0:]` 注释是个真实的坑：Python 里 `l[-0:]` 就是 `l[0:]`（全量），而作者要的是"空"；
空 delta（只为了发 `finish_reason`）必须走 `[:0]`。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/engine/output_processor.py` | 1075 行 | `OutputProcessor`、`RequestState`、`RequestOutputCollector` |
| `vllm/v1/engine/detokenizer.py` | 423 行 | `IncrementalDetokenizer` 三实现、`check_stop_strings` |
| `vllm/tokenizers/detokenizer_utils.py` | 277 行 | `detokenize_incrementally`、offset 语义 |
| `vllm/v1/engine/logprobs.py` | 361 行 | `LogprobsProcessor`、增量修正 |
| `vllm/outputs.py` | 488 行 | `RequestOutput`、`CompletionOutput`、`add()` |
| `vllm/v1/engine/__init__.py` | 425 行 | `EngineCoreOutput(s)`、`FinishReason` |
| `vllm/v1/core/sched/utils.py` | 140 行 | `check_stop`：token 层停止判定的唯一实现 |
| `vllm/v1/core/sched/scheduler.py` | 4118 行 | `update_from_output`、`_update_request_with_output` |
| `vllm/v1/engine/async_llm.py` | 1579 行 | `generate`、`output_handler`、`abort` |
| `vllm/entrypoints/openai/chat_completion/serving.py` | 1301 行 | SSE 帧与协议 chunk 的组装 |

## 常见误读

**"`EngineCoreOutputs` 每步覆盖所有在跑的请求。"**
不是。只有这一步产出了 token / pooling 输出 / 停止的请求才在里面
（`vllm/v1/core/sched/scheduler.py:2612-2614`）。纯 prefill 步的 `outputs` 可以是空列表。

**"`stop` 字符串和 `stop_token_ids` 在同一层判定。"**
不在。前者按 token id 在 engine core 判，后者按字符在前端判，晚一个进程往返，所以匹配
`stop` 时 engine core 通常还不知道，要靠 `reqs_to_abort` 补一刀。

**"`min_tokens` 只在 `check_stop` 里起作用。"**
不止。主闸门其实在采样器：`logit_bias` processor 在 `pos+1 < min_len` 时把
`all_stop_token_ids`（含 EOS）的 logit 打成 `-inf`（`vllm/v1/worker/gpu/sample/logit_bias.py:238-297`）；
`check_stop` 里那个 `return False`（`vllm/v1/core/sched/utils.py:126-127`）是第二道保险，
兜住不经过该 processor 的路径。详见第六节。

**"`RequestOutput.finished` 一定等于 `finish_reason is not None`。"**
流式输入是唯一例外：一个 `finish_reason` 只代表"这段输入算完了"，代码会把 `finished` 改回
`False`（`vllm/v1/engine/output_processor.py:886-887`）。

## 自测

### 1. `process_outputs` 里"按 request_id 找不到 `RequestState`"是 bug 还是正常？

<details>

正常，而且必须是正常路径。前端 abort 时会先从 `request_states` 删条目
（`vllm/v1/engine/output_processor.py:669`），而 engine core 里已排队/在跑的那一步仍会为这个
id 产出输出，所以 793-798 行直接 `continue`。写成断言的话，任何"流式输出途中客户端断开"都会
炸引擎。

</details>

### 2. 一个 token 单独 `decode` 出 `�`，vLLM 接下来做什么？

<details>

`detokenize_incrementally` 检测到 `new_text.endswith("�")`（或无新增字符），返回
`new_text=""` 且**返回旧的** `prefix_offset` / `read_offset`
（`vllm/tokenizers/detokenizer_utils.py:269-274`）。offset 不推进，下一轮窗口仍包含这几个字节
token，窗口随新 token 增长，直到拼出完整字符才吐。`new_tokens` 仍被追加进 `self.tokens`，所以
token 记账不受影响。

</details>

### 3. 请求同时满足 `max_tokens` 用尽和 `stop` 字符串匹配，`finish_reason` 是什么？

<details>

`"stop"`。engine core 判出 `LENGTH`，但 `process_outputs` 在停串命中后无条件覆写为
`FinishReason.STOP` 并把 `stop_reason` 设成字符串
（`vllm/v1/engine/output_processor.py:856-858`）。字符层优先于 token 层。

</details>

### 4. 为什么 `_trim_surplus_tokens` 必须在 `logprobs_processor.update_from_output` 之前？

<details>

因为它会裁掉 `engine_core_output.new_token_ids` 尾部 token 并同步裁 `new_logprobs` /
`new_sampling_mask`（`vllm/v1/engine/output_processor.py:924-943`），而它是 `LogprobsProcessor`
的**输入**。顺序反过来 logprobs 会多一行，`text` 与 `logprobs` 长度对不上。

</details>

### 5. `RequestOutputKind.FINAL_ONLY` 下 `process_outputs` 还会 detokenize 吗？

<details>

会。`make_request_output` 直接 `return None` 只挡住"造 `RequestOutput`"，前面的
`detokenizer.update()` 与 `logprobs_processor.update_from_output()` 照常执行——停串判定靠
文本，logprobs 要累积到最后一次性给出。

</details>

### 6. `cumulative_logprob` 依赖"采样 token 的 logprob 放第 0 列"，这个契约写在哪？

<details>

只写在 `_update_sample_logprobs` 的 `logprobs[:, 0]` 和注释 "Sampler puts the sampled logprob
in first"（`vllm/v1/engine/logprobs.py:91-94`）。它是**跨进程隐式契约**：engine core 侧 sampler
必须遵守，前端没有断言校验。读 [第 12 章](../12-model-runner/README.md) 时要记得回来对。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`：进程模型与"输出 → 前端"的总体分工。
- 源码内注释：`vllm/v1/engine/output_processor.py:782-790`（为什么只能有一个 batch 循环）、
  `vllm/tokenizers/detokenizer_utils.py:195-208`（offset 为什么必须存在）、
  `vllm/v1/engine/detokenizer.py:36-48`（种子窗口为什么是短尾巴）。
- 源码直接引用的 PR 主题：`#22014`（`min_tokens` 与停串）、`#47489` / `#49521` / `#51299`
  （`check_stop` 判定顺序）、`#17448` / `#21951`（`DecodeStream` 损坏后的恢复）。
- [第 4 章](../04-openai-server/README.md)（SSE 之外的部分）、
  [第 12 章](../12-model-runner/README.md)（logprobs 张量从哪来）。
