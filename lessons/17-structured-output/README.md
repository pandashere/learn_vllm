# 第 17 章：结构化输出与解析器族

前十六章讲"引擎怎么把 token 尽快吐出来"，本章讲相反方向的两件事：**进去的约束**与**出来的
解释**。前者让模型只能生成语法合法的 token，后者把文本拆成 `reasoning` / `content` /
`tool_calls` 三个字段。两者在代码里几乎不相邻，却在同一条请求路径的首尾各占一段。

结构化输出的难点是**约束必须逐步生效**：JSON 的合法性取决于已生成的前缀，所以每步都要知道
"此刻哪些 token 还能选"，而这个状态机住在 CPU 侧、GPU 只负责把结论变成一个 `-inf` 掩码。
解析器的难点是**流式**：SSE 要求每个 chunk 立刻可读，但 `<tool_call>` 可能被切成两半，
`</think>` 可能与后文挤在同一个 delta 里。

两者还有一个交叉点：`tool_choice="required"` 时，工具 schema 会被翻译成 JSON Schema 塞进结构
化输出（`ToolParser.adjust_request`），"生成合法的工具调用"于是变成"生成合法的 JSON"，解析器
的活儿减轻一半——这是本章最值得记住的设计。

不读它的代价很具体：JSON 里出现非法 token 时分不清是 grammar 没生效还是掩码施加得太晚；
`arguments` 被重复一段时不知道是增量拼装还是模板要求回显；`reasoning_content` 为空时不知道是
模型没思考还是 parser 没配。

分工：采样器与 logits 处理在 [第 12 章](../12-model-runner/README.md)，stop token 与增量反
分词在 [第 10 章](../10-output-processing/README.md)，chat template 的输入侧全流程在
[第 6 章](../06-input-processing/README.md)，多模态内容如何进模板在
[第 18 章](../18-lora-multimodal/README.md)。本章只讲"约束怎么变成掩码"与"文本怎么变成
字段"。源码锚点 `.vllm-src`，commit `607c592b`（2026-11-30，0.34.x 开发版）。

## 本课定位

### 你将学会

- 说出 `StructuredOutputOptions` 的 6 个取值，以及 `StructuredOutputKey` 为什么是
  `(option, spec_str)` 二元组。
- 比较 xgrammar / guidance / outlines 支持哪些约束类型，以及 `auto` 的选择顺序。
- 走通一条请求的完整链路：编译 grammar → 每步填 bitmask → 拷到 GPU → 覆盖 logits → 采样 →
  `accept_tokens` 推进状态机。
- 解释掩码为什么必须在 softmax 之前，以及 `-inf` 在 top-k / top-p / 拒收采样里如何传播。
- 说明投机解码下 `mask_stride` 为什么是 `k+1`，草稿违规为什么靠拒绝采样兜底。
- 说清 `vllm/parser/`、`vllm/tool_parsers/`、`vllm/reasoning/` 三套 parser 的分工与组合。
- 复述工具调用从 `<tool_call>{"name":…}` 到 `ToolCall` 的解析步骤，以及流式下半个标签怎么被
  "扣住不发"。
- 列出与结构化输出不兼容的组合（diffusion、beam search 的走法差异、`skip_tokenizer_init`）。

### 前置知识

- [第 6 章 输入处理](../06-input-processing/README.md)：`SamplingParams` 的位置、chat template
  在链路哪一步渲染。
- [第 10 章 输出处理](../10-output-processing/README.md)：增量反分词与 `DeltaMessage` 的时序。
- [第 12 章 GPU ModelRunner](../12-model-runner/README.md)：`sample()` 里 logits 从哪来。
- 正则与上下文无关文法（CFG）的基本概念；JSON Schema 的 `type`/`properties` 够用。

### 本章不深入

xgrammar / llguidance / outlines 的内部算法（只讲接入契约）；生成质量评测；[第 4
章](../04-openai-server/README.md) 的协议字段映射；多模态占位符展开 →
[第 18 章](../18-lora-multimodal/README.md)；投机解码算法 →
[第 16 章](../16-speculative-decoding/README.md)。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 结构化输出 | structured output | 用文法约束每一步可选 token | `vllm/config/structured_outputs.py:14` |
| 比特掩码 | bitmask | 每行按词表逐位标记"允许/禁止"的 int32 张量 | `vllm/v1/structured_output/utils.py:45-57` |
| 文法 | grammar | 约束的编译产物，带可推进、可回滚的状态机 | `vllm/v1/structured_output/backend_types.py:31` |
| 后端 | backend | 把 spec 编译成文法的库适配层 | `vllm/v1/structured_output/__init__.py:129-160` |
| 约束类型 | `StructuredOutputOptions` | JSON / JSON_OBJECT / REGEX / GRAMMAR / CHOICE / STRUCTURAL_TAG | `backend_types.py:19-25` |
| 推理内容 | reasoning | `<think>…</think>` 之间的思考文本 | `vllm/reasoning/abs_reasoning_parsers.py:27` |
| 增量消息 | `DeltaMessage` | 一个流式 chunk 的 `reasoning`/`content`/`tool_calls` | `vllm/parser/abstract_parser.py:68` |
| 部分标签 | partial tag | 被 chunk 边界切开的 `<tool_call>` 前缀 | `vllm/tool_parsers/utils.py:107-117` |

## 一、模块总览：它在系统里的位置

本章覆盖两条互不相邻的链路：

```text
【约束 · 进去】
  response_format / structured_outputs / tool_choice
    → SamplingParams.structured_outputs
    → StructuredOutputRequest（请求级状态）        vllm/v1/structured_output/request.py
    → StructuredOutputManager.grammar_init()      编译，丢进 ThreadPool
    → 每步 Scheduler.get_grammar_bitmask()        CPU 填掩码（与 forward 重叠）
    → StructuredOutputsWorker.apply_grammar_bitmask()  GPU kernel 写 -inf
    → Sampler / RejectionSampler                  采样
    → StructuredOutputManager.accept_tokens()     推进状态机

【解释 · 出来】
  生成文本 + token ids
    → Parser（= ReasoningParser + ToolParser 的组合）  vllm/parser/
    → DeltaMessage{reasoning, content, tool_calls}     流式
    → (reasoning, content, tool_calls)                 非流式
```

两条链路共享的只有一件事：**token 边界**。约束按 token 施加（掩码是词表宽度），解析也按
token 判断（用 id 判 `<think>` 是否结束），因为 token 是唯一不会在流式里被切碎的原子单位。

### 1.1 各子包的职责边界

- `vllm/v1/structured_output/`：编译 spec、每步产掩码、推进/回滚状态机。它**不**决定掩码怎么
  变成采样结果——那是 sampler 的事。
- `vllm/parser/`：统一 `Parser` 接口与组合逻辑（含 `ParserEngine`、response template、
  harmony 等统一解析器），是下面两套之上的门面。
- `vllm/tool_parsers/`（60 多类）/ `vllm/reasoning/`（44 个）：前者一个类对应一种工具调用
  文本布局，后者多数只给出 `start_token` / `end_token` 两个字符串。
- `vllm/renderers/`：输入侧 chat template 渲染，决定 prompt 长什么样，也决定解析器按哪种
  布局切分输出。

## 二、关键数据结构

### 2.1 约束类型与键

`vllm/v1/structured_output/backend_types.py:19-28`

```python
class StructuredOutputOptions(enum.Enum):
    JSON = enum.auto()
    JSON_OBJECT = enum.auto()
    REGEX = enum.auto()
    GRAMMAR = enum.auto()
    CHOICE = enum.auto()
    STRUCTURAL_TAG = enum.auto()

StructuredOutputKey = tuple[StructuredOutputOptions, str]
```

键的第二项永远是**字符串**：JSON Schema 被序列化成字符串，正则、Lark/EBNF 文法、选项列表也
都是字符串。好处是键能直接当缓存键与跨进程载荷；代价是 `CHOICE` 与 `JSON` 要先 parse 回结构
体，代码里因此反复出现 `json.loads(grammar_spec)`。

从用户写法到键的映射在 `get_structured_output_key()`（`request.py:77-97`），顺序即优先级：
`json` > `json_object` > `regex` > `choice` > `grammar` > `structural_tag`，末尾的
`raise ValueError` 是不可达兜底。`json_object` 的 spec 是空串——它不需要参数，后端里硬编码
`'{"type": "object"}'`。

六个取值里最陌生的是 `STRUCTURAL_TAG`：它用"带标记的块"描述"某段文本服从某文法"，
xgrammar 有专用编译器（`backend_xgrammar.py:162-190`）。最小形状是
`{"structures": [{"begin": "<tool_call>", "schema": {...}, "end": "</tool_call>"}]}`——一段
以 begin/end 包起来的文本必须满足中间那个 JSON Schema。工具调用的引导式生成就用它（§4.7）。

### 2.2 文法契约：`StructuredOutputGrammar`

三种后端实现同一个 ABC。读懂它就等于读懂了整个子系统：

`vllm/v1/structured_output/backend_types.py:31-52`

```python
class StructuredOutputGrammar(ABC):
    """Request-level backend for structured output requests."""

    @abstractmethod
    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        """Determines whether the provided tokens are accepted for the
        given request.

        A false result must leave the grammar state unchanged.
        …
        """

    @abstractmethod
    def validate_tokens(self, tokens: list[int]) -> list[int]:
        """Validates the provided tokens against the grammar.
        Will not advance the FSM.
        …
        """
```

（同文件 64-95 行还有 `rollback` / `fill_bitmask` / `is_terminated` / `reset` 四个抽象方法。）
`accept_tokens` 与 `rollback` 服务于"生成完这一步之后"（推与退）；`validate_tokens` 是**只看
不推**的版本（返回前缀，投机解码用它算草稿里 grammar 能接受的最长前缀）；
`fill_bitmask(bitmask, batch_index)` 是唯一接触张量的方法。`accept_tokens` 的 docstring 写明
"返回 False 必须不改变状态"，这条不变量让调用方可以放心"试着推、失败就当没推"。

### 2.3 配置：`StructuredOutputsConfig`

`vllm/config/structured_outputs.py:10-26`

```python
StructuredOutputsBackend = Literal["auto", "xgrammar", "guidance", "outlines"]

@config
class StructuredOutputsConfig:
    """Dataclass which contains structured outputs config for the engine."""

    backend: StructuredOutputsBackend = "auto"
    """Which engine will be used for structured outputs (e.g. JSON schema,
    regex, etc) by default. With "auto", we will make opinionated choices
    based on request contents and what the backend libraries currently support,
    so the behavior is subject to change in each release."""
    disable_any_whitespace: bool = False
    """If `True`, json output will always be compact without any whitespace.
    If `False`, the model may generate whitespace between JSON fields,
    which is still valid JSON. This is only supported for xgrammar
    and guidance backends."""
```

其余字段是 `disable_additional_properties`（仅 guidance）、`reasoning_parser`、
`reasoning_parser_plugin`、`enable_in_reasoning`；后三个与"推理什么时候结束"有关（§4.4）。
注意它们**不受上面那个 validator 约束**：parser 名字写错要到真正取 parser 时才抛
`KeyError`（`ReasoningParserManager.get_reasoning_parser`），`enable_in_reasoning` 配错则表现
为"推理段也被文法约束、输出卡死"这种运行期行为变化，而不是启动失败。

校验在文件末尾，两条规则都是"字段只在特定后端有意义，配错就启动失败"：

`vllm/config/structured_outputs.py:49-61`

```python
    @model_validator(mode="after")
    def _validate_structured_output_config(self) -> Self:
        if self.disable_any_whitespace and self.backend not in ("xgrammar", "guidance"):
            raise ValueError(
                "disable_any_whitespace is only supported for "
                "xgrammar and guidance backends."
            )
        if self.disable_additional_properties and self.backend != "guidance":
            raise ValueError(
                "disable_additional_properties is only supported "
                "for the guidance backend."
            )
        return self
```

注意 `backend="auto"` 也不在白名单里，所以 `--structured-outputs-backend auto
--disable-any-whitespace` 是非法组合——要开这个开关必须显式选后端。

### 2.4 请求级状态：`StructuredOutputRequest`

定义在 `vllm/v1/structured_output/request.py:20-34`，三个字段之外还有 `params` 与
`reasoning_parser_kwargs`。`_grammar` 的类型是这个子系统最重要的时序特征：它可以是 `Future`、已完成的文法、或一个异常。
两个 property（`is_grammar_ready` / `grammar`）负责"就绪检查 + 异常上抛"。

| 字段 | 谁写 | 谁读 | 不变量 |
|---|---|---|---|
| `_grammar` | `grammar_init()` 写 Future；首次访问落成文法或异常 | `grammar_bitmask()`、`accept_tokens()` | 落定后不再变 |
| `reasoning_ended` | `accept_tokens()` | `_get_constraint_bounds()` | `None`=未判，`True`=已进正文 |
| `reasoner` | `_get_reasoner()`（惰性） | `_get_constraint_bounds()` | 请求私有，不跨请求共享 |
| `masked_reasoning_end_ids` | `_masked_reasoning_ends()` | `_fill_bitmasks()` | 首次算完即固定 |

## 三、主流程逐步拆解

### 3.1 编译：`grammar_init()`

`vllm/v1/structured_output/__init__.py:163-183`

```python
    def grammar_init(self, request: "Request") -> None:
        if request.structured_output_request is None:
            return

        sampling_params = request.sampling_params
        …
        request_backend = structured_outputs._backend
        assert request_backend is not None
        backend = self._get_backend(request_backend)

        grammar: Future[StructuredOutputGrammar] | StructuredOutputGrammar
        if self._use_async_grammar_compilation:
            grammar = self.executor.submit(self._create_grammar, request, backend)
        else:
            try:
                grammar = self._create_grammar(request, backend)
            except Exception as e:
                grammar = Future()
                grammar.set_exception(e)
        request.structured_output_request.grammar = grammar
```

两个要点。先说 `external_launcher`：它是"**外部进程自己起 GPU worker、vLLM 只提供调度与
权重**"的部署模式（RL 训练侧、第三方编排常用），这时每个 TP rank 各有一个调度器实例；普通
`vllm serve` / `LLM()` 不走这条路，不受下面这条限制影响。

**编译是异步的**：`self.executor` 是 `ThreadPoolExecutor`，worker 数压到
`(cpu_count + 1) // 2`，因为编译是 CPU-bound（`__init__.py:88-95`）；而同步路径也把异常塞进
已失败的 Future，于是"失败"与"未完成"共用同一条等待路径。**`external_launcher` 模式禁用异步
编译**（`__init__.py:63-72`）：那里每个 TP rank 有自己的调度器，异步编译会让各 rank 的
`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR → WAITING` 转换时刻不同，破坏确定性。

### 3.2 每步：`get_grammar_bitmask()`

`EngineCore.step()` 的顺序值得单独看：

`vllm/v1/engine/core.py:720-728`

```python
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        if scheduler_output.total_num_scheduled_tokens > 0:
            self.num_executed_steps += 1
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
        with self.log_error_detail(scheduler_output):
            model_output = self._wait_for_output(future)
            if model_output is None:
                model_output = self.model_executor.sample_tokens(grammar_output)
```

`execute_model` 是**非阻塞**的，`get_grammar_bitmask` 紧接着在 CPU 上跑——填掩码的几十微秒
与 GPU 前向**重叠**。这是本子系统唯一的一处性能设计。

`Scheduler.get_grammar_bitmask()` 只挑该给谁填掩码：

`vllm/v1/core/sched/scheduler.py:2368-2390`

```python
    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)
```

两个过滤条件：`use_structured_output`（有约束）、`not is_prefill_chunk`（预填充块不采样）。
`GrammarOutput` 就是 `(ids, ndarray)` 两元组（`output.py:361-366`），行序与 `ids` 一一对应
——这是 CPU 与 GPU 之间的**第一个契约**（第二个是 stride，见 §4.3）。

填掩码之前先认识代码里反复出现的两个下标。`_get_constraint_bounds()` 返回一个
`ConstraintBounds(grammar_start, constraint_start)`：

| 名字 | 含义 | 谁用它 |
|---|---|---|
| `grammar_start` | 从本步第几个 token 起，才把它**喂给状态机** | 决定 `accept_tokens` 何时开始 |
| `constraint_start` | 从本步第几个 token 起，才**施加掩码** | 决定这一行填"真掩码"还是"全允许" |

两者大多是同一个数（推理已经结束、正文全长受约束）；`constraint_start = grammar_start + 1`
只出现在 `implicit` 场景：**那个 token 既是推理结束符、又是正文的第一个 token**（例如工具调用
的起始符）。它本身由 grammar 之前的规则自由生成，不能喂给状态机，但从它开始就要约束——于是
`grammar_start` 停在它身上，`constraint_start` 往后挪一位。定义在
`vllm/v1/structured_output/__init__.py:41-45`（`ConstraintBounds`）与同文件 `:265-326`
（`_get_constraint_bounds`）；§4.4 讲这条"门"的设计动机。

填掩码的是 `StructuredOutputManager.grammar_bitmask()`，按请求串行处理，每请求占
`mask_stride = k + 1` 行（非投机时 1 行）：

`vllm/v1/structured_output/__init__.py:450-473`

```python
                state_advancements = 0
                padding_or_grammar_invalid = False
                for i, token in enumerate(tokens_to_mask):
                    if padding_or_grammar_invalid:
                        self._fill_bitmasks(((grammar, base_index + i, False, ()),))
                        continue

                    apply_bitmask = i >= constraint_start
                    row_masked = masked_ids if i < constraint_start else ()
                    self._fill_bitmasks(
                        ((grammar, base_index + i, apply_bitmask, row_masked),)
                    )
                    if token == -1:
                        padding_or_grammar_invalid = True
                    elif i >= grammar_start:
                        if not grammar.is_terminated() and grammar.accept_tokens(
                            req_id, [token]
                        ):
                            state_advancements += 1
                        else:
                            padding_or_grammar_invalid = True

                if state_advancements > 0:
                    grammar.rollback(state_advancements)
```

这是本章最需要逐句读的代码。它为第 i+1 个位置填掩码时，**先把第 i 个位置的 token 推进状态
机**——采样之前就必须知道"如果接受了这个草稿，下一步允许什么"。于是它必须"推 K 次再整体退
K 次"，这正是末尾 `rollback(state_advancements)` 的作用。

**把"每步 advance 一次"串成一条链**，用 JSON 约束下的一次 decode 举例（k=0，即一行掩码）：

```text
 步开始：grammar 处在状态 S（已吃进 '{"a":' 之前的那些 token）
 ① 填掩码：fill_bitmask 行 = f(S)          → 允许的下一批 token（比如 {1, 3, 5…}）
 ② GPU 采样：得到 token t（必在上面那批里）
 ③ 回写时 accept_tokens(t)：
      grammar.accept_tokens(req, [t])      → 状态 S 变成 S'
      （若 t 让状态机走到接受态 → is_terminated() 为真，后续行填"全允许"，
        靠 stop token 结束；若返回 False → 该请求 FINISHED_ERROR，§3.4）
 下一步 ① 用的就是 S'，不是 S
```

关键是 **①用 S、③产生 S'**，而①里那 K 次"推了又退"只是为了让同一请求的第 2..k+1 行能预演
未来——它们不改变跨步状态。于是每步对状态机的净操作恰好一次 `accept_tokens`（k=0 时），
或一次"推进 m 个已接受 token"（k>0 时，见 §4.3）。**读代码时把"预演"和"真推进"分开**，
是理解这个子系统的分水岭。

### 3.3 施加：`apply_grammar_bitmask()` 到 logits

掩码在 CPU 上是 `int32` 位图，到 GPU 上由 `_apply_grammar_bitmask_kernel` 展开成 `-inf`
（`vllm/v1/worker/gpu/structured_outputs.py:93-130`）。它一个 program 负责一个（请求, 位置）
组合的一整行、按 8192 个 token 一块扫，命中位置执行
`tl.store(logits_ptr + …, -float("inf"), mask=…)`。注意 `bitmask` 的含义被取反了一次：
`((packed >> bits) & 1) == 0` 表示**位为 0 才写 `-inf`**。这与 xgrammar 的位图约定一致——
`allocate_token_bitmask()` 把整块初始化成 `-1`（全 1 位 = 全允许）。

一个词表 8、只允许 token {1, 3} 的行是这样的：

```text
bit:      7  6  5  4  3  2  1  0        ← bit i ↔ 词表 id i
allowed:  0  0  0  0  1  0  1  0
int32  :  0b0000_0000_0000_0000_0000_0000_0000_1010 = 10

作用到一行 logits（[0]..[7]）：
  logits[0] = -inf   （bit0=0 → 禁）
  logits[1] 保持原值  （bit1=1 → 允许）
  logits[2] = -inf
  logits[3] 保持原值
  logits[4..7] = -inf
```

调用点在 `sample()` 里，位于 logits 产出之后、采样之前：

`vllm/v1/worker/gpu/model_runner.py:1773-1781`

```python
        # A diffusion prefill has no logit rows even when a bitmask row
        # arrived for it.
        if grammar_output is not None and logits.shape[0] > 0:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )
```

"调度顺序"与"logits 行序"不是一回事，所以 `apply_grammar_bitmask()` 内部先用
`(req_id → batch 行号) × mask_stride + position` 建映射（同文件 49-63 行）再交给 kernel。

### 3.4 推进：`accept_tokens()`

采样结果回到调度器后，`update_from_output()` 调一次 `accept_tokens()` 把状态机往前推：

`vllm/v1/structured_output/__init__.py:485-505`

```python
    def accept_tokens(self, request: "Request", new_token_ids: list[int]) -> bool:
        """Advance grammar with accepted tokens. Returns False on rejection."""
        if not request.use_structured_output or not new_token_ids:
            return True
        …
        grammar_start, _ = self._get_constraint_bounds(
            request, new_token_ids, spec_tokens_committed=True
        )
        # Early return only when no reasoning-end token is present.
        # Otherwise, latch structured_req.reasoning_ended.
        if grammar_start > len(new_token_ids):
            return True
        structured_req.reasoning_ended = True
        return grammar.accept_tokens(request.request_id, new_token_ids[grammar_start:])
```

调用方在 `vllm/v1/core/sched/scheduler.py:2598-2607`：返回 False 就打
`logger.error("Unexpected: grammar rejected tokens …")`，并把请求置为 `FINISHED_ERROR`、
`resumable = False`。**这条路径按设计不该发生**——掩码已经把非法 token 压成 0；出现即意味着
后端与掩码不一致（库 bug 或状态漂移），所以按不可恢复处理。

### 3.5 流程图：请求 → 编译 → 每步掩码 → 采样

```text
 ①  请求进入：SamplingParams.structured_outputs = {json | regex | choice | grammar | …}
 ②  StructuredOutputRequest.from_sampling_params()      request.py:35-44
      无约束 → None，整条链路跳过
 ③  StructuredOutputManager.grammar_init()              __init__.py:163-183
      ThreadPoolExecutor → backend.compile_grammar()
      结果写进 structured_output_request._grammar（Future）
 ④  scheduler.schedule()
      结构化请求的 grammar 未就绪 → 本步不调度该请求
 ⑤  execute_model()（GPU，非阻塞）
 ⑥  get_grammar_bitmask()（CPU，与 ⑤ 重叠）            __init__.py:450-473
      每请求 mask_stride = k+1 行；对每行 i：
        ├─ tokens_to_mask[i] 是 -1 或已被拒 → 填全允许，停止推进
        └─ 否则 accept_tokens([token]) 推进一格
      填完 rollback(K) 回到起点 → NDArray[int32]
 ⑦  sample_tokens(grammar_output)：位=0 的位置写 -inf → Sampler / RejectionSampler
 ⑧  update_from_output() → accept_tokens(new_token_ids) 正式推进；False → 请求报错
```

### 3.6 解析侧：`parse` 与 `parse_delta`

非流式只有一次调用：`parser.parse(output.text, request,
enable_auto_tools=…, model_output_token_ids=token_ids)`，返回
`(reasoning, content, tool_calls)` 三元组
（`vllm/entrypoints/openai/chat_completion/serving.py:1043-1049`）。每个 choice 一个 parser
实例，因为 parser 有状态。流式每个 chunk 调一次 `parse_delta()`（`stream_processor.py:70-84`），除 `delta_text` /
`delta_token_ids` 还有 `prompt_token_ids`（有些 parser 要看 prompt 是否已闭合推理）与
`finished`（让它冲刷被扣住的文本）。

## 四、实现细节与设计取舍

### 4.1 三种后端的分工

`_get_backend()` 按名字懒加载并缓存实例（`__init__.py:129-160`）。三家都实现
`compile_grammar()`，能力边界不同：

| 约束类型 | xgrammar | guidance | outlines |
|---|---|---|---|
| `JSON`（schema） | ✅ `compile_json_schema` | ✅ 转 llguidance 文法 | ✅ 转正则 |
| `JSON_OBJECT` | ✅ 硬编码 `{"type": "object"}` | ✅ | ❌ 抛错 |
| `REGEX` | ✅ 带超时 | ✅ | ✅ |
| `GRAMMAR`（Lark/EBNF） | ✅ 按语法风格选 compiler | ✅ | ❌ 抛错 |
| `CHOICE` | ✅ 转 EBNF | ✅ | ✅ 转 `(a|b)` |
| `STRUCTURAL_TAG` | ✅ 专用 compiler | ✅ | ❌ 抛错 |

xgrammar 能力最全，也是 `auto` 的首选。它的 `compile_grammar()` 是一个按
`request_type` 分派的 if 链（`backend_xgrammar.py:134-190`）：`JSON` 走
`compile_json_schema`，`JSON_OBJECT` 复用同一条路但 schema 硬编码成
`'{"type": "object"}'`，`GRAMMAR` 按 `grammar_is_likely_lark()` 选 Lark 还是 EBNF 编译器，
`REGEX` 包了一层 `compile_regex_with_timeout()` 防回溯爆炸。`disable_any_whitespace` 的实现
值得一提：不能只设 `any_whitespace=False`，还要显式给出"哪些分隔符后不许插空格"
（`separators=(",", ":")`）——注释在 128-133 行说明这是 xgrammar API 的要求。

outlines 的路径完全不同：一切压成正则再编译成"索引"，所以正则表达不了的递归结构（文法、结构
标签）都不支持；`_compile_index()` 还带进程级缓存（`backend_outlines.py:63-86`）。

`auto` 的判定链是"**先按能力表试，抛异常才回退**"（`vllm/sampling_params.py:1400-1435`）：
先调 `validate_xgrammar_grammar()`——它既检查 `request_type` 是否被支持，也检查 schema 是否
用到 xgrammar 不支持的特性（如某些 `pattern` + 长度约束组合）；抛 `VLLMValidationError` 就
再看 schema 是否含 guidance 不支持的特性，是则退 outlines，否则退 guidance。所以"失败"指的是
**校验期拒绝**，不是编译期崩溃。

tokenizer 之所以能影响结果：guidance 只接受 fast tokenizer（以及 Tekken 系的 Mistral），
非 Tekken Mistral 直接被标成 `skip_guidance`；而 llguidance 从 mistral-common 取词表、不允许
正则匹配特殊 token。**同一份 schema 在不同 tokenizer 下可能落到不同后端**，要可复现就必须显式
指定 `backend`。

### 4.2 为什么掩码必须在 softmax 之前

`apply_grammar_bitmask` 写的是 `-inf`，紧随其后的 `Sampler` 才做 temperature / top-k /
top-p 与 gumbel 采样（`vllm/v1/worker/gpu/sample/sampler.py:275-337`）。顺序不能颠倒：

1. **`-inf` 经过 softmax 是 0**：禁止在概率空间里是精确的 0，不是"很小"。
2. **top-k / top-p 要在排序里生效**：`apply_top_k_top_p()` 直接在 logits 上截
   （`vllm/v1/sample/ops/topk_topp_sampler.py:198-215`），softmax 在采样时才做。若改成"先概率、
   后掩码"，被禁 token 已经占掉了核内质量，归一化后其余 token 的相对比例就被改写了。
3. **拒收采样读 logits**：被掩码位置 `target_logprob = -inf` → 必然拒绝，于是"结构化输出 +
   投机"不需要额外机制（§4.3）。

反过来说，若某后端试图在采样之后修结果（"采到非法 token 就重采"），它会破坏 gumbel/top-p
的分布语义：重采等价于改变了 `p`，而 `p` 是与投机验证共享的同一个量。

### 4.3 投机解码下的掩码

`mask_stride` 一句话说完：**每请求要为"k 个草稿位 + 1 个 bonus 位"各准备一行**。代码是
`mask_stride = max_num_spec_tokens + (0 if is_diffusion else 1)`，位图按
`max_batch_size * (1 + max_num_spec_tokens)` 行一次性分配（`__init__.py:363-377`）。diffusion
少一行是因为它不采 bonus。这个 stride 在 worker 侧也有一份
（`StructuredOutputsWorker.__init__` 的 `mask_stride` 参数），两边必须一致——这是 CPU 与 GPU 之间的
第二个契约。

草稿违规靠"**不提前过滤，拒绝采样兜底**"：`trim_spec_tokens()` 只在 grammar 已终止或草稿整体
无法验证时截断，其余保留 slot，让验证阶段用 `-inf` 拒掉。理由见第 16 章 §4.1：只要
`target_logprob = -inf` 接受概率就是 0，等价性不受影响；提前改草稿反而要额外保证"改后的分布
仍是 p"。

### 4.4 推理与约束之间的"门"

两个下标已在 §3.2 定义过（`grammar_start` / `constraint_start`），这里只讲这条"门"为什么
存在、以及那个差 1 的分支怎么来：结构化输出默认**只在推理结束后施加**——思维链是自由文本，
用 JSON 文法约束它会直接卡死。所以"谁算推理结束"由 `reasoning_parser` 决定，
`_get_constraint_bounds()` 在生成流里找结束位置：

`vllm/v1/structured_output/__init__.py:309-314`

```python
            constraint_start = end.offset + 1
            if end.implicit:
                return ConstraintBounds(end.offset, constraint_start)
            return ConstraintBounds(constraint_start, constraint_start)
```

`end.implicit` 为真就是那个差 1 的场景：这个 token 本身就是正文的第一个 token，所以"喂给
状态机的起点"要退回它自己（`end.offset`），而"施加掩码的起点"留在它之后。

还有一个更细的补丁：`_masked_reasoning_ends()` 把"grammar 不接受为正文首 token 的推理结束
符"在推理期间**一直屏蔽**（`__init__.py:236-247`），否则模型采到它就会产出非法输出。想连
推理也约束就设 `enable_in_reasoning=True`，此时 `_get_constraint_bounds()` 直接返回
`(0, 0)`。

### 4.5 兼容性限制

**前缀缓存**：源码里没有针对结构化输出的特判。原因是 grammar 状态是请求级的、只被"生成的
token"推进；前缀缓存改变的是 prompt 部分的 `num_computed_tokens`，从不进入 grammar。这条结论
来自读代码后的推理（两个子系统间无交叉引用），不是文档承诺。

**beam search**：不在引擎内走 `StructuredOutputManager`，而在前端重做一遍。beam 搜索是多轮
`SamplingParams(max_tokens=1)` 循环，每个 beam 有自己的 grammar：

`vllm/entrypoints/generate/beam_search/offline.py:466-486`

```python
        for beam in beams:
            # Fresh grammar per beam, replaying generated tokens.
            # Backends don't support cloning grammar state, so
            # replay is needed to reconstruct the FSM position.
            grammar = backend.compile_grammar(request_type, grammar_spec)
            …
            generated_tokens = beam.tokens[prompt_len:]

            if generated_tokens:
                grammar.accept_tokens("beam", generated_tokens)

            if grammar.is_terminated():
                result.append(None)
                continue

            grammar.fill_bitmask(bitmask, 0)
            allowed_ids = _bitmask_to_token_ids(bitmask[0], vocab_size)
```

注释点出了关键约束：**后端不支持克隆 grammar 状态**，所以每个 beam 都要重编译 + 重放已生成
token：设 beam 数 b、已生成长度 L，每步代价 O(b·L)（这里不用 k，避开与草稿数冲突）。随后位图
转成 `allowed_token_ids` 传给引擎；允许集大到超过引擎上限（还在自由字符串里）时退化为
`None`，改由 `_beam_search_step` 在 logprobs 上过滤。

**diffusion 模型**：直接拒绝（`vllm/sampling_params.py:1240-1250` 抛
`VLLMValidationError("Structured outputs are not yet supported for diffusion language
models…")`），因为 diffusion 并行去噪一整块 token，而 grammar 的状态机（JSON 这类嵌套结构
需要栈，本质是下推自动机，代码里统称 FSM）要求从左到右一次推进一个 token。

**`skip_tokenizer_init`**：拒绝，因为编译需要词表（`sampling_params.py:1252-1255`）。

### 4.6 解析器类型 × 触发条件 × 产出字段

| 解析器 | 触发条件 | 输入 | 产出字段 |
|---|---|---|---|
| `ReasoningParser` | `--reasoning-parser <name>` | 文本 + token ids | `DeltaMessage.reasoning` |
| `ToolParser` | `--enable-auto-tool-choice` + `--tool-call-parser <name>` | 文本 | `tool_calls[]` |
| 统一 `Parser`（`DelegatingParser`） | 上面两个同时给 | 文本 + token ids | 三项齐出 |

（表里只有解析侧；约束侧不产出任何字段——grammar 掩码改的是 logits 分布，见 §3.3，不在这张
表里。两张表放在一起对比正是为了记住它们不相邻。）

组合逻辑在 `ParserManager._compose_parser()`（`vllm/parser/parser_manager.py:152-227`）：先各
自取类，再按"是否 harmony / 是否 response-template 专用 / 是否某专用统一解析器"逐层特判，
最后落到通用 `DelegatingParser` 子类。**统一解析器优先于组合**，因为有些模型的推理标记与工具
标记交织在同一个语法块里（例如 harmony 的 channel 头），分开解析会互相抢字符。

### 4.7 工具调用：文本 → `tool_calls`

以 Hermes 格式（`<tool_call>{"name":…,"arguments":{…}}</tool_call>`）为例。解析器类的全部
"格式知识"就是两个标签 + 一个正则（`hermes_tool_parser.py:34-41`）：`<tool_call>` /
`</tool_call>`，以及 `<tool_call>(.*?)</tool_call>|<tool_call>(.*)`——第二个分支为流式准备，
末尾未闭合的调用也能被逮到。非流式提取是"findall → json.loads → 造 `ToolCall`"三步：

`vllm/tool_parsers/hermes_tool_parser.py:87-107`

```python
                function_call_tuples = self.tool_call_regex.findall(model_output)

                # load the JSON, and then use it to build the Function and
                # Tool Call
                raw_function_calls = [
                    json.loads(match[0] if match[0] else match[1])
                    for match in function_call_tuples
                ]
                tool_calls = [
                    ToolCall(
                        type="function",
                        function=FunctionCall(
                            name=function_call["name"],
                            # function call args are JSON but as a string
                            arguments=json.dumps(
                                function_call["arguments"], ensure_ascii=False
                            ),
                        ),
                    )
                    for function_call in raw_function_calls
                ]
```

`arguments` 从 dict 又被打回字符串——OpenAI 协议里它就是 JSON 字符串。这步"解析再序列化"
保证参数顺序与 `ensure_ascii` 一致，并让非法 JSON 在解析阶段就抛异常（被 116-120 行的
`except` 兜成"当普通文本返回"）。

流式的核心难点是**半个标签**。`partial_tag_overlap(text, tag)` 算"文本末尾是标签前缀的最长
长度"（`vllm/tool_parsers/utils.py:107-117`）：从 `len(tag)-1` 往下试
`text.endswith(tag[:k])`，返回第一个命中的 k，全不匹配返回 0。举例，文本以 `"<tool_"` 结尾时
对 `"<tool_call>"` 返回 6。`_extract_content()` 用它把"可能是标签开头"的尾巴扣住不发（`hermes_tool_parser.py:132-152`），
等下一个 chunk 补齐再判。这就是流式正文偶尔"卡一下"的原因——不是引擎慢，是解析器在等一个
可能成形的标签。

其他模型族的差异只在标签形状：Qwen 用带参数的固定格式，DeepSeek 用带 json 围栏的块。所以
`vllm/tool_parsers/` 下 60 多个类里多数只是重新声明几个正则/分隔符；真正复杂的是
engine-based 那批（`*_engine_tool_parser.py`），它们把格式描述成 `ParserEngineConfig` 交给
通用引擎跑。

### 4.8 推理内容：`<think>` 怎么被拆掉

多数推理解析器只声明两个字符串（`deepseek_r1_reasoning_parser.py:17-25`）：

```python
    @property
    def start_token(self) -> str:
        """The token that starts reasoning content."""
        return "<think>"

    @property
    def end_token(self) -> str:
        """The token that ends reasoning content."""
        return "</think>"
```

基类在构造时把两个字符串查成 token id（`basic_parsers.py:62-70`，查不到直接抛
`RuntimeError`），之后所有判断走 id 而不走字符串：`is_reasoning_end()` 用
`rfind_tokens(input_ids, (start_id, end_id))` 找最后一个标记再看它是不是结束符；
`is_reasoning_end_streaming()` 只问 `end_token_id in delta_ids`
（同文件 72-80 行）。流式切分的四种情形在 `extract_reasoning_streaming()` 里判完（同文件 89-144 行）：start 在
previous / delta、end 在 previous / delta 的四种组合，分别返回"纯 reasoning""纯 content"
"两者都有"或 `None`。半个标签的应对方式是**不看文本只看 token id**：只要 `</think>` 整颗
落在 delta 里就能判——[第 10 章](../10-output-processing/README.md) 的增量反分词保证的是
"一颗 token 的字节不被切开"，所以**一颗 token 的标签**永远完整到达。代价在另一半：若某模型的
`</think>` 被切成多颗普通 token（少见但存在），`end_token_id` 根本匹配不到，解析器退化成
"全部当 reasoning"、`content` 永远为空——排查"`reasoning_content` 有值但 `content` 为空"时
这是第一嫌疑。

### 4.9 chat template：输入侧的最后一环

解析器按"模型输出的布局"切分，而布局由 chat template 决定，两者必须成对——这是本节唯一的
结论。模板解析的四级优先级（请求级 `chat_template` → vLLM 内置覆盖模板 → AutoProcessor 模板
→ AutoTokenizer 模板 → 内置兜底）在 `vllm/renderers/hf.py:324-388` 的
`resolve_chat_template()` 里；真正的渲染是 `tokenizer.apply_chat_template(...)`，外面套一层
`safe_apply_chat_template()`（`hf.py:900-959`），把模板内部抛的异常（如非法
`reasoning_effort`）转成 400 而不是 500。工具通过 `tools=` 进模板；多模态内容走
`parse_chat_messages()` 拆成"文本 + 占位符 + `mm_data`"（`hf.py:1245-1251`）。模板全流程见
[第 6 章](../06-input-processing/README.md)，多模态见 [第 18 章](../18-lora-multimodal/README.md)。

## 五、边界、并发与错误路径

### 5.1 并发

- **两个线程池**：`executor`（编译，`(cpu+1)//2` 个 worker）与 `executor_for_fillmask`（最多
  8 个，只在"结构化请求数 > 128 且 k=0"时启用，`__init__.py:73-86`）。两个都是经验阈值，代码没写推导（下
  面两句是我的解释）：128 以下串行填一行只花几十微秒，起线程反而亏；k>0 时行数放大到 k+1
  且必须按序推进，并行会把"推了再退"的顺序打乱，所以直接关掉。8 是 `min(cpu//2, 8)` 的上限，
  防止填掩码把 CPU 占满、拖慢同一进程里的调度与反分词。
- **grammar 对象不加锁**：只被调度器线程访问，worker 只拿 `NDArray`。
- **编译与请求生命周期分离**：请求 abort 时对应 Future 可能还在跑、结果没人取（编译无副作用）。

### 5.2 错误路径

- **编译失败**：异常存进 `_grammar`，首次访问 `grammar` property 时重抛（`request.py:46-64`），
  最终只让该请求单独失败。**隔离边界**：grammar 对象是请求私有的（每次 `compile_grammar()`
  新建），失败只污染那个对象；`backend` 实例按名字共享（`self.backends[backend_name]`），但
  编译失败不改实例状态，所以坏 schema 不会拖垮别的请求。outlines 的索引缓存按
  regex/词表键隔离，坏键只会留下一个"下次仍失败"的缓存项，不会命中别人的键。
- **grammar 拒绝已采样 token**：`accept_tokens()` 返回 False → `FINISHED_ERROR` 且
  `resumable = False`（`scheduler.py:2598-2607`）。设计上不该发生，见 §3.4。
- **parser 抛异常**：Hermes 的 `extract_tool_calls` 用 `except Exception` 兜底、记日志，再把整
  段文本当 `content` 返回（`hermes_tool_parser.py:116-120`）。**解析失败不会让请求失败**。
- **parser 状态错乱**：parser 有状态（`StreamState` 记 `previous_text`、
  `history_tool_call_cnt` 等），故 `n>1` 的多个 choice 必须各用一份实例。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/config/structured_outputs.py` | 61 行 | `StructuredOutputsConfig` 与两条校验 |
| `vllm/v1/structured_output/__init__.py` | 518 行 | `StructuredOutputManager`：编译、填掩码、推进 |
| `vllm/v1/structured_output/backend_types.py` | 130 行 | Options、两个 ABC |
| `vllm/v1/structured_output/backend_xgrammar.py` | 572 行 | xgrammar 后端 |
| `vllm/parser/parser_manager.py` | — | 组合逻辑：reasoning + tool + 统一解析器 |
| `vllm/v1/worker/gpu/structured_outputs.py` | 130 行 | GPU 侧掩码施加 kernel |
| `vllm/parser/abstract_parser.py` | — | `Parser` 接口与 `StreamState` |
| `vllm/tool_parsers/hermes_tool_parser.py` | — | Hermes 格式（最典型实现） |

## 常见误读

- **"结构化输出是采样后的过滤器"** → 不是。掩码写在 logits 上、在 softmax 与 top-k/top-p
  之前（§4.2）；采样后过滤会改变分布。
- **"grammar 每步从头解析整段输出"** → 不是。状态机按 token 增量推进，每步只推一两个；
  填掩码时"推了再退"（§3.2）。
- **"beam search 走引擎的结构化输出"** → 不走，前端自己编译 beam 级 grammar 并转成
  `allowed_token_ids`（§4.5）。
- **"结构化输出只在 finally 才校验一次"** → 每步都校验：掩码逐步收窄，非法 token 概率为 0。

## 自测

**1.** 一句请求同时给了 `json` 与 `regex`，哪个生效？`json_object` 的 spec 为什么是空串？

<details>
<summary>答案</summary>

`json` 生效——`get_structured_output_key()` 的 `if` 顺序即优先级。`json_object` 不需要参数，
后端硬编码 `'{"type": "object"}'`（`backend_xgrammar.py:140-145`）。
</details>

**2.** 为什么 `mask_stride = k + 1`，而 diffusion 模型是 `k`？

<details>
<summary>答案</summary>

每请求要 k 个草稿位各一行（第 i+1 位能接受什么取决于第 i 位是否被接受），再加 1 行给
bonus / 非投机 token。diffusion 不采 bonus（一次并行去噪一整块），所以少了那一行
（`__init__.py:366`）。
</details>

**3.** 填掩码时为什么"推 K 次再 rollback(K)"，直接读状态不推进不行吗？

<details>
<summary>答案</summary>

不行。第 i+1 位允许什么，取决于第 i 位是否被接受——而那是**草稿**（还没验证）。要给出正确
的行只能真的推进状态机。但这一步是"预演"，采样后还要用真结果推进一次，所以预演完必须
`rollback(state_advancements)` 回起点，否则状态会被推两遍。
</details>

**4.** 若把 `apply_grammar_bitmask` 挪到 softmax 之后（对概率置 0 再归一化），会有哪两个问题？

<details>
<summary>答案</summary>

(1) top-k / top-p 已在被污染的概率上选过词，被禁 token 占掉质量预算，归一化后其余 token 的
相对比例已错；(2) 投机验证读 logits 上的 `target_logprob`，概率空间的修正传不过去。§4.2。
</details>

**5.** `accept_tokens()` 返回 False 时为什么按"不可恢复"处理，而不是重试或重编 grammar？

<details>
<summary>答案</summary>

掩码已把非法 token 压成 0，正常路径不可能采到违规 token；一旦发生说明 grammar 状态与掩码不
一致（库 bug、状态漂移、并发误用），继续生成只会产出更多非法 token。代码打 error 日志并置
`FINISHED_ERROR` / `resumable=False`，把问题暴露出来。
</details>

**6.** `n=2` 的请求为什么要两个 parser 实例？

<details>
<summary>答案</summary>

parser 有状态：`StreamState` 记录 `previous_text`、`previous_token_ids`、
`history_tool_call_cnt`、是否已发过函数名等。两个 choice 共享实例会互相污染增量状态，所以
`serving.py:1023-1026` 在 `i > 0` 时重建 parser，注释写明 "Parsers are stateful: like
streaming, use one per choice"。
</details>

## 延伸阅读

- `docs/features/structured_outputs.md`（若存在）：用户侧写法与后端矩阵。
- xgrammar 的 `GrammarMatcher.fill_next_token_bitmask` 与 `find_jump_forward_string`——后者对应
  源码里尚未启用的 jump-forward 优化（`backend_xgrammar.py:238-241`）。
- OpenAI 的 tool calling 协议：理解 `arguments` 为什么是字符串、`tool_calls[].index` 为何要稳定。
