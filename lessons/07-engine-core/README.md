# 第 7 章：EngineCore 进程模型与前后端通信

[第 6 章](../06-input-processing/README.md) 把一次 HTTP 请求变成了 token、`SamplingParams`
和一个 `EngineCoreRequest`。但那个对象是在 **API server 进程**里造出来的，而决定它什么时候
跑、跑多少 token 的调度器在**另一个进程**里。这一章只回答一个问题：那条进程之间的线是怎么
搭起来的，线上跑的是什么消息。

拆成四问。第一，engine core 是什么、被谁、以什么顺序拉起来——为什么设备初始化必须在 KV
cache 之前、KV cache 又必须在 scheduler 之前。第二，`step()` 一次调用里改了哪些状态，为什么
`_process_aborts_queue()` 卡在 `update_from_output()` 之前。第三，前端怎么把请求交出去、把
结果收回来：`core_client.py` 的两条 ZMQ socket（外加借道的 utility）、地址从哪来、
握手为什么是两封信加一条 ready 消息。第四，`AsyncLLM` 在中间干什么——它不调度也不碰 GPU，
却决定了断连、背压与流式语义。

分工：调度算法留 [第 8 章](../08-scheduler/README.md)；块池与 prefix caching 留
[第 9 章](../09-kv-cache/README.md)；输出处理的逐字段转换留
[第 10 章](../10-output-processing/README.md)；worker 怎么 fork、collective RPC 怎么落到
NCCL 留 [第 11 章](../11-executor-worker/README.md) 与 [第 12 章](../12-model-runner/README.md)。

## 本课定位

### 你将学会

- 按序说出 `EngineCore.__init__` 的三段初始化（executor → KV cache → scheduler）与收尾，
  并解释每段为什么必须排在前一段之后。
- 追踪一次 `step()` 的状态变更顺序，说明 `_process_aborts_queue` 为什么插在
  `update_from_output` 之前。
- 判断部署会走 `step()` 还是 `step_with_batch_queue()`，以及批队列深度由哪个配置决定。
- 说出 input / output 两条 socket 的分工，解释 utility 为什么借 input socket 走，以及
  每条 socket 为什么这一侧 bind、那一侧 connect。
- 复述 `HELLO` → init message → `READY` 三步握手，指出每步由谁发、失败时前端抛什么。
- 解释 `output_handler` 与 `generate()` 的生产者/消费者契约，以及断连如何变成 abort。
- 指出 DP>1 时 coordinator 三个 socket 各发布什么，`--api-server-count` 的默认值怎么推出来。
- 区分 `sleep` / `pause_scheduler` / `pause_generation` / `shutdown` / `checkpoint_*` 的场景。

### 前置知识

[第 3 章 端到端时序](../03-request-lifecycle/README.md)（本章只补进程与消息这一层）、
[第 5 章 配置系统](../05-config-system/README.md)（`parallel_config` 与 `scheduler_config`
的字段来源）、[第 6 章 输入处理](../06-input-processing/README.md)（`EngineCoreRequest`
的构造）。另外需要 [第 2 章](../02-architecture-highlights/README.md) 那个 ZMQ 小框里的三条
最小知识：socket 是单向管道、`bind` 方占地址、`ROUTER` 按第一帧 identity 定向、
`PUSH`/`PULL` 无回包。本章不重复这些，只补 vLLM 怎么把它们拼成 A×DP 的多对多拓扑。

### 本章不深入

调度算法与抢占 → [第 8 章](../08-scheduler/README.md)；KV 块分配与前缀缓存命中 →
[第 9 章](../09-kv-cache/README.md)；detokenize 与 stop string →
[第 10 章](../10-output-processing/README.md)；worker spawn 与 RPC 传输 →
[第 11 章](../11-executor-worker/README.md)；CUDA Graph 与 `compile_or_warm_up_model()`
内部 → [第 14 章](../14-compile-cudagraph/README.md)。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| ZMQ | ZeroMQ | 消息队列库（不是 HTTP 框架）；提供可重连的多对多 socket 与队列 | `vllm/v1/engine/core_client.py:664` |
| socket | socket | 有类型的一段管道，类型决定谁能连谁、能发几帧 | `vllm/v1/engine/core_client.py:716` |
| bind / connect | bind / connect | bind 方占住地址、决定端口；connect 方连过来 | `vllm/v1/engine/core.py:2266` |
| identity | identity | 每条连接的名字，就是引擎的收件地址；`ROUTER` 靠它选连接 | `vllm/v1/engine/core.py:1402` |
| ROUTER / DEALER | ROUTER / DEALER | 多对一请求-应答对；`ROUTER` 按第一帧 identity 定向投递 | `vllm/v1/engine/core_client.py:695` |
| PUSH / PULL | PUSH / PULL | 单向管道，无回包，天然适合多对一汇聚 | `vllm/v1/engine/core.py:2377` |
| engine core | EngineCore | 持有调度器与 KV 管理器、调用 executor 的对象；不含 HTTP 与 tokenize | `vllm/v1/engine/core.py:132` |
| engine core 进程 | EngineCoreProc | 给 `EngineCore` 套上 ZMQ 与队列的进程外壳 | `vllm/v1/engine/core.py:1372` |
| 前端 | frontend | API server 进程里那一侧：`AsyncLLM` + `AsyncMPClient` | `vllm/v1/engine/core_client.py:97` |
| socket 对 | input / output socket | 前端 `ROUTER` 收 `ADD`/`ABORT`/`UTILITY`，`PULL` 收 `EngineCoreOutputs` | `vllm/v1/engine/core_client.py:695` |
| utility 请求 | UTILITY | 借 input socket 在引擎里执行一个方法并取回返回值 | `vllm/v1/engine/__init__.py:396` |
| 调度步 | step | 一次 `schedule()` + 一次 `execute_model()` + 一次 `update_from_output()` | `vllm/v1/engine/core.py:710` |
| batch queue | batch queue | 存"已发出、未回收"批次的队列，深度 = `max_concurrent_batches` | `vllm/v1/engine/core.py:233` |
| 准入 | admission | 入队前检查 `max_num_queued_reqs` / `max_num_queued_tokens` | `vllm/v1/engine/async_llm.py:339` |
| 输出处理器 | OutputProcessor | 前端请求状态表，`RequestState` 的持有者 | `vllm/v1/engine/output_processor.py:587` |

## 一、分层：谁在哪个进程里

先分开"进程"与"对象"。`EngineCore` 是普通 Python 对象，可以在当前进程里直接构造
（`InprocClient`，V0 兼容路径），也可以被放进子进程（`EngineCoreProc`）。两种情况下
`__init__` 与 `step()` 代码完全相同，差别只在**外面套了什么**：进程内直接调用，进程外靠
ZMQ 加两个 IO 线程搬消息。这条线索能解释后面很多"为什么这里多一层队列"。

`EngineCoreClient` 是前端访问引擎的抽象，注释直接列了三个子类（`core_client.py:97-105`）：
`InprocClient`（直接调用）、`SyncMPClient`（ZMQ + 后台线程，离线 `LLM`）、`AsyncMPClient`
（ZMQ + asyncio task，在线服务）。选择在 `make_client()`（`core_client.py:111-150`）：
`asyncio_mode=True` 且 `multiprocess_mode=False` 直接 `NotImplementedError`——异步的收益来自
"GPU 在别的进程里算、前端事件循环不被阻塞"，同进程异步没有意义。

先给图例，再看图：**`msg→` 表示消息流，不是函数调用**；`ROUTER`/`PULL` 由前端 bind，
引擎侧的 `DEALER`/`PUSH` connect 过来。同一个引擎进程里，input 与 output 是**两个线程**，
各自持有一组 socket（A 个前端就有 A 条 DEALER、A 条 PUSH）。

```text
图 A：请求与输出路径
  API server #i（共 A 个）                        EngineCore #r（共 DP 个）
  +-----------------------------+                 +------------------------------+
  | AsyncLLM.generate()         |  msg ADD/ABORT  | input thread                 |
  |   AsyncMPClient             |  msg UTILITY    |   DEALER x A -> input_queue  |
  |     ROUTER (bind)  ---------|---------------->|                              |
  |                             |                 |   busy loop: self.step_fn()  |
  |     PULL   (bind)  <--------|-- msg EngineCore| output thread                |
  |                             |   Outputs       |   PUSH x A <- output_queue   |
  +-----------------------------+                 +---------------+--------------+
                                                                  | collective_rpc
                                                                  v
                                                  +------------------------------+
                                                  | worker 进程 x (PP x TP)       |
                                                  | ModelRunner.execute_model()  |
                                                  +------------------------------+
```

```text
图 B：控制与统计（只有 DP>1 才有 Coordinator；这里全是 msg，没有 RPC）
  EngineCore #r  --PUSH(client_index = -1)-->  Coordinator 的 PULL
  Coordinator    --XPUB(front_publish)----->  每个 API server 的 XSUB   # 负载快照
  Coordinator    --XPUB(back_publish)------>  每个 EngineCore 的 XSUB   # START_DP_WAVE
  EngineCore     --XSUB(coord_input)------->  订阅 back_publish（启动时发 b"\x01"）
```

## 二、构造：初始化的三段顺序

`EngineCore.__init__` 覆盖 `core.py:135-294`，但真正有顺序约束的只有三段。

`vllm/v1/engine/core.py:166-188`

```python
        # Setup Model.
        self.model_executor = executor_class(vllm_config)
        if executor_fail_callback is not None:
            self.model_executor.register_failure_callback(executor_fail_callback)

        # …（弹性 EP 的 pre-KV 钩子与 encoder 输出宽度测量）

        try:
            # Setup KV Caches and update CacheConfig after profiling.
            kv_cache_config = self._initialize_kv_caches(vllm_config)
        except BaseException:
            # Otherwise module-level state keeps an in-process model alive.
            try:
                self.model_executor.shutdown()
            except Exception:
                logger.exception("Executor shutdown after failed startup failed")
            raise
```

**第一段：executor。** `executor_class(vllm_config)` 干了本章之外的全部重活：拉起
`PP x TP` 个 worker 进程、初始化 NCCL 进程组、把权重搬上每张卡
（[第 11 章](../11-executor-worker/README.md)）。它必须最先发生，因为后面所有
`collective_rpc` 都要靠 worker 存在；要记住的只是它的返回值语义——一个能广播方法调用并拿到
每 worker 结果的门面。`register_failure_callback` 是给"运行期 worker 挂了"准备的：回调把
`EXECUTOR_FAILED` 塞进 `input_queue`（`core.py:1397-1399`），busy loop 把它变成
`RuntimeError("Executor failed.")`（`core.py:2063-2064`）。

**第二段：KV cache。** `_initialize_kv_caches` 做四件事：问 worker 要 KV 层形状、探测可用显
存（`determine_available_memory()`，`core.py:342`）、把显存换成块数
（`get_kv_cache_configs`，`core.py:353-355`）、让 worker 真正分配。三个坑显式处理：
**`max_model_len` 可能被自动下调**（按显存反推，而 worker 是探测之前 fork 的、缓存着旧值），
所以必须 `collective_rpc("update_max_model_len", ...)` 广播回去（`core.py:362-364`）；
**`block_size` 可能被抬高**（混合模型取所有参与前缀缓存的组的最小值，`core.py:369-381`）；
**注意力无关的模型也走这条路径**（可用显存给 0，随后 `len(kv_cache_config.kv_cache_groups)
== 0` 会让 `__init__` 关掉 chunked prefill，`core.py:194-199`）。

`core.py:408-411` 是分配与预热：先 `initialize_from_config` 按块数分配 KV 张量，再
`compile_or_warm_up_model()` 跑 dummy batch 并捕获 CUDA Graph
（[第 14 章](../14-compile-cudagraph/README.md)）。顺序不能反：图里写死的 KV 地址必须是最终
地址，而探测又必须在分配之前，因为它量的正是"还没分配 KV 时的峰值"。于是得到本章最重要的因
果链：

```text
权重/分布式就绪 -> 探测显存 -> 定块数 -> 分配 KV -> 图捕获 -> scheduler 出生
```

**第三段：scheduler 与收尾。** `_initialize_kv_caches` 返回的 `kv_cache_config` 是
`Scheduler` 的构造参数（`core.py:205-213`），依赖是硬的：调度器的准入判断直接依赖有多少块、
块多大（[第 9 章](../09-kv-cache/README.md)）。此后还有若干按需装配（注意力块大小、
投机解码开关、KV/EC connector 聚合器、前缀缓存哈希器），它们不影响本章主线，只有一件要记：
**batch queue** 的深度 `self.batch_queue_size = vllm_config.max_concurrent_batches`
（`core.py:233-239`），大于 1 才创建，它决定后面调 `step()` 还是 `step_with_batch_queue()`。
收尾三件只影响延迟（`core.py:287-294`），`shutdown` 里配对的 `gc.unfreeze()` 在
`core.py:925`。

### 初始化失败怎么暴露

四段接力。① `_initialize_kv_caches` 内的任何异常（显存不够、布局不支持、worker RPC 超时）被
`core.py:182` 的 `except BaseException` 接住，先 `model_executor.shutdown()` 再 `raise`
——注释写明原因：不关掉 executor，模块级状态会留一个活着的进程内模型。② 异常穿过
`EngineCoreProc.__init__`；`_perform_handshake` 是 `@contextmanager`，`READY` 在 `yield`
**之后**才发（`core.py:1598-1622`），构造抛异常就不执行后半段。③ `run_engine_core` 的
`except Exception`（`core.py:1806-1812`）：`engine_core` 为 `None` 时打 "EngineCore failed
to start."，否则 `_send_engine_dead()`。④ 前端两条检测线：启动期
`wait_for_engine_startup` 把每个引擎进程的 sentinel 注册进 poller，进程一死就 poll 到"不是
握手 socket 的事件"，抛 `RuntimeError("Engine core initialization failed. See root cause
above.")`（`utils.py:1474-1503`）；运行期靠 `ENGINE_CORE_DEAD` →
`BackgroundResources.validate_alive` 置 `engine_dead=True` 并抛 `EngineDeadError`
（`core_client.py:624-627`），monitor 线程兜底（`core_client.py:862-889`）。

## 三、step()：一个调度步里发生了什么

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

返回值的第二项不是装饰：busy loop 用它决定要不要 `post_step`、要不要在"没跑 forward 但还有
请求"时让出 GIL（`core.py:1943-1944`）。七个动作里，四个位置是刻意的：

- **`has_requests()` 早退在 `schedule()` 之前**，空引擎的一次 `step()` 是免费的（进程外
  `_process_input_queue` 已保证"有活才 step"，`core.py:1893`，早退只是兜底）。`schedule()`
  的输出 `SchedulerOutput` 里只用两个字段：`total_num_scheduled_tokens` 判断是否真跑了模型、
  `pending_structured_output_tokens` 判断采样能不能现在做；算法见
  [第 8 章](../08-scheduler/README.md)。
- **`execute_model(..., non_block=True)` 立刻返回 Future**，GPU 开始算——这是 CPU 能在等待
  期间收新请求的前提。`get_grammar_bitmask()` 在 execute 之后调，因为结构化输出的 bitmask
  基于本步 token 状态（[第 17 章](../17-structured-output/README.md)）。
- **`_wait_for_output(future)`** 的基类实现是 `_handle_inputs_while_waiting(future); return
  future.result()`（`core.py:751-754`）；`EngineCore` 版本什么也不做（`core.py:756-761`），
  `EngineCoreProc` 覆盖它：等 GPU 时处理 `ADD` / `ABORT` / `EXECUTOR_FAILED` / `WAKEUP`，
  其余类型推迟到步末（`core.py:1359-1369`、`core.py:2001-2034`）。这是"边算边收请求"的真正
  落点。**`model_output is None`** 意味着异步调度下 worker 只报了执行完成，采样要单独
  `sample_tokens(grammar_output)`。
- **`_process_aborts_queue()` 在 `update_from_output()` 之前**：abort 在 `execute_model` 期间
  到达，若先更新输出，这些请求会被写进结果甚至被重新放回 running、然后才被 abort——白跑一
  步。先 abort 再更新等于"先把要死的摘掉，再给活着的发 token"。

举个假设的量级：A、B 两个请求同批，本步共 2048 token，`execute_model` 约 30ms，而 A 在第
5ms 被 abort。若先 `update_from_output` 再 abort：A 的 2048 token 前向与随后的采样全部作废，
A 还会被写回 running、下一步再被调度一次再被 abort 一次。先 abort 则是同一步内把 A 摘掉、把
它的 KV 块还回块池（[第 9 章](../09-kv-cache/README.md)），下一步的 `schedule()` 直接看不到
它——省下的不是一次函数调用，而是一整批 GPU 时间与一次错误的入队。

abort 队列本身很短：

`vllm/v1/engine/core.py:903-911`

```python
    def _process_aborts_queue(self):
        if not self.aborts_queue.empty():
            request_ids = []
            while not self.aborts_queue.empty():
                ids = self.aborts_queue.get_nowait()
                # Should be a list here, but also handle string just in case.
                request_ids.extend((ids,) if isinstance(ids, str) else ids)
            # More efficient to abort all as a single batch.
            self.abort_requests(request_ids)
```

它把队列里所有批次合并成**一次** `finish_requests` 调用（`abort_requests` 就是
`scheduler.finish_requests(..., RequestStatus.FINISHED_ABORTED)`，`core.py:607-612`）：要还
KV 块、要发 finish 输出，逐条调用会把同一批动作拆成 N 次。注释里那句"正常是 list，但兼容
string"对应 DP 路径上可能塞进单个 id 的情况。

### 为什么还有 step_with_batch_queue

`step()` 是"一进一出"：排一批、等它算完、产出输出。PP 下这会留气泡——stage 0 算完第一批后
必须等整条流水线排空才能排第二批，中间所有 stage 空转。解法是把"排"与"收"解耦：排完不等，
直接排下一批，用队列存住"已发出、待回收"的批次。

先解释读代码时绕不开的 `deferred_step`：它记着"这批已经执行、但采样还没做"的状态（赋值点在
`core.py:831`）。worker 要求下一批开始前先补一次 `sample_tokens()`，所以循环开头
`if self.deferred_step is None` 不是优化而是约束——违反它会让采样与执行错位一拍。

`vllm/v1/engine/core.py:796-841`（省略 808-832 的采样与 `deferred_step` 分支）

```python
        model_executed = False
        # Workers need a deferred step's sample_tokens() before the next step.
        if self.deferred_step is None and self.scheduler.should_schedule():
            scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
            with self.log_error_detail(scheduler_output):
                exec_future = self.model_executor.execute_model(
                    scheduler_output, non_block=True
                )
            # …（808-832：采样或推迟进 self.deferred_step）
            if self.deferred_step is None:
                # Add this step's future to the queue.
                batch_queue.appendleft((future, scheduler_output, exec_future))
                if len(batch_queue) < self.batch_queue_size and (
                    model_executed or self.scheduler.should_schedule()
                ):
                    # Don't block on next worker response unless the queue is full
                    # or there are no more requests to schedule.
                    return None, model_executed
```

**适用条件由 `max_concurrent_batches` 决定，不由 PP 决定**（`vllm/config/vllm.py:655-662`）：
开了 async scheduling 时它是 `pp_size + async_scheduling_depth - 1`，否则就是 `pp_size`；
`async_scheduling_depth` 定义在 `vllm/config/scheduler.py:280`，默认 2、下限 2。为什么要加
`depth - 1`：它算的是"同时在飞的批数"——PP 的每一段各占一批（`pp_size`），异步调度再在
队首垫上一批使 CPU 能提前排下一步（`depth - 1`）。所以批队列出现在两种部署：PP>1；或
`--async-scheduling`（PP=1 时 `1 + 2 - 1 = 2` 批）。返回值有三种：`(None, model_executed)`
只排了没收、`(outputs, model_executed)` 回收了一批、队列满时才 `batch_queue.pop()` 阻塞等最
早那批（`core.py:853-871`）。`__init__` 里
`self.step_fn = self.step if self.batch_queue is None else self.step_with_batch_queue`
（`core.py:274-276`）——一个赋值把两套控制流分开，读 `run_busy_loop` 时看到的是
`self.step_fn()`，不要假设永远是 `step()`。另有一个只在 PP 下成立的优化：`_pp_admission`
为真时（`batch_queue_size>1` 且 PP>1 且 DP=1，`core.py:243-248`），`_wait_for_new_request`
在队列还有空位时提前醒来，把刚到的请求塞进空位（`core.py:742-749`）。

## 四、进程间通信：地址、序列化与握手

**为什么是 ZMQ。** 前端有 A 个、引擎有 DP 个，任意前端都要能发给任意引擎，是 A×DP 的多对
多。一条 pipe 做不到扇出；HTTP 更不行——它是客户端发起、服务端应答，引擎侧没有"主动推"的
通道，而且每个请求一次连接会把队头阻塞带回来。ZMQ 给的是可重连的多对多 socket、自带消息队列与
背压语义（发送侧在队列满时阻塞而不是丢消息），一条消息还能拆成多帧：前面的帧给路由层看，后面的帧直接给应用层。这正是 msgpack
加带外张量需要的形状。

**为什么是两条单向 socket 而不是一条双向。** 请求侧要按引擎定向投递，输出侧要多对一汇聚，
两件事的扇出方向不同。合成一条回环 socket 时，前端在读输出的同时还要处理同一 socket 上的
回包，队头阻塞与锁竞争都会回来。拆开之后：请求走 `ROUTER`/`DEALER`（带 identity 的定向投
递），输出走 `PUSH`/`PULL`（无回包、天然汇聚）。utility 不是第三条 socket，它是 input
socket 上的一种消息类型，返回值借 output socket 回来。

**地址由绑定方决定，再通过握手分发。** 前端自己绑时 `get_engine_zmq_bind_addresses` 返回占
位地址 `tcp://host:0`，端口由内核在 `bind()` 时分配，再用 `getsockopt(zmq.LAST_ENDPOINT)`
取回真实值（`core_client.py:729-736`）——"端口 0"是有意的，多副本同时启动时预分配端口会被别
人抢走；前端只与同机引擎通信时（`client_local_only`）改用 IPC 路径而非 TCP
（`utils.py:1170-1173`）。

多 API server 时多一个约束：**引擎握手要拿地址时，API server 进程还没启动**。谁先谁后因此
被倒过来。

1. supervisor 先 `bind_engine_zmq_listeners`，为每个前端建 `ROUTER`/`PULL` 各一个裸
   listener（`utils.py:1181-1203`）——此时地址已确定。
2. `APIServerProcessManager` 把 listener socket（不是地址）连同 `client_count=A`、
   `client_index=i` 塞进子进程的 `client_config`（`vllm/v1/utils.py:228-257`）。
3. 子进程里的 `MPClient.__init__` 直接接管这些 listener，不再自己 bind
   （`core_client.py:686-708`）；引擎则用手握手里拿到的地址 connect 过来。

`client_index` 是这套设计的关键字段：它随请求走（`EngineCoreRequest.client_index`，
`vllm/v1/engine/__init__.py:217`），引擎输出时用它选"回给哪个前端"。两侧的分工可以压成
一张表：

| 角色 | 动作 | socket | 为什么是这一侧 |
|---|---|---|---|
| 前端（API server） | `bind` | `ROUTER`(input) / `PULL`(output) | 地址必须先存在，引擎才能连；A 个前端各有自己的一对 |
| 引擎（EngineCore） | `connect` | `DEALER` x A / `PUSH` x A | 引擎数量与位置由部署决定，前端不该知道它的地址 |
| 引擎 ↔ coordinator | `connect`(XSUB) / coordinator `bind`(XPUB) | 订阅 `back_publish` | coordinator 是唯一的统计汇聚点 |

**序列化。** 消息用 `msgspec.msgpack`，但**不是**一个字节串：`MsgpackEncoder` 把 ndarray /
tensor 摘成独立的 ZMQ 帧，编码结果只留占位符，解码端 `MsgpackDecoder` 再拼回去
（`vllm/v1/serial_utils.py`）。例子是 prompt token ids：发送前 `_with_packed_prompt` 把
`list[int]` 换成 `np.frombuffer(array("i", ...), dtype=np.int32)`（`core_client.py:87-94`），
注释写明"长 prompt 以带外方式发送、解码时是收到的帧的视图"，前端保留原始 list，转换无损。

**投递（同步）。**

`vllm/v1/engine/core_client.py:1082-1089`

```python
    def _send_input(self, request_type: EngineCoreRequestType, request: Any):
        self.ensure_alive()
        # (Identity, RequestType, SerializedRequest)
        msg = (self.core_engine, request_type.value, *self.encoder.encode(request))
        # Any zero-copy tensor/ndarray frames are kept alive by zmq itself
        # until it's finished sending them (there is a ref chain from the underlying
        # memoryview back to the original owning tensor/ndarray).
        self.input_socket.send_multipart(msg, copy=False)
```

三个细节：第一帧是 **engine identity**（2 字节小端 DP rank），`ROUTER` 用它选连接；第二帧是
**类型字节**（`EngineCoreRequestType` 的值本身就是 hex 字节串，不用额外编码，见
`vllm/v1/engine/__init__.py:388-400`）；后面是请求体。`copy=False` 配 ZMQ 的引用计数实现零
拷贝——注释解释为什么不用手动保活：zmq 自己持有到原始 tensor 的引用链。接收侧另起线程：
`SyncMPClient` 用 poller 同时盯 output socket 与一个 inproc `PAIR` 关停 socket
（`core_client.py:1029-1065`），把 `EngineCoreOutputs` 塞进 `queue.Queue`，`get_output()`
阻塞取（`core_client.py:1070-1080`），让 `LLMEngine.step()` 能同步阻塞而不卡住别的线程。

**投递（异步）。** `AsyncMPClient` 把线程换成 asyncio task、`queue.Queue` 换成
`asyncio.Queue`（`core_client.py:1235-1310`）。三处差异：任务在 `get_output_async()` 第一次
被调用时**惰性启动**；把输出交给队列前先 `await` 子类的 `process_engine_outputs`
（`core_client.py:1293-1302`），`DPLBAsyncMPClient` 用这个钩子维护"请求 → 引擎"的粘性映射，
abort 才能定向（`core_client.py:1919-1925`）；异常被塞进同一个队列
（`core_client.py:1303-1306`），于是 `EngineDeadError` 与正常输出走同一条消费路径。utility
也走这条路：生成 64 位 `call_id`、登记 future、把 `(client_index, call_id, method, args)`
作为 `UTILITY` 发出（`core_client.py:1364-1376`），回来时按 `call_id` 找回 future
（`core_client.py:973-992`）；`call_utility_all_async` 要求全部引擎返回，
`call_utility_consensus_async` 要求结果一致（`core_client.py:1347-1362`）。

**握手：HELLO 与 READY。** 先给路标，三封信依次是：**我是谁**（rank i、是否 headless）→
**你要连哪里**（前端 socket 地址 + DP 参数）→ **我构造完了**。下面看实现细节。握手走一条
**独立** socket（前端 `ROUTER`、引擎 `DEALER`，地址来自 `get_engine_client_zmq_addr`，
`utils.py:1365-1369`）。为什么不用 input socket 顺便做：input socket 的地址本身是握手要传的
内容，鸡生蛋。引擎侧先发
`{"status": "HELLO", "local": ..., "headless": ...}`（`core.py:1631-1640`），然后 `poll`
等前端的初始化消息，超时上限 `HANDSHAKE_TIMEOUT_MINS = 5` 分钟（`core.py:127`、
`core.py:1644-1650`）。前端收到后进显式状态机 `NEW` → `CONNECTED` → `READY`（状态定义
`utils.py:76-89`，迁移 `utils.py:1538-1614`），`HELLO` 的应答是 `EngineHandshakeMetadata`
（`addresses` 加一个 DP 组网参数字典，`utils.py:1563-1572`）；引擎构造完在
`core.py:1600-1622` 处发 `READY`（DP 下附带 `parallel_config_hash` 供一致性校验）。状态机
顺手校验 `local` 标记与 remote 引擎的 `--headless` 是否如预期（`utils.py:1514-1537`）——部署
脚本写错时最先暴露的就是这两条文案。

**EngineCoreProc 的响应分三层。** 任务清单说它在 `v1/engine/utils.py`，当前版本不是：
`utils.py` 只有启动器、地址、握手对端与 `CoreEngineProcManager`；本体在
`vllm/v1/engine/core.py:1372`。① **input 线程**（`process_input_sockets`，
`core.py:2251-2356`）poll 所有 input socket，首帧读类型——`ADD` 用专用 decoder 解成
`EngineCoreRequest` 再 `preprocess_add_request` 转成 `Request`（`core.py:2320-2336`）；
`ABORT` 除了进 `input_queue` 还**另塞一份**进 `aborts_queue`（`core.py:2348-2353`，注释说明
abort 幂等，双写让"边算边 abort"与"按序处理"同时成立）。② **busy loop**
（`core.py:1859-1871`）：`_process_input_queue()` 等活 → `_process_engine_step()` 调
`step_fn()` → 输出推进 `output_queue`。③ **output 线程**（`process_output_sockets`，
`core.py:2358-2424`）：`client_index == -1` 的走 coordinator socket，其余按 `client_index`
选 `PUSH` 发出；用 `reuse_buffers` 与 `pending` 队列复用编码缓冲。此外引擎启动时会向每个
input socket 发一条 `EngineCoreReadyResponse`（`core.py:2293-2303`）——不只报状态：`DEALER`
必须先发一条，前端的 `ROUTER` 才知道往哪条连接回消息，它同时把 `max_model_len`、
`num_gpu_blocks`、coordinator 地址等带回前端（字段清单 `core.py:2177-2249`，前端在
`_apply_ready_response` 里同步回 `vllm_config`，`core_client.py:891-967`）。

真正的分发在 `_handle_client_request`（`core.py:2036-2068`），这张表就是"消息类型 → 处理
函数"：

| 首帧字节 | 解码与预处理 | 处理函数 | 备注 |
|---|---|---|---|
| `ADD` (`0x00`) | `MsgpackDecoder(EngineCoreRequest)` → `preprocess_add_request` | `EngineCore.add_request` → `scheduler.add_request` | shutdown/paused 时先被拒（`core.py:2070-2101`） |
| `ABORT` (`0x01`) | 通用 decoder | `abort_requests` → `scheduler.finish_requests` | 双写 `aborts_queue`，步内与步末各处理一次 |
| `UTILITY` (`0x03`) | 通用 decoder → `(client_idx, call_id, method, args)` | `getattr(self, method_name)`，见 `_invoke_utility_method` | 返回值可为 `Future`，完成后才回包（`core.py:2119-2136`） |
| `START_DP_WAVE` (`0x02`) | 通用 decoder → `(wave, exclude_idx)` | `DPEngineCoreProc._handle_client_request` | 仅 DP；推进 `current_wave` 并唤醒 idle 循环（`core.py:2797-2815`） |
| `EXECUTOR_FAILED` (`0x04`) | 无载荷 `b""` | 直接 `raise RuntimeError("Executor failed.")` | 由 executor 失败回调塞入（`core.py:1397-1399`） |
| `WAKEUP` (`0x05`) | 无载荷 | 直接 `return` | 只为叫醒 `input_queue.get()`（`core.py:2040-2041`） |

## 五、AsyncLLM：前端的请求状态机

`AsyncLLM` 不调度也不碰 GPU，但管每个请求的输出队列、驱动 `output_handler`、把断连翻译成 abort。

这里的"队列"就是 `RequestOutputCollector`（`output_processor.py:55`）：每个请求一个，薄薄地包
一层 `asyncio.Event` 加一个槽位，`put()` 非阻塞、`get()` 阻塞。`generate()` 是它唯一的消费
者；生产者是 `output_handler` 调用的 `OutputProcessor.process_outputs`。两种输出模式由
`OutputProcessor` 有没有拿到 queue 决定：有 queue 就推进去（`AsyncLLM`），没有就直接返回列表
（离线 `LLMEngine`）。

**请求跟踪：RequestState 在 OutputProcessor 里。** 本版本没有 `request_tracker` 这个对象，
`RequestState` 也不在 `async_llm.py`：它定义在 `vllm/v1/engine/output_processor.py:185`，跟
踪表是 `OutputProcessor.request_states: dict[str, RequestState]`
（`output_processor.py:602`），外加 `parent_requests`（n>1 的父子关系）与 `external_req_ids`
（外部 id → 内部 id 列表）两张辅助表。注册发生在**第一次 `await` 之前**
（`async_llm.py:607-608`），注释写明原因：让并发任务立刻看到这个请求，避免重复注册。因此
`abort` 是"先前端、后引擎"：`abort()`（`async_llm.py:980-991`）先调
`output_processor.abort_requests`——展开内部 id、从 `request_states` 摘掉、往 collector 塞
一条 `finish_reason=ABORT` 的最终输出（`output_processor.py:634-692`）——再把剩下的内部 id
发给引擎。顺序不能反：先发 ZMQ 再清前端，中间到达的 token 会找不到 `RequestState`。

**generate() 的异步生成器契约。**

`vllm/v1/engine/async_llm.py:818-839`

```python
            finished = False
            while not finished:
                # Note: drain queue without await if possible (avoids
                # task switching under load which helps performance).
                out = q.get_nowait() or await q.get()

                # Note: both OutputProcessor and EngineCore handle their
                # own request cleanup based on finished.
                assert isinstance(out, RequestOutput)
                finished = out.finished
                if out is not STREAM_FINISHED:
                    yield out

        # If the request is disconnected by the client, generate()
        # is cancelled or the generator is garbage collected. So,
        # we abort the request if we end up here.
        except (asyncio.CancelledError, GeneratorExit):
            if q is not None:
                await self.abort(q.request_id, internal=True)
            if self.log_requests:
                logger.info("Request %s aborted.", request_id)
            raise
```

五条契约：① **先 `add_request` 再进循环**（`async_llm.py:800-814`），生成器被创建时什么都不
做。② **`get_nowait()` 优先**，队列里有多条时不必 `await`，避免高负载下无谓的任务切换。
③ **`finished` 由输出自带**，生成器不数 token、不看 `finish_reason`，清理责任在
`OutputProcessor` 与 `EngineCore` 两侧各自完成。④ **`STREAM_FINISHED` 是哨兵**，解除阻塞
但不下发。⑤ **取消即 abort**：断连 → ASGI 取消任务 → `CancelledError`；生成器被 GC →
`GeneratorExit`；两条走同一分支，`internal=True` 表示"id 已是内部 id，不要再做外部映射"。
`EngineDeadError` 单独一个分支且**不** abort（`async_llm.py:842-845`）：引擎都没了，再发只
会得到另一个异常。

**output_handler 循环。**

`vllm/v1/engine/async_llm.py:903-951`（省略 iteration_stats 构造、mm 缓存失效、统计日志三段）

```python
        async def output_handler():
            try:
                while True:
                    # 1) Pull EngineCoreOutputs from the EngineCore.
                    outputs = await engine_core.get_output_async()
                    num_outputs = len(outputs.outputs)
                    # Split outputs into chunks of at most
                    # VLLM_V1_OUTPUT_PROC_CHUNK_SIZE, so that we don't block the
                    # event loop for too long.
                    engine_core_outputs = outputs.outputs
                    for start in range(0, num_outputs, chunk_size):
                        end = start + chunk_size
                        outputs_slice = engine_core_outputs[start:end]
                        # …（921-929：把 mm_cache_miss_hashes 交给 renderer 失效）
                        # 2) Process EngineCoreOutputs.
                        processed_outputs = output_processor.process_outputs(
                            outputs_slice,
                            outputs.timestamp,
                            iteration_stats,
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
                    output_processor.update_scheduler_stats(outputs.scheduler_stats)
```

四个设计点。**分块处理**：`VLLM_V1_OUTPUT_PROC_CHUNK_SIZE`（`async_llm.py:901`）控制每块条
数，块间 `await asyncio.sleep(0)` 让出事件循环——不分块时一个上千条的大批次会独占事件循环几
百毫秒，所有 SSE 连接一起卡。**`assert not processed_outputs.request_outputs`** 守住一个不
变量：`AsyncLLM` 模式下输出只走队列（`output_processor.py:587-607` 的 docstring 写明两种模
式）。**stop string 触发的 abort 反向回流**：前端 detokenize 后才发现命中，此时引擎还没结
束，所以要发一次 `abort_requests_async`（`async_llm.py:946-949`）——"谁先发现谁收尾"，细节
见 [第 10 章](../10-output-processing/README.md)。**错误广播**：循环外的 `except` 调
`output_processor.propagate_error(e)`（`async_llm.py:963-976`），把异常塞进每个在途请求的
collector，所有 `generate()` 同时收到异常而不是永远等下去。

**add_request 的排队与背压。** 路径是：准入检查 → 输入处理 → 建 collector → 注册
`RequestState` → 发 ZMQ。背压在第一步：`check_admission`（`async_llm.py:339-410`）检查
`max_num_queued_reqs`（未完成请求数，`n>1` 按 n 计）与 `max_num_queued_tokens`（prefill 阶
段 prompt token 总数），超限抛 `QueueOverflowError` / `MaxQueuedTokensError`，HTTP 层映射成
503；注释解释了为什么是 503 而不是 429：让负载均衡器与 SDK 换实例重试。多 API server 时计数
走 `SharedAdmissionStats`，每个进程只写自己那段 cache line 对齐的槽位、读者求和
（`vllm/v1/engine/admission_control.py:13-52`），不用锁也不用 IPC，代价是"近似全局"。引擎侧
还有一道独立闸门：`_reject_add_while_paused` 在暂停期间用
`RequestError(code="engine_paused", retryable=True)` 拒掉新请求（`core.py:2081-2101`）。

## 六、拓扑：DP coordinator 与 api-server-count

`docs/design/arch_overview.md:107-113` 的进程表（`N` 卡、`TP`、`DP`、前端数 `A`）：

| 进程类型 | 数量 | 说明 |
|---|---|---|
| API Server | `A`（默认 `DP`） | HTTP、输入处理、SSE 回包 |
| Engine Core | `DP`（默认 1） | 调度与 KV cache 管理 |
| GPU Worker | `N` = `DP x PP x TP` | 每 GPU 一个，跑前向 |
| DP Coordinator | `DP>1` 时 1 个 | DP 间负载均衡与同步前向 |
| 合计 | `A + DP + N`（DP>1 再 +1） | |

**DP>1 时 coordinator 干什么。** `DPCoordinator` 是独立进程（`coordinator.py:85-139`），三
个 socket：`front_publish_address`（`XPUB` → 所有前端，发
`[每引擎 [waiting, running, kv_usage], current_wave, engines_running]`）、
`back_output_address`（`PULL` ← 各引擎，收 `client_index == -1` 的 `EngineCoreOutputs`）、
`back_publish_address`（`XPUB` → 各引擎，发 `START_DP_WAVE` 与 `READY`）。职责三条
（`coordinator.py:23-54` 类注释归纳）：① **收集并转发负载统计**——引擎把
`(waiting, running, kv_cache_usage)` 随输出发来（`core.py:1873-1884`），coordinator 聚合后
每 `stats_update_interval_ms`（默认 100ms，无变化时 5s）推给所有前端
（`coordinator.py:275-302`）；② **维护波次与运行态**——`current_wave` 是"所有 rank 一起从
running 走到 paused"的次数，由 rank 0 引擎上报（`core.py:2898-2913`）；③ **广播
START_DP_WAVE**——idle 引擎收到新请求时要叫醒其它 rank，但前端看到的"哪些 rank 醒着"可能是
旧值，所以只有引擎能发起（`coordinator.py:43-49`），引擎侧处理在 `core.py:2797-2815`。

名字里的 front/back 指**协调器的朝向**（朝前端 / 朝引擎），不是指进程本身——三个 socket 与
图 B 的对应关系是：`front_publish` ↔ 前端 `XSUB`，`back_output` ↔ 引擎 `PUSH`，
`back_publish` ↔ 引擎 `XSUB`。

**为什么要同步前向。** MoE 的 expert 并行要求所有 DP rank 在同一时刻跑同一批前向，否则
all-to-all 会挂住。`DPEngineCoreProc._has_global_unfinished_reqs` 每 `dp_sync_interval` 步做
一次 all-reduce，用"本地是否还有未完成请求"换全局共识（`core.py:2933-2954`）；没有请求的
rank 也不能空转，要跑一个 dummy batch（`core.py:2882-2891`）。这个同步只在 MoE 上需要，非
MoE 的 rank 完全独立，`run_engine_core` 里 `reconfigure_for_independent_dp_rank()` 把它们按
DP=1 处理（`core.py:1774-1779`）。前端的负载均衡在
`DPLBAsyncMPClient.get_core_engine_for_request`（`core_client.py:1837-1898`），打分是：

```text
score = max(client_count * 本地在途数, 协调器快照的 waiting + running)
      + waiting * 6.0 * max(0, kv_cache_usage - 0.5)
```

两个魔数都有含义。`0.5` 是"KV 过半才开始惩罚"的阈值：低负载时的排队是突发的、很快会散，
不该改变选择；`6.0` 是把 KV 压力放大到与排队长度同量级，让"10 个请求排在 KV 90% 的引擎上"
看起来比"3 个请求排在 60% 的引擎上"更差。算一例：本地在途 2（`client_count=1`），协调器快照
`waiting=10, running=8`，`kv_cache_usage=0.9` → `max(2, 18) + 10*6*0.4 = 18 + 24 = 42`；
而另一个引擎 `waiting=0, running=6, kv=0.6` → `6 + 0 = 6`，请求去后者。

**--api-server-count 的分配。** 默认值是推出来的（`vllm/entrypoints/cli/serve.py:108-131`）：
内部 LB（默认 DP）→ `data_parallel_size`，每个 rank 配一个前端；hybrid LB
（`--data-parallel-start-rank`）→ `data_parallel_size_local`，只有本地 rank 需要本地前端；
external LB / multi-port / rust 前端 → 1，负载均衡在前端之外；`--headless` → 0。其它约束：
`--headless` 与 `--api-server-count>0` 互斥（`serve.py:70-78`），elastic EP 把 `A` 压到 1
（`serve.py:139-146`）。每个前端拿 `client_index=i`、`client_count=A`，各绑自己的一对
listener，并**连到所有引擎**（多对多）。`A>1` 时前端某些能力会被关掉，例如 CPU profiling
（`async_llm.py:243-261`）——无法把多进程的 profile 合成一份。

## 七、生命周期控制

| 方法 | 层级关系 | 谁调用 | 关键约束 |
|---|---|---|---|
| `pause_scheduler(mode)` | 最底层：只动调度器状态 | `sleep` / `pause_generation` 内部 | abort / wait / keep |
| `pause_generation(mode)` | = `pause_scheduler` + 拒新请求（503） | `POST /pause`、RL 路由 | 用户可见的暂停，换权重前用 |
| `sleep(level, mode)` | = `pause_scheduler` + executor 释放显存 | `POST /sleep`、`LLM.sleep` | level 0 只停调度；1 卸载权重+丢 KV；2 连参数一起丢 |
| `reset_prefix_cache()` | 独立操作：只清缓存，不改暂停状态 | `POST /reset_prefix_cache`、`LLM` | 有在途请求时要显式允许，否则返回 `False` |
| `shutdown()` | 终态：abort 或 drain 之后释放资源 | `MPClient.shutdown`、`LLMEngine.__del__` | 按 `shutdown_timeout` 决定 abort 还是 drain |
| `checkpoint_state()` | 复用 sleep 的"排空 + 释放"，外挂五态机 | `checkpoint_prepare/restore` 后查询 | FAILED 后不自愈 |

**sleep 与 wake_up。** 第一件事是暂停调度，因为"正在跑的 batch 会写 KV cache"，而 level>=1
要丢掉它：

`vllm/v1/engine/core.py:1152-1165`

```python
        # Pause scheduler before sleeping.
        clear_prefix_cache = level >= 1
        pause_future = self.pause_scheduler(
            mode=mode,
            clear_cache=clear_prefix_cache,
            reset_connector=reset_connector,
        )
        if level < 1:
            return pause_future

        # Level 1+: Delegate to executor for GPU memory management
        model_executor = self.model_executor
        if pause_future is None:
            model_executor.sleep(level)
            return None
```

`vllm/v1/engine/core.py:1198-1209`

```python
        if tags is None or tags:
            self.model_executor.wake_up(tags)
            if tags is None or "kv_cache" in tags:
                # Peers must load the re-registered KV cache.
                self._set_kv_connector_handshake_metadata()

        # Partial wakes intentionally keep the remaining allocations asleep.
        # Resume scheduling only once all executor memory is resident again.
        fully_awake = not self.model_executor.is_sleeping
        if fully_awake:
            self.resume_scheduler()
        return fully_awake
```

`tags` 支持部分唤醒（`vllm/entrypoints/llm.py:908-916`）；`kv_cache` 回来时必须重做 connector 握手。

**暂停的三种模式。** `PauseMode` 是 `Literal["abort", "wait", "keep"]`
（`vllm/v1/engine/__init__.py:33`），映射到调度器的 `PauseState`
（`vllm/v1/core/sched/interface.py:24-35`）：

| mode | 调度器状态 | 在途请求 | 新请求 | 用途 |
|---|---|---|---|---|
| `abort` | `PAUSED_NEW` | 立刻 abort 并发 finish 输出 | 排队 | 默认，最快停下来 |
| `wait` | `PAUSED_NEW` | 继续 step 到排空 | 排队 | 换权重前让在途请求正常收尾 |
| `keep` | `PAUSED_ALL` | 冻结原地，恢复后继续 | 排队 | 短暂让出 GPU，请求不丢 |

`PAUSED_NEW` 允许已跑/holding 块的请求继续被调度，`PAUSED_ALL` 一个都不排。
`pause_generation` 比 `pause_scheduler` 多一层：它设 `reject_new_requests = mode != "keep"`
（`core.py:2555-2557`），所以 `abort`/`wait` 期间新请求收 503，`keep` 期间可以排队。

**reset_prefix_cache** 是薄封装，逻辑在 `scheduler.reset_prefix_cache(...)`
（`core.py:962-967`）：两个布尔量分别是"有在途请求时是否也允许清"与"是否连 KV connector 的
远端缓存一起清"。失败时返回 `False` 而不抛，`_reset_caches` 把它翻译成 `RuntimeError`
（`core.py:1020-1024`）——pause/sleep 路径上必须确保缓存真清了。

**shutdown 分四层。** ① `EngineCore.shutdown`（`core.py:913-929`）：清结构化输出后端 →
`executor.shutdown()` → `scheduler.shutdown()` → `gc.unfreeze()` →
`cleanup_dist_env_and_memory()`；`gc.unfreeze` 的注释解释了配对原因：不 unfreeze 时进程内
删除引擎（单测常见）会让权重无法回收。② `EngineCoreProc._handle_shutdown`
（`core.py:1953-1999`）：`shutdown_timeout == 0` 就 abort 在途请求并进入 `SHUTTING_DOWN`，
否则等 drain。③ `run_engine_core` 的 `finally`（`core.py:1813-1819`）负责恢复信号处理并调
`engine_core.shutdown()`。④ `MPClient.shutdown`（`core_client.py:827-839`）：先
`engine_manager.shutdown(timeout)`（SIGTERM，超时强杀，`utils.py:358-371`），再清后台资源。
进程死掉时前端能优雅地知道：引擎末尾向 output socket 发 `ENGINE_CORE_DEAD`
（`core.py:2155-2166`），`validate_alive` 把它翻译成 `EngineDeadError`；`linger`
（`core.py:2377`）就是为这条消息设的。

**checkpoint_state** 是唯一一个"给外部进程管理器用"的接口，`CheckpointState` 是五态机
（`vllm/v1/engine/__init__.py:43-60`）：

```text
RUNNING --prepare--> PREPARING --drain 完成--> PREPARED --restore--> RESTORING --> RUNNING
                          |                          |
                          +-------- 任一步失败 -------> FAILED
```

`checkpoint_prepare(mode="wait")` 的前置条件写在返回值里（`core.py:2564-2589`）：必须开了
`--enable-sleep-mode`、必须醒着，否则返回原因字符串而不是抛异常（`run_engine_core` 启动时会
把非空原因变成 `RuntimeError`，`core.py:1506-1509`）。PREPARING 期间调
`pause_generation(mode, clear_cache=False)` 排空请求，然后 `_finish_pause` 在 preparing 分支
里多做两件事：`release_kv_cache_memory()` 与 `collective_rpc("checkpoint_prepare")`。恢复是
逆操作：`collective_rpc("checkpoint_restore")` + `wake_up(["kv_cache"])`
（`core.py:2591-2606`）。关键设计：**prepare 成功 = 设备上没有会被快照破坏的东西**，所以它
复用 sleep 的"释放 KV cache"机制，也只能在 pause 完全结束后进 PREPARED。

## 八、启动顺序表

把 §二、§四 的流程按时间压成一张表，只保留**出问题时能定位卡点**的节点：

| # | 谁 | 做什么 | 代码坐标 | 失败表现 |
|---|---|---|---|---|
| 1 | 父进程 / supervisor | 定前端数量；多前端时先 `bind_engine_zmq_listeners` | `vllm/entrypoints/cli/serve.py:108-157`、`vllm/v1/engine/utils.py:1181-1203` | 参数冲突 `ValueError`；端口占用 → 启动即失败 |
| 2 | 每个 API server | 起 FastAPI 与 `AsyncLLM`，接管 listener，`launch_core_engines` fork 出 `DP` 个引擎 | `vllm/entrypoints/launchers/api_server/entry.py:69-104`、`vllm/v1/engine/utils.py:295-352` | fork 失败 → 清理已起进程 |
| 3 | 每个 engine core | 发 `HELLO`，收 `EngineHandshakeMetadata`，然后 `EngineCore.__init__` | `vllm/v1/engine/core.py:1631-1640`、`vllm/v1/engine/core.py:166-294` | 5 分钟无应答 → `RuntimeError`；初始化异常见 §二 末 |
| 4 | 每个 engine core | input 线程发 `EngineCoreReadyResponse`（注册路由 + 回传参数） | `vllm/v1/engine/core.py:2293-2298` | 前端拿不到参数，卡在第 5 行 |
| 5 | 每个 engine core | 握手 socket 发 `READY`（DP 带 config hash） | `vllm/v1/engine/core.py:1600-1622` | 前端等到 `VLLM_ENGINE_READY_TIMEOUT_S` 超时 |
| 6 | 每个 API server | 收齐 `READY` 后收 ready payload，起 `output_handler`，开始接 HTTP | `vllm/v1/engine/core_client.py:796-814`、`vllm/v1/engine/async_llm.py:883-978` | `TimeoutError`；或 SSE 一直挂着 |

第 4 与第 5 行的顺序容易看反：payload 先发、`READY` 后发，但前端**先**处理 `READY`（在
`launch_core_engines` 退出时）**后**收 payload（回到 `MPClient.__init__` 继续执行）。payload
在前端的 `ROUTER` 队列里等着，不会丢——这是 ZMQ 的排队语义，不是竞态。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/engine/core.py` | 3242 行 | `EngineCore`（构造 / `step` / `step_with_batch_queue` / sleep 与 pause）、`EngineCoreProc`（ZMQ 外壳、busy loop、握手）、`DPEngineCoreProc` 与 actor 变体 |
| `vllm/v1/engine/core_client.py` | 2271 行 | 三个 client 实现、`MPClient` 的 socket/握手/ready 处理、`DPLBAsyncMPClient` |
| `vllm/v1/engine/utils.py` | 1621 行 | 地址与 listener、`EngineHandshakeMetadata`、`CoreEngineProcManager`、`launch_core_engines`、`wait_for_engine_startup` |
| `vllm/v1/engine/async_llm.py` | 1579 行 | `AsyncLLM`：`add_request` / `generate` / `abort` / `output_handler` / 生命周期转发 |
| `vllm/v1/engine/coordinator.py` | 476 行 | `DPCoordinator` 进程与 `DPCoordinatorProc` 主循环 |
| `vllm/v1/engine/output_processor.py` | 1075 行 | `RequestState`、`OutputProcessor`、`RequestOutputCollector` |
| `vllm/v1/engine/__init__.py` | 425 行 | 消息结构、`EngineCoreRequestType`、`PauseMode`、`CheckpointState` |
| `vllm/config/vllm.py` | — | `max_concurrent_batches`：决定用不用 batch queue |
| `vllm/v1/utils.py` | 911 行 | `APIServerProcessManager`：listener 交接给前端子进程 |

## 常见误读

**误读 1：`EngineCoreProc` 在 `vllm/v1/engine/utils.py`。**
实际在 `vllm/v1/engine/core.py:1372`。`utils.py` 里是启动器（`CoreEngineProcManager`、
`launch_core_engines`）与握手对端（`wait_for_engine_startup`）。

**误读 2：`RequestState` / `request_tracker` 在 `async_llm.py` 里。**
实际 `RequestState` 在 `output_processor.py:185`，跟踪表是 `OutputProcessor.request_states`
（`output_processor.py:602`）。本版本没有名为 `request_tracker` 的对象。

**误读 3：`step_with_batch_queue` 只服务 pipeline parallelism。**
实际由 `max_concurrent_batches > 1` 触发（`vllm/config/vllm.py:655-662`），所以
`--async-scheduling`（默认深度 2）在 PP=1 时也会用批队列。判据是
`self.batch_queue is not None`（`core.py:274-276`）。

**误读 4：output socket 是广播。**
不是。每个 API server 各自 `PULL`，引擎按 `client_index` 选一条 `PUSH` 定向发送
（`core.py:2415-2418`）。真正广播的是 coordinator 的 `XPUB`。

**误读 5：abort 可以在 `update_from_output` 之后处理。**
能跑通但会白跑一步。代码把它放在前面（`core.py:731-733`），注释写明 "Before processing the
model output"。

## 自测

**1. 为什么 `Scheduler` 必须在 `_initialize_kv_caches` 之后构造？**
<details>
<summary>答案</summary>

构造参数里有 `kv_cache_config`（`core.py:205-213`），它决定有多少块、块多大，而准入判断直接
用这两个量；`kv_cache_config` 又依赖探测出来的可用显存（`core.py:342`），探测依赖 worker 就
绪。链条是 权重/分布式 → 探测 → 块数 → scheduler，任一环提前都会拿到 `None` 或错误容量。
</details>

**2. 为什么 abort 同时进 `input_queue` 和 `aborts_queue`？**
<details>
<summary>答案</summary>

`aborts_queue` 让执行期间到达的 abort 能在 `update_from_output` 之前被批量处理
（`core.py:731-733`、`core.py:903-911`）；`input_queue` 保证 abort 与 ADD 的相对顺序不丢，
避免请求泄漏。注释说明这样安全，因为调度器里的 abort 幂等（`core.py:2348-2353`）。
</details>

**3. 前端为什么必须先绑 socket 再 fork 引擎？**
<details>
<summary>答案</summary>

引擎构造期就要 `HELLO` 并拿到自己要连的地址，而地址只在 `bind()` 后才确定（`tcp://host:0`
的端口由内核分配）。多 API server 时更极端：引擎开始握手时 API server 进程可能还没起，所以由
supervisor 先 `bind_engine_zmq_listeners` 再把 fd 传进子进程（`utils.py:1181-1203`、
`vllm/v1/utils.py:228-257`）。副作用：多机部署下地址必须可路由，所以 `client_local_only` 为
假时不能用 IPC。
</details>

**4. `EngineCoreReadyResponse` 与 `READY` 有什么区别，为什么两条都要？**
<details>
<summary>答案</summary>

`READY` 走握手 socket，是给启动器的状态信号，带 `parallel_config_hash` 供 DP 一致性校验；
`EngineCoreReadyResponse` 走 input socket，是给客户端的数据（`max_model_len`、
`num_gpu_blocks`、coordinator 地址等），并承担"让前端 ROUTER 建立路由"的作用
（`core.py:2293-2298` 的注释）。前者控制面，后者数据面加注册。
</details>

**5. 客户端断连时 abort 怎么被触发？**
<details>
<summary>答案</summary>

ASGI 层取消 `generate()` 任务 → 生成器抛 `CancelledError`；或生成器被 GC → 抛
`GeneratorExit`。两者被同一个 except 接住，调 `self.abort(request_id, internal=True)`
（`async_llm.py:834-839`）。abort 内部先清 `OutputProcessor` 状态并塞一条 ABORT 输出，再发
`abort_requests_async` 给引擎。
</details>

**6. `sleep(level=2)` 之后 `wake_up(["kv_cache"])` 能恢复服务吗？**
<details>
<summary>答案</summary>

不能。`wake_up` 只在所有 executor 内存都回来时才 `resume_scheduler`
（`core.py:1206-1208`）。level 2 丢掉了模型参数，只唤醒 `kv_cache` 时
`model_executor.is_sleeping` 仍为真，返回 `False`，调度器保持暂停。需要无 tags 的
`wake_up()` 把权重与 KV 都拉回来。
</details>

**7. DP>1 时某个 rank 没有请求，为什么还要跑 dummy batch？**
<details>
<summary>答案</summary>

MoE 的 expert 并行要求所有 rank 同时参与同一次 all-to-all，缺一个就挂住。所以
`DPEngineCoreProc.run_busy_loop` 在"本地没跑模型但全局仍 running"时执行
`execute_dummy_batch()`（`core.py:2882-2891`），并用 `_has_global_unfinished_reqs` 的
all-reduce 判断全局状态（`core.py:2933-2954`）。非 MoE 不需要，那些 rank 被
`reconfigure_for_independent_dp_rank()` 改成独立的 DP=1 引擎。
</details>

## 延伸阅读

- `docs/design/multiprocessing.md`：多进程启动方式与 `VLLM_WORKER_MULTIPROC_METHOD`，理解
  fork 行为的背景。
- `vllm/v1/engine/core.py` 的类与方法 docstring：本章没展开的 `profile`、elastic EP、actor 变体。
- ZMQ 官方指南（ROUTER/DEALER 与 identity 那一章）：理解"为什么第一帧是 identity"与
  `linger` 的作用。
