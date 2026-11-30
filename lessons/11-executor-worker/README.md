# 第 11 章：Executor、Worker 与分布式并行

[第 7 章](../07-engine-core/README.md) 里 `EngineCore.step()` 只有一行真正干活：
`self.model_executor.execute_model(scheduler_output, non_block=True)`
（`vllm/v1/engine/core.py:723`）。上一章（[第 10 章](../10-output-processing/README.md)）处理
这行的**返回值**，本章处理这行**本身**：它怎么把一份调度结果送到所有 GPU、怎么把结果收回来、
坏了怎么办。

三个容易混淆的层次要先分开。**Executor** 是 engine core 进程里的一个对象，负责"把一次方法调用
发到所有 worker 并收结果"，它自己不算模型。**Worker** 是每张 GPU 一个进程（或线程），持有模型
权重、KV cache 和 model runner。**`parallel_state`** 是每个 worker 进程内部的全局单例，管理
TP/PP/DP/EP 的进程组与通信器。三者不是包含关系：executor 与 worker 之间是 RPC，worker 与
进程组之间是同进程调用。

第二个要建立的认知是：**单卡也走这一整套**。`UniProcExecutor` 仍然构造一个
`WorkerWrapperBase`、仍然 `init_device()`、仍然初始化 `torch.distributed`（用 file store），
因为 `GroupCoordinator` 假设默认进程组一定存在。所以"调试单卡"和"调试 8 卡"读的是同一条路径，
差别只在 executor 实现。

第三个认知关于失败：worker 崩溃的检测有**三层**——进程 sentinel 监视、RPC 超时、watchdog
喂狗；但没有一层会恢复。vLLM 的选择是"尽快失败并让整个引擎一起死"，因为一个 rank 的 KV
cache 与另一个 rank 的权重分片已经不同步，继续跑只会产出错误结果。恢复能力在弹性 EP /
故障容错（第 19 章）里另做，不在这一层。

## 本课定位

### 你将学会

- 说清 `Executor` 的每个方法由谁调用、返回什么，以及它和 worker 方法的对应关系。
- 对比 `UniProcExecutor` / `MultiprocExecutor` / `RayExecutorV2` 的通信方式与适用场景。
- 复述 `MultiprocExecutor` 的启动握手（ready pipe、death pipe、MessageQueue）与 `collective_rpc` 的收发两端。
- 说出 `SchedulerOutput` 为什么用共享内存广播、`ModelRunnerOutput` 为什么只从一个 rank 回。
- 按顺序背出 `GPUWorker` 的生命周期，并解释 `profile_run` 为什么要跑一次假 forward。
- 从 rank 布局公式推出某个世界坐标的 TP/PP/DP rank，说出各并行组的初始化顺序。
- 分辨 custom all-reduce / pynccl / 对称内存各自在什么条件下才会被创建。
- 描述 worker 崩溃后错误如何一路冒泡成 `EngineDeadError`。

### 前置知识

- [第 2 章 架构亮点](../02-architecture-highlights/README.md)：为什么拆成三类进程。
- [第 7 章 EngineCore 进程模型](../07-engine-core/README.md)：`step()`、`core_client`、DP 协调。
- [第 8 章 调度器](../08-scheduler/README.md)：`SchedulerOutput` 里装了什么。
- [第 9 章 KV cache](../09-kv-cache/README.md)：`KVCacheConfig` 从哪来、为什么由 worker 建显存。

### 本章不深入

- `GPUModelRunner.execute_model` 内部（`InputBatch`、attention metadata、CUDA Graph）→ [第 12 章](../12-model-runner/README.md)。
- TP 的权重切分细节与 `LinearBase` 家族 → [第 15 章](../15-model-layers/README.md)。
- attention 后端与 kernel → 第 13 章；编译与图捕获 → 第 14 章。
- 弹性 EP、checkpoint executor、worker sentinel 的容错协议 → 第 19 章。
- 指标与 profiling 工具 → 第 20 章；本章只讲"为什么跑假 forward"。

## 术语先行

基础词（rank / world size / 集合通信 / NCCL / 共享内存 / RPC）本章一次讲清；更泛的并行与推理
术语见 [术语表](../../notes/glossary.md)。

| 术语 | 英文 | 一句话解释 | 源码落点 |
|---|---|---|---|
| RPC | remote procedure call | 把"方法名 + 参数"序列化到另一个进程执行，再等结果回来；跨进程没有函数调用，只有它 | `vllm/v1/executor/multiproc_executor.py:1200` |
| rank | rank | 进程在分布式组里的编号；`rank` 是全局编号，`local_rank` 是本机设备序号 | `vllm/distributed/parallel_state.py:469-475` |
| world size | world size | 一次集合通信有多少个参与者；`ParallelConfig.world_size` = TP×PP×PCP（不含 DP） | `vllm/config/parallel.py:542-543` |
| 集合通信 | collective | 一组进程共同参与的通信原语：all-reduce / all-gather / reduce-scatter / send-recv | `vllm/distributed/parallel_state.py:730-845` |
| NCCL | NCCL | NVIDIA 的 GPU 间通信库，`torch.distributed` 的 device 后端就是它（AMD 上是 RCCL） | `vllm/distributed/parallel_state.py:503-508` |
| 共享内存环形缓冲 | `ShmRingBuffer` | 同机进程共享的一段环形队列，写一次、多个读者各读一份，不产生多份拷贝 | `vllm/distributed/device_communicators/shm_broadcast.py:526` |
| executor | executor | engine core 进程里的对象，负责把方法调用分发到所有 worker | `vllm/v1/executor/abstract.py:56` |
| 集合 RPC | collective RPC | "对所有 worker 调同一个方法"的统一接口 | `vllm/v1/executor/abstract.py:239` |
| worker | worker | 每张 GPU 一个执行体，持权重、KV cache、model runner | `vllm/v1/worker/worker_base.py:51` |
| 广播队列 | `MessageQueue` | 共享内存环形缓冲 + ZMQ 发布订阅，一对多广播 | `vllm/distributed/device_communicators/shm_broadcast.py:498` |
| 响应队列 | response mq | 每个 worker 一条，回传 RPC 结果（含异常） | `vllm/v1/executor/multiproc_executor.py:760` |
| 进程组 | process group | `torch.distributed` 的通信域，一个并行维度一组 | `vllm/distributed/parallel_state.py:427` |
| 设备通信器 | device communicator | 进程组之上的高速集合通信实现（custom all-reduce 等） | `vllm/distributed/device_communicators/cuda_communicator.py:35` |
| 输出 rank | output rank | 唯一回传 `ModelRunnerOutput` 的 rank（最后一个 PP stage 的 TP 0） | `vllm/v1/executor/multiproc_executor.py:684` |
| 显存剖析 | profile run | 用假输入跑一次 forward，测出模型运行期显存峰值 | `vllm/v1/worker/gpu_worker.py:740` |

## 一、三层接缝：谁调谁

先回答一个必须先问的问题：**为什么不能一个进程跑完所有 GPU？** 三个理由都不是"工程洁癖"。

1. **GIL 与 Python 开销**。每步 forward 之前有大量 Python 侧的准备工作（拼 metadata、算
   slot、launch kernel）。同一个解释器里跑多个 GPU，这些工作互相排队；分成进程才能真正并行。
2. **崩溃隔离**。一次非法访存或 OOM 会带走整个进程。8 卡放一个进程里，一张卡出错就同时丢掉
   8 张卡上正在跑的活；一卡一进程时，坏的那份被 executor 杀掉，其余进程还能被体面收尾。
3. **显存记账**。谁占了显存要能归因到"哪个逻辑执行体"。一进程一卡，`MemorySnapshot`
   （6.2）测的就是这一张卡的账；混在一起则无法判断是谁把水位顶上去了。

一旦一卡一进程，"让 8 个进程做同一件事"就变成**跨进程协作**：没有函数调用，只能把"方法名 +
参数"序列化过去、再等结果回来——这就是 RPC。但每步都要传的 `SchedulerOutput` 又太大，
于是拆成两条路：

- **数据面**：每步都走的通路——调度结果下行（一份广播给所有 rank）、模型输出上行（只从
  output rank 回）。走共享内存广播，不逐进程序列化。
- **控制面**：启动、生命周期、健康检查、KV 规划这些低频操作，走逐 worker 的 RPC。

代价是没有恢复：一个 rank 的 KV 分片已经和别人的权重分片不同步，唯一安全的做法是整体失败
（第九节）。

这些结论在进程图上长什么样：

```text
  ┌─ 进程：API server ──────────────────────────────────────────────┐
  │  AsyncLLM ── ZMQ ──►                                            │
  └─────────────────────────────────────────────────────────────────┘
  ┌─ 进程：EngineCore（每 DP rank 一个）────────────────────────────┐
  │  Scheduler ──► EngineCore.step() ──► Executor（进程内对象）      │
  │                 scheduler_output      UniProc：同进程直调        │
  │                                       Multiproc：shm 广播 + mq  │
  └────────────────────────────┬────────────────────────────────────┘
                               │ 跨进程
        ┌──────────┬───────────┴──────┬──────────┐
        ▼          ▼                  ▼          ▼
   ┌────────┐ ┌────────┐        ┌────────┐ ┌────────┐
   │ rank0  │ │ rank1  │        │ rank2  │ │ rank3  │
   │TP0/PP0 │ │TP1/PP0 │        │TP0/PP1 │ │TP1/PP1 │
   │        │ │        │        │        │ │ output │
   └────────┘ └────────┘        └────────┘ └────────┘
   权重分片 + KV cache + model runner（每个 worker 内部还有 parallel_state）
```

三个事实从图里直接读出：

1. **executor 在 engine core 进程里**：`EngineCore.__init__` 造它，`step()` 用它，`shutdown()` 关它。
2. **worker 之间不通过 executor 通信**：TP 的 all-reduce 由 worker 内部的 `GroupCoordinator`
   直接发 NCCL，数据面与控制面完全分离。
3. **一次 step 只有两个方向的数据**：`SchedulerOutput` 下行（一对多）、`ModelRunnerOutput`
   上行（一对一），其余全归控制面。

按这两条路分，`Executor` 的公开接口也只有两类。数据面只有两个方法：

| 方法 | 谁调用 | 干什么 | 返回 |
|---|---|---|---|
| `execute_model(scheduler_output, non_block)` | `EngineCore.step` / `step_with_batch_queue` | 让所有 worker 跑一次 forward | `ModelRunnerOutput` 或 `Future`（非 output rank 返回 `None`） |
| `sample_tokens(grammar_output, non_block)` | 同上，仅在 `execute_model` 返回 `None` 时 | 补一次采样（结构化输出需要先算 bitmask） | `ModelRunnerOutput` 或 `Future` |

控制面是一长串 `collective_rpc` 包装。下表按初始化顺序排列，也是 6.2 的骨架：

| executor 方法 | worker 侧方法 | 时点 |
|---|---|---|
| `initialize_from_config(kv_cache_configs)` | `initialize_from_config` | KV cache 规划完成后，每个 worker 拿自己那份 `KVCacheConfig` |
| `get_kv_cache_layer_configs()` | `get_kv_cache_layer_configs` | 规划前，收集每层 KV spec |
| `determine_available_memory()` | `determine_available_memory` | 规划前，返回可给 KV cache 的字节数 |
| `compile_or_warm_up_model()` | `compile_or_warm_up_model` | KV cache 分配后，编译/构图/预热 |
| `sleep` / `wake_up` / `discard` | 同名 | 运行期，释放/恢复显存 |
| `shutdown()` | `shutdown` | 退出 |

`Executor.get_class`（`vllm/v1/executor/abstract.py:66-106`）按
`parallel_config.distributed_executor_backend` 分派：`ray` → `RayExecutorV2`、`mp` →
`MultiprocExecutor`、`uni` → `UniProcExecutor`、`external_launcher` →
`ExecutorWithExternalLauncher`，也接受直接传 `Executor` 子类。这个字段在
`VllmConfig.__post_init__` 里已被补成确定值（71 行注释）。

## 二、Executor 抽象：把"一次调用"抽象出来

`vllm/v1/executor/abstract.py:291-317`

```python
    def execute_model(
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        output = self.collective_rpc(  # type: ignore[call-overload]
            "execute_model", args=(scheduler_output,), non_block=non_block
        )
        return output[0]

    # … sample_tokens 同形 …

    def sample_tokens(
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        output = self.collective_rpc(  # type: ignore[call-overload]
            "sample_tokens", args=(grammar_output,), non_block=non_block
        )
        return output[0]
```

`output[0]` 是本章第一个"看似随意、其实有契约"的写法：`collective_rpc` 默认语义是"每个
worker 一个结果"，而数据面在 `MultiprocExecutor` 里传
`unique_reply_rank=self.output_rank`（`vllm/v1/executor/multiproc_executor.py:434-442`），
列表里恰好只有一项；`UniProcExecutor` 用 `single_value=True` 达到同样效果。

`non_block` 的语义贯穿整条链路：`True` 时返回 `Future`，让 engine core 在等 GPU 的同时处理
新请求（第 7 章的 `_handle_inputs_while_waiting`）。这是 V1 用异步调度重叠 CPU/GPU 的基础。

`WorkerBase.execute_model` 的 docstring 把另一半契约写清楚了
（`vllm/v1/worker/worker_base.py:227-242`）："If this method returns None, sample_tokens should
be called immediately after to obtain the ModelRunnerOutput."。返回 `None` 的两种情况：这个
rank 不是 output rank（PP 中间 stage），或者采样被推迟到 `sample_tokens`。

`collective_rpc` 的 docstring 还有一条容易被忽略的约束
（`vllm/v1/executor/abstract.py:267-270`）："It is recommended to use this API to only pass
control messages, and set up data-plane communication to pass data."——它被设计成控制面通道；
`execute_model` 虽然走同一入口，参数在 `MultiprocExecutor` 里走的是共享内存广播而非逐份序列化。

## 三、UniProcExecutor：同进程直调

单卡，或者 **SPMD 部署**（Single Program Multiple Data：每个进程跑一个完整引擎副本，靠外部
启动器拼起来）用 `UniProcExecutor`。它的初始化只有十几行
（`vllm/v1/executor/uniproc_executor.py:52-75`）：

```python
    def _init_executor(self) -> None:
        """Initialize the worker and load the model."""
        self.driver_worker = WorkerWrapperBase(rpc_rank=0)
        distributed_init_method, rank, local_rank = self._distributed_args()
        kwargs = dict(
            vllm_config=self.vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=True,
            shared_worker_lock=Lock(),
        )
        # …
        self.driver_worker.init_worker(all_kwargs=[kwargs])
        self.driver_worker.init_device()
        # …
        self.driver_worker.load_model()
```

`_distributed_args`（同文件 77-88 行）在没有 AITER 需求时用 `get_file_store_init_method()`
——一个基于文件的 rendezvous，`rank=0`、`local_rank` 取自 `device_config.device` 的序号。
**单卡也要初始化分布式**，因为 `GroupCoordinator` 的构造依赖
`torch.distributed.is_initialized()`（`vllm/distributed/parallel_state.py:2166`），而
`init_device` 里会调 `init_worker_distributed_environment`。

`collective_rpc` 就是一次 Python 调用（`vllm/v1/executor/uniproc_executor.py:90-117`）：非
阻塞模式走 `run_method(self.driver_worker, method, args, kwargs)` 并把结果包成
`[result]`（或 `single_value` 时裸返回）；`non_block=True` 时包成 `Future`，若是
`AsyncModelRunnerOutput`（异步调度的产物，device→host 拷贝推迟到别处）则返回
`AsyncOutputFuture`，`result()` 时才阻塞。`run_method` 支持两种 `method`：字符串（按名字取
属性）或可调用对象（用 `self` 调用）。

`UniProcExecutor.check_health()` 是空实现，注释直说 "UniProcExecutor will always be healthy
as long as it's running"——没有独立进程可死，进程死即引擎死。

## 四、MultiprocExecutor：共享内存广播 + 进程内 RPC

### 4.1 启动：四条通道

`MultiprocExecutor._init_executor`（`vllm/v1/executor/multiproc_executor.py:157-315`）按顺序做
八件事：第 3、4 件建通道，1、2、5—8 分别是生命周期钩子、前置校验、握手与监视。

1. `weakref.finalize(self, self.shutdown)`：对象被回收时确保 worker 被杀（160 行）。
2. 校验 `world_size == tp × pp × pcp`（164-170 行）；`pcp` 是 prefill context parallel。
3. 建**广播队列**并 `export_handle()` 拿到可跨进程传递的句柄（203-210 行）。
4. 逐个 `make_worker_process`：每进程一对 pipe（ready + death）+
   `context.Process(target=WorkerProc.worker_main, daemon=True)`（848-898 行）。
5. `wait_for_ready`：父进程 `multiprocessing.connection.wait` 所有 ready pipe，收到
   `{"status": "READY", "handle": …, "peer_response_handles": …}` 才算就绪（921-957 行）。
6. 收集 `response_mqs`：本地 rank 用 worker 传回的 handle 重建，远端用 driver worker 的 peer
   handles（275-288 行）。
7. `wait_until_ready()` 双向握手（294-298 行），注释警告 "Will deadlock if re-ordered"。
8. `start_worker_monitor()` 起监视线程（272-273 行）。

`MessageQueue`（`vllm/distributed/device_communicators/shm_broadcast.py:522-547`）由
`ShmRingBuffer` + 一个 XPUB socket 组成：本地读者读共享内存、靠 socket 收通知，远端走 TCP。
同机 8 个 worker 读同一份内存，不产生 8 次拷贝。

### 4.2 `collective_rpc`：发一次、收一个

核心只有几行（`vllm/v1/executor/multiproc_executor.py:513-521`）：

```python
        if isinstance(method, str):
            send_method = method
        else:
            send_method = cloudpickle.dumps(method, protocol=pickle.HIGHEST_PROTOCOL)
        self.rpc_broadcast_mq.enqueue((send_method, args, kwargs, output_rank))

        response_mqs: Sequence[MessageQueue] = self.response_mqs
        if output_rank is not None:
            response_mqs = (response_mqs[output_rank],)
```

四元组 `(method, args, kwargs, output_rank)` 被广播给**所有** worker；`output_rank` 决定
"谁负责回话"。`get_response()`（523-575 行）只从 `response_mqs` 收，并且区分三种状态：
`SUCCESS`、`FAILURE`、`FAILURE_WITH_KV_OUTPUT`。后两者默认直接抛
`RuntimeError("Worker failed with ...")`；只有开了 `enable_fault_tolerance` 才容忍并把 KV
connector 的输出先存起来（536-554 行）。

超时由 `deadline` 控制，`execute_model` 传的是
`envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`（默认 300 秒，`vllm/envs.py:271`）。超时抛
`TimeoutError(f"RPC call to {method} timed out.")`（533-534 行）。

### 4.3 worker 侧：一个死循环

`WorkerProc.worker_busy_loop`（`vllm/v1/executor/multiproc_executor.py:1191-1198`）：

```python
    def worker_busy_loop(self):
        """Main busy loop for Multiprocessing Workers."""
        assert self.rpc_broadcast_mq is not None
        while True:
            with get_watch_dog().disable():
                rpc_request = self.rpc_broadcast_mq.dequeue(indefinite=True)
            self._execute_worker_rpc(rpc_request)
            del rpc_request
```

两处细节：`dequeue` 期间**关掉看门狗**（空闲等指令不是卡死）；`del rpc_request` 是为了尽快
释放上一轮参数占用的共享内存槽位。

`_execute_worker_rpc`（1200-1230 行）做四件事：解析 method（字符串或 cloudpickle 反序列化）、
`watchdog.feed()`、调用、按 `output_rank` 决定是否回话；异常被 `add_note(traceback)` 后交给
`handle_output`，由 `enqueue_output` 转成 `(FAILURE, str(e))` 发回（1133-1162 行）。
**注意异常是以字符串回传的**，完整栈只在 worker 侧的日志里——这是排查多进程问题时要记得的：
去 worker 日志里找 stack trace，父进程只有一行 `Worker failed with error '...'`。

### 4.4 为什么这样设计

`SchedulerOutput` 每步一份、可能几十 KB，广播给 8 个 rank。若每个 rank 都 pickle 一份，
engine core 的序列化开销就变成 8 倍；共享内存广播把"写一次、读多次"变成现实，代价是环形缓冲
的槽位必须等**所有**读者读完才能被覆写。`max_chunks=10` 就是"写者最多领先最慢读者 10 步"：没
超标时写者不阻塞，一旦写满就阻塞等最慢的那个——它既是缓冲深度、也是这个系统默认背压。`del
rpc_request` 则是让**本进程**的读指针尽快前移，把自己这个读者从"最慢"里摘出去。

反过来 `ModelRunnerOutput` 只从 output rank 回：TP 组内每个 rank 采样结果相同（由
`GroupCoordinator` 保证，见第 12 章），PP 只有最后一个 stage 有输出。`_get_output_rank`
（684-698 行）的公式是 `world_size - tp_size × pcp_size`，注释给了 TP=8/PP=4 的算例。

## 五、Ray executor：换个进程管理器，不换协议

`RayExecutorV2` 继承 `MultiprocExecutor`（`vllm/v1/executor/ray_executor_v2.py:239-250`）：

```python
class RayExecutorV2(MultiprocExecutor):
    """Ray-based distributed executor using MessageQueue communication.

    Inherits from MultiprocExecutor to reuse the MQ-based control plane
    and NCCL data plane. Workers are Ray actors.
    # …（docstring 后还有两句，说明异步调度为何对 Ray 尤其重要）
```

关键就在 docstring 里：**控制面还是那套 MessageQueue，只是 worker 从
`multiprocessing.Process` 换成了 Ray actor**，于是第 4.2 节的广播/回传机制一字不改，
`collective_rpc` 直接复用父类。

差异只在"进程怎么起、GPU 怎么分"（`_init_executor`，284-485 行）：拿 placement group → 按
bundle 排 rank → 建广播 MQ（driver 节点共享内存、其余 TCP）→ 起 `RayWorkerProc` actor（延迟
初始化）→ **由 Ray 解析每个 actor 的物理 GPU id** → `initialize_worker(...,
assigned_physical_gpu_ids=...)` → 收 response MQ 句柄 → `run()` → `wait_until_ready()`。

GPU 那一步值得留意：executor 把"逻辑 rank → 物理 GPU id"的映射显式传下去，且**不改
`CUDA_VISIBLE_DEVICES`**，这样同一节点上可以并存多个 vLLM 实例而互不知道对方占了哪些卡。

健康监视也不同：`start_worker_monitor`（487-503 行）不等 `proc.sentinel`，而是 `ray.wait()`
那组 `run()` 的 ObjectRef——actor 死了 ref 就完成（带异常）。

## 六、Worker 生命周期

### 6.1 `WorkerBase` 与 `WorkerWrapperBase`

`WorkerBase`（`vllm/v1/worker/worker_base.py:51-263`）几乎全是 `NotImplementedError`，方法分
四组：设备（`init_device`、`synchronize_device`）、模型（`load_model`、`get_model`、
`compile_or_warm_up_model`）、执行（`execute_model`、`sample_tokens`）、内存
（`determine_available_memory`、`sleep`/`wake_up`/`discard`）。

`WorkerWrapperBase`（266-419 行）负责"按配置里的类名字符串实例化真正的 worker"。理由是子进程
要重新 import，所以 worker 类必须放在可导入的独立模块里（347-349 行直接拒绝传类对象）。它还
做三件杂事：注入 `worker_extension_cls`（动态加到 `__bases__` 上，让扩展方法能被
`collective_rpc` 按名字调用，351-378 行）；在 `set_current_vllm_config(...)` 上下文里构造
worker（392-394 行），否则 `init_device` 期间拿不到全局配置；`__getattr__` 透传（418-419 行），
所以 executor 直接 `worker.init_device()` 看起来像调 wrapper，实际调的是真 worker。

`rpc_rank` 与 `global_rank` 的区分（274-289 行）是个容易踩的坑：一个 executor 内的编号叫
`rpc_rank`，分布式组里的编号叫 `global_rank`。源码注释举的例子正是 SPMD：TP=2 时用
`torchrun` 起两个进程，每个进程一个 `UniProcExecutor` + 一个 worker，两个 worker 的
`rpc_rank` 都是 0，而 `global_rank` 分别是 0 和 1。

这层拼接由 `ExecutorWithExternalLauncher` 完成（`vllm/v1/executor/uniproc_executor.py:161-197`）：
它不自己起进程，而是从环境变量读 `RANK` / `LOCAL_RANK` / `MASTER_ADDR` / `MASTER_PORT`，
把 rendezvous 交给 `init_method="env://"`——**谁负责会合由外部启动器决定**，vLLM 只负责按环境
变量加入。它连 `determine_available_memory` 都要额外做一次跨 rank 的 `MIN` 归约
（`uniproc_executor.py:199-207`），因为每个引擎只看得见自己那张卡。

### 6.2 `GPUWorker` 的生命周期

```text
  __init__                  保存 config，不碰设备
  init_device               ① 绑定 device ② init 分布式 ③ 预热 cuBLAS ④ 显存快照
                            ⑤ 建 workspace + model_runner
  load_model                把权重搬上 GPU（"weights" 内存池上下文）
  determine_available_memory 跑 profile_run 测峰值 → 可用 KV 字节数
  initialize_from_config    按 KVCacheConfig 建 KV 张量
  compile_or_warm_up_model  编译、图捕获、按 capture size 预热
  execute_model / sample_tokens   ← 稳态循环
  shutdown                  释放 connector、unfreeze GC、销毁进程组
```

**`init_device` 的顺序是有讲究的**（`vllm/v1/worker/gpu_worker.py:549-559`）：

```python
            # Initialize the distributed environment BEFORE taking
            # memory snapshot
            # This ensures NCCL buffers are allocated before we measure
            # available memory
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                current_platform.dist_backend,
            )
```

NCCL 通信器会占几百 MB。先测显存再建通信器，这部分会被算进"可用 KV cache"，实际分配时直接
OOM。紧跟着还有一段手动预热 `torch.mm` 与 `F.linear` 的代码（580-583 行）：cuBLAS 的 handle
内存不经过 torch allocator、无法被 `empty_cache()` 回收，必须在快照前创建好。这类"先付账再
记账"的顺序在显存管理代码里反复出现。

接着 `MemorySnapshot(device)` 记录初始空闲显存，`request_memory(...)`
（`vllm/v1/worker/utils.py:792`）按 `gpu_memory_utilization` 算出 `requested_memory`。

**先把"图捕获"这个词说清**：CUDA Graph 是把一段 kernel 序列（连同参数地址）录成一张图，
之后 `replay` 一次就重放整段，不再逐个 kernel 经过 Python 与 launch 开销——代价是**地址与形状
必须固定**。本章只用到它的两个后果：显存要额外留一块（`cudagraph_estimate`），以及 batch 形状
必须被 padding 成固定值（8.3）。机制见 [第 14 章](../14-compile-cudagraph/README.md)。

**`determine_available_memory` 为什么要跑假 forward**（740-908 行）：

```python
        with (
            memory_profiling(
                self.init_snapshot,
                weights_memory=int(self.model_runner.model_memory_usage),
            ) as profile_result,
            # …（分配器 split 上限，防止小分配把大块钉住）
            set_current_vllm_config(self.vllm_config),
        ):
            self.model_runner.profile_run(randomize_inputs=self.randomize_dummy_inputs)
```

原因有三个。一，**激活峰值只有跑起来才知道**：一次 forward 的临时张量大小取决于 batch
形状、attention 实现、MoE 路由，静态算不准。二，**首次调用会触发一次性分配**：kernel
autotune、workspace 增长、cuBLAS handle，不跑一次就会在真实请求到来时 OOM。三，**编译也
在这里发生**：注释说即使指定 `kv_cache_memory_bytes` 跳过剖析，`profile_run` 仍要跑，
"which compiles the model for max_num_batched_tokens"（755-761 行）。

最终公式（843-847 行）：
`available_kv_cache_memory_bytes = requested_memory - non_kv_cache_memory - cudagraph_estimate`。
`non_kv_cache_memory` 是 profiling 测到的"权重 + 峰值激活 + 一次性开销"，
`cudagraph_estimate` 是另一次独立测量的图捕获开销（`profile_cudagraph_memory`，813-814 行）。

**`initialize_from_config`** 把 `KVCacheConfig` 变成真实显存（954-1031 行）：写回
`cache_config.num_gpu_blocks` → `ensure_kv_transfer_initialized`（connector 必须早于 KV 张量）
→ `model_runner.initialize_kv_cache(...)`。配置怎么算出来是 [第 9 章](../09-kv-cache/README.md)
的事，这里只负责执行。

**`compile_or_warm_up_model`** 返回 `CompilationTimes`（
`vllm/v1/worker/worker_base.py:43-48`）：语言模型与 encoder 各自的编译耗时，外加可扩展 KV
cache 场景下测到的块数。executor 把各 worker 的值取 `max` 回填到配置里
（`vllm/v1/executor/abstract.py:136-152`），因为 TP>1 时编译发生在 worker 进程，主进程的配置
从来没被更新过。

**`execute_model` 在 PP 下的样子**（`vllm/v1/worker/gpu_worker.py:1527-1546`）：

```python
        intermediate_tensors = None
        forward_pass = scheduler_output.total_num_scheduled_tokens > 0
        if forward_pass and self._pp_transport and not get_pp_group().is_first_rank:
            intermediate_tensors = self._pp_transport.recv(get_pp_group())
        elif forward_pass and not get_pp_group().is_first_rank:
            tensor_dict, comm_handles, comm_postprocess = (
                get_pp_group().irecv_tensor_dict(
                    all_gather_group=get_tp_group(),
                )
            )
```

非首个 stage 先**收**上一段的中间张量，再跑自己那几层；跑完如果是 `IntermediateTensors`
就发给下一段，否则返回 `ModelRunnerOutput`（1559-1580 行）。`all_gather_group=get_tp_group()`
说明 PP 的传输是"每个 TP 组只发一份、组内再 all-gather"，省带宽。

## 七、`parallel_state`：rank 布局与组初始化

### 7.1 两种 world size

`ParallelConfig.world_size` 是 **TP×PP×PCP**，也就是"每个 DP rank 的进程数"，直接决定
executor 起多少个 worker（`vllm/config/parallel.py:542-543` 的注释：
"world_size is TPxPP, it affects the number of workers we create"）。
`world_size_across_dp` 才是全局进程数（`vllm/config/parallel.py:830-833`）。

### 7.2 rank 布局公式

`vllm/distributed/parallel_state.py:2201-2216`

```python
    # the layout order is: ExternalDP x DP x PP x PCP x TP
    # ExternalDP is the data parallel group that is not part of the model,
    # every dp rank can generate independently (in verl integration).
    # DP is the data parallel group that is part of the model,
    # all the ranks in the same DP group should generate simultaneously,
    # i.e. the `generate` call in the same DP group should be called together,
    # otherwise it will cause deadlock.
    # to get group_ranks for each dimension, transpose that dimension to the
    # last dimension, then reshape to 2D, then unbind the last dimension
    all_ranks = torch.arange(world_size).reshape(
        -1,
        data_parallel_size,
        pipeline_model_parallel_size,
        prefill_context_model_parallel_size,
        tensor_model_parallel_size,
    )  # noqa
```

五行 reshape 加一次 `transpose` 就定义了一切。第一维是 **ExternalDP**——"不属于模型的 DP"，
通常是 verl 这类强化学习框架把多个独立引擎拼在一起时才 > 1，普通部署恒为 1。举例 TP=2、PP=2、
DP=2、共 8 个进程：

```text
  all_ranks 形状 = [ExternalDP=1, DP=2, PP=2, PCP=1, TP=2]，TP 维变得最快
     dp0.pp0: rank 0(tp0) 1(tp1)      dp0.pp1: rank 2(tp0) 3(tp1)
     dp1.pp0: rank 4(tp0) 5(tp1)      dp1.pp1: rank 6(tp0) 7(tp1)
  TP 组（相邻 2 个）  [0,1] [2,3] [4,5] [6,7]
  PP 组（跨 PP 维）   [0,2] [1,3] [4,6] [5,7]
  DP 组（跨 DP 维）   [0,4] [1,5] [2,6] [3,7]
```

`local_rank` 与 `rank` 的区别：`rank` 是全局编号（上面那个 0..7），`local_rank` 是**本机**的
设备序号（0..local_world_size-1）。`GroupCoordinator` 用 `local_rank` 决定 `self.device`
（`vllm/distributed/parallel_state.py:534-550`），用 `rank` 决定自己在组里的位置
（`ranks.index(self.rank)`）；跨机部署时两者不相等，这就是"不能混用"的唯一原因。

### 7.3 组初始化顺序

`initialize_model_parallel`（`vllm/distributed/parallel_state.py:2131-2474`）按固定顺序建组，
每个 `assert _XXX is None` 保证只初始化一次：

| 顺序 | 组 | 全局变量 | 何时非空 |
|---|---|---|---|
| 1 | TP | `_TP` | 总是 |
| 2 | ETP（engram TP） | `_ETP` | 与 TP 同尺寸时直接复用 `_TP` |
| 3 | Engram DP | `_ENGRAM_DP` | 只有特定模型（`DeepseekV41ForCausalLM` / `Qwen4Exp*`）且尺寸在 1 与 DP 之间 |
| 4 | DCP（decode context） | `_DCP` | 总是建，尺寸默认 1 |
| 5 | PCP（prefill context） | `_PCP` | 总是建 |
| 6 | PP | `_PP` | 总是建 |
| 7 | PP 单 stage | `_PP_SINGLE_STAGE` | 仅 `pp_size > 1` |
| 8 | DP | `_DP` | 总是建 |
| 9 | EP | `_EP` | 仅 MoE 模型 |
| 10 | EPLB | `_EPLB` | 仅 MoE + `enable_eplb` |

TP 排第一不是随意的：TP 组是唯一带 `use_message_queue_broadcaster=True` 的组（2226-2233 行），
这个广播队列后面很多地方要用。

### 7.4 `GroupCoordinator`：一个组两个进程组

`vllm/distributed/parallel_state.py:502-519`

```python
            for ranks in group_ranks:
                device_group = torch.distributed.new_group(
                    ranks,
                    backend=torch_distributed_backend,
                    timeout=device_timeout,
                )
                # a group with `gloo` backend, to allow direct coordination between
                # processes through the CPU.
                with suppress_stdout():
                    cpu_group = torch.distributed.new_group(
                        ranks, backend="gloo", timeout=self.cpu_timeout
                    )
                if self.rank in ranks:
                    self.ranks = ranks
                    self.world_size = len(ranks)
                    self.rank_in_group = ranks.index(self.rank)
                    self_device_group = device_group
                    self_cpu_group = cpu_group
```

每个逻辑组都建**两个** `torch.distributed` 组：device 组（NCCL/RCCL，跑张量）与 gloo 组
（跑控制消息、元数据、`broadcast_object`）。这解释了很多"为什么还要一次 CPU all-reduce"的
现象（见 8.3 的 DP 同步、[第 9 章](../09-kv-cache/README.md) 的块数取最小）。

`GroupCoordinator.__init__` 后面还有两件事（552-572 行）：
`use_device_communicator and world_size > 1` 时构造平台对应的 `device_communicator`；
`use_message_queue_broadcaster` 时建一个基于 `cpu_group` 的 `MessageQueue`。

### 7.5 device communicator：三个加速器与它们的门槛

`CudaCommunicator`（`vllm/distributed/device_communicators/cuda_communicator.py:35-260`）可能
在一个组里创建五六个通信器，**第一个判断就决定了大部分开关**（同文件 56-63 行）：

```python
        # Match the group name exactly so ETP does not enable TP-only backends.
        if unique_name.split(":")[0] != "tp":
            # custom allreduce or torch symm mem can be used only by tp
            use_custom_allreduce = False
            use_torch_symm_mem = False
            use_flashinfer_allreduce = False
            use_flashinfer_pcie_ipc_allreduce = False
            use_aiter_allreduce = False
```

**为什么需要 custom all-reduce**：解码步的 all-reduce 张量极小（几 KB 到几 MB），耗时由**固定
开销**决定，而不是带宽——NCCL 每次调用要过一层通信器状态机、可能有跨卡握手，这段常数在
50 µs 级的解码步里很显眼。custom all-reduce 让每个 rank 把自己的显存指针通过 IPC 发给对端，
一次 kernel 里直读对端显存做归约，把常数压到最低。代价是它**只在同机、卡间可以互相访问显存时
才成立**，且张量一大就不如 NCCL 的带宽效率——所以在对称内存可用时，代码按"设备算力 × world size"查表给 `max_size` 封顶
（`CUSTOM_ALL_REDUCE_MAX_SIZES`，`vllm/distributed/device_communicators/all_reduce_utils.py:31-59`：
H100 级 2 卡 64 MiB、8 卡只有 256 KiB），超过这个尺寸的 all-reduce 退回 NCCL。表里另外两个
词：**MNNVL** 是多节点间共享显存的 fabric（跨机也能直读，但要求 Blackwell 级硬件），
**P2P 检测**是"这两张卡能不能直接读写对方显存"的运行期探测。

| 通信器 | 提供什么 | 启用条件 |
|---|---|---|
| `PyNcclCommunicator` | 用 nccl 原生 API 直接建通信器，绕过 `torch.distributed` 的调度开销 | `world_size > 1`，**所有组都建** |
| `CustomAllreduce` | IPC 指针直读对端显存 + 一次 kernel 完成 all-reduce，省掉固定开销 | 仅 TP 组；world size ∈ {2,4,6,8,16}；同机需 NVLink 全互联（>2 卡时 PCIe 不可用）；多机需 MNNVL；非 ROCm 还要过 P2P 检测 |
| `SymmMemCommunicator` | `torch.distributed._symmetric_memory` 的对称内存窗口 | 仅 TP 组、CUDA、`VLLM_ALLREDUCE_USE_SYMM_MEM` |
| `FlashInferAllReduce` | FlashInfer 的 all-reduce | 仅 TP 组、`VLLM_ALLREDUCE_USE_FLASHINFER`，且**不能**与 `VLLM_BATCH_INVARIANT` 同开（不保证固定归约顺序） |
| `QuickAllReduce` | AMD 上的 quickreduce | 仅 ROCm、custom all-reduce 开启、非 batch invariant |
| `all2all_manager` | EP 的 token 分发/合并（DeepEP / MoRI / AgRs） | 组带 `use_all2all`，后端由 `all2all_backend` 选 |

`CustomAllreduce` 的关卡逐个列在构造函数里（
`vllm/distributed/device_communicators/custom_all_reduce.py:213-283`）：world size 不支持 →
warning 并 `return`（此时 `self.disabled` 仍是 `True`）；拓扑 `UNSUPPORTED`（多机但无 NVLink
fabric）→ 禁用；同机超过 2 卡且不是 fully connected → 禁用；P2P 检测失败 → 禁用。
**每一次禁用都带一句"To silence this warning, specify disable_custom_all_reduce=True
explicitly"**——这是给用户的提示，也说明这些判断是运行期决定的，不是配置决定的。

## 八、TP / PP / DP 在 worker 上各是什么样

### 8.1 TP：权重按 rank 切，通信在层内

TP 的全部魔法在"加载时切、计算时补"：每一层的 `weight_loader` 只取自己那一份
（`vllm/model_executor/layers/linear.py:600-609`）：

```python
    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        output_dim = getattr(param, "output_dim", None)

        is_sharded_weight = getattr(param, "is_sharded_weight", False)

        param_data = param.data
        if output_dim is not None and not is_sharded_weight:
            shard_size = param_data.shape[output_dim]
            start_idx = self.tp_rank * shard_size
            loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
```

通信发生在 forward 里（Column/Row parallel 各有一次 all-reduce 或 all-gather），由
`get_tp_group()` 发起。第 15 章讲层怎么分，第 12 章讲一次 forward 里这些集合通信在哪插。

对 worker 来说，TP 有**三个静态后果**——`vocab_size` 可能被切、每层权重只有 1/TP、显存占用
约 1/TP——以及**一个运行期后果**：每一层都要一次集合通信，这是 TP 影响性能的主项（也是 7.5 那
一堆通信器存在的原因）。**没有任何"TP 协调进程"**，同步完全靠 NCCL 集合通信。

### 8.2 PP：stage、中间张量与 output rank

PP 把层切成 `pp_size` 段；按 7.2 的布局，PCP=1 时 `(rank // tp_size) % pp_size` 就是本 worker
的 PP rank，决定它是第一段、中间还是最后一段。worker 侧的行为差异全在 `execute_model` 里
（6.2 已给代码）：

- `is_first_rank`：不 recv，直接拿 `input_ids`。
- 中间 rank：recv → forward → send，返回 `None`。
- `is_last_rank`：recv → forward → 返回 `ModelRunnerOutput`。

`output_rank` 就是"最后一个 PP stage 的 TP rank 0"，`_get_output_rank` 的公式
`world_size - tp_size × pcp_size` 正是这个位置的扁平下标。engine core 因此只跟一个 worker
收结果，其余 worker 的返回值被 `_execute_worker_rpc` 直接丢弃（不回话）。

代价是**流水线气泡**：`pp_size` 段串行，每段之间一次跨进程传输。V1 用 batch queue
（`step_with_batch_queue`，`vllm/v1/engine/core.py:772`）把多个 micro-batch 叠起来填气泡，细节
在 [第 7 章](../07-engine-core/README.md)。

### 8.3 DP：worker 之间不通信，靠"外部同步"

DP 的每个 rank 是一套完整的 TP×PP 副本，模型内部没有跨 DP 的集合通信。但**必须同时前向**，
否则会死锁在某次集合通信上。两个机制保证这点：

一是 engine core 侧的波次协调（`EngineCoreOutputs.wave_complete` / `start_wave`，见第 7 章的
coordinator）。二是 worker 侧的形状对齐：`_synchronize_dp_ranks`
（`vllm/v1/worker/dp_utils.py:122-187`）先用一次 all-reduce 交换"各 rank 这一步要跑多少 token、
要不要微批"，源码注释写的是 "Coordinate between the DP ranks via an All Reduce"。

为什么要交换：各 DP rank 的 batch 大小天然不同，而 CUDA Graph 要求形状固定、微批要求各 rank
一致，所以协商完还要统一 padding 到最大值。默认用 gloo 在 CPU 上做（见
`disable_nccl_for_dp_synchronization` 相关分支），因为这一步延迟敏感但数据量极小。

## 九、失败路径：从 worker 死亡到 `EngineDeadError`

### 9.1 三层检测

三层里**只有前两层会让引擎失败**；第三层是诊断工具，不参与判定：

| 层 | 检测什么 | 机制 | 结果 |
|---|---|---|---|
| 进程 | worker 进程是否还活着 | `multiprocessing.connection.wait([proc.sentinel, ...])` | 立刻判失败 |
| RPC | 一次调用是否超时 | `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`（默认 300s） | 抛 `TimeoutError` |
| 看门狗 | 某个线程是否卡住（**默认关闭**） | `ThreadedWatchDog`，只有配了 `watchdog_config.dump_dir` 才启动 | dump 所有线程栈到文件，**不杀进程** |

第一层的实现（`vllm/v1/executor/multiproc_executor.py:396-415`）：

```python
        def monitor_workers():
            sentinels = [h.proc.sentinel for h in workers]
            died = multiprocessing.connection.wait(sentinels)
            _self = self_ref()
            # …（已被 shutdown 触发则直接返回）
            _self.is_failed = True
            proc = next(h.proc for h in workers if h.proc.sentinel == died[0])
            logger.error("Worker proc %s died unexpectedly …", proc.name)
            _self.shutdown()
            callback = _self.failure_callback
            if callback is not None:
                _self.failure_callback = None
                callback()
```

`proc.sentinel` 是每个平台都提供的"进程退出可读"句柄，所以这个监视不需要轮询、也不占 CPU。
一旦有一个 worker 死掉，**整个 executor 立刻 `shutdown()`**——把其余 worker 一起杀掉，而不是
让它们带着不一致的状态继续跑。

### 9.2 错误如何向上冒泡

```text
  worker 崩溃
    → monitor_workers 醒来：is_failed=True → shutdown() → failure_callback
    → failure_callback 只做一件事：
        input_queue.put_nowait((EXECUTOR_FAILED, b""))      core.py:1397-1399
    → EngineCoreProc._handle_client_request:
        raise RuntimeError("Executor failed.")              core.py:2063-2064
    → EngineCore 退出前 _send_engine_dead()：塞 ENGINE_CORE_DEAD  core.py:2155-2158
    → MPClient.validate_alive 见到单帧 → raise EngineDeadError  core_client.py:624-627
    → AsyncLLM.output_handler 捕获后 propagate_error 给所有请求
```

三段设计各有理由。**用 input_queue 送失败信号**而不是直接抛：engine core 的主线程可能正阻塞在
`step_fn()` 里等 GPU，信号必须走它能看见的队列。**发 `ENGINE_CORE_DEAD` 而不是直接退出**：
ZMQ 的 PUSH 有缓冲，不显式发一帧再 `join` 输出线程，前端会永远等（`linger=4000` 就是为这帧
准备的，`vllm/v1/engine/core.py:2372-2373` 的注释写明）。**前端转成 `EngineDeadError`**
而不是 `RuntimeError`：这个异常类型一路传到 API server，被映射成 500 而不是 400——请求本身没
问题，是引擎坏了。

另一个方向也有防护：worker 监视**父进程**是否还活着（`monitor_death_pipe`，
`vllm/v1/executor/multiproc_executor.py:970-994`）。父进程退出时 pipe 关闭，子进程
`death_pipe.recv()` 拿到 `EOFError`，于是 `handle_failure("shutdown")` 并关掉自己的队列退出。
**没有这层，engine core 被 kill -9 后 worker 会变成占着显存的僵尸**。

## 十、两张图

### 10.1 进程与 RPC 拓扑（DP=2、TP=2、PP=2）

DP=2、TP=2、PP=2 一共 **8 个 worker**（`DP × TP × PP`），每个进程一张 GPU；每个 EngineCore
只拥有自己那 4 个：

```text
  ┌─────────────┐   ┌─────────────┐    API server 默认 = DP
  │ API server  │   │ API server  │    （--api-server-count 可覆盖）
  └──────┬──────┘   └──────┬──────┘
         │ ZMQ             │ ZMQ
  ┌──────▼──────────┐ ┌───▼─────────────┐
  │ EngineCore dp0  │ │ EngineCore dp1  │
  │  Scheduler      │ │  Scheduler      │
  │  Executor(mp)   │ │  Executor(mp)   │
  └──┬───────────┬──┘ └───┬───────────┬─┘
     │ shm 广播   │        │ shm 广播  │
     │ +resp mq   │        │ +resp mq  │
  ┌──▼──┐ ┌─────▼┐  ┌─────▼┐ ┌───────▼┐
  │ W0  │ │ W1   │  │ W4   │ │ W5     │   每进程一张 GPU
  │TP0  │ │TP1   │  │TP0   │ │TP1     │
  │PP0  │ │PP0   │  │PP0   │ │PP0     │
  └──┬──┘ └──┬───┘  └──┬───┘ └──┬─────┘
     │       │         │        │      ↓ PP 传输（只在同一 EngineCore 内）
  ┌──▼──┐ ┌──▼───┐  ┌──▼───┐ ┌──▼─────┐
  │ W2  │ │ W3   │  │ W6   │ │ W7     │
  │TP0  │ │TP1   │  │TP0   │ │TP1     │
  │PP1  │ │PP1   │  │PP1   │ │PP1     │
  └─────┘ └──────┘  └──────┘ └────────┘

  PP 传输只在同一个 EngineCore 内：W0→W2、W1→W3（dp0）；W4→W6、W5→W7（dp1）
  TP 集合通信在同一 PP stage 的两个 TP rank 之间（custom all-reduce 若可用）
  DP：{W0..W3} 与 {W4..W7} 之间只有一条 gloo all-reduce，只对齐形状/波次，
     不在模型内传张量（8.3）
```

### 10.2 TP=2、PP=2 的一次 `execute_model`

```text
  EngineCore.step()
    │ scheduler_output（4 个 rank 都需要的 token 数与块表增量）
    ▼
  MultiprocExecutor.collective_rpc("execute_model", unique_reply_rank=2)
    │ 内部变成四元组 rpc_broadcast_mq.enqueue((method, args, kwargs, 2))  ← 只写一次
    ├────► W0 读共享内存      ├────► W1 读共享内存
    ├────► W2 读共享内存      └────► W3 读共享内存
    │
  W0 (PP0,TP0) forward 本段 ── send 中间张量 ──┐
  W1 (PP0,TP1) forward 本段 ── send 中间张量 ──┤ 每步一次 PP 传输
                                             ▼
  W2 (PP1,TP0) recv ─► forward 本段 ─► 采样 ─► ModelRunnerOutput
  W3 (PP1,TP1) recv ─► forward 本段 ─► 采样 ─► （不回传，output_rank≠3）
    │
    └─ TP 组内每层一次 all-reduce（W0↔W1、W2↔W3）
    └─ W2 的 response mq ─► Future / 直接返回
    ▼
  Scheduler.update_from_output(scheduler_output, model_output)
```

同步点有四个：`wait_until_ready` 的启动握手、每步两次 PP send/recv、每层 TP 集合通信、
以及 `collective_rpc` 的 deadline。**任何一个 stage 慢，整条流水线等它**——这是 PP 的主要代价。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/executor/abstract.py` | 511 行 | `Executor` 抽象、方法包装、`get_class` 分派 |
| `vllm/v1/executor/uniproc_executor.py` | 219 行 | 同进程直调、`ExecutorWithExternalLauncher` |
| `vllm/v1/executor/multiproc_executor.py` | 1297 行 | `MultiprocExecutor`、`WorkerProc`、启动与监视 |
| `vllm/v1/executor/ray_executor_v2.py` | 582 行 | Ray actor 版 worker 管理 |
| `vllm/v1/worker/worker_base.py` | 443 行 | `WorkerBase` 接口、`WorkerWrapperBase` |
| `vllm/v1/worker/gpu_worker.py` | 1979 行 | `GPUWorker` 全生命周期 |
| `vllm/distributed/parallel_state.py` | 2852 行 | `GroupCoordinator`、组初始化、rank 布局 |
| `vllm/distributed/device_communicators/cuda_communicator.py` | 1159 行 | 各通信器的选择逻辑 |
| `vllm/model_executor/layers/linear.py` | 1903 行 | TP 权重切分（第 15 章） |

## 常见误读

**"单卡不初始化 `torch.distributed`。"**
初始化。`UniProcExecutor._distributed_args` 用 file store 建 rendezvous，`init_device` 里照样调
`init_worker_distributed_environment`。因为 `GroupCoordinator` 与大量代码假设默认进程组存在。

**"`collective_rpc` 会等所有 worker 的结果。"**
只有 `output_rank is None` 时才是。`execute_model` / `sample_tokens` 都传了
`unique_reply_rank=self.output_rank`，`response_mqs` 被裁成一个，其余 worker 的返回值在
worker 侧就丢掉了。

**"worker 抛的异常会被原样传播到前端。"**
不。异常在 `enqueue_output` 里转成 `(FAILURE, str(e))`，跨进程只传字符串；父进程看到的是
`RuntimeError("Worker failed with error '...'")`，完整栈在 worker 日志里。

**"watchdog 默认开着，而且会杀掉卡住的 worker。"**
都不对：`start_watch_dog` 在 `watchdog_config.dump_dir` 为空时直接返回 no-op
（`vllm/utils/watch_dog.py:168-179`），且 `ThreadedWatchDog` 只把线程栈 dump 到文件
（`vllm/utils/watch_dog.py:42-45`）。真正让引擎下线的是 sentinel 监视或 RPC 超时。

**"custom all-reduce 只要有 NVLink 就会启用。"**
还要过 world size 白名单、拓扑判定与 P2P 检测，且只在组名是 `tp` 的组里创建；任何一项不过就
静默退回 NCCL，只留一条 warning。

**"DP 的各个 rank 各自为政，不需要同步。"**
需要。模型内部没有跨 DP 通信，但每个 rank 必须与同波次的其他 rank 一起前向，否则死锁在 TP/PP
的集合通信上；形状还要靠一次 gloo all-reduce 对齐。

## 自测

### 1. `Executor.execute_model` 为什么直接取 `output[0]` 而不检查长度？

<details>

因为数据面 RPC 都指定了 `unique_reply_rank=self.output_rank`
（`vllm/v1/executor/multiproc_executor.py:434-442`），`collective_rpc` 于是只收一个
response mq，返回的列表恰好一项。`UniProcExecutor` 用 `single_value=True` 达到同样效果。
取 `output[0]` 是契约，不是疏忽。

</details>

### 2. `determine_available_memory` 里的 `profile_run` 到底测了什么？

<details>

用假输入跑一次真实 forward，测出"权重 + 峰值激活 + 一次性开销"的总和
（`memory_profiling` 上下文，`vllm/v1/worker/gpu_worker.py:782-799`）。三层原因：激活峰值只有
跑起来才知道；kernel autotune / workspace 增长 / cuBLAS handle 这类一次性分配必须提前发生，否则
真实请求到来时 OOM；顺带完成 `max_num_batched_tokens` 的编译。

</details>

### 3. 为什么 `init_device` 里必须先初始化分布式环境，再做显存快照？

<details>

NCCL 通信器要占几百 MB 显存。先建通信器再测，这部分会被算进"可用 KV cache"，实际分配时直接
OOM。源码注释写得很直白："This ensures NCCL buffers are allocated before we measure
available memory"（`vllm/v1/worker/gpu_worker.py:549-559`）。同一段还手动预热了 `torch.mm` 与
`F.linear`，因为 cuBLAS handle 的内存不经过 torch allocator，无法被 `empty_cache()` 回收。

</details>

### 4. TP=2、PP=2、DP=1 时，rank 3 的 TP rank 与 PP rank 各是多少？谁是 output rank？

<details>

按布局 `[DP, PP, PCP, TP]`，rank 3 = pp=1、tp=1。output rank =
`world_size - tp_size × pcp_size = 4 - 2 = 2`，即 pp=1、tp=0
（`vllm/v1/executor/multiproc_executor.py:684-698`）。

</details>

### 5. `unique_name.split(":")[0] != "tp"` 这个判断为什么必须存在？

<details>

因为 custom all-reduce、对称内存、FlashInfer all-reduce 只在 TP 组内正确且划算。ETP 组的名字
形如 `etp:0`，不按组名精确匹配的话 ETP 会误开这些 TP 专用后端
（`vllm/distributed/device_communicators/cuda_communicator.py:56-63` 的注释写着
"so ETP does not enable TP-only backends"）。

</details>

### 6. worker 进程被 `kill -9` 后，错误是怎么变成 `EngineDeadError` 的？

<details>

`monitor_workers` 在 `proc.sentinel` 上醒来 → `is_failed = True`、`shutdown()`、调
`failure_callback` → 回调往 engine core 的 `input_queue` 塞 `EXECUTOR_FAILED`
（`vllm/v1/engine/core.py:1397-1399`）→ engine core 抛 `RuntimeError("Executor failed.")` 并退出
→ `_send_engine_dead()` 发 `ENGINE_CORE_DEAD` 帧 → 前端 `validate_alive` 抛
`EngineDeadError`（`vllm/v1/engine/core_client.py:624-627`）。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`：进程模型与三类进程的职责划分。
- `docs/design/multiprocessing.md`：`MessageQueue`、共享内存与 RPC 的设计说明。
- 源码内注释：`vllm/v1/executor/multiproc_executor.py:259-261`（为什么必须先建完所有 worker
  再 `wait_for_ready`）、`vllm/distributed/parallel_state.py:2201-2209`（rank 布局与死锁约束）、
  `vllm/v1/executor/multiproc_executor.py:970-980`（death pipe 的反向监视）。
- [第 7 章 EngineCore 进程模型](../07-engine-core/README.md)：`step()` 与 DP 协调。
- [第 12 章 GPU ModelRunner 与一次 forward](../12-model-runner/README.md)：worker 里真正跑的东西。
- [第 15 章 模型层：线性层、量化与 MoE](../15-model-layers/README.md)：TP 权重切分的细节。
