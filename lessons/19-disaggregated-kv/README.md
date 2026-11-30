# 第 19 章：分离式 P/D、KV 连接器与容错

[第 8 章](../08-scheduler/README.md) 的调度器假设预填充（prefill）与解码（decode）
在同一个引擎、同一个调度步里混跑，[第 9 章](../09-kv-cache/README.md) 的 KV cache
只有本地一块。这一章拆掉三个假设：KV 要**跨实例**用（KV 连接器）、要**跨介质**放
（KV 离载）、要**跨失败**活下来（容错与弹性）。三者分属 `vllm/distributed/kv_transfer/`、
`vllm/v1/kv_offload/`、`vllm/v1/fault_tolerance/`，但共享同一个前提：**KV 按块组织，
块有内容哈希**。第 9 章的哈希链是本章全部机制的地基。

先摆正一个事实。官方 `docs/features/disagg_prefill.md:5-19` 列出两条理由（分别调 TTFT
与 ITL、控制 ITL 尾延迟），紧接着一句 `Disaggregated prefill DOES NOT improve
throughput.`。分离式 P/D 买的是**延迟可控性**，不是吞吐。本章会反复回到这个取舍。

## 本课定位

### 你将学会

- 用算术强度（arithmetic intensity）解释 prefill 与 decode 的差异，以及 TTFT 与
  TPOT 为什么被耦合在一起。
- 写出 `--kv-transfer-config` 的 JSON，说清每个字段谁读，哪个历史字段已不存在。
- 列出连接器的调度器侧/worker 侧钩子，指出每个被 `Scheduler` 或 `GPUModelRunner`
  的哪一行调用；走通 `get_num_new_matched_tokens` → `_update_from_kv_xfer_finished`
  的闭环。
- 解释"按层 load/save"为什么能把传输藏进计算，代价是什么。
- 说清 KV 离载如何复用前缀缓存的哈希链，以及 tiering 的级联方向。
- 判断一次故障走哪条路：重算、请求失败、还是引擎降级。

### 前置知识

- [第 9 章 KV cache、PagedAttention 与前缀缓存](../09-kv-cache/README.md)：块、块哈希、
  `allocate_slots`、`num_external_computed_tokens`。本章默认你知道"外部命中"是
  `allocate_slots` 的一个入参。
- [第 8 章 调度器与请求生命周期](../08-scheduler/README.md)：waiting / running 队列、
  `RequestStatus`、抢占语义。
- [第 7 章 EngineCore 进程模型与前后端通信](../07-engine-core/README.md)：`EngineCore`
  初始化顺序——握手发生在 KV cache 尺寸定稿之后、请求进来之前；worker 进程与
  `collective_rpc` 见 [第 11 章](../11-executor-worker/README.md)。

### 本章不深入

- attention 后端怎么消费 block table → [第 13 章](../13-attention-backends/README.md)。
- `allocate_slots` 内部的分配与淘汰 → [第 9 章](../09-kv-cache/README.md)。
- 指标名与 Prometheus 暴露 → [第 20 章](../20-performance-observability/README.md)；
  `sleep()` / `wake_up()` 的内存池细节 → [第 7 章](../07-engine-core/README.md)。
- MoE 路由与专家权重排布 → [第 15 章](../15-model-layers/README.md)；EPLB 只讲边界。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码落点 |
|---|---|---|---|
| 连接器 | connector | KV 传输抽象，分调度器侧与 worker 侧两个实例 | `KVConnectorBase_V1`（`vllm/distributed/kv_transfer/kv_connector/v1/base.py:180`） |
| 生产者 / 消费者 | producer / consumer | `kv_producer` 只发，`kv_consumer` 只收，`kv_both` 双向 | `vllm/config/kv_transfer.py:10-12` |
| 握手元数据 | handshake metadata | 建连前交换的可序列化对端描述 | `.../v1/base.py:142` |
| 租约 | lease | P 侧保留 KV 块的时间窗，由 D 侧心跳续期 | `docs/design/nixl_kv_cache_lease.md:23-27` |
| 离载 | offload | 把算好的 KV 搬到更慢更大的层，命中时搬回 | `OffloadingManager`（`vllm/v1/kv_offload/base.py:329`） |

## 一、模块总览：它在系统里的位置

`kv_transfer` 负责**把 KV 字节从 A 搬到 B，并向调度器如实汇报"哪些 token 已经算过了"**。
它不负责三件事：谁当 P、谁当 D（路由在 vLLM 之外，`examples/disaggregated/
disaggregated_serving/` 下的 proxy 就是几百行轮询器）；请求何时能被调度（连接器只回答
"外部有 N 个 token 可用"，要不要现在调度仍由 token 预算决定）；传输一定成功（失败语义
由 `kv_load_failure_policy` 决定，默认让请求失败）。

层次是三层：配置（`KVTransferConfig`）、抽象（`KVConnectorBase_V1`，同一套接口两个
实例——调度器侧跟 `Scheduler` 的节奏，worker 侧跟 `GPUModelRunner` 的节奏）、实现
（NIXL / Mooncake / MoRIIO / LMCache / Offloading / HF3FS / UMBP / Multi）。
两个实例不共享内存：调度器把每步清单编码成
`KVConnectorMetadata`，经 `SchedulerOutput.kv_connector_metadata` 随 executor RPC
下发；worker 把完成情况编码成 `KVConnectorOutput` 随 `ModelRunnerOutput` 回来。这条
"清单下行、完成上行"的通道是整章主干。

最小可跑拓扑是"两个独立实例 + 一个代理"：代理先把请求打给 P（`max_tokens=1`，
只做预填充），再原样打给 D；P 与 D 各自独立设置 TP/PP，中间是 RDMA / GDS / TCP 的
KV 数据面。

单机复现"不提升吞吐"这件事的可执行清单（代理用仓库自带的
`examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py`）：

```bash
MODEL=meta-llama/Llama-3.1-8B-Instruct
# 1) P：只做预填充，端口 8100
vllm serve $MODEL --port 8100 --kv-transfer-config \
  '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_port":14579}'
# 2) D：只做解码，端口 8200
vllm serve $MODEL --port 8200 --kv-transfer-config \
  '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_port":14580}'
# 3) 代理：对外的 8000 端口，把请求拆成 P 腿 + D 腿
python3 examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py \
  --model $MODEL --prefill localhost:8100 --decode localhost:8200 --port 8000
```

代理内部做两件事（`disagg_proxy_demo.py:250-281`）：把请求体 `copy` 一份、
`max_tokens` 改成 1 打给 P，扔掉 P 的响应（只要它把 KV 留在 GPU 上），
再把**原始**请求打给 D。所以 P 腿上你**不用手写** `do_remote_decode`——那是给
"NixlConnector + 自己的代理"用的开关，demo 靠"P 只生成 1 个 token 就结束"来达到同样效果。

验证成功的最短路径：在 D 的日志里看到 `Waiting: N reqs` 里有一条对应的请求，
随后 `Running` 涨起来；用 `curl localhost:8200/metrics | grep external_prefix_cache_hits`
能看到增长。若 D 的 `Running` 一直不涨而 `Waiting` 不降，说明 KV 没到——
回到 §3.2 查握手。

### 3.1.1 跑通它需要什么

三条命令能跑起来靠四个前提，缺一个会卡在不同地方：

| 前提 | 具体要求 | 不满足时的症状 |
|---|---|---|
| 两侧配置兼容 | 同模型、同 KV 布局、同 TP/PP、同投机解码配置 | 握手阶段报 compatibility hash 不匹配（`NixlHandshakePayload` 的两阶段解码就是为这个准备的） |
| NIXL + 传输层 | 装 `nixl` 及其 UCX 依赖；同机默认走 `cuda_ipc`（不需要 IB），跨机要 IB/RoCE | 建连失败或整段回落到 `tcp`。用 `UCX_PROTO_INFO=y` 看实际协议，正常应显示 `cuda_ipc` 而不是 `tcp`（`docs/features/nixl_connector_usage.md:93`） |
| 侧信道可达且不撞端口 | 各实例把 `VLLM_NIXL_SIDE_CHANNEL_HOST` 设成**自己的**可达 IP，并错开 `VLLM_NIXL_SIDE_CHANNEL_PORT`；`kv_port` 同样不能撞 | 对端连自己的 localhost 导致握手超时；或启动即 `Address already in use` |

跨机部署的写法就是在每条 `vllm serve` 前加两个 env：
`VLLM_NIXL_SIDE_CHANNEL_HOST=${IP_OF_THIS_NODE} VLLM_NIXL_SIDE_CHANNEL_PORT=5600`
（`docs/features/nixl_connector_usage.md:366-395` 给了 4 实例的完整示例）。

装不上 NIXL（例如只想要一个能跑的参考实现）时，用 `ExampleConnector`：
它把 KV 落成本地 safetensors 文件、靠共享目录交换，不需要任何网卡或 RDMA，
只用于测试与阅读（`docs/features/disagg_prefill.md:26`）。`kv_role` 也可以是 `kv_both`，此时同一实例能发能收——多轮对话的双向 KV 复用走这条路
（`docs/design/nixl_kv_cache_lease.md:181-183`）。角色不只决定"发/收"：它给出
`requires_kv_delivery` 的默认值，从而决定"请求被抢占而 hand-off 未完成时"要不要重算
（`.../v1/base.py:230-238`）。


## 二、关键数据结构

### 2.1 `KVTransferConfig`

`vllm/config/kv_transfer.py:85-120`（省略各字段 docstring）

```python
class KVTransferConfig:
    """Configuration for distributed KV cache transfer."""

    kv_connector: str | None = None
    engine_id: str | None = None
    kv_buffer_device: str = field(default_factory=kv_buffer_device_default_factory)
    kv_role: KVRole | None = None
    # …
    kv_port: int = 14579
    kv_connector_extra_config: dict[str, Any] = field(default_factory=dict)
    kv_connector_module_path: str | None = None
    enable_permute_local_kv: bool = False
    kv_load_failure_policy: Literal["recompute", "fail"] = "fail"
```

| 字段 | 谁读 | 备注 |
|---|---|---|
| `kv_connector` | `KVConnectorFactory.get_connector_class` | 名字决定实现类 |
| `engine_id` | 所有需要区分"对面是谁"的协议 | `__post_init__` 缺省填 uuid4，worker 起来后 TP/PP 内广播同步 |
| `kv_buffer_device` | 连接器构造 | `cuda` / `cpu` / `xpu`，是**设备**不是大小 |
| `kv_role` | `is_kv_producer` / `is_kv_consumer` | **必填**，缺了抛 `ValueError` |
| `kv_port` | 连接器监听端口 | 不是 `kv_ip`：对端地址在 `kv_transfer_params` 里传 |
| `kv_connector_extra_config` | 各实现自己解析 | `backends` / `transfer_mode` / `kv_lease_duration` 全在这里 |
| `kv_connector_module_path` | `get_connector_class` | 外挂连接器优先级高于内置注册表 |

`__post_init__` 校验很硬（`vllm/config/kv_transfer.py:131-145`）：`kv_connector` 非空而
`kv_role` 为空直接报错，因为"两边角色不同"是协议前提，没有合理默认值。

**重要澄清**：任务书提到的 `kv_buffer_size` 与 `kv_ip` 在当前 commit 里**不存在**
（`grep -rn "kv_buffer_size\|kv_parallel_size" vllm/` 无命中）。IP 通过
`kv_transfer_params` 的 `remote_host` / `remote_port` 在请求级传递
（字段表见 `docs/design/nixl_kv_push_connector.md:171-183`）。旧博客里出现这两个字段，
说明那是 V0 时代的配置。

角色判定要处理 `MultiConnector` 特例（`vllm/config/kv_transfer.py:147-169`）：它自己的
`kv_role` 是空的，真正有意义的是子连接器的角色集合，所以 `_connector_roles()` 去
`kv_connector_extra_config["connectors"]` 里收集——`is_kv_producer` 的语义因此从
"我这个实例"变成"我这条配置里有没有生产者"。

### 2.2 元数据三兄弟

三个基类都在 `kv_connector/v1/base.py`：

- `KVConnectorHandshakeMetadata`（`:142`）：**建连前**交换，必须可序列化。NIXL 的实现
  `NixlHandshakePayload` 只放两个字段：`compatibility_hash` 和**还没解码**的
  `agent_metadata_bytes`。这是刻意的两阶段解码——先比哈希，一致才去解 agent 元数据，
  避免 schema 不兼容时在解码阶段崩出 stacktrace（`.../nixl/metadata.py:96-109`）。
- `KVConnectorMetadata`（`:149`）：调度器 → worker 的每步清单。
- `KVConnectorWorkerMetadata`（`:154`）：worker → 调度器的回执，必须实现
  `aggregate(other)` 以便多 worker 的元数据在 executor 里合并成一份——**合并的身份
  是 `(pp_rank, tp_rank)`**（一个 worker 一份，键怎么来见 3.2）。

完成信号走另一条路：`KVConnectorTransferResults`（`.../v1/base.py:80-89`）有三个集合
`finished_sending` / `finished_recving` / `failed_recving`。注意它的 docstring：
"Failed receives also appear in `finished_recving` so the scheduler can release the
request from its transfer wait state." —— **失败也算完成**，否则请求永远卡在等传输状态。

### 2.3 请求上带进去、响应里回填的 `kv_transfer_params`

这个 dict 是 P/D 之间**唯一的应用层协议**。它一半由客户端/代理写进去（意图），
一半由 P 侧回填进响应（P 的地址与块清单），代理再把回填后的整包发给 D。
表头特意标出方向，因为"谁写谁读"搞反是调试期最常见的坑。

| 键 | 谁写 | 谁读 | 含义 |
|---|---|---|---|
| `do_remote_decode` | 代理/客户端 | P | 这次预填充是给远端做的，算完别继续解码 |
| `do_remote_prefill` | 代理/客户端 | D | 本请求的 KV 在远端，先别自己算 |
| `remote_engine_id` | P 回填 | D | 要连的 P 实例 id（心跳与建连都要） |
| `remote_request_id` | P 回填 | D | P 侧对账用的请求 id |
| `remote_host` / `remote_port` | P 回填 | D | P 的 NIXL 侧信道地址 |
| `remote_block_ids` | P 回填 | D | **pull 模式读数据必需**：P 上这批 KV 的块号 |
| `remote_blocks_expiry_time` | P 回填 | D | 租约到期时刻（P 的 `perf_counter` 域） |
| `remote_lease_extension` | P 回填 | D | 每次心跳续多少秒 |
| `local_block_ids` | D 回填（push 注册） | P | D 预分配的**逻辑**块号，P 据此 WRITE |
| `prompt_token_ids` | 代理 | D | 复用 P 的 token id，跳过重渲染（`docs/features/disagg_prefill.md:76-98`） |

前五个 `remote_*` 在源码里是直接下标读取的，缺任何一个都 `KeyError`：
`vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py:348-359` 的 `RemoteMeta`
构造直接取 `["remote_block_ids"]`、`["remote_engine_id"]`、`["remote_request_id"]`、
`["remote_host"]`、`["remote_port"]`，只有后面的 `remote_blocks_expiry_time` 等用
`.get()`。**这就是"代理漏传一个键就崩"的具体位置**。

`remote_blocks_expiry_time` + `remote_lease_extension` 是租约的核心
（`docs/design/nixl_kv_cache_lease.md:54-61`）：D 发 READ 前把截止时刻用握手测到的时钟
偏移搬到自己时域，进了安全边界就**拒绝这次读**，而不是读出一堆别人的 KV（见 4.3）。

## 三、主流程逐步拆解

### 3.1 启动：JSON → 配置 → 连接器类

`vllm/engine/arg_utils.py:1915-1917`

```python
        vllm_group.add_argument(
            "--kv-transfer-config", **vllm_kwargs["kv_transfer_config"]
        )
```

参数 `type` 由 `_compute_kwargs` 从 dataclass 字段类型推出（`json.loads`），并享受
`_expand_json_human_readable_numbers`：`'{"cpu_bytes_to_use": 80m}'` 里的 `80m` 在解析前
展开成 `80000000`（`vllm/engine/arg_utils.py:302-322`）。这是给离载用的，`cpu_bytes_to_use`
动辄几十 GB。

```bash
# 预填充实例
vllm serve $MODEL --kv-transfer-config \
  '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_port":14579}'
# 解码实例：同样的连接器，角色换成 consumer，端口不能撞
vllm serve $MODEL --kv-transfer-config \
  '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_port":14580}'
```

名字到类的映射有一处**隐式改名**：

`vllm/distributed/kv_transfer/kv_connector/factory.py:134-143`

```python
        elif connector_name in cls._registry:
            if connector_name == "NixlConnector":
                mode = kv_transfer_config.get_from_extra_config("transfer_mode", "pull")
                if mode not in ("pull", "push"):
                    raise ValueError(f"Invalid NixlConnector transfer_mode: {mode!r}")
                connector_name = f"Nixl{mode.capitalize()}Connector"
            connector_cls = cls._registry[connector_name]()
        else:
            raise ValueError(f"Unsupported connector type: {connector_name}")
        return connector_cls
```

`"kv_connector":"NixlConnector"` 实际加载的可能是 `NixlPullConnector` 或
`NixlPushConnector`；三个名字都在注册表里（`factory.py:209-225`）。按名字统计"用了哪个
连接器"会被这一层骗到。

### 3.2 worker 初始化与握手

worker 起来、KV 显存分配完之后，`ensure_kv_transfer_initialized` 建出 worker 侧连接器并
挂到模块级全局（`vllm/distributed/kv_transfer/kv_transfer_state.py:73-90`）。它先调
`_sync_engine_id_across_tp`：`engine_id` 默认每进程各生成一个 uuid4，不广播的话 TP=8 的
8 个 worker 会各自宣称不同引擎、握手元数据的键对不上；函数内先
`get_tp_group().broadcast_object`，PP>1 再广播一次（`kv_transfer_state.py:43-61`）。

握手发生在 `EngineCore.__init__`，紧随 KV cache 尺寸定稿之后：

`vllm/v1/engine/core.py:989-1009`

```python
    def _set_kv_connector_handshake_metadata(self) -> None:
        # If a KV connector is initialized for scheduler, we want to collect
        # handshake metadata from all workers so the connector in the scheduler
        # will have the full context
        kv_connector = self.scheduler.get_kv_connector()
        if kv_connector is not None:
            xfer_handshake_metadata = (
                self.model_executor.get_kv_connector_handshake_metadata()
            )
            if xfer_handshake_metadata:
                # Each dict already has structure {(pp_rank, tp_rank): metadata}
                # …
                content: dict[tuple[int, int], Any] = {}
                for worker_dict in xfer_handshake_metadata:
                    if worker_dict is not None:
                        content.update(worker_dict)
                kv_connector.set_xfer_handshake_metadata_pp_aware(content)
```

把"握手"这件事按谁连谁、走什么协议拆开，一共五步：

```text
 P 侧（EngineCore 调度进程）                          D 侧
 (1) 各 worker: get_handshake_metadata()
         │  返回 {(pp_rank,tp_rank): NixlHandshakePayload}
 (2) executor 汇总成一个 dict
 (3) 调度器连接器 set_xfer_handshake_metadata_pp_aware()
        └─ 起线程 nixl_handshake_listener，绑一个 ZMQ ROUTER socket
           在 VLLM_NIXL_SIDE_CHANNEL_HOST:PORT+dp_index（默认 localhost:5600）
                                                      │
 (4) P 的响应里回填 kv_transfer_params.remote_host / remote_port
         ─────────────────────────────────────────────►
                                                      (5) D 用 remote_host/port
                                                          连上 ROUTER，交换
                                                          NixlHandshakePayload：
                                                          compatibility_hash +
                                                          agent 元数据（region 布局、
                                                          TP/PP 规模、层归属）
```

四个容易搞错的点：

- **控制面在调度进程，数据面在 worker**。listener 线程由调度器侧连接器创建
  （`.../nixl/base_scheduler.py:337-352`，`zmq.ROUTER`），而真正的 RDMA READ/WRITE
  由 worker 侧的 NIXL agent 发起。所以"握手通了但传不动"通常是 worker 侧的
  注册问题，不是 listener 的问题。
- **监听地址不是 `kv_port`**。`side_channel_host = envs.VLLM_NIXL_SIDE_CHANNEL_HOST`
  （默认 `"localhost"`），`side_channel_port = envs.VLLM_NIXL_SIDE_CHANNEL_PORT +
  data_parallel_index`（默认 5600，`base_scheduler.py:77-81`）。`kv_port`（默认 14579）
  是 `KVTransferConfig` 里的另一个字段。跨机部署必须把
  `VLLM_NIXL_SIDE_CHANNEL_HOST` 设成本机可达 IP，否则对端连的是它自己的 localhost。
- **键是 `(pp_rank, tp_rank)`**。PP>1 时一个 P 只持有一部分层，D 必须知道"哪个 stage
  有哪些层"，否则按序号配 region 会错位
  （`docs/design/nixl_kv_push_connector.md:195-215`）。
- `set_xfer_handshake_metadata_pp_aware` 默认拒绝任何 `pp_rank != 0`
  （`.../v1/base.py:830-842`），支持 PP 的连接器必须自己覆写。

调度器侧收到后开 listener 线程，并在元数据变化时递增 `_registration_generation`
（`.../nixl/base_scheduler.py:309-340`）：对端持有的旧注册必须作废、重新握手才能加载
新地址，解决"P 重启但 IP 端口没变"——新进程的 NIXL agent 是新的，旧句柄无效。

### 3.3 调度器：问外部队列有多少 token

请求首次进 waiting 队列时，依次问本地前缀缓存和外部连接器：

`vllm/v1/core/sched/scheduler.py:1189-1202`

```python
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, block_aligned_local
                            )
                        )
                        if request.skip_reading_external_kv:
                            ext_tokens, load_kv_async = 0, False

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine the
                            # number of matched tokens.
                            skip_request(request_queue)
                            continue
```

三种返回值必须分清。`(None, _)`：连接器还没查完（异步 lookup 未回），请求被
`skip_request` 挪出本轮、下轮再问，**这不是失败**；`(0, False)`：没有外部命中；
`(n, True)`：n 个 token 可用且**异步**载入，请求进 `WAITING_FOR_REMOTE_KVS`，
不会被放进 running。

第二个参数是对齐到块边界的本地命中长度（`scheduler.py:1182-1188` 算 `partial_tail` 与
`block_aligned_local`）。为什么必须对齐，用一组数字看最清楚（设 `block_size = 16`）：

| 情形 | 本地命中 | `partial_tail` | 传给连接器 | 远端报告 | 结果 |
|---|---|---|---|---|---|
| 传未对齐值（错） | 10 token | 10 | 10 | 要求严格更长才有意义，实际报 **0** | 本地那 10 个 token 停在块中间，远端其实有 20 个，却因为"不比 10 长"被判无命中 → 该拿的 KV 没拿 |
| 传对齐值（对） | 10 token | 10 | **0** | 报 **20** | 20 > 10，远端覆盖本地尾巴 → `truncate_computed_blocks` 砍掉本地那块的后半，整块从远端载 |
| 远端不够长 | 10 token | 10 | 0 | 报 **8** | 8 ≤ 10，保留本地尾巴，只从远端补 8 个（`num_external_computed_tokens = 0`，纯本地） |

关键在第二行：连接器只按**整块**查表，本地命中 10 个 token 时它看到"命中 0 块"。
若把 10 直接传给远端，远端按"必须严格更长"判断就会放弃覆盖，于是本地那个**只填了
10/16 个 token 的块**被当成完整的用——这是读旧数据，不是少算。所以调度器传对齐值，
把尾巴交给 `partial_tail` 逻辑处理。

### 3.4 分配块、登记计划、切换状态

登记发生在 `vllm/v1/core/sched/scheduler.py:1564-1569`：`allocate_slots` 返回后把
`kv_cache_manager.get_blocks(request_id)` 与该请求的 `num_external_computed_tokens`
一起交给 `connector.update_state_after_alloc(...)`。接口文档特别强调按 `num_external_tokens` 判断，而不是按 `blocks` 是否为空：
"`blocks` may be non-empty even when `num_external_tokens == 0`"
（`.../v1/base.py:637-640`）。原因在 `MultiConnector`：非选中的子连接器也会收到同一个
请求的真实块列表，按块列表判断就会误触发一次多余载入。

异步载入时状态切换，且 `num_computed_tokens` 被**乐观地**写成"看起来已经算完"的值
（`scheduler.py:1597-1602`，注释原文 `Set num_computed_tokens even though KVs are not
yet loaded.`）。这个不变量由完成回执维护：成功后不变，失败后由调度器改回去；中间这段
时间请求不能进 running，所以"谎报"不会被消费——这是它安全的原因。

### 3.5 worker：前向之前

`GPUModelRunner` 不直接调连接器，中间隔一层 `KVConnector`（无连接器时是
`NO_OP_KV_CONNECTOR` 单例）：

`vllm/v1/worker/gpu/kv_connector.py:86-107`

```python
    def pre_forward(self, scheduler_output, input_batch=None, attn_metadata=None):
        if self._disabled:
            return
        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.handle_preemptions(kv_connector_metadata)
        self.kv_connector.bind_connector_metadata(kv_connector_metadata)
        self._pending_load_kwargs = self._build_load_kwargs(
            scheduler_output, input_batch, attn_metadata
        )
        # …
        if scheduler_output.has_sync_kv_loads:
            # Sync loads need to run before this step's forward.
            self._start_load_kv()
        # Otherwise start the async load after forward to keep submission
        # off the critical path.
```

`handle_preemptions` 必须在 `bind_connector_metadata` **之前**：抢占释放的块马上会被别的
请求覆写，用异步保存的连接器（如 `OffloadingConnector`）得赶在覆写前把数据捞出来，
顺序错了就是静默的数据污染。`has_sync_kv_loads` 由调度器算出：只要有
`num_external_computed_tokens > 0` 且不是异步载入，本步必须同步载完再算
（`scheduler.py:1628-1630`）；异步载入把提交推到前向**之后**，避免 RDMA 提交阻塞
kernel launch。

### 3.6 层粒度：`wait_for_layer_load` 与 `save_kv_layer`

真正把传输与计算叠起来的是 attention 层上的装饰器：

`vllm/model_executor/layers/attention/kv_transfer_utils.py:42-59`

```python
        layer_name = _resolve_layer_name(args[layer_name_index])
        # Extract attention context (metadata, layer, kv_cache, layer_slot_mapping)
        attn_metadata, _, kv_cache, _ = get_attention_context(layer_name)
        connector = get_kv_transfer_group()
        if attn_metadata is None or not connector.has_connector_metadata():
            return func(*args, **kwargs)

        # Wait for KV layer on entry
        connector.wait_for_layer_load(layer_name)
        result = func(*args, **kwargs)
        # Save KV cache layer on exit
        connector.save_kv_layer(layer_name, kv_cache, attn_metadata)

        return result
```

它包在**每一个 attention 层**的 forward 外层，于是每层形成一个窗口：

```text
   layer 0: [wait L0][compute L0][submit save L0]
   layer 1:          [wait L1][compute L1][submit save L1]  ← L0 传输与 L1 计算重叠
   layer 2:                   [wait L2][compute L2][submit save L2]
   wait_for_save():                                         ← 收尾
```

按"整块 32 层一次性 load 完再算"，等待是全部层传输时间之和；按层交错后，等待退化成
"最慢那一层的传输时间减去前面已经算掉的时间"。**这就是按层而不是整块的全部答案**：
不为省带宽，为了把传输藏进计算。代价是接口必须知道层边界，所以
`wait_for_layer_load(layer_name)` 与 `save_kv_layer(layer_name, kv_layer, attn_metadata)`
的签名里都有 `layer_name`（`.../v1/base.py:402-436`）。

层粒度还与 CUDA Graph 冲突：`.../v1/base.py:770-793` 留了钩子
`requires_piecewise_for_cudagraph`——用异步逐层操作的连接器必须返回 `True`，逼引擎走
分段图，让 Python 侧 hook 落在图与图之间的 eager 段。
`vllm/compilation/breakable_cudagraph.py:90-105` 从另一半确认：
`@eager_break_during_capture` 必须放在 `@maybe_transfer_kv_layer` **外层**，否则两个
hook 被录进图里，replay 直接挂死。

### 3.7 前向之后与完成信号

`post_forward`（`vllm/v1/worker/gpu/kv_connector.py:147-166`）依次做
`wait_for_save()` → `get_transfer_results(finished_req_ids)` → 把
`finished_sending` / `finished_recving` / `failed_recving` / `invalid_block_ids` 与
连接器统计写进 `KVConnectorOutput` → `clear_connector_metadata()`。`defer_finalize`
给流水线并行与异步调度用：本步先不收尾，留到 `finalize_step()`。
`get_finished` 的契约（`.../v1/base.py:451-467`）是"**没报过'我要发'的 id 不能出现在
'发完了'里**"，否则调度器会断言。

`vllm/v1/core/sched/scheduler.py:3889-3915`

```python
    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """
        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
            else:
                assert RequestStatus.is_finished(req.status)
                self._aborted_kv_loads.discard(req_id)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            self._free_blocks(self.requests[req_id])
```

两个分支语义完全不同。**D 侧 `finished_recving`**：请求从 `WAITING_FOR_REMOTE_KVS`
解冻，下轮可进 running——这是"解锁"，不是"释放"。**P 侧 `finished_sending`**：远端取走了，
本地块可回收；`request_finished` 当时返回 `True` 是"别释放，我还没发完"，现在才释放。
`else: assert RequestStatus.is_finished(...)` 处理"请求在传输途中被取消/完成"的竞态：
块直接还回去，不再等。

`request_finished` 的返回值语义见 `.../v1/base.py:698-712`：`True` 表示"我在异步保存，
块在我报回来之前不能释放"，**不是**"保存成功了"。

### 3.8 时序总图

```text
  代理        P 实例（kv_producer）              D 实例（kv_consumer）
   |-- 请求(max_tokens=1) -->|                          |
   |                |-- schedule：无外部命中，正常预填充  |
   |                |-- request_finished -> 挂起块，授租约（默认 30s）
   |<-- 响应 + kv_transfer_params(remote_host/port/block_ids/expiry) --|
   |-- 原请求(do_remote_prefill=True) ------------------>|
   |                 |<---- HB:req1,req2（每 ~5s）-------|  on_new_request 起跟踪
   |                 |     租约续到 now + 20s             |  本地命中 0 -> get_num_new_matched_tokens
   |                 |                                    |  -> (N, True) 异步
   |                 |                                    |  status = WAITING_FOR_REMOTE_KVS
   |                 |<---- NIXL READ（按层逐层发起）-----|  pre_forward -> start_load_kv
   |                 |---- 各层 KV 数据 ---------------->|  每层 wait_for_layer_load + compute
   |                 |<---- 完成通知 <request_id>:<tp>---|
   |                 |-- update_connector_output ------->|  finished_recving
   |                 |    释放块、清租约                  |  -> 进 running，从第 N+1 token 解码
   |<---- SSE token 流 ----------------------------------|
```

关键观察：**P 侧在预填充结束后并不空闲**——它要留块、收心跳、按层响应 READ；D 侧在
`WAITING_FOR_REMOTE_KVS` 期间不占计算，只把块预留着。两侧都有资源在等待，这就是
官方说"不提升吞吐"的机制性原因。

## 四、实现细节与设计取舍

### 4.1 钩子与调用点总图

```text
 EngineCore（调度线程）                     GPU worker（worker 主线程）
 schedule() :1190 get_num_new_matched      pre_forward()  :97  handle_preemptions
            :1565 update_state_after_alloc               :98  bind_connector_meta
            :1862 build_connector_meta                   :105 start_load_kv
 _connector_finished() :3705 request_finished  每层  kv_transfer_utils.py:51/57
 update_from_output()  :3902 update_conn     post_forward() :158/:159/:173
        └──── SchedulerOutput.kv_connector_metadata ────►
        ◄──── ModelRunnerOutput 里的 KVConnectorOutput ──┘
```

调度器侧方法全跑在**调度线程**里，必须快；worker 侧跑在 worker 主线程，可提交异步操作
但不该阻塞——这也是 NIXL push 要开 `nixl-push-writer` 后台线程的原因
（`docs/design/nixl_kv_push_connector.md:81-95`）。

### 4.2 pull 与 push 不只是方向不同

| 维度 | pull（默认） | push |
|---|---|---|
| 谁发起数据面 | D 侧 `NIXL READ` | P 侧 `NIXL WRITE` |
| 目标内存谁分配 | D | D 预分配后把逻辑块号注册给 P |
| 注册消息 / 线程 | 无 | `PUSH_REG:<msgpack>`（含 `decode_host/port/tp_size/local_block_ids`）+ 每 worker 一个 `nixl-push-writer` |
| 调度器额外职责 | 租约 | 租约 + D 侧注册看门狗 |
| 失败处理 | READ 失败 → `failed_recving` | WRITE 失败**不**报 `failed_recving` |

最后一条最反直觉：P 侧 `req_id` 不在 base worker 的 `_recving_metadata` 里，硬报会触发
`get_finished` 断言（`docs/design/nixl_kv_push_connector.md:358-366`），所以只加计数、由
D 侧租约兜底——用**延迟**换**不崩**。

五个实现放在一起看，差异主要在**控制面用什么谈、数据面走什么**：

| 实现 | 文件 | 控制面 | 数据面 | 与 NIXL 的差别 |
|---|---|---|---|---|
| NIXL pull | `.../v1/nixl/` | NIXL 侧信道 + handshake listener | `NIXL READ` | 基准（默认） |
| NIXL push | `.../v1/nixl/push_worker.py` | 同上 + `PUSH_REG:` 通知 | `NIXL WRITE` | 多一个后台 writer 线程 |
| Mooncake | `.../v1/mooncake/mooncake_connector.py` | 自建 ZMQ + `MooncakeBootstrapServer` 注册 | Mooncake TransferEngine | 不依赖 NIXL 的 agent |
| P2P 分层 | `.../kv_offload/tiering/p2p/` | ZMQ（`control/zmq.py`） | NIXL（`data/nixl.py`） | 是**离载层**而非 P/D 连接器 |

表里最容易混淆的是 P2P：它复用 NIXL 做数据面，但不是 P/D 连接器，而是 `kv_offload` 的
二级 tier（详见 4.4）。

### 4.3 租约：为什么不能用一个固定超时

`docs/design/nixl_kv_cache_lease.md:7-17` 把问题写清楚了：原来只有一个
`VLLM_NIXL_ABORT_REQUEST_TIMEOUT`（默认 480s）。D 崩了，P 抱着几 GB 死块等 8 分钟；
把超时调小，D 只是在排队，块就先被回收，白算一遍预填充。租约的做法是"短初始 + 心跳续"：
t=0 授 30s，t=5 心跳续到 25s（5+20），t=10 续到 30s；D 崩了最多 20s 后回收。三个参数
全由 `kv_lease_duration` 派生：心跳间隔 `duration // 6`、每次续 `duration * 2 // 3`
（`docs/design/nixl_kv_cache_lease.md:203`）。派生而非分别配置，是为了让"续期量 > 心跳
间隔"这条不变式无法被配置破坏。

心跳必须在请求进入 D 的**调度器**时就开始，而不是等它被调度执行。接口为此加了轻量
钩子 `on_new_request(request)`（`.../v1/base.py:668-676`，默认实现是空操作）。
它承担链上最容易被忽略的一段延迟：请求在 waiting 队列待多久**没有上界**。

失败走例（D 在 t=8 崩溃，之后再重启并重试同一请求）：

| 时刻 | P 侧发生什么 | D 侧发生什么 | 你能看到什么 |
|---|---|---|---|
| t=0 | 预填充完成，授租约 30s，块保持 `ref_cnt` | 收到首段响应，拿到 `kv_transfer_params` | P 日志：`request_finished` 走"委托释放"分支 |
| t=5 | 收到 `HB:req1`，到期时刻续到 t=25s | 发心跳（还没被调度执行） | 无 |
| t=8 → t=25 | D 已崩；t=25 租约到期，`get_finished` 回收该 req 的块 | 无 | P 日志告警；计数器 `vllm:nixl_num_kv_expired_reqs` 增长 |
| t=60 | 块早被别的请求复用 | 重启，重新调度同一请求并发 READ | D 侧发 READ 时用握手时钟偏移重算 `remote_blocks_expiry_time`，发现已过期 → **拒绝读取** |
| t=60+ | — | `failed_recving` 上报给调度器 | D 侧计数 `vllm:nixl_num_declined_expired_reads` 增长；随后按 `kv_load_failure_policy` 分叉：`fail`（默认）→ 请求带错误结束；`recompute` → `num_computed_tokens` 归零、请求回 waiting 队列本地重算 |

三个常被问的点：**回收是静默的**（P 不通知 D）；**D 不是收到 404**（协议里没有
"块还在吗"的查询，D 靠本地算出的过期判定**自己拒绝**）；**重试不一定成功**（重启后的
D 拿到的是代理手里那份旧 `kv_transfer_params`）。

### 4.4 KV 离载：把前缀缓存扩到别的介质

概念上极简单：**用一个更大的块池，装着同样的块哈希**。证据在
`SimpleCPUOffloadConnector` 的查找里：

`vllm/v1/simple_kv_offload/manager.py:415-424`

```python
        cpu_hit_blocks, hit_length, _ = self.cpu_coordinator.find_longest_cache_hit(
            remaining_hashes, max_hit_len
        )

        if hit_length > 0:
            pin_blocks = [
                blk for grp in cpu_hit_blocks for blk in grp if not blk.is_null
            ]
            self.cpu_block_pool.touch(pin_blocks)
            self._pending_cpu_hits[request.request_id] = (
                cpu_hit_blocks,
                hit_length,
                num_computed_tokens,
            )
            return hit_length, True
        return 0, False
```

`request.block_hashes` 是本地前缀缓存用的同一串哈希，`cpu_coordinator` 是一套与 GPU 侧
同构的 `KVCacheCoordinator` + `BlockPool`，只是块在 host 内存。所以"离载块如何被再次
命中"的答案是：**它压根不是另一套索引，就是同一套哈希在另一个池子里查**。命中后
`pin_blocks` 防止 LRU 在搬运中把块淘汰；而 `num_external_computed_tokens` 从
[第 9 章](../09-kv-cache/README.md) 的角度不关心外部是"另一台机器"、"本机内存"还是
"NVMe 文件"——离载对前缀缓存语义是透明的。

`vllm/v1/kv_offload/` 是更完整的框架，三个 spec 三条路径：

```text
              ┌─────────────────────────────────────────┐
              │ GPU HBM：本地块池（前缀缓存命中在这里）   │
              └──────┬──────────────────────────▲───────┘
       store（DMA）  │                          │  load（DMA + 回收）
              ┌──────▼──────────────────────────┴───────┐
              │ CPU primary tier（pinned host memory）   │
              │   eviction: lru / arc / 自定义 CachePolicy│
              └──┬──────────────────┬──────────────▲────┘
  cascade 下行   │                  │              │ 上行必须经 CPU 中转
        ┌────────▼───────┐ ┌────────▼───────┐ ┌────┴──────────┐
        │ fs tier        │ │ obj tier       │ │ p2p tier      │
        │ 本地/共享文件系统│ │ 对象存储        │ │ 远程对端的块   │
        └────────────────┘ └────────────────┘ └───────────────┘
```

二级层的方向是**硬约束**而非实现选择。`SecondaryTierManager` 的类 docstring
（`vllm/v1/kv_offload/tiering/base.py:162-171`）用全大写写了两件事：
`Secondary tiers cannot directly access GPU memory`，存取必须
`Store: GPU → CPU (primary) → secondary`、`Load: secondary → CPU (primary) → GPU`；
以及 `All methods run in the Scheduler process and must be lightweight and
non-blocking`——只能 `submit_load()` / `submit_store()` 提交异步任务，
用 `get_finished_jobs()` 轮询完成。后半句与 4.1 的"调度线程必须快"是同一约束的
不同解法：一个靠后台线程，一个靠交给 worker。

调度器侧抽象是 `OffloadingManager`（`vllm/v1/kv_offload/base.py:329`），生命周期钩子与
连接器几乎一一对应：`on_new_request` / `lookup` / `prepare_load` / `complete_load` /
`prepare_store` / `complete_store` / `on_request_finished` / `on_schedule_end` /
`has_pending_work`。`has_pending_work()` 返回 `True` 时引擎即使没请求也要继续步进，
否则异步搬运永远等不到下一个调度步。

`simple_kv_offload` 与 `kv_offload` 的关系要点破：前者是**独立连接器**
（`SimpleCPUOffloadConnector`），复用 `BlockPool` / `KVCacheCoordinator` 但自己写查找与
搬运；后者是可插拔 tiering 框架。两者共享"同构块池 + 同一串哈希"的思想，代码不继承。

### 4.5 容错：先清脏块，再决定请求命运

`vllm/v1/fault_tolerance/` 处理"engine core 的某个 step 抛异常"这一级故障。两个旋钮
（`vllm/config/fault_tolerance.py:13-31`）：`engine_recovery_timeout_sec`（默认 120）与
`request_failure_policy`（`recompute`/`fail`）。第一件事是清掉被写坏的块：

`vllm/v1/fault_tolerance/engine_core_sentinel.py:231-254`

```python
    def _clear_contaminated_blocks(self) -> None:
        """Evict KV blocks possibly contaminated by the failed step."""
        kv_cache_manager = scheduler.kv_cache_manager
        dirty_block_ids: set[int] = set()
        for request in scheduler.running:
            num_written = request.num_in_flight_tokens
            if num_written <= 0:
                continue
            start = max(request.num_computed_tokens - num_written, 0)
            end = request.num_computed_tokens - 1
            for mgr in kv_cache_manager.coordinator.single_type_managers:
                blocks = mgr.req_to_blocks.get(request.request_id)
                # … start/end 按 mgr.block_size 折成块区间后逐块加入
        if dirty_block_ids:
            kv_cache_manager.evict_blocks(dirty_block_ids)
```

用 `num_in_flight_tokens` 反推"这一步正在写哪些 token"，映射到块，整块驱逐。粒度是
**块**而非 token：一个块只要有一个 token 的 KV 坏了整块就不能再用。

"整块驱逐"之所以够用，是因为 `evict_blocks` 是**数据 + 哈希登记一起失效**，
不只是把块塞回空闲队列。调用链是
`KVCacheManager.evict_blocks`（`vllm/v1/core/kv_cache_manager.py:738-745`）→
`BlockPool.evict_blocks`（`block_pool.py:855-873`）→ `_maybe_evict_cached_block`
（`block_pool.py:765-786`）→ `_remove_cached_block_hashes`，最后一步做了三件事
（`block_pool.py:605-624`）：从 `cached_block_hash_to_block` 里 `pop` 掉主哈希与所有
secondary 哈希、把被摘掉的哈希收集成列表、再 `block.reset_hash()` 清掉块自己的哈希。

所以"坏块会被下一次前缀缓存命中当好消息用"指的是**没清干净的情况**：只回收数据不清
登记，下一个请求拿相同前缀查表仍会命中，于是跳过重算、读到坏 KV。清干净之后同一前缀
会 miss、正常重算——这也是"不直接重算那几个 token"的原因：块内没有"部分有效"的概念，
哈希是整块的，只能整块作废。docstring（`block_pool.py:858-860`）还写明一种例外：
"blocks with `ref_cnt > 0` are not freed from the block pool, only evicted from the
prefix cache hash table"——还有人在用的块只失去缓存资格，不进空闲队列。之后才按策略分叉（`.../engine_core_sentinel.py:150-168`）：`recompute` 把 running 队列
全部 `_preempt_request` 回 waiting 并清掉 `num_in_flight_tokens` /
`num_stale_output_tokens`；`fail` 则 `finish_requests(None, FINISHED_ABORTED)` 中止并发
abort。两者都在清脏块**之后**——抢占会释放块，脏块必须在复用前驱逐。

| 故障位置 | 现象 | 走哪条路 | 用户看到 |
|---|---|---|---|
| engine step 抛异常 | busy loop 崩 | `on_fault` → 清脏块 → 抢占或中止 | `fail`：报错；`recompute`：重算 |
| D 侧远端 READ 失败 | `failed_recving` | `_handle_failed_recving`（`scheduler.py:4022-4037`） | 按 `kv_load_failure_policy` |
| D 崩 / 不再心跳 | P 侧租约到期 | NIXL 侧 `_handle_heartbeat` 超时回收 | 无（P 侧静默回收） |

第二行有个额外分支：`kv_load_failure_policy="recompute"` 时 `_handle_failed_recving` 把
`num_computed_tokens` 归零、请求丢回 waiting，并放进 `failed_recving_kv_req_ids` 让
`allocate_slots` 不再指望远端；默认的 `fail` 直接让请求带错误结束——**默认选"快速失败"
而非"静默重算"**，为了不让坏掉的对端偷偷拉长 D 的延迟。

### 4.6 弹性与休眠

- **`elastic_ep`**：显式状态机做扩缩容，`ScaleUpExistingEngineState` 是
  `PREPARE → SYNC_KV_CACHE_MEMORY_SIZE → COMMIT_SCALE_UP → COMPLETE`
  （`elastic_state.py:33-37`）。中间的 `SYNC_KV_CACHE_MEMORY_SIZE` 是关键：EP 组变大后
  每卡显存变了，KV cache 必须重新规划——[第 9 章](../09-kv-cache/README.md)那节的运行时版。
- **`cuda_checkpoint_executor`**：名字像"权重断点"，实际是**进程级 CUDA 状态快照**
  （`Opt-in, single-node sleep executor ...`）。前置条件很硬
  （`vllm/v1/executor/cuda_checkpoint_executor.py:58-67`）：Linux + NVIDIA CUDA、
  `sleep_mode_backend == "cumem"`、不开 EP、worker 类是标准 `gpu_worker.Worker`，
  还要求 NCCL 有 `ncclCommSuspend` / `ncclCommResume`（`:40-41`）。为什么要这两个符号：
  快照要冻结**整个进程**的 CUDA/NCCL 状态再原样恢复，而 NCCL 通信器内部持有代理线程、
  channel 与已注册的显存句柄；不先 `suspend` 就存，恢复后通信器指向快照前的上下文，
  第一次集合通信就会挂。`_validate_nccl_checkpoint`（`:32-46`）因此在启动时就检查符号
  存在与 suspend 状态。它服务"暂停/恢复要快"——**崩溃恢复靠 sentinel，快恢复靠 checkpoint**。
- **EPLB**（`vllm/distributed/eplb/`）：给热门逻辑专家多复制几份冗余专家摊到各 EP
  rank（术语见 `eplb_state.py:1-25`）。边界在
  `docs/serving/expert_parallel_deployment.md:334`：冗余专家占显存，显存紧张时不适合。
  **与 KV 传输无关**——它搬的是专家权重。

### 4.7 附带的兄弟模块：EC 传输（EPD）

`vllm/distributed/ec_transfer/` 与 `kv_transfer/` 是**同构的一对**：同样的
"scheduler 侧 + worker 侧双实例"、同样的元数据下行/完成上行、同样一套 `ECConnectorBase`
（`vllm/distributed/ec_transfer/ec_connector/base.py:1-26`）。区别只在搬的东西：KV 连接器
搬每个 token 的 KV，EC 连接器搬**多模态 encoder 输出 embedding**——它不进 KV cache，
所以不能走 KV 连接器。

它的场景是 **EPD**（Encoder-Prefill-Decode 三段分离）：把 ViT 拆成独立实例，好处是
"纯文本请求绕过 encoder、TTFT 更短"和"encoder 输出可跨进程复用"
（`docs/features/disagg_encoder.md:3-24`）。钩子换了名字但结构不变：
`check_caches_exist()` / `start_load_ec()`，对照 KV 侧的
`get_num_new_matched_tokens()` / `start_load_kv()`。

本章不展开它：本 commit 的实现（`mooncake/`、`cpu/`、`tiering/`）与具体 encoder 缓存
后端强绑定，读之前要先补多模态那条线（[第 18 章](../18-lora-multimodal/README.md)），
且它的调度器记账与 KV 侧正交——两个连接器可以同时开。**唯一的耦合点是统计**：
`ECConnectorStats` 会作为 `ec_connector_stats` 并入 `SchedulerStats`
（见 [第 20 章](../20-performance-observability/README.md) §2.1 的入参表）。

## 五、边界、并发与错误路径

**并发**。调度器侧只有调度线程，worker 侧只有 worker 主线程。这是刻意简化，也解释了
为什么 `get_num_new_matched_tokens` 必须 side-effect free 且"可能被同一请求调用多次"
（`.../v1/base.py:565-596`）。NIXL push 是唯一例外，它开后台 writer 线程，代价是维护
"跨线程队列 + 单消费者 + 事件唤醒"三件套
（`docs/design/nixl_kv_push_connector.md:97-137`）。

**多连接器**。`MultiConnector` 把多个连接器串成有序列表
（`docs/features/disagg_prefill.md:39-42`）：`kv_role` 由子连接器决定（见 2.1），HMA
支持要"所有子连接器都支持"（`factory.py:163-178`）。

**HMA 强制要求**。HMA = hybrid memory allocator（混合内存分配器，见
[第 9 章](../09-kv-cache/README.md) 的混合模型一节）：把滑动窗口层、Mamba/SSM 层与
全注意力层的 KV 放进**同一个块池**，但每层属于不同的"组"，各组有自己的块表与页大小。
v1 默认开它，连接器因此必须显式声明支持，否则启动失败：
"`Connector {cls} does not support HMA but HMA is enabled. ...`"（`factory.py:56-60`）。
这是"启动失败优于运行错乱"：不支持 HMA 的连接器默认"全局只有一组块表"，会把 A 组的
块号写进 B 组的表——attention 取数时读到**别人的 KV**，输出静默错乱。

**PP 的额外限制**。推模式要求 `kv_role="kv_producer"` 并拒绝双向传输；解码侧 PP 不支持
（完成计数按消费者 TP rank 记，`docs/design/nixl_kv_push_connector.md:270-276`）；
Mamba/SSM 混合在 PP 下不支持。

**睡眠/唤醒**。`unregister_kv_caches` / `restore_kv_caches` 的原因很实际：`sleep` 会
remap 甚至释放 KV 显存，已注册的 RDMA region 随之失效；两者都要求幂等。

**传输超时**。推模式有两个独立计时器（D 侧注册看门狗、P 侧块租约），pull 模式只有租约
加 abort 超时。前者失败后**不重发**注册（`docs/design/nixl_kv_push_connector.md:325-333`），
只丢条目并告警，最终由请求级 abort 或 HTTP 超时收场——"不做无限重试"的明确选择。

**离载的启动校验**。二级层在多节点 worker 上还不支持，启动直接失败
（`docs/features/kv_offloading_usage.md:120`）。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/config/kv_transfer.py` | 219 行 | `KVTransferConfig` 全部字段与角色判定 |
| `vllm/distributed/kv_transfer/kv_connector/v1/base.py` | 872 行 | 全部钩子的契约与默认实现 |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py` | 649 行 | 握手 listener、租约、心跳打包 |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py` | 4562 行 | NIXL agent、region 配对、按层传输（本章最大文件） |
| `vllm/v1/fault_tolerance/engine_core_sentinel.py` | 586 行 | 故障状态机、脏块清理、retry/scale_down |
| `docs/design/nixl_kv_push_connector.md` | 385 行 | 推模式设计（线程、匹配、看门狗） |

## 常见误读

**误读 1：分离式 P/D 能提升吞吐。** 官方明确否定
（`docs/features/disagg_prefill.md:19`）。它买的是 TTFT 与 ITL 解耦、尾 ITL 可控；吞吐
通常略降，因为多一次跨机传输和两侧等待。

**误读 2：`kv_buffer_size` 是必填的缓冲区大小。** 当前 commit 没有这个字段。缓冲区设备
是 `kv_buffer_device`，大小由连接器自己定；对端地址走 `kv_transfer_params` 的
`remote_host` / `remote_port`，而且握手监听用的是 `VLLM_NIXL_SIDE_CHANNEL_PORT`
（默认 5600），不是 `kv_port`（见 3.2）。

**误读 3：`get_num_new_matched_tokens` 返回 `None` 表示出错。** `None` 是"还没查完，
下轮再问"（`.../v1/base.py:590-595`），调度器会 `skip_request` 而**不**惩罚请求；
真正的失败是 `failed_recving`。

**误读 4：心跳是精确的毫秒级保活。** 它在前向循环里发
（`docs/design/nixl_kv_cache_lease.md:41-43`），一次长前向就会把心跳推后，所以租约参数
留了一个数量级余量。

## 自测

**1.** 一次 8k prompt 的预填充是算力受限，随后 1000 token 的解码是带宽受限。用
"每 token 需要搬多少 KV 字节 / 需要多少 FLOPs"说明为什么把这两段放同一引擎会互相拖累，
拆开之后**新增了哪项开销**。

<details>
<summary>答案</summary>

预填充一次 forward 处理 8k token，FLOPs 与 token 数成正比，KV 写回也是 O(token)，
算术强度高；解码每步只算 1 个 token（FLOPs 是 O(1)），却要把整个上下文长度的 KV 从
HBM 读一遍，算术强度急剧下降，卡在带宽上。混跑时解码每一步都被预填充的长 kernel 挡住
（尾 ITL 变差），预填充也要等解码让出带宽。拆开后新增两项开销：**一份 KV 要跨机传一次**
（按层流水线能藏住大部分，但仍占带宽），以及 **P 侧要保留这些块等 D 来取**（租约期内的
显存占用，见 4.3）——两侧都有资源在等，这就是"不提升吞吐"的机制。
</details>

**2.** `kv_role` 为什么必填？给一个"看起来可以默认成 `kv_both`"但会出问题的场景。

<details>
<summary>答案</summary>

角色决定 `requires_kv_delivery` 的默认值（`.../v1/base.py:230-238`），进而决定"请求在
hand-off 未完成时被抢占要不要重算"。把纯预填充实例误设成 `kv_both`，它会以为自己也
可能是接收方，在请求完成时走"委托释放"并等一个永远不会来的接收完成，块就一直不还；
把纯解码实例设成 `kv_producer`，它会在每个请求结束时尝试往外发 KV，白占带宽。
两边角色的对称性是协议前提。
</details>

**3.** 若把 `get_num_new_matched_tokens` 的第二个参数从 `block_aligned_local` 改回
`num_new_local_computed_tokens`，会出什么 bug？

<details>
<summary>答案</summary>

连接器会以为本地只命中了整块部分，把远端命中报得比实际长。调度器随后在 `partial_tail`
分支里 truncate 本地块内尾巴、改成从远端载入，但远端那个位置其实没被覆盖，形成
"以为有 KV、其实是别的请求的旧数据"的读。表现为乱码或 NaN logits，且难复现。
</details>

**4.** 为什么 `handle_preemptions` 必须在 `bind_connector_metadata` 之前？

<details>
<summary>答案</summary>

它处理"上一步被抢占/驱逐的块"，这些块马上会被新请求覆写，需要**上一轮**元数据定位受
影响请求；而 `bind_connector_metadata` 会把 `_connector_metadata` 换成**本轮**清单。
顺序颠倒后它看到新清单、找不到旧状态，异步保存就丢掉那批 KV
（顺序见 `vllm/v1/worker/gpu/kv_connector.py:97-98`）。
</details>

**5.** 层粒度的 `wait_for_layer_load` 把传输藏进计算。说明它在 CUDA Graph 下为什么必须
配合 `requires_piecewise_for_cudagraph`。

<details>
<summary>答案</summary>

`wait_for_layer_load` 阻塞 CPU 线程等 RDMA 完成，`save_kv_layer` 做 host 侧提交，两者
都是 Python 副作用。整图捕获会把层间 Python 调用录进图，replay 时副作用不重放，于是
要么读不到数据、要么在不该等的地方等死。分段图在图与图之间留出 eager 段，让 hook 落在
graph 之外（`vllm/compilation/breakable_cudagraph.py:90-105`）。
</details>

**6.** P 侧收到 D 的 READ，但租约 3 秒前已到期、块已回收。协议怎么防止 D 读到别人的
数据？

<details>
<summary>答案</summary>

D 发 READ **之前**把 `remote_blocks_expiry_time` 搬到自己时钟域重算，若已进入安全边界
（5s，或短租约的 `kv_lease_duration / 6`）就直接拒绝，报 `failed_recving` 并计入
`vllm:nixl_num_declined_expired_reads`；READ 完成时再检查一次
（`docs/design/nixl_kv_cache_lease.md:54-83`）。宁可拒绝也不读错。
</details>

**7.** 一个 D 实例的请求在 waiting 队列排了 10 分钟才被调度。默认参数下 P 侧的块还在吗？

<details>
<summary>答案</summary>

只要 D 的调度器在给这个请求发心跳（`on_new_request` 已登记），租约被反复续到 20s 之外，
10 分钟后块**还在**。若 D 的调度器没登记（代理把请求压在自己手里、还没交给 D 的引擎），
就没人续期，到期回收；随后 D 发 READ 被过期检查拒绝，按 `kv_load_failure_policy` 处理：
默认 `fail` 报错，配 `recompute` 则在 D 本地重算。路由层可能长时间压请求时，调大
`kv_lease_duration` 或用 `recompute`（`docs/design/nixl_kv_cache_lease.md:88-91`）。
</details>

## 延伸阅读

- `docs/design/nixl_kv_push_connector.md`：推模式的线程模型、匹配表、看门狗与失败处理；
  本章 4.2 的表格几乎全部来自它。
- `docs/design/nixl_kv_cache_lease.md`：租约与心跳的完整推导，包括它**没有**覆盖的七种
  情况——一份很好的"设计边界声明"范例。
- `docs/design/shm_tensor_arena.md`：另一条"避免重复拷贝"的路——引擎到 worker 的多模态
  张量走共享内存 arena，本机 N 次拷贝变成 1 次拷贝 + pinned DMA。
- `docs/features/kv_offloading_usage.md`：三个 spec、全部 `kv_connector_extra_config` 键。
- `docs/serving/expert_parallel_deployment.md:232-334`：EPLB 的动机、参数与边界。
- 上一站：[第 9 章 KV cache、PagedAttention 与前缀缓存](../09-kv-cache/README.md)；
  下一站：[第 20 章 性能剖析、基准与可观测性](../20-performance-observability/README.md)
  会把本章产生的 `finished_sending`、租约过期、离载命中等计数变成可查询指标。
