# 第 9 章：KV cache、PagedAttention 与前缀缓存

上一章讲调度器时，KV cache 只是一个接口：`schedule()` 在某处调用 `allocate_slots()`，
拿到块号就继续，拿到 `None` 就去抢占。这一章把接口打开，看它背后分配了什么、为什么
能按块分配、"同一个 prompt 第二次进来少算一大截"怎么实现。

先纠正一个常见预期：**PagedAttention 在今天不是一个 kernel**。官方
`docs/design/paged_attention.md` 开头自己写了警告，说那份文档描述的是 vLLM 最早那版
独立 CUDA kernel，而该文件已从 `csrc/attention/` 移除；现在分页 KV cache 由各
attention 后端直接消费调度器给出的 block table。所以本章不写 attention 计算（那是
[第 13 章](../13-attention-backends/README.md) 和
[第 12 章](../12-model-runner/README.md) 的事），只写"谁分配块、块号怎么变成地址、
块什么时候可以被别人用"。

分页首先是**容量**问题：不按块分配，一个 8192 token 的请求准入时就得预留 8192 token 的
连续显存，"同时跑几个请求"于是由最坏情况决定。前缀缓存建在分页之上——块既有编号又有内容
哈希，才能跨请求共享。本章代码只跑在 engine core 的调度线程里（
[第 7 章](../07-engine-core/README.md)），维护的是元数据而非 KV 张量；张量由 worker 按
`KVCacheConfig` 建好（[第 11 章](../11-executor-worker/README.md)）。

## 本课定位

### 你将学会

- 说清一个"块"里存了什么，一个逻辑块如何映射到每层的一段显存。
- 手算给定模型的每块字节数与 `num_gpu_blocks`，说清 `gpu_memory_utilization`、
  `watermark`、`num_gpu_blocks_override` 各作用在哪一步。
- 读懂 `BlockPool` 的空闲队列、引用计数与 LRU 淘汰，指出一次分配里哪一行是"淘汰"。
- 完整走一遍 `allocate_slots()`：需要几块、命中几块、块从哪来、失败时返回什么。
- 从 `parent hash + 本块 token + 额外键` 复现哈希链，说明为什么必须链式。
- 解释混合模型（全注意力 + 滑动窗口 / Mamba）下多组命中如何收敛到同一前缀长度。
- 显存不足时判断问题出在容量规划、准入水位还是抢占策略。

### 前置知识

- [第 8 章 调度器](../08-scheduler/README.md)：token 预算、running/waiting 队列、
  抢占与重算。本章默认你知道 `allocate_slots` 是"这一步再给这个请求要几块"。
- [第 7 章 EngineCore](../07-engine-core/README.md)：KV cache 在初始化顺序里的位置。
- attention 的基本形状：`num_kv_heads`、`head_size`、GQA/MQA、MLA 的压缩 latent。
  不懂 MLA 不影响读分配逻辑，只影响第二节的 spec 表。

第 8 章与本章互为前置：那边要"块不够"的直觉，这边要"抢占代价"的直觉。若第 8 章的抢占
代价仍不清楚，先读本章 §5.1 最后两段，再回第 8 章 §4.2。

### 本章不深入

- kernel 怎么按 block table 取数、怎么切 tile → 第 13 章。
- `InputBatch`、attention metadata、slot mapping 下发与 CUDA Graph 的交互 → 第 12 章。
- worker 侧 `initialize_kv_cache` 怎么把 `KVCacheTensor` 变成真实显存 → 第 11 章。
- KV connector / 离载 / 分离式 P-D 的外部块 → 第 19 章；本章只在
  `num_external_computed_tokens` 这一层提到。
- 指标定义与压测读数 → 第 20 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码落点 |
|---|---|---|---|
| 逻辑块 | logical block | 调度器分配的单位：`block_size` 个 token 位置在**该组所有层**上的 KV 之和，`num_gpu_blocks` 数的是它 | `KVCacheGroup.page_size_bytes`（`vllm/v1/kv_cache_interface.py:742-745`） |
| 页 | page | 逻辑块在**单一层**上占的那一段字节；一个逻辑块 = 该组层数个页 | `KVCacheSpec.page_size_bytes`、`KVCacheSpec.block_size`（`vllm/v1/kv_cache_interface.py:194`） |
| 物理块 | physical block | 块池里的一个 `KVCacheBlock`，`block_id ∈ [0, num_gpu_blocks)`；逻辑块通过块表指向它 | `vllm/v1/core/kv_cache_utils.py:163-164` |
| 块池 | block pool | 启动时一次性创建的 `num_gpu_blocks` 个块 + 一个空闲队列 | `BlockPool`（`vllm/v1/core/block_pool.py:107`） |
| 块表 | block table | 每请求每组的 `int32` 数组：逻辑块号 → 物理块号 | `BlockTables`（`vllm/v1/worker/gpu/block_table.py:34`） |
| 槽 | slot | 扁平 KV 张量里的一个 token 位置，`槽 = 物理块号 × block_size + 块内偏移` | `vllm/v1/worker/gpu/block_table.py:427` |
| 块哈希 | block hash | 对"父哈希 + 本块 token + 额外键"求哈希，用于前缀缓存查找 | `hash_block_tokens`（`vllm/v1/core/kv_cache_utils.py:747`） |
| 引用计数 | `ref_cnt` | 多少请求在用这个块；归零才能进空闲队列 | `KVCacheBlock.ref_cnt` |
| 空闲队列 | free block queue | 双向链表，队首是最该被复用的块 | `FreeKVCacheBlockQueue`（`vllm/v1/core/kv_cache_utils.py:248`） |
| KV cache 组 | KV cache group | 共享同一张块表的一组层，组内层数可以很多 | `KVCacheGroup`（`vllm/v1/kv_cache_interface.py:683`） |

两个约定，贯穿全章：**不加定语的"块"一律指逻辑块**；说"某一层的段"或"页"时指单层的那一段。
`num_gpu_blocks`（§3.1 里算出的块数）数的是逻辑块——每个逻辑块在每层各有一段显存，所以
"块数 × 逻辑块字节"才是 KV 池总量，不要再乘层数。

## 一、模块总览：它在系统里的位置

四层，职责严格单向：

```text
   Scheduler.schedule()              ← 第 8 章：只认 allocate_slots / get_computed_blocks / free
        |
   KVCacheManager                    vllm/v1/core/kv_cache_manager.py
        |   对调度器的唯一门面；处理 watermark、reserved_blocks、encoder token
   KVCacheCoordinator                vllm/v1/core/kv_cache_coordinator.py
        |   拥有唯一的 BlockPool；按 group 建 manager；把多组命中收敛成一个长度
        +--> SingleTypeKVCacheManager   vllm/v1/core/single_type_kv_cache_manager.py
        +--> BlockPool                  vllm/v1/core/block_pool.py
```

它不决定 token 预算（第 8 章）、不碰张量（第 11、12 章）、不做 attention（第 13 章）。

```text
启动期（一次）
  各层上报 KVCacheLayerConfig（spec + manager policy）
    -> get_global_kv_cache_groups()   合并所有 worker 的层，分组、统一页大小
    -> determine_available_memory()   profiling 出"能给 KV 用多少字节"
    -> get_kv_cache_configs()         num_blocks = 可用字节 // 每块字节
    -> KVCacheConfig{num_blocks, kv_cache_tensors, kv_cache_groups}
       worker 按 tensors 建显存；scheduler 用它建池

运行期（每个调度步）
  get_computed_blocks() -> allocate_slots() -> [new_block_ids] -> worker 追加块表
                                ^                                    |
                                +--------- request.free() / 抢占 <----+
```

`KVCacheConfig` 是唯一契约：engine core 给 worker 发一份（建显存），自己也建一份
（`vllm/v1/engine/core.py:353-367`）；多 worker 之间取 `num_blocks` 最小值再重新规划
（`vllm/v1/core/kv_cache_planning.py:1452-1467`），因为调度器只有一本账。

## 二、关键数据结构

先看一眼 KV 显存在物理上长什么样，后面所有数字才有落点。每个 `KVCacheTensor` 是一块
**扁平 int8 buffer**，worker 用 `torch.as_strided` 把它切成 `[层][块][头][槽][维]` 的视图
（逻辑形状是 `(B, H, N, C)`，`vllm/v1/kv_cache_interface.py:299-315` 与 `359-424`）：

```text
一个 KVCacheTensor（组内 L 层共用一块显存）
|<- layer_stride ->|<-- layer_stride -->| ...
+------------------+-------------------+---------------------------------+
| 层 0             | 层 1              | ...                             |
| 块0 块1 … 块B-1  | 块0 块1 … 块B-1   |                                 |
+------------------+-------------------+---------------------------------+
  ^    ^
  |    +-- block_stride = 该层的页字节 = page_size_bytes（layer-outermost；
  |        block-outermost 布局下块按"整块打包"排，见 KVCacheTensor 的 docstring）
  +------- 层基址偏移 = offset + l * layer_stride

块 b、层 l 的起始字节 = offset + l * layer_stride + b * block_stride
块内再按 [头=num_heads][槽=block_size][维=head_size+head_size_v] 排（B,H,N,C）
```

所以"一个逻辑块"不是一个连续段，而是 `L` 个段（每层一段）；`KVCacheGroup.page_size_bytes`
把 L 段加起来才是它占的总字节。也正因为池子只有一种块大小，`bytes_per_block` 取"最大组"
再对齐到 LCM（§3.1、§4.4）：各组必须用同一种页，否则块号无法在同一个池里通用。

### 2.1 `KVCacheSpec`：一个块的格式

spec 只描述"这层 KV 长什么样"，规定块里几个 token、是否被 DCP 切分、物理块之间如何
对齐。真正决定字节数的是"头数 × 状态数 × 每格字节"：

`vllm/v1/kv_cache_interface.py:493-515`

```python
    @property
    def num_heads(self) -> int:
        if self.num_head_slots is not None:
            return self.num_head_slots
        return self.num_kv_heads

    @property
    def state_content_size_bytes(self) -> int:
        """Bytes per (head slot, stored state) cell of the page."""
        if self.state_content_bytes is not None:
            return self.state_content_bytes
        return (self.head_size + self.head_size_v) * get_dtype_size(self.dtype)

    @property
    def unpadded_page_size_bytes(self) -> int:
        return self.num_heads * self.num_states * self.state_content_size_bytes

    @property
    def page_size_bytes(self) -> int:
        if self.page_size_padded is not None:
            assert self.page_size_padded >= self.unpadded_page_size_bytes
            return self.page_size_padded
        return self.unpadded_page_size_bytes
```

`num_states` 默认是 `block_size / tokens_per_state`（`vllm/v1/kv_cache_interface.py:243-249`）；
普通注意力 `tokens_per_state == 1`，公式即
`num_kv_heads × block_size × (head_size + head_size_v) × dtype 字节`。`head_size_v` 只是为
K/V 头维不等长的模型存在；MLA 设为 0，因为每 token 只存一条压缩 latent。

Mamba 的页是另一套：`state_content_size_bytes` 是各状态张量按 `state_alignment` 向上
取整后的字节和，`page_size_bytes` 只是它或 `page_size_padded`，**里面没有
`block_size`**（`vllm/v1/kv_cache_interface.py:571-588`）——这正是混合模型必须把页补齐
到同一大小的根源（4.4）。

### 2.2 各 KV spec 的块内容与计算方式

| spec | 一个块里存什么 | 每块字节怎么算 | 谁建 / 谁管 |
|---|---|---|---|
| `AttentionSpec`（全注意力） | 该层 `block_size` 个 token 的 K 与 V，每 KV head 一份 | `num_kv_heads × block_size × (head_size + head_size_v) × dtype` | 各 attention 层的 `get_kv_cache_config()`；`FullAttentionManager` |
| `MLAAttentionSpec` | 每 token 一条压缩 latent（K/V 共享），无独立 V | `block_size × head_size × dtype`，`head_size ≈ kv_lora_rank + qk_rope_dim` | `vllm/model_executor/layers/attention/mla_attention.py:1728-1762`；`FullAttentionManager` |
| 滑动窗口模型 | 格式与普通/MLA 注意力一致，只是只有窗口内的块常驻 | 同上；差别在 manager 不在 spec | `SlidingWindowManager.layer_config(...)` |
| `MambaSpec` | 一个位置上的完整循环状态（conv + ssm） | `Σ round_up(prod(shape) × dtype, state_alignment)`，与 `block_size` 无关 | `vllm/model_executor/layers/mamba/abstract.py:83-104`；`MambaManager` |
| `HiddenStateCacheSpec` | 供 `extract_hidden_states` 的隐藏态 | 与 MLA 同形（`head_size_v = 0`） | 模型实现；`FullAttentionManager` |
| cross-attention 组 | 编码器 token 的 K/V，数量由编码器输入长度决定 | 同 `AttentionSpec`，按 `num_encoder_tokens` 算块数 | `CrossAttentionManager` |

初读只需要表里前两行（`AttentionSpec`、`MLAAttentionSpec`）：本章的主线是全注意力 +
图一/图二，滑动窗口与 Mamba 的差别在 manager 而不在 spec，`HiddenStateCacheSpec` 与
cross-attention 分别属于第 18、19 章的场景。

手算一遍，用 `hidden 4096`、32 层、MHA 32 个 KV head、`head_dim 128`、bf16、`block_size=16`：

```text
每 token 每层 = 2(K,V) × 32 head × 128 维 × 2 字节 = 16 KiB
每 token 全层 = 16 KiB × 32 层                    = 512 KiB
每层页       = 16 token × 16 KiB                 = 256 KiB
逻辑块       = 256 KiB × 32 层                   = 8 MiB   ← num_gpu_blocks 数的是它
24 GiB 可用  = 24 GiB ÷ 8 MiB                    = 3072 块
可容纳 token = 3072 × 16                         = 49152
```

换成同一模型的 GQA 版本（8 个 KV head、`block_size=64`）：每 token 降到 128 KiB/token，
每层页仍是 256 KiB、逻辑块仍是 8 MiB，只是同样 8 MiB 现在装 64 个 token 而不是 16 个。
`block_size` 不改变内存总量，只改变"最后一块的尾部浪费"与块表长度（默认 64，
`CacheConfig.DEFAULT_BLOCK_SIZE`，`vllm/config/cache.py:185`）。

拿 GQA 那组（128 KiB/token）对比"每请求一段连续显存"，浪费来自两处。**内部浪费**是
预留到上限：一个上限 8192 token、实际只用 500 token 的请求要占 128 块（1 GiB），近 94%
的容量空置（500 × 128 KiB ≈ 62.5 MiB）。**外部分片**是变长请求释放后留下的空洞尺寸不一：
三个 2 GiB 请求结束后池里空出 6 GiB，却分成三段，来一个要 2.5 GiB 的请求时总量够而无处
安放。分页把"按尺寸匹配"变成"按块计数"——块大小统一，任何空闲块都能给任何请求，残余浪费
只剩每个请求最后一块的尾部（平均半块 ≈ 4 MiB）。

### 2.3 `KVCacheGroup`：块表的粒度

`vllm/v1/kv_cache_interface.py:682-702`

```python
@dataclass(slots=True)
class KVCacheGroup:
    """Represents a group of model layers that share the same KV cache block table.
    These layers are regarded as one layer in the KV cache manager.
    """

    # The cache layout of each model layer in the group
    kv_cache_specs: dict[str, KVCacheSpec]
    # The allocation policy, which names the manager allocating the blocks
    manager_config: ManagerConfig
    # Tokens per block of the group's block table
    block_size: int
    # Whether DCP shards the group's token positions across ranks
    dcp_sharded: bool = False
    # Host groups use the dedicated HiSparse pool; others share the device pool.
    host_resident: bool = False
    # Whether this group is part of the externally transferable KV state.
    # Ephemeral accelerator-side replicas are rebuilt from their transferable
    # source group after a connector load.
    enable_kv_transfer: bool = True
    role: KVCacheGroupRole = KVCacheGroupRole.DEFAULT
```

读分配逻辑只需要三个字段：`kv_cache_specs`（组内每层的 spec）、`manager_config`
（谁负责分配、用什么策略）、`block_size`（块表里一个下标覆盖多少 token）。另外 4 个字段
只服务部署形态——`dcp_sharded`（解码上下文并行切位置）、`host_resident`（Host 池）、
`enable_kv_transfer`（KV 连接器）、`role`（稀疏索引角色），本章不依赖它们（第 19 章）。
`page_size_bytes` 是该组所有层页之和（`vllm/v1/kv_cache_interface.py:742-745`）；组内层数
可以很多（Gemma-2 是 1 全注意力 + 1 滑动窗口交替，分成两个 9 层的组），所以一个逻辑块在
显存里是 N 段。

不变量：组内 `block_size`、`dcp_sharded` 必须相同且 `manager_config` 必须相等。规划期
先由 `can_share_block_table()` 判一次（`vllm/v1/core/kv_cache_planning.py:141-150`），
构造时 `from_layers()` 再 `assert` 一次（`vllm/v1/kv_cache_interface.py:715-720`）。

### 2.4 `KVCacheConfig`：全局唯一的账本定义

`vllm/v1/kv_cache_interface.py:835-850`

```python
@dataclass
class KVCacheConfig:
    """The KV cache configuration of a model."""

    num_blocks: int
    """The number of KV cache blocks"""
    kv_cache_tensors: list[KVCacheTensor]
    """How should model runner initialize the KV cache tensors for each layer"""
    kv_cache_groups: list[KVCacheGroup]
    """
    The kv cache groups of the model.
    For models with only one type of attention, there is only one group that
    contains all layers.
    For models with multiple types of attention, there will be multiple groups,
    see `_get_kv_cache_groups_uniform_page_size` for more details.
    """
```

后面还有十几个字段（`kv_cache_layout`、`hash_block_size`、
`prefix_cache_retention_interval`、`hisparse_*`、`pipeline_stages` 等，
`vllm/v1/kv_cache_interface.py:851-874`），服务于 PP / 层级离载 / KV 事件。三个核心
字段的读者要分清：`num_blocks` 只有 `BlockPool` 用；`kv_cache_tensors` 只有 worker 读
（建显存）；`kv_cache_groups` 两边都读。

### 2.5 `KVCacheBlock` 与 `BlockPool`

`KVCacheBlock` 是纯元数据（`vllm/v1/core/kv_cache_utils.py:159-184`）：`block_id`、
`ref_cnt`、`block_hash`（带 group id 的字节串）、`block_hash_num_tokens`、链表指针
`prev_free_block`/`next_free_block`、以及 `is_null`，没有张量字段。

`BlockPool` 持有四份结构（`vllm/v1/core/block_pool.py:146-165`）：

- `blocks`：启动时一次建好的 `num_gpu_blocks` 个对象，之后永不增删，避免每步创建
  Python 对象。
- `free_block_queue`：双向链表，直接复用块上的 `prev/next` 指针；不用 `deque` 是因为要在
  O(1) 内从链表中间摘块（命中时 `touch` 就要这么做）。
- `cached_block_hash_to_block`：哈希 → 块，同一哈希允许多个块（重复块），内部是"一个主
  id + 可选的一组 dup id"（`vllm/v1/core/block_pool.py:38-64`）。
- `null_block`：构造时从队首拿走的 0 号块（`vllm/v1/core/block_pool.py:164-165`，
  `get_num_free_blocks()` 返回的可用块数不含它），
  当作"没有块"的占位。滑动窗口的跳过区、Mamba 的历史状态区都用它填块表，这样块表行长
  永远等于"位置 / block_size"，kernel 不必特判。

| 不变量 | 维护者 |
|---|---|
| `ref_cnt > 0` 的块不在空闲队列里 | `touch()` 摘除、`free_blocks()` 归零后入队 |
| `block_hash != None` 的块一定在哈希映射里 | `_insert_block_hash()` / `_remove_cached_block_hashes()` |
| 空闲队列里块的 `ref_cnt == 0` | 同上 |
| 一个请求的 `req_to_blocks` 只追加不改写 | `SingleTypeKVCacheManager.allocate_new_blocks` |

最后一条决定了**不做去重**：两个请求算出同一哈希时，第二个不会被改指向第一个的块，而是
保留自己那份形成"重复块"，请求释放后自然合一（`docs/design/prefix_caching.md` 的
Duplicated blocks 一节）。`KVCacheBlocks` 是给调度器的返回类型
（`vllm/v1/core/kv_cache_manager.py:35-55`），按组嵌套，
`len(blocks) == num_kv_cache_groups`。

## 三、主流程逐步拆解

### 3.1 `num_gpu_blocks` 从 profiling 结果里算出来

`gpu_memory_utilization` 不直接决定块数，只决定"这个进程允许占多少显存"：

1. `request_memory()` 取 `requested_memory = ceil(total_memory × gpu_memory_utilization)`
   并检查空闲显存够不够（`vllm/v1/worker/utils.py:800-857`），非 extensible 默认 0.92。
2. `determine_available_memory()`：dummy forward + CUDA Graph 峰值估算，得出
   `available = requested_memory - non_kv_cache_memory - cudagraph_estimate`
   （`vllm/v1/worker/gpu_worker.py:843-847`）——权重、激活峰值、图捕获都在这里扣掉。
3. `num_blocks = available_memory // bytes_per_block`。

`vllm/v1/core/kv_cache_planning.py:1440-1450`

```python
        bytes_per_block = _pool_bytes_per_block_from_builder(
            builder, vllm_config, projected_groups
        )
        num_blocks = (
            available_memory_one_worker // bytes_per_block if projected_groups else 1
        )
        kv_cache_configs.append(
            builder.get_kv_cache_config_from_groups(
                vllm_config, projected_groups, num_blocks
            )
        )
```

`bytes_per_block` 是**最大的那个组的整页字节**（各组页已统一），block-outermost 布局下
还向上对齐到所有 spec 对齐要求的最小公倍数（`vllm/v1/core/kv_cache_planning.py:420-437`）。
所以它不是某一层的页，而是"一个逻辑块在设备上占的全部字节"。分配前还要扣掉一块：
`null_block` 永远被占，容量检查与 auto-fit 都按 `available - bytes_per_block` 算
（`vllm/v1/core/kv_cache_planning.py:1410-1420`）；可用内存连"一个 `max_model_len` 请求"
都放不下时抛 `ValueError` 并给出估算的最大长度（`vllm/v1/core/kv_cache_planning.py:118-138`）。
`num_gpu_blocks_override` 则绕过 profiling：把 `num_blocks` 固定成给定值，并把
`available_memory` 折算成 `override × bytes_per_block`，让 auto-fit 与准入检查按同一有效
容量规划（`vllm/v1/core/kv_cache_planning.py:1392-1408`），主要用于测试抢占。块数定下后
打一行日志：`GPU KV cache size: N tokens, Maximum concurrency ... kx`
（`vllm/v1/core/kv_cache_utils.py:1218-1225`）。

### 3.2 请求侧构造哈希链

`Request` 创建时和每次追加 token 后都调 `update_block_hashes()`
（`vllm/v1/request.py:305-308`），把新满块的哈希追加到 `block_hashes`。哈希本体：

`vllm/v1/core/kv_cache_utils.py:747-777`（省略 docstring 中段）

```python
def hash_block_tokens(
    hash_function: Callable[[Any], bytes],
    parent_block_hash: BlockHash | None,
    curr_block_token_ids: Sequence[int],
    extra_keys: tuple[Any, ...] | None = None,
) -> BlockHash:
    # …
    if not parent_block_hash:
        parent_block_hash = NONE_HASH

    curr_block_token_ids_tuple = tuple(curr_block_token_ids)
    return BlockHash(
        hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))
    )
```

链式构造在 `request_block_hasher` 的闭包里，只算满块，并从上一次结束处继续：

`vllm/v1/core/kv_cache_utils.py:1052-1096`（省略额外键收集的 21 行）

```python
        prev_block_hash_value = (
            request.block_hashes[-1] if request.block_hashes else None
        )
        new_block_hashes: list[BlockHash] = []
        while True:
            end_token_idx = start_token_idx + hash_block_size
            if end_token_idx > num_tokens:
                # We only hash full blocks
                break
            # …（MM / LoRA / cache_salt / prompt embeds 额外键，见 1062-1083 行）
            block_tokens = token_slice(
                request._all_token_ids, start_token_idx, end_token_idx
            )
            block_hash = hash_block_tokens(
                caching_hash_fn, prev_block_hash_value, block_tokens, extra_keys
            )

            new_block_hashes.append(block_hash)
            start_token_idx += hash_block_size
            prev_block_hash_value = block_hash

        return new_block_hashes
```

三个细节：首块父哈希用 `NONE_HASH`，它不是 0，而是哈希函数对固定种子的求值
（`vllm/v1/core/kv_cache_utils.py:144-156`），密码学哈希下跨进程可复现，xxhash 这类
非抗碰撞算法改用每进程随机种子并告警；`extra_keys` 让块唯一，含 LoRA 名、多模态特征
哈希、prompt embeds 摘要，以及只加在首块的 `cache_salt`
（`vllm/v1/core/kv_cache_utils.py:677-715`），多租户隔离全靠最后一项；哈希粒度是
`hash_block_size`，不必等于某组 `block_size`——混合模型里
`scheduler_block_size = LCM(各组块大小)`、`hash_block_size = GCD(...)` 或用户给的
`prefix_match_unit`（`vllm/v1/core/kv_cache_utils.py:859-984`），更粗的组通过
`BlockHashListWithBlockSize` 复用细粒度哈希里最后一个值，不重算。

"每进程随机种子"不等于"跨进程失效"：哈希表就在 engine core 进程内，正常推理不跨进程比对
哈希。需要跨进程一致前缀标识的只有 KV connector（P-D、离载）场景，那里应显式用 `sha256`
或给 `PYTHONHASHSEED` 一个共享值（`vllm/v1/core/kv_cache_utils.py:115-129`）。

### 3.3 `get_computed_blocks()` 查命中

`vllm/v1/core/kv_cache_manager.py:338-356`

```python
        # We skip finding the prefix cache hit when prefix caching is
        # disabled or the request is marked as skipping kv cache read
        # (which happens when the request requires prompt logprobs
        # or calls a pooling model with all pooling).
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        # This can trigger recomputation of an entire block, rather than just
        # the single last token, because allocate_slots() requires
        # num_computed_tokens to be block-size aligned. Removing this limitation
        # could slightly improve performance in the future.
        max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
        computed_blocks, num_new_computed_tokens, num_uncached = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length, request.num_tokens
            )
        )
```

它返回三元组：每组命中块、命中 token 数、以及"某组未缓存但其他组已缓存的共同前缀"
（混合模型用，单组恒 0）。三点要注意：`prefix_cache_lookup_enabled()` 还要求
`request.prefix_cache_hit_limit != 0`（`vllm/v1/core/kv_cache_manager.py:260-262`），
带 `prompt_logprobs` 的请求上限会被压到要打分的起点甚至 0；最后一个 token 永远重算
（`vllm/v1/request.py:357-361` 的 `num_tokens - 1`），否则没有 logits 可采样；命中长度
要按 `cache_hit_alignment_tokens` 对齐，所以常出现"为 1 个 token 重算一整块"。

单组的命中扫描是"从左到右、遇 miss 就停"：

`vllm/v1/core/single_type_kv_cache_manager.py:925-962`（Phase 1 与收尾）

```python
        # Phase 1: longest run of cached full blocks from the start. A missing
        # block implies every later block misses too (chained hashes).
        for block_hash in itertools.islice(full_block_hashes, max_length // block_size):
            cached_block = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
            if not cached_block:
                break
            for computed, cached in zip(computed_blocks, cached_block):
                computed.append(cached)
        hit_length = len(computed_blocks[0]) * block_size
        # …（Phase 2：细粒度命中时探测首块内部的哈希边界，见 937-956 行）
        hit_length -= hit_length % alignment_tokens
        num_blocks = cdiv(hit_length, block_size)
        for computed in computed_blocks:
            del computed[num_blocks:]
        return computed_blocks, hit_length
```

Phase 1 能提前 `break` 的唯一理由是哈希链（父块不同则子块哈希必不同，论证见 §4.1）。
Phase 2 处理 `hash_block_size < block_size`：物理块内部还可能有对得上的短前缀（Mamba 状态
快照就落在这里），于是从高到低探测块内边界。

### 3.4 `allocate_slots()` 的完整决策

先把它拆成一个能算的例子（就是图二 R2 的第一步）：`block_size=4`，R2 的 prompt 6 个 token，
前缀缓存命中 1 块（4 token），这一步要算 2 个新 token，不开投机解码。

```text
comp        = request.num_computed_tokens   = 0    已算、且块已经在手上
new_comp    = num_new_computed_tokens       = 4    get_computed_blocks() 的返回值
ext_comp    = num_external_computed_tokens  = 0    无 KV 连接器时恒为 0
new         = num_new_tokens                = 2    这一步要算的 token
lookahead   = num_lookahead_tokens          = 0    投机草稿 token，不开投机时恒为 0

需要块数 = ceil((comp + new_comp + ext_comp + new + lookahead) / block_size)
         = ceil((0 + 4 + 0 + 2 + 0) / 4) = 2
手上 0 块，命中会带来 1 块 -> 新分配 1 块
```

官方在 docstring 里把这段区间画成图（下划线的位置就是"哪一段被算/被分配/被缓存"）：

`vllm/v1/core/kv_cache_manager.py:479-496`

```python
        ----------------------------------------------------------------------
        | < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
        ----------------------------------------------------------------------
                                                  |   < to be computed >     |
        ----------------------------------------------------------------------
                                  |            < to be allocated >           |
        ----------------------------------------------------------------------
                                  | < to be cached (roughly, |
                                  | details below)>          |
        ----------------------------------------------------------------------
        | Prefix-cached tokens from either vLLM   |
        | or connector. Can be safely removed if  |
        | they are outside sliding window.        |
        ----------------------------------------------------------------------
        |   < cached by vLLM >    | not cached by |
                                  | vLLM, but     |
        | ref_cnt  | ref_cnt not  | cached by     |
        | increased| increased yet| connector     |
```

按执行顺序分四段：

1. **算清三类 token**（`vllm/v1/core/kv_cache_manager.py:556-605`）：
   `num_local_computed_tokens = request.num_computed_tokens + num_new_computed_tokens`；
   `total_computed_tokens` 再加 connector 的 `num_external_computed_tokens`；
   `num_tokens_need_slot = min(total + num_new_tokens + num_lookahead_tokens, max_model_len)`。
2. **算 watermark（水位）**：用途是"给等待中的请求留一点余量，避免它刚被放进来就因为没块
   又被抢走"。`watermark_blocks = int(watermark × num_blocks)`，只在"本步已有别的请求在排 +
   本请求是 waiting/preempted"时生效（`vllm/v1/core/kv_cache_manager.py:219`、`566-573`），
   默认 0.0 即关闭。
3. **先放掉不再需要的块**（`remove_skipped_blocks()`：窗口外的、Mamba 历史状态），再
   **算需要几块、够不够**，不足返回 `None`：

`vllm/v1/core/kv_cache_manager.py:634-651`

```python
        # Keep `reserved_blocks` free for other in-flight sequences, and an
        # additional watermark of headroom for waiting/preempted admissions.
        available_blocks = self.block_pool.get_num_free_blocks() - reserved_blocks
        required_blocks = num_blocks_to_allocate + watermark_blocks
        deficit = required_blocks - available_blocks
        if full_sequence_shortfall > 0:
            deficit = max(deficit, full_sequence_shortfall)
        # Blocks taken by the hook could evict this request's untouched hits.
        if deficit > 0 and (
            self.reclaim_blocks is None
            or any(new_computed_block_list)
            or not self.reclaim_blocks(
                request.request_id,
                deficit,
                available_blocks - watermark_blocks,
            )
        ):
            return None
```

逐段对照上表：`comp + new_comp + ext_comp` 是"已经算好、可以直接读"的区间（前两段块在手上，
第三段的块要这次分配）；`new + lookahead` 是"这一步要算"的区间；`to be allocated` 从
`new_comp` 开始，因为命中块的块本身不用再分配、只需 `touch`；`to be cached` 又比它多出
`comp`，因为手上那些块里满了的也要登记哈希。图里 `ref_cnt increased | ref_cnt not increased`
那一行正是这个区别：命中块要 `touch`（引用加一），而"即将被算满的新块"此时引用还没变。

4. **落地分配再登记**：先 `allocate_new_computed_blocks()`（touch 命中块 + 为 connector
   token 分配块），再 `allocate_new_blocks()`（真正弹空闲队列），最后 `cache_blocks()`
   把此刻已满的块登记进哈希表；缓存上限只到 `request.num_tokens`，因为草稿 token 可能
   被拒收，不能提前入缓存（`vllm/v1/core/kv_cache_manager.py:680-689`）。

"需要几块"在 `get_num_blocks_to_allocate()` 里算，要同时抵扣三类东西：注意力窗口跳过的
块、本次命中已覆盖的块、以及"命中块自身还躺在空闲队列里"的那部分。最后一项最易漏：
命中块里若有 `ref_cnt == 0` 的，`touch` 会把它从队列摘走，空闲块数随之减少，必须提前
算进需求，否则 `deficit` 低估，分配中途抛
`ValueError: Cannot get N free blocks from the pool`
（`vllm/v1/core/single_type_kv_cache_manager.py:351-380`）。

真正的块分配只有一句 `get_new_blocks`：

`vllm/v1/core/block_pool.py:693-722`

```python
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

        if self._reuse_watchers:
            self._notify_reuse(ret)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            if self.metrics_collector:
                for block in ret:
                    self._maybe_evict_cached_block(block)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
                    self.metrics_collector.on_block_allocated(block)
            else:
                for block in ret:
                    # Most blocks were never cached, so skip the call when possible.
                    if block.block_hash is not None:
                        self._maybe_evict_cached_block(block)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt = 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret
```

**淘汰就在 `_maybe_evict_cached_block` 里发生**：删哈希表项、清 `block_hash`、发一条
`BlockRemoved` 事件（`vllm/v1/core/block_pool.py:765-786`）。所以"LRU 淘汰"不是后台
线程，而是"下一次有人要块、正好拿到这个队首块"的副作用。分配的 `ref_cnt` 变化只有
0→1；命中复用才是 n→n+1。

### 3.5 块号变成块表、再变成地址

调度器把 `new_block_ids` 放进 `SchedulerOutput`（`vllm/v1/core/sched/output.py:147`），
worker 侧每组一张 `[max_num_reqs, max_num_blocks_per_group]` 的 `int32` 表，按组追加
（`vllm/v1/worker/gpu/block_table.py:81-87`）。行宽取 `max_num_blocks_per_req()` 再对齐
到 128 token 的块表粒度（`vllm/v1/kv_cache_interface.py:786-794`）。这个对齐只是把行宽凑成
块对齐的整数倍，让 slot mapping 的向量化读不必每行判越界；代价是每行尾部最多几十个 padding
槽，**只占表宽、不占 KV 显存**（表是 `max_num_reqs × 行宽` 的 `int32`）。Mamba 组例外，行仍
按位置覆盖整个 `max_len`，但真正常驻的状态块只有 2 个左右
（`vllm/v1/core/single_type_kv_cache_manager.py:1911-1917`）。写 KV 时的 slot mapping
就是"块号 × 块大小 + 块内偏移"：

`vllm/v1/worker/gpu/block_table.py:420-427`

```python
        block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)
        block_offsets = local_positions % kv_block_size
        block_numbers = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + block_indices,
            mask=is_local & is_real_req,
            other=0,
        )
        slot_ids = block_numbers * kv_block_size + block_offsets
```

### 3.6 图一：一个请求的块表布局

```text
block_size = 4，单组（全注意力）；已用 7 个 token，正要生成第 8 个

 token 位置     0     1     2     3   |   4     5     6   |   7（待写）
 内容           A     B     C     D   |   E     F     G   |
 逻辑块号        └──── lb=0 ────────┘   └──── lb=1 ────┘   lb=2

 block_table[req] = [ 12 ,  5 ,  0 , ... ]      int32，行长 max_num_blocks_per_group
                      |     |
                      |     +-----> 物理块号 pb=5  ---> 层 l 首地址 base(l) + 5*block_stride
                      +-----------> 物理块号 pb=12 ---> base(l) + 12*block_stride

 base(l) = KVCacheTensor.offset + l * layer_stride
   写入槽位 slot = pb * block_size + (pos % block_size)：位置 6（G）-> 5*4+2 = 22
 一个逻辑块 = 每层各一段（组里 32 层就有 32 段），块号只有一份
```

两个"多对一/一对多"最容易忽略：**逻辑块号 → 物理块号是多对一**（两个请求可指向同一
物理块）；**物理块号 → 显存地址是一对多**（每层一段）。

### 3.7 释放、入队与淘汰顺序

请求结束或被抢占时逐组**逆序**释放，因为链尾的块覆盖前缀最长、最不容易被命中，应最先
被淘汰（`vllm/v1/core/single_type_kv_cache_manager.py:739-740`）。`free_blocks` 据此把
块分两档：

`vllm/v1/core/block_pool.py:826-851`

```python
        # Identify blocks with hash (LRU cache) and without it (never match APC)
        blocks_to_evict_last = []
        blocks_to_evict_first = []
        other_pools: dict[BlockPool, list[KVCacheBlock]] = {}
        for block in ordered_blocks:
            if block.is_null:  # never pooled; its ref_cnt is not maintained
                continue
            if block.pool is not None and block.pool is not self._weak_self:
                pool = block.pool()
                if pool is not None:
                    other_pools.setdefault(pool, []).append(block)
                continue
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                if block.block_hash is None or not self.enable_caching or evict_first:
                    # LIFO reuse of non-cached blocks for better GPU locality,
                    # and of cached ones when asked to evict them first.
                    blocks_to_evict_first.append(block)
                else:
                    # FIFO reuse of cached blocks for LRU eviction behavior.
                    blocks_to_evict_last.append(block)

        # Blocks to reuse first are prepended to the front of the free queue.
        self.free_block_queue.prepend_n(blocks_to_evict_first)
        # Blocks to reuse last are appended to the end of the free queue.
        self.free_block_queue.append_n(blocks_to_evict_last)
```

于是队列按淘汰顺序分三段：**无哈希块（队首，最近释放的先被复用）→ 哈希块（队尾，最久
没被 touch 的先被淘汰）→ 中间档**（混合模型里被取代的 Mamba 状态，
`deprioritize_blocks` 插在 `_cached_head` 之前，`vllm/v1/core/block_pool.py:751-763`）。
命中复用走另一条路，只加计数、不动哈希：`touch()` 若发现 `ref_cnt == 0` 就把它从空闲
队列摘掉，再 `ref_cnt += 1`（`vllm/v1/core/block_pool.py:788-806`）。

### 3.8 图二：前缀命中 + 新分配的一次完整时序

`block_size = 4`，R1 的 prompt 是 `A B C D E F`（6 token），输出 `G H I`；随后 R2 带
同一个 prompt 进来。

```text
阶段  事件                                                 块0       块1       块2      空闲队列（头→尾）
-------------------------------------------------------------------------------------------------------
S1    R1 准入，cache 为空，命中为空
      allocate_slots(6) -> 要 ceil(6/4)=2 块               ref 0→1   ref 0→1   -         [2,3,…,N-1]
      cache_blocks(6)：唯一满块是块0(ABCD)                 hash=H0   hash=None
S2    R1 解码 G、H（位置 6、7），块1 满（EFGH）            ref=1     ref=1     -         [2,3,…]
      cache_blocks：块1 登记为 H1                          hash=H0   hash=H1
S3    R1 要写位置 8（I），再要 1 块                        ref=1     ref=1     ref 0→1   [3,4,…]
      get_new_blocks(1) 弹队首=块2                                               hash=None
S4    R1 结束，free 逆序 [2,1,0]                           ref 1→0   ref 1→0   ref 1→0
      块2 无哈希 -> prepend 队首；块1、块0 -> append 队尾   hash=H0   hash=H1   hash=None [2,3,…,1,0]
S5    R2 同 prompt 准入
      get_computed_blocks：max_len=6-1=5 -> 只扫 1 个块
        （`max_cache_hit_length = num_tokens - 1`，推导见 §3.3；
          5 按 block_size=4 向下对齐 -> 只能命中 1 块 = 4 token）
      命中块0（4 token），num_new_computed_tokens=4
      allocate_slots(2)：先 touch(块0)                     ref 0→1   ref=0     ref=0
      get_new_blocks(1) 弹队首=块2                        ref=1(块0)           ref 0→1   [3,…,1,0]
      cache_blocks(6)：满块数 1 <= 已缓存 1 -> 无操作      hash=H0   hash=H1   hash=None
S6    R2 重算 token 4、5 写入块2，随后解码 G、H
      块2 变满，登记为 H1——与块1 重复（v1 允许重复块）    hash=H0   hash=H1   hash=H1
```

三个结论：**`ref_cnt` 只在两处 +1**（分配新块 0→1、命中复用 n→n+1）；**入空闲队列只
发生在 `free_blocks`**，无哈希进队首、有哈希进队尾，命中时块被摘出队列但哈希条目保留，
所以仍可被再次命中；**重复块**是 v1 的已知代价——R2 的块2 与 R1 的块1 内容相同却各占
一块，消除它要改写 R2 已有的块表，而块表是 append-only 的
（`docs/design/prefix_caching.md`）。

### 3.9 混合模型下多组如何收敛

两类层的"命中"定义不同：全注意力要求前缀**全部**在缓存里，滑动窗口只要求最后
`sliding_window - 1` 个 token 在。coordinator 取交集，用不动点迭代：

`vllm/v1/core/kv_cache_coordinator.py:729-768`（省略一次查找调用）

```python
        while True:
            curr_hit_length = hit_length

            for manager_config, block_size, group_ids in self.attention_groups:
                manager_cls = manager_config.manager_cls
                first_group_id = group_ids[0]
                cached_blocks = hit_blocks_by_group[first_group_id]
                if (
                    issubclass(manager_cls, FullAttentionManager)
                    and cached_blocks is not None
                ):
                    # Full attention is downward-closed: we only need to look
                    # up cached blocks once; on subsequent iterations just trim
                    # to the (reduced) current hit length.
                    continue
                # …（按 manager 类型调用 find_longest_cache_hit，见 745-757 行）
                curr_hit_length = _new_hit_length
                # …
            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break
```

关键性质：全注意力命中集"向下封闭"（命中 8 token 必然命中前 4 token），所以只查一次，
之后每轮只在新长度处裁剪；其余组每轮按当前候选长度重查，只会把长度改小或不变，故必然
收敛。`is_simple_hybrid`（恰好两组、第一组是全注意力）最多两轮。

滑动窗口组方向相反，是"从右往左、命中就停"，返回列表前面填 `null_block`
（`vllm/v1/core/single_type_kv_cache_manager.py:1159-1242`）。填 null 是因为块表按位置
索引，窗口之前的位置也必须有元素，否则 `block_table[pos // block_size]` 越界；Mamba 组
同理（`vllm/v1/core/single_type_kv_cache_manager.py:2054-2061`）。

## 四、实现细节与设计取舍

### 4.1 为什么哈希必须链式

只哈希"本块 token"的话，`[A B C D][E F G H]` 与 `[X Y Z W][E F G H]` 的第二块会得到同
一哈希，缓存就把不同上下文当成同一前缀。链式把父哈希（即整段前缀）纳入输入，让"哈希
相等"等价于"从位置 0 到该块末尾的 token 序列 + 额外键相等"。副产品是查找可提前退出
（3.3 的注释）；代价是一处不同则后面全不同，收益高度依赖公共前缀长度。

### 4.2 为什么块表是 append-only

块号一旦写进 GPU 上的 `int32` 张量就不允许改中间元素：`SchedulerOutput` 按"新增块号"增量
下发（`new_block_ids`），worker 只做追加（`vllm/v1/worker/gpu/block_table.py:138-157`）。
允许改写就得保证改写对所有在飞批次可见，而 CUDA Graph 复用与异步调度会让"在飞"的边界变
复杂。取舍是接受重复块（3.8 的 S6）：它只在请求存活期间存在，释放后不会永久翻倍。

### 4.3 为什么用嵌入块对象的双向链表

需要 O(1) 从队列中间摘块（命中时块可能躺在任意位置，`vllm/v1/core/block_pool.py:802-803`），
`deque` 做不到；不想为元素再包一层，于是直接读写块上的 `prev/next`、头尾各放一个永不弹出
的哨兵（`vllm/v1/core/kv_cache_utils.py:281-302`）；还要支持往中间插，`deprioritize_blocks`
就插在 `_cached_head` 之前（`vllm/v1/core/kv_cache_utils.py:289-291`）。同样为省对象创建，
池子启动时把块全部建好，哈希映射里只存 `int`（`vllm/v1/core/block_pool.py:56-64`）。

### 4.4 混合模型的页大小必须统一

池只有一种页大小：块号是全局的，不可能按组用不同大小的块（否则外部分片又回来了）。规划期
做三件事（`vllm/v1/core/kv_cache_planning.py:214-277`）：页大小成整数倍关系时把小块那组的
`block_size` 乘倍数而不是改布局；Mamba 页不随 `block_size` 变，只能 `page_size_padded`
补齐；非 MLA 注意力除不尽时也走 padding，MLA 只能按自己的 `alignment` 对齐。然后按"同
注意力类型、同页大小"分组，每组层数取所有类型层数的最小值，不足处用 padding 层补
（`vllm/v1/core/kv_cache_planning.py:280-360` 的长 docstring 说明了该算法与已知缺陷）。
Gemma-3-27B（52 滑动窗口 + 10 全注意力）因此分成 7 组，最后一组只有 2 个真实层 + 8 个
padding 层——设计文档承认这是内存浪费。

### 4.5 `scheduler_block_size` 与 `hash_block_size` 的双粒度

`scheduler_block_size = LCM(各组有效块大小)`：调度器推进 `num_computed_tokens` 必须按它
对齐，否则某组拿不到整块。`hash_block_size = GCD(各组块大小)`（或 `prefix_match_unit`）：
哈希在更细粒度上算，粗粒度的组复用最后一个细粒度哈希。两者一起在
`resolve_kv_cache_block_sizes()` 里解出（`vllm/v1/core/kv_cache_utils.py:859-984`）并被
coordinator 构造函数 `assert`（`vllm/v1/core/kv_cache_coordinator.py:104-107`）；二者不同
时，`alignment_tokens` 就决定"命中长度停在哪个粒度"。

### 4.6 水位为什么只对 waiting/preempted 生效

水位为什么不对 running 请求也算？因为 running 请求的块是"已经在用"的，对它扣余量等于让
KV 池永久闲置一截，长请求反而更容易被抢。默认 0.0（`vllm/config/scheduler.py:237`）是吞吐
优先、用抢占换利用率；调大 `--watermark` 能压住抢占风暴，代价是并发请求数变少。

## 五、边界、并发与错误路径

### 5.1 分配失败：返回 `None` 而不是抛异常

三种情况返回 `None`：整条序列放不下（`full_sequence_shortfall > 0`）、普通 `deficit > 0`、
重试钩子也救不回来。调度器把它当作"这个请求这一步不能上"，然后抢占最后一个 running
请求（PRIORITY 策略下是最低优先级者），见 `vllm/v1/core/sched/scheduler.py:933-945`。
若受害者正等异步 KV 传输（`_request_blocks_can_be_freed` 为假），释放也换不来立即可用
的块，直接 `break` 不抢占。

被抢占的请求 `num_computed_tokens = 0`、块全部释放、回到 waiting 队首
（`vllm/v1/core/sched/scheduler.py:1890-1918`）。**重算**因此是从位置 0 重新预填充；
但它的前缀块若还在哈希表里（只是 `ref_cnt` 归零躺在队尾），重算时能重新命中，只补算丢掉
的尾部。这就是"抢占比换出便宜"的假设：KV 在显存里，宁可重算。

### 5.2 `num_gpu_blocks` 太小、`gpu_memory_utilization` 太高

| 症状 | 根因 | 证据 |
|---|---|---|
| 启动日志 token 数很小、并发倍数 `0.xx x`；跑起来几乎每步抢占、吞吐塌 | `num_gpu_blocks` 太小：模型太大、`max_model_len` 太大 | `GPU KV cache size: … Maximum concurrency …`（`vllm/v1/core/kv_cache_utils.py:1218`） |
| 启动直接 `ValueError`："Free memory … is less than desired GPU memory utilization" | `gpu_memory_utilization` 超过当前空闲显存 | `vllm/v1/worker/utils.py:841-855` |
| 启动能过，第一次跑大批次时 CUDA OOM | profiling 没覆盖到的峰值（其他进程、临时 workspace、图捕获） | `vllm/v1/worker/gpu_worker.py:867-887` 的日志 |

表第一列的"并发倍数"就是日志里那个 `kx`：

```text
GPU KV cache size: 196608 tokens, Maximum concurrency for 8,192 tokens per request: 24.00x
```

它等于 `num_gpu_blocks × block_size / max_model_len`（还有主机侧状态组时取较小者，见
`get_max_concurrency_for_kv_cache_config()`，`vllm/v1/core/kv_cache_utils.py:1146-1171`）：
196608 / 8192 = 24.00。`k < 1` 就意味着"连一个满长请求都塞不下"，日志后面还会跟一行
`ValueError` 或第一次长请求就抢占。要看真实例子，调整 `--max-model-len` 或 `--gpu-memory-utilization`
后重跑，这行会跟着变。

还有一条隐蔽路径：`num_gpu_blocks` 不导致 OOM，而是**永远等不到足够的块**——按
`max_model_len` 算出的单请求块数若已接近池大小，长请求会不停抢占自己，表现为"能出字但
极慢"；确认它靠 `num_preemptions` 与 KV 使用率曲线，见
[第 20 章](../20-performance-observability/README.md)。

### 5.3 `reset_prefix_cache()` 的语义与失败条件

它先算 `num_used_blocks = num_gpu_blocks - get_num_free_blocks()`，**只允许剩 1 个**
（那个永远被标记为占用的 null block），否则打警告并返回 `False` 而非抛异常——调用方得先
把请求排空。通过后它清空哈希映射与队列的 `_cached_head`、遍历所有块 `reset_hash()`，但
**不清 KV 内容**（内容会被下次写入覆盖），这也是 `needs_kv_cache_zeroing` 只对 Mamba /
混合精度为真的原因：那些场景下读到旧内容会改变结果
（`vllm/v1/core/block_pool.py:884-906`、`vllm/v1/kv_cache_interface.py:875-884`）。

### 5.4 并发与多进程

KV 管理器只在 engine core 的调度线程里被改，所以 `ref_cnt`、空闲队列、哈希表都没有锁；
worker 拿到的只是块号副本，只读。所有 rank 必须看到同一份 `KVCacheConfig` 几何：`num_blocks`
取各 worker 最小值并重新规划（`vllm/v1/core/kv_cache_planning.py:1452-1467`），否则某张卡
的块表会越界。块表行是**增量**写入的，跨进程只有 `SchedulerOutput` 一条路；异步调度下
"块已分配但还没写进 GPU 表"的窗口由 `num_in_flight_tokens` 管（第 8 章）。一个请求的块还
可能分散在多个 `BlockPool`（HiSparse host 池、connector 外部块），`free_blocks` 因此检查
`block.pool` 并转发（`vllm/v1/core/block_pool.py:833-837`）。

### 5.5 关闭前缀缓存之后

`--enable-prefix-caching` 默认是 `True`（`vllm/config/cache.py:271`），"默认关"是错的。
显式关掉之后：coordinator 换成 `KVCacheCoordinatorNoPrefixCache`，`find_longest_cache_hit`
直接返回空（`vllm/v1/core/kv_cache_coordinator.py:483-492`）；`BlockPool.enable_caching=False`，
`get_new_blocks` 不再调 `_maybe_evict_cached_block`，`free_blocks` 全部按 LIFO 进队首；
engine core 根本不创建块哈希函数（`vllm/v1/engine/core.py:253-266`）。语义上唯一差别是
"同样的前缀要不要重算"，模型输出不变，但 `num_computed_tokens` 起点退回 0；只有
KV connector 时也会开启哈希，因为它需要跨进程一致的前缀标识。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/v1/kv_cache_interface.py` | 974 行 | `KVCacheSpec` 家族、`KVCacheGroup`、`KVCacheConfig`、`KVCacheTensor` 与视图构造 |
| `vllm/v1/core/kv_cache_utils.py` | 1334 行 | `KVCacheBlock`、`FreeKVCacheBlockQueue`、哈希函数与哈希链、块大小解析、容量日志 |
| `vllm/v1/core/block_pool.py` | 961 行 | 块池：分配、缓存登记、`touch`、释放、淘汰、`reset_prefix_cache` |
| `vllm/v1/core/kv_cache_manager.py` | 1000 行 | 对调度器的门面：`get_computed_blocks`、`allocate_slots`、`free` |
| `vllm/v1/core/kv_cache_coordinator.py` | 882 行 | 三个 coordinator：无缓存 / 单组 / 混合模型交集 |
| `vllm/v1/core/single_type_kv_cache_manager.py` | 3487 行 | 各注意力类型的分配与命中规则（全注意力、滑动窗口、分块局部、Mamba、交叉注意力） |
| `vllm/v1/core/kv_cache_planning.py` | 1676 行 | 分组、页大小统一、`num_blocks` 估算、auto-fit |
| `vllm/v1/worker/gpu/block_table.py` | 432 行 | 块表张量、追加、gather、slot mapping kernel（第 12 章展开） |
| `vllm/config/cache.py` | 533 行 | `block_size`、`gpu_memory_utilization`、前缀缓存开关与哈希算法 |
| `docs/design/prefix_caching.md` | 236 行 | 官方设计文档：哈希链、四条操作、LRU 淘汰例子 |
| `docs/design/hybrid_kv_cache_manager.md` | 252 行 | 混合模型的分组、页大小、内存布局 |

## 常见误读

1. **"一个块就是显存里连续的一整段。"** 实际是每层各一段，位置由
   `offset + l * layer_stride + pb * block_stride` 算出
   （`vllm/v1/kv_cache_interface.py:628-649`）。组内 32 层就有 32 段，一般不相邻。
2. **"前缀命中就完全跳过这些 token 的计算。"** 最后一个 token 一定重算（要 logits）；
   又因为 `num_computed_tokens` 必须块对齐，常见结果是"为 1 个 token 重算一整块"
   （`vllm/v1/core/kv_cache_manager.py:345-350`）。
3. **"同样的 prompt 再来一次能命中全部。"** 只有**满块**能命中（`request_block_hasher`
   里的 `We only hash full blocks`），且上限是 `num_tokens - 1`。6 token 的 prompt 在
   `block_size=4` 时只能命中 4 个 token。
4. **"命中复用会把 KV 复制一份。"** 不复制。`touch()` 只加 `ref_cnt` 并把它摘出空闲队列；
   唯一会复制的是"细粒度部分命中"：命中点停在块中间时要一个新块做 CoW
   （`vllm/v1/core/single_type_kv_cache_manager.py:510-520`）。
5. **"释放块之后它立刻能被覆盖。"** 有哈希的块释放后进**队尾**，仍可被命中，只有下次分配
   恰好弹到它时才淘汰。"释放"（`free_blocks`）与"淘汰"（`get_new_blocks`）是两件事。
6. **"关掉前缀缓存只是少了个加速项。"** 哈希函数不再建
   （`vllm/v1/engine/core.py:253-266`），空闲队列策略变成全 LIFO 进队首，混合模型也换成
   不做交集的 coordinator。
7. **"PagedAttention 就是 `csrc/attention` 里那个 kernel。"** 那份 kernel 已不存在，
   `docs/design/paged_attention.md` 开头就说它是历史文档；现在的"分页"是 block table +
   slot mapping 这套元数据约定，由各后端消费（第 13 章）。

## 自测

1. 某模型 40 层、4 个 KV head、`head_size=128`、fp16，`block_size=16`。一个逻辑块多少
   字节？24 GiB 池能放多少块、多少 token？
2. 为什么 `hash_block_tokens` 要把父哈希放进输入？去掉它之后，`find_longest_cache_hit`
   的"遇 miss 就 break"还成立吗？
3. `KVCacheBlocks.blocks` 的外层长度由什么决定？为什么不是"本次新分配的块数"？
4. 某请求 `num_new_tokens = 0`、`num_new_computed_tokens = 0`，但
   `num_external_computed_tokens > 0`。这是哪种情形？代码为什么允许？
5. 混合模型里全注意力命中 12 块、滑动窗口命中 15 块，最终命中多少？谁的块被裁掉？
6. `reset_prefix_cache()` 返回 `False` 的充分条件是什么？为什么不直接强制清空？
7. `MambaSpec.page_size_bytes` 为什么不随 `block_size` 变化？这对页统一意味着什么？
8. 有人说"`num_gpu_blocks` 是每层的块数，算 KV 总量时要再乘层数"。错在哪？

<details>
<summary>答案</summary>

1. 每 token 每层 `2 × 4 × 128 × 2 = 2048` 字节；`block_size=16` → 每层页 32 KiB，40 层
   → 一个逻辑块 1.25 MiB。24 GiB ÷ 1.25 MiB = 19660 块（扣 1 个 null block），
   token 数 = 19660 × 16 = 314560。
2. 父哈希代表"从位置 0 到父块末尾的整段前缀"。去掉它，两个前缀不同但本块 token 相同的
   块会得到同一哈希；更直接的是"第一个 miss 之后不可能再有 hit"失效，查找必须扫完所有
   块，提前退出不再安全。
3. 外层长度等于 `num_kv_cache_groups`（`blocks[i]` 是第 i 组）。返回值是"本次新分配的
   块"，但每组各一份，因为每组有自己的块表。
4. 典型是异步 KV load：这一步没有新 token 要算，但要把外部块接进来；或分块预填充的一小块
   整段落在命中前缀的重放区。`allocate_slots` 开头显式允许"三类 token 全为 0 才报错"
   （`vllm/v1/core/kv_cache_manager.py:531-539`）。
5. 命中 12 块对应的长度，交集取小。全注意力组不用裁（它本来就只命中 12），滑动窗口组的
   命中列表被裁到 12 对应的块数（`vllm/v1/core/kv_cache_coordinator.py:770-782`）。
6. 池里除 null block 之外还有块被占用（`num_used_blocks != 1`）。不强制清空是因为清哈希
   而保留在跑的请求会让它们的块表指向"不再被缓存"的块；返回 `False` 让调用方先排空请求。
7. 因为 Mamba 的块存的是"某个位置上的完整循环状态"（conv + ssm 张量），一个状态就覆盖
   一个快照，不是每 token 一份。于是页大小只由状态形状决定；要与其他组一致，只能给 Mamba
   页做 `page_size_padded`，或用 `mamba_block_size` 去对齐注意力页
   （`vllm/v1/core/kv_cache_planning.py:249-258`）。
8. 错在把逻辑块当成了页。`num_gpu_blocks` 数的是逻辑块：`block_id ∈ [0, num_gpu_blocks)` 由
   组内所有层共用一张块表，每个逻辑块在每层各有一段（一段 = 一个页）。所以 KV 池总量就是
   `num_gpu_blocks × KVCacheGroup.page_size_bytes`，而 `page_size_bytes` 已经把层加过一遍
   （`vllm/v1/kv_cache_interface.py:742-745`）；再乘层数就多乘了一次。

</details>

## 延伸阅读

- `docs/design/prefix_caching.md`：哈希链动机、四条操作（allocate / free / eviction /
  duplicated blocks）与带图的 LRU 例子。
- `docs/design/paged_attention.md`：读它的**警告与开头两段**，理解"分页"是内存管理约定而
  不是某个 kernel；后面的 kernel 细节属于历史。
- vLLM 论文《Efficient Memory Management for Large Language Model Serving with
  PagedAttention》（SOSP 2023）：碎片与浪费的量化论证。
- 下一站：[第 10 章 输出处理](../10-output-processing/README.md)；块表怎么下发到 GPU 在
  [第 12 章](../12-model-runner/README.md)。
