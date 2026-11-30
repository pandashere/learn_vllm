# 第 0 章：阅读指南——版本锚定、源码地图与读码方法

vLLM 的主线仓库此刻有约 3740 个 Python 文件、147 万行 Python，外加近 300 个
`.cu/.cuh/.cpp` 和一套 Rust 前端。直接打开 GitHub 搜索 "scheduler"，你会得到十几个
同名函数，分布在 `v1/core/sched/`、`vllm/models/`、`vllm/entrypoints/` 里。绝大多数
"读不下去"不是因为难度，而是因为没有先建立坐标：不知道哪个文件属于哪一层、哪个
函数是入口、哪段代码是当前版本的实现而哪段是历史遗留。

这一章不解读任何业务逻辑，它只做四件事：把源码固定到某个 commit；把引用变成可
机器校验的坐标；给出四条可复用的读码方法；说明这套课程的章节按照什么顺序展开。
读完它，你应该能在 30 秒内回答"某个功能大概在哪个目录、从哪个入口进去、改动会
牵动谁"。

## 本课定位

### 你将学会

- 克隆并锚定一份 vLLM 源码，知道为什么不能对着 PyPI 的 wheel 读源码。
- 用 `路径:行号` 的形式写出可复核的引用，并用 `tools/check_refs.py` 批量校验。
- 用四种方法定位任意功能：入口反查、数据结构优先、时序优先、边界穷举。
- 区分 V0 与 V1 两代引擎在目录上留下的痕迹，不把别名文件当实现。
- 说清 vLLM 与 `transformers` 的 `model.generate` 在结构上的根本差别。
- 知道本课程每一部分要解决的问题，以及每章之间的依赖关系。

### 前置知识

Python（含 `dataclass`、`typing`、`asyncio` 基础）、PyTorch（`nn.Module`、张量形状）、
Transformer 推理的基本流程（prefill 与 decode、KV cache 是干什么的）。不需要读过
任何推理引擎源码。

### 本章不深入

不解释调度、KV cache、并行策略，也不给任何模块的实现细节——那些是第 3 章之后的
事。本章只讲"怎么读"，不预设你已经读懂。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 锚点 / commit | commit pin | 课程所有引用共同指向的那个 git commit | `git log -1` |
| 引擎核心 | engine core | 跑调度循环的进程；每个数据并行副本一个（副本号即 `data_parallel_rank`） | `vllm/v1/engine/core.py` |
| worker | worker | 一个 GPU 一个进程，负责加载权重与执行 forward | `vllm/v1/worker/gpu_worker.py` |
| API server | API server | 处理 HTTP、tokenize、流式回包的进程 | `vllm/entrypoints/launchers/` |
| V1 | V1 engine | 2025 年起成为默认、当前唯一的引擎实现 | `vllm/v1/` |
| 前端 / 后端 | frontend / backend | 前端=API server 进程里除引擎循环以外的部分（协议、模板渲染、tokenize、反分词、SSE）；后端=调度与执行 | `vllm/entrypoints/` vs `vllm/v1/` |
| 张量并行 | tensor parallel (TP) | 把同一层的权重切到多卡，层内通信 | `vllm/distributed/parallel_state.py` |
| 流水线并行 | pipeline parallel (PP) | 按层切分到多卡，层间传激活 | 同上 + `v1/executor/` |
| 数据并行 | data parallel (DP) | 复制整份模型，请求分散到不同副本 | `v1/engine/coordinator.py` |
| 别名文件 | alias / shim | 只做 re-export、不含实现的兼容文件 | `vllm/engine/llm_engine.py` |
| 源码坐标 | source coordinate | `文件:起-止行`，可被脚本验证 | `tools/check_refs.py` |

## 一、先把源码固定下来

### 1.1 为什么不能对着 pip 安装的包读

`pip install vllm` 拿到的是编译好的 wheel：Python 源码在，但 `csrc/` 的 CUDA 源码、
`CMakeLists.txt`、`tests/`、`docs/design/` 都不在里面。而这套课程要讲的很多关键设计
（分块图的切点、attention kernel 的绑定方式、指标的语义）恰恰写在设计文档与
native 代码里。所以读源码要从 git 仓库克隆。

```bash
git init .vllm-src && cd .vllm-src
git remote add origin https://github.com/vllm-project/vllm.git
git fetch --depth 1 origin 607c592b7ac680f7693fbc392e2dbd9b23a495f2
git checkout FETCH_HEAD
git log -1 --format='%H %ad %s'    # 必须打印 607c592…
```

为什么不直接 `git clone --depth 1`：它只拿默认分支的 tip，你读到这段时早已不是
`607c592`；而且浅克隆里没有这个 commit 的对象，`git checkout 607c592` 会失败。
"锚定"要按上面三步做——先按 SHA 把对象取回来，再检出。GitHub 支持按 SHA 取
（`uploadpack.allowReachableSHA1InWant`）；万一某天不支持，退回
`git clone --filter=blob:none` 再 `git checkout 607c592`（对象在历史里）。

体积上，`--depth 1` 只有几百 MB；代价是没有历史，不能 `git log -p` 追某行代码的
来历。学习阶段够用；要追 PR 时再 `git fetch --unshallow`。

**对齐检查**：如果 `git log -1` 不是锚点 commit，`python3 tools/check_refs.py`
会大面积报"行号越界"——那不是课程写错，而是你读的代码版本不同。先对齐，再读。

### 1.2 版本锚点

本课程锚定：

```text
commit 607c592b7ac680f7693fbc392e2dbd9b23a495f2
date   2026-11-30
branch main（shallow）
对应   PyPI vllm 0.34.0 之后的开发版
```

这个信息不是装饰。vLLM 每周都有几十个 PR 合入，`v1/core/sched/scheduler.py` 一年
会增长上千行；不锚定 commit，"第 800 行是 `step()`"这种引用隔周就会失效。

源码树里的版本号来自 `setuptools-scm` 生成的 `_version.py`，直接 clone 不安装时它
不存在，`vllm/version.py` 会走异常分支并给出 `"dev"`：

```python
try:
    from ._version import __version__, __version_tuple__
except Exception as e:
    import warnings

    warnings.warn(f"Failed to read commit hash:\n{e}", RuntimeWarning, stacklevel=2)

    __version__ = "dev"
    __version_tuple__ = (0, 0, __version__)
```

所以别用 `vllm.__version__` 判断源码版本，用 `git log -1`。

### 1.3 目录先扫一眼

```text
.vllm-src/
  vllm/          Python 主包（20+ 子包，见第 1 章的表）
  csrc/          CUDA / HIP / C++ 扩展
  cmake/         扩展构建脚本（CUDA/HIP 双栈、hipify）
  rust/          Rust 前端（vllm-frontend-rs，Cargo workspace）
  tests/         2687 个 .py 测试文件
  benchmarks/    125 个 .py 基准脚本，`vllm bench` 的后端
  docs/design/   官方设计文档 —— 读"为什么"的第一手材料
  examples/      159 个 .py 示例（另有非 Python 数据文件）
```

## 二、把引用变成可验证的坐标

### 2.1 引用格式

本课程统一写成 `vllm/v1/core/sched/scheduler.py:732-744`：

- 路径相对仓库根，不带 `.vllm-src/` 前缀；
- 单个位置写 `:732`，区间写 `:732-770`；
- 不写超链接、不写 `L732`，方便脚本抽取。

代码片段必须来自真实文件。讲解时允许用 `# …` 省略中间行，但省略号标注的片段
仍然要求首尾行号真实存在。

### 2.2 用脚本兜底

`tools/check_refs.py` 会扫描课程里的所有 Markdown，把每个 `路径:行号` 拿去源码树
里核对：文件是否存在、行号是否越界、内部链接是否断掉。

```bash
python3 tools/check_refs.py                          # 全量
python3 tools/check_refs.py lessons/09-kv-cache/README.md
python3 tools/check_refs.py --stats lessons/...       # 每章行数/引用数
```

这就是"相近版本可兼容"的具体做法：换到新版本后跑一遍，越界的就是需要重新定位的
地方；文件还在、只是行号漂移时，按类名或函数名重新搜一下即可，正文的讲解逻辑
通常不用改。

```text
$ python3 tools/check_refs.py
...
checked N file(s): M references (K internal links)
all references resolve
```

具体数字随课程与源码版本变化（写作时是一千五百余条引用），判据只有最后一行：
`all references resolve`。数字本身不用记。

## 三、四条读码方法

vLLM 的代码量不适合"从第一行读到最后一行"。下面四种方法按性价比排序。

### 3.1 方法一：入口反查（先找调用者，再读被调用者）

拿到一个陌生的函数，先问"谁调它"，而不是"它内部做了什么"。典型链条：

```text
HTTP handler → serving 函数 → AsyncLLM.generate → InputProcessor
→ EngineCore.add_request → Scheduler.schedule → Executor.execute_model
→ GPUModelRunner.execute_model → 模型 forward → Sampler
```

反查命令（在源码根目录执行）：

```bash
grep -rn "add_request(" vllm/v1 | head
grep -rn "allocate_slots(" vllm/v1 | head
```

一条经验：vLLM 里真正的入口通常只有两三个——`vllm.entrypoints.llm.LLM`
（离线）、`vllm/v1/engine/async_llm.py` 的 `AsyncLLM`（在线）、以及
`vllm/v1/engine/core.py` 的 `EngineCore`（引擎循环）。其他都是被它们间接拉起的。

### 3.2 方法二：数据结构优先

先读 dataclass，再读逻辑。原因是逻辑只是"对字段的搬运"，字段读懂了，逻辑往往
一遍就过。比如调度器的产物 `SchedulerOutput` 有十几个字段，每个字段都对应一类
"这一 step 要做什么"；KV cache 的 `KVCacheBlocks` 本质是"若干块 id 的列表"，
理解了它，"分配成功/失败"的语义就清楚了。

读字段时要追问三件事：

1. 谁写这个字段？（构造时？调度时？worker 回写时？）
2. 谁读这个字段？
3. 不变量是什么？（例如"已分配块的 id 必须连续/必须来自同一 group"）

### 3.3 方法三：时序优先于类图

vLLM 的类继承很浅，真正的复杂度在时序上：一次 `step()` 里谁先谁后、哪些动作
必须在同一个 step 原子完成、哪些可以跨 step。看到新模块，先画一张泳道图
（client / API server / engine core / worker），把消息按时间排开，再读代码。

调度器里有一条注释就是"时序优先"的范例：

```python
# NOTE(woosuk) on the scheduling algorithm:
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. num_tokens_with_spec =
# len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec.
```

读懂这段注释，比读 500 行调度代码更有用：它直接告诉你"不要去源码里找 prefill
分支"。（这里出现的 `num_tokens_with_spec` = prompt + 已生成 + 投机 token 的总数；
本节不展开也不影响结论，第 2 章第二节用"欠账"把它讲透。）

### 3.4 方法四：边界穷举

正常路径的代码最好读，也最容易让人误以为懂了。真正区分"读过"和"读懂"的是边界：

- KV cache 分配失败时，调度器做什么？（第 8、9 章）
- 请求被抢占后，已经算过的 KV 还在吗？（第 8、9 章）
- worker 进程挂了，engine core 怎么知道？（第 11 章）
- 客户端断连，输出队列里的 token 谁清理？（第 7、10 章）
- 结构化输出与投机解码同时开启时，mask 在哪一步施加？（第 16、17 章）

每读一个模块，至少穷举三条失败路径。找不到时，在代码里 grep
`raise`、`return None`、`try:`，往往比读正常路径收获更大。

## 四、vLLM 和 `model.generate` 差在哪

如果你只写过 `transformers` 的推理脚本，会本能地把 vLLM 想成"加了批处理的
`generate`"。差别比这大得多：

| 维度 | `transformers` 脚本 | vLLM V1 |
|---|---|---|
| 批处理 | 一个 batch 内 padding 到等长，一起跑完 | 请求随时进出，每 step 重新组批 |
| KV cache | 每请求一段连续显存，随长度增长 | 固定大小的块池，按块分配，可共享 |
| 阶段 | prefill 一次、decode 循环 | 没有阶段，每 step 给每个请求补 token |
| 进程 | 单进程 | API server / engine core / worker 多进程 |
| 调度 | Python `for` 循环 | token 预算调度器 + 抢占 |
| 输出 | 一次返回整段 | 增量 token 流，边算边返回 |
| 性能手段 | 少 | 分块预填充、前缀缓存、CUDA Graph、编译、量化、投机解码 |

一句话概括：`generate` 是"对一批张量做推理"，vLLM 是"对一组持续变化的请求做
资源调度"。后者必然会引入调度器、KV 管理器、进程边界——这三样正是第 7—12 章的
主题。

（表里的 API server / engine core / worker 先当成三个黑盒：它们是什么、为什么要
拆，第 2 章第一节给进程表；此刻只需要知道 vLLM 不是单进程。）

## 五、边读边问：阅读器与 DSH 面板

本仓库自带一个阅读器，它不是必需项，但能把"读源码"和"问问题"放在同一屏：

```bash
python3 viewer/serve.py        # http://localhost:8000
```

- 左侧是按 `lessons/` 分组的章节目录，内容来自磁盘，新增 `.md` 无需重启。
- 右侧是 DSH（DeepSeek Harness Web GUI）的 iframe。它就是一个普通网页，
  地址默认取 `DSH_WEB_URL`（通常是 `http://127.0.0.1:3080/`），也可用面板里的
  齿轮改。DSH 需要登录时，把 `dsh web` 打印的带 `?token=` 的 URL 粘一次即可
  （细节见 `docs/embedding.md`）。
- 阅读器把"当前打开的文档 + 屏幕顶部标题 + 滚动百分比"写到
  `/tmp/learn-vllm-viewer-state.json`。所以你在面板里说"这一节在讲什么"，
  agent 读这个文件就能定位，不需要你复述。
- 深链：`http://localhost:8000/?doc=lessons/09-kv-cache/README.md`。

怎么用它读源码：左边开一章正文，右边让 agent 做"随手 grep"——"帮我在
`vllm/v1/core/` 下找 `num_computed_tokens` 的写入点"、"这段代码的调用者是谁"。
自己动手验证仍然是主线：阅读器只解决"查得快"，不替代你读代码。

另一个习惯：每读完一章，把 `tools/check_refs.py` 跑一遍，再挑两条引用
`sed -n '732,770p'` 亲自看一眼。行号对得上，说明你读的和课程写的是同一份代码；
对不上，就是你发现了版本漂移——这本身也是理解代码演进的好机会。

## 六、课程地图与读法

本课程分六部分，顺序是自顶向下的：

```text
第一部分 全局视角   0 指南 → 1 项目全景 → 2 架构亮点 → 3 端到端时序
第二部分 服务与输入 4 OpenAI 服务 → 5 配置 → 6 输入处理
第三部分 引擎核心   7 进程与通信 → 8 调度 → 9 KV cache → 10 输出
第四部分 执行与算子 11 Executor/Worker → 12 ModelRunner → 13 Attention → 14 编译
第五部分 模型与特性 15 模型层 → 16 投机解码 → 17 结构化输出 → 18 LoRA/多模态
第六部分 部署运维   19 分离式/KV 传输/容错 → 20 性能与可观测
```

建议节奏：

1. 第 0—3 章一次读完，不要停。它们给你的是一张地图，缺一块后面就会迷路。
2. 第 4—6 章可以按需读：只做离线推理就先读 5、6，做线上服务再读 4。
3. 第 7—12 章是主干，按顺序读；每章结束时用"自测"里的调用链题自查。
4. 第 13—14 章偏底层，第一次可以只读"总览 + 数据结构"，kernel 细节第二遍再看。
5. 第 15—20 章按你的使用场景挑读，但第 20 章的排查表建议人人都看一遍。

每章的结构固定，可以按需跳读：

```text
本课定位（你将学会 / 前置 / 不深入）
术语先行（表格，8—15 条）
一、模块总览：它在系统里的位置
二、关键数据结构
三、主流程逐步拆解
四、实现细节与设计取舍
五、边界、并发与错误路径
源码坐标（可当导航表）
常见误读
自测（答案折叠）
延伸阅读
```

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `vllm/version.py` | 37 行 | 版本读取与 `"dev"` 回退 |
| `vllm/v1/core/sched/scheduler.py` | 4118 行 | 调度器；第 732 行起的注释解释"无阶段"设计 |
| `vllm/engine/llm_engine.py` | 7 行 | `LLMEngine` 别名，指向 `vllm.v1.engine.llm_engine` |
| `vllm/engine/async_llm_engine.py` | 7 行 | `AsyncLLMEngine` 别名，指向 `AsyncLLM` |
| `vllm/entrypoints/llm.py` | 948 行 | 离线推理入口 `LLM` |
| `vllm/v1/engine/async_llm.py` | 1579 行 | 在线推理入口 `AsyncLLM` |
| `vllm/v1/engine/core.py` | 3242 行 | 引擎循环 `EngineCore.step()` |
| `tools/check_refs.py` | — | 课程自带的引用校验脚本（本仓库文件） |

## 常见误读

**误读 1：`vllm/v1/` 是"新版本"，和根目录下的 `vllm/` 是两套实现。**
实际：`vllm/v1/` 是引擎（调度、KV、worker、executor）的所在地，根目录的
`vllm/entrypoints/`、`vllm/config/`、`vllm/model_executor/` 是同一套系统的一部分。
V0 引擎的实现已经从主线删除，`vllm/engine/llm_engine.py` 只是别名。

**误读 2：PagedAttention 是一个 CUDA kernel 的名字。**
实际：PagedAttention 首先是一套显存管理与索引方案（块池 + block table + 按块
寻址），kernel 只是消费这个索引。第 9 章讲管理，第 13 章才讲 kernel。

**误读 3：调度器里有 `if is_prefill:` 分支。**
实际：V1 调度器只维护"每个请求还差多少 token"，prefill 与 decode 是同一条
补 token 的逻辑，区别只体现在 `num_computed_tokens` 与预算分配上。

**误读 4：API server 进程里跑模型。**
实际：API server 只做协议、tokenize、流式转发；模型在 worker 进程里，调度在
engine core 进程里。三者通过 ZMQ 与 RPC 通信（第 7、11 章）。

**误读 5：抄下来的行号永远有效。**
实际：行号只对当前 commit 有效。课程的做法是"路径 + 行号 + 类名/函数名"三重定位，
换版本时先跑 `check_refs.py`，再按符号名重新定位。

## 自测

**1.** 你克隆了一份 vLLM 源码，`python3 -c "import vllm; print(vllm.__version__)"`
输出 `dev`。这说明源码有问题吗？应该用什么确认版本？

<details><summary>参考答案</summary>

不说明有问题。版本号由 `setuptools-scm` 在构建时写入 `_version.py`，直接读源码树
不构建就没有这个文件，`vllm/version.py` 走异常分支返回 `"dev"`。用
`git log -1 --format='%H %ad'` 确认 commit。

</details>

**2.** 有人告诉你"`Scheduler.schedule()` 里先处理所有 prefill 再处理 decode"。
你怎么用源码反驳（或确认）这个说法？

<details><summary>参考答案</summary>

先看 `schedule()` 开头的注释（约 732—744 行）：注释明确说调度器里没有 decode
阶段也没有 prefill 阶段，每个请求只有 `num_computed_tokens` 与
`num_tokens_with_spec`，调度就是给请求补 token 使其追上。再看主循环：running
队列与 waiting 队列的处理顺序是"先补 running 的欠账，再接纳 waiting"，但这与
"prefill/decode 阶段"不是一回事。

</details>

**3.** 要定位"请求被抢占时 KV 块怎么处理"，用本章的哪条方法最快？

<details><summary>参考答案</summary>

入口反查 + 边界穷举。先 `grep -n "_preempt" vllm/v1/core/sched/scheduler.py`
找到抢占函数，再顺着它看调用了 `kv_cache_manager` 的哪个方法（`free` 相关），
最后读那个方法的实现与调用点。边界穷举保证你会去看"块归还后引用计数怎么变"。

</details>

**4.** `vllm/engine/llm_engine.py` 只有 7 行，为什么它还存在？

<details><summary>参考答案</summary>

它是兼容别名：`from vllm.v1.engine.llm_engine import LLMEngine as V1LLMEngine;
LLMEngine = V1LLMEngine`。外部代码与 `vllm/__init__.py` 的惰性导出仍然按老路径
导入，保留别名可以让这些调用不破。读实现要去 `vllm/v1/engine/llm_engine.py`。

</details>

**5.** 为什么课程要求代码片段标注行号，而不是只写文件名？

<details><summary>参考答案</summary>

文件动辄几千行（`scheduler.py` 4118 行、`core.py` 3242 行），只给文件名等于没给
位置；行号让读者能直接跳到现场，也让 `check_refs.py` 能机器校验。代价是行号会
随版本漂移，所以还要配合类名/函数名做二次定位。

</details>

**6.** 用一句话说明 `transformers` 的 `generate` 与 vLLM 的核心差别。

<details><summary>参考答案</summary>

`generate` 对一批固定张量做推理；vLLM 对一组持续进出的请求做资源调度（KV 块、
token 预算、进程间流水），推理只是调度结果的一次执行。

</details>

## 延伸阅读

- `docs/design/arch_overview.md`：官方架构总览，本课程第 2、3、7 章都会引用。
- `docs/design/paged_attention.md`：PagedAttention 的动机与块表设计。
- `docs/design/prefix_caching.md`：块哈希与前缀命中的官方说明。
- `AGENTS.md`（vLLM 仓库根）：项目的贡献规范，能看出代码风格与测试要求。
- 论文 *Efficient Memory Management for Large Language Model Serving with
  PagedAttention*（SOSP'23）：理解设计动机的原始材料。
- 下一章：[第 1 章 项目全景](../01-project-map/README.md)。
