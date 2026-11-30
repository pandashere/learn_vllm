# 进度

状态：**课程完成，并完成一轮"目标读者"交叉评审与逐章修复**。

锚定源码：`/home/zhaochen/learning/.vllm-src`，commit `607c592b`（2026-11-30，
main，PyPI 0.34.x 之后的开发版）。

## 当前规模

| 项 | 数值 |
|---|---|
| 章节 | 21（第 0—20 章） |
| 课程正文 | 17,897 行 Markdown（评审后 +1,796） |
| 章内源码引用 | 1,536 条（其中 1,099 条带行号） |
| 全量引用（含术语表/目录） | 1,740 条，466 条内部链接，`check_refs.py` 全绿 |
| 代码块 | 716 个 |
| 术语表 | 213 条，10 组 + 英文反查表 + 符号表，758 行 |
| 勘误 | `findings.md` 23 条 |
| 评审报告 | `docs/reviews/` 5 份，共 281 条意见 |
| 校验 | `python3 tools/check_refs.py` → 24 文件 / 1,740 引用 / 全部通过 |

各章行数（评审后）：

```text
00 reading-guide            432      11 executor-worker           921
01 project-map              433      12 model-runner              964
02 architecture-highlights  437      13 attention-backends        897
03 request-lifecycle        931      14 compile-cudagraph         944
04 openai-server            908      15 model-layers             1000
05 config-system            879      16 speculative-decoding      894
06 input-processing         816      17 structured-output         857
07 engine-core              858      18 lora-multimodal           934
08 scheduler                944      19 disaggregated-kv          950
09 kv-cache                 999      20 performance-observability 950
10 output-processing        949
```

## 交叉评审与修复（第二轮）

**评审设计**：5 个评审 subagent，每个负责 4—5 章，代入同一个读者画像——
"5 年 Python 后端经验 + 懂高层算子优化（PyTorch/Triton/attention），但完全没有
infra/serving 背景"。要求只写报告、不改正文，并给可执行的修改建议。

| 报告 | 范围 | 意见（P0/P1/P2） |
|---|---|---|
| `docs/reviews/2026-11-30-review-a.md` | 00—04 | 52（9/21/22） |
| `docs/reviews/2026-11-30-review-b.md` | 05—09 | 60（6/35/19） |
| `docs/reviews/2026-11-30-review-c.md` | 10—13 | 55（4/20/31） |
| `docs/reviews/2026-11-30-review-d.md` | 14—17 | 60（3/16/41） |
| `docs/reviews/2026-11-30-review-e.md` | 18—20 + 术语表 | 54（3/34/17） |
| 合计 | | **281（25/126/130）** |

**修复方式**：报告按章拆回给**原章作者**（13 个章节作者 + 术语表作者），要求
P0 全修、P1 全修或说明理由、P2 择要；作者可用源码反驳评审。25 条 P0 全部处理，
其中 3 条是评审误报，作者给出了源码证据（`-ac` 实为 `--attention-config`；
`allocate_slots` 不缩量分配；抢占由 running 请求触发而非新请求到达）。

**这轮抓到的实质错误**（都已改进正文）：

- `query_start_loc` 的 padding 项应填真实 `num_tokens`（第 12 章图算错，会让
  attention 把 padding 当真实 query）。
- `min_tokens` 确实通过采样期 logits mask 实现（第 10 章原说"不屏蔽 token"，错）。
- `inference_time = prefill + decode` 是恒等式（第 20 章自测题干与答案互相矛盾）。
- CUDA Graph 的"首次见 descriptor"只发生在启动期捕获，运行期只 replay 或直调
  （第 14 章图与正文矛盾）。
- 投机解码预算推导漏了 849-860 的三处 `min` 与 `draft_slots`（第 16 章会推出
  "截断是死代码"）。
- DP=2/TP=2/PP=2 应有 8 个 worker，PP 箭头不能跨 DP（第 11 章进程图）。
- `csrc/cache/` 不存在，KV kernel 在 `csrc/cache_kernels*.cu`（第 1 章导航错）。
- `EngineClient` 在 `vllm/engine/protocol.py:43`（第 4 章前置知识指错文件）。
- 深克隆锚点：`git clone --depth 1` 拿不到指定 commit，改为 `git init` +
  `git fetch --depth 1 origin <sha>` + `checkout FETCH_HEAD`（第 0 章）。
- "块"的三层定义（逻辑块/页/物理块）统一，`num_gpu_blocks` 数的是逻辑块
  （第 9 章；不统一会算错 32 倍）。

**无障碍改进**（按读者画像补的）：

- ZMQ 最小知识前置到第 2、3 章（bind/connect 方向、ROUTER/DEALER 定址、
  PUSH/PULL 汇聚）；第 7 章在此之上深挖。
- 每个抽象机制补"能算的数字"：第 8 章预算/抢占算例、第 9 章每块字节数与块数、
  第 12 章张量形状、第 15 章 TP=2 的每卡权重形状、第 16 章接受率与加速比算例、
  第 20 章一次请求的六段耗时算例、第 3 章 512+64 的端到端算例（64 步，不是 65）。
- 全课程统一"前端/后端""调度步""块""TPOT"四个易漂移的术语。

## 已完成

- [x] 源码浅克隆并锚定 commit；统计规模（3740 个 py / 147.6 万行 / 293 个 native 源文件）。
- [x] 阅读器：Markdown 渲染、目录树、标签页、自动发现、视图状态上报、`?doc=` 深链、
      `?panel=off` 纯阅读、章内链接开标签页。
- [x] 右侧面板：DSH iframe（可折叠/拖宽/换地址/新窗口），服务端探测 401 与
      `X-Frame-Options`/CSP，登录提示，`docs/embedding.md`。
- [x] 写作规范、源码地图、21 章正文、213 条术语表、23 条勘误。
- [x] 校验工具 `tools/check_refs.py`（文件存在、行号边界、内部链接、`--stats`）。
- [x] 可选 MCP server `viewer/mcp_server.py`（`get_current_view` / `get_current_section`）。
- [x] 一轮读者交叉评审（281 条）与逐章修复，评审报告留档在 `docs/reviews/`。

## 已知限制

- 不逐个模型讲实现：只讲注册表、构造约定与 Llama/Qwen 类代表实现。
- CUDA kernel 不逐行展开：讲接口、选型与绑定，需要时按第 13 章坐标进入。
- 第 13/14/16 章各有个别分支（CUDA Graph 尺寸解析、ROCm 融合开关组合、
  投机方法的二级分派表）标注"以源码为准"，未逐分支走完。
- 第 0—2 章是导览章，按规范允许 380—500 行。
- 课程不修改源码副本；需要实验时另建 venv（`pip install -e .` 首次编译较慢）。

## 下一步（可选）

- 上游进入 0.35/0.36 后先跑 `python3 tools/check_refs.py`，按越界坐标更新；
  重点看 `vllm/v1/core/sched/`、`vllm/v1/worker/gpu/`、`vllm/compilation/`。
- 可以补"自定义模型接入""插件系统""端到端调优实战"三章。
- 阅读器可加：章内搜索、阅读进度记忆、打印样式；目前刻意保持小而薄。
