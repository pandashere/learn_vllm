# 课程建设计划

目标：产出一套锚定单个 commit 的 vLLM 源码解读课程，自顶向下、每章可独立阅读、
引用可机器校验，并配一个带 DSH 侧栏的阅读器。

## 一、约束

| 项 | 决定 |
|---|---|
| 源码 | `/home/zhaochen/learning/.vllm-src`，commit `607c592b`（2026-11-30） |
| 语言 | 简体中文，术语中英对照，统一译名表见 `docs/course-style.md` |
| 每章体量 | 500—900 行 Markdown，≥ 6 个真实代码片段 |
| 引用 | `路径:起-止`，`tools/check_refs.py` 必须通过 |
| 顺序 | 自顶向下：全局 → 入口 → 引擎 → 执行 → 模型/特性 → 运维 |
| 阅读器 | 复用 Rust 课程的 UI；右栏由 PTY 终端改为 DSH iframe |

## 二、章节与分工

| 章 | 主题 | 主要素材 | 备注 |
|---|---|---|---|
| 00 | 阅读指南 | 版本/引用/读码方法 | 主线自写 |
| 01 | 项目全景 | 目录、构建、地层 | 主线自写 |
| 02 | 架构亮点 | arch_overview + 六个设计 | 主线自写 |
| 03 | 端到端时序 | api_server → AsyncLLM → step | 子任务 A |
| 04 | OpenAI 服务层 | entrypoints/openai + launchers | 子任务 B |
| 05 | 配置系统 | config/、arg_utils | 子任务 C |
| 06 | 输入处理 | input_processor、Request | 子任务 C |
| 07 | EngineCore | core.py、core_client、async_llm | 子任务 D |
| 08 | 调度器 | sched/ | 子任务 E |
| 09 | KV cache | core/ KV 四件套 | 子任务 F |
| 10 | 输出处理 | output_processor、detokenizer | 子任务 G |
| 11 | Executor/Worker | executor/、worker/、distributed/ | 子任务 G |
| 12 | ModelRunner | gpu/model_runner.py | 子任务 H |
| 13 | Attention 后端 | attention/ + csrc/attention | 子任务 I |
| 14 | 编译与 CUDA Graph | compilation/ | 子任务 I |
| 15 | 模型层/量化/MoE | model_executor/ | 子任务 J |
| 16 | 投机解码 | spec_decode/ | 子任务 K |
| 17 | 结构化输出 | structured_output/、parser/ | 子任务 K |
| 18 | LoRA 与多模态 | lora/、multimodal/ | 子任务 L |
| 19 | 分离式/KV 传输/容错 | kv_transfer/、kv_offload/ | 子任务 M |
| 20 | 性能与可观测 | metrics/、benchmarks/ | 子任务 M |
| 附录 | 术语表 | 各章术语 + 源码 | 子任务 N |

## 三、验收

1. `python3 tools/check_refs.py` 全量通过（源码引用零 ERROR；内部链接全部可解析）。
2. 每章结构齐备：本课定位 / 术语先行 / 主流程 / 源码坐标 / 常见误读 / 自测 / 延伸。
3. `--stats` 显示每章 ≥ 500 行、≥ 6 个带行号的引用。
4. 抽样复核：随机抽 3 个引用，逐个 `sed -n` 验证内容与正文描述一致。
5. 阅读器：`/api/files` 可发现全部章节；`?doc=` 深链可用；DSH 面板可加载、
   可改地址、无法连接时给提示。

## 四、已知取舍

- 不逐个模型讲实现（`vllm/models/` 1160 个文件），只讲注册表、构造约定与代表模型。
- 不把 CUDA kernel 逐行展开，讲接口、选型与绑定方式。
- V0 引擎已从主线删除，课程只留一节说明"地层"，不追述其实现。
- 课程不修改源码副本；需要实验时另建 venv。
