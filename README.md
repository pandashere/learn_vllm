# learn_vllm

vLLM 源码解读课程：自顶向下读一遍当前主线的 vLLM（约 147 万行 Python + 300 个
native 源文件），从进程模型讲到 attention kernel。

课程锚定同一份源码：

```text
commit 607c592b7ac680f7693fbc392e2dbd9b23a495f2
date   2026-11-30（main 分支）
对应   PyPI vllm 0.34.0 之后的开发版
```

## 源码基线（Source baseline）

课程不是"读完就过期"的文章，而是钉在一份可复现的源码快照上。下表就是本课程的
**基线**：正文里每一条 `路径:行号` 都以它为准。

| 项 | 值 |
|---|---|
| 上游仓库 | <https://github.com/vllm-project/vllm> |
| 基线 commit | `607c592b7ac680f7693fbc392e2dbd9b23a495f2` |
| commit 日期 | 2026-11-30（main 分支） |
| 发布线 | PyPI `vllm 0.34.0` 之后的开发版（0.34.x 释放后的主线快照） |
| 构建依赖 | `torch==2.14.0`；Python `>=3.11,<3.15`（`pyproject.toml`） |
| 规模 | 3,740 个 `.py`（约 147.6 万行）；`csrc/` 下 293 个 native 源文件 |
| 课程默认路径 | `/home/zhaochen/learning/.vllm-src`（换机器用 `VLLM_SRC` 覆盖） |

复现这份基线（GitHub 支持按 SHA 取对象）：

```bash
git init .vllm-src && cd .vllm-src
git remote add origin https://github.com/vllm-project/vllm.git
git fetch --depth 1 origin 607c592b7ac680f7693fbc392e2dbd9b23a495f2
git checkout FETCH_HEAD
git log -1 --format='%H %ad %s'      # 应打印 607c592…
```

想升级到相近版本时，直接对着新 checkout 跑：

```bash
VLLM_SRC=/path/to/newer/vllm python3 tools/check_refs.py
```

越界的坐标就是要重新定位的地方——按正文给出的类名/函数名搜一下即可，讲解逻辑
通常不用改。这就是"锚定基线"而不是"锁死版本"的含义。

## 快速开始

```bash
# 1) 源码副本（课程默认路径；也可以放到任意位置并设置 VLLM_SRC）
git clone --depth 1 https://github.com/vllm-project/vllm.git ../.vllm-src

# 2) 阅读器（默认 0.0.0.0:8000）
python3 viewer/serve.py
```

打开 `http://localhost:8000`。左侧是按目录分组的课程章节，右侧面板内嵌
DSH（DeepSeek Harness Web GUI），可以边读边问。

右侧面板是**普通 iframe**，只依赖一个地址：

```bash
# 默认取 $DSH_WEB_URL，否则 http://127.0.0.1:3080/
LEARN_VLLM_DSH_URL="http://127.0.0.1:3080/" python3 viewer/serve.py

# DSH 需要登录时，把 `dsh web` 打印的带 token 的 URL 粘进面板的齿轮图标即可
```

版本兼容性说明见 [`docs/embedding.md`](docs/embedding.md)：面板与 DSH 之间没有
任何私有 API 约定，DSH 换端口/换路径/加 token，只需改一个 URL。

想直接把某一章发给别人，用深链：

```text
http://localhost:8000/?doc=lessons/09-kv-cache/README.md
```

章节之间的相对链接（包括指向目录的 `../08-scheduler/`）会在阅读器里开成标签页，
不会整页跳走。想要纯阅读视图（不加载 DSH 面板），加 `?panel=off`：

```text
http://localhost:8000/?panel=off&doc=lessons/09-kv-cache/README.md
```

## 界面预览

![课程首页](docs/assets/overview.png)

![章节正文](docs/assets/chapter.png)

## 目录

```text
learn_vllm/
├── README.md               你在这里
├── AGENTS.md               在本仓库工作的 agent 约定
├── lessons/                课程正文（21 章，一目录一章）
│   ├── README.md           课程总目录与阅读路径
│   ├── 00-reading-guide/   读码方法、版本锚定、引用格式
│   ├── 01-project-map/     仓库地图、工程骨架、地层
│   ├── 02-architecture-highlights/  六个关键设计
│   ├── 03-request-lifecycle/        端到端时序
│   ├── 04..06              服务层、配置、输入处理
│   ├── 07..10              引擎核心：进程、调度、KV、输出
│   ├── 11..14              执行层：worker、runner、attention、编译
│   ├── 15..18              模型层与高级特性
│   └── 19..20              部署运维、性能可观测
├── notes/                  术语表与阅读笔记
├── docs/
│   ├── course-style.md     写作规范（结构、引用、术语、深度）
│   ├── source-map.md       模块 ↔ 路径 ↔ 关键类 的源码地图
│   ├── embedding.md        DSH 面板的嵌入方式与版本兼容
│   └── reviews/            5 份"目标读者"交叉评审报告（281 条意见）
├── viewer/                 Markdown 阅读器 + DSH 侧栏
│   ├── serve.py            静态服务、文件索引、当前位置上报、DSH 探测
│   ├── mcp_server.py       可选的 MCP server（把"用户正在读哪一节"暴露给 agent）
│   └── static/             前端（index.html + vendor）
└── tools/
    └── check_refs.py       校验正文里的 `路径:行号` 引用
```

## 课程怎么读

1. **第 0—3 章一次读完**。这是地图：版本锚定 → 仓库地图 → 设计亮点 → 端到端时序。
2. **第 7—12 章按顺序读**，是主干（进程 → 调度 → KV → 输出 → 执行 → runner）。
3. 第 13—14 章偏底层，第一遍可只读总览与数据结构。
4. 第 15—20 章按使用场景挑读，第 20 章的排查表建议都看一遍。

每章结构固定：本课定位 → 术语先行 → 模块总览 → 关键数据结构 → 主流程拆解 →
实现细节 → 边界与错误路径 → 源码坐标 → 常见误读 → 自测 → 延伸阅读。

## 维护与校验

所有引用都写成 `vllm/...py:732-770` 的形式，可机器校验：

```bash
python3 tools/check_refs.py                 # 全量：文件是否存在、行号是否越界、内部链接
python3 tools/check_refs.py --stats         # 每章行数 / 引用数 / 代码块数
python3 tools/check_refs.py lessons/09-kv-cache/README.md
VLLM_SRC=/path/to/other/vllm python3 tools/check_refs.py   # 换版本后查漂移
```

升级到相近版本时，先跑一遍：越界的坐标就是需要重新定位的地方（按正文给出的类名/
函数名搜索即可），讲解逻辑通常不用改。

## 侧栏 agent 上下文（可选）

阅读器会把"当前文档 + 屏幕顶部标题 + 滚动百分比"写到
`/tmp/learn-vllm-viewer-state.json`。在本仓库里工作的 agent 先读这个文件，就能回答
"我正在读的这一节是什么"。如果希望用 MCP 工具的形式暴露，运行
`python3 viewer/mcp_server.py`（stdio），它提供 `get_current_view` 与
`get_current_section` 两个工具，注册方式见 `docs/embedding.md`。

## 注意

- `docs/design/` 的引用来自上游仓库，路径相对源码根，不是本仓库。
- 课程正文只读源码，不修改 `../.vllm-src`；需要实验时另建 venv。
- 右侧面板嵌入的 DSH 是本机服务，不要把它暴露到不可信网络。
