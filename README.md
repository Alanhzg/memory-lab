# Memory Lab · 个人助手记忆实验

[12 月 29 日 P2.6 更大规模门控验证](reports/longmemeval-p26.md) · [12 月 29 日 P2.5 按需复核与调用成本对照](reports/longmemeval-p24.md) · P2.4 单次证据重选与复现 · [测试汇总](reports/summary.md) · 只在实验入口启用，原检索保持不变。

[12 月 23 日 P2.3 保护前四与多段补证](reports/longmemeval-p23.md) · 512 Token 主对照仍用原混合检索。含实验复现、合成压力题、容量诊断和逐段核查。

[12 月 23 日 P2.2 精排、原文片段与引语保真复测](reports/longmemeval-p22.md) · [测试汇总](reports/summary.md) · 新路径独立运行，未替换原混合检索。

[12 月 23 日 P2.1 本地向量召回、融合与分层对照](reports/longmemeval-embedding.md) · 512 Token 保留原混合检索；向量路径须显式指定，不影响原有命令。

[12 月 23 日 P2.1 会话二次检索对照与复现](reports/longmemeval-session.md)

[12 月 21 日优化复测与复现命令](reports/longmemeval-p0.md) · [测试汇总](reports/summary.md)

[LongMemEval_S 首轮公开数据测试 · 30 题结果和复现](reports/longmemeval-dev30.md)

[LongMemEval_S · Qwen4-35B-A3B 对照 · 30 题结果](reports/longmemeval-qwen4.md)

[本机 GPU 试跑 · Qwen3.5 4B 与 9B 五题对照和复现命令](reports/local-gpu.md)

[内网 Qwen4 与本机 Qwen3 的五题对照](reports/model-comparison.md)

[上次实验的五个遗漏 · 逐场景错误归因](reports/error-analysis.md)

## 查一条证据为什么漏掉

见 [全链路日志设计和复现步骤](docs/observability.md)。分层对照完成后运行 `uv run python -m experiments.audit runs/<对照运行编号>`，用浏览器打开该目录中的 `audit.html`。需要同时保留本次标注和对照目录。旧快照缺少模型请求事件。

## P2 分层检索试跑

先看 [五个场景的逐题结果](reports/layered.md)，再看 [预算收紧后的结果](reports/layered-stress.md)。报告中每题列出各策略选进上下文的原文和遗漏项。L2 是首句卡片，L1 是当前已确认事项的文本视图，L0 是完整来源。三种策略共享同一个已授权、核验过版本的候选池。按缺口策略依次考虑 L2、L1、L0，同层优先补充每个新增 Token 能支持更多字段的片段。

以下命令使用已保存的模型判断，仅在本机启动分词服务。环境要求同下方开发检查。

```powershell
uv run pytest -q
uv run python -m experiments.compare_layers reports/layered-input
uv run python -m experiments.compare_layers reports/layered-input --stress
```

要重新调用本地模型，执行 `uv run python -m experiments.layered`，将打印的 runs 目录替换以上命令中的 reports/layered-input。重新标注的判断与耗时可能变化。筛选阶段不读取标准答案。详见 [进度记录](docs/PROGRESS.md)。

## P2 开发检查

查看 [两道题的证据选择对照](reports/p2-dev.md)。Windows 本地需有 Ollama 安装目录下的 llama-server.exe 和已下载的 qwen3:4b。无需启动 Ollama 服务。程序在本机临时端口调用离线模型，结束后释放进程，未接入付费服务。

```powershell
uv sync --locked
uv run pytest -q
uv run python -m experiments.p2
# 将下方路径替换为上一条命令输出的目录
uv run python -m evaluation.p2_report runs/20261216T024027Z-bad6a6d6
```

仅用 data/p2-dev 合成题。任务给出需求字段名，模型依据授权原文自行判断每条记录支持哪些字段、是否重复。固定排序和去重排序最多取四条，遇到超预算片段跳过。按缺口选择每轮最大化新增字段数与新增 Token 的比值，平局沿用原排序。预算包含证据正文、ID、版本和换行，单独统计字段判断开销。比较范围与局限见 [进度记录](docs/PROGRESS.md)。

## 十二月新场景

双击 `reports\十二月新场景.cmd` 打开[逐题验收](reports/december/personal.html)，或直接查看[问答表](reports/december/personal.md)。运行 `uv run python -m experiments.december` 可复现。命令核对规则和数据快照，结果与十一月回归报告分开保存。首次 20/24 题通过，四个遗漏见 [进度记录](docs/PROGRESS.md)。

## P1.5 交互实验台

双击 `reports\打开验收报告.cmd` 查看[单题回放](reports/p15/personal.html)。从聚餐改期开始，先看相关消息和实际回答，再看判定理由。选择「接着看」可查看后续确认。打开「全部问题」可按类别或关键词筛选。[新版截图](reports/p15/preview.png)

需要自己写入或提问时，通过下方启动器打开页面，选择右上角「自由实验」。

在项目根目录双击 `启动记忆实验台.cmd`，或执行 `uv run --locked python -m experiments.lab --open`。服务只在本机运行，保持命令窗口打开，按 Ctrl+C 关闭并清空临时数据库。用合成内容体验确认、拒绝、追问、推进时间与撤权。提问需带事项名称。

[实验台截图](reports/lab.png) · [验收步骤与实现对照](docs/IMPLEMENTATION.md) · [新回归报告](reports/p15/personal.md) · [执行记录](docs/PROGRESS.md)

## P1 原始验收入口

原始 P1 报告保留历史结果。[查看旧版截图](reports/preview.png)

在浏览器中打开 [小林的十一月](reports/personal.html)，无需联网。也可直接阅读 [60 道题的期望和实际结果](reports/personal.md)。

1. 默认打开 11 月 2 日的聚餐。确认六点仍生效，七点只是提议。搜索「聚餐」，依次查看 11 月 3 日确认七点、提议八点和次日拒绝改动后发生了什么。
2. 点击「只看失败」。在运动课问题下对照正确来源、实际返回与系统匹配的主题。点击「每日原始记录」查看输入侧档案。这里会保留历史合成样本，包括后来撤权的内容，仅用于离线核查。
3. 点击「怎么看结果」查看九类检查。一次通过要求状态、引用、未决提议和标注的关键内容符合要求，多余的无关缺失提示也会判错。

```powershell
$env:PYTHONUTF8 = "1"
uv sync --locked
uv run pytest -q
uv run python -m experiments.personal
```

新回放会新增 runs 下的独立目录并刷新 reports/p15/personal.html 和 personal.md，原 P1 报告保留在 reports 根目录。manifest.json 保存输入哈希和配置，writes.jsonl 记录写入决策，trace.jsonl 记录提问当时的版本和引用，metrics.json 和 failures.jsonl 用于独立评分。评分器在回放结束后才读取 gold.jsonl。仅将合成数据用于此报告，勿替换为个人原始记录。

语音使用合成转写，记录提供会话主题。规则按题目和主题的字面匹配返回带出处的记录。当前只支持每个事项一个未决提议，有效期 72 小时，摘要卡片有效期 7 天。历史问题以最初版本为目标。没有接入真实日历、语音识别、模型或通知服务。结果不能代表自然语言回答准确率。所有回放新建 SQLite，未迁移早期实验库。

## 早期月报开发样例

本地用浏览器打开 [逐题验收页](reports/baseline.html)，无需启动服务。也可直接看 [Markdown 报告](reports/baseline.md) 和 [交接记录](docs/PROGRESS.md)。

1. 查看事项状态表，确认卡片过期后仍可读取已确认的事项，取消后旧卡片失效，撤权后历史也不可见。
2. 展开 B01，核对同分时 ID 排序如何影响风险证据。勾选「只看遗漏任务」，打开 B04，对比被截断的进展和未被召回的风险。
3. 取消筛选，核对 B02 的首次会议原话、B03 无风险证据时的分母和 B05 单条记录覆盖多个字段的情况。

在项目根目录复现，命令会新增独立运行目录并刷新两份报告。

```powershell
$env:PYTHONUTF8 = "1"
uv sync --locked
uv run pytest -q
uv run python -m experiments.baseline
```

P1 使用 data/baseline 的 30 个合成项目，P0 开发样例仍在 data/fixtures。配置见 configs/baseline.json。运行时对照 configs/baseline.lock.json 检查材料、任务、标准答案和配置的 SHA-256，不一致时停止发布报告。仅评分器读取标准答案。HTML 展示合成原文，勿将私有数据放入此目录。

在 runs 下对应的 trace.jsonl 中，candidates 记录候选与分数，selected_ids 为 Top-K，context_ids 为字符预算内的证据，sent_ids 为实际发送的记录。离线时 sent_ids 为空，used_ids、cited_ids 和模型延迟均为 null。上下文按排名顺序装入，到首条超预算记录即停。模型及分词器可通过 replay 的 model、tokenizer 参数注入，名称和单位须与配置一致。

## 复现 P0

在含 AGENTS.md 的 memory-lab 目录中使用 PowerShell。首次同步会建立项目内 .venv，可能需要联网下载依赖。回放无需密钥。

```powershell
$env:PYTHONUTF8 = "1"
uv sync --locked --python 3.12
uv run pytest -q
uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2
uv run python -m memory_lab replay --fixtures data/fixtures --top-k 4
```

终端显示带记录 ID 和版本的片段。每次回放在 runs/<run_id>/ 下新建独立的 memory.sqlite、manifest.json、trace.jsonl、metrics.json 和 failures.jsonl。数据库含原文，轨迹仅含标识与统计信息。

检索使用人工 query_terms，按用户和项目过滤后，按命中的不同词数降序、ID 升序、版本降序排列，排除零命中。评分器按字段检查入选 ID，任一可接受证据命中即计一次。无证据字段不进分母，分母为零时覆盖率为 null，按任务平均时跳过。此处仅测检索覆盖。

## 目录职责

| 路径 | 负责什么 |
|---|---|
| AGENTS.md | Codex 每次进入项目时遵循的协作约定 |
| docs/design.md | 三项创新设计原稿，解释为什么做 |
| docs/PLAN.md、docs/PROGRESS.md | 分阶段验收标准和跨会话交接 |
| docs/research.md | 外部记忆系统与论文调研，对照三项创新 |
| configs/ | 固定基线、实验变量、模型与预算配置，不存密钥 |
| data/fixtures/ | 可公开的合成输入和独立答案 |
| data/private/、processed/、splits/ | 私有原始数据、处理结果及分组清单 |
| src/memory_lab/memory/ | L0 证据、L1 事项版本、L2 派生卡片 |
| src/memory_lab/retrieval/ | 固定 Top-K、去重、按缺口补证 |
| src/memory_lab/routing/ | 写入分流、查询意图、置信度校准与回退 |
| src/memory_lab/rsi/ | 内容修正、策略版本、经验提炼和验证 |
| src/memory_lab/adapters/ | 模型、分词器、Agent 运行时接口与离线替身 |
| src/memory_lab/telemetry/ | 关联 task_id 与 run_id，记录证据去向、耗时和调用 |
| evaluation/ | 读取标准答案，独立评分和错误归因 |
| experiments/ | 调用公开接口运行各组实验，不在这里复制业务逻辑 |
| tests/ | 单元、集成、历史失败回归测试 |
| runs/、reports/ | 本地逐次运行记录与可分享的脱敏汇报成果 |

包中空目录用于说明边界，后续按任务添加代码。原稿的四周是工作量估计，以验收通过作为推进条件。
