# Memory Lab · 个人助手记忆实验

P0 已跑通合成月报的离线检索和独立评分。进度与实测路径见 [交接记录](docs/PROGRESS.md)。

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
