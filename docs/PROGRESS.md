# 跨会话交接

当前为 P1.5 本地验收，未进入 P2。见 [实验台和设计对照](IMPLEMENTATION.md)。

## 2026-12-14 P1.5 按顺序执行记录

1. 完成 P1 原样快照，17 项测试通过。执行 `git push origin main`，再用 `git ls-remote origin refs/heads/main` 确认远端 [f5c1b35](https://github.com/Alanhzg/memory-lab/commit/f5c1b35647573229bf3609cd6c229fad7b20d083)。保留旧报告 51/60，未将其视为正式冻结。
2. 独立使用琴、琴课、钢琴课等输入，检查同一处优先匹配最长主题、不同位置分别匹配。修复首次提议尚无生效版本时的查询。三例检查通过。首次新回放 `runs/20261214T075608Z-dd133ac9/`。
3. 用 `uv run --locked python -m experiments.lab --port 8765` 运行本机实验台。内置浏览器不可用，在 runs 下安装临时 playwright-core 使用 Edge 复测，写入、确认、拒绝、历史、过期、完成、撤权、重置均通过。
4. 新增 9 项独立测试。执行 `uv run pytest -q` 得 26 通过、0 失败。执行 `uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 得 2/4，见 `runs/20261214T080007Z-794b278c/`。执行 `uv run python -m experiments.personal` 得 60/60，见 `runs/20261214T080029Z-300fa0f3/` 和 [新报告](../reports/p15/personal.md)。已比对 P1 和 P1.5 的三份输入 SHA-256，均相同。已知回归集不能证明泛化。
5. 更新 README、PLAN 和实现对照表。未接入真实模型、调度或日历，未验证自然语言泛化。下一步是用户交互验收，并单独准备未见事件进行验证。

## P1 历史记录

2026-12-14 修复验收页显示兼容性。增加 UTF-8 BOM、无脚本问答表和 Windows 浏览器入口。执行 `uv run python -m experiments.personal` 生成 `runs/20261214T072428Z-fc2b5b9b/`，结果仍为 51/60。`uv run pytest -q` 通过 17 项，失败 0 项。Edge 截图 reports/preview.png 中文正常。原预览器乱码原因未能复现，待用户核查。

P1 已按 v2.9 场景重做。当前为待人工核查的个人助手回放，尚未冻结。打开 [小林的十一月](../reports/personal.html) 或 [逐题报告](../reports/personal.md)。

| 任务 | 状态 | 证据 |
|---|---|---|
| P0 离线纵向验证 | 已完成 | 8 项通过，0 项失败。合成月报 K=2 覆盖 2/4，K=4 覆盖 4/4 |
| P1 个人助手基线 | 待验收，未冻结 | 17 项测试通过，60 次场景检查中 51 次通过，9 次失败 |
| P1.5 交互实验台 | 已实现，待验收 | 26 项通过，已知 60 次回放通过 |
| P2 分层补证 | 待开始 | — |
| P3 轻量决策 | 待开始 | — |
| P4 双向 RSI | 待开始 | — |

每次在这里追加日期、任务号、变更、实际执行命令、通过数与失败数、运行目录、阻塞项、下一项。同步更新首行和表格。

## 2026-12-14 P0 离线验证

使用 uv 0.12.15、Python 3.12.14、pytest 9.2.0。项目无 Git 元数据，manifest 保存运行源码与输入的 SHA-256。默认 uv 缓存不可写，改用项目内 .uv-cache。已生成 uv.lock。首次回放终端中文乱码，设置 UTF-8 后复跑正常，两次排序和评分一致。

在 memory-lab 下执行了以下命令。创建环境的第一条仅在首次搭建时执行。

```powershell
uv venv --python 3.12
uv sync
$env:PYTHONUTF8 = "1"
uv sync --locked
uv run pytest -q
uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2
uv run python -m memory_lab replay --fixtures data/fixtures --top-k 4
```

实现 SQLite L0 写入、授权过滤、固定 Top-K、引用输出、独立字段评分及逐题轨迹。最终测试 8 通过、0 失败，耗时 0.26 秒。重开数据库重复导入仍为 5 条。u2 的 r05 未进入 u1 候选。测试还覆盖项目隔离、排序、空匹配、分母、三类失败归因和重复回放。

| 最终运行目录 | 入选顺序 | 覆盖 | 遗漏 |
|---|---|---|---|
| `runs/20261214T033909Z-8c8dce65/` | r01、r02 | 2/4 | 风险、范围原话 |
| `runs/20261214T033909Z-8baec3be/` | r01、r02、r04、r03 | 4/4 | 无 |

K=2 的 trace.jsonl 显示前两条各命中 3 个词，均支持进展和时间。r04 命中 2 个词，r03 命中 1 个词，均已召回，因排名超出 K 被截断，详见 failures.jsonl。

仅有 1 个合成任务，使用人工查询词。未评测意图识别、回答生成或证据使用。模型调用为零，无法推断成本收益。当前无阻塞，尚未进入 P1。验收后建议 P1a 补齐 L1 版本与状态、L2 引用及撤权和过期回归测试。

## 2026-12-14 P1 可信基线

- P1a 增加 L1 事项修订、状态与历史查询，以及 L2 卡片引用。读取时校验用户、项目、撤权、来源版本、事项版本和卡片有效期。独立演示见报告。
- P1b 首批 5 题经用户核对后扩展到 30 个独立项目，共 132 条跨周记录。数据与开发样例分离。任务、材料、标准答案及配置的候选快照见 configs/baseline.lock.json。
- P1c 提供可替换模型和分词器，固定 Top-3、128 字符预算（含引用）、提示和种子 0。离线未连接模型，写入、查询、后台和重试调用均为零。生成质量、真实 Token 和模型延迟待测。

```powershell
$env:PYTHONUTF8 = "1"
uv sync --locked
uv run pytest -q
uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2
uv run python -m experiments.baseline
```

最终测试 14 通过、0 失败。P0 回归为 2/4，见 `runs/20261214T064027Z-ec82cb77/`。P1 见 `runs/20261214T064027Z-3cde23e8/`。平均覆盖率 78.06%，11/30 题完整。15 项被截断，11 项未召回，另有 6 项缺少证据不计分。B04「夜间断网」没有命中手工查询词，扩大 K 也无法召回。

本轮检索仅使用 L0。L1/L2 通过独立测试和演示验证，尚未比较分层策略。多个合成项目复用句式。下一项为人工核查报告并冻结配置，通过后再进入 P2。

## 2026-12-14 P1 个人助手场景重做

此前 30 题月报为开发样例，保留历史成绩。新增 data/personal，共 30 天，300 条聊天、80 条语音转写、40 条日历、20 条会议记录、100 条闲聊、4 次权限操作。共 60 次提问。模拟数据带预设主题，包含手写对话与模板背景。仅反映同一个虚拟用户，未作为独立盲测集。

将候选和已生效版本分开，支持基准版本校验、拒绝、候选超时、待办完成、按事项校验卡片与撤权。按时间回放，先写轨迹再评分。来源、状态和关键内容分别核对。仅规则复述原文，未评测真实生成、模型延迟、提醒投递及跨用户泛化。模型调用为零。

```powershell
$env:PYTHONUTF8 = "1"
uv run pytest -q
uv run python -m experiments.personal
uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2
```

17 项通过、0 项失败。P0 仍为 2/4，见 `runs/20261214T072043Z-e31bc37f/`。Edge 无头模式验证了提议展示、失败筛选、题目切换、搜索、按日查询和指标说明。

初次回放 `runs/20261214T071935Z-0c97e1fb/` 通过 54 题。人工复查发现 3 道综合题夹带无关的缺失提示，评分器原先未扣分。保留检索规则与输入，修正评分后 `runs/20261214T072037Z-9054c8cb/` 通过 51 题。6 题因主题重叠多问了一次，3 题多答了无关内容。5 道撤权检查都没有返回撤销的证据，但 T59 的回应不符合预期。8 条标注待办均被提取，提议误改 0 次。正式冻结前需人工核查。建议用独立开发数据验证主题匹配与同名冲突，再用未见事件评测，暂不进入 P2。
