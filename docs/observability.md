# 从一条遗漏追到原始材料

用浏览器打开对照目录下的 `audit.html`。首屏按题列出最小预算下按缺口选择漏掉的内容。先读原文下方的一行，核对模型编号、模型返回、规则保留字段和最后一次选择理由。展开后可核对其他策略、逐轮选材、写入记录和模型请求。页面是 UTF-8 带 BOM 的离线文件。自动分析另存为 `audit.json`。

## 如何复现

在项目根目录运行。前两步需要本机 llama-server 和 Qwen3 4B 权重，第二步只使用分词。下例仅用于仓库内合成数据。两处均去掉 `--capture-synthetic` 时，新增事件默认只保留正文长度和 SHA-256 摘要。两次运行的目录名取自命令输出。

```powershell
$env:PYTHONUTF8 = "1"
uv run python -m experiments.layered --capture-synthetic
$labels = "runs/<标注运行编号>"
uv run python -m experiments.compare_layers $labels --capture-synthetic --local-only
uv run python -m experiments.audit runs/<对照运行编号>
```

短预算在第二条实验命令追加 `--stress`，对新目录重新执行 audit。`--local-only` 保留已有 reports。audit 从同级标注目录和对照目录读取 manifest 与事件，无需服务、数据库或答案文件。旧快照仍可作对照，无法追溯原始模型请求。若运行异常，直接查 events.jsonl 末尾的错误类型和最后一个开始事件。未正常结束的运行不出完整诊断。

## 每一步能查什么

|疑问|事件和判读|
|---|---|
|记录是否真的入库|store.record 回读比对版本和正文，persisted 为假时检查主键冲突。store.ingest 记录新增数和总数。|
|谁决定修改记忆|分层输入的事项和状态由合成数据提供。个人回放使用 diary.classify 记录规则结果，diary.written 区分存档、屏蔽与实际写入。memory.transition、before、reject、commit 区分尝试、原状态、拒绝与提交。提议不推进生效版本。|
|能否访问|store.authorize 记录同作用域可用 ID，store.excluded 标记撤权与旧版本。不同用户或项目在 SQL 层隔离，查询日志不枚举其他人的记录。memory.resolve 记录历史修订和失效原因，card.check 核对卡片绑定，过期另记。|
|模型究竟看见什么|retrieval.rank 记录顺序、得分、层级、来源、版本和正文摘要。annotation.map 对相同文本共用短编号。model.call.start 记录最终提示、参数、约束、尝试序号。查看 model.http、response、parse 和 call.end 核对响应、停止原因、用量、耗时与解析失败。|
|模型与业务规则是否一致|annotation.restore 记录原始字段、分组、原话规则移除项与最终标签。annotation.loaded 对照实际复用的标签。外部只能核对可见输入输出，无法观察模型的内部思考。当前协议不返回置信度或依据，记为 null。|
|哪一轮漏选|selection.round 的 before 和 after 是模型预测已找到的字段。gain 是本轮预测可新增的字段。tokens 是追加后完整上下文大小，delta 是增量。按缺口先比较层级，再比较新增字段数除以增量，平局沿用原排名。跳过分词的候选无成本值。unvisited 表示这一轮未检查。|
|模型是否使用了材料|selection.context 留下实际拼接内容、停止原因与剩余候选。分层实验只调用字段判断模型，未调用回答模型。发送列表为空，使用和引用未知。tokenizer.total 单列本地分词请求统计，含启动探测。|
|答案是否足够|全部选择完成后，由评分器单独核对来源、必需文本和原话层级，写 evaluation.result。audit 对比预测和可支持字段，不把评分结果反馈给选择器。字段不符可定位到一条记录，不能据此推断模型内部原因。|

## 日志约定与核查边界

- 每个运行在 `runs/<run_id>/events.jsonl` 逐行追加并刷新。schema 1 使用 trace_id 关联标注与对照，run_id 区分复用同一标注的实验。event_id、seq 在单次运行内定位顺序。UTC 时间用于跨进程查看，duration_ns 用单调钟测量。按 task_id、span_id、parent_span_id 关联操作。全局写入通过作用域、来源 ID、版本和修订号关联到具体问题。manifest 保存配置、源码与数据哈希、种子和模型信息。
- 诊断检查事件顺序、运行关联、版本与权限、标注读取、选材和评分编号、预算。开启正文后还核对请求中的材料、原始返回、完整上下文重建。默认模式缺少原文，无法独立重建这些内容。没有异常提示只表示这些检查通过。日志没有签名，不能证明文件未遭篡改。
- P0、个人回放及 P2 开发实验也输出事件。自动生成诊断页限分层实验。交互式个人输入不自动落盘。真实系统的回答、工具调用、提醒回执、后台进化尚未运行，后续接入时沿用 trace_id 并记录每次尝试及回执。
- 新增事件仅面向本地实验。ID、字段名、策略、模型分组等结构化数据仍可见，摘要可被猜测。原有数据库、报告、配置可能包含合成正文。不要用真实隐私或密钥作为测试材料，不提交 runs。日志未设置自动清理，归档或清理时注意标注目录可能被多次复用。逐轮写盘会增加耗时，不能和未开启日志时直接比较延迟。
