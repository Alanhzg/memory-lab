# 跨会话交接

**最新：P2.6 更大规模门控验证已完成。** 40 道独立题上，`legacy_gated` 与强制复核最终选材一致，但20道初选不完整题中漏掉1道，门控语义召回19/20；总调用80→78，节省仅2.5%。不把门控作为默认路径。

## 2026-12-29 P2.6 · 更大规模独立门控验证

[结果与漏检审计](../reports/longmemeval-p26.md)。新增40题、560消息、120要求的 `data/p26`，运行时不读gold，评分侧验证初选完整性、门控召回和最终证据。

- `runs/20261229T023850Z-e65cb381`：legacy/fit/diverse/gated/legacy_gated 最终均29/40、109/120；复核次数40/39/39/38/38，总调用80/79/79/78/78。五条策略最终 IDs 完全一致，无最终退步。
- 门控跳过2题，其中1题初选完整、1题初选不完整；后者因四条初选都被唯一字段保护锁定，强制复核也未改变选材。门控召回率19/20，不宣称零漏检。
- p25小样本的8/8不能代表泛化。下一步优先做保护锁不确定性安全阀，并记录 `blocked_by_protection`；不继续盲目增加词项规则。

## 2026-12-29 P2.5 · 按需复核和调用成本

[结果与复现](../reports/longmemeval-p24.md)。新增纯规则 review filter：预算可行性、候选会话多样性、问题词增益和重复文本过滤均在模型调用前执行；selector 仍负责最终保护和 Token 核验。

- 30 道公开题同一初选、同一候选、同一 Qwen3.5 4B。每个策略各30次初选，复核请求：legacy 30、fit/diverse 22、gated 14、legacy_gated 12；总模型调用：60、52、52、44、42。真实事件归因通过 `model.call.start`、`reselect.call.start`、`model.http` 对账，非估算。
- 公开找齐：legacy 22/30、fit 22/30、diverse 21/30、gated 21/30、legacy_gated 22/30。`legacy_gated` 与 legacy 逐题初选和最终上下文一致，未造成额外退步。
- 独立 p25 合成集：8题、28个要求，legacy 4/8；fit/diverse/gated/legacy_gated 均为8/8，未与公开题合并分母。输入指纹和复现目录保留；样本很小，不宣称泛化。
- `pytest -q -p no:cacheprovider --tb=short`：299项通过，另16个子测试通过。两档最小回放仍为2/4和4/4。
- 下一步：保留 legacy_gated 作为可选“深度复核”路径，另用更大的独立集验证门控漏检率，不改默认原混合检索。

## 2026-12-23 P2.4 · 只追加、指定换出、条件回退及词项保护

[结果、成本、单换容量和复现](../reports/longmemeval-p24.md)。先在本地 main 提交 P2.1–P2.3 快照 `09d861f`。本轮在 `memory-lab` 用 `.venv/Scripts/python.exe`，PYTHONUTF8=1、PYTHONDONTWRITEBYTECODE=1。新增 `experiments.p24`、`memory_lab.retrieval.reselect`、`evaluation.p24`，运行时不读 gold，评分侧另算可行上限。

- 主实验：`-m experiments.p24 data/p24` → `runs/20261223T090345Z-fcbbfe0a`；`-m experiments.p24 data/processed/longmemeval_s.json --index runs/20261223T020218Z-5b58c909 --snapshot runs/20261223T023903Z-695f2b14` → `runs/20261223T090417Z-e42b47d4`。本机 Qwen3.5 4B，每题一次初选标注、一次复核。严格组与弱项回退在主预算均未换出。另有早期 10 题合成预检 20 次调用，不计入正式组。
- 探索组：以上命令分别追加 `--replay <对应主实验目录>` → 合成 `runs/20261223T091351Z-45d3d305`、公开 `runs/20261223T091356Z-13664414`。首次回放因新增字段不匹配被拦，未请求模型；仅兼容原四组配置后重放成功。两次成功回放没有新增生成调用，原四组 160 条轨迹逐条对齐。合成 5/10 → 6/10，公开 21/30 → 22/30，必要消息 36/54 → 37/54。D29 找齐，D28 换出但不增分，未观察到退步；仅本批开发题。
- 次要预算：公开实验追加 `--budgets 256 1024 2048` → `runs/20261223T092020Z-4857d678`。每个正式目录执行 `-m evaluation.p24 <相应输入> <目录>`，真实分词器复算预算，记录 `scores.jsonl`、`metrics.json`、`failures.jsonl`、`audit.json` 和 `capacity.json`。四档共 600 条公开策略记录、50 条合成记录（不重复计算共用的四组）。本轮模型请求正式 200 次（主实验 80；三档 120），另计预检 20 次，无重试。公开主对照额外复核 P95 3.95 秒，未测线上费用或完整回答。
- 工程回归：`-m pytest -q -p no:cacheprovider --tb=short` 272 项通过，另 16 个子测试通过。`-m memory_lab replay --fixtures data/fixtures --top-k 2` → `runs/20261223T092900Z-6b46b453`，2/4；`--top-k 4` → `runs/20261223T092900Z-fad1e41f`，4/4。
- 下一步：固定 12 个送审位，独立比较现有排序与按可行替换成本、来源多样性筛选的候选生成；同时测按需复核能否降低调用。保持 440 道留出题隔离，不依据逐题反馈拟合。

## 2026-12-23 P2.3 · 保留直搜候选、整条优先和多段补证

[结果、复现命令、评分范围和容量诊断](../reports/longmemeval-p23.md)。在 `memory-lab` 下用 `.venv/Scripts/python.exe`，设置 PYTHONUTF8=1、PYTHONDONTWRITEBYTECODE=1。

- `-m experiments.p23 data/processed/longmemeval_s.json --route protected --index runs/20261223T020218Z-5b58c909 --snapshot runs/20261223T023903Z-695f2b14` → `runs/20261223T075202Z-7eba7d7a`。相同参数通过 `experiments.p23.run` 运行 `hybrid` → `runs/20261223T075406Z-ee03d7ab`，`rerank` → `runs/20261223T075526Z-e3ba705d`，`interleave` → `runs/20261223T075700Z-67de76ef`。每题每路共用一次标注，整条、单段补位、多段补位各跑 4 档预算，公开题 1,440 条轨迹。前四只保护进候选，不保证入选。
- `-m evaluation.p23 <公开数据> <各运行目录> --snapshot runs/20261223T023903Z-695f2b14 --review reports/p23-review.json`。512 档保护版从直接精排 18/30 提至 20/30；原混合 21/30。三条历史路径的 360 组整条候选、入选及用量与旧轨迹一致。复核 8 组不同的截短必要消息，真实信息仅 1 组保留。全程没有依据评分结果训练检索器。
- `-m experiments.p23 <数据目录> --route synthetic` 和 `-m evaluation.p23 <数据目录> <对应运行目录>`：`data/p23` → `runs/20261223T075335Z-e1552330`（整条 2/8、多段 7/8、16/17 处），`data/p23-cross` → `runs/20261223T075834Z-65caa991`（0/4 → 4/4，13/13 处），`data/p22` → `runs/20261223T075351Z-0a50e8d6`（6/8 → 8/8，11/11 处）。新增和回归样例分开计，不宣称盲测。共 60 条合成轨迹。7 组 140 次本机 Qwen3.5 4B 标注，无重试，独立重计 1,500 条实际上下文的 Token 与引文均符合预算。
- `-m evaluation.p23_capacity runs/20261223T075406Z-ee03d7ab data/processed/longmemeval_s.json runs/20261223T023903Z-695f2b14 --budget 512`。事后枚举整条追加与重选：保留原选材且最多 4 个来源仍只能容纳 21 题；仅取消条数限制 22 题；只留必需整条最多 27 题。仅容量诊断，不是线上得分。
- `-m pytest -q -p no:cacheprovider --tb=short`：223 项通过，另 16 个子测试通过。`-m memory_lab replay --fixtures data/fixtures --top-k 2` → `runs/20261223T082927Z-23a5f1be`，2/4；改为 `--top-k 4` → `runs/20261223T082927Z-9b7d4e48`，4/4。
- 下一步：在独立材料上验证有条件重选，最多换出一条低价值证据。固定 512 Token、按题比较净增及退步；核查否定、更正与例外。保持留出 440 题隔离。

## 2026-12-23 P2.2 · 多路粗召回、精排和逐字片段

[七组报告、八题合成引语对照和复现命令](../reports/longmemeval-p22.md)。在 `memory-lab` 下使用 `.venv/Scripts/python.exe`，PYTHONUTF8=1、PYTHONDONTWRITEBYTECODE=1。沿用开发题单、向量排名 `runs/20261223T020218Z-5b58c909`、原混合与双路交替的历史整条对照。未用留出题调参。

- BGE 精排下载超时；改用 Jina Reranker v1 Tiny EN Q8_0（校验固定权重），`-m experiments.p22_rank data/processed/longmemeval_s.json runs/20261223T020218Z-5b58c909 data/processed/jina-reranker-v1-tiny-en-Q8_0.gguf` → `runs/20261223T023903Z-695f2b14`，5,301 对、677 批，共享 50 条候选的分数。
- `experiments.p22.run(data,index,snapshot,depth=10/20/50,excerpt=False/True)` 各三组，另做 `depth=10,excerpt=True,reorder=False`。整条依次 `runs/20261223T024234Z-8a664517`、`runs/20261223T024357Z-d4117ed9`、`runs/20261223T024517Z-e99371ab`；片段依次 `runs/20261223T024800Z-ab9f96c1`、`runs/20261223T024905Z-c96e398a`、`runs/20261223T025005Z-e1b25515`；不重排片段 `runs/20261223T024655Z-ff46296b`。
- `-m evaluation.p22_audit <数据> <精排目录> reports/p22-review.json <七组目录>`；重建逐条上下文并与哈希比对，`evaluation.lme_compare.compare_runs`、`evaluation.longmemeval_review.review(...,512)` 使用复核过的有效证据。3,360 条轨迹，Qwen3.5 4B 标注 211 次（含 1 次截断重试）。512 Token 整条分别 19、19、18；片段 14、13、14；不重排片段来源齐全 21、内容齐全 17。原混合 21/30。公开题只标来源，8 个截短必要片段为事后核查，不是官方评分。
- `-m experiments.p22_quotes data/processed/jina-reranker-v1-tiny-en-Q8_0.gguf` → `runs/20261223T064935Z-fd826c62`。8 题共 11 处引语，512 Token 下整条保留 9 处、6 题全对；单片段保留 8 处、5 题全对。独立合成数据和标准分别放在 `data/p22/`，检索不读标准。
- `-m pytest -p no:cacheprovider -q`：173 通过，另 16 个子测试通过。`-m memory_lab replay --fixtures data/fixtures --top-k 2` 结果 2/4（`runs/20261223T065438Z-ef290537`）；改为 `--top-k 4` 结果 4/4（`runs/20261223T065438Z-b32cf20e`）。
- 下一步：优先对照有直搜保留位的精排，另用独立材料验证整条优先、超预算再截取并补充更正和限定范围的策略。保留旧路径，按证据实际内容评分。

## 2026-12-23 P2.1 · BGE 向量召回与五组对照

[对照结果与复现命令](../reports/longmemeval-embedding.md)。在 `memory-lab` 下用 `.venv/Scripts/python.exe`（PYTHONUTF8=1、PYTHONDONTWRITEBYTECODE=1）。保留 12 月 21 日原混合基线 `runs/20261221T093657Z-7b8bd137` 和原 BM25 `runs/20261221T093820Z-1e7d9bc6`。

- `-m experiments.lme_embeddings data/processed/longmemeval_s.json data/processed/bge-small-en-v1.5-f16.gguf` → `runs/20261223T020218Z-5b58c909`。本机 BGE-small-en-v1.5 F16；快照只存排名、指纹与统计，不保存原始向量。校验题单、来源和内容后复用；不需要额外服务。
- 前四组用 `experiments.longmemeval.run(path, optimized=True, recall=route, embeddings=index)`，用 `evaluation.lme_compare.compare_runs` 和 `evaluation.longmemeval_review.review(..., 512)` 分别配对及复盘。`dense` → `runs/20261223T020828Z-45f74f84`；`bm25_dense` → `runs/20261223T020936Z-f8275a01`；`hybrid_dense` → `runs/20261223T021059Z-e4fd2045`；`bm25_dense_layers` → `runs/20261223T021211Z-b7bb89a4`。
- 追加探索：`-m experiments.longmemeval data/processed/longmemeval_s.json --optimized --recall hybrid_interleave --embeddings runs/20261223T020218Z-5b58c909` → `runs/20261223T021738Z-e26e7c06`；`-m evaluation.lme_compare <原混合目录> <新目录>`、`-m evaluation.longmemeval_review <新目录> data/processed/longmemeval_s.json --budget 512`。
- 纯向量前十找回原漏项 4 条、挤出原命中 5 条；交替组找回 2 条、挤出 1 条。按缺口＋兜底 512 档五组依次 17、18、20、15、20 题。150 次本机 Qwen3.5 4B 标注，2,400 条选材轨迹均未超预算。分层对照仅为抽取摘要与主题，不是完整 L1/L2。
- `-m pytest -p no:cacheprovider -q`：117 项通过，另 16 个子测试通过。`-m memory_lab replay --fixtures data/fixtures --top-k 2` 为 2/4（`runs/20261223T022140Z-3a4509fb`），改为 `--top-k 4` 为 4/4（`runs/20261223T022140Z-4548af4a`）。
- 下一步：独立合成样例上对照保留来源与版本的短证据片段和整条消息，固定 512 Token；同时核验引语及上下文完整性。不用留出题调参。

## 2026-12-23 P2.1 · 会话二次检索与逐题得失

[实验结果和复现](../reports/longmemeval-session.md)。在 `memory-lab` 下用 `.venv/Scripts/python.exe`（PYTHONUTF8=1、PYTHONDONTWRITEBYTECODE=1），基线 `runs/20261221T093657Z-7b8bd137`。

- `-m experiments.longmemeval data/processed/longmemeval_s.json --optimized --recall session` → `runs/20261223T013942Z-515c73e9`；改用 `--recall session_guarded` → `runs/20261223T014432Z-d376940d`。两组分别运行 `-m evaluation.lme_compare <基线目录> <实验目录>`、`-m evaluation.longmemeval_review <实验目录> data/processed/longmemeval_s.json --budget 512`。配对检查数据、题单、模型、预算和标注配置，保存 `paired.json` 和 `review.html`。
- 30 道固定开发题，本机 Qwen3.5 4B，两组各 30 次标注、480 条选材轨迹，均未超预算。直接路径前四条不变。固定换入 90 条，找回 1 条必要消息、挤出 3 条；按需换入 41 条，找回 0 条、挤出 1 条。512 Token 补证＋兜底为 21/30、20/30，原方案 21/30。1,024 Token 两组均为 21/30，较基线多找齐 D25，非候选找回。未测最终回答。
- `-m pytest -p no:cacheprovider -q`：94 项通过。`-m memory_lab replay --fixtures data/fixtures --top-k 2` 为 2/4（`runs/20261223T014649Z-ca3b5ad2`），改为 `--top-k 4` 为 4/4（`runs/20261223T014650Z-4ff6ef6e`）。
- 下一步：独立样例验证词项与语义召回的互补性，先查新增必要消息，再比较同预算选材。保留 440 题不调参。

## 2026-12-21 LongMemEval_S · 混合召回、固定排序兜底、原文核对

`--optimized` 启用新方案，默认命令保留历史基线。新增 `gap_safe`，仅固定排序补位受 K 限制。逐题复盘显示兜底原因与新增编号。以下均在 memory-lab 根目录以 `.venv/Scripts/python.exe` 执行，PYTHONUTF8=1。

- `-m experiments.longmemeval data/processed/longmemeval_s.json --optimized` → `runs/20261221T093657Z-7b8bd137`；追加 `--recall bm25` → `runs/20261221T093820Z-1e7d9bc6`。两组分别执行 `-m evaluation.longmemeval_review runs/<运行编号> data/processed/longmemeval_s.json`。同一冻结开发集、本机 Qwen3.5 4B，每组 30 次标注、480 条消息选材轨迹，未超预算。
- 1,024 Token：保持原候选，按缺口 5→16，加兜底 17；混合召回后前十找齐 20→21，按缺口加兜底 20，与新版固定排序持平。剩余 9 题候选不全、1 题选材遗漏。未评生成、未重跑内网模型。
- `-m pytest -p no:cacheprovider -q`：75 通过。`-m memory_lab replay --fixtures data/fixtures --top-k 2` 得 2/4（`runs/20261221T102317Z-5750c0c6`），改为 `--top-k 4` 得 4/4（`runs/20261221T102318Z-ebed6285`）。
- 下一步：用独立样例验证用户偏好、时间推理和跨会话召回，关注信息更新的选材退步，保留 440 题不参与调参。

已完成 [LongMemEval_S 首轮检索开发测试](../reports/longmemeval-dev30.md)。原 P2 为分层检索小样本验证。已跑通 5 个场景，尚未完成 30 题正式对照。见 [逐题结果](../reports/layered.md) 与 [短预算检查](../reports/layered-stress.md)。

## 2026-12-18 LongMemEval_S 复盘报告

用已有轨迹重新生成 [4B](../runs/20261217T074411Z-e8ec6fda/review.html) 和 [35B](../runs/20261217T085355Z-407a72f9/review.html) 的 1024 Token 复盘页。执行 `uv run python -m evaluation.longmemeval_review runs/<运行编号> data/processed/longmemeval_s.json`。会话检索单列，消息选材表增加分组表头、逐题计数、并列最佳和合计，可按题型与遗漏阶段筛选。两份 Markdown 摘要同步更新。未重跑推理，未更改评分。

Edge 无头浏览器检查桌面与 320、360、390 像素窄屏，测试题型跳转、无匹配、重置和证据展开。`uv run pytest -q` 60 项通过。`uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 仍为 2/4，见 runs/20261218T013655Z-dc8ea87a。逐题 HTML 仅保存在本机。下一步仍为开发集的分组与回退验证。

## 2026-12-17 LongMemEval_S · Qwen4-35B-A3B 对照

为 experiments/longmemeval.py 增加 --server/--model/--tokenizer：远端标注走内网 vLLM 的 /v1/completions（Vllm 适配器），预算计数仍用本机 qwen3.5:4b 分词器；新增截断重试（同一提示词，系统消息末尾追加一句空数组提醒，仅截断时触发并记入 manifest.retries）。

`uv run python -m experiments.longmemeval data/processed/longmemeval_s.json --server http://192.168.3.51:22338 --model Qwen4-35B-A3B --tokenizer qwen3.5:4b-q4_K_M` 完成于 runs/20261217T085355Z-407a72f9。31 次标注调用（D20 截断重试 1 次），整轮约 31 秒，提示 42,740 / 输出 1,303 Token。1024 档按消息找齐：固定 16（不变）、去重 12→17、按缺口 5→12。256/512/2048 三档去重 10/16/17，按缺口 9/12/12。重复分组题数 25→3，但空 facts 题数 0→11（其中 D06、D15、D19 固定排序本可找齐）。该服务未执行 structured_outputs 约束，两条路径不完全对等。见 [对照报告](../reports/longmemeval-qwen4.md)。执行 `uv run python -m evaluation.longmemeval_review runs/20261217T085355Z-407a72f9 data/processed/longmemeval_s.json` 生成逐题复盘。未测回答生成，留出 440 题未动。

`uv run pytest -q` 58 项通过。

## 2026-12-17 LongMemEval_S 第一阶段

固定六类各五题，题号见 data/splits/longmemeval_s_dev30.json。首轮预检因两题干扰会话重名停止，见 runs/20261217T074332Z-1d675c7b。改用位置编号区分，未换题。主站连接超时，镜像分段下载校验成功。

`uv run python -m experiments.longmemeval data/processed/longmemeval_s.json` 完成于 runs/20261217T074411Z-e8ec6fda。60 条会话排名、360 条选材轨迹。会话前五找齐题数为原关键词 20、BM25 25。按消息独立评分，1024 档固定 16、去重 12、缺口 5。25 题模型返回重复集合。未测最终回答。执行 `uv run python -m evaluation.longmemeval_review runs/20261217T074411Z-e8ec6fda data/processed/longmemeval_s.json` 生成 review.html。下一步先在开发集验证自动分组和回退。

`uv run pytest -q` 58 项通过，`uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 仍为 2/4，见 runs/20261217T074643Z-a81b08fe。

## 2026-12-17 本机 GPU 与 Qwen3.5 部署

[五题完整对照、各次运行目录和命令](../reports/local-gpu.md)。已用 Ollama 安装 qwen3.5:4b-q4_K_M 和 qwen3.5:9b-q4_K_M。项目仅为推理子进程加载 CUDA，优先使用 cuda_v12，记录 GPU 进程验证和整卡显存快照。增加 --local-model 以保留原分词器。原模型仍为默认。

初次设备探测偶发空输出，runs/20261217T031011Z-9338d6f8 未确认 GPU，未纳入横比。改用驱动与进程检查。最终用 experiments.layered.freeze 依次标注三组，再按常规和 stress 调用 compare 与 audit。270 条轨迹，256 Token 按缺口策略 Qwen3 4B GPU、Qwen3.5 4B、9B 分别为 14、18、17 项，共 20 项。上次内网结果仅作参考。下一步用独立题验证数字和地点误标以及短预算引语截取。

`uv run pytest -q` 52 项通过。`uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 找到 2/4，见 runs/20261217T065311Z-a8775866。

## 2026-12-17 内网模型对照

[逐题结果及命令](../reports/model-comparison.md)。指定服务当前仅列出 Qwen4-35B-A3B。新增显式 --server 与 --model，默认仍本机运行。五次合成标注均成功，见 runs/20261217T024352Z-e80ec453。保留本机分词器，常规与短预算分别见 runs/20261217T024404Z-d2ecb0bc、runs/20261217T024418Z-9c499c16。90 条选择轨迹通过日志一致性检查。按缺口策略 256 及以上从 15/20 提升至 20/20，64 和 128 分别为 12/20、15/20。仍需验证未见数据、短预算引语片段和同组误删。未测回答生成。

`uv run pytest -q` 49 项通过。`uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 找到 2/4，见 runs/20261217T024507Z-2f48a06e。

## 2026-12-17 五个场景错误归因

[逐场景归因报告](../reports/error-analysis.md) 核查上次分层实验 90 条轨迹。常规预算按缺口策略五题各漏一项，搬家原话漏标，其他四题均把无答案的摘要当作有答案。骑行和寄养另有同组误删。短预算下原话整条成本为 74～82 Token。标签错误可确认，内部原因待测。

使用 `uv run python -m evaluation.evidence_fit runs/20261217T022259Z-9f7d25e1` 对已评分材料事后核算，结果见 `runs/20261217T023519Z-02f85cf0`。五题各找到一组完整材料，实际用量分别为 143、161、136、155、162 Token。只调用本机分词器，未新增推理，未修改检索策略。该脚本依赖已采集合成正文的本地诊断文件。下一步用独立材料验证字段依据与编号顺序敏感性。

`uv run pytest -q` 47 项通过。`uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 找到 2/4 项，见 `runs/20261217T023643Z-3d18ea3f`。

## 2026-12-17 全链路可观测性

新增 [日志设计、字段和复现步骤](observability.md)。本地验收先看 [常规预算](../runs/20261217T022259Z-9f7d25e1/audit.html) 和 [短预算](../runs/20261217T022311Z-18a4b7d8/audit.html)。这些文件只在本机 runs 下。P0、个人回放、P2 开发和分层实验新增 events.jsonl，分层实验支持从两阶段日志生成 audit.json 和离线页面。

- `uv run python -m experiments.layered --capture-synthetic` 得到 `runs/20261217T021532Z-899d9520`。本机 Qwen3 4B 完成 5 次标注，未调用公司服务器或付费 API。此标注先于最后补充的校验事件和分词汇总，保留原始日志。
- `uv run python -m experiments.compare_layers runs/20261217T021532Z-899d9520 --capture-synthetic --local-only` 以及追加 `--stress` 的对照，最后用同一 compare 函数复跑，分别得到以上两目录。按 `uv run python -m experiments.audit runs/<对照编号>` 离线核查。60 + 30 条轨迹与 12 月 16 日逐条比较，排除运行编号与耗时后全部相同。未发现授权、版本、编号还原、上下文重建或预算检查异常。分词调用含启动检查分别为 785、537 次。
- 搬家题 256 Token 按缺口选材用了 101 Token。L0-e5 在模型请求中是 3，模型只标“拿钥匙的人”，规则未改。前两轮其他层优先，第三轮起预测无新增信息，漏掉电梯原话。64 Token 时该材料单独就要 81 Token，不能把短预算遗漏只归因于标注。
- `uv run pytest -q` 47 项通过，含故障注入和两种采集模式。最小回放 `uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 仍为 2/4，见 `runs/20261217T022150Z-e6d194ae`。个人回放 `uv run python -c "from experiments.personal import run; from pathlib import Path; run(reports=Path('runs/personal-audit'))"` 通过 60/60，见 `runs/20261217T022151Z-ce9ef92e`。
- 尚未验证回答生成、外部工具执行或真实提醒。同步写盘影响耗时。下一步在独立开发材料上分别验证短编号顺序敏感性、原话识别与短预算截取，避免使用此次评分结果调同一批题。

## 2026-12-16 P2 分层检索试跑

五个独立合成事项涉及搬家、生日、骑行、寄样书与宠物寄养。使用预设事项归属、状态和问题字段，按输入顺序写入 SQLite。提议、旧版、撤权或其他用户的材料不得作为当前证据。L2 使用首句，L1 从已确认版本提取引号前文本，L0 使用整条原文。模型判断每段支持哪些字段以及重复组。评分器核对证据来源及必需文本，原话另要求 L0 逐字命中。

1. `uv run python -m experiments.layered` 首次在 `runs/20261216T074725Z-f389a140/` 输出截断，计 1 次失败调用。缩短记录编号、调整输出上限后，在 `runs/20261216T074833Z-986db70f/` 完成 5 次本地 Qwen3 4B 标注，单题耗时 15.45–23.45 秒。保存可复用快照 reports/layered-input，未使用公司服务器。
2. `uv run python -m experiments.compare_layers runs/20261216T074833Z-986db70f` 生成 `runs/20261216T075019Z-6e320fb4/`。四档预算共 60 条轨迹，三个策略各档均分别找到 10/20、11/20、15/20 项。最大实际使用 193 Token，未拉开四档预算。搬家场景中模型没有识别电梯原话，按缺口选择漏掉了原文。
3. 同一命令追加 `--stress`，生成 `runs/20261216T075232Z-ffd78305/`。64 Token 下分别找到 6、6、9 项，128 Token 下为 8、11、11 项。两档均未选中正确原话。逐题核对 90 条轨迹的候选顺序一致、预算未超过上限。全部使用本地真实分词。
4. `uv run pytest -q` 通过 38 项、0 失败。`uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 回归 2/4，见 `runs/20261216T075250Z-7181fd20/`。

结论边界：场景数为 5。所有层已预读，选择耗时 P95 含分词，未测端到端按需访问和生成准确率。去重可能没识别同源不同长度片段。下一步在独立开发集验证原话锚点截取、同源去重与字段判断，核对长材料能否对 256–2048 Token 形成压力，再冻结正式 30 题。

## 2026-12-16 P2 准备

已推送 P1.5 两笔提交 cde750e、47ee8b6，并核对远端 main。保留十二月新题首次成绩 20/24。新增独立开发样例、三种证据选择策略、本地 Qwen3 4B 字段判断和分词适配器、预算及权限测试。

执行 `uv run python -m experiments.p2`。首次 20261216T023133Z-2c17dad3 调用一次达到 768 Token 截止，JSON 解析失败。换用限定格式后 20261216T023326Z-0161d8b4 跑通。该轮 K=3，模型未合并相同原文。新增逐字去重，将开发 K 设为 4 后重跑，未改动题目和答案。前两轮只用于调试。

最终运行 `runs/20261216T024027Z-bad6a6d6/`。执行 `uv run python -m evaluation.p2_report runs/20261216T024027Z-bad6a6d6`。两题各调用一次本机模型，共 442 输入、182 输出 Token。模型判断结果在各配置间共享，固定策略不使用字段判断来排序。36 条轨迹的候选一致、无超预算，越权记录未进入候选。运行 `uv run pytest -q` 得 34 通过，0 失败。P0 最小回放 `uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 得 2/4，见 `runs/20261216T024225Z-169605d9/`。

访校场景仅去重也能找全四项。导出场景的两句同义表述被分到不同组，语义去重仍需独立校验。两题只有 L0 原文，256 及以上预算未造成压力。耗时包含分词缓存差异，不报告公平延迟。下一步准备长材料和独立事件，核查 L1 当前版、L2 引用和 L0 原话，冻结候选与去重对照后再开展 30 题 × 3 策略 × 4 预算。分别测量原话引用、端到端开销与 P95。

## 2026-12-16 P1.5 新事件验证

使用原 personal-rules-v2 规则及原评分器。运行前用 configs/december-policy.json、configs/december-data.json 记录记忆模块、评分器和输入的 SHA-256。与十一月的主题名称无交集。十二月有 11 个新主题、24 条合成记录、24 次提问，仍是同一虚拟用户，样本由开发者编写，未做外部盲测。未调用模型。

执行 `uv run python -m experiments.december` 首次运行目录为 `runs/20261216T021549Z-69aa9c57/`。增加报告诊断后复跑到 `runs/20261216T021613Z-4dd07a40/`，两次指标、写入日志、失败清单逐字节相同。通过 20/24。原 60 道回归题单列。见 [十二月问答](../reports/december/personal.md)。

| 题目 | 行为 | 归因 |
|---|---|---|
| Q4 场地布置 | 五点已获同意，仍报四点 | D4 仅归档，未确认变更 |
| Q7 修车 | 换好后仍留在待办 | D6 仅归档，未识别完成 |
| Q17 配钥匙 | 未找到门禁卡要求 | D15 仅归档，漏记待办 |
| Q24 钢琴调音 | 反问用户指哪件事 | D24 已生效，调琴师未匹配主题 |

`uv run pytest -q` 通过 28 项，失败 0 项。`uv run python -m memory_lab replay --fixtures data/fixtures --top-k 2` 为 2/4，目录 `runs/20261216T021617Z-8157e828/`。下一步人工核查失败，另建开发事件验证写入与提问匹配。保留此次快照，禁止用这些题训练或宣称泛化。P2 需单独核对授权候选池，避免将写入遗漏计作证据选择错误。

## 2026-12-16 验收页简化

入口统一到 [P1.5 单题回放](../reports/p15/personal.html)。同一事项连续查看，失败题优先，引用和版本默认收起。实验台服务在 /lab 保留原有操作，静态文件仅供回放。原始 P1 报告及评分规则未改动。

执行 `uv run pytest -q` 通过 26 项，0 失败。`uv run python -m experiments.personal` 在 `runs/20261216T020828Z-f4431c01/` 生成已知回归集结果 60/60。用 Edge 验证 1180×820 与 390×844，检查翻题、引用、筛选、每日记录与自由实验入口。下一步由用户核对单题展示。

## 2026-12-14 调研：外部记忆系统与相关论文

新增 docs/research.md，汇总两轮联网调研：16 个市面记忆系统/产品，以及分层记忆、决策模型、自进化三类论文与仓库。每条附来源链接，末尾给出与 v2.9 三项创新的对照表和可借用要点。仅文档改动，未改代码，未运行回放。搜索来源含各项目 README、官方帮助页与 arXiv API；Claude memory tool、Vertex Memory Bank 等页面未能取到正文，未写入细节。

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
| P2 分层补证 | 准备中 | 两题开发检查，共 36 条轨迹 |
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
