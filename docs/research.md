# 相关记忆系统调研

2026-12-14 · 为 v2.9 三项创新寻找参考。来源为各项目 README、官方文档与 arXiv 摘要，未逐篇复现实验。

## 一、记忆层与记忆服务

| 系统 | 记忆怎么存 | 接入方式 | 备注 |
|---|---|---|---|
| [Mem0](https://github.com/mem0ai/mem0) | user/session/agent 多级；新算法为单次 ADD-only 抽取、实体链接、语义+BM25+实体三路融合、时间推理 | SDK、自托管服务、云、编码助手 skills | 官方托管版报 LoCoMo 92.5 / LongMemEval 94.4，开源 SDK 不一定相同 |
| [Zep / Graphiti](https://github.com/getzep/graphiti) | 时序知识图谱：实体、带有效期的事实边、Episodes 出处 | Graphiti 为开源框架，Zep 为企业服务 | 事实带 validity window，可查“以前是什么” |
| [Cognee](https://github.com/topoteretes/cognee) | 知识图谱 + 会话缓存；API 为 remember/recall/forget/improve | Python SDK、MCP、Claude Code/Codex/OpenClaw 插件 | 有后台从会话蒸馏经验的闭环 |
| [Supermemory](https://github.com/supermemoryai/supermemory) | 事实抽取、用户画像、矛盾处理、过期遗忘、混合检索 | API、MCP、多宿主插件、可本地运行 | 自称在 LongMemEval/LoCoMo/ConvoMem 居前 |
| [MemOS](https://github.com/MemTensor/MemOS) | 统一 add/retrieve/edit/delete；多模态；多知识库隔离；异步写入 | 云、自托管、本地插件；已支持 DeepSeek Harness (dsh)、Hermes、OpenClaw | 本地插件为 SQLite + FTS5 + 向量，含 Memory Viewer；插件在任务前召回、成功后捕获 |
| [Memobase](https://github.com/memodb-io/memobase) | 用户画像 + 事件时间线，按用户 buffer 批量处理 | SDK / API | 强调在线延迟 <100ms，走画像而非搜索 |
| [Letta（原 MemGPT）](https://github.com/letta-ai/letta) | 有状态 agent：memory blocks，agent 自行改写上下文 | TUI、App Server、聊天通道、SDK | 由 agent 自己管理记忆 |
| [LangMem](https://github.com/langchain-ai/langmem) | 可配任意存储；热路径工具（manage/search）+ 后台 memory manager | LangChain / LangGraph | 两种范式都有现成接口 |
| [MemU](https://github.com/NevaMind-AI/memU) | 个人记忆存为 Markdown Wiki，可从历史蒸馏 skill；核心逻辑约 500 行 | 宿主适配器：Codex、Claude Code、Cursor、OpenClaw、Hermes、WorkBuddy、pi | 两条缝：record（挖 `~/.pi/agent/sessions/*.jsonl` 会话日志）+ inject（往 `~/.pi/agent/AGENTS.md` 写常驻召回指令） |
| [Basic Memory](https://github.com/basicmachines-co/basic-memory) | 本地 Markdown + wikilink 知识图谱 + 语义搜索 | MCP 原生 | 人与 AI 写同一批文件 |
| [A-MEM](https://github.com/agiresearch/A-mem) | Zettelkasten 式笔记：结构化属性、标签、自动建链、演化 | 研究代码，ChromaDB | 论文原型 |
| [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) | 类脑关联 + 图，多跳检索 | 研究框架（ICML 2025） | 侧重上下文整合 |

产品与云托管：

| 系统 | 做法 |
|---|---|
| [ChatGPT Memory](https://help.openai.com/en/articles/8590148-memory-faq) | 已保存记忆 + improved memory（从历史对话更新）；可限制项目内引用；临时对话不读不写 |
| [Claude memory tool](https://www.anthropic.com/news/context-management) | API 工具：模型自己 view/create/edit `/memories` 目录，存储由调用方实现（2025-09-29） |
| Claude Code | `CLAUDE.md` 指令文件，项目级与用户级 |
| [AWS AgentCore Memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory.html) | 托管：短期记忆（单会话）+ 长期记忆（自动抽取偏好、事实、会话摘要） |

### 横向归纳

1. **写入**：普遍由 LLM 抽取事实并合并（ADD/UPDATE/DELETE）。Mem0 新版改为 ADD-only；Zep 用 episodes 保留出处；Memobase 走画像批量更新。
2. **存储**：向量库、知识图谱（Graphiti、Cognee、A-MEM、HippoRAG）、人类可读文件（Basic Memory、MemU、CLAUDE.md）三条路线。
3. **检索**：混合检索（语义 + 关键词 + 实体/图）加时间推理成为标配。
4. **接入**：SDK/库；MCP server；宿主适配器或插件（注入指令 + 挖会话日志 → 定时抽取 → 写回）；独立服务/App。
5. **Pi 的能力**：支持 MCP（stdio / streamable HTTP）与 TypeScript 扩展（订阅生命周期事件、注册工具、拦截工具调用、注入上下文、跨重启保存状态）。

## 二、分层记忆

| 工作 | 做法 | 可参考之处 |
|---|---|---|
| [MemGPT](https://arxiv.org/abs/2310.08560) | 仿操作系统的虚拟上下文：主上下文 + 外部存储，模型通过 function call 自主换页、改写 | 模型主动管理记忆的接口 |
| [MemoryOS](https://arxiv.org/abs/2506.06326) | 短/中/长三层存储，热度（heat）驱动晋升与淘汰，独立 persona；模块化，带 MCP | 热度晋升对应热门事项升 L2、冷门回落 L0；存储/更新/检索可插拔 |
| [LightMem](https://arxiv.org/abs/2510.18866) | 轻量高效：离线整合 + 主题分组；同仓库 StructMem 做事件级绑定与跨事件连接 | 写入轻、后台整合的两段式；事件绑定对应事项版本链 |
| [MemOS 论文](https://arxiv.org/abs/2507.03724) | MemCube 统一表示、MemScheduler 异步写入；本地插件分 L1 traces / L2 policies / L3 world models + skill | 唯一把记忆策略当记忆层版本化的（L2 policies） |
| [A-MEM](https://arxiv.org/abs/2502.12110) | 新记忆生成结构化笔记、标签、自动建链，并可演化旧笔记 | 笔记组织方式；但没有版本审计 |
| [Generative Agents](https://arxiv.org/abs/2304.03442) | memory stream + recency/importance/relevance 打分，定期反思抽象高层记忆 | 打分加入重要度；反思是经验提炼的雏形 |
| [MemoryBank](https://arxiv.org/abs/2305.10250) | 遗忘曲线做强度衰减 | 给衰减排序提供依据 |

## 三、决策模型

| 工作 | 做法 | 可参考之处 |
|---|---|---|
| [Memory-R1](https://arxiv.org/abs/2508.19828) | RL 训 memory manager，显式输出 ADD/UPDATE/DELETE/NOOP；另有 answer agent | 动作空间可直接语义化映射为 confirmed/proposed/rejected/completed/cancelled |
| [Mem-α](https://arxiv.org/abs/2509.25911) | RL 学习记什么、怎么组织、何时更新 | 写入是可学决策的理论支撑 |
| [Adaptive-RAG](https://arxiv.org/abs/2403.14403) | 小分类器判断问题复杂度，决定不检索/单步/多步 | 轻量分类器 + 置信度阈值 + 低置信回退的范式 |
| [Self-RAG](https://arxiv.org/abs/2310.11511) | reflection token 决定是否检索与批判 | 反思信号的用法 |
| [RouteLLM](https://arxiv.org/abs/2406.18665) | 路由器在强弱模型间选择 | 成本口径：每百次决策落大模型的次数 |
| [FrugalGPT](https://arxiv.org/abs/2305.05176) | 模型级联降本 | 同上 |
| Mem0 新算法 | 单次调用 ADD-only 抽取 | 少调用是共识，但放弃更新不是我们的方向 |
| Memobase | 每用户 buffer 攒批处理 | 后台写入可攒批 |

## 四、自进化

| 工作 | 进化什么、怎么进化 | 可参考之处 |
|---|---|---|
| [Reflexion](https://arxiv.org/abs/2303.11366) | 失败后写 verbal reflection 存 episodic buffer，下一轮注入 | 经验的最小形态，可作基线 |
| [ExpeL](https://arxiv.org/abs/2308.10144) | 从多条成败轨迹提炼跨任务 insight，后续检索复用 | kind=experience 的提炼提示与筛选口径 |
| [AWM](https://arxiv.org/abs/2409.07429) | 从轨迹归纳可复用 workflow | 经验的结构化 schema |
| [Voyager](https://arxiv.org/abs/2305.16291) | 可执行技能库，自验证后才入库 | 验证后入库的门控 |
| [ReasoningBank](https://arxiv.org/abs/2509.25140) | 从自判成败的轨迹蒸馏推理策略，测试时召回 | 自判 + 蒸馏两条链 |
| [ACE](https://arxiv.org/abs/2510.04618) | 把上下文当可演化 playbook，用 delta 增量更新对抗 context collapse | 策略改进按条目增删改，不整篇重写 |
| [Sleep-time Compute](https://arxiv.org/abs/2504.13171) | 离线预计算上下文，降低查询时开销 | 后台进化放在空闲期 |
| [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) | agent 改自身代码，归档后按基准择优 | 最激进的形态，仅作对照 |
| [自进化 Agent 综述](https://arxiv.org/abs/2507.21046) | 按 what / when / how / where 分类 | 论文 taxonomy 可引用 |

## 五、对照 v2.9 三项创新

| 创新 | 已有工作 | 尚未见到的部分 |
|---|---|---|
| 创新三：按缺口选层（第 4 章） | 分层、热度、离线整合、图记忆、带 provenance 的检索 | 按任务缺失的证据字段决定下钻到 L1 还是 L0；带 Token 预算且引用可核验 |
| 创新二：轻量决策分流（第 3 章） | RL 训 memory manager；router 选模型 | 记忆动作路由用小分类器 + 低置信回退到 LLM，没有直接对标 |
| 创新一：双向自进化（第 2 章） | 经验侧：Reflexion、ExpeL、AWM、Voyager、ReasoningBank、ACE；策略侧仅 MemOS L2 policies 沾边 | 记忆策略的版本发布、独立验证、回归与回滚，以及四组对照和盲测 |

### 可直接借用的实现要点

- 动作空间参考 Memory-R1 的 ADD/UPDATE/DELETE/NOOP，语义化扩展为 confirmed/proposed/rejected/completed/cancelled；现有 data/personal 的 gold 可作弱监督。
- 路由参考 Adaptive-RAG：小分类器出置信度，按阈值回退大模型；成本口径参考 RouteLLM。
- 策略更新参考 ACE 的 delta 条目化（可加、可删、可回滚）；入库前验证参考 Voyager；经验 schema 参考 ReasoningBank 与 AWM。

### 评测提醒

上述系统多报 LoCoMo / LongMemEval，测的是问答召回，测不出本项目关心的版本审计、撤权与待确认提议。报告时分成“问答召回”和“结构正确性”两套，不要直接比分数。
