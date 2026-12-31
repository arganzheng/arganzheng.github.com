---
layout: post
series: product-and-experience
title: "产品与体验（02）：形态——copilot、agent 与自动化，后台 agent 为什么成了主流"
subtitle: "Product Forms: Copilot, Agent, Automation — and Why Background Agents Took Over"
tags: [AI, LLM, AI-Application, Product, Agent, Copilot]
catalog: true
date: 2026-12-02
---

同一个能力可以做成不同的形态：一个代码模型可以是 Tab 补全（人写、AI 提示下一行）、对话框（人问、AI 答、人复制粘贴）、编辑器内的 agent（AI 改多个文件、人看 diff 接受）、后台 agent（人提任务、走开、回来审 PR）。2021 年只有第一种，2026 年四种并存，且 coding 领域的重心已经移到最后一种。形态决定了**人在哪一步看结果**——这是"组件会出错"（《模型作为组件》的[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)）前提下最重要的产品决策。

本篇要回答的核心问题是：

> **copilot、同步 agent、后台 agent、自动化四种形态各是什么，与六级人机分工怎么对应？[^q0] 形态怎么演进的，后台 agent 为什么成了主流？[^q1] 按任务怎么选形态，多形态怎么并存？[^q2]**

## 一、总览

本篇沿形态的梯子展开：第二章把四种形态逐个对应到六级人机分工，第三章是这道梯子五年里怎么一级级爬上来的，第四章讲最新一级后台 agent 为什么成了主流；第五、六章转到落地，先给一个任务选形态，再看一个产品里几种形态怎么并存、怎么切换。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：四种形态对应六级人机分工，梯子一级级爬上来，最新一级后台 agent 成了主流，再按任务选形态、在一个产品里并存与切换
flowchart TB
    C2["<b>四种形态与六级人机分工（第二章）</b><br/>• copilot 1–2 级、同步 agent 3–4 级<br/>• 后台 agent 5 级、自动化 6 级<br/>• 每级的设计要点与边界"]
    C3["<b>演进：2021–2026（第三章）</b><br/>• 补全 → 对话 → 编辑器内 agent → 后台 agent<br/>• 每一步是模型能力 + 一个 harness 机制"]
    C4["<b>后台 agent 为什么成了主流（第四章）</b><br/>• 异步交付把等待变成并行<br/>• PR 是天然的审阅落点<br/>• 模型与 harness 能独立跑、成本可接受"]
    subgraph LAND["落地（第五、六章）"]
        direction TB
        C5["<b>按任务选形态（第五章）</b><br/>• 验证、撤销、落点、可等<br/>• 不可逆动作止于提案"]
        C6["<b>多形态并存（第六章）</b><br/>• 同一产品四种形态<br/>• 切换点与渐进的自主性"]
        C5 -->|"一个产品里有很多种任务"| C6
    end
    C2 -->|"四级是一级级爬上来的"| C3
    C3 -->|"最新一级"| C4
    C4 -->|"不是所有任务都该去后台"| C5
    classDef form fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef land fill:#eefaf0,stroke:#4d9a5c,color:#222
    class C2,C3,C4 form
    class C5,C6 land
```

**说明**：

- **四种形态与六级人机分工**：copilot、同步 agent、后台 agent、自动化分别落在六级的 1–2、3–4、5、6 级，每级把一类验证从人交给系统（[第二章](#二四种形态与六级人机分工)）。
- **演进：2021–2026**：形态一级级往上走，每一步的推动力是模型能力加一个 harness 机制（[第三章](#三演进20212026)）。
- **后台 agent 为什么成了主流**：异步交付、PR 落点、模型与 harness 的成熟、成本，四个原因合在一起；有审阅落点的非 coding 任务也在往后台走（[第四章](#四后台-agent-为什么成了主流)）。
- **按任务选形态**：按任务能被什么验证、错了能不能撤、有没有审阅落点、用户能不能等，给每个任务选一级（[第五章](#五按任务选形态)）。
- **多形态并存**：一个产品同时有几种形态，设计的核心是切换点和按用户逐级放开（[第六章](#六多形态并存)）。

### 1. 形态的梯子

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：形态的梯子：copilot → 同步 agent → 后台 agent → 自动化，每级把一类验证交给系统
flowchart TB
    A["<b>copilot</b>：人在做，AI 在旁边建议（Tab 补全、对话框）——人每一步都看"] --> B["<b>同步 agent</b>：AI 多步执行，人在关键步审批（编辑器内改多个文件、看 diff）"]
    B --> C["<b>后台 agent</b>：人提任务、走开、回来审 PR——人只看结果（on the loop）"]
    C --> D["<b>自动化</b>：无人在环，只在可验证 + 可回滚的动作上，异常自动降级回环内"]
    A -. "往上每一级把一类验证从人交给系统；能到哪一级由任务的可验证 / 可撤销决定，不由模型多强决定" .-> D

```

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、四种形态与六级人机分工](#二四种形态与六级人机分工) | 形态与六级的对应表；copilot、同步 agent、后台 agent、自动化各自的设计要点 |
| [三、演进：2021–2026](#三演进20212026) | 2021–2026 的演进 |
| [四、后台 agent 为什么成了主流](#四后台-agent-为什么成了主流) | 异步交付、PR 落点、模型与 harness、成本、coding 之外的后台任务 |
| [五、按任务选形态](#五按任务选形态) | 决策表与决策树 |
| [六、多形态并存](#六多形态并存) | 同一产品四种形态、切换点、渐进的自主性 |
| [七、本文小结](#七本文小结) | 全篇要点、落地顺序 |
| [八、自测](#八自测) | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、四种形态与六级人机分工

| 形态 | 谁主导 | 人在哪 | 人看什么 | 错误的代价 | 《工具、Agent 与 harness》的六级 |
|---|---|---|---|---|---|
| **copilot** | 人主导、AI 建议 | 每一步 | 每条建议（接受 / 修改 / 拒绝） | 一条建议 | 1–2 级 |
| **agent（同步）** | AI 执行多步、人监督 | 关键步（审批）+ 结果 | diff、步骤流、审批请求 | 一次任务 | 3–4 级 |
| **agent（后台）** | AI 独立跑完、人审阅交付物 | 结果 | PR / 草稿 / 提案 | 一次任务（可拒绝） | 5 级 |
| **自动化** | AI 执行并生效、人看面板 | 环外，有退路 | 指标、抽检、告警 | 一批任务 | 6 级 |

Table: 四种形态与六级人机分工的对应

往上每一级把一类验证从人交给系统（《工具、Agent 与 harness》的[《memory 与 human-in-the-loop》](/agent-memory-and-human-in-the-loop.html)的判据）；能到哪一级取决于任务的可验证性与可撤销性（[《场景选择》](/choosing-ai-scenarios-the-jagged-frontier-and-the-demo-to-product-gap.html)的两个维度），不取决于模型多强。

### 1. copilot

人在做事，AI 在旁边给建议：补全、内联改写、对话里的答案让人复制、草稿让人编辑。设计要点：**建议要便宜地拒绝**（不接受就消失，不打断）、**建议的粒度匹配任务**（一行 / 一段 / 一个函数——太大难核对、太小没价值）、**不抢焦点**（用户在写代码，AI 不该弹窗）、**接受后可撤销**。它的边界：每条建议都要人看，所以省的是"想与打字"的时间，不是"看"的时间；任务多步时人要自己串起来。采纳率三成、多数被再编辑（[《人机分工与信任校准》](/human-ai-division-of-labor-and-trust-calibration.html)），是 copilot 的正常状态。

### 2. agent（同步）

AI 接一个任务、执行多步（读、改、跑、修）、人在关键步审批、结束看结果。设计要点：**步骤流可见**（用户看到它在做什么——[《不确定性的呈现与非对话形态》](/presenting-uncertainty-and-beyond-the-chat-box.html)）、**审批有理由与影响范围**（《工具、Agent 与 harness》的[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)）、**结果以 diff 呈现**（人能部分接受）、**能中断与纠正**（《工具、Agent 与 harness》的[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)的中断在步骤边界）、**任务边界清楚**（agent 知道做到哪算完）。它的边界：人要在场等（同步），所以任务要在几分钟内；步数多了审批疲劳（《工具、Agent 与 harness》的[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)的策略化授权）。

### 3. agent（后台）

人提任务、走开、AI 独立跑完、交付一个可审阅的中间物（PR、草稿、报告、提案）、人回来审阅、接受 / 修改 / 拒绝。设计要点：**交付物是天然的审阅落点**（PR 有 diff、评论、CI；草稿有编辑器；提案有审批流）、**任务描述要够（agent 不能中途问太多人——问了人不在）**、**进度与完成通知**、**多任务并行的面板**（用户同时开几个）、**失败要清楚交付**（部分结果 + 阻塞原因——《工具、Agent 与 harness》的[《可靠性、评测与运营 agent》](/agent-reliability-evaluation-and-operations.html)）、**成本可见**（一个任务花了多少）。它的边界：任务要能独立完成或能在缺信息时合理假设并说明；交付物要能被审阅（一个 5,000 行的 PR 没人审）。

### 4. 自动化

AI 执行并直接生效，人看面板、抽检、处理告警。设计要点：**只在可自动验证 + 可回滚的任务上**（《工具、Agent 与 harness》的[《memory 与 human-in-the-loop》](/agent-memory-and-human-in-the-loop.html)第六级的前提）、**面板与告警**（《工具、Agent 与 harness》的[《可靠性、评测与运营 agent》](/agent-reliability-evaluation-and-operations.html)、《生产化与运营》的[《发布工程》](/release-engineering-for-ai-features-switches-pinning-runbooks-and-slos.html)的 SLO）、**自动降级回环内**的退路、**审计链**（《生产化与运营》的[《治理与合规》](/governance-and-compliance-audit-retention-ai-act-and-labeling.html)）。它的边界：不可逆、不能自动验证的任务永远不到这一级——"直接发给客户的报告"不是自动化的候选（《工具、Agent 与 harness》的[《memory 与 human-in-the-loop》](/agent-memory-and-human-in-the-loop.html)自测 3）。

> [!NOTE] 后端经验参照：自动化之于持续部署
> 「可自动验证 + 可回滚 + 异常自动降级」就是持续部署的三件套：CI 全绿自动合并、出问题自动回滚、指标异常停止发布。对不上的地方：CD 的门禁是确定的测试，一次全绿就可信；AI 自动化的「验证」多是抽检与在线指标，要按任务类型攒够稳定的数据才能升到这一级，且模型或数据一变就要重新证明。

```mermaid
%% 图：同一个「修一个 bug」任务在四种形态下人在哪、看什么——copilot：人写每一行，AI 逐行建议，人接受 / 修改 / 拒绝；同步 agent：AI 读改跑修几十步，人在关键步审批、结束看 diff；后台 agent：人提任务走开，AI 交付一个 PR，人回来审 diff、CI、评论；自动化：AI 直接合并，人看面板与告警，异常自动降级
flowchart TB
    subgraph C1["copilot"]
        direction LR
        A1["人：写代码"] --> A2["AI：建议下一行"] --> A3["人：Tab 接受 / 改 / 忽略（每一条）"]
    end
    subgraph C2["同步 agent"]
        direction LR
        B1["人：「修这个 bug」，在场"] --> B2["AI：读 → 改 → 跑测试 → 修（几十步，步骤流可见）"] --> B3["人：关键步审批 · 结束看 diff · 可中断"]
    end
    subgraph C3["后台 agent"]
        direction LR
        D1["人：提任务，走开"] --> D2["AI：独立跑完，开一个 PR"] --> D3["人：回来审 diff · CI · 评论 → 合并 / 改 / 拒绝"]
    end
    subgraph C4["自动化"]
        direction LR
        E1["触发：issue 打了 auto 标签"] --> E2["AI：修 → 测试全绿 → 直接合并"] --> E3["人：看面板 · 抽检 · 告警 → 异常自动降回 3 级"]
    end
    C1 ~~~ C2 ~~~ C3 ~~~ C4
    classDef h fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef ai fill:#fff7e0,stroke:#c98a00,color:#222
    classDef r fill:#eefaf0,stroke:#4d9a5c,color:#222
    class A1,B1,D1,E1 h
    class A2,B2,D2,E2 ai
    class A3,B3,D3,E3 r
```

## 三、演进：2021–2026

| 阶段 | 形态 | 代表 | 让它成立的东西 |
|---|---|---|---|
| 2021–2023 | 补全（copilot） | GitHub Copilot | 代码模型能续写；建议可便宜拒绝 |
| 2023–2024 | 对话（copilot） | ChatGPT 形态进各种产品 | 指令遵循的模型；对话框是最低成本的集成 |
| 2024–2025 | 编辑器内 agent（同步） | Cursor Composer、Claude Code、Codex CLI、Windsurf | 工具调用协议成熟（《模型作为组件》的[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)）、模型能跑几十步、diff 审阅 |
| 2025–2026 | **后台 agent** | Codex cloud、Claude Code on the web、Cursor 后台 agent、Devin、Agents API 的"跑几天的 agent" | 运行时（《工具、Agent 与 harness》的[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)：持久化、挂起、沙箱）、上下文管理（《Prompt 与上下文工程》的[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)）、PR 作为交付物、成本可接受 |

Table: 产品形态的演进：2021–2026

每一步的推动力是**模型能力 + 一个 harness 机制**：

- 补全需要续写；
- 对话需要指令遵循；
- 同步 agent 需要工具调用与 diff；
- 后台 agent 需要运行时与上下文管理。

形态的演进是《模型作为组件》到《工具、Agent 与 harness》四个系列所讲能力在产品侧的投影。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：2021–2026 形态的演进，每一步 = 模型能力 + 一个 harness 机制——补全需要代码模型能续写 + 建议可便宜拒绝；对话需要指令遵循 + 对话框这个最低成本集成；编辑器内同步 agent 需要工具调用协议成熟 + 能跑几十步 + diff 审阅；后台 agent 需要运行时（持久化 · 挂起 · 沙箱）+ 上下文管理 + PR 作为交付物 + 成本可接受
flowchart LR
    S1["<b>2021–2023</b><br/>补全（copilot）<br/>• GitHub Copilot"] --> S2["<b>2023–2024</b><br/>对话（copilot）<br/>• ChatGPT 形态进各产品"]
    S2 --> S3["<b>2024–2025</b><br/>编辑器内同步 agent<br/>• Cursor Composer<br/>• Claude Code<br/>• Codex CLI"]
    S3 --> S4["<b>2025–2026</b><br/>后台 agent<br/>• Codex cloud<br/>• Claude Code on the web<br/>• Devin<br/>• Agents API"]
    S1 -.- M1["<b>模型：代码续写</b><br/>harness：建议可便宜拒绝"]
    S2 -.- M2["<b>模型：指令遵循</b><br/>harness：对话框（最低成本集成）"]
    S3 -.- M3["<b>模型：能跑几十步</b><br/>harness：工具调用协议 · diff 审阅"]
    S4 -.- M4["<b>模型：SWE-bench 七成以上</b><br/>harness：运行时 · 上下文管理 · PR 交付 · 成本"]
    classDef s fill:#fff7e0,stroke:#c98a00,color:#222
    classDef m fill:#eef6ff,stroke:#5b8fd6,color:#222
    class S1,S2,S3,S4 s
    class M1,M2,M3,M4 m
```

## 四、后台 agent 为什么成了主流

### 1. 异步交付把等待变成并行

同步 agent 的用户在看着它跑——30 步 2 分钟，用户 2 分钟什么都不能做；后台 agent 的用户提了任务就去做别的，回来审——《生产化与运营》的[《延迟工程》](/latency-engineering-from-ttft-to-multi-step-agents.html)的"感知延迟归零"。用户可以同时开五个任务，吞吐是同步的五倍。

> [!NOTE] 后端经验参照：后台 agent 之于异步任务队列
> 同步 agent 像阻塞的 RPC，调用方一直等到返回；后台 agent 像提交 job：拿到任务号就走，完成时回调通知，一个人能同时挂几个 job。对不上的地方：job 的结果由程序消费，后台 agent 的结果要人审阅，所以必须落在 PR / 草稿这样的审阅点上；参数不全时 RPC 会直接报错，agent 却会自己做假设跑下去，假设要写进交付物。

### 2. PR 是天然的审阅落点

《工具、Agent 与 harness》的[《memory 与 human-in-the-loop》](/agent-memory-and-human-in-the-loop.html)讲的"可审阅的中间物"：PR 有 diff、有评论、有 CI 状态、有合并按钮——软件行业花了十五年把它做成了人审阅代码变更的最佳界面，后台 agent 直接用。草稿（邮件、文档）、提案（业务动作）是其他领域的对应物。没有这个落点的任务（"直接改生产配置"）做不成后台 agent。

### 3. 模型与 harness 到了能独立跑的水平

2025–2026 年的模型能在 SWE-bench Verified 上七成以上、能跑几十步不迷失（《Prompt 与上下文工程》的[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)的压缩与复述）、运行时能持久化与恢复（《工具、Agent 与 harness》的[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)）、沙箱能隔离（《工具、Agent 与 harness》的[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)）——独立跑完一个任务从"偶尔"变成"多数"。

### 4. 成本随价值可接受

一个后台 coding 任务几美元，替代的是几十分钟到几小时的工程师时间（《生产化与运营》的[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)的单位经济学 17 倍例）。同步 agent 也一样贵，但后台让用户愿意把更大的任务交出去——价值更高。

### 5. coding 之外的后台任务

任何有天然审阅落点的任务都在往后台走：写报告（草稿）、做研究（带引用的综述）、处理工单（回复草稿 + 建议的动作）、业务操作（本体的提案——《工具、Agent 与 harness》的[《memory 与 human-in-the-loop》](/agent-memory-and-human-in-the-loop.html)、《检索与知识接入》的[《结构化知识》](/structured-knowledge-sql-ontology-and-graphrag.html)）。Klarna 的混合模式（AI 第一响应、人处理例外）是客服版本的"AI 交付草稿、人审阅例外"。

## 五、按任务选形态

| 任务特征 | 形态 | 理由 |
|---|---|---|
| 粒度小、高频、用户正在做 | copilot（补全、内联） | 每条建议便宜地看一眼，不打断流 |
| 需要来回澄清、探索性 | copilot（对话） | 人要参与思考 |
| 多步、有明确验收、几分钟内、人在场 | agent 同步 | 人看步骤与 diff，关键步审批 |
| 多步、有明确验收、有审阅落点、可等 | **agent 后台** | 异步、并行、PR / 草稿审阅 |
| 可自动验证 + 可回滚 + 错误代价低 + 高量 | 自动化 | 人看面板 |
| 边界外（[《场景选择》](/choosing-ai-scenarios-the-jagged-frontier-and-the-demo-to-product-gap.html)） | copilot 给材料不给结论，或不做 | 不能让 AI 主导 |
| 不可逆对外动作 | 到后台 agent 为止（交付提案，人批准才生效） | 六级的前提 |

Table: 按任务特征选形态的决策表

一个判据串起来：**任务能被什么验证、错了能不能撤、有没有审阅落点、用户能不能等**。

```mermaid
%% 图：选形态的决策树——先问用户是不是正在做且粒度小（补全式 copilot）；再问需不需要来回澄清（对话式 copilot）；多步任务问有没有明确验收；有验收再问有没有审阅落点（PR / 草稿 / 提案）与用户能不能等：能等且有落点 → 后台 agent，人在场 → 同步 agent；可自动验证 + 可回滚 + 高量 → 自动化；不可逆对外动作止于提案
flowchart TB
    Q["一个任务"] --> Q1{"用户正在做、粒度小、高频？"}
    Q1 -->|"是"| F1["copilot：补全 / 内联"]
    Q1 -->|"否"| Q2{"需要来回澄清、探索性？"}
    Q2 -->|"是"| F2["copilot：对话"]
    Q2 -->|"否：多步"| Q3{"有明确验收？"}
    Q3 -->|"否 / 边界外"| F0["copilot 给材料不给结论，或不做"]
    Q3 -->|"是"| Q4{"可自动验证 + 可回滚 + 错误代价低 + 高量？"}
    Q4 -->|"是"| F5["自动化：人看面板"]
    Q4 -->|"否"| Q5{"有审阅落点（PR / 草稿 / 提案）且用户可等？"}
    Q5 -->|"是"| F4["<b>后台 agent：交付物审阅</b><br/>不可逆动作止于提案"]
    Q5 -->|"否：人在场、几分钟内"| F3["同步 agent：步骤流 + diff + 关键步审批"]
    classDef dec fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef f fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef n fill:#fff7e0,stroke:#c98a00,color:#222
    class Q1,Q2,Q3,Q4,Q5 dec
    class F1,F2,F3,F4,F5 f
    class F0 n
```

## 六、多形态并存

### 1. 同一产品四种形态

Cursor：Tab 补全（copilot）、对话（copilot）、Composer / Agent（同步 agent）、后台 agent——用户按任务切换。Claude Code：终端同步 agent、web 后台 agent、subagent 与 agent teams（《工具、Agent 与 harness》的[《长任务的上下文管理与子 agent》](/long-horizon-context-management-and-subagents.html)）。客服：AI 直接答简单的（自动化，边界内）、AI 草拟人发（copilot / 后台）、复杂的直接转人（不做）。

### 2. 切换点

产品设计的核心决策是**在哪里从一种形态切到另一种**：补全到对话（用户开始问问题）、对话到 agent（用户说"帮我改"）、同步到后台（任务超过几分钟或用户说"去做吧"）、agent 到自动化（评测集与在线指标证明某类任务稳定——《工具、Agent 与 harness》的[《memory 与 human-in-the-loop》](/agent-memory-and-human-in-the-loop.html)的升级信号）。切换要让用户可控、可见（"这个任务我在后台跑，完成通知你"）。

### 3. 渐进的自主性

新用户先 copilot、建立信任后开 agent、稳定后开自动化——个人层面的六级爬梯（[《人机分工与信任校准》](/human-ai-division-of-labor-and-trust-calibration.html)）。产品要支持这条路径：默认保守、按用户与任务类型逐步放开、每一级有退回的路。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个产品里的四种形态与切换点——Tab 补全 → 用户开始问问题 → 对话 → 用户说「帮我改」→ 同步 agent → 任务超过几分钟或用户说「去做吧」→ 后台 agent → 评测集与在线指标证明某类任务稳定 → 自动化；每次切换用户可控可见，每一级有退回的路；新用户从左边起步，建立信任后逐级放开
flowchart TB
    F1["<b>Tab 补全</b><br/>copilot"] -->|"用户开始问问题"| F2["<b>对话</b><br/>copilot"]
    F2 -->|"用户说「帮我改」"| F3["<b>Composer / Agent</b><br/>同步 agent"]
    F3 -->|"任务超过几分钟<br/>或用户说「去做吧」"| F4["<b>后台 agent</b><br/>PR 交付"]
    F4 -->|"评测集 + 在线指标：<br/>某类任务稳定"| F5["<b>自动化</b><br/>auto 标签直接合并"]
    F5 -.->|"完成率掉 · 成本涨 · 卫士频发"| F4
    F4 -.->|"用户想看过程"| F3
    N["<b>新用户从这里起步</b><br/>• 默认保守<br/>• 按用户与任务类型逐级放开"] -.-> F1
    classDef f fill:#fff7e0,stroke:#c98a00,color:#222
    classDef a fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef n fill:#eef6ff,stroke:#5b8fd6,color:#222
    class F1,F2,F3 f
    class F4,F5 a
    class N n
```

## 七、本文小结

- 梯子：copilot（人主导、每步看、1–2 级）→ 同步 agent（AI 多步、关键步审批 + 看 diff、3–4 级）→ 后台 agent（独立跑完、交付 PR / 草稿 / 提案、5 级）→ 自动化（生效、看面板、有退路、6 级）；能到哪级取决于可验证与可撤销。
- 演进四步（补全 → 对话 → 编辑器内 agent → 后台 agent），每步是模型能力 + 一个 harness 机制。
- 后台 agent 成主流的四个原因：异步把等待变并行、PR 是天然审阅落点、模型与 harness 到了能独立跑的水平、成本随价值可接受；不只 coding——有审阅落点的任务都在往后台走。
- 决策表按验证、撤销、落点、可等；边界外只给材料；不可逆止于提案。
- 多形态并存（Cursor 四种、客服三种），切换点是核心决策，渐进放开。

**落地顺序**：

1. 对每个任务按验证、撤销、落点、可等选形态，标出人看结果的位置（[第五章](#五按任务选形态)）。
2. 找出多步、有验收、有 PR / 草稿 / 提案落点、用户不必在场却还停在同步或对话形态的任务，改成后台 agent（[第四章](#四后台-agent-为什么成了主流)）。
3. 给后台 agent 配齐交付物形态、进度与通知、多任务面板、部分结果格式、成本可见（[「agent（后台）」一节](#3-agent后台)）。
4. 定好形态之间的切换触发，让用户可控、可见（[第六章](#六多形态并存)）。
5. 新用户与新任务类型从 copilot 起，按评测与在线指标逐级放开（[第六章](#六多形态并存)）。
6. 不可逆动作止于提案，人批准才生效（[第五章](#五按任务选形态)）。

## 八、自测

1. 一个"AI 写周报"功能做成了对话框：用户描述、AI 生成、用户复制到文档。按本文该是什么形态？为什么？

   <details markdown="1"><summary>答案</summary>
   后台 agent 或至少草稿式 copilot：周报有天然的审阅落点（文档草稿）、任务多步（拉数据、汇总、成文）、用户不需要在场、可等。做法：定时或一键触发，agent 拉本周的 PR / 工单 / 会议记录，生成草稿直接进文档编辑器，通知用户审阅编辑——对话框加复制粘贴是 2023 年的形态，多了来回与集成的摩擦。详见[第四章](#四后台-agent-为什么成了主流)、[第五章](#五按任务选形态)。
   </details>

2. 为什么"PR 是天然的审阅落点"对后台 agent 这么重要？没有类似落点的任务怎么办？

   <details markdown="1"><summary>答案</summary>
   后台 agent 的人在环上（5 级）需要一个地方审阅——PR 有 diff、评论、CI、合并按钮，人能部分接受、能拒绝、能讨论，且不接受就不生效（可撤销）。没有落点的任务（直接改生产配置、直接发邮件）要么造一个（配置变更做成提案 / 审批流，邮件做成草稿箱），要么停在同步 agent（人在场审批）——不能跳到无人审阅的生效。详见[第四章](#四后台-agent-为什么成了主流)、[第二章](#二四种形态与六级人机分工)。
   </details>

3. 一个团队想把工单自动回复做成"自动化"（AI 直接回复客户）。用六级的前提判断哪些工单可以、哪些不可以。

   <details markdown="1"><summary>答案</summary>
   可以：查询类（订单状态、政策条款）——答案可自动验证（从系统查）、错误可撤销（追加更正）、代价低、高量、且评测集证明稳定；仍要拒答出口与升级到人。不可以：争议、退款、投诉、情绪化——不可自动验证、错误代价高（Klarna 的例外任务）——做成 AI 草拟人发（copilot / 后台）或直接转人。按任务三分而不是整体自动化。详见[第二章](#二四种形态与六级人机分工)、[第五章](#五按任务选形态)。
   </details>

4. 同步 agent 与后台 agent 的成本相近，为什么后台 agent 让用户愿意交出更大的任务？

   <details markdown="1"><summary>答案</summary>
   同步下用户要在场等，任务越大等得越久，用户倾向于只交小任务；后台下等待变并行（用户去做别的、同时开多个），大任务的时间成本对用户归零，只剩审阅成本——PR 式审阅几分钟。价值随任务大小涨（几小时的工程师时间），成本几美元，单位经济学更好。详见[第四章](#四后台-agent-为什么成了主流)。
   </details>

5. 设计"从同步 agent 切到后台 agent"的切换点。什么信号触发？用户怎么知道？

   <details markdown="1"><summary>答案</summary>
   触发：任务预估超过几分钟（步数 / 涉及文件数）、用户显式说"去做吧 / 完成通知我"、用户切走窗口、任务有明确验收且不需要中途问人。用户可见：明确提示"这个任务我在后台跑，预计 N 分钟，完成后通知你并给出 PR"，面板里能看进度与中断，交付物到位后通知；缺信息时 agent 合理假设并在交付物里说明而不是中途等人。详见[第六章](#六多形态并存)。
   </details>

[^q0]: copilot：人主导、AI 建议（补全、内联改写、对话答案、草稿），人每一步看每条建议接受 / 修改 / 拒绝，错误代价是一条建议，对应六级的 1–2 级；设计要点是建议便宜地拒绝、粒度匹配、不抢焦点、可撤销；省的是想与打字不是看。同步 agent：AI 执行多步、人在关键步审批并看结果（步骤流、diff、审批请求），错误代价一次任务，3–4 级；要点是步骤可见、审批有理由与影响、diff 呈现、可中断、任务边界清楚；人要在场所以几分钟内。后台 agent：人提任务走开，AI 独立跑完交付可审阅的中间物（PR / 草稿 / 提案），人回来审阅接受 / 修改 / 拒绝，5 级；要点是交付物是审阅落点、任务描述够、进度与通知、多任务面板、部分结果、成本可见。自动化：执行并生效，人看面板抽检告警，有自动降级退路，6 级；只在可自动验证 + 可回滚 + 错误代价低的任务上。能到哪级取决于可验证与可撤销，不取决于模型多强。详见[第二章](#二四种形态与六级人机分工)。

[^q1]: 演进：2021–2023 补全（Copilot；续写能力、便宜拒绝）→ 2023–2024 对话（ChatGPT 形态；指令遵循、最低成本集成）→ 2024–2025 编辑器内同步 agent（Cursor Composer、Claude Code、Codex CLI；工具调用协议、几十步、diff 审阅）→ 2025–2026 后台 agent（Codex cloud、Claude Code on the web、Cursor 后台 agent、Devin、Agents API；运行时持久化与挂起与沙箱、上下文管理、PR 交付、成本可接受）——每步是模型能力 + 一个 harness 机制。后台成主流的四原因：异步交付把等待变并行（用户同时开多个，感知延迟归零）；PR / 草稿 / 提案是天然的审阅落点（十五年打磨的人审代码变更的界面，人在环上有地方站，不接受不生效）；模型与 harness 到了能独立跑几十步的水平（SWE-bench 七成、压缩与复述、持久化、沙箱）；成本几美元对几十分钟到几小时的价值可接受且后台让用户愿交更大任务。不只 coding——报告、研究、工单、业务提案都在往后台走，Klarna 的混合模式是客服版本。详见[第三章](#三演进20212026)、[第四章](#四后台-agent-为什么成了主流)。

[^q2]: 决策判据四个：任务能被什么验证、错了能不能撤、有没有审阅落点、用户能不能等。粒度小高频用户正在做 → copilot 补全 / 内联；需来回澄清探索性 → copilot 对话；多步有验收几分钟内人在场 → 同步 agent；多步有验收有落点可等 → 后台 agent；可自动验证 + 可回滚 + 代价低 + 高量 → 自动化；边界外 → 只给材料不给结论或不做；不可逆对外动作 → 止于后台 agent 交付提案，人批准才生效。并存：Cursor 的 Tab / 对话 / Composer / 后台四种，Claude Code 的终端 / web / subagent，客服的直接答 / 草拟人发 / 转人；切换点是核心设计——补全到对话（用户开始问）、对话到 agent（"帮我改"）、同步到后台（超几分钟或"去做吧"或用户切走）、agent 到自动化（评测与在线指标证明稳定），切换要用户可控可见（"后台跑，完成通知，给 PR"）；渐进自主性——新用户与新任务类型从 copilot 起，按用户与类型逐步放开，每级有退回。详见[第五章](#五按任务选形态)、[第六章](#六多形态并存)。
