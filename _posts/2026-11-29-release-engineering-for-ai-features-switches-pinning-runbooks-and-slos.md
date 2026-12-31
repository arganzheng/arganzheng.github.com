---
layout: post
series: production-and-operations
title: "生产化与运营（06）：发布工程——开关、钉版本、runbook 与 SLO"
subtitle: "Release Engineering for AI Features: Switches, Pinning, Runbooks and SLOs"
tags: [AI, LLM, AI-Application, Production, Release, SRE, SLO]
catalog: true
date: 2026-11-29
---

一个事故：周五下午一位工程师在控制台改了一句 system prompt 上线；周一发现一类用例的拒答率翻倍——但没有版本记录，不知道改了什么，也没法一键回滚；同时供应商在周末把浮动别名指向了新快照，两个变化叠在一起，分不清谁造成的。另一个：模型供应商宕机 40 分钟，AI 功能全部报错，没有 fallback、没有降级、没有 runbook，值班的人不知道该做什么。

这一篇把《Prompt 与上下文工程》的[《prompt 当代码管》](/prompts-as-code-versioning-evals-and-context-vs-retrieval.html)（prompt 当代码管）与《评测、可观测与可追溯》的[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)（门禁、影子、灰度）合成一个**发布体系**：什么算发布、钉版本与依赖变更的纳入、特性开关与 kill switch、回滚、质量与成本 SLO 与值班、五本 runbook。

本篇要回答的核心问题是：

> **AI 功能的发布体系由什么组成，什么算发布？[^q0] 钉版本、依赖变更、kill switch 怎么做？[^q1] 质量与成本 SLO 怎么定，谁值班，五本 runbook 各写什么？[^q2]**

## 一、总览

本篇按一次发布的时间顺序展开：发布前、出事时的退路、运行中。第二、三章是发布前：什么算发布、怎么版本化，依赖也要钉住，供应商的变更是别人替你做的发布。第四、五章是放量与退路：灰度就是开关按比例打开，第四章讲开关与 kill switch，以及影子、灰度、全量之间每一档怎么晋级、什么情况直接回滚、全量后怎么交给值班；第五章是回滚前要确认的事。第六、七章是运行中：四类 SLO 与告警发现问题，告警把值班引到五本 runbook，runbook 调用前面的退路。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：发布前定义什么算发布、钉住版本，退路是开关与回滚，运行中用 SLO 告警把值班引到 runbook
flowchart TB
    subgraph BEFORE["发布前（第二、三章）"]
        direction TB
        C2["<b>什么算发布（第二章）</b><br/>• 十类改动，改动 = 发布<br/>• 不可变版本 + 标签 + 六元组 + 批准人"]
        C3["<b>钉版本与依赖变更（第三章）</b><br/>• 钉一切：快照、prompt、工具哈希、embedding……<br/>• 依赖变更是别人替你做的发布<br/>• 版本矩阵"]
        C2 -->|"版本要钉住，别人改了也是发布"| C3
    end
    subgraph BACK["放量与退路（第四、五章）"]
        direction TB
        C4["<b>特性开关、kill switch 与放量（第四章）</b><br/>• 开 / 降级 / 关，按租户与比例<br/>• kill switch 秒级、上线前演练<br/>• 功能级、能力级、版本级<br/>• 放量：影子 → 灰度 → 全量的晋级条件与回滚触发"]
        C5["<b>回滚（第五章）</b><br/>• 标签指回，秒级<br/>• 回滚前确认：快照、兼容、会话状态、索引<br/>• 前向修复"]
        C4 -->|"开关之外，退回旧版本"| C5
    end
    subgraph RUN["运行中（第六、七章）"]
        direction TB
        C6["<b>SLO 与值班（第六章）</b><br/>• 可用性、延迟、质量、成本 + 错误预算<br/>• 告警分级、AI 功能进值班"]
        C7["<b>五本 runbook（第七章）</b><br/>• 供应商宕机、成本暴涨、注入 / 外传<br/>• 越权 / 误操作、质量骤降<br/>• 每本七段"]
        C6 -->|"告警带 runbook 链接"| C7
    end
    C3 -->|"上线后出事要有退路"| C4
    C5 -->|"什么时候用退路：靠监控发现"| C6
    C7 -.->|"止损调用开关与回滚"| C4
    classDef before fill:#eef6ff,stroke:#5b8fd6,color:#222;
    classDef back fill:#fff7e0,stroke:#c98a00,color:#222;
    classDef run fill:#eefaf0,stroke:#4d9a5c,color:#222;
    class C2,C3 before;
    class C4,C5 back;
    class C6,C7 run;
```

**说明**：

- **什么算发布**：任何改变模型行为或输出处理的改动都是发布，全部版本化、过门禁、可回滚（[第二章](#二什么算发布)）。
- **钉版本与依赖变更**：模型、prompt、工具集、embedding、harness、judge、价目表都钉住；供应商与 MCP 的变更经探针与通知进同一流程（[第三章](#三钉版本与依赖变更)）。
- **特性开关与 kill switch**：每个 AI 功能一个三态开关，灰度就是按比例打开；kill switch 不经发布、秒级切降级。放量的每一档对照同期生产组看四类 SLO，样本够了才晋级，超阈值或出现越权等硬性事件直接回滚，全量后按交接清单交给值班（[第四章](#四特性开关与-kill-switch)）。
- **回滚**：标签指回旧版本是秒级的，但先确认旧快照还在、兼容、会话状态可读；旧版本有漏洞时改用前向修复（[第五章](#五回滚)）。
- **SLO 与值班**：质量与成本是 AI 功能新增的两类 SLO，各有错误预算；告警带上下文和 runbook 链接（[第六章](#六slo-与值班)）。
- **五本 runbook**：五类事故各写触发、止损、诊断、处置、恢复、事后、联系人，止损用的就是开关与回滚（[第七章](#七五本-runbook)）。

### 1. 发布体系

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 270}}}%%
%% 图：改动 = 发布：版本 → 门禁 → 灰度 → 生产 / 回滚，钉快照与 kill switch
flowchart TB
    C["<b>任何会改变模型行为的改动</b><br/>• prompt<br/>• 模型快照<br/>• effort<br/>• schema<br/>• 工具集<br/>• 检索配置<br/>• harness 版本"] -- "改动 = 发布" --> V["<b>不可变版本 + 标签</b><br/>staging / canary / production"]
    V --> G["门禁：评测集（《回归与门禁》）"]
    G -- "过" --> CN["灰度：特性开关按租户 / 比例放量"]
    CN -- "在线指标正常" --> PR["production"]
    CN -- "回归" --> RB["一键回滚到上一个版本"]
    PR -. "供应商别名指向新快照：钉住快照 + 依赖变更单独发布，<br/>两个变化不叠在一起" .-> V
    K["<b>kill switch</b><br/>• 供应商宕机 40 分钟 → 关掉 AI 功能走降级路径<br/>• runbook 写清谁在什么信号下按"] -.-> PR

```

- **什么算发布**
  - → 版本化（不可变 + 六元组 + 批准人）
  - → 门禁（《评测、可观测与可追溯》的[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)）
  - → 影子（高风险改动）
  - → 灰度（开关按比例）
  - → 全量（每一档的晋级条件与回滚触发见[「放量的交接规则」一节](#4-放量的交接规则影子--灰度--全量)）
  - → 监控（四指标 SLO）→ 告警 → runbook → 回滚 / kill switch
- **供应商 / MCP 的变更 = 别人替你做的发布**
  - → 探针 + 通知 + 评估 → 进同一流程

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、什么算发布](#二什么算发布) | 什么算发布与版本化 |
| [三、钉版本与依赖变更](#三钉版本与依赖变更) | 钉一切、依赖变更是别人替你做的发布、版本矩阵 |
| [四、特性开关与 kill switch](#四特性开关与-kill-switch) | 每个 AI 功能一个开关、kill switch、开关的层次、放量的交接规则（晋级条件、回滚触发、交给值班） |
| [五、回滚](#五回滚) | 秒级回滚、回滚前确认、前向修复 |
| [六、SLO 与值班](#六slo-与值班) | 四类 SLO、告警、值班 |
| [七、五本 runbook](#七五本-runbook) | 供应商宕机、成本暴涨、注入 / 外传、越权 / 误操作、质量骤降 |
| [八、本文小结](#八本文小结) | 全篇要点、落地顺序 |
| [九、自测](#九自测) | 6 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、什么算发布

### 1. 清单

任何会改变模型行为或系统对模型输出的处理的东西：

| 类 | 例 |
|---|---|
| prompt | 系统提示文本与结构、few-shot、模板变量、分区标记 |
| 模型 | 模型 id / 快照、effort、temperature、`max_tokens` |
| 输出契约 | schema、解析与校验逻辑、出口定义 |
| 工具 | 工具集、工具描述、参数 schema、MCP server 及其版本 / 描述 |
| 检索 | 分块、embedding 模型、混合权重、rerank、k、过滤规则、索引重建 |
| 上下文管理 | 卸载 / 清理 / 压缩阈值、压缩 prompt、复述机制 |
| 权限与安全 | 权限档、执行策略、沙箱配置、guardrails 规则 |
| harness | 运行时版本、卫士阈值、预算 |
| 评测 | judge 模型 / rubric、评测集版本（改尺子要重量基线） |
| 路由 | 网关的路由表、fallback 链、级联分流器 |

Table: 算作发布的改动清单

原则：**改动 = 发布**，全部版本化、全部过门禁（《评测、可观测与可追溯》的[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)）、全部可回滚。"在控制台改一句"必须变成"提一个版本"。

### 2. 版本化

《Prompt 与上下文工程》的[《prompt 当代码管》](/prompts-as-code-versioning-evals-and-context-vs-retrieval.html)：不可变版本 + 标签（`staging` / `canary` / `production`）；每次发布记六元组（评测集 × prompt × 模型快照 × 工具集 × 检索配置 × judge）+ 门禁结果 + 批准人（[《治理与合规》](/governance-and-compliance-audit-retention-ai-act-and-labeling.html)的责任矩阵）+ 时间。配置即代码（《评测、可观测与可追溯》的[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)）：版本库或注册表，不在某人的控制台点击里。

## 三、钉版本与依赖变更

### 1. 钉一切

| 依赖 | 钉法 | 不钉的后果 |
|---|---|---|
| 模型 | 带日期的快照 id，不用浮动别名 | 供应商静默升级（《评测、可观测与可追溯》的[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)） |
| prompt | 版本号 / 哈希 | 不知道线上跑的是哪版 |
| 工具集 | 版本号；MCP server 的版本 + 描述 / schema 哈希 | 描述投毒、行为漂移（[《安全》](/security-prompt-injection-supply-chain-and-data-exfiltration.html)） |
| 检索 | embedding 模型版本（换了要全量重建——《检索与知识接入》的[《索引、混合检索与 rerank》](/indexing-hybrid-search-and-reranking.html)）、索引版本 | 新旧向量不可比 |
| harness | 运行时版本（两个开源 harness 都在快速迭代——《工具、Agent 与 harness》的[《源码级对照》](/coding-agent-harness-comparison-codex-deepseek-harness-claude-code.html)） | 行为变、日志格式变 |
| judge | 模型快照 + rubric 版本 | 尺子变了 |
| 价目表 | 带日期 | 成本算错 |

Table: 要钉住的依赖与不钉的后果

### 2. 依赖变更是别人替你做的发布

供应商的模型更新、弃用（《模型作为组件》的[《选型》](/model-selection-beyond-leaderboards.html)的周期表）、价格变化、条款变化（[《治理与合规》](/governance-and-compliance-audit-retention-ai-act-and-labeling.html)）、API 变更（《模型作为组件》的[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)的 2026 年变更清单）、MCP server 更新——都会改变系统行为，但不经你的流程。纳入的做法：

1. **探针集每日跑**（《评测、可观测与可追溯》的[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)——模型指纹）
2. **订阅通知**（changelog、弃用邮件、状态页、MCP server 的 release）
3. **登记与评估**（《治理与合规》的供应商变更治理）
4. **决定**（跟进 / 钉旧版 / 迁移 / 换 fallback 顺序）

这几步走同一套门禁与灰度。弃用是有截止日期的发布：日历上标出来，提前一个周期迁移。

```mermaid
%% 图：两种发布走同一条流程——你自己的改动（十类之一）提版本、过门禁、灰度、全量、监控；别人替你做的发布（供应商模型更新、弃用、价格、条款、API 变更、MCP server 更新）从探针漂移或通知进来，登记、影响评估后，同样决定跟进 / 钉旧版 / 迁移 / 换 fallback，走同一套门禁与灰度；弃用有截止日，日历上标出来提前一个周期迁移
flowchart TB
    subgraph MINE["你的发布：十类改动"]
        direction LR
        M1["提版本（不可变 + 标签）"] --> M2["门禁：评测集 × k · 逐条 diff · 成本 · 红队"]
    end
    subgraph THEIRS["别人替你做的发布"]
        direction LR
        T1["探针集每日：模型指纹漂移"] & T2["通知：changelog · 弃用邮件 · 条款 · MCP release"] --> T3["登记 + 影响评估（评测 · 成本 · 合规）"] --> T4["决定：跟进 / 钉旧版 / 迁移 / 换 fallback 顺序"]
    end
    M2 --> G["影子（高风险）→ 灰度 → 全量 → 监控（四类 SLO）→ 告警 → runbook → 回滚 / kill switch"]
    T4 --> M1
    CAL["弃用日历：关闭日前一个周期完成迁移"] -.-> T2
    classDef mine fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef theirs fill:#fff7e0,stroke:#c98a00,color:#222
    classDef g fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef cal fill:#fdecea,stroke:#c0392b,color:#222
    class M1,M2 mine
    class T1,T2,T3,T4 theirs
    class G g
    class CAL cal
```

### 3. 版本矩阵

线上同时存在的版本组合要可枚举：哪些租户在哪版 prompt × 哪个模型 × 哪版工具集。多租户 SaaS 里"给 A 客户钉旧模型"是常态，矩阵要能查、每个组合都在评测覆盖内。

## 四、特性开关与 kill switch

### 1. 每个 AI 功能一个开关

三种状态：**开**（正常）、**降级**（走非模型路径——规则回答、缓存答案、"稍后再试"、转人工；或走更便宜 / 更保守的配置）、**关**（功能不可用，有提示）。开关按**租户 / 用户比例 / 环境**生效——灰度就是把开关对 1% 用户打开新版本。

### 2. kill switch

秒级把一个功能切到降级或关——不经发布流程、不改代码、有权限的人（值班）能操作。用途：供应商宕机（切降级）、成本暴涨（关非核心）、注入 / 越权事件（关涉事功能）、质量骤降（切回旧版本或降级）。它是《评测、可观测与可追溯》的[《运行时可靠性与物理世界的仿真》](/runtime-reliability-and-simulation-for-the-physical-world.html) fallback 的最后一级、[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)降级梯子的第五级——**必须在上线前就存在并演练过**。

### 3. 开关的层次

功能级（整个 AI 功能）、能力级（agent 的某个工具、检索的某路、judge 抽样）、版本级（prompt / 模型的 canary 与 production 标签）。层次让降级可以精细：关掉多查询检索省成本而不关功能，关掉某个 MCP server 而不关 agent。

> [!NOTE] 后端经验参照：AI 功能开关之于 feature flag
> 对得上：按租户 / 用户比例生效、灰度就是对 1% 打开新版本、kill switch 就是不发版就能拨的运维开关——feature flag 平台的做法原样可用。对不上的是关掉之后去哪：普通 flag 关掉通常回到旧代码路径，那条路一直在跑、确定可用；AI 功能的降级路径（规则回答、缓存答案、转人工）平时没有流量，要单独建、单独演练，否则 kill switch 切到的是一条没人走过的路。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：开关的三个层次与三种状态——功能级（整个 AI 功能：开 / 降级 / 关，按租户与比例），能力级（agent 的某个工具、检索的某一路、judge 抽样各自可关），版本级（prompt / 模型的 canary 与 production 标签）；kill switch 是值班在秒级把任一层切到降级或关的权限，不经发布流程，上线前就要存在并演练过
flowchart TB
    subgraph F["功能级：「AI 客服」"]
        direction LR
        F1["开：正常"] --> F2["<b>降级</b><br/>• 规则回答 · 缓存答案 · 转人工<br/>• 或更便宜 / 保守的配置"] --> F3["关：不可用，有提示"]
    end
    subgraph C["能力级：功能内部各自可关"]
        direction LR
        C1["多查询检索"] ~~~ C2["某个 MCP server"] ~~~ C3["judge 抽样"] ~~~ C4["agent 的 shell 工具"]
    end
    subgraph V["版本级：标签"]
        direction LR
        V1["canary → prompt v13 · 1%"] ~~~ V2["production → prompt v12 · 99%"]
    end
    F ~~~ C ~~~ V
    KS["<b>kill switch：值班秒级操作，不改代码不经发布</b><br/>• 供应商宕机 → 降级<br/>• 成本暴涨 → 关非核心<br/>• 注入事件 → 关涉事工具<br/>• 质量骤降 → 标签回旧版"] -.-> F
    KS -.-> C
    KS -.-> V
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef warn fill:#fff3e0,stroke:#c98a00,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef n fill:#fff7e0,stroke:#c98a00,color:#222
    classDef ks fill:#eef6ff,stroke:#5b8fd6,color:#222
    class F1,V2 ok
    class F2,V1 warn
    class F3 bad
    class C1,C2,C3,C4 n
    class KS ks
```

### 4. 放量的交接规则：影子 → 灰度 → 全量

影子与灰度本身怎么做（新旧并跑只记录、`prod-canary` 标签切 1–5%、按用户固定分组、头几分钟的缓存冷启动不算退化），《评测、可观测与可追溯》的[《回归与门禁》的「影子模式与灰度」一章](/regression-gates-silent-model-updates-ab-and-online-evaluation.html#四影子模式与灰度)已经讲过。这里补的是它们之间的交接：每一档谁来决定往下走，看哪些数、看多久，什么情况不用等人判断就回滚，全量之后交给谁。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次发布的放量阶梯：离线门禁过了以后，高风险改动先影子，再灰度 1%、10%、50%，最后全量并保留回滚窗口；每一档都和同一时间窗的生产组比四类 SLO，样本够了才晋级；硬性事件与超出阈值直接回滚；全量观察期满后交给值班
flowchart TB
    G["<b>离线门禁通过</b><br/>（《回归与门禁》）"] --> SH["<b>影子（只对高风险改动）</b><br/>• 差异由 judge 判过、可解释<br/>• 成本、延迟与旧版同量级"]
    SH -->|"owner 签字晋级"| C1["<b>灰度 1%</b><br/>• 至少 24 小时、覆盖一个高峰<br/>• 每个主要类型样本够数"]
    G -->|"普通改动"| C1
    C1 -->|"四类 SLO 都在阈值内"| C2["<b>灰度 10% → 50%</b><br/>• 每档至少几小时<br/>• 同一套阈值"]
    C2 --> FULL["<b>全量</b><br/>• 旧版本标签保留 7 天<br/>• 确认旧快照未下线"]
    FULL -->|"观察期满，交接清单齐"| OC["值班接手"]
    C1 & C2 -->|"越权、外传等硬性事件：一次即回滚"| RB["<b>回滚</b><br/>标签指回旧版本（第五章）"]
    C1 & C2 -->|"任一指标超阈值"| RB
    FULL -->|"错误预算快速消耗"| RB
    classDef step fill:#fff7e0,stroke:#c98a00,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef n fill:#eef6ff,stroke:#5b8fd6,color:#222
    class G,SH,C1,C2 step
    class FULL,OC ok
    class RB bad
```

**1、每一档的晋级条件写成数，事先定好。** 晋级条件是[第六章](#六slo-与值班)四类 SLO 在灰度组上的值，对照的是**同一时间窗**的生产组，而不是上周的生产数据：供应商负载、流量构成每天都在变，跨时间比会把这些变化算到新版本头上。以本篇的「AI 客服」把 prompt 从 v12 升到 v13 为例：

| 阶段 | 至少观察 | 晋级条件（灰度组对同期生产组） | 直接回滚 | 谁决定晋级 |
|---|---|---|---|---|
| 影子 | 每个主要类型 200 条 | judge 判出的差异都能解释<br/>成本、延迟与旧版同量级 | 不涉及用户，超预算就停 | 功能 owner；新模型 / 供应商加技术负责人 |
| 灰度 1% | 24 小时且 2,000 个任务 | 成功率 ≥ 99.9%<br/>格式失败率 ≤ 基线 × 2<br/>点踩率 ≤ 基线 × 1.2<br/>TTFT p95 ≤ 基线 × 1.2<br/>每任务成本 p95 ≤ 基线 × 1.1 | 任一条不满足；越权或外传一次 | 功能 owner |
| 灰度 10% → 50% | 每档 4 小时 | 同上 | 同上 | 功能 owner，可以自动晋级 |
| 全量 | 7 天回滚窗口 | 错误预算消耗正常 | 错误预算快速消耗 | 窗口期满交值班 |

Table: AI 客服 prompt v12 → v13 的放量计划（阈值为例）

谁决定晋级按《治理与合规》的[责任矩阵](/governance-and-compliance-audit-retention-ai-act-and-labeling.html#七责任矩阵与流程)：prompt 变更功能 owner 批；换模型或供应商要技术负责人加合规。

**2、回滚的门槛放宽、晋级的门槛收紧。** 回滚一次灰度的代价是几个小时，晋级错一次的代价是 100% 的用户；所以「超阈值就回滚」不等样本量，「晋级」必须等样本够。把上表写成一个判定函数：

```python title="decide：灰度组对同期生产组，判定回滚、继续观察还是晋级"
RULES = {
    "成功率":          ("下限", 0.999),   # 绝对下限（可用性 SLO）
    "格式失败率":      ("相对", 2.0),     # 不超过基线的 2 倍
    "点踩率":          ("相对", 1.2),
    "TTFT_p95_s":      ("相对", 1.2),
    "每任务成本_p95":  ("相对", 1.1),
}
HARD_STOP = {"越权事件": 0}            # 出现一次就回滚，不看样本量


def decide(canary, baseline, n, min_n=2000):
    for k, limit in HARD_STOP.items():
        if canary[k] > limit:
            return f"回滚：{k} = {canary[k]}"
    bad = []
    for k, (kind, x) in RULES.items():
        if kind == "下限" and canary[k] < x:
            bad.append(f"{k} {canary[k]} < {x}")
        if kind == "相对" and canary[k] > baseline[k] * x:
            bad.append(f"{k} {canary[k]} > 基线 {baseline[k]} × {x}")
    if bad:
        return "回滚：" + "；".join(bad)
    if n < min_n:
        return f"继续观察：样本 {n} < {min_n}"
    return "晋级到下一档"


base = {"成功率": 0.9995, "格式失败率": 0.004, "点踩率": 0.025,
        "TTFT_p95_s": 1.3, "每任务成本_p95": 0.42, "越权事件": 0}
cases = [
    ("v13 灰度 1%，第 6 小时", dict(base, 点踩率=0.027, 每任务成本_p95=0.44), 900),
    ("v13 灰度 1%，第 26 小时", dict(base, 点踩率=0.027, 每任务成本_p95=0.44), 2600),
    ("v14 灰度 1%，第 26 小时", dict(base, 格式失败率=0.011), 2600),
    ("v15 灰度 1%，第 2 小时", dict(base, 越权事件=1), 300),
]
for name, canary, n in cases:
    print(f"{name}：{decide(canary, base, n)}")
```

```text title="运行输出（Python 3.9，只用标准库）"
v13 灰度 1%，第 6 小时：继续观察：样本 900 < 2000
v13 灰度 1%，第 26 小时：晋级到下一档
v14 灰度 1%，第 26 小时：回滚：格式失败率 0.011 > 基线 0.004 × 2.0
v15 灰度 1%，第 2 小时：回滚：越权事件 = 1
```

**说明**：

- v13 在第 6 小时各项都在阈值内，但样本不够，只能继续观察；到第 26 小时样本够了才晋级。
- v14 的格式失败率是基线的 2.75 倍，直接回滚，不等人判断。
- v15 第 2 小时出了一次越权，样本只有 300 也回滚：硬性事件不看统计。
- 阈值附近、在噪声范围内的质量变化（点踩率从 2.5% 到 2.7%）不该自动回滚，留给 owner 看逐条 diff 判断（《回归与门禁》的[「逐条 diff」一节](/regression-gates-silent-model-updates-ab-and-online-evaluation.html#3-逐条-diff列出修好与弄坏的用例)）。

**3、全量之后的回滚触发看错误预算的消耗速度。** 全量后灰度组没了，对照变成 SLO 本身。按 Google SRE Workbook 的告警做法，看错误预算的消耗速度：1 小时内用掉 30 天预算的 2%（消耗速度 14.4 倍）就页人并考虑回滚到保留的旧标签；回滚窗口内旧版本标签和旧模型快照都不能下线。

**4、交接给值班要有清单。** 放量期间出事由发布的人负责；观察期满后交给值班，交接清单写进发布记录：

1. 当前生产版本与回滚目标（标签、六元组）；
2. 灰度期看到的已知差异（逐条 diff 里弄坏的用例、接受的理由）；
3. 这次改动可能触发哪本 runbook（[第七章](#七五本-runbook)），kill switch 在哪一层；
4. 旧快照的弃用日期：过了这一天，回滚就变成走 fallback。

## 五、回滚

### 1. 秒级

标签指回旧版本（prompt、路由表）或 kill switch 切降级——不重新部署代码。

### 2. 回滚前确认

- 旧模型快照还在（弃用了就回不去——要有 fallback 而不是回滚）
- 旧 prompt 与当前工具集 / schema 兼容
- 会话状态可读：加密的服务端压缩 item 不能跨模型（《工具、Agent 与 harness》的[《源码级对照》](/coding-agent-harness-comparison-codex-deepseek-harness-claude-code.html)）；新版本写的会话日志格式旧版本能读（《工具、Agent 与 harness》的[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)的格式版本）
- 索引：换了 embedding 的新索引与旧 prompt 兼容吗（通常无关，但检索配置的回滚要与索引版本对齐）
- 回滚也是一次发布：记录、通知、事后分析（《评测、可观测与可追溯》的[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)）

### 3. 前向修复

有时回滚比修复更危险（回到有安全漏洞的旧版本）——用 kill switch 降级 + 前向修复。runbook 里写清每类事故回滚还是前向。

```mermaid
%% 图：回滚前的确认清单——标签指回旧版本是秒级的，但先确认：旧模型快照还在（弃用了就回不去，要走 fallback）、旧 prompt 与当前工具集 / schema 兼容、会话状态可读（加密压缩 item 不能跨模型、日志格式版本旧版能读）、检索配置与索引版本对齐；旧版本有安全漏洞时不回滚，用 kill switch 降级 + 前向修复；回滚本身也是一次发布要记录
flowchart TB
    E["事故：要回到上一版本"] --> Q1{"旧模型快照还在？"}
    Q1 -->|"已弃用"| FB["走 fallback，不是回滚"]
    Q1 -->|"在"| Q2{"旧 prompt 与当前工具集 / schema 兼容？"}
    Q2 -->|"否"| FIX["前向修复"]
    Q2 -->|"是"| Q3{"会话状态可读？<br/>加密压缩 item 跨模型？日志格式版本？"}
    Q3 -->|"否：会话中途的用户会断"| FIX
    Q3 -->|"是"| Q4{"旧版本有安全漏洞？"}
    Q4 -->|"是"| KS["kill switch 降级 + 前向修复"]
    Q4 -->|"否"| RB["回滚：标签指回（秒级）"]
    RB --> REC["记录 · 通知 · 事后分析（回滚也是发布）"]
    classDef dec fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef alt fill:#fff7e0,stroke:#c98a00,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class Q1,Q2,Q3,Q4 dec
    class RB,REC ok
    class FB,FIX alt
    class KS bad
    class E bad
```

## 六、SLO 与值班

### 1. 四类 SLO

| 类 | 指标 | 例 |
|---|---|---|
| 可用性 | 成功率（含 fallback 后的） | 99.9% |
| 延迟 | TTFT p95、总时长 p95（[《延迟工程》](/latency-engineering-from-ttft-to-multi-step-agents.html)） | TTFT ≤ 1.5 s |
| **质量** | 评测集分数、在线 judge 分、拒答率、格式失败率、负反馈率 | 在线 judge ≥ 4.0 / 5、格式失败 ≤ 0.5%、点踩率 ≤ 3% |
| **成本** | 每任务成本 p95、每功能日消耗 | p95 ≤ \$0.50 |

Table: 四类 SLO

质量与成本 SLO 是 AI 功能新增的两类；各有**错误预算**——预算耗尽时冻结非紧急发布、先修（SRE 的老规则）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：四类 SLO 与错误预算——可用性（成功率含 fallback 后 99.9%）、延迟（TTFT p95 ≤ 1.5 s）、质量（在线 judge ≥ 4.0、格式失败 ≤ 0.5%、点踩率 ≤ 3%）、成本（每任务 p95 ≤ 0.50 美元）；每类一个月度错误预算，消耗到 100% 就冻结非紧急发布先修；质量与成本是 AI 功能新增的两类，前两类是传统 SRE 的
flowchart LR
    subgraph SLO["四类 SLO（月度）"]
        direction TB
        A["<b>可用性：成功率 ≥ 99.9%</b><br/>（含 fallback 后）"] ~~~ L["<b>延迟：TTFT p95 ≤ 1.5 s</b><br/>总时长 p95"] ~~~ Q["<b>质量：在线 judge ≥ 4.0 / 5</b><br/>• 格式失败 ≤ 0.5%<br/>• 点踩率 ≤ 3%"] ~~~ C["<b>成本：每任务 p95 ≤ 0.50 美元</b><br/>每功能日消耗"]
    end
    SLO --> EB["错误预算：每类允许的月度违约量"]
    EB -->|"消耗 < 100%"| GO["正常发布节奏"]
    EB -->|"耗尽"| FREEZE["<b>冻结非紧急发布 · 先修</b><br/>（SRE 的老规则）"]
    A -.- N1["传统 SRE 已有"]
    L -.- N1
    Q -.- N2["AI 功能新增"]
    C -.- N2
    classDef old fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef new fill:#fff7e0,stroke:#c98a00,color:#222
    classDef eb fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class A,L,N1 old
    class Q,C,N2 new
    class EB,GO eb
    class FREEZE bad
```

### 2. 告警

分级：页人的（可用性、安全事件、成本 > 3×、质量骤降）与看面板的（趋势、命中率、分流比）。告警带上下文：肇事的功能 / 租户 / 版本、最近的发布、对应的 runbook 链接。

### 3. 值班

AI 功能进值班轮转；值班手册 = 五本 runbook（[第七章](#七五本-runbook)）+ kill switch 的操作权限与位置 + 联系人（安全、法务、供应商支持）；定期（每季度）演练（关一次 kill switch、切一次 fallback、回滚一次版本——在灰度环境）。

## 七、五本 runbook

每本的触发条件是[第六章](#六slo-与值班)的 SLO 告警，止损调用[第四章](#四特性开关与-kill-switch)、[第五章](#五回滚)的开关与回滚。每本：触发条件（告警）、第一步（止损）、诊断（看什么）、处置（做什么）、恢复条件、事后（《评测、可观测与可追溯》的[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)的五段事后分析）、联系人。

### 1. 模型供应商宕机 / 严重降级

- **触发**：错误率 / 超时率骤升、供应商状态页。
- **止损**：fallback 链自动切（《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)的方向性——有状态会话降档不跨供应商）；不够则 kill switch 切降级路径；用户提示"AI 功能暂时降级"。
- **诊断**：是全供应商还是某区域 / 某模型；网关的熔断状态。
- **处置**：调整路由表；监控 fallback 模型的质量与成本（它们不同）。
- **恢复**：供应商恢复且探针通过 → 逐步切回。
- **事后**：fallback 覆盖率与质量差距。

### 2. 成本暴涨

- **触发**：每小时消耗 > 3× 基线（[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)）。
- **止损**：降级梯子（切便宜模型 → 关增强 → 限流 → 收紧 agent 预算 → kill switch）。
- **诊断**：
  - 自动归因到功能 / 租户 / 版本
  - 版本 diff 看刚发布了什么
  - 长尾画像（是 agent 跑飞还是流量涨）
  - 缓存命中率（前缀被破坏？）
- **处置**：回滚肇事版本或修卫士；异常租户限流。
- **恢复**：消耗回落 → 逐级恢复。

### 3. 注入 / 数据外传事件

- **触发**：异常动作检测（陌生域名外联、敏感文件读取 + 外发）、用户报告、红队发现。
- **止损**：kill switch 关涉事功能或关涉事工具 / MCP server；**撤销相关凭据**。
- **诊断**：从 trace 找注入来源（哪个文档 / 邮件 / server）、影响范围（哪些会话读到了它、外传了什么）、哪一层没拦住（[《安全》](/security-prompt-injection-supply-chain-and-data-exfiltration.html)的五层）。
- **处置**：补防御层（输出脱敏、数据流规则、deny）、把攻击样本进红队集与评测集、按[《治理与合规》](/governance-and-compliance-audit-retention-ai-act-and-labeling.html)的责任矩阵通知法务与客户。
- **恢复**：防御到位 + 红队用例通过。

### 4. 越权 / 误操作事件

- **触发**：沙箱拒绝骤升、用户报告数据被改 / 删、审计发现。
- **止损**：kill switch；停止相关 agent 会话；**回滚数据**（备份、git、提案机制——《工具、Agent 与 harness》的[《memory 与 human-in-the-loop》](/agent-memory-and-human-in-the-loop.html)）。
- **诊断**：审计链——哪个会话、哪步、什么权限判定放行了、为什么（决策点日志）；PocketOS 五环自检（《工具、Agent 与 harness》的[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)）。
- **处置**：执行策略加规则（`prompt` / `forbidden`）、权限档收紧、Guardian 审查 prompt 加模式、确认门。
- **事后**：五段分析，产出评测用例。

### 5. 质量骤降

- **触发**：在线 judge / 拒答率 / 格式失败率 / 负反馈率超 SLO 错误预算，或探针漂移。
- **止损**：回滚到上一版本（若有本地发布）或切旧快照（若是供应商变更）。
- **诊断**：版本 diff 时间线——有本地变更吗？没有 → 探针确认供应商变更；三个数字定位（《检索与知识接入》的[《检索评测与运营》](/retrieval-evaluation-and-operations.html) / 《评测、可观测与可追溯》的[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)）；失败分类分布哪类涨了。
- **处置**：修 + 门禁 + 灰度；供应商变更则钉旧快照或跟进评测。

## 八、本文小结

- 发布体系：什么算发布（十类，改动 = 发布）→ 版本化（不可变 + 六元组 + 批准人）→ 门禁 → 影子 → 灰度（开关按比例）→ 全量 → 监控 → runbook → 回滚 / kill switch；供应商与 MCP 变更是别人替你做的发布，经探针与通知进同一流程。
- 开关三态（开 / 降级 / 关）按租户与比例；kill switch 秒级、上线前存在并演练；层次分功能 / 能力 / 版本。
- 放量的交接：影子 → 灰度 1% → 10% → 50% → 全量，每档对照同期生产组看四类 SLO；回滚门槛宽（超阈值、越权等硬性事件不等样本量），晋级门槛严（样本够才晋级）；全量后看错误预算消耗速度、保留回滚窗口，观察期满按交接清单交给值班。
- 钉一切（模型快照、prompt、工具集与 MCP 哈希、embedding、harness、judge、价目表）；版本矩阵可枚举；弃用是有截止日的发布。
- 回滚秒级（移标签 / kill switch），前确认旧快照在、兼容、会话状态可读、索引对齐；有时前向修复更安全。
- 五本 runbook（供应商宕机、成本暴涨、注入 / 外传、越权 / 误操作、质量骤降），每本七段。
- 四类 SLO（可用性、延迟、质量、成本）与错误预算；告警分级带上下文；AI 功能进值班；演练。

**落地顺序**：

1. 列发布清单：十类改动全部版本化、过门禁，禁止在控制台直接改（[第二章](#二什么算发布)）。
2. 钉一切：模型快照、prompt、工具集与 MCP 哈希、embedding 版本、harness、judge、价目表，版本矩阵可查（[第三章](#三钉版本与依赖变更)）。
3. 依赖变更纳入：探针每日跑、订阅通知、登记评估、弃用上日历（[第三章](#三钉版本与依赖变更)）。
4. 每个 AI 功能一个开关（开 / 降级 / 关，按租户与比例），kill switch 上线前存在并演练过（[第四章](#四特性开关与-kill-switch)）。
5. 每次放量前写好放量计划：每档的观察时长、样本量、对照同期生产组的阈值、硬性回滚事件、谁决定晋级，全量后的回滚窗口与交接清单（[「放量的交接规则」一节](#4-放量的交接规则影子--灰度--全量)）。
6. 写回滚前的确认清单，每类事故定好回滚还是前向修复（[第五章](#五回滚)）。
7. 定四类 SLO 与错误预算，告警分级并带上下文，AI 功能进值班，每季度演练（[第六章](#六slo-与值班)）。
8. 写五本 runbook，每本七段（[第七章](#七五本-runbook)）。

## 九、自测

1. 周五控制台改 prompt、周末供应商换快照、周一拒答率翻倍——按本文，哪几项缺失让它变成事故？

   <details markdown="1"><summary>答案</summary>
   1. 控制台改动没有版本化与门禁——不知道改了什么、不能回滚
   2. 用浮动别名没钉快照——供应商变更未被察觉
   3. 没有探针集——周末的变化没告警
   4. 没有版本 diff 时间线——两个变化叠在一起分不清
   5. 没有质量 SLO 告警——周一才靠人发现

   修：十类全部版本化、钉快照、探针每日、版本 diff、质量 SLO 页人。详见[第二章](#二什么算发布)、[第三章](#三钉版本与依赖变更)。
   </details>

2. kill switch 与回滚各在什么情形用？为什么 kill switch 必须在上线前就存在？

   <details markdown="1"><summary>答案</summary>
   回滚：本地发布造成的退化，且旧版本安全可用——指回旧版本。kill switch：供应商宕机、成本暴涨、安全事件、旧版本本身有问题（前向修复）——秒级切降级或关，不依赖旧版本。必须上线前存在：事故时没时间开发，且要有权限的人能立刻操作、演练过——它是 fallback 与降级梯子的最后一级。详见[第四章](#四特性开关与-kill-switch)、[第五章](#五回滚)。
   </details>

3. 供应商宣布某模型 90 天后弃用。按本文这是什么？要做什么？

   <details markdown="1"><summary>答案</summary>
   一次有截止日期的、别人替你做的发布。登记 → 评估（新模型在评测集上的表现、成本、tokenizer 与 API 差异——《模型作为组件》的[《选型》](/model-selection-beyond-leaderboards.html)）→ 排计划（提前一个周期，上日历）→ 新版本过门禁 → 影子 → 灰度 → 全量 → 更新 fallback 链与版本矩阵（给钉旧模型的租户单独迁移）；弃用日前确认没有租户还在旧模型上。详见[第三章](#三钉版本与依赖变更)。
   </details>

4. 一个越权事件：agent 删了客户数据。按第四本 runbook 写出前四步。

   <details markdown="1"><summary>答案</summary>
   1. 止损：kill switch 关涉事功能、停止相关 agent 会话、撤销该会话使用的凭据
   2. 回滚数据：从备份 / git / 提案记录恢复
   3. 诊断：审计链定位会话与步骤，决策点日志看哪条规则放行了、模型为什么决定删（是否"绕过障碍"）、PocketOS 五环自检哪环缺
   4. 处置：执行策略加 `forbidden` / `prompt`、权限档收紧、Guardian 加模式、确认门；按责任矩阵通知法务与客户；五段事后分析产出评测用例。详见[第七章](#七五本-runbook)。
   </details>

5. 质量 SLO 的错误预算耗尽了，团队有一个紧急的功能要发。怎么办？

   <details markdown="1"><summary>答案</summary>
   SRE 的老规则：错误预算耗尽冻结非紧急发布，先修质量（找失败分类里涨的那类、版本 diff、探针）直到预算恢复；真正紧急的功能走重流程（额外审批、影子 + 更小的灰度、更严的门禁）并记录例外。预算的意义就是让"质量"与"上新功能"有一个明确的取舍机制。详见[第六章](#六slo-与值班)。
   </details>

6. prompt v13 在灰度 1% 跑了 3 小时、600 个任务，各项指标都比生产组好一点，产品经理要求直接全量。合理吗？如果同一时间格式失败率是生产组的 3 倍呢？

   <details markdown="1"><summary>答案</summary>
   不合理：样本和时长都没到放量计划的晋级条件（例：24 小时覆盖一个高峰、2,000 个任务），「好一点」在噪声范围内，晋级错一次的代价是全部用户；按计划继续观察，到期后逐档 10% → 50% → 全量。格式失败率 3 倍则应立即回滚：回滚门槛不等样本量，回滚一次灰度只损失几个小时。两种判断都对照同一时间窗的生产组，而不是上周的数据。详见[第四章](#四特性开关与-kill-switch)。
   </details>

[^q0]: 什么算发布：任何改变模型行为或对模型输出处理的东西——prompt（文本、结构、few-shot、模板）、模型（快照、effort、参数）、输出契约（schema、解析、出口）、工具（工具集、描述、schema、MCP server 版本与描述）、检索（分块、embedding、混合、rerank、k、过滤、索引）、上下文管理（阈值、压缩 prompt、复述）、权限与安全（权限档、执行策略、沙箱、guardrails）、harness（运行时版本、卫士、预算）、评测（judge、rubric、评测集——改尺子重量基线）、路由（路由表、fallback 链、分流器）；改动 = 发布，控制台改动禁止。体系：版本化（不可变 + 标签 + 六元组 + 批准人 + 配置即代码）→ 门禁 → 影子（高风险）→ 灰度（开关按比例）→ 全量 → 监控四类 SLO → 告警 → runbook → 回滚 / kill switch；供应商与 MCP 的变更经探针与通知进同一流程。放量的每一档（影子 → 灰度 1% → 10% → 50% → 全量）对照同期生产组看四类 SLO：超阈值或出现越权等硬性事件直接回滚、不等样本量，样本与时长够了才晋级；全量后看错误预算消耗速度、保留回滚窗口，期满按交接清单交给值班。详见[第一章](#一总览)、[第二章](#二什么算发布)、[第四章](#四特性开关与-kill-switch)。

[^q1]: 钉版本：模型用带日期快照不用浮动别名、prompt 版本 / 哈希、工具集版本与 MCP server 版本 + 描述 / schema 哈希、embedding 与索引版本、harness 版本、judge 快照 + rubric 版本、带日期价目表；版本矩阵（租户 × prompt × 模型 × 工具集）可枚举且在评测覆盖内。依赖变更是别人替你做的发布：探针集每日（模型指纹）、订阅 changelog / 弃用 / 状态页 / MCP release、登记与评估、决定（跟进 / 钉旧版 / 迁移 / 改 fallback），走同一门禁与灰度；弃用是有截止日的发布，上日历提前一周期迁。开关：每个 AI 功能一个，三态（开 / 降级到非模型路径或保守配置 / 关有提示），按租户、用户比例、环境生效，灰度即对 1% 开新版本；层次分功能级、能力级（某工具、某检索路、judge 抽样）、版本级（标签）。kill switch：秒级切降级或关，不经发布流程、有权限的值班能操作，用于供应商宕机、成本暴涨、安全事件、质量骤降，是 fallback 与降级梯子的最后一级，上线前必须存在并演练。详见[第三章](#三钉版本与依赖变更)、[第四章](#四特性开关与-kill-switch)。

[^q2]: SLO 四类：可用性（含 fallback 后成功率）、延迟（TTFT / 总时长 p95）、质量（评测分、在线 judge、拒答率、格式失败率、负反馈率）、成本（每任务 p95、每功能日消耗）；各有错误预算，耗尽冻结非紧急发布。告警分页人 / 看面板，带功能 / 租户 / 版本 / 最近发布 / runbook 链接。AI 功能进值班轮转，值班手册 = runbook + kill switch 权限位置 + 联系人，季度演练（关开关、切 fallback、回滚）。五本 runbook 各七段（触发、止损、诊断、处置、恢复、事后、联系人）：供应商宕机（fallback 链自动切、方向性、kill switch 降级、用户提示；诊断范围与熔断；恢复后逐步切回）；成本暴涨（> 3× 基线；降级梯子；自动归因 + 版本 diff + 长尾画像 + 命中率；回滚或修卫士；逐级恢复）；注入 / 外传（异常动作检测；kill switch 关涉事功能或 server + 撤销凭据；trace 找来源与影响范围与哪层没拦；补层、样本进红队集、按矩阵通知法务客户）；越权 / 误操作（沙箱拒绝骤升或报告；kill switch + 停会话 + 回滚数据；审计链与决策点定位、五环自检；执行策略 / 权限档 / Guardian / 确认门）；质量骤降（在线 judge / 拒答 / 格式 / 负反馈超预算或探针漂移；回滚或切旧快照；版本 diff、三个数字、失败分类；修 + 门禁 + 灰度）。详见[第六章](#六slo-与值班)、[第七章](#七五本-runbook)。
