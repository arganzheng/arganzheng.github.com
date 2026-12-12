---
layout: post
series: agent-and-harness
title: "工具、Agent 与 harness（01）：最小 agent 循环的解剖——从 40 行到生产级"
subtitle: "Anatomy of the Agent Loop: From 40 Lines to Production"
tags: [AI, LLM, AI-Application, Agent, Harness, Coding Agent]
catalog: true
---

agent 的核心机制不复杂：模型看上下文，决定调用什么工具，应用执行，把结果放回上下文，模型再决定——直到它给出最终回答。用任何一家的 API 写这个循环不超过 40 行。复杂的是把这个循环做**可靠**：它什么时候停、跑飞了谁拦、一步失败了怎么办、几十步之后上下文怎么办、每一步的状态放在哪、哪些动作要问人。这些问题的答案加起来就是 harness——本系列九篇的内容。这一篇先把循环本身解剖清楚，然后看两个生产实现——OpenAI Codex 的三层循环与 DeepSeek Harness 的日志驱动循环——各在最小循环之上加了什么。

**不是所有多步任务都需要循环**。Anthropic 2024 年 12 月的《Building effective agents》把"工作流"（代码预先定义步骤与分支，模型只在每步里工作）与"agent"（模型自己决定步骤）分开，并建议能用工作流就不用 agent——前者可预测、可测试、便宜。循环是给"步骤事先不知道"的任务的。

本篇要回答的核心问题是：

> **agent 循环的最小形态是什么，它在哪些地方会失控？[^q0] Codex 与 DeepSeek Harness 的循环各分几层、每层管什么？[^q1] 什么任务该用循环、什么任务该用工作流？[^q2]**

## 一、总览

本篇按**先拆循环、再看实现、最后问该不该用循环**来组织。第二章沿最小循环的五段逐段找失控点，并给出四个卫士和三个出口；第三、四章是两个生产实现，看它们各在最小循环之上加了什么：Codex 把循环分成三层，DeepSeek Harness 让循环由日志驱动；第五章回到前提，判断一个任务该用工作流还是 agent；第六章把第一章的伪代码和第二章的各段、卫士拼成一个能跑的五十行程序。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先拆最小循环的五段与卫士，再看 Codex 和 DeepSeek Harness 两个生产实现各加了什么，然后判断什么任务该用循环，最后把循环写成能跑的五十行
flowchart TB
    C2["<b>循环的每一段（第二章）</b><br/>• 组装、调模型、解析、权限与执行、写回<br/>• 三个出口与四个卫士"]
    subgraph IMPL["两个生产实现（第三、四章）"]
        direction TB
        C3["<b>Codex 的三层循环（第三章）</b><br/>• submission_loop 管会话生命周期<br/>• turn loop 管一次用户输入<br/>• 工具编排器：审批、沙箱、重试"]
        C4["<b>DeepSeek Harness 的日志驱动循环（第四章）</b><br/>• append-only 会话日志是唯一事实来源<br/>• 历史从日志派生：模型可见 ⟺ 已记录"]
        C3 -->|"状态放在对象里，还是放在日志里"| C4
    end
    C5["<b>工作流还是 agent（第五章）</b><br/>• 步骤能否事先写出<br/>• 工作流里嵌一段带卫士的循环"]
    C6["<b>动手：五十行的最小 agent 循环（第六章）</b><br/>• 一个只读工具、四个卫士、一个出口<br/>• 给每个终止条件写测试"]
    C2 -->|"最小循环之上，生产实现加了什么"| C3
    C4 -->|"循环有成本，什么任务才值得用"| C5
    C5 -->|"该用循环的那一段，写成能跑的代码"| C6
    classDef base fill:#e3f2fd,stroke:#1565c0;
    classDef impl fill:#e8f5e9,stroke:#2e7d32;
    classDef choose fill:#fff3e0,stroke:#ef6c00;
    classDef lab fill:#f3e5f5,stroke:#7b1fa2;
    class C2 base;
    class C3,C4 impl;
    class C5 choose;
    class C6 lab;
```

**说明**：

- **循环的每一段**：组装上下文、调模型、解析输出、权限与执行、写回，每一段各有失控点；四个卫士和三个出口是最小循环与能上生产的循环之间的差别（[第二章](#二循环的每一段)）。
- **Codex 的三层循环**：最外层 `submission_loop` 活到会话结束，中间的 turn loop 由一次用户输入触发，最里层的工具编排器决定审批、沙箱和沙箱拒绝后是否重试（[第三章](#三codex-的三层循环)）。
- **DeepSeek Harness 的日志驱动循环**：同样的循环，状态放在 append-only 的会话日志里，历史每一步从日志派生，resume / fork / replay 因此一致（[第四章](#四deepseek-harness-的日志驱动循环)）。
- **工作流还是 agent**：步骤能事先写出、每步输入输出清楚、失败能在代码里处理，就用工作流；只有步骤事先不知道的那一段放循环（[第五章](#五工作流还是-agent)）。
- **动手：五十行的最小 agent 循环**：把伪代码补成只用标准库的五十行，再用本地替身给每个终止条件写测试（[第六章](#六动手五十行的最小-agent-循环)）。

### 1. 最小循环

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：agent 循环的五段、四个卫士与三个出口
flowchart TB
    A["<b>① 组装上下文</b><br/>七层拼成一次请求，历史只追加"] --> B["<b>② 调模型</b><br/>• 流式<br/>• 带工具定义<br/>• 有超时"]
    B --> C{"③ 解析输出"}
    C -- "最终回答" --> END1["出口一：正常结束"]
    C -- "tool_call（模型的「决定」）" --> D["<b>④ 权限 → 沙箱里执行</b><br/>要问人的先问人"]
    D --> E["<b>⑤ 写回</b><br/>每个 call_id 一条结果，错误也是结果"] --> A
    G["<b>四个卫士</b><br/>• 步数 / token / 美元 / 时间预算<br/>• 重复调用与连续失败检测"] -. 每一圈都检查 .-> A
    G -- "预算耗尽" --> END2["出口二：交付部分结果 + 未完成清单"]
    G -- "卫士触发" --> END3["出口三：降级给人"]
    style END2 fill:#fff3e0,stroke:#c98a00
    style END3 fill:#fde8e8,stroke:#c0392b

```


```text title="最小 agent 循环（伪代码）"
loop(task):
    ctx = [system, tools, task]
    for step in 1..MAX_STEPS:                       # 卫士 ①：步数
        resp = model(ctx)                           # 一次调用（《模型作为组件》的《API 契约（一）》）
        ctx.append(resp.message)                    # 含 thinking 块（《模型作为组件》的《API 契约（二）》）
        if no resp.tool_calls: return resp.text     # 终止条件 A：模型说完了
        for call in resp.tool_calls:                # 可并行
            if is_repeat(call, ctx): warn(ctx)       # 卫士 ②：重复调用
            if not permitted(call): result = deny(call)   # 权限（《权限、沙箱与安全边界》）
            else: result = run(call, timeout=T)     # 卫士 ③：单次超时；沙箱（《权限、沙箱与安全边界》）
            ctx.append(tool_result(call.id, result))       # 配对（《模型作为组件》的《API 契约（一）》）
        if tokens(ctx) > BUDGET: compact(ctx)       # 卫士 ④：预算；压缩（《长任务的上下文管理与子 agent》）
    return partial(ctx)                             # 终止条件 B：预算耗尽，交付部分结果
```

四个卫士与两个终止条件是最小循环与"能上生产的循环"之间的第一道差别。没有它们，一个找不到答案的 agent 会无限换词重试（《检索与知识接入》的[《从流水线到 agentic retrieval》](/from-rag-pipelines-to-agentic-retrieval.html)），一个卡住的工具会让整个会话挂死，一个长任务会在第 50 步撞上下文上限（《Prompt 与上下文工程》的[《上下文的解剖》](/anatomy-of-the-context-window.html)）。

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、循环的每一段](#二循环的每一段) | 循环的每一段与它的失控点 |
| [三、Codex 的三层循环](#三codex-的三层循环) | `submission_loop`：会话的生命周期、turn loop：一次用户输入触发、工具编排器 |
| [四、DeepSeek Harness 的日志驱动循环](#四deepseek-harness-的日志驱动循环) | DeepSeek Harness 的日志驱动循环 |
| [五、工作流还是 agent](#五工作流还是-agent) | 工作流 vs agent 的选择 |
| [六、动手：五十行的最小 agent 循环](#六动手五十行的最小-agent-循环) | 只用标准库的五十行循环、运行方式、给每个终止条件写测试 |
| [七、本文小结](#七本文小结) | 要点回顾、落地顺序 |
| [八、自测](#八自测) | 5 道题 |

Table: 本文的章节安排

## 二、循环的每一段

### 1. 组装上下文

《Prompt 与上下文工程》的七层在这里被拼成一次请求。循环特有的部分：**只追加**（历史不修改，否则缓存与推理状态都坏——《模型作为组件》的[《API 契约（二）》](/reasoning-models-as-components-thinking-effort-and-state.html)、《Prompt 与上下文工程》的[《prompt caching 与上下文的排列》](/prompt-caching-and-context-layout.html)）、**工具返回的截断与卸载**（《Prompt 与上下文工程》的[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)）、**当前目标的复述**（[《长任务的上下文管理与子 agent》](/long-horizon-context-management-and-subagents.html)）。失控点：动态内容混进前缀让每一步都是缓存写入；工具返回不截断让上下文在十几步内爆掉。

### 2. 调模型

一次《模型作为组件》的[《API 契约（一）》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)的调用：流式、带工具定义、带 effort（《模型作为组件》的[《API 契约（二）》](/reasoning-models-as-components-thinking-effort-and-state.html)）。失控点：

- 没有超时（一次调用挂住整个循环）；
- 重试策略不区分错误类型（《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)）；
- 每步都用最高 effort（成本与 TTFT，《模型作为组件》的[《API 契约（二）》](/reasoning-models-as-components-thinking-effort-and-state.html)的按步选档）。

### 3. 解析输出

模型返回文本、工具调用、或两者。**工具调用是模型的"决定"，不是执行**——这是《模型作为组件》的[《API 契约（一）》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)的协议：`call_id`、`name`、`arguments`。失控点：参数不是合法 JSON（strict 工具 schema 解决）、调用了不存在的工具（把错误作为结果送回让它改）、同一步返回了互相矛盾的多个调用。

### 4. 权限与执行

每个调用先过权限（能不能做、要不要问人），再在沙箱里执行（两步都见[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)），并行的调用并行执行（Codex 的 `tools/parallel.rs`），每个有独立超时。失控点集中在这里，PocketOS 的五环全在这一段（《模型作为组件》的[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)）。

### 5. 写回

每个 `call_id` 对应一条结果，缺一个就 400；错误也是结果（`is_error`）；大结果卸载留引用。失控点：漏配对；结果里带了注入文字（工具返回是不可信输入——《模型作为组件》的[《API 契约（一）》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)、《生产化与运营》）。

### 6. 终止

三种出口：

1. 模型给出最终回答（正常）；
2. 预算耗尽（步数、token、美元、时间任一）——交付部分结果并说明；
3. 卫士触发（重复调用超过阈值、连续失败）——降级给人。

**没有第二、三种出口的循环不能上生产**。

### 7. 卫士

| 卫士 | 检测 | 动作 | 生产实现 |
|---|---|---|---|
| 步数上限 | step > N | 交付部分结果 | 所有 harness 都有 |
| token / 美元预算 | 累计 usage > B | 同上 | Codex 的 `compact_token_budget`、`get_context_remaining` 工具让模型自己看剩余 |
| 重复调用 | 与最近 k 步完全相同的工具 + 参数 | 提醒模型换方法或结束 | DeepSeek Harness `guard/repeat-tool-reminder`（咨询式：提醒而不强制） |
| 单次工具超时 | 工具运行 > T | 杀掉、把超时作为结果送回 | DeepSeek Harness `guard` 的单次工具超时策略；Codex 的 exec 超时 |
| 连续失败 | 连续 k 次工具错误 | 降级 | 应用侧 |
| 无进展 | 上下文增长但目标状态不变 | 提醒或降级 | 复述机制辅助判断（[《长任务的上下文管理与子 agent》](/long-horizon-context-management-and-subagents.html)） |

Table: 循环的卫士及其生产实现

卫士的阈值（N、B、k、T）写进配置，不写死在代码里；每次触发都记进 trace。各卫士的触发频率是 agent 健康度的指标（[《可靠性、评测与运营 agent》](/agent-reliability-evaluation-and-operations.html)）。

```mermaid
%% 图：一个没有卫士的循环三种死法——找不到答案时无限换词搜索（重复调用 / 步数）、一个工具永不返回让整个会话挂死（单次超时）、每步都有新返回让上下文与费用无限增长（token / 美元预算）；每种死法对应一个卫士
flowchart LR
    subgraph D1["死法①：无限换词"]
        direction TB
        A1["search 'payment'：无结果"] --> A2["search 'pay'：无结果"] --> A3["search 'payments'：无结果"] --> A4["…第 200 步"]
    end
    subgraph D2["死法②：挂死"]
        direction TB
        B1["run 'npm test'"] --> B2["等待网络… 10 分钟… 1 小时…"] --> B3["整个会话卡住"]
    end
    subgraph D3["死法③：爆预算"]
        direction TB
        C1["每步读一个 5K 的文件"] --> C2["第 40 步：上下文 200K"] --> C3["每步 2 美元 × 越来越多步"]
    end
    D1 -.- G1["<b>卫士：重复调用检测 + 步数上限</b><br/>→ 提醒换方法或交付部分结果"]
    D2 -.- G2["<b>卫士：单次工具超时</b><br/>→ 杀掉、把超时作为结果送回"]
    D3 -.- G3["<b>卫士：token / 美元预算</b><br/>→ 压缩或交付部分结果"]
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    class A1,A2,A3,A4,B1,B2,B3,C1,C2,C3 bad
    class G1,G2,G3 ok
```

## 三、Codex 的三层循环

Codex CLI 的 `codex-rs` 是一个一百多个 crate 的 Rust 工作区，`core` 是重心——agent 循环状态机、配置、模型客户端、沙箱管理器都在里面。循环分三层：

### 1. `submission_loop`：会话的生命周期

最外层的无限循环，从提交通道接收 `Op`（用户输入、审批决定、中断、关闭……）并分发。它活到会话结束（`Op::Shutdown`）。客户端面（TUI、`exec` 无头模式、`app-server` 的 JSON-RPC / WebSocket 服务）与运行循环的会话之间是一对**操作 / 事件通道**：客户端发操作、会话推事件（`SessionConfigured`、`ExecApprovalRequest`、流式增量……）。这个设计让同一个核心服务多种 UI——[《源码级对照》](/coding-agent-harness-comparison-codex-deepseek-harness-claude-code.html)会讲它与 DeepSeek Harness 的 profile 机制的对应。

### 2. turn loop：一次用户输入触发

收到 `Op::UserInput` 后：组装 prompt（系统指令、`AGENTS.md`——`core/src/agents_md.rs`、工具定义、对话历史），调 Responses API（《模型作为组件》的[《API 契约（一）》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)：Codex 只对接 Responses，reasoning item 跨轮保留），处理返回的输出项——文本推给客户端，工具调用交给第三层，直到模型不再返回工具调用。压缩在这一层的边界触发（《Prompt 与上下文工程》的[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)讲过：轮前检查 + 长工具链的循环边界，`core/src/compact.rs` 一族）。

### 3. 工具编排器

`core/src/tools/orchestrator.rs` 是每个工具调用的路径，源码注释里写的顺序是：

1. **审批**：按 `AskForApproval` 策略（`untrusted`——未信任项目里的命令除非有显式规则允许否则都要审批；`on-request`——默认，模型决定何时问；细粒度控制；`never`）与 `execpolicy` 规则（[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)）决定是否向会话请求审批，请求经事件通道到 UI，等用户；可选的 Guardian 审查——一个模型审另一个模型的高风险调用。
2. **首次尝试，在选定的沙箱下**：`SandboxManager` 按权限档、工具的沙箱偏好、平台、是否有托管网络选初始沙箱（Seatbelt / bubblewrap + Landlock / Windows）。
3. **成功则返回**；**被沙箱拒绝**则看策略：`never` 与 `on-request` 下不会去掉沙箱重试，只返回一条保留原始输出的简洁拒绝说明；允许升级的策略下请求（新的）审批后**第二次尝试**不带沙箱——"严格自动审查的审批只覆盖沙箱内的尝试，去掉沙箱重试需要新的 Guardian 审查"。

工具本身经 `tools/registry.rs` 注册、`tools/router.rs` 路由、`tools/parallel.rs` 并行；处理器在 `tools/handlers/`（shell、`apply_patch`、`plan`、`request_user_input`、`tool_search`、`multi_agents`、MCP、`view_image`……）。这一层是"权限范围是错误上限"原则的代码形态：任何工具调用都要先过审批再过沙箱，沙箱拒绝不自动升级。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：Codex 的三层循环——最外层 submission_loop 活到会话结束，经操作 / 事件通道连 TUI / exec / app-server；每个用户输入触发一个 turn loop：组装 prompt、调 Responses API、处理输出项直到模型不再返回工具调用，边界处压缩；每个工具调用走编排器：审批 → 选沙箱首次尝试 → 沙箱拒绝时按策略决定是否审批后无沙箱重试
flowchart TB
    subgraph L1["第一层 submission_loop：会话的生命周期"]
        direction LR
        UI["TUI / exec / app-server"] -->|"Op：用户输入 · 审批决定 · 中断"| SUB["分发 Op"]
        SUB -->|"事件：流式增量 · 审批请求 · 状态"| UI
    end
    subgraph L2["第二层 turn loop：一次用户输入"]
        direction LR
        T1["组装：系统指令 · AGENTS.md · 工具 · 历史"] --> T2["<b>调 Responses API</b><br/>reasoning item 跨轮保留"] --> T3{"有工具调用？"}
        T3 -->|"否"| T4["turn 结束（边界处可压缩）"]
        T3 -->|"是"| L3
    end
    subgraph L3["第三层 工具编排器 orchestrator.rs"]
        direction LR
        O1["<b>① 审批</b><br/>• AskForApproval 策略 + execpolicy<br/>• 可选 Guardian 模型审查"] --> O2["② 在选定的沙箱里首次尝试"]
        O2 -->|"成功"| O3["返回结果"]
        O2 -->|"沙箱拒绝"| O4{"策略允许升级？"}
        O4 -->|"never / on-request：不"| O5["返回拒绝说明"]
        O4 -->|"是：新审批"| O6["第二次尝试，无沙箱"]
    end
    SUB -->|"Op::UserInput"| L2
    L3 -->|"结果写回历史"| T2
    classDef l1 fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef l2 fill:#fff7e0,stroke:#c98a00,color:#222
    classDef l3 fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class UI,SUB l1
    class T1,T2,T3,T4 l2
    class O1,O2,O3,O4,O6 l3
    class O5 bad
```

## 四、DeepSeek Harness 的日志驱动循环

DeepSeek Harness（`dsh`）是 TypeScript 单体仓库，近三百个 `@deepseek-ai/dsh-*` 包，全部是 Cordis 插件——包括循环本身。`packages/core` 是每个组合都要启动的六个包：

| 包 | 拥有什么 |
|---|---|
| `session/` | append-only 的 `SessionEvent` 日志与内存存储——**唯一事实来源** |
| `system-prompt/` | prompt 段与工具 schema 的组装 |
| `tools/` | 作用域工具注册表与带守卫的执行管线 |
| `agent/` | `Agent` 接口、活动注册表、发起者作用域、`agent/*` 事件词表 |
| `agent-loop/` | 实现 `Agent` 契约的具体驱动 |
| `scope/` | 作用域注册的原语 |

Table: DeepSeek Harness core 各包的职责

一个 turn 的路径（架构文档的原话改述）：`agent-loop` 的驱动**领取**一个排队的 prompt → 在会话日志上**开一个 turn** → 经 `system-prompt` 组装请求前缀、**从日志派生**历史 → 经 LLM 接缝流式调模型 → 经工具注册表分发工具调用 → **把每个模型可见的事实追加回日志**，下一步再从日志派生。

与 Codex 的差别在于**状态在哪**：Codex 的会话对象持有历史，日志（rollout）是它的持久化；DeepSeek Harness 反过来——日志是状态，历史是从日志**派生**的视图。这带来一条它写进仓库规范的不变量："**模型可见 ⟺ 已记录**：任何进入模型请求的东西都必须能从会话日志重建；一个新的模型可见输入需要一个会话事件。"[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)讲这条不变量对 resume / fork / replay 意味着什么。

> [!NOTE] 后端经验参照：日志驱动循环之于事件溯源
> DeepSeek Harness 的做法就是后端熟悉的事件溯源（event sourcing）：append-only 的事件日志是唯一事实来源，「历史」是从日志算出来的投影，resume / fork 相当于从某个位置重建状态。对不上的地方：后端的投影函数是确定的，同一份日志总能算出同一状态；agent 日志里记的是模型的输出，重建时只能复用已记录的结果，不能重调模型再指望得到同样的事件——所以「模型可见的输入必须先成为事件」比普通事件溯源的要求更严。

```mermaid
%% 图：状态在哪——Codex 的会话对象持有历史，rollout 日志是它的持久化；DeepSeek Harness 反过来：append-only 的会话日志是唯一事实来源，历史是每一步从日志派生的视图，「模型可见 ⟺ 已记录」——任何进入模型请求的东西都必须能从日志重建
flowchart TB
    subgraph CX["Codex：对象持有状态"]
        direction LR
        C1["<b>会话对象</b><br/>历史在内存里"] -->|"持久化"| C2["rollout 日志"]
        C1 --> C3["组装请求"]
    end
    subgraph DS["DeepSeek Harness：日志即状态"]
        direction LR
        D1["<b>append-only 会话日志</b><br/>SessionEvent 唯一事实来源"] -->|"派生"| D2["历史视图"]
        D2 --> D3["组装请求"]
        D3 -->|"模型输出 · 工具结果 · 审批 · 压缩摘要<br/>每个模型可见的事实追加回日志"| D1
    end
    CX ~~~ DS
    DS -.- INV["<b>不变量：模型可见 ⟺ 已记录</b><br/>→ resume / fork / replay 都是重放同一条日志（见《agent 运行时》）"]
    classDef c fill:#fff7e0,stroke:#c98a00,color:#222
    classDef d fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef n fill:#eef6ff,stroke:#5b8fd6,color:#222
    class C1,C2,C3 c
    class D1,D2,D3 d
    class INV n
```

循环之外的"一切皆插件"：模型适配器、工具、沙箱、审批策略、压缩、子 agent、UI 都是可从配置替换的插件；`guard` 包组的两个卫士也是——不想要重复调用提醒可以卸掉。四种**模式**是不同的插件组合：Standard（全部工具）、Code（工具经 Code Mode SDK 暴露，模型写一个 TypeScript 程序组合多步——见[《工具调用与 MCP》](/tool-calling-mcp-tool-search-and-programmatic-tool-calling.html)）、Minimal（只留一个持久 shell，用于在最小环境里公平比较模型）、Creator（检视运行时、在内存里测插件、组合新模式）。

## 五、工作流还是 agent

### 1. 区分

| | 工作流 | agent |
|---|---|---|
| 谁决定步骤 | 代码：预定义的顺序与分支 | 模型：每步决定下一步 |
| 模型的角色 | 每步里的一次调用（分类、抽取、生成） | 循环的驾驶员 |
| 可预测性 | 高：步数、成本、延迟固定 | 低：按分布看 |
| 适合 | 步骤事先知道的任务：审核流程、报告生成、批处理 | 步骤事先不知道的任务：调试、研究、开放式修改 |
| 失控风险 | 低 | 需要四个卫士 |
| 代表 | prompt 链、路由、并行（Anthropic 的五种工作流模式） | coding agent、深度研究 |

Table: 工作流与 agent 的区分

### 2. 判据

问三个问题：步骤能不能事先写出来？每步的输入输出能不能定义清楚？失败了能不能在代码里处理？三个都能，用工作流——它便宜、可测、可预测。有一个不能，那一段用循环，其余仍用工作流。多数生产系统是**工作流里嵌一段 agent**：固定的入口与出口，中间一个有卫士的循环。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：工作流里嵌一段 agent——「读文档 → 抽字段 → 校验 → 入库」这类步骤事先知道的流程用代码写死；只有「校验失败时找出原因并修正」这一段步骤事先不知道，才放一个有四个卫士的循环；固定的入口与出口让不定的成本只花在那一段
flowchart TB
    W1["<b>① 读文档</b><br/>（工作流）"] --> W2["<b>② 模型抽字段</b><br/>（工作流：一次调用）"] --> W3{"③ 校验"}
    W3 -->|"过"| W4["<b>④ 入库</b><br/>（工作流）"]
    W3 -->|"不过"| AG["<b>agent 循环</b><br/>• 找出为什么不过、改正<br/>• 四个卫士<br/>• 两个出口<br/>• 步数 ≤ 10"]
    AG -->|"修好 → 回校验"| W3
    AG -->|"预算耗尽 / 卫士触发"| H["转人工（第二出口）"]
    classDef wf fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef ag fill:#fff7e0,stroke:#c98a00,color:#222
    classDef dec fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef h fill:#fdecea,stroke:#c0392b,color:#222
    class W1,W2,W4 wf
    class W3 dec
    class AG ag
    class H h
```

### 3. 常见的过度设计

把一个"读文档 → 抽字段 → 校验 → 入库"的流程做成 agent，让模型决定每一步——成本高、不可预测、且多数时候它决定的顺序就是你本来会写的顺序。反过来的错误更少见：把真正开放的任务硬写成工作流，结果分支爆炸。

## 六、动手：五十行的最小 agent 循环

[第一章](#一总览)的伪代码加上[第二章](#二循环的每一段)各段的处理，补全成可运行的版本是下面五十行：一个只读工具、四个卫士（步数、token 预算、重复调用、单次超时）、一个出口。只用标准库，不用框架，走 OpenAI 兼容的 `/chat/completions`，地址、key、模型名从环境变量读：

```python title="最小 agent 循环：一个工具、四个卫士、一个出口"
import json
import os
import pathlib
import urllib.request

BASE, KEY, MODEL = os.environ["OPENAI_BASE_URL"], os.environ["OPENAI_API_KEY"], os.environ["MODEL"]
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "读取当前目录下的一个文本文件",
    "parameters": {"type": "object", "required": ["path"],
                   "properties": {"path": {"type": "string"}}}}}]


def chat(messages: list) -> dict:
    body = json.dumps({"model": MODEL, "messages": messages, "tools": TOOLS}).encode()
    headers = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    request = urllib.request.Request(BASE + "/chat/completions", body, headers)
    with urllib.request.urlopen(request, timeout=60) as response:      # 卫士：单次调用超时
        return json.load(response)


def run_tool(name: str, args: dict) -> str:
    if name != "read_file":
        return f"错误：没有工具 {name}"
    path = pathlib.Path(args["path"])
    if path.is_absolute() or ".." in path.parts:                       # 只许读当前目录以内
        return "错误：只能读当前目录下的文件"
    return path.read_text(encoding="utf-8")[:4000]                     # 工具返回截断，别撑爆上下文


def agent(task: str, max_steps: int = 8, token_budget: int = 50_000) -> str:
    messages, seen, used = [{"role": "user", "content": task}], set(), 0
    for _ in range(max_steps):                                         # 卫士：步数上限
        reply = chat(messages)
        used += reply["usage"]["total_tokens"]
        message = reply["choices"][0]["message"]
        messages.append(message)
        if not message.get("tool_calls"):                              # 出口：模型不再要工具
            return message["content"]
        if used > token_budget:                                        # 卫士：token 预算
            return "停止：超出 token 预算"
        for call in message["tool_calls"]:
            signature = (call["function"]["name"], call["function"]["arguments"])
            if signature in seen:                                      # 卫士：重复调用
                result = "错误：这个调用已经执行过，请换一种做法或直接回答"
            else:
                seen.add(signature)
                arguments = json.loads(call["function"]["arguments"])
                result = run_tool(call["function"]["name"], arguments)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return "停止：达到步数上限"


if __name__ == "__main__":
    print(agent("读一下 README.md，用一句话说这个项目是做什么的。"))
```

这一段需要 API key，**本文没有附它对真实模型的运行输出**；循环本身用一个按固定脚本返回的本地替身验证过：重复调用会被挡回、超预算会停、`..` 路径会被拒。运行方式：设好 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`MODEL` 三个环境变量，在一个有 `README.md` 的目录里执行，让它跑一个要读几个文件的多步任务。

本地替身就是测试的做法：把 `chat` 换成按脚本返回固定回复的函数，给每个终止条件各写一个测试——模型正常结束、步数耗尽、预算耗尽、重复调用触发；往上加连续失败检测时也补一个。每个都要能触发，并且交付部分结果而不是抛异常。

## 七、本文小结

- 最小循环 40 行：组装 → 调模型 → 无工具调用则结束 → 权限 → 执行 → 写回 → 预算检查；加四个卫士（步数、预算、重复调用、单次超时）与两个额外出口（预算耗尽交付部分结果、卫士触发降级）才能上生产。
- 每一段的失控点：前缀混入动态内容、返回不截断、调用无超时、参数非法、漏配对、注入、没有第二出口。
- Codex 三层：`submission_loop`（会话生命周期，操作 / 事件通道连 TUI / exec / app-server）→ turn loop（组装、调 Responses API、处理输出项、边界处压缩）→ 工具编排器（审批 → 选沙箱首次尝试 → 沙箱拒绝时按策略决定是否审批后无沙箱重试，`never` / `on-request` 不重试）。
- DeepSeek Harness：日志驱动——领取 prompt → 开 turn → 从 append-only 会话日志派生历史 → 流式 → 经注册表分发 → 追加；"模型可见 ⟺ 已记录"；一切皆插件（含循环与卫士）；四种模式是插件组合。
- 工作流 vs agent：步骤能事先写出来就用工作流；多数系统是工作流里嵌一段带卫士的循环。

**落地顺序**：

1. 不用框架，手写一次带四个卫士与两个终止条件的循环，用真实 API 跑一个多步任务（[第六章](#六动手五十行的最小-agent-循环)）。
2. 读一遍生产循环：Codex 的 `core/src/tools/orchestrator.rs`（审批 → 沙箱 → 重试）或 DeepSeek Harness `packages/core/agent-loop` 的 README（领取 → 开 turn → 派生 → 流式 → 分发 → 追加）（[第三章](#三codex-的三层循环)、[第四章](#四deepseek-harness-的日志驱动循环)）。
3. 用本地替身给每个终止条件写测试（[第六章](#六动手五十行的最小-agent-循环)）。
4. 先用三个问题判断要不要循环，能写成工作流的部分不用 agent（[第五章](#五工作流还是-agent)）。
5. 卫士阈值上配置，trace 里记每次触发（[第二章](#二循环的每一段)）。

## 八、自测

1. 一个循环只有"模型不再返回工具调用"这一个出口。列出三种它会永远跑下去或挂死的情形，各对应哪个卫士。

   <details markdown="1"><summary>答案</summary>
   1. 找不到答案时不断换词重试同类搜索——重复调用检测 / 步数上限；
   2. 一个工具（如等待网络的命令）永不返回——单次工具超时；
   3. 每步都有新的工具返回、上下文与费用无限增长——token / 美元预算。

   缺任何一个都不能上生产。详见[第二章](#二循环的每一段)。
   </details>

2. Codex 的工具编排器在沙箱拒绝一个命令后，什么情况下会去掉沙箱重试？什么情况下不会？为什么"严格自动审查的审批只覆盖沙箱内的尝试"？

   <details markdown="1"><summary>答案</summary>
   `AskForApproval` 为 `never` 或 `on-request` 时不重试，只返回保留原始输出的拒绝说明；允许升级的策略下要先请求新的审批（含新的 Guardian 审查）再无沙箱重试。因为审批的对象是"在沙箱里执行这条命令"，去掉沙箱是另一个风险等级的动作，不能沿用之前的批准。详见[第三章](#三codex-的三层循环)。
   </details>

3. "模型可见 ⟺ 已记录"这条不变量在 DeepSeek Harness 里意味着历史是怎么来的？它与 Codex 的状态模型有什么差别？

   <details markdown="1"><summary>答案</summary>
   历史不是一个被持有的对象，而是每一步从 append-only 会话日志派生的视图；任何要进模型请求的新输入都必须先成为一个会话事件。Codex 的会话对象持有历史、日志是它的持久化；DeepSeek Harness 把日志当作状态本身。后者让 resume / fork / replay 天然一致（[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)）。详见[第四章](#四deepseek-harness-的日志驱动循环)。
   </details>

4. 一个"审核报销单"的任务：读单据 → 抽字段 → 查政策 → 判断 → 写结论。该用工作流还是 agent？哪一步可能需要循环？

   <details markdown="1"><summary>答案</summary>
   主体是工作流——五步事先知道、每步输入输出清楚、失败可在代码里处理（抽取失败转人工）。可能需要循环的只有"查政策"：单据情形复杂时要多轮检索与追问（《检索与知识接入》的[《从流水线到 agentic retrieval》](/from-rag-pipelines-to-agentic-retrieval.html)的 agentic retrieval），在这一步嵌一个有步数上限的小循环，其余保持固定。详见[第五章](#五工作流还是-agent)。
   </details>

5. DeepSeek Harness 的重复调用提醒是"咨询式"的——提醒模型而不强制终止。这样设计的理由是什么？什么情况下你会改成强制？

   <details markdown="1"><summary>答案</summary>
   有时重复同一调用是合理的（轮询一个状态、重试一次瞬时失败），强制终止会误杀；提醒把判断留给模型，成本低。改成强制的情形：重复超过一个较高阈值（如同一调用 5 次以上）、或该工具有副作用（重复写入）、或预算接近耗尽——此时降级给人比再让模型判断更安全。卫士是插件，可以替换。详见[第二章](#二循环的每一段)、[第四章](#四deepseek-harness-的日志驱动循环)。
   </details>

[^q0]: 最小形态：组装上下文 → 调模型 → 若无工具调用则返回文本 → 对每个调用过权限、在沙箱里执行（并行、各有超时）→ 按 `call_id` 写回结果（错误也是结果）→ 检查预算与压缩 → 再来。失控点：只有"模型说完"一个出口（找不到答案时无限换词、工具挂住、上下文与费用无限增长）；前缀混入动态内容毁缓存；工具返回不截断爆上下文；参数非法或调用不存在的工具；漏配对 400；工具返回带注入。生产循环加四个卫士——步数上限、token / 美元预算、重复调用检测（DeepSeek Harness 的 `guard/repeat-tool-reminder`）、单次工具超时——与两个额外出口：预算耗尽交付部分结果、卫士触发降级给人。详见[第一章](#一总览)、[第二章](#二循环的每一段)。

[^q1]: Codex（`codex-rs`，Rust）三层：`submission_loop` 管会话生命周期，从提交通道接收 `Op` 并分发，与 TUI / exec / app-server 之间是操作 / 事件通道；turn loop 由一次用户输入触发，组装 prompt（含 `AGENTS.md`）、调 Responses API、处理输出项，在边界处压缩；工具编排器（`tools/orchestrator.rs`）对每个调用：按 `AskForApproval`（`untrusted` / `on-request` 默认 / 细粒度 / `never`）与 `execpolicy` 决定是否审批（可选 Guardian 审查）→ 在 `SandboxManager` 选的沙箱下首次尝试 → 被拒时 `never` / `on-request` 不重试，允许升级的策略要新审批后才无沙箱重试。DeepSeek Harness（TypeScript，Cordis 插件）：`agent-loop` 领取 prompt → 在 `session` 的 append-only 日志上开 turn → 经 `system-prompt` 组装、从日志派生历史 → 流式调模型 → 经 `tools` 注册表分发 → 追加事实回日志；日志是状态、历史是派生视图，不变量"模型可见 ⟺ 已记录"；循环、卫士、沙箱、审批全是可替换插件，四种模式是插件组合。详见[第三章](#三codex-的三层循环)、[第四章](#四deepseek-harness-的日志驱动循环)。

[^q2]: Anthropic 的区分：工作流由代码预定义步骤与分支、模型只在每步里工作，可预测、可测、便宜；agent 由模型决定步骤，成本与延迟按分布看、需要卫士。判据三问：步骤能否事先写出、每步输入输出能否定义清楚、失败能否在代码里处理——三个都能用工作流，有一个不能那一段用循环。多数生产系统是工作流里嵌一段带卫士的循环（固定入口出口、中间开放）；常见过度设计是把"读 → 抽 → 校 → 入库"这类固定流程做成 agent。详见[第五章](#五工作流还是-agent)。
