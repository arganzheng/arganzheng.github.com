---
layout: post
series: production-and-operations
title: "生产化与运营（03）：延迟工程——从 TTFT 到 agent 的多步"
subtitle: "Latency Engineering: From TTFT to Multi-Step Agents"
tags: [AI, LLM, AI-Application, Production, Latency, Streaming]
catalog: true
date: 2026-11-26
---

一个 RAG 问答的 p95 延迟 8 秒，用户在 4 秒时就关了页面。团队换了更快的模型，p95 降到 7 秒——没解决。分解后发现：检索 1.2 秒（rerank 对 50 个候选逐个打分）、prefill 2.5 秒（每次带 60K 的上下文且缓存不命中——前缀里有时间戳）、排队 1 秒（峰值时段）、输出 3 秒（100 token 的回答、30 ms / token，且不流式）。四段各有各的药，换模型只碰了一段。

本篇要回答的核心问题是：

> **延迟怎么分解到每一段，每段的手段是什么？[^q0] 感知延迟与绝对延迟怎么分开优化，p95 预算怎么分？[^q1] agent 的多步延迟怎么压，延迟与成本、质量怎么一起看？[^q2]**

## 一、总览

本篇先讲单次请求，再讲 agent 的多步，最后把延迟放回成本与质量一起看。第二到四章是单次请求：第二章按段拆开、每段给手段；第三章处理绝对时长压不下去的部分，用流式和占位压感知延迟；第四章把前两章的目标固定成每段的 p95 预算与四层超时。第五章换到 agent：一次任务几十步，杠杆变成减步数与并行。第六章说明每个手段同时动延迟、成本、质量三个数字。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：单次请求按段压绝对延迟、用流式压感知延迟、用 p95 预算与超时固定目标，agent 多步换成减步数与并行，最后延迟、成本、质量一起看
flowchart TB
    subgraph ONE["单次请求（第二到四章）"]
        direction TB
        C2["<b>逐段的手段（第二章）</b><br/>• 应用侧准备、网络与排队、prefill、思考、输出、后处理<br/>• 缓存命中是 prefill 段最大的杠杆<br/>• 思考段：effort 选档，没有精确预算，推状态不推原文"]
        C3["<b>感知延迟与流式（第三章）</b><br/>• TTFT 与总时长分开<br/>• token 流、步骤流、进度<br/>• 骨架与占位"]
        C4["<b>p95 预算与四层超时（第四章）</b><br/>• 用户目标分到每段，超预算按段告警<br/>• 连接、首字、字间、总时长四层超时"]
        C2 -->|"总时长压不下去的部分"| C3
        C3 -->|"目标要固定成每段的数字"| C4
    end
    C5["<b>agent 的多步延迟（第五章）</b><br/>• 步数是主因：减步数 > 并行 > 每步更快<br/>• 后台异步让感知延迟归零<br/>• 工具与压缩的延迟"]
    C6["<b>延迟、成本与质量一起看（第六章）</b><br/>• 缓存、瘦身、并行、流式不冲突<br/>• 模型与 effort 是取舍<br/>• 面板"]
    C4 -->|"一次任务几十步时"| C5
    C5 -->|"每个手段同时动三个数字"| C6
    classDef one fill:#eef6ff,stroke:#5b8fd6,color:#222;
    classDef agent fill:#fff7e0,stroke:#c98a00,color:#222;
    classDef trade fill:#eefaf0,stroke:#4d9a5c,color:#222;
    class C2,C3,C4 one;
    class C5 agent;
    class C6 trade;
```

**说明**：

- **逐段的手段**：一次请求分成网关、应用侧准备、网络、排队、prefill、输出、后处理，用推理模型时 prefill 之后还有思考段；每段的决定因素不同，换模型只碰输出段。思考段的长短由 effort 定，没有精确的预算，只能靠超时和降档卡住，用户在等的那段时间推状态而不是思考原文（[第二章](#二逐段的手段)）。
- **感知延迟与流式**：用户感受的是多久有反应；流式与骨架不减总时长，但让 0.8 秒就有东西可看（[第三章](#三感知延迟与流式)）。
- **p95 预算与四层超时**：先定用户能接受的总时长，再分到每段，每段超预算就告警到那一段；超时值从预算推出来（[第四章](#四p95-预算与四层超时)）。
- **agent 的多步延迟**：20 步 × 4 秒 = 80 秒，杠杆按大小是减步数、并行、级联、每步更快、后台异步（[第五章](#五agent-的多步延迟)）。
- **延迟、成本与质量一起看**：每次改动在 trace 上量延迟、在账本上量成本、在评测集上量质量，三个数字一起报（[第六章](#六延迟成本与质量一起看)）。

### 1. 分解

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：p95 = 8 秒的四段分解与各段的药
flowchart TB
    Q["请求"] --> A["应用侧准备：检索 1.2 s（rerank 50 个候选）"]
    A --> N["网络 + 排队：1 s（峰值时段）"]
    N --> P["prefill / TTFT：2.5 s（60K 上下文，前缀有时间戳 → 缓存未命中）"]
    P --> D["输出：3 s（100 token，不流式）"]
    D --> U["用户看到：p95 = 8 s，但 4 s 时已经关了页面"]
    A -. "rerank 候选 50 → 20、两路召回并行" .-> A
    P -. "去掉时间戳让缓存命中" .-> P
    D -. "流式：首字 1 s 就出现" .-> D
    style U fill:#fde8e8,stroke:#c0392b

```


![一次请求的延迟分解](/img/in-post/latency-engineering-request-breakdown.svg)

从左到右是一次请求的先后，格子宽度不代表耗时。TTFT 这一格拆成网络、排队、prefill 三段。《模型作为组件》的[《成本与延迟的账》](/token-cost-and-latency-ledger-for-llm-applications.html)里 TTFT 的三段是排队、prefill、思考，这里多算了到供应商的网络；用推理模型时，prefill 后面还有一段思考（[「思考」一节](#4-思考推理模型在首字之前的一段)）。

| 段 | 决定因素 | 典型量级 | 手段 |
|---|---|---|---|
| 网关 | 多一跳、区域 | 10–100 ms | 边缘 / 就近部署、连接复用 |
| 应用侧准备 | 检索（embedding + 召回 + rerank）、上下文组装、工具预查 | 100 ms–2 s | 并行、预取、rerank 候选数、缓存检索结果 |
| 网络到供应商 | 区域、连接 | 20–200 ms | 区域路由、HTTP/2 复用 |
| 排队 | 供应商侧负载、优先级层级 | 0–几秒（峰值） | 避峰、优先级层级、fallback 区域 |
| prefill | 输入 token 数；缓存命中跳过大部分 | 每 10K token 几百毫秒（未命中） | prompt caching、瘦身、卸载 |
| 思考（推理模型） | effort 档位、题目难度 | 几秒到几十秒（`high`） | 按路径选档或关闭、超时后降档、推状态 |
| 输出 | token 数 × 每 token 时间（模型越大越慢） | 20–80 ms / token | 限长、结构化、更小模型、流式 |
| 后处理 | 解析、校验、渲染 | 10–200 ms | 增量解析、边到边渲染 |

Table: 延迟的分段与手段

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、逐段的手段](#二逐段的手段) | 应用侧准备、网络与排队、prefill、推理模型的思考段（effort 档位、思考预算、要不要流式给用户）、输出、后处理 |
| [三、感知延迟与流式](#三感知延迟与流式) | 感知 ≠ 绝对、流式的三层、流式的成本、骨架与占位 |
| [四、p95 预算与四层超时](#四p95-预算与四层超时) | p95 预算的分配与四层超时 |
| [五、agent 的多步延迟](#五agent-的多步延迟) | 步数是主因、工具的延迟、压缩的延迟 |
| [六、延迟、成本与质量一起看](#六延迟成本与质量一起看) | 取舍表、面板 |
| [七、本文小结](#七本文小结) | 全篇要点、落地顺序 |
| [八、自测](#八自测) | 6 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、逐段的手段

动手前先给主要路径画分解图：从 trace 里取每段的 p50 / p95，找最大的一段，再用下面对应段的手段。

### 1. 应用侧准备

**并行**：检索、用户画像加载、工具预查互不依赖的并行发；两路召回并行（《检索与知识接入》的[《索引、混合检索与 rerank》](/indexing-hybrid-search-and-reranking.html)）。**rerank 的候选数**：从 50 降到 20 常省几百毫秒且精度几乎不变。**检索缓存**：同一会话内重复的检索结果缓存。**预取**：多轮对话里在用户打字时就按当前上下文预检索（命中率不高时是浪费——量）。**上下文组装**不该慢——慢通常是同步读多个存储，改并行或预加载。

### 2. 网络与排队

**区域路由**：供应商在多区域有端点时选就近的；网关部署在靠近用户或靠近供应商的位置（[《模型网关》](/model-gateway-the-layer-every-call-goes-through.html)）。**避峰**：非实时任务走 Batch / Flex（《模型作为组件》的[《成本与延迟的账》](/token-cost-and-latency-ledger-for-llm-applications.html)、[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)）让实时请求少排队；峰值时段的 fallback 到另一区域或供应商（《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)的方向性）。**优先级层级**：部分供应商有优先处理层级（加价换低排队）——对延迟敏感路径值得。

### 3. prefill

**缓存命中是最大杠杆**：命中时 prefill 跳过前缀，TTFT 从秒级到几百毫秒（《Prompt 与上下文工程》的[《prompt caching 与上下文的排列》](/prompt-caching-and-context-layout.html)）；事故里的时间戳在前缀让命中率为零。**瘦身**：《Prompt 与上下文工程》的[《prompt 设计》](/prompt-design-patterns-vs-wording.html)的 prompt 瘦身、《Prompt 与上下文工程》的[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)的卸载与清理——agent 的每步都带几十 K 时 prefill 是主因。**新版本预热**：上线前用一批请求把新前缀写进缓存（第一轮全写 1.25× 的成本换用户不遇到冷启动）。

> [!NOTE] 后端经验参照：prompt caching 之于 CDN 与本地缓存
> 对得上的是缓存的运营习惯：盯命中率、上线前预热、把动态内容挪出可缓存的部分（时间戳进前缀，就像把随机参数拼进 CDN 的 URL）。对不上的是键：prompt caching 按前缀逐字匹配，前面差一个字节，后面整段都不命中，没有按对象独立失效这回事；缓存活多久、写一次多贵由供应商定，应用侧不能主动刷新或清除。

```mermaid
%% 图：一次对话式 RAG 请求的七段耗时（毫秒，p95）修前与修后——修前：检索 1,200（rerank 50 个候选）、排队 1,000（峰值）、prefill 2,500（60K 上下文、时间戳毁掉缓存）、输出 3,000（不流式）；修后：rerank 候选 20 并两路并行 400、避峰 300、去掉时间戳缓存命中 300、流式首字 1 秒后出现；TTFT 从 4.8 秒到 1 秒
%%{init: {"xyChart": {"width": 760, "height": 340, "plotReservedSpacePercent": 60}, "themeVariables": {"xyChart": {"plotColorPalette": "#c0392b, #5b8fd6, #4d9a5c"}}}}%%
xychart-beta
    title "七段 p95 耗时（毫秒）：修前（红）vs 修后（蓝）"
    x-axis ["网关", "应用准备 / 检索", "网络 + 排队", "prefill", "输出（到首字）", "输出（总）", "后处理"]
    y-axis "毫秒" 0 --> 3200
    bar [50, 1200, 1000, 2500, 3000, 3000, 200]
    bar [50, 400, 300, 300, 30, 3000, 50]
```

输出总时长两边一样（100 token × 30 ms 谁也省不掉），但修后用户在 1 秒就开始读；修前要等约 8 秒才看到第一个字——多数人 4 秒就关页面了。

### 4. 思考：推理模型在首字之前的一段

用推理模型时，prefill 之后、第一个可见的回答 token 之前还有一段思考（《模型作为组件》的[《推理模型的 API》](/reasoning-models-as-components-thinking-effort-and-state.html)）。思考 token 与回答 token 一样逐个 decode，所以这一段的时长约等于思考 token 数乘每 token 时间，全部算进 TTFT。按第一章表里每 token 20–80 ms 算，想 500 个 token 就是 10–40 秒。开头那个 4 秒就有人关页面的 RAG 问答，如果换成默认开启思考的推理模型，光思考这一段就把预算用光了。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一次 RAG 请求在三种配置下首字之前发生什么：不思考时 prefill 之后直接出回答；思考但不给用户看，思考期间界面空白，TTFT 包含整段思考；思考并推状态或摘要，思考时长不变，但界面在思考开始时就有反馈
flowchart TB
    subgraph N["① 不思考：effort none / thinking disabled"]
        direction LR
        N1["排队 + prefill"] --> N2["<b>首个回答 token</b><br/>TTFT ≈ 1 s"] --> N3["回答流"]
    end
    subgraph H["② 思考，但不给用户看"]
        direction LR
        H1["排队 + prefill"] --> H2["<b>思考 500 token</b><br/>10–40 s，界面空白"] --> H3["<b>首个回答 token</b><br/>TTFT = 1 s + 思考"] --> H4["回答流"]
    end
    subgraph S["③ 思考，推状态或摘要"]
        direction LR
        S1["排队 + prefill"] --> S2["<b>思考 500 token</b><br/>界面：正在思考 + 已用秒数"] --> S3["<b>首个回答 token</b><br/>TTFT 不变，首次反馈 ≈ 1 s"] --> S4["回答流"]
    end
    N ~~~ H ~~~ S
    classDef seg fill:#fff7e0,stroke:#c98a00,color:#222
    classDef blank fill:#fdecea,stroke:#c0392b,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    class N1,H1,S1,N3,H4,S4 seg
    class H2,H3 blank
    class N2,S2,S3 ok
```

②和③的 TTFT 一样长，差别只在用户等的那段时间里看不看得到东西。这一段由三件事决定：effort 定它多长，没有精确的预算能卡住它，流里给不给用户看决定它算不算「卡」。

**1、effort 档位决定这一段多长。** effort 是倾向，不是预算：同一档下简单问题想得少、难题想得多（[《推理模型的 API》的「effort：一个旋钮，三条曲线」一章](/reasoning-models-as-components-thinking-effort-and-state.html#三effort一个旋钮三条曲线)）。落到延迟上有两条：

1. 选档看延迟曲线。在评测集上每一档量一遍 TTFT 的 p95，用户在等的路径选质量不掉的最低档，或者关掉思考：OpenAI 用 `effort: none`（支持的模型），Anthropic 用 `thinking: disabled`（Opus 5 上只在 effort ≤ `high` 时允许），DeepSeek 切到非 thinking 模式；Gemini 3.x 最低是 `thinking_level: low`，不能完全关。
2. 思考让 TTFT 的分布变宽。同一档下难题想得久，p95 由难题决定，所以定档看 p95 不看均值。按路径分档：意图分类、改写查询用 `low` 或关闭，需要多步推理的回答用 `high`；agent 里逐步选档见[第五章](#五agent-的多步延迟)。

**2、思考没有精确的预算。** 四家的控制参数都是档位，没有「最多想 N 个 token」的参数（Anthropic 已经移除了 `budget_tokens`，Sonnet 5 上传它返回 400）。`max_tokens` 是思考加回答的总上限，拿它卡思考，结果是回答被截断（`stop_reason: max_tokens`），而不是想得更短。所以给思考设时长上限靠超时和降档：

1. 超时按有没有思考内容分开设。思考不返回内容时（OpenAI 默认），思考期间流里没有内容事件，[第四章](#四p95-预算与四层超时)的首字超时要覆盖「prefill + 思考」的 p95；思考以增量返回时，第一个思考事件很快就到，首字超时管不住思考，要另给「首个回答 token」设一个上限。
2. 超时后降一档 effort 重发，或走不思考的路径；同一档重试没有用，同一道难题再想一遍还是那么久。

**3、思考要不要流式给用户。** 四家在思考期间往流里送的东西不一样：

| 供应商 | 思考期间流里到达什么 |
|---|---|
| OpenAI（Responses） | 默认没有思考内容；请求 `reasoning.summary` 后到达摘要的增量 |
| Anthropic | `thinking` 块的增量（`thinking_delta`），长思考是摘要；思考块结束后才开始 `text` 块 |
| Gemini | thought summary（标了 `thought` 的 part） |
| DeepSeek | `reasoning_content` 的增量，完整的思考文本 |

Table: 思考期间流里到达的内容

做法：

1. 默认给状态，不给原文。思考一开始就推「正在思考」和已用秒数（agent 推步骤流），首次反馈回到 1 秒左右，也就是图里的③。思考内容不是可靠的解释（[《推理模型的 API》的「三种可见性」一节](/reasoning-models-as-components-thinking-effort-and-state.html#1-三种可见性)），不当作「推理过程」给用户看。
2. 产品确实要展示时只展示摘要，默认折叠，标明是摘要。DeepSeek 返回的完整 `reasoning_content` 也按这个处理：它长，且可能与最终答案不一致。
3. 在 trace 里分开记「首个事件」和「首个回答 token」两个时间点，两者之差就是思考段；按 effort 档分开看它的 p95，这一段才能有自己的预算和告警。

### 5. 输出

**限长**：`max_tokens` 与 prompt 里的长度约束；结构化输出比自由文本短（《Prompt 与上下文工程》的[《结构化输出》](/structured-output-constrained-decoding-and-schema-design.html)）；不要让模型"先解释思路"（推理模型的思考已经在内部——《Prompt 与上下文工程》的[《prompt 设计》](/prompt-design-patterns-vs-wording.html)）。**更小的模型**：每 token 时间与模型大小相关，级联让简单请求走快模型（[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)）。**流式**：不减少总时长，但让用户在第一个 token 就看到东西——第三章。

### 6. 后处理

流式下的**增量解析**（部分 JSON 解析器——《Prompt 与上下文工程》的[《结构化输出》](/structured-output-constrained-decoding-and-schema-design.html)）让结构化输出也能边到边渲染；校验在流结束时做；渲染不要等全部。

## 三、感知延迟与流式

### 1. 感知 ≠ 绝对

用户感受的是"多久有反应"与"多久能开始用"，不是"多久全部结束"。一个 6 秒的流式回答（0.8 秒开始出字）比一个 4 秒的非流式回答感觉更快。所以指标要分两个：**TTFT**（或 UI 上的首次有意义反馈）与**总时长**；前者决定"卡不卡"，后者决定"等多久"。

### 2. 流式的三层

- **token 流**：模型输出逐 token 推到前端（《模型作为组件》的[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)的流式事件）。
- **步骤流**：agent 的每一步（调了什么工具、拿到什么）推到前端（《工具、Agent 与 harness》的[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)的事件流）——用户看到"正在搜索…找到 3 个文件…正在修改…"比等 30 秒看结果好得多。
- **进度与预估**：长任务给进度（完成 3 / 7 步）与预估——《产品与体验》讲呈现。

### 3. 流式的成本

服务端要维持连接、前端要处理增量、结构化输出要增量解析、错误可能在流中间发生（《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)的六个坑）；但对任何面向用户的对话与 agent，流式是默认——不流式的场景只有后台批处理与非交互的 API。

### 4. 骨架与占位

首字前的 0.5–1 秒也要有反馈：骨架屏、"正在思考"的状态、已知信息先渲染（用户的问题回显、检索到的来源先列出来——来源在回答之前就有）。这些是《产品与体验》的内容，但它们是延迟工程的一部分：**把等待变成可见的进展**。

```mermaid
%% 图：同一个 6 秒的回答，用户看到的三种时间线——非流式：6 秒白屏后整段出现，用户在第 4 秒已经怀疑卡死；token 流：0.8 秒出第一个字，之后持续有字出来；步骤流（agent）：0.3 秒「正在搜索」、1.5 秒「找到 3 个文件」、3 秒「正在修改」、6 秒结果；总时长相同，感知完全不同
flowchart TB
    subgraph A["非流式"]
        direction LR
        A0["0 s：白屏"] --> A4["4 s：还是白屏（用户怀疑卡死）"] --> A6["6 s：整段出现"]
    end
    subgraph B["token 流"]
        direction LR
        B0["0 s：骨架屏 · 来源先列出"] --> B1["0.8 s：第一个字"] --> B3["1–6 s：持续出字，用户边读"] --> B6["6 s：结束"]
    end
    subgraph C["步骤流（agent）"]
        direction LR
        C0["0.3 s：正在搜索…"] --> C1["1.5 s：找到 3 个文件"] --> C3["3 s：正在修改 src/x.py"] --> C6["6 s：完成 + diff"]
    end
    A ~~~ B ~~~ C
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef n fill:#fff7e0,stroke:#c98a00,color:#222
    class A0,A4 bad
    class A6 n
    class B0,B1,B3,B6,C0,C1,C3,C6 ok
```

## 四、p95 预算与四层超时

### 1. 分预算

先定用户能接受的总时长（对话 3 秒内开始出字、10 秒内结束；后台任务分钟级），再把 p95 预算分到每段：

| 段 | p95 预算（对话式 RAG 例） |
|---|---|
| 网关 | 50 ms |
| 检索（两路并行 + rerank 20） | 400 ms |
| 网络 + 排队 | 300 ms |
| prefill（缓存命中） | 300 ms |
| **TTFT 合计** | **~1 s** |
| 输出（流式，300 token × 30 ms） | 9 s（用户在 1 s 已开始读） |
| 后处理 | 50 ms |

Table: 对话式 RAG 的 p95 延迟预算分配

每段有预算就有告警：某段的 p95 超预算是那一段出了问题（rerank 候选数被改大、缓存命中率掉、供应商排队）。

### 2. 四层超时

《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)：连接、首字、字间、总时长各设超时，超时后的动作（重试、fallback、降级、部分结果）。超时值从预算来：首字超时 = TTFT 预算的 2–3 倍，字间超时防流卡死，总时长超时 = 用户容忍的上限。

> [!NOTE] 后端经验参照：四层超时之于 RPC 的连接、读与截止时间
> 连接超时、字间超时、总时长超时分别对得上 HTTP 客户端的 connect timeout、read（空闲）timeout 和整条调用的 deadline，超时值从下游预算推出来的做法也一样。对不上的是首字超时和总时长：普通 RPC 的响应时间大致固定，模型调用先等 prefill 再逐 token 输出，总时长随输出长度线性增长，所以要单独给首字一层超时，总超时也不能按"几百毫秒"的 RPC 经验来设。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：p95 预算怎么分到每段、每段的告警与超时怎么从预算推出来——总时长目标 10 秒、首字 1 秒；分到网关 50 ms、检索 400、排队 300、prefill 300；每段的 p95 超预算就告警到那一段（rerank 候选被改大 → 检索段；命中率掉 → prefill 段）；首字超时 = TTFT 预算 × 2–3 = 3 秒，字间超时 15 秒，总超时 = 用户容忍上限 30 秒
flowchart TB
    G["用户目标：1 秒开始出字 · 10 秒结束"] --> B["分预算（p95）"]
    B --> S1["网关 50 ms"] & S2["<b>检索 400 ms</b><br/>两路并行 + rerank 20"] & S3["网络 + 排队 300 ms"] & S4["<b>prefill 300 ms</b><br/>（缓存命中）"]
    S1 & S2 & S3 & S4 --> T["TTFT ≈ 1 s"]
    T --> O["输出 300 token × 30 ms = 9 s（流式，用户已在读）"]
    S2 -.->|"超预算 → 告警：rerank 候选被改大？"| AL["按段告警"]
    S4 -.->|"超预算 → 告警：命中率掉了？"| AL
    T -.->|"× 2–3"| TO1["首字超时 3 s"]
    O -.-> TO2["字间超时 15 s（防流卡死）· 总超时 30 s（用户容忍上限）"]
    classDef g fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef s fill:#fff7e0,stroke:#c98a00,color:#222
    classDef t fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef a fill:#fdecea,stroke:#c0392b,color:#222
    class G,B g
    class S1,S2,S3,S4,O s
    class T t
    class AL,TO1,TO2 a
```

### 3. 延迟的分布

与成本同理（[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)）：看 p50 / p95 / p99，长尾（缓存未命中、排队、fallback 路径）单独画像；发布的门禁里"延迟不退化"看 p95（《评测、可观测与可追溯》的[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)）。

## 五、agent 的多步延迟

### 1. 步数是主因

一个 20 步的 agent 任务：每步 TTFT 1 秒 + 输出 2 秒 + 工具 1 秒 = 80 秒。压延迟的杠杆按大小：

| 杠杆 | 做法 | 效果 | 出处 |
|---|---|---|---|
| **减步数** | PTC 把多步数据处理变一轮<br/>更好的工具描述减少试错<br/>工作流替代不必要的循环 | 最大 | 《工具、Agent 与 harness》的[《工具调用与 MCP》](/tool-calling-mcp-tool-search-and-programmatic-tool-calling.html)、[《最小 agent 循环的解剖》](/anatomy-of-the-agent-loop.html) |
| **并行** | 一步内多个独立工具调用并行；独立子任务交给并行子 agent | 墙钟大降，token 不降 | 《工具、Agent 与 harness》的[《长任务的上下文管理与子 agent》](/long-horizon-context-management-and-subagents.html)、[《多 agent》](/multi-agent-orchestration-handoff-and-a2a.html) |
| **级联** | 简单任务走短路径（一次调用），复杂的才进循环 | 多数任务变快 | 《检索与知识接入》的[《从流水线到 agentic retrieval》](/from-rag-pipelines-to-agentic-retrieval.html)、《模型作为组件》的[《选型》](/model-selection-beyond-leaderboards.html) |
| **每步更快** | 缓存命中（agent 的前缀稳定——《Prompt 与上下文工程》的[《prompt caching 与上下文的排列》](/prompt-caching-and-context-layout.html)）、卸载让每步 prefill 小、effort 按步选 | 每步降 30–70% | 《Prompt 与上下文工程》、《模型作为组件》的[《推理模型的 API》](/reasoning-models-as-components-thinking-effort-and-state.html) |
| **后台异步** | 长任务不让用户等，交付可审阅的中间物 | 感知延迟归零 | 《工具、Agent 与 harness》的[《memory 与 human-in-the-loop》](/agent-memory-and-human-in-the-loop.html) |
| **步骤流** | 每步推事件 | 感知 | 本篇第三章 |

Table: 压 agent 延迟的杠杆

```mermaid
%% 图：一个 20 步 agent 任务 80 秒的墙钟怎么压——每步 TTFT 1 s + 输出 2 s + 工具 1 s = 4 s × 20 = 80 s；减步数（PTC 把 6 步数据处理变 1 步、更好的工具描述少试错 3 步）→ 12 步 48 s；并行（一步内 3 个独立工具并发、两个子任务并行）→ 32 s；每步更快（缓存命中 TTFT 1 → 0.3 s、卸载让 prefill 小、简单步 effort low）→ 20 s；杠杆按大小排：减步数 > 并行 > 每步更快
%%{init: {"xyChart": {"width": 760, "height": 340, "plotReservedSpacePercent": 60}, "themeVariables": {"xyChart": {"plotColorPalette": "#c0392b, #5b8fd6, #4d9a5c"}}}}%%
xychart-beta
    title "20 步 agent 任务的墙钟（秒）随杠杆叠加"
    x-axis ["原始：20 步 × 4 s", "+ 减步数 → 12 步", "+ 并行", "+ 每步更快", "+ 后台异步"]
    y-axis "秒" 0 --> 90
    bar [80, 48, 32, 20, 0]
```

最后一根柱子是 0 不是因为任务变快了，是用户不再等——交付一个可审阅的 PR，感知延迟归零。

### 2. 工具的延迟

工具是 agent 每步的一部分：慢的工具（编译、大查询、外部 API）要有超时与异步形态（提交后轮询——MCP Tasks 扩展，《工具、Agent 与 harness》的[《工具调用与 MCP》](/tool-calling-mcp-tool-search-and-programmatic-tool-calling.html)）；agent 在等慢工具时可以并行做别的（模型决定，或运行时调度）。

### 3. 压缩的延迟

压缩是一次额外的模型调用（《Prompt 与上下文工程》的[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)），在长任务中间出现一次几秒的停顿；在思考链边界做、用小模型做摘要、预留时间——或用会话记忆式的便宜压缩（《工具、Agent 与 harness》的[《长任务的上下文管理与子 agent》](/long-horizon-context-management-and-subagents.html)）。

## 六、延迟、成本与质量一起看

### 1. 取舍

| 手段 | 延迟 | 成本 | 质量 |
|---|---|---|---|
| 更小的模型 | ↓ | ↓ | ↓ |
| 缓存命中 | ↓ | ↓ | — |
| 瘦身 / 卸载 | ↓ | ↓ | 看评测 |
| 流式 | 感知 ↓ | — | — |
| 并行 | ↓ | — | — |
| 优先级层级 | ↓ | ↑ | — |
| effort 降档 | ↓ | ↓ | ↓（关键步不能降） |
| Batch | ↑↑ | ↓ | — |
| 级联 | 多数 ↓ | ↓ | 分流器决定 |

Table: 延迟、成本与质量的取舍

缓存、瘦身、并行、流式是"免费的"（三者不冲突）；模型与 effort 的选择是三者的取舍——在评测集上量质量、在账本上量成本、在 trace 上量延迟，三个数字一起报（《评测、可观测与可追溯》的[《评什么》](/what-to-evaluate-metrics-for-single-step-rag-agent-and-multi-turn.html)的原则）。

### 2. 面板

TTFT p50 / p95、总时长 p50 / p95、按段的 p95、缓存命中率、排队时间（供应商侧）、fallback 比例、agent 的步数分布——与成本、质量、安全并列（总纲的四指标）。

## 七、本文小结

- 分解七段：网关、应用侧准备（检索、组装）、网络、排队、prefill、输出、后处理；每段有自己的手段，换模型只碰输出段。
- 推理模型在 prefill 之后多一段思考，全部算进 TTFT：effort 定长短、按 p95 选档或关闭；没有精确的思考预算，`max_tokens` 只会截断回答，上限靠超时加降档；思考期间推状态，展示只展示摘要；trace 里分开记首个事件与首个回答 token。
- 手段：并行与预取、rerank 候选数、区域路由、避峰与优先级层级、缓存命中（最大杠杆，前缀纪律）、瘦身与卸载、新版本预热、限长与结构化、更小模型、增量解析。
- 感知 ≠ 绝对：TTFT 与总时长分开；流式三层（token、步骤、进度）是面向用户的默认；首字前用骨架与已知信息把等待变成进展。
- p95 预算分到每段并告警；四层超时从预算来；看分布与长尾。
- agent：减步数（PTC、描述、工作流）> 并行 > 级联 > 每步更快（缓存、卸载、effort）> 后台异步；工具要超时与异步形态；压缩在边界用小模型。
- 延迟、成本、质量一起看：缓存、瘦身、并行、流式免费；模型与 effort 是取舍；三个数字一起报。

**落地顺序**：

1. 给主要路径画分解图：从 trace 里取每段的 p50 / p95，找最大的一段（[第二章](#二逐段的手段)）。
2. 用推理模型的路径先量思考段：按 effort 档看「首个回答 token − 首个事件」的 p95，用户在等的路径降档或关闭思考，思考期间推状态（[「思考」一节](#4-思考推理模型在首字之前的一段)）。
3. 先做免费的：去掉前缀里的动态内容让缓存命中、降 rerank 候选数、并行检索、流式、限长（[第二章](#二逐段的手段)、[第三章](#三感知延迟与流式)）。
4. 把 p95 预算分到每段并按段告警，四层超时从预算推出来（[第四章](#四p95-预算与四层超时)）。
5. 新版本上线前预热缓存，用户不遇到冷启动（[「prefill」一节](#3-prefill)）。
6. agent 先减步数（PTC、工具描述、工作流化），再并行，再后台异步；步骤流推到前端（[第五章](#五agent-的多步延迟)）。
7. 每次改动看延迟、成本、质量三个数字的变化（[第六章](#六延迟成本与质量一起看)）。

## 八、自测

1. 事故里的 RAG 问答 p95 8 秒，按分解各段的药是什么？预期能到多少？

   <details markdown="1"><summary>答案</summary>
   - 检索 1.2 s → rerank 候选 50 降到 20、两路并行：约 0.4 s
   - prefill 2.5 s → 去掉前缀时间戳让缓存命中、卸载不必要的历史：约 0.3 s
   - 排队 1 s → 避峰或优先级层级 / 区域 fallback：约 0.3 s
   - 输出 3 s（100 token × 30 ms）→ 流式（用户 1 s 开始读）

   TTFT 从约 4.8 s 到约 1 s；总时长从约 8 s 到约 4.1 s，用户看到第一个字从 8 s 提前到约 1 s。详见[第二章](#二逐段的手段)、[第三章](#三感知延迟与流式)。
   </details>

2. 为什么说缓存命中是 prefill 段最大的杠杆？命中率从 0 到 80% 对 TTFT 意味着什么？

   <details markdown="1"><summary>答案</summary>
   命中时供应商跳过前缀的 prefill 计算，60K 上下文的几秒 prefill 变成几百毫秒（只算未缓存的尾部）；80% 的请求 TTFT 降一个量级，p95 大幅下降（剩下 20% 未命中是长尾）。前提是《Prompt 与上下文工程》的[《prompt caching 与上下文的排列》](/prompt-caching-and-context-layout.html)的排列纪律与新版本预热。详见[第二章](#二逐段的手段)。
   </details>

3. 一个 25 步的 coding agent 任务要 2 分钟。按第五章的杠杆顺序给出三个最有效的动作。

   <details markdown="1"><summary>答案</summary>
   1. 减步数：看轨迹里的试错（工具描述不清导致的重试、重复搜索），改描述；多步数据处理用 PTC 合并。
   2. 并行：独立的文件读取与测试运行并行，独立子任务交给并行子 agent。
   3. 每步更快：前缀稳定让缓存命中、卸载大工具返回让每步 prefill 小、非关键步 effort 降档。

   加步骤流让用户看到进展，或改为后台异步交付 PR。详见[第五章](#五agent-的多步延迟)。
   </details>

4. 团队把 `max_tokens` 从 1,000 砍到 200 让输出段变快，用户投诉回答被截断。哪里错了？

   <details markdown="1"><summary>答案</summary>
   限长要配合 prompt 里的长度约束（让模型在 200 内说完）与结构化输出（短而完整），而不是硬截断；结构化输出下截断还会让 JSON 坏掉（《Prompt 与上下文工程》的[《结构化输出》](/structured-output-constrained-decoding-and-schema-design.html)）。正确：prompt 约束长度 + 结构化 + `max_tokens` 留余量 + 流式让长回答也早开始出字；`stop_reason` 为长度时要处理。详见[第二章](#二逐段的手段)。
   </details>

5. 优先级层级加价 30% 换排队时间从 1 秒到 0.1 秒。什么路径值得、什么不值得？

   <details markdown="1"><summary>答案</summary>
   值得：面向用户的同步对话首轮、TTFT 预算紧的路径、峰值时段——延迟直接影响留存。不值得：后台任务、agent 的中间步（用户不在等每一步）、Batch 类——它们应反向走低优先级层级省钱。按路径分层选层级，三个数字一起看。详见[第二章](#二逐段的手段)、[第六章](#六延迟成本与质量一起看)。
   </details>

6. 一个客服问答接口要求 2 秒内开始出字，迁到默认开启思考的推理模型后，TTFT 的 p95 变成十几秒，p50 只有 4 秒。为什么 p95 和 p50 差这么多？给出两个改法。

   <details markdown="1"><summary>答案</summary>
   思考发生在首个回答 token 之前，时长约等于思考 token 数 × 每 token 时间，全部算进 TTFT；effort 是倾向不是预算，同一档下难题想得多，所以 p95 由难题决定，远高于 p50。改法：（1）这条路径降档或关闭思考（OpenAI `effort: none`、Anthropic `thinking: disabled`、DeepSeek 非 thinking 模式；Gemini 只能降到 `low`），用评测集确认质量不掉；（2）保留思考时，思考一开始就推「正在思考」的状态让首次反馈回到 1 秒左右，并给首个回答 token 设上限，超时降一档重发。用 `max_tokens` 卡思考不行，它截断的是回答。详见[第二章](#二逐段的手段)。
   </details>

[^q0]: 七段：网关（10–100 ms，边缘 / 就近、连接复用）；应用侧准备（检索 embedding + 召回 + rerank、上下文组装、工具预查，100 ms–2 s：并行、预取、rerank 候选 50 → 20、检索缓存、组装并行加载）；网络（区域路由、HTTP/2 复用）；排队（峰值，避峰走 Batch / Flex、优先级层级、区域 / 供应商 fallback）；prefill（每 10K token 未命中几百毫秒：缓存命中是最大杠杆——前缀纪律、去掉时间戳，瘦身与卸载，新版本预热）；推理模型的思考（prefill 之后、首个回答 token 之前，时长 ≈ 思考 token 数 × 每 token 时间，全部算进 TTFT：effort 按路径选档或关闭，没有精确预算，靠超时与降档设上限，思考期间推状态不推原文）；输出（20–80 ms / token：限长配 prompt 约束、结构化、更小模型或级联、流式）；后处理（增量解析、边到边渲染）。换模型只碰输出段。详见[第一章](#一总览)、[第二章](#二逐段的手段)。

[^q1]: 感知是"多久有反应、多久能开始用"，绝对是总时长；指标分 TTFT（卡不卡）与总时长（等多久），6 秒流式 0.8 秒出字比 4 秒非流式感觉快。流式三层：token 流、步骤流（agent 每步推事件）、进度与预估；面向用户的对话与 agent 默认流式，代价是连接、增量解析、流中错误处理；首字前用骨架、状态、已知信息（问题回显、来源先列）把等待变成进展。p95 预算：先定用户容忍的总时长，分到每段（对话式 RAG 例：网关 50 ms、检索 400、网络排队 300、prefill 命中 300 → TTFT 约 1 s；输出流式 300 token 约 9 s 但 1 s 开始读），每段超预算告警定位；四层超时（连接、首字、字间、总）从预算来，首字超时 = TTFT 预算 2–3 倍；看 p50 / p95 / p99 与长尾画像，门禁看 p95。详见[第三章](#三感知延迟与流式)、[第四章](#四p95-预算与四层超时)。

[^q2]: 步数是主因（20 步 × 4 s = 80 s）。杠杆按大小：减步数（PTC 多步变一轮、更好的工具描述减试错、工作流替代不必要循环）> 并行（一步内独立工具并行、独立子任务并行子 agent——墙钟降 token 不降）> 级联（简单任务短路径）> 每步更快（前缀稳定缓存命中、卸载让 prefill 小、effort 按步选）> 后台异步（交付中间物，感知归零）+ 步骤流；慢工具要超时与异步形态（MCP Tasks），压缩在思考链边界用小模型。三者一起看：缓存、瘦身、并行、流式对延迟与成本都好且不伤质量（免费）；更小模型与 effort 降档三者都降；优先级层级延迟降成本升；Batch 延迟升成本降；级联看分流器——每次改动在 trace 量延迟、账本量成本、评测集量质量，三个数字一起报；面板含 TTFT / 总时长 p50 / p95、按段 p95、命中率、排队、fallback 比、步数分布。详见[第五章](#五agent-的多步延迟)、[第六章](#六延迟成本与质量一起看)。
