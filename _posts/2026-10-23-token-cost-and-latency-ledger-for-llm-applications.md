---
layout: post
series: model-as-component
title: "模型作为组件（04）：成本与延迟的账——一次调用花多少钱、慢在哪一段"
subtitle: "The Token Cost and Latency Ledger for LLM Applications"
tags: [AI, LLM, AI-Application, Cost, Latency]
catalog: true
date: 2026-10-23
---

前三篇讲了组件怎么坏、接口长什么样。这一篇算账：一次调用花多少钱、慢在哪一段。这是应用工程师最容易忽略、又最先被账单教育的一层——demo 阶段每天几美元，上线后每天几千美元，而且账单上只有一个数字，看不出钱花在了 system prompt 的重复传输、还是推理模型的思考、还是那个把整份 PDF 塞进上下文的功能。

账有两本。**成本**：四种输入价（未缓存、缓存命中、缓存写入、长上下文加价）加一种输出价（含思考 token），批处理与峰谷的折价，多轮对话不做缓存时的二次增长。**延迟**：首 token 延迟分解为排队、prefill、思考三段，逐 token 速度由 decode 的内存带宽决定，总时长由输出长度主导——这些只需要《大模型推理系统揭秘》系列里[《为什么 LLM Serving 比传统 DL 推理难？》](/why-llm-serving-is-hard.html)与[《如何衡量一个 LLM Serving 系统？》](/how-to-measure-llm-serving.html)的结论，本篇引用而不推导。两本账放在一起，才能回答"这个功能能不能做、该用哪个模型、缓存值不值"。

本篇要回答的核心问题是：

> **一次调用的成本公式是什么，四家 2026 年 9 月的价目差多少？[^q0] 缓存写入为什么额外收费、什么时候划算？[^q1] 为什么多轮对话的成本是二次增长，缓存能把它降到多少？[^q2] TTFT 与逐 token 速度各由什么决定？[^q3]**

## 一、总览

本篇分两本账。第二到六章是成本：第二章先写出成本公式和四家的价目，第三到六章按公式的项走，先输入侧的缓存、再输出侧的思考，然后是折价与加价，最后把它们放进多轮对话算二次增长；第七章是延迟，把一次调用的时间线拆成几段；第八章把两本账合成每任务成本与预算，并把成本公式写成一个函数。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：成本的账按公式逐项走到多轮对话，延迟的账拆时间线，两本账合成每任务成本
flowchart TB
    subgraph GC["成本的账（第二至六章）"]
        direction TB
        C1["<b>成本公式与价目（第二章）</b><br/>• 五个量，都在 usage 里<br/>• 四家价目跨三个量级"]
        C2["<b>输入侧：缓存（第三章）</b><br/>• 缓存的是逐字节相同前缀的 KV<br/>• 写入加价什么时候划算"]
        C3["<b>输出侧：可见输出与思考（第四章）</b><br/>输出价是输入价的 4–6 倍，思考按输出价"]
        C4["<b>折价与加价（第五章）</b><br/>• 批处理、Flex、峰谷<br/>• 长上下文、区域、多模态"]
        C5["<b>多轮对话（第六章）</b><br/>• 不缓存时二次增长<br/>• 缓存把它降到约 15%"]
        C1 -->|"逐项展开：先输入侧"| C2
        C2 -->|"公式的另一半：输出"| C3
        C3 -->|"同样的 token，换个时段和档位"| C4
        C4 -->|"放进多轮对话里累加"| C5
    end
    C6["<b>延迟的分解（第七章）</b><br/>• 排队、prefill、思考、decode<br/>• 量级与尾延迟"]
    C7["<b>每任务成本与预算（第八章）</b><br/>• 从每 token 到每任务的分布<br/>• 成本公式写成 cost()<br/>• 预算与告警"]
    C5 -->|"第二本账：慢在哪一段"| C6
    C6 -->|"两本账合到一个任务上"| C7
    classDef cost fill:#e3f2fd,stroke:#1565c0;
    classDef lat fill:#fff3e0,stroke:#ef6c00;
    classDef sum fill:#e8f5e9,stroke:#2e7d32;
    class C1,C2,C3,C4,C5 cost;
    class C6 lat;
    class C7 sum;
```

**说明**：

- **成本公式与价目**：一次调用的成本是四种输入价加一种输出价（含思考）的加权和，五个量都能在 `usage` 里读到；2026 年 9 月四家的价目跨三个量级，输出价是输入价的 4–6 倍（[第二章](#二成本公式与价目)）。
- **成本 ① 输入侧**：缓存的是按 tools → system → messages 排列、逐字节相同的前缀；写入为什么收费、读一次就回本，命中率是要监控的指标（[第三章](#三输入侧缓存的账)）。
- **成本 ② 输出侧**：可见输出和思考 token 都按输出价，推理模型让输出这一项更重（[第四章](#四输出侧可见输出与思考)）。
- **成本 ③ 折价与加价**：批处理、Flex、峰谷用延迟换价格，长上下文、Fast mode、区域、多模态各有加价（[第五章](#五折价与加价)）。
- **成本 ④ 多轮对话**：不缓存时输入总量随轮数二次增长，缓存把二次项乘 0.1，前提是历史只追加、间隔小于 TTL（[第六章](#六多轮对话二次增长与缓存)）。
- **延迟**：TTFT 是排队、prefill、思考三段，总时长由输出 token 数乘 TPOT 主导，p99 多来自排队与重试（[第七章](#七延迟的分解)）。
- **每任务成本**：agent 任务的调用次数不确定，要在 trace 里按任务聚合看分布；成本公式写成 `cost()` 函数，按天汇总核对账单，再定预算与告警（[第八章](#八每任务成本与预算)）。

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、成本公式与价目](#二成本公式与价目) | 成本公式的五个量与 `usage` 字段，四家 2026 年 9 月的价目 |
| [三、输入侧：缓存的账](#三输入侧缓存的账) | 账上的输入侧：缓存的机制、门限、TTL 与收支平衡 |
| [四、输出侧：可见输出与思考](#四输出侧可见输出与思考) | 输出侧与思考 |
| [五、折价与加价](#五折价与加价) | 折价——批处理、Flex、峰谷——与加价——长上下文、Fast mode、区域 |
| [六、多轮对话：二次增长与缓存](#六多轮对话二次增长与缓存) | 推导多轮对话的二次增长与缓存的效果 |
| [七、延迟的分解](#七延迟的分解) | 一次调用的时间线、每一段由什么决定、量级、尾延迟 |
| [八、每任务成本与预算](#八每任务成本与预算) | 把两本账合成"每任务成本"、成本公式写成 `cost()`、预算与告警 |
| [九、本文小结](#九本文小结) | 要点、落地顺序 |
| [十、自测](#十自测) | 5 道题 |

Table: 本文的章节安排

## 二、成本公式与价目

后面四章按这个公式逐项展开：第三章讲 $$n_{\text{hit}}$$ 与 $$n_{\text{write}}$$（缓存），第四章讲 $$n_{\text{out}}$$ 与 $$n_{\text{think}}$$，第五章讲价格 $$p$$ 怎么随时段、档位和长度变，第六章把整个公式放进多轮对话里累加。

### 1. 成本公式

一次调用的成本：

$$
C = n_{\text{in}} \, p_{\text{in}} + n_{\text{hit}} \, p_{\text{hit}} + n_{\text{write}} \, p_{\text{write}} + \left(n_{\text{out}} + n_{\text{think}}\right) p_{\text{out}}
$$

五个量：$$n_{\text{in}}$$ 是未缓存的输入 token，$$n_{\text{hit}}$$ 是命中缓存的输入 token，$$n_{\text{write}}$$ 是本次写入缓存的输入 token（只有 OpenAI GPT-5.6 起与 Anthropic 对写入加价；Gemini 与 DeepSeek 的写入按普通输入价），$$n_{\text{out}}$$ 是可见输出，$$n_{\text{think}}$$ 是思考 token（见[《推理模型的 API》](/reasoning-models-as-components-thinking-effort-and-state.html)）。三者的关系：$$n_{\text{in}} + n_{\text{hit}} + n_{\text{write}}$$ 等于请求的总输入 token 数。长上下文加价是对整个请求乘一个系数（OpenAI 272K 以上、Gemini 3.1 Pro 200K 以上）。

这个公式的每一项都能在响应的 `usage` 字段里找到对应的数：OpenAI 的 `input_tokens` / `input_tokens_details.cached_tokens` / `output_tokens` / `output_tokens_details.reasoning_tokens`，Anthropic 的 `input_tokens` / `cache_read_input_tokens` / `cache_creation_input_tokens` / `output_tokens`，DeepSeek 的 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`。**用 usage 核对账单**是这一层的基本纪律。

### 2. 四家的价目（2026 年 9 月）

每百万 token，美元。"读"是缓存命中价，"写"是缓存写入价。

| 供应商 | 模型 | 输入 | 读 | 写 | 输出 | 备注 |
|---|---|---|---|---|---|---|
| OpenAI | GPT-6 Astra | 10.00 | 1.00 | 12.50 | 50.00 | >272K：输入与缓存 2×、输出 1.5×；Fast mode 2× |
| | GPT-5.6 Sol | 4.00 | 0.40 | 5.00 | 20.00 | 8 月 21 日起三个月的促销价（降 20% 以上）；>272K 同上 |
| | GPT-5.6 Terra | 2.00 | 0.20 | 2.50 | 12.00 | |
| | GPT-5.6 Luna | 0.20 | 0.02 | 0.25 | 1.20 | |
| Anthropic | Claude Fable 5.1 | 10.00 | 0.25 | 12.50（5 分钟）/ 20.00（1 小时） | 50.00 | 读价是 Fable 5 的四分之一 |
| | Claude Opus 5 | 5.00 | 0.50 | 6.25 / 10.00 | 25.00 | |
| | Claude Sonnet 5 | 2.00 | 0.20 | 2.50 / 4.00 | 10.00 | 引入价于 8 月 10 日转为永久 |
| | Claude Haiku 4.5 | 1.00 | 0.10 | 1.25 / 2.00 | 5.00 | |
| Google | Gemini 3.8 Flash | 0.75 | 0.075 | — | 3.75 | 引入价至 2026-12-31，2027 年起 1.50 / 7.50；显式缓存另收存储费 0.50 / 百万 token·小时 |
| | Gemini 3.1 Pro（preview） | 2.00 | 0.20 | — | 12.00 | >200K：4.00 / 0.40 / 18.00 |
| | Gemini 3.5 Flash-Lite | 0.30 | 0.03 | — | 2.50 | |
| DeepSeek | V4.1 Flash（闲时） | 0.15 | 0.003 | — | 0.60 | 峰时 ×2（工作日 UTC 01–04、06–10）；周末全闲时 |

Table: 四家的价目

**说明**：

- **跨度三个量级**。同样一百万输入 token，GPT-6 Astra 与 Fable 5.1 是 10 美元，DeepSeek 闲时是 0.15 美元，命中缓存是 0.003 美元。[《选型》](/model-selection-beyond-leaderboards.html)的第一问不是"哪个最好"，是"这个任务值多少钱"。
- **输出价是输入价的 4–6 倍**。Sonnet 5 是 5 倍，GPT-5.6 Sol 是 5 倍，Gemini 3.8 Flash 是 5 倍，DeepSeek 是 4 倍，Astra 是 5 倍。思考 token 按输出价，所以推理模型让这个比例更致命。
- **缓存读价是输入价的 1/10 到 1/50**。OpenAI 与 Anthropic 多数模型 0.1×，Fable 5.1 0.025×，DeepSeek 0.02×。Anthropic 说 Fable 5.1 降读价的动机是 agent 场景里"缓存命中的费用往往占比最高"——DeepSeek 发布 V4.1 时说了同一句话，并把 KV cache 的压缩（<span class="inline-tip" data-tip="high bandwidth memory，GPU 上的高带宽显存">HBM</span> 需求减到 1/4、SSD 减到 1/8）作为降价的技术原因。

## 三、输入侧：缓存的账

### 1. 缓存的是什么

prompt caching 缓存的是**前缀的 KV cache**：模型读过一段上下文之后的内部状态。下一次请求如果以逐字节相同的前缀开头，供应商跳过这段的 prefill，直接从缓存的状态继续。所以它同时省两样东西：**钱**（命中部分按读价）与**时间**（TTFT 里的 prefill 段消失）。它不缓存输出，不缓存"语义相同"的请求（那是应用层的语义缓存，《生产化与运营》）。

前缀必须逐字节相同的含义：system prompt、工具定义、few-shot 示例放在最前面且不变；动态内容（当前日期、用户名、检索结果）放在后面。一个把"今天是 2026-10-02 14:23"写在 system 开头的应用，每分钟都在让全部缓存失效。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：缓存前缀的顺序与失效的连锁——tools → system → 历史消息 → 当前消息，前缀逐字节相同才命中；改动任何一段，它后面的全部失效；把时间戳写进 system 开头，等于每分钟从头失效一次
flowchart TB
    T["<b>① tools</b><br/>工具定义"] --> S["<b>② system</b><br/>• 指令<br/>• few-shot"] --> H["<b>③ 历史消息</b><br/>只追加"] --> U["<b>④ 当前消息 + 检索结果</b><br/>每次都不同，本来就不缓存"]
    T -.->|"改一个工具的描述"| X1["② ③ ④ 全部失效"]
    S -.->|"system 开头写「今天 14:23」"| X2["③ ④ 每分钟失效一次"]
    H -.->|"把中间一轮换成摘要"| X3["从那一轮起失效"]
    classDef hit fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef dyn fill:#fff7e0,stroke:#c98a00,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class T,S,H hit
    class U dyn
    class X1,X2,X3 bad
```

### 2. 四家的机制

| | 声明方式 | 最小长度 | TTL | 写入价 | 读价 |
|---|---|---|---|---|---|
| OpenAI | 自动；GPT-5.6 起断点在"最近一条可缓存消息的末尾"，早期模型按固定间隔 | 1,024 token，按 128 的倍数向下取整 | 默认分钟级，部分模型支持延长保留 | GPT-5.6 起 1.25×；GPT-5.5 及更早无写入费 | 0.1× |
| Anthropic | 显式：`cache_control` 放在具体的块上（最多 4 个断点，20 块回看窗口）；或顶层一个 `cache_control` 自动放到最后一个可缓存块 | 按模型 1,024 token 起（部分模型 2,048 或更高），不足则**静默不缓存** | 5 分钟（每次命中免费刷新）；可选 1 小时 | 5 分钟 1.25×；1 小时 2× | 0.1×（Fable 5.1 为 0.025×） |
| Google | 隐式（自动）+ 显式（创建缓存对象，按小时收存储费） | 模型相关 | 隐式短；显式按你设的 TTL | 普通输入价 + 存储费 | 0.1× |
| DeepSeek | 自动，磁盘级前缀缓存 | 64 token 粒度 | 数小时到数天 | 普通输入价 | 约 0.02× |

Table: 四家的 prompt cache 机制

缓存的顺序是 `tools → system → messages`（Anthropic 明写，其余同理）：改工具定义会让 system 与消息全部失效，改 system 会让消息失效。这就是[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)说"工具定义放在稳定的前缀位置"的原因。

### 3. 写入为什么收费，什么时候划算

OpenAI（GPT-5.6 起）与 Anthropic 对**写入**收 1.25× 的价：把 KV 存下来有存储与管理成本，供应商要你为"可能用不上"的缓存付一点保证金。收支平衡的算术（以 1.25× 写、0.1× 读为例）：

- 写一次 + 读一次 = 1.25 + 0.1 = 1.35×，对比不缓存处理两次 = 2×。**读一次就回本。**
- 写一次 + 读九次 = 1.25 + 0.9 = 2.15×，对比 10×。
- Anthropic 的 1 小时缓存写 2×：写一次 + 读一次 = 2.1×，对比 2×，**不回本**；读两次 = 2.2× 对比 3×，回本。所以 1 小时 TTL 适合"确定会被反复读、但间隔可能超过 5 分钟"的前缀（低频用户的会话、后台任务的 system）。

不划算的情况只有一种：前缀只用一次。典型是单次批处理任务里每条请求都带不同的长文档——那不是缓存的场景，是批处理（第五章）的场景。

```mermaid
%% 图：同一个前缀被处理 n 次的累计费用（以不缓存处理一次为 1）——不缓存是一条 45° 直线；5 分钟缓存写 1.25 读 0.1，第 2 次就低于不缓存；1 小时缓存写 2，要到第 3 次才回本
%%{init: {"xyChart": {"width": 760, "height": 340, "plotReservedSpacePercent": 60}, "themeVariables": {"xyChart": {"plotColorPalette": "#c0392b, #5b8fd6, #4d9a5c"}}}}%%
xychart-beta
    title "同一前缀处理 n 次的累计费用（单位：一次全价 prefill）"
    x-axis "处理次数 n" [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y-axis "累计费用" 0 --> 10
    line [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    line [1.25, 1.35, 1.45, 1.55, 1.65, 1.75, 1.85, 1.95, 2.05, 2.15]
    line [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9]
```

红线不缓存，蓝线 5 分钟 TTL，绿线 1 小时 TTL。蓝线在 n = 2 就穿到红线下方，绿线要到 n = 3；之后两条缓存线几乎平着走——这就是「二次项系数乘 0.1」在下一章的样子。

### 4. 命中率是一个要监控的指标

命中率 = $$n_{\text{hit}} / (n_{\text{in}} + n_{\text{hit}} + n_{\text{write}})$$。多轮对话与 agent 场景下正常值在 70–90%；掉到 30% 以下通常是三件事之一：前缀里混进了动态内容、历史被修改（见[《推理模型的 API》的「对缓存与多轮成本的影响」一节](/reasoning-models-as-components-thinking-effort-and-state.html#五对缓存与多轮成本的影响)）、请求间隔超过 TTL。排查时把请求体打印出来，看 tools 与 system 之前有没有混进任何动态内容；命中率的目标是 70% 以上。Anthropic 静默不缓存不足门限的块，OpenAI 也只在达到 1,024 token 后开始——一个 800 token 的 system prompt 永远不会被缓存，这不是 bug。

## 四、输出侧：可见输出与思考

输出价是输入价的 4–6 倍，且不能缓存。控制输出成本只有三个手段：

- **控制思考**：effort 选档（见[《推理模型的 API》](/reasoning-models-as-components-thinking-effort-and-state.html)）。这是推理模型上最大的一项。
- **控制回答长度**：在 prompt 里要求简洁、用结构化输出去掉寒暄、`max_tokens` 兜底（但截断有代价，见[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)）。
- **别让模型输出可以由代码产出的东西**：让它返回一个 id 而不是复述整条记录，返回 diff 而不是整个文件。

**一次 agent 任务里，输出侧的成本常常小于输入侧**。20 步的循环，每步输入是累积的历史（几万 token），输出是几千 token 的思考加几百 token 的调用——输入 token 总量是输出的 5–10 倍，但输入大半命中缓存打一折，两边最后差不多。所以两边都要看。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：一次 20 步 agent 任务的账，输入侧与输出侧各占一半——输入 token 总量是输出的 5–10 倍，但大半命中缓存打一折；输出（思考 + 调用）不到输入的十分之一，却按 4–6 倍的输出价全价计
flowchart TB
    subgraph IN["输入侧：每步读累积的历史"]
        direction TB
        I1["20 步 × 几万 token ≈ 60 万 token"] --> I2["其中 80–90% 命中缓存 → 0.1×"] --> I3["等效全价 ≈ 10 万 token × 输入价"]
    end
    subgraph OUT["输出侧：每步的思考 + 调用"]
        direction TB
        O1["20 步 × 3,000 思考 + 300 调用 ≈ 6.6 万 token"] --> O2["不能缓存，全价"] --> O3["6.6 万 token × 输出价（= 5 × 输入价）"]
    end
    I3 & O3 --> EQ["<b>两边差不多：都要看</b><br/>输入侧靠缓存 + 压缩，输出侧靠 effort"]
    classDef inp fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef outp fill:#fdecea,stroke:#c0392b,color:#222
    classDef n fill:#eef6ff,stroke:#5b8fd6,color:#222
    class I1,I2,I3 inp
    class O1,O2,O3 outp
    class EQ n
```

## 五、折价与加价

### 1. 批处理：50%，24 小时

四家都有批处理接口（OpenAI Batch、Anthropic Batch、Gemini Batch、DeepSeek 无独立批处理但有峰谷），价格 **50%**，代价是**异步**——提交一批请求，供应商在 24 小时内（通常几小时）返回结果。适合的场景：离线评测（[《选型》](/model-selection-beyond-leaderboards.html)里的评测集跑分一律走 Batch，省一半）、数据回填、每日报告生成、embedding 全量重算。不适合任何用户在等的场景。Anthropic 在 Opus 5 的批处理上还提供了 300K 的最大输出（beta），比在线的 128K 高。

### 2. Flex 与 Priority：用延迟换价格，或反过来

OpenAI 的 Flex processing 与 Gemini 的 Flex inference 是"同步但可能排队"的折价档（OpenAI 50%）：请求走低优先级队列，高峰时可能返回资源不可用要你重试。反方向是 Priority / Fast mode：GPT-6 Astra 的 Fast mode 2× 价格换最多 2× 速度；Anthropic 的 Opus 4.6 Fast mode 是标准价的 6 倍（\$30 / \$150）；Gemini 有 Priority inference。这三档加上标准档，是同一个模型的四个价格，按**延迟要求**选：用户在等 → 标准或 Priority；后台 → Flex；离线 → Batch。

### 3. 峰谷：DeepSeek 的定价

DeepSeek 自 2026 年 8 月起按时段计价：工作日 UTC 01:00–04:00 与 06:00–10:00（北京时间 09–12、14–18，正是中国的工作时间）为峰时，价格是闲时的 2 倍；周末全部闲时。V4.1 Flash 闲时 \$0.15 / \$0.60、峰时 \$0.30 / \$1.20。这是把 GPU 集群的负载曲线直接写进价目：应用侧可做的事是把批处理与非紧急任务调度到闲时（中国时区的用户放到北京时间 18 点之后）——DeepSeek 自己的说法是"鼓励用户根据实际使用情况调整任务时间"。

### 4. 长上下文加价

KV cache 随上下文线性增长、注意力计算随上下文平方增长（《现代 LLM 结构》系列的[《Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)），供应商把这个成本写成阶梯价：OpenAI 对超过 272K 输入 token 的请求，输入与缓存价 2×、输出价 1.5×，**对整个请求生效**（不是超出部分）；Gemini 3.1 Pro 在 200K 以上输入价 2×、输出 1.5×。Anthropic 的 5 系列 1M 上下文是默认且唯一的档，没有阶梯。所以"把 300K 的资料塞进 GPT-6 Astra"不只是 300K × \$10，是 300K × \$20 加输出 × \$75；[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)讲的有效上下文问题在这里有了价格。

### 5. 区域与推理位置

Anthropic 的价目表区分 Global 与 US-only inference（后者 +10%）；Gemini 的 Vertex 价目区分 Global 与非 Global 区域（后者约 +10%）。数据驻留要求（《生产化与运营》的治理）直接体现为 10% 的加价。

### 6. 多模态输入

图片按面积折算 token。Anthropic 的公式约为宽 × 高 ÷ 750，一张 1024 × 1024 的图约 1,400 token；OpenAI 按 512 像素的 tile 计，一张 1024² 高清图几百到上千 token；Gemini 按固定 token 每图（历史上 258）或按 tile。音频按秒折算。这些数字都在各家的 token 计数文档里；账上的含义是**一张图 ≈ 一页文字**，一个上传十张截图的请求就是一万 token 的输入。视频按帧采样后累加，一分钟视频可以是几万 token。共享《现代 LLM 结构》的《多模态：vision encoder 的算量与 image token 的 KV 代价》讲多模态成本的来源。

## 六、多轮对话：二次增长与缓存

### 1. 不做缓存时

设 system + 工具定义为 $$S$$ token，每轮新增（用户消息 + 模型回答）平均 $$m$$ token。第 $$k$$ 轮请求的输入是 $$S + (k-1) m$$。$$N$$ 轮的输入总量：

$$
\sum_{k=1}^{N} \left[ S + (k-1) m \right] = N S + \frac{N(N-1)}{2} m
$$

**二次项**来自历史被反复传输与 prefill。取 $$S = 5{,}000$$、$$m = 500$$、$$N = 40$$：$$40 \times 5{,}000 + 780 \times 500 = 200{,}000 + 390{,}000 = 590{,}000$$ 输入 token。用 Sonnet 5 的 \$2 算是 \$1.18，其中历史部分 \$0.78 占三分之二。第 40 轮单次请求 24,500 token 是第 1 轮的近 5 倍。

### 2. 做缓存时

缓存命中后，每轮只有**新增**的部分是未缓存输入，之前的全部按读价。第 $$k$$ 轮：新增 $$m$$（上一轮的回答与本轮的用户消息；首轮是 $$S$$ + 首条用户消息）按写入价（若有）计一次，其余 $$S + (k-2) m$$ 按读价。以 0.1× 读、1.25× 写计，$$N$$ 轮输入的等效全价 token：

$$
\approx 1.25 \left( S + N m \right) + 0.1 \left[ (N-1) S + \frac{(N-1)(N-2)}{2} m \right]
$$

代入同样的数：$$1.25 \times 25{,}000 + 0.1 \times (195{,}000 + 741 \times 500) = 31{,}250 + 0.1 \times 565{,}500 = 87{,}800$$ 等效 token，是不缓存的 **15%**。二次项没有消失，但系数乘了 0.1；对 Fable 5.1（0.025×）或 DeepSeek（0.02×）系数更小，二次项几乎被抹平——这就是两家降读价时说的"agent 场景缓存费用占比最高"。

```mermaid
%% 图：40 轮对话的累计输入费用（等效全价 token，千）——不缓存是一条抛物线，到第 40 轮累计 590K；缓存（读 0.1×、写 1.25×）把它压成接近直线，累计 88K，是前者的 15%；S = 5,000、m = 500
%%{init: {"xyChart": {"width": 760, "height": 340, "plotReservedSpacePercent": 60}, "themeVariables": {"xyChart": {"plotColorPalette": "#c0392b, #5b8fd6, #4d9a5c"}}}}%%
xychart-beta
    title "累计输入费用随轮数增长（等效全价 token，千；S = 5,000，m = 500）"
    x-axis "轮数 N" [1, 5, 10, 15, 20, 25, 30, 35, 40]
    y-axis "等效全价 token（千）" 0 --> 600
    line [5, 30, 72, 128, 195, 275, 368, 472, 590]
    line [7, 12, 19, 27, 37, 48, 60, 73, 88]
```

红线不缓存、蓝线缓存。第 1 轮蓝线反而略高（写入价 1.25×），从第 2 轮起就反超，往后差距按平方拉开。

![每轮输入的构成：命中与写入](/img/in-post/token-cost-ledger-prefix-cache-rows.svg)

任何一处修改（改 S、删中间一轮、换工具定义）都一样：从改动处起全部变成未缓存 + 写入。

### 3. 前提

这个 15% 依赖三个前提，破坏任何一个都退回二次增长：

1. **历史只追加不修改**（见[《推理模型的 API》的「对缓存与多轮成本的影响」一节](/reasoning-models-as-components-thinking-effort-and-state.html#五对缓存与多轮成本的影响)）。
2. **请求间隔小于 TTL**（5 分钟内下一轮；用户离开十分钟再回来，第一次请求要重写整个前缀）。
3. **前缀里没有动态内容**。

多轮对话的成本优化，一半是缓存机制，一半是不要破坏它。

### 4. 历史压缩是另一半

缓存把系数压到 0.1，但第 $$k$$ 轮的输入长度仍是 $$S + (k-1) m$$——[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)讲的有效上下文问题与本章的长上下文加价门限都在逼近。所以长对话还要做历史压缩：到某个长度把早期轮次摘要成一段（《Prompt 与上下文工程》、《工具、Agent 与 harness》的 compaction）。压缩会让缓存失效一次（前缀变了），之后以更短的前缀重新累积。两者是配合关系：缓存管每轮的价，压缩管每轮的量。

## 七、延迟的分解

### 1. 一次调用的时间线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：一次调用的时间线：排队 → prefill → 思考 → 首个可见 token（TTFT 结束）→ decode → 最后一个 token
flowchart TB
    Q["<b>排队</b><br/>• 供应商侧的负载<br/>• 你的限流队列"] --> P["<b>prefill</b><br/>• 读完整上下文，∝ 未缓存输入长度<br/>• 命中缓存的前缀跳过"]
    P --> T["<b>思考</b><br/>• ∝ 思考 token 数 × 每 token 时间<br/>• 由 effort 决定"]
    T --> F(["首个可见 token（TTFT 在此结束）"])
    F --> D["<b>decode</b><br/>• 每 token 一步，速度由内存带宽决定<br/>• 总时长 ∝ 输出 token 数"]
    D --> E(["最后一个 token（总时长）"])

    classDef seg fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    classDef mark fill:#f0f0f0,stroke:#888,color:#222
    class Q,P,T,D seg
    class F,E mark
```

**TTFT** = 排队 + prefill + 思考。**总时长** = TTFT + 输出 token 数 × 每 token 时间（TPOT）。用户在流式界面里感知的是 TTFT 与 TPOT（字出来得快不快），非流式界面感知的是总时长。

### 2. 每一段由什么决定

| 段 | 决定因素 | 你能做的 |
|---|---|---|
| 排队 | 供应商当时的负载；你自己客户端的并发限制与限流重试 | 选 Priority / Fast 档<br/>控制自己的并发<br/>避开峰时 |
| prefill | 未缓存输入的长度（compute-bound：算力决定，长上下文线性变慢）；缓存命中的前缀直接跳过 | 缓存前缀<br/>缩短上下文<br/>检索代替堆料 |
| 思考 | 思考 token 数 × TPOT | effort 选档 |
| decode | 每 token 一次前向，读一遍权重与 KV——memory-bound，速度由 GPU 内存带宽与模型大小决定，与你的输入几乎无关 | 小模型更快<br/>要求简洁<br/>Fast mode |

Table: 延迟各段的决定因素

prefill 为什么是 compute-bound 而 decode 是 memory-bound，见《大模型推理系统揭秘》系列的[《为什么 LLM Serving 比传统 DL 推理难？》](/why-llm-serving-is-hard.html)与[《如何衡量一个 LLM Serving 系统？》](/how-to-measure-llm-serving.html)；结论是：**输入长度影响 TTFT，输出长度影响总时长，模型大小影响 TPOT**。一个 TTFT 异常长的请求，先查这三样：输入是不是很长且没命中缓存、effort 是不是高、供应商是不是在排队（看状态页与 429 / 529 比例）。

### 3. 量级

2026 年公开 API 的典型量级（因模型、负载而异，只作为判断异常的参照）：命中缓存的短请求 TTFT 几百毫秒；50K 未缓存输入的 prefill 秒级；`high` effort 的思考几秒到几十秒；TPOT 从小模型的十几毫秒到大模型的几十毫秒——也就是每秒 20–80 个 token。一个 800 token 的回答在 30 ms/token 下要 24 秒，用户不开流式会认为它卡死了。这是[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html#1-为什么流式是默认)说"流式是默认"的原因。

### 4. 尾延迟

p50 与 p99 的差通常来自排队与重试，不来自模型。一个 p50 = 2 s、p99 = 20 s 的接口，p99 那些请求多半是被限流后退避重试的（见[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)），或者赶上了供应商的过载。延迟 SLO 要按分位数定，并把重试的时间算进去。

## 八、每任务成本与预算

### 1. 从每 token 到每任务

价目是每 token 的，产品关心的是每任务的：一次客服会话、一次代码修改、一份报告。每任务成本 = 调用次数 × 每次调用成本，而调用次数在 agent 场景里是不确定的（模型决定循环几步）。所以要在 trace（《评测、可观测与可追溯》）里按任务聚合四类 token 与思考 token，得到每任务成本的**分布**——p50 与 p95 都要看，agent 任务的 p95 常常是 p50 的 5–10 倍（那些走了弯路的轨迹）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：从每 token 价到每任务成本——一次任务 = 不确定步数的调用，每次调用 = 五项 token × 价目；在 trace 里按任务聚合后看的是分布：p50 是正常轨迹，p95 是走了弯路的那 5%，常是 p50 的 5–10 倍
flowchart TB
    P["<b>价目表</b><br/>每百万 token 的五个价"] --> C["<b>一次调用的成本</b><br/>五项 usage × 单价"]
    C --> T["<b>一次任务</b><br/>= 模型决定的 N 次调用<br/>N 不确定"]
    T --> A["<b>trace 里按 task_id 聚合</b><br/>（《评测、可观测与可追溯》）"]
    A --> D1["<b>p50：正常轨迹</b><br/>例：8 步，0.12 美元"]
    A --> D2["<b>p95：走弯路的轨迹</b><br/>例：40 步，0.9 美元"]
    D1 & D2 --> B["<b>预算与降级按 p95 定</b><br/>比模型时比每任务成本，不比每 token 价"]
    classDef step fill:#fff7e0,stroke:#c98a00,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef n fill:#eef6ff,stroke:#5b8fd6,color:#222
    class P,C,T,A step
    class D1 ok
    class D2 bad
    class B n
```

一个便宜的模型不一定便宜：如果它需要更多步才完成任务、或者完成率低要人工兜底，每任务成本可能更高。OpenAI 为 GPT-6 Astra 的定价辩护时说的正是这个——"训练它用更少的 token、更少的重试完成任务"，所以"每任务价格"才是该比的。这个论点是否成立要用你的评测集验证（见[《选型》](/model-selection-beyond-leaderboards.html)），但比较的单位是对的。

### 2. 把成本公式写成 cost()

下面二十几行把成本公式写成函数 `cost()`，价目表单独放在一个字典里；用它算[自测](#十自测)第 1 题的那个请求：

```python title="cost()：一次调用的美元成本"
# 价目：美元 / 百万 token。数字取自本文第二章的价目表（2026 年 9 月），换模型只改这张表
PRICES = {
    "claude-opus-5": {"input": 5.00, "cache_read": 0.50, "cache_write": 6.25, "output": 25.00},
}

def cost(usage: dict, model: str) -> float:
    """一次调用的美元成本。usage 的五个字段对应成本公式的五项。"""
    p = PRICES[model]
    micro_usd = (
        usage.get("input_uncached", 0) * p["input"]
        + usage.get("cache_read", 0) * p["cache_read"]
        + usage.get("cache_write", 0) * p["cache_write"]
        # 思考 token 按输出价计费
        + (usage.get("output", 0) + usage.get("thinking", 0)) * p["output"]
    )
    return micro_usd / 1_000_000

hit = {"cache_read": 3000, "input_uncached": 500, "thinking": 2000, "output": 400}
miss = {"cache_write": 3000, "input_uncached": 500, "thinking": 2000, "output": 400}
for name, usage in [("system 命中缓存", hit), ("system 未命中、本次写入", miss)]:
    c = cost(usage, "claude-opus-5")
    out = (usage["thinking"] + usage["output"]) * 25 / 1_000_000
    print(f"{name}: ${c:.4f}，其中输出侧 ${out:.3f}，占 {out / c:.0%}")
```

```text title="运行输出（Python 3.12，只用标准库）"
system 命中缓存: $0.0640，其中输出侧 $0.060，占 94%
system 未命中、本次写入: $0.0813，其中输出侧 $0.060，占 74%
```

命中缓存时是 \$0.064，其中 94% 花在思考与回答上；system 没命中时多出的 \$0.017 全在输入侧。接到自己的系统里时，把每次响应的 `usage` 字段映射成这五个键、按天汇总，再与账单核对。生产里的版本还要带上区域与档位（`cost(usage, model, region, tier)`），价目表放配置而不是代码里。

### 3. 预算与告警

- 按功能 / 按用户 / 按租户设 token 预算（《生产化与运营》），超出告警或降级到便宜的模型；
- 每天用 usage 字段汇总与账单核对，差异超过 5% 要查（常见原因：漏记了思考 token、漏记了服务端工具的调用费、Batch 与在线混在一起）；
- 缓存命中率、思考占比、平均轮次、p95 每任务成本四个指标上仪表盘。

## 九、本文小结

- 成本公式有五项：未缓存输入、缓存命中、缓存写入、可见输出、思考；每一项都在 `usage` 里有对应字段，用它核对账单。
- 2026 年 9 月四家价目跨三个量级；输出价是输入价的 4–6 倍；缓存读价是输入价的 1/10 到 1/50。
- 缓存的是逐字节相同前缀的 KV；顺序 tools → system → messages；OpenAI 与 Anthropic 对写入收 1.25×（1 小时 TTL 2×），读一次就回本；不足最小长度（按模型 1,024 token 起）的块静默不缓存。
- 折价：Batch 50% 异步、Flex 50% 可能排队、峰谷（DeepSeek 峰时 2×）；加价：长上下文（OpenAI >272K 输入 2× 输出 1.5×，Gemini 3.1 Pro >200K）、Fast mode（2× 到 6×）、区域（+10%）。
- 多轮对话不缓存时输入总量是 $$NS + N(N-1)m/2$$，二次增长；缓存把二次项系数乘 0.1，总量降到约 15%，前提是历史只追加、间隔小于 TTL、前缀无动态内容；长度本身要靠压缩。
- TTFT = 排队 + prefill（∝ 未缓存输入）+ 思考（∝ effort）；总时长由输出 token 数 × TPOT 主导，TPOT 由模型大小决定；p99 多来自排队与重试。
- 比较模型要用每任务成本的分布，不用每 token 价。

**落地顺序**：

1. 把成本公式写成 `cost(usage, model, region, tier)`，价目表放配置，每天用 usage 汇总核对账单（[第八章](#八每任务成本与预算)）。
2. 审计前缀：打印请求体，确认 tools 与 system 之前没有动态内容，命中率做到 70% 以上（[第三章](#三输入侧缓存的账)）。
3. 用自己的 $$S$$、$$m$$、典型 $$N$$ 代入第六章的两个公式，看缓存省了多少、还剩多少要靠压缩（[第六章](#六多轮对话二次增长与缓存)）。
4. 给每类请求选延迟档：用户在等走标准，后台走 Flex，离线和评测集跑分走 Batch（[第五章](#五折价与加价)）。
5. TTFT 异常时按输入长度与命中率、effort、供应商状态三段排查（[第七章](#七延迟的分解)）。
6. 按任务而不是按 token 报成本，看分布不看均值（[第八章](#八每任务成本与预算)）。

## 十、自测

1. 一个请求在 Claude Opus 5 上：system 3,000 token（已缓存，5 分钟 TTL 内）、新增用户消息 500 token、思考 2,000、回答 400。用 2026 年 9 月价目算成本，并算出如果 system 没有命中缓存要多花多少。

   <details markdown="1">
   <summary>答案</summary>
   命中：3,000 × 0.50 + 500 × 5 + 2,400 × 25 = 1,500 + 2,500 + 60,000 = 64,000 微美元 = \$0.064。未命中（且本次写入，1.25×）：3,000 × 6.25 = 18,750 替代 1,500，多花 17,250 微美元 ≈ \$0.017，总 \$0.081。注意即使命中，输出侧（\$0.060）仍占 94%——这个请求的成本主要在思考。详见[第二章](#二成本公式与价目)、[第四章](#四输出侧可见输出与思考)。
   </details>

2. Anthropic 的 1 小时缓存写入价是 2×。一个前缀在写入后被读了一次就不再使用，与不缓存相比是省了还是亏了？至少读几次才回本？5 分钟 TTL 呢？

   <details markdown="1">
   <summary>答案</summary>
   1 小时：写 2× + 读 0.1× = 2.1×，不缓存两次 = 2×，亏 0.1×；读两次 2.2× 对比 3×，回本——至少读 2 次。5 分钟：写 1.25× + 读 0.1× = 1.35× 对比 2×，读 1 次就回本。详见[第三章](#三输入侧缓存的账)。
   </details>

3. 一个客服应用 system + 工具定义 8,000 token，每轮新增 400 token，平均 25 轮。不做缓存与做缓存（0.1× 读、1.25× 写）各是多少等效全价输入 token？

   <details markdown="1">
   <summary>答案</summary>
   不缓存：$$25 \times 8{,}000 + \frac{25 \times 24}{2} \times 400 = 200{,}000 + 120{,}000 = 320{,}000$$。缓存：$$1.25 \times (8{,}000 + 25 \times 400) + 0.1 \times (24 \times 8{,}000 + \frac{24 \times 23}{2} \times 400) = 1.25 \times 18{,}000 + 0.1 \times (192{,}000 + 110{,}400) = 22{,}500 + 30{,}240 = 52{,}740$$，约为不缓存的 16.5%。详见[第六章](#六多轮对话二次增长与缓存)。
   </details>

4. 某接口 p50 TTFT 为 0.8 s，某天起 p50 变成 6 s，输出速度不变。按本文的分解列出三个最可能的原因与各自的检查方法。

   <details markdown="1">
   <summary>答案</summary>

   1. 缓存失效：有人在 system 前缀里加了动态内容或改了工具定义——看命中率是否骤降。
   2. effort 变了：模型升级把 thinking 默认开启（如迁到 Sonnet 5）或有人调高了 effort——看思考 token 数。
   3. 供应商排队：负载高或过载——看状态页与 429 / 529 比例，以及是否只在特定时段。

   输出速度不变排除了 decode 侧与模型大小的变化。详见[第七章](#七延迟的分解)。
   </details>

5. 把 300K token 的资料一次放进 GPT-6 Astra，输出 2,000 token（含思考）。成本多少？如果先检索出最相关的 20K 再放进去呢？

   <details markdown="1">
   <summary>答案</summary>
   300K 超过 272K 门限，整个请求输入 2×、输出 1.5×：300,000 × 20 + 2,000 × 75 = 6,000,000 + 150,000 = \$6.15。20K：20,000 × 10 + 2,000 × 50 = 200,000 + 100,000 = \$0.30，约 1/20；同时避开了[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)讲的有效上下文问题与 prefill 的秒级 TTFT。详见[第五章](#五折价与加价)。
   </details>

[^q0]: $$C = n_{\text{in}} p_{\text{in}} + n_{\text{hit}} p_{\text{hit}} + n_{\text{write}} p_{\text{write}} + (n_{\text{out}} + n_{\text{think}}) p_{\text{out}}$$，五项都在 `usage` 里有字段；长上下文加价对整个请求乘系数。2026 年 9 月每百万 token：GPT-6 Astra \$10 / \$50（读 \$1、写 \$12.5），GPT-5.6 Sol \$4 / \$20、Terra \$2 / \$12、Luna \$0.20 / \$1.20；Claude Fable 5.1 \$10 / \$50（读 \$0.25）、Opus 5 \$5 / \$25、Sonnet 5 \$2 / \$10、Haiku 4.5 \$1 / \$5；Gemini 3.8 Flash \$0.75 / \$3.75（引入价，2027 年翻倍）、3.1 Pro \$2 / \$12（>200K 翻倍）；DeepSeek V4.1 Flash 闲时 \$0.15 / \$0.60、读 \$0.003、峰时 ×2。跨度三个量级，输出价是输入价的 4–6 倍，读价是输入价的 1/10–1/50。详见[第二章](#二成本公式与价目)。

[^q1]: 缓存存的是前缀的 KV cache，供应商要为存储与管理付成本，所以 OpenAI（GPT-5.6 起）与 Anthropic 对写入收 1.25×（Anthropic 1 小时 TTL 收 2×）作为"可能用不上"的保证金；Gemini 收按小时的存储费，DeepSeek 不收。收支平衡：写 1.25× + 读 0.1× = 1.35× 对比不缓存两次 2×，读一次就回本；1 小时 TTL 写 2× 要读两次才回本。不划算的只有前缀只用一次的场景（那是批处理的场景）。前提是前缀逐字节相同、达到最小长度（按模型 1,024 token 起，不足静默不缓存）、间隔在 TTL 内。详见[第三章](#三输入侧缓存的账)。

[^q2]: 第 $$k$$ 轮请求的输入是 $$S + (k-1)m$$（system 加累积历史），$$N$$ 轮的总输入是 $$NS + N(N-1)m/2$$——历史被反复传输与 prefill 产生二次项。$$S = 5{,}000$$、$$m = 500$$、$$N = 40$$ 时 590,000 token，历史占三分之二。做缓存后每轮只有新增部分是未缓存（写入 1.25×），其余按读价 0.1×，等效 87,800 token，约为不缓存的 15%——二次项没消失但系数乘了 0.1，Fable 5.1（0.025×）与 DeepSeek（0.02×）更小。前提：历史只追加不修改、请求间隔小于 TTL、前缀无动态内容。长度本身仍要靠历史压缩控制。详见[第六章](#六多轮对话二次增长与缓存)。

[^q3]: TTFT = 排队（供应商负载 + 你的限流队列）+ prefill（∝ 未缓存输入长度，compute-bound，命中缓存的前缀跳过）+ 思考（∝ 思考 token 数，由 effort 决定）。总时长 = TTFT + 输出 token 数 × TPOT；TPOT 由 decode 的 memory-bound 性质决定——每 token 读一遍权重与 KV，速度取决于 GPU 带宽与模型大小，与输入几乎无关，2026 年典型每秒 20–80 token。所以输入长度影响 TTFT、输出长度影响总时长、模型大小影响 TPOT；p99 多来自排队与重试。TTFT 异常先查输入长度与命中率、effort、供应商状态。详见[第七章](#七延迟的分解)。
