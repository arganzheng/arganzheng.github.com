---
layout: post
series: production-and-operations
title: "生产化与运营（01）：模型网关——所有调用经过的一层"
subtitle: "The Model Gateway: The Layer Every Call Goes Through"
tags: [AI, LLM, AI-Application, Production, Gateway, LiteLLM]
catalog: true
date: 2026-11-24
---

一个团队有十二个服务各自调模型，每个服务的环境变量里有一份供应商 API key；某个 key 被写进了日志、日志被同步到第三方；月底账单是一个总数，没人知道哪个功能花了多少；供应商限流时十二个服务各自重试，把限流打得更狠；想加一个 fallback 供应商，要改十二处。这些问题的共同解是一层**模型网关**：所有模型调用经过它，供应商 key 只在它那里，路由、限流、归因、日志在一处。

本篇要回答的核心问题是：

> **网关做哪七件事，各解决什么事故？[^q0] LiteLLM、OpenRouter、Cloudflare AI Gateway 一类各是什么定位、怎么选？[^q1] 什么时候自建，网关的边界在哪？[^q2]**

## 一、总览

本篇按「网关做什么 → 怎么得到它 → 它不做什么」展开。第二章逐项讲七项职责，每项对应一类事故。第三、四章讲怎么得到这样一层：先看市面上的选项各是什么定位，现成的不满足时再自建；自建或自托管之后，网关本身成了所有 AI 功能的单点，第四章后半讲它的多实例部署、故障时的降级与旁路、流式透传。第五章划出边界：网关不碰业务逻辑、不改请求体，agent 运行时在它之上。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：七项职责定义网关做什么，选项与自建回答怎么得到它，边界划出它不做什么
flowchart TB
    C2["<b>七项职责（第二章）</b><br/>• 认证与密钥、路由与 fallback、限流与配额<br/>• 缓存、成本归因、日志与脱敏、供应商抽象<br/>• 按 token 限流：预扣再结算"]
    subgraph GET["怎么得到这一层（第三、四章）"]
        direction TB
        C3["<b>选项与定位（第三章）</b><br/>• LiteLLM、OpenRouter、Cloudflare AI Gateway<br/>• Portkey / Helicone、云网关、自建<br/>• 七条判据"]
        C4["<b>自建（第四章）</b><br/>• 理由：合规、特殊路由、规模<br/>• 最小集：反向代理 + 七项<br/>• 混合：薄自建层 + LiteLLM<br/>• 多实例：限流与预算状态共享、原子预扣<br/>• 故障：依赖坏了按职责放行或拦下，应急网关做旁路<br/>• 流式逐事件透传，发布时排空长连接"]
        C3 -->|"现成的不满足时"| C4
    end
    C5["<b>网关的边界（第五章）</b><br/>• 不做业务逻辑、不改请求体<br/>• 不替应用决定 fallback 语义<br/>• agent 运行时在网关之上"]
    C2 -->|"这七件事谁来做"| C3
    C4 -->|"选型也好、自建也好，都要守住"| C5
    classDef duty fill:#eef6ff,stroke:#5b8fd6,color:#222;
    classDef get fill:#fff7e0,stroke:#c98a00,color:#222;
    classDef edge fill:#eefaf0,stroke:#4d9a5c,color:#222;
    class C2 duty;
    class C3,C4 get;
    class C5 edge;
```

**说明**：

- **七项职责**：应用只拿网关凭据、只写逻辑模型名；路由与 fallback、按 token 的限流、缓存、归因、脱敏都在网关一处做，供应商抽象只统一公分母（[第二章](#二七项职责)）。
- **选项与定位**：自托管的 LiteLLM、托管的 OpenRouter、边缘的 Cloudflare AI Gateway、以可观测为主的 Portkey / Helicone、云网关，按自托管、延迟、覆盖、归因粒度等七条判据选（[第三章](#三选项与定位)）。
- **自建**：合规、特殊路由或规模要求自建时，最小集是一个反向代理加七项；常见的是薄自建层做合规相关的事，后面接 LiteLLM。自己运行网关就要让它高可用：限流桶、美元预算、并发数放共享存储并原子预扣；依赖坏了按「放行会出什么事」决定放行还是拦下；整体不可用时切到另一故障域的应急网关，而不是让应用直连供应商；流式逐事件透传、超时对齐、发布时排空（[第四章](#四自建)）。
- **网关的边界**：不碰 prompt 组装与检索、不改请求体、不替应用决定 fallback 语义、不默认语义缓存，自身要高可用；工具执行与权限在 agent 运行时里（[第五章](#五网关的边界)）。

### 1. 七项职责

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：模型网关的位置：十二个服务经它调三家供应商，供应商 key 只在网关
flowchart TB
    subgraph APPS["十二个服务"]
        direction LR
        A1["客服"] --- A2["搜索"] --- A3["报告 agent"] --- A4["…"]
    end
    APPS -- "逻辑模型名 chat-default<br/>网关凭据（按服务 / 租户发）" --> GW["<b>模型网关</b><br/>1. 认证与密钥<br/>2. 路由与 fallback<br/>3. 限流与配额<br/>4. 缓存<br/>5. 成本归因<br/>6. 日志与脱敏<br/>7. 供应商抽象"]
    GW -- "供应商 key 只在这里" --> P1["OpenAI"] & P2["Anthropic"] & P3["自托管 vLLM"]
    GW -. "限流时统一退避，不是十二个服务各自重试" .-> P1

```


| 职责 | 解决的事故 | 关联的层 |
|---|---|---|
| 认证与密钥 | key 散落、泄露、轮换要改多处 | [《安全》](/security-prompt-injection-supply-chain-and-data-exfiltration.html)的密钥管理 |
| 路由与 fallback | 供应商锁死、故障无退路 | 《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)的方向性 |
| 限流与配额 | 一个功能打爆整体配额；账单失控 | 《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)令牌桶、[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)的预算 |
| 缓存 | 重复请求重复花钱 | 《Prompt 与上下文工程》的[《prompt caching 与上下文的排列》](/prompt-caching-and-context-layout.html)（供应商侧缓存是另一件事） |
| 成本归因 | 不知道钱花在哪 | [《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html) |
| 日志与脱敏 | trace 散落、PII 进日志 | 《评测、可观测与可追溯》的[《trace》](/tracing-spans-opentelemetry-genai-conventions-and-tooling.html) |
| 供应商抽象 | 换模型改每处调用 | 《模型作为组件》的[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)（抽象有边界） |

Table: 网关的七项职责

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、七项职责](#二七项职责) | 认证与密钥、路由与 fallback、限流与配额（按 token 的令牌桶）、缓存、成本归因、日志与脱敏、供应商抽象 |
| [三、选项与定位](#三选项与定位) | 网关选项与定位 |
| [四、自建](#四自建) | 理由、最小集、混合、多实例与共享的限流状态、故障时的旁路与降级、流式透传与发布排空 |
| [五、网关的边界](#五网关的边界) | 不该做、与 harness 的关系 |
| [六、本文小结](#六本文小结) | 全篇要点、落地顺序 |
| [七、自测](#七自测) | 7 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、七项职责

### 1. 认证与密钥

应用拿**网关的凭据**（按服务 / 租户 / 功能发放，可随时吊销），供应商的 key **只在网关**。收益：

- 轮换在一处；
- 泄露一个应用凭据只影响它自己的配额；
- 供应商 key 不会出现在应用日志与工作区（PocketOS 的第二环——《工具、Agent 与 harness》的[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)）。

网关的凭据本身要能表达范围（哪些模型、多大配额、哪些功能）。

### 2. 路由与 fallback

应用请求一个**逻辑模型名**（`chat-default`、`reasoning-high`、`cheap-classifier`），网关映射到具体供应商与快照——换模型改一处配置。fallback 链按《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)的方向性：同模型重试 → 同家族降档 → 跨供应商（**推理状态、加密压缩 item、工具方言不能跟着切**——网关要知道哪些请求不可跨供应商，或让应用声明）→ 非模型路径（应用侧）。故障检测：错误率、超时、429 的滑动窗口；熔断与半开（《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：逻辑模型名到供应商的路由表——应用只写 chat-default / reasoning-high / cheap-classifier；网关把它映射到具体快照并挂一条 fallback 链：同模型重试 → 同家族降档 → 跨供应商（只对无状态请求；会话中途带推理状态的请求声明「绑定供应商」不可跨）→ 返回错误让应用走非模型路径；换模型只改这张表
flowchart TB
    APP["<b>应用请求</b><br/>• model = chat-default<br/>• 标签：租户、功能、prompt v12<br/>• 会话中途？绑定供应商"] --> GW["网关路由表"]
    GW -->|"chat-default"| M1["claude-sonnet-5"]
    GW -->|"reasoning-high"| M2["gpt-5.6-sol · effort high"]
    GW -->|"cheap-classifier"| M3["gemini-3.5-flash-lite"]
    M1 -->|"① 429 / 5xx：同模型重试"| M1
    M1 -->|"② 容量 / 超时：同家族降档"| F1["claude-haiku-4-5"]
    F1 -->|"③ 整家不可用 · 且请求无状态"| F2["gpt-5.6-terra"]
    F1 -.->|"③ 会话中途带推理状态：不可跨 → 返回错误"| X["应用侧：非模型路径"]
    C["<b>熔断</b><br/>• 30 s 内错误率 > 20% 打开<br/>• 半开探测后恢复"] -.-> M1
    classDef app fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef gw fill:#fff7e0,stroke:#c98a00,color:#222
    classDef m fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class APP app
    class GW,C gw
    class M1,M2,M3,F1,F2 m
    class X bad
```

### 3. 限流与配额

三个维度：**RPM / TPM**（供应商给的总配额，网关按租户 / 功能分配，防止一个功能打爆整体——《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)的令牌桶集中到这里）、**美元预算**（按租户 / 功能的日 / 月上限，接近告警、超过降级——[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)）、**并发**（agent 的长会话占连接）。发前数 token（《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)）在网关做一次即可。

按 token 限流要预扣再结算，这是网关与普通 API 网关最不一样的地方：一次请求花多少要等响应回来才知道，所以进门时按上限预扣，结束后把没用完的还回去：

```python title="TokenBudget：按 token 的令牌桶，预扣与结算"
class TokenBudget:
    """按 token 而不是按请求限流：请求进来时先按上限预扣，响应回来后按实际用量结算。"""

    def __init__(self, tokens_per_minute: int):
        self.capacity = self.available = tokens_per_minute
        self.rate = tokens_per_minute / 60          # 每秒补回多少
        self.last = 0.0

    def _refill(self, now: float) -> None:
        self.available = min(self.capacity, self.available + (now - self.last) * self.rate)
        self.last = now

    def reserve(self, now: float, input_tokens: int, max_output_tokens: int) -> int | None:
        self._refill(now)
        need = input_tokens + max_output_tokens     # 输出还没生成，只能按上限预扣
        if need > self.available:
            return None                             # 返回 429，带上 Retry-After
        self.available -= need
        return need

    def settle(self, reserved: int, actual_tokens: int) -> None:
        self.available += reserved - actual_tokens  # 把没用完的预扣额度还回去


budget = TokenBudget(tokens_per_minute=60_000)
requests = [(0, 20_000, 8_000, 500), (1, 20_000, 8_000, 700), (2, 20_000, 8_000, 0)]
for now, inp, max_out, used_out in requests:      # 到达时刻、输入、输出上限、实际输出
    reserved = budget.reserve(now, inp, max_out)
    if reserved is None:
        print(f"t={now}s 拒绝：需要 {inp + max_out}，只剩 {budget.available:.0f}")
        continue
    print(f"t={now}s 放行：预扣 {reserved}，剩 {budget.available:.0f}", end="")
    budget.settle(reserved, inp + used_out)
    print(f" → 实际用 {inp + used_out}，结算后剩 {budget.available:.0f}")
```

```text title="运行输出（Python 3.12，只用标准库）"
t=0s 放行：预扣 28000，剩 32000 → 实际用 20500，结算后剩 39500
t=1s 放行：预扣 28000，剩 12500 → 实际用 20700，结算后剩 19800
t=2s 拒绝：需要 28000，只剩 20800
```

第三个请求被拒，不是因为额度真的用完了（前两个请求实际只用了 41,200），而是因为预扣是按 `max_output_tokens` 的上限算的。上限设得越大，被预扣占住的额度越多，所以 `max_output_tokens` 要按实际需要给。多实例部署时，`available` 要放进共享存储并用原子操作增减。

> [!NOTE] 后端经验参照：模型网关之于 API 网关
> 认证、按调用方发凭据、路由、限流、统一日志，和 Kong / Envoy 一类 API 网关是同一套职责，已有的 API 网关也常是自建模型网关的底座。对不上的有三处：一次请求花多少要等响应回来才知道，限流只能按上限预扣、事后结算（上面的 `TokenBudget`）；网关不能改写请求体，否则毁掉供应商侧的 prompt caching；fallback 的目标不是等价副本，换一家供应商会丢掉推理状态、工具方言也不同。

### 4. 缓存

**精确缓存**（同样的请求体返回同样的响应）：对幂等的、非确定性可接受的查询有效（分类、抽取同一文档），对对话与 agent 无效（每步不同）；TTL 要短、按租户隔离。**语义缓存**（相似的问题返回缓存的答案）：风险大——"相似"不等于"同答案"（"退货要多久"与"退款要多久"），只在 FAQ 类且能容忍的场景用，并让用户能刷新。**供应商侧的 prompt caching**（《Prompt 与上下文工程》的[《prompt caching 与上下文的排列》](/prompt-caching-and-context-layout.html)）是第三件事：网关不做，但要**不破坏**它——网关不能改请求体的顺序、不能注入动态内容到前缀、要透传 `prompt_cache_key` 与断点标记。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 235}}}%%
%% 图：三种「缓存」要分清——精确缓存：请求体逐字节相同才返回缓存响应，对幂等查询有效、对对话无效；语义缓存：「退货要多久」与「退款要多久」向量相近却是两条不同政策，默认关、只在声明可缓存的 FAQ 上开；供应商侧 prompt caching 是第三件事，网关不做，但不能改前缀、要透传 prompt_cache_key 与断点标记
flowchart TB
    subgraph E["① 精确缓存（网关做，可选）"]
        direction LR
        E1["请求体哈希相同"] --> E2["<b>返回缓存的响应</b><br/>• 分类同一文档 ✓<br/>• 对话 / agent ✗（每步不同）"]
    end
    subgraph S["② 语义缓存（网关能做，默认关）"]
        direction LR
        S1["「退货要多久」"] -->|"向量相近 0.91"| S2["<b>命中「退款要多久」的答案</b><br/>✗ 两条不同的政策"]
    end
    subgraph P["③ 供应商侧 prompt caching（网关不做，不能破坏）"]
        direction LR
        P1["透传 prompt_cache_key · cache_control 断点"] --> P2["不重排消息 · 不在 system 开头注 request_id"]
    end
    E ~~~ S ~~~ P
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef n fill:#fff7e0,stroke:#c98a00,color:#222
    class E1,E2,P1,P2 ok
    class S1 n
    class S2 bad
```

### 5. 成本归因

每次调用带**标签**：租户、功能、prompt 版本、模型、会话、环境；响应里的 usage（输入 / 输出 / 缓存读写 / 推理）按标签进账本；按《模型作为组件》的[《成本与延迟的账》](/token-cost-and-latency-ledger-for-llm-applications.html)的价目算美元（价目表在网关维护一份）。这是[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)全部工作的基础——没有归因就没有优化。

### 6. 日志与脱敏

网关是 trace 的天然出口（《评测、可观测与可追溯》的[《trace》](/tracing-spans-opentelemetry-genai-conventions-and-tooling.html)）：每次调用一个 span，含完整请求响应（或引用）、usage、延迟分段、路由决定、fallback 事件。**脱敏在这里做**：PII 识别与替换、凭据抹除——应用不必各自实现。采样与保留期按《评测、可观测与可追溯》的[《trace》](/tracing-spans-opentelemetry-genai-conventions-and-tooling.html)。

### 7. 供应商抽象

统一的请求 / 响应形状让应用不关心供应商——但**抽象有边界**（《模型作为组件》的[《API 契约》](/llm-api-contract-messages-tools-structured-output-and-streaming.html)）：推理状态的搬运方式（thinking block / reasoning item / thought signature）、工具调用的方言、结构化输出的实现、缓存断点、流式事件的形状各家不同。网关能统一"普通对话 + 工具调用"的公分母，不能抹平推理与缓存的差异——这些要么由网关按供应商专属逻辑处理，要么由应用声明"这个请求绑定供应商"。过度抽象的网关会让你用不上供应商的新能力。

## 三、选项与定位

| 选项 | 形态 | 定位 | 适合 |
|---|---|---|---|
| **LiteLLM** | 开源<br/>代理服务或 Python SDK<br/>百余供应商 | 自托管的全功能网关：路由、fallback、预算、密钥、日志、OpenAI 兼容接口 | 想自托管、多供应商、要预算与归因 |
| **OpenRouter** | 托管；多模型市场 | 一个 key 用几百个模型、按用量计费、有 fallback 与路由 | 快速多模型实验、不想管供应商账户 |
| **Cloudflare AI Gateway** | 边缘托管；接自己的供应商 key | 缓存、限流、日志、分析、fallback，在边缘 | 已用 Cloudflare、要边缘缓存与限流 |
| **Portkey / Helicone 一类** | 托管（部分可自托管） | 网关 + 可观测（Helicone 改 base URL 即接入） | 以可观测与成本监控为主 |
| **各云的网关**（Bedrock、Vertex、Azure AI Foundry 的路由） | 云托管 | 云内多模型 + 云的 IAM 与合规 | 已深度用某云、合规要求流量在云内 |
| **自建** | 反向代理 + 七项 | 完全可控 | 合规（流量不出域）、特殊路由、规模成本 |

Table: 网关选项与定位

判据：**自托管**（数据不出域的要求）、**延迟**（多一跳几十毫秒；边缘网关就近）、**供应商覆盖**（含本地模型与自托管推理）、**归因粒度**（能否按你的标签维度出账）、**与 trace 的集成**（OTel 输出）、**对供应商专属特性的透传**（推理状态、缓存断点、Batch）、**成本**（托管网关按请求或用量收费）。

## 四、自建

### 1. 理由

- 流量不出域的合规要求；
- 路由逻辑特殊（按租户的合同选供应商、按内容分类路由）；
- 规模大到托管网关的费用可观；
- 已有成熟的 API 网关基础设施（Envoy / Kong）可以扩展。

### 2. 最小集

一个反向代理 + 七项的最小版本：凭据映射表（应用凭据 → 允许的模型与配额）、逻辑模型名 → 供应商路由表（带 fallback 链与熔断）、令牌桶（按凭据）、美元账本（usage × 价目表，按标签）、OTel span 输出（含脱敏）、供应商 key 的密钥库（Vault 一类）。精确缓存与语义缓存可选。两三周的工作量；难的不是写，是运维：它是所有 AI 功能的单点，高可用、扩容、供应商 key 的安全都落在它身上（本章第 4 至 6 节）。

### 3. 混合

常见的做法：自建一层薄网关做凭据、归因、脱敏、trace（合规相关），后面接 LiteLLM 一类做路由与供应商适配（适配器多且更新快，自己维护不划算）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：常见的混合架构——自建一层薄网关做合规相关的四件事（凭据映射、归因账本、脱敏、OTel trace 出口，流量不出域），后面接 LiteLLM 一类做路由、fallback、熔断与百余供应商的适配器（更新快，自己维护不划算）；供应商 key 只在密钥库里
flowchart LR
    A1["服务 A"] & A2["服务 B"] & A3["agent 运行时"] -->|"网关凭据 · 逻辑模型名 · 标签"| THIN["<b>自建薄网关（域内）</b><br/>• 凭据 → 模型白名单 / 配额<br/>• 归因账本：usage × 价目表<br/>• PII / 凭据脱敏<br/>• OTel span 出口"]
    THIN --> LL["<b>LiteLLM（自托管）</b><br/>• 路由表<br/>• fallback 链<br/>• 熔断<br/>• 百余供应商适配器<br/>• OpenAI 兼容接口"]
    LL --> V1["OpenAI"] & V2["Anthropic"] & V3["自托管 vLLM"]
    KV["<b>密钥库（Vault）</b><br/>供应商 key 只在这里"] -.-> LL
    classDef app fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef own fill:#fff7e0,stroke:#c98a00,color:#222
    classDef ll fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef v fill:#f0f0f0,stroke:#888,color:#222
    class A1,A2,A3 app
    class THIN,KV own
    class LL ll
    class V1,V2,V3 v
```

### 4. 多实例与共享的限流状态

网关是所有 AI 功能的必经之路，至少要跑两个实例、跨两个可用区，前面挂负载均衡。实例本身可以无状态，难的是七项职责里有几项带状态。第二章的 `TokenBudget` 把 `available` 放在进程内存里，一个实例时没问题；按供应商给的 60,000 TPM 起三个实例、每个实例各持一个 60,000 的桶，三个实例合起来会放行 180,000 TPM，超出的部分全变成供应商的 429，「十二个服务各自重试」的事故又回来了，只是换成了三个网关实例各自重试。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：网关的多实例部署：两个可用区各有网关实例，前面是负载均衡；限流桶、美元预算放在共享存储里，用原子操作预扣与结算；熔断状态、价目表、密钥各实例本地缓存；账本与 trace 异步写出；共享存储不可用时每个实例退到容量 / N 的本地桶
flowchart TB
    APPS["<b>十二个服务</b><br/>• 网关地址 + 网关凭据<br/>• 客户端超时与重试照常"] --> LB["负载均衡（跨可用区）"]
    LB --> G1["<b>gw-1（可用区 a）</b><br/>• 本地：熔断状态、价目表、密钥缓存<br/>• 退路：容量 / N 的本地桶"]
    LB --> G2["<b>gw-2（可用区 b）</b><br/>• 本地：熔断状态、价目表、密钥缓存<br/>• 退路：容量 / N 的本地桶"]
    G1 & G2 -->|"每次请求：原子预扣 / 结算"| R["<b>共享存储（Redis 一类，主从跨可用区）</b><br/>• tpm:{凭据}：available、last<br/>• usd:{租户}:{日期}：已花的美元<br/>• conc:{凭据}：在途请求数"]
    G1 & G2 -.->|"异步，失败先落本地队列"| L["<b>账本与 trace</b><br/>• usage × 价目表<br/>• OTel span"]
    G1 & G2 --> P["供应商 API · 自托管推理"]
    classDef app fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef gw fill:#fff7e0,stroke:#c98a00,color:#222
    classDef st fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef v fill:#f0f0f0,stroke:#888,color:#222
    class APPS app
    class LB,G1,G2 gw
    class R,L st
    class P v
```

哪些状态必须共享，按「各实例各记一份会出什么事」来分：

| 状态 | 放在哪 | 各实例各记一份的后果 |
|---|---|---|
| TPM / RPM 桶 | 共享存储，原子预扣与结算 | 放行量乘以实例数，撞供应商限流 |
| 美元预算 | 共享存储，按租户 / 日累加 | 每个实例都以为没超，预算失效 |
| 并发数 | 共享存储，进出各加减一 | 长会话占满供应商的并发上限 |
| 熔断状态 | 各实例本地 | 只是每个实例自己发现故障慢几秒，可以接受 |
| 价目表、路由表、凭据映射 | 配置中心下发，本地缓存 | 版本不一致：两次发布之间短暂不一致，要带版本号 |
| 供应商 key | 密钥库，本地内存缓存带 TTL | 密钥库短暂不可用时还能继续服务 |

Table: 网关的状态放在哪

预扣必须是一个原子操作：「补充、比较、扣减」三步之间若被另一个实例插进来，两个实例会同时看到够用、同时扣减。共享存储用 Redis 时，把第二章的 `reserve` 写成一段 Lua 脚本，Redis 执行脚本期间不会穿插其他命令：

```lua title="reserve.lua：在 Redis 里原子地补充、比较、预扣"
-- KEYS[1] = tpm:{凭据}；ARGV = 当前时间（秒）、本次需要、容量、每秒补充量
local now, need = tonumber(ARGV[1]), tonumber(ARGV[2])
local cap, rate = tonumber(ARGV[3]), tonumber(ARGV[4])
local s = redis.call('HMGET', KEYS[1], 'available', 'last')
local available = tonumber(s[1]) or cap
local last = tonumber(s[2]) or now
available = math.min(cap, available + math.max(0, now - last) * rate)
if need > available then
  redis.call('HSET', KEYS[1], 'available', available, 'last', now)
  return -1                                   -- 不够：网关返回 429 和 Retry-After
end
redis.call('HSET', KEYS[1], 'available', available - need, 'last', now)
return need
```

结算（`settle`）同样是一次原子的加法，把「预扣 − 实际」加回 `available`，并且不超过容量。每个请求因此多两次到共享存储的往返，同可用区内是毫秒级，相对模型调用的秒级可以忽略。

### 5. 故障时的旁路与降级

网关的故障分两种：网关的某个依赖坏了，或者网关整体不可用。

**1、依赖坏了：按职责决定放行还是拦下。** 每项依赖坏了时，先问「放行会出什么事」：

| 依赖 | 坏了之后 | 理由 |
|---|---|---|
| 共享存储（限流、预算） | 放行，退到容量 / N 的本地桶，美元预算按最近一次读到的值继续算 | 供应商的总量仍大致守住；拒绝全部请求等于网关整体故障 |
| 账本、trace 导出 | 放行，先写本地队列，恢复后补写 | 少记几分钟账可以补，挡请求补不回来 |
| 精确缓存 | 放行，直接穿透到供应商 | 缓存只是省钱 |
| 密钥库 | 用内存里的 key 继续，直到 TTL 到期 | key 本身没变；TTL 到期仍取不到才拒绝 |
| 脱敏（只用于日志） | 放行请求，日志只记元数据、不记正文 | 不能让未脱敏的正文进日志 |
| 脱敏（合规要求发给供应商前脱敏） | 拦下 | 放行就是把 PII 发出域，违反合规 |

Table: 网关依赖故障时的处理

**2、网关整体不可用：旁路不能是「应用直连供应商」。** 直连意味着每个应用手里都要有供应商 key，第二章「认证与密钥」收口的意义就没了。可行的旁路是一套最小的应急网关：部署在另一个故障域（另一个集群或另一个区域），只做认证、路由、按凭据的本地限流和元数据日志，不做缓存和语义功能，用一组单独的、配额较小的供应商 key。应用的客户端配两个网关地址，主网关连续失败时切到应急网关；应急网关每天跑一次探测请求，保证真要用时它是通的。

应用侧也要把网关当成一个会失败的下游：《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)里的超时、重试预算和非模型路径照样适用；网关返回的错误要分清是网关自己的（503，可以换网关地址重试）还是透传的供应商错误（429，按 `Retry-After` 退避）。

### 6. 流式透传与发布排空

**1、流式要逐事件透传。** 网关夹在客户端和供应商的 SSE 流中间，任何一层把响应攒满缓冲区再转发，用户看到的就是一整段突然出现，流式白做了。反向代理要关掉响应缓冲（nginx 的 `proxy_buffering off`），网关代码每收到一个事件就写出并 flush。两个超时要对齐：

1. 负载均衡与代理的空闲超时要大于流里两次事件之间的最长间隔。推理模型思考而不返回思考内容时，流里可能几十秒没有内容事件；AWS ALB 的空闲超时默认是 60 秒，长思考的请求会被它掐断。
2. 网关对上游的总超时要不短于客户端的总超时，否则客户端还在等，网关先断了。

**2、流式下的用量结算。** 用量在流的最后才到：Chat Completions 要在请求里带 `stream_options: {"include_usage": true}`，最后一个块才带 `usage`；Anthropic 在 `message_delta` 事件里给输出 token 数。网关在流结束时调 `settle`。客户端中途断开时，网关要关掉到上游的连接，并按已转发的内容估算用量结算，在账本里标成「估算」，不能让预扣的额度一直挂着。

**3、发布时排空长连接。** 滚动升级时，旧实例要先停止接新请求，再等在途的流结束。agent 的一次调用可能持续几分钟，排空时间要按客户端总超时来设；Kubernetes 的 `terminationGracePeriodSeconds` 默认 30 秒，不改的话，长流会在发布时被成批切断，看起来像一次供应商故障。

## 五、网关的边界

### 1. 不该做

- **业务逻辑**：prompt 组装、检索、上下文管理属于应用层（《Prompt 与上下文工程》《检索与知识接入》《工具、Agent 与 harness》）；网关不知道你的任务。
- **改请求体**：不能重排消息、不能注入动态内容到前缀（毁缓存——《Prompt 与上下文工程》的[《prompt caching 与上下文的排列》](/prompt-caching-and-context-layout.html)）、不能改工具定义。
- **替应用决定 fallback 的语义**：跨供应商切换后推理状态丢失、工具方言不同——应用要知道并处理（《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)）；网关能做的是执行应用声明的策略。
- **语义缓存作为默认**：只在明确声明可缓存的请求上做。
- **单点无高可用**：网关挂了所有 AI 功能都挂；它要像任何核心基础设施一样有冗余（[「多实例与共享的限流状态」](#4-多实例与共享的限流状态)、[「故障时的旁路与降级」](#5-故障时的旁路与降级)两节）。

### 2. 与 harness 的关系

《工具、Agent 与 harness》讲的 agent 运行时（会话、工具、权限）在网关之上：运行时组装请求、经网关调模型；网关不参与工具执行与权限判定（那是《工具、Agent 与 harness》的[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)的四层，在运行时里）。托管的 Agents API（《工具、Agent 与 harness》的[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)）把运行时放在供应商侧——此时网关只是它前面的一跳（或不存在）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：网关在栈里的位置——上面是应用层（prompt 组装 · 检索 · 上下文管理）与 agent 运行时（会话 · 工具执行 · 权限四层），它们组装好请求经网关调模型；网关只管调用这一跳的七件事，不碰业务逻辑、不改请求体、不参与工具执行与权限判定；下面是供应商与自托管推理
flowchart TB
    APP["<b>应用层（《Prompt 与上下文工程》·《检索与知识接入》）</b><br/>• prompt 组装<br/>• 检索<br/>• 上下文预算与压缩"]
    RT["<b>agent 运行时（《工具、Agent 与 harness》）</b><br/>• 会话日志<br/>• 工具执行<br/>• 权限档 / 审批 / 执行策略 / 沙箱"]
    GW["<b>模型网关（本篇）</b><br/>• 认证与密钥<br/>• 路由与 fallback<br/>• 限流与配额<br/>• 缓存<br/>• 归因<br/>• 日志与脱敏<br/>• 抽象"]
    V["供应商 API · 自托管推理（vLLM）"]
    APP --> RT -->|"组装好的请求 + 逻辑模型名 + 标签"| GW --> V
    X1["✗ 不在网关：prompt 组装 · 检索 · 工具执行 · 权限判定 · 改请求体"] -.-> GW
    classDef a fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef r fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef g fill:#fff7e0,stroke:#c98a00,color:#222
    classDef v fill:#f0f0f0,stroke:#888,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class APP a
    class RT r
    class GW g
    class V v
    class X1 bad
```

## 六、本文小结

- 网关是所有模型调用经过的一层，七项职责：认证与密钥（key 只在网关）、路由与 fallback（逻辑模型名、方向性、熔断）、限流与配额（RPM / TPM / 美元 / 并发按租户功能分）、缓存（精确可用、语义慎用、不破坏供应商侧缓存）、成本归因（标签 + usage + 价目表）、日志与脱敏（trace 出口）、供应商抽象（公分母，推理与缓存的差异是边界）。
- 选项：LiteLLM（自托管全功能）、OpenRouter（托管多模型市场）、Cloudflare AI Gateway（边缘）、Portkey / Helicone（可观测为主）、云网关、自建；按自托管、延迟、覆盖、归因粒度、trace 集成、专属特性透传、成本选。
- 自建的理由是合规、特殊路由、规模；最小集是反向代理 + 七项；常见混合是薄自建层 + LiteLLM。
- 自己运行网关：至少两个实例跨可用区；TPM 桶、美元预算、并发数放共享存储并原子预扣（各记一份会把放行量乘以实例数），熔断与配置可以本地；依赖坏了按职责放行或拦下（共享存储挂了退到容量 / N 的本地桶，发供应商前的脱敏挂了必须拦）；整体不可用时切到另一故障域的应急网关，不让应用直连供应商；流式逐事件透传、空闲超时大于事件最长间隔、流结束时按 usage 结算、发布时排空长连接。
- 边界：不做业务逻辑、不改请求体、不替应用决定 fallback 语义、不默认语义缓存、必须高可用；运行时与权限在网关之上。

**落地顺序**：

1. 收口：所有模型调用改走网关、只写逻辑模型名，供应商 key 从各应用的环境变量里移除（[「认证与密钥」一节](#1-认证与密钥)）。
2. 每个服务 / 功能发一个网关凭据，带模型白名单与配额（[「认证与密钥」一节](#1-认证与密钥)）。
3. 每次调用带租户 / 功能 / prompt 版本 / 环境标签，usage 进账本，这是[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)的起点（[「成本归因」一节](#5-成本归因)）。
4. 每个逻辑模型名配 fallback 链，标出哪些请求不可跨供应商（[「路由与 fallback」一节](#2-路由与-fallback)）。
5. 脱敏与 OTel trace 放在网关，PII 与凭据在这里抹除（[「日志与脱敏」一节](#6-日志与脱敏)）。
6. 不改请求体、不默认开语义缓存、透传缓存标记（[「不该做」一节](#1-不该做)）。
7. 网关至少两个实例跨可用区，限流与预算状态放共享存储，配好依赖故障时的放行规则和应急网关，负载均衡的空闲超时与发布排空时间按最长的流来设（[「多实例与共享的限流状态」](#4-多实例与共享的限流状态)到[「流式透传与发布排空」](#6-流式透传与发布排空)三节）。

## 七、自测

1. 一个团队用网关做了语义缓存，把"退货要多久"与"退款要多久"命中同一答案。问题与修法？

   <details markdown="1"><summary>答案</summary>
   语义相似不等于同答案——两个问题的政策不同，缓存返回了错误答案。修：语义缓存只在明确声明可缓存的 FAQ 类请求上做、阈值极高、按租户隔离、用户可刷新；默认关闭；精确缓存对幂等查询更安全。详见[第二章](#二七项职责)。
   </details>

2. 网关为了统一日志格式，在每个请求的 system 开头注入了 `[request_id: …]`。会发生什么？

   <details markdown="1"><summary>答案</summary>
   前缀每次不同，供应商侧的 prompt caching 全部失效（《Prompt 与上下文工程》的[《prompt caching 与上下文的排列》](/prompt-caching-and-context-layout.html)），输入成本涨十倍、TTFT 变长。网关不能改请求体前缀；request_id 放请求头或响应侧的 span 属性。详见[第五章](#五网关的边界)。
   </details>

3. 网关配置了跨供应商 fallback，一个多轮推理任务在第 8 轮被切到另一家后质量骤降。原因？网关该怎么改？

   <details markdown="1"><summary>答案</summary>
   推理状态（thinking block / reasoning item / 加密压缩 item）不能跨供应商搬运，切换后模型丢了推理上下文（《模型作为组件》的[《推理模型的 API》](/reasoning-models-as-components-thinking-effort-and-state.html)、[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)）。网关应让应用声明"此会话绑定供应商"或"跨供应商仅在会话首轮"，会话中途只做同家族降档或重试，跨供应商只对无状态请求。详见[第二章](#二七项职责)、[第五章](#五网关的边界)。
   </details>

4. 合规要求"请求内容不出本公司网络"，但团队想用托管网关的路由能力。怎么设计？

   <details markdown="1"><summary>答案</summary>
   请求内容必然要到供应商（除非自托管模型），"不出网络"指不经过第三方网关。做法：自建薄网关（凭据、归因、脱敏、trace）在自己网络内，路由与适配用自托管的 LiteLLM 一类（开源、部署在自己网络），直连供应商端点或自托管推理。托管网关（OpenRouter、Cloudflare）不满足。详见[第三章](#三选项与定位)、[第四章](#四自建)。
   </details>

5. 为什么归因标签要在网关而不是各应用自己记？

   <details markdown="1"><summary>答案</summary>
   网关是唯一经过所有调用的点，能统一强制标签的存在与格式、统一用一份价目表算美元、统一进账本；各应用自记会漏、格式不一、价目表版本不同、无法跨应用聚合。归因是[《成本工程》](/cost-engineering-from-the-bill-to-cost-per-task.html)的基础，必须完整。详见[第二章](#二七项职责)。
   </details>

6. 网关从一个实例扩到三个实例后，供应商的 429 反而多了，而网关自己的限流从没拒过请求。原因？怎么改？

   <details markdown="1"><summary>答案</summary>
   每个实例在内存里各持一个按供应商总配额设的令牌桶，三个实例合起来放行三倍的 TPM，超出部分全变成供应商的 429。改法：桶放进共享存储（Redis 一类），「补充、比较、扣减」写成一个原子操作（Lua 脚本），结算也原子地加回；共享存储不可用时每个实例退到容量 / 3 的本地桶，而不是各自用满容量。美元预算与并发数同理。详见[第四章](#四自建)。
   </details>

7. 主网关整个集群不可用，有人提议让各服务临时直连供应商。为什么不行？应该怎么做？

   <details markdown="1"><summary>答案</summary>
   直连要求每个服务手里都有供应商 key，key 收口（只在网关）的意义就没了，泄露与轮换的问题全回来；归因、脱敏、限流也一起消失。应该在另一个故障域准备一套最小的应急网关：只做认证、路由、本地限流和元数据日志，用一组单独的小配额 key；客户端配两个网关地址，主网关连续失败时切过去，应急网关每天跑探测请求保证可用。详见[第四章](#四自建)。
   </details>

[^q0]: 认证与密钥——应用拿网关凭据（按服务 / 租户 / 功能发放、可吊销、带范围），供应商 key 只在网关，解决 key 散落泄露与轮换要改多处；路由与 fallback——逻辑模型名映射到供应商与快照，fallback 链按方向性（重试 → 同家族降档 → 跨供应商仅对无状态请求 → 非模型路径），熔断与半开，解决供应商锁死与故障无退路；限流与配额——RPM / TPM / 美元 / 并发按租户与功能分配，解决一个功能打爆整体与账单失控；缓存——精确缓存对幂等查询、语义缓存慎用、不破坏供应商侧 prompt caching（不改前缀、透传标记）；成本归因——每次调用带租户 / 功能 / prompt 版本 / 模型 / 会话标签，usage 按价目表进账本，解决不知道钱花在哪；日志与脱敏——统一 trace 出口，PII 与凭据在此抹除；供应商抽象——统一公分母（对话 + 工具调用），推理状态、工具方言、缓存断点是边界。详见[第二章](#二七项职责)。

[^q1]: LiteLLM：开源、自托管、代理或 SDK、百余供应商、路由 / fallback / 预算 / 密钥 / 日志、OpenAI 兼容——想自托管与多供应商。OpenRouter：托管多模型市场，一个 key 几百模型按用量计费——快速实验、不管供应商账户。Cloudflare AI Gateway：边缘托管接自己的 key，缓存限流日志分析 fallback——已用 Cloudflare、要边缘。Portkey / Helicone：网关 + 可观测为主（Helicone 改 base URL 即接入）。云网关（Bedrock / Vertex / Foundry）：云内多模型 + IAM 与合规。自建：完全可控。判据：自托管与数据不出域、延迟（多一跳，边缘就近）、供应商覆盖（含本地与自托管推理）、归因粒度、OTel 集成、对推理状态 / 缓存断点 / Batch 等专属特性的透传、托管费用。详见[第三章](#三选项与定位)。

[^q2]: 自建的理由：合规要求流量不经第三方、路由逻辑特殊（按租户合同、按内容分类）、规模大到托管费用可观、已有 Envoy / Kong 可扩展。最小集：反向代理 + 凭据映射表 + 逻辑模型名路由表（fallback 与熔断）+ 令牌桶 + 美元账本 + OTel span 输出含脱敏 + 密钥库；两三周写、难在运维：多实例时 TPM 桶、美元预算、并发数要放共享存储并原子预扣，否则放行量乘以实例数；依赖坏了按职责决定放行还是拦下（限流存储挂了退到容量 / N 的本地桶、账本与 trace 先落本地队列、发供应商前的脱敏挂了必须拦）；整体不可用时切到另一故障域的应急网关，而不是让应用直连供应商；流式要逐事件透传、空闲超时大于事件最长间隔、发布时排空长连接；常见混合是薄自建层做合规相关（凭据、归因、脱敏、trace）+ 自托管 LiteLLM 做路由与适配。边界：不做业务逻辑（prompt 组装、检索、上下文管理在应用层）、不改请求体（不重排、不注入前缀、不改工具定义——毁缓存）、不替应用决定 fallback 语义（跨供应商丢推理状态，应用声明）、不默认语义缓存、必须高可用；运行时与四层权限在网关之上，托管 Agents API 时网关只是前面一跳。详见[第四章](#四自建)、[第五章](#五网关的边界)。
