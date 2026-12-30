---
layout: post
series: model-serving-platform
title: "模型服务（04）：多租户与配额——谁先谁后，按什么记账"
subtitle: "Multi-tenancy and Token Quotas: Admission, Fair Queueing and Metering"
tags: [Kubernetes, GPU, llm-d, Multi-tenancy, Rate Limiting, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-13 20:00:00
---

> **更新 @2026-12-31**：本文基于 llm-d-router v1.1.0、llm-d v1.1.0 和 vLLM v0.35.0，它们比文章日期新。

[《模型网关》](/model-gateway-replica-routing-and-canary.html)让每个请求去了合适的副本。4 个副本都健康、缓存也命中，第二周还是出了事。

两个团队共用这 4 个副本：A 是对外产品，B 是内部评测脚本。B 的脚本晚上跑批，一次发 2000 个并发，A 的用户在同一时刻打开对话框，等了 8 秒才看到第一个字。平台侧能拿出来的手段只有 Ingress 的按 IP 限速，它按请求数限：B 的每个请求带着 30k token 的上下文，A 的每个请求只有 500 token，「每分钟 600 个请求」对两者的含义相差 60 倍。

月底算账时同样的问题再来一遍：账单要按 token 计，但网关只记了请求数和字节数，流式响应中途被客户端掐断的那部分，谁也说不清生成了多少。

选副本的规则帮不上忙：它不看请求是谁的。本篇要回答的核心问题：

> **两个租户共用一个 70B 模型的 4 个副本，A 租户的配额是 B 的三倍。当两者同时打满时，网关应该按什么规则决定哪个请求排队、排在哪个副本上？[^q0] "配额"在这里指的是 GPU 时间、token 数还是请求数？[^q1]**

版本锚点：llm-d-router v1.1.0（`InferenceObjective`、flow control、`weighted-fair-share-fairness-policy`、`qos-contract`）；llm-d v1.1.0 的 `guides/flow-control`；vLLM v0.35.0 的 `usage` 与 `stream_options`；外层网关以 LiteLLM v1.115.1 和 Agent Router v1.3.0 为例。EPP（Endpoint Picker）是网关在转发前询问的组件，由它决定请求排不排队、发给哪个副本，见[《模型网关》](/model-gateway-replica-routing-and-canary.html#三转发前先问一句inferencepool-与-ext_proc)。

## 一、总览

一个请求要先后过两道关。第一道在认证层：这是哪个租户、这一分钟还剩多少额度，超了直接退回。第二道在 EPP：额度都够、池却满了的时候，大家排队，谁先走。两道关各限一件事，缺了哪一道，另一道都补不上。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先认出租户，再过额度和排队两道关
flowchart TB
    C2["<b>识别租户与信任边界（第二章）</b><br/>• API key / JWT → 租户<br/>• 客户端自带的控制头先剥掉，再由认证层注入"]
    subgraph G1["第一道关 · 认证层：每分钟最多用多少（第三、四章）"]
        direction TB
        C3["<b>配额按什么算（第三章）</b><br/>• 请求数、token 数、GPU 时间，选哪个<br/>• 三个维度：RPM、TPM、并发<br/>• 每租户每模型一份策略文件"]
        C4["<b>预扣与结算（第四章）</b><br/>• 到达时按估算扣，结束时按 usage 多退少补<br/>• 流式要补 include_usage，断开按已生成算<br/>• 多个网关实例共用一份余量"]
        C3 -->|"按 token 算，可输出多长要生成完才知道"| C4
    end
    subgraph G2["第二道关 · EPP：都没超额、池却满了（第五、六章）"]
        direction TB
        C5["<b>排队时先服务谁（第五章）</b><br/>• 优先级之间严格先后<br/>• 同一优先级内，各租户轮流<br/>• 等不到的怎样退回"]
        C6["<b>按 3 : 1 分（第六章）</b><br/>• 按权重公平：分的是工作量，不是请求数<br/>• qos-contract：超出约定先降档<br/>• 三种手段怎样分工"]
        C5 -->|"优先级给不出比例"| C6
    end
    C7["<b>回答核心问题（第七章）</b><br/>• 能不能进、先服务谁、排在哪个副本<br/>• 要空间隔离就分两个池"]
    C8["<b>验证、代价与边界（第八章）</b><br/>• 两个租户同时打满，看 429 和 3 : 1<br/>• 每个机制要付什么"]
    C2 -->|"认出是谁，才有额度可查"| C3
    C4 -->|"额度够，放进来了"| C5
    C6 --> C7
    C7 --> C8
    classDef id fill:#e8f5e9,stroke:#2e7d32;
    classDef quota fill:#fff3e0,stroke:#ef6c00;
    classDef queue fill:#e3f2fd,stroke:#1565c0;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2 id;
    class C3,C4 quota;
    class C5,C6 queue;
    class C7,C8 wrap;
```

**说明**：

- **识别租户**：后面每一步都要先知道「这是谁的请求」。身份以 header 的形式往下传，所以要先保证客户端伪造不了它（[第二章](#二识别租户与信任边界)）。
- **第一道关 ① 配额按什么算**：对租户用 token 数，再加并发和请求数各管一头（[第三章](#三配额按什么算)）。
- **第一道关 ② 预扣与结算**：输出多长要生成完才知道，只能先按估算扣、再按实际补（[第四章](#四预扣与结算)）。
- **第二道关 ① 先服务谁**：优先级、公平、先到先服务三层选择，以及排不上时的状态码（[第五章](#五排队时先服务谁)）。
- **第二道关 ② 按 3 : 1 分**：优先级给出的是先后，不是比例；要比例得用按权重公平（[第六章](#六按-3--1-分)）。
- **回答核心问题**：三道决策合在一起看（[第七章](#七回答核心问题两个租户同时打满)）。
- **验证、代价与边界**（[第八章](#八验证代价与边界)）。

本文的章节安排：

| 章 | 主题 |
|---|---|
| 二 | EPP 读哪些控制头<br/>为什么要先剥头再注入 |
| 三 | 三种量纲的取舍<br/>RPM、TPM、并发各防什么<br/>策略文件 |
| 四 | 预扣、改写上限、结算<br/>流式 `usage` 在哪一层补、断开怎么记<br/>多实例共享余量<br/>`cached_tokens` |
| 五 | `InferenceObjective` 与优先级<br/>flow control 的三层选择与逐 tick 例子<br/>拒绝原因与状态码 |
| 六 | 按权重公平<br/>`qos-contract` 降档或拒绝<br/>三者分工与五种场景 |
| 七 | 两个租户同时打满时的完整规则 |
| 八 | 在 mini-platform 里验证<br/>代价、什么时候不该上 |
| 九、十 | 小结与自测 |

Table: 本文的章节安排

## 二、识别租户与信任边界

### 1. EPP 读哪些控制头

租户身份靠 header 往下传。下表是 EPP 会读的几个（llm-d-router `pkg/epp/metadata/consts.go`）：

| header | 用途 | EPP 里的消费者 |
|---|---|---|
| `x-llm-d-inference-objective` | `InferenceObjective` 的名字（同 namespace） | `Director.getInferenceObjective` → `spec.priority` |
| `x-llm-d-inference-fairness-id` | flow control 的流 ID；缺省 `default-flow` | `Director.HandleRequest` → `InferenceRequest.FairnessID` |
| `x-llm-d-inference-ttl` | 这个请求在 flow control 里最多排多久 | flow control 的 TTL，覆盖 band 与全局的默认值 |
| `x-llm-d-model-name-rewrite` | 每请求覆写目标模型名 | `modelRewriteIfNeeded` |
| `x-llm-d-slo-ttft-ms` / `x-llm-d-slo-tpot-ms` | 请求的延迟目标 | `latency-slo-admitter`、`slo-deadline-ordering-policy` 等 |

Table: EPP 读取的租户控制头

它们统一用 `x-llm-d-*` 前缀。`x-gateway-inference-*`、`x-gateway-model-name-rewrite`、`x-slo-*` 是标为 deprecated 的别名，仍可读；同时出现时 `x-llm-d-*` 胜出。

### 2. 先剥掉，再验证，再注入

这几个头**任何客户端都能自己写**。B 的脚本只要加一行 `x-llm-d-inference-objective: premium-traffic`，就和 A 同样优先了。所以认证层（外层 API 网关，或 Envoy 的 `ext_authz` filter）要按顺序做三件事，llm-d 的 `guides/flow-control/README.md` 为此专门写了一段 WARNING：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：B 伪造了优先级，认证层怎样把它改回来
flowchart TB
    R["<b>客户端 B 发来的请求</b><br/>• Authorization: Bearer sk-tenant-b<br/>• x-llm-d-inference-objective: premium-traffic（伪造）"]
    S["<b>① 剥掉</b><br/>• 删掉所有 x-llm-d-* 头和它们的弃用别名"]
    V["<b>② 验证</b><br/>• 校验 API key 或 JWT<br/>• 查到租户 tenant-b 和它的策略文件"]
    J["<b>③ 注入</b><br/>• x-llm-d-inference-fairness-id: tenant-b<br/>• x-llm-d-inference-objective: standard-traffic"]
    E["<b>EPP</b><br/>• 只认这两个头，不知道 API key 是什么"]
    X["<b>401</b>"]
    R --> S --> V -->|"通过"| J --> E
    V -->|"不通过"| X
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef auth fill:#fff3e0,stroke:#ef6c00;
    classDef epp fill:#e3f2fd,stroke:#1565c0;
    class R,X bad;
    class S,V,J auth;
    class E epp;
```

**说明**：

- **顺序不能换。**先注入再剥，会把自己写的也删掉；只注入不剥，两个同名头谁生效取决于实现。
- **不剥 `x-gateway-destination-endpoint*`**，这类是 EPP 和网关之间的协议头，不是租户头。
- **租户模型是两层的**：外层把 API key 换成（fairness ID，objective 名，配额档）三元组，内层只认前两个。
- **GIE 不管认证**，`1199` 提案的 Non-Goals 里写着「IGW implementing a custom auth mechanism」。这一层要自己写，或用 LiteLLM、Agent Router 一类的 AI 网关。mini-platform 里它是一个几十行的 `ext_authz` 服务，本篇只给它执行的规则。

## 三、配额按什么算

### 1. 三种量纲：请求数、token 数、GPU 时间

认出了租户，下一步是查它还剩多少额度。额度用什么单位？

| 量纲 | 与 GPU 消耗的关系 | 请求到达时可知？ | 适合做什么 |
|---|---|---|---|
| 请求数 | 弱：500 token 与 30k token 差 60 倍 | 是 | 限 EPP / 网关 / tokenizer 这类与 token 无关的开销（RPM） |
| token 数 | 强：prefill ∝ 输入 token，decode ∝ 输出 token；但输入 token 的单位成本远低于输出（prefill 批量并行） | 输入是、输出否 | 账单单位<br/>速率配额（TPM）<br/>预扣与结算 |
| GPU 时间 | 就是它 | 否：取决于批内其他请求、缓存命中、量化版本 | 内部成本核算与容量规划；不适合对租户暴露，因为同一请求在不同时刻的 GPU 时间不同 |

Table: 三种配额的量纲

结论是：**对租户暴露 token 配额（一个 TPM 桶，输入 + 输出合计；计价时再分输入与输出两个单价），用并发数约束 KV 占用，用 RPM 约束控制面开销；GPU 时间留给平台内部算成本**。这也是主流 API 厂商按 token 计价的原因——它是既能在请求到达时部分确定、又与成本足够相关的最细量纲。

> [!NOTE] Java 经验参照：限流用令牌桶，按 QPS 配
>
> `RateLimiter.create(100)`、Sentinel 的 QPS 阈值、网关的 `requests_per_unit`——按请求数限流之所以够用，是因为请求的成本大致均匀，数个数就等于数成本。LLM 请求的成本差两个数量级，而且**在它结束之前不知道**：输入 token 到达时能数（要跑一遍 tokenizer，有 CPU 成本），输出 token 要生成完才知道，流式断开时只能按已经生成的算。
>
> 所以限流在这里被迫拆成三段：到达时按估算预扣、结束时按 `usage` 结算、断开时认一个近似值。按请求数的配额在这里不是"不够精确"，是**量纲就不对**——它约束不了 GPU 的消耗。能留给请求数的只剩一件事：约束 tokenizer、EPP 这些与 token 无关的控制面开销。

### 2. 三个维度：RPM、TPM、并发

三个维度都要有，缺一个就有绕过的办法：

| 维度 | 限什么 | 为什么需要 | 缺了会怎样 |
|---|---|---|---|
| RPM（请求/分钟） | 请求到达率 | 防止大量小请求把 EPP、网关、tokenizer 打满；这些开销与 token 数无关 | 一个租户每分钟发 10 万个 1-token 请求，TPM 很低但 EPP CPU 打满 |
| TPM（token/分钟） | 输入 + 输出 token 的消耗率 | 与 GPU 时间最接近的量纲；账单的单位 | 按 RPM 限的 600 个 30k-token 请求 = 1800 万 token/分钟 |
| 并发（在途请求数） | 同时占用 KV cache 的请求数 | KV cache 是并发的函数不是速率的函数；一个租户开 2000 个慢流就把所有副本的 KV 占满 | TPM 未超但所有新请求排队 |

Table: 每租户每模型配额的三个维度

TPM 和并发之间还有一层：并发 × 每请求上下文长度 ≈ 占用的 KV token 数，这才是真正的"GPU 内存配额"。有的平台直接限"在途 token 数"（并发请求的 `prompt_tokens + max_completion_tokens` 之和）——这是最贴近资源的量纲，但对客户端最不直观。

### 3. 每租户每模型一份策略文件

`mini-platform/gateway/tenants/quota-a.yaml` 与 `quota-b.yaml` 用 mini-platform **自己的** schema（`mini-platform.local/v1alpha1`，由认证层的小服务读取；不是任何上游项目的 CRD），把外层配额与内层身份绑在一起：

```yaml title="gateway/tenants/quota-a.yaml"
# mini-platform/gateway/tenants/quota-a.yaml —— mini-platform 自定 schema，由网关的认证 filter 强制执行
apiVersion: mini-platform.local/v1alpha1
kind: TenantQuota
metadata:
  name: tenant-a
spec:
  identity:
    apiKeyHashes:                      # sha256(api key)，明文不入库
      - "3a1f…"
    jwtClaims:                         # 或从 JWT 的 claim 取租户
      issuer: https://sso.example.internal
      tenantClaim: org
      tenantValue: product-team
  inject:                              # 认证通过后注入给 EPP 的头（客户端自带的同名头先剥掉）
    fairnessId: tenant-a
    objective: premium-traffic         # 对应 InferenceObjective 名，priority 100
  limits:
    - model: llama-70b                 # 请求体里的 model（重写前的名字）
      rpm: 3000
      tpm: 3000000                     # 输入 + 输出
      concurrency: 600
      maxCompletionTokensDefault: 1024 # 请求未给 max_completion_tokens 时，写进请求的值
      maxCompletionTokensCap: 8192     # 单请求上限：超过就改成它
    - model: "*"                       # 其他模型的兜底
      rpm: 300
      tpm: 300000
      concurrency: 60
  accounting:
    preDebit: input_plus_max_output    # 预扣 = prompt 估算 + min(max_completion_tokens, maxCompletionTokensCap)
    settleOn: usage_or_chunk_count     # 结算优先用 usage，缺失则按 SSE chunk 数
    streamDisconnect: bill_generated   # 断开时按已生成计费
```

```yaml title="gateway/tenants/quota-b.yaml"
# mini-platform/gateway/tenants/quota-b.yaml
apiVersion: mini-platform.local/v1alpha1
kind: TenantQuota
metadata:
  name: tenant-b
spec:
  identity:
    apiKeyHashes:
      - "9c72…"
  inject:
    fairnessId: tenant-b
    objective: standard-traffic        # priority 0
  limits:
    - model: llama-70b
      rpm: 1000
      tpm: 1000000                     # A 的三分之一
      concurrency: 200
      maxCompletionTokensDefault: 1024
      maxCompletionTokensCap: 8192
  accounting:
    preDebit: input_plus_max_output
    settleOn: usage_or_chunk_count
    streamDisconnect: bill_generated
```

"三倍"落在 `tpm` 与 `concurrency` 上；"谁先服务"落在 `objective` 上。如果两个租户应当**同等优先、只是额度不同**，就让两者都用 `standard-traffic`，排队时怎么分由 band 的公平策略决定：`round-robin-fairness-policy` 一人一个请求，`weighted-fair-share-fairness-policy` 按 3 : 1 分工作量。

**说明**：

- **「三倍」落在 `tpm` 与 `concurrency` 上，「谁先服务」落在 `objective` 上**，两件事分开配。
- **两个租户同样优先、只是额度不同时**，都用 `standard-traffic`，排队时怎么分由公平策略决定（[第六章](#六按-3--1-分)）。
- **限制是每租户每模型的**，不是每租户总量。两个模型是两组 GPU，一个租户在 7B 池上的用量不应吃掉它在 70B 池上的额度。一个租户一个月花多少钱是预算管理，另算。

## 四、预扣与结算

### 1. 到达时预扣，结束时多退少补

TPM 按输入加输出算，可请求到达时只知道输入。等它结束再扣就晚了：B 一秒内发 2000 个请求，每一个查余量时都看到「还够」。所以要先按最坏情况占住额度：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：一个请求在认证层的预扣与结算
flowchart TB
    A["<b>请求到达</b><br/>• 估算输入 token<br/>• 上限 = min(客户端写的，没写用缺省 1024；cap 8192)<br/>• 预扣 = 输入估算 + 上限"]
    Q{"三个维度都够吗？<br/>RPM、TPM、并发"}
    N["<b>429</b><br/>• 网关直接返回<br/>• 桶和并发都不动，没有进 EPP"]
    P["<b>放行</b><br/>• TPM 桶减去预扣，并发 +1<br/>• 把请求里的 max_completion_tokens 改成上限<br/>• 注入 x-llm-d-* 头"]
    G["<b>排队、生成</b>"]
    D{"怎样结束的？"}
    S1["<b>正常结束</b><br/>• 实际 = prompt_tokens + completion_tokens"]
    S2["<b>生成中客户端断开</b><br/>• 实际 = 输入 + 已生成的"]
    S3["<b>还没到引擎就断开或被拒</b><br/>• 实际 = 0"]
    F["<b>结算</b><br/>• 退还 预扣 − 实际，为负就补扣<br/>• 并发 −1，写一条账单事件"]
    A --> Q
    Q -->|"有一个不够"| N
    Q -->|"都够"| P --> G --> D
    D --> S1 --> F
    D --> S2 --> F
    D --> S3 --> F
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef ok fill:#fff3e0,stroke:#ef6c00;
    classDef eng fill:#e3f2fd,stroke:#1565c0;
    classDef done fill:#e8f5e9,stroke:#2e7d32;
    class N bad;
    class A,P ok;
    class G eng;
    class S1,S2,S3,F done;
```

**说明**：

- **改写 `max_completion_tokens` 这一步不能省。**只限制预扣、不改请求，客户端填 32k 时只扣了 8k，引擎仍会生成到 32k，多出的部分要等结算才扣得到。
- **输入估算有两种办法**：跑一遍 tokenizer，精确但花 CPU；或者用字节数除以 4，粗但没有成本。估算只用于预扣，精确值等 `usage`。
- **桶按时间补充。**`tpm: 1000000` 相当于每秒补约 16,700，补到上限为止。

### 2. 例子：一个租户的桶

把上面的流程放到一个租户的桶上，连续走几个请求。取租户 B 在 `llama-70b` 上的规则，为便于看清把桶余量缩到 20,000、并发上限缩到 2，忽略桶的按分钟补充。预扣 = 输入估算 + min(`max_completion_tokens` 或缺省 1024, 单请求上限 8192)。

| t | 事件 | 预扣 / 结算 | 余量 | 并发 | 结果 |
|---|---|---|---|---|---|
| 0 | r1 到达 输入≈3,000 max=1024 | −4,024 | 15,976 | 1 | 放行 |
| 1 | r2 到达 输入≈6,000 max=4096 | −10,096 | 5,880 | 2 | 放行 |
| 2 | r3 到达 输入≈500 max=1024 | 余量够，但并发 2≥2 | 5,880 | 2 | 429（并发） |
| 3 | r1 结束 usage 3,100+210 | +4,024 −3,310 = +714 | 6,594 | 1 | 结算，退还 |
| 4 | r3 重试 | −1,524 | 5,070 | 2 | 放行 |
| 5 | r2 生成中断开，最后一个 usage = 6,050+1,200 | +10,096 −7,250 = +2,846 | 7,916 | 1 | 按已生成计 |
| 6 | r4 到达 输入≈30,000 | 需 31,024 > 7,916 | 7,916 | 1 | 429（TPM），未进 EPP |
| 7 | r3 结束 usage 620+1,024 | +1,524 −1,644 = −120 | 7,796 | 0 | 估低，补扣 |

Table: 租户 B 的桶：连续几个请求的余量与并发

![租户 B 的 TPM 桶：预扣、结算与两种 429](/img/in-post/multi-tenancy-and-token-quotas-quota-bucket-timeline.svg)

**说明**：

- 每根柱子是那一步之后的余量；红色虚线块是这一步扣掉的，绿色虚线块是这一步退还的。
- t=1 的预扣 10,096 里有 4,096 是还没生成的输出，t=5 断开时按实际的 7,250 结算，退回 2,846。
- 两根底色发红的柱子没有变化：请求被 429 拒绝，桶和并发都不动，请求也没有进 EPP。
- **t=2 和 t=6 是两种不同的拒绝**：前者余量够，但并发到顶；后者并发有空，但额度不够。只限一个维度就会漏掉另一种。
- **t=7 是补扣**：输入估成 500，实际 620。账本以 `usage` 为准。

预扣按多少算，是一个取舍：

- **按上限全额扣**最安全。但客户端常填一个很大的值（4096、8192），额度看起来瞬间就用完了。
- **按历史平均输出扣**更平滑，但一批突发的长输出可以在短时间内超出配额。

策略文件里的 `maxCompletionTokensDefault` 与 `maxCompletionTokensCap` 就是调这个的。

### 3. 流式响应：用量从哪来

结算靠 `usage`。非流式响应里总是有它，流式响应里**默认没有**。下图是同一个请求（输入 7 个 token、输出 5 个）在三种写法下收到的 chunk：

![同一个流式响应：usage 出现在哪个 chunk，中途断开时还剩什么](/img/in-post/multi-tenancy-and-token-quotas-stream-usage-chunks.svg)

**说明**：

- **`include_usage: true`**：vLLM 在 `[DONE]` 之前多发一个 `choices` 为空、只有 `usage` 的 chunk。
- **中途断开就收不到它。**所以要精确记断开的请求，得再加 `continuous_usage_stats: true`，让每个 chunk 都带累计用量，代价是每个 chunk 大几十字节。

客户端多半不会主动写这个选项，所以**平台必须替它补上**：没写就加，写了 `false` 也改成 `true`。有三个地方可以补：

| 在哪里补 | 怎么开 | 谁看得到 `usage` |
|---|---|---|
| 外层网关改请求体 | 网关自己实现 | 外层、EPP、客户端 |
| 引擎强制输出 | vLLM `--enable-force-include-usage` | 外层、EPP、客户端 |
| EPP 改请求体 | `requestHandler.requestStreamUsage: true`（默认关） | **只有 EPP**：它转发前把客户端没要的 usage chunk 去掉 |

Table: 流式 `usage` 在哪一层补上，谁能看到

计费在外层做时，只开第三种不够：外层收到的流里没有 `usage`。它适合让 EPP 自己的指标和按权重公平记得准。

断开时按发生在哪一段来记：

| 情形 | 引擎侧发生了什么 | 怎么记 |
|---|---|---|
| 排队中断开 | 请求还在 EPP 的 flow control 队列里，未到引擎 | EPP 记为 503 `rejected-context-cancelled`；不计费、退还全部预扣 |
| 生成中客户端断开 | 网关关闭上游连接，vLLM 收到断开后中止该请求（释放 KV）；已生成的 token 已经花了 GPU | 按已生成计费：`continuous_usage_stats` 下用最后一个 usage<br/>否则按已转发的 SSE chunk 数（vLLM 默认每 chunk 一个 token 的增量，近似）<br/>输入按 prompt 全额 |
| 生成中上游断开（Pod 重启） | 引擎没了，客户端收到半截流 | 输入是否计费是策略问题；建议只记不扣，并对这类事件告警：GPU 花了，用户却没拿到完整结果，不能算进 goodput |

Table: 流式断开的三种情形与记账

### 4. 多个网关实例：余量要共享，扣减要原子

认证层自己通常也跑两三个实例。余量放在各自的内存里有两个问题：每个实例都按完整的额度放行，3 个实例合起来放出 3 倍；重启之后桶又是满的。所以余量要放在共享的地方，一般是 Redis。

共享之后还要防两个实例同时读到同一个余量。桶里剩 5,000，两个请求各要预扣 4,000：

| 时刻 | 实例 1 | 实例 2 | 先读后写 | 原子扣减 |
|---|---|---|---|---|
| 1 | 读到 5,000，够 | | 5,000 | 实例 1 检查并扣减，剩 1,000 |
| 2 | | 读到 5,000，够 | 5,000 | 实例 2 检查，1,000 < 4,000，返回 429 |
| 3 | 写回 1,000 | | 1,000 | 1,000 |
| 4 | | 写回 1,000 | 1,000，却放出去 8,000 | 1,000 |

Table: 两个网关实例同时预扣，先读后写与原子扣减的差别

「检查够不够」和「扣减」要在 Redis 里一次做完，常用一段 Lua 脚本，把三个维度一起判断：

```lua title="reserve.lua：三个维度都够才一起扣"
-- KEYS: tpm 桶、rpm 桶、并发计数；ARGV: 预扣的 token 数、并发上限
-- 按上次扣减以来的时间给桶补充，也要写在这段脚本里，这里省略
if tonumber(redis.call('GET', KEYS[1]) or '0') < tonumber(ARGV[1]) then return 'tpm' end
if tonumber(redis.call('GET', KEYS[2]) or '0') < 1 then return 'rpm' end
if tonumber(redis.call('GET', KEYS[3]) or '0') >= tonumber(ARGV[2]) then return 'concurrency' end
redis.call('DECRBY', KEYS[1], ARGV[1])
redis.call('DECR', KEYS[2])
redis.call('INCR', KEYS[3])
return 'ok'
```

还有两件事要事先定好：

- **Redis 不可用时放行还是拦下。**对外收费的模型一般放行、事后对账；共用的内部池一般退回各实例的本地限额，否则 B 的脚本又能打满整个池。
- **并发计数会泄漏。**实例在请求中途崩溃，没有人去减 1。给每个在途请求记一个带过期时间的条目，数条目，而不是只存一个数字。

### 5. `cached_tokens` 与对账

命中前缀缓存的输入 token 几乎不消耗 prefill 算力，API 厂商普遍对它打折。有了 `prompt_tokens_details.cached_tokens`，平台可以把"输入 token"拆成命中与未命中两种单价——这同时是给租户的一个正向激励：把 system prompt 放前面、保持会话连续，账单会变便宜，命中率也会变高。

断开的请求拿不到最后的 `usage` 时，也就不知道命中了多少，这部分只能按未命中的单价或统一约定的比例算。

EPP 自己也在记用量。它从 `usage` 里取值，暴露三个 histogram：`llm_d_epp_request_input_tokens`、`llm_d_epp_request_output_tokens`、`llm_d_epp_request_cached_tokens`，标签有 `model_name`、`target_model_name`、`fairness_id`、`priority` 和 `api_surface`。所以按租户、模型、优先级分的用量在 EPP 的 `/metrics` 上已经有了，可以拿来和账单对账。但 **histogram 不是账本**，丢一次抓取就丢一段；账单级的记录要写在网关的访问日志或专门的事件流里。

## 五、排队时先服务谁

过了第一道关的请求，额度都够。可 A 和 B 的额度加起来可以超过池的能力，这时请求在 EPP 里排队。

### 1. `InferenceObjective`：给请求定优先级

`InferenceObjective` 说明两件事：优先级是多少，对哪些池生效。llm-d 的 `guides/flow-control/objectives.yaml` 给了三档：

```yaml title="objectives.yaml：三档 InferenceObjective"
apiVersion: llm-d.ai/v1
kind: InferenceObjective
metadata:
  name: premium-traffic
  namespace: serve
spec:
  priority: 100
  poolRefs:
    - name: llama-70b-bf16
---
apiVersion: llm-d.ai/v1
kind: InferenceObjective
metadata:
  name: standard-traffic
  namespace: serve
spec:
  priority: 0
  poolRefs:
    - name: llama-70b-bf16
---
apiVersion: llm-d.ai/v1
kind: InferenceObjective
metadata:
  name: best-effort-traffic
  namespace: serve
spec:
  priority: -10
  poolRefs:
    - name: llama-70b-bf16
```

**说明**：

- **`spec.priority` 越大越优先**，允许负值，不写视为 0。
- **对哪些池生效**：用 `spec.poolRefs[]` 列 1～16 个名字，或用 `spec.poolSelector` 按标签选，至少写一个。
- **优先级之间是严格的，公平只在同一优先级内。**类型注释里写着：「flow control will always allow requests of higher priority to be served first. Fairness is only enforced and tracked between requests of the same priority.」

### 2. flow control：池满了才排队，按三层选下一个

`InferenceObjective` 只是给请求贴上优先级，真正排队的是 EPP 的 flow control（`pkg/epp/flowcontrol/`）。它默认关，要写 `featureGates: ["flowControl"]` 打开。

池没有饱和时，请求直接放行，GPU 有余量就不会人为限流。饱和之后，请求进队列：

**说明**：

- 队列是两级的：先按 `priority` 分 band，band 内每个 fairness ID 一条队列。图里画的是[下一节](#3-例子一次过载的-10-个-tick) tick 0 的状态。
- ①②③ 是出队时的三层选择：band 之间严格优先，band 内在各条流之间轮转，流内先到先出。
- 队列全在 EPP 的进程内存里，所以公平与优先级只在一个 EPP 进程看到的流量内成立。

要配的有四样：

| 配什么 | 可选的值 | 说明 |
|---|---|---|
| 怎样算饱和 | `concurrency-detector`：按在途请求数<br/>`utilization-detector`：按抓到的 KV、队列指标 | 后者受指标滞后影响，llm-d 的 guide 建议生产用前者 |
| 同一 band 内选哪个租户 | `global-strict-fairness-policy`：不分租户，全局排序（上游默认）<br/>`round-robin-fairness-policy`：各租户轮流<br/>`weighted-fair-share-fairness-policy`：按权重分 | 不改默认值，B 的 2000 个请求会按到达顺序排在 A 前面 |
| 同一租户内选哪个请求 | `fcfs-ordering-policy`：先到先服务<br/>`edf-ordering-policy`、`slo-deadline-ordering-policy`：按截止时间 | |
| 队列多长、等多久 | 每个 band 的 `maxRequests`、`maxBytes`<br/>`defaultRequestTTL`，默认 60 s | 满了或等超时就退回 |

Table: flow control 要配的四样东西

这些写在 [`epp-config.yaml` 的 `flowControl` 一段](/model-gateway-replica-routing-and-canary.html#2-写成配置)里。

### 3. 例子：一次过载的 10 个 tick

假设池已饱和、每个 tick 恰好释放 1 个在途槽位；A 是 `premium-traffic`（band 100），B、C 是 `standard-traffic`（band 0，两个 fairness ID），D 是 `best-effort-traffic`（band -10，`maxRequests` 缩成 2 便于演示）；TTL 缩成 8 tick。记法 `B3` = fairness ID B 有 3 个请求在排队；每行是该 tick 处理完到达与出队后的队列状态：

| tick | 到达 | band100（A） | band0：B | band0：C | band-10（D，上限 2） | 出队 | 说明 |
|---|---|---|---|---|---|---|---|
| 0 | A2 B3 C1 D3 | A2 | B3 | C1 | D2 | — | D 第 3 个进不了 band：429 rejected-saturated |
| 1 | — | A1 | B3 | C1 | D2 | A | |
| 2 | B1 | — | B4 | C1 | D2 | A | band100 清空前 band0 不动 |
| 3 | — | — | B3 | C1 | D2 | B | 同 band 内 round-robin：先 B |
| 4 | — | — | B3 | — | D2 | C | …再 C；C 空了 |
| 5 | A1 | — | B3 | — | D2 | A | 新到的 A 严格优先，插到 B 前 |
| 6 | — | — | B2 | — | D2 | B | |
| 7 | — | — | B1 | — | D2 | B | |
| 8 | — | — | — | — | — | B | D2 等满 8 tick：429 rejected-ttl-expired |
| 9 | — | — | — | — | — | — | 队列空、饱和解除：新请求直接放行 |

Table: flow control 的逐 tick 队列状态

**说明**：

- **优先级之间严格优先**：tick 5 新到的 A 越过已经等了 5 个 tick 的 B。它只在排队时插队，不会中断已经在生成的请求；要中断，得另开 `enableEviction`，而且只对负优先级有效；
- **公平只在 band 内**：B 有 4 个请求、C 只有 1 个，轮转时仍是一人一个，C 不会被 B 的数量淹没；
- **负 band 在饱和期间几乎拿不到槽位**：所以它的 `maxRequests` 与 TTL 应该配小，让 best-effort 请求快速拿到 `rejected-*` 去重试或降级，而不是在队列里占着内存等 60 s。

### 4. 被拒绝的原因与状态码

排不上的请求会被退回。
响应大多带 `x-llm-d-request-dropped-reason` 头（没有归类的内部错误不带）。状态码只有 400、429、500、503 几种，要知道为什么被拒得看这个头：

| 原因 | 状态码 | 什么时候 | 客户端怎么办 |
|---|---|---|---|
| `rejected-saturated` | 429 | band 或全局的队列满了；有的 Admitter 拒绝时也用它 | 退避后重试，有 `Retry-After` 就按它等 |
| `rejected-flow-limit` | 429 | 只有这个租户自己的队列满了（`maxRequestsPerFlow` / `maxBytesPerFlow`） | 降低自己的并发 |
| `rejected-ttl-expired` | 429 | 排队超过 TTL，池里有副本 | 退避后重试 |
| `rejected-over-quota` | 429 | 超过 `qos-contract` 的并发或日预算 | 按 `retry-after` 等 |
| `rejected-size-limit` | 400 | 超过 `qos-contract` 的单请求大小 | 改小请求，原样重试没用 |
| `rejected-no-endpoints` | 503 | 池是空的，或过滤后一个候选都不剩；池空时排到超时也算这一种 | 等副本恢复，或换一个池 |
| `rejected-context-cancelled` | 503 | 排队时客户端自己断开 | 通常已经收不到；它出现在日志和指标里 |
| `rejected-shutting-down` | 503 | EPP 正在退出 | 立即重试 |
| `rejected-internal` | 500 | flow control 内部出错 | 告警 |
| `evicted` | 429 | 已经转发，又被高优先级请求挤出 | 可以重试，但已生成的部分作废 |

Table: EPP 拒绝请求的原因与状态码

**说明**：

- **`rejected-*` 都没有消耗 GPU**，`evicted` 已经算了一部分。
- **监控要把 429 和 503 分开。**429 上升是限额或过载；503 上升先查副本，再查客户端超时。客户端等不及断开也记成 503，它不说明后端坏了。
- **认证层的 429 不带这个头**，靠它就能分清是额度用完了，还是池满了。

### 5. `enableEviction`：腾出已经占用的槽位

前面的规则只影响排队的请求，已经在生成的不受影响。如果 B 的长请求已经占满了池，A 再优先也要等它们结束。`enableEviction: true` 允许 EPP 把在途的**负优先级**请求杀掉腾位：高优先级请求被饱和挡住时，被挑中的请求收到 429 `evicted`，已生成的部分作废。优先级为 0 或更高的请求不会被杀。

## 六、按 3 : 1 分

### 1. 按权重公平：分的是工作量

按[第五章](#五排队时先服务谁)的配置，A 在 band 100、B 在 band 0，得到的是 **A 永远先走**，不是 3 : 1。外层的 TPM 也给不出比例：它限的是每个租户最多发进来多少，两个都没超额、加起来却超过池的能力时，按什么比例服务，它管不到。

要在排队时按 3 : 1 分，得把两个租户放进同一个 band，再换一种公平策略。llm-d-router v1.1.0 的 `weighted-fair-share-fairness-policy` 就是做这个的，它是 Alpha，要 `--allow-experimental-plugins`。

它给 band 里每条流记一个"虚拟服务量"。一个请求完成时：

$$
\text{虚拟服务量} \mathrel{+}= \frac{\text{输入 token} \times 1 + \text{输出 token} \times 2}{\text{权重}}
$$

（1 和 2 是默认系数，可配。）每次有空位，就从还有请求在排队的流里挑虚拟服务量最小的一条；一样小时，队首等得最久的先走。权重大的流涨得慢，被选中的次数就多。

```yaml title="epp-config.yaml 的改动：两个租户在同一个 band 里按 3 : 1 分"
plugins:
  - type: weighted-fair-share-fairness-policy
    parameters:
      flowWeights:           # 键是 fairness ID
        tenant-a: 3
        tenant-b: 1
      defaultFlowWeight: 1   # 没列出的流
flowControl:
  priorityBands:
    - priority: 0            # A、B 的 objective 都改成 standard-traffic
      maxRequests: "700"
      fairnessPolicyRef: weighted-fair-share-fairness-policy
      orderingPolicyRef: fcfs-ordering-policy
```

**例子**：A、B 一直有请求在排队，每个请求都是输入 1,000、输出 1,000，成本 1,000 + 2 × 1,000 = 3,000。选中一次，A 涨 3,000 / 3 = 1,000，B 涨 3,000 / 1 = 3,000。假设每次只空出一个槽位，上一个请求结束后才选下一个，并列时 A 的队首等得更久：

![按权重公平的 8 次出队：A 走 6 个请求，B 走 2 个](/img/in-post/multi-tenancy-and-token-quotas-weighted-fair-share.svg)

8 次里 A 走了 6 个、B 走了 2 个，工作量 18,000 : 6,000 = 3 : 1，两条流的虚拟服务量都停在 6,000。

它分的是工作量，不是请求数。把 A 的请求换成输入 500、输出 250（成本 1,000），B 换成输入 30,000、输出 1,000（成本 32,000）：

| 策略 | 出队比例 | 工作量 A : B | B 占 |
|---|---|---|---|
| `round-robin-fairness-policy` | 1 : 1 | 1,000 : 32,000 | 97% |
| 按权重 3 : 1 | A 走 96 个，B 走 1 个 | 96,000 : 32,000 | 25% |

Table: 请求大小相差 32 倍时，两种公平策略各把工作量分给谁

> [!NOTE] 按权重公平不管的几件事
>
> - **只在排队时起作用。**池没饱和时请求直接放行；A 空闲时 B 可以用满整个池，A 回来也不补发之前没用的份额。
> - **只在同一个 band 内。**跨优先级仍是严格优先。
> - **记账滞后。**成本在请求结束时才记，长请求在途期间看不出来，短时间内的比例会偏。
> - **每个 EPP 副本各记各的。**syncer 不同步它。
> - **要有准确的 `usage`。**流式响应里没有 `usage` 时，它只能按收到的事件数估输出。

### 2. `qos-contract`：超出约定的，降档或拒绝

`qos-contract` 也是 llm-d-router 的 Alpha 插件。它在排队之前检查每个租户的四项约定：同时在途（含排队）的请求数、单请求的输入上限、单请求的输出上限、每日加权 token 预算。超出约定不是马上拒绝，先降一档：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：qos-contract 怎样处理一个请求
flowchart TB
    A["<b>请求到达</b><br/>• 按 fairness ID 查到租户和它的档位"]
    Q{"四项约定<br/>都没超？"}
    OK["<b>按租户的档位进 band</b>"]
    L{"已经在<br/>最低档？"}
    D["<b>降一档进 band</b><br/>• 池空闲时照样立即服务<br/>• 排队时排在守约的请求后面"]
    X["<b>拒绝</b><br/>• 单请求太大：400，原样重试没用<br/>• 并发或日预算超了：429"]
    A --> Q
    Q -->|"没超"| OK
    Q -->|"超了"| L
    L -->|"还能降"| D
    L -->|"到底了"| X
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef mid fill:#fff3e0,stroke:#ef6c00;
    classDef bad fill:#ffebee,stroke:#c62828;
    class OK ok;
    class D mid;
    class X bad;
```

**说明**：

- 默认 `mode: report-only`，只记指标，不改任何请求；改成 `enforce-limits` 才生效；
- **没有 TPM。**时间窗口只有一个固定的 UTC 日，北京时间早上 8 点清零，一个租户可以在第一个小时花完全天预算；
- 计数在内存里，每个 EPP 副本一份，重启后日预算从头算起；
- 租户 ID 默认取自 `x-llm-d-inference-fairness-id` 头，它自己不做认证。
- **输出上限只约束自己写了上限的请求。**没写 `max_completion_tokens` 的不会被判超限，还是能一直生成下去，所以认证层改写上限那一步（[第四章第 1 节](#1-到达时预扣结束时多退少补)）仍然要做。

### 3. 三者的分工

| | 外层认证 + TPM | `qos-contract` | 按权重公平 |
|---|---|---|---|
| 回答什么 | 这个租户是谁，每分钟最多用多少 | 超出约定的请求，降档还是拒绝 | 都在排队时，下一个服务谁 |
| 限的是 | 绝对速率：RPM、TPM、并发 | 并发、单请求大小、日预算 | 相对比例 |
| 池空闲时 | 仍然限 | 仍会判定；降了档的请求照样立即服务，已在最低档的才拒 | 不起作用 |
| 多副本 | 限流器状态放 Redis 就能共享 | 每副本一份，限额除以 N | 每副本一份 |
| 认证与计费 | 做 | 不做 | 不做 |
| 稳定性 | 由所选的网关决定 | Alpha，默认只记录 | Alpha |

Table: 外层 TPM、`qos-contract` 与按权重公平的分工

外层认证 + TPM 不能省：租户身份从它来，另外两个插件都信任它注入的头；它是唯一在空闲时也限住绝对速率的一层；账单也以它为准。

### 4. 五种场景各分到多少

设池每分钟能处理 240 万 token，两个租户的请求构成相同，配额按上面的策略文件，A 300 万、B 100 万。

| 场景 | 外层 TPM 放行 | 池里发生什么 | 每分钟 A : B |
|---|---|---|---|
| 两个都打满 | A 300 万，B 100 万 | 400 万 > 240 万，排队，按权重分 | 180 万 : 60 万 |
| A 空闲，B 打满 | B 100 万 | 不排队，权重不起作用 | 0 : 100 万 |
| A 空闲，B 打满，**没有外层 TPM** | 不限 | B 用满整个池 | 0 : 240 万 |
| 两个都打满，**同 band 用 round-robin** | A 300 万，B 100 万 | 一人一个请求，B 先用完额度 | 140 万 : 100 万 |
| 两个都打满，**A 在 band 100、B 在 band 0**（[第五章](#五排队时先服务谁)的配置） | A 300 万，B 100 万 | A 严格优先，一家就能占满整个池 | 约 240 万 : 0 |

Table: 同一对租户在五种场景下各分到多少

最后一行里 B 按对半可以拿 120 万，但外层只放行 100 万，多出来的 20 万归 A。第一行持续下去队列会越来越长，超出的部分由 band 上限和 TTL 变成 429。

## 七、回答核心问题：两个租户同时打满

![两个租户同时打满时的三道关：能不能进、先服务谁、排在哪个副本](/img/in-post/multi-tenancy-and-token-quotas-two-tenants.svg)

**说明**：

- 三道关由不同的组件把守：认证层管能不能进，EPP 的 flow control 管先服务谁，EPP 的 scheduling profile 管排在哪个副本。
- A 的"三倍"在第一道关是更大的桶（TPM 与并发）。第二道关有两种选法：图里是 A 的优先级更高，排队时 A 全部先走；要按 3 : 1 分，就把两个租户放进同一个 band，用按权重公平（Alpha）。
- 第三道关不看租户：两个租户的请求落在同一个池、用同一套打分，所以隔离发生在时间上（谁先出队），不在空间上（谁用哪个副本）。

把前面的机制排成一张表，就是对"两个租户共用 4 个副本、A 的配额是 B 的三倍、同时打满"的回答：

| 决策点 | 谁决定 | 规则 | 依据 |
|---|---|---|---|
| 这个请求能不能进 | 认证层（外层配额） | 每租户每模型的 RPM / TPM 令牌桶 + 并发上限<br/>TPM 按输入估算 + 输出预扣扣减<br/>超则 429，不进 EPP | A 的桶是 B 的三倍：同样打满时 B 先撞到 429 |
| 进了之后先服务谁 | EPP flow control | 按 `InferenceObjective.spec.priority` 分 band，高 band 严格优先；同 band 内由公平策略在 fairness ID 之间选：轮转，或按权重（Alpha） | 若 A=premium(100)、B=standard(0)：饱和时 A 的队列先清空 B 才动；若两者同优先级、用 round-robin：各服务一个，A 的三倍只体现在桶更大；若两者同优先级、用按权重公平（权重 3 和 1）：按 3 : 1 分工作量 |
| 等多久放弃 | EPP flow control | `defaultRequestTTL`（60 s）到了 429；band 的 `maxRequests` / `maxBytes` 满了立即 429；客户端先断开记 503 | 负优先级 band 给小 `maxRequests`，让 best-effort 快速失败而不是排长队 |
| 排在哪个副本 | EPP scheduling profile | 与租户无关：`utilization-filter` 丢掉 KV > 0.9 或队列 > 4 的 → 加权分（前缀 3、队列 2、KV 2、LoRA 1）→ 最高分 | 4 个副本对两个租户是一个池；租户隔离在时间（排队顺序）上而不在空间（副本）上 |
| "配额"是什么 | 平台设计 | 对租户：输入 / 输出 token（TPM）+ 并发数 + RPM；对平台：GPU 时间用于成本核算 | 请求数量纲错误；GPU 时间到达时不可知 |
| 断开怎么算 | 认证层 + EPP | 排队中断开退全部预扣<br/>生成中断开按已生成结算（`continuous_usage_stats` 或 chunk 数）<br/>`usage` 靠网关强制 `include_usage` | 见[第四章第 3 节](#3-流式响应用量从哪来) |

Table: 两个租户共用副本的决策规则表

如果要在**空间上**隔离两个租户（B 的突发不能影响 A 的 TTFT，哪怕 A 有余量），那就不是配额问题而是**两个池**：A 独占 3 个副本的池、B 用 1 个副本的池，各自一条 `HTTPRoute` 按租户头匹配。代价是 A 空闲时 B 用不上那 3 个副本，这就是隔离和利用率之间的取舍。

## 八、验证、代价与边界

### 1. 每个机制要付什么

| 机制 | 换来什么 | 代价 |
|---|---|---|
| 剥头、验证、注入 | 租户伪造不了优先级 | GIE 和 llm-d 不提供，要另接 AI 网关或自己写 |
| TPM 预扣与结算 | 按 GPU 消耗限流，账单有据 | 预扣不准，额度会抖动<br/>断开时的计数可能是近似的<br/>每个请求多一次 Redis 往返 |
| 补 `include_usage` | 流式请求也记得到账 | 客户端可能收到它没要的 chunk |
| 优先级 | 过载时高优先级先走 | 持续打满时，低优先级一个也轮不到 |
| flow control 排队 | 过载时按规则等，不是全部挤进引擎 | 队列在 EPP 内存里，每个副本各排各的<br/>打开后饱和时的行为会变，要重新调 TTL 与 band 上限 |
| 按权重公平 | 排队时按比例分工作量 | Alpha；只在排队时、同一个 band、同一个 EPP 副本内生效<br/>成本在请求结束时才记，短时间内会偏 |
| `qos-contract` | 超约先降档，不必直接拒绝 | Alpha；计数在内存里，重启从头算；没有 TPM |

Table: 多租户与配额各机制的代价

### 2. 在 mini-platform 里验证

用[《模型网关》](/model-gateway-replica-routing-and-canary.html#2-用-ttft-comparepy-对比两条入口)里的 `ttft-compare.py` 当负载，认证层已按 `tenants/*.yaml` 配好。分三步，一步验证一层：

1. **外层配额**：用 `--api-key sk-tenant-b` 跑，把 `--max-tokens` 调大，让每分钟 token 数超过 B 的 `tpm: 1000000`。B 应出现 429，同样负载的 A 不出现；EPP 的 `llm_d_epp_request_input_tokens_count{fairness_id="tenant-b"}` 增速在 429 出现后趋平。
2. **优先级**：两侧同时打满，A 用 `premium-traffic`、B 用 `standard-traffic`。按 `priority` 标签分开看 `llm_d_epp_flow_control_request_queue_duration_seconds`，B 的排队时长应明显长于 A。
3. **按权重公平**：把 A 也改成 `standard-traffic`，band 0 换成按权重公平，再同时打满。两个 `fairness_id` 的加权 token 增速（输入 + 2 × 输出）应接近 3 : 1，`llm_d_epp_weighted_fair_share_virtual_service` 里两条流应大致齐头并进。

### 3. 什么时候不该上

- **只有一个租户**：不需要这一层。怕突发打满，用 band 的 `maxRequests` 和 TTL 就够了。
- **租户之间不用付账、也很少同时打满**：先只做认证和并发上限。并发直接对应 KV 占用，也不用估算 token。
- **要求任何时刻都精确拿三倍**：按权重公平是 Alpha，成本在请求结束时才记，每个 EPP 副本各记各的，只保证持续排队时长期接近 3 : 1。要硬性保证就给两个租户各建一个池。
- **B 的突发不能影响 A 的 TTFT，哪怕一点**：这不是配额能给的，分两个池。

## 九、本文小结

回到核心问题：两个租户同时打满时谁先走、排在哪个副本；「配额」指什么。

- **身份**：剥掉客户端自带的 `x-llm-d-*` 头，验证，再注入 fairness ID 和 objective。
- **配额的单位**：对租户用 token（TPM，输入加输出），并发约束 KV 占用，RPM 约束控制面开销；GPU 时间只用于内部成本核算。
- **记账**：预扣 = 输入估算 + 输出上限，同时把请求里的上限改成这个值；结束时按 `usage` 多退少补。流式必须补 `include_usage`，断开按已生成的算。
- **多实例**：余量放在 Redis，检查和扣减在一段脚本里做完。
- **排队**：池满了才排。优先级之间严格先后，同一优先级内按公平策略选租户，租户内先到先服务。
- **3 : 1**：优先级给不出比例。同一个 band 加按权重公平才能按 3 : 1 分工作量，它是 Alpha，只在排队时生效。
- **退回**：限额和过载是 429，没有副本或排队中断开是 503，请求太大是 400，具体原因看 `x-llm-d-request-dropped-reason`。
- **隔离发生在时间上，不在空间上**：两个租户用同一组副本。要空间隔离就分两个池。

**落地顺序**：

1. 认证层先做到剥头、验证、注入，并记下每个租户的 `usage`，只记不限。
2. 看一两周的真实用量，再定 TPM、并发、RPM。
3. 打开预扣与结算，余量放共享存储。
4. 出现过「都没超额但互相影响」，再开 flow control 的优先级。
5. 需要按比例分，最后才上按权重公平。

到这里，平台有了一个能按租户限额、按规则排队、逐 token 记账的入口。它管的都是自己 GPU 上的模型；上层应用还会用到供应商的 API，怎样用一个入口、一张账单管住两边，见[《模型即服务》](/maas-multi-provider-routing-failover-and-reconciliation.html)。

本文涉及的源码位置：

| 内容 | 位置 |
|---|---|
| 控制头 | `llm-d-router pkg/epp/metadata/consts.go`：`ObjectiveKey`、`FlowFairnessIDKey`、`DefaultFairnessID` |
| `InferenceObjective` | `llm-d-router apix/v1/inferenceobjective_types.go`（`llm-d.ai/v1`） |
| flow control | `llm-d-router pkg/epp/flowcontrol/`；配置在 `apix/config/v1/endpointpickerconfig_types.go` 的 `FlowControlConfig`、`PriorityBandConfig` |
| 拒绝原因 | `llm-d-router pkg/epp/requestcontrol/admission.go`：`translateFlowControlError`；`pkg/common/error/` |
| 按权重公平 | `llm-d-router pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare/` |
| `qos-contract` | `llm-d-router pkg/epp/framework/plugins/requesthandling/requestheader/qoscontract/` |
| 用量指标 | `llm-d-router pkg/epp/handlers/response.go`：`HandleResponseBody`；`pkg/epp/metrics/llm_d_router_metrics.go` |
| 三档 objective、信任边界 | `llm-d guides/flow-control/`；`docs/api-reference/epp-http-headers.md` |
| 流式 `usage` | `vllm/entrypoints/serve/engine/protocol.py`、`vllm/entrypoints/generate/base/protocol.py`：`StreamOptions`、`UsageInfo`、`PromptTokenUsageInfo`<br/>`llm-d-router` 的 `parsers/openai/openai.go`：`extractUsage` |

Table: 本文涉及的源码位置

## 十、自测

1. 网关的“配额”能是 GPU 时间吗？三种能配的配额各防什么？

   <details markdown="1"><summary>答案</summary>

   不能——网关看不见 GPU，GPU 时间是事后按 pod label 归因的账；RPM 防请求洪水，TPM（输入 + 输出合计）防长 prompt / 长输出吃光容量，并发数防单租户占满 KV 池。

   </details>

2. 两个租户的配额是 A : B = 3 : 1。外层 TPM、优先级、按权重公平各能做到什么？怎么配才是 3 : 1？

   <details markdown="1"><summary>答案</summary>

   外层 TPM 限绝对速率：A 每分钟最多用 B 的三倍，池空闲时也限，但排队时先服务谁它管不到。优先级是严格的：A 更高就是 A 先走完再轮到 B，不是 3 : 1。要在排队时按 3 : 1 分工作量，把两个租户放进同一个 priority band，用 `weighted-fair-share-fairness-policy` 配 `flowWeights` 3 和 1；它是 Alpha，要 `--allow-experimental-plugins`，只在排队时、单个 EPP 副本内生效，所以外层的认证和 TPM 仍要保留。

   </details>

3. 客户端在请求里写了 `max_completion_tokens: 32000`，策略文件的 cap 是 8192。网关只按 8192 预扣、不改请求，会怎样？

   <details markdown="1"><summary>答案</summary>

   引擎按 32000 执行，最多多生成 23,808 个没有预扣的 token，要到结束时才补扣。这段时间里余量是虚高的，同一租户的其他请求会被多放进来。所以预扣用的值要写回请求里。

   </details>

4. 一个流式请求生成到一半客户端断开。请求只带了 `include_usage: true`，账怎么记？

   <details markdown="1"><summary>答案</summary>

   `include_usage` 的用量在最后一个 chunk 里，断开时还没发，拿不到。只能按已经转发的 chunk 数估输出，输入按 prompt 全额，命中了多少缓存也不知道。要精确，请求里再加 `continuous_usage_stats: true`，用最后收到的那个 chunk 里的累计值。

   </details>

5. 认证层从 1 个实例扩到 3 个之后，租户 B 每分钟用掉了将近 300 万 token，它的配额是 100 万。最可能的原因是什么？

   <details markdown="1"><summary>答案</summary>

   余量放在每个实例自己的内存里，三个实例各放行 100 万。要把余量放到共享存储，并让「检查够不够」和「扣减」一次原子地做完，否则两个实例会同时读到同一个余量。

   </details>

[^q0]: 分三步决定。**能不能进**由认证层决定：每租户每模型的 RPM、TPM、并发，超了直接 429，不进队列；A 的桶是 B 的三倍。**谁先走**由 EPP 的 flow control 决定，池满了才排队：优先级之间严格先后，所以 A 的优先级更高时是 A 全部先走，不是 3 : 1；要按 3 : 1 分工作量，把两个租户放进同一个 band，用 `weighted-fair-share-fairness-policy` 配权重 3 和 1（Alpha，只在排队时、单个 EPP 副本内生效）。**排在哪个副本**与租户无关，两家用同一套过滤和打分。详见[第五章](#五排队时先服务谁)、[第六章](#六按-3--1-分)、[第七章](#七回答核心问题两个租户同时打满)。
[^q1]: 对租户是 token 数（TPM，输入加输出），另加并发数约束 KV 占用、RPM 约束与 token 无关的控制面开销。不是请求数，因为一个请求可以是 500 token 也可以是 30k；也不是 GPU 时间，因为它到达时不可知，同一个请求在不同时刻花的 GPU 时间也不同，只用来做内部成本核算。输出多长到达时不知道，所以先按上限预扣，结束时按 `usage` 结算。详见[第三章](#三配额按什么算)、[第四章](#四预扣与结算)。
