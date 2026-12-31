---
layout: slides
title: "模型服务：从引擎副本到按量计费的 API"
subtitle: "系列精华 · 五篇正文：管副本、管请求、管多家供应商"
permalink: /slides/model-serving-platform.html
series: model-serving-platform
date: 2026-09-29 23:30:00 +0800
author: arganzheng
description: "《模型服务》系列的分享用幻灯片：副本的形态与扩缩容、平台选型、按 KV cache 选副本、租户配额与 token 记账、多家供应商之间的端点选择、失败切换、统一用量与对账。"
theme: white
transition: slide
---

## 系列回答的问题

> 一个模型已经能在一台机器上响应请求，怎样把它变成**很多团队和客户都能用、按用量收费的 API**？

| 微服务里的做法 | 换成 LLM 以后 |
|---|---|
| 看 CPU 利用率扩容 | 负载在引擎的队列和 KV cache 里，新副本要几分钟才能用 |
| 轮询 | 每个副本缓存的前缀不同，选错就要重新 prefill |
| 按 QPS 限流 | 500 token 和 30,000 token 的请求差 60 倍 |
| 失败了换一个实例重试 | 流式输出已经发了一半，重来要再付一次钱 |

<aside class="notes" markdown="1">
总纲：/model-serving-platform.html。
骨架和微服务一样：副本、负载均衡、限流、灰度、账单。每一处的前提都变了。
</aside>

---

## 五篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：从副本、到请求、再到多家供应商
flowchart LR
    subgraph S1["管副本"]
        direction TB
        P1["<b>01 推理副本与扩缩容</b><br/>形态、冷启动、阈值"]
        P2["<b>02 Serving 平台选型</b><br/>KServe、llm-d、Dynamo"]
        P1 --> P2
    end
    subgraph S2["管请求"]
        direction TB
        P3["<b>03 模型网关</b><br/>选副本、选版本"]
        P4["<b>04 多租户与配额</b><br/>谁能进、谁先走"]
        P3 --> P4
    end
    subgraph S3["管供应商端点"]
        P5["<b>05 MaaS</b><br/>路由、切换、对账"]
    end
    S1 -->|"请求发给哪个副本"| S2
    S2 -->|"自己没有，或装不下"| S3
    classDef own fill:#e3f2fd,stroke:#1565c0;
    classDef ext fill:#fff3e0,stroke:#ef6c00;
    class P1,P2,P3,P4 own;
    class P5 ext;
```

**每往外包一层，能看到的内部状态就少一层**

<aside class="notes" markdown="1">
蓝色四篇在自己的集群里，橙色一篇要和别的公司打交道。
</aside>

<!-- v -->

### 每一层看得到什么

| | 决策的单位 | 看得到什么 | 付出的代价 |
|---|---|---|---|
| 01、02 | 副本 | 副本的指标 | GPU 小时 |
| 03、04 | 请求 → Pod | 副本的指标，每 50 毫秒抓一次 | 每个请求多一次 EPP 往返 |
| 05 | 请求 → 端点 | 只有上游的响应 | 上游的 token 账单 |

<aside class="notes" markdown="1">
前四篇都能读到引擎的指标，05 只能从状态码、每个 chunk 到达的时间和 usage 推断。
</aside>

---

## 01 · 推理副本：扩缩容看什么、提前多久

**只靠指标反应，提前量就变成高峰时的过配**

![三种扩缩方案在同一时间轴上的对照](/img/in-post/inference-replicas-and-autoscaling-scaling-timeline.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /inference-replicas-and-autoscaling.html。
TP=4 的 70B，晚高峰 2 → 6 副本，就绪 8 分钟。CPU 没有意义；在途请求数和 KV 占用在饱和之前就上升，排队长度只能兜底。可预测的高峰用定时触发提前。
</aside>

<!-- v -->

### 三种方案的代价

| 方案 | 平时 / 高峰副本 | 每天多占 |
|---|---|---|
| 只靠指标，阈值 41（饱和点 64 的 64%） | 3 / 8 | 约 112 卡时 |
| 定时提前 12 分钟，阈值 56，缩容窗口 15 分钟 | 2 / 6 | 约 **13 卡时** |
| 常驻 6 个副本 | 6 / 6 | 约 329 卡时 |

$$N \cdot C - 1.1\,N\tau \ge r\,(T_{\text{signal}} + T_{\text{ready}})$$

<aside class="notes" markdown="1">
C = 64，r = 6.25 并发/分钟，信号 1 分钟加就绪 8 分钟，余量要 56。N = 3 时阈值不超过 41。三行都是按假设推演的，不是实测。
</aside>

<!-- v -->

### 8 分钟由哪几段组成

**前三段平台能压，后两段归引擎**

![扩容时间的五段分解](/img/in-post/inference-replicas-and-autoscaling-scaleup-time-breakdown.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
调度、拉镜像、拉权重、加载到显存、预热。预拉镜像、把权重缓存到节点本地，都是把东西从 Pod 搬到节点。
</aside>

<!-- v -->

### 缩容：先摘入口，再排空，最后删除

**vLLM 默认不等在途请求**

![缩掉 group 1 时一组 Pod 的排空时间线](/img/in-post/inference-replicas-and-autoscaling-group-drain-timeline.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
--shutdown-timeout 默认 0，SIGTERM 即中止。要 preStop 等几秒让入口摘除，再排空，宽限期大于两者之和。节点维护先 cordon，再删 leader，最后 drain。
</aside>

---

## 02 · Serving 平台选型：KServe、llm-d、Dynamo

**先看最主要的需求，不要两套叠着用**

| | KServe | llm-d | Dynamo |
|---|---|---|---|
| 用户写什么 | 一个 CRD | Helm + Kustomize | DGD，或只写目标 |
| 入口 | Gateway API + EPP | Gateway API + EPP | 自带 Frontend |
| 扩缩容 | KEDA | KEDA + EPP 指标 | Planner 或 KEDA |
| 适合 | 多团队自助，含传统模型 | 自己调路由插件 | 一套栈管到底 |

<aside class="notes" markdown="1">
原文 /choosing-a-serving-platform-kserve-llm-d-dynamo.html。
DGD 是 DynamoGraphDeployment。两三个单机副本三套都不需要，Deployment 加 KEDA 就够。Dynamo 上线前要改两个默认值：宽限期 60 秒、请求迁移关闭。
</aside>

<!-- v -->

### 平台替你生成什么

**写一份声明，得到副本、路由和扩缩容对象**

![Serving 平台的控制面、副本形态与扩缩容回路](/img/in-post/choosing-a-serving-platform-kserve-llm-d-dynamo-control-plane-replicas-and-scaling.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
一个 Pod 装得下用 Deployment；一个副本要多个 Pod 用 LeaderWorkerSet；PD 分离用两组对象。KServe 的 LLMInferenceService 按形状生成这些对象，加上 InferencePool、EPP 和 HTTPRoute。
</aside>

<!-- v -->

### 上线前先查的默认值

**平台生成对象，不替你定阈值和排空时间**

| 平台 | 默认值 | 不改会怎样 |
|---|---|---|
| KServe | 在途请求 40 秒 | 更长的回答被截断 |
| Dynamo | 宽限期 60 秒，请求迁移关闭 | 缩容时中断长回答 |
| Dynamo | `max_gpu_budget` 8 张卡 | Planner 扩到 8 张就停 |

<aside class="notes" markdown="1">
冷启动时间、排空时间、扩缩容阈值，三套都不替你定，要自己压测。Triton 适合一个进程服务很多个小模型，Ray Serve 适合 Python 逻辑重的多阶段流程。
</aside>

---

## 03 · 模型网关：请求发给哪个副本

**先过滤过载的，再按前缀、队列、KV 打分**

![4 个副本先过滤、再加权打分：r3 总分最高](/img/in-post/model-gateway-replica-routing-and-canary-filter-and-score.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /model-gateway-replica-routing-and-canary.html。
KV 使用率大于 0.9 或队列大于 4 的副本先淘汰，缓存再好也不选。剩下的按前缀 3、队列 2、KV 2、LoRA 1 加权，空闲的 r3 以 4.40 分赢过命中 75% 的 r2。
</aside>

<!-- v -->

### 一个请求走过网关

![一次请求走过模型网关：Envoy 在数据路径上，EPP 在旁路](/img/in-post/model-gateway-replica-routing-and-canary-request-path.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
网关经 ext_proc 问 EPP 该发给谁，EPP 用请求头把选中的 Pod 告诉网关。
</aside>

<!-- v -->

### 为什么不能轮询

**轮询时，前几轮约一半的请求要整段重算**

| 64 个会话 × 8k，4 个副本各约 46 万 token | 轮询 | 按前缀选副本 |
|---|---|---|
| 每个副本要放 | 512k，放不下 | 128k |
| 第 2–5 轮要整段重算的请求 | 约一半 | 没有 |
| 一轮的 TTFT | 要重算的 0.5 秒以上 | 几十毫秒 |

EPP 的打分权重：前缀 3、队列 2、KV 2、LoRA 1

<aside class="notes" markdown="1">
数字是推演值。打分之前先过滤：KV 使用率大于 0.9 或队列大于 4 的副本直接淘汰，缓存再好也不选。
</aside>

<!-- v -->

### Dynamo 的路由：成本最低的 worker

**要算的 prefill 块 + decode 块，取最小**

![Dynamo 路由器按块数算成本：三个 worker 的例子](/img/in-post/model-gateway-replica-routing-and-canary-dynamo-routing-cost.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
只看命中选 W1，只看负载选 W2，两项相加选 W3。worker 不发 KV 事件时没有命中信息，只按负载选，也不报错。
</aside>

<!-- v -->

### 灰度会损失缓存

**让一个会话固定在一个版本上**

| 办法 | 适合什么 | 对缓存的影响 |
|---|---|---|
| 池间按权重分流 | 任何两个版本 | 会话会被送到没有它缓存的池 |
| 池内改写模型名 | 只有 LoRA 版本 | 缓存按 adapter 分开，换版本要重新 prefill |

<aside class="notes" markdown="1">
认证层按会话 ID 哈希，落在比例内的注入一个头，HTTPRoute 按这个头定向；直接用权重分流，同一会话会在两个池之间来回。池内是 InferenceModelRewrite。同一个基座的两个 adapter 版本不能共用前缀缓存。
</aside>

---

## 04 · 多租户与配额：谁能进、谁先走

**能不能进看 token 桶，先服务谁看优先级和权重，去哪个副本看缓存**

![两个租户同时打满：能不能进、先服务谁、排到哪个副本](/img/in-post/multi-tenancy-and-token-quotas-two-tenants.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /multi-tenancy-and-token-quotas.html。
A 的配额是 B 的三倍。外层认证层按 RPM、TPM、并发返回 429；内层 EPP 优先级之间严格优先，同一级由公平策略决定：默认不分租户，可换成轮转，或按权重 3 : 1 分（Alpha，只在排队时、单个 EPP 副本内生效）；TPM 限绝对用量，空闲时也限，所以不能省；选副本与租户无关。
</aside>

<!-- v -->

### token 先预扣，再结算

**配额是 token，不是请求数，也不是 GPU 时间**

![租户 B 的 TPM 桶：预扣、结算与两种 429](/img/in-post/multi-tenancy-and-token-quotas-quota-bucket-timeline.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
预扣 = 输入估算 + min(max_completion_tokens, 单请求上限)，按 usage 结算。一个 TPM 桶，输入和输出合计，计价时再分单价。流式请求要由网关强制打开 include_usage。
</aside>

<!-- v -->

### 3 : 1 在两处落地

**优先级是严格先后，给不出 3 : 1**

![按权重公平的 8 次出队：A 走 6 个请求，B 走 2 个](/img/in-post/multi-tenancy-and-token-quotas-weighted-fair-share.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
外层的 token 桶限绝对用量，空闲时也限；内层的权重只管排队时的比例。权重公平是 Alpha，只在单个 EPP 副本内生效。
</aside>

---

## 05 · MaaS：同名端点发给谁

**算这一次的实际花费，不比标价**

![同一个请求在五个端点上的花费](/img/in-post/maas-multi-provider-routing-failover-and-reconciliation-cache-cost.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /maas-multi-provider-routing-failover-and-reconciliation.html。
输入 6 万 token、输出 1,200 token。官方命中 5 万个缓存 token，0.042 美元；标价相同的 Fireworks 0.132；标价减半的 Spot 0.066。官方命中 61% 以上就比 Spot 便宜。价格是北京时间 2026-12-29 查询的。
</aside>

<!-- v -->

### 先过滤，再比较

**47 个端点过滤到 13 个**

| 步骤 | 看什么 |
|---|---|
| 过滤 | 最大输出、支持的参数、公开的校验成绩、服务档位 |
| 花费 | 这个会话上一次发给了谁，预计命中多少缓存 |
| 延迟 | TTFT 和输出速度分开记，看分位数 |
| 可用性 | 端点出错、429、请求自身的错误分开统计 |

<aside class="notes" markdown="1">
路由的单位是端点：31 家供应商开出 47 个端点，同一家也有不同的量化、区域和服务档位。校验成绩当门槛用，不当排名用。
</aside>

<!-- v -->

### 上游断了：重发、续写还是报错

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：按客户收到了什么决定怎么办
flowchart LR
    Q1{"已转发过<br/>模型输出？"}
    Q2{"纯文本，且备用<br/>端点支持预填？"}
    R1["<b>换一家重发</b><br/>客户感觉不到"]
    R3["<b>续写</b><br/>从断点接着写"]
    R2["<b>报错</b><br/>客户端从头重来"]
    Q1 -->|"没有"| R1
    Q1 -->|"有"| Q2
    Q2 -->|"是"| R3
    Q2 -->|"不是"| R2
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef q fill:#fff3e0,stroke:#ef6c00;
    class R1,R3 ok;
    class R2 bad;
    class Q1,Q2 q;
```

**思考、工具调用、限定格式的输出都不续写**

<aside class="notes" markdown="1">
长输入的会话先在原端点重试一次，缓存还在那里。备用端点如果忽略预填，客户会看到重复的内容，所以要逐个验证。
</aside>

<!-- v -->

### 两个例子的断点

![两个例子里两次尝试的输入、输出与花费](/img/in-post/maas-multi-provider-routing-failover-and-reconciliation-failover-two-examples.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
例一带思考，从头重来，前 700 个 token 白写。例二是纯文本，续写 0.002025 美元，从头重来 0.002340，省 13%。
</aside>

<!-- v -->

### 第 700 个 token 断开，谁付钱

| 情形 | 付多少（美元） |
|---|---|
| 上游出错，经 OpenRouter | 客户付 0 |
| 上游出错，自己直接接供应商 | 最多 0.037 |
| 客户自己取消，经 OpenRouter | **0.127** |
| 正常写完 | 0.042 |

取消更贵：缓存命中数在流的末尾才报，断开就收不到

<aside class="notes" markdown="1">
60,000 个输入全按未命中算是 0.120，加 700 个输出 0.007。Gemini 的多数模型是例外，OpenRouter 会在后台最多等 10 秒。
</aside>

<!-- v -->

### 各家的用量换成同一种记法

**同样叫 input_tokens，一家含缓存，一家不含**

![四家用量字段与统一记法的对应](/img/in-post/maas-multi-provider-routing-failover-and-reconciliation-usage-fields.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
统一成未命中、缓存读、缓存写、输出四项。把 OpenAI 的口径当成 Anthropic 的，0.042 会算成 0.142，是 3.4 倍。Gemini 的输出要加上思考。
</aside>

<!-- v -->

### 与上游对账

**两边一致，只说明上游前后说法相同**

| 级别 | 核什么 | 能发现什么 |
|---|---|---|
| 逐请求 | token 数，不设容忍度 | 漏记的尝试、口径错误 |
| 按天 | 金额，两边都用 UTC | 单价配错、高峰价 |
| 按月 | 折扣、额度、税 | 合同条款没有生效 |
| 固定请求抽查 | 和官方端点比输入总数 | 上游多报 |

<aside class="notes" markdown="1">
账本以尝试为单位。例子里有一条多了 4,380 个 token，金额只差 0.001 美元，按金额设阈值会漏掉。
</aside>

---

## 贯穿五篇：缓存在哪，请求就去哪

| 层 | 缓存丢了会怎样 | 怎样留住 |
|---|---|---|
| 副本 | 新副本是空的，要重新 prefill | 缩容放慢，别反复增减 |
| 网关 | 一轮多 0.5 秒 | 按前缀选副本，会话固定在一个版本 |
| 供应商 | 0.042 变成 0.132 美元 | 会话粘性，断开先在原端点重试 |

**在自己的集群里丢的是时间，在供应商那里丢的是钱**

<aside class="notes" markdown="1">
三层都不能死守：副本过载时 EPP 会淘汰它，端点出错时会话会换到下一个。
</aside>

<!-- v -->

### 一个 token 的账

| 时刻 | 算什么 | 数从哪来 |
|---|---|---|
| 到达 | 预扣额度 | 自己估的输入 + 最大输出 |
| 结束 | 结算，多退少补 | 引擎或上游报的 `usage` |
| 每次尝试之后 | 记账 | 归一后的四项 × 单价 |
| 第二天和月底 | 与上游核对 | 上游的用量导出和账单 |

<aside class="notes" markdown="1">
自己运行模型时，账到「结算」就结束了。发给别家以后 usage 变成对方的说法，才多出后两行。
</aside>

---

## 常见误区

| 误区 | 正确的说法 |
|---|---|
| 阈值调准了就不会过配 | 可预测的高峰用定时触发 |
| 装了平台，扩缩容就不用管了 | 平台生成对象，阈值要自己定 |
| 给 A 更高优先级就是 3 : 1 | 外层 token 桶限用量，同一优先级内按权重分 |
| 两个 LoRA 版本可以共用前缀缓存 | 缓存按 adapter 分开 |
| 标价低的端点更便宜 | 长输入先看缓存命中 |
| 断了就换一家接着写 | 只有纯文本能续写 |
| token 数对得上就没有多收 | 要用固定请求和官方比较 |

<aside class="notes" markdown="1">
完整的误区表和通关自测：/model-serving-platform-series-recap-and-self-test.html。
</aside>

---

## 下一步

- 自测：[《系列总结与通关自测》](/model-serving-platform-series-recap-and-self-test.html)
- 往里一层：[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)讲引擎的调度与缓存
- 往下一层：[《集群与资源》](/gpu-cluster-and-resources.html)讲 GPU、调度、网络和存储
- 回到总纲：[《模型服务》](/model-serving-platform.html)

<aside class="notes" markdown="1">
五篇正文都有动手部分：serve/、gateway/ 需要 GPU 集群，MaaS 的脚本在普通电脑上就能运行。
</aside>
