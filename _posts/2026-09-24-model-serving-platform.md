---
layout: post
title: 模型服务：从引擎副本到按量计费的 API（总纲）
subtitle: "Model Serving: from Engine Replicas to a Metered API"
tags: [Kubernetes, LLM, Gateway, MaaS, AI, AI-Infra]
catalog: true
date: 2026-09-24 22:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的软件版本有些发布于本文日期之后，见[组件与版本基线](#组件与版本基线)。

## 内容简介

《模型服务》是一组系列文章，面向已经能用 vLLM 这类引擎跑起一个模型、准备把它交给别人使用的工程师。引擎解决的是一个进程怎样把 token 算得快；这个系列讲引擎外面的事：副本怎样增减，请求发给谁，用量怎样记，什么时候要借用别家的模型。

它回答的问题是：

> **一个模型已经能在一台机器上响应请求，怎样把它变成很多团队和客户都能用、按用量收费的 API？[^q0]**

系列共五篇正文加一篇总结。五篇管三种单位：副本、请求、供应商端点，每一种在引擎外面多包一层：

| 管的单位 | 篇 | 回答什么 |
|---|---|---|
| 副本 | [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html) | 一个副本是几个 Pod，要几个，提前多久加 |
| ^^ | [《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html) | KServe、llm-d、Dynamo 各替你生成什么，选哪一个 |
| 请求 | [《模型网关》](/model-gateway-replica-routing-and-canary.html) | 发给哪个副本，新旧版本怎样分流 |
| ^^ | [《多租户与配额》](/multi-tenancy-and-token-quotas.html) | 谁能进，谁先走，按什么记账 |
| 供应商端点 | [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) | 发给哪一家，断了怎么办，账对不对 |

Table: 五篇正文各管什么

> [!TIP] 第一遍怎么读
> - **自己部署模型**：先读[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)第二、六、七章和[《模型网关》](/model-gateway-replica-routing-and-canary.html)第二、三、四章，这是主干。副本要跨机器时再读前者的第三章；已经选定平台的，[《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html)只看对应的一章。
> - **几个团队共用**：再读[《多租户与配额》](/multi-tenancy-and-token-quotas.html)。
> - **只调用别家的模型**：直接读[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html)。它需要的前置知识只有「前缀缓存」和「按 token 计费」，前者见[《KV Cache》](/kv-cache-memory-core.html)，后者见[《多租户与配额》](/multi-tenancy-and-token-quotas.html)第三章。
> - **都有**：按顺序读，最后用[《系列总结与通关自测》](/model-serving-platform-series-recap-and-self-test.html)检查。

## 缩写

{% include glossary-table.html series="model-serving-platform" %}

## 为什么写这个系列？

### 引擎之外还有五类问题

一个 vLLM 进程能服务一个模型。一个平台要服务几十个模型、很多个租户、多种硬件和不同的 SLA，于是多出五类问题：

1. 有的模型一张卡就够，有的一个副本要占两台机器，有的要把 prefill 和 decode 分到两组卡上；
2. 流量有高峰，而加一个 70B 的副本要等好几分钟；
3. 几个团队共用同一批副本，有的要保证延迟，有的只要便宜；
4. 同一个模型名后面挂着新旧两个版本，要分流，也要能回滚；
5. 每个请求都要按 token 记账，自己的 GPU 不够或没有某个模型时，还要向别的公司买。

引擎不关心这些，也不应该关心。它只负责把收到的请求算完，并把自己的状态放在指标里。

### 引擎对这一层的需求

用一个具体的服务把需求列全：

- 一个 30B 模型，TP=2，每个副本占两张 80 GB 的卡；
- 白天 6 个副本，夜间 1 个；
- 同一个模型名下，要灰度一个 FP8 版本；
- 两个租户各有每分钟的 token 配额（TPM）。

它对卡、调度、网络、存储的要求，在[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)里列过。Pod 能跑起来之后，还有下面 10 条：

| # | 需求 | 原生 Kubernetes 能否满足 | 哪一篇补 |
|---|---|---|---|
| 1 | 副本数按引擎指标（`vllm:num_requests_running`、`vllm:num_requests_waiting`）增减 | 否：HPA 默认只看 CPU 和内存，自定义指标要自建管线 | [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html) |
| 2 | 高峰前提前扩容（一个副本就绪要 5 分钟以上） | 否：HPA 是反应式的，需要预测或低阈值 | ^^ |
| 3 | 夜间缩到 1 甚至 0，第一个请求能接受几分钟冷启动 | 部分：缩到 1 可以；缩到 0 要 `HPAScaleToZero`（v1.37 起 beta），且只认 Object / External 指标 | ^^ |
| 4 | 等权重加载与预热完成，才开始接流量 | 是：`readinessProbe` 打引擎的 `/health` | ^^ |
| 5 | 滚动升级时，等在途的流式请求完成再停旧副本 | 部分：有 `terminationGracePeriodSeconds` 和 `preStop`，引擎还要配合排空 | ^^ |
| 6 | 按每个副本的 KV cache 使用率与队列长度选副本 | 否：Service 是轮询或随机，不知道副本的状态 | [《模型网关》](/model-gateway-replica-routing-and-canary.html) |
| 7 | 同前缀的请求去同一个副本，命中 prefix cache | 否：Service 的会话亲和只看源 IP，不看内容 | ^^ |
| 8 | 按请求体里的 `model` 字段，路由到对应模型的副本 | 否：HTTPRoute 按路径和 header 路由，不解析 body | ^^ |
| 9 | BF16 与 FP8 两个版本按 9:1 分流，也能按 header 定向 | 部分：HTTPRoute 的权重和 header 匹配可以做，后端仍要能区分版本 | ^^ |
| 10 | 租户 A 每分钟 100 万 token，租户 B 30 万；超了排队而不是拒绝 | 否：没有 token 计数，没有租户，也没有排队 | [《多租户与配额》](/multi-tenancy-and-token-quotas.html) |

Table: 一个推理服务对交付层的需求，原生 Kubernetes 能否满足

**说明**：

- **原生满足的只有第 4 条。**第 3、5、9 条是接口有、能力缺；其余 6 条连对应的概念都没有，集中在扩缩容（1、2）和路由（6–8、10）。
- **扩缩容和路由缺的是同一样东西**：引擎内部的状态。它只在引擎的 `/metrics` 里，平台要自己建一条通道把它采出来。
- **把这些需求写成一份声明**，让控制器去生成对象，是[《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html)讲的事。
- **延迟分位数和每百万 token 的成本**也是这个服务要的，由[《模型上线与运维》](/model-release-and-operations.html)系列讲。

### 微服务的经验不能照搬

模型服务的骨架和微服务一样：副本、负载均衡、限流、灰度、账单。但每一处的前提都变了：

| 微服务里的做法 | 它依赖的前提 | 换成 LLM 以后 |
|---|---|---|
| 看 CPU 利用率扩容 | CPU 是瓶颈，新实例几秒就绪 | 负载在引擎的队列和 KV cache 里，新副本要几分钟才能用 |
| 轮询或最少连接 | 每个实例都一样 | 每个副本缓存的前缀不同，选错就要重新 prefill |
| 按 QPS 限流 | 每个请求的成本差不多 | 500 token 和 30,000 token 的请求差 60 倍，输出多长要写完才知道 |
| 按比例随机灰度 | 请求之间没有关系 | 多轮会话换了版本就丢缓存 |
| 失败了换一个实例重试 | 请求很短，重试便宜 | 流式输出已经发了一半，重来要再付一次钱 |

Table: 微服务的五种做法放到 LLM 上时变了什么

### 现有材料的断层

- **各组件的官方文档**把字段讲得很清楚，但默认你已经知道为什么需要它，也很少讲几个组件怎样配合；
- **云厂商的托管服务**把这几层封装掉了，出问题时看不到内部；
- **供应商的 API 文档**各讲各的计费口径，不会告诉你和另一家怎样比较、怎样对账。

这个系列把它们放到同一个请求上讲：每个组件补的是哪一处缺口，补上之后又多出什么代价。

## 适合哪些读者？

- **部署过推理引擎、准备把它做成平台的工程师**：要决定副本形态、扩缩容阈值和网关怎么配；
- **从后端或云原生转来的工程师**：熟悉 Deployment、HPA、网关和限流，想知道哪些经验在这里不成立；
- **负责统一接入多家模型的工程师**：要写路由、切换和账本，要和供应商对账；
- **引擎开发者**：想知道外面的平台靠哪些指标和接口来调度你的引擎。

## 系列的整体主线

五篇按从里到外的顺序写：先有能增减的副本，才谈得上把请求分给它们；自己的副本用好了，才需要考虑把一部分请求发给别家。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：全系列主线：从副本、到请求、再到多家供应商
flowchart TB
    subgraph REP["管副本"]
        direction TB
        P1["<b>01 推理副本与扩缩容</b><br/>• 一个副本是几个 Pod，用什么对象表达<br/>• 8 分钟就绪由哪五段组成<br/>• 看什么指标扩容，提前多久，怎样排空"]
        P2["<b>02 Serving 平台选型</b><br/>• 写一份声明，KServe、llm-d、Dynamo 各生成什么<br/>• 哪几层由平台管，哪几层还是自己管"]
        P1 -->|"手写的对象越来越多"| P2
    end
    subgraph REQ["管请求"]
        direction TB
        P3["<b>03 模型网关</b><br/>• 按 KV cache、队列和前缀选副本<br/>• 新旧版本、LoRA 怎样分流"]
        P4["<b>04 多租户与配额</b><br/>• 谁能进：按 token 预扣和结算<br/>• 谁先走：优先级、公平、按 3 : 1 分"]
        P3 -->|"一个池不够所有人用"| P4
    end
    P5["<b>05 MaaS：管多家供应商</b><br/>• 同名模型的端点哪些能互相替换<br/>• 选哪一家，断了换谁<br/>• 用量换成同一种记法，与上游对账"]
    REP -->|"一组副本，和它们的指标"| REQ
    REQ -->|"自己没有，或装不下"| P5
    classDef own fill:#e3f2fd,stroke:#1565c0;
    classDef req fill:#e8f5e9,stroke:#2e7d32;
    classDef ext fill:#fff3e0,stroke:#ef6c00;
    class P1,P2 own;
    class P3,P4 req;
    class P5 ext;
```

**说明**：

- **管副本**：[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)把「一份权重加服务它的进程组」做成一个能部署、能扩缩、能升级的对象；[《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html)讲谁来替你生成这些对象。
- **管请求**：在副本前面放一个看得见副本内部状态的入口。[《模型网关》](/model-gateway-replica-routing-and-canary.html)决定去哪个副本、哪个版本，[《多租户与配额》](/multi-tenancy-and-token-quotas.html)决定谁能进、谁先走。它们依赖前两篇交出的两样东西：一组副本，以及每个副本的队列长度和 KV 占用。
- **管供应商**：请求离开自己的集群，看不到对方的副本，只能从响应推断，见[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html)。它要和别的公司打交道，所以多出「信不信对方报的数」这个问题。

### 一个请求走过的路

正文从里往外写，请求却是从外往里走的。排查线上问题时按下面这张图的顺序查：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：一个请求走过的路：入口之后分成自己的集群和别家的端点，最后都留下用量记录
flowchart TB
    U["<b>① 客户端</b><br/>• 模型名、API key、messages"]
    A["<b>② 认证与配额</b><br/>• 认出租户<br/>• 按 token 预扣，超了返回 429"]
    subgraph OWN["自己部署的模型"]
        direction TB
        G["<b>③ 选副本</b><br/>• 网关按模型名找到一个池<br/>• EPP 从池里挑一个 Pod"]
        R["<b>④ 引擎副本</b><br/>• prefill 与 decode<br/>• 不够时由 KEDA 加副本"]
        G --> R
    end
    subgraph OUT["别家的模型"]
        direction TB
        E["<b>⑤ 选端点</b><br/>• 先过滤，再比较花费、延迟、可用性"]
        F["<b>⑥ 供应商端点</b><br/>• 断了：换一家重发、续写或报错"]
        E --> F
    end
    L["<b>⑦ 用量记录</b><br/>• 按实际用量结算，退回多扣的<br/>• 外部调用再与上游账单核对"]
    U --> A
    A --> OWN
    A --> OUT
    OWN --> L
    OUT --> L
    classDef own fill:#e3f2fd,stroke:#1565c0;
    classDef ext fill:#fff3e0,stroke:#ef6c00;
    classDef both fill:#f5f5f5,stroke:#616161;
    class G,R own;
    class E,F ext;
    class U,A,L both;
```

| 图上编号 | 发生了什么 | 哪一篇讲 |
|---|---|---|
| ①② | API key 换成租户身份，按租户和模型检查 RPM、TPM、并发 | [《多租户与配额》](/multi-tenancy-and-token-quotas.html) |
| ③ | EPP（Endpoint Picker）按前缀缓存、队列和 KV 占用给副本打分 | [《模型网关》](/model-gateway-replica-routing-and-canary.html#三转发前先问一句inferencepool-与-ext_proc) |
| ④ | 副本由 Deployment 或 LeaderWorkerSet 表达，KEDA 读引擎指标增减它 | [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html#二一个副本是什么) |
| ⑤ | 47 个同名端点先按硬条件过滤，再算这一次的实际花费 | [《MaaS》第三、四章](/maas-multi-provider-routing-failover-and-reconciliation.html#三同名模型的差异) |
| ⑥ | 上游中途断开，按客户收到了什么决定怎么办 | [《MaaS》第五章](/maas-multi-provider-routing-failover-and-reconciliation.html#五失败后切换) |
| ⑦ | 预扣的退回，各家的用量换成同一种记法，再和上游对账 | [《多租户与配额》](/multi-tenancy-and-token-quotas.html#四预扣与结算)<br/>[《MaaS》第六、七章](/maas-multi-provider-routing-failover-and-reconciliation.html#六统一用量) |

Table: 一个请求的七步与对应的篇

三条线索贯穿五篇：

- **缓存线**：新副本的 KV cache 是空的 → 同一前缀要送回同一个副本 → 同一会话要留在同一家供应商；
- **取舍线**：预留多少余量 vs 浪费多少卡 → 隔离 vs 利用率 → 便宜 vs 质量和可用性有保证；
- **记账线**：一个副本能扛多少并发 → 一个租户能用多少 token → 上游报的 token 数对不对。

## 一个请求经过时，各处留下什么、各活多久

上面画的是路径，下面看对象。五篇里出现的主要对象按寿命从长到短排在一起：

| 对象 | 谁创建它 | 住在哪里 | 活多久 | 哪一篇讲 |
|---|---|---|---|---|
| 用量记录和账单行 | 认证层的结算；聚合层按每次尝试记 | 数据库 | 永久 | [《多租户与配额》](/multi-tenancy-and-token-quotas.html)<br/>[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) |
| `LLMInferenceService`、`InferencePool`、`HTTPRoute` | 服务所有者和 KServe 控制器 | etcd | 服务的一生 | [《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html)<br/>[《模型网关》](/model-gateway-replica-routing-and-canary.html) |
| 候选端点表和单价表 | 维护路由的人 | 聚合层的配置 | 到供应商改价格、改端点为止 | [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) |
| 节点上的镜像层和权重缓存 | 第一次拉取，或 `LocalModelCache` 预热 | 节点磁盘 | 到被清理；决定下次扩容快不快 | [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html) |
| 显存里的权重、CUDA graph、KV cache | 引擎进程 | 显存 | Pod 的一生，重启即清空 | ^^ |
| EPP 的前缀索引和排队的请求 | EPP 进程 | 进程内存，每个 EPP 副本各一份，不会自动一致 | 进程的一生 | [《模型网关》](/model-gateway-replica-routing-and-canary.html) |
| 会话粘性的绑定 | 聚合层 | 聚合层的状态 | OpenRouter 是 60 分钟没有请求就失效 | [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) |
| 租户的 TPM 令牌桶 | 认证层 | 限流器的状态 | 一个时间窗口 | [《多租户与配额》](/multi-tenancy-and-token-quotas.html) |
| 一次预扣、一次路由决定 | 认证层；EPP 或聚合层 | 进程内存、HTTP 头 | 一个请求 | ^^ |
| 响应里的 `usage` | 引擎或上游供应商 | 流的最后一个 chunk | 一个请求；中途断开通常就没有 | [《多租户与配额》](/multi-tenancy-and-token-quotas.html)<br/>[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) |
| EPP 抓到的副本指标 | EPP | 进程内存 | 50 毫秒，下一次抓取就覆盖 | [《模型网关》](/model-gateway-replica-routing-and-canary.html) |

Table: 五篇的主要对象，按寿命从长到短

**说明**：

- **请求档的东西不当场记下就没有了。**`usage` 只在流的末尾出现一次，被拒绝的请求也不会再来一遍。所以账本要在网关和聚合层写，不能事后从监控里补。
- **缩短冷启动，就是把东西从 Pod 档搬到节点档。**预拉镜像、把权重缓存到本地盘、把编译缓存挂到卷上，做的都是这一件事。
- **KV cache 只活在一个副本里。**它丢了服务照样正确，只是变慢、变贵，所以指标上看得见，告警上往往看不见。

## 章节结构与分章导读

### （01）推理副本与扩缩容

[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)从引擎进程往外包第一层。一个 vLLM 进程加一个 Service 就是最简单的推理服务，但它没有扩缩容、没有多节点副本，也不能在升级时等流式请求写完。

这一篇会讨论：

- 四种部署形态：单 Pod 单卡、单 Pod 多卡、多 Pod 一副本、PD 分离，各用什么 K8s 对象；
- LeaderWorkerSet 怎样把一组 Pod 当成一个副本，两台机器怎样组成一个引擎；
- 冷启动的 8 分钟由哪五段组成，权重到达新副本有哪四条路；
- 缩容和升级时，怎样按组排空在途请求；
- 为什么 CPU 利用率没有意义，饱和点怎样测，HPA 与 KEDA 怎样算出副本数；
- 阈值怎样从提前量倒推出来，缩到零的代价。

核心问题是：

> **一个 TP=4 的 70B 模型服务，晚高峰要从 2 副本扩到 6 副本，每个副本从调度到能接流量要 8 分钟。扩缩容指标选什么、阈值定多少、提前多久触发，才能在高峰到来前就绪而不在平时浪费 16 张卡？[^q1]**

### （02）Serving 平台选型

上一篇的对象都可以手写。模型多了、团队多了，就要有人替你生成它们。[《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html)拿同一个 70B 服务，看几套平台各要你写什么、替你生成什么。

这一篇会讨论：

- KServe 的 `InferenceService` 与 `LLMInferenceService`，控制器生成哪些对象，权重从哪里来；
- llm-d 是自己拼装的同一套组件，它和 KServe 是什么关系；
- Dynamo 自带入口、路由和扩缩容，怎样只写延迟目标就估出配置；
- Triton 与 Ray Serve 是通用的服务框架，什么时候还用得上；
- 按规模、已有的基础设施和谁来维护，该选哪一个，什么时候都不需要。

核心问题是：

> **同样把一个 70B 模型做成能扩缩、能升级的服务，KServe、llm-d、Dynamo 各要我写什么、替我生成什么？该选哪一个？[^q2]**

### （03）模型网关

[《模型网关》](/model-gateway-replica-routing-and-canary.html)讲请求进入平台后的第一站：发给哪个副本，哪个版本。

这一篇会讨论：

- 轮询为什么是错的：同样的硬件和负载，只换选副本的办法，TTFT 就能差一个数量级；
- Gateway API Inference Extension 的 `InferencePool`，以及 Envoy 怎样经 `ext_proc` 问 EPP 该发给谁；
- EPP 的过滤、打分和选择，两种前缀索引各怎样知道缓存在哪；
- Dynamo 的路由器怎样把「多排一会队」和「多算一段前缀」换成同一个单位来比；
- 同一个模型名后面的版本灰度、LoRA adapter 的路由，以及网关自身要多少容量。

核心问题有两个：

> **一个 70B 模型有 4 个副本，其中一个的 KV cache 已经用到 95%，却正好存着新请求的前缀。这个请求该发给谁？[^q3] 要在同一个模型名后面灰度一个新版本，怎样分流才不打散缓存？[^q4]**

### （04）多租户与配额

副本选得再好，池子也有满的时候。[《多租户与配额》](/multi-tenancy-and-token-quotas.html)讲满了以后谁先谁后，以及每个租户用了多少。

这一篇会讨论：

- 怎样认出租户，客户端自己写的控制头为什么要先剥掉；
- 配额为什么按 token 算，为什么还要限并发和请求数；
- token 怎样预扣和结算，流式响应中途断开时怎么算；
- 优先级、公平、按权重分，各由 EPP 的哪个插件执行，为什么「更高的优先级」不等于 3 : 1；
- 两个租户同时打满时，每一步各由谁决定。

核心问题是：

> **两个租户共用一个 70B 模型的 4 个副本，A 租户的配额是 B 的三倍。当两者同时打满时，网关应该按什么规则决定哪个请求排队、排在哪个副本上？"配额"在这里指的是 GPU 时间、token 数还是请求数？[^q5]**

### （05）MaaS：一个请求怎样在多家供应商之间路由、切换和对账

[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html)讲请求离开自己集群以后的事。前面能看到每个副本的队列和 KV cache，这里只能看到对方的响应；前面自己数 token，这里由对方来报。全篇跟着一个 6 万 token 输入的代码助手请求走。

这一篇会讨论：

- 自己运行模型的与聚合别人模型的两种 MaaS，为什么路由的单位是端点而不是供应商；
- 同名模型在量化、最大输出、支持的参数上差在哪里，哪些差别要靠测试才看得出；
- 先按硬条件过滤，再比较这一次的实际花费、延迟和可用性，会话粘性为什么重要；
- 上游中途断开时，换一家重发、接着写和报错各在什么条件下用；
- 四家的用量字段怎样换成同一种记法，中断时由谁付钱；
- 逐请求、按天、按月三级对账，怎样发现上游多报 token。

核心问题有三个：

> **一个模型名后面有 47 个端点，一个 6 万 token 输入的流式请求该发给谁？[^q6] 输出到第 700 个 token 时上游断了，能不能换一家接着写，这 700 个 token 由谁付钱？[^q7] 月底各家的账单来了，怎样知道没有多收？[^q8]**

### （06）系列总结与通关自测

[《系列总结与通关自测》](/model-serving-platform-series-recap-and-self-test.html)不讲新内容：把五篇压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套通关自测，答案各自折叠。各篇末尾的自测检验一篇读懂了没有，这一篇检验五篇能不能连起来用。

## 贯穿全系列的实践线

实践各产出一组能运行的文件。选型篇只给每个平台的完整声明，不要求都装一遍：

| 篇 | 做什么 | 看什么结果 | 需要什么环境 |
|---|---|---|---|
| [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html#八写成配置再压测) | `serve/`：部署多副本 vLLM，接 KEDA，再用 `scale-bench.py` 爬升并发 | 从决定扩容到副本就绪要几分钟，这期间有没有排队 | 有 GPU 节点的 K8s 集群 |
| [《模型网关》](/model-gateway-replica-routing-and-canary.html#八部署并验证) | `gateway/`：在上面的服务前部署推理网关和 EPP，用 `ttft-compare.py` 比较两条入口 | 轮询与按缓存选副本的 TTFT 分布 | 同上 |
| [《多租户与配额》](/multi-tenancy-and-token-quotas.html#2-验证配额优先级与公平) | 给两个租户配不同的 TPM 和权重，同时压满 | 谁先收到 429；排队时两家各分到多少 | 同上 |
| [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html#八实践) | 选端点、统一用量和对账三个脚本；用 LiteLLM 跑六种失败场景 | 六种场景下客户收到什么，账本多了哪几行 | 一台能运行 Python 的电脑，不需要 GPU 和密钥 |

Table: 各篇的实践、产出与环境

与它平行的是源码与文档阅读线：

| 篇 | 源码与文档 |
|---|---|
| [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html) | lws `api/leaderworkerset/v1`<br/>keda `apis/keda/v1alpha1/scaledobject_types.go` |
| [《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html) | kserve `pkg/apis/serving/v1alpha2/llm_inference_service_types.go`、`pkg/controller/v1alpha2/llmisvc/`<br/>llm-d `docs/architecture/`<br/>dynamo `deploy/operator/api/v1beta1/` |
| [《模型网关》](/model-gateway-replica-routing-and-canary.html) | gateway-api-inference-extension `api/v1`（`InferencePool`）、`docs/proposals/004-endpoint-picker-protocol`<br/>llm-d-router `pkg/epp`（EPP 的请求控制与调度）<br/>dynamo `lib/router/scheduler/src/selector/reference.rs` |
| [《多租户与配额》](/multi-tenancy-and-token-quotas.html) | llm-d-router `pkg/epp`（flow control 与公平插件） |
| [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) | LiteLLM 的 `Router`<br/>OpenRouter 的路由、流式错误与计费文档<br/>Kimi Vendor Verifier 的测试用例与成绩表 |

Table: 与实践线平行的源码与文档阅读线

## 前置要求与说明

### 前置要求

- 部署过 vLLM 这类引擎，调用过它的 OpenAI 兼容接口；
- 知道 prefill、decode、KV cache 和前缀缓存是什么。不熟悉的话先读[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)和[《KV Cache》](/kv-cache-memory-core.html)；
- 知道 Pod、Deployment、Service、CRD 和 HPA，见[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)和[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)。只读《MaaS》不需要这一条；
- 知道 Prometheus 的指标、label 和 PromQL。

不要求写过 Operator，也不要求用过 KServe、llm-d、Dynamo、LiteLLM 中的任何一个。

### 组件与版本基线

正文的字段、指标名和配置项按以下版本核对：

- **Serving 平台与网关**：Kubernetes **v1.38.0**、LeaderWorkerSet **v1.1.0**、KServe **v0.21.0**、llm-d **v1.1.0**、llm-d-router **v1.1.0**、Gateway API Inference Extension **v1.6.2**、KEDA **v2.21.2**、Triton Inference Server **v2.76.0**、KubeRay **v1.8.0**、Dynamo **v1.8.0**、AIBrix **v0.8.0**；
- **引擎**：vLLM **v0.35.0**。正文只用它对外的接口：启动参数、指标、OpenAI 兼容 API；
- **多供应商**：LiteLLM **v1.115.1**、Kimi Vendor Verifier 提交 `2839935`。各家的价格和规则按北京时间 2026-12-29 的官方文档和接口。

前两类里的主要组件，补的是上面需求表里的哪几条：

| 层 | 组件 | 补的空缺 | 对应的需求 |
|---|---|---|---|
| Serving | LeaderWorkerSet | 原生对象里没有「多 Pod 一个副本」 | 跨节点的副本；prefill 与 decode 分成两组 |
| ^^ | KServe | 没有「一个推理服务」这种对象 | 4、5；用 `InferenceService` 或 `LLMInferenceService` 声明 |
| ^^ | llm-d | 没有整套的 LLM Serving 栈 | PD 分离与按 KV cache 路由的整体方案 |
| ^^ | Dynamo | 同上，从入口一直管到扩缩容 | 1、2、6、7 |
| ^^ | KEDA | HPA 拿不到引擎指标 | 1–3 |
| 网关 | Gateway API Inference Extension | Service 假设后端可以互换；`InferencePool` 代替它，表示一组跑同一模型的 Pod | 6 |
| ^^ | llm-d-router | 没有谁按副本状态选后端；EPP 做这件事，`InferenceObjective` 表达请求的优先级 | 6–8、10 |

Table: 交付层的组件，各补哪一处空缺

这些组件大多是在原生对象上扩展，不是绕开它们：LeaderWorkerSet 生成 StatefulSet，`InferencePool` 挂在 `HTTPRoute` 下面，`kubectl describe` 和事件照样能用。

这一层的组件和价格变得很快，尤其是 Inference Extension、llm-d、Dynamo 和各家的报价。正文先讲机制和取舍，再讲当前的写法；写法变了，机制部分仍然成立。

### 关于托管服务

云厂商的托管推理服务替你做了前四篇的大部分工作，代价是看不到副本内部，扩缩容和路由也只能用它给的几个选项。从使用者的角度看，它就是《MaaS》里的一个上游端点，可以用同样的办法比较、切换和对账。

## 最终目标

读完之后，面对模型服务的一个异常，读者应该能说出去哪里查：

| 看到的症状 | 去哪一篇 | 在那一篇里查什么 |
|---|---|---|
| 服务扩容慢，扩了还是超时 | [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html) | 扩缩容指标、冷启动的五段、提前量 |
| 缩容或升级时，流式请求断在一半 | ^^ | 按组排空的顺序和三个时间 |
| 要装一套平台，不知道装哪个 | [《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html) | 各组件覆盖哪几层，什么时候都不需要 |
| 一个副本在排队，另一个空着 | [《模型网关》](/model-gateway-replica-routing-and-canary.html) | EPP 的过滤条件和打分权重 |
| 灰度以后 TTFT 变差 | ^^ | 分流有没有把会话送到没有缓存的地方 |
| 一个租户的批任务拖慢了另一个租户 | [《多租户与配额》](/multi-tenancy-and-token-quotas.html) | 三个维度的配额、优先级，要不要拆成两个池 |
| 换了更便宜的供应商，账单反而涨了 | [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) | 缓存命中、会话粘性 |
| 客户看到同一段话出现两遍 | ^^ | 备用端点是不是忽略了预填 |
| 上游的账单和自己的账本对不上 | ^^ | 时区、失败的尝试、缓存拆分、多报 |

Table: 从症状到篇目的查法

最终目标是三种能力：

1. **设计能力**：面对一个模型和一条流量曲线，能选出副本形态、扩缩容策略、网关和配额方案，并说清每个选择的代价；
2. **排障能力**：面对变慢、排队、断流，能从指标和响应判断是副本、路由、配额还是上游的问题；
3. **算账能力**：能算出一次请求在不同副本数、不同供应商下的花费，并能证明这笔账是对的。

模型能稳定地对外服务之后，接下来要解决的是新版本怎样安全地换上去、线上的利用率和成本怎样持续改进，由《模型上线与运维》系列讲。

[^q0]: 在引擎外面包三层。**副本**：把一份权重加服务它的进程组做成一个对象，单 Pod 用 Deployment，跨机器用 LeaderWorkerSet；按引擎的在途请求数和 KV 占用扩缩容，不看 CPU，可预测的高峰用定时触发提前扩。**请求**：入口认出租户，按 token 预扣配额，再由 EPP 按前缀缓存、队列和 KV 占用选副本，结束后按 `usage` 结算。**供应商**：自己没有的模型或装不下的流量发给别家，先过滤再比较这一次的实际花费，断开时按客户收到了什么决定重发、续写还是报错，每次尝试记一条账，再与上游核对。
[^q1]: **指标**：可预测的晚高峰用定时触发做主，`vllm:num_requests_running` 做辅（它在排队之前就上升），`vllm:num_requests_waiting` 只做兜底（出现排队时已经晚了）。**阈值**：有定时触发时 running 取单副本饱和并发的九成左右（例中 64 的九成，取 56），waiting 取 4；只靠指标反应时，平时要留 3 个副本，running 压到每副本 41，代价是高峰过配到 8 个副本。**提前多久**：信号链路约 1 分钟，加副本就绪 8 分钟，再加余量，约 12 分钟。**不浪费**：缩容用 15 分钟稳定窗口、每 5 分钟减 1 个，低峰保留 2 个副本；组合方案每天多占约 13 卡时，纯反应式约 112，常驻 6 副本约 329。详见[《推理副本与扩缩容》第七章](/inference-replicas-and-autoscaling.html#七核心问题的数值推演)。
[^q2]: **KServe** 写一个 `LLMInferenceService`，控制器生成 Deployment 或 LeaderWorkerSet、`InferencePool`、EPP、`HTTPRoute` 和 `ScaledObject`，适合给很多团队自助使用，也能服务传统模型。**llm-d** 写 Helm values 和 Kustomize overlay，得到同一套组件，但每一样都看得见、能单独换。**Dynamo** 自带入口、路由和 Planner，可以只写延迟目标，适合一套管到底。两三个单机副本都不需要，Deployment 加 KEDA 就够。三套都不替你解决冷启动、排空时间和扩缩容阈值。详见[《Serving 平台选型》第六章](/choosing-a-serving-platform-kserve-llm-d-dynamo.html#六怎么选)。
[^q3]: 发给空闲的副本。KV 用到 95% 的副本会让新请求等到有 block 释放，EPP 先把它过滤掉，剩下的按前缀命中、队列、KV、LoRA 加权打分。热副本没有满的时候则相反，命中省下的 prefill 值得多排一会队。详见[《模型网关》第四章](/model-gateway-replica-routing-and-canary.html#四epp-怎样挑副本)。
[^q4]: 让同一个会话固定在一个版本上：认证层按会话 ID 哈希，落在灰度比例内的注入一个头，`HTTPRoute` 按这个头定向。按权重随机分流会让会话在两个池之间来回，每次都要全量 prefill。详见[《模型网关》第六章](/model-gateway-replica-routing-and-canary.html#六版本灰度与-lora-路由)。
[^q5]: **能不能进**由认证层按每租户每模型的 TPM、RPM 令牌桶和并发上限决定，A 的桶是 B 的三倍，同时打满时 B 先收到 429。**先服务谁**由 EPP 的 flow control 决定：优先级之间严格优先；同一优先级内由公平策略决定，默认不分租户，要按 3 : 1 分工作量就换成按权重公平的插件（Alpha，只在排队时、单个 EPP 副本内生效）。**排在哪个副本**与租户无关：按前缀缓存命中、排队长度、KV 占用打分，4 个副本对两个租户是一个池。「配额」对租户是 token 数，加上并发数与 RPM：请求数的量纲不对，GPU 时间在请求到达时还不知道，只用于内部成本核算。详见[《多租户与配额》](/multi-tenancy-and-token-quotas.html#七回答核心问题两个租户同时打满)。
[^q6]: 先过滤，再比较这一次的实际花费。47 个端点里，最大输出够用、供应商有公开校验成绩、不是尽力而为档位的有 13 个。上一轮在模型的官方端点，6 万个输入 token 里有 5 万个能命中缓存，这一轮花 0.042 美元；换到标价相同的另一家要 0.132 美元，所以留在官方。详见[《MaaS》第四章](/maas-multi-provider-routing-failover-and-reconciliation.html#四选一个端点)。
[^q7]: 例子的请求不能接着写，因为断开时输出的都是思考内容，只能从头重来。只有不带思考、不限定格式的纯文本，并且备用端点真的支持预填，才能续写。钱由谁付看是谁中断的：上游出错，OpenRouter 不向客户收 token 费；客户主动断开，要付 0.127 美元，比写完还贵，因为拿不到缓存折扣；自己直接接供应商时，按上游会收来记账，最多 0.037 美元。详见[《MaaS》第五章](/maas-multi-provider-routing-failover-and-reconciliation.html#五失败后切换)和[第六章](/maas-multi-provider-routing-failover-and-reconciliation.html#六统一用量)。
[^q8]: 每次尝试记一条账，把各家的用量换成未命中、缓存读、缓存写、输出四项，再逐请求核 token 数、按天核金额、按月核账单。两边一致只说明上游前后说法相同；要发现多报，得把同一组固定请求发给官方和各家，比较输入 token 总数。详见[《MaaS》第七章](/maas-multi-provider-routing-failover-and-reconciliation.html#七与上游对账)。
