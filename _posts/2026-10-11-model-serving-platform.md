---
layout: post
title: 模型服务：从引擎副本到按量计费的 API（总纲）
subtitle: "Model Serving: from Engine Replicas to a Metered API"
tags: [Kubernetes, LLM, Gateway, MaaS, AI, AI-Infra]
catalog: true
---

## 内容简介

《模型服务》是一组系列文章，面向已经能用 vLLM 这类引擎跑起一个模型、准备把它交给别人使用的工程师。引擎解决的是一个进程怎样把 token 算得快；这个系列讲引擎外面的事：副本怎样增减，请求发给谁，用量怎样记，什么时候要借用别家的模型。

它回答的问题是：

> **一个模型已经能在一台机器上响应请求，怎样把它变成很多团队和客户都能用、按用量收费的 API？[^q0]**

系列共三篇正文加一篇总结，每一篇在引擎外面多包一层：

| 篇 | 管的单位 | 回答什么 | 内容 |
|---|---|---|---|
| [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html) | 副本 | 一个副本是什么，要几个，提前多久加 | 部署形态、LeaderWorkerSet、KServe、Triton、Ray Serve、llm-d、Dynamo、扩缩容 |
| [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) | 请求 | 发给哪个副本，谁先谁后，谁超了额度 | 推理网关、按 KV cache 选副本、租户配额、token 记账、灰度与 LoRA |
| [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) | 供应商端点 | 发给哪一家，断了怎么办，账对不对 | 端点选择、失败切换与续写、统一用量、与上游对账 |

Table: 系列的三篇正文：每一篇管一种单位

> [!TIP] 第一遍怎么读
> - **自己部署模型**：按 01、02 的顺序读。01 的第二、七、八章和 02 的第二、三、四章是主干；Triton 与 Ray Serve、多集群这几章可以先跳过。
> - **只调用别家的模型**：直接读 03。它需要的前置知识只有「前缀缓存」和「按 token 计费」，前者见[《KV Cache》](/kv-cache-memory-core.html)，后者见 02 的第六章。
> - **两种都有**：三篇按顺序读，最后用[《系列总结与通关自测》](/model-serving-platform-series-recap-and-self-test.html)检查。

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

三篇按从里到外的顺序写：先有能增减的副本，才谈得上把请求分给它们；自己的副本用好了，才需要考虑把一部分请求发给别家。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：全系列主线：从副本、到请求、再到多家供应商
flowchart TB
    P1["<b>01 Serving 平台：管副本</b><br/>• 一个副本是几个 Pod，用什么对象表达<br/>• KServe、llm-d、Dynamo 替你生成什么，怎么选<br/>• 看什么指标扩容，提前多久"]
    P2["<b>02 模型网关与多租户：管请求</b><br/>• 按 KV cache 和队列选副本<br/>• 每个租户能用多少，谁先被服务<br/>• 按 token 预扣和结算，版本灰度"]
    P3["<b>03 MaaS：管多家供应商</b><br/>• 同名模型的端点哪些能互相替换<br/>• 选哪一家，断了换谁<br/>• 用量换成同一种记法，与上游对账"]
    P1 -->|"一组副本，和它们的指标"| P2
    P2 -->|"自己没有，或装不下"| P3
    classDef own fill:#e3f2fd,stroke:#1565c0;
    classDef ext fill:#fff3e0,stroke:#ef6c00;
    class P1,P2 own;
    class P3 ext;
```

**说明**：

- **01 管副本**：把「一份权重加服务它的进程组」做成一个能部署、能扩缩、能升级的对象，见[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)。
- **02 管请求**：在副本前面放一个看得见副本内部状态的入口，见[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)。它依赖 01 交出的两样东西：一组副本，以及每个副本的队列长度和 KV 占用。没有这些指标，网关就没有依据选副本。
- **03 管多家供应商**：请求离开自己的集群，看不到对方的副本，只能从响应推断，见[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html)。
- 蓝色两篇在自己的集群里，橙色一篇要和别的公司打交道，所以它多出「信不信对方报的数」这个问题。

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
| ①② | API key 换成租户身份，按租户和模型检查 RPM、TPM、并发 | [《模型网关与多租户》第五、六章](/model-gateway-multi-tenancy-and-quota.html#五协议与租户openai-协议模型名与身份) |
| ③ | EPP（Endpoint Picker）按前缀缓存、队列和 KV 占用给副本打分 | [《模型网关与多租户》第三、四章](/model-gateway-multi-tenancy-and-quota.html#三gateway-api-inference-extensioninferencepool-与-ext_proc-数据路径) |
| ④ | 副本由 Deployment 或 LeaderWorkerSet 表达，KEDA 读引擎指标增减它 | [《Serving 平台》第二、三、八章](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html#二推理服务的四种部署形态) |
| ⑤ | 47 个同名端点先按硬条件过滤，再算这一次的实际花费 | [《MaaS》第三、四章](/maas-multi-provider-routing-failover-and-reconciliation.html#三同名模型的差异) |
| ⑥ | 上游中途断开，按客户收到了什么决定怎么办 | [《MaaS》第五章](/maas-multi-provider-routing-failover-and-reconciliation.html#五失败后切换) |
| ⑦ | 预扣的退回，各家的用量换成同一种记法，再和上游对账 | [《模型网关与多租户》第六章](/model-gateway-multi-tenancy-and-quota.html#六token-记账预扣结算与流式)<br/>[《MaaS》第六、七章](/maas-multi-provider-routing-failover-and-reconciliation.html#六统一用量) |

Table: 一个请求的七步与对应的篇

三条线索贯穿三篇：

- **缓存线**：新副本的 KV cache 是空的 → 同一前缀要送回同一个副本 → 同一会话要留在同一家供应商；
- **取舍线**：预留多少余量 vs 浪费多少卡 → 隔离 vs 利用率 → 便宜 vs 质量和可用性有保证；
- **记账线**：一个副本能扛多少并发 → 一个租户能用多少 token → 上游报的 token 数对不对。

## 一个请求经过时，各处留下什么、各活多久

上面画的是路径，下面看对象。三篇里出现的主要对象按寿命从长到短排在一起：

| 对象 | 谁创建它 | 住在哪里 | 活多久 | 哪一篇讲 |
|---|---|---|---|---|
| 用量记录和账单行 | 认证层的结算；聚合层按每次尝试记 | 数据库 | 永久 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)<br/>[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) |
| `LLMInferenceService`、`InferencePool`、`HTTPRoute` | 服务所有者和 KServe 控制器 | etcd | 服务的一生 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)<br/>[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 候选端点表和单价表 | 维护路由的人 | 聚合层的配置 | 到供应商改价格、改端点为止 | [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) |
| 节点上的镜像层和权重缓存 | 第一次拉取，或 `LocalModelCache` 预热 | 节点磁盘 | 到被清理；决定下次扩容快不快 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html) |
| 显存里的权重、CUDA graph、KV cache | 引擎进程 | 显存 | Pod 的一生，重启即清空 | ^^ |
| EPP 的前缀索引和排队的请求 | EPP 进程 | 进程内存，每个 EPP 副本各一份，不会自动一致 | 进程的一生 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 会话粘性的绑定 | 聚合层 | 聚合层的状态 | OpenRouter 是 60 分钟没有请求就失效 | [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) |
| 租户的 TPM 令牌桶 | 认证层 | 限流器的状态 | 一个时间窗口 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 一次预扣、一次路由决定 | 认证层；EPP 或聚合层 | 进程内存、HTTP 头 | 一个请求 | ^^ |
| 响应里的 `usage` | 引擎或上游供应商 | 流的最后一个 chunk | 一个请求；中途断开通常就没有 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)<br/>[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) |
| EPP 抓到的副本指标 | EPP | 进程内存 | 50 毫秒，下一次抓取就覆盖 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |

Table: 三篇的主要对象，按寿命从长到短

**说明**：

- **请求档的东西不当场记下就没有了。**`usage` 只在流的末尾出现一次，被拒绝的请求也不会再来一遍。所以账本要在网关和聚合层写，不能事后从监控里补。
- **缩短冷启动，就是把东西从 Pod 档搬到节点档。**预拉镜像、把权重缓存到本地盘、把编译缓存挂到卷上，做的都是这一件事。
- **KV cache 只活在一个副本里。**它丢了服务照样正确，只是变慢、变贵，所以指标上看得见，告警上往往看不见。

## 章节结构与分章导读

### （01）Serving 平台：从 InferenceService 到 llm-d 与 Dynamo

[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)从引擎进程往外包第一层。一个 vLLM 进程加一个 Service 就是最简单的推理服务，但它没有扩缩容、没有多节点副本，也不能在升级时等流式请求写完。

这一篇会讨论：

- 四种部署形态：单 Pod 单卡、单 Pod 多卡、多 Pod 一副本、PD 分离，各用什么 K8s 对象；
- LeaderWorkerSet 怎样把一组 Pod 当成一个副本，缩容和升级时怎样按组排空在途请求；
- KServe 的 `InferenceService` 与 `LLMInferenceService`，控制器替你生成了什么，权重从哪里加载；
- Triton、Ray Serve 是另两种组织方式，llm-d 与 KServe 是什么关系；
- Dynamo 自带入口、路由和扩缩容，它和 llm-d、KServe 该选哪个；
- 为什么 CPU 利用率没有意义，HPA 与 KEDA 怎样读引擎指标，缩到零的代价；
- 扩容的 8 分钟由哪五段组成，阈值怎样从提前量倒推出来。

核心问题是：

> **一个 TP=4 的 70B 模型服务，晚高峰要从 2 副本扩到 6 副本，每个副本从调度到能接流量要 8 分钟。扩缩容指标选什么、阈值定多少、提前多久触发，才能在高峰到来前就绪而不在平时浪费 16 张卡？[^q1]**

### （02）模型网关与多租户：路由、配额与灰度

[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)讲请求进入平台后的第一站。它和普通 API 网关做的事一样：路由、鉴权、限流、灰度，但每一件都要按 LLM 请求的特点重做。

这一篇会讨论：

- 轮询为什么是错的：同样的硬件和负载，只换选副本的办法，TTFT 就能差一个数量级；
- Gateway API Inference Extension 的 `InferencePool`，以及 Envoy 怎样经 `ext_proc` 问 EPP 该发给谁；
- EPP 的过滤、打分和选择，两种前缀索引各怎样知道缓存在哪；
- 怎样认出租户，优先级和公平由谁执行，配额为什么要限三个维度；
- token 怎样预扣和结算，流式响应中途断开时怎么算；
- 同一个模型名后面的版本灰度，LoRA adapter 的路由，以及网关自身要多少容量。

核心问题是：

> **两个租户共用一个 70B 模型的 4 个副本，A 租户的配额是 B 的三倍。当两者同时打满时，网关应该按什么规则决定哪个请求排队、排在哪个副本上？"配额"在这里指的是 GPU 时间、token 数还是请求数？[^q2]**

### （03）MaaS：一个请求怎样在多家供应商之间路由、切换和对账

[《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html)讲请求离开自己集群以后的事。前两篇能看到每个副本的队列和 KV cache，这里只能看到对方的响应；前两篇自己数 token，这里由对方来报。全篇跟着一个 6 万 token 输入的代码助手请求走。

这一篇会讨论：

- 自己运行模型的与聚合别人模型的两种 MaaS，为什么路由的单位是端点而不是供应商；
- 同名模型在量化、最大输出、支持的参数上差在哪里，哪些差别要靠测试才看得出；
- 先按硬条件过滤，再比较这一次的实际花费、延迟和可用性，会话粘性为什么重要；
- 上游中途断开时，换一家重发、接着写和报错各在什么条件下用；
- 四家的用量字段怎样换成同一种记法，中断时由谁付钱；
- 逐请求、按天、按月三级对账，怎样发现上游多报 token。

核心问题有三个：

> **一个模型名后面有 47 个端点，一个 6 万 token 输入的流式请求该发给谁？[^q3] 输出到第 700 个 token 时上游断了，能不能换一家接着写，这 700 个 token 由谁付钱？[^q4] 月底各家的账单来了，怎样知道没有多收？[^q5]**

### （04）系列总结与通关自测

[《系列总结与通关自测》](/model-serving-platform-series-recap-and-self-test.html)不讲新内容：把三篇压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿三篇的几条线与常见误区，然后给一套通关自测，答案各自折叠。各篇末尾的自测检验一篇读懂了没有，这一篇检验三篇能不能连起来用。

## 贯穿全系列的实践线

三篇的实践各产出一组能运行的文件：

| 篇 | 做什么 | 看什么结果 | 需要什么环境 |
|---|---|---|---|
| [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html#十一实践mini-platformserve) | `mini-platform/serve/`：用 LeaderWorkerSet 或 `LLMInferenceService` 部署多副本 vLLM，接 KEDA，再用 `scale-bench.py` 爬升并发 | 从决定扩容到副本就绪要几分钟，这期间有没有排队 | 有 GPU 节点的 K8s 集群 |
| [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html#十一实践mini-platformgateway) | `mini-platform/gateway/`：在上面的服务前部署推理网关和 EPP，给两个租户配不同的 TPM | 轮询与按缓存选副本的 TTFT 分布；谁先收到 429 | 同上 |
| [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html#八实践) | 选端点、统一用量和对账三个脚本；用 LiteLLM 跑六种失败场景 | 六种场景下客户收到什么，账本多了哪几行 | 一台能运行 Python 的电脑，不需要 GPU 和密钥 |

Table: 三篇的实践、产出与环境

与它平行的是源码与文档阅读线：

| 篇 | 源码与文档 |
|---|---|
| [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html) | kserve `pkg/apis/serving/v1alpha2/llm_inference_service_types.go`、`pkg/controller/v1alpha2/llmisvc/`<br/>lws `api/leaderworkerset/v1`<br/>keda `apis/keda/v1alpha1/scaledobject_types.go`<br/>llm-d `docs/architecture/`<br/>dynamo `deploy/operator/api/v1beta1/`、`lib/router/scheduler/src/selector/reference.rs` |
| [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) | gateway-api-inference-extension `api/v1`（`InferencePool`）、`docs/proposals/004-endpoint-picker-protocol`<br/>llm-d-router `pkg/epp`（EPP 的请求控制、调度与 flow control） |
| [《MaaS》](/maas-multi-provider-routing-failover-and-reconciliation.html) | LiteLLM 的 `Router`<br/>OpenRouter 的路由、流式错误与计费文档<br/>Kimi Vendor Verifier 的测试用例与成绩表 |

Table: 与实践线平行的源码与文档阅读线

## 前置要求与说明

### 前置要求

- 部署过 vLLM 这类引擎，调用过它的 OpenAI 兼容接口；
- 知道 prefill、decode、KV cache 和前缀缓存是什么。不熟悉的话先读[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)和[《KV Cache》](/kv-cache-memory-core.html)；
- 知道 Pod、Deployment、Service、CRD 和 HPA，见[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)和[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)。只读 03 不需要这一条；
- 知道 Prometheus 的指标、label 和 PromQL。

不要求写过 Operator，也不要求用过 KServe、llm-d、Dynamo、LiteLLM 中的任何一个。

### 组件与版本基线

正文的字段、指标名和配置项按以下版本核对：

- **Serving 平台与网关**：Kubernetes **v1.38.0**、LeaderWorkerSet **v1.1.0**、KServe **v0.21.0**、llm-d **v1.1.0**、llm-d-router **v1.1.0**、Gateway API Inference Extension **v1.6.2**、KEDA **v2.21.2**、Triton Inference Server **v2.76.0**、KubeRay **v1.8.0**、Dynamo **v1.8.0**；
- **引擎**：vLLM **v0.35.0**。正文只用它对外的接口：启动参数、指标、OpenAI 兼容 API；
- **多供应商**：LiteLLM **v1.115.1**、Kimi Vendor Verifier 提交 `2839935`。各家的价格和规则按北京时间 2026-12-29 的官方文档和接口。

这一层的组件和价格变得很快，尤其是 Inference Extension、llm-d、Dynamo 和各家的报价。正文先讲机制和取舍，再讲当前的写法；写法变了，机制部分仍然成立。

### 关于托管服务

云厂商的托管推理服务替你做了 01 和 02 的大部分工作，代价是看不到副本内部，扩缩容和路由也只能用它给的几个选项。从使用者的角度看，它就是 03 里的一个上游端点，可以用同样的办法比较、切换和对账。

## 最终目标

读完之后，面对模型服务的一个异常，读者应该能说出去哪里查：

| 看到的症状 | 去哪一篇 | 在那一篇里查什么 |
|---|---|---|
| 服务扩容慢，扩了还是超时 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html) | 扩缩容指标、冷启动的五段、提前量 |
| 缩容或升级时，流式请求断在一半 | ^^ | 按组排空的顺序和三个时间 |
| 一个副本在排队，另一个空着 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) | EPP 的过滤条件和打分权重 |
| 一个租户的批任务拖慢了另一个租户 | ^^ | 三个维度的配额、优先级，要不要拆成两个池 |
| 灰度以后 TTFT 变差 | ^^ | 分流有没有把会话送到没有缓存的地方 |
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
[^q1]: **指标**：可预测的晚高峰用定时触发做主，`vllm:num_requests_running` 做辅（它在排队之前就上升），`vllm:num_requests_waiting` 只做兜底（出现排队时已经晚了）。**阈值**：有定时触发时 running 取单副本饱和并发的九成左右（例中 64 的九成，取 56），waiting 取 4；只靠指标反应时，平时要留 3 个副本，running 压到每副本 41，代价是高峰过配到 8 个副本。**提前多久**：信号链路约 1 分钟，加副本就绪 8 分钟，再加余量，约 12 分钟。**不浪费**：缩容用 15 分钟稳定窗口、每 5 分钟减 1 个，低峰保留 2 个副本；组合方案每天多占约 13 卡时，纯反应式约 112，常驻 6 副本约 329。详见[《Serving 平台》第九章](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html#九核心问题的数值推演)。
[^q2]: **能不能进**由认证层按每租户每模型的 TPM、RPM 令牌桶和并发上限决定，A 的桶是 B 的三倍，同时打满时 B 先收到 429。**先服务谁**由 EPP 的 flow control 决定：优先级之间严格优先；同一优先级内在租户之间轮转，或用按权重公平的插件按 3 : 1 分工作量（Alpha，只在排队时、单个 EPP 副本内生效）。**排在哪个副本**与租户无关：按前缀缓存命中、排队长度、KV 占用打分，4 个副本对两个租户是一个池。「配额」对租户是 token 数，加上并发数与 RPM：请求数的量纲不对，GPU 时间在请求到达时还不知道，只用于内部成本核算。详见[《模型网关与多租户》第九章](/model-gateway-multi-tenancy-and-quota.html#九回答核心问题两个租户同时打满)。
[^q3]: 先过滤，再比较这一次的实际花费。47 个端点里，最大输出够用、供应商有公开校验成绩、不是尽力而为档位的有 13 个。上一轮在模型的官方端点，6 万个输入 token 里有 5 万个能命中缓存，这一轮花 0.042 美元；换到标价相同的另一家要 0.132 美元，所以留在官方。详见[《MaaS》第四章](/maas-multi-provider-routing-failover-and-reconciliation.html#四选一个端点)。
[^q4]: 例子的请求不能接着写，因为断开时输出的都是思考内容，只能从头重来。只有不带思考、不限定格式的纯文本，并且备用端点真的支持预填，才能续写。钱由谁付看是谁中断的：上游出错，OpenRouter 不向客户收 token 费；客户主动断开，要付 0.127 美元，比写完还贵，因为拿不到缓存折扣；自己直接接供应商时，按上游会收来记账，最多 0.037 美元。详见[《MaaS》第五章](/maas-multi-provider-routing-failover-and-reconciliation.html#五失败后切换)和[第六章](/maas-multi-provider-routing-failover-and-reconciliation.html#六统一用量)。
[^q5]: 每次尝试记一条账，把各家的用量换成未命中、缓存读、缓存写、输出四项，再逐请求核 token 数、按天核金额、按月核账单。两边一致只说明上游前后说法相同；要发现多报，得把同一组固定请求发给官方和各家，比较输入 token 总数。详见[《MaaS》第七章](/maas-multi-provider-routing-failover-and-reconciliation.html#七与上游对账)。
