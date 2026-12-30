---
layout: post
series: model-serving-platform
title: "模型服务（03）：模型网关——请求发给哪个副本，新旧版本怎样分流"
subtitle: "The Model Gateway: Picking a Replica, Canary Releases and LoRA Routing"
tags: [Kubernetes, GPU, Gateway API, llm-d, Dynamo, LoRA, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-13
---

> **更新 @2026-12-31**：本文基于 Gateway API Inference Extension v1.6.2、llm-d-router v1.1.0、llm-d v1.1.0、Dynamo v1.8.0 和 vLLM v0.35.0，它们比文章日期新。

[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)里，一个 70B 模型的副本由 KEDA 按负载扩缩，平时 2 个、高峰 6 个；本篇取 4 个副本在线的时刻。把它们暴露出去最省事的做法是一个 `Service` 加一个 Ingress：`kube-proxy` 在 4 个 Pod 之间轮询，客户端拿到一个 URL，`POST /v1/chat/completions`，完事。这套东西跑起来没有任何报错，但第一周的监控会出现一组反直觉的图形：

- 4 个副本的 `vllm:kv_cache_usage_perc` 长期不齐——一个在 95% 上下抖、两个在 60%、一个 30%；
- TTFT 的均值在 400 ms 上下，p99 却到了 6 s；
- `nvidia-smi` 看总算力只用了一半。

请求没有多到需要扩容，但排队真实地发生了，发生在那个 95% 的副本上，因为轮询不看它满不满。

第三周要上 FP8 版本做 A/B。同一个模型名后面要挂两组副本、按 10% 分流、出问题秒级回滚。传统微服务用 `HTTPRoute` 的权重就能做，但两组副本各有各的 prefix cache：同一个会话这一轮去新版本、下一轮回旧版本，每换一次就是一次全量 prefill。

这两件事都发生在引擎之外：**请求进入平台后，先到哪个版本，再到哪个副本**。本篇要回答的核心问题：

> **一个 70B 模型有 4 个副本，其中一个的 KV cache 已经用到 95%，却正好存着新请求的前缀。这个请求该发给谁？[^q0] 要在同一个模型名后面灰度一个新版本，怎样分流才不打散缓存？[^q1]**

版本锚点：Gateway API Inference Extension（下称 GIE）v1.6.2；llm-d-router v1.1.0；llm-d v1.1.0 的 guides；Dynamo v1.8.0；vLLM v0.35.0 只用它的 OpenAI 协议字段、启动参数与指标名；KServe v0.21.0 只做对照。**池的定义看 GIE，选副本的逻辑看 llm-d-router**：GIE 的仓库里没有选副本的实现，只有一个做轮询的参考实现。

两个团队共用这些副本时谁先谁后、各能用多少，是另一个问题，见[《多租户与配额》](/multi-tenancy-and-token-quotas.html)。

## 一、总览

先看清轮询错在哪，才知道选副本需要哪些信息。拿到这些信息要两样东西：一条让网关在转发前先问一句的路径，和一个回答「发给谁」的组件。选副本讲完，再讲同一个模型名后面有两个版本时怎样分流。最后是网关自己：它变成了有状态的服务，也要算容量和高可用。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：怎样选副本 → 怎样分版本 → 网关自己怎样部署
flowchart TB
    subgraph GR["选副本：看得见副本内部的状态（第二至五章）"]
        direction TB
        C2["<b>为什么轮询是错的（第二章）</b><br/>• 同一个对话在 4 个副本上各存一份缓存<br/>• 选副本要两样信息：负载、缓存了什么<br/>• 引擎给出了哪些指标"]
        C3["<b>转发前先问一句（第三章）</b><br/>• InferencePool：一组可以互换的 Pod<br/>• ext_proc：Envoy 问 EPP，EPP 只回答地址<br/>• 模型名在请求体里，怎样变成路由键"]
        C4["<b>EPP 怎样挑（第四章）</b><br/>• 过滤、打分、取最高<br/>• 前缀在哪：靠记账猜，还是听引擎的事件<br/>• PD 分离时一次选两个 Pod"]
        C5["<b>Dynamo 的路由器（第五章）</b><br/>• 同一个问题写成一个成本公式<br/>• 按块数算 prefill 和 decode，取最低<br/>• 也能接到 InferencePool 后面"]
        C2 -->|"要一条能问的路径"| C3
        C3 -->|"问到了，按什么回答"| C4
        C4 -->|"另一种算法"| C5
    end
    C6["<b>分版本：灰度与 LoRA（第六章）</b><br/>• 池间按权重：换池就丢缓存<br/>• 按会话哈希定向：同一会话固定在一个版本<br/>• 池内改写模型名：LoRA 的两个版本"]
    C7["<b>网关自己：高可用与容量（第七章）</b><br/>• 状态都在进程内存里，不能随便加副本<br/>• Envoy 和 EPP 各要多少 CPU、内存<br/>• 跨集群还在早期"]
    C8["<b>部署并验证（第八章）</b><br/>• 按依赖顺序装起来<br/>• ttft-compare.py：两条入口的 TTFT 和命中率"]
    C9["<b>代价与边界（第九章）</b><br/>• 每个机制要付什么<br/>• 什么时候一个 Service 就够"]
    C5 -->|"副本会选了，后面挂两个版本"| C6
    C6 -->|"这些逻辑都跑在网关里"| C7
    C7 --> C8
    C8 --> C9
    classDef route fill:#e3f2fd,stroke:#1565c0;
    classDef gray fill:#fff3e0,stroke:#ef6c00;
    classDef self fill:#e8f5e9,stroke:#2e7d32;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4,C5 route;
    class C6 gray;
    class C7 self;
    class C8,C9 wrap;
```

**说明**：

- **选副本 ① 为什么轮询是错的**：轮询不看副本的 KV cache 满不满、前缀缓存在谁那里，排队就发生在最满的那个副本上（[第二章](#二为什么轮询是错的)）。
- **选副本 ② 转发前先问一句**：`HTTPRoute` 指向 `InferencePool`，Envoy 经 `ext_proc` 把请求交给 EPP，EPP 只回答发给哪个 Pod、不转发流量（[第三章](#三转发前先问一句inferencepool-与-ext_proc)）。
- **选副本 ③ EPP 怎样挑**：过滤、加权打分、取最高分；前缀索引的两种来源；PD 分离选两个 Pod（[第四章](#四epp-怎样挑副本)）。
- **选副本 ④ Dynamo 的路由器**：把同样的取舍写成一个成本公式（[第五章](#五dynamo-的路由器把取舍写成一个公式)）。
- **分版本**：池间、按会话、池内三种分流，以及 LoRA adapter 的路由（[第六章](#六版本灰度与-lora-路由)）。
- **网关自己**：EPP 是有状态的，多副本时哪些状态会对不上，要多少容量（[第七章](#七网关自己的高可用与容量)）。
- **部署并验证**：安装顺序和对照脚本（[第八章](#八部署并验证)）。
- **代价与边界**：每个机制要付什么，什么时候不该上（[第九章](#九代价与边界)）。

本文的章节安排：

| 章 | 主题 |
|---|---|
| 二 | 轮询与前缀亲和的缓存分布、TTFT<br/>负载均衡器看不到什么<br/>引擎给出的指标 |
| 三 | 一次请求的路径<br/>`InferencePool` 的字段、完整的 YAML<br/>ext_proc 与 EPP 协议<br/>模型名怎样变成路由键<br/>网关实现怎么选 |
| 四 | 过滤与打分的例子、对应的配置<br/>先亲和、再分负载的另一种组合<br/>近似与精确的前缀索引<br/>PD 分离选两个 Pod<br/>一个请求在 EPP 里的全程 |
| 五 | 成本公式与例子<br/>命中块从哪来<br/>接到推理网关后面、和 llm-d-router 的对比 |
| 六 | 池间按权重、按会话哈希、按 header 定向<br/>池内改写模型名<br/>LoRA 的加载与路由 |
| 七 | EPP 多副本时的状态<br/>Envoy 与 EPP 的容量<br/>多集群 |
| 八、九 | 部署与 `ttft-compare.py`<br/>代价与边界 |
| 十、十一 | 小结与自测 |

Table: 本文的章节安排

## 二、为什么轮询是错的

### 1. 轮询与前缀亲和的 TTFT：一个数值例子

两样东西决定一个请求多久出第一个字：它的前缀在不在这个副本的缓存里，以及这个副本有没有空闲的 KV。先看前缀。下图是 8 个多轮对话、4 个副本，每个对话都走了 5 轮：

![同样 8 个对话，轮询与前缀亲和各在 4 个副本上留下多少份缓存](/img/in-post/model-gateway-replica-routing-and-canary-cache-distribution.svg)

**说明**：

- **轮询**把每一轮随机送去一个副本，走过几个副本就存几份，8 个对话占了 26 份的空间。
- **前缀亲和**让同一个对话始终去同一个副本，只存 8 份。
- 空格子是会出事的地方：下一轮落到没有缓存的副本，整段上下文要从头算。

再换成真实的规模，数字全部是推演值，非实测：一个模型的 4 个副本，每个副本的 KV cache 能放约 46 万 token（就是[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html#1-假设)算出的 70B TP=4 副本：每卡约 37 GB 给 KV）；工作负载是 64 个活跃的多轮对话，每个对话的上下文约 8k token；prefill 吞吐按 llm-d 的 `prefix-cache-affinity-filter` 为参考配置校准出的 `peakPrefillThroughput` 默认值 15928 token/s 取整为 16k token/s（Qwen3-32B、H100 80 GB、TP=2，`guides/optimized-baseline/router/optimized-baseline.values.yaml` 的注释）。

**轮询。** 每个对话的每一轮被随机送到 4 个副本之一。这个对话去过的副本还留着它的旧前缀，只要补算后来新增的部分；没去过的副本要把 8k 全部重算，花 8k / 16k = **0.5 s**。第 $$n$$ 轮落到没去过的副本，概率是 $$(3/4)^{n-1}$$：

| 轮次 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
|---|---|---|---|---|
| 要全部重算的请求 | 75% | 56% | 42% | 32% |

Table: 轮询时，每一轮有多少请求要把整段上下文重算一遍

第 2 到 5 轮平均有一半的请求要重算，分布是双峰的：一半几十毫秒，一半 0.5 s 以上。对话再长，重算的比例也降不到 0，因为同一个对话的前缀在 4 个副本上各存一份，每个副本都要装 64 × 8k = 512k token，超过约 46 万的容量，LRU 会不断淘汰旧前缀。

**前缀亲和。** 把 64 个对话按某种一致的方式分到 4 个副本，每副本 16 个对话 × 8k = 128k token，不到容量的三分之一；从第 2 轮起每一轮都命中，只算新增的部分，TTFT 稳定在几十毫秒加排队。**同样的硬件、同样的负载，轮询时那一半要重算的请求，TTFT 高出一个数量级**，差别只在谁选副本。按 token 算，前 5 轮的命中率是轮询约 38%、亲和约 80%（按每轮新增 100 token 模拟）。

再加上 KV 满的一维。假设有一个副本因为几个长上下文请求 KV 用到 95%，vLLM 会把放不下的新请求留在 waiting 队列，直到有 block 释放。轮询仍然把 1/4 的请求送过去，其中赶上没有空闲 block 的要多等几秒，而另外三个副本的 KV 还有余量。这样的请求只要占全部的 2%，p99 就会从 0.5 s 变成 6 s，而均值只多约 0.1 s，看均值发现不了。

### 2. 负载均衡器看不到什么

上面两件事需要的信息分别是：**每个副本当前的 KV 使用率和队列长度**，以及**每个副本当前缓存了哪些前缀**。前者引擎在 `/metrics` 上给了，但 `Service` 的负载均衡不读指标；后者更麻烦——vLLM 的 `vllm:prefix_cache_hits` 是一个计数器，告诉你命中了多少，不告诉你缓存里有什么。要知道"哪个副本有这个前缀"，要么网关自己记账（把带这个前缀的请求送去了哪里，就假设那里有缓存），要么引擎把缓存的变化事件推出来。这两种做法分别对应[第四章第 4 节](#4-前缀在哪近似索引与精确索引)的 `approx-prefix-cache-producer` 与 `precise-prefix-cache-producer`。

会话亲和（`sessionAffinity: ClientIP`）看起来是一个近似解，但它按源 IP 亲和：一个企业 NAT 后面的几千个用户会全部落到一个副本；而按 cookie 的亲和要求客户端配合，OpenAI 协议的客户端 SDK 不带 cookie。亲和的键应该是**请求内容的前缀哈希**，这只能在能读请求体的地方做。

原生 Kubernetes 的这条路径上，每一处都缺一样东西：

| 需要什么 | 原生路径给了什么 | 缺什么 |
|---|---|---|
| 按副本的 KV / 队列状态选副本 | `Service` 的 endpoint 轮询或随机；健康检查只知道"活着" | 负载均衡器看不到 Pod 内部指标；`HTTPRoute.backendRefs` 只能指向 `Service` 或按权重分到多个 `Service` |
| 同一前缀去同一副本 | 会话亲和只有 `sessionAffinity: ClientIP`，按源 IP | 亲和的键应该是请求体里的内容（system prompt、会话），不是 IP；一个 NAT 后面的几千个用户会全落到一个副本 |
| 同一模型名多版本灰度 | `HTTPRoute.backendRefs[].weight` | 只能按请求随机分流，不感知会话与缓存；模型名在请求体里，`HTTPRoute` 的 match 默认只看 path / header |
| 跨集群容量共享 | MCS（`ServiceExport` / `ServiceImport`）处于 alpha 且不知道 GPU | 导入一个"池"并保留 EPP 选副本的语义，需要新对象 |

Table: 选副本与分版本需要什么、原生路径缺什么

第一行是根本缺口。`HTTPRoute` 没有一种后端能表达「这组 Pod 是一个模型池，请为每个请求问一下该发给谁」。第三章的 `InferencePool` 填的就是它。

> [!NOTE] Java 经验参照：轮询或最少连接就够了
>
> 后端负载均衡的默认假设是"后端可互换"：每个实例的状态一样，轮询或最少连接几乎总是对的，选错了大不了慢一点，重试一次就好。这里三条全不成立。**后端不可互换**：每个副本显存里是不同的前缀缓存，同一个请求落到有缓存的副本和没缓存的副本，TTFT 差好几倍。**连接数不是负载**：一个 500 token 的请求和一个 30k token 的请求都是一条连接。**选错不能重试**：KV 已经在那个副本上了，迁走的代价与重新 prefill 相当。
>
> 于是这一层把"负载均衡"从一个 O(1) 的算法换成了一个每请求都要跑一遍的小调度器——filter、scorer、picker 一整条流水线。代价也很直接：网关本身从无状态的转发器变成了一个有状态、要单独算容量的服务（[第七章](#七网关自己的高可用与容量)）。

### 3. 引擎给了什么：model server protocol

GIE 把 EPP 对引擎的要求写成了一份协议（`docs/proposals/003-model-server-protocol/README.md`，状态 Partially implemented）。引擎要实现 OpenAI 的 Completions 与 Chat API，并在 Prometheus 端点上给出这些指标：

| 协议里的名字 | vLLM 的指标 | 必须 | 给谁用 |
|---|---|---|---|
| `TotalQueuedRequests` | `vllm:num_requests_waiting` | 是 | 按队列打分 |
| `TotalRunningRequests` | `vllm:num_requests_running` | 是 | 按在途请求打分 |
| `KVCacheUtilization` | `vllm:kv_cache_usage_perc` | 是 | 过滤满的副本、按 KV 打分 |
| `BlockSize`、`NumGPUBlocks` | `vllm:cache_config_info` 的 `block_size`、`num_gpu_blocks` 标签 | 否 | 估算前缀缓存的容量 |
| LoRA 信息 | `vllm:lora_requests_info` 的 `max_lora`、`running_lora_adapters`、`waiting_lora_adapters` 标签 | 支持动态 LoRA 时 | 按 adapter 选副本 |

Table: 引擎要给 EPP 的指标

SGLang、TensorRT-LLM 的对应名也列在协议里。**一个引擎只要给出这几个指标和 OpenAI 接口，就能被 EPP 正确路由**；少给一个，对应的打分器就给所有副本同分，选择只由其余的决定。

「缓存里有什么」不在这份协议里。vLLM 另用 `--kv-events-config` 把 KV block 的写入和淘汰作为事件发出来，走 ZMQ，第四章第 4 节用它。

## 三、转发前先问一句：InferencePool 与 ext_proc

### 1. 一次请求的路径

![一次请求走过模型网关：Envoy 在数据路径上，EPP 在旁路](/img/in-post/model-gateway-replica-routing-and-canary-request-path.svg)

**说明**：

- ① 客户端发 `POST /v1/chat/completions`，请求体里有 `"model": "llama-70b"` 与 `"stream": true`。请求先到认证层：由 API key 或 JWT 得到租户身份，剥掉客户端自带的 `x-llm-d-*` 头，注入 `x-llm-d-inference-fairness-id` 与 `x-llm-d-inference-objective`，按租户 × 模型预扣 TPM、RPM、并发。余量不够就在这里返回 429。这一层见[《多租户与配额》](/multi-tenancy-and-token-quotas.html)。
- ② 到 Gateway API 网关（Istio、agentgateway、[Agent Router](https://github.com/theagentrouter/agent-router)、GKE Gateway 等实现；Agent Router 是 Envoy AI Gateway 现在的名字，v1.3.0）：模型名由 body-based router 从请求体提到 header，`HTTPRoute` 按它匹配，`backendRefs` 指向 InferencePool（`inference.networking.k8s.io/v1`），也可以按 weight 分到两个 InferencePool。
- ③④ Envoy 经 `ext_proc`（把请求交给外部进程处理的一种 filter）把请求头与请求体发给 EPP（Endpoint Picker，这里是 llm-d-router）。EPP 解析 OpenAI 请求体、按 `InferenceModelRewrite` 改写模型名、查 `InferenceObjective` 得到优先级，经 flow control 排队或拒绝，再走调度 profile 的 filter → scorer → picker，把选中的 Pod 写进 `x-gateway-destination-endpoint` 返回。EPP 不转发流量。
- ⑤ Envoy 把请求原样（或改写了 `model` 字段后）转发给选中的 Pod。图里 r1 的 KV 已到 0.95 被淘汰，选中的是 r3。
- ⑥⑦ 流式响应经 Envoy 返回，EPP 在响应处理路径上从 `usage` 读 `prompt_tokens` 与 `completion_tokens`；认证层按 `usage` 结算，退还多扣的。
- 虚线不是请求路径：EPP 每 50 ms 抓一次 InferencePool 的 selector 选中的各 Pod 的 `/metrics`；Pod 还可以经 ZMQ 把 KV 事件发给 EPP 的精确前缀索引。

三层各管一件事：

1. **认证层管「你是谁、还能用多少」**：GIE 和 llm-d 不包含这一层，要自己写，或在前面接一个 AI 网关。
2. **Gateway API 管「哪个模型、哪个版本」**，用标准的 `HTTPRoute` 匹配和权重。
3. **EPP 管「哪个副本、现在还是等一会」**，这是 LLM 特有的部分。

### 2. `InferencePool` 的字段

`api/v1/inferencepool_types.go` 的 `InferencePoolSpec` 只有四个字段：

```go title="InferencePoolSpec 的四个字段"
type InferencePoolSpec struct {
    Selector          LabelSelector      `json:"selector,omitzero"`          // 只有 matchLabels；同 namespace
    TargetPorts       []Port             `json:"targetPorts,omitempty"`      // 1~8 个，每个 podIP:port 是一个独立 endpoint
    AppProtocol       AppProtocol        `json:"appProtocol,omitempty"`      // "http"（默认）或 "kubernetes.io/h2c"
    EndpointPickerRef *EndpointPickerRef `json:"endpointPickerRef,omitempty"`
}
type EndpointPickerRef struct {
    Group       *Group                    `json:"group,omitempty"`       // 默认 ""（core）
    Kind        Kind                      `json:"kind,omitempty"`        // 默认 Service
    Name        ObjectName                `json:"name,omitempty"`
    Port        *Port                     `json:"port,omitempty"`        // Kind=Service 时必填
    FailureMode EndpointPickerFailureMode `json:"failureMode,omitempty"` // FailOpen | FailClose（默认）
}
```

- `selector` 故意只支持 `matchLabels`（`InferencePoolSpec.Selector` 的注释："intentionally simple to be compatible with Kubernetes Service selectors"），因为有的网关实现会把它翻译成一个 `Service`。
- `targetPorts` 多于一个时，同一个 Pod 的每个端口是一个独立的 endpoint——这是给一个 Pod 里跑多个引擎进程（DP 副本）的形态用的，conformance 里有一条 `gateway_following_epp_routing_dp` 测的就是它。
- `endpointPickerRef` 在 API 层面是 `+optional`，但 `InferencePoolReasonEndpointPickerRefMissing` 的注释写明它"仍被大多数实现要求"。
- `failureMode` 在 API 里默认 `FailClose`：EPP 不可达时**丢请求**而不是退回随机转发。注意 llm-d-router v1.1.0 的 Helm chart 把它改成了 `FailOpen`（`router.inferencePool.failureMode`），用 chart 部署时要自己写明想要哪一种。API 默认取 `FailClose` 的理由是 FailOpen 会把本篇第二章的问题原样带回来，而且是在流量最大、EPP 最可能过载的时候。conformance 有专门一条 `epp_unavailable_fail_open` 测 FailOpen 的行为。

`status.parents[]` 按每个引用它的 Gateway 记 `Accepted` 与 `ResolvedRefs` 两个 condition；另有一个 `Exported` condition 类型（`InferencePoolConditionExported`）为多集群导出预留，见[第七章第 4 节](#4-多集群还在早期)。

### 3. 完整的 `InferencePool` + `HTTPRoute`

下面两个对象是 `mini-platform/gateway/inferencepool.yaml` 与 `httproute.yaml` 的内容，字段全部来自 v1.6.2 的类型定义和 conformance 的 `resources/base.yaml`：

```yaml title="gateway/inferencepool.yaml"
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata:
  name: llama-70b-bf16
  namespace: serve
spec:
  selector:
    matchLabels:
      app: vllm-llama-70b
      variant: bf16
  targetPorts:
    - number: 8000
  appProtocol: http
  endpointPickerRef:
    kind: Service
    name: llama-70b-epp
    port:
      number: 9002
    failureMode: FailClose
```

```yaml title="gateway/httproute.yaml"
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: llama-70b
  namespace: serve
spec:
  parentRefs:
    - group: gateway.networking.k8s.io
      kind: Gateway
      name: inference-gateway
      namespace: gateway-system
      sectionName: http
  rules:
    - matches:
        - path:
            type: PathPrefix
            value: /v1
          headers:
            - name: X-Gateway-Base-Model-Name
              value: llama-70b
      backendRefs:
        - group: inference.networking.k8s.io
          kind: InferencePool
          name: llama-70b-bf16
          weight: 100
      timeouts:
        request: 0s          # 流式响应可能持续数分钟，关掉请求级超时
```

**说明**：

1. `backendRefs` 里 `group: inference.networking.k8s.io`、`kind: InferencePool` 是 Gateway API 的标准扩展点：`HTTPRoute` 本来就允许指向非 `Service` 的后端，前提是网关实现认识这个 kind；不认识的实现会在 `HTTPRoute.status` 里给 `ResolvedRefs=False`（conformance 的 `httproute_invalid_inferencepool_ref` 测这个）。
2. `headers` 匹配的 `X-Gateway-Base-Model-Name` 是 llm-d v1.1.0 `guides/multi-model-routing/manifests/httproutes.yaml` 里 IPP 注入的头名；如果只有一个模型，这条 match 可以去掉，`HTTPRoute` 按 path 全部送进池。多模型时每个模型一条 `HTTPRoute`（或一条 route 多条 rule）。这个头从哪来，见[第 5 节](#5-模型名怎样变成路由键)。

### 4. ext_proc 数据路径与 EPP 协议

Envoy 的 `ext_proc` filter 允许把请求的 headers / body 以 gRPC 流的形式发给一个外部处理器，处理器可以改写 headers、body，或直接返回响应。GIE 的 `004-endpoint-picker-protocol` 规定 EPP 必须实现这个 gRPC 服务（`envoy.service.ext_proc.v3.ExternalProcessor`），必须支持 streaming 模式，并定义了四个约定：

```mermaid
%% 图：ext_proc 数据路径：Envoy 把 headers 与 body 以 gRPC 流发给 EPP，EPP 经 x-gateway-destination-endpoint 头与 dynamic_metadata 返回目标
sequenceDiagram
    participant C as 客户端
    participant GW as Gateway (Envoy)
    participant EPP as EPP (ext_proc gRPC)
    participant P as vLLM Pod

    C->>GW: POST /v1/chat/completions (stream)
    GW->>EPP: ProcessingRequest{request_headers, request_body}<br/>metadata: envoy.lb.subset_hint / x-gateway-destination-endpoint-subset（可选）
    Note over EPP: 解析 body → 模型名重写 → 查 InferenceObjective →<br/>flow control 排队 → filter/scorer/picker
    EPP-->>GW: ProcessingResponse: header x-gateway-destination-endpoint: 10.0.3.7:8000<br/>dynamic_metadata envoy.lb.x-gateway-destination-endpoint（同值）<br/>（可改写 body 里的 model 字段）
    GW->>P: 转发到 10.0.3.7:8000
    P-->>GW: SSE 流
    GW->>EPP: ProcessingRequest{response_headers}<br/>metadata_context: envoy.lb.x-gateway-destination-endpoint-served
    loop 每个 chunk
        GW->>EPP: ProcessingRequest{response_body chunk}
        EPP-->>GW: 原样放行（记录 TTFT / ITL / usage）
    end
    GW-->>C: SSE 流
```

- **Destination Endpoint**（EPP → 数据面）：EPP 必须通过 `x-gateway-destination-endpoint` 这个 header **和** `dynamic_metadata` 里 `envoy.lb` 命名空间下的同名键给出 `<ip:port>`，可以是逗号分隔的多个（有序 fallback 列表，网关按重试配置顺序尝试）。没有可用 endpoint 时返回 503 的 `ImmediateResponse`；应当丢弃时（sheddable 请求且服务器过载）返回 429。llm-d-router 实际返回的原因和状态码更细，见[《多租户与配额》](/multi-tenancy-and-token-quotas.html#4-被拒绝的原因与状态码)。
- **Endpoint Subset**（数据面 → EPP）：网关可以在 `envoy.lb.subset_hint` 命名空间下用 `x-gateway-destination-endpoint-subset` 限定 EPP 只能从某个子集里选——这是多网关、多 `HTTPRoute` 共享一个池时限定候选范围的机制。GIE v1.6.2 的协议里仍有它，但 llm-d-router v1.1.0 已把它标为弃用、以后会移除，新的部署不要依赖它，要限定范围就拆成两个池。
- **Destination Endpoint Served**（数据面 → EPP）：响应阶段网关必须在 `metadata_context` 里告诉 EPP 实际由谁服务了（`x-gateway-destination-endpoint-served`），因为 EPP 给的是一个列表，重试可能落到第二个。EPP 用它更正自己对"哪个副本刚被送了什么前缀"的记账。
- **健康检查**：gRPC Health Checking Protocol，`readiness` 在数据同步完成且（多副本时）当选 leader 之后才 `SERVING`。

这些常量在 llm-d-router `pkg/epp/metadata/consts.go` 里逐一对应：`DestinationEndpointKey`、`DestinationEndpointNamespace = "envoy.lb"`、`SubsetFilterNamespace = "envoy.lb.subset_hint"`、`DestinationEndpointServedKey`。

**EPP 在请求路径上是同步的**——每个请求的 headers 与 body 都要经过 EPP 的 gRPC 流才能转发，响应的每个 chunk 也经过它。这意味着 EPP 的延迟直接加在 TTFT 上，EPP 的吞吐是网关的吞吐上限之一，[第七章](#七网关自己的高可用与容量)讨论容量时会回到这里。

### 5. 模型名怎样变成路由键

事实标准是 OpenAI 的 `/v1/chat/completions` 与 `/v1/completions`。vLLM v0.35.0 的请求模型在 `vllm/entrypoints/openai/chat_completion/protocol.py` 的 `ChatCompletionRequest`：`model: str | None`、`messages`、`stream: bool | None = False`、`stream_options: StreamOptions | None`（`entrypoints/generate/base/protocol.py`：`include_usage`、`continuous_usage_stats`）、`max_completion_tokens`（`max_tokens` 标为 deprecated）。响应的 `UsageInfo` 有 `prompt_tokens`、`completion_tokens`、`total_tokens`、`prompt_tokens_details.cached_tokens`。

对网关来说这份协议有三处不便：

1. **路由键在请求体里**：`model` 是 JSON 字段，`HTTPRoute` 的 match 只看 path、header、query。所以要有一个组件先读 body、把 `model` 提到 header 里——GIE 的 `1964-pluggable-bbr-framework` 提案（Draft）描述的 body-based router 注入 `X-Gateway-Model-Name`；llm-d v1.1.0 实际使用的是独立仓库 `llm-d-inference-payload-processor`（IPP），它按带 `inference.llm-d.ai/ipp-managed: "true"` 标签的 ConfigMap 里的 `baseModel` 与 `adapters` 列表，把请求体里的 `model` 映射到基础模型名并注入 `X-Gateway-Base-Model-Name` 头，`HTTPRoute` 再按这个头匹配到对应的 `InferencePool`（`guides/multi-model-routing`）。LoRA 名也在这张表里——`"model": "food-review-1"` 会被映射到它的基础模型的池，池内再由 EPP 的 `lora-affinity-scorer` 选副本。
2. **流式响应是 SSE**：`text/event-stream`，每行 `data: {...}`，以 `data: [DONE]` 结束，连接可能持续几分钟，网关不能按普通 HTTP 响应缓冲。
3. **`model` 字段同时是路由键和引擎参数**：vLLM 用它选 LoRA adapter（`--lora-modules` 注册的名字或动态加载的名字），所以网关改写它（版本重定向）时要保证改写后的名字引擎认识。

> [!NOTE] EPP 认识哪些协议
>
> EPP 的 `requestHandler.parsers` 默认开五个：`openai-parser`、`anthropic-parser`、`vllmhttp-parser`、`systemone-parser`，最后是兜底的 `passthrough-parser`，它放行前几个都不认识的路径、不解析内容。前几个从各自协议的 body 里取出 `model`、prompt、最大输出长度供调度使用，改写模型名，并从响应里解析 `usage`。
>
> 这是**理解**协议，不是**转换**协议：EPP 不会把 Anthropic 请求翻成 OpenAI 请求再发给 vLLM。协议转换是最外层 AI 网关（Agent Router、agentgateway 这类）的工作，平台内部只对引擎暴露 OpenAI 协议就好。

### 6. 网关实现怎么选

GIE 的 conformance 只有 `Gateway` 一个 profile（`conformance/conformance.go` 注释："Future profiles will cover EPP and ModelServer layers"），测的是网关是否正确地：接受 `InferencePool` 作为后端并写 status、按 EPP 返回的 endpoint 转发（`gateway_following_epp_routing`）、按权重在两个池之间分流（`gateway_weighted_two_pools`：70 / 30）、回传 served endpoint、处理 `FailOpen`、拒绝无效引用、支持 `appProtocol` 与 DP 多端口。`conformance/reports/` 里 v1.5.0 有 istio 与 nginx-gateway-fabric 的报告。

v1.6.2 的 `site-src/implementations/gateways.md` 列出的 conformant 实现是 **Istio、Agentgateway、NGINX Gateway Fabric**。llm-d v1.1.0 的 `docs/infrastructure/gateway/README.md` 给出安装指引的是 **GKE Gateway、Istio、Agentgateway、Envoy AI Gateway（项目现已改名 Agent Router）、NGINX Gateway Fabric** 五家，各篇 guide 用 `GW_PROVIDER_NAME` 选网关，取值是 `none | gke | agentgateway | istio`。选型上这些实现的差别在于 ext_proc 之外的东西：是否已有服务网格、是否需要 AI 网关的上游（第三方模型 API）代理、是否用云厂商的 LB。对本篇讨论的 EPP 路由语义来说它们是等价的——协议就是为了这个而定的。

llm-d 还提供一个 **Standalone 模式**（`docs/architecture/router/proxy.md`）：Envoy 作为 sidecar 与 EPP 跑在同一个 Pod 里，ext_proc 走 localhost，不需要 `Gateway` / `HTTPRoute` 与网关控制器。适合批处理、RL rollout、还在用 Ingress 的集群；生产多租户场景仍应走 Gateway 模式，因为灰度、TLS、多集群都依赖 Gateway API 的对象。

KServe v0.21.0 的对照：`pkg/apis/serving/v1alpha2/llm_inference_service_types.go` 的 `LLMInferenceServiceSpec.Router` 有 `Route.HTTP`（`Spec` 字段内嵌 `gwapiv1.HTTPRouteSpec`）、`Gateway.Refs` 和 `Scheduler`（`Pool.Spec` 直接就是 GIE v1 的 `InferencePoolSpec`；`Config.Inline` / `Config.Ref` 放 `EndpointPickerConfig`、`Template` 是 EPP 的 PodSpec、`Replicas`）——它把本章的 `InferencePool` + `HTTPRoute` + EPP Deployment 三样东西折叠进一个 CR，生成的对象与本章手写的一致。

## 四、EPP 怎样挑副本

### 1. 过滤、打分、取最高

EPP 对每个请求做三步：**filter** 去掉不能用的副本，每个 **scorer** 给剩下的各打 0 到 1 分，乘上权重相加，**picker** 取总分最高的。用一个例子走一遍。请求带 8k token 的前缀，要用 LoRA adapter `support-v1`；r1 正好存着完整的前缀，但它也最忙：

![4 个副本先过滤、再加权打分：r3 总分最高](/img/in-post/model-gateway-replica-routing-and-canary-filter-and-score.svg)

**说明**：

- **r1 在打分之前就出局。**它的前缀全命中、adapter 也已加载，但 KV 用到 0.95、排着 6 个请求，两条都超过过滤条件。filter 是硬约束，分数再高也救不回来。
- **r2 输在负载。**它命中 75%，前缀拿 2.25 分；可它是剩下三个里队列最长的，队列得 0。队列分是相对的：候选里最短的得 1，最长的得 0，中间按比例。
- **r3 一点前缀都没有，却赢了**：完全空闲，队列和 KV 拿到 3.6 分。
- **LoRA 一列**：正在用这个 adapter 得 1.0，没有但还有空位得 0.8，满了得 0。

写成公式，每个 scorer 的原始分先截到 $$[0, 1]$$，再乘权重累加，picker 取最大：

$$
S(e) = \sum_i w_i \cdot \operatorname{clamp}_{[0,1]}\big(s_i(e)\big)
$$

权重决定取舍。前缀满分 3，队列与 KV 各 2，LoRA 1：一个前缀全命中、但队列最长的副本，得 3 分加上它的 KV 分；一个什么都没命中、完全空闲的副本得 4 分。所以**只有命中省下的 prefill 值得多排一会队时，请求才会去热副本**。

要让 r2 赢，前缀的权重得提到 4 以上：4 × 0.75 + 1.6 = 4.60，超过 r3 的 4.40。

### 2. 写成配置

EPP 的配置是一个 YAML 文件（`--config-file`）或内联文本（`--config-text`），schema 是 `apix/config/v1/endpointpickerconfig_types.go` 的 `EndpointPickerConfig`：`plugins[]`（`name` / `type` / `parameters`）实例化插件，`schedulingProfiles[]`（`name` / `plugins[].pluginRef` / `weight`）把实例装进 profile；另有 `featureGates`、`dataLayer`、`flowControl`、`requestHandler` 几段。上一节的例子对应下面的 `mini-platform/gateway/epp-config.yaml`，它以 llm-d v1.1.0 的 `guides/flow-control/router/flow-control.values.yaml` 为底，选副本的部分换成一个过载 filter 加四个 scorer，装进 ConfigMap 由 EPP Deployment 挂载。这样每个因素各占几分都写在明面上，便于讲清打分的算术；llm-d 自己推荐的是另一种组合，见[下一节](#3-另一种组合先亲和再分负载)。其中 `utilization-filter` 是 Alpha 插件，所以 EPP 要带 `--allow-experimental-plugins` 启动；改完配置可以先用 `--validate-config` 离线检查一遍：

```yaml title="gateway/epp-config.yaml：EndpointPickerConfig"
apiVersion: v1
kind: ConfigMap
metadata:
  name: llama-70b-epp-config
  namespace: serve
data:
  epp-config.yaml: |
    apiVersion: llm-d.ai/v1
    kind: EndpointPickerConfig
    featureGates:
      - flowControl
    plugins:
      # 数据生产者：近似前缀索引（EPP 自己记"我把什么前缀送去了哪"）
      - type: approx-prefix-cache-producer
        parameters:
          maxPrefixTokensToMatch: 16384
          blockSizeTokens: 64           # 下面两项只在引擎没有上报时使用：
          lruCapacityPerServer: 31250   # autoTune 默认开，块大小和容量优先取 vLLM 上报的值
      - type: inflight-load-producer
      # 副本选择
      - type: utilization-filter
        name: drop-overloaded
        parameters:
          conditions:
            - metric: kv-cache-utilization
              maxValue: 0.9
            - metric: waiting-queue
              maxValue: 4
          fallbackOnEmpty: true
      - type: prefix-cache-scorer
        parameters:
          matchLengthWeight: 0.3
          matchLengthScaleTokens: 8192
      - type: queue-scorer
      - type: kv-cache-utilization-scorer
      - type: lora-affinity-scorer
      - type: max-score-picker
      - type: single-profile-handler
      # flow control：租户间公平与优先级
      - type: round-robin-fairness-policy
      - type: fcfs-ordering-policy
      - type: concurrency-detector
        parameters:
          maxConcurrency: 128
          concurrencyMode: requests
          headroom: 0.0
    schedulingProfiles:
      - name: default
        plugins:
          - pluginRef: drop-overloaded
          - pluginRef: prefix-cache-scorer
            weight: 3
          - pluginRef: queue-scorer
            weight: 2
          - pluginRef: kv-cache-utilization-scorer
            weight: 2
          - pluginRef: lora-affinity-scorer
            weight: 1
          - pluginRef: max-score-picker
    flowControl:
      maxBytes: "10Gi"
      maxRequests: "1k"
      defaultRequestTTL: "60s"
      saturationDetector:
        pluginRef: concurrency-detector
      priorityBands:
        - priority: 100
          maxRequests: "500"
          fairnessPolicyRef: round-robin-fairness-policy
          orderingPolicyRef: fcfs-ordering-policy
        - priority: 0
          maxRequests: "200"
          fairnessPolicyRef: round-robin-fairness-policy
          orderingPolicyRef: fcfs-ordering-policy
        - priority: -10
          maxRequests: "50"
          fairnessPolicyRef: round-robin-fairness-policy
          orderingPolicyRef: fcfs-ordering-policy
```

**说明**：

- **`matchLengthWeight: 0.3`**：前缀分不只看命中比例，还掺了三成绝对长度，命中越长越值钱。上一节的例子为了好算没有计入它；计入后 r2 的前缀分是 0.3 × 0.75² + 0.7 × 0.75 = 0.69，权重提到 4 是 4.38，仍输给 r3，要到 5 才稳。它只调前缀分内部的比例，热副本和空闲副本之间的取舍由 3 : 2 的权重决定。
- **`flowControl` 一段**管请求要不要排队、先服务谁，见[《多租户与配额》](/multi-tenancy-and-token-quotas.html#五排队时先服务谁)。

不写也会生效的默认项（`docs/architecture.md` 的 Default plugins）：

- 饱和检测器自己也是一道 filter，会加进每个 profile，所以上面的配置实际还有 `concurrency-detector` 这一道；
- 只有一个 profile 时自动加 `single-profile-handler`，没写 picker 时加 `max-score-picker`，scorer 的权重默认 1.0；
- 数据层默认每 50 ms 抓一次各 Pod 的 `/metrics`（`--refresh-metrics-interval`）；
- parser 默认开五个，flow control 有默认策略与 `utilization-detector`。

### 3. 另一种组合：先亲和，再分负载

加权前缀分有个毛病：配 `max-score-picker` 时，相似前缀的并发请求会全部堆到同一个副本（hot-spotting）。llm-d v1.1.0 的 `optimized-baseline` 因此把"亲和"与"分负载"拆成两步：

```yaml title="optimized-baseline 选副本的部分"
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: prefix-cache-affinity-filter   # 命中率 ≥ 0.80 的副本存在时，候选只剩它们
      - pluginRef: token-load-scorer              # 在剩下的候选里挑待处理 token 最少的
```

- **什么时候留在热副本**：只要热副本预计的 TTFT 比其他副本高不过 `maxTTFTPenaltyMs`（默认 18 秒），候选就只有热副本；超过了，filter 放开全部副本。TTFT 的估法是在途 token 除以 `peakPrefillThroughput`。
- **同一个例子的结果不同**：r1 是唯一命中率过 0.80 的副本。假设它排着 6 个 8k 的请求，在途约 48k token，约 3 秒，远不到 18 秒，请求会留在 r1；上面的加权打分则把它送去 r3。这也是这种估法的盲区：它只看在途 token，不看 KV，而 r1 的 KV 已经用到 0.95，新请求可能要等 block 释放，实际不止 3 秒。
- **两种组合不能混用。**亲和 filter 后面再放加权的 `prefix-cache-scorer`，filter 因过载放开候选时，前缀分又会把请求拉回热副本，等于没放开。这是该插件 README 写明的限制。

### 4. 前缀在哪：近似索引与精确索引

「哪个副本有这个前缀」有两种知法：EPP 自己记账，或者听引擎的事件。下图是同一时刻两份索引的内容：

![近似前缀索引与精确前缀索引在同一时刻的内容](/img/in-post/model-gateway-replica-routing-and-canary-prefix-index-approx-vs-precise.svg)

**说明**：

- 两边面对同一个事实：r1 收过块 0、1、2，之后引擎淘汰了块 2；
- 近似索引只有路由记录，`h2` 要等 r1 在 EPP 里的 LRU 装满被挤出、或 r1 下线才会消失，所以 r1 多算一块；
- 精确索引收到 `BlockRemoved` 就删，红色虚框是被删的条目；两边块大小相等且事件已处理完时，得分与引擎一致；
- 引擎上报的块哈希（a、b）与 EPP 自己算的 `requestKey`（k）是两套键（图中两个引擎没有设相同的 `PYTHONHASHSEED`，a0 与 b0 不同），`engineToRequestKeys` 负责换算，淘汰事件靠它找到 `data` 里的行。

两种做法的差别：

| 对比项 | 近似：`approx-prefix-cache-producer` | 精确：`precise-prefix-cache-producer` |
|---|---|---|
| 怎样知道 | 把 prompt 切块、逐块链式哈希，记下「这块被送去了哪个副本」，每副本一个 LRU | 订阅每个 Pod 的 ZMQ 事件：写入、淘汰、清空 |
| 会错在哪 | 引擎已经淘汰的块，它还以为在 | 晚启动的 EPP 副本缺早先的条目（[第七章第 1 节](#1-epp-多副本时哪些状态会对不上)） |
| 引擎要做什么 | 不用配合 | 加 `--kv-events-config`，把 `enable_kv_cache_events` 设为 true |
| 分词 | 不需要 | 要和引擎一致的 token 序列 |
| 代价 | `maxPrefixTokensToMatch` 越大，EPP 的 CPU 越高（400k 比 16k 高出 100% 以上） | 每个 Pod 一条订阅、内存里一份全局索引、分词的延迟 |
| 适合 | 大多数场景的起点 | 多轮、长上下文（agentic）负载 |

Table: 近似与精确前缀索引的对比

精确索引有两处配置容易出错：

- **分词。**要配 `token-producer`，llm-d 的 guide 让它调 vLLM 的 `/v1/chat/completions/render` 端点。用 `vllm serve` 起的引擎要加 `--enable-scale-out` 才有这个端点，只做渲染的 `vllm launch render` 一直有。
- **块大小。**引擎的块要等于 EPP 的块，或是它的整数倍；llm-d 的 guide 要求两边都是 64。不满足时，事件凑不满 EPP 的一块就不入索引，后续事件找不到父块被丢弃，或接到错误的父块上。

> [!NOTE] 块大小和哈希要不要和引擎一致
>
> 近似方案都不要求：切块与哈希只在 EPP 内部用。`autoTune` 默认开，块大小取引擎上报的 `block_size`，没有才用 `blockSizeTokens`，小于 64 都按 64 算。精确方案不要求哈希一致：EPP 对事件里的 token 重算哈希，引擎上报的哈希只用来换算。

### 5. PD 分离：一次选两个 Pod

PD 分离下一个请求要选两个 Pod。`disagg-profile-handler` 先跑 `decode` profile（总是），再由 decider 决定是否跑 `prefill` profile：`prefix-based-pd-decider` 读 decode 候选上的前缀匹配信息，只有**未命中的后缀长度 ≥ `nonCachedTokens`** 时才值得分离（`promptTokens` 另设一个最短提示长度门槛）。两个 profile 各自用 `prefill-filter` / `decode-filter`（按 `llm-d.ai/role` 标签，或用 `label-selector-filter` 适配外部系统的标签）缩候选，各自打分。结果写成两个 header：`x-gateway-destination-endpoint` 指向 decode Pod，`x-llm-d-prefiller-host-port` 指向 prefill Pod（`docs/disaggregation.md`；不带 `llm-d` 的旧头名 `x-prefiller-host-port` 已弃用，EPP 暂时两个都发）。

```mermaid
%% 图：PD 分离下选两个 Pod：decode profile 总是跑，decider 按未命中后缀长度决定是否跑 prefill profile，sidecar 先转给 prefill Pod
sequenceDiagram
    participant GW as Gateway
    participant EPP as EPP (disagg-profile-handler)
    participant D as decode Pod (pd-sidecar + vLLM)
    participant P as prefill Pod

    GW->>EPP: ProcessingRequest(headers + body)
    Note over EPP: decode profile 总是跑 → 选出 D<br/>prefix-based-pd-decider 读 D 上的前缀匹配：<br/>未命中后缀 ≥ nonCachedTokens？
    alt 需要分离
        EPP-->>GW: x-gateway-destination-endpoint = D<br/>x-llm-d-prefiller-host-port = P
        GW->>D: 转发（网关只认第一个 header）
        D->>P: sidecar 看到 x-llm-d-prefiller-host-port，先转给 P 做 prefill
        Note over D,P: KV 经 connector（NIXL / shared-storage / Mooncake …）从 P 传到 D
        P-->>D: prefill 完成
        Note over D: 本地 vLLM 只做 decode
    else 不分离（前缀基本命中，或 prompt 短于门槛）
        EPP-->>GW: x-gateway-destination-endpoint = D
        GW->>D: 转发
        Note over D: sidecar 未见 x-llm-d-prefiller-host-port，本地 prefill + decode
    end
    D-->>GW: SSE 流
```

llm-d v1.1.0 的 PD 路径配方 `router/pd-disaggregation.values.yaml` 给出一条具体的插件链：`prefill-filter` / `decode-filter` 按角色过滤，`prefix-cache-affinity-filter` 与 `token-load-scorer` 给 prefill 打分（前缀命中多、排队 token 少者高分），`active-request-scorer` 给 decode 打分（EPP 自己记账的在途请求少者高分），两个 `schedulingProfiles` 分别选出 prefill 与 decode 端点；decider 用的是 `always-disagg-pd-decider`，每个请求都分离，要按后缀长度取舍就换成 `prefix-based-pd-decider`。如果不做 PD 分离（Optimized Baseline 路径），只剩一个 profile：`prefix-cache-affinity-filter` 先把请求收拢到前缀缓存可能命中的 Pod，`token-load-scorer` 再按排队 token 少者打分（`router/optimized-baseline.values.yaml`），选出一个 Pod 后 Proxy 直接转发，Pod 上也没有 sidecar。

网关只认识第一个 header，把请求发到 decode Pod。decode Pod 里跑着 PD sidecar（llm-d 的配方里容器名是 `routing-proxy`，程序是 llm-d-router 的 `cmd/pd-sidecar`，实现在 `pkg/sidecar/proxy/`）：看到 `x-llm-d-prefiller-host-port` 就先把请求转给 prefill Pod 做 prefill（请求带 `max_tokens=1` 与 `kv_transfer_params`；KV 通过 NIXL（NVIDIA Inference Xfer Library，NVIDIA 的推理数据传输库）、shared-storage、SGLang、Mooncake、offloading 等 connector 传输，`pkg/sidecar/constants/constants.go`），再在本地 decode；没有这个 header 就本地做完两段。所以 PD 分离对网关是透明的——这是 llm-d 把"选两个 Pod"塞进单目标 ext_proc 协议的方式。llm-d 还有一个实验性的 **Coordinator** 形态（`docs/coordinator_architecture.md`、`guides/coord-disaggregation`）：一个独立服务把 encode / prefill / decode 作为流水线步骤，每步再通过网关 + EPP 选 Pod，不再需要每 Pod 一个 sidecar。

### 6. 一个请求在 EPP 里的全程

前面几节是选副本这一步。它前后还有解析、排队、准入，请求可能在中途离开。下图标出每一个出口：哪一步会拒绝、返回什么状态码、GPU 有没有被消耗：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：请求控制流水线的出口：rejected-* 都在进入引擎之前，evicted 发生在转发之后；429 是限额或过载，503 是没有副本可用或排队时断开
flowchart TB
    IN["<b>1–5 请求到达 EPP</b><br/>• 解析 body，重写模型名<br/>• 取 priority 与 fairness ID"]
    QOS["<b>4 qos-contract（可选）</b><br/>• 超出约定，且没有更低的档？"]
    SAT{"6 Admit：池饱和？"}
    BAND["<b>队列已满？</b><br/>• band 或全局的上限<br/>• 单条流的上限"]
    Q["<b>入 band 队列</b><br/>• fairness 选流<br/>• ordering 选请求"]
    TTL{"排队超过 TTL？"}
    LOC["<b>7–8 候选副本</b><br/>• Locate、Screener<br/>• 候选为空？"]
    ADM["<b>9–10 准入</b><br/>• DataProducer 备数据<br/>• Admitter 拒绝？"]
    EMPTY["<b>11 每个 profile</b><br/>• filter → scorer → picker<br/>• 过滤后为空？"]
    FWD["<b>12–13 写头与转发</b><br/>• 写目标 Pod 的地址<br/>• 重新序列化 body"]
    RQOS["<b>合约拒绝</b><br/>• 429 rejected-over-quota<br/>• 400 rejected-size-limit"]
    R429a["<b>429 队列满</b><br/>• rejected-saturated<br/>• rejected-flow-limit"]
    R429b["<b>429 排队超时</b><br/>• rejected-ttl-expired"]
    R503c["<b>503 客户端断开</b><br/>• rejected-context-cancelled"]
    R503["<b>503 没有可用副本</b><br/>• rejected-no-endpoints"]
    RADM["<b>Admitter 拒绝</b><br/>• 多为 429 rejected-saturated"]
    EVICT["<b>429 evicted</b><br/>• 已消耗部分 GPU<br/>• 被高优先级挤出"]

    IN --> QOS
    QOS -- "是" --> RQOS
    QOS -- "否" --> SAT
    SAT -- "否：直接放行" --> LOC
    SAT -- "是" --> BAND
    BAND -- "是" --> R429a
    BAND -- "否" --> Q
    Q --> TTL
    Q -. "客户端断开" .-> R503c
    TTL -- "是" --> R429b
    TTL -- "否，轮到它" --> LOC
    LOC -- "是" --> R503
    LOC -- "否" --> ADM
    ADM -- "是" --> RADM
    ADM -- "否" --> EMPTY
    EMPTY -- "是" --> R503
    EMPTY -- "否" --> FWD
    FWD -. "在途被驱逐" .-> EVICT

    classDef rej fill:#fde2e1,stroke:#b3261e;
    classDef unavail fill:#ede7f6,stroke:#5e35b1;
    classDef ok fill:#e3f2e1,stroke:#2e7d32;
    classDef dec fill:#fff4d6,stroke:#b58900;
    class RQOS,R429a,R429b,RADM,EVICT rej;
    class R503,R503c unavail;
    class FWD ok;
    class QOS,SAT,BAND,TTL,LOC,ADM,EMPTY dec;
```

图里有一条分界线：所有 `rejected-*` 出口都在请求进入引擎之前，没有花 GPU；只有 `evicted` 发生在转发之后，已经花了 prefill 甚至部分 decode。每种原因的含义和处理办法见[《多租户与配额》](/multi-tenancy-and-token-quotas.html#4-被拒绝的原因与状态码)。外层认证层的 429（TPM / 并发 / RPM）不在图中——它在请求到达 EPP 之前就发生了。

图里的编号是 `Director.HandleRequest`（`pkg/epp/requestcontrol/director.go`）的步骤：

| 步骤 | 做什么 |
|---|---|
| 1 | 解析 body，清掉客户端自带的、只该由路由器写的字段 |
| 2 | 按 `InferenceModelRewrite` 或 `x-llm-d-model-name-rewrite` 头改写模型名 |
| 3 | 按 `x-llm-d-inference-objective` 头查 `InferenceObjective`，取优先级，没有就是 0 |
| 4 | RequestHeader 插件：排队之前改优先级或直接拒绝，`qos-contract` 在这里 |
| 5 | 定 fairness ID（同优先级里按它公平地轮流） |
| 6 | Admit：flow control 在这里排队或拒绝 |
| 7 | Locate：池里当前就绪的 endpoint，一个都没有就返回 503 |
| 8 | Screener：对所有 profile 都生效的强制过滤，滤空也是 503 |
| 9 | DataProducer：备好 token 数、前缀匹配、在途负载 |
| 10 | Admitter：可拒绝，如 `latency-slo-admitter` |
| 11 | Schedule：每个 profile 跑一遍过滤、打分、取最高 |
| 12 | 写 `x-gateway-destination-endpoint`；PD 分离再写 prefill 的头 |
| 13 | 把可能改写过的 body 序列化回去 |

Table: EPP 处理一个请求的 13 步

### 7. 插件速查

插件类型名是配置文件里 `type:` 的值，全部来自 `pkg/epp/framework/plugins/` 下各插件源码的常量，稳定级别以 `cmd/epp/runner/runner.go` 的注册为准，分 Stable、Beta、Alpha 三级。配置里只要出现 Alpha 插件，EPP 就必须带 `--allow-experimental-plugins` 启动，否则拒绝启动。下表给 Alpha 的加了标记，picker、`single-profile-handler`、`label-selector-filter`、`fcfs-ordering-policy`、`global-strict-fairness-policy` 是 Stable，其余是 Beta。

| 槽位 | 类型名 | 做什么 |
|---|---|---|
| filter | `prefix-cache-affinity-filter` | 概率性地把候选缩到"有前缀命中"的 sticky 子集<br/>TTFT 惩罚超过 `maxTTFTPenaltyMs` 时打破亲和<br/>`explorationProbability` 控制探索 |
| filter | `utilization-filter`（Alpha） | 按 `active-requests` / `running-requests` / `waiting-queue` / `kv-cache-utilization` 的 `maxValue` 丢掉过载副本；`fallbackOnEmpty` |
| filter | `decode-filter` / `prefill-filter` / `encode-filter` | 按 `llm-d.ai/role` 标签选角色 Pod（PD 分离） |
| filter | `label-selector-filter` | 通用的标签选择器 |
| filter | `session-affinity-filter`（Alpha） | 按会话头（默认 `x-session-token`）亲和 |
| scorer | `prefix-cache-scorer` | 按前缀命中比例（可加绝对长度项，`matchLengthWeight`）打分；命中数据来自近似还是精确的 producer，由 `prefixMatchInfoProducerName` 指定 |
| scorer | `queue-scorer` | 队列最短得 1，最长得 0，线性 |
| scorer | `kv-cache-utilization-scorer` | `1 − kvCacheUsagePercent` |
| scorer | `token-load-scorer` | 按 EPP 自己记的在途 token 负载打分 |
| scorer | `load-aware-scorer`、`active-request-scorer`、`running-requests-size-scorer` | 其他负载维度 |
| scorer | `lora-affinity-scorer` | 目标 LoRA 正在用 1.0 / 有空位 0.8 / 满了 0.0 |
| scorer | `latency-scorer` | 配合 `predicted-latency-producer` 按预测 TTFT/TPOT 打分 |
| scorer | `session-affinity-scorer`、`topology-affinity-scorer`、`header-label-affinity-scorer`（都是 Alpha） | 其他亲和 |
| picker | `max-score-picker`（默认）、`weighted-random-picker`、`random-picker` | 取最高分 / 按分数加权随机 / 随机 |
| profile handler | `single-profile-handler`（默认）、`disagg-profile-handler`、`header-profile-handler`（Alpha） | 编排 profile |
| decider | `prefix-based-pd-decider`、`always-disagg-pd-decider`、`always-disagg-multimodal-decider` | 决定这个请求是否走 prefill 分离 |
| data producer | `approx-prefix-cache-producer`、`precise-prefix-cache-producer`、`token-producer`、`inflight-load-producer`、`session-id-producer`、`predicted-latency-producer` | 为 scorer / filter 准备每请求数据 |
| request header | `qos-contract`（Alpha） | 排队之前按租户合约降档或拒绝，见[《多租户与配额》](/multi-tenancy-and-token-quotas.html#2-qos-contract超出约定的降档或拒绝) |
| flow control：排队顺序 | `fcfs-ordering-policy`、`edf-ordering-policy`、`slo-deadline-ordering-policy` | 同一条流里先出哪个请求 |
| flow control：流间公平 | `global-strict-fairness-policy`、`round-robin-fairness-policy`、`program-aware-fairness`、`weighted-fair-share-fairness-policy`（Alpha） | 同一个 band 里先服务哪条流 |
| flow control：饱和检测 | `utilization-detector`、`concurrency-detector` | 池满没满，要不要开始排队 |
| flow control：准入上限 | `static-usage-limit-policy`、`priority-holdback-policy`、`soft-reflective-ceiling-policy`（Alpha） | 每个优先级最多用到容量的多少 |
| 副本间同步 | `redis-syncer`、`p2p-syncer`（都是 Alpha） | 多个 EPP 副本共享在途负载和近似前缀，见[第七章第 1 节](#1-epp-多副本时哪些状态会对不上) |

Table: EPP 插件类型与实名清单

## 五、Dynamo 的路由器：把取舍写成一个公式

llm-d-router 把「前缀命中」和「负载」各打一个分再加权。[Dynamo](/choosing-a-serving-platform-kserve-llm-d-dynamo.html#四dynamo从入口管到扩缩容) 换了一种写法：两者都换算成 KV 块数，直接相加。

### 1. 成本公式

`--router-mode kv` 下，路由器给每个 worker 算一个成本，选**最小**的。成本的单位是 KV 块：

$$
\text{cost} = \underbrace{\max(0,\ \text{排队块} + \text{新 prompt 块} - \text{命中块})}_{\text{还要算多少 prefill}} + \underbrace{\text{在途 decode 块} + \text{新请求的块}}_{\text{decode 会有多挤}}
$$

第一项管首 token 延迟（TTFT，time to first token），第二项管 token 间延迟（ITL，inter-token latency）。两项都用块计数，所以能直接相加。下面是三个 prefill、decode 都做的 worker，同一个 10 块的请求：

![Dynamo 路由器按块数算成本：三个 worker 的例子](/img/in-post/model-gateway-replica-routing-and-canary-dynamo-routing-cost.svg)

**说明**：

- **W1** 命中最多，但前面排着 6 块 prefill，又有 14 块在途 decode，成本 8 + 24 = 32。
- **W2** 最空，但 10 块全要重算，成本 10 + 15 = 25。
- **W3** 命中一半、负载中等，成本 5 + 18 = 23，选它。
- 图里两项的比重是 1 : 1，命中一块抵一块，这是默认值。

要调系数，写一份策略文件，用 `--router-policy-config` 传给 Frontend：

```yaml title="router-policy.yaml：成本公式的两个主要系数"
worker_selection:
  aggregated:                      # 两段都做的 worker
    type: dynamo-default-cost-fn
    parameters:
      prefill_load_scale: 1.0      # 第一项的权重：大于 1 更照顾首 token，小于 1 更照顾 token 间隔
      overlap_score_credit: 1.0    # 命中一块抵几块：0 就是只看负载
```

PD 分离时改写 `prefill`、`decode` 两项，格式相同。网上常见的 `--router-prefill-load-scale`、`--router-kv-overlap-score-credit` 两个参数还能用，但已弃用。

**PD 分离时两次选择各用一半。**选 prefill 时不计在途 decode 块，只比第一项：同样的三个 worker，得到 8、10、5，选 W3。选 decode 时不计命中，也不计 prefill，只比第二项：24、15、18，选 W2。原因是 KV 反正要从 prefill 传过来，decode 上有没有前缀不重要。

### 2. 命中块从哪来

「命中块」从哪来，决定这个公式准不准：

| 配置 | 命中块怎么来 |
|---|---|
| `--router-mode kv`，worker 发 KV 事件 | 按事件维护的前缀索引，和引擎里的真实情况一致 |
| `--router-mode kv`，worker 不发事件 | 没有命中信息，只按负载选 |
| 再加 `--no-router-kv-events` | 路由器按「这段前缀我上次发给了谁」来猜 |

Table: 命中块的三种来源

第二行最容易踩到：Frontend 配对了，worker 漏了 `--kv-events-config`，服务不报错，只是缓存命中率上不去。

### 3. 接到推理网关后面

llm-d-router 不是唯一能接在 `InferencePool` 后面的 EPP。Dynamo 平时用自带的 Frontend 当入口，不需要 Gateway API；要接到已有的网关后面时，它把同一个路由器做成 EPP，按同样的 `ext_proc` 协议回答「发给哪个 Pod」。

做法是在 `DynamoGraphDeployment` 里改两处：加一个 `type: epp` 的组件，再给每组 worker 配一个不选副本、只转发的 Frontend：

```yaml title="把 Dynamo 的路由器接到推理网关后面（只列和路由有关的字段）"
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: llama-70b
spec:
  components:
  - name: Epp
    type: epp                              # 一个 DGD 最多一个
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.8.0   # EPP 打包在 Frontend 镜像里
          env:
          - { name: DYN_MODEL_NAME, value: meta-llama/Llama-3.3-70B-Instruct }
          - { name: DYN_KV_CACHE_BLOCK_SIZE, value: "16" }        # 必须等于引擎的 --block-size
          envFrom:
          - secretRef: { name: hf-token-secret }
  - name: decode
    type: decode
    frontendSidecar: sidecar-frontend      # 指明哪个容器接网关来的流量
    podTemplate:
      spec:
        containers:
        - name: main                       # dynamo.vllm 的参数照旧，这里略
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
        - name: sidecar-frontend
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
          args: ["-m", "dynamo.frontend", "--router-mode", "direct"]   # 按 EPP 的选择转发
          envFrom:
          - secretRef: { name: hf-token-secret }
  # prefill 组件同样加 frontendSidecar
```

operator 随后生成名为 `llama-70b-pool` 的 `InferencePool` 和 EPP 的 Service，`HTTPRoute` 的 `backendRefs` 指向这个 pool 就接通了。PD 分离时选两个 Pod 的办法和 llm-d 相同：网关只认 `x-gateway-destination-endpoint`，prefill 选了谁放在另一个头 `x-dynamo-prefill-instance-id` 里，由 sidecar 去读。

### 4. 和 llm-d-router 对比

两种 EPP 的差别在选副本的规则和状态怎样恢复：

| 对比项 | llm-d-router | Dynamo 的 EPP |
|---|---|---|
| 规则的形式 | filter、scorer、picker 组成的插件链，写在 `EndpointPickerConfig` 里 | 一个成本公式，系数可调 |
| 怎样选 | 各 scorer 归一到 0–1，加权求和，取**最高**分 | 「要算的 prefill 块 + decode 块」，取**最低**成本 |
| 加一条自己的规则 | 写一个插件 | 改系数；换公式要自己写 Rust 代码、重新编译 |
| 优先级、公平排队 | `InferenceObjective` 定优先级，flow control 按租户排队 | 策略文件里的 `policy_classes`：每类一个队列，按 `quantum` 的比例出队；请求用 `x-dynamo-meta-policy-class` 头选类 |
| 新起一个副本时的精确前缀索引 | 只有引擎缓冲里最近的事件，更早的缺失 | 先向每个 worker 要一份完整快照，再接着听事件 |
| 能配哪些模型服务器 | 按约定暴露指标的 vLLM、SGLang 等 | 只能配 Dynamo 的 worker |

Table: llm-d-router 与 Dynamo EPP 的对比

精确索引在新副本上怎样恢复，是两者差得最多的一处。[第七章第 1 节](#1-epp-多副本时哪些状态会对不上)的例子放到 Dynamo 里：10:00 新起的副本 Y 会先从 r1 拿到完整的前缀索引，9:00 写入的 system prompt 也在里面，所以 X 和 Y 的判断一致。代价是每个 worker 都要多维护一份自己的索引，这也是它只能配 Dynamo worker 的原因之一。

**用之前要知道**：

- **只能有一处选 worker。**接了 EPP，sidecar 必须是 `direct` 模式，否则 Frontend 会把 EPP 的选择再改一遍。
- **EPP 挂了，请求会失败**：operator 生成的 pool 不写 `failureMode`，按 API 的默认值就是 `FailClose`。
- **没有 Gateway API 的需求就别加这一层。**Dynamo 官方建议直接用 Frontend 路由，少一跳，也少一套组件。
- **给原版 vLLM 单独配 Dynamo 的 EPP** 还是实验功能，没有随正式版发布。

[《多租户与配额》](/multi-tenancy-and-token-quotas.html)里的优先级和公平排队以 llm-d-router 为准。换成 Dynamo 的 EPP 时，`InferenceObjective` 和公平 ID 这两个头不起作用，要改成把每个租户映射到一个 `policy_class`。例如两类的 `quantum` 设成 750 和 250，都在排队时，按未命中缓存的输入 token 计，两类的出队量是 3 : 1。

## 六、版本灰度与 LoRA 路由

同一个模型名后面有两个版本时，先要决定这个请求去哪个版本。分流发生在哪一层，决定了缓存会不会被打散：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：两层灰度的落点：HTTPRoute 在池间分流会换 EPP 与前缀索引，InferenceModelRewrite 在池内分流不跨缓存边界
flowchart TB
    REQ["<b>请求</b><br/>• model=llama-70b 或 support-assistant<br/>• IPP 都映射到基础模型名 llama-70b"]
    subgraph route["HTTPRoute llama-70b —— 池间灰度（跨缓存边界）"]
        R1["<b>rule 1</b><br/>匹配 header x-canary=fp8<br/>或认证层注入的 x-tenant-tier=internal"]
        R2["<b>rule 2：无 header 条件</b><br/>weight 90 / 10，按请求随机"]
    end
    subgraph poolA["InferencePool llama-70b-bf16 —— 独立 EPP 与前缀索引"]
        EPPA["EPP-bf16"]
        subgraph rw["InferenceModelRewrite support-assistant —— 池内灰度"]
            V1["→ support-assistant-v1（90）"]
            V2["→ support-assistant-v2（10）"]
        end
        PA["<b>bf16 Pod × 3</b><br/>共用基础权重，KV 按 adapter 分开"]
    end
    subgraph poolB["InferencePool llama-70b-fp8 —— 独立 EPP 与前缀索引"]
        EPPB["EPP-fp8"]
        PB["fp8 Pod × 1"]
    end

    REQ --> R1
    REQ --> R2
    R1 -- "100" --> EPPB
    R2 -- "90" --> EPPA
    R2 -- "10" --> EPPB
    EPPA -- "model=support-assistant 时" --> V1
    EPPA -- "model=support-assistant 时" --> V2
    V1 --> PA
    V2 --> PA
    EPPB --> PB

    classDef pool fill:#e8f0fe,stroke:#1a56db;
    classDef canary fill:#fff4d6,stroke:#b58900;
    class EPPA,EPPB,PA,PB pool;
    class R1,R2,V1,V2 canary;
```

**说明**：

- **rule 2 按权重随机分**：跨过 `HTTPRoute` 就换了一个 EPP 和一套前缀索引，对多轮会话来说，10% 分流就是 10% 的全量 prefill（第 1 节）。
- **rule 1 按 header 定向**：分流的粒度是用户，同一个用户始终在一个池里（第 2 节）。
- **`InferenceModelRewrite` 在池内分**：两版 adapter 共用基础权重和同一个 EPP，但前缀缓存按 adapter 分开，换版本仍要重新 prefill（第 3 节）。

### 1. 池间按权重：`HTTPRoute`

BF16 与 FP8 是两组不同的 Pod（不同镜像参数或不同权重文件），各自一个 `InferencePool`、各自一个 EPP。灰度用 Gateway API 的标准权重（llm-d `guides/rollouts/blue-green-update.md`；GIE conformance `gateway_weighted_two_pools` 验证 70/30）：

```yaml title="池间灰度：HTTPRoute 权重"
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: llama-70b
  namespace: serve
spec:
  parentRefs:
    - name: inference-gateway
      namespace: gateway-system
  rules:
    - matches:
        - headers:
            - name: X-Gateway-Base-Model-Name
              value: llama-70b
      backendRefs:
        - group: inference.networking.k8s.io
          kind: InferencePool
          name: llama-70b-bf16
          weight: 90
        - group: inference.networking.k8s.io
          kind: InferencePool
          name: llama-70b-fp8
          weight: 10
```

回滚是把 `weight` 改回 100 / 0，生效时间是网关配置下发的秒级；旧池保留到确认稳定再删。

**权重是按请求随机的，两个池的缓存互不相通。**一个多轮对话的第 5 轮有 10% 的概率被分到 FP8 池，那里没有它的缓存，要全量 prefill；第 6 轮又回到 BF16 池。比例越接近 50%，这样的来回越多。灰度期间可以接受这部分损失，用 `cached_tokens` 量出来；要避免它，就让分流的粒度从「请求」变成「会话」。

用 KServe 时不用手写这条 `HTTPRoute`：给两个 `LLMInferenceService` 写同一个 `route.group` 和各自的 `weight`，控制器会生成它（[《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html#7-两个版本按权重分流)）。

### 2. 按会话哈希与按 header 定向

`HTTPRoute` 自己不会按会话分流，它只会匹配 header。所以哈希由前面的认证层算，结果写进一个头：

```text title="认证层：同一个会话永远得到同一个结果"
桶 = hash(会话 ID，没有就用用户 ID) mod 100
桶 < 10  → 注入 x-canary: fp8        # 10% 的会话去新版本
其余     → 不注入
```

`HTTPRoute` 里加一条匹配这个头的 rule，权重 100 指向 FP8 池；原来那条不带 header 的 rule 全部指向 BF16 池：

```yaml title="按会话定向：HTTPRoute 的两条 rule"
  rules:
    - matches:
        - headers:
            - { name: X-Gateway-Base-Model-Name, value: llama-70b }
            - { name: x-canary, value: fp8 }
      backendRefs:
        - { group: inference.networking.k8s.io, kind: InferencePool, name: llama-70b-fp8 }
    - matches:
        - headers:
            - { name: X-Gateway-Base-Model-Name, value: llama-70b }
      backendRefs:
        - { group: inference.networking.k8s.io, kind: InferencePool, name: llama-70b-bf16 }
```

**说明**：

- **顺序不重要**：Gateway API 规定匹配条件更具体的 rule 优先，带 `x-canary` 的先命中。
- **扩大比例时，老会话不动**：阈值从 10 调到 30，原来在 0–9 的会话仍在新版本，只有 10–29 的会话换一次、重算一次前缀。
- **客户端自带的 `x-canary` 要先剥掉**，否则谁都能把自己送进新版本。
- **内部员工先用、某个租户固定用 FP8**，也是同一条 rule：由认证层按身份注入这个头。
- **回滚是把阈值改成 0**，或者删掉第一条 rule。

灰度期间要看的指标必须分版本：分池的 TTFT / TPOT 分位数、`cached_tokens` 比例，以及按 `target_model_name` 分的错误率。FP8 版本的质量变差，表现往往是用户重试变多，不是错误码，所以还要看同一个 fairness ID 的请求率有没有异常上升。多少样本才能下结论、什么时候放量或退回，见[《模型评测与发布》](/model-evaluation-and-release.html)。

### 3. 池内改写模型名：`InferenceModelRewrite`

同一个池里、同一批引擎进程能服务多个模型名时（典型是一个基础模型 + 多个 LoRA），版本切换不需要动 Pod，用 llm-d-router 的 `InferenceModelRewrite`（`apix/v1alpha2/inferencemodelrewrite_types.go`，`llm-d.ai/v1alpha2`）：

```yaml title="池内灰度：InferenceModelRewrite"
apiVersion: llm-d.ai/v1alpha2
kind: InferenceModelRewrite
metadata:
  name: support-assistant
  namespace: serve
spec:
  poolRef:
    group: inference.networking.k8s.io
    kind: InferencePool
    name: llama-70b-bf16
  rules:
    - matches:
        - model:
            type: Exact
            value: support-assistant          # 客户端看到的稳定名字
      targets:
        - modelRewrite: support-assistant-v1  # 引擎里注册的 adapter 名
          weight: 90
        - modelRewrite: support-assistant-v2
          weight: 10
```

**说明**：

- **改写在 EPP 里做**，改写后的名字进入调度（按它查副本上有没有这个 adapter）和指标（`target_model_name` 标签）。
- **匹配顺序**：`rules[]` 里第一个匹配的生效；多个对象指向同一个池时，Exact 优先于不写 `matches` 的，再按创建时间。
- **回滚同样是改权重**，不用动 Pod。llm-d 的 `guides/rollouts/adapter-rollout.md` 用它做 90/10 到 100 的切换。
- **只适合 LoRA**：它要求同一个引擎进程能同时服务两个模型名，BF16 和 FP8 两套权重通常做不到。
- **两个 adapter 不能共用前缀缓存。**LoRA 改了注意力层的权重，同一段前缀算出的 KV 不同，vLLM 把 adapter 的名字和路径放进每个 KV block 的哈希（`vllm/v1/core/kv_cache_utils.py` 的 `_gen_lora_extra_hash_keys`）。切到 v2 的会话，第一次要重新算整段 prefill，所以同一个会话也应该固定在一个版本上。

### 4. LoRA：加载与按 adapter 选副本

vLLM v0.35.0 有三种办法装上一个 adapter：

| 办法 | 怎么开 | 适合 |
|---|---|---|
| 启动时列出 | `--enable-lora --max-loras N --lora-modules name=path` | adapter 固定、数量少 |
| 运行时调接口 | `POST /v1/load_lora_adapter`、`/v1/unload_lora_adapter`，要设环境变量 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` | 由平台决定何时装卸 |
| 收到请求时自动找 | `VLLM_PLUGINS=lora_filesystem_resolver` 加 `VLLM_LORA_RESOLVER_CACHE_DIR=/adapters`，按模型名到目录里找 | adapter 多、经常增加；llm-d 的 guide 用这种 |

Table: vLLM 加载 LoRA adapter 的三种办法

`--max-loras` 限制同时驻留 GPU 的 adapter 数，超过就要换出。

网关这一层要选两次：

1. **选池**：adapter 名经 IPP 的 `adapters` 列表映射到基础模型的池（[第三章第 5 节](#5-模型名怎样变成路由键)）。
2. **选副本**：`lora-affinity-scorer` 读 `vllm:lora_requests_info`，正在用这个 adapter 的得 1.0，没有但还有空位的得 0.8，满了的得 0。

`lora-affinity-scorer` 的权重怎样定，要看 adapter 有多少：

- **几个 adapter**：都能常驻，给 1 就够，本文的配置就是这样。
- **几十个 adapter**：要高于负载类的打分器。换入一个 adapter 要从磁盘读几百 MB、占显存，通常比多排几个请求贵。
- **不要压过 `prefix-cache-scorer`**：同一个租户的请求既用同一个 adapter，又共享 system prompt，两者往往指向同一个副本；冲突时，前缀命中省的是 prefill，更直接。

> [!NOTE] 源码里还有一档 0.6
>
> 它给「等待加载」的 adapter，用现在的 vLLM 走不到：等待中的 adapter 已经算进正在用的那一档。llm-d-router 的文档也写明这个算法偏向 vLLM 当前的实现（`docs/plugin-metric-protocol.md`）。

## 七、网关自己的高可用与容量

### 1. EPP 多副本时，哪些状态会对不上

普通网关是无状态的，加副本就能扩。EPP 不是：前缀索引、在途负载、排队的请求都在它的进程内存里。

![一个请求沿途留下的状态：各存在哪个进程、活多久](/img/in-post/model-gateway-replica-routing-and-canary-state-locations.svg)

跑多个副本有两种方式（`docs/operations.md`）：

- **Active-Passive**：只有一个副本接流量，其余待命。加副本不加吞吐，换来的是故障切换。可以让 Envoy 按优先级切换（Standalone 的 Service 模式，文档推荐），也可以用 leader election（`--ha-enable-leader-election`），后者切换要 10～30 秒。
- **Active-Active**：每个副本都接流量，吞吐近线性（1、2、3、4 副本约 1.0x、2.0x、2.7x、3.5x），代价是每个副本只看到自己处理过的请求。

Active-Active 能不能用，要逐份状态看：

| 状态 | 各副本独立时 | 配置 syncer 后（Alpha） |
|---|---|---|
| 在途负载 | 只算自己派出去的；按在途数判断饱和时，N 个副本最多放行 N 倍 | 同步，最终一致 |
| 近似前缀索引 | 只知道自己路由过的，命中率明显下降 | 同步每个端点最近的一段 |
| 精确前缀索引 | 各自订阅；晚启动的副本缺旧条目 | 不同步，要靠引擎侧的快照 |
| flow control 的队列与公平记账 | 优先级和公平只在本副本的流量里成立 | 不同步 |
| `qos-contract` 的并发与日预算 | 每副本一份，限额要除以 N | 不同步 |

Table: EPP 多副本时，每份状态会怎样

syncer 有两种，都写在 `dataLayer.crossReplica.syncerPluginRef`：`redis-syncer` 经一个外部 Redis（≥ 7.4）交换，`p2p-syncer` 让副本之间用 gRPC 直接交换，不用另起服务，要配 `k8s-peer-discovery`。两者的连接都不加密，只能放在可信网络里。

**例子**：精确索引为什么会缺条目？

![晚启动的 EPP 副本为什么缺条目](/img/in-post/model-gateway-replica-routing-and-canary-late-start-index.svg)

所有请求共用一段 system prompt，它的 KV 块在 9:00 写进 r1，此后一直命中。EPP 副本 X 从 9:00 起就在，索引里有这些块。10:00 新起一个副本 Y：

1. Y 订阅 r1 的事件，并请引擎重放缓冲。vLLM 的缓冲只留最近 10,000 批事件，9:00 的那一批已经被挤掉；
2. 之后的请求继续命中这段前缀，命中不产生新事件，Y 还是不知道它在 r1 上；
3. r1 又写入接在它后面的新块。Y 收到事件，却找不到父块，只好丢弃。

于是 X 认为 r1 有整段前缀，Y 认为 r1 什么都没有，直到引擎把旧块淘汰、重新写入一次才恢复一致。补救办法是启动时先要一份完整快照（`snapshotSocketPort`），它依赖的引擎功能还没有进入 vLLM 的正式版本。

llm-d v1.1.0 的 `guides/precise-prefix-cache-routing` 因此写明精确索引不是 HA 安全的，只跑一个副本；PD 分离的 guide 也是 `replicas: 1`。结论：**按"一个池一个活跃 EPP"来规划，要高可用就用 Active-Passive**（切换要等新的 leader 选出来，这段时间配 `FailClose` 就是全部失败，要在「中断」和「暂时不按状态选副本」之间选一个），把单个 EPP 的容量作为池的容量上限之一（第 2 节）。用近似前缀、不依赖 flow control 的池，可以试 Active-Active 加 syncer。

> [!NOTE] 怎样判断一份进程内的状态能不能多副本
>
> 看两条是否都成立：各副本订阅同一个事件流；启动时先拿到一份完整的快照。近似索引不满足第一条，精确索引不满足第二条。

### 2. Envoy 与 EPP 要多少资源

LLM 流量对网关的压力与普通 API 不同：连接**长**（一个流式响应几十秒到几分钟）、并发**高**（在途请求数 = 所有副本的 running + waiting 之和）、每连接**有状态**（ext_proc 的 gRPC 流在整个请求期间保持打开）。llm-d-router `docs/operations.md` 给了一组实测参考（Standalone 模式，`llm-d-simulator` 模拟 Qwen3-8B，非本文实测）：

| 组件 | 负载 | CPU | 内存 |
|---|---|---|---|
| Envoy | 10 req/s，100k 输入 / 1k 输出 | 1.2 核 | 1.3 GiB |
| Envoy | 100 req/s，100k / 1k | 7.3 核 | < 1.4 GiB |
| Envoy | 892 req/s，10k / 1k | 8.8 核 | 1.4 GiB |
| EPP | 每 1 req/s 的大 agentic 请求 | 0.5～1.0 核 | — |
| EPP | 50～100 req/s，1k 输出 | — | 4～6 GiB |
| EPP | 5k 输出 | — | 20+ GiB |
| EPP 空闲 | 100 个模型服务 Pod | ≈ 7.5 核（指标抓取） | — |

Table: 网关与 EPP 的容量参考

几个可操作的结论：

- Envoy 的 CPU 与请求率线性、内存基本不变；
- EPP 的内存与**在途请求数 × 输出长度**成正比（每个在途请求的状态留在内存里直到流结束），flow control 打开后排队的请求体也在内存里（按 `maxBytes` 预算）；
- EPP 的空闲 CPU 与 Pod 数成正比（每个 Pod 每 50 ms 一次抓取）；
- 近似前缀匹配的 `maxPrefixTokensToMatch` 直接影响 EPP CPU。

所以一个 100 副本的池配一个 EPP 时，EPP 自己就是一个 8～32 核、几十 GiB 的工作负载（`docs/operations.md` 的 Helm 示例给 EPP `cpu: "32"`），要按上一节的限制规划。

### 3. 网关滚动升级

网关层的高可用与普通 Gateway 一样（多副本 + LB），但要注意两点：

1. `HTTPRoute.timeouts.request` 要关掉或设到分钟级，否则长流被网关切断；
2. 网关滚动升级时在途的流式连接会断，客户端要能重试，账单要按[断开的规则](/multi-tenancy-and-token-quotas.html#3-流式响应用量从哪来)处理。

### 4. 多集群还在早期

跨集群有两条路线，都还不能直接用在生产上：

- **GIE 的 `InferencePoolImport`**（alpha）：把别的集群导出的池，以同名对象的形式放进本集群，`HTTPRoute` 指向它就行。它没有 `spec`，只有 `status`，由控制器创建，不是用户写的。
- **llm-d-router 的 `multicluster-*` 插件**：把候选从 Pod 换成集群，抓每个集群的汇总指标打分，先选集群，再由集群内的 EPP 选 Pod。

两者不冲突：一个管怎样表达对象，一个管选谁。

> [!NOTE] `InferencePoolImport` 的提案写到哪了
>
> 导出侧在 `docs/proposals/1374-multi-cluster-inference/README.md`，状态是 Draft：在 `InferencePool` 上加注解 `inference.networking.x-k8s.io/export: ClusterSet`，由实现把它镜像到各成员集群。数据路径有两种：**Endpoint Mode** 由导入集群的网关直接路由到导出池的 EPP 选出的 Pod，要求跨集群 Pod 网络可达；**Parent Mode** 路由到导出池的 Gateway，要求 Gateway 之间可达。选哪个导出池由实现决定。conformance 不覆盖它，v1.6.2 的仓库里也没有参考实现。

生产上跨集群的 LLM 路由今天仍靠上层 DNS 或全局 LB 做粗粒度分发，每个集群内部再用本篇的机制。

## 八、部署并验证

### 1. 按依赖顺序装

前面的 YAML 都放在 `mini-platform/gateway/` 下。要跑起来，按这个顺序准备：

1. **模型服务**：[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html#1-完整的-scaledobject)里由 KEDA 扩缩的 `vllm-70b`，命名空间 `serve`，端口 8000。Pod 模板带 `app: vllm-llama-70b`、`variant: bf16` 两个标签，`InferencePool` 靠它们选 Pod；引擎开 `--enable-prefix-caching`。
2. **CRD**：GIE 的 `kubectl apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/manifests.yaml`，llm-d-router 的 `https://github.com/llm-d/llm-d-router/releases/download/v1.1.0/manifests.yaml`。
3. **网关**：任选一家支持 GIE 的实现（llm-d 的 `docs/infrastructure/gateway/` 有安装步骤）。
4. **IPP**：把请求体里的 `model` 提成 `X-Gateway-Base-Model-Name` 头。只有一个模型时可以不装，同时删掉 `HTTPRoute` 里那条 `headers` 匹配。
5. **EPP**：Deployment 加 Service，用 llm-d 的 router Helm chart 或手写。挂载 `epp-config.yaml`，`--config-file` 指向它，`--pool-name llama-70b-bf16`；配置里有 Alpha 插件，所以加 `--allow-experimental-plugins`。
6. **`inferencepool.yaml` 与 `httproute.yaml`**。
7. **对照用的轮询入口**：一个普通 `Service` 指向同一组 Pod，再加一条 `HTTPRoute`，path 是 `/rr/v1`，用 `URLRewrite` 的 `ReplacePrefixMatch: /v1` 把前缀改回来，否则 vLLM 收到 `/rr/v1/…` 会返回 404。

### 2. 用 ttft-compare.py 对比两条入口

脚本模拟 N 个多轮对话（每个对话一个固定的长 system prompt + 逐轮追加的历史），把形状相同、内容不同的请求序列分别打到轮询入口和 InferencePool 入口，流式接收，记录每个请求的 TTFT（发出请求到收到第一个带 `content` 的 SSE chunk），输出两侧的 p50 / p90 / p99 与均值；同时从 `usage` 里读 `prompt_tokens_details.cached_tokens` 算命中率。只用标准库。

```python title="gateway/ttft-compare.py：轮询与 EPP 的 TTFT 对比"
#!/usr/bin/env python3
"""mini-platform/gateway/ttft-compare.py

对比"轮询 Service"与"InferencePool + EPP"两条入口下，前缀共享负载的 TTFT 分布。
只依赖标准库；流式接收 SSE；TTFT = 发出请求到第一个带 content 的 chunk。
"""
import argparse
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request

SYSTEM_PROMPT_WORDS = 1500   # 每个词约 3 个 token，共约 4.4k token，制造可命中的长前缀
TURN_WORDS = 120             # 每轮用户消息长度

def make_system_prompt(conv_id: int) -> str:
    rnd = random.Random(conv_id)
    words = [f"policy{rnd.randint(0, 9999)}" for _ in range(SYSTEM_PROMPT_WORDS)]
    return f"You are assistant #{conv_id}. Follow these rules: " + " ".join(words)

def make_turn(conv_id: int, turn: int) -> str:
    rnd = random.Random(conv_id * 1000 + turn)
    return " ".join(f"q{rnd.randint(0, 9999)}" for _ in range(TURN_WORDS))

def stream_request(base_url: str, model: str, messages, api_key: str, max_tokens: int, timeout: float):
    """返回 (ttft_seconds, cached_tokens, prompt_tokens, error)。"""
    body = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},   # 流式必须显式要 usage
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    cached = prompt = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ttft is None:
                    for ch in obj.get("choices") or []:
                        if (ch.get("delta") or {}).get("content"):
                            ttft = time.perf_counter() - t0
                            break
                usage = obj.get("usage")
                if usage:
                    prompt = usage.get("prompt_tokens", 0) or 0
                    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return None, 0, 0, str(e)
    return ttft, cached, prompt, None

def run_side(name: str, base_url: str, args, schedule):
    """schedule: [(conv_id, turn)]，按顺序、以 args.concurrency 并发发出。"""
    results = []
    lock = threading.Lock()
    histories = {}
    idx = {"i": 0}

    def worker():
        while True:
            with lock:
                if idx["i"] >= len(schedule):
                    return
                conv, turn = schedule[idx["i"]]
                idx["i"] += 1
                hist = histories.setdefault(conv, [{"role": "system", "content": make_system_prompt(conv)}])
                messages = hist + [{"role": "user", "content": make_turn(conv, turn)}]
            ttft, cached, prompt, err = stream_request(base_url, args.model, messages, args.api_key,
                                                       args.max_tokens, args.timeout)
            with lock:
                # 追加历史（用固定占位回复，避免不同侧的回复不同导致前缀分叉）
                hist.append({"role": "user", "content": make_turn(conv, turn)})
                hist.append({"role": "assistant", "content": f"ack {conv}-{turn}"})
                results.append((ttft, cached, prompt, err))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ttfts = sorted(r[0] for r in results if r[0] is not None)
    errors = sum(1 for r in results if r[3])
    tot_prompt = sum(r[2] for r in results)
    tot_cached = sum(r[1] for r in results)

    def pct(p):
        if not ttfts:
            return float("nan")
        k = max(0, min(len(ttfts) - 1, int(round(p / 100 * (len(ttfts) - 1)))))
        return ttfts[k]

    print(f"[{name}] n={len(results)} errors={errors} "
          f"ttft_ms p50={pct(50)*1e3:7.1f} p90={pct(90)*1e3:7.1f} p99={pct(99)*1e3:7.1f} "
          f"mean={statistics.fmean(ttfts)*1e3 if ttfts else float('nan'):7.1f} "
          f"cache_hit={tot_cached}/{tot_prompt} ({(tot_cached / tot_prompt * 100) if tot_prompt else 0:.1f}%)")
    return ttfts

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rr-url", required=True, help="轮询 Service 入口，如 http://gw.example/rr")
    p.add_argument("--pool-url", required=True, help="InferencePool 入口，如 http://gw.example")
    p.add_argument("--model", default="llama-70b")
    p.add_argument("--api-key", default="sk-tenant-a")
    p.add_argument("--conversations", type=int, default=64)
    p.add_argument("--turns", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    # 同一份调度表：turn 0 全部先发（预热缓存），之后各轮交错，模拟多用户并发多轮
    rnd = random.Random(args.seed)
    schedule = [(c, 0) for c in range(args.conversations)]
    later = [(c, t) for t in range(1, args.turns) for c in range(args.conversations)]
    rnd.shuffle(later)
    schedule += later

    print(f"conversations={args.conversations} turns={args.turns} concurrency={args.concurrency} "
          f"requests/side={len(schedule)}")
    run_side("round-robin ", args.rr_url, args, list(schedule))
    # 两侧打的是同一组 Pod：第二侧换一批对话编号，内容不同、长度相同，避免命中第一侧留下的缓存
    run_side("inferencepool", args.pool_url, args, [(c + args.conversations, t) for c, t in schedule])

if __name__ == "__main__":
    main()
```

```bash title="运行 ttft-compare.py"
python3 -m py_compile mini-platform/gateway/ttft-compare.py
python3 mini-platform/gateway/ttft-compare.py \
  --rr-url http://gw.example.internal/rr --pool-url http://gw.example.internal \
  --conversations 64 --turns 6 --concurrency 16
```

**预期看到什么**（定性；具体数字取决于模型、硬件与 `--conversations` 相对每副本 KV 容量的比例）：

- **第 0 轮**：两侧都是冷启动，TTFT 相近。
- **第 1 轮起**：InferencePool 一侧的 `cache_hit` 比例应显著高于轮询侧（按默认参数模拟，6 轮合计按 token 算是轮询约 42%、InferencePool 约 80%；对话数超过每副本容量时轮询侧还会更低），要整段重算的请求明显变少，p50 TTFT 随之下降，p99 的差距更大——轮询侧的 p99 里混着送到 KV 最满的那个副本的请求。
- **对话太多时差距缩小**：把 `--conversations` 调到远超 4 个副本总容量（例如 512），两侧的命中率都会掉下来，差距缩小：这是"前缀亲和的收益取决于工作集是否放得进缓存"的直接演示。
- **压到饱和**：把 `--concurrency` 调高到让某个副本饱和，然后对比两侧的错误数与 p99：InferencePool 一侧在 `utilization-filter` 与 flow control 的作用下，请求先在 EPP 里排队，队列满了或等满 60 秒才返回 429（带 `x-llm-d-request-dropped-reason`）。本文的配置要并发超过 4 × 128 才算饱和，只开几十个并发看不到。

两个租户的配额和 3 : 1 怎样验证，见[《多租户与配额》](/multi-tenancy-and-token-quotas.html#2-在-mini-platform-里验证)。

## 九、代价与边界

### 1. 每个机制要付什么

| 机制 | 换来什么 | 代价 |
|---|---|---|
| `InferencePool` + EPP | 每个请求按副本状态选目标 | 每个请求多一次 gRPC 往返，直接算进 TTFT<br/>EPP 是新的单点与容量上限<br/>`FailClose` 下 EPP 挂了流量全断 |
| 近似前缀索引 | 同一前缀去同一副本，引擎不用配合 | 会猜错；EPP 多副本时各记各的 |
| 精确前缀索引 | 命中率不靠猜 | 每个 Pod 一条订阅、全局索引、一致的分词与块大小<br/>晚启动的副本缺条目 |
| 过载过滤与负载打分 | 不把请求送到满的副本 | 依赖 50 ms 一次的指标抓取，有滞后；阈值要按模型与硬件调 |
| 池间分流 | 两套权重各跑各的，秒级回滚 | 按权重分会打散前缀缓存；按会话分要认证层配合 |
| 池内改写模型名 | 换 LoRA 版本不动 Pod | 只适合同一引擎能服务的两个版本 |
| 按 adapter 选副本 | 少换入换出 | 算法偏向 vLLM 的实现；权重要和前缀亲和一起调 |

Table: 模型网关各机制的代价

### 2. 什么时候不该上这一层

- **单模型、单租户、副本数 ≤ 2**：轮询的损失有限，一个 `Service` 足够。EPP、Gateway 控制器、IPP 三个新组件的运维成本高于收益。
- **请求之间没有共享前缀**（每个请求都是独立的短 prompt）：前缀亲和是空操作，只剩负载感知；这时 `utilization-filter` + `queue-scorer` 的收益仍在，但可以先用 Standalone 模式跑 EPP，不引入 Gateway API。
- **对 TTFT 极端敏感且 EPP 无法与网关同节点部署**：ext_proc 的往返加在每个请求上；测量它（EPP 的 `llm_d_epp_scheduler_e2e_duration_seconds` 一类指标）再决定。
- **需要跨集群路由**：等 `InferencePoolImport` 出 beta，或用上层 LB。

本篇所有机制都建立在**引擎按 model server protocol 暴露指标和 OpenAI 接口**这个前提上。一个不给 `KVCacheUtilization` 的引擎，对应的打分器给所有副本同分，选择只由其余打分器决定；一个不实现 `usage` 的引擎，token 计费只剩 chunk 计数。完整清单在[第二章第 3 节](#3-引擎给了什么model-server-protocol)。

## 十、本文小结

回到核心问题：4 个副本，存着前缀的那个 KV 已经 95%，请求该发给谁；灰度时怎样不打散缓存。

- **轮询错在哪**：它不看 KV 满不满，也不看缓存在哪。64 个对话、每个 8k 上下文的例子里，前几轮约一半的请求要整段重算（0.5 s），前缀亲和降到几十毫秒。
- **路径**：`HTTPRoute` 选模型和版本，`InferencePool` 圈出一组 Pod，Envoy 经 ext_proc 问 EPP，EPP 用 `x-gateway-destination-endpoint` 头回答地址。
- **挑副本**：先过滤，再加权打分。例子里 r1 前缀全命中却因为 KV 0.95 被过滤，空闲的 r3 以 4.40 分胜出。
- **两种组合**：加权打分把每个因素摆在明面上；先亲和、再分负载，能避免相似请求堆在一个副本。不能混用。
- **前缀索引**：近似的靠猜，不用引擎配合；精确的靠事件，只跑一个活跃的 EPP。
- **Dynamo**：命中与负载都换算成块数，取成本最低；worker 不发 KV 事件时，只剩按负载选。
- **灰度**：池间按权重分会打散缓存，让认证层按会话哈希注入一个头就不会；LoRA 换版本在池内改写模型名，换到新版的会话仍要重算一次前缀。
- **容量**：Envoy 的 CPU 随请求率涨，EPP 的内存随在途请求数 × 输出长度涨。EPP 按「一个池一个活跃副本」规划。

**落地顺序**：

1. 先看 `vllm:kv_cache_usage_perc` 各副本齐不齐、命中率多少，确认真有问题。
2. 近似前缀索引加负载打分，一个活跃的 EPP，先跑起来。
3. 用 `ttft-compare.py` 对比两条入口，再调权重。
4. 命中率仍不够，再换精确索引。
5. 要灰度时，先让认证层能按会话注入头。

副本选好了，还没回答谁先谁后：两个团队同时打满这 4 个副本时，按什么规则排队、各能用多少，见[《多租户与配额》](/multi-tenancy-and-token-quotas.html)。

本文涉及的源码位置：

| 内容 | 位置 |
|---|---|
| `InferencePool` | `GIE api/v1/inferencepool_types.go`、`shared_types.go`（`inference.networking.k8s.io/v1`） |
| `InferencePoolImport` | `GIE apix/v1alpha1/inferencepoolimport_types.go`（`inference.networking.x-k8s.io/v1alpha1`） |
| EPP 协议、引擎指标协议 | `GIE docs/proposals/004-endpoint-picker-protocol/`（Implemented）、`003-model-server-protocol/` |
| 参考 EPP（只做轮询）与 conformance | `GIE pkg/lwepp/`、`conformance/`、`site-src/implementations/gateways.md` |
| body-based routing 与模型名重写的提案 | `GIE docs/proposals/1964-pluggable-bbr-framework`、`1816-inferenceomodelrewrite`、`1199-inferencemodel-api-evolution` |
| `EndpointPickerConfig` | `llm-d-router apix/config/v1/endpointpickerconfig_types.go`（`llm-d.ai/v1`） |
| `InferenceModelRewrite` | `llm-d-router apix/v1alpha2/inferencemodelrewrite_types.go`（`llm-d.ai/v1alpha2`） |
| 请求流水线与调度 | `llm-d-router pkg/epp/requestcontrol/director.go`<br/>`pkg/epp/scheduling/scheduler_profile.go`：`runFilterPlugins`、`runScorerPlugins`、`enforceScoreRange` |
| 插件 | `llm-d-router pkg/epp/framework/plugins/`；稳定级别在 `cmd/epp/runner/runner.go` |
| 前缀索引 | `llm-d-router requesthandling/dataproducer/approximateprefix/`、`preciseprefixcache/`<br/>`pkg/kvcache/indexer.go`、`pkg/kvevents/pool.go` |
| 副本间同步 | `llm-d-router pkg/epp/framework/plugins/datalayer/cross_plugin/` |
| PD sidecar | `llm-d-router pkg/sidecar/proxy/`、`pkg/sidecar/constants/constants.go`、`docs/disaggregation.md` |
| 控制头 | `llm-d-router pkg/epp/metadata/consts.go` |
| 部署与容量 | `llm-d-router docs/operations.md`、`docs/architecture.md`、`docs/coordinator_architecture.md` |
| llm-d 的配方 | `llm-d guides/`：`optimized-baseline`、`precise-prefix-cache-routing`、`multi-model-routing`、`rollouts` |
| Dynamo | `dynamo deploy/inference-gateway/ext-proc/src/`、`deploy/operator/internal/dynamo/epp/inference_pool.go`<br/>`examples/backends/vllm/deploy/gaie/disagg.yaml` |
| vLLM | `vllm/entrypoints/openai/chat_completion/protocol.py`、`entrypoints/common/cli_args.py`、`entrypoints/serve/lora/api_router.py`<br/>`vllm/v1/metrics/loggers.py`、`vllm/engine/arg_utils.py`（`kv_events_config`）、`vllm/envs.py` |
| KServe | `kserve pkg/apis/serving/v1alpha2/llm_inference_service_types.go`：`RouterSpec`、`SchedulerSpec` |

Table: 本文涉及的源码位置

## 十一、自测

1. 同一会话的第 2 个请求被轮询到另一个副本会发生什么？前缀亲和怎么解决、两种前缀信息来源差在哪？

   <details markdown="1"><summary>答案</summary>

   KV 不在那个副本上，整个 8K 前缀重 prefill，TTFT 从几十 ms 到 0.5 s 级；`prefix-cache-affinity-filter` / `scorer` 把请求送到前缀已缓存的副本。`approx` 由 EPP 记录自己路由过的前缀哈希（猜，副本淘汰了它不知道）；`precise` 由 vLLM 经 ZMQ 推 KV 事件（准，多一条数据通路）。

   </details>

2. GIE 的请求数据路径经过哪几个对象？EPP 用什么告诉网关选了哪个 Pod？

   <details markdown="1"><summary>答案</summary>

   Gateway → HTTPRoute（header 匹配模型名）→ InferencePool（selector 选 Pod、`endpointPickerRef` 指向 EPP）→ Envoy ext_proc 调 EPP → EPP 在 ext_proc 回复里设置请求头 `x-gateway-destination-endpoint`（PD 时再加 `x-llm-d-prefiller-host-port`）→ 网关按它转发。

   </details>

3. 第四章的打分例子里，如果 r1 的 KV 降到 0.85、排队降到 4，请求会去哪？（队列分在候选里重新归一：最长的 4 得 0，最短的 0 得 1）

   <details markdown="1"><summary>答案</summary>

   r1 通过过滤。它的分数是 3 × 1.0 + 2 × 0 + 2 × 0.15 + 1 × 1.0 = 4.30。r2 的队列分变成 0.25，总分 2.25 + 0.5 + 0.6 + 1 = 4.35。r3 仍是 2 + 1.6 + 0.8 = 4.40。还是去 r3，但三个只差 0.1；前缀权重稍微提高一点，请求就会去 r1。

   </details>

4. Dynamo 用 `--router-mode kv` 部署，两个 worker 都能做 prefill 和 decode。新请求 10 块：A 命中 9 块，排队 0 块，在途 decode 20 块；B 命中 0 块，排队 0 块，在途 decode 5 块。选谁？上线后缓存命中率一直很低，先查什么？

   <details markdown="1"><summary>答案</summary>

   A 的成本是 (0 + 10 − 9) + (20 + 10) = 31；B 是 (0 + 10 − 0) + (5 + 10) = 25，选 B：A 省下的 9 块 prefill 抵不过多出的 15 块 decode。命中率低先查 worker 有没有带 `--kv-events-config` 并打开 `enable_kv_cache_events`：没有事件时，`kv` 模式只按负载选，不会报错。

   </details>

5. FP8 版本按 `HTTPRoute` 权重分了 10%，上线后整体的 `cached_tokens` 比例明显下降。为什么？怎样改才能既灰度又不打散缓存？

   <details markdown="1"><summary>答案</summary>

   权重按请求随机分，同一个会话在两个池之间来回，每换一次就全量 prefill 一次。改成让认证层按会话 ID 哈希，落在前 10% 的注入一个头，`HTTPRoute` 按这个头定向；同一个会话始终在一个版本上，扩大比例时老会话也不动。

   </details>

6. `failureMode: FailClose` 对 InferencePool 意味着什么？EPP 挂了会怎样？反过来呢？

   <details markdown="1"><summary>答案</summary>

   EPP 不可用时网关拒绝请求（安全但不可用）；`FailOpen` 则由网关不经 EPP 直接转发（可用，但丢掉前缀亲和、负载感知、flow control 的优先级与公平，PD 路由也失效；认证层的租户配额不受影响）。默认取 `FailClose`，因为 FailOpen 会在流量最大、EPP 最可能过载的时候把轮询的问题原样带回来。

   </details>

[^q0]: 发给空闲的副本，而不是存着前缀的那个。KV 用到 95% 的副本会让新请求等到有 block 释放，EPP 先把它过滤掉，剩下的按前缀命中、队列、KV、LoRA 加权打分，取最高分；[第四章](#四epp-怎样挑副本)的例子里，没有前缀但完全空闲的 r3 以 4.40 分赢过命中 75% 的 r2（3.85 分）。热副本没有满的时候则相反：命中省下的 prefill 值得多排一会队，权重就是在调这个取舍。轮询做不到这些，因为它既看不到 KV，也不知道缓存在哪（[第二章](#二为什么轮询是错的)）。
[^q1]: 让同一个会话固定在一个版本上。`HTTPRoute` 的权重按请求随机分，会话在两个池之间来回，每次都要全量 prefill。做法是由认证层按会话 ID 哈希，落在灰度比例内的注入一个头，`HTTPRoute` 按这个头定向；调大比例时老会话不动，回滚是把比例改成 0。两个版本是同一基础模型的 LoRA 时，可以不分池，用 `InferenceModelRewrite` 在池内改写模型名，但两个 adapter 的缓存仍不共用，会话也要固定。详见[第六章](#六版本灰度与-lora-路由)。
