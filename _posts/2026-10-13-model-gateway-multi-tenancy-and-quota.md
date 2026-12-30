---
layout: post
series: model-serving-platform
title: "模型服务（02）：模型网关与多租户——路由、配额与灰度"
subtitle: "The Model Gateway: KV-Aware Routing, Multi-Tenancy, Quotas and Canaries"
tags: [Kubernetes, GPU, Gateway API, llm-d, Multi-Tenancy, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-10-13
---

> **更新 @2026-12-29**：llm-d-router v0.10.0 → v1.1.0、llm-d v0.9.0 → v1.1.0、GIE v1.6.1 → v1.6.2、vLLM v0.28.0 → v0.35.0、KServe v0.20.0 → v0.21.0。
> 变了的结论：EPP 有了按权重分配的公平策略（Alpha），「三倍」在排队时可以由它执行，外层 TPM 仍要保留；排队中客户端断开返回 503，不是 429；精确前缀索引多副本时不安全；`EndpointPickerConfig` 和 `InferenceObjective` 换到 `llm-d.ai/v1`。

> **更新 @2026-12-30**：第四章新增 Dynamo 1.8.0 的路由器怎样作为 EPP 接到推理网关后面，以及它和 llm-d-router 的差别。

[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)里，一个 70B 模型的副本由 KEDA 按负载扩缩，平时 2 个、高峰 6 个；本篇取 4 个副本在线的时刻。把它们暴露出去最省事的做法是一个 `Service` 加一个 Ingress：`kube-proxy` 在 4 个 Pod 之间轮询，客户端拿到一个 URL，`POST /v1/chat/completions`，完事。这套东西跑起来没有任何报错，但第一周的监控会出现一组反直觉的图形：

- 4 个副本的 `vllm:kv_cache_usage_perc` 长期不齐——一个在 95% 上下抖、两个在 60%、一个 30%；
- TTFT 的均值在 400 ms 上下，p99 却到了 6 s；
- `nvidia-smi` 看总算力只用了一半。

请求没有多到需要扩容，但排队真实地发生了，发生在那个 95% 的副本上，因为轮询不看它满不满。

第二周的问题来自另一头。两个团队共用这 4 个副本：A 是对外产品，B 是内部评测脚本。B 的脚本晚上跑批，一次发 2000 个并发，A 的用户在同一时刻打开对话框，等了 8 秒才看到第一个字。平台侧能拿出来的手段只有 Ingress 的按 IP 限速——按请求数限，B 的每个请求带着 30k token 的上下文，A 的每个请求只有 500 token，"每分钟 600 个请求"对两者的含义相差 60 倍。月底算账时同样的问题再来一遍：账单要按 token 计，但网关只记了请求数和字节数，流式响应中途被客户端掐断的那部分谁也说不清生成了多少。

第三周要上 FP8 版本做 A/B。同一个模型名后面要挂两组副本、按 10% 分流、出问题秒级回滚——传统微服务用 HTTPRoute 的权重就能做，但两组副本各有各的 prefix cache，分流的同时又要保证同一会话的多轮请求落在同一组、甚至同一个副本上，否则每次分流切换都是一次全量 prefill。

这三周的问题都发生在引擎之外、Serving 平台之上：**请求进入平台后的第一站**。传统 API 网关在这里做的是路由、鉴权、限流、灰度；模型网关要做同样的四件事，但每一件都被 LLM 请求的特性改写了——路由要看副本的 KV cache 状态而不只是健康检查，限流要按 token 而不是按请求，灰度要和缓存亲和共存，鉴权之后还要把租户身份变成排队优先级。本篇的核心问题是总纲给出的那一个：

> **两个租户共用一个 70B 模型的 4 个副本，A 租户的配额是 B 的三倍。当两者同时打满时，网关应该按什么规则决定哪个请求排队、排在哪个副本上？[^q0] "配额"在这里指的是 GPU 时间、token 数还是请求数？[^q1]**

版本锚点：Gateway API Inference Extension（下称 GIE）v1.6.2（`inference.networking.k8s.io/v1`、`inference.networking.x-k8s.io/v1alpha1`）；llm-d-router v1.1.0（`llm-d.ai/v1` 的 `EndpointPickerConfig` 与 `InferenceObjective`，`llm-d.ai/v1alpha2` 的 `InferenceModelRewrite`）；llm-d v1.1.0 的 guides；vLLM v0.35.0 只用它的 OpenAI 协议字段、启动参数与指标名；KServe v0.21.0 的 `LLMInferenceService` 和 Dynamo v1.8.0 的 EPP 只做对照；外层网关以 LiteLLM v1.115.1 和 Agent Router v1.3.0 为例。**GIE v1.6.2 的仓库不包含 Endpoint Picker 的实现**——里面只有 `InferencePool` API（`api/v1`）、实验性的 `InferencePoolImport`（`apix/v1alpha1`）、一个只做轮询的轻量参考实现 `pkg/lwepp` 和 conformance 套件；调度插件、`InferenceObjective`、`InferenceModelRewrite` 都在 llm-d 社区的 `llm-d-router` 仓库里。本篇据此分工：**池的定义看 GIE，选副本的逻辑看 llm-d-router**。

## 一、总览

本篇按开头那三周的问题组织。第一周是路由：第二章说明轮询为什么是错的，第三、四章讲 Gateway API Inference Extension 的对象与数据路径、EPP 怎样挑副本；第二周是租户与配额：第五章识别租户、把身份变成优先级和配额规则，第六章按 token 记账；第三周是灰度：第七章讲版本灰度与 LoRA 路由。第八章是多集群与网关自身的容量，第九章回答核心问题，第十、十一章是代价与实践。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先解决请求发给哪个副本，再解决租户与配额，再做灰度，最后是多集群、核心问题、代价与实践
flowchart TB
    subgraph GR["路由：发给哪个副本（第二至四章）"]
        direction TB
        C2["<b>为什么轮询是错的（第二章）</b><br/>• KV 满与 prefix cache 的数值例子<br/>• 负载均衡器看不到什么"]
        C3["<b>GIE：InferencePool 与 ext_proc（第三章）</b><br/>• InferencePool 字段与 HTTPRoute<br/>• ext_proc 数据路径与 EPP 协议"]
        C4["<b>EPP 的调度框架（第四章）</b><br/>• filter、scorer、picker 与加权打分<br/>• 前缀缓存、PD 分离的 profile<br/>• 对照：Dynamo 的 EPP"]
        C2 -->|"要一条能看见副本状态的数据路径"| C3
        C3 -->|"Envoy 把请求交给 EPP 来挑"| C4
    end
    subgraph GT["租户与配额（第五、六章）"]
        direction TB
        C5["<b>协议与租户（第五章）</b><br/>• OpenAI 协议作为路由键<br/>• 租户识别、优先级与 flow control、配额规则"]
        C6["<b>token 记账（第六章）</b><br/>• 三种配额的量纲<br/>• 预扣与结算、流式断开"]
        C5 -->|"配额按 token 算，要先记得清"| C6
    end
    C7["<b>版本灰度与 LoRA 路由（第七章）</b><br/>• 池间 HTTPRoute 权重<br/>• 池内 InferenceModelRewrite<br/>• 按租户定向与回滚、LoRA"]
    C8["<b>多集群与网关容量（第八章）</b><br/>• InferencePoolImport、multicluster 插件<br/>• 网关与 EPP 自身的容量"]
    C9["<b>回答核心问题（第九章）</b><br/>两个租户同时打满：三道关与决策规则"]
    C10["<b>代价与边界（第十章）</b><br/>四栏表、什么时候不该上这一层"]
    C11["<b>实践（第十一章）</b><br/>ttft-compare.py、两租户 TPM 配额"]
    C4 -->|"副本挑对了，请求是谁的、还能发多少"| C5
    C6 -->|"同一个模型名后面挂两组副本"| C7
    C7 -->|"一个集群之外"| C8
    C8 -->|"把三道关合起来"| C9
    C9 -->|"每一层要付什么"| C10
    C10 -->|"在 mini-platform 里验证"| C11
    classDef route fill:#e3f2fd,stroke:#1565c0;
    classDef tenant fill:#e8f5e9,stroke:#2e7d32;
    classDef gray fill:#fff3e0,stroke:#ef6c00;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4 route;
    class C5,C6 tenant;
    class C7 gray;
    class C8,C9,C10,C11 wrap;
```

**说明**：

- **路由 ① 轮询为什么是错的**：轮询不看副本的 KV cache 满不满、前缀缓存在谁那里，排队就发生在最满的那个副本上；引擎通过 model server protocol 暴露了这些状态（[第二章](#二为什么轮询是错的)）。
- **路由 ② GIE**：`HTTPRoute` 指向 `InferencePool`，Envoy 经 `ext_proc` 把请求交给 EPP，EPP 只回答发给哪个 Pod、不转发流量（[第三章](#三gateway-api-inference-extensioninferencepool-与-ext_proc-数据路径)）。
- **路由 ③ EPP**：llm-d-router 的请求控制流水线，filter、scorer、picker 怎样按 KV 使用率、队列和前缀缓存给副本打分（[第四章](#四eppllm-d-router-的调度框架)）。
- **租户 ① 协议与租户**：从请求体取模型名，由 API key 认出租户，把身份变成 `InferenceObjective` 的优先级和每租户每模型的配额规则（[第五章](#五协议与租户openai-协议模型名与身份)）。
- **租户 ② token 记账**：配额的量纲是 token，请求进来时预扣、`usage` 回来后结算，流式中途断开时以什么为准（[第六章](#六token-记账预扣结算与流式)）。
- **灰度与 LoRA**：池间按 `HTTPRoute` 权重分流、池内用 `InferenceModelRewrite` 改写模型名，按租户定向与回滚，以及 LoRA adapter 的路由（[第七章](#七版本灰度与-lora-路由)）。
- **多集群与容量**：跨集群的 `InferencePoolImport` 与 `multicluster-*` 插件，网关和 EPP 自身要多少容量（[第八章](#八多集群与网关自身的容量)）。
- **回答核心问题**：两个租户同时打满时，认证层、flow control、EPP 三道关各按什么规则决定谁排队、排在哪个副本（[第九章](#九回答核心问题两个租户同时打满)）。
- **代价与边界**：四栏表与什么时候不该上这一层（[第十章](#十代价与边界)）。
- **实践**：`mini-platform/gateway/` 的 `ttft-compare.py` 和两租户 TPM 配额验证（[第十一章](#十一实践mini-platformgateway)）。

### 1. 引擎的需求

推理引擎对网关这一层的要求，可以从它自己暴露出来的东西反推。vLLM v0.35.0 的 OpenAI 兼容服务在 `/metrics` 上给出 `vllm:num_requests_waiting`、`vllm:num_requests_running`、`vllm:kv_cache_usage_perc`、`vllm:lora_requests_info`（`vllm/v1/metrics/loggers.py`），在 `--kv-events-config` 打开时还会通过 ZMQ 发布 KV block 的 stored / removed 事件（`vllm/engine/arg_utils.py` 的 `kv_events_config`）。引擎把这些东西暴露出来，是因为它知道自己的三个事实平台必须知道：

- **KV cache 是硬约束，而且是每副本独立的。** 一个副本的 KV cache 用到 95%，新请求就在它的 waiting 队列里等；旁边的副本 30% 空着也帮不上忙。请求一旦被送到某个副本，就不能再迁走（迁移 KV cache 的代价与重新 prefill 相当）。所以**选副本必须在请求到达时一次做对**。
- **prefill 的代价可以被缓存吃掉，但缓存在副本本地。** 开了 `--enable-prefix-caching` 后，同一前缀的第二个请求命中缓存，prefill 的计算几乎为零；但缓存在哪个副本，只有那个副本知道。同一会话的多轮请求、同一 system prompt 的一批请求，落在同一副本上 TTFT 差好几倍。
- **请求的成本在它结束之前不知道。** 输入 token 数请求到达时可以数出来，输出 token 数要生成完才知道；流式响应可能被客户端中途关闭；一个 500 token 的请求和一个 30k token 的请求都是"一个请求"。**任何按请求数的配额对 LLM 都是错的量纲。**

从这三个事实出发，引擎需要的网关是：一个在每个请求到达时**能看到每个副本内部状态**、按状态选副本、并且**用 token 而不是请求数**理解容量的东西。此外还有两条来自运维而不是引擎的要求：同一模型名后面要能挂多个版本（BF16 / FP8、新旧权重、不同 LoRA），并且切换时不能把缓存亲和打散；多个团队共用副本时，谁先谁后、谁被限流，要有一个明确的规则。

### 2. K8s 的空缺

原生 Kubernetes 里请求进入 Pod 的路径是 `Service` → `kube-proxy`（或 CNI 的等价物）→ Pod，Gateway API 把 `Service` 换成了 `Gateway` + `HTTPRoute` → `Service`。这条路径上每一处对 LLM 都缺一样东西：

| 需要什么 | 原生路径给了什么 | 缺什么 |
|---|---|---|
| 按副本的 KV / 队列状态选副本 | `Service` 的 endpoint 轮询或随机；健康检查只知道"活着" | 负载均衡器看不到 Pod 内部指标；`HTTPRoute.backendRefs` 只能指向 `Service` 或按权重分到多个 `Service` |
| 同一前缀去同一副本 | 会话亲和只有 `sessionAffinity: ClientIP`，按源 IP | 亲和的键应该是请求体里的内容（system prompt、会话），不是 IP；一个 NAT 后面的几千个用户会全落到一个副本 |
| 按 token 限流 | `Ingress` / Gateway 实现的限流按请求数或字节数 | 请求体里 `messages` 的 token 数需要 tokenizer 才能数；输出 token 数在响应结束前不存在 |
| 按租户优先级排队 | 没有排队这个概念；`PriorityClass` 是 Pod 调度的优先级，不是请求的 | 请求排队要发生在网关或引擎里，K8s 对象层面没有对应物 |
| 同一模型名多版本灰度 | `HTTPRoute.backendRefs[].weight` | 只能按请求随机分流，不感知会话与缓存；模型名在请求体里，`HTTPRoute` 的 match 默认只看 path / header |
| 跨集群容量共享 | MCS（`ServiceExport` / `ServiceImport`）处于 alpha 且不知道 GPU | 导入一个"池"并保留 EPP 选副本的语义，需要新对象 |

Table: 模型网关需要什么、原生路径缺什么

第一行是根本缺口。Envoy 这类数据面有能力按每个请求调用一个外部处理器决定目标（`ext_proc`），但 Gateway API 的 `HTTPRoute` 没有一个后端类型能表达"这组 Pod 是一个模型池，请调用某个处理器为每个请求选一个 Pod"。GIE 填的正是这一格。

### 3. 平台的机制

![一次请求走过模型网关：Envoy 在数据路径上，EPP 在旁路](/img/in-post/model-gateway-request-path.svg)

**说明**：

- ① 客户端发 `POST /v1/chat/completions`，请求体里有 `"model": "llama-70b"` 与 `"stream": true`。请求先到认证层：由 API key 或 JWT 得到租户身份，剥掉客户端自带的 `x-llm-d-*` 头，注入 `x-llm-d-inference-fairness-id` 与 `x-llm-d-inference-objective`，按租户 × 模型预扣 TPM、RPM、并发（第五、六章的设计部分）。余量不够就在这里返回 429。
- ② 到 Gateway API 网关（Istio、agentgateway、[Agent Router](https://github.com/theagentrouter/agent-router)、GKE Gateway 等实现；Agent Router 是 Envoy AI Gateway 现在的名字，v1.3.0）：模型名由 body-based router 从请求体提到 header，`HTTPRoute` 按它匹配，`backendRefs` 指向 InferencePool（`inference.networking.k8s.io/v1`），也可以按 weight 分到两个 InferencePool。
- ③④ Envoy 经 `ext_proc` 把请求头与请求体发给 EPP（llm-d-router）。EPP 解析 OpenAI 请求体、按 `InferenceModelRewrite` 改写模型名、查 `InferenceObjective` 得到优先级，经 flow control 排队或拒绝，再走调度 profile 的 filter → scorer → picker，把选中的 Pod 写进 `x-gateway-destination-endpoint` 返回。EPP 不转发流量。
- ⑤ Envoy 把请求原样（或改写了 `model` 字段后）转发给选中的 Pod。图里 r1 的 KV 已到 0.95 被淘汰，选中的是 r3。
- ⑥⑦ 流式响应经 Envoy 返回，EPP 在响应处理路径上从 `usage` 读 `prompt_tokens` 与 `completion_tokens`；认证层按 `usage` 结算，退还多扣的。
- 虚线不是请求路径：EPP 每 50 ms 抓一次 InferencePool 的 selector 选中的各 Pod 的 `/metrics`；Pod 还可以经 ZMQ 把 KV 事件发给 EPP 的精确前缀索引。

三层各管一件事：

1. **认证层管"你是谁、还能用多少"**，是本篇的设计讨论部分：GIE 和 llm-d 不包含这一层，要自己写，或在前面接一个 AI 网关，例如 LiteLLM（API key、TPM 预扣、预算、用量落库）或 Agent Router（响应结束后按 token 数记账，超了就拒绝后面的请求）。
2. **Gateway API 管"哪个模型、哪个版本"**，用标准的 `HTTPRoute` 匹配和权重。
3. **EPP 管"哪个副本、现在还是等一会"**，这是 LLM 特有的部分，也是本篇源码阅读的主体。

### 4. 一个请求走一遍网关，各处留下什么

上面那张图是空间顺序。换成时间顺序看同一条链路：一个请求从进门到计费，会在四个地方留下东西，而它们的寿命从 50 毫秒到永久，跨了八九个数量级。

| 对象 | 谁创建 | 住在哪里 | 活多久 |
|---|---|---|---|
| `InferencePool` / `HTTPRoute` / `InferenceObjective` | 管理员 | etcd | 长期——它们是声明 |
| 租户身份与配额规则 | 认证层 | 配置或策略存储 | 长期 |
| 每租户每模型的 TPM / RPM 令牌桶 | 认证层 | 限流器的状态：网关进程内存，或 Redis 一类共享存储 | 一个时间窗口；**放在进程内存里时，进程一重启桶就回满** |
| 一次请求的预扣 | 认证层，在请求到达时 | 限流器状态 | 从到达到结算 |
| EPP 的近似前缀索引 | EPP 自己记账：送去哪里就假设那里有缓存 | 进程内存，**每副本各一份** | 进程的一生 |
| EPP 的精确前缀索引 | 订阅每个 Pod 的 ZMQ KV 事件 | 进程内存，**每副本各一份** | 进程的一生；晚启动的副本补不回早先的条目 |
| EPP 的在途负载记账 | EPP | 进程内存，每进程独立；配置 syncer 后副本之间同步（Alpha） | 请求在途期间 |
| flow control 里排队的请求（含请求体） | EPP | 进程内存，按 `maxBytes` 预算 | 从排队到被调度或超时 |
| 每个 Pod 的 `/metrics` 抓取值 | EPP 每 50 ms 抓一次 | 进程内存 | 50 毫秒 |
| 这次选中的那个 Pod | EPP，写进 `x-gateway-destination-endpoint` | 一个 HTTP 头 | 一个请求——**选定之后改不了** |
| 响应里的 `usage` | 引擎，在流的最后一个 chunk | 响应体 | 一个请求；客户端中途断开就没有 |
| 账单行 | 结算 | 数据库 | 永久 |

Table: 一个请求走一遍网关，沿途留下的东西

![一个请求沿途留下的状态：各存在哪个进程、活多久](/img/in-post/model-gateway-state-locations.svg)

**说明**：

**1、这一层的状态几乎全是进程档的，这直接决定了它的部署形态。**表里最短的一行是 50 毫秒，最长的一行是永久，而中间那一大段——前缀索引、在途记账、排队的请求——全在 EPP 的进程内存里。后果很具体：EPP 不能简单靠加副本来扩，多副本时各份状态会对不上（[第四章第 6 节](#6-epp-自身的部署形态)）。

**2、"选哪个副本"只活一个请求，而且不可撤销。**KV cache 在副本本地，把请求迁到另一个副本的代价与重新 prefill 相当。所以路由质量没有重试这条后路，全靠选的那一刻手上有什么信息——这就是为什么值得每 50 毫秒去抓一遍每个副本的指标，也是为什么值得额外维护一份前缀索引。

**3、"按 token 计费"在实现上是三个不同寿命的数拼起来的。**到达时估出来的（跑 tokenizer，有 CPU 成本）、结束时从 `usage` 数出来的、客户端中途断开时只能认的近似值。令牌桶还要选对地方：放在网关进程的内存里，一重启配额就回满，跑 N 个网关实例就等于放行 N 倍，所以多实例要共享一份状态（例如 Redis）。要做到精确到分的账单，得把这几个数落到一个比进程活得长的地方，GIE 和 llm-d 都不提供；LiteLLM 会把每次请求的用量写进数据库，可以接在前面做这件事。所以租户账单要以网关侧为准，引擎侧的指标只用来对账。

**4、精确前缀索引订阅的是事件，多副本时也不会自动一致。**近似索引是各副本自己记的账，必然分叉。精确索引的各副本订阅同一批引擎的 KV 事件，看起来应该一致，差别出在启动时间上：事件只描述变化，晚启动的副本不知道自己订阅之前缓存里已经有什么（[第四章第 6 节](#6-epp-自身的部署形态)有例子）。判断一个进程档的状态能不能多副本，要看两条是否都成立：**各副本订阅同一个事件流；启动时先拿到一份完整的快照**。

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 为什么轮询是错的 | KV 满与 prefix cache 的数值小例子<br/>负载均衡器看不到什么<br/>引擎给了什么 |
| 三 | GIE 的对象与数据路径 | `v1.6.2` 的仓库分工<br/>InferencePool 字段<br/>HTTPRoute → InferencePool 的完整 YAML<br/>`ext_proc` 协议（x-gateway-destination-endpoint 等）<br/>网关实现与 conformance |
| 四 | EPP 的调度框架 | llm-d-router：请求控制流水线、filter / scorer / picker / profile handler 的实名清单、EndpointPickerConfig 与加权打分、近似 vs 精确前缀缓存、PD 分离的 profile 与 sidecar、EPP 的 HA、另一种 EPP（Dynamo） |
| 五 | 协议与租户 | OpenAI 协议作为路由键、body-based routing、协议归一<br/>租户识别与信任边界<br/>InferenceObjective 与 priority、fairness ID、flow control 的 priority band<br/>被拒的原因与状态码<br/>配额规则表与策略 YAML<br/>按权重公平、`qos-contract` 与外层 TPM 的分工 |
| 六 | token 记账 | 三种"配额"的量纲<br/>预扣与结算<br/>流式断开<br/>usage 的可靠性 |
| 七 | 版本灰度与 LoRA | 池间 HTTPRoute 权重<br/>池内 InferenceModelRewrite<br/>按 header / 租户定向与回滚<br/>LoRA 的动态加载与亲和 |
| 八 | 多集群与网关容量 | InferencePoolImport 的状态<br/>multicluster-* 插件<br/>网关与 EPP 自身的容量 |
| 九 | 回答核心问题 | 三道关的图<br/>决策规则表<br/>要空间隔离时用两个池 |
| 十 | 代价与边界 | 四栏表；什么时候不该上这一层 |
| 十一 | 实践：mini-platform/gateway/ | 目录与前置条件、`ttft-compare.py`、两租户 TPM 配额的验证 |
| 十二 | 本文小结 | 要点、源码位置 |
| 十三 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、为什么轮询是错的

### 1. 轮询与前缀亲和的 TTFT：一个数值例子

取一组不算极端的数字（全部为推演值，非实测）：一个模型的 4 个副本，每个副本的 KV cache 能放约 46 万 token（就是[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html#1-假设)算出的 70B TP=4 副本：每卡约 37 GB 给 KV）；工作负载是 64 个活跃的多轮对话，每个对话的上下文约 8k token；prefill 吞吐按 llm-d 的 `prefix-cache-affinity-filter` 为参考配置校准出的 `peakPrefillThroughput` 默认值 15928 token/s 取整为 16k token/s（Qwen3-32B、H100 80 GB、TP=2，`guides/optimized-baseline/router/optimized-baseline.values.yaml` 的注释）。

**轮询。** 每个对话的每一轮被随机送到 4 个副本之一。这个对话去过的副本还留着它的旧前缀，只要补算后来新增的部分；没去过的副本要把 8k 全部重算，花 8k / 16k = **0.5 s**。第 $$n$$ 轮落到没去过的副本，概率是 $$(3/4)^{n-1}$$：

| 轮次 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
|---|---|---|---|---|
| 要全部重算的请求 | 75% | 56% | 42% | 32% |

Table: 轮询时，每一轮有多少请求要把整段上下文重算一遍

第 2 到 5 轮平均有一半的请求要重算，分布是双峰的：一半几十毫秒，一半 0.5 s 以上。对话再长，重算的比例也降不到 0，因为同一个对话的前缀在 4 个副本上各存一份，每个副本都要装 64 × 8k = 512k token，超过约 46 万的容量，LRU 会不断淘汰旧前缀。

**前缀亲和。** 把 64 个对话按某种一致的方式分到 4 个副本，每副本 16 个对话 × 8k = 128k token，不到容量的三分之一；从第 2 轮起每一轮都命中，只算新增的部分，TTFT 稳定在几十毫秒加排队。**同样的硬件、同样的负载，轮询时那一半要重算的请求，TTFT 高出一个数量级**，差别只在谁选副本。按 token 算，前 5 轮的命中率是轮询约 38%、亲和约 80%（按每轮新增 100 token 模拟）。

再加上 KV 满的一维。假设有一个副本因为几个长上下文请求 KV 用到 95%，vLLM 会把放不下的新请求留在 waiting 队列，直到有 block 释放。轮询仍然把 1/4 的请求送过去，其中赶上没有空闲 block 的要多等几秒，而另外三个副本的 KV 还有余量。这样的请求只要占全部的 2%，p99 就会从 0.5 s 变成 6 s，而均值只多约 0.1 s，看均值发现不了。

### 2. 负载均衡器看不到什么

上面两件事需要的信息分别是：**每个副本当前的 KV 使用率和队列长度**，以及**每个副本当前缓存了哪些前缀**。前者引擎在 `/metrics` 上给了，但 `Service` 的负载均衡不读指标；后者更麻烦——vLLM 的 `vllm:prefix_cache_hits` 是一个计数器，告诉你命中了多少，不告诉你缓存里有什么。要知道"哪个副本有这个前缀"，要么网关自己记账（把带这个前缀的请求送去了哪里，就假设那里有缓存），要么引擎把缓存的变化事件推出来。这两种做法分别对应第四章的 `approx-prefix-cache-producer` 与 `precise-prefix-cache-producer`。

会话亲和（`sessionAffinity: ClientIP`）看起来是一个近似解，但它按源 IP 亲和：一个企业 NAT 后面的几千个用户会全部落到一个副本；而按 cookie 的亲和要求客户端配合，OpenAI 协议的客户端 SDK 不带 cookie。亲和的键应该是**请求内容的前缀哈希**，这只能在能读请求体的地方做。

> [!NOTE] Java 经验参照：轮询或最少连接就够了
>
> 后端负载均衡的默认假设是"后端可互换"：每个实例的状态一样，轮询或最少连接几乎总是对的，选错了大不了慢一点，重试一次就好。这里三条全不成立。**后端不可互换**：每个副本显存里是不同的前缀缓存，同一个请求落到有缓存的副本和没缓存的副本，TTFT 差好几倍。**连接数不是负载**：一个 500 token 的请求和一个 30k token 的请求都是一条连接。**选错不能重试**：KV 已经在那个副本上了，迁走的代价与重新 prefill 相当。
>
> 于是这一层把"负载均衡"从一个 O(1) 的算法换成了一个每请求都要跑一遍的小调度器——filter、scorer、picker 一整条流水线。代价也很直接：网关本身从无状态的转发器变成了一个有状态、要单独算容量的服务（第八章 3 节）。

### 3. 引擎给了什么：model server protocol

GIE 在 `docs/proposals/003-model-server-protocol/README.md` 里把 EPP 对引擎的要求写成了一份协议（状态 "Partially implemented"）：引擎 MUST 实现 OpenAI 的 Completions 与 Chat API；MUST 在 Prometheus 端点上暴露 `TotalQueuedRequests`、`TotalRunningRequests`、`KVCacheUtilization` 三个 gauge（vLLM 对应 `vllm:num_requests_waiting`、`vllm:num_requests_running`、`vllm:kv_cache_usage_perc`，表里同时列了 Triton TensorRT-LLM、trtllm-serve、SGLang 的对应名）；可选的 `BlockSize` 与 `NumGPUBlocks`（`vllm:cache_config_info` 的 `block_size` / `num_gpu_blocks` 标签）供前缀缓存打分估算容量；支持动态 LoRA 的引擎 MUST 暴露 `vllm:lora_requests_info`，带 `max_lora`、`running_lora_adapters`、`waiting_lora_adapters` 三个标签。这份协议是"引擎开发者的接口清单"在网关这一层的具体形态：**一个引擎只要给出这几个指标和 OpenAI 接口，就能被 EPP 正确路由**。

## 三、Gateway API Inference Extension：InferencePool 与 ext_proc 数据路径

### 1. v1.6.2 的仓库分工

各样东西的位置如下：

| 东西 | v1.6.2 所在 | API group / 路径 |
|---|---|---|
| `InferencePool` CRD | GIE `api/v1/inferencepool_types.go` | `inference.networking.k8s.io/v1` |
| `InferencePoolImport` CRD（alpha） | GIE `apix/v1alpha1/inferencepoolimport_types.go` | `inference.networking.x-k8s.io/v1alpha1` |
| EPP ↔ 网关的 ext_proc 协议 | GIE `docs/proposals/004-endpoint-picker-protocol/README.md` | 状态 Implemented，v1.0.0 |
| EPP ↔ 引擎的指标协议 | GIE `docs/proposals/003-model-server-protocol/README.md` | Partially implemented |
| 轻量参考 EPP（只做轮询） | GIE `pkg/lwepp` | 供 conformance 使用 |
| conformance 套件 | GIE `conformance/`，只有 `Gateway` 一个 profile（`conformance.go` 的 `GatewayLayerProfileName`） | `conformance/reports/` 里最新为 v1.5.0（istio、nginx-gateway-fabric） |
| **EPP 实现**：调度框架、插件、flow control、数据层 | llm-d-router `pkg/epp/`、`cmd/epp/` | — |
| `EndpointPickerConfig`（EPP 配置文件的 schema） | llm-d-router `apix/config/v1/endpointpickerconfig_types.go` | `llm-d.ai/v1`（`v1alpha1` 仍能读，启动时报弃用） |
| `InferenceObjective` CRD | llm-d-router `apix/v1/` | `llm-d.ai/v1`（`v1alpha2` 已弃用，仍可用） |
| `InferenceModelRewrite` CRD | llm-d-router `apix/v1alpha2/` | `llm-d.ai/v1alpha2` |
| KV 事件订阅与精确前缀索引 | llm-d-router `pkg/kvevents/`、`pkg/kvcache/` | — |
| PD 分离的路由 sidecar | llm-d-router `pkg/sidecar/`、`cmd/pd-sidecar/` | — |
| body-based routing（从请求体提模型名） | GIE 里是提案 `docs/proposals/1964-pluggable-bbr-framework`（Draft）；llm-d v1.1.0 的 `guides/multi-model-routing` 用独立仓库的 Inference Payload Processor（IPP） | 注入 `X-Gateway-Base-Model-Name` 头 |

Table: GIE v1.6.2 与 llm-d-router v1.1.0 的仓库分工

优先级在 `InferenceObjective.spec.priority`（整数，允许负值）；流量切分与模型名重写不在 GIE 的 CRD 里，由 llm-d-router 的 `InferenceModelRewrite` 承担——GIE `docs/proposals/1199-inferencemodel-api-evolution/README.md` 写明这两件事"不一定通过 GIE 的 CRD"实现。GIE 的 `1816-inferenceomodelrewrite` 提案（状态 Proposed）与 llm-d-router `apix/v1alpha2/inferencemodelrewrite_types.go` 的字段是一致的。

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

`status.parents[]` 按每个引用它的 Gateway 记 `Accepted` 与 `ResolvedRefs` 两个 condition；另有一个 `Exported` condition 类型（`InferencePoolConditionExported`）为多集群导出预留，第八章再说。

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
2. `headers` 匹配的 `X-Gateway-Base-Model-Name` 是 llm-d v1.1.0 `guides/multi-model-routing/manifests/httproutes.yaml` 里 IPP 注入的头名；如果只有一个模型，这条 match 可以去掉，`HTTPRoute` 按 path 全部送进池。多模型时每个模型一条 `HTTPRoute`（或一条 route 多条 rule），第五章展开。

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

- **Destination Endpoint**（EPP → 数据面）：EPP 必须通过 `x-gateway-destination-endpoint` 这个 header **和** `dynamic_metadata` 里 `envoy.lb` 命名空间下的同名键给出 `<ip:port>`，可以是逗号分隔的多个（有序 fallback 列表，网关按重试配置顺序尝试）。没有可用 endpoint 时返回 503 的 `ImmediateResponse`；应当丢弃时（sheddable 请求且服务器过载）返回 429。llm-d-router 实际返回的原因和状态码更细，见[第五章第 4 节](#4-inferenceobjective优先级与-flow-control)。
- **Endpoint Subset**（数据面 → EPP）：网关可以在 `envoy.lb.subset_hint` 命名空间下用 `x-gateway-destination-endpoint-subset` 限定 EPP 只能从某个子集里选——这是多网关、多 `HTTPRoute` 共享一个池时限定候选范围的机制。GIE v1.6.2 的协议里仍有它，但 llm-d-router v1.1.0 已把它标为弃用、以后会移除，新的部署不要依赖它，要限定范围就拆成两个池。
- **Destination Endpoint Served**（数据面 → EPP）：响应阶段网关必须在 `metadata_context` 里告诉 EPP 实际由谁服务了（`x-gateway-destination-endpoint-served`），因为 EPP 给的是一个列表，重试可能落到第二个。EPP 用它更正自己对"哪个副本刚被送了什么前缀"的记账。
- **健康检查**：gRPC Health Checking Protocol，`readiness` 在数据同步完成且（多副本时）当选 leader 之后才 `SERVING`。

这些常量在 llm-d-router `pkg/epp/metadata/consts.go` 里逐一对应：`DestinationEndpointKey`、`DestinationEndpointNamespace = "envoy.lb"`、`SubsetFilterNamespace = "envoy.lb.subset_hint"`、`DestinationEndpointServedKey`。

**EPP 在请求路径上是同步的**——每个请求的 headers 与 body 都要经过 EPP 的 gRPC 流才能转发，响应的每个 chunk 也经过它。这意味着 EPP 的延迟直接加在 TTFT 上，EPP 的吞吐是网关的吞吐上限之一，第八章讨论容量时会回到这里。

### 5. 网关实现与 conformance

GIE 的 conformance 只有 `Gateway` 一个 profile（`conformance/conformance.go` 注释："Future profiles will cover EPP and ModelServer layers"），测的是网关是否正确地：接受 `InferencePool` 作为后端并写 status、按 EPP 返回的 endpoint 转发（`gateway_following_epp_routing`）、按权重在两个池之间分流（`gateway_weighted_two_pools`：70 / 30）、回传 served endpoint、处理 `FailOpen`、拒绝无效引用、支持 `appProtocol` 与 DP 多端口。`conformance/reports/` 里 v1.5.0 有 istio 与 nginx-gateway-fabric 的报告。

v1.6.2 的 `site-src/implementations/gateways.md` 列出的 conformant 实现是 **Istio、Agentgateway、NGINX Gateway Fabric**。llm-d v1.1.0 的 `docs/infrastructure/gateway/README.md` 给出安装指引的是 **GKE Gateway、Istio、Agentgateway、Envoy AI Gateway（项目现已改名 Agent Router）、NGINX Gateway Fabric** 五家，各篇 guide 用 `GW_PROVIDER_NAME` 选网关，取值是 `none | gke | agentgateway | istio`。选型上这些实现的差别在于 ext_proc 之外的东西：是否已有服务网格、是否需要 AI 网关的上游（第三方模型 API）代理、是否用云厂商的 LB。对本篇讨论的 EPP 路由语义来说它们是等价的——协议就是为了这个而定的。

llm-d 还提供一个 **Standalone 模式**（`docs/architecture/router/proxy.md`）：Envoy 作为 sidecar 与 EPP 跑在同一个 Pod 里，ext_proc 走 localhost，不需要 `Gateway` / `HTTPRoute` 与网关控制器。适合批处理、RL rollout、还在用 Ingress 的集群；生产多租户场景仍应走 Gateway 模式，因为灰度、TLS、多集群都依赖 Gateway API 的对象。

KServe v0.21.0 的对照：`pkg/apis/serving/v1alpha2/llm_inference_service_types.go` 的 `LLMInferenceServiceSpec.Router` 有 `Route.HTTP`（`Spec` 字段内嵌 `gwapiv1.HTTPRouteSpec`）、`Gateway.Refs` 和 `Scheduler`（`Pool.Spec` 直接就是 GIE v1 的 `InferencePoolSpec`；`Config.Inline` / `Config.Ref` 放 `EndpointPickerConfig`、`Template` 是 EPP 的 PodSpec、`Replicas`）——它把本章的 `InferencePool` + `HTTPRoute` + EPP Deployment 三样东西折叠进一个 CR，生成的对象与本章手写的一致。

## 四、EPP：llm-d-router 的调度框架

### 1. 请求控制流水线

llm-d-router `docs/architecture.md` 把一个请求在 EPP 里的路径分成两段。**Request Control** 每请求跑一次（`pkg/epp/requestcontrol/director.go` 的 `Director.HandleRequest`）：

1. 解析 body（parser 插件，见第五章第 2 节），记 IncomingModelName，清掉客户端自带的、只该由路由器写的字段
2. modelRewriteIfNeeded：按 InferenceModelRewrite 的规则或 x-llm-d-model-name-rewrite 头改写 model → TargetModelName
3. getInferenceObjective：按 x-llm-d-inference-objective 头查同 namespace 的 InferenceObjective，取 spec.priority（无则 0）
4. RequestHeader 插件：排队之前改优先级或直接拒绝（`qos-contract` 在这里）
5. 定 fairness ID：读 x-llm-d-inference-fairness-id（无则 agent-identity 属性，再无则 "default-flow"）
6. admissionController.Admit(ctx, reqCtx, priority) ← flow control 在这里排队或拒绝（可能阻塞）
7. endpointCandidates.Locate：池里当前就绪的 endpoint，一个都没有就返回 503
8. Screener 插件：对所有 profile 都生效的强制过滤，滤空也是 503
9. DataProducer 插件：为这个请求准备数据（token 数、前缀匹配信息、在途负载…）
10. Admitter 插件：可拒绝（如 latency-slo-admitter）
11. scheduler.Schedule → 一个或多个 scheduling profile
12. prepareRequest：写 x-gateway-destination-endpoint；PreRequest 插件（PD 分离在这里写 x-llm-d-prefiller-host-port）
13. repackage：把可能改写过的 body 序列化回去

**Scheduling** 每个 profile 跑一次（`pkg/epp/scheduling/scheduler_profile.go` 的 `SchedulerProfile.Run`）：filter 链顺序过滤 → 每个 scorer 给每个候选打 0～1 分（`enforceScoreRange` 截断）→ `weightedScorePerEndpoint[endpoint] += score × weight` → picker 选。多个 profile 由 **profile handler** 编排：PD 分离就是 prefill 与 decode 两个 profile。

上面 13 步是"顺利路径"。下图标出请求可能**离开**这条流水线的出口：哪一步会拒绝、返回什么状态码、GPU 有没有被消耗（步骤编号对应上面的列表；每种原因的含义见第五章 4 节）：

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

图里有一条分界线：所有 `rejected-*` 出口都在请求进入引擎之前，没有花 GPU；只有 `evicted` 发生在转发之后，已经花了 prefill 甚至部分 decode。外层认证层的 429（TPM / 并发 / RPM）不在图中——它在请求到达 EPP 之前就发生了。

### 2. 插件类型与实名清单

插件类型名是配置文件里 `type:` 的值，全部来自 `pkg/epp/framework/plugins/` 下各插件源码的常量，稳定级别以 `cmd/epp/runner/runner.go` 的注册为准，分 Stable、Beta、Alpha 三级。配置里只要出现 Alpha 插件，EPP 就必须带 `--allow-experimental-plugins` 启动，否则拒绝启动。下表给 Alpha 的加了标记，picker、`single-profile-handler`、`label-selector-filter`、`fcfs-ordering-policy`、`global-strict-fairness-policy` 是 Stable，其余是 Beta。与本篇相关的：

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
| request header | `qos-contract`（Alpha） | 排队之前按租户合约降档或拒绝，见第五章第 6 节 |
| flow control：排队顺序 | `fcfs-ordering-policy`、`edf-ordering-policy`、`slo-deadline-ordering-policy` | 同一条流里先出哪个请求 |
| flow control：流间公平 | `global-strict-fairness-policy`、`round-robin-fairness-policy`、`program-aware-fairness`、`weighted-fair-share-fairness-policy`（Alpha） | 同一个 band 里先服务哪条流 |
| flow control：饱和检测 | `utilization-detector`、`concurrency-detector` | 池满没满，要不要开始排队 |
| flow control：准入上限 | `static-usage-limit-policy`、`priority-holdback-policy`、`soft-reflective-ceiling-policy`（Alpha） | 每个优先级最多用到容量的多少 |
| 副本间同步 | `redis-syncer`、`p2p-syncer`（都是 Alpha） | 多个 EPP 副本共享在途负载和近似前缀，见本章第 6 节 |

Table: EPP 插件类型与实名清单

### 3. `EndpointPickerConfig` 与加权打分

EPP 的配置是一个 YAML 文件（`--config-file`）或内联文本（`--config-text`），schema 是 `apix/config/v1/endpointpickerconfig_types.go` 的 `EndpointPickerConfig`：`plugins[]`（`name` / `type` / `parameters`）实例化插件，`schedulingProfiles[]`（`name` / `plugins[].pluginRef` / `weight`）把实例装进 profile；另有 `featureGates`、`dataLayer`、`flowControl`、`requestHandler` 几段。下面是 `mini-platform/gateway/epp-config.yaml`，它以 llm-d v1.1.0 的 `guides/flow-control/router/flow-control.values.yaml` 为底，选副本的部分换成一个过载 filter 加四个 scorer，装进 ConfigMap 由 EPP Deployment 挂载。这样每个因素各占几分都写在明面上，便于讲清打分的算术；llm-d 自己推荐的是另一种组合，见本节末尾。其中 `utilization-filter` 是 Alpha 插件，所以 EPP 要带 `--allow-experimental-plugins` 启动；改完配置可以先用 `--validate-config` 离线检查一遍：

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

打分的算术（`scheduler_profile.go` 的 `runScorerPlugins`）：每个 scorer 的原始分被 `enforceScoreRange` 截到 $$[0, 1]$$，再乘权重累加，picker 取最大：

$$
S(e) = \sum_i w_i \cdot \operatorname{clamp}_{[0,1]}\big(s_i(e)\big)
$$

上面的配置里前缀命中满分 3、队列与 KV 各 2、LoRA 1，总分 8。一个前缀完全命中但队列最长的副本得 3 + 0 + kv，一个无命中但完全空闲的副本得 0 + 2 + 2 = 4——**只有当前缀命中省下的 prefill 值得付出更长的排队时**（这由 `prefix-cache-scorer` 与 `queue-scorer` 的权重比 3 : 2 决定；`matchLengthWeight` 只调前缀分内部，命中长度和命中比例各占多少），请求才会去热副本。

**例子**：用上面的配置对 4 个副本算一遍（假设 `prefix-cache-scorer` 只按命中比例，忽略 `matchLengthWeight`；`queue-scorer` 在过滤后的候选内按最短 1 / 最长 0 线性）：

请求是 8k token 前缀，`model=support-v1`；权重 prefix 3 / queue 2 / kv 2 / lora 1。p / q / k / l 是四个 scorer 各自的原始分：

| 副本 | 前缀命中 | 等待队列 | KV 使用 | LoRA 状态 | drop-overloaded（kv>0.9 或 queue>4） | p | q | k | l | 加权总分 |
|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 100% | 6 | 0.95 | 已加载 | 淘汰（两项都超） | — | — | — | — | — |
| r2 | 75% | 3 | 0.70 | 已加载 | 通过 | 0.75 | 0 | 0.30 | 1.0 | 3.85 |
| r3 | 0% | 0 | 0.20 | 有空位 | 通过 | 0 | 1.0 | 0.80 | 0.8 | **4.40** |
| r4 | 0% | 1 | 0.40 | 已满 | 通过 | 0 | 0.67 | 0.60 | 0 | 2.53 |

Table: 4 个副本的 filter 与 scorer 打分过程

- r2 = 3×0.75 + 2×0 + 2×0.30 + 1×1.0 = 3.85
- r3 = 3×0 + 2×1.0 + 2×0.80 + 1×0.8 = 4.40 ← `max-score-picker` 选它

r1 的前缀全命中、adapter 也已加载，但 KV 0.95 与队列 6 让它在 scorer 之前就被 `drop-overloaded` 淘汰——filter 是硬约束，分数再高也救不回来。剩下三个里 r2 有 75% 命中，却因为队列最长（queue 得 0）、KV 较高而输给完全空闲的 r3：3 分的前缀权重不足以抵消 2 + 2 分的负载差。要让 r2 赢，得把 `prefix-cache-scorer` 的权重提高到 5：r2 = 5×0.75 + 1.6 = 5.35 > 4.40。只提到 4 不保险：按这个简化算是 4.60，但配置里写了 `matchLengthWeight: 0.3`，r2 的前缀分实际是 0.3×0.75² + 0.7×0.75 = 0.69，总分 4.38，仍输给 r3。

**另一种组合：先用亲和 filter 缩小候选，再只按负载打分。**加权前缀分有个毛病：配 `max-score-picker` 时，相似前缀的并发请求会全部堆到同一个副本（hot-spotting）。llm-d v1.1.0 的 `optimized-baseline` 因此把"亲和"与"分负载"拆成两步：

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

`docs/architecture.md` 的 "Default plugins" 一节列了不写也会注入的东西：饱和检测器自己也是 filter，会加进每个 profile（所以上面的配置实际还有 `concurrency-detector` 这一道 filter），单 profile 时自动加 `single-profile-handler`，没有 picker 时加 `max-score-picker`，scorer 的 weight 默认 1.0，parser 默认开五个，flow control 的默认策略与 `utilization-detector`，数据层的 `metrics-data-source` + `core-metrics-extractor`（这是 50 ms 一次的 `/metrics` 抓取，`--refresh-metrics-interval`）。

### 4. 近似 vs 精确前缀缓存

"哪个副本有这个前缀"有两种知法，对应两个 data producer：

**近似**（`approx-prefix-cache-producer`，`requesthandling/dataproducer/approximateprefix/`）：EPP 把每个请求的 prompt 切成 `blockSizeTokens` 大小的块、逐块链式哈希，记录"这个块哈希被送去了哪个副本"，每副本一个 LRU（`lruCapacityPerServer`）。它不需要引擎配合，代价是**猜**：引擎可能已经把那些块淘汰了（EPP 的 LRU 与引擎的 LRU 不同步），也不知道引擎内部因为其他原因产生的缓存。`docs/operations.md` 警告 `maxPrefixTokensToMatch` 越大 EPP 的 CPU 越高（400k token 的匹配上限比 16k 高出 100% 以上）。

**精确**（`precise-prefix-cache-producer` + `pkg/kvcache` + `pkg/kvevents`）：vLLM 以 `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5556",...,"topic":"kv@<podIP>:<port>@<model>"}'` 启动（llm-d `guides/precise-prefix-cache-routing/modelserver/gpu/vllm/base/patch-vllm.yaml`），EPP 的 `kvevents.Pool` 订阅每个 Pod 的 ZMQ 流，把 block-stored / block-removed / all-cleared 事件写进 `kvblock.Index`；`kvcache.Indexer.ScoreTokens` 把请求 token 切块、算哈希、查索引，`LongestPrefixScorer` 按"从第 0 块开始连续命中的最长前缀"给每个 Pod 打分。这要求 EPP 拿到**与引擎相同的 token 序列**——所以要配 `token-producer`，llm-d 的 guide 让它调 vLLM 的 `/v1/chat/completions/render` 端点（`dataproducer/tokenizer/vllm_http.go` 的 `chatRenderPath`）做分词。用 `vllm serve` 起的引擎要加 `--enable-scale-out` 才有这个端点，只做渲染的 `vllm launch render` 一直有。精确方案的代价是每个 Pod 一条 ZMQ 订阅、EPP 内存里一份全局索引、以及分词的延迟；收益是命中率不再靠猜，多轮长上下文（agentic）负载下差别明显。

近似方案不要求 EPP 的块大小等于引擎的 `block_size`：切块与哈希只在 EPP 内部使用；`autoTune`（默认开）时块大小取端点上报的 `block_size`，没有该指标或关掉时用 `blockSizeTokens`，小于 64 都按 64 算（`GetBlockSize`）。精确方案不要求两边的哈希一致：EPP 对事件里的 token 重算哈希，引擎上报的块哈希只用来换算（`preciseprefixcache/README.md`）；但块大小应当相等，或引擎的块是 EPP 块的整数倍，否则事件凑不满 EPP 的一块就不入索引，后续事件找不到父块被丢弃，或接到错误的父块上算出错的键。llm-d 的 guide 要求两边都是 64。

![近似前缀索引与精确前缀索引在同一时刻的内容](/img/in-post/model-gateway-prefix-index-approx-vs-precise.svg)

**说明**：

- 两边面对同一个事实：r1 收过块 0、1、2，之后引擎淘汰了块 2；
- 近似索引只有路由记录，`h2` 要等 r1 在 EPP 里的 LRU 装满被挤出、或 r1 下线才会消失，所以 r1 多算一块；
- 精确索引收到 `BlockRemoved` 就删，红色虚框是被删的条目；两边块大小相等且事件已处理完时，得分与引擎一致；
- 引擎上报的块哈希（a、b）与 EPP 自己算的 `requestKey`（k）是两套键（图中两个引擎没有设相同的 `PYTHONHASHSEED`，a0 与 b0 不同），`engineToRequestKeys` 负责换算，淘汰事件靠它找到 `data` 里的行。

### 5. PD 分离的 profile 与 sidecar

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

### 6. EPP 自身的部署形态

EPP 是有状态的：前缀索引、在途负载、flow control 的队列都在进程内存里。跑多个副本有两种方式（`docs/operations.md`）：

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

**例子**：精确索引为什么会缺条目。所有请求共用一段 system prompt，它的 KV 块在 9:00 写进 r1，此后一直命中。EPP 副本 X 从 9:00 起就在，索引里有这些块。10:00 新起一个副本 Y：

1. Y 订阅 r1 的事件，并请引擎重放缓冲。vLLM 的缓冲只留最近 10,000 批事件，9:00 的那一批已经被挤掉；
2. 之后的请求继续命中这段前缀，命中不产生新事件，Y 还是不知道它在 r1 上；
3. r1 又写入接在它后面的新块。Y 收到事件，却找不到父块，只好丢弃。

于是 X 认为 r1 有整段前缀，Y 认为 r1 什么都没有，直到引擎把旧块淘汰、重新写入一次才恢复一致。补救办法是启动时先要一份完整快照（`snapshotSocketPort`），它依赖的引擎功能还没有进入 vLLM 的正式版本。

llm-d v1.1.0 的 `guides/precise-prefix-cache-routing` 因此写明精确索引不是 HA 安全的，只跑一个副本；PD 分离的 guide 也是 `replicas: 1`。结论：**按"一个池一个活跃 EPP"来规划，要高可用就用 Active-Passive**（切换要等新的 leader 选出来，这段时间配 `FailClose` 就是全部失败，要在「中断」和「暂时不按状态选副本」之间选一个），把单个 EPP 的容量作为池的容量上限之一（第八章）。用近似前缀、不依赖 flow control 的池，可以试 Active-Active 加 syncer。

### 7. 另一种 EPP：Dynamo 的路由器

llm-d-router 不是唯一能接在 `InferencePool` 后面的 EPP。[Dynamo](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html#七dynamo) 平时用自带的 Frontend 当入口，不需要 Gateway API；要接到已有的网关后面时，它把同一个路由器做成 EPP，按同样的 `ext_proc` 协议回答「发给哪个 Pod」。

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

上一节的例子放到 Dynamo 里：10:00 新起的副本 Y 会先从 r1 拿到完整的前缀索引，9:00 写入的 system prompt 也在里面，所以 X 和 Y 的判断一致。代价是每个 worker 都要多维护一份自己的索引，这也是它只能配 Dynamo worker 的原因之一。

**用之前要知道**：

- **只能有一处选 worker。**接了 EPP，sidecar 必须是 `direct` 模式，否则 Frontend 会把 EPP 的选择再改一遍。
- **EPP 挂了，请求会失败**：operator 生成的 pool 不写 `failureMode`，按 API 的默认值就是 `FailClose`。
- **没有 Gateway API 的需求就别加这一层。**Dynamo 官方建议直接用 Frontend 路由，少一跳，也少一套组件。
- **给原版 vLLM 单独配 Dynamo 的 EPP** 还是实验功能，没有随正式版发布。

本篇后面的租户优先级和公平排队都以 llm-d-router 为准。换成 Dynamo 的 EPP 时，`InferenceObjective` 和公平 ID 这两个头不起作用，要改成把每个租户映射到一个 `policy_class`。例如两类的 `quantum` 设成 750 和 250，都在排队时，按未命中缓存的输入 token 计，两类的出队量是 3 : 1。

## 五、协议与租户：OpenAI 协议、模型名与身份

### 1. OpenAI 协议作为路由键

事实标准是 OpenAI 的 `/v1/chat/completions` 与 `/v1/completions`。vLLM v0.35.0 的请求模型在 `vllm/entrypoints/openai/chat_completion/protocol.py` 的 `ChatCompletionRequest`：`model: str | None`、`messages`、`stream: bool | None = False`、`stream_options: StreamOptions | None`（`entrypoints/generate/base/protocol.py`：`include_usage`、`continuous_usage_stats`）、`max_completion_tokens`（`max_tokens` 标为 deprecated）。响应的 `UsageInfo` 有 `prompt_tokens`、`completion_tokens`、`total_tokens`、`prompt_tokens_details.cached_tokens`。

对网关来说这份协议有三处不便：

1. **路由键在请求体里**：`model` 是 JSON 字段，`HTTPRoute` 的 match 只看 path、header、query。所以要有一个组件先读 body、把 `model` 提到 header 里——GIE 的 `1964-pluggable-bbr-framework` 提案（Draft）描述的 body-based router 注入 `X-Gateway-Model-Name`；llm-d v1.1.0 实际使用的是独立仓库 `llm-d-inference-payload-processor`（IPP），它按带 `inference.llm-d.ai/ipp-managed: "true"` 标签的 ConfigMap 里的 `baseModel` 与 `adapters` 列表，把请求体里的 `model` 映射到基础模型名并注入 `X-Gateway-Base-Model-Name` 头，`HTTPRoute` 再按这个头匹配到对应的 `InferencePool`（`guides/multi-model-routing`）。LoRA 名也在这张表里——`"model": "food-review-1"` 会被映射到它的基础模型的池，池内再由 EPP 的 `lora-affinity-scorer` 选副本。
2. **流式响应是 SSE**：`text/event-stream`，每行 `data: {...}`，以 `data: [DONE]` 结束，连接可能持续几分钟，网关不能按普通 HTTP 响应缓冲。
3. **`model` 字段同时是路由键和引擎参数**：vLLM 用它选 LoRA adapter（`--lora-modules` 注册的名字或动态加载的名字），所以网关改写它（版本重定向）时要保证改写后的名字引擎认识。

### 2. 协议归一

EPP 的 `requestHandler.parsers` 默认开五个：`openai-parser`、`anthropic-parser`、`vllmhttp-parser`、`systemone-parser`，最后是兜底的 `passthrough-parser`，它放行前几个都不认识的路径、不解析内容（`framework/plugins/requesthandling/parsers/`）。前几个 parser 的职责是从各自协议的 body 里取出 `model`、prompt / messages、`max_tokens` 类字段供调度使用（`openai.go` 的 `MaxOutputTokensFromPayload(bodyMap, "max_completion_tokens", "max_tokens")`），实现 `ModelNameRewriter` 以便改写模型名，并从响应里解析 `usage`。这一层做的是**理解**协议而不是**转换**协议：EPP 不把 Anthropic 请求翻成 OpenAI 请求再发给 vLLM。真正的协议转换（对客户端统一暴露 OpenAI、对上游可能是 OpenAI、Anthropic 或第三方 API）是 AI 网关（Agent Router、agentgateway 这类）的工作，在 `HTTPRoute` 之前。平台内部的建议是**只对引擎暴露 OpenAI 协议**，把多协议留给最外层。

### 3. 租户识别与信任边界

租户身份进入这条链路的方式是 header。llm-d-router `pkg/epp/metadata/consts.go` 定义了 EPP 读取的控制头（统一用 `x-llm-d-*` 前缀；`x-gateway-inference-*`、`x-gateway-model-name-rewrite`、`x-slo-*` 是标为 deprecated 的别名，仍可读，同时出现时 `x-llm-d-*` 胜出）：

| header | 用途 | EPP 里的消费者 |
|---|---|---|
| `x-llm-d-inference-objective` | `InferenceObjective` 的名字（同 namespace） | `Director.getInferenceObjective` → `spec.priority` |
| `x-llm-d-inference-fairness-id` | flow control 的流 ID；缺省 `default-flow` | `Director.HandleRequest` → `InferenceRequest.FairnessID` |
| `x-llm-d-inference-ttl` | 这个请求在 flow control 里最多排多久 | flow control 的 TTL，覆盖 band 与全局的默认值 |
| `x-llm-d-model-name-rewrite` | 每请求覆写目标模型名 | `modelRewriteIfNeeded` |
| `x-llm-d-slo-ttft-ms` / `x-llm-d-slo-tpot-ms` | 请求的延迟目标 | `latency-slo-admitter`、`slo-deadline-ordering-policy` 等 |

Table: EPP 读取的租户控制头

这几个头**任何客户端都能自己写**。llm-d `guides/flow-control/README.md` 用一段 WARNING 给出信任边界的正确做法：外层 API 网关（或 Envoy 的 `ext_authz` filter）**先剥掉**请求里所有 `x-llm-d-*` 头及其弃用别名（`x-gateway-destination-endpoint*` 这类 EPP 协议头不在剥除范围），**再**验证 API key 或 JWT，从凭证里取出租户与等级，**然后**注入权威的 `x-llm-d-inference-fairness-id` 与 `x-llm-d-inference-objective`。这一步在 GIE 的分层里明确属于 "auth handled upstream"（`1199` 提案的 Non-Goals："IGW implementing a custom auth mechanism"）。

于是租户模型是两层的：**外层**（认证层）把 API key → 租户 → (fairness ID, objective 名, 配额档) 三元组；**内层**（EPP）只认 fairness ID 与 objective，不知道 API key 是什么。mini-platform 里认证层是一个几十行的 Envoy `ext_authz` 兼容服务或一个网关 filter，它读第五节的策略文件做映射与预扣，本篇不给它的代码，只给它执行的规则。

### 4. `InferenceObjective`、优先级与 flow control

`InferenceObjective`（llm-d-router `apix/v1/inferenceobjective_types.go`，`llm-d.ai/v1`）说明两件事：优先级是多少，对哪些池生效。`spec.priority *int32` 越大越优先，允许负值，未设视为 0；池用 `spec.poolRefs[]` 列名字（1～16 个），或用 `spec.poolSelector` 按标签选，至少写一个。类型注释把语义写死了：**"flow control will always allow requests of higher priority to be served first. Fairness is only enforced and tracked between requests of the same priority."** 也就是优先级之间是严格的，公平只在同一优先级内。llm-d `guides/flow-control/objectives.yaml` 的三档：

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

flow control（`pkg/epp/flowcontrol/`，`featureGates: ["flowControl"]` 打开，默认关）在 `Admit` 处生效：饱和检测器（`concurrency-detector` 按在途请求数，`utilization-detector` 按抓到的 KV / 队列指标；后者受指标滞后影响，`guides/flow-control/README.md` 建议生产用前者）判断池是否饱和；未饱和直接放行（work-conserving，不会在 GPU 有余量时人为限流）；饱和时请求进入按 `priority` 分的 band，band 内按 `fairnessPolicyRef` 在流之间选（`round-robin-fairness-policy` 轮转各 fairness ID；`global-strict-fairness-policy` 忽略流、全局排序；`weighted-fair-share-fairness-policy` 按权重分，见本章第 6 节），流内按 `orderingPolicyRef` 选（`fcfs-ordering-policy` 先到先服务；`edf` / `slo-deadline` 按截止时间）。每个 band 有 `maxRequests` / `maxBytes` 上限，排队也有时限 `defaultRequestTTL`（默认 60 s）。`enableEviction: true` 时，高优先级请求被饱和挡住，可以把在途的负优先级请求杀掉腾位。

被拒的响应大多带 `x-llm-d-request-dropped-reason` 头（没有归类的内部错误不带）。状态码只有 400、429、500、503 几种，要知道为什么被拒得看这个头：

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

`rejected-*` 都没有消耗 GPU，`evicted` 已经算了一部分。监控要把 429 和 503 分开：429 上升是限额或过载，503 上升先查副本，再查客户端超时——客户端等不及断开也记成 503，它不说明后端坏了。对应的源码是 `pkg/epp/requestcontrol/admission.go` 的 `translateFlowControlError`。

![flow control 的队列结构：按优先级分 band，band 内每个租户一条队列](/img/in-post/model-gateway-flow-control-queues.svg)

**说明**：

- 队列是两级的：先按 `priority` 分 band，band 内每个 fairness ID 一条队列。图里画的是下表 tick 0 的状态。
- ①②③ 是出队时的三层选择：band 之间严格优先，band 内在各条流之间轮转，流内先到先出。
- 队列全在 EPP 的进程内存里，所以公平与优先级只在一个 EPP 进程看到的流量内成立。

下表是这几条规则叠在一起、在一次过载里的表现。假设池已饱和、每个 tick 恰好释放 1 个在途槽位；A 是 `premium-traffic`（band 100），B、C 是 `standard-traffic`（band 0，两个 fairness ID），D 是 `best-effort-traffic`（band -10，`maxRequests` 缩成 2 便于演示）；TTL 缩成 8 tick。记法 `B3` = fairness ID B 有 3 个请求在排队；每行是该 tick 处理完到达与出队后的队列状态：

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

从表里可以直接读出三点：

1. **优先级之间严格优先**——tick 5 新到的 A 越过已经等了 5 个 tick 的 B。它只在排队时插队，不会中断已经在生成的请求；要中断，得另开 `enableEviction`，而且只对负优先级有效；
2. **公平只在 band 内**——B 有 4 个请求、C 只有 1 个，轮转时仍是一人一个，C 不会被 B 的数量淹没；
3. **负 band 在饱和期间几乎拿不到槽位**——所以它的 `maxRequests` 与 TTL 应该配小，让 best-effort 请求快速拿到 `rejected-*` 去重试或降级，而不是在队列里占着内存等 60 s。

回到"A 的配额是 B 的三倍"：上面的配置里 A 在 band 100、B 在 band 0，得到的是 **A 永远先走**，不是 3 : 1。要在排队时按 3 : 1 分，得把两个租户放进同一个 band，再换一种公平策略，见本章第 6 节。

### 5. 每租户每模型的配额：规则表与策略文件

外层配额是设计题。三个维度都要有，缺一个就有绕过的办法：

| 维度 | 限什么 | 为什么需要 | 缺了会怎样 |
|---|---|---|---|
| RPM（请求/分钟） | 请求到达率 | 防止大量小请求把 EPP、网关、tokenizer 打满；这些开销与 token 数无关 | 一个租户每分钟发 10 万个 1-token 请求，TPM 很低但 EPP CPU 打满 |
| TPM（token/分钟） | 输入 + 输出 token 的消耗率 | 与 GPU 时间最接近的量纲；账单的单位 | 按 RPM 限的 600 个 30k-token 请求 = 1800 万 token/分钟 |
| 并发（在途请求数） | 同时占用 KV cache 的请求数 | KV cache 是并发的函数不是速率的函数；一个租户开 2000 个慢流就把所有副本的 KV 占满 | TPM 未超但所有新请求排队 |

Table: 每租户每模型配额的三个维度

TPM 和并发之间还有一层：并发 × 每请求上下文长度 ≈ 占用的 KV token 数，这才是真正的"GPU 内存配额"。有的平台直接限"在途 token 数"（并发请求的 `prompt_tokens + max_completion_tokens` 之和）——这是最贴近资源的量纲，但对客户端最不直观。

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

这些限制是**每租户每模型**的，而不是每租户总量的。两个模型的池是两组 GPU，一个租户在 7B 池上的用量不应吃掉它在 70B 池上的额度；反过来，总量配额（一个租户一个月花多少钱）是预算管理的事，本篇不展开。

### 6. 「三倍」由谁执行：外层 TPM、按权重公平与 `qos-contract`

外层的 TPM 桶限的是每个租户**最多发进来多少**。两个租户都没超额、加起来却超过池的能力时，请求会在 EPP 里排队，这时按什么比例服务，TPM 管不到。llm-d-router v1.1.0 有两个插件补这一段，都是 Alpha，都要 `--allow-experimental-plugins`。

**按权重公平：`weighted-fair-share-fairness-policy`。**它给 band 里每条流记一个"虚拟服务量"。一个请求完成时：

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

![按权重公平的 8 次出队：A 走 6 个请求，B 走 2 个](/img/in-post/model-gateway-weighted-fair-share.svg)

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

**租户合约：`qos-contract`。**它在排队之前检查每个租户的四项约定：同时在途（含排队）的请求数、单请求的输入上限和输出上限、每日加权 token 预算。没超，按租户的档位进 band；超了，先降一档；已经在最低档才拒绝，大小超了返回 400，并发或日预算超了返回 429。

**说明**：

- 默认 `mode: report-only`，只记指标，不改任何请求；改成 `enforce-limits` 才生效；
- **没有 TPM。**时间窗口只有一个固定的 UTC 日，北京时间早上 8 点清零，一个租户可以在第一个小时花完全天预算；
- 计数在内存里，每个 EPP 副本一份，重启后日预算从头算起；
- 租户 ID 默认取自 `x-llm-d-inference-fairness-id` 头，它自己不做认证。

**三者的分工**：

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

**例子**：设池每分钟能处理 240 万 token，两个租户的请求构成相同，配额按上面的策略文件，A 300 万、B 100 万。

| 场景 | 外层 TPM 放行 | 池里发生什么 | 每分钟 A : B |
|---|---|---|---|
| 两个都打满 | A 300 万，B 100 万 | 400 万 > 240 万，排队，按权重分 | 180 万 : 60 万 |
| A 空闲，B 打满 | B 100 万 | 不排队，权重不起作用 | 0 : 100 万 |
| A 空闲，B 打满，**没有外层 TPM** | 不限 | B 用满整个池 | 0 : 240 万 |
| 两个都打满，**同 band 用 round-robin** | A 300 万，B 100 万 | 一人一个请求，B 先用完额度 | 140 万 : 100 万 |
| 两个都打满，**A 在 band 100、B 在 band 0**（第 4 节的配置） | A 300 万，B 100 万 | A 严格优先，一家就能占满整个池 | 约 240 万 : 0 |

Table: 同一对租户在五种场景下各分到多少

最后一行里 B 按对半可以拿 120 万，但外层只放行 100 万，多出来的 20 万归 A。第一行持续下去队列会越来越长，超出的部分由 band 上限和 TTL 变成 429。

## 六、token 记账：预扣、结算与流式

### 1. 三种"配额"的量纲

核心问题问"配额"指什么。三个候选各自的位置：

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

### 2. 预扣与结算

外层配额执行器（认证层）在请求进入时不知道最终消耗，只能预扣再结算：

| 阶段 | 做什么 |
|---|---|
| 到达 | 估算输入 token：tokenizer（精确，有 CPU 成本）或字节数/4（粗，零成本）<br/>预扣 = 输入估算 + min(`max_completion_tokens` 或缺省值, 单请求上限 `maxCompletionTokensCap`)<br/>若 租户.tpm 余量 < 预扣 或 并发 ≥ 上限 或 rpm 超 → 429（网关生成，未进 EPP）<br/>否则 扣减 tpm 令牌桶、并发 +1，**把请求里的 `max_completion_tokens` 改成预扣用的那个值**，注入 `x-llm-d-*` 头，放行 |
| 响应结束 | 读 usage：`prompt_tokens`、`completion_tokens`（、`prompt_tokens_details.cached_tokens`）<br/>实际 = `prompt_tokens` + `completion_tokens`<br/>退还 预扣 − 实际（可能为负：输入估算偏低时补扣）；并发 −1；写账单事件 |

Table: 预扣与结算的两步

改写 `max_completion_tokens` 这一步不能省。只限制预扣、不改请求，客户端填 32k 时只扣了 8k，引擎仍会生成到 32k，多出的部分要等结算才扣得到。

**例子**：把这两步放到一个租户的桶上，连续走几个请求。取租户 B 在 `llama-70b` 上的规则，为便于看清把桶余量缩到 20,000、并发上限缩到 2，忽略桶的按分钟补充。预扣 = 输入估算 + min(`max_completion_tokens` 或缺省 1024, 单请求上限 8192)。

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

![租户 B 的 TPM 桶：预扣、结算与两种 429](/img/in-post/model-gateway-quota-bucket-timeline.svg)

**说明**：

- 每根柱子是那一步之后的余量；红色虚线块是这一步扣掉的，绿色虚线块是这一步退还的。
- t=1 的预扣 10,096 里有 4,096 是还没生成的输出，t=5 断开时按实际的 7,250 结算，退回 2,846。
- 两根底色发红的柱子没有变化：请求被 429 拒绝，桶和并发都不动，请求也没有进 EPP。

t=2 与 t=6 是两种不同的拒绝：前者余量足够但 KV 占用（并发）到顶，后者并发有空但速率额度不够——只限一个维度就会漏掉另一种。t=5 依赖 `continuous_usage_stats`，否则只能按已转发的 chunk 数估 completion；t=7 的补扣说明预扣只是估算，账本以 `usage` 为准。按 `max_completion_tokens` 全额预扣最安全，但客户端常填一个很大的默认值（4096、8192），会让 TPM 配额看起来瞬间用完；按历史平均输出预扣更平滑，但突发的长输出可以短时超配额。`maxCompletionTokensDefault` 与 `maxCompletionTokensCap` 是这个取舍的两个旋钮。

输入 token 的估算精度决定退还量的方差。EPP 自己在这一步有工具：`token-producer` 的 `estimate` 后端不调用 tokenizer，按字符估算；精确分词要调引擎的 `/v1/chat/completions/render`。外层配额执行器可以复用同样的思路：估算用于预扣，精确值等 `usage`。

### 3. 流式断开与 `usage` 的可靠性

`usage` 在非流式响应里总是有；流式响应里**默认没有**——只有请求带 `"stream_options": {"include_usage": true}` 时，vLLM 才在 `[DONE]` 之前多发一个 `choices` 为空、只有 `usage` 的 chunk（llm-d-router `parsers/openai/openai.go` 的注释描述了这个格式，`ParseResponse` 在流结束时从中取 usage）。所以**网关必须替客户端补上 `stream_options.include_usage`**（客户端没写就加，写了 `false` 也改成 `true`），否则流式请求一个 token 都记不到。这件事有三个地方可以做：

| 在哪里补 | 怎么开 | 谁看得到 `usage` |
|---|---|---|
| 外层网关改请求体 | 网关自己实现 | 外层、EPP、客户端 |
| 引擎强制输出 | vLLM `--enable-force-include-usage` | 外层、EPP、客户端 |
| EPP 改请求体 | `requestHandler.requestStreamUsage: true`（默认关） | **只有 EPP**：它转发前把客户端没要的 usage chunk 去掉 |

Table: 流式 `usage` 在哪一层补上，谁能看到

计费在外层做时，只开第三种不够：外层收到的流里没有 `usage`。它适合让 EPP 自己的指标和按权重公平记得准。

`continuous_usage_stats: true` 让每个 chunk 都带累计 usage，代价是每个 chunk 大几十字节，收益是中途断开时最后一个 chunk 里就有截止那一刻的精确计数。

断开的三种情形：

| 情形 | 引擎侧发生了什么 | 怎么记 |
|---|---|---|
| 排队中断开 | 请求还在 EPP 的 flow control 队列里，未到引擎 | EPP 记为 503 `rejected-context-cancelled`；不计费、退还全部预扣 |
| 生成中客户端断开 | 网关关闭上游连接，vLLM 收到断开后中止该请求（释放 KV）；已生成的 token 已经花了 GPU | 按已生成计费：`continuous_usage_stats` 下用最后一个 usage<br/>否则按已转发的 SSE chunk 数（vLLM 默认每 chunk 一个 token 的增量，近似）<br/>输入按 prompt 全额 |
| 生成中上游断开（Pod 重启） | 引擎没了，客户端收到半截流 | 输入是否计费是策略问题；建议只记不扣，并对这类事件告警：GPU 花了，用户却没拿到完整结果，不能算进 goodput |

Table: 流式断开的三种情形与记账

EPP 在响应路径上记的是指标而不是账单：`HandleResponseBody` 从 usage 里取值调 `metrics.RecordInputTokens` / `RecordOutputTokens` / `RecordPromptCachedTokens`，暴露为 `llm_d_epp_request_input_tokens`、`llm_d_epp_request_output_tokens`、`llm_d_epp_request_cached_tokens` 三个 histogram，标签有 `model_name`、`target_model_name`、`fairness_id`、`priority` 和 `api_surface`（`pkg/epp/metrics/llm_d_router_metrics.go` 的 `modelLabelsWithFairnessPriority`）。这意味着**按租户（fairness ID）× 模型 × 优先级的 token 用量在 EPP 的 `/metrics` 上已经有了**，可以直接做 PromQL 的对账；但 histogram 不是账本，丢一次抓取就丢一段，账单级的记录仍要在网关的访问日志或专门的事件流里做。

**`cached_tokens`**：命中前缀缓存的输入 token 几乎不消耗 prefill 算力，API 厂商普遍对它打折。有了 `prompt_tokens_details.cached_tokens`，平台可以把"输入 token"拆成命中与未命中两种单价——这同时是给租户的一个正向激励：把 system prompt 放前面、保持会话连续，账单会变便宜，命中率也会变高。

## 七、版本灰度与 LoRA 路由

### 1. 池间灰度：`HTTPRoute` 权重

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

回滚是把 `weight` 改回 100 / 0，生效时间是网关配置下发的秒级；旧池保留到确认稳定再删（"Preserve rollback capability"）。这个机制的 LLM 特有问题是：**权重分流是按请求随机的，两个池的 prefix cache 互不相通**。一个多轮对话的第 5 轮有 10% 概率被分到 FP8 池，那里没有它的缓存，全量 prefill；第 6 轮又回到 BF16 池。灰度比例越接近 50% 这个问题越严重。三种缓解：

1. 按会话 / 租户定向（下一节），让分流的粒度是"用户"而不是"请求"；
2. 灰度期间接受命中率下降，用 `cached_tokens` 指标量化损失；
3. 或者在池内做灰度（`InferenceModelRewrite`，下一节）：请求不换池、不换 EPP。它要求同一引擎进程能同时服务两个 `model` 名（LoRA 场景成立，BF16 / FP8 两套权重通常不成立），而且同样要让一个会话固定在一个版本上，因为前缀缓存按 adapter 分开。

### 2. 池内灰度：`InferenceModelRewrite`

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

EPP 在 `modelRewriteIfNeeded` 里按规则改写请求体的 `model`，改写后的名字进入调度（`lora-affinity-scorer` 用它查副本上是否已加载）与指标（`target_model_name` 标签）。`rules[]` 按顺序首个匹配生效；多个 `InferenceModelRewrite` 指向同一池时 Exact 匹配优先于空 `matches`（全匹配），再按创建时间。llm-d `guides/rollouts/adapter-rollout.md` 用它做 LoRA 的 90/10 → 100 切换。这一层的回滚同样是改权重，不用动 Pod。但是**两个 adapter 版本不能共用前缀缓存**：LoRA 改了注意力层的权重，同一段前缀算出的 KV 就不同，所以 vLLM 把 adapter 的名字和路径放进每个 KV block 的哈希（`vllm/v1/core/kv_cache_utils.py` 的 `_gen_lora_extra_hash_keys`）。切到 v2 的会话，第一次要重新算整段 prefill。

两层灰度在对象上的落点、以及它们与前缀缓存边界的关系，放在一张图里（下一节的 header 定向也画在其中）：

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

**说明**：一个请求只要跨过 `HTTPRoute` 这一层的分流，就换了一个 EPP 和一套前缀索引——rule 2 的 10% 分流对多轮会话来说是 10% 的全量 prefill；rule 1 按 header 定向把"用户"而不是"请求"作为分流粒度，同一用户始终在一个池里。`InferenceModelRewrite` 的分流发生在 EPP 之后、同一个池之内，两版 adapter 共用基础模型的权重和同一个 EPP，但前缀缓存按 adapter 分开：请求换到另一版时要重新 prefill，同一会话应该固定在一个版本上。

### 3. 按 header 或租户定向与回滚

"内部员工先用新版本"、"某个租户固定用 FP8"，用 `HTTPRoute` 的 header match 做：一条 rule 匹配 `x-canary: fp8`（或认证层按租户注入的 `x-tenant-tier: internal`）指向 FP8 池、权重 100；下一条 rule 不带 header 匹配、按 90/10。Gateway API 规定 rule 按最具体的 match 优先，所以带 header 的先命中。这比随机权重更适合 LLM，因为定向的粒度是用户，一个用户的所有请求都在同一个池里，缓存亲和得以保持。回滚是删掉那条 rule。

不管哪种方式，灰度期间要盯的指标是**分池的** TTFT / TPOT 分位数与 `cached_tokens` 比例，以及**按 `target_model_name` 分的**错误率——FP8 版本的质量回归在指标上表现为用户重试增多而不是错误码，所以还要看同一 fairness ID 的请求率是否异常上升。

### 4. LoRA：动态加载与按 adapter 路由

vLLM v0.35.0 的 LoRA 有两条加载路径：启动时 `--enable-lora --max-loras N --lora-modules name=path`（`vllm/entrypoints/common/cli_args.py` 的 `lora_modules`，值为 `LoRAModulePath{name, path, base_model_name}`）；运行时 `POST /v1/load_lora_adapter` / `/v1/unload_lora_adapter`（`vllm/entrypoints/serve/lora/api_router.py`，需要环境变量 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`），或者更省事的 `VLLM_PLUGINS=lora_filesystem_resolver` + `VLLM_LORA_RESOLVER_CACHE_DIR=/adapters`，让引擎在收到未知 `model` 名时到目录里找同名 adapter 自动加载（llm-d `guides/rollouts/adapter-rollout.md` 用的就是这条）。`--max-loras` 限制同时驻留 GPU 的 adapter 数，超过就要换出。

网关这一层的两件事：**池的选择**由 IPP 的 `adapters` 列表把 adapter 名映射到基础模型的池（5.1）；**副本的选择**由 `lora-affinity-scorer` 按 `vllm:lora_requests_info` 的 `running_lora_adapters` / `waiting_lora_adapters` / `max_lora` 打分：有请求在用这个 adapter 1.0、没有但还有空位 0.8、满了 0.0。（代码里还有一档"等待加载"0.6，用现在的 vLLM 走不到：等待中的 adapter 已经算进正在用的那一档。）llm-d-router `docs/plugin-metric-protocol.md` 承认这个算法"highly biased towards vLLM's current dynamic LoRA implementation"。一个几十个 adapter 的多租户微调场景里，权重可以这样设：`lora-affinity-scorer` 的权重要高于负载类 scorer（第四章的示例配置只有少量 adapter，所以只给了 1），因为换入一个 adapter 的代价（从磁盘读几百 MB、占显存）通常大于多排几个请求的代价；但也不能压过 `prefix-cache-scorer`，因为 adapter 亲和与前缀亲和往往指向同一个副本（同一租户的请求既用同一 adapter 又共享 system prompt），冲突时前缀命中省的是 prefill 时间，更直接。

## 八、多集群与网关自身的容量

### 1. `InferencePoolImport`：状态以检出为准

GIE v1.6.2 的 `apix/v1alpha1/inferencepoolimport_types.go` 定义了 `InferencePoolImport`（`inference.networking.x-k8s.io/v1alpha1`，`site-src/api-types/inferencepoolimport.md` 标注为 Alpha）。它**没有 `spec`，只有 `status`**——`status.controllers[]` 每项记 `name`（管理它的控制器）、`exportingClusters[].name`、`parents[]`（复用 v1 的 `ParentStatus`）与 `conditions`。它不是用户写的，是控制器根据其他集群导出的 `InferencePool` 在本集群里同名同 namespace 地创建的；用户能做的是让 `HTTPRoute.backendRefs` 指向它。

导出侧的机制在 `docs/proposals/1374-multi-cluster-inference/README.md`（状态 **Draft**）：在 `InferencePool` 上加注解 `inference.networking.x-k8s.io/export: ClusterSet`，实现（Hub/Spoke 或 Push/Pull 两种拓扑）把它镜像成各成员集群的 `InferencePoolImport`；`InferencePool.status` 里用 `Exported` condition（`InferencePoolConditionExported`，v1 类型里已有此常量）表示导出状态。数据路径有两种模式：**Endpoint Mode** 由导入集群的网关直接路由到导出池的 EPP 选出的 Pod（要求跨集群 Pod 网络可达）；**Parent Mode** 路由到导出池的 Gateway（要求 Gateway 之间可达）。选哪个导出池是实现自定义的（就近、容量溢出等）。

所以对"多集群"的准确表述是：**API 有了（alpha、status-only），提案是 Draft，conformance 不覆盖，v1.6.2 的仓库里没有参考实现**。生产上跨集群的 LLM 路由今天仍靠上层 DNS / 全局 LB 做粗粒度分发，每个集群内部再用本篇的机制。

### 2. llm-d-router 的 `multicluster-*` 插件

llm-d-router 从另一个方向接近这个问题：`pkg/epp/framework/plugins/README.md` 的 "Multi-cluster variants" 一节描述了一组把"候选 endpoint"从 Pod 换成**集群**的插件——`multicluster-file-discovery` 从文件发现对等集群、`multicluster-metrics-data-source` + `multicluster-metrics-extractor` 抓取每个集群的池级聚合指标、`multicluster-kv-cache-utilization-scorer` / `multicluster-queue-scorer` / `multicluster-prefix-cache-scorer` / `multicluster-session-affinity-filter` 在集群之间打分。这是一个"集群级 EPP"：先选集群，再由集群内的 EPP 选 Pod。它与 `InferencePoolImport` 不冲突（一个在选谁、一个在怎么表达对象），但两者都还不是 well-lit path。

### 3. 网关与 EPP 自身的容量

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

所以一个 100 副本的池配一个 EPP 时，EPP 自己就是一个 8～32 核、几十 GiB 的工作负载（`docs/operations.md` 的 Helm 示例给 EPP `cpu: "32"`），要按第四章 6 节的 HA 限制规划。

网关层的高可用与普通 Gateway 一样（多副本 + LB），但要注意两点：

1. `HTTPRoute.timeouts.request` 要关掉或设到分钟级，否则长流被网关切断；
2. 网关滚动升级时在途的流式连接会断，客户端要能重试，账单要按 6.3 的规则处理。

## 九、回答核心问题：两个租户同时打满

![两个租户同时打满时的三道关：能不能进、先服务谁、排在哪个副本](/img/in-post/model-gateway-two-tenants.svg)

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
| 断开怎么算 | 认证层 + EPP | 排队中断开退全部预扣<br/>生成中断开按已生成结算（`continuous_usage_stats` 或 chunk 数）<br/>`usage` 靠网关强制 `include_usage` | 见第六章第 3 节 |

Table: 两个租户共用副本的决策规则表

如果要在**空间上**隔离两个租户（B 的突发不能影响 A 的 TTFT，哪怕 A 有余量），那就不是配额问题而是**两个池**：A 独占 3 个副本的池、B 用 1 个副本的池，各自一条 `HTTPRoute` 按租户头匹配。代价是 A 空闲时 B 用不上那 3 个副本——这正是总纲取舍线里"隔离 vs 利用率"在网关层的形态。

## 十、代价与边界

### 1. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎需求 | K8s 空缺 | 平台机制 | 代价 |
|---|---|---|---|
| 请求到达时按每副本 KV / 队列状态选副本 | `Service` 与 `HTTPRoute` 后端只能轮询 / 随机 / 按权重 | `InferencePool` 作为 `HTTPRoute` 后端 + EPP 经 ext_proc 每请求选 endpoint | 每个请求多一次 gRPC 往返（EPP 延迟直接进 TTFT）<br/>EPP 是新的单点与容量上限<br/>`FailClose` 下 EPP 挂了流量全断 |
| 同一前缀去同一副本 | 亲和只有 ClientIP | `approx-prefix-cache-producer`（EPP 记账）或 `precise-prefix-cache-producer`（引擎 KV 事件） | 近似方案会猜错<br/>精确方案要每 Pod 一条 ZMQ 订阅、EPP 内全局索引、与引擎一致的分词、与引擎匹配的 block size<br/>EPP 多副本时，近似索引各记各的，精确索引在晚启动的副本上缺条目 |
| 不把请求送到过载副本 | 健康检查只知道活着 | `utilization-filter`、`queue-scorer`、`kv-cache-utilization-scorer`；flow control 的饱和检测 | 依赖 50 ms 一次的指标抓取，有滞后（`utilization-detector` 的问题）；阈值需要按模型与硬件调 |
| 多租户下高优先级先服务、同级公平 | 没有请求排队的概念 | `InferenceObjective.spec.priority` + flow control 的 band / fairness / ordering | 排队在 EPP 内存里<br/>按权重的公平是 Alpha，只在排队时、同一个 band 内生效<br/>队列与公平记账每副本独立<br/>打开后改变饱和时的行为，要重新调 TTL 与 band 上限 |
| 按 token 而不是请求限流与计费 | 限流按请求 / 字节 | 外层认证层的 TPM 令牌桶 + 预扣 / 结算；网关强制 `stream_options.include_usage` | 预扣值不准导致配额抖动<br/>断开时的计数是近似的<br/>GIE 和 llm-d 不提供，要另接 LiteLLM、Agent Router 一类 AI 网关或自己写 |
| 同一模型名多版本灰度 | 权重分流不感知会话与缓存 | 池间 `HTTPRoute` 权重 / header 定向；池内 `InferenceModelRewrite` | 池间灰度打散前缀缓存；池内灰度要求同一引擎能服务两个版本（LoRA 成立，量化版本不成立） |
| 按 adapter 选副本 | — | IPP 的 adapter → 基础模型映射 + `lora-affinity-scorer` | 算法偏向 vLLM 的实现；`--max-loras` 与换入代价要与前缀亲和权衡 |
| 跨集群容量共享 | MCS alpha 且不知 GPU | `InferencePoolImport`（alpha、status-only、Draft 提案）；`multicluster-*` 插件 | 尚无稳定 API 与参考实现；生产仍靠上层 LB |

Table: 引擎需求、K8s 空缺、平台机制与代价

### 2. 什么时候不该上这一层

- **单模型、单租户、副本数 ≤ 2**：轮询的损失有限，一个 `Service` 足够。EPP、Gateway 控制器、IPP 三个新组件的运维成本高于收益。
- **请求之间没有共享前缀**（每个请求都是独立的短 prompt）：前缀亲和是空操作，只剩负载感知；这时 `utilization-filter` + `queue-scorer` 的收益仍在，但可以先用 Standalone 模式跑 EPP，不引入 Gateway API。
- **对 TTFT 极端敏感且 EPP 无法与网关同节点部署**：ext_proc 的往返加在每个请求上；测量它（EPP 的 `llm_d_epp_scheduler_e2e_duration_seconds` 一类指标）再决定。
- **要求任何时刻都精确拿三倍**：按权重公平是 Alpha，成本在请求结束时才记，每个 EPP 副本各记各的，只保证持续排队时长期接近 3 : 1。要硬性保证就给两个租户各建一个池。
- **需要跨集群路由**：等 `InferencePoolImport` 出 beta，或用上层 LB。

本篇所有机制都建立在**引擎按 model server protocol 暴露指标和 OpenAI 接口**这个前提上。一个不给 `KVCacheUtilization` 的引擎，对应的打分器给所有副本同分，选择只由其余打分器决定；一个不实现 `usage` 的引擎，token 计费只剩 chunk 计数。引擎开发者的接口清单在第二章 3 节，它不长。

## 十一、实践：mini-platform/gateway/

```text title="mini-platform/gateway/ 目录"
mini-platform/gateway/
├── inferencepool.yaml        第三章 3 节：InferencePool llama-70b-bf16（selector app=vllm-llama-70b,variant=bf16；EPP Service 9002；FailClose）
├── httproute.yaml            第三章 3 节：HTTPRoute 按 X-Gateway-Base-Model-Name 匹配 → InferencePool；timeouts.request: 0s
├── epp-config.yaml           第四章 3 节：ConfigMap 里的 EndpointPickerConfig（flowControl 特性门、近似前缀索引、过载 filter + 四个 scorer、三档 priority band）
├── objectives.yaml           第五章 4 节：三个 InferenceObjective（premium 100 / standard 0 / best-effort -10）
├── tenants/
│   ├── quota-a.yaml          第五章 5 节：mini-platform 自定 TenantQuota（tpm 3M、并发 600、premium）
│   └── quota-b.yaml          tpm 1M、并发 200、standard
└── ttft-compare.py           下面
```

前置条件是[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html#3-完整的-scaledobject)里那个由 KEDA 扩缩的 70B 服务 `vllm-70b`（命名空间 `serve`；Pod 模板带 `app: vllm-llama-70b`、`variant: bf16` 两个标签，下面 `InferencePool` 的 selector 用它们；`--enable-prefix-caching`；端口 8000）、一个支持 GIE 的 Gateway 实现（按 llm-d `docs/infrastructure/gateway/` 任选一家）、能把请求体里的 `model` 提成 `X-Gateway-Base-Model-Name` 头的 IPP（[第三章第 3 节](#3-完整的-inferencepool--httproute)的 `HTTPRoute` 按这个头匹配；只有一个模型时，可以不装 IPP，删掉那条 `headers` 匹配）、GIE 的 CRD（`kubectl apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/manifests.yaml`）、llm-d-router 的 CRD（`InferenceObjective` 等，`https://github.com/llm-d/llm-d-router/releases/download/v1.1.0/manifests.yaml`）、llm-d-router 的 EPP Deployment 与 Service（用 llm-d 的 router Helm chart 或手写，挂载 `epp-config.yaml`，`--config-file` 指向它，`--pool-name llama-70b-bf16`，配置里有 Alpha 插件所以加 `--allow-experimental-plugins`）。为了做对照，同时保留一个普通的 `Service` 指向同一组 Pod，通过网关的另一条 `HTTPRoute`（path `/rr/v1`，`backendRefs` 指向该 `Service`，加一条 `URLRewrite` filter 用 `ReplacePrefixMatch: /v1` 把前缀改回来，否则 vLLM 收到 `/rr/v1/…` 返回 404）暴露——这就是"轮询"那一侧。

**`ttft-compare.py` 做什么。** 模拟 N 个多轮对话（每个对话一个固定的长 system prompt + 逐轮追加的历史），把形状相同、内容不同的请求序列分别打到轮询入口和 InferencePool 入口，流式接收，记录每个请求的 TTFT（发出请求到收到第一个带 `content` 的 SSE chunk），输出两侧的 p50 / p90 / p99 与均值；同时从 `usage` 里读 `prompt_tokens_details.cached_tokens` 算命中率。只用标准库。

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
        "stream_options": {"include_usage": True},   # 6.3：流式必须显式要 usage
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

**预期看到什么**（定性；具体数字取决于模型、硬件与 `--conversations` 相对每副本 KV 容量的比例）：turn 0 两侧都是冷启动，TTFT 相近；从 turn 1 起，InferencePool 一侧的 `cache_hit` 比例应显著高于轮询侧（按默认参数模拟，6 轮合计按 token 算是轮询约 42%、InferencePool 约 80%；对话数超过每副本容量时轮询侧还会更低），要整段重算的请求明显变少，p50 TTFT 随之下降，p99 的差距更大——轮询侧的 p99 里混着送到 KV 最满的那个副本的请求。把 `--conversations` 调到远超 4 个副本总容量（例如 512），两侧的命中率都会掉下来，差距缩小：这是"前缀亲和的收益取决于工作集是否放得进缓存"的直接演示。把 `--concurrency` 调高到让某个副本饱和，然后对比两侧的错误数与 p99：InferencePool 一侧在 `utilization-filter` 与 flow control 的作用下，请求先在 EPP 里排队，队列满了或等满 60 秒才返回 429（带 `x-llm-d-request-dropped-reason`）。本文的配置要并发超过 4 × 128 才算饱和，只开几十个并发看不到。

**两租户 TPM 配额的验证**（依赖认证层已按 `tenants/*.yaml` 配置）：用 `--api-key sk-tenant-b` 再跑一遍，把 `--max-tokens` 调大让每分钟 token 数超过 B 的 `tpm: 1000000`，应看到 B 侧出现 429 而 A 侧同样负载不出现；同时在 EPP 的 `/metrics` 上 `llm_d_epp_request_input_tokens_count{fairness_id="tenant-b"}` 的增速在 429 出现后趋平。这一步验证的是外层配额；再把两侧同时打满、A 用 `premium-traffic`、B 用 `standard-traffic`，看 `llm_d_epp_flow_control_request_queue_duration_seconds` 按 `priority` 标签分开的分布——B 的排队时长应明显长于 A，这是内层优先级。最后把 A 也改成 `standard-traffic`、band 0 换成按权重公平，再同时打满：两个 `fairness_id` 的加权 token 增速（输入 + 2 × 输出）应接近 3 : 1，`llm_d_epp_weighted_fair_share_virtual_service` 里两条流应大致齐头并进。

到这里 mini-platform 有了一个能按模型路由、按副本状态选目标、按租户限额和排队的入口。它记下的每一个 token 数、每一次 429、每一个 `cached_tokens`，都是做账单和看板要用的原始数据。

## 十二、本文小结

### 1. 要点回顾

- **为什么**：轮询不看 KV 满不满、不看缓存在哪；64 会话 × 8k 的例子里，轮询让前几轮约一半的请求整段重算（0.5 s），前缀亲和降到几十 ms
- **分工**：
  - GIE v1.6.2：InferencePool（api/v1）、InferencePoolImport（apix/v1alpha1）、ext_proc 协议、lwepp、conformance
  - llm-d-router v1.1.0：EPP 实现、EndpointPickerConfig 与 InferenceObjective（llm-d.ai/v1）、InferenceModelRewrite（llm-d.ai/v1alpha2）
- **数据路径**：Gateway → HTTPRoute（header 匹配模型名）→ InferencePool → ext_proc → EPP → x-gateway-destination-endpoint → Pod
- **InferencePool**：selector（只有 matchLabels）/ targetPorts（1~8）/ appProtocol / `endpointPickerRef{name, port, failureMode=FailClose}`
- **EPP 流水线**：parse → 模型名重写 → InferenceObjective 取 priority → qos-contract（可选）→ fairness ID → flow control Admit → Locate → screener → data producer → admitter → 每 profile：filter → Σ w·clamp(score) → picker → prepareRequest
- **插件**：prefix-cache-affinity-filter / utilization-filter；prefix-cache-scorer / queue-scorer / kv-cache-utilization-scorer / lora-affinity-scorer / token-load-scorer；max-score-picker；disagg-profile-handler + prefix-based-pd-decider
- **前缀两法**：approx-prefix-cache-producer（EPP 记账，猜）vs precise-prefix-cache-producer（vLLM `--kv-events-config` ZMQ 事件，准；晚启动的 EPP 副本会缺条目，只跑一个活跃副本）
- **PD**：两个 profile，两个 header（x-gateway-destination-endpoint 给 decode，x-llm-d-prefiller-host-port 给 sidecar）
- **租户**：
  - 外层：API key / JWT → 剥 `x-llm-d-*` → 注入 fairness-id / objective；每租户每模型 RPM / TPM / 并发
  - 内层：priority 严格优先，同 priority 内轮转，或按权重（Alpha，只在排队时、单个 EPP 副本内）
  - 拒绝：限额与过载 429，没有副本或排队中断开 503，单请求太大 400；原因看 x-llm-d-request-dropped-reason
- **记账**：预扣 = 输入估算 + min(`max_completion_tokens`, 上限)；usage 结算；流式必须强制 `include_usage`；断开按已生成
- **核心问题**：
  - 能否进：TPM 桶（A 三倍）
  - 先服务谁：priority band → 同 band 内轮转，或按权重 3 : 1
  - 哪个副本：与租户无关，看前缀与负载
  - 配额 = token（一个 TPM 桶，输入 + 输出合计，计价时再分单价）+ 并发 + RPM；GPU 时间只做内部成本
- **灰度**：池间 HTTPRoute weight / header 定向（打散缓存）；池内 InferenceModelRewrite（LoRA 版本：不动 Pod，但换版本的会话要重新 prefill）
- **多集群**：InferencePoolImport alpha、status-only、提案 Draft；尚无稳定 API
- **容量**：Envoy CPU ∝ req/s；EPP 内存 ∝ 在途 × 输出长度；EPP 空闲 CPU ∝ Pod 数；EPP 一个池一个活跃副本

### 2. 本篇涉及的源码与 CRD 位置

| 主题 | 项目 / 路径 | 符号 |
|---|---|---|
| InferencePool | GIE `api/v1/inferencepool_types.go` | `InferencePoolSpec.Selector` / `TargetPorts` / `AppProtocol` / `EndpointPickerRef`<br/>`EndpointPickerRef.Group` / `Kind` / `Name` / `Port` / `FailureMode`<br/>`EndpointPickerFailOpen` / `EndpointPickerFailClose`<br/>`InferencePoolStatus.Parents`<br/>`InferencePoolConditionAccepted` / `ResolvedRefs` / `Exported`<br/>`InferencePoolReasonEndpointPickerRefMissing` |
| 共享类型 | GIE `api/v1/shared_types.go`、`api/v1/doc.go` | `LabelSelector.MatchLabels`、`AppProtocolHTTP` / `AppProtocolH2C`；`+groupName=inference.networking.k8s.io` |
| InferencePoolImport | GIE `apix/v1alpha1/inferencepoolimport_types.go`、`doc.go` | `InferencePoolImportStatus.Controllers`、`ImportController.Name` / `ExportingClusters` / `Parents` / `Conditions`；`+groupName=inference.networking.x-k8s.io` |
| EPP 协议 | GIE `docs/proposals/004-endpoint-picker-protocol/README.md` | `x-gateway-destination-endpoint`、`x-gateway-destination-endpoint-subset`、`x-gateway-destination-endpoint-served`、`envoy.lb`、`envoy.lb.subset_hint`、503 / 429 ImmediateResponse |
| 引擎协议 | GIE `docs/proposals/003-model-server-protocol/README.md` | `TotalQueuedRequests` / `TotalRunningRequests` / `KVCacheUtilization`、`vllm:lora_requests_info{max_lora,running_lora_adapters,waiting_lora_adapters}` |
| 提案 | GIE `docs/proposals/1199-inferencemodel-api-evolution`、`1374-multi-cluster-inference`、`1816-inferenceomodelrewrite`、`1964-pluggable-bbr-framework` | `InferenceObjectives`（Phase 1）<br/>`inference.networking.x-k8s.io/export` 注解、Endpoint / Parent Mode<br/>`InferenceModelRewrite`<br/>`X-Gateway-Model-Name` |
| 参考 EPP 与 conformance | GIE `pkg/lwepp/README.md`、`conformance/conformance.go`、`conformance/tests/*.yaml`、`conformance/resources/base.yaml`、`site-src/implementations/gateways.md` | `GatewayLayerProfileName`；`gateway_weighted_two_pools`、`epp_unavailable_fail_open`、`gateway_following_epp_routing_dp`、`httproute_invalid_inferencepool_ref` |
| EPP 配置 schema | llm-d-router `apix/config/v1/endpointpickerconfig_types.go` | `EndpointPickerConfig.FeatureGates` / `Plugins` / `SchedulingProfiles` / `DataLayer` / `FlowControl` / `RequestHandler`<br/>`PluginSpec.Name` / `Type` / `Parameters`<br/>`SchedulingPlugin.PluginRef` / `Weight`<br/>`FlowControlConfig.MaxBytes` / `MaxRequests` / `DefaultRequestTTL` / `PriorityBands` / `SaturationDetector` / `EnableEviction`<br/>`PriorityBandConfig.Priority` / `FairnessPolicyRef` / `OrderingPolicyRef` |
| InferenceObjective / ModelRewrite | llm-d-router `apix/v1/inferenceobjective_types.go`、`apix/v1alpha2/inferencemodelrewrite_types.go` | `InferenceObjectiveSpec.Priority` / `PoolRefs` / `PoolSelector`<br/>`InferenceModelRewriteSpec.PoolRef` / `Rules`<br/>`InferenceModelRewriteRule.Matches` / `Targets`<br/>`TargetModel.Weight` / `ModelRewrite`<br/>`ModelMatch.Type` / `Value`<br/>`MatchExact`<br/>`+groupName=llm-d.ai` |
| 请求控制 | llm-d-router `pkg/epp/requestcontrol/director.go` | `Director.HandleRequest`、`getInferenceObjective`、`modelRewriteIfNeeded`、`repackage`；`admissionController.Admit` |
| 拒绝原因 | llm-d-router `pkg/epp/requestcontrol/admission.go`、`pkg/common/error/` | `translateFlowControlError`、`RequestDroppedReason*` |
| 按权重公平与租户合约 | llm-d-router `pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare/`、`requesthandling/requestheader/qoscontract/` | `flowWeights`、`defaultFlowWeight`<br/>`mode`、`classes`、`teams[]` |
| 副本间同步 | llm-d-router `pkg/epp/framework/plugins/datalayer/cross_plugin/` | `redis-syncer`、`p2p-syncer` |
| 调度 | llm-d-router `pkg/epp/scheduling/scheduler_profile.go`、`scheduler.go` | `SchedulerProfile.Run` / `runFilterPlugins` / `runScorerPlugins` / `runPickerPlugin`、`enforceScoreRange`、`WeightedScorer`；`Scheduler.Schedule` |
| 控制头 | llm-d-router `pkg/epp/metadata/consts.go` | `ObjectiveKey`、`FlowFairnessIDKey`、`ModelNameRewriteKey`、`TTFTSLOHeaderKey`、`TPOTSLOHeaderKey`、`DefaultFairnessID`、`DestinationEndpointKey`、`DestinationEndpointServedKey`、`SubsetFilterNamespace` |
| 插件类型名 | llm-d-router `pkg/epp/framework/plugins/scheduling/{filter,scorer,picker,profilehandler}/…`、`requesthandling/dataproducer/…`、`flowcontrol/…`、`requesthandling/parsers/…` | 第四章 2 节表中的全部类型常量（`PrefixCacheScorerPluginType`、`QueueScorerType`、`KvCacheUtilizationScorerType`、`LoraAffinityScorerType`、`MaxScorePickerType`、`DisaggProfileHandlerType`、`PrefixBasedPDDeciderPluginType`、`UtilizationFilterType`、`OpenAIParserType` 等） |
| 前缀索引 | llm-d-router `pkg/kvcache/README.md`、`indexer.go`；`pkg/kvevents/README.md`、`pool.go`、`zmq_subscriber.go` | `Indexer.ScoreTokens` / `ComputeBlockKeysFromTokens`、`LongestPrefixScorer`；`Pool`、`SubscriberManager` |
| 响应与指标 | llm-d-router `pkg/epp/handlers/response.go`、`pkg/epp/metrics/llm_d_router_metrics.go`、`parsers/openai/openai.go` | `HandleResponseBody`、`RecordInputTokens` / `RecordOutputTokens` / `RecordPromptCachedTokens`<br/>`llm_d_epp_request_input_tokens` / `request_output_tokens` / `request_cached_tokens`、`modelLabelsWithFairnessPriority`<br/>`extractUsage`、`streamingEndMsg` |
| PD sidecar | llm-d-router `pkg/sidecar/proxy/`、`pkg/sidecar/constants/constants.go`、`docs/disaggregation.md` | `KVConnectorNIXLV2` / `KVConnectorSharedStorage` / `KVConnectorSGLang` / `KVConnectorMooncake` / `KVConnectorOffloading`；`x-llm-d-prefiller-host-port`、`llm-d.ai/role` |
| 运维 | llm-d-router `docs/operations.md`、`docs/architecture.md` | Active-Active / Active-Passive<br/>Default plugins<br/>`--config-file` / `--config-text` / `--refresh-metrics-interval` / `--allow-experimental-plugins` |
| llm-d guides | llm-d `guides/optimized-baseline/router/*.values.yaml`、`guides/flow-control/{objectives.yaml,router/*.values.yaml,README.md}`、`guides/precise-prefix-cache-routing/`、`guides/multi-model-routing/manifests/`、`guides/rollouts/{blue-green-update,adapter-rollout}.md`、`docs/infrastructure/gateway/README.md`、`docs/architecture/router/proxy.md`、`docs/api-reference/epp-http-headers.md` | `peakPrefillThroughput`<br/>`X-Gateway-Base-Model-Name`、`inference.llm-d.ai/ipp-managed`<br/>`x-llm-d-request-dropped-reason` 取值<br/>Standalone / Gateway 模式 |
| vLLM v0.35.0 | `vllm/entrypoints/openai/chat_completion/protocol.py`、`entrypoints/generate/base/protocol.py`、`entrypoints/serve/engine/protocol.py`、`entrypoints/common/cli_args.py`、`entrypoints/openai/models/protocol.py`、`entrypoints/serve/lora/api_router.py`、`vllm/envs.py`、`vllm/engine/arg_utils.py`、`vllm/v1/metrics/loggers.py` | `ChatCompletionRequest.model` / `stream` / `stream_options` / `max_completion_tokens`<br/>`StreamOptions.include_usage` / `continuous_usage_stats`<br/>`UsageInfo.prompt_tokens` / `completion_tokens` / `total_tokens` / `prompt_tokens_details`<br/>`PromptTokenUsageInfo.cached_tokens`<br/>`--lora-modules`、`LoRAModulePath`<br/>`/v1/load_lora_adapter` / `/v1/unload_lora_adapter`<br/>`VLLM_ALLOW_RUNTIME_LORA_UPDATING`、`VLLM_LORA_RESOLVER_CACHE_DIR`<br/>`--enable-lora` / `--max-loras` / `--enable-prefix-caching` / `--kv-events-config`<br/>`vllm:num_requests_waiting` / `num_requests_running` / `kv_cache_usage_perc` / `prefix_cache_hits` / `lora_requests_info` / `cache_config_info` |
| Dynamo v1.8.0 对照 | `deploy/inference-gateway/ext-proc/src/`、`deploy/operator/internal/dynamo/epp/inference_pool.go`、`examples/backends/vllm/deploy/gaie/disagg.yaml` | `requested_policy_class`、`SYSTEM_OWNED_HEADERS`、`GenerateInferencePool` |
| KServe v0.21.0 对照 | `pkg/apis/serving/v1alpha2/llm_inference_service_types.go` | `LLMInferenceServiceSpec.Router`<br/>`RouterSpec.Route` / `Gateway` / `Scheduler`<br/>`SchedulerSpec.Pool` / `Config` / `Template` / `Replicas`<br/>`SchedulerConfigSpec.Inline` / `Ref` |

Table: 本篇涉及的源码与 CRD 位置

## 十三、自测

1. 网关的“配额”能是 GPU 时间吗？三种能配的配额各防什么？

   <details markdown="1"><summary>答案</summary>

   不能——网关看不见 GPU，GPU 时间是事后按 pod label 归因的账；RPM 防请求洪水，TPM（输入 + 输出合计）防长 prompt / 长输出吃光容量，并发数防单租户占满 KV 池。

   </details>

2. 同一会话的第 2 个请求被轮询到另一个副本会发生什么？前缀亲和怎么解决、两种前缀信息来源差在哪？

   <details markdown="1"><summary>答案</summary>

   KV 不在那个副本上，整个 8K 前缀重 prefill，TTFT 从几十 ms 到 0.5 s 级；`prefix-cache-affinity-filter` / `scorer` 把请求送到前缀已缓存的副本。`approx` 由 EPP 记录自己路由过的前缀哈希（猜，副本淘汰了它不知道）；`precise` 由 vLLM 经 ZMQ 推 KV 事件（准，多一条数据通路）。

   </details>

3. GIE 的请求数据路径经过哪几个对象？EPP 用什么告诉网关选了哪个 Pod？

   <details markdown="1"><summary>答案</summary>

   Gateway → HTTPRoute（header 匹配模型名）→ InferencePool（selector 选 Pod、`endpointPickerRef` 指向 EPP）→ Envoy ext_proc 调 EPP → EPP 在 ext_proc 回复里设置请求头 `x-gateway-destination-endpoint`（PD 时再加 `x-llm-d-prefiller-host-port`）→ 网关按它转发。

   </details>

4. 两个租户的配额是 A : B = 3 : 1。外层 TPM、优先级、按权重公平各能做到什么？怎么配才是 3 : 1？

   <details markdown="1"><summary>答案</summary>

   外层 TPM 限绝对速率：A 每分钟最多用 B 的三倍，池空闲时也限，但排队时先服务谁它管不到。优先级是严格的：A 更高就是 A 先走完再轮到 B，不是 3 : 1。要在排队时按 3 : 1 分工作量，把两个租户放进同一个 priority band，用 `weighted-fair-share-fairness-policy` 配 `flowWeights` 3 和 1；它是 Alpha，要 `--allow-experimental-plugins`，只在排队时、单个 EPP 副本内生效，所以外层的认证和 TPM 仍要保留。

   </details>

5. `failureMode: FailClose` 对 InferencePool 意味着什么？EPP 挂了会怎样？反过来呢？

   <details markdown="1"><summary>答案</summary>

   EPP 不可用时网关拒绝请求（安全但不可用）；`FailOpen` 则由网关不经 EPP 直接转发（可用，但丢掉前缀亲和、负载感知、flow control 的优先级与公平，PD 路由也失效；租户配额在认证层，不受影响）。默认取 `FailClose`，因为 FailOpen 会在流量最大、EPP 最可能过载的时候把轮询的问题原样带回来。

   </details>

[^q0]: 分两层。**外层**（API 网关 / 认证）按 API key / JWT 识别租户，剥掉客户端伪造的 `x-llm-d-*` 头，注入 `fairness-id` 与 `objective`，对每租户每模型做 RPM / TPM / 并发限流——超配额的直接 429，不进队列；A 的桶是 B 的三倍，池空闲时也限，认证和计费都在这一层。**内层**（llm-d-router 的 EPP，endpoint picker）对通过限流的请求做流控与路由：`InferenceObjective` 给 priority，flow control 按 priority 严格优先；同 priority 内本文配 round-robin，一人一个请求（不写时，上游默认的 `global-strict-fairness-policy` 不区分租户），要按 3 : 1 分就用 `weighted-fair-share-fairness-policy`（llm-d-router v1.1.0 的 Alpha 插件，只在排队时、单个 EPP 副本内生效）。**排在哪个副本**：EPP 的流水线 parse → 模型名重写 → priority → fairness → Admit → filter → 加权打分 → picker：`prefix-cache-scorer`（同一会话去 KV 已在的副本——64 会话 × 8K 的例子里 TTFT 从 0.5 s 级降到几十 ms）、`queue-scorer`、`kv-cache-utilization-scorer`、`lora-affinity-scorer`，`max-score-picker` 选最高分。轮询为什么不够：它不看 KV 满不满、不看缓存在哪。详见[第二](#二为什么轮询是错的)至[五章](#五协议与租户openai-协议模型名与身份)。
[^q1]: 网关层面是**请求数**（RPM）、**token 数**（TPM，输入 + 输出合计）与**并发数**三种，按租户 × 模型配置——不是 GPU 时间，因为网关看不见 GPU；GPU 时间是平台层用 DCGM 与 pod label 事后归因的账。token 记账要预扣（按 `max_completion_tokens` 或缺省值）、结算（按实际用量）、流式时取最后一个 `usage`，中途断开按已转发的部分估算。详见[第五章](#五协议与租户openai-协议模型名与身份)、[第六章](#六token-记账预扣结算与流式)。
