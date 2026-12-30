---
layout: post
series: model-serving-platform
title: "模型服务（01）：Serving 平台——从 InferenceService 到 llm-d 与 Dynamo"
subtitle: "Serving Platforms: KServe, Triton, Ray Serve, LeaderWorkerSet, llm-d and Dynamo"
tags: [Kubernetes, GPU, KServe, llm-d, Dynamo, vLLM, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-10-12
---

> **更新 @2026-12-29**：KServe 0.20 → 0.21、LWS 0.10 → 1.1、llm-d 0.9 → 1.1、KEDA 2.20 → 2.21、vLLM 0.28 → 0.35，DCGM 指标用 4.9.0 起的新名字。结论变了三处：`LLMInferenceService` 可以直接写 KEDA 触发器（`scaling.keda`），WVA 已被 llm-d 弃用；多机副本用 vLLM 自带的多进程后端启动，不需要 Ray；`minReplicaCount` ≥ 1 时 KEDA 的 `pollingInterval` 不起作用，信号链路只剩抓取和 HPA 同步两段。

> **更新 @2026-12-30**：新增第七章 Dynamo 1.8.0：组件、PD 分离的请求路径、部署示例、路由成本，以及和 llm-d、KServe 怎么选。

一个常见的事故是这样的：某个 70B 模型的推理服务用 Deployment 部署了 2 个副本，每个副本 TP=4 占一台 4 卡机器，HPA 按 CPU 利用率 70% 扩容。晚高峰到来，用户侧 TTFT 从 1 秒涨到 20 秒，`kubectl get hpa` 却显示 CPU 只有 12%——vLLM 的 CPU 几乎全在等 GPU，KV cache 早已占满、几百个请求在引擎内部的等待队列里排队，而 K8s 对此一无所知。值班同学手动把副本改成 6，新 Pod 调度、拉镜像、从对象存储拉 140 GB 权重、加载到显存、做 CUDA graph 捕获，8 分钟后第一个新副本才开始接流量，此时高峰已经过去一半。第二天有人把副本常驻改成 6，于是 16 张 H100 在高峰之外的 20 多个小时里几乎空转。

这个故事里的每一个环节都是 Serving 平台要解决的问题：一个副本是几个 Pod、副本的就绪要等多久、用什么指标判断"满了"、多久之前触发扩容、扩多少、空闲时缩到几个。前一个系列[《集群与资源》](/gpu-cluster-and-resources.html)把 GPU、网络、存储组织成了可调度的池子，本篇在它上面做下一步：把一个能跑的引擎进程包装成一个有形态、能扩缩、能升级的**服务**。

这一层的开源组件很多，定位各不相同：

- **LeaderWorkerSet** 只解决"多 Pod 一副本"这一件事；
- **KServe** 是一个完整的 Serving 平台，用 `InferenceService` 服务传统模型、用 `LLMInferenceService` 服务 LLM；
- **Triton** 是一个通用推理服务器，可以把 vLLM 当作后端；
- **[Ray Serve](/ray-actors-placement-groups-and-kuberay.html)** 用 Python 代码描述服务拓扑；
- **llm-d** 是 vLLM 社区与 K8s 社区共同推动的 LLM Serving 栈，它的组件被 KServe 嵌入；
- **Dynamo** 是 NVIDIA 开源的推理编排框架，自带入口、路由和扩缩容，worker 里可以跑 vLLM、SGLang 或 TensorRT-LLM。

本篇的任务是把它们放到同一张图上，说清每一个解决什么、怎么配、代价是什么，最后回到扩缩容这个最实际的问题。

本篇要回答总纲提出的核心问题：

> **一个 TP=4 的 70B 模型服务，晚高峰要从 2 副本扩到 6 副本，每个副本从调度到能接流量要 8 分钟。扩缩容指标选什么、阈值定多少、提前多久触发，才能在高峰到来前就绪而不在平时浪费 16 张卡？[^q0]**

本文的 CRD 与源码以 **LeaderWorkerSet v1.1.0、KServe v0.21.0、llm-d v1.1.0（EPP 来自 llm-d-router v1.1.0）、Triton Inference Server v2.76.0、KubeRay v1.8.0、KEDA v2.21.2、Dynamo v1.8.0** 为准，Gateway API Inference Extension 以 v1.6.2 为准，K8s 以 v1.38 为准；被服务的引擎是 vLLM v0.35.0，只使用它的启动参数、指标名与 OpenAI 兼容接口。文中出现的硬件与时间数字是量级估算，标注"非实测"；核心问题里的"8 分钟"是题设。

## 一、总览

本篇按 Serving 平台的层次由下往上走。第二、三章是副本形态：一个副本是几个 Pod，多 Pod 的副本用 LeaderWorkerSet 表达；第四到七章是 Serving 控制面：用户声明什么、控制器生成什么，KServe 为主，Triton、Ray Serve、llm-d 和 Dynamo 是另几种组织方式；第八、九章是扩缩容：看什么指标、提前多久触发，并用数值推演回答核心问题；第十、十一章是代价与实践。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：副本形态 → Serving 控制面 → 扩缩容，最后是代价与实践
flowchart TB
    subgraph GF["副本形态（第二、三章）"]
        direction TB
        C2["<b>四种部署形态（第二章）</b><br/>• 单 Pod 单卡、单 Pod 多卡<br/>• 多 Pod 一副本、PD 分离<br/>• 就绪的定义"]
        C3["<b>LeaderWorkerSet（第三章）</b><br/>• group、leader、worker 模型<br/>• TP=8 × PP=2 的完整示例、DisaggregatedSet<br/>• 按组 drain：缩容、升级时排空流式请求"]
        C2 -->|"多 Pod 一副本要一个对象来表达"| C3
    end
    subgraph GC["Serving 控制面（第四至七章）"]
        direction TB
        C4["<b>KServe（第四章）</b><br/>• InferenceService 与 LLMInferenceService<br/>• 控制器生成什么、权重加载路径"]
        C5["<b>Triton 与 Ray Serve（第五章）</b><br/>• model repository 与 ensemble<br/>• 用代码描述拓扑、RayService"]
        C6["<b>llm-d（第六章）</b><br/>• Router、InferencePool、Model Server<br/>• well-lit paths、与 KServe 的关系"]
        C7["<b>Dynamo（第七章）</b><br/>• Frontend、路由成本、PD 分离<br/>• DGDR 与 Planner、三者怎么选"]
        C4 -->|"另两种组织方式"| C5
        C5 -->|"KServe 嵌入的那套 LLM 栈"| C6
        C6 -->|"同一类问题，一套栈管到底"| C7
    end
    subgraph GS["扩缩容（第八、九章）"]
        direction TB
        C8["<b>扩缩容（第八章）</b><br/>• 为什么 CPU 利用率没有意义<br/>• HPA 与 KEDA、缩零、扩容时间的分解"]
        C9["<b>核心问题的数值推演（第九章）</b><br/>• 从提前量倒推阈值<br/>• 预测触发 + 指标兜底 + 缩容慢"]
        C8 -->|"把 8 分钟冷启动代进去"| C9
    end
    C10["<b>代价与边界（第十章）</b><br/>四栏表、什么时候不该用"]
    C11["<b>实践（第十一章）</b><br/>mini-platform/serve/ 与 scale-bench.py"]
    C3 -->|"副本由谁来声明和生成"| C4
    C7 -->|"副本有了，几个才够"| C8
    C9 -->|"每一层要付什么"| C10
    C10 -->|"在 mini-platform 里跑一遍"| C11
    classDef shape fill:#e3f2fd,stroke:#1565c0;
    classDef ctl fill:#e8f5e9,stroke:#2e7d32;
    classDef scale fill:#fff3e0,stroke:#ef6c00;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2,C3 shape;
    class C4,C5,C6,C7 ctl;
    class C8,C9 scale;
    class C10,C11 wrap;
```

**说明**：

- **副本形态 ① 四种部署形态**：一个副本可能是一个 Pod 的一部分卡，也可能是两台机器上的一组 Pod；各用什么 K8s 对象，什么时候算就绪（[第二章](#二推理服务的四种部署形态)）。
- **副本形态 ② LeaderWorkerSet**：把「N 个 Pod 是一个副本」写成对象，按组重启、滚动和扩缩，缩容或升级删掉一个组时先排空它的流式请求；PD 分离用 DisaggregatedSet（[第三章](#三leaderworkerset多-pod-一副本)）。
- **控制面 ① KServe**：用户写一个 `LLMInferenceService`，控制器展开成 LWS 或 Deployment、HTTPRoute、InferencePool，再由 storage-initializer 加载权重（[第四章](#四kserveinferenceservice-与-llminferenceservice)）。
- **控制面 ② Triton 与 Ray Serve**：Triton 用 model repository 在一个进程里服务多个模型，Ray Serve 用 Python 代码描述服务拓扑（[第五章](#五triton-与-ray-serve另两种组织方式)）。
- **控制面 ③ llm-d**：Router、InferencePool、Model Server 三个概念和它的配方，KServe 的 `LLMInferenceService` 嵌入的就是这套（[第六章](#六llm-d)）。
- **控制面 ④ Dynamo**：自带入口和路由的一整套栈，能估算初始配置、按延迟目标扩缩；最后给出它和 llm-d、KServe 的选择依据（[第七章](#七dynamo)）。
- **扩缩容 ① 指标与机制**：引擎的负载在队列和 KV cache 里，HPA 自定义指标与 KEDA 怎样接，缩零、PD 独立扩缩和扩容时间的分解（[第八章](#八扩缩容)）。
- **扩缩容 ② 数值推演**：2 副本扩到 6 副本、每个副本 8 分钟就绪，指标、阈值和提前量怎样定，领先阈值的代价是什么（[第九章](#九核心问题的数值推演)）。
- **代价与边界**：四栏表与什么时候不该用这些组件（[第十章](#十代价与边界)）。
- **实践**：`mini-platform/serve/` 的四个文件与 `scale-bench.py`（[第十一章](#十一实践mini-platformserve)）。

### 1. 引擎的需求

推理引擎对 Serving 层提出的要求，可以从一个 vLLM 进程的生命周期读出来：

- **一个副本可能不是一个 Pod。** `--tensor-parallel-size 4` 在一台 4 卡机器内是一个进程组；70B 以上的模型或 PP 跨机（`--pipeline-parallel-size 2 --nnodes 2`）时，一个副本是两台机器上的两个 Pod，它们必须同时存在、互相能按稳定的名字找到、其中一个挂掉另一个也没有意义。
- **就绪很慢，且分阶段。** 权重要从存储读到显存（70B BF16 是 140 GB），然后做 CUDA graph 捕获与可能的 `torch.compile`，最后 `/health` 才返回 200。在这之前 Pod 是 Running 但不能接流量；在这之后第一批请求还会因为 prefix cache 为空而偏慢。
- **负载状态在引擎内部。** 请求排在 vLLM 调度器的等待队列里（`vllm:num_requests_waiting`），KV cache 占用率（`vllm:kv_cache_usage_perc`）决定还能接多少并发。CPU 利用率与这两个数字几乎无关。
- **PD 分离时两类副本的负载模型不同。** prefill 是算力受限、按输入 token 数扩缩；decode 是显存与延迟受限、按并发请求数扩缩。
- **升级要按副本组滚动。** 换镜像时不能一个 Pod 一个 Pod 地滚——把一个 TP 组里的一半进程换成新版本，整个组就坏了。
- **请求是有状态的流。** 一个请求可能跑几十秒并流式返回，缩容时要 drain 而不是直接杀（[第三章第 6 节](#6-按组-drain缩容与升级时排空在途请求)）。

### 2. K8s 的空缺

原生对象逐条对不上：

- Deployment 与 StatefulSet 的单位都是 Pod，没有"N 个 Pod 是一个副本"的概念；StatefulSet 有稳定的名字但没有组的语义，`replicas: 4` 是 4 个 Pod 而不是 2 组 × 2。
- HPA 默认只认 `metrics.k8s.io` 的 CPU 与内存；接引擎指标要经过 `custom.metrics.k8s.io` / `external.metrics.k8s.io` 的适配器，且 HPA 缩到 0 有前提：`HPAScaleToZero` 从 v1.37 起是 beta、默认开启，`minReplicas: 0` 还要求至少一个 Object 或 External 指标；缩到 0 之后第一个请求到来时没有副本，Service 也不替它排队缓冲。
- Pod 的 `readinessProbe` 只有成功与失败，没有"权重加载到 60%"这样的进度；`startupProbe` 能给出足够长的宽限，但平台不知道一个副本还要多久。
- Service 的 kube-proxy 负载均衡是无状态轮询，不知道哪个副本 KV cache 已满——这是[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)网关的问题，本篇只在"平台生成什么对象"处带过。
- 模型权重不是镜像的一部分。K8s 没有"把 140 GB 的文件放到 Pod 起来之前"的原生机制，只有 initContainer、PVC 与 image volume 这些积木。

### 3. 平台的机制

![Serving 平台的控制面、副本形态与扩缩容回路](/img/in-post/serving-platforms-control-plane-replicas-and-scaling.svg)

**说明**：

- ①②③ 是创建一个副本：KServe 控制器把 `LLMInferenceService` 展开成 LWS（或 Deployment）与 InferencePool，LWS 控制器按 group 建 Pod，Pod 起来后从存储加载权重。
- ④⑤⑥ 是扩缩容回路：Prometheus 抓 Pod 的 `/metrics`，HPA 每次同步时经 KEDA 查一次 Prometheus，再改 LWS 的副本数。抓取和同步各有间隔，加上建 Pod 的几秒，合起来约 1 分钟，就是第九章的 T\_signal。
- 副本 A 是一个 Pod 占 4 张卡。副本 B 的两个 Pod 是一个 group：请求只进 leader，任一 Pod 重启整组重建，扩缩容按 group 计数。
- 网关在这张图里只是入口，它怎么选副本在[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)。
- 最下面一行是同位的选项：控制面可以换成 llm-d 的配方、Dynamo 或 KubeRay 的 `RayService`，副本形态除了 LWS 还有 Deployment 与 DisaggregatedSet，引擎可以换成 Triton 或 SGLang；HPA 与 KEDA 只要求对象有 `/scale` 子资源，读的是右下角那几个指标。

图里的机制分四个层次：

1. **副本形态**：一个副本是几个 Pod、怎么起、怎么重启、怎么滚动；
2. **Serving 控制面**：用户声明什么、控制器生成什么；
3. **扩缩容**：看什么指标、何时加减副本；
4. **权重加载**：140 GB 从哪来、多久到显存。

四个层次相对独立——可以只用 LWS + KEDA 不用 KServe，也可以用 KServe 但把扩缩容交给它内置的 KEDA 集成。

下表的「请求入口与调度」一列有两个来自网关层的对象，本篇只把它们当作控制器生成的东西：**InferencePool** 是一组可互换的模型服务 Pod（用标签选择器选出）加一个端点选择器的引用；**EPP**（Endpoint Picker）就是那个端点选择器，Envoy 通过 `ext_proc` 把每个请求的 headers 与 body 发给它，由它回答"这条请求发给哪个 Pod"。字段与选副本的逻辑在[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)。

把本篇涉及的组件按这四个层次（外加"请求怎么进来"与"批处理/多模型"两列）逐个定位，可以看到它们的重叠与空白——没有一个组件覆盖全部，而 KServe `LLMInferenceService` 与 llm-d 恰好是同一套架构的两种包装：

| 组件 | 用户声明什么 | 副本形态（多 Pod 副本 / PD） | 请求入口与调度 | 扩缩容 | 权重加载 | 批处理 / 多模型 |
|---|---|---|---|---|---|---|
| LeaderWorkerSet / DisaggregatedSet | group（leader + workers）；roles × slices | 自己就是副本形态：一个 group = 一个副本；每个 role 一个 LWS | 无（headless Service，流量自己接到 leader） | 只提供 `/scale`：`hpaPodSelector` 只选 leader；`DisaggregatedSetRoleScaler` 每角色一个 | 无（`volumeClaimTemplates` 可给节点本地缓存） | 无，全在引擎内部 |
| KServe `InferenceService` | predictor / transformer / explainer / canary | Deployment（Standard）或 Knative Service（Knative）；`workerSpec` 多节点 | Knative 路由或 Ingress；transformer → predictor 串行 | 内置：HPA / KPA / KEDA（`scaleMetric`、`autoScaling.metrics`），不能表达 PD | storage-initializer（`s3://` `hf://`）、`pvc://`、`oci://`、`LocalModelCache` | `batcher`（请求级凑批）；ModelMesh 多模型共享进程 |
| KServe `LLMInferenceService` | 一个 LLM 服务：`model` + `template`/`worker` + `prefill` + `router` + `scaling` | Deployment（单节点）/ LWS（`worker` 非空）；`prefill` 与 decode 各一组 | 生成 HTTPRoute + InferencePool + EPP（来自 llm-d） | `scaling.keda`（自己写触发器）或 `scaling.wva`（已弃用的路线），二选一；prefill / decode 独立 | 同上；`storageInitializer.enabled: false` 可关 | 无，vLLM 内部连续批处理 |
| Triton Inference Server | model repository + `config.pbtxt` | 单进程，K8s 对象自选（通常 Deployment） | 进程内按模型名分发；无跨副本路由 | 无（外部 HPA/KEDA 看 `nv_inference_*`） | repository 路径（本地 / S3 / GCS / Azure） | `dynamic_batching`、`sequence_batching`、`ensemble`；多框架多模型一个进程 |
| Ray Serve / `RayService` | Python deployment 图 + `serveConfigV2` + `rayClusterConfig` | replica 是 Ray actor，放在 Ray worker Pod 内；K8s 只见 head / worker Pod | Serve HTTP proxy 按 `route_prefix` 到 deployment；deployment 间 handle 调用 | 三层：Serve autoscaler（`target_ongoing_requests`）→ Ray autoscaler（worker Pod）→ cluster autoscaler | 引擎自理（`ray.serve.llm` 的 `model_loading_config`） | `@serve.batch`；多阶段 DAG 在进程间零拷贝传对象 |
| llm-d | Router Helm values（EPP 插件链）+ 模型服务器 Kustomize overlay | Deployment / LWS / DisaggregatedSet（recipes 提供） | Router = Proxy + EPP；InferencePool（GIE） | KEDA `ScaledObject`，读 EPP 的汇总指标 | recipes 里 PVC 或 HF 下载；Fast Model Actuation 热启动 | 引擎内部；离线批处理有单独的 Batch Serving 配方 |
| Dynamo | `DynamoGraphDeployment`（一组 `components`），或只写目标的 `DynamoGraphDeploymentRequest` | Grove `PodCliqueSet`、Deployment / LWS 或 DisaggregatedSet；`type: prefill` 与 `type: decode` 各一组 | 自带 Frontend，路由器在进程内；可改接 InferencePool | Planner（负载阈值或延迟目标），或 HPA / KEDA 经 `DynamoGraphDeploymentScalingAdapter` | 引擎自理（PVC 或 HF 下载）；ModelExpress 加速 | 引擎内部 |

Table: Serving 平台组件按层次的定位

### 4. 一个副本从部署到接流量，各处出现了什么

讲扩缩容之前，要先把"副本"这个词拆开。一个推理副本不是一个 Pod，也不只是"显存里的一份权重"——它是下面这十样东西同时就位的状态，而它们的寿命决定了扩缩容能做到多快。

| 对象 | 谁创建 | 住在哪里 | 活多久 |
|---|---|---|---|
| `LLMInferenceService` / `InferenceService` | 用户 | etcd | 服务的一生——它是声明，不是副本 |
| LeaderWorkerSet 生成的一组 Pod（leader 加 worker） | LWS 控制器 | etcd | **一个副本的一生，而这个"副本"跨多个 Pod** |
| 节点上的镜像层与权重缓存 | 一次拉取 | 节点磁盘 | 到被 GC 或淘汰；它在不在，决定下一次扩容这两段是 0 还是三五分钟 |
| 显存里的权重 | 引擎加载 | 显存 | Pod 的一生 |
| CUDA graph 与编译产物 | 引擎预热时捕获 | 进程内存与显存 | Pod 的一生；把 compile cache 挂到卷上才能跨 Pod 复用 |
| KV cache 的 block 池 | profile run 定下块数后一次划定 | 显存 | Pod 的一生；重启即清空 |
| readiness / startupProbe 的判定 | kubelet | Pod 的 status | 每次探测一次；大模型要按半小时量级配 `startupProbe`，否则权重还没读完容器就被杀 |
| `replicas` 这个数 | KEDA → HPA | etcd | 到下一次同步，约 15 秒 |
| 扩缩容所依据的指标采样 | Prometheus 抓取 | 时序库 | 一个抓取间隔，15–30 秒 |
| 在途请求 | 客户端 | 副本进程的内存 | 一个请求；流式可达分钟级，drain 时要等它 |

Table: 一个推理副本就位时，各处出现的东西

**说明**：

**1、"一个副本"在这一层不是一个 Pod。**LeaderWorkerSet 下它是一组 Pod，PD 分离下它是两组角色不同的 Pod。于是所有按 Pod 设计的 K8s 动作——滚动升级、驱逐、HPA 改 `replicas`——都要换成"按组"做。这就是 LeaderWorkerSet 和 `DisaggregatedSet` 存在的全部理由：给"副本"这个单位找一个对象。

**2、冷启动就是 Pod 档的东西要重建，节点档没缓存的也要现拉。**Pod 档三样：显存里的权重、编译产物、空的 KV block 池；节点没缓存时还要现拉两样节点档的：镜像和权重——再加上调度，正是那 8 分钟。能跨 Pod 保住的只有两样：节点磁盘上的缓存，和挂到卷上的 compile cache。所以**"缩短冷启动"翻译过来就是：把尽量多的东西从 Pod 档搬到节点档**。第八章那些手段（预拉镜像、`LocalModelCache`、持久化编译缓存）全是这一件事的不同做法。

**3、最短的两行决定了扩缩容的质量上限。**扩容的提前量不能小于"信号链路约 1 分钟加上冷启动 8 分钟"，缩容的 grace period 不能小于最长的在途请求（怎么排空见[第三章第 6 节](#6-按组-drain缩容与升级时排空在途请求)）。两头都远大于 K8s 的默认值，这也是为什么第八、九章讲的不是"怎么配 HPA"，而是"怎么比需求早 9 分钟以上知道"。

**4、唯一一个丢了不报错、只变慢的是缓存。**KV block 池清空之后服务照样正确，只是 TTFT 变长、吞吐下降。它在指标上看得见，在告警上通常看不见——一次滚动升级之后"没坏但是慢了"，多半就是这一行。

### 5. 本文的章节安排

| 章 | 主题 |
|---|---|
| 二 | 四种部署形态：单 Pod 单卡 / 单 Pod 多卡 / 多 Pod 一副本 / PD 分离，各用什么 K8s 对象；就绪的定义 |
| 三 | LeaderWorkerSet：group / leader / worker 模型，size、restartPolicy、rolloutStrategy、placementPolicy、groupIdentity 等逐条<br/>完整的多节点 vLLM YAML、不用 Ray 时两台机器怎样组成一个引擎<br/>DisaggregatedSet<br/>scale 子资源<br/>按组 drain：缩容与升级时排空在途请求 |
| 四 | KServe：InferenceService 三段式与 Knative / Standard 两种模式<br/>LLMInferenceService 字段与完整示例<br/>控制器生成什么、llm-d 如何被嵌入<br/>storage-initializer 与权重加载路径 |
| 五 | Triton 与 Ray Serve：model repository 与 `config.pbtxt`、dynamic batching、ensemble、vLLM backend；Ray Serve 编程模型与 RayService |
| 六 | llm-d：Router（proxy + EPP）、InferencePool、Model Server 三概念<br/>交付物<br/>well-lit paths<br/>与 KServe 的关系 |
| 七 | Dynamo：组件与三条通路<br/>PD 分离的请求路径<br/>`DynamoGraphDeployment` 完整示例<br/>路由成本的算法<br/>DGDR 与 Planner<br/>上线前要改的默认值<br/>与 llm-d、KServe 怎么选 |
| 八 | 扩缩容：为什么 CPU 无意义<br/>HPA 自定义指标 vs KEDA ScaledObject（完整 YAML）<br/>同一组触发器写进 `LLMInferenceService`<br/>缩零与冷启动<br/>PD 独立扩缩<br/>扩容时间分解表 |
| 九 | 核心问题的数值推演：假设、反应式阈值倒推、headroom 的代价、cron + 指标兜底的组合 |
| 十 | 代价与边界：引擎需求 → K8s 空缺 → 平台机制 → 代价 四栏表；什么场景不该用 |
| 十一 | 实践：mini-platform/serve/ 的四个文件与 `scale-bench.py` |
| 十二 | 本文小结：要点、CRD 与源码位置 |
| 十三 | 自测 |

Table: 本文的章节安排

## 二、推理服务的四种部署形态

### 1. 一个副本是什么

先定义"副本"：**一份完整的模型权重加上服务它的进程组**，是扩缩容的最小单位。一个副本的 GPU 数等于 `TP × PP`（数据并行 DP 在 vLLM 里是多个引擎共用一个 API server，扩缩容视角下仍算一个副本但容量是 DP 倍）。副本的 Pod 数取决于这些 GPU 分布在几台机器上：TP 要求节点内高带宽互联，所以 TP 组几乎总在一台机器内；跨机靠 PP（或 DP/EP，见 llm-d 的 wide-EP 路径）。

### 2. 四种形态 × K8s 对象表

| 形态 | 引擎参数（vLLM v0.35.0） | Pod 数 / 副本 | 副本对象 | 稳定网络标识 | 扩缩容目标 | 典型模型 |
|---|---|---|---|---|---|---|
| 单 Pod 单卡 | 默认 | 1 | Deployment | 不需要 | Deployment `/scale` | 7B–14B |
| 单 Pod 多卡 | `--tensor-parallel-size N`（N ≤ 节点卡数） | 1 | Deployment | 不需要（进程组在 Pod 内） | Deployment `/scale` | 32B–70B（TP=2–8） |
| 多 Pod 一副本 | `--tensor-parallel-size 8 --pipeline-parallel-size 2 --nnodes 2 --node-rank i --master-addr <leader>`，非 0 号节点加 `--headless` | `nnodes` | `LeaderWorkerSet`（`leaderworkerset.x-k8s.io/v1`） | headless Service，`LWS_LEADER_ADDRESS` 注入 | LWS `/scale`（按 group 计数） | 405B、DeepSeek-R1 |
| PD 分离 | prefill 与 decode 各一组，`--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":...}'` | 两个独立的副本集合 | 两个 Deployment / 两个 LWS<br/>或 `DisaggregatedSet`（`disaggregatedset.x-k8s.io/v1`）<br/>或 `LLMInferenceService.spec.prefill` | 每组各自的 Service / InferencePool | 两个 `/scale`，指标不同 | 中大模型、长输入 |

Table: 四种部署形态与 K8s 对象

第三列决定了对象选择：Pod 数为 1 就用 Deployment，其余都需要 LWS 或建立在 LWS 之上的抽象。第六列是 HPA/KEDA 能否工作的前提：只要对象有 `/scale` 子资源，扩缩容层就不关心它是 Deployment 还是 LWS。

### 3. 就绪的定义

四种形态共用同一个就绪判据：引擎的 HTTP 端点返回 200。vLLM 的 `/health` 在引擎初始化完成后返回；KServe 的 `kserve-vllmserver` runtime（`config/runtimes/kserve-vllmserver.yaml`）用 `/v1/models` 做探针，注释说明它"只在模型注册后返回 200"，并给了 `startupProbe` 60 × 30 s 的宽限——大模型加载要以半小时为上限来配探针，否则 kubelet 会在权重还没读完时杀掉容器，进入一个永远起不来的循环。多 Pod 副本只探 leader（API server 只在 leader 上），worker 的健康由 LWS 的组重启策略兜底。

> [!NOTE] Java 经验参照：起不来就让它重启
>
> 探针配短、失败就重启，在后端是对的：一个起不来的实例越早重启越好，反正启动只要几秒，重启一百次也不贵。推理副本把这条经验的前提拿掉了——启动要几分钟到半小时，其中大头是读一百多 GB 权重。默认探针会在权重读到一半时判失败、杀掉容器，而重启后**又要从头读一遍**，于是进入一个越重启越慢、永远起不来的循环，日志里还什么错都没有。
>
> 所以这一层第一个要改的参数不是副本数，是 `startupProbe` 的宽限（KServe 的 vLLM runtime 给的是 60 × 30 s）。这也解释了为什么"重启一下试试"在这一层常常是坏建议。

## 三、LeaderWorkerSet：多 Pod 一副本

### 1. 对象模型

LWS 的类型定义在 `lws api/leaderworkerset/v1/leaderworkerset_types.go`。`LeaderWorkerSetSpec` 的注释给出全部语义：一个 **group** 由一个 leader 和 M 个 worker 组成，共 `size = M + 1` 个 Pod；`replicas` 是 group 的数量；group 的索引 `leaderIndex` 从 0 到 N−1，leader Pod 名为 `<lws>-<leaderIndex>`，worker 名为 `<lws>-<leaderIndex>-<workerIndex>`（workerIndex 从 1 到 M，leader 自己的 workerIndex 为 0）。控制器为每个 group 建一个 leader Pod 加一个管理 worker 的 StatefulSet，所以 group 内部的名字稳定、顺序可控。这是默认的 `groupIdentity: Ordinal`，本篇的图和例子都按它讲；另一种 `Hash` 见第 2 节。

以 `replicas: 2, size: 3` 为例，控制器实际创建的对象及它们之间的关系如下：leader 由一个 StatefulSet 统一管理（所以 `<lws>-0`、`<lws>-1` 名字稳定），而每个 group 的 worker 各有一个自己的 StatefulSet，HPA 与 Service 都只"看见"leader：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：LeaderWorkerSet 的对象模型：leader 由一个 StatefulSet 统一管理，每个 group 的 worker 各有自己的 StatefulSet，HPA 与 Service 只看见 leader
flowchart TB
    LWS["<b>LeaderWorkerSet vllm</b><br/>• replicas: 2<br/>• size: 3"]
    LSTS["<b>leader StatefulSet vllm</b><br/>• replicas = 2"]
    SVC["<b>headless Service vllm</b><br/>• subdomainPolicy: Shared"]
    LWS --> LSTS
    LWS --> SVC
    subgraph g0["group 0（一个副本）"]
        L0["<b>leader Pod vllm-0</b><br/>• worker-index=0<br/>• API server + rank 0"]
        WS0["<b>worker StatefulSet vllm-0</b><br/>• replicas = 2"]
        W01["<b>Pod vllm-0-1</b><br/>• --node-rank 1"]
        W02["<b>Pod vllm-0-2</b><br/>• --node-rank 2"]
        L0 --> WS0
        WS0 --> W01
        WS0 --> W02
    end
    subgraph g1["group 1（另一个副本）"]
        L1["<b>leader Pod vllm-1</b><br/>• worker-index=0<br/>• API server + rank 0"]
        WS1["<b>worker StatefulSet vllm-1</b><br/>• replicas = 2"]
        W11["<b>Pod vllm-1-1</b><br/>• --node-rank 1"]
        W12["<b>Pod vllm-1-2</b><br/>• --node-rank 2"]
        L1 --> WS1
        WS1 --> W11
        WS1 --> W12
    end
    LSTS --> L0
    LSTS --> L1
    HPA["<b>HPA / KEDA</b><br/>hpaPodSelector: worker-index=0"]
    HPA -. "只统计 leader 的指标" .-> L0
    HPA -. " " .-> L1
    SVC -. "DNS: vllm-0.vllm / vllm-0-1.vllm<br/>= LWS_LEADER_ADDRESS" .-> W01
    classDef leader fill:#dbeafe,stroke:#1d4ed8;
    classDef worker fill:#f1f5f9,stroke:#64748b;
    classDef ctl fill:#fef3c7,stroke:#b45309;
    class L0,L1 leader;
    class W01,W02,W11,W12 worker;
    class LWS,LSTS,WS0,WS1,SVC,HPA ctl;
```

图里有两个事实对扩缩容与故障恢复重要：

1. `RecreateGroupOnPodRestart` 的作用域是一个 group 子图——`vllm-0-2` 的容器重启会让 `vllm-0` 与 `vllm-0-1` 一起重建，但不影响 group 1；
2. `replicas` 从 2 改成 1 时删掉的是整个 group 1（leader Pod 与它的 worker StatefulSet），而不是某几个 Pod。

Pod 上注入的标签与环境变量（同文件常量）：

- **leaderworkerset.sigs.k8s.io/name**：所属 LWS
- **leaderworkerset.sigs.k8s.io/group-index**：group 编号（leaderIndex）
- **leaderworkerset.sigs.k8s.io/worker-index**：组内编号，leader 为 0
- **leaderworkerset.sigs.k8s.io/group-key**：同组 Pod 共享的 hash
- **LWS_LEADER_ADDRESS**：leader Pod 的地址（headless Service 下的 DNS 名）
- **LWS_GROUP_SIZE**：size
- **LWS_WORKER_INDEX**：组内编号

`LWS_LEADER_ADDRESS` 与 `LWS_WORKER_INDEX` 正好是 vLLM 多节点启动需要的 `--master-addr` 与 `--node-rank`，这是下文 YAML 能写得很短的原因。

### 2. 字段逐条

`LeaderWorkerTemplate`（同文件）：

- **`leaderTemplate` / `workerTemplate`**：两个 `PodTemplateSpec`。leader 可以不写，此时与 worker 相同；典型用法是 leader 多开一个服务端口、多一个 readinessProbe，worker 只跑引擎进程。
- **`size`**：每组 Pod 数，默认 1；为 1 时只有 leader，worker StatefulSet 副本为 0——也就是说单 Pod 副本也可以用 LWS 表达，只是没有必要。
- **`restartPolicy`**：枚举 `RecreateGroupOnPodRestart`（默认）、`RecreateGroupAfterStart`、`None`（另有一个标了 deprecated 的 `Default`）。默认值的注释说：组内任一 Pod 被重建、或任一容器（含 init 容器）重启，整组全部重建，"以保证组内所有 Pod/容器同时启动"。这是 TP/PP 进程组需要的语义：一个 rank 死了，其他 rank 会在下一次集合通信上挂住，重建整组比等待超时快。`RecreateGroupAfterStart` 是它的"等首次全部就绪再启用"版本，避免调度阶段一个 Pod Pending 触发无意义的重建。
- **`subGroupPolicy`**：`subGroupSize` 把一个 group 再切成子组，`subGroupPolicyType` 为 `LeaderWorker`（leader 计入第一个子组）或 `LeaderExcluded`。配合下面的 `placementPolicy.subGroup`，可以表达"一个副本跨两台机器，每台机器内的 Pod 是一个子组、要落在同一拓扑域"。这是 TPU 多 host 与 GPU 跨机 DP/EP 部署用到的字段。
- **`volumeClaimTemplates` / `persistentVolumeClaimRetentionPolicy`**：与 StatefulSet 相同语义，给每个 Pod 一块自己的 PVC，可用于节点本地的权重缓存。
- **`maxGroupRestarts` / `restartBackoff`**：都是可选。前者限制一个 group 最多重建几次，后者给两次重建之间加指数退避（`baseSeconds` 默认 10、`capSeconds` 默认 300），避免启动参数写错的 group 无休止地重建。

`LeaderWorkerSetSpec` 的其余字段：

- **`rolloutStrategy`**：`type` 目前只有 `RollingUpdate`；`rollingUpdateConfiguration` 有 `partition`（从该序号起的 group 才更新，注释明说用于 canary 与 xPyD 的交互式发布）、`maxUnavailable`（默认 1）、`maxSurge`（默认 0）。滚动的单位是 **group**：注释写的是"replicas 一个一个更新，前一个（leader + workers）就绪后下一个才开始"。这正是引擎需要的"按副本组滚动"。
- **`startupPolicy`**：`LeaderCreated`（默认，leader 创建后立刻建 worker）或 `LeaderReady`（leader 就绪后再建 worker）。vLLM 的 mp 多节点模式 worker 要连 leader 的 `--master-addr`，用默认值即可——进程会重试；如果 leader 要先起一个 Ray head 再让 worker 加入，`LeaderReady` 更稳。
- **`networkConfig.subdomainPolicy`**：`Shared`（默认，所有 group 共用一个 headless Service，主机名形如 `my-lws-0.my-lws`、`my-lws-0-1.my-lws`）或 `UniquePerReplica`（每个 group 一个 headless Service，`my-lws-0-1.my-lws-0`）。后者在 group 很多时避免一个 Service 后面挂几百个 endpoint。
- **`placementPolicy`**：`type: ExclusiveTopology` 加 `topology`（一个节点标签键），控制器为同一 group 注入 pod affinity / anti-affinity：一个 group 的 Pod 落在同一个拓扑域里，**一个域也只放一个 group**——[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)拓扑感知的推理版。所以标签选得越大，能放下的 group 越少：选可用区，三个可用区最多放三个 group。改这个字段会触发一次滚动更新。同样含义的注解 `leaderworkerset.sigs.k8s.io/exclusive-topology` 还能用，但已弃用。
- **`groupIdentity`**：创建后不能改。`Ordinal`（默认）用 StatefulSet 管 leader，缩容只能删序号最大的 group，哪怕它是健康的、坏的是另一个。`Hash` 改用 Deployment 管 leader，group 之间没有序号，缩容优先删还没就绪的 group，适合挂在扩缩容后面的推理服务；代价是不支持 `partition` 与 `volumeClaimTemplates`，group 重建后名字和 DNS 地址都会变。
- **`podTerminationPolicy`**：创建后不能改。`Sequential`（默认）让 worker 等 leader 删完再终止，`Parallel` 让两者同时终止。推理要用默认值，原因在第 6 节。
- **`scheduling`**（Alpha）：写 `scheduling: {}`，每个 group 就是一个 gang，Pod 要么一起调度要么都不调度，由 K8s 原生的 `Workload` / `PodGroup` 实现。默认关闭，两边都要打开：K8s 1.37 起在 apiserver、controller-manager、scheduler 上开 `GenericWorkload`，apiserver 再加 `--runtime-config=scheduling.k8s.io/v1beta1=true`；LWS 开 `WorkloadAwareScheduling`，并把 `gangSchedulingManagement.schedulerProvider` 设为 `kubernetes`。它不能和 group 级的 `ExclusiveTopology` 同时用。

状态侧 `LeaderWorkerSetStatus` 有 `replicas`、`readyReplicas`、`updatedReplicas` 与 `hpaPodSelector`，最后一个是本篇扩缩容的接口，见第 5 节。

### 3. 完整示例：TP=8 × PP=2 的 405B

用 vLLM 自带的多进程（mp）后端跨两台机器，不需要 Ray。LWS 仓库的示例 `docs/examples/leaderworkerset/basic/vllm.yaml` 也是这个写法。权重放在一个 ReadOnlyMany 的 PVC 上，避免每个 group 各自从 HF 下载。

```yaml title="serve/lws-vllm.yaml：TP=8 × PP=2 的 405B"
# mini-platform/serve/lws-vllm.yaml —— 一个副本 = 2 台 8 卡机器；replicas 是副本数
apiVersion: leaderworkerset.x-k8s.io/v1
kind: LeaderWorkerSet
metadata:
  name: vllm-405b
  namespace: serve
spec:
  replicas: 2
  placementPolicy:
    type: ExclusiveTopology            # 一个 group 的两台机器在同一机柜，一个机柜只放一个 group
    topology: cloud.provider.com/topology-rack   # 换成自己的机柜标签；加上 maxSurge 要 3 个机柜
  startupPolicy: LeaderCreated
  rolloutStrategy:
    type: RollingUpdate
    rollingUpdateConfiguration:
      maxUnavailable: 0                # 默认是 1：更新一开始就允许先停 1 个 group，容量会少一半
      maxSurge: 1                      # 先起 1 个新 group，就绪后再换旧的，滚动期间容量不降
  networkConfig:
    subdomainPolicy: Shared
  leaderWorkerTemplate:
    size: 2                            # leader + 1 worker = --nnodes 2
    restartPolicy: RecreateGroupOnPodRestart
    leaderTemplate:
      metadata:
        labels:
          app: vllm-405b
          role: leader
      spec:
        containers:
        - name: vllm
          image: vllm/vllm-openai:v0.35.0
          command: ["sh", "-c"]
          args:
          - >-
            exec vllm serve /models/Llama-3.1-405B-Instruct
            --served-model-name llama-405b --port 8000
            --tensor-parallel-size 8 --pipeline-parallel-size 2
            --nnodes $(LWS_GROUP_SIZE) --node-rank 0 --master-addr $(LWS_LEADER_ADDRESS)
            --gpu-memory-utilization 0.9
          ports:
          - containerPort: 8000
            name: http
          startupProbe:                # 权重加载 + CUDA graph 捕获，给 30 分钟
            httpGet: { path: /health, port: 8000 }
            periodSeconds: 30
            failureThreshold: 60
          readinessProbe:
            httpGet: { path: /health, port: 8000 }
            periodSeconds: 10
          resources:
            limits:
              nvidia.com/gpu: "8"
              rdma/rdma_shared_device_a: 1        # 《RDMA 进容器》：PP 跨机走 RDMA
          securityContext:
            capabilities:
              add: ["IPC_LOCK"]
          volumeMounts:
          - { name: models, mountPath: /models, readOnly: true }
          - { name: dshm, mountPath: /dev/shm }
        volumes:
        - name: models
          persistentVolumeClaim:
            claimName: llama-405b-weights           # ReadOnlyMany，《存储与 checkpoint I/O》的并行文件系统
        - name: dshm
          emptyDir: { medium: Memory, sizeLimit: 32Gi }
    workerTemplate:
      metadata:
        labels:
          app: vllm-405b
          role: worker
      spec:
        containers:
        - name: vllm
          image: vllm/vllm-openai:v0.35.0
          command: ["sh", "-c"]
          args:
          - >-
            exec vllm serve /models/Llama-3.1-405B-Instruct
            --tensor-parallel-size 8 --pipeline-parallel-size 2
            --nnodes $(LWS_GROUP_SIZE) --node-rank $(LWS_WORKER_INDEX) --master-addr $(LWS_LEADER_ADDRESS)
            --headless
          resources:
            limits:
              nvidia.com/gpu: "8"
              rdma/rdma_shared_device_a: 1
          securityContext:
            capabilities:
              add: ["IPC_LOCK"]
          volumeMounts:
          - { name: models, mountPath: /models, readOnly: true }
          - { name: dshm, mountPath: /dev/shm }
        volumes:
        - name: models
          persistentVolumeClaim:
            claimName: llama-405b-weights
        - name: dshm
          emptyDir: { medium: Memory, sizeLimit: 32Gi }
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-405b
  namespace: serve
spec:
  selector:
    leaderworkerset.sigs.k8s.io/name: vllm-405b
    role: leader                        # 只把流量给 leader（API server 在 leader 上）
  ports:
  - { name: http, port: 8000, targetPort: 8000 }
```

**说明**：

1. 两个 Pod 跑的是同一条 `vllm serve`，模型和并行参数必须一致，只差 `--node-rank` 和 `--headless`。`LWS_WORKER_INDEX` 从 1 起，正好是 worker 的 node rank。
2. `--master-addr` 直接用 `LWS_LEADER_ADDRESS` 这个 DNS 名，vLLM 文档的 LWS 部署页就是这样写的；端口用默认的 `--master-port 29501`。
3. 每台机器的卡数是 `TP × PP / nnodes` = 8 × 2 / 2 = 8，除不尽会直接报错。

不用 Ray，两台机器怎样变成一个引擎：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 多进程后端跨两台机器启动：两个 Pod 各起 8 个 WorkerProc，只有 leader 有 API server 和调度器
flowchart TB
    REQ["推理请求"]
    subgraph L["leader Pod：--node-rank 0"]
        direction TB
        API["<b>API server</b><br/>• 监听 8000"]
        EC["<b>EngineCore</b><br/>• 调度器决定每步算哪些 token<br/>• MultiprocExecutor 起本机 8 个进程"]
        W0["<b>WorkerProc rank 0–7</b><br/>• 8 张卡，PP 第 0 段"]
        API --> EC
        EC -->|"调度结果：共享内存"| W0
    end
    subgraph K["worker Pod：--node-rank 1 --headless"]
        direction TB
        H["<b>run_headless</b><br/>• 没有 API server，没有调度器<br/>• MultiprocExecutor 起本机 8 个进程"]
        W1["<b>WorkerProc rank 8–15</b><br/>• 8 张卡，PP 第 1 段"]
        H -->|"起进程并监控"| W1
    end
    REQ --> API
    EC -->|"调度结果：跨机 socket"| W1
    W0 -->|"hidden states"| W1
    W1 -->|"采样出的 token"| EC
    classDef ctl fill:#e3f2fd,stroke:#1565c0;
    classDef gpu fill:#e8f5e9,stroke:#2e7d32;
    class API,EC,H ctl;
    class W0,W1 gpu;
```

**说明**：

- **各起各的进程**。每个 Pod 只起自己机器上的 8 个 `WorkerProc`，全局 rank = 8 × node rank + 本地序号，所以 worker 上是 8–15（`vllm/v1/executor/multiproc_executor.py`）。Ray 后端里由 Ray 把 actor 放到各台机器上，这里由 LWS 把 Pod 放好，vLLM 不需要再管放置。
- **在 master 地址会合**。16 个进程都连 `LWS_LEADER_ADDRESS:29501`，组成一个 `torch.distributed` 进程组。先起来的会等，所以 `startupPolicy` 用默认的 `LeaderCreated` 就行，不必等 leader 就绪；反过来，leader 要等 worker 到齐才能就绪，用 `LeaderReady` 会互相等死。
- **每一步怎么走**。leader 的调度器把这一步要算什么广播给 16 个进程，本机走共享内存，跨机走 socket；PP 第 0 段的 hidden states 经 `torch.distributed` 传给第 1 段，第 1 段算完采样，结果送回 leader。
- **坏了怎么办**。vLLM 不会把少了一半的引擎补回来。worker 上任何一个 `WorkerProc` 退出，`vllm serve --headless` 跟着退出，容器重启触发 `RecreateGroupOnPodRestart`，整个 group 重建。

> [!NOTE] 还想用 Ray
>
> 要显式写 `--distributed-executor-backend ray`，并且不写 `--nnodes`（它不能和 Ray 后端一起用）；镜像里要有 Ray，leader 先起 Ray head、worker 加入，脚本是 vLLM 仓库的 `examples/ray_serving/multi-node-serving.sh`。只写 TP 和 PP、两样都不写，本机卡数又不够时，vLLM 直接报错，不会自动去找 Ray。

### 4. DisaggregatedSet：P/D 角色作为一个对象

LWS 把 PD 分离抽象成一个独立 API group `disaggregatedset.x-k8s.io/v1`，类型在 `lws api/disaggregatedset/v1/disaggregatedset_types.go`（不在 `leaderworkerset/v1` 下）。`DisaggregatedSetSpec`：

- **`roles`**：1–10 个 `DisaggregatedRoleSpec`，每个有 `name`（如 `prefill`、`decode`）、可选的 `scaling`，并内联一个 `LeaderWorkerSetTemplateSpec`（即一个完整的 LWS `metadata` + `spec`）。每个角色就是一个 LWS；限制是 `rolloutStrategy.type` 必须为 RollingUpdate 且不能设 `partition`，因为跨角色的滚动由 DisaggregatedSet 统一编排。一个角色还可以再拆成几个 `subRoles`：共用这个角色的模板，各有各的副本数。
- **`slices`**：整套角色拓扑的独立副本数，默认 1。一个 slice 是"8 个 prefill + 2 个 decode"这样一份完整拓扑；改 `slices` 只增减份数、不触发滚动。
- **`placementPolicy`**：`type` 为 `None` / `ExclusiveSlice`（一个 slice 的所有角色放进同一拓扑域，slice 之间分散）/ `ExclusiveTopology`（再加一个域最多一个 slice），`topology` 是节点标签键。注入方式仍是 pod affinity。
- 校验规则（类型上的 CEL）：非 External、也没有 `subRoles` 的角色，`replicas` 要么全为 0、要么全大于 0——不能只留 decode 不留 prefill。

`scaling.mode` 为 `External` 时，控制器为该角色自动创建一个 `DisaggregatedSetRoleScaler`（`disaggregatedsetrolescaler_types.go`，名字 `<ds>-<role>`）。它只有一个 `spec.replicas`，带 `/scale` 子资源，`status.selector` 只选每个 group 的 leader（`leaderworkerset.sigs.k8s.io/worker-index=0`）。注释说得很直接：这是为了让 HPA、KEDA 或任何认 `/scale` 的控制器能**分别**驱动 prefill 与 decode 的副本数——第八章"PD 独立扩缩"在对象层的落点就是它。

llm-d 的 PD 分离与 wide-EP 两条配方直接用 DisaggregatedSet 部署（`llm-d guides/pd-disaggregation/modelserver/gpu/vllm/base/disaggregatedset.yaml`、`guides/wide-ep/modelserver/gpu/vllm/base/disaggregatedset.yaml`），prefill 与 decode 各是一个 role。

### 5. 扩缩容接口

`LeaderWorkerSet` 类型上的 kubebuilder 标记声明了 scale 子资源：`specpath=.spec.replicas, statuspath=.status.replicas, selectorpath=.status.hpaPodSelector`。`replicas` 字段的注释解释了设计：HPA 通过 `hpaPodSelector` 只看到 **leader Pod**，"所以实际上 HPA 看的是 leader 的指标；leader 可以聚合组内指标并作为一个汇总的自定义指标暴露"。对 vLLM 这正好：指标端点在 leader 的 API server 上，`vllm:num_requests_waiting` 天然是整个副本的数字。缩容时删除 leader 与它的 worker StatefulSet，整组一起消失。

### 6. 按组 drain：缩容与升级时排空在途请求

缩容删掉一个 group，滚动升级换掉一个 group，都从删除这个 group 的 leader Pod 开始：缩容时 leader StatefulSet 删掉序号最大的 leader Pod，升级时它按 `partition` 逐个删掉旧版本的 leader Pod 再按新模板重建。这时 leader 上还挂着几条流式请求，每条可能还要写一两分钟。要让它们写完，三件事都得对：新请求不再进来、引擎肯等在途请求、worker 在这段时间里一直活着。

下面以第 3 节的 `vllm-405b` 从 2 个 group 缩到 1 个为例，删掉的是 group 1（leader `vllm-405b-1`、worker `vllm-405b-1-1`）：

![缩掉 group 1 时一组 Pod 的排空时间线（示意）](/img/in-post/serving-platforms-group-drain-timeline.svg)

**说明**：

- **请求入口先摘掉 leader。**leader Pod 一有 `deletionTimestamp`，EndpointSlice 就把它的地址标成 `ready: false`、`terminating: true`，Service 不再给它新连接；llm-d-router 的 EPP 判断 Pod 能否接请求时，有 `deletionTimestamp` 的直接算不就绪（`pkg/epp/util/pod/pod.go` 的 `IsPodReady`），不再选它。但摘除和 kubelet 发 SIGTERM 是并行发生的，网关、kube-proxy 看到变化要几秒；`preStop` 里 sleep 几秒，让入口先摘干净再发信号。
- **vLLM 默认不等在途请求。**`--shutdown-timeout` 默认 0：API server 收到 SIGTERM 后，EngineCore 把所有未完成的请求以 `FINISHED_ABORTED` 结束，流式响应提前结束（`vllm/v1/engine/core.py` 的 `_handle_shutdown`）。设成大于 0 才进入 drain：新到的请求直接拒绝，已在跑的继续 step，没有剩余工作就退出，最多等这么多秒。
- **worker 比 leader 活得久。**worker StatefulSet 的 `ownerReferences` 指向 leader Pod（LWS `pkg/controllers/pod_controller.go` 的 `setControllerReferenceWithStatefulSet`）。StatefulSet 控制器删 Pod 用默认的后台级联，leader Pod 在优雅终止期间对象还在，垃圾回收器把这条 owner 引用当作有效的，不删 worker StatefulSet；等 leader 的 Pod 对象真正删掉，才回收 worker StatefulSet 和它的 Pod。所以在途请求生成到最后一个 token 时，worker 上的 8 个 rank 还在。这就是 `podTerminationPolicy: Sequential` 的行为；设成 `Parallel`，LWS 会在 leader 开始终止时就删掉 worker StatefulSet，在途请求跟着断。
- **宽限期按最长的流式请求定。**`terminationGracePeriodSeconds` 从删除那一刻算起，`preStop` 的时间也算在里面；到期 kubelet 发 SIGKILL，不管请求写没写完。所以 leader 的宽限期要大于 `preStop` sleep 加 `--shutdown-timeout`，`--shutdown-timeout` 要大于最长的流式请求。worker 收到 SIGTERM 时已经没有请求，用默认的 30 秒就行。

落到第 3 节的 YAML 上，只改 leader 模板的三处（数值示意：假设 `max_tokens` 上限 4096、每个 token 30 ms，最长一条约 2 分钟）：

```yaml title="leaderTemplate 里为排空加的三处"
    leaderTemplate:
      spec:
        terminationGracePeriodSeconds: 180     # > 10 s sleep + 150 s drain，留余量
        containers:
        - name: vllm
          args:
          - >-
            exec vllm serve /models/Llama-3.1-405B-Instruct
            ...
            --shutdown-timeout 150
          lifecycle:
            preStop:
              sleep: {seconds: 10}             # 先让 EndpointSlice / EPP 摘掉这个 leader
```

`preStop` 的 `sleep` 动作是 K8s 的稳定字段，镜像里不需要有 `sleep` 命令。

两个容易漏掉的情形：

1. **节点维护不要直接 `kubectl drain`。**它驱逐节点上的每个 Pod；驱逐的若是某个 group 的 worker，`RecreateGroupOnPodRestart` 会立刻以前台级联删掉 leader，worker StatefulSet 和 leader 一起被删，上面的顺序全被绕过，这个 group 的在途请求全断。先 `kubectl cordon` 节点，再删落在这台节点上的那些 group 的 leader Pod，让它们按上面的顺序排空后到别的节点上重建，最后再 drain。
2. **排空中的 group 占着卡却不接新请求。**它在宽限期里仍占着 16 张卡，同名的新 leader 要等旧 Pod 对象删掉才建得出来。缩容时这几分钟里能接新请求的只剩 group 0；滚动升级时这段空档由 `maxSurge: 1` 多起的那个 group 补上。缩容的节奏（第八章的稳定窗口、每次缩几个）要把这段时间算进去。

## 四、KServe：InferenceService 与 LLMInferenceService

KServe 有两条并行的 API：`serving.kserve.io/v1beta1` 的 `InferenceService` 面向"一个模型文件 + 一个模型服务器"的传统形态，`serving.kserve.io/v1alpha2` 的 `LLMInferenceService` 面向 LLM（`v1alpha1` 仍可提交，会转换成 `v1alpha2` 存储）。两者共用 storage-initializer 与 `ClusterServingRuntime` 这些基础设施，但对象模型完全不同。

### 1. InferenceService：三段式与两种模式

`pkg/apis/serving/v1beta1/inference_service.go` 的 `InferenceServiceSpec` 有四个字段：`predictor`（必填）、`transformer`（请求/响应的前后处理，调用 predictor）、`explainer`（可解释性，调用 predictor 或 transformer）、`canary`（渐进发布条目）。这就是"三段式"：每一段是一个独立的 Deployment 与 Service，请求经 transformer → predictor 串行。

`PredictorSpec`（`predictor.go`）是 "1-of" 语义：`sklearn`、`xgboost`、`tensorflow`、`pytorch`、`triton`、`onnx`、`huggingface`、`pmml`、`lightgbm`、`paddle` 各是一个内置服务器，或者用 `model`（`ModelSpec`，按 `modelFormat` 在 `ClusterServingRuntime` 里匹配运行时），或者直接给完整的 `containers`。`storageUri` 在 `PredictorExtensionSpec` 上；还有 `storageUris` 列表（多个模型挂到不同路径）与 `workerSpec`（`pipelineParallelSize`、`tensorParallelSize`，多节点 predictor，配套 `config/runtimes/kserve-huggingfaceserver-multinode.yaml`）。

`ComponentExtensionSpec`（`component.go`）是每一段共有的扩缩容与流量字段：`minReplicas` / `maxReplicas`、`scaleTarget` / `scaleMetric`（枚举 `cpu` / `memory` / `concurrency` / `rps`）、`autoScaling.metrics[]`（`type` 为 `Resource` / `External` / `PodMetric`；`External` 的 `metric.backend` 为 `prometheus` / `graphite`，带 `serverAddress` 与 `query`）、`containerConcurrency`、`timeout`、`canaryTrafficPercent`、`logger`、`batcher`。

部署模式由注解 `serving.kserve.io/deploymentMode` 控制。`pkg/constants/constants.go` 的 `DeploymentModeType` 有 `Knative`、`Standard`、`ModelMesh`，`ParseDeploymentMode` 把 `Serverless` 当作 `Knative`、`RawDeployment` 当作 `Standard`，默认 `Standard`。三种模式：

| 模式 | 生成的对象与扩缩 | 依赖 / 特点 |
|---|---|---|
| Knative（也接受 `Serverless`） | Knative Service + KPA<br/>按并发/rps 扩缩，能缩到零<br/>请求经 activator 排队 | 依赖 Knative Serving（默认命名空间 knative-serving）与一个 Ingress 实现 |
| Standard（也接受 `RawDeployment`） | Deployment + Service + HPA（或 KEDA，注解 `serving.kserve.io/autoscalerClass: keda`） | 不能原生缩零；对象最少、最接近手写 |
| ModelMesh | 多模型共享一组服务进程（模型按需装载卸载） | 面向大量小模型 |

Table: KServe 的三种部署模式

`AutoscalerClassType` 的枚举是 `hpa`、`kpa`、`external`、`keda`、`none`。对 LLM 有意义的只有 `Standard` + `keda`（或 `external`，把扩缩容交给第八章的 ScaledObject）——Knative 的 KPA 只认并发与 rps，不认引擎队列。

### 2. 一个 vLLM 的 InferenceService

KServe 内置了 `kserve-vllmserver` runtime（`config/runtimes/kserve-vllmserver.yaml`，`modelFormat` 名为 `vLLM`），它启动的是 vLLM 的 OpenAI 兼容服务，监听 8080，模型目录 `/mnt/models`（`constants.DefaultModelLocalMountPath`），`--served-model-name` 取 InferenceService 的名字。于是：

```yaml title="一个 vLLM 的 InferenceService"
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: qwen-7b
  namespace: serve
  annotations:
    serving.kserve.io/deploymentMode: Standard
    serving.kserve.io/autoscalerClass: keda
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 4
    autoScaling:
      metrics:
      - type: External
        external:
          metric:
            backend: prometheus
            serverAddress: http://prometheus.monitoring:9090
            query: sum(vllm:num_requests_waiting{model_name="qwen-7b"})
          target:
            type: AverageValue
            averageValue: "8"
    model:
      modelFormat:
        name: vLLM
      storageUri: hf://Qwen/Qwen2.5-7B-Instruct
      args: ["--tensor-parallel-size=1", "--max-model-len=8192"]
      resources:
        requests: {cpu: "8", memory: 32Gi}
        limits:
          cpu: "8"
          memory: 32Gi                  # 不写就沿用 runtime 自带的 cpu 1、memory 2Gi，加载 7B 权重时很可能被 OOM 杀掉
          nvidia.com/gpu: "1"
```

> [!WARNING] 这个 runtime 的启动命令和 vLLM 0.37 不兼容
>
> 它的 `command` 还是 `python -m vllm.entrypoints.openai.api_server`。vLLM 0.35 会打印弃用警告，并写明 0.37 删除这个入口，改用 `vllm serve`。用新镜像之前，先复制一份 `ClusterServingRuntime`，把 `command` 改成 `["vllm", "serve"]`，`args` 里的 `--model=/mnt/models` 改成位置参数 `/mnt/models`。

它能表达单 Pod 的两种形态和一段式的扩缩容，但没有 PD 分离、没有 InferencePool、没有 KV 感知路由——这些是下一个 CRD 的事。

### 3. LLMInferenceService：字段

`pkg/apis/serving/v1alpha2/llm_inference_service_types.go` 的 `LLMInferenceServiceSpec`：

- `model`：LLMModelSpec——`uri`（hf:// s3:// pvc:// oci://，storage-initializer 据此下载）、`name`（请求里的 model 字段，默认 `metadata.name`）、`lora`（`adapters[]`、`maxRank` → `--max-lora-rank`、`maxAdapters` → `--max-loras`、`maxCpuAdapters` → `--max-cpu-loras`）
- `storageInitializer`：`enabled`：false 时不注入 init 容器（模型已由别的方式放好）
- （WorkloadSpec 内联）
  - `replicas`：静态副本数；与 `scaling` 互斥（类型上的 CEL 校验）
  - `scaling`：ScalingSpec——`minReplicas`、`maxReplicas`，再加 `keda` 或 `wva`，必须写一个且只能写一个
    - `keda`：自己写 `triggers[]`（就是 KEDA 的触发器），以及 `pollingInterval`、`cooldownPeriod`、`idleReplicaCount`、`fallback`、`advanced`；控制器原样写进它生成的 `ScaledObject`
    - `wva`：由 Workload Variant Autoscaler 算出期望副本数，再经 `hpa` 或 `keda` 执行。llm-d 从 v0.10.0 起把 WVA 的指南标为弃用，v1.1.0 的文档里已经没有它，新服务用 `keda`
  - `rolloutStrategy`：`maxUnavailable`、`maxSurge`，映射到生成的 Deployment 或 LWS
  - `parallelism`：ParallelismSpec——`tensor`、`pipeline`、`data`、`dataLocal`、`dataRPCPort`、`expert`
  - `template`：PodSpec——单节点时是唯一的 Pod；多节点时是 head/leader；PD 时顶层是 decode
  - `worker`：PodSpec——出现即触发多节点（LWS）部署，控制器负责 head 与 worker 的发现
- `router`：RouterSpec——`route`（`{}` 表示由控制器创建 HTTPRoute；`http.refs` 引用自建的；`group`/`weight` 做多个 llmisvc 间的按权重分流）、`gateway`（`{}` 用默认 Gateway，`refs` 引用已有）、`ingress`（与前两者互斥）、`scheduler`（`{}` 即部署 EPP：`pool.spec` 内联 InferencePool 或 `pool.ref` 引用；`template` 是 EPP 的 PodSpec；`config.inline` / `config.ref` 是 EndpointPickerConfig；`replicas`）
- `prefill`：WorkloadSpec——出现即 PD 分离，"inspired by the llm-d architecture"，prefill 与 decode 各自独立扩缩
- `tracing`：TracingSpec——`exporterEndpoint`、`sampler`、`samplerArg`
- `baseRefs`：`[]LocalObjectReference` → LLMInferenceServiceConfig，按顺序合并，后者覆盖前者，本对象 spec 优先级最高

`LLMInferenceServiceConfig` 与 `LLMInferenceService` 共用 `LLMInferenceServiceSpec`——它就是一份可以被继承的 spec 模板。

### 4. 完整示例

一个 PD 分离、带调度器的 70B 服务；顶层 `template` 是 decode，`prefill.template` 是 prefill；权重从 PVC 直挂（不下载）：

```yaml title="serve/llmisvc.yaml：PD 分离的 70B 服务"
# mini-platform/serve/llmisvc.yaml
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata:
  name: llama-70b
  namespace: serve
spec:
  model:
    uri: pvc://llama-70b-weights
    name: llama-70b
  parallelism:
    tensor: 4
  replicas: 2                              # decode 副本数；想交给自动扩缩就换成 scaling
  router:
    gateway: {}                            # 用集群默认的 Gateway
    route: {}                              # 控制器创建 HTTPRoute
    scheduler: {}                          # 部署 EPP + InferencePool（llm-d Router）
  template:
    containers:
    - name: main                           # 名字必须是 main，才能与 well-known config 里的容器合并
      env:
      - name: VLLM_ADDITIONAL_ARGS         # 追加到 vllm serve 后面的参数
        value: "--max-model-len 16384"
      resources:
        limits:
          nvidia.com/gpu: "4"
          rdma/rdma_shared_device_a: 1
      startupProbe:                        # 只把宽限从 10 分钟放到 30 分钟，路径和端口沿用默认
        periodSeconds: 30
        failureThreshold: 60
  prefill:
    replicas: 4
    parallelism:
      tensor: 2
    template:
      containers:
      - name: main
        env:
        - name: VLLM_ADDITIONAL_ARGS
          value: "--max-model-len 16384"
        resources:
          limits:
            nvidia.com/gpu: "2"
            rdma/rdma_shared_device_a: 1
```

用户没写镜像、`vllm serve` 命令和端口，也没写 KV 传输：这些来自控制器自动合并的 well-known config。PD 形态下，启动脚本发现镜像里有 NIXL、用户又没给 `--kv-transfer-config`，就自动加上 `NixlConnector`，prefill 侧 `kv_role` 是 `kv_producer`，decode 侧是 `kv_consumer`。

### 5. 控制器生成什么

`pkg/controller/v1alpha2/llmisvc/config_merge.go` 的 `combineBaseRefsConfig` 按 spec 的形状决定合并哪些 `LLMInferenceServiceConfig`（名字前缀由环境变量 `LLM_INFERENCE_SERVICE_CONFIG_PREFIX` 决定，默认 `kserve-`）：

| spec 的形状 | 合并的 config | 内容 |
|---|---|---|
| `router.scheduler` 非空且 pool 无 ref | `kserve-config-llm-scheduler` | EPP Deployment + InferencePool 的模板 |
| `router.route` 非空且无 `http.refs` | `kserve-config-llm-router-route` | HTTPRoute 模板 |
| `prefill` 为空 且 `worker` 为空 | `kserve-config-llm-template` | 单节点：一个 Deployment |
| `prefill` 为空 且 `worker` 非空 | DP：`kserve-config-llm-worker-data-parallel`<br/>PP：`kserve-config-llm-worker-pipeline-parallel`（要自己建） | 多节点：一个 LWS |
| `prefill` 非空 | `*-prefill-template` / `*-decode-template` /<br/>`*-prefill-worker-{data,pipeline}-parallel` / `*-decode-worker-{data,pipeline}-parallel` | prefill 侧 / decode 侧各自按上面的规则选 |
| `tracing` 非空 | `kserve-config-llm-tracing` | |

Table: combineBaseRefsConfig 的合并规则

PP 那几份 config 代码会去找，但 KServe 的安装包里没有带。只写 `parallelism.pipeline` 而不自己建这份 config，服务会停在 `ConfigNotFound`；第三章那种 TP × PP 的跨机副本，直接用 LWS 更省事。

上表选中的 config 先合并，然后追加用户的 `baseRefs`（覆盖 well-known），最后本对象自己的 spec 覆盖一切。

这些 config 的实体在 `config/llmisvcconfig/`。`config-llm-template.yaml` 里的 `main` 容器用 `ghcr.io/llm-d/llm-d-cuda:v0.9.0` 镜像（llm-d 已弃用这个镜像、改推上游的 `vllm/vllm-openai`，KServe 0.21 的默认值还没换；要换就在 `template` 的 `main` 容器里写 `image`），入口脚本先按 `KSERVE_INFER_ROCE` 探测 RoCE 网卡并设置 `NCCL_IB_HCA` / `UCX_NET_DEVICES`，最后执行：

{% raw %}
```text title="config-llm-template.yaml 的 vllm serve 入口"
vllm serve /mnt/models
  --served-model-name "{{ .Spec.Model.Name }}" "publishers/{{ .ObjectMeta.Namespace }}/models/{{ .Spec.Model.Name }}"
  --port 8000
  ${ACCESS_LOG_ARGS} ${SHUTDOWN_TIMEOUT_ARGS} ${KV_TRANSFER_ARGS}
  {{- if and .Spec.Parallelism .Spec.Parallelism.Tensor }} --tensor-parallel-size {{ .Spec.Parallelism.Tensor }}{{- end }}
  ${VLLM_ADDITIONAL_ARGS} $@
```
{% endraw %}

中间三组参数由脚本按 vLLM 版本决定加不加，其中 `SHUTDOWN_TIMEOUT_ARGS` 就是[第三章第 6 节](#6-按组-drain缩容与升级时排空在途请求)的 `--shutdown-timeout`。它的值由控制器算：宽限期 − 15 秒 `preStop` − 5 秒余量。模板的宽限期默认是 60 秒，所以只给在途请求 **40 秒**，更长的流式回答仍会被切断；要写完它们，得在 `template` 里把 `terminationGracePeriodSeconds` 调大。模板变量由 `ReplaceVariables`（同文件）代入。`config-llm-scheduler.yaml` 里 EPP 的镜像是 `ghcr.io/llm-d/llm-d-router-endpoint-picker:v0.10.0`，参数 `--pool-name` / `--pool-namespace` 指向控制器创建的 InferencePool——**这就是 llm-d 被嵌入 KServe 的方式**：KServe 不自己实现调度器，它生成 llm-d Router 的 EPP Deployment、GIE 的 `InferencePool`（`inference.networking.k8s.io`）与 Gateway API 的 `HTTPRoute`，把 Gateway → EPP → Pod 这条链接起来。[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)会从网关的角度再看这条链。

多节点走 `workload_multi_node.go`：`expectedMainMultiNodeLWS` / `expectedPrefillMultiNodeLWS` 生成 `LeaderWorkerSet`，`reconcileMultiNodeWorkload` 用 `PreserveLWSReplicas` 选项保留外部扩缩容器改过的副本数。也就是说，LLMInferenceService 多节点形态的底层仍是第三章的 LWS。

把第 4 节那个 PD 分离示例交给控制器，生成物与请求路径如下。上排是 spec 的三块字段，下面是 K8s 里实际出现的对象；实线是控制器的"生成 / 引用"关系，虚线是运行时的请求流——两者是两回事，排障时要分开看：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：LLMInferenceService 的生成物与请求路径：spec 的三块字段生成 HTTPRoute、InferencePool、EPP 与 prefill / decode 的 LWS，实线是生成或引用、虚线是请求流
flowchart TB
    subgraph spec["LLMInferenceService llama-70b（用户写的）"]
        Srouter["<b>router:</b><br/>• gateway #123;#125;<br/>• route #123;#125;<br/>• scheduler #123;#125;"]
        Swork["<b>model.uri pvc://…</b><br/>• template(TP=4, replicas 2)<br/>• prefill(TP=2, replicas 4)"]
        Sscaling["<b>scaling</b><br/>• 顶层 scaling：decode<br/>• prefill.scaling：prefill（可选）"]
    end
    GW["<b>Envoy（Gateway 的数据面）</b><br/>• 请求与响应都经过它"]
    HR["<b>HTTPRoute</b><br/>• parentRef → 默认 Gateway<br/>• backendRef → InferencePool"]
    IP["<b>InferencePool llama-70b</b><br/>• selector: llm-d 标签<br/>• endpointPickerRef → EPP"]
    EPP["<b>Deployment EPP</b><br/>• llm-d-router-endpoint-picker<br/>• --pool-name llama-70b"]
    PRE["<b>Deployment prefill（有 worker 时为 LWS）</b><br/>• 4 × 2 GPU<br/>• kv_producer<br/>• pvc 直挂 /mnt/models"]
    DEC["<b>Deployment decode（有 worker 时为 LWS）</b><br/>• 2 × 4 GPU<br/>• kv_consumer<br/>• PD sidecar + vLLM<br/>• pvc 直挂 /mnt/models"]
    SO["<b>HPA / KEDA ScaledObject</b><br/>• decode 与 prefill 各一个"]
    Srouter --> HR
    HR -- "backendRef" --> IP
    IP -- "endpointPickerRef" --> EPP
    Swork --> PRE
    Swork --> DEC
    Sscaling --> SO
    SO -- "/scale" --> PRE
    SO -- "/scale" --> DEC
    HR -- "parentRef" --> GW
    GW -. "1. 按 HTTPRoute 匹配，backend 是 pool 而非 Service" .-> IP
    GW -. "2. ext_proc 问 EPP 发给谁" .-> EPP
    EPP -. "3. 回 decode Pod + x-prefiller-host-port" .-> GW
    GW -. "4. 转发到 decode Pod" .-> DEC
    DEC -. "5. sidecar 先把请求转给 prefill" .-> PRE
    PRE -. "6. KV 经 NIXL / RDMA 直传" .-> DEC
    classDef user fill:#fef3c7,stroke:#b45309;
    classDef obj fill:#dbeafe,stroke:#1d4ed8;
    classDef eng fill:#dcfce7,stroke:#15803d;
    class Srouter,Swork,Sscaling user;
    class GW,HR,IP,EPP,SO obj;
    class PRE,DEC eng;
```

排障时按这张图找对象：

- `kubectl get httproute,inferencepool,deploy,lws -n serve` 能看到全部生成物；
- 图里第 3 步的头是 KServe 内置的 EPP v0.10.0 发的；llm-d-router v1.1.0 改叫 `x-llm-d-prefiller-host-port`，旧名暂时一起发，自己换 EPP 镜像后按新名找；
- 请求 5xx 先看 EPP 日志（是否选到了 Pod），再看 decode Pod 的 vLLM 日志（KV 是否收到）；
- 改了 `template` 却没生效，多半是 well-known config 与本对象 spec 的合并优先级问题。

### 6. 权重加载路径

`InferenceService` 由 Pod webhook `pkg/webhook/admission/pod/storage_initializer_injector.go` 注入，`LLMInferenceService` 由控制器在生成 Pod 模板时处理（`pkg/controller/v1alpha2/llmisvc/workload_storage.go` 的 `attachModelArtifacts`，只认 `pvc://`、`hf://`、`s3://`、`oci://`、`oci+native://`）；两边都按 `storageUri` 的 scheme 分三条路（scheme 常量在 `pkg/constants/constants.go`）：

- **`pvc://<claim>[/path]`**：`CommonStorageInitialization` 把 PVC URI 单独分出来，"直接作为卷挂载，不需要 init 容器"，卷名 `kserve-pvc-source`，挂到 `/mnt/models`（默认只读，注解可改）。这是最快的路径——权重已在并行文件系统上，就绪时间只剩读到显存。
- **`s3://`、`gs://`、`hf://`、`https://`**：注入名为 `storage-initializer` 的 initContainer（镜像 `kserve/storage-initializer`），下载到 emptyDir 卷 `kserve-provision-location`，主容器再从 `/mnt/models` 读。下载由 `ClusterStorageContainer`（`pkg/apis/serving/v1alpha1/storage_container_types.go`）按 URI 前缀匹配容器镜像与凭据，`predictor.storageContainerName` 可指定。代价是每个副本都要完整下一遍，140 GB 在对象存储上的下载时间直接计入扩容时间。
- **`oci://`**：模型打成 OCI 镜像。`InjectModelcar` 有两种模式：默认的 **modelcar** 是一个 sidecar 容器，与主容器共享进程命名空间，主容器通过 `/proc/<pid>/root` 的符号链接读它的文件系统；`oci+native://` 走 K8s 的 `ImageVolumeSource`（image volume），把镜像直接作为卷挂载。两者都把权重分发交给镜像仓库与节点的镜像缓存——[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html#六推理侧的权重分发)里"权重进镜像"的方案在这里落地。

`LLMInferenceServiceSpec.storageInitializer.enabled: false` 关掉注入，用于权重已经由别的机制放好的场景。KServe 还有一组 `LocalModelCache` / `LocalModelNodeGroup` / `LocalModelNode` CRD（`pkg/apis/serving/v1alpha1/local_model_cache_types.go`，`sourceModelUri`、`modelSize`、`nodeGroups`），把模型预先拉到一组节点的本地盘上，Pod 调度到这些节点时直接用——这是把"拉权重"从扩容路径上移走的平台级做法。

这几条路径各要读多久、并发扩容时源上的热点怎么办、该按什么顺序选，见[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html#六推理侧的权重分发)。

## 五、Triton 与 Ray Serve：另两种组织方式

### 1. Triton：model repository 与 config.pbtxt

Triton Inference Server 把"服务什么"表达成一个目录树（`triton-server docs/user_guide/model_repository.md`，`tritonserver --model-repository=<path>`，可指定多个，支持本地路径、S3、GCS、Azure）：

```text title="Triton model repository 的目录树"
<model-repository-path>/
  <model-name>/
    config.pbtxt
    [<output-labels-file> ...]
    [configs/ <custom-config-file>.pbtxt ...]
    <version>/            数字目录，一个版本一个
      <model-definition-file>
```

`config.pbtxt`（`model_configuration.md`）最少要有 `platform` 和/或 `backend`、`max_batch_size`、`input` 与 `output`。一个 TensorRT 模型的例子（文档原文的最小配置，加上实例组与动态批处理）：

```text title="一个 TensorRT 模型的 config.pbtxt"
name: "resnet50"
platform: "tensorrt_plan"
max_batch_size: 8
input [
  { name: "input0", data_type: TYPE_FP32, dims: [ 3, 224, 224 ] }
]
output [
  { name: "output0", data_type: TYPE_FP32, dims: [ 1000 ] }
]
instance_group [
  { count: 2, kind: KIND_GPU }          # 每张 GPU 两个执行实例，并发处理
]
dynamic_batching {
  preferred_batch_size: [ 4, 8 ]
  max_queue_delay_microseconds: 100
}
```

字段语义：`max_batch_size` 为 0 表示模型不支持 Triton 的批处理；`instance_group` 的 `count` / `kind` / `gpus` 控制每张卡起几个实例、放在哪几张卡；`dynamic_batching`（`batcher.md`）把独立到达的请求合成一个 batch，`preferred_batch_size` 是优先凑的尺寸，`max_queue_delay_microseconds` 是为凑批最多等多久，还有 `preserve_ordering`、`priority_levels` 与队列策略；`sequence_batching` 用于有状态模型，`iterative_sequence: true` 让一个请求被反复调度直到生成完成——文档 "Continuous/Inflight Batching with Iterative Sequences" 一节说明这是 LLM 连续批处理在 Triton 调度器里的表达。`model_transaction_policy { decoupled: true }` 允许一个请求返回多个响应，是流式输出的前提。

### 2. ensemble

`ensemble_models.md` 的 `platform: "ensemble"` 把多个模型串成一张 DAG，`ensemble_scheduling.step[]` 每一步指定 `model_name`、`model_version`，用 `input_map` / `output_map` 把上一步的输出张量名接到下一步的输入名：

```text title="ensemble_scheduling 的 step 定义"
ensemble_scheduling {
  step [
    { model_name: "image_preprocess_model"  model_version: -1
      input_map  { key: "RAW_IMAGE"          value: "IMAGE" }
      output_map { key: "PREPROCESSED_OUTPUT" value: "preprocessed_image" } },
    { model_name: "classification_model"    model_version: -1
      input_map  { key: "FORMATTED_IMAGE"    value: "preprocessed_image" }
      output_map { key: "CLASSIFICATION_OUTPUT" value: "CLASSIFICATION" } }
  ]
}
```

中间张量不出进程、不经网络，这是 ensemble 相对 KServe transformer → predictor 两个 Pod 串联的优势；代价是所有阶段绑在同一个 Triton 进程里，不能独立扩缩。

### 3. Triton 作为通用服务器 vs vLLM 作为引擎

Triton 的抽象是"张量进、张量出"，调度器（dynamic / sequence / ensemble）与后端（TensorRT、ONNX Runtime、PyTorch、Python、TensorRT-LLM、vLLM）分离，一份进程可以同时服务几十个不同框架的模型，指标是 `nv_inference_request_success`、`nv_inference_queue_duration_us`、`nv_inference_pending_request_count` 这类按模型分的通用计数（`metrics.md`）。vLLM 的抽象是"一个模型的 OpenAI 兼容服务"，调度器就是连续批处理与 KV cache 管理本身，没有多模型、没有 DAG，指标全是 LLM 特有的。

两者可以叠：Triton 有 vLLM backend（文档 `docs/backend_guide/vllm.rst` 指向 `vllm_backend` 仓库；`docs/introduction/compatibility.md` 列出 `nvcr.io/nvidia/tritonserver:<yy.mm>-vllm-python-py3` 容器及其内置的 vLLM 版本）。这时 vLLM 作为一个 Python 后端在 Triton 进程内运行，模型目录里放一个 `model.json`（vLLM 引擎参数）而不是权重，Triton 负责协议、多模型与指标，vLLM 负责 LLM 调度——具体格式以 vllm_backend 文档为准。什么时候值得这样叠：已经有 Triton 的多模型平台（视觉、语音、排序模型都在上面），LLM 只是其中一种；或者需要 ensemble 把 tokenizer、LLM、后处理串在一个进程里。反之，纯 LLM 平台直接跑 vLLM 更简单，OpenAI 协议、`/metrics`、多节点都是原生的。

### 4. Ray Serve：用代码描述拓扑

Ray Serve 的单位是 **deployment**：一个 Python 类加 `@serve.deployment` 装饰器，声明副本数、每副本资源（`ray_actor_options={"num_gpus": 1}`）与自动扩缩容（`autoscaling_config` 里的 `min_replicas`、`max_replicas`、`target_ongoing_requests`）。多个 deployment 用 `.bind()` 组成一张图（一个 application），一个 deployment 的方法可以直接 `await` 另一个的 handle——多阶段流水线（tokenize → embed → LLM → rerank）是 Python 调用而不是 YAML 里的 step。Ray 自己的调度器在 Ray 集群内放置副本，K8s 只看到 Ray 的 head 与 worker Pod。

Ray 也提供 `ray.serve.llm` 模块，把 vLLM 包装成 deployment 并暴露 OpenAI 兼容路由；`kuberay ray-operator/config/samples/ray-service.llm-serve.yaml` 用 `import_path: ray.serve.llm:build_openai_app`，在 `llm_configs` 里给 `model_loading_config`、`engine_kwargs`（直接是 vLLM 的引擎参数）与 `deployment_config`（`autoscaling_config.target_ongoing_requests: 64`，以及与它平级的 `max_ongoing_requests: 128`）。这里的扩缩容信号是 Ray Serve 自己计的每副本在途请求数，与 vLLM 的队列长度接近，但不是同一个数。

### 5. RayService

KubeRay 的 `RayService`（`ray.io/v1`，`kuberay ray-operator/apis/ray/v1/rayservice_types.go`）把一个 Ray 集群与其上的 Serve 应用作为一个对象：

- **`serveConfigV2`**：字符串，就是 Ray Serve 的 application 配置 YAML（`applications[].import_path`、`route_prefix`、`args`、`deployments[]`）。
- **`rayClusterConfig`**：一个完整的 `RayClusterSpec`——`rayVersion`、`headGroupSpec`（`rayStartParams`、Pod 模板）、`workerGroupSpecs[]`（`groupName`、`replicas` / `minReplicas` / `maxReplicas`、`numOfHosts`、`rayStartParams`、Pod 模板）、`enableInTreeAutoscaling` 与 `autoscalerOptions`（`upscalingMode`、`idleTimeoutSeconds`、`version`）。
- **`upgradeStrategy.type`**：`NewCluster`（起一个新集群，就绪后切流量）、`NewClusterWithIncrementalUpgrade`（新集群按 `clusterUpgradeOptions` 的 `stepSizePercent` / `intervalSeconds` / `maxSurgePercent` 逐步接流量，Beta、默认开启；流量经 Gateway API 切，`gatewayClassName` 新建一个 Gateway、`gatewayRef` 接已有的，二选一）、`None`。
- 其余：`rayClusterDeletionDelaySeconds`、`excludeHeadPodFromServeSvc`、`suspend`。

三层扩缩容：Ray Serve autoscaler 按 `target_ongoing_requests` 增减 deployment 副本（Ray actor），Ray autoscaler 在 actor 放不下时增加 worker Pod（`workerGroupSpecs.replicas` 在 `minReplicas` / `maxReplicas` 之间），K8s cluster autoscaler 再在 Pod Pending 时加节点。三层各有自己的延迟，LLM 副本的 8 分钟就绪时间落在第一层与第二层之间。

RayService 适合的场景：Python 逻辑重、多阶段、需要在阶段之间传大对象（Ray 的对象存储在进程间零拷贝）、团队已经用 Ray 做数据处理与训练。不适合：只是一个 vLLM 进程加扩缩容——Ray 的 head、GCS、dashboard 是额外的运维面，升级要整集群切换。

## 六、llm-d

### 1. 三个核心概念

`llm-d docs/architecture/README.md` 把架构分成七块：Router、模型服务器、PD 分离、KV cache 管理、编排、自动扩缩容、批处理。一条请求要经过的核心概念是三个：

- **llm-d Router**：请求的入口，做 LLM 感知的负载均衡、排队与策略执行。它由两部分组成——**Proxy**（`router/proxy.md`）是一个符合 GIE 规范的 L7 代理，接收请求后通过 `ext-proc` 协议咨询 EPP；**EPP（Endpoint Picker）**（`router/epp.md`）是路由引擎，按实时指标、KV cache 亲和与配置的策略给模型服务器 Pod 打分并选出目标。EPP 的代码在 llm-d-router 仓库的 `pkg/epp/` 目录。
- **InferencePool**：来自 GIE 的 API（`inference.networking.k8s.io/v1`，GIE 仓库只保留 InferencePool API、`apix/v1alpha1` 扩展 API、轻量参考 EPP `pkg/lwepp` 与 conformance），用标签选择器把服务同一基础模型的 Pod 归为一组，文档称之为 "LLM-optimized Service"。pool 内可以再按 Pod 标签区分角色（`llm-d.ai/role` 区分 prefill 与 decode）；不同精度或成本档位（如 BF16 与 FP8）则是两个独立的 pool，用 `HTTPRoute` 权重在池间切流（[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html#1-池间灰度httproute-权重)）。
- **Model Server**：vLLM 或 SGLang。引擎要按 model server protocol 暴露排队数、运行数、KV 使用率等指标，EPP 才能打分；这份接口清单与各引擎的指标对应名见[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html#3-引擎给了什么model-server-protocol)。

三个概念在一条请求上怎样协作——EPP 的请求控制流水线、filter / scorer / picker 的插件链、PD 分离时一次选出 prefill 与 decode 两个 Pod 的时序——属于路由，在[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html#四eppllm-d-router-的调度框架)展开。部署这一侧只需要记住一点：**EPP 的所有评分输入都来自 Model Server 的指标约定**——引擎不导出 `vllm:kv_cache_usage_perc` 或不发 KV 事件，对应的打分器就给所有副本同分，选择只由其余打分器决定。

高级模式在此之上叠加：KV cache 管理（前缀感知路由的近似与精确两种、`KVEvents` 驱动的 KV-Cache Indexer、CPU/SSD 分层卸载、P2P 前缀共享）、PD 分离（Router 同时选 prefill 与 decode 端点，decode Pod 上的 sidecar 协调 KV 传输，见[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html#5-pd-分离的-profile-与-sidecar)）、预测延迟路由（XGBoost 在线训练的 latency predictor sidecar）、批处理、自动扩缩容。

### 2. 交付物

`docs/api-reference/artifacts.md` 列出发布产物，按 v1.1.0 整理如下：

| 类别 | 内容 |
|---|---|
| CRD | InferencePool（GIE）；InferenceObjective、InferenceModelRewrite（llm-d-router） |
| Router Helm | `oci://ghcr.io/llm-d/charts/llm-d-router-standalone`：InferencePool + EPP + 同 Pod 的 Envoy sidecar，不需要 K8s Gateway<br/>`oci://ghcr.io/llm-d/charts/llm-d-router-gateway`：EPP + InferencePool，接已有 Gateway（Istio、AgentGateway、Envoy AI Gateway（现名 Agent Router）、GKE 等）<br/>chart 源码在 llm-d-router 仓库的 `config/charts/` |
| 镜像 | `ghcr.io/llm-d/llm-d-router-endpoint-picker`（EPP）、`llm-d-router-disagg-sidecar`（PD 的 sidecar） |
| Model Server | 用上游镜像 `vllm/vllm-openai`、`lmsysorg/sglang`；llm-d 自建的 `llm-d-cuda` / `llm-d-aws` / `llm-d-rocm` / `llm-d-cpu` 都已弃用，仍在发布的是 `llm-d-xpu`、`llm-d-xpu-sglang` |
| 部署方式 | Kustomize：`guides/recipes/modelserver/` 的 base（single-host、multi-host）+ components（镜像、模型缓存、监控、优雅退出）<br/>+ 各 guide 的 overlay（`patch-decode.yaml` / `patch-prefill.yaml`） |

Table: llm-d 的交付物

**模型服务器用 Kustomize（`guides/recipes/`）部署**，Router 用 Helm。guide 里的模型服务器就是普通的 `Deployment`（单机形态）或 `DisaggregatedSet`（PD 分离、wide-EP），加上 llm-d 需要的标签（`llm-d.ai/model`、`llm-d.ai/role`、`llm-d.ai/inference-serving`）与 vLLM 参数。

### 3. well-lit paths

`guides/README.md` 把经过测试与基准的部署配方分成几组：

| 分组 | 路径 |
|---|---|
| Intelligent Routing | Optimized Baseline（前缀缓存 + 负载感知路由）<br/>Predicted Latency-Based Routing |
| Advanced KV-Cache Management | Precise Prefix Cache Routing<br/>Tiered Prefix Cache<br/>P2P KV Cache Sharing（实验）<br/>Hyperconverged CephFS KV-Cache Offloading |
| Serving Large Models | Prefill/Decode Disaggregation（gpt-oss-120b，默认 1 × TP=1 prefill + 1 × TP=4 decode）<br/>Wide Expert-Parallelism（DeepSeek-R1 跨节点 DP/EP） |
| Multimodal / Stateful APIs | 多模态与 Omni 模型<br/>Responses API（实验） |
| Models | 按「模型 + 加速器」调好的整套配方：DeepSeek-V4、GLM-5.2、Kimi-K3.1-Pro、Nemotron 3 Ultra、Qwen3.5-397B |
| Operations | 自动扩缩容（KEDA + EPP 指标）<br/>加快启动（Fast Model Actuation、Pod Snapshots、ModelExpress P2P）<br/>滚动发布<br/>Flow Control、多池、多模型路由<br/>Batch Serving<br/>RL 等集成 |

Table: llm-d 的 well-lit paths

每条路径两件东西：Router 的 Helm values（EPP 的 `EndpointPickerConfig` 插件链）与模型服务器的 Kustomize overlay。PD 路径的 `router/pd-disaggregation.values.yaml` 用两个 `schedulingProfiles` 分别选出 prefill 与 decode 端点，插件链见[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html#5-pd-分离的-profile-与-sidecar)。什么时候该用 PD，`docs/architecture/disaggregation/pd-disaggregation.md` 说得清楚：中大模型、长输入（10k ISL 而不是 200）、稀疏 MoE（mixture of experts，混合专家模型） 才值得分离；prefill 用少并行多副本、decode 用多并行少副本；调 xPyD 比例，例如 5k 输入、250 输出的 gpt-oss-120b 用 8 个 TP=1 的 prefill 配 2 个 TP=4 的 decode。

### 4. 与 KServe 的关系

`artifacts.md` 的提示直接说明了分工："llm-d 遵循模块化部署模式，允许逐步采用功能。寻求单一 CRD 驱动部署模式的用户应考虑 KServe 的 LLMInferenceService。" 反过来看第四章：KServe 的 `LLMInferenceService` 生成的 EPP 镜像是 `llm-d-router-endpoint-picker`，decode Pod 里的 sidecar 是 `llm-d-router-disagg-sidecar`，PD 分离的注释写 "inspired by the llm-d architecture"。两者的关系是：**llm-d 定义架构与组件（Router/EPP、InferencePool 的用法、模型服务器的标签与参数约定、well-lit paths），KServe 把这套架构包成一个 CRD 加一组可继承的 config**。用 llm-d 原生方式，你直接改 Helm values 与 Kustomize overlay，每个组件都看得见；用 KServe，你写一个 spec，控制器替你生成 Deployment / LWS、InferencePool、EPP、HTTPRoute 并维持一致。前者适合要精细控制路由插件与引擎参数的团队，后者适合要给多个团队提供自助入口的平台。

## 七、Dynamo

Dynamo 是 NVIDIA 开源的推理编排框架（Apache-2.0，核心用 Rust 写），和 llm-d 解决的是同一类问题：很多个引擎副本怎样组成一个服务。它不替代引擎，worker 里跑的仍是 vLLM、SGLang 或 TensorRT-LLM。和前面几章的组件相比，它管的范围最大：请求入口、路由、PD 分离、定初始配置、扩缩容、K8s 对象，都由它自己的组件完成，也不要求集群里有 Gateway API。

### 1. Dynamo 的组件与职责

| 组件 | 做什么 | 跑在哪里 |
|---|---|---|
| Frontend | OpenAI 兼容的 HTTP 入口：套 chat template、分词、校验，最后把 token 转回文本 | 独立的 Pod，不占 GPU |
| Router | 给每个请求选 worker；手里有一份「哪个 worker 有哪些前缀块」的索引，和每个 worker 的在途负载 | Frontend 进程内 |
| Worker | 包了一层 Dynamo 运行时的引擎，如 `python3 -m dynamo.vllm`；分 `prefill`、`decode` 和两段都做的 `worker` 三种 | GPU Pod |
| NIXL（NVIDIA Inference Xfer Library） | 把 KV cache 从 prefill 的显存直接传到 decode 的显存 | worker 进程内 |
| Planner | 看负载或延迟目标，改各组 worker 的副本数 | 独立的 Pod，可以不装 |
| Profiler | 部署之前估算：给定模型、GPU 型号和延迟目标，该用什么配置 | 一次性的 Job |
| Operator | 把 `DynamoGraphDeployment` 展开成 Pod | 集群级，装一次 |

Table: Dynamo 的组件、职责与位置

它们之间有三条互相独立的通路：

![Dynamo 的组件与三条通路：发现、请求、事件](/img/in-post/serving-platforms-dynamo-components.svg)

**说明**：

- **发现**：worker 起来后把自己登记到 K8s（`DynamoWorkerMetadata` 加 EndpointSlice），Frontend 从这里知道有哪些 worker、各是什么角色。在 K8s 里不需要另装 etcd。
- **请求**：Frontend 直接连 worker，默认走 TCP，可以换成 NATS。
- **事件**：worker 每写入或淘汰一块 KV 就发一个事件，默认走 ZMQ，Router 用它更新前缀索引。
- **绿线**是 KV 数据，只在两个 worker 之间走，不经过 Frontend。
- **图里省了两条线**：prefill worker 同样要登记自己；Planner 改副本数要经过 K8s，不是直接改 Pod。

和 llm-d 最大的结构差别在入口：llm-d 的请求先到 Envoy，Envoy 再问 EPP「发给谁」；Dynamo 的 Frontend 自己就是入口，选 worker 是进程内的一次函数调用。

### 2. 一个 PD 分离的请求在 Dynamo 里怎样走

PD 分离时，一个请求要选两次 worker：

```mermaid
%% 图：Dynamo 里一个 PD 分离请求的路径：先选 prefill，再选 decode，KV 由 decode 直接去拉
sequenceDiagram
    participant C as 客户端
    participant F as Frontend（含 Router）
    participant P as prefill worker
    participant D as decode worker

    C->>F: 1. POST /v1/chat/completions
    Note over F: 2. 套 chat template、分词<br/>按成本选出 prefill worker
    F->>P: 3. token 序列
    Note over P: 4. 算完整段 prompt，KV 留在显存里
    P-->>F: 5. disaggregated_params（KV 在哪里、怎样取）
    Note over F: 6. 按 decode 负载选出 decode worker
    F->>D: 7. token 序列 + disaggregated_params
    D->>P: 8. NIXL：从 prefill 的显存读 KV
    loop 每个输出 token
        D-->>F: 9. token id
        F-->>C: 10. 反分词后的文本（SSE）
    end
```

**说明**：

- 第 5 步返回的只是一份「取件单」，KV 本身还在 prefill 的显存里，第 8 步才由 decode 来取。
- 第 8 步没有 RDMA 时会退回 TCP，能跑通但延迟很差；生产环境要给两组 worker 都配上 RDMA（[《RDMA 进容器》](/rdma-networking-in-containers.html)）。
- prefill worker 全部不可用时，请求默认直接失败，不会让 decode worker 把两段都做完；想要这种回退，要给 Frontend 加 `--decode-fallback`。

### 3. 一份完整的 `DynamoGraphDeployment`

用户声明的对象是 `DynamoGraphDeployment`（下称 DGD），`spec.components` 里一项是一组同样的 Pod。下面把 70B 模型部署成 1 个 prefill 加 1 个 decode，各占 4 张卡：

```yaml title="70B 模型 PD 分离的 DynamoGraphDeployment"
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: llama-70b
  namespace: serve
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 2
    podTemplate:
      spec:
        containers:
        - name: main                       # 主容器必须叫 main，operator 按这个名字合并默认值
          image: nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.8.0
          command: ["python3", "-m", "dynamo.frontend"]
          args: ["--router-mode", "kv"]    # 不写就是 round-robin
  - name: prefill
    type: prefill
    replicas: 1
    sharedMemorySize: 16Gi                 # 挂成 /dev/shm，TP 的多个进程要用
    scalingAdapter: {}                     # 生成 llama-70b-prefill，副本数交给 Planner 或 KEDA
    podTemplate:
      spec:
        terminationGracePeriodSeconds: 960 # 默认 60，长请求排不完，见第 6 节
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
          command: ["python3", "-m", "dynamo.vllm"]
          args:
          - --model=meta-llama/Llama-3.3-70B-Instruct
          - --tensor-parallel-size=4
          - --disaggregation-mode=prefill
          - --kv-transfer-config={"kv_connector":"NixlConnector","kv_role":"kv_producer"}
          - --enable-prefix-caching
          - --kv-events-config={"enable_kv_cache_events":true}   # 不发事件，路由器就不知道谁有缓存
          envFrom:
          - secretRef: { name: hf-token-secret }
          resources:
            limits: { nvidia.com/gpu: "4", rdma/ib: "1" }
            requests: { nvidia.com/gpu: "4", rdma/ib: "1" }
          securityContext:
            capabilities: { add: ["IPC_LOCK"] }                  # RDMA 注册内存要用
  - name: decode
    type: decode
    replicas: 1
    sharedMemorySize: 16Gi
    scalingAdapter: {}
    podTemplate:
      spec:
        terminationGracePeriodSeconds: 960
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
          command: ["python3", "-m", "dynamo.vllm"]
          args:
          - --model=meta-llama/Llama-3.3-70B-Instruct
          - --tensor-parallel-size=4
          - --disaggregation-mode=decode
          - --kv-transfer-config={"kv_connector":"NixlConnector","kv_role":"kv_consumer"}
          envFrom:
          - secretRef: { name: hf-token-secret }
          resources:
            limits: { nvidia.com/gpu: "4", rdma/ib: "1" }
            requests: { nvidia.com/gpu: "4", rdma/ib: "1" }
          securityContext:
            capabilities: { add: ["IPC_LOCK"] }
```

**说明**：

- **`--model` 之后都是 vLLM 自己的参数**，`dynamo.vllm` 原样转给引擎，只有 `--disaggregation-mode` 是 Dynamo 加的。
- **`rdma/ib` 这个资源名**由集群的 RDMA device plugin 决定，按自己集群的改。
- **一个副本跨多台机器**时，给这一项加 `multinode: { nodeCount: 2 }`。operator 会给 vLLM 补上 `--nnodes`、`--node-rank`、`--master-addr`，和第三章手写的那几个参数是同一套。

DGD 往下展开成什么，由集群里装了什么决定。operator 按下面的顺序选一次，写进 DGD 的注解，之后不再改：

| 条件 | 生成的对象 |
|---|---|
| 装了 Grove（`dynamo-platform` 这个 chart 自带），DGD 没有用注解关掉它 | 一个 `PodCliqueSet`，管住所有组的 Pod |
| 没走 Grove，注解要求用 LWS 的 `DisaggregatedSet`，且至少两组是多机的 | [第三章](#三leaderworkerset多-pod-一副本)的 `DisaggregatedSet` |
| 其余情况 | 每组一个 `DynamoComponentDeployment`：单机的展开成 Deployment，多机的展开成 LeaderWorkerSet |

Table: DGD 展开成哪种工作负载

**用了 Grove 也不等于有 gang。**Grove 只描述「哪些 Pod 要一起调度」，标准调度器不认这个描述；要真正做到同起同停，还得装 KAI Scheduler（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。

### 4. Dynamo 的路由器怎样算成本

`--router-mode kv` 下，路由器给每个 worker 算一个成本，选**最小**的。成本的单位是 KV 块：

$$
\text{cost} = \underbrace{\max(0,\ \text{排队块} + \text{新 prompt 块} - \text{命中块})}_{\text{还要算多少 prefill}} + \underbrace{\text{在途 decode 块} + \text{新请求的块}}_{\text{decode 会有多挤}}
$$

第一项管首 token 延迟（TTFT，time to first token），第二项管 token 间延迟（ITL，inter-token latency）。两项都用块计数，所以能直接相加。下面是三个 prefill、decode 都做的 worker，同一个 10 块的请求：

![Dynamo 路由器按块数算成本：三个 worker 的例子](/img/in-post/serving-platforms-dynamo-routing-cost.svg)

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

「命中块」从哪来，决定这个公式准不准：

| 配置 | 命中块怎么来 |
|---|---|
| `--router-mode kv`，worker 发 KV 事件 | 按事件维护的前缀索引，和引擎里的真实情况一致 |
| `--router-mode kv`，worker 不发事件 | 没有命中信息，只按负载选 |
| 再加 `--no-router-kv-events` | 路由器按「这段前缀我上次发给了谁」来猜 |

Table: 命中块的三种来源

第二行最容易踩到：Frontend 配对了，worker 漏了 `--kv-events-config`，服务不报错，只是缓存命中率上不去。

### 5. 先估配置，再按延迟目标扩缩：DGDR 与 Planner

第 3 节的 DGD 要自己定三件事：TP 取几、prefill 和 decode 各几个、何时加减副本。前两件可以交给 `DynamoGraphDeploymentRequest`（下称 DGDR），第三件交给 Planner。

DGDR 只写目标，不写配置：

```yaml title="只写目标的 DynamoGraphDeploymentRequest"
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: llama-70b-request
  namespace: serve
spec:
  model: meta-llama/Llama-3.3-70B-Instruct
  backend: vllm
  workload: { isl: 4000, osl: 500 }      # 平均输入、输出 token 数
  sla: { ttft: 1000, itl: 30 }           # 毫秒
  searchStrategy: rapid
  autoApply: false                       # 默认 true，算完直接部署
```

| `searchStrategy` | 怎样得出配置 | 时间 | 占 GPU |
|---|---|---|---|
| `rapid`（默认） | 用性能模型估算 | 约 30 秒 | 不占 |
| `thorough` | 在真实 GPU 上逐个配置压测，只支持 PD 分离 | 2–4 小时 | 占 |

Table: DGDR 的两种搜索方式

`rapid` 给出的是估算值，上线前仍要自己压测一次。`autoApply: false` 会让它停在 `Ready`，先看一眼生成的 DGD 再部署。

**Planner** 是 DGD 里 `type: planner` 的一个组件，可以手写，也可以在 DGDR 的 `features.planner` 里打开。它不直接改 Pod，而是改 `scalingAdapter: {}` 生成的 `DynamoGraphDeploymentScalingAdapter`。它有两种判断方式：

- **看负载**：`optimization_target` 取 `throughput`（默认）时，prefill 看排队，decode 看 KV 占用，超过内置阈值就加副本。
- **看延迟目标**：取 `sla` 并给出 `ttft_ms`、`itl_ms`。每 180 秒按预测的流量算一次「要几个副本才能守住目标」；另有一个每 5 秒反应一次的回路应付突发，默认关闭，官方建议两个都开。

用之前要知道三点：

1. **`max_gpu_budget` 默认是 8 张卡。**核心问题里每个副本占 4 张，两个就到顶了，不改就永远扩不到 6 个。
2. **延迟目标不是保证。**Planner 也绕不开冷启动：新副本仍要几分钟才就绪，第九章的提前量推演照样成立。
3. **可以不用 Planner。**`DynamoGraphDeploymentScalingAdapter` 有 `/scale` 子资源，[第八章](#八扩缩容)的 KEDA `ScaledObject` 把 `scaleTargetRef` 指过来就能用，定时触发也照样可用。两者只能选一个，否则会互相改副本数。

拿不准时先设 `advisory: true`：Planner 只记录它想怎么改，不真的动副本。

### 6. 缩容与故障：哪些默认值要改

缩容时，worker 收到 SIGTERM 后先把自己从发现里摘掉，再继续服务 5 秒，然后等在途请求写完，最多等 900 秒。这个顺序和[第三章第 6 节](#6-按组-drain缩容与升级时排空在途请求)一样，但外层的宽限期不够：

| 默认行为 | 后果 | 怎么改 |
|---|---|---|
| Pod 的 `terminationGracePeriodSeconds` 是 60 秒，小于 worker 自己的 900 秒上限 | 超过一分钟的流式请求被 SIGKILL 切断 | 调到大于 5 + 900 秒，或者把 `DYN_RUNTIME_GRACEFUL_SHUTDOWN_TIMEOUT_SECS` 调小 |
| 请求迁移关闭（`--migration-limit 0`） | worker 崩溃时，正在写的请求直接失败 | Frontend 设 `--migration-limit` 大于 0：换一个 worker，带着已生成的 token 接着写。`n > 1` 和结构化输出不支持 |
| 过载拒绝关闭 | 所有 worker 都满了仍继续收请求，排队越来越长 | 给 Frontend 设忙碌阈值，超过后返回 HTTP 529，由客户端或上游网关重试 |
| 多个 Frontend 各记各的在途负载 | 几个副本同时把请求发给同一个「最空」的 worker | 设 `DYN_ROUTER_REPLICA_SYNC=true` 互相同步，尽力而为 |

Table: Dynamo 上线前要检查的默认值

前缀索引没有最后一行的问题：每个 worker 都保留一份自己的索引，新起的 Frontend 先向每个 worker 要一份完整快照，再接着听事件，所以多个 Frontend 看到的缓存是一致的。

### 7. Dynamo、llm-d 与 KServe 怎么选

三者有重叠，差别在「管多大的范围」和「让谁来改」：

| 对比项 | KServe `LLMInferenceService` | llm-d | Dynamo |
|---|---|---|---|
| 用户写什么 | 一个 CRD | Router 的 Helm values + 模型服务器的 Kustomize | DGD，或只写目标的 DGDR |
| 请求入口 | Gateway API + EPP | Gateway API（或自带 Envoy）+ EPP | 自带 Frontend；也可以接 Gateway API |
| 选副本的规则怎么改 | 改内嵌的 EPP 配置 | 增删 filter、scorer 插件，调权重 | 调成本公式的系数，或换内置策略 |
| 引擎 | vLLM 为主 | vLLM、SGLang 的上游镜像 | vLLM、SGLang、TensorRT-LLM，用 Dynamo 的运行时镜像 |
| 初始配置怎么定 | 自己定 | 从 well-lit paths 里挑最接近的 | DGDR 估算或实测 |
| 扩缩容 | 内嵌 KEDA 触发器 | KEDA + EPP 指标 | Planner（可按延迟目标），或 HPA / KEDA |
| 传统模型（分类、检测等） | 支持，用 `InferenceService` | 不支持 | 不支持 |
| 主要代价 | API 仍是 alpha，生成物要会读 | 组件要自己拼装和维护 | 多一整套组件和运行时<br/>部分能力只在 NVIDIA 硬件上有 |

Table: KServe、llm-d 与 Dynamo 的对比

按最主要的需求选：

- **给很多团队一个自助入口，还要服务传统模型**：KServe。
- **已经有 Gateway API，想自己调路由插件，希望每个组件都能单独替换**：llm-d。
- **NVIDIA GPU 为主，要一套东西从入口管到扩缩容，或要按延迟目标自动定配置**：Dynamo。
- **两三个副本、单机能放下**：都不需要，Deployment 加 KEDA 就够。

Dynamo 目前属于第一梯队，但不是唯一的标准：NVIDIA 列出的用户有字节跳动、美团、Pinterest、Baseten 等，AWS、Azure、Google Cloud、阿里云的托管 K8s 都有集成（[Dynamo 1.0 发布稿](https://nvidianews.nvidia.com/news/dynamo-1-0)）。这是厂商自己公布的名单，没有第三方的份额统计；「快几倍」一类的数字同样来自厂商，要用自己的流量测过再信。

**不要把两套路由叠在一起。**Dynamo 接到 Gateway API 后面时，选 worker 只能由一处来做，另一处要改成直接转发，做法见[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html#7-另一种-eppdynamo-的路由器)。Dynamo 在更大的 AI Serving 版图里处在什么位置，见[《从推理引擎到 AI Serving OS》](/from-inference-engine-to-ai-serving-os.html)。

## 八、扩缩容

### 1. 为什么 CPU 利用率没有意义

vLLM 进程的 CPU 做三件事：HTTP 与 tokenizer、调度器每步的簿记、向 GPU 提交 kernel 并等待。GPU 满载时 CPU 可能只有百分之十几；GPU 空转时 CPU 也差不多——CPU 与负载几乎解耦。内存同理：KV cache 在显存里，host 内存基本不随并发变化。`nvidia.com/gpu` 是整数资源，K8s 没有"GPU 利用率"这个指标；DCGM 的 `DCGM_FI_DEV_GPU_UTIL_RATIO`（0–1）只表示"有 kernel 在跑"，一个请求就能让它到 1。这是 dcgm-exporter 4.9.0 起（GPU Operator v26.7.3 起自带）的名字，更早的版本名字和单位不同。

真正的负载在引擎内部，vLLM 在 `vllm/v1/metrics/loggers.py` 里注册（标签是 `model_name` 与 `engine`）：

- **vllm:num_requests_running**：正在被批处理执行的请求数（gauge）
- **vllm:num_requests_waiting**：等待调度的请求数（gauge）——排队即饱和
- **vllm:num_requests_waiting_by_reason**：按原因分的等待数（capacity 等）
- **vllm:kv_cache_usage_perc**：KV cache 占用比例，1 = 100%
- **vllm:time_to_first_token_seconds**：TTFT 直方图
- **vllm:inter_token_latency_seconds**：token 间延迟直方图
- **vllm:request_time_per_output_token_seconds**：每请求的 TPOT 直方图
- **vllm:e2e_request_latency_seconds**：端到端延迟直方图
- **vllm:request_queue_time_seconds**：请求在队列里的时间直方图
- **vllm:prefix_cache_queries / vllm:prefix_cache_hits**：前缀缓存命中计数
- **vllm:num_preemptions**：因 KV 不足被抢占的请求数

选哪个作为扩缩容信号，要看它是**领先**还是**滞后**：`num_requests_waiting` 只在副本已经满了之后才非零，是滞后指标——适合做"必须扩"的兜底；`num_requests_running` 与 `kv_cache_usage_perc` 随负载线性上升，可以在饱和之前触发，是领先指标；TTFT 直方图是用户体验本身，但它是结果而不是原因，并且直方图分位数在低流量时噪声很大。llm-d 的 EPP 在 Router 侧也导出汇总指标，请求都从它这里过，一条序列就是整个池的数，不用逐个 Pod 加总（`docs/architecture/autoscaling/keda-epp.md`）：

- **llm_d_epp_inflight_requests**：池里的在途请求数，llm-d 默认推荐的扩缩容信号，意义和 `num_requests_running` + `num_requests_waiting` 相当，不需要额外打开什么
- **llm_d_epp_flow_control_queue_size**：Flow Control 队列里等待后端容量的请求数，配 `llm_d_epp_request_running` 一起用；只有开了 Flow Control、且池已饱和时才有请求，和 `num_requests_waiting` 一样偏滞后
- **llm_d_epp_flow_control_pool_saturation**：池的饱和度，0–1 以上，实验性，也要开 Flow Control

> [!NOTE] Java 经验参照：扩容看 CPU 利用率
>
> 后端服务的扩缩容信号几乎总是 CPU：它是瓶颈，而且在进程外就能量到，不需要应用配合。推理副本两条都不成立。CPU 基本是空的——活都在 GPU 上；GPU 的"利用率"也不行——decode 阶段 kernel 连续发射，`DCGM_FI_DEV_GPU_UTIL_RATIO` 贴着 1，但离饱和还很远。真正能说明"该扩了"的数只在引擎进程内部：等待队列长度、KV 使用率、抢占次数。
>
> 换成 Java 的说法：相当于不看机器 CPU，改去读 `ThreadPoolExecutor.getQueue().size()` 然后据此加机器。区别在于这个数要先从引擎的 `/metrics` 出来、进 Prometheus，再等 HPA 下一次同步时经 KEDA 查到——这条链路总共约 1 分钟，正是本章第 6 节里"提前量"要算进去的那一截。

### 2. HPA 自定义指标 vs KEDA

HPA 要用引擎指标，需要一个实现了 `custom.metrics.k8s.io` 或 `external.metrics.k8s.io` 的 API 服务（通常是 prometheus-adapter），在它的配置里把 PromQL 映射成指标名，再在 HPA 的 `metrics[].type: Pods` 或 `External` 里引用。链路是 Prometheus → adapter → HPA，配置分散在三处，adapter 的规则语法与 PromQL 之间还有一层翻译。HPA 本身有两个硬约束：`minReplicas` 通常 ≥ 1（`HPAScaleToZero` 从 v1.37 起是 beta、默认开启，允许写 0，但必须带 Object / External 指标），且默认的同步周期 15 秒、scaleDown 稳定窗口 5 分钟等参数在 `behavior` 里调。

KEDA 把这一层收敛成一个 CRD。`keda apis/keda/v1alpha1/scaledobject_types.go` 的 `ScaledObjectSpec`：

- `scaleTargetRef`：`name`、`apiVersion`、`kind`——任何带 `/scale` 子资源的对象（Deployment、LWS、DisaggregatedSetRoleScaler…）
- `pollingInterval`：KEDA 自己轮询触发器的间隔（秒，默认 30）。只在 KEDA 要亲自改副本数时有用：`minReplicaCount` 为 0、设了 `idleReplicaCount`，或某个触发器开了 `useCachedMetrics`。其余情况由 HPA 每次同步时经 KEDA 现查，这个字段不起作用
- `cooldownPeriod`：最后一个触发器变为不活跃后、缩到 0（或 `idleReplicaCount`）前等待的秒数；只管缩零，普通缩容由生成的 HPA 的 behavior 管
- `initialCooldownPeriod`：对象刚创建后的等待
- `idleReplicaCount`：所有触发器都不活跃时的副本数（缩零就是 0）；必须 < `minReplicaCount`
- `minReplicaCount` / `maxReplicaCount`
- `triggers[]`：`type`（prometheus、cron、…）、`name`、`metricType`（Value / AverageValue；external 指标不支持 Utilization）、`metadata`（各 scaler 自己的键）、`authenticationRef`、`useCachedMetrics`
- `advanced.horizontalPodAutoscalerConfig.behavior`：原样拷进生成的 HPA（scaleUp / scaleDown 的 `stabilizationWindowSeconds` 与 `policies`）
- `advanced.horizontalPodAutoscalerConfig.name`：生成的 HPA 名
- `advanced.restoreToOriginalReplicaCount`：删 ScaledObject 时是否恢复原副本数
- `advanced.scalingModifiers`：`formula` / `target` / `activationTarget` / `metricType`——多个触发器的组合公式
- `fallback`：连续取指标失败超过 `failureThreshold` 次后的副本数 `replicas` 与 `behavior`（static / currentReplicas / currentReplicasIfHigher / …）

KEDA 的工作方式是**生成并拥有一个 HPA**：它自己实现 `external.metrics.k8s.io`，把每个 trigger 变成 HPA 的一个 External 指标，HPA 的比例计算（desired = ceil(current × metric / target)）与 behavior 仍是 K8s 的；KEDA 额外做的是 0 ↔ 1 的激活（`activationThreshold`）、多触发器、cron 与 fallback。

两条链路粗看都是"Prometheus → 某个 metrics API → HPA → `/scale`"，差别在谁拥有 HPA、PromQL 写在哪、以及 0 ↔ 1 这一步由谁做。图中括号里是信号延迟的两段来源：抓取最多 30 秒、同步 15 秒，加上控制器建 Pod 的几秒，第九章取整为 `T_signal ≈ 1 分钟`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：HPA + prometheus-adapter 与 KEDA 两条扩缩容链路：差别在谁拥有 HPA、PromQL 写在哪、0 ↔ 1 由谁做
flowchart TB
    VLLM["<b>vLLM Pod /metrics</b><br/>• vllm:num_requests_running 等"]
    PROM["<b>Prometheus</b><br/>• 抓取间隔 15–30 s"]
    VLLM --> PROM
    subgraph hpaPath["路径 A：HPA + prometheus-adapter"]
        AD["<b>prometheus-adapter</b><br/>• 规则文件：PromQL → 指标名<br/>• 实现 custom.metrics.k8s.io"]
        HPA1["<b>HPA（用户手写）</b><br/>• type: Pods 或 External<br/>• ceil(cur × metric / target)<br/>• minReplicas ≥ 1"]
        AD --> HPA1
    end
    subgraph kedaPath["路径 B：KEDA ScaledObject"]
        SO["<b>ScaledObject（用户手写）</b><br/>• triggers：prometheus、cron<br/>• fallback<br/>• idleReplicaCount"]
        KM["<b>KEDA</b><br/>• 实现 external.metrics.k8s.io<br/>• HPA 来问时现查 Prometheus"]
        HPA2["<b>HPA（KEDA 生成并拥有）</b><br/>• 每个 trigger 一个 External 指标<br/>• 多个指标取最大值<br/>• behavior 原样拷入"]
        SO --> KM
        SO -- "生成" --> HPA2
        KM --> HPA2
        KM -- "0 ↔ 1：KEDA 直接改" --> SCALE
    end
    PROM --> AD
    PROM --> KM
    HPA1 -- "同步周期 15 s" --> SCALE
    HPA2 -- "同步周期 15 s" --> SCALE
    SCALE["<b>/scale 子资源</b><br/>• Deployment<br/>• LWS<br/>• DisaggregatedSetRoleScaler"]
    SCALE --> VLLM
    classDef src fill:#f1f5f9,stroke:#64748b;
    classDef a fill:#fef3c7,stroke:#b45309;
    classDef b fill:#dbeafe,stroke:#1d4ed8;
    class VLLM,PROM,SCALE src;
    class AD,HPA1 a;
    class SO,KM,HPA2 b;
```

`SCALE → VLLM` 这条回边是闭环里最慢的一段：改了 `replicas` 之后新副本要 8 分钟才开始上报指标，这期间流量还在涨、`ceil(total / target)` 只会算出更大的 desired。这个控制回路的死区（dead time）约 9 分钟，远大于 HPA 的 15 秒同步周期，所以扩容侧不应再加稳定窗口或分步试探（本章第 3 节的 `scaleUp.stabilizationWindowSeconds: 0`、`Pods: 4` 一步到位），而缩容侧要用 15 分钟窗口把"回落是不是暂时的"这个判断拖到有把握为止。Prometheus scaler 的 metadata 键在 `pkg/scalers/prometheus_scaler.go` 的 `prometheusMetadata`：`serverAddress`、`query`（必须聚合成一个数）、`threshold`、`activationThreshold`（可选，超过它才算"活跃"，用于缩零判断）、`namespace`、`queryParameters`、`customHeaders`、`ignoreNullValues`（默认 true）、`unsafeSsl`、`timeout`。cron scaler（`cron_scaler.go`）的键是 `start`、`end`、`timezone`、`desiredReplicas`。多个触发器同时存在时，HPA 取各指标算出的期望副本数的最大值。

KServe 与 llm-d 都选择了 KEDA 作为 LLM 扩缩容的执行器：KServe 有 `InferenceService` 的 `autoscalerClass: keda` 与 `LLMInferenceService` 的 `scaling.keda`；llm-d 的自动扩缩容配方（`guides/workload-autoscaling/keda-epp/`）给的就是一个 `ScaledObject`，读 EPP 的指标，prometheus-adapter 那条路线已被它弃用。

### 3. 完整的 ScaledObject

目标是第三章那样一个 LWS（这里换成核心问题的 70B TP=4 单节点服务，`size: 1`，名字 `vllm-70b`，命名空间 `serve`；Pod 模板带 `app: vllm-llama-70b`、`variant: bf16` 两个标签，[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)的 `InferencePool` 用它们选 Pod）。三个触发器：领先指标 `num_requests_running`、滞后兜底 `num_requests_waiting`、以及一个按预测高峰的 cron。阈值的推导在第九章。

```yaml title="serve/keda-scaledobject.yaml：三个触发器"
# mini-platform/serve/keda-scaledobject.yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-70b
  namespace: serve
spec:
  scaleTargetRef:
    apiVersion: leaderworkerset.x-k8s.io/v1
    kind: LeaderWorkerSet
    name: vllm-70b                       # 也可以是 apps/v1 Deployment，或 disaggregatedset.x-k8s.io/v1 DisaggregatedSetRoleScaler
  minReplicaCount: 2                     # ≥ 1 又没有 idleReplicaCount：不用写 pollingInterval / cooldownPeriod，写了也不起作用
  maxReplicaCount: 8                     # 比预测的高峰多留 2 个；写成 6，流量超出预测时就扩不动了
  fallback:
    failureThreshold: 4                  # 连续失败超过 4 次 → 保持当前副本数（不要因为监控挂了而缩容）
    replicas: 2
    behavior: currentReplicasIfHigher
  advanced:
    restoreToOriginalReplicaCount: false
    horizontalPodAutoscalerConfig:
      name: vllm-70b
      behavior:
        scaleUp:
          stabilizationWindowSeconds: 0  # 扩容不等
          selectPolicy: Max
          policies:
          - type: Pods
            value: 4                     # 一步最多加 4 个副本：2 → 6 一次到位
            periodSeconds: 60
        scaleDown:
          stabilizationWindowSeconds: 900  # 15 分钟内的指标最高值决定缩容，避免高峰中的短暂低谷触发缩容
          policies:
          - type: Pods
            value: 1                     # 每 5 分钟最多缩 1 个：缩掉再扩回来要 8 分钟
            periodSeconds: 300
  triggers:
  - type: prometheus
    name: running
    metricType: AverageValue             # 总数 / 副本数 与 threshold 比
    metadata:
      serverAddress: http://prometheus-k8s.monitoring.svc:9090
      query: sum(vllm:num_requests_running{namespace="serve", model_name="llama-70b"})
      threshold: "56"                    # 每副本 56 个在途请求 ≈ 饱和点 64 的 88%；没有 cron 触发器时取 41，推导见第九章
      activationThreshold: "1"
  - type: prometheus
    name: waiting
    metricType: AverageValue
    metadata:
      serverAddress: http://prometheus-k8s.monitoring.svc:9090
      query: sum(vllm:num_requests_waiting{namespace="serve", model_name="llama-70b"})
      threshold: "4"                     # 任一副本出现持续排队即扩：滞后兜底
  - type: cron
    name: evening-peak
    metadata:
      timezone: Asia/Shanghai
      start: "48 19 * * *"               # 高峰 20:00 开始爬升，提前 12 分钟把地板抬到 6
      end: "30 23 * * *"
      desiredReplicas: "6"
```

几处与 LLM 相关的选择：

- `metricType: AverageValue` 让阈值是"每副本"的数字，副本数变化时语义不变；
- `scaleUp.policies` 用 `Pods: 4`：K8s 默认的扩容限速是每 15 秒加 4 个或翻倍、取大者，2 → 6 本身不会被截断；显式写出来是把"每分钟最多加 4 个副本"固定下来，副本多了以后默认的翻倍一次就会加 6 个、8 个；
- `scaleDown` 的 15 分钟稳定窗口加每 5 分钟缩 1 个，是因为**缩错的代价是 8 分钟**——一个副本缩掉后再需要它，用户要等 8 分钟；
- `fallback` 用 `currentReplicasIfHigher`，监控故障时宁多勿少；
- `scaleUp` 的稳定窗口取 0，而 llm-d 的示例扩容窗口也取 300 秒。它防的是启动期间请求积压、在途总数虚高，多扩出几个副本；本例的阈值留了余量，爬升期不排队，等 5 分钟反而会错过提前量；
- **扩出来的副本不一定接得到流量**。路由按前缀缓存亲和选副本时，新副本缓存是空的，请求可能继续挤在老副本上。llm-d 文档里的一次实测（Qwen3-30B-A3B，512 个并发共享 8 个前缀，2 扩到 8 个副本），默认路由配置下新副本就绪后一个请求也没分到，换成按预测延迟路由后分到约 74%。扩容后要看每个副本各自的 `num_requests_running`，不能只看副本数。

副本由 KServe 的 `LLMInferenceService` 生成时，不要再手写 `ScaledObject`，把上面的 `fallback`、`advanced` 和三个触发器写进 `scaling.keda`，并去掉 `replicas`。下面的服务不做 PD 分离，所以阈值 56 可以照用：

```yaml title="LLMInferenceService 里的 scaling.keda"
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata:
  name: llama-70b
  namespace: serve
spec:
  # model、router、template 同第四章第 4 节，去掉 prefill
  scaling:
    minReplicas: 2
    maxReplicas: 8
    keda:
      fallback: { failureThreshold: 4, replicas: 2, behavior: currentReplicasIfHigher }
      advanced:
        horizontalPodAutoscalerConfig:
          behavior:
            scaleUp:
              stabilizationWindowSeconds: 0
              policies:
              - { type: Pods, value: 4, periodSeconds: 60 }
            scaleDown:
              stabilizationWindowSeconds: 900
              policies:
              - { type: Pods, value: 1, periodSeconds: 300 }
      triggers:                          # 和 ScaledObject 的 triggers 同一个类型，原样写进去
      - type: prometheus
        name: running
        metricType: AverageValue
        metadata:
          serverAddress: http://prometheus-k8s.monitoring.svc:9090
          query: >-
            sum(vllm:num_requests_running{namespace="serve", pod=~"llama-70b-kserve-.*"})
          threshold: "56"
      - type: prometheus
        name: waiting
        metricType: AverageValue
        metadata:
          serverAddress: http://prometheus-k8s.monitoring.svc:9090
          query: >-
            sum(vllm:num_requests_waiting{namespace="serve", pod=~"llama-70b-kserve-.*"})
          threshold: "4"
      - type: cron
        name: evening-peak
        metadata:
          timezone: Asia/Shanghai
          start: "48 19 * * *"
          end: "30 23 * * *"
          desiredReplicas: "6"
```

控制器据此生成名为 `llama-70b-kserve-keda` 的 `ScaledObject`，目标是 Deployment `llama-70b-kserve`（有 `worker` 时是 LWS）。做 PD 分离时，这里的 `scaling` 只管 decode，prefill 另写 `prefill.scaling`，生成 `llama-70b-kserve-prefill-keda`。那时要改两处：prefill 也上报 `num_requests_running`，查询要加 `pod!~"llama-70b-kserve-prefill-.*"` 把两边分开；56 来自不分离的副本，decode 副本要重新压测饱和点。

### 4. 缩零与冷启动

缩到零省的是空闲时段的全部 GPU；代价是第一个请求要等一个完整的冷启动——对 70B 就是 8 分钟，没有用户会等。所以缩零只适合三类服务：内部工具与实验模型（可以等）、小模型（冷启动 30 秒以内）、以及有预热机制的平台。KEDA 的缩零由 `idleReplicaCount: 0` / `minReplicaCount: 0` 加 `activationThreshold` 实现，指标从 0 变为非 0 时 KEDA 直接把副本改成 `minReplicaCount`，再交给 HPA；这一步靠 KEDA 自己轮询，`pollingInterval` 在这里才起作用。`LLMInferenceService` 对应的写法是 `scaling.keda.idleReplicaCount: 0`。副本为 0 时请求要有地方等：llm-d 靠 EPP 的 Flow Control 把请求排在内存里，EPP 重启就丢。Knative 模式的 KServe 用 KPA 缩零并由 activator 缓冲请求，同样躲不开权重加载。

缩短冷启动的三条路：

1. 把"拉权重"从路径上拿掉（PVC 直挂、`LocalModelCache` 预热、`oci://` 走节点镜像缓存）；
2. 把"加载到显存 + 预热"拿掉（llm-d 的 Fast Model Actuation 路径用 vLLM 的 sleep/wake 让模型张量退到主机内存、GPU 由"占位 Pod"预留，再次需要时秒级唤醒——`guides/fast-model-actuation/README.md` 称之为 hot start；只做过 Python 模块加载、重建 vLLM 实例的是 warm start）；
3. 或者根本不缩零而是缩到一个能扛基线的最小副本数。

### 5. PD 分离下的独立扩缩

prefill 与 decode 的饱和信号不同：prefill 是算力受限，主指标用输入 token 到达率，除以单副本的 prefill 吞吐就是需要的副本数；prefill 副本自己的 `vllm:num_requests_waiting` 只做兜底，理由和不分离时一样，它非零时已经在排队了（EPP 侧的 `llm_d_epp_inflight_requests`、`llm_d_epp_flow_control_queue_size` 是池级的，不分角色，只能做整体需求信号）；decode 是并发与 KV 受限，指标是 `vllm:num_requests_running` 或 `vllm:kv_cache_usage_perc`。对象层需要两个独立的 `/scale` 目标：两个 Deployment / LWS 各挂一个 ScaledObject；`DisaggregatedSet` 用 `scaling.mode: External` 为每个角色生成 `DisaggregatedSetRoleScaler`；`LLMInferenceService` 的 `prefill.scaling` 与顶层 `scaling` 各自生成一个 `ScaledObject`。

一个约束：xPyD 的比例不是任意的。prefill 副本产生的 KV 要能被 decode 副本吸收，NixlConnector 还要求 decode 的 TP 不小于 prefill 的 TP，反过来多数模型不支持（llm-d `docs/operations/disaggregation/vllm.md`）。实践中通常固定比例、按同一比例扩缩，或者只让一侧弹性、另一侧按容量上限配死。

### 6. 扩容时间的分解

一个 70B TP=4 副本从 HPA 改 `replicas` 到 readinessProbe 通过，时间花在五段（量级估算，非实测，依赖具体存储与网络）：

| 阶段 | 做什么 | 决定因素 | 典型量级 | 怎么缩短 |
|---|---|---|---|---|
| 调度 | 找到一台有 4 张空闲卡的节点并绑定 | 是否有空闲节点；否则要等 cluster autoscaler 加节点 | 有空闲节点：秒级；云上加节点：3–10 分钟 | 预留缓冲节点<br/>节点池 warm pool<br/>[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的队列优先级 |
| 拉镜像 | vLLM 镜像 10 GB 量级 | 节点是否已缓存；镜像仓库带宽 | 已缓存：0；未缓存 100–200 MB/s：1–2 分钟 | 节点预拉（DaemonSet）、镜像瘦身（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）、P2P 分发 |
| 拉权重 | 140 GB 到本地盘或直接读 | 存储路径：对象存储 / 并行文件系统 / 节点 NVMe 缓存 / 镜像 | 对象存储 1 GB/s：2–3 分钟<br/>并行文件系统 5 GB/s：30 秒<br/>本地缓存：≈0 | `pvc://` 直挂、`LocalModelCache`、`oci://`、[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的分发方案 |
| 加载到显存 | safetensors 读取、反序列化、<span class="inline-tip" data-tip="host to device，主机内存拷到显存">H2D</span> 拷贝 | 磁盘/文件系统读带宽、PCIe、CPU 解码 | 1–3 分钟 | 直接从并行文件系统 mmap；更快的 load format |
| 预热 | CUDA graph 捕获、`torch.compile`、profile run 决定 KV block 数 | 模型、`--max-num-seqs`、编译缓存 | 1–3 分钟 | 持久化 compile cache（llm-d 的 recipe 挂 `/.cache` 卷）；`--enforce-eager` 换吞吐 |

Table: 一个 70B TP=4 副本扩容时间的分解

![一个 70B TP=4 副本从扩容决策到就绪的时间构成](/img/in-post/serving-platforms-scaleup-time-breakdown.svg)

**说明**：

- 每段取上表区间的中值。第一条是镜像未缓存、权重从对象存储拉：1.5 + 2.5 + 2 + 2 = 8 分钟就绪，加上 1 分钟信号链路，从决策算起 9 分钟，就是第九章用的 T\_ready 与 T\_signal。
- 第二、三条把平台能缩短的两段压掉：镜像预拉、权重放并行文件系统或节点本地缓存，就绪时间降到 4.5 和 4 分钟。
- 剩下的加载到显存和预热共 4 分钟，换存储、预拉镜像都缩短不了，要靠引擎一侧的办法：换更快的加载格式、持久化编译缓存，或者用第 4 节的 sleep/wake 跳过这两段。

五段加起来正是题设的 8 分钟量级。前三段是平台能优化的（调度、镜像和权重分发，机制在[《集群与资源》](/gpu-cluster-and-resources.html)里），后两段是引擎的。**扩缩容策略的所有"提前多久"都是这个总时间加上信号链路的延迟**：Prometheus 抓取间隔（15–30 秒）+ HPA 同步周期（15 秒，同步时经 KEDA 现查 Prometheus）+ 控制器建 Pod 的几秒，取整约 1 分钟。

## 九、核心问题的数值推演

### 1. 假设

把总纲的问题变成可以算的形式，需要补几条假设（全部是假设，替换成自己的压测数字即可）：

| 假设 | 取值与推导 |
|---|---|
| 副本 | 70B BF16，TP=4，4 × 80 GB。权重 140 GB → 每卡 35 GB；`--gpu-memory-utilization 0.9` → 每卡 72 GB 可用，KV 约 37 GB/卡、148 GB/副本。<br/>Llama-3-70B 每 token KV 320 KB（80 层 × 2 × 8 KV head × 128 × 2 B）→ 约 46 万 token 的 KV；平均上下文 4k → 显存上能放约 110 个并发 |
| 饱和点 C | 压测得到：并发到 64 时 TPOT p95 触到 SLO（假设，显存够但算力不够）；再往上 waiting 开始增长<br/>→ 一个副本的"容量"是 64 个在途请求 |
| 高峰 | 20:00 起 40 分钟内并发从 100 线性爬到 350，持续到 23:30，之后 30 分钟内回落<br/>→ 峰值需要 ceil(350 / 64) = 6 个副本；爬升速率 r = (350 − 100) / 40 ≈ 6.25 并发/分钟 |
| 就绪时间 T\_ready | 8 分钟（题设） |
| 信号延迟 T\_signal | 抓取 30 s + HPA 同步 15 s + 建 Pod 几秒，取整 1 分钟 |

Table: 扩缩容算例的假设

### 2. 反应式：从提前量倒推阈值

扩容决策在 t 时刻做出，新副本在 t + T_signal + T_ready = t + 9 分钟就绪。这 9 分钟里并发增加 Δ = r × 9 ≈ 56。要在新副本就绪前不出现排队，触发时刻现有副本必须还有 56 个并发的余量。HPA 什么时候触发，由阈值 τ 和默认 10% 的容忍度一起决定：每副本在途请求超过 1.1τ，也就是 D > 1.1·N·τ 时才动。两件事合起来：

$$
N \cdot C - 1.1\,N\tau \ge r \,(T_{\text{signal}} + T_{\text{ready}})
$$

式子里的 N 是第一次触发时的副本数，也就是平时的副本数；而平时的副本数又由阈值决定：N = ceil(100 / τ)。两者要同时成立：

- **N = 2 不可能**：两个副本要在 D ≤ 72 时就触发，可平时的 D 就是 100。平时只留 2 个副本的纯反应式，爬升期一定排队。
- **N = 3**：3 × 64 − 3.3τ ≥ 56 → τ ≤ 41；而 ceil(100 / 41) = 3，自洽。之后每多一个副本余量只会更大（N = 4 时在 D ≈ 180 触发，余量 76）。

所以 **`vllm:num_requests_running` 的 AverageValue 阈值取 41**，约为饱和点的 64%，纯反应式的基线是 3 个副本而不是 2 个。按这个阈值逐分钟推演（第 4 节的时间轴图），3 → 8 的五次扩容分别在 20:06、20:13、20:20、20:27、20:35 做出决策，爬升期没有一分钟排队；阈值取 42 起开始出现排队。用 `kv_cache_usage_perc` 表达是同一个数除以显存能放的并发：41 / 110 ≈ 0.37——注意这个换算依赖平均上下文长度，长上下文流量下 KV 会先于算力饱和，两个指标应该都挂上取大者。

`num_requests_waiting` 不能做主指标：它非零的时刻就是现有副本已经满了的时刻，此后 9 分钟里每分钟多 6 个请求进队列，TTFT 直线上升。它的正确位置是兜底：阈值 4 意味着"任一副本持续有几个请求在排队"，触发后 HPA 会按比例再加副本。

### 3. 代价：领先阈值等于峰值过配

阈值 41 有个直接后果。峰值 D = 350 时 HPA 停在 **8** 个副本（350 / (8 × 41) ≈ 1.07，落在容忍度内）、32 张卡，而不是 6 个副本、24 张卡。这不是参数没调好，而是反应式扩缩容的结构性代价：**为 9 分钟的就绪时间预留的 36% headroom，在稳态高峰时也被保留下来**。两个可选的缓解都不完美——把阈值抬到 58（90%），平时回到 2 个副本、高峰 6 个，但爬升期 20:04–20:44 之间累计约 35 分钟在排队；用 `scaleUp.policies` 限制每步最多加几个副本只能约束速度、不能改变 HPA 算出的目标值。

下面的卡时账全部用同一个口径：**多占的卡时 = (占卡副本数 − ceil(D / 64)) × 4 张卡，对时间积分**。Pod 从创建起就占着卡，所以 8 分钟的启动期也算在内。表里的数是按第 1 节的假设逐分钟推演的结果，不是实测：

| 策略 | 卡时账 |
|---|---|
| 反应式，阈值 41 | 平时 3 副本而不是 2 → 约 77 卡时/天<br/>高峰 8 副本而不是 6 → 约 23 卡时/天<br/>爬升与回落段 → 约 12 卡时/天<br/>合计约 112 卡时/天 |
| 反应式，阈值 58 | 平时 2 副本、高峰 6 副本，几乎不多占（约 2 卡时/天）；但爬升期累计约 35 分钟在排队，TTFT 劣化 |
| 常驻 6 副本 | 高峰之外多 4 个副本（16 张卡 × 约 20.5 h），合计约 329 卡时/天——总纲说的"浪费 16 张卡" |

Table: 三种扩缩容策略的卡时账（每天一个 3.5 小时的高峰）

### 4. 组合方案：预测触发 + 指标兜底 + 缩容慢

每天固定时间的高峰是**可预测**的，可预测的负载不应该用反应式指标去追。第八章第 3 节 YAML 里的组合：

- **cron 触发器**在 19:48 把期望副本抬到 6：20:00 开始爬升、20:40 到峰值。新 Pod 19:49 创建、19:57 就绪，比第一个额外副本被需要的时刻（D 超过 128，约 20:04）早 7 分钟。代价是从 19:49 起 6 个副本就占着卡，而需要的副本数要到 20:35 才涨到 6：这段多占约 8 卡时/天。cron 的 `end: 23:30` 之后地板回到 `minReplicaCount: 2`，但实际缩容由 HPA 的 `scaleDown` behavior 控制。
- **`num_requests_running` 触发器**仍然保留，负责 cron 没覆盖的意外流量，但阈值不能沿用 41：它在正常高峰里算出的 desired 是 ceil(350 / 41) = 9——**这会覆盖 cron 的 6**（HPA 取最大值）。所以在有 cron 的方案里，反应式阈值抬到接近饱和：取 **56**（88%），此时它在预期高峰内不动（350 / (6 × 56) ≈ 1.04，落在容忍度内，保持 6 个副本），只在 D 超过 1.1 × 6 × 56 ≈ 370、即比预测高出约 6% 时介入，往上最多扩到 `maxReplicaCount: 8`。
- **预测失败时**（那天 cron 没覆盖，只有 2 个副本，running 56、waiting 4、`maxReplicaCount: 8`）：running 在 D ≈ 123 时触发；新副本 9 分钟后才就绪，这期间排队一直在涨，waiting 触发器在 20:10 左右就把副本抬到上限 8。第一批新副本就绪后 waiting 归零，多扩的 2 个过了稳定窗口再缩掉，高峰期停在 6 个。整个爬升期累计约 9 分钟在排队。作为"预测失败时的代价"可以接受，但它说明 running 阈值贴近饱和时只能当兜底，不能单独承担爬升。
- **缩容慢**：`scaleDown.stabilizationWindowSeconds: 900` 加每 5 分钟缩 1 个。稳定窗口取过去 15 分钟里最大的期望副本数，所以每一档都比负载晚 15 分钟：23:30 之后负载用 30 分钟回落，6 → 2 约在 00:14 走完，比紧跟负载缩容多留约 1.2 副本·时，即约 5 卡时/天，换来的是回落期一次二次高峰不需要再等 8 分钟。

![三种扩缩方案在同一时间轴上的对照](/img/in-post/serving-platforms-scaling-timeline.svg)

**说明**：

- 时间轴只画爬升（19:40–20:50）和回落（23:25–00:20）两段，中间 350 并发的平台期省略。最上面一条是第 1 节假设的并发 D。
- 每行的虚线是按饱和点算的需要副本数 ceil(D / 64)，实线是**占卡**副本数（Pod 创建起算），点线是**就绪**副本数。实线与虚线之间的色块就是多占的副本，面积乘 4 张卡就是那一行的卡时；点线始终不低于虚线，就是不排队。
- 反应式一行：▲ 是 20:06 的第一次扩容决策，之后每 7 分钟左右加一个，到 8 个停住；回落段按 HPA 默认的 5 分钟缩容稳定窗口画。
- 组合方案一行：19:48 的 ▲ 是 cron 触发，19:57 就绪；23:53 的 ▼ 是第一档缩容，之后 00:00、00:07、00:14 各缩一个。

组合方案的两项合计每天约 13 卡时的额外开销（抬高的 running 阈值在预期高峰内不增加副本），对比纯反应式的 112 卡时与常驻的 329 卡时。剩下的不确定性在预测本身：高峰提前、周末形态不同、营销活动——这些要靠日常的容量规划，用最近的流量曲线去修正 cron 的时间与 `desiredReplicas`。

### 5. 结论

| 项 | 结论 |
|---|---|
| 指标 | 主：cron（可预测的日高峰）<br/>辅：`vllm:num_requests_running` AverageValue（领先，意外流量）<br/>兜底：`vllm:num_requests_waiting` AverageValue（滞后，任何排队都扩）<br/>长上下文流量再挂 `vllm:kv_cache_usage_perc` |
| 阈值 | 无 cron 的纯反应式：τ ≤ (N·C − r·(T\_signal + T\_ready)) / (1.1·N)，N 是平时的副本数，且要满足 N = ceil(D\_平时 / τ)；本例 N = 3、τ = 41/副本，代价是平时 3 副本、峰值 8 副本<br/>有 cron：running 抬到 ~0.9 C（本例 56），waiting 取 4 |
| 提前多久 | cron 提前 T\_signal + T\_ready + 余量 ≈ 12 分钟；反应式的"提前"就是阈值与饱和点之间的差 ÷ 爬升速率 |
| 不浪费 | 缩容 15 分钟稳定窗口 + 每 5 分钟 1 个；idle 时段 minReplicaCount 2 而不是 0（8 分钟冷启动不能对用户暴露） |

Table: 扩缩容结论：指标、阈值、提前多久

这个推演里最不该被跳过的一步是**测出 C 与 r**：C 来自对单副本的压测（怎样压测、怎样找拐点见[《如何衡量一个 LLM Serving 系统？》](/how-to-measure-llm-serving.html)），r 来自历史流量曲线。没有这两个数，任何阈值都是猜的。

## 十、代价与边界

### 1. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎需求 | K8s 的空缺 | 平台机制 | 代价 |
|---|---|---|---|
| 多 Pod 作为一个副本，同起同停、稳定名字 | Deployment / StatefulSet 单位是 Pod | `LeaderWorkerSet`：group、`size`、`RecreateGroupOnPodRestart`、headless DNS、`LWS_LEADER_ADDRESS` | 一个 Pod 挂整组重建（几分钟）<br/>group 级 gang 要配合[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的调度器，或打开 Alpha 的 `spec.scheduling`<br/>leader 单点承载 API |
| prefill / decode 两组副本、独立生命周期 | 无角色概念 | `DisaggregatedSet` roles + slices + `DisaggregatedSetRoleScaler`；`LLMInferenceService.prefill` | xPyD 比例受 KV 传输约束<br/>两组各自的 8 分钟就绪<br/>需要 RDMA（[《RDMA 进容器》](/rdma-networking-in-containers.html)） |
| 声明式的"一个模型服务"，含路由与调度器 | 只有 Deployment + Service | KServe `InferenceService` / `LLMInferenceService` + well-known config；生成 LWS、InferencePool、EPP、HTTPRoute | 控制器与模板隐藏细节，排障要读生成物<br/>API 仍是 alpha（v1alpha2），升级有迁移成本<br/>依赖 Gateway API 与 GIE |
| 多模型、DAG、异构后端一个进程服务 | 无 | Triton model repository、`config.pbtxt`、dynamic batching、ensemble、vLLM backend | 张量协议对 LLM 不自然<br/>vLLM 作为 backend 少一层原生能力（多节点、指标）<br/>ensemble 内阶段不能独立扩缩 |
| Python 逻辑重、多阶段、进程间传大对象 | 无 | Ray Serve deployment 图 + `RayService`（`serveConfigV2`、`rayClusterConfig`、`upgradeStrategy`） | 多一个 Ray 控制面（head、GCS、autoscaler）<br/>升级是整集群切换<br/>三层扩缩容延迟叠加 |
| 从入口到扩缩容要一套统一的栈，自动定配置 | 无 | Dynamo：Frontend + 路由器、DGD / DGDR、Planner、NIXL | 多一套 operator 和运行时，worker 要用它的镜像<br/>默认宽限期 60 秒、请求迁移关闭，上线前要改<br/>迭代快，API 还在换版本（DGD 仍是 v1beta1，DGDR 已有 v1beta2） |
| 按引擎内部状态扩缩 | HPA 只认 CPU/内存；缩零从 v1.37 起是 beta | KEDA `ScaledObject`：prometheus / cron 触发、`AverageValue`、behavior、fallback；EPP 汇总指标 | 领先阈值 = 峰值过配<br/>滞后阈值 = 排队<br/>缩零 = 冷启动暴露给用户<br/>多一个 KEDA 与 Prometheus 依赖 |
| 140 GB 权重在 Pod 起来前到位 | 镜像不含权重；无原生预取 | storage-initializer（`s3://` `hf://`）、`pvc://` 直挂、`oci://` modelcar / image volume、`LocalModelCache` | 下载路径每副本重复拉<br/>PVC 依赖并行文件系统<br/>OCI 镜像巨大、版本管理复杂<br/>预热占用节点盘 |
| 请求是有状态的流，缩容、升级要先排空 | Pod 删除即发 SIGTERM，不知道还有几条流在写；按 Pod 驱逐会拆散一个组 | 一个组的 drain 顺序：`preStop` sleep 等入口摘除，vLLM `--shutdown-timeout` 排空，`terminationGracePeriodSeconds` 兜底；worker StatefulSet 的 owner 引用让 worker 活到 leader 删除之后 | 排空中的组占卡不接请求，缩容要多等几分钟<br/>宽限期按最长请求定，节点维护要先按组迁走、不能直接 drain |
| 按副本组滚动升级、不中断 | Deployment 滚动按 Pod | LWS `rolloutStrategy`（`partition`、`maxSurge`）<br/>RayService `NewCluster*`<br/>KServe `canary` / `router.route.group+weight` | `maxSurge` 期间双倍 GPU<br/>`partition` 需要人工推进<br/>canary 需要网关分流 |

Table: 引擎需求、K8s 空缺、平台机制与代价

### 2. 什么时候不该用这些

- **一个 7B 模型、一个团队、一台机器**：Deployment + Service + 一个手写的 HPA（或者不扩缩）就够了。KServe、llm-d、Ray 的每一层抽象都是为"多模型、多团队、多形态"付的成本。
- **Dynamo 只为了跑两三个单机副本**：Frontend、operator、Grove 都是固定成本，它的收益来自副本多、前缀重复多、要做 PD 分离。
- **不能接受任何排队、也没有可预测的曲线**：反应式扩缩容无解，只能按峰值常驻（并用[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)的切分把空闲容量借给别的负载），或者接受第九章算出的过配。
- **模型小到冷启动 30 秒以内**：不需要本篇大部分的复杂度，缩零是合理的；反过来，70B 以上不要缩零。
- **Triton 只为了跑一个 vLLM**：多一层协议翻译和一个 Python backend，没有收益。
- **llm-d 的原生方式 vs KServe**：团队要调 EPP 插件链、试不同引擎参数，用 llm-d 原生的 Helm values + Kustomize；要给十几个团队一个自助的 CRD，用 KServe。两者同时上是重复的。
- **PD 分离**：短输入短输出（200 ISL / 200 OSL）的流量不会受益，反而多付 KV 传输和两组副本的固定成本；llm-d 的 PD 文档明确把它限定在中大模型、长输入、稀疏 MoE。

## 十一、实践：mini-platform/serve/

四个文件。`lws-vllm.yaml` 是第三章第 3 节的 LWS（练手时把模型换成集群能放下的，比如 2 节点 × 2 卡的 70B `--tensor-parallel-size 2 --pipeline-parallel-size 2`，机制不变）；`llmisvc.yaml` 是第四章第 4 节的 `LLMInferenceService`，二选一部署；`keda-scaledobject.yaml` 是第八章第 3 节的 ScaledObject，`scaleTargetRef` 指向你部署的那个对象（LWS，或 KServe 生成的 Deployment / LWS——名字用 `kubectl get lws,deploy -n serve` 查）。第四个是压测与观测脚本：

```python title="serve/scale-bench.py：爬升并发并记录副本就绪"
# mini-platform/serve/scale-bench.py —— 线性爬升并发，记录 vLLM 队列、副本数与每个副本的就绪耗时
# 用法：python3 scale-bench.py --url http://<gateway-or-svc>:8000 --model llama-70b \
#          --target vllm-70b --kind lws --namespace serve --ramp-min 40 --peak 200 --base 40
# 只依赖标准库；副本状态通过 kubectl 读取（kind: lws | deploy | dsrs）。
import argparse, json, random, subprocess, threading, time, urllib.request

def chat(url, model, prompt_tokens=512, max_tokens=128):
    # 每个请求的词都不同：prompt 相同会命中前缀缓存，prefill 的压力就测不出来
    words = " ".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(prompt_tokens))
    body = json.dumps({"model": model, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": words}]}).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            r.read()
        return time.time() - t0, None
    except Exception as e:                       # 超时/5xx 也要计数，它们就是饱和的表现
        return time.time() - t0, type(e).__name__

def kube_replicas(kind, name, ns):
    """返回 (spec.replicas, status.replicas, status.readyReplicas)。lws 与 dsrs 都有这三项。"""
    out = subprocess.run(["kubectl", "get", kind, name, "-n", ns, "-o", "json"],
                         capture_output=True, text=True, check=True).stdout
    o = json.loads(out)
    return (o["spec"].get("replicas", 0), o["status"].get("replicas", 0),
            o["status"].get("readyReplicas", 0))

def scrape(url, name, model):
    """从 /metrics 取一个 gauge 的所有 engine 之和；经网关时这只是被路由到的那个副本，仅作参考。"""
    try:
        text = urllib.request.urlopen(f"{url}/metrics", timeout=5).read().decode()
    except Exception:
        return float("nan")
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name + "{") and f'model_name="{model}"' in line:
            total += float(line.rsplit(" ", 1)[1])
    return total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--target", required=True); ap.add_argument("--kind", default="lws")
    ap.add_argument("--namespace", default="serve")
    ap.add_argument("--base", type=int, default=40); ap.add_argument("--peak", type=int, default=200)
    ap.add_argument("--ramp-min", type=float, default=40); ap.add_argument("--hold-min", type=float, default=20)
    args = ap.parse_args()

    stop = threading.Event(); lat = []; errs = []; lock = threading.Lock()
    def worker():
        while not stop.is_set():
            d, e = chat(args.url, args.model)
            with lock:
                (errs if e else lat).append(d)
    threads = []
    def set_concurrency(n):                      # 只增不减：爬升阶段并发单调
        while len(threads) < n:
            t = threading.Thread(target=worker, daemon=True); t.start(); threads.append(t)

    t_start = time.time(); ramp_s = args.ramp_min * 60; hold_s = args.hold_min * 60
    scale_events = {}                            # spec.replicas 增加的时刻 → readyReplicas 追上的时刻
    last_spec = None
    print(f"{'t_min':>6} {'conc':>5} {'spec':>4} {'cur':>4} {'ready':>5} {'running':>8} {'waiting':>8} {'kv%':>6} {'p50_s':>6} {'err':>4}")
    while True:
        el = time.time() - t_start
        if el > ramp_s + hold_s:
            break
        conc = args.base + int((args.peak - args.base) * min(el / ramp_s, 1.0))
        set_concurrency(conc)
        spec, cur, ready = kube_replicas(args.kind, args.target, args.namespace)
        if last_spec is not None and spec > last_spec:
            scale_events[spec] = [el, None]      # 记录扩容决策时刻
        for k, v in scale_events.items():
            if v[1] is None and ready >= k:
                v[1] = el                        # 记录就绪时刻
        last_spec = spec
        running = scrape(args.url, "vllm:num_requests_running", args.model)
        waiting = scrape(args.url, "vllm:num_requests_waiting", args.model)
        kv = scrape(args.url, "vllm:kv_cache_usage_perc", args.model)
        with lock:
            s = sorted(lat[-200:]); p50 = s[len(s) // 2] if s else float("nan"); ne = len(errs); errs.clear()
        print(f"{el/60:6.1f} {conc:5d} {spec:4d} {cur:4d} {ready:5d} {running:8.0f} {waiting:8.0f} {kv*100:6.1f} {p50:6.1f} {ne:4d}")
        time.sleep(15)
    stop.set()
    print("\nscale-out events (spec.replicas -> minutes from decision to all ready):")
    for k, (t0, t1) in sorted(scale_events.items()):
        print(f"  -> {k}: {'%.1f min' % ((t1 - t0) / 60) if t1 else 'not ready before end'}")

if __name__ == "__main__":
    main()
```

预期看到的形态（定性，取决于你的 C 与 r）：`conc` 线性上升的同时，`waiting` 在 `running` 阈值触发前应该保持 0；`spec` 跳变的那一行就是 KEDA/HPA 的决策时刻，之后 `cur` 立刻跟上（Pod 已创建）而 `ready` 要过几分钟才增加——两者之间的差就是第八章表格里五段之和，脚本末尾按每次扩容打印这个差。若把 `running` 触发器去掉只留 `waiting`，会看到 `waiting` 先涨、`p50_s` 随之抬升、`spec` 才变——这是滞后指标的形状。把 cron 触发器的 `start` 设在脚本开始前 12 分钟再跑一次，`spec` 应在爬升开始前就到 6，`waiting` 全程为 0，而 `ready` 的 6 在爬升开始时已经就位。把三次的 `ready` 曲线与 `p50_s` 曲线叠在一起，就是第九章推演的实测版。

## 十二、本文小结

### 1. 要点回顾

- **四种形态**：单 Pod 单卡 / 单 Pod 多卡 → Deployment；多 Pod 一副本 → LeaderWorkerSet；PD → 两组对象或 DisaggregatedSet
- **LeaderWorkerSet**：group = leader + workers，size、RecreateGroupOnPodRestart、RollingUpdate 按 group、placementPolicy、groupIdentity（Ordinal / Hash）、Shared / UniquePerReplica 子域；注入 `LWS_LEADER_ADDRESS` / `LWS_GROUP_SIZE` / `LWS_WORKER_INDEX`；scale 子资源只看 leader（hpaPodSelector）
- **多机启动**：两个 Pod 跑同一条 `vllm serve`，`--nnodes` / `--node-rank` / `--master-addr` 取自 LWS 注入的变量，worker 加 `--headless`；每个 Pod 只起本机的进程，不需要 Ray
- **按组 drain**：删组从删 leader Pod 开始；`preStop` sleep 让 EndpointSlice / EPP 先摘除，vLLM `--shutdown-timeout` 大于 0 才排空（默认 0 是直接中止），`terminationGracePeriodSeconds` 大于两者之和；worker 靠 owner 引用活到 leader 删除之后；节点维护先删 leader、再 drain 节点
- **DisaggregatedSet**：独立 API group `disaggregatedset.x-k8s.io/v1`；roles（每个是 LWS 模板）、slices、placementPolicy；scaling.mode External → DisaggregatedSetRoleScaler 给 HPA/KEDA 分别驱动
- **KServe InferenceService**：predictor / transformer / explainer / canary；模式 Knative / Standard / ModelMesh；autoscalerClass hpa / kpa / external / keda；kserve-vllmserver runtime，modelFormat vLLM
- **KServe LLMInferenceService**：model.uri、parallelism、template / worker、prefill、`router{gateway,route,scheduler}`、`scaling.keda`、baseRefs；控制器按形状合并 `kserve-config-llm-*` 生成 Deployment / LWS + InferencePool + EPP + HTTPRoute
- **权重路径**：pvc:// 直挂；s3:// hf:// → storage-initializer init 容器到 /mnt/models；oci:// modelcar 或 image volume；LocalModelCache 预热
- **Triton**：model repository 目录树；config.pbtxt：platform/backend、`max_batch_size`、`instance_group`、`dynamic_batching`、`ensemble_scheduling`、`sequence_batching.iterative_sequence`、decoupled；vLLM backend 把引擎放进通用服务器
- **Ray Serve / RayService**：deployment 图 + `autoscaling_config`；serveConfigV2 + rayClusterConfig；NewCluster / NewClusterWithIncrementalUpgrade
- **llm-d**：Router = Proxy + EPP（llm-d-router）；InferencePool（GIE）；Model Server 指标约定；模型服务器用 Kustomize recipes 部署；well-lit paths；KServe 把它包成一个 CRD
- **Dynamo**：Frontend（内含路由器）+ worker + Planner；成本 = 要算的 prefill 块 + decode 块，取最小；worker 要发 KV 事件，路由器才知道命中；DGDR 估配置，Planner 按负载或延迟目标改副本数
- **选型**：多团队自助、含传统模型 → KServe；标准网关 + 可调插件 → llm-d；一套栈管到底、按延迟目标 → Dynamo；两三个单机副本 → Deployment + KEDA
- **扩缩容**：CPU 无意义；领先指标 running / `kv_cache_usage_perc`，滞后指标 waiting；KEDA 生成并拥有 HPA，`minReplicaCount` ≥ 1 时 `pollingInterval` 不起作用；AverageValue 阈值按副本；缩零 = 冷启动暴露；PD 两侧各自 /scale
- **扩容时间**：调度 + 拉镜像 + 拉权重 + 加载到显存 + 预热 ≈ 8 分钟；再加约 1 分钟信号延迟
- **核心问题**：纯反应式阈值 41/副本（64%）→ 平时 3 副本、峰值过配到 8 副本；组合方案 cron 提前 12 分钟到 6 + running 56 + waiting 4 + 缩容慢，每天约 13 卡时额外开销 vs 纯反应式的 112 卡时与常驻的 329 卡时

### 2. 本篇涉及的 CRD 与源码位置

| 内容 | 位置 |
|---|---|
| LWS 类型 | `lws api/leaderworkerset/v1/leaderworkerset_types.go`：`LeaderWorkerSetSpec`（`Replicas`、`LeaderWorkerTemplate`、`RolloutStrategy`、`StartupPolicy`、`NetworkConfig`、`PlacementPolicy`、`GroupIdentity`、`PodTerminationPolicy`、`Scheduling`）、`LeaderWorkerTemplate`（`Size`、`RestartPolicy`、`SubGroupPolicy`、`VolumeClaimTemplates`）、`RollingUpdateConfiguration`（`Partition`、`MaxUnavailable`、`MaxSurge`）、`RecreateGroupOnPodRestart` / `RecreateGroupAfterStart` / `NoneRestartPolicy`、`SubdomainShared` / `SubdomainUniquePerReplica`、`LeaderWorkerSetStatus.HPAPodSelector`、`LeaderWorkerSetTemplateSpec`<br/>常量 `LwsLeaderAddress`、`LwsGroupSize`、`LwsWorkerIndex`<br/>`groupversion_info.go`：`leaderworkerset.x-k8s.io/v1` |
| DisaggregatedSet | `lws api/disaggregatedset/v1/disaggregatedset_types.go`：`DisaggregatedSetSpec`（`Roles`、`Slices`、`PlacementPolicy`）、`DisaggregatedRoleSpec`（`Name`、`Scaling`、内联 `LeaderWorkerSetTemplateSpec`）、`RoleScalingStatic` / `RoleScalingExternal`、`PlacementNone` / `PlacementExclusiveSlice` / `PlacementExclusiveTopology`<br/>`disaggregatedsetrolescaler_types.go`：`DisaggregatedSetRoleScaler`（scale 子资源）<br/>`groupversion_info.go`：`disaggregatedset.x-k8s.io/v1` |
| LWS 示例 | `lws docs/examples/leaderworkerset/basic/vllm.yaml`（多进程后端，两节点） |
| KServe InferenceService | `kserve pkg/apis/serving/v1beta1/inference_service.go`：`InferenceServiceSpec`（`Predictor`、`Explainer`、`Transformer`、`Canary`）、`PrometheusBackend`<br/>`predictor.go`：`PredictorSpec`（`Model`、`StorageUris`、`WorkerSpec`）、`WorkerSpec`（`PipelineParallelSize`、`TensorParallelSize`）、`PredictorExtensionSpec.StorageURI`<br/>`component.go`：`ComponentExtensionSpec`（`MinReplicas`、`MaxReplicas`、`ScaleMetric`、`AutoScaling`）、`MetricsSpec`、`ExternalMetricSource`、`ExternalMetrics`（`Backend`、`ServerAddress`、`Query`）、`MetricCPU` / `MetricMemory` / `MetricConcurrency` / `MetricRPS` |
| KServe 模式与注解 | `kserve pkg/constants/constants.go`：`DeploymentMode`、`DeploymentModeType`（`Knative`、`Standard`、`ModelMeshDeployment`、`LegacyServerless`、`LegacyRawDeployment`）、`ParseDeploymentMode`、`AutoscalerClass`、`AutoscalerClassHPA` / `KPA` / `External` / `Keda` / `None`、`HfURIPrefix` / `OciURIPrefix` / `OciNativeURIPrefix` / `PvcURIPrefix` / `S3URIPrefix`、`PvcSourceMountName`、`StorageInitializerVolumeName`、`StorageInitializerContainerName`、`DefaultModelLocalMountPath` |
| KServe LLMInferenceService | `kserve pkg/apis/serving/v1alpha2/llm_inference_service_types.go`：`LLMInferenceServiceSpec`（`Model`、`StorageInitializer`、`WorkloadSpec`、`Router`、`Prefill`、`Tracing`、`BaseRefs`）、`WorkloadSpec`（`Replicas`、`Scaling`、`Parallelism`、`Template`、`Worker`）、`LLMModelSpec`（`URI`、`Name`、`LoRA`）、`RouterSpec`（`Route`、`Gateway`、`Ingress`、`Scheduler`）、`SchedulerSpec`（`Pool`、`Template`、`Config`、`Replicas`）、`ScalingSpec`（`MinReplicas`、`MaxReplicas`、`KEDA`、`WVA`）、`DirectKEDAScalingSpec`（内联 `KEDAScalingSpec`，加 `Triggers`）、`ParallelismSpec`（`Tensor`、`Pipeline`、`Data`、`DataLocal`、`Expert`）、`LLMInferenceServiceConfig` |
| KServe llmisvc 控制器 | `kserve pkg/controller/v1alpha2/llmisvc/config_merge.go`：`combineBaseRefsConfig`、`ReplaceVariables`、`MergeSpecs`、config 名常量（`configTemplateNameSuffix` 等）<br/>`workload_multi_node.go`：`reconcileMultiNodeWorkload`、`expectedMainMultiNodeLWS`、`expectedPrefillMultiNodeLWS`、`PreserveLWSReplicas`<br/>`scaling.go`：`expectedDirectScaledObject`<br/>`config/llmisvcconfig/config-llm-template.yaml`、`config-llm-scheduler.yaml`、`config-llm-decode-template.yaml`、`config-llm-prefill-template.yaml`<br/>样例 `docs/samples/llmisvc/single-node-gpu/`、`e2e-gpt-oss/` |
| KServe 权重加载 | `kserve pkg/webhook/admission/pod/storage_initializer_injector.go`：`CommonStorageInitialization`、`InjectStorageInitializer`、`InjectModelcar`（InferenceService）<br/>`pkg/controller/v1alpha2/llmisvc/workload_storage.go`：`attachModelArtifacts`（LLMInferenceService）<br/>`pkg/utils/storage.go`：`ConfigureModelcarToContainer`、`ConfigureOciNativeToContainer`（`ImageVolumeSource`）<br/>`pkg/apis/serving/v1alpha1/storage_container_types.go`（`ClusterStorageContainer`）、`local_model_cache_types.go`（`LocalModelCacheSpec.SourceModelUri` / `ModelSize` / `NodeGroups`）<br/>`config/runtimes/kserve-vllmserver.yaml`、`kserve-huggingfaceserver-multinode.yaml` |
| llm-d | `llm-d docs/architecture/README.md`<br/>`router/`（`README.md`、`proxy.md`、`epp.md`、`inferencepool.md`、`flow-control.md`）<br/>`model-servers/README.md`<br/>`autoscaling/README.md`、`autoscaling/keda-epp.md`（`llm_d_epp_inflight_requests` 等信号）<br/>`kv-management/kv-indexer.md`<br/>`disaggregation/pd-disaggregation.md`<br/>`docs/operations/disaggregation/vllm.md`（NIXL 的限制）<br/>`docs/api-reference/artifacts.md`<br/>`guides/README.md`、`guides/env.sh`、`guides/recipes/router/base.values.yaml`、`guides/recipes/modelserver/`、`guides/pd-disaggregation/`（`router/pd-disaggregation.values.yaml`、`modelserver/gpu/vllm/base/disaggregatedset.yaml`）、`guides/wide-ep/modelserver/gpu/vllm/base/disaggregatedset.yaml`、`guides/workload-autoscaling/keda-epp/optimized-baseline/overlays/k8s/inflight/scaledobject.yaml`、`guides/fast-model-actuation/README.md` |
| GIE / llm-d-router | `gateway-api-inference-extension api/v1`（`inference.networking.k8s.io`，`InferencePool`）、`apix/v1alpha1`、`pkg/lwepp`；`llm-d-router pkg/epp/`（EPP）、`pkg/sidecar/`、`cmd/epp`、`cmd/pd-sidecar` |
| Dynamo | `dynamo deploy/operator/api/v1beta1/`（`DynamoGraphDeployment`、`DynamoGraphDeploymentRequest`、`DynamoGraphDeploymentScalingAdapter`）<br/>`deploy/operator/internal/dynamo/component_common.go`（默认宽限期 60 秒）<br/>`lib/router/scheduler/src/selector/reference.rs`：`worker_logit`（成本公式）<br/>`lib/router/kv-indexer/src/local.rs`：`LocalKvIndexer`<br/>`components/src/dynamo/vllm/`、`components/src/dynamo/planner/`<br/>`examples/backends/vllm/deploy/disagg.yaml`、`disagg_planner.yaml` |
| Triton | `triton-server docs/user_guide/model_repository.md`（Repository Layout、`--model-repository`）、`model_configuration.md`（`platform` / `backend`、`max_batch_size`、`input` / `output`、`instance_group`、`model_transaction_policy.decoupled`、Model Warmup）、`batcher.md`（`dynamic_batching`：`preferred_batch_size`、`max_queue_delay_microseconds`、`preserve_ordering`、`priority_levels`；`sequence_batching`、`iterative_sequence`）、`ensemble_models.md`（`ensemble_scheduling.step`、`input_map` / `output_map`）、`metrics.md`（`nv_inference_request_success`、`nv_inference_queue_duration_us`、`nv_inference_pending_request_count`）；`docs/backend_guide/vllm.rst`、`docs/introduction/compatibility.md`（`vllm-python-py3` 容器） |
| KubeRay | `kuberay ray-operator/apis/ray/v1/rayservice_types.go`：`RayServiceSpec`（`ServeConfigV2`、`RayClusterSpec`、`UpgradeStrategy`、`ExcludeHeadPodFromServeSvc`、`Suspend`）、`RayServiceUpgradeStrategy`、`ClusterUpgradeOptions`、`RayServiceNewCluster` / `RayServiceNewClusterWithIncrementalUpgrade` / `RayServiceUpgradeNone`<br/>`raycluster_types.go`：`EnableInTreeAutoscaling`、`AutoscalerOptions`（`UpscalingMode`、`IdleTimeoutSeconds`）、`WorkerGroupSpec`（`GroupName`、`MinReplicas`、`MaxReplicas`、`NumOfHosts`、`RayStartParams`）<br/>`config/samples/ray-service.llm-serve.yaml` |
| KEDA | `keda apis/keda/v1alpha1/scaledobject_types.go`：`ScaledObjectSpec`（`ScaleTargetRef`、`PollingInterval`、`CooldownPeriod`、`InitialCooldownPeriod`、`IdleReplicaCount`、`MinReplicaCount`、`MaxReplicaCount`、`Advanced`、`Triggers`、`Fallback`）、`IsPollingIntervalRelevant`、`Fallback`（`FailureThreshold`、`Replicas`、`Behavior`）、`AdvancedConfig`（`HorizontalPodAutoscalerConfig`、`RestoreToOriginalReplicaCount`、`ScalingModifiers`）、`ScaleTarget`<br/>`scaletriggers_types.go`：`ScaleTriggers`（`Type`、`Name`、`Metadata`、`AuthenticationRef`、`MetricType`）<br/>`pkg/scalers/prometheus_scaler.go`：`prometheusMetadata`（`serverAddress`、`query`、`threshold`、`activationThreshold`、`namespace`、`ignoreNullValues`）<br/>`cron_scaler.go`（`start`、`end`、`timezone`、`desiredReplicas`）<br/>`pkg/scalers/scaler.go`：`GetMetricTargetType`<br/>`groupversion_info.go`：`keda.sh/v1alpha1` |
| vLLM（被服务对象） | `vllm/v1/metrics/loggers.py`：`vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc`、`vllm:time_to_first_token_seconds`、`vllm:inter_token_latency_seconds`、`vllm:request_time_per_output_token_seconds`、`vllm:e2e_request_latency_seconds`、`vllm:request_queue_time_seconds`、`vllm:prefix_cache_hits`、`vllm:num_preemptions`、`vllm:cache_config_info`<br/>`vllm/engine/arg_utils.py`：`--tensor-parallel-size`、`--pipeline-parallel-size`、`--distributed-executor-backend`、`--nnodes`、`--node-rank`、`--master-addr`、`--served-model-name`、`--gpu-memory-utilization`、`--max-model-len`<br/>`vllm/entrypoints/common/cli_args.py`：`--headless`<br/>`vllm/entrypoints/cli/serve.py`：`run_headless`<br/>`vllm/v1/executor/multiproc_executor.py`：`MultiprocExecutor`<br/>`vllm/config/parallel.py`：`DistributedExecutorBackend`<br/>`docs/serving/parallelism_scaling.md`、`docs/deployment/frameworks/lws.md`<br/>`examples/ray_serving/multi-node-serving.sh` |

Table: 本篇涉及的 CRD 与源码位置

## 十三、自测

1. 405B 模型用 TP=8 × PP=2 跨两台 8 卡机器，一个副本在 K8s 里用什么对象表达？为什么 Deployment 不够？70B TP=4 的单节点副本呢？

   <details markdown="1"><summary>答案</summary>

   LeaderWorkerSet：一个 group = 1 个 leader Pod + 1 个 worker Pod，`size: 2`，注入 `LWS_LEADER_ADDRESS` / `LWS_GROUP_SIZE` / `LWS_WORKER_INDEX`，`RecreateGroupOnPodRestart` 让一个 Pod 挂了整组重建；两个 Pod 各跑一条 `vllm serve`，worker 加 `--headless`，在 leader 地址上会合成一个引擎，不需要 Ray。Deployment 的副本是单 Pod、互不相知，表达不了“2 个 Pod 是一个副本”。70B TP=4 是一个 Pod 占 4 张卡，Pod 数为 1，用 Deployment 就够（写成 `size: 1` 的 LWS 也可以）。

   </details>

2. 为什么 GPU 利用率不能做推理扩缩容的指标？引擎的哪些指标是领先的、哪个是滞后的？

   <details markdown="1"><summary>答案</summary>

   `DCGM_FI_DEV_GPU_UTIL_RATIO` 只表示有 kernel 在跑，一个请求就能让它到 1，与容量无关。领先的是 `vllm:num_requests_running` 与 `vllm:kv_cache_usage_perc`，随负载线性上升，可以在饱和前触发；`vllm:num_requests_waiting` 只在副本已经满了之后才非零，是滞后指标，只做兜底。

   </details>

3. 就绪 8 分钟的副本，纯反应式的 running 阈值为什么只能取到饱和点的 64% 左右？这个阈值的代价是什么，缩容侧怎么配？

   <details markdown="1"><summary>答案</summary>

   从决策到新副本就绪要 9 分钟（信号 1 分钟 + 就绪 8 分钟），这期间并发再涨 6.25 × 9 ≈ 56。平时 2 个副本做不到：容量 128，要在 D ≤ 72 时就触发，可平时的 D 就是 100。平时 3 个副本时，HPA 在 D > 3.3τ 才触发（含 10% 容忍度），192 − 3.3τ ≥ 56 → τ ≤ 41，约饱和点 64 的 64%，而 ceil(100 / 41) = 3 正好自洽。代价是这份余量在稳态也留着：平时 3 个副本而不是 2 个，高峰停在 8 个而不是 6 个，按占卡口径每天多约 112 卡时。缩容侧用 15 分钟稳定窗口加每 5 分钟缩 1 个，因为缩错一次要再等 8 分钟。

   </details>

4. 把 8 分钟的就绪时间压短，权重加载有哪四种路径？各省什么？

   <details markdown="1"><summary>答案</summary>

   1. `pvc://` 直挂（不拉、直接读 PFS）。
   2. `s3://` / `hf://` 经 storage-initializer init 容器（默认，最慢）。
   3. `oci://` modelcar 或 image volume（权重打进镜像层、节点镜像缓存复用）。
   4. `LocalModelCache` 预热到节点本地盘（第二次起秒级）。

   </details>

5. KServe `InferenceService` 与 `LLMInferenceService` 差在哪？后者控制器生成什么？

   <details markdown="1"><summary>答案</summary>

   前者是通用的 predictor / transformer / explainer 模型服务；后者是 LLM 专用：`model.uri`、`parallelism`、`prefill`（PD）、`router{gateway, route, scheduler}`、`scaling.keda`（直接写 KEDA 触发器），控制器按形状生成 Deployment 或 LWS + InferencePool + EPP + HTTPRoute，把网关与调度器一起拉起来。

   </details>

6. `vllm-405b` 从 2 个 group 缩到 1 个，group 1 上有一条还要写 90 秒的流式请求。只用第 3 节的 YAML（没有 `preStop`、没有 `--shutdown-timeout`、宽限期默认 30 秒），这条请求会怎样？要它写完，最少改哪几处？worker `vllm-405b-1-1` 会不会先被删？

   <details markdown="1"><summary>答案</summary>

   leader 一收到 SIGTERM，vLLM 按 `--shutdown-timeout 0` 直接中止所有在途请求，这条流立刻断掉，30 秒的宽限期也用不上。要它写完：leader 加 `--shutdown-timeout`（大于 90 秒）、`terminationGracePeriodSeconds` 大于 `preStop` 加 drain 的时间，再加一个几秒的 `preStop` sleep，让 EndpointSlice 和 EPP 先摘掉这个 leader。worker 不会先被删：worker StatefulSet 的 owner 是 leader Pod，leader 的 Pod 对象删掉之前，垃圾回收器不回收它。

   </details>

7. Dynamo 用 `--router-mode kv` 部署，两个 worker 都能做 prefill 和 decode。新请求 10 块：A 命中 9 块，排队 0 块，在途 decode 20 块；B 命中 0 块，排队 0 块，在途 decode 5 块。选谁？上线后缓存命中率一直很低，先查什么？

   <details markdown="1"><summary>答案</summary>

   A 的成本是 (0 + 10 − 9) + (20 + 10) = 31；B 是 (0 + 10 − 0) + (5 + 10) = 25，选 B：A 省下的 9 块 prefill 抵不过多出的 15 块 decode。命中率低先查 worker 有没有带 `--kv-events-config` 并打开 `enable_kv_cache_events`：没有事件时，`kv` 模式只按负载选，不会报错。

   </details>

[^q0]: **指标**：不选 CPU（与负载几乎解耦）和 GPU 利用率（一个请求就能到 100%，不代表满载）。可预测的日高峰用定时（KEDA cron scaler）做主；意外流量用领先指标 `vllm:num_requests_running`（长上下文流量再挂 `vllm:kv_cache_usage_perc`）；`vllm:num_requests_waiting` 只在副本满了之后才非零，是滞后指标，只做兜底。这些指标经 Prometheus 由 KEDA 生成的 HPA 驱动副本对象的 `/scale`：70B TP=4 是单 Pod 4 卡，用 Deployment 或 `size: 1` 的 LeaderWorkerSet，也可以交给 KServe 的 `LLMInferenceService`（[第三章](#三leaderworkerset多-pod-一副本)、[第四章](#四kserveinferenceservice-与-llminferenceservice)、[第八章](#八扩缩容)）。**阈值**：从提前量倒推——决策到就绪共 9 分钟，这期间并发涨约 56，平时 2 个副本做不到不排队；平时 3 个副本、计入 HPA 10% 容忍度时，纯反应式的 running 阈值只能取每副本 41（饱和点 64 的 64%），代价是高峰过配到 8 个；有 cron 时把 running 抬到 56（约 0.9 倍饱和点），waiting 取 4。**提前多久**：cron 在高峰前 12 分钟（信号 1 分钟 + 就绪 8 分钟 + 余量）把副本从 2 抬到 6；再把 8 分钟本身压短：权重用 `pvc://` 直挂或 `oci://` modelcar、`LocalModelCache` 预热到节点本地盘。**不浪费 16 张卡**：高峰过后用 15 分钟稳定窗口、每 5 分钟缩 1 个回到 2 副本，全部额外开销每天约 13 卡时，对比纯反应式的 112 卡时与常驻 6 副本的 329 卡时。详见[第八章](#八扩缩容)、[第九章](#九核心问题的数值推演)。
