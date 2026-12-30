---
layout: post
series: model-release-and-operations
title: "模型上线与运维（03）：可观测、成本与 FinOps"
subtitle: "Observability, Cost and FinOps: from DCGM to the Token Bill"
tags: [Kubernetes, GPU, Observability, FinOps, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-10-18
---

> **更新 @2026-12-29**：DCGM Exporter 从 4.6.0-4.8.3 换到 4.10.0，OpenCost 到 v1.122.0，vLLM 到 v0.35.0，Kueue 到 v0.21.2，llm-d-router 到 v1.1.0，Kubernetes 到 v1.38.0。指标名、单位、Helm values、记录规则、告警阈值和 `allocate.py` 都按新版重写。
> 结论有变的三处：OpenCost 仍按旧指标名查 GPU 使用率，默认字段表下取不到（第七章第 3 节）；MIG 下分配率改用显存指标来数（第三章第 2 节）；EPP 的租户折叠有了专门的计数器（第四章第 2 节）。

月初，财务把上个月的 GPU 账单转给平台组：64 张 H100，按每卡每小时 2.5 美元折下来是 115,200 美元。附带一个问题：这些钱花得值不值？平台组打开 Grafana，能给出的数字是两个——DCGM 报的平均"GPU 利用率"50%，节点上 `nvidia.com/gpu` 的平均分配率 85%。再换一个指标，`DCGM_FI_PROF_SM_UTIL_RATIO` 的集群平均只有 35%。三个数字之间差了几十个百分点，而没有一张看板能说清这几十个点分别去了哪里、归哪个团队、由哪个机制造成。

集群和服务平台上的组件——GPU Operator、Kueue、MIG 与 HAMi、RDMA 与 checkpoint 存储、Serving 平台、推理网关——每一个都在做一个取舍：隔离换利用率、排队换碎片、冷启动换常驻成本。取舍做得对不对，只有两种办法知道：看运行状态，算成本。看不见就无法改进，算不清就无法说服任何人改配额、改切分、改扩缩容参数。可观测与 FinOps 是平台的反馈回路，没有它，这些机制只是一次性的配置。

这一层的难点不在于工具——Prometheus、Grafana、OpenTelemetry 都是现成的——而在于 AI 负载把每一个环节都扭曲了。"利用率"这个词在 GPU 上至少有三个互不相等的定义；一张卡的指标要归到一个 Pod、一个队列、一个租户，需要穿过 kubelet 的设备分配记录；推理请求的成本按 token 计而不是按次计，成本模型要从 GPU 小时换算到每百万 token；训练任务的"空转"藏在通信等待里，DCGM 的 `GPU_UTIL_RATIO` 把它报成 100%。通用的云成本工具对 GPU 的支持还很薄——OpenCost v1.122.0 有 `GPUAllocation` 结构，也能算推理的每百万 token 成本，但使用率用的是 `GR_ENGINE_UTIL_RATIO` 而不是 `SM_UTIL_RATIO`，查的还是这个指标的旧名字，成本也只分到模型，分不到租户。

所以本篇分三段走。先把从硬件到请求的**四层指标**串成一条线，说清每一层从哪采、叫什么名字、哪些名字会骗人；再用这些指标定义**分配率、使用率、有效利用率**三个数，把它们之间的差距分解到具体原因；最后把指标变成**账单**——GPU 小时怎么分摊到团队、每百万 token 的成本怎么算、成本数据怎么回流到配额、切分与扩缩容的参数。

本篇要回答的核心问题：

> **一个 64 卡集群上月账单 X 元，监控显示平均分配率 85%、平均 `SM_UTIL_RATIO` 35%。这 50 个百分点的差距分别来自哪里——排队等 gang、训练的通信等待、推理的低峰空转、开发环境的长期占用？[^q0] 每一项对应哪个机制，由哪一篇讲？[^q1]**

版本以 NVIDIA DCGM Exporter 4.10.0、vLLM v0.35.0（只用指标名）、Kueue v0.21.2、OpenCost v1.122.0、llm-d-router v1.1.0（Endpoint Picker 的指标）、Kubernetes v1.38.0 为准。kube-state-metrics、cAdvisor、Prometheus 与 OpenTelemetry 只用通行的指标名与概念，不引用其源码。GPU 单价与吞吐数字全部是标注为假设的算例，不是任何供应商的报价或实测。集群和服务平台的机制由[《集群与资源》](/gpu-cluster-and-resources.html)和[《模型服务》](/model-serving-platform.html)两个系列讲，本篇只读它们的指标、算它们的账，用到时链到具体的一篇；训练框架与推理引擎的内部只作为指标来源，不展开。

## 一、总览

本篇分三段：先看见，再分到两类负载上，最后算账。第二到四章把从硬件到请求的四层指标串成一条线，用它们定义分配率、使用率、有效利用率三个数，再讲把指标、trace 和日志收上来的管线；第五、六章分别讲训练任务和推理服务要看什么；第七到九章把指标变成账单：成本模型、每百万 token 的成本，以及成本怎样回流到配置和容量规划。第十章回答核心问题，第十一、十二章是代价与实践。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：四层指标与三个数字 → 两类负载的可观测 → 成本与 FinOps，最后分解 50 个百分点
flowchart TB
    subgraph GM["看见：指标与管线（第二至四章）"]
        direction TB
        C2["<b>四层指标（第二章）</b><br/>• 硬件、容器、引擎、请求<br/>• 为什么 GPU_UTIL_RATIO 不是利用率"]
        C3["<b>三个数字（第三章）</b><br/>• 分配率、使用率、有效利用率<br/>• PromQL 与差距的含义"]
        C4["<b>指标管线（第四章）</b><br/>• agent 模式与高基数<br/>• OpenTelemetry trace、NCCL 与 XID 告警"]
        C2 -->|"用四层指标定义三个数"| C3
        C3 -->|"这些数怎样收上来、留多久"| C4
    end
    GW["<b>两类负载（第五、六章）</b><br/>• 训练任务的可观测（第五章）<br/>◦ 任务级 GPU 时间线、每 rank 的计算时间<br/>◦ checkpoint 耗时与通信 / 计算比<br/>• 推理服务的 SLO 与容量（第六章）<br/>◦ TTFT、TPOT 与 goodput<br/>◦ 从 SLO 反推容量"]
    subgraph GC["算账：成本与 FinOps（第七至九章）"]
        direction TB
        C7["<b>成本模型（第七章）</b><br/>• GPU 小时 × 单价、分摊维度<br/>• OpenCost、三种隐性成本"]
        C8["<b>每百万 token 的成本（第八章）</b><br/>• 公式与三个杠杆<br/>• 与 API 定价的量级对比"]
        C9["<b>FinOps 回路与容量规划（第九章）</b><br/>• 成本回流到配额、切分、扩缩容<br/>• 从历史曲线到采购"]
        C7 -->|"推理按 token 计价"| C8
        C8 -->|"账算清了，回去改配置"| C9
    end
    C10["<b>核心问题（第十章）</b><br/>50 个百分点的分解，每项对应哪一篇"]
    C11["<b>代价与边界（第十一章）</b><br/>采集开销、基数、归因误差"]
    C12["<b>实践（第十二章）</b><br/>mini-platform/obs/ 与 cost/"]
    C4 -->|"管线上的数，分到两类负载上看"| GW
    GW -->|"从看见到算账"| C7
    C9 -->|"用三段的数分解差距"| C10
    C10 -->|"这一层自己要付什么"| C11
    C11 -->|"在 mini-platform 里跑一遍"| C12
    classDef see fill:#e3f2fd,stroke:#1565c0;
    classDef wl fill:#e8f5e9,stroke:#2e7d32;
    classDef cost fill:#fff3e0,stroke:#ef6c00;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4 see;
    class GW wl;
    class C7,C8,C9 cost;
    class C10,C11,C12 wrap;
```

**说明**：

- **看见 ① 四层指标**：硬件、容器、引擎、请求四层各由谁采、叫什么名字、怎样归到 Pod 和团队；`GPU_UTIL_RATIO` 为什么会骗人（[第二章](#二四层指标从-dcgm-到网关)）。
- **看见 ② 三个数字**：分配率、使用率、有效利用率的定义和 PromQL，三者之间的差距各意味着什么（[第三章](#三三个数字分配率使用率有效利用率)）。
- **看见 ③ 指标管线**：采集与联邦、高基数的控制、用 OpenTelemetry 把一个请求串起来、从日志里抓 NCCL 与 XID（[第四章](#四指标管线)）。
- **两类负载 ① 训练**：任务级的 GPU 时间线、每个 rank 的计算时间、checkpoint 耗时和通信 / 计算比，以及引擎作为黑盒的边界（[第五章](#五训练任务的可观测)）。
- **两类负载 ② 推理**：TTFT、TPOT 与 goodput，每副本的饱和点，从 SLO 反推要几个副本（[第六章](#六推理服务的-slo-与容量)）。
- **算账 ① 成本模型**：GPU 小时乘单价，按团队、队列、租户分摊；OpenCost 对 GPU 的支持；闲置、排队、冷启动三种隐性成本（[第七章](#七成本模型)）。
- **算账 ② 每百万 token**：推理成本换算成每百万 token，量化、PD 分离、批大小三个杠杆，和 API 定价比量级（[第八章](#八每百万-token-的成本)）。
- **算账 ③ FinOps 回路**：成本数据回流到配额、切分和扩缩容参数，再从历史曲线做容量规划（[第九章](#九finops-回路与容量规划)）。
- **核心问题**：分配率 85% 与 `SM_UTIL_RATIO` 35% 之间的 50 个百分点分解到排队、通信等待、低峰空转、开发环境占用，各由哪一篇的机制负责（[第十章](#十核心问题50-个百分点去了哪里)）。
- **代价与边界**：采集开销、基数、归因的误差、成本模型的假设（[第十一章](#十一代价与边界)）。
- **实践**：`mini-platform/` 的 `obs/` 与 `cost/`（[第十二章](#十二实践mini-platformobs-与-cost)）。

### 1. 引擎的需求

引擎对可观测层的要求，和它对 GPU、网络、存储的要求一样具体：

- **训练框架**要求平台知道"这个任务此刻在算还是在等"。它自己知道 step 时间、loss、MFU、每个 rank 的前向 / 反向 / 通信时间，但这些数字只在它的日志与 TensorBoard 里；平台需要它们以指标形式暴露（每 rank 一份、带 rank 与 job 标签），才能回答"这 32 张卡里哪一张在拖后腿"。反过来，训练框架不知道自己所在的卡温度多高、有没有 XID、NVLink 有没有重传——这些只有 DCGM 知道。**两边的数据要在同一个时间轴上对齐**，否则 straggler 的根因永远查不到硬件层。
- **推理引擎**要求平台按它的指标而不是 CPU 利用率做决策。vLLM 暴露的 `vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc`、TTFT / TPOT 直方图是扩缩容与路由的输入（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)、[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)），也是 SLO 的定义域。它还要求平台把 token 数记账：`vllm:prompt_tokens_total` 与 `vllm:generation_tokens_total` 按模型累计，但**按租户**的计数只能在网关做——引擎不知道请求属于谁。
- **两类引擎共同要求**：一张卡的硬件指标能归到一个 Pod、一个队列、一个团队。没有这条映射，利用率只能按节点看，账单只能按集群算。

不满足会发生什么：

- 训练任务变慢时只能看到"GPU 利用率 100%"（NCCL kernel 自旋也算 100%），查不出是通信还是硬件；
- 推理服务扩容依据错误的信号，晚高峰超时而平时浪费；
- 账单只有一个总数，每个团队都说"不是我用的"。

### 2. K8s 的空缺

Kubernetes 自带的可观测面对 GPU 几乎是空白：

- **kubelet 与 cAdvisor 不采 GPU 指标**。cAdvisor 的 `container_cpu_usage_seconds_total`、`container_memory_working_set_bytes` 对 GPU 容器同样有效，但没有任何 GPU 对应物；kube-state-metrics 的 `kube_pod_container_resource_requests{resource="nvidia_com_gpu"}` 只知道**请求了几张**，不知道用了多少。
- **扩展资源是不透明的整数**。`nvidia.com/gpu: 2` 在 API 里就是数字 2，哪两张卡、什么型号、MIG 还是整卡、在 K8s 对象里看不到；只有 kubelet 的 pod-resources API（`k8s.io/kubelet/pkg/apis/podresources/v1` 的 `List`）能把 Pod / 容器与设备 ID 对上，而它是一个节点本地的 Unix socket，不是集群级 API。
- **HPA 与 Metrics Server 只认 CPU 和内存**。自定义指标要经过 Prometheus Adapter 或 KEDA（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)）。
- **没有成本概念**。K8s 不知道一个节点每小时多少钱，更不知道一张卡多少钱；Pod 的 `requests` 是调度输入，不是账单输入。
- **没有跨请求的追踪**。一个推理请求经过网关、Endpoint Picker、引擎三跳，K8s 层面没有任何东西把它们关联起来。

### 3. 平台的机制

填这些空缺的组件与它们之间的数据流：

| 层 | 采集器 / 来源 | 指标前缀 / 名字 | 归属标签怎么来 |
|---|---|---|---|
| 硬件 | DCGM Exporter（DaemonSet，每节点一个）；读驱动 / NVML / 硬件性能计数器 | `DCGM_FI_DEV_*` · `DCGM_FI_PROF_*` | `enrichment.kubernetes`（在 K8s 里默认开）：查 kubelet pod-resources socket，把 `gpu` / `UUID` 映射到 `pod` / `namespace` / `container` |
| 容器 Pod | kube-state-metrics · cAdvisor（kubelet 内置） | `kube_pod_*` · `kube_node_*` · `container_*` | K8s 对象自带 `namespace` / `pod` / label |
| | Kueue / Volcano 控制器的 `/metrics` | `kueue_pending_workloads` 等 | `cluster_queue` 标签；LocalQueue 级的 `kueue_local_queue_*` 用 `name` / `namespace` |
| 引擎 | vLLM `/metrics`（每副本）· 训练进程或 sidecar | `vllm:*` · 训练框架自定义（`step_time` 等） | Prometheus 服务发现给 `pod` / `namespace`；训练侧自带 `rank` / `job` 标签 |
| 请求 | Endpoint Picker（llm-d-router）· 网关的访问日志 | `llm_d_epp_*` | `model_name` / `target_model_name` / `fairness_id`（租户）/ `priority` |

Table: 填补空缺的采集组件与数据流

四层采出来之后汇到同一条管线：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：四层采集汇到同一条管线：Prometheus 出指标与告警，OpenTelemetry 出 trace 与日志，成本引擎按 label 分摊后回流到配置
flowchart TB
    L["<b>四层采集</b><br/>• 硬件：DCGM Exporter<br/>• 容器：kube-state-metrics / cAdvisor<br/>• 引擎：vLLM / 训练进程<br/>• 请求：EPP / 网关日志"]
    P["<b>Prometheus</b><br/>• agent 模式采集 → 中心存储<br/>• recording rules 算三个数"]
    O["<b>OpenTelemetry Collector</b><br/>• trace：网关 → EPP → 引擎<br/>• 日志：NCCL / XID 模式匹配"]
    G["<b>Grafana 看板</b><br/>四层同屏"]
    A["<b>Alertmanager 告警</b><br/>• XID<br/>• 队列<br/>• TTFT p95"]
    C["<b>成本引擎（OpenCost / allocate.py）</b><br/>• GPU 小时 × 单价<br/>• 按 label / 队列分摊<br/>• 每百万 token 成本<br/>• 回流到配额 / 切分 / 扩缩容"]
    L --> P
    L --> O
    P --> G
    P --> A
    P --> C
    O --> G
```

四层的边界是**谁能采**：硬件层只有 DCGM 能采（它读驱动），容器层只有 kubelet 与 kube-state-metrics 能采（它们读 K8s 对象），引擎层只有引擎自己能采（队列长度、KV cache 在进程内），请求层只有网关能采（租户身份在 HTTP 头里）。任何一层都替代不了另一层。前三层在 Prometheus 里靠 `pod` / `namespace` 这组公共标签 join 起来——这是 DCGM Exporter 的 Pod 映射为什么是整条链的关键一环；请求层的指标不带业务 Pod 的 `pod` 标签，靠 `model_name` 接到引擎层，再按租户的 token 占比二次分摊。

### 4. 哪些数只有当时才有

可观测和平台的其他部分有个区别：调度、存储、服务这些部分留下的是**对象**，可以 `kubectl get` 出来慢慢看；可观测处理的是**数**，而数有保质期。下面这张表按"事后还能不能补"排，它决定了可观测体系的建设顺序。

| 信号 | 从哪采 | 频率与保留 | 事后还能不能补 |
|---|---|---|---|
| `SM_UTIL_RATIO`、`FB_USED_BYTES` 等硬件指标 | DCGM Exporter | 默认 30 秒一个点 | 不能——没抓到的那一刻不会再来 |
| 分摊维度（`team`、`project`、队列名） | kube-state-metrics 与 DCGM 的 PodMapper | 随 Pod 存在期间 | 不能——Pod 删了而 label 没进指标，这段 GPU 小时就归不了队 |
| 排队时长（`kueue_admission_wait_time_seconds`） | Kueue 控制器 | 直方图 | 不能 |
| 引擎指标（TTFT、KV 使用率、抢占数） | 引擎的 `/metrics` | 抓取间隔；**Pod 重启后计数器归零** | 不能 |
| 每个租户的 token 数 | 网关与 EPP | 每请求 | 流式中途断开的那些，记的是断开前已生成的数 |
| 被限流拒掉的请求 | 只在网关的访问日志里（没到 EPP） | 日志 | 不能——没开访问日志就等于没发生 |
| trace | OpenTelemetry Collector，采样 1%–5% | trace 存储 | 不能——所以慢请求要用 tail-based 全采 |
| NCCL 与 Xid 日志 | 节点与容器日志 | 日志系统 | 容器删掉之前没收走就没了 |
| 按团队的 GPU 小时 | 成本引擎按上面几行算 | 长期存储，**同比对账要至少 13 个月** | 能——只要原始信号当时收下来了 |
| 账单 | 结算 | 永久 | 能 |

Table: 这一层的信号，按事后能不能补排

**说明**：

**1、整张表只有最后两行是事后能算的，其余全是"当时不记就没有"。**所以这一层的建设顺序不是先做看板——是先确认这些短命的数有没有被收下来，再谈怎么画。看板随时能补，数据补不回来。

**2、分摊维度是最容易悄悄丢的一行。**label 不在 `pod_labels.allow` 里、Pod 已经删了、租户数超过 1000 被折叠成 `other`——每一种都让一笔 GPU 小时归不了队，而**看板上完全看不出来**：总数还是对的，只是多了一个没人认领的 `other`。租户折叠有计数器可以告警（第四章第 2 节），另外两种要主动对账"各团队之和"与"集群总量"才能发现。

**3、开篇那 50 个百分点的差距，每一段的证据来自寿命完全不同的信号。**排队占位（gang 只起了一部分）来自 Pod 状态，通信等待来自硬件指标加日志，低峰空转来自引擎进程的指标，开发环境长期占用来自容器层的分配记录。缺任何一类，那一段就只能猜——这也是第二章要把四层指标串成一条线的原因。

**4、成本是这一层唯一把"寿命"写进需求的东西。**同比对账要 13 个月，而告警只需要几个小时的窗口。两个需求差三个数量级，这正是联邦与长期存储那套架构的理由——不是因为数据量大，而是**两种寿命要求没法用同一套存储满足**：告警要近、要快、可以丢；成本要全、要久、可以慢。

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 四层指标 | 四层指标表 · DCGM 的字段与标签 · 为什么 `GPU_UTIL_RATIO` 不是利用率 · 容器层 · `vllm:*` · 训练框架 · EPP 的请求层指标 |
| 三 | 三个数字 | 分配率 / 使用率 / 有效利用率的定义 · PromQL · 三者差距的含义 |
| 四 | 指标管线 | 采集与 agent 模式 · 高基数 · OpenTelemetry trace · 日志告警（NCCL / XID） |
| 五 | 训练任务的可观测 | 任务级 GPU 时间线 · 每 rank 的计算时间 · checkpoint 耗时 · 通信 / 计算比 · 引擎作为黑盒 |
| 六 | 推理服务的 SLO | TTFT / TPOT 分位数 · goodput · 每副本饱和点 · 从 SLO 反推容量 |
| 七 | 成本模型 | GPU 小时 × 单价 · 分摊维度 · OpenCost 的 GPU 支持 · 闲置 / 排队 / 冷启动三种隐性成本 |
| 八 | 每百万 token 的成本 | 公式 · 量化 / PD 分离 / 批大小的影响 · 与 API 定价的量级对比 |
| 九 | FinOps 回路与容量规划 | 成本 → 配额 / 切分 / 扩缩容参数 · 从历史曲线到采购 · 训练与推理错峰 |
| 十 | 核心问题 | 50 个百分点的分解表 · 每项对应哪一篇 |
| 十一 | 代价与边界 | 采集开销 · 基数 · 归因的误差 · 成本模型的假设 |
| 十二 | 实践 | 练手项目 `mini-platform/` 的 `obs/` 与 `cost/` |
| 十三 | 本文小结 | 要点 · 四栏表 · 源码位置 |
| 十四 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、四层指标：从 DCGM 到网关

### 1. 四层指标表

| 层 | 指标（精确名） | 来源 | 用途 |
|---|---|---|---|
| 硬件 | `DCGM_FI_DEV_GPU_UTIL_RATIO` | DCGM Exporter 默认表 | "有 kernel 在跑"的时间比例（0–1）；**不是利用率**（第 3 节） |
| ^^ | `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` | 默认表 | 图形引擎活跃比例；OpenCost 拿它当 GPU 使用率，但按旧名查（第七章第 3 节） |
| ^^ | `DCGM_FI_PROF_SM_UTIL_RATIO` · `DCGM_FI_PROF_SM_OCCUPANCY_RATIO` | 默认表中**被注释**，需自行开启 | SM 至少有一个 warp / 驻留 warp 比例；本篇的"使用率" |
| ^^ | `DCGM_FI_PROF_TENSOR_UTIL_RATIO` | 默认表 | Tensor core 活跃比例；与 MFU 同趋势 |
| ^^ | `DCGM_FI_PROF_DRAM_UTIL_RATIO` | 默认表 | HBM 接口活跃比例；decode 阶段的主指标 |
| ^^ | `DCGM_FI_DEV_FB_USED_BYTES` · `DCGM_FI_DEV_FB_FREE_BYTES` · `FB_RESERVED_BYTES` | 默认表 | 显存占用（字节），驱动视角 |
| ^^ | `DCGM_FI_DEV_GPU_TEMP_CELSIUS` · `DCGM_FI_DEV_MEMORY_TEMP_CELSIUS` | 默认表 | 温度（℃） |
| ^^ | `DCGM_FI_DEV_BOARD_POWER_WATTS` · `DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL` | 默认表 | 整板功耗（W）与累计能耗（J） |
| ^^ | `DCGM_FI_DEV_SM_CLOCK_HERTZ` · `DCGM_FI_DEV_MEMORY_CLOCK_HERTZ` | 默认表 | 时钟（Hz）；降频的直接证据 |
| ^^ | `DCGM_FI_DEV_XID_ERROR` | 默认表 | 最近一次 XID 的编号，不是次数；按编号分级告警（第四章第 4 节） |
| ^^ | `DCGM_FI_DEV_PCIE_REPLAY_TOTAL` · `DCGM_FI_PROF_PCIE_TX/RX_BYTES_PER_SECOND` | 默认表 | PCIe 重放次数与流量（字节/秒） |
| ^^ | `DCGM_FI_DEV_NVLINK_THROUGHPUT_BYTES_PER_SECOND` | 默认表 | 整卡 NVLink 流量（字节/秒）；CRC / REPLAY 错误计数在表中被注释 |
| ^^ | `DCGM_FI_DEV_ROW_REMAP_UNCORRECTABLE_TOTAL` · `ROW_REMAP_FAILED` | 默认表 | HBM 行重映射；ECC 字段在表中被注释 |
| 容器 / Pod | `kube_pod_container_resource_requests{resource="nvidia_com_gpu"}` | kube-state-metrics | 请求了几张卡（分配率的分子） |
| ^^ | `kube_node_status_allocatable{resource="nvidia_com_gpu"}` | kube-state-metrics | 节点可分配卡数（分配率的分母） |
| ^^ | `kube_pod_status_phase` · `kube_pod_labels` | kube-state-metrics | 只算 Running 的；label 作为分摊维度 |
| ^^ | `container_cpu_usage_seconds_total` · `container_memory_working_set_bytes` | cAdvisor | dataloader 的 CPU、主机内存（异步 checkpoint 的暂存） |
| ^^ | `kueue_pending_workloads{cluster_queue,status}` | Kueue v0.21.2 | 排队深度；`status=active / inadmissible` |
| ^^ | `kueue_admitted_active_workloads` · `kueue_admission_wait_time_seconds` | Kueue | 在跑的任务数；从提交到准入的等待 |
| ^^ | `kueue_cluster_queue_resource_usage` / `_nominal_quota` / `_resource_reservation` | Kueue | 队列用量 / 名义配额 / 预留，按 flavor 与 resource |
| 引擎 | `vllm:num_requests_running` · `vllm:num_requests_waiting` | vLLM v0.35.0 | 在跑 / 排队的请求数（gauge） |
| ^^ | `vllm:kv_cache_usage_perc` | vLLM | KV cache 占用（0–1） |
| ^^ | `vllm:time_to_first_token_seconds`（histogram） | vLLM | TTFT |
| ^^ | `vllm:inter_token_latency_seconds` · `vllm:request_time_per_output_token_seconds` | vLLM | ITL（逐 token）与每请求 TPOT |
| ^^ | `vllm:e2e_request_latency_seconds` · `vllm:request_queue_time_seconds` · `vllm:request_prefill_time_seconds` · `vllm:request_decode_time_seconds` | vLLM | 端到端、排队、prefill、decode 各阶段耗时 |
| ^^ | `vllm:prompt_tokens_total` · `vllm:generation_tokens_total` | vLLM（Counter 加 `_total`） | token 吞吐；每百万 token 成本的分母 |
| ^^ | `vllm:prefix_cache_queries_total` · `vllm:prefix_cache_hits_total` | vLLM | prefix cache 命中率 = hits / queries |
| ^^ | `vllm:num_preemptions_total` · `vllm:request_success_total{finished_reason}` | vLLM | 抢占次数；完成数按结束原因 |
| ^^ | 训练框架：step 时间 · loss · MFU · 每 rank 阶段耗时 · checkpoint 时长 | 框架自定义 | 第五章；名字由训练侧约定 |
| 请求 | `llm_d_epp_request_total{model_name,target_model_name,fairness_id,priority}` | EPP | 按租户（`fairness_id`）与模型的请求数 |
| ^^ | `llm_d_epp_request_input_tokens` · `llm_d_epp_request_output_tokens`（histogram） | EPP | 按租户与模型的 token 分布；`_sum` 即累计 token |
| ^^ | `llm_d_epp_request_ttft_seconds` · `llm_d_epp_request_streaming_tpot_seconds` | EPP | 网关视角的 TTFT / TPOT（含网关与路由开销） |
| ^^ | `llm_d_epp_average_kv_cache_utilization` · `llm_d_epp_average_queue_size` · `llm_d_epp_ready_endpoints` | EPP | 池级视图 |

Table: 四层指标表

DCGM 的"默认表"指 `dcgm-exporter etc/default-counters.csv`。**说明**：

1. **DCGM 的名字自带单位**：`_RATIO` 是 0–1，`_BYTES`、`_HERTZ`、`_JOULES_TOTAL` 就是字节、赫兹、焦耳，查询里不用再除 100 或换算 MiB。exporter 4.9.0 起（GPU Operator v26.7.3 起自带）用这套名字，更早版本的名字和单位都不同，拿来看板或告警先核对名字；`PROF` 系列里 PCIe 与 NVLink 收发的 `_PER_SECOND` 后缀到 4.10.0 才加。正文里省掉 `DCGM_FI_DEV_` / `DCGM_FI_PROF_` 前缀，写成 `SM_UTIL_RATIO`、`GPU_UTIL_RATIO` 这样。
2. **vLLM 的 Counter 在 Prometheus 暴露时带 `_total` 后缀**（源码里 `name="vllm:prompt_tokens"`，抓到的是 `vllm:prompt_tokens_total`，`docs/design/metrics.md` 里两种写法并存）；
3. **llm-d-router v1.1.0 的 EPP 指标只有 `llm_d_epp_*` 一套前缀**，`inference_objective_*` 与 `inference_pool_*` 已经删除。网上的看板还在查这两个前缀的，面板会是空的。

### 2. 硬件层：DCGM Exporter 的字段与标签

DCGM Exporter 以 DaemonSet 跑在每个 GPU 节点上，通过 DCGM host engine 读 NVML 与硬件性能计数器。暴露哪些字段由配置文件的 `metrics[]` 决定，每一组二选一：

- `file`：指向一份 CSV，每行是"DCGM 字段名, Prometheus 类型, 帮助文本"，以 `#` 开头的行是注释。默认是镜像里的 `/etc/dcgm-exporter/default-counters.csv`。
- `fields`：直接在 YAML 里逐条写 `name` / `prometheus_type` / `help`。

**默认表里 `DCGM_FI_PROF_SM_UTIL_RATIO` 与 `DCGM_FI_PROF_SM_OCCUPANCY_RATIO` 是被注释掉的**，ECC 与 NVLink 错误计数也是。要用它们，在 Helm 的 `config.metrics[].fields` 里自己列。`metrics` 是列表，Helm 会整个替换，所以要给出**完整**的字段表，不能只写新增的几行。第十二章的 `dcgm-values.yaml` 就是这么做的。

> [!NOTE] 指标名就是你在配置里写的那个字符串
>
> Exporter 先把名字解析成 DCGM 的字段编号去取数，输出时用的仍是配置里的原文。旧名字还能解析，所以同一个字段写旧名就输出旧名，写新名就输出新名。
>
> - **只改了名字的字段**，新旧两名是同一个编号，例如 `PROF` 系列。两个名字都写上，exporter 会报 `conflicting definitions for DCGM field ID …` 并拒绝启动，只能二选一。
> - **换了单位的字段**，新旧两名是两个编号，例如 `DCGM_FI_DEV_DEC_UTIL_RATIO`（0–1）和 `DCGM_FI_DEV_DEC_UTIL`（百分比）。两个可以同时写，各按各的单位输出。
>
> 第七章第 3 节给 OpenCost 供数时，这两条都要用到。

每条指标的标签由 `internal/pkg/rendermetrics/render_metrics.go` 的实体组分支决定。GPU 实体（`FE_GPU`）固定带 `gpu`（索引）、`UUID`、`pci_bus_id`、`device`（`nvidia0` 一类）、`modelName`、`hostname`；MIG 实例额外带 `GPU_I_PROFILE` 与 `GPU_I_ID`。

开了 MIG 的卡，字段按层级分成两类，后面算分配率和分摊功耗都受它影响：

| 层级 | 字段 | 每张物理卡报几条 | `GPU_I_*` 标签 |
|---|---|---|---|
| 实例级 | `FB_USED_BYTES`、`FB_FREE_BYTES`、`SM_UTIL_RATIO`、`TENSOR_UTIL_RATIO`、`DRAM_UTIL_RATIO`、`GR_ENGINE_UTIL_RATIO` | 每个 MIG 实例一条 | 有 |
| 整卡级 | `GPU_UTIL_RATIO`、`MEMORY_UTIL_RATIO`、时钟、温度、功耗、能耗、PCIe | 整张卡只有一条 | 没有 |

Table: 开了 MIG 的卡上，实例级字段与整卡级字段

整卡级的那一条对不到某个实例，也就没有 `pod` 标签。所以 **MIG 卡上不能用 `GPU_UTIL_RATIO` 数有几份分出去了，也不能把整卡功耗直接记到某个实例头上**。

**Kubernetes 归属标签**由 `enrichment.kubernetes` 控制，默认 `auto`，在集群里跑就开启：`internal/pkg/transformation/kubernetes.go` 的 `PodMapper` 通过挂载在 `/var/lib/kubelet/pod-resources` 的 socket（values 的 `kubeletPath`）调用 kubelet pod-resources API 的 `PodResourcesListerClient.List`，拿到每个 Pod 每个容器分到的设备 ID 列表，再按 `sources.kubernetes.gpu_id_type`（`uid` 或 `device-name`，默认 `uid`）与 DCGM 看到的 GPU 对上，给指标加上 `pod`、`namespace`、`container` 三个标签（`internal/pkg/transformation/const.go` 的 `podAttribute` 等）。kubelet 侧这份记录来自 device manager 的分配状态（`kubernetes pkg/kubelet/cm/devicemanager/manager.go` 的 `ManagerImpl.GetDevices(podUID, containerName)`）。

再往上一层是 **Pod label**：`sources.kubernetes.pod_labels.enabled: true` 让 PodMapper 用 kube client 读 Pod 对象的 labels，经 `utils.SanitizeLabelName` 把 `.` `/` `-` 换成 `_` 后直接作为指标标签（`team` → `team`，`app.kubernetes.io/name` → `app_kubernetes_io_name`）；只有与内置标签冲突时（如 Pod 上有一个叫 `gpu` 的 label）才加 `pod_label_` 前缀（`availablePodLabelName`）。几个相关的键：

- **`pod_labels.allow`**：一组正则，限定哪些 label 进指标。开了 `enabled` 就必须非空，留空 exporter 不启动；真要全部放行得明写 `".*"`。每多放一个 label 就多一份时序，第四章会算这笔基数账。
- **`pod_uid: true`**：加 `pod_uid` 标签。
- **`kubernetes.rbac.create`**：Helm 顶层的键，不在 `config` 里。上面两项任一打开，chart 就建一个只读 Pod 的 ClusterRole，并给 Pod 挂上 token。
- **`metrics[].enrichment.dra: true`**：同时识别 DRA 分配的设备（`dra.go`，标签 `dra_claim_name` 等），对应[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的 `ResourceClaim` 路线。

把上面两段合起来，PodMapper 做的是一个三路 join——设备指标、设备到 Pod 的分配记录、Pod 的 label 分别来自三个只有各自才知道的地方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：PodMapper 的三路 join：DCGM 的设备指标、kubelet pod-resources 的设备到 Pod 分配、API server 的 Pod label
flowchart TB
    subgraph src["同一节点上的三个数据源"]
        DCGM["<b>DCGM host engine</b><br/>• gpu=3<br/>• UUID=GPU-…<br/>• SM_UTIL_RATIO=0.41<br/>• 只知道卡，不知道给了谁"]
        KUBELET["<b>kubelet pod-resources API</b><br/>• 节点本地的 socket<br/>• List()：pod → container → 设备 ID"]
        API["<b>kube-apiserver</b><br/>• Pod 对象的 labels<br/>• team=a、queue-name=…"]
    end
    PM["<b>PodMapper</b><br/>• 按 gpu_id_type 对上设备 ID<br/>• uid（默认）或 device-name"]
    DCGM --> PM
    KUBELET -->|"设备 ID → pod / namespace / container"| PM
    API -->|"pod_labels.allow 过滤<br/>SanitizeLabelName 改名"| PM
    OUT["<b>SM_UTIL_RATIO = 0.41</b><br/>• gpu=3, UUID=GPU-…<br/>• hostname=node-7<br/>• pod=train-ddp-0, namespace=team-a<br/>• container=pytorch, team=a"]
    NOPOD["<b>pod-resources 里没有这张卡</b><br/>• 指标不带 pod 标签<br/>• 即未分配（第三章的 1 − A）"]
    PM --> OUT
    PM -.-> NOPOD
    classDef srcs fill:#eef5ff,stroke:#4a78b5;
    classDef outp fill:#f0f8ec,stroke:#5b8c3a;
    class DCGM,KUBELET,API srcs;
    class OUT,NOPOD outp;
```

这一步的产物是本篇全部归因的基础：一条 `DCGM_FI_PROF_SM_UTIL_RATIO{gpu="3",UUID="GPU-…",hostname="node-7",pod="train-ddp-0",namespace="team-a",container="pytorch",team="a"} 0.41` 同时回答了"哪张卡、在哪个节点、给了谁、属于哪个团队、此刻算得多满"。

### 3. 为什么 GPU_UTIL_RATIO 不是利用率

`DCGM_FI_DEV_GPU_UTIL_RATIO` 的帮助文本是"GPU utilization as a ratio."，它的定义（以 NVIDIA 文档为准）是**过去采样周期内有至少一个 kernel 在 GPU 上执行的时间比例**。一个只用一个 SM 跑 kernel 的进程和一个用满 132 个 SM 的进程，在这个指标上都是 1（100%）；一个在 NCCL all_reduce 上自旋等对端的 rank，也是 100%。它回答的是"GPU 是否空闲"，不是"GPU 用了多少"。对推理服务尤其误导：decode 阶段 kernel 连续发射但每个 kernel 只做很小的矩阵乘，`GPU_UTIL_RATIO` 接近 100% 而 Tensor core 活跃度可能不到 20%。

> [!NOTE] Java 经验参照：CPU 跑满就是在干活
>
> `top` 里 CPU 95%，意思很明确：这台机器的算力基本被用掉了，要么优化要么加机器。`DCGM_FI_DEV_GPU_UTIL_RATIO` 长得像它，语义却差一层——它量的是"有没有 kernel 在跑"，不是"跑得有多满"。换算成 Java 的说法：这相当于把**线程处于 RUNNABLE 的时间比例**当成 CPU 利用率。一个线程在自旋等锁，它是 RUNNABLE；一个 rank 在 `all_reduce` 上自旋等对端，`GPU_UTIL_RATIO` 也是 100%。
>
> 真正对应 `top` 那个语义的是 `DCGM_FI_PROF_SM_UTIL_RATIO`（有多少 SM 在工作）与 `TENSOR_UTIL_RATIO`（Tensor core 的活跃度）。开篇那组 50% 与 35% 的差距，就来自把前者当成了后者。

`DCGM_FI_PROF_*` 系列来自硬件性能计数器（DCGM 的 profiling 模块），是按周期统计的比例：

| 字段 | 含义 |
|---|---|
| `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` | 图形 / 计算引擎有工作的周期比例；比 `GPU_UTIL_RATIO` 精细一档，但仍不区分"用了几个 SM" |
| `DCGM_FI_PROF_SM_UTIL_RATIO` | 所有 SM 上"至少有一个 warp 驻留"的周期比例的平均；一个 kernel 只占一半 SM 时约 50% |
| `DCGM_FI_PROF_SM_OCCUPANCY_RATIO` | 驻留 warp 数 / 最大 warp 数；`SM_UTIL_RATIO` 高而 `SM_OCCUPANCY_RATIO` 低 = kernel 很多但每个都小 |
| `DCGM_FI_PROF_TENSOR_UTIL_RATIO` | Tensor core 管线活跃周期比例；训练与 prefill 的主指标，直接对应 MFU 的趋势 |
| `DCGM_FI_PROF_DRAM_UTIL_RATIO` | HBM 接口收发数据的周期比例；decode 是 memory-bound，这个指标才反映它是否吃满带宽 |

Table: DCGM_FI_PROF_* 字段的含义

三个"活跃"指标在同一张卡上是逐级包含的：有 Tensor core 在算就一定有 SM 有 warp，有 SM 有 warp 就一定有 kernel 在跑，反过来都不成立。把开头那个集群的 85%（分配率）、50%（`GPU_UTIL_RATIO`）与 35%（`SM_UTIL_RATIO`）画成逐级变短的条，每一级的差距各有一类来源：

![分配率、GPU_UTIL_RATIO、SM_UTIL_RATIO、TENSOR_UTIL_RATIO 的逐级差距](/img/in-post/ai-platform-observability-cost-and-finops-utilization-levels.svg)

第一段差距（分配率到 100）是没分配出去的卡，第三章的分配率量的就是它；第二段差距（`GPU_UTIL_RATIO` 到分配率）是"分配了但卡上什么都没跑"，第十章的低峰空转、开发环境占用都落在这里，任务在跑时 kernel 之间等 CPU 的空隙（launch 开销、dataloader 供不上数据）也在这一段，第十章把它和通信等待合计为 10 个点，图上记在下一级；第三段差距是本篇最关心的——**卡看起来在忙（`GPU_UTIL_RATIO` 高）但 SM 大多空着**，训练的通信等待与推理的小批量 decode 都藏在这一段，kernel 末尾最后一波 CTA 填不满全部 SM 也算在这里；第四段差距对训练是正常开销，对 decode 则要换 `DRAM_UTIL_RATIO` 来看（memory-bound 负载吃满 HBM 带宽时 `TENSOR_UTIL_RATIO` 本来就低，不是浪费）。

哪一个是"利用率"取决于负载：训练与 prefill 看 `TENSOR_UTIL_RATIO`，decode 看 `DRAM_UTIL_RATIO`，跨负载比较用 `SM_UTIL_RATIO`——它对两类负载都有意义，也是本篇核心问题里用的那个。本篇第三章的三个数字用 `SM_UTIL_RATIO`；OpenCost 用的是 `GR_ENGINE_UTIL_RATIO`（第七章），两者数值不同，做对账时要知道各自看的是什么。经验上，**`GPU_UTIL_RATIO` 高而 `SM_UTIL_RATIO` 低，是"分配了但没算满"的最直接证据**，多数情况下是通信等待（训练）或小批量 decode（推理）。

### 4. 容器与 Pod 层

容器层不采 GPU 的运行数据，但它是分配率的来源与所有分摊维度的来源。kube-state-metrics 把 Pod 的 `resources.requests` 展开为 `kube_pod_container_resource_requests{namespace,pod,container,node,resource,unit}`，`nvidia.com/gpu` 被规范化为 `resource="nvidia_com_gpu"`（斜杠与点换成下划线，这是 kube-state-metrics 的通行做法，OpenCost 的查询 `queryFmtGPUsRequested` 也这么写）；节点侧是 `kube_node_status_allocatable{resource="nvidia_com_gpu"}` 与 `kube_node_status_capacity`。MIG 的 `mixed` 策略（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）会让资源名变成 `nvidia_com_mig_1g_5gb` 一类，分配率要按 MIG 实例数而不是物理卡数算，或者换用第三章基于 DCGM 的算法（数实例级字段）。HAMi 的 `nvidia.com/gpumem` / `gpucores` 则要按显存或算力份额折算，本篇的 PromQL 只处理整卡与 MIG 两种。

Kueue 的控制器指标（`pkg/metrics/metrics.go`，Subsystem 为 `kueue`）是排队成本的来源。`kueue_pending_workloads{cluster_queue,status}` 的 `status` 有 `active`（在准入队列里）与 `inadmissible`（尝试过准入失败、等集群条件变化再试）两个值；`kueue_admission_wait_time_seconds{cluster_queue,priority_class}` 是从创建或重新入队到准入的直方图；`kueue_cluster_queue_resource_usage{cohort,cluster_queue,flavor,resource}` 与 `kueue_cluster_queue_nominal_quota` 之比就是**队列级的配额使用率**——第九章"哪个队列长期闲置"看的是它；`kueue_cluster_queue_resource_reservation` 与 `kueue_cluster_queue_resource_pending`（后者是尚未分配到 flavor 的待处理请求量）区分了"已预留"与"在排队"。这些指标全部带 `cluster_queue` 标签，是把成本按队列分摊的第二条维度（第一条是 Pod label）。其中 `kueue_cluster_queue_resource_usage`、`_nominal_quota`、`_resource_reservation`、`_resource_pending` 这一组**默认不输出**，要在 Kueue 的 `Configuration` 里打开 `metrics.enableClusterQueueResources: true`；不开的话，后面算配额使用率的规则没有数据，也不会报错。这些指标还带 `replica_role`（`leader` / `follower` / `standalone`）：Kueue 控制器开多副本时，求和前要去掉 `follower`，免得同一个队列被加两遍。

### 5. 引擎层：vllm:* 与训练框架

vLLM 的指标在 `vllm/v1/metrics/loggers.py` 的 `PrometheusStatLogger` 里定义，全部带 `model_name` 与 `engine` 两个标签（DP 多引擎时每个引擎一份，由 `vllm/v1/metrics/utils.py` 的 `create_metric_per_engine` 生成）。按用途分三组：

| 组 | 指标 | 类型 / 说明 |
|---|---|---|
| 状态 | `vllm:num_requests_running` · `vllm:num_requests_waiting` | Gauge；扩缩容（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)）与路由（[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)）的输入 |
| | `vllm:num_requests_waiting_by_reason{reason}` | Gauge；`capacity`（等调度容量）还是 `deferred`（LoRA 预算、KV 传输等暂时性约束），两者之和等于 `num_requests_waiting` |
| | `vllm:kv_cache_usage_perc` | Gauge，0–1；"KV-cache usage. 1 means 100 percent usage." |
| | `vllm:engine_sleep_state{sleep_state}` | Gauge；缩容到"睡眠"而非零的形态 |
| 延迟 | `vllm:time_to_first_token_seconds` | Histogram；TTFT |
| | `vllm:inter_token_latency_seconds` | Histogram；相邻两次输出的间隔。每次恰好吐一个 token 时才约等于 TPOT，开了投机解码就不等 |
| | `vllm:request_time_per_output_token_seconds` | Histogram；每请求平均 TPOT |
| | `vllm:e2e_request_latency_seconds` | Histogram；端到端 |
| | `vllm:request_queue_time_seconds` · `request_prefill_time_seconds` · `request_decode_time_seconds` · `request_inference_time_seconds` | Histogram；一个请求的时间分解 |
| 吞吐 / 计数 | `vllm:prompt_tokens_total` · `vllm:generation_tokens_total` | Counter；`rate()` 即 token/s |
| | `vllm:iteration_tokens_total` | Histogram；每次调度迭代处理的 token 数（批大小的代理） |

Table: vllm:* 指标分组

使用时注意三点：

1. **分位数从 `_bucket` 算**：`histogram_quantile(0.95, sum(rate(vllm:time_to_first_token_seconds_bucket[5m])) by (le, model_name))`，结果的精度取决于桶边界。TTFT 的默认桶从 0.001 s 到 2560 s，但 SLO 附近的桶可能很宽，算出来的 p95 是在桶里插值的。用 `--custom-histogram-buckets '{"time_to_first_token": [0.5, 1, 1.5, 2, 2.5, 5, 10]}'` 可以按指标族换桶：给出的列表整个替换默认值，SLO 本身（例中 2 s）要是一个桶边界；每多一个桶，每副本就多一条时序。
2. **`_sum / _count` 给平均值**，对 SLO 没用但对成本有用——`rate(vllm:request_generation_tokens_sum[1h]) / rate(vllm:request_generation_tokens_count[1h])` 是平均输出长度。
3. **`engine` 标签在单引擎时恒为 `0`**，聚合时记得 `sum by (model_name)`。

训练框架没有统一的指标规范。平台侧的做法是**把训练进程当黑盒，只约定一组它必须暴露的指标名**，由训练脚本用 `prometheus_client` 暴露，或写本地 JSONL 由节点上的 sidecar 转换。本篇练手项目约定的最小集合（名字是自定的，不是任何框架的原生名）：`train_step_seconds{job,rank}`（gauge，最近一步耗时）、`train_compute_seconds{job,rank}`（gauge，最近一步里不含通信等待的计算时间，用来找慢 rank）、`train_step_total{job,rank}`（counter）、`train_last_step_timestamp_seconds{job}`（hang 检测）、`train_loss{job}`、`train_tokens_per_second{job}`、`train_ckpt_seconds{job,phase}`（save / load）。第五章据此讲训练侧的可观测。

### 6. 请求层：EPP 与网关

请求层的指标出自 Endpoint Picker。llm-d-router v1.1.0 的 `pkg/epp/metrics/llm_d_router_metrics.go` 以 `llm_d_epp` 为 Subsystem 定义了一组带租户维度的指标：`llm_d_epp_request_total`、`llm_d_epp_request_error_total`、`llm_d_epp_request_duration_seconds`、`llm_d_epp_request_input_tokens`、`llm_d_epp_request_output_tokens`、`llm_d_epp_request_cached_tokens`、`llm_d_epp_request_ttft_seconds`、`llm_d_epp_request_streaming_tpot_seconds`、`llm_d_epp_request_streaming_itl_seconds`，标签为 `model_name`、`target_model_name`、`fairness_id`、`priority`、`api_surface`（请求走的是哪种 API；部分指标再加 `streaming`）。`fairness_id` 来自请求头 `x-llm-d-inference-fairness-id`（`pkg/epp/metadata/consts.go` 的 `FlowFairnessIDKey`；别名 `x-gateway-inference-fairness-id` 也接受，标为 deprecated），是[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)多租户里的租户标识——**按租户计 token 的数据源就是 `llm_d_epp_request_input_tokens_sum` 与 `llm_d_epp_request_output_tokens_sum` 按 `fairness_id` 求和**。池级视图是 `llm_d_epp_average_kv_cache_utilization`、`llm_d_epp_average_queue_size`、`llm_d_epp_average_running_requests`、`llm_d_epp_ready_endpoints`，它们是 EPP 从各副本的 `vllm:*` 拉来再聚合的，是引擎层指标在请求层的投影。

网关（Envoy / Istio / kgateway）自身的访问日志与 `envoy_cluster_upstream_rq_*` 一类指标补充了 EPP 看不到的部分：被限流拒绝的请求（[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)的配额）不会到 EPP，只在网关有记录；流式响应中途断开的请求，EPP 记录的 `output_tokens` 是断开前已生成的数。**租户账单以网关侧为准、引擎侧为对账**：两边的 token 总数差不应超过几个百分点，差得多说明有请求绕过网关直连了引擎——这本身就是一个要告警的事。

## 三、三个数字：分配率、使用率、有效利用率

### 1. 定义

| 数字 | 定义 | 视角 |
|---|---|---|
| 分配率 A | 已分配的 GPU 数 / 集群可分配的 GPU 数 | 调度视角："给出去了多少" |
| 使用率 U | 已分配 GPU 上 `SM_UTIL_RATIO` 的平均 | 引擎视角："给出去的算得多满" |
| 有效利用率 E | 全部 GPU 上 `SM_UTIL_RATIO` 的平均 ≈ A × U | 平台视角："买来的算了多少" |

Table: 分配率、利用率与效率的定义

`E ≈ A × U` 不只是代数：把横轴画成卡的份额、纵轴画成已分配卡上"在算"的时间份额，E 就是一块矩形的面积，两段差距是围着它的两块空白（数字用开篇的 85% / 35%）：

![E ≈ A × U：矩形面积与两块空白](/img/in-post/ai-platform-observability-cost-and-finops-allocation-area.svg)

三个数都按时间平均（一天、一月），也都可以按 namespace、队列、团队切分。它们之间的两段差距是平台可改进空间的两个部分：`1 − A` 是**没给出去的**（碎片、预留、隔离的坏节点、配额设置过紧），`A − E = A(1 − U)` 是**给出去了但没算的**（排队占位、通信等待、低峰空转、开发环境挂着）。开篇的 85% 与 35% 就是 A 与 E；由此 U = 35 / 85 ≈ 41%，第十章把 `A − E = 50` 个点分解到原因。

### 2. PromQL

分配率有两种算法。基于 kube-state-metrics（要求 Pod 处于 Running）：

```text title="分配率：基于 kube-state-metrics 的 PromQL"
platform:gpu_allocated:count =
  sum(
    kube_pod_container_resource_requests{resource="nvidia_com_gpu"}
    * on (namespace, pod) group_left ()
    (kube_pod_status_phase{phase="Running"} == 1)
  )
platform:gpu_allocatable:count = sum(kube_node_status_allocatable{resource="nvidia_com_gpu"})
platform:gpu_allocated_ratio   = platform:gpu_allocated:count / platform:gpu_allocatable:count
```

基于 DCGM 的 Pod 映射（不依赖 kube-state-metrics，MIG 下按实例计）。数的是 `FB_USED_BYTES`，因为它是实例级字段，整卡和 MIG 实例都恰好一条；换成 `GPU_UTIL_RATIO`，切成 7 份的卡只剩一条、还不带 `pod`：

```text title="分配率：基于 DCGM Pod 映射的 PromQL"
platform:gpu_allocated_ratio:dcgm =
  count(DCGM_FI_DEV_FB_USED_BYTES{pod!=""}) / count(DCGM_FI_DEV_FB_USED_BYTES)
```

后者的逻辑是"一张卡的指标带了 `pod` 标签就是分配了"。两者的差在启动阶段：前者只数 `Running` 的 Pod；后者来自 kubelet 的设备分配记录，Pod 一被节点接收就占了卡，拉镜像、跑 init 容器时 phase 还是 `Pending`，也算在内。所以后者减前者，就是**已经占了卡、还没跑起来的 Pod**。整卡与 MIG 混布时，这个比值把一个 `1g` 实例和一张整卡都算一份，要按算力折算就先乘 profile 的份额再求和。使用率与有效利用率：

```text title="使用率与有效利用率的 PromQL"
platform:gpu_sm_util:avg_allocated = avg(DCGM_FI_PROF_SM_UTIL_RATIO{pod!=""})   # U
platform:gpu_sm_util:avg_all       = avg(DCGM_FI_PROF_SM_UTIL_RATIO)             # E
```

按团队切分，在 `avg by (team)` 或 `count by (namespace)` 上做同样的事；按队列切分，要把 Pod 的 `kueue.x-k8s.io/queue-name` label（Kueue 用它把 Job 送进 `LocalQueue`）放进 DCGM Exporter 的 `pod_labels.allow`，它会以 `kueue_x_k8s_io_queue_name` 的名字出现在 DCGM 指标上。第十二章的 `prometheus-rules.yaml` 把这些做成 recording rules，`grafana-dashboard.json` 把 A、U、E 三条线画在同一张图上。

### 3. 差距的含义

三个数在一天里的形状比它们的均值更有信息：

- **A 高而平、E 有明显日夜周期**：推理服务按峰值常驻，低峰空转——[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)的扩缩容与缩零，或[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)的切分把低峰的卡让出来。
- **A 有阶梯、每个阶梯的前几分钟 E 为零**：训练任务启动期（拉镜像、加载 checkpoint、rendezvous）——[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的镜像体积与[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的 checkpoint 读吞吐。
- **A 长期 100%、`kueue_pending_workloads` 不为零、E 在 40% 附近**：卡是满的但算得不满，配额把任务挡在外面而里面的任务在等通信——[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的配额与[《RDMA 进容器》](/rdma-networking-in-containers.html)的网络，两边都有事做。
- **某些 namespace 的 A 全天不变、E 接近零**：开发环境与 notebook 占着卡——[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)的时间片，或[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的配额与超时回收。
- **U 在某个 job 上显著低于同类 job**：straggler 或数据管线——第五章。

三个数字是**诊断的入口而不是结论**：每一种形状指向一个章节，进了那一章才有具体的机制可调。

## 四、指标管线

### 1. 采集、联邦与 agent 模式

一个 64 卡的集群，DCGM Exporter 默认每 30 秒（配置里的 `metrics[].every`）暴露每张卡二三十个字段，加上每个 vLLM 副本上百条时序（直方图每个桶一条）、kube-state-metrics 与 Kueue，总量在几万条时序的量级，单个 Prometheus 轻松承受。规模上去以后（几百节点、几千副本）两条路：**联邦**——每个集群或每个区一个 Prometheus，中心 Prometheus 通过 `/federate` 只拉聚合过的 recording rules（三个数字、按团队的 GPU 小时），原始时序留在边缘；**agent 模式**——边缘 Prometheus 以 `--agent` 运行，不存储、只抓取并通过 remote write 推到中心的长期存储（Thanos、Mimir、VictoriaMetrics 一类）。成本核算需要**至少 13 个月**的保留期（同比对账），这是长期存储的理由；而告警只需要几小时的窗口，放在边缘就近评估。

![采集器的位置：一台 GPU 节点内、集群级组件、Prometheus agent 与中心存储](/img/in-post/ai-platform-observability-cost-and-finops-collector-locations.svg)

**说明**：

- **①** 是 Prometheus 主动去抓。被抓的端点分在三处：Pod 里（vLLM、训练进程）、每台 GPU 节点上（DCGM Exporter 的 `:9400/metrics`、kubelet 的 cAdvisor）、集群级组件上（kube-state-metrics、Kueue 控制器、EPP）。
- **②** 和 **③** 都发生在节点内部。DCGM Exporter 一边读驱动与硬件计数器，一边向 kubelet 的 pod-resources socket 查每张卡分给了哪个 Pod；这个 socket 只在节点本地能访问，所以硬件指标的 `pod` 标签必须在节点内补上，出了节点就补不了。
- **④** 是 agent 模式的写法：集群内只抓不存，13 个月的保留期、成本引擎和看板的查询都落在中心存储上。

Prometheus 的 ServiceMonitor（dcgm-exporter Helm 的 `serviceMonitor.enabled`、`interval`、`relabelings`）是接入点。一个常用的 relabel：把 `__meta_kubernetes_pod_node_name` 写进 `nodename`，这样 DCGM 的 `hostname` 与 kube-state-metrics 的 `node` 能 join。

### 2. 高基数

时序数 = 指标数 × 标签值组合数。AI 负载在三处容易失控：

- **Pod label 全量进 DCGM 指标**。Pod 上常有十几个 label（`app`、`pod-template-hash`、`controller-revision-hash`、`batch.kubernetes.io/job-name`……），其中 `pod-template-hash` 与 `job-name` 每次部署都变。把 `pod_labels.allow` 写成 `".*"`，每张卡每次调度到新 Pod 就产生一组新时序，旧的变成"陈旧但仍在索引里"的时序。**只放分摊需要的 label**（`team`、`project`、`kueue.x-k8s.io/queue-name`），`pod` 本身已经是唯一标识，不需要更多。
- **请求级标签**。给 `llm_d_epp_request_total` 加 `request_id`、`user_id` 或完整的 `model` 字符串，每个请求一条时序，时序库在小时级内被撑爆。llm-d-router v1.1.0 对此有内建的保护：`model_name` 与 `fairness_id` 各自最多记 1000 个不同的值（`pkg/epp/metrics/cardinality.go` 的 `maxModelLabelValues`、`pkg/common/observability/metrics/cardinality.go` 的 `DefaultFairnessIDLabelLimit`），超过的统一折叠为 `other`。租户这一侧的上限可以用 `--fairness-id-metric-label-limit` 调，每折叠一次 `llm_d_epp_fairness_id_overflow_total` 加一。这意味着**租户数超过 1000 时账单里会出现一个 `other`**——做多租户计费的平台要么把租户 ID 映射到更粗的计费单元，要么把按租户计费移到日志管线（第 4 节）；对 `llm_d_epp_fairness_id_overflow_total` 配一条大于 0 的告警，就不必等到对账才发现。

> [!NOTE] Java 经验参照：指标加个 label 几乎是免费的
>
> Micrometer 里给一个计数器多挂一个 tag，成本通常忽略不计：tag 的取值是有限的几个枚举，多一维就多几条时序。这一层的 label 取值不是枚举，是**每次部署、每次调度都在变的字符串**：`pod-template-hash`、`batch.kubernetes.io/job-name` 每次发布一换，每张卡每换一个 Pod 就是一组新时序；`model_name` 和 `fairness_id` 的取值是租户数。
>
> 所以这里加 label 之前要先问一句"它一个月会出现多少个不同的值"。超过上限还有一个后果是别处没有的：**指标库不会崩，账单会出错**——超限的值被折叠成 `other`，总数仍然对得上，只是多出一笔没人认领的成本。

- **每 rank 的训练指标**。每 rank 十几个指标是可以接受的：32 个 rank 是几百条，1024 个 rank 也只有一两万条，但如果再乘上 `step` 作为标签就不行——step 是值不是标签，这是 Prometheus 与 TensorBoard 的分工边界。

一个经验的阈值：单个 Prometheus 的活跃时序控制在几百万以内；每加一个标签之前，先算它的取值个数。

### 3. OpenTelemetry：把一个请求串起来

指标回答"总体怎样"，trace 回答"这一个请求为什么慢"。一个推理请求的路径是网关（Envoy）→ `ext_proc` 调 EPP → EPP 选副本 → Envoy 转发到引擎 → 引擎排队、prefill、decode、流式返回。每一跳都可能是延迟的来源：网关限流排队、EPP 的调度插件耗时（`llm_d_epp_plugin_duration_seconds{extension_point,plugin_type,plugin_name}` 与 `llm_d_epp_scheduler_e2e_duration_seconds` 是它的指标面）、引擎的 `request_queue_time_seconds`。把它们对齐需要一个跨进程的 trace context：Envoy 与 EPP 支持 W3C `traceparent` 头的传播，vLLM 用 `--otlp-traces-endpoint` 打开 OpenTelemetry 导出。OpenTelemetry Collector 收三方的 span，送到 Tempo / Jaeger 一类后端，一个请求的瓦片图上就能看到三跳各占多少。

```mermaid
%% 图：一个推理请求的三跳：traceparent 把 Envoy、EPP、vLLM 的 span 串起来，每一段由哪个指标量
sequenceDiagram
    participant C as 客户端
    participant E as Envoy（网关）
    participant P as EPP（llm-d-router）
    participant V as vLLM 副本
    C->>E: POST /v1/chat/completions
    Note over E: 生成或沿用 traceparent
    E->>P: ext_proc：请求头与请求体，带 traceparent
    Note over P: filter → scorer → picker<br/>整次调度：llm_d_epp_scheduler_e2e_duration_seconds<br/>每个插件：llm_d_epp_plugin_duration_seconds
    P-->>E: 选中的副本地址
    E->>V: 转发，带 traceparent
    Note over V: 排队：vllm:request_queue_time_seconds<br/>prefill：vllm:request_prefill_time_seconds
    V-->>E: 第一个 token
    Note over V: TTFT：vllm:time_to_first_token_seconds<br/>从请求到达引擎算起，含排队与 prefill
    Note over V: decode：vllm:request_decode_time_seconds<br/>逐 token 间隔：vllm:inter_token_latency_seconds
    V-->>E: 流式返回其余 token
    E-->>C: 流式返回
    Note over V: 引擎内端到端：vllm:e2e_request_latency_seconds
```

**说明**：

- 三方各自导出 span，靠同一个 `traceparent` 在 Collector 里拼成一棵树；指标只给每一段的分布，trace 给出某一个请求在哪一段慢。
- vLLM 的几个时间都从请求到达引擎算起，不含网关与 EPP 那两跳；网关侧的总耗时要看 Envoy 的访问日志或它自己的 span。
- EPP 的两个指标量的是「选副本花了多久」，不是请求在池里排队的时间；flow control 排队见[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)。

trace 的采样率要低（1%–5%）——每个请求一个 span 树的存储成本远高于指标；但**慢请求要全采**：tail-based sampling 在 Collector 里按"端到端超过 SLO"的条件保留。trace 与指标的关系是：指标发现 TTFT p95 越线 → trace 找到越线请求都卡在哪一跳 → 回到那一跳的指标看原因。

### 4. 日志：NCCL 与 XID 的告警

两类故障只在日志里出现，指标是它们的滞后信号。

**XID** 是驱动报告的 GPU 错误码，权威来源是内核日志（`dmesg` / `journalctl -k` 里的 `NVRM: Xid (PCI:…): 79, …`）。DCGM 的 `DCGM_FI_DEV_XID_ERROR` 的值是最近一次 XID 的编号，不是发生了几次。用它触发告警够用，但不能写成 `> 0` 就 page：程序写越界也会报 XID，要先把只需记录的编号排除掉。用它复盘不够，因为前面的编号会被后面的覆盖。做法是节点上一个日志采集器（Fluent Bit、Vector、OTel Collector 的 filelog receiver）对 `NVRM: Xid` 做正则匹配，产出一条带 `node`、`pci_bus_id`、`xid` 的事件；再由 Alertmanager 或一个小控制器执行**隔离动作**——给节点打 `cordon`，不再放新 Pod 上去，让正在跑的 gang 任务按[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的 checkpoint 恢复路径重启到别的节点。XID 的不同码含义不同（以 NVIDIA 文档为准），要在告警规则里分级（完整的对照表见[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)）：

- **page 并隔离**：79（GPU 掉线）、48 / 64 / 95（无法纠正的显存错误、行重映射失败）；没有列进「只记录」的编号也先 page，由人判断。
- **只记录，方便时重置 GPU**：63（登记了一次行重映射）、94（显存错误，影响限制在一个程序内）。
- **只记录**：13 / 31 / 43（多为程序错误）。同一张卡上反复出现，再怀疑硬件。

第十二章的告警规则按这个分级写。

**NCCL** 的错误在训练进程的 stderr 里：`NCCL WARN` 后接 `Cuda failure` / `unhandled system error` / `Socket ... connect failed`，以及 PyTorch watchdog 的 `Watchdog caught collective operation timeout`。它们在指标上表现为 `train_last_step_timestamp_seconds` 停止前进（hang）或任务重启计数增加，但日志里的那行才说明**哪个 rank、哪条链路**。采集方式同上，正则匹配 `NCCL WARN` 与 `Watchdog caught`，标签带 `job`、`pod`（即 rank 的位置），告警按 job 聚合抑制——一次 hang 会让全部 rank 同时报超时，不要发 32 条。

日志管线还承担**按租户的精确计费**。当租户数超过 EPP 指标的基数上限、或者需要按请求逐条对账时，网关的访问日志（每请求一行，含租户、模型、输入 / 输出 token 数、状态、耗时）进对象存储，成本核算从日志聚合而不是从 Prometheus 拉。指标算趟数，日志算账。

## 五、训练任务的可观测

### 1. 任务级的 GPU 时间线

训练任务是一组 Pod，平台看它的第一张图是**这个 job 的全部卡在时间轴上的 `SM_UTIL_RATIO` / `TENSOR_UTIL_RATIO` 热力图**：横轴时间、纵轴 rank（或 `pod` + `gpu`），颜色是活跃度。用 `job` label（Kubeflow Trainer 的 `TrainJob` 会给 Pod 打 `jobset.sigs.k8s.io/jobset-name` 一类的 label，进 DCGM 的 allowlist）过滤 DCGM 指标即可。它一眼能看出四种形态：

| 形态 | 含义 | 对应 |
|---|---|---|
| 全体在启动后 N 分钟才亮 | 拉镜像 · 加载 checkpoint · rendezvous | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)镜像体积；[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)存储读吞吐 |
| 全体周期性同时变暗数十秒 | checkpoint 写入（同步保存） | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的异步 checkpoint |
| 一两行持续比其他行暗 | 有 rank 在拖：它的 GPU 常在等数据或 CPU，其余 rank 在等它。如果是降频造成的慢，它会一直在算，反而比其他行亮 | 数据读取、CPU 争用、该节点的链路；是不是它，用第 2 节的计算时间确认 |
| 全体亮度均匀但只有 40% | 通信 / 计算比高，或 kernel 小 | 引擎内部（并行策略 / 批大小），平台层只能提供 RDMA |

Table: 任务级 GPU 时间线的几种形态

![任务级 GPU 时间线的四种形态：rank × 时间的 SM_UTIL_RATIO 热力图示意](/img/in-post/ai-platform-observability-cost-and-finops-timeline-shapes.svg)

**说明**：

- 横向看一行是一个 rank 的一生，纵向看一列是同一时刻全体 rank：前三种形态是「列」或「行」上的异常，第四种是整张图一样亮但亮度不够。
- 竖条是全体同时停，原因在共享的东西上（存储、启动）；横条是一个 rank 拖住全体，原因在那一个节点上。图里画的是「等数据」的那种，偏暗；降频的 rank 偏亮。
- 第四种平台能做的只有确认 RDMA 生效，剩下的是并行策略与批大小，归引擎。

这张图的价值是把"任务 MFU 只有 30%"从一个数字变成一种形状；形状决定该找平台还是找算法。

### 2. 每 rank 的计算时间

同步训练里，每一步都要等最慢的 rank。所以 rank 17 一慢，**所有 rank 的 step 时间会一起变长**，看 `train_step_seconds` 只知道任务变慢了，看不出是谁。要比的是不含通信等待的那一段：

| | 自己计算 | 等其他 rank | 这一步合计 |
|---|---|---|---|
| rank 17 | 5.7 秒 | 0.3 秒 | 6.0 秒 |
| 其余 rank | 4.5 秒 | 1.5 秒 | 6.0 秒 |

Table: 一个慢 rank 的一步（假设的数字）：step 时间相同，计算时间才分得出来

训练进程按第二章第 5 节的约定暴露 `train_compute_seconds{job,rank}`，两条查询就够了：

```text title="找慢 rank 的 PromQL"
# 有没有 rank 在拖：最慢的比中位数高 20% 以上
max(train_compute_seconds{job="x"}) / quantile(0.5, train_compute_seconds{job="x"}) > 1.2
# 是谁
topk(3, train_compute_seconds{job="x"})
```

计时要等 GPU 真正做完：用 CUDA event 记时间，或者在通信之前同步一次，否则量到的只是提交 kernel 的时间。框架把通信和反向叠在一起、拆不出计算时间时，反过来看等待时间：**等得最少的那个 rank，就是别人在等的那个**。

找到 rank 以后，再用 `rank → pod → hostname / gpu` 的映射（DCGM 的 `pod` 标签反查）落到具体的卡，看它的 `DCGM_FI_DEV_SM_CLOCK_HERTZ`（降频）、`DCGM_FI_DEV_PCIE_REPLAY_TOTAL`（PCIe 重放）、`DCGM_FI_DEV_XID_ERROR`。平台侧的原因多半是这三个之一，或者是该节点的 RDMA 网卡（[《RDMA 进容器》](/rdma-networking-in-containers.html)的 IB 计数器，不在 DCGM 里）。

平台不解释每个 rank 的计算为什么要 4.5 秒，那是引擎内部；平台负责的是「为什么 rank 17 要 5.7 秒，而其他是 4.5 秒」。

### 3. checkpoint 耗时与通信 / 计算比

`train_ckpt_seconds{job,phase="save"}` 每次保存记一个值，与[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的算术对照：70B 模型约 1 TB 的状态、要求 1 分钟写完，对应约 17 GB/s 的聚合写带宽；如果实测是 4 分钟，要么存储带宽不够，要么没做分布式 / 异步保存。它在 GPU 时间线上就是"全体周期性变暗"的那些竖条，宽度乘以频率乘以卡数就是 checkpoint 的 GPU 小时成本（第七章）。

通信 / 计算比平台层没有直接指标——NCCL kernel 与计算 kernel 都计入 `SM_UTIL_RATIO`，只是通信 kernel 小、等对端时只占少数 SM，数值低但不为零，单看 `SM_UTIL_RATIO` 分不出两者。间接的办法有两个：`DCGM_FI_PROF_TENSOR_UTIL_RATIO` 与 `SM_UTIL_RATIO` 的比值（通信 kernel 不用 Tensor core，比值越低通信占比越高）；`DCGM_FI_DEV_NVLINK_THROUGHPUT_BYTES_PER_SECOND` 与 `DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND` 的流量形状（通信阶段有流量、计算阶段没有）。精确的分解要靠训练框架的 timer 输出——那是引擎侧的事，平台只要求它把"通信等待时间占比"作为一个指标暴露出来（约定名 `train_comm_wait_ratio{job}`），然后在第十章的分解表里用它。

### 4. 引擎作为黑盒的边界

平台对训练任务的可观测到此为止：硬件层全采、Pod 层全采、引擎层只采**约定的最小指标集**。不去解析训练框架的日志格式、不去读 TensorBoard 的事件文件、不去猜并行策略。原因是训练框架多、版本变化快、每个团队的脚本都不同；平台若依赖它们的内部格式，每次框架升级都要跟着改。约定一个指标接口（名字、标签、语义）并写进任务提交的规范里，是平台与引擎之间正确的边界——这也是[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)"引擎的需求清单"反过来的那一面：平台对引擎的需求清单。

## 六、推理服务的 SLO 与容量

### 1. TTFT、TPOT 与 goodput

推理服务的 SLO 由两个分位数定义：TTFT p95 ≤ X（用户看到第一个字要多久）、TPOT p95 ≤ Y（之后每个字的间隔）。两者对资源的要求相反：TTFT 由 prefill 决定，是 compute-bound，要 Tensor core；TPOT 由 decode 决定，是 memory-bound，要 HBM 带宽；批大小增大让 TPOT 变差但吞吐变好。**goodput** 是单位时间内**同时满足两个 SLO** 的请求数——它才是容量的度量，吞吐（token/s）不是。一个把批大小推到极限的副本吞吐最高，但 TPOT 越线，goodput 反而可能低于批小一点的配置。

从 vLLM 指标算 goodput 没有直接的办法（引擎不知道 SLO），有两条近似：一是用 `vllm:e2e_request_latency_seconds_bucket{le="X"}` 的计数除以 `_count`，得到"端到端在 X 秒内完成"的比例，乘以 `rate(vllm:request_success_total)` 得到近似 goodput；二是在 EPP 或网关侧按请求判定——llm-d-router 的 `llm_d_epp_request_ttft_seconds` 与 `llm_d_epp_request_streaming_tpot_seconds` 两个直方图带 `fairness_id`，可以按租户分别算 TTFT 和 TPOT 的达成率。两个独立的直方图算不出「同一个请求两项都达标」的比例，要准确的 goodput，得在网关的访问日志里逐请求判定。请求还可以用 `x-llm-d-slo-ttft-ms` 头（`TTFTSLOHeaderKey`）自带 SLO。以 EPP 侧为准，因为它从收到请求算起，包含了排队与路由的时间，比引擎侧更接近用户看到的延迟；客户端到网关这一段仍不在内。

### 2. 每副本的饱和点

一个副本的负载—延迟曲线有一个拐点：在拐点之前加请求，TTFT 与 TPOT 几乎不变、吞吐线性上升；过了拐点，`vllm:num_requests_waiting` 开始非零、`vllm:kv_cache_usage_perc` 接近 1、TTFT 陡增。**饱和点就是拐点处的并发数或 token/s**，它是这个模型、这种硬件、这组引擎参数下的常数，用压测测一次，之后用来做两件事：

- **扩缩容阈值**（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)）：让 KEDA 按 `vllm:num_requests_running`（长上下文流量再挂 `kv_cache_usage_perc`）扩容，`vllm:num_requests_waiting` 只做兜底；每副本阈值由副本就绪时间内的并发涨幅倒推，例中纯反应式平时 3 个副本、阈值取饱和点 64 的 64%（41），有定时触发时抬到约九成（56）；
- **容量规划**：需要的副本数 = 峰值 goodput 需求 / 单副本饱和点 goodput，向上取整再加冗余。

饱和点随三件事变：量化（FP8 权重占的显存少，留给 KV cache 的空间更多，饱和点更高）、PD 分离（prefill 与 decode 各自的饱和点独立，第八章）、prefix cache 命中率（`vllm:prefix_cache_hits_total / queries_total` 高时 prefill 负担轻）。任何一项变了都要重测。换模型版本时，饱和点即使没变，回答变长也会让需要的副本变多，算法见[《评测与发布》](/model-evaluation-and-release.html)的「新版本要多少卡」一章。

### 3. 从 SLO 反推容量

把上面两节合起来就是容量规划的算术。以[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)核心问题的 70B / TP=4 服务为例（数字是假设）：单副本饱和点是 64 个在途请求（TPOT p95 触到 SLO 时的并发），晚高峰并发 350 → ceil(350 / 64) = 6 副本 → 24 张卡；平时并发 100 → 2 副本 → 8 张卡。差额 16 张卡 × 每天约 20.5 小时的非高峰时段 ≈ 329 GPU 小时/天，这就是缩容能省的钱（第七章第 4 节）；而每次扩容要 8 分钟，其间新增流量会越线——所以要提前 12 分钟触发；提前的代价是从 19:49 起 6 个副本就占着卡，而需要的副本数要到 20:35 才涨到 6，约 8 GPU 小时/天。SLO、饱和点、扩容时间、单价四个数决定了扩缩容参数，没有一个是拍脑袋的。

## 七、成本模型

### 1. 基础公式

$$
\text{GPU 成本} = \sum_{\text{卡},\ \text{时间}} \text{单价}(\text{卡型},\ \text{计费方式}) \times \text{分配时长}
$$

分配时长按 Pod 的 `requests` 与生命周期算，不按使用率算——**一张卡分给了你就是你的成本，不管你算了没算**。这是 FinOps 里最重要的一条约定，因为只有这样闲置才会出现在某个团队的账上、才有人去处理它；按使用率计费会让闲置成为"公共成本"，没人负责。使用率作为第二列展示（"你花了 1000 GPU 小时，平均 SM_UTIL_RATIO 30%"），用来施加压力，不用来定价。

单价是分层的：整卡按卡型（H100 / A100 / L4）每小时一个价；MIG 实例按 profile 折算（`1g.10gb` 大约是整卡的 1/7，是否严格按比例由平台决定）；HAMi 的显存 / 算力份额按比例；节点级的 CPU、内存、本地盘要么摊进 GPU 单价，要么单列。计费方式（按需 / 预留 / 自建折旧）让同一种卡有几个价——OpenCost 的定价模型里 `GPU` 与 `SpotGPU` 是两个键（`pkg/cloud/models/models.go` 的 `CustomPricing`），自建集群按折旧摊到小时。

### 2. 分摊维度

成本要能按团队、项目、模型、环境切分，维度来自 K8s 对象：

| 维度 | 来源 | 说明 |
|---|---|---|
| namespace | Pod 所在的 namespace | 最粗但最可靠；很多平台一个团队一个 namespace |
| Pod label | `team` / `project` / `cost-center` 一类的 label | 要进 DCGM Exporter 的 `pod_labels.allow` 与 `kube_pod_labels` |
| 队列 | `kueue.x-k8s.io/queue-name` label；Volcano 的 queue | 训练侧的天然维度；配额与账单用同一个键 |
| 模型 | vLLM 的 `model_name`；InferencePool 名 | 推理侧的天然维度；同一模型多版本时加 `target_model_name` |
| 租户 | EPP 的 `fairness_id` | 请求层；只有 token 数，没有 GPU 小时——要靠第八章的换算 |

Table: 成本分摊的维度

一条卡的 GPU 小时先按 `pod` 归到 Pod，再按 Pod 的 label 归到团队；一个推理副本的 GPU 小时归到模型，再按该模型各租户的 token 占比**二次分摊**到租户。共享成本（DCGM Exporter、Prometheus、网关自己占的资源）按各团队 GPU 小时的比例分摊，或者作为平台成本单列——OpenCost 的 `SharedCost` / `shareIdle` 参数就是这两种选择。整条分摊链路如下，实线是钱的归属，虚线是两种可选的"摊回去"：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 270}}}%%
%% 图：GPU 成本的分摊链路：资产成本分成已分配与未分配，已分配按 Pod label 归到团队或模型，模型再按 token 占比二次分摊到租户
flowchart TB
    ASSET["<b>资产成本</b><br/>• 全部 GPU 小时 × 单价<br/>• 64 卡 × 720 h<br/>• 按卡型 / MIG profile 取价"]
    ASSET --> ALLOC["<b>已分配：带 pod 标签</b><br/>• 按 UUID + pod 积分<br/>• 得到每段分配的 GPU 小时"]
    ASSET --> UNALLOC["<b>未分配：pod 标签为空</b><br/>• 1 − A<br/>• 碎片、坏节点、配额过紧"]
    UNALLOC --> IDLE["<b>平台闲置成本</b><br/>• OpenCost 的 gpuIdleCost<br/>• 可用 shareIdle 摊给各团队"]
    ALLOC --> TRAINPOD["<b>训练 Pod</b><br/>• label: team<br/>• label: kueue queue-name"]
    ALLOC --> SERVEPOD["<b>推理副本 Pod</b><br/>• label: app<br/>• label: model_name"]
    ALLOC --> SHAREDPOD["<b>平台自身的 GPU Pod</b><br/>• 不一定有"]
    TRAINPOD --> TEAM["<b>团队 / 队列账单</b><br/>• 按分配计费<br/>• 闲置 (1 − U) 只作展示列"]
    SERVEPOD --> MODEL["<b>模型账单</b><br/>• 由 GPU 小时算出<br/>• 每百万 token 成本（第八章）"]
    MODEL -->|"按 fairness_id 的<br/>token 占比二次分摊<br/>数据：EPP 或网关日志"| TENANT["<b>租户账单</b><br/>• 只有 token 数<br/>• 没有 GPU 小时"]
    SHAREDPOD --> SHARED["<b>共享成本 SharedCost</b><br/>• 按各团队 GPU 小时比例摊<br/>• 或者单列"]
    SHARED -.-> TEAM
    IDLE -.-> TEAM
    classDef money fill:#fff4e0,stroke:#c98a1a;
    classDef idle fill:#f3f3f3,stroke:#888,stroke-dasharray:4 2;
    class TEAM,MODEL,TENANT money;
    class UNALLOC,IDLE,SHARED idle;
```

### 3. OpenCost 的 GPU 支持

OpenCost v1.122.0 的分配模型（`core/pkg/opencost/allocation.go` 的 `Allocation`）对 GPU 有这几个字段：`GPUHours`、`GPUCost`、`GPUCostAdjustment`、`GPUCostIdle`，以及 `GPUAllocation` 结构（`GPUDevice`、`GPUModel`、`GPUUUID`、`IsGPUShared`、`GPUUsageAverage`、`GPURequestAverage`）。计算链路在 `pkg/costmodel/allocation_helpers.go`：

- **分配**：`applyGPUsAllocated` 用 kube-state-metrics 的 `kube_pod_container_resource_requests{resource="nvidia_com_gpu"}`（`modules/prometheus-source/pkg/prom/metricsquerier.go` 的 `queryFmtGPUsRequested`）或 OpenCost 自己导出的 `container_gpu_allocation`（`queryFmtGPUsAllocated`），`GPUHours = 请求数 × 小时`——注释写明"GPUHours reflects the full reserved GPU allocation (request × hours)"，即按分配不按使用；
- **定价**：`applyNodeCostPerGPUHr` 读 `node_gpu_hourly_cost{node,instance_type,provider_id}`（OpenCost 自己从云厂商定价 API 或 `configs/*.json` 的自定义价生成，`default.json` 里 `"GPU": "0.95"`），然后 `GPUCost = GPUHours × CostPerGPUHr`；
- **使用**：`applyGPUUsageAvg` / `applyGPUUsageMax` 从 `DCGM_FI_PROF_GR_ENGINE_ACTIVE{container!=""}` 按 `container, pod, namespace, pod_uid` 聚合（`queryFmtGPUsUsageAvg`），填进 `GPUUsageAverage`。这是 `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` 的旧名字，exporter 默认字段表不输出它，怎样供数见下文。结果按 `namespace` / `pod` 对到分配（`newResultPodKey`），所以依赖 Pod 映射；`pod_uid` 只是聚合维度之一，不开也能对上（内置 collector 数据源还会在 DCGM 样本缺 `pod_uid` 时按 `namespace` / `pod` 从集群缓存回填，`modules/collector-source/pkg/scrape/dcgm.go` 的 `podUIDEnricher`）；
- **共享**：`applyGPUUsageShared` 识别 `nvidia.com/gpu.shared` 资源名（GFD `renameByDefault=true` 时时间片副本的名字，[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）置 `IsGPUShared`；节点侧 `costmodel.go` 读 `nvidia.com/gpu.count` 标签与 `nvidia.com/gpu.shared` 容量区分物理卡数与副本数；
- **闲置**：`costmodel.go` 里 `gpuIdleCost = assetTotal.TotalGPUCost() − allocTotal.TotalGPUCost()`，即节点上 GPU 的总成本减去分配出去的，就是"没给出去"的那部分（`1 − A`）；分配出去但没算的那部分（`A(1 − U)`）不在 OpenCost 的闲置定义里，要用 `GPUUsageAverage` 自己算。

查询接口是 `/allocation/compute`（`pkg/costmodel/router.go`），参数 `window`、`aggregate`（支持 `namespace`、`label:team` 这样的形式，`core/pkg/opencost/allocationprops.go`）、`includeIdle`、`shareIdle`、`idleByNode`。它的**边界**有五条：

1. GPU 使用率用的是 `GR_ENGINE_UTIL_RATIO` 而非 `SM_UTIL_RATIO`。
2. MIG 实例按 `nvidia_com_mig_*` 资源名，不会被 `queryFmtGPUsRequested` 的过滤器（只认 `nvidia_com_gpu` 与 `nvidia.com/gpu`）匹配到，MIG 集群要么改资源名要么自己算。
3. 它按旧指标名查 DCGM：使用率查 `DCGM_FI_PROF_GR_ENGINE_ACTIVE`，设备信息查 `DCGM_FI_DEV_DEC_UTIL`。exporter 用默认字段表时两个都没有，`GPUUsageAverage` 就没有值。
4. 没有队列维度（它不认识 Kueue）。
5. token 成本只分到模型，没有租户。设 `INFERENCE_COST_ENABLED=true`（默认关闭）后，它按 Pod 的 `llm-d.ai/model` 标签把成本对到 vLLM 的 `model_name`，导出 `llm_cost_per_million_tokens` 等指标，区分输入和输出；但它不读 EPP 的 `fairness_id`，分不到租户。

第十二章的 `allocate.py` 补上使用率、队列和租户这三样，其余照搬 OpenCost 的思路。只要每个模型的 token 成本，直接开 OpenCost 的这个功能就行。

**给 OpenCost 供数**有两种办法，差别在谁管字段表：

| 办法 | 怎么做 | 对哪种数据源有效 |
|---|---|---|
| 在 exporter 的字段表里写旧名 | 把 `GR_ENGINE` 那一行的名字写成 `DCGM_FI_PROF_GR_ENGINE_ACTIVE`，并加一行 `DCGM_FI_DEV_DEC_UTIL` | Prometheus 与内置 collector 都有效 |
| 在 Prometheus 里用记录规则起别名 | `record: DCGM_FI_PROF_GR_ENGINE_ACTIVE`，`expr: DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO`；`DCGM_FI_DEV_DEC_UTIL` 同理，表达式再乘 100 | 只对 Prometheus 有效，内置 collector 直接抓 exporter，看不到记录规则 |

Table: 让 OpenCost 取到 GPU 使用率的两种办法

**说明**：

- 能改字段表就用第一种，第十二章的 `dcgm-values.yaml` 就是这样写的。`GR_ENGINE` 的新旧两名是同一个字段编号，只能写其中一个；`DEC_UTIL` 是两个编号，新旧可以都留。
- 写了旧名，自己的看板和规则也要按旧名查这一个指标。它的取值没有变，仍是 0–1。
- 字段表归别的团队管、改不动时用第二种。ServiceMonitor 的 `metricRelabelings` 不行：它只能改名，不能多复制一份，改完按新名查的看板就断了。

### 4. 三种隐性成本

账单上不会单列、但三个数字里能算出来的成本：

- **闲置成本**：`Σ 单价 × 分配时长 × (1 − SM_UTIL_RATIO)`，按团队算。它是 `A − E` 那 50 个点的货币化，第十章分解它。
- **排队成本**：任务等资源的时间不占 GPU，但占人的时间与项目进度。度量是排队的卡数对时间积分，用 `kueue_cluster_queue_resource_pending`；`kueue_admission_wait_time_seconds` 不带每个任务的卡数，只能看等了多久，算不出卡时。它与闲置成本是同一枚硬币的两面：闲置在 A 团队的卡，就是 B 团队在排的队。两者同时高，说明配额（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）切得不对或 cohort 借用没开。
- **冷启动成本**：推理副本从调度到就绪的时间里卡已分配但没服务；训练任务启动期同理。`(就绪时间 − 调度时间) × 卡数 × 单价 × 次数`。缩容到零省的是常驻成本，付的是每次冷启动——两者的比值决定该不该缩零（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)）。

把"按分配计费"与"闲置作展示列"放到开篇那个 64 卡集群的一个月账上，`allocate.py`（第十二章）输出的形状大致如下。**全部数字为假设**：单价取第八章的 2.5 美元/卡时，A = 85%、E = 35% 与第十章一致，四个团队的构成是编出来凑这两个数的：

| 归属 | 分配 GPU 小时 | 账单（按分配） | U（SM_UTIL_RATIO） | 忙的 GPU 小时 | 闲置成本（展示列，不计费） | 闲置主要去向（第十章） |
|---|---|---|---|---|---|---|
| team-a（训练） | 20,000 | $50,000 | 55% | 11,000 | $22,500 | 通信 / 数据等待、checkpoint 停顿、排队占位、测量上限 |
| serving（推理） | 12,000 | $30,000 | 30% | 3,600 | $21,000 | 低峰空转、扩容冷启动、decode 的测量上限 |
| dev（开发 / notebook） | 5,000 | $12,500 | 4% | 200 | $12,000 | 长期占用 |
| research-b（训练） | 2,168 | $5,420 | 60% | 1,301 | $2,168 | 通信等待 |
| **已分配合计** | 39,168（A = 85%） | $97,920 | 41% | 16,101 | $57,668（≈ 50 个点） | A − E |
| 未分配（碎片 · 坏节点 · 配额过紧） | 6,912（1 − A = 15%） | $17,280 | — | — | $17,280（15 个点） | 1 − A；OpenCost 的 gpuIdleCost |
| **集群合计** | 46,080（64 × 720 h） | $115,200 | E = 35% | 16,101 | $74,948（65 个点） | |

Table: 64 卡集群一个月的分配账单与闲置成本

**说明**：

1. 账单一列的合计是 97,920 而不是 115,200：未分配的 17,280 美元没有主，要么按 `shareIdle` 摊回各团队，要么作为平台成本单列——两种做法都会让某个人对这 15 个点负责。
2. 闲置成本一列合计 74,948 美元，是全部账单的 65%，正是 `1 − E`；其中 dev 的 12,000 美元几乎全是闲置，用 4% 的 U 对着 12,500 美元的账单，比任何说教都有效。
3. serving 一行还能往下算：12,000 GPU 小时是 3,000 个 TP=4 副本小时，若副本平均负载为满载的 40%（第八章的 $$U$$，注意它不是 `SM_UTIL_RATIO`），输出约 8,640 M token，每百万 token 3.47 美元——就是第八章算例里那个数。

![allocate.py 的输入记录与账单行的对应](/img/in-post/ai-platform-observability-cost-and-finops-allocate-records.svg)

**说明**：

- ① 和 ② 是两组时序，键都是 `(UUID, namespace, pod)`（MIG 实例再加 `GPU_I_ID`）：一张卡先后给两个 Pod 时是两条时序，各算各的那一段。① 的值是 1 或 0，积分得分配 GPU 小时；② 的值是 `SM_UTIL_RATIO`，积分得忙的 GPU 小时。
- 团队、队列这些归属维度是 ① 上的标签（`team`、`kueue_x_k8s_io_queue_name`），按标签求和就得到表里的一行；Pod 上没有这个 label，这段卡时就进 `unlabeled`。
- ③ 的单价按 ① 的 `modelName` 取，带 `GPU_I_PROFILE` 的 MIG 实例按 profile 取；账单 = 分配 GPU 小时 × 单价，与 ② 无关。
- ④ 是集群全部卡的卡时，减去已分配合计就是没有主的那 6,912 卡时。

## 八、每百万 token 的成本

### 1. 公式

推理的单位经济只有一个数：每百万输出 token 的成本。

$$
C_{1M} = \frac{P_{\text{GPU}} \times N_{\text{GPU}}}{T \times 3600 \times U} \times 10^{6}
$$

$$P_{\text{GPU}}$$ 是每卡每小时单价，$$N_{\text{GPU}}$$ 是一个副本的卡数，$$T$$ 是该副本满载时的输出吞吐（token/s），$$U$$ 是实际负载相对满载的比例（即副本的平均"忙"程度，不是 `SM_UTIL_RATIO`）。三个因子分别由采购（价）、引擎（吞吐）、平台（利用率）决定——**平台能动的只有 $$U$$**，但它常常是三个里最差的那个。

用第六章的算例（全部为假设）：H100 每卡每小时 2.5 美元，TP=4 的 70B 服务一个副本 10 美元/小时；满载输出吞吐 2,000 token/s（假设值，随模型、量化、批大小变化很大）；则满载时 $$C_{1M} = 10 / (2000 \times 3600) \times 10^6 \approx 1.39$$ 美元。$$U = 40\%$$（按峰值常驻、平均负载四成）时 $$C_{1M} \approx 3.47$$ 美元。**同一套硬件、同一个引擎，利用率从 100% 掉到 40%，每百万 token 贵 2.5 倍**。输入 token 通常另计一个更低的价（prefill 吞吐远高于 decode），公式同构。

### 2. 三个杠杆

- **量化**：FP8 / INT8 权重让同一张卡的权重占用减半、KV cache 空间增加、decode 的带宽需求下降，$$T$$ 上升（幅度以引擎实测为准，通常在 1.3–2 倍之间）；代价是一次精度评测和一次灰度（[《评测与发布》](/model-evaluation-and-release.html)）。$$C_{1M}$$ 按 $$T$$ 的倍数下降。
- **PD 分离**：prefill 与 decode 放在不同的 Pod 组（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)的 `DisaggregatedSet` 形态），各自按自己的饱和点扩缩。它不一定降低单副本的 $$T$$，但**把 goodput 提上去**——decode 不再被突发的长 prefill 打断，TPOT 稳定，同样的卡数能承诺更严的 SLO；也让两侧可以用不同的卡型（prefill 用算力强的、decode 用带宽大的），改变 $$P_{\text{GPU}}$$ 的构成。
- **批大小**：并发上限（vLLM 的 `--max-num-seqs`、`--max-num-batched-tokens`，以 v0.35.0 文档为准）越大 $$T$$ 越高，但 TPOT 随之上升；在 SLO 内取最大批就是第六章的饱和点。`vllm:iteration_tokens_total` 直方图显示实际每步的 token 数，与配置的上限比就知道批有没有填满——填不满是负载不够（$$U$$ 的问题），不是引擎的问题。

### 3. 与 API 定价的量级对比

把 $$C_{1M}$$ 与 API 厂商的每百万 token 报价放在一起，只能比**量级**：厂商报价里有毛利、有多租户的高利用率、有自研 kernel 与专用硬件，也有大量的免费额度与阶梯价；自建的数字里没有人力、没有机房、没有网络出口。一个粗略的判断标准（作为假设而非结论）：真实利用率是 $$U$$ 时，自建的成本是满载时的 $$1/U$$ 倍，所以满载时的 $$C_{1M}$$ 要低到 API 报价的 $$U$$ 倍以下才打平：利用率 40%–60%，就是低到报价的四到六成。这还没有算人力和机房。达不到这个差距，自建的理由要从数据合规、延迟、定制模型里找，不是成本。这个对比每季度做一次——API 价格在降，硬件价格也在降，结论会变。

## 九、FinOps 回路与容量规划

### 1. 成本回流到配置

FinOps 的"回路"指成本数据改变集群和服务的参数，而不是只出一张报表：

| 观察（第三、七章的数字） | 动作 | 改的是哪篇的机制 |
|---|---|---|
| 某 ClusterQueue 的 `resource_usage / nominal_quota` 长期 < 30%，且其他队列 `pending_workloads` 持续非零 | 缩它的 `nominalQuota`<br/>开 cohort 借用<br/>或把 `borrowingLimit` 放开 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：ClusterQueue 配额与 cohort |
| 某推理服务 `vllm:kv_cache_usage_perc` 的峰值长期 < 20%、`SM_UTIL_RATIO` < 25%（不能看 `FB_USED_BYTES`：vLLM 启动时就把剩余显存预留给 KV，它总是接近满） | 确认权重加所需的 KV 放得下后，迁到 MIG 3g.40gb 或 HAMi 按显存切；整卡让给训练 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：切分与隔离 |
| 某服务 E 有明显日夜周期、低峰 U < 15% | `minReplicaCount` 降到 1 或 0，缩零前算冷启动成本<br/>阈值定得过低的要调高：副本数 = 总量 / 阈值，往下调只会加副本 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)：扩缩容与冷启动 |
| 某 namespace 全天 A 不变、E ≈ 0 | 开发环境改时间片；notebook 加空闲超时回收 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)时间片；[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)配额与超时 |
| 训练 job 的 checkpoint 竖条宽度 × 频率 > 5% 时间 | 异步 checkpoint<br/>存储带宽扩容<br/>间隔拉长 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 某租户 token 占比高但 SLO 达成率低 | 提高该租户的 priority 或独立 InferencePool | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)：租户优先级与配额 |

Table: 成本回流到配置的观察与动作

每一行的左边是一条 recording rule 或一个看板面板，右边是一个 PR。回路的周期按月：月初出账单与分解表，月中改配置，月末看三个数字的变化。闭合起来是这样一个环——它与"出报表"的区别只在最后一条边：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：成本回流到配置的月度闭环：四层指标 → recording rules → 账单与分解表 → 对账 → 改配额、切分、扩缩容或采购
flowchart TB
    M["<b>四层指标</b><br/>• DCGM<br/>• kube-state-metrics<br/>• Kueue<br/>• vllm:*<br/>• llm_d_epp_*"]
    M --> R["<b>recording rules</b><br/>• A / U / E<br/>• 按团队 / 队列<br/>• TTFT p95<br/>• token 速率"]
    R --> BILL["<b>月初：账单 + 分解表</b><br/>• allocate.py / OpenCost：GPU 小时 × 单价<br/>• 按团队 / 模型 / 租户<br/>• 50 个点去了哪里"]
    BILL --> REVIEW["<b>月初：与各团队对账</b><br/>• 闲置列<br/>• 排队成本<br/>• 每百万 token 成本"]
    REVIEW --> KQ["<b>改配额（《AI 任务调度》）</b><br/>• ClusterQueue nominalQuota<br/>• cohort 借用"]
    REVIEW --> KS["<b>改切分（《GPU 共享与切分》）</b><br/>• MIG profile<br/>• HAMi 份额<br/>• 时间片"]
    REVIEW --> KA["<b>改扩缩容（《Serving 平台》）</b><br/>• KEDA 阈值<br/>• minReplica<br/>• 缩零"]
    REVIEW --> KP["<b>改采购</b><br/>• 分配卡数的 p5 → 预留<br/>• 峰值 − p5 → 按需"]
    KQ --> APPLY["月中：PR 合并生效"]
    KS --> APPLY
    KA --> APPLY
    KP --> APPLY
    APPLY --> CHECK["<b>月末：A / U / E 与 SLO 变了多少</b><br/>同一组 recording rules，同一张看板"]
    CHECK -->|"下一个月"| M
    classDef knob fill:#fff4e0,stroke:#c98a1a;
    class KQ,KS,KA,KP knob;
```

### 2. 容量规划

采购或预留的决策来自历史负载曲线的三个统计量：**分配卡数的 p5**（95% 的时间里，分配出去的卡都不少于这个数——这是"基础容量"，适合预留 / 自建）、**峰值与 p5 的差**（突发部分，适合按需。在两者之间取多少，再按预留和按需的差价定）、**`kueue_pending_workloads` 的积分**（被压抑的需求——容量不够时排队会把真实需求藏起来，规划时要把它加回去）。

训练与推理的错峰是 GPU 平台特有的机会：推理的低峰（夜间）正是训练可以借卡的时段。Kueue 的 cohort 借用与抢占（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）能把推理队列夜间释放的配额借给训练队列，前提是训练任务能被抢占并从 checkpoint 恢复（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)），且推理的扩缩容真的在夜间缩了副本（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)）。做到这一步，E 的日夜周期会被填平，A 与 E 的差距缩小——这是调度、checkpoint 和扩缩容三处的机制都到位后才能出现的形状。

## 十、核心问题：50 个百分点去了哪里

回到开篇的问题：64 卡、A = 85%、E = 35%。15 个点没分配出去（`1 − A`），50 个点分配了但没算（`A − E`）。下面的分解是**一种典型的构成**，每个团队的比例不同，但每一项都有一个可以测量的指标——分解的意义在于每一项都能被单独观察、单独归到一篇：

| 去向 | 典型占比 | 怎么测（Prometheus） | 对应篇 / 机制 |
|---|---|---|---|
| **A − E = 50 个点（分配了但没算）** |  |  |  |
| 推理低峰空转 | ~15 | 推理 namespace 的 (A − E) 在夜间 / 周末的积分；`vllm:num_requests_running` 接近 0 而 Pod 仍 Running | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)：KEDA 阈值 · minReplica · 缩零；[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：低峰改切分 |
| 开发环境与 notebook 长期占用 | ~10 | dev namespace 的 A 全天恒定、`SM_UTIL_RATIO` < 5%；`FB_USED_BYTES` 只有 CUDA context 的几 GB | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：时间片；[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：配额 + 空闲超时 |
| 训练的通信与数据等待 | ~10 | 训练 job 的 `TENSOR_UTIL_RATIO / SM_UTIL_RATIO` 比值低<br/>`train_comm_wait_ratio`<br/>NVLINK / PCIE 流量呈周期性 | [《RDMA 进容器》](/rdma-networking-in-containers.html)：RDMA 是否生效 · NCCL 走了哪条路；引擎内部的并行策略（不归平台管） |
| 排队占位（部分调度的 gang） | ~5 | 没有 gang 时：job 的部分 Pod Running 而其余 Pending，Running 的 `SM_UTIL_RATIO` = 0；有 Kueue 时应为 0，否则查 AdmissionCheck 与 Pod 启动失败 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：gang scheduling · Kueue 准入 |
| checkpoint 写入停顿 | ~3 | `train_ckpt_seconds` × 频率 × 卡数；GPU 时间线上的周期性竖条 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)：异步 DCP · 存储写带宽 |
| 启动与冷启动 | ~2 | Pod 从 Scheduled 到 Ready 的时间 × 卡数（`kube_pod_status_ready` 与 scheduled 时间差）；推理副本扩容期间 `vllm:*` 尚无数据 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)：镜像体积 · 预热<br/>[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)：权重加载<br/>[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)：扩容时间分解 |
| 测量上限（不可回收） | ~5 | memory-bound 的 decode 与小 batch 下 `SM_UTIL_RATIO` 本来到不了 100%，推理约占 2 点、训练约占 3 点；`DRAM_UTIL_RATIO` 高而 `SM_UTIL_RATIO` 低 | 不属于任何一篇：换 `DRAM_UTIL_RATIO` 看 decode，这部分不是浪费 |
| **1 − A = 15 个点（没分配出去）** |  |  |  |
| 碎片 | ~6 | 节点上 allocatable − requests 的余量之和，且这些余量凑不出任何 pending 任务的需求 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：binpack · 拓扑感知 · 队列的 flavor 划分 |
| 隔离的坏节点 | ~3 | cordoned / tainted 节点上的 GPU 数；XID 告警后未恢复的节点。已被 device plugin 标为不健康的单张卡不在这里，它已经从 allocatable 里减掉了 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)：驱动；本篇[第四章第 4 节](#4-日志nccl-与-xid-的告警)的隔离动作 |
| 预留与配额过紧 | ~6 | `kueue_cluster_queue_nominal_quota − resource_usage` 的和大于 0 且 pending 非零 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：配额与 cohort 借用 |

Table: 50 个百分点的去向与测法

![50 个百分点的去向：从有效利用率 35 到 100 的瀑布](/img/in-post/ai-platform-observability-cost-and-finops-fifty-points.svg)

**说明**：

**1、推理低峰与开发环境合起来占了一半。**它们也是最容易回收的——参数级的改动（KEDA 阈值、时间片、空闲超时），不需要改架构。

**2、训练的通信等待是平台与引擎共同的责任。**平台保证 RDMA 生效、拓扑对齐（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)、[《RDMA 进容器》](/rdma-networking-in-containers.html)），剩下的比例由并行策略决定，平台看板上要把这两部分分开：先看 RDMA 有没有生效：节点的 IB 计数器在训练时应当增长，NCCL 日志里应当是 `NET/IB` 而不是 `NET/Socket`。没生效是平台的问题，这部分可以回收（NVLink 流量低而 PCIe 高说明的是另一件事：同一台机器里的卡没有走 NVLink）；RDMA 生效仍然在等，是引擎的问题，平台回收不了。

**3、有 5 个点不是浪费。**用 `SM_UTIL_RATIO` 做统一尺度的代价是它低估 memory-bound 负载，decode 服务要用 `DRAM_UTIL_RATIO` 复核。把"不可回收"的部分明确标出来，团队才不会追一个到不了的目标。

**4、`1 − A` 那 15 个点里有 6 个是配额设置，不是硬件。**配额过紧的队列在账单上表现为"闲置"，在 Kueue 上表现为别的队列在排队——这两个信号要放在同一张看板上，才会被同时看到。

分解完之后，每一项都成了某个机制的一个待办。这就是可观测层的作用：它自己不省一张卡，但它决定了集群和服务上的哪个开关该动。

## 十一、代价与边界

可观测与成本核算不是免费的，也不是精确的。

**采集开销**。DCGM 的 `PROF_*` 字段占用硬件性能计数器，与 Nsight 一类 profiler 互斥——做 kernel 级 profiling 的那几张卡要临时关掉 DCGM 的 profiling 字段。DCGM Exporter 默认 30 秒的采样对成本核算足够，对捕捉几秒的 straggler 抖动不够；缩到 5 秒会让 DCGM host engine 的 CPU 占用上升，也让样本量翻六倍。vLLM 的 `/metrics` 每次抓取要序列化几百条时序，QPS 很高的副本上抓取本身有可测的开销；训练进程暴露指标要么占一个端口（千个 rank 千个目标），要么写文件让 sidecar 转（多一个进程）。

**基数与保留**。第四章的三条基数陷阱每一条都有真实的事故记录。分摊维度越细、保留越长，存储越贵；13 个月的原始 DCGM 时序在几百节点的集群上是 TB 级，必须靠 recording rules 降采样后再长期保留，而降采样后就查不到当时某张卡的抖动了。**告警用原始、账单用聚合**，两边的数字要能对上，对不上时以原始为准。

**归因的误差**。DCGM 的 `pod` 标签来自 kubelet 的 pod-resources API，一张卡在两个 Pod 之间切换的那几十秒里可能归错；时间片与 HAMi 共卡时（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）一张卡的 `SM_UTIL_RATIO` 归到多个 Pod，DCGM Exporter 开 `sources.kubernetes.virtual_gpus` 时用 `vgpu` 属性区分副本，并只对 `GPU_UTIL_RATIO` 与 `FB_USED_BYTES` 按进程拆分（`process_metrics.go` 的 `isPerProcessMetric`），`SM_UTIL_RATIO` 等 `PROF_*` 字段**没有按进程拆分的能力**——共卡的使用率只能按份额平摊或按 `FB_USED_BYTES` 比例估。MIG 实例有独立的 `GPU_I_ID`，显存和 `PROF` 系列的归因是准确的，温度、功耗、时钟仍是整卡一条，按实例分摊电费只能靠 profile 的份额估；这也是 MIG 在多租户计费上比软件切分更受欢迎的原因之一。EPP 的 `fairness_id` 默认超过 1000 个就折叠为 `other`。OpenCost 用 `GR_ENGINE_UTIL_RATIO`，与本篇的 `SM_UTIL_RATIO` 数值不同。

**成本模型的假设**。单价是输入不是输出——自建集群的折旧口径、电费、机房、网络分摊都是财务的约定，换一种口径每百万 token 成本可以差一倍；"按分配计费"是一个政策选择，它让闲置有主，但也让被平台调度到坏节点上等了两小时的任务替平台买单——这类情况要靠 `GPUCostAdjustment` 一类的人工冲销。每百万 token 成本里的 $$T$$ 依赖压测条件（输入 / 输出长度分布），真实流量与压测分布不同时它就不准。

**边界**：可观测层不解释引擎内部——MFU 为什么是 42%、KV cache 为什么碎片化、哪个 kernel 慢，是训练与推理引擎自己的 profiler 的事；平台只把"哪张卡、哪个任务、什么时候、多满"这四个问题回答到 Pod 级。它也不替代财务系统——它产出的是按团队的 GPU 小时与 token 数，定价、结算、预算是财务的流程。

## 十二、实践：`mini-platform/obs/` 与 `cost/`

`mini-platform/` 是[《集群与资源》](/gpu-cluster-and-resources.html)和[《模型服务》](/model-serving-platform.html)两个系列逐篇搭起来的练手平台，本篇给它加两个目录。没有跟着搭也能做：集群里有 GPU 节点，跑着 Kueue 和 vLLM 就行；MIG 相关的分配率算法需要 MIG 卡。

**`obs/dcgm-values.yaml`**——dcgm-exporter 4.10.0 Helm chart 的 values 片段，开 Pod label 映射，把 `SM_UTIL_RATIO` / `SM_OCCUPANCY_RATIO` 放出来，并给 OpenCost 留好它要的旧名。`fields` 会整个替换默认字段表，这里只列本篇用到的字段，其余需要的从 `etc/default-counters.csv` 抄过来：

```yaml title="obs/dcgm-values.yaml"
# mini-platform/obs/dcgm-values.yaml —— helm upgrade -i dcgm-exporter gpu-helm-charts/dcgm-exporter -n gpu-operator -f obs/dcgm-values.yaml
image:
  tag: 4.10.0
config:
  sources:
    kubernetes:
      pod_uid: true                 # OpenCost 的 DCGM 查询按 pod_uid 聚合
      pod_labels:
        enabled: true
        allow:                      # 开了 enabled 就不能留空
          - "^team$"
          - "^project$"
          - "^kueue\\.x-k8s\\.io/queue-name$"
          - "^jobset\\.sigs\\.k8s\\.io/jobset-name$"
          - "^leaderworkerset\\.sigs\\.k8s\\.io/name$"
          - "^app\\.kubernetes\\.io/name$"
  metrics:                          # 列表整个替换：写了 fields 就不再读默认表
    - name: default
      every: 15s
      enrichment: {kubernetes: auto}
      fields:
        - {name: DCGM_FI_DEV_SM_CLOCK_HERTZ,          prometheus_type: gauge,   help: "SM clock frequency in hertz."}
        - {name: DCGM_FI_DEV_MEMORY_CLOCK_HERTZ,      prometheus_type: gauge,   help: "Memory clock frequency in hertz."}
        - {name: DCGM_FI_DEV_GPU_TEMP_CELSIUS,        prometheus_type: gauge,   help: "GPU temperature (in C)."}
        - {name: DCGM_FI_DEV_MEMORY_TEMP_CELSIUS,     prometheus_type: gauge,   help: "Memory temperature (in C)."}
        - {name: DCGM_FI_DEV_BOARD_POWER_WATTS,       prometheus_type: gauge,   help: "Power draw (in W)."}
        - {name: DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL, prometheus_type: counter, help: "GPU energy consumed since the driver was reloaded in joules."}
        - {name: DCGM_FI_DEV_PCIE_REPLAY_TOTAL,       prometheus_type: counter, help: "Total number of PCIe retries."}
        - {name: DCGM_FI_DEV_GPU_UTIL_RATIO,          prometheus_type: gauge,   help: "GPU utilization as a ratio."}
        - {name: DCGM_FI_DEV_MEMORY_UTIL_RATIO,       prometheus_type: gauge,   help: "Memory utilization as a ratio."}
        - {name: DCGM_FI_DEV_XID_ERROR,               prometheus_type: gauge,   help: "Value of the last XID error encountered."}
        - {name: DCGM_FI_DEV_FB_FREE_BYTES,           prometheus_type: gauge,   help: "Free framebuffer memory in bytes."}
        - {name: DCGM_FI_DEV_FB_USED_BYTES,           prometheus_type: gauge,   help: "Used framebuffer memory in bytes."}
        - {name: DCGM_FI_DEV_NVLINK_THROUGHPUT_BYTES_PER_SECOND, prometheus_type: gauge, help: "Total NVLink throughput across all lanes in bytes per second."}
        - {name: DCGM_FI_DEV_ROW_REMAP_UNCORRECTABLE_TOTAL, prometheus_type: counter, help: "Number of remapped rows for uncorrectable errors"}
        - {name: DCGM_FI_DEV_ROW_REMAP_FAILED,        prometheus_type: gauge,   help: "Whether remapping of rows has failed"}
        - {name: DCGM_FI_PROF_SM_UTIL_RATIO,          prometheus_type: gauge,   help: "The ratio of cycles an SM has at least 1 warp assigned."}
        - {name: DCGM_FI_PROF_SM_OCCUPANCY_RATIO,     prometheus_type: gauge,   help: "The ratio of number of warps resident on an SM."}
        - {name: DCGM_FI_PROF_TENSOR_UTIL_RATIO,      prometheus_type: gauge,   help: "Ratio of cycles the tensor pipe is active."}
        - {name: DCGM_FI_PROF_DRAM_UTIL_RATIO,        prometheus_type: gauge,   help: "Ratio of cycles the device memory interface is active."}
        - {name: DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND, prometheus_type: gauge, help: "PCIe transmit throughput in bytes per second."}
        - {name: DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND, prometheus_type: gauge, help: "PCIe receive throughput in bytes per second."}
        # 下面两行是给 OpenCost 的旧名：GR_ENGINE 不能再写新名，否则编号冲突、exporter 不启动
        - {name: DCGM_FI_PROF_GR_ENGINE_ACTIVE,       prometheus_type: gauge,   help: "Ratio of time the graphics engine is active."}
        - {name: DCGM_FI_DEV_DEC_UTIL,            prometheus_type: gauge,   help: "Decoder utilization (in %)."}
kubernetes:
  rbac:
    create: true                    # 读 Pod 的 label 与 UID 需要
serviceMonitor:
  enabled: true
  additionalLabels:
    release: kube-prometheus-stack  # kube-prometheus-stack 默认只认带这个 label 的 ServiceMonitor
  interval: 15s
  scrapeTimeout: 10s                # chart 默认 25s，不能大于 interval
  relabelings:
    - sourceLabels: [__meta_kubernetes_pod_node_name]
      targetLabel: nodename
      action: replace
    # 去掉 Prometheus Operator 给抓取目标加的这三个标签，它们指的是 exporter 自己的 Pod
    - regex: ^(pod|namespace|container)$
      action: labeldrop
```

**说明**：

- **先离线查一遍再装**：`helm template` 能查出已经移除的键（例如把 label 开关写在 `kubernetes.enablePodLabels`，渲染直接失败）；字段名和编号冲突要进镜像里跑 `dcgm-exporter config validate` 才查得出来。
- **装完看一条样本**：`curl` 任一 DCGM Pod 的 `:9400/metrics`，应当看到 `DCGM_FI_PROF_SM_UTIL_RATIO{gpu="0",UUID="GPU-…",…,pod="…",namespace="…",container="…",team="…"}`。`team` 只在 Pod 打了这个 label 时出现，没有 GPU Pod 的卡上不带 `pod` 标签（PromQL 里等价于 `pod=""`）。
- **再到 Prometheus 里查一次 `count by (pod) (DCGM_FI_DEV_FB_USED_BYTES)`**：`pod` 应当是占卡的业务 Pod，外加一条不带 `pod` 的空闲卡。如果全是 `dcgm-exporter-…`，说明上面那条 `labeldrop` 没生效。Prometheus 会给抓到的每条样本补上抓取目标的 `pod` / `namespace` / `container`，和样本自带的重名时，默认把自带的改名为 `exported_pod` 等。只设 `honorLabels: true` 也不够：空闲卡的样本自己没有 `pod`，仍会补上 exporter 的 Pod 名，分配率就恒为 100%。
- **GPU Operator 管理的 exporter 写法不同**：v26.7.3 自带的是 4.9.0，Pod label 用 `ClusterPolicy.spec.dcgmExporter` 的 `enablePodLabels` 与 `podLabelAllowlistRegex`，字段表放进一个 ConfigMap（键名 `dcgm-metrics.csv`），由 `config.name` 引用，抓取配置写在 `serviceMonitor` 下，`labeldrop` 同样要加。CSV 里写哪个名字就输出哪个名字，这一点相同；只有 PCIe 那两行在 4.9.0 里要写成 `DCGM_FI_PROF_PCIE_TX_BYTES` / `…_RX_BYTES`（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）。

**`obs/prometheus-rules.yaml`**——三个数字的 recording rules 与四条告警（`monitoring.coreos.com/v1` 的 `PrometheusRule`，Prometheus Operator 通行 CRD）：

{% raw %}
```yaml title="obs/prometheus-rules.yaml：recording rules 与告警"
# mini-platform/obs/prometheus-rules.yaml
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: mini-platform-gpu
  namespace: monitoring
  labels:
    release: kube-prometheus-stack
spec:
  groups:
    - name: platform.gpu.three-numbers
      interval: 1m
      rules:
        - record: platform:gpu_allocatable:count
          expr: sum(kube_node_status_allocatable{resource="nvidia_com_gpu"})
        - record: platform:gpu_allocated:count
          expr: |
            sum(
              kube_pod_container_resource_requests{resource="nvidia_com_gpu"}
              * on (namespace, pod) group_left ()
              (kube_pod_status_phase{phase="Running"} == 1)
            )
        - record: platform:gpu_allocated_ratio
          expr: platform:gpu_allocated:count / platform:gpu_allocatable:count
        # 数 FB_USED_BYTES：它是实例级字段，整卡与 MIG 实例都恰好一条
        - record: platform:gpu_allocated_ratio:dcgm
          expr: count(DCGM_FI_DEV_FB_USED_BYTES{pod!=""}) / count(DCGM_FI_DEV_FB_USED_BYTES)
        - record: platform:gpu_sm_util:avg_allocated
          expr: avg(DCGM_FI_PROF_SM_UTIL_RATIO{pod!=""})
        - record: platform:gpu_sm_util:avg_all
          expr: avg(DCGM_FI_PROF_SM_UTIL_RATIO)
        # 按团队与队列：分配卡数与已分配卡的 SM_UTIL_RATIO
        - record: platform:gpu_allocated:count_by_team
          expr: count by (team) (DCGM_FI_DEV_FB_USED_BYTES{pod!=""})
        - record: platform:gpu_sm_util:avg_by_team
          expr: avg by (team) (DCGM_FI_PROF_SM_UTIL_RATIO{pod!=""})
        - record: platform:gpu_allocated:count_by_queue
          expr: count by (kueue_x_k8s_io_queue_name) (DCGM_FI_DEV_FB_USED_BYTES{pod!="", kueue_x_k8s_io_queue_name!=""})
        - record: platform:gpu_sm_util:avg_by_queue
          expr: avg by (kueue_x_k8s_io_queue_name) (DCGM_FI_PROF_SM_UTIL_RATIO{pod!="", kueue_x_k8s_io_queue_name!=""})
        # 队列配额使用率（Kueue）
        - record: platform:kueue_quota_usage_ratio
          expr: |
            sum by (cluster_queue, resource) (kueue_cluster_queue_resource_usage{replica_role!="follower"})
            / sum by (cluster_queue, resource) (kueue_cluster_queue_nominal_quota{replica_role!="follower"})
        # 推理：TTFT p95 与 token 速率
        - record: platform:vllm_ttft_seconds:p95
          expr: histogram_quantile(0.95, sum by (le, model_name) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
        - record: platform:vllm_generation_tokens:rate5m
          expr: sum by (model_name) (rate(vllm:generation_tokens_total[5m]))
    - name: platform.gpu.alerts
      rules:
        - alert: GpuXidError
          # 值是最近一次 XID 的编号；排除只需记录的 13、31、43、63、94
          expr: DCGM_FI_DEV_XID_ERROR > 0 != 13 != 31 != 43 != 63 != 94
          for: 0m
          labels:
            severity: page
          annotations:
            summary: "XID {{ $value }} on {{ $labels.hostname }} gpu {{ $labels.gpu }} (pod {{ $labels.namespace }}/{{ $labels.pod }})"
            runbook: "cordon 节点；dmesg 确认 XID；通知该 pod 所属 job 重启"
        - alert: KueueQueueDepthHigh
          # active 与 inadmissible 都要算：默认的 BestEffortFIFO 下，配额不够的任务会转成 inadmissible
          expr: sum by (cluster_queue) (kueue_pending_workloads{replica_role!="follower"}) > 3
          for: 30m
          labels:
            severity: record
          annotations:
            summary: "{{ $labels.cluster_queue }} 有 {{ $value }} 个 workload 排队超过 30 分钟"
        - alert: InferenceTTFTP95High
          expr: platform:vllm_ttft_seconds:p95 > 2
          for: 10m
          labels:
            severity: page
          annotations:
            summary: "{{ $labels.model_name }} TTFT p95 = {{ $value }}s，超过 SLO 2s"
        - alert: GpuAllocatedButIdle
          expr: |
            (avg by (namespace, pod) (DCGM_FI_PROF_SM_UTIL_RATIO{pod!=""}) < 0.02)
            and on (namespace, pod) (kube_pod_status_phase{phase="Running"} == 1)
          for: 2h
          labels:
            severity: record
          annotations:
            summary: "{{ $labels.namespace }}/{{ $labels.pod }} 占卡 2 小时而 SM_UTIL_RATIO < 2%"
```
{% endraw %}

**`obs/grafana-dashboard.json`**——一张看板，面板按第三章的思路排：三个数字同屏、按团队分解、训练热力图、推理 SLO、队列。这里只给面板列表与各自的 PromQL（完整 JSON 由读者在 Grafana 里按此建好后导出；`legendFormat` 里的模板已按 Jekyll 要求包在 raw 里）：

{% raw %}
```json title="obs/grafana-dashboard.json：面板列表与 PromQL"
{
  "title": "mini-platform / GPU 四层看板",
  "panels": [
    {"title": "分配率 A / 使用率 U / 有效利用率 E", "type": "timeseries",
     "targets": [
       {"expr": "platform:gpu_allocated_ratio", "legendFormat": "A 分配率"},
       {"expr": "platform:gpu_sm_util:avg_allocated", "legendFormat": "U 已分配卡 SM_UTIL_RATIO"},
       {"expr": "platform:gpu_sm_util:avg_all", "legendFormat": "E 全部卡 SM_UTIL_RATIO"}]},
    {"title": "GPU_UTIL_RATIO vs SM_UTIL_RATIO vs TENSOR_UTIL_RATIO（集群均值）", "type": "timeseries",
     "targets": [
       {"expr": "avg(DCGM_FI_DEV_GPU_UTIL_RATIO)", "legendFormat": "GPU_UTIL_RATIO"},
       {"expr": "avg(DCGM_FI_PROF_SM_UTIL_RATIO)", "legendFormat": "SM_UTIL_RATIO"},
       {"expr": "avg(DCGM_FI_PROF_TENSOR_UTIL_RATIO)", "legendFormat": "TENSOR_UTIL_RATIO"},
       {"expr": "avg(DCGM_FI_PROF_DRAM_UTIL_RATIO)", "legendFormat": "DRAM_UTIL_RATIO"}]},
    {"title": "按团队：分配卡数", "type": "timeseries",
     "targets": [{"expr": "platform:gpu_allocated:count_by_team", "legendFormat": "{{team}}"}]},
    {"title": "按团队：已分配卡的 SM_UTIL_RATIO", "type": "timeseries",
     "targets": [{"expr": "platform:gpu_sm_util:avg_by_team", "legendFormat": "{{team}}"}]},
    {"title": "训练 job 的 GPU 时间线（SM_UTIL_RATIO 热力图）", "type": "heatmap",
     "targets": [{"expr": "DCGM_FI_PROF_SM_UTIL_RATIO{jobset_sigs_k8s_io_jobset_name=\"$job\"}",
                  "legendFormat": "{{pod}}/{{gpu}}"}]},
    {"title": "Kueue：排队与配额使用率", "type": "timeseries",
     "targets": [
       {"expr": "sum by (cluster_queue) (kueue_pending_workloads{replica_role!=\"follower\"})", "legendFormat": "pending {{cluster_queue}}"},
       {"expr": "platform:kueue_quota_usage_ratio{resource=\"nvidia.com/gpu\"}", "legendFormat": "usage/quota {{cluster_queue}}"}]},
    {"title": "推理：TTFT p95 / TPOT p95", "type": "timeseries",
     "targets": [
       {"expr": "platform:vllm_ttft_seconds:p95", "legendFormat": "TTFT p95 {{model_name}}"},
       {"expr": "histogram_quantile(0.95, sum by (le, model_name) (rate(vllm:request_time_per_output_token_seconds_bucket[5m])))",
        "legendFormat": "TPOT p95 {{model_name}}"}]},
    {"title": "推理：排队请求 / KV cache 占用（按副本）", "type": "timeseries",
     "targets": [
       {"expr": "vllm:num_requests_waiting", "legendFormat": "waiting {{pod}}"},
       {"expr": "vllm:kv_cache_usage_perc", "legendFormat": "kv {{pod}}"}]},
    {"title": "推理：输出 token/s 与 prefix cache 命中率", "type": "timeseries",
     "targets": [
       {"expr": "platform:vllm_generation_tokens:rate5m", "legendFormat": "tok/s {{model_name}}"},
       {"expr": "sum by (model_name) (rate(vllm:prefix_cache_hits_total[5m])) / sum by (model_name) (rate(vllm:prefix_cache_queries_total[5m]))",
        "legendFormat": "hit {{model_name}}"}]},
    {"title": "请求层：按租户的 token 速率（EPP）", "type": "timeseries",
     "targets": [{"expr": "sum by (fairness_id) (rate(llm_d_epp_request_output_tokens_sum[5m]))", "legendFormat": "{{fairness_id}}"}]},
    {"title": "硬件：XID / 降频 / 温度", "type": "table",
     "targets": [
       {"expr": "DCGM_FI_DEV_XID_ERROR > 0", "legendFormat": "xid"},
       {"expr": "DCGM_FI_DEV_SM_CLOCK_HERTZ < 1.5e9 and DCGM_FI_DEV_BOARD_POWER_WATTS > 300", "legendFormat": "clock"},
       {"expr": "DCGM_FI_DEV_GPU_TEMP_CELSIUS > 85", "legendFormat": "temp"}]}
  ],
  "templating": {"list": [{"name": "job", "type": "query",
    "query": "label_values(DCGM_FI_PROF_SM_UTIL_RATIO, jobset_sigs_k8s_io_jobset_name)"}]}
}
```
{% endraw %}

看板上先看第一块：三条线之间的两段空隙就是第十章要分解的东西。把训练任务（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的 DDP）与推理服务（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)、[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) 里的 vLLM 加网关）跑起来，第一块会出现明显的形状——训练任务启动的几分钟里 A 上升而 E 不动，推理服务在压测停止后 A 不变而 E 落到接近零。

**`cost/allocate.py`**——从 Prometheus 拉一个时间窗内按 label 的分配时序与 token 计数，配一张单价表，输出每团队的 GPU 小时、成本、闲置比例，以及每模型 / 每租户的每百万 token 成本。它做的是 OpenCost 分配模型的一个子集（按分配计费、按 label 聚合），加上 OpenCost 没有的三样：`SM_UTIL_RATIO` 作为使用率、队列维度、按租户的二次分摊。

{% raw %}
```python title="cost/allocate.py：按 label 分摊 GPU 成本"
#!/usr/bin/env python3
"""mini-platform/cost/allocate.py —— 按 label 分摊 GPU 成本，并算每百万 token 成本。

用法：
  python3 allocate.py --prom http://prometheus:9090 --start 2026-09-01T00:00:00Z --end 2026-09-08T00:00:00Z \
      --team-label team --prices prices.json [--tenant-metric llm_d_epp_request_output_tokens_sum]

prices.json（单价是假设值，不是报价）：
  {"default": 2.5, "NVIDIA H100 80GB HBM3": 2.5, "NVIDIA A100-SXM4-80GB": 1.4,
   "mig": {"1g.10gb": 0.36, "3g.40gb": 1.07}}
数据源：DCGM Exporter（Pod 映射与 pod label 已开）、vLLM /metrics、EPP /metrics，均已被 Prometheus 抓取。
"""
import argparse
import json
import sys
import urllib.parse
import urllib.request
from collections import defaultdict


def query_range(prom, expr, start, end, step):
    q = urllib.parse.urlencode({"query": expr, "start": start, "end": end, "step": step})
    with urllib.request.urlopen(f"{prom}/api/v1/query_range?{q}", timeout=120) as resp:
        body = json.load(resp)
    if body.get("status") != "success":
        raise RuntimeError(f"prometheus error for {expr!r}: {body}")
    return body["data"]["result"]


def integrate(values, step_s):
    """把 (ts, value) 采样序列按 step 积分成 '值 × 小时'。缺失的采样点视为 0。"""
    total = 0.0
    for _, v in values:
        try:
            total += float(v) * step_s / 3600.0
        except ValueError:  # NaN
            pass
    return total


def series_key(labels):
    return tuple(labels.get(k, "") for k in ("UUID", "GPU_I_ID", "namespace", "pod"))


def workload(labels):
    """namespace/工作负载名：LWS 的 Pod 取它的名字 label，其余去掉 Pod 名末段的后缀"""
    name = labels.get("leaderworkerset_sigs_k8s_io_name") or labels.get("pod", "").rsplit("-", 1)[0]
    return labels.get("namespace", "") + "/" + name


def price_for(series_labels, prices):
    profile = series_labels.get("GPU_I_PROFILE", "")
    if profile:
        return prices.get("mig", {}).get(profile, prices["default"] / 7.0)
    return prices.get(series_labels.get("modelName", ""), prices["default"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prom", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--step", default="5m")
    ap.add_argument("--team-label", default="team")
    ap.add_argument("--prices", required=True)
    ap.add_argument("--tenant-metric", default="llm_d_epp_request_output_tokens_sum",
                    help="EPP 侧按租户的输出 token 累计（histogram 的 _sum）；为空则跳过按租户分摊")
    a = ap.parse_args()
    step_s = int(a.step.rstrip("m")) * 60 if a.step.endswith("m") else int(a.step.rstrip("s"))
    prices = json.load(open(a.prices))
    tl = a.team_label

    # 1. 每张已分配的卡：是否分配（1/0）、SM_UTIL_RATIO、归属。按 UUID + pod 保留一条时序，
    #    这样一张卡先后给两个 Pod 时各自只算自己那段。FB_USED_BYTES 是实例级字段，MIG 实例各有一条；
    #    MIG 实例共用物理卡的 UUID，所以键里要带 GPU_I_ID。
    alloc = query_range(
        a.prom,
        f'max by (UUID, GPU_I_ID, GPU_I_PROFILE, modelName, namespace, pod, {tl}, '
        f'kueue_x_k8s_io_queue_name, leaderworkerset_sigs_k8s_io_name) '
        f'(DCGM_FI_DEV_FB_USED_BYTES{{pod!=""}} >= bool 0)',
        a.start, a.end, a.step)
    active = query_range(
        a.prom,
        f'avg by (UUID, GPU_I_ID, namespace, pod) (DCGM_FI_PROF_SM_UTIL_RATIO{{pod!=""}})',
        a.start, a.end, a.step)
    active_by_key = {series_key(s["metric"]): s["values"] for s in active}
    total_gpus = query_range(a.prom, "count(DCGM_FI_DEV_FB_USED_BYTES)", a.start, a.end, a.step)
    cluster_gpu_hours = integrate(total_gpus[0]["values"], step_s) if total_gpus else 0.0

    team = defaultdict(lambda: {"gpu_hours": 0.0, "cost": 0.0, "busy_gpu_hours": 0.0})
    queue = defaultdict(lambda: {"gpu_hours": 0.0, "cost": 0.0})
    workload_cost = defaultdict(float)  # 同一个 Deployment / LWS 的 Pod 归成一个工作负载，下一步再对到模型
    workload_of = {}  # (namespace, pod) → 工作负载；LWS 的 label 只在 DCGM 样本上有，vLLM 的样本靠它对过来
    for s in alloc:
        m = s["metric"]
        hours = integrate(s["values"], step_s)
        if hours == 0:
            continue
        cost = hours * price_for(m, prices)
        busy = integrate(active_by_key.get(series_key(m), []), step_s)  # Σ SM_UTIL_RATIO × Δt：'忙的 GPU 小时'
        t = m.get(tl, "unlabeled")
        team[t]["gpu_hours"] += hours
        team[t]["cost"] += cost
        team[t]["busy_gpu_hours"] += min(busy, hours)
        q = m.get("kueue_x_k8s_io_queue_name")
        if q:
            queue[q]["gpu_hours"] += hours
            queue[q]["cost"] += cost
        w = workload_of[(m.get("namespace"), m.get("pod"))] = workload(m)
        workload_cost[w] += cost

    # 2. 每模型的 token 数（引擎侧），用于每百万 token 成本
    gen = query_range(a.prom, "sum by (namespace, pod, model_name) (increase(vllm:generation_tokens_total[%s]))" % a.step,
                      a.start, a.end, a.step)
    tokens_by_model = defaultdict(float)
    workloads_by_model = defaultdict(set)  # 用集合：一个工作负载有几个副本，成本也只加一次
    for s in gen:
        m = s["metric"]
        tok = sum(float(v) for _, v in s["values"] if v not in ("NaN", "+Inf"))
        tokens_by_model[m.get("model_name", "?")] += tok
        w = workload_of.get((m.get("namespace"), m.get("pod")), workload(m))
        workloads_by_model[m.get("model_name", "?")].add(w)
    cost_by_model = {name: sum(workload_cost.get(w, 0.0) for w in ws) for name, ws in workloads_by_model.items()}

    # 3. 每租户的 token 占比（网关侧），把模型成本二次分摊到租户
    tenant_tokens = defaultdict(float)
    if a.tenant_metric:
        try:
            # 用 target_model_name：model_name 是客户端写的名字，经过重写后和引擎侧的 model_name 对不上
            ten = query_range(a.prom, "sum by (fairness_id, target_model_name) (increase(%s[%s]))" % (a.tenant_metric, a.step),
                              a.start, a.end, a.step)
            for s in ten:
                m = s["metric"]
                tenant_tokens[(m.get("fairness_id", "?"), m.get("target_model_name", "?"))] += \
                    sum(float(v) for _, v in s["values"] if v not in ("NaN", "+Inf"))
        except Exception as e:  # EPP 未部署时跳过
            print(f"# tenant breakdown skipped: {e}", file=sys.stderr)

    # 4. 输出
    allocated_hours = sum(t["gpu_hours"] for t in team.values())
    print(f"# window {a.start} .. {a.end}; cluster GPU-hours {cluster_gpu_hours:.1f}; "
          f"allocated {allocated_hours:.1f} (A={allocated_hours / cluster_gpu_hours:.1%})"
          if cluster_gpu_hours else "# no DCGM data")
    print(f"{'team':<16}{'gpu_hours':>12}{'cost':>12}{'U(sm_util)':>14}{'idle_share':>12}")
    for t, v in sorted(team.items(), key=lambda kv: -kv[1]["cost"]):
        u = v["busy_gpu_hours"] / v["gpu_hours"] if v["gpu_hours"] else 0.0
        print(f"{t:<16}{v['gpu_hours']:>12.1f}{v['cost']:>12.2f}{u:>14.1%}{1 - u:>12.1%}")
    if queue:
        print(f"\n{'cluster/local queue':<32}{'gpu_hours':>12}{'cost':>12}")
        for q, v in sorted(queue.items(), key=lambda kv: -kv[1]["cost"]):
            print(f"{q:<32}{v['gpu_hours']:>12.1f}{v['cost']:>12.2f}")
    if tokens_by_model:
        print(f"\n{'model':<40}{'M tokens':>12}{'cost':>12}{'$/M tok':>10}")
        for mname, tok in sorted(tokens_by_model.items()):
            c = cost_by_model[mname]
            per_m = c / (tok / 1e6) if tok else float("nan")
            print(f"{mname:<40}{tok / 1e6:>12.2f}{c:>12.2f}{per_m:>10.2f}")
    if tenant_tokens:
        print(f"\n{'tenant':<24}{'model':<32}{'M tokens':>10}{'share':>8}{'cost':>10}")
        by_model_total = defaultdict(float)
        for (tenant, mname), tok in tenant_tokens.items():
            by_model_total[mname] += tok
        for mname in sorted(set(by_model_total) - set(cost_by_model)):
            print(f"# {mname}: 引擎侧没有这个模型名，成本按 0 算，先查两边的名字", file=sys.stderr)
        for (tenant, mname), tok in sorted(tenant_tokens.items()):
            share = tok / by_model_total[mname] if by_model_total[mname] else 0.0
            print(f"{tenant:<24}{mname:<32}{tok / 1e6:>10.2f}{share:>8.1%}{share * cost_by_model.get(mname, 0.0):>10.2f}")


if __name__ == "__main__":
    main()
```
{% endraw %}

脚本的四步对应第七、八章的模型：

1. 按 `UUID + pod` 积分（MIG 实例再加 `GPU_I_ID`），得到每段分配的 GPU 小时（按分配计费）；
2. 按卡型与 MIG profile 取单价；
3. 用 `SM_UTIL_RATIO` 的积分算每团队"忙的 GPU 小时"与闲置比例；
4. 用 `vllm:generation_tokens_total` 的增量算每模型的每百万 token 成本，再用 EPP 的 `fairness_id` 把模型成本按 token 占比分到租户。

脚本把一个 MIG 实例和一张整卡都算作 1，集群总卡时和 A 在两者混布时会偏；要准确，先按 profile 的份额折算再求和。

跑在这样的集群上，结果的形状（不给假测量，读者代入自己的数字）应当是：训练团队 GPU 小时多、U 在 40%–60%；推理服务 U 随负载变化大，压测时段每百万 token 成本比空闲时段低一个数量级；`unlabeled` 一行如果不为零，说明有 GPU Pod 没打 `team` label——这是准入策略（ValidatingAdmissionPolicy 或网关的 webhook）该拦下的。

到这里，`mini-platform/` 从《集群与资源》到本篇的增量合在一起（随文给出、由读者自行保存成对应文件，不是一个已发布的软件包）：

- `cluster/` 与 `probes/` 是裸集群与第一个 Pending 的 GPU Pod；
- `gpu/` 装上 GPU Operator 与 DRA；
- `share/` 在一张卡上放两个服务并验证隔离；
- `sched/` 用 Kueue 与 Volcano 跑通两队列 cohort 下的 DDP；
- `net/` 与 `storage/` 把 RDMA 与 checkpoint 存储接进容器；
- `serve/` 与 `gateway/` 把 vLLM 变成有扩缩容、有路由、有配额的服务；
- `obs/` 与 `cost/` 让全部这些有一张看板和一份账单。

## 十三、本文小结

### 1. 要点回顾

| 主题 | 要点 |
|---|---|
| 四层指标 | 硬件（`DCGM_FI_DEV_*` / `PROF_*`，每卡一份）· 容器 Pod（`kube_pod_*` / `kueue_*`）· 引擎（`vllm:*` / 训练约定集）· 请求（`llm_d_epp_*`，按 `fairness_id`）。前三层靠 `pod` / `namespace` 标签 join，DCGM Exporter 的 Pod 映射（kubelet pod-resources）是链条的关键一环；请求层靠 `target_model_name` 接到引擎层的 `model_name` |
| `GPU_UTIL_RATIO` | 只表示"有 kernel 在跑"；`SM_UTIL_RATIO`（通用）· `TENSOR_UTIL_RATIO`（训练 / prefill）· `DRAM_UTIL_RATIO`（decode）才接近负载。`SM_UTIL_RATIO` / `SM_OCCUPANCY_RATIO` 在默认字段表中被注释，要用 `config.metrics[].fields` 给出完整字段表 |
| 三个数字 | A 分配率（kube-state-metrics 或 `count(DCGM{pod!=""})`）· U 已分配卡的 `SM_UTIL_RATIO` 均值 · E 全部卡的均值 ≈ A × U。1 − A 是没给出去的，A − E 是给出去没算的；日夜周期 / 阶梯 / 恒定各指向一篇 |
| 管线 | agent 模式 + 中心长期存储（成本要 13 个月）<br/>基数：Pod label allowlist、请求级标签禁止、EPP 默认 1000 上限，超出折叠为 `other`<br/>OTel trace 网关 → EPP → 引擎，tail-based 保留慢请求<br/>XID / NCCL 走日志正则 → 告警 → 自动隔离 |
| 训练 | job 级 `SM_UTIL_RATIO` 热力图的四种形状<br/>每 rank 的计算时间（不含通信等待）topk 找 straggler → 落到 `SM_CLOCK_HERTZ` / `PCIE_REPLAY_TOTAL` / `XID_ERROR`<br/>checkpoint 竖条 = GPU 小时<br/>通信比用 `TENSOR_UTIL_RATIO / SM_UTIL_RATIO`与链路流量间接看<br/>引擎是黑盒，只约定最小指标集 |
| 推理 | SLO = TTFT p95 + TPOT p95<br/>goodput 以 EPP 侧为准<br/>饱和点压测一次，决定 KEDA 阈值与副本数<br/>量化 / PD 分离 / 命中率变了要重测 |
| 成本 | 按分配计费（闲置有主）<br/>维度 namespace / label / 队列 / 模型 / 租户<br/>OpenCost：GPUHours = request × hours，GPUCost = GPUHours × `node_gpu_hourly_cost`，使用率用 `GR_ENGINE_UTIL_RATIO`（按旧名查，要在字段表里写旧名），闲置 = 资产 − 分配<br/>无队列，token 成本不分租户，MIG 需自算 |
| 每百万 token | C = P × N / (T × 3600 × U) × 1e6<br/>平台只能动 U<br/>U 从 100% 到 40% 贵 2.5 倍<br/>与 API 只比量级 |
| 回路 | 队列使用率 → 配额<br/>`kv_cache_usage_perc` / `SM_UTIL_RATIO` 双低 → 切分<br/>日夜周期 → KEDA / 缩零<br/>dev 恒定 → 时间片 + 超时<br/>按月闭环 |
| 50 个点 | 推理低峰 ~15 · dev ~10 · 通信等待 ~10 · 排队占位 ~5 · checkpoint ~3 · 冷启动 ~2 · 测量上限 ~5（不可回收）；1 − A 的 15：碎片 ~6 · 坏节点 ~3 · 配额过紧 ~6 |

Table: 要点回顾

### 2. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎的需求 | K8s 的空缺 | 平台的机制 | 代价 |
|---|---|---|---|
| 硬件状态能归到任务 | 扩展资源是不透明整数；cAdvisor 无 GPU | DCGM Exporter 的 `PodMapper` 查 pod-resources；Pod label allowlist 进指标 | 共卡时归因不准<br/>Pod 切换窗口误差<br/>label 基数 |
| "在算还是在等"可区分 | `GPU_UTIL_RATIO` 语义只是"非空闲" | `PROF_*` 字段（`SM_UTIL_RATIO` / `TENSOR_UTIL_RATIO` / `DRAM_UTIL_RATIO`） | 占用性能计数器，与 profiler 互斥；memory-bound 负载被 `SM_UTIL_RATIO` 低估 |
| 按引擎指标决策与定 SLO | HPA 只认 CPU / 内存 | `vllm:*` 直方图 + KEDA / Prometheus Adapter；EPP 的 `llm_d_epp_*` 作为用户视角 | 默认桶不一定贴着 SLO，要按 SLO 换桶；每副本几百条时序 |
| 按租户计 token | 无请求级观测 | EPP `fairness_id`；网关访问日志对账 | 默认超过 1000 个租户就折叠；日志管线另建 |
| 一个请求跨三跳可追踪 | 无 | OTel trace + tail-based sampling | 存储成本高，只能低采样 |
| 训练 hang / straggler 可定位 | 无 | 约定的 `train_*` 指标 + 每 rank 标签 + 日志正则 | 千 rank 千目标或 sidecar；引擎需配合暴露 |
| GPU 有价、闲置有主 | 无成本概念 | 按分配计费 × 分层单价；OpenCost 或自建分摊 | 单价是约定<br/>被动闲置需人工冲销<br/>OpenCost 缺队列 / 租户 / MIG |
| 成本能回流到配置 | 无 | 看板 → 每月改 Kueue 配额 / MIG / KEDA 参数 | 需要人来闭环；改动有滞后 |

Table: 引擎需求、K8s 空缺、平台机制与代价

### 3. 本篇涉及的源码位置

| 项目 | 路径 | 关键符号 / 内容 |
|---|---|---|
| DCGM Exporter 4.10.0 | `etc/default-counters.csv` | 默认字段表；`SM_UTIL_RATIO` / `SM_OCCUPANCY_RATIO` / ECC / NVLINK 错误计数为注释行 |
| ^^ | `internal/pkg/counters/counter_config.go` · `duplicate_definitions.go` | `appendDCGMCounter`：输出名取自配置里写的名字；同一字段编号写两个名字时报 `conflicting definitions` |
| ^^ | `internal/pkg/appconfig/settings.go` · `const.go` | 命令行参数与配置键的对应；`KubernetesGPUIDType` 的 `uid` / `device-name` |
| ^^ | `internal/pkg/transformation/kubernetes.go` · `types.go` | `PodMapper` · `listPods`（`PodResourcesListerClient.List`）· `availablePodLabelName` · `toDeviceToPodsDRA` |
| ^^ | `internal/pkg/transformation/const.go` | `podAttribute` / `namespaceAttribute` / `containerAttribute` / `uidAttribute` / `vgpuAttribute` / `podLabelPrefix` / `dra_*` |
| ^^ | `internal/pkg/transformation/process_metrics.go` | `isPerProcessMetric`：只有 `GPU_UTIL_RATIO` 与 `FB_USED_BYTES` 按进程拆 |
| ^^ | `internal/pkg/rendermetrics/render_metrics.go` | `FE_GPU` 标签：`gpu` · `UUID` · `pci_bus_id` · `device` · `modelName` · `GPU_I_PROFILE` · `GPU_I_ID` · `hostname` |
| ^^ | `internal/pkg/utils/utils.go` | `SanitizeLabelName` |
| ^^ | `deployment/values.yaml` · `templates/_helpers.tpl` | `config.metrics` / `config.sources.kubernetes` / `kubernetes.rbac` · `kubeletPath` · `serviceMonitor`；已移除的键在模板里报错 |
| Kubernetes v1.38.0 | `pkg/kubelet/cm/devicemanager/manager.go` | `ManagerImpl.GetDevices(podUID, containerName)`（pod-resources List 的设备来源） |
| vLLM v0.35.0 | `vllm/v1/metrics/loggers.py` · `buckets.py` · `utils.py` | `PrometheusStatLogger`：全部 `vllm:*` 名字；`buckets.py` 是各指标族的默认桶<br/>`labelnames = [model_name, engine]`<br/>`create_metric_per_engine` |
| ^^ | `vllm/v1/metrics/perf.py` | `vllm:estimated_flops_per_gpu_total` 等估算指标（本篇未用） |
| ^^ | `docs/design/metrics.md` | Counter 的 `_total` 后缀；ITL 与每请求 TPOT 的区别 |
| Kueue v0.21.2 | `pkg/metrics/metrics.go` | `kueue_pending_workloads{cluster_queue,status}` · `admitted_active_workloads` · `admission_wait_time_seconds` · `cluster_queue_resource_usage` / `_nominal_quota` / `_resource_reservation` / `_resource_pending` |
| ^^ | `pkg/constants/constants.go` | `KueueName = "kueue"`（Subsystem） |
| llm-d-router v1.1.0 | `pkg/epp/metrics/llm_d_router_metrics.go` | `LLMDRouterEndpointPickerSubsystem = "llm_d_epp"`；`request_total` · `request_input/output_tokens` · `request_ttft_seconds` · `request_streaming_tpot_seconds` · `average_kv_cache_utilization` · `ready_endpoints` · `plugin_duration_seconds` |
| ^^ | `pkg/epp/metrics/cardinality.go` · `pkg/common/observability/metrics/cardinality.go` | `maxModelLabelValues` / `DefaultFairnessIDLabelLimit = 1000` · `OverflowValue = "other"` |
| ^^ | `pkg/epp/metadata/consts.go` | `FlowFairnessIDKey` · `TTFTSLOHeaderKey` |
| OpenCost v1.122.0 | `core/pkg/opencost/allocation.go` | `Allocation`：`GPUHours` · `GPUCost` · `GPUCostAdjustment` · `GPUCostIdle` · `GPUAllocation{IsGPUShared, GPUUsageAverage, GPURequestAverage}` |
| ^^ | `core/pkg/opencost/allocationprops.go` | `AllocationLabelProp`（`"label:"`） |
| ^^ | `pkg/costmodel/allocation_helpers.go` | `applyGPUsAllocated`（GPUHours = request × hours）· `applyGPUUsageAvg` / `Max` · `applyGPUUsageShared` · `applyNodeCostPerGPUHr`（GPUCost） |
| ^^ | `pkg/costmodel/costmodel.go` | `nvidia.com/gpu.count` / `gpu.shared` 的节点解析；`gpuIdleCost` = 资产 − 分配 |
| ^^ | `pkg/costmodel/metrics.go` · `router.go` · `aggregation.go` | `node_gpu_hourly_cost` · `container_gpu_allocation`；`/allocation/compute` 的 `aggregate` / `includeIdle` / `shareIdle` |
| ^^ | `modules/prometheus-source/pkg/prom/metricsquerier.go` | `queryFmtGPUsRequested`（`nvidia_com_gpu`）· `queryFmtGPUsUsageAvg`（`DCGM_FI_PROF_GR_ENGINE_ACTIVE`）· `queryFmtNodeCostPerGPUHr` |
| ^^ | `pkg/cloud/models/models.go` · `configs/default.json` | `CustomPricing` 的 `GPU` / `SpotGPU` 键；默认 `"GPU": "0.95"` |

Table: 本篇涉及的源码位置

## 十四、自测

1. 分配率 85% 与 `SM_UTIL_RATIO` 35% 各量什么？训练任务 `SM_UTIL_RATIO` 45% 算浪费吗？

   <details markdown="1"><summary>答案</summary>

   分配率：卡被 Pod 申请的比例（调度层）；`SM_UTIL_RATIO`：SM 有 warp 在执行的时间比例（负载层）。不能直接算浪费，要看形状（第五章第 1 节）：全体亮度均匀但只有四成多，多半是通信 / 计算比高，其中 RDMA 没生效的部分归平台、可以回收，RDMA 生效后剩下的由并行策略决定，平台回收不了（第十章说明 2）；一两行和其他行亮度不同，多半有 rank 在拖，全体周期性变暗是 checkpoint 写入，这两种才是平台要查的。

   </details>

2. 开发环境 / notebook 占用的特征是什么？用哪两个指标一眼识别？怎么治？

   <details markdown="1"><summary>答案</summary>

   分配率 100%、`SM_UTIL_RATIO` 接近 0、持续数天；治：放进 HAMi / 时间片共享池、空闲超时自动回收、按分配时间计费。

   </details>

3. OpenCost 要拿到每个 Pod 的 GPU 使用率，dcgm-exporter 要满足哪两个条件？看板按团队切分还要开什么？`SM_UTIL_RATIO` 默认为什么看不到？

   <details markdown="1"><summary>答案</summary>

   一是 Pod 映射（`enrichment.kubernetes`，在集群里默认开）：它查 kubelet 的 pod-resources，给指标加上 `namespace` / `pod` / `container`，OpenCost 靠前两个标签把使用率对到分配。二是名字：OpenCost v1.122.0 查的是旧名 `DCGM_FI_PROF_GR_ENGINE_ACTIVE`，字段表里要把这一行写成旧名，或者在 Prometheus 里用记录规则起别名。按团队切分要开 `sources.kubernetes.pod_labels`，并在 `allow` 里只放 `team` 一类的 label。`SM_UTIL_RATIO` / `SM_OCCUPANCY_RATIO` 在默认字段表里被注释掉了，要在 `config.metrics[].fields` 里列出来（且必须给完整表）。

   </details>

4. 推理服务夜间 KV 占用 10%、`SM_UTIL_RATIO` 20%，但 6 个副本（24 张卡）一直分着——这类浪费归哪篇的机制？改什么？

   <details markdown="1"><summary>答案</summary>

   [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)的扩缩容：缩容阈值与 `minReplicas` 定得太保守、或没有配缩容；改：按 `num_requests_running` 的阈值配缩容，15 分钟稳定窗口后缩到 2 副本（8 张卡），或用 cron 触发器按日夜曲线设 minReplicas，或 PD 分离让 decode 池单独缩。

   </details>

5. FinOps 回路一个月走一圈：月初出什么、对账看什么、改什么、月末看什么？为什么只报总账单没用？

   <details markdown="1"><summary>答案</summary>

   月初出账单（GPU 小时 × 单价，按团队 / 模型 / 租户分摊，靠 Pod label 与 DCGM 的 `pod` 标签）和分解表（50 个点去了哪里）；对账看闲置列、排队成本、每百万 token 成本；改的是配额（《AI 任务调度》）、切分（《GPU 共享与切分》）、扩缩容（《Serving 平台》），或采购；月末看分配率、使用率、有效利用率三个数的变化。总账单分不到人、分不到原因，没人能对应到要改的那个配置。

   </details>

[^q0]: 分两段拆。**`A − E` 的 50 个点**（分配了但没算）的一种典型构成：推理低峰空转约 15、开发环境与 notebook 长期占用约 10、训练的通信与数据等待约 10、排队占位（gang 只起了一部分 Pod）约 5、checkpoint 写入停顿约 3、启动与冷启动约 2；另有约 5 个点是测量上限，memory-bound 的 decode `DRAM_UTIL_RATIO` 高而 `SM_UTIL_RATIO` 低，这部分不是浪费。通信等待里，RDMA 没生效的部分平台可以回收，RDMA 生效后剩下的由并行策略决定。**`1 − A` 的 15 个点**（没分配出去）不在这 50 个点里：碎片约 6、隔离的坏节点约 3、预留与配额过紧约 6。每一项都有可测的指标：按 Pod label 把 DCGM 的 `SM_UTIL_RATIO` 归到任务类型，再配 `vllm:num_requests_running`、`train_comm_wait_ratio`、`train_ckpt_seconds` 与 Kueue 的队列指标。详见[第三章](#三三个数字分配率使用率有效利用率)、[第七章](#七成本模型)、[第十章](#十核心问题50-个百分点去了哪里)。
[^q1]: 推理低峰空转 → [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)（KEDA 阈值、minReplica、缩零）与[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)（低峰改切分）；开发环境长期占用 → [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)（时间片）与[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)（配额加空闲超时）；训练的通信等待 → [《RDMA 进容器》](/rdma-networking-in-containers.html)（RDMA 是否生效、NCCL 走了哪条路），其余是引擎内部的并行策略，不归平台管；排队占位 → [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)（gang scheduling、Kueue 准入）；checkpoint 写入停顿 → [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)（异步保存、存储写带宽）；启动与冷启动 → [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)（镜像体积与预热）、[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)（权重加载）、[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)（扩容时间分解）；测量上限不归任何一篇。成本归因与激励 → 本篇（[第七](#七成本模型)至[九章](#九finops-回路与容量规划)）：按分配计费让人释放，按 `SM_UTIL_RATIO` 出报告让人优化。
