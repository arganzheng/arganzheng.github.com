---
layout: post
series: model-release-and-operations
title: "模型上线与运维（03）：GPU 利用率——分配率和使用率差的 50 个点去了哪"
subtitle: "GPU Utilization: Where Did the Fifty Points Go"
tags: [Kubernetes, GPU, Observability, DCGM, Prometheus, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-18
---

> **更新 @2026-12-31**：本文基于 DCGM Exporter 4.10.0、vLLM v0.35.0、Kueue v0.21.2、llm-d-router v1.1.0、Kubernetes v1.38.0，它们比文章日期新。

月初，财务把上个月的 GPU 账单转给平台组：64 张 H100，115,200 美元。附带一个问题：这些钱花得值不值？

平台组打开 Grafana，能给出三个数字：节点上 `nvidia.com/gpu` 的平均分配率 85%，DCGM 报的平均「GPU 利用率」50%，`DCGM_FI_PROF_SM_UTIL_RATIO` 的集群平均只有 35%。三个数之间差了几十个百分点，没有一张看板能说清这几十个点分别去了哪里、归哪个团队、由哪个机制造成。

数字对不上，是因为 AI 负载让每个环节都有了歧义：

- 「利用率」在 GPU 上至少有三个互不相等的定义；
- 一张卡的指标要归到某个 Pod、某个团队，得穿过 kubelet 的设备分配记录；
- 训练任务等通信的时候，DCGM 的 `GPU_UTIL_RATIO` 报的是 100%。

本篇要回答的核心问题：

> **一个 64 卡集群，监控显示平均分配率 85%、平均 `SM_UTIL_RATIO` 35%。这 50 个百分点的差距分别来自哪里——排队等 gang、训练的通信等待、推理的低峰空转、开发环境的长期占用？[^q0] 每一项对应哪个机制，由哪一篇讲？[^q1]**

版本锚点：DCGM Exporter 4.10.0、vLLM v0.35.0（只用指标名）、Kueue v0.21.2、llm-d-router v1.1.0（Endpoint Picker 的指标）、Kubernetes v1.38.0。kube-state-metrics、cAdvisor、Prometheus 与 OpenTelemetry 只用通行的指标名与概念。各项占比是标注为假设的算例，不是实测。

钱怎样分到团队、下个月改什么，见[《GPU 成本与 FinOps》](/gpu-cost-and-finops.html)。

## 一、总览

要把 50 个点拆开，先得能说出每张卡此刻属于谁、在不在算。所以先讲指标从哪来、怎样归到 Pod 和团队，再用它们定义三个数。然后分别看训练和推理：同样是「没在算」，两边的原因和看法不同。到这里就可以回答核心问题。最后是让这些数可靠的管线，以及把它们装起来的配置。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先让每张卡有归属、有准确的数，再把差距拆到原因
flowchart TB
    subgraph GM["每张卡属于谁、多忙（第二、三章）"]
        direction TB
        C2["<b>指标怎样归到人（第二章）</b><br/>• 硬件、Pod、引擎、请求四层，各由谁采<br/>• 三张表合成一条带 pod、team 的样本<br/>• 开了 MIG 的卡，哪些字段按实例报"]
        C3["<b>三个数（第三章）</b><br/>• GPU_UTIL_RATIO 为什么不是利用率<br/>• 分配率 A、使用率 U、有效利用率 E<br/>• 一天里的形状，指向不同的原因"]
        C2 -->|"有了归属，才能分团队、分任务算"| C3
    end
    subgraph GW["同样没在算，原因不同（第四、五章）"]
        direction TB
        C4["<b>训练（第四章）</b><br/>• 时间线的四种形状<br/>• 找出拖后腿的 rank<br/>• checkpoint、通信各占多少"]
        C5["<b>推理（第五章）</b><br/>• TTFT、TPOT 与 goodput<br/>• 饱和点：再加请求就超时"]
    end
    C6["<b>回答核心问题（第六章）</b><br/>• 50 个点拆成七项，每项怎么测、归哪篇<br/>• 有 5 个点不是浪费"]
    C7["<b>让这些数靠得住（第七章）</b><br/>• 哪些数当时不记就没了<br/>• 采集、基数、trace、日志告警"]
    C8["<b>装起来（第八章）</b><br/>• DCGM 字段表、记录规则、看板"]
    C9["<b>代价与边界（第九章）</b><br/>• 采集开销、归因误差"]
    C3 -->|"差距有多大知道了，差在哪要看负载"| GW
    GW --> C6
    C6 -->|"拆得准不准，看数据全不全"| C7
    C7 --> C8 --> C9
    classDef see fill:#e3f2fd,stroke:#1565c0;
    classDef wl fill:#e8f5e9,stroke:#2e7d32;
    classDef ans fill:#fff3e0,stroke:#ef6c00;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2,C3 see;
    class C4,C5 wl;
    class C6 ans;
    class C7,C8,C9 wrap;
```

**说明**：

- **指标怎样归到人**：DCGM 只知道卡，kubelet 知道卡给了哪个 Pod，API server 知道 Pod 属于哪个团队，三处合起来才有归属（[第二章](#二指标从哪来怎样归到-pod-和团队)）。
- **三个数**：`GPU_UTIL_RATIO` 只说明有没有 kernel 在跑；分配率、使用率、有效利用率各量什么，怎样用 PromQL 算（[第三章](#三三个数分配率使用率有效利用率)）。
- **训练**：从时间线的形状判断是启动、checkpoint、慢 rank 还是通信（[第四章](#四训练任务看什么)）。
- **推理**：副本空着不等于浪费，要对着 SLO 和饱和点看（[第五章](#五推理服务看什么)）。
- **回答核心问题**：50 个点的分解表和瀑布图（[第六章](#六回答核心问题50-个点去了哪里)）。
- **让这些数靠得住**：保留多久、基数怎样控制、trace 和日志补什么（[第七章](#七让这些数靠得住)）。
- **装起来**：`mini-platform/obs/` 的三个文件（[第八章](#八在-mini-platform-里装起来)）。
- **代价与边界**（[第九章](#九代价与边界)）。

本文的章节安排：

| 章 | 主题 |
|---|---|
| 二 | 四层指标各由谁采<br/>DCGM 的字段表与命名<br/>三路 join：卡 → Pod → 团队<br/>MIG、Kueue、vLLM、EPP 的指标 |
| 三 | `GPU_UTIL_RATIO` 与 `PROF_*`<br/>A、U、E 的定义与 PromQL<br/>一天里的形状 |
| 四 | 任务级 GPU 时间线<br/>每 rank 的计算时间<br/>checkpoint 与通信占比<br/>平台与训练框架的分界 |
| 五 | TTFT、TPOT 与 goodput<br/>每副本的饱和点 |
| 六 | 50 个点的分解：占比、测法、对应机制 |
| 七 | 哪些数事后补不了<br/>采集与联邦、高基数<br/>trace、NCCL 与 XID 告警 |
| 八、九 | 三个配置文件<br/>代价与边界 |
| 十、十一 | 小结与自测 |

Table: 本文的章节安排

## 二、指标从哪来，怎样归到 Pod 和团队

### 1. 原生 Kubernetes 缺什么

用[《引擎的需求清单与平台的整体架构》](/ai-platform-engine-requirements-and-architecture.html)里的两个例子来说，这一层要补的是三条，原生 Kubernetes 一条也满足不了：

| 谁要 | 需求 | 原生 Kubernetes 缺什么 |
|---|---|---|
| 32 卡训练任务 | 任务级的 GPU 利用率、每个 rank 的 step 时间、排队时长 | GPU 硬件指标，以及按任务聚合的指标管线 |
| ^^ | 成本按任务分摊到团队 | 卡的单价，以及按标签分摊的规则 |
| TP=2 推理服务 | TTFT / TPOT 的分位数、goodput、每百万 token 的成本 | 引擎指标、网关的 token 计数、成本模型 |

Table: 两类负载对可观测与成本的需求

第一条最要紧，缺在两处：

- **kubelet 与 cAdvisor 不采 GPU 指标**。cAdvisor 的 `container_cpu_usage_seconds_total`、`container_memory_working_set_bytes` 对 GPU 容器同样有效，但没有任何 GPU 对应物；kube-state-metrics 的 `kube_pod_container_resource_requests{resource="nvidia_com_gpu"}` 只知道**请求了几张**，不知道用了多少。
- **扩展资源是不透明的整数**。`nvidia.com/gpu: 2` 在 API 里就是数字 2，哪两张卡、什么型号、MIG 还是整卡、在 K8s 对象里看不到；只有 kubelet 的 pod-resources API（`k8s.io/kubelet/pkg/apis/podresources/v1` 的 `List`）能把 Pod / 容器与设备 ID 对上，而它是一个节点本地的 Unix socket，不是集群级 API。

后果是只能按节点看利用率、按集群算账：任务变慢时只看到「GPU 利用率 100%」，账单来了每个团队都说不是自己用的。

### 2. 四层指标，各由谁采

| 层 | 采集器 / 来源 | 指标前缀 / 名字 | 归属标签怎么来 |
|---|---|---|---|
| 硬件 | DCGM Exporter（DaemonSet，每节点一个）；读驱动 / NVML / 硬件性能计数器 | `DCGM_FI_DEV_*` · `DCGM_FI_PROF_*` | 查 kubelet 的 pod-resources，见[第 4 节](#4-一张卡的指标怎样归到团队) |
| 容器 Pod | kube-state-metrics · cAdvisor（kubelet 内置） | `kube_pod_*` · `kube_node_*` · `container_*` | K8s 对象自带 `namespace` / `pod` / label |
| | Kueue / Volcano 控制器的 `/metrics` | `kueue_pending_workloads` 等 | `cluster_queue` 标签；LocalQueue 级的 `kueue_local_queue_*` 用 `name` / `namespace` |
| 引擎 | vLLM `/metrics`（每副本）· 训练进程或 sidecar | `vllm:*` · 训练框架自定义（`step_time` 等） | Prometheus 服务发现给 `pod` / `namespace`；训练侧自带 `rank` / `job` 标签 |
| 请求 | Endpoint Picker（llm-d-router）· 网关的访问日志 | `llm_d_epp_*` | `model_name` / `target_model_name` / `fairness_id`（租户）/ `priority` |

Table: 四层指标的采集器与归属标签

四层的边界是**谁能采**：硬件层只有 DCGM 能采（它读驱动），容器层只有 kubelet 与 kube-state-metrics 能采（它们读 K8s 对象），引擎层只有引擎自己能采（队列长度、KV cache 在进程内），请求层只有网关能采（租户身份在 HTTP 头里）。任何一层都替代不了另一层。前三层在 Prometheus 里靠 `pod` / `namespace` 这组公共标签 join 起来——这是 DCGM Exporter 的 Pod 映射为什么是整条链的关键一环；请求层的指标不带业务 Pod 的 `pod` 标签，靠 `model_name` 接到引擎层，再按租户的 token 占比二次分摊。

### 3. DCGM Exporter 的字段表

DCGM Exporter 以 DaemonSet 跑在每个 GPU 节点上，通过 DCGM host engine 读 NVML 与硬件性能计数器。暴露哪些字段由配置文件的 `metrics[]` 决定，每一组二选一：

- `file`：指向一份 CSV，每行是"DCGM 字段名, Prometheus 类型, 帮助文本"，以 `#` 开头的行是注释。默认是镜像里的 `/etc/dcgm-exporter/default-counters.csv`。
- `fields`：直接在 YAML 里逐条写 `name` / `prometheus_type` / `help`。

**默认表里 `DCGM_FI_PROF_SM_UTIL_RATIO` 与 `DCGM_FI_PROF_SM_OCCUPANCY_RATIO` 是被注释掉的**，ECC 与 NVLink 错误计数也是。要用它们，在 Helm 的 `config.metrics[].fields` 里自己列。`metrics` 是列表，Helm 会整个替换，所以要给出**完整**的字段表，不能只写新增的几行。[第八章](#八在-mini-platform-里装起来)的 `dcgm-values.yaml` 就是这么做的。

> [!NOTE] 指标名就是你在配置里写的那个字符串
>
> Exporter 先把名字解析成 DCGM 的字段编号去取数，输出时用的仍是配置里的原文。旧名字还能解析，所以同一个字段写旧名就输出旧名，写新名就输出新名。
>
> - **只改了名字的字段**，新旧两名是同一个编号，例如 `PROF` 系列。两个名字都写上，exporter 会报 `conflicting definitions for DCGM field ID …` 并拒绝启动，只能二选一。
> - **换了单位的字段**，新旧两名是两个编号，例如 `DCGM_FI_DEV_DEC_UTIL_RATIO`（0–1）和 `DCGM_FI_DEV_DEC_UTIL`（百分比）。两个可以同时写，各按各的单位输出。
>
> [给 OpenCost 供数](/gpu-cost-and-finops.html#3-让-opencost-取到使用率)时，这两条都要用到。

**名字自带单位**：`_RATIO` 是 0–1，`_BYTES`、`_HERTZ`、`_JOULES_TOTAL` 就是字节、赫兹、焦耳，查询里不用再除 100 或换算 MiB。exporter 4.9.0 起（GPU Operator v26.7.3 起自带）用这套名字，更早版本的名字和单位都不同，拿来看板或告警先核对名字；`PROF` 系列里 PCIe 与 NVLink 收发的 `_PER_SECOND` 后缀到 4.10.0 才加。正文里省掉 `DCGM_FI_DEV_` / `DCGM_FI_PROF_` 前缀，写成 `SM_UTIL_RATIO`、`GPU_UTIL_RATIO` 这样。

### 4. 一张卡的指标怎样归到团队

DCGM 只知道卡，不知道卡给了谁。这份归属要从另外两个地方拿：

![三张表合成一条带归属的指标](/img/in-post/gpu-utilization-where-did-fifty-points-go-three-table-join.svg)

**说明**：

- **kubelet 的 pod-resources** 知道每个 Pod、每个容器分到了哪些设备 ID。它是节点本地的 socket，所以这次对账只能在节点上做，由 DCGM Exporter 里的 `PodMapper` 完成。
- **API server** 知道 Pod 的 label，团队、项目、队列都写在 label 里。
- **没有对上 Pod 的卡就是没分配出去的卡**，第三章的分配率靠它来数。

合成之后，一条样本同时回答哪张卡、在哪个节点、给了谁、属于哪个团队、此刻多满：

```text title="带归属标签的一条样本"
DCGM_FI_PROF_SM_UTIL_RATIO{gpu="3",UUID="GPU-…",hostname="node-7",
    pod="train-0",namespace="team-a",container="pytorch",team="team-a"} 0.41
```

具体的调用关系：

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

**说明**：

- **Pod 三个标签**由 `enrichment.kubernetes` 控制，默认 `auto`，在集群里跑就开启。`PodMapper`（`internal/pkg/transformation/kubernetes.go`）经挂载的 socket 调 `PodResourcesListerClient.List`，再按 `sources.kubernetes.gpu_id_type`（`uid` 或 `device-name`，默认 `uid`）和 DCGM 看到的卡对上。kubelet 侧的记录来自 device manager 的分配状态。
- **Pod label** 由 `sources.kubernetes.pod_labels.enabled: true` 打开。名字里的 `.`、`/`、`-` 换成 `_`：`team` 还是 `team`，`app.kubernetes.io/name` 变成 `app_kubernetes_io_name`。只有和内置标签重名时（例如 Pod 上有个叫 `gpu` 的 label）才加 `pod_label_` 前缀。

几个相关的键：

- **`pod_labels.allow`**：一组正则，限定哪些 label 进指标。开了 `enabled` 就必须非空，留空 exporter 不启动；真要全部放行得明写 `".*"`。每多放一个 label 就多一份时序，[第七章第 3 节](#3-高基数加一个标签之前先数它有几个值)会算这笔账。
- **`pod_uid: true`**：加 `pod_uid` 标签。
- **`kubernetes.rbac.create`**：Helm 顶层的键，不在 `config` 里。上面两项任一打开，chart 就建一个只读 Pod 的 ClusterRole，并给 Pod 挂上 token。
- **`metrics[].enrichment.dra: true`**：同时识别 DRA 分配的设备（`dra.go`，标签 `dra_claim_name` 等），对应[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的 `ResourceClaim` 路线。

### 5. 开了 MIG 的卡

GPU 实体固定带 `gpu`（索引）、`UUID`、`pci_bus_id`、`device`、`modelName`、`hostname` 几个标签，MIG 实例额外带 `GPU_I_PROFILE` 与 `GPU_I_ID`。开了 MIG 的卡，字段分成两类：

| 层级 | 字段 | 每张物理卡报几条 | `GPU_I_*` 标签 |
|---|---|---|---|
| 实例级 | `FB_USED_BYTES`、`FB_FREE_BYTES`、`SM_UTIL_RATIO`、`TENSOR_UTIL_RATIO`、`DRAM_UTIL_RATIO`、`GR_ENGINE_UTIL_RATIO` | 每个 MIG 实例一条 | 有 |
| 整卡级 | `GPU_UTIL_RATIO`、`MEMORY_UTIL_RATIO`、时钟、温度、功耗、能耗、PCIe | 整张卡只有一条 | 没有 |

Table: 开了 MIG 的卡上，实例级字段与整卡级字段

整卡级的那一条对不到某个实例，也就没有 `pod` 标签。所以 **MIG 卡上不能用 `GPU_UTIL_RATIO` 数有几份分出去了，也不能把整卡功耗直接记到某个实例头上**。

### 6. 容器层：请求了几张卡，排队等了多久

容器层不采 GPU 的运行数据，但分配率和所有分摊维度都从这里来。

**请求了几张卡**：kube-state-metrics 把 Pod 的 `resources.requests` 展开成 `kube_pod_container_resource_requests{namespace,pod,container,node,resource,unit}`，`nvidia.com/gpu` 写成 `resource="nvidia_com_gpu"`；节点侧是 `kube_node_status_allocatable` 与 `kube_node_status_capacity`。

- **MIG** 的 `mixed` 策略（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）会让资源名变成 `nvidia_com_mig_1g_5gb` 一类，要按实例数算，或换用第三章基于 DCGM 的算法。
- **HAMi** 的 `nvidia.com/gpumem` / `gpucores` 要按显存或算力份额折算，本篇的 PromQL 只处理整卡与 MIG。

**排队等了多久**：来自 Kueue 控制器（`pkg/metrics/metrics.go`）：

| 指标 | 含义 |
|---|---|
| `kueue_pending_workloads{cluster_queue,status}` | 排队的任务数。`status` 是 `active`（在准入队列里）或 `inadmissible`（尝试过准入失败，等集群变化再试） |
| `kueue_admission_wait_time_seconds{cluster_queue,priority_class}` | 从创建或重新入队到准入的直方图 |
| `kueue_admitted_active_workloads` | 在跑的任务数 |
| `kueue_cluster_queue_resource_usage` / `_nominal_quota` | 队列用量与名义配额，两者之比是队列的配额使用率 |
| `kueue_cluster_queue_resource_reservation` / `_resource_pending` | 已预留的量；还没分配到 flavor 的请求量 |

Table: Kueue 的排队与配额指标

用它们要注意两点：

- **后两行默认不输出**，要在 Kueue 的 `Configuration` 里打开 `metrics.enableClusterQueueResources: true`；不开的话，后面算配额使用率的规则没有数据，也不会报错。
- **控制器开多副本时要去掉 `follower`。**这些指标带 `replica_role`（`leader` / `follower` / `standalone`），直接求和会把同一个队列加两遍。

### 7. 引擎层：`vllm:*` 与训练框架

vLLM 的指标在 `vllm/v1/metrics/loggers.py` 的 `PrometheusStatLogger` 里定义，全部带 `model_name` 与 `engine` 两个标签（DP 多引擎时每个引擎一份，由 `vllm/v1/metrics/utils.py` 的 `create_metric_per_engine` 生成）。按用途分三组：

| 组 | 指标 | 类型 / 说明 |
|---|---|---|
| 状态 | `vllm:num_requests_running` · `vllm:num_requests_waiting` | Gauge；扩缩容（[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)）与路由（[《模型网关》](/model-gateway-replica-routing-and-canary.html)）的输入 |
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

各指标在线上怎样读、怎样定告警，见[《线上调优》](/tuning-from-symptoms-to-parameters.html#五上线以后看什么)。

**训练框架没有统一的指标规范。**平台把训练进程当黑盒，只约定一组它必须暴露的指标，由训练脚本用 `prometheus_client` 暴露，或写本地 JSONL 由节点上的 sidecar 转换。`mini-platform` 约定的最小集合（名字是自定的）：

| 指标 | 类型 | 用来看什么 |
|---|---|---|
| `train_step_seconds{job,rank}` | gauge | 最近一步的耗时 |
| `train_compute_seconds{job,rank}` | gauge | 最近一步里不含通信等待的计算时间，找慢 rank 用 |
| `train_step_total{job,rank}` | counter | 进度 |
| `train_last_step_timestamp_seconds{job}` | gauge | 发现停住 |
| `train_loss{job}`、`train_tokens_per_second{job}` | gauge | 训练是否正常 |
| `train_ckpt_seconds{job,phase}` | gauge | 保存与加载 checkpoint 的耗时 |
| `train_comm_wait_ratio{job}` | gauge | 通信等待占一步的比例 |

Table: 训练进程要暴露的最小指标集

### 8. 请求层：EPP 与网关

只有请求层知道一个请求是哪个租户的。llm-d-router v1.1.0 的 EPP 以 `llm_d_epp` 为前缀给出一组带租户的指标（`pkg/epp/metrics/llm_d_router_metrics.go`）：

| 看什么 | 指标 |
|---|---|
| 请求数、错误、耗时 | `llm_d_epp_request_total`、`_request_error_total`、`_request_duration_seconds` |
| token 数 | `llm_d_epp_request_input_tokens`、`_request_output_tokens`、`_request_cached_tokens` |
| 延迟 | `llm_d_epp_request_ttft_seconds`、`_request_streaming_tpot_seconds`、`_request_streaming_itl_seconds` |
| 整个池 | `llm_d_epp_average_kv_cache_utilization`、`_average_queue_size`、`_average_running_requests`、`_ready_endpoints` |

Table: EPP 的指标

**说明**：

- 前三行带 `model_name`、`target_model_name`、`fairness_id`、`priority`、`api_surface` 标签。`fairness_id` 就是[租户标识](/multi-tenancy-and-token-quotas.html#1-epp-读哪些控制头)：`llm_d_epp_request_output_tokens_sum` 按它求和，就是每个租户的输出 token 数。
- 最后一行是 EPP 从各副本的 `vllm:*` 拉来再聚合的，是引擎层指标在请求层的投影。
- v1.1.0 只有 `llm_d_epp_*` 一套前缀，`inference_objective_*` 与 `inference_pool_*` 已经删除；还在查它们的看板，面板会是空的。

EPP 看不到的部分在网关的访问日志里：被限流拒绝的请求不会到 EPP；流式响应中途断开的请求，EPP 记的 `output_tokens` 是断开前已生成的数。**租户用量以网关侧为准、引擎侧为对账**，两边的 token 总数差不应超过几个百分点；差得多，说明有请求绕过网关直连了引擎，这本身就要告警。

## 三、三个数：分配率、使用率、有效利用率

### 1. `GPU_UTIL_RATIO` 为什么不是利用率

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

三个"活跃"指标在同一张卡上是逐级包含的：有 Tensor core 在算就一定有 SM 有 warp，有 SM 有 warp 就一定有 kernel 在跑，反过来都不成立。把开篇那个集群的 85%（分配率）、50%（`GPU_UTIL_RATIO`）与 35%（`SM_UTIL_RATIO`）画成逐级变短的条，每一级的差距各有一类来源：

![分配率、GPU_UTIL_RATIO、SM_UTIL_RATIO、TENSOR_UTIL_RATIO 的逐级差距](/img/in-post/gpu-utilization-where-did-fifty-points-go-utilization-levels.svg)

**说明**：四段差距各有各的来源。

- **100% → 分配率**：没分配出去的卡。
- **分配率 → `GPU_UTIL_RATIO`**：分配了，但卡上什么都没跑，例如低峰空转、开发环境占着。任务在跑时 kernel 之间等 CPU 的空隙也在这一段。
- **`GPU_UTIL_RATIO` → `SM_UTIL_RATIO`**：卡看起来在忙，但 SM 大多空着。训练的通信等待、推理的小批量 decode 都藏在这里，kernel 末尾最后一波 CTA 填不满全部 SM，也算在这里。
- **`SM_UTIL_RATIO` → `TENSOR_UTIL_RATIO`**：对训练是正常开销。decode 吃满的是 HBM 带宽，`TENSOR_UTIL_RATIO` 本来就低，要换 `DRAM_UTIL_RATIO` 看。

该看哪一个，取决于负载：

| 负载 | 看什么 |
|---|---|
| 训练、prefill | `TENSOR_UTIL_RATIO` |
| decode | `DRAM_UTIL_RATIO` |
| 跨负载比较 | `SM_UTIL_RATIO`，对两类负载都有意义；本篇的三个数用它 |

Table: 不同负载该看哪个字段

`GPU_UTIL_RATIO` 高而 `SM_UTIL_RATIO` 低，是「分配了但没算满」最直接的证据。

### 2. 三个数的定义

| 数字 | 定义 | 视角 |
|---|---|---|
| 分配率 A | 已分配的 GPU 数 / 集群可分配的 GPU 数 | 调度视角："给出去了多少" |
| 使用率 U | 已分配 GPU 上 `SM_UTIL_RATIO` 的平均 | 引擎视角："给出去的算得多满" |
| 有效利用率 E | 全部 GPU 上 `SM_UTIL_RATIO` 的平均 ≈ A × U | 平台视角："买来的算了多少" |

Table: 分配率、利用率与效率的定义

`E ≈ A × U` 可以画成一块面积：把横轴画成卡的份额、纵轴画成已分配卡上"在算"的时间份额，E 就是一块矩形的面积，两段差距是围着它的两块空白（数字用开篇的 85% / 35%）：

![E ≈ A × U：矩形面积与两块空白](/img/in-post/gpu-utilization-where-did-fifty-points-go-allocation-area.svg)

三个数都按时间平均（一天、一月），也都可以按 namespace、队列、团队切分。两段差距就是平台能改进的空间：`1 − A` 是**没给出去的**（碎片、预留、隔离的坏节点、配额设置过紧），`A − E = A(1 − U)` 是**给出去了但没算的**（排队占位、通信等待、低峰空转、开发环境挂着）。开篇的 85% 与 35% 就是 A 与 E；由此 U = 35 / 85 ≈ 41%，[第六章](#六回答核心问题50-个点去了哪里)把 `A − E = 50` 个点分解到原因。

### 3. 用 PromQL 算出来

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

按团队切分，在 `avg by (team)` 或 `count by (namespace)` 上做同样的事；按队列切分，要把 Pod 的 `kueue.x-k8s.io/queue-name` label（Kueue 用它把 Job 送进 `LocalQueue`）放进 DCGM Exporter 的 `pod_labels.allow`，它会以 `kueue_x_k8s_io_queue_name` 的名字出现在 DCGM 指标上。[第八章](#八在-mini-platform-里装起来)的 `prometheus-rules.yaml` 把这些做成 recording rules，`grafana-dashboard.json` 把 A、U、E 三条线画在同一张图上。

### 4. 一天里的形状，比均值说得多

三条线画在一天的时间轴上，不同的原因有不同的形状：

- **A 高而平、E 有明显日夜周期**：推理服务按峰值常驻，低峰空转——[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)的扩缩容与缩零，或[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)的切分把低峰的卡让出来。
- **A 有阶梯、每个阶梯的前几分钟 E 为零**：训练任务启动期（拉镜像、加载 checkpoint、rendezvous）——[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的镜像体积与[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的 checkpoint 读吞吐。
- **A 长期 100%、`kueue_pending_workloads` 不为零、E 在 40% 附近**：卡是满的但算得不满，配额把任务挡在外面而里面的任务在等通信——[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的配额与[《RDMA 进容器》](/rdma-networking-in-containers.html)的网络，两边都有事做。
- **某些 namespace 的 A 全天不变、E 接近零**：开发环境与 notebook 占着卡——[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)的时间片，或[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的配额与超时回收。
- **U 在某个 job 上显著低于同类 job**：有 rank 在拖，或者数据供不上，见[第四章](#四训练任务看什么)。

形状只说明该往哪查，不是结论。训练和推理要各自再看一层。

## 四、训练任务看什么

### 1. 任务级的 GPU 时间线

训练任务是一组 Pod，平台看它的第一张图是**这个 job 的全部卡在时间轴上的 `SM_UTIL_RATIO` / `TENSOR_UTIL_RATIO` 热力图**：横轴时间、纵轴 rank（或 `pod` + `gpu`），颜色是活跃度。用 `job` label（Kubeflow Trainer 的 `TrainJob` 会给 Pod 打 `jobset.sigs.k8s.io/jobset-name` 一类的 label，进 DCGM 的 allowlist）过滤 DCGM 指标即可。它一眼能看出四种形态：

| 形态 | 含义 | 对应 |
|---|---|---|
| 全体在启动后 N 分钟才亮 | 拉镜像 · 加载 checkpoint · rendezvous | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)镜像体积；[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)存储读吞吐 |
| 全体周期性同时变暗数十秒 | checkpoint 写入（同步保存） | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的异步 checkpoint |
| 一两行持续比其他行暗 | 有 rank 在拖：它的 GPU 常在等数据或 CPU，其余 rank 在等它。如果是降频造成的慢，它会一直在算，反而比其他行亮 | 数据读取、CPU 争用、该节点的链路；是不是它，用第 2 节的计算时间确认 |
| 全体亮度均匀但只有 40% | 通信 / 计算比高，或 kernel 小 | 引擎内部（并行策略 / 批大小），平台层只能提供 RDMA |

Table: 任务级 GPU 时间线的几种形态

![任务级 GPU 时间线的四种形态：rank × 时间的 SM_UTIL_RATIO 热力图示意](/img/in-post/gpu-utilization-where-did-fifty-points-go-timeline-shapes.svg)

**说明**：

- 横向看一行是一个 rank 的一生，纵向看一列是同一时刻全体 rank：前三种形态是「列」或「行」上的异常，第四种是整张图一样亮但亮度不够。
- 竖条是全体同时停，原因在共享的东西上（存储、启动）；横条是一个 rank 拖住全体，原因在那一个节点上。图里画的是「等数据」的那种，偏暗；降频的 rank 偏亮。
- 第四种平台能做的只有确认 RDMA 生效，剩下的是并行策略与批大小，归引擎。

这张图的价值是把"任务 MFU 只有 30%"从一个数字变成一种形状；形状决定该找平台还是找算法。

### 2. 哪个 rank 在拖：比计算时间，不比 step 时间

同步训练里，每一步都要等最慢的 rank。所以 rank 17 一慢，**所有 rank 的 step 时间会一起变长**，看 `train_step_seconds` 只知道任务变慢了，看不出是谁。要比的是不含通信等待的那一段：

| | 自己计算 | 等其他 rank | 这一步合计 |
|---|---|---|---|
| rank 17 | 5.7 秒 | 0.3 秒 | 6.0 秒 |
| 其余 rank | 4.5 秒 | 1.5 秒 | 6.0 秒 |

Table: 一个慢 rank 的一步（假设的数字）：step 时间相同，计算时间才分得出来

训练进程按[第二章第 7 节](#7-引擎层vllm-与训练框架)的约定暴露 `train_compute_seconds{job,rank}`，两条查询就够了：

```text title="找慢 rank 的 PromQL"
# 有没有 rank 在拖：最慢的比中位数高 20% 以上
max(train_compute_seconds{job="x"}) / quantile(0.5, train_compute_seconds{job="x"}) > 1.2
# 是谁
topk(3, train_compute_seconds{job="x"})
```

计时要等 GPU 真正做完：用 CUDA event 记时间，或者在通信之前同步一次，否则量到的只是提交 kernel 的时间。框架把通信和反向叠在一起、拆不出计算时间时，反过来看等待时间：**等得最少的那个 rank，就是别人在等的那个**。

找到 rank 以后，再用 `rank → pod → hostname / gpu` 的映射（DCGM 的 `pod` 标签反查）落到具体的卡，看它的 `DCGM_FI_DEV_SM_CLOCK_HERTZ`（降频）、`DCGM_FI_DEV_PCIE_REPLAY_TOTAL`（PCIe 重放）、`DCGM_FI_DEV_XID_ERROR`。平台侧的原因多半是这三个之一，或者是该节点的 RDMA 网卡（[《RDMA 进容器》](/rdma-networking-in-containers.html)的 IB 计数器，不在 DCGM 里）。

平台不解释每个 rank 的计算为什么要 4.5 秒，那是引擎内部；平台负责的是「为什么 rank 17 要 5.7 秒，而其他是 4.5 秒」。

变慢之后怎样一步步定位，见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html#五变慢step-从-12-秒变成-40-秒)。

### 3. checkpoint 与通信各占多少

**checkpoint 耗时**：`train_ckpt_seconds{job,phase="save"}` 每次保存记一个值，与[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的算术对照：70B 模型约 1 TB 的状态、要求 1 分钟写完，对应约 17 GB/s 的聚合写带宽；如果实测是 4 分钟，要么存储带宽不够，要么没做分布式 / 异步保存。它在 GPU 时间线上就是"全体周期性变暗"的那些竖条，宽度乘以频率乘以卡数就是 checkpoint 花掉的 GPU 小时。

**通信占比**在平台层没有直接指标——NCCL kernel 与计算 kernel 都计入 `SM_UTIL_RATIO`，只是通信 kernel 小、等对端时只占少数 SM，数值低但不为零，单看 `SM_UTIL_RATIO` 分不出两者。间接的办法有两个：`DCGM_FI_PROF_TENSOR_UTIL_RATIO` 与 `SM_UTIL_RATIO` 的比值（通信 kernel 不用 Tensor core，比值越低通信占比越高）；`DCGM_FI_DEV_NVLINK_THROUGHPUT_BYTES_PER_SECOND` 与 `DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND` 的流量形状（通信阶段有流量、计算阶段没有）。精确的分解要靠训练框架的 timer 输出——那是引擎侧的事，平台只要求它把"通信等待时间占比"作为一个指标暴露出来（约定名 `train_comm_wait_ratio{job}`），[第六章](#六回答核心问题50-个点去了哪里)的分解表要用它。

### 4. 平台管到哪里为止

平台对训练任务的可观测到此为止：硬件层全采、Pod 层全采、引擎层只采**约定的最小指标集**。不去解析训练框架的日志格式、不去读 TensorBoard 的事件文件、不去猜并行策略。原因是训练框架多、版本变化快、每个团队的脚本都不同；平台若依赖它们的内部格式，每次框架升级都要跟着改。约定一个指标接口（名字、标签、语义）并写进任务提交的规范里，是平台与引擎之间正确的边界——这也是[《引擎的需求清单与平台的整体架构》](/ai-platform-engine-requirements-and-architecture.html)"引擎的需求清单"反过来的那一面：平台对引擎的需求清单。

## 五、推理服务看什么

### 1. TTFT、TPOT 与 goodput

推理服务的 SLO 由两个分位数定义：TTFT p95 ≤ X（用户看到第一个字要多久）、TPOT p95 ≤ Y（之后每个字的间隔）。两者对资源的要求相反：TTFT 由 prefill 决定，是 compute-bound，要 Tensor core；TPOT 由 decode 决定，是 memory-bound，要 HBM 带宽；批大小增大让 TPOT 变差但吞吐变好。**goodput** 是单位时间内**同时满足两个 SLO** 的请求数——它才是容量的度量，吞吐（token/s）不是。一个把批大小推到极限的副本吞吐最高，但 TPOT 越线，goodput 反而可能低于批小一点的配置。

从 vLLM 指标算 goodput 没有直接的办法（引擎不知道 SLO），有两条近似：一是用 `vllm:e2e_request_latency_seconds_bucket{le="X"}` 的计数除以 `_count`，得到"端到端在 X 秒内完成"的比例，乘以 `rate(vllm:request_success_total)` 得到近似 goodput；二是在 EPP 或网关侧按请求判定——llm-d-router 的 `llm_d_epp_request_ttft_seconds` 与 `llm_d_epp_request_streaming_tpot_seconds` 两个直方图带 `fairness_id`，可以按租户分别算 TTFT 和 TPOT 的达成率。两个独立的直方图算不出「同一个请求两项都达标」的比例，要准确的 goodput，得在网关的访问日志里逐请求判定。请求还可以用 `x-llm-d-slo-ttft-ms` 头（`TTFTSLOHeaderKey`）自带 SLO。以 EPP 侧为准，因为它从收到请求算起，包含了排队与路由的时间，比引擎侧更接近用户看到的延迟；客户端到网关这一段仍不在内。

### 2. 每副本的饱和点

一个副本不忙，不一定是浪费：为了守住延迟，它本来就不能跑满。能跑到多满，由**饱和点**决定：在它之前加请求，TTFT 与 TPOT 几乎不变、吞吐线性上升；过了它，`vllm:num_requests_waiting` 开始非零、`vllm:kv_cache_usage_perc` 接近 1、TTFT 陡增。它是这个模型、这种硬件、这组引擎参数下的常数，压测一次就能得到，做法见[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)。

有了它，才分得清两种「空着」：

- **并发远低于饱和点**：副本多了，低峰该缩。
- **并发已经在饱和点附近、`SM_UTIL_RATIO` 仍然只有三四成**：这是 decode 的正常样子，不能再往里加请求。

饱和点随三件事变：量化（FP8 权重占的显存少，留给 KV cache 的空间更多，饱和点更高）、PD 分离（prefill 与 decode 各自的饱和点独立，第八章）、prefix cache 命中率（`vllm:prefix_cache_hits_total / queries_total` 高时 prefill 负担轻）。任何一项变了都要重测。换模型版本时，饱和点即使没变，回答变长也会让需要的副本变多，算法见[《评测与发布》](/model-evaluation-and-release.html)的「新版本要多少卡」一章。

## 六、回答核心问题：50 个点去了哪里

回到开篇的问题：64 卡、A = 85%、E = 35%。15 个点没分配出去（`1 − A`），50 个点分配了但没算（`A − E`）。下面的分解是**一种典型的构成**，每个团队的比例不同，但每一项都有一个可以测量的指标——分解的意义在于每一项都能被单独观察、单独归到一篇：

| 去向 | 典型占比 | 怎么测（Prometheus） | 对应篇 / 机制 |
|---|---|---|---|
| **A − E = 50 个点（分配了但没算）** |  |  |  |
| 推理低峰空转 | ~15 | 推理 namespace 的 (A − E) 在夜间 / 周末的积分；`vllm:num_requests_running` 接近 0 而 Pod 仍 Running | [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)：KEDA 阈值 · minReplica · 缩零；[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：低峰改切分 |
| 开发环境与 notebook 长期占用 | ~10 | dev namespace 的 A 全天恒定、`SM_UTIL_RATIO` < 5%；`FB_USED_BYTES` 只有 CUDA context 的几 GB | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：时间片；[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：配额 + 空闲超时 |
| 训练的通信与数据等待 | ~10 | 训练 job 的 `TENSOR_UTIL_RATIO / SM_UTIL_RATIO` 比值低<br/>`train_comm_wait_ratio`<br/>NVLINK / PCIE 流量呈周期性 | [《RDMA 进容器》](/rdma-networking-in-containers.html)：RDMA 是否生效 · NCCL 走了哪条路；引擎内部的并行策略（不归平台管） |
| 排队占位（部分调度的 gang） | ~5 | 没有 gang 时：job 的部分 Pod Running 而其余 Pending，Running 的 `SM_UTIL_RATIO` = 0；有 Kueue 时应为 0，否则查 AdmissionCheck 与 Pod 启动失败 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：gang scheduling · Kueue 准入 |
| checkpoint 写入停顿 | ~3 | `train_ckpt_seconds` × 频率 × 卡数；GPU 时间线上的周期性竖条 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)：异步 DCP · 存储写带宽 |
| 启动与冷启动 | ~2 | Pod 从 Scheduled 到 Ready 的时间 × 卡数（`kube_pod_status_ready` 与 scheduled 时间差）；推理副本扩容期间 `vllm:*` 尚无数据 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)：镜像体积 · 预热<br/>[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)：权重加载<br/>[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)：扩容时间分解 |
| 测量上限（不可回收） | ~5 | memory-bound 的 decode 与小 batch 下 `SM_UTIL_RATIO` 本来到不了 100%，推理约占 2 点、训练约占 3 点；`DRAM_UTIL_RATIO` 高而 `SM_UTIL_RATIO` 低 | 不属于任何一篇：换 `DRAM_UTIL_RATIO` 看 decode，这部分不是浪费 |
| **1 − A = 15 个点（没分配出去）** |  |  |  |
| 碎片 | ~6 | 节点上 allocatable − requests 的余量之和，且这些余量凑不出任何 pending 任务的需求 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：binpack · 拓扑感知 · 队列的 flavor 划分 |
| 隔离的坏节点 | ~3 | cordoned / tainted 节点上的 GPU 数；XID 告警后未恢复的节点。已被 device plugin 标为不健康的单张卡不在这里，它已经从 allocatable 里减掉了 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)：驱动；本篇[第七章第 5 节](#5-日志xid-与-nccl)的隔离动作 |
| 预留与配额过紧 | ~6 | `kueue_cluster_queue_nominal_quota − resource_usage` 的和大于 0 且 pending 非零 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：配额与 cohort 借用 |

Table: 50 个百分点的去向与测法

![50 个百分点的去向：从有效利用率 35 到 100 的瀑布](/img/in-post/gpu-utilization-where-did-fifty-points-go-fifty-points.svg)

**说明**：

**1、推理低峰与开发环境合起来占了一半。**它们也是最容易回收的——参数级的改动（KEDA 阈值、时间片、空闲超时），不需要改架构。

**2、训练的通信等待是平台与引擎共同的责任。**平台保证 RDMA 生效、拓扑对齐（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)、[《RDMA 进容器》](/rdma-networking-in-containers.html)），剩下的比例由并行策略决定，平台看板上要把这两部分分开：先看 RDMA 有没有生效：节点的 IB 计数器在训练时应当增长，NCCL 日志里应当是 `NET/IB` 而不是 `NET/Socket`。没生效是平台的问题，这部分可以回收（NVLink 流量低而 PCIe 高说明的是另一件事：同一台机器里的卡没有走 NVLink）；RDMA 生效仍然在等，是引擎的问题，平台回收不了。

**3、有 5 个点不是浪费。**用 `SM_UTIL_RATIO` 做统一尺度的代价是它低估 memory-bound 负载，decode 服务要用 `DRAM_UTIL_RATIO` 复核。把"不可回收"的部分明确标出来，团队才不会追一个到不了的目标。

**4、`1 − A` 那 15 个点里有 6 个是配额设置，不是硬件。**配额过紧的队列在账单上表现为"闲置"，在 Kueue 上表现为别的队列在排队——这两个信号要放在同一张看板上，才会被同时看到。

分解完之后，每一项都成了某个机制的一个待办。这就是可观测层的作用：它自己不省一张卡，但它决定了集群和服务上的哪个开关该动。

> [!NOTE] 两种「排队」不是一回事
>
> 表里的 5 个点是**占着卡在等**：一个 gang 只起了一部分 Pod，起来的那些占了卡、等其余的。任务在 Kueue 里排队时还没有占卡，不会出现在这 50 个点里，它的代价是人和项目在等。

## 七、让这些数靠得住

分解表里每一行都依赖某个指标。有的指标当时没记，事后就补不回来。

### 1. 哪些数当时不记就没了

调度、存储、服务留下的是**对象**，可以 `kubectl get` 出来慢慢看；可观测处理的是**数**，过了就没了。下面按「事后还能不能补」来排：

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

- **只有最后两行是事后能算的。**所以先确认这些数有没有收下来，再谈怎么画看板：看板随时能补，数据补不回来。
- **分摊维度最容易悄悄丢。**label 不在 `pod_labels.allow` 里、Pod 已经删了、租户太多被折叠成 `other`，每一种都让一笔 GPU 小时归不了队，而总数还是对的。租户折叠有计数器可以告警，另外两种要主动核对「各团队之和」与「集群总量」。
- **50 个点里每一段的证据来自不同的信号**：排队占位看 Pod 状态，通信等待看硬件指标加日志，低峰空转看引擎进程的指标，开发环境看分配记录。缺一类，那一段就只能猜。
- **告警和对账要的寿命差三个数量级**：告警只要几小时，要近、要快、可以丢；同比对账要 13 个月，要全、可以慢。一套存储很难同时满足，这是下一节分两层的原因。

### 2. 采集：节点内补标签，中心长期存

一个 64 卡的集群，DCGM Exporter 默认每 30 秒（配置里的 `metrics[].every`）暴露每张卡二三十个字段，加上每个 vLLM 副本上百条时序（直方图每个桶一条）、kube-state-metrics 与 Kueue，总量在几万条时序的量级，单个 Prometheus 轻松承受。规模上去以后（几百节点、几千副本）两条路：**联邦**——每个集群或每个区一个 Prometheus，中心 Prometheus 通过 `/federate` 只拉聚合过的 recording rules（三个数字、按团队的 GPU 小时），原始时序留在边缘；**agent 模式**——边缘 Prometheus 以 `--agent` 运行，不存储、只抓取并通过 remote write 推到中心的长期存储（Thanos、Mimir、VictoriaMetrics 一类）。成本核算需要**至少 13 个月**的保留期（同比对账），这是长期存储的理由；而告警只需要几小时的窗口，放在边缘就近评估。

![采集器的位置：一台 GPU 节点内、集群级组件、Prometheus agent 与中心存储](/img/in-post/gpu-utilization-where-did-fifty-points-go-collector-locations.svg)

**说明**：

- **①** 是 Prometheus 主动去抓。被抓的端点分在三处：Pod 里（vLLM、训练进程）、每台 GPU 节点上（DCGM Exporter 的 `:9400/metrics`、kubelet 的 cAdvisor）、集群级组件上（kube-state-metrics、Kueue 控制器、EPP）。
- **②** 和 **③** 都发生在节点内部。DCGM Exporter 一边读驱动与硬件计数器，一边向 kubelet 的 pod-resources socket 查每张卡分给了哪个 Pod；这个 socket 只在节点本地能访问，所以硬件指标的 `pod` 标签必须在节点内补上，出了节点就补不了。
- **④** 是 agent 模式的写法：集群内只抓不存，13 个月的保留期、成本引擎和看板的查询都落在中心存储上。

Prometheus 的 ServiceMonitor（dcgm-exporter Helm 的 `serviceMonitor.enabled`、`interval`、`relabelings`）是接入点。一个常用的 relabel：把 `__meta_kubernetes_pod_node_name` 写进 `nodename`，这样 DCGM 的 `hostname` 与 kube-state-metrics 的 `node` 能 join。

四层汇到同一条管线，再分给看板、告警和成本：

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

### 3. 高基数：加一个标签之前，先数它有几个值

时序数 = 指标数 × 标签值组合数。AI 负载在三处容易失控：

- **Pod label 全量进 DCGM 指标**。Pod 上常有十几个 label（`app`、`pod-template-hash`、`controller-revision-hash`、`batch.kubernetes.io/job-name`……），其中 `pod-template-hash` 与 `job-name` 每次部署都变。把 `pod_labels.allow` 写成 `".*"`，每张卡每次调度到新 Pod 就产生一组新时序，旧的变成"陈旧但仍在索引里"的时序。**只放分摊需要的 label**（`team`、`project`、`kueue.x-k8s.io/queue-name`），`pod` 本身已经是唯一标识，不需要更多。
- **请求级标签**。给 `llm_d_epp_request_total` 加 `request_id`、`user_id` 或完整的 `model` 字符串，每个请求一条时序，时序库在小时级内被撑爆。llm-d-router v1.1.0 对此有内建的保护：`model_name` 与 `fairness_id` 各自最多记 1000 个不同的值（`pkg/epp/metrics/cardinality.go` 的 `maxModelLabelValues`、`pkg/common/observability/metrics/cardinality.go` 的 `DefaultFairnessIDLabelLimit`），超过的统一折叠为 `other`。租户这一侧的上限可以用 `--fairness-id-metric-label-limit` 调，每折叠一次 `llm_d_epp_fairness_id_overflow_total` 加一。这意味着**租户数超过 1000 时账单里会出现一个 `other`**——做多租户计费的平台要么把租户 ID 映射到更粗的计费单元，要么把按租户计费移到[日志管线](#5-日志xid-与-nccl)；对 `llm_d_epp_fairness_id_overflow_total` 配一条大于 0 的告警，就不必等到对账才发现。

> [!NOTE] Java 经验参照：指标加个 label 几乎是免费的
>
> Micrometer 里给一个计数器多挂一个 tag，成本通常忽略不计：tag 的取值是有限的几个枚举，多一维就多几条时序。这一层的 label 取值不是枚举，是**每次部署、每次调度都在变的字符串**：`pod-template-hash`、`batch.kubernetes.io/job-name` 每次发布一换，每张卡每换一个 Pod 就是一组新时序；`model_name` 和 `fairness_id` 的取值是租户数。
>
> 所以这里加 label 之前要先问一句"它一个月会出现多少个不同的值"。超过上限还有一个后果是别处没有的：**指标库不会崩，账单会出错**——超限的值被折叠成 `other`，总数仍然对得上，只是多出一笔没人认领的成本。

- **每 rank 的训练指标**。每 rank 十几个指标是可以接受的：32 个 rank 是几百条，1024 个 rank 也只有一两万条，但如果再乘上 `step` 作为标签就不行——step 是值不是标签，这是 Prometheus 与 TensorBoard 的分工边界。

一个经验的阈值：单个 Prometheus 的活跃时序控制在几百万以内；每加一个标签之前，先算它的取值个数。

### 4. trace：这一个请求为什么慢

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
- EPP 的两个指标量的是「选副本花了多久」，不是请求在池里排队的时间；flow control 排队见[《多租户与配额》](/multi-tenancy-and-token-quotas.html)。

trace 的采样率要低（1%–5%）——每个请求一个 span 树的存储成本远高于指标；但**慢请求要全采**：tail-based sampling 在 Collector 里按"端到端超过 SLO"的条件保留。trace 与指标的关系是：指标发现 TTFT p95 越线 → trace 找到越线请求都卡在哪一跳 → 回到那一跳的指标看原因。

### 5. 日志：XID 与 NCCL

两类故障只在日志里出现，指标是它们的滞后信号。

**XID** 是驱动报告的 GPU 错误码，权威来源是内核日志（`dmesg` / `journalctl -k` 里的 `NVRM: Xid (PCI:…): 79, …`）。DCGM 的 `DCGM_FI_DEV_XID_ERROR` 的值是最近一次 XID 的编号，不是发生了几次。用它触发告警够用，但不能写成 `> 0` 就 page：程序写越界也会报 XID，要先把只需记录的编号排除掉。用它复盘不够，因为前面的编号会被后面的覆盖。做法是节点上一个日志采集器（Fluent Bit、Vector、OTel Collector 的 filelog receiver）对 `NVRM: Xid` 做正则匹配，产出一条带 `node`、`pci_bus_id`、`xid` 的事件；再由 Alertmanager 或一个小控制器执行**隔离动作**——给节点打 `cordon`，不再放新 Pod 上去，让正在跑的 gang 任务按[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的 checkpoint 恢复路径重启到别的节点。XID 的不同码含义不同（以 NVIDIA 文档为准），要在告警规则里分级（完整的对照表见[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)）：

- **page 并隔离**：79（GPU 掉线）、48 / 64 / 95（无法纠正的显存错误、行重映射失败）；没有列进「只记录」的编号也先 page，由人判断。
- **只记录，方便时重置 GPU**：63（登记了一次行重映射）、94（显存错误，影响限制在一个程序内）。
- **只记录**：13 / 31 / 43（多为程序错误）。同一张卡上反复出现，再怀疑硬件。

[第八章](#2-记录规则与告警)的告警规则按这个分级写。

**NCCL** 的错误在训练进程的 stderr 里：`NCCL WARN` 后接 `Cuda failure` / `unhandled system error` / `Socket ... connect failed`，以及 PyTorch watchdog 的 `Watchdog caught collective operation timeout`。它们在指标上表现为 `train_last_step_timestamp_seconds` 停止前进（hang）或任务重启计数增加，但日志里的那行才说明**哪个 rank、哪条链路**。采集方式同上，正则匹配 `NCCL WARN` 与 `Watchdog caught`，标签带 `job`、`pod`（即 rank 的位置），告警按 job 聚合抑制——一次 hang 会让全部 rank 同时报超时，不要发 32 条。

日志管线还承担**按租户的精确计费**。当租户数超过 EPP 指标的基数上限、或者需要按请求逐条对账时，网关的访问日志（每请求一行，含租户、模型、输入 / 输出 token 数、状态、耗时）进对象存储，成本核算从日志聚合而不是从 Prometheus 拉。指标看趋势，日志用来算账。

## 八、在 mini-platform 里装起来

`mini-platform/` 是[《集群与资源》](/gpu-cluster-and-resources.html)和[《模型服务》](/model-serving-platform.html)两个系列逐篇搭起来的练手平台，本篇给它加 `obs/` 一个目录。没有跟着搭也能做：集群里有 GPU 节点，跑着 Kueue 和 vLLM 就行；MIG 相关的分配率算法需要 MIG 卡。

### 1. DCGM Exporter 的 values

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

### 2. 记录规则与告警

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

### 3. 看板

**`obs/grafana-dashboard.json`**——一张看板，面板按[第三章](#三三个数分配率使用率有效利用率)的思路排：三个数字同屏、按团队分解、训练热力图、推理 SLO、队列。这里只给面板列表与各自的 PromQL（完整 JSON 由读者在 Grafana 里按此建好后导出；`legendFormat` 里的模板已按 Jekyll 要求包在 raw 里）：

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

看板上先看第一块：三条线之间的两段空隙就是[第六章](#六回答核心问题50-个点去了哪里)分解的东西。把训练任务（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的 DDP）与推理服务（[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)、[《模型网关》](/model-gateway-replica-routing-and-canary.html) 里的 vLLM 加网关）跑起来，第一块会出现明显的形状——训练任务启动的几分钟里 A 上升而 E 不动，推理服务在压测停止后 A 不变而 E 落到接近零。

## 九、代价与边界

| 机制 | 换来什么 | 代价 |
|---|---|---|
| `PodMapper` 与 Pod label | 每张卡的指标能归到任务和团队 | Pod 切换的几十秒里可能归错<br/>每多放一个 label，多一份时序 |
| `PROF_*` 字段 | 分得清「有 kernel 在跑」和「算得多满」 | 占用硬件性能计数器，和 Nsight 一类 profiler 互斥<br/>`SM_UTIL_RATIO` 低估吃带宽的负载 |
| `vllm:*` 直方图 | 按引擎自己的指标看 SLO | 默认的桶不一定贴着 SLO，要自己换<br/>每个副本几百条时序 |
| EPP 按租户的指标 | 知道每个租户用了多少 token | 超过 1000 个租户就折叠成 `other` |
| trace | 看出一个请求卡在哪一跳 | 存储贵，只能低采样 |
| 约定的 `train_*` 指标 | 找得到停住和拖后腿的 rank | 要训练脚本配合；上千个 rank 就是上千个抓取目标，或者多一个 sidecar |

Table: 可观测各机制的代价

**说明**：

- **采样间隔**：默认 30 秒对算利用率足够，对捕捉几秒的抖动不够；缩到 5 秒，样本量翻六倍，DCGM host engine 的 CPU 占用也会上升。
- **要做 kernel 级 profiling 的卡**，临时关掉 DCGM 的 profiling 字段。
- **长期保留要先降采样。**13 个月的原始 DCGM 时序在几百节点的集群上是 TB 级，靠记录规则聚合后再存；聚合之后，就查不到当时某张卡的抖动了。告警用原始数据、账单用聚合数据，对不上时以原始为准。

**共用一张卡时，归因是估出来的**，取决于怎样切：

| 怎样共用 | 使用率能不能分到每个 Pod |
|---|---|
| MIG | 能：显存和 `PROF_*` 按实例报；温度、功耗、时钟仍是整卡一条，电费只能按 profile 的份额估 |
| 时间片、HAMi（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)） | 只有 `GPU_UTIL_RATIO` 与 `FB_USED_BYTES` 能按进程拆（`sources.kubernetes.virtual_gpus` 打开后用 `vgpu` 标签区分）；`SM_UTIL_RATIO` 等 `PROF_*` 不能，只能按份额平摊，或按显存比例估 |

Table: 共用一张卡时，指标能不能归到每个 Pod

**平台不解释引擎内部。**MFU 为什么是 42%、KV cache 为什么碎片化、哪个 kernel 慢，是训练与推理引擎自己的 profiler 的事；平台回答到「哪张卡、哪个任务、什么时候、多满」为止。

## 十、本文小结

回到核心问题：分配率 85%、`SM_UTIL_RATIO` 35%，中间的 50 个点去了哪。

- **指标归属**：DCGM 知道卡，kubelet 知道卡给了哪个 Pod，API server 知道 Pod 属于谁；`PodMapper` 在节点上把三者合成一条样本。没有 `pod` 标签的卡，就是没分配出去的卡。
- **该看哪个字段**：`GPU_UTIL_RATIO` 只说明有 kernel 在跑。训练和 prefill 看 `TENSOR_UTIL_RATIO`，decode 看 `DRAM_UTIL_RATIO`，跨负载比较用 `SM_UTIL_RATIO`，它在默认字段表里是注释掉的。
- **三个数**：E ≈ A × U。1 − A 是没给出去的，A − E 是给出去没算的。
- **50 个点**：推理低峰约 15，开发环境约 10，通信与数据等待约 10，排队占位约 5，checkpoint 约 3，启动约 2，测量上限约 5（不是浪费）。
- **没分配出去的 15 个点**：碎片约 6，坏节点约 3，预留与配额过紧约 6。
- **训练**：先看时间线的形状；step 时间找不出慢 rank，要比不含通信的计算时间。
- **推理**：副本空着是不是浪费，要对着饱和点看。
- **保留**：label 和硬件指标当时不记就没了；同比对账要 13 个月。

**落地顺序**：

1. 先让每条 DCGM 样本带上 `pod` 和 `team`，核对一遍不是 exporter 自己的 Pod。
2. 打开 `SM_UTIL_RATIO`，把 A、U、E 画在一张图上。
3. 按 namespace 看形状，先处理全天占着不动的开发环境和低峰不缩的推理服务。
4. 约定训练侧的最小指标集，写进任务提交的规范。
5. 接长期存储，再开始出账单。

这 50 个点换算成钱是多少、由谁付、下个月改哪里，见[《GPU 成本与 FinOps》](/gpu-cost-and-finops.html)。

本文涉及的源码位置：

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

Table: 本文涉及的源码位置

上面各节没有列出、看板和告警会用到的指标：

| 层 | 指标 | 用途 |
|---|---|---|
| 硬件 | `DCGM_FI_DEV_GPU_TEMP_CELSIUS`、`DCGM_FI_DEV_MEMORY_TEMP_CELSIUS` | 温度（℃） |
| ^^ | `DCGM_FI_DEV_BOARD_POWER_WATTS`、`DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL` | 整板功耗与累计能耗 |
| ^^ | `DCGM_FI_DEV_SM_CLOCK_HERTZ`、`DCGM_FI_DEV_MEMORY_CLOCK_HERTZ` | 时钟，降频的直接证据 |
| ^^ | `DCGM_FI_DEV_PCIE_REPLAY_TOTAL`、`DCGM_FI_PROF_PCIE_TX/RX_BYTES_PER_SECOND` | PCIe 重放次数与流量 |
| ^^ | `DCGM_FI_DEV_NVLINK_THROUGHPUT_BYTES_PER_SECOND` | 整卡 NVLink 流量；CRC / REPLAY 错误计数在默认表中被注释 |
| ^^ | `DCGM_FI_DEV_ROW_REMAP_UNCORRECTABLE_TOTAL`、`ROW_REMAP_FAILED` | HBM 行重映射；ECC 字段在默认表中被注释 |
| 容器 | `container_cpu_usage_seconds_total`、`container_memory_working_set_bytes` | dataloader 的 CPU；异步 checkpoint 暂存在主机内存里 |
| 引擎 | `vllm:prefix_cache_queries_total`、`vllm:prefix_cache_hits_total` | 前缀缓存命中率 = hits / queries |
| ^^ | `vllm:num_preemptions_total`、`vllm:request_success_total{finished_reason}` | 抢占次数；完成数按结束原因 |

Table: 其余常用指标速查

## 十一、自测

1. 分配率 85% 与 `SM_UTIL_RATIO` 35% 各量什么？训练任务 `SM_UTIL_RATIO` 45% 算浪费吗？

   <details markdown="1"><summary>答案</summary>

   分配率：卡被 Pod 申请的比例（调度层）；`SM_UTIL_RATIO`：SM 有 warp 在执行的时间比例（负载层）。不能直接算浪费，要看形状（[第四章第 1 节](#1-任务级的-gpu-时间线)）：全体亮度均匀但只有四成多，多半是通信 / 计算比高，其中 RDMA 没生效的部分归平台、可以回收，RDMA 生效后剩下的由并行策略决定，平台回收不了（[第六章](#六回答核心问题50-个点去了哪里)说明 2）；一两行和其他行亮度不同，多半有 rank 在拖，全体周期性变暗是 checkpoint 写入，这两种才是平台要查的。

   </details>

2. 开发环境 / notebook 占用的特征是什么？用哪两个指标一眼识别？怎么治？

   <details markdown="1"><summary>答案</summary>

   分配率 100%、`SM_UTIL_RATIO` 接近 0、持续数天；治：放进 HAMi / 时间片共享池、空闲超时自动回收、按分配时间计费。

3. 推理服务夜间 KV 占用 10%、`SM_UTIL_RATIO` 20%，但 6 个副本（24 张卡）一直分着——这类浪费归哪篇的机制？改什么？

   <details markdown="1"><summary>答案</summary>

   [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)的扩缩容：缩容阈值与 `minReplicas` 定得太保守、或没有配缩容；改：按 `num_requests_running` 的阈值配缩容，15 分钟稳定窗口后缩到 2 副本（8 张卡），或用 cron 触发器按日夜曲线设 minReplicas，或 PD 分离让 decode 池单独缩。

   </details>

4. 一个 32 卡训练任务的 step 从 4.8 秒变成 6 秒，32 个 rank 的 `train_step_seconds` 都是 6 秒。怎样找出是哪个 rank？

   <details markdown="1"><summary>答案</summary>

   同步训练里大家一起等最慢的，step 时间都一样，比不出来。要比不含通信等待的计算时间 `train_compute_seconds`，最长的就是它；拆不出计算时间时反过来看，等得最少的那个 rank 就是别人在等的。找到之后用 `rank → pod → 卡` 看它的时钟、PCIe 重放和 XID。

   </details>

5. 装好 DCGM Exporter 之后，看板上的分配率一直是 100%，明明有空闲的卡。最可能的原因是什么？

   <details markdown="1"><summary>答案</summary>

   Prometheus 给每条样本补上了抓取目标的 `pod`，也就是 exporter 自己的 Pod 名，空闲卡因此也带了 `pod` 标签，被当成已分配。用 `count by (pod) (DCGM_FI_DEV_FB_USED_BYTES)` 能看出来：全是 `dcgm-exporter-…`。解决办法是在 ServiceMonitor 的 `relabelings` 里 `labeldrop` 掉目标的 `pod`、`namespace`、`container`；只设 `honorLabels: true` 不够。

   </details>

[^q0]: 分两段拆。**`A − E` 的 50 个点**（分配了但没算）的一种典型构成：推理低峰空转约 15、开发环境与 notebook 长期占用约 10、训练的通信与数据等待约 10、排队占位（gang 只起了一部分 Pod）约 5、checkpoint 写入停顿约 3、启动与冷启动约 2；另有约 5 个点是测量上限，memory-bound 的 decode `DRAM_UTIL_RATIO` 高而 `SM_UTIL_RATIO` 低，这部分不是浪费。通信等待里，RDMA 没生效的部分平台可以回收，RDMA 生效后剩下的由并行策略决定。**`1 − A` 的 15 个点**（没分配出去）不在这 50 个点里：碎片约 6、隔离的坏节点约 3、预留与配额过紧约 6。每一项都有可测的指标：按 Pod label 把 DCGM 的 `SM_UTIL_RATIO` 归到任务类型，再配 `vllm:num_requests_running`、`train_comm_wait_ratio`、`train_ckpt_seconds` 与 Kueue 的队列指标。详见[第三章](#三三个数分配率使用率有效利用率)、[第六章](#六回答核心问题50-个点去了哪里)。
[^q1]: 推理低峰空转 → [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)（KEDA 阈值、minReplica、缩零）与[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)（低峰改切分）；开发环境长期占用 → [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)（时间片）与[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)（配额加空闲超时）；训练的通信等待 → [《RDMA 进容器》](/rdma-networking-in-containers.html)（RDMA 是否生效、NCCL 走了哪条路），其余是引擎内部的并行策略，不归平台管；排队占位 → [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)（gang scheduling、Kueue 准入）；checkpoint 写入停顿 → [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)（异步保存、存储写带宽）；启动与冷启动 → [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)（镜像体积与预热）、[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)（权重加载）、[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)（扩容时间分解）；测量上限不归任何一篇。每一项换算成钱、由谁付、改哪个参数，见[《GPU 成本与 FinOps》](/gpu-cost-and-finops.html)。
