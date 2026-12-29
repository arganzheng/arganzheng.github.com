---
layout: slides
title: "AI 平台工程：资源层与交付层"
subtitle: "系列精华 · K8s 筑基与平台主线：引擎的需求 → K8s 的空缺 → 平台的机制 → 代价"
permalink: /slides/gpu-cluster-and-resources.html
series: gpu-cluster-and-resources
date: 2026-10-12 23:30:00 +0800
author: arganzheng
description: "《AI 平台工程：资源层与交付层》系列的分享用幻灯片：K8s 的四个假设怎样被 AI 负载违背、容器里的 GPU 与 CUDA 兼容规则、MIG / 时间片 / HAMi 的取舍、gang 调度与配额借用、RDMA 进容器、checkpoint I/O 与权重分发、Serving 平台的扩缩容、模型网关的配额与路由、可观测与 FinOps。"
theme: white
transition: slide
---

## 系列回答的问题

> **一个 GPU 集群如何被切分、调度和喂饱？一个训好的模型如何变成一个可运维的服务？**

![训练作业与推理请求两条路径：各经过哪些组件、由谁触发，落在哪块硬件上](/img/in-post/gpu-cluster-and-resources-two-paths.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
总纲的核心问题。底图：左列一个训练作业（4 Pod × 8 卡）从提交到写 checkpoint 的六步，右列一个推理请求与一次扩容的六步；下面是共用的存储，最底下是读两层指标的可观测与成本。点击图可放大。
</aside>

---

## 这个系列的一句话主张

> 平台的每一个设计决定都是**被引擎的某个需求推出来的**，而**每个决定都有代价**。

| Kubernetes 的假设 | AI 负载的现实 | 于是有了 |
|---|---|---|
| Pod 之间独立，逐个调度 | 训练是 W 个 Pod 强耦合 | Kueue / Volcano 的 gang、队列与配额 |
| 资源可细分 | GPU 是整数个、有型号、有拓扑 | device plugin、DRA；MIG、时间片、HAMi |
| 一张 overlay 网卡 | NCCL 要直接打开 RDMA 设备 | Multus、RDMA device plugin、GDR |
| Service 轮询 + HPA 看 CPU | 副本状态在引擎内部 | LWS、KEDA 读 `vllm:*`、InferencePool 与 EPP |

每篇同一个骨架：**引擎的需求 → K8s 的空缺 → 平台的机制 → 代价与边界**；每一层都填一个洞，也都挖一个新的。

<aside class="notes" markdown="1">
总纲：/gpu-cluster-and-resources.html。
</aside>

---

## 各篇怎么连起来：资源层与交付层

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
%% 图：扩展点、资源层与交付层的依赖
flowchart LR
    P0["00 K8s 筑基"]
    P1["01 需求与架构"]
    subgraph RES["资源层"]
        direction LR
        P2["02 GPU·容器"] --> P3["03 共享"]
        P2 --> P4["04 调度"]
        P2 --> P5["05 RDMA"]
        P2 --> P6["06 存储"]
    end
    subgraph DEL["交付层"]
        direction LR
        P7["07 Serving"] --> P8["08 网关"]
    end
    P9["09 观测"]
    P0 --> P1
    P1 --> P2
    P1 --> P7
    P3 & P6 -.-> P7
    RES -.-> P9
    DEL -.-> P9
```

---

## 00·上 · 读本系列需要的 Kubernetes 最小集

**Pod 能运行、能接流量和作业已完成，是三个状态。**
{: .concl}

![web Pod 从创建到 Ready：五个时刻的关键字段](/img/in-post/kubernetes-native-baseline-pod-lifecycle.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)。按概念讲：对象与控制器、Pod、工作负载、Pod 网络、Service、调度、存储、配置与密钥、权限、扩缩容，每个概念一张图一个例子，不需要 GPU。
图：创建 → 调度（绑定、PodScheduled）→ 建沙箱（PodReadyToStartContainers）→ 容器启动（Running 但未 Ready）→ readinessProbe 通过（Ready）。Running 不等于 Ready；Indexed Job 只编号，调度器逐个放 Pod；配额、落位与就绪是三关。
Pod 是 API 里的对象；节点上从外到内是沙箱、容器、进程：一个沙箱（runc 下是 pause 进程加它占住的网络、IPC、UTS 命名空间和 /dev/shm），一个或多个容器，每个容器一个主进程。cgroup 不属于沙箱：kubelet 建 Pod 级 cgroup，pause 和每个容器在它下面各有一个子 cgroup。
</aside>

<!-- v -->

### 四种工作负载：谁建 Pod，Pod 有什么身份

| 工作负载 | 怎样建 Pod | Pod 的身份 | Pod 结束后 |
|---|---|---|---|
| Deployment | 经 ReplicaSet | 名字随机，可互换 | 补新的 |
| Job | 直接建，可按编号 | 可带编号 | 成功就结束；失败只重建那个编号 |
| StatefulSet | 按序号逐个建，各带 PVC | `kv-0`、`kv-1` | 同名、挂回同一个 PVC |
| DaemonSet | 每台选中的节点一个 | 和节点绑定 | 在原节点上补回 |

表：四种工作负载的对比

<aside class="notes" markdown="1">
Job 和 Pod 之间没有 ReplicaSet：Job 不做滚动更新。失败次数默认所有编号合计算 backoffLimit，backoffLimitPerIndex 让每个编号各算各的。StatefulSet 的 PVC 默认不随 Pod 删除；LeaderWorkerSet 建在 StatefulSet 之上。DaemonSet 没有副本数，控制器给每个 Pod 写 metadata.name 亲和性，平台自定义的污点要自己写容忍。
</aside>

<!-- v -->

### Pod 网络：跨节点的包被封装，内层地址不变

![client 访问 web 的包跨节点走 VXLAN：在 node-2 上被封装，在 node-1 上解开，内层地址不变](/img/in-post/kubernetes-native-baseline-vxlan.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
每个 Pod 一个 IP，Pod 之间不做 NAT；containerd 建沙箱时调 CNI 插件建 veth、从本节点网段分地址。集群内部三类地址：节点 IP（物理网络）、Pod IP（集群网段按节点切段）、ClusterIP（只在节点的转发规则里），三段互不重叠。flannel VXLAN 每包多 50 字节头部（MTU 1500 → 1450）。Kubernetes 只认 eth0 的地址，Service、NetworkPolicy、DNS 都围着它转；RDMA 用的第二张网卡要靠 Multus。
</aside>

---

## 00·中 · Kubernetes 扩展机制全景：一个 Pod 经过的各站

**AI 平台的组件都挂在 K8s 留出的扩展点上**

| 站 | 扩展点（类别） | 本系列的例子 |
|---|---|---|
| API server | CRD（自定义资源）、准入 webhook（钩子） | TrainJob、ClusterPolicy；Kueue 挂起作业 |
| 控制器 | 自定义资源的控制器、`suspend`（控制字段） | Trainer、JobSet、Kueue、GPU Operator |
| 调度器 | 插件（钩子）、调度门、`schedulerName`（控制字段） | DynamicResources、Volcano |
| kubelet | device plugin、DRA、CSI（钩子） | NVIDIA device plugin |
| containerd | CRI、CNI、CDI（钩子） | Multus、Container Toolkit |
| 每台节点 | DaemonSet + 标签 + 污点 | GPU Operator 的各组件 |

表：一个 Pod 经过的各站与扩展点

<aside class="notes" markdown="1">
原文 /kubernetes-extension-points-panorama-pod-stop-by-stop.html。
全文围绕一张全景图：左列是一个 Pod 走的基础路径，每一站挂着扩展点，接入方式分三类——自定义资源（CRD + 控制器）、插件 / 钩子、控制字段，节点侧插件另由 DaemonSet 部署；llama-sft 的路线 ❶–❽ 标在图上，后面各章逐站讲。
贯穿例子 llama-sft：4 节点 × 8 卡的 TrainJob，经 Trainer Controller → JobSet Controller → Job Controller 三个控制器变成 4 个 Pod，ownerReferences 把各层串起来。JobSet（kubernetes-sigs，v0.12.0）把几组 Job 当成一个作业：自动建 headless Service，failurePolicy 整组重建，dependsOn 定先后，successPolicy 判成败；它不懂 torchrun，PET_ 变量由 Trainer 填。
一个 Pod 依次经过 API server → 控制器 → 调度器（提交 Binding，API server 检查没在删除、nodeName 为空、调度门为空后写入 nodeName）→ kubelet → containerd，组件只连 kube-apiserver、各自 watch 自己关心的对象；每一站都有扩展点。扩展组件靠 suspend、调度门、schedulerName 等字段让 Pod 在某一站停下或换人。
Operator 是把领域运维动作写进 Controller 调和逻辑的模式，不是 API 对象类型；准入先改后验、都在写 etcd 之前；控制器的队列只存键、Reconcile 水平触发；改变调度三条路：加插件、换调度器、调度前排队；扩展资源只是名字 + 整数；kubelet 建 Pod 依次调 CSI、CRI，containerd 调 CNI、CDI。
</aside>

---

## 00·下 · Kubernetes 实战：五个平台场景，从原生写法到扩展组件

**每个场景：自带对象配一遍 → 验证 → 出错时看哪 → 换成扩展组件**

| 场景 | 只用自带对象 | 换成扩展组件 | 最常见的坑 |
|---|---|---|---|
| 两机 16 卡训练 | Indexed Job + headless Service | `TrainJob` + runtime | `/dev/shm` 只有 64 MiB |
| 推理服务 | Deployment + 三种 probe + Service | KServe `InferenceService` | 默认 `maxSurge` 让滚动卡住 |
| 隔出 GPU 节点 | 污点、容忍、GFD 标签 | GPU Operator | 节点代理忘了加容忍 |
| 共享 checkpoint | NFS 的 PV + `ReadWriteMany` 的 PVC | CSI 驱动按需建卷 | 写进本地盘被 `Evicted` |
| 多团队共用 | 配额、优先级、RBAC | Kueue 队列 | 配额满只报 `FailedCreate` |

表：五个场景与各自的坑

<aside class="notes" markdown="1">
原文 /kubernetes-in-practice-five-scenarios-native-to-extensions.html。
排障的基本功：信息在四处（Pod 的 status、事件默认留 1 小时、节点上的容器日志、组件日志）；STATUS 指出 Pod 停在哪一站：看不到 Pod 看上一层对象的 FailedCreate，Pending 读 FailedScheduling（数字是节点数），ContainerCreating 按 kubelet 的步骤查，CrashLoopBackOff 看 lastState 和 logs --previous。
训练：PET_NODE_RANK 取编号注解，PET_MASTER_ADDR 是 <job>-0.<service>；backoffLimit: 0 + podFailurePolicy（报错整体失败、被驱逐不算）；节点失联默认等 300 秒，训练作业改成 60 秒。
推理：startupProbe 给加载模型留时间；GPU 没有空余时用 maxSurge: 0。退出码 137 = SIGKILL，OOMKilled 只是主机内存、不是显存；强制删除不保证节点上的进程已停。
换成扩展组件：TrainJob 十几行，Service、PET_*、/dev/shm 由 JobSet、torch 插件和平台写的 runtime 给出；InferenceService 默认仍是 maxSurge 25%，要写 deploymentStrategy；GPU Operator 靠 NFD 和 gpu.deploy.* 标签给新节点装组件；CSI 驱动在 PVC 提交时建卷；Kueue 让配额不够的作业挂起排队，不再 FailedCreate，同一 cohort 借用空闲配额。
</aside>

<!-- v -->

### 一条 FailedScheduling 消息怎么读

![一条 FailedScheduling 消息怎么读：每段对应调度的哪一步、哪几个节点](/img/in-post/kubernetes-in-practice-five-scenarios-native-to-extensions-failedscheduling.svg){: style="max-height: 440px"}

---

## 01 · 需求清单：原生 K8s 满足不了哪几条

**训练 15 条满足 1 条、推理满足 2 条；差别在要多久**

![训练与推理要多久：32 卡训练整段占用，推理副本随负载升降](/img/in-post/ai-platform-engine-requirements-and-architecture-how-long.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /ai-platform-engine-requirements-and-architecture.html。
结论原文：训练 15 条原生满足 **1 条**、推理 15 条满足 **2 条**；空缺分**缺插件、缺概念、缺信号**三种；训练卡在调度与网络，推理卡在扩缩容与路由，共同的空缺有三组：**GPU 是不透明整数**、存储只有接口、交付与成本信号；平台分资源层与交付层，分界线是「Pod 能跑了」。
</aside>

<!-- v -->


### 组件装在哪、属于哪一层

![平台机制全局图：组件装在哪、属于哪一层](/img/in-post/ai-platform-engine-requirements-and-architecture-two-layers.svg){: style="max-height: 480px"}

<!-- v -->


### 要点

扩容一个副本 5–10 分钟（拉镜像 + 加载权重 + 预热；《Serving 平台》的例子取 8 分钟）。

| 80 GB 卡 × 0.92 可用 | 权重 | 留给 KV |
|---|---|---|
| 7B | 14 GB | 约 60 GB |
| 30B | 60 GB | 约 14 GB |

<!-- v -->


### 常见误区

- 「`Insufficient nvidia.com/gpu` 说明卡不够」——调度器把「键不存在」与「等于 0」当同一回事；是没有组件把 GPU 上报给 kubelet

<!-- v -->


### 一个 Pod 装几个进程

**每节点一个 Pod：4 节点 32 卡是 4 个 Pod、32 个进程**

![一台 8 卡节点上的两种 Pod 划分](/img/in-post/ai-platform-engine-requirements-and-architecture-pod-per-node-vs-per-process.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
每进程一张卡是引擎定的，进程怎么装进 Pod 是平台定的。每进程一个 Pod 时，同节点的 Pod hostname 不同，NCCL 的 `getHostHash()`（hostname + boot_id）算出的 hostHash 不同，`p2pCanConnect()` / `shmCanConnect()` 判为不同机器，节点内也走网卡。Kubeflow Trainer 的 `numNodes` / `numProcPerNode`、LeaderWorkerSet 的多机 vLLM 示例都是每节点一个 Pod。
</aside>

---

## 02 · 容器里的 GPU：四层栈、三条规则

**向后兼容无条件；forward 只有数据中心 GPU + cuda-compat**

![核心问题的四种情形：容器里生效的是哪一份 libcuda，决定能不能跑](/img/in-post/gpu-in-containers-three-combinations.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /gpu-in-containers-driver-cuda-device-plugin.html。
结论原文：驱动（宿主）/ CUDA runtime（镜像）/ 库 / 应用；**向后兼容无条件**（新驱动跑旧 Toolkit）；**minor version** 同大版本内旧驱动跑新 Toolkit（新驱动 API 与 PTX JIT 除外）；**forward** 跨大版本只有数据中心 GPU + cuda-compat 包。
</aside>

<!-- v -->


### 五种现象：出在哪一步，靠什么解决

| 现象 | 出在哪一步 | 靠什么解决 |
|---|---|---|
| 一直 Pending，`Insufficient nvidia.com/gpu` | 调度 | device plugin 上报卡数 |
| 要 80 GB 的卡，拿到 24 GB 的 | 分卡 | GFD 节点标签近似；DRA 按属性选卡 |
| 迟迟不运行，`Pulling image` | 拉镜像 | 统一基底、多阶段构建、预热、P2P |
| 容器起不来，`unsatisfied condition` | 建容器 | 规则一 + Container Toolkit 的版本检查与注入 |
| `driver version is insufficient`、PTX 报错 | 运行 | 规则二、三与 cuda-compat |

表：五种现象出在哪一步、靠什么解决

<!-- v -->


### 三种组合与基线

| 问题 | 答案 |
|---|---|
| 驱动 580 + CUDA 13.1 镜像 + 调用 13.1 新 API | 能跑（minor version 规则），新 API 那一处报 36 |
| 驱动 570 + CUDA 13.1 镜像 | 13.x 基线是 580.65.06——不行，除非数据中心卡 + cuda-compat |
| 基线 | 12.x ≥ 525.60.13；13.x ≥ 580.65.06 |
| 错误码 | 35 驱动太旧 / 36 API 不支持 / 222 PTX 版本 |

<!-- v -->


### 要点

- device plugin **只计数、无属性、不跨 Pod 共享**；DRA（`resource.k8s.io/v1`，GA）才有属性与共享
- 10 GB 镜像冷拉 1–2 分钟

<!-- v -->


### 一次 `nvidia.com/gpu: 1` 请求经过的组件

![平台机制全局图：一次 nvidia.com/gpu: 1 请求在一台 GPU 节点上经过的组件](/img/in-post/gpu-in-containers-platform-four-layers.svg){: style="max-height: 480px"}

<!-- v -->


### 常见误区

- 「`nvidia-smi` 与 `torch.version.cuda` 不一致就有问题」——前者是驱动上限，后者是 Toolkit 版本

---

## 03 · GPU 共享与切分：四种方式的取舍

**时间片无隔离、HAMi 故障域整卡、MIG 硬隔离但刚性——训练不切**

![同一张 A100 40 GB 上的四种共享做法：时间片、MPS、MIG、HAMi 各把什么切开](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-four-schemes.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /gpu-sharing-and-partitioning-mig-mps-hami.html。
结论原文：K8s 侧都是让一张卡上报成 N 个逻辑设备（时间片与 MPS 上报 N 个，MIG 每个 GI 一个），HAMi 在时间片之上加显存与算力配额——**时间片无隔离、HAMi 软件隔离但故障域整卡、MIG 连 Xid 都隔离但几何刚性**；训练不切。
</aside>

<!-- v -->


### 共享的对象：每个进程一个 CUDA context

**页表隔开数据、不限显存；SM 在 context 之间轮流用——四种方式各改其中一项**

![一张 GPU 上三个进程各一个 CUDA context：context 里挂着什么、显存页归谁、SM 此刻在跑谁](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-cuda-contexts.svg){: style="max-height: 440px"}

<!-- v -->


### 四种方式对照

| 方式 | 算力隔离 | 显存隔离 | 故障域 | 弹性 |
|---|---|---|---|---|
| 时间片 | 无 | 无（OOM 蔓延） | 整卡 | 任意 N |
| MPS | 软 | 软 | 整卡 | 任意 |
| HAMi | 软（`gpucores` 节流，默认只在邻居活跃时） | 软（拦截 `cudaMalloc`，不切带宽与 L2） | 整卡 | `deviceSplitCount` 默认 10 |
| MIG | 硬 | 硬 | slice（Xid 隔离） | 几何刚性 |

<!-- v -->


### 要点

- A100：7 个计算 slice、8 个显存 slice；`3g.20gb` = 3/7 算力 + 4/8 带宽；`3g.20gb × 2` 已用尽 8 个显存 slice——**塞不进 `1g.5gb`**，位置 3 的计算 slice 浪费

![A100 40 GB 的 MIG 几何](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-mig-geometry.svg){: style="max-height: 380px"}

---

## 04 · AI 任务调度：gang、队列与借用

**默认值下 Volcano 与 Kueue 借了不还、Slurm 不借**

![A、B 各 16 卡配额时 32 卡任务 T 的借用与回收：Volcano、Kueue、Slurm](/img/in-post/ai-job-scheduling-gang-queue-topology-borrow-reclaim.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /ai-job-scheduling-gang-queue-topology.html。
结论原文：Volcano 在 Pod **之后**做节点级 gang，Kueue 在 Pod **之前**做配额级 gang；**默认值下 Volcano 与 Kueue 借了不还、Slurm 不借**；「Pod 起不来靠应用层重试」——已起的 Pod 占着卡等同伴，gang 只能在调度 / 准入层做。
</aside>

<!-- v -->


### 三个系统对照

| A、B 各 16 卡配额，A 提交 32 卡，B 空闲 | 结果 |
|---|---|
| Volcano | 借 B 的 16 卡起；B 回来时默认 actions 不含 `reclaim`——不还 |
| Kueue | cohort 借用起；默认 `reclaimWithinCohort: Never`——不还 |
| Slurm | 不借：`GrpTRES` 是硬配额，32 > 16，T 一直 Pending |

<!-- v -->


### 两条路线在控制面里先后经过谁

![Kueue 路线与 Volcano 路线：同一个作业在控制面里先后经过谁](/img/in-post/ai-job-scheduling-gang-queue-topology-two-routes.svg){: style="max-height: 480px"}

<!-- v -->


### 要点

- Volcano：`guarantee ≤ deserved ≤ capability`；Kueue：`nominalQuota` / `borrowingLimit` / `lendingLimit` + 三个抢占开关
- 抢占代价 $$N_{gpu} \times (T_{since\_ckpt} + T_{restart})$$；4 个 Pod 起了 3 个就占着 24 张卡等同伴，两个这样的任务就是死锁
- 选型现状：GKE 官方文档走 Kueue + kube-scheduler；Volcano 登记的 19 家生产用户里 15 家是国内自建 AI 平台

---

## 05 · RDMA 进容器：NCCL 找不到 RDMA 就静默回落

**容器 nccl-tests 只有裸机 1/3——三层任一缺项都不报错**

![带宽只有裸机三分之一时 NCCL 走的是哪条路](/img/in-post/rdma-networking-in-containers-one-third-bandwidth.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /rdma-networking-in-containers.html。
结论原文：容器里 `nccl-tests` 只有裸机三分之一——Pod 网络、device plugin、NCCL 环境变量三层任一缺项都**不报错**；Multus 给第二张网卡、RDMA device plugin 给 `/dev/infiniband`、`IPC_LOCK` 与 peermem / DMA-BUF 给 GDR。
</aside>

<!-- v -->


### TCP 与 RDMA：数据经过哪些层

![TCP 与 RDMA WRITE：数据经过哪些层、拷贝几次](/img/in-post/rdma-networking-in-containers-tcp-vs-rdma.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
TCP 每次收发都进内核、两次 CPU 拷贝、接收端靠中断；RDMA WRITE 的数据路径上两端内核都不经过（内核旁路），网卡 DMA 直接读写进程的 MR（零拷贝），分段和重传在网卡里做（CPU 卸载）。门铃（doorbell）是映射进进程的网卡寄存器页。
</aside>

<!-- v -->


### RDMA 怎样绕过内核

![一次 RDMA WRITE：控制路径经内核，数据路径绕过内核](/img/in-post/rdma-networking-in-containers-verbs-paths.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
控制路径（建 PD、MR、QP、CQ，映射门铃页）经 `/dev/infiniband/uverbsN` 进内核，只做一次；数据路径上进程写 WQE、敲门铃，网卡按 lkey 读本地 MR、按 rkey 写对端 MR，对端进程不被唤醒。容器因此要设备文件、`IPC_LOCK`、RDMA 网卡上的 IP。
</aside>

<!-- v -->


### RDMA READ：把对端内存拉回来

![一次 RDMA READ：A 的网卡把 B 的 MR 读回自己的 MR](/img/in-post/rdma-networking-in-containers-rdma-read.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
READ 与 WRITE 用同一套 MR、QP、CQ：读请求不带数据，B 的网卡校验 rkey 后 DMA 读出 MR，响应带数据回到 A，A 的网卡写进本地 MR 再写 CQE；B 的进程和内核都不参与。NCCL 发数据用 WRITE（最后一个带 IMM），READ 只用在 `ncclIbIflush`：GDR 收完数据后经回环 QP 读一次，确保显存里的数据已落地。
</aside>

<!-- v -->


### 谁给的、谁装的

![Pod 里的四样东西各由谁给、这些组件各由谁装](/img/in-post/rdma-networking-in-containers-who-provides-who-installs.svg){: style="max-height: 480px"}

<!-- v -->


### 物理视图：两个网络接口、两组设备文件各接到哪

![RDMA 进容器的全局图：Pod 里的两个网络接口和两组设备文件各接到节点的哪块硬件](/img/in-post/rdma-networking-in-containers-platform-overview.svg){: style="max-height: 480px"}

<!-- v -->


### 一块网卡，两个入口：net1 与 uverbs

![一块 RDMA 网卡怎样变成 Pod 里的 net1 和 uverbs0](/img/in-post/rdma-networking-in-containers-nic-mapping.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
物理网卡在内核里有两个身份：`mlx5_core` 建网口（有 IP，CNI 把它或它的子接口变成 Pod 里的 `net1`，用于带外握手），`mlx5_ib` 建 RDMA 设备 `mlx5_0`，`ib_uverbs` 再建 `/dev/infiniband/uverbs0`（device plugin 挂进 Pod，数据从这里走）。`rdma link` 查两者对应。
</aside>

<!-- v -->


### 要点

- `NCCL_DEBUG=INFO` 看 `Using network IB/Socket` 与 `/GDRDMA`；`NCCL_NET_GDR_LEVEL` 默认 `PXB`

<!-- v -->


### 常见误区

- 「多机训练慢但没报错，不是网络问题」——NCCL 找不到 RDMA 设备就静默回落 Socket

---

## 06 · 存储与 checkpoint I/O：先改形态再买带宽

**分片 + 异步把写带宽需求从 16.7 降到 0.56 GB/s**

![checkpoint 的聚合写带宽，以及分片把它摊给谁](/img/in-post/storage-and-checkpoint-io-write-bandwidth.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /storage-and-checkpoint-io.html。
结论原文：三类负载画像不同——数据集小文件随机读靠缓存层，checkpoint 大块顺序写靠并行文件系统的聚合吞吐，权重一写多读靠本地 NVMe 缓存；CSI 只是接口。分片让每个 rank 写自己那份，异步把停顿变成 D2H 拷贝、把带宽需求从 16.7 GB/s 降到 0.56 GB/s（约 30 倍；留余量取 2–3 GB/s 是 6–8 倍）。
</aside>

<!-- v -->


### 带宽的算术

| checkpoint I/O：70B、14 字节 / 参数 ≈ 1 TB | 带宽 |
|---|---|
| 30 分钟一次、同步 1 分钟写完 | 聚合 **16.7 GB/s**、每节点 2.1、每 rank 260 MB/s |
| 异步 | **0.56 GB/s**；代价每节点约 125 GB pinned 内存 |

<!-- v -->


### 要点

- 70B BF16 权重 140 GB：1 GB/s 两分多钟；分发顺序本地 NVMe 缓存 → P2P → 权重进镜像

<!-- v -->


### 三条路径：数据集读、checkpoint 写、权重读

![存储这一层的全局图：数据集读、checkpoint 写、权重读三条路径](/img/in-post/storage-and-checkpoint-io-platform-overview.svg){: style="max-height: 480px"}

<!-- v -->


### 常见误区

- 「checkpoint 写不完只能买更快的存储」——先改形态：分片 + `dcp.async_save`

---

## 07 · Serving 平台：扩缩容看什么、提前多久

**领先指标是 running 与 KV 占用；反应式阈值 = 峰值过配**

![三种扩缩方案在同一时间轴上的对照](/img/in-post/serving-platforms-scaling-timeline.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /serving-platforms-kserve-triton-ray-serve-llm-d.html。
结论原文：CPU 无意义；**领先指标 `num_requests_running` / `kv_cache_usage_perc`**，`waiting` 只兜底；**纯反应式阈值 = 峰值过配**（为 9 分钟就绪预留的 36% headroom 在稳态也被保留）；可预测的高峰用 cron 提前。
</aside>

<!-- v -->


### 三种方案的代价

| TP=4 的 70B，晚高峰 2 → 6 副本，就绪 8 分钟 | 结果 |
|---|---|
| 纯反应式阈值 41 / 副本（饱和点 64 的 64%） | 平时 3 副本而非 2、峰值 **8 副本**而非 6，多约 112 卡时 / 天 |
| cron 提前 12 分钟 + running 56 + waiting 4 + 缩容 15 分钟窗口 | ≈ **13 卡时 / 天** |
| 常驻 6 副本 | 约 329 卡时 / 天 |
| 信号延迟 | 约 1 分钟 |

<!-- v -->


### 要点

- 从 InferenceService（KServe）到 LeaderWorkerSet（多卡一个副本）到 llm-d（InferencePool + EPP）

![交付层的控制面、副本形态与扩缩容回路](/img/in-post/serving-platforms-delivery-layer.svg){: style="max-height: 420px"}

<!-- v -->


### 常见误区

- 「阈值调准了就不会过配」——反应式的结构性代价
- 「缩容删掉一个组，在途请求会自己写完」——vLLM `--shutdown-timeout` 默认 0，SIGTERM 即中止；要 `preStop` sleep + 排空 + 足够长的宽限期

---

## 08 · 模型网关与多租户：「配额」是什么

**EPP 严格优先、同级轮询、无权重公平**

![两个租户同时打满：能不能进、先服务谁、排到哪个副本](/img/in-post/model-gateway-two-tenants.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /model-gateway-multi-tenancy-and-quota.html。
结论原文：外层认证层按 RPM / TPM / 并发 429，内层 EPP 按 priority **严格优先、同级 round-robin，无按权重公平**；选副本与租户无关；配额是 token + 并发 + RPM，GPU 时间只做内部成本。
</aside>

<!-- v -->


### 关键数字

| 量 | 数 |
|---|---|
| EPP 打分权重（本篇配置） | 前缀亲和 3、队列 2、KV 2、LoRA 1；每 50 ms 抓一次 `/metrics` |
| 64 会话 × 8k 对 4 副本 × 约 46 万 | 前缀亲和让 TTFT 从 0.5 s 级到几十 ms |
| TPM 预扣 | 输入估算 + min(max_completion_tokens, 上限) |

<!-- v -->


### 一次请求走过网关

![一次请求走过模型网关：Envoy 在数据路径上，EPP 在旁路](/img/in-post/model-gateway-request-path.svg){: style="max-height: 480px"}

<!-- v -->


### 常见误区

- 「给 A 更高 priority 就是 3:1 的配额」——flow control 无加权公平；比例只能在外层 TPM / 并发桶上体现，饱和时 B 先撞 429

---

## 09 · 可观测、成本与 FinOps：50 个点去了哪里

**`GPU_UTIL` 只表示「有 kernel 在跑」——自旋也算 100%**

![50 个百分点的去向：从有效利用率 35 到 100 的瀑布](/img/in-post/ai-platform-observability-cost-and-finops-fifty-points.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /ai-platform-observability-cost-and-finops.html。
结论原文：分配率 A = 85%、有效利用率 E = 35%（已分配卡上的 `SM_ACTIVE` U ≈ 41%），$$E \approx A \times U$$；前三层指标靠 `pod` / `namespace` join，请求层靠 `model_name` 接到引擎层；**`GPU_UTIL` 只表示「有 kernel 在跑」**（NCCL 自旋也是 100%）；**按分配计费让闲置有主**。
</aside>

<!-- v -->


### 50 个点的去向

| 50 个点 | 去向 | 对应篇 |
|---|---|---|
| ~15 | 推理低峰 | 07 · 03 |
| ~10 | dev 环境占着不用 | 03 · 04 |
| ~10 | 通信等待 | 05 |
| ~5 | 排队占位（gang 半起） | 04 |
| ~3 | checkpoint | 06 |
| ~2 | 冷启动 | 02 · 06 · 07 |
| ~5 | 测量上限 | — |

<!-- v -->


### 要点

- 每百万 token 成本：U 从 100% 到 40% 贵 2.5 倍（1.39 → 3.47 美元）

![分配率、GPU_UTIL、SM_ACTIVE、TENSOR_ACTIVE 的逐级差距](/img/in-post/ai-platform-observability-cost-and-finops-utilization-levels.svg){: style="max-height: 400px"}

---

## 贯穿线：GPU 是不透明整数，同一个洞贯穿五篇

![GPU 是不透明整数：节点对象里的一个整数，五篇各自的补法](/img/in-post/gpu-cluster-and-resources-series-recap-opaque-integer.svg){: style="max-height: 480px"}

---

## 贯穿线：每一层填一个洞、挖一个新的

| 空缺 | 机制 | 新的洞 |
|---|---|---|
| GPU 是不透明整数 | device plugin | 无属性、不共享 → DRA |
| 一张卡太大 | MIG / HAMi / 时间片 | 几何刚性 / 故障域整卡 / OOM 蔓延 |
| Pod 独立 | gang（Kueue / Volcano） | 借了不还；3/4 起来就占卡等同伴 |
| overlay 网卡 | Multus + RDMA plugin | 三层任一缺项静默回落 |
| HPA 看 CPU | KV / running 指标 + cron | 反应式过配 |
| 一个模型一个服务 | 网关 + EPP | 无加权公平 |
| 利用率一个数 | A × U、按分配计费 | `GPU_UTIL` 骗人 |

---

## 贯穿线：五档寿命，故障多是档位错配

| 档 | 典型对象 | 错配的样子 |
|---|---|---|
| 永久 | 账单 | 对账要 13 个月，告警只要几小时 |
| 跨节点 | etcd 里的队列与服务定义、共享存储上的权重与 checkpoint | — |
| 节点 | 驱动、MIG 几何、CDI spec、MPS daemon | 驱动升级打断训练；改 MIG 要先清空卡 |
| Pod | 容器里的库、显存里的权重与 KV、NCCL 选的路 | 冷启动要重建显存里的权重、编译产物、空 KV 池；节点没缓存还要现拉镜像和权重 |
| 请求 | 路由决定、配额预扣、一次采样 | 不在当场记下就永远没有 |

**排障第一问：这两样东西在不在同一档？**

<aside class="notes" markdown="1">
各篇各有一张「这一层多出什么对象、各活多久」的表，合起来只有五档。两条推论：缩短冷启动 = 把东西从 Pod 档搬到节点档（预拉镜像、LocalModelCache、持久化编译缓存）；让组件能多副本 = 把状态从进程档搬到更长的档。EPP 的精确前缀索引能多副本（订阅同一个事实流，会收敛），近似索引不能（各自记账，会分叉）。

只有两样东西比它的创建者活得长：checkpoint 让作业可以死，账单让集群可以被审计。
</aside>

---

## 常见误区（一）

- 「`Insufficient nvidia.com/gpu` 说明卡不够」——没装 device plugin
- 「`nvidia-smi` 与 `torch.version.cuda` 不一致就有问题」——驱动上限 vs Toolkit 版本
- 「旧驱动跑新 CUDA 装 cuda-compat 就行」——仅数据中心卡
- 「MIG 3g.20gb × 2 还能塞 1g.5gb」——显存 slice 用尽
- 「HAMi 有显存配额所以互不影响」——故障域整卡
- 「Pod 起不来靠重试解决 gang」——反复占卡释放
{: .fragments}

---

## 常见误区（二）

- 「借出去的卡自然会收回」——默认不还
- 「多机训练慢但没报错，不是网络问题」——静默回落 Socket
- 「checkpoint 写不完只能买存储」——先改异步
- 「扩缩容阈值调准了就不过配」——反应式的结构性代价
- 「priority 高就是 3:1 配额」——严格优先
- 「DCGM 的 GPU 利用率就是卡用了多少」——它只表示有 kernel 在跑，看 `SM_ACTIVE`
{: .fragments}

---

## 平台主线要点

| 篇 | 一个数 / 一个判据 |
|---|---|
| 01 | 15 条满足 1 / 2 条；扩容 5–10 分钟 |
| 02 | 12.x ≥ 525.60.13、13.x ≥ 580.65.06；错误码 35 / 36 / 222 |
| 03 | 7 计算 / 8 显存 slice；3g.20gb × 2 只放两个 |
| 04 | guarantee ≤ deserved ≤ capability；默认借了不还 |
| 05 | `NCCL_DEBUG=INFO`；`NCCL_NET_GDR_LEVEL` 默认 `PXB` |
| 06 | 同步 16.7 GB/s vs 异步 0.56 |
| 07 | 阈值 41 → 8 副本、约 112 卡时；组合 13 卡时 vs 常驻约 329 |
| 08 | 打分 3 / 2 / 2 / 1；每 50 ms |
| 09 | E ≈ A × U；U 40% 贵 2.5 倍 |

---

## 下一步

- **引擎内部**：《大规模训练工程》——并行策略与 checkpoint 格式；《大模型推理系统揭秘》——请求调度、KV cache、PD 分离在引擎内
- **通信与网络协议**：《通信与互联》——NCCL 的算法与 channel、RDMA verbs、IB 与 RoCE
- **GPU 硬件与 kernel**：《GPU Kernel 工程》——SM、显存层次、kernel 性能
- **应用层**：RAG、Agent、prompt 管理在网关之上，见《AI 应用工程师学习地图》
- 本系列在《AI-Infra 工程师学习地图》上占三块：集群与资源、模型服务、MLOps 的可观测与成本；通关自测在系列总结
