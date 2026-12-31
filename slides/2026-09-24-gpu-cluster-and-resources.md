---
layout: slides
title: "集群与资源：把一组 GPU 节点变成可调度、可维修的资源池"
subtitle: "系列精华 · K8s 基础、GPU 与切分、调度、网络与存储、节点可靠性"
permalink: /slides/gpu-cluster-and-resources.html
series: gpu-cluster-and-resources
date: 2026-09-24 23:30:00 +0800
author: arganzheng
description: "《集群与资源》系列的分享用幻灯片：K8s 的假设怎样被 AI 负载违背、容器里的 GPU 与 CUDA 兼容规则、MIG / 时间片 / HAMi 的取舍、gang 调度与配额借用、RDMA 进容器、checkpoint I/O 与权重分发、GPU 节点从验收到退役。"
theme: white
transition: slide
---

## 系列回答的问题

> **一个 GPU 集群如何被切分、调度和喂饱？节点坏了怎样修好再放回来？**

![训练作业与推理请求两条路径：各经过哪些组件、由谁触发，落在哪块硬件上](/img/in-post/gpu-cluster-and-resources-two-paths.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
总纲的核心问题。底图：左列一个训练作业（4 Pod × 8 卡）从提交到写 checkpoint 的六步，右列一个推理请求与一次扩容的六步；下面是共用的存储，最底下是读两层指标的可观测与成本。点击图可放大。
</aside>

---

## 这个系列的一句话主张

> 集群的每一个设计决定都是**被引擎的某个需求推出来的**，而**每个决定都有代价**。

| Kubernetes 的假设 | AI 负载的现实 | 于是有了 |
|---|---|---|
| Pod 之间独立，逐个调度 | 训练是 W 个 Pod 强耦合 | Kueue / Volcano 的 gang、队列与配额 |
| 资源可细分 | GPU 是整数个、有型号、有拓扑 | device plugin、DRA；MIG、时间片、HAMi |
| 一张 overlay 网卡 | NCCL 要直接打开 RDMA 设备 | Multus、RDMA device plugin、GDR |
| 心跳正常，节点就可用 | 一张卡坏了，整个任务重来 | 自动隔离、迁走、修复、复验 |

每篇同一个骨架：**引擎的需求 → K8s 的空缺 → 平台的机制 → 代价与边界**；每一层都填一个洞，也都挖一个新的。

<aside class="notes" markdown="1">
总纲：/gpu-cluster-and-resources.html。
</aside>

---

## 各篇怎么连起来：一张卡、一组卡、整个集群

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
%% 图：各篇之间的依赖
flowchart LR
    P0["00 K8s 基础"] --> P1["01 需求与架构"]
    P1 --> ONE
    subgraph ONE["一张卡"]
        direction TB
        P2["02 容器里的 GPU"] --> P3["03 共享与切分"]
    end
    subgraph MANY["一组卡"]
        direction TB
        P4["04 调度"]
        P5["05 RDMA"]
        P6["06 DRA"]
        P7["07 存储"]
    end
    P8["08 集群可靠性"]
    ONE --> MANY
    MANY --> P8
```

---

## 00-1 · 读本系列需要的 Kubernetes 最小集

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

<!-- v -->

### 调度：高优先级 Pod 怎样抢到位置

![PriorityClass 抢占：高优先级 Pod 放不下时，调度器赶走谁](/img/in-post/kubernetes-native-baseline-preemption.svg){: style="max-height: 440px"}

---

## 00-2 · Kubernetes 扩展机制全景：一个 Pod 经过的各站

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
贯穿例子 llama-sft：4 节点 × 8 卡的 TrainJob，经 Trainer Controller → JobSet Controller → Job Controller 三个控制器变成 4 个 Pod，ownerReferences 把各层串起来。JobSet（kubernetes-sigs，v0.13.0）把几组 Job 当成一个作业：自动建 headless Service，failurePolicy 整组重建，dependsOn 定先后，successPolicy 判成败；它不懂 torchrun，PET_ 变量由 Trainer 填。
一个 Pod 依次经过 API server → 控制器 → 调度器（提交 Binding，API server 检查没在删除、nodeName 为空、调度门为空后写入 nodeName）→ kubelet → containerd，组件只连 kube-apiserver、各自 watch 自己关心的对象；每一站都有扩展点。扩展组件靠 suspend、调度门、schedulerName 等字段让 Pod 在某一站停下或换人。
Operator 是把领域运维动作写进 Controller 调和逻辑的模式，不是 API 对象类型；准入先改后验、都在写 etcd 之前；控制器的队列只存键、Reconcile 水平触发；改变调度三条路：加插件、换调度器、调度前排队；扩展资源只是名字 + 整数；kubelet 建 Pod 依次调 CSI、CRI，containerd 调 CNI、CDI。
</aside>

<!-- v -->

### 改变调度的三条路

![加插件、换调度器、调度前排队：三条路各在哪一步起作用](/img/in-post/kubernetes-extension-points-panorama-pod-stop-by-stop-three-ways.svg){: style="max-height: 440px"}

---

## 00-3 · Kubernetes 实战：五个平台场景，从原生写法到扩展组件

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
训练：PET_NODE_RANK 取编号注解，PET_MASTER_ADDR 是 <job>-0.<service>；backoffLimit: 0（任何一个 Pod 失败，整个作业就失败；换 TrainJob 后由 JobSet 整组重来）；节点失联默认等 300 秒，训练作业改成 60 秒。
推理：startupProbe 给加载模型留时间；GPU 没有空余时用 maxSurge: 0。退出码 137 = SIGKILL，OOMKilled 只是主机内存、不是显存；强制删除不保证节点上的进程已停。
换成扩展组件：TrainJob 十几行，Service、PET_*、/dev/shm 由 JobSet、torch 插件和平台写的 runtime 给出；InferenceService 默认仍是 maxSurge 25%，要写 deploymentStrategy；GPU Operator 靠 NFD 和 gpu.deploy.* 标签给新节点装组件；CSI 驱动在 PVC 提交时建卷；Kueue 让配额不够的作业挂起排队，不再 FailedCreate，同一 cohort 借用空闲配额。
</aside>

<!-- v -->

### 一条 FailedScheduling 消息怎么读

![一条 FailedScheduling 消息怎么读：每段对应调度的哪一步、哪几个节点](/img/in-post/kubernetes-in-practice-five-scenarios-native-to-extensions-failedscheduling.svg){: style="max-height: 440px"}

<!-- v -->

### 节点掉线：每一步发生什么

![gpu-2 断网后，Node、两个 rank 的 Pod 和 Job 在四个时刻的状态](/img/in-post/kubernetes-in-practice-five-scenarios-native-to-extensions-node-lost.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
约 50 秒标成 NotReady，再过 60 秒（自己写的容忍时间）Pod 变成 Terminating，之后一直停着：kubelet 失联，没人确认容器停了。先确认节点关机，再打 out-of-service 污点或删 Node。
</aside>

---

## 01 · 需求清单：原生 K8s 满足不了哪几条

**训练 13 条、推理 5 条，原生只满足 2 条和 1 条；差别在要多久**

![训练与推理要多久：32 卡训练整段占用，推理副本随负载升降](/img/in-post/engine-requirements-and-resource-layer-architecture-how-long.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /engine-requirements-and-resource-layer-architecture.html。
结论原文：训练 13 条原生满足 **2 条**、推理对资源层 5 条，满足 **1 条**；空缺分**缺插件、缺概念、缺信号**三种；满足不了的归成四组：**GPU 属性**、成组、队列、网络与存储；平台分资源层与交付层，分界线是「Pod 能跑了」。
</aside>

<!-- v -->


### 组件装在哪、属于哪一层

![资源层全局图：组件装在哪、属于哪一层](/img/in-post/engine-requirements-and-resource-layer-architecture-two-layers.svg){: style="max-height: 480px"}

<!-- v -->


### 要点

扩容一个副本 5–10 分钟（拉镜像 + 加载权重 + 预热）。

| 80 GB 卡，显式设 0.92 | 权重 | 留给 KV |
|---|---|---|
| 7B | 14 GB | 约 60 GB |
| 30B | 60 GB | 约 14 GB |

<!-- v -->


### 常见误区

- 「`Insufficient nvidia.com/gpu` 说明卡不够」——调度器把「键不存在」与「等于 0」当同一回事；是没有组件把 GPU 上报给 kubelet

<!-- v -->


### 一个 Pod 装几个进程

**每节点一个 Pod：4 节点 32 卡是 4 个 Pod、32 个进程**

![一台 8 卡节点上的两种 Pod 划分](/img/in-post/engine-requirements-and-resource-layer-architecture-pod-per-node-vs-per-process.svg){: style="max-height: 440px"}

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
| 要 80 GB 的卡，拿到 24 GB 的 | 分卡 | GFD 节点标签选节点；按卡选用 DRA |
| 迟迟不运行，`Pulling image` | 拉镜像 | 统一基底、多阶段构建、预热、P2P |
| 容器起不来，`unsatisfied condition` | 建容器 | 规则一；只有 legacy 注入方式才在这一步检查版本，CDI 不检查 |
| `driver version is insufficient`、804、PTX 报错 | 运行 | 规则二、三与 cuda-compat |

表：五种现象出在哪一步、靠什么解决

<!-- v -->


### 三种组合与基线

| 问题 | 答案 |
|---|---|
| 驱动 580 + CUDA 13.1 镜像 + 调用 13.1 新 API | 能跑（minor version 规则），新 API 那一处报 36 |
| 驱动 570 + CUDA 13.1 镜像 | 13.x 基线是 580.65.06——不行，除非数据中心卡 + cuda-compat |
| 基线 | 12.x ≥ 525.60.13；13.x ≥ 580.65.06 |
| 错误码 | 35 驱动太旧 / 36 API 不支持 / 222 PTX 版本 / 804 显卡不支持 compat |

<!-- v -->


### 要点

- device plugin **只计数、无属性、不跨 Pod 共享**；按属性选卡要用 DRA（06）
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
| 时间片 | 无 | 无：后启动的起不来，已启动的再分配也会失败 | 整卡 | 任意 N |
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
| Volcano | 借 B 的 16 卡起；B 回来时默认 actions 里没有回收——不还 |
| Kueue | cohort 借用起；默认 `reclaimWithinCohort: Never`——不还 |
| Slurm | 不借：`GrpTRES` 是硬配额，32 > 16，T 一直 Pending |

<!-- v -->


### Volcano 的 `reclaim` 会拆散一组

**gang 在第一层说「不行」，Volcano 接着问第二层；要整组收回用 `gangreclaim`**

![同一次 reclaim，gang 与 capacity 分两层和放同一层的结果](/img/in-post/ai-job-scheduling-reclaim-tiers.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
在 kind 里跑过（GPU 数假报、CPU 训练）：T 是 4 个 Pod、32 卡，b 要 16 卡。默认分层加 reclaim，T 被驱逐 2 个 Pod，剩 2 个空等；所有插件放一层，T 不动、b 停在 Inqueue；gangreclaim，T 整个被驱逐。来要卡的任务要先能入队：默认 overcommit-factor 1.2，32 × 1.2 − 32 = 6.4，小于 16，b 停在 Pending。
</aside>

<!-- v -->


### 两条路线在控制面里先后经过谁

![Kueue 路线与 Volcano 路线：同一个作业在控制面里先后经过谁](/img/in-post/ai-job-scheduling-gang-queue-topology-two-routes.svg){: style="max-height: 480px"}

<!-- v -->


### 要点

- Volcano：`guarantee ≤ deserved ≤ capability`；Kueue：`nominalQuota` / `borrowingLimit` / `lendingLimit` + 三个抢占开关
- 抢占代价 $$N_{gpu} \times (T_{since\_ckpt} + T_{restart})$$；4 个 Pod 起了 3 个就占着 24 张卡等同伴，两个这样的任务就是死锁
- 只要 gang：Kubernetes v1.38 原生 `PodGroup`（默认关）；要默认就回收：KAI Scheduler
- 选型现状：GKE 官方文档走 Kueue + kube-scheduler；Volcano 登记的 19 家生产用户里 15 家是国内自建 AI 平台

---

## 05 · RDMA 进容器：NCCL 找不到 RDMA 就静默回落

**容器 nccl-tests 只有裸机 1/3——能让它变慢的那几项都不报错**

![带宽只有裸机三分之一时 NCCL 走的是哪条路](/img/in-post/rdma-networking-in-containers-one-third-bandwidth.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /rdma-networking-in-containers.html。
结论原文：容器里 `nccl-tests` 只有裸机三分之一——没请求 RDMA 资源、少用了网卡、没有 GDR 都**不报错**，只是变慢；锁不住内存、接口名写错才直接报错。Multus 给第二张网卡、RDMA device plugin 给 `/dev/infiniband`、`IPC_LOCK` 用来注册内存、peermem / DMA-BUF 给 GDR。
</aside>

<!-- v -->


### RDMA 怎样绕过内核

![一次 RDMA WRITE：控制路径经内核，数据路径绕过内核](/img/in-post/rdma-networking-in-containers-verbs-paths.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
控制路径（建 PD、MR、QP、CQ，映射门铃页）经 `/dev/infiniband/uverbsN` 进内核，只做一次；数据路径上进程写 WQE、敲门铃，网卡按 lkey 读本地 MR、按 rkey 写对端 MR，对端进程不被唤醒。容器因此要设备文件、`IPC_LOCK`（或足够大的 memlock）、RDMA 网卡上的 IP。RDMA 为什么快、READ 与 WRITE 的区别见《通信与互联》的讲义。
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


### RDMA netns 的两种模式

![RDMA netns 的两种模式：宿主机和两个 Pod 各看得到哪些 RDMA 设备](/img/in-post/rdma-networking-in-containers-netns-modes.svg){: style="max-height: 440px"}

<!-- v -->


### 要点

- `NCCL_DEBUG=INFO` 看 `Using network IB/Socket` 与 `/GDRDMA`；`NCCL_NET_GDR_LEVEL` 默认 `PXB`

<!-- v -->


### 常见误区

- 「多机训练慢但没报错，不是网络问题」——NCCL 找不到 RDMA 设备就静默回落 Socket

---

## 06 · DRA：按属性分配 GPU、切片、网卡与 NVLink 域

**驱动写「有什么」，用户写「要什么」，调度器选节点时一起挑好设备**

![DRA 四个对象与 Pod 的字段和互相引用](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-objects.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /dra-gpus-slices-nics-and-nvlink-domains.html。
device plugin 只报一个整数，说不清四件事：显存够大的卡、半张卡、卡和最近的网卡、跨节点走 NVLink 的一组卡。DRA 把整数换成每个设备的属性和容量，分配从 kubelet 移到调度器，结果记在 `ResourceClaim` 的 status 里。
</aside>

<!-- v -->


### 切卡：共享计数器挡住重叠的切法

![共享计数器：分出 3g.40gb 之后，哪些切法还能选](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-shared-counters.svg){: style="max-height: 460px"}

<!-- v -->


### GPU 与网卡成对：两边的 pcieRoot 相同

![GPU 与网卡按 pcieRoot 配对：不写约束与写约束](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-gpu-nic-pairing.svg){: style="max-height: 460px"}

<!-- v -->


### 整柜 NVLink：ComputeDomain

![ComputeDomain 在机柜里建出来的东西](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-compute-domain.svg){: style="max-height: 440px"}

<!-- v -->


### 现在该不该用

| 部分 | 状态 | 怎么做 |
|---|---|---|
| Kubernetes v1.38 的 API | GA | 可以依赖 |
| `ComputeDomain` | 正式支持 | GB200 / GB300 整柜现在就用 |
| 用 DRA 分配 GPU | 尚未正式支持 | 需要成对或按卡选的，划一个节点池试 |

- 同一批卡只归 device plugin 或 DRA 之一
- v1.38 默认不为 DRA 设备抢占；配额和看板要改写法

---

## 07 · 存储与 checkpoint I/O：先看铺法，再改形态，最后买带宽

**分片 + 异步把写带宽需求从 16.7 降到 0.56 GB/s**

![checkpoint 的聚合写带宽，以及分片把它摊给谁](/img/in-post/storage-and-checkpoint-io-write-bandwidth.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /storage-and-checkpoint-io.html。
结论原文：三类负载画像不同——数据集小块随机读靠缓存层，checkpoint 大块顺序写靠并行文件系统的聚合吞吐，权重一写多读靠本地 NVMe 缓存；CSI 只是接口。分片让每个 rank 写自己那份，异步把停顿变成 D2H 拷贝、把带宽需求从 16.7 GB/s 降到 0.56 GB/s（约 30 倍；留余量取 2–3 GB/s 是 6–8 倍）。
</aside>

<!-- v -->


### 同样 1 TB，铺法不同差 16 倍

![1 TB 的三种铺法：格子里是每个存储目标分到多少，最忙的那个决定时间](/img/in-post/storage-and-checkpoint-io-ost-load.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
16 个存储目标、每个 1.25 GB/s（示意数字）。一个文件、条带数 1：13 分钟；64 个文件轮流铺：50 秒；落点不匀：100 秒。按目录设条带：checkpoint 设小，单个大权重文件铺满；布局在建文件时定，之后不变。
</aside>

<!-- v -->


### 带宽的算术

| checkpoint I/O：70B、14 字节 / 参数 ≈ 1 TB | 带宽 |
|---|---|
| 30 分钟一次、同步 1 分钟写完 | 聚合 **16.7 GB/s**、每节点 2.1、每 rank 260 MB/s |
| 异步 | **0.56 GB/s**；代价每节点约 125 GB pinned 内存 |

<!-- v -->


### 要点

- 70B BF16 权重 140 GB：1 GB/s 两分多钟；分发先用本地 NVMe 缓存，首个副本等不起加流式加载，规模大了加 P2P
- 一天写 48 TB：最近 3 份 + 每 4 小时一份 + 每天一份

<!-- v -->


### 三条路径：数据集读、checkpoint 写、权重读

![存储这一层的全局图：数据集读、checkpoint 写、权重读三条路径](/img/in-post/storage-and-checkpoint-io-platform-overview.svg){: style="max-height: 480px"}

<!-- v -->


### 常见误区

- 「checkpoint 写不完只能买更快的存储」——先看文件铺开了没有，再改形态：分片 + `dcp.async_save`

---

## 08 · 集群可靠性：修好的节点凭什么放回

**修好的节点先回到「待验收」，不直接回到「可用」**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：一台 GPU 节点的五个状态
flowchart LR
    NEW["待验收"] -->|"验收通过"| OK["可用"]
    OK -->|"发现硬件故障"| ISO["已隔离"]
    ISO -->|"任务全部离开"| FIX["维修中"]
    FIX -->|"修复动作完成"| NEW
    NEW -->|"验收不通过"| FIX
    FIX -->|"反复修不好"| OUT["已退役"]
```

<aside class="notes" markdown="1">
原文 /cluster-reliability-gpu-node-lifecycle.html。
例子：128 台节点、1024 张 H100，gpu-17 的 3 号卡报 Xid 95，上面跑着 512 卡的训练任务。很多故障只在满载时出现，所以重启后不再报错不能作为放回的依据。
</aside>

<!-- v -->


### 只靠 device plugin 有三个缺口

![gpu-17 的 Node 对象在三个时刻的内容](/img/in-post/cluster-reliability-gpu-node-lifecycle-node-object.svg){: style="max-height: 460px"}

<!-- v -->


### Xid 先分类，再决定要不要隔离

| Xid | 含义 | 怎么办 |
|---|---|---|
| 13 · 31 · 43 | 多为程序错误 | 查代码，不隔离 |
| 63 | 登记了一次行重映射 | 先 cordon，任务结束后重置 |
| 48 · 64 · 95 · 119 | 显存或管理处理器故障 | 隔离，重置或换件 |
| 79 | GPU 从总线上消失 | 隔离，重启整机 |

<!-- v -->


### 从一组变慢的节点里找出那一台

![用两轮配对测试从 8 台节点里找出变慢的一台（带宽为示意值）](/img/in-post/cluster-reliability-gpu-node-lifecycle-pair-test.svg){: style="max-height: 460px"}

<!-- v -->


### 迁走推理副本：先补后停

![迁走节点上的推理副本：直接驱逐与先补后停](/img/in-post/cluster-reliability-gpu-node-lifecycle-inference-drain.svg){: style="max-height: 440px"}

<!-- v -->


### 128 台要备几台（离开时间为假设）

| 换件要多久 | 平均缺几台 | 95% 的把握备几台 |
|---|---:|---:|
| 2 天 | 0.36 | 2 |
| 5 天 | 0.86 | 3 |
| 14 天 | 2.36 | 5 |

故障率取公开论文的上限：每千节点·天 6.50 次

---

## 贯穿线：GPU 是不透明整数，同一个洞贯穿六篇

![GPU 是不透明整数：节点对象里的一个整数，六篇各自的补法](/img/in-post/gpu-cluster-and-resources-series-recap-opaque-integer.svg){: style="max-height: 480px"}

---

## 贯穿线：每一层填一个洞、挖一个新的

| 空缺 | 机制 | 新的洞 |
|---|---|---|
| GPU 是不透明整数 | device plugin | 无属性、不共享 → DRA |
| 一张卡太大 | MIG / HAMi / 时间片 | 几何刚性 / 故障域整卡 / OOM 蔓延 |
| Pod 独立 | gang（Kueue / Volcano） | 默认借了不还；3/4 起来就占卡等同伴 |
| overlay 网卡 | Multus + RDMA plugin | 三层任一缺项静默回落 |
| 节点只有心跳 | 按 Xid 自动隔离与复验 | 误报会减少可用节点，要有熔断 |

---

## 贯穿线：四档寿命，故障多是档位错配

| 档 | 典型对象 | 错配的样子 |
|---|---|---|
| 跨节点 | etcd 里的队列定义、共享存储上的权重与 checkpoint | — |
| 节点 | 驱动、MIG 几何、CDI spec、MPS daemon | 驱动升级打断训练；改 MIG 要先清空卡 |
| Pod | 容器里的库、NCCL 选的路 | 节点没缓存就要现拉镜像和权重 |
| 一瞬间 | 调度器一个周期里的决定 | 不在当场记下就没有了 |

**排障第一问：这两样东西在不在同一档？**

<aside class="notes" markdown="1">
checkpoint 比写它的作业活得长，所以作业可以死，节点可以随时被隔离。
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
- 「checkpoint 写不完只能买存储」——先看条带，再改异步
- 「一张卡标成 Unhealthy，节点就安全了」——其余 7 张卡照样接任务
- 「出现 Xid 就是卡坏了」——13、31 多为程序错误
- 「重启后不再报错就可以放回」——先复验
{: .fragments}

---

## 各篇要点

| 篇 | 一个数 / 一个判据 |
|---|---|
| 01 | 训练 13 条满足 2 条，推理 5 条满足 1 条；扩容 5–10 分钟 |
| 02 | 12.x ≥ 525.60.13、13.x ≥ 580.65.06；错误码 35 / 36 / 222 |
| 03 | 7 计算 / 8 显存 slice；3g.20gb × 2 只放两个 |
| 04 | guarantee ≤ deserved ≤ capability；默认借了不还 |
| 05 | `NCCL_DEBUG=INFO`；`NCCL_NET_GDR_LEVEL` 默认 `PXB` |
| 06 | 成对靠 `matchAttribute: …/pcieRoot`；可消耗容量只记账 |
| 07 | 同步 16.7 GB/s vs 异步 0.56；最忙的存储目标决定时间 |
| 08 | 128 台备 1 到 3 台；修好先复验再放回 |

---

## 下一步

- **引擎内部**：《大规模训练工程》——并行策略与 checkpoint 格式；《大模型推理系统揭秘》——请求调度、KV cache、PD 分离在引擎内
- **通信与网络协议**：《通信与互联》——NCCL 的算法与 channel、RDMA verbs、IB 与 RoCE
- **GPU 硬件与 kernel**：《GPU Kernel 工程》——SM、显存层次、kernel 性能
- **下一个系列**：《模型服务》——把引擎放到这个集群上，包装成对外的 API
