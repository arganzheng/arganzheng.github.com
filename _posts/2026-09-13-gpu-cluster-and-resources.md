---
layout: post
title: 集群与资源：把一组 GPU 节点变成可调度、可维修的资源池（总纲）
subtitle: "Cluster and Resources: Turning GPU Nodes into a Schedulable, Repairable Pool"
tags: [Kubernetes, GPU, 调度, AI, AI-Infra]
catalog: true
date: 2026-09-13 22:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的软件版本有些发布于本文日期之后，见[组件与版本基线](#组件与版本基线)。

## 内容简介

《集群与资源》面向已经跑过训练任务或推理服务、准备把它们放到一个多人共用的 GPU 集群上的工程师，讲引擎下面的那一层：怎样把 GPU、网络、存储组织成一个资源池，让任务拿到它要的卡，坏掉的节点又能及时离开。

它回答的问题是：

> **一个 GPU 集群如何被切分、调度和喂饱？节点坏了怎样修好再放回来？[^q0]**

站在引擎的层面看，集群只要给它八张卡、一个 RDMA 网口和一个能读 checkpoint 的路径。集群这一层的每个设计决定，都是被引擎的某个需求推出来的：

- 训练框架要求 `WORLD_SIZE` 个进程**同时**起来，缺一个就全部等着，所以有 gang scheduling；
- NCCL 要求进程能直接打开 RDMA 设备、注册 GPU 显存，所以有 device plugin、SR-IOV、GPUDirect RDMA 的一整套配置；
- 一个 7B 模型的推理服务只用了一张 80 GB 卡四分之一的显存、不到三成的算力，所以有 MIG、时间片和 HAMi 这类切分方案；
- 训练每半小时写一次几百 GB 的 checkpoint，所以存储要按突发写带宽而不是平均带宽选型；
- 一张坏卡会让 512 张卡一起停下，恢复后还可能再分到它，所以坏掉的节点要自动隔离、修好后重新验收。

每一篇都按这个顺序讲：**引擎提出了什么要求，平台用什么机制满足，这个机制的代价和边界在哪里**。

| 部分 | 篇 | 内容 |
|---|---|---|
| Kubernetes 基础 | 三篇前置 | 最小概念集、扩展机制、五个实战场景 |
| 需求 | 引擎的需求清单与平台架构 | 训练和推理各要什么，原生 Kubernetes 缺什么 |
| 一张卡 | 容器里的 GPU | 驱动 / CUDA 兼容规则、device plugin、镜像 |
| ^^ | GPU 共享与切分 | MIG、时间片、MPS、HAMi：隔离与利用率的取舍 |
| 一组卡 | AI 任务调度 | gang scheduling、队列与配额、拓扑感知；Volcano / Kueue / Slurm / [Ray](/ray-actors-placement-groups-and-kuberay.html) |
| ^^ | RDMA 进容器 | 第二张网卡、RDMA 设备、GPUDirect RDMA |
| ^^ | DRA | 按属性分配：选卡、切卡、GPU 与网卡成对、整柜 NVLink |
| ^^ | 存储与 checkpoint I/O | 并行文件系统与对象存储、写入带宽、权重分发 |
| 整个集群 | 集群可靠性 | 节点的验收、故障发现、隔离、修复、放回与备机 |

Table: 系列的组织

引擎内部怎样计算，见[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)和[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)。把引擎包装成对外的服务，是下一个系列《模型服务》的内容。

> [!TIP] 阅读路标
> - **第 0 部分：Kubernetes 基础（00-1 ~ 00-3）**：[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)、[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)、[《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html)。已熟悉 K8s 概念、扩展机制与日常排障的读者可以跳过，从[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)开始。
> - **第 1 部分：把卡交给任务（01 ~ 07）**：需求清单与整体架构，然后是 GPU、切分、调度、RDMA、DRA 与存储。
> - **第 2 部分：让集群一直可用（08）**：[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)，讲节点坏了以后怎么办。
> - **总结（09）**：[《系列总结与通关自测》](/gpu-cluster-and-resources-series-recap-and-self-test.html)。

系列以 **Kubernetes 上的 NVIDIA GPU 集群**为主线，因为这是当前开源生态最活跃、组件最齐全的组合。Slurm 和 Ray 作为同位替代品在调度篇中对比，不单独展开。


## 缩写

{% include glossary-table.html series="gpu-cluster-and-resources" %}

<details markdown="1" class="glossary-table">
<summary>本系列反复出现的 10 个平台对象（展开）</summary>

| 名字 | 含义 | 在哪一篇展开 |
|---|---|---|
| MIG profile | 一张 GPU 切成的硬件分区规格，如 1g.5gb、3g.20gb；device plugin 上报为 `nvidia.com/mig-1g.5gb` | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 时间片 / MPS | device plugin 的 sharing 配置：一张卡上报为 N 个副本；时间片无隔离，MPS 让几个进程的 kernel 同时跑，带软上限 | ^^ |
| HAMi | 软件层 GPU 切分：`nvidia.com/gpumem`、`nvidia.com/gpucores` 表达显存与算力比例 | ^^ |
| gang（gang scheduling） | 一组 Pod 要么全部调度要么全部不调度；Volcano 用 PodGroup 的 `minMember`，Kueue 用 Workload 准入 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| cohort | Kueue 中一组 ClusterQueue 的集合，成员之间可以借用彼此的空闲配额 | ^^ |
| ResourceFlavor | Kueue 中一种硬件的描述：一组节点标签与污点对应一种卡，如 H100 与 A100 各一个 | ^^ |
| Workload | Kueue 为每个被管理的 Job 创建的准入对象，记录它要多少配额、被哪个 ClusterQueue 准入 | ^^ |
| TAS | Kueue 的 Topology-Aware Scheduling：Topology 对象定义机柜、交换机的层级，Workload 按层级紧凑放置 | ^^ |
| PodGroup / Queue | Volcano 的调度单位与队列；Queue 有 capability、deserved、guarantee 三个配额语义 | ^^ |
| TrainJob | Kubeflow Trainer 的训练任务对象，引用 TrainingRuntime，底层生成 JobSet | ^^ |

Table: 本系列反复出现的平台对象

</details>

## 为什么写这个系列？

### 引擎跑得快不等于集群用得好

一个训练任务的 MFU 到了 45%，一个推理服务的吞吐到了硬件极限的 80%——这是引擎层的成绩。但从集群层面看，还有另一组数字：这个集群有多少张卡处于分配状态、多少张真正在算、多少任务在排队等资源、排队的原因是配额不够还是碎片太多、每张卡每小时花了多少钱、这些钱分摊到哪个团队。

这两组数字经常互相矛盾。一个把单卡吞吐做到极限的推理服务，可能独占了一张 80 GB 的卡却只用了 20 GB 显存；一个 MFU 很高的训练任务，可能为了凑齐 64 张卡，在队列里等了两个小时才开始。**引擎的目标是把给定的资源用满，平台的目标是让给出去的资源尽可能少而够用**。后者是本系列的主题。

> [!NOTE] Java 经验参照：加机器就能扛更多
>
> 后端的扩容经验是一条近乎线性的曲线：无状态服务加副本，数据库加读库，加多少机器就多扛多少流量。GPU 集群上这条曲线是阶梯形的，有两处不成立。一是**容量不是标量**：一个 32 卡的训练作业要 4 台 8 卡节点同时空出来，集群里零散地空着 31 张等于空着 0 张；二是**卡的位置算在容量里**：这 32 张卡还要落在同一个 NVLink 域或同一组交换机下，散开了加的是卡时而不是吞吐。所以"还剩多少容量"这个问题在平台这一层要换成"还能凑出几组什么形状的卡"。

### K8s 不是为 AI 负载设计的

Kubernetes 的核心假设是：工作负载是长驻的、无状态的、单 Pod 独立的、资源需求是 CPU 和内存这样可压缩或可细分的。AI 负载几乎逐条违背这些假设：

- 训练任务是**有限时长**的批处理，而且是**多 Pod 强耦合**的——一个 Pod 起不来其他 Pod 都白等；
- GPU 是**整数个、不可压缩、不能超卖**的资源，默认调度器对它只会计数，不知道 A100 和 H100 的区别，也不知道两张卡之间是 NVLink 还是 PCIe；
- 分布式训练对**网络拓扑**极度敏感，同一机柜和跨机柜的 all_reduce 带宽差几倍，默认调度器完全不考虑；
- 推理服务需要**多 Pod 作为一个副本**（张量并行跨节点），Deployment 和 StatefulSet 都没有这个概念。

所以 K8s 上的 AI 平台，实际上是在原生对象之上叠了一层又一层的扩展：device plugin 和 DRA 解决"GPU 是什么"，Volcano 和 Kueue 解决"多 Pod 一起调度"，LeaderWorkerSet 解决"多 Pod 一个副本"，Multus 和 RDMA device plugin 解决"第二张网卡"。每一层扩展都在填一个原生假设的洞。

> [!NOTE] Java 经验参照：requests 和 limits 就像 -Xms 和 -Xmx
>
> 一台机器上跑几个 JVM，各自的 -Xmx 之和可以大于物理内存——靠的是它们不会同时用满，超卖是常态，紧张了还有 GC 可以挤一挤。`nvidia.com/gpu` 这类扩展资源没有这两条：K8s 要求它的 requests 等于 limits（写了不等会被拒），kubelet 把一个设备 ID 交给某个容器后就从可用集合里删掉，谁也挤不出来。要在一张卡上放两个负载，不能靠"反正用不满"，得换一套机制——时间片、MPS 或 HAMi，各有各的隔离语义和代价，这是[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)整篇要讲的事。

### 卡会坏，而且坏得比想象中频繁

公开的故障率是每千台节点每天 2.34 到 6.50 次。128 台节点的集群，按上限算平均每天就有 0.83 次。一次故障的影响也不止一台机器：训练任务要等所有进程，一张卡坏了，整个任务停下来，从上一个 checkpoint 重来。

任务怎样恢复是训练框架的事。集群要做的是让坏节点离开资源池，修好后证明它是好的，再放回来，并且备够替补的节点。

### 现有材料的断层

- **各组件的官方文档**（GPU Operator、Kueue、Volcano）分别讲得都很清楚，但每一份都假设读者已经知道自己为什么需要它，也不讲组件之间怎么配合；
- **云厂商的托管方案**把这一层封装掉了，用起来方便，但出问题时看不到内部，换厂商时经验不能迁移；
- **HPC 社区的 Slurm 经验**在训练调度上很成熟，但很少和 K8s 生态对话。

本系列想填补的是从"能在一台机器上跑起来引擎"到"能设计和运维一个多人共用的 GPU 集群"之间的那段路。


## 适合哪些读者？

### 跑过训练或推理、准备接手集群的工程师

你已经在一台或几台机器上跑过分布式训练，或者部署过 vLLM 这类推理服务，知道 `torchrun`、`NCCL_DEBUG`、`--tensor-parallel-size` 是什么。现在这些东西要上到一个几十到几百张卡、多个团队共用的集群上，你要回答"任务为什么 Pending"、"为什么这个任务被调度到了跨机柜的节点上"、"怎么让两个小模型共用一张卡"这类问题。

### 从后端或云原生方向转入 AI 平台的工程师

你熟悉 K8s 的基本对象、Operator 模式和 Prometheus，做过微服务的交付和运维。你需要的是：GPU 作为资源和 CPU 有什么本质区别，AI 负载在调度、网络、存储上的特殊要求是什么，GPU 节点的故障为什么不能照搬普通服务器的处理办法。

### 做模型服务和运维的工程师

你负责把模型变成服务。这个系列让你知道底下的 GPU 是怎么被分出来的，它决定了服务的成本结构和扩容速度。

### 引擎开发者，想知道平台对引擎提出了什么要求

反过来：一个训练框架怎样才算"平台友好"（可弹性、可抢占、checkpoint 可恢复），一个推理引擎换到切分出来的 GPU 上要注意什么。本系列每篇的"引擎的需求"一节，也是引擎开发者的接口清单。


## 系列的整体主线

集群上跑着两样东西：训练作业和推理服务。它们经过的组件不同，最后落在同一组 GPU 上。下图画出两条路的全程，本系列讲训练的六步，和推理一侧里与资源有关的三步。

![训练作业与推理请求两条路径：各经过哪些组件、由谁触发，落在哪块硬件上](/img/in-post/gpu-cluster-and-resources-two-paths.svg)

| 图上编号 | 发生了什么 | 哪一篇讲 |
|---|---|---|
| 训练 1 | 用户提交 `TrainJob`，它的 Workload 进 `ClusterQueue` 排队 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 训练 2 | 4 个 Pod 凑齐才放行，调度器把它们绑定到同一组交换机下的 4 台节点（写 Pod 的 `spec.nodeName`） | ^^ |
| 训练 3 | 每台节点上的 kubelet 发现绑到本机的 Pod，依次调用：GPU device plugin / DRA 分 8 张卡，RDMA device plugin 分 RDMA 网卡，CSI 挂卷；再经 CRI 让 containerd 建沙箱（这时 Multus 把第二张网卡接进来）、建容器 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《RDMA 进容器》](/rdma-networking-in-containers.html)<br/>[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 训练 4 | 32 个 rank 各占一张整卡计算；容器里的 CUDA Runtime 要与宿主机驱动兼容 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 训练 5 | rank 之间的 all_reduce 经 RDMA 网卡到另外 3 台节点 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| 训练 6 | 周期性地把训练状态写成 checkpoint | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |

Table: 训练作业的六步与对应的篇

| 图上编号 | 发生了什么 | 哪一篇讲 |
|---|---|---|
| 推理 3 | 副本在 GPU 上计算；这块 GPU 可以是整卡，也可以是一张卡切出来的一份 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 推理 5 | 扩容时新 Pod 绑到一台节点，kubelet 调用 device plugin / DRA（或 HAMi）分一张整卡或切出来的一份，CSI 挂权重卷，再让 containerd 建容器 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 推理 6 | 新副本从存储加载模型权重，加载完才能接流量 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |

Table: 推理一侧与资源有关的三步

推理 1、2、4 是网关、选副本和扩缩容，由《模型服务》系列讲。

图上没有画的是节点坏了的情况：任何一步都可能因为一张卡出错而中断。那台节点怎样被发现、隔离、修复、放回，由[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)讲。

**说明**：

1. **两条路只在硬件上重合。**训练作业走排队、gang、RDMA 和 checkpoint，通常不用切分；推理服务的多数副本用不到 gang 与 RDMA。两条路都要过[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)，所以它排在各机制篇的第一篇。
2. **顺序是「一张卡 → 一组卡 → 整个集群」。**先讲一张卡怎么被容器看见（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）、怎么分给几个负载（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）；再讲一组卡怎么一次拿到（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）、怎么连起来（[《RDMA 进容器》](/rdma-networking-in-containers.html)）、怎么连卡带网卡一起按条件要（[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)）、怎么读写数据（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）；最后讲节点坏了怎样修好再放回来（[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)）。
3. **可靠性放在最后，因为它要用到前面所有机制。**隔离节点靠污点和调度，迁走任务靠 checkpoint，放回之前的验收要跑 GPU 诊断和多机通信测试。

三条交织的线索：

- 引擎线：训练框架的进程组与 checkpoint → 推理引擎的显存与请求队列 → 两者对平台接口的要求
- 机制线：device plugin → 切分与隔离 → 调度器扩展 → 第二张网卡 → 按属性分配 → CSI 与存储选型 → 节点条件与自动隔离
- 取舍线：隔离 vs 利用率 → 排队 vs 碎片 → 拓扑 vs 等待时间 → 写入带宽 vs 存储成本 → 误报 vs 漏报

每一篇都有同样的四段，跳着读也不会丢上下文：

- **引擎的需求**：训练框架 / 推理引擎在这一层提出了什么要求，不满足会发生什么
- **K8s 的空缺**：原生 Kubernetes 为什么满足不了
- **平台的机制**：填这个空缺的组件是什么、怎么工作、怎么配
- **代价与边界**：这个机制引入了什么新问题，什么场景下不该用


## 一个作业跑起来时，集群里多了哪些东西、各活多久

上面那张图画的是路径，下面看对象。一个作业从提交到跑起来，会在集群里留下一串东西，它们**住在不同的地方、由不同的组件创建、寿命差了七八个数量级**。这张表把各篇里出现的主要对象按寿命从长到短排一遍——平台工程里绝大多数"说不清为什么"的故障，在这张表上都能找到解释。

| 对象 | 谁创建它 | 住在哪里 | 活多久 | 哪一篇讲 |
|---|---|---|---|---|
| 数据集与模型权重 | 用户 | 对象存储 | 跨集群、跨重建，是一切的"源" | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| checkpoint | 训练作业自己 | 并行文件系统或对象存储 | **比写它的作业活得长**——作业挂了靠它恢复 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| ClusterQueue 的配额与 cohort、`ResourceFlavor`、`PriorityClass` | 平台管理员 | etcd | 跨作业、跨集群重启，是管理员的策略而不是某个作业的状态 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| Workload / PodGroup（一个作业的准入记录） | Kueue / Volcano 的控制器 | etcd | 作业从提交到结束；suspended 期间它是作业唯一的存在形式 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| NAD（附加网络定义） | 平台管理员 | etcd | 到管理员删除它为止 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| NVIDIA 内核模块、OFED、`nvidia_peermem` | GPU Operator 的 driver DaemonSet；Network Operator 的 OFED 驱动容器 | 宿主机内核 | 到节点重启或驱动升级为止；`nvidia_peermem` 针对 OFED 的 `ib_core` 编译，OFED 换了它要跟着重建 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《RDMA 进容器》](/rdma-networking-in-containers.html) |
| MIG 的 GI / CI 几何 | mig-parted，按节点标签触发 | GPU 的硬件配置 | 到下一次重配；而重配要求受影响的卡上**没有任何进程** | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| CDI spec（`/etc/cdi/nvidia.yaml`） | `nvidia-ctk cdi generate` | 宿主机文件 | 到下次生成；驱动换了而它没重新生成就是过期的 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| `nvidia.com/gpu: 8` 这个计数（时间片 / MPS 时是上报的副本数） | device plugin 的 `ListAndWatch` | 节点对象的 `allocatable` | 到插件下一次重发；一张卡报关键 Xid 就减一，已占用它的 Pod 不受影响 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 节点上的镜像层与权重缓存 | containerd 拉取；`LocalModelCache` 预热 | 节点磁盘 | 到被 GC 或淘汰；决定下一次冷启动快不快 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| FUSE 客户端进程（缓存层的挂载点）、MPS control daemon | CSI driver 的 DaemonSet 或 mount Pod；device plugin 起的 MPS DaemonSet | 节点上的常驻进程 | 到它重启为止；它挂了，用它的 Pod 一起受影响 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| ResourceClaim 的分配结果、kubelet 记下的设备分配 | 调度器 + DRA 驱动；kubelet 的 device manager | etcd，加节点上准备好的 CDI 设备名；kubelet 的 checkpoint 文件 | 绑定它的 Pod 的一生 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) |
| 容器里的 CUDA Runtime 与框架 | 镜像 | 容器文件系统 | Pod 的一生；换一次就要重新拉几个 GB | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| Pod 的第二张网卡、`libvgpu.so` | Multus 调 delegate CNI；HAMi 的 device plugin 挂入 | 容器的 network namespace 与文件系统 | Pod 的一生 | [《RDMA 进容器》](/rdma-networking-in-containers.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| NCCL 选定的通信路径 | 训练进程里的 NCCL | 进程内存 | 进程的一生；启动时探测一次，失败只降级不报错 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| 异步 checkpoint 的主机内存副本 | `dcp.async_save` | 主机内存 | 从拷出显存到写完存储 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| Volcano 的 `Session` 与它做出的抢占决定 | 调度器 | 调度器内存 | 一个调度周期，默认 1 秒 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |

Table: 各篇的主要对象，按寿命从长到短

**从表里得出的结论**：

**1、寿命只有四档，而且档位之间不能互相代替。**跨节点（etcd 里的对象、共享存储上的文件）、节点（驱动、MIG 几何、CDI spec、FUSE 客户端这类节点上的常驻进程）、Pod（容器里的库、ResourceClaim、NCCL 选定的路径）、一瞬间（Volcano 一个调度周期里的决定，没被记下就不会再有）。想把一样东西挪到更长的档位，要么给它找一个外部存储，要么接受它每次重建。

**2、集群的很多故障是寿命错配。**驱动升级是节点档的动作，它打断的是 Pod 档的训练作业；MIG 几何也在节点档，改它要先驱逐卡上所有 Pod；MPS 的 control daemon 是节点档的单点，服务的却是 Pod 档的客户端；CDI spec 是节点上的文件，驱动变了它不会自己变（jit-cdi 模式在每次创建容器时即时生成，没有这个问题）。遇到一个解释不了的故障，先问**「这两样东西是不是不在同一档」**。

**3、checkpoint 比写它的作业活得长。**这是作业可以死、节点可以随时被隔离的前提。所以它的写入路径（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的聚合写带宽）值得单独花一章。

**4、修节点就是清掉节点档的东西。**重启节点会重新加载驱动、清掉软件状态，也会清掉还没收集的内核日志。所以[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)要求动手之前先留证据，修完以后重新验收。


## 章节结构与分章导读

### 第 0 部分：Kubernetes 基础（00-1 ~ 00-3）

已熟悉 K8s 概念、扩展机制与日常配置排障的读者，可直接跳过这三篇，从[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)开始阅读。

#### （00-1）读本系列需要的 Kubernetes 最小集

[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)按概念之间的依赖，逐个讲后面各篇用到的原生概念，每个概念配一张图和一个能在普通集群里跑的例子。不需要 GPU。

这一篇会讨论：

- 控制面与节点组件；对象的 metadata、spec、status，控制器怎样调和；
- Pod 的组成、phase / conditions / 容器状态三层、三种 probe，以及一个 Pod 从创建到 Ready 的全过程；
- Deployment 与 ReplicaSet、Job 与 Indexed Job、StatefulSet、DaemonSet，以及它们怎样建出 Pod；
- Pod 网络：每个 Pod 一个 IP，CNI 怎样建 veth、分地址，跨节点的 overlay 与直接路由，NetworkPolicy，以及第二张网卡为什么要靠 Multus；
- Service、EndpointSlice 与 Headless Service；requests 与装箱、标签与污点、优先级与 ResourceQuota；
- emptyDir、hostPath 与 PVC；ConfigMap 与 Secret 的注入方式和更新语义，Secret 为什么不等于加密；
- ServiceAccount 与 RBAC；HPA、KEDA 加副本，Cluster Autoscaler 与 Karpenter 加节点。

核心问题是：

> **Kubernetes 怎样把一份 YAML 变成节点上运行的进程？两台节点上的 Pod 怎样直接用对方的 IP 通信？Pod 在跑，为什么不接流量？两个有编号的 Pod 为什么不一定同时启动？[^q1]**

#### （00-2）Kubernetes 扩展机制全景：顺着一个 Pod 从提交到运行逐站拆解

[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)先用一张全景图把扩展点画在一个 Pod 从提交到运行走的路上，接入方式分自定义资源（CRD + 控制器）、插件 / 钩子、控制字段三类，节点侧插件另由 DaemonSet 部署；再讲这条路上的五个组件，然后从 API server 到节点逐站讲扩展点。后面各篇反复出现的 CRD、Operator、准入 webhook、调度器插件、device plugin、DRA、CRI、CDI、CNI、CSI、DaemonSet，都挂在这些点上。

这一篇会讨论：

- 一个 Pod 的全程：五个组件跑在哪、各自 watch 什么、写什么，为什么只有 kube-apiserver 连 etcd；调度器经 Binding 写 `nodeName`；
- CRD 怎样让 API server 多认识一种对象，控制器怎样用 informer 缓存和工作队列把它变成实际的 Pod；`TrainJob` 怎样经 Trainer、JobSet、Job 三个控制器变成 Pod，以 Kubeflow Trainer 的 Reconcile 为例讲 Operator 模式；
- 准入链：webhook 和 CEL 准入策略怎样在对象写进 etcd 之前改写或拒绝它；
- 调度框架的扩展点、第二调度器与 `schedulerName`、调度前排队（`suspend` 与调度门）三条改变调度行为的路；
- 扩展资源、device plugin 与 DRA 三种让调度器数得出设备的写法；kubelet 建 Pod 时依次调用的 CSI、CRI、CNI、CDI；
- DaemonSet、节点标签与污点怎样把节点代理装到每台节点上。

核心问题是：

> **一个 4 节点、每节点 8 卡的训练作业，从 `kubectl apply` 到容器里的进程开始训练，中间要经过哪几处扩展点？每一处由本系列的哪个组件接管？[^q2]**

全文用一个贯穿的例子 `llama-sft`（4 节点 × 8 卡的 `TrainJob`，在 Kueue 队列里排队，带 RDMA 网卡和共享 checkpoint 卷），每一章讲它走到这一站时是哪个扩展点在起作用；各组件的细节留给后面的正文。

#### （00-3）Kubernetes 实战：五个平台场景，从原生写法到扩展组件

[《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html)用前两篇的概念把平台上最常做的五件事配出来。每个场景先只用 Kubernetes 自带的对象，给出配置、验证命令、最常见的出错方式和去哪里看原因；最后换成平台上常装的扩展组件（Kubeflow Trainer、KServe、GPU Operator、CSI 驱动、Kueue）再做一遍，看它替你写了什么、出错时多出哪几处要看。

这一篇会讨论：

- 排障的基本功：Pod 的 status、事件、容器日志、组件日志各存在哪；从 `STATUS` 判断 Pod 停在哪一站；停在 API server、控制器、调度器、kubelet 时各报什么错、查什么；
- 跑一个两机 16 卡的训练作业：Indexed Job + headless Service、`backoffLimit: 0`、`/dev/shm`；节点失联以后每一步发生什么；换成 `TrainJob` 和平台写的 runtime；
- 上线一个推理服务：Deployment、三种 probe、Service、`maxSurge: 0` 的滚动更新；CrashLoopBackOff 的退出码，`OOMKilled` 与显存不够的区别；换成 KServe 的 `InferenceService`；
- 把 GPU 节点隔出来：标签、污点与容忍，新节点上的 DaemonSet 与 GPU 数；换成 GPU Operator，新节点上的组件自动装齐；
- 接上共享存储写 checkpoint：NFS 的 PV 与 `ReadWriteMany` 的 PVC、`ephemeral-storage` 与 `Evicted`；换成 CSI 驱动按需建卷；
- 多团队共用一批 GPU：ResourceQuota、PriorityClass 与抢占、ServiceAccount 与 RBAC；换成 Kueue，配额不够时排队、团队之间借用空闲配额。

核心问题是：

> **用原生 Kubernetes 跑一个多机训练作业、上线一个推理服务、让几个团队共用一批 GPU，各要配哪些对象？一个 Pod 不正常时，信息存在哪几处，怎样从 `STATUS` 判断它停在哪一站？[^q3]**

各扩展组件的原理，以及成组调度、GPU 掉卡、NCCL hang 这类 AI 作业特有的问题，这一篇只指出去哪一篇看，在后面讲对应组件的文章里展开。

### 第 1 部分：把卡交给任务（01 ~ 07）

GPU、调度、RDMA、DRA 与存储，先从引擎对平台的需求清单讲起。

#### （01）引擎的需求清单与资源层的整体架构

[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)建立整个系列的组织视角。它不装任何组件，只回答一个问题：**训练框架和推理引擎到底对平台提出了哪些要求？**

这一篇会讨论：

- 训练任务的形态：`torchrun` 启动的进程组、rendezvous、`MASTER_ADDR` / `WORLD_SIZE` / `RANK` 的语义，为什么任何一个进程挂掉整个任务就停；
- 训练任务的资源需求：整数个 GPU、节点间高带宽低延迟网络、周期性的大块顺序写（checkpoint）、持续的小块随机读（数据集）；
- 推理服务的形态：一个模型副本可能是一个进程、一个 Pod、或跨节点的一组 Pod；prefill 与 decode 两个阶段对资源的不同要求；
- 推理服务的资源需求：显存是硬约束（权重 + KV cache），扩容一个副本的时间由权重加载决定，缩容要等在途请求答完，卡才能收回；
- 两类负载对平台的矛盾要求：训练要独占和拓扑，推理要共享和弹性；训练是有限时长的批处理，推理是长驻服务；
- 平台的两层拆分：资源层（设备、切分、调度、网络、存储、可靠性）和交付层（Serving、网关），资源层交出去的是什么；本系列后面各篇只展开资源层；
- 组件全景图：NVIDIA GPU Operator、device plugin / DRA、Volcano / Kueue、Kubeflow Trainer / KubeRay、NVSentinel，各自落在哪一层、解决哪条需求；
- 同位替代：Slurm 集群和 Ray 集群在这张图上的位置，为什么 HPC 出身的团队和云原生出身的团队会选不同的路。

核心问题是：

> **一个 4 节点 32 卡的训练任务和一个 TP=2、副本数动态变化的推理服务，各自对平台提出的需求列成一张表，哪几条是原生 Kubernetes 满足不了的？[^q4]**

这一篇也会划清本系列的边界：引擎内部的机制（并行策略、KV cache 管理、调度算法）被当作已知的需求来源，不展开；NCCL 和 RDMA 的协议内部被当作黑盒，只讨论如何让它们在容器里工作。

实践：搭起系列贯穿使用的最小集群（1 台控制面加 3 台单卡 GPU worker，可以是云上按需实例），装好 K8s，先不装任何 GPU 相关组件，提交一个请求 GPU 的 Pod 观察它为什么 Pending。

#### （02）容器里的 GPU：驱动、CUDA、device plugin 与镜像

[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)解决最基础的问题：一个容器怎样才能用上 GPU。这个问题看起来只是"装个插件"，实际上涉及内核驱动、用户态库、容器运行时和 K8s 四层之间的版本契约。

这一篇会覆盖：

- GPU 软件栈的分层：内核态驱动（`nvidia.ko`）、用户态驱动库（`libcuda.so`）、CUDA Runtime（`libcudart.so`）、cuDNN / NCCL 等库；哪些在宿主机、哪些在容器里、边界为什么划在那里；
- CUDA 兼容规则：向后兼容（新驱动跑旧 Toolkit，无条件成立）、minor version compatibility（CUDA 11 起，同一大版本内旧驱动跑新 Toolkit，要求 SASS 而非 PTX）、forward compatibility（跨大版本，需要 `cuda-compat` 包，仅数据中心 GPU）；CUDA 12.x 要求驱动 >= 525、CUDA 13.x 要求 >= 580 这类基线怎么查；
- 为什么 PyTorch 的 wheel 自带 CUDA Runtime 但不带驱动，`torch.version.cuda` 与 `nvidia-smi` 显示的 CUDA 版本为什么可以不同；
- NVIDIA Container Toolkit：`nvidia-container-runtime` 作为 OCI runtime hook 把驱动库和设备文件注入容器；`NVIDIA_VISIBLE_DEVICES` 与 `NVIDIA_DRIVER_CAPABILITIES`；CDI（Container Device Interface）把注入写成一份声明；
- Kubernetes device plugin 机制：`ListAndWatch` 与 `Allocate` 等 gRPC 接口，节点上报 `nvidia.com/gpu` 扩展资源，Pod 用 `resources.limits` 请求；这套机制的局限——只能计数、不能表达属性、不能跨 Pod 共享；
- NVIDIA GPU Operator：用 `ClusterPolicy` CRD 统一管理驱动容器、Container Toolkit、device plugin、GPU Feature Discovery、DCGM Exporter、MIG Manager，节点标签（`nvidia.com/gpu.product` 等）从哪里来；
- 按型号和显存选卡的两种做法：GFD 节点标签、按规格拆资源名；它们只能选到节点，选不到某一张卡；
- 镜像：官方 `nvidia/cuda` 基础镜像的 `base` / `runtime` / `devel` 三种变体；PyTorch、vLLM 官方镜像的层结构；多阶段构建把 devel 基底换成 base，通常能去掉 5 GB 以上；镜像拉取时间对训练启动和推理扩容的影响，以及镜像预热和 P2P 分发。

核心问题是：

> **宿主机驱动 580（原生 CUDA 13.0）、镜像里 CUDA 13.1 编译的 PyTorch、代码里调用了 CUDA 13.1 新增的 API——这个组合能跑吗？如果宿主机驱动是 570（原生 CUDA 12.8）呢？答案取决于三条兼容规则中的哪一条适用。[^q5]**

实践：在集群上装 GPU Operator，验证 Pod 能看到 GPU；故意构造一个驱动与 CUDA 版本不匹配的镜像，读懂报错。

#### （03）GPU 共享与切分：MIG、时间片、MPS 与 HAMi

[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)处理利用率问题。一张 80 GB 的 H100 跑一个 7B 模型的推理服务，显存用了 20 GB、算力峰值不到 30%——剩下的部分怎么给别人用？这个问题在推理和开发环境里非常普遍，而 device plugin 的默认答案是"不能"。

这一篇会覆盖：

- 共享的四个层次：不隔离（多进程直接共用）、时间片（驱动层轮转）、MPS（几个进程的 kernel 直接提交、同时跑，可限显存和算力比例）、MIG（硬件分区，独立的 SM、L2 和显存带宽）；各自的隔离强度、故障域和性能开销；
- MIG 的机制：Ampere 及之后的数据中心 GPU 支持；GPU Instance 与 Compute Instance；A100 40 GB 的 profile（`1g.5gb` × 7、`2g.10gb` × 3、`3g.20gb` × 2、`7g.40gb` × 1）与 H100 的对应；分区几何不能任意组合；改变 MIG 配置要清空 GPU 上的所有进程；
- MIG 在 K8s 里：GPU Operator 的 MIG Manager 用 `nvidia.com/mig.config` 节点标签驱动配置；device plugin 的 `single` 与 `mixed` 策略——前者上报 `nvidia.com/gpu`，后者上报 `nvidia.com/mig-1g.5gb` 这类细分资源；
- 时间片与 MPS 在 device plugin 里的配置：`sharing.timeSlicing` 与 `sharing.mps` 把一张卡上报为 N 个副本；两者互斥且节点级生效；MPS 支持仍标为实验性，device plugin 不支持把它和 MIG 同用；时间片没有显存隔离——一个进程多占了显存，同卡的其他进程就可能 OOM；
- HAMi：CNCF 孵化项目，用 `nvidia.com/gpumem` / `nvidia.com/gpucores` 表达细粒度请求，通过 CUDA API 拦截（`libvgpu.so`）在软件层强制显存上限和算力比例；它与 NVIDIA 官方 device plugin 互斥；HAMi-DRA 子项目用 DRA 表达同样的请求；
- 商业 vGPU（NVIDIA vGPU / vCS）与虚拟机场景的简要对照，为什么容器场景下它不是主流；
- 切分对引擎的影响：一个 MIG 实例上的推理吞吐不能直接按整卡的 1/7 算，要看瓶颈在显存带宽还是算力，切分也不提高同一个模型的总吞吐；NCCL 对 MIG 实例之间通信的支持仍是实验性的，训练不切分；
- 决策树：训练不切；推理服务按模型大小和 SLA 选 MIG（要隔离）或 HAMi / MPS（要弹性）；开发环境和 notebook 用时间片。

核心问题是：

> **同一张 A100 40 GB 上跑三个小模型的推理服务，用 MIG `3g.20gb` + `3g.20gb`、用 HAMi 按显存切三份、用时间片开三个副本——三种方案在隔离性、总吞吐、故障影响范围上各自怎样？哪种方案下一个服务的 OOM 会拖垮另外两个？[^q6]**

实践：在一张 GPU 上分别配置 MIG（若硬件支持）和 HAMi，各部署两个推理服务，用压测对比总吞吐和尾延迟；故意让其中一个服务 OOM，观察另一个是否受影响。

#### （04）AI 任务调度：gang scheduling、队列与拓扑感知

[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)从一张卡转到一组卡。默认的 kube-scheduler 一个 Pod 一个 Pod 地调度，对训练任务来说这是致命的：一个作业的 4 个 8 卡 Pod 调度了 3 个，第 4 个等不到一台空机，前 3 个占着 24 张卡空转，其他任务也进不来——死锁。

这一篇会覆盖：

- gang scheduling 的定义：一组 Pod 要么全部调度要么全部不调度；`minMember` 语义；为什么它必须在调度器层面实现而不能靠应用层重试；
- Kubernetes 原生的 `PodGroup`：v1.38 已经能整组调度、写一条拓扑约束，默认关着，没有队列和配额；
- Volcano：`PodGroup` 与 `Queue` CRD，`vcjob` 的任务模板，调度器的 action（enqueue / allocate / preempt / reclaim / backfill）与 plugin（gang / priority / drf / binpack / capacity）流水线；Queue 的 `capability` / `deserved` / `guarantee` 三个配额语义；
- Kueue：不替换调度器而是做准入控制——`Workload` 被 `LocalQueue` 提交到 `ClusterQueue`，配额按 `ResourceFlavor` 划分，`cohort` 之间借用配额；Job 被 `suspend` 直到配额准入；`AdmissionCheck` 与集群自动扩缩容的配合；
- 两者的差别：Volcano 是"一个更懂批处理的调度器"，Kueue 是"调度器之前的配额闸门"；再加上默认就会回收的 KAI Scheduler，什么场景选哪个，能不能一起用；
- 回收的坑：Volcano 默认分层下，`reclaim` 会把一组 Pod 拆开，要整组收回得用 `gangreclaim`；
- 拓扑感知：为什么同一台机器内的 8 张卡要一起给，为什么同一机柜的节点要一起给；Kueue 的 Topology-Aware Scheduling（`Topology` CRD、`podset-required-topology` / `podset-preferred-topology` 注解）；Volcano 的网络拓扑感知调度；节点标签从哪里来（NVIDIA 的拓扑标签、云厂商的 placement group）；
- 抢占与优先级：训练任务被抢占的代价（丢失自上次 checkpoint 以来的进度）如何影响抢占策略；`PriorityClass` 与队列优先级的交互；
- 训练任务的 K8s 表达：Kubeflow Trainer 的 `TrainJob` / `TrainingRuntime`（基于 `JobSet`），它如何生成 `PodGroup` 与调度器对接；`torchrun` 的 rendezvous 在 K8s 里怎么落地（headless Service 与稳定的 DNS 名）；
- Slurm 的对照：`sbatch` / `srun`、partition、GRES、`--exclusive`、backfill 调度——哪些是 Slurm 原生就有、K8s 要靠扩展补上的；Slinky 项目（`slurm-operator`、`slurm-bridge`）把 Slurm 搬进 K8s 的两种方式；
- Ray 的对照：Ray 自己的调度器（placement group、资源标签）与 K8s 调度器的分工；KubeRay 的 `RayCluster` / `RayJob` / `RayService`，Ray autoscaler 与 K8s 节点自动扩缩容的两层关系。

核心问题是：

> **两个团队各有 16 卡的配额，A 团队提交了一个 32 卡的任务，B 团队的卡空着。在 Volcano、Kueue 和 Slurm 里，这个任务分别会怎样？借用、抢占、等待三种行为各自的配置是什么？[^q7]**

实践：不需要 GPU。在 kind 集群里假报 4 台 8 卡节点，把核心问题按原数字跑一遍：原生调度器、原生 `PodGroup`、Kueue、Volcano 各会怎样，附真实输出。

#### （05）RDMA 进容器：第二张网卡、设备注入与 NCCL 验证

[《RDMA 进容器》](/rdma-networking-in-containers.html)讲节点之间的管道。多机训练的速度上限由节点间网络决定：NCCL 要直接打开 RDMA 设备、让网卡直接读写显存，而 K8s 默认只给每个 Pod 一张走 overlay 的虚拟网卡。配错了任务照样能跑，只是慢，所以这一篇有一半篇幅在讲怎么验证。

这一篇会覆盖：

- 为什么 K8s 默认网络不够：CNI 给每个 Pod 一张 veth 网卡走 overlay，NCCL 需要的是直接访问 RDMA 设备（`/dev/infiniband/*`）和 GPUDirect RDMA（网卡直接读写显存）；
- 第二张网卡的机制：Multus CNI 让 Pod 挂多个网络；`NetworkAttachmentDefinition`；host-device / macvlan / IPoIB 几种接入方式；
- 把 RDMA 设备给容器：RDMA shared device plugin（多个 Pod 共享一个 HCA，上报 `rdma/rdma_shared_device_a` 这类资源）与 SR-IOV device plugin（每个 Pod 一个 VF，隔离更强）；RDMA 子系统的 shared / exclusive 网络命名空间模式；RDMA 怎样绕过内核在[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)里讲；
- NVIDIA Network Operator：用 `NicClusterPolicy` 统一部署 OFED / DOCA 驱动容器、device plugin、Multus 与 IPAM；它与 GPU Operator 如何配合启用 GPUDirect RDMA（DMA-BUF 或 `nvidia-peermem`）；
- 验证与排障：容器内 `ibv_devinfo`、`nccl-tests` 的 all_reduce 带宽、`NCCL_DEBUG=INFO` 里判断走了 IB 还是 socket；常见的坑——Pod 没拿到 RDMA 设备而回退到 TCP、`NCCL_IB_HCA` 选错网卡、`NCCL_SOCKET_IFNAME` 指向 overlay 网卡。

核心问题是：

> **一个 8 节点 64 卡的训练任务，`nccl-tests` 在容器里测出的 all_reduce 带宽只有裸机的三分之一。从 Pod 的网络配置、device plugin 的资源分配、NCCL 的环境变量三个层面，各自可能出了什么问题？[^q8]**

实践：没有 RDMA 网卡时，用内核的 Soft-RoCE 逐条验证容器里缺设备文件、缺锁内存权限、缺 GID 时各报什么错；有网卡的集群照清单配 Multus 和 RDMA device plugin，再跑 `nccl-tests`（这部分没有在真集群上跑过）。

#### （06）DRA：按属性分配 GPU、切片、网卡与 NVLink 域

[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)讲同一件事的新办法。前面几篇用 device plugin 分 GPU 和网卡，写法都是「要几个」；要显存够大的卡、要半张卡、要卡和离它最近的网卡，都得绕路。DRA（Dynamic Resource Allocation，动态资源分配）让驱动把每个设备的属性发布出来，由调度器按条件挑。

这一篇会覆盖：

- DRA 的四个对象：`ResourceSlice` 写有什么，`ResourceClaim` 写要什么，`DeviceClass` 与 `ResourceClaimTemplate`；一次分配从发布属性到注入容器经过谁，代价是什么；
- 选卡：用 CEL 表达式按显存选；`firstAvailable` 写第二选择；老写法 `nvidia.com/gpu: 1` 不改也能走 DRA；
- 切卡：用共享计数器描述 MIG 互相重叠的切法；用可消耗容量按 GB 分一张卡，以及它为什么不等于隔离；
- GPU 与网卡成对：两个驱动发布同一个标准属性 `pcieRoot`，一条 `matchAttribute` 把它们对上；DRANET 怎样把网卡放进 Pod，与 Multus 加 device plugin 对照；
- 整柜 NVLink：GB200 NVL72 上，`ComputeDomain` 给每个作业起 IMEX 守护进程、发通道；它与拓扑调度的分工；
- 现在该不该用：Kubernetes 一侧已经 GA，NVIDIA 驱动只有 `ComputeDomain` 正式支持；抢占、配额、看板各受什么影响。

核心问题是：

> **device plugin 只报一个整数。要显存够大的卡、要半张卡、要卡和离它最近的网卡、要能跨节点走 NVLink 的一组卡，这四件事怎样告诉调度器？现在能不能在生产集群上用？[^q9]**

实践：不需要 GPU。在 kind 集群里用社区的示例驱动模拟 GPU 和网卡，把选卡、切卡、配对各跑一遍。

#### （07）存储与 checkpoint I/O：条带化、带宽与容量、数据与权重的读

[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)讲数据进出 GPU 的管道。训练能否长期运行由 checkpoint 能否按时写完决定，推理副本多久能接流量由权重多久读得进来决定。这两件事在单机上都不是问题，上了集群就成为主要瓶颈。

这一篇会覆盖：

- 三类需求：数据集读取、checkpoint 写入、权重分发，各要多少带宽和容量、重复读几遍；并行文件系统、对象存储、缓存层、本地 NVMe 各接哪一类；
- 条带化：一个文件怎样切块铺到多台服务器；同样 1 TB，铺法不同能差 16 倍；checkpoint 目录和权重目录为什么要设不同的条带；
- checkpoint 的账：70B 的训练状态约 1 TB，1 分钟写完要 16.7 GB/s；分片与异步各改变哪个数；一天写 48 TB，留几份；恢复时所有 rank 一起读；
- 训练数据：三种数据格式三种读法；缓存层的命中、预热与淘汰；缓存在哪台节点，调度器不知道；
- 权重分发：直挂、本地缓存、权重进镜像、P2P、流式加载各省掉哪一段；GPUDirect Storage 什么时候值得；
- 卷怎样进 Pod，上线前量哪三个数，十几分钟的 checkpoint 慢在哪。

核心问题是：

> **一个 8 节点 64 卡的训练任务，训练状态约 1 TB，每 30 分钟写一次 checkpoint，要求训练为此停顿不超过 1 分钟。存储要提供多少聚合写带宽？每个 rank 各写自己的分片、先拷到主机内存再后台写，这两种做法各自改变了哪个数字，代价是什么？[^q10]**

实践：`stripe.py` 算不同铺法要写多久；`dcp-bench.py` 在自己的存储上量单文件、同步、异步三个数。

### 第 2 部分：让集群一直可用（08）

#### （08）集群可靠性：一台 GPU 节点从验收到退役

[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)跟着一台节点走完一生：先通过验收进入资源池，出故障后被发现、隔离、修复，再验收一次才能放回，修不好就退役。例子是一个 128 台节点、1024 张 H100 的集群，凌晨三点 3 号卡报了 Xid 95。

这一篇会覆盖：

- 一台节点的五个状态，以及它们在 Node 对象里记在哪里；为什么只靠 device plugin 标成 Unhealthy 不够；
- 单卡、单机、多机三级验收，用两轮配对测试找出变慢的那台节点；
- 五类故障信号；训练任务怎样上报可疑的卡；按 Xid 编号分清硬件故障和程序错误；显存的行重映射；不报错却会算错的卡；
- 隔离要抢在任务重启之前；训练和推理各什么时候迁走；用熔断防止误报隔离整个集群；
- 重启应用、重置 GPU、重启节点、换件四种动作怎样选；
- 放回之前重新验收，用历史数据识别反复出故障的节点；计划内的驱动升级怎样分批做；
- 由故障率和维修时间算出要备几台节点；
- 用 NVSentinel 把整个流程配出来，从只观察到自动修复分五步放开。

核心问题是：

> **坏掉的机器怎样离开资源池，修好以后凭什么回来？128 台节点的集群要多备几台？[^q11]**

### 总结（09）

#### （09）系列总结与通关自测

[《系列总结与通关自测》](/gpu-cluster-and-resources-series-recap-and-self-test.html)不讲新内容：把各篇正文压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测——十道判断与计算、五道跨篇综合、若干道面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是各篇能不能连起来用；读完正文再做。

### 第一遍怎么读

这个系列篇幅长，不用从头读到尾。先找到自己的情况，只读对应的几章，其余的等用到再查：

| 你的情况 | 第一遍读 | 先跳过 |
|---|---|---|
| 没用过 Kubernetes | [《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)第二、三、四、七章<br/>[《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html)第二、三章 | 《Kubernetes 扩展机制全景》，等读到某个扩展组件再回来查 |
| 在集群上提交训练任务 | [《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)第二章<br/>[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)第二、八、九章<br/>[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)第四章 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)全篇：训练几乎不切分 |
| 在集群上部署推理服务 | [《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)第三章<br/>[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)第六章<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)第二、六、七章<br/>[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)第六章 | [《RDMA 进容器》](/rdma-networking-in-containers.html)全篇，除非要跨节点部署一个副本 |
| 从零搭一个集群 | [《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)第六、七章<br/>[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)第二、四、七章<br/>[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)第六章先定用哪个调度器，再读第四章或第五章<br/>[《RDMA 进容器》](/rdma-networking-in-containers.html)第四、五、六章<br/>[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)第二、三、八章 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)里没有选中的那个调度器 |
| 集群已经在跑，负责排障和维修 | [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)第二到七章<br/>[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)第二到五章里的「怎么查、怎么修」<br/>[《RDMA 进容器》](/rdma-networking-in-containers.html)第七章<br/>[《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html)第二章 | 各篇的实践一章 |
| 没有急事，想建立整体认识 | [《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)第四、六、七章<br/>[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)第二、六章<br/>[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)第二章 | 各篇的配置和源码 |

Table: 按手上的情况选第一遍读什么

第一遍不用记组件名和字段。每看到一个组件，停下来问一句：**它满足的是引擎的哪条需求，原生 Kubernetes 为什么做不到？** 能答出来，再往下读。

## 贯穿全系列的实践线

系列的练手项目是**把一个能排队、能跑多机训练、能隔离坏节点的资源池，一层一层搭出来**。它不追求生产级的高可用，但每一层都用真实组件，每一个决定都能对照到前面讨论的引擎需求：

- **[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)**：裸 K8s 集群 · 一个 Pending 的 GPU Pod；三到四节点，先不装任何 GPU 组件
- **[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)**：GPU Operator · 版本不匹配的复现；Pod 能看到 GPU，读懂兼容报错
- **[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)**：MIG 或 HAMi 切分 · 两个共卡的推理服务；压测对比吞吐，验证隔离
- **[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)**：kind + 假报的 32 张 GPU；不需要 GPU，看 gang、借用、回收在 Kueue 和 Volcano 里各怎样
- **[《RDMA 进容器》](/rdma-networking-in-containers.html)**：Soft-RoCE；不需要 RDMA 网卡，看容器里缺一样东西报什么错。真网卡集群的清单另附
- **[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)**：kind + 示例驱动；不需要 GPU，看调度器怎样按属性挑设备
- **[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)**：`dcp-bench.py`；量单文件、同步、异步三个写入带宽
- **[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)**：NVSentinel 自带的故障注入演示；不需要 GPU，看一台节点被隔离、迁走、修复

清单和脚本放在 [`ai-learning-labs/gpu-cluster-and-resources`](https://github.com/arganzheng/ai-learning-labs/tree/main/gpu-cluster-and-resources)。按要不要硬件分两类：

- **不需要 GPU 和 RDMA 网卡**：调度、DRA、Soft-RoCE、存储的脚本，一台装了 Docker 的 Linux 机器就能做，文中的输出是在 GitHub Actions 里实际跑出来的；可靠性的演示也不需要 GPU。
- **需要 GPU 节点**：装 GPU Operator 和切卡，云上三到四台单卡实例就够，MIG 需要 A100 / H100 这类数据中心 GPU；容器里的 RDMA 验证需要带 IB 或 RoCE 网卡的实例。这一类只给清单和「看哪个字段」，没有在真集群上跑过。

与它平行的源码与文档阅读线。平台层的"源码"更多是 CRD 定义、Operator 的 reconcile 逻辑和官方设计文档：

| 篇 | 源码与文档 |
|---|---|
| [《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html) | Kubernetes `batch/v1` 的 `JobSpec.completionMode`：记录编号，不负责成组调度 |
| [《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html) | kubernetes `staging/src/k8s.io/client-go/tools/cache`（informer）<br/>`staging/src/k8s.io/kube-scheduler/framework`（调度插件接口）<br/>`staging/src/k8s.io/cri-api`（CRI）<br/>`pkg/registry/core/pod/storage/storage.go`（绑定时的检查）<br/>kubeflow/trainer `pkg/controller/trainjob_controller.go`（TrainJob 的 Reconcile） |
| [《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html) | kubernetes `pkg/scheduler/framework/types.go`（FailedScheduling 消息的格式）<br/>`pkg/kubelet/events/event.go`（kubelet 的事件原因）<br/>`pkg/printers/internalversion/printers.go`（`STATUS` 列怎样取值） |
| [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) | k8s-device-plugin `cmd/nvidia-device-plugin` · `api/config/v1` |
| [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) | k8s-device-plugin `internal/rm`（MIG 与 sharing 的资源上报）；HAMi `pkg/scheduler` · libvgpu 的拦截点 |
| [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) | kueue `apis/kueue/v1beta2` · `pkg/scheduler`<br/>kubernetes `pkg/scheduler/schedule_one_podgroup.go`<br/>volcano `pkg/scheduler/plugins/gang`、`framework/session_plugins.go`<br/>trainer `pkg/runtime` |
| [《RDMA 进容器》](/rdma-networking-in-containers.html) | network-operator NicClusterPolicy CRD<br/>k8s-rdma-shared-dev-plugin<br/>nccl-tests |
| [《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) | kubernetes KEP-4381（DRA structured parameters）、`pkg/scheduler/framework/plugins/dynamicresources`<br/>dra-driver-nvidia-gpu 的 compute-domain 控制器<br/>dranet `pkg/driver` |
| [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) | PyTorch `torch/distributed/checkpoint/filesystem.py`<br/>Lustre 的 `lfs setstripe` 文档 |
| [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html) | NVSentinel v1.38.0 `distros/kubernetes/nvsentinel/charts`（各模块的默认规则）<br/>`health-monitors/syslog-health-monitor/pkg/common`（Xid 目录与动作对应） |

Table: 与实践线平行的源码与文档阅读线


## 前置要求与说明

### 前置要求

- 知道 Pod、Deployment，用过 `kubectl`。其他原生对象见[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)；CRD 与扩展机制见[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)；常见场景的配置与排障见[《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html)。
- 跑过至少一个训练任务或推理服务：知道 `torchrun` 或 `torch.distributed` 的启动方式和 `WORLD_SIZE` / `RANK` 的含义，或者部署过 vLLM 这类引擎并调用过它的 OpenAI 兼容接口；
- 知道 GPU 显存是硬约束、多机训练靠 NCCL 通信、模型权重是几十到几百 GB 的文件——不需要理解这些东西的内部；
- 基本的 Linux 网络与存储概念：网卡、网络命名空间、块设备与文件系统、NFS；
- 一个可用的 K8s 集群：**至少三个节点、每节点至少一张 NVIDIA GPU**（云上按需实例即可，几十小时的用量能完成大部分实践）；MIG 和 RDMA 相关实践对硬件有额外要求，随文标注。

不要求：

- 写过 Kubernetes Operator 或调度器插件；
- 了解 Volcano、Kueue 中的任何一个；
- 用过 Slurm 或 Ray；
- 会写 CUDA 或读过引擎源码。

### 组件与版本基线

正文所有 CRD 字段、资源名、指标名与配置项均按以下版本核对：

- Kubernetes **v1.38.0**（DRA 的 `resource.k8s.io/v1` 自 1.34 GA）；device plugin 路径对更早版本同样适用，随文标注；
- NVIDIA 侧：GPU Operator **v26.7.3**、k8s-device-plugin **v0.20.2**、Container Toolkit **v1.20.3**、DCGM Exporter **4.10.0**、Network Operator **v26.10.1**、k8s-rdma-shared-dev-plugin **v1.5.4**、DRA 驱动 dra-driver-nvidia-gpu **v0.5.1**、DRANET **v1.6.0**、mig-parted / k8s-mig-manager **v0.15.2**；CUDA 12.x 为默认基线，CUDA 13.x 的驱动要求随文标注；
- 调度：Kueue **v0.21.2**（API 只有 `kueue.x-k8s.io/v1beta2`，Topology-Aware Scheduling 的 `Topology` CRD 也是）、Volcano **v1.16.1**、Kubeflow Trainer **v2.4.0**（`TrainJob` API）、JobSet **v0.13.0**（`TrainJob` 底下的多 Job 编排）、KubeRay **v1.8.0**、KAI Scheduler **v0.22.0**、Slinky slurm-operator **v1.3.0**、Multus CNI **v4.3.2**；
- 节点与网络基础：containerd **v2.4.4**、CNI 规范 **v1.3.1**、CNI plugins **v1.9.1**、flannel **v0.28.9**（Pod 网络的例子）；
- 切分：HAMi **v2.11.1**；
- 可靠性：NVSentinel **v1.38.0**、DCGM **4.7.0**；
- 引擎作为被服务对象：PyTorch **v2.16.0**、NCCL **2.32.3**、vLLM **v0.35.0**（它自带 PyTorch v2.14.0），正文只使用它们对外暴露的接口，不依赖内部实现。

这一层的组件版本变化比引擎更快，尤其是 DRA，仍在快速演进。正文的原则是：**先讲机制和取舍，再讲当前的 API 形态**，API 变化时机制部分仍然成立。版本敏感处随文标注。

### 关于云厂商托管服务与其他硬件

本系列以自建 K8s 集群为主线，因为托管服务（例如各云的 K8s GPU 节点池）把本系列要讨论的大部分机制封装掉了。正文会在相关位置说明托管服务替你做了哪一步、代价是什么。AMD GPU 有对应的 device plugin 和 Operator，机制与 NVIDIA 侧高度对应，会在[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)和[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)提及差异；国产加速器不在范围内。


## 最终目标

读完这套系列之后，面对一个 GPU 集群上的任何异常——任务 Pending、多机训练变慢、checkpoint 写不完、节点反复出错——读者应该能够沿着平台的层次追问下去：

| 看到的症状 | 去哪一篇 | 在那一篇里查什么 |
|---|---|---|
| Pod 为什么看不到 GPU？ | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) | 驱动、Container Toolkit、device plugin 这条链断在哪一节 |
| 两个服务共卡时为什么互相影响？ | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) | 隔离层次与故障域 |
| GPU 和网卡都分到了，带宽却只有一半？ | [《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) | 两个设备的 `pcieRoot` 是否相同 |
| 任务为什么 Pending？配额够却调度不上？ | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) | gang、队列、拓扑约束、碎片 |
| 多机训练为什么比单机慢这么多？ | [《RDMA 进容器》](/rdma-networking-in-containers.html) | RDMA 是否生效、NCCL 走了哪条路 |
| checkpoint 为什么写不完？ | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) | 存储带宽与 checkpoint 形态 |
| 任务反复失败，怀疑某台节点有问题？ | [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html) | Xid 分类、隔离与复验、反复出故障的节点 |

Table: 从症状到篇目的查法

最终目标是三种能力：

1. **设计能力**：面对一组训练和推理负载，能选出合适的调度器、切分策略、网络与存储方案，并说清每个选择的取舍；
2. **排障能力**：面对集群上的异常，能从引擎报错定位到哪个组件、哪项配置；
3. **运维能力**：能建立节点从验收到退役的流程，用自己的维修记录算出要备几台。

接下来读[《模型服务：从引擎副本到按量计费的 API》](/model-serving-platform.html)：在这个资源池上，把推理引擎包装成对外的 API。

[^q0]: **切分**：节点上用 device plugin / DRA 把 GPU 暴露为可调度资源，一张卡用 MIG / 时间片 / MPS / HAMi 分给几个小负载。**调度**：训练作业要 gang scheduling（一个作业的全部 Pod 同时放行，否则先起来的占着卡空等）、队列与配额（Volcano / Kueue）、拓扑感知（一组节点落在同一组交换机下）。**喂饱**：节点之间配好 RDMA 与 GPUDirect RDMA，checkpoint 的写带宽、数据集与权重的读路径按算出来的数选存储。**修好再放回**：按 Xid 等信号发现坏节点，隔离、迁走任务、修复，重新验收通过才放回，并按故障率和维修时间备够节点。平台的每个设计决定都是被引擎的某个需求推出来的，系列按这条线分篇。
[^q1]: Kubernetes 由一组只和 API server 通信的组件接力：`kubectl apply` 把对象写进 API server，控制器按模板建 Pod，调度器给 Pod 选节点并写入 `nodeName`，那台节点的 kubelet 让 containerd 建容器并回写状态。每个 Pod 有一个集群内唯一的 IP，由 containerd 建沙箱时调 CNI 插件分配；跨节点的包由 overlay 封装（如 flannel VXLAN）或直接路由送达，中间不做 NAT。Running 只说明容器在跑，Service 只把流量给 `Ready` 的 Pod，`Ready` 要求 readinessProbe 通过。Indexed Job 只给 Pod 编号，调度器逐个给 Pod 选节点，不为整组同时预留位置。详见[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)。
[^q2]: 依次经过六处：API server 的 CRD（`TrainJob` 能被存下）与准入 webhook（Kueue 把作业设为 suspend）；控制器（Kueue 配额够时放行，Trainer 写 JobSet，JobSet Controller 建 Job，Job Controller 建 Pod）；调度器（默认调度器按 `nvidia.com/gpu` 做减法，或 Volcano 成组放置，或 `DynamicResources` 按属性选卡）；kubelet（device plugin 或 DRA 给出注入指令，CSI 挂卷）；containerd（CNI 接网卡，CDI 放设备）；再加上把节点组件装到每台节点上的 DaemonSet。详见[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html#九回顾一个-trainjob-从提交到容器跑起来)。
[^q3]: 训练作业：headless Service + Indexed Job，编号进 `PET_NODE_RANK`、编号 0 的 DNS 名进 `PET_MASTER_ADDR`，再配 `backoffLimit: 0`（任何一个 Pod 失败，整个作业就失败）和 `/dev/shm`；推理服务：Deployment + startup / readiness / liveness 三种 probe + Service，滚动更新用 `maxSurge: 0`；多团队：ResourceQuota 限 `requests.nvidia.com/gpu`、PriorityClass 决定谁让路、ServiceAccount + Role 给最小权限。信息在四处：Pod 的 status（现在的状态与上一次退出的原因）、事件（单独的对象，默认留 1 小时）、容器日志（在节点上，`--previous` 读上一次）、组件日志。`STATUS` 指出 Pod 停在哪一站：看不到 Pod 是 API server 或控制器，`Pending` / `SchedulingGated` 是调度器，`ContainerCreating` 和各种拉镜像、建容器的错误是 kubelet，`CrashLoopBackOff` 和 `READY` 不满是容器自己，`Terminating` 很久、`Evicted` 是删除、驱逐或节点失联。详见[《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html)。
[^q4]: 训练任务列得出 13 条需求，原生满足 2 条；推理服务对资源层是 5 条，原生满足 1 条。满足不了的归成四组：GPU 属性（没有型号、没有拓扑、不能分）；成组（没有「一组 Pod」的概念，没有 gang、没有组级重启、没有「几个 Pod 一个副本」）；队列（没有配额借用、按 checkpoint 抢占）；网络与存储（每个 Pod 只有一张网卡，存储只有接口没有规划）。只有训练碰到的是队列，其余三组两类负载都会碰到。扩缩容、路由、租户和计费不问资源层，由《模型服务》系列讲。详见[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)第八章。
[^q5]: **驱动 580 能跑**：13.x 的驱动基线正是 580.65.06，同一大版本内旧驱动可以跑新 Toolkit 编出的程序（minor version compatibility），前提是程序带了目标 GPU 的 SASS；调用 13.1 新增而 580 驱动没有的入口时，那一处返回 `cudaErrorCallRequiresNewerDriver`（36），其余功能正常。**驱动 570 要看卡**：跨大版本不适用上面这条，要靠镜像里的 `cuda-compat-13-1`（forward compatibility）把新的用户态驱动库带进容器，只在数据中心 GPU 上成立。镜像里没有 compat 库，报 `cudaErrorInsufficientDriver`（35）；有 compat 库但显卡不支持，报 804。用 legacy 方式注入时，镜像声明了版本要求的，建容器时就被拒绝。详见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)第五章。
[^q6]: **MIG `3g.20gb` × 2** 只放得下两个服务，显存与算力是硬件隔离，OOM 和 Xid 级错误都限制在单个 GPU Instance 内。**HAMi** 三个都能放（每份约 13000 MB，7B 的 FP16 权重放不下，要量化或换 80 GB 卡），越界的分配只让越界者自己失败，但 Xid 级错误是整卡故障；空闲算力能被有请求的服务用上，总吞吐通常最高。**时间片**三个副本都能调度，但没有显存隔离，一个服务多分了显存，后启动的就起不来，已经启动的在下一次分配时 OOM——拖垮别人的是时间片。详见[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)第七章。
[^q7]: **Kueue**：两个 `ClusterQueue` 在同一个 cohort 且没有设 `borrowingLimit` / `lendingLimit` 时，任务借到 B 的 16 卡跑起来；B 提交任务后是否收回看 B 的 `reclaimWithinCohort`，默认 `Never`，不收回。**Volcano**：A 队列的 `capability` 不小于 32 才能借；默认的 actions 不回收；加 `gangreclaim` 会把任务整个收回，加 `reclaim` 会先拆掉它的一部分 Pod，两者都要让 B 的任务先能入队。**Slurm**：`GrpTRES=gres/gpu=16` 是硬上限，任务一直 Pending（`AssocGrpGRES`）；要抢占须配 `PreemptType=preempt/qos`。三个系统不配置时分别是借了不还、借了不还、不借。详见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)第十一章。
[^q8]: 三层里的错误分两类。**任务还在跑、只是慢**，三分之一只会来自这一类：device plugin 一层是 Pod 没请求 `rdma/…` 资源、只分到一部分网卡；NCCL 环境变量一层是 `NCCL_IB_HCA` 写错或漏写、`NCCL_NET_GDR_LEVEL` 太严；另外还有宿主机没加载 `nvidia_peermem`、也没有 DMA-BUF。**直接报错或 Pod 停在 Pending**：Pod 网络一层是第二张网卡不通、握手连不上；device plugin 一层是缺 `IPC_LOCK` 且 memlock 上限太小、节点的 RDMA netns 模式与插件类型不配；环境变量一层是 `NCCL_SOCKET_IFNAME` 写成宿主机的接口名。「三分之一」本身也有信息：回落到 socket 通常比这差得多，三分之一到一半更像 RDMA 通了但没有 GPUDirect RDMA，或 8 张网卡只用上两三张。详见[《RDMA 进容器》](/rdma-networking-in-containers.html)。
[^q9]: 驱动把每个设备的属性和容量发布成 `ResourceSlice`，用户在 `ResourceClaim` 里写条件，调度器选节点的同时把设备挑好。**显存够大的卡**用 CEL 表达式比较 `memory`；**半张卡**按 MIG 规格选（共享计数器记账），或写要多少 GB（可消耗容量，只记账不隔离）；**卡和最近的网卡**写两个请求加一条 `matchAttribute: resource.kubernetes.io/pcieRoot`；**跨节点走 NVLink 的一组卡**用 `ComputeDomain`，放进同一个机柜仍由拓扑调度负责。能不能用要分两半看：这些 API 在 Kubernetes v1.38 都已 GA；NVIDIA 驱动 v0.5.1 只有 `ComputeDomain` 正式支持，分配 GPU 仍以 device plugin 为主，且默认情况下抢占对 DRA 设备不起作用。详见[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)。
[^q10]: 同步写要在 60 秒内写完 1 TB，聚合写带宽约 16.7 GB/s，摊到每个节点约 2.1 GB/s、每个 rank 约 260 MB/s。**每个 rank 写自己的分片**不改变总量，改变的是谁来写：从一个进程、一个节点变成 64 个进程、8 个节点，瓶颈回到存储的聚合吞吐上。**先拷到主机内存再后台写**把训练停顿降到秒级的显存到主机内存拷贝，存储只需在下一次 checkpoint 之前写完：1 TB / 30 分钟约 0.56 GB/s，留余量取 2～3 GB/s；代价是每节点约 125 GB 的 pinned 主机内存，以及最新一份可能还没落盘的窗口。详见[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)。
[^q11]: 由监控按 Xid 等信号判定为硬件故障后先隔离，再迁走上面的任务，然后重置、重启或换件；放回凭的是重新验收通过，不是「没有新的报错」。128 台节点按公开故障率和「八成 1 小时修好、两成换件 5 天」的假设，要有 95% 的把握需要备 1 到 3 台。详见[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)。
