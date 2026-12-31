---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（09）：系列总结与通关自测"
subtitle: "Cluster and Resources: Series Recap and Final Self-Test"
tags: [Kubernetes, GPU, 调度, AI, AI-Infra]
catalog: true
date: 2026-09-24 20:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0 发布于本文日期之后。

这个系列回答了一个问题：**一个 GPU 集群如何被切分、调度和喂饱，节点坏了怎样修好再放回来**。[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)从一个 Pending 的 GPU Pod 出发，列出引擎对平台的需求。接着讲一张卡：[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)、[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)；再讲一组卡：[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)、[《RDMA 进容器》](/rdma-networking-in-containers.html)、[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)、[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)；最后讲整个集群：[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)。在它们之前，三篇前置文章铺垫 Kubernetes 本身：[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)讲原生对象，[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)讲各篇反复用到的扩展机制，[《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html)用这些概念配出训练作业、推理服务和多团队共用。

本文不讲新内容，做三件事：把各篇压成一张表并逐篇回顾，把贯穿各篇的几条线拎出来，然后给一套三段式的通关自测。各篇末尾的自测检验的是「这一篇读懂了没有」，这里检验的是「各篇能不能连起来用」：面对一个 Pending、一次变慢、一台反复出错的节点，能不能沿着层次追问下去。

> **读完这个系列，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是"读过"还是"掌握"了？[^q2]**

各篇讲的组件都落在总纲的系列底图上：左列是一个训练作业从提交到写 checkpoint 的六步，右列是一个推理请求和一次扩容的六步。

![训练作业与推理请求两条路径：各经过哪些组件、由谁触发，落在哪块硬件上](/img/in-post/gpu-cluster-and-resources-two-paths.svg)

**说明**：

- **训练作业只走左列**：排队与 gang（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）、设备进容器（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）、RDMA 网卡（[《RDMA 进容器》](/rdma-networking-in-containers.html)）、checkpoint 写入（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）。
- **推理一侧只有三步和资源有关**：一张卡切给几个小服务（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）、新副本的设备进容器（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）、加载权重（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）。其余几步是网关、选副本和扩缩容，属于下一个系列《模型服务》。
- **图上没有画节点坏了的情况**：发现、隔离、修复、放回见[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)。

每一步对应哪一篇的完整对照，见[总纲的步骤表](/gpu-cluster-and-resources.html#系列的整体主线)。

## 一、总览：系列回答的问题与主线

系列的一句话主张是：**集群的每一个设计决定都是被引擎的某个需求推出来的，而每个决定都有代价**。每篇同一个骨架——引擎的需求 → K8s 的空缺 → 平台的机制 → 代价与边界；Kubernetes 的假设被 AI 负载逐条违背，每违背一条就多出一组扩展。下表前三条来自《引擎的需求清单与资源层的整体架构》（那一篇的第四条讲扩缩容，由《模型服务》系列处理），最后一条来自《集群可靠性》：

| Kubernetes 的假设 | AI 负载的现实 | 于是有了 |
|---|---|---|
| Pod 之间独立，逐个调度 | 训练是 W 个 Pod 强耦合，缺一不可 | Kueue / Volcano 的 gang、队列与配额、拓扑感知 |
| 资源是 CPU / 内存，可细分 | GPU 是整数个、有型号、有拓扑、不能超卖 | device plugin、DRA；MIG、时间片、MPS、HAMi |
| 一张 overlay 网卡 | NCCL 需要直接打开 RDMA 设备 | Multus、RDMA device plugin、GPUDirect RDMA |
| 节点心跳正常，节点就可用 | 一张卡出错，节点仍是 `Ready`；整个训练任务却要重来 | 按 Xid 等信号自动隔离、迁走、修复、复验 |

Table: 本系列处理的四个假设、AI 负载怎样违背，以及因此多出的扩展

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 公式 |
|---|---|---|---|
| [《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html) | 一份 YAML 怎样变成节点上的进程？Pod 之间怎样互通？Running 为什么还不接流量？两个编号是否保证一起启动？改了 ConfigMap 为什么还是旧值？ | 组件只通过 API server 里的对象接力；每个 Pod 一个 IP，由 CNI 分配；Service 选就绪后端；Indexed Job 只编号，调度器逐个放 Pod；环境变量建容器时取一次，卷原地更新 | Pod 状态三层：phase、conditions、容器状态<br/>配额、落位与就绪是三关<br/>Kubernetes 只认 eth0 的地址<br/>Secret 只是 base64，能建 Pod 就能读 |
| [《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html) | 一个 4 节点训练作业从 `kubectl apply` 到容器跑起来，经过哪几处扩展点、各由谁接管？ | 五个组件接力：API server（CRD、准入）→ 控制器 → 调度器（Binding 写 `nodeName`）→ kubelet → containerd，加上每台节点的 DaemonSet<br/>Operator 在 Controller 中自动化领域运维；Controller 靠 informer 缓存和只存键的工作队列做水平触发的 Reconcile<br/>改变调度有三条路：加插件、换调度器、调度前排队（`suspend`、调度门） | 准入先改后验，写 etcd 之前<br/>绑定前检查：没在删除、`nodeName` 为空、调度门为空<br/>扩展资源只是名字 + 整数，不能超卖<br/>kubelet 建 Pod：CSI 挂卷 → DRA 准备（如有 Claim）→ RunPodSandbox（CNI）→ PullImage → CreateContainer（CDI）→ StartContainer |
| [《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html) | 用原生 Kubernetes 跑多机训练、上线推理服务、让几个团队共用 GPU，各配哪些对象？Pod 不正常时信息存在哪几处？怎样从 `STATUS` 判断它停在哪一站？ | 训练是 headless Service + Indexed Job，推理是 Deployment + 三种 probe + Service，多团队靠配额、优先级和 RBAC<br/>`STATUS` 指出 Pod 停在哪个组件，去那一站的事件里找原因；看不到 Pod 就看上一层对象的 `FailedCreate` | 事件默认留 1 小时<br/>FailedScheduling 里的数字是节点数<br/>退出码 137 = SIGKILL，`OOMKilled` 不是显存<br/>节点失联后 Pod 默认再留 300 秒<br/>GPU 服务滚动更新用 `maxSurge: 0` |
| [《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html) | 32 卡训练任务与 TP=2 推理服务各列一张需求表，哪几条原生 Kubernetes 满足不了？ | 空缺分缺插件、缺概念、缺信号三种<br/>两类负载都碰到的空缺有三组：GPU 没有属性、没有「一组 Pod」、网络与存储只有接口<br/>平台分资源层与交付层，分界线是"Pod 能跑了" | 训练 13 条原生满足 2 条、推理 5 条满足 1 条<br/>80 GB 卡显式设 0.92：7B 权重 14 GB → KV 约 60 GB，30B 权重 60 GB → KV 约 14 GB<br/>扩容一个副本 5–10 分钟 |
| [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) | 驱动 580 + CUDA 13.1 镜像 + 调用 13.1 新 API 能跑吗？驱动 570 呢？ | 四层栈、三条规则：向后兼容无条件<br/>minor version 同大版本内旧驱动跑新 Toolkit（新驱动 API 与 PTX JIT 除外）<br/>forward 跨大版本只有数据中心 GPU + cuda-compat 包 | 基线 12.x ≥ 525.60.13、13.x ≥ 580.65.06<br/>错误码 35 / 36 / 222 / 804<br/>device plugin 只计数、无属性、不跨 Pod 共享<br/>10 GB 镜像冷拉 1–2 分钟 |
| [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) | 同一张 A100 40 GB 跑三个小模型：MIG `3g.20gb × 2`、HAMi 切三份、时间片三副本——隔离、吞吐、故障域各怎样？ | 四层共享（不隔离、时间片、MPS、MIG）加 HAMi，K8s 侧都是让一张卡上报成 N 个逻辑设备<br/>时间片无隔离、HAMi 软件隔离但故障域整卡、MIG 连 Xid 都隔离但几何刚性<br/>训练不切 | A100 7 个计算 slice、8 个显存 slice，`3g.20gb × 2` 只能放两个服务<br/>`3g.20gb` = 3/7 算力 + 4/8 带宽<br/>HAMi `deviceSplitCount` 默认 10<br/>时间片下 OOM 会蔓延 |
| [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) | A、B 各 16 卡配额，A 提交 32 卡任务，B 空闲——Volcano、Kueue、Slurm 里各会怎样？ | Volcano 换调度器，按节点上放不放得下做 gang；Kueue 不换调度器，在建 Pod 之前按配额放行<br/>默认值下 Volcano 与 Kueue 借了不还、Slurm 不借<br/>Volcano 要整组收回用 `gangreclaim`，`reclaim` 会拆散一组 | `guarantee ≤ deserved ≤ capability`<br/>`nominalQuota` / `borrowingLimit` / `lendingLimit` + 三个抢占开关<br/>抢占代价 $$N_{gpu} \times (T_{since\_ckpt} + T_{restart})$$<br/>4 个 Pod 起了 3 个就占着 24 张卡等同伴，两个这样的任务就是死锁 |
| [《RDMA 进容器》](/rdma-networking-in-containers.html) | 容器里 `nccl-tests` 只有裸机三分之一——Pod 网络、device plugin、NCCL 环境变量三层各可能错在哪？ | NCCL 找不到 RDMA 设备就静默回落 Socket，没有 GDR 也不报错；锁内存权限或接口名不对才直接报错<br/>Multus 给第二张网卡、RDMA device plugin 给 `/dev/infiniband`、`IPC_LOCK` 用来注册内存、peermem / DMA-BUF 给 GDR | `NCCL_NET_GDR_LEVEL` 默认 `PXB`<br/>日志 `NET/IB : No device found.` → `Using network Socket`<br/>连接行没有 `/GDRDMA` 就是 GDR 没开 |
| [《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) | device plugin 只报一个整数，要显存够大的卡、半张卡、卡和最近的网卡、跨节点 NVLink 的一组卡，怎样告诉调度器？现在能用吗？ | 驱动用 `ResourceSlice` 写有什么，用户用 `ResourceClaim` 写要什么，调度器选节点的同时挑好设备<br/>重叠的切法用共享计数器，按量分用可消耗容量，成对用 `matchAttribute`<br/>Kubernetes 一侧已 GA，NVIDIA 驱动只有 `ComputeDomain` 正式支持 | 配对的属性是 `resource.kubernetes.io/pcieRoot`<br/>可消耗容量只记账，不隔离<br/>v1.38 默认不为 DRA 设备抢占<br/>同一批卡只归 device plugin 或 DRA 之一 |
| [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) | 64 卡任务状态约 1 TB、30 分钟写一次、停顿不超过 1 分钟——要多少聚合写带宽？分片与异步各改变哪个数字、代价是什么？ | 带宽来自文件铺到多少台服务器上，最忙的那台决定要写多久<br/>同步写按峰值要聚合带宽；分片让每个 rank 写自己那份，异步把停顿变成 D2H 拷贝、把带宽需求从 16.7 降到 0.56 GB/s（留余量取 2–3 GB/s）<br/>数据集、checkpoint、权重三类负载画像不同，CSI 只是接口 | 14 字节/参数 → 70B ≈ 1 TB<br/>30 分钟一次、1 分钟写完 → 16.7 GB/s 聚合、2.1 GB/s 每节点、260 MB/s 每 rank<br/>异步 → 0.56 GB/s，代价每节点约 125 GB pinned 内存<br/>一天写 48 TB，要定保留策略 |
| [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html) | 坏掉的机器怎样离开资源池，修好以后凭什么回来？128 台节点要多备几台？ | 修好的节点回到「待验收」，重新验收通过才放回<br/>先按 Xid 分清硬件故障和程序错误<br/>隔离要抢在任务重启之前，并用熔断限制速度<br/>省机器靠缩短换件时间 | Xid 13、31、43 多为程序错误；48、64、79、95、119 要隔离<br/>验收分单卡、单机、多机三级<br/>故障率每千节点·天 2.34 到 6.50 次<br/>128 台约备 1 到 3 台（换件 5 天是假设） |

Table: 各篇的核心问题、结论与必记公式

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：各篇之间的前置依赖：箭头尾端的结论被箭头头端当作前提
flowchart TB
    B["<b>00-1 Kubernetes 最小集</b>"] --> P0["<b>00-2 Kubernetes 扩展机制全景</b><br/>• CRD 与控制器<br/>• 准入与调度器扩展<br/>• device plugin、CRI"]
    P0 --> T["<b>00-3 Kubernetes 实战</b>"]
    P0 --> P1["<b>01 引擎的需求清单与整体架构</b><br/>• K8s 的四个假设被 AI 负载逐条违背"]
    P1 --> P2["<b>02 容器里的 GPU</b><br/>• 驱动、CUDA<br/>• device plugin"]
    P2 --> P3["<b>03 GPU 共享与切分</b><br/>• MIG、时间片、HAMi"]
    P2 --> P4["<b>04 AI 任务调度</b><br/>• gang、队列、拓扑感知"]
    P2 --> P5["<b>05 RDMA 进容器</b><br/>• 第二张网卡<br/>• GPUDirect RDMA"]
    P2 --> PD["<b>06 DRA</b><br/>• 选卡、切卡、配网卡<br/>• 整柜 NVLink"]
    P3 -->|"MIG 的切法"| PD
    P5 -->|"网卡的另一种进法"| PD
    P2 --> P6["<b>07 存储与 checkpoint I/O</b><br/>• 条带化、写入带宽<br/>• 容量、权重分发"]
    P6 -. "写入时间决定 grace period" .-> P4
    P7["<b>08 集群可靠性</b><br/>• 验收、隔离、修复、放回"]
    P2 -->|"卡坏了只减一个数"| P7
    P4 -->|"隔离后要换节点"| P7
    P5 -->|"验收要测多机通信"| P7
    P6 -->|"从 checkpoint 恢复"| P7
```

**说明**：

- **箭头是前置依赖，不是阅读顺序。**箭头尾端那篇的结论，被箭头头端那篇当作前提。
- **03 到 07 都以《容器里的 GPU》为前提。**切分、调度、RDMA 互不为前提；《DRA》要用到切分篇的 MIG 和 RDMA 篇的第二张网卡；调度对存储有一条数值依赖：被抢占前的 grace period 要覆盖一次 checkpoint 写入，这个时间在《存储与 checkpoint I/O》里算。
- **《集群可靠性》用到前面四篇。**隔离靠调度换节点，恢复靠 checkpoint，验收要测 GPU 和多机通信，所以排在最后。

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿各篇的几条线：引擎需求驱动机制、"不透明整数"与 device plugin 技巧、checkpoint、启动时间、隔离 vs 利用率，以及四档寿命 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 5 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### （00-1）读本系列需要的 Kubernetes 最小集

**核心问题**：Kubernetes 怎样把一份 YAML 变成节点上运行的进程？两台节点上的 Pod 怎样直接用对方的 IP 通信？Pod 在跑，为什么不接流量？两个有编号的 Pod 为什么不一定同时启动？换一个 Pod，原来的数据还在吗？

**结论**：组件只和 API server 通信，控制器反复比较 spec 与实际、补齐差额；Pod 的状态分 phase、conditions、容器状态三层，Running 不等于 Ready，Service 只选 Ready 的后端。每个 Pod 一个 IP：containerd 建沙箱时调 CNI 插件建 veth、从本节点网段分地址，跨节点靠 overlay 封装或直接路由，中间不做 NAT。Deployment → ReplicaSet → Pod，Indexed Job 只给 Pod 编号，调度器按 requests 和单台节点的剩余量逐个装箱，不为整组预留。`emptyDir` 跟 Pod、`hostPath` 跟节点、PVC 跟后端。

**必记**：

- 配额（创建时）、落位（调度时）、就绪（probe）是三关，各查各的状态。
- 三种 probe：startup 失败重启、readiness 失败只摘流量、liveness 失败重启。
- 终止：preStop → SIGTERM → 等 `terminationGracePeriodSeconds`（默认 30 秒）→ SIGKILL。
- `status.podIPs` 只有 eth0 的地址，Service、NetworkPolicy、DNS 都围着它转；第二张网卡靠 Multus，Kubernetes 不管。

**常见误解**："Running 了就能接流量"——要看 `Ready`。另一个："Indexed Job 的 Pod 会一起启动"——编号不是组调度。

原文：[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)。

### （00-2）Kubernetes 扩展机制全景：顺着一个 Pod 从提交到运行逐站拆解

**核心问题**：一个 4 节点、每节点 8 卡的训练作业，从 `kubectl apply` 到容器里的进程开始训练，中间要经过哪几处扩展点？每一处由本系列的哪个组件接管？

**结论**：一个 Pod 依次经过五个组件，它们只通过 API server 里的对象接力：API server 存对象，控制器建 Pod，调度器提交 Binding、由 API server 写入 `nodeName`，kubelet 经 CRI 建容器，再回写状态。每一站都有扩展点：API server 上，CRD 让 `TrainJob` 能被存下，Kueue 的 mutating webhook 在写入前把它设成 suspend；控制器（Kueue、Trainer）从 informer 缓存读 spec、比对实际、补齐差距，Trainer 创建 JobSet，再由 JobSet Controller 创建 Job、Job Controller 创建 Pod；调度器的每一步都是插件接口，也可以换调度器，或在调度前排队；kubelet 只认节点状态里写着的资源，GPU 靠 device plugin 上报和分配，或靠 DRA 把属性交给调度器；kubelet 建 Pod 时依次调 CSI、CRI，containerd 在建沙箱时调 CNI、在建容器时经 CDI 放设备；节点代理靠 DaemonSet、节点标签和污点装到每台节点上。

**必记**：

- 准入先改后验，都在写 etcd 之前；能用 CEL 准入策略写的规则不写 webhook。
- 绑定时 API server 检查：Pod 没在删除、`nodeName` 为空、`schedulingGates` 为空。
- 控制器的队列只存键，Reconcile 读全貌不读事件（水平触发），写操作都发给 API server。
- 扩展资源是名字 + 整数，不能超卖；CPU 可以 `500m`，GPU 没有半张卡。
- 两个调度器争同一批节点、两条独立路径分配同一批设备、几个控制器管同一个对象，账都会算错。

**常见误解**："控制器监听到事件就按事件内容去改"——Reconcile 不看事件内容，只比较当前的期望与实际，漏掉事件也会在下一轮补上。另一个："Pod 的网卡是 kubelet 配的"——CNI 由 containerd 在建沙箱时调用，kubelet 只调 CRI。

### （00-3）Kubernetes 实战：五个平台场景，从原生写法到扩展组件

**核心问题**：用原生 Kubernetes 跑一个多机训练作业、上线一个推理服务、让几个团队共用一批 GPU，各要配哪些对象、哪些字段？配完以后怎样确认它生效了？出了问题，信息存在哪几处，怎样从 `kubectl get pods` 的 `STATUS` 判断 Pod 停在哪一站？

**结论**：训练作业是 headless Service + Indexed Job：编号经注解进 `PET_NODE_RANK`，编号 0 的 DNS 名 `<job>-0.<service>` 进 `PET_MASTER_ADDR`；再配 `backoffLimit: 0`（任何一个 Pod 失败，整个作业就失败；换成 `TrainJob` 后由 JobSet 整组重来）、内存型 `emptyDir` 的 `/dev/shm`、更短的节点失联容忍时间。推理服务是 Deployment + startup / readiness / liveness 三种 probe + Service，滚动更新用 `maxSurge: 0`。GPU 节点打 `NoSchedule` 污点，共享 checkpoint 用 `ReadWriteMany` 的 PVC，多团队靠 ResourceQuota、PriorityClass 和 ServiceAccount + Role。验证看 Pod 的分布与 DNS、`rollout status` 与 EndpointSlice、`describe quota` 与 `kubectl auth can-i --as`。排障信息在四处：Pod 的 status（现在与上一次）、事件（单独的对象，默认留 1 小时）、节点上的容器日志、组件日志；`STATUS` 指出 Pod 停在哪一站：看不到 Pod 看上一层对象的 `FailedCreate`，`Pending` 读 FailedScheduling，`ContainerCreating` 按 kubelet 的步骤各有报错，`CrashLoopBackOff` 看 `lastState.terminated` 和 `logs --previous`。

**必记**：

- FailedScheduling：`0/N nodes are available:` 后面每条原因前的数字是节点数，`preemption:` 一段是抢占的结果。
- 退出码大于 128 减去 128 是信号：137 = SIGKILL，143 = SIGTERM。
- 容器默认的 `/dev/shm` 只有 64 MiB；默认 `maxSurge: 25%` 在没有空余 GPU 时让滚动更新卡住。
- 强制删除不保证节点上的进程已停；节点失联后，Pod 默认还要等 300 秒才被驱逐。

**常见误解**："`OOMKilled` 说明显存不够"——它只表示容器的主机内存超过 limit；显存不够是 CUDA 在进程里抛异常，以普通错误退出。另一个："ResourceQuota 会让作业排队"——它只在创建时拒绝，Job 上记一条 `FailedCreate`，排队和借用要靠 Kueue。

### （01）引擎的需求清单与资源层的整体架构

**核心问题**：一个 4 节点 32 卡的训练任务和一个 TP=2、副本数动态变化的推理服务，各自对平台提出的需求列成一张表，哪几条是原生 Kubernetes 满足不了的？

**结论**：训练任务是 $$W$$ 个强耦合的进程，rendezvous 等不齐就超时重建、任一进程失败整组重启，所以要整数个 GPU、全员到齐、节点间 RDMA 且拓扑相近、周期性突发写 checkpoint。推理副本的显存是硬约束——预留后权重占一块、剩下全给 KV cache，不能超卖；扩容以分钟计、主项是权重加载；负载信号只在引擎内部（`vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc`、TTFT / ITL）。原生 Kubernetes 的空缺分三种：缺插件（GPU、RDMA 设备）、缺概念（一组 Pod、设备属性、队列配额、多 Pod 副本）、缺信号（引擎指标不进原生控制器）。满足不了的归成四组：GPU 属性、成组、队列、网络与存储；只有训练碰到的是队列，其余三组两类负载都会碰到。平台分两层：资源层把裸节点变成能跑的 Pod，交付层把 Pod 变成有 SLA 与账单的服务；训练只走资源层，推理两层都走。

**必记**：

- 训练 13 条需求原生满足 2 条（整节点独占时 8 张卡 NVLink 全连接、任务结束整体释放）；推理对资源层 5 条，满足 1 条（整卡时显存独占）。
- 80 GB 卡显式设 `--gpu-memory-utilization=0.92` 时能用 73.6 GB：7B bf16 权重 14 GB → KV 约 60 GB；30B 权重 60 GB → KV 约 14 GB。vLLM v0.35.0 不设这个参数时默认用满整卡。
- 扩容一个 70B 副本 5–10 分钟：调度 + 拉镜像（10 GB 级）+ 加载权重（140 GB）+ 初始化 + 预热。
- 三对矛盾：独占 vs 共享、拓扑 vs 弹性、批处理 vs 长驻；三个共同点：多 Pod 一个单位、GPU 要有属性、成本落到 GPU 时间。
- 每叠一层的代价：版本契约的层数、对象模型翻倍（一个 `TrainJob` 背后是 JobSet、Job、Pod）、信号延迟叠加。

**常见误解**："`Insufficient nvidia.com/gpu` 说明卡不够"——对调度器来说 `allocatable` 里没有这个键与等于 0 是同一回事，三张卡在那里但没人上报。另一个："HPA 看 GPU 利用率就行"——`DCGM_FI_DEV_GPU_UTIL_RATIO` 一个 decode 请求就能推到接近 1，与还能接多少请求无关。

### （02）容器里的 GPU：驱动、CUDA、device plugin 与镜像

**核心问题**：宿主机驱动 580（原生 CUDA 13.0）、镜像里 CUDA 13.1 编译的 PyTorch、代码调用了 13.1 新增的 API——能跑吗？宿主机驱动是 570 呢？

**结论**：四层软件要互相接受：内核驱动与用户态驱动库在宿主机同版本、由 Container Toolkit 挂进容器，CUDA Runtime 与上层库随镜像或 wheel——`nvidia-smi` 显示的是驱动支持的上限，`torch.version.cuda` 是 Toolkit 版本，两者不同是常态。三条规则：向后兼容无条件；minor version 同大版本内旧驱动跑新 Toolkit，新增驱动 API 返回 36、PTX JIT 报 222；forward 跨大版本需 cuda-compat 包，仅数据中心 GPU，否则返回 35（没有可用的 compat 库）或 804（显卡不支持）；只有 legacy 注入方式会在建容器时就拦下。580 + 13.1 能跑，只有那一处新 API 报 36；570 + 13.x 只有数据中心卡装 compat 包才行。device plugin 用 `ListAndWatch` / `Allocate` 把 GPU 变成一个整数——只计数、无属性、不跨 Pod 共享；GPU Operator 用 `ClusterPolicy` 装成一套；按每张卡的属性选要换成 DRA。镜像是第五个参与者：PyTorch / vLLM 镜像 3–12 GB，绝大部分是 CUDA 库。

**必记**：

- minor version 基线：11.x ≥ 450.80.02、12.x ≥ 525.60.13、13.x ≥ 580.65.06；错误码 35 `InsufficientDriver`、36 `CallRequiresNewerDriver`、222 PTX 工具链不支持、804 显卡不支持 forward compat。
- Toolkit v1.20.3 默认 `auto` → jit-cdi；`deviceListStrategy` 四种：`envvar` / `volume-mounts` / `cdi-annotations` / `cdi-cri`。
- 节点标签三个来源：NFD `pci-10de.present` → Operator `gpu.present` / `gpu.deploy.*` → GFD `gpu.product` / `gpu.memory` / `cuda.driver.major`；标签是字符串，只能 `In` 枚举不能比大小。
- 10 GB 镜像冷拉 1–2 分钟，registry 带宽被几十个同时扩容的 Pod 分摊时十分钟也不罕见；对策是统一基底、多阶段构建（devel 编译、base 运行）、预热、P2P 分发。

**常见误解**："镜像里带上 `libcuda.so` 就不用管节点驱动了"——用户态驱动库必须与内核驱动同版本，`nvidia/cuda` 的 base / runtime / devel 都不含它。另一个："驱动升级是节点级小事"——它要卸载内核模块，节点上所有 GPU 进程先停，对 30 天的训练任务是一次 checkpoint 恢复。

### （03）GPU 共享与切分：MIG、时间片、MPS 与 HAMi

**核心问题**：同一张 A100 40 GB 上跑三个小模型的推理服务，用 MIG `3g.20gb` + `3g.20gb`、用 HAMi 按显存切三份、用时间片开三个副本——隔离性、总吞吐、故障影响范围各怎样？哪种方案下一个服务的 OOM 会拖垮另外两个？

**结论**："安全"有三个含义——显存、算力、故障隔离——四层机制（不隔离、时间片、MPS、MIG）加上 HAMi 做到的程度完全不同：不隔离与时间片是驱动层轮转，无任何隔离；MPS 让几个进程的 kernel 直接提交、同时跑，有软显存上限与 SM 比例，但只能 1/N 均分、致命错误波及同卡全部客户端、server 是单点、仍标实验性；HAMi 在时间片之上用 `libvgpu.so` 拦截 CUDA 驱动 API，按 MB 的 `gpumem` 设显存上限、按 `gpucores` 节流（默认只在同卡有其他活跃任务时节流），OOM 被限制在越界容器内，但不切带宽与 L2、故障域仍是整卡；MIG 是硬件分区，Xid 都隔离在单个 GI 内，代价是几何枚举、改配置要清空 GPU、实例之间的 NCCL 支持仍是实验性的。K8s 侧全是同一个技巧：让一张卡上报成 N 个逻辑设备（时间片与 MPS 由 device plugin 复制 N 份，MIG 每个 GI 上报一个）。切分对引擎的影响由瓶颈决定：decode memory-bound 看显存 slice 比例，prefill compute-bound 看计算 slice 比例；HAMi / MPS 不切带宽，总吞吐通常更高但延迟随邻居波动。时间片下一个服务的 OOM 会拖垮另外两个：启动时多占了显存，后启动的起不来；运行时再分配，已经启动的也会失败；题设 `3g.20gb × 2` 用尽 8 个显存 slice，只能放两个服务。决策树：训练不切；有 SLA 的推理用 MIG、要弹性用 HAMi；开发环境用时间片；一个节点池一种策略。

**必记**：

- A100 7 个计算 slice、8 个显存 slice；`3g.20gb × 2` 用 6 个计算 + 8 个显存 slice，浪费 1 个计算 slice；`3g.20gb` = 3/7 算力 + 4/8 带宽；`1g.5gb` 拿到 1/7 SM、1/8 显存与带宽。
- 7B FP16 权重 14 GB 在 A100 40 GB 上至少 `3g.20gb`；INT4 约 4 GB 可勉强进 `1g.5gb` 但 KV 几乎没空间。
- `migStrategy: single` 全部上报 `nvidia.com/gpu` 且要求全节点几何一致；`mixed` 每种 profile 一个资源名 `nvidia.com/mig-<profile>`。
- 时间片与 MPS 互斥、节点级生效、`replicas ≥ 2`、`.shared` 后缀；HAMi 与官方 device plugin 互斥，`deviceSplitCount` 默认 10，三个服务各约 13000 MB；配置键都在 `devices.nvidia` 下，分到整卡的容器默认不装拦截库。
- vLLM 的 `--gpu-memory-utilization` 在 MIG 与 HAMi 下自动相对配额，在时间片与 MPS 下要手动压到约 1/N（不设就按整卡划）。

**常见误解**："1/7 的 MIG 实例就是 1/7 的吞吐"——decode 受显存带宽限制，每个 `1g.5gb` 实例只有 1/8 的带宽，还要各读一遍权重。同一个模型切成 7 份各跑 1 个请求，总吞吐只有整卡合批跑 7 个请求的 1/8 左右。切分的收益是让几个各自吃不满整卡的不同服务共用一张卡。另一个："HAMi 有显存隔离所以两个服务互不影响"——它防"邻居多分了显存"，不防"邻居把 GPU 弄挂了"。

### （04）AI 任务调度：gang scheduling、队列与拓扑感知

**核心问题**：两个团队各有 16 卡配额，A 提交了一个 32 卡任务，B 的卡空着。Volcano、Kueue、Slurm 里这个任务分别会怎样？借用、抢占、等待各自的配置是什么？

**结论**：kube-scheduler 逐 Pod 决定，4 个 Pod 的 32 卡任务起了 3 个就卡住——已起的 3 个 Pod 占着 24 张卡等同伴，两个这样的任务各占一部分就是死锁，靠应用重试只是把死锁变成活锁；"要么全起要么都不起"只能在调度 / 准入层做。Volcano 换掉调度器：Job → PodGroup（`minMember`）→ Queue，`allocate` 逐个模拟 task、`JobReady` 才 Commit；`guarantee ≤ deserved ≤ capability` 表达保底 / 可借可收 / 上限，收回超出 `deserved` 的部分有两个 action：`reclaim` 按 Pod 收，gang 插件在第一层的否决拦不住第二层的 `capacity`，一组会被拆开；`gangreclaim` 按整个 Job 收。来要卡的任务还得先能入队，默认的 `overcommit-factor: 1.2` 会把它拦在 `Pending`。Kueue 不换调度器：webhook 置 `suspend=true`，Workload → LocalQueue → ClusterQueue，cohort 内按 `borrowingLimit` / `lendingLimit` 借用，`reclaimWithinCohort` 把整个 Workload 驱逐回队列。差别在介入时机：Volcano 在 Pod 之后做节点级 gang，Kueue 在 Pod 之前做配额级 gang，后者的盲区是节点级放置，TAS 补这一块。拓扑 `hard` 约束换可预期的带宽，代价是等更久。Slurm 默认 `GrpTRES` 硬配额根本不借。

**必记**：

- 不配置时的行为：Volcano 借了不还（`reclaimable` 默认 true 但默认 actions 里没有回收）、Kueue 借了不还（默认 `reclaimWithinCohort: Never`）、Slurm 不借（`AssocGrpGRES`）。
- Kueue 三个抢占开关：`withinClusterQueue`、`reclaimWithinCohort`、`borrowWithinCohort`；不借是 `borrowingLimit: 0` 或不设 cohort，Workload 停在 `ExceedsMaxQuota`。
- 抢占代价 $$N_{gpu} \times (T_{since\_ckpt} + T_{restart})$$：30 分钟间隔平均丢 15 分钟，256 卡任务被抢一次平均损失 64 卡时；grace period 至少覆盖一次 checkpoint 写入。
- 三层优先级：Pod 级 `PriorityClass`、Workload 级 `WorkloadPriorityClass`、队列级；训练 Pod 一律同一个 `PriorityClass`，差异只在 Workload 层表达。
- Kubeflow Trainer：`TrainJob` → JobSet，注入 `PET_*`，`MASTER_ADDR = <job>-node-0-0.<job>`；K8s v1.38 的 WAS（`scheduling.k8s.io/v1beta1` PodGroup，`GenericWorkload` 特性门 Beta 但默认关闭）是原生的 gang，能管同时性和一条拓扑约束，没有队列与配额。
- KAI Scheduler 默认就回收：B 一提交，A 的 32 卡任务整个被驱逐。
- 查 Kueue 的作业要写全名 `workloads.kueue.x-k8s.io`，v1.38 自己也有一种 `workloads`。

**常见误解**："配额就是硬上限"——配额系统能表达保底、可借、可收回，把它当硬上限用是最常见的浪费来源；32 卡任务是常态时"两个 16 卡队列"本身就是错的设计。另一个："Kueue 准入了就一定能跑"——准入是配额加法，节点实况可能放不下（碎片、taint、非 Kueue 的 Pod），要 TAS 或 `waitForPodsReady`。

### （05）RDMA 进容器：第二张网卡、设备注入与 NCCL 验证

**核心问题**：一个 8 节点 64 卡的训练任务，`nccl-tests` 在容器里测出的 all_reduce 带宽只有裸机的三分之一。从 Pod 的网络配置、device plugin 的资源分配、NCCL 的环境变量三个层面，各自可能出了什么问题？

**结论**：带宽只剩三分之一到一半，更像是 IB 通了但没有 GDRDMA，或 8 张网卡只用上两三张；完全回落 Socket 通常比这差得多。引擎自己检测能力、自己降级：没有 RDMA 设备、没有 GDR、少几张网卡都不报错，回落时日志里只有 `NET/IB : No device found.` → `Using network Socket`；锁内存失败、接口名写错则直接报错退出。默认 CNI 只给 Pod 一张 veth 走 overlay，RDMA 要作为第二张网卡进 Pod：Multus 当元插件、`NetworkAttachmentDefinition` 装 CNI 配置、Pod 注解引用，host-device / macvlan / ipoib 三种接入。`/dev/infiniband` 要经 device plugin 进容器：rdma-shared-dev-plugin 上报 `rdma/<name>`（要求 netns shared，无隔离、无 GPU 亲和）或 SR-IOV 一 VF 一 Pod；容器要 `IPC_LOCK` 或足够大的 memlock；GDR 需要 nvidia-peermem 或 DMA-BUF。NCCL 侧 `NCCL_IB_HCA`、`NCCL_NET_GDR_LEVEL` 配错会变慢，`NCCL_SOCKET_IFNAME` 写错会报错，RoCE 的 `GID_INDEX` 选错多半连不上。

**必记**：

- `NCCL_NET_GDR_LEVEL` 默认 `PXB`，GPU 到网卡是 `PHB` 或 `SYS` 时 GDR 被关掉；日志里只看得到连接行没有 `/GDRDMA`，原因要对照 `nvidia-smi topo -m`（NCCL 2.32.3）。修法是 GPU 与 RDMA 分配带拓扑亲和，不是放宽 `GDR_LEVEL`。
- 容器里的验证顺序：`ls /dev/infiniband`、`ibv_devinfo`、`CapEff` 里有没有 `IPC_LOCK`、`ib_write_bw --use_cuda` 两 Pod 间测裸带宽，再到 nccl-tests。
- 三层归因（接口名、`IPC_LOCK` 出错会报错退出，netns 模式不配时 Pod 停在 Pending，不会只是变慢）：Pod 网络（Multus 注解、NAD 的 `resourceName`、`NCCL_SOCKET_IFNAME`）、device plugin（没请求 `rdma/<name>`、selectors、netns 模式、`IPC_LOCK`、peermem / DMA-BUF）、NCCL 环境变量（`NCCL_IB_HCA`、RoCE 的 `GID_INDEX`、`NET_GDR_LEVEL`）。

**常见误解**："Pod 全 Running、训练在推进，说明网络没问题"——NCCL 回落 TCP 不报错，慢是唯一症状，平台必须主动验证。

### （06）DRA：按属性分配 GPU、切片、网卡与 NVLink 域

**核心问题**：device plugin 只报一个整数。要显存够大的卡、要半张卡、要卡和离它最近的网卡、要能跨节点走 NVLink 的一组卡，这四件事怎样告诉调度器？现在能不能在生产集群上用？

**结论**：驱动把每个设备的属性和容量发布成 `ResourceSlice`，用户在 `ResourceClaim` 里写条件，调度器在选节点的同时把设备挑好，结果记在 claim 的 `status` 里，驱动只按结果返回 CDI 设备名。四件事各一种写法：CEL 表达式比较 `memory`；MIG 互相重叠的切法用共享计数器记账，或把卡标成可多次分配、按 GB 扣；GPU 与网卡写两个请求加一条 `matchAttribute`；跨节点 NVLink 用 `ComputeDomain` 给每个作业起 IMEX 守护进程、发通道，放进同一个机柜由拓扑调度负责。成熟度分两半：Kubernetes v1.38 的这些 API 都已 GA，NVIDIA 驱动 v0.5.1 只有 `ComputeDomain` 正式支持。

**必记**：

- 四个对象：`ResourceSlice`（有什么）、`DeviceClass`（粗筛）、`ResourceClaim`（要什么、分到什么）、`ResourceClaimTemplate`（每个 Pod 生成一份 claim）。
- `matchAttribute` 要求点到的**所有**设备取值相同：要两对 GPU 和网卡，写 4 个请求、2 条约束；没有这个属性的设备不会被选中。
- `DeviceClass.extendedResourceName` 让 `nvidia.com/gpu: 1` 不改也能走 DRA，但节点 `allocatable` 里看不到这个数。
- 换过去之前核对四件事：同一批卡只归一边管；默认没有抢占（`DRAPreemption` 是 Alpha）；配额改按 `DeviceClass` 写；看板和调度组件跟没跟上。

**常见误解**："可消耗容量给每个 Pod 限了显存"——它只在调度时扣账，运行时超用要靠 MIG、MPS 或 HAMi 拦。另一个："写了 `ComputeDomain`，Pod 就会进同一个机柜"——它跟着 Pod 走，放置是拓扑调度的事。

### （07）存储与 checkpoint I/O：条带化、带宽与容量、数据与权重的读

**核心问题**：一个 8 节点 64 卡的训练任务，训练状态约 1 TB，每 30 分钟写一次 checkpoint，要求训练为此停顿不超过 1 分钟。存储要提供多少聚合写带宽？每个 rank 各写自己的分片、先拷到主机内存再后台写，这两种做法各自改变了哪个数字，代价是什么？

**结论**：同步写要在 1 分钟内写完 1 TB，聚合写带宽 16.7 GB/s。标称带宽够还不行：并行文件系统把文件切块轮流放到多个存储目标上，写完的时间由最忙的那个目标决定，1 TB 写成一个条带数为 1 的文件要 13 分钟，64 个 rank 各写一个铺开只要 50 秒。三类负载画像不同：反复读的数据集靠缓存层，只读一遍的语料用不上缓存，checkpoint 大块顺序写靠并行文件系统的聚合吞吐，权重一写多读靠本地 NVMe 缓存；CSI 只是接口。checkpoint I/O 是算术题：分片让每个 rank 写自己那份（总量不变，每个 rank 260 MB/s），异步把停顿变成 D2H 拷贝、把带宽需求从 16.7 GB/s 降到 0.56 GB/s（约 30 倍；按留余量后的 2–3 GB/s 是 6–8 倍），代价是每节点约 125 GB pinned 内存。

**必记**：

- 训练状态 14 字节/参数（BF16 参数 2 + FP32 主参数 4 + Adam 两个动量 8）：70B ≈ 1 TB，与并行策略无关。
- 30 分钟一次、1 分钟写完：16.7 GB/s ≈ 133 Gb/s 聚合，每节点 2.1 GB/s，每 rank 260 MB/s；训练 30 分钟停 1 分钟，约 3% 开销。
- 异步 `dcp.async_save`：带宽只需 1 TB / 30 min ≈ 0.56 GB/s（留余量取 2–3 GB/s），代价每 rank 约 15.6 GB pinned 内存、每节点约 125 GB；聚合带宽只跟状态总量挂钩，405B 同步要 95 GB/s。
- 70B BF16 权重 140 GB：1 GB/s 两分多钟，200 MB/s 十几分钟；分发先用本地 NVMe 缓存，首个副本等不起加流式加载，规模大了加 P2P；GDS 只在 CPU 成为瓶颈时值得。
- 条带数按目录设：checkpoint 文件多，设小；单个大权重文件铺满。文件建好以后布局不再变。
- 每 30 分钟一份、每份 1 TB，一天 48 TB：最近几份、每 4 小时一份、每天一份分三层留。

**常见误解**："checkpoint 写不完是存储太慢"——同步要 16.7 GB/s，异步只要 0.56 GB/s；再用 `lfs getstripe` 看文件是不是都落在一个存储目标上。问题往往是写法，不是存储。

### （08）集群可靠性：一台 GPU 节点从验收到退役

**核心问题**：128 台节点、1024 张 H100 的集群，`gpu-17` 的 3 号卡报了 Xid 95，上面跑着 512 卡的训练任务。谁来发现它，任务什么时候离开，该重置还是该换，修好以后凭什么放回，要多备几台节点？

**结论**：节点有待验收、可用、已隔离、维修中、已退役五个状态，修好的节点回到「待验收」而不是「可用」。device plugin 只会让坏卡不再被分配，不管其余的卡，也不管已有的任务，所以要另有组件隔离整台节点、迁走任务。发现故障要先按 Xid 编号分清硬件故障和程序错误；有的坏卡不报错，只能靠训练任务自己校验后上报。修复从影响最小的动作开始，但节点上已经没有别的任务时，直接重启更省事。备机数由「每天离开几次 × 每次离开几天」的平均值按泊松分布算出，最有效的办法是缩短换件时间。

**必记**：

- 三级验收：单卡（`dcgmi diag -r 3` / `-r 4`）→ 单机 `all_reduce` → 多机 `all_reduce`；用两轮配对找出变慢的那台。
- Xid 13、31、43 多为程序错误；48、64、79、95、119 要隔离；63 只登记行重映射，等任务结束后重置。
- 隔离要抢在任务重新调度之前；熔断要有绝对值上限，按比例设的上限在大集群里太松。
- 计划内的驱动升级也占备机：分批做，每批的台数算进备机数。
- 128 台节点、每千节点·天 6.50 次、平均离开 1.03 天：平均缺 0.86 台，95% 的把握要备 3 台（离开时间是假设）。

**常见误解**：「重启以后不再报错，就可以放回」——很多故障只在满载时出现，要重新验收。

## 三、贯穿全系列的几条线

### 1. 引擎的需求推出平台的机制

[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)把引擎的需求写成两张表，后面每一篇满足其中几条：

- `torchrun` 等不齐进程就超时 → [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的 gang；
- NCCL 要直接打开 `/dev/infiniband` 并注册显存 → [《RDMA 进容器》](/rdma-networking-in-containers.html)的 Multus 与 RDMA device plugin；
- 一个 7B 服务只用整卡约四分之一的显存 → [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)的切分；
- 每半小时写一次几百 GB → [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)按突发写带宽选存储；
- 一张坏卡会让所有进程停下 → [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)的自动隔离与复验。

### 2. 「GPU 是不透明整数」：同一个洞贯穿六篇

Kubernetes 只把 GPU 当成一个整数，六篇各补它缺的一样东西：

- [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)：device plugin 给出这个整数，但只计数、无属性，型号靠节点标签补。
- [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：把一张卡上报成 N 个逻辑设备，隔离强度由底层机制决定。
- [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：调度器只对这个整数做减法，不知道 8 张卡要在同一台机器，拓扑要靠 HyperNode 或 TAS 的标签补。
- [《RDMA 进容器》](/rdma-networking-in-containers.html)：`rdma/<name>` 也是一个整数，同样没有 GPU 亲和，所以 GPU 与网卡跨 PCIe root complex 时，`NCCL_NET_GDR_LEVEL` 会把 GDR 关掉。
- [《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)：把整数换成每个设备的属性，前面几样缺口在同一套对象里补上：选卡、切卡、与网卡配对。
- [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)：一张卡坏了，这个整数从 8 变成 7，看不出是哪张卡、什么错误，要靠节点条件写明原因，再隔离整台节点。

![「GPU 是不透明整数」：节点对象里的一个整数，六篇各自怎样补它](/img/in-post/gpu-cluster-and-resources-series-recap-opaque-integer.svg)

**说明**：

- 六张卡片补的是同一个整数缺的不同东西：型号（节点标签）、份额（切分）、位置（拓扑标签）、网卡（另一个整数）、每个设备的属性（DRA）、健康（节点条件）。
- 除了 DRA，其余补法都在这个整数之外另加一套标签、映射或条件，所以每加一种补法，平台就多一处要保持一致的状态。

### 3. checkpoint：四篇里的四种用法

- **需求**：[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)把它列为训练的资源需求之一，1 TB 级要在 1 分钟内落盘。
- **策略**：[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)用它定抢占代价 $$N_{gpu} \times (T_{since\_ckpt} + T_{restart})$$，`terminationGracePeriodSeconds` 至少覆盖一次写入。
- **算术**：[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)算出一次写入要多久：14 字节/参数，70B ≈ 1 TB，同步 1 分钟写完要 16.7 GB/s，异步只要 0.56 GB/s，但每节点约 125 GB pinned 内存。
- **前提**：[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)能立即迁走任务，靠的是任务可以从 checkpoint 恢复；代价是 512 张卡从上一个 checkpoint 重来。

### 4. 启动时间：镜像和权重两段

一个新副本或一个恢复的任务，要先拉镜像、再读权重或 checkpoint，然后才开始计算。[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)管第一段：10 GB 镜像冷拉 1–2 分钟，几十个 Pod 同时拉时会更久，对策是统一基底、多阶段构建、预热、P2P。[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)管第二段：140 GB 权重从对象存储按 1 GB/s 读要两分多钟，本地 NVMe 缓存、流式加载、P2P、权重进镜像各有适用场景。这两段决定了隔离一台节点以后，任务多久能在别处恢复。

### 5. 隔离 vs 利用率：同一个取舍出现在四篇

- [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：从时间片到 MIG，隔离越强、总利用率越低；`3g.20gb × 2` 浪费一个计算 slice，HAMi 总吞吐更高但故障域是整卡。
- [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：gang 让集群更空，32 卡任务凑齐之前，已经空出来的 3 台整机 24 张卡不能给别的大任务；拓扑 `hard` 约束换来可预期的带宽，代价是等更久。
- [《RDMA 进容器》](/rdma-networking-in-containers.html)：rdma-shared-dev-plugin 让多个 Pod 共享一个 HCA，没有隔离；SR-IOV 一个 VF 给一个 Pod，隔离强但 VF 数受固件限制。
- [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)：隔离整台节点比只停用一张卡安全，代价是另外 7 张卡也闲着；误报越多，可用节点越少。

| 概念 | 出现的篇 | 关系 |
|---|---|---|
| 引擎的需求 → 平台的机制 | 全系列 | 需求清单：列清单<br/>调度、RDMA、存储：满足训练<br/>切分：满足小模型推理<br/>可靠性：满足「每张卡都是好的」 |
| `nvidia.com/gpu` 不透明整数 | 需求清单、容器里的 GPU、切分、调度、RDMA、DRA、可靠性 | 需求清单：发现<br/>容器里的 GPU：填计数<br/>DRA：换成属性<br/>切分：上报成 N 个逻辑设备<br/>调度：只做减法<br/>RDMA：用同一技巧给网卡<br/>可靠性：用节点条件写明哪张卡坏了 |
| checkpoint | 需求清单、调度、存储、可靠性 | 需求清单：需求<br/>调度：抢占代价与 grace period<br/>存储：14 字节/参数与带宽算术<br/>可靠性：迁走任务的前提 |
| 启动时间 | 容器里的 GPU、存储 | 容器里的 GPU：镜像段<br/>存储：权重段 |
| 隔离 vs 利用率 | 切分、调度、RDMA、可靠性 | 切分：四层共享加 HAMi<br/>调度：gang 与拓扑<br/>RDMA：shared 与 SR-IOV<br/>可靠性：隔离整台节点与误报 |

Table: 贯穿各篇的概念及其关系

### 6. 四档寿命

各篇各有一张「这一层多出什么对象、各活多久」的表，合起来有四档：跨节点（etcd 里的对象、共享存储上的文件）、节点（内核模块、MIG 几何、CDI spec、节点上的常驻进程与缓存）、Pod（容器、进程内存里的东西）、一瞬间（一个调度周期里的决定）。合并后的总表在[总纲](/gpu-cluster-and-resources.html#一个作业跑起来时集群里多了哪些东西各活多久)。

需要记住的推论有两条：很多故障是寿命错配（驱动升级是节点档的动作，打断的是 Pod 档的训练作业）；checkpoint 比写它的作业活得长，所以作业可以死、节点可以随时被隔离。

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| `Insufficient nvidia.com/gpu` 说明卡不够 | 调度器把"键不存在"与"等于 0"当同一回事 | 没有组件把 GPU 上报给 kubelet；装 device plugin | [《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html) |
| `OOMKilled` 说明显存不够 | 它只表示容器的主机内存超过 cgroup 的 limit | 显存不够是 CUDA 在进程里抛异常，以普通错误退出，要看日志 | [《Kubernetes 实战》](/kubernetes-in-practice-five-scenarios-native-to-extensions.html) |
| `nvidia-smi` 与 `torch.version.cuda` 的版本不一致就有问题 | 前者是驱动支持的上限，后者是 Toolkit 版本 | 新驱动跑旧 Toolkit 是规则一，无条件成立 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 旧驱动跑新 CUDA 装个 cuda-compat 包就行 | forward compat 仅数据中心 GPU 与受支持驱动分支 | 同大版本内靠 minor version（12.x ≥ 525.60.13）；消费级卡跨大版本只能升驱动 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| MIG `3g.20gb × 2` 还能塞一个 `1g.5gb` | 两个 `3g.20gb` 已用尽 8 个显存 slice | 只能放两个服务；浪费的是 1 个计算 slice | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| HAMi 有显存配额，所以共卡服务互不影响 | 它拦截 `cudaMalloc`，不切带宽与 L2，故障域仍是整卡 | OOM 被限制在越界容器内，Xid 三个全挂；要故障隔离用 MIG | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| Pod 起不来靠应用层重试解决 gang | 已起的 Pod 占着卡等同伴，重试只是反复占卡、释放、再占 | 要么全起要么都不起只能在调度 / 准入层做 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 配了 cohort 借用，借出去的卡自然会收回 | Kueue 默认 `reclaimWithinCohort: Never`，Volcano 默认 actions 不含 `reclaim` | 默认值下两者都借了不还；要显式配回收：Kueue 设 `reclaimWithinCohort`；Volcano 用 `gangreclaim`（`reclaim` 会拆散一组），并让来要卡的作业先能入队（默认的 `overcommit` 会把它拦在 `Pending`） | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 多机训练慢但没报错，不是网络问题 | NCCL 找不到 RDMA 设备就静默回落 Socket | `NCCL_DEBUG=INFO` 看 `Using network IB/Socket` 与 `/GDRDMA` | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| checkpoint 写不完只能买更快的存储 | 同步 1 分钟写完要 16.7 GB/s，异步只要 0.56 GB/s | 先看文件铺开了没有（条带、文件数），再改形态：分片 + `dcp.async_save`，代价是每节点约 125 GB pinned 内存 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 一张卡被标成 Unhealthy，节点就安全了 | device plugin 只把可分配数减一，其余 7 张卡照样接任务，已有的 Pod 也没人管 | 隔离整台节点，再迁走任务 | [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html) |
| 出现 Xid 就是卡坏了 | 程序访问越界也会报 Xid 13、31 | 先按编号分类；同一张卡反复报才怀疑硬件 | [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html) |
| 节点重启后不再报错，就可以放回 | 很多故障只在满载时出现 | 先复验，通过才取消隔离 | [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. 宿主机驱动 560（原生 CUDA 12.6），镜像里是 CUDA 12.8 编译的 PyTorch——能跑吗？换成 CUDA 13.0 的镜像、消费级显卡呢？

   <details markdown="1"><summary>答案</summary>

   12.8：同大版本、560 ≥ 525.60.13，minor version compatibility 成立，能跑（调用 12.8 新增驱动 API 处返回 36、需要 PTX JIT 处报 222 除外）；13.0：跨大版本，消费级卡没有 forward compat。默认的 CDI 方式下容器能起来，初始化返回 35（镜像没有 compat 库）或 804（有 compat 库但显卡不支持）；legacy 方式下，镜像声明了版本要求的，建容器时就报 `unsatisfied condition: cuda>=13.0`。

   </details>

2. 一个 128 卡任务每 60 分钟存一次 checkpoint、重启要 10 分钟，被抢占一次平均浪费多少 GPU 小时？若 grace period 覆盖一次 checkpoint 写入呢？

   <details markdown="1"><summary>答案</summary>

   $$128 \times (30 + 10)$$ 分钟 ≈ 85 GPU 小时；grace period 让任务收到 SIGTERM 先存盘，损失压到 $$T_{restart}$$：128 × 10 分钟 ≈ 21 GPU 小时。

   </details>

3. A100 40 GB 切成 `1g.5gb × 7`，用了几个计算 slice、几个显存 slice，浪费什么？一个 7B FP16 服务能放进去吗？

   <details markdown="1"><summary>答案</summary>

   7 个计算 slice 全部用尽、7 个显存 slice，浪费 1 个显存 slice——与 `3g.20gb × 2` 浪费 1 个计算 slice 正好相反；7B FP16 权重 14 GB 放不进 5 GB，至少要 `3g.20gb`，INT4 约 4 GB 可勉强进 `1g.5gb` 但 KV 几乎没空间。

   </details>

4. 一个 13B 模型、16 卡 2 节点训练，每 20 分钟同步 checkpoint 一次、要求 1 分钟写完：状态多大、聚合写带宽多少？改异步后带宽多少、每节点要多少 pinned 内存？

   <details markdown="1"><summary>答案</summary>

   13B × 14 字节 ≈ 182 GB；同步 182 GB / 60 s ≈ 3.0 GB/s 聚合、每节点 1.5 GB/s；异步只需 182 GB / 20 min ≈ 0.15 GB/s，代价每 rank 182 / 16 ≈ 11.4 GB、每节点 8 rank ≈ 91 GB pinned host 内存——小集群跑大模型时 host 内存最吃紧。

   </details>

5. 一个推理副本要读 140 GB 权重。对象存储 200 MB/s、对象存储 1 GB/s、本地盘 5 GB/s，各要多久？

   <details markdown="1"><summary>答案</summary>

   140 / 0.2 = 700 秒，约 12 分钟；140 / 1 = 140 秒；140 / 5 = 28 秒。所以扩容或故障后要快速恢复，就把权重提前放到节点本地盘。

   </details>

6. 4 台 8 卡节点各空 6 张卡，共 24 张。一个 2 个 Pod、每个 Pod 8 张卡的任务能调度吗？

   <details markdown="1"><summary>答案</summary>

   不能。每个 Pod 要在同一台节点上拿到 8 张卡，没有一台空得出来。总数够、单台不够，就是碎片。

   </details>

7. 200 台节点，每千节点·天故障 4 次；九成重启加复验 2 小时，一成换件 3 天。平均缺几台？要 95% 的把握，备几台？

   <details markdown="1"><summary>答案</summary>

   每天 0.8 次；平均离开 $$(0.9 \times 2 + 0.1 \times 72) / 24 = 0.375$$ 天；平均缺 0.3 台。按泊松分布，缺 0 台的概率约 74%，不超过 1 台约 96%，所以备 1 台。

   </details>

8. 256 卡的任务每次启动都跑一遍 `dcgmi diag -r 2`（最多 10.5 分钟），最多花多少卡时？换成约 40 秒的短检查呢？

   <details markdown="1"><summary>答案</summary>

   $$256 \times 10.5 / 60 \approx 45$$ 卡时；$$256 \times 40 / 3600 \approx 2.8$$ 卡时。所以 `-r 2` 放在两个任务之间跑，启动前只做短检查。

   </details>

9. 下面哪些要隔离节点：① 新上线的程序在 20 台节点上都报 Xid 31；② 一张卡报 Xid 79；③ 一张卡报 Xid 63，上面的任务还要跑一天；④ 三个不同的程序都在同一张卡上报 Xid 31？

   <details markdown="1"><summary>答案</summary>

   ② 要立即隔离，GPU 已经从总线上消失。④ 要隔离检查，错误跟着卡走，不跟着程序走。① 不用，问题跟着程序走，查代码。③ 先 cordon，但不驱逐任务，等它结束后重置 GPU，让行重映射生效。

   </details>

10. Kueue 里 A、B 同一 cohort，A `nominalQuota` 16、`borrowingLimit` 8，B `nominalQuota` 16、`lendingLimit` 16。A 提交 24 卡任务与 32 卡任务各会怎样？Volcano 里等价的配置是什么？

    <details markdown="1"><summary>答案</summary>

    24 卡：16 + 借 8 = 24 → admitted、unsuspend；32 卡：32 > 16 + 8 → Pending，reason `ExceedsMaxQuota`。Volcano：Queue A `deserved: 16, capability: 24`，24 卡任务 `enqueue` 通过、`allocate` 用到 B 的空闲即运行，32 卡任务 `minResources` 超过 `realCapability` 永远 Pending。

    </details>

### B. 跨篇综合（5 题）

1. 一个 32 卡 `TrainJob` 提交后 Kueue 显示 `Admitted True`，Pod 却全部 Pending，事件是 `Insufficient nvidia.com/gpu`。可能在哪几层？各怎么查？

   <details markdown="1"><summary>答案</summary>

   [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：Kueue 是配额级 gang，准入 ≠ 节点放得下——碎片、taint、非 Kueue 管理的 Pod 占了卡，长期解用 TAS 或 `waitForPodsReady`；[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)：某些节点 device plugin 没上报（驱动容器与内核不匹配、Toolkit 模式与插件 `deviceListStrategy` 不一致），查节点 `allocatable`；[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：节点池切成了 MIG `mixed`，资源名是 `nvidia.com/mig-<profile>` 而不是 `nvidia.com/gpu`，或 HAMi 替换了官方插件——配额加法与资源名要一致，一个节点池一种策略。

   </details>

2. 一个 512 卡任务因为 `gpu-17` 的硬件故障失败，自动重启时没有重建 Pod，进程在 `gpu-17` 上原地重启，再次失败。要用哪几篇的机制，才能让它一次恢复？

   <details markdown="1"><summary>答案</summary>

   [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)：先隔离，后重新调度；隔离要在一分钟以内完成，并且硬件错误导致的退出要重建 Pod，不能在原节点上重启进程。[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：隔离后要有 64 台完整的空闲节点，gang 才能一次放行，所以要备机。[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)：恢复的起点是最近一次写完的 checkpoint，间隔越长，白跑的步数越多。[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)：只靠 device plugin 不够，它把 `gpu-17` 的可分配数从 8 减到 7，只能挡住 8 卡的 Pod，挡不住小任务。

   </details>

3. Kueue 开了 `reclaimWithinCohort: Any`，训练任务每 30 分钟同步 `dcp.save` 一次、64 卡 8 节点、状态 1 TB、存储聚合写 16.7 GB/s。`terminationGracePeriodSeconds` 至少多少？改成 `dcp.async_save` 后呢？

   <details markdown="1"><summary>答案</summary>

   《AI 任务调度》：grace period 要覆盖一次 checkpoint 写入 + 余量，否则被抢占的损失翻倍；[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)：同步写 1 TB / 16.7 GB/s = 60 s，所以至少 60 s 加余量；异步只需等 D2H stage（每 rank 15.6 GB，秒级）就能退出，但 host 内存里的副本随节点一起消失——异步保护的是训练不停顿，不是抢占时的最新一份，grace period 仍要留到 upload 完成或接受回到上一份。

   </details>

4. 一个 64 节点的训练任务通信带宽只有平时的一半，单独测每台节点内部都正常。怎样判断是某一台节点、某一段网络，还是配置的问题？

   <details markdown="1"><summary>答案</summary>

   先排除配置：[《RDMA 进容器》](/rdma-networking-in-containers.html)，看 NCCL 日志是 `Using network IB` 还是 `Socket`、有没有 `/GDRDMA`；配置错通常所有节点一样慢。再找节点：[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)，两台一组配对测试，慢的组里两台各换一个正常的搭档，换了仍然慢的就是坏节点；换了都正常、放在一起才慢，问题在它们之间的网络。最后看位置：[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)，这次分到的节点是否跨了交换机，拓扑约束是 `required` 还是 `preferred`。

   </details>

5. 要让一台节点故障后，任务在 5 分钟内恢复计算。时间花在哪几段，各由哪篇的机制缩短？

   <details markdown="1"><summary>答案</summary>

   发现与隔离：通常一分钟以内（[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)）。重新调度：有空闲节点才能立即放行，靠备机或抢占（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。拉镜像：10 GB 冷拉 1–2 分钟，靠预拉和 P2P 压缩（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）。读 checkpoint：1 TB 按 16.7 GB/s 读约 60 秒，靠并行文件系统的聚合带宽（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）。进程重新建立通信和回到上次的步数属于训练框架。

   </details>

### C. 面试题（5 题）

1. 让你为三个团队共用的 64 卡集群设计训练调度与配额，你会选 Kueue 还是 Volcano？借用、回收、拓扑各怎么配？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先说介入时机——Volcano 换调度器在 Pod 之后做节点级 gang，Kueue 不换调度器在 Pod 之前做配额级 gang；混合集群倾向 Kueue，纯训练且要 binpack / NUMA 倾向 Volcano；(2) 配额不是硬上限：Kueue 每队列 `nominalQuota` + cohort，生产队列 `lendingLimit` 小、实验队列全开，`reclaimWithinCohort: Any`；Volcano 用 `guarantee ≤ deserved ≤ capability` 并显式加 `gangreclaim`、把 `overcommit-factor` 调大；(3) 默认值陷阱：两者默认借了不还；(4) 拓扑：TP 组 `podset-required-topology` 同机，DP / PP 组 `preferred` 同 rack，标签来源必须正确；(5) 抢占以 Workload 为单位，`terminationGracePeriodSeconds` 覆盖一次 checkpoint，训练 Pod 统一 `PriorityClass`。
   **追问方向**：Volcano 的 `reclaim` 为什么会拆散一组；Kueue 准入后节点放不下怎么办（TAS / `waitForPodsReady`）；`StrictFIFO` vs `BestEffortFIFO`；为什么 K8s 生态没有真 backfill。
   **好答案与一般答案的区别**：一般答案比功能列表；好答案说出两者介入时机的差别、三个系统不配置时的默认行为，并把 checkpoint 间隔与抢占策略绑在一起。

   </details>

2. 一张 80 GB 的 H100 上跑几个小模型的推理服务，MIG、HAMi、时间片怎么选？给出判据与代价。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 训练或需要 NCCL 一律不切；(2) 三条隔离各做到什么程度——时间片无隔离、OOM 蔓延；HAMi 显存与算力软隔离、不切带宽与 L2、故障域整卡；MIG 硬件分区连 Xid 都隔离；(3) 有 SLA 用 MIG，但几何是枚举——A100 7 个计算 slice、8 个显存 slice，`3g.20gb × 2` 只能放两个，改几何要清空 GPU；`3g.20gb` 是 3/7 算力 + 4/8 带宽，对 decode 密集更划算；(4) 模型大小参差、要弹性用 HAMi，接受故障域整卡；(5) 开发 / notebook 用时间片；一个节点池一种策略，用 `ResourceFlavor` 分派；(6) 切分前先用 `SM_UTIL_RATIO` 与 `FB_USED_BYTES` 确认负载互补，账单按 GI 或 `gpumem` 算。
   **追问方向**：vLLM 的 `--gpu-memory-utilization` 在各方案下怎么设；MPS 什么时候比 HAMi 合适；HAMi 与官方 device plugin 为什么互斥。
   **好答案与一般答案的区别**：一般答案说"MIG 隔离好、HAMi 灵活"；好答案把三种隔离拆开、给出几何的具体数字，并说明切分决定了计费粒度。

   </details>

3. 多机训练在 K8s 上比裸机慢两倍多、没有任何报错，你的排查顺序是什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先假设 NCCL 降级了——没有 GDRDMA、只用上部分网卡，或完全回落 Socket（那通常比三分之一差得多）；引擎自己降级不报错；(2) `NCCL_DEBUG=INFO` 看 `Using network IB` 还是 `Socket`、连接行有没有 `/GDRDMA`，没有就用 `lsmod` 和 `nvidia-smi topo -m` 分清是模块没加载还是网卡太远；(3) 容器里 `ls /dev/infiniband`、`ibv_devinfo`、`CapEff` 里有没有 `IPC_LOCK`、`ib_write_bw --use_cuda` 两 Pod 间测裸带宽，再到 nccl-tests；(4) 三层归因：Pod 网络（Multus 注解、NAD 的 `resourceName`、`NCCL_SOCKET_IFNAME`）、device plugin（没请求 `rdma/<name>`、selectors、netns 模式、`IPC_LOCK`、peermem / DMA-BUF）、NCCL 环境变量（`NCCL_IB_HCA`、RoCE 的 `GID_INDEX`、`NET_GDR_LEVEL`）；(5) GPU 与网卡分配没有 PCIe 亲和是容器场景特有的坑，修分配而不是放宽 `GDR_LEVEL`；(6) 网络没问题再看拓扑（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)是否跨 spine）与 checkpoint 停顿（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的同步写）。
   **追问方向**：shared 与 SR-IOV plugin 怎么选；Network Operator 与 GPU Operator 的部署顺序；为什么 NetworkPolicy 管不到 RDMA 流量。
   **好答案与一般答案的区别**：一般答案说"检查网络配置"；好答案先从日志行判定回落到了哪一层，再按三层逐项对照，并知道每一项不满足时的具体症状。

   </details>

4. Pod 调度成功但 `torch.cuda.is_available()` 返回 `False`，或容器起不来报 `unsatisfied condition: cuda>=13.1`。这条链上有哪几层，怎么定位？为什么很多集群把驱动固定在 LTSB 分支？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 四层栈：内核驱动与 `libcuda.so` 在宿主机同版本，CUDA Runtime 随 wheel / 镜像，上层库随框架——四个角色互不知情，只靠三条兼容规则维系；(2) 先对 `nvidia-smi` 的 CUDA Version（驱动上限）与 `torch.version.cuda`（Toolkit）：同大版本查 minor version 基线，跨大版本看是否数据中心卡 + cuda-compat；(3) `unsatisfied condition` 是 Container Toolkit 的 legacy 方式读 `NVIDIA_REQUIRE_CUDA`，把检查前移到了容器创建；默认的 CDI 方式不检查，版本不匹配表现为 `is_available()` 返回 `False`；(4) 容器内没设备则查 Toolkit 模式（legacy / cdi / jit-cdi）与 device plugin `deviceListStrategy` 是否一致——"插件给了环境变量、容器却没经过 nvidia-container-runtime"是典型组合；(5) 用 GFD 的 `cuda.driver.major` 标签把 CUDA 13 镜像只调度到驱动 ≥ 580 的节点；(6) 驱动升级要卸载内核模块、节点上所有 GPU 进程先停，对长训练是一次 checkpoint 恢复——所以固定 LTSB，靠 minor version 与 forward compat 消化应用侧升级。
   **追问方向**：为什么 PyTorch wheel 带 cudart 不带 libcuda；DRA 与 device plugin 双轨的重复计数；镜像体积对扩容时间的影响。
   **好答案与一般答案的区别**：一般答案说"驱动版本不匹配，升驱动"；好答案说出四层各归谁管、三条规则各适用于哪个组合，并解释为什么生产上是应用侧适配驱动而不是反过来。

   </details>

5. 为一个 128 台 GPU 节点的集群设计从故障到恢复的流程。哪些步骤自动做，哪些留给人？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 节点有五个状态，修好的节点回到「待验收」；(2) 发现靠内核日志的 Xid 与 DCGM，按编号分成程序错误、可延后、要隔离三类；(3) 隔离要抢在任务重启之前，训练立即迁走，推理受 PodDisruptionBudget 保护，都要设期限；(4) 给隔离速度设上限，按比例和绝对值取较小的，超过就停下等人；(5) 修复从影响最小的开始，动手前先收日志；(6) 复验通过才放回，用按序列号记录的历史识别反复出故障的节点；(7) 自动做：发现、隔离、迁走、重启、复验；留给人：换件、熔断后的复位、反复出故障的节点；(8) 备机数由故障率和离开时间算出。
   **追问方向**：不报错却算错的卡怎么发现；误报怎样避免扩散；先上哪一步最安全。
   **好答案与一般答案的区别**：一般答案说「监控告警加自动重启」；好答案说清修好的节点凭什么放回、误报时怎样停下来，并能算出备机数。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出各篇各讲什么；知道 gang、cohort、MIG profile、Multus、Xid、cordon 这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>面对一个 Pending、一次变慢、一台反复出错的节点，能说出它卡在哪一层、查什么、改哪篇的配置 |
| 能教人 | C 组每题能给出全部要点并预判追问；能解释各篇里每个反直觉结论（默认值下借了不还、1/7 的实例不是 1/7 的吞吐、修好的节点不能直接放回）为什么成立，并能说出每个机制的代价 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的"必记"，再回该篇正文的"核心问题"章。

## 六、下一步

这个系列只讲引擎下面的集群。接下来读[《模型服务：从引擎副本到按量计费的 API》](/model-serving-platform.html)，把推理引擎放到这个集群上，包装成对外的服务。以下方向与它紧邻，但不在范围内：

- **引擎内部的机制**：训练框架的并行策略与状态切分、checkpoint 的格式，在[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)；推理引擎的请求调度与 KV cache 管理，在[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。本系列把它们当作已知的需求来源，只讨论集群如何响应这些需求。
- **通信与网络协议的内部**：NCCL 的算法与 channel、RDMA 的 verbs 编程、InfiniBand 与 RoCE 的协议差异，在[《通信与互联：从 NCCL 到 RDMA》](/communication-and-interconnect-for-ai-infra.html)。[《RDMA 进容器》](/rdma-networking-in-containers.html)只讨论如何让 RDMA 设备在容器里可用、如何验证 NCCL 走了正确的路径，不解释 NCCL 为什么选了这条路径。
- **GPU 硬件与 kernel**：SM、显存层次、kernel 的性能分析，在[《GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention》](/gpu-kernel-engineering.html)。[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)讨论 MIG 时会用到"SM 与显存带宽被分区"这个事实，但不展开它对 kernel 性能的影响。
- **数据平台**：数据采集、清洗、湖仓、特征存储。[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)只讨论训练数据读取和 checkpoint 写入对存储的要求，不讨论数据本身怎么来。
- 本系列在整张地图上的位置（底座的「集群与资源」）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)；三张地图如何拼在一起见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

回到总纲：[《集群与资源：把一组 GPU 节点变成可调度、可维修的资源池》](/gpu-cluster-and-resources.html)。

[^q0]: 七个：训练框架与推理引擎各对平台要什么、原生 Kubernetes 缺什么；一个容器怎样用上 GPU、版本契约怎么查；一张卡怎样安全地给多个负载；一组 Pod 怎样一起拿到一组 GPU、多团队怎么借与还；NCCL 为什么在容器里变慢；checkpoint 要多少写带宽、权重怎么分发；坏掉的节点怎样离开资源池、凭什么回来、要备几台。详见[第二章](#二逐篇回顾)。
[^q1]: 训练 13 条需求原生满足 2 条、推理 5 条满足 1 条；minor version 基线 12.x ≥ 525.60.13、13.x ≥ 580.65.06，错误码 35 / 36 / 222 / 804；A100 7 个计算 slice、8 个显存 slice，`3g.20gb` = 3/7 算力 + 4/8 带宽；`guarantee ≤ deserved ≤ capability`，默认值下 Volcano 与 Kueue 借了不还、Slurm 不借；抢占代价 $$N_{gpu} \times (T_{since\_ckpt} + T_{restart})$$；14 字节/参数 → 70B ≈ 1 TB → 16.7 GB/s 同步、0.56 GB/s 异步、每节点约 125 GB pinned；Xid 13、31、43 多为程序错误，48、64、79、95、119 要隔离；备机数 = 每天离开次数 × 平均离开天数，再按泊松分布留余量。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章的三段自测：A 组 10 题判断与计算（至少 8 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 5 道面试题（每题说出一半以上要点）；D 组的表给出「读过 / 掌握 / 能教人」三级的表现。详见[第五章](#五通关自测)。
