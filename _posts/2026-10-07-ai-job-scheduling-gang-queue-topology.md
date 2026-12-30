---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（04）：AI 任务调度——gang scheduling、队列与拓扑感知"
subtitle: "Scheduling AI Jobs: Gang Scheduling, Queues, Quotas and Topology Awareness"
tags: [Kubernetes, GPU, Kueue, Volcano, Scheduling, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-10-07
---

> **更新 @2026-12-30**：Kubernetes v1.37.0 → v1.38.0，Kueue v0.19.4 → v0.21.2，Volcano v1.15.2 → v1.16.1，KubeRay v1.7.0 → v1.8.0，Kubeflow Trainer v2.3.0 → v2.4.0，Slinky v1.2.2 → v1.3.0。变了的结论：Kubernetes 原生 `PodGroup` 能写一条拓扑约束（v1.38 Beta，默认关）；Kueue 只剩 `v1beta2` API；TAS 不论最细一级是什么都逐节点检查 taint，作业跑起来后坏了一个节点会换节点；开自动扩缩容的 RayJob 可以交给 Kueue；TrainJob 能直接用原生 `PodGroup` 做 gang（Alpha）。

周一早上，集群里有 40 张空闲的 GPU。算法团队提交了一个 4 节点 32 卡的预训练任务，每节点一个 Pod、每个 Pod 8 张卡，`kubectl get pods` 显示 3 个 Pod `Running`、1 个 `Pending`。`describe` 那个 Pending 的 Pod，事件是 `0/12 nodes are available: 12 Insufficient nvidia.com/gpu`——剩下的 16 张卡分散在八台机器上，每台两张，而这个任务的每个 Pod 要 8 张。3 个已经起来的 Pod 在 `torchrun` 的 rendezvous 里等那个永远不会来的同伴，占着 24 张卡什么也不算。另一个团队的 8 卡任务也在 Pending：它要的整台空机本来有，现在被这 3 个 Pod 占了。集群分配率 83%，这个任务占着的 24 张卡利用率为零，而且没有任何一方会自己退让。

这不是配置错误，是默认 kube-scheduler 的工作方式与训练任务的形态之间的根本不匹配：调度器一个 Pod 一个 Pod 地决定，训练任务却是要么全部起来、要么全部没用。[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)把这条需求列进了"原生 Kubernetes 满足不了"的那一栏，[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)讲了单个容器怎样拿到 GPU；本篇讲**一组容器怎样一起拿到一组 GPU**——这是 AI 平台资源层里最核心、也最容易被低估的一层。

它包含三个层层递进的问题。第一，**同时性**：一组 Pod 要作为一个整体被调度，这就是 gang scheduling。第二，**公平性**：集群是多个团队共用的，谁先谁后、谁能用多少、空闲的卡能不能借给别人、借出去的能不能收回——这是队列与配额。第三，**位置**：32 张卡在同一机柜还是横跨四个机柜，对 all_reduce 的带宽差几倍；同一台机器的 8 张卡要一起给出去而不是被四个小任务各拿两张——这是拓扑感知。Kubernetes 生态里有两个主流项目在填这三个洞，走的路却完全不同：Volcano 换掉调度器，Kueue 在调度器前面加一道闸门。

本篇要回答总纲提出的核心问题：

> **两个团队各有 16 卡的配额，A 团队提交了一个 32 卡的任务，B 团队的卡空着。在 Volcano、Kueue 和 Slurm 里，这个任务分别会怎样？[^q0] 借用、抢占、等待三种行为各自的配置是什么？[^q1]**

读完本篇你应该能做三件事：

1. 面对一个 Pending 的训练任务，说出它卡在哪一层（配额没准入、gang 没凑齐、拓扑约束不满足、还是节点碎片）。
2. 为一个多团队 GPU 集群选出 Volcano 或 Kueue 并写出配额定义。
3. 把一个 `torchrun` 任务用 Kubeflow Trainer 的 `TrainJob` 表达出来并接到队列上。

源码与 API 以下列版本为准：Volcano v1.16.1（`scheduling.volcano.sh/v1beta1`、`batch.volcano.sh/v1alpha1`、`topology.volcano.sh/v1alpha1`）、Kueue v0.21.2（`kueue.x-k8s.io/v1beta2`）、Kubeflow Trainer v2.4.0（`trainer.kubeflow.org/v1alpha1`）、KubeRay v1.8.0（`ray.io/v1`）、Slinky slurm-operator v1.3.0（`slinky.slurm.net/v1beta1`，仅对照）、Kubernetes v1.38.0。引用格式为"仓库 路径 的 类型/字段/函数"，不给行号。

## 一、总览：从一个 Pod 到一组 Pod

本篇按训练框架对调度层的需求展开。第二章从同时性讲起：逐 Pod 调度为什么会死锁；第三、四章是实现 gang 与配额的两条路线 Volcano 和 Kueue，第五章对比两者；第六、七章补上另两条需求，拓扑局部性和可预期的抢占；第八章是两条路线之上的任务表达层 Kubeflow Trainer，第九章拿 Slurm 和 Ray 对照；第十章回答核心问题，第十一、十二章是代价与实践。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从逐 Pod 调度的死锁出发，经两条 gang 与配额路线、拓扑与抢占、任务表达与对照，回答借用、抢占、等待
flowchart TB
    C2["<b>为什么会死锁（第二章）</b><br/>• 逐 Pod 调度的时间线<br/>• gang 的定义与 minMember"]
    GR["<b>gang 与配额的两条路线（第三、四章）</b><br/>• Volcano（第三章）<br/>◦ Job → PodGroup → Queue<br/>◦ Session、action 与 plugin 流水线<br/>• Kueue（第四章）<br/>◦ Workload → LocalQueue → ClusterQueue<br/>◦ cohort 借用、suspend、抢占策略"]
    C5["<b>两种哲学的对比（第五章）</b><br/>• 拦在 Pod 存在之后 vs 之前<br/>• 什么场景选哪个"]
    GR -->|"两条路线放在一起比"| C5
    GN["<b>另两条需求（第六、七章）</b><br/>• 拓扑感知调度（第六章）<br/>◦ Kueue TAS、Volcano HyperNode<br/>◦ 原生 PodGroup 的拓扑约束<br/>◦ 标签从哪里来<br/>• 抢占、优先级与 checkpoint（第七章）<br/>◦ 抢占的代价模型<br/>◦ 三层优先级的交互"]
    subgraph GT["任务表达与对照（第八、九章）"]
        direction TB
        C8["<b>Kubeflow Trainer（第八章）</b><br/>• TrainJob、TrainingRuntime、JobSet<br/>• 与 Volcano、Kueue 的对接"]
        C9["<b>Slurm 与 Ray（第九章）</b><br/>• Slurm 内建的调度能力、Slinky<br/>• Ray 与 KubeRay 的两层调度"]
        C8 -->|"同样的能力在别的系统里"| C9
    end
    C10["<b>回答核心问题（第十章）</b><br/>借用、抢占、等待在三个系统里各怎样"]
    C11["<b>代价与边界（第十一章）</b><br/>每个机制引入的新问题"]
    C12["<b>实践（第十二章）</b><br/>• Kueue 两队列 cohort、TrainJob<br/>• Volcano 对照、从 suspended 到 admitted"]
    C2 -->|"gang 必须在调度器层面做"| GR
    C5 -->|"同时性之外，还要放得近、被踢得少"| GN
    GN -->|"用户提交的作业怎样变成这些对象"| C8
    C9 -->|"三个系统放在一起回答"| C10
    C10 -->|"每个机制要付什么"| C11
    C11 -->|"在 mini-platform 里跑一遍"| C12
    classDef why fill:#fdecea,stroke:#c62828;
    classDef route fill:#e3f2fd,stroke:#1565c0;
    classDef need fill:#e8f5e9,stroke:#2e7d32;
    classDef expr fill:#fff3e0,stroke:#ef6c00;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2 why;
    class GR,C5 route;
    class GN need;
    class C8,C9 expr;
    class C10,C11,C12 wrap;
```

**说明**：

- **为什么会死锁**：kube-scheduler 一次只调一个 Pod，几个作业各凑一部分就互相卡住；gang 要求一组 Pod 要么全调、要么不调，只能在调度器层面做（[第二章](#二为什么逐-pod-调度会死锁)）。
- **路线 ① Volcano**：换一个更懂批处理的调度器，在每个周期的快照里凑齐 `minMember` 才一起绑定；Queue 有三种配额语义（[第三章](#三volcano一个更懂批处理的调度器)）。
- **路线 ② Kueue**：不换调度器，在 Pod 存在之前用 `suspend` 把作业挡在配额闸门外；cohort 让队列互相借用空闲配额（[第四章](#四kueue调度器之前的配额闸门)）。
- **路线对比**：两者的差别在介入的时机，对比表和选型建议（[第五章](#五两种哲学的对比)）。
- **另两条需求 ① 拓扑**：凑齐之后还要放在同一 NVLink 域、同一机柜；Kueue 的 TAS、Volcano 的 HyperNode 和 Kubernetes 原生的 `PodGroup` 都只认节点标签（[第六章](#六拓扑感知调度)）。
- **另两条需求 ② 抢占**：被抢占等于丢掉上次 checkpoint 之后的进度；三层优先级怎样交互，一组可用的默认值（[第七章](#七抢占优先级与-checkpoint)）。
- **任务表达**：Kubeflow Trainer 把 `torchrun` 的参数翻成 JobSet，并按 `podGroupPolicy` 交给 Volcano 或 Kueue（[第八章](#八训练任务的-k8s-表达kubeflow-trainer)）。
- **对照**：Slurm 里这些能力都是内建的，Slinky 把它搬进 K8s；Ray 在 KubeRay 之上又有一层调度（[第九章](#九对照slurm-与-ray)）。
- **回答核心问题**：A 团队 32 卡的任务在 Volcano、Kueue、Slurm 里分别借用、抢占还是等待，各由哪些配置项决定（[第十章](#十回答核心问题借用抢占等待)）。
- **代价与边界**：每个机制引入的新问题（[第十一章](#十一代价与边界)）。
- **实践**：在 `mini-platform/sched/` 里配两个 cohort 队列、提交 TrainJob、观察 suspended 到 admitted，再用 Volcano 跑同一任务（[第十二章](#十二实践mini-platformsched)）。

### 1. 引擎的需求

训练框架对调度层提出的要求，可以从[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)的需求表里抽出四条，每一条都能对应到一次真实的故障：

| 需求 | 来源 | 不满足时的现象 |
|---|---|---|
| 同时性（all-or-nothing） | torchrun rendezvous 要等齐 WORLD_SIZE 个进程 | 部分 Pod Running、部分 Pending；已起的进程空转直到 rendezvous 超时 |
| 整数、不可压缩的 GPU | 一个 rank 一张（或几张）卡，不能给 0.7 张 | 调度器只会计数，不理解"8 张卡要在同一台机器" |
| 拓扑局部性 | NVLink 域内 / 同机柜 all_reduce 快几倍 | 任务跨机柜后 step time 翻倍，MFU 掉一半，没有任何报错 |
| 可预期的抢占 | 被抢占等于丢掉自上次 checkpoint 以来的进度 | 高优先级任务随时踢掉低优先级任务，后者每次重来都从上一个 checkpoint 开始 |

Table: 引擎的需求

第一条是硬需求，不满足就是死锁。第二、三条是性能需求，不满足任务也能跑，只是慢——而且慢得很隐蔽。第四条是运营需求：抢占本身是合理的，但抢占的粒度、时机和补偿要和 checkpoint 周期配合，否则集群看起来很忙、实际有效计算很少。

除此之外还有一条平台自身的需求：**多租户**。一个团队的任务不能无限占用别人的配额，但别人不用的时候又应该能借；借来的东西要能被收回。这条需求引擎不关心，但它决定了前四条在多团队环境下能否落地。

### 2. K8s 的空缺

kube-scheduler 的调度单元是 Pod。它从队列里取出一个 Pod，跑一遍 PreFilter → Filter → PostFilter → PreScore → Score → Reserve → Permit → PreBind → Bind 的周期，为**这一个** Pod 选一个节点，然后取下一个。它不知道这个 Pod 属于一个 4 个 Pod 的任务，不知道那个任务只有凑齐 4 个才有意义，也不知道其他 3 个 Pod 是否能被放下。这个框架里有两个插件与 GPU 有关：`pkg/scheduler/framework/plugins/noderesources/fit.go` 的 `Fit.Filter` 负责"这个节点上 `nvidia.com/gpu` 够不够"，`pkg/scheduler/framework/plugins/dynamicresources/dynamicresources.go` 的 `DynamicResources.Filter` / `Reserve` / `PreBind` 负责 DRA 的 ResourceClaim 分配。两者都是逐 Pod 的。

上游正在补这一块，叫 Workload-Aware Scheduling（WAS）：`scheduling.k8s.io/v1beta1` 里有 `Workload` 与 `PodGroup` 两个对象，kube-scheduler 可以把一个 `PodGroup` 当成一个整体来调度。v1.38.0 里它能做到的和做不到的是：

- **同时性**：能。`PodGroup` 写 `schedulingPolicy.gang.minCount`，凑不齐就一个都不绑定。由 `GenericWorkload` 控制，Beta，默认关。
- **拓扑**：能写一条硬约束，"整组 Pod 落在某个节点标签的同一个值里"。由 `TopologyAwareWorkloadScheduling` 控制，v1.36 Alpha、v1.38 Beta，默认关。和 Kueue、Volcano 的差别见[第六章第 4 节](#4-kubernetes-原生的-podgroup-拓扑约束)。
- **队列、配额、借用**：没有。`PodGroup` 与 `Workload` 的字段里没有这些概念。

两个 feature gate 都默认关，`scheduling.k8s.io/v1beta1` 这个 API 版本也默认不提供（`pkg/controlplane/instance.go` 的 `betaAPIGroupVersionsDisabledByDefault`），多团队的配额又不在它的范围内，所以生产集群里的 AI 任务调度仍然由下面两条扩展路线承担。

不打开这两个 feature gate 时，原生 K8s 在另外三处也是空的：

- **配额只有 `ResourceQuota`**，它是命名空间级的硬上限，不能表达"保底 16 卡、闲时最多 32 卡、别人要用时还回来"这种弹性语义，也没有排队——超了配额的 Pod 直接被 API server 拒绝，而不是排队等；
- **拓扑只有 node affinity 和 topology spread**，它们是每个 Pod 的偏好，不能表达"这 4 个 Pod 要落在同一个 rack 标签值下，具体哪个 rack 由调度器选"；
- **抢占只看 `PriorityClass` 的数值**，一个高优先级 Pod 可以踢掉任意低优先级 Pod，不会考虑被踢的 Pod 属于一个 gang、踢掉一个等于废掉全部。

### 3. 平台的机制（全局图）

下图和后面几章都建立在四个 K8s 机制上，[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)各用一章讲过：

| 机制 | 在一个训练作业上做什么 | 改的字段 | 详见 |
|---|---|---|---|
| 控制器 | Trainer 把 `TrainJob` 翻成 JobSet（把几组 Job 当成一个整体来建、重启和删除的对象），JobSet 控制器建 Job，Job 控制器建 Pod | 新建的 Pod 的 `spec.nodeName` 为空 | [「K8s 里没有训练作业：CRD 与控制器」](/kubernetes-extension-points-panorama-pod-stop-by-stop.html#三自定义资源crd控制器与-operator-模式) |
| 准入 webhook | Kueue 在作业写进 etcd 之前把它挂起；控制器看到挂起就不建下游的 JobSet、Job 和 Pod | 作业的 `spec.suspend: true` | [「一提交就开跑：准入 webhook 与准入策略」](/kubernetes-extension-points-panorama-pod-stop-by-stop.html#四准入在对象存进去之前改写或拒绝) |
| 调度器 | 只处理 `spec.schedulerName` 指向自己、`nodeName` 还空着的 Pod；选好节点后在 Bind 一步把节点名写进去，这一步就是"绑定" | Pod 的 `spec.schedulerName`<br/>Pod 的 `spec.nodeName` | [「4 个 Pod 只调上 3 个：调度框架与第二调度器」](/kubernetes-extension-points-panorama-pod-stop-by-stop.html#五调度器调度框架第二调度器与调度前排队) |
| kubelet | 每台节点上的 kubelet 只管 `nodeName` 是本机的 Pod：看到一个就分 GPU、挂卷、建容器 | Pod 的 `status.phase` 从 `Pending` 到 `Running` | [「卡在 ContainerCreating：kubelet、CRI 与 CNI、CSI、CDI」](/kubernetes-extension-points-panorama-pod-stop-by-stop.html#七kubelet-与节点接口cricnicsicdi) |

Table: 调度这一层用到的四个 K8s 机制

![Kueue 路线与 Volcano 路线：同一个作业在控制面里先后经过谁](/img/in-post/ai-job-scheduling-gang-queue-topology-two-routes.svg)

**说明**：

- 图里是开头那个作业：4 个 Pod，每个 8 卡。一个作业只走其中一条路线，编号是它在那条路线上经过的顺序。
- 红色虚线是 Pod 被创建的时刻。Kueue 路线上它在准入之后，排队期间控制面里只有 `Workload`；Volcano 路线上 vcjob 的 Pod 在 `PodGroup` 变成 `Inqueue` 之后才建；`TrainJob` 的 Pod 不等 `Inqueue`，一提交就建出来。两种 Pod 在 allocate 凑齐之前都一个不绑定。
- 做 Bind 的组件不同：Kueue 路线仍是 kube-scheduler 逐个绑定，Kueue 只保证配额放得下 32 卡，不保证有 4 台整机；Volcano 路线由 volcano-scheduler 在快照里凑齐 4 个再一次绑定。

Kueue 不碰 Pod 的节点选择，它只决定"这个任务现在能不能开始"。排队期间作业的 `suspend` 是 `true`，控制器不建 Pod；准入后 Kueue 把它改成 `false`，JobSet、Job、Pod 依次建出来，再由 kube-scheduler（或 Pod 的 `schedulerName` 指定的别的调度器）逐个绑定。Volcano 自己就是调度器：Pod 写着 `schedulerName: volcano`，建出来以后 `nodeName` 一直空着，直到 Volcano 把这一组 Pod 当作整体做 allocate，凑齐 `minMember` 才把它们的 `nodeName` 一起写进去，凑不齐就一个也不写。两者的差别不在功能多少，而在**介入的时机**：Kueue 拦在 Pod 存在之前（`suspend`），Volcano 拦在 `nodeName` 写入之前（vcjob 还多一道：`PodGroup` 没到 `Inqueue` 就不建 Pod）。

在两条路线之上是任务的表达层：Kubeflow Trainer 的 `TrainJob` 把 `torchrun` 的参数翻译成 JobSet，并按 `TrainingRuntime` 里的 `podGroupPolicy` 生成 Volcano 的 PodGroup 或让 Kueue 接管；KubeRay 的 `RayJob` / `RayCluster` 对 [Ray](/ray-actors-placement-groups-and-kuberay.html) 做同样的事。Slurm 作为对照贯穿全文：gang、partition、backfill、GRES 和拓扑在它那里都是内建的，K8s 生态里这些能力分散在几个组件里。

### 4. 一个作业排队时，控制面里住着什么

训练作业和在线服务最大的差别是：它**在拿到卡之前就已经存在很久了**。这段时间它不占 GPU，但在控制面里是一串对象。把这些对象按寿命排一遍，调度这一层的排障顺序就出来了。

![一个作业排队时控制面里的对象：Kueue 与 Volcano 两条路线各靠哪个字段互相指](/img/in-post/ai-job-scheduling-gang-queue-topology-control-plane-objects.svg)

**说明**：

- 灰底是管理员建的长期对象，白底随作业生灭；箭头旁的小字是承载这条引用的字段。
- Kueue 路线上，作业到配额要过三跳：`queue-name` 标签（完整键是 `kueue.x-k8s.io/queue-name`）→ `LocalQueue` → `ClusterQueue`。`cohort` 不是一个必须创建的对象，两个 `ClusterQueue` 写同一个 `cohortName` 就在一组。
- Volcano 路线只有两跳：`PodGroup` → `Queue`。Pod 靠 `scheduling.k8s.io/group-name` 注解认自己的 `PodGroup`。
- 各对象谁创建、住在哪、活多久见下表。

| 对象 | 谁创建 | 住在哪里 | 活多久 |
|---|---|---|---|
| `ClusterQueue` / `LocalQueue` / `ResourceFlavor` / `Cohort` | 平台管理员 | etcd | 长期——它们是策略不是状态，改一次影响之后所有作业 |
| `PriorityClass`、节点的拓扑标签 | 管理员 / NFD | etcd、节点对象 | 长期；TAS 与 HyperNode 都只认标签 |
| `Workload` | Kueue 控制器，作业一创建就有 | etcd | 从创建到 `Finished`；**suspended 期间它是这个作业唯一的存在形式**，那时还没有 Pod |
| `PodGroup`（Volcano 路线） | 作业的控制器 | etcd | 作业期；没 ready 时由 gang 插件在它上面打 `Unschedulable` condition |
| JobSet → Job → Pod 三层对象 | Kubeflow Trainer | etcd | 作业期；一个 `TrainJob` 背后是三层 |
| cohort 里的借出与借入 | Kueue 的每次准入与释放 | 调度器缓存，从 ClusterQueue 的 status 读得到 | 随别人的准入与结束实时加减 |
| `TopologyAssignment`（TAS 选定的域与节点） | flavorassigner，在准入那一刻 | Workload 的 status | 作业期——但它是**准入时算出的一张快照** |
| `waitForPodsReady` 的计时器 | Kueue | 控制器内存 | 从准入到超时；超时就驱逐 Workload、重新排队 |
| rendezvous 的 c10d TCP store | rank 0 的进程 | `MASTER_ADDR` 那个 Pod 的内存 | 一次 rendezvous；任一 Pod 重建就要重来 |
| Volcano 的 `Session` | 调度器，每周期一个（默认 1 秒） | 调度器内存 | **一个周期**：开 session → 快照集群 → 跑 action（凑齐一个 Job 就提交它的绑定） → 丢弃 |
| 抢占与回收的受害者决定 | 一次 action 之内 | 同上 | 一个调度周期 |

Table: 一个作业排队到跑起来，控制面里先后出现的对象

**说明**：

**1、排队的作业不占卡，但占着一串对象。**Kueue 路线的顺序是 `Workload` → JobSet / Job → Pod，Volcano 路线是 `PodGroup` → Pod。Kueue 管的作业和 vcjob 在排队时都还没有 Pod；`TrainJob` 走 Volcano 时 Pod 已经建出来，一直 Pending。所以这一层的排障要**从排队对象读起**：Kueue 看 Workload 的 conditions（`WaitingForQuota`、`NoMatchingFlavor`、`ExceedsMaxQuota`、`TopologyPlacementFailed`……），Volcano 看 PodGroup 的 Phase 和事件，而不是从 `kubectl describe pod` 读起。

**2、最短的两行寿命是一秒。**Volcano 的 Session 和它里面做出的抢占决定，每个周期重新来过：重新快照、重新排序、重新决定。调度是一个**无记忆**的循环，"上一秒能调上、这一秒不行"不是 bug 而是模型。要让行为稳定，只能靠写进对象里的约束（gang 的 `minMember`、TAS 的注解、优先级），不能指望调度器记得上次。

**3、拓扑保证是准入时的保证，不是运行时的保证。**`TopologyAssignment` 在准入那一刻按当时的空闲容量算出，而作业要跑几个小时。中间旁边的机器被别的作业占满、同一条链路变挤，都不会触发重算。唯一的例外是作业自己占着的节点坏了：Kueue 会在同样的约束下换一个节点，换不到就驱逐整个作业、重新排队（见[第六章第 2 节](#2-kueue-的-tas)）。所以拓扑感知解决的是"别一开始就散开"，不解决"跑着跑着邻居变了"。

**4、配额的借用是表里唯一一个寿命跨作业的运行时数。**它在 cohort 这个集合里随别人的准入与结束实时加减，所以一个队列的"可用额度"不是一个静态数字——同一个作业先后提交两次，可以一次准入、一次等待，而队列的配置一个字都没改。

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 为什么会死锁 | 逐 Pod 调度的时序<br/>gang 的定义与 minMember<br/>为什么必须在调度器层面做 |
| 三 | Volcano | 对象模型 Job → PodGroup → Queue<br/>Session 与 action/plugin 流水线<br/>gang 插件<br/>capability/deserved/guarantee |
| 四 | Kueue | Workload → LocalQueue → ClusterQueue<br/>ResourceFlavor<br/>cohort 借用与 lendingLimit<br/>suspend<br/>抢占策略<br/>AdmissionCheck |
| 五 | 两种哲学 | 对比表<br/>选型<br/>能否叠加 |
| 六 | 拓扑感知 | 为什么<br/>Kueue TAS 的 Topology 与三个注解<br/>Volcano 的 HyperNode 与 tier<br/>原生 PodGroup 的拓扑约束<br/>标签从哪里来 |
| 七 | 抢占与 checkpoint | 抢占的代价模型<br/>PriorityClass / WorkloadPriorityClass / Queue priority 的交互<br/>配置建议 |
| 八 | Kubeflow Trainer | TrainJob / TrainingRuntime / JobSet<br/>torch 插件注入的 `PET_*`<br/>rendezvous 如何落地<br/>与 Volcano / Kueue 的对接 |
| 九 | Slurm 与 Ray | sbatch / partition / GRES / backfill<br/>Slinky 的 slurm-operator 与 slurm-bridge<br/>Ray placement group 与 KubeRay 的两层自动扩缩 |
| 十 | 回答核心问题 | 借用 / 抢占 / 等待 × Volcano / Kueue / Slurm 的行为与配置项 |
| 十一 | 代价与边界 | 四栏表；每个机制引入的新问题 |
| 十二 | 实践 | mini-platform/sched/：Kueue 两队列 cohort、TrainJob、Volcano Job、从 suspended 到 admitted |
| 十三 | 小结 | 要点、源码位置 |
| 十四 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、为什么逐 Pod 调度会死锁

### 1. 一条时间线

还是开头那个故障：集群 12 台机器，每台 8 张卡，共 96 张；此前已有别的任务占了 56 张，剩 40 张：3 台完全空闲（24 张），另外 8 台各剩 2 张（16 张），最后 1 台已满。任务 J 要 4 个 Pod，每个 Pod 8 张卡（每节点一个 Pod，Pod 里 `torchrun` 起 8 个进程）；每个 Pod 因此只能落在完全空闲的机器上。

- **t0   J 的 4 个 Pod 同时进入调度队列（Job 的 parallelism=4，或 JobSet 展开）**
- **t1   kube-scheduler 逐个处理：Pod-0 → node-A（剩 0 卡）……Pod-2 → node-C**
  - 三台空机器每台只能放 1 个 8 卡 Pod → 3 个 Pod 绑定成功
- **t2   Pod-3：Filter 阶段 12 个节点全部 Insufficient nvidia.com/gpu → Unschedulable，进 backoff 队列**
  - J 只差这 1 个 Pod，它一直 Pending
- **t3   Pod-0..2 的容器启动，torchrun 进入 rendezvous，等 WORLD_SIZE=4×8 个进程**
  - 它们占着 24 张卡，GPU 利用率 0%
- **t4   另一任务 K（4 个 Pod × 2 卡）提交。它本可以用那 8 台各剩 2 张卡的机器中的 4 台——仍然可以，K 跑起来了**
  - 但如果 K 需要的是 3 台空机器中的任意一台（比如 1 个 8 卡 Pod），它也 Pending：那些机器被 J 的 Pod 占了
- **t5   rendezvous 超时（torchrun 默认约 15 分钟）→ Pod-0..2 退出 → Job 按 backoffLimit 重建它们**
  - 重建的 Pod 再次抢到 3 台空机器 → 回到 t1，K 类任务继续等不到整机
  - 每轮有 3 个 Pod 失败，超过 `backoffLimit`（默认 6）后 Job 变成 Failed：J 占了几轮卡，一步也没训练

注意 t1 到 t3 之间没有任何"错误"：每一个 Pod 的调度决定在它自己的视角里都是正确的。问题在于调度器没有一个视角能看到"这 4 个 Pod 是一个东西，3 个成功等于 0 个成功"。

t3 时刻，逐 Pod 调度与 gang 调度的差别不在于"放了几个 Pod"，而在于**那 3 台空机器最终归谁**：

![逐 Pod 调度与 gang 调度在 t3 时刻的对照](/img/in-post/ai-job-scheduling-gang-queue-topology-t3-per-pod-vs-gang.svg)

如果情况更糟一点——两个 32 卡任务 J1、J2 同时提交，交替抢走了那 3 台空机器（J1 两台、J2 一台）——两个任务各占一部分卡，谁也凑不齐，谁也不会退让，这就是经典的资源死锁。J1、J2 占着的 24 张卡有效利用率是 0。

### 2. gang scheduling 的定义

gang scheduling 的定义是：**一组 Pod 要么全部（或至少 `minMember` 个）被调度，要么一个都不调度**。它有三个推论：

- 调度决定是**对整组做的**：调度器需要先在"模拟"里为所有成员找到位置，确认可行后再一次性提交绑定；找不到就全部放弃，不留下任何部分绑定；
- 需要一个**表达"组"的对象**：原生 Pod 上没有这个信息，所以 Volcano 有 `PodGroup`、Kueue 有 `Workload.spec.podSets`、K8s 的 WAS 有 `scheduling.k8s.io/v1beta1` 的 `PodGroup`；
- 需要一个**阈值**：不是所有任务都要求 100% 成员。`minMember` 让弹性训练（比如 torchrun 的 `--nnodes=2:4`）表达"最少 2 个节点就能开始"。

`minMember` 在 Volcano 里是 `PodGroupSpec.MinMember`（`volcano staging/src/volcano.sh/apis/pkg/apis/scheduling/v1beta1/types.go`），字段注释就是这个定义："if there's not enough resources to start all tasks, the scheduler will not start anyone"。同一个 struct 里还有更细的 `MinTaskMember`（每个 task 角色的最少数目，比如 master 1 + worker 至少 3）和 `SubGroupPolicy`（把一个 PodGroup 再分成若干子组，每个子组内部要求同时性和拓扑一致，`MinSubGroups` 是子组级别的 gang 阈值）。

> [!NOTE] Java 经验参照：排队交给线程池就行
>
> 后端的任务队列模型：任务进队列，空闲 worker 取一个执行，取谁都一样。训练作业要的是"同时占住 4 台机器"，取 3 台不是进度 3/4，是**负收益**——那 3 台占着卡什么都不做，还把别人挡在外面。
>
> 这个语义 Java 里其实有：`Semaphore.acquire(32)` 就是全有或全无的，拿不满一个都不拿。真正的错配在于**谁来喊这一嗓子**。原生 Kubernetes 相当于让 4 个线程各自 `acquire(8)`，没有任何一处知道它们属于同一件事；要改成一次 `acquire(32)`，就得先有一个表达"这 4 个 Pod 是一组"的对象（`PodGroup` / `Workload.spec.podSets`），再有一个认这个对象的调度器。所以这一节的结论不是"K8s 少了个功能"，而是"K8s 少了个名词"。

### 3. 为什么必须在调度器层面实现

一个自然的想法是：让应用自己重试——起不齐就退出，Job 重建，总有一次能凑齐。开头的时间线已经说明这条路走不通：重试只是把死锁变成活锁，占着资源等的时间没有减少，反而多了反复拉镜像、反复初始化的开销。更根本的原因是**调度器是唯一同时看到所有待调度 Pod 和所有节点空闲资源的地方**。应用只能看到自己；任何在应用层做的"等一等再重试"都不知道该等多久、也不知道自己是否应该先退让。

另一个想法是在 admission 层做：Pod 创建之前先检查"集群剩余资源够不够整个任务"，够了才放行。这正是 Kueue 的思路，它能防止"配额上放不下"的任务进入集群。但它防不住"配额上够、节点上因为碎片放不下"的情况——Kueue 用 `waitForPodsReady`（第四章）和 Topology-Aware Scheduling（第六章）补这一块。

## 三、Volcano：一个更懂批处理的调度器

### 1. 对象模型

Volcano 有三个核心对象，分属两个 API 组：

| API 组 | 对象 | 内容 |
|---|---|---|
| `batch.volcano.sh/v1alpha1` | Job | 用户写的东西：tasks[]（每个 task 一个 PodTemplate + replicas）、minAvailable、queue、plugins |
| `scheduling.volcano.sh/v1beta1` | PodGroup | 调度器看的东西：minMember、minResources、queue、priorityClassName、networkTopology、subGroupPolicy |
| `scheduling.volcano.sh/v1beta1` | Queue | 多租户的东西：weight、capability、deserved、guarantee、reclaimable、priority、parent |

Table: Volcano 的三个核心对象

`Job` 是给用户的：`JobSpec.Tasks` 是一组 `TaskSpec`，每个有 `Name`、`Replicas`、`Template`（`v1.PodTemplateSpec`）、可选的 `MinAvailable`；`JobSpec.MinAvailable` 是整个 Job 的 gang 阈值；`JobSpec.Queue` 指定队列；`JobSpec.Plugins` 是一个 `map[string][]string`，键是插件名——`ssh`、`env`、`svc`、`pytorch` 等（`volcano pkg/controllers/job/plugins/factory.go` 的 `RegisterPluginBuilder`）。`JobSpec.Policies` 是生命周期策略，比如"某个 task 完成就把整个 Job 标为完成"。这些都在 `volcano staging/src/volcano.sh/apis/pkg/apis/batch/v1alpha1/job.go`。

Job controller（`volcano pkg/controllers/job/job_controller_actions.go` 的 `createOrUpdatePodGroup`）为每个 Job 创建一个 `PodGroup`（名字是 `<job 名>-<job UID>`，`generateRelatedPodGroupName`），把 `minAvailable` 写进 `minMember`、把凑齐 `minAvailable` 个 Pod 所需的资源写进 `minResources`（`calcPGMinResources`）、把 `queue` 抄过去；每个 Pod 打上 `scheduling.k8s.io/group-name` 注解（`scheduling/v1beta1/labels.go` 的 `KubeGroupNameAnnotationKey`）指向它的 PodGroup。**Job controller 只在 PodGroup 离开 `Pending` 阶段之后才创建 Pod**（`job_controller_actions.go` 里对 `pg.Status.Phase != PodGroupPending` 的判断），所以 vcjob 排队时还没有 Pod，效果和 Kueue 的 `suspend` 相同。这是 Job controller 的行为，不是调度器的：Trainer 自己建 PodGroup 时不等 `Inqueue`，Pod 会先建出来再排队。

不用 Volcano `Job` 也可以用 Volcano 调度器：任何 Pod 只要 `schedulerName: volcano` 并带上 `scheduling.k8s.io/group-name` 注解，就会被当作某个 PodGroup 的成员；没有注解的 Pod 由 `volcano pkg/controllers/podgroup/pg_controller_handler.go` 自动创建一个单成员 PodGroup。Kubeflow Trainer 和 KubeRay 都走这条路——它们自己创建 PodGroup，不用 vcjob。

`PodGroupStatus.Phase` 有五个值：`Pending`（还没被队列接受）、`Inqueue`（配额上放得下，controller 可以创建 Pod 了）、`Running`（`minMember` 个 Pod 在跑）、`Unknown`（部分在跑、部分调不上——这就是第二章的死锁状态，Volcano 会把它显式标出来）、`Completed`。每次迁移由不同的组件驱动，排障时先看 Phase 就能知道该去查哪一层：

```mermaid
%% 图：PodGroup 的五个 Phase：Pending 卡住看队列配额和集群剩余资源，Inqueue 卡住看节点资源，Unknown 是部分运行的僵尸态
flowchart TB
    Create["<b>创建</b><br/>• Job controller 建 PodGroup"] --> Pending["<b>Pending</b><br/>• 队列还没接受"]
    Pending -->|"enqueue action：JobEnqueueable<br/>队列配额和集群剩余资源<br/>都放得下 minResources"| Inqueue["<b>Inqueue</b><br/>• 配额已占<br/>• vcjob 此时才创建 Pod"]
    Inqueue -->|"allocate 模拟分配不足 minMember<br/>Discard，写 Unschedulable condition"| Inqueue
    Inqueue -->|"allocate 凑齐 ≥ minMember<br/>Statement.Commit 一次性绑定"| Running["<b>Running</b><br/>• ≥ minMember 个 Pod 在跑"]
    Running -->|"部分 Pod 失败 / 被 task 级抢占<br/>运行数掉到 minMember 以下"| Unknown["<b>Unknown</b><br/>• 部分运行、部分调不上<br/>• 僵尸态"]
    Unknown -->|"重建的 Pod 再次被分配"| Running
    Running -->|"gangpreempt / gangreclaim<br/>整组驱逐"| Pending
    Running -->|"policies 触发或全部 task 退出"| Completed["<b>Completed</b><br/>• 不再调度"]
    classDef bad fill:#fde2e2,stroke:#c0392b;
    classDef ok fill:#e3f5e1,stroke:#2e7d32;
    classDef wait fill:#fff4d6,stroke:#b7791f;
    class Unknown bad;
    class Running,Completed ok;
    class Pending,Inqueue wait;
```

`Pending` 卡住是队列配额不够（看 Queue 的 `capability` / `deserved`），或集群剩余资源放不下 `minResources`（`overcommit` 插件拒绝入队），两种原因都写在 PodGroup 的事件里；`Inqueue` 卡住是节点资源或拓扑问题（看 PodGroup 的 `Unschedulable` condition）；`Unknown` 是第二章那种部分运行的僵尸状态，Volcano 不会自动解开它——要靠 Job 的 `policies` 重建或人工干预。

### 2. Session 与 action / plugin 流水线

Volcano 调度器不是事件驱动的，而是**周期性**的：每个周期（默认 1 秒）打开一个 `Session`，对集群做一次快照，然后按配置顺序执行一串 action，每个 action 在执行时调用各 plugin 注册的回调函数来做决定。绑定在 `allocate` 里逐个 Job 提交：凑齐一个就提交一个。全部 action 跑完后关闭 Session。

Helm chart 的默认配置（`volcano installer/helm/chart/volcano/config/volcano-scheduler.conf`）：

```yaml title="volcano-scheduler.conf 的默认配置"
actions: "enqueue, allocate, backfill"
tiers:
- plugins:
  - name: priority
  - name: gang
    enablePreemptable: false
  - name: conformance
- plugins:
  - name: overcommit
  - name: drf
    enablePreemptable: false
  - name: predicates
  - name: proportion
  - name: nodeorder
  - name: binpack
```

action 是"做什么"，`volcano pkg/scheduler/actions/` 下每个目录一个：

| action | 做什么 |
|---|---|
| `enqueue` | 把 PodGroup 从 Pending 变成 Inqueue：问 plugin 的 `JobEnqueueable`（配额上放不放得下 `minResources`） |
| `allocate` | 核心：按 `QueueOrderFn` 选队列 → `JobOrderFn` 选 Job → `TaskOrderFn` 选 task → `PredicateFn` 过滤节点 → `NodeOrderFn` 打分<br/>在 `Statement` 里逐个模拟分配一个 Job 的 task，`JobReady` 就 `Commit`；没 ready 但 `JobPipelined` 的留到 Session 结束、不提交；两者都不满足才 `Discard` |
| `preempt` | 同队列内，高优先级的饥饿 Job 抢占低优先级 Job 的 task（`JobStarving` / `Preemptable` 回调） |
| `reclaim` | 跨队列，把借出去的资源收回来：受害者队列必须 `reclaimable`，且它超出了 `deserved` |
| `backfill` | 把没有资源请求（BestEffort）的 task 塞进剩余空隙 |
| `gangpreempt` / `gangreclaim` | 以整个 Job 为受害者单位的抢占/回收，解决下面要说的"gang 不能被部分驱逐" |
| `shuffle` | 周期性重排已运行的 task（配合 rescheduling 插件） |

Table: Volcano 的 action 列表

plugin 是"按什么规则"，`volcano pkg/scheduler/plugins/` 下每个目录一个，通过在 `OnSessionOpen` 里向 Session 注册回调来参与决定。tiers 是优先级层：第一层的 plugin 先表态，有明确结论就不再问第二层。

`allocate` 的骨架在 `volcano pkg/scheduler/actions/allocate/allocate.go` 的 `Action.Execute` 注释里写得很清楚（"1. pick a queue … 5. use ssn.NodeOrderFn to judge the best node"）。关键的 gang 语义在 `allocateResourcesForTasks`：它为 Job 新建一个 `framework.Statement`（`volcano pkg/scheduler/framework/statement.go`），逐个 task 调用 `Statement.Allocate`（在快照上扣资源、记录操作但不真正绑定），每放下一个 task 就检查一次 ready，达到就停；有 task 过滤后没有节点、缺它已凑不够时也停（`NeedContinueAllocating`，`minMember` 等于全部 task 数时第一次失败就停）。循环结束后有三个出口：`ssn.JobReady(job)` 满足就由调用者 `allocateResources` 执行 `Statement.Commit`（真正发出绑定，没处理完的 task 随 Job 放回队列）；没 ready 但 `ssn.JobPipelined(job)` 满足，Statement 既不提交也不回滚，预占只在本 Session 内有效；两者都不满足就 `Statement.Discard`（回滚快照，什么都没发生）。这就是 gang 的实现：**模拟分配 + 整组达到阈值才提交**。`JobReady` 与 `JobPipelined` 的区别是，pipelined 允许 task 排到正在释放资源的节点上等（`Statement.Pipeline`），为 preempt/reclaim 之后的分配留位置。

![Session 快照、Statement 与 SchedulerCache 在 Allocate、Commit、Discard 前后的内容](/img/in-post/ai-job-scheduling-statement-states.svg)

**说明**：

- A 到 C 是第二章那 3 台空机器，p0 到 p2 各要 8 卡，格子里的数字是空闲卡数；③ 是一个 3 节点任务（`minMember` = 3），④ 是第二章的任务 J（`minMember` = 4），第 4 个 task 没有节点可放；
- ② 只改 Session 里的节点与 task，外加 `operations` 里的 3 条记录，图中 `SchedulerCache` 的字段没有变化；
- ③ 逐条取出记录调 `AddBindTask`：`SchedulerCache` 的节点扣资源，task 进 `BindFlowChannel` 等待绑定；
- ④ 从最后一条往前撤销，图中 Session 的字段回到 ① 的值，`SchedulerCache` 的字段始终没有变化。

```mermaid
%% 图：allocate action 的骨架：选队列、选 Job，逐 task 过滤打分，在 Session 快照上 Allocate / Pipeline，凑齐 minMember 才 Commit
flowchart TB
    Pick["<b>选 Job</b><br/>• QueueOrderFn 选队列<br/>• JobOrderFn 选 Job"] --> NewStmt["<b>为该 Job 新建 Statement</b><br/>• 在 Session 快照上操作<br/>• 不碰 API server"]
    NewStmt --> NextTask["<b>取下一个 task</b><br/>• TaskOrderFn 排序"]
    NextTask --> Pred["<b>选节点</b><br/>• PredicateFn 过滤<br/>• NodeOrderFn 打分"]
    Pred --> HasNode{"有可用节点？"}
    HasNode -->|"是"| Alloc["<b>Statement.Allocate</b><br/>• 快照上扣资源<br/>• 记一笔操作"]
    HasNode -->|"否，但有节点正在释放"| Pipe["<b>Statement.Pipeline</b><br/>• 记为 pipelined<br/>• 等资源释放"]
    HasNode -->|"否"| Skip["<b>跳过</b><br/>• 该 task 本轮无处可放"]
    Alloc --> More{"还没 ready、<br/>还有 task<br/>且仍可能凑够？"}
    Pipe --> More
    Skip --> More
    More -->|"是"| NextTask
    More -->|"否"| Ready{"ssn.JobReady(job)？<br/>已分配数 ≥ minMember<br/>且各 task / subGroup 达阈值"}
    Ready -->|"是"| Commit["<b>Statement.Commit</b><br/>• 一次性发出全部绑定"]
    Ready -->|"否"| Piped{"ssn.JobPipelined(job)？<br/>算上 pipelined 的 task"}
    Piped -->|"是"| Hold["<b>保留 Statement</b><br/>• 不提交<br/>• 只在本 Session 内占位"]
    Piped -->|"否"| Discard["<b>Statement.Discard</b><br/>• 回滚快照<br/>• 集群状态如同什么都没发生"]
    Commit --> Next["<b>下一个 Job</b><br/>• 回到选 Job"]
    Hold --> Next
    Discard --> Next
    classDef good fill:#e3f5e1,stroke:#2e7d32;
    classDef bad fill:#fde2e2,stroke:#c0392b;
    classDef sim fill:#eef3fb,stroke:#3b6ea5;
    class Commit good;
    class Discard bad;
    class NewStmt,Alloc,Pipe,Hold sim;
```

图里蓝色的几步都发生在快照上：直到 `Commit` 之前，API server 没有收到任何 Bind 请求，被 `Discard` 的 Job 也不给其他 Job 留下"预占"——这和 kube-scheduler 每处理完一个 Pod 就 Bind 的做法是根本差别，也是第二章那种"3 个成功等于 0 个成功"在 Volcano 里不会出现的原因。

### 3. gang 插件做了什么

`volcano pkg/scheduler/plugins/gang/gang.go` 的 `gangPlugin.OnSessionOpen` 注册的回调主要是下面六类（另有对应的 SubJob 版本，以及给 gangpreempt / gangreclaim 用的 `UnifiedEvictableFn`）：

| 回调 | 作用 |
|---|---|
| `JobValidFn` | Job 的有效 task 数 < MinAvailable → 不合法，直接跳过（Reason: NotEnoughTasks / NotEnoughPodsOfTask） |
| `JobReadyFn` | CheckTaskReady && CheckSubJobReady && IsReady：已分配数 ≥ minMember（且每个 task/subGroup 达到各自阈值） |
| `JobPipelinedFn` | 同上，但把 pipelined 的 task 也算上 |
| `JobOrderFn` | 没 ready 的 Job 排在已 ready 的前面——优先把差一点的凑齐，而不是给已经在跑的加 Pod |
| `JobStarvingFn` | Job 还没到 MinAvailable → 饥饿，有资格发起抢占 |
| `PreemptableFn / ReclaimableFn` | 受害者选择：一个 Job 只有在 ReadyTaskNum > MinAvailable 时，多出来的 task 才能被抢/被收 |

Table: gangPlugin 注册的六类回调

最后一条的意思是：**gang 插件不允许把一个正在跑的 Job 打到 `minMember` 以下**——因为那样它就废了，抢走的资源等于白抢，还多了一个占着剩余资源空转的僵尸。推论是一个 `minAvailable == replicas` 的训练任务，在 task 级的 `preempt` / `reclaim` 里**永远不会成为受害者**。这是设计使然，但也意味着默认配置下"高优先级任务抢占低优先级训练任务"根本不会发生——除非用 `gangpreempt` / `gangreclaim` action，它们以整个 Job（"whole-bundle"，`volcano pkg/scheduler/actions/gangreclaim/gangreclaim.go` 的 `AllowWholeBundleKey`）为受害者单位，一次驱逐整组。第七章会回到这个取舍。

`OnSessionClose` 里 gang 插件还负责把没 ready 的 Job 的 PodGroup 打上 `Unschedulable` condition，消息形如 `X/Y tasks in gang unschedulable: pod group is not ready, Z Pending, ...`——这是排障时最先该看的一行。

> [!NOTE] Java 经验参照：加了优先级就能插队
>
> `PriorityBlockingQueue` 的语义很干净：高优先级任务一来就排到队头，下一个空出来的 worker 就取它，等待时间上界等于当前最长的那个任务。GPU 调度里这条经验在两处落空。
>
> 第一，worker 不会"空出来"。要让一个 32 卡的高优作业现在就跑，得先杀掉正在跑的低优作业，而杀掉的代价是它上次 checkpoint 之后的全部进度——所以优先级在这里不是"谁先被取走"，是"谁有资格发起一次有代价的抢占"。第二，默认配置下这件事根本不会发生：gang 插件不允许把一个正在跑的 Job 打到 `minMember` 以下，而训练作业通常 `minAvailable == replicas`，于是它在 task 级的 `preempt` / `reclaim` 里永远不会被选为受害者。把优先级配上去却发现高优作业照样等着，多半就是撞上了这一条。

### 4. Queue 的三个配额语义

`QueueSpec`（`scheduling/v1beta1/types.go`）里有三个配额字段（`capability`、`deserved` 是 `v1.ResourceList`，`guarantee` 是包着一层 `resource` 的 `Guarantee`），`volcano docs/design/capacity-scheduling.md` 给出了它们的定义：

- **capability**：上限。任何时候队列里的总用量不能超过它。不设 = 不限
- **deserved**：应得。这部分资源"可以借给别的队列，也可以收回来"——它是 reclaim 的基准线
- **guarantee**：保底。这部分资源即使队列空着也不借出去，永远留着

三者的关系是 `guarantee ≤ deserved ≤ capability`。用[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)的两团队场景解释：A、B 各 `deserved: 16` 卡。B 空闲时 A 可以用到 `capability`（设为 32 就能跑那个 32 卡任务）；B 提交任务时，`reclaim` action 会发现 A 的用量超过了 `deserved`，从 A 手里收回超出的部分——但只收 `deserved` 以外的，A 的 16 卡是它的。如果 A 还设了 `guarantee: 8`，那么即使 A 一个任务都没有，B 也最多用到 `32 - 8 = 24` 卡。

在队列 A 的用量数轴上，三个字段是三条刻度线，每一段的"归属"不同（Kueue 的对应字段一并标出，第四章会展开）：

![队列 A 的用量数轴：guarantee / deserved / capability](/img/in-post/ai-job-scheduling-gang-queue-topology-queue-quota-number-line.svg)

| 区间 | 含义 |
|---|---|
| 0–8 | A 空闲时也不借给别人；B 最多能用到 32-8=24 |
| 8–16 | A 没用时 B 可以借走；A 要用时 `reclaim` 把它收回（B 是受害者） |
| 16–32 | A 从别人那里借来的；别人要用时 `reclaim` 从 A 手里收回（A 是受害者） |
| >32 | `enqueue` 拒绝：`minResources` 超过 `realCapability`，PodGroup 停在 Pending |

Table: 队列 A 用量各区间的归属

这三个字段由 `capacity` 插件解释（`volcano pkg/scheduler/plugins/capacity/capacity.go` 的 `buildQueueAttrs`：读 `Spec.Deserved`、`Spec.Capability`、`Spec.Guarantee.Resource`，算出 `realCapability = (总资源 - 所有队列 guarantee 之和) + 本队列 guarantee`，再和 `capability` 取小）。`capacity` 是推荐的插件；默认配置里用的是 `proportion`，它按 `weight` 比例算 deserved 而不是让管理员按资源类型写数字——异构集群（A100 和 V100 混跑）里 weight 一个数字无法表达"A100 上 1:3、V100 上 1:1"，`capacity` 按资源类型写数字解决的就是这个问题（设计文档开头就是这个例子）。两者不能同时启用。

`QueueSpec.Reclaimable`（默认 `true`，`volcano pkg/scheduler/api/queue_info.go` 的 `QueueInfo.Reclaimable`）决定这个队列借出去的资源能不能被收回；`QueueSpec.Priority` 决定队列之间的调度顺序和回收顺序（"Higher values are prioritized for scheduling and considered later during reclamation"）；`QueueSpec.Parent` 支持层级队列（`docs/design/hierarchical-queue-on-capacity-plugin.md`）；`QueueSpec.DequeueStrategy` 的 `fifo` / `traverse`（默认）决定队头 Job 调不上时是阻塞还是跳过——和 Kueue 的 `StrictFIFO` / `BestEffortFIFO` 一一对应。

其他常用 plugin：

- `priority`：按 `PriorityClass` 排 Job 和 task；
- `drf`：按 dominant resource fairness 排 Job（多资源维度下的公平）；
- `binpack`：给节点打分时偏好"已经装得比较满"的节点，参数 `binpack.weight`、`binpack.resources`（`volcano pkg/scheduler/plugins/binpack/binpack.go`）——对 GPU 集群非常重要，它减少了第二章那种"每台机器剩两张卡"的碎片；
- `predicates` 与 `nodeorder`：复用 kube-scheduler 的 Filter / Score 逻辑；
- `sla`：给等待过久的 Job 加权；
- `numaaware`：处理 NUMA 拓扑；
- `network-topology-aware`：第六章的主角。

## 四、Kueue：调度器之前的配额闸门

### 1. 设计前提

Kueue 的出发点和 Volcano 相反：**不替换调度器，不碰 Pod 的节点选择，只回答"这个任务现在能不能开始"**。它假设集群上已经有 kube-scheduler（或任何调度器）负责把 Pod 放到节点上，自己只管准入。这样做的代价是它看不到节点碎片（后面会讲怎么补），好处是它可以和任何 Job 类型、任何调度器组合，而且对 Job 的干预只有一个字段：`suspend`。

`suspend` 是 `batch/v1` Job 自带的字段：`suspend: true` 的 Job 不创建 Pod。Kueue 给每一种支持的 Job 类型（`kueue pkg/controller/jobs/` 下一个目录一种：`job`、`jobset`、`trainjob`、`rayjob`、`raycluster`、`leaderworkerset`、`pod`、`deployment`、`statefulset`、`mpijob`、`appwrapper` 等）实现了 `jobframework.GenericJob` 接口（`kueue pkg/controller/jobframework/interface.go`），接口里最重要的四个方法是 `IsSuspended` / `Suspend` / `RunWithPodSetsInfo`（注入 nodeSelector 等并解除 suspend）/ `PodSets`。对 TrainJob 来说，`kueue pkg/controller/jobs/trainjob/trainjob_controller.go` 里 `TrainJob.IsSuspended` 读的就是 `trainJob.Spec.Suspend`。

流程：用户创建一个带 `kueue.x-k8s.io/queue-name` 标签（`kueue pkg/controller/constants/constants.go` 的 `QueueLabel`）的 Job → Kueue 的 webhook 把它的 `suspend` 置为 `true` → `JobReconciler.ReconcileGenericJob` 为它创建一个 `Workload` 对象 → Kueue 调度器把 Workload 排进队列、算配额、决定准入 → 准入后 reconciler 调用 `startJob`：把 Workload 里分配到的 flavor 对应的 `nodeSelector` / `tolerations` 写进 Job 的 Pod 模板，同一步解除 suspend（`RunWithPodSetsInfo`）→ Job controller 开始创建 Pod → kube-scheduler 接手。Workload 的命名规则是 `<kind 小写>-<job 名>-<5 位 hash>`（`kueue pkg/controller/jobframework/workload_names.go` 的 `GenerateWorkloadNamePrefix` 与 `hashLength`），所以一个叫 `ddp-2node` 的 TrainJob 对应的 Workload 叫 `trainjob-ddp-2node-xxxxx`。

```mermaid
%% 图：Kueue 的准入流程：webhook 先 suspend Job，生成 Workload 排队，准入后写 nodeSelector 并翻回 suspend=false，驱逐时再翻回
sequenceDiagram
    participant U as 用户
    participant W as Kueue webhook
    participant K as Kueue reconciler + scheduler
    participant J as Job / JobSet controller
    participant S as kube-scheduler
    U->>W: 创建 Job（label queue-name）
    W->>W: 置 suspend=true
    Note over J: suspend=true，不创建任何 Pod
    K->>K: ReconcileGenericJob 生成 Workload(podSets)
    K->>K: 排入 LocalQueue → ClusterQueue
    loop 每个调度周期
        K->>K: Snapshot → nominate 算 flavor → 借用 / 抢占判断
    end
    Note over K: status.admission 写入，QuotaReserved → Admitted
    K->>J: startJob：写 nodeSelector / tolerations，suspend=false
    J->>S: 创建 Pod（带 flavor 的 nodeSelector）
    S->>S: 逐 Pod Filter / Score / Bind
    Note over S: Kueue 不参与此步，碎片放不下时 Pod 仍会 Pending
    S-->>K: Pod 未全部 Ready 超过 waitForPodsReady.timeout
    K->>J: 驱逐：重新 suspend=true，Workload 回队列
```

这张图里 Kueue 出现两次：准入时把 `suspend` 翻成 `false`，驱逐（抢占、回收、`waitForPodsReady` 超时）时再翻回 `true`。它对 Job 的全部干预就是这一个字段加上准入时写入的 `nodeSelector` / `tolerations`。

### 2. 五个对象

| 对象 | 是什么 | 字段 |
|---|---|---|
| `Workload` | 一次准入请求 | `spec.podSets[]`（每个 podSet 一个 PodTemplate + count）、`queueName`、`priorityClassRef`<br/>`status.admission`（分到哪个 ClusterQueue、每个 podSet 用了哪个 flavor）、`conditions`（QuotaReserved / Admitted / Finished / Evicted） |
| `LocalQueue` | 命名空间级，用户只看得到它 | `spec.clusterQueue` 指向一个 ClusterQueue |
| `ClusterQueue` | 集群级 | `spec.resourceGroups[].flavors[].resources[]{name, nominalQuota, borrowingLimit, lendingLimit}`<br/>`spec.cohortName`、`queueingStrategy`、`preemption`、`admissionChecksStrategy`、`fairSharing`、`stopPolicy` |
| `ResourceFlavor` | "一种资源" | `spec.nodeLabels`（准入后写成 nodeSelector）、`nodeTaints`、`tolerations`、`topologyName` |
| `Cohort` | 可选的显式对象 | `spec.parentName`（层级）、`resourceGroups`（cohort 自己也能持有配额）、`fairSharing` |

Table: Kueue 的五个对象

全部在 `kueue apis/kueue/v1beta2/` 下对应的 `*_types.go`。

**ResourceFlavor 是 Kueue 表达异构的方式。** `ResourceFlavorSpec.NodeLabels` 是一组标签，比如 `nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3`（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)讲过这个标签由 GPU Feature Discovery 打上）。ClusterQueue 里每个 flavor 单独给配额：H100 flavor 16 张、A100 flavor 32 张。Workload 准入时 Kueue 按 flavor 在 ClusterQueue 里的**顺序**尝试（`FlavorFungibility` 控制"当前 flavor 要借用/抢占才能放下时，是先试下一个 flavor 还是就地借"），选中后把该 flavor 的 `nodeLabels` 作为 `nodeSelector` 写进 Pod——这是 Kueue 影响 Pod 落点的唯一方式（TAS 之前）。

切开的卡用同样的方式记配额：MIG 的每种 profile 是一个独立的资源名，HAMi 的显存是另一个资源名（切分方式见[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）。ClusterQueue 里各放一个 resourceGroup：

```yaml title="ClusterQueue 片段：MIG profile 与 HAMi 显存分开给配额"
spec:
  resourceGroups:
  - coveredResources: ["nvidia.com/mig-3g.20gb"]
    flavors:
    - name: a100-mig                 # nodeLabels 选 mig.config=all-3g.20gb 的节点池
      resources:
      - name: nvidia.com/mig-3g.20gb
        nominalQuota: 8              # 4 张 A100 × 每卡 2 个实例
  - coveredResources: ["nvidia.com/gpu", "nvidia.com/gpumem"]
    flavors:
    - name: hami-pool                # nodeLabels 选装了 HAMi 的节点池
      resources:
      - name: nvidia.com/gpu
        nominalQuota: 40             # vGPU 个数：4 张卡 × deviceSplitCount 10
      - name: nvidia.com/gpumem
        nominalQuota: 327680         # 显存 MB：4 张 80 GB 卡 × 81920
```

Kueue 只按 Pod 请求里的资源名做加法，不关心这个资源在节点上由谁解释（`mig-3g.20gb` 由 device plugin 上报，`gpumem` 由 HAMi 的调度器扩展解释）。两个池记的是不同的资源名，`mig-3g.20gb` 用完了，HAMi 池剩下的显存也补不上。

**cohort 是借用的边界。** `ClusterQueueSpec.CohortName` 只是一个名字，同名的 ClusterQueue 组成一个 cohort，彼此可以借用未使用的 `nominalQuota`。每个 `ResourceQuota` 上有两个限制借用的字段：`BorrowingLimit`（最多从别人那里借多少；null = 不限）和 `LendingLimit`（最多借给别人多少，等价于"我为自己保留 `nominalQuota - lendingLimit`"；null = 全部可借）。对照 Volcano：`nominalQuota` ≈ `deserved`，`nominalQuota + borrowingLimit` ≈ `capability`，`nominalQuota - lendingLimit` ≈ `guarantee`。如果创建了显式的 `Cohort` 对象，还可以用 `CohortSpec.ParentName` 组成树、在 cohort 层持有不属于任何 ClusterQueue 的公共配额。

**queueingStrategy 决定队头阻塞。** `StrictFIFO`：同优先级按创建时间严格排序，队头放不下则后面的也不准入——保证公平但会让小任务等大任务；`BestEffortFIFO`（默认）：队头放不下就跳过看下一个——吞吐高但大任务可能饥饿。

### 3. 调度周期

`kueue pkg/scheduler/scheduler.go` 的 `Scheduler.schedule` 每轮做四件事：

1. 对缓存做快照（`cache.Snapshot`）；
2. 取每个 ClusterQueue 的队头 Workload，调用 `nominate` 为每个候选算 flavor 分配（`kueue pkg/scheduler/flavorassigner/flavorassigner.go` 的 `FlavorAssigner.AssignFlavors`）——这一步决定"用哪个 flavor、要不要借用、要不要抢占"；
3. 按 cohort 内的顺序对候选逐个 `processEntry`；需要抢占的，受害者由 `kueue pkg/scheduler/preemption/preemption.go` 的 `Preemptor.GetTargetsWithStrategy` 选出，`IssuePreemptions` 发出驱逐；
4. 对可以准入的 Workload 写 `status.admission` 并设置 `QuotaReserved` condition。

Workload 的 `status.conditions` 里有一串 reason 常量（`workload_types.go`）能告诉你它卡在哪：`WaitingForQuota`（配额不够）、`NoMatchingFlavor`（没有 flavor 能覆盖它请求的资源）、`ExceedsMaxQuota`（比 `nominalQuota + borrowingLimit` 还大，永远进不去）、`TopologyPlacementFailed`（TAS 找不到满足拓扑约束的域）、`WaitingForPreemptedWorkloads`（已选好受害者，等它们退出）、`UnsatisfiedAdmissionChecks`（配额有了，但 AdmissionCheck 没过）。`flavorassigner.go` 生成的消息形如 `couldn't assign flavors to pod set node: insufficient unused quota for nvidia.com/gpu in flavor h100, 16 more needed`——这是 `kubectl describe workload` 里最有用的一行。

### 4. 抢占策略

`ClusterQueuePreemption`（`clusterqueue_types.go`）有三个独立的开关，对应三种场景：

| 开关 | 场景 | 取值 |
|---|---|---|
| `withinClusterQueue` | 同一个 ClusterQueue 内，待准入的 Workload 放不进 nominalQuota 时能否抢占已准入的低优先级 Workload | `Never`（默认）/ `LowerPriority` / `LowerOrNewerEqualPriority` |
| `reclaimWithinCohort` | 待准入的 Workload 在自己的 nominalQuota 之内，但配额被 cohort 里别的 ClusterQueue 借走了——能否抢回来 | `Never`（默认）/ `LowerPriority` / `Any`（不看优先级，是自己的就抢回来） |
| `borrowWithinCohort` | 待准入的 Workload 需要借用才能放下，能否为此抢占 cohort 里别的 ClusterQueue 的低优先级 Workload | `policy`: `Never`（默认）/ `LowerPriority`；`maxPriorityThreshold` 限制受害者的优先级上限 |

Table: ClusterQueuePreemption 的三个开关

三个开关分别管三种"放不下"的情形，判断顺序是先看待准入的 Workload 加上本队列已用量是否超出 `nominalQuota`，再看放不下的原因是别人借走了还是自己就不够：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：Kueue 抢占策略的决策树：先看是否在 nominalQuota 内，再看放不下是被借走还是自己占满，借用要看 cohort 有没有空闲
flowchart TB
    Start["<b>W 在 ClusterQueue 里放不下</b><br/>（W：待准入的 Workload；flavorassigner 判定需要抢占）"] --> Q1{"CQ 已用 + W 请求<br/>≤ nominalQuota？"}
    Q1 -->|"是：在自己的配额内"| Q2{"cohort 里有别的 CQ<br/>借走了我的配额？"}
    Q2 -->|"是"| R["<b>reclaimWithinCohort</b><br/>Never / LowerPriority / Any"]
    Q2 -->|"否：被本 CQ 已准入的 Workload 占着"| Wq["<b>withinClusterQueue</b><br/>• Never / LowerPriority<br/>• LowerOrNewerEqualPriority"]
    Q1 -->|"否：要借用才放得下"| Q3{"cohort 里有空闲<br/>未用配额？"}
    Q3 -->|"有"| Borrow["<b>直接借用，不抢占</b><br/>（受 borrowingLimit / lendingLimit 限制）"]
    Q3 -->|"没有"| B["<b>borrowWithinCohort.policy</b><br/>• Never / LowerPriority<br/>• 受害者优先级 ≤ maxPriorityThreshold"]
    R --> Ev1["<b>受害者 Evicted</b><br/>Preempted reason InCohortReclamation"]
    Wq --> Ev2["<b>受害者 Evicted</b><br/>Preempted reason InClusterQueue"]
    B --> Ev3["<b>受害者 Evicted</b><br/>Preempted reason InCohortReclaimWhileBorrowing"]
    classDef sw fill:#fff4d6,stroke:#b7791f;
    classDef ev fill:#fde2e2,stroke:#c0392b;
    classDef okc fill:#e3f5e1,stroke:#2e7d32;
    class R,Wq,B sw;
    class Ev1,Ev2,Ev3 ev;
    class Borrow okc;
```

被抢占的 Workload 上 `Evicted` condition 的 reason 是 `Preempted`，同时出现的 `Preempted` condition 的 reason 记录了原因：`InClusterQueue`、`InCohortReclamation`、`InCohortFairSharing`、`InCohortReclaimWhileBorrowing`（`workload_types.go` 同名常量）。抢占的实现是把 Job 重新 `suspend`——Pod 被删除、Workload 回到队列重新排队；Job 本身不会消失，恢复后从 checkpoint 继续是训练框架自己的事。

第四种场景是 **fair sharing**：在 Kueue 配置（`kueue apis/config/v1beta2/configuration_types.go` 的 `Configuration.FairSharing`）里开启后，cohort 内不再是"先借到先得"，而是按每个 ClusterQueue 的 `FairSharing.Weight` 计算加权份额（`ClusterQueueStatus.FairSharing.WeightedShare`），借用最多的队列先被抢；`preemptionStrategies` 的 `LessThanOrEqualToFinalShare` / `LessThanInitialShare` 决定抢到什么程度为止。这大致对应 Volcano 的 `drf` 插件。

### 5. AdmissionCheck 与集群自动扩缩容

配额是静态的，云上的节点池是弹性的。Kueue 用 `AdmissionCheck` 把"配额准入"和"资源到位"分成两步：Workload 先拿到配额（`QuotaReserved`），然后等所有 AdmissionCheck 变成 `Ready` 才真正 `Admitted`。`AdmissionCheckSpec.ControllerName` 指定谁来执行检查，`ClusterQueueSpec.AdmissionChecksStrategy.AdmissionChecks[].OnFlavors` 可以只对某些 flavor 启用（比如只有 spot flavor 需要先扩容）。

Kueue 内置的检查器是 `kueue.x-k8s.io/provisioning-request`（`kueue apis/kueue/v1beta2/provisioningrequestconfig_types.go` 的 `ProvisioningRequestControllerName`）：它为每个拿到配额的 Workload 创建一个 Cluster Autoscaler 的 `ProvisioningRequest`，参数来自 `ProvisioningRequestConfig`（`provisioningClassName`、`managedResources`、`retryStrategy`），Cluster Autoscaler 看到请求后**一次性**为整个 Workload 扩出足够的节点，扩好了 check 变 Ready，Workload 才 admitted。这解决了云上 gang 的另一半问题：不是"有没有配额"，而是"节点还没买"。没有它，Kueue 准入了、Pod 创建了、Cluster Autoscaler 看到 Pending 的 Pod 才开始逐个扩节点——先扩出来的节点上 Pod 先跑起来，又回到第二章的部分启动。

### 6. 准入之后：waitForPodsReady

Kueue 准入是按配额做的加法，不保证 kube-scheduler 真能把每个 Pod 放下——碎片、taint、别的非 Kueue 管理的 Pod 都可能让某个 Pod Pending。`Configuration.WaitForPodsReady`（`configuration_types.go`）是补救，默认就开着：`timeout`（默认 30 分钟）内 Workload 的 Pod 没有全部 Ready，就驱逐它、按 `requeuingStrategy` 退避重排，`blockAdmission: true` 时还会阻止其他 Workload 在此期间准入（避免它们也去抢碎片）。这是一个"时间维度上的 all-or-nothing"：Kueue 不能阻止部分启动，但能保证它不持续。真正阻止部分启动要靠 TAS——第六章。

## 五、两种哲学的对比

### 1. 对比表

| 维度 | Volcano v1.16.1 | Kueue v0.21.2 |
|---|---|---|
| 定位 | 替换 kube-scheduler 的批处理调度器 | kube-scheduler 之前的准入控制器 |
| 介入时机 | Pod 创建后（vcjob 的 Pod 在 PodGroup Inqueue 后创建） | Pod 创建前（suspend=true 直到 admitted） |
| gang 的保证 | 强：allocate 在快照上逐个模拟 task，JobReady 才 Commit | 弱：按配额做加法；节点层面靠 TAS 或 waitForPodsReady 补 |
| 配额对象 | Queue（capability / deserved / guarantee，层级 parent） | ClusterQueue（nominalQuota / borrowingLimit / lendingLimit，cohort，Cohort 树） |
| 异构表达 | 按 ResourceList 的资源名（nvidia.com/gpu 与 MIG 资源名分开算） | ResourceFlavor（同一资源名按 nodeLabels 分成多种 flavor） |
| 借用与回收 | capacity 插件 + reclaim action；受 gang 插件限制 | cohort 借用；preemption.reclaimWithinCohort / borrowWithinCohort |
| 公平性 | drf 插件（DRF）、queue weight / priority | fairSharing（加权份额）、WorkloadPriorityClass |
| 抢占受害者粒度 | task 级（默认不能把 Job 打到 minMember 以下）；gangpreempt / gangreclaim 整 Job | Workload 级（整个 Job 重新 suspend） |
| 拓扑感知 | HyperNode CRD（topology.volcano.sh/v1alpha1）+ network-topology-aware 插件；PodGroup.networkTopology | Topology CRD + ResourceFlavor.topologyName<br/>podset-\*-topology 注解<br/>TAS 直接生成 nodeSelector |
| 节点打分 | 自己做（nodeorder / binpack / numaaware） | 不做，交给 kube-scheduler |
| 与集群自动扩缩容 | 无专门机制（Pod Pending 后 Cluster Autoscaler 自己反应） | AdmissionCheck + ProvisioningRequest：先扩容再准入 |
| 支持的 Job 类型 | vcjob；任何带 group-name 注解的 Pod | batch/v1 Job、JobSet、TrainJob、RayJob/RayCluster、LWS、Pod、Deployment、StatefulSet…（Integrations.Frameworks） |
| 多集群 | Job forwarding（volcano.sh/job-forwarding 注解） | MultiKueue（managedBy: kueue.x-k8s.io/multikueue） |
| 运维面 | 换调度器：所有 Pod 走 volcano，或按 schedulerName 分流 | 加一个 controller + webhook；不改调度器 |

Table: Volcano v1.16.1 与 Kueue v0.21.2 对比

### 2. 什么场景选哪个

**Volcano 适合"调度器本身就是问题"的场景**：任务几乎全是批处理，需要精细的节点级决策（binpack 减少碎片、NUMA、拓扑 tier），需要 task 级别的弹性（minAvailable < replicas 的弹性训练），团队有能力维护一个非默认调度器。它的对象模型（Job / task / PodGroup）也更贴近 HPC 用户的直觉——`minAvailable` 就是 `sbatch -N`。

**Kueue 适合"多租户配额是主要问题"的场景**，它对现有集群的侵入最小：

- 集群上训练和推理混跑，推理服务不该被换调度器；
- 多个团队要按 flavor（H100 / A100 / spot）分配额、互相借用；
- 任务类型多样（Job、JobSet、RayJob、TrainJob 甚至 Deployment），希望用同一套队列管；
- 在云上需要和 Cluster Autoscaler 配合先扩容再启动。

**能不能一起用？**机制上不冲突：Kueue 管准入（`suspend`），Volcano 管调度（`schedulerName: volcano`），一个在 Pod 之前一个在 Pod 之后。但两边各有一套配额，重复定义会互相打架（Kueue 准入了、Volcano 的 Queue 又把它挡住），实际部署里很少同时启用，两个项目的文档也都没有把对方作为推荐组合。更常见的组合是 Kueue + kube-scheduler（+ TAS 补拓扑），或 Volcano 单独。

| 来源 | 选择 | 依据 |
|---|---|---|
| Google GKE | Kueue + kube-scheduler | [Best practices for running batch workloads on GKE](https://cloud.google.com/kubernetes-engine/docs/best-practices/batch-platform-on-gke) 把 "Use Kueue" 列为一条最佳实践，用它管配额与排队<br/>[AI/ML 工作负载优先级的最佳实践](https://cloud.google.com/kubernetes-engine/docs/best-practices/optimize-ai-utilization)同样用 Kueue 定义队列和优先级<br/>两篇都没有提 Volcano |
| 华为云 CCE | Volcano | [Volcano 调度器插件](https://support.huaweicloud.com/intl/en-us/usermanual-cce/cce_10_0193.html)装好后可以选为集群的默认调度器；文档要求选了就让它调度集群里的全部工作负载，避免两个调度器争节点 |
| Kueue 的[用户列表](https://kueue.sigs.k8s.io/community/adopters/) | Kueue | 22 家<br/>云厂商两家：Google Cloud、CoreWeave（CKS 原生支持 Kueue）<br/>其余是自建平台：Netflix、Red Hat、IBM Research、Canva、Wayve、Preferred Networks、LY Corporation、DaoCloud 等 |
| Volcano 的[用户列表](https://github.com/volcano-sh/community/blob/master/adopters.md) | Volcano | 标为生产环境的 19 家，15 家是国内公司：华为云、腾讯、百度、爱奇艺、滴滴、小红书、科大讯飞、金山云等<br/>海外有 Pinterest、Zoom |

Table: 云厂商与两个项目用户列表里的选择（截至 2026 年 9 月）

**说明**：

- 托管云的官方文档走 Kueue + kube-scheduler：Kueue 是 Kubernetes SIG Scheduling 的子项目，不换调度器，托管集群的控制面不用动。
- Volcano 的生产用户集中在国内自建的 AI 平台；华为云 CCE 把它做成可选的默认调度器。
- 两份用户列表都是用户自己登记的，只能看出各自用在哪类平台，不代表市场份额。

**Kubeflow Trainer 两边都支持**，第八章讲：`TrainingRuntime.spec.podGroupPolicy.volcano` 生成 Volcano PodGroup；`kueue.x-k8s.io/queue-name` 标签让 Kueue 接管。这让选型可以推迟到平台层，训练任务的定义不用改。

## 六、拓扑感知调度

### 1. 为什么位置重要

[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)把"节点间高带宽低延迟网络"列为训练的资源需求，这里只需要两个事实：同一台 8 卡机器内 GPU 之间走 NVLink，带宽是跨机 RDMA 网络的数倍到十数倍；跨机流量在同一台 leaf 交换机下是一跳，跨 spine 是三跳，带宽被更多任务分享。all_reduce 的时间由最慢的那条链路决定。所以对调度器的要求有两层：

- **节点内**：一个 Pod 要 8 张卡时，应该给它整台机器，而不是让四个 2 卡任务各拿两张，把整机拆散——这是 binpack 的事，Volcano 的 `binpack` 插件、kube-scheduler 的 `NodeResourcesFit` 用 `MostAllocated` 策略都能做；
- **节点间**：4 个 Pod 应该落在同一个 leaf 交换机（或同一 rack、同一 block）下的 4 台机器上，找不到就退到下一级——这需要调度器知道"哪些节点在同一个域"，原生的 node affinity 只能表达"落在 rack=r1"，不能表达"落在同一个 rack，哪个都行"。

后者就是 Topology-Aware Scheduling。它的输入是节点上的一组层级标签，输出是把一组 Pod 约束到某个标签值上。

同一个 8 节点任务的三种落法，对照网络的层级看，差别在 all_reduce 要跨几跳、和多少别的任务分享链路：

![同一个 8 节点任务的三种落法](/img/in-post/ai-job-scheduling-gang-queue-topology-three-placements.svg)

三种放法在 `kubectl get pods -o wide` 里看起来都是 `Running`，差别只体现在 step time 和后续任务的等待时间上——这正是拓扑感知"慢得很隐蔽"的原因，也是为什么平台要在指标里暴露"任务实际落在第几层"。

### 2. Kueue 的 TAS

Kueue 的 TAS 是 beta（`kueue site/content/en/docs/concepts/topology_aware_scheduling.md` 开头的 feature-state 标注，`TopologyAwareScheduling` feature gate 默认开启）。三个对象：

**`Topology` CRD** 定义层级，类型在 `kueue apis/kueue/v1beta2/topology_types.go`。Kueue 的 CRD 只有 `v1beta2` 这一个 beta 版本：`v1beta1` 从 v0.20 起不再提供，v0.21 从 CRD 和 Go 包里删掉，集群里还存着 `v1beta1` 对象时要先跑仓库里的 `hack/migrate-to-v1beta2.sh`，否则升级 CRD 会被拒绝。`TopologySpec.Levels[]` 是从粗到细的一组 `TopologyLevel{NodeLabel}`：

```yaml title="Topology CRD 定义层级"
apiVersion: kueue.x-k8s.io/v1beta2
kind: Topology
metadata:
  name: default
spec:
  levels:
  - nodeLabel: cloud.provider.com/topology-block
  - nodeLabel: cloud.provider.com/topology-rack
  - nodeLabel: kubernetes.io/hostname
```

（标签名照抄 Kueue 文档的示例，`cloud.provider.com/...` 不是任何真实云的标签，见下面第 5 节。）

最细一级通常写 `kubernetes.io/hostname`。写不写它，差别在 TAS 把 Pod 定到哪一级：

| 最细一级 | 准入时按什么检查 | 写进 Pod 的 `nodeSelector` | 节点坏了 |
|---|---|---|---|
| `kubernetes.io/hostname` | 逐节点：空闲容量、taint、node selector、node affinity | 精确到节点名，kube-scheduler 只剩一个节点可选 | Kueue 换一个节点（见本节末尾） |
| `topology-rack` 这样的上级 | 同样逐节点检查 | 只到 rack，rack 里具体哪台由 kube-scheduler 选 | kube-scheduler 在同一个 rack 里重新选 |

Table: Topology 最细一级写不写 hostname 的差别

逐节点检查不依赖最细一级写什么：Topology 没有声明 `kubernetes.io/hostname` 时，Kueue 在内部自己补上这一级（`kueue pkg/cache/scheduler/tas_topology_tree.go` 的 `newTopologyTree`）。例如一个 rack 有 4 台机器、每台剩 4 张卡，加起来 16 张，一个要 8 卡的 Pod 仍然放不下，Kueue 不会准入；其中一台带着作业不容忍的 taint，它的 4 张卡也不算数。这个行为由 `TASNodeFeasibilityForAllLevels` 控制（v0.20 起 Beta，默认开）；关掉它，只有最细一级是 hostname 时才逐节点看，其他情况按整个域的总量算。

**`ResourceFlavor.spec.topologyName`** 把 flavor 和 Topology 绑起来。只有通过带 `topologyName` 的 flavor 准入的 Workload 才走 TAS。

**Pod 模板上的注解**指定约束级别（`kueue apis/kueue/v1beta2/topology_types.go` 的常量）：

- **kueue.x-k8s.io/podset-required-topology: <level label>**：全部 Pod 必须落在该级别的同一个域内，否则不准入
- **kueue.x-k8s.io/podset-preferred-topology: <level label>**：先试该级别；放不下就上一级；到顶还放不下就允许分散
- **kueue.x-k8s.io/podset-unconstrained-topology: "true"**：不要求同域，但仍由 TAS 做节点级放置（减少碎片）
- **kueue.x-k8s.io/podset-slice-required-topology + podset-slice-size**：把 PodSet 切成大小固定的 slice，每个 slice 内要求同域
- **kueue.x-k8s.io/podset-group-name**：多个 PodSet 作为一组做 flavor 与域的分配

TAS 的工作方式和普通 Kueue 准入有一个本质区别：**它做节点级的容量计算**。`kueue pkg/cache/scheduler/tas_flavor_snapshot.go` 维护每个拓扑域的空闲容量（节点 `status.allocatable` 减去所有已准入 TAS Workload 的用量、再减去所有非 Kueue 管理的 Pod 的用量），`kueue pkg/scheduler/flavorassigner/tas_flavorassigner.go` 在准入时按层级找一个能放下整个 PodSet 的域，找到后把结果写进 `PodSetAssignment.TopologyAssignment`（`workload_types.go`：`Levels` + `Slices[].ValuesPerLevel` / `PodCounts`）。准入后 Kueue 给每个 Pod 加 `kueue.x-k8s.io/topology` scheduling gate（`TopologySchedulingGate` 常量），Pod 创建时被挡在调度器外，Kueue 的 `topologyUngater` 控制器（`kueue pkg/controller/tas/topology_ungater.go`）按 TopologyAssignment 给每个 Pod 写上精确到 `kubernetes.io/hostname` 的 `nodeSelector`，再解开 gate。**到这一步 Kueue 实际上替 kube-scheduler 做了放置决定**，kube-scheduler 只是执行。这也是为什么 TAS 能提供节点层面的 gang 保证——它在准入时就确认了每个 Pod 有位置。代价文档也写了：Kueue 要开始跟踪集群里所有 Pod 和所有节点，内存和调度延迟都会上升。

Pod 钉死在节点名上，节点坏了它就没有别处可去，所以 Kueue 在作业运行期间还要管**换节点**（`TASFailedNodeReplacement`，Beta，默认开）：

1. **什么算坏**：节点被删除；节点 `NotReady`，且作业在上面的 Pod 已经终止或正在终止；节点被打上作业不容忍的 `NoExecute` / `NoSchedule` taint，且 Pod 已经不在上面跑。Pod 还活着时，节点 `NotReady` 多久都不动它。
2. **怎样换**：只替换坏掉的那一个节点，其余 Pod 的位置不变；新节点仍要满足原来的拓扑约束，要求同一个 rack 就只在这个 rack 里找。
3. **换不到**：把整个 Workload 驱逐、重新排队。例外是有别的作业正在被驱逐、腾出的位置够用时，Kueue 会先等它们退完再换（v0.21 起默认开，前提是 `waitForPodsReady.recoveryTimeout` 大于 0）。同时坏了多个节点也走这一步。一个作业占满整个 rack 时，rack 里没有空节点可换，结果就是重新排队。

![TAS 的域树、TopologyAssignment 与每个 Pod 的 nodeSelector](/img/in-post/ai-job-scheduling-tas-domain-tree.svg)

**说明**：

- PodSet 有 5 个 Pod、每个 4 卡，注解是 `podset-required-topology` 的 rack 一级；`podCount` 是各域放得下的 Pod 数，r1 放得下 5 个，r2 只放得下 3 个；
- 最细一级是 `kubernetes.io/hostname` 时，`levels` 只写这一级，block 与 rack 不进 `topologyAssignment`；
- `valuesPerLevel` 把 n1、n2、n3 压成公共前缀加 `roots`，`podCounts.individual` 与 `roots` 按下标对应；
- Pod 带 rank 时，rank 按 `podCounts` 依次展开：0、1 在 n1，2、3 在 n2，4 在 n3。

### 3. Volcano 的 HyperNode

Volcano 用一个专门的 CRD 描述网络拓扑：`topology.volcano.sh/v1alpha1` 的 `HyperNode`（`volcano staging/src/volcano.sh/apis/pkg/apis/topology/v1alpha1/hypernode_types.go`）。`HyperNodeSpec.Tier` 是层级（数字越小带宽越高，`docs/design/Network Topology Aware Scheduling.md`："The smaller the value of the tier, the higher the bandwidth"），`HyperNodeSpec.Members[]` 是成员，每个成员 `Type` 为 `Node` 或 `HyperNode`，通过 `Selector` 的 `ExactMatch` / `RegexMatch` / `LabelMatch` 选中节点或下级 HyperNode。一个 spine-leaf 网络就是一棵 tier-1 叶子 HyperNode（各含若干节点）被 tier-2 HyperNode 包含的树。HyperNode 可以手写，也可以由 `docs/design/hyperNode-auto-discovery.md` 描述的发现器从 UFM、RoCE 或节点标签自动生成。

任务侧用 `PodGroupSpec.NetworkTopology`（也可以写在 `JobSpec.NetworkTopology`，controller 抄过去）：`Mode` 为 `hard`（必须在 `HighestTierAllowed` 及以下的某个 HyperNode 内放下全部 Pod）或 `soft`（尽量）；`HighestTierAllowed` 或 `HighestTierName` 指定允许跨越的最高层级。`SubGroupPolicy[].NetworkTopology` 可以为子组单独设约束——比如 TP 组必须同机、PP 组允许跨 leaf。

调度侧是 `network-topology-aware` 插件（`volcano pkg/scheduler/plugins/network-topology-aware/network_topology_aware.go`）：它注册 `HyperNodeGradientForJobFn`——对 hard 模式的 Job，从低 tier 到 `highestAllowedTier` 逐层给出候选 HyperNode 列表；`allocate` action 的 `allocateForJob` 对每个候选 HyperNode 做一次完整的模拟分配（`stmtBackup` 保存每个 HyperNode 上的 Statement），用 `selectBestHyperNodeForJob` 选出得分最高的一个提交。插件参数（源码注释里的示例）：`weight`、`hypernode.binpack.cpu` / `.memory` / `.resources`，以及 `hypernode.binpack.normal-pod.fading`——让没有拓扑要求的普通 Pod 也偏好装满已有的 HyperNode，给有拓扑要求的大任务留出完整的域。

一个限制在 `volcano pkg/scheduler/actions/preempt/preempt.go` 的 `Action.Execute` 里明写了：带 `networkTopology` 的 Job 目前不支持发起抢占（注释引了 issue 4374）。

### 4. Kubernetes 原生的 PodGroup 拓扑约束

前两节都要多装一个组件。Kubernetes v1.38 自己的 `PodGroup` 也能写拓扑约束，由 kube-scheduler 直接执行。开头那个 4 节点作业，要求 4 个 Pod 落在同一个 rack，写成这样：

```yaml title="原生 PodGroup：4 个 Pod 要么一起上，要么都不上，并且在同一个 rack"
apiVersion: scheduling.k8s.io/v1beta1
kind: PodGroup
metadata:
  name: pretrain-j
spec:
  schedulingPolicy:
    gang:
      minCount: 4
  schedulingConstraints:
    topology:                                   # 目前最多写一条
    - key: cloud.provider.com/topology-rack     # 节点标签的键
---
apiVersion: v1
kind: Pod
metadata:
  name: pretrain-j-0                            # 另外 3 个 Pod 相同
spec:
  schedulingGroup:
    podGroupName: pretrain-j
  containers:
  - name: node
    image: pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime
    resources:
      limits:
        nvidia.com/gpu: "8"
```

要在 kube-apiserver 和 kube-scheduler 上同时打开 `GenericWorkload` 与 `TopologyAwareWorkloadScheduling`，再给 kube-apiserver 加 `--runtime-config=scheduling.k8s.io/v1beta1=true`。不想自己建 `PodGroup`，可以在 `batch/v1` Job 的 `spec.scheduling` 里写同样的策略和约束，由 Job 控制器生成。Job 控制器在 kube-controller-manager 里，所以要在 kube-apiserver 和 kube-controller-manager 上再打开 `WorkloadWithJob`（v1.38 Beta，默认关）；它依赖 `GenericWorkload`，kube-controller-manager 上也要一并打开。

kube-scheduler 处理这个 `PodGroup` 的过程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：kube-scheduler 处理一个带拓扑约束的 PodGroup：按标签值分候选域，逐个域模拟整组，打分选一个再绑定
flowchart TB
    Q["<b>等人到齐</b><br/>• GangScheduling 的 PreEnqueue<br/>• 不到 minCount 个 Pod 不进队列"]
    G["<b>分候选域</b><br/>• TopologyPlacementGenerator<br/>• rack 标签每个值一个候选域<br/>• 没有这个标签的节点不参与"]
    S["<b>逐个域模拟整组</b><br/>• 域内逐 Pod 做 Filter 与 Score<br/>• 结果只记在快照上"]
    F{"PlacementFeasible：<br/>放得下 minCount 个？"}
    P["<b>给可行的域打分</b><br/>• PodGroupPodsCount：放下的 Pod 数<br/>• NodeResourcesFit：资源占用比例"]
    B["<b>绑定</b><br/>选中的域里整组 Pod 一起绑定"]
    X["<b>整组不可调度</b><br/>• 一个 Pod 都不绑定<br/>• 可触发 PodGroup 级抢占"]
    Q --> G --> S --> F
    F -->|"至少一个域放得下"| P --> B
    F -->|"所有域都放不下"| X
    classDef good fill:#e3f5e1,stroke:#2e7d32;
    classDef bad fill:#fde2e2,stroke:#c0392b;
    class B good;
    class X bad;
```

**说明**：

- 候选域多的时候不会全部模拟：默认按节点总数自动取一个比例，用调度器配置的 `percentageOfPlacementsToScore` 可以改成 100。
- 组里已经有 Pod 在跑时，候选域只剩它们所在的那一个。所以重建的 Pod 只能回到原来的 rack，那里没有空位就一直 Pending。
- 源码在 `pkg/scheduler/framework/plugins/topologyaware/topology_placement.go` 和 `pkg/scheduler/algorithm_podgroup.go`。

它和前两节的区别：

| 对比项 | 原生 PodGroup（v1.38.0） | Kueue TAS（v0.21.2） | Volcano HyperNode（v1.16.1） |
|---|---|---|---|
| 状态 | Beta，默认关 | Beta，默认开 | 默认配置里没有启用这个插件 |
| 约束强度 | 只有硬约束 | 必须（`required`）、尽量（`preferred`）、不要求（`unconstrained`） | `hard` / `soft` |
| 层级 | 一个 `PodGroup` 一条约束；多级要用 `CompositePodGroup` 嵌套（另一个 gate，Beta，默认关） | `Topology` 最多写 16 级；`preferred` 放不下会自动上移一级 | HyperNode 树，`highestTierAllowed` 限定最高到哪一层 |
| 谁选节点 | kube-scheduler | Kueue 在准入时选好，kube-scheduler 照着绑定 | volcano-scheduler |
| 队列、配额、借用 | 没有 | ClusterQueue 与 cohort | Queue |
| 放不下时 | Pod 已经建出来，整组 Pending | 作业保持 `suspend`，没有 Pod | PodGroup 停在 `Inqueue`，Pod 已建但不绑定 |
| 节点坏了 | 不处理，重建的 Pod 留在原来的域里等 | 换一个节点，换不到就重新排队 | 由 Job 的 `policies` 决定重启单个 Pod 还是整个 Job |

Table: 三种拓扑感知调度的对比

集群只跑一个团队的训练、只需要"凑齐"和"同一个 rack"两条时，原生 `PodGroup` 不用多装组件，可以在测试集群里试。要让多个团队共用配额，或者需要"尽量同 rack、放不下就放宽"，还得用 Kueue 或 Volcano。

### 5. 标签从哪里来

三种做法都依赖节点上有正确的层级标签，而 Kubernetes 自己不产生这些标签。来源有三类：

- **云厂商**：托管 K8s 的 GPU 节点池通常带有 placement group / zone 级别的标签（`topology.kubernetes.io/zone` 是 K8s 的 well-known label；更细的机柜级标签各云名字不同——Kueue 文档用 `cloud.provider.com/topology-block` / `-rack` 作占位，本文沿用，**实际名字以所用云的文档为准**）；
- **NVIDIA 侧**：GPU Feature Discovery 打的是 GPU 属性标签（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的 `nvidia.com/gpu.product` 等），不是机柜标签；k8s-device-plugin v0.20.2 的 `internal/lm/imex.go` 会为 NVLink 多机域（GB200 NVL72 这类 IMEX 系统）打 `nvidia.com/gpu.clique` 标签——这是一个真实的"哪些节点在同一个 NVLink 域"的拓扑标签，可以直接作为 Topology 的一级，也可以直接写进原生 `PodGroup` 的 `topology[].key`；
- **自建集群**：从 InfiniBand 子网管理器（UFM）或交换机的 LLDP 信息生成，Volcano 的 HyperNode 发现器就是做这件事的；否则只能由管理员按机柜手工打标签。

没有正确的标签，拓扑感知等于没有；标签打错（两台不同 rack 的机器标了同一个值）比没有更糟——调度器会自信地把任务放到一个"假"域里。

## 七、抢占、优先级与 checkpoint

### 1. 抢占的代价模型

对一个无状态服务，抢占的代价是一次重启。对训练任务，代价是**自上次 checkpoint 以来的全部进度**：如果 checkpoint 间隔是 30 分钟，一次抢占平均丢 15 分钟的 GPU 时间——乘以卡数。一个 256 卡任务被抢一次，平均损失 64 卡时；再加上重新调度、拉镜像、rendezvous、加载 checkpoint 的几分钟固定开销。

于是抢占的账这么算：让一个高优先级任务提前 $$T_{\text{wait}}$$ 开始，代价是被抢任务丢掉的 $$N_{\text{gpu}} \times (T_{\text{since\_ckpt}} + T_{\text{restart}})$$。只有当前者的价值明显大于后者时抢占才划算。这给出三条推论：

- **抢占应该以整个任务为单位**。抢掉一个 gang 任务的 1 个 Pod，剩下的 3 个 Pod 会一直等到 rendezvous 超时，损失更大——这正是 Volcano gang 插件禁止把 Job 打到 `minMember` 以下的原因；Kueue 的抢占天然是 Workload 级的。
- **抢占前应该给被抢者存 checkpoint 的机会**。K8s 的 `terminationGracePeriodSeconds` 加上训练框架对 SIGTERM 的处理（收到信号先存一次 checkpoint 再退出）能把损失压到 $$T_{\text{restart}}$$；这要求 grace period 至少覆盖一次 checkpoint 写入的时间（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)会算这个时间），几十秒到几分钟。
- **checkpoint 间隔应该和抢占频率匹配**。集群上抢占越频繁，checkpoint 就该越密；反过来，如果平台承诺某个队列的任务不会被抢（Kueue 的 `lendingLimit` 保住 nominal、Volcano 的 `guarantee`），那个队列里的任务可以把 checkpoint 间隔拉长。

### 2. 三层优先级的交互

系统里有三个地方能表达优先级，它们作用在不同的层：

| 层 | 对象 | 谁读它 | 影响什么 |
|---|---|---|---|
| Pod 级 | PriorityClass（scheduling.k8s.io/v1） | kube-scheduler；Volcano priority 插件 | 节点上的抢占顺序；Volcano 的 Job/task 排序 |
| Workload 级 | WorkloadPriorityClass（kueue.x-k8s.io/v1beta2） | Kueue | 队列内排序；ClusterQueue 抢占策略的比较基准 |
| 队列级 | Volcano Queue.spec.priority；Kueue fairSharing.weight | 各自调度器 | 队列之间的资源分配顺序与回收顺序 |

Table: 三个层次的优先级：对象、读者与影响

Kueue 故意把 Workload 优先级和 Pod 优先级分开：`WorkloadPriorityClass`（`kueue apis/kueue/v1beta2/workloadpriorityclass_types.go`，只有 `Value` 和 `Description`）通过 `kueue.x-k8s.io/priority-class` 标签（`WorkloadPriorityClassLabel`）挂到 Job 上，`Workload.spec.priorityClassRef.kind` 记录来源是 `PriorityClass` 还是 `WorkloadPriorityClass`。原因是 Pod 的 `PriorityClass` 会让 kube-scheduler 在节点上抢占别的 Pod——那是 Kueue 管不到的、绕过配额的抢占；而准入层的优先级只应该影响排队和 Kueue 自己的抢占。生产建议是：**训练任务的 Pod 一律用同一个 `PriorityClass`（或不设），优先级差异只在 Workload 层表达**，把抢占决定收回到看得见配额和 gang 的那一层。

Volcano 则直接用 `PodGroupSpec.PriorityClassName` / `JobSpec.PriorityClassName`，`priority` 插件按它排 Job 和 task，`preempt` action 按它选受害者；`volcano.sh/preemptable` 注解（`scheduling/v1beta1/labels.go` 的 `PodPreemptable`）写成 `"false"` 可以把 Pod 标为不可抢占（写在 Pod 模板上，注解或标签都认，不写默认可抢占，`volcano pkg/scheduler/api/pod_info.go` 的 `GetPodPreemptable`），`preempt.go` 和 `reclaim.go` 里都会检查 `task.Preemptable`。

### 3. 一组可用的默认值

- **Kueue**
  - 生产队列 `preemption.withinClusterQueue: LowerPriority`，`reclaimWithinCohort: Any`，`borrowWithinCohort.policy: Never`（自己的 nominal 一定能拿回来；借来的随时可能被收回；不为借用去抢别人）
  - 研发/实验队列 `lendingLimit` 设为全部（nominal 全可借），生产队列 `lendingLimit` 设小甚至 0
  - `WorkloadPriorityClass` 分 3～4 档；同档 `StrictFIFO` 防饥饿
- **Volcano**
  - 生产 Queue `guarantee` = `deserved`（不借出）；实验 Queue `guarantee` 0、`capability` 放大、`reclaimable: true`
  - actions 加 `reclaim`（跨队列回收）；是否加 `preempt` / `gangpreempt` 视是否接受任务级抢占
- **两边**：`terminationGracePeriodSeconds` ≥ 一次 checkpoint 写入时间 + 余量（写入时间的算法见[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）；训练脚本处理 SIGTERM

## 八、训练任务的 K8s 表达：Kubeflow Trainer

### 1. 三个对象与 JobSet

Kubeflow Trainer v2 用三个 CRD（`trainer pkg/apis/trainer/v1alpha1/`）把"一个 `torchrun` 命令"变成 K8s 对象：

| CRD | 谁写 / 级别 | 字段 |
|---|---|---|
| `ClusterTrainingRuntime` | 平台管理员写，集群级模板 | `spec.mlPolicy`（numNodes、torch/mpi/...）、`spec.podGroupPolicy`、`spec.template`（一个 JobSetSpec） |
| `TrainingRuntime` | 同上，命名空间级 | 同上 |
| `TrainJob` | 用户写 | `spec.runtimeRef`（指向上面二者之一）、`spec.trainer`（image/command/args/env/numNodes/numProcPerNode/resourcesPerNode）<br/>`spec.initializer`（dataset/model 的 storageUri）、`spec.suspend`、`spec.managedBy`、`spec.runtimePatches` |

Table: Kubeflow Trainer v2 的三个 CRD

`TrainingRuntimeSpec.Template` 的类型是 `JobSetTemplateSpec`，其 `Spec` 就是 JobSet 的 `jobsetv1alpha2.JobSetSpec`（`trainingruntime_types.go`）——Trainer 不自己管 Pod，而是把 runtime 模板 + TrainJob 的覆盖渲染成一个 JobSet，由 JobSet controller 创建 `batch/v1` Job、再由 Job 创建 Pod。`trainer manifests/base/runtimes/torch_distributed.yaml` 是随发行版安装的 `torch-distributed` runtime：一个名为 `node` 的 replicatedJob，Pod 模板带 `trainer.kubeflow.org/trainjob-ancestor-step: trainer` 标签（`trainer pkg/constants/constants.go` 的 `LabelTrainJobAncestor`），容器名也是 `node`。

渲染由 `trainer pkg/runtime/core/trainingruntime.go` 的 `TrainingRuntime.NewObjects` 驱动，经过 `trainer pkg/runtime/framework/plugins/` 下的一串插件：`torch` 注入环境变量、`jobset` 构造 JobSet 并算出每个 Pod 的 DNS 名、`volcano` / `coscheduling` 生成 PodGroup、`trainjobstatus` 回写状态。

### 2. torch 插件与 rendezvous 的落地

`torchrun` 需要每个节点知道四件事：一共几个节点、每节点几个进程、是第几个节点、rendezvous 的地址。`trainer pkg/runtime/framework/plugins/torch/torch.go` 的 `Torch.EnforceMLPolicy` 把它们变成环境变量注入 `node` 容器（常量在 `pkg/constants/constants.go`）：

| 环境变量 | 取值 |
|---|---|
| `PET_NNODES` | = spec.trainer.numNodes（也写回 replicatedJob 的 parallelism / completions） |
| `PET_NPROC_PER_NODE` | = spec.trainer.numProcPerNode；未设且请求了 GPU 时为 "auto"（torchrun 按可见 GPU 数决定） |
| `PET_NODE_RANK` | 从 Pod 注解 batch.kubernetes.io/job-completion-index 取（Indexed Job 的序号） |
| `PET_MASTER_ADDR` | = `<trainjob>`-node-0-0.`<trainjob>` |
| `PET_MASTER_PORT` | = 29500（ContainerTrainerPort） |

Table: Torch.EnforceMLPolicy 注入的 PET_* 环境变量

`PET_` 前缀是 torchrun 的约定：`pytorch torch/distributed/argparse_util.py` 的 `env` action 会用 `PET_<dest>` 环境变量作为对应命令行参数的默认值，所以用户的 `command` 只需要写 `torchrun train.py`，不用写 `--nnodes` / `--node-rank` / `--master-addr`。

`PET_MASTER_ADDR` 里那个 `<trainjob>-node-0-0.<trainjob>` 是 rendezvous 在 K8s 里落地的关键。它是 JobSet 的命名规则：`<jobset>-<replicatedJob>-<replicaIdx>-<podIdx>` 是 Pod 的 hostname，`<jobset>` 是 JobSet 为自己创建的 headless Service 的名字（也是 Pod 的 subdomain；`trainer pkg/runtime/framework/plugins/jobset/jobset.go` 的 `JobSet.IdentifyPodNetwork` 按 `spec.Network.Subdomain` 或 JobSet 名生成每个 Pod 的 endpoint）。headless Service 加上 Pod 的 `hostname` / `subdomain`，让 `ddp-2node-node-0-0.ddp-2node.<ns>.svc` 这个名字在 Pod 创建之前就是确定的，且能被同命名空间的其他 Pod 解析——这就是"稳定的 DNS 名"。rank 0 的 Pod 在这个名字上监听 29500，其他 Pod 连过去组成进程组（没有写 `--rdzv-backend` 时是默认的 `static`，节点编号直接取 `PET_NODE_RANK`），之后 NCCL 的 bootstrap 走同一套地址。如果 rank 0 的 Pod 重启，名字不变，只是 IP 变了，DNS 会更新——这比把 IP 写进环境变量健壮得多。

![rendezvous 的落地：TrainJob 展开成 JobSet、Job、两个带序号的 Pod 和一个 headless Service](/img/in-post/ai-job-scheduling-gang-queue-topology-rendezvous.svg)

**说明**：

- 例子是第十二章实践里的 `ddp-2node`（2 个节点，每节点 1 个进程）。①② 用户只写 TrainJob；JobSet、Indexed Job 和 headless Service 都由 Trainer 与 JobSet 生成，名字可以提前算出来。
- ③ 两个 Pod 的环境变量只有 `PET_NODE_RANK` 不同，它取自 Indexed Job 给每个 Pod 的序号注解。
- ④ Pod 1 不需要知道 Pod 0 的 IP：`PET_MASTER_ADDR` 是 DNS 名，由 headless Service 解析；Pod 0 重建后名字不变。

Volcano 的 `pytorch` 插件（`volcano pkg/controllers/job/plugins/distributed-framework/pytorch/pytorch.go`）做的是同一件事，注入的是另一套变量： `MASTER_ADDR`（`<job>-<master task>-0.<job>`，由 `svc` 插件的 headless Service 与 `hostname` / `subdomain` 提供）、`MASTER_PORT`（默认 23456）、`WORLD_SIZE`、`RANK`——这套变量对应 `torch.distributed.launch` 的 env 初始化方式，不是 `torchrun` 的 `PET_*`。用 vcjob 跑 `torchrun` 时需要自己把这些变量映射成 `--rdzv-endpoint`。

### 3. 与 Volcano 的对接：podGroupPolicy

`TrainingRuntimeSpec.PodGroupPolicy` 有两个互斥的来源（`PodGroupPolicySource`）：`coscheduling`（scheduler-plugins 的 `scheduling.x-k8s.io` PodGroup，`ScheduleTimeoutSeconds`）和 `volcano`（`VolcanoPodGroupPolicySource`，唯一字段是 `NetworkTopology`，类型直接复用 Volcano 的 `volcanov1beta1.NetworkTopologySpec`）。

`trainer pkg/runtime/framework/plugins/volcano/volcano.go` 的 `Volcano.Build` 为 TrainJob 创建一个同名 `scheduling.volcano.sh/v1beta1` PodGroup：`minMember` 是所有 PodSet 的 count 之和（`totalMembers`），`minResources` 是各 PodSet 单 Pod 请求乘 count 的总和，`queue` 来自 runtime 模板或 TrainJob 上的 `scheduling.volcano.sh/queue-name` 注解（`QueueNameAnnotationKey`），`priorityClassName` 从 Pod 模板抄，`networkTopology` 从 `podGroupPolicy.volcano.networkTopology` 抄；`Volcano.EnforcePodGroupPolicy` 给每个 Pod 加 `scheduling.k8s.io/group-name` 注解。Pod 模板里还要写 `schedulerName: volcano`——这一行在 runtime 模板里。于是 Volcano 调度器看到的是一个标准的 PodGroup + 一组带注解的 Pod，和 vcjob 没有区别。作业挂起或结束时，Trainer 会把这个 PodGroup 删掉（`Volcano.Delete`），不让它继续占着队列里的 `minResources`；恢复运行时再重建。

**不装 Volcano 也能做 gang。**v2.4.0 可以改用 Kubernetes 原生的 `PodGroup`（[第六章第 4 节](#4-kubernetes-原生的-podgroup-拓扑约束)）：在 runtime 里写 `spec.scheduling`，Trainer 就为每个 TrainJob 建一个 `Workload` 和对应的 `PodGroup`，不写策略时默认是整个作业一个 gang。用之前注意三点：

- 这是 Alpha 功能：Trainer 要打开 `TrainJobWorkloadAwareScheduling`，集群要在 kube-apiserver 和 kube-scheduler 上打开 `GenericWorkload`，并启用 `scheduling.k8s.io/v1beta1`；
- `spec.scheduling` 与 `podGroupPolicy` 互斥，只能选一个；
- 作业里有先后依赖（`dependsOn`，例如先下载数据再训练）时，不能整个作业一个 gang：后面的 Job 要等前面的跑完才建，永远凑不齐。这时按 `replicatedJobs` 分组写。

### 4. 与 Kueue 的对接：suspend 与 runtimePatches

Kueue 侧只需要 TrainJob 带 `kueue.x-k8s.io/queue-name` 标签，并在 Kueue 配置的 `integrations.frameworks` 里启用 `trainer.kubeflow.org/trainjob`（`kueue apis/config/v1beta2/configuration_types.go` 的 `Integrations.Frameworks` 注释列出了全部可选值）。`kueue pkg/controller/jobs/trainjob/trainjob_controller.go` 做了两件事：

- `TrainJob.PodSets` 不读 TrainJob 自己，而是调用 Trainer 的 runtime 库（`kftrainerruntimecore`）把 TrainJob **渲染成它将要变成的 JobSet**，再从 JobSet 的 replicatedJobs 提取 PodSets——这样 Workload 的资源请求和最终 Pod 完全一致；
- `TrainJob.RunWithPodSetsInfo` 把准入时分到的 `nodeSelector` / `tolerations` / `schedulingGates` 写进 TrainJob 的 `spec.runtimePatches`（`RuntimePatch.Manager` 为 `kueue.x-k8s.io/manager`），而不是直接改 JobSet——因为 JobSet 是 Trainer controller 管的，Kueue 只能通过 TrainJob 提供的 patch 入口影响它。`TrainJobSpec.RuntimePatches` 这个字段的存在就是为了这类外部控制器。

之后 `Unsuspend` 把 `spec.suspend` 置为 `false`，Trainer controller 才创建 JobSet。整个过程里 Trainer 不知道 Kueue 存在，Kueue 也不碰 JobSet。

### 5. 弹性与故障恢复的边界

`torch.go` 顶部的 TODO 写着 "Add support for PyTorch elastic when JobSet supports Elastic Jobs"——v2.4.0 的 TrainJob 是固定 `numNodes`，`PET_NNODES` 是一个数不是范围，`minMember` 等于全部成员。弹性训练（`--nnodes=2:4`、`--max-restarts`）在这一版还表达不出来。故障恢复靠 JobSet 的 failure policy 和 `batch/v1` Job 的 `backoffLimit` 重建 Pod，checkpoint 的保存与恢复是训练脚本的事。

## 九、对照：Slurm 与 Ray

### 1. Slurm 内建的调度能力

| K8s 生态 | Slurm | 说明 |
|---|---|---|
| gang / minMember | sbatch -N `<nodes>` -n `<tasks>` | 作业天然是整体分配的；不存在"部分启动"这个概念 |
| PodGroup | job（一个 job step 集合） | srun 在已分配的节点上启动 step |
| Queue / ClusterQueue | partition | 节点分组 + 访问控制 + 默认限制；一个节点可属多个 partition |
| 配额 / cohort 借用 | association（account × user × partition）的 GrpTRES / MaxTRES；QOS 的 GrpTRES、抢占等级、UsageFactor |  |
| 公平共享（drf / fairSharing） | fairshare（多因子优先级里的一项，基于历史用量） |  |
| ResourceFlavor / GPU 型号 | GRES（gres.conf 定义 gpu:h100:8），--gres=gpu:h100:4 或 --gpus-per-node |  |
| 拓扑感知 | topology plugin（topology/tree, topology/block）+ topology.conf；--switches=1 要求同一交换机下 |  |
| binpack / 整机 | --exclusive（独占节点）；SelectType=select/cons_tres 的 CR_\* 参数 |  |
| 抢占 | PreemptType=preempt/qos 或 preempt/partition_prio<br/>PreemptMode=REQUEUE/SUSPEND/CANCEL<br/>GraceTime |  |
| 排队策略 | sched/backfill：在不推迟队头大作业开始时间的前提下用小作业填空隙——要求作业给 --time |  |

Table: K8s 生态的调度概念对到 Slurm 的词汇

Slurm 的 backfill 之所以有效，是因为每个作业都声明了**时限**（`--time`），调度器因此能算出"队头那个 256 卡作业最早什么时候能开始"，然后放心地在这之前把小作业塞进空隙。K8s 上的任务没有时限的概念（`activeDeadlineSeconds` 是上限不是估计），所以 Volcano 的 `backfill` action 只能填 BestEffort Pod，Kueue 的 `BestEffortFIFO` 只是跳过放不下的队头——两者都做不到 Slurm 意义上的 backfill。这是 K8s 生态相对 HPC 调度最大的差距之一。

另一处差距是 Slurm 的作业是**进程**而不是容器：`srun` 直接在节点上 fork，没有镜像拉取、没有 Pod 创建的延迟，rendezvous 靠 `SLURM_JOB_NODELIST` 等环境变量和 PMI，不需要 headless Service。代价是隔离弱、环境靠模块系统和容器插件（pyxis/enroot）补。

### 2. Slinky：把 Slurm 搬进 K8s 的两种方式

SchedMD 的 Slinky 项目有两个方向。检出里的 `slurm-operator` v1.3.0 是第一种：**在 K8s 里运行一个完整的 Slurm 集群**。`slurm-operator api/v1beta1/` 定义了 `slinky.slurm.net/v1beta1` 下的六个 CRD：`Controller`（slurmctld）、`NodeSet`（一组 slurmd Pod，即 Slurm 的计算节点；`NodeSetSpec.Replicas`、`Partition.Enabled` / `Partition.Config` 让每个 NodeSet 自动成为一个 partition）、`LoginSet`（登录节点，用户在这里 `sbatch`）、`Accounting`（slurmdbd）、`RestApi`（slurmrestd）、`Token`（JWT）。用户体验就是 `docs/usage/tutorial-pytorch.md` 里的样子：`kubectl cp` 一个 sbatch 脚本到 login Pod，`sbatch pytorch-sbatch.sh`，Slurm 在 NodeSet 的 Pod 里跑作业。K8s 在这里只是 Slurm 的"虚拟机管理器"：调度决定全部由 slurmctld 做，K8s 调度器只负责把 slurmd Pod 放到节点上——`NodeSetSpec.ScaleStrategy`（按固定副本数，或每个匹配节点一个 Pod）和 `docs/usage/autoscaling.md` 描述的 KEDA 联动让 NodeSet 按 Slurm 的排队指标伸缩，`docs/usage/topology.md` 描述 operator 如何按节点注解 `topology.slinky.slurm.net/spec` 更新已注册 Slurm 节点的拓扑（前提是 Slurm 侧已配置 `topology.yaml`）。v1.3.0 声明支持的 Kubernetes 是 1.35–1.37，用到 1.38 之前先看它的发布说明。

第二种方向是 `slurm-bridge`（不在检出里，`slurm-operator docs/versioning.md` 提到它是 Slinky 组件之一）：让 Slurm 的 slurmctld 充当 K8s 的调度器——Pod 作为 Slurm 作业排队，由 Slurm 决定放置，再回写到 K8s 绑定。它解决的是"团队已有 Slurm 的策略和习惯，但工作负载已经是容器"的问题。本文只到这一句为止，细节以该项目的文档为准。

### 3. Ray 与 KubeRay：两层调度

Ray 有自己的调度器：任务和 actor 在 Ray 集群内部按逻辑资源（`num_cpus`、`num_gpus`、自定义资源）分配到 worker，**placement group** 提供 gang 语义——一组 bundle 要么全部预留成功要么全部失败，`STRICT_PACK` / `PACK` / `SPREAD` / `STRICT_SPREAD` 策略表达"同一节点"或"分散"。所以在 Ray 的世界里，本篇讨论的 gang 和局部性问题在**Ray 集群内部**已经解决了——前提是 Ray 集群本身有足够的节点。

KubeRay 负责 Ray 集群本身（`kuberay ray-operator/apis/ray/v1/`）：`RayCluster`（`HeadGroupSpec` + `WorkerGroupSpecs[]`，每个 worker group 有 `Replicas` / `MinReplicas` / `MaxReplicas`、`RayStartParams`、Pod 模板）、`RayJob`（`RayClusterSpec` + `Entrypoint` + `SubmissionMode`，可选 `ShutdownAfterJobFinishes`）、`RayService`（Serving 用，《Serving 平台》）。于是 GPU 资源经过两层调度：

- **第一层**：K8s 调度器把 RayCluster 的 head / worker Pod 放到节点上（每个 Pod 请求 N 张 nvidia.com/gpu）
- **第二层**：Ray 调度器把任务 / actor / placement group 放到 worker 上（按 Pod 里可见的 GPU 数）

自动扩缩容也是两层：`RayClusterSpec.EnableInTreeAutoscaling` 启用 Ray autoscaler，它按 Ray 内部的资源需求（比如一个 placement group 等不到 bundle）在 `MinReplicas` ~ `MaxReplicas` 之间改 worker group 的 `Replicas`（`AutoscalerOptions.UpscalingMode` / `IdleTimeoutSeconds` 调节激进程度）；新增的 worker Pod 如果 Pending，再由 Cluster Autoscaler 扩 K8s 节点。两层的延迟叠加是 Ray 任务"扩容慢"的来源。

KubeRay 和本篇两条路线的接口：

- **接 Volcano 这类批调度器**：`--batch-scheduler` 启动参数（`kuberay ray-operator/main.go`，白名单在 `controllers/ray/batchscheduler/schedulermanager.go`）支持 `volcano`、`yunikorn`、`kai-scheduler`、`scheduler-plugins`（K8s 原生 WAS 走单独的 `KubernetesWAS` feature gate）。`volcano` 模式下 `kuberay ray-operator/controllers/ray/batchscheduler/volcano/volcano_scheduler.go` 为 RayCluster / RayJob 创建 PodGroup（`minMember` 为 head + 所有 worker group 的副本数：未开 autoscaling 时按 `Replicas`，开了按 `MinReplicas`；RayJob 的 submitter Pod 故意不算进去以免死锁），队列用 `volcano.sh/queue-name` 标签。
- **接 Kueue**：`ray.io/rayjob` / `ray.io/raycluster` / `ray.io/rayservice` 是 Kueue 的内置 integration，靠 `RayJobSpec.Suspend` / `RayClusterSpec.Suspend` 工作。`ManagedBy` 字段接受 `kueue.x-k8s.io/multikueue`，交给 Kueue 的多集群调度。

交给 Kueue 的 RayJob 有三条要求：

1. `shutdownAfterJobFinishes` 必须是 `true`；
2. 不要用 `clusterSelector` 指向已有的 RayCluster：提交不会被拒，但这样的 RayJob 不归 Kueue 管，不占配额也不排队；
3. 开了 `enableInTreeAutoscaling` 的，要加注解 `kueue.x-k8s.io/elastic-job: "true"`（对应的 `ElasticJobsViaWorkloadSlices` 是 Beta，默认开）：Ray 每次扩容，新增的 worker 都要重新过一次配额，配额不够时新 Pod 停在调度门控上。

## 十、回答核心问题：借用、抢占、等待

两个团队 A、B，各 16 卡配额，集群共 32 卡。A 提交一个 32 卡任务 T，此时 B 空闲。T 的三种可能结局——借到 B 的 16 卡跑起来（借用）、等 B 有任务时被收回（抢占/回收）、或一直等到 A 自己有 32 卡（等待，即永远不跑）——在三个系统里分别由什么配置决定：

![A、B 各 16 卡配额时 32 卡任务 T 的借用与回收：Volcano、Kueue、Slurm](/img/in-post/ai-job-scheduling-gang-queue-topology-borrow-reclaim.svg)

**说明**：

- 每格是集群的 32 张卡，虚线是两队配额的分界。① 是 T 提交的时刻，② ③ 是 B 随后提交一个 16 卡任务的两种配置。
- 默认的回收配置下（Volcano 已把 `proportion` 换成 `capacity`，其余不改），Volcano 和 Kueue 都让 T 借到 B 的 16 卡，B 来了任务也不收回；Slurm 不借，T 一直 Pending。
- 打开回收后，T 是整个被驱逐而不是只让出 16 卡：T 的 4 个 Pod 是一组，少一个就跑不了。
- 每个结果由哪些字段决定，见下表。

| | Volcano v1.16.1（capacity 插件） | Kueue v0.21.2 | Slurm |
|---|---|---|---|
| **借用**：T 能否用 B 的 16 卡 | Queue A: deserved 16, capability ≥ 32<br/>Queue B: deserved 16（reclaimable 默认 true）<br/>enqueue: minResources(32) ≤ A 的 realCapability → Inqueue；allocate 用到 B 的空闲 → T 运行 | CQ A: nominalQuota 16, borrowingLimit ≥ 16（或 null）<br/>CQ B: nominalQuota 16, lendingLimit ≥ 16（或 null）<br/>两者 cohortName 相同<br/>调度周期：A 的 nominal 16 + 从 B 借 16 → admitted | A、B 在同一 partition，各自 association 的 GrpTRES=gres/gpu=16 → T 超出 A 的 GrpTRES，永远 Pending（AssocGrpGRES）<br/>要允许借用，须不设 GrpTRES 而只靠 fairshare 排序，或用 QOS 的 GrpTRES 做软限（MaxTRESPerJob 仍是硬的） |
| **不借**：T 永远等 | Queue A: capability 16（或 B: guarantee 16）<br/>T 停在 Pending，PodGroup 事件写 queue resource quota insufficient | CQ A: borrowingLimit 0 或 B: lendingLimit 0，或不设 cohortName<br/>Workload 停在 Pending，reason ExceedsMaxQuota（32 > 16 + 0） | GrpTRES=gres/gpu=16（默认行为）<br/>squeue 显示 AssocGrpGRES |
| **回收**：B 提交任务时 T 会怎样 | actions 含 reclaim：B 的 Job 饥饿 → 在 A 超出 deserved 的部分选受害者；但 gang 插件不允许把 T 打到 minMember 以下 → task 级 reclaim 找不到受害者，T 继续跑、B 等<br/>用 gangreclaim action（allowWholeBundle）→ 整个 T 被驱逐，B 的任务上；T 回 Pending<br/>前提是 B 的 PodGroup 先到 Inqueue，见下面说明 2 | B 的 Workload 在自己 nominal 内但配额被 A 借走 → CQ B preemption.reclaimWithinCohort: LowerPriority 或 Any → 选 T 为受害者（Evicted: Preempted，Preempted: InCohortReclamation）→ T 整个被 suspend、Pod 删除、回队列；B 的任务准入<br/>T 之后要么等 A 有 32 卡（不可能），要么 B 空了再借 | PreemptType=preempt/qos，B 的 QOS 可抢 A 的 QOS：T 被 REQUEUE（回队列重排）或 SUSPEND（挂起）；GraceTime 给 T 存 checkpoint 的时间<br/>不配抢占则 B 等 T 跑完 |
| **不回收**：B 也等 | 不加 reclaim / gangreclaim；或 Queue A reclaimable: false | CQ B preemption.reclaimWithinCohort: Never（默认）<br/>B 的 Workload 停在 WaitingForQuota 直到 T 结束 | 不配 PreemptType |

Table: 借用、抢占、等待在三个系统里的配置

**说明**：

1. **默认值差异很大。** Volcano 默认 `reclaimable: true` 但默认 actions 不含 `reclaim`；Kueue 默认允许借用（`borrowingLimit`/`lendingLimit` 为 null）但默认 `reclaimWithinCohort: Never`；Slurm 默认是硬配额（`GrpTRES`）根本不借。同一个"两队列各 16 卡"的意图，三个系统不配置时的行为分别是：Volcano 借了不还、Kueue 借了不还、Slurm 不借。
2. **Volcano 的回收受 gang 保护。** 一个 `minAvailable == replicas` 的任务在 task 级 reclaim 下事实上不可回收。要让"借来的一定会被收回"成立，Volcano 必须用 `gangreclaim`，或者接受 T 把 `minAvailable` 设得比 replicas 小（弹性训练）。另外，`reclaim` 和 `gangreclaim` 都跳过还在 `Pending` 的 PodGroup，而默认的 `overcommit` 插件按总量的 1.2 倍判断能否入队：T 占满 32 卡时只剩 `32 × 1.2 - 32 = 6.4`，放不下 B 的 16 卡，B 停在 `Pending`，回收不会发生。要让 B 能入队，把 `overcommit-factor` 调到 1.5 以上，或从 actions 里去掉 `enqueue`。
3. **回收之后 T 的命运不同。** Kueue 和 Slurm（REQUEUE）把 T 放回队列，它重新排队并可能在 B 空闲时再次借到；Volcano 的 gangreclaim 同样让 PodGroup 回到 Pending。三者都不保证 T 的进度——那是 checkpoint 的事。Slurm 的 `SUSPEND` 模式是唯一能保住进程状态的（SIGSTOP 而不是 kill），但 GPU 显存不会释放，对 GPU 任务基本没有意义。

更具体的建议：如果 A 团队的 32 卡任务是常态而不是偶然，"两个 16 卡队列"本身就是错的配额设计。Kueue 里可以让 cohort 层持有一份共享配额：这 32 张卡分成 A 8、B 8、cohort 16，谁有大任务谁去借，代价是两队各自的保底从 16 降到 8；或者用 fair sharing 让借用按份额自动平衡；Volcano 里 A、B 都设 `deserved: 16`，B **不要设 `guarantee`**：保底的卡空着也不外借，B 只要留一张，A 最多就只有 31 张，32 卡任务永远起不来。要保护 B，靠的是它来任务时能把借出的卡收回来（`deserved` 加 `gangreclaim`，并让 B 能入队，见上面说明 2）。配额系统能表达的远不止硬上限，把它当硬上限用是最常见的浪费来源。

## 十一、代价与边界

### 1. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎需求 | K8s 空缺 | 平台机制 | 代价 |
|---|---|---|---|
| 一组进程同时起（all-or-nothing） | 逐 Pod 调度，无"组"的概念（WAS 的 PodGroup 在 v1.38 是 Beta，默认关） | Volcano PodGroup.minMember + allocate 的模拟/提交 | 等待时间：大任务要凑齐才能开始，集群空转等它 |
| ^^ | ^^ | Kueue Workload.podSets + suspend 准入 | Kueue 只保证配额，不保证节点放得下（需 TAS / waitForPodsReady） |
| 多团队共用、保底可借可收 | ResourceQuota 是命名空间硬上限，无排队 | Volcano Queue capability/deserved/guarantee + reclaim | 借出的资源收回等于抢占，被抢者丢 checkpoint 间隔的进度 |
| ^^ | ^^ | Kueue ClusterQueue nominal/borrowing/lendingLimit + cohort | 两套优先级（Pod 级 / Workload 级）要对齐 |
| ^^ | ^^ | Volcano 默认不 reclaim；Kueue 默认不 reclaimWithinCohort | 默认值下"借了不还" |
| 同机 8 卡、同 rack 32 卡 | node affinity 只能指定值，不能"同一个"；原生 PodGroup 的拓扑约束默认关 | Volcano HyperNode + network-topology-aware | 等待更久：满足拓扑的域比满足数量的节点少得多 |
| ^^ | ^^ | Kueue Topology + TAS 注解 → 精确 nodeSelector | Kueue 要跟踪全部 Pod/节点，内存与延迟上升；标签必须正确 |
| 抢占要以任务为单位、留存盘时间 | PriorityClass 抢占是 Pod 级的 | Volcano gang 插件禁止打到 minMember 以下；gangpreempt | task 级抢占形同禁用；整任务抢占代价大 |
| ^^ | ^^ | Kueue Workload 级抢占 + WorkloadPriorityClass | Pod PriorityClass 仍可绕过 Kueue 在节点上抢占 |
| 云上节点不够时先扩容再启动 | Cluster Autoscaler 按 Pending Pod 逐个扩 | Kueue AdmissionCheck + ProvisioningRequest | 多一次往返：扩容完成前 Workload 占着配额不跑 |
| torchrun 需要稳定的 rendezvous | Pod IP 不稳定 | JobSet headless Service + hostname/subdomain；Trainer 注入 `PET_*` | 一个 TrainJob 多一个 Service 与一组 DNS 记录 |

Table: 机制线上的这一段：调度

### 2. 每个机制引入的新问题

**gang 让集群更空。** 一个 32 卡任务在等待凑齐的过程中，已经空出来的 3 台整机 24 张卡不能给它，也不该给别的大任务（否则它永远凑不齐）。Volcano 的 `backfill` 只能填 BestEffort Pod；Kueue 的 `BestEffortFIFO` 会让小任务插队，代价是大任务饥饿，`StrictFIFO` 反过来。没有作业时限的估计，K8s 生态做不到 Slurm 式的 backfill。一个实际的缓解是按任务规模分队列：大任务队列 `StrictFIFO`、小任务队列 `BestEffortFIFO`，配额上给大任务队列保底。

**准入控制不等于调度。** Kueue 按配额准入的 Workload 可能在节点上放不下——碎片、taint、DaemonSet 占用、非 Kueue 管理的 Pod。`waitForPodsReady` 是事后补救，TAS 是事前保证但代价不小（跟踪全集群 Pod）。一个折中是把所有 GPU 节点都交给 Kueue 管（不让非 Kueue 的 Pod 请求 GPU），让配额加法与节点实况一致。

**换调度器的运维成本。** Volcano 接管全部 Pod 意味着推理服务、系统组件也走它；按 `schedulerName` 分流则要保证两个调度器不会对同一批节点的资源做出冲突的决定（它们各自的缓存不知道对方的分配，直到绑定写回 API server）。这是 Volcano 用于混合集群时最常见的坑。

**拓扑约束是双刃剑。** `hard` 模式 / `podset-required-topology` 让任务等到一个完整的域为止，在一个跑满的集群里可能等几小时；`soft` / `preferred` 可能在高峰期把任务放到跨 spine 的位置，性能掉一半却不报错。合理的做法是对 TP 组用 hard（同机），对 DP/PP 用 preferred（同 rack），并在指标里暴露"实际落在了第几层"。

**抢占与 checkpoint 的耦合。** 平台开启抢占之后，训练脚本必须处理 SIGTERM、checkpoint 间隔必须适配、`terminationGracePeriodSeconds` 必须够长——这三件事分属训练代码、训练配置和平台配置三个地方，任何一个没跟上，抢占就从"提高集群利用率"变成"浪费 GPU 时"。

**这一层不该做的事。** 调度器不负责 GPU 的切分（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）、不负责 RDMA 网卡的分配（[《RDMA 进容器》](/rdma-networking-in-containers.html)，那是 device plugin 和 Multus 的事，调度器只看资源计数）、不负责推理服务的扩缩容（《Serving 平台》，那是 HPA/KEDA）。把这些塞进调度器插件是常见的过度设计。

## 十二、实践：mini-platform/sched/

本篇给练手项目加一个 `sched/` 目录：Kueue 的两队列 cohort、一个 2 节点 DDP 的 TrainJob、同一任务的 Volcano 版本，以及观察 suspended → admitted 的方法。硬件要求：两个各有至少一张 GPU 的节点（`numProcPerNode: 1`）。下面的配额按这 2 张卡写：每队 1 张，任务要 2 张，等于把第十章的"每队 16 卡、任务 32 卡"按比例缩小。

```text title="mini-platform/sched/ 目录"
mini-platform/sched/
  kueue/flavor.yaml            ResourceFlavor（按 GPU 型号标签选节点）
  kueue/clusterqueue-a.yaml    团队 A：nominal 1 卡，可借可贷
  kueue/clusterqueue-b.yaml    团队 B：nominal 1 卡，只贷不借
  kueue/localqueue.yaml        两个命名空间各一个 LocalQueue
  trainjob-ddp.yaml            2 节点 PyTorch DDP TrainJob，挂到 team-a 的队列
  volcano/vcjob.yaml           同一任务的 Volcano Job（minAvailable=2）
```

### 1. Kueue：flavor、两个 ClusterQueue、LocalQueue

安装 Kueue v0.21.2 后（Helm 或 manifests，以官方安装文档为准），在 Kueue 的 ConfigMap 配置里确认 `integrations.frameworks` 包含 `trainer.kubeflow.org/trainjob` 和 `jobset.x-k8s.io/jobset`。

`sched/kueue/flavor.yaml`：

```yaml title="sched/kueue/flavor.yaml"
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata:
  name: gpu-default
spec:
  nodeLabels:
    nvidia.com/gpu.present: "true"
  tolerations:
  - key: nvidia.com/gpu
    operator: Exists
    effect: NoSchedule
```

`nvidia.com/gpu.present` 是 GPU Feature Discovery 打的标签（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）；生产里通常按 `nvidia.com/gpu.product` 为每种卡建一个 flavor。

`sched/kueue/clusterqueue-a.yaml`：

```yaml title="sched/kueue/clusterqueue-a.yaml"
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: team-a
spec:
  cohortName: gpu-pool
  namespaceSelector:
    matchLabels:
      team: a
  queueingStrategy: BestEffortFIFO
  preemption:
    withinClusterQueue: LowerPriority
    reclaimWithinCohort: Any
    borrowWithinCohort:
      policy: Never
  resourceGroups:
  - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
    flavors:
    - name: gpu-default
      resources:
      - name: cpu
        nominalQuota: 128
      - name: memory
        nominalQuota: 512Gi
      - name: nvidia.com/gpu
        nominalQuota: 1
        borrowingLimit: 1
        lendingLimit: 1
```

`sched/kueue/clusterqueue-b.yaml`——B 团队保守：把自己的全部 nominal 借出去，但自己不借别人的：

```yaml title="sched/kueue/clusterqueue-b.yaml"
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: team-b
spec:
  cohortName: gpu-pool
  namespaceSelector:
    matchLabels:
      team: b
  queueingStrategy: StrictFIFO
  preemption:
    withinClusterQueue: Never
    reclaimWithinCohort: Any
  resourceGroups:
  - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
    flavors:
    - name: gpu-default
      resources:
      - name: cpu
        nominalQuota: 128
      - name: memory
        nominalQuota: 512Gi
      - name: nvidia.com/gpu
        nominalQuota: 1
        borrowingLimit: 0
        lendingLimit: 1
```

`sched/kueue/localqueue.yaml`（命名空间要先建好并打上 `team` 标签）：

```yaml title="sched/kueue/localqueue.yaml"
apiVersion: v1
kind: Namespace
metadata:
  name: team-a
  labels:
    team: a
---
apiVersion: v1
kind: Namespace
metadata:
  name: team-b
  labels:
    team: b
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata:
  name: gpu
  namespace: team-a
spec:
  clusterQueue: team-a
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata:
  name: gpu
  namespace: team-b
spec:
  clusterQueue: team-b
```

这组配置对应第十章的"借用 + 回收"一行：A 可以借到 B 的 1 张卡（`borrowingLimit: 1` + B 的 `lendingLimit: 1`），B 提交任务时 `reclaimWithinCohort: Any` 让 B 无视优先级把自己的 nominal 抢回来。

### 2. TrainJob：2 节点 DDP

安装 Kubeflow Trainer v2.4.0（它依赖 JobSet），随包安装的 `torch-distributed` ClusterTrainingRuntime 可以直接用。`sched/trainjob-ddp.yaml`：

```yaml title="sched/trainjob-ddp.yaml：2 节点 DDP"
apiVersion: trainer.kubeflow.org/v1alpha1
kind: TrainJob
metadata:
  name: ddp-2node
  namespace: team-a
  labels:
    kueue.x-k8s.io/queue-name: gpu
spec:
  runtimeRef:
    name: torch-distributed
    kind: ClusterTrainingRuntime
  trainer:
    image: pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime
    numNodes: 2
    numProcPerNode: 1
    command: ["torchrun"]
    args:
    - "--no-python"
    - "python"
    - "-c"
    - |
      import os, time, torch, torch.distributed as dist
      dist.init_process_group("nccl")
      rank, world = dist.get_rank(), dist.get_world_size()
      torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
      x = torch.ones(1, device="cuda") * rank
      dist.all_reduce(x)
      print(f"rank {rank}/{world} on {os.uname().nodename}: all_reduce -> {x.item()}", flush=True)
      time.sleep(600)
      dist.destroy_process_group()
    resourcesPerNode:
      requests:
        cpu: "4"
        memory: 16Gi
        nvidia.com/gpu: "1"
      limits:
        nvidia.com/gpu: "1"
```

`command: ["torchrun"]` 加 `args: ["--no-python", "python", "-c", "<脚本>"]`：torchrun 自己没有 `-c` 选项，`--no-python` 让它把后面的 `python -c "<脚本>"` 当作可执行程序在每个进程里直接运行，`--nnodes` / `--nproc-per-node` / `--node-rank` / `--master-addr` / `--master-port` 全部来自 Trainer 注入的 `PET_*`。期望输出是每个 rank 一行 `all_reduce -> 1.0`（0 + 1）。`time.sleep(600)` 让任务多占 10 分钟卡，留出时间看下一节的借用与回收。

### 3. 观察 suspended → admitted

提交后马上看：

```console title="提交后：suspend 为 true、Workload 排队（示意）"
$ kubectl apply -f sched/trainjob-ddp.yaml
$ kubectl -n team-a get trainjob ddp-2node -o jsonpath='{.spec.suspend}{"\n"}'
true
$ kubectl -n team-a get workloads
NAME                      QUEUE   RESERVED IN   ADMITTED   FINISHED   AGE
trainjob-ddp-2node-7f2c1  gpu                                         3s
```

Kueue 的 webhook 已经把 `suspend` 翻成 `true`，Workload 已创建但 `RESERVED IN` 为空——还在排队。如果此时 A、B 各有一个 1 卡任务在跑，2 张卡都被占着，`describe` 会告诉你原因（消息格式来自 `flavorassigner.go`，以下为示意）：

```console title="describe workload：配额不够的原因（示意）"
$ kubectl -n team-a describe workload trainjob-ddp-2node-7f2c1
...
Status:
  Conditions:
    Type:     QuotaReserved
    Status:   False
    Reason:   WaitingForQuota
    Message:  couldn't assign flavors to pod set node: insufficient unused quota for nvidia.com/gpu in flavor gpu-default, 2 more needed
```

配额够时，几秒内：

```console title="配额够时：Workload 已准入、suspend 变 false（示意）"
$ kubectl -n team-a get workloads
NAME                      QUEUE   RESERVED IN   ADMITTED   FINISHED   AGE
trainjob-ddp-2node-7f2c1  gpu     team-a        True                  9s
$ kubectl -n team-a get trainjob ddp-2node -o jsonpath='{.spec.suspend}{"\n"}'
false
$ kubectl -n team-a get pods -l jobset.sigs.k8s.io/jobset-name=ddp-2node
NAME                       READY   STATUS    RESTARTS   AGE
ddp-2node-node-0-0-xxxxx   1/1     Running   0          20s
ddp-2node-node-0-1-xxxxx   1/1     Running   0          20s
$ kubectl -n team-a get workload trainjob-ddp-2node-7f2c1 -o jsonpath='{.status.admission.podSetAssignments[0].flavors}{"\n"}'
{"cpu":"gpu-default","memory":"gpu-default","nvidia.com/gpu":"gpu-default"}
```

`status.admission.podSetAssignments[].flavors` 记录了每种资源用了哪个 flavor。这个任务用 2 张卡，A 的 nominal 只有 1 张，另一张借自 B，所以 `kubectl get clusterqueue team-a -o yaml` 的 `status.flavorsUsage[].resources[].borrowed` 是 1。

要看到"借用后被回收"，趁它还在 `sleep`，把 `trainjob-ddp.yaml` 复制一份，`namespace` 改成 `team-b`、`numNodes` 改成 1 再提交：

- B 的任务要 1 张卡，在自己的 nominal 之内，但这张卡被 A 借走了，于是 `reclaimWithinCohort: Any` 选中 A 的 Workload 驱逐。
- team-a 的 Workload 出现 `Evicted`（reason `Preempted`）与 `Preempted`（reason `InCohortReclamation`）condition，TrainJob 的 `suspend` 回到 `true`，两个 Pod 都被删掉。
- B 的任务准入。A 的任务要 2 张卡，现在只剩 1 张，留在队列里，等 B 的任务结束后再次准入。

一个常见的坑：Kueue 只在 `suspend` 状态下能改 TrainJob 的 `runtimePatches`（`RunWithPodSetsInfo` 的注释写了这是 Trainer webhook 的要求）。如果你手工创建了 `suspend: false` 的 TrainJob 而 Kueue 的 webhook 没生效（比如 integration 没启用），它会绕过 Kueue 直接跑起来——`kubectl get workloads` 为空就是这种情况的信号。

### 4. Volcano 对照：同一任务的 vcjob

换到 Volcano（另一个集群或先卸载 Kueue 的 webhook，两者对 `suspend` 的处理不冲突，但不要让同一个任务同时被两边排队）。先建队列：

```yaml title="Volcano Queue：team-a"
apiVersion: scheduling.volcano.sh/v1beta1
kind: Queue
metadata:
  name: team-a
spec:
  weight: 1
  reclaimable: true
  deserved:
    nvidia.com/gpu: "1"
  capability:
    nvidia.com/gpu: "2"
---
apiVersion: scheduling.volcano.sh/v1beta1
kind: Queue
metadata:
  name: team-b
spec:
  weight: 1
  reclaimable: true
  deserved:
    nvidia.com/gpu: "1"
```

team-b 没有设 `guarantee`。[第三章第 4 节](#4-queue-的三个配额语义)讲过，保底的卡空着也不外借：这里给 team-b 设 `guarantee: 1`，team-a 最多只能用到 `2 - 1 = 1` 张卡，下面这个 2 卡任务会一直停在 `Pending`。

`deserved` / `capability` / `guarantee` 需要调度器配置启用 `capacity` 插件（替换默认的 `proportion`）并加上 `reclaim` action，否则 `deserved` 无人解释。`sched/volcano/vcjob.yaml`：

```yaml title="sched/volcano/vcjob.yaml"
apiVersion: batch.volcano.sh/v1alpha1
kind: Job
metadata:
  name: ddp-2node
  namespace: team-a
spec:
  schedulerName: volcano
  queue: team-a
  minAvailable: 2
  plugins:
    pytorch: ["--master=master", "--worker=worker", "--port=29500"]
  policies:
  - event: PodEvicted
    action: RestartJob
  tasks:
  - name: master
    replicas: 1
    policies:
    - event: TaskCompleted
      action: CompleteJob
    template:
      spec:
        restartPolicy: OnFailure
        containers:
        - name: pytorch
          image: pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime
          command: ["sh", "-c"]
          args:
          - >-
            torchrun --nnodes=2 --nproc-per-node=1 --node-rank=$RANK
            --rdzv-backend=c10d --rdzv-endpoint=$MASTER_ADDR:$MASTER_PORT
            --no-python python -c "import os, torch, torch.distributed as dist;
            dist.init_process_group('nccl');
            r, w = dist.get_rank(), dist.get_world_size();
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']));
            x = torch.ones(1, device='cuda') * r; dist.all_reduce(x);
            print(f'rank {r}/{w} on {os.uname().nodename}: all_reduce -> {x.item()}', flush=True);
            dist.destroy_process_group()"
          resources:
            limits:
              nvidia.com/gpu: "1"
  - name: worker
    replicas: 1
    template:
      spec:
        restartPolicy: OnFailure
        containers:
        - name: pytorch
          image: pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime
          command: ["sh", "-c"]
          args:
          - >-
            torchrun --nnodes=2 --nproc-per-node=1 --node-rank=$RANK
            --rdzv-backend=c10d --rdzv-endpoint=$MASTER_ADDR:$MASTER_PORT
            --no-python python -c "import os, torch, torch.distributed as dist;
            dist.init_process_group('nccl');
            r, w = dist.get_rank(), dist.get_world_size();
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']));
            x = torch.ones(1, device='cuda') * r; dist.all_reduce(x);
            print(f'rank {r}/{w} on {os.uname().nodename}: all_reduce -> {x.item()}', flush=True);
            dist.destroy_process_group()"
          resources:
            limits:
              nvidia.com/gpu: "1"
```

对比两份 YAML 能看到两种对象模型的差别：TrainJob 只写 `numNodes: 2`，节点角色、rendezvous、环境变量都由 runtime 决定；vcjob 要自己分 `master` / `worker` 两个 task，用 `pytorch` 插件注入 `MASTER_ADDR` / `MASTER_PORT` / `RANK`（`WORLD_SIZE` 也会注入，但这里让 torchrun 按 `--nnodes` × `--nproc-per-node` 自己算），再手工拼 `--rdzv-endpoint`。gang 的表达是 `minAvailable: 2`；观察方式是：

```console title="观察 PodGroup 与 vcjob 状态（示意）"
$ kubectl -n team-a get podgroup
NAME                 STATUS    MINMEMBER   RUNNINGS   AGE
ddp-2node-<uid>      Running   2           2          15s
$ kubectl -n team-a get vcjob ddp-2node -o jsonpath='{.status.state.phase}{"\n"}'
Running
```

如果 2 张 GPU 里只有一张空闲，任务起不来，停在哪个 Phase 决定去哪里看原因：

- **`Pending`**：队列配额不够，或集群剩余资源放不下 `minResources`。这个 2 卡集群属于后者：默认启用的 `overcommit` 插件按总量的 1.2 倍算，`2 × 1.2 - 1 = 1.4`，小于 2，不让入队。此时 vcjob 还没有 Pod，原因在 `kubectl describe podgroup` 的事件里：配额不够写 `queue resource quota insufficient`，集群资源不够写 `resource in cluster is overused`。
- **`Inqueue`**：入队时算下来放得下，但 allocate 在节点上凑不齐，大集群里碎片多时常见。此时 Pod 已经创建，一个都不会被绑定，原因在 `Unschedulable` condition 里，形如 `1/2 tasks in gang unschedulable: pod group is not ready, 1 Pending, ...`。

两种情况下都没有 Pod 占着卡。这是和 Kueue + kube-scheduler 组合（Pod 可能创建出来一个 Running 一个 Pending）最直观的区别。

也可以不用 vcjob，让 Trainer 的 runtime 生成 Volcano PodGroup：复制 `torch-distributed` 为一个新的 ClusterTrainingRuntime，加上 `spec.podGroupPolicy.volcano: {}`、在 `spec.template.metadata.annotations` 写 `scheduling.volcano.sh/queue-name: team-a`、在 Pod 模板写 `schedulerName: volcano`，TrainJob 本身不用改——第八章第 3 节讲的就是这条路。

## 十三、本文小结

### 1. 要点回顾

- **死锁**：kube-scheduler 逐 Pod 决定；32 卡任务凑不齐 → 已起的 Pod 空转等 rendezvous 超时 → 重建后再空转，直到 `backoffLimit` 用完；两个大任务互相卡死
- **gang**：一组 Pod 要么 ≥ minMember 个同时调度，要么都不；必须在调度器/准入层做，应用重试无效；K8s 原生的 WAS（`scheduling.k8s.io/v1beta1` PodGroup）在 v1.38 是 Beta，默认关，没有队列和配额
- **Volcano**
  - Job → PodGroup(minMember) → Queue；周期 Session，actions enqueue/allocate/preempt/reclaim/backfill + tiers of plugins
  - allocate 在 Statement 上逐个模拟 task，JobReady 才 Commit；gang 插件禁止把 Job 抢到 minMember 以下（→ gangpreempt/gangreclaim）
- **Queue 配额**：guarantee ≤ deserved ≤ capability：保底 / 可借可收 / 上限；capacity 插件解释，reclaim action 执行回收；reclaimable 默认 true
- **Kueue**
  - 不换调度器，webhook 置 suspend=true；Workload(podSets) → LocalQueue → ClusterQueue(ResourceFlavor 配额) → admitted → unsuspend
  - cohort 借用：nominalQuota / borrowingLimit / lendingLimit；抢占三开关 withinClusterQueue / reclaimWithinCohort / borrowWithinCohort
  - AdmissionCheck + ProvisioningRequest 先扩容再准入；waitForPodsReady 做时间维度的 all-or-nothing
- **哲学**：Volcano 在 Pod 之后做节点级 gang；Kueue 在 Pod 之前做配额级 gang；TAS 让 Kueue 也做节点级放置
- **拓扑**
  - Kueue `Topology(levels[].nodeLabel)` + `ResourceFlavor.topologyName` + `podset-required/preferred/unconstrained-topology` 注解
  - Volcano `HyperNode(tier, members)` + `PodGroup.networkTopology(hard/soft, highestTierAllowed)` + network-topology-aware 插件
  - 原生 `PodGroup.schedulingConstraints.topology`：一条硬约束，放不下整组等；v1.38 Beta，默认关
  - 标签来自云厂商 / GFD 的 `nvidia.com/gpu.clique` / UFM 发现 / 手工；没有正确标签拓扑感知等于零
- **抢占**：代价 = `N_gpu` × (距上次 checkpoint 时间 + 重启时间)；以整任务为单位；grace period 覆盖一次 checkpoint；优先级只在 Workload 层表达
- **Trainer**
  - TrainJob(numNodes, resourcesPerNode) + (Cluster)TrainingRuntime(mlPolicy.torch, podGroupPolicy, JobSetSpec) → JobSet
  - torch 插件注入 `PET_NNODES/NPROC_PER_NODE/NODE_RANK/MASTER_ADDR/MASTER_PORT`；`MASTER_ADDR = <job>-node-0-0.<job>`（headless Service）
  - `podGroupPolicy.volcano` → PodGroup；`kueue.x-k8s.io/queue-name` → Kueue 经 runtimePatches 写 nodeSelector 再 unsuspend
- **Slurm**
  - partition / association GrpTRES / QOS 抢占 / GRES / `--exclusive` / `topology.conf` / backfill（靠 `--time`）；K8s 生态缺时限估计故无真 backfill
  - Slinky slurm-operator：Controller/NodeSet/LoginSet/Accounting/RestApi/Token 在 K8s 里跑 Slurm；slurm-bridge 让 Slurm 当 K8s 调度器
- **Ray**：placement group 在 Ray 内做 gang；KubeRay RayCluster/RayJob 管 Pod；两层调度、两层扩缩容；`--batch-scheduler=volcano` 生成 PodGroup
- **核心问题**
  - 借用：Volcano capability>deserved / Kueue borrowingLimit+lendingLimit / Slurm 默认 GrpTRES 不借
  - 回收：Volcano reclaim（gang 保护→gangreclaim）/ Kueue reclaimWithinCohort / Slurm PreemptType=preempt/qos
  - 默认值：Volcano 借了不还、Kueue 借了不还、Slurm 不借

### 2. 本篇涉及的源码与 CRD 位置

| 项目（版本） | 路径 | 类型 / 字段 / 函数 |
|---|---|---|
| Volcano v1.16.1 | `staging/src/volcano.sh/apis/pkg/apis/scheduling/v1beta1/types.go` | `PodGroupSpec.MinMember` / `MinTaskMember` / `Queue` / `PriorityClassName` / `MinResources` / `NetworkTopology` / `SubGroupPolicy`<br/>`NetworkTopologySpec.Mode` / `HighestTierAllowed` / `HighestTierName`<br/>`PodGroupPhase`（`Pending` / `Inqueue` / `Running` / `Unknown` / `Completed`）<br/>`QueueSpec.Weight` / `Capability` / `Reclaimable` / `Guarantee` / `Deserved` / `Priority` / `Parent` / `DequeueStrategy` |
|  | `scheduling/v1beta1/labels.go` | `KubeGroupNameAnnotationKey`（`scheduling.k8s.io/group-name`）、`QueueNameAnnotationKey`（`scheduling.volcano.sh/queue-name`）、`PodPreemptable`（`volcano.sh/preemptable`） |
|  | `batch/v1alpha1/job.go`、`register.go` | `JobSpec.SchedulerName` / `MinAvailable` / `Tasks` / `Plugins` / `Policies` / `Queue` / `PriorityClassName` / `NetworkTopology`<br/>`TaskSpec.Replicas` / `MinAvailable` / `Template`<br/>`GroupName = batch.volcano.sh` |
|  | `topology/v1alpha1/hypernode_types.go`、`labels.go` | `HyperNodeSpec.Tier` / `TierName` / `Members`<br/>`MemberSpec.Type` / `Selector`（`ExactMatch` / `RegexMatch` / `LabelMatch`）<br/>`volcano.sh/network-topology-mode` |
|  | `pkg/scheduler/actions/{enqueue,allocate,preempt,reclaim,backfill,gangpreempt,gangreclaim,shuffle}` | `enqueue.Action.Execute`（`JobEnqueueable` → `PodGroupInqueue`）<br/>`allocate.Action.Execute` / `allocateForJob` / `selectBestHyperNodeForJob`<br/>`preempt.Action.Execute`（`JobStarving`、`ContainsNetworkTopology` 跳过）<br/>`reclaim.Action.Execute`（`Queue.Reclaimable`、`Statement.Evict` / `Pipeline`）<br/>`gangreclaim.AllowWholeBundleKey` |
|  | `pkg/scheduler/framework/statement.go` | `Statement.Allocate` / `Pipeline` / `Evict` / `Commit` / `Discard` |
|  | `pkg/scheduler/plugins/gang/gang.go` | `gangPlugin.OnSessionOpen`：`AddJobValidFn` / `AddJobReadyFn` / `AddJobPipelinedFn` / `AddJobOrderFn` / `AddJobStarvingFns` / `AddPreemptableFn` / `AddReclaimableFn`；`OnSessionClose` 写 `Unschedulable` |
|  | `pkg/scheduler/plugins/capacity/capacity.go` | `capacityPlugin.buildQueueAttrs`（`deserved` / `capability` / `guarantee` / `realCapability`）、`checkDeservedExceedance` |
|  | `pkg/scheduler/plugins/{priority,drf,binpack,proportion}` | `PluginName`；`binpack.weight` / `binpack.resources` |
|  | `pkg/scheduler/plugins/network-topology-aware/network_topology_aware.go` | `PluginName = network-topology-aware`<br/>`AddHyperNodeGradientForJobFn`<br/>参数 `weight`、`hypernode.binpack.*`、`hypernode.binpack.normal-pod.fading` |
|  | `pkg/scheduler/api/queue_info.go` | `QueueInfo.Reclaimable`（默认 true） |
|  | `pkg/controllers/job/job_controller_actions.go`；`pkg/controllers/podgroup/pg_controller_handler.go` | `createOrUpdatePodGroup`；Pod 无 group-name 注解时自动建 PodGroup |
|  | `pkg/controllers/job/plugins/` | `factory.go`（`ssh` / `env` / `svc` / `pytorch`）<br/>`distributed-framework/pytorch/pytorch.go`（`MASTER_ADDR` / `MASTER_PORT` / `WORLD_SIZE` / `RANK`，`DefaultPort = 23456`）<br/>`svc/svc.go`（headless Service、`Hostname` / `Subdomain`） |
|  | `installer/helm/chart/volcano/config/volcano-scheduler.conf`；`docs/design/capacity-scheduling.md`、`Network Topology Aware Scheduling.md`、`hyperNode-auto-discovery.md` | 默认 actions / tiers<br/>三个配额语义的定义<br/>HyperNode / tier 定义<br/>拓扑发现 |
| Kueue v0.21.2 | `apis/kueue/v1beta2/clusterqueue_types.go` | `ClusterQueueSpec.ResourceGroups` / `CohortName` / `QueueingStrategy` / `NamespaceSelector` / `FlavorFungibility` / `Preemption` / `AdmissionChecksStrategy` / `StopPolicy` / `FairSharing`<br/>`ResourceQuota.NominalQuota` / `BorrowingLimit` / `LendingLimit`<br/>`ClusterQueuePreemption.ReclaimWithinCohort` / `BorrowWithinCohort` / `WithinClusterQueue`<br/>`StrictFIFO` / `BestEffortFIFO` |
|  | `apis/kueue/v1beta2/{resourceflavor,localqueue,cohort,workload,workloadpriorityclass,admissioncheck,provisioningrequestconfig,fairsharing}_types.go` | `ResourceFlavorSpec.NodeLabels` / `NodeTaints` / `Tolerations` / `TopologyName`<br/>`LocalQueueSpec.ClusterQueue`<br/>`CohortSpec.ParentName` / `ResourceGroups`<br/>`WorkloadSpec.PodSets` / `QueueName` / `PriorityClassRef`<br/>`PodSet.Count` / `MinCount` / `TopologyRequest`<br/>`Admission.PodSetAssignments[].Flavors` / `TopologyAssignment`<br/>condition `QuotaReserved` / `Admitted` / `Evicted` / `Preempted` 与 reason `WaitingForQuota` / `NoMatchingFlavor` / `ExceedsMaxQuota` / `TopologyPlacementFailed` / `InCohortReclamation` / `InCohortReclaimWhileBorrowing`<br/>`WorkloadPriorityClass.Value`<br/>`AdmissionCheckSpec.ControllerName`<br/>`ProvisioningRequestControllerName`<br/>`ProvisioningRequestConfigSpec.ProvisioningClassName` / `ManagedResources` / `RetryStrategy`<br/>`FairSharing.Weight` |
|  | `apis/kueue/v1beta2/topology_types.go` | `TopologySpec.Levels[].NodeLabel`<br/>`PodSetRequiredTopologyAnnotation` / `PodSetPreferredTopologyAnnotation` / `PodSetUnconstrainedTopologyAnnotation` / `PodSetSliceRequiredTopologyAnnotation` / `PodSetSliceSizeAnnotation` / `PodSetGroupName`<br/>`TopologySchedulingGate`（`kueue.x-k8s.io/topology`） |
|  | `apis/config/v1beta2/configuration_types.go` | `Configuration.WaitForPodsReady`（`Timeout` / `BlockAdmission` / `RequeuingStrategy`）、`FairSharing.PreemptionStrategies`（`LessThanOrEqualToFinalShare` / `LessThanInitialShare`）、`Integrations.Frameworks`、`ManageJobsWithoutQueueName` |
|  | `pkg/controller/constants/constants.go` | `QueueLabel`（`kueue.x-k8s.io/queue-name`）、`WorkloadPriorityClassLabel`（`kueue.x-k8s.io/priority-class`） |
|  | `pkg/controller/jobframework/{interface,reconciler,workload_names}.go` | `GenericJob.IsSuspended` / `Suspend` / `PodSets` / `RunWithPodSetsInfo`<br/>`JobReconciler.ReconcileGenericJob` / `startJob` / `stopJob`<br/>`GenerateWorkloadNamePrefix`、`hashLength` |
|  | `pkg/controller/jobs/trainjob/trainjob_controller.go`；`pkg/controller/jobs/{rayjob,raycluster}/` | `FrameworkName = trainer.kubeflow.org/trainjob`<br/>`TrainJob.PodSets`（渲染 JobSet）、`RunWithPodSetsInfo`（`runtimePatches`，`kueue.x-k8s.io/manager`）<br/>`ray.io/rayjob` / `ray.io/raycluster` |
|  | `pkg/scheduler/scheduler.go`、`flavorassigner/{flavorassigner,tas_flavorassigner}.go`、`preemption/preemption.go`、`pkg/cache/scheduler/{tas_flavor_snapshot,tas_topology_tree}.go` | `Scheduler.schedule` / `nominate` / `processEntry`<br/>`FlavorAssigner.AssignFlavors` / `AssignTopology`<br/>`Preemptor.GetTargetsWithStrategy` / `IssuePreemptions`<br/>TAS 域容量快照、`newTopologyTree`（补 hostname 一级） |
|  | `site/content/en/docs/concepts/topology_aware_scheduling.md`、`site/static/examples/tas/sample-gpu-queues.yaml`、`docs/tasks/run/trainjobs.md` | TAS 定义、示例标签名、TrainJob 用法 |
| Kubeflow Trainer v2.4.0 | `pkg/apis/trainer/v1alpha1/trainjob_types.go` | `TrainJobSpec.RuntimeRef` / `Trainer` / `Initializer` / `RuntimePatches` / `Suspend` / `ManagedBy`<br/>`Trainer.Image` / `Command` / `Args` / `NumNodes` / `NumProcPerNode` / `ResourcesPerNode`<br/>`RuntimePatch.Manager`<br/>`PodSpecPatch.NodeSelector` / `Tolerations` / `SchedulingGates` |
|  | `pkg/apis/trainer/v1alpha1/trainingruntime_types.go` | `TrainingRuntimeSpec.MLPolicy` / `PodGroupPolicy` / `Scheduling` / `Template`（`JobSetTemplateSpec.Spec` = `jobsetv1alpha2.JobSetSpec`）<br/>`PodGroupPolicySource.Coscheduling` / `Volcano`<br/>`VolcanoPodGroupPolicySource.NetworkTopology`<br/>`TorchMLPolicySource.EnvInjection` |
|  | `pkg/constants/constants.go` | `PET_NNODES` / `PET_NPROC_PER_NODE` / `PET_NODE_RANK` / `PET_MASTER_ADDR` / `PET_MASTER_PORT`<br/>`ContainerTrainerPort = 29500`<br/>`Node`<br/>`LabelTrainJobAncestor` |
|  | `pkg/runtime/framework/plugins/torch/torch.go`、`jobset/jobset.go`、`volcano/volcano.go`、`coscheduling/coscheduling.go`；`pkg/runtime/core/trainingruntime.go` | `Torch.EnforceMLPolicy`<br/>`JobSet.IdentifyPodNetwork`<br/>`Volcano.Build` / `EnforcePodGroupPolicy` / `Delete`<br/>`TrainingRuntime.newRuntimeInfo`（注解传播） |
|  | `manifests/base/runtimes/torch_distributed.yaml` | `torch-distributed` ClusterTrainingRuntime |
| KubeRay v1.8.0 | `ray-operator/apis/ray/v1/{raycluster,rayjob}_types.go` | `RayClusterSpec.HeadGroupSpec` / `WorkerGroupSpecs` / `EnableInTreeAutoscaling` / `AutoscalerOptions` / `Suspend` / `ManagedBy`<br/>`WorkerGroupSpec.Replicas` / `MinReplicas` / `MaxReplicas`<br/>`RayJobSpec.RayClusterSpec` / `Entrypoint` / `SubmissionMode` / `Suspend` / `ShutdownAfterJobFinishes` |
|  | `ray-operator/main.go`<br/>`controllers/ray/batchscheduler/volcano/volcano_scheduler.go` | `--batch-scheduler`（`volcano` / `yunikorn` / `kai-scheduler` / `scheduler-plugins`）<br/>`QueueNameLabelKey`（`volcano.sh/queue-name`）、PodGroup `MinMember` 计算 |
| Slinky slurm-operator v1.3.0 | `api/v1beta1/groupversion_info.go`、`{controller,nodeset,loginset,accounting,restapi,token}_types.go` | `slinky.slurm.net/v1beta1`；`NodeSetSpec.Replicas` / `ScaleStrategy.Mode` / `Partition.Enabled` / `Partition.Config` |
|  | `docs/concepts/architecture.md`、`docs/usage/{tutorial-pytorch,topology,autoscaling}.md`、`docs/versioning.md` | 架构<br/>`sbatch` 用法<br/>`topology.slinky.slurm.net/spec` 注解<br/>KEDA 扩缩<br/>`slurm-bridge` 的存在 |
| Kubernetes v1.38.0 | `pkg/scheduler/framework/plugins/noderesources/fit.go`<br/>`dynamicresources/dynamicresources.go`<br/>`gangscheduling/gangscheduling.go`、`topologyaware/topology_placement.go`<br/>`staging/src/k8s.io/api/scheduling/v1beta1/types.go` | `Fit.Filter` / `Score` / `ScorePlacement`<br/>`DynamicResources.Filter` / `Reserve` / `PreBind`<br/>`GangScheduling.PreEnqueue` / `PlacementFeasible`<br/>`TopologyPlacement.GeneratePlacements`<br/>`PodGroupSpec.SchedulingPolicy` / `SchedulingConstraints`、`TopologyConstraint.Key`<br/>feature gate `GenericWorkload` / `TopologyAwareWorkloadScheduling` |
| PyTorch v2.16.0 | `torch/distributed/argparse_util.py`、`run.py` | `PET_<dest>` 环境变量作为 torchrun 参数默认值 |
| k8s-device-plugin v0.20.2 | `internal/lm/imex.go` | `nvidia.com/gpu.clique` 标签 |

Table: 本篇涉及的源码与 CRD 位置

## 十四、自测

1. 为什么 gang 调度必须在调度器 / 准入层做，应用层重试无效？K8s 原生能做吗？

   <details markdown="1"><summary>答案</summary>

   逐 Pod 决策下，已起的 Pod 占着卡等同伴，重试只是反复占卡、释放、再占，两个大任务互相卡成活锁；只有在“一组 Pod 要么 ≥ minMember 同时调度要么都不”的层面决策才能避免。原生有一个：Workload-Aware Scheduling 的 `PodGroup`（`scheduling.k8s.io/v1beta1`）能写 `minCount` 和一条拓扑硬约束，v1.38 是 Beta、默认关，没有队列和配额。

   </details>

2. Volcano Queue 的 `guarantee` / `deserved` / `capability` 各是什么？B 队列的任务来了，A 借的卡怎么被收回？

   <details markdown="1"><summary>答案</summary>

   保底（永不被回收）/ 应得份额（可借出可收回）/ 上限；`reclaim` action 在每个 Session 里把超出 `deserved` 的借用部分回收给有需求的队列，gang 插件保证不把 Job 抢到 `minMember` 以下——所以 `minAvailable == replicas` 的 Job 在 task 级 `reclaim` 里收不回来，要整个收回得启用 `gangreclaim`。

   </details>

3. Kueue 的 cohort 借用由哪三个字段控制？三个抢占开关各管什么？

   <details markdown="1"><summary>答案</summary>

   `nominalQuota`（自己的份额）、`borrowingLimit`（最多借多少）、`lendingLimit`（最多借出多少）；`withinClusterQueue`（同队列按优先级抢）、`reclaimWithinCohort`（收回被借出的配额）、`borrowWithinCohort`（借用者是否可以为借用而抢占别人）。

   </details>

4. “Volcano 在 Pod 之后做节点级 gang，Kueue 在 Pod 之前做配额级 gang”是什么意思？各自的盲区？

   <details markdown="1"><summary>答案</summary>

   Volcano 替换调度器，看到 Pod 后在节点资源上模拟整组能否放下；Kueue 不换调度器，在 Pod 进入调度前按配额决定是否放行（unsuspend）。Volcano 的盲区在调度器之外：要所有 Pod（包括推理与系统 Pod）改走 `schedulerName: volcano` 或按名字分流，也没有「先扩容再准入」的 AdmissionCheck；Kueue 的盲区是节点级放置（配额够但节点凑不齐）——TAS（拓扑感知调度）补这一块。

   </details>

5. 抢占一个 64 卡、每 30 分钟存一次 checkpoint、重启 5 分钟的任务，平均浪费多少 GPU 小时？grace period 该怎么定？

   <details markdown="1"><summary>答案</summary>

   平均距上次 checkpoint 15 分钟 + 重启 5 分钟 = 20 分钟 × 64 卡 ≈ 21 GPU 小时；grace period 至少覆盖一次 checkpoint 的时间（让任务收到 SIGTERM 后存盘）：存得下，损失只剩重启的 5 分钟 × 64 卡 ≈ 5 GPU 小时；存不下，就多丢平均 15 分钟 × 64 卡 = 16 GPU 小时。

   </details>

[^q0]: **Volcano**：Job → PodGroup（`minMember` = 4，每节点一个 Pod）→ Queue；A 队列 `deserved` 16 卡、`capability` 可设 32；每个调度周期 `allocate` 在 Statement 上逐个模拟 task、`JobReady` 才 Commit——32 卡凑不齐一个 Pod 都不绑定；B 空闲时 A 可以借用到 `capability`，任务起来；B 提交任务时 `reclaim` 把超出 `deserved` 的部分回收，gang 插件禁止把 A 抢到 `minMember` 以下，所以 task 级 `reclaim` 动不了 A 的 32 卡任务（它继续跑、B 等），要整个回收得启用 `gangreclaim`；`capability` = 16 则永远 Pending（[第三章](#三volcano一个更懂批处理的调度器)）。**Kueue**：不换调度器，webhook 把 Job 置 `suspend=true`；Workload → LocalQueue → ClusterQueue（A 的 `nominalQuota` 16）；A、B 在同一 cohort 时 A 可以借用 B 的空闲配额，上限由 A 的 `borrowingLimit` 与 B 的 `lendingLimit` 决定——两个字段默认是 null（不限），同一 cohort 内默认就能借到，admitted 后 unsuspend；`borrowingLimit: 0`、`lendingLimit: 0` 或两者不在同一 cohort 才 Pending；B 提交任务时 `reclaimWithinCohort` 让 B 收回被借的配额（A 的 Workload 被整个驱逐、回队列）（[第四章](#四kueue调度器之前的配额闸门)）。**Slurm**：账户的 `GrpTRES` 限制 A 为 16 卡，`sbatch -N 4 --gres=gpu:8` 直接 Pending（`AssocGrpGRES`）；借用需要 QOS 的 `GrpTRES` 放宽或 preemptable QOS（[第九章](#九对照slurm-与-ray)）。哲学差别：Volcano 在 Pod 之后做节点级 gang，Kueue 在 Pod 之前做配额级 gang（[第五章](#五两种哲学的对比)）。
[^q1]: **借用**：Volcano 是 Queue 的 `capability` > `deserved`（capacity 插件按 `guarantee ≤ deserved ≤ capability` 解释）；Kueue 是同一 cohort + `borrowingLimit` / `lendingLimit`；Slurm 是 QOS 的 `GrpTRES` 或 preemptable QOS。**抢占 / 回收**：Volcano 的 `reclaim` action + `reclaimable`，`minAvailable == replicas` 的任务要用 `gangreclaim` 才收得回；Kueue 的三开关 `reclaimWithinCohort`（收回被借）、`withinClusterQueue`（同队列按优先级）、`borrowWithinCohort`（借用者能否抢占）；代价是 $$N_{gpu} \times$$（距上次 checkpoint 时间 + 重启时间），以整任务为单位，grace period 要覆盖一次 checkpoint。**等待**：Volcano `capability` = `deserved`；Kueue 不配 cohort 或 `borrowingLimit: 0`，`waitForPodsReady` 在时间维度做 all-or-nothing。详见[第七章](#七抢占优先级与-checkpoint)、[第十章](#十回答核心问题借用抢占等待)。
