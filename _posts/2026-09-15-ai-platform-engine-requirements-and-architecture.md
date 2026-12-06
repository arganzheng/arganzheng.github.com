---
layout: post
series: ai-platform-engineering
title: "AI 平台工程（01）：引擎的需求清单与平台的整体架构"
subtitle: "What Engines Demand from the Platform, and the Platform's Two Layers"
tags: [Kubernetes, GPU, MLOps, AI, AI-Infra]
catalog: true
updated: 2026-12-06
---

一个刚装好的 Kubernetes 集群，三台 worker 每台插着一张 GPU。提交一个只有十几行的 Pod，`resources.limits` 里写 `nvidia.com/gpu: 1`，它一直 Pending。`kubectl describe pod` 的 Events 里只有一行：`0/4 nodes are available: 3 Insufficient nvidia.com/gpu`。三张卡明明在那里，`nvidia-smi` 在宿主机上能看到，调度器却说"不够"。

这一行事件是本系列正文的起点：**调度器不知道什么是 GPU**。它只知道节点的 `status.allocatable` 里有没有一个叫 `nvidia.com/gpu` 的键、值是几；没人往里写这个键，值就是零，零小于一，所以 Insufficient。装上 device plugin，这行事件就消失了，但跑真正的 AI 负载时，问题会在别处冒出来：

1. 4 个 Pod（32 卡）的训练任务调度了 3 个就卡住；
2. 多机训练的 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库。分布式训练里 all-reduce 这类多卡之间交换数据的操作都由它完成。") 打不开 [RDMA](# "tip: Remote Direct Memory Access，远程直接内存访问：网卡直接读写对端机器的内存，不经过对端 CPU 和内核网络栈。InfiniBand 与 RoCE 是两种实现。") 设备，退回了 TCP；
3. 推理服务的 [HPA](# "tip: HorizontalPodAutoscaler，K8s 原生的水平扩缩容对象：按指标（默认 CPU 利用率）调整 Deployment 的副本数。") 盯着 CPU 利用率，永远不扩容；
4. 一张 80 GB 的卡跑一个 7B 模型，剩下 60 GB 没人能用。

每一个问题后面都有一个组件，每个组件的存在都是因为引擎提出了某个原生 Kubernetes 没打算满足的要求。这一篇不装任何组件，只把问题一个个摆出来：每个问题是引擎的哪条需求撞上了 Kubernetes 的哪个假设，由哪一层、哪一篇去填。

本篇的核心问题：

> **一个 4 节点 32 卡的训练任务和一个 TP=2、副本数动态变化的推理服务，各自对平台提出的需求列成一张表，哪几条是原生 Kubernetes 满足不了的？[^q0]**

全文的版本锚点：Kubernetes v1.37.0；引擎侧只引用 PyTorch 2.13.0 的 `torchrun` 环境变量与 rendezvous 语义、vLLM v0.28.0 的指标名、启动参数与进程结构，NCCL 2.28.9 判断两个进程是否同机的逻辑，不进入任何引擎内部实现。平台组件的版本随[组件全景表](#4-组件全景表)逐一标注，全部发布于本文日期之前。

## 一、总览：两个负载在原生 Kubernetes 上遇到的九个问题

### 1. 两个负载

全文围绕两个具体负载：

- **训练任务**：一个 70B 级模型的预训练，4 台 8 卡节点，节点内 [TP](# "tip: Tensor Parallelism，张量并行：把每一层的矩阵切到多张卡上一起算，每层都要在卡之间交换中间结果，所以要放在 NVLink 相连的卡上。")=8、节点间 [DP](# "tip: Data Parallelism，数据并行：每份模型副本处理不同的数据，每一步结束时用 all-reduce 把各副本的梯度求平均。")=4，共 32 张卡；每 30 分钟写一次 checkpoint；所属团队配额 32 卡，另一团队也是 32 卡，共用一个 64 卡池。
- **推理服务**：一个 30B 级模型，bf16 权重约 60 GB，TP=2 放在两张 80 GB 卡上；白天 6 个副本、夜间 1 个；同一模型名下要灰度一个 FP8 版本；两个租户各有每分钟 token 配额。

训练框架对平台的要求可以压缩成一句话：给它 $$W$$ 个进程，每个进程一张卡，让它们**同时**起来、能互相找到、之间有高带宽网络，再给它一个能周期性写几百 GB 的地方，然后别打断它。推理引擎的要求是：给它一张（或几张）显存够放权重加 KV cache 的卡，让它把权重加载完再接流量，副本多少按**它内部的**队列长度来定，请求别用轮询发给同一副本。

### 2. 九个问题

把两个负载放到一个只装了 device plugin 的集群上，按它们各自的生命周期走一遍，会依次遇到九个问题：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
%% 图：训练任务与推理服务的生命周期，以及九个问题各出在哪个阶段
flowchart LR
    S0["<b>第一个 GPU Pod</b><br/>• 出问题：一直 Pending"]
    subgraph TR["训练任务：4 节点 32 卡"]
        direction LR
        T1["<b>调度</b><br/>• 出问题：4 个 Pod 只调上 3 个"]
        T2["<b>运行</b><br/>• 出问题：all-reduce 慢了一个数量级<br/>• 出问题：checkpoint 写不完、GPU 等数据"]
        T3["<b>出错</b><br/>• 出问题：一个进程挂掉，32 张卡一起停"]
        T1 --> T2 --> T3
    end
    subgraph IN["推理服务：TP=2，副本数随负载变"]
        direction LR
        I1["<b>部署</b><br/>• 出问题：80 GB 的卡跑 7B，60 GB 空着"]
        I2["<b>扩缩</b><br/>• 出问题：HPA 盯着 CPU，扩容总是晚"]
        I3["<b>接流量与升级</b><br/>• 出问题：请求排到满的副本上<br/>• 出问题：升级切断回复"]
        I1 --> I2 --> I3
    end
    C["<b>结算</b><br/>• 出问题：卡都分出去了，说不清谁用了多少"]
    S0 --> T1
    S0 --> I1
    T3 --> C
    I3 --> C
    classDef stage fill:#e3f2fd,stroke:#1565c0;
    class S0,T1,T2,T3,I1,I2,I3,C stage;
```

1. **GPU Pod 为什么一直 Pending——调度器眼里的 GPU 是什么？**[^q1] 三张卡在宿主机上看得见，调度器说 `Insufficient nvidia.com/gpu`。
2. **4 个 Pod 为什么只调上 3 个，还占着 24 张卡不放？**[^q2] 两个这样的训练任务共用一个池子，可以互相卡死。
3. **多机训练的 all-reduce 为什么慢了一个数量级？**[^q3] NCCL 没有报错，只是悄悄走了 TCP。
4. **checkpoint 为什么写不完，GPU 为什么在等数据？**[^q4] PVC 挂上了，带宽不够。
5. **一个进程挂掉，为什么 32 张卡一起停？**[^q5] Kubernetes 只会重启挂掉的那一个 Pod。
6. **一张 80 GB 的卡跑 7B 模型，剩下的 60 GB 为什么没人能用？**[^q6] 显存不能像 CPU 那样超卖。
7. **HPA 为什么盯着 CPU 不扩容，扩了又为什么总是晚？**[^q7] 负载信号在引擎里，一个副本就绪要几分钟。
8. **请求为什么排到满的副本上，滚动升级为什么把回复切断在半句话上？**[^q8] Service 与 Deployment 假设副本可互换、请求很短。
9. **卡都分出去了，为什么说不清谁用了多少？**[^q9] 分配出去不等于用上了，账单只按实例小时。

### 3. K8s 的空缺

Kubernetes 的核心对象——Pod、Deployment、Service、Job——建立在四个假设上：工作负载是**单 Pod 独立**的、资源是**可细分可压缩**的 CPU 与内存、网络是**一张 overlay 网卡**、服务的负载信号是**CPU 利用率**。AI 负载逐条违背这四个假设，九个问题都出在这里：

| 假设 | AI 负载的现实 | 空缺 | 对应的问题 |
| --- | --- | --- | --- |
| Pod 之间独立，逐个调度 | 训练是 W 个 Pod 强耦合，缺一不可 | gang scheduling、队列与配额、拓扑、组级重启 | 只调上 3 个；一个挂掉全停 |
| 资源是 CPU / 内存，可细分 | GPU 是整数个、有型号、有拓扑、不能超卖 | 设备发现与属性、共享与切分 | 一直 Pending；60 GB 空着 |
| 一张 overlay 网卡 | NCCL 需要直接打开 RDMA 设备；checkpoint 要突发带宽 | 第二张网卡、RDMA 设备直通；存储容量规划 | all-reduce 慢；checkpoint 写不完 |
| Service 轮询 + HPA 看 CPU | 副本状态在引擎内部；请求长短差百倍 | 多 Pod 副本、引擎指标扩缩容、状态感知路由、计量 | 扩容晚；排到满的副本；说不清谁用了多少 |

Table: K8s 的四个假设、AI 负载的空缺与对应的问题

### 4. 本文的章节安排

第二到第十章各回答一个问题，按上面的顺序。每章先讲现象与原因，再讲这个问题用到的引擎事实和 Kubernetes 机制，然后说怎么查、由哪个组件在哪一篇填上，以及填上之后的副作用。这一篇只定位问题，填法在后面各篇展开。第十一章是九个问题合起来的副作用：训练和推理要放进同一个集群，需求互相冲突。第十二章回到核心问题，把两张需求表和平台的两层放在一起。

| 章 | 问题 | 在这一章出场的引擎事实与机制 | 填在哪一层；副作用 |
|---|---|---|---|
| 二 | GPU Pod 一直 Pending | 扩展资源；`Fits()`；device plugin 的计数模型 | 设备层；GPU 只是一个不透明的整数 |
| 三 | 4 个 Pod 只调上 3 个 | `torchrun` 的进程组与 rendezvous；每节点一个 Pod；逐 Pod 调度与死锁；拓扑与配额 | 调度层；排队时间、两套对象模型 |
| 四 | all-reduce 慢了一个数量级 | all-reduce 的数据量；一张 veth；NCCL 的 hostHash | 网络层；回退到 TCP 不报错 |
| 五 | checkpoint 写不完、GPU 等数据 | 突发写与持续随机读；PVC 没有带宽语义 | 存储层；按峰值买带宽 |
| 六 | 一个进程挂掉，32 张卡一起停 | 集合通信的同步点；`torchrun` 的整组重启；`backoffLimit` | 调度层；抢占要算 checkpoint 损失 |
| 七 | 60 GB 显存空着 | 副本的三种形态；权重与 KV cache；不能超卖 | 切分层；隔离与利用率的取舍 |
| 八 | HPA 不扩容、扩容晚 | prefill 与 decode；引擎指标；扩容以分钟计；缩到零 | Serving 层；信号延迟叠加在冷启动上 |
| 九 | 排到满的副本、升级切断回复 | Service 轮询；多 Pod 副本；优雅停机 | Serving 层与网关层；多一跳、EPP 要高可用 |
| 十 | 说不清谁用了多少 | 分配率与使用率；`DCGM_FI_DEV_GPU_UTIL`；成本分摊 | 可观测与成本；高基数指标 |
| 十一 | 训练和推理放进同一个集群 | 对照表；"要多久"；三对矛盾与共同点 | — |
| 十二 | 回顾 | 两张需求表；平台的两层；组件全景表；Slurm 与 Ray；每叠一层的代价 | — |
| 十三 | 实践 | `mini-platform/` 的第一批文件：节点清单与一个注定 Pending 的 GPU Pod | — |
| 十四 | 本文小结 | 要点、源码与 CRD 位置 | — |
| 十五 | 自测 | 六道题 | — |

Table: 本文的章节安排

## 二、GPU Pod 一直 Pending：调度器只认一个整数

**现象**：开篇那个 Pod 写了 `nvidia.com/gpu: 1`，`kubectl describe` 里是 `3 Insufficient nvidia.com/gpu`；宿主机上 `nvidia-smi` 能看到卡。

**原因**：调度器对 GPU 的全部认识，是节点 `allocatable` 里一个叫 `nvidia.com/gpu` 的键和它的整数值。没有组件往里写这个键，值就按 0 算。

**做法**：每台 GPU 节点上跑一个 device plugin，把卡数报给 [kubelet](# "tip: 每台节点上一个的 K8s 代理进程：发现调度到本节点的 Pod，让容器运行时把容器建起来，并把节点有多少资源上报给 API server。")，kubelet 把它写进节点的 `allocatable`。

**例子**：装上 device plugin 之后，三台 worker 的 `allocatable` 里各出现 `nvidia.com/gpu: 1`，同一个 Pod 被调度到其中一台，容器里 `nvidia-smi -L` 列出一张卡。

### 1. 调度器怎么判断"不够"

kube-scheduler 的 Filter 阶段对资源的判断在 `noderesources` 插件里：把 Pod 请求的每种资源与节点 `allocatable` 减去已分配量比较，任一不足就记一条 `Insufficient <资源名>`。开头那行事件就是这里生成的。对调度器来说，`nvidia.com/gpu` 只是一个字符串键加一个整数，与 `example.com/foo` 没有任何区别；键不存在和键等于 0 是同一回事。

CPU 与内存是 kubelet 自己数得出来的原生资源，可以按千分之一核申请；GPU 只能作为**扩展资源**（extended resource）出现：一个名字加一个整数，只能整数个申请，`requests` 必须等于 `limits`。

### 2. device plugin：计数模型

device plugin 和 kubelet 之间是两个 gRPC 调用：`ListAndWatch` 把设备 ID 列表流式推给 kubelet，kubelet 据此更新节点的 `capacity` / `allocatable`；`Allocate` 在容器创建前被调用，返回要注入容器的设备文件与环境变量。

这个模型的表达能力是**每种资源名一个整数**。它能说"这个节点有 8 个 `nvidia.com/gpu`"，不能说：

- 其中 4 个是 A100、4 个是 H100；
- 这 8 个之间的 [NVLink](# "tip: NVIDIA GPU 之间的高速直连，带宽比 PCIe 高一个数量级。同一 NVLink 域里的卡互相通信最快。") 拓扑是什么；
- 每个有多少显存。

Pod 侧也只能说"要 2 个"，不能说"要 2 个有 NVLink 直连的"或"要 1 个显存 ≥ 40 GB 的"。它也不能共享：一个设备 ID 只能分配给一个容器。

<details markdown="1"><summary>源码与字段：调度器的 Fits 与 device plugin 接口</summary>

- Kubernetes v1.37.0 `pkg/scheduler/framework/plugins/noderesources/fit.go`：`Fits()`、`fitsRequest()`，不足时返回 `InsufficientResource`，`Reason` 为 `Insufficient <资源名>`。
- Kubernetes v1.37.0 `staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto`：`ListAndWatch`、`GetPreferredAllocation`、`Allocate` 等 rpc。
- kubelet 侧 `pkg/kubelet/cm/devicemanager/manager.go` 的 `ManagerImpl` 维护每个资源名的设备集合与已分配映射（`Allocate()`、`GetCapacity()`）。
- DRA：`staging/src/k8s.io/api/resource/v1/types.go` 的 `ResourceSlice`、`ResourceClaim`、`ResourceClaimTemplate`、`DeviceClass`。

</details>

### 3. 怎么查、怎么修，以及副作用

- **怎么查**：`kubectl get nodes -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'`，GPU 列为 `<none>` 就是没有组件上报。完整的复现与事件逐行解读在[「实践」](#十三实践mini-platformcluster-与-probes)一章。
- **怎么修**：装 device plugin。生产集群通常用 GPU Operator 把驱动、[Container Toolkit](# "tip: NVIDIA 的容器工具集：创建容器时把分到的 GPU 设备文件和宿主机上的驱动库挂进容器。") 和 device plugin 一起装到每台节点（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）。
- **副作用**：装上之后 GPU 在 Kubernetes 里仍是一个**不透明的整数**。要区分型号只能靠节点标签加 `nodeSelector`，前提是节点内的卡同构；要按显存、拓扑选卡，得换成 [DRA](# "tip: Dynamic Resource Allocation，动态资源分配：驱动把每个设备的属性发布成 ResourceSlice 对象，Pod 用 ResourceClaim 里的表达式按属性选设备。")（`resource.k8s.io/v1`）；要让多个 Pod 用同一张卡，得靠切分（第七章）。

**小结**：Pending 是因为没人告诉 kubelet 节点上有 GPU；device plugin 装上后能调度了，但调度器只会做整数减法。这是两条负载都要先过的一关，所以[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)是两条阅读路径共同的第一站。

## 三、4 个 Pod 只调上 3 个：训练是一组进程，调度器一个一个放

**现象**：4 节点 32 卡的训练任务提交后，3 个 Pod Running、1 个 Pending；Running 的 3 个 Pod 里，训练进程停在启动阶段不往下走，24 张卡占着不干活。

**原因**：训练任务的 32 个进程要全部到齐才能开始，而 kube-scheduler 一次只放一个 Pod，放下的不会因为后面的放不下而撤回。

**做法**：在调度之前或调度时按"一组"判断：凑不齐 4 个节点，就一个 Pod 也不绑定（gang scheduling），再加上队列与配额决定谁先拿资源。

**例子**：两个这样的任务共用一个 6 台 8 卡机的池子，各调上 3 个 Pod，剩下的卡谁都凑不齐 4 台，两个任务都不释放——死锁（第 3 节的图）。

### 1. torchrun 启动的进程组

一个多机训练任务在平台眼里是**一组进程**。以 PyTorch 为例，每台机器上运行一个 `torchrun`，它是一个 agent：本机起 `--nproc-per-node` 个 worker 进程，各绑一张卡，然后盯着它们。`--nnodes` 台机器上的 agent 通过 rendezvous 相互发现，共同构成一个大小为 $$W = \text{nnodes} \times \text{nproc\_per\_node}$$ 的进程组。

![torchrun 在 4 个节点上起的进程组](/img/in-post/ai-platform-engine-requirements-and-architecture-torchrun-process-group.svg)

rendezvous 是"$$W$$ 个进程如何互相找到并达成一致编号"的协议。所有节点的 agent 连到同一个 endpoint、报同一个任务 ID，等到参与者数量达到 `--nnodes`，关闭这一轮 rendezvous，给每个节点分配编号。之后每个 agent 为它的 worker 注入一组环境变量，平台关心的是这五个：

- **MASTER_ADDR**：RANK 0 所在节点的地址；进程组用它初始化 c10d TCP store（后续 NCCL 的通信也从这个 store 起步）
- **MASTER_PORT**：MASTER_ADDR 上的端口
- **WORLD_SIZE**：进程组的总大小 W
- **RANK**：本进程在 0..W-1 中的全局编号
- **LOCAL_RANK**：本进程在本节点上的编号（0..nproc_per_node-1），代码里 `device_ids=[int(os.environ["LOCAL_RANK"])]`

这五个变量是训练框架与平台之间**最窄的接口**。任何把训练任务搬进 Kubernetes 的方案——Kubeflow Trainer 的 `TrainJob`、Volcano 的 `vcjob`、手写的 Indexed Job——都在做同一件事：让每个 Pod 起来时能算出自己的 `RANK`，能解析出 `MASTER_ADDR` 指向的那个 Pod。这要求平台提供**稳定的 DNS 名**（Pod 重启后地址不变）与**稳定的序号**（Pod 与 `RANK` 的映射不变）。原生 Kubernetes 用 headless Service 加 Indexed Job 可以做到，但这只是必要条件。

<details markdown="1"><summary>源码与字段：torchrun 的进程组与 rendezvous</summary>

- PyTorch 2.13.0 `torch/distributed/run.py` 的模块文档把结构定义为三层：`Worker` 是训练进程，`LocalWorkerGroup` 是一台机器上的 worker 集合，`WorkerGroup` 是全部节点 worker 的并集；文档列出十几个注入的环境变量。
- rendezvous 由 `--rdzv-backend`（推荐 `c10d`，PyTorch 自带的 TCP store）、`--rdzv-endpoint`、`--rdzv-id` 三个参数定位。`torch/distributed/elastic/rendezvous/dynamic_rendezvous.py` 的 `_DistributedRendezvousOpExecutor` 等到参与者数达到 `RendezvousSettings.min_nodes`（默认等于 `--nnodes`），关闭这一轮并分配 `group_rank`。
- Kubeflow Trainer v2.3.0 `pkg/constants/constants.go` 里的 `PET_NNODES`、`PET_MASTER_ADDR` 等常量是这些参数的 `torchrun` 别名（`PET_` 前缀由 `torchrun` 识别为参数）。

</details>

### 2. 4 节点 32 卡是 4 个 Pod

"每个进程一张卡"由引擎决定：训练进程的显存（参数、梯度、优化器状态、激活）按整卡规划，NCCL 的通信也假定每个 rank 独占它的设备。进程怎么装进 Pod 由平台决定，业界训练与多机推理的默认做法是**每节点一个 Pod**：Pod 申请整机的卡，Pod 里一个 `torchrun` agent 起同样数目的 worker 进程。4 节点 32 卡的对应关系是：

| 层级 | 数量 | 说明 |
| --- | ---: | --- |
| 节点 | 4 | 每台 8 张卡，NVLink 全连接 |
| Pod | 4 | 每节点一个，`nvidia.com/gpu: 8` |
| `torchrun` agent | 4 | 每个 Pod 里一个，`--nproc-per-node=8` |
| worker 进程 | 32 | 每个 agent 起 8 个，即 $$W = 4 \times 8$$ |
| GPU | 32 | 每个 worker 一张，按 `LOCAL_RANK` 选卡 |

Table: 4 节点 32 卡训练任务里节点、Pod、进程与卡的数量

`RANK` 是按进程编的（0..31），调度器看到的是 Pod（4 个）。下文说"4 个 Pod"时指调度对象，说"32 个进程 / rank"时指进程组成员。另一种装法"每进程一个 Pod"会让节点内通信退回网卡，第四章讲原因。

### 3. 逐 Pod 调度为什么会死锁

kube-scheduler 的工作单位是**单个 Pod**。它从队列里取一个 Pod，跑一遍 Filter（哪些节点放得下）与 Score（放哪个最好），选一个节点绑定，然后取下一个。它不知道这个 Pod 与另外 3 个 Pod 是一组，也不会因为第 4 个 Pod 放不下就撤回前 3 个的绑定。

前 3 个 Pod 起来后，里面的 `torchrun` 在 rendezvous 里等第 4 个节点，占着 24 张卡什么都不做。两个这样的任务共用一个 6 台 8 卡机的池子时，状态如下：

![逐 Pod 调度导致的死锁：48 卡池](/img/in-post/ai-platform-engine-requirements-and-architecture-per-pod-deadlock.svg)

A 的 24 张卡在 rendezvous 里等 A-3，B 的 24 张卡在等 B-3；两边都不释放、都凑不齐 → 死锁。原生的缓解手段只有 `PriorityClass` 与抢占，但抢占也是按单 Pod 决定的。**gang scheduling 必须由一个知道"组"的调度器或准入控制器实现**；死锁怎样一步步形成、为什么应用层重试解决不了，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html#二为什么逐-pod-调度会死锁)。

### 4. 拓扑与配额：调度器同样不知道

除了"一组"，训练任务还要两样 kube-scheduler 表达不了的东西：

- **拓扑**：all-reduce 每步要在节点间交换大量数据（第四章），同一机柜或同一 spine 交换机下的节点之间带宽高，跨 spine 要争抢上行链路。`podAffinity` 的 `topologyKey` 能把 Pod 往已有 Pod 所在的域聚，但不能表达"这 4 个 Pod 要在**同一个**机柜里，哪个机柜都行"：第一个 Pod 落哪里是随机的，而且它逐 Pod 判断，不会为了整组的拓扑退回重选。
- **配额与借用**：两个团队各有 32 卡配额，对方空闲时想借用、对方要用时归还。`ResourceQuota` 是硬上限，没有队列、借用与归还。训练任务排队是正常状态，可以等几小时；没有队列，就只能让 Pod 在调度器里 Pending，占着调度器的重试。

### 5. 训练任务从提交到运行的三个等待点

把队列、调度和 rendezvous 放在一起，一个训练任务从提交到开跑要经过三处等待：

```mermaid
%% 图：训练任务从提交到运行的三个等待点：Kueue 配额排队、kube-scheduler 逐 Pod 调度、torchrun rendezvous
sequenceDiagram
    participant U as 用户
    participant T as Trainer 控制器
    participant Q as Kueue
    participant S as kube-scheduler
    participant N as 节点 kubelet + torchrun
    U->>T: kubectl apply TrainJob
    T->>T: 生成 JobSet / Job，suspend=true
    T->>Q: 出现 Workload，要 4 Pod × 8 GPU
    Note over Q: 等待点 1：排队等 ClusterQueue 配额，分钟到小时
    Q->>T: 准入，改 suspend=false
    T->>S: 4 个 Pod 进入调度队列
    Note over S: 等待点 2：逐 Pod Filter / Score，没有 gang 时可能 3 个绑定后卡住
    S->>N: 绑定 Pod 到节点
    N->>N: device plugin Allocate，注入设备文件与 RANK / MASTER_ADDR
    Note over N: 等待点 3：torchrun rendezvous 等 min_nodes 到齐，先到的占卡空等
    N->>N: 全员到齐开始训练，每 T 分钟写 checkpoint
    N-->>T: 任一 Pod 失败 → 组级重启或任务失败
    N-->>Q: 任务结束，Workload 完成，配额与 GPU 释放
```

这条链上没有任何一个组件同步阻塞另一个：每一步都是控制器各自 reconcile，"等待"表现为某个对象停在中间状态——Workload 未准入、Pod Pending、worker 卡在 rendezvous。三个等待点里只有第一个是平台**有意**让它等（排队是配额的正常语义），后两个是浪费：等待点 2 占着卡等剩余 Pod 调度，等待点 3 占着卡等 rendezvous。

### 6. 怎么查、怎么修，以及副作用

- **怎么查**：`kubectl get pods` 看到同一任务的 Pod 一部分 Running、一部分 Pending；Pending 那个的 Events 是 `FailedScheduling`；Running 的那些，日志停在 rendezvous 阶段。
- **怎么修**：任务表达用 Kubeflow Trainer 的 `TrainJob`（底层是 JobSet），它注入 `RANK` / `MASTER_ADDR` 并给出稳定 DNS；gang 与配额用 [Kueue](# "tip: K8s 社区的作业排队系统：在调度之前按团队配额决定一个作业何时放行，放行后仍交给 kube-scheduler 调度。") 或 [Volcano](# "tip: 面向批处理的 K8s 调度器，替换 kube-scheduler，原生支持 gang、队列与公平分享。")。Kueue 的准入把"凑齐再放行"提前到等待点 1，Volcano 的 gang 在等待点 2 一起绑定，两者都是为了把后两处的空等压到接近零（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。
- **副作用**：
  - 用排队时间换无死锁：任务凑不齐就一直等，等待时长要能看见（第十章）。
  - 拓扑感知让任务等更久换跑更快；拓扑来自节点标签，标签的来源与准确性成为新依赖。
  - 借来的配额可能被收回，被收回就是被抢占，抢占的代价要按 checkpoint 算（第六章）。
  - 多一套对象模型：Kueue 的 `Workload` 与 `ClusterQueue`，或 Volcano 的 `PodGroup` 与 `Queue`。

**小结**：训练任务是 $$W$$ 个缺一不可的进程，kube-scheduler 一次放一个 Pod，凑不齐时已起的 Pod 占着卡在 rendezvous 里空等，两个任务就能互相卡死。gang、队列、配额与拓扑都要在调度层补上。

## 四、all-reduce 慢了一个数量级：NCCL 没走上 RDMA

**现象**：多机训练能跑，但每一步的时间比预期长一个数量级；没有报错，GPU 利用率周期性地掉下去。

**原因**：NCCL 要直接打开 RDMA 设备、绕过内核网络栈，而 Pod 默认只有一张接到 overlay 网络的 veth 网卡，容器里没有 RDMA 设备文件。NCCL 找不到 RDMA，就退回 TCP socket，而且**不报错**。

**做法**：给 Pod 第二张网卡，把 RDMA 设备作为资源分给 Pod，在宿主机上装好驱动栈。

**例子**：一个 70B 模型的 bf16 梯度约 140 GB，走 TCP overlay 的几十 Gbps 与走 RDMA 的几百 Gbps，差的是一步 all-reduce 要几秒还是几十秒。

### 1. all-reduce 要多少带宽

分布式训练的每一步以集合通信结束：所有 $$W$$ 个进程各算一份梯度，然后 all-reduce 求平均。数据并行时，每步要在节点间交换与梯度同量级的数据，按 ring all-reduce 每个节点收发约 $$2 \times$$ 梯度大小的 $$(N-1)/N$$。这一步的时间直接反映在 [MFU](# "tip: Model FLOPs Utilization，模型算力利用率：模型实际用到的浮点运算量占 GPU 峰值算力的比例。") 上。

### 2. 一张 veth 网卡

[CNI](# "tip: Container Network Interface，容器网络接口：kubelet 建 Pod 网络时调用的插件规范，Calico、Cilium、Flannel 都是 CNI 插件。") 给每个 Pod 一张 veth 网卡，接到 overlay 或 underlay 网络。NCCL 要的不是这张网卡：它要打开 `/dev/infiniband/*` 下的 RDMA 设备、注册 GPU 显存做 [GPUDirect RDMA](# "tip: 网卡直接读写 GPU 显存，跨节点通信不经过主机内存。")、绕过内核网络栈。这两件事默认的 Pod 都做不到：设备文件不在容器里，RDMA 设备的网络命名空间归属也要配置。下面三件事缺一个，NCCL 就回退到 TCP：

1. 给 Pod 第二张网卡（Multus）；
2. 把 RDMA 设备作为扩展资源分配给 Pod（RDMA device plugin）；
3. 在宿主机上装对的驱动栈（Network Operator）。

### 3. 每进程一个 Pod：节点内也走网卡

第三章说训练默认每节点一个 Pod。另一种装法是**每进程一个 Pod**：每个 Pod 申请 1 张卡、跑 1 个进程（`--nproc-per-node=1`），同一台机器上会落 8 个 Pod。

![一台 8 卡节点上的两种 Pod 划分](/img/in-post/ai-platform-engine-requirements-and-architecture-pod-per-node-vs-per-process.svg)

**说明**：

- 两种装法都满足"每个进程独占一张卡"，`WORLD_SIZE` 都是 32，差别在节点内的 8 个进程是否在同一个容器里；
- NCCL 用 hostHash 判断两个进程是否同机，hostHash 由 hostname 加 `/proc/sys/kernel/random/boot_id` 算出；不同就不用节点内的 P2P（NVLink）与共享内存两种传输；
- 同一节点上的 8 个 Pod 各有自己的 hostname，NCCL 把它们当成 8 台机器，节点内的 all-reduce 也走网卡。可以给同节点的 Pod 设相同的 `NCCL_HOSTID`，但还要让容器共享 `/dev/shm`、看得见彼此的卡，任何一项没配好，NCCL 都退回网卡而不报错。

| 维度 | 每节点一个 Pod | 每进程一个 Pod |
| --- | --- | --- |
| 节点内通信 | 同一容器，P2P（NVLink）与 SHM 直接可用 | hostHash 不同，默认走 NET；要额外配置才能用 NVLink |
| 拓扑 | 整机的卡天然在一起 | 32 个 Pod 可能散到很多节点，要靠亲和性规则凑 |
| 调度对象数（千卡任务） | 约 125 个 Pod | 1000 个 Pod，调度、DNS、gang 的规模大一个数量级 |
| 一个进程挂掉 | `torchrun` 在 Pod 内整组重启，Pod 不动 | 进程退出即 Pod 失败，由平台重建 |
| 碎卡 | 要整机空闲才放得下 | 能用上零散的空卡，代价是跨节点通信更多 |

Table: 每节点一个 Pod 与每进程一个 Pod 的对比

每进程一个 Pod 主要用于单卡任务，或进程之间不需要节点内高速通信的场景。多卡任务装不满一台机器时（比如 2 卡任务）仍是一个 Pod 申请 2 张卡。本系列后文的训练任务都按每节点一个 Pod 计。

<details markdown="1"><summary>源码与字段：NCCL 的同机判断与各项目的每节点一个 Pod</summary>

- NCCL 2.28.9：`src/misc/utils.cc` 的 `getHostHash()` 由 hostname 加 `boot_id` 算 hostHash；`src/transport/p2p.cc` 的 `p2pCanConnect()` 与 `src/transport/shm.cc` 的 `shmCanConnect()` 都先比较它。
- Kubeflow Trainer v2.3.0 的 `TrainJob` 用 `numNodes` 与 `numProcPerNode` 描述规模（`pkg/apis/trainer/v1alpha1/trainjob_types.go`）；Torch runtime 下 `numProcPerNode` 默认 `auto`，按 Pod 里的卡数起进程（`pkg/runtime/framework/plugins/torch/torch.go` 的 `EnforceMLPolicy`）；MPI runtime 给每个 Pod 写一行 `slots=numProcPerNode` 的 hostfile（`plugins/mpi/mpi.go`）。
- LeaderWorkerSet v0.10.0 跑多机 vLLM 的示例（`docs/examples/vllm/GPU/lws.yaml`）每个 Pod 申请 8 张卡，vLLM 在 Pod 内每张卡起一个 `WorkerProc`。

</details>

### 4. 怎么查、怎么修，以及副作用

- **怎么查**：训练进程加 `NCCL_DEBUG=INFO`，看初始化日志里选的是 `NET/IB` 还是 `NET/Socket`；同节点的卡之间是否用上了 P2P。三层排查（宿主机、容器、NCCL）见[《RDMA 进容器》](/rdma-networking-in-containers.html)。
- **怎么修**：NVIDIA Network Operator 装 RDMA 驱动栈，Multus 给 Pod 第二张网卡，RDMA device plugin 把 `/dev/infiniband` 放进容器（[《RDMA 进容器》](/rdma-networking-in-containers.html)）；同一机柜的拓扑由调度层负责（第三章）。
- **副作用**：多一套网络配置与驱动栈；回退到 TCP 不报错，要靠日志或带宽测试主动发现。

**小结**：NCCL 没打开 RDMA 设备就静默回退 TCP，每进程一个 Pod 还会让节点内通信也走网卡。第二张网卡、RDMA 设备和驱动栈要由网络层补齐，并且要有办法确认真的走上了。

## 五、checkpoint 写不完、GPU 等数据：存储只有接口，没有带宽

**现象**：每到写 checkpoint，训练停下来等几分钟；平时 GPU 利用率也时不时掉下去，profile 显示在等数据加载。

**原因**：训练对存储有两种截然不同的要求——周期性的大块突发写、持续的小块随机读。Kubernetes 的 PVC 与 [CSI](# "tip: Container Storage Interface，容器存储接口：存储厂商实现的插件规范，kubelet 通过它把卷挂进 Pod。PVC 是 Pod 申请卷的对象。") 只管把卷挂进 Pod，不知道这个卷要在 1 分钟内吃下 1 TB。

**做法**：按两种画像分别规划存储：checkpoint 按突发写带宽选型或改成异步写，数据集按 IOPS 与元数据性能选型，必要时加缓存层。

**例子**：70B 模型加 Adam 状态的 checkpoint 约 1 TB，要在 1 分钟内写完，聚合写入约 17 GB/s；平均下来带宽很低，因为大部分时间不写。

### 1. 两种存储画像

- **周期性的大块顺序写（checkpoint）**：一个训练任务每隔十几到几十分钟把完整状态写一遍，量级从几十 GB（小模型）到 1 TB 级（70B 加 Adam 状态）。写的时候训练暂停或降速，所以要求的是**突发写带宽**。平均带宽很低，这与按平均带宽选型的存储直觉相反。
- **持续的小块随机读（数据集）**：训练数据是海量小文件或大文件内的随机偏移读，每步读一个 batch，量不大但持续、随机、并发（每个 rank 各自读）。它要的是 [IOPS](# "tip: Input/Output Operations Per Second，每秒读写次数，衡量小块随机读写的能力。") 与元数据性能，与 checkpoint 要的吞吐是两种画像。

推理有第三种画像：扩容时几个新副本同时读同一份几十到上百 GB 的权重（第八章）。它和 checkpoint 是同一件事的两面——都是"几百 GB 在几分钟内搬完"，一个是写、一个是读，一个要聚合带宽、一个要并发分发。

### 2. 怎么查、怎么修，以及副作用

- **怎么查**：训练日志或 step 时间曲线上，每次 checkpoint 处有一段明显的停顿；数据加载的等待时间要在训练框架里打点（第十章）。
- **怎么修**：并行文件系统、对象存储加缓存层，通过 CSI 接进来；checkpoint 分片与异步写把同步写的带宽需求降一到两个数量级（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）。
- **副作用**：按峰值带宽买存储；缓存层带来一致性问题；异步写要占每节点上百 GB 的主机内存。

**小结**：PVC 抽象够用，缺的是容量规划。checkpoint 要突发写带宽，数据集要 IOPS，推理权重要并发读，三者分开算。

## 六、一个进程挂掉，32 张卡一起停：失败的单位是整组

**现象**：32 个进程里一个因为硬件错误退出，其余 31 个没有退出，也不再前进，直到超时；Kubernetes 只重启了那一个 Pod，它起来后加入不了原来的进程组。

**原因**：每一步训练以集合通信结束，每个进程都要等其他 $$W-1$$ 个的数据到齐。一个没了，其余的就卡在下一次 all-reduce 上。失败的单位是整组，而 Kubernetes Job 的重启单位是单个 Pod。

**做法**：任一 Pod 失败 → 整组停掉重建 → 全员重新 rendezvous → 一起从上次 checkpoint 继续。

**例子**：每 30 分钟写一次 checkpoint 的任务，在第 29 分钟挂掉一个进程，32 张卡退回 29 分钟前的状态，损失约 32 × 29 卡分钟。

### 1. torchrun 自己能处理的和处理不了的

`torchrun` 把"一个挂了全组停"做成了显式的策略：$$n$$ 个 worker 中任意 $$k \le n$$ 个失败，**所有** worker 被停止并重启，最多 `--max-restarts` 次。本机 agent 定期检查 worker 状态，一旦发现失败，就停掉本地整组、重新 rendezvous、重新分配 `RANK` 与 `WORLD_SIZE`、重新启动。因为所有节点的 agent 共享同一个 rendezvous，一个节点重启 worker 组会让其他节点在下一轮 rendezvous 中察觉并跟着重启。至于 agent 自身或整个节点消失，`torchrun` 的文档明确写：由任务管理器决定是让整个任务失败（"gang semantics"）还是补一个节点——**这一步是平台的责任**。

```mermaid
%% 图：两条故障路径与两个责任方：worker 挂了 torchrun 在 --max-restarts 内自己闭环，agent 或节点消失由平台按 gang 或补节点处理
flowchart TB
    subgraph torch_side["torchrun 自己处理"]
        W["<b>worker 异常</b><br/>• 某个 worker 进程退出或不健康"] --> M["<b>本机 agent 发现</b><br/>• _monitor_workers()<br/>• 看到 FAILED / UNHEALTHY"]
        M --> R{"已重启次数 < --max-restarts ?"}
        R -- "是" --> K["<b>_restart_workers()</b><br/>• 停掉本机整组 worker"]
        K --> RZ["<b>重新 rendezvous</b><br/>• 其他节点 agent 察觉，跟着停组重来"]
        RZ --> RA["<b>重新分配 RANK / WORLD_SIZE</b><br/>• 全部 worker 从上次 checkpoint 恢复"]
        R -- "否" --> F["<b>任务失败</b><br/>• agent 报告给上层"]
    end
    subgraph plat_side["平台(任务管理器)处理"]
        A["<b>agent 或节点消失</b><br/>• agent 进程退出，或整个节点失联"] --> P{"gang 语义还是补节点 ?"}
        P -- "gang" --> FJ["<b>整个任务失败</b><br/>• 释放全部 GPU，等重新排队"]
        P -- "补节点" --> RP["<b>调度一个新 Pod 顶替</b><br/>• 等它加入 rendezvous"]
    end
    RP --> RZ
    classDef torch fill:#e8f0fe,stroke:#3b6fd1;
    classDef plat fill:#fdf1e0,stroke:#d18a2b;
    class W,M,R,K,RZ,RA,F torch;
    class A,P,FJ,RP plat;
```

左边是 `torchrun` 在 `--max-restarts` 之内能自己闭环的部分：worker 挂了，本机停组、全员重新 rendezvous、重新编号、从 checkpoint 继续，平台看到的只是 Pod 还在 Running。右边是 `torchrun` 管不到的部分：agent 或节点没了，对应的 Pod 消失，要么整组重建（gang），要么补一个 Pod 让它回到左边的 rendezvous 路径，两种选择都要由平台做出。

> [!NOTE] Java 经验参照：一个实例挂了就重启那一个
>
> 后端服务的失败单位就是进程：一个实例挂了，K8s 重启它，负载均衡在这期间把它摘掉，其余实例照常服务，`backoffLimit` 数的也是单个 Pod 的重启次数。分布式训练把这条经验整条推翻——**失败单位是整组**，因为每一步都以集合通信结束，一个 rank 没了，其余 $$W-1$$ 个会卡在下一次 all-reduce 上直到超时，占着 GPU 什么都不做。这不是实现选择，是算法上的同步点。所以平台要的不是"重启挂掉的那个 Pod"，而是"任一 Pod 失败 → 整组停掉重建 → 全员重新 rendezvous → 一起从上次 checkpoint 继续"，而原生 Job 没有这个语义。

<details markdown="1"><summary>源码与字段：torchrun 的故障处理</summary>

- PyTorch 2.13.0 `torch/distributed/run.py` 文档的 "Failure Modes" 与 "Membership Changes" 两节。
- `torch/distributed/elastic/agent/server/api.py` 的 `SimpleElasticAgent._invoke_run()` 每隔 `monitor_interval` 调用 `_monitor_workers()`，返回 `WorkerState.FAILED` 或 `UNHEALTHY` 时调用 `_restart_workers()`；`SUCCEEDED` 时走 `_exit_barrier()`。`local_elastic_agent.py` 的 `LocalElasticAgent` 是本机实现。

</details>

### 2. 训练任务的生命周期与被打断的代价

训练任务是**有限时长的批处理**：提交、排队、被调度、运行数小时到数周、结束或失败、释放全部资源。它在排队时不占资源，在运行时独占资源，中间没有"部分运行"的状态（弹性训练是例外，但改变 $$W$$ 要重新 rendezvous，是重启而非平滑扩缩）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：训练任务的生命周期
flowchart TB
    SUB["提交"] --> Q["<b>排队</b><br/>• 等配额 / 等资源凑齐"]
    Q --> SCH["全员调度"]
    SCH --> RDZV["rendezvous"]
    RDZV --> RUN["<b>运行</b><br/>• 每 T 分钟写一次 checkpoint"]
    RUN -- "任一 Pod 失败：整组重建，从 checkpoint 恢复" --> SCH
    RUN --> FIN["完成 / 失败"]
    FIN --> REL["释放全部 GPU"]
```

这个生命周期对平台有三条推论：

1. **排队是正常状态**，需要队列、配额和公平性（第三章）。
2. **被打断的代价可量化**：上次 checkpoint 之后的所有算力白费。checkpoint 多久写一次，决定一次故障丢多少进度，也决定平台抢占它的代价；`PriorityClass` 抢占是单 Pod 的，不知道 checkpoint。
3. **结束后资源整体归还**，适合按任务而非按时间切片记账（第十章）。

### 3. 怎么查、怎么修，以及副作用

- **怎么查**：一个 Pod 的重启次数在涨，其余 Pod 的日志停在某一步不动；或者 Job 的 `backoffLimit` 用完，任务整体失败，但失败原因只在一个 Pod 上。
- **怎么修**：`TrainJob` 底层的 JobSet 支持"任一子 Job 失败则整组重建"的失败策略；抢占以整任务为单位，`terminationGracePeriodSeconds` 至少覆盖一次 checkpoint 写入（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。
- **副作用**：每次组级重启都是一次完整的重新调度和 rendezvous，又要经过第三章的三个等待点；checkpoint 间隔是故障损失与写入开销之间的取舍，存储侧的算术在第五章。

**小结**：一个进程挂掉，其余进程卡在集合通信上，所以失败的单位是整组。`torchrun` 能在 Pod 内整组重启 worker，节点或 Pod 没了只能由平台决定整组重建还是补节点，抢占也要按 checkpoint 算代价。

## 七、80 GB 的卡跑 7B，60 GB 空着：显存是硬约束

**现象**：一个 7B 模型的推理服务独占一张 80 GB 的卡，流量不高时显存和算力大部分空着；想在同一张卡上再放一个服务，第二个引擎进程一启动就 OOM。

**原因**：推理引擎启动时按比例预留显存，权重之外**剩下的全部划给 KV cache**。显存不像 CPU 可以时间片轮转，也不像内存可以 swap，两个进程各自按比例预留，第二个必然不够。device plugin 又只能整卡分配（第二章）。

**做法**：要么给整卡，要么用有显存隔离的切分方式，把一张卡的一部分分给一个 Pod。

**例子**：80 GB 卡、预留 92%：7B bf16 模型权重 14 GB，KV cache 可用约 60 GB；30B 模型权重 60 GB，KV cache 只剩十几 GB。

### 1. 一个副本的三种形态

推理服务的基本单位是**副本**（replica）：一个能独立服务完整请求的引擎实例。副本的物理形态取决于模型放不放得进一张卡。推理也是每个进程一张卡：vLLM 在 TP=N 时为每张卡起一个 `WorkerProc` 进程，所以下表按 Pod 与卡的数目划分：

| 形态 | 模型规模（bf16 权重） | K8s 对象 | 备注 |
| --- | --- | --- | --- |
| 一个 Pod，一张卡 | ≲ 60 GB（7B–30B） | Pod × 1 | 最简单；一张 80 GB 卡放权重 + KV cache |
| 一个 Pod，一节点多卡 | 60 GB–600 GB（70B–405B） | Pod × 1，多 GPU | TP 在节点内走 NVLink；`--tensor-parallel-size=N`，Pod 里 N 个 `WorkerProc` 进程 |
| 多个 Pod，一个副本 | 单节点放不下 | Pod × M（一组） | TP / [PP](# "tip: Pipeline Parallelism，流水线并行：把模型按层切成几段放到不同卡或节点上，数据依次流过各段。") 跨节点；M 个 Pod 是一个整体，缺一不可 |

Table: 一个副本的三种形态

本文的 TP=2 服务属于第二种：每个副本是一个 Pod，请求 2 张卡，最好在 NVLink 相连的一对上。第三种形态在第九章。

### 2. 权重与 KV cache

一个副本的显存由两部分组成：**权重**（模型大小 × 每参数字节，固定）与 **KV cache**（每个在处理的 token 的 key/value，随并发与上下文长度增长）。引擎启动时按 `--gpu-memory-utilization`（vLLM 默认 0.92）预留这一比例的显存，权重占掉一块，剩下的全部给 KV cache。KV cache 的大小决定同时能服务多少请求；KV cache 满了，新请求进等待队列，延迟拉长。

![80 GB 卡上权重与 KV cache 的分配](/img/in-post/ai-platform-engine-requirements-and-architecture-kv-cache-80gb.svg)

两张图的 KV 段差 4 倍多，意味着同样并发下 30B 的副本数要多几倍。这带来三条平台约束：

- **不能超卖**。两个引擎进程被放到同一张卡上、各自按 92% 预留，第二个直接 OOM。平台要么给整卡，要么用有显存隔离的切分方式。
- **模型越大，权重占比越高，能服务的并发越低**。同样的卡，30B 的副本数要比 7B 多好几倍才能撑住同样的并发，容量规划不能只数卡。
- **小模型浪费大**。7B 模型流量不高时，KV cache 用不到 60 GB，这张卡的大部分显存与算力空着。这是切分的需求来源，但切分与"不能超卖"直接冲突。

<details markdown="1"><summary>源码与字段：vLLM 的显存预留与进程结构</summary>

- vLLM v0.28.0 `vllm/config/cache.py` 的 `CacheConfig.gpu_memory_utilization`，默认 0.92。
- `vllm/config/parallel.py` 的 `ParallelConfig.tensor_parallel_size`；`vllm/v1/executor/multiproc_executor.py` 的 `MultiprocExecutor` 为每张卡起一个 `WorkerProc`。

</details>

### 3. 怎么查、怎么修，以及副作用

- **怎么查**：分配率与使用率对比（第十章）：一张卡被整卡分配，[DCGM](# "tip: Data Center GPU Manager，NVIDIA 的数据中心 GPU 管理工具；DCGM Exporter 把它采到的 GPU 指标暴露给 Prometheus。") 的显存占用指标 `DCGM_FI_DEV_FB_USED` 却长期远低于卡的显存。
- **怎么修**：[MIG](# "tip: Multi-Instance GPU：A100 / H100 等卡在硬件上把一张 GPU 切成几个实例，每个实例有自己的 SM 与显存。") 硬件切分、device plugin 的时间片与 [MPS](# "tip: Multi-Process Service：NVIDIA 让多个进程的 CUDA 工作合并到一个上下文里并发执行的服务。") 共享、[HAMi](# "tip: 一个开源的 GPU 虚拟化中间件，在软件层限制每个容器能用的显存和算力比例。") 的软件限制，在隔离与利用率之间各占一个位置（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）。
- **副作用**：时间片没有隔离；MIG 改配置要清空整卡上的进程；NCCL 不能跨 MIG 实例通信；软件切分的隔离靠拦截 CUDA 调用，不是硬件保证。

**小结**：推理的显存 = 权重 + KV cache，引擎把剩余显存全部预留给 KV cache，所以不能超卖。小模型独占整卡浪费，共享又要隔离，切分层在这两者之间找位置。

## 八、HPA 盯着 CPU，扩容总是晚：负载信号在引擎里，扩容要几分钟

**现象**：推理服务的请求排起了队，HPA 显示 CPU 利用率很低，不扩容；改成按 GPU 利用率扩，一个请求就能把它推到接近 100%；改用引擎指标后扩了，新副本却在几分钟后才能接流量，高峰已经过去一半。

**原因**：GPU 上的 kernel 在跑时 CPU 几乎空闲，CPU 利用率与推理负载无关；真正说明负载的数字在引擎内部。新副本要把几十到上百 GB 的权重读进显存，扩容以分钟计。

**做法**：把引擎指标采出来接到扩缩容控制器，按领先信号提前扩；缩到零要权衡冷启动。

**例子**：一个 70B 模型的副本从"决定扩容"到"能接流量"常见 5–10 分钟，其中大头是读 140 GB 权重和预热。

### 1. prefill 与 decode

一个 LLM 请求在引擎里分两个阶段。**prefill** 把整段 prompt 一次算完，生成第一个 token，是计算密集的：几千个 token 并行通过模型，GPU 的算力被填满。**decode** 之后每步只生成一个 token，每步都要把全部权重从显存读一遍，是显存带宽密集的：GPU 算力大部分时间空着，瓶颈是每秒能读多少次权重。

这个差别对平台有两个后果：

- 同一张卡上 prefill 与 decode 混跑时互相干扰：一个长 prompt 的 prefill 会让正在 decode 的所有请求那一步变慢，用户看到的是输出突然卡一下。
- 两个阶段的最优硬件不同：prefill 要算力，decode 要显存带宽和容量。**PD 分离**（prefill 与 decode 跑在不同的 Pod 组里，中间传 KV cache）把它们拆开，各自扩缩，于是**一个服务有两种副本、两套扩缩容指标、副本之间还要传数据**。

两个阶段对应两个延迟指标，贯穿 Serving、网关、可观测三篇：**TTFT**（time to first token，首 token 延迟，prefill 加排队时间）与 **TPOT**（time per output token，每输出 token 时间，decode 每步的时间）。

### 2. 引擎暴露的负载信号

HPA 的默认信号是 CPU 与内存利用率，对推理服务都无意义。GPU 利用率（DCGM 的 `DCGM_FI_DEV_GPU_UTIL`）看起来相关，但它只表示"这段时间内有没有 kernel 在跑"，一个 decode 请求就能让它接近 100%，与"还能接多少请求"无关。vLLM 暴露的 Prometheus 指标里，与扩缩容和路由直接相关的是：

| 指标 | 含义 | 与扩缩容 / 路由的关系 |
|---|---|---|
| `vllm:num_requests_running` | 在执行批次里（prefill 或 decode）的请求数 | 扩容的领先信号 |
| `vllm:num_requests_waiting` | 在等待队列里的请求数 | 非零时副本已经饱和，扩容的兜底信号 |
| `vllm:kv_cache_usage_perc` | KV cache 使用比例 0–1 | 饱和度；路由的副本选择依据 |
| `vllm:prefix_cache_hits / _queries` | prefix cache 命中与查询次数 | 同前缀请求去同副本的收益 |
| `vllm:num_preemptions` | 因显存不足被抢占（重算）的请求数 | 显存压力 |
| `vllm:time_to_first_token_seconds` | TTFT 直方图 | SLO |
| `vllm:inter_token_latency_seconds` | TPOT 直方图 | SLO |
| `vllm:request_queue_time_seconds` | 请求在队列里等了多久 | 排队时长 |

Table: vLLM 与扩缩容和路由直接相关的 Prometheus 指标

平台要做的是把这些指标从每个副本采出来、聚合、接到扩缩容控制器和路由器。指标由引擎定义、由平台消费，是引擎与交付层之间的接口。

<details markdown="1"><summary>源码与字段：vLLM 的指标定义</summary>

- vLLM v0.28.0 `vllm/v1/metrics/loggers.py` 的 `PrometheusStatLogger` 定义上表全部指标，TTFT 与 TPOT 是 `vllm:time_to_first_token_seconds` 和 `vllm:inter_token_latency_seconds` 两个直方图。

</details>

### 3. 扩容一个副本要多久

一个 Web 服务的副本扩容以秒计：调度、拉一个几百 MB 的镜像、进程起来、就绪探针通过。推理副本的扩容多了一个主项：**把几十到几百 GB 的权重从存储读进显存**（70B 是 140 GB）。调度、拉镜像、拉权重、加载到显存、预热五段各要多久、哪几段平台能缩短，在[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html#6-扩容时间的分解)逐段拆开。

扩容以分钟计有两个后果：

- **扩缩容必须提前触发**：等队列已经排起来再扩，新副本就绪时高峰已经过了；这要求预测式或阈值很低的扩容策略。就绪探针也要等到权重加载与预热完成才返回成功，否则请求会被路由到一个还在加载的副本上。
- **缩到零很贵**：省下的是空闲时的 GPU 费用，付出的是下一个请求要等几分钟。HPA 缩到零要 `HPAScaleToZero` 特性门（Kubernetes v1.37.0 里是 beta、默认开启），而且只在配置了 Object / External 指标时才允许 `minReplicas: 0`，又回到那条外部指标管线。

### 4. 怎么查、怎么修，以及副作用

- **怎么查**：`kubectl get hpa` 看它盯的是什么指标；对照引擎的 `vllm:num_requests_waiting`，非零而 HPA 不动，就是信号接错了；新副本从 Pod 创建到 Ready 的时间就是扩容延迟。
- **怎么修**：[KEDA](# "tip: Kubernetes Event-driven Autoscaling：按外部事件或指标（如 Prometheus 查询）驱动扩缩容，并自己处理 0 和 1 之间的激活。") 的 Prometheus scaler 按引擎指标扩缩，自己处理 0 ↔ 1 的激活；阈值按扩容时间倒推，加定时预扩容（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)）。权重分发的带宽在[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)。
- **副作用**：信号延迟叠加在冷启动上——引擎指标每 N 秒被 Prometheus 抓一次 → KEDA 每 M 秒查一次 → HPA 决定 → 调度 → 拉镜像 → 加载权重 → 就绪，平台每加一个环节，这个数字就多一项；阈值要调参。

**小结**：推理的负载信号只在引擎里，CPU 与 GPU 利用率都不能用；扩容以分钟计，主项是权重加载，所以要按领先指标提前扩，缩到零要算冷启动的账。

## 九、请求排到满的副本上，升级切断回复：Service 与 Deployment 的假设

**现象**：一个副本的 KV cache 已满、请求在排队，另一个副本空着，新请求还是被发到满的那个；滚动升级时，正在流式输出的回复断在半句话上。

**原因**：Service 假设后端可互换、请求很短，按轮询或随机分发；Deployment 假设副本是一个 Pod、可以随时替换，优雅停机默认给 30 秒。推理副本不可互换，请求可以长达几分钟。

**做法**：把路由交给一个看得到每个副本状态的组件；多 Pod 副本用"一组 Pod 一个副本"的对象表达；升级时等在途请求跑完。

**例子**：同一前缀的两个请求，第一个落在副本 A、留下 prefix cache，第二个被轮询到副本 B，要把前缀重新 prefill 一遍。

### 1. Service：轮询不看副本状态

推理副本不可互换：一个副本 KV cache 已满、另一个空着，轮询会把请求送到满的那个排队；同一前缀的请求去同一副本能命中 prefix cache，轮询完全不管。请求还是流式长连接，时长差百倍，连接数均衡不等于负载均衡。

Gateway API 的 `HTTPRoute` 能按路径与 header 路由、能按权重分流（本文推理服务的 BF16 与 FP8 两个版本 9:1 灰度，用它就能做），但它不解析请求体，没法按请求里的 model 字段选模型；选哪个后端 Pod 还是 Service 的事。多租户还要按 token 计数限流，原生对象里没有租户，也没有 token。

### 2. Deployment：副本是一个 Pod

Deployment 假设副本是一个 Pod，Pod 之间可互换、无序、独立就绪。第七章的第三种形态——跨节点的 TP / PP 副本——是 $$M$$ 个 Pod、有 leader / worker 角色、组内要稳定寻址、要一起滚动。它与训练任务的形状一样：一组 Pod 强耦合、同时起、同时停。但它是**长驻服务**而不是批处理，需要滚动升级、按组重启、按组扩缩。StatefulSet 给了序号与稳定 DNS，但序号是 Pod 级的，没有"组"。

### 3. 推理服务的生命周期与优雅停机

与训练相反，推理服务是**长驻**的：它的运行时间由业务决定，负载随时间波动，副本数随负载变化，版本要在不停服的情况下更新。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：推理服务的生命周期
flowchart TB
    DEP["部署"] --> READY["<b>副本就绪</b><br/>• 加载权重"]
    READY --> SERVE["接流量"]
    SERVE --> SCALE["<b>随负载扩缩</b><br/>• 低谷时缩到最少副本或零<br/>• 高峰前提前扩容"]
    SCALE --> UPG["<b>滚动升级</b><br/>• 新旧版本并存"]
    UPG -. "…" .-> OFF["下线"]
```

这个生命周期对平台有三条推论：

1. **没有"结束"**，成本是持续的，空闲副本的费用与忙时一样（第十章）。
2. **扩缩是常态**，每一次扩容都是一次几分钟的冷启动（第八章）。
3. **升级是有状态的**：一个副本在处理流式请求时被终止，用户看到的是回复中断，所以替换副本要等在途请求完成。

> [!NOTE] Java 经验参照：优雅停机给三十秒就够
>
> `terminationGracePeriodSeconds` 默认 30 秒，对一个 HTTP 服务是宽裕的：停止接新请求、等在途的几百毫秒请求跑完、退出。推理副本的两头都比这个数大一个量级。**停的那头**：一个流式请求可以生成几分钟，要么等它写完最后一个 token，要么让用户看到回复断在半句话上。**起的那头**：新副本从调度到能接流量是 5–10 分钟，其中大头是把一百多 GB 权重读进显存。所以"先起新的、再停老的"这条滚动升级常识在这里仍然成立，只是它的时间尺度从秒变成了分钟。

### 4. 怎么查、怎么修，以及副作用

- **怎么查**：各副本的 `vllm:kv_cache_usage_perc` 与 `vllm:num_requests_waiting` 差别很大，说明路由没看副本状态；`vllm:prefix_cache_hits` 与 `_queries` 之比偏低，说明同前缀请求没去同一副本。
- **怎么修**：
  - 多 Pod 副本用 [LeaderWorkerSet](# "tip: K8s 社区的工作负载对象：一个 leader Pod 加 N 个 worker Pod 作为一个副本单元，整组创建、整组重启、整组滚动升级。")；推理服务对象用 KServe 或 llm-d；优雅停机靠 `terminationGracePeriodSeconds` 加 `preStop`，引擎配合 drain（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)）。
  - 路由把 Service 换成 Gateway API Inference Extension 的 `InferencePool`，由 [EPP](# "tip: Endpoint Picker：网关的外部处理器，按每个副本的队列长度、KV cache 使用率和已加载的 LoRA 挑选目标 Pod。") 按副本状态选 Pod；租户与 token 配额建在这个网关上（[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)）。
- **副作用**：
  - 请求多一跳外部处理，EPP 自身要高可用，抓每个副本的指标有开销；
  - 滚动升级以组为单位，一次替换 M 个 Pod；
  - 按 token 计费有预扣与结算的复杂性，流式中途断开时算多少有争议。

**小结**：Service 轮询不看副本状态，Deployment 的副本只有一个 Pod，30 秒的优雅停机装不下一个流式请求。多 Pod 副本、状态感知路由、租户配额与长时间 drain 分别由 Serving 层和网关层补上。

## 十、卡都分出去了，说不清谁用了多少：分配率、使用率与成本

**现象**：集群的 GPU 分配率接近 100%，新任务排不进来；但抽查几张卡，显存和算力大半空着。月底账单按实例小时算，说不清哪个团队、哪个模型花了多少。

**原因**：Kubernetes 只知道哪张卡被哪个 Pod 占着（分配），不知道卡上真实的负载（使用），也不知道 Pod 属于哪个团队、服务了多少 token。

**做法**：采硬件指标、引擎指标和网关的 token 计数，按任务和服务聚合，再按标签把 GPU 成本分摊到团队与模型。

**例子**：一张卡被整卡分配给一个 7B 服务（分配率算 100%），夜里流量很低，真实的 SM 活跃比例只有一小部分；这两个数的差距就是平台的改进空间。

### 1. 分配率与使用率

- **分配率**：被 Pod 请求占用的 GPU 比例，调度器视角；
- **使用率**：卡上真实的负载，用 `DCGM_FI_PROF_SM_ACTIVE` 这类 profiling 指标衡量。

`DCGM_FI_DEV_GPU_UTIL` 不是使用率：它是"有 kernel 在跑"的时间比例，一个 decode 请求就能让它接近 100%（第八章）。

训练要的是任务级视图：每个 rank 的 step 时间、checkpoint 耗时、排队时长、任务级 GPU 利用率，按任务算成本（卡数 × 时长）；推理要的是服务级视图：TTFT / TPOT 分位数、**goodput**（单位时间内 TTFT 与 TPOT 都满足 SLO 的请求或 token 数）、每百万 token 的成本。

### 2. 怎么查、怎么修，以及副作用

- **怎么查**：把每张卡的分配状态与 `DCGM_FI_PROF_SM_ACTIVE`、`DCGM_FI_DEV_FB_USED` 放在一起看，找"分配了但没用"的卡。
- **怎么修**：DCGM Exporter 采硬件指标（profiling 指标默认不开，要打开），引擎的 `vllm:*` 指标与网关的 token 计数补上请求侧，OpenCost 按标签把 GPU 成本分摊到团队与模型（[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)）。
- **副作用**：高基数指标的存储成本；分摊规则本身会有争议（空闲的卡算谁的）。

**小结**：分配率说的是卡被谁占着，使用率说的是卡在干什么，两者的差距要靠硬件、引擎、网关三处指标拼出来；成本要分摊到"哪张卡在哪段时间归谁"。

## 十一、训练和推理放进同一个集群：三对矛盾与共同点

前九个问题是一个一个解决的；把训练和推理放进同一个集群、共用一批 GPU，解决方法之间会互相冲突。这是九个问题合起来的副作用。

### 1. 对照表

| 维度 | 训练任务 | 推理服务 |
| --- | --- | --- |
| 资源粒度 | 整卡，整节点，越多越好 | 整卡或一部分卡；小模型只要一张卡的几分之一 |
| 调度单位 | W 个 Pod 一组，全员到齐才开始 | 每个副本独立就绪；多 Pod 副本时组内 gang |
| 拓扑 | 极度敏感：节点内 NVLink、节点间同机柜 | TP 在节点内敏感；副本之间无关，越分散越好（容灾） |
| 时长 | 有限：小时到周 | 无限：长驻 |
| 资源变化 | 运行中不变（改 W 要重启） | 副本数随负载分钟级变化 |
| 被打断的代价 | 丢上次 checkpoint 之后的进度 | 丢在途请求；一个副本重启是分钟级冷启动 |
| 负载信号 | 无（跑满就是目标） | 引擎内部的队列长度与 KV cache 使用率 |
| 网络 | 节点间 RDMA 带宽是瓶颈 | 节点间流量小；南北向的请求流量与流式长连接 |
| 存储 | 周期性突发写 + 持续随机读 | 启动时一次性大块顺序读（权重） |
| 排队 | 正常状态，可以等几小时 | 不能等：排队直接是用户看到的 TTFT |
| 成本视角 | 按任务：卡数 × 时长 | 按服务：副本数 × 时长，折算到每百万 token |

Table: 训练任务与推理服务的对照表

### 2. 差别在"要多久"

两类负载的差别不在"要多少"，而在"要多久"。把引擎要的每样东西过一遍"平台要保证它活多久"：

| 引擎要的东西 | 谁要 | 最窄的形式 | 平台要保证它活多久 | 不满足时看到的现象 |
|---|---|---|---|---|
| $$W$$ 张卡同时可用 | 训练 | $$W/8$$ 个 Pod，每个恰好 8 张同节点的卡 | 从 rendezvous 到作业结束，中途少一张就全停 | 已起的 Pod 在 rendezvous 里占着卡空等 |
| 稳定的地址与稳定的序号 | 训练 | `MASTER_ADDR` 与 `RANK` 的映射不变 | 一次 rendezvous 的一生；改 $$W$$ 要重新 rendezvous | `MASTER_ADDR` 解析不到，进程组起不来 |
| 能直接打开 RDMA 设备、注册显存 | 训练 | 容器里的第二张网卡 | Pod 的一生 | NCCL 退回 TCP，一步 all-reduce 从几秒变几十秒 |
| 突发写带宽 | 训练 | 1 TB / 1 分钟 ≈ 17 GB/s 聚合写 | 一次 checkpoint 的几十秒到几分钟 | checkpoint 写不完，训练停在那里等 |
| 持续小块随机读 | 训练 | 每步一个 batch，每个 rank 各自读 | 作业的一生 | GPU 等数据，MFU 掉下来 |
| 装得下权重加 KV 的显存，且邻居抢不走 | 推理 | 整卡，或卡的固定一部分 | 副本的一生 | OOM，或吞吐被邻居拖得不可预测 |
| 权重的读带宽 | 推理 | 一次冷启动读一百多 GB | 每次扩容各一次 | "扩容"这个动作的大部分时间花在 I/O 上 |
| 在途请求能跑完 | 推理 | 一个流式请求，可长达分钟级 | 一个请求 | 滚动升级把回复切断在半句话上 |
| 引擎内部的负载信号 | 推理 | `vllm:num_requests_running`、KV 使用率领先，`vllm:num_requests_waiting` 兜底 | 一个采样间隔 | 按 CPU 扩缩容，扩的方向是错的 |

Table: 引擎要的每样东西，以及平台要保证它活多久

![训练与推理的差别在"要多久"：32 卡作业整段占用，推理副本随白天夜间增减](/img/in-post/ai-platform-engine-requirements-and-architecture-how-long.svg)

**说明**：

- 上一行是本文的训练任务：32 张卡从 rendezvous 起一直同时占着，每 30 分钟写一次 checkpoint；中途一张卡出问题，32 张一起停，退回上一个 checkpoint。
- 下一行是本文的推理服务：夜间 1 个副本 2 张卡，白天逐个扩到 6 个副本 12 张卡；每个新副本先有一段 5–10 分钟的加载（读 60 GB 权重），缩容前要等在途请求跑完。横轴是示意，不按比例。

训练要的是一段连续且不可中断的区间——$$W$$ 张卡从 rendezvous 到作业结束；推理要的是一条可以随时增减、但每一段都不许被打断的流水。前者让平台必须有队列和 gang，后者让平台必须有优雅停机和扩缩容。Deployment、Job、HPA 都是按"Pod 的一生"设计的，而这张表里一半的行寿命单位不是 Pod：一次 rendezvous、一次 checkpoint、一个请求、一个采样间隔。单位不对，接口就只能在外面再包一层，后面八篇做的就是这些包装。

### 3. 三对矛盾

**独占 vs 共享**。训练要整卡整节点独占，NCCL 假定它是设备唯一的用户；推理的小模型要几个服务共享一张卡才划算。同一个集群里两者共存，切分策略只能按节点池划：这几台切、那几台不切，改一台机器的 MIG 配置要清空它上面的所有进程。

**拓扑 vs 弹性**。训练要 32 张卡尽量聚在拓扑上相近的位置，宁可多等一会儿也不要跨 spine；推理要副本随时能扩出来，哪里有空卡就用哪里，分散反而好。一个偏好"凑齐再给"的调度器与一个偏好"有就给"的调度器，在同一个资源池上要做的决定相反。

**批处理 vs 长驻**。训练的资源用完归还，适合排队、配额、公平分享；推理常驻，占着的资源不会自己释放，只能靠缩容。训练排队时被抢占是可接受的（丢一次 checkpoint 的进度），推理副本被抢占是用户可见的故障。混部时谁能抢谁、抢的代价怎么算，是配额与优先级设计的核心。

### 4. 共同点

矛盾之下有三个共同点，它们是平台设计能统一的部分：

- **两者都要"多 Pod 一个单位"**。训练任务每节点一个的那组 Pod、跨节点推理副本的 $$M$$ 个 Pod，都需要同时调度、同时销毁、稳定的组内寻址。这是 gang 语义与 LeaderWorkerSet / JobSet 这类"Pod 组"抽象共用的基础。
- **两者都要 GPU 有属性**。训练要同型号同拓扑，推理要按显存大小选卡。device plugin 的"计数"模型对两者都不够，DRA 的属性选择对两者都有用。
- **两者的成本都要落到 GPU 时间上**。训练按任务算、推理按 token 算，最后都要分摊到"哪张卡在哪段时间归谁"。

所以本系列把两者放在同一个平台里讨论：资源层的大部分机制对两者通用，差别集中在调度策略与交付层。

**小结**：训练要一段不可中断的整块资源，推理要一条随时增减、每段都不能断的流水；独占与共享、拓扑与弹性、批处理与长驻三处直接冲突，共同点是 Pod 组、GPU 属性和按 GPU 时间记账。

## 十二、回顾：两张需求表与平台的两层

### 1. 平台的两层

九个问题的填法按"引擎之下"与"引擎之外"分成两层。资源层的输入是裸节点与引擎的资源请求，输出是一组配好 GPU、网络、存储、能互相找到的 Pod；交付层的输入是这些 Pod，输出是一个有地址、有 [SLA](# "tip: Service Level Agreement，服务等级协议：对外承诺的可用性与延迟指标；内部用的目标值叫 SLO。")、有配额、有账单的服务。

![平台机制全局图：组件装在哪、属于哪一层](/img/in-post/ai-platform-engine-requirements-and-architecture-two-layers.svg)

**说明**：

- **颜色是层，位置是组件装在哪。**蓝色属于资源层，橙色属于交付层，绿色属于可观测与成本；白色的 Pod、内核与硬件、集群外的存储不是平台的组件，是平台服务的对象。
- **资源层的组件分在两处。**调度、任务表达和两个 Operator 是集群级的控制器；设备、网络、切分、存储四组是每台 GPU 节点上的组件，它们把 GPU、第二张网卡、切开的卡和卷放进 Pod：GPU 和卷两类 Pod 都要，第二张网卡主要给训练 Pod，切开的卡给推理 Pod。
- **交付层的组件都在集群级。**它们不碰节点：Serving 的控制器生成推理 Pod，网关把请求转发给推理 Pod。推理 Pod 和训练 Pod 一样，要先经过资源层的调度才能起来。
- **可观测与成本读两层的数。**两条虚线是指标的来源：左边是队列与分配状态，右边是网关的 token 计数和 DCGM Exporter 的硬件指标；`vllm:*` 指标由推理 Pod 自己暴露。

一个训练作业和一个推理请求依次经过哪些组件，见[总纲的两条路径图](/ai-platform-engineering.html#系列的整体主线)。

**资源层**把裸节点变成引擎能直接用的运行环境，内部分五个子层，前两层管一张卡，后三层管一组卡：

- **设备层**（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）：让容器看到 GPU，把 GPU 变成可调度的资源（第二章）。
- **切分层**（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）：让一张卡被多个 Pod 用（第七章）。
- **调度层**（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）：决定哪组 Pod 在什么时候上哪些节点，以及失败时整组怎么办（第三、六章）。
- **网络层**（[《RDMA 进容器》](/rdma-networking-in-containers.html)）：RDMA 进容器（第四章）。
- **存储层**（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）：通过 CSI 接并行文件系统、对象存储与缓存层（第五章）。

**交付层**把一组能跑的引擎 Pod 变成一个可以卖给用户的服务：按模型名路由、按租户限流、副本随负载伸缩、有 TTFT / TPOT 的 SLO、有按 token 的账单。两个子层自内向外：

- **Serving 层**（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)）：副本的生命周期，包括多 Pod 副本、扩缩容与优雅停机（第八、九章）。
- **网关层**（[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)）：请求的路由与治理（第九章）。

**可观测与成本**不属于其中任何一层，它读两层的数（[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)，第十章）。

两层的分界线是**"Pod 能跑了"**。资源层不知道 Pod 里跑的是训练还是推理、服务的是谁、值多少钱；交付层不知道 GPU 是怎么分出来的、网卡是怎么进容器的。它们通过三样东西耦合：

- **资源请求**：交付层用 K8s 的资源语言（`nvidia.com/gpu: 2`、`nodeSelector`、`ResourceClaim`）向资源层要卡；资源层不解释用途。
- **Pod 组抽象**：LeaderWorkerSet / JobSet 定义"哪些 Pod 是一组"，调度层据此做 gang；两层共用这个概念。
- **指标**：DCGM（资源层产出）与 `vllm:*`（引擎产出）在可观测与成本这一处汇合；成本分摊要同时用到"谁占了卡"与"谁发了请求"。

训练任务只走资源层：`TrainJob` 提交、Kueue 准入、Pod 起来、跑完释放，与交付层有关的只有任务级可观测与成本。推理服务两层都走：先由资源层给出 Pod，再由交付层包装成服务。

### 2. 核心问题：两张需求表

**4 节点 32 卡的训练任务**（设定见总览）：

| # | 需求 | 原生 Kubernetes 能否满足 | 补缺篇 |
| --- | --- | --- | --- |
| 1 | 4 个 Pod，每个恰好 8 张卡，全在一个节点上 | 部分：`resources.limits` 能表达 8，但 `nvidia.com/gpu` 要先由插件上报 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 2 | 32 张卡型号一致（都是 H100，不能混 A100） | 部分：靠 `nodeSelector` 按节点标签选；标签要 GFD 打；设备本身无属性 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 3 | 8 张卡之间 NVLink 全连接（整节点独占即可保证） | 是（整节点独占时）；非整节点时插件不保证给出拓扑最优的 8 张 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 4 | 4 个 Pod 同时调度，凑不齐就一个也不占 | 否：`kube-scheduler` 逐 Pod 调度，会出现 3/4 占着等 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 5 | 4 个节点在同一机柜 / 同一 spine 下 | 否：`podAffinity` 不能表达"任意一个同域"，也不为整组回退 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 6 | 团队配额 32 卡；对方空闲时可借用、对方要用时归还 | 否：`ResourceQuota` 是硬上限，没有队列、借用与归还 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 7 | Pod 与 RANK 的稳定映射；`MASTER_ADDR` 在 worker 起来前可解析 | 部分：Indexed Job + headless Service 能给出序号与 DNS；变量要控制器注入 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 8 | 任一 Pod 失败，整组重建并从 checkpoint 恢复 | 否：Job 的 `backoffLimit` 是单 Pod 语义，没有组级重启 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 9 | 被抢占时优先抢刚写完 checkpoint 的任务 | 否：`PriorityClass` 抢占是单 Pod、不知道 checkpoint | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 10 | 节点间 RDMA；NCCL 不回退到 TCP | 否：CNI 只给一张 veth；`/dev/infiniband` 不在容器里 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| 11 | checkpoint 突发写：1 TB 级在 1 分钟内落盘 | 接口是（PVC）；带宽否：K8s 不做存储容量规划 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 12 | 数据集持续随机读，32 个 rank 并发 | 接口是（PVC）；性能取决于存储 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 13 | 任务结束整体释放 32 张卡 | 是：Job 完成即释放 | — |
| 14 | 任务级 GPU 利用率、每 rank 的 step 时间、排队时长 | 否：需要 DCGM + 按任务聚合的指标管线 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |
| 15 | 成本按任务分摊到团队 | 否：需要成本模型与 label 分摊 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |

Table: 训练任务的需求与原生 K8s 能否满足

15 条里原生完全满足的只有第 13 条。第 1、2、3、7、11、12 条是"接口有、能力缺"：Kubernetes 提供了字段，但字段背后的东西（设备上报、节点标签、存储带宽）要平台补。其余 8 条是模型层面的缺失，集中在调度（4–6、8、9）、网络（10）与可观测（14、15）。

**TP=2、副本数动态变化的推理服务**（设定见总览）：

| # | 需求 | 原生 Kubernetes 能否满足 | 补缺篇 |
| --- | --- | --- | --- |
| 1 | 每副本一个 Pod、2 张卡、同节点、最好 NVLink 相连 | 部分：2 张卡能请求；是否 NVLink 相连取决于插件的分配策略 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 2 | 显存独占：这 2 张卡上不能有别的进程 | 是（整卡分配时）；一旦切分共享，隔离由切分方案决定 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 3 | 小流量时段该模型用不满 2 张 80 GB 卡，想让别人用剩余部分 | 否：device plugin 不能把一张卡的一部分给别人 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 4 | 副本数按引擎指标（`vllm:num_requests_running`、`vllm:num_requests_waiting`）扩缩 | 否：HPA 默认只看 CPU / 内存；自定义指标要自建管线 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 5 | 高峰前提前扩容（一个副本就绪要 5 分钟以上） | 否：HPA 是反应式的；需要预测或低阈值策略 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 6 | 夜间缩到 1 甚至 0，且第一个请求能接受几分钟冷启动 | 部分：缩到 1 可以；缩到 0 要 `HPAScaleToZero`（v1.37 beta）且只认 Object / External 指标，管线仍要自建 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 7 | 就绪探针等到权重加载与预热完成 | 是：`readinessProbe` 打引擎的 `/health` | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 8 | 从 1 个副本扩到 6 个时，5 个新 Pod 并发读同一份 60 GB 权重 | 接口是；带宽否 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 9 | 滚动升级时等在途流式请求完成再终止旧副本 | 部分：`terminationGracePeriodSeconds` + `preStop`；引擎要配合 drain | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 10 | 请求不轮询：按每副本的 KV cache 使用率与队列长度选副本 | 否：Service 是轮询 / 随机；不知道副本状态 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 11 | 同前缀请求去同一副本（prefix cache 命中） | 否：Service 无会话亲和到内容 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 12 | 按请求体的 model 字段路由到对应模型的副本集合 | 否：HTTPRoute 按路径 / header 路由，不解析 body | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 13 | BF16 与 FP8 两个版本按 9:1 分流，按 header 定向 | 部分：HTTPRoute 权重与 header 匹配可做；后端仍要能区分版本 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 14 | 租户 A 每分钟 100 万 token、租户 B 30 万；超了排队而非拒绝 | 否：没有 token 计数，没有租户概念，没有排队 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 15 | TTFT / TPOT 分位数、goodput、每百万 token 成本 | 否：需要引擎指标 + 网关计数 + 成本模型 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |

Table: 推理服务的需求与原生 K8s 能否满足

15 条里原生满足的是第 2（整卡时）、第 7 两条，"接口有、能力缺"的是第 1、6、8、9、13 条，其余 8 条是模型层面的缺失，集中在切分（3）、扩缩容（4、5）、路由（10–12、14）与可观测（15）。

### 3. 三种空缺，五组需求

两张表里原生满足不了的需求，按空缺的性质分三种：

| 性质 | 表现 | 填法 |
| --- | --- | --- |
| 缺一个插件 | GPU 不被识别（Insufficient `nvidia.com/gpu`）；RDMA 设备不在容器里 | device plugin / Operator，机制不变 |
| 缺一个概念 | "一组 Pod"（gang、多 Pod 副本）<br/>"设备的属性"<br/>"配额与队列" | 新 CRD + 控制器，或调度器扩展；改变对象模型 |
| 缺一个信号 | 扩缩容看不到引擎队列<br/>路由看不到副本状态<br/>成本看不到 token | 指标管线 + 扩展点（KEDA、EPP、OpenCost） |

Table: 原生 Kubernetes 的三种空缺

第一类装上就好，第二类要改用新的对象来表达工作负载，第三类要把引擎与平台之间的信息通道建起来。后面八篇大致按这个难度递进。按问题归组，是五组：

| 组 | 训练表 | 推理表 | 机制 | 篇 |
| --- | --- | --- | --- | --- |
| GPU 是不透明整数：无属性、无拓扑、不可分 | 1、2、3 | 1、3 | device plugin 上报 + GFD 标签<br/>DRA<br/>切分 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 没有"一组 Pod"：无 gang、无组级重启 | 4、7、8 | — | Kueue / Volcano<br/>TrainJob<br/>LWS | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)<br/>[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 没有队列、配额借用、拓扑与抢占策略 | 5、6、9 | — | ClusterQueue / cohort / TAS；PodGroup | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 一张网卡；存储只有接口没有规划 | 10、11、12 | 8 | Multus + RDMA plugin；CSI 与存储选型 | [《RDMA 进容器》](/rdma-networking-in-containers.html)<br/>[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 交付信号缺失：扩缩容、升级、路由、租户、成本 | 14、15 | 4–6、9–15 | KEDA<br/>InferencePool + EPP<br/>DCGM + OpenCost | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)<br/>[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)<br/>[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |

Table: 原生满足不了的五组需求

训练与推理的空缺**大半不重叠**：训练独有的是 gang、队列与网络，推理独有的是扩缩容与路由。两者共同的空缺有三组：GPU 是不透明整数、存储只有接口没有规划、交付与成本信号。

反过来看，原生满足的部分也不少：Pod 的资源请求语法、headless Service 的稳定 DNS、Indexed Job 的序号、readinessProbe、PVC 抽象、HTTPRoute 的权重分流。平台组件几乎都建立在这些原生能力之上而非绕开它们：Kueue 用的是 Job 的 `suspend` 字段，LeaderWorkerSet 生成的是 StatefulSet，InferencePool 挂在 HTTPRoute 下面。**扩展而非替换**是这一层生态的共同选择，扩展机制本身见[《Kubernetes 的扩展点》](/kubernetes-extension-points-controllers-scheduler-kubelet.html)。

### 4. 组件全景表

把两层图展开成表，每个组件标注它填的空缺、解决的问题：

| 层 | 组件（版本） | 填的空缺 | 解决的问题 | 篇 |
| --- | --- | --- | --- | --- |
| 设备 | NVIDIA GPU Operator v26.7.0 | 缺插件：驱动、Toolkit、插件 | 容器看到 GPU；节点标签有型号 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| ^^ | k8s-device-plugin v0.20.0 | 缺插件：GPU 作为资源 | 一直 Pending | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| ^^ | DRA（Kubernetes v1.37.0，`resource.k8s.io/v1`） | 缺概念：设备属性 | 按显存 / 型号 / 拓扑选卡 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| ^^ | NVIDIA Container Toolkit v1.20.0 | 缺插件：设备注入容器 | 容器内有 `/dev/nvidia*` 与 libcuda | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 切分 | MIG（GPU Operator MIG Manager） | 缺概念：一张卡的一部分 | 60 GB 空着；硬件隔离 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| ^^ | 时间片 / MPS（device plugin sharing） | 缺概念：一张卡的一部分 | 开发环境共卡，无 / 弱隔离 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| ^^ | HAMi v2.10.0 | 缺概念：按显存与算力比例请求 | 60 GB 空着；软件隔离 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 调度 | Kueue v0.19.4 | 缺概念：队列、配额、gang 准入 | 只调上 3 个；团队配额与借用 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| ^^ | Volcano v1.15.2 | 缺概念：批调度器 | gang、公平分享、拓扑 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| ^^ | Kubeflow Trainer v2.3.0 | 缺概念：训练任务对象 | `RANK` / `MASTER_ADDR` 注入；一个挂掉全停 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| ^^ | KubeRay v1.7.0 | 缺概念：Ray 集群对象 | Ray 任务与服务的表达 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)<br/>[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 网络 | NVIDIA Network Operator v26.7.0 | 缺插件：RDMA 驱动栈 | all-reduce 慢 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| ^^ | Multus CNI v4.3.1 | 缺概念：第二张网卡 | RDMA 网卡进 Pod | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| ^^ | k8s-rdma-shared-dev-plugin v1.5.4 | 缺插件：RDMA 设备作为资源 | `/dev/infiniband` 进容器 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| 存储 | CSI（PFS / 对象存储 / 缓存层） | 缺规划：突发写与并发读带宽 | checkpoint 写不完；权重分发 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| Serving | LeaderWorkerSet v0.10.0 | 缺概念：多 Pod 一副本 | 跨节点 TP / PP 副本；PD 分离 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| ^^ | KServe v0.20.0 | 缺概念：推理服务对象 | InferenceService / LLMInferenceService | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| ^^ | llm-d v0.9.0 | 缺概念：LLM Serving 栈 | PD 分离、KV 感知路由的整体方案 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)<br/>[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| ^^ | KEDA v2.20.2 | 缺信号：按引擎指标扩缩 | HPA 不扩容、扩容晚 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 网关 | Gateway API Inference Extension v1.6.1 | 缺概念：InferencePool | 副本不可互换的后端集合 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| ^^ | llm-d-router v0.10.0（EPP） | 缺信号：按副本状态选后端 | 排到满的副本上 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| 可观测 | DCGM Exporter 4.6.0-4.8.3 | 缺信号：硬件指标 | 分配率 vs 使用率 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |
| ^^ | OpenCost v1.121.2 | 缺信号：成本分摊 | 说不清谁用了多少 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |

Table: 组件全景表

<details markdown="1"><summary>源码与字段：各组件的核心对象</summary>

- GPU Operator v26.7.0 `api/nvidia/v1/clusterpolicy_types.go` 的 `ClusterPolicySpec` 是设备层的总开关；MIG Manager 按 `nvidia.com/mig.config` 节点标签配置；时间片与 MPS 是 k8s-device-plugin v0.20.0 `api/config/v1` 的 `sharing` 配置。
- Kueue v0.19.4 `apis/kueue/v1beta2/clusterqueue_types.go` 的 `ClusterQueueSpec.CohortName`，`ReclaimWithinCohort` / `BorrowWithinCohort`；`resourceflavor_types.go` 的 `ResourceFlavorSpec.NodeLabels`；`topology_types.go` 的 `Topology` CRD。
- Volcano v1.15.2 `staging/src/volcano.sh/apis/pkg/apis/scheduling/v1beta1/types.go` 的 `PodGroupSpec.MinMember`、`QueueSpec.Capability` / `Deserved` / `Guarantee`；`pkg/scheduler/plugins/gang/gang.go`。
- Kubeflow Trainer v2.3.0 `pkg/apis/trainer/v1alpha1/trainjob_types.go`、`trainingruntime_types.go`：`TrainJobSpec.RuntimeRef`，`Trainer.NumNodes`、`Trainer.NumProcPerNode`，基于 JobSet。KubeRay v1.7.0 `ray-operator/apis/ray/v1` 的 `RayClusterSpec`、`RayJobSpec`、`RayServiceSpec`。
- Network Operator v26.7.0 的 `NicClusterPolicy` 装 RDMA 驱动栈。
- LeaderWorkerSet v0.10.0 `api/leaderworkerset/v1/leaderworkerset_types.go` 的 `LeaderWorkerSetSpec.LeaderWorkerTemplate`，`api/disaggregatedset/v1/` 为 PD 分离的独立 API group。
- KServe v0.20.0：`InferenceService`（`serving.kserve.io/v1beta1`）面向传统模型；`LLMInferenceService`（`pkg/apis/serving/v1alpha2/llm_inference_service_types.go`，`v1alpha2` 为存储版本，`v1alpha1` 仍可用）面向 LLM 并内置 llm-d 的架构。
- KEDA v2.20.2 `apis/keda/v1alpha1/scaledobject_types.go` 的 `ScaledObjectSpec.Triggers`，`pkg/scalers/prometheus_scaler.go`。
- Gateway API Inference Extension v1.6.1 `api/v1/inferencepool_types.go`：`InferencePool`（`inference.networking.k8s.io/v1`）、`EndpointPickerRef`；EPP 实现在 llm-d-router v0.10.0 `cmd/epp`、`pkg/epp`；`InferenceObjective` 在 llm-d-router `apix/v1alpha2`。
- DCGM Exporter 4.6.0-4.8.3 `etc/default-counters.csv`：`DCGM_FI_DEV_GPU_UTIL`、`DCGM_FI_DEV_FB_USED` 默认开启，`DCGM_FI_PROF_SM_ACTIVE` 默认注释。OpenCost v1.121.2 `pkg/costmodel/allocation.go` 的 allocation 逻辑含 GPU 字段。

</details>

### 5. 同位替代：Slurm 与 Ray

Slurm 与 Ray 不是两层图上的一层，而是**资源层调度部分的替代实现**，所以叫同位替代。

**Slurm** 是 HPC 集群二十年的标准答案。`sbatch` 提交、partition 是队列、GRES 表达 GPU、`--exclusive` 独占节点、backfill 调度填空隙、拓扑插件按交换机层级放任务：训练任务的全部需求它都原生满足，gang 是它的默认语义而非扩展。它的短板恰好是推理侧：没有 Service、没有滚动升级、没有自动扩缩容，容器也不是它的原生单位。Slinky 项目的 slurm-operator v1.2.2（`api/v1beta1` 的 `Controller`、`NodeSet`、`LoginSet` 等 CRD）把 Slurm 的控制面与计算节点作为 Kubernetes 对象来运行，是两个世界的一种桥接方式。

**Ray** 自己有调度器（placement group、资源标签、actor），自己管进程组，自己做弹性。Ray Train 跑训练、Ray Serve 跑推理，都在 Ray 的抽象里。放到 Kubernetes 上，KubeRay 的 `RayCluster` / `RayJob` / `RayService` 申请节点级资源，Ray 在拿到的节点里再做细粒度调度，形成**两层调度器**。它适合 Python 逻辑重、多阶段流水线的场景；代价是 Ray 拿到的资源在 Kubernetes 看来已经"用掉了"，两层之间的利用率信息不通。

Slurm 替代的是调度层（并且顺带替代了任务表达），Ray 替代的是调度层加 Serving 层（但都在自己的边界内）。本系列以 Kubernetes 生态为主线，两者只在[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)与[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)作对照。

### 6. 每叠一层的代价

各章的副作用有三种共同模式：

- **版本契约的层数**。一个能用 GPU 的 Pod 依赖驱动、Container Toolkit、device plugin、CUDA Runtime 四层各自的版本，加上 Kubernetes 自身、Operator、调度器扩展、CRD 的 API 版本。总纲的版本基线表里有二十多个项目，升级任何一个都要检查它与相邻层的契约。
- **两套对象模型**。每个 CRD 都是对原生对象的一次包装，排障时要穿过这层包装找到底下的 Pod。"扩展而非替换"的好处是原生工具（`kubectl describe`、事件、标签）都还能用，代价是**对象数量翻倍**：一个 `TrainJob` 背后是 JobSet、Job、Pod 三层，一个 `LLMInferenceService` 背后是 Deployment（多节点时是 LeaderWorkerSet 与它生成的 StatefulSet）、Pod、InferencePool、HTTPRoute。
- **信号延迟的叠加**。从负载上升到新副本可用，要经过指标采集、扩缩容控制器、调度、拉镜像、加载权重、就绪各段（第八章），平台每加一个环节，这个数字就多一项。

### 7. 什么场景不该上这一层

- **单团队、固定负载、几台机器**。三台 8 卡机跑一个团队的训练，`torchrun` 直接上 SSH 或用 Slurm 就够了，gang 与配额没有多租户就没有意义。
- **只有推理、只有小模型、副本数固定**。一个 Deployment 加 Service 加 HPA（就算看 CPU 也无所谓，因为不扩）可能足够；InferencePool 与 EPP 的收益在副本多、请求长短悬殊、prefix 重复率高时才明显。
- **云上托管服务能接受黑盒**。各云的 GPU 节点池替你做了设备层，托管推理服务替你做了交付层的大部分；代价是排障时看不到内部、换厂商时经验不迁移。托管方案替掉的主要是两头，中间的调度、切分与规划仍然留在你手上：

| 层 | 自建要装的 | 托管方案替你做了什么 | 仍然留给你的 |
|---|---|---|---|
| 设备 | GPU Operator、device plugin / DRA、Container Toolkit | 云 GPU 节点池预装驱动、Toolkit、device plugin，节点自带型号标签 | 驱动 / CUDA 版本跟随云镜像节奏；DRA 通常要自己开启 |
| 切分 | MIG Manager、时间片 / MPS、HAMi | 节点池可选固定 MIG 规格 | 动态改 profile、软件切分、隔离与利用率的取舍 |
| 调度 | Kueue / Volcano、Kubeflow Trainer | 托管 Kubernetes 基本不做；个别云有托管队列 / 批调度产品 | 配额、gang、拓扑、抢占策略几乎全部自建 |
| 网络与存储 | Network Operator、Multus、RDMA plugin、CSI | RDMA 实例自带驱动与 CNI 配置；托管并行文件系统提供 CSI | 突发写与并发读的容量规划；NCCL 是否真走了 RDMA 的验证 |
| Serving | LeaderWorkerSet、KServe / llm-d、KEDA | 托管推理服务：副本、扩缩、就绪全部黑盒 | 冷启动与扩缩策略不可调；自定义引擎参数受限 |
| 网关 | Inference Extension + EPP | 托管模型 API 自带路由、限流、按 token 计费 | 多模型统一入口、跨厂商一致的租户配额 |
| 可观测与成本 | DCGM Exporter、OpenCost | 云监控给 GPU 基础指标；账单按实例小时 | 引擎指标、每百万 token 成本、分配率 vs 使用率 |

Table: 自建与托管方案各层的分工

### 8. 本系列的边界

本系列只讨论**引擎之下的资源层**与**引擎之外的交付层**，以下内容作为"需求来源"一句带过，不展开：

- **引擎内部**：训练框架的并行策略与状态切分、checkpoint 的格式与异步写法；推理引擎的请求调度、KV cache 管理、PD 分离在引擎内的实现。本文用到的只是它们对外的形状：进程组、环境变量、显存构成、指标名。
- **通信与网络协议内部**：NCCL 的算法与 channel、RDMA verbs、InfiniBand 与 RoCE 的差别。[《RDMA 进容器》](/rdma-networking-in-containers.html)只讨论如何让 RDMA 设备在容器里可用、如何验证 NCCL 走了正确的路径。
- **GPU 硬件与 kernel 性能**：[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)讨论 MIG 时用到"SM 与显存带宽被分区"这个事实，不展开它对 kernel 的影响。
- **Kubernetes 一般原理**：Pod、Deployment、Service、Job 假定已知；CRD 与控制器、准入、调度器扩展、device plugin、CNI / CSI 等扩展机制见[《Kubernetes 的扩展点》](/kubernetes-extension-points-controllers-scheduler-kubelet.html)。
- **数据平台、实验管理、应用层**：数据怎么来、模型怎么评、RAG 与 Agent 怎么写，都在本系列之外。

边界的另一侧是硬件：本系列以 **Kubernetes 上的 NVIDIA GPU** 为主线；AMD 有对应的 device plugin 与 Operator，机制高度对应，在[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)与[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)提及差异；其他加速器不在范围内。

### 9. 全系列术语表

后续八篇会反复使用下面这些平台对象和度量的名字，各篇的总览会复述用到的部分。TP、NCCL、RDMA、DCGM 这类缩写的全称与读法在[总纲的缩写表](/ai-platform-engineering.html#glossary)里：

| 术语 | 含义 | 首次展开 |
| --- | --- | --- |
| MIG profile | 一张 GPU 切成的硬件分区规格，如 1g.5gb、3g.20gb；device plugin 上报为 `nvidia.com/mig-1g.5gb` | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 时间片 / MPS | device plugin 的 sharing 配置：一张卡上报为 N 个副本；时间片无隔离，MPS 合并 CUDA context | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| HAMi | 软件层 GPU 切分：`nvidia.com/gpumem`、`nvidia.com/gpucores` 表达显存与算力比例 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| gang（gang scheduling） | 一组 Pod 要么全部调度要么全部不调度；Volcano PodGroup 的 minMember、Kueue 的 Workload 准入 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| cohort | Kueue 中一组 ClusterQueue 的集合，成员之间可以借用彼此的空闲配额（`ClusterQueueSpec.CohortName`） | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| ResourceFlavor | Kueue 中资源的"口味"：一组节点标签与污点对应一种硬件（如 H100 与 A100 各一个 flavor） | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| Workload | Kueue 为每个被管理的 Job 创建的准入对象，记录它要多少配额、被哪个 ClusterQueue 准入 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| TAS | Kueue 的 Topology-Aware Scheduling：Topology CRD（v1beta2）定义层级，Workload 按层级紧凑放置 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| PodGroup / Queue | Volcano 的调度单位与队列；Queue 有 capability / deserved / guarantee 三个配额语义 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| TrainJob | Kubeflow Trainer 的训练任务对象，引用 TrainingRuntime，底层生成 JobSet | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| GPUDirect RDMA | 网卡直接读写 GPU 显存，NCCL 跨节点通信不经过主机内存 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| NetworkAttachmentDefinition | Multus 的 CRD，定义 Pod 可以额外挂的一张网卡 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| LeaderWorkerSet（LWS） | 一个 leader 加 N 个 worker 作为一个副本单元的 Kubernetes 对象；多节点推理的标准表达 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| PD 分离 | prefill 与 decode 跑在不同的 Pod 组里，中间传 KV cache；两组独立扩缩 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| InferencePool | Gateway API Inference Extension 的 CRD：一组同模型同硬件的 Pod，替代 Service 作为路由后端 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| EPP（Endpoint Picker） | Envoy ext_proc 外部处理器，按每个副本的队列、KV cache、LoRA 状态选目标 Pod；llm-d-router 实现 | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| InferenceObjective | 表达请求优先级的扩展 API（llm-d-router `apix/v1alpha2`） | [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html) |
| TTFT / TPOT | 首 token 延迟（排队 + prefill）/ 每输出 token 时间（decode 每步）；`vllm:time_to_first_token_seconds`、`vllm:inter_token_latency_seconds` | 本文第八章 |
| goodput | 单位时间内满足 SLO（TTFT 与 TPOT 都在阈值内）的请求或 token 数；与吞吐的差是"跑了但没用"的部分 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |
| 分配率 / 使用率 | 分配率：被 Pod 请求占用的 GPU 比例<br/>使用率：`DCGM_FI_PROF_SM_ACTIVE` 这类真实负载<br/>差距是平台改进空间 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |
| `DCGM_FI_DEV_GPU_UTIL` | "有 kernel 在跑"的时间比例，不是算力利用率；与 SM_ACTIVE 的区别是[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)的起点 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |

Table: 全系列术语表

## 十三、实践：`mini-platform/cluster/` 与 `probes/`

练手项目 `mini-platform/` 是一个从零搭起的最小 AI 平台，后面每篇各加一批文件。本篇只做两件事：把集群搭起来，提交一个注定 Pending 的 GPU Pod 并读懂它的事件。**不装任何 GPU 相关组件**——[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)装上 GPU Operator 之后，同一份 manifest 会变成 Running，前后对照是理解 device plugin 的最短路径。

`cluster/nodes.md`——节点清单与约束：

```text title="cluster/nodes.md：节点清单与约束"
mini-platform / cluster/nodes.md -- node inventory for the whole series

角色            数量   建议规格                            说明
──────────────  ────  ─────────────────────────────────  ──────────────────────────────────────────────
control-plane    1    4 vCPU / 8 GB，无 GPU                 kubeadm init；带 node-role.kubernetes.io/control-plane 污点
gpu-worker       3    每台 1 张 NVIDIA GPU（云上单卡按需实例即可）  kubeadm join；本篇不装驱动之外的任何 GPU 组件

硬件对后续篇目的影响：
- 《容器里的 GPU》《AI 任务调度》《Serving 平台》《模型网关与多租户》《可观测、成本与 FinOps》：任意 NVIDIA GPU 即可（T4 / L4 / A10 都行）
- 《GPU 共享与切分》的 MIG 部分：需要 A100 或 H100；没有则只做 HAMi 与时间片
- 《RDMA 进容器》：需要 IB 或 RoCE 网卡的实例；没有则用 host network 做配置走读

Kubernetes 版本：v1.37.0（DRA 的 resource.k8s.io/v1 是 GA 版本；《容器里的 GPU》会用到）
容器运行时：containerd（《容器里的 GPU》里 Container Toolkit 与 CDI 的配置以它为准）
CNI：任意（Calico / Cilium / Flannel）；《RDMA 进容器》加 Multus 时保留它作为默认网络

kubeadm 的最小命令序列（控制面节点）：
  kubeadm init --kubernetes-version v1.37.0 --pod-network-cidr <CNI 要求的网段>
  # 安装 CNI
  kubeadm token create --print-join-command        # 在三台 worker 上执行输出的 join 命令

本篇结束时的预期状态：
  kubectl get nodes                                 # 4 个 Ready
  kubectl get node <gpu-worker> -o jsonpath='{.status.allocatable}'
  # 输出里只有 cpu / memory / ephemeral-storage / pods / hugepages-*，没有 nvidia.com/gpu
```

`probes/pending-gpu-pod.yaml`——一个请求 GPU 的最小 Pod：

```yaml title="probes/pending-gpu-pod.yaml"
# mini-platform / probes/pending-gpu-pod.yaml
# 在裸集群（未装 device plugin）上提交，预期 Pending；《容器里的 GPU》装完 GPU Operator 后同一份 manifest 预期 Running。
apiVersion: v1
kind: Pod
metadata:
  name: gpu-probe
  namespace: default
  labels:
    app: gpu-probe
spec:
  restartPolicy: Never
  containers:
    - name: probe
      image: nvidia/cuda:12.8.1-base-ubuntu22.04
      command: ["nvidia-smi", "-L"]
      resources:
        limits:
          nvidia.com/gpu: 1
```

**说明**：

1. `nvidia.com/gpu` 只写在 `limits` 里：扩展资源要求 `requests` 与 `limits` 相等，只写 `limits` 时 Kubernetes 会把 `requests` 设为同值。
2. 命令是 `nvidia-smi -L`，[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)里它会列出容器内可见的那张卡；本篇它不会有机会运行。

提交并观察：

```bash title="提交并观察 gpu-probe"
kubectl apply -f probes/pending-gpu-pod.yaml
kubectl get pod gpu-probe            # STATUS 一直是 Pending
kubectl describe pod gpu-probe
```

`describe` 输出末尾的 Events 形态如下（**示意**，节点数与措辞随集群与版本略有差异）：

```text title="describe 输出末尾的 Events（示意）"
Events:
  Type     Reason            Age   From               Message
  ----     ------            ----  ----               -------
  Warning  FailedScheduling  12s   default-scheduler  0/4 nodes are available: 1 node(s) had untolerated taint
                                                      {node-role.kubernetes.io/control-plane: }, 3 Insufficient nvidia.com/gpu.
                                                      preemption: 0/4 nodes are available: 1 Preemption is not helpful for
                                                      scheduling, 3 No preemption victims found for incoming pod.
```

**说明**：

- `0/4 nodes are available`：Filter 阶段没有一个节点通过。`FailedScheduling` 事件由 kube-scheduler 发出，Pod 会留在调度队列里周期性重试，所以 `Age` 会不断刷新而事件只有一条。
- `1 node(s) had untolerated taint {node-role.kubernetes.io/control-plane: }`：控制面节点因污点被排除，与 GPU 无关。
- `3 Insufficient nvidia.com/gpu`：三台 worker 都被 `noderesources/fit.go` 的 `fitsRequest()` 判为该扩展资源不足。注意这里的措辞是"不足"而不是"不存在"——对调度器来说，节点 `allocatable` 里没有这个键与这个键等于 0 是同一回事。三台机器上各有一张物理 GPU，但没有任何组件把它上报给 kubelet。
- `preemption: ... No preemption victims found`：调度器尝试了抢占，但抢占只能腾出**已被其他 Pod 占用**的资源；这个资源在节点上根本没有登记，杀掉谁都没用。

验证根因：

```bash title="验证根因：allocatable 里没有 nvidia.com/gpu"
kubectl get nodes -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
# GPU 列全部为 <none>
```

这就是第二章说的"GPU 在 Kubernetes 里只是一个整数"的零值形态。[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)装上 GPU Operator，`allocatable` 里出现 `nvidia.com/gpu: 1`，同一个 Pod 被调度、`nvidia-smi -L` 打印出一张卡——然后问：它是怎么知道容器里该有哪些设备文件和哪几个 `.so` 的。

清理：

```bash title="删掉探针 Pod"
kubectl delete -f probes/pending-gpu-pod.yaml
```

## 十四、本文小结

### 1. 要点回顾

- **GPU Pod 一直 Pending**：调度器只认节点 `allocatable` 里的 `nvidia.com/gpu` 这个整数，`noderesources/fit.go` 的 `Fits()` 做减法；没有 device plugin 上报，值按 0 算。装上之后 GPU 仍是不透明的整数：无属性、无拓扑、不可分。
- **4 个 Pod 只调上 3 个**：训练任务是 $$W$$ 个强耦合的进程，`torchrun` 的 agent 通过 rendezvous 互相发现，注入 `MASTER_ADDR` / `MASTER_PORT` / `WORLD_SIZE` / `RANK` / `LOCAL_RANK`；按每节点一个 Pod 部署，4 节点 32 卡是 4 个 Pod、32 个进程。kube-scheduler 逐 Pod 调度，凑不齐时已起的 Pod 占卡空等，两个任务能互相卡死；拓扑与配额借用它也表达不了。gang、队列、配额在调度层补。
- **all-reduce 慢了一个数量级**：Pod 只有一张 veth，NCCL 打不开 RDMA 设备就静默退回 TCP；每进程一个 Pod 时同节点的 hostname 不同，NCCL 的 `getHostHash()` 把它们当成不同机器，节点内也走网卡。
- **checkpoint 写不完、GPU 等数据**：checkpoint 要突发写（1 TB 级在 1 分钟内约 17 GB/s），数据集要持续小块随机读，推理权重要并发读；PVC 有接口，没有带宽语义。
- **一个进程挂掉，32 张卡一起停**：每步以集合通信结束，失败的单位是整组；`SimpleElasticAgent._invoke_run()` 在 Pod 内整组重启 worker，节点或 Pod 没了由平台决定整组重建还是补节点；Job 的 `backoffLimit` 是单 Pod 语义，抢占要按 checkpoint 算代价。
- **60 GB 显存空着**：显存 = 权重 + KV cache，引擎按 `gpu_memory_utilization`（0.92）预留，剩下全给 KV cache，所以不能超卖；小模型独占整卡浪费，共享要隔离。
- **HPA 不扩容、扩容晚**：CPU 与 `DCGM_FI_DEV_GPU_UTIL` 都不说明推理负载；`vllm:num_requests_running` 与 `vllm:kv_cache_usage_perc` 领先、`vllm:num_requests_waiting` 兜底。扩容以分钟计，主项是权重加载，所以要提前扩，缩到零要算冷启动。
- **排到满的副本、升级切断回复**：Service 轮询不看 KV cache 与前缀，Deployment 的副本只有一个 Pod，30 秒优雅停机装不下流式请求；多 Pod 副本用 LeaderWorkerSet，路由用 InferencePool + EPP。
- **说不清谁用了多少**：分配率不等于使用率，`DCGM_FI_PROF_SM_ACTIVE` 默认不开；成本要分摊到"哪张卡在哪段时间归谁"。
- **训练与推理混部**：独占 vs 共享、拓扑 vs 弹性、批处理 vs 长驻三处冲突；差别在"要多久"。共同点是都要多 Pod 一个单位、都要 GPU 有属性、成本都落到 GPU 时间。
- **核心问题**：训练 15 条需求原生完全满足 1 条，推理 15 条满足 2 条。空缺分缺插件、缺概念、缺信号三种；训练卡在调度与网络，推理卡在扩缩容与路由，共同的空缺有三组：GPU 是不透明整数、存储只有接口没有规划、交付与成本信号。
- **平台分两层**：资源层（设备、切分、调度、网络、存储）把裸节点变成能跑的 Pod，交付层（Serving、网关）把 Pod 变成有 SLA 与配额的服务，可观测与成本读两层的数。分界线是"Pod 能跑了"；训练只走资源层，推理两层都走。Slurm 与 Ray 是调度部分的同位替代。每叠一层的代价是版本契约的层数、对象模型翻倍、信号延迟叠加。

### 2. 本篇涉及的源码与 CRD 位置

| 路径 | 内容 |
|---|---|
| PyTorch 2.13.0 `torch/distributed/run.py` | 模块文档：`--nnodes` / `--nproc-per-node` / `--rdzv-backend` / `--rdzv-endpoint` / `--rdzv-id` / `--max-restarts`<br/>环境变量 `MASTER_ADDR`、`MASTER_PORT`、`WORLD_SIZE`、`RANK`、`LOCAL_RANK`、`LOCAL_WORLD_SIZE`、`TORCHELASTIC_RUN_ID`<br/>"Failure Modes" 与 "Membership Changes" 两节 |
| PyTorch 2.13.0 `torch/distributed/elastic/agent/server/api.py` | `SimpleElasticAgent._invoke_run()`（监控循环：`SUCCEEDED` → `_exit_barrier()`；`FAILED` / `UNHEALTHY` → `_restart_workers()` 或停止）、`_rendezvous()`、`_monitor_workers()`；`local_elastic_agent.py` 的 `LocalElasticAgent` 是本机实现 |
| PyTorch 2.13.0 `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py` | `RendezvousSettings.min_nodes` / `max_nodes`、`_DistributedRendezvousOpExecutor`<br/>`rendezvous/api.py` 的 `RendezvousHandler.next_rendezvous()`<br/>`c10d_rendezvous_backend.py` 为默认后端 |
| vLLM v0.28.0 `vllm/v1/metrics/loggers.py` | `PrometheusStatLogger`：`vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc`、`vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`、`vllm:num_preemptions`、`vllm:time_to_first_token_seconds`、`vllm:inter_token_latency_seconds`、`vllm:request_queue_time_seconds` |
| vLLM v0.28.0 `vllm/config/cache.py`、`vllm/config/parallel.py` | `CacheConfig.gpu_memory_utilization`（默认 0.92）；`ParallelConfig.tensor_parallel_size` |
| Kubernetes v1.37.0 `pkg/scheduler/framework/plugins/noderesources/fit.go` | `Fits()`、`fitsRequest()`、`InsufficientResource`（`Reason` 为 `Insufficient <资源名>`） |
| Kubernetes v1.37.0 `staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto` | `ListAndWatch`、`GetPreferredAllocation`、`Allocate` 等 rpc；`pkg/kubelet/cm/devicemanager/manager.go` 的 `ManagerImpl.Allocate()` / `GetCapacity()` |
| Kubernetes v1.37.0 `staging/src/k8s.io/api/resource/v1/types.go` | DRA 的 `ResourceSlice`、`ResourceClaim`、`ResourceClaimTemplate`、`DeviceClass`（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)展开） |
| GPU Operator v26.7.0 `api/nvidia/v1/clusterpolicy_types.go` | `ClusterPolicySpec` |
| Kueue v0.19.4 `apis/kueue/v1beta2/clusterqueue_types.go`、`resourceflavor_types.go`、`topology_types.go` | `ClusterQueueSpec.CohortName`、`ReclaimWithinCohort` / `BorrowWithinCohort`<br/>`ResourceFlavorSpec.NodeLabels`<br/>`Topology` CRD |
| Volcano v1.15.2 `staging/src/volcano.sh/apis/pkg/apis/scheduling/v1beta1/types.go`、`pkg/scheduler/plugins/gang/gang.go` | `PodGroupSpec.MinMember`<br/>`QueueSpec.Capability` / `Deserved` / `Guarantee`<br/>gang 插件 |
| Kubeflow Trainer v2.3.0 `pkg/apis/trainer/v1alpha1/trainjob_types.go`、`trainingruntime_types.go`、`pkg/constants/constants.go` | `TrainJobSpec.RuntimeRef`<br/>TrainJob 侧 `Trainer.NumNodes`、`Trainer.NumProcPerNode`；Runtime 侧 `MLPolicy.NumNodes`<br/>`TorchEnvNumNodes = "PET_NNODES"` 等 torchrun 环境变量常量 |
| KubeRay v1.7.0 `ray-operator/apis/ray/v1/` | `RayClusterSpec`、`RayJobSpec`、`RayServiceSpec` |
| Slinky slurm-operator v1.2.2 `api/v1beta1/` | `ControllerSpec`、`NodeSetSpec`、`LoginSetSpec` |
| LeaderWorkerSet v0.10.0 `api/leaderworkerset/v1/leaderworkerset_types.go` | `LeaderWorkerSetSpec.LeaderWorkerTemplate`；`api/disaggregatedset/v1/` 为 PD 分离的独立 API group |
| KServe v0.20.0 `pkg/apis/serving/v1alpha2/llm_inference_service_types.go` | `LLMInferenceService`（`serving.kserve.io/v1alpha2` 为存储版本，`v1alpha1` 仍可用） |
| Gateway API Inference Extension v1.6.1 `api/v1/inferencepool_types.go` | `InferencePool`（`inference.networking.k8s.io/v1`）、`EndpointPickerRef`<br/>EPP 实现在 llm-d-router v0.10.0 `cmd/epp`、`pkg/epp`<br/>`InferenceObjective` 在 llm-d-router `apix/v1alpha2` |
| KEDA v2.20.2 `apis/keda/v1alpha1/scaledobject_types.go`、`pkg/scalers/prometheus_scaler.go` | `ScaledObjectSpec.Triggers`；Prometheus scaler |
| DCGM Exporter 4.6.0-4.8.3 `etc/default-counters.csv` | `DCGM_FI_DEV_GPU_UTIL`、`DCGM_FI_DEV_FB_USED` 默认开启；`DCGM_FI_PROF_SM_ACTIVE` 默认注释 |
| OpenCost v1.121.2 `pkg/costmodel/allocation.go` | allocation 合并逻辑中的 GPU 字段（[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)展开） |

Table: 本篇涉及的源码与 CRD 位置


## 十五、自测

1. 32 卡训练任务在原生 kube-scheduler 下最典型的失败形态是什么？为什么应用层重试解决不了？

   <details markdown="1"><summary>答案</summary>

   凑不齐 4 个节点时，已起的 Pod 占着卡在 rendezvous 里等；两个大任务各占一部分节点，都不释放、都凑不齐——死锁。因为决定“要么全起要么都不起”只能在调度 / 准入层做，Pod 已经起了再重试只是重复占卡。

   </details>

2. `torchrun` 给每个进程注入的环境变量里，平台关心哪五个？agent 发现一个 worker 失败时默认做什么？

   <details markdown="1"><summary>答案</summary>

   `MASTER_ADDR` / `MASTER_PORT` / `WORLD_SIZE` / `RANK` / `LOCAL_RANK`；`SimpleElasticAgent._invoke_run()` 让整组 worker 重启（任一失败其余在集合通信上卡住，单独重启一个没用）；agent 本身或节点消失则交给平台决定是任务失败还是补节点。

   </details>

3. 推理副本的扩容为什么“以分钟计、主项是权重加载”？这对扩缩容指标意味着什么？

   <details markdown="1"><summary>答案</summary>

   调度 + 拉镜像 + 把权重读进显存（70B 约 140 GB）+ 引擎初始化（profile、CUDA graph 捕获），常见 5–10 分钟；所以不能等 GPU 利用率高了再扩——要用引擎内部的领先指标（`num_requests_running`、`kv_cache_usage_perc`）并提前触发，`num_requests_waiting` 只做兜底。

   </details>

4. device plugin 的 `ListAndWatch` / `Allocate` 只能做什么？导致哪三个局限？

   <details markdown="1"><summary>答案</summary>

   上报设备 ID 列表与健康、按 kubelet 分配的 ID 注入设备；局限：只计数不带属性（型号、显存、拓扑）、不能表达跨 Pod 的共享、节点内 NVLink 偏好只是建议（`GetPreferredAllocation`）。

   </details>

5. 平台的“资源层”与“交付层”分界线在哪？训练与推理各走哪层？什么情况下不该自建平台？

   <details markdown="1"><summary>答案</summary>

   分界线是“Pod 能跑了”：资源层管设备、切分、调度、网络、存储；交付层管 Serving 与网关；可观测与成本读两层的数。训练只走资源层，推理两层都走。单团队固定负载、只有小模型固定副本、或能接受托管黑盒时，多叠一层的版本契约与信号延迟不值。

   </details>

6. 4 节点 32 卡的训练任务按每节点一个 Pod 部署，有几个 Pod、几个 worker 进程？如果改成每进程一个 Pod，同一节点上 8 个进程之间的 all-reduce 走什么路径，为什么？

   <details markdown="1"><summary>答案</summary>

   4 个 Pod（每个 `nvidia.com/gpu: 8`，Pod 里一个 `torchrun` agent 起 8 个 worker），32 个 worker 进程。改成每进程一个 Pod 后，同节点的 8 个 Pod hostname 各不相同，NCCL `getHostHash()` 算出的 hostHash 不同，`p2pCanConnect()` / `shmCanConnect()` 都判为不同机器，节点内也走 NET（网卡），用不上 NVLink。

   </details>

[^q0]: **训练任务（4 节点 32 卡）**15 条需求里原生 Kubernetes 完全满足的只有 1 条（任务结束整体释放）。"接口有、能力缺"的 6 条：卡数要插件上报、型号靠节点标签、非整节点时 NVLink 拓扑不保证、`RANK` / `MASTER_ADDR` 要控制器注入、checkpoint 突发写与数据集随机读的带宽。模型层面缺失的 8 条：gang、拓扑、配额借用、组级重启、按 checkpoint 抢占（[第三章](#三4-个-pod-只调上-3-个训练是一组进程调度器一个一个放)、[第六章](#六一个进程挂掉32-张卡一起停失败的单位是整组)），RDMA（[第四章](#四all-reduce-慢了一个数量级nccl-没走上-rdma)），任务级指标与成本分摊（[第十章](#十卡都分出去了说不清谁用了多少分配率使用率与成本)）。**推理服务（TP=2、副本数动态）**15 条里原生满足 2 条（整卡时的显存独占、就绪探针）；"接口有、能力缺"的 5 条：NVLink 相连的一对卡、缩到零、权重并发读、等在途请求的优雅停机、按 header 的灰度；模型层面缺失的 8 条集中在切分（[第七章](#七80-gb-的卡跑-7b60-gb-空着显存是硬约束)）、扩缩容（[第八章](#八hpa-盯着-cpu扩容总是晚负载信号在引擎里扩容要几分钟)）、路由与租户配额（[第九章](#九请求排到满的副本上升级切断回复service-与-deployment-的假设)）和可观测。**空缺分三种**：缺插件（GPU / RDMA 设备）、缺概念（Pod 组、设备属性、队列配额、多 Pod 副本）、缺信号（引擎指标驱动的扩缩容、路由、成本）；两者共同的空缺有三组：GPU 是不透明整数、存储只有接口没有规划、交付与成本信号。平台由此分两层：资源层把裸节点变成能跑的 Pod，交付层把 Pod 变成有 SLA 与账单的服务；训练只走资源层，推理两层都走（[「回顾」](#十二回顾两张需求表与平台的两层)）。

[^q1]: 调度器眼里的 GPU 是节点 `allocatable` 里的一个键 `nvidia.com/gpu` 加一个整数。`noderesources` 插件的 `Fits()` 把 Pod 的请求与"`allocatable` 减已分配"比较，键不存在与等于 0 是同一回事，所以没装 device plugin 时报 `Insufficient nvidia.com/gpu`。device plugin 通过 `ListAndWatch` 上报设备 ID，kubelet 据此写 `allocatable`；但它只能计数，型号、显存、NVLink 拓扑都表达不了，一个设备也只能给一个容器。

[^q2]: 训练任务的 32 个进程要在 rendezvous 里全部到齐才开始，而 kube-scheduler 逐 Pod 调度、不撤回已绑定的 Pod。第 4 个 Pod 放不下时，前 3 个起来的 Pod 里 `torchrun` 在 rendezvous 里等，占着 24 张卡空转；两个任务各占一半资源就互相卡死。要由知道"一组"的组件处理：Kueue 在准入时凑齐配额再放行，Volcano 在调度时整组绑定；拓扑与配额借用也在这一层补。

[^q3]: NCCL 跨节点要直接打开 `/dev/infiniband/*` 并注册显存，而 Pod 默认只有一张 CNI 给的 veth，容器里没有 RDMA 设备文件，NCCL 就退回 TCP socket，不报错。每进程一个 Pod 时，同节点 Pod 的 hostname 不同，NCCL 的 hostHash 不同，节点内也不用 NVLink 与共享内存。补法是 Multus 第二张网卡、RDMA device plugin、Network Operator 驱动栈，用 `NCCL_DEBUG=INFO` 确认走的是 `NET/IB`。

[^q4]: checkpoint 是周期性突发写，1 TB 在 1 分钟内写完要约 17 GB/s 聚合写入，平均带宽却很低；数据集是持续小块随机读，要 IOPS 与元数据性能。PVC 与 CSI 只负责把卷挂进 Pod，没有带宽语义，Kubernetes 不做存储容量规划。要按两种画像分别选型，或用分片与异步写降低 checkpoint 的同步带宽需求。

[^q5]: 每一步训练以 all-reduce 结束，任一进程没了，其余进程卡在下一次集合通信上直到超时，所以失败的单位是整组。`torchrun` 在 `--max-restarts` 内整组重启本机 worker 并重新 rendezvous；agent 或节点消失时，整组重建还是补节点由平台决定。Job 的 `backoffLimit` 只数单个 Pod，没有组级重启；`PriorityClass` 抢占也不知道 checkpoint，被打断的代价是上次 checkpoint 之后的全部算力。

[^q6]: 推理引擎启动时按 `--gpu-memory-utilization`（vLLM 默认 0.92）预留显存，权重之外全部给 KV cache。显存不能时间片轮转也不能 swap，第二个进程再按比例预留就 OOM，所以不能超卖；device plugin 又只能整卡分配。7B 模型权重 14 GB、KV 约 60 GB，流量低时大半空着。要让别人用这部分，只能靠 MIG、时间片 / MPS、HAMi 这些切分方式，在隔离与利用率之间取舍。

[^q7]: GPU kernel 在跑时 CPU 几乎空闲，CPU 利用率与推理负载无关；`DCGM_FI_DEV_GPU_UTIL` 一个 decode 请求就能推到接近 100%。负载信号在引擎内部：`vllm:num_requests_running` 与 `vllm:kv_cache_usage_perc` 领先、`vllm:num_requests_waiting` 兜底，要经 Prometheus 接到 KEDA 或 HPA 的外部指标。扩容晚是因为一个副本就绪要 5–10 分钟，主项是读权重，所以要用领先信号、低阈值或定时预扩容；缩到零省常驻成本，代价是下一个请求等几分钟。

[^q8]: Service 假设后端可互换，按轮询或随机分发，不看副本的 KV cache 与队列，也不管 prefix cache 在哪个副本；HTTPRoute 不解析请求体，按 model 字段路由与 token 配额都做不了。Deployment 假设副本是一个 Pod，跨节点 TP / PP 副本表达不了；`terminationGracePeriodSeconds` 默认 30 秒，流式请求可长达几分钟。补法是 LeaderWorkerSet 表达多 Pod 副本、`preStop` 加引擎 drain 做长时间优雅停机、InferencePool + EPP 按副本状态路由，租户与 token 配额建在网关上。

[^q9]: Kubernetes 只知道卡分配给了哪个 Pod（分配率），不知道卡上的真实负载（使用率），也不知道 Pod 属于哪个团队、服务了多少 token。使用率要看 `DCGM_FI_PROF_SM_ACTIVE` 这类 profiling 指标（默认不开），而不是 `DCGM_FI_DEV_GPU_UTIL`；请求侧要引擎的 `vllm:*` 指标与网关的 token 计数；成本由 OpenCost 按标签分摊到团队与模型，训练按任务算、推理折算到每百万 token。
