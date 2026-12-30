---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（01）：引擎的需求清单与资源层的整体架构"
subtitle: "What Engines Demand from the Platform, and How the Resource Layer Fits Together"
tags: [Kubernetes, GPU, MLOps, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-04
---

> **更新 @2026-12-31**：版本更新到 Kubernetes v1.38.0、PyTorch 2.16.0、NCCL 2.32.3、vLLM v0.35.0。变了的结论有两条：kube-scheduler 自带成组调度（原生 `PodGroup`），但默认关闭；vLLM 不设 `--gpu-memory-utilization` 时默认用满整卡。

一个刚装好的 Kubernetes 集群，三台 worker 每台插着一张 GPU。提交一个只有十几行的 Pod，`resources.limits` 里写 `nvidia.com/gpu: 1`，它一直 Pending。`kubectl describe pod` 的 Events 里只有一行：`0/4 nodes are available: 3 Insufficient nvidia.com/gpu`。三张卡明明在那里，`nvidia-smi` 在宿主机上能看到，调度器却说"不够"。

这一行事件是本系列正文的起点，因为它精确地暴露了原生 Kubernetes 与 AI 负载之间的第一道缝：**调度器不知道什么是 GPU**。它只知道节点的 `status.allocatable` 里有没有一个叫 `nvidia.com/gpu` 的键、值是几；没人往里写这个键，值就是零，零小于一，所以 Insufficient。要让这行事件消失，得装 [device plugin](# "tip: K8s 的设备插件机制：节点上的插件把本机有几个某种设备报告给 kubelet，调度器才能按这个数分配。")——这是[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的事。但装完之后，缝并没有合上，只是换了位置，变成四道新的：

1. 4 个 Pod（32 卡）的训练任务调度了 3 个就卡住；
2. 多机训练的 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库。分布式训练里 all-reduce 这类多卡之间交换数据的操作都由它完成。") 打不开 [RDMA](# "tip: Remote Direct Memory Access，远程直接内存访问：网卡直接读写对端机器的内存，不经过对端 CPU 和内核网络栈。InfiniBand 与 RoCE 是两种实现。") 设备，退回了 TCP；
3. 推理服务从 1 个副本扩到 6 个，5 个新 Pod 同时去读同一份 60 GB 的权重，存储被读满，几分钟过去还没有一个能接流量；
4. 一张 80 GB 的卡跑一个 7B 模型，剩下 60 GB 没人能用。

每一道缝后面都有一个组件，每个组件的存在都是因为引擎提出了某个原生 Kubernetes 没打算满足的要求。

所以在装任何组件之前，先把这些要求列出来。训练框架要什么？推理引擎要什么？两者要的东西哪些一致、哪些冲突？原生 Kubernetes 能满足哪些、满足不了哪些？满足不了的那些，分别由哪个组件去填？这一篇不装任何东西，只做这份清单，并用它把本系列后面几篇的组件放到一张图上。

清单只列问到**资源层**的需求：卡、调度、网络、存储，直到 Pod 能跑起来。按什么信号增减推理副本、一个请求发给哪个副本、怎样按租户限流和计费，是把 Pod 变成服务的事，由后面的《模型服务》和《模型上线与运维》两个系列讲。

本篇的核心问题：

> **一个 4 节点 32 卡的训练任务和一个 [TP](# "tip: Tensor Parallelism，张量并行：把每一层的矩阵切到多张卡上一起算，每层都要在卡之间交换中间结果，所以要放在 NVLink 相连的卡上。")=2、副本数动态变化的推理服务，各自对资源层提出的需求列成一张表，哪几条是原生 Kubernetes 满足不了的？[^q0]**

引擎的行为按 PyTorch 2.16.0 的 `torchrun`、NCCL 2.32.3 和 vLLM v0.35.0 核对，只用它们对外的接口，不进入内部实现；原生对象按 Kubernetes v1.38.0。

## 一、总览

集群上跑的是两类引擎，它们的要求可以各自压缩成一句话。本篇按「需求 → 空缺 → 补法」组织：第二、三章把训练框架和推理引擎的那句话各展开成一张需求清单，第四章把两张清单放在一起看冲突，第五章再按「平台要保证它活多久」把需求过一遍；第六章看原生 Kubernetes 的对象为什么接不住这些需求，第七章看资源层用哪六块组件来补；第八章用两张需求表回答核心问题，第九章算每叠一层的代价，第十章是实践。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：两类引擎的需求经矛盾与寿命两次对照，引出原生 Kubernetes 的空缺与资源层的补法，再用两张需求表回答核心问题
flowchart TB
    subgraph GR["引擎的需求：两类负载各要什么、要多久（第二到五章）"]
        direction TB
        C2["<b>训练任务的形态与需求（第二章）</b><br/>• torchrun 的进程组：rendezvous 等不齐，谁也不能开始<br/>• 一个进程挂掉，整个任务就停<br/>• 四条资源需求：整卡、RDMA、突发写、随机读<br/>• 一个 Pod 装几个进程"]
        C3["<b>推理服务的形态与需求（第三章）</b><br/>• 副本的三种形态：单卡、单 Pod 多卡、多 Pod 一副本<br/>• prefill 与 decode 可以拆成两种 Pod<br/>• 显存是硬约束，不能超卖<br/>• 扩容以分钟计，大头是读权重"]
        C4["<b>两组矛盾的需求（第四章）</b><br/>• 三对矛盾：独占与共享、拓扑与弹性、批处理与长驻<br/>• 共同点：多 Pod 一个单位、GPU 要有属性"]
        C5["<b>需求的寿命（第五章）</b><br/>• 每样东西平台要保证它活多久<br/>• 训练要一段不能断的时间，推理要随时增减<br/>• 寿命单位常常不是 Pod，而是一次 checkpoint 等"]
        C2 -->|"两张清单放在一起"| C4
        C3 -->|"两张清单放在一起"| C4
        C4 -->|"再按「要多久」过一遍"| C5
    end
    subgraph GG["原生 Kubernetes 缺什么，资源层怎样补（第六、七章）"]
        direction TB
        C6["<b>原生 Kubernetes 的假设与空缺（第六章）</b><br/>• 四个假设被 AI 负载逐条违背<br/>• kube-scheduler 逐 Pod 调度，device plugin 只计数<br/>• 三种空缺：缺插件、缺概念、缺信号"]
        C7["<b>资源层的整体架构（第七章）</b><br/>• 输入裸节点，输出能跑的 Pod<br/>• 六块：设备、切分、调度、网络、存储、可靠性<br/>• 从 Pod 到有 SLA 的服务，是交付层的事<br/>• Slurm 与 Ray 是同位替代"]
        C6 -->|"每个空缺由资源层的一块来补"| C7
    end
    subgraph GA["回答与落地（第八到十章）"]
        direction TB
        C8["<b>核心问题：两张需求表（第八章）</b><br/>• 32 卡训练任务：13 条，原生满足 2 条<br/>• TP=2 推理服务：5 条，原生满足 1 条<br/>• 其余归成四组：GPU 属性、成组、队列、网络与存储"]
        C9["<b>代价与边界（第九章）</b><br/>• 每叠一层：多一份版本契约，对象翻倍<br/>• 什么时候不该上：单团队、固定负载、几台机器<br/>• 托管替你做了哪一步，哪些仍要自己管"]
        C10["<b>实践（第十章）</b><br/>• 节点清单<br/>• 一个注定 Pending 的 GPU Pod：看调度器给的理由"]
        C8 -->|"补缺的每一层都有代价"| C9
        C9 -->|"从一个裸集群开始"| C10
    end
    C5 -->|"原生对象按 Pod 的一生设计，接不住"| C6
    C7 -->|"逐条标出原生能否满足、由哪一篇补"| C8
    classDef b fill:#e3f2fd,stroke:#1565c0;
    classDef e fill:#e8f5e9,stroke:#2e7d32;
    classDef r fill:#fdecea,stroke:#c62828;
    class C2,C3,C4,C5 b;
    class C6,C7 r;
    class C8,C9,C10 e;
```

**说明**：

- **训练任务的形态与需求**：$$W$$ 个进程同时起来、互相找到、写 checkpoint、别被打断；`torchrun` 注入的五个环境变量是训练框架与平台之间最窄的接口（[第二章](#二训练任务的形态与需求)）。
- **推理服务的形态与需求**：一个副本可能是一个 Pod，也可能是一组 Pod；显存是硬约束；扩容要几分钟，大头是把权重从存储读进显存（[第三章](#三推理服务的形态与需求)）。
- **两组矛盾的需求**：两张清单在独占与共享、拓扑与弹性、批处理与长驻三处冲突；共同点是平台能统一的部分（[第四章](#四两组矛盾的需求)）。
- **需求的寿命**：把需求再过一遍「要多久」，多数需求的寿命单位是一次 rendezvous、一次 checkpoint、一次扩容，不是 Pod（[第五章](#五需求的寿命平台要保证它活多久)）。
- **原生 Kubernetes 的假设与空缺**：Pod、Deployment、Service 建立在四个假设上，AI 负载逐条违背；空缺分缺插件、缺概念、缺信号三种（[第六章](#六原生-kubernetes-的假设与空缺)）。
- **资源层的整体架构**：六块组件把裸节点变成能跑的 Pod；「Pod 能跑了」就是资源层与交付层的分界线（[第七章](#七资源层的整体架构)）。
- **核心问题：两张需求表**：32 卡训练任务 13 条、TP=2 推理服务 5 条，逐条标出原生能否满足、由哪一篇补（[第八章](#八核心问题两张需求表)）。
- **代价与边界**：每叠一层多付什么、什么时候不该上这一层、托管服务替你做了哪一步（[第九章](#九代价与边界)）。
- **实践**：搭起集群，提交一个注定 Pending 的 GPU Pod 并读懂它的事件（[第十章](#十实践mini-platformcluster-与-probes)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 训练任务的形态与需求 | torchrun 的进程组与 rendezvous<br/>`MASTER_ADDR` / `WORLD_SIZE` / RANK<br/>一个进程挂掉为什么全停<br/>四条资源需求<br/>一个 Pod 装几个进程 |
| 三 | 推理服务的形态与需求 | 副本的三种形态<br/>prefill 与 decode 两种 Pod<br/>显存硬约束<br/>扩容时间<br/>缩容要等在途请求 |
| 四 | 两组矛盾的需求 | 独占 vs 共享、拓扑 vs 弹性、批处理 vs 长驻<br/>混部为什么难<br/>两者的共同点 |
| 五 | 需求的寿命 | 引擎要的七样东西各要活多久<br/>训练与推理的寿命对比<br/>三条结论 |
| 六 | 原生 Kubernetes 的空缺 | 四个假设与三种空缺<br/>kube-scheduler 的逐 Pod 模型<br/>device plugin 的计数模型<br/>一张网卡<br/>副本只能是一个 Pod |
| 七 | 资源层的整体架构 | 全局图<br/>六块组件各做什么<br/>交给交付层的是什么<br/>训练任务的三个等待点<br/>组件表<br/>Slurm 与 Ray 的位置 |
| 八 | 核心问题：两张需求表 | 32 卡训练任务与 TP=2 推理服务各一张表，"原生 K8s 能否满足"列与补缺的篇目 |
| 九 | 代价与边界 | 每叠一层的代价<br/>什么时候不该上这一层（含自建与托管的分工）<br/>本系列的边界 |
| 十 | 实践 | `mini-platform/` 的第一批文件：节点清单与一个注定 Pending 的 GPU Pod |
| 十一 | 小结 | 要点、源码与 [CRD](# "tip: CustomResourceDefinition：在 K8s 里注册新的资源类型，配合控制器扩展出原生没有的对象，如 TrainJob、ClusterQueue。") 位置 |
| 十二 | 自测 | 六道题 |

Table: 本文的章节安排

gang、cohort、ResourceFlavor、MIG profile 这些对象的名字，和 TP、NCCL、RDMA 这类缩写，都在[总纲的缩写与术语表](/gpu-cluster-and-resources.html#glossary)里。

## 二、训练任务的形态与需求

训练框架对平台的要求可以压缩成一句话：给它 $$W$$ 个进程，每个进程一张卡，让它们**同时**起来、能互相找到、之间有高带宽网络，再给它一个能周期性写几百 GB 的地方——然后别打断它。这句话里的每个词都是一条需求：

- W 个进程同时起来：→ 整数个 GPU；全员到齐才能开始（[gang](# "tip: gang scheduling：一组 Pod 要么全部调度，要么一个都不调度。")）
- 互相找到：→ 稳定的地址（MASTER_ADDR）与编号（RANK / WORLD_SIZE）
- 高带宽网络：→ 节点内 [NVLink](# "tip: NVIDIA GPU 之间的高速直连，带宽比 PCIe 高一个数量级。同一 NVLink 域里的卡互相通信最快。")、节点间 RDMA；拓扑接近
- 周期性写几百 GB：→ checkpoint 的突发顺序写带宽
- 别打断它：→ 抢占要考虑上次 checkpoint 之后的损失；一个进程挂了要整组重启

### 1. torchrun 启动的进程组

一个多机训练任务在平台眼里是**一组进程**。以 PyTorch 为例，每台机器上运行一个 `torchrun`（PyTorch 2.16.0 的 `torch/distributed/run.py`），它是一个 agent：本机起 `--nproc-per-node` 个 worker 进程，各绑一张卡，然后盯着它们。`--nnodes` 台机器上的 agent 通过 rendezvous 相互发现，共同构成一个大小为 $$W = \text{nnodes} \times \text{nproc\_per\_node}$$ 的进程组。

![torchrun 在 4 个节点上起的进程组](/img/in-post/engine-requirements-and-resource-layer-architecture-torchrun-process-group.svg)

`run.py` 的模块文档把这个结构定义为三层：`Worker` 是训练进程，`LocalWorkerGroup` 是一台机器上的 worker 集合，`WorkerGroup` 是全部节点 worker 的并集。平台需要理解的只有一件事：**这 $$W$$ 个进程在逻辑上是一个不可分的整体**，它们的编号由 rendezvous 统一分配，它们的通信拓扑在起来的那一刻就固定了。

### 2. rendezvous 与五个环境变量

rendezvous 是"$$W$$ 个进程如何互相找到并达成一致编号"的协议。`torchrun` 用 `--rdzv-backend`（默认 `static`，按给定的 `--master-addr` 和 `--node-rank` 组队，节点数固定；多机推荐 `c10d`，用 PyTorch 自带的 TCP store 协商，下面讲的是它）、`--rdzv-endpoint`（store 所在的地址与端口）、`--rdzv-id`（本任务的唯一 ID）三个参数定位它。所有节点的 agent 连到同一个 endpoint、报同一个 ID，`torch/distributed/elastic/rendezvous/dynamic_rendezvous.py` 里的 `_DistributedRendezvousOpExecutor` 等到参与者数量达到 `RendezvousSettings.min_nodes`（默认等于 `--nnodes`），关闭这一轮 rendezvous，给每个节点分配一个 `group_rank`。

之后每个 agent 为它的 worker 注入一组环境变量。`run.py` 的文档列了十几个，平台关心的是这五个：

- **MASTER_ADDR**：RANK 0 所在节点的地址；进程组用它初始化 c10d TCP store（后续 NCCL 的通信也从这个 store 起步）
- **MASTER_PORT**：MASTER_ADDR 上的端口
- **WORLD_SIZE**：进程组的总大小 W
- **RANK**：本进程在 0..W-1 中的全局编号
- **LOCAL_RANK**：本进程在本节点上的编号（0..nproc_per_node-1），代码里 device_ids=[int(os.environ["LOCAL_RANK"])]

这五个变量是训练框架与平台之间**最窄的接口**。任何一个把训练任务搬进 Kubernetes 的方案——[Kubeflow Trainer](# "tip: Kubeflow 社区的训练任务控制器：用 TrainJob 对象描述分布式训练，生成 Pod 并注入 RANK 等环境变量。") 的 `TrainJob`、[Volcano](# "tip: 面向批处理的 K8s 调度器，替换 kube-scheduler，原生支持 gang、队列与公平分享。") 的 `vcjob`、手写的 [Indexed Job](# "tip: completionMode 为 Indexed 的 Job：每个 Pod 有一个固定序号 0..N-1，通过注解和环境变量传给容器。")——本质上都在做同一件事：让每个 Pod 起来时能算出自己的 `RANK`，能解析出 `MASTER_ADDR` 指向的那个 Pod。Kubeflow Trainer 2.4.0 在 `pkg/constants/constants.go` 里定义的 `PET_NNODES`、`PET_MASTER_ADDR` 等常量正是这些变量的 `torchrun` 别名（`PET_` 前缀由 `torchrun` 识别为参数）。这要求平台提供两样东西：**稳定的 DNS 名**（Pod 重启后地址不变，否则 `MASTER_ADDR` 失效）与**稳定的序号**（Pod 与 `RANK` 的映射不变）。原生 Kubernetes 用 [headless Service](# "tip: clusterIP 为 None 的 Service：不做负载均衡，DNS 直接解析到各个 Pod，配合 StatefulSet 或 Indexed Job 给每个 Pod 一个稳定的域名。") 加 StatefulSet 或 Indexed Job 可以做到，但这只是必要条件，第六章会看到还缺什么。

### 3. 为什么一个进程挂掉整个任务就停

分布式训练的每一步都以集合通信结束：所有 $$W$$ 个进程各算一份梯度，然后 [all-reduce](# "tip: 集合通信操作：每个进程各出一份数据（如梯度），求和后每个进程都拿到同样的结果。") 求平均，**每个进程都要等到其他 $$W-1$$ 个进程的数据到齐才能继续**。这是算法上的同步点，与框架无关。一个进程挂了，其余 $$W-1$$ 个进程会卡在下一次集合通信上，直到超时——在那之前它们占着 GPU 什么都不做。

`torchrun` 把这个事实做成了显式的策略。`run.py` 文档的 "Failure Modes" 一节写明：$$n$$ 个 worker 中任意 $$k \le n$$ 个失败，**所有** worker 被停止并重启，最多 `--max-restarts` 次。实现上，`torch/distributed/elastic/agent/server/api.py` 的 `SimpleElasticAgent._invoke_run()` 每隔 `monitor_interval` 调用 `_monitor_workers()`，一旦返回 `WorkerState.FAILED` 或 `UNHEALTHY`，就调用 `_restart_workers()`——停掉本地整组、重新 rendezvous、重新分配 `RANK` 与 `WORLD_SIZE`、重新启动。因为所有节点的 agent 共享同一个 rendezvous，一个节点重启 worker 组会让其他节点在下一轮 rendezvous 中察觉并跟着重启。至于 agent 自身或整个节点消失，文档明确写：由任务管理器决定是让整个任务失败（"gang semantics"）还是补一个节点——**这一步是平台的责任**。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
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

左边是 `torchrun` 在 `--max-restarts` 之内能自己闭环的部分：worker 挂了，本机停组、全员重新 rendezvous、重新编号、从 checkpoint 继续，平台看到的只是 Pod 还在 Running。右边是 `torchrun` 管不到的部分：agent 或节点没了，对应的 Pod 消失，要么整组重建（gang），要么补一个 Pod 让它回到左边的 rendezvous 路径——两种选择都要由平台做出。

**对平台的推论**：

- **全员到齐才算开始**。每节点一个 Pod，只要有一个 Pod 没起来，起来的那些在 rendezvous 里等着，占着 GPU 不干活。等待的时间越长浪费越大，如果最后一个 Pod 永远等不到资源，就是死锁的开端（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。
- **失败的单位是任务，不是 Pod**。训练任务需要的是"任何一个 Pod 失败 → 整组 Pod 一起重建"。Kubernetes 的 Job 只补失败的那一个 Pod；`backoffLimit` 累计全 Job 的失败次数，用完就把整个 Job 标成失败。`podFailurePolicy` 的 `FailJob` 能在第一次失败时就停掉整组，但不会重建。整组重建要用 [JobSet](# "tip: K8s 社区的工作负载对象：把几组 Job 当作一个整体创建、失败和重启；Kubeflow Trainer 的 TrainJob 底层就生成 JobSet。") 的 `failurePolicy.maxRestarts`。
- **重启后要能从 checkpoint 继续**。`--max-restarts` 之内的重启由 `torchrun` 处理，但重启后的进程是全新的，它们的状态来自上一次 checkpoint。checkpoint 多久写一次，决定一次故障丢多少进度，也决定平台抢占它的代价。

> [!NOTE] Java 经验参照：一个实例挂了就重启那一个
>
> 后端服务的失败单位就是进程：一个实例挂了，K8s 重启它，负载均衡在这期间把它摘掉，其余实例照常服务；Job 也一样，哪个 Pod 失败就补哪个。分布式训练把这条经验整条推翻——**失败单位是整组**，因为每一步都以集合通信结束，一个 rank 没了，其余 $$W-1$$ 个会卡在下一次 all-reduce 上直到超时，占着 GPU 什么都不做。这不是实现选择，是算法上的同步点。所以平台要的不是"重启挂掉的那个 Pod"，而是"任一 Pod 失败 → 整组停掉重建 → 全员重新 rendezvous → 一起从上次 checkpoint 继续"，而原生 Job 没有这个语义。

### 4. 四条资源需求

把上面的形态翻译成对硬件的要求：

**整数个 GPU，且每个进程一张**。训练进程的显存占用（参数、梯度、优化器状态、激活）是按整卡规划的，没有"半张卡"的用法；也没有两个训练进程共享一张卡的用法——NCCL 的通信假定每个 rank 独占它的设备。对 4 节点 32 卡任务，需求是"4 个 Pod，每个 Pod 恰好 8 张卡，且这 8 张卡在同一节点上"。

这里的"进程"指 `torchrun` 起的 worker 进程，不是 Pod。本文的训练任务按每节点一个 Pod 部署，4 节点 32 卡的对应关系是：

| 层级 | 数量 | 说明 |
| --- | ---: | --- |
| 节点 | 4 | 每台 8 张卡，NVLink 全连接 |
| Pod | 4 | 每节点一个，`nvidia.com/gpu: 8` |
| `torchrun` agent | 4 | 每个 Pod 里一个，`--nproc-per-node=8` |
| worker 进程 | 32 | 每个 agent 起 8 个，即 $$W = 4 \times 8$$ |
| GPU | 32 | 每个 worker 一张，按 `LOCAL_RANK` 选卡 |

Table: 4 节点 32 卡训练任务里节点、Pod、进程与卡的数量

`RANK` 是按进程编的（0..31），调度器看到的是 Pod（4 个）。下文说"4 个 Pod"时指调度对象，说"32 个进程 / rank"时指进程组成员。

**节点间高带宽、低延迟网络**。数据并行的 all-reduce 每步要在节点间交换与梯度同量级的数据，一个 70B 模型的 [bf16](# "tip: bfloat16：16 位浮点格式，每个参数 2 字节，训练和推理常用的权重精度。") 梯度是 140 GB 量级，按 ring all-reduce 每个节点收发约 $$2 \times$$ 这个量的 $$(N-1)/N$$。走 TCP [overlay](# "tip: 在节点之间的物理网络上再封装一层虚拟网络，让每个 Pod 有自己的 IP，是大多数 CNI 插件的默认做法。") 的几十 Gbps 与走 RDMA 的几百 Gbps，差的是这一步要几秒还是几十秒——直接反映在 [MFU](# "tip: Model FLOPs Utilization，模型算力利用率：模型实际用到的浮点运算量占 GPU 峰值算力的比例。") 上。此外节点间的**拓扑**有区别：同一机柜或同一 spine 下的节点之间带宽高、跨 spine 要争抢上行链路。这两条构成[《RDMA 进容器》](/rdma-networking-in-containers.html)和[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)（拓扑感知调度）的需求来源。

**周期性的大块顺序写（checkpoint）**。一个训练任务每隔十几到几十分钟把完整状态写一遍，量级从几十 GB（小模型）到 1 TB 级（70B 加 Adam 状态）。写的时候训练暂停或降速，所以要求的是**突发写带宽**：1 TB 在 1 分钟内写完是约 17 GB/s 的聚合写入。平均带宽很低——大部分时间不写——这与按平均带宽选型的存储直觉相反。

**持续的小块随机读（数据集）**。每步读一个 batch，持续、随机、并发（每个 rank 各自读）。读什么、要多大带宽，看数据的种类：语言模型的语料是少数几个大文件，在里面随机读小块，64 卡训练 8B 模型只要约 2 MB/s（算式见[《训练数据管线》](/training-data-pipeline-sample-to-token.html#七吞吐与读放大)）；图像、视频是大量样本文件，还要元数据性能，带宽也高得多。两种都看重 [IOPS](# "tip: Input/Output Operations Per Second，每秒读写次数，衡量小块随机读写的能力。")，与 checkpoint 要的突发吞吐是两种存储画像，[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)会讨论它们能不能用同一套存储。

### 5. 一个 Pod 装几个进程

"每个进程一张卡"由引擎决定；进程怎么装进 Pod 由平台决定。有两种装法：

- **每节点一个 Pod**：Pod 申请整机的卡，Pod 里一个 `torchrun` agent 按 `--nproc-per-node` 起同样数目的 worker 进程；
- **每进程一个 Pod**：每个 Pod 申请 1 张卡、跑 1 个进程（`--nproc-per-node=1`），同一台机器上会落多个 Pod。

![一台 8 卡节点上的两种 Pod 划分](/img/in-post/engine-requirements-and-resource-layer-architecture-pod-per-node-vs-per-process.svg)

**说明**：

- 两种装法都满足"每个进程独占一张卡"，`WORLD_SIZE` 都是 32，差别在节点内的 8 个进程是否在同一个容器里；
- NCCL 2.32.3 用 hostHash 判断两个进程是否同机：`src/misc/utils.cc` 的 `getHostHash()` 由 hostname 加 `/proc/sys/kernel/random/boot_id` 算出，`src/transport/p2p.cc` 的 `p2pCanConnect()` 与 `src/transport/shm.cc` 的 `shmCanConnect()` 都先比较它，不同就不用这两种传输；
- 同一节点上的 8 个 Pod 各有自己的 hostname，NCCL 把它们当成 8 台机器，节点内的 all-reduce 也走网卡。可以给同节点的 Pod 设相同的 `NCCL_HOSTID`，但还要让容器共享 `/dev/shm`、看得见彼此的卡，任何一项没配好，NCCL 都退回 NET 而不报错。

| 维度 | 每节点一个 Pod | 每进程一个 Pod |
| --- | --- | --- |
| 节点内通信 | 同一容器，P2P（NVLink）与 SHM 直接可用 | hostHash 不同，默认走 NET；要额外配置才能用 NVLink |
| 拓扑 | 整机的卡天然在一起 | 32 个 Pod 可能散到很多节点，要靠亲和性规则凑 |
| 调度对象数（千卡任务） | 约 125 个 Pod | 1000 个 Pod，调度、DNS、gang 的规模大一个数量级 |
| 一个进程挂掉 | `torchrun` 在 Pod 内整组重启，Pod 不动 | 进程退出即 Pod 失败，由平台重建 |
| 碎卡 | 要整机空闲才放得下 | 能用上零散的空卡，代价是跨节点通信更多 |

Table: 每节点一个 Pod 与每进程一个 Pod 的对比

业界训练与多机推理的默认做法是每节点一个 Pod：

- Kubeflow Trainer v2.4.0 的 `TrainJob` 用 `numNodes` 与 `numProcPerNode` 两个字段描述规模（`pkg/apis/trainer/v1alpha1/trainjob_types.go`），Torch runtime 下 `numProcPerNode` 默认 `auto`，按 Pod 里的卡数起进程（`pkg/runtime/framework/plugins/torch/torch.go` 的 `EnforceMLPolicy`）；MPI runtime 给每个 Pod 写一行 `slots=numProcPerNode` 的 hostfile（`plugins/mpi/mpi.go`）；
- [LeaderWorkerSet](# "tip: K8s 社区的工作负载对象：一个 leader Pod 加 N 个 worker Pod 作为一个副本单元，整组创建、整组重启、整组滚动升级。") v1.1.0 跑多机 vLLM 的示例（`docs/examples/leaderworkerset/basic/vllm.yaml`）每个 Pod 申请 8 张卡，vLLM 在 Pod 内每张卡起一个 `WorkerProc`。

每进程一个 Pod 主要用于单卡任务，或进程之间不需要节点内高速通信的场景。多卡任务装不满一台机器时（比如 2 卡任务）仍是一个 Pod 申请 2 张卡。本系列后文的训练任务都按每节点一个 Pod 计。

### 6. 训练任务的生命周期

训练任务是**有限时长的批处理**：提交、排队、被调度、运行数小时到数周、结束或失败、释放全部资源。它的运行时间由数据量和算力决定，与外部请求无关；它在排队时不占资源，在运行时独占资源，中间没有"部分运行"的状态（弹性训练是例外，但改变 $$W$$ 要重新 rendezvous，是重启而非平滑扩缩）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：训练任务的生命周期
flowchart TB
    SUB["提交"] --> Q["<b>排队</b><br/>等配额 / 等资源凑齐"]
    Q --> SCH["全员调度"]
    SCH --> RDZV["rendezvous"]
    RDZV --> RUN["<b>运行</b><br/>每 T 分钟写一次 checkpoint"]
    RUN -- "任一 Pod 失败：整组重建，从 checkpoint 恢复" --> SCH
    RUN --> FIN["完成 / 失败"]
    FIN --> REL["释放全部 GPU"]
```

**这个生命周期对平台的含义**：

1. **排队是正常状态**，需要队列、配额和公平性。
2. **运行中被打断的代价可量化**——上次 checkpoint 之后的所有算力白费——所以抢占策略要知道这个代价。
3. **结束后资源整体归还**，适合按任务而非按时间切片记账。

## 三、推理服务的形态与需求

推理引擎对资源层的要求也可以压缩成一句话：给它一张（或几张）显存够放权重加 [KV cache](# "tip: 推理时每个已处理 token 的 key / value 向量，缓存在显存里供后续 token 复用；并发越高、上下文越长，占得越多。") 的卡，让它尽快把权重读进来；副本会随时增减，缩容时等它把手上的请求答完。同样拆开：

- 显存够放：→ 显存是硬约束，不能超卖；小模型只需要一张卡的一部分
- 尽快读完权重：→ 扩容的时间大头在这里，存储要扛得住几个新副本同时读
- 随时增减：→ 卡要能很快拿到，也要能很快还回来
- 等它答完：→ 缩容不是立刻的，卡什么时候收回由在途请求决定

按什么信号增减副本、一个请求发给哪个副本，是交付层的事：这两个决定要看引擎内部的队列和 KV cache，分别由《Serving 平台》和《模型网关与多租户》讲。

### 1. 一个副本的三种形态

推理服务的基本单位是**副本**（replica）：一个能独立服务完整请求的引擎实例。副本的物理形态取决于模型放不放得进一张卡。推理也是每个进程一张卡：vLLM v0.35.0 在 TP=N 时由 `vllm/v1/executor/multiproc_executor.py` 的 `MultiprocExecutor` 为每张卡起一个 `WorkerProc` 进程，所以下表按 Pod 与卡的数目划分：

| 形态 | 模型规模（bf16 权重） | K8s 对象 | 备注 |
| --- | --- | --- | --- |
| 一个 Pod，一张卡 | ≲ 60 GB（7B–30B） | Pod × 1 | 最简单；一张 80 GB 卡放权重 + KV cache |
| 一个 Pod，一节点多卡 | 60 GB–600 GB（70B–405B） | Pod × 1，多 GPU | TP 在节点内走 NVLink；`--tensor-parallel-size=N`，Pod 里 N 个 `WorkerProc` 进程 |
| 多个 Pod，一个副本 | 单节点放不下 | Pod × M（一组） | TP / [PP](# "tip: Pipeline Parallelism，流水线并行：把模型按层切成几段放到不同卡或节点上，数据依次流过各段。") 跨节点；M 个 Pod 是一个整体，缺一不可 |

Table: 一个副本的三种形态

第三种形态与训练任务的形状一样：一组 Pod 强耦合、同时起、同时停、有 leader 有 worker。但它是**长驻服务**而不是批处理，需要滚动升级、按组重启、按组扩缩。Deployment 的副本是单 Pod，StatefulSet 的序号是单 Pod——原生对象里没有"多 Pod 一个副本"的概念，这是 LeaderWorkerSet 存在的原因（《Serving 平台》）。

本文核心问题里的 TP=2 服务属于第二种：每个副本是一个 Pod，请求 2 张卡，最好在 NVLink 相连的一对上。

### 2. prefill 与 decode：一个服务可能有两种 Pod

一个 LLM 请求在引擎里分两个阶段：**prefill** 把整段 prompt 一次算完，得到第一个 token；**decode** 之后每步只生成一个 token。

![prefill 与 decode：一个请求的两个阶段，混跑与拆开](/img/in-post/engine-requirements-and-resource-layer-architecture-prefill-decode.svg)

**说明**：

- **两个阶段的瓶颈不同**：prefill 让几千个 token 并行通过模型，把算力填满；decode 每步都要把全部权重从显存读一遍，算力大部分空着，等的是显存带宽。所以两者最合适的卡也不同。
- **混在一张卡上会互相干扰**：长 prompt 的 prefill 和别人的 decode 挤进同一步，那一步变长，用户看到的是输出突然卡一下。
- **PD 分离**就是把两个阶段放到两组 Pod 里跑，中间传 KV cache，两组各自增减副本。

资源层只需要知道结果：**一个服务可能有两种 Pod**，要的卡不一样多，也可能不一样型号，两组之间还要一条传 KV cache 的高带宽网络。两组 Pod 怎样部署、请求怎样在中间转手，见《Serving 平台》和《模型网关与多租户》。

### 3. 显存是硬约束

一个副本的显存由两部分组成：**权重**（模型大小 × 每参数字节，固定）与 **KV cache**（每个在处理的 token 的 key/value，随并发与上下文长度增长）。引擎启动时按 `--gpu-memory-utilization` 限定自己能用的显存，权重占掉一块，**剩下的全部划给 KV cache**。这个参数（vLLM v0.35.0 `vllm/config/cache.py` 的 `CacheConfig.gpu_memory_utilization`）不设时，CUDA 上按 1.0 算，即用满整卡；只有不能使用可扩展 KV cache 时才按 0.92 算（两种做法见[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）。KV cache 的大小决定同时能服务多少请求；KV cache 满了，新请求只能排队，用户等第一个字的时间变长。

同一张 80 GB 卡上，权重占多少直接决定 KV cache 剩多少（图中显式设 `--gpu-memory-utilization=0.92`，给 CUDA context 等留出余量）：

![80 GB 卡上权重与 KV cache 的分配](/img/in-post/engine-requirements-and-resource-layer-architecture-kv-cache-80gb.svg)

KV cache 决定同时能服务多少 token；两张图的 KV 段差 4 倍多，意味着同样并发下 30B 的副本数要多几倍。这带来三条平台约束：

- **不能超卖**。显存不像 CPU 可以时间片轮转，也不像内存可以 swap。两个引擎进程被放到同一张卡上、都用默认值预留，第二个直接 OOM。平台要么给整卡，要么用有显存隔离的切分方式（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）。
- **模型越大，权重占比越高，能服务的并发越低**。一张 80 GB 的卡跑 7B bf16 模型，权重 14 GB、KV cache 可用约 60 GB；跑 30B 模型，权重 60 GB、KV cache 只剩十几 GB。同样的卡，后者的副本数要多好几倍才能撑住同样的并发。容量规划不能只数卡。
- **小模型浪费大**。7B 模型 14 GB 权重，如果流量不高，KV cache 用不到 60 GB，这张卡的大部分显存与算力空着。这是切分（[MIG](# "tip: Multi-Instance GPU：A100 / H100 等卡在硬件上把一张 GPU 切成几个实例，每个实例有自己的 SM 与显存。") / [HAMi](# "tip: 一个开源的 GPU 虚拟化中间件，在软件层限制每个容器能用的显存和算力比例。") / 时间片）的需求来源——但切分与"不能超卖"直接冲突，[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)的全部内容是在这两者之间找位置。

### 4. 扩容一个副本要多久

一个 Web 服务的副本扩容以秒计：调度、拉一个几百 MB 的镜像、进程起来、就绪探针通过。推理副本的扩容多了一个主项：**把几十到几百 GB 的权重从存储读进显存**（70B 是 140 GB）。调度、拉镜像、拉权重、加载到显存、预热五段各要多久、哪几段平台能缩短，在《Serving 平台》逐段拆开。

一个 70B 模型的副本从"决定扩容"到"能接流量"以分钟计，常见的数字是 5–10 分钟。这对资源层有三个后果：

- **存储要按并发读来选**。一次扩 5 个副本，就是 5 个 Pod 同时读同一份权重；带宽不够时，每个副本的加载时间都跟着变长（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）。
- **扩容必须提前触发，卡要提前空出来**。等队列已经排起来再扩，新副本就绪时高峰已经过了。提前多久、看什么信号，由《Serving 平台》决定；资源层要保证那时有卡可给。
- **缩容到零很贵**。省下的是空闲时的 GPU 费用，付出的是下一个请求要等几分钟。

就绪探针要等到权重加载与预热完成才能返回成功，否则请求会被发给一个还在加载的副本。

### 5. 推理服务的生命周期

与训练相反，推理服务是**长驻**的：它的运行时间由业务决定，负载随时间波动，副本数随负载变化，版本要在不停服的情况下更新。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：推理服务的生命周期
flowchart TB
    DEP["部署"] --> READY["<b>副本就绪</b><br/>加载权重"]
    READY --> SERVE["接流量"]
    SERVE --> SCALE["<b>随负载扩缩</b><br/>• 低谷时缩到最少副本或零<br/>• 高峰前提前扩容"]
    SCALE --> UPG["<b>滚动升级</b><br/>新旧版本并存"]
    UPG -. "…" .-> OFF["下线"]
```

**这个生命周期对平台的含义**：

1. **没有"结束"**，成本是持续的，空闲副本的费用与忙时一样。
2. **扩缩是常态**，每一次扩容都是一次几分钟的冷启动。
3. **升级和缩容都要先排空**——一个副本在处理流式请求时被终止，用户看到的是回复中断，所以要先停止给它派新请求，等在途请求完成再停。一个流式请求可以长达几分钟，这几分钟里卡还收不回来：缩容决定之后，要等排空结束，资源层才能把卡给别的任务。

> [!NOTE] Java 经验参照：优雅停机给三十秒就够
>
> `terminationGracePeriodSeconds` 默认 30 秒，对一个 HTTP 服务是宽裕的：停止接新请求、等在途的几百毫秒请求跑完、退出。推理副本的两头都比这个数大一个量级。**停的那头**：一个流式请求可以生成几分钟，要么等它写完最后一个 token，要么让用户看到回复断在半句话上。**起的那头**：新副本从调度到能接流量是 5–10 分钟（本章第 4 节），其中大头是把一百多 GB 权重读进显存。所以"先起新的、再停老的"这条滚动升级常识在这里仍然成立，只是它的时间尺度从秒变成了分钟——这决定了扩缩容必须提前触发，也决定了缩容到零的代价是下一个请求等几分钟。

## 四、两组矛盾的需求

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
| 排队 | 正常状态，可以等几小时 | 不能等：排队的时间直接加在用户等第一个字的时间上 |
| 成本视角 | 按任务：卡数 × 时长 | 按服务：副本数 × 时长，折算到每百万 token |

Table: 训练任务与推理服务的对照表

### 2. 三对矛盾

**独占 vs 共享**。训练要整卡整节点独占，NCCL 假定它是设备唯一的用户；推理的小模型要几个服务共享一张卡才划算。同一个集群里两者共存，切分策略只能按节点池划：这几台切、那几台不切，改一台机器的 MIG 配置要清空它上面的所有进程。

**拓扑 vs 弹性**。训练要 32 张卡尽量聚在拓扑上相近的位置，宁可多等一会儿也不要跨 spine；推理要副本随时能扩出来，哪里有空卡就用哪里，分散反而好。一个偏好"凑齐再给"的调度器与一个偏好"有就给"的调度器，在同一个资源池上要做的决定相反。

**批处理 vs 长驻**。训练的资源用完归还，适合排队、配额、公平分享；推理常驻，占着的资源不会自己释放，只能靠缩容。训练排队时被抢占是可接受的（丢一次 checkpoint 的进度），推理副本被抢占是用户可见的故障。混部时谁能抢谁、抢的代价怎么算，是配额与优先级设计的核心。

### 3. 共同点

矛盾之下有三个共同点，它们是平台设计能统一的部分：

- **两者都要"多 Pod 一个单位"**。训练任务每节点一个的那组 Pod、跨节点推理副本的 $$M$$ 个 Pod，都需要同时调度、同时销毁、稳定的组内寻址。这是 gang 语义与 LeaderWorkerSet / JobSet 这类"Pod 组"抽象共用的基础。
- **两者都要 GPU 有属性**。训练要同型号同拓扑，推理要按显存大小选卡。device plugin 的"计数"模型对两者都不够，[DRA](# "tip: Dynamic Resource Allocation，动态资源分配：驱动把每个设备的属性发布成 ResourceSlice 对象，Pod 用 ResourceClaim 里的表达式按属性选设备。") 的属性选择对两者都有用。
- **两者的成本都要落到 GPU 时间上**。训练按任务算、推理按 token 算，最后都要分摊到"哪张卡在哪段时间归谁"。可观测与成本的底层是同一份数据。

这也是为什么本篇把两者放在同一个平台里讨论：资源层的大部分机制对两者通用，差别集中在调度策略与交付层。

## 五、需求的寿命：平台要保证它活多久

### 1. 引擎要的每样东西各要活多久

第二、三章的两张清单列的是"要什么"。把它们再过一遍"要多久"，会多出一列信息——平台的接口设计几乎全部由这一列决定。

| 引擎要的东西 | 谁要 | 最窄的形式 | 平台要保证它活多久 | 不满足时看到的现象 |
|---|---|---|---|---|
| $$W$$ 张卡同时可用 | 训练 | $$W/8$$ 个 Pod，每个恰好 8 张同节点的卡 | 从 rendezvous 到作业结束，中途少一张就全停 | 已起的 Pod 在 rendezvous 里占着卡空等 |
| 稳定的地址与稳定的序号 | 训练 | `MASTER_ADDR` 与 `RANK` 的映射不变 | 一次 rendezvous 的一生；改 $$W$$ 要重新 rendezvous | `MASTER_ADDR` 解析不到，进程组起不来 |
| 能直接打开 RDMA 设备、注册显存 | 训练 | 容器里的第二张网卡 | Pod 的一生 | NCCL 退回 TCP，一步 all-reduce 从几秒变几十秒 |
| 突发写带宽 | 训练 | 1 TB / 1 分钟 ≈ 17 GB/s 聚合写 | 一次 checkpoint 的几十秒到几分钟 | checkpoint 写不完，训练停在那里等 |
| 持续小块随机读 | 训练 | 每步一个 batch，每个 rank 各自读 | 作业的一生 | GPU 等数据，MFU 掉下来 |
| 装得下权重加 KV 的显存，且邻居抢不走 | 推理 | 整卡，或卡的固定一部分 | 副本的一生 | OOM，或吞吐被邻居拖得不可预测 |
| 权重的读带宽 | 推理 | 一次冷启动读一百多 GB | 每次扩容各一次 | "扩容"这个动作的大部分时间花在 I/O 上 |

Table: 引擎要的每样东西，以及平台要保证它活多久

### 2. 训练与推理的寿命对比

![训练与推理的差别在"要多久"：32 卡作业整段占用，推理副本随白天夜间增减](/img/in-post/engine-requirements-and-resource-layer-architecture-how-long.svg)

**说明**：

- 上一行是第八章那个 4 节点 32 卡的训练作业：32 张卡从 rendezvous 起一直同时占着，每 30 分钟写一次 checkpoint；中途一张卡出问题，32 张一起停，退回上一个 checkpoint。
- 下一行是第八章那个 TP=2 的推理服务：夜间 1 个副本 2 张卡，白天逐个扩到 6 个副本 12 张卡；每个新副本先有一段 5–10 分钟的加载（读 60 GB 权重），缩容前要等在途请求跑完。横轴是示意，不按比例。

### 3. 从「活多久」得出的三条结论

**1、两类负载的差别不在"要多少"，而在"要多久"。**训练要的是一段连续且不可中断的区间——$$W$$ 张卡从 rendezvous 到作业结束；推理要的是一条可以随时增减、但每一段都不许被打断的流水。前者让平台必须有队列和 gang，后者让平台必须有优雅停机和扩缩容。

**2、第四行和第七行是同一件事的两面。**都是"几百 GB 在几分钟内搬完"，但一个是写、一个是读，一个要聚合带宽、一个要并发分发。[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)把它们当两类需求分别选型，原因就在这里。

**3、「活多久」这一列解释了原生对象为什么不够用。**Deployment 和 Job 都是按"Pod 的一生"设计的，而这张表里只有 RDMA 设备和显存两行的寿命等于一个 Pod 或一个副本；其余五行是整个作业、一次 rendezvous、一次 checkpoint、一次扩容。单位不对，就要在原生对象外面再包一层，或者在选型时单独算一笔。

推理侧还有两样活得更短的东西：一个在途请求，一个采样间隔内的负载信号。它们决定交付层怎样排空和扩缩容，见《Serving 平台》。

## 六、原生 Kubernetes 的假设与空缺

### 1. 四个假设与三种空缺

Kubernetes 的核心对象——Pod、Deployment、Service、Job——建立在四个假设上：工作负载是**单 Pod 独立**的、资源是**可细分可压缩**的 CPU 与内存、网络是**一张 overlay 网卡**、服务的负载信号是**CPU 利用率**。AI 负载逐条违背这四个假设：

| 假设 | AI 负载的现实 | 缺什么 | 哪种空缺 | 谁来补 |
| --- | --- | --- | --- | --- |
| Pod 之间独立，逐个调度 | 训练是 W 个 Pod 强耦合，缺一不可 | "一组 Pod"<br/>队列与配额<br/>整组的拓扑 | 缺概念 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 资源是 CPU / 内存，可细分 | GPU 是整数个、有型号、有拓扑、不能超卖 | 设备上报<br/>设备的属性<br/>一张卡的一部分 | 上报：缺插件<br/>属性与切分：缺概念 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)<br/>[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) |
| 一张 overlay 网卡 | NCCL 需要直接打开 RDMA 设备 | RDMA 设备进容器<br/>第二张网卡 | 设备：缺插件<br/>第二张网卡：缺概念 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| Service 轮询 + [HPA](# "tip: HorizontalPodAutoscaler，K8s 原生的水平扩缩容对象：按指标（默认 CPU 利用率）调整 Deployment 的副本数。") 看 CPU | 副本状态在引擎内部；请求长短差百倍 | 按引擎指标扩缩容<br/>按副本状态路由<br/>按 token 记账 | 缺信号 | 交付层，由后两个系列讲 |

Table: K8s 的四个假设、AI 负载缺的东西与补在哪里

**三种空缺，补起来的难度不同**：

- **缺插件**：装上就好，对象模型不变。GPU 不被识别（`Insufficient nvidia.com/gpu`）、RDMA 设备不在容器里，都是装一个 device plugin 或 [Operator](# "tip: K8s 的一种扩展方式：一个控制器加若干自定义资源，把一套软件的安装、升级和配置自动化，如 GPU Operator。") 的事。
- **缺概念**：要改用新的对象来表达工作负载。"一组 Pod""设备的属性""配额与队列"在原生对象里没有对应的字段，要引入新 CRD 加控制器，或者扩展调度器。
- **缺信号**：要在引擎与平台之间新建一条信息通道，例如把引擎的指标采出来、送到扩缩容控制器和网关手里。

资源层补的是前两种，第三种归交付层。存储是例外：接口够用，缺的是容量规划（本章第 4 节）。第 2–5 节逐条看前三个假设在原生对象上具体怎样失效。

### 2. kube-scheduler：一个 Pod 一个 Pod 地调度

kube-scheduler 的工作单位是**单个 Pod**。它从队列里取一个 Pod，跑一遍 Filter（哪些节点放得下）与 Score（放哪个最好），选一个节点绑定，然后取下一个。默认配置下，它不知道这个 Pod 与另外 3 个 Pod 是一组，也不会因为第 4 个 Pod 放不下就撤回前 3 个的绑定。

Filter 阶段对 GPU 的判断由 `NodeResourcesFit` 插件（`pkg/scheduler/framework/plugins/noderesources/fit.go`，Kubernetes v1.38.0）发起，比较逻辑在 `plugins/helper/resource_fit.go` 的 `Fits()` 与 `FitsRequest()`：把 Pod 请求的每种资源与节点 `allocatable` 减去已分配量比较，任一不足就返回一个 `InsufficientResource`，`Reason` 字段对扩展资源就是 `Insufficient <资源名>`。开头那行 `Insufficient nvidia.com/gpu` 就是这里生成的。对调度器来说，`nvidia.com/gpu` 只是一个字符串键加一个整数——与 `example.com/foo` 没有任何区别。

这个模型对训练任务的后果是：4 个 Pod 逐个调度，前 3 个成功、第 4 个 Pending，前 3 个占着 24 张卡等待；另一个任务的 Pod 恰好拿走了剩下的整机，两个任务都凑不齐、都不释放——死锁。两个这样的任务共用一个 6 台 8 卡机的池子时，状态如下（换了一个小池子做例子，第八章的设定是 64 卡）：

![逐 Pod 调度导致的死锁：48 卡池里的两个 32 卡任务](/img/in-post/engine-requirements-and-resource-layer-architecture-per-pod-deadlock.svg)

A 的 24 张卡在 rendezvous 里等 A-3，B 的 24 张卡在等 B-3；两边都不释放、都凑不齐 → 死锁。gang 调度的做法：凑不齐 4 个节点，就一个 Pod 也不绑定。

默认配置下，原生的缓解手段只有 `PriorityClass` 与抢占，但抢占也是按单 Pod 决定的。**gang scheduling 必须由一个知道"组"的调度器或准入控制器实现**。Kubernetes v1.38 的 kube-scheduler 自己也能做：原生的 `PodGroup` 对象写明一组至少几个 Pod，凑不齐就一个都不绑定。它由 `GenericWorkload` 特性门控制，Beta、默认关闭，也没有队列与配额，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html#2-k8s-的空缺)。死锁怎样一步步形成、为什么应用层重试解决不了，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html#二为什么逐-pod-调度会死锁)。

默认配置下，kube-scheduler 也不会按拓扑放一整组 Pod。它有 `nodeAffinity` 与 `podAffinity`，可以表达"这些 Pod 要在有某个 label 的节点上"，但不能表达"这 4 个 Pod 要在**同一个**机柜里，哪个机柜都行"——`podAffinity` 的 `topologyKey` 只能把 Pod 往已有 Pod 所在的域聚，第一个 Pod 落哪里是随机的，而且它是逐 Pod 判断，不会为了整组的拓扑退回重选。v1.38 的原生 `PodGroup` 可以写一条拓扑约束，要求整组落在某个节点标签的同一个值里，由 `TopologyAwareWorkloadScheduling` 特性门控制，同样是 Beta、默认关闭。

### 3. device plugin：计数模型

节点上 `allocatable` 里的 `nvidia.com/gpu` 是 device plugin 上报的。机制的核心是两个 gRPC 调用（Kubernetes v1.38.0 `staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto`）：`ListAndWatch` 把设备列表流式推给 [kubelet](# "tip: 每台节点上一个的 K8s 代理进程：发现调度到本节点的 Pod，让容器运行时把容器建起来，并把节点有多少资源上报给 API server。")，kubelet 据此更新节点 `status.capacity` / `status.allocatable`；`Allocate` 在 Pod 启动时被调用，返回要注入容器的设备文件与环境变量。kubelet 侧的 `pkg/kubelet/cm/devicemanager/manager.go` 的 `ManagerImpl` 维护每个资源名的设备集合与已分配映射。

这个模型的表达能力是**每种资源名一个整数**。它能说"这个节点有 8 个 `nvidia.com/gpu`"，不能说它们是什么型号、有多少显存、哪几张之间有 NVLink：

![device plugin 的计数模型：两台差别很大的节点变成同一个整数](/img/in-post/engine-requirements-and-resource-layer-architecture-device-count.svg)

**说明**：

- **节点侧丢了属性。**节点 A 的 8 张 H100 两两相连，节点 B 的 8 张 A100 是 PCIe 版，靠 NVLink Bridge 只连成 4 对；上报之后都是 `nvidia.com/gpu: 8`。插件还能附上每张卡的 NUMA 编号，但只给本机的 kubelet 用，调度器看不到。
- **Pod 侧也写不出要求。**TP=2 的推理副本写 `nvidia.com/gpu: 2`，落到节点 B 上时，调度器不知道拿到的两张卡是不是同一对。节点内挑哪两张由插件建议、kubelet 决定，见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)。
- **型号只能写成节点标签。**给节点打上型号标签，Pod 用 `nodeSelector` 选节点；这等于把属性从设备挪到节点上，前提是节点内的卡都一样。

它也不能共享：一个设备 ID 只能分配给一个容器。要让两个 Pod 用同一张卡，device plugin 只能"撒谎"——把一张卡上报成 N 个虚拟设备（时间片模式），代价是没有任何隔离。

对这个模型的替代是 DRA（`resource.k8s.io/v1`）：驱动用 `ResourceSlice` 发布每个设备的属性，Pod 用 `ResourceClaim` 里的 [CEL](# "tip: Common Expression Language：一种表达式语言，K8s 用它在对象里写判断条件，如按显存大小筛选设备。") 表达式按属性选。device plugin 怎样上报和分配见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)，DRA 怎样工作、现在能不能用见[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)。本文只需要记住：**默认情况下 GPU 在 Kubernetes 里是一个不透明的整数**。

### 4. 一张网卡

[CNI](# "tip: Container Network Interface，容器网络接口：容器运行时（如 containerd）建 Pod 网络时调用的插件规范，Calico、Cilium、Flannel 都是 CNI 插件。") 给每个 Pod 一张 veth 网卡，接到 overlay 或 underlay 网络。NCCL 要的不是这张网卡：它要打开 `/dev/infiniband/*` 下的 RDMA 设备、注册 GPU 显存做 [GPUDirect RDMA](# "tip: 网卡直接读写 GPU 显存，跨节点通信不经过主机内存。")、绕过内核网络栈。这两件事默认的 Pod 都做不到——设备文件不在容器里，RDMA 设备的网络命名空间归属也要配置。给 Pod 第二张网卡（[Multus](# "tip: 一个 CNI 插件：依次调用多个别的 CNI 插件，给 Pod 挂上不止一张网卡。")）、把 RDMA 设备作为扩展资源分配给 Pod（RDMA device plugin）、在宿主机上装对的驱动（[Network Operator](# "tip: NVIDIA 的 Operator：在每台节点上装 RDMA 驱动栈和相关插件。")），缺了设备文件，NCCL 就回退到 TCP，带宽掉一个数量级而**不报错**。[《RDMA 进容器》](/rdma-networking-in-containers.html)处理这条链。

存储侧原生的 [PVC](# "tip: PersistentVolumeClaim：Pod 申请存储卷的对象。") 与 [CSI](# "tip: Container Storage Interface，容器存储接口：存储厂商实现的插件规范，kubelet 通过它把卷挂进 Pod。") 抽象足够：checkpoint 写到 PVC、数据集从 PVC 读。缺的不是接口而是**容量规划**：Kubernetes 不知道这个卷要在 1 分钟内吃下 1 TB 的突发写，也不知道推理服务扩容时会有几个新 Pod 同时读同一份几十到上百 GB 的权重。这是存储选型的问题，[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)给算术。

### 5. Deployment 与 StatefulSet：副本只能是一个 Pod

**Deployment** 假设副本是一个 Pod，Pod 之间可互换、无序、独立就绪。跨节点的推理副本是 $$M$$ 个 Pod、有 leader / worker 角色、组内要稳定寻址、要一起重启和滚动。**StatefulSet** 给了序号与稳定 DNS，但序号是 Pod 级的：`replicas: 4` 是 4 个 Pod，不是 2 组 × 2。

所以"一组 Pod"这个概念在两处都缺：调度时没有"一起放行"，工作负载对象里也没有"一起算一个副本"。前一处由[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)补，后一处由第三章提到的 LeaderWorkerSet 补，见《Serving 平台》。

## 七、资源层的整体架构

### 1. 全局图：组件装在哪、属于哪一层

填前两种空缺的组件合起来就是**资源层**。它的输入是裸节点与引擎的资源请求，输出是一组配好 GPU、网络、存储、能互相找到的 Pod。图里灰色的部分属于**交付层**：它拿到这些 Pod，做成一个有地址、有 [SLA](# "tip: Service Level Agreement，服务等级协议：对外承诺的可用性与延迟指标；内部用的目标值叫 SLO。")、有配额、有账单的服务。

![资源层全局图：组件装在哪，与交付层怎样分界](/img/in-post/engine-requirements-and-resource-layer-architecture-two-layers.svg)

**说明**：

- **颜色是层，位置是组件装在哪。**蓝色是资源层；灰色是交付层、可观测与成本，由后两个系列讲；白色的 Pod、内核与硬件、集群外的存储不是平台的组件，是平台服务的对象。
- **资源层的组件分在两处。**调度、任务表达、两个 Operator 和可靠性是集群级的控制器；设备、网络、切分、存储四组是每台 GPU 节点上的组件，它们把 GPU、第二张网卡、切开的卡和卷放进 Pod：GPU 和卷两类 Pod 都要，第二张网卡主要给训练 Pod，切开的卡给推理 Pod。
- **交付层的组件不碰节点。**它生成推理 Pod、把请求转发过去；推理 Pod 和训练 Pod 一样，要先经过资源层的调度才能起来。
- **可观测与成本读两层的数。**左边的虚线是队列与分配状态，右边是网关的计数和 [DCGM Exporter](# "tip: DCGM（Data Center GPU Manager）是 NVIDIA 的数据中心 GPU 管理工具；DCGM Exporter 把它采到的 GPU 指标暴露给 Prometheus。") 的硬件指标。

这张图回答组件在哪；一个训练作业依次经过哪些组件，见[总纲的路径图](/gpu-cluster-and-resources.html#系列的整体主线)。

### 2. 六块组件各做什么

资源层的任务是**把裸节点变成引擎能直接用的运行环境**。

- **输入**：节点：装了驱动的 GPU、RDMA 网卡、本地 NVMe；引擎的请求：N 张某型号的卡、M 个 Pod 一组、要 RDMA、要挂某个卷
- **输出**：一组已调度、已启动的 Pod，容器里看得到 GPU 与 RDMA 设备、挂上了存储、彼此能以稳定 DNS 名互访、环境变量齐全

它内部分六块，前两块管一张卡，中间三块管一组卡，最后一块管卡坏了之后：

- **设备**（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)、[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)）：让容器看到 GPU。驱动与 CUDA 的兼容契约、[Container Toolkit](# "tip: NVIDIA 的容器工具集：创建容器时把分到的 GPU 设备文件和宿主机上的驱动库挂进容器。") 把设备文件与用户态库注入容器、device plugin 或 DRA 把设备变成可调度的资源（DRA 还带上属性，能切卡，也能让 GPU 与网卡成对）、[GPU Operator](# "tip: NVIDIA 的 Operator：在每台 GPU 节点上装驱动、Container Toolkit、device plugin 等一整套组件。") 把这一切装到每个节点、镜像里放什么不放什么。GPU Operator v26.7.3 的 `ClusterPolicy`（`api/nvidia/v1/clusterpolicy_types.go` 的 `ClusterPolicySpec`）是这一层的总开关。
- **切分**（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）：让一张卡被多个 Pod 用。MIG 是硬件分区（GPU Operator 的 MIG Manager 按 `nvidia.com/mig.config` 节点标签配置）、时间片与 [MPS](# "tip: Multi-Process Service：NVIDIA 让多个进程的 kernel 同时跑在一张卡上的服务，还能给每个进程设显存和算力上限。") 是 device plugin 的 `sharing` 配置（k8s-device-plugin v0.20.2 的 `api/config/v1`）、HAMi v2.11.1 是软件层的显存与算力限制。
- **调度**（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）：决定哪组 Pod 在什么时候上哪些节点。Kueue v0.21.2 是"调度器之前的配额闸门"——`ClusterQueue` / `LocalQueue` / `ResourceFlavor` / cohort（`apis/kueue/v1beta2/clusterqueue_types.go` 的 `ClusterQueueSpec.CohortName`）决定一个 Workload 何时被准入，准入后交给 kube-scheduler；Volcano v1.16.1 是"一个更懂批处理的调度器"——`PodGroup`（`MinMember`）与 `Queue`（`capability` / `deserved` / `guarantee`）加 action-plugin 流水线，替换 kube-scheduler 做 gang 与公平分享。任务的表达由 Kubeflow Trainer v2.4.0 的 `TrainJob` / `TrainingRuntime`（`pkg/apis/trainer/v1alpha1`，基于 JobSet）与 [KubeRay](# "tip: Ray 社区的 Operator：用 RayCluster、RayJob、RayService 在 K8s 上运行 Ray。") v1.8.0 的 `RayJob`（`ray-operator/apis/ray/v1`）承担。
- **网络**（[《RDMA 进容器》](/rdma-networking-in-containers.html)）：Network Operator v26.10.1 的 `NicClusterPolicy` 装 RDMA 驱动栈、Multus v4.3.2 给 Pod 第二张网卡、k8s-rdma-shared-dev-plugin v1.5.4 把 RDMA 设备作为资源分配。
- **存储**（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）：通过 CSI 接并行文件系统、对象存储与缓存层。
- **可靠性**（[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html)）：按 Xid 等信号发现坏节点，隔离、迁走任务、修复，重新验收通过才放回。NVIDIA 开源的 NVSentinel v1.38.0 把这几步拆成独立的模块。

### 3. 资源层交给交付层什么

分界线是**"Pod 能跑了"**。资源层不知道 Pod 里跑的是训练还是推理、服务的是谁、值多少钱；交付层不知道 GPU 是怎么分出来的、网卡是怎么进容器的。两边靠三样东西对接：

- **资源请求**：交付层用 K8s 的资源语言（`nvidia.com/gpu: 2`、`nodeSelector`、`ResourceClaim`）要卡；资源层照数给，不问用途。
- **"一组 Pod"**：LeaderWorkerSet / JobSet 定义哪些 Pod 是一组，Kueue 或 Volcano 据此一起放行；两层共用这个概念。
- **指标**：资源层给出"谁占了卡、卡忙不忙"，引擎给出"请求排了多久"，成本分摊要两边一起用。

训练任务只走资源层：`TrainJob` 提交、Kueue 准入、Pod 起来、跑完释放。推理服务两层都走：资源层给出 Pod 之后，由《模型服务》系列讲副本怎样扩缩、请求怎样路由、租户怎样限流计费，由《模型上线与运维》系列讲新版本怎样发布、利用率和成本怎样算。

### 4. 训练任务的三个等待点

一个训练任务从提交到真正开始计算，要在三个地方等：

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

这条链上没有任何一个组件同步阻塞另一个：每一步都是控制器各自 reconcile，"等待"表现为某个对象停在中间状态——Workload 未准入、Pod Pending、worker 卡在 rendezvous。三个等待点里只有第一个是平台**有意**让它等（排队是配额的正常语义），后两个是浪费：等待点 2 占着卡等剩余 Pod 调度，等待点 3 占着卡等 rendezvous。Kueue 的准入把"凑齐再放行"提前到等待点 1，Volcano 的 gang 在等待点 2 一起绑定，两者都是为了把后两处的空等压到接近零——这是[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的核心。

### 5. 资源层的组件表

把第 1 节的蓝色部分展开成表，每个组件标注它填的是第六章哪种空缺、解决第二、三章哪条需求：

| 块 | 组件（版本） | 填的空缺 | 解决的需求 | 篇 |
| --- | --- | --- | --- | --- |
| 设备 | NVIDIA GPU Operator v26.7.3 | 缺插件：驱动、Toolkit、插件 | 容器看到 GPU；节点标签有型号 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| ^^ | k8s-device-plugin v0.20.2 | 缺插件：GPU 作为资源 | 整数个 GPU 可请求 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| ^^ | DRA（Kubernetes v1.38.0，`resource.k8s.io/v1`） | 缺概念：设备属性 | 按显存 / 型号 / 拓扑选卡；GPU 与网卡成对 | [《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) |
| ^^ | NVIDIA Container Toolkit v1.20.3 | 缺插件：设备注入容器 | 容器内有 `/dev/nvidia*` 与 libcuda | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 切分 | MIG（GPU Operator MIG Manager） | 缺概念：一张卡的一部分 | 小模型共卡，硬件隔离 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| ^^ | 时间片 / MPS（device plugin sharing） | 缺概念：一张卡的一部分 | 开发环境共卡，无 / 弱隔离 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| ^^ | HAMi v2.11.1 | 缺概念：按显存与算力比例请求 | 小模型共卡，软件隔离 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 调度 | Kueue v0.21.2 | 缺概念：队列、配额、gang 准入 | 全员到齐才开始；团队配额与借用 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| ^^ | Volcano v1.16.1 | 缺概念：批调度器 | gang、公平分享、拓扑 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| ^^ | Kubeflow Trainer v2.4.0 | 缺概念：训练任务对象 | `RANK` / `MASTER_ADDR` 注入；整组重启 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| ^^ | KubeRay v1.8.0 | 缺概念：Ray 集群对象 | Ray 任务的表达 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 网络 | NVIDIA Network Operator v26.10.1 | 缺插件：RDMA 驱动栈 | 节点间 RDMA | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| ^^ | Multus CNI v4.3.2 | 缺概念：第二张网卡 | RDMA 网卡进 Pod | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| ^^ | k8s-rdma-shared-dev-plugin v1.5.4 | 缺插件：RDMA 设备作为资源 | `/dev/infiniband` 进容器 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| 存储 | CSI（[PFS](# "tip: Parallel File System，并行文件系统：数据分散在多台存储服务器上并行读写，如 Lustre、GPFS。") / 对象存储 / 缓存层） | 缺规划：突发写与并发读带宽 | checkpoint 写、数据集读、权重分发 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 可靠性 | NVSentinel v1.38.0 | 缺概念：节点的隔离与复验 | 坏节点不再接任务，修好复验后放回 | [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html) |

Table: 资源层的组件，各填哪种空缺

后面每一篇会把它所在的几行展开。交付层的组件（LeaderWorkerSet、KServe、KEDA、推理网关、OpenCost 等）在后两个系列里有同样的一张表。

### 6. 同位替代：Slurm 与 Ray

Slurm 与 Ray 经常被问到"它们在这张图上哪里"。它们不是多出来的一层，而是**资源层调度部分的替代实现**——所以叫同位替代。

**Slurm** 是 [HPC](# "tip: High Performance Computing，高性能计算：超算中心那一类批处理集群。") 集群二十年的标准答案。`sbatch` 提交、partition 是队列、[GRES](# "tip: Generic Resource：Slurm 里描述 GPU 这类节点资源的机制。") 表达 GPU、`--exclusive` 独占节点、backfill 调度填空隙、拓扑插件按交换机层级放任务——第二章训练任务的全部需求它都原生满足，gang 是它的默认语义而非扩展。它的短板恰好是推理侧：没有 Service、没有滚动升级、没有自动扩缩容，容器也不是它的原生单位。HPC 出身的训练团队选 Slurm 是自然的，问题出在同一个集群还要跑推理服务的时候。Slinky 项目的 slurm-operator v1.3.0（`api/v1beta1` 的 `Controller`、`NodeSet`、`LoginSet` 等 CRD）把 Slurm 的控制面与计算节点作为 Kubernetes 对象来运行，是两个世界的一种桥接方式；[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)会把它与 Kueue、Volcano 放在同一个核心问题下对照。

**Ray** 是另一个方向：它自己有调度器（placement group、资源标签、actor），自己管进程组，自己做弹性。Ray Train 跑训练、Ray Serve 跑推理，都在 Ray 的抽象里。放到 Kubernetes 上，KubeRay v1.8.0 的 `RayCluster` / `RayJob` / `RayService`（`ray-operator/apis/ray/v1` 的 `RayClusterSpec` 等）申请节点级资源，Ray 在拿到的节点里再做细粒度调度——**两层调度器**。它适合 Python 逻辑重、多阶段流水线的场景；代价是 Ray 拿到的资源在 Kubernetes 看来已经"用掉了"，两层之间的利用率信息不通。

两者的定位：Slurm 替代的是调度与任务表达；Ray 替代的是调度，外加交付层里管推理副本的那部分，但都只在它自己拿到的节点之内。本系列以 Kubernetes 生态为主线，两者只在[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)里作对照；Ray 自己的机制见[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)。

## 八、核心问题：两张需求表

### 1. 4 节点 32 卡的训练任务

设定：

- 一个 70B 级模型的预训练，4 台 8 卡节点，节点内 TP=8、节点间 [DP](# "tip: Data Parallelism，数据并行：每份模型副本处理不同的数据，每一步结束时用 all-reduce 把各副本的梯度求平均。")=4；
- 每 30 分钟写一次 checkpoint；
- 所属团队配额 32 卡，另一团队配额也是 32 卡，共用一个 64 卡池。

| # | 需求 | 原生 Kubernetes 能否满足 | 补缺篇 |
| --- | --- | --- | --- |
| 1 | 4 个 Pod，每个恰好 8 张卡，全在一个节点上 | 部分：`resources.limits` 能表达 8，但 `nvidia.com/gpu` 要先由插件上报 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 2 | 32 张卡型号一致（都是 H100，不能混 A100） | 部分：靠 `nodeSelector` 按节点标签选；标签要 [GFD](# "tip: GPU Feature Discovery：读出每台节点的 GPU 型号、显存等信息，写成节点标签。") 打；设备本身无属性 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) |
| 3 | 8 张卡之间 NVLink 全连接（整节点独占即可保证） | 是（整节点独占时）；非整节点时插件不保证给出拓扑最优的 8 张 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 4 | 4 个 Pod 同时调度，凑不齐就一个也不占 | 默认否：`kube-scheduler` 逐 Pod 调度，会出现 3/4 占着等；v1.38 的原生 `PodGroup` 能做，但 Beta、默认关 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 5 | 4 个节点在同一机柜 / 同一 spine 下 | 默认否：`podAffinity` 不能表达"任意一个同域"，也不为整组回退；v1.38 的原生 `PodGroup` 能写一条拓扑约束，但 Beta、默认关 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 6 | 团队配额 32 卡；对方空闲时可借用、对方要用时归还 | 否：`ResourceQuota` 是硬上限，没有队列、借用与归还 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 7 | Pod 与 RANK 的稳定映射；`MASTER_ADDR` 在 worker 起来前可解析 | 部分：Indexed Job + headless Service 能给出序号与 DNS；变量要控制器注入 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 8 | 任一 Pod 失败，整组重建并从 checkpoint 恢复 | 否：Job 只补失败的那一个 Pod；`backoffLimit` 累计全 Job 的失败次数，用完整个 Job 失败，没有组级重启 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 9 | 被抢占时优先抢刚写完 checkpoint 的任务 | 否：`PriorityClass` 抢占是单 Pod、不知道 checkpoint | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 10 | 节点间 RDMA；NCCL 不回退到 TCP | 否：CNI 只给一张 veth；`/dev/infiniband` 不在容器里 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| 11 | checkpoint 突发写：1 TB 级在 1 分钟内落盘 | 接口是（PVC）；带宽否：K8s 不做存储容量规划 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 12 | 数据集持续随机读，32 个 rank 并发 | 接口是（PVC）；性能取决于存储 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 13 | 任务结束整体释放 32 张卡 | 是：Job 完成即释放 | — |

Table: 训练任务的需求与原生 K8s 能否满足

13 条里原生满足的是第 3（整节点独占时）、第 13 两条。第 1、2、7、11、12 条是"接口有、能力缺"——Kubernetes 提供了字段，但字段背后的东西（设备上报、节点标签、存储带宽）要平台补。其余 6 条是模型层面的缺失，集中在调度（4–6、8、9）与网络（10）。

训练任务还需要任务级的利用率、每个 rank 的 step 时间和按团队分摊的成本，这些由《可观测、成本与 FinOps》讲。

### 2. TP=2、副本数动态变化的推理服务

设定：

- 一个 30B 级模型，bf16 权重约 60 GB，TP=2 放在两张 80 GB 卡上（单卡放下权重后 KV cache 只剩十几 GB）；
- 白天 6 个副本、夜间 1 个；
- 模型以后可能换成更大的，一台机器放不下时，一个副本要跨两台节点。

| # | 需求 | 原生 Kubernetes 能否满足 | 补缺篇 |
| --- | --- | --- | --- |
| 1 | 每副本一个 Pod、2 张卡、同节点、最好 NVLink 相连 | 部分：2 张卡能请求；是否 NVLink 相连取决于插件的分配策略 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) |
| 2 | 显存独占：这 2 张卡上不能有别的进程 | 是（整卡分配时）；一旦切分共享，隔离由切分方案决定 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 3 | 小流量时段该模型用不满 2 张 80 GB 卡，想让别人用剩余部分 | 否：device plugin 不能把一张卡的一部分给别人；DRA 的 API 能表达一张卡的一部分，能不能用取决于驱动 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)<br/>[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) |
| 4 | 从 1 个副本扩到 6 个时，5 个新 Pod 并发读同一份 60 GB 权重 | 接口是（PVC）；带宽否：K8s 不做存储容量规划 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 5 | 一个副本跨两台节点时，两个 Pod 同时调度、一起重启，之间走 RDMA | 否：Deployment 和 StatefulSet 的副本都是单 Pod，没有"组" | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)<br/>[《RDMA 进容器》](/rdma-networking-in-containers.html)<br/>《Serving 平台》 |

Table: 推理服务对资源层的需求与原生 K8s 能否满足

5 条里原生满足的是第 2 条（整卡时），"接口有、能力缺"的是第 1、4 条，第 3、5 条是模型层面的缺失。

这个服务还有另外一半需求不问资源层：按引擎指标提前扩容、夜间缩到零、排空后再升级、按副本状态和模型名路由、按租户限流计费。它们列在《模型服务》系列总纲的需求表里。

### 3. 哪几条是原生满足不了的

两张表合起来，原生 Kubernetes 不能完全满足的需求（"接口有、能力缺"的和模型层面缺失的都算）可以归为四组：

| 组 | 训练表 | 推理表 | 机制 | 篇 |
| --- | --- | --- | --- | --- |
| GPU 属性：GPU 是不透明整数，无型号、无拓扑、不可分 | 1、2 | 1、3 | device plugin 上报 + GFD 标签<br/>切分<br/>DRA | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)<br/>[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) |
| 成组：没有"一组 Pod"，无 gang、无组级重启 | 4、7、8 | 5 | Kueue / Volcano<br/>TrainJob<br/>LeaderWorkerSet | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)<br/>《Serving 平台》 |
| 队列：没有配额借用、整组拓扑与抢占策略 | 5、6、9 | — | [ClusterQueue](# "tip: Kueue 的集群级队列对象：定义一组配额，团队的作业从这里排队准入。") / [cohort](# "tip: Kueue 中一组 ClusterQueue 的集合，成员之间可以借用彼此的空闲配额。") / [TAS](# "tip: Topology-Aware Scheduling：Kueue 的拓扑感知调度，按机柜、交换机的层级把一组 Pod 放得尽量紧凑。")<br/>[PodGroup](# "tip: Volcano 的调度单位：一组 Pod，凑齐 minMember 个才一起调度。") 与 Queue | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| 网络与存储：只有一张网卡；存储只有接口没有规划 | 10、11、12 | 4 | Multus + RDMA plugin<br/>CSI 与存储选型 | [《RDMA 进容器》](/rdma-networking-in-containers.html)<br/>[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |

Table: 原生满足不了的四组需求

- **队列这一组是训练独有的**：推理副本常驻，不排队。
- **其余三组两类负载都会碰到**：GPU 是不透明整数；"一组 Pod"（推理要到一个副本跨节点时才碰到）；存储只有接口没有规划，训练是写 checkpoint，推理是读权重。
- **"GPU 是不透明整数"是两条路都要先过的一关**，所以[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)是两条阅读路径共同的第一站。

反过来看，原生满足的部分也不少：Pod 的资源请求语法、headless Service 的稳定 DNS、Indexed Job 的序号、PVC 抽象。平台组件几乎都建立在这些原生能力之上而非绕开它们——Kueue 用的是 Job 的 `suspend` 字段，JobSet 生成的是 Job，LeaderWorkerSet 默认生成的是 StatefulSet。**扩展而非替换**是这一层生态的共同选择，它的代价在第九章。

## 九、代价与边界

### 1. 每叠一层的代价

后面每一篇都有一张「引擎需求 → K8s 空缺 → 平台机制 → 代价」的表，写各自那一块的代价。放在一起看，有两种是每一层都要付的。

**版本契约的层数**。一个能用 GPU 的 Pod 依赖驱动、Container Toolkit、device plugin、CUDA Runtime 四层各自的版本，加上 Kubernetes 自身、Operator、调度器扩展、CRD 的 API 版本。每一层都有自己的发布节奏与兼容矩阵。总纲的版本基线表里有二十多个项目，这不是本系列的选择，而是这一层生态的现状：升级任何一个都要检查它与相邻层的契约。

**对象数量翻倍**。用了 Kueue 就要理解 `Workload` 与 `ClusterQueue`，用了 Volcano 就要理解 `PodGroup` 与 `Queue`。每个 CRD 都是对原生对象的一次包装：一个 `TrainJob` 背后是 JobSet、Job、Pod 三层，排障时要穿过这几层找到底下的 Pod。第八章说这一层生态选择了"扩展而非替换"，好处是原生工具（`kubectl describe`、事件、标签）都还能用，代价就是要多认识一倍的对象。

### 2. 什么时候不该上这一层

平台层不是免费的，几种情况下它的代价大于收益：

- **单团队、固定负载、几台机器**。三台 8 卡机跑一个团队的训练，`torchrun` 直接上 SSH 或用 Slurm 就够了，gang 与配额没有多租户就没有意义。
- **只有推理、只有小模型、副本数固定**。装上 device plugin，一个 Deployment 加 Service 可能就足够：整卡分配、副本不增减，用不上队列、切分和预热。
- **云上托管服务能接受黑盒**。各云的 GPU 节点池替你做了[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)（驱动与插件），托管推理服务替你做了《Serving 平台》与《模型网关与多租户》的大部分；代价是排障时看不到内部、换厂商时经验不迁移。本系列讨论的是自建路线，托管服务在相关处会标注"替你做了哪一步"。按层看，托管方案替掉的主要是两头（设备层与交付层的黑盒部分），中间的调度、切分与规划仍然留在你手上：

| 层 | 自建要装的 | 托管方案替你做了什么 | 仍然留给你的 |
|---|---|---|---|
| 设备 | GPU Operator、device plugin / DRA、Container Toolkit | 云 GPU 节点池预装驱动、Toolkit、device plugin，节点自带型号标签 | 驱动 / CUDA 版本跟随云镜像节奏；DRA 通常要自己开启 |
| 切分 | MIG Manager、时间片 / MPS、HAMi | 节点池可选固定 MIG 规格 | 动态改 profile、软件切分、隔离与利用率的取舍 |
| 调度 | Kueue / Volcano、Kubeflow Trainer | 托管 Kubernetes 基本不做；个别云有托管队列 / 批调度产品 | 配额、gang、拓扑、抢占策略几乎全部自建 |
| 网络与存储 | Network Operator、Multus、RDMA plugin、CSI | RDMA 实例自带驱动与 CNI 配置；托管并行文件系统提供 CSI | 突发写与并发读的容量规划；NCCL 是否真走了 RDMA 的验证 |
| Serving | LeaderWorkerSet、KServe / llm-d、KEDA | 托管推理服务：副本、扩缩、就绪全部黑盒 | 冷启动与扩缩策略不可调；自定义引擎参数受限 |
| 网关 | 推理网关与 [EPP](# "tip: Endpoint Picker 的缩写：按每个副本的状态挑选目标 Pod 的网关外部处理器。") | 托管模型 API 自带路由、限流、按 token 计费 | 多模型统一入口、跨厂商一致的租户配额 |
| 可观测与成本 | DCGM Exporter、OpenCost | 云监控给 GPU 基础指标；账单按实例小时 | 引擎指标、每百万 token 成本、分配率 vs 使用率 |

Table: 自建与托管方案各层的分工

### 3. 本系列的边界

本系列只讲引擎之下的资源层，以 **Kubernetes 上的 NVIDIA GPU** 为主线；AMD 有对应的 device plugin 与 Operator，机制高度对应，在[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)与[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)提及差异，其他加速器不在范围内。以下内容只作为"需求来源"带过：

- **引擎内部**：并行策略、checkpoint 格式、KV cache 管理。第二、三章用到的只是引擎对外的形状：进程组、环境变量、显存构成。
- **通信与网络协议内部**：NCCL 的算法、RDMA verbs、InfiniBand 与 RoCE 的差别。[《RDMA 进容器》](/rdma-networking-in-containers.html)只讲如何让 RDMA 设备在容器里可用、如何验证 NCCL 走了正确的路径。
- **GPU 硬件与 kernel 性能**：[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)用到"SM 与显存带宽被分区"这个事实，不展开它对 kernel 的影响。
- **Kubernetes 一般原理**：Pod、Deployment、CRD、Operator、CNI、CSI 假定已知；不熟的话，本系列前三篇从[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)讲起。

## 十、实践：`mini-platform/cluster/` 与 `probes/`

练手项目 `mini-platform/` 是一个从零搭起的最小 AI 平台，后面每篇各加一批文件。本篇只做两件事：把集群搭起来，提交一个注定 Pending 的 GPU Pod 并读懂它的事件。**不装任何 GPU 相关组件**——[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)装上 GPU Operator 之后，同一份 manifest 会变成 Running，前后对照是理解 device plugin 的最短路径。

`cluster/nodes.md`——节点清单与约束：

```text title="cluster/nodes.md：节点清单与约束"
mini-platform / cluster/nodes.md -- node inventory for the whole series

角色            数量   建议规格                            说明
──────────────  ────  ─────────────────────────────────  ──────────────────────────────────────────────
control-plane    1    4 vCPU / 8 GB，无 GPU                 kubeadm init；带 node-role.kubernetes.io/control-plane 污点
gpu-worker       3    每台 1 张 NVIDIA GPU（云上单卡按需实例即可）  kubeadm join；本篇不装驱动之外的任何 GPU 组件

硬件对后续篇目的影响：
- 《容器里的 GPU》《AI 任务调度》和后两个系列：任意 NVIDIA GPU 即可（T4 / L4 / A10 都行）
- 《GPU 共享与切分》的 MIG 部分：需要 A100 或 H100；没有则只做 HAMi 与时间片
- 《RDMA 进容器》：需要 IB 或 RoCE 网卡的实例；没有则用 host network 做配置走读
- 《DRA》：不需要 GPU，用示例驱动模拟

Kubernetes 版本：v1.38.0（《DRA》要用的 resource.k8s.io/v1 是 GA 版本）
容器运行时：containerd（《容器里的 GPU》里 Container Toolkit 与 CDI 的配置以它为准）
CNI：任意（Calico / Cilium / Flannel）；《RDMA 进容器》加 Multus 时保留它作为默认网络

kubeadm 的最小命令序列（控制面节点）：
  kubeadm init --kubernetes-version v1.38.0 --pod-network-cidr <CNI 要求的网段>
  # 安装 CNI
  kubeadm token create --print-join-command        # 在三台 worker 上执行输出的 join 命令

本篇结束时的预期状态：
  kubectl get nodes                                 # 4 个 Ready
  kubectl get node <gpu-worker> -o jsonpath='{.status.allocatable}'
  # 看有没有 nvidia.com/gpu 这个键：没装 device plugin 时应当没有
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
kubectl get pod gpu-probe            # 看 STATUS
kubectl describe pod gpu-probe       # 看末尾的 Events
```

这个 Pod 会一直是 Pending。原因写在 Events 里那条 `FailedScheduling` 的 Message 中，它由几段拼成，逐段看（措辞取自 Kubernetes v1.38.0 源码，节点数按上面 1 + 3 的清单）：

| 看哪一段 | 说明什么 |
| --- | --- |
| `0/4 nodes are available` | Filter 阶段没有一个节点通过。Pod 留在调度队列里周期性重试 |
| `1 node(s) had untolerated taint(s)` | 控制面节点因 `node-role.kubernetes.io/control-plane` 污点被排除，与 GPU 无关。消息里不写是哪个污点，要用 `kubectl describe node` 看 |
| `3 Insufficient nvidia.com/gpu` | 三台 worker 都被 `FitsRequest()` 判为该扩展资源不足 |
| `preemption:` 之后的 `4 Preemption is not helpful for scheduling` | 赶走别的 Pod 也没用，调度器不去找可以抢占的 Pod |

Table: FailedScheduling 事件的几段各说明什么

后两段容易误解：

- **"不足"不等于"有一些但不够"**。对调度器来说，节点 `allocatable` 里没有这个键与这个键等于 0 是同一回事。三台机器上各有一张物理 GPU，但没有任何组件把它上报给 kubelet。
- **抢占只能腾出已被其他 Pod 占用的资源**。Pod 要 1 张卡，worker 的 `allocatable` 是 0，请求比节点总量还大，把节点腾空也不够；控制面节点的污点同样不会因为赶走 Pod 而消失。

验证根因：

```bash title="验证根因：allocatable 里没有 nvidia.com/gpu"
kubectl get nodes -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
```

GPU 这一列是 `<none>`，就说明节点对象里根本没有这个键。这就是第六章第 3 节说的"默认情况下 GPU 在 Kubernetes 里是一个不透明的整数"的零值形态。[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)装上 GPU Operator，`allocatable` 里出现 `nvidia.com/gpu: 1`，同一个 Pod 被调度、`nvidia-smi -L` 打印出一张卡——然后问：它是怎么知道容器里该有哪些设备文件和哪几个 `.so` 的。

清理：

```bash title="删掉探针 Pod"
kubectl delete -f probes/pending-gpu-pod.yaml
```

## 十一、本文小结

### 1. 要点回顾

- **训练任务**是 $$W$$ 个强耦合的进程：全员到齐才能开始，任一个失败就整组重来。它要整卡、节点间 RDMA 且拓扑相近、checkpoint 的突发写、数据集的随机读。
- **一个 Pod 装几个进程由平台定**，默认每节点一个 Pod。拆成每进程一个 Pod 时，NCCL 把同一节点的 8 个 Pod 当成 8 台机器，节点内也走网卡。
- **推理副本**有单卡、单 Pod 多卡、多 Pod 三种形态，prefill 与 decode 还可以拆成两种 Pod。显存不能超卖；扩容要几分钟，大头是读权重；缩容要等在途请求答完，卡才能收回。
- **两类负载**在独占与共享、拓扑与弹性、批处理与长驻上冲突；共同点是都要"多 Pod 一个单位"、都要 GPU 有属性、成本都落到 GPU 时间。多数需求的寿命单位不是 Pod。
- **原生 Kubernetes 的空缺**分三种：缺插件、缺概念、缺信号。kube-scheduler 默认逐 Pod 调度，device plugin 只上报个数，Deployment 的副本只能是一个 Pod。
- **资源层**用设备、切分、调度、网络、存储、可靠性六块，把裸节点变成能跑的 Pod；之后的事归交付层。训练只走资源层，推理两层都走。Slurm 与 Ray 是调度部分的同位替代。
- **核心问题**：32 卡训练任务 13 条需求，原生满足 2 条；TP=2 推理服务 5 条，原生满足 1 条。其余归成四组：GPU 属性、成组、队列、网络与存储。
- **每叠一层**多一份版本契约，对象数量翻倍。单团队固定负载、只有小模型固定副本、或能接受托管黑盒时，不该上这一层。

### 2. 本篇涉及的源码与 CRD 位置

| 路径 | 内容 |
|---|---|
| PyTorch 2.16.0 `torch/distributed/run.py` | 模块文档：`--nnodes` / `--nproc-per-node` / `--rdzv-backend` / `--rdzv-endpoint` / `--rdzv-id` / `--max-restarts`<br/>环境变量 `MASTER_ADDR`、`MASTER_PORT`、`WORLD_SIZE`、`RANK`、`LOCAL_RANK`、`LOCAL_WORLD_SIZE`、`TORCHELASTIC_RUN_ID`<br/>"Failure Modes" 与 "Membership Changes" 两节 |
| PyTorch 2.16.0 `torch/distributed/elastic/agent/server/api.py` | `SimpleElasticAgent._invoke_run()`（监控循环：`SUCCEEDED` → `_exit_barrier()`；`FAILED` / `UNHEALTHY` → `_restart_workers()` 或停止）、`_rendezvous()`、`_monitor_workers()`；`local_elastic_agent.py` 的 `LocalElasticAgent` 是本机实现 |
| PyTorch 2.16.0 `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py` | `RendezvousSettings.min_nodes` / `max_nodes`、`_DistributedRendezvousOpExecutor`<br/>`rendezvous/api.py` 的 `RendezvousHandler.next_rendezvous()`<br/>`c10d_rendezvous_backend.py` 是 `c10d` 后端的实现 |
| vLLM v0.35.0 `vllm/config/cache.py`、`vllm/config/parallel.py` | `CacheConfig.gpu_memory_utilization`（默认 `None`）与 `resolved_gpu_memory_utilization`（启用可扩展 KV cache 时取 1.0，否则 0.92）；`ParallelConfig.tensor_parallel_size` |
| Kubernetes v1.38.0 `pkg/scheduler/framework/plugins/helper/resource_fit.go`（`noderesources/fit.go` 调用它） | `Fits()`、`FitsRequest()`、`InsufficientResource`（`Reason` 为 `Insufficient <资源名>`） |
| Kubernetes v1.38.0 `staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto` | `ListAndWatch`、`GetPreferredAllocation`、`Allocate` 等 rpc；`pkg/kubelet/cm/devicemanager/manager.go` 的 `ManagerImpl.Allocate()` / `GetCapacity()` |
| Kubernetes v1.38.0 `staging/src/k8s.io/api/resource/v1/types.go` | DRA 的 `ResourceSlice`、`ResourceClaim`、`ResourceClaimTemplate`、`DeviceClass`（[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)展开） |
| GPU Operator v26.7.3 `api/nvidia/v1/clusterpolicy_types.go` | `ClusterPolicySpec` |
| Kueue v0.21.2 `apis/kueue/v1beta2/clusterqueue_types.go`、`resourceflavor_types.go`、`topology_types.go` | `ClusterQueueSpec.CohortName`、`ReclaimWithinCohort` / `BorrowWithinCohort`<br/>`ResourceFlavorSpec.NodeLabels`<br/>`Topology` CRD |
| Volcano v1.16.1 `staging/src/volcano.sh/apis/pkg/apis/scheduling/v1beta1/types.go`、`pkg/scheduler/plugins/gang/gang.go` | `PodGroupSpec.MinMember`<br/>`QueueSpec.Capability` / `Deserved` / `Guarantee`<br/>gang 插件 |
| Kubeflow Trainer v2.4.0 `pkg/apis/trainer/v1alpha1/trainjob_types.go`、`trainingruntime_types.go`、`pkg/constants/constants.go` | `TrainJobSpec.RuntimeRef`<br/>TrainJob 侧 `Trainer.NumNodes`、`Trainer.NumProcPerNode`；Runtime 侧 `MLPolicy.NumNodes`<br/>`TorchEnvNumNodes = "PET_NNODES"` 等 torchrun 环境变量常量 |
| KubeRay v1.8.0 `ray-operator/apis/ray/v1/` | `RayClusterSpec`、`RayJobSpec`、`RayServiceSpec` |
| Slinky slurm-operator v1.3.0 `api/v1beta1/` | `ControllerSpec`、`NodeSetSpec`、`LoginSetSpec` |
| NCCL 2.32.3 `src/misc/utils.cc`、`src/transport/p2p.cc`、`src/transport/shm.cc` | `getHostHash()`、`p2pCanConnect()`、`shmCanConnect()` |

Table: 本篇涉及的源码与 CRD 位置

## 十二、自测

1. 32 卡训练任务在默认配置的 kube-scheduler 下最典型的失败形态是什么？为什么应用层重试解决不了？

   <details markdown="1"><summary>答案</summary>

   凑不齐 4 个节点时，已起的 Pod 占着卡在 rendezvous 里等；两个大任务各占一部分节点，都不释放、都凑不齐——死锁。因为决定“要么全起要么都不起”只能在调度 / 准入层做，Pod 已经起了再重试只是重复占卡。

   </details>

2. `torchrun` 给每个进程注入的环境变量里，平台关心哪五个？agent 发现一个 worker 失败时默认做什么？

   <details markdown="1"><summary>答案</summary>

   `MASTER_ADDR` / `MASTER_PORT` / `WORLD_SIZE` / `RANK` / `LOCAL_RANK`；`SimpleElasticAgent._invoke_run()` 让整组 worker 重启（任一失败其余在集合通信上卡住，单独重启一个没用）；agent 本身或节点消失则交给平台决定是任务失败还是补节点。

   </details>

3. 推理服务从 1 个副本扩到 6 个，扩容为什么"以分钟计"？这对存储提出什么要求？缩容之后，卡为什么不能马上给别的任务用？

   <details markdown="1"><summary>答案</summary>

   一个副本要经过调度、拉镜像、把权重读进显存、引擎预热，常见 5–10 分钟，大头是读权重。5 个新 Pod 同时读同一份 60 GB 权重，存储要按并发读的总带宽来选，PVC 只给接口、不管带宽。缩容时要先停止派新请求、等在途的流式请求答完，这几分钟里卡还被占着。

   </details>

4. 两台节点分别是 8 张 NVLink 全连接的 H100 和 8 张两两成对的 A100，经 device plugin 上报后，调度器看到什么？一个要 2 张卡的 Pod 有哪些要求写不出来？

   <details markdown="1"><summary>答案</summary>

   两台都是 `nvidia.com/gpu: 8`，在调度器眼里完全一样。`ListAndWatch` 只上报设备 ID 与健康状态，型号、显存、NVLink 都不在里面。写不出来的有：要哪种型号或多大显存（只能靠节点标签绕过去）、两张卡要有 NVLink 直连（插件只能建议）、一张卡分给几个 Pod。这些要用 DRA 按属性选。

   </details>

5. 资源层与交付层的分界线在哪？训练与推理各走哪层？资源层分哪六块？什么情况下不该自建？

   <details markdown="1"><summary>答案</summary>

   分界线是“Pod 能跑了”。训练只走资源层，推理两层都走。六块是设备、切分、调度、网络、存储、可靠性。单团队固定负载、只有小模型固定副本、或能接受托管黑盒时，多叠一层带来的版本契约和对象数量不值。

   </details>

6. 4 节点 32 卡的训练任务按每节点一个 Pod 部署，有几个 Pod、几个 worker 进程？如果改成每进程一个 Pod，同一节点上 8 个进程之间的 all-reduce 走什么路径，为什么？

   <details markdown="1"><summary>答案</summary>

   4 个 Pod（每个 `nvidia.com/gpu: 8`，Pod 里一个 `torchrun` agent 起 8 个 worker），32 个 worker 进程。改成每进程一个 Pod 后，同节点的 8 个 Pod hostname 各不相同，NCCL `getHostHash()` 算出的 hostHash 不同，`p2pCanConnect()` / `shmCanConnect()` 都判为不同机器，节点内也走 NET（网卡），用不上 NVLink。

   </details>

[^q0]: **训练任务（4 节点 32 卡）**列得出 13 条需求，原生满足 2 条：整节点独占时 8 张卡 NVLink 全连接，任务结束整体释放。接口有、能力缺的 5 条：每个 Pod 8 张卡、型号一致、稳定的 `RANK` 与 `MASTER_ADDR`、checkpoint 突发写、数据集随机读。模型层面缺失的 6 条：4 个 Pod 一起起（gang）、整组落在同一机柜、配额借用与归还、组级重启、按 checkpoint 抢占、节点间 RDMA。**推理服务（TP=2、副本数动态）**对资源层是 5 条，原生满足 1 条：整卡分配时显存独占。接口有、能力缺的 2 条：两张卡最好有 NVLink、几个新副本并发读权重；缺失的 2 条：一张卡分给别人用一部分、一个副本跨两台节点。满足不了的归成四组：GPU 属性、成组、队列、网络与存储；除了队列，其余三组两类负载都会碰到。原因在原生对象的假设上：kube-scheduler 默认逐 Pod 调度（v1.38 的原生 `PodGroup` 是 Beta、默认关），device plugin 只上报个数，每个 Pod 只有一张网卡，PVC 不管带宽。按引擎指标扩缩容、路由、租户配额和计费不问资源层，由《模型服务》系列讲（[第六章](#六原生-kubernetes-的假设与空缺)、[第八章](#八核心问题两张需求表)）。
