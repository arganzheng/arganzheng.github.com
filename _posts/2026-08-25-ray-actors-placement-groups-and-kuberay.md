---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（00）：Ray 的进程与资源——从 Actor 到 Placement Group"
subtitle: "Ray for AI Infrastructure: Actors, Placement Groups and KubeRay"
tags: [RL, Ray, vLLM, Kubernetes, AI-Infra]
catalog: true
date: 2026-08-25 23:00:00
---

## 一、总览

先按调度对象划分集群平台、Ray 和计算框架的职责。再从编程模型追到运行时：谁提交调用、对象放在哪、Worker 放到哪台节点、出错后能恢复什么。最后看 Core 上的库和集群部署。

一个 Python 程序要在 CPU 上准备样本，让几份常驻 GPU 模型处理样本，再按结果决定下一批工作派给谁。容器平台能把进程启动起来，但不知道哪个函数依赖哪个结果，也不会替程序把下一次调用送到已经加载好模型的进程。Ray Core 解决的是这段运行时的问题：在多台机器上提交函数和方法调用，按资源与依赖分派，把结果交给后续计算。

> **哪类程序值得引入 Ray，哪类直接用已有的训练或作业工具就够？[^q0] Ray 怎样执行函数、维护状态并传递结果？[^q1] 为什么逐个启动两个 Actor 与先预留两张卡再启动，不是同一件事？[^q2] 在 Kubernetes 上，多一个推理副本为什么有时需要多一个 Pod，甚至多一个节点？[^q3]**

Ray 源码以 [ray-2.55.0](https://github.com/ray-project/ray/tree/ray-2.55.0) 为准，KubeRay API 以 [v1.7.0](https://github.com/ray-project/kuberay/tree/v1.7.0) 为准。vLLM 与 verl 只用来对照它们怎样使用这些接口。

| 章 | 主题 | 用在哪里 |
|---|---|---|
| 二 | Ray 的定位与选型 | 先判断需要调度的是整个作业，还是程序里的调用 |
| 三 | 编程模型 | 用 Task 表达计算、用 Actor 保存状态、用 ObjectRef 表达依赖 |
| 四 | 架构与对象 | 区分集群元数据、对象引用和对象字节 |
| 五 | 资源调度 | 放置 Task 和 Actor、成组预留；对照 vLLM 和 verl |
| 六 | 故障恢复 | 区分重试、重建 Actor、重建对象与恢复应用状态 |
| 七 | 生态与部署 | 选择 Core 或上层库，区分 Ray Worker 与 Kubernetes 节点扩容 |
| 八、九 | 本文小结、自测 | — |

Table: 本文的章节安排

## 二、Ray 的定位与选型

Ray Core 是通用的分布式计算运行时。它接的是 Python 层的调用：可以把一次无须常驻状态的函数派到另一个进程，也可以把多次调用送到同一个有状态进程。上一批陆续返回后，程序可以再提交不同数量、不同资源要求的工作；不必在启动时就列出整张任务图。调用要有足够的计算量来摊掉调度和序列化成本；把每个短函数都改成远程调用，通常只会让程序更慢、更难排查。

| 层 | 代表工具 | 管什么 |
|---|---|---|
| 集群与资源 | Kubernetes、Slurm | 节点、配额、作业或 Pod 的落位；给 Ray 进程提供运行位置 |
| 分布式运行时 | Ray Core | 在 Ray 节点上放置 Task 和 Actor，解析对象依赖，跟踪资源与调用状态 |
| Ray 上层库 | Ray Data、Ray Train、Ray Tune、Ray Serve、RLlib | 在 Core 上提供数据处理、训练编排、试验与调参、服务部署、强化学习的专用接口 |
| 外部框架与引擎 | PyTorch、vLLM、verl | 模型计算和通信、推理请求批处理、训练与推理的流程；按需与 Ray 组合 |

Table: Ray Core 在集群和计算框架之间

这些层可以同时存在。PyTorch 的进程组负责 collective，vLLM 的 Scheduler 负责一轮推理里处理哪些请求，Ray 不替代它们。verl 和 [OpenRLHF v0.11.0 的训练入口](https://github.com/OpenRLHF/OpenRLHF/blob/v0.11.0/openrlhf/cli/train_ppo_ray.py) 用 Ray 组织训练、生成等不同角色；vLLM 的 Ray 后端可以用它在多节点放置 rank。Anyscale 则是托管 Ray 的平台，不是另一套 Actor 编程接口。

Ray 自带的库把常见工作封装在 Core 之上：Ray Data 做批数据处理，Ray Train 管分布式训练，Ray Tune 管试验和超参搜索，Ray Serve 部署在线服务，RLlib 提供强化学习算法与训练组件。可以只用 Core；用 Ray 组织 verl 或 OpenRLHF，并不表示它们依赖 RLlib。

```mermaid
%% 图：Ray 上层库与外部框架的组合方式
flowchart LR
    LIBS["<b>Ray 上层库</b><br/>• Data、Train、Tune<br/>• Serve、RLlib"]
    ENGINES["<b>外部框架与引擎</b><br/>PyTorch / vLLM / verl"]
    CORE["<b>Ray Core</b><br/>Task / Actor / ObjectRef"]
    CLUSTER["<b>集群平台</b><br/>Kubernetes / Slurm"]
    LIBS -. "Serve 可部署 vLLM" .-> ENGINES
    LIBS -->|"使用"| CORE
    ENGINES -->|"按需使用"| CORE
    CORE -->|"运行于"| CLUSTER
```

表中的「Ray 上层库」和「外部框架与引擎」可以组合，不是固定的上下层。例如用 Ray Serve 部署 vLLM，Serve 管服务副本，vLLM 管推理。也可以绕过这些库，像 verl 那样直接用 Core 创建和调度 Actor；并非图中的每个外部框架都需要 Ray。

| 负载 | 先考虑 | 什么时候再引入 Ray |
|---|---|---|
| 固定数量的 rank 跑同一份 PyTorch 训练代码 | `torchrun` 启动进程组；需要排队时用 Kubernetes 或 Slurm | 训练只是流程的一段，还要在线派发生成、打分等不同角色，且要复用常驻模型 |
| 一批可独立启动、结束的容器作业 | Kubernetes Job；队列和配额交给 Kueue，或在 HPC（High-Performance Computing，高性能计算）集群用 Slurm | 要在一次作业内反复派发函数、传递结果和复用 Actor。Ray 可以跑在作业里面，不替代集群队列 |
| 数据仓库的批量抽取、转换和加载 | Spark；已有 Python 数组、表或任务图，先评估 Dask | 流水线要直接衔接 CPU／GPU 模型和常驻推理进程时，比较 Ray Core 或 Ray Data |
| Web 请求之后发邮件、生成报表等后台任务 | Celery 等消息队列式任务系统 | 主要开销来自跨节点的计算依赖、数据移动和有状态 Worker，而不是消息投递 |

Table: 按调度对象选工具，不按是否用了 GPU 选

## 三、编程模型

### 1. Task、Actor 与 ObjectRef

Task（任务）是一次异步函数调用，适合不必在多次调用之间保留状态的计算。Actor 是常驻 Worker 进程中的有状态对象，构造函数建立状态，后续方法仍在同一进程执行。Task 或 Actor 方法返回的 ObjectRef（对象引用）可以作为后续调用的参数，让后续调用在结果就绪后执行。

### 2. Task 与 Actor 之间的依赖

下面的例子只用 CPU。两个 Task 分别统计一批 token 的长度，一个 Actor 累计总数。两批之间没有依赖，但每次累加都要等对应批次的长度就绪。

```python title="向常驻 Actor 提交一次带依赖的方法调用"
import ray

ray.init(num_cpus=2)

@ray.remote(num_cpus=1)
def lengths(samples):
    return [len(sample) for sample in samples]

@ray.remote(num_cpus=1)
class Counter:
    def __init__(self):
        self.tokens = 0

    def add(self, batch_lengths):
        self.tokens += sum(batch_lengths)
        return self.tokens

counter = Counter.remote()
batches = [[[10, 20], [30]], [[40, 50, 60]]]
pending = [lengths.remote(batch) for batch in batches]
while pending:
    ready, pending = ray.wait(pending, num_returns=1, fetch_local=False)
    total_ref = counter.add.remote(ready[0])
assert ray.get(total_ref) == 6
ray.shutdown()
```

- `Counter.remote()` 返回 Actor handle（句柄），用来向一个确定的 Actor 发方法调用；`lengths.remote()` 返回的是结果的 ObjectRef，不是结果本身。
- `ray.wait` 返回已就绪和仍待处理的引用；`fetch_local=False` 只等结果可用，不要求先拉到 Driver 节点。这里先交就绪的批次；如果不断有新批次，可给待完成的引用数设上限，满了才等一个、补交一个。
- 直接把引用作为 `add` 的顶层参数，Ray 在执行前解析依赖，方法收到的是一批长度，不是引用。把引用嵌到列表等容器里时，不会按顶层参数规则自动解引用。
- Driver 最后才用 `ray.get` 取总数。如果在 Driver 先取每批结果再传给 Actor，会等结果，也可能多走一段传输。已经在 Driver 里的大对象，反复交给多个调用时可以先用 `ray.put` 得到一个引用。

### 3. 提交调用、Actor 并发与生命周期

Task 和 Actor 也能提交新的 Task，应用不必把所有调用集中到 Driver。普通同步 Actor 的方法串行执行；Async Actor 在一个事件循环里交错执行，Threaded Actor 用线程并发执行。方法会修改共享状态时，不能把两种并发模式当成普通 Actor 来用。`name` 让其他调用方可以在同一个 namespace 用 `ray.get_actor` 找到它；`lifetime="detached"` 才让 Actor 的寿命脱离创建它的 Job，命名不是续命。

### 4. Worker 的运行环境

远端 Worker 得有调用所需的软件和文件。长期不变的依赖可以预装到镜像或集群环境；Job 可通过 `runtime_env` 分发本地工作目录，Task 或 Actor 也能各自声明 Python 包依赖。在 Driver 的 Python 里能 import 一个包，并不代表其他节点也装了它。

## 四、架构与对象

### 1. 节点、进程与集群元数据

一个 Ray 集群有一个 Head 节点和零个或多个 Worker 节点（在 KubeRay 中，一个 Ray 节点对应一个 Pod）。Head 也能跑计算。Driver 是运行入口脚本、提交调用的进程，可以运行在 Head，但不是 Head 的另一种叫法。每个节点上的 raylet 处理本地资源与 Worker 进程，Object Manager（对象管理器）负责节点间的对象传输。Head 上的 GCS（Global Control Service，全局控制服务）维护节点、Actor 和 placement group 等集群元数据，也参与 Actor 创建的调度；不是每次函数调用或对象传输的中转站。

```mermaid
%% 图：一次 Task 的结果交给另一节点上的 Actor
flowchart TB
    D["<b>Driver</b><br/>提交调用，持有结果引用"]
    G["<b>Head 上的 GCS</b><br/>Actor 创建与集群元数据"]
    subgraph N1["Ray 节点一"]
        R1["<b>raylet</b><br/>本地放置与 Worker 进程"]
        T["<b>Task Worker</b><br/>执行 lengths"]
        O1["<b>Plasma 对象存储</b><br/>生产节点中的大结果"]
    end
    subgraph N2["Ray 节点二"]
        R2["<b>raylet</b><br/>本地放置与 Worker 进程"]
        O2["<b>Plasma 对象存储</b><br/>消费节点中的副本"]
        A["<b>Counter Actor</b><br/>依赖就绪后执行 add"]
    end
    D -. "创建 Actor" .-> G
    G -. "申请 Worker" .-> R2
    D --> R1
    R1 --> T
    D -. "方法调用与 ObjectRef" .-> A
    T --> O1
    O1 == "Object Manager 传输" ==> O2
    R2 -. "管理" .-> A
    O2 --> A
```

### 2. 对象传输、所有权与存储

- 取 Task 的 Worker 时要找到资源和依赖都合适的节点；已经创建的 Actor 不会因为每次调用时另一节点更空就迁过去。这个例子把结果画在对象存储里以说明大结果的路径，实际的短列表可能随回复内联传输。
- Plasma Object Store 是**每节点**的共享内存存储。对象不可变，大结果可以在生产节点存一份，等远端消费者用到时再传输。同节点的 NumPy 数组可以零拷贝地读取共享内存；不能由此推出跨节点零拷贝，更不是 GPU 间的 NCCL 通道。共享存储吃紧时可把对象溢写到磁盘（Object Spilling），用时再读回；溢写不是应用 checkpoint。
- 在图中，发起 `lengths.remote()` 的 Driver 是结果的 Owner（所有者），但算出结果的是 Task Worker，字节可以在其他节点。Ray 用分布式引用计数追踪还有谁持有引用；一个 Worker 丢掉自己的引用，不表示其他消费者也不再需要这个对象。

## 五、资源调度

### 1. 逻辑资源与单个调用的放置

`num_cpus=1`、`num_gpus=1` 是 Ray 调度器账上的逻辑资源请求。CPU 请求不是绑核或强制限流；GPU Worker 通常靠 Ray 设置的 `CUDA_VISIBLE_DEVICES` 找到分给它的设备。Ray 允许声明小数 GPU，但共享一张卡不等于隔离显存。调度器不会因为进程显存用完而替另一个 Worker 留出空间。

节点也能声明自定义资源，例如在有本地索引的节点上申报 `{"index_cache": 1}`，让需要该索引的 Task 请求它；Ray 不会替节点安装索引。先用总资源判断节点**能不能放**，再用剩余资源判断**现在能不能放**。没有节点申报这项资源和节点上这项资源正忙，都会让调用等待，但解决的办法不同。

普通 Task 的放置是分布式的。调用方为 Task 申请 Worker lease；raylet 不能本地接下时，可让调用方到另一台 raylet 重试，这叫 spillback。默认策略还会优先考虑已有大参数的可用节点，减少数据传输。Actor 创建有 GCS 参与，创建后的方法回到那个 Actor，不会为每次调用重新选节点。单个调用可以选 `SPREAD` 尽量分散，或用 `NodeAffinitySchedulingStrategy` 指定节点，但这两种都不为一组调用预留资源。

### 2. Placement Group 与整组预留

[Placement group](https://github.com/ray-project/ray/blob/ray-2.55.0/python/ray/util/placement_group.py)（资源预留组）一次提交若干 **bundle（资源包）**。一个 bundle 内的资源须在同一个 Ray 节点上满足；组的 bundle 要全部找到位置才会完成预留。预留之后，Actor 还要通过 `PlacementGroupSchedulingStrategy` 绑定组内的 bundle。**组就绪不表示 Actor 已初始化，更不表示它们同时进入 collective。**

![两张空卡分散在两个节点时的组预留结果](/img/in-post/ray-actors-placement-groups-and-kuberay-two-nodes.svg)

假设两个节点各有一张空卡且 CPU 足够，两个 bundle 各申请一张 GPU：

| 策略 | 对 bundle 的约束 | 两张空卡分居两节点 |
|---|---|---|
| `PACK` | 尽量用少的节点，可以拆开 | 可以预留 |
| `STRICT_PACK` | 必须全部同节点 | 等待某个节点空出两张卡 |
| `SPREAD` | 尽量分散，必要时可同节点 | 可以预留 |
| `STRICT_SPREAD` | 必须每个 bundle 在不同节点 | 可以预留 |

Table: 两个单卡 bundle 的组预留策略

若改成一个 `{"GPU": 2}` 的 bundle，四种策略都无法把它拆到两台机器。排障时先看组是不是还在等 bundle，而不是只看全局空卡数；组已经就绪但 Actor 仍没启动，再看它的资源请求是否装得进指定 bundle。

### 3. vLLM：Placement Group 放 rank，MessageQueue 发指令

vLLM v0.27.1 的 [`RayExecutorV2._init_executor`](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/v1/executor/ray_executor_v2.py) 先取得 placement group，再把每个 rank 的 `RayWorkerProc` Actor 绑定到指定 bundle。启动阶段用 Ray 建进程、查设备、初始化 Worker；后续执行指令走 vLLM 的 MessageQueue，张量并行的 collective 在 Worker 间执行。Ray 调度的是这些进程放在哪，不替 vLLM 的 Scheduler 选本轮有哪些请求。

### 4. verl：资源池放 Worker，Worker 组分发调用

verl v0.9.0 的 [`RayResourcePool.get_placement_groups`](https://github.com/volcengine/verl/blob/v0.9.0/verl/single_controller/ray/base.py) 用每个节点的进程数构造一组 placement group。例如配置 `[2, 2]` 时有两个组，每组两个单卡 bundle；默认对**组内**使用 `STRICT_PACK`，不是对两个组使用 `STRICT_SPREAD`。RayWorkerGroup 则持有一组 Actor 句柄，将控制器的组调用分发到各 rank，等结果或返回引用。

共置（colocate）不是给同一个 bundle 再分配一张卡。verl 可以把多个角色放进同一个 Worker 进程；同卡可见性由启动与放置确定，训练状态、推理权重和 KV cache 怎样轮流使用显存，由框架的换手协议决定。placement group 不负责搬权重或腾显存。

## 六、故障恢复

资源调度解决「还有没有地方运行」。故障恢复还要看丢的是一次执行、进程里的状态、对象字节，还是集群元数据。重新拿到 Worker 不等于把这些东西一起恢复。

### 1. Task 重试与 Actor 重建

| 故障 | Ray 能做的事 | 作业还要做的事 |
|---|---|---|
| 普通 Task 的 Worker 进程异常退出 | 根据 `max_retries` 重新执行；应用抛出的异常是否重试另由 `retry_exceptions` 决定 | 有外部写入的 Task 要防止重复执行造成重复写入 |
| Actor 进程退出 | 配置 `max_restarts` 后可以重建 Actor、重跑构造函数；方法重试另看 `max_task_retries` | 从 checkpoint 恢复模型与业务状态；一次方法可能已经写了外部状态、但结果没返回 |
| 一个 GPU rank 丢失 | Ray 能报告 Actor 故障，也能重新安排资源 | 分布式训练或推理要重建进程组；重新拿到一张卡不会恢复 collective 或当前训练步 |

Table: Ray 的故障恢复与应用状态的边界

### 2. 对象和集群元数据的恢复

- **对象字节丢了，Owner 还在。**Ray 先找可用副本，符合条件时重放生成它的 Task（Lineage Reconstruction）。`ray.put` 的值没有对应的 Task，字节都丢了就不能靠重算找回。
- **对象的 Owner 退出。**Ray 无法通过 lineage 恢复 Owner；有 ObjectRef 也不保证还能取值。
- **GCS 退出。**GCS 默认不容错。启用 [GCS 容错](https://github.com/ray-project/ray/blob/ray-2.55.0/doc/source/ray-core/fault_tolerance/gcs.rst)可借助外部高可用 Redis 恢复集群元数据，不会恢复对象字节或应用状态。

## 七、生态与部署

### 1. Ray Core 与上层库

Core 提供编程原语；上层库提供具体负载的接口。例如要离线处理一批记录，可以交给 Ray Data 切分和执行；要把模型暴露成在线接口，可以交给 Ray Serve 管副本。已有 vLLM 引擎时，Serve 可以在外层接入它，vLLM 仍负责推理；只用 vLLM 的 Ray Executor 放置 rank 时，则不需要 Serve。

### 2. 集群启动与 KubeRay 对象

`ray.init()` 可以启动本地 Ray；多节点时先用 VM Cluster Launcher、KubeRay 或手动启动 Head 和 Worker，再让程序连接集群。Launcher 负责建集群；Ray Autoscaler 看的是应用尚未满足的逻辑资源需求，按配置增减 Worker，既不是 Job 提交器，也不负责替程序调节并发。

KubeRay 是 Kubernetes Operator。它管理的是 Kubernetes 对象；Ray 的 Task、Actor 和 placement group 仍由 Ray 管理。

| KubeRay 对象 | 声明什么 | 控制器管理什么 |
|---|---|---|
| RayCluster | `headGroupSpec`、`workerGroupSpecs`、Pod 模板与副本数 | 调和 head／worker Pod 和相关 Service |
| RayJob | `entrypoint`；`rayClusterSpec` 或指向已有集群的 `clusterSelector` | 在目标 Ray 集群提交一次作业并跟踪状态 |
| RayService | `rayClusterConfig`、`serveConfigV2` | 管理 RayCluster、部署 Ray Serve 应用和服务入口 |

Table: KubeRay 的三种声明对象

### 3. 服务副本、Worker Pod 与节点扩容

Ray Serve 用 deployment 描述服务及其副本；副本由 Ray Actor 承载，不是 Kubernetes Deployment 的 Pod 副本。若副本要两张 GPU，Ray 只能使用已经落位、已经加入 Ray 集群的 Worker Pod 报出的资源。Kubernetes 先按 Pod 的资源请求把 Pod 放到物理节点，Ray 再按自己的资源请求把 Actor 放到 Ray 节点。它们不会替对方做决定。

```mermaid
%% 图：推理负载如何从 Serve 副本传到 Ray Worker Pod 与 Kubernetes 节点
flowchart TB
    S["<b>Ray Serve autoscaler</b><br/>增加 Actor 副本"]
    R["<b>Ray autoscaler</b><br/>缺逻辑资源时增加 Worker"]
    K["<b>KubeRay Controller</b><br/>调和新增 Worker Pod"]
    Q["<b>kube-scheduler</b><br/>为 Worker Pod 选节点"]
    N["<b>节点扩容器（如已部署）</b><br/>为放不下的 Pod 补容量"]
    W["<b>Worker Pod 加入 Ray 集群</b><br/>上报逻辑资源"]
    S --> R --> K --> Q
    Q -- "放得下" --> W
    Q -- "放不下" --> N
    N -- "新节点可用后重试" --> Q
    W --> A["Ray 放置等待资源的 Actor"]
```

**说明**：

- 对训练，扩容需求可以直接来自一个放不下的 placement group，不需要 Ray Serve。对推理，Serve 先根据在途请求调整目标副本数，未满足的 Actor 资源请求才可能触发 Ray Worker 层扩容。
- 启用 KubeRay 的 [`enableInTreeAutoscaling`](https://github.com/ray-project/kuberay/blob/v1.7.0/ray-operator/apis/ray/v1/raycluster_types.go) 后，Ray autoscaler 可以在 Worker Group 的最小和最大副本数之间申请容量，Operator 再调和 Pod。若 Worker Pod 已经 Pending，就查 Kubernetes 的调度事件和节点池；还没申请到 Worker Pod，先查 Ray 的资源需求与 Worker Group 上限。

## 八、本文小结

- 需要在一个程序内调度不同资源要求的函数与常驻状态时，再考虑 Ray。只需启动同构训练 rank 或排一批独立作业时，先用已有工具。
- Task 是一次执行；Actor 是驻留在 Worker 进程里的有状态对象。ObjectRef 指向结果，不要求字节先经过 Driver。
- 全局有足够 GPU，不表示每个 bundle 都能放下。placement group 预留资源，应用自己负责进程初始化、通信和恢复。
- Kubernetes 放 Pod，Ray 放 Actor；Serve 的副本目标、Ray 的 Worker 目标和节点池的容量分别由不同控制循环处理。

## 九、自测

1. 任务只是在八个固定 rank 上跑同一个 PyTorch 脚本，已有办法申请八张卡。这件事本身是否需要 Ray？

   <details markdown="1"><summary>答案</summary>

   不需要。用 `torchrun` 启动进程组即可；没有要另外分派的动态 Task，也没有要在运行时单独组织的 Actor。

   </details>

2. 两台 Ray 节点各有一张空卡，CPU 充足。两个 bundle 各要一张卡，`STRICT_PACK` 和 `STRICT_SPREAD` 哪个能就绪？

   <details markdown="1"><summary>答案</summary>

   只有 `STRICT_SPREAD`。它要求两个 bundle 分居不同节点；`STRICT_PACK` 要求一台节点有两张空卡。

   </details>

3. 一个训练 Actor 崩溃，Ray 已把它重建。重启后上个训练步的优化器状态还在吗？

   <details markdown="1"><summary>答案</summary>

   不在重建的进程里。构造函数重新执行，优化器状态需要从 checkpoint 恢复。

   </details>

4. Ray 要增加 GPU Worker，KubeRay 已建出 Pod。Pod 的事件是 `Insufficient nvidia.com/gpu`。此时先查 Ray 的 Actor 配置还是 Kubernetes 的调度事件？

   <details markdown="1"><summary>答案</summary>

   先查 Kubernetes 节点的 GPU 容量、已分配请求和 Pod 的放置约束。Pod 尚未加入 Ray，修改 Actor 的放置策略不会给该 Pod 增加可用节点。

   </details>

[^q0]: 当程序需要在运行中派发不同资源要求的 Task、复用有状态 Actor，或跨节点传递这些调用的结果时，可以用 Ray。只有固定 rank 或独立作业时，`torchrun` 或集群作业系统通常已足够。详见[第二章](#二ray-的定位与选型)。
[^q1]: Task 把函数交给 Worker；Actor 把模型等状态留在同一个 Worker 进程。提交返回 ObjectRef；把引用作为下一个调用的顶层参数，消费者就能在依赖就绪后取值，不必由 Driver 中转。详见[第三章](#三编程模型)。
[^q2]: 逐个启动时，第一个 Actor 可以先占一张卡再等另一个。Placement group 把若干 bundle 作为一个预留请求，只有整组满足才完成预留；Actor 启动与通信另由应用协调。详见[第五章](#五资源调度)。
[^q3]: Serve 要加的是 Actor 副本。Ray 没有足够逻辑资源时，可由 Ray autoscaler 请求更多 Worker，由 KubeRay 生成 Pod；Pod 如果又放不下，才由配置好的节点扩容器补节点。详见[第七章](#七生态与部署)。
