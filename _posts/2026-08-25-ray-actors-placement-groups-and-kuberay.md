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

一台机器上还有一张空卡，另一台也有一张。两个 Worker 可以各拿一张卡，但如果训练要求它们同机，就得继续等。换成 Kubernetes 上的 Ray，还要多查一层：这两张卡是在集群的节点上空着，还是已经交给了 Ray 的两个 Worker Pod？

> **Ray 怎样运行函数与有状态的进程、把结果交给下一个进程？[^q0] 为什么逐个启动两个 Actor 与先预留两张卡再启动，不是同一件事？[^q1] 在 Kubernetes 上，多一个推理副本为什么有时需要多一个 Pod，甚至多一个节点？[^q2]**

Ray 源码以 [ray-2.55.0](https://github.com/ray-project/ray/tree/ray-2.55.0) 为准，KubeRay API 以 [v1.7.0](https://github.com/ray-project/kuberay/tree/v1.7.0) 为准。vLLM 与 verl 只用来对照它们怎样使用这些接口。

| 章 | 主题 | 用在哪里 |
|---|---|---|
| 二 | Task、Actor 与 ObjectRef | 函数调用、常驻 Worker、大结果的传递 |
| 三 | Driver、GCS、raylet 与对象存储 | 从提交调用到实际运行；进程丢失后的恢复边界 |
| 四 | 资源账本与 placement group | 把 vLLM 的 rank 或 verl 的 Worker 放到卡上 |
| 五 | KubeRay 与两层调度 | 训练作业、常驻服务与扩容 |
| 六、七 | 本文小结、自测 | — |

Table: 本文的章节安排

## 二、Task、Actor 与 ObjectRef

一次计算要读一批 token 并统计长度，函数结束后没有要留的状态，适合写成 Task（任务）。加载模型是另一回事：下一批请求还要用同一份模型，模型不应随每次调用重新初始化。Actor 是一个常驻 Worker 进程中的对象，构造函数建立状态，后续方法调用回到同一个进程。普通同步 Actor 默认串行执行方法；配置了异步或并发的 Actor 不适用这一点。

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
lengths_ref = lengths.remote([[10, 20], [30]])
total_ref = counter.add.remote(lengths_ref)
assert ray.get(total_ref) == 3
ray.shutdown()
```

- `Counter.remote()` 返回 Actor handle（句柄），用来向一个确定的 Actor 发方法调用；`lengths.remote()` 返回 ObjectRef（对象引用），指向一次调用的结果，不是结果本身。
- 顶层参数传 `lengths_ref`，Ray 在调用 `add` 前取到结果，方法收到的是 `[2, 1]`。把引用嵌到列表等容器里时，不会按顶层参数规则自动解引用。
- Driver 只在最后用 `ray.get` 等总数。若先在 Driver 上 `ray.get(lengths_ref)` 再交给 Actor，Driver 要先等结果，并可能多走一段数据传输。已经在 Driver 里的大对象，反复交给多个调用时可以先用 `ray.put` 得到一个引用。

## 三、Driver、GCS、raylet 与对象存储

Driver 是提交 Ray 调用的进程。每个 Ray 节点上有 raylet，管理节点的 Worker 进程和任务所需的本地资源。Head 节点还运行 GCS（Global Control Service，全局控制服务），维护集群级元数据，包括节点、Actor 和 placement group 的状态。Head 也可以运行计算，不是每次调用都要转经的代理。

```mermaid
%% 图：一次 Task 的结果交给另一节点上的 Actor
flowchart TB
    D["Driver<br/>提交 lengths 与 Counter.add"]
    G["Head 上的 GCS<br/>节点、Actor 与 placement group 元数据"]
    subgraph N1["Ray 节点一"]
        R1["raylet<br/>管理 Worker 与本地资源"]
        T["Task Worker<br/>执行 lengths"]
        O1["对象存储<br/>发布 lengths 的大结果"]
    end
    subgraph N2["Ray 节点二"]
        R2["raylet<br/>管理 Worker 与本地资源"]
        O2["对象存储<br/>取到结果的本地副本"]
        A["Counter Actor<br/>结果就绪后执行 add"]
    end
    D -. "集群元数据" .-> G
    D --> R1
    R1 --> T
    D -. "方法调用与 ObjectRef" .-> A
    T --> O1
    O1 == "跨节点拉取对象" ==> O2
    R2 -. "管理" .-> A
    O2 --> A
```

**说明**：

- 取 Task 的 Worker 时要找到资源和依赖都合适的节点；已经创建的 Actor 不会因为每次调用时另一节点更空就迁过去。这个例子把结果画在对象存储里以说明大结果的路径，实际的短列表可能随回复内联传输。
- Object store（对象存储）是**每节点**的共享存储。对象不可变；大结果可以在生产节点存一份，等远端消费者用到时再传输。同节点的 NumPy 数组可以零拷贝地读取共享内存；不能由此推出跨节点零拷贝，更不是 GPU 间的 NCCL 通道。
- 进程持有 ObjectRef，不表示它持有一份字节。Owner（所有者）维护引用及生命周期；对象从一个节点消失，有副本时可从副本取回，符合条件的 Task 结果也可重算。只有 owner 管的引用而没有可用的字节或可重放的来源时，引用本身不能恢复对象。

### 1. 进程重新启动不等于训练继续

| 故障 | Ray 能做的事 | 作业还要做的事 |
|---|---|---|
| 普通 Task 的 Worker 进程异常退出 | 根据 `max_retries` 重新执行；应用抛出的异常是否重试另由 `retry_exceptions` 决定 | 有外部写入的 Task 要防止重复执行造成重复写入 |
| Actor 进程退出 | 配置 `max_restarts` 后可以重建 Actor、重跑构造函数；方法重试另看 `max_task_retries` | 从 checkpoint 恢复模型与业务状态；一次方法可能已经写了外部状态、但结果没返回 |
| 一个 GPU rank 丢失 | Ray 能报告 Actor 故障，也能重新安排资源 | 分布式训练或推理要重建进程组；重新拿到一张卡不会恢复 collective 或当前训练步 |

Table: Ray 的故障恢复与应用状态的边界

## 四、资源账本与 Placement Group

`num_cpus=1`、`num_gpus=1` 是 Ray 调度器账上的逻辑资源请求。CPU 请求不是绑核或强制限流；GPU Worker 通常靠 Ray 设置的 `CUDA_VISIBLE_DEVICES` 找到分给它的设备。Ray 允许声明小数 GPU，但共享一张卡不等于隔离显存。调度器不会因为进程显存用完而替另一个 Worker 留出空间。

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

### 1. vLLM：Placement Group 放 rank，MessageQueue 发指令

vLLM v0.27.1 的 [`RayExecutorV2._init_executor`](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/v1/executor/ray_executor_v2.py) 先取得 placement group，再把每个 rank 的 `RayWorkerProc` Actor 绑定到指定 bundle。启动阶段用 Ray 建进程、查设备、初始化 Worker；后续执行指令走 vLLM 的 MessageQueue，张量并行的 collective 在 Worker 间执行。Ray 调度的是这些进程放在哪，不替 vLLM 的 Scheduler 选本轮有哪些请求。

### 2. verl：资源池放 Worker，Worker 组分发调用

verl v0.9.0 的 [`RayResourcePool.get_placement_groups`](https://github.com/volcengine/verl/blob/v0.9.0/verl/single_controller/ray/base.py) 用每个节点的进程数构造一组 placement group。例如配置 `[2, 2]` 时有两个组，每组两个单卡 bundle；默认对**组内**使用 `STRICT_PACK`，不是对两个组使用 `STRICT_SPREAD`。RayWorkerGroup 则持有一组 Actor 句柄，将控制器的组调用分发到各 rank，等结果或返回引用。

共置（colocate）不是给同一个 bundle 再分配一张卡。verl 可以把多个角色放进同一个 Worker 进程；同卡可见性由启动与放置确定，训练状态、推理权重和 KV cache 怎样轮流使用显存，由框架的换手协议决定。placement group 不负责搬权重或腾显存。

## 五、KubeRay 与两层调度

KubeRay 是 Kubernetes Operator。它管理的是 Kubernetes 对象；Ray 的 Task、Actor 和 placement group 仍由 Ray 管理。

| KubeRay 对象 | 声明什么 | 控制器管理什么 |
|---|---|---|
| RayCluster | `headGroupSpec`、`workerGroupSpecs`、Pod 模板与副本数 | 调和 head／worker Pod 和相关 Service |
| RayJob | `entrypoint`；`rayClusterSpec` 或指向已有集群的 `clusterSelector` | 在目标 Ray 集群提交一次作业并跟踪状态 |
| RayService | `rayClusterConfig`、`serveConfigV2` | 管理 RayCluster、部署 Ray Serve 应用和服务入口 |

Table: KubeRay 的三种声明对象

Ray Serve 用 deployment 描述服务及其副本；副本由 Ray Actor 承载，不是 Kubernetes Deployment 的 Pod 副本。若副本要两张 GPU，Ray 只能使用已经落位、已经加入 Ray 集群的 Worker Pod 报出的资源。Kubernetes 先按 Pod 的资源请求把 Pod 放到物理节点，Ray 再按自己的资源请求把 Actor 放到 Ray 节点。它们不会替对方做决定。

```mermaid
%% 图：推理负载如何从 Serve 副本传到 Ray Worker Pod 与 Kubernetes 节点
flowchart TB
    S["Ray Serve autoscaler<br/>目标：增加 Actor 副本"]
    R["Ray autoscaler<br/>Actor 或 bundle 缺资源，要求增加 Worker"]
    K["KubeRay 控制器<br/>调和新增 Worker Pod"]
    Q["kube-scheduler<br/>为 Worker Pod 选节点"]
    N["节点扩容器（如已部署）<br/>为放不下的 Pod 补容量"]
    W["Worker Pod 加入 Ray 集群<br/>上报逻辑资源"]
    S --> R --> K --> Q
    Q -- "放得下" --> W
    Q -- "放不下" --> N
    N -- "新节点可用后重试" --> Q
    W --> A["Ray 放置等待资源的 Actor"]
```

**说明**：

- 对训练，扩容需求可以直接来自一个放不下的 placement group，不需要 Ray Serve。对推理，Serve 先根据在途请求调整目标副本数，未满足的 Actor 资源请求才可能触发 Ray Worker 层扩容。
- 启用 KubeRay 的 [`enableInTreeAutoscaling`](https://github.com/ray-project/kuberay/blob/v1.7.0/ray-operator/apis/ray/v1/raycluster_types.go) 后，Ray autoscaler 可以在 Worker Group 的最小和最大副本数之间申请容量，Operator 再调和 Pod。若 Worker Pod 已经 Pending，就查 Kubernetes 的调度事件和节点池；还没申请到 Worker Pod，先查 Ray 的资源需求与 Worker Group 上限。

## 六、本文小结

- Task 是一次执行；Actor 是持有状态的进程。ObjectRef 指向结果，不要求结果先经过 Driver。
- 全局有足够 GPU，不表示每个 bundle 都能放下。placement group 预留资源，应用自己负责进程初始化、通信和恢复。
- Kubernetes 放 Pod，Ray 放 Actor；Serve 的副本目标、Ray 的 Worker 目标和节点池的容量分别由不同控制循环处理。

## 七、自测

1. 两台 Ray 节点各有一张空卡，CPU 充足。两个 bundle 各要一张卡，`STRICT_PACK` 和 `STRICT_SPREAD` 哪个能就绪？

   <details markdown="1"><summary>答案</summary>

   只有 `STRICT_SPREAD`。它要求两个 bundle 分居不同节点；`STRICT_PACK` 要求一台节点有两张空卡。

   </details>

2. 一个训练 Actor 崩溃，Ray 已把它重建。重启后上个训练步的优化器状态还在吗？

   <details markdown="1"><summary>答案</summary>

   不在重建的进程里。构造函数重新执行，优化器状态需要从 checkpoint 恢复。

   </details>

3. Ray 要增加 GPU Worker，KubeRay 已建出 Pod。Pod 的事件是 `Insufficient nvidia.com/gpu`。此时先查 Ray 的 Actor 配置还是 Kubernetes 的调度事件？

   <details markdown="1"><summary>答案</summary>

   先查 Kubernetes 节点的 GPU 容量、已分配请求和 Pod 的放置约束。Pod 尚未加入 Ray，修改 Actor 的放置策略不会给该 Pod 增加可用节点。

   </details>

[^q0]: Task 把无常驻状态的函数放到 Worker 上执行；Actor 把模型等状态留在一个进程里。提交返回 ObjectRef 后，把它作为下一个调用的顶层参数，消费者可以等到结果后直接取数据，不必由 Driver 中转。
[^q1]: 逐个启动时，第一个 Actor 可以先占一张卡再等另一个。Placement group 把若干 bundle 作为一个预留请求，只有整组满足才完成预留；Actor 启动与通信另由应用协调。
[^q2]: Serve 要加的是 Actor 副本。Ray 没有足够逻辑资源时，可由 Ray autoscaler 请求更多 Worker，由 KubeRay 生成 Pod；Pod 如果又放不下，才由配置好的节点扩容器补节点。
