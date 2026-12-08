---
layout: post
series: ai-platform-engineering
title: "AI 平台工程（00·中）：Kubernetes 的扩展点——控制器、调度器与 kubelet"
subtitle: "Kubernetes Extension Points: Controllers, the Scheduler and the Kubelet"
tags: [Kubernetes, MLOps, AI-Infra]
catalog: true
date: 2026-09-14 12:00:00
---

[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)讲了原生对象怎么用。本系列后面的组件，Kubeflow Trainer、Kueue、Volcano、HAMi、GPU Operator、Multus，都不改 Kubernetes 的代码，而是挂在它留出来的**扩展点**上。本文先讲一个 Pod 从提交到运行经过哪些组件，再沿着这条路，逐个讲每一站的扩展点是什么、怎么工作、本系列的哪个组件用了它。Pod 停在某一站时怎么查，见[《Kubernetes 常规排障》](/kubernetes-troubleshooting-where-a-pod-stops.html)。

> **一个 Pod 从 `kubectl apply` 到容器跑起来，要经过哪几个组件，各写了 Pod 的哪些字段？[^q0] 这条路上有哪些扩展点，本系列的组件各挂在哪一处？[^q1]**

源码以 Kubernetes v1.37.0 为准；例子里的组件版本与总纲一致：Kubeflow Trainer v2.3.0、Kueue v0.19.4、HAMi v2.10.0、NVIDIA GPU Operator v26.7.0、KServe v0.20.0。

## 一、总览

本文按一个 Pod 经过的组件排序：先把整条路讲清楚（第二章），再从 API server 到节点逐站讲扩展点。每一章的结构相同：这个扩展点是什么、它读写哪些对象、本系列的哪些组件用了它。

| 章 | 组件 | 扩展点 | 本系列的例子 |
|---|---|---|---|
| 二 | 全程 | 一个 Pod 经过的组件与字段<br/>绑定（Binding） | `ranks` Job 的一个 Pod |
| 三 | API server + 常驻进程 | CRD<br/>Controller（informer、工作队列、Reconcile）<br/>Operator 模式 | Kubeflow Trainer 的 `TrainJob`<br/>GPU Operator、Kueue、KServe |
| 四 | API server | 准入链<br/>mutating / validating webhook<br/>CEL 准入策略 | Kueue 挂起作业<br/>HAMi 改调度器 |
| 五 | 调度器 | 调度框架的插件<br/>第二调度器（`schedulerName`）<br/>调度前排队（`suspend`、调度门） | DynamicResources、Volcano、Kueue |
| 六 | kubelet | 扩展资源<br/>device plugin<br/>DRA | NVIDIA device plugin、DRA 驱动 |
| 七 | kubelet → containerd | CRI、RuntimeClass、CDI<br/>CNI、CSI | Container Toolkit、Multus、CSI 驱动 |
| 八 | 每台节点 | DaemonSet<br/>节点标签与污点 | GPU Operator 的节点组件 |
| 九 | 回顾 | 一个 TrainJob 的对象交接<br/>扩展点总表<br/>什么时候不该自己写扩展 | — |
| 十 | 本文小结 | — | — |
| 十一 | 自测 | 6 道题 | — |

Table: 本文的章节安排

## 二、一个 Pod 从提交到运行

### 1. 五个组件依次接手

用[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)里的 `ranks` Job 为例：提交 Job 之后，到编号 0 的容器跑起来，中间有五个组件依次接手。它们彼此不直接调用，都只读写 API server 里的对象：

![一个 Pod 从提交到运行：五个组件依次读写 API server](/img/in-post/kubernetes-extension-points-pod-journey.svg)

1. **kubectl 提交 Job。**API server 依次做认证、鉴权、准入和 schema 校验，把 Job 存进 etcd。
2. **Job Controller 建 Pod。**它经 watch 看到新 Job，按 `template` 和编号创建 Pod `ranks-0-x2v9q`。这个创建请求同样经过准入；存下的 Pod 里 `spec.nodeName` 是空的。
3. **kube-scheduler 选节点并绑定。**它 watch 的是 `nodeName` 为空、`schedulerName` 指向自己的 Pod。调度周期里逐个节点过滤、打分，选中 `node-1`；绑定周期里向 API server 提交一个 Binding 对象，API server 据此写入 `nodeName`。
4. **node-1 的 kubelet 建容器。**它 watch 的是 `nodeName` 等于本机的 Pod。看到 `ranks-0-x2v9q` 后，它准备卷和设备，再通过 CRI 让 containerd 建沙箱（这时调 CNI 配网络）、拉镜像、建容器、启动容器。
5. **kubelet 回写状态。**`podIP`、`phase`、各个 condition 写回 Pod 的 `status`；之后它持续跑 probe，状态有变就再写。

每一步写进 API server 的变化，经 watch 触发下一步。整条路上没有一个"总指挥"：任何一个组件停了，Pod 就停在它那一站，重启后接着往下走。

### 2. 绑定：调度器写的 Binding 对象

调度器不直接改 Pod 的 `spec`，而是向 Pod 的 `binding` 子资源提交一个 Binding 对象，由 API server 改写 Pod：

![绑定：调度器提交的 Binding 对象，与 API server 改写前后的 Pod](/img/in-post/kubernetes-extension-points-binding.svg)

**说明**：

- **API server 在一次原子更新里检查并改写 Pod。**[`setPodNodeAndMetadata`](https://github.com/kubernetes/kubernetes/blob/v1.37.0/pkg/registry/core/pod/storage/storage.go) 依次检查：Pod 没在删除、`nodeName` 还是空的、`schedulingGates` 为空；都满足才写入 `nodeName`，并把 `PodScheduled` 设为 True。
- **`nodeName` 写一次就不能改。**一个 Pod 一旦绑定，只能删了重建，不能"迁移"到别的节点。两个调度器先后绑定同一个 Pod，后到的会被拒绝。
- **调度门挡在绑定之前。**`spec.schedulingGates` 不为空的 Pod 不会进入调度队列，也不能被绑定。Kueue 管理单独的 Pod 时，就是在 Pod 创建时加上调度门 `kueue.x-k8s.io/admission`，配额够了再去掉（第五章）。
- **"已绑定"等于"`nodeName` 已写入"。**后面讲 Volcano、Kueue 时说"Pod 还没绑定"，就是停在第 3 步之前。

### 3. Pod 上与扩展点相关的字段

一个 Pod 在这条路上被几个组件读写。本系列的扩展组件，大多也是通过读写 Pod 或作业的某几个字段来起作用的：

| 字段 | 谁写 | 谁读 | 本系列里的用法 |
|---|---|---|---|
| 作业的 `spec.suspend` | Kueue 的 webhook 和控制器 | 作业自己的控制器 | 挂起期间不建 Pod（第四、五章） |
| `spec.schedulingGates` | Kueue（管理单独的 Pod 时） | 调度器的 PreEnqueue；Binding 检查 | 配额够之前不进调度队列 |
| `spec.schedulerName` | 用户，或 HAMi 的 webhook | 各个调度器：只处理指向自己的 Pod | Volcano、HAMi 换调度器（第五章） |
| `spec.containers[].resources.limits` | 用户 | 调度器按扩展资源做减法；kubelet 分配设备 | `nvidia.com/gpu: 8`（第六章） |
| `spec.resourceClaims` | 用户或控制器 | 调度器的 DynamicResources；kubelet 准备设备 | DRA 按属性选卡（第六章） |
| `spec.nodeName` | API server（按调度器的 Binding） | 节点上的 kubelet | 绑定 |
| `spec.runtimeClassName` | 用户 | kubelet → containerd | 选 NVIDIA 容器运行时（第七章） |
| `metadata.annotations` 里的网络声明 | 用户 | Multus（CNI） | 接第二张 RDMA 网卡（第七章） |
| `status.*` | kubelet | Service、控制器、用户 | phase、conditions、podIP |

Table: Pod 上与扩展点相关的字段

### 4. 小结

- 一个 Pod 依次经过 API server、控制器、调度器、kubelet、containerd，每一步都是 watch 对象、做决定、写回对象。
- 调度器通过 Binding 写入 `nodeName`；API server 检查调度门和 `nodeName`，原子地完成绑定。
- 扩展组件大多通过 `suspend`、`schedulingGates`、`schedulerName`、资源请求、`runtimeClassName` 这些字段接入。

## 三、API 扩展：CRD、Controller 与 Operator

### 1. 为什么需要新的对象类型

API server 认识的对象种类是一组固定的内置类型。一个 4 节点、每节点 8 卡、用 `torchrun` 启动的训练作业，用 Indexed Job 只能描述"一组相同的编号 Pod"，rank、`MASTER_ADDR`、`WORLD_SIZE` 都要靠每个团队自己写模板和脚本。新增一种对象，需要两样东西：

1. 让 API server 认识它：能存、能校验、`kubectl get` 能列出来。CRD（CustomResourceDefinition，自定义资源定义）做这一样。
2. 让某个程序看到它就去干活：Controller 做这一样，它不停比对对象里写的期望和集群的实际状态，差什么补什么。

**例子**：装好 Kubeflow Trainer 之后，`kubectl get trainjobs` 就能用了。提交一个 `TrainJob`：

```yaml title="一个 TrainJob：4 个节点的 torchrun 作业"
apiVersion: trainer.kubeflow.org/v1alpha1
kind: TrainJob
metadata:
  name: llama-sft
  namespace: default
spec:
  runtimeRef:
    name: torch-distributed   # 一个 ClusterTrainingRuntime，里面是 torchrun 的模板
  trainer:
    numNodes: 4
    resourcesPerNode:
      limits:
        nvidia.com/gpu: 8
```

Trainer Controller 创建 JobSet；JobSet Controller 为各组副本创建 Job；Job Controller 再创建 Pod，模板中已填好 `torchrun` 所需的节点数与主节点地址。之后每个 Pod 走第二章的那条路。

### 2. CRD：让 API server 多认识一种对象

CRD 本身也是一个对象。Trainer 的 `trainjobs.trainer.kubeflow.org` 去掉 6000 多行的字段说明，骨架是这样：

```yaml title="TrainJob 的 CRD 骨架（省略 schema 正文）"
apiVersion: apiextensions.k8s.io/v1
kind: CustomResourceDefinition
metadata:
  name: trainjobs.trainer.kubeflow.org
spec:
  group: trainer.kubeflow.org      # API 组
  names:
    kind: TrainJob
    plural: trainjobs              # URL 里用的名字
  scope: Namespaced
  versions:
  - name: v1alpha1
    served: true                   # API server 对外提供这个版本
    storage: true                  # etcd 里按这个版本存
    schema:
      openAPIV3Schema:
        type: object
        properties:
          spec:
            type: object
            properties:
              trainer:
                type: object
                properties:
                  numNodes:
                    type: integer
    subresources:
      status: {}                   # status 单独更新，用户改 spec 不会覆盖它
```

示例只保留 `spec.trainer.numNodes`，不要用它替换官方 CRD。安装完整 CRD 后，API server 多出一组 URL（`/apis/trainer.kubeflow.org/v1alpha1/namespaces/<ns>/trainjobs`），按 schema 校验提交的对象，存进 etcd，`kubectl get` / `describe` / `delete` 都能用。

**说明**：API server 对 CRD 只做存和校验。只装 CRD、不跑控制器，提交的 `TrainJob` 会一直躺在 etcd 里，不会有任何 Pod 出现。

### 3. Controller：比对期望与实际，差什么补什么

Controller 通常作为常驻进程中的控制循环运行。它不直接从 etcd 读数据，而是在本地维护一份对象的缓存，再用一个只存键的工作队列决定下一个处理谁：

![控制器读写的数据结构：informer 缓存、工作队列与 Reconcile](/img/in-post/kubernetes-extension-points-controller-loop.svg)

**说明**：

- **缓存由 informer 维护。**Reflector 先 List 一次拿到全部 `TrainJob`，再 Watch 后续变化；每个变化进 RealFIFO，再落进本地缓存 `threadSafeMap`，键是"命名空间/名字"。
- **队列里只有键，没有对象。**同一个 `TrainJob` 连改三次，队列里也只有一个 `default/llama-sft`：键还在 `dirty` 集合里时，再加一次不会重复入队。
- **Reconcile 读的是当前全貌，不是事件。**它不关心"刚才改了哪个字段"，只比较"spec 要什么"和"集群里有什么"。这叫水平触发（level-triggered）：漏掉一个事件也没关系，下一次 Reconcile 会补上。
- **写操作都发给 API server。**创建 JobSet、更新 status 都走 API server；写进去的变化再经 Watch 回到缓存，触发下一轮 Reconcile，直到期望和实际一致。

Deployment、Job、DaemonSet 的 Controller 通常打包在 kube-controller-manager 里。Operator 也用同样的调和机制，但处理的是安装驱动、升级服务等领域运维任务。

### 4. Operator：用 Controller 自动化领域运维

**Operator 是一种实现模式，不是 Kubernetes 对象类型。** 看一个组件是不是按 Operator 模式工作，要看它是否监听并调和 API 对象，把安装、配置、升级、恢复等领域运维动作自动化；看名字里有没有 Operator、装没装 CRD，都不能单独下结论。比如 `ClusterPolicy` 是 CRD 定义的对象；NVIDIA GPU Operator 是按它调和驱动和设备插件的程序。Kubeflow Trainer 和 KServe 没有 Operator 后缀，也各有调和领域对象的 Controller；Kueue 在表里列出的是队列与准入的 Controller，重点是它具体调和什么。

| Operator | 它注册的对象 | 控制器做什么 | 在哪篇展开 |
|---|---|---|---|
| NVIDIA GPU Operator | `ClusterPolicy` | 在每台 GPU 节点上按顺序装驱动、Container Toolkit、device plugin、GFD、[DCGM Exporter](# "tip: DCGM 是 Data Center GPU Manager，NVIDIA 的 GPU 监控组件；DCGM Exporter 把利用率、显存、错误等指标暴露给 Prometheus。")，逐个验证 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| Kubeflow Trainer | `TrainJob`<br/>`TrainingRuntime` / `ClusterTrainingRuntime` | 按 runtime 模板把 `TrainJob` 翻成 JobSet，填好 `torchrun` 的参数 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| Kueue | `ClusterQueue` / `LocalQueue`<br/>`Workload` | 给每个作业建一个 `Workload`，配额够时放行 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| NVIDIA Network Operator | `NicClusterPolicy` | 在节点上装 [RDMA](# "tip: Remote Direct Memory Access，远程直接内存访问：网卡直接读写另一台机器的内存，不经过对方 CPU，多机训练的 NCCL 通信靠它。") 驱动、RDMA device plugin、[Multus](# "tip: 一个 CNI 插件：本身不配网络，而是依次调用几个别的 CNI 插件，让一个 Pod 有多张网卡。") | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| KServe | `LLMInferenceService` | 把一个模型服务翻成推理副本、Service 和路由 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |

Table: 本系列用到的 Operator

### 5. 小结

- CRD 让 API server 多认识一种对象，只负责存和校验。
- Controller 用 informer 缓存和只存键的工作队列驱动 Reconcile，把实际推向期望。
- 把安装、升级、恢复这些领域运维动作写进 Controller 的调和逻辑，就是 Operator 模式。

## 四、准入：在对象存进去之前改写或拒绝

### 1. 为什么控制器来不及

控制器在对象存进 etcd 之后才看到它。这时作业自己的控制器（Job Controller、Trainer）也看到了，已经开始建 Pod，平台的控制器再去挂起就晚了。要在写进去之前改写或拒绝，只能插在 API server 处理请求的路上，这就是准入（admission）：API server 在认证、鉴权之后、写 etcd 之前，先跑变更（mutating）阶段，可以改对象；再跑校验（validating）阶段，只能放行或拒绝。外部逻辑有两种接法：webhook，API server 调一个 HTTPS 服务；准入策略，用 [CEL](# "tip: Common Expression Language，一种只能求值、不能循环的小型表达式语言，K8s 用它写校验规则和选择条件。") 表达式写规则，在 API server 进程里直接求值。

**例子**：Kueue 装好后，提交一个带 `kueue.x-k8s.io/queue-name: team-a` 标签的 `TrainJob`。Kueue 的 mutating webhook 在它写进 etcd 之前把 `spec.suspend` 改成 `true`。Trainer 的控制器看到 suspend，不建 JobSet；Kueue 等队列 `team-a` 的配额够了，再把 `suspend` 改回 `false`，作业这才真正开始。

### 2. 一个写请求在 API server 里经过的几步

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：一个写请求在 API server 里的处理顺序，以及两类准入扩展点的位置
flowchart TB
    R["<b>写请求</b><br/>• kubectl apply 一个 TrainJob"] --> AU["<b>认证与鉴权</b><br/>• 你是谁、有没有权限建这种对象"]
    AU --> M["<b>变更准入（mutating）</b><br/>• 内置插件，如补默认的 ServiceAccount<br/>• MutatingAdmissionPolicy（CEL）<br/>• mutating webhook：Kueue 改 suspend、HAMi 改 schedulerName"]
    M --> SC["<b>schema 校验</b><br/>• 按内置类型或 CRD 的 schema 检查字段"]
    SC --> V["<b>校验准入（validating）</b><br/>• 内置插件，如 ResourceQuota<br/>• ValidatingAdmissionPolicy（CEL）<br/>• validating webhook：只能放行或拒绝"]
    V --> E["<b>写进 etcd</b><br/>• 之后控制器经 watch 看到它"]
    classDef ext fill:#fff8e1,stroke:#f9a825;
    class M,V ext;
```

**说明**：

- **先改后验。**所有改写在前，校验在后，所以校验看到的是改写完的对象。同一个对象可能被几个 mutating webhook 依次改写。
- **webhook 是 API server 主动调用的。**平台组件要把自己注册成一个 `MutatingWebhookConfiguration` 或 `ValidatingWebhookConfiguration` 对象，写明拦哪些资源的哪些操作（`rules`）、调哪个 Service（`clientConfig`）、调不通时怎么办（`failurePolicy`）。
- **准入策略不需要额外服务。**规则用 CEL 写在 `ValidatingAdmissionPolicy` / `MutatingAdmissionPolicy` 里，在 API server 进程里求值。MutatingAdmissionPolicy 从 v1.36 起 GA。

### 3. 本系列里的两个 webhook

**Kueue：先挂起，再放行。**Kueue 为它管的每种作业类型（Job、JobSet、`TrainJob`、`RayJob` 等）注册一个 mutating webhook。对象带着队列标签提交时，webhook 把 `suspend` 设成 `true`；控制器看到 suspend 就不建 Pod。这样排队期间集群里没有 Pod，也就不占卡。细节在[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。

**HAMi：改调度器，顺带把关。**HAMi 的 webhook 拦的是 Pod。Pod 申请了 HAMi 管的资源（如 `nvidia.com/gpumem`，按显存申请的一份 GPU）时，webhook 做三件事：

1. 把 `spec.schedulerName` 改成 HAMi 自己的调度器，让这个 Pod 由 HAMi 来调；
2. 容器是特权容器时直接拒绝：特权容器能看到整张卡，会绕过切分；
3. 超出命名空间的 ResourceQuota 时拒绝。

一个 webhook 里既改又拦是可以的：mutating webhook 除了返回改写，也可以直接拒绝请求。细节在[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)。

### 4. 小结

- 准入在写 etcd 之前运行：先 mutating 改写，再 validating 放行或拒绝。
- 外部逻辑可以是 webhook（API server 调一个服务），也可以是 CEL 准入策略（进程内求值，少一个要运维的服务）。
- webhook 在每个匹配的写请求的关键路径上：`failurePolicy` 决定它调不通时是拒绝请求还是跳过检查。

## 五、调度器：调度框架、第二调度器与调度前排队

### 1. 默认调度器一次只调一个 Pod

kube-scheduler 的调度单元是一个 Pod。它从队列里取出一个 Pod，给它选一个节点，再取下一个，不知道几个 Pod 属于同一个作业。4 个 Pod 的训练作业遇到只剩 3 台节点有空卡时，会有 3 个 Pod 先绑定、占着卡等第 4 个。改变调度行为有三条路：

1. 在 kube-scheduler 里加插件：调度的每一步都是一个扩展点，插件可以在某一步否决、打分，或让 Pod 在绑定前等着；
2. 另起一个调度器：Pod 用 `spec.schedulerName` 指定由谁来调；
3. 在调度器前面排队：作业凑齐资源之前不建 Pod（`suspend`），或 Pod 建出来但带着调度门不进队列；放行以后仍由默认调度器放置。

**例子**：用 Volcano 时，作业的 4 个 Pod 都写 `schedulerName: volcano`，并通过注解 `scheduling.k8s.io/group-name` 属于同一个 PodGroup（`minMember: 4`）。Volcano 要满足 PodGroup 的成组条件才放行；Pod 的 API 绑定仍是逐个进行，不是一次原子事务。成组调度、队列和拓扑感知在[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)展开。

### 2. 调度框架：一个 Pod 经过的扩展点

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：kube-scheduler 调度一个 Pod 时经过的扩展点，以及本系列用到的插件挂在哪一步
flowchart TB
    Q["<b>调度队列</b><br/>• PreEnqueue：条件不满足就不进队列（SchedulingGates）<br/>• QueueSort：决定先调谁"]
    subgraph C1["调度周期：一次只处理一个 Pod"]
        PF["<b>PreFilter / Filter</b><br/>• 逐个节点判断放不放得下<br/>• NodeResourcesFit：nvidia.com/gpu 够不够<br/>• DynamicResources：DRA 的设备能不能分出来"]
        PO["<b>PostFilter</b><br/>• 没有节点放得下时才跑<br/>• DefaultPreemption：抢占低优先级 Pod"]
        SCO["<b>PreScore / Score</b><br/>• 给剩下的节点打分，取最高的"]
        RE["<b>Reserve / Permit</b><br/>• Reserve：在内存里先记下这次分配<br/>• Permit：放行、拒绝或让 Pod 等着"]
        PF --> SCO --> RE
        PF -.->|"全部否决"| PO
    end
    subgraph C2["绑定周期：可以和下一个 Pod 的调度并行"]
        BI["<b>PreBind / Bind / PostBind</b><br/>• DynamicResources 在 PreBind 写回 ResourceClaim<br/>• Bind：把 nodeName 写进 Pod"]
    end
    Q --> PF
    RE --> BI
    classDef ext fill:#fff8e1,stroke:#f9a825;
    class PF,RE,BI ext;
```

**说明**：

- **每一步都是一个接口。**插件实现某个接口，就在那一步被调用；内置的 `NodeResourcesFit`、`DynamicResources` 也是这样挂上去的。
- **Permit 是"一组一起上"的入口。**插件在 Permit 让 Pod 等着，达到成组条件才放行，超时则全部退回。v1.37 内置的 `GangScheduling` 插件就挂在 PreEnqueue 和 Permit 上，但它属于 Workload-Aware Scheduling，在 v1.37 是 Beta、默认关闭（`GenericWorkload` 特性门），生产集群仍靠下面两条路（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。
- **加插件要重新编译 kube-scheduler。**插件是 Go 代码，编进调度器的二进制；能调的只有已编进去的插件的开关和参数（`KubeSchedulerConfiguration`）。

### 3. 三条路的对比

| 做法 | 改了什么 | 本系列的例子 | 代价 |
|---|---|---|---|
| 调度器插件 | kube-scheduler 的二进制和配置 | `DynamicResources`（DRA）<br/>`GangScheduling`（v1.37 Beta） | 要自己编译、随 K8s 版本升级 |
| 第二调度器 | Pod 的 `schedulerName` | Volcano<br/>HAMi 的调度器 | 和默认调度器争同一批节点 |
| 调度前排队 | 作业的 `suspend`，或 Pod 的 `schedulingGates` | Kueue | 放行之后仍可能放不下（碎片、污点） |

Table: 改变调度行为的三条路

**两个调度器各记一本账。**默认调度器和 Volcano 各自维护一份"哪台节点还剩多少"，彼此看不到对方刚做的决定。两边同时把最后一张卡分出去时，后到的 Pod 会在 kubelet 那里被拒绝。常见做法是把 GPU 节点整体交给一个调度器，或者只用一个调度器加插件。

### 4. 小结

- 调度框架把调度拆成队列、调度周期、绑定周期，每一步都是插件接口；Permit 是让一组 Pod 等齐的入口。
- `schedulerName` 让 Pod 换一个调度器；两个调度器各记一本账，最好不要共用同一批节点。
- `suspend` 和调度门让 Pod 在调度之前排队，但放行后能不能放下仍由调度器决定。

## 六、设备资源：扩展资源、device plugin 与 DRA

### 1. 调度器只认节点状态里写着的资源

节点的 `status.capacity` / `allocatable` 里只有 kubelet 自己数得出来的资源：CPU、内存、本地临时存储、大页。其他资源只能作为"扩展资源"出现，也就是一个名字加一个整数，必须有人写进去。没人写，这一项就不存在，调度器按 0 处理，Pod 写了 `nvidia.com/gpu: 8` 也只会得到 `Insufficient nvidia.com/gpu`。写进去的办法有三种，一种比一种多做一些事：

1. 直接改节点状态：往 `status.capacity` 里加一项 `example.com/foo: 4`。调度器会按它做减法，但 kubelet 不知道"4 个"分别是哪几个，也不会把任何东西放进容器；
2. device plugin：一个跑在节点上的插件向 kubelet 报告有哪些设备、是否健康，kubelet 替它上报数量、按设备 ID 分配，并在建容器时问插件这几个设备怎么放进容器；
3. DRA（Dynamic Resource Allocation，动态资源分配）：插件把每个设备的属性（型号、显存）发布成 API 对象，Pod 按条件申请，调度器自己挑设备。

**例子**：NVIDIA 的 device plugin 跑起来后，`kubectl describe node` 里出现 `nvidia.com/gpu: 8`；Pod 被调度到这台节点，kubelet 挑出 8 张卡的 ID，交给插件，插件回一条注入指令，容器里就有了这 8 张卡。

### 2. 三种写法的对比

| | 改节点状态 | device plugin | DRA |
|---|---|---|---|
| 谁上报 | 任何有权限的客户端 | 插件经 kubelet | 插件直接发布 `ResourceSlice` |
| 调度器看到什么 | 一个整数 | 一个整数 | 每个设备的属性和容量 |
| 谁决定分哪个设备 | 没人 | kubelet，在节点上 | 调度器，结果写进 `ResourceClaim` |
| 设备怎么进容器 | 不进 | 插件的 `Allocate` 返回注入指令 | 插件返回 CDI 设备名（第七章） |
| 本系列用在哪 | 不用 | GPU、RDMA 网卡、HAMi 的显存份额 | 按显存选卡、NVLink 域约束 |

Table: 扩展资源的三种写法

device plugin 和 kubelet 之间是一个 gRPC 接口：插件启动后调 kubelet 的 `Register`，之后 kubelet 调插件的 `ListAndWatch` 拿设备列表、调 `Allocate` 拿注入指令。DRA 的四个对象（`DeviceClass`、`ResourceSlice`、`ResourceClaim`、`ResourceClaimTemplate`）和调度器插件 `DynamicResources`，以及两者的时序与数据结构，都在[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的[「Pod 一直 Pending」](/gpu-in-containers-driver-cuda-device-plugin.html#二pod-一直-pendingdevice-plugin-让-kubelet-数得清-gpu)和[「卡分错了」](/gpu-in-containers-driver-cuda-device-plugin.html#三卡分错了节点标签按规格拆资源名与-dra)两章展开。

**说明**：扩展资源只能是整数，而且不能超卖，`requests` 必须等于 `limits`。CPU 是原生资源，可以写 `500m`（半核）；GPU 走扩展资源，没有"半张卡"。要切分 GPU，得让插件把一张卡报成几个设备，或者换成 DRA（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）。

**同一物理设备不要交给两套独立分配路径。** device plugin 以节点扩展资源报告数量，DRA 驱动以 ResourceSlice 报告可选设备。两条路径若都认为同一张卡可用，可能重复分给两个 Pod。

### 3. 小结

- 调度器只认节点状态里写着的资源；扩展资源是一个名字加一个整数，不能超卖。
- device plugin 让 kubelet 帮着数、帮着分；DRA 把设备属性交给调度器，让它按条件挑设备。

## 七、kubelet 与节点接口：CRI、CNI、CSI、CDI

### 1. kubelet 把每一样活交给一个接口

Pod 绑定之后由节点上的 kubelet 接手。kubelet 自己不建容器、不配网络、不挂存储，每一样都通过一个接口交给外部组件：

1. CRI（Container Runtime Interface，容器运行时接口）：kubelet 让 containerd 或 CRI-O 建沙箱、拉镜像、建容器；
2. CNI（Container Network Interface，容器网络接口）：containerd 建沙箱时调网络插件，给 Pod 配网卡；
3. CSI（Container Storage Interface，容器存储接口）：kubelet 调存储驱动，把卷挂到节点上的一个目录；
4. CDI（Container Device Interface，容器设备接口）：containerd 按设备名查一份声明文件，把设备文件和驱动库放进容器。

**例子**：`llama-sft` 的一个 worker Pod 落到 `node-a` 上：kubelet 先让 CSI 驱动把 checkpoint 卷挂好；再让 containerd 建沙箱，containerd 调 Multus，Multus 给 Pod 接上普通网卡和一张 RDMA 网卡；拉镜像；建容器时带上 GPU 的 CDI 设备名，containerd 把 8 张卡的设备文件和驱动库挂进去；最后启动容器。

这几个接口背后各是一个什么组件、跑在哪、kubelet 和 containerd 怎样找到它们，在 `node-a` 上是这样的：

![node-a 上的节点接口：kubelet 和 containerd 各经什么找到哪个组件](/img/in-post/kubernetes-extension-points-node-interfaces.svg)

**说明**：

- **kubelet 经 unix socket 找插件。**CSI 节点插件、device plugin、DRA 驱动都以 DaemonSet Pod 的形式跑在节点上，把 socket 放进 `/var/lib/kubelet/` 下约定的目录，向 kubelet 注册；kubelet 之后按 gRPC 调它们。
- **containerd 经文件找插件。**CNI 看 `/etc/cni/net.d/` 里排第一的配置，再到 `/opt/cni/bin/` 执行同名插件；CDI 看 `/etc/cdi/`、`/var/run/cdi/` 下的声明文件。这些文件通常也是由对应的 DaemonSet（网络插件、GPU Operator）写到节点上的。

### 2. kubelet 建一个 Pod 的顺序

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：kubelet 建一个 Pod 的步骤，以及每一步交给哪个接口
flowchart TB
    A["<b>Pod 准入</b><br/>• device plugin 路径：由 Device Manager 分配设备"]
    B["<b>挂卷（CSI）</b><br/>• kubelet 调 CSI 节点插件<br/>• NodeStageVolume / NodePublishVolume"]
    R["<b>准备 DRA 设备（如果有 Claim）</b><br/>• NodePrepareResources 返回 CDI 设备名"]
    C["<b>建沙箱（CRI：RunPodSandbox）</b><br/>• containerd 建网络命名空间<br/>• 调 CNI 插件配网卡：Multus 接第二张网卡"]
    D["<b>拉镜像（CRI：PullImage）</b><br/>• IfNotPresent：本地没有才拉"]
    E["<b>建容器（CRI：CreateContainer）</b><br/>• 带上挂载、环境变量、CDI 设备名<br/>• RuntimeClass 决定用哪个底层运行时"]
    F["<b>启动容器（CRI：StartContainer）</b>"]
    A --> B --> R --> C --> D --> E --> F
    classDef ext fill:#fff8e1,stroke:#f9a825;
    class A,B,R,C,E ext;
```

**说明**：

- **网络在沙箱里配，不在容器里配。**一个 Pod 的几个容器共享一个沙箱（一个网络命名空间），所以 CNI 只在建沙箱时调一次；CNI 由 containerd 调用，kubelet 并不直接接触网络插件。
- **设备在建容器时进去。**挂卷就绪后，[kubelet 的容器运行时 `SyncPod`](https://github.com/kubernetes/kubernetes/blob/v1.37.0/pkg/kubelet/kuberuntime/kuberuntime_manager.go) 在建沙箱前准备 DRA 设备；device plugin 路径不是这里的同一个 RPC。设备的注入配置最终随 `CreateContainer` 交给 containerd。
- **RuntimeClass 选底层运行时。**Pod 写 `runtimeClassName: nvidia`，containerd 就用名为 `nvidia` 的运行时配置，通常指向 NVIDIA 的容器运行时包装器；走 CDI 时不再需要它（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的[「容器起不来」](/gpu-in-containers-driver-cuda-device-plugin.html#四容器起不来四层栈与-container-toolkit)一章）。

### 3. 小结

- kubelet 是总调度：网络交给 CNI，存储交给 CSI，容器交给 CRI，设备经 CDI 进容器。
- CNI 在建沙箱时调用一次，由 containerd 调；设备在建容器时注入。
- 每个接口背后都有一个节点组件，版本要对得上；它们大多以 DaemonSet 的形式跑在节点上，这是下一章的内容。

## 八、节点代理：DaemonSet、节点标签与污点

### 1. 三样原生机制

前几章的扩展点，有一半要在每台节点上跑一个进程：device plugin、DRA 驱动的节点插件、CSI 节点插件、CNI 插件的安装器、Container Toolkit、监控 exporter。新加入的 GPU 节点上缺任何一个，它的卡、网卡或卷就用不了。部署它们靠三样原生机制：

1. **DaemonSet**：每台（符合条件的）节点上跑一个 Pod，节点加入集群时自动补上；
2. **节点标签**：DaemonSet 用 `nodeSelector` 只选带某个标签的节点，比如只在有 NVIDIA 卡的节点上跑 GPU 组件；
3. **污点与容忍**：给 GPU 节点打污点，普通 Pod 不会被调度上来；代理和 GPU 作业带上容忍，可以上来。

| 机制 | 字段 | 作用 |
|---|---|---|
| DaemonSet | `spec.template`、`spec.updateStrategy` | 每台选中的节点一个 Pod；升级时按 `maxUnavailable` 滚动 |
| 节点标签 | Pod 的 `nodeSelector` / `nodeAffinity` | 只在有某种硬件的节点上跑 |
| 污点与容忍 | 节点的 `spec.taints`，Pod 的 `tolerations` | 不让无关的 Pod 占用 GPU 节点 |

Table: 节点代理靠的三样原生机制

### 2. GPU Operator 怎样把三样组合起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一台新 GPU 节点加入后，标签一层层打上、DaemonSet 依次落到它上面
flowchart TB
    N["<b>新节点加入集群</b><br/>• 只有 kubelet 自己打的标签"]
    NFD["<b>NFD 扫描 PCI 总线</b><br/>• 打上 feature.node.kubernetes.io/pci-10de.present=true"]
    OP["<b>GPU Operator 调和 ClusterPolicy</b><br/>• 看到 pci-10de 标签<br/>• 再打一组 nvidia.com/gpu.deploy.&lt;组件&gt;=true"]
    DS["<b>各组件的 DaemonSet</b><br/>• nodeSelector 选中对应标签<br/>• 驱动、Container Toolkit、device plugin 依次落到这台节点"]
    N --> NFD --> OP --> DS
```

**说明**：

- **标签是接力棒。**NFD（Node Feature Discovery，节点特性发现）只负责把硬件信息写成标签；GPU Operator 读标签再打部署标签；DaemonSet 只认标签。每一级只管自己那一步，和第三章的控制器接力是同一个思路。
- **升级代理等于滚动重启。**DaemonSet 升级会依次重启每台节点上的 Pod；对驱动这类组件，重启意味着节点上所有 GPU 进程都要先停。细节在[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)。

### 3. 小结

- 节点上的代理靠 DaemonSet 部署、靠标签选节点、靠污点隔开无关负载。
- GPU Operator 和 Network Operator 就是把这三样组合起来，自动装好一整套节点组件。

## 九、回顾：一个 TrainJob 从提交到容器跑起来

### 1. 对象交接

| 接手方 | 读什么 | 写什么；谁接手 |
|---|---|---|
| API server 与准入 webhook | 提交的 TrainJob | 按 CRD 校验并存储 TrainJob；启用 Kueue 时 webhook 先暂停作业 |
| Kueue Controller | TrainJob 与队列配额 | 更新 Workload 的准入状态、解除暂停；Trainer 接手，尚未分配节点 |
| Trainer Controller | TrainJob 与 Runtime | 创建 JobSet；JobSet Controller 接手 |
| JobSet Controller → Job Controller | JobSet → Job | 创建 Job → Pod；调度器接手未绑定的 Pod |
| Scheduler | Pod、Node；DRA 路径另看 Claim 与设备 | 绑定 Pod 到节点；该节点的 kubelet 接手 |
| kubelet → containerd | 已绑定 Pod 的卷、设备与容器配置 | 准备卷和设备、启动沙箱与容器；kubelet 回写 Pod 状态 |

Table: TrainJob 的对象交接：谁读、谁写、谁接手

### 2. 扩展点总表

| 扩展点 | 在哪一站 | 解决什么 | 本系列的例子 | 在哪篇展开 |
|---|---|---|---|---|
| CRD + Controller | API server + 常驻进程 | 新的对象类型及其行为 | TrainJob、ClusterPolicy、LLMInferenceService | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)<br/>[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
| 准入 webhook / 准入策略 | API server | 写进去之前改写或拒绝 | Kueue 挂起作业<br/>HAMi 改调度器、拒绝特权容器 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)<br/>[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html) |
| 调度器插件 / 第二调度器 | 调度器 | 成组调度、拓扑、按属性选设备 | Volcano、DynamicResources | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| device plugin / DRA | kubelet | 让调度器数得出设备、按设备分配 | NVIDIA device plugin、RDMA device plugin、NVIDIA DRA 驱动 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《RDMA 进容器》](/rdma-networking-in-containers.html) |
| CRI / RuntimeClass / CDI | kubelet → containerd | 建容器、把设备放进容器 | Container Toolkit | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| CNI | containerd | 给 Pod 配网卡 | Multus 接第二张网卡 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| CSI | kubelet | 挂卷 | 并行文件系统、对象存储的 CSI 驱动 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| DaemonSet + 标签 + 污点 | 每台节点 | 节点代理装齐、隔开无关负载 | GPU Operator、Network Operator 的各个组件 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |

Table: Kubernetes 扩展点与本系列的对应

### 3. 什么时候不该自己写扩展

- **能用 CEL 准入策略写清楚的规则，就不写 webhook。**少一个在关键路径上的服务。
- **能靠调度器配置解决的，就不写调度器插件。**profile、插件开关和参数能覆盖的需求，不值得维护一个自编译的调度器。
- **有现成的 Operator，就不自己写控制器。**本系列的每个问题都有一个成熟的开源 Operator，自己写的控制器要处理升级、冲突和故障恢复，成本远高于看起来的那几百行 Reconcile。
- **一类设备只交给一个插件上报。**两个插件报同一批设备，调度器的账一定是错的。

## 十、本文小结

- **一个 Pod 的全程**
  - API server 存对象 → 控制器建 Pod → 调度器经 Binding 写 `nodeName` → kubelet 经 CRI 建容器 → kubelet 回写 status。
  - 组件之间只通过对象接力；扩展组件靠读写 `suspend`、`schedulingGates`、`schedulerName`、资源请求等字段接入。
- **每一站的扩展点**
  - API server：CRD 注册新对象；准入 webhook / 准入策略在写入前改写或拒绝。
  - 控制器：informer 缓存、只存键的工作队列和 Reconcile；Operator 用它自动执行领域运维。
  - 调度器：每一步都是插件接口；也可以用 `schedulerName` 换调度器，或在调度前排队。
  - kubelet：扩展资源只是一个整数；device plugin 让 kubelet 帮着数和分，DRA 把属性交给调度器。
  - containerd：CRI 建沙箱和容器，CNI 配网卡，CDI 放设备；CSI 由 kubelet 调用挂卷。
  - 每台节点：DaemonSet + 节点标签 + 污点部署节点代理。
- **本系列的例子**
  - 调和领域对象的组件：GPU Operator、Kubeflow Trainer、Kueue、Network Operator、KServe。
  - webhook：Kueue 挂起作业，HAMi 改调度器。
  - 调度：Volcano 换调度器，Kueue 调度前排队，DynamicResources 是内置插件。

## 十一、自测

1. 只 `kubectl apply` 了 `TrainJob` 的 CRD，没装 Trainer 的控制器，然后提交一个 `TrainJob`，会发生什么？

   <details markdown="1"><summary>答案</summary>

   对象能提交成功，按 schema 校验后存进 etcd，`kubectl get trainjobs` 能看到它；但不会有 JobSet 和 Pod 出现，因为 API server 对 CRD 只做存和校验，建出下游对象的是控制器。

   </details>

2. 控制器的工作队列里为什么只存"命名空间/名字"这样的键，而不存对象本身？

   <details markdown="1"><summary>答案</summary>

   Reconcile 是水平触发的：每次都从本地缓存读对象的当前全貌，和实际状态比较，不依赖某个事件的内容。只存键可以去重（同一个对象改三次只处理一次），也不会处理到过期的对象副本。

   </details>

3. Kueue 为什么要用 mutating webhook 把作业设成 suspend，而不是等作业创建之后由控制器去挂起？

   <details markdown="1"><summary>答案</summary>

   作业一存进 etcd，作业自己的控制器（如 Trainer、Job 控制器）就会看到它并开始建 Pod。webhook 在写入之前就把 `suspend` 设好，存进去的对象从一开始就是挂起的，不会有 Pod 被提前建出来抢卡。

   </details>

4. 一个 Pod 写了 `schedulerName: volcano`，但集群里没装 Volcano，`kubectl describe pod` 会看到什么？

   <details markdown="1"><summary>答案</summary>

   Pod 一直 Pending，事件里没有任何调度失败的消息：默认调度器只处理 `schedulerName` 是 `default-scheduler`（或它的 profile 名）的 Pod，不会碰它，而 Volcano 不存在。

   </details>

5. 一个 Pod 的事件是 `FailedCreatePodSandBox … failed to setup network`，问题出在哪个接口？由谁调用它？

   <details markdown="1"><summary>答案</summary>

   出在 CNI：建沙箱（CRI 的 `RunPodSandbox`）时，containerd 调 CNI 插件给 Pod 配网卡，插件失败了。kubelet 不直接调 CNI，它只调 containerd。

   </details>

6. 一个 Pod 带着调度门 `kueue.x-k8s.io/admission`，另一个调度器直接向它的 `binding` 子资源提交了 Binding，结果如何？

   <details markdown="1"><summary>答案</summary>

   被 API server 拒绝：绑定时会检查 `spec.schedulingGates` 是否为空，不为空就报错，`nodeName` 不会被写入。调度门去掉之前，这个 Pod 也不会进入调度队列。

   </details>

[^q0]: 五个组件依次接手：kubectl 把对象交给 API server（认证、鉴权、准入、校验后存进 etcd）；Job Controller 等控制器按模板建 Pod，此时 `spec.nodeName` 为空；kube-scheduler 选好节点后提交 Binding，API server 写入 `nodeName` 并把 `PodScheduled` 设为 True；该节点的 kubelet 经 CRI 让 containerd 建沙箱（调 CNI）、拉镜像、建并启动容器；kubelet 把 `podIP`、`phase`、conditions 写回 `status`。组件之间只通过对象接力。详见[第二章](#二一个-pod-从提交到运行)。
[^q1]: 每一站都有扩展点：API server 有 CRD（Trainer 的 `TrainJob`）和准入（Kueue 的 webhook 挂起作业、HAMi 的 webhook 改 `schedulerName`）；控制器层是 Operator 模式（Trainer、Kueue、GPU Operator、KServe）；调度器有调度框架的插件（DynamicResources）、第二调度器（Volcano、HAMi）和调度前排队（Kueue 的 `suspend` 与调度门）；kubelet 有 device plugin 和 DRA（NVIDIA device plugin、DRA 驱动）；kubelet 到 containerd 有 CRI、CDI、CNI、CSI（Container Toolkit、Multus、CSI 驱动）；每台节点上的这些代理靠 DaemonSet、标签和污点部署。详见[第九章](#九回顾一个-trainjob-从提交到容器跑起来)。
