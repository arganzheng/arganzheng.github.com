---
layout: post
series: ai-platform-engineering
title: "AI 平台工程（00）：Kubernetes 的扩展点——控制器、调度器与 kubelet"
subtitle: "Kubernetes Extension Points: Controllers, the Scheduler and the Kubelet"
tags: [Kubernetes, MLOps, AI-Infra]
catalog: true
date: 2026-09-14 12:00:00
---

用过 Kubernetes 的人大多熟悉这几样东西：Pod、Deployment、Service、Job，再加上 `kubectl apply` 和 `kubectl describe`。可一读 AI 平台的文档，满篇都是另一套词：CRD、Operator、准入 webhook、调度器插件、device plugin、DRA、CRI、CDI、CNI、CSI、DaemonSet。它们出现的方式也不友好：一篇讲 GPU 的文章会突然说"GPU Operator 用 ClusterPolicy 编排"，一篇讲调度的文章会说"Kueue 的 webhook 把 Job 设成 suspend"。

这些词有一个共同点：它们都是 Kubernetes 留出来的**扩展点**，用来让 K8s 做它原生不会做的事。一个训练作业从提交到容器跑起来，会依次经过 API server、控制器、调度器、kubelet、容器运行时这几站，每一站都有扩展点，AI 平台的组件就挂在这些点上。本篇只讲这几站和它们的扩展点，每个扩展点配一个本系列里的真实例子；具体组件的细节留给后面的正文。

本篇要回答的问题是：

> **一个 4 节点、每节点 8 卡的训练作业，从 `kubectl apply` 到容器里的进程开始训练，中间要经过哪几处扩展点？每一处由本系列的哪个组件接管？[^q0]**

源码以 Kubernetes v1.37.0 为准；例子里的组件版本与总纲一致：Kubeflow Trainer v2.3.0、Kueue v0.19.4、HAMi v2.10.0、NVIDIA GPU Operator v26.7.0、KServe v0.20.0。

## 一、总览：一个训练作业一路上会遇到的六个问题

### 1. 六个问题

假设平台要跑的是一个 `torchrun` 训练作业：4 个节点、每个节点 8 张卡、每个节点一个 Pod。只用原生 Kubernetes 去跑，会依次撞上六个问题。前五个出在作业生命周期的不同阶段，第六个出在节点本身的准备上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 150}}}%%
%% 图：一个训练作业的生命周期，以及前五个问题各出在哪个阶段
flowchart LR
    S1["<b>定义作业</b><br/>• 用什么对象描述它<br/>• 出问题：没有训练作业这种对象"]
    S2["<b>提交</b><br/>• 写进 API server<br/>• 出问题：一提交就开跑，没经过排队"]
    S3["<b>调度</b><br/>• 给每个 Pod 选节点<br/>• 出问题：4 个 Pod 只调上 3 个"]
    S4["<b>分卡</b><br/>• 节点上的 GPU 交给 Pod<br/>• 出问题：Insufficient nvidia.com/gpu"]
    S5["<b>建容器</b><br/>• 网卡、卷、GPU 放进容器<br/>• 出问题：卡在 ContainerCreating"]
    S1 --> S2 --> S3 --> S4 --> S5
    classDef stage fill:#e3f2fd,stroke:#1565c0;
    class S1,S2,S3,S4,S5 stage;
```

1. **K8s 里没有"训练作业"这种对象，怎么让 `kubectl get trainjobs` 能用？**[^q1] 原生的 Job 只描述一组相同的 Pod，不知道 rank、`MASTER_ADDR`、哪个 Pod 先起；Deployment 是常驻服务。只用原生对象，每个团队都得自己写一堆 YAML 和脚本把作业拼出来。
2. **作业一提交就开始建 Pod、抢卡，怎么在写进去之前把它改写或拦下？**[^q2] 平台想让所有作业先排队、配额够了再放行；还想拒绝特权容器这类绕过 GPU 切分的请求。等对象存进去再处理已经晚了。
3. **默认调度器一次只调一个 Pod，怎么让 4 个 Pod 要么一起上、要么都不上？**[^q3] 集群只剩 3 个空位时，默认调度器会把 3 个 Pod 调上去占着卡，第 4 个 Pending，整个作业跑不起来，卡也空占着。
4. **调度器怎么知道节点上有几张 GPU、各是什么卡？**[^q4] Pod 写了 `nvidia.com/gpu: 8`，调度器却说 `Insufficient nvidia.com/gpu`：它数不出节点上的 GPU。
5. **Pod 到了节点上，第二张网卡、checkpoint 卷和 GPU 是怎么放进容器的？**[^q5] Pod 卡在 `ContainerCreating`，事件里有时是网络插件报错，有时是挂卷失败，有时是设备注入失败。
6. **上面这些组件，有一半要在每台节点上跑一个进程，怎么保证每台节点都有？**[^q6] 新加入的 GPU 节点上没有 device plugin，它的卡就永远不会被上报。

### 2. 原生 Kubernetes 的边界

原生 Kubernetes 对这六个问题都留了接口，但没有现成的实现：

- API server 只认识一组内置类型，新的对象类型要注册进去，还要有程序去处理它；
- 写请求在存进 etcd 之前会经过一条准入链，链上的检查和改写可以由外部服务来做；
- kube-scheduler 的调度单元是一个 Pod，它的每一步都是插件，可以加插件，也可以让 Pod 换一个调度器；
- 节点的资源模型里只有 kubelet 自己数得出来的 CPU、内存、本地存储和大页，其余设备要由插件上报；
- kubelet 不自己建容器、不自己配网络、不自己挂存储，它通过 CRI、CNI、CSI 这几个接口交给外部组件；
- 节点上的代理进程靠 DaemonSet 部署，哪些节点该有哪些代理，靠节点标签和污点来选。

### 3. 本文的章节安排

第二到第六章各回答一个问题，按作业生命周期的顺序；第七章是前面几章合起来的副作用：节点上的代理太多，每台节点都要装齐。

| 章 | 问题 | 在这一章出场的扩展点 | 副作用与应对 |
|---|---|---|---|
| 二 | K8s 里没有训练作业这种对象 | CRD<br/>控制器与 informer<br/>Operator | 一个 Operator 一个常驻进程<br/>几个控制器管同一个对象会打架 |
| 三 | 一提交就开跑，没经过排队 | 准入链<br/>mutating / validating webhook<br/>CEL 写的准入策略 | webhook 在每个写请求的关键路径上 |
| 四 | 4 个 Pod 只调上 3 个 | 调度框架的扩展点<br/>第二调度器与 `schedulerName`<br/>调度前的排队 | 两个调度器争同一批节点 |
| 五 | 调度器数不出 GPU | 扩展资源<br/>device plugin<br/>DRA | 两套上报同一批设备会重复计数 |
| 六 | 卡在 ContainerCreating | kubelet 与 CRI<br/>RuntimeClass、CDI<br/>CNI、CSI | 每个接口一个节点组件，版本要对齐 |
| 七 | 每台节点都要有代理 | DaemonSet<br/>节点标签与污点 | 代理升级等于滚动重启 |
| 八 | 回顾 | 全局图<br/>扩展点总表<br/>什么时候不该自己写扩展 | — |
| 九 | 本文小结 | — | — |
| 十 | 自测 | 5 道题 | — |

Table: 本文的章节安排

## 二、K8s 里没有训练作业：CRD 与控制器

**现象**：想用一个对象描述"4 个节点、每节点 8 卡、用 `torchrun` 启动"的训练作业，原生对象里找不到合适的。Job 只能描述一组相同的 Pod；把 rank、`MASTER_ADDR`、`WORLD_SIZE` 塞进去，要靠每个团队自己写模板和脚本。

**原因**：API server 认识的对象种类是一组固定的内置类型。新增一种对象，需要两样东西：让 API server 认识它（能存、能校验、`kubectl get` 能列出来），以及让某个程序看到它就去干活。

**做法**：CRD（CustomResourceDefinition，自定义资源定义）解决第一样：注册一种新对象。控制器解决第二样：不停比对"对象里写的期望"和"集群的实际状态"，差什么就补什么。一组 CRD 加上处理它们的控制器，就是一个 Operator。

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

几秒钟后，集群里多出一个同名的 [JobSet](# "tip: Kubernetes SIG Apps 维护的一种对象：把几组 Job 当成一个整体来建、重启和删除，适合一个作业里有 master 和 worker 几种角色的情况。")，接着是它下面的 Job 和 4 个 Pod，每个 Pod 的环境变量里已经填好了 `torchrun` 需要的节点数和主节点地址。这些对象都是 Trainer 的控制器建出来的。

### 1. CRD：让 API server 多认识一种对象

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
      openAPIV3Schema: {}          # 字段的类型与约束，6000 多行
    subresources:
      status: {}                   # status 单独更新，用户改 spec 不会覆盖它
```

`kubectl apply` 这个 CRD 之后，API server 多出一组 URL（`/apis/trainer.kubeflow.org/v1alpha1/namespaces/<ns>/trainjobs`），按 schema 校验提交的对象，存进 etcd，`kubectl get` / `describe` / `delete` 都能用。

**说明**：API server 对 CRD 只做存和校验。只装 CRD、不跑控制器，提交的 `TrainJob` 会一直躺在 etcd 里，不会有任何 Pod 出现。

<details markdown="1"><summary>源码与字段：CRD</summary>

- 类型定义在 Kubernetes v1.37.0 的 `staging/src/k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1/types.go`：`CustomResourceDefinitionSpec` 的 `Group`、`Names`、`Scope`、`Versions`、`Conversion`；每个版本是一个 `CustomResourceDefinitionVersion`，含 `Served`、`Storage`、`Schema`、`Subresources`、`AdditionalPrinterColumns`。
- 一个 CRD 可以同时提供多个版本，但只有一个 `storage: true`；版本之间的转换由 `spec.conversion` 指定（不转换，或调一个 conversion webhook）。
- Trainer 的 CRD 文件是 kubeflow/trainer v2.3.0 的 `manifests/base/crds/trainer.kubeflow.org_trainjobs.yaml`，由 controller-gen v0.18.0 从 `pkg/apis/trainer/v1alpha1/trainjob_types.go` 的 Go 类型生成。

</details>

### 2. 控制器：比对期望与实际，差什么补什么

控制器是一个常驻进程。它不直接从 etcd 读数据，而是在本地维护一份对象的缓存，再用一个只存键的工作队列决定下一个处理谁：

![控制器读写的数据结构：informer 缓存、工作队列与 Reconcile](/img/in-post/kubernetes-extension-points-controller-loop.svg)

**说明**：

- **缓存由 informer 维护。**Reflector 先 List 一次拿到全部 `TrainJob`，再 Watch 后续变化；每个变化进 RealFIFO，再落进本地缓存 `threadSafeMap`，键是"命名空间/名字"。
- **队列里只有键，没有对象。**同一个 `TrainJob` 连改三次，队列里也只有一个 `default/llama-sft`：键还在 `dirty` 集合里时，再加一次不会重复入队。
- **Reconcile 读的是当前全貌，不是事件。**它不关心"刚才改了哪个字段"，只比较"spec 要什么"和"集群里有什么"。这叫水平触发（level-triggered）：漏掉一个事件也没关系，下一次 Reconcile 会补上。
- **写操作都发给 API server。**创建 JobSet、更新 status 都走 API server；写进去的变化再经 Watch 回到缓存，触发下一轮 Reconcile，直到期望和实际一致。

K8s 自己的 Deployment、Job、DaemonSet 也是这样实现的，它们的控制器打包在 kube-controller-manager 里。Operator 的控制器和它们没有本质区别，只是处理的对象换成了自定义类型。

<details markdown="1"><summary>源码与字段：informer、工作队列与 controller-runtime</summary>

- informer 在 client-go（Kubernetes v1.37.0 的 `staging/src/k8s.io/client-go`）：`tools/cache/reflector.go` 的 `Reflector`（List + Watch）；`tools/cache/the_real_fifo.go` 的 `RealFIFO`（`items []Delta`，`InOrderInformers` 特性门 v1.36 GA 后固定使用它）；`tools/cache/thread_safe_store.go` 的 `threadSafeMap`（`items map[string]interface{}`）；`tools/cache/shared_informer.go` 把三者组装成 `SharedIndexInformer`，几个控制器可以共享一份缓存。
- 工作队列：`util/workqueue/queue.go` 的 `Typed[T]`，字段 `queue`（处理顺序）、`dirty`（待处理集合，去重靠它）、`processing`（正在处理的集合，处理中的键再被加入时只进 `dirty`，处理完再回到 `queue`）；`rate_limiting_queue.go` 的 `TypedRateLimitingInterface` 提供 `AddRateLimited`，失败的键按指数退避重排。
- 多数 Operator 不直接用 client-go，而是用 controller-runtime（GPU Operator v26.7.0、Kueue v0.19.4 都依赖 controller-runtime v0.24.1）：它把 informer、队列和 worker 封装好，开发者只写 `Reconcile(ctx, ctrl.Request) (ctrl.Result, error)`。本系列的几个入口：GPU Operator `controllers/clusterpolicy_controller.go` 的 `ClusterPolicyReconciler.Reconcile`；Trainer `pkg/controller/trainjob_controller.go` 的 `TrainJobReconciler.Reconcile`；KServe `pkg/controller/v1alpha2/llmisvc/controller.go` 的 `LLMISVCReconciler.Reconcile`。
- Trainer 把 `TrainJob` 翻成 JobSet 的逻辑在 `pkg/runtime/framework/plugins/jobset`。

</details>

### 3. Operator：本系列里的几个

| Operator | 它注册的对象 | 控制器做什么 | 在哪篇展开 |
|---|---|---|---|
| NVIDIA GPU Operator | `ClusterPolicy` | 在每台 GPU 节点上按顺序装驱动、Container Toolkit、device plugin、GFD、[DCGM Exporter](# "tip: DCGM 是 Data Center GPU Manager，NVIDIA 的 GPU 监控组件；DCGM Exporter 把利用率、显存、错误等指标暴露给 Prometheus。")，逐个验证 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| Kubeflow Trainer | `TrainJob`<br/>`TrainingRuntime` / `ClusterTrainingRuntime` | 按 runtime 模板把 `TrainJob` 翻成 JobSet，填好 `torchrun` 的参数 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| Kueue | `ClusterQueue` / `LocalQueue`<br/>`Workload` | 给每个作业建一个 `Workload`，配额够时放行 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| NVIDIA Network Operator | `NicClusterPolicy` | 在节点上装 [RDMA](# "tip: Remote Direct Memory Access，远程直接内存访问：网卡直接读写另一台机器的内存，不经过对方 CPU，多机训练的 NCCL 通信靠它。") 驱动、RDMA device plugin、[Multus](# "tip: 一个 CNI 插件：本身不配网络，而是依次调用几个别的 CNI 插件，让一个 Pod 有多张网卡。") | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| KServe | `LLMInferenceService` | 把一个模型服务翻成推理副本、Service 和路由 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |

Table: 本系列用到的 Operator

### 4. 怎么查、怎么修，以及副作用

| 现象 | 原因 | 怎么查、怎么修 |
|---|---|---|
| `kubectl apply` 报 `no matches for kind "TrainJob"` | CRD 没装 | `kubectl get crd \| grep trainer`<br/>装 Operator 的 Helm chart（它会先装 CRD） |
| 对象建好了，但没有 JobSet、没有 Pod | 控制器没在跑，或没有创建这些对象的权限 | 看对象的 `status.conditions`<br/>看控制器 Pod 的日志<br/>查它的 ClusterRole |
| 对象删不掉，一直 `Terminating` | `metadata.finalizers` 里还有控制器没清的项：控制器要先做完清理再放行 | 看 `metadata.finalizers`<br/>先把控制器恢复，它会自己清 |

Table: CRD 与控制器的常见问题

这个机制带来两个新问题：

- **一个 Operator 就是一个常驻进程加一组 CRD。**它要升级、要监控，CRD 的 schema 改动要兼容旧对象。装五个 Operator，就是五个要运维的系统。
- **几个控制器管同一个对象会打架。**Kueue 和 Job 控制器都会改 Job 的 `suspend`；一个 Pod 被两个控制器当成"自己的"，会被反复改写。K8s 的约定是 `metadata.ownerReferences` 标明谁建的、Job 的 `spec.managedBy` 标明谁管，Kueue 的 webhook 在需要时也会填这个字段。

**小结**：CRD 让 API server 多认识一种对象，控制器让这种对象真的起作用，两者合起来就是 Operator。本系列里几乎每个组件都是这个形状。

## 三、一提交就开跑：准入 webhook 与准入策略

**现象**：研究员提交了一个训练作业，Pod 立刻被建出来，开始抢卡，没经过平台的排队；还有人在 Pod 里写 `privileged: true`，绕过了 GPU 切分。

**原因**：控制器在对象存进 etcd 之后才看到它。这时 Job 控制器也看到了，已经开始建 Pod，平台的控制器再去改就晚了。要在写进去之前改写或拒绝，只能插在 API server 处理请求的路上。

**做法**：准入（admission）。API server 在认证、鉴权之后、写 etcd 之前，先跑变更（mutating）阶段，可以改对象；再跑校验（validating）阶段，只能放行或拒绝。外部逻辑有两种接法：webhook，API server 调一个 HTTPS 服务；准入策略，用 [CEL](# "tip: Common Expression Language，一种只能求值、不能循环的小型表达式语言，K8s 用它写校验规则和选择条件。") 表达式写规则，在 API server 进程里直接求值。

**例子**：Kueue 装好后，提交一个带 `kueue.x-k8s.io/queue-name: team-a` 标签的 `TrainJob`。Kueue 的 mutating webhook 在它写进 etcd 之前把 `spec.suspend` 改成 `true`。Trainer 的控制器看到 suspend，不建 JobSet；Kueue 等队列 `team-a` 的配额够了，再把 `suspend` 改回 `false`，作业这才真正开始。

### 1. 一个写请求在 API server 里经过的几步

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

### 2. 本系列里的两个 webhook

**Kueue：先挂起，再放行。**Kueue 为它管的每种作业类型（Job、JobSet、`TrainJob`、`RayJob` 等）注册一个 mutating webhook。对象带着队列标签提交时，webhook 把 `suspend` 设成 `true`；控制器看到 suspend 就不建 Pod。这样排队期间集群里没有 Pod，也就不占卡。细节在[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。

**HAMi：改调度器，顺带把关。**HAMi 的 webhook 拦的是 Pod。Pod 申请了 HAMi 管的资源（如 `nvidia.com/gpumem`，按显存申请的一份 GPU）时，webhook 做三件事：

1. 把 `spec.schedulerName` 改成 HAMi 自己的调度器，让这个 Pod 由 HAMi 来调；
2. 容器是特权容器时直接拒绝：特权容器能看到整张卡，会绕过切分；
3. 超出命名空间的 ResourceQuota 时拒绝。

一个 webhook 里既改又拦是可以的：mutating webhook 除了返回改写，也可以直接拒绝请求。细节在[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)。

<details markdown="1"><summary>源码与字段：准入</summary>

- 类型在 Kubernetes v1.37.0 的 `staging/src/k8s.io/api/admissionregistration/v1/types.go`：`MutatingWebhookConfiguration` / `ValidatingWebhookConfiguration`，每个 webhook 的字段有 `rules`（API 组、版本、资源、操作）、`clientConfig`（Service 或 URL，加 CA）、`failurePolicy`（`Fail` / `Ignore`）、`namespaceSelector`、`objectSelector`、`timeoutSeconds`、`reinvocationPolicy`（mutating 才有：后面的 webhook 改过对象后要不要再调一次）；`ValidatingAdmissionPolicy` 与 `ValidatingAdmissionPolicyBinding`。
- `MutatingAdmissionPolicy` 的特性门在 `pkg/features/kube_features.go`：v1.32 Alpha、v1.34 Beta、v1.36 GA 且默认开启。
- Kueue v0.19.4：`pkg/controller/jobframework/base_webhook.go` 的 `BaseWebhook.Default` 依次调 `ApplyDefaultLocalQueueWithManagedJobsNamespaceSelector`、`ApplyDefaultForSuspend`（`pkg/controller/jobframework/defaults.go`，作业应由 Kueue 管时把它挂起）、`ApplyDefaultForManagedBy`；队列标签是 `pkg/controller/constants/constants.go` 的 `QueueLabel = "kueue.x-k8s.io/queue-name"`。
- HAMi v2.10.0：`pkg/scheduler/webhook.go` 的 `webhook.Handle`：逐个容器调各设备的 `MutateAdmission`，有 HAMi 资源时设 `pod.Spec.SchedulerName = config.SchedulerName`，特权容器返回 `admission.Denied`，`fitResourceQuota` 不通过也拒绝。

</details>

### 3. 怎么查、怎么修，以及副作用

| 现象 | 原因 | 怎么查、怎么修 |
|---|---|---|
| 提交报 `failed calling webhook … connection refused` | webhook 服务挂了，且 `failurePolicy: Fail` | 看 webhook 配置里 `clientConfig` 指向的 Service 和 Pod<br/>恢复服务 |
| 作业一直 suspended，没有 Pod | Kueue 还没放行：配额不够，或队列不存在 | `kubectl get workloads` 看 conditions（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)） |
| 预期的改写没生效 | webhook 的 `namespaceSelector` / `objectSelector` 没选中这个对象 | 看 `MutatingWebhookConfiguration` 的选择器和对象的标签 |

Table: 准入的常见问题

这个机制带来两个新问题：

- **webhook 在每个写请求的关键路径上。**它挂掉时，`failurePolicy: Fail` 会让所有匹配的写请求失败，`Ignore` 则让检查被悄悄跳过；它慢，所有提交都慢。能用 CEL 写清楚的规则，优先用准入策略，少一个要运维的服务。
- **几个 mutating webhook 会互相覆盖。**它们的调用顺序不由你决定，后一个可能改掉前一个写的字段；`reinvocationPolicy: IfNeeded` 能让前面的 webhook 再看一次，但不能消除冲突本身。

**小结**：要在对象存进去之前改它或拦它，用准入。Kueue 靠它让作业先排队，HAMi 靠它把 Pod 交给自己的调度器。

## 四、4 个 Pod 只调上 3 个：调度框架与第二调度器

**现象**：4 个 Pod 的训练作业，集群里只剩 3 台节点有 8 张空卡。默认调度器把 3 个 Pod 调上去，它们占着 24 张卡等第 4 个；第 4 个一直 Pending。如果另一个作业也在等这些卡，两个作业谁也跑不起来。

**原因**：kube-scheduler 的调度单元是一个 Pod。它从队列里取出一个 Pod，给它选一个节点，再取下一个，不知道这 4 个 Pod 属于同一个作业。

**做法**：三条路。

1. 在 kube-scheduler 里加插件：调度的每一步都是一个扩展点，插件可以在某一步否决、打分，或让 Pod 在绑定前等着；
2. 另起一个调度器：Pod 用 `spec.schedulerName` 指定由谁来调；
3. 在调度器前面排队：作业凑齐资源之前不建 Pod（第三章的 Kueue），Pod 出来以后仍由默认调度器放置。

**例子**：用 Volcano 时，作业的 4 个 Pod 都写 `schedulerName: volcano`，并通过注解属于同一个 PodGroup（`minMember: 4`）。Volcano 只有在 4 个 Pod 都放得下时，才一起绑定。

### 1. 调度框架：一个 Pod 经过的扩展点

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
- **Permit 是"一组一起上"的入口。**插件在 Permit 让 Pod 等着，等同组的 Pod 都通过了再一起放行，超时则全部退回。v1.37 内置的 `GangScheduling` 插件就挂在 PreEnqueue 和 Permit 上，但它属于 Workload-Aware Scheduling，在 v1.37 是 Beta、默认关闭（`GenericWorkload` 特性门），生产集群仍靠下面两条路（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。
- **加插件要重新编译 kube-scheduler。**插件是 Go 代码，编进调度器的二进制；能调的只有已编进去的插件的开关和参数（`KubeSchedulerConfiguration`）。

<details markdown="1"><summary>源码与字段：调度框架</summary>

- 插件接口在 Kubernetes v1.37.0 的 `staging/src/k8s.io/kube-scheduler/framework/interface.go`：`PreEnqueuePlugin`、`QueueSortPlugin`、`PreFilterPlugin`、`FilterPlugin`、`PostFilterPlugin`、`PreScorePlugin`、`ScorePlugin`、`ReservePlugin`、`PermitPlugin`、`PreBindPlugin`、`BindPlugin`、`PostBindPlugin`；给一组 Pod 用的 `PodGroupPostFilterPlugin`、`PlacementGeneratePlugin`、`PlacementScorePlugin` 属于 Workload-Aware Scheduling。
- 配置在 `staging/src/k8s.io/kube-scheduler/config/v1/types.go`：`KubeSchedulerConfiguration.Profiles[]`，每个 profile 有自己的 `SchedulerName` 和 `Plugins`（每个扩展点一个 `PluginSet`，含 `Enabled` / `Disabled`）。一个 kube-scheduler 进程可以带几个 profile，以不同的 `schedulerName` 对外。
- 内置插件在 `pkg/scheduler/framework/plugins/`：`noderesources`（`Fit`）、`dynamicresources`、`defaultpreemption`、`schedulinggates`（`SchedulingGates.PreEnqueue`：Pod 的 `spec.schedulingGates` 非空就不进队列）、`gangscheduling`（`GangScheduling.PreEnqueue` / `Permit`）。

</details>

### 2. 三条路的对比

| 做法 | 改了什么 | 本系列的例子 | 代价 |
|---|---|---|---|
| 调度器插件 | kube-scheduler 的二进制和配置 | `DynamicResources`（DRA）<br/>`GangScheduling`（v1.37 Beta） | 要自己编译、随 K8s 版本升级 |
| 第二调度器 | Pod 的 `schedulerName` | Volcano<br/>HAMi 的调度器 | 和默认调度器争同一批节点 |
| 调度前排队 | 作业对象的 `suspend` | Kueue | Pod 出来之后仍可能放不下（碎片、污点） |

Table: 改变调度行为的三条路

### 3. 怎么查、怎么修，以及副作用

| 现象 | 原因 | 怎么查、怎么修 |
|---|---|---|
| Pod Pending，事件是 `0/4 nodes are available: …` | Filter 阶段所有节点都被否决 | 读事件里每类原因各占几个节点，逐类排除 |
| Pod 一直 Pending，事件里没有任何调度器的消息 | `schedulerName` 指向的调度器没在跑 | `kubectl get pod -o jsonpath='{.spec.schedulerName}'`，再看那个调度器的 Pod |
| 一个作业的 Pod 部分 Running、部分 Pending | 逐 Pod 调度，没有成组语义 | 换 Volcano 或 Kueue（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)） |

Table: 调度的常见问题

这个机制带来的新问题：**两个调度器会争同一批节点。**默认调度器和 Volcano 各自维护一份"哪台节点还剩多少"的账，彼此看不到对方刚做的决定。两边同时把最后一张卡分出去时，后到的 Pod 会在 kubelet 那里被拒绝（`OutOfnvidia.com/gpu`）。常见做法是把 GPU 节点整体交给一个调度器，或者只用一个调度器加插件。

**小结**：默认调度器一次只调一个 Pod。要让一组 Pod 一起上，要么加插件、要么换调度器、要么在调度器前面排队，本系列的三个调度方案正好各走一条路。

## 五、调度器数不出 GPU：扩展资源、device plugin 与 DRA

**现象**：Pod 写了 `nvidia.com/gpu: 8`，`kubectl describe pod` 里是 `Insufficient nvidia.com/gpu`。

**原因**：节点的 `status.capacity` / `allocatable` 里只有 kubelet 自己数得出来的资源：CPU、内存、本地临时存储、大页。其他资源只能作为"扩展资源"出现，也就是一个名字加一个整数，必须有人写进去。没人写，这一项就不存在，调度器按 0 处理。

**做法**：有三种写法，一种比一种多做一些事：

1. 直接改节点状态：往 `status.capacity` 里加一项 `example.com/foo: 4`。调度器会按它做减法，但 kubelet 不知道"4 个"分别是哪几个，也不会把任何东西放进容器；
2. device plugin：一个跑在节点上的插件向 kubelet 报告有哪些设备、是否健康，kubelet 替它上报数量、按设备 ID 分配，并在建容器时问插件这几个设备怎么放进容器；
3. DRA（Dynamic Resource Allocation，动态资源分配）：插件把每个设备的属性（型号、显存）发布成 API 对象，Pod 按条件申请，调度器自己挑设备。

**例子**：NVIDIA 的 device plugin 跑起来后，`kubectl describe node` 里出现 `nvidia.com/gpu: 8`；Pod 被调度到这台节点，kubelet 挑出 8 张卡的 ID，交给插件，插件回一条注入指令，容器里就有了这 8 张卡。

### 1. 三种写法的对比

| | 改节点状态 | device plugin | DRA |
|---|---|---|---|
| 谁上报 | 任何有权限的客户端 | 插件经 kubelet | 插件直接发布 `ResourceSlice` |
| 调度器看到什么 | 一个整数 | 一个整数 | 每个设备的属性和容量 |
| 谁决定分哪个设备 | 没人 | kubelet，在节点上 | 调度器，结果写进 `ResourceClaim` |
| 设备怎么进容器 | 不进 | 插件的 `Allocate` 返回注入指令 | 插件返回 CDI 设备名（第六章） |
| 本系列用在哪 | 不用 | GPU、RDMA 网卡、HAMi 的显存份额 | 按显存选卡、NVLink 域约束 |

Table: 扩展资源的三种写法

device plugin 和 kubelet 之间是一个 gRPC 接口：插件启动后调 kubelet 的 `Register`，之后 kubelet 调插件的 `ListAndWatch` 拿设备列表、调 `Allocate` 拿注入指令。DRA 的四个对象（`DeviceClass`、`ResourceSlice`、`ResourceClaim`、`ResourceClaimTemplate`）和调度器插件 `DynamicResources`，以及两者的时序与数据结构，都在[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的[「Pod 一直 Pending」](/gpu-in-containers-driver-cuda-device-plugin.html#二pod-一直-pendingdevice-plugin-让-kubelet-数得清-gpu)和[「卡分错了」](/gpu-in-containers-driver-cuda-device-plugin.html#三卡分错了节点标签按规格拆资源名与-dra)两章展开。

**说明**：扩展资源只能是整数，而且不能超卖，`requests` 必须等于 `limits`。CPU 是原生资源，可以写 `500m`（半核）；GPU 走扩展资源，没有"半张卡"。要切分 GPU，得让插件把一张卡报成几个设备，或者换成 DRA（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）。

<details markdown="1"><summary>源码与字段：扩展资源、device plugin 与 DRA</summary>

- 节点资源在 `staging/src/k8s.io/api/core/v1/types.go` 的 `NodeStatus.Capacity` / `Allocatable`（`ResourceList`，键是资源名）；调度器侧的判断在 `pkg/scheduler/framework/plugins/noderesources/fit.go` 的 `Fit.Filter`。
- device plugin 接口：`staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto` 的 `service Registration`（`Register`）与 `service DevicePlugin`（`GetDevicePluginOptions`、`ListAndWatch`、`GetPreferredAllocation`、`Allocate`、`PreStartContainer`）；kubelet 侧 `pkg/kubelet/cm/devicemanager/manager.go` 的 `ManagerImpl`。
- DRA：对象在 `staging/src/k8s.io/api/resource/v1/types.go`；调度器插件 `pkg/scheduler/framework/plugins/dynamicresources`；kubelet 侧 `pkg/kubelet/cm/dra/manager.go`，与驱动之间是 `staging/src/k8s.io/kubelet/pkg/apis/dra/v1/api.proto` 的 `NodePrepareResources` / `NodeUnprepareResources`。

</details>

### 2. 怎么查、怎么修，以及副作用

| 现象 | 原因 | 怎么查、怎么修 |
|---|---|---|
| `Insufficient nvidia.com/gpu` | 节点上没有插件上报，或已被占满 | `kubectl describe node` 看 `Capacity` 与 `Allocatable`<br/>装 device plugin（或 GPU Operator） |
| 节点上有 `nvidia.com/gpu`，Pod 也调度了，容器里却看不到卡 | 分配成功、注入失败 | 看第六章：CDI、RuntimeClass、Container Toolkit |

Table: 扩展资源的常见问题

这个机制带来的新问题：**两套上报同一批设备会重复计数。**同一台节点上既跑 NVIDIA 的 device plugin、又跑 HAMi 的插件，或者既有 device plugin、又有 DRA 驱动，同一张卡会被算两次，调度器以为有 16 张。一类设备只交给一个插件上报。

**小结**：调度器只认节点状态里写着的资源。device plugin 让 kubelet 帮你数、帮你分；DRA 把属性也交给调度器，让它按条件挑设备。

## 六、卡在 ContainerCreating：kubelet、CRI 与 CNI、CSI、CDI

**现象**：Pod 已经绑定到节点，却一直停在 `ContainerCreating`。事件里有三类报错：`FailedCreatePodSandBox … failed to setup network`，`FailedMount` / `FailedAttachVolume`，或 `CreateContainerError`。

**原因**：Pod 绑定之后由节点上的 kubelet 接手。kubelet 自己不建容器、不配网络、不挂存储，每一样都通过一个接口交给外部组件；哪个组件出错，就停在哪一步。

**做法**：四个接口各管一样：

1. CRI（Container Runtime Interface，容器运行时接口）：kubelet 让 containerd 或 CRI-O 建沙箱、拉镜像、建容器；
2. CNI（Container Network Interface，容器网络接口）：containerd 建沙箱时调网络插件，给 Pod 配网卡；
3. CSI（Container Storage Interface，容器存储接口）：kubelet 调存储驱动，把卷挂到节点上的一个目录；
4. CDI（Container Device Interface，容器设备接口）：containerd 按设备名查一份声明文件，把设备文件和驱动库放进容器。

**例子**：`llama-sft` 的一个 worker Pod 落到 `node-a` 上：kubelet 先让 CSI 驱动把 checkpoint 卷挂好；再让 containerd 建沙箱，containerd 调 Multus，Multus 给 Pod 接上普通网卡和一张 RDMA 网卡；拉镜像；建容器时带上 GPU 的 CDI 设备名，containerd 把 8 张卡的设备文件和驱动库挂进去；最后启动容器。

### 1. kubelet 建一个 Pod 的顺序

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：kubelet 建一个 Pod 的步骤，以及每一步交给哪个接口
flowchart TB
    A["<b>准入与资源准备</b><br/>• device plugin：Allocate 拿注入指令<br/>• DRA：NodePrepareResources 拿 CDI 设备名"]
    B["<b>挂卷（CSI）</b><br/>• kubelet 调 CSI 节点插件<br/>• NodeStageVolume / NodePublishVolume"]
    C["<b>建沙箱（CRI：RunPodSandbox）</b><br/>• containerd 建网络命名空间<br/>• 调 CNI 插件配网卡：Multus 接第二张网卡"]
    D["<b>拉镜像（CRI：PullImage）</b><br/>• 镜像不在本地时才拉"]
    E["<b>建容器（CRI：CreateContainer）</b><br/>• 带上挂载、环境变量、CDI 设备名<br/>• RuntimeClass 决定用哪个底层运行时"]
    F["<b>启动容器（CRI：StartContainer）</b>"]
    A --> B --> C --> D --> E --> F
    classDef ext fill:#fff8e1,stroke:#f9a825;
    class A,B,C,E ext;
```

**说明**：

- **网络在沙箱里配，不在容器里配。**一个 Pod 的几个容器共享一个沙箱（一个网络命名空间），所以 CNI 只在建沙箱时调一次；CNI 由 containerd 调用，kubelet 并不直接接触网络插件。
- **设备在建容器时进去。**注入指令（环境变量、CDI 设备名）在第一步就拿到了，随 `CreateContainer` 请求交给 containerd。
- **RuntimeClass 选底层运行时。**Pod 写 `runtimeClassName: nvidia`，containerd 就用名为 `nvidia` 的运行时配置，通常指向 NVIDIA 的容器运行时包装器；走 CDI 时不再需要它（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的[「容器起不来」](/gpu-in-containers-driver-cuda-device-plugin.html#四容器起不来四层栈与-container-toolkit)一章）。

<details markdown="1"><summary>源码与字段：CRI、RuntimeClass 与插件注册</summary>

- CRI 在 Kubernetes v1.37.0 的 `staging/src/k8s.io/cri-api/pkg/apis/runtime/v1/api.proto`：`service RuntimeService`（`RunPodSandbox`、`CreateContainer`、`StartContainer` 等）与 `service ImageService`（`PullImage` 等）；`ContainerConfig` 里的 `CDI_devices` 字段（`message CDIDevice`）就是 CDI 设备名的去处。
- RuntimeClass 在 `staging/src/k8s.io/api/node/v1/types.go`：`RuntimeClass.Handler` 是 containerd 配置里运行时的名字；`Overhead`、`Scheduling` 可以给这类 Pod 加额外开销和节点选择。
- 节点插件向 kubelet 报到有两种方式：device plugin 调 `/var/lib/kubelet/device-plugins/kubelet.sock` 的 `Register`；DRA 驱动和 CSI 节点插件把自己的 socket 放进 `/var/lib/kubelet/plugins_registry/`，由 kubelet 的插件管理器（`pkg/kubelet/pluginmanager/pluginwatcher`）发现。CNI 不向 kubelet 报到：containerd 读 `/etc/cni/net.d/` 下的配置和 `/opt/cni/bin/` 下的可执行文件。

</details>

### 2. 怎么查、怎么修，以及副作用

| 现象 | 卡在哪一步 | 怎么查、怎么修 |
|---|---|---|
| `FailedCreatePodSandBox … failed to setup network` | 建沙箱：CNI | 看节点上的 CNI 配置和插件 Pod 的日志；Multus 要排在主网络插件前面（[《RDMA 进容器》](/rdma-networking-in-containers.html)） |
| `FailedMount` / `FailedAttachVolume` | 挂卷：CSI | `kubectl describe pod` 看卷名，再看 CSI 驱动的节点插件 Pod |
| `CreateContainerError`，或 Running 但容器里看不到 GPU | 建容器：注入 | 看 RuntimeClass、CDI 声明文件、Container Toolkit（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的[「容器起不来」](/gpu-in-containers-driver-cuda-device-plugin.html#四容器起不来四层栈与-container-toolkit)一章） |

Table: ContainerCreating 的三类报错

这个机制带来的新问题：**每个接口背后都有一个节点组件，版本要对得上。**containerd 要支持 CDI，CNI 插件的调用顺序要对，CSI 驱动要和存储后端的版本匹配。这些组件大多以 DaemonSet 的形式跑在节点上，这就是下一章的问题。

**小结**：Pod 到了节点上，kubelet 只是总调度：网络交给 CNI，存储交给 CSI，容器交给 CRI，设备经 CDI 进容器。卡在哪一步，看事件就能定位到哪个接口。

## 七、每台节点都要有代理：DaemonSet、节点标签与污点

**问题**：前几章的扩展点，有一半要在每台节点上跑一个进程：device plugin、DRA 驱动的节点插件、CSI 节点插件、CNI 插件的安装器、Container Toolkit、监控 exporter。新加入的 GPU 节点上缺任何一个，它的卡、网卡或卷就用不了。这是前面所有机制合起来的副作用。

**做法**：三样原生机制配合：

1. **DaemonSet**：每台（符合条件的）节点上跑一个 Pod，节点加入集群时自动补上；
2. **节点标签**：DaemonSet 用 `nodeSelector` 只选带某个标签的节点，比如只在有 NVIDIA 卡的节点上跑 GPU 组件；
3. **污点与容忍**：给 GPU 节点打污点，普通 Pod 不会被调度上来；代理和 GPU 作业带上容忍，可以上来。

**例子**：GPU Operator 依赖 NFD（Node Feature Discovery，节点特性发现）扫描 PCI 总线，给有 NVIDIA 卡的节点打上 `feature.node.kubernetes.io/pci-10de.present=true`；Operator 看到这个标签，再给节点打一组 `nvidia.com/gpu.deploy.<组件>=true`；每个组件的 DaemonSet 用对应的标签做 `nodeSelector`。一台新节点加入几分钟后，驱动、Toolkit、device plugin 就都在它上面跑起来了（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的[「每台节点都要装一遍」](/gpu-in-containers-driver-cuda-device-plugin.html#七每台节点都要装一遍gpu-operator)一章）。

| 机制 | 字段 | 作用 |
|---|---|---|
| DaemonSet | `spec.template`、`spec.updateStrategy` | 每台选中的节点一个 Pod；升级时按 `maxUnavailable` 滚动 |
| 节点标签 | Pod 的 `nodeSelector` / `nodeAffinity` | 只在有某种硬件的节点上跑 |
| 污点与容忍 | 节点的 `spec.taints`，Pod 的 `tolerations` | 不让无关的 Pod 占用 GPU 节点 |

Table: 节点代理靠的三样原生机制

### 1. 怎么查、怎么修，以及副作用

| 现象 | 原因 | 怎么查、怎么修 |
|---|---|---|
| 新节点上没有某个代理的 Pod | 节点缺 `nodeSelector` 要的标签，或代理没有容忍节点的污点 | `kubectl get ds` 看 `DESIRED` 与 `READY`；`kubectl get node --show-labels` |
| 普通 Pod 被调度到了 GPU 节点上，占着 CPU 和内存 | GPU 节点没有打污点 | 给 GPU 节点加污点，GPU 作业加容忍 |

Table: 节点代理的常见问题

这个机制带来的新问题：**升级代理等于滚动重启。**DaemonSet 升级会依次重启每台节点上的 Pod；对驱动这类组件，重启意味着节点上所有 GPU 进程都要先停（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的[「CUDA 报错」](/gpu-in-containers-driver-cuda-device-plugin.html#五cuda-报错兼容规则与核心问题)一章）。

**小结**：节点上的代理靠 DaemonSet 部署、靠标签选节点、靠污点隔开无关负载。GPU Operator 和 Network Operator 就是把这三样组合起来，自动化地装好一整套节点组件。

## 八、回顾：一个 TrainJob 从提交到容器跑起来

### 1. 全局图

把开篇那个 4 节点作业从头走一遍，每一站的扩展点和接管它的组件：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 TrainJob 从提交到容器运行经过的扩展点，以及本系列接管每个扩展点的组件
flowchart TB
    U["<b>kubectl apply TrainJob</b>"] --> API
    subgraph API["API server"]
        AD["<b>准入</b><br/>• Kueue 的 webhook 把 suspend 设为 true（第三章）"]
        ST["<b>存储</b><br/>• TrainJob 的 CRD 让它能被存下（第二章）"]
        AD --> ST
    end
    API --> CT["<b>控制器</b><br/>• Kueue：配额够了，改回 suspend: false<br/>• Trainer：TrainJob → JobSet → Job → 4 个 Pod（第二章）"]
    CT --> SCH["<b>调度器</b><br/>• NodeResourcesFit 按 nvidia.com/gpu 做减法<br/>• 或 DynamicResources 按属性选卡（第四、五章）"]
    SCH --> KL["<b>kubelet（每台节点）</b><br/>• device plugin 的 Allocate 或 DRA 的 NodePrepareResources<br/>• CSI 挂 checkpoint 卷（第五、六章）"]
    KL --> CR["<b>containerd</b><br/>• CNI：Multus 接 RDMA 网卡<br/>• CDI：8 张卡和驱动库进容器（第六章）"]
    CR --> RUN["<b>torchrun 开始训练</b>"]
    DS["<b>DaemonSet（第七章）</b><br/>• device plugin、DRA 节点插件<br/>• CSI 节点插件、CNI、Toolkit"] -.->|"部署在每台节点上"| KL
    classDef ext fill:#fff8e1,stroke:#f9a825;
    class AD,ST,CT,SCH,KL,CR,DS ext;
```

### 2. 扩展点总表

| 扩展点 | 在哪一站 | 解决什么 | 本系列的例子 | 在哪篇展开 |
|---|---|---|---|---|
| CRD + 控制器（Operator） | API server + 常驻进程 | 新的对象类型及其行为 | TrainJob、ClusterPolicy、LLMInferenceService | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)<br/>[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)<br/>[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |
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

## 九、本文小结

- **六站与六个扩展点**
  - API server：CRD 注册新对象；准入 webhook / 准入策略在写入前改写或拒绝
  - 控制器：informer 缓存 + 只存键的工作队列 + 水平触发的 Reconcile；CRD 加控制器就是 Operator
  - 调度器：每一步都是插件接口；也可以用 `schedulerName` 换调度器，或在调度前排队
  - kubelet：扩展资源只是一个整数；device plugin 让 kubelet 帮着数和分，DRA 把属性交给调度器
  - containerd：CRI 建沙箱和容器，CNI 配网卡，CDI 放设备；CSI 由 kubelet 调用挂卷
  - 每台节点：DaemonSet + 节点标签 + 污点部署节点代理
- **本系列的例子**
  - Operator：GPU Operator、Kubeflow Trainer、Kueue、Network Operator、KServe
  - webhook：Kueue 挂起作业，HAMi 改调度器
  - 调度：Volcano 换调度器，Kueue 调度前排队，DynamicResources 是内置插件
- **副作用**
  - 每个 Operator、webhook、第二调度器都是一个要运维的系统
  - 两个调度器争节点、两个插件报同一批设备、几个控制器管同一个对象，都会让账算错

## 十、自测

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

[^q0]: 依次经过六处：API server 的 CRD（`TrainJob` 能被存下）和准入 webhook（Kueue 把 `suspend` 设为 `true`）；控制器（Kueue 配额够时放行，Trainer 把 `TrainJob` 翻成 JobSet、Job 和 4 个 Pod）；调度器（`NodeResourcesFit` 按 `nvidia.com/gpu` 做减法，或 Volcano 一次放下 4 个 Pod，或 `DynamicResources` 按属性选卡）；kubelet（device plugin 的 `Allocate` 或 DRA 的 `NodePrepareResources` 拿到注入指令，CSI 挂卷）；containerd（CNI 由 Multus 接上 RDMA 网卡，CDI 把卡和驱动库放进容器）；再加上让节点组件出现在每台节点上的 DaemonSet。详见[第八章](#八回顾一个-trainjob-从提交到容器跑起来)。
[^q1]: 注册一个 CRD，API server 就能存、校验、列出 `TrainJob`；再跑一个控制器，从 informer 缓存里读它的 spec，建出 JobSet 和 Pod，写回 status。两者合起来就是 Operator，Kubeflow Trainer 就是这样做的。详见[第二章](#二k8s-里没有训练作业crd-与控制器)。
[^q2]: 用准入：API server 在写 etcd 之前先跑变更准入、再跑校验准入，外部逻辑以 webhook 或 CEL 准入策略接入。Kueue 的 mutating webhook 把作业的 `suspend` 设为 `true`，配额够了再放行；HAMi 的 webhook 改 Pod 的 `schedulerName`，并拒绝特权容器。详见[第三章](#三一提交就开跑准入-webhook-与准入策略)。
[^q3]: 三条路：在 kube-scheduler 里加插件，在 Permit 让一组 Pod 等齐再放行（v1.37 内置的 `GangScheduling` 默认关闭）；换一个调度器，Pod 写 `schedulerName: volcano`，Volcano 按 PodGroup 的 `minMember` 一起绑定；或在调度器前面排队，Kueue 在配额够之前不让作业建 Pod。详见[第四章](#四4-个-pod-只调上-3-个调度框架与第二调度器)。
[^q4]: GPU 不是 kubelet 自己数得出来的资源，只能作为扩展资源（名字 + 整数）出现在节点的 `capacity` / `allocatable` 里。device plugin 向 kubelet 报告设备列表，kubelet 替它上报数量、按设备 ID 分配；DRA 让插件把每个设备的属性发布成 `ResourceSlice`，调度器按条件挑设备。详见[第五章](#五调度器数不出-gpu扩展资源device-plugin-与-dra)。
[^q5]: kubelet 依次调用几个接口：CSI 节点插件挂卷；CRI 的 `RunPodSandbox` 建沙箱，containerd 在这里调 CNI 插件（Multus 接第二张网卡）；`PullImage` 拉镜像；`CreateContainer` 带上 device plugin 或 DRA 给出的注入指令，containerd 经 CDI 把 GPU 设备文件和驱动库放进容器。详见[第六章](#六卡在-containercreatingkubeletcri-与-cnicsicdi)。
[^q6]: 用 DaemonSet 让每台选中的节点各跑一个代理 Pod，用节点标签（如 NFD 打的 `pci-10de.present`、GPU Operator 打的 `nvidia.com/gpu.deploy.*`）选节点，用污点与容忍把无关负载挡在 GPU 节点之外。详见[第七章](#七每台节点都要有代理daemonset节点标签与污点)。
