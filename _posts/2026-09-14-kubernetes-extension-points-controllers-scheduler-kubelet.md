---
layout: post
series: ai-platform-engineering
title: "AI 平台工程（00·中）：Kubernetes 的扩展点——控制器、调度器与 kubelet"
subtitle: "Kubernetes Extension Points: Controllers, the Scheduler and the Kubelet"
tags: [Kubernetes, MLOps, AI-Infra]
catalog: true
date: 2026-09-14 12:00:00
---

[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)讲了原生对象怎么用。本系列后面的组件，Kubeflow Trainer、Kueue、Volcano、HAMi、GPU Operator、Multus，都不改 Kubernetes 的代码，而是挂在它留出来的**扩展点**上。本文先讲一个 Pod 从提交到运行经过哪些组件，再沿着这条路，逐个讲每一站的扩展点是什么、怎么工作、本系列的哪个组件用了它。Pod 停在某一站时怎么查，见[《Kubernetes 实战》](/kubernetes-in-practice-configure-verify-troubleshoot.html)。

> **一个 Pod 从提交到容器跑起来，要经过哪几个组件，各写了 Pod 的哪些字段？[^q0] 这条路上有哪些扩展点，本系列的组件各挂在哪一处？[^q1]**

全文用同一个例子：团队 `team-a` 要在 4 台 8 卡节点上用 `torchrun` 做一次 SFT，作业叫 `llama-sft`。它用 Kubeflow Trainer 的 `TrainJob` 提交，在 Kueue 的队列 `team-a` 里排队，每个 Pod 要 8 张卡、一张 RDMA 网卡和一个共享的 checkpoint 卷。每一章讲 `llama-sft` 走到这一站时，是哪个扩展点在起作用。

源码以 Kubernetes v1.37.0 为准；例子里的组件版本与总纲一致：Kubeflow Trainer v2.3.0、Kueue v0.19.4、HAMi v2.10.0、NVIDIA GPU Operator v26.7.0、KServe v0.20.0。

## 一、总览

本文按 `llama-sft` 的一个 Pod 经过的组件排序：先把整条路讲清楚（第二章），再从 API server 到节点逐站讲扩展点。每一章的结构相同：`llama-sft` 在这一站遇到了什么，这个扩展点是什么、读写哪些对象，本系列的哪些组件用了它。

| 章 | 组件 | 扩展点 | `llama-sft` 在这一站 |
|---|---|---|---|
| 二 | 全程 | 五个组件各自 watch 什么、写什么<br/>绑定（Binding）<br/>扩展组件通过哪些字段插手 | 一个 Pod 从 Job 到容器 |
| 三 | API server + 常驻进程 | CRD<br/>Controller（informer、工作队列、Reconcile）<br/>Operator 模式 | `TrainJob` 一层层变成 JobSet、Job、Pod |
| 四 | API server | 准入链<br/>mutating / validating webhook<br/>CEL 准入策略 | Kueue 在存进 etcd 之前把它挂起 |
| 五 | 调度器 | 调度框架的插件<br/>第二调度器（`schedulerName`）<br/>调度前排队（`suspend`、调度门） | 4 个 Pod 只有 3 台节点放得下 |
| 六 | kubelet | 扩展资源<br/>device plugin<br/>DRA | 调度器怎么数出每台节点有 8 张卡 |
| 七 | kubelet → containerd | CRI、RuntimeClass、CDI<br/>CNI、CSI | 卷、RDMA 网卡和 8 张卡怎样进容器 |
| 八 | 每台节点 | DaemonSet<br/>节点标签与污点 | 新加的 GPU 节点怎样装齐代理 |
| 九 | 回顾 | 对象交接<br/>扩展点总表<br/>什么时候不该自己写扩展 | 全程回顾 |
| 十 | 本文小结 | — | — |
| 十一 | 自测 | 7 道题 | — |

Table: 本文的章节安排

## 二、一个 Pod 从提交到运行

`llama-sft` 最后落成 4 个 Pod，每个 Pod 走的路一样。本章跟编号 0 的那个 Pod `llama-sft-node-0-0-x2v9q` 走一遍。它的上一级是 Job `llama-sft-node-0`，由 JobSet Controller 提交；`TrainJob` 怎样一层层变成这个 Job，第三章讲。对 API server 来说，JobSet Controller 和用 `kubectl apply` 提交 Job 的人没有区别，都只是一个客户端。

### 1. 五个组件只通过 API server 接力

从 Job 写进 API server，到编号 0 的容器跑起来，中间有五个组件依次接手。先看时间上的先后：

![一个 Pod 从提交到运行：五个组件依次读写 API server](/img/in-post/kubernetes-extension-points-pod-journey.svg)

再看它们跑在哪台机器上、各自 watch 什么、写什么：

![运行视图：五个组件跑在哪台机器上，各自 watch 什么、写什么](/img/in-post/kubernetes-extension-points-pod-journey-runtime.svg)

**说明**：

- **只有 kube-apiserver 连 etcd。**其余组件都不直接读写 etcd，也互不调用；它们和 kube-apiserver 之间各有一条长连接，一边 watch，一边写。
- **watch 带过滤条件。**kubelet 只要 `nodeName` 等于本机的 Pod，调度器只关心 `nodeName` 为空的 Pod。一个对象变了，kube-apiserver 只推给条件匹配的 watch。
- **没有"总指挥"。**每一步写进 API server 的变化，经 watch 触发下一步。任何一个组件停了，Pod 就停在它那一站；组件重启后先 List 一遍全量，再接着 watch，从停下的地方往下走。

下面五节按 ①–⑤ 逐个讲。

### 2. kube-apiserver：认证、鉴权、准入，然后存进 etcd

JobSet Controller 发来 `POST /apis/batch/v1/namespaces/default/jobs`，kube-apiserver 依次做：

1. **认证**：这个请求是谁发的。JobSet Controller 用的是它的 ServiceAccount `jobset-system/jobset-controller-manager` 的令牌；
2. **鉴权**：RBAC 规则里，这个身份有没有在 `default` 命名空间建 Job 的权限；
3. **变更准入与校验准入**：内置的准入插件和第四章讲的 webhook 依次过一遍，可以改写或拒绝；
4. **schema 校验**：字段类型对不对，必填的有没有；
5. **写 etcd**：键是 `/registry/jobs/default/llama-sft-node-0`，值是序列化后的对象。

写成功后，etcd 给这次写入一个全局递增的版本号，kube-apiserver 把它填进对象的 `metadata.resourceVersion`。kube-apiserver 自己也 watch 着 etcd，在内存里维护一份 watch 缓存；客户端的 watch 都从这份缓存里取变化，不直接压到 etcd 上。

### 3. Job Controller：按编号建 Pod

Job Controller 是 kube-controller-manager 里的一个控制循环。它 watch 到新 Job `llama-sft-node-0`，看到 `completionMode: Indexed`、`parallelism: 4`，就按编号 0–3 建 4 个 Pod。编号 0 的 Pod 存进去时是这样的（节选）：

```yaml title="Job Controller 建出的 Pod（编号 0，节选，示意）"
apiVersion: v1
kind: Pod
metadata:
  name: llama-sft-node-0-0-x2v9q
  namespace: default
  annotations:
    batch.kubernetes.io/job-completion-index: "0"
  ownerReferences:
  - kind: Job
    name: llama-sft-node-0
    controller: true
spec:
  hostname: llama-sft-node-0-0
  subdomain: llama-sft
  schedulerName: default-scheduler
  containers:
  - name: node
    resources:
      limits:
        nvidia.com/gpu: "8"
status:
  phase: Pending
```

**说明**：

- **`nodeName` 还没有。**这时 Pod 只是 etcd 里的一条记录，没有任何节点在跑它。
- **编号写在注解里。**容器里的环境变量 `PET_NODE_RANK` 从注解 `job-completion-index` 取值（第三章的图），所以 4 个 Pod 用同一个模板，各自拿到不同的 rank。
- **`ownerReferences` 指向 Job。**Job 被删时，垃圾回收器顺着它删掉这 4 个 Pod；Pod 状态变了，Job Controller 也顺着它找到所属的 Job，更新 Job 的 `status.succeeded` / `failed`。
- **不会重复建。**Job Controller 记着"已经发出、但还没在 watch 里看到"的创建请求数（expectations），没看到之前不会再建，否则 watch 稍有延迟就会多建出 Pod。

### 4. kube-scheduler：选节点，再用 Binding 绑定

kube-scheduler 也 watch 所有 Pod：`nodeName` 为空、`schedulerName` 是 `default-scheduler` 的进调度队列，已经有 `nodeName` 的记进自己的缓存，用来算每台节点已经用了多少资源。它从队列里取出 `llama-sft-node-0-0-x2v9q`，分两段处理：

1. **调度周期**：对缓存拍一个快照，逐个节点过滤（剩余的 `nvidia.com/gpu` 够不够 8、污点能不能容忍），给剩下的节点打分，选中 `node-1`。选中后先在自己的缓存里记下"这 8 张卡给它了"（assume），下一个 Pod 就不会再算上这 8 张卡；
2. **绑定周期**：异步向 Pod 的 `binding` 子资源提交一个 Binding 对象，由 kube-apiserver 改写 Pod。

调度器不直接改 Pod 的 `spec`。它提交的 Binding 和 kube-apiserver 改写前后的 Pod 是这样的：

![绑定：调度器提交的 Binding 对象，与 API server 改写前后的 Pod](/img/in-post/kubernetes-extension-points-binding.svg)

**说明**：

- **kube-apiserver 在一次原子更新里检查并改写 Pod。**[`setPodNodeAndMetadata`](https://github.com/kubernetes/kubernetes/blob/v1.37.0/pkg/registry/core/pod/storage/storage.go) 依次检查：Pod 没在删除、`nodeName` 还是空的、`schedulingGates` 为空；都满足才写入 `nodeName`，并把 `PodScheduled` 设为 True。
- **`nodeName` 写一次就不能改。**一个 Pod 一旦绑定，只能删了重建，不能"迁移"到别的节点。两个调度器先后绑定同一个 Pod，后到的会被拒绝。
- **"已绑定"等于"`nodeName` 已写入"。**后面讲 Volcano、Kueue 时说"Pod 还没绑定"，就是停在这一步之前。
- **过滤和打分的每一步都是扩展点。**第五章讲调度框架。

### 5. kubelet：把 Pod 变成容器

`node-1` 上的 kubelet watch 的是 `spec.nodeName=node-1` 的 Pod，绑定一写进去，它就收到了 `llama-sft-node-0-0-x2v9q`。kubelet 给每个 Pod 一个独立的工作协程，按顺序做：

1. **准入**：本机的 CPU、内存、`nvidia.com/gpu` 还够不够（调度器的缓存可能和节点实际情况不一致），够就由 device plugin 那条路挑出 8 张卡的 ID（第六章）；
2. **挂卷**：checkpoint 卷由 CSI 驱动挂到节点上的目录；
3. **建沙箱**：经 CRI 让 containerd 建沙箱，containerd 调 CNI 插件配网卡，Pod 拿到 IP；
4. **拉镜像、建容器、启动容器**：建容器时带上卷的挂载、环境变量和 8 张卡的设备。

后三步每一步交给哪个接口、由什么组件实现，是第七章的内容。

### 6. kubelet 回写 status

容器跑起来以后，kubelet 经 CRI 读到容器状态，把它写回 Pod 的 `status`（PATCH `status` 子资源）。编号 0 的 Pod 就绪后，`status` 是这样的（节选）：

```yaml title="kubelet 写回的 Pod status（节选，示意）"
status:
  phase: Running
  podIP: 10.244.1.23
  conditions:
  - type: PodScheduled             # 调度器绑定时由 kube-apiserver 写入
    status: "True"
  - type: PodReadyToStartContainers  # 沙箱和网络建好
    status: "True"
  - type: Initialized              # init 容器都跑完了
    status: "True"
  - type: ContainersReady          # 所有容器都通过了 readiness probe
    status: "True"
  - type: Ready
    status: "True"
  containerStatuses:
  - name: node
    ready: true
    restartCount: 0
    state:
      running:
        startedAt: "2026-09-14T04:12:31Z"
```

之后 kubelet 持续跑 probe、看容器有没有退出，状态一变就再写一次。Job Controller 经 watch 看到 Pod 成功或失败，更新 Job 的 `status`；JobSet、Trainer 再往上一层层汇总（第三章）。

### 7. Pod 上的字段：扩展组件从哪里插手

扩展组件很少去改 Kubernetes 组件本身，它们大多是在上面这条路上写某几个字段，让某一站停下、换人处理，或者多做一件事：

| 字段 | 谁写 | 影响哪一站 | 效果 |
|---|---|---|---|
| 作业的 `spec.suspend` | Kueue 的 webhook 和控制器 | ① 之前 | 下游对象跟着挂起，一个 Pod 都没有 |
| `spec.schedulingGates` | Kueue 的 webhook（管单独的 Pod 时） | ④ | Pod 已经存在，但不进调度队列，也不能被绑定 |
| `spec.schedulerName` | 用户，或 HAMi 的 webhook | ④ | 默认调度器不处理，换另一个调度器 |
| `resources.limits` 里的扩展资源 | 用户 | ④ ⑤ | 调度器按数量过滤节点；kubelet 分配具体设备 |
| `spec.resourceClaims` | 用户或控制器 | ④ ⑤ | 调度器的 DynamicResources 按属性挑设备 |
| `spec.runtimeClassName` | 用户 | ⑤ | containerd 换一个底层运行时 |
| 注解 `k8s.v1.cni.cncf.io/networks` | 用户 | ⑤ | Multus 给 Pod 多接一张网卡 |

Table: Pod 和作业上与扩展点相关的字段

拿 `llama-sft` 看其中三个：

**例 1：`suspend`，停在 ① 之前。**`llama-sft` 提交时带着队列标签，Kueue 的 webhook 把 `TrainJob` 的 `spec.suspend` 设成 `true`。Trainer Controller 照样建出 JobSet，但 JobSet 也带着 `suspend: true`，JobSet Controller 不会让它的 Job 建出 Pod。队列 `team-a` 的配额够了，Kueue 把 `suspend` 改回 `false`，整条链才开始往下走。排队期间集群里没有 Pod，也就不占卡。

**例 2：调度门，停在绑定之前。**如果 `team-a` 不用 `TrainJob`，而是直接提交 4 个裸 Pod，就没有 `suspend` 可用。Kueue 的做法是在 Pod 创建时由 webhook 加上调度门：

```yaml title="带着调度门的 Pod（节选）"
spec:
  schedulingGates:
  - name: kueue.x-k8s.io/admission
```

这样的 Pod 已经在 etcd 里，但调度器的 PreEnqueue 不让它进队列，`kubectl get pod` 显示 `SchedulingGated`；就算别的程序直接提交 Binding，kube-apiserver 也会因为 `schedulingGates` 不为空而拒绝（上面第 4 节的检查 ③）。Kueue 放行时把这一项删掉，Pod 才进入调度队列。调度门只能删、不能加：Pod 创建之后，谁也不能再给它加一道门。

**例 3：`schedulerName`，在 ④ 换人。**HAMi 的 webhook 看到 Pod 申请了 `nvidia.com/gpumem`（按显存申请的一份 GPU），就把 `schedulerName` 改成 HAMi 自己的调度器。默认调度器只处理 `schedulerName` 指向自己的 Pod，于是这个 Pod 由 HAMi 的调度器来选节点、提交 Binding。Volcano 也是这样接管 Pod 的。

这三个例子对应第五章的三条路：调度前排队（`suspend`、调度门）、第二调度器（`schedulerName`），以及调度器插件。

### 8. 小结

- 一个 Pod 依次经过 kube-apiserver、Job Controller、kube-scheduler、kubelet、containerd；每个组件只 watch 自己关心的对象，做决定，再写回 kube-apiserver。
- 调度器通过 Binding 写入 `nodeName`；kube-apiserver 检查调度门和 `nodeName`，原子地完成绑定，`nodeName` 之后不能再改。
- 扩展组件大多通过 `suspend`、`schedulingGates`、`schedulerName`、资源请求、`runtimeClassName` 这些字段，让 Pod 在某一站停下或换人处理。

## 三、API 扩展：CRD、Controller 与 Operator

### 1. 用 Indexed Job 跑 torchrun 要自己写多少东西

第二章的 Job `llama-sft-node-0` 不是 `team-a` 手写的。如果只用原生对象，`team-a` 要自己写一个 Indexed Job 和一个 headless Service，还要把 `torchrun` 需要的参数一个个接上：

```yaml title="只用原生对象跑 llama-sft：headless Service + Indexed Job（节选）"
apiVersion: v1
kind: Service
metadata:
  name: llama-sft
spec:
  clusterIP: None                  # headless：只给每个 Pod 一个 DNS 名字
  selector:
    job-name: llama-sft
---
apiVersion: batch/v1
kind: Job
metadata:
  name: llama-sft
spec:
  completionMode: Indexed
  completions: 4
  parallelism: 4
  template:
    spec:
      subdomain: llama-sft         # Pod 的 DNS 名：llama-sft-<编号>.llama-sft
      restartPolicy: Never
      containers:
      - name: node
        image: pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime
        command: ["torchrun", "train.py"]
        env:
        - name: PET_NNODES
          value: "4"
        - name: PET_NPROC_PER_NODE
          value: "8"
        - name: PET_NODE_RANK
          valueFrom:
            fieldRef:
              fieldPath: metadata.annotations['batch.kubernetes.io/job-completion-index']
        - name: PET_MASTER_ADDR
          value: llama-sft-0.llama-sft
        - name: PET_MASTER_PORT
          value: "29500"
        resources:
          limits:
            nvidia.com/gpu: 8
```

**说明**：

- **`torchrun` 从 `PET_` 开头的环境变量读参数。**`PET_NNODES` 是节点数，`PET_NPROC_PER_NODE` 是每个节点起几个进程（一卡一个），`PET_NODE_RANK` 是本节点的编号，`PET_MASTER_ADDR` / `PET_MASTER_PORT` 是编号 0 那台的地址，所有节点都去那里会合。
- **每个团队都要写一遍。**节点数改成 8，要同时改 `completions`、`parallelism`、`PET_NNODES` 三处，`PET_NPROC_PER_NODE` 也要和卡数对上；换一个作业名，Service 名、`subdomain`、`MASTER_ADDR` 都要跟着改。
- **原生对象不懂"训练作业"。**一个 Pod 失败后要不要整组重启、作业算不算成功、要不要先跑一个下载数据集的初始化步骤，Job 都不管。

想让用户只写"用哪个模板、几个节点、每节点几张卡"，就需要一种新的对象类型。新增一种对象，需要两样东西：

1. **让 API server 认识它**：能存、能校验、`kubectl get` 能列出来。CRD（CustomResourceDefinition，自定义资源定义）做这一样；
2. **让某个程序看到它就去干活**：Controller 做这一样。它不停比对对象里写的期望和集群的实际状态，差什么补什么。

### 2. CRD：让 API server 认识 TrainJob

CRD 本身也是一个对象。Kubeflow Trainer 安装时会建 `trainjobs.trainer.kubeflow.org` 这个 CRD，去掉 6000 多行的字段说明，骨架是这样：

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

示例只保留 `spec.trainer.numNodes`，不要用它替换官方 CRD。装好 CRD 后，API server 多出一组 URL `/apis/trainer.kubeflow.org/v1alpha1/namespaces/<ns>/trainjobs`，`team-a` 就可以提交 `llama-sft` 了：

```yaml title="llama-sft：用 TrainJob 写的 4 节点 torchrun 作业"
apiVersion: trainer.kubeflow.org/v1alpha1
kind: TrainJob
metadata:
  name: llama-sft
  namespace: default
  labels:
    kueue.x-k8s.io/queue-name: team-a   # 第四章：交给 Kueue 排队
spec:
  runtimeRef:
    name: torch-distributed   # 一个 ClusterTrainingRuntime，里面是 torchrun 的模板
  trainer:
    numNodes: 4
    resourcesPerNode:
      limits:
        nvidia.com/gpu: 8
```

和上一节的 Indexed Job 比，Service、`subdomain`、`PET_` 环境变量都不用写了。但如果集群里只装了 CRD、没跑 Trainer 的控制器，提交后会是这样：

1. API server 按 schema 校验，`numNodes` 写成字符串会被拒绝；
2. 校验通过就存进 etcd，键是 `/registry/trainer.kubeflow.org/trainjobs/default/llama-sft`；
3. `kubectl get trainjobs` 能看到它，`kubectl describe` 能看字段；
4. 没有 JobSet，没有 Job，没有 Pod。

**说明**：API server 对 CRD 只做存和校验。`TrainJob` 里写的"4 个节点、每节点 8 卡"是期望，要有一个程序把它变成 Pod，这就是 Controller。

### 3. Controller：比对期望与实际，差什么补什么

Trainer 的控制器是一个常驻进程（`kubeflow-system` 命名空间里的一个 Deployment），里面跑着若干控制循环。它不直接从 etcd 读数据，而是在本地维护一份对象的缓存，再用一个只存键的工作队列决定下一个处理谁：

![控制器读写的数据结构：informer 缓存、工作队列与 Reconcile](/img/in-post/kubernetes-extension-points-controller-loop.svg)

`llama-sft` 提交后，控制器里依次发生：

1. **informer 收到事件。**Reflector 启动时先 List 一次拿到全部 `TrainJob`，之后一直 Watch；`llama-sft` 一创建，Watch 推来一个 ADDED 事件，进 RealFIFO，再落进本地缓存 `threadSafeMap`，键是 `default/llama-sft`；
2. **键进工作队列。**事件处理函数只把键 `default/llama-sft` 放进队列，不放对象；
3. **一个 worker 取出键，调 Reconcile。**Reconcile 按键从本地缓存读出 `llama-sft` 的当前全貌，和集群里实际有的对象比较，缺什么就向 API server 建什么；
4. **写回的变化再触发下一轮。**控制器建出的 JobSet 经 Watch 回到缓存，JobSet 的状态变了，又会把 `default/llama-sft` 放回队列，直到期望和实际一致。

**说明**：

- **队列里只有键，没有对象。**同一个 `TrainJob` 连改三次，队列里也只有一个 `default/llama-sft`：键还在 `dirty` 集合里时，再加一次不会重复入队。
- **Reconcile 读的是当前全貌，不是事件。**它不关心"刚才改了哪个字段"，只比较"spec 要什么"和"集群里有什么"。这叫水平触发（level-triggered）：漏掉一个事件也没关系，下一次 Reconcile 会补上；控制器重启后把所有对象过一遍，也能接着干。
- **写操作都发给 API server。**创建 JobSet、更新 status 都走 API server，和第二章的 Job Controller 一样。

Deployment、Job、DaemonSet 的 Controller 打包在 kube-controller-manager 里，用的是同一套机制；Trainer、JobSet、Kueue 的控制器只是装在别的进程里。

### 4. 从 TrainJob 到 Pod：三个控制器接力

`llama-sft` 到 Pod 中间隔着三层对象，每一层由一个控制器建出下一层：

![llama-sft 的对象链：TrainJob → JobSet → Job → Pod](/img/in-post/kubernetes-extension-points-object-chain.svg)

**说明**：

- **Trainer Controller 管 TrainJob → JobSet。**它读 `runtimeRef` 指向的 `ClusterTrainingRuntime` `torch-distributed`，把里面的 JobSet 模板和 `TrainJob` 的字段合在一起：`numNodes: 4` 变成 Job 的 `parallelism` 和 `completions`，`resourcesPerNode` 变成容器的 `resources`，再注入 `PET_` 环境变量。
- **JobSet Controller 管 JobSet → Job 和 Service。**`replicatedJobs` 里每一项、每个副本建一个 Job，名字是 `<JobSet 名>-<replicatedJob 名>-<副本号>`，所以是 `llama-sft-node-0`；同时建一个和 JobSet 同名的 headless Service。
- **Job Controller 管 Job → Pod。**就是第二章的第 ② 步。Pod 的 hostname 是 `llama-sft-node-0-<编号>`，加上 `subdomain` 就是 DNS 名 `llama-sft-node-0-0.llama-sft`，这正是 `PET_MASTER_ADDR` 的值。
- **`ownerReferences` 把四层串起来。**删 `llama-sft`，垃圾回收器沿这条链把 JobSet、Service、Job、Pod 都删掉。反过来，每个控制器都 watch 自己建出的对象：Pod 失败，Job 的 status 变，JobSet 的 status 变，`TrainJob` 的 status 跟着变。

第 2 节那个 `TrainJob` 就是这样"触发"出 4 个 Pod 的：提交只是存进 etcd，后面每一层都是一个控制器看到上一层，建出下一层。

### 5. Operator 模式：以 Kubeflow Trainer 为例

Trainer Controller 的 Reconcile 去掉日志和截止时间的处理，是这样的：

```go title="TrainJobReconciler.Reconcile（Kubeflow Trainer v2.3.0，节选）"
func (r *TrainJobReconciler) Reconcile(
	ctx context.Context, req ctrl.Request,
) (ctrl.Result, error) {
	var trainJob trainer.TrainJob
	// !ref tj-get
	if err := r.client.Get(ctx, req.NamespacedName, &trainJob); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	prevTrainJob := trainJob.DeepCopy()

	var err error
	// !ref tj-runtime +1
	runtimeRefGK := jobruntimes.RuntimeRefToRuntimeRegistryKey(trainJob.Spec.RuntimeRef)
	runtime, ok := r.runtimes[runtimeRefGK]
	if !ok {
		err = fmt.Errorf("unsupported runtime: %s", runtimeRefGK)
	} else if !trainjob.IsTrainJobFinished(&trainJob) {
		// !ref tj-objects
		err = r.reconcileObjects(ctx, runtime, &trainJob)
	}

	setSuspendedCondition(&trainJob)
	// !ref tj-status
	if statusErr := setTrainJobStatus(ctx, runtime, &trainJob); statusErr != nil {
		err = errors.Join(err, statusErr)
	}
	// !ref tj-patch +3
	if !equality.Semantic.DeepEqual(trainJob.Status, prevTrainJob.Status) {
		err = errors.Join(err, r.client.Status().Patch(
			ctx, &trainJob, client.MergeFrom(prevTrainJob)))
	}
	return ctrl.Result{}, err
}

func (r *TrainJobReconciler) reconcileObjects(
	ctx context.Context,
	runtime jobruntimes.Runtime,
	trainJob *trainer.TrainJob,
) error {
	// !ref tj-new
	objects, err := runtime.NewObjects(ctx, trainJob)
	if err != nil {
		return err
	}
	for _, object := range objects {
		// !ref tj-apply +1
		err := r.client.Apply(ctx, object,
			client.FieldOwner("trainer"), client.ForceOwnership)
		if err != nil {
			return err
		}
	}
	return nil
}
```

一次 Reconcile 做五件事：

1. [按键读出 `TrainJob`](#tj-get)：读的是本地缓存；对象已被删掉就直接返回；
2. [按 `runtimeRef` 找到 runtime](#tj-runtime)：`torch-distributed` 对应 torch 这一套插件；
3. [让 runtime 渲染出下游对象](#tj-new)：模板 + `TrainJob` 字段 + torch 插件注入的 `PET_` 环境变量（[`torch.go`](https://github.com/kubeflow/trainer/blob/v2.3.0/pkg/runtime/framework/plugins/torch/torch.go)），得到一个 JobSet；
4. [用 Server-Side Apply 提交](#tj-apply)：不管 JobSet 已经存在还是第一次建，都是"把它改成这个样子"，所以 Reconcile 跑多少次结果都一样；挂起时（第四章）JobSet 也带着 `suspend: true`，不会往下建 Pod；
5. [从 JobSet 的状态算出 `TrainJob` 的状态](#tj-status)，[有变化才写回 `status` 子资源](#tj-patch)。

这就是 Operator 模式：**把某个领域里人工要做的操作，写成一个 Controller 的调和逻辑。**手写 Indexed Job 时，`team-a` 要自己算 `PET_MASTER_ADDR`、自己保证三处节点数一致、自己看 4 个 Pod 判断作业成没成功；Trainer 把这些都写进了 runtime 插件和 Reconcile，用户只描述"要什么"。判断一个组件是不是 Operator，看它有没有这样一个调和领域对象的控制器，和名字里带不带 Operator 无关。

本系列里的其他 Operator 都是同一个形状：一个 CRD 描述期望，一个 Controller 把期望翻成原生对象或节点上的动作。

| Operator | 它注册的对象 | 控制器做什么 | 在哪篇展开 |
|---|---|---|---|
| NVIDIA GPU Operator | `ClusterPolicy` | 在每台 GPU 节点上按顺序装驱动、Container Toolkit、device plugin、GFD、[DCGM Exporter](# "tip: DCGM 是 Data Center GPU Manager，NVIDIA 的 GPU 监控组件；DCGM Exporter 把利用率、显存、错误等指标暴露给 Prometheus。")，逐个验证 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| Kubeflow Trainer | `TrainJob`<br/>`TrainingRuntime` / `ClusterTrainingRuntime` | 按 runtime 模板把 `TrainJob` 翻成 JobSet，填好 `torchrun` 的参数 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| Kueue | `ClusterQueue` / `LocalQueue`<br/>`Workload` | 给每个作业建一个 `Workload`，配额够时放行 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| NVIDIA Network Operator | `NicClusterPolicy` | 在节点上装 [RDMA](# "tip: Remote Direct Memory Access，远程直接内存访问：网卡直接读写另一台机器的内存，不经过对方 CPU，多机训练的 NCCL 通信靠它。") 驱动、RDMA device plugin、[Multus](# "tip: 一个 CNI 插件：本身不配网络，而是依次调用几个别的 CNI 插件，让一个 Pod 有多张网卡。") | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| KServe | `LLMInferenceService` | 把一个模型服务翻成推理副本、Service 和路由 | [《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html) |

Table: 本系列用到的 Operator

### 6. 小结

- CRD 让 API server 多认识一种对象，只负责存和校验；只装 CRD，`TrainJob` 会一直躺在 etcd 里。
- Controller 用 informer 缓存和只存键的工作队列驱动 Reconcile，把实际推向期望；`llama-sft` 经 Trainer、JobSet、Job 三个控制器，一层层变成 4 个 Pod，`ownerReferences` 把各层串起来。
- 把领域知识（`torchrun` 的参数怎么填、作业怎样算成功）写进 Controller 的调和逻辑，就是 Operator 模式。

## 四、准入：在对象存进去之前改写或拒绝

### 1. 为什么控制器来不及

控制器在对象存进 etcd 之后才看到它。这时作业自己的控制器（Job Controller、Trainer）也看到了，已经开始建 Pod，平台的控制器再去挂起就晚了。要在写进去之前改写或拒绝，只能插在 API server 处理请求的路上，这就是准入（admission）：API server 在认证、鉴权之后、写 etcd 之前，先跑变更（mutating）阶段，可以改对象；再跑校验（validating）阶段，只能放行或拒绝。外部逻辑有两种接法：webhook，API server 调一个 HTTPS 服务；准入策略，用 [CEL](# "tip: Common Expression Language，一种只能求值、不能循环的小型表达式语言，K8s 用它写校验规则和选择条件。") 表达式写规则，在 API server 进程里直接求值。

**例子**：`llama-sft` 带着标签 `kueue.x-k8s.io/queue-name: team-a` 提交。Kueue 的 mutating webhook 在它写进 etcd 之前把 `spec.suspend` 改成 `true`，所以存进去的 `llama-sft` 从第一刻起就是挂起的。Trainer 建出的 JobSet 跟着挂起，一个 Pod 都没有；Kueue 等队列 `team-a` 的配额够了，再把 `suspend` 改回 `false`，作业这才真正开始。如果改由 Kueue 的控制器在存进去之后再去挂起，Trainer 可能已经抢先建出了 JobSet 和 Pod。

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

### 3. 一次 webhook 调用：注册、请求与应答

Kueue 安装时会建一个 `MutatingWebhookConfiguration`，里面有一项专管 `TrainJob`：

```yaml title="Kueue 为 TrainJob 注册的 mutating webhook（Kueue v0.19.4，节选）"
apiVersion: admissionregistration.k8s.io/v1
kind: MutatingWebhookConfiguration
metadata:
  name: kueue-mutating-webhook-configuration
webhooks:
- name: mtrainjob.kb.io
  rules:                                # 拦哪些请求
  - apiGroups: ["trainer.kubeflow.org"]
    apiVersions: ["v1alpha1"]
    operations: ["CREATE"]
    resources: ["trainjobs"]
  clientConfig:                         # 调谁
    service:
      name: kueue-webhook-service
      namespace: kueue-system
      path: /mutate-trainer-kubeflow-org-v1alpha1-trainjob
  failurePolicy: Fail                   # 调不通时拒绝请求
  sideEffects: None
  admissionReviewVersions: ["v1"]
```

`llama-sft` 的创建请求匹配 `rules`，kube-apiserver 就把整个对象包进一个 `AdmissionReview`，用 HTTPS POST 给 `kueue-system/kueue-webhook-service` 的这个路径。Kueue 回的应答里带一个 JSON Patch：

```json title="Kueue 对 llama-sft 的应答（示意，patch 解码后）"
{
  "apiVersion": "admission.k8s.io/v1",
  "kind": "AdmissionReview",
  "response": {
    "uid": "<与请求里的 uid 相同>",
    "allowed": true,
    "patchType": "JSONPatch",
    "patch": [{"op": "add", "path": "/spec/suspend", "value": true}]
  }
}
```

**说明**：

- **patch 在线上是 base64 编码的字符串。**上面为了好读写成了解码后的样子。kube-apiserver 把它应用到对象上，再交给下一个 mutating webhook。
- **`allowed: false` 就是拒绝。**这时应答里带一个 `status.message`，`kubectl apply` 会原样显示给用户。
- **`failurePolicy` 管调不通的情况。**`Fail`：Kueue 的 Pod 挂了，所有 `TrainJob` 都提交不进去；`Ignore`：照常存进去，但没被挂起，会绕过排队直接开跑。Kueue 选的是 `Fail`，宁可提交失败，也不让作业绕过配额。
- **webhook 在每个匹配请求的关键路径上。**它慢，提交就慢；所以 `rules` 只写需要拦的资源和操作。

### 4. CEL 准入策略：不写服务也能拦

有些规则只是检查几个字段，不值得为它跑一个 HTTPS 服务。比如平台要求 `team-a`、`team-b` 提交的 `TrainJob` 都必须带队列标签，否则会绕过 Kueue。写成 ValidatingAdmissionPolicy 是这样：

```yaml title="要求 TrainJob 带队列标签的 ValidatingAdmissionPolicy"
apiVersion: admissionregistration.k8s.io/v1
kind: ValidatingAdmissionPolicy
metadata:
  name: trainjob-needs-queue
spec:
  failurePolicy: Fail
  matchConstraints:
    resourceRules:
    - apiGroups: ["trainer.kubeflow.org"]
      apiVersions: ["v1alpha1"]
      operations: ["CREATE"]
      resources: ["trainjobs"]
  validations:
  - expression: >-
      has(object.metadata.labels) &&
      'kueue.x-k8s.io/queue-name' in object.metadata.labels
    message: "TrainJob 必须带 kueue.x-k8s.io/queue-name 标签"
---
apiVersion: admissionregistration.k8s.io/v1
kind: ValidatingAdmissionPolicyBinding
metadata:
  name: trainjob-needs-queue
spec:
  policyName: trainjob-needs-queue
  validationActions: [Deny]
```

**说明**：

- **策略和绑定分开。**Policy 写规则，Binding 决定在哪生效、违反了怎么办（`Deny` 拒绝，`Warn` 只给警告，`Audit` 只记审计日志）。Binding 还可以加 `matchResources.namespaceSelector`，只对团队的命名空间生效。
- **`object` 是提交的对象。**表达式在 kube-apiserver 进程里求值，没有网络调用，也就没有"服务挂了怎么办"的问题。
- **改写用 MutatingAdmissionPolicy。**它能用 CEL 写出和上一节一样的 patch；Kueue 的挂起逻辑要查队列配置，仍然用 webhook。

### 5. 本系列里的两个 webhook

**Kueue：先挂起，再放行。**Kueue 为它管的每种作业类型（Job、JobSet、`TrainJob`、`RayJob` 等）注册一个 mutating webhook。对象带着队列标签提交时，webhook 把 `suspend` 设成 `true`；作业自己的控制器看到 suspend，就不让下游建出 Pod。这样排队期间集群里没有 Pod，也就不占卡。细节在[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。

**HAMi：改调度器，顺带把关。**HAMi 的 webhook 拦的是 Pod。Pod 申请了 HAMi 管的资源（如 `nvidia.com/gpumem`，按显存申请的一份 GPU）时，webhook 做三件事：

1. 把 `spec.schedulerName` 改成 HAMi 自己的调度器，让这个 Pod 由 HAMi 来调；
2. 容器是特权容器时直接拒绝：特权容器能看到整张卡，会绕过切分；
3. 超出命名空间的 ResourceQuota 时拒绝。

一个 webhook 里既改又拦是可以的：mutating webhook 除了返回改写，也可以直接拒绝请求。细节在[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)。

### 6. 小结

- 准入在写 etcd 之前运行：先 mutating 改写，再 validating 放行或拒绝。
- 外部逻辑可以是 webhook（API server 用 `AdmissionReview` 调一个服务，应答里带 JSON Patch 或拒绝），也可以是 CEL 准入策略（进程内求值，少一个要运维的服务）。
- webhook 在每个匹配的写请求的关键路径上：`failurePolicy` 决定它调不通时是拒绝请求还是跳过检查。

## 五、调度器：调度框架、第二调度器与调度前排队

### 1. 默认调度器一次只调一个 Pod

kube-scheduler 的调度单元是一个 Pod。它从队列里取出一个 Pod，给它选一个节点，再取下一个，不知道几个 Pod 属于同一个作业。

**例子**：Kueue 放行 `llama-sft` 时，集群里 4 台 GPU 节点的卡是这样用的：

| 节点 | 可分配的 `nvidia.com/gpu` | 已被别的 Pod 占用 | 剩余 | `llama-sft` 的 Pod 放到哪 |
|---|---:|---:|---:|---|
| node-1 | 8 | 0 | 8 | 编号 0 |
| node-2 | 8 | 0 | 8 | 编号 1 |
| node-3 | 8 | 0 | 8 | 编号 2 |
| node-4 | 8 | 4 | 4 | 放不下 |

Table: llama-sft 放行时 4 台 GPU 节点的剩余卡数

调度器依次处理 4 个 Pod：前 3 个各自找到一台有 8 张空卡的节点，绑定、建容器；编号 3 的 Pod 哪台都放不下，留在 Pending。`torchrun` 要等 4 个节点都到齐才开始，于是 3 台节点的 24 张卡被占着空等，直到 node-4 上那个用 4 张卡的 Pod 结束。Kueue 按配额放行时只算了总数（32 张卡的配额够），不知道剩余的卡分散在哪几台节点上。

改变调度行为有三条路：

1. **在 kube-scheduler 里加插件**：调度的每一步都是一个扩展点，插件可以在某一步否决、打分，或让 Pod 在绑定前等着；
2. **另起一个调度器**：Pod 用 `spec.schedulerName` 指定由谁来调；
3. **在调度器前面排队**：作业凑齐资源之前不建 Pod（`suspend`），或 Pod 建出来但带着调度门不进队列；放行以后仍由默认调度器放置。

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

不重新编译时能改的是配置。比如想让调度器把 GPU 尽量往已经在用的节点上堆，给多机作业留出整台空节点，可以把 `NodeResourcesFit` 的打分策略改成 `MostAllocated`：

```yaml title="KubeSchedulerConfiguration：按 GPU 装箱打分"
apiVersion: kubescheduler.config.k8s.io/v1
kind: KubeSchedulerConfiguration
profiles:
- schedulerName: default-scheduler
  pluginConfig:
  - name: NodeResourcesFit
    args:
      scoringStrategy:
        type: MostAllocated        # 默认是 LeastAllocated：往最空的节点放
        resources:
        - name: nvidia.com/gpu
          weight: 1
```

在上表的情况下再来一个 4 卡的小作业：默认的 `LeastAllocated` 会把它放到 node-1 这样的空节点上，整机又少一台；`MostAllocated` 把它放到 node-4，正好用满，3 台整机留给多机作业。

### 3. 三条路的对比

| 做法 | 改了什么 | 本系列的例子 | 代价 |
|---|---|---|---|
| 调度器插件 | kube-scheduler 的二进制和配置 | `DynamicResources`（DRA）<br/>`GangScheduling`（v1.37 Beta） | 要自己编译、随 K8s 版本升级 |
| 第二调度器 | Pod 的 `schedulerName` | Volcano<br/>HAMi 的调度器 | 和默认调度器争同一批节点 |
| 调度前排队 | 作业的 `suspend`，或 Pod 的 `schedulingGates` | Kueue | 放行之后仍可能放不下（碎片、污点） |

Table: 改变调度行为的三条路

**例子**：用 Volcano 时，`llama-sft` 的 4 个 Pod 都写 `schedulerName: volcano`，并通过注解 `scheduling.k8s.io/group-name: llama-sft` 属于同一个 PodGroup：

```yaml title="Volcano 的 PodGroup：4 个 Pod 凑齐才放行"
apiVersion: scheduling.volcano.sh/v1beta1
kind: PodGroup
metadata:
  name: llama-sft
spec:
  minMember: 4          # 至少 4 个 Pod 同时放得下才调度
  queue: default
```

上面那种只剩 3 台节点放得下的情况，Volcano 一个 Pod 都不绑定，24 张卡留给别的作业。满足成组条件后，Pod 的 API 绑定仍是逐个进行，不是一次原子事务。成组调度、队列和拓扑感知在[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)展开。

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

**例子**：`llama-sft` 的每个 Pod 写了 `nvidia.com/gpu: 8`。node-1 上的 NVIDIA device plugin 跑起来之前，node-1 的状态里没有这一项，4 个 Pod 一个都调度不上；跑起来以后，node-1 的状态变成这样（节选）：

```yaml title="node-1 的 status：device plugin 上报后多出 nvidia.com/gpu（节选，示意）"
status:
  capacity:
    cpu: "96"
    memory: 1056Gi
    nvidia.com/gpu: "8"       # device plugin 报给 kubelet，kubelet 写进来
  allocatable:
    cpu: "95"
    memory: 1040Gi
    nvidia.com/gpu: "8"
```

调度器做的只是减法：`allocatable` 的 8，减去已绑定到 node-1 的 Pod 请求的总数，够 8 就过滤通过。至于是哪 8 张卡、怎么放进容器，是 Pod 绑定到 node-1 以后 kubelet 和插件之间的事：

```mermaid
%% 图：device plugin 与 kubelet 的一次往来：注册、上报 8 张卡、为 llama-sft 的 Pod 分配
sequenceDiagram
    participant DP as NVIDIA device plugin（node-1）
    participant K as kubelet（node-1）
    participant A as kube-apiserver
    DP->>K: Register：资源名 nvidia.com/gpu，socket nvidia-gpu.sock
    K->>DP: ListAndWatch
    DP-->>K: 8 个设备 ID，都是 Healthy
    K->>A: 更新 node-1 的 status：nvidia.com/gpu 为 8
    Note over K: Pod llama-sft-node-0-0-x2v9q 绑定到 node-1
    K->>K: Device Manager 挑出 8 个空闲设备 ID，记进检查点文件
    K->>DP: Allocate（8 个设备 ID）
    DP-->>K: 注入指令：环境变量、设备文件或 CDI 设备名
    Note over K: 建容器时把注入指令交给 containerd（第七章）
```

**说明**：

- **kubelet 记账，插件只管设备。**哪个设备分给了哪个容器，记在 kubelet 的检查点文件里；kubelet 重启后从这个文件恢复，不会把同一张卡再分一次。
- **设备坏了会被扣掉。**插件在 `ListAndWatch` 里把某张卡报成 Unhealthy，kubelet 就把 `allocatable` 减 1，调度器之后不再往这里放需要 8 卡的 Pod。

### 2. 三种写法的对比

| | 改节点状态 | device plugin | DRA |
|---|---|---|---|
| 谁上报 | 任何有权限的客户端 | 插件经 kubelet | 插件直接发布 `ResourceSlice` |
| 调度器看到什么 | 一个整数 | 一个整数 | 每个设备的属性和容量 |
| 谁决定分哪个设备 | 没人 | kubelet，在节点上 | 调度器，结果写进 `ResourceClaim` |
| 设备怎么进容器 | 不进 | 插件的 `Allocate` 返回注入指令 | 插件返回 CDI 设备名（第七章） |
| 本系列用在哪 | 不用 | GPU、RDMA 网卡、HAMi 的显存份额 | 按显存选卡、NVLink 域约束 |

Table: 扩展资源的三种写法

device plugin 这条路只能说"要 8 张"，不能说"要 8 张显存不小于 80 GiB 的"。DRA 把设备的属性交给调度器，`llama-sft` 可以这样申请：

```yaml title="用 DRA 申请 8 张显存不小于 80 GiB 的卡"
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  name: eight-80g-gpus
spec:
  spec:
    devices:
      requests:
      - name: gpus
        exactly:
          deviceClassName: gpu.nvidia.com
          count: 8
          selectors:
          - cel:
              expression: >-
                device.capacity['gpu.nvidia.com'].memory
                  .compareTo(quantity('80Gi')) >= 0
```

Pod 在 `spec.resourceClaims` 里引用这个模板，每个 Pod 得到一个自己的 `ResourceClaim`。调度器的 `DynamicResources` 插件拿 CEL 表达式去匹配各节点发布的 `ResourceSlice`，选中节点的同时选中具体的 8 个设备，把结果写进 `ResourceClaim` 的 `status.allocation`；kubelet 再让 DRA 驱动按这个结果准备设备。DRA 的四个对象（`DeviceClass`、`ResourceSlice`、`ResourceClaim`、`ResourceClaimTemplate`）和调度器插件 `DynamicResources`，以及两者的时序与数据结构，都在[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的[「Pod 一直 Pending」](/gpu-in-containers-driver-cuda-device-plugin.html#二pod-一直-pendingdevice-plugin-让-kubelet-数得清-gpu)和[「卡分错了」](/gpu-in-containers-driver-cuda-device-plugin.html#三卡分错了节点标签按规格拆资源名与-dra)两章展开。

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

**例子**：`llama-sft` 编号 0 的 Pod 落到 `node-1` 上：kubelet 先让 CSI 驱动把 checkpoint 卷挂好；再让 containerd 建沙箱，containerd 调 Multus，Multus 给 Pod 接上普通网卡和一张 RDMA 网卡；拉镜像；建容器时带上 GPU 的 CDI 设备名，containerd 把 8 张卡的设备文件和驱动库挂进去；最后启动容器。

这几个接口背后各是一个什么组件、跑在哪、kubelet 和 containerd 怎样找到它们，在 `node-1` 上是这样的：

![node-1 上的节点接口：kubelet 和 containerd 各经什么找到哪个组件](/img/in-post/kubernetes-extension-points-node-interfaces.svg)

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

### 3. llama-sft 的 Pod 怎样把卷、网卡和卡要进来

上面三样东西，Pod 这边各写在一处（Trainer 从 runtime 模板和 `TrainJob` 里合出来，这里只看结果）：

```yaml title="llama-sft 的 Pod 里与节点接口有关的字段（节选）"
metadata:
  annotations:
    # Multus：按 NetworkAttachmentDefinition rdma-net 再接一张网卡
    k8s.v1.cni.cncf.io/networks: rdma-net
spec:
  runtimeClassName: nvidia               # containerd 用名为 nvidia 的运行时
  containers:
  - name: node
    resources:
      limits:
        nvidia.com/gpu: 8                # device plugin 分卡
        rdma/rdma_shared_device_a: 1     # RDMA device plugin 分设备
    volumeMounts:
    - name: ckpt
      mountPath: /ckpt
  volumes:
  - name: ckpt
    persistentVolumeClaim:
      claimName: team-a-ckpt             # CSI 驱动挂载
```

建容器时，containerd 拿到的 GPU 是几个 CDI 设备名，比如 `nvidia.com/gpu=0`。它到 `/var/run/cdi/` 下找声明了这个名字的文件，按里面写的把设备文件和驱动库放进容器：

```yaml title="CDI 声明文件：一张卡要放进容器的东西（节选，示意）"
cdiVersion: 0.6.0
kind: nvidia.com/gpu
devices:
- name: "0"
  containerEdits:
    deviceNodes:
    - path: /dev/nvidia0
containerEdits:                    # 每张卡都要的公共部分
  deviceNodes:
  - path: /dev/nvidiactl
  - path: /dev/nvidia-uvm
  mounts:
  - hostPath: /usr/lib/x86_64-linux-gnu/libcuda.so.1
    containerPath: /usr/lib/x86_64-linux-gnu/libcuda.so.1
    options: [ro, nosuid, nodev, bind]
```

**说明**：

- **CDI 文件由节点上的组件生成。**GPU Operator 装的 Container Toolkit 按本机驱动版本和卡数生成这份文件；驱动升级后文件也要重新生成，否则容器里拿到的库和内核驱动对不上。
- **三样东西分别由三个组件提供。**网卡来自 Multus 和它调用的 RDMA CNI 插件，卷来自 CSI 驱动，卡来自 device plugin 加 CDI。任何一个没装好，Pod 都会停在 `ContainerCreating`，事件里写着是哪一步失败（排查见[《Kubernetes 实战》](/kubernetes-in-practice-configure-verify-troubleshoot.html)）。

### 4. 小结

- kubelet 是总调度：网络交给 CNI，存储交给 CSI，容器交给 CRI，设备经 CDI 进容器。
- CNI 在建沙箱时调用一次，由 containerd 调；设备在建容器时注入。
- 每个接口背后都有一个节点组件，版本要对得上；它们大多以 DaemonSet 的形式跑在节点上，这是下一章的内容。

## 八、节点代理：DaemonSet、节点标签与污点

### 1. 三样原生机制

前几章的扩展点，有一半要在每台节点上跑一个进程：device plugin、DRA 驱动的节点插件、CSI 节点插件、CNI 插件的安装器、Container Toolkit、监控 exporter。新加入的 GPU 节点上缺任何一个，它的卡、网卡或卷就用不了。比如 `llama-sft` 跑到一半，平台给集群加了一台 GPU 节点 node-5：上面没有 device plugin，node-5 的状态里就没有 `nvidia.com/gpu`，下一个 8 卡作业永远调度不上去。部署这些代理靠三样原生机制：

1. **DaemonSet**：每台（符合条件的）节点上跑一个 Pod，节点加入集群时自动补上；
2. **节点标签**：DaemonSet 用 `nodeSelector` 只选带某个标签的节点，比如只在有 NVIDIA 卡的节点上跑 GPU 组件；
3. **污点与容忍**：给 GPU 节点打污点，普通 Pod 不会被调度上来；代理和 GPU 作业带上容忍，可以上来。

| 机制 | 字段 | 作用 |
|---|---|---|
| DaemonSet | `spec.template`、`spec.updateStrategy` | 每台选中的节点一个 Pod；升级时按 `maxUnavailable` 滚动 |
| 节点标签 | Pod 的 `nodeSelector` / `nodeAffinity` | 只在有某种硬件的节点上跑 |
| 污点与容忍 | 节点的 `spec.taints`，Pod 的 `tolerations` | 不让无关的 Pod 占用 GPU 节点 |

Table: 节点代理靠的三样原生机制

三样落到 node-5 和它上面的 Pod，是这样几段配置：

```yaml title="GPU 节点、device plugin 的 DaemonSet 与 llama-sft 的 Pod（节选）"
# node-5：标签由 NFD 和 GPU Operator 打上，污点由平台在节点加入时打上
kind: Node
metadata:
  name: node-5
  labels:
    feature.node.kubernetes.io/pci-10de.present: "true"
    nvidia.com/gpu.deploy.device-plugin: "true"
spec:
  taints:
  - key: nvidia.com/gpu
    effect: NoSchedule
---
# device plugin 的 DaemonSet：只选有部署标签的节点，并容忍 GPU 污点
kind: DaemonSet
spec:
  template:
    spec:
      nodeSelector:
        nvidia.com/gpu.deploy.device-plugin: "true"
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
---
# llama-sft 的 Pod：同样要容忍 GPU 污点才能上来
kind: Pod
spec:
  tolerations:
  - key: nvidia.com/gpu
    operator: Exists
    effect: NoSchedule
```

**说明**：

- **污点挡的是"不该来的"。**普通 Web 服务的 Pod 没有这条容忍，不会被调度到 node-5，卡不会被它们的 CPU、内存占满后闲着。
- **容忍不等于指定。**带着容忍的 Pod 也可以去别的节点；`llama-sft` 能落到 GPU 节点，是因为它请求了 `nvidia.com/gpu`，只有 GPU 节点的 `allocatable` 里有这一项。
- **容忍常由准入自动加。**API server 启用 `ExtendedResourceToleration` 准入插件时，申请了 `nvidia.com/gpu` 的 Pod 会被自动加上 key 为 `nvidia.com/gpu` 的容忍，用户不用手写。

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
| API server 与准入 webhook | 提交的 `TrainJob` `llama-sft` | 按 CRD 校验；Kueue 的 webhook 把 `suspend` 设成 `true`；存进 etcd |
| Trainer Controller | `llama-sft` 与 `ClusterTrainingRuntime` `torch-distributed` | 建出挂起的 JobSet `llama-sft`；Kueue 为作业建 `Workload`，排进队列 `team-a` |
| Kueue Controller | `Workload` 与队列配额 | 配额够时准入，把 `suspend` 改回 `false`；JobSet 跟着恢复 |
| JobSet Controller | JobSet `llama-sft` | 建 Job `llama-sft-node-0` 和 headless Service `llama-sft`；Job Controller 接手 |
| Job Controller | Job `llama-sft-node-0` | 按编号 0–3 建 4 个 Pod，`nodeName` 为空；调度器接手 |
| kube-scheduler | Pod、Node；DRA 路径另看 Claim 与设备 | 提交 Binding，`nodeName` 写成 node-1 … node-4；各节点的 kubelet 接手 |
| kubelet → containerd | 已绑定 Pod 的卷、设备与容器配置 | 挂卷、分卡、建沙箱（CNI 配两张网卡）、建并启动容器；kubelet 回写 Pod 状态 |

Table: llama-sft 的对象交接：谁读、谁写、谁接手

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
  - 组件之间只通过 kube-apiserver 里的对象接力，各自 watch 自己关心的那部分；扩展组件靠读写 `suspend`、`schedulingGates`、`schedulerName`、资源请求等字段接入。
  - `llama-sft` 经 Trainer、JobSet、Job 三个控制器一层层变成 4 个 Pod，`ownerReferences` 把各层串起来。
- **每一站的扩展点**
  - API server：CRD 注册新对象；准入 webhook / 准入策略在写入前改写或拒绝。
  - 控制器：informer 缓存、只存键的工作队列和 Reconcile；Operator 把领域知识写进 Reconcile，Trainer 把 `numNodes` 翻成 JobSet 和 `torchrun` 的环境变量。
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

7. 删掉 `TrainJob` `llama-sft` 之后，它的 4 个 Pod 会怎样？是谁删的？

   <details markdown="1"><summary>答案</summary>

   4 个 Pod 也会被删掉。删除的是 kube-controller-manager 里的垃圾回收器：JobSet 的 `ownerReferences` 指向 `TrainJob`，Job 指向 JobSet，Pod 指向 Job；上一层没了，它就顺着这条链把下面的 JobSet、Service、Job、Pod 依次删掉。Trainer 的控制器自己不负责删。

   </details>

[^q0]: 五个组件依次接手：提交者（kubectl，或 JobSet Controller 这样的上游控制器）把对象交给 kube-apiserver，它做认证、鉴权、准入、校验后存进 etcd；Job Controller 按模板建 Pod，此时 `spec.nodeName` 为空；kube-scheduler 选好节点后提交 Binding，API server 写入 `nodeName` 并把 `PodScheduled` 设为 True；该节点的 kubelet 经 CRI 让 containerd 建沙箱（调 CNI）、拉镜像、建并启动容器；kubelet 把 `podIP`、`phase`、conditions 写回 `status`。组件之间只通过 kube-apiserver 里的对象接力，各自 watch 自己关心的那部分（kubelet 只看 `nodeName` 等于本机的 Pod）。详见[第二章](#二一个-pod-从提交到运行)。
[^q1]: 每一站都有扩展点：API server 有 CRD（Trainer 的 `TrainJob`）和准入（Kueue 的 webhook 挂起作业、HAMi 的 webhook 改 `schedulerName`）；控制器层是 Operator 模式（Trainer、Kueue、GPU Operator、KServe）；调度器有调度框架的插件（DynamicResources）、第二调度器（Volcano、HAMi）和调度前排队（Kueue 的 `suspend` 与调度门）；kubelet 有 device plugin 和 DRA（NVIDIA device plugin、DRA 驱动）；kubelet 到 containerd 有 CRI、CDI、CNI、CSI（Container Toolkit、Multus、CSI 驱动）；每台节点上的这些代理靠 DaemonSet、标签和污点部署。详见[第九章](#九回顾一个-trainjob-从提交到容器跑起来)。
