---
layout: post
series: ai-platform-engineering
title: "AI 平台工程（00·下）：Kubernetes 常规排障——Pod 停在哪一站，看哪条消息"
subtitle: "Troubleshooting Kubernetes: Where a Pod Stops and Which Message Says Why"
tags: [Kubernetes, AI-Infra]
catalog: true
date: 2026-09-14 16:00:00
---

[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)讲了对象和 Pod 的状态，[《Kubernetes 的扩展点》](/kubernetes-extension-points-controllers-scheduler-kubelet.html)讲了一个 Pod 从提交到运行要经过的五个组件。本文讲出了问题怎么查：先看 Pod 停在哪个组件那一站，再去那一站留下信息的地方读消息。

> **一个 Pod 不正常时，信息存在哪几处，各用什么命令读？[^q0] 怎样从 `kubectl get pods` 的 `STATUS` 判断它停在哪一站？[^q1]**

本文只讲 Kubernetes 本身的常规问题。GPU 掉卡（Xid）、NCCL 超时与 hang、作业部分 Pod 起不来这类 AI 作业特有的问题，在后面讲对应组件的文章里讲，第十章列出了各去哪一篇。源码以 Kubernetes v1.37.0 为准；文中的事件消息按源码里的格式写出，节点名、Pod 名是示意。

## 一、总览

| 章 | 内容 | 对应的组件 |
|---|---|---|
| 二 | 排障信息存在哪里：Pod 的 status、事件、容器日志、组件日志 | — |
| 三 | 从 `STATUS` 判断 Pod 停在哪一站 | — |
| 四 | 提交被拒，或看不到 Pod | API server、控制器 |
| 五 | Pending：读懂 FailedScheduling | 调度器 |
| 六 | ContainerCreating：kubelet 建 Pod 的五步各报什么错 | kubelet、containerd、CNI、CSI |
| 七 | Running 但不对：崩溃、OOM、probe 失败、Service 不通 | 容器 |
| 八 | 删除卡住、驱逐与节点失联 | kubelet、节点 |
| 九 | 节点代理与设备数 | DaemonSet、device plugin |
| 十 | 回顾：排查清单，以及 AI 作业特有的问题去哪一篇 | — |
| 十一 | 本文小结 | — |
| 十二 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、排障信息存在哪里

### 1. 四个来源

| 来源 | 存在哪 | 怎么读 | 回答什么问题 |
|---|---|---|---|
| Pod 的 `status` | Pod 对象里 | `kubectl get pod <名> -o yaml`<br/>`kubectl describe pod <名>` | 现在处在什么状态；容器上一次为什么退出 |
| 事件（Event） | 单独的 Event 对象，默认保留 1 小时 | `kubectl events --for pod/<名>`<br/>`kubectl describe` 的末尾 | 每一站的组件做了什么、为什么失败 |
| 容器日志 | Pod 所在节点上的文件 | `kubectl logs <名> -c <容器> [--previous]` | 应用自己打印的错误 |
| 组件日志 | 控制器、调度器、webhook、节点插件的 Pod 日志；节点上 kubelet 和 containerd 的 journald | `kubectl -n <命名空间> logs deploy/<组件>`<br/>节点上 `journalctl -u kubelet` | 事件里只有一句话时，组件为什么这么做 |

Table: 排障信息的四个来源

以反复崩溃的训练 Pod `ranks-1-k7m2p` 为例，前三处的信息如下：

![排障信息存在哪里：Pod 的 status、单独的 Event 对象与节点上的日志文件](/img/in-post/kubernetes-troubleshooting-info-sources.svg)

**说明**：

- **`status` 只有现在和上一次。**容器上一次以 `OOMKilled`、退出码 137 结束，现在在等重启（`CrashLoopBackOff`），重启过 3 次。再早的退出原因不在这里。
- **事件是单独的对象，靠 `involvedObject` 指向 Pod。**它由 kube-apiserver 的 `--event-ttl` 控制保留时间，默认 1 小时；一小时前的失败原因要靠组件日志，或平台另外收集的事件。同一原因反复出现时不新建事件，而是给 `count` 加一，`kubectl events` 的时间列显示成 `(x7 over 3m)` 的形式。
- **日志文件按 `restartCount` 编号。**容器在等重启时，`kubectl logs` 和 `kubectl logs --previous` 读的都是刚退出的那个 `3.log`；下一次启动后，新日志写进 `4.log`，`--previous` 才和不带参数的结果不同。Pod 删掉后，这些文件随之清掉，日志要保留就得由平台收集。
- **`describe` 把前两处拼在一起，不含日志。**它打印 Pod 的字段，末尾附上 `involvedObject` 指向它的事件。

### 2. 常用的几条命令

```bash title="查一个 Pod 的常用命令"
kubectl -n ai-basics get pods -o wide
kubectl -n ai-basics describe pod ranks-1-k7m2p
kubectl -n ai-basics events --for pod/ranks-1-k7m2p
kubectl -n ai-basics events --types=Warning
kubectl -n ai-basics logs ranks-1-k7m2p -c trainer --previous
kubectl -n ai-basics get pod ranks-1-k7m2p \
  -o jsonpath='{.status.containerStatuses[0].lastState}'
```

**说明**：

- **前两条看全貌。**`get pods -o wide` 列出所有 Pod 的 `STATUS`、重启次数和所在节点；`describe` 打印一个 Pod 的字段和事件。
- **中间两条只看事件。**`--for` 只看这个 Pod 的，`--types=Warning` 看整个命名空间的告警。`kubectl events` 按时间排好序；`kubectl get events` 默认不排序，要加 `--sort-by=.lastTimestamp`。
- **最后两条看上一次运行。**`logs --previous` 是上一次运行的日志，`lastState` 是上一次的退出原因和退出码。

## 三、从 STATUS 判断 Pod 停在哪一站

`kubectl get pods` 的 `STATUS` 列不是 phase，而是从 Pod 的各层状态里挑一个最具体的显示出来：Pod 级的 `reason`（如 `Evicted`）优先，其次是带调度门时的 `SchedulingGated`，然后是 init 容器、普通容器的 `waiting` / `terminated` 原因，正在删除时显示 `Terminating`。所以 `STATUS` 本身就指出了 Pod 停在哪一站：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从 kubectl get pods 的 STATUS 判断 Pod 停在哪一站
flowchart LR
    Q{"kubectl get pods<br/>STATUS 是什么？"}
    A["<b>根本看不到 Pod</b><br/>• 停在 API server 或控制器<br/>• 看上层对象的 status 和事件（第四章）"]
    B["<b>Pending、SchedulingGated</b><br/>• 停在调度器，或还在调度前排队<br/>• 看 FailedScheduling 事件和调度门（第五章）"]
    C["<b>ContainerCreating、ErrImagePull、<br/>ImagePullBackOff、CreateContainerConfigError</b><br/>• 已绑定节点，停在 kubelet<br/>• 看 kubelet 发的事件（第六章）"]
    D["<b>CrashLoopBackOff、Error、OOMKilled、<br/>Running 但 READY 不满</b><br/>• 容器跑起来了，自己出了问题<br/>• 看 lastState 和日志（第七章）"]
    E["<b>Terminating 很久、Evicted、Unknown</b><br/>• 删除、驱逐或节点失联<br/>• 看 finalizer 和节点状态（第八章）"]
    Q --> A
    Q --> B
    Q --> C
    Q --> D
    Q --> E
    classDef api fill:#e3f2fd,stroke:#1565c0;
    classDef sch fill:#fff8e1,stroke:#b45309;
    classDef node fill:#e6f4ea,stroke:#2e7d32;
    classDef bad fill:#fdecea,stroke:#c62828;
    class A api;
    class B sch;
    class C,D node;
    class E bad;
```

**说明**：

- **一站一站往前推。**这五类和[《Kubernetes 的扩展点》](/kubernetes-extension-points-controllers-scheduler-kubelet.html)里 Pod 经过的五个组件一一对应。Pod 停在哪一站，就去那一站的组件留下的事件里找原因；那一站之前的步骤都已经成功了，不用再查。
- **同一个 Pod 的 `STATUS` 会在几个值之间跳。**镜像拉不下来时，`ErrImagePull` 和 `ImagePullBackOff` 交替出现；容器反复崩溃时，`Error`（或 `OOMKilled`）和 `CrashLoopBackOff` 交替出现。这些都是同一个问题，看事件就知道是哪个。

## 四、提交被拒，或看不到 Pod

### 1. kubectl 直接报错：请求在 API server 被拒

请求在 API server 被拒时，对象没有写进 etcd，`kubectl` 当场返回错误：

| 错误消息的样子 | 被谁拒 | 查什么 |
|---|---|---|
| `no matches for kind "TrainJob" in version "trainer.kubeflow.org/v1alpha1"`<br/>`ensure CRDs are installed first` | kubectl 从 API server 的发现接口里找不到这种对象 | `kubectl api-resources \| grep -i trainjob`；CRD 没装，或 `apiVersion` 写错了版本 |
| `User "alice" cannot create resource "trainjobs" in API group "trainer.kubeflow.org" in the namespace "ai-basics"` | 鉴权（RBAC） | `kubectl auth can-i create trainjobs -n ai-basics --as=alice`；补 Role 和 RoleBinding |
| `admission webhook "<名>" denied the request: <原因>` | 某个 webhook 明确拒绝 | 读冒号后面的原因，它是 webhook 自己写的 |
| `Internal error occurred: failed calling webhook "<名>": failed to call webhook: Post "https://…": … connection refused` | webhook 的服务连不上，且 `failurePolicy: Fail` | 第 3 节 |
| `… is forbidden: exceeded quota: compute, requested: requests.nvidia.com/gpu=8, used: requests.nvidia.com/gpu=8, limited: requests.nvidia.com/gpu=8` | ResourceQuota（直接创建 Pod 时） | `kubectl -n ai-basics describe quota`；等别的作业结束，或调配额 |

Table: 提交时 API server 返回的几类错误

**说明**：

- **前三类是请求本身的问题**，改请求或补权限即可；第四类是 webhook 服务出了故障，会挡住所有匹配的请求，不只是你这一个。
- **GPU 配额通常拒的不是你的请求。**`requests.nvidia.com/gpu` 这类配额按 Pod 计算；你提交的是 Job、`TrainJob` 时，它们本身不占配额，被拒的是控制器随后创建 Pod 的请求，见下一节。

### 2. 提交成功了，但 Pod 没出来

更常见的是：`kubectl apply` 成功了，`kubectl get pods` 却什么都没有。Pod 不是你创建的，是控制器创建的；控制器的创建请求被拒时，错误不会返回给你，而是记在控制器所管的那个对象的事件上：

```mermaid
%% 图：控制器建 Pod 被配额拒绝：错误记在 Job 的事件上，Pod 不存在
sequenceDiagram
    participant U as kubectl
    participant API as kube-apiserver
    participant JC as Job Controller
    U->>API: 创建 Job ranks
    API-->>U: 成功
    API-->>JC: watch：新 Job
    JC->>API: 创建 Pod ranks-0-…
    API-->>JC: 拒绝：exceeded quota
    JC->>API: 在 Job ranks 上记事件<br/>FailedCreate：Error creating: …
    Note over U,API: kubectl get pods 什么都看不到<br/>kubectl describe job ranks 才看得到原因
```

一个 `TrainJob` 下面有好几层对象，哪一层没出现，就看它上一层的 `status` 和事件：

| 层 | 由谁创建 | 这一层没出现时看什么 |
|---|---|---|
| `TrainJob` | 你 | kubectl 的报错（第 1 节） |
| `Workload`（装了 Kueue 时） | Kueue 控制器 | `kubectl get workloads`；作业一直 suspended，多半是配额不够或队列不存在，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| `JobSet` | Trainer 控制器 | `TrainJob` 的 `status.conditions`；Trainer 控制器的日志 |
| `Job` | JobSet 控制器 | `JobSet` 的事件和 conditions |
| `Pod` | Job Controller | `Job` 的事件：`FailedCreate`（被配额、webhook 拒），或 `suspend: true`（在排队） |

Table: 一个 TrainJob 从上到下的对象，以及哪一层断了看哪里

**说明**：

- **上一层既没有事件也没有 condition 变化，多半是控制器没在跑。**看控制器 Pod 的状态和日志；控制器在跑但没反应，再看它的 ClusterRole 有没有创建下一层对象的权限，日志里会有 `forbidden`。
- **`ownerReferences` 可以反过来找上一层。**拿到一个 Pod 或 Job 后，`kubectl get <对象> -o jsonpath='{.metadata.ownerReferences}'` 就知道它是谁建的。

### 3. webhook 挂了：所有匹配的请求一起失败

webhook 的服务连不上时，结果取决于它的 `failurePolicy`：`Fail` 让所有匹配的写请求失败，`Ignore` 让检查被悄悄跳过。前者是一次故障挡住所有人，后者是一段时间里本该被改写、被拒绝的对象全部放了进去。

```bash title="找出出错的 webhook，看它指向的服务有没有后端"
kubectl get mutatingwebhookconfigurations
kubectl get validatingwebhookconfigurations
kubectl get mutatingwebhookconfiguration <配置名> -o yaml
kubectl -n <命名空间> get endpointslices \
  -l kubernetes.io/service-name=<服务名>
```

**说明**：

- **错误消息里的 webhook 名，对应配置里 `webhooks[].name`。**一个配置对象里可以有好几个 webhook，按名字找到那一条，看它的 `failurePolicy` 和 `clientConfig.service`（服务的命名空间和名字），再用最后一条命令看这个服务有没有后端。
- **服务没有 ready 的后端，就去看 webhook 的 Deployment。**常见原因是它的 Pod 起不来，或证书过期（报错里是 `x509: …`）。
- **预期的改写没生效，查选择器。**`namespaceSelector` 和 `objectSelector` 没选中的对象，webhook 根本不会被调用，也不会有任何报错。

## 五、Pending：读懂 FailedScheduling

### 1. 一条 FailedScheduling 消息的三段

Pod 已经存在、`STATUS` 是 `Pending`、`PodScheduled` 为 False 时，调度器会在 Pod 上记一条 `FailedScheduling` 事件。消息的格式在调度器源码里是固定的：先是总数，再是 Filter 阶段每条原因各被几个节点报告，最后是抢占的结果。

![一条 FailedScheduling 消息怎么读：每段对应调度的哪一步、哪几个节点](/img/in-post/kubernetes-troubleshooting-failedscheduling.svg)

**说明**：

- **数字是节点数，不是 Pod 数。**`1 Insufficient nvidia.com/gpu` 是说有 1 个节点因为 GPU 不够被排除。一个节点可能同时报好几条原因，所以各条加起来可能大于节点总数。
- **原因按字典序排，不按重要性。**要逐条看，每条对应一类节点；把每类节点的问题都排除，Pod 才有地方去。
- **PreFilter 失败时只有一句话。**比如 PVC 还没绑定，消息是 `0/4 nodes are available: pod has unbound immediate PersistentVolumeClaims.`，不会逐个节点列原因，因为根本没走到逐个节点过滤那一步。
- **`preemption:` 一段说明抢占也帮不上。**`Preemption is not helpful for scheduling` 表示被这类原因挡住的节点，赶走谁都没用（污点、标签不对）；`No preemption victims found` 表示资源不够、但节点上没有优先级更低的 Pod 可赶。

### 2. 常见原因与修法

| Filter 原因 | 意思 | 查什么 | 修法 |
|---|---|---|---|
| `Insufficient <资源>` | 没有一台节点的剩余量够 | `kubectl describe node <名>` 对照 `Allocatable` 和 `Allocated resources` | 等资源释放；降低 requests；扩节点 |
| `Too many pods` | 节点上的 Pod 数到了上限（默认 110） | 同上，看 `pods` 一项 | 换节点，或调 kubelet 的 `maxPods` |
| `node(s) had untolerated taint(s)` | 节点有污点，Pod 没有对应的容忍 | `kubectl get nodes -o custom-columns=NAME:.metadata.name,TAINTS:.spec.taints` | Pod 加容忍；或这些节点本来就不该给它用 |
| `node(s) didn't match Pod's node affinity/selector` | 没有节点带 Pod 要求的标签 | `kubectl get nodes -L accelerator` | 改 `nodeSelector` / affinity，或给节点补标签 |
| `pod has unbound immediate PersistentVolumeClaims` | PVC 还没绑到 PV | `kubectl describe pvc <名>` 的事件 | 查 StorageClass 和 CSI 驱动的 provisioner |

Table: FailedScheduling 里最常见的几条原因

**说明**：`Insufficient nvidia.com/gpu` 有两种情况要分开：`Allocatable` 里根本没有这一项或数字偏小，是节点没上报，去查 device plugin（第九章）；`Allocatable` 够、但 `Allocated resources` 已经占满，是卡确实被别人用了。

### 3. Pending，但没有 FailedScheduling 事件

调度器没有尝试过这个 Pod，就不会有它的事件。三种情况：

| 现象 | 原因 | 查什么 |
|---|---|---|
| `STATUS` 是 `SchedulingGated` | `spec.schedulingGates` 不为空，调度器不会处理它 | `kubectl get pod <名> -o jsonpath='{.spec.schedulingGates}'`；门是 Kueue 加的（`kueue.x-k8s.io/admission`），就去看它的 Workload |
| `Pending`，事件完全为空 | `spec.schedulerName` 指向的调度器没在跑 | `kubectl get pod <名> -o jsonpath='{.spec.schedulerName}'`，再看那个调度器的 Pod |
| 很多 Pod 都 `Pending`，都没有事件 | 默认调度器本身不正常 | `kubectl -n kube-system get pods -l component=kube-scheduler` 和它的日志 |

Table: Pending 但没有调度事件的三种情况

**说明**：默认调度器只处理 `schedulerName` 是 `default-scheduler`（或它配置的 profile 名）的 Pod。写了 `schedulerName: volcano` 却没装 Volcano，这个 Pod 会永远 Pending，而且谁也不会报错。

### 4. 一个作业部分 Running、部分 Pending

默认调度器一次调一个 Pod，不知道 4 个 Pod 属于同一个作业。集群只剩 3 个空位时，3 个 Pod 调上去占着卡，第 4 个 Pending，作业照样跑不起来。这不是配置错误，而是默认调度器没有"成组"的语义，要用 Volcano 的 PodGroup 或 Kueue 加拓扑能力，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。

## 六、ContainerCreating：kubelet 建 Pod 的五步各报什么错

### 1. 五步与各自的报错

Pod 绑定到节点后，那台节点的 kubelet 按固定顺序做五件事，哪一步失败，就在 Pod 上记哪一类事件：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：kubelet 建一个 Pod 的五步，以及每一步失败时的事件
flowchart TB
    S0["<b>⓪ 准入：再核一次资源</b><br/>• 失败：Pod 直接变成 Failed<br/>• reason：OutOfcpu、OutOfnvidia.com/gpu 等"]
    S1["<b>① 挂卷</b><br/>• kubelet 调 CSI 驱动<br/>• 失败：FailedMount、FailedAttachVolume"]
    S2["<b>② 建沙箱</b><br/>• containerd 建沙箱，调 CNI 配网卡<br/>• 失败：FailedCreatePodSandBox"]
    S3["<b>③ 拉镜像</b><br/>• 失败：ErrImagePull，之后退避重试显示 ImagePullBackOff"]
    S4["<b>④ 建容器</b><br/>• 生成容器配置，注入设备（CDI）<br/>• 失败：CreateContainerConfigError、CreateContainerError"]
    S5["<b>⑤ 启动容器</b><br/>• 失败：RunContainerError<br/>• 启动之后的问题见第七章"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5
    classDef bad fill:#fdecea,stroke:#c62828;
    classDef step fill:#e6f4ea,stroke:#2e7d32;
    class S0 bad;
    class S1,S2,S3,S4,S5 step;
```

| 事件或 STATUS | 卡在哪一步 | 常见原因 | 查什么 |
|---|---|---|---|
| `OutOfnvidia.com/gpu`，Pod 变成 Failed | ⓪ 准入 | 两个调度器同时把最后几张卡分了出去；device plugin 重启后上报的数变少了 | Pod 的 `status.message`：`Pod was rejected: Node didn't have enough resource: …`；由控制器建的 Pod 会被重建，裸 Pod 要自己重提 |
| `FailedMount`：`Unable to attach or mount volumes: unmounted volumes=[ckpt] …` | ① 挂卷 | PVC 的卷挂到了别的节点上（`ReadWriteOnce`）；CSI 节点插件没在这台节点上跑；引用的 ConfigMap / Secret 不存在 | 事件里列出的卷名；`kubectl get volumeattachments`；CSI 驱动在这台节点上的 Pod |
| `FailedCreatePodSandBox`：`Failed to create pod sandbox: … failed to setup network …` | ② 建沙箱 | CNI 插件没装好或没就绪；Multus 引用的 NetworkAttachmentDefinition 不存在；IP 地址池用完 | 节点上的 CNI 插件 Pod 的日志；Multus 见[《RDMA 进容器》](/rdma-networking-in-containers.html) |
| `ErrImagePull` / `ImagePullBackOff`：`Back-off pulling image "…"` | ③ 拉镜像 | 镜像名或 tag 写错；私有仓库没配 `imagePullSecrets`；镜像太大、拉得慢 | 事件里 `Failed to pull image` 后面的原因（`not found`、`unauthorized`、超时） |
| `CreateContainerConfigError` | ④ 建容器 | 环境变量引用的 ConfigMap / Secret 或其中的键不存在 | 事件的 message 指出了缺的是哪一个 |
| `CreateContainerError` | ④ 建容器 | 运行时建容器失败；GPU 的 CDI 设备名找不到、注入失败 | 事件 message；节点上 `journalctl -u containerd`；GPU 注入见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| `RunContainerError`，之后转为 `CrashLoopBackOff` | ⑤ 启动 | `command` 指向的程序在镜像里不存在或没有执行权限 | 事件 message；`lastState.terminated` 的 message |

Table: ContainerCreating 阶段的报错，按 kubelet 的步骤排列

**说明**：

- **⓪ 准入失败是唯一不重试的。**kubelet 把 Pod 标成 Failed 就不管了；其他几步失败后，kubelet 会按退避间隔一直重试，`STATUS` 停在 `ContainerCreating` 或在几个值之间跳。
- **挂卷在建沙箱之前。**一个 Pod 同时卷挂不上、网络也有问题时，先只会看到 `FailedMount`；卷修好后才会出现网络的错误。
- **镜像拉得慢不报错。**几十 GB 的推理镜像可能要拉十几分钟，这期间只有一条 `Pulling` 事件、没有错误。用 `kubectl events` 看 `Pulling` 和 `Pulled` 两条之间隔了多久；怎样缩短见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)。

### 2. 事件里只有一句话时，去节点上看

kubelet 的事件只带了外部组件返回的第一层错误。要看完整原因，去 Pod 所在节点：

```bash title="在 Pod 所在节点上看 kubelet 和 containerd 的日志"
kubectl -n ai-basics get pod ranks-0-x2v9q -o jsonpath='{.spec.nodeName}'
journalctl -u kubelet --since "10 min ago" | grep ranks-0-x2v9q
journalctl -u containerd --since "10 min ago" | grep -i error
crictl pods --name ranks-0-x2v9q
```

**说明**：

- **第一条在任意能连集群的机器上执行，找到 Pod 所在的节点；后三条在那台节点上执行**，依次看 kubelet 的日志、containerd 的报错、沙箱有没有建出来。
- **不能登录节点时用 `kubectl debug`。**`kubectl debug node/<节点名> -it --image=busybox:1.37.0` 会在节点上起一个共享主机命名空间的 Pod，节点的根文件系统挂在容器里的 `/host`。
- **CNI、CSI 插件大多以 DaemonSet 的形式跑在节点上。**它们的日志用 `kubectl -n <命名空间> logs <插件 Pod> -c <容器>` 就能看，先找到和出问题的 Pod 在同一台节点上的那一个（`-o wide` 看节点列）。

## 七、Running 但不对：容器自己出了问题

### 1. CrashLoopBackOff：先看上一次怎么退出的

容器退出后，kubelet 按 `restartPolicy` 重启它；连续崩溃时，两次重启之间的等待时间从 10 秒开始翻倍，最长 5 分钟，等待期间 `STATUS` 显示 `CrashLoopBackOff`。容器正常跑满 10 分钟后，退避重新从 10 秒算起。`CrashLoopBackOff` 本身不是原因，原因在上一次退出的记录里：

```bash title="上一次的退出原因与日志"
kubectl -n ai-basics get pod ranks-1-k7m2p \
  -o jsonpath='{.status.containerStatuses[0].lastState.terminated}'
kubectl -n ai-basics logs ranks-1-k7m2p -c trainer --previous --tail=50
```

| `lastState.terminated` | 意思 | 下一步 |
|---|---|---|
| `reason: Error`，`exitCode: 1`（或其他小数字） | 程序自己报错退出 | 看日志末尾的报错 |
| `reason: OOMKilled`，`exitCode: 137` | 容器内存超过 `limits.memory`，被内核杀掉 | 调大 limit，或查内存增长；见下面的说明 |
| `reason: Error`，`exitCode: 137` | 被 SIGKILL 杀掉，但不是因为内存 | 看事件：liveness probe 失败后宽限期满、被驱逐，或有人删了它 |
| `exitCode: 143` | 收到 SIGTERM 后退出 | 正常的终止流程；看是谁发起的（liveness 失败、删除、驱逐） |
| `exitCode: 126` / `127` | 命令没有执行权限 / 找不到 | 检查 `command` 和镜像 |
| `reason: Completed`，`exitCode: 0` | 程序正常结束了 | Deployment 的 `restartPolicy` 只能是 `Always`，跑完的程序会被一直拉起；跑完就结束的任务应该用 Job |

Table: 容器上一次退出的记录怎么读

**说明**：

- **退出码大于 128，减去 128 就是信号编号。**137 = 128 + 9（SIGKILL），143 = 128 + 15（SIGTERM）。
- **`OOMKilled` 只说明主机内存（cgroup）超了，和显存无关。**显存不够时，CUDA 在进程里抛异常（PyTorch 报 `torch.OutOfMemoryError: CUDA out of memory`），进程以普通错误退出，退出码通常是 1，要看日志才知道。
- **数据加载的 worker 进程容易撑爆内存。**PyTorch DataLoader 的每个 worker 都是独立进程，`num_workers` 调大后整个容器的内存成倍增长；共享内存（`/dev/shm`）也算在容器的内存里。

### 2. probe 失败：重启，或者不接流量

| 事件 | 失败的是 | 后果 |
|---|---|---|
| `Unhealthy`：`Startup probe failed: …` | startupProbe | 连续失败到 `failureThreshold` 次，容器被重启 |
| `Unhealthy`：`Liveness probe failed: …`<br/>接着 `Killing`：`Container trainer failed liveness probe, will be restarted` | livenessProbe | 容器被重启；`lastState` 里通常是 137 或 143 |
| `Unhealthy`：`Readiness probe failed: …` | readinessProbe | 不重启；`READY` 显示 `0/1`，Service 不再转发流量给它 |

Table: 三种 probe 失败时的事件与后果

**说明**：推理服务加载模型要几分钟，startupProbe 留的时间不够时，容器会在加载到一半时被重启，循环往复，看起来像 `CrashLoopBackOff`，日志里却没有任何错误。事件里能看到 `Startup probe failed` 和 `Killing`，把 `failureThreshold × periodSeconds` 调到比加载时间长即可（probe 的分工见[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)）。

### 3. Pod 正常，Service 访问不通

| 检查 | 命令 | 不对时的原因 |
|---|---|---|
| Service 有没有后端 | `kubectl -n ai-basics get endpointslices -l kubernetes.io/service-name=web -o wide` | 列表为空：Service 的 `selector` 和 Pod 的标签对不上 |
| 后端是不是 ready | 同上，看每个地址的 `ready` 条件 | Pod 的 readinessProbe 没通过（第 2 节） |
| 端口对不对 | `kubectl -n ai-basics get service web -o yaml` 的 `targetPort` | `targetPort` 不是容器实际监听的端口 |
| 名字能不能解析 | 在另一个 Pod 里 `nslookup web.ai-basics.svc.cluster.local` | DNS（CoreDNS）有问题；或者名字写错了命名空间 |

Table: Service 访问不通时按顺序检查的四项

## 八、删除卡住、驱逐与节点失联

### 1. Terminating 很久

删除 Pod 只是给它打上 `deletionTimestamp`，真正从 API server 消失，要等两件事：kubelet 确认容器已经停掉，以及 `metadata.finalizers` 被清空。卡在 `Terminating`，就是其中一件没完成：

| 情况 | 怎么判断 | 处理 |
|---|---|---|
| finalizer 没被清掉 | `kubectl get pod <名> -o jsonpath='{.metadata.finalizers}'` 不为空 | 找到加这个 finalizer 的控制器，看它为什么没完成清理 |
| 容器停不下来 | 超过 `terminationGracePeriodSeconds` 很久；节点上 containerd 日志有报错 | 节点上排查运行时 |
| 节点失联 | `kubectl get node` 显示 `NotReady`；Pod 的 `STATUS` 可能显示 `Unknown` | 先恢复节点，或确认节点已经关机 |

Table: Pod 卡在 Terminating 的三种情况

**说明**：`kubectl delete pod <名> --grace-period=0 --force` 只是让 API server 不再等 kubelet 确认，**不保证节点上的进程已经停了**。节点只是网络断了时，旧进程可能还在跑；控制器立刻建出的新 Pod 和它用同一个编号，两个进程可能同时往同一个 checkpoint 目录写。强制删除前，先确认节点已经关机或进程已经停止。

### 2. Evicted：节点资源不够，kubelet 主动赶走 Pod

节点的内存、磁盘或 PID 低于阈值时，kubelet 会挑 Pod 驱逐。被驱逐的 Pod 的 phase 是 Failed，`STATUS` 显示 `Evicted`，`status.message` 写明了原因，格式是 `The node was low on resource: ephemeral-storage. Container trainer was using …, request is …`。

**说明**：

- **训练任务最常见的是 `ephemeral-storage`。**checkpoint、数据缓存写进 `emptyDir` 或容器自己的可写层，都占节点本地磁盘；写满之后被赶走，checkpoint 也跟着丢了。要长期保留的数据写到 PVC（见[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）；确实要用本地盘，就给 `ephemeral-storage` 写 requests 和 limits，让调度器把它算进去。
- **驱逐不是 OOMKilled。**OOMKilled 是一个容器超过自己的内存 limit，被内核杀掉后原地重启；驱逐是整个节点内存紧张，kubelet 把整个 Pod 赶走，Pod 不会在原地重启，要靠控制器重建。

### 3. 节点 NotReady

kubelet 定期向 API server 报告心跳（更新自己的 Lease 对象）。心跳中断一段时间后，节点控制器把节点的 `Ready` 条件设为 `Unknown`，并给节点加上 `node.kubernetes.io/unreachable` 污点（kubelet 在跑、但自己报告 `Ready=False` 时，加的是 `node.kubernetes.io/not-ready`）。

**说明**：

- **节点上的 Pod 默认还会再留 5 分钟。**API server 的准入插件给每个 Pod 自动加了对这两个污点的容忍，`tolerationSeconds: 300`；5 分钟后，这些 Pod 被驱逐，由控制器在别的节点上重建。对 GPU 训练作业，这意味着节点掉线后作业要 5 分钟以上才开始恢复。
- **`kubectl describe node` 的 Conditions 一段说明了节点哪里不健康。**`MemoryPressure`、`DiskPressure`、`PIDPressure` 为 True，就是该资源到了驱逐阈值；`Ready` 为 False 时，message 里有 kubelet 报告的原因（比如容器运行时或网络插件没就绪）。

## 九、节点代理与设备数

### 1. DaemonSet 没在新节点上跑起来

device plugin、CSI 节点插件、CNI 插件、监控 exporter 都以 DaemonSet 的形式部署（见[《Kubernetes 的扩展点》](/kubernetes-extension-points-controllers-scheduler-kubelet.html)的节点代理一章）。新加入的节点上缺了哪一个，那台节点的卡、卷或网络就用不了：

```bash title="看 DaemonSet 应该在几台节点上、实际在几台上"
kubectl get ds -A -o wide            # DESIRED / CURRENT / READY，以及 NODE SELECTOR
kubectl get nodes --show-labels      # 新节点有没有 nodeSelector 要的标签
kubectl describe node <新节点>       # Taints 一行：有没有 DaemonSet 不容忍的污点
```

**说明**：

- **`DESIRED` 比节点数少：新节点没被选中。**DaemonSet 的 `nodeSelector` 要的标签新节点没有（GPU Operator 的组件靠 NFD 打的 `feature.node.kubernetes.io/pci-10de.present=true` 等标签选节点），或节点上有它不容忍的污点。
- **`DESIRED` 对、`READY` 少：Pod 建出来了但没跑好。**按第六、七章查这个 Pod。
- **代理升级等于逐台重启。**DaemonSet 滚动更新时会依次重启每台节点上的 Pod；驱动这类组件重启时，节点上所有用 GPU 的进程都要先停下来。

### 2. 节点上的 GPU 数不对

调度器只认节点 `status.allocatable` 里写的数。`kubectl describe node` 里 `nvidia.com/gpu` 这一项：

| 看到的 | 原因 | 查什么 |
|---|---|---|
| 没有这一项 | device plugin 没在这台节点上跑，或者没注册成功 | 本章第 1 节；device plugin 的 Pod 日志 |
| `Capacity` 比 `Allocatable` 大，或比物理卡数少 | 有卡被 device plugin 的健康检查标成 Unhealthy | device plugin 的日志；节点内核日志里的 Xid，见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 数对，但 Pod 里看不到卡 | 分配成功、注入失败 | 第六章的 `CreateContainerError`；容器里的设备注入见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |

Table: 节点上 GPU 数不对的三种情况

## 十、回顾：排查清单

### 1. 从现象到第一条命令

| 现象 | 停在哪一站 | 第一条命令 | 本文章节 |
|---|---|---|---|
| `kubectl apply` 报错 | API server | 读报错本身 | 四 |
| 提交成功，看不到 Pod | 控制器 | `kubectl describe` 上一层对象 | 四 |
| `Pending` | 调度器 | `kubectl events --for pod/<名>` 读 FailedScheduling | 五 |
| `SchedulingGated`，或 `Pending` 没有事件 | 调度前 | 看 `schedulingGates` 和 `schedulerName` | 五 |
| `ContainerCreating` 及各种 `Err…` | kubelet | `kubectl events --for pod/<名>` | 六 |
| `CrashLoopBackOff` | 容器 | `lastState.terminated` 和 `logs --previous` | 七 |
| `Running` 但 `READY` 不满，或 Service 不通 | 容器 / Service | `Unhealthy` 事件；EndpointSlice | 七 |
| `Terminating` 很久、`Evicted`、`Unknown` | kubelet / 节点 | `finalizers`；`kubectl describe node` | 八 |
| 新节点用不了 GPU | 节点代理 | `kubectl get ds -A -o wide` | 九 |

Table: 从现象到第一条命令

### 2. AI 作业特有的问题去哪一篇

上面的方法定位到"是哪一站、哪个组件"为止。AI 作业还有一批问题出在组件内部，Kubernetes 的事件里只看得到表象，在后面讲对应组件的文章里展开：

| 现象 | Kubernetes 里看到的 | 去哪一篇 |
|---|---|---|
| GPU 掉卡、Xid 错误，卡被标成 Unhealthy | `Allocatable` 里的 GPU 变少；Pod 报 CUDA 错误退出 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 驱动与 CUDA 版本不匹配 | 容器 `Running`，日志里 CUDA 初始化失败 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 作业的 Pod 部分 Running、部分 Pending；队列不放行 | `Pending`，或作业一直 suspended | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| NCCL 初始化超时、走了错误的网卡、带宽只有预期的几分之一 | 所有 Pod 都 `Running`，训练不前进或很慢 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| checkpoint 写得慢，或保存时被驱逐 | `Evicted`（`ephemeral-storage`）；训练步之间长时间停顿 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 训练 hang、某个 rank 拖慢整体 | 所有 Pod 都 `Running`、没有任何事件 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) |

Table: AI 作业特有的问题，以及讲它们的文章

**说明**：最后三行有一个共同点：Kubernetes 认为一切正常，事件里什么都没有。这类问题只能靠训练进程自己的日志、NCCL 的调试输出和 GPU 指标来查，平台要提前把这些收集起来。

## 十一、本文小结

- **信息在四处**
  - Pod 的 `status`：现在的状态和上一次退出的原因。
  - 事件：单独的对象，默认只留 1 小时，记录每一站组件做了什么。
  - 容器日志：在节点上，按 `restartCount` 编号，`--previous` 读上一次。
  - 组件日志：事件只有一句话时，看控制器、调度器、kubelet、containerd 自己的日志。
- **按站排查**
  - `STATUS` 指出 Pod 停在哪一站；去那一站的组件留下的事件里找原因。
  - 看不到 Pod：看上一层对象的事件（`FailedCreate`）和 conditions。
  - `Pending`：FailedScheduling 的数字是节点数，逐条排除；没有事件就查调度门和 `schedulerName`。
  - `ContainerCreating`：准入、挂卷、建沙箱、拉镜像、建容器、启动，按顺序各有各的报错。
  - `CrashLoopBackOff`：看 `lastState.terminated` 的 reason 和退出码，再看 `logs --previous`。
- **几个容易误判的地方**
  - `OOMKilled` 是主机内存，不是显存。
  - 强制删除不保证节点上的进程停了。
  - 节点掉线后，Pod 默认还要等 5 分钟才被驱逐。

## 十二、自测

1. 提交了一个 Job，`kubectl get pods` 什么都没有，`kubectl describe job` 里有一条 `FailedCreate` 事件，消息里有 `exceeded quota`。问题出在哪一站？为什么 `kubectl apply` 没有报错？

   <details markdown="1"><summary>答案</summary>

   出在 API server 的准入（ResourceQuota），但被拒的是 Job Controller 创建 Pod 的请求，不是你创建 Job 的请求。Job 本身没有超配额，写入成功了；之后 Job Controller 去建 Pod 被拒，错误只能记在 Job 的事件上。

   </details>

2. 一条 FailedScheduling 消息是 `0/6 nodes are available: 2 Insufficient nvidia.com/gpu, 4 node(s) didn't match Pod's node affinity/selector.`，这说明了什么？先查什么？

   <details markdown="1"><summary>答案</summary>

   6 个节点里，4 个因为标签不符被排除，2 个标签符合但 GPU 剩余量不够。先确认 Pod 要求的标签是不是本来就只有这 2 个节点有；如果是，问题就是这 2 个节点的卡被占满了，看 `kubectl describe node` 的 `Allocated resources`。

   </details>

3. 一个 Pod 的 `STATUS` 是 `CrashLoopBackOff`，`lastState.terminated` 是 `exitCode: 137`、`reason: Error`。和 `reason: OOMKilled` 有什么不同？下一步看什么？

   <details markdown="1"><summary>答案</summary>

   两者都是被 SIGKILL 杀掉。`OOMKilled` 是容器内存超过 limit 被内核杀；`Error` + 137 说明不是内存的原因，而是有人发了 SIGKILL，最常见的是 liveness probe 失败后宽限期满。下一步看事件里有没有 `Unhealthy` 和 `Killing`。

   </details>

4. 训练进程报 `CUDA out of memory` 退出，`kubectl get pods` 会显示 `OOMKilled` 吗？

   <details markdown="1"><summary>答案</summary>

   不会。`OOMKilled` 只表示容器的主机内存超过了 cgroup 的限制、被内核杀掉。显存不够是 CUDA 在进程里抛出的异常，进程以普通错误退出（退出码通常是 1），`reason` 是 `Error`，要看日志才知道是显存不够。

   </details>

5. 一个 Pod 一直 `Pending`，`kubectl describe pod` 的事件一条都没有。可能是什么原因？

   <details markdown="1"><summary>答案</summary>

   调度器根本没处理它。可能是 `spec.schedulerName` 指向的调度器没在跑；也可能 `spec.schedulingGates` 不为空，这时 `STATUS` 会显示 `SchedulingGated`；还可能默认调度器本身出了问题，这时会有很多 Pod 同时这样。

   </details>

6. 一台 GPU 节点断网了，上面训练作业的 Pod 显示 `Terminating` 很久。用 `--grace-period=0 --force` 强制删除有什么风险？

   <details markdown="1"><summary>答案</summary>

   强制删除只是让 API server 不再等 kubelet 确认，节点上的进程可能还在跑。Job 或 JobSet 立刻建出同一编号的新 Pod，新旧两个进程可能同时写同一个 checkpoint 目录，或同时加入同一个训练通信组。应该先确认节点已经关机或进程已经停止，再强制删除。

   </details>

[^q0]: 四处：Pod 的 `status`（`kubectl get pod -o yaml` / `describe`），只有现在的状态和上一次退出的原因；事件（`kubectl events --for pod/<名>`），单独的对象、默认留 1 小时，记录每一站的组件做了什么；容器日志（`kubectl logs [--previous]`），在节点上按 `restartCount` 编号；组件日志，事件只有一句话时看控制器、调度器、kubelet、containerd 自己的日志。详见[第二章](#二排障信息存在哪里)。
[^q1]: 看不到 Pod，停在 API server 或控制器，看上一层对象的事件；`Pending` / `SchedulingGated` 停在调度器或调度前；`ContainerCreating` 和各种拉镜像、建容器的错误停在 kubelet；`CrashLoopBackOff`、`OOMKilled`、`READY` 不满是容器自己的问题；`Terminating` 很久、`Evicted`、`Unknown` 是删除、驱逐或节点失联。详见[第三章](#三从-status-判断-pod-停在哪一站)。
