---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（00-3）：Kubernetes 实战——五个平台场景，从原生写法到扩展组件"
subtitle: "Kubernetes in Practice: Five Platform Scenarios, from Native Objects to Extensions"
tags: [Kubernetes, AI-Infra]
catalog: true
date: 2026-09-16
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Kubernetes v1.38.0、KServe v0.21.0、GPU Operator v26.7.3、Kueue v0.21.2 发布于本文日期之后。

[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html)讲了对象和它们的字段，[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)讲了一个 Pod 从提交到运行要经过的五个组件。本文用这些概念把 AI 平台上最常做的五件事配出来：每个场景先给能直接用的配置，再给验证它生效的命令，然后列出这个场景最常见的出错方式，以及去哪里看原因；最后换成平台上常装的扩展组件再做一遍。

> **用原生 Kubernetes 跑一个多机训练作业、上线一个推理服务、让几个团队共用一批 GPU，各要配哪些对象、哪些字段？[^q0] 配完以后怎样确认它生效了？[^q1] 出了问题，信息存在哪几处，怎样从 `kubectl get pods` 的 `STATUS` 判断 Pod 停在哪一站？[^q2] 换成 TrainJob、InferenceService、Kueue 这些扩展组件以后，少写了什么，出错时又多出哪几处要看？[^q3]**

每个场景先只用 Kubernetes 自带的对象：扩展组件最后生成的也是这些对象，Pod 出了问题，还是在这一层查。再换成扩展组件做一遍，看它替你写了哪些东西、多出哪几层对象。各组件的原理和更多用法（成组调度、拓扑感知、GPU 切分、RDMA 网络等）在后面讲对应组件的文章里，第九章列出了各去哪一篇。源码以 Kubernetes v1.38.0 为准，扩展组件是 Kubeflow Trainer v2.4.0、JobSet v0.13.0、KServe v0.21.0、GPU Operator v26.7.3、Kueue v0.21.2；文中的事件消息按源码里的格式写出，节点名、Pod 名是示意。

## 一、总览

本文按场景组织，每个场景是平台上一件具体要做的事，最后一节换成扩展组件。第二章先讲出错时去哪里找信息，并按 Pod 停在哪一站列出通用的报错；后面每个场景的「出错时」只讲这个场景特有的问题；场景之间按依赖排序：训练和推理先跑通，再把 GPU 节点隔出来、接上共享存储，最后是多团队共用时的配额、优先级和权限。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先讲出错时去哪找信息，再按依赖顺序配五个场景，最后汇成排查清单并指向讲 AI 作业特有问题的文章
flowchart TB
    C2["<b>排障的基本功（第二章）</b><br/>• 四个来源：status、事件、日志、组件日志<br/>• 从 STATUS 判断 Pod 停在哪一站<br/>• 停在 API server、控制器、调度器、kubelet 各查什么"]
    subgraph GS["五个场景（第三至七章）"]
        direction TB
        C3["<b>两机 16 卡的训练作业（第三章）</b><br/>• Indexed Job + headless Service<br/>• 节点掉线怎样处理<br/>• 换成 TrainJob"]
        C4["<b>上线一个推理服务（第四章）</b><br/>• Deployment、三种 probe、Service<br/>• 换成 KServe"]
        C5["<b>把 GPU 节点隔出来（第五章）</b><br/>• 标签、污点与容忍<br/>• 换成 GPU Operator"]
        C6["<b>接上共享存储（第六章）</b><br/>• 静态 PV 与 PVC<br/>• 换成 CSI 驱动"]
        C7["<b>多团队共用一批 GPU（第七章）</b><br/>• ResourceQuota、PriorityClass、RBAC<br/>• 换成 Kueue"]
        C3 -->|"训练跑通，再上线推理"| C4
        C4 -->|"两类负载都要 GPU 节点"| C5
        C5 -->|"训练要写 checkpoint"| C6
        C6 -->|"几个团队共用这批资源"| C7
    end
    C8["<b>回顾：排查清单（第八章）</b><br/>从现象到停在哪一站、第一条命令"]
    C9["<b>AI 作业特有的问题（第九章）</b><br/>Kubernetes 认为一切正常时去哪一篇"]
    C2 -->|"每个场景的「出错时」都用它"| C3
    C7 -->|"五个场景的出错方式汇总"| C8
    C8 -->|"事件里看不到原因的问题"| C9
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef scene fill:#e3f2fd,stroke:#1565c0;
    class C2,C8,C9 base;
    class C3,C4,C5,C6,C7 scene;
```

**说明**：

- **排障的基本功**：信息存在 Pod 的 status、事件、容器日志和组件日志四处，`STATUS` 指出 Pod 停在五个组件中的哪一站，再按站点列出报错和要查的地方（[第二章](#二排障的基本功信息在哪pod-停在哪一站)）。
- **场景一 训练作业**：Indexed Job + headless Service 跑 `torchrun`，失败策略、`/dev/shm` 和节点失联的处理；换成 `TrainJob` 后平台把这些写进 runtime（[第三章](#三场景一跑一个两机-16-卡的训练作业)）。
- **场景二 推理服务**：Deployment 加三种 probe 和 Service，滚动更新用 `maxSurge: 0`；换成 KServe 的 `InferenceService`（[第四章](#四场景二上线一个推理服务)）。
- **场景三 GPU 节点**：污点隔开普通负载，节点代理和作业带容忍；换成 GPU Operator 在新节点上自动装齐组件（[第五章](#五场景三把-gpu-节点隔出来)）。
- **场景四 共享存储**：`ReadWriteMany` 的 PVC 写 checkpoint，本地盘设 `ephemeral-storage` 上限；换成 CSI 驱动按需建卷（[第六章](#六场景四接上共享存储写-checkpoint)）。
- **场景五 多团队**：ResourceQuota 限总量、PriorityClass 决定谁让路、ServiceAccount + Role 给最小权限；换成 Kueue 让作业排队、借用空闲配额（[第七章](#七场景五多团队共用一批-gpu)）。
- **排查清单**：把五个场景的出错现象按「停在哪一站、第一条命令」汇成一张表（[第八章](#八回顾排查清单)）。
- **AI 作业特有的问题**：掉卡、版本不匹配、NCCL 走错网卡、训练 hang 这类问题 Kubernetes 的事件里看不到，列出各去哪一篇（[第九章](#九ai-作业特有的问题去哪一篇)）。

| 章 | 场景 | 只用自带的对象与字段 | 换成扩展组件 | 出错时最常见的现象 |
|---|---|---|---|---|
| 二 | 排障的基本功 | Pod 的 status、事件、日志<br/>`STATUS` 与五个组件的对应<br/>停在前四站时的报错对照表 | — | 提交被拒；看不到 Pod；`Pending`；`ContainerCreating` |
| 三 | 跑一个两机 16 卡的训练作业 | Indexed Job、headless Service<br/>`backoffLimit: 0`、`/dev/shm`<br/>节点失联时的 `tolerationSeconds` | Kubeflow Trainer：`TrainJob` + 平台写的 runtime | 两个 rank 会合不上；`Terminating` 很久 |
| 四 | 上线一个推理服务 | Deployment、三种 probe、Service<br/>`maxSurge: 0` 的滚动更新 | KServe：`InferenceService` | `CrashLoopBackOff`；`READY 0/1`；Service 不通；滚动更新卡住 |
| 五 | 把 GPU 节点隔出来 | 节点标签、污点与容忍<br/>DaemonSet 的节点选择 | GPU Operator：`ClusterPolicy` | `untolerated taint`；新节点没有 GPU |
| 六 | 接上共享存储，写 checkpoint | NFS 的 PV、PVC<br/>`ephemeral-storage` | CSI 驱动：StorageClass 按需建卷 | PVC 不绑定；`Evicted` |
| 七 | 多团队共用一批 GPU | Namespace、ResourceQuota<br/>PriorityClass 与抢占<br/>ServiceAccount 与 RBAC | Kueue：ClusterQueue、LocalQueue | `exceeded quota`；`Preempted`；`forbidden`；作业一直挂起 |
| 八 | 回顾：排查清单 | — | — | — |
| 九 | AI 作业特有的问题去哪一篇 | — | — | — |
| 十 | 本文小结 | — | — | — |
| 十一 | 自测 | 10 道题 | — | — |

Table: 本文的章节安排

训练作业叫 `sft-2node`，在团队的命名空间 `team-a` 里；推理服务叫 `qwen-chat`，在专放线上服务的命名空间 `serving` 里，不占 `team-a` 的 GPU 配额（第七章）。集群有一台控制面节点 `cp-1`、两台 CPU 节点、四台 8 卡 GPU 节点 `gpu-1` … `gpu-4`。

## 二、排障的基本功：信息在哪，Pod 停在哪一站

### 1. 四个来源

| 来源 | 存在哪 | 怎么读 | 回答什么问题 |
|---|---|---|---|
| Pod 的 `status` | Pod 对象里 | `kubectl get pod <名> -o yaml`<br/>`kubectl describe pod <名>` | 现在处在什么状态；容器上一次为什么退出 |
| 事件（Event） | 单独的 Event 对象，默认保留 1 小时 | `kubectl events --for pod/<名>`<br/>`kubectl describe` 的末尾 | 每一站的组件做了什么、为什么失败 |
| 容器日志 | Pod 所在节点上的文件 | `kubectl logs <名> -c <容器> [--previous]` | 应用自己打印的错误 |
| 组件日志 | 控制器、调度器、webhook、节点插件的 Pod 日志；节点上 kubelet 和 containerd 的 journald | `kubectl -n <命名空间> logs deploy/<组件>`<br/>节点上 `journalctl -u kubelet` | 事件里只有一句话时，组件为什么这么做 |

Table: 排障信息的四个来源

下面各节用后面几章的训练作业 `sft-2node` 和推理服务 `qwen-chat` 当例子，它们的配置到那几章再看。以反复崩溃的推理 Pod `qwen-chat-7c9f5d8b6-m4t2x` 为例，前三处的信息如下：

![排障信息存在哪里：Pod 的 status、单独的 Event 对象与节点上的日志文件](/img/in-post/kubernetes-in-practice-five-scenarios-native-to-extensions-info-sources.svg)

**说明**：

- **`status` 只有现在和上一次。**容器上一次以 `OOMKilled`、退出码 137 结束，现在在等重启（`CrashLoopBackOff`），重启过 3 次。再早的退出原因不在这里。
- **事件是单独的对象，靠 `involvedObject` 指向 Pod。**它由 kube-apiserver 的 `--event-ttl` 控制保留时间，默认 1 小时；一小时前的失败原因要靠组件日志，或平台另外收集的事件。同一原因反复出现时不新建事件，而是给 `count` 加一，`kubectl events` 的时间列显示成 `(x7 over 3m)` 的形式。
- **日志文件按 `restartCount` 编号。**容器在等重启时，`kubectl logs` 和 `kubectl logs --previous` 读的都是刚退出的那个 `3.log`；下一次启动后，新日志写进 `4.log`，`--previous` 才和不带参数的结果不同。Pod 删掉后，这些文件随之清掉，日志要保留就得由平台收集。
- **`describe` 把前两处拼在一起，不含日志。**它打印 Pod 的字段，末尾附上 `involvedObject` 指向它的事件。

```bash title="查一个 Pod 的常用命令"
kubectl -n serving get pods -o wide
kubectl -n serving describe pod qwen-chat-7c9f5d8b6-m4t2x
kubectl -n serving events --for pod/qwen-chat-7c9f5d8b6-m4t2x
kubectl -n serving events --types=Warning
kubectl -n serving logs qwen-chat-7c9f5d8b6-m4t2x -c vllm --previous
kubectl -n serving get pod qwen-chat-7c9f5d8b6-m4t2x \
  -o jsonpath='{.status.containerStatuses[0].lastState}'
```

**说明**：

- **前两条看全貌。**`get pods -o wide` 列出所有 Pod 的 `STATUS`、重启次数和所在节点；`describe` 打印一个 Pod 的字段和事件。
- **中间两条只看事件。**`--for` 只看这个 Pod 的，`--types=Warning` 看整个命名空间的告警。`kubectl events` 按时间排好序；`kubectl get events` 默认不排序，要加 `--sort-by=.lastTimestamp`。
- **最后两条看上一次运行。**`logs --previous` 是上一次运行的日志，`lastState` 是上一次的退出原因和退出码。

### 2. 从 STATUS 判断 Pod 停在哪一站

`kubectl get pods` 的 `STATUS` 列不是 phase，而是从 Pod 的各层状态里挑一个最具体的显示出来：Pod 级的 `reason`（如 `Evicted`）优先，其次是带调度门时的 `SchedulingGated`，然后是 init 容器、普通容器的 `waiting` / `terminated` 原因，正在删除时显示 `Terminating`。所以 `STATUS` 本身就指出了 Pod 停在哪一站：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从 kubectl get pods 的 STATUS 判断 Pod 停在哪一站
flowchart LR
    Q{"kubectl get pods<br/>STATUS 是什么？"}
    A["<b>根本看不到 Pod</b><br/>• 停在 API server 或控制器<br/>• 看上层对象的 status 和事件（第 3、4 节）"]
    B["<b>Pending、SchedulingGated</b><br/>• 停在调度器，或还在调度前排队<br/>• 看 FailedScheduling 事件和调度门（第 5 节）"]
    C["<b>ContainerCreating、ErrImagePull、<br/>ImagePullBackOff、CreateContainerConfigError</b><br/>• 已绑定节点，停在 kubelet<br/>• 看 kubelet 发的事件（第 6 节）"]
    D["<b>CrashLoopBackOff、Error、OOMKilled、<br/>Running 但 READY 不满</b><br/>• 容器跑起来了，自己出了问题<br/>• 看 lastState 和日志（第四章）"]
    E["<b>Terminating 很久、Evicted</b><br/>• 删除、驱逐或节点失联<br/>• 看 finalizer 和节点状态（第三、六章）"]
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

- **一站一站往前推。**这五类和[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)里 Pod 经过的五个组件一一对应。Pod 停在哪一站，就去那一站的组件留下的事件里找原因；那一站之前的步骤都已经成功了，不用再查。
- **同一个 Pod 的 `STATUS` 会在几个值之间跳。**镜像拉不下来时，`ErrImagePull` 和 `ImagePullBackOff` 交替出现；容器反复崩溃时，`Error`（或 `OOMKilled`）和 `CrashLoopBackOff` 交替出现。这些都是同一个问题，看事件就知道是哪个。

### 3. 停在 API server：提交被拒

请求在 API server 被拒时，对象没有写进 etcd，`kubectl` 当场返回错误：

| 错误消息的样子 | 被谁拒 | 查什么 |
|---|---|---|
| `User "alice" cannot create resource "jobs" in API group "batch" in the namespace "team-a"` | 鉴权（RBAC） | `kubectl auth can-i create jobs -n team-a --as=alice`；补 Role 和 RoleBinding（第七章） |
| `admission webhook "<名>" denied the request: <原因>` | 某个 webhook 明确拒绝 | 读冒号后面的原因，它是 webhook 自己写的 |
| `Internal error occurred: failed calling webhook "<名>": failed to call webhook: Post "https://…": … connection refused` | webhook 的服务连不上，且 `failurePolicy: Fail` | 本节末尾的命令 |
| `The Job "sft-2node" is invalid: spec.template.spec.restartPolicy: Required value: valid values: "OnFailure", "Never"` | 字段校验 | 消息里指出了哪个字段、能填什么；这里是漏写了 `restartPolicy` |

Table: 提交时 API server 返回的几类错误

webhook 的服务连不上时，结果取决于它的 `failurePolicy`：`Fail` 让所有匹配的写请求失败，`Ignore` 让检查被悄悄跳过。前者是一次故障挡住所有人，后者是一段时间里本该被改写、被拒绝的对象全部放了进去：

```bash title="找出出错的 webhook，看它指向的服务有没有后端"
kubectl get mutatingwebhookconfigurations
kubectl get validatingwebhookconfigurations
kubectl get mutatingwebhookconfiguration <配置名> -o yaml
kubectl -n <命名空间> get endpointslices \
  -l kubernetes.io/service-name=<服务名>
```

**说明**：

- **错误消息里的 webhook 名，对应配置里 `webhooks[].name`。**按名字找到那一条，看它的 `failurePolicy` 和 `clientConfig.service`，再用最后一条命令看这个服务有没有后端（加 `-o yaml` 看每个地址的 `conditions.ready`）。没有 ready 的后端，就去看 webhook 的 Deployment：常见原因是它的 Pod 起不来，或证书过期（报错里是 `x509: …`）。
- **预期的改写没生效，查选择器。**`namespaceSelector` 和 `objectSelector` 没选中的对象，webhook 根本不会被调用，也不会有任何报错。

### 4. 停在控制器：提交成功了，但 Pod 没出来

`kubectl apply` 成功了，`kubectl get pods` 却什么都没有。Pod 不是你创建的，是 Job Controller 创建的；它的创建请求被拒时，错误不会返回给你，而是记在 Job 的事件上：

```mermaid
%% 图：控制器建 Pod 被配额拒绝：错误记在 Job 的事件上，Pod 不存在
sequenceDiagram
    participant U as kubectl
    participant API as kube-apiserver
    participant JC as Job Controller
    U->>API: 创建 Job sft-2node
    API-->>U: 成功
    API-->>JC: watch：新 Job
    JC->>API: 创建 Pod sft-2node-0-…
    API-->>JC: 拒绝：exceeded quota
    JC->>API: 在 Job sft-2node 上记事件<br/>FailedCreate：Error creating: …
    Note over U,API: kubectl get pods 什么都看不到<br/>kubectl describe job sft-2node 才看得到原因
```

**说明**：

- **先看上一层对象，再往上看。**`TrainJob` 这类对象中间还隔着 JobSet 和 Job，要从最上面一层开始逐层 `kubectl describe`，看停在哪一层（[第三章第 4 节](#4-换成-trainjob平台写一次-runtime每个作业十几行)有层级表）。
- **`FailedCreate` 冒号后面就是 API server 拒绝 Pod 的原因**，读法和上一节一样：配额用满是 `exceeded quota`（[第七章](#七场景五多团队共用一批-gpu)），webhook 拒绝是 `admission webhook … denied the request`。
- **连 `FailedCreate` 都没有**，说明控制器还没动手：Job 的 `spec.suspend` 是 `true`（在 Kueue 里排队），或负责这种对象的控制器没在跑。

### 5. 停在调度器：Pending，读懂 FailedScheduling

Pod 已经存在、`STATUS` 是 `Pending`、`PodScheduled` 为 False 时，调度器会在 Pod 上记一条 `FailedScheduling` 事件。消息的格式在调度器源码里是固定的：先是总数，再是 Filter 阶段每条原因各被几个节点报告，最后是抢占的结果。

![一条 FailedScheduling 消息怎么读：每段对应调度的哪一步、哪几个节点](/img/in-post/kubernetes-in-practice-five-scenarios-native-to-extensions-failedscheduling.svg)

**说明**：

- **数字是节点数，不是 Pod 数。**`6 Insufficient nvidia.com/gpu` 是说有 6 个节点因为 GPU 不够被排除：4 台 GPU 节点的卡已经分完，2 台 CPU 节点本来就没有卡。一个节点可能同时报好几条原因，所以各条加起来可能大于节点总数。
- **原因按字典序排，不按重要性。**要逐条看，每条对应一类节点；把每类节点的问题都排除，Pod 才有地方去。
- **PreFilter 失败时只有一句话。**比如 PVC 还没绑定，消息是 `0/7 nodes are available: pod has unbound immediate PersistentVolumeClaims.`，不会逐个节点列原因，因为根本没走到逐个节点过滤那一步。
- **`preemption:` 一段说明抢占也帮不上。**`Preemption is not helpful for scheduling` 表示在这些节点上赶走谁都没用：污点、标签不对，或整台节点的总量就不够（CPU 节点上没有 GPU）；`No preemption victims found` 表示资源不够、但节点上没有优先级更低的 Pod 可赶。

| Filter 原因 | 意思 | 查什么 | 修法 |
|---|---|---|---|
| `Insufficient <资源>` | 这几台节点的剩余量不够 | `kubectl describe node <名>` 对照 `Allocatable` 和 `Allocated resources` | 等资源释放；降低 requests；扩节点 |
| `Too many pods` | 节点上的 Pod 数到了上限（默认 110） | 同上，看 `pods` 一项 | 换节点，或调 kubelet 的 `maxPods` |
| `node(s) had untolerated taint(s)` | 节点有污点，Pod 没有对应的容忍 | `kubectl get nodes -o custom-columns=NAME:.metadata.name,TAINTS:.spec.taints` | Pod 加容忍（第五章）；或这些节点本来就不该给它用 |
| `node(s) didn't match Pod's node affinity/selector` | 没有节点带 Pod 要求的标签 | `kubectl get nodes -L nvidia.com/gpu.product` | 改 `nodeSelector` / affinity，或给节点补标签 |
| `pod has unbound immediate PersistentVolumeClaims` | PVC 还没绑到 PV | `kubectl describe pvc <名>` 的事件 | 第六章 |

Table: FailedScheduling 里最常见的几条原因

Pending 但没有 FailedScheduling 事件，说明调度器根本没尝试过这个 Pod：

| 现象 | 原因 | 查什么 |
|---|---|---|
| `STATUS` 是 `SchedulingGated` | `spec.schedulingGates` 不为空，调度器不会处理它 | `kubectl get pod <名> -o jsonpath='{.spec.schedulingGates}'`；门是 Kueue 加的（`kueue.x-k8s.io/admission`），就去看它的 Workload |
| `Pending`，事件完全为空 | `spec.schedulerName` 指向的调度器没在跑 | `kubectl get pod <名> -o jsonpath='{.spec.schedulerName}'`，再看那个调度器的 Pod |
| 很多 Pod 都 `Pending`，都没有事件 | 默认调度器本身不正常 | `kubectl -n kube-system get pods -l component=kube-scheduler` 和它的日志 |

Table: Pending 但没有调度事件的三种情况

### 6. 停在 kubelet：ContainerCreating，准入加五步各报什么错

Pod 绑定到节点后，那台节点的 kubelet 先准入，再按固定顺序做五步，哪一步失败，就在 Pod 上记哪一类事件：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：kubelet 建一个 Pod：准入加五步，以及每一步失败时的事件
flowchart TB
    S0["<b>⓪ 准入：再核一次资源</b><br/>• 失败：Pod 直接变成 Failed<br/>• reason：OutOfcpu、OutOfnvidia.com/gpu 等"]
    S1["<b>① 挂卷</b><br/>• kubelet 挂 NFS 等自带的卷，或调 CSI 驱动<br/>• 失败：FailedMount<br/>• 云盘要先由控制面挂到节点，失败记 FailedAttachVolume"]
    S2["<b>② 建沙箱</b><br/>• containerd 建沙箱，调 CNI 配网卡<br/>• 失败：FailedCreatePodSandBox"]
    S3["<b>③ 拉镜像</b><br/>• 失败：ErrImagePull，之后退避重试显示 ImagePullBackOff"]
    S4["<b>④ 建容器</b><br/>• 生成容器配置，注入设备（CDI）<br/>• 失败：CreateContainerConfigError、CreateContainerError"]
    S5["<b>⑤ 启动容器</b><br/>• 失败：RunContainerError<br/>• 启动之后的问题见第四章"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5
    classDef bad fill:#fdecea,stroke:#c62828;
    classDef step fill:#e6f4ea,stroke:#2e7d32;
    class S0 bad;
    class S1,S2,S3,S4,S5 step;
```

| 事件或 STATUS | 卡在哪一步 | 常见原因 | 查什么 |
|---|---|---|---|
| `OutOfnvidia.com/gpu`，Pod 变成 Failed | ⓪ 准入 | 两个调度器同时把最后几张卡分了出去；device plugin 重启后上报的数变少了 | Pod 的 `status.message`：`Pod was rejected: Node didn't have enough resource: …`；由控制器建的 Pod 会被重建，裸 Pod 要自己重提 |
| `FailedAttachVolume`：`… Volume is already used by pod(s) …` | ① 挂卷之前，控制面把盘挂到节点 | 块存储的 PVC 是 `ReadWriteOnce`、已经挂在别的节点上 | 这条事件由 kube-controller-manager 里的挂盘控制器记，不在 kubelet 日志里；`kubectl get volumeattachments` 看盘挂在哪台 |
| `FailedMount`：`Unable to attach or mount volumes: unmounted volumes=[ckpt] …` | ① 挂卷 | NFS 卷所在节点没装 NFS 客户端；CSI 节点插件没在这台节点上跑；引用的 ConfigMap / Secret 不存在 | 事件里列出的卷名；CSI 驱动在这台节点上的 Pod |
| `FailedCreatePodSandBox`：`Failed to create pod sandbox: … failed to setup network …` | ② 建沙箱 | CNI 插件没装好或没就绪；Multus 引用的 NetworkAttachmentDefinition 不存在；IP 地址池用完 | 节点上的 CNI 插件 Pod 的日志；Multus 见[《RDMA 进容器》](/rdma-networking-in-containers.html) |
| `ErrImagePull` / `ImagePullBackOff`：`Back-off pulling image "…"` | ③ 拉镜像 | 镜像名或 tag 写错；私有仓库没配 `imagePullSecrets`；镜像太大、拉得慢 | 事件里 `Failed to pull image` 后面的原因（`not found`、`unauthorized`、超时） |
| `CreateContainerConfigError` | ④ 建容器 | 环境变量引用的 ConfigMap / Secret 或其中的键不存在 | 事件的 message 指出了缺的是哪一个 |
| `CreateContainerError` | ④ 建容器 | 运行时建容器失败；GPU 的 CDI 设备名找不到、注入失败 | 事件 message；节点上 `journalctl -u containerd`；GPU 注入见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| `RunContainerError`，之后转为 `CrashLoopBackOff` | ⑤ 启动 | `command` 指向的程序在镜像里不存在或没有执行权限 | 事件 message；`lastState.terminated` 的 `reason` 是 `StartError`、退出码 128，message 写明原因 |

Table: ContainerCreating 阶段的报错，按 kubelet 的步骤排列

**说明**：

- **⓪ 准入失败是唯一不重试的。**kubelet 把 Pod 标成 Failed 就不管了；其他几步失败后，kubelet 会按退避间隔一直重试，`STATUS` 停在 `ContainerCreating` 或在几个值之间跳。
- **挂卷在建沙箱之前。**一个 Pod 同时卷挂不上、网络也有问题时，先只会看到 `FailedMount`；卷修好后才会出现网络的错误。
- **镜像拉得慢不报错。**几十 GB 的镜像可能要拉十几分钟，这期间只有一条 `Pulling` 事件、没有错误。用 `kubectl events` 看 `Pulling` 和 `Pulled` 两条之间隔了多久；怎样缩短见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)。

kubelet 的事件只带了外部组件返回的第一层错误。要看完整原因，去 Pod 所在节点：

```bash title="在 Pod 所在节点上看 kubelet 和 containerd 的日志"
kubectl -n team-a get pod sft-2node-0-x2v9q -o jsonpath='{.spec.nodeName}'
journalctl -u kubelet --since "10 min ago" | grep sft-2node-0-x2v9q
journalctl -u containerd --since "10 min ago" | grep -i error
crictl pods --name sft-2node-0-x2v9q
```

**说明**：

- **第一条在任意能连集群的机器上执行，找到 Pod 所在的节点；后三条在那台节点上执行**，依次看 kubelet 的日志、containerd 的报错、沙箱有没有建出来。
- **不能登录节点时用 `kubectl debug`。**`kubectl debug node/<节点名> -it --image=busybox:1.37.0` 会在节点上起一个共享主机命名空间的 Pod，节点的根文件系统挂在容器里的 `/host`。

容器启动之后的问题（`CrashLoopBackOff`、probe 失败、Service 不通）在[第四章](#四场景二上线一个推理服务)，用推理服务当例子；`Terminating` 很久在[第三章](#三场景一跑一个两机-16-卡的训练作业)，`Evicted` 在[第六章](#六场景四接上共享存储写-checkpoint)。

### 7. 小结

- 排障信息在四处：Pod 的 `status`、事件、容器日志、组件日志；`describe` 只拼了前两处。
- `STATUS` 指出 Pod 停在哪一站，去那一站的组件留下的事件里找原因。
- kubectl 报错看消息本身；看不到 Pod 看上一层对象的事件；`Pending` 读 FailedScheduling，数字是节点数；`ContainerCreating` 按准入、挂卷、建沙箱、拉镜像、建容器、启动的顺序查。

## 三、场景一：跑一个两机 16 卡的训练作业

### 1. 配置：Indexed Job + headless Service

`team-a` 要在两台 GPU 节点上用 `torchrun` 跑一次 SFT，每台 8 卡。不装 Kubeflow Trainer，只用原生对象，要写一个 headless Service 和一个 Indexed Job：

```yaml title="sft-2node.yaml：两机 16 卡的 torchrun 作业"
apiVersion: v1
kind: Service
metadata:
  name: sft-2node
  namespace: team-a
spec:
  clusterIP: None
  publishNotReadyAddresses: true      # Pod 还没 Ready 时名字也能解析
  selector:
    batch.kubernetes.io/job-name: sft-2node
---
apiVersion: batch/v1
kind: Job
metadata:
  name: sft-2node
  namespace: team-a
spec:
  completionMode: Indexed
  completions: 2
  parallelism: 2
  backoffLimit: 0                     # 任何一个 Pod 失败，整个作业就失败
  activeDeadlineSeconds: 86400        # 最多跑一天
  ttlSecondsAfterFinished: 3600       # 结束一小时后连 Pod 一起清理
  template:
    spec:
      subdomain: sft-2node
      restartPolicy: Never
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
      - key: node.kubernetes.io/unreachable
        operator: Exists
        effect: NoExecute
        tolerationSeconds: 60         # 节点失联 60 秒就把 Pod 赶走，默认是 300
      containers:
      - name: trainer
        image: pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime
        command: ["torchrun", "/workspace/train.py"]
        env:
        - name: PET_NNODES
          value: "2"
        - name: PET_NPROC_PER_NODE
          value: "8"
        - name: PET_NODE_RANK
          valueFrom:
            fieldRef:
              fieldPath: metadata.annotations['batch.kubernetes.io/job-completion-index']
        - name: PET_MASTER_ADDR
          value: sft-2node-0.sft-2node
        - name: PET_MASTER_PORT
          value: "29500"
        resources:
          requests: {cpu: "32", memory: 256Gi}
          limits: {cpu: "32", memory: 256Gi, nvidia.com/gpu: 8}
        volumeMounts:
        - name: shm
          mountPath: /dev/shm
      volumes:
      - name: shm
        emptyDir:
          medium: Memory
          sizeLimit: 64Gi
```

**说明**：

- **headless Service 给每个 Pod 一个 DNS 名。**`clusterIP: None` 的 Service 不做负载均衡，只让 `<hostname>.<subdomain>` 能解析。Indexed Job 的 Pod hostname 是 `sft-2node-<编号>`，加上 `subdomain: sft-2node`，编号 0 的 Pod 就是 `sft-2node-0.sft-2node`，这是 `PET_MASTER_ADDR` 的值。
- **`backoffLimit: 0`：任何一个 Pod 失败，整个作业就失败。**多机训练的一个 rank 挂了，其他 rank 会卡在 NCCL 通信上；单独重建这一个 Pod，新进程也加不进已经建好的通信组。所以不管是程序报错、被抢占还是节点失联，都让 Job 判失败、删掉其余 Pod，再从 checkpoint 重提整个作业。
- **`/dev/shm` 要自己给。**容器默认的 `/dev/shm` 只有 64 MiB；PyTorch DataLoader 的 worker 进程靠共享内存传 batch，NCCL 在同一节点的卡之间也会用到它，不够时报 `Bus error` 或 NCCL 的共享内存错误。`medium: Memory` 的 `emptyDir` 用的是内存，算在容器的内存用量里，所以 `memory` 的 limit 要留出这 64 GiB。
- **节点失联的等待时间。**节点失联后，节点控制器给它加上 `node.kubernetes.io/unreachable` 污点；Pod 默认容忍 300 秒才被驱逐。训练作业等不了 5 分钟，这里改成 60 秒，让作业早点判失败、放出其余节点上的卡，时间线见第 3 节。

> [!NOTE] 什么时候可以只重建一个 Pod
>
> 批量推理、数据处理这类任务，每个编号各干各的，一个 Pod 被驱逐或抢占，单独补它就行。这时在 Job 里写 `podFailurePolicy`，对带 `DisruptionTarget` 条件（被抢占、因节点资源紧张被驱逐、因节点失联被删）的 Pod 用 `action: Ignore`，Job Controller 就重建它，不计入 `backoffLimit`。写了 `podFailurePolicy` 以后，`podReplacementPolicy` 默认变成 `Failed`：旧 Pod 真正结束了才建新的，所以节点失联、旧 Pod 一直 `Terminating` 时，不会马上补上。

### 2. 验证

```bash title="提交并确认两个 rank 都起来、互相找得到"
kubectl apply -f sft-2node.yaml
kubectl -n team-a get pods -l batch.kubernetes.io/job-name=sft-2node -o wide
kubectl -n team-a exec sft-2node-1-k7m2p -c trainer -- \
  getent hosts sft-2node-0.sft-2node
kubectl -n team-a logs -l batch.kubernetes.io/job-name=sft-2node -c trainer --prefix --tail=20
kubectl -n team-a get job sft-2node -o jsonpath='{.status.conditions}'
```

**说明**：

- **第二条看两个 Pod 是否都 `Running`、是否在两台不同的节点上。**`NODE` 列应该是两台 GPU 节点；同一台节点放不下 16 张卡，调度器自然会分开放。
- **第三条在编号 1 的 Pod 里解析编号 0 的 DNS 名。**解析不出来，`torchrun` 会卡在会合（rendezvous）阶段直到超时；先查 Service 的 `selector` 是否选中了 Pod，再查 Pod 的 `subdomain` 和 Service 名是否相同。
- **第四条看两个 rank 的日志。**`--prefix` 在每行前面标出是哪个 Pod 打的；两个 rank 都打印出训练步的 loss，说明会合和 NCCL 初始化都过了。
- **一个 `Running`、一个 `Pending`，作业照样跑不起来。**`Running` 的 rank 0 占着 8 张卡等 rank 1 会合。这不是配置错误，而是默认调度器一次只调一个 Pod，没有"成组"的语义，要用 Volcano 的 PodGroup 或 Kueue 加拓扑能力，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。
- **最后一条看作业的结局。**成功时有 `Complete`；失败时 `Failed` 条件的 `reason` 说明了原因，比如 `BackoffLimitExceeded`（有 Pod 失败，超过了 `backoffLimit`）、`DeadlineExceeded`（超过 `activeDeadlineSeconds`）。

### 3. 出错时：节点掉线，Pod 卡在 Terminating

`gpu-2` 断网后，依次发生：

1. **约 50 秒**：节点控制器收不到心跳，把 `gpu-2` 标成 `NotReady`，加上 `node.kubernetes.io/unreachable` 污点；
2. **再过 60 秒**（第 1 节的 `tolerationSeconds`）：上面的 `sft-2node-1-…` 被删除，`STATUS` 变成 `Terminating`。Job Controller 把它算作一次失败，超过 `backoffLimit: 0`，于是给 Job 写上 `FailureTarget` 条件，并删掉 `gpu-1` 上的 rank 0，放出那 8 张卡；
3. **之后停在这里**：`sft-2node-1-…` 一直是 `Terminating`。Job 要等自己的 Pod 全部结束才写 `Failed` 条件，所以 `Failed` 也迟迟不出现。

![gpu-2 断网后，Node、两个 rank 的 Pod 和 Job 在四个时刻的状态](/img/in-post/kubernetes-in-practice-five-scenarios-native-to-extensions-node-lost.svg)

Pod 一直 `Terminating`，是因为删除 Pod 只是给它打上 `deletionTimestamp`，真正从 API server 消失，要等 kubelet 确认容器已经停掉，以及 `metadata.finalizers` 被清空：

| 情况 | 怎么判断 | 处理 |
|---|---|---|
| finalizer 没被清掉 | `kubectl get pod <名> -o jsonpath='{.metadata.finalizers}'` 不为空 | 找到加这个 finalizer 的控制器，看它为什么没完成清理 |
| 容器停不下来 | 超过 `terminationGracePeriodSeconds` 很久；节点上 containerd 日志有报错 | 节点上排查运行时 |
| 节点失联 | `kubectl get node` 显示 `NotReady` | 恢复节点；恢复不了就先确认它已经关机，再按下面的说明清掉 Pod |

Table: Pod 卡在 Terminating 的三种情况

**说明**：

- **强制删除不保证进程停了。**`kubectl delete pod <名> --grace-period=0 --force` 只是让 API server 不再等 kubelet 确认。节点只是网络断了时，旧进程可能还在跑；你重提的作业（或第 4 节里 JobSet 重建的作业）会建出同一编号的新 Pod，两个进程可能同时往同一个 checkpoint 目录写。强制删除前，先确认节点已经关机或进程已经停止。
- **确认关机后，让控制面清理整台节点上的 Pod。**给节点打上 `kubectl taint nodes gpu-2 node.kubernetes.io/out-of-service=nodeshutdown:NoExecute`，kube-controller-manager 会强制删掉上面 `Terminating` 的 Pod；节点修好后要手动去掉这个污点。节点不再回来的，直接 `kubectl delete node gpu-2`，上面的 Pod 也会被清掉。
- **节点为什么 NotReady。**kubelet 定期更新自己的 Lease 对象作为心跳；心跳中断一段时间后，节点控制器把节点的 `Ready` 条件设为 `Unknown`，并加上 `node.kubernetes.io/unreachable` 污点（kubelet 在跑、但自己报告 `Ready=False` 时，加的是 `node.kubernetes.io/not-ready`）。`kubectl describe node` 的 Conditions 一段说明了节点哪里不健康。

### 4. 换成 TrainJob：平台写一次 runtime，每个作业十几行

`sft-2node.yaml` 有 60 多行，其中 headless Service、`PET_*` 环境变量、`/dev/shm`、容忍和失败策略，每个训练作业都一样。装上 Kubeflow Trainer v2.4.0（它依赖 JobSet v0.13.0）后，这些由平台写进一个 runtime，团队每次只写一个 `TrainJob`。`TrainJob` 怎样一层层变成 Pod，见[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)的[「自定义资源」](/kubernetes-extension-points-panorama-pod-stop-by-stop.html#三自定义资源crd控制器与-operator-模式)一章。

Trainer 随包装的 `torch-distributed` runtime 只有一个容器和镜像，不带 `/dev/shm`、容忍和失败策略。平台照第 1 节的写法另做一个 `torch-gpu`：

```yaml title="torch-gpu：平台写一次的 ClusterTrainingRuntime"
apiVersion: trainer.kubeflow.org/v1alpha1
kind: ClusterTrainingRuntime
metadata:
  name: torch-gpu
  labels:
    trainer.kubeflow.org/framework: torch
spec:
  mlPolicy:
    numNodes: 1
    torch: {}                         # 启用 torch 插件：注入 PET_* 环境变量
  template:                           # 一个 JobSet 的 spec
    spec:
      failurePolicy:
        maxRestarts: 2                # 任一 Job 失败，整组重建，最多 2 次
      replicatedJobs:
      - name: node
        template:
          metadata:
            labels:
              trainer.kubeflow.org/trainjob-ancestor-step: trainer
          spec:
            backoffLimit: 0             # 任何一个 Pod 失败，这个 Job 就失败
            template:
              spec:
                restartPolicy: Never
                tolerations:
                - key: nvidia.com/gpu
                  operator: Exists
                  effect: NoSchedule
                - key: node.kubernetes.io/unreachable
                  operator: Exists
                  effect: NoExecute
                  tolerationSeconds: 60
                containers:
                - name: node                  # 训练容器必须叫 node
                  image: pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime
                  volumeMounts:
                  - name: shm
                    mountPath: /dev/shm
                volumes:
                - name: shm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 64Gi
```

```yaml title="sft-2node-trainjob.yaml：同一个作业，用 TrainJob 写"
apiVersion: trainer.kubeflow.org/v1alpha1
kind: TrainJob
metadata:
  name: sft-2node
  namespace: team-a
spec:
  runtimeRef:
    name: torch-gpu                   # kind 默认是 ClusterTrainingRuntime
  activeDeadlineSeconds: 86400
  trainer:
    numNodes: 2
    command: ["torchrun", "/workspace/train.py"]
    resourcesPerNode:
      requests: {cpu: "32", memory: 256Gi}
      limits: {cpu: "32", memory: 256Gi, nvidia.com/gpu: 8}
```

**说明**：

- **第 1 节要自己写的几样，换成谁来管：**
  - headless Service：JobSet 默认打开 `network.enableDNSHostnames`，建一个和作业同名的 headless Service，并给每个 Pod 设好 `subdomain`。
  - `PET_*` 环境变量：Trainer 的 torch 插件注入。`PET_NNODES` 取 `numNodes`；`PET_NODE_RANK` 取 Job 的完成编号；`PET_MASTER_ADDR` 是 `sft-2node-node-0-0.sft-2node`，即第 0 个 Job 里编号 0 的 Pod；申请了 GPU 时 `PET_NPROC_PER_NODE` 是 `auto`，由 torchrun 按卡数定。
  - `/dev/shm`、容忍、`backoffLimit: 0`：写在 runtime 的 Job 模板里，引用 `torch-gpu` 的作业都带上。
- **`failurePolicy.maxRestarts` 是原生 Job 没有的。**第 1 节里 Job 失败后，要人从 checkpoint 重提；JobSet 在任一个 Job 失败时把整组 Job 删掉重建，训练脚本从最近的 checkpoint 接着跑。程序报错、被抢占、节点失联都算一次，加起来最多重来 2 次；抢占频繁的集群要把 `maxRestarts` 调大。
- **节点失联时，JobSet 也要等旧 Pod 清掉才重来。**JobSet 看的是 Job 的 `Failed` 条件，而它要等失联节点上的 Pod 消失才写（第 3 节）。所以仍要有人或节点修复程序先处理那台节点，整组才会重建。
- **容器名和标签是 torch 插件找训练容器的依据。**它找带 `trainer.kubeflow.org/trainjob-ancestor-step: trainer` 标签的那组副本里名叫 `node` 的容器，把 `PET_*` 注入进去，`TrainJob` 的 `command`、`resourcesPerNode` 也写到这个容器上。所以这里的容器名是 `node`，不是第 1 节的 `trainer`。

验证时从上往下看每一层：

```bash title="提交 TrainJob，逐层确认对象和注入的环境变量"
kubectl apply -f sft-2node-trainjob.yaml
kubectl -n team-a get trainjob sft-2node
kubectl -n team-a get jobset,service sft-2node
kubectl -n team-a get jobs,pods -l jobset.sigs.k8s.io/jobset-name=sft-2node -o wide
kubectl -n team-a exec sft-2node-node-0-1-q8w4n -c node -- printenv | grep ^PET_
kubectl -n team-a get trainjob sft-2node -o jsonpath='{.status.jobsStatus}'
```

**说明**：

- **第二条的 `STATE` 列是最近一条 condition。**跑完是 `Complete`，失败是 `Failed`。
- **第三、四条看下面几层有没有建出来。**JobSet 和 headless Service 都叫 `sft-2node`；JobSet 下面的 Job 叫 `sft-2node-node-0`，Pod 名形如 `sft-2node-node-0-0-<后缀>`、`sft-2node-node-0-1-<后缀>`。
- **第五条看注入的环境变量。**应该有 `PET_NNODES=2`、`PET_NODE_RANK=1`、`PET_MASTER_ADDR=sft-2node-node-0-0.sft-2node`。
- **最后一条是 `TrainJob` 汇总的各组副本状态。**`node` 一项里有 `active`、`ready`、`succeeded`、`failed` 几个数，不用逐个看 Pod。

出错时，多出来的是这几层对象自己的问题；Pod 建出来以后，排查和[第二章](#二排障的基本功信息在哪pod-停在哪一站)一样。

| 错误消息的样子 | 原因 | 查什么 |
|---|---|---|
| `no matches for kind "TrainJob" in version "trainer.kubeflow.org/v1alpha1"`<br/>`ensure CRDs are installed first` | kubectl 从 API server 的发现接口里找不到这种对象 | `kubectl api-resources | grep -i trainjob`；CRD 没装，或 `apiVersion` 写错了版本 |
| `admission webhook "…" denied the request: spec.runtimeRef: Invalid value: …`<br/>`clustertrainingruntimes.trainer.kubeflow.org "torch-gpu" not found: specified clusterTrainingRuntime must be created before the TrainJob is created` | Trainer 的 webhook 找不到引用的 runtime | `kubectl get clustertrainingruntimes`；名字写错，或 runtime 还没建 |

Table: 提交 TrainJob 时多出来的两类错误

提交成功、Pod 没出来时，`TrainJob` 下面有好几层对象，哪一层没出现，就看它上一层的 `status` 和事件：

| 层 | 由谁创建 | 这一层没出现时看什么 |
|---|---|---|
| `TrainJob` | 你 | kubectl 的报错（上表） |
| `Workload`（装了 Kueue 时） | Kueue 控制器 | `kubectl get workloads.kueue.x-k8s.io`；作业一直 suspended，多半是配额不够或队列不存在，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| `JobSet` | Trainer 控制器 | `TrainJob` 的 `status.conditions`；Trainer 控制器的日志 |
| `Job` | JobSet 控制器 | `JobSet` 的事件和 conditions |
| `Pod` | Job Controller | `Job` 的事件：`FailedCreate`（被配额、webhook 拒），或 `suspend: true`（在排队） |

Table: 一个 TrainJob 从上到下的对象，以及哪一层断了看哪里

**说明**：

- **上一层既没有事件也没有 condition 变化，多半是控制器没在跑。**看控制器 Pod 的状态和日志；控制器在跑但没反应，再看它的 ClusterRole 有没有创建下一层对象的权限，日志里会有 `forbidden`。
- **`ownerReferences` 可以反过来找上一层。**拿到一个 Pod 或 Job 后，`kubectl get <对象> -o jsonpath='{.metadata.ownerReferences}'` 就知道它是谁建的。

### 5. 小结

- 多机训练用 Indexed Job + headless Service：编号进 `PET_NODE_RANK`，编号 0 的 DNS 名进 `PET_MASTER_ADDR`。
- 训练作业要额外配的几样：`backoffLimit: 0`（任何一个 Pod 失败就整个重来），足够大的 `/dev/shm`，缩短节点失联的 `tolerationSeconds`。
- 节点掉线约 110 秒后 Pod 变成 `Terminating`，之后一直停着：先确认节点上的进程停了，再让控制面清理。
- 换成 `TrainJob`：headless Service、`PET_*`、`/dev/shm`、容忍和失败策略由平台写进 runtime 一次，每个作业十几行；JobSet 的 `failurePolicy.maxRestarts` 让整组自动重来，节点失联时要先清掉那台节点上的 Pod。出错时多看 `TrainJob`、`JobSet` 两层。

## 四、场景二：上线一个推理服务

### 1. 配置：Deployment、三种 probe 与 Service

再把一个 7B 模型用 vLLM 跑成在线服务，2 个副本、每副本 1 张卡。线上服务单独放在 `serving` 命名空间：

```yaml title="qwen-chat.yaml：vLLM 推理服务"
apiVersion: v1
kind: Namespace
metadata:
  name: serving
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: qwen-chat
  namespace: serving
spec:
  replicas: 2
  selector:
    matchLabels: {app: qwen-chat}
  strategy:
    rollingUpdate:
      maxSurge: 0              # 不多建副本：GPU 没有空余时，多建的那个会一直 Pending
      maxUnavailable: 1        # 先停一个旧的，再起一个新的
  template:
    metadata:
      labels: {app: qwen-chat}
    spec:
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
      containers:
      - name: vllm
        image: vllm/vllm-openai:v0.35.0      # 镜像的入口是 vllm serve
        args: ["Qwen/Qwen2.5-7B-Instruct", "--port", "8000"]
        ports:
        - containerPort: 8000
        resources:
          limits: {nvidia.com/gpu: 1, memory: 48Gi}
        startupProbe:          # 加载模型最多等 10 分钟
          httpGet: {path: /health, port: 8000}
          periodSeconds: 10
          failureThreshold: 60
        readinessProbe:        # 不通过就不接流量
          httpGet: {path: /health, port: 8000}
          periodSeconds: 5
        livenessProbe:         # 连续 3 次不通过就重启
          httpGet: {path: /health, port: 8000}
          periodSeconds: 10
          failureThreshold: 3
---
apiVersion: v1
kind: Service
metadata:
  name: qwen-chat
  namespace: serving
spec:
  selector: {app: qwen-chat}
  ports:
  - port: 80
    targetPort: 8000
```

**说明**：

- **startupProbe 给加载模型留时间。**它通过之前，liveness 和 readiness 都不跑。7B 模型从下载到加载进显存要几分钟；没有 startupProbe 时，liveness 在加载到一半就判定失败、重启容器，循环往复。`failureThreshold × periodSeconds` 要比最慢的一次加载长。
- **readiness 和 liveness 的后果不同。**readiness 不通过只是从 Service 的后端里摘掉，不重启；liveness 不通过会重启容器。推理服务短暂过载时 `/health` 变慢，只该影响 readiness，所以 liveness 的阈值要放宽。
- **`maxSurge: 0` 是 GPU 服务的常见写法。**默认的 `maxSurge: 25%` 会先多建一个新副本，等它 Ready 再删旧的；GPU 都在用时，这个新副本一直 Pending，滚动更新卡住。`maxSurge: 0` 先删一个旧的腾出卡，代价是更新期间少一个副本。

### 2. 验证

```bash title="确认滚动完成、两个副本都 Ready、Service 有后端"
kubectl apply -f qwen-chat.yaml
kubectl -n serving rollout status deploy/qwen-chat --timeout=15m
kubectl -n serving get endpointslices -l kubernetes.io/service-name=qwen-chat \
  -o jsonpath='{range .items[*].endpoints[*]}{.addresses[0]}{" ready="}{.conditions.ready}{"\n"}{end}'
kubectl -n serving port-forward svc/qwen-chat 8080:80 &
curl -s localhost:8080/v1/models
```

**说明**：

- **`rollout status` 等到所有副本 Ready 才返回。**超时说明有副本卡在某一站，按第二章的 `STATUS` 去查。
- **EndpointSlice 里应该有两个地址，且都是 `ready=true`。**这是 Service 真正会转发的后端列表。
- **最后两条从集群外走一遍 Service。**`/v1/models` 返回模型名，说明 Service → Pod → vLLM 这条路通了。

### 3. 出错时：CrashLoopBackOff，先看上一次怎么退出的

容器退出后，kubelet 按 `restartPolicy` 重启它；连续崩溃时，两次重启之间的等待时间从 10 秒开始翻倍，最长 5 分钟，等待期间 `STATUS` 显示 `CrashLoopBackOff`。容器正常跑满 10 分钟后，退避重新从 10 秒算起。`CrashLoopBackOff` 本身不是原因，原因在上一次退出的记录里：

```bash title="上一次的退出原因与日志"
kubectl -n serving get pod <qwen-chat 的 Pod 名> \
  -o jsonpath='{.status.containerStatuses[0].lastState.terminated}'
kubectl -n serving logs <qwen-chat 的 Pod 名> -c vllm --previous --tail=50
```

| `lastState.terminated` | 意思 | 下一步 |
|---|---|---|
| `reason: Error`，`exitCode: 1`（或其他小数字） | 程序自己报错退出 | 看日志末尾的报错 |
| `reason: OOMKilled`，`exitCode: 137` | 容器内存超过 `limits.memory`，被内核杀掉 | 调大 limit，或查内存增长；见下面的说明 |
| `reason: Error`，`exitCode: 137` | 被 SIGKILL 杀掉，但不是因为内存 | 看事件：liveness probe 失败后宽限期满、被驱逐，或有人删了它 |
| `exitCode: 143` | 收到 SIGTERM 后退出 | 正常的终止流程；看是谁发起的（liveness 失败、删除、驱逐） |
| `reason: StartError`，`exitCode: 128` | `command` 指向的程序找不到或没有执行权限，容器没启动起来 | 看 `lastState.terminated` 的 message；检查 `command` 和镜像 |
| `exitCode: 126` / `127` | 容器起来了，里面的 shell 执行命令时没有权限 / 找不到 | 检查启动脚本和镜像 |
| `reason: Completed`，`exitCode: 0` | 程序正常结束了 | Deployment 的 `restartPolicy` 只能是 `Always`，跑完的程序会被一直拉起；跑完就结束的任务应该用 Job |

Table: 容器上一次退出的记录怎么读

**说明**：

- **退出码大于 128，减去 128 就是信号编号。**137 = 128 + 9（SIGKILL），143 = 128 + 15（SIGTERM）。
- **`OOMKilled` 只说明主机内存（cgroup）超了，和显存无关。**显存不够时，CUDA 在进程里抛异常（PyTorch 报 `torch.OutOfMemoryError: CUDA out of memory`），进程以普通错误退出，退出码通常是 1，要看日志才知道。

### 4. 出错时：probe 失败

| 事件 | 失败的是 | 后果 |
|---|---|---|
| `Unhealthy`：`Startup probe failed: …` | startupProbe | 连续失败到 `failureThreshold` 次，容器被重启 |
| `Unhealthy`：`Liveness probe failed: …`<br/>接着 `Killing`：`Container vllm failed liveness probe, will be restarted` | livenessProbe | 容器被重启；`lastState` 里通常是 137 或 143 |
| `Unhealthy`：`Readiness probe failed: …` | readinessProbe | 不重启；`READY` 显示 `0/1`，Service 不再转发流量给它 |

Table: 三种 probe 失败时的事件与后果

**说明**：startupProbe 留的时间不够时，容器会在加载到一半时被重启，看起来像 `CrashLoopBackOff`，日志里却没有任何错误。事件里能看到 `Startup probe failed` 和 `Killing`，把 `failureThreshold × periodSeconds` 调到比加载时间长即可。

### 5. 出错时：Pod 正常，Service 访问不通

| 检查 | 命令 | 不对时的原因 |
|---|---|---|
| Service 有没有后端 | `kubectl -n serving get endpointslices -l kubernetes.io/service-name=qwen-chat` | `ENDPOINTS` 列为空：Service 的 `selector` 和 Pod 的标签对不上 |
| 后端是不是 ready | 第 2 节打印 `ready=` 的那条命令 | Pod 的 readinessProbe 没通过（第 4 节） |
| 端口对不对 | `kubectl -n serving get service qwen-chat -o yaml` 的 `targetPort` | `targetPort` 不是容器实际监听的端口 |
| 名字能不能解析 | 在另一个 Pod 里 `nslookup qwen-chat.serving.svc.cluster.local` | DNS（CoreDNS）有问题；或者名字写错了命名空间 |

Table: Service 访问不通时按顺序检查的四项

### 6. 出错时：滚动更新卡住

![没有空余 GPU 时两种滚动更新配置：默认配置卡在 Pending，maxSurge 为 0 时逐个替换](/img/in-post/kubernetes-in-practice-five-scenarios-native-to-extensions-rolling-update.svg)

改了镜像版本，`rollout status` 一直不返回。`kubectl get pods` 里有一个新副本 `Pending`，事件是 `Insufficient nvidia.com/gpu`：这就是 `maxSurge` 不为 0、又没有空余 GPU 的情况，改成第 1 节的写法即可。新副本 `Running` 但一直 `0/1`，则是新版本的 readiness 不通过，旧副本不会被删，服务不受影响；`kubectl -n serving rollout undo deploy/qwen-chat` 回到上一个版本。

### 7. 换成 KServe：一个 InferenceService

`qwen-chat.yaml` 里的 Deployment 和 Service，KServe 在 Standard 模式下会替你生成。装上 KServe v0.21.0 后，团队只写一个 `InferenceService`，镜像、启动参数、probe 和 `/dev/shm` 由平台装好的 runtime `kserve-vllmserver` 给出：

```yaml title="qwen-chat-isvc.yaml：同一个服务，用 InferenceService 写"
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: qwen-chat
  namespace: serving
  annotations:
    serving.kserve.io/deploymentMode: Standard    # 生成 Deployment + Service，不用 Knative
    serving.kserve.io/autoscalerClass: none       # 不建 HPA，副本数固定为 minReplicas
spec:
  predictor:
    minReplicas: 2
    deploymentStrategy:                           # 不写时是 maxSurge 25%，GPU 不够时会卡住
      type: RollingUpdate
      rollingUpdate: {maxSurge: 0, maxUnavailable: 1}
    tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
    model:
      modelFormat:
        name: vLLM                                # 按格式选中 kserve-vllmserver
      storageUri: hf://Qwen/Qwen2.5-7B-Instruct
      resources:
        requests: {cpu: "4", memory: 48Gi}
        limits: {cpu: "4", memory: 48Gi, nvidia.com/gpu: 1}
```

**说明**：

- **第 1 节要自己写的几样，换成谁来管：**
  - 镜像和启动参数：runtime 里写好了 `vllm.entrypoints.openai.api_server --port=8080 --model=/mnt/models`，`--served-model-name` 取 `InferenceService` 的名字。
  - 下载模型：KServe 在 Pod 里加一个 init 容器 `storage-initializer`，按 `storageUri` 把权重下载到 `/mnt/models`，vLLM 启动时就不用再联网拉。
  - probe：runtime 带了 startupProbe（`/v1/models`，最多等 30 分钟）和 readinessProbe（`/v1/models`），没有 livenessProbe；需要时写在 `model` 下面。
  - `/dev/shm`：runtime 挂了一个 `medium: Memory` 的 `emptyDir`。
  - Service：名字是 `qwen-chat-predictor`，80 端口转到容器的 8080。
- **`resources` 要把 CPU 和内存写全。**`model` 下的字段会合并进 runtime 的容器定义，runtime 默认只给 1 核 CPU、2 GiB 内存；只写 GPU 的话，vLLM 只有 1 核可用。
- **`deploymentStrategy` 不写，回到第 6 节的坑。**KServe 生成 Deployment 时默认 `maxSurge: 25%`、`maxUnavailable: 25%`，没有空余 GPU 时滚动更新照样卡住。

```bash title="确认 InferenceService 就绪、生成的对象和模型下载"
kubectl apply -f qwen-chat-isvc.yaml
kubectl -n serving get isvc qwen-chat
kubectl -n serving get deploy,svc -l serving.kserve.io/inferenceservice=qwen-chat
kubectl -n serving logs deploy/qwen-chat-predictor -c storage-initializer
kubectl -n serving port-forward svc/qwen-chat-predictor 8080:80 &
curl -s localhost:8080/v1/models
```

**说明**：

- **第二条的 `READY` 应该是 `True`。**这一列取自 `InferenceService` 的 `Ready` 条件，它汇总了 `PredictorReady` 等几个条件；生成的 Deployment 还没有可用副本时是 `False`。
- **第三条看 KServe 生成的对象。**应该有 Deployment 和 Service 各一个，都叫 `qwen-chat-predictor`。
- **第四条看模型下载。**几十 GB 的权重要下载几分钟，这期间 Pod 的 `STATUS` 是 `Init:0/1`。
- **最后两条和第 2 节一样走一遍 Service。**返回的模型名是 `qwen-chat`，即 `--served-model-name`。

| 现象 | 原因 | 查什么 |
|---|---|---|
| `READY` 为 `False`，没有生成 Deployment；`status.modelStatus.lastFailureInfo.reason` 是 `NoSupportingRuntime` | 没有 runtime 支持 `modelFormat: vLLM` | `kubectl get clusterservingruntimes`；`kserve-vllmserver` 没装或被禁用 |
| Pod 停在 `Init:0/1` 很久，或 `Init:CrashLoopBackOff` | `storage-initializer` 下载慢或失败 | `kubectl logs <Pod 名> -c storage-initializer`；仓库名、网络、需要凭据的模型有没有配 token |
| `READY` 为 `False`，Deployment 已生成 | Pod 没起来，和第 3～6 节一样查 | `kubectl -n serving get pods -l serving.kserve.io/inferenceservice=qwen-chat`，再按 `STATUS` 查 |

Table: 用 InferenceService 时多出来的几类问题

### 8. 小结

- 推理服务 = Deployment + 三种 probe + Service；startupProbe 给加载模型留时间，readiness 决定接不接流量，liveness 决定要不要重启。
- GPU 服务的滚动更新用 `maxSurge: 0`，否则没有空余 GPU 时会卡住。
- `CrashLoopBackOff` 看 `lastState.terminated` 和 `logs --previous`；`OOMKilled` 是主机内存，不是显存；Service 不通按后端、ready、端口、DNS 的顺序查。
- 换成 KServe 的 `InferenceService`：镜像、下载模型、probe、`/dev/shm` 由 runtime 给出；`resources` 要写全 CPU 和内存，`deploymentStrategy` 仍要改成 `maxSurge: 0`。

## 五、场景三：把 GPU 节点隔出来

### 1. 配置：标签、污点与容忍

GPU 节点贵，不能让普通的 Web 服务、数据处理脚本占上去。新的 GPU 节点 `gpu-5` 加入集群后，平台要做两件事：

```bash title="给新 GPU 节点打污点，并确认标签"
kubectl taint nodes gpu-5 nvidia.com/gpu=present:NoSchedule
kubectl get node gpu-5 -L nvidia.com/gpu.product,nvidia.com/gpu.count
```

**说明**：

- **污点挡住没有容忍的 Pod。**`NoSchedule` 只影响以后的调度，已经在上面的 Pod 不受影响；要连已有的一起赶走用 `NoExecute`。第三、四章的作业和服务都带了 `key: nvidia.com/gpu, operator: Exists` 的容忍，所以能上来。
- **型号标签由 GFD 打。**GFD（GPU Feature Discovery）是和 device plugin 一起部署的 DaemonSet，会给节点打上 `nvidia.com/gpu.product`、`nvidia.com/gpu.count`、`nvidia.com/gpu.memory` 等标签。作业要指定型号时，在 Pod 上写 `nodeSelector: {nvidia.com/gpu.product: <型号>}`。
- **容忍可以自动加。**API server 启用了 `ExtendedResourceToleration` 准入插件时，申请 `nvidia.com/gpu` 的 Pod 会被自动加上 key 为 `nvidia.com/gpu` 的容忍，用户不用手写；没启用时就要像第三章那样写在模板里。

### 2. 验证

```bash title="普通 Pod 上不去，GPU 作业能上去，节点代理都在"
kubectl -n team-a run probe-cpu --image=busybox:1.37.0 \
  --overrides='{"spec":{"nodeSelector":{"kubernetes.io/hostname":"gpu-5"}}}' -- sleep 60
kubectl -n team-a events --for pod/probe-cpu
kubectl get node gpu-5 -o jsonpath='{.spec.taints}{"\n"}{.status.allocatable}{"\n"}'
kubectl get ds -A -o wide
```

**说明**：

- **前两条用一个不带容忍的 Pod 试一下。**它指定要去 `gpu-5`，应该一直 Pending，事件里是 `node(s) had untolerated taint(s)`。验证完 `kubectl -n team-a delete pod probe-cpu`。
- **第三条看污点和可分配的卡数。**`status.allocatable` 里应该有 `"nvidia.com/gpu":"8"`。
- **最后一条看节点代理有没有落到新节点上。**device plugin、GFD、DCGM exporter 等 DaemonSet 的 `DESIRED` 应该比加节点之前多 1。

### 3. 出错时：新节点上没有 GPU

device plugin、CSI 节点插件、CNI 插件、监控 exporter 都以 DaemonSet 的形式部署（[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)的节点代理一章）。新节点上缺了哪一个，那台节点的卡、卷或网络就用不了：

```bash title="看 DaemonSet 应该在几台节点上、实际在几台上"
kubectl get ds -A -o wide            # DESIRED / CURRENT / READY，以及 NODE SELECTOR
kubectl get nodes --show-labels      # 新节点有没有 nodeSelector 要的标签
kubectl describe node gpu-5          # Taints 一行：有没有 DaemonSet 不容忍的污点
```

**说明**：

- **`DESIRED` 没变：新节点没被选中。**DaemonSet 的 `nodeSelector` 要的标签新节点没有，或节点上有它不容忍的污点。平台自己加了新污点时，最容易忘记给节点代理也加上容忍。
- **`DESIRED` 对、`READY` 少：Pod 建出来了但没跑好。**按第二章查这个 Pod。

调度器只认节点 `status.allocatable` 里写的数。`kubectl describe node` 里 `nvidia.com/gpu` 这一项：

| 看到的 | 原因 | 查什么 |
|---|---|---|
| 没有这一项 | device plugin 没在这台节点上跑，或者没注册成功 | 上面的命令；device plugin 的 Pod 日志 |
| `Capacity` 比 `Allocatable` 大，或比物理卡数少 | 有卡被 device plugin 的健康检查标成 Unhealthy | device plugin 的日志；节点内核日志里的 Xid，见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 数对，但 Pod 里看不到卡 | 分配成功、注入失败 | 第二章第 6 节的 `CreateContainerError`；容器里的设备注入见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |

Table: 节点上 GPU 数不对的三种情况

**说明**：`Insufficient nvidia.com/gpu` 有两种情况要分开：`Allocatable` 里根本没有这一项或数字偏小，是节点没上报，按上表查；`Allocatable` 够、但 `Allocated resources` 已经占满，是卡确实被别人用了。

### 4. 换成 GPU Operator：新节点上的组件自动装齐

只用 DaemonSet 时，新 GPU 节点要先在系统镜像里装好驱动和 NVIDIA Container Toolkit；device plugin、GFD、DCGM exporter 各是一个要自己维护的 DaemonSet，平台每加一个污点，都要逐个补容忍。装上 GPU Operator v26.7.3 后，这些组件都由一个 `ClusterPolicy` 描述，Operator 按它在每台 GPU 节点上部署：

```yaml title="ClusterPolicy 里与新节点有关的字段（节选）"
apiVersion: nvidia.com/v1
kind: ClusterPolicy
metadata:
  name: cluster-policy
spec:
  daemonsets:
    tolerations:                # 所有组件共用的容忍，加新污点只改这里
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
  driver:
    enabled: true               # 驱动以容器方式装到节点上；节点自带驱动时设为 false
  toolkit:
    enabled: true
  devicePlugin:
    enabled: true
  gfd:
    enabled: true
  dcgmExporter:
    enabled: true
```

`gpu-5` 加入集群后，不用对它做任何操作：

1. NFD（Node Feature Discovery，Operator 一起装的）在每台节点上读 PCI 设备，给有 NVIDIA 卡的节点打上 `feature.node.kubernetes.io/pci-10de.present=true`；
2. Operator 看到这个标签，给节点打上 `nvidia.com/gpu.present=true` 和一组 `nvidia.com/gpu.deploy.<组件>=true`；
3. 每个组件的 DaemonSet 用对应的标签做 `nodeSelector`，例如 device plugin 是 `nvidia.com/gpu.deploy.device-plugin: "true"`，于是各在 `gpu-5` 上起一个 Pod；
4. 组件按驱动、toolkit、device plugin 的顺序就绪，后面的组件用 init 容器等前面的完成；device plugin 起来后，节点的 `Allocatable` 里出现 `nvidia.com/gpu: 8`。

污点仍要平台自己打（第 1 节），Operator 不管调度上的隔离。

```bash title="确认 Operator 认出了新节点、组件都在上面跑"
kubectl get clusterpolicy cluster-policy -o jsonpath='{.status.state}'
kubectl get node gpu-5 --show-labels | tr ',' '\n' | grep -E 'pci-10de|nvidia.com/gpu.deploy'
kubectl -n gpu-operator get pods -o wide --field-selector spec.nodeName=gpu-5
```

**说明**：

- **第一条应该是 `ready`。**有组件在某台节点上没就绪时是 `notReady`。
- **第二条看两层标签。**有 `pci-10de.present` 说明 NFD 认出了卡；有 `gpu.deploy.*` 说明 Operator 接手了这台节点。
- **第三条列出 `gpu-5` 上的组件。**driver、container-toolkit、device-plugin、gpu-feature-discovery、dcgm-exporter、operator-validator 都应该是 `Running` 或 `Completed`。

| 现象 | 原因 | 查什么 |
|---|---|---|
| `gpu-5` 上没有任何 `gpu-operator` 的 Pod | 节点没有 `gpu.deploy.*` 标签：NFD 没在这台节点上跑或没认出卡；或节点被打了 `nvidia.com/gpu.deploy.operands=false`，Operator 跳过它 | 上面第二条；NFD worker 在这台节点上的 Pod |
| driver 的 Pod `CrashLoopBackOff` | 节点内核没有对应的驱动容器镜像；或节点上已经装了驱动 | driver Pod 的日志；节点自带驱动时把 `driver.enabled` 设为 `false`，见[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| device plugin 停在 `Init:0/1` | init 容器 `toolkit-validation` 在等驱动和 toolkit，日志是 `waiting for nvidia container stack to be setup` | 先查 driver 和 container-toolkit 的 Pod |

Table: 用 GPU Operator 时新节点上没有 GPU 的三种情况

### 5. 小结

- GPU 节点打 `NoSchedule` 污点，GPU 作业和节点代理带容忍；型号用 GFD 的标签选。
- 新节点用不了 GPU，先看 DaemonSet 的 `DESIRED` 有没有算上它，再看 `Allocatable` 里的卡数。
- 换成 GPU Operator：驱动、toolkit、device plugin、GFD、DCGM exporter 由一个 `ClusterPolicy` 描述，新节点靠 NFD 和 Operator 打的标签自动装齐；容忍只在 `daemonsets.tolerations` 写一处。污点仍由平台打。

## 六、场景四：接上共享存储，写 checkpoint

### 1. 配置：静态 PV 与 PVC

`sft-2node` 的两个 rank 要把 checkpoint 写到同一个目录，换节点重启后还能读回来。这需要一个多节点可同时读写（`ReadWriteMany`）的卷。不装任何存储组件时，Kubernetes 自带 NFS 卷：管理员在 NFS 服务器上建好目录，再建一个指向它的 PV，团队的 PVC 绑到这个 PV 上：

```yaml title="ckpt.yaml：team-a 的共享 checkpoint 卷（管理员建 PV，团队建 PVC）"
apiVersion: v1
kind: PersistentVolume
metadata:
  name: team-a-ckpt
spec:
  capacity:
    storage: 10Ti
  accessModes: [ReadWriteMany]
  persistentVolumeReclaimPolicy: Retain   # PVC 删了，NFS 上的数据保留
  storageClassName: ""
  claimRef:                               # 只给 team-a 的这个 PVC 用
    namespace: team-a
    name: team-a-ckpt
  nfs:
    server: 10.0.0.20
    path: /export/ckpt/team-a
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: team-a-ckpt
  namespace: team-a
spec:
  accessModes: [ReadWriteMany]
  storageClassName: ""                    # 空字符串：不动态建卷，只绑现成的 PV
  volumeName: team-a-ckpt
  resources:
    requests:
      storage: 10Ti
```

在第三章的 Job 模板里加上挂载，并给容器的本地盘用量设上限：

```yaml title="sft-2node 的 Pod 模板里新增的部分"
      containers:
      - name: trainer
        resources:
          requests: {ephemeral-storage: 50Gi}
          limits: {ephemeral-storage: 100Gi}
        volumeMounts:
        - name: ckpt
          mountPath: /ckpt
      volumes:
      - name: ckpt
        persistentVolumeClaim:
          claimName: team-a-ckpt
```

**说明**：

- **PV 是管理员手建的。**一个团队、一个目录就要建一个 PV，NFS 上的目录也要先建好；PV 的 `claimRef` 和 PVC 的 `volumeName` 把两者一对一绑死，别的 PVC 抢不走。
- **NFS 卷由 kubelet 自己挂。**它在节点上执行 `mount -t nfs`，所以每台节点都要装 NFS 客户端（`nfs-common` 或 `nfs-utils`），没装时挂卷失败。
- **`ReadWriteMany` 由后端决定能不能给。**PVC 只是申请；NFS 支持多节点同时挂载。块存储（云盘）一般只有 `ReadWriteOnce`，同一时间只能挂到一台节点上，两个 rank 在不同节点上时，后一个挂不上。
- **`ephemeral-storage` 管的是节点本地盘。**容器的可写层、`emptyDir`（不含 `medium: Memory` 的）、容器日志都算在里面。写了 requests，调度器才会把它算进节点的剩余量；写了 limits，超出时 kubelet 只驱逐这一个 Pod，而不是等整个节点磁盘告急。

### 2. 验证

```bash title="PVC 已绑定，两个 rank 看到的是同一个目录"
kubectl apply -f ckpt.yaml
kubectl -n team-a get pvc team-a-ckpt
kubectl -n team-a delete job sft-2node      # Job 的 Pod 模板建好后不能改，删了重提
kubectl apply -f sft-2node.yaml             # 已加上 /ckpt 挂载
kubectl -n team-a exec sft-2node-0-x2v9q -c trainer -- sh -c 'date > /ckpt/hello'
kubectl -n team-a exec sft-2node-1-k7m2p -c trainer -- cat /ckpt/hello
```

**说明**：

- **`STATUS` 应该是 `Bound`，`VOLUME` 是 `team-a-ckpt`。**`Pending` 时对照 PV 和 PVC：容量、`accessModes`、`storageClassName` 有一样对不上，就绑不上。
- **后两条在 rank 0 写、在 rank 1 读。**等两个新 Pod 都 `Running` 再执行，Pod 名换成新的。读出同一行时间，说明两台节点挂的是同一个文件系统。

### 3. 出错时：Evicted，checkpoint 写满了本地盘

没挂 PVC、把 checkpoint 写进容器自己的目录时，几次保存之后本地盘用量就会超限，kubelet 驱逐 Pod。被驱逐的 Pod 的 phase 是 Failed，`STATUS` 显示 `Evicted`，`status.message` 写明了是哪一种：

| 触发 | `status.message` | 带 `DisruptionTarget` 条件吗 |
|---|---|---|
| 容器超过自己的 `ephemeral-storage` limit（第 1 节的 100Gi） | `Container trainer exceeded its local ephemeral storage limit "100Gi".` | 不带：是这个 Pod 自己超用 |
| 整台节点的磁盘告急（没写 limit 时常见） | `The node was low on resource: ephemeral-storage. Threshold quantity: …, available: …. Container trainer was using …, request is …, …` | 带：Pod 可能是被别人连累的 |

Table: 本地盘引起的两种驱逐

**说明**：

- **checkpoint 跟着 Pod 一起丢了。**写在容器可写层或 `emptyDir` 里的数据随 Pod 删除；要长期保留的数据写到 PVC（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)）。
- **驱逐不是 OOMKilled。**OOMKilled 是一个容器超过自己的内存 limit，被内核杀掉后按 `restartPolicy` 在原地重启；驱逐是 kubelet 把整个 Pod 赶走，原因是节点的内存、磁盘或 PID 可用量低于阈值，或 Pod 用的本地盘超过 limit。Pod 不会在原地重启，要靠控制器处理：第三章的 `sft-2node` 因此判失败，要重提；用 `TrainJob` 时由 JobSet 整组重建。

### 4. 换成 CSI 驱动：提交 PVC 就建好卷

静态 PV 每个团队、每个目录都要管理员动手一次。装上一个文件系统的 CSI 驱动后，管理员只建一个 StorageClass；团队提交 PVC 时，驱动当场在后端建卷、建 PV 并绑上。两种做法的对象是这样互相指的：

![静态 PV 与动态建卷：PVC、PV、StorageClass 的字段怎样互相指](/img/in-post/kubernetes-in-practice-five-scenarios-native-to-extensions-pv-binding.svg)

下面用[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)里的 JuiceFS CSI 驱动：

```yaml title="shared-fs：平台建一次的 StorageClass"
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata:
  name: shared-fs
provisioner: csi.juicefs.com            # 由哪个 CSI 驱动建卷
reclaimPolicy: Retain                   # PVC 删了，卷和里面的 checkpoint 保留
parameters:                             # 连元数据引擎和对象存储的凭据
  csi.storage.k8s.io/provisioner-secret-name: juicefs-secret
  csi.storage.k8s.io/provisioner-secret-namespace: kube-system
  csi.storage.k8s.io/node-publish-secret-name: juicefs-secret
  csi.storage.k8s.io/node-publish-secret-namespace: kube-system
```

```yaml title="team-a-ckpt-pvc.yaml：团队只写 StorageClass 和容量"
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: team-a-ckpt
  namespace: team-a
spec:
  accessModes: [ReadWriteMany]
  storageClassName: shared-fs
  resources:
    requests:
      storage: 10Ti
```

**说明**：

- **CSI 驱动分两部分。**控制器部分是一组常驻副本，带 external-provisioner 边车，watch PVC，看到 `storageClassName` 指向自己的就去后端建卷、再建 PV；节点部分是 DaemonSet，kubelet 挂卷时调用它，把卷挂进 Pod。两部分分别对应[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)里控制器和节点接口两处扩展点。
- **建卷的时机看 `volumeBindingMode`。**默认 `Immediate`，PVC 一提交就建；`WaitForFirstConsumer` 要等第一个用它的 Pod 被调度后才建，这之前 PVC `Pending` 是正常的。
- **Pod 模板不用改。**第 1 节的挂载写法不变，Pod 只认 PVC 的名字，不关心卷是谁建的。

```bash title="确认驱动已注册、PVC 绑上了驱动建的 PV"
kubectl get csidrivers
kubectl apply -f team-a-ckpt-pvc.yaml
kubectl -n team-a get pvc team-a-ckpt
pv=$(kubectl -n team-a get pvc team-a-ckpt -o jsonpath='{.spec.volumeName}')
kubectl get pv $pv -o jsonpath='{.spec.storageClassName} {.spec.csi.driver}'
```

**说明**：

- **第一条的列表里要有 `csi.juicefs.com`。**这是驱动装好后注册的 `CSIDriver` 对象。
- **第三条的 `STATUS` 应该是 `Bound`。**`VOLUME` 列是驱动建的 PV，名字形如 `pvc-<UID>`。
- **最后两条确认这个 PV 是驱动建的。**先取 PVC 绑上的 PV 名，再看它的 StorageClass 和驱动，应该输出 `shared-fs csi.juicefs.com`。

| 现象 | 原因 | 查什么 |
|---|---|---|
| PVC `Pending`，事件 `ExternalProvisioning`：`Waiting for a volume to be created either by the external provisioner 'csi.juicefs.com' or manually by the system administrator. …` | 驱动的控制器部分没在跑，或没处理这个 PVC | 驱动控制器的 Pod 和它的 csi-provisioner 容器日志 |
| PVC `Pending`，事件 `ProvisioningFailed` | 驱动建卷失败 | 事件的 message 是驱动返回的原因：凭据不对、后端连不上 |
| PVC 已 `Bound`，Pod 停在 `ContainerCreating`，事件 `FailedMount` | 驱动的节点部分没在这台节点上跑，或挂载失败 | 第二章第 6 节；`kubectl get pods -A -o wide --field-selector spec.nodeName=<节点名>` 里找驱动的 Pod |

Table: 用 CSI 驱动时 PVC 和挂卷的几类问题

### 5. 小结

- 多个 rank 共享的 checkpoint 用 `ReadWriteMany` 的 PVC。只用自带的能力时，管理员按团队手建 NFS 的 PV，节点上要装 NFS 客户端。
- 给容器写 `ephemeral-storage` 的 requests 和 limits，本地盘不够时只赶走超用的那个 Pod。
- 卷挂不上时 Pod 停在 `ContainerCreating`，看 `FailedMount` 和 `FailedAttachVolume` 事件；写进容器自己目录的 checkpoint 会把本地盘写满，Pod 被驱逐，数据一起丢。
- 换成 CSI 驱动：管理员只建一个 StorageClass，团队提交 PVC 时驱动当场建卷；PVC `Pending` 看 `ExternalProvisioning` 和 `ProvisioningFailed` 事件。

## 七、场景五：多团队共用一批 GPU

### 1. 配置：配额、优先级与最小权限

`team-a`、`team-b` 共用 4 台 32 张卡。平台要保证三件事：每个团队用的卡有上限；线上推理服务的优先级高于训练；团队的提交脚本只能在自己的命名空间里建作业。

```yaml title="team-a 的配额、平台的两个优先级、提交脚本的身份"
apiVersion: v1
kind: ResourceQuota
metadata:
  name: gpu
  namespace: team-a
spec:
  hard:
    requests.nvidia.com/gpu: "16"
---
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata:
  name: serving
value: 100000
description: 线上推理服务
---
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata:
  name: training
value: 1000
preemptionPolicy: Never          # 训练作业放不下时只排队，不去抢别人
description: 训练作业
---
apiVersion: v1
kind: ServiceAccount
metadata:
  name: submitter
  namespace: team-a
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: submit-jobs
  namespace: team-a
rules:
- apiGroups: ["batch"]
  resources: ["jobs"]
  verbs: ["create", "get", "list", "watch", "delete"]
- apiGroups: [""]
  resources: ["pods", "pods/log", "events"]
  verbs: ["get", "list", "watch"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: submitter-submit-jobs
  namespace: team-a
subjects:
- kind: ServiceAccount
  name: submitter
  namespace: team-a
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: submit-jobs
```

第三章的 Job 模板加上 `priorityClassName: training`（Job 要删了重提），第四章的 Deployment 加上 `priorityClassName: serving`。`team-b` 照写一份同样的配额。`serving` 命名空间由平台管，不设 GPU 配额。

**说明**：

- **配额在创建时检查，不预留节点。**`team-a` 已经有 Pod 请求了 16 张卡时，再建一个请求 GPU 的 Pod 会被 API server 拒绝；但配额没用满不代表节点上一定有空卡：两个团队各 16 张，加起来正好是全部 32 张，`qwen-chat` 又占了 2 张，两个团队都想用满时，总有训练 Pod 要 `Pending`。配额只限 `requests`，所以扩展资源要写成 `requests.nvidia.com/gpu`（扩展资源的 requests 和 limits 相等，写在 limits 里也会被算进 requests）。
- **优先级决定放不下时谁让路。**推理服务的 Pod 放不下时，调度器会在某台节点上找出一批 `training` 的 Pod 驱逐掉；训练作业的 `preemptionPolicy: Never` 让它只排队、不抢别人，但它自己仍然可能被抢。
- **Role 只给需要的动作。**提交脚本能建、删 Job，能读 Pod、日志和事件，不能建裸 Pod、不能读 Secret；它的权限只在 `team-a` 里有效。

### 2. 验证

```bash title="配额用量、优先级生效、提交脚本的权限"
kubectl -n team-a describe quota gpu
kubectl get pods -A -o custom-columns=NS:.metadata.namespace,NAME:.metadata.name,PRIO:.spec.priority
kubectl auth can-i create jobs -n team-a --as=system:serviceaccount:team-a:submitter
kubectl auth can-i create jobs -n team-b --as=system:serviceaccount:team-a:submitter
kubectl auth can-i get secrets -n team-a --as=system:serviceaccount:team-a:submitter
```

**说明**：

- **`describe quota` 列出 `Used` 和 `Hard`。**`sft-2node` 跑起来后，`requests.nvidia.com/gpu` 的 `Used` 应该是 16。
- **`.spec.priority` 是数值。**PriorityClass 的名字在准入时被翻成这个数值写进 Pod；改 PriorityClass 不会影响已经存在的 Pod。
- **后三条用 `--as` 冒充提交脚本的身份。**应该依次是 `yes`、`no`、`no`。

### 3. 出错时：exceeded quota、Preempted 与 forbidden

| 现象 | 在哪看到 | 原因 | 处理 |
|---|---|---|---|
| `kubectl get pods` 看不到 Pod，Job 上有 `FailedCreate`：`… is forbidden: exceeded quota: gpu, requested: requests.nvidia.com/gpu=8, used: requests.nvidia.com/gpu=16, limited: requests.nvidia.com/gpu=16` | `kubectl describe job` | 配额用满，Job Controller 建 Pod 的请求被拒（第二章第 4 节的时序） | 等别的作业结束，或调配额；Job 本身不占配额，所以 `kubectl apply` 不报错 |
| 训练 Pod 突然被删，事件里有 `Preempted` | `kubectl events --for pod/<名>` | 高优先级的推理 Pod 放不下，调度器把它选为牺牲者 | 预期行为；`sft-2node` 随之判失败，要从 checkpoint 重提；用 `TrainJob` 时 JobSet 整组重建，计一次 `maxRestarts` |
| `Error from server (Forbidden): … cannot create resource "pods" …` | 提交脚本的输出 | Role 里没有这个动作或资源 | `kubectl auth can-i` 逐项核对；只补需要的那一条 |
| 控制器日志里有 `forbidden` | 控制器 Pod 的日志 | 控制器的 ClusterRole 缺权限，下一层对象建不出来 | 看日志里缺的是哪个资源的哪个动作 |

Table: 多团队共用时最常见的三类报错

**说明**：原生的 ResourceQuota 只会拒绝，不会排队：配额满了，`FailedCreate` 之后 Job Controller 会退避重试，但谁先拿到配额全看时机，也没有团队之间借用空闲配额的办法。这正是 Kueue 要解决的问题（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）。

### 4. 换成 Kueue：配额满了排队，空闲的可以借

第 3 节最后说的两个缺口：ResourceQuota 只拒绝、不排队；`team-b` 的卡闲着，`team-a` 也借不过来。装上 Kueue v0.21.2 后，GPU 配额改由 Kueue 的队列管：

```yaml title="kueue-team-a.yaml：team-a 的队列（team-b 照写一份）"
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata:
  name: gpu-default
spec:
  nodeLabels:
    nvidia.com/gpu.present: "true"
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: team-a
spec:
  cohortName: gpu-pool                  # 同一个 cohort 里的队列互相借空闲配额
  namespaceSelector:
    matchLabels:
      kubernetes.io/metadata.name: team-a
  preemption:
    reclaimWithinCohort: Any            # 自己的配额被借走时，可以抢回来
  resourceGroups:
  - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
    flavors:
    - name: gpu-default
      resources:
      - name: cpu
        nominalQuota: 128
      - name: memory
        nominalQuota: 1Ti
      - name: nvidia.com/gpu
        nominalQuota: 16                # 自己的 16 张
        borrowingLimit: 16              # 最多再借 16 张
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata:
  name: gpu
  namespace: team-a
spec:
  clusterQueue: team-a
```

作业只多一个标签，指向命名空间里的 LocalQueue：

```yaml title="sft-2node 的 Job 上加的标签"
metadata:
  name: sft-2node
  namespace: team-a
  labels:
    kueue.x-k8s.io/queue-name: gpu
```

**说明**：

- **配额不够时，Job 停着排队，不建 Pod。**Kueue 的 webhook 在提交时把 Job 的 `suspend` 设为 `true`，Kueue 的控制器再为它建一个 `Workload` 对象；配额够了，Kueue 再把 `suspend` 改回 `false`，Job Controller 这才建 Pod。所以不会出现第 3 节那种 `FailedCreate`，排队的顺序也是确定的。
- **借用与收回。**`team-b` 空闲时，`team-a` 最多可以用到 32 张；`team-b` 提交作业时，`reclaimWithinCohort: Any` 让它把借出去的卡抢回来，`team-a` 被抢的作业重新挂起、回到队列里。两边的账怎样变，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html#4-抢占策略)。
- **`coveredResources` 要包括作业申请的所有资源。**Pod 还申请了 CPU 和内存，ClusterQueue 里没有这两项时，Workload 会因 `resource cpu unavailable in ClusterQueue` 一直进不了队。
- **ResourceQuota 可以留作兜底，但上限要放宽。**Kueue 不读 ResourceQuota；两者都留时，ResourceQuota 的 `requests.nvidia.com/gpu` 要不小于 `nominalQuota + borrowingLimit`（这里是 32），否则 Kueue 放行了，建 Pod 时又被 ResourceQuota 拒绝。
- **`nominalQuota` 要把不归 Kueue 管的用量减掉。**Kueue 只按自己的账放行，不知道 `serving` 里的 `qwen-chat` 占了 2 张；两个队列合计 32 张时，放行的作业仍可能 `Pending`。不想这样，就把合计配额降到实际能给训练用的卡数。
- **PriorityClass 和 RBAC 照旧。**提交脚本要看排队状态时，Role 里再加 `kueue.x-k8s.io` 组 `workloads` 的 `get`、`list`。

```bash title="看作业在不在队列里、队列用了多少"
kubectl -n team-a get job sft-2node -o jsonpath='{.spec.suspend}'
kubectl -n team-a get workloads.kueue.x-k8s.io
kubectl get clusterqueue team-a
kubectl get clusterqueue team-a -o jsonpath='{.status.flavorsUsage}'
```

**说明**：

- **第一条是 `false` 说明已经放行；`true` 说明还在排队。**
- **第二条要写全名。**Kubernetes v1.38 自己也有一种叫 `workloads` 的对象（`scheduling.k8s.io`），只写 `kubectl get workloads` 查到的可能是它，显示 `No resources found`。`ADMITTED` 列是 `True` 说明拿到了配额，`RESERVED IN` 是它占的 ClusterQueue。
- **第三条看队列里排队和已放行的作业数**（`PENDING WORKLOADS`、`ADMITTED WORKLOADS`）。
- **最后一条看用量。**`nvidia.com/gpu` 一项的 `total` 是已经用掉的卡数，`borrowed` 大于 0 说明在借 `team-b` 的。

| Workload 上看到的 | 原因 | 处理 |
|---|---|---|
| `QuotaReserved` 为 False，reason `WaitingForQuota`，message 形如 `couldn't assign flavors to pod set main: insufficient unused quota for nvidia.com/gpu in flavor gpu-default, 8 more needed` | 自己的配额加上能借到的都不够 | 预期行为，在排队；看 `flavorsUsage` 是谁占着 |
| reason `Misconfigured`，message `LocalQueue gpu doesn't exist` | 标签里的 LocalQueue 名写错，或这个命名空间没建 LocalQueue | `kubectl -n team-a get localqueues` |
| 根本没有 Workload，Job 直接跑起来了 | Job 没带 `kueue.x-k8s.io/queue-name` 标签；Kueue 默认不管没有标签的作业（`manageJobsWithoutQueueName: false`） | 补标签；要强制所有作业排队，开这个选项，或用准入策略要求带标签（[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)的[「准入」](/kubernetes-extension-points-panorama-pod-stop-by-stop.html#四准入在对象存进去之前改写或拒绝)一章） |

Table: 用 Kueue 时作业不放行的三种情况

### 5. 小结

- ResourceQuota 限一个命名空间的 `requests.nvidia.com/gpu` 总量，在创建 Pod 时检查；超了就是 Job 上的 `FailedCreate`。
- PriorityClass 决定放不下时谁让路；训练作业用 `preemptionPolicy: Never` 只排队不抢。
- 提交脚本用 ServiceAccount + Role + RoleBinding，只给它在自己命名空间里需要的动作，用 `kubectl auth can-i --as` 核对。
- 换成 Kueue：作业带上队列标签，配额不够时挂起排队，不再 `FailedCreate`；同一个 cohort 里的队列可以借用空闲配额，被借的一方随时收回。

## 八、回顾：排查清单

| 现象 | 停在哪一站 | 第一条命令 | 本文章节 |
|---|---|---|---|
| `kubectl apply` 报错 | API server | 读报错本身 | 二 |
| 提交成功，看不到 Pod | 控制器 | `kubectl describe` 上一层对象 | 二、七 |
| `Pending` | 调度器 | `kubectl events --for pod/<名>` 读 FailedScheduling | 二 |
| `SchedulingGated`，或 `Pending` 没有事件 | 调度前 | 看 `schedulingGates` 和 `schedulerName` | 二 |
| `ContainerCreating` 及各种 `Err…` | kubelet | `kubectl events --for pod/<名>` | 二 |
| `CrashLoopBackOff` | 容器 | `lastState.terminated` 和 `logs --previous` | 四 |
| `Running` 但 `READY` 不满，或 Service 不通 | 容器 / Service | `Unhealthy` 事件；EndpointSlice | 四 |
| `Terminating` 很久 | kubelet / 节点 | `finalizers`；`kubectl describe node` | 三 |
| `Evicted` | kubelet | `status.message` | 六 |
| 新节点用不了 GPU | 节点代理 | `kubectl get ds -A -o wide` | 五 |
| `TrainJob`、`InferenceService` 建了，下面的对象没出来 | 扩展组件的控制器 | 看它的 `status.conditions` 和事件 | 三、四 |
| PVC 一直 `Pending` | 存储驱动 | `kubectl describe pvc` 的事件 | 六 |
| 作业 `suspend: true`，一直不建 Pod | Kueue | `kubectl get workloads.kueue.x-k8s.io`，`describe` 看 `QuotaReserved` | 七 |

Table: 从现象到第一条命令

## 九、AI 作业特有的问题去哪一篇

上面的方法定位到"是哪一站、哪个组件"为止。AI 作业还有一批问题出在组件内部，Kubernetes 的事件里只看得到表象，在后面讲对应组件的文章里展开：

| 现象 | Kubernetes 里看到的 | 去哪一篇 |
|---|---|---|
| GPU 掉卡、Xid 错误，卡被标成 Unhealthy | `Allocatable` 里的 GPU 变少；Pod 报 CUDA 错误退出 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 驱动与 CUDA 版本不匹配 | 容器 `Running`，日志里 CUDA 初始化失败 | [《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html) |
| 作业的 Pod 部分 Running、部分 Pending；队列不放行 | `Pending`，或作业一直 suspended | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html) |
| NCCL 初始化超时、走了错误的网卡、带宽只有预期的几分之一 | 所有 Pod 都 `Running`，训练不前进或很慢 | [《RDMA 进容器》](/rdma-networking-in-containers.html) |
| checkpoint 写得慢 | 训练步之间长时间停顿 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 训练 hang、某个 rank 拖慢整体 | 所有 Pod 都 `Running`、没有任何事件 | 《GPU 利用率》 |

Table: AI 作业特有的问题，以及讲它们的文章

**说明**：后三行有一个共同点：Kubernetes 认为一切正常，事件里什么都没有。这类问题只能靠训练进程自己的日志、NCCL 的调试输出和 GPU 指标来查，平台要提前把这些收集起来。

## 十、本文小结

- **五个场景的配置要点**
  - 训练：Indexed Job + headless Service，`PET_` 环境变量接编号和主节点地址；`backoffLimit: 0` 让任何一个 Pod 失败都整个重来，足够的 `/dev/shm`，缩短节点失联的 `tolerationSeconds`。
  - 推理：Deployment + startup / readiness / liveness 三种 probe + Service；滚动更新 `maxSurge: 0`。
  - GPU 节点：`NoSchedule` 污点隔开普通负载，GFD 的标签选型号，节点代理和作业都要带容忍。
  - 存储：共享 checkpoint 用 `ReadWriteMany` 的 PVC，只用自带能力时是管理员手建的 NFS PV；本地盘用 `ephemeral-storage` 设上限。
  - 多团队：ResourceQuota 限总量，PriorityClass 决定谁让路，ServiceAccount + Role 给最小权限。
- **换成扩展组件**
  - 训练：`TrainJob` 十几行，headless Service、`PET_*`、`/dev/shm`、容忍和失败策略由平台写进 runtime；JobSet 的 `failurePolicy` 让整组自动重来。
  - 推理：`InferenceService` 生成 Deployment 和 Service，runtime 给出镜像、probe 和 `/dev/shm`；`resources` 写全，`deploymentStrategy` 仍要 `maxSurge: 0`。
  - GPU 节点：GPU Operator 靠 NFD 和自己打的标签，在新节点上自动装齐驱动、toolkit 和 device plugin 等组件。
  - 存储：CSI 驱动在 PVC 提交时建卷，管理员只建一个 StorageClass。
  - 多团队：Kueue 让配额不够的作业挂起排队，同一 cohort 的队列互相借用空闲配额。
  - 扩展组件多出的几层对象（`TrainJob`、`InferenceService`、`Workload`、PVC 的建卷），出错时先看它们的 `status` 和事件；Pod 建出来以后，排查方法不变。
- **验证**
  - 训练看两个 rank 是否在不同节点上 `Running`、能否解析主节点的 DNS 名、Job 的 conditions。
  - 推理看 `rollout status`、EndpointSlice 里的 ready 地址、从 Service 走一遍请求。
  - 配额和权限看 `describe quota` 和 `kubectl auth can-i --as`。
- **排障**
  - 信息在四处：Pod 的 `status`、事件、容器日志、组件日志。
  - `STATUS` 指出 Pod 停在哪一站；看不到 Pod 就看上一层对象的事件。
  - `OOMKilled` 是主机内存，不是显存；强制删除不保证节点上的进程停了。

## 十一、自测

1. 提交了一个 Job，`kubectl get pods` 什么都没有，`kubectl describe job` 里有一条 `FailedCreate` 事件，消息里有 `exceeded quota`。问题出在哪一站？为什么 `kubectl apply` 没有报错？

   <details markdown="1"><summary>答案</summary>

   出在 API server 的准入（ResourceQuota），但被拒的是 Job Controller 创建 Pod 的请求，不是你创建 Job 的请求。Job 本身不请求 GPU，没有超配额，写入成功了；之后 Job Controller 去建 Pod 被拒，错误只能记在 Job 的事件上。

   </details>

2. 一条 FailedScheduling 消息是 `0/7 nodes are available: 1 node(s) had untolerated taint(s), 2 Insufficient nvidia.com/gpu, 4 node(s) didn't match Pod's node affinity/selector.`，这说明了什么？先查什么？

   <details markdown="1"><summary>答案</summary>

   7 个节点里，1 个有 Pod 不容忍的污点（控制面节点），4 个因为标签不符被排除，2 个标签符合但 GPU 剩余量不够。先确认 Pod 要求的标签是不是本来就只有这 2 个节点有；如果是，问题就是这 2 个节点的卡被占满了，看 `kubectl describe node` 的 `Allocated resources`。

   </details>

3. `sft-2node` 的编号 1 的 Pod 日志一直停在 rendezvous，没有报错。先查什么？

   <details markdown="1"><summary>答案</summary>

   查编号 1 能不能解析 `PET_MASTER_ADDR`，即 `sft-2node-0.sft-2node`：在它里面执行 `getent hosts sft-2node-0.sft-2node`。解析不出来，看 headless Service 的 `selector` 是否选中了 Job 的 Pod、Pod 的 `subdomain` 是否和 Service 同名；能解析，再看编号 0 的 Pod 是否 `Running`（可能还 Pending）以及 29500 端口是否被 NetworkPolicy 挡住。

   </details>

4. 一个 Pod 的 `STATUS` 是 `CrashLoopBackOff`，`lastState.terminated` 是 `exitCode: 137`、`reason: Error`。和 `reason: OOMKilled` 有什么不同？下一步看什么？

   <details markdown="1"><summary>答案</summary>

   两者都是被 SIGKILL 杀掉。`OOMKilled` 是容器内存超过 limit 被内核杀；`Error` + 137 说明不是内存的原因，而是有人发了 SIGKILL，最常见的是 liveness probe 失败后宽限期满。下一步看事件里有没有 `Unhealthy` 和 `Killing`。

   </details>

5. 训练进程报 `CUDA out of memory` 退出，`kubectl get pods` 会显示 `OOMKilled` 吗？

   <details markdown="1"><summary>答案</summary>

   不会。`OOMKilled` 只表示容器的主机内存超过了 cgroup 的限制、被内核杀掉。显存不够是 CUDA 在进程里抛出的异常，进程以普通错误退出（退出码通常是 1），`reason` 是 `Error`，要看日志才知道是显存不够。

   </details>

6. `qwen-chat` 改了镜像版本后，`rollout status` 一直不返回，新副本 `Pending`，事件是 `Insufficient nvidia.com/gpu`。原因是什么？怎么改？

   <details markdown="1"><summary>答案</summary>

   滚动更新默认 `maxSurge: 25%`，先多建一个新副本，等它 Ready 再删旧的；集群里没有空余的卡，新副本放不下，旧副本又不会先删，于是卡住。把 `strategy.rollingUpdate` 改成 `maxSurge: 0`、`maxUnavailable: 1`，先删一个旧副本腾出卡。

   </details>

7. 一个 Pod 一直 `Pending`，`kubectl describe pod` 的事件一条都没有。可能是什么原因？

   <details markdown="1"><summary>答案</summary>

   调度器根本没处理它。可能是 `spec.schedulerName` 指向的调度器没在跑；也可能 `spec.schedulingGates` 不为空，这时 `STATUS` 会显示 `SchedulingGated`；还可能默认调度器本身出了问题，这时会有很多 Pod 同时这样。

   </details>

8. 一台 GPU 节点断网了，上面训练作业的 Pod 显示 `Terminating` 很久。用 `--grace-period=0 --force` 强制删除有什么风险？

   <details markdown="1"><summary>答案</summary>

   强制删除只是让 API server 不再等 kubelet 确认，节点上的进程可能还在跑。旧 Pod 从 API server 消失后，Job 判失败；重提的作业或 JobSet 重建的作业会有同一编号的新 Pod，新旧两个进程可能同时写同一个 checkpoint 目录。应该先确认节点已经关机或进程已经停止，再强制删除。

   </details>

9. `sft-2node` 改用 `TrainJob` 提交后只写了十几行。第 1 节里自己写的 headless Service、`PET_*` 环境变量和 `/dev/shm` 去哪了？`runtimeRef` 的名字写错时，在哪一步报错？

   <details markdown="1"><summary>答案</summary>

   headless Service 由 JobSet 建（默认打开 `enableDNSHostnames`，Service 和作业同名）；`PET_*` 由 Trainer 的 torch 插件注入到 runtime 里名叫 `node` 的容器；`/dev/shm`、容忍和 `backoffLimit: 0` 由平台写在 runtime 的 Job 模板里。名字写错时，Trainer 的 webhook 在提交时就拒绝，报 `specified clusterTrainingRuntime must be created before the TrainJob is created`，`TrainJob` 不会写进 etcd。

   </details>

10. 装了 Kueue 后，`team-a` 的配额已经用满，再提交一个带 `kueue.x-k8s.io/queue-name: gpu` 标签的 Job。会像第七章第 3 节那样看到 `FailedCreate` 吗？去哪里看它为什么没跑？

    <details markdown="1"><summary>答案</summary>

    不会。Kueue 的 webhook 在提交时把 Job 的 `suspend` 设为 `true`，Job Controller 不会建 Pod，也就没有被配额拒绝的请求。原因在 Kueue 为它建的 `Workload` 上：`kubectl -n team-a get workloads.kueue.x-k8s.io`，再 `describe` 看 `QuotaReserved` 条件，reason 是 `WaitingForQuota`，message 写明还差几张卡。

    </details>

[^q0]: 训练：一个 headless Service 加一个 Indexed Job，`PET_NODE_RANK` 取编号注解、`PET_MASTER_ADDR` 写编号 0 的 DNS 名；再配 `backoffLimit: 0`（任何一个 Pod 失败就整个作业失败）、内存型 `emptyDir` 的 `/dev/shm`、更短的 `node.kubernetes.io/unreachable` 容忍时间。推理：Deployment 加 startup / readiness / liveness 三种 probe 和一个 Service，滚动更新用 `maxSurge: 0`。多团队：每个团队的命名空间一个限 `requests.nvidia.com/gpu` 的 ResourceQuota，推理和训练各一个 PriorityClass（训练 `preemptionPolicy: Never`），提交脚本用 ServiceAccount + Role + RoleBinding。GPU 节点打 `NoSchedule` 污点，作业带容忍。详见[第三章](#三场景一跑一个两机-16-卡的训练作业)、[第四章](#四场景二上线一个推理服务)、[第七章](#七场景五多团队共用一批-gpu)。
[^q1]: 训练看两个 Pod 是否在不同节点上 `Running`、编号 1 能否解析 `sft-2node-0.sft-2node`、两个 rank 的日志里有没有训练步、Job 的 conditions；推理看 `kubectl rollout status`、EndpointSlice 里有没有 ready 的地址、经 Service 请求 `/v1/models`；GPU 节点用一个不带容忍的 Pod 试是否被挡住，看 `Allocatable` 里的卡数；PVC 看是否 `Bound`、两个 rank 是否读到同一个文件；配额和权限看 `kubectl describe quota` 和 `kubectl auth can-i --as=system:serviceaccount:…`。详见各场景的「验证」一节。
[^q2]: 四处：Pod 的 `status`（`kubectl get pod -o yaml` / `describe`），只有现在的状态和上一次退出的原因；事件（`kubectl events --for pod/<名>`），单独的对象、默认留 1 小时；容器日志（`kubectl logs [--previous]`），在节点上按 `restartCount` 编号；组件日志，事件只有一句话时看。`STATUS`：看不到 Pod，停在 API server 或控制器；`Pending` / `SchedulingGated` 停在调度器或调度前；`ContainerCreating` 和拉镜像、建容器的错误停在 kubelet；`CrashLoopBackOff`、`OOMKilled`、`READY` 不满是容器自己的问题；`Terminating` 很久、`Evicted` 是删除、驱逐或节点失联。详见[第二章](#二排障的基本功信息在哪pod-停在哪一站)。
[^q3]: 训练换成 `TrainJob`：headless Service、`PET_*` 环境变量、`/dev/shm`、容忍和失败策略由平台写进 runtime，出错时多看 `TrainJob` 和 `JobSet` 两层。推理换成 `InferenceService`：Deployment、Service、模型下载、probe 由 KServe 和 runtime 给出，多看 `InferenceService` 的 `Ready` 条件和 `storage-initializer` 的日志。GPU 节点换成 GPU Operator：新节点上的组件自动装齐，多看节点的 `nvidia.com/gpu.deploy.*` 标签。存储换成 CSI 驱动：不再手建 PV，多看 PVC 的 `ExternalProvisioning`、`ProvisioningFailed` 事件。多团队换成 Kueue：配额不够时排队而不是 `FailedCreate`，多看 `Workload` 的 `QuotaReserved` 条件。详见各场景的最后一节。
