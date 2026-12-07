---
layout: post
series: ai-platform-engineering
title: "AI 平台工程（00·上）：读本系列需要的 Kubernetes 最小集"
subtitle: "Kubernetes for AI Workloads: Objects, Pods, Workloads, Services, Scheduling and Storage"
tags: [Kubernetes, AI-Infra]
catalog: true
date: 2026-09-14 08:00:00
---

> [!TIP] 阅读路标
> - **第 0 部分：Kubernetes 筑基（00·上 ~ 00·下）**：本文、[《Kubernetes 的扩展点》](/kubernetes-extension-points-controllers-scheduler-kubelet.html)、[《Kubernetes 常规排障》](/kubernetes-troubleshooting-where-a-pod-stops.html)，讲 Kubernetes 是什么、怎么扩、坏了怎么查。已熟悉 K8s 概念、扩展机制与常规排障的读者，可直接跳过本部分，从[《引擎的需求清单与平台的整体架构》](/ai-platform-engine-requirements-and-architecture.html)开始阅读。
> - **第 1 部分：平台架构与资源层（01 ~ 06）**：需求清单与整体架构，然后是 GPU、切分、调度、RDMA 与存储。
> - **第 2 部分：交付层与可观测（07 ~ 09）**：Serving、网关与 FinOps。

本系列后面讲的 Kueue、Volcano、HAMi、KServe，都是在 Kubernetes 的几样原生概念上加东西：对象与控制器、Pod、工作负载、Service、调度、存储和权限。本文把这几样逐个讲清楚，每个概念配一张图和一个能在普通集群里跑的例子。

> **Kubernetes 怎样把一份 YAML 变成节点上运行的进程？[^q0] Pod 在跑，为什么不接流量？[^q1] 两个有编号的 Pod 为什么不一定同时启动？[^q2] 换一个 Pod，原来的数据还在吗？[^q3]**

示例使用 Kubernetes v1.37.0 的稳定 API。需要一个能运行普通 Linux 容器的集群，以及创建 Namespace（命名空间）、Deployment、Service、Job 和 PVC 的权限；不需要 GPU，也不需要集群额外安装网关或扩容组件。

## 一、总览

本文按概念之间的依赖排序：先讲所有对象共有的结构和让对象生效的控制器，再讲最小的运行单位 Pod；然后是管理 Pod 的工作负载、给 Pod 引流量的 Service、决定 Pod 放在哪台节点的调度、Pod 用的存储；最后是身份权限和扩缩容。后一章只用到前面讲过的概念。

| 章 | 概念 | 例子 |
|---|---|---|
| 二 | 控制面与节点组件<br/>对象的 metadata / spec / status<br/>控制器的调和 | `web` Deployment：删掉 Pod 后自动补回 |
| 三 | Pod 的组成<br/>phase、conditions、容器状态<br/>三种 probe、重启与终止 | 两个容器共享网络和目录<br/>`web` Pod 从创建到 Ready |
| 四 | Deployment 与 ReplicaSet<br/>Job 与 Indexed Job<br/>StatefulSet、DaemonSet | `web` 的三层对象<br/>两个编号的 `ranks` Job |
| 五 | Service、EndpointSlice、DNS<br/>Headless Service<br/>Ingress、Gateway API | `web` 的稳定地址<br/>`ranks` 互相找到对方 |
| 六 | requests / limits 与 allocatable<br/>nodeSelector、亲和性、污点<br/>优先级与抢占、ResourceQuota | 只让带容忍的 Pod 上 GPU 节点 |
| 七 | emptyDir、hostPath<br/>PVC、PV、StorageClass、CSI | checkpoint 卷 |
| 八 | Namespace、ServiceAccount、RBAC | 一个只能读 Pod 的身份 |
| 九 | HPA、KEDA、Cluster Autoscaler | — |
| 十 | 本文小结 | — |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、对象与控制器：Kubernetes 怎样工作

### 1. 控制面与节点上的组件

一个 Kubernetes 集群分两部分：控制面保存"想要什么"并做决定，节点负责把容器真正跑起来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Kubernetes 的组件，以及它们之间唯一的通信方式
flowchart TB
    U["<b>kubectl / 平台组件</b><br/>• 提交、查询、修改对象"]
    CM["<b>kube-controller-manager</b><br/>• Deployment、ReplicaSet、Job 等控制器<br/>• 把实际状态推向期望状态"]
    SCH["<b>kube-scheduler</b><br/>• 给还没有节点的 Pod 选节点"]
    API["<b>kube-apiserver</b><br/>• 所有读写的唯一入口<br/>• 认证、鉴权、准入、校验"]
    ETCD["<b>etcd</b><br/>• 键值存储，存全部对象<br/>• 只有 API server 读写它"]
    KL["<b>kubelet（每台节点）</b><br/>• 只管分到本节点的 Pod<br/>• 建容器、跑 probe、回写状态"]
    KP["<b>kube-proxy（每台节点）</b><br/>• 把 Service 地址翻成 Pod 地址"]
    CRT["<b>containerd（每台节点）</b><br/>• 拉镜像、建容器"]
    U -->|"读写对象"| API
    CM <-->|"watch / 写对象"| API
    SCH <-->|"watch / 写 nodeName"| API
    API <--> ETCD
    API <-->|"watch / 写 status"| KL
    API -->|"watch"| KP
    KL -->|"CRI"| CRT
    classDef cp fill:#e3f2fd,stroke:#1565c0;
    classDef nd fill:#e6f4ea,stroke:#2e7d32;
    class API,ETCD,CM,SCH cp;
    class KL,CRT,KP nd;
```

**说明**：

- **组件之间不直接调用。**控制器、调度器、kubelet 都只和 API server 打交道：用 watch 订阅对象的变化，把决定写回对象。调度器不会通知 kubelet "去建这个 Pod"，它只把节点名写进 Pod；kubelet 看到写着自己名字的 Pod，自己接手。
- **etcd 里的对象是唯一的事实。**组件重启后，从 API server 重新读一遍对象就能接着干，自己不保存要紧的状态。
- **蓝色是控制面，绿色在每台节点上。**kubelet 每台节点一个，它不是 Pod，是节点上的系统进程；containerd 也是。

### 2. 对象的三部分：metadata、spec、status

把下面的清单保存为 `web.yaml`，本文后面一直用它。容器启动后等 5 秒才让就绪检查成功，这 5 秒模拟加载模型。

```yaml title="web.yaml：一个 Deployment 加一个 Service"
apiVersion: v1
kind: Namespace
metadata:
  name: ai-basics
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  namespace: ai-basics
spec:
  replicas: 1
  selector:
    matchLabels: {app: web}
  template:
    metadata:
      labels: {app: web}
    spec:
      containers:
      - name: web
        image: busybox:1.37.0
        command:
        - sh
        - -c
        - |
          mkdir -p /www; echo ok >/www/index.html
          (sleep 5; touch /tmp/ready) &
          exec httpd -f -p 8080 -h /www
        resources:
          requests: {cpu: 50m, memory: 16Mi}
          limits: {cpu: 250m, memory: 64Mi}
        startupProbe:
          httpGet: {path: /, port: 8080}
          periodSeconds: 2
          failureThreshold: 30
        readinessProbe:
          exec:
            command: [test, -f, /tmp/ready]
          periodSeconds: 2
---
apiVersion: v1
kind: Service
metadata:
  name: web
  namespace: ai-basics
spec:
  selector: {app: web}
  ports:
  - port: 80
    targetPort: 8080
```

```bash title="提交并读回 Deployment 对象"
kubectl apply -f web.yaml
kubectl -n ai-basics get deployment web -o yaml
```

读回来的对象比提交的多出不少字段。每个对象都分三部分：

![一个 Deployment 对象的三部分：metadata、spec 与 status](/img/in-post/kubernetes-native-baseline-object-anatomy.svg)

**说明**：

- **metadata 是身份和关系。**`name` 加 `namespace` 在同一种对象里唯一；`uid` 由 API server 生成，删了再建同名对象，`uid` 也会变。`labels` 是给别的对象用 selector 挑选的标签，`ownerReferences` 记录"谁创建了我"，`finalizers` 让删除先等清理完成。
- **spec 是期望，由用户写。**这里写的是"要 1 个副本，Pod 按这个模板建"。
- **status 是实际，由控制器写。**`readyReplicas`、`conditions` 都是控制器观察后写回的。`status` 是单独的子资源，用户 `apply` 改 `spec` 时不会覆盖它。
- **`generation` 和 `observedGeneration` 对照着看。**每改一次 `spec`，`metadata.generation` 加 1；控制器处理完这一版，把 `status.observedGeneration` 写成同一个数。两者不等，说明控制器还没看到最新的 spec。

### 3. 调和：控制器把实际推向期望

控制器是一个常驻循环：看到对象有变化，就比较 `spec` 要什么和集群里实际有什么，差什么补什么，然后把观察到的结果写进 `status`。这个过程叫调和（reconcile）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：删掉 web 的 Pod 之后，ReplicaSet Controller 的一次调和
flowchart TB
    W["<b>watch 到变化</b><br/>• Pod web-…-x7k2p 被删除"]
    C["<b>比较期望与实际</b><br/>• spec.replicas = 1<br/>• 带 app=web 标签、属于自己的 Pod：0 个"]
    D{"相差几个？"}
    A["<b>补齐</b><br/>• 按 spec.template 创建 1 个新 Pod"]
    S["<b>写回 status</b><br/>• replicas、readyReplicas"]
    W --> C --> D
    D -->|"少 1 个"| A --> S
    D -->|"一致"| S
    S -.->|"新 Pod 的变化又触发下一轮"| W
```

```bash title="删掉 Pod，看它被补回来"
kubectl -n ai-basics delete pod -l app=web
kubectl -n ai-basics get pods -l app=web -w
```

新 Pod 的名字和旧的不同：控制器不"修复"旧 Pod，而是按模板新建一个。

**说明**：

- **只看全貌，不看事件。**控制器不关心"刚才发生了什么"，每次都重新比较期望和实际。漏掉一个事件也没关系，下一次调和会补上。控制器内部的缓存和队列见[《Kubernetes 的扩展点》](/kubernetes-extension-points-controllers-scheduler-kubelet.html)。
- **控制器之间靠对象接力。**Deployment Controller 只建 ReplicaSet，ReplicaSet Controller 再建 Pod，调度器给 Pod 选节点，kubelet 建容器。每一级只管自己那种对象，第四章画出这条链。
- **`status.conditions` 是给人看的结论。**每个 condition 有 `type`、`status`（True / False / Unknown）、`reason` 和 `message`。排查时先读 conditions，再看事件（`kubectl describe`）。
- **finalizer 让删除等一等。**对象带着 finalizer 被删时，API server 只给它打上 `deletionTimestamp`，对象进入 `Terminating`；负责清理的控制器做完清理、去掉自己的 finalizer，对象才真正消失。对象一直 `Terminating` 时，先找到负责清理的控制器，不要直接删掉 finalizer。

### 4. 小结

- 控制面组件只和 API server 通信，对象存在 etcd 里。
- 每个对象分 metadata、spec、status：用户写 spec，控制器写 status。
- 控制器反复比较期望与实际，按模板补齐差额；一种对象由一个控制器负责。

## 三、Pod：最小的运行单位

### 1. Pod 里有什么

Pod 是一组一起调度、一起运行在同一台节点上的容器。它们共享一个网络命名空间（同一个 IP，互相用 `localhost` 访问）和 Pod 级别声明的卷。

```yaml title="pair.yaml：两个容器共享网络和一个目录"
apiVersion: v1
kind: Pod
metadata:
  name: pair
  namespace: ai-basics
spec:
  volumes:
  - name: shared
    emptyDir: {}
  containers:
  - name: writer
    image: busybox:1.37.0
    command: [sh, -c, 'while true; do date >> /data/log.txt; sleep 2; done']
    volumeMounts: [{name: shared, mountPath: /data}]
  - name: reader
    image: busybox:1.37.0
    command: [httpd, -f, -p, '8080', -h, /data]
    volumeMounts: [{name: shared, mountPath: /data}]
```

```bash title="在 writer 容器里访问 reader 容器的端口"
kubectl apply -f pair.yaml
kubectl -n ai-basics exec pair -c writer -- wget -qO- http://localhost:8080/log.txt
```

`writer` 只往 `/data/log.txt` 追加时间，`reader` 只把 `/data` 当网页目录。在 `writer` 里用 `localhost:8080` 能读到自己写的文件：网络和目录都是共享的。

![Pod pair 的组成：一个沙箱、两个容器、一个共享卷](/img/in-post/kubernetes-native-baseline-pod-anatomy.svg)

**说明**：

- **沙箱先于容器。**kubelet 先让容器运行时建一个沙箱（持有网络命名空间和 IP），再把各个容器放进去。所以 Pod 的 IP 属于整个 Pod，不属于某个容器。
- **每个容器有自己的文件系统。**只有挂了同一个卷的目录才共享；`writer` 的 `/tmp` 和 `reader` 的 `/tmp` 互不相干。
- **一个 Pod 只在一台节点上。**一个训练作业有 4 个节点，就至少要 4 个 Pod；一个 Pod 不能横跨两台机器。

### 2. Pod 的状态：phase、conditions 与容器状态

`kubectl get pods` 的 `STATUS` 列是从三层状态里挑一个最有用的显示出来，排查时要分开看：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Pod 的 phase 及其转换
flowchart TB
    P["<b>Pending</b><br/>• 还没选到节点<br/>• 或已选到节点，正在拉镜像、建容器"]
    R["<b>Running</b><br/>• 已绑定节点，所有容器都已创建<br/>• 至少一个容器在运行或正在重启"]
    S["<b>Succeeded</b><br/>• 所有容器以退出码 0 结束，不再重启"]
    F["<b>Failed</b><br/>• 所有容器都已结束，至少一个失败"]
    UK["<b>Unknown</b><br/>• 节点失联，拿不到状态"]
    P --> R
    R --> S
    R --> F
    P --> F
    R -.-> UK
    classDef ok fill:#e6f4ea,stroke:#2e7d32;
    classDef bad fill:#fdecea,stroke:#c62828;
    class S ok;
    class F bad;
```

| 层 | 字段 | 取值 | 谁写 |
|---|---|---|---|
| phase | `status.phase` | Pending、Running、Succeeded、Failed、Unknown | kubelet（还没节点时由 API server 设为 Pending） |
| conditions | `status.conditions[]` | `PodScheduled`<br/>`PodReadyToStartContainers`<br/>`Initialized`<br/>`ContainersReady`<br/>`Ready` | `PodScheduled` 由调度器写<br/>其余由 kubelet 写 |
| 容器状态 | `status.containerStatuses[].state` | `waiting`（带 reason，如 `ContainerCreating`、`ImagePullBackOff`、`CrashLoopBackOff`）<br/>`running`<br/>`terminated`（带退出码） | kubelet |

Table: Pod 状态的三层

**说明**：

- **phase 很粗。**"还没选到节点"和"镜像拉了十分钟"都是 Pending，要看 `PodScheduled` 和容器的 `waiting.reason` 才分得开。
- **Running 不等于能接流量。**能不能接流量看 `Ready`，它要求所有容器都通过 readiness probe（`ContainersReady`）。
- **`STATUS` 列显示的往往是容器的 reason。**看到 `ContainerCreating`、`CrashLoopBackOff`，它们都不是 phase。

### 3. 三种 probe

kubelet 按 Pod 里写的 probe 定期检查容器。三种 probe 的失败后果不同：

| probe | 什么时候跑 | 失败的后果 | `web` 里怎么用 |
|---|---|---|---|
| startupProbe | 容器启动后，直到第一次成功 | 连续失败 `failureThreshold` 次，重启容器 | 给慢启动最多 2 × 30 = 60 秒 |
| readinessProbe | startup 成功后一直跑 | 容器标为不就绪，Service 不再把流量给它；**不重启** | `/tmp/ready` 出现前不就绪 |
| livenessProbe | startup 成功后一直跑 | 重启容器 | 没写 |

Table: 三种 probe 的分工

startupProbe 成功之前，另外两种都不运行。加载模型要几分钟的推理服务，用 startupProbe 留出加载时间；不要用一个很长的 `initialDelaySeconds` 代替，那样模型早加载好了也得干等。

### 4. web Pod 从创建到 Ready

前面三节合起来，就是一个 Pod 的生命周期。下面是 `web` 的 Pod 在几个时刻的关键字段，按 `web.yaml` 的写法画出（示意，不是某次实际运行的输出）：

![web Pod 从创建到 Ready：五个时刻的关键字段](/img/in-post/kubernetes-native-baseline-pod-lifecycle.svg)

**说明**：

- **① 创建**：ReplicaSet Controller 把 Pod 写进 API server。这时 `spec.nodeName` 是空的，phase 是 Pending，还没有任何 condition 为 True。
- **② 调度**：调度器选中 `node-1`，把节点名写进 Pod（这一步叫绑定），`PodScheduled` 变为 True。调度器到此为止。
- **③ 建沙箱**：`node-1` 上的 kubelet 看到写着自己名字的 Pod，让 containerd 建沙箱、配网络，Pod 有了 IP，`PodReadyToStartContainers` 变为 True。接着拉镜像、建容器，容器处于 `waiting: ContainerCreating`。
- **④ 容器启动**：容器进入 running，phase 变为 Running；startupProbe 成功后，readinessProbe 开始跑，但 `/tmp/ready` 还没出现，`Ready` 仍为 False。
- **⑤ 就绪**：5 秒后 readinessProbe 成功，`ContainersReady` 和 `Ready` 变为 True。EndpointSlice 把这个地址标成 ready，Service 开始转发流量（第五章）。

后面讲调度器的文章说"Pod 还没绑定"，指的就是停在 ① 和 ② 之间；Kueue 让作业排队时，Pod 根本还没走到 ①。

### 5. 重启与终止

**重启**：`spec.restartPolicy` 管容器退出后要不要在原地重启：`Always`（Deployment 的 Pod 只能用它）、`OnFailure`、`Never`。重启发生在同一个 Pod 里，节点、IP 和 `emptyDir` 都不变；连续崩溃时重启间隔按指数退避，`STATUS` 显示 `CrashLoopBackOff`。

**终止**：删除 Pod 时，kubelet 先执行 `preStop` 钩子（如果有），再给容器发 SIGTERM，等最多 `terminationGracePeriodSeconds`（默认 30 秒）后发 SIGKILL。与此同时，这个 Pod 从 EndpointSlice 里被标成正在终止，Service 不再给它新流量。训练进程要在 SIGTERM 后保存 checkpoint，就要把宽限期设得比保存时间长。

### 6. 小结

- Pod 是一台节点上共享网络和卷的一组容器，沙箱先于容器建出来。
- 状态分 phase、conditions、容器状态三层；Running 不等于 Ready。
- startupProbe 给慢启动留时间，readinessProbe 决定接不接流量，livenessProbe 决定重不重启。
- 一个 Pod 依次经过：写入 API server → 调度器绑定节点 → kubelet 建沙箱和容器 → probe 通过后就绪。

## 四、工作负载：谁来创建和替换 Pod

直接建的 Pod 被删了、节点挂了，就没了。实际使用时由工作负载控制器按模板建 Pod，并在 Pod 消失时补上。

### 1. Deployment 与 ReplicaSet：长期运行的副本

`web.yaml` 只写了一个 Deployment，集群里却有三层对象：

![web 的三层对象：Deployment、ReplicaSet、Pod 之间靠 ownerReferences 和标签相连](/img/in-post/kubernetes-native-baseline-ownership.svg)

**说明**：

- **ReplicaSet 管数量，Deployment 管版本。**ReplicaSet Controller 只保证带某组标签的 Pod 有 `replicas` 个。Deployment 每出现一个新的 Pod 模板，就建一个新的 ReplicaSet，名字后缀 `pod-template-hash` 是模板的哈希。
- **向上靠 `ownerReferences`，向下靠标签。**Pod 的 `ownerReferences` 指向 ReplicaSet，ReplicaSet 的指向 Deployment；删除 Deployment 时，垃圾回收按这条链把 ReplicaSet 和 Pod 一起删掉。控制器找"属于自己的 Pod"，用的是 selector 加 `ownerReferences`。
- **滚动更新是两个 ReplicaSet 此消彼长。**改了镜像后，Deployment Controller 建新 ReplicaSet 并逐步调大它的 `replicas`，同时调小旧的；默认最多多出 25%、最多少掉 25% 的副本（`maxSurge` / `maxUnavailable`）。

### 2. Job 与 Indexed Job：跑完就结束的任务

Deployment 的 Pod 退出后会被拉起来；训练、数据处理这类任务要的是"跑完、成功了就结束"，用 Job。把下面的清单保存为 `ranks.yaml`。同样的容器跑两次，每次打印一个编号。

```yaml title="ranks.yaml：两个编号的完成任务"
apiVersion: batch/v1
kind: Job
metadata:
  name: ranks
  namespace: ai-basics
spec:
  completionMode: Indexed
  completions: 2
  parallelism: 2
  backoffLimit: 2
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: rank
        image: busybox:1.37.0
        command: [sh, -c, 'echo "rank=$JOB_COMPLETION_INDEX"; sleep 5']
        resources:
          requests: {cpu: 50m, memory: 16Mi}
```

```bash title="看每个编号的日志与完成状态"
kubectl apply -f ranks.yaml
kubectl -n ai-basics wait --for=condition=Complete job/ranks --timeout=120s
kubectl -n ai-basics logs -l batch.kubernetes.io/job-name=ranks --prefix
kubectl -n ai-basics get job ranks -o jsonpath='{.status.completedIndexes}'
```

| 字段 | 含义 | `ranks` 里的值 |
|---|---|---|
| `completions` | 一共要成功几次 | 2 |
| `parallelism` | 同时最多跑几个 Pod | 2 |
| `backoffLimit` | 整个 Job 允许失败重试几次 | 2 |
| `completionMode: Indexed` | 每个 Pod 带一个编号 0 … completions−1 | 编号 0、1 |
| `restartPolicy` | 失败后在原 Pod 里重启，还是建新 Pod | `Never`：建新 Pod |

Table: Job 的主要字段

**说明**：

- **编号从哪来。**[Indexed Job](https://github.com/kubernetes/kubernetes/blob/v1.37.0/staging/src/k8s.io/api/batch/v1/types.go) 的每个 Pod 带注解 `batch.kubernetes.io/job-completion-index`，容器里是环境变量 `JOB_COMPLETION_INDEX`，Pod 名形如 `ranks-0-xxxxx`。分布式训练用它当 rank。
- **Job Controller 按编号记账。**`status.completedIndexes` 里是成功过的编号，这里应为 `0,1`。某个编号失败了，就为这个编号重建 Pod，所以同一编号可能先后有几个 Pod，甚至短暂同时存在两个；写外部结果要防重复。
- **`parallelism: 2` 不是预留两个位置。**Job Controller 一次建出两个 Pod，但调度器逐个给 Pod 选节点。集群只放得下一个时，`ranks-0` 先跑起来，`ranks-1` 一直 Pending。对一个两进程的分布式训练，先起来的那个会一直等对方。要两个一起上，需要成组调度，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。

### 3. StatefulSet 与 DaemonSet

| 工作负载 | Pod 的身份 | Pod 结束后 | AI 平台里的典型用途 |
|---|---|---|---|
| Deployment | 名字随机，可互换 | 重启或补新的 | 推理服务、网关 |
| Job | 可带编号（Indexed） | 成功就结束，失败按编号重试 | 训练、评测、数据处理 |
| StatefulSet | 稳定序号 `worker-0`、`worker-1`，可各带一个独立 PVC | 用同一个名字和 PVC 重建 | 需要固定身份的长期服务，如存储、消息队列 |
| DaemonSet | 每台选中的节点一个 | 在原节点上补回 | device plugin、监控 exporter 等节点代理 |

Table: 四种工作负载的对比

StatefulSet 维持的是长期运行的副本，不记录哪个编号"完成了"；DaemonSet 不经过副本数，节点加入集群时自动在上面建一个 Pod。DaemonSet 怎样只选 GPU 节点，见[《Kubernetes 的扩展点》](/kubernetes-extension-points-controllers-scheduler-kubelet.html)。

### 4. 小结

- Deployment → ReplicaSet → Pod，三层靠 `ownerReferences` 向上、靠标签向下。
- Job 跑到成功次数够了就结束；Indexed Job 给每个 Pod 一个编号，但不保证这些 Pod 同时启动。
- 长期服务用 Deployment，固定身份用 StatefulSet，每节点一个用 DaemonSet。

## 五、Service：给一组 Pod 一个稳定地址

### 1. Service、EndpointSlice 与 DNS

Pod 会被替换，IP 也跟着变。Service 给一组 Pod 一个不变的名字和虚拟 IP（ClusterIP）。`web.yaml` 里的 Service 用 selector `app: web` 选中 Pod：

```bash title="看 Service 的虚拟 IP 和后端"
kubectl -n ai-basics get service web
kubectl -n ai-basics get endpointslices -l kubernetes.io/service-name=web -o yaml
kubectl -n ai-basics run client --rm -it --restart=Never \
  --image=busybox:1.37.0 -- wget -qO- http://web
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：请求 http://web 经过的对象与组件
flowchart TB
    SVC["<b>Service web</b><br/>• selector: app=web<br/>• ClusterIP，端口 80 → 8080"]
    ESC["<b>EndpointSlice Controller</b><br/>• 找出匹配 selector 的 Pod"]
    ES["<b>EndpointSlice web-…</b><br/>• Pod IP:8080<br/>• conditions.ready：跟随 Pod 的 Ready"]
    CL["<b>client Pod</b><br/>• wget http://web"]
    DNS["<b>集群 DNS</b><br/>• web.ai-basics.svc.cluster.local<br/>• 返回 ClusterIP"]
    KP["<b>kube-proxy 写的转发规则</b><br/>• ClusterIP:80 → 某个 ready 的 Pod IP:8080"]
    POD["<b>web Pod</b><br/>• httpd 监听 8080"]
    SVC --> ESC --> ES
    ES -.->|"kube-proxy watch"| KP
    CL -->|"① 查名字"| DNS
    CL -->|"② 连 ClusterIP:80"| KP
    KP --> POD
    classDef cp fill:#e3f2fd,stroke:#1565c0;
    classDef dp fill:#e6f4ea,stroke:#2e7d32;
    class SVC,ESC,ES cp;
    class CL,DNS,KP,POD dp;
```

**说明**：

- **蓝色维护后端列表，绿色是一次请求。**图里 ① ② 是 client 发出请求的两步。
- **Service 不创建 Pod，也不转发包。**它只是一个对象。EndpointSlice Controller 按它的 selector 维护 EndpointSlice，kube-proxy（或集群的替代实现）把 EndpointSlice 翻成节点上的转发规则。
- **只有 Ready 的后端接流量。**Pod 的 `Ready` 是 False 时，EndpointSlice 里它的 `ready` 也是 false，转发规则不选它。第三章的 ⑤ 就是这一步。
- **同命名空间用短名。**`http://web` 能用，是因为 Pod 的 DNS 搜索域里有 `ai-basics.svc.cluster.local`；跨命名空间写 `web.ai-basics`。
- **Service 只做连接级的分发。**它不知道哪台推理副本还有空闲的 KV cache，按请求内容选副本要靠后面讲的推理网关（[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)）。

### 2. Headless Service：让 ranks 互相找到

分布式训练的进程要直接连对方，不需要负载均衡，要的是"rank 0 在哪"。这时用 Headless Service（无头 Service，`clusterIP: None`）：DNS 直接返回 Pod 的地址。

```yaml title="ranks-dns.yaml：给 ranks 的 Pod 各一个 DNS 名字"
apiVersion: v1
kind: Service
metadata:
  name: ranks
  namespace: ai-basics
spec:
  clusterIP: None
  selector:
    batch.kubernetes.io/job-name: ranks
  publishNotReadyAddresses: true
```

在 `ranks.yaml` 的 Pod 模板 `spec` 下加一行 `subdomain: ranks`，重新提交后，编号 0 的 Pod 可以用 `ranks-0.ranks.ai-basics.svc.cluster.local` 找到。

**说明**：

- **名字怎么拼出来。**Indexed Job 的 Pod hostname 是 `<job 名>-<编号>`，加上 `subdomain` 和同名的 Headless Service，就有了 `<hostname>.<subdomain>.<命名空间>.svc.cluster.local`。这就是训练框架常用的 `MASTER_ADDR`。
- **`publishNotReadyAddresses: true`**：进程要先找到同伴才能就绪时，不能等 Ready 才发布地址。
- **不要用它承接推理流量。**它没有虚拟 IP，也没有负载均衡。

### 3. 集群外的流量：Ingress 与 Gateway API

| 方式 | 对象 | 需要什么 | 说明 |
|---|---|---|---|
| Ingress | `Ingress` | 集群里装了 Ingress Controller | 按域名和路径把 HTTP 请求接到 Service |
| Gateway API | `GatewayClass`、`Gateway`、`HTTPRoute` | 集群里装了某个 Gateway 实现 | 平台方管 Gateway（入口和证书），应用方用 HTTPRoute 接到自己的 Service |
| LoadBalancer Service | `type: LoadBalancer` 的 Service | 云厂商或 MetalLB 之类的实现 | 一个 Service 一个外部 IP，四层转发 |

Table: 从集群外访问 Service 的三种方式

只创建 `Ingress` 或 `HTTPRoute` 对象不会出现任何转发：真正处理流量的是对应的 Controller 和它管理的代理。本系列的推理网关建在 Gateway API 上。

### 4. 小结

- Service 用 selector 选 Pod，EndpointSlice 记录哪些后端 ready，kube-proxy 把虚拟 IP 翻成 Pod IP。
- Headless Service 加 `subdomain` 给每个 Pod 一个固定的 DNS 名字，用于进程互相发现。
- 集群外的流量经 Ingress 或 Gateway API，再到 Service。

## 六、调度：Pod 放到哪台节点

### 1. requests、limits 与节点的 allocatable

调度器给 Pod 选节点时，只看两样数：Pod 的 `requests`，和节点的 `status.allocatable` 减去已在这台节点上的 Pod 的 `requests` 之和。它不看节点的实时利用率。

![两台节点的 CPU 装箱：剩余总量够，但单台都放不下](/img/in-post/kubernetes-native-baseline-bin-packing.svg)

**说明**（数字是示意）：

- **按单台节点算。**两台节点各剩 1 核，合计 2 核，但一个 `requests.cpu: 1500m` 的 Pod 哪台都放不下，事件里是 `Insufficient cpu`。GPU 一样：两台各剩 4 张卡，放不下一个要 8 张卡的 Pod。
- **requests 是占位，不是用量。**节点 A 上的 Pod 实际可能只用了 0.3 核，调度器照样按 3 核算已占用。
- **limits 是运行时的上限，调度器不看。**CPU 用到上限会被节流；内存超过上限，容器会被 OOM 杀掉。

### 2. 选节点：nodeSelector、亲和性、污点与容忍

GPU 节点通常打上污点，不让普通 Pod 占用；GPU 作业带上对应的容忍，再用标签选中 GPU 节点。没有 GPU 的集群也能照着做：给一台普通节点打上同样的标签和污点。

```bash title="给节点打标签和污点"
kubectl label node <节点名> accelerator=nvidia
kubectl taint node <节点名> dedicated=gpu:NoSchedule
```

```yaml title="一个只去 GPU 节点的 Pod（片段）"
spec:
  nodeSelector:
    accelerator: nvidia            # ① 只考虑带这个标签的节点
  tolerations:
  - key: dedicated                 # ② 允许越过这个污点
    operator: Equal
    value: gpu
    effect: NoSchedule
```

| 机制 | 写在哪 | 作用 | 容易误解的地方 |
|---|---|---|---|
| `nodeSelector` | Pod | 只选带这些标签的节点 | 标签全部匹配才行 |
| node affinity | Pod | 必须（`required…`）或偏好（`preferred…`）某类节点，可写 In / NotIn 等表达式 | `preferred` 只影响打分，选不到也会放到别处 |
| 污点 taint | 节点 | `NoSchedule`：没有容忍的 Pod 不调度上来；`NoExecute`：已在上面的也驱逐 | — |
| 容忍 toleration | Pod | 允许被调度到带匹配污点的节点 | 只是"允许"，不会把 Pod 吸到这台节点上；要配合 ① 才能选中 |

Table: 选节点的四种机制

### 3. 优先级与抢占

`PriorityClass` 给 Pod 一个优先级数值。高优先级的 Pod 放不下时，调度器会在某台节点上找出一批低优先级的 Pod 驱逐掉腾出位置，事件里能看到 `Preempted`。抢占绕不过硬性条件：Pod 要求的标签、容忍不满足，腾空也放不上去；被驱逐的 Pod 还有终止宽限期，腾出位置要时间。

### 4. ResourceQuota：命名空间的总量

ResourceQuota 限制一个命名空间里所有对象的 requests 总和或对象个数，在**创建对象时**检查，和节点上有没有空位无关。

```yaml title="ai-basics 命名空间的配额"
apiVersion: v1
kind: ResourceQuota
metadata:
  name: compute
  namespace: ai-basics
spec:
  hard:
    requests.cpu: "2"
    requests.memory: 4Gi
    requests.nvidia.com/gpu: "8"
```

| 查哪一关 | 看什么 | 能解释什么 |
|---|---|---|
| 创建时 | 命名空间的 ResourceQuota | 命名空间还能不能创建对象、增加请求；不是为这个命名空间预留节点 |
| 调度时 | 单台节点的 allocatable 减已分配的 requests | 有没有一台节点放得下 |
| 调度时 | nodeSelector / affinity、污点与容忍 | 哪些节点有资格 |
| 放不下时 | PriorityClass 与抢占 | 能不能挤掉低优先级的 Pod |

Table: 一个 Pod 从创建到调度要过的四关

**说明**：配额拒绝时，Pod 根本建不出来，`kubectl get pods` 看不到它；要去看 Job 或 ReplicaSet 的事件。已有 Pending 的 Pod，才看 `kubectl describe pod` 里的调度事件。

### 5. 小结

- 调度器按 requests 和单台节点的剩余量装箱，不看实时利用率，也不把几台节点的剩余量加起来。
- 标签选节点，污点挡住无关 Pod，容忍只是放行。
- ResourceQuota 管命名空间的总量，在创建时检查，不预留节点。

## 七、存储：换一个 Pod，数据还在不在

### 1. 三类卷

| 卷 | 数据在哪 | 容器重启后 | Pod 被替换后 | 适合放什么 |
|---|---|---|---|---|
| `emptyDir` | 节点上 kubelet 为这个 Pod 建的目录（也可以是内存） | 还在 | 没了 | 同一 Pod 内容器间交换的文件、临时缓存 |
| `hostPath` | 节点上的一个固定路径 | 还在 | 新 Pod 落到同一台节点才读得到 | 节点代理读宿主机文件；一般负载不要用 |
| PVC | 存储后端上的一个卷 | 还在 | 新 Pod 挂同一个 PVC 就能读到 | checkpoint、数据集、模型权重 |

Table: 三类卷在 Pod 被替换后的数据去留

第三章的 `pair` 用的就是 `emptyDir`：删掉 `pair` 再建，`/data/log.txt` 从头开始写。

### 2. PVC、PV、StorageClass 与 CSI

```yaml title="ckpt.yaml：申请一个 10Gi 的卷"
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: ckpt
  namespace: ai-basics
spec:
  accessModes: [ReadWriteOnce]
  resources:
    requests:
      storage: 10Gi
  # storageClassName 不写，用集群的默认 StorageClass
```

Pod 在 `volumes` 里写 `persistentVolumeClaim: {claimName: ckpt}`，再在容器里挂到某个目录。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 PVC 从申请到挂进容器经过的对象
flowchart TB
    POD["<b>Pod</b><br/>• volumes: claimName ckpt"]
    PVC["<b>PVC ckpt</b><br/>• 要 10Gi、ReadWriteOnce<br/>• 用户写的申请"]
    SC["<b>StorageClass</b><br/>• provisioner：哪个 CSI 驱动<br/>• reclaimPolicy、参数"]
    PV["<b>PV pvc-…</b><br/>• 一个真实存在的卷<br/>• 和 ckpt 一对一绑定"]
    CSI["<b>CSI 驱动</b><br/>• 控制器部分：在后端建卷<br/>• 节点部分：把卷挂到节点目录"]
    BE["<b>存储后端</b><br/>• 云盘、NFS、并行文件系统"]
    POD --> PVC
    PVC -->|"按 storageClassName 找"| SC
    SC -->|"动态供给"| CSI
    CSI --> BE
    CSI -->|"建好后创建"| PV
    PV <-->|"绑定"| PVC
```

**说明**：

- **PVC 是申请，PV 是实物。**用户只写 PVC；StorageClass 说明找哪个 CSI 驱动去后端建卷，建好后出现一个 PV 并和 PVC 绑定。
- **访问模式决定能不能多 Pod 共用。**`ReadWriteOnce` 只能被一台节点挂载读写；多台节点上的训练进程同时读一个数据集，要 `ReadOnlyMany` 或 `ReadWriteMany`，这取决于后端支不支持。
- **删 PVC 后数据去留看 `reclaimPolicy`。**`Delete` 连后端的卷一起删，`Retain` 保留 PV 和数据，等管理员处理。

checkpoint 写入带宽、权重分发这些问题在[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)展开。

### 3. 小结

- `emptyDir` 跟着 Pod，`hostPath` 跟着节点，PVC 跟着存储后端。
- PVC 是申请，StorageClass 指定 CSI 驱动，驱动建出 PV 并绑定。
- 能否多节点同时挂载、删 PVC 后数据是否保留，看访问模式和 `reclaimPolicy`。

## 八、身份与权限：Namespace、ServiceAccount 与 RBAC

Namespace 给对象名字划范围、给配额划范围，但不隔离网络：不同命名空间的 Pod 默认可以互相访问，要隔离得另配 NetworkPolicy。

Pod 里的进程访问 API server 时，用的是 Pod 的 ServiceAccount。下面给一个监控脚本一个"只能读 `ai-basics` 里的 Pod"的身份：

```yaml title="pod-reader.yaml：身份、权限、绑定"
apiVersion: v1
kind: ServiceAccount
metadata:
  name: pod-reader
  namespace: ai-basics
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: read-pods
  namespace: ai-basics
rules:
- apiGroups: [""]
  resources: [pods]
  verbs: [get, list, watch]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: pod-reader-read-pods
  namespace: ai-basics
subjects:
- kind: ServiceAccount
  name: pod-reader
  namespace: ai-basics
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: read-pods
```

```bash title="检查这个身份能做什么"
kubectl auth can-i list pods -n ai-basics --as=system:serviceaccount:ai-basics:pod-reader
kubectl auth can-i delete pods -n ai-basics --as=system:serviceaccount:ai-basics:pod-reader
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Pod 里的进程经过 ServiceAccount、RoleBinding、Role 得到权限
flowchart LR
    P["<b>Pod</b><br/>• serviceAccountName: pod-reader"]
    SA["<b>ServiceAccount</b><br/>• pod-reader：身份"]
    RB["<b>RoleBinding</b><br/>• 把 Role 授予身份"]
    R["<b>Role</b><br/>• read-pods：能做哪些动作"]
    P --> SA
    RB --> SA
    RB --> R
```

**说明**：

- **Role 只写能做什么，不写给谁。**`rules` 里是 API 组、资源和动作；RoleBinding 把它授予一个或几个身份。
- **Role 限一个命名空间，ClusterRole 管全集群。**控制器要读所有命名空间的 Pod，就用 ClusterRole 加 ClusterRoleBinding。
- **先分清是哪个身份没权限。**用户 `kubectl apply` 被拒和 Pod 里的进程读不到 API 是两个身份；报错里的 `User "system:serviceaccount:…"` 说明是后者。

## 九、扩缩容：HPA、KEDA 与 Cluster Autoscaler

扩容分两层：先决定要几个 Pod，再看节点够不够放这些 Pod。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两层扩容：副本数由 HPA / KEDA 决定，节点数由 Cluster Autoscaler 决定
flowchart TB
    M["<b>指标</b><br/>• CPU 利用率、每秒请求数、队列长度"]
    H["<b>HPA / KEDA</b><br/>• 按指标改 Deployment 的 replicas"]
    D["<b>Deployment</b><br/>• 建出新的 Pod"]
    P{"现有节点放得下吗？"}
    RUN["<b>新 Pod 运行</b>"]
    CA["<b>Cluster Autoscaler</b><br/>• 看到 Pending 的 Pod<br/>• 扩一个能放下它的节点组"]
    M --> H --> D --> P
    P -->|"放得下"| RUN
    P -->|"Pending"| CA -->|"新节点加入"| RUN
```

| 组件 | 决定什么 | 读什么 | 不做什么 |
|---|---|---|---|
| HPA（Horizontal Pod Autoscaler，水平 Pod 扩缩器） | 副本数 | metrics API 里的资源、自定义或外部指标 | 不管节点；缩到 0 要用 v1.37 Beta 的 `HPAScaleToZero` 并配外部指标 |
| KEDA（Kubernetes Event-driven Autoscaling） | 副本数，可启停到 0 | 队列长度等外部事件源，转成 HPA 能读的指标 | 不管节点 |
| Cluster Autoscaler | 节点数 | 因资源不足而 Pending 的 Pod、空闲节点 | 不决定应用要几个副本；扩哪个节点组都放不下的 Pod，它也救不了 |

Table: 三个扩缩容组件的分工

推理服务按排队请求数扩容、GPU 节点扩容慢这些问题，在[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d.html)展开。

实验结束，确认没有往 `ai-basics` 放入其他对象后，运行 `kubectl delete namespace ai-basics`；第六章打过的节点标签和污点用 `kubectl label node <节点名> accelerator-` 和 `kubectl taint node <节点名> dedicated-` 去掉。

## 十、本文小结

- **对象与控制器**
  - 组件只和 API server 通信；对象分 metadata、spec、status。
  - 控制器反复比较期望与实际，补齐差额，写回 status。
- **Pod**
  - 一台节点上共享网络和卷的一组容器；状态分 phase、conditions、容器状态。
  - 生命周期：写入 → 绑定节点 → 建沙箱和容器 → probe 通过后 Ready。
- **工作负载**
  - Deployment → ReplicaSet → Pod；Job 跑完结束，Indexed Job 带编号；StatefulSet 固定身份；DaemonSet 每节点一个。
- **Service**
  - selector 选 Pod，EndpointSlice 记录 ready 的后端；Headless Service 给每个 Pod 一个 DNS 名字。
- **调度**
  - 按 requests 和单台节点的剩余量装箱；标签、污点与容忍决定资格；配额在创建时检查。
- **存储、权限、扩缩容**
  - `emptyDir` 跟 Pod、`hostPath` 跟节点、PVC 跟后端；ServiceAccount + RBAC 授权；HPA / KEDA 管副本，Cluster Autoscaler 管节点。

## 十一、自测

1. 用户改了 Deployment 的镜像，`metadata.generation` 已经变成 5，`status.observedGeneration` 还是 4，说明什么？

   <details markdown="1"><summary>答案</summary>

   Deployment Controller 还没处理最新这一版 spec：此时 status 里的副本数、conditions 描述的仍是上一版。

   </details>

2. 容器里的 HTTP 已能返回 200，`Ready` 仍为 False。哪个字段决定示例的 Service 是否把流量给它？

   <details markdown="1"><summary>答案</summary>

   readinessProbe 的结果：它没通过，Pod 的 `Ready` 为 False，EndpointSlice 里这个地址的 `ready` 也为 false，Service 不转发。`web` 里要等 `/tmp/ready` 出现。

   </details>

3. 一个 Pod 是 Pending，`PodScheduled` 为 True，容器状态是 `waiting: ContainerCreating`。问题出在调度器还是节点上？

   <details markdown="1"><summary>答案</summary>

   节点上：`PodScheduled` 为 True 说明已经绑定了节点，调度器的工作结束了；卡在 kubelet 建沙箱、挂卷或建容器的某一步。

   </details>

4. Job 有两个 completion index，集群只放得下一个 Pod。是不是要到容器里查 rank 配置？

   <details markdown="1"><summary>答案</summary>

   不是。先看 Pending 的那个 Pod 的调度事件和节点的剩余请求量；Indexed Job 只负责编号，调度器逐个放置 Pod，不为整个 Job 同时预留位置。

   </details>

5. 两台节点各剩 4 张 GPU，一个要 8 张 GPU 的 Pod 能调度上去吗？

   <details markdown="1"><summary>答案</summary>

   不能。一个 Pod 只能放在一台节点上，调度器按单台节点的剩余量判断，不把两台的剩余量相加。

   </details>

6. checkpoint 存在 `emptyDir`，容器重启和 Pod 被替换有何区别？

   <details markdown="1"><summary>答案</summary>

   容器重启仍在同一个 Pod 里，`emptyDir` 还在，能读到；Pod 被替换后新 Pod 有新的 `emptyDir`，数据没了。要跨 Pod 保留，用 PVC 或外部存储。

   </details>

[^q0]: `kubectl apply` 把对象写进 API server（存在 etcd）；Deployment Controller 建 ReplicaSet，ReplicaSet Controller 按模板建 Pod；调度器给 Pod 选节点并写入 `spec.nodeName`；那台节点的 kubelet 看到后让 containerd 建沙箱和容器，再把状态写回 Pod。每一步都是一个组件 watch 对象、做决定、写回对象。详见[第二章](#二对象与控制器kubernetes-怎样工作)和[第三章](#三pod最小的运行单位)。
[^q1]: Running 只说明容器已创建且在运行。Service 只把流量给 `Ready` 的 Pod，`Ready` 要求所有容器的 readinessProbe 通过；EndpointSlice 里该地址的 `ready` 跟随它变化。详见[第三章](#三pod最小的运行单位)和[第五章](#五service给一组-pod-一个稳定地址)。
[^q2]: Indexed Job 只给每个 Pod 一个编号，Job Controller 按 `parallelism` 一次建出这些 Pod；调度器逐个给 Pod 选节点，不为整个 Job 同时预留位置，放不下的那个就 Pending。详见[第四章](#四工作负载谁来创建和替换-pod)和[第六章](#六调度pod-放到哪台节点)。
[^q3]: 看卷的类型：`emptyDir` 随 Pod 消失；`hostPath` 只在新 Pod 落到同一台节点时读得到；PVC 可以被新 Pod 重新挂上，但还要满足访问模式，删 PVC 后数据是否保留看 `reclaimPolicy`。详见[第七章](#七存储换一个-pod数据还在不在)。
