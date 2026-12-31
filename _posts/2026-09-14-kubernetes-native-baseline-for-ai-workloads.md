---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（00-1）：读本系列需要的 Kubernetes 最小集"
subtitle: "Kubernetes for AI Workloads: Objects, Pods, Workloads, Services, Scheduling, Storage and Configuration"
tags: [Kubernetes, AI-Infra]
catalog: true
date: 2026-09-14
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Kubernetes v1.38.0、Multus v4.3.2 发布于本文日期之后。

本系列后面讲的 Kueue、Volcano、HAMi、KServe，都是在 Kubernetes 的几样原生概念上加东西：对象与控制器、Pod、工作负载、Pod 网络、Service、调度、存储、配置与密钥和权限。本文把这几样逐个讲清楚，每个概念配一张图和一个能在普通集群里跑的例子。已熟悉 Kubernetes 概念、扩展机制和日常配置排障的读者，可以跳过本文和后面两篇 Kubernetes 文章，直接从[《引擎的需求清单与资源层的整体架构》](/engine-requirements-and-resource-layer-architecture.html)读起。

> **Kubernetes 怎样把一份 YAML 变成节点上运行的进程？[^q0] 两台节点上的 Pod，怎样直接用对方的 IP 通信？[^q1] Pod 在跑，为什么不接流量？[^q2] 两个有编号的 Pod 为什么不一定同时启动？[^q3] 换一个 Pod，原来的数据还在吗？[^q4] 改了 ConfigMap，容器里为什么还是旧值？[^q5]**

示例使用 Kubernetes v1.38.0 的稳定 API。需要一个能运行普通 Linux 容器的集群，以及创建 Namespace（命名空间）、Deployment、Service、Job 和 PVC 的权限；不需要 GPU，也不需要集群额外安装网关或扩容组件。有几个例子对集群另有要求：

- 默认的 StorageClass：`kv`（第四章）和 `ckpt`（第八章）的 PVC 靠它建卷，没有时 PVC 一直 Pending。kubeadm 装好的集群不自带。
- 执行 NetworkPolicy 的网络插件：第五章的 `web-policy.yaml` 要它才生效，flannel 不执行。
- 两台能放业务 Pod 的工作节点：`node-probe`（第四章）和跨节点通信（第五章）要用到。

## 一、总览

本文按概念之间的依赖排序：先讲所有对象共有的结构和让对象生效的控制器，再讲最小的运行单位 Pod；然后是管理 Pod 的工作负载、Pod 的 IP 从哪来和包怎样走、给 Pod 引流量的 Service、决定 Pod 放在哪台节点的调度、Pod 用的存储、Pod 读的配置与密钥；最后是身份权限和扩缩容。少数要提前用到的概念（如第四章用到的节点标签和污点），用到时给出讲它的章节。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先讲对象、控制器和 Pod，再讲围绕 Pod 的六样原生机制，最后是权限和扩缩容
flowchart TB
    subgraph GA["基础：对象与 Pod（第二、三章）"]
        direction TB
        C2["<b>对象与控制器（第二章）</b><br/>• 控制面与节点上的组件<br/>• metadata、spec、status<br/>• 调和：把实际推向期望"]
        C3["<b>Pod（第三章）</b><br/>• 共享网络和卷的一组容器<br/>• phase、conditions、三种 probe"]
        C2 -->|"控制器最后建出来的是 Pod"| C3
    end
    subgraph GB["围绕 Pod 的六样机制（第四至九章）"]
        direction TB
        C4["<b>工作负载（第四章）</b><br/>• Deployment、Job、StatefulSet、DaemonSet<br/>• 谁来建 Pod，什么时候补"]
        C5["<b>Pod 网络（第五章）</b><br/>• 每个 Pod 一个 IP，不做 NAT<br/>• CNI、veth、跨节点的一个包"]
        C6["<b>Service（第六章）</b><br/>• EndpointSlice 与 DNS<br/>• Headless Service 让 ranks 互相找到"]
        C7["<b>调度（第七章）</b><br/>• requests 与 allocatable<br/>• 污点与容忍、抢占、ResourceQuota"]
        C8["<b>存储（第八章）</b><br/>• emptyDir、hostPath<br/>• PVC、PV、StorageClass、CSI"]
        C9["<b>配置与密钥（第九章）</b><br/>• ConfigMap、Secret 作环境变量或卷<br/>• 改了之后何时生效，Secret 不等于加密"]
        C4 -->|"副本建出来，各有一个 IP"| C5
        C5 -->|"Pod IP 会变，要一个稳定入口"| C6
        C6 -->|"Pod 放到哪台节点"| C7
        C7 -->|"换了节点，数据还在不在"| C8
        C8 -->|"卷之外，配置和密钥也要进 Pod"| C9
    end
    subgraph GC["权限与扩缩容（第十、十一章）"]
        direction TB
        C10["<b>身份与权限（第十章）</b><br/>• Namespace 划范围<br/>• ServiceAccount + RBAC"]
        C11["<b>扩缩容（第十一章）</b><br/>• HPA、KEDA 管副本数<br/>• Cluster Autoscaler、Karpenter 管节点数"]
        C10 -->|"副本数和节点数按负载自动增减"| C11
    end
    C3 -->|"直接建的 Pod 没了不会补"| C4
    C9 -->|"谁能读 Secret、谁能访问 API server"| C10
    classDef base fill:#e3f2fd,stroke:#1565c0;
    classDef pod fill:#e8f5e9,stroke:#2e7d32;
    classDef ops fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 base;
    class C4,C5,C6,C7,C8,C9 pod;
    class C10,C11 ops;
```

**说明**：

- **基础 ① 对象与控制器**：组件只和 API server 通信，对象分 metadata、spec、status，控制器反复把实际推向期望（[第二章](#二对象与控制器kubernetes-怎样工作)）。
- **基础 ② Pod**：一台节点上共享网络和卷的一组容器，状态分 phase、conditions、容器状态，probe 决定它什么时候 Ready（[第三章](#三pod最小的运行单位)）。
- **围绕 Pod ① 工作负载**：直接建的 Pod 没了就没了，四种工作负载控制器按各自的规则建 Pod、补 Pod（[第四章](#四工作负载谁来创建和替换-pod)）。
- **围绕 Pod ② Pod 网络**：每个 Pod 一个 IP，建沙箱时 CNI 插件建 veth、分地址，跨节点靠 overlay 或直接路由（[第五章](#五pod-网络每个-pod-一个-ip)）。
- **围绕 Pod ③ Service**：Pod 会被替换、IP 会变，Service 用 selector 选 Pod、给一组 Pod 一个稳定地址；Headless Service 给每个 Pod 一个 DNS 名字（[第六章](#六service给一组-pod-一个稳定地址)）。
- **围绕 Pod ④ 调度**：按 requests 和节点剩余量装箱，标签、污点与容忍决定资格，配额在创建时检查（[第七章](#七调度pod-放到哪台节点)）。
- **围绕 Pod ⑤ 存储**：`emptyDir` 跟 Pod、`hostPath` 跟节点、PVC 跟后端，决定换一个 Pod 后数据还在不在（[第八章](#八存储换一个-pod数据还在不在)）。
- **围绕 Pod ⑥ 配置与密钥**：ConfigMap 和 Secret 作环境变量或卷注入，环境变量只在建容器时取一次、卷原地更新；Secret 只是 base64，能在命名空间里建 Pod 的人就能读到（[第九章](#九配置与密钥configmap-与-secret)）。
- **权限与扩缩容 ① 身份与权限**：Namespace 划名字和配额的范围，Pod 里的进程用 ServiceAccount 的身份访问 API server，RBAC 给它授权（[第十章](#十身份与权限namespaceserviceaccount-与-rbac)）。
- **权限与扩缩容 ② 扩缩容**：HPA、KEDA 决定要几个 Pod，Cluster Autoscaler 和 Karpenter 在节点放不下时加节点（[第十一章](#十一扩缩容副本数与节点数)）。

| 章 | 概念 | 例子 |
|---|---|---|
| 二 | 控制面与节点组件<br/>对象的 metadata / spec / status<br/>控制器的调和 | `web` Deployment：删掉 Pod 后自动补回 |
| 三 | Pod 的组成<br/>phase、conditions、容器状态<br/>三种 probe、重启与终止 | 两个容器共享网络和目录<br/>`web` Pod 从创建到 Ready |
| 四 | Deployment 与 ReplicaSet<br/>Job 与 Indexed Job<br/>StatefulSet<br/>DaemonSet | `web` 的三层对象<br/>两个编号的 `ranks` Job<br/>各带一个卷的 `kv`<br/>每台 GPU 节点一个的 `node-probe` |
| 五 | 网络模型与三类地址的关系<br/>CNI、veth、网桥与路由<br/>overlay 与直接路由<br/>NetworkPolicy、第二张网卡 | `web` Pod 拿到 IP 的过程<br/>跨节点的一个包 |
| 六 | Service、EndpointSlice、DNS<br/>Headless Service<br/>Ingress、Gateway API | `web` 的稳定地址<br/>`ranks` 互相找到对方 |
| 七 | requests / limits 与 allocatable<br/>nodeSelector、亲和性、污点<br/>优先级与抢占、ResourceQuota | 只让带容忍的 Pod 上 GPU 节点 |
| 八 | emptyDir、hostPath<br/>PVC、PV、StorageClass、CSI | checkpoint 卷 |
| 九 | ConfigMap、Secret 的两种注入方式<br/>更新语义：环境变量、卷、subPath<br/>Secret 存在哪、谁能读 | `trainer` 的 `train-config`<br/>`hf-token` |
| 十 | Namespace、ServiceAccount、RBAC<br/>令牌怎样变成权限 | 一个只能读 Pod 的身份 |
| 十一 | HPA、KEDA<br/>Cluster Autoscaler、Karpenter | 按排队请求数算副本数 |
| 十二 | 本文小结 | — |
| 十三 | 自测 | 10 道题 |

Table: 本文的章节安排

## 二、对象与控制器：Kubernetes 怎样工作

### 1. 控制面与节点上的组件

一个 Kubernetes 集群分两部分：控制面保存"想要什么"并做决定，节点负责把容器真正跑起来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Kubernetes 的组件，以及它们经 kube-apiserver 的通信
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

- **组件之间靠对象协作，不直接下命令。**控制器、调度器、kubelet 都只和 API server 打交道：用 watch 订阅对象的变化，把决定写回对象。调度器不会通知 kubelet "去建这个 Pod"，它只把节点名写进 Pod；kubelet 看到写着自己名字的 Pod，自己接手。
- **etcd 里的对象是唯一的事实。**组件重启后，从 API server 重新读一遍对象就能接着干，自己不保存要紧的状态。
- **蓝色是控制面，绿色在每台节点上。**kubelet 每台节点一个，它不是 Pod，是节点上的系统进程；containerd 也是。

这些组件实际跑在哪台机器上（运行视图）。以 kubeadm 部署的一个三节点集群为例，本文后面的例子都跑在这个集群上：

![Kubernetes 组件的运行视图：以 kubeadm 部署的三节点集群为例](/img/in-post/kubernetes-native-baseline-components-runtime.svg)

**说明**：

- **控制面也是跑在节点上的 Pod。**kubeadm 把 kube-apiserver、etcd、kube-scheduler、kube-controller-manager 的清单放在 `cp-1` 的 `/etc/kubernetes/manifests/` 里，kubelet 直接按这些文件起 Pod，不经过调度器，这种 Pod 叫静态 Pod。`cp-1` 带污点，业务 Pod 不会被调度上来（污点见第七章）。生产集群一般有 3 台控制面节点，etcd 也是 3 份。托管集群（EKS、GKE 等）把控制面藏在云厂商那边，用户只看到工作节点。
- **kubelet 和 containerd 不是 Pod。**它们是 systemd 管的系统进程，每台节点（包括 `cp-1`）都有：Pod 要靠它们才能跑起来，它们自己不能是 Pod。
- **每台节点一份的组件用 DaemonSet 部署。**kube-proxy 和网络插件 flannel 每台节点一个 Pod（第四章、第五章）。集群 DNS（CoreDNS）是普通的 Deployment，这里两个副本分在 `node-1`、`node-2` 上。
- **watch 和写对象的连接都指向 `cp-1` 的 6443 端口。**节点上的 kubelet、kube-proxy、flannel 都经 HTTPS 连 kube-apiserver；节点之间、节点和 etcd 之间没有控制连接。
- **`logs`、`exec`、`port-forward` 反过来走 kubelet 的 10250 端口。**这几个命令要的数据在节点上，不在对象里：kubectl 仍然只连 6443，由 kube-apiserver 去连那台节点上 kubelet 的 10250。防火墙只放行 6443 时，`kubectl get` 正常，`kubectl logs` 和 `kubectl exec` 会失败。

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

`---` 是 YAML 的文档分隔符，隔开的每一段是一个独立的对象，这个文件里有 Namespace、Deployment、Service 三个。`kubectl apply -f web.yaml` 按顺序逐个创建，先建出命名空间 `ai-basics`，后面两个对象才放得进去；`kubectl delete -f web.yaml` 把三个一起删。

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
- **`generation` 是 spec 的版本号。**每改一次 `spec`，`metadata.generation` 加 1；只改 `status` 或 `labels` 不加。控制器处理完这一版，把 `status.observedGeneration` 写成同一个数。两者不等，说明控制器还没看到最新的 spec。
- **`resourceVersion` 是整个对象的版本号。**对象每被写一次（包括控制器写 `status`）都会变，值来自 etcd。API server 用它做乐观锁：带着旧 `resourceVersion` 的更新会被拒绝，提示对象已被别人改过；watch 断线后也从这个值接着收变化。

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

- **只看全貌，不看事件。**控制器不关心"刚才发生了什么"，每次都重新比较期望和实际。漏掉一个事件也没关系，下一次调和会补上。控制器内部的缓存和队列见[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)。
- **控制器之间靠对象接力。**Deployment Controller 只建 ReplicaSet，ReplicaSet Controller 再建 Pod，调度器给 Pod 选节点，kubelet 建容器。每一级只管自己那种对象，第四章画出这条链。
- **`status.conditions` 是给人看的结论。**每个 condition 有 `type`、`status`（True / False / Unknown）、`reason` 和 `message`。排查时先读 conditions，再看事件（`kubectl describe`）。
- **finalizer 让删除等一等。**对象带着 finalizer 被删时，API server 只给它打上 `deletionTimestamp`，对象进入 `Terminating`；负责清理的控制器做完清理、去掉自己的 finalizer，对象才真正消失。对象一直 `Terminating` 时，先找到负责清理的控制器，不要直接删掉 finalizer。

### 4. 小结

- 控制面组件只和 API server 通信，对象存在 etcd 里。
- 每个对象分 metadata、spec、status：用户写 spec，控制器写 status。
- 控制器反复比较期望与实际，按模板补齐差额；一种对象由一个控制器负责。

## 三、Pod：最小的运行单位

### 1. Pod 里有什么

#### 1.1 一组共享网络和卷的容器

Pod 是一组一起调度、一起运行在同一台节点上的容器。它们共享一个网络命名空间（同一个 IP，互相用 `localhost` 访问）和 Pod 级别声明的卷。

| 从外到内 | 是什么 | 谁建 | 几对几 | 在下面的 `pair` 里 |
|---|---|---|---|---|
| Pod | API 里的一个对象，也是调度的单位：描述一组容器和它们共用的卷 | 用户或工作负载控制器写进 API server | 一个 Pod 只在一台节点上 | Pod `pair`，`kubectl get pod pair` 读到的就是它 |
| 沙箱 | Pod 在节点上的隔离环境，持有容器共用的命名空间 | kubelet 看到 Pod 绑到本节点后，经 CRI 让容器运行时建 | 一个 Pod 同一时刻一个沙箱 | containerd 配 runc 时是一个 pause 容器 |
| 容器 | 隔离开的运行环境，有自己的根文件系统 | 容器运行时在沙箱里建 | 一个沙箱里一个或多个容器 | `writer`、`reader` |
| 进程 | 真正在跑的程序 | 容器运行时按 `command` 启动主进程 | 一个容器一个主进程，主进程可以再派生子进程；主进程退出，容器就结束 | `writer` 的主进程是 `sh`，`reader` 的是 `httpd`，pause 容器的是 `/pause` |

Table: Pod、沙箱、容器与进程

Pod 是写在 API 里的对象；沙箱、容器和进程是节点上真实存在的东西，kubelet 按 Pod 的 `spec` 依次把它们建出来。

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

#### 1.2 沙箱：先建好共用的环境，再放容器

![Pod pair 的组成：Pod 级 cgroup、一个沙箱、两个容器及其进程、一个共享卷](/img/in-post/kubernetes-native-baseline-pod-anatomy.svg)

**说明**：

- **沙箱先于容器。**沙箱（PodSandbox）是 kubelet 和容器运行时之间的接口 CRI 里的概念：Pod 级别的隔离环境，持有容器共用的命名空间和 IP。kubelet 先调 `RunPodSandbox` 让运行时建沙箱，再把各个容器放进去。所以 Pod 的 IP 属于整个 Pod，不属于某个容器。
- **沙箱具体是什么，由运行时决定。**containerd 配 runc 时，沙箱是一个 pause 容器（[containerd v2.4.4 默认的镜像](https://github.com/containerd/containerd/blob/v2.4.4/internal/cri/config/config.go)是 `registry.k8s.io/pause:3.10.2`），它的进程 `/pause` 一直睡着，占住网络、IPC、UTS 三个命名空间和 Pod 自己的 `/dev/shm`，业务容器重启时这些都不变。Kata Containers 这类运行时把沙箱做成一台轻量虚拟机。runc 下各部分归谁见本节最后的提示块。
- **资源上限分两层。**kubelet 先为 Pod 建一个 cgroup，沙箱和容器的 cgroup 都放在它下面。每个容器的 `limits` 管它自己；每个容器都写了 `limits` 时，加起来就是 Pod 这一层的上限。
- **每个容器有自己的文件系统。**只有挂了同一个卷的目录才共享；`writer` 的 `/tmp` 和 `reader` 的 `/tmp` 互不相干。
- **一个 Pod 只在一台节点上。**一个训练作业有 4 个节点，就至少要 4 个 Pod；一个 Pod 不能横跨两台机器。

> [!NOTE] runc 下命名空间和 cgroup 归谁
>
> runc 下，沙箱是 pause 进程加它占住的命名空间，不含 cgroup。命名空间和 cgroup 是每个容器都用的底层机制，沙箱只是其中让容器共用的那一部分：
>
> | 部分 | 谁建 | 归谁 |
> |---|---|---|
> | 网络命名空间 | containerd 在启动 pause 之前先建好，挂在 `/var/run/netns/` 下；CNI 插件给它配网卡和 IP，pause 再加入 | 沙箱，所有容器共用：同一个 IP 和一套端口 |
> | IPC、UTS 命名空间 | pause 启动时建 | 沙箱，所有容器共用：共享内存、同一个主机名 |
> | PID、mount 命名空间 | 每个容器启动时建 | 各容器自己的；Pod 设 `shareProcessNamespace: true` 时 PID 命名空间才共用 |
> | cgroup | Pod 级 cgroup 由 kubelet 建；pause 和每个业务容器在它下面各有一个子 cgroup | 不属于沙箱 |
>
> Table: runc 下 Pod 的命名空间和 cgroup 各归谁
>
> 源码见 containerd v2.4.4 的 [`sandbox_run.go`](https://github.com/containerd/containerd/blob/v2.4.4/internal/cri/server/sandbox_run.go)（先建网络命名空间再调 CNI）、[`podsandbox/sandbox_run_linux.go`](https://github.com/containerd/containerd/blob/v2.4.4/internal/cri/server/podsandbox/sandbox_run_linux.go)（pause 的 cgroup 放在 kubelet 传来的 Pod 级 cgroup 下）和 [`WithPodNamespaces`](https://github.com/containerd/containerd/blob/v2.4.4/internal/cri/opts/spec_opts.go)（业务容器加入 pause 的网络、IPC、UTS 命名空间）。

Pod 的 IP 从哪里来，见[五、Pod 网络](#五pod-网络每个-pod-一个-ip)。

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
    P --> R
    R --> S
    R --> F
    P --> F
    classDef ok fill:#e6f4ea,stroke:#2e7d32;
    classDef bad fill:#fdecea,stroke:#c62828;
    class S ok;
    class F bad;
```

| 层 | 字段 | 取值 | 谁写 |
|---|---|---|---|
| phase | `status.phase` | Pending、Running、Succeeded、Failed | kubelet（还没节点时由 API server 设为 Pending） |
| conditions | `status.conditions[]` | `PodScheduled`<br/>`PodReadyToStartContainers`<br/>`Initialized`<br/>`ContainersReady`<br/>`Ready` | `PodScheduled` 由调度器写<br/>其余由 kubelet 写 |
| 容器状态 | `status.containerStatuses[].state` | `waiting`（带 reason，如 `ContainerCreating`、`ImagePullBackOff`、`CrashLoopBackOff`）<br/>`running`<br/>`terminated`（带退出码） | kubelet |

Table: Pod 状态的三层

**说明**：

- **phase 很粗。**"还没选到节点"和"镜像拉了十分钟"都是 Pending，要看 `PodScheduled` 和容器的 `waiting.reason` 才分得开。
- **Running 不等于能接流量。**能不能接流量看 `Ready`，它要求所有容器都通过 readiness probe（`ContainersReady`）。
- **`STATUS` 列显示的往往是容器的 reason。**看到 `ContainerCreating`、`CrashLoopBackOff`，它们都不是 phase。
- **节点失联时 phase 不变。**kubelet 连不上 API server，没有人更新 phase，它停在 Running；节点控制器把 `Ready` 改成 False。默认约 6 分钟后（50 秒判定失联，再加 300 秒容忍）Pod 被删除，`STATUS` 显示 `Terminating`，要等节点恢复或人工处理才消失。API 里还留着 `Unknown` 这个 phase 值，但早已弃用，不会再出现。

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
- **⑤ 就绪**：5 秒后 readinessProbe 成功，`ContainersReady` 和 `Ready` 变为 True。EndpointSlice 把这个地址标成 ready，Service 开始转发流量（第六章）。

后面讲调度器的文章说"Pod 还没绑定"，指的就是停在 ① 和 ② 之间；Kueue 让 Job、`TrainJob` 这类能挂起的作业排队时，Pod 根本还没走到 ①；它管单独的 Pod 时，Pod 已经建出来，带着调度门停在 ① 和 ② 之间。

### 5. 重启与终止

**重启**：`spec.restartPolicy` 管容器退出后要不要在原地重启：`Always`（Deployment 的 Pod 只能用它）、`OnFailure`、`Never`。重启发生在同一个 Pod 里，节点、IP 和 `emptyDir` 都不变；连续崩溃时重启间隔按指数退避，`STATUS` 显示 `CrashLoopBackOff`。

**终止**：删除 Pod 时，kubelet 先执行 `preStop` 钩子（如果有），再给容器发 SIGTERM，到时间还没退出就发 SIGKILL。宽限期 `terminationGracePeriodSeconds`（默认 30 秒）从开始终止算起，`preStop` 用掉的时间也算在内：`preStop` 跑了 20 秒，SIGTERM 之后就只剩 10 秒。与此同时，这个 Pod 从 EndpointSlice 里被标成正在终止，Service 不再给它新流量。训练进程要在 SIGTERM 后保存 checkpoint，就要把宽限期设得比 `preStop` 加保存的时间长。

### 6. 小结

- Pod 是一台节点上共享网络和卷的一组容器，沙箱先于容器建出来。
- 状态分 phase、conditions、容器状态三层；Running 不等于 Ready。
- startupProbe 给慢启动留时间，readinessProbe 决定接不接流量，livenessProbe 决定重不重启。
- 一个 Pod 依次经过：写入 API server → 调度器绑定节点 → kubelet 建沙箱和容器 → probe 通过后就绪。

## 四、工作负载：谁来创建和替换 Pod

直接建的 Pod 被删了、节点挂了，就没了。实际使用时由工作负载控制器按模板建 Pod，并在 Pod 消失时补上。

![四种工作负载与 Pod 的关系：对象只是模板加规则，控制器按规则建出 Pod](/img/in-post/kubernetes-native-baseline-workloads.svg)

**说明**：

- **工作负载对象自己不运行。**Deployment、Job、StatefulSet、DaemonSet 都只是存在 etcd 里的一份 Pod 模板（`spec.template`）加一条规则：要几个、什么时候补、什么时候算完。
- **调度和运行的单位始终是 Pod。**控制器按规则建出 Pod 之后，调度器给每个 Pod 选节点，kubelet 运行它；这两者不知道 Pod 是被哪种工作负载建出来的，只在 Pod 的 `ownerReferences` 里留着指回上层对象的记录。
- **四种工作负载的区别全在控制器的规则里**：副本可不可以互换、退出后补不补、要不要固定名字和卷、每台节点几个。下面四节分别展开。
- **扩展组件也能定义工作负载。**用 CRD 定义一种新对象，再跑一个控制器按它建出下层对象，如 JobSet 建 Job、Kubeflow Trainer 的 `TrainJob` 建 JobSet，最后落下来的仍是 Pod。CRD 不一定是工作负载：Kueue 的 `ClusterQueue` 只描述一个队列的配额，不建任何 Pod。CRD 和控制器怎样配合，见[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)。

### 1. Deployment 与 ReplicaSet：长期运行的副本

`web.yaml` 只写了一个 Deployment，集群里却有三层对象：

![web 的三层对象：Deployment、ReplicaSet、Pod 之间靠 ownerReferences 和标签相连](/img/in-post/kubernetes-native-baseline-ownership.svg)

**说明**：

- **ReplicaSet 管数量，Deployment 管版本。**ReplicaSet Controller 只保证带某组标签的 Pod 有 `replicas` 个。Deployment 每出现一个新的 Pod 模板，就建一个新的 ReplicaSet，名字后缀 `pod-template-hash` 是模板的哈希。
- **向上靠 `ownerReferences`，向下靠标签。**Pod 的 `ownerReferences` 指向 ReplicaSet，ReplicaSet 的指向 Deployment；删除 Deployment 时，垃圾回收按这条链把 ReplicaSet 和 Pod 一起删掉。控制器找"属于自己的 Pod"，用的是 selector 加 `ownerReferences`。
- **滚动更新是两个 ReplicaSet 此消彼长。**改了镜像后，Deployment Controller 建新 ReplicaSet 并逐步调大它的 `replicas`，同时调小旧的；默认最多多出 25%、最多少掉 25% 的副本（`maxSurge` / `maxUnavailable`）。

### 2. Job 与 Indexed Job：跑完就结束的任务

Deployment 的 Pod 退出后会被拉起来；训练、数据处理这类任务要的是"跑完、成功了就结束"，用 Job。Job 自己不运行、也不被调度：Job Controller 按 `spec.template` 建出 Pod，调度器给这些 Pod 选节点，kubelet 运行它们。把下面的清单保存为 `ranks.yaml`。同样的容器跑两次，每次打印一个编号。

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

```bash title="看 Job 建出的 Pod、每个编号的日志与完成状态"
kubectl apply -f ranks.yaml
kubectl -n ai-basics get pods -l batch.kubernetes.io/job-name=ranks -o wide
kubectl -n ai-basics wait --for=condition=Complete job/ranks --timeout=120s
kubectl -n ai-basics logs -l batch.kubernetes.io/job-name=ranks --prefix
kubectl -n ai-basics get job ranks -o jsonpath='{.status.completedIndexes}'
```

| 字段 | 含义 | `ranks` 里的值 |
|---|---|---|
| `completions` | 一共要成功几次 | 2 |
| `parallelism` | 同时最多跑几个 Pod | 2 |
| `backoffLimit` | 所有编号加起来允许失败几次，超过就整个 Job 失败 | 2 |
| `completionMode: Indexed` | 每个 Pod 带一个编号 0 … completions−1 | 编号 0、1 |
| `restartPolicy` | 失败后在原 Pod 里重启，还是建新 Pod | `Never`：建新 Pod |

Table: Job 的主要字段

`ranks` 只有两层对象。下图是编号 1 失败过一次之后的样子：

![ranks 的两层对象：Job 直接建 Pod，之间靠 ownerReferences 和标签相连](/img/in-post/kubernetes-native-baseline-job-ownership.svg)

**说明**：

- **Job 直接建 Pod，中间没有 ReplicaSet。**Deployment 要 ReplicaSet 那一层，是为了滚动更新时新旧两版并存；Job 不做滚动更新，`spec.template` 提交后基本不能改，要换镜像就删了重建。第一条命令列出的 `ranks-0-…`、`ranks-1-…` 和 `web` 的 Pod 没有区别：`ownerReferences` 指向 Job，`NODE` 列是调度器逐个选的节点。
- **标签和 selector 由 API server 补上。**`ranks.yaml` 里没写 selector；提交时 API server 给模板加上 `batch.kubernetes.io/job-name` 和 `batch.kubernetes.io/controller-uid` 两个标签，selector 按 `controller-uid` 选。Indexed Job 的 Pod 另带标签 `batch.kubernetes.io/job-completion-index`。
- **编号从哪来。**[Indexed Job](https://github.com/kubernetes/kubernetes/blob/v1.38.0/staging/src/k8s.io/api/batch/v1/types.go) 的每个 Pod 带注解 `batch.kubernetes.io/job-completion-index`，容器里是环境变量 `JOB_COMPLETION_INDEX`，Pod 名形如 `ranks-0-xxxxx`。分布式训练用它当 rank。
- **Job Controller 按编号记账。**`status.completedIndexes` 里是成功过的编号，这里应为 `0,1`。某个编号失败了，只为这个编号重建 Pod，其余编号的 Pod 照常跑；所以同一编号可能先后有几个 Pod，甚至短暂同时存在两个，写外部结果要防重复。
- **失败次数默认合在一起算。**所有编号的失败加起来超过 `backoffLimit`，整个 Job 判失败，还在跑的 Pod 也被删掉。想让每个编号各算各的，改写 `backoffLimitPerIndex`：一个编号用完次数，只有这个编号算失败，其余编号照跑。
- **`parallelism: 2` 不是预留两个位置。**Job Controller 一次建出两个 Pod，但调度器逐个给 Pod 选节点。集群只放得下一个时，`ranks-0` 先跑起来，`ranks-1` 一直 Pending。对一个两进程的分布式训练，先起来的那个会一直等对方。要两个一起上，需要成组调度，见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。

### 3. StatefulSet：名字和卷固定的副本

Deployment 的副本可以互换：哪个 Pod 没了，补一个新名字的就行。有些服务每个副本有自己的数据，换一个 Pod 也要接着用原来那份，比如存储、消息队列、向量数据库。这时用 StatefulSet。把下面的清单保存为 `kv.yaml`：

```yaml title="kv.yaml：两个副本，各带一个卷"
apiVersion: v1
kind: Service
metadata:
  name: kv
  namespace: ai-basics
spec:
  clusterIP: None          # headless：只给每个 Pod 一个 DNS 名
  selector: {app: kv}
---
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: kv
  namespace: ai-basics
spec:
  serviceName: kv
  replicas: 2
  selector:
    matchLabels: {app: kv}
  template:
    metadata:
      labels: {app: kv}
    spec:
      containers:
      - name: kv
        image: busybox:1.37.0
        command: [sh, -c, 'echo "$(hostname) $(date)" >> /data/boot.log; exec sleep 3600']
        volumeMounts: [{name: data, mountPath: /data}]
        resources:
          requests: {cpu: 50m, memory: 16Mi}
  volumeClaimTemplates:
  - metadata:
      name: data
    spec:
      accessModes: [ReadWriteOnce]
      resources:
        requests: {storage: 1Gi}
```

```bash title="看序号、PVC，删掉 kv-0 后再看"
kubectl apply -f kv.yaml
kubectl -n ai-basics get pods -l app=kv -o wide
kubectl -n ai-basics get pvc
kubectl -n ai-basics delete pod kv-0
kubectl -n ai-basics wait --for=condition=Ready pod/kv-0 --timeout=120s
kubectl -n ai-basics exec kv-0 -- cat /data/boot.log
```

| 字段 | 含义 | `kv` 里的值 |
|---|---|---|
| `serviceName` | 用哪个 headless Service 给 Pod 起 DNS 名 | `kv`：`kv-0.kv`、`kv-1.kv` |
| `replicas` | 几个副本，序号 0 … replicas−1 | 2 |
| `volumeClaimTemplates` | 每个副本按这个模板建一个 PVC，名字是 `<模板名>-<Pod 名>` | `data-kv-0`、`data-kv-1` |
| `podManagementPolicy` | `OrderedReady`（默认）：按序号逐个建，前一个 Ready 才建下一个；`Parallel`：一起建 | 默认 |

Table: StatefulSet 的主要字段

![StatefulSet kv：序号固定的 Pod，各带一个 PVC](/img/in-post/kubernetes-native-baseline-statefulset.svg)

**说明**：

- **名字和卷跟着序号走。**`kv-0` 被删后，StatefulSet Controller 用同一个名字重建，挂回同一个 PVC `data-kv-0`。所以最后一条命令读到两行，主机名都是 `kv-0`：一行是第一次启动写的，一行是重建后写的。Deployment 的 Pod 被替换后，名字是新的，`emptyDir` 里的东西也没了。
- **按序号逐个建、倒序删。**默认 `kv-0` Ready 之后才建 `kv-1`；缩容从序号最大的开始删。
- **PVC 不随 Pod 删除。**删 Pod、缩容、甚至删掉 StatefulSet，PVC 默认都留着，数据不丢；确实不要了，要自己删 PVC。这个例子要求集群有默认的 StorageClass，PVC 怎样变成一块真的盘，见[八、存储](#八存储换一个-pod数据还在不在)。
- **不记录"完成"。**StatefulSet 维持的是长期运行的副本，序号是身份，不是任务编号；跑完就结束的分片任务仍用 Indexed Job。
- **在 AI 平台里。**多机推理用的 LeaderWorkerSet 是在 StatefulSet 之上做的：leader 默认是一个 StatefulSet（v1.1.0 起也可以改用 Deployment），每组的 worker 又各是一个 StatefulSet，见《推理副本与扩缩容》。

### 4. DaemonSet：每台节点一个

有一类程序要在每台（或每台选中的）节点上各跑一份，管的是节点本身：GPU 的 device plugin、监控 exporter、日志采集。它们用 DaemonSet。把下面的清单保存为 `node-probe.yaml`，它只选带 `accelerator=nvidia` 标签的节点，并容忍 GPU 节点的污点（标签和污点见[七、调度](#七调度pod-放到哪台节点)）：

```yaml title="node-probe.yaml：每台 GPU 节点上一个"
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: node-probe
  namespace: ai-basics
spec:
  selector:
    matchLabels: {app: node-probe}
  template:
    metadata:
      labels: {app: node-probe}
    spec:
      nodeSelector:
        accelerator: nvidia
      tolerations:
      - key: dedicated
        operator: Equal
        value: gpu
        effect: NoSchedule
      containers:
      - name: probe
        image: busybox:1.37.0
        command: [sh, -c, 'while true; do cat /host/proc/loadavg; sleep 30; done']
        volumeMounts: [{name: proc, mountPath: /host/proc, readOnly: true}]
        resources:
          requests: {cpu: 10m, memory: 16Mi}
      volumes:
      - name: proc
        hostPath: {path: /proc}
```

```bash title="先选中一台节点，看它上面有一个，再选中另一台"
kubectl label node <一台节点> accelerator=nvidia
kubectl apply -f node-probe.yaml
kubectl -n ai-basics get daemonset node-probe
kubectl -n ai-basics get pods -l app=node-probe -o wide
kubectl label node <另一台节点> accelerator=nvidia
kubectl -n ai-basics get pods -l app=node-probe -o wide
```

| 字段 | 含义 | `node-probe` 里的值 |
|---|---|---|
| 模板里的 `nodeSelector` / 亲和性 | 哪些节点要有一个 | `accelerator: nvidia` |
| 模板里的 `tolerations` | 能不能上带污点的节点 | 容忍 `dedicated=gpu:NoSchedule` |
| `updateStrategy` | `RollingUpdate`（默认，一次最多一台节点上的 Pod 不可用）或 `OnDelete`（删了才换新版） | 默认 |

Table: DaemonSet 的主要字段

![DaemonSet node-probe：每台选中的节点一个 Pod](/img/in-post/kubernetes-native-baseline-daemonset.svg)

**说明**：

- **没有副本数。**`get daemonset` 的 `DESIRED` 列就是选中的节点数。给另一台节点打上标签后，第二次 `get pods` 多出一个 Pod，就在那台节点上；去掉标签，那个 Pod 被删掉。
- **Pod 由调度器放，但只有一个去处。**DaemonSet Controller 给每个 Pod 写一条亲和性 `metadata.name = <节点名>`，调度器照常走一遍，只能把它放到那台节点上。
- **容忍要自己写一部分。**控制器会自动给 Pod 加上 `node.kubernetes.io/not-ready`、`unreachable`、`disk-pressure` 等几个容忍，节点出状况时节点代理不被赶走；平台自己打的污点（这里的 `dedicated=gpu`）要在模板里写。
- **常配 `hostPath`。**节点代理要读写节点本身的东西：这里读宿主机的 `/proc`，device plugin 要往 kubelet 的目录放 socket。
- **在 AI 平台里。**GPU Operator 用一组 DaemonSet 把驱动、device plugin、监控装到每台 GPU 节点上，见[《Kubernetes 扩展机制全景》](/kubernetes-extension-points-panorama-pod-stop-by-stop.html)。

### 5. 小结

| 工作负载 | 怎样建 Pod | Pod 的身份 | Pod 结束后 | AI 平台里的典型用途 |
|---|---|---|---|---|
| Deployment | 经 ReplicaSet 间接建 | 名字随机，可互换 | 重启或补新的 | 推理服务、网关 |
| Job | Job Controller 直接建，可按编号 | 可带编号（Indexed） | 成功就结束；哪个编号失败，只为它重建 Pod | 训练、评测、数据处理 |
| StatefulSet | 按序号逐个建，同时建 PVC | 稳定序号 `kv-0`、`kv-1`，各带一个独立 PVC | 用同一个名字和 PVC 重建 | 需要固定身份的长期服务，如存储、消息队列；LeaderWorkerSet 的底层 |
| DaemonSet | 每台选中的节点建一个 | 名字随机，和所在节点绑定 | 在原节点上补回 | device plugin、监控 exporter 等节点代理 |

Table: 四种工作负载的对比

- Deployment → ReplicaSet → Pod，三层靠 `ownerReferences` 向上、靠标签向下；Job → Pod 只有两层。
- Job 跑到成功次数够了就结束；Indexed Job 给每个 Pod 一个编号，哪个编号失败只重建它，但不保证这些 Pod 同时启动。
- 长期服务用 Deployment，固定名字和卷用 StatefulSet，每节点一个用 DaemonSet。

## 五、Pod 网络：每个 Pod 一个 IP

Pod 的 IP 从哪来、Pod 之间的包怎样走，是后面几乎所有网络话题的底子：Service 把虚拟 IP 改写成 Pod IP，NetworkPolicy 按 Pod 放行流量，[《RDMA 进容器》](/rdma-networking-in-containers.html)要给 Pod 再加一张网卡。本章用一个两节点集群上的 flannel v0.28.9（VXLAN 后端）做例子；换成 Calico、Cilium，设备的名字会变，分工不变。

### 1. 网络模型：Kubernetes 只规定结果

Kubernetes 对网络只提三条要求，自己一条也不实现：

1. 每个 Pod 有一个在全集群唯一的 IP；
2. 任意两个 Pod 之间直接用对方的 Pod IP 通信，中间不做地址转换（NAT）；
3. 节点上的系统进程（如跑 probe 的 kubelet）能访问本节点的所有 Pod。

做到这三条的是 CNI 插件（下一节），Kubernetes 只在对象里记下分到的地址。集群内部的地址有三类，不要混在一起：

| 地址 | 例子 | 谁分配 | 记在哪 |
|---|---|---|---|
| 节点 IP | `node-1` 是 192.168.1.11，`node-2` 是 192.168.1.12 | 机房网络或云厂商的 VPC | Node 的 `status.addresses` |
| Pod IP | 集群网段 10.244.0.0/16；`node-1` 分到 10.244.1.0/24，`web` Pod 是 10.244.1.7 | 开启 `--allocate-node-cidrs` 时，kube-controller-manager 按 `--cluster-cidr` 给每台节点切一段（默认 /24），CNI 插件在这一段里给 Pod 挑地址 | Node 的 `spec.podCIDR`，Pod 的 `status.podIPs` |
| ClusterIP | 10.96.0.0/12 里的一个，如 10.96.120.15 | API server 按 `--service-cluster-ip-range` 分配（kubeadm 默认 10.96.0.0/12） | Service 的 `spec.clusterIP` |

Table: 集群内部的三类地址

![三类地址的关系：节点网络、按节点切段的 Pod 网段，与只在转发规则里的 ClusterIP](/img/in-post/kubernetes-native-baseline-addresses.svg)

```bash title="看节点分到的 Pod 网段和 Pod 的 IP"
kubectl get nodes -o wide
kubectl get nodes -o custom-columns=NAME:.metadata.name,PODCIDR:.spec.podCIDR
kubectl -n ai-basics get pods -o wide
```

**说明**：

- **节点 IP 在物理网络上真实存在**，交换机和路由器认识它；Pod IP 只在集群内部有意义，物理网络默认不知道 10.244.1.0/24 在哪台机器上，所以跨节点要靠 CNI 插件想办法（第 4 节）。
- **三段是包含和并列的关系。**集群网段按节点切成小段，每台节点的 Pod 网段是它的一部分，Pod IP 又在所在节点那一段里；这个例子每台节点一个 /24，看 Pod IP 的前三段就知道它在哪台节点上。节点网络、集群网段、Service 网段三者并列，不能重叠，否则包会被送错地方。
- **ClusterIP 不在任何网卡上**，只在节点的转发规则里出现，第六章讲。上图 `client` 访问 `web`，地址依次是：连 10.96.120.15:80 → 本节点的规则把目的改成 10.244.1.7:8080 → 跨节点时外面再套一层 192.168.1.12 → 192.168.1.11 → 到 `node-1` 拆掉外层交给 `web`。
- **还有几种对外的地址。**`NodePort` 类型的 Service 借用节点 IP 加一个端口；`LoadBalancer` 类型由云厂商或 MetalLB 分一个外部地址，记在 Service 的 `status.loadBalancer`；Pod 的第二张网卡另有地址，见第 6 节。它们都建立在上面三类之上。
- **`spec.podCIDR` 不是所有插件都用。**flannel 直接用它；Calico、Cilium 等插件可以用自己的地址管理（IPAM）切段，这时以插件自己的记录为准。

### 2. 一个 Pod 的网卡从哪来：沙箱与 CNI

CNI（Container Network Interface，容器网络接口）是一份规范（[CNI v1.3.1 的 SPEC.md](https://github.com/containernetworking/cni/blob/v1.3.1/SPEC.md)），规定了插件长什么样、怎样被调用：

- **插件是可执行文件**，放在节点的 `/opt/cni/bin/`；**配置是 JSON 文件**，放在 `/etc/cni/net.d/`。
- **运行时用环境变量告诉插件做什么**：`CNI_COMMAND`（`ADD` / `DEL` / `CHECK` / `GC` / `VERSION`）、`CNI_NETNS`（对哪个网络命名空间做）、`CNI_IFNAME`（在里面建的网卡叫什么）；配置从标准输入传进去，插件把建好的网卡和 IP 以 JSON 写到标准输出。
- **调用 CNI 的是容器运行时，不是 kubelet。**kubelet 只通过 CRI 说「建一个沙箱」。

用 flannel 时，`web` Pod 在 `node-1` 上拿到网卡的过程：

```mermaid
%% 图：web Pod 在 node-1 上建沙箱时，containerd 调 CNI 插件拿到网卡和 IP
sequenceDiagram
    participant K as kubelet
    participant C as containerd
    participant F as flannel 插件
    participant B as bridge 插件
    participant H as host-local 插件
    K->>C: RunPodSandbox（CRI）
    C->>C: 建网络命名空间 /var/run/netns/cni-…
    C->>F: ADD，CNI_NETNS=/var/run/netns/cni-…，CNI_IFNAME=eth0
    F->>F: 读 /run/flannel/subnet.env，本节点网段 10.244.1.0/24
    F->>B: 委托：type=bridge，ipam=host-local
    B->>B: 建网桥 cni0、一对 veth，一端移进命名空间改名 eth0
    B->>H: 在 10.244.1.0/24 里要一个地址
    H-->>B: 10.244.1.7/24，记到 /var/lib/cni/networks/cbr0/
    B-->>F: eth0、10.244.1.7、网关 10.244.1.1
    F-->>C: 同上
    C->>C: 在这个命名空间里起 pause 容器
    C-->>K: 沙箱 ID
    K->>C: PodSandboxStatus（CRI）
    C-->>K: network.ip = 10.244.1.7
    K->>K: 写 Pod 的 status.podIPs
```

**说明**：

- **先有网络命名空间，再起 pause 容器。**[containerd v2.4.4 的 `RunPodSandbox`](https://github.com/containerd/containerd/blob/v2.4.4/internal/cri/server/sandbox_run.go) 先建命名空间、调 CNI，网络配好后才在里面启动 pause 容器；之后 Pod 的各个容器都加入这个命名空间，所以共用 eth0 和 IP。
- **flannel 插件自己不建网卡。**它读 flanneld 写好的 `/run/flannel/subnet.env`（本节点网段、MTU），把配置改写后交给 bridge 插件；bridge 插件建网桥和 veth，再调 host-local 插件分地址（[flannel 的 CNI 插件](https://github.com/flannel-io/cni-plugin/blob/v1.9.1-flannel3/flannel_linux.go)）。这种一个插件调另一个的做法叫委托（delegate），CNI 规范允许。
- **host-local 用文件记账。**每分出一个地址，就在 `/var/lib/cni/networks/<网络名>/` 下建一个以 IP 为名的文件，内容是容器 ID 和网卡名；Pod 删除时 containerd 调 `DEL`，文件随之删掉。
- **containerd 只把 eth0 的地址报给 kubelet。**[containerd 只看名为 `eth0` 的网卡](https://github.com/containerd/containerd/blob/v2.4.4/internal/cri/server/sandbox_run.go)上的 IP，第一个作为 `network.ip`，其余（双栈时的 IPv6）作为 `additional_ips`；kubelet 把它们写进 `status.podIPs`。插件在 eth0 之外建的网卡，Kubernetes 看不到（第 6 节）。

containerd 读哪个配置文件，也有规定：

```json title="/etc/cni/net.d/10-flannel.conflist（flannel v0.28.9 的安装清单写入）"
{
  "name": "cbr0",
  "cniVersion": "0.3.1",
  "plugins": [
    {
      "type": "flannel",
      "delegate": {
        "hairpinMode": true,
        "isDefaultGateway": true
      }
    },
    {
      "type": "portmap",
      "capabilities": {
        "portMappings": true
      }
    }
  ]
}
```

**说明**：

- **只加载第一个文件。**containerd v2.4.4 默认的 `max_conf_num` 是 1：把 `/etc/cni/net.d/` 里的文件按名字排序，只用第一个。文件名前的数字就是用来排先后的。
- **`plugins` 是一条链。**`ADD` 时按顺序调用：`flannel` 建网卡、分地址，`portmap` 再按 Pod 的 `hostPort` 写端口映射规则。
- **`name` 是网络名。**host-local 的记账目录 `/var/lib/cni/networks/cbr0/` 就用这个名字。

### 3. 一台节点上的网络设备

CNI 插件跑完，`node-1` 上多出这些设备和路由表项：

![node-1 上的网络设备：每个 Pod 一个网络命名空间，veth 接到网桥 cni0，路由表决定包去哪](/img/in-post/kubernetes-native-baseline-node-network.svg)

**说明**：

- **veth 是一对相连的虚拟网卡**，从一端进去的包从另一端出来。Pod 里的一端叫 eth0，节点上的一端叫 `veth…`，插在网桥 cni0 上。
- **cni0 是节点上的一个虚拟交换机**，地址 10.244.1.1 是本节点所有 Pod 的默认网关。同一台节点上的 Pod 都插在它上面，彼此在同一个二层网络里。
- **节点的路由表决定包往哪走**：本节点网段 10.244.1.0/24 交给 cni0；别的节点的网段交给 flannel.1，由它封装后从物理网卡发出去（下一节）。flanneld 从 API server watch 所有 Node 的 `spec.podCIDR`，每加入一台节点，就在其它节点上补一条路由和对应的转发表项。
- **Pod 里看到的很简单**：一张 eth0、一个 IP，默认路由和去集群网段 10.244.0.0/16 的路由都指向 10.244.1.1。这两条路由是 flannel 插件交给 host-local 的配置里写的。

```bash title="在 Pod 里看网卡和路由"
kubectl -n ai-basics exec pair -c writer -- ip addr show eth0
kubectl -n ai-basics exec pair -c writer -- ip route
```

```bash title="在 node-1 上看网桥、veth、路由和 flannel 的记录"
ip addr show cni0
bridge link show
ip route
ip -d link show flannel.1
cat /run/flannel/subnet.env
ls /var/lib/cni/networks/cbr0/
```

**说明**：

- `bridge link show` 列出插在 cni0 上的 veth，本节点有几个 Pod（不含 `hostNetwork` 的）就有几个。
- `ip -d link show flannel.1` 里能看到 `vxlan id 1` 和本机地址，`subnet.env` 里是本节点网段和 MTU。
- 节点上的命令要登录节点执行；不方便登录时，可以用 `kubectl debug node/node-1 -it --image=nicolaka/netshoot:v0.17` 起一个共享节点网络的调试 Pod（镜像里要有 iproute2，busybox 没有 `bridge` 命令）。节点的根文件系统挂在 Pod 的 `/host`，后两条要写成 `/host/run/flannel/subnet.env` 和 `/host/var/lib/cni/networks/cbr0/`。

### 4. 同节点与跨节点：一个包怎么走

**同一台节点上**，`pair`（10.244.1.8）访问 `web`（10.244.1.7）：包从 `pair` 的 eth0 出来，经 veth 到 cni0，cni0 按 MAC 地址转给 `web` 的 veth，进入 `web` 的 eth0。不经过路由，也不出节点。

**跨节点时**，`node-2` 上的 `client`（10.244.2.4）访问 `node-1` 上的 `web`（10.244.1.7），物理网络不认识 10.244.x.x，flannel 用 VXLAN 把整个包装进一个节点之间的 UDP 包里：

![client 访问 web 的包跨节点走 VXLAN：在 node-2 上被封装，在 node-1 上解开，内层地址不变](/img/in-post/kubernetes-native-baseline-vxlan.svg)

- **① 交给网关**：目的地址 10.244.1.7 不在 `client` 自己的网段里，包经 veth 交给网关 cni0（10.244.2.1）。
- **② 查路由**：`node-2` 的路由表把 10.244.1.0/24 交给 flannel.1，下一跳 10.244.1.0。
- **③ 封装**：flannel.1 查邻居表和转发表，得知 10.244.1.0 在 192.168.1.11 上，给整个包套上外层头，交给物理网卡 ens1f0。
- **④ 物理网络**：交换机和路由器按外层地址把包送到 `node-1` 的 UDP 8472 端口。
- **⑤ 解封装**：`node-1` 的内核把这个 UDP 包交给 flannel.1，去掉外层头，还原出原始包。
- **⑥ 再查路由**：`node-1` 的路由表把 10.244.1.0/24 交给 cni0。
- **⑦ 进 Pod**：cni0 经 veth 把包送进 `web` 的 eth0。

**说明**：

- **内层 IP 地址一路不变。**内层以太网头的 MAC 地址每过一次路由会换，IP 地址不换。`web` 看到的源地址就是 10.244.2.4，这正是网络模型的第 2 条：Pod 之间不做 NAT。物理网络只看到外层的 192.168.1.12 → 192.168.1.11。
- **封装有开销。**每个包多出外层以太网头 14、IP 头 20、UDP 头 8、VXLAN 头 8，一共 50 字节，还要多一次封装和解封装的 CPU 开销。
- **Pod 的 MTU 也要小 50。**MTU 只算以太网头后面的部分。物理网卡 MTU 是 1500 时，这 1500 里要放外层 IP 头 20、UDP 头 8、VXLAN 头 8 和内层以太网头 14，留给内层 IP 包的是 1450；flannel 把它写在 `subnet.env` 的 `FLANNEL_MTU` 里。
- **端口和 VNI。**flannel 的 VXLAN 默认 VNI 是 1，设备名因此叫 flannel.1；Linux 上默认用内核的 VXLAN 端口 8472/UDP（[flannel 的后端说明](https://github.com/flannel-io/flannel/blob/v0.28.9/Documentation/backends.md)）。节点之间的防火墙要放行它。

不封装也可以，前提是物理网络能把 Pod 网段送到对的节点：

| 方案 | 跨节点怎么走 | 要求 | 代价 |
|---|---|---|---|
| 方案一：overlay（flannel VXLAN、Calico 的 VXLAN / IPIP 模式） | 节点间用 UDP 或 IP 封装 | 节点之间三层可达就行 | 每包多一段头部（VXLAN 50 字节，IPIP 20 字节），MTU 变小，多一次封装 |
| 方案二：直接路由（flannel host-gw、Calico BGP） | 每台节点的路由表里写「10.244.2.0/24 下一跳 192.168.1.12」 | host-gw 要求节点在同一个二层网络；BGP 要能和机房路由器互通 | 没有封装开销；依赖底层网络配合 |
| 方案三：云 VPC 原生（如 AWS VPC CNI） | Pod 直接用 VPC 子网里的地址 | 在对应的云上 | 每台节点能放的 Pod 数受网卡和地址配额限制 |

Table: 跨节点 Pod 通信的三种做法

这三种做法解决的都是「Pod 的普通 TCP/IP 流量」。多机训练的梯度同步走的是 RDMA 网卡，不走这张 eth0，原因在第 6 节。

### 5. 谁在用 Pod IP：Service、DNS、NetworkPolicy

`status.podIPs` 里的地址是集群里其它机制的共同输入：

- **Service**：EndpointSlice 里记的就是 Pod IP，节点上的转发规则把 ClusterIP 改写成它（第六章）。
- **DNS**：Headless Service 的名字直接解析成 Pod IP（第六章 2 节）。
- **NetworkPolicy**：按标签选中 Pod，规定谁能访问它；落到节点上，就是针对这些 Pod IP 的过滤规则。

NetworkPolicy 默认没有：没有任何策略选中一个 Pod 时，所有流量都放行，不同命名空间之间也一样。下面的策略让 `web` 只接受同命名空间里带 `role: client` 标签的 Pod 访问 8080 端口：

```yaml title="web-policy.yaml：只让 role=client 的 Pod 访问 web"
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: web-allow-client
  namespace: ai-basics
spec:
  podSelector:
    matchLabels: {app: web}
  policyTypes: [Ingress]
  ingress:
  - from:
    - podSelector:
        matchLabels: {role: client}
    ports:
    - port: 8080
```

**说明**：

- **策略由 CNI 插件执行，API server 只存对象。**[flannel 不执行 NetworkPolicy](https://github.com/flannel-io/flannel/blob/v0.28.9/README.md)：在纯 flannel 集群里建这个对象不会报错，但也不会生效。要用 NetworkPolicy，选 Calico、Cilium 这类实现了它的插件，或在 flannel 上叠加一个策略组件。
- **`ports` 写的是 Pod 的端口 8080**，不是 Service 的 80：过滤发生在包被改写成 Pod IP 之后。

还有一种 Pod 不走上面这一套：`spec.hostNetwork: true`。这种 Pod 没有自己的网络命名空间，containerd 不调 CNI，Pod 直接用节点的网卡，Pod IP 就是节点 IP。device plugin、监控 exporter、CNI 插件自己的 DaemonSet 常这样跑；代价是端口和节点上的其它进程共用，会冲突。

### 6. 第二张网卡：CNI 允许，Kubernetes 不管

CNI 规范本身允许一个容器有多张网卡：对同一个容器用不同的 `CNI_IFNAME` 调几次 `ADD` 就行。但到了 Kubernetes 这里，有两处只认一张：

1. containerd 默认只加载 `/etc/cni/net.d/` 里的第一个配置，只建出 eth0；
2. 上报给 kubelet 的只有 eth0 的地址，`status.podIPs`、Service、NetworkPolicy、DNS 都围着这一个地址转。

多机训练偏偏需要第二张网卡：NCCL 要直接打开 RDMA 网卡的设备文件、在网卡上注册显存，跨机流量走 RDMA 网络而不是 overlay。常见做法是装 Multus（[Multus v4.3.2](https://github.com/k8snetworkplumbingwg/multus-cni/tree/v4.3.2)）：

- Multus 把自己的配置写成 `/etc/cni/net.d/00-multus.conf`，文件名排在最前，containerd 调到的就是它；
- 它先按原来的默认配置（这里是 flannel）建出 eth0，再读 Pod 的注解 `k8s.v1.cni.cncf.io/networks`，按里面列的网络定义（NetworkAttachmentDefinition 对象）调别的插件，建出 net1、net2……；
- 每张网卡的结果写回 Pod 的注解 `k8s.v1.cni.cncf.io/network-status`。

```yaml title="Pod 用注解要第二张网卡（片段）"
metadata:
  annotations:
    k8s.v1.cni.cncf.io/networks: rdma-net
```

| 网卡 / 设备 | 谁建的 | 地址记在哪 | Service、NetworkPolicy、DNS 认不认 |
|---|---|---|---|
| eth0 | 默认 CNI 插件（flannel） | `status.podIPs` | 认 |
| net1 | Multus 按注解调的插件（如 macvlan、SR-IOV） | 注解 `network-status` | 不认 |
| `/dev/infiniband/uverbs*` | RDMA device plugin，不是 CNI | 不是网卡，没有地址 | 不相关 |

Table: Pod 里的网卡与设备各由谁给

**说明**：

- **net1 只是给 Pod 加了一条数据通道。**Kubernetes 的服务发现和策略都不管它，训练进程要自己用 net1 的地址互相连接（NCCL 用环境变量选网卡）。
- **RDMA 还要设备文件。**网卡之外，进程要打开 `/dev/infiniband/uverbs*` 才能用 RDMA，这些设备文件由 device plugin 在建容器时挂进来，和 CNI 无关。完整的配法见[《RDMA 进容器》](/rdma-networking-in-containers.html)。

### 7. 小结

- Kubernetes 只规定每个 Pod 一个 IP、Pod 之间不做 NAT；实现靠 CNI 插件。
- 建沙箱时 containerd 调 CNI：建 veth、把一端放进 Pod 改名 eth0、从本节点网段分一个地址；kubelet 只拿到 eth0 的地址。
- 同节点经网桥 cni0 直达；跨节点由 overlay 封装（VXLAN 每包多 50 字节）或靠直接路由。
- Service、DNS、NetworkPolicy 都围着 eth0 的地址转；第二张网卡要靠 Multus，Kubernetes 不管它。

## 六、Service：给一组 Pod 一个稳定地址

### 1. 从 ClusterIP 到 Pod：一次请求怎样走

#### 1.1 ClusterIP：一个不属于任何网卡的地址

Pod 会被替换，IP 也跟着变。Service 给一组 Pod 一个不变的名字和一个虚拟 IP（VIP，virtual IP）。这个 VIP 写在 `spec.clusterIP` 字段里，Kubernetes 里就叫它 ClusterIP；之所以叫「虚拟」，是因为没有哪张网卡配着这个地址，发往它的包在节点上被改写成某个 Pod 的 IP。`web.yaml` 里的 Service 用 selector `app: web` 选中 Pod：

```bash title="看 Service 的虚拟 IP 和后端"
kubectl -n ai-basics get service web
kubectl -n ai-basics get endpointslices -l kubernetes.io/service-name=web -o yaml
kubectl -n ai-basics run client --rm -it --restart=Never \
  --image=busybox:1.37.0 -- wget -qO- http://web
```

**说明**：

- **Service 给的是一个地址，不是一个程序。**它只是 API 里的一个对象，不创建 Pod，也不转发包。
- **ClusterIP 也是 Service 的默认类型。**`type` 不写就是 `ClusterIP`，只在集群内可达；`NodePort` 在此之上让每台节点再开一个端口，`LoadBalancer` 再要一个外部 IP（第 3 节）。
- **同命名空间用短名。**`http://web` 能用，是因为 Pod 的 DNS 搜索域里有 `ai-basics.svc.cluster.local`；跨命名空间写 `web.ai-basics`。

#### 1.2 后端列表：EndpointSlice 只标出 Ready 的 Pod

Service 和 Pod 之间隔着一个 EndpointSlice 对象，里面是后端的 IP、端口和是否就绪：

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

- **蓝色维护后端列表，绿色是一次请求。**EndpointSlice Controller 按 Service 的 selector 维护 EndpointSlice；kube-proxy（或集群的替代实现）把它翻成节点上的转发规则。图里 ① ② 是 client 发出请求的两步，下一节细讲。
- **只有 Ready 的后端接流量。**Pod 的 `Ready` 是 False 时，EndpointSlice 里它的 `ready` 也是 false，转发规则不选它。第三章的 ⑤ 就是这一步。

#### 1.3 一次请求：地址在发包的节点上被改写

`node-2` 上的 `client` 访问 `http://web` 时，这些规则在哪台节点上生效（运行视图）：

![client 访问 http://web 的运行视图：DNS 查询和连接都在 client 所在的 node-2 上被改写](/img/in-post/kubernetes-native-baseline-service-runtime.svg)

按时间顺序是这几步：

```mermaid
%% 图：client 访问 http://web 的一次请求
sequenceDiagram
    participant C as client（node-2）
    participant R as node-2 的 iptables 规则
    participant D as coredns（node-1）
    participant W as web Pod（node-1）
    C->>R: ① 查 web.ai-basics.svc.cluster.local，发往 10.96.0.10:53
    R->>D: ② DNAT 成 10.244.1.3:53
    D-->>C: A 记录 10.96.120.15
    C->>R: ③ 连 10.96.120.15:80
    R->>W: ④ DNAT 成 10.244.1.7:8080，经 Pod 网络跨节点
    W-->>C: HTTP 200，回包经同一条连接改回源地址
```

**说明**：

- **改写发生在发包的那台节点上。**`client` 的包还没离开 `node-2`，就被 `node-2` 的规则把目的地址改成了某个 Pod IP；之后就是普通的 Pod 到 Pod，走第五章的 Pod 网络。每台节点的 kube-proxy 都在本节点写一份同样的规则。
- **DNS 本身也是一个 Service。**`10.96.0.10` 是 kube-system 里 `kube-dns` Service 的 ClusterIP（kubeadm 取 Service 网段的第 10 个地址），背后是两个 coredns Pod；kubelet 把它写进每个 Pod 的 `/etc/resolv.conf`。

#### 1.4 只做连接级的分发

转发规则在建立连接时选一个后端，之后这条连接上的所有请求都去同一个 Pod。它不看请求内容，也不知道哪台推理副本还有空闲的 KV cache。所以客户端用长连接（HTTP/2、gRPC）访问推理服务时，几条连接就可能把流量全压在少数副本上；按请求内容选副本，要靠后面讲的推理网关（《模型网关》）。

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

在 `ranks.yaml` 的 Pod 模板 `spec` 下加一行 `subdomain: ranks`，再把 `sleep 5` 改成 `sleep 300`，让 Pod 多活一会儿好查名字。Job 的模板提交后不能改，要先删掉旧的再提交；之后编号 0 的 Pod 可以用 `ranks-0.ranks.ai-basics.svc.cluster.local` 找到：

```bash title="重建 ranks，从编号 1 解析编号 0 的名字"
kubectl -n ai-basics delete job ranks
kubectl apply -f ranks-dns.yaml -f ranks.yaml
kubectl -n ai-basics get pods -l batch.kubernetes.io/job-name=ranks
kubectl -n ai-basics wait --for=condition=Ready pod \
  -l batch.kubernetes.io/job-name=ranks --timeout=120s
kubectl -n ai-basics exec <ranks-1 的 Pod 名> -- \
  nslookup ranks-0.ranks.ai-basics.svc.cluster.local
```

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

只创建 `Ingress` 或 `HTTPRoute` 对象不会出现任何转发：真正处理流量的是对应的 Controller 和它管理的代理。后面《模型服务》系列讲的推理网关就建在 Gateway API 上。

### 4. 小结

- Service 用 selector 选 Pod，EndpointSlice 记录哪些后端 ready，kube-proxy 把虚拟 IP 翻成 Pod IP。
- Headless Service 加 `subdomain` 给每个 Pod 一个固定的 DNS 名字，用于进程互相发现。
- 集群外的流量经 Ingress 或 Gateway API，再到 Service。

## 七、调度：Pod 放到哪台节点

### 1. requests、limits 与节点的 allocatable

调度器判断一台节点放不放得下一个 Pod 时，只看两样数：Pod 的 `requests`，和节点的 `status.allocatable` 减去已在这台节点上的 Pod 的 `requests` 之和。它不看节点的实时利用率。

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
| pod affinity / anti-affinity | Pod | 按「哪里已经有某类 Pod」选：要和它们在同一个域（`topologyKey`，如同一台节点、同一个机架），或避开它们 | 看的是已经放好的 Pod，一次仍只定一个 Pod 的位置，保证不了一组 Pod 都放得进同一个机架 |
| 污点 taint | 节点 | `NoSchedule`：没有容忍的 Pod 不调度上来；`PreferNoSchedule`：尽量不调度上来；`NoExecute`：已在上面的也驱逐 | — |
| 容忍 toleration | Pod | 允许被调度到带匹配污点的节点 | 只是"允许"，不会把 Pod 吸到这台节点上；要配合 ① 才能选中 |

Table: 选节点的五种机制

### 3. 优先级与抢占

`PriorityClass` 给 Pod 一个优先级数值。高优先级的 Pod 放不下时，调度器会在某台节点上找出一批低优先级的 Pod 驱逐掉腾出位置，事件里能看到 `Preempted`。

以两台 8 卡节点为例，`chat` 要 4 张卡、优先级 1000，两台都放不下：

![抢占前后两台节点上的卡：调度器驱逐优先级更低的 batch-a，等它退出后把 chat 放到 node-1](/img/in-post/kubernetes-native-baseline-preemption.svg)

**说明**：

- **只赶优先级更低的 Pod。**`node-2` 上的 `train` 和 `chat` 优先级一样，不能赶，所以选中的是 `node-1`。
- **抢占绕不过硬性条件。**Pod 要求的标签、容忍不满足，腾空也放不上去。
- **腾出位置要时间。**被驱逐的 Pod 有终止宽限期，这段时间 `chat` 一直是 Pending；`status.nominatedNodeName` 写着它在等哪台节点。
- **按 Pod 选，不按作业选。**被赶走的如果是多机训练里的一个 Pod，整个作业都会停下。

### 4. ResourceQuota：命名空间的总量

ResourceQuota 限制一个命名空间里所有对象的 requests 总和或对象个数，在**创建对象时**检查，和节点上有没有空位无关。

```yaml title="团队命名空间 team-a 的配额"
apiVersion: v1
kind: ResourceQuota
metadata:
  name: compute
  namespace: team-a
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

**说明**：

- **配额拒绝时，Pod 根本建不出来。**`kubectl get pods` 看不到它，要去看 Job 或 ReplicaSet 的事件。已有 Pending 的 Pod，才看 `kubectl describe pod` 里的调度事件。
- **配额里有 CPU 或内存时，每个容器都必须写这一项的 requests。**没写的 Pod 直接被拒，消息里有 `must specify requests.cpu for: <容器名>`。前面的 `pair` 没写 requests，放进 `team-a` 就建不出来。

### 5. 小结

- 调度器按 requests 和单台节点的剩余量装箱，不看实时利用率，也不把几台节点的剩余量加起来。
- 标签选节点，污点挡住无关 Pod，容忍只是放行。
- 高优先级的 Pod 放不下时，调度器在一台节点上驱逐优先级更低的 Pod，等它们退出后再绑定。
- ResourceQuota 管命名空间的总量，在创建时检查，不预留节点。

## 八、存储：换一个 Pod，数据还在不在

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

Pod 在 `volumes` 里写 `persistentVolumeClaim: {claimName: ckpt}`，再在容器里挂到某个目录；下面用一个叫 `trainer` 的 Pod，挂到 `/ckpt`。

以云上的块存储（AWS EBS 的 CSI 驱动 `ebs.csi.aws.com`）为例，`trainer` Pod 用 `ckpt` 时经过这些对象：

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

这些对象背后，CSI 驱动分成两部分跑在不同的地方，云盘一层层挂进容器（运行视图）：

![PVC ckpt 的运行视图：CSI 驱动的控制器部分和节点部分各跑在哪，云盘怎样一层层挂进容器](/img/in-post/kubernetes-native-baseline-storage-runtime.svg)

- **① 建盘**：external-provisioner 看到 `ckpt` 还没绑定，按 StorageClass 找到驱动，调 `CreateVolume` 在云上建一块 10Gi 的盘，再建出 PV `pvc-3f1a…`。
- **② 绑定**：PV 控制器把 `ckpt` 和 `pvc-3f1a…` 绑在一起；调度器把 `trainer` 放到 `node-1`。
- **③ 挂盘到节点**：kube-controller-manager 建一个 VolumeAttachment 对象，external-attacher 看到后调 `ControllerPublishVolume`，云盘挂到 `node-1`，出现块设备 `/dev/nvme1n1`。
- **④ 挂到节点目录**：`node-1` 的 kubelet 经 `csi.sock` 调 `NodeStageVolume`，驱动把块设备格式化（如果是新盘）并挂到这块盘专用的 `globalmount` 目录。
- **⑤ 挂到 Pod 目录**：kubelet 再调 `NodePublishVolume`，把 `globalmount` 绑定挂载到这个 Pod 的卷目录。
- **⑥ 挂进容器**：containerd 建容器时，把 Pod 的卷目录挂成容器里的 `/ckpt`。

**说明**：

- **PVC 是申请，PV 是实物。**用户只写 PVC；StorageClass 说明找哪个 CSI 驱动去后端建卷，建好后出现一个 PV 并和 PVC 绑定。
- **`storageClassName` 不写会被补上。**准入插件 DefaultStorageClass 把集群默认的 StorageClass（这里是 `standard`）填进 PVC。
- **建盘也可以等调度之后。**StorageClass 的 `volumeBindingMode` 默认是 `Immediate`，按上面的顺序先建盘；块存储常设成 `WaitForFirstConsumer`，等 Pod 选好节点再在同一个可用区建盘，① 就排到调度之后。
- **访问模式决定能不能多 Pod 共用。**`ReadWriteOnce` 只能被一台节点挂载读写；多台节点上的训练进程同时读一个数据集，要 `ReadOnlyMany` 或 `ReadWriteMany`，这取决于后端支不支持。
- **删 PVC 后数据去留看 `reclaimPolicy`。**`Delete` 连后端的卷一起删，`Retain` 保留 PV 和数据，等管理员处理。

checkpoint 写入带宽、权重分发这些问题在[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)展开。

### 3. 小结

- `emptyDir` 跟着 Pod，`hostPath` 跟着节点，PVC 跟着存储后端。
- PVC 是申请，StorageClass 指定 CSI 驱动，驱动建出 PV 并绑定。
- 能否多节点同时挂载、删 PVC 后数据是否保留，看访问模式和 `reclaimPolicy`。

## 九、配置与密钥：ConfigMap 与 Secret

镜像里只放程序，超参数、日志级别、下载权重用的 token 这些随环境变化的东西，放在两种对象里：ConfigMap 放普通配置，Secret 放密钥。两者的写法和注入方式几乎一样，差别在谁能读、存在哪。后面各篇里，device plugin 的时间片配置、MIG 的切分方案是 ConfigMap，推理服务拉权重的 HF token、模型网关的 API key 是 Secret。

### 1. 两种注入方式：环境变量与卷

给第八章的 `trainer` 加一份配置（下面的 Pod 只写和配置有关的部分，省去了 `/ckpt` 的挂载）：日志级别走环境变量，训练超参数是一个 YAML 文件，以卷挂到 `/etc/train`。

```yaml title="trainer-config.yaml：一个 ConfigMap，两种方式注入同一个 Pod"
apiVersion: v1
kind: ConfigMap
metadata:
  name: train-config
  namespace: ai-basics
data:
  LOG_LEVEL: info
  train.yaml: |
    lr: 3.0e-4
    save_every: 500
---
apiVersion: v1
kind: Pod
metadata:
  name: trainer
  namespace: ai-basics
spec:
  volumes:
  - name: cfg
    configMap:
      name: train-config
      items: [{key: train.yaml, path: train.yaml}]
  containers:
  - name: main
    image: busybox:1.37.0
    command: [sh, -c, 'while true; do echo "LOG_LEVEL=$LOG_LEVEL"; cat /etc/train/train.yaml; sleep 10; done']
    env:
    - name: LOG_LEVEL
      valueFrom:
        configMapKeyRef: {name: train-config, key: LOG_LEVEL}
    volumeMounts:
    - {name: cfg, mountPath: /etc/train}
```

**说明**：

- **环境变量**：`valueFrom.configMapKeyRef` 取一个键；`envFrom` 把整个 ConfigMap 的键都变成环境变量。kubelet 建容器时读 ConfigMap，把值写进交给容器运行时的容器配置，进程从自己的环境里读到。引用的 ConfigMap 或键不存在时，容器建不出来，状态是 `CreateContainerConfigError`。
- **卷**：`configMap` 卷把每个键投成一个文件，文件名是键、内容是值；`items` 只挑其中几个键，这里只投 `train.yaml`。ConfigMap 卷的实现是节点上 Pod 卷目录里的一组普通文件。
- **大小上限**：一个 ConfigMap 或 Secret 的数据合计不超过 1 MiB（`MaxSecretSize`，两者共用），放不下的配置（比如分词器文件）该放卷或镜像。

### 2. 改了 ConfigMap，容器什么时候看到

把 `train-config` 的 `LOG_LEVEL` 改成 `debug`、`lr` 改成 `1.0e-4` 再 `kubectl apply`，`trainer` 的输出里 `lr` 过一会儿变了，`LOG_LEVEL` 一直是 `info`。三种用法的更新语义不同：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：改了 ConfigMap 之后，环境变量、configMap 卷和 subPath 三条路各发生什么
flowchart TB
    A["<b>kubectl apply 新的 train-config</b><br/>• API server 存下新版本"]
    K["<b>节点上的 kubelet</b><br/>• watch 到新版本，更新本地缓存"]
    E["<b>环境变量</b><br/>• 运行中的容器不受影响<br/>• 下一次建容器时才取到新值"]
    V["<b>configMap 卷</b><br/>• 下一次同步这个 Pod 时重写（默认 1 到 1.5 分钟）<br/>• 写新时间戳目录 → 换 ..data → 删旧目录"]
    SP["<b>subPath 挂载</b><br/>• 启动时绑定挂载的是当时那个文件<br/>• 之后永远是旧内容"]
    APP{"进程会不会重读文件？"}
    OK["<b>生效</b>"]
    NO["<b>不生效</b><br/>• 要重建 Pod"]
    A --> K
    K --> E
    K --> V
    K --> SP
    V --> APP
    APP -->|"每次用时读，或监视 ..data"| OK
    APP -->|"只在启动时读一次"| NO
    classDef stale fill:#fdecea,stroke:#c62828;
    classDef fresh fill:#e6f4ea,stroke:#2e7d32;
    class E,SP,NO stale;
    class V,OK fresh;
```

卷里的文件怎样在原地换掉，看目录里的符号链接（kubelet 的 [`AtomicWriter`](https://github.com/kubernetes/kubernetes/blob/v1.38.0/pkg/volume/util/atomic_writer.go)）：

![改 train-config 前后，trainer 容器里环境变量、configMap 卷和 subPath 各看到什么](/img/in-post/kubernetes-native-baseline-configmap-update.svg)

**说明**：

- **环境变量只在建容器时取一次。**值已经写进进程的环境，改 ConfigMap 碰不到它。要让 `LOG_LEVEL` 变成 `debug`，得让容器重新建出来；Deployment 管的 Pod 用 `kubectl rollout restart deployment/<名字>` 按滚动的方式换一遍。
- **卷里的文件是原地换的。**`/etc/train/train.yaml` 是指向 `..data/train.yaml` 的符号链接，`..data` 又指向一个带时间戳的隐藏目录。kubelet 更新时先写好一个新的时间戳目录，再把 `..data` 原子地改名指过去，最后删掉旧目录。进程读到的要么全是旧版本，要么全是新版本，不会读到写了一半的文件。
- **卷的更新有延迟。**kubelet 默认 watch ConfigMap（`configMapAndSecretChangeDetectionStrategy: Watch`），但只在下一次同步这个 Pod 时重写卷。同步周期 `syncFrequency` 默认 1 分钟，每次再加最多 50% 的随机抖动，所以从 apply 到文件变化最长约一分半。
- **文件换了，进程不一定重读。**多数训练脚本只在启动时读一次配置，文件换了也没用；要热更新，程序要每次用时重读，或者用 inotify 监视 `..data`。
- **`subPath` 跟不上更新。**用 `subPath: train.yaml` 把单个文件挂到 `/app/train.yaml`，容器启动时绑定挂载的是当时时间戳目录里的那个文件；`..data` 换了，它还指着旧文件。
- **`immutable: true` 让 ConfigMap 不能再改。**kubelet 不再 watch 它，集群里 ConfigMap 很多时能减轻 API server 的负担。要换配置就建一个新名字（常带内容的哈希后缀），改 Pod 模板去引用它；Pod 模板变了，Deployment 会按滚动更新换掉所有 Pod，改动有记录，也能回滚。

device plugin 的时间片配置是 ConfigMap，插件只在启动时读它，所以[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)里改了 ConfigMap 要重启插件。

### 3. Secret：同样的注入方式，不等于加密

Secret 的注入方式和 ConfigMap 一样：`secretKeyRef` / `envFrom` 作环境变量，或者 `secret` 卷。推理服务从 Hugging Face 拉权重要一个 token：

```bash title="建一个 Secret，再把它读回来"
kubectl -n ai-basics create secret generic hf-token --from-literal=HF_TOKEN=hf_example
kubectl -n ai-basics get secret hf-token -o jsonpath='{.data.HF_TOKEN}'
kubectl -n ai-basics get secret hf-token -o jsonpath='{.data.HF_TOKEN}' | base64 -d
```

第二条打出的是 `aGZfZXhhbXBsZQ==`，第三条解出来就是 `hf_example`。`data` 里的值只是 base64 编码，不是加密：能读这个对象的人就能拿到原文。

一个 Secret 的值会出现在这些地方，每一处都要单独保护：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Secret hf-token 的值存在哪里、谁能读到
flowchart TB
    subgraph CP["控制面"]
        direction TB
        API["<b>API server</b><br/>• 对象里的 data 是 base64，不是密文"]
        ETCD["<b>etcd</b><br/>• 默认按原样存（identity）<br/>• 配了 EncryptionConfiguration 才落盘加密"]
        API -->|"写入"| ETCD
    end
    subgraph WHO["谁能读到原文"]
        direction TB
        R1["<b>有 get / list secrets 权限的身份</b><br/>• list 也返回值，不只是名字"]
        R2["<b>能在这个命名空间建 Pod 的身份</b><br/>• 把任意 Secret 挂进自己的 Pod 再读出来<br/>• 能建 Deployment、Job 也算"]
        R3["<b>能直接读 etcd 或其备份的人</b>"]
    end
    subgraph NODE["节点"]
        direction TB
        KL["<b>kubelet</b><br/>• 只取本节点 Pod 用到的 Secret"]
        TMP["<b>secret 卷</b><br/>• tmpfs，在内存里，不写节点磁盘"]
        ENV["<b>环境变量</b><br/>• kubectl exec 进容器能看到<br/>• 子进程会继承"]
        KL --> TMP
        KL --> ENV
    end
    API -->|"Pod 用到时下发"| KL
    R1 -.->|"读对象"| API
    R2 -.->|"挂进 Pod"| KL
    R3 -.->|"读存储"| ETCD
```

**说明**：

- **API server 和 etcd**：`data` 只是 base64。etcd 里默认也是原样存放：API server 的 [`EncryptionConfiguration`](https://kubernetes.io/docs/tasks/administer-cluster/encrypt-data/)（`--encryption-provider-config`）默认的 `identity` 不加密，要配 `aescbc`、`aesgcm`、`secretbox` 或 `kms` 才落盘加密。
- **谁能读到原文**：RBAC 里对 `secrets` 有 `get` 或 `list` 的身份能直接读。容易漏的是第二条：能在一个命名空间里建 Pod（包括建 Deployment、Job 让控制器去建 Pod）的人，可以把这个命名空间的任何 Secret 挂进自己的 Pod 读出来（[Kubernetes 文档](https://kubernetes.io/docs/concepts/configuration/secret/)的警告）。所以 Secret 的边界其实是命名空间：不同团队的密钥放在不同命名空间，再用下一章的 Role 限制谁能在里面建 Pod。
- **节点**：kubelet 只拿本节点 Pod 引用的 Secret；`secret` 卷是内存里的 tmpfs（实现是 `medium: Memory` 的 `emptyDir`，见 [`secret.go`](https://github.com/kubernetes/kubernetes/blob/v1.38.0/pkg/volume/secret/secret.go)），不写节点磁盘。作环境变量时，进程环境里一直有这个值，`kubectl exec … env` 能看到，子进程会继承。
- **更新语义同 ConfigMap**：环境变量不变，卷原地换，`subPath` 跟不上，也能设 `immutable: true`。

Secret 还有几种带固定字段的类型：`kubernetes.io/dockerconfigjson` 存私有镜像仓库的登录信息，Pod 的 `imagePullSecrets` 引用它；`kubernetes.io/tls` 存证书和私钥，Ingress / Gateway 的 HTTPS 用它。不写 `type` 时是 `Opaque`，内容随意。

### 4. 小结

- ConfigMap 放普通配置，Secret 放密钥；都能作环境变量或卷注入，合计不超过 1 MiB。
- 环境变量在建容器时取一次；卷经 `..data` 符号链接原地换，默认最长约一分半；`subPath` 跟不上。文件换了，进程还要重读才生效。
- Secret 只是 base64：etcd 要另配落盘加密，能在命名空间里建 Pod 的人能读到其中任何 Secret。

## 十、身份与权限：Namespace、ServiceAccount 与 RBAC

### 1. 身份、权限和绑定各是一个对象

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

### 2. Pod 里的进程怎样用这个身份

上面三个对象只是登记。Pod 要用这个身份，在 `spec` 里写 `serviceAccountName`；不写就用命名空间里名叫 `default` 的 ServiceAccount，它没有任何额外权限：

```yaml title="who.yaml：用 pod-reader 身份运行的 Pod"
apiVersion: v1
kind: Pod
metadata:
  name: who
  namespace: ai-basics
spec:
  serviceAccountName: pod-reader
  containers:
  - name: main
    image: curlimages/curl:8.24.0
    command: [sleep, "3600"]
```

```bash title="在 Pod 里带上令牌，直接访问 API server"
kubectl apply -f who.yaml
kubectl -n ai-basics wait --for=condition=Ready pod/who --timeout=60s
kubectl -n ai-basics exec who -- sh -c '
  D=/var/run/secrets/kubernetes.io/serviceaccount
  U=https://kubernetes.default.svc/api/v1/namespaces/ai-basics/pods
  curl -s -o /dev/null -w "list:   %{http_code}\n" --cacert $D/ca.crt -H "Authorization: Bearer $(cat $D/token)" $U
  curl -s -o /dev/null -w "delete: %{http_code}\n" --cacert $D/ca.crt -H "Authorization: Bearer $(cat $D/token)" -X DELETE $U/web'
```

```text title="实测输出（kind，脚本在 ai-learning-labs 的 k8s-basics/）"
list:   200
delete: 403
```

第二个请求的响应里写着原因：`User "system:serviceaccount:ai-basics:pod-reader" cannot delete resource "pods" in API group "" in the namespace "ai-basics"`。中间发生的事：

![Pod 里的进程访问 API server 的一次请求：令牌文件、认证得到用户名、按 RoleBinding 和 Role 鉴权](/img/in-post/kubernetes-native-baseline-rbac-request.svg)

**说明**：

- **令牌是 kubelet 挂进来的。**它替 Pod 向 API server 申请一个令牌，和集群的 CA 证书一起放进 `/var/run/secrets/kubernetes.io/serviceaccount/`。client-go 这类客户端库默认就读这个目录，所以控制器的代码里看不到登录这一步。
- **令牌和这个 Pod 绑在一起。**它约 1 小时到期，kubelet 提前换新；Pod 删掉以后，没到期的令牌也不再有效。
- **先认证，再鉴权。**令牌无效是 401，说明不知道你是谁；身份对、权限不够是 403，报错里写着用户名、动作和资源。
- **不访问 API server 的 Pod 可以不挂。**训练和推理进程一般用不到，设 `automountServiceAccountToken: false`，容器被攻破时少一份可以拿走的凭据。

### 3. 小结

- ServiceAccount 是身份，Role 写能做什么，RoleBinding 把两者连起来；都限在一个命名空间里。
- Pod 用 `serviceAccountName` 选身份，kubelet 把令牌挂进容器，进程带着它访问 API server。
- 401 是身份问题，403 是权限问题。

## 十一、扩缩容：副本数与节点数

扩容分两层：先决定要几个 Pod，再看节点够不够放这些 Pod。

### 1. 两层各由谁决定

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两层扩容：副本数由 HPA / KEDA 决定，节点数由 Cluster Autoscaler 或 Karpenter 决定
flowchart TB
    M["<b>指标</b><br/>• CPU 利用率、每秒请求数、队列长度"]
    H["<b>HPA / KEDA</b><br/>• 按指标改 Deployment 的 replicas"]
    D["<b>Deployment</b><br/>• 建出新的 Pod"]
    P{"现有节点放得下吗？"}
    RUN["<b>新 Pod 运行</b>"]
    CA["<b>Cluster Autoscaler 或 Karpenter</b><br/>• 看到 Pending 的 Pod<br/>• 前者扩一个能放下它的节点组<br/>• 后者按 Pod 的要求挑机型，直接建节点"]
    M --> H --> D --> P
    P -->|"放得下"| RUN
    P -->|"Pending"| CA -->|"新节点加入"| RUN
```

| 组件 | 决定什么 | 读什么 | 不做什么 |
|---|---|---|---|
| HPA（Horizontal Pod Autoscaler，水平 Pod 扩缩器） | 副本数 | metrics API 里的资源、自定义或外部指标 | 不管节点；缩到 0 要用 v1.37 Beta 的 `HPAScaleToZero` 并配外部指标 |
| KEDA（Kubernetes Event-driven Autoscaling） | 副本数，可启停到 0 | 队列长度等外部事件源，转成 HPA 能读的指标 | 不管节点 |
| Cluster Autoscaler | 节点数，按预先建好的节点组加减 | 因资源不足而 Pending 的 Pod、空闲节点 | 不决定应用要几个副本；扩哪个节点组都放不下的 Pod，它也救不了 |
| Karpenter | 节点数和机型，不需要预先建节点组 | 同上，再加 `NodePool` 里写的机型范围和上限 | 不决定应用要几个副本；要有对应云厂商的实现，自建机房多半用不上 |

Table: 四个扩缩容组件的分工

### 2. HPA 怎样算副本数

HPA 每 15 秒算一次，公式只有一条：

$$
\text{期望副本数} = \left\lceil \text{当前副本数} \times \frac{\text{指标的当前平均值}}{\text{目标值}} \right\rceil
$$

推理服务有 3 个副本，目标是每个副本平均排队 5 个请求。现在平均排了 12 个，期望副本数是 $$\lceil 3 \times 12 / 5 \rceil = \lceil 7.2 \rceil = 8$$，HPA 把 `replicas` 从 3 改成 8。

**说明**：

- **差一点不动。**当前值与目标值之比在 0.9 到 1.1 之间时不扩也不缩，免得来回抖。
- **缩容更慢。**默认取过去 5 分钟里算出的最大值，负载刚降下来不会马上删副本。
- **公式假设负载能摊到新副本上。**新副本要先加载模型才接流量；如果节点也要现加，还得等机器启动、装好驱动。这段时间排队只会更长，所以推理服务的目标值要留余量。

推理服务用什么指标扩容、GPU 节点扩容慢怎么办，在《推理副本与扩缩容》展开。

### 3. 小结

- HPA / KEDA 改副本数，Cluster Autoscaler / Karpenter 改节点数；前者造成的 Pending 触发后者。
- 期望副本数 = 当前副本数 × 指标当前值 ÷ 目标值，向上取整。

实验结束，确认没有往 `ai-basics` 放入其他对象后，运行 `kubectl delete namespace ai-basics`；第四、七章打过的节点标签和污点，在每台打过的节点上用 `kubectl label node <节点名> accelerator-` 和 `kubectl taint node <节点名> dedicated-` 去掉。

## 十二、本文小结

- **对象与控制器**
  - 组件只和 API server 通信；对象分 metadata、spec、status。
  - 控制器反复比较期望与实际，补齐差额，写回 status。
- **Pod**
  - 一台节点上共享网络和卷的一组容器；状态分 phase、conditions、容器状态。
  - 生命周期：写入 → 绑定节点 → 建沙箱和容器 → probe 通过后 Ready。
- **工作负载**
  - Deployment → ReplicaSet → Pod；Job 直接建 Pod，跑完结束，Indexed Job 带编号、失败只重建那个编号；StatefulSet 固定名字和卷；DaemonSet 每台选中的节点一个。
- **Pod 网络**
  - 每个 Pod 一个 IP、Pod 之间不做 NAT；建沙箱时 containerd 调 CNI 插件建 veth、分地址。
  - 同节点经网桥直达，跨节点靠 overlay 封装或直接路由；Kubernetes 只认 eth0 的地址，第二张网卡靠 Multus。
- **Service**
  - selector 选 Pod，EndpointSlice 记录 ready 的后端；Headless Service 给每个 Pod 一个 DNS 名字。
- **调度**
  - 按 requests 和单台节点的剩余量装箱；标签、污点与容忍决定资格；配额在创建时检查。
- **存储**
  - `emptyDir` 跟 Pod、`hostPath` 跟节点、PVC 跟后端。
- **配置与密钥**
  - ConfigMap、Secret 作环境变量或卷注入；环境变量建容器时取一次，卷经 `..data` 原地更新，`subPath` 跟不上。
  - Secret 只是 base64；etcd 落盘加密要另配，能在命名空间里建 Pod 的人能读到其中的 Secret。
- **权限、扩缩容**
  - Pod 用 ServiceAccount 的令牌访问 API server：先认证得到用户名，再按 RoleBinding 和 Role 鉴权。
  - HPA / KEDA 按「当前副本数 × 指标当前值 ÷ 目标值」改副本数；放不下时 Cluster Autoscaler 或 Karpenter 加节点。

## 十三、自测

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

6. 两个训练 Pod 在不同节点上，用对方的 Pod IP 通信很慢，`ip addr` 看到 eth0 的 MTU 是 1450。最可能的原因是什么？

   <details markdown="1"><summary>答案</summary>

   集群用的是 overlay（如 flannel VXLAN）：跨节点的包被封装进节点之间的 UDP 包，每包多 50 字节头部，还要多一次封装和解封装。大流量的训练通信应走 RDMA 网卡（第二张网卡），不走 eth0。

   </details>

7. checkpoint 存在 `emptyDir`，容器重启和 Pod 被替换有何区别？

   <details markdown="1"><summary>答案</summary>

   容器重启仍在同一个 Pod 里，`emptyDir` 还在，能读到；Pod 被替换后新 Pod 有新的 `emptyDir`，数据没了。要跨 Pod 保留，用 PVC 或外部存储。

   </details>

8. `train-config` 改了 `LOG_LEVEL` 和 `train.yaml` 之后过了两分钟，容器没有重启。`$LOG_LEVEL`、`/etc/train/train.yaml`（configMap 卷）和用 `subPath` 挂的 `/app/train.yaml` 各是新值还是旧值？

   <details markdown="1"><summary>答案</summary>

   `$LOG_LEVEL` 是旧值：环境变量只在建容器时取一次。`/etc/train/train.yaml` 是新值：kubelet 在一到一分半钟内的下一次同步里写好新的时间戳目录，再把 `..data` 换过去（进程要重读文件才用得上）。`/app/train.yaml` 是旧值：`subPath` 绑定挂载的是启动时那个文件。

   </details>

9. 一个提交脚本的身份在 `team-a` 里能建 Deployment，但 Role 里没有对 `secrets` 的任何权限。它能拿到 `team-a` 里 `hf-token` 的原文吗？

   <details markdown="1"><summary>答案</summary>

   能。它可以建一个 Deployment，让 Pod 以卷或环境变量引用 `hf-token`，再从容器的输出里读出来；能在命名空间里建 Pod（直接或经控制器）就能读到其中任何 Secret。限制办法是把密钥放进别的命名空间，或者不给它建工作负载的权限。

   </details>

10. 控制器 Pod 的日志里有 `User "system:serviceaccount:ml:default" cannot list resource "jobs"`。缺的是令牌、身份还是权限？

    <details markdown="1"><summary>答案</summary>

    缺权限。报错里有用户名，说明令牌有效、认证已经通过；鉴权没找到允许它 `list jobs` 的规则。名字是 `default`，说明 Pod 没写 `serviceAccountName`：先建一个专用的 ServiceAccount，用 RoleBinding 授予读 Job 的 Role，再在 Pod 里写上它。

    </details>

[^q0]: `kubectl apply` 把对象写进 API server（存在 etcd）；Deployment Controller 建 ReplicaSet，ReplicaSet Controller 按模板建 Pod；调度器给 Pod 选节点并写入 `spec.nodeName`；那台节点的 kubelet 看到后让 containerd 建沙箱和容器，再把状态写回 Pod。每一步都是一个组件 watch 对象、做决定、写回对象。详见[第二章](#二对象与控制器kubernetes-怎样工作)和[第三章](#三pod最小的运行单位)。
[^q1]: Kubernetes 只要求每个 Pod 一个集群内唯一的 IP、Pod 之间不做 NAT，实现交给 CNI 插件。建沙箱时 containerd 调 CNI：建一对 veth，一端放进 Pod 改名 eth0，从本节点网段分一个地址。同节点的包经网桥 cni0 直达；跨节点时，flannel 的 VXLAN 后端把整个包封装进节点 IP 之间的 UDP 包（端口 8472），对端解开后内层地址不变；直接路由方案则在路由表里把对方网段指向对方节点。详见[第五章](#五pod-网络每个-pod-一个-ip)。
[^q2]: Running 只说明容器已创建且在运行。Service 只把流量给 `Ready` 的 Pod，`Ready` 要求所有容器的 readinessProbe 通过；EndpointSlice 里该地址的 `ready` 跟随它变化。详见[第三章](#三pod最小的运行单位)和[第六章](#六service给一组-pod-一个稳定地址)。
[^q3]: Indexed Job 只给每个 Pod 一个编号，Job Controller 按 `parallelism` 一次建出这些 Pod；调度器逐个给 Pod 选节点，不为整个 Job 同时预留位置，放不下的那个就 Pending。详见[第四章](#四工作负载谁来创建和替换-pod)和[第七章](#七调度pod-放到哪台节点)。
[^q4]: 看卷的类型：`emptyDir` 随 Pod 消失；`hostPath` 只在新 Pod 落到同一台节点时读得到；PVC 可以被新 Pod 重新挂上，但还要满足访问模式，删 PVC 后数据是否保留看 `reclaimPolicy`。详见[第八章](#八存储换一个-pod数据还在不在)。
[^q5]: 环境变量是 kubelet 建容器时从 ConfigMap 取的值，写进了进程的环境，运行中的容器不会变，要等容器重新建出来（Deployment 用 `kubectl rollout restart`）。以卷挂的文件会变：kubelet 在下一次同步 Pod 时（默认 1 到 1.5 分钟）写好新的时间戳目录，再把 `..data` 符号链接原子地换过去；但用 `subPath` 挂的单个文件跟不上，而进程若只在启动时读一次配置，文件换了也不生效。详见[第九章](#九配置与密钥configmap-与-secret)。
