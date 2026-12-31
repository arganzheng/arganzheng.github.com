---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（06）：DRA——按属性分配 GPU、切片、网卡与 NVLink 域"
subtitle: "Dynamic Resource Allocation: Allocating GPUs, Slices, NICs and NVLink Domains by Attribute"
tags: [Kubernetes, GPU, DRA, RDMA, AI, AI-Infra]
catalog: true
date: 2026-09-22
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Kubernetes v1.38.0、GPU Operator v26.7.3、Kueue v0.21.2、Multus v4.3.2 发布于本文日期之后。

前面几篇用 device plugin 把 GPU 和网卡放进了 Pod，写法只有一种：`nvidia.com/gpu: 1`，要几个。[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)、[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)、[《RDMA 进容器》](/rdma-networking-in-containers.html)各自碰到过这个写法不够用的地方，也各自找了绕路的办法：打节点标签，按规格拆资源名，换一个调度器，靠 NUMA 提示碰运气。

绕路的原因是同一个：调度器从 device plugin 那里只收到一个整数。DRA（Dynamic Resource Allocation，动态资源分配）把这个整数换成一份设备清单，每个设备带着自己的属性，由调度器按条件挑。

本篇要回答总纲提出的核心问题：

> **device plugin 只报一个整数。要显存够大的卡、要半张卡、要卡和离它最近的网卡、要能跨节点走 NVLink 的一组卡，这四件事怎样告诉调度器？[^q0] 现在能不能在生产集群上用？[^q1]**

版本：Kubernetes v1.38.0（`resource.k8s.io/v1`）、NVIDIA DRA 驱动 dra-driver-nvidia-gpu v0.5.1、DRANET v1.6.0、GPU Operator v26.7.3。文中凡是写着「实测」的输出，都来自一个没有 GPU 的 [kind](# "tip: Kubernetes in Docker：把每个 Kubernetes 节点跑成一个 Docker 容器，用来在一台机器上起测试集群。") 集群，用 Kubernetes 社区的示例驱动 dra-example-driver v0.5.0 模拟 GPU 和网卡：调度器、kubelet 和 API 都是真的，只有设备是假的。需要真卡的部分只写配置和查法，不写结果。

## 一、总览：一套对象，解决四件事

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个整数说不清四件事，换成 DRA 的一套对象逐个解决，再看现在能不能用
flowchart TB
C2["<b>一个整数说不清的四件事（第二章）</b><br/>• 要显存 ≥ 40 GB 的卡；只要半张卡<br/>• 要卡和离它最近的网卡；要同一个 NVLink 域的卡<br/>• 从 device plugin 到 DRA 的演进"]
C3["<b>DRA 怎样工作（第三章）</b><br/>• ResourceSlice 写有什么，ResourceClaim 写要什么<br/>• 驱动发布属性 → 调度器按 CEL 挑 → 驱动准备设备<br/>• 代价：对象更多，调度要多算"]
subgraph G["同一套对象，解决四件事（第四到七章）"]
direction TB
C4["<b>选卡（第四章）</b><br/>• 按显存、型号选；firstAvailable 写第二选择<br/>• 几张卡要在同一个 NVLink 分区<br/>• 老写法 nvidia.com/gpu: 1 不改也能走 DRA"]
C5["<b>切卡（第五章）</b><br/>• 共享计数器：分出 3g.40gb，7g.80gb 就不能再选<br/>• 可消耗容量：一张卡按 GB 分给几个 Pod"]
C6["<b>GPU 与网卡成对（第六章）</b><br/>• matchAttribute：两边的 pcieRoot 必须相同<br/>• DRANET 把网卡放进 Pod<br/>• 对照 Multus + device plugin"]
C7["<b>整柜 NVLink（第七章）</b><br/>• 跨节点走 NVLink 还要有 IMEX channel<br/>• ComputeDomain：守护进程和通道跟着 Pod 走<br/>• 与拓扑调度的分工"]
C4 -->|"一整张用不满"| C5
C5 -->|"光有卡不够，还要对的网卡"| C6
C6 -->|"跨节点也想走 NVLink"| C7
end
C8["<b>现在该不该用（第八章）</b><br/>• 整柜 NVLink 已正式支持，分配 GPU 还没有<br/>• 与 device plugin 不能管同一批卡<br/>• 按硬件和负载选的决策树"]
C9["<b>实践（第九章）</b><br/>• 示例驱动模拟 GPU，不需要真卡<br/>• 看 ResourceSlice 与一次分配的结果"]
C2 -->|"把每个设备的属性交给调度器"| C3
C3 -->|"先看最简单的：挑一张卡"| C4
C7 -->|"四件事都能写了，能上生产吗"| C8
C8 -->|"先在测试集群看一次分配"| C9

classDef a fill:#f5f5f5,stroke:#616161;
classDef b fill:#e3f2fd,stroke:#1565c0;
classDef c fill:#fff8e1,stroke:#f9a825;
classDef d fill:#f3e5f5,stroke:#7b1fa2;
classDef e fill:#e8f5e9,stroke:#2e7d32;
classDef r fill:#fdecea,stroke:#c62828;
class C2 r;
class C3 b;
class C4,C5,C6,C7 c;
class C8 e;
class C9 a;
```

**说明**：

- **一个整数说不清的四件事**：选卡、切卡、配网卡、跨节点 NVLink，各看一眼原来是怎么绕过去的（[第二章](#二一个整数说不清的四件事)）。
- **DRA 怎样工作**：四个对象、选卡条件的写法、一次分配从头到尾经过谁（[第三章](#三dra-怎样工作)）。后面四章都用这一套，只是条件不同。
- **选卡、切卡、GPU 与网卡成对、整柜 NVLink**：四章对应四件事，都按「怎么写、调度器怎么算、驱动要先做什么」来讲（[第四章](#四选卡按属性挑出一张或几张)、[第五章](#五切卡一张卡分给几个-pod)、[第六章](#六gpu-与网卡成对)、[第七章](#七整柜-nvlinkcomputedomain)）。
- **现在该不该用**：Kubernetes 这一侧和驱动这一侧的成熟度要分开看（[第八章](#八现在该不该用)）。
- **实践**：不用 GPU，在 kind 里把第四到六章的分配各跑一遍（[第九章](#九实践在-kind-里跑一遍-dra)）。

## 二、一个整数说不清的四件事

### 1. 四件事与原来的绕法

| 想要的 | `nvidia.com/gpu: 1` 差在哪 | 原来怎么绕 | 绕不过去的地方 | 本文 |
|---|---|---|---|---|
| 一张显存不小于 40 GB 的卡 | 整数里没有显存 | GFD 节点标签 + `nodeAffinity` | 标签是整台节点的；一台机器混插两种卡就选不准 | 第四章 |
| 半张卡 | 整数不能写 0.5 | MIG 先切好，每种规格一个资源名；或换成 HAMi | 切法要预先定好；HAMi 要替换调度路径 | 第五章 |
| 一张卡和离它最近的网卡 | GPU 和网卡是两个互不相干的整数 | kubelet 的 Topology Manager 按 NUMA 对齐 | 只到 NUMA 一级；节点选定之后才对齐，对不上 Pod 就失败 | 第六章 |
| 跨节点走 NVLink 的一组卡 | 整数只说本节点有几张 | 在每台节点上手工配好 IMEX 服务 | 整柜共用一套静态配置，作业之间不隔离 | 第七章 |

Table: 四件事、原来的绕法与留下的缺口

四件事缺的是同一样东西：**调度器在选节点的那一刻，看得见每个设备是什么、和谁挨着、还剩多少。**

### 2. Kubernetes 的资源模型怎样走到 DRA

| 时间 | 做法 | 调度器知道什么 |
|---|---|---|
| v1.10 以前 | kubelet 内置 NVIDIA GPU 支持（`alpha.kubernetes.io/nvidia-gpu`），v1.10 弃用、v1.11 移除 | 卡数；只支持 NVIDIA |
| v1.8 Alpha、v1.10 Beta、v1.26 GA | device plugin：厂商无关的插件接口 | 卡数 |
| device plugin 时代的补丁 | 节点标签、按规格拆资源名、调度器扩展 | 卡数 + 节点级属性 |
| v1.26 Alpha | 第一版 DRA：由驱动自己的控制器决定分配 | 仍然看不懂设备，每次分配都要和驱动来回协商，慢；v1.32 移除 |
| v1.30 Alpha、v1.32 Beta、v1.34 GA | 现在的 DRA（结构化参数）：驱动发布每个设备的属性，调度器自己按条件挑 | 每个设备的属性与容量 |

Table: Kubernetes 里 GPU 资源模型的演进

第一版 DRA 失败的教训值得记住：只要「能不能分」这个判断还握在驱动手里，调度器就得一个节点一个节点地去问。现在的 DRA 让驱动只交数据，判断全部由调度器做，集群自动扩缩容这类要「假设加一台节点会怎样」的组件也才有办法模拟。

核心 API 从 v1.34 起就是 [GA](# "tip: General Availability，正式可用：K8s 特性从 Alpha、Beta 走到 GA 后默认开启、API 不再变。")；到 v1.38.0，连关掉它的特性门也删掉了。

### 3. 小结

选卡、切卡、配网卡、跨节点 NVLink，过去各有一套绕法，因为调度器手里只有一个整数。DRA 把整数换成每个设备的属性，并且把挑选交给调度器。

## 三、DRA 怎样工作

### 1. 四个对象

DRA 用四个对象代替那个整数。驱动写「有什么」，用户写「要什么」：

| 对象 | 谁创建 | 是什么 | 关键字段 |
|---|---|---|---|
| `ResourceSlice` | 驱动 | 设备清单：这台节点有哪些设备，每个设备有什么属性、多大容量 | `spec.driver`（如 `gpu.nvidia.com`）、`spec.pool`、`spec.nodeName`<br/>`spec.devices[]`：`name`、`attributes`（整数、布尔、字符串或版本号）、`capacity`（数量，如显存） |
| `DeviceClass` | 驱动的安装包或管理员 | 一类设备，如「NVIDIA 的完整 GPU，不含 MIG 切片」；请求时先按类粗筛 | `spec.selectors[].cel.expression`<br/>`spec.extendedResourceName`：让老写法 `nvidia.com/gpu: 1` 也由这一类满足 |
| `ResourceClaim` | 用户，或由模板生成 | 一次申请：要几个、哪一类、满足什么条件；分配之后记下分到了哪个设备、哪个 Pod 在用 | `spec.devices.requests[].exactly`：`deviceClassName`、`selectors`、`count`<br/>`spec.devices.constraints[]`：`matchAttribute`（几个设备的某属性必须相同）<br/>`status.allocation.devices.results[]`：分到了哪个设备<br/>`status.reservedFor`：哪个 Pod 在用 |
| `ResourceClaimTemplate` | 用户 | 申请的模板：每个 Pod 按模板自动生成一个自己的 `ResourceClaim`，Pod 删了它也删 | `spec.spec`：一份 `ResourceClaim` 的 `spec` |

Table: DRA 的四个对象

Pod 这边改两处：在 `spec.resourceClaims[]` 里声明用哪个 claim 或模板（`name` 加 `resourceClaimName` 或 `resourceClaimTemplateName`），再在容器的 `resources.claims[]` 里按 `name` 引用它。

下图是一次分配完成之后，这些对象里各写着什么。例子是一台混插的节点：`gpu-0` 到 `gpu-2` 是 24 GB 的卡，`gpu-3` 是 80 GB 的卡，Pod 要一张显存不小于 40Gi 的（完整 YAML 在第四章第 1 节）。

![DRA 四个对象与 Pod 的字段和互相引用](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-objects.svg)

**说明**：

- `ResourceClaim` 不直接指向 `ResourceSlice` 对象，`results[0]` 用 `driver`、`pool`、`device` 三个值定位到 `devices[]` 里的一项；
- `status.allocation` 记分到了哪张卡，`status.reservedFor` 记哪个 Pod 在用，后者带 Pod 的 `uid`；
- 用模板时，Pod 的 `spec` 只写模板名，生成出来的 claim 名在 `status.resourceClaimStatuses` 里；
- 容器的 `claims[0].name` 引用的是本 Pod `spec.resourceClaims[0].name`，不是 claim 对象的名字。kubelet 也是按这个名字，从容器的 `resources.claims` 找到要注入哪些设备。

> [!NOTE] 直接写 ResourceClaim 还是写模板
>
> 多数情况写模板：每个 Pod 一份自己的设备，随 Pod 生灭。直接建一个 `ResourceClaim`、让几个 Pod 都写它的名字，这几个 Pod 就共用同一个设备，claim 也要自己删。

### 2. 用 CEL 写选卡条件

「显存不小于 40Gi」这样的条件用 [CEL](# "tip: Common Expression Language，一种只能求值、不能循环的小型表达式语言，K8s 用它写校验规则和选择条件。") 表达式写，对每个候选设备求一次值，为真就算符合：

```text title="按显存选卡的 CEL 表达式"
device.capacity['gpu.nvidia.com'].memory.compareTo(quantity('40Gi')) >= 0
```

表达式里的 `device` 有四个字段：

- `device.driver`：驱动名，字符串；
- `device.attributes['<域>'].<名>`：属性，如型号 `device.attributes['gpu.nvidia.com'].productName`；
- `device.capacity['<域>'].<名>`：容量，如显存，是一个带单位的数量，所以用 `compareTo(quantity('40Gi'))` 比较，不能直接写 `>=`；
- `device.allowMultipleAllocations`：这个设备能不能被多个申请分用（第五章第 2 节）。

方括号里的「域」是驱动发布属性时用的前缀，NVIDIA 驱动是 `gpu.nvidia.com`。驱动没发布的属性，直接读会让求值出错、整个分配中止，所以健壮的写法先用 `has()` 检查属性存在。

`DeviceClass` 的条件和 `ResourceClaim` 的条件要同时满足：类做粗筛（「是 NVIDIA 的完整 GPU」），请求做细筛（「显存 ≥ 40Gi」）。

### 3. 一次分配从头到尾

DRA 的核心变化是**分配由调度器决定**。驱动只在两头出现：先发布 `ResourceSlice`；等 Pod 到了节点上，再按分配结果把设备准备好，返回 [CDI](# "tip: Container Device Interface，容器设备接口：一份声明文件，写明某个设备名对应要挂进容器的设备文件、库和 hook，容器运行时按名字照做。") 设备名，由 containerd 按名字把设备文件和驱动库挂进容器。CDI 怎样注入，[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)第四章已经讲过。

```mermaid
%% 图：DRA 的一次分配：驱动发布 ResourceSlice，调度器按属性求解，kubelet 只执行已经定好的结果
sequenceDiagram
    participant D as DRA 驱动
    participant A as API server
    participant S as kube-scheduler（DynamicResources 插件）
    participant K as kubelet
    participant C as containerd
    D->>A: 发布 ResourceSlice（每个设备的 attributes / capacity）
    Note over A: 用户提交 ResourceClaimTemplate + Pod
    A->>A: 控制器按模板为该 Pod 生成一个 ResourceClaim
    S->>A: 读 ResourceSlice、DeviceClass、ResourceClaim
    S->>S: PreFilter 校验 DeviceClass 存在
    S->>S: Filter 对每个节点求解：类条件 AND 请求条件，再看 constraints
    S->>S: Reserve 在内存里暂定结果
    S->>A: PreBind 写 claim.status（allocation 与 reservedFor），再绑定 Pod
    A->>K: Pod 到本节点
    K->>D: NodePrepareResources(claim)
    D-->>K: cdi_device_ids（k8s.gpu.nvidia.com/claim=claimUID-gpu-3）
    K->>C: CreateContainer（带上 CDI 设备名）
    Note over C: 按 CDI 声明注入设备文件、驱动库与 hook
    Note over D,K: Pod 结束后 kubelet 调 NodeUnprepareResources 清理
```

和 device plugin 的流程对照：

| | device plugin | DRA |
|---|---|---|
| 上报什么 | 资源名 + 设备 ID + 健康状态 | 每个设备的属性、容量、计数器 |
| 谁挑设备 | kubelet，在节点选定之后 | 调度器，和选节点同时 |
| 挑中的结果记在哪 | 节点上 kubelet 的 checkpoint 文件 | `ResourceClaim` 的 `status`，`kubectl get` 就能看 |
| 挑不出来时 | 节点数字够但对不齐，Pod 到了节点上才失败 | Pod 留在 Pending，换别的节点再试 |
| 怎么进容器 | `Allocate` 返回设备文件、环境变量或 CDI 名 | 只返回 CDI 设备名 |

Table: device plugin 与 DRA 在一次分配里的分工

### 4. 代价：对象更多，调度要多算

- **对象更多**：每节点一到多个 `ResourceSlice`，每个 Pod 一个 `ResourceClaim`。100 个节点、800 个单卡 Pod，至少多出 100 + 800 = 900 个对象，都要放进调度器的 [informer](# "tip: K8s 客户端在本地缓存一份对象、并监听其变更的机制，调度器靠它读集群状态。") 缓存。
- **计算更多**：device plugin 模型里，看一台节点够不够只是一次减法；DRA 要对这台节点上的候选设备逐个求 CEL 条件，再试着凑出满足全部请求和约束的组合。约束越多、每台节点的候选设备越多，要试的组合越多。调度器给每个节点的求解设了时限，默认 10 秒，超时就放弃这台节点。

`ResourceSlice` 自己也有上限：一个对象最多 128 个设备；用了第五章的计数器或设备污点，上限降到 64。设备更多时，驱动要分成几个对象发布。

### 5. 小结

驱动写 `ResourceSlice`，用户写 `ResourceClaim`，调度器把两边对上，结果写回 claim 的 `status`，驱动再照着准备设备。后面四章只改两样东西：驱动发布了哪些属性，申请里写了什么条件。

## 四、选卡：按属性挑出一张或几张

### 1. 按显存选一张卡

例子接着用第三章的混插节点：三张 24 GB 的卡，一张 80 GB 的卡。NVIDIA 的 DRA 驱动为每张完整 GPU 发布一个设备，名字形如 `gpu-0`，带这些内容：

- 属性：`type`（完整的卡是 `gpu`，MIG 实例是另外的值）、`uuid`、`productName`、`brand`、`architecture`、`cudaComputeCapability`、`driverVersion`、`cudaDriverVersion`，以及 Kubernetes 规定的标准属性 `resource.kubernetes.io/pciBusID`、`pcieRoot`、`numaNode`（第六章用）；
- 容量：`memory`，即显存。

驱动的安装包自带一个名为 `gpu.nvidia.com` 的 `DeviceClass`，选择器和下面这个一样；这里另建一个，是为了把类的写法摆出来：

```yaml title="一个只匹配完整 GPU 的 DeviceClass"
apiVersion: resource.k8s.io/v1
kind: DeviceClass
metadata:
  name: gpu-full.example.com
spec:
  selectors:
  - cel:
      expression: "device.driver == 'gpu.nvidia.com' && device.attributes['gpu.nvidia.com'].type == 'gpu'"
```

```yaml title="模板：一张显存不小于 40Gi 的卡；以及使用它的 Pod"
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  name: one-gpu-40gi
  namespace: team-a
spec:
  spec:
    devices:
      requests:
      - name: gpu
        exactly:
          deviceClassName: gpu-full.example.com
          allocationMode: ExactCount
          count: 1
          selectors:
          - cel:
              expression: "device.capacity['gpu.nvidia.com'].memory.compareTo(quantity('40Gi')) >= 0"
---
apiVersion: v1
kind: Pod
metadata:
  name: dra-probe
  namespace: team-a
spec:
  restartPolicy: Never
  resourceClaims:
  - name: gpu
    resourceClaimTemplateName: one-gpu-40gi
  containers:
  - name: probe
    image: nvidia/cuda:12.8.1-base-ubuntu24.04
    command: ["nvidia-smi", "--query-gpu=name,memory.total,uuid", "--format=csv"]
    resources:
      claims:
      - name: gpu
```

**说明**：

- `allocationMode: ExactCount` 加 `count: 1` 是「恰好一张」；另一个取值 `All` 表示「这一类的设备全要」，整机训练用它最省事。
- 模板里的请求名 `gpu`、Pod 里 `resourceClaims` 的名字 `gpu`、容器 `claims` 里的名字 `gpu` 是三处不同的名字，这里取成一样只是为了好读；容器引用的是 Pod 里那一处。
- 门槛不要写成标称容量。80 GB 的 H100 实际报 81559 MiB，约 79.6 GiB，写 `quantity('80Gi')` 会把它自己排除掉。

没有任何卡满足时，Pod 停在 Pending。把门槛改成 200Gi，实测的事件是：

```text title="实测：没有卡满足条件时的调度事件（kind，1 个控制面节点 + 1 个 worker）"
0/2 nodes are available: 1 cannot allocate all claims, 1 node(s) had untolerated taint(s). preemption: 0/2 nodes are available: 2 Preemption is not helpful for scheduling.
```

`cannot allocate all claims` 只说这台节点凑不出来，不说差在哪个条件上。排查时拿 `ResourceSlice` 里的属性和申请里的条件逐个对。

### 2. `firstAvailable`：写出第二选择

「先要一张大卡，没有就要两张小的」，用节点标签写不出来，因为卡数也跟着变了。`firstAvailable` 按顺序列几种要法，取第一种能满足的：

```yaml title="先要一张 1Ti 显存的卡，没有就要两张普通的（示例驱动，前者不存在）"
requests:
- name: gpu
  firstAvailable:              # 按顺序试，取第一个能满足的
  - name: one-big
    deviceClassName: gpu.example.com
    selectors:
    - cel:
        expression: "device.capacity['gpu.example.com'].memory.compareTo(quantity('1Ti')) >= 0"
  - name: two-normal
    deviceClassName: gpu.example.com
    count: 2
```

实测里第一种没有，落到第二种，`results` 的请求名带上了选中的是哪一种：

```text title="实测：firstAvailable 落到第二选择"
fallback	gpu/two-normal → gpu-0; gpu/two-normal → gpu-1
```

**说明**：

- 最多列 8 种。
- 顺序是在每台节点上各自试的。一台节点只能给第二选择、另一台能给第一选择时，调度器给后者打更高的分，优先选它；但这是打分，别的打分项可能盖过它。
- 程序要能在两种结果下都跑：容器里看到一张卡还是两张卡，启动脚本得自己判断。

### 3. 几张卡要在同一个 NVLink 分区

一台 8 卡机器上，8 张卡都接在 NVSwitch 上时，任意几张之间都有 NVLink，不需要选。需要选的是机器被切成几个分区的时候：[Fabric Manager](# "tip: NVIDIA 管理 NVSwitch 的守护进程：把一台机器的卡划成若干分区，同一分区内的卡经 NVSwitch 互连。") 可以把 8 张卡分成 1、2、4、8 张一组，只有同一组里的卡能互通，常见于把一台机器分给几个虚拟机租户。

要两张在同一个分区的卡，把 `count` 改成 2，再加一条约束：

```yaml title="两张卡必须在同一个 2 卡 NVLink 分区"
constraints:
- requests: ["gpu"]
  matchAttribute: "gpu.nvidia.com/partition2"
```

`matchAttribute` 要求被选中的几个设备在这个属性上取值相同。驱动 v0.5.1 默认不发布这个属性，用它有三个前提：

1. **打开特性门**：驱动的 `FabricManagerPartitioning`，Alpha，默认关闭；节点上的 Fabric Manager 还要以 `FABRIC_MODE=1` 运行。打开后每张卡带上 `partition1`、`partition2`、`partition4`、`partition8` 几个属性，值是它所在的 1、2、4、8 卡分区的编号。
2. **张数对得上**：分到的卡必须正好等于一个分区。2 张卡配 `partition2`，4 张卡配 `partition4`；对不上时调度能通过，节点上的 `NodePrepareResources` 失败。
3. **节点上没有不带约束的整卡申请**：打开特性门后，不写 `matchAttribute` 的多卡 claim 也要正好落在一个分区上，否则同样准备失败。

### 4. 老写法不改，也能走 DRA

集群里几百份 YAML 写的都是 `nvidia.com/gpu: 1`，不可能一次改完。`DeviceClass` 的 `extendedResourceName` 就是为它们准备的：填上 `nvidia.com/gpu`，调度器看到 Pod 请求这个名字、节点上又没有 device plugin 上报它，就去这一类里挑设备，并且替 Pod 生成一个 claim。

```text title="实测：Pod 只写 example.com/gpu: 1，调度器生成了 claim"
NAME                                 STATE                AGE
old-style-extended-resources-htb8t   allocated,reserved   1s
```

Pod 的 `status.extendedResourceClaimStatus` 里记着这个 claim 的名字，以及哪个容器的哪个资源名对应哪个请求。

**说明**：

- NVIDIA 驱动的安装包里，`gpu.nvidia.com` 这个类默认就写着 `extendedResourceName: nvidia.com/gpu`。
- 老写法仍然只能要个数；要写条件，还得用 claim。
- 节点的 `status.allocatable` 里**没有** `nvidia.com/gpu` 这一行（实测里也没有 `example.com/gpu`）。靠它算总卡数的看板和脚本会以为这台节点没有 GPU，要改成数 `ResourceSlice` 里的设备。

### 5. 小结

一张卡用 CEL 选，几张卡之间的关系用 `matchAttribute` 写，备选用 `firstAvailable` 列，老 YAML 靠 `extendedResourceName` 接过来。能写什么条件，取决于驱动发布了什么属性。

## 五、切卡：一张卡分给几个 Pod

[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)讲过两种切法：MIG 在硬件上切开，HAMi 按显存数量记账。两种在 DRA 里各有一个对应的表达，都在 v1.38 GA。

### 1. 可分区设备：用共享计数器描述重叠的切法

MIG 的难处在于切法互相重叠：一张 80 GB 的 H100 可以整张当 `7g.80gb`，也可以切成两个 `3g.40gb`，但不能同时。device plugin 只能上报「现在已经切好的」；DRA 让驱动把**所有可能的切法**都作为设备发布出去，再用计数器说明它们抢的是同一批东西。

- **共享计数器**（`sharedCounters`）：每张卡一组，写着这张卡总共有多少。NVIDIA 驱动给每张卡建一组 `gpu-0-counter-set`，里面有 `memory`、`multiprocessors` 等总量，还有 `memory-slice-0` 到 `memory-slice-7` 八个计数器，每个初值为 1。
- **消耗**（`consumesCounters`）：每个候选设备写着自己要用掉多少。`3g.40gb` 从第 0 个显存 slice 开始放，就消耗 `memory-slice-0` 到 `memory-slice-3` 各 1。

调度器每分出一个设备，就从计数器里扣掉它的消耗；哪个候选设备要的计数器不够了，哪个就不能再选。下图是分出一个 `3g.40gb` 之后的样子：

![共享计数器：分出 3g.40gb 之后，哪些切法还能选](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-shared-counters.svg)

**说明**：

- `@` 后面是起始的显存 slice。同一个规格放在不同位置，是不同的候选设备。
- `7g.80gb` 只缺前四个 slice，但缺一个就不能选。
- 图里只画了按显存 slice 的部分，省略了 `1g.20gb` 等规格和其他计数器。

用真实的 MIG 之前，先用示例驱动看一次记账。它把一张 80Gi 的卡报成三个设备：两个 40Gi 的一半，和一张完整的：

```text title="实测：先分出一半，整卡就要等"
half-card	gpu → gpu-0-partition-0        # 先要一半，分到
full-card Pending                          # 再要整卡：计数器只剩 40Gi，不够
half-card 删掉之后：
full-card	gpu → gpu-0-full               # 计数器还回来，整卡才分得出去
```

NVIDIA 驱动这一侧，由特性门 `DynamicMIG`（Alpha，默认关闭）接上：Pod 分到某个 `3g.40gb`，驱动才在卡上把它真正切出来，Pod 结束后再撤掉。申请时按 `profile` 选：

```yaml title="要一个 3g.40gb 的 MIG 实例"
requests:
- name: mig
  exactly:
    deviceClassName: mig.nvidia.com
    selectors:
    - cel:
        expression: "device.attributes['gpu.nvidia.com'].profile == '3g.40gb'"
```

打开它之前要知道四件事：

1. A100 要事先打开 MIG 模式（打开要重置 GPU），否则驱动只发布整卡；
2. 它和驱动的 `MPSSupport`、`PassthroughSupport`、`NVMLDeviceHealthCheck` 三个特性门不能同时开，所以开了动态切分就没有基于 NVML 的健康检查；
3. MIG 自己的硬件约束不变，碎片照样有：图里如果先分出去的是 `1g.10gb@0`，`4g.40gb` 就放不下了；
4. 候选设备变多，`ResourceSlice` 也变多：一张卡单是图里这几种规格就有 14 个候选，8 张卡过百。

### 2. 可消耗容量：按 GB 分给几个 Pod

另一种切法不关心硬件边界，只关心总量：一张 80 GB 的卡，几个小服务各要多少 GB，加起来不超过 80 就行。做法是驱动把设备标成 `allowMultipleAllocations: true`，申请里写要多少容量：

```yaml title="从一张卡里要 30Gi 显存"
requests:
- name: gpu
  exactly:
    deviceClassName: gpu.nvidia.com
    capacity:
      requests:
        memory: 30Gi
```

每次分配从余量里扣。三个 Pod 各要 30Gi，第三个就放不下（示例驱动实测，同样是一张 80Gi 的卡）：

![可消耗容量：三个 Pod 各要 30Gi](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-consumable-capacity.svg)

**说明**：

- 同一个设备出现在几个 claim 的分配结果里，每一份带自己的 `shareID` 和 `consumedCapacity`。
- 驱动可以用 `requestPolicy` 规定能要多少：默认值、允许的几档，或者最小值、最大值和步长。没写容量的申请按默认值算。
- NVIDIA 驱动由特性门 `ConsumableShares`（Alpha，默认关闭）接上，三种用法：`unlimited`（不限份数）、`N`（最多 N 份）、`memory`（按显存扣，最小 1Mi）。`memory` 用法下，申请里不写容量，默认就是要整张卡。

> [!IMPORTANT] 扣的是账，不是显存
>
> 可消耗容量只保证调度器不会把一张卡分超。容器跑起来之后，一个进程用了多过它申请的显存，DRA 不拦。要拦，得靠 MIG 的硬件边界、MPS 的显存上限，或者 HAMi 的拦截库，三者的区别见[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)。vLLM 这类引擎还要自己把 `--gpu-memory-utilization` 压到申请的份额以内。

### 3. 两种切法怎样选

| | 可分区设备（共享计数器） | 可消耗容量 |
|---|---|---|
| 切出来的是什么 | 若干个固定规格的设备，彼此可能重叠 | 同一个设备的若干份 |
| 用户怎么要 | 按规格选，如 `3g.40gb` | 写数量，如 `memory: 30Gi` |
| 谁来隔离 | 硬件（MIG） | DRA 不管，另找 MPS 或引擎自己限制 |
| 适合 | 有 [SLA](# "tip: Service Level Agreement，服务等级约定，如 P99 延迟不超过 200 ms、可用性 99.9%。") 的服务、不同租户 | 互相信任的小服务、开发环境 |

Table: DRA 的两种切法

### 4. 小结

重叠的切法用共享计数器记账，按量分用可消耗容量记账。两种都在 Kubernetes 里 GA，NVIDIA 驱动这边都还是 Alpha。生产环境切卡，目前仍以 MIG Manager 加 device plugin，或者 HAMi 为主。

## 六、GPU 与网卡成对

### 1. 为什么要成对

跨节点通信时，GPUDirect RDMA 让网卡直接读写显存。GPU 和网卡挂在同一个 [PCIe 根](# "tip: PCIe root complex，CPU 上引出一棵 PCIe 设备树的端口。同一个根下的两个设备之间传数据，不用绕过 CPU 之间的互连。")下，数据走最短的路；不在同一个根下，就要绕过 CPU，很多平台上 NCCL 会干脆不用 GPUDirect RDMA，先拷到主机内存再发。原理见[《RDMA 进容器》](/rdma-networking-in-containers.html)。

DRANET 仓库里有两组公开的对照（官方数据，不是本文测的）：

| 环境 | 成对 | 不成对 | 差别 |
|---|---|---|---|
| AWS p4d（A100），每个 Pod 1 张 GPU + 1 张 EFA 网卡 | 同一个 PCIe 根：约 11.35 GB/s，用上了 GPUDirect RDMA | 跨 PCIe 根：约 6.04 GB/s，没有用上 | 1.9 倍 |
| Azure H100，4 张 GPU + 4 张网卡 | 同一个 NUMA 节点：每步 55.496 ms | 跨 NUMA 节点：每步 60.951 ms | 快约 9% |

Table: GPU 与网卡成对和不成对的差别（来源：DRANET v1.6.0 仓库的 EKS、AKS 示例）

不是每个作业都要操心这件事。**整机训练不用**：8 张 GPU 和 8 张网卡都给了同一个 Pod，由 NCCL 自己按拓扑挑最近的，申请写 `allocationMode: All` 就行。要成对的是一台节点拆给几个 Pod 用的时候，比如 1 张 GPU 配 1 张网卡的推理 worker：分错了，程序自己没法补救。

### 2. 一条约束把两个驱动的设备对上

GPU 由 NVIDIA 的驱动发布，网卡由另一个驱动发布，两边互不认识。能对上，是因为 Kubernetes 规定了几个标准属性名，两个驱动都照着填：`resource.kubernetes.io/pcieRoot` 是设备所在的 PCIe 根，`resource.kubernetes.io/numaNode` 是所在的 NUMA 节点。申请里写一条 `matchAttribute`，要求两个设备的这个属性相同：

```yaml title="一张 GPU 和同一个 PCIe 根下的一张网卡"
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  name: gpu-with-nearest-nic
spec:
  spec:
    devices:
      requests:
      - name: gpu
        exactly: {deviceClassName: gpu.nvidia.com}
      - name: nic
        exactly: {deviceClassName: rdma-nic}     # 自建的类：DRANET 发布的、支持 RDMA 的网卡
      constraints:
      - requests: [gpu, nic]
        matchAttribute: resource.kubernetes.io/pcieRoot
```

调度器先定下一张 GPU，再逐张试网卡，属性不等就换下一张；网卡全不行，就退回去换一张 GPU。下图的设备和两个结果来自实测：4 张模拟 GPU 和 4 张模拟网卡，故意让两边 PCIe 根的次序相反。

![GPU 与网卡按 pcieRoot 配对：不写约束与写约束](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-gpu-nic-pairing.svg)

**说明**：

- 不写约束时，两个请求各挑第一个空闲的，`gpu-0` 配了 `nic-0`，不在一个根下。Pod 照常运行，只是慢，没有任何报错。
- 写了约束，结果是 `gpu-0` 配 `nic-3`。
- **没有这个属性的设备不会被选中**。网卡驱动没填 `pcieRoot`，带约束的 Pod 会一直 Pending。
- 一条约束里点到的**所有**设备都要取同一个值。要 2 对，不能把 `count` 改成 2，那会要求 4 个设备都在同一个根下；要写 4 个请求（`gpu-a`、`nic-a`、`gpu-b`、`nic-b`）和 2 条约束，每条管一对。

`pcieRoot` 填得出来，前提是操作系统看得到真实的 PCIe 拓扑。裸机没有问题，云上要看虚拟机把拓扑透出来多少：

| 环境（DRANET v1.6.0 的示例） | 网卡有没有 `pcieRoot` | 怎么配对 |
|---|---|---|
| AWS EKS，p4d | 有；每个根下 2 张 GPU、1 张 EFA | `matchAttribute` |
| OCI，GB200 | 有 | `matchAttribute` |
| Azure AKS，GB300（网卡是虚拟机里的 VF） | 没有 | 按 `numaNode` 或设备编号写条件，手工对应 |

Table: 几种云环境里 pcieRoot 能不能用

EKS 那一行还说明一件事：两张 GPU 共用一张网卡时，同一个根下只有第一个 Pod 配得成对，第二个会 Pending。约束写得越严，能放下的 Pod 可能越少。

### 3. 网卡怎样进 Pod：DRANET

GPU 进容器只要挂设备文件，网卡还要多做一步：把网络接口移进 Pod 的网络命名空间。[DRANET](# "tip: Kubernetes SIG Network 下的项目，一个用 DRA 分配网卡的驱动，驱动名 dra.net。") 是社区的网卡 DRA 驱动，每台节点跑一个，驱动名 `dra.net`。它给每张网卡发布 `ifName`、`rdma`、`rdmaDevice`、`pciAddress` 等属性，再加上标准属性 `pcieRoot` 和 `numaNode`。上一节用到的类就按 `rdma` 筛：

```yaml title="只匹配支持 RDMA 的网卡"
apiVersion: resource.k8s.io/v1
kind: DeviceClass
metadata:
  name: rdma-nic
spec:
  selectors:
  - cel:
      expression: "device.driver == 'dra.net' && has(device.attributes['dra.net'].rdma) && device.attributes['dra.net'].rdma"
```

和[《RDMA 进容器》](/rdma-networking-in-containers.html)里的 Multus 加 device plugin 对照：

![网卡进 Pod 的两种做法：Multus 加 device plugin，与 DRANET](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-nic-two-ways.svg)

**说明**：

- 左边要两套机制配合：device plugin 分设备文件，Multus 调 CNI 分接口，靠 `resourceName` 注解把两边说成同一张卡。右边是一个组件做完。
- DRANET 不是 CNI 插件，Pod 的默认网络 `eth0` 仍由原来的 CNI 负责。它通过 [NRI](# "tip: Node Resource Interface，containerd 与 CRI-O 的插件接口：在建沙箱、建容器等时刻调用插件，让插件修改容器配置。") 在建沙箱时把网卡移进去，所以 containerd 要打开 NRI。
- 默认是把整张网卡移进 Pod，宿主机上就看不到它了；也可以配成 [IPVLAN](# "tip: Linux 的虚拟网卡类型：几个虚拟接口共用一张物理网卡的 MAC 地址，各有自己的 IP。")，网卡留在宿主机，几个 Pod 共用。

网卡这一侧的 DRA 驱动不止 DRANET 一个。用 SR-IOV 的集群可以看 `dra-driver-sriov`（同在 Network Plumbing 工作组，要求 Kubernetes 1.34+）：它把 [VF](# "tip: Virtual Function，SR-IOV 从一张物理网卡上切出来的虚拟网卡，有自己的 PCI 地址，可以单独给一个 Pod。") 作为设备发布，既能自己接网卡，也能交给 Multus 接。

> [!NOTE] Multus 也能读 DRA 的分配结果
>
> 已经用 Multus 的集群不必全换。Multus v4.3.2 支持从 DRA 取设备（`pkg/draclient/draclient.go`，用法见 `docs/how-to-use.md` 的 DRA 一节，要求 Kubernetes 1.34+ 与 `resource.k8s.io/v1`）：NAD 上照样写 `resourceName` 注解；Multus 读完 kubelet 的设备分配后，再按 Pod 的 `status.resourceClaimStatuses` 取每个 `ResourceClaim` 的分配结果，到本节点的 `ResourceSlice` 里查被分到的设备，设备属性 `k8s.cni.cncf.io/resourceName` 与 NAD 注解相等时，把同一设备的 `k8s.cni.cncf.io/deviceID` 属性当作 `deviceID` 传给 CNI。落到部署上有三点：
>
> 1. DRA 网卡驱动必须在 `ResourceSlice` 上为每个网络设备发布这两个属性；
> 2. 没有这两个属性的设备（例如同一个 Pod 里的 GPU claim）被跳过，device plugin 那条路的分配结果不受影响；
> 3. Multus 的 ClusterRole 要能 get / list `resource.k8s.io` 下的 `resourceclaims` 与 `resourceslices`（v4.3.2 的 `deployments/*.yml` 里有这两条规则）。

### 4. 怎么查

1. **两边的属性有没有**：`kubectl get resourceslice -o yaml`，看 GPU 和网卡两个驱动的设备是不是都有 `resource.kubernetes.io/pcieRoot`，取值格式是否一样。
2. **分到的是不是一对**：看 claim 的 `status.allocation.devices.results`，拿两个设备名回到 `ResourceSlice` 里比 `pcieRoot`。
3. **NCCL 用没用上**：日志里的网络类型带不带 `GDRDMA`。成对了却没有，问题在驱动或 `NCCL_NET_GDR_LEVEL`，不在分配。

### 5. 小结

两个驱动填同一个标准属性，申请里用 `matchAttribute` 要求相等，调度器就能把 GPU 和网卡成对分出来。前提是 GPU 和网卡都走 DRA：GPU 还由 device plugin 分的话，这条约束没有地方可写。

## 七、整柜 NVLink：ComputeDomain

### 1. 物理上连着，还不能用

GB200 NVL72 这样的整柜系统，把 18 台节点、72 张 GPU 接在同一组 NVLink Switch 上。物理上，任意两张卡之间都有 NVLink，不管在不在一台节点里。但一个进程要读写**另一台节点**上的显存，还缺两样软件条件：

- **IMEX 守护进程**：IMEX（Internode Memory Exchange，节点间内存交换）负责把一台节点上导出的显存，让另一台节点能映射进来。参与的每台节点都要跑 `nvidia-imex`，并且互相知道对方的地址。
- **IMEX 通道**：一个设备文件 `/dev/nvidia-caps-imex-channels/chan0`。容器里有它，进程才有权导出和映射。它也是隔离边界：不在同一个域里的作业，拿到通道也映射不到对方的显存。

缺了这两样，程序不会都报错：NCCL 发现走不了 NVLink，会退到网卡，只是慢得多。

原来的做法是给整柜静态配一份成员名单，所有作业共用一个域。NVIDIA 的 DRA 驱动用 `ComputeDomain` 换成**每个作业一个域，跟着 Pod 建、跟着 Pod 撤**。

### 2. 一个作业的域怎样建起来

用户写一个 `ComputeDomain`，驱动的控制器替它生成一个 `ResourceClaimTemplate`，worker Pod 引用这个模板来要通道：

```yaml title="一个 ComputeDomain，和引用它的 worker"
apiVersion: resource.nvidia.com/v1beta1
kind: ComputeDomain
metadata:
  name: train-job
spec:
  numNodes: 0                       # 已弃用，写 0：成员由 Pod 落在哪里决定
  channel:
    resourceClaimTemplate:
      name: train-job-channel       # 控制器会建出这个名字的模板
---
# worker 的 Pod 模板（节选）
spec:
  containers:
  - name: worker
    resources:
      limits:
        nvidia.com/gpu: 4           # GPU 仍由 device plugin 分
      claims:
      - name: channel
  resourceClaims:
  - name: channel
    resourceClaimTemplateName: train-job-channel
```

建域的次序和直觉相反：先有 Pod 落到节点上，才有守护进程。

```mermaid
%% 图：ComputeDomain 的建立次序：先调度 worker，再由它带出守护进程，凑齐后放行
sequenceDiagram
    participant U as 用户
    participant CT as compute-domain 控制器
    participant S as kube-scheduler
    participant N as 节点上的驱动插件
    participant I as nvidia-imex 守护进程
    participant W as worker Pod
    U->>CT: 创建 ComputeDomain
    CT->>CT: 建 ResourceClaimTemplate 和 DaemonSet（此时没有节点匹配）
    U->>S: 提交引用该模板的 worker
    S->>N: worker 调度到节点，kubelet 调 NodePrepareResources
    N->>N: 给本节点打标签 resource.nvidia.com/computeDomain
    Note over I: DaemonSet 的 nodeSelector 命中，守护进程起在这台节点
    I->>I: 与同域其他节点的守护进程互相连接
    N->>N: 守护进程未就绪时，准备一直不通过，worker 停在 ContainerCreating
    I-->>N: 就绪
    N-->>W: 注入 chan0，worker 启动
    Note over W,I: worker 全部结束后，标签、守护进程随之撤掉
```

建好之后，机柜里是这个样子：

![ComputeDomain 在机柜里建出来的东西](/img/in-post/dra-gpus-slices-nics-and-nvlink-domains-compute-domain.svg)

**说明**：

- 两台节点同属一个作业，各有一个守护进程和同一个域的通道；第三台节点没有这个作业的 Pod，什么都不起。
- GPU 本身仍然写 `nvidia.com/gpu: 4`，由 device plugin 分。`ComputeDomain` 只管通道，两者可以一起用。
- `allocationMode` 默认 `Single`，注入一个通道，够一个作业用；`All` 把全部通道都给它。

### 3. 与拓扑调度的分工

`ComputeDomain` 跟着 Pod 走，**不负责把 Pod 放进同一个机柜**。worker 被调度到两个机柜，域照样建起来，但跨机柜的那部分没有 NVLink 可用。把 Pod 收进一个机柜是调度器的事：节点上的标签 `nvidia.com/gpu.clique` 标着它属于哪个 NVLink 域，由 GFD 打上，拓扑感知调度按这个标签分组。做法见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。

| | 拓扑调度 | ComputeDomain |
|---|---|---|
| 回答的问题 | 这组 Pod 放哪几台节点 | 放好之后，它们怎样互相访问显存 |
| 依据 | 节点标签 `nvidia.com/gpu.clique` | Pod 实际落在哪里 |
| 没有它会怎样 | 域跨了机柜，一部分走网卡 | 在同一个机柜，也走不了跨节点 NVLink |

Table: 整柜 NVLink 需要的两件事

### 4. 部署要求与排障

- 硬件是 GB200 / GB300 NVL72 这一类带多节点 NVLink 的系统；普通 8 卡服务器用不上这一章。
- Kubernetes 1.32 以上，驱动说明推荐 1.34.2 以上；GPU 驱动不低于 570.158.01。
- 宿主机上自带的 `nvidia-imex.service` 要禁用，守护进程由驱动来起。要继续用宿主机上的那一份，把 Helm 值 `resources.computeDomains.imex.mode` 设成 `hostManaged`，驱动就不再为每个作业建 DaemonSet。

worker 停在 `ContainerCreating` 时，按次序看：节点有没有 `resource.nvidia.com/computeDomain` 标签；这台节点上的守护进程 Pod 有没有起来；`kubectl get computedomain -o yaml` 的 `status` 里各节点是否就绪。进了容器，先看 `/dev/nvidia-caps-imex-channels/` 下有没有 `chan0`，再跑一次 `nvbandwidth` 的多节点用例。

### 5. 小结

整柜 NVLink 要两件事都做到：拓扑调度把 Pod 收进同一个机柜，`ComputeDomain` 给它们起守护进程、发通道。它是 NVIDIA DRA 驱动里目前唯一正式支持的部分。

## 八、现在该不该用

### 1. Kubernetes 这一侧：主要功能都已 GA

| 特性 | 特性门 | v1.38.0 状态 | 本文 |
|---|---|---|---|
| 核心 API（四个对象、CEL 选择器、`matchAttribute`） | 无（始终启用） | GA | 第三、四、六章 |
| 按优先顺序列多种要法（`firstAvailable`） | `DRAPrioritizedList` | GA | 第四章 |
| 老写法 `nvidia.com/gpu: 1` 走 DRA | `DRAExtendedResource` | GA | 第四章 |
| 分区设备的计数器记账 | `DRAPartitionableDevices` | GA | 第五章 |
| 一个设备被多个 claim 各取一部分容量 | `DRAConsumableCapacity` | GA | 第五章 |
| 设备污点与容忍 | `DRADeviceTaints` | GA | 本节下文 |
| claim 里的设备状态 | `DRAResourceClaimDeviceStatus` | GA | — |
| 跳过节点侧的准备与清理 | `DRAOptionalNodeOperations` | Beta，默认开启 | — |
| PodGroup 级 claim（与 gang scheduling 相关） | `DRAWorkloadResourceClaims` | Beta，默认关闭 | — |
| 抢占占着 DRA 设备的低优先级 Pod | `DRAPreemption` | Alpha | 第 3 节 |
| 派生属性（用 CEL 从别的属性算出来的虚拟属性） | `DRADerivedAttributes` | Alpha | — |
| 兼容性组（`compatibilityGroups`） | `DRADeviceCompatibilityGroups` | Alpha | — |
| 资源池状态查询 | `DRAResourcePoolStatus` | Alpha | — |

Table: 与本文有关的 DRA 特性在 Kubernetes v1.38.0 的状态

设备污点是节点污点的缩小版：一张卡有问题时，驱动或管理员只给这个设备打污点，新的申请就避开它，同一台节点上其余的卡照常用。device plugin 只能把坏卡报成不健康、让总数减一，说不出是哪一张、为什么。

### 2. 驱动这一侧：两半成熟度不同

NVIDIA DRA 驱动 v0.5.1 的说明把自己分成两半：

| 部分 | 官方说法 | 默认开关 | 对应本文 |
|---|---|---|---|
| `ComputeDomain` | 正式支持（Officially supported） | 开 | 第七章 |
| GPU 分配 | 可以试用，尚未正式支持（not yet officially supported） | 关；要显式设 `gpuResourcesEnabledOverride=true` | 第四、六章 |
| 其中的 `DynamicMIG`、`ConsumableShares`、`FabricManagerPartitioning` | Alpha 特性门 | 关 | 第五章、第四章第 3 节 |

Table: NVIDIA DRA 驱动 v0.5.1 各部分的成熟度

GPU Operator v26.7.3 里，GPU 走 DRA 要换成一个单独的 `GPUCluster` 对象（`nvidia.com/v1alpha1`）来部署，Helm 值 `gpuCluster.deployCR` 默认 `false`，注释写着 experimental；它和默认路径的 `ClusterPolicy` 互斥。

> [!NOTE] 其他厂商
>
> AMD 的 DRA 驱动 k8s-gpu-dra-driver 在 2026 年 5 月发布了 v1.0.0（最新是 v1.0.1），AMD GPU Operator 可以用它代替 device plugin。对象和写法与本文一样，换的是驱动名、类名和属性名。

### 3. 换过去之前要核对的四件事

1. **同一批卡只能有一个主人。** device plugin 和 DRA 驱动各自上报、互不知情，同一张卡会被分两次。要并存，就按节点池分开：一部分节点只跑 device plugin，另一部分只跑 DRA。GPU Operator 用两个对象互斥来防止这件事，自建的集群要自己保证。
2. **抢占会失效。** v1.38 默认情况下，高优先级 Pod 缺的是 DRA 设备时，调度器不会去赶走占着设备的低优先级 Pod；第四章的事件里 `Preemption is not helpful for scheduling` 就是这个意思。靠优先级抢卡的集群，要用 Kueue 这类在作业层面做抢占的组件，或者等 `DRAPreemption`。
3. **配额要换写法。** ResourceQuota 里原来写 `requests.nvidia.com/gpu`，走 claim 的申请不算在里面，要按类写 `gpu.nvidia.com.deviceclass.resource.k8s.io/devices`。
4. **周边组件跟没跟上。** 看板数 `allocatable` 会数不到（第四章第 4 节）；调度和扩缩容组件的情况见下表。

| 组件 | 对 DRA 的支持 |
|---|---|
| Kueue v0.21.2 | 配额按 `DeviceClass` 映射到资源名计算；老写法、`firstAvailable`、共享计数器、可消耗容量都是 Beta，默认开启。除整机要网卡这类被排除的类以外，不支持 `allocationMode: All` |
| Volcano v1.16.1 | 复用 kube-scheduler 的 `DynamicResources` 插件，在 predicates 插件里打开 |
| KAI Scheduler v0.22.0 | 调度时把选好的设备写进它自己的 `BindRequest`，再由 Binder 写回 `ResourceClaim` 的 status |
| Cluster Autoscaler 1.36.2 | 默认支持节点本地的设备；要求一个节点组里各节点的设备完全相同；能不能从 0 台扩起，看云厂商的实现 |

Table: 调度与扩缩容组件对 DRA 的支持

### 4. 决策树

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：该不该用 DRA：先看硬件，再看有没有 device plugin 写不出来的需求
flowchart TB
    Q1{"硬件是整柜 NVLink<br/>（GB200 / GB300 NVL72），作业要跨节点？"}
    A1["<b>现在就用 ComputeDomain</b><br/>• 装 DRA 驱动，GPU 插件保持默认关闭<br/>• GPU 仍由 device plugin 分<br/>• 配合按 gpu.clique 的拓扑调度"]
    Q2{"有没有 device plugin<br/>写不出来的需求？"}
    A2["<b>留在 device plugin</b><br/>• 整机训练、同型号节点池<br/>• GFD 标签选节点，MIG 或 HAMi 切卡"]
    Q3{"能不能单独划出一个节点池？"}
    A3["<b>在这个池里试 DRA</b><br/>• 1 GPU + 1 网卡成对的推理 worker<br/>• 混卡节点按显存选<br/>• 核对抢占、配额、看板"]
    A4["<b>先在测试集群验证</b><br/>• 等 NVIDIA 正式支持 GPU 分配<br/>• 业务 YAML 不用提前改：老写法以后也能接过来"]
    Q1 -->|"是"| A1
    A1 -->|"GPU 的分配方式，继续往下看"| Q2
    Q1 -->|"否"| Q2
    Q2 -->|"没有"| A2
    Q2 -->|"有：按卡选、成对、按需切"| Q3
    Q3 -->|"能"| A3
    Q3 -->|"不能"| A4
    classDef q fill:#e3f2fd,stroke:#1565c0;
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef wait fill:#fff3e0,stroke:#ef6c00;
    class Q1,Q2,Q3 q;
    class A1,A2 ok;
    class A3,A4 wait;
```

生产训练集群不要把 DRA 当作分配 GPU 的唯一路径：整机作业本来就用不上按属性选卡，换过去只多了抢占和配额上的麻烦。

### 5. 小结

API 已经稳定，差的是驱动。整柜 NVLink 现在就用 `ComputeDomain`；分配 GPU 仍以 device plugin 为主，确实需要成对或按卡选的，划一个节点池先用起来。

## 九、实践：在 kind 里跑一遍 DRA

这一章不需要 GPU。kind 起一个 Kubernetes v1.38.0 集群（1 个控制面节点加 1 个 worker），装上社区的示例驱动 dra-example-driver v0.5.0，它往 `ResourceSlice` 里写模拟的 GPU 和网卡，也真的走 CDI 往容器里注入环境变量。需要 docker、kind、kubectl、helm、jq。kind 没有发布 v1.38.0 的节点镜像，要先自己构建一次。

一条命令跑完全部步骤，结束后删掉集群：

```bash title="从建集群到清理"
kind build node-image --type release v1.38.0 --image kindest/node:v1.38.0
./run.sh
```

### 1. 看驱动发布了什么

```bash
kubectl get resourceslice -o json | jq '.items[0].spec'
```

4 张模拟 GPU，每张 80Gi。实测输出里的第一个设备（节选）：

```json title="实测：ResourceSlice 里的一个设备（节选）"
{
  "devices": [
    {
      "allowMultipleAllocations": false,
      "attributes": {
        "driverVersion": { "version": "1.0.0" },
        "index": { "int": 0 },
        "model": { "string": "LATEST-GPU-MODEL" },
        "resource.kubernetes.io/pcieRoot": { "string": "pci0000:00" },
        "uuid": { "string": "gpu-1f2f6d7b-1e30-cf23-bdf8-4ccbb7f12582" }
      },
      "capacity": {
        "compute": { "value": "100" },
        "memory": { "value": "80Gi" }
      },
      "name": "gpu-0"
    }
  ],
  "driver": "gpu.example.com",
  "nodeName": "dra-lab-worker",
  "pool": { "generation": 1, "name": "dra-lab-worker", "resourceSliceCount": 1 }
}
```

属性的值都带类型：`version`、`int`、`string`。写 CEL 时按类型比较，`driverVersion` 是版本号，不能当字符串比大小。

### 2. 按显存选一张，看分配结果

申请写「不小于 40Gi」，Pod 起来之后看 claim：

```bash
kubectl apply -f 1-select.yaml
kubectl get resourceclaim -o json | jq '.items[0].status'
```

```json title="实测：ResourceClaim 的 status（省去 nodeSelector）"
{
  "allocation": {
    "allocationTimestamp": "2026-12-30T12:27:46Z",
    "devices": {
      "results": [
        { "device": "gpu-0", "driver": "gpu.example.com", "pool": "dra-lab-worker", "request": "gpu" }
      ]
    }
  },
  "reservedFor": [
    { "name": "pick-40gi", "resource": "pods", "uid": "fc1ec461-3c8b-4af5-9ff0-78c4e8d402e4" }
  ]
}
```

这就是第三章对象图里 `ResourceClaim` 的下半部分。容器里能看到驱动注入的 `GPU_DEVICE_0=gpu-0`，说明从分配到注入整条链是通的。

### 3. 各步的结果

| 步骤 | 配置 | 实测结果 | 对应 |
|---|---|---|---|
| 门槛改成 200Gi | `1-select-200gi.yaml` | Pending，`cannot allocate all claims` | 第四章第 1 节 |
| 第一选择不存在 | `2-first-available.yaml` | 落到 `two-normal`，分到 `gpu-0`、`gpu-1` | 第四章第 2 节 |
| 老写法 | `3-extended-resource.yaml` | 自动生成 claim；节点 `allocatable` 里没有 `example.com/gpu` | 第四章第 4 节 |
| 先要一半，再要整卡 | `4-partition-*.yaml` | 整卡 Pending；删掉一半之后分到 `gpu-0-full` | 第五章第 1 节 |
| 三个 Pod 各要 30Gi | `5-capacity.yaml` | 两个 Running，一个 Pending | 第五章第 2 节 |
| GPU 加网卡，不写约束 | `6-pair-free.yaml` | `gpu-0` + `nic-0`，不同根 | 第六章第 2 节 |
| GPU 加网卡，写约束 | `6-pair-aligned.yaml` | `gpu-0` + `nic-3`，同根 | 第六章第 2 节 |

Table: 示例驱动上各步的配置与实测结果

### 4. 有 GPU 时接着做

- **选卡**：在单独的测试集群上装 NVIDIA DRA 驱动，打开 GPU 分配，跑第四章第 1 节的 Pod。看 `nvidia-smi` 是不是只列出一张卡、型号和 `ResourceSlice` 里的 `productName` 是否一致。不要在正跑着 device plugin 的节点上装。
- **成对**：节点上有 RDMA 网卡时再装 DRANET，用第六章第 2 节的模板各跑一次有约束、没约束的 `nccl-tests`，比带宽，并看 NCCL 日志里有没有 `GDRDMA`。

```bash title="装 NVIDIA DRA 驱动并打开 GPU 分配（测试集群）"
helm install dra-driver-nvidia-gpu \
  oci://registry.k8s.io/dra-driver-nvidia/charts/dra-driver-nvidia-gpu --version 0.5.1 \
  -n dra-driver-nvidia-gpu --create-namespace \
  --set gpuResourcesEnabledOverride=true
```

这两步本文没有跑过，只给做法。

## 十、本文小结

### 1. 要点回顾

- **DRA 换掉的是数据模型**：驱动用 `ResourceSlice` 写每个设备的属性和容量，用户用 `ResourceClaim` 写条件，调度器在选节点的同时挑好设备，结果记在 claim 的 `status` 里；驱动不参与挑选，只按结果返回 CDI 设备名。
- **四件事的写法**：

| 想要的 | 申请里写什么 | 驱动要先做什么 |
|---|---|---|
| 显存够大的卡 | `selectors` 里的 CEL 条件；备选写 `firstAvailable` | 发布 `memory` 等容量和属性 |
| 半张卡 | 按 `profile` 选切片，或 `capacity.requests` 写数量 | 共享计数器（`DynamicMIG`）或允许多次分配（`ConsumableShares`） |
| 卡和最近的网卡 | 两个请求 + 一条 `matchAttribute: resource.kubernetes.io/pcieRoot` | 两个驱动都发布 `pcieRoot` |
| 跨节点 NVLink 的一组卡 | 引用 `ComputeDomain` 生成的模板要一个通道 | 装 `ComputeDomain` 部分；拓扑调度另外负责放进同一个机柜 |

Table: 四件事在 DRA 里的写法与前提

- **记账不等于隔离**：可消耗容量只防止分超，运行时超用要靠 MIG、MPS 或 HAMi。
- **成熟度分两半**：Kubernetes 的主要功能在 v1.38 都已 GA；NVIDIA 驱动只有 `ComputeDomain` 正式支持，分配 GPU 还没有。
- **换过去之前**：同一批卡只能归 device plugin 或 DRA 之一；默认没有抢占；配额和看板都要改写法。

### 2. 本篇涉及的源码与 CRD 位置

| 位置 | 看什么 |
|---|---|
| kubernetes `staging/src/k8s.io/api/resource/v1/types.go` | `ResourceSliceSpec` / `Device`（`Attributes`、`Capacity`、`ConsumesCounters`、`AllowMultipleAllocations`、`Taints`）、`DeviceClassSpec`（`Selectors`、`ExtendedResourceName`）、`DeviceRequest`（`Exactly` / `FirstAvailable`）、`DeviceConstraint`（`MatchAttribute` / `DistinctAttribute`），以及各项数量上限 |
| kubernetes `pkg/scheduler/framework/plugins/dynamicresources/dynamicresources.go` | `PreFilter`、`Filter`、`Score`（`firstAvailable` 的打分）、`Reserve`、`PreBind`；`cannot allocate all claims` 出自这里 |
| kubernetes `pkg/kubelet/cm/devicemanager/manager.go` | `isDRAExtendedResource`：老写法由 DRA 满足时，device plugin 这条路跳过 |
| kubernetes `pkg/features/kube_features.go` | 各 DRA 特性门在每个版本的状态 |
| dra-driver-nvidia-gpu `cmd/`、`api/nvidia.com/resource/v1beta1` | GPU 插件、compute-domain 的控制器与守护进程；`ComputeDomain` 的字段 |
| gpu-operator `api/nvidia/v1alpha1/gpucluster_types.go`、`manifests/state-dra-driver/` | Operator 里实验性的 DRA 路径：`draDriver` 的镜像、特性门与 compute domain 配置 |
| dranet `pkg/driver/dra_hooks.go`、`nri_hooks.go` | 发布与准备网卡；建沙箱、建容器时接入 Pod |

Table: 本篇涉及的源码与 CRD

配套代码：[ai-learning-labs/gpu-cluster-and-resources/dra](https://github.com/arganzheng/ai-learning-labs/tree/main/gpu-cluster-and-resources/dra)，`run.sh` 一条命令跑完第九章，完整的实测输出在 `expected/out.txt`。

## 十一、自测

1. 同样是「节点上还有空卡，Pod 却起不来」，device plugin 和 DRA 各在哪一步失败？为什么不一样？

   <details markdown="1"><summary>答案</summary>

   device plugin：调度器只看数字够不够，数字够就把 Pod 放过去，挑哪张卡由 kubelet 在节点上决定，要求对不齐时 Pod 在节点上失败。DRA：调度器在选节点时就把具体设备挑好，凑不出来就不选这台节点，Pod 留在 Pending，事件是 `cannot allocate all claims`。区别在于挑设备的人从 kubelet 换成了调度器。

   </details>

2. 一张 80 GB 的 H100 已经分出一个 `3g.40gb@0`。`4g.40gb`、`3g.40gb@4`、`2g.20gb@2`、`1g.10gb@5` 哪些还能选？

   <details markdown="1"><summary>答案</summary>

   `3g.40gb@0` 用掉了 `memory-slice-0` 到 `3`。`4g.40gb` 只能从 0 开始放，缺 0–3，不能选；`3g.40gb@4` 用 4–7，能选；`2g.20gb@2` 用 2、3，不能选；`1g.10gb@5` 用 5，能选。

   </details>

3. 一个推理 worker 要 2 张 GPU 和 2 张网卡，每张 GPU 配同一个 PCIe 根下的网卡。写成 GPU `count: 2`、网卡 `count: 2`，加一条 `matchAttribute: resource.kubernetes.io/pcieRoot`，会怎样？

   <details markdown="1"><summary>答案</summary>

   一条约束点到的所有设备都要取同一个值，等于要求 4 个设备在同一个 PCIe 根下。每个根下只有一对的机器上永远凑不出来，Pod 一直 Pending。应该写 4 个请求 `gpu-a`、`nic-a`、`gpu-b`、`nic-b`，两条约束各管一对。

   </details>

4. 三个 Pod 用可消耗容量各分到 25Gi，跑在同一张 80 GB 的卡上。其中一个 vLLM 没有设 `--gpu-memory-utilization`，会发生什么？

   <details markdown="1"><summary>答案</summary>

   DRA 只在调度时扣账，运行时不拦。这个 vLLM 会按整张卡来预留显存，把另外两个服务的份额也占走，后启动的服务起不来，已经启动的在下一次分配显存时失败。要么在引擎里把用量压到申请的份额以内，要么换成有边界的机制：MIG、MPS 的显存上限或 HAMi。

   </details>

5. GB200 机柜上，作业写了 `ComputeDomain`，跨节点带宽却只有网卡的水平。先查哪两件事？

   <details markdown="1"><summary>答案</summary>

   一查 Pod 是不是都在同一个机柜：比较各节点的 `nvidia.com/gpu.clique` 标签。`ComputeDomain` 不负责放置，跨了机柜域照样建得起来。二查容器里有没有 `/dev/nvidia-caps-imex-channels/chan0`，以及各节点的 `nvidia-imex` 守护进程是否就绪；没有通道时程序往往不报错，直接退到网卡。

   </details>

6. 一个训练集群全是整机作业，靠优先级让紧急任务抢占普通任务。要不要把 GPU 换成 DRA 分配？

   <details markdown="1"><summary>答案</summary>

   不要。整机作业把 8 张 GPU 和 8 张网卡都拿走，用不上按属性选卡和成对；而 v1.38 默认情况下，调度器不会为了 DRA 设备去抢占低优先级 Pod（`DRAPreemption` 还是 Alpha），现有的抢占会失效。NVIDIA 驱动的 GPU 分配也还没有正式支持。如果硬件是 GB200 这类整柜系统，单独把 `ComputeDomain` 用起来，GPU 仍由 device plugin 分。

   </details>

[^q0]: 驱动把每个设备的属性和容量发布成 `ResourceSlice`，用户在 `ResourceClaim` 里写条件，调度器选节点的同时把设备挑好。四件事各对应一种写法：**显存够大的卡**用 CEL 条件比较 `memory`；**半张卡**由驱动用共享计数器描述 MIG 的各种切法、用户按规格选，或者把卡标成可多次分配、用户写要多少 GB；**卡和最近的网卡**写两个请求，加一条 `matchAttribute: resource.kubernetes.io/pcieRoot`，要求两个设备挂在同一个 PCIe 根下；**跨节点走 NVLink 的一组卡**用 `ComputeDomain`，给每个作业起 IMEX 守护进程、发通道，放进同一个机柜由拓扑调度负责。详见[第三章](#三dra-怎样工作)到[第七章](#七整柜-nvlinkcomputedomain)。
[^q1]: 分两半看。Kubernetes 这一侧，核心 API、`firstAvailable`、共享计数器、可消耗容量在 v1.38 都已 GA。NVIDIA 驱动 v0.5.1 这一侧，`ComputeDomain` 正式支持，有 GB200 / GB300 整柜系统的现在就该用；用它分配 GPU「尚未正式支持」、默认关闭，生产集群仍用 device plugin，有成对或按卡选需求的划一个节点池试用。换过去还要注意：同一批卡不能同时归两边管，默认情况下抢占对 DRA 设备不起作用，配额和看板要改写法。详见[第八章](#八现在该不该用)。
