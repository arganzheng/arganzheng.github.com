---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（05）：RDMA 进容器——第二张网卡、设备注入与 NCCL 验证"
subtitle: "RDMA in Containers: The Second NIC, Device Injection and Verifying NCCL's Path"
tags: [Kubernetes, GPU, RDMA, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-10-08 08:00:00
---

> **更新 @2026-12-30**：NCCL 2.28.9 → 2.32.3，Network Operator v26.7.0 → v26.10.1，GPU Operator v26.7.0 → v26.7.3，Multus v4.3.1 → v4.3.2。变了的结论：NCCL 因为网卡离 GPU 太远而不开 GPUDirect RDMA 时，发布版的日志里不再说明原因，要对照拓扑自己判断；Network Operator 可以选 Multus 的部署形态，默认 thin。

一个 8 节点 64 卡的训练任务在裸机上跑通了，`all_reduce_perf` 的大消息 busbw 接近网卡的标称值。同一个镜像、同一套 NCCL 环境变量搬到 Kubernetes 上，Pod 全部 Running，任务也在正常推进，只是 step time 慢了两倍多。再跑一次 `all_reduce_perf`，busbw 只剩裸机的三分之一。日志里没有报错，`nvidia-smi` 显示八张卡都在，`ibstat` 在宿主机上也一切正常。

这种"没有错误、只是慢"的故障在平台层非常典型，因为它不是某个组件坏了，而是**引擎想走的那条路平台没有铺**。NCCL 需要直接打开 `/dev/infiniband/uverbs*`、在网卡上注册显存、通过 RDMA 网卡的 IP 完成握手；而 Kubernetes 默认给每个 Pod 的只有一张 veth 网卡和一个 overlay 地址。NCCL 发现没有 RDMA 设备，就安静地退回 TCP socket，用那张 veth 把几十 GB 的梯度搬来搬去；找到了设备但网卡不能直接读写显存，就经主机内存中转；只找到一部分网卡，就只用这一部分。三种情况它都照常工作，慢是唯一的症状。

本篇讲节点之间这条管道在 Kubernetes 上怎么铺：让 RDMA 设备和 GPUDirect RDMA 在容器里可用、可验证。

> **一个 8 节点 64 卡的训练任务，`nccl-tests` 在容器里测出的 all_reduce 带宽只有裸机的三分之一。从 Pod 的网络配置、device plugin 的资源分配、NCCL 的环境变量三个层面，各自可能出了什么问题？[^q0]**

网卡怎样绕过内核读写对端内存，在[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)里讲；本篇只问它向容器要什么、怎样给、怎样确认给对了。源码与 CRD 以 Multus CNI v4.3.2、k8s-rdma-shared-dev-plugin v1.5.4、NVIDIA Network Operator v26.10.1、NVIDIA GPU Operator v26.7.3 为准；NCCL 2.32.3 与 nccl-tests 2.22.0 只用到环境变量名、日志行与命令行。数据集、checkpoint 与权重的读写路径在[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)。

## 一、总览

本篇按 NCCL 走 RDMA 需要的东西，一样一样放进容器。第二章列出它要什么、缺了会怎样；第三章说明默认的 CNI overlay 为什么不够；第四、五章把第二张网卡和 RDMA 设备文件分别交给 Pod；第六章讲两个 Operator 怎样把这些组件和内核模块装到节点上；第七章在容器里验证 NCCL 确实走了这条路；第八、九章是代价与实践。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从 NCCL 走 RDMA 时要什么出发，说明 overlay 为什么不够，再把网卡和设备交给 Pod、由 Operator 装到节点，最后验证 NCCL 走对了路
flowchart TB
C2["<b>NCCL 走 RDMA 时要什么（第二章）</b><br/>• verbs 对象与门铃页：建对象经内核，收发绕过内核<br/>• 五样要求：设备文件、锁内存、GDR、RDMA 侧 IP、PCIe 亲和<br/>• 缺哪几条只是变慢，缺哪几条直接报错"]
C3["<b>为什么 CNI overlay 不够（第三章）</b><br/>• 默认路径：veth + overlay，数据经内核协议栈<br/>• NCCL 要的路：/dev/infiniband + GPUDirect RDMA"]
subgraph GP["交给 Pod 的两样（第四、五章）"]
direction TB
C4["<b>第二张网卡（第四章）</b><br/>• Multus 与 NetworkAttachmentDefinition：给 Pod 加 net1<br/>• 四种接入方式：host-device、macvlan、IPoIB、SR-IOV<br/>• IB 一个 net1 就够握手，RoCE 每张网卡都要有 IP"]
C5["<b>RDMA 设备（第五章）</b><br/>• shared 与 SR-IOV 两种 device plugin<br/>• netns 模式：两个 Pod 各看得到哪些 RDMA 设备<br/>• IPC_LOCK 与 memlock：有一个就行"]
C4 -->|"有了带外握手的 IP，还要设备文件"| C5
end
C6["<b>两个 Operator 的配合（第六章）</b><br/>• NicClusterPolicy 装网卡驱动、Multus 和 device plugin<br/>• driver.rdma 加载 nvidia_peermem，或改走 DMA-BUF<br/>• 部署顺序：网卡驱动先，GPU 驱动后"]
C7["<b>容器内验证与排障（第七章）</b><br/>• 验证清单：前一步不通，就不看下一步<br/>• 跑 nccl-tests，读 NCCL_DEBUG=INFO：走了哪条路<br/>• 核心问题：带宽只剩三分之一，三个层面各查什么"]
C8["<b>代价与边界（第八章）</b><br/>• RDMA 在内核和进程里留下什么，各活多久<br/>• 每个机制引入的新问题；RDMA 流量绕过 NetworkPolicy"]
C9["<b>实践（第九章）</b><br/>• 需要什么硬件，哪几步没有 RDMA 网卡也能做<br/>• 装驱动 → 建 net1 → 跑 nccl-tests"]
C2 -->|"这些要求默认路径满足不了"| C3
C3 -->|"补上第二条路"| C4
C5 -->|"组件和内核模块由谁装"| C6
C6 -->|"缺了也可能不报错，要自己验证"| C7
C7 -->|"每个机制要付什么"| C8
C8 -->|"动手配一遍"| C9

classDef a fill:#f5f5f5,stroke:#616161;
classDef b fill:#e3f2fd,stroke:#1565c0;
classDef c fill:#fff8e1,stroke:#f9a825;
classDef e fill:#e8f5e9,stroke:#2e7d32;
classDef r fill:#fdecea,stroke:#c62828;
class C2,C3 b;
class C4,C5 e;
class C6 c;
class C7,C8,C9 a;
```

**说明**：

- **NCCL 走 RDMA 时要什么**：建对象要经过内核，所以要设备文件；注册内存要锁住页；收发时网卡直接读写显存，两端先要用一个 IP 握手。缺了有的只是变慢，有的直接报错（[第二章](#二nccl-走-rdma-时要什么)）。
- **为什么 overlay 不够**：默认的 veth + overlay 只给一张网卡、不挂设备文件，NCCL 只能回落 Socket（[第三章](#三为什么-cni-overlay-不够)）。
- **交给 Pod ① 第二张网卡**：Multus 按 `NetworkAttachmentDefinition` 给 Pod 加 `net1`，NCCL 用它的 IP 做带外握手；host-device、macvlan、IPoIB、SR-IOV 四种接法（[第四章](#四第二张网卡multus-与-networkattachmentdefinition)）。
- **交给 Pod ② RDMA 设备**：RDMA device plugin 把 `/dev/infiniband/uverbs*` 挂进容器，shared 与 SR-IOV 两种插件对应 netns 的两种模式（[第五章](#五把-rdma-设备给容器)）。
- **两个 Operator**：Network Operator 装网卡驱动、Multus 和 device plugin，GPU Operator 加载 `nvidia_peermem`，两者有先后顺序（[第六章](#六network-operator-与-gpu-operator-的配合)）。
- **验证与排障**：在容器里跑 nccl-tests，从 `NCCL_DEBUG=INFO` 读出是否走了 IB、开了 GDR；核心问题的三层排查表在这里（[第七章](#七容器内验证与排障)）。
- **代价与边界**：RDMA 在内核和进程里留下什么，每个机制引入的新问题与不该用的场景（[第八章](#八代价与边界)）。
- **实践**：用 Soft-RoCE 在没有 RDMA 网卡的机器上逐条验证容器要求；真硬件上的步骤（[第九章](#九实践)）。

### 1. 引擎的需求

训练框架在网络这一层的需求，可以从 NCCL 的初始化路径倒推出来，一共五样：RDMA 设备文件、锁内存的权限、网卡能直接读写显存、一个 RDMA 侧的 IP、GPU 与网卡挨得近。它们按「缺了会怎样」分成两类：

- **安静变慢**：缺设备文件、缺 GPUDirect RDMA、网卡离得远。NCCL 自己检测能力、自己降级，找不到 IB 设备就用 socket，网卡不能直接读写显存就走 host 内存，都不报错。核心问题里的「三分之一」只会来自这一类。
- **直接报错**：缺 RDMA 侧的 IP、缺锁内存的权限。NCCL 在初始化或建连时带着错误退出，不会换成 Socket 继续跑。

第一类没有错误可查，所以平台层必须主动验证「引擎走的是不是铺的那条路」。五样各是为了什么、在哪一章配，见[第二章的表](#2-容器里要有什么缺了会怎样)。

> [!NOTE] Java 经验参照：配置应用成功就等于生效
>
> 后端配置有一条让人放松的性质：错了会炸。数据库 URL 写错抛 `No suitable driver`，连接池连不上启动就失败，Bean 注入不进来应用根本起不来——"能跑起来"本身就是一道检查。NCCL 把这条性质拿掉了：它在初始化时**探测环境并自己选路**，找不到 IB 设备就走 socket，`nvidia_peermem` 和 DMA-BUF 都没有就让数据绕一趟 host 内存。这两种情况下程序照常跑，没有异常、没有 WARN，只是 all-reduce 变慢。
>
> 所以这一层的交付标准不是"NetworkAttachmentDefinition 应用成功、Pod 里能看到第二张网卡"，而是"从 `NCCL_DEBUG=INFO` 里读到它确实选了 IB 并开了 GDR"。本篇第七章整章都在做这件事。

### 2. K8s 的空缺

原生 Kubernetes 在这一层留下三个洞：

- **一个 Pod 一张网卡**。CNI 规范本身允许多网卡，但调 CNI 的 containerd 默认只加载 `/etc/cni/net.d/` 里排第一的配置，也只把 eth0 的地址报给 kubelet，Pod 因此只有一个 Pod IP；Service、NetworkPolicy、DNS 都围绕这一个 IP（[《读本系列需要的 Kubernetes 最小集》](/kubernetes-native-baseline-for-ai-workloads.html#五pod-网络每个-pod-一个-ip)）。RDMA 网卡要作为"第二张网卡"进入 Pod，需要一个元插件占住这第一个配置、再把多个 CNI 调用串起来——这是 Multus 的位置。
- **设备文件不进容器**。容器运行时默认不挂 `/dev/infiniband/*`；Kubernetes 没有"RDMA 设备"这种资源类型，只有 device plugin 这个通用扩展点。谁来发现 HCA、谁决定哪个 Pod 能用、挂哪些设备文件——这是 RDMA device plugin 的位置。
- **内核模块不归 K8s 管**。OFED/DOCA 驱动、`nvidia_peermem`、`rdma_cm` 这些模块要在每个节点上装好并且版本匹配；K8s 没有"节点级驱动"的对象。GPU Operator 用驱动容器解决了 GPU 驱动，Network Operator 用同样的方式解决网卡驱动，两者还要协调顺序。

### 3. 平台的机制（全局图）

![RDMA 进容器的全局图：Pod 里的两个网络接口和两组设备文件各接到节点的哪块硬件](/img/in-post/rdma-networking-in-containers-platform-overview.svg)

**说明**：

- Pod 里的四样分两类。`eth0`、`net1` 是网络接口，`ip addr` 看得到，有 IP；`/dev/nvidia0–7`、`/dev/infiniband/uverbs0–7` 是设备文件，`ls /dev` 看得到，它们本身不是网卡。
- ① `/dev/infiniband/uverbs0–7` 是 RDMA device plugin 挂进容器的设备文件，每个对应一块 RDMA 网卡。rank 通过它直接向 RDMA 网卡下发收发请求，不经过内核协议栈。
- ② 数据面：网卡直接读写 GPU 显存（GPUDirect RDMA，靠 `nvidia_peermem` 或 DMA-BUF），经 leaf / spine 到对端网卡，再写进对端显存。
- ③ `net1` 是 Multus 给 Pod 加的第二张网卡，建在 RDMA 网卡上。NCCL 用它的 IP 做带外握手。
- ④ `eth0` 是默认 CNI 的 veth，走管理网卡和 overlay。NCCL 回落 Socket 时，数据走的是这条路。
- `/dev/nvidia0–7` 是 GPU device plugin 挂进来的 GPU 设备文件，rank 用它访问自己那张 GPU，和网络无关。

![Pod 里的四样东西各由谁给、这些组件各由谁装](/img/in-post/rdma-networking-in-containers-who-provides-who-installs.svg)

**说明**：

- 第一行是 Pod spec 里要写的三样和容器里出现的四样，就是上一张图 Pod 里的四样：两个网络接口、两组设备文件。`eth0` 之外的三样都要有人给：`net1` 由 Multus 调 delegate CNI 建出来（[第四章](#四第二张网卡multus-与-networkattachmentdefinition)），`/dev/infiniband/*` 由 RDMA device plugin 在 kubelet `Allocate` 时挂入（[第五章](#五把-rdma-设备给容器)），`/dev/nvidia*` 由 GPU device plugin 挂入。
- 「谁装的」一行是两个 Operator 各自的 CRD 字段（[第六章](#六network-operator-与-gpu-operator-的配合)）。`NicClusterPolicy` 的 `secondaryNetwork` 部署 Multus 和 delegate CNI 的二进制，`rdmaSharedDevicePlugin` / `sriovDevicePlugin` 部署 RDMA device plugin，`ofedDriver` 加载网卡一侧的内核模块；`ClusterPolicy` 的 `driver.rdma.enabled` 加载 `nvidia_peermem`，`gds` 与 `gdrcopy` 是另外两个可选的驱动容器。默认 CNI 是集群自带的，不归这两个 Operator。
- 最下面一行是节点内核。`nvidia_peermem` 针对 OFED 的 `ib_core` 编译，所以 Network Operator 的驱动要先就位；不装 `nvidia_peermem` 时，GPUDirect RDMA 还可以走 DMA-BUF。RDMA netns 模式是全节点一个开关，决定用哪种 RDMA device plugin。
- host-device 和 sriov 两种接法里，delegate CNI 要知道 RDMA device plugin 分到了哪张网卡，靠 NAD 上的 `k8s.v1.cni.cncf.io/resourceName` 注解把两列连起来；图里没有画这条线。
- net1 的 IP 由 NAD 里 `ipam` 指定的 IPAM 插件分：可以是 `nvIpam` 部署的 `nv-ipam`（第九章的写法），也可以是另外安装的 `whereabouts`；delegate CNI 建 net1 时调用它。

`net1` 和 `uverbs` 一个是网络接口、一个是设备文件，却都接到 RDMA 网卡上，因为它们是同一块物理网卡在内核里的两个逻辑设备：

![一块 RDMA 网卡怎样变成 Pod 里的 net1 和 uverbs0](/img/in-post/rdma-networking-in-containers-nic-mapping.svg)

**说明**：

- 物理网卡在主机内核里有两个身份。`mlx5_core` 给它建网口（netdev，图里以 `ens1f0` 为例），有 MAC、能配 IP，走内核 TCP/IP 协议栈；`mlx5_ib` 给它建 RDMA 设备 `mlx5_0`，`ib_uverbs` 再为 `mlx5_0` 建字符设备 `/dev/infiniband/uverbs0`。
- 两个身份对应同一个端口。`rdma link` 列出每个 RDMA 设备端口对应的网口；uverbs 的编号按注册顺序分配，不一定和 `mlx5_N` 相同，`/sys/class/infiniband_verbs/uverbsN/ibdev` 记着它属于哪个 RDMA 设备。
- 两个身份分别进 Pod。网口由 delegate CNI 处理：host-device 把它整个搬进 Pod 的 network namespace 并改名 `net1`，macvlan 在它上面建子接口，sriov 把它的一个 VF 搬进来；`uverbs0` 由 RDMA device plugin 在 `Allocate` 时挂进来。
- 两个身份用途不同。NCCL 经 `net1` 的 IP 开一条普通 TCP 连接做带外握手，交换 QPN、GID、rkey；数据经 `uverbs0` 建好的 QP 由网卡直接收发。RoCE 的 GID 由网口上的 IP 生成（[第二章](#3-infiniband-与-roce在容器里差在哪)），所以 `net1` 要建在 NCCL 用的那块网卡上。
- 8 卡节点就是 8 组这样的映射。SR-IOV 的每个 VF 也是一个 PCI 功能，各有自己的网口、RDMA 设备和 uverbs。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | NCCL 走 RDMA 时要什么 | 控制路径与数据路径 · 五样要求，缺了变慢还是报错 · InfiniBand 与 RoCE 在容器里的差别 |
| 三 | 为什么 CNI overlay 不够 | veth/overlay 与 /dev/infiniband + GPUDirect RDMA 的两条路径图 |
| 四 | 第二张网卡：Multus 与 NAD | thick/thin · NetworkAttachmentDefinition 与 networks 注解 · host-device / macvlan / IPoIB / SR-IOV 四种接入 |
| 五 | 把 RDMA 设备给容器 | shared device plugin 的配置与 Allocate · SR-IOV device plugin · 对照表 · netns shared/exclusive · `IPC_LOCK` |
| 六 | Network Operator 与 GPU Operator | NicClusterPolicy 字段 · `driver.rdma` · nvidia-peermem vs DMA-BUF · 部署顺序 |
| 七 | 容器内验证与排障 | `ibv_devinfo` · rdma link · nccl-tests · NCCL_DEBUG=INFO 判读 · 常见坑表 · 核心问题的三层排查表 |
| 八 | 代价与边界 | 在内核和进程里留下什么 · 每个机制引入的新问题与不该用的场景 |
| 九 | 实践 | Soft-RoCE：没有 RDMA 网卡时逐条验证容器要求 · 真硬件：驱动 → net1 → nccl-tests |
| 十 | 本文小结 | 要点 · 四栏表 · 源码/CRD 位置 |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、NCCL 走 RDMA 时要什么

### 1. 哪些步骤经过内核，哪些绕过去

RDMA（Remote Direct Memory Access，远程直接内存访问）让一台机器的网卡直接读写另一台机器上某个进程的内存。容器里要配什么，从一次 RDMA WRITE 的路径上就能看出来：建对象要经过内核，收发数据绕过内核。

图里的几个名词：

- **MR**：注册过的一段内存。注册时内核把页锁在物理内存里，再把地址翻译写进网卡。返回的 lkey 给本地用，rkey 交给对端。
- **QP**：一条连接，由发送队列 SQ 和接收队列 RQ 组成；**CQ**：完成队列，网卡做完一个请求往里写一条。
- **PD**：保护域，同一个 PD 里的 QP 才能用这个 MR。
- **门铃页**：网卡的一页寄存器，打开设备时映射进进程。写它一下，网卡就知道 SQ 里有新请求。

![一次 RDMA WRITE：控制路径经内核，数据路径绕过内核](/img/in-post/rdma-networking-in-containers-verbs-paths.svg)

**说明**：

- ⓪ 控制路径：建 PD、MR、QP、CQ，映射门铃页，都是 `libibverbs` 打开 `/dev/infiniband/uverbsN` 后经内核的 `ib_uverbs` 和网卡驱动 `mlx5_ib` 完成的。每个对象只建一次。
- ① 进程把 WQE（操作类型、本地地址和 lkey、对端地址和 rkey）写进 SQ，再写门铃页。这两步都是普通的内存写，不进内核。
- ② 网卡按 lkey 查翻译表，用 DMA 读出 MR 里的数据。
- ③ 数据经 IB 或 RoCE 链路发到节点 B 的网卡，分包、确认和重传由两块网卡完成。
- ④ 节点 B 的网卡按 rkey 查自己的翻译表，校验地址范围和权限，再 DMA 写进 B 的 MR。B 的进程和内核都不参与，也收不到通知；NCCL 用的变体 RDMA WRITE WITH IMM 会额外在 B 的 CQ 里留一条完成，让 B 知道数据到了。
- ⑤ 节点 A 的网卡收到对端确认后，往 CQ 写一条 CQE；进程轮询 CQ，拿到这次 WRITE 的完成。
- 建连之前，两个进程要经一条普通的 TCP 连接交换 QPN、GID、缓冲区地址和 rkey，这条连接叫带外（OOB）通道。NCCL 的 IB transport 用 `NCCL_SOCKET_IFNAME` 选中的接口开这条 socket。

这些对象各有哪些字段、连接怎样建、还有哪几种传输操作，见[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html#三verbs-对象pdqp-与-cq)。

### 2. 容器里要有什么，缺了会怎样

把上图的每一步对到容器上，再加上网卡直接读写显存的两个条件，就是全部要求：

| RDMA 的机制 | 容器或节点上要有什么 | 缺了会怎样 | 在哪一章配 |
|---|---|---|---|
| 建对象经 `/dev/infiniband/uverbsN` 进内核 | 设备文件挂进容器 | **变慢**：`NET/IB : No device found.`，回落 Socket | [第五章](#五把-rdma-设备给容器) |
| MR 的页要锁在物理内存里 | `IPC_LOCK` 能力，或足够大的 `ulimit -l` | **报错**：`Call to ibv_reg_mr failed with error …`，NCCL 退出 | [第五章](#五把-rdma-设备给容器) |
| 网卡 DMA 读写的是显存 | 内核里有 `nvidia_peermem`，或驱动支持 DMA-BUF | **变慢**：连接行 `via NET/IB/N` 后面没有 `/GDRDMA`，数据经 host 内存中转 | [第六章](#六network-operator-与-gpu-operator-的配合) |
| 建连前经带外 TCP 交换 QPN、GID、rkey | 一个能路由到对端的 RDMA 侧 IP | **报错**：握手失败，或 GID 选到不通的地址，连接建不起来 | [第四章](#四第二张网卡multus-与-networkattachmentdefinition) |
| 网卡与 GPU 之间走 PCIe | 分给 Pod 的 GPU 与网卡挨得近 | **变慢**：距离超过 `NCCL_NET_GDR_LEVEL` 的网卡不开 GDR，数据经 host 内存中转 | [第五章](#五把-rdma-设备给容器)、[第七章](#七容器内验证与排障) |

Table: NCCL 走 RDMA 的容器要求，以及缺了会怎样

### 3. InfiniBand 与 RoCE，在容器里差在哪

同一套 verbs 跑在两种链路上。两者怎样寻址、怎样保证不丢包，见[《RDMA 与 GPUDirect》的链路层一章](/rdma-and-gpudirect.html#七链路层与多路径infinibandroce-v2多-qp-与-mrc)。配容器时只有三处不同：

| 对比项 | InfiniBand | RoCE v2 |
|---|---|---|
| RDMA 侧的 IP 从哪来 | IPoIB 子接口 | RoCE 网卡本身，或它的 VF、macvlan 子接口 |
| 这个 IP 用来做什么 | 只做带外握手，几张网卡共用一个就够 | 握手，还要生成 GID：每张网卡都要有自己的 IP |
| `ibv_devinfo` 里的 `link_layer` | `InfiniBand` | `Ethernet` |

Table: InfiniBand 与 RoCE v2 在容器里的差别

RoCE 上 GID 和 IP 绑在一起，IP 配在哪张网卡上，直接决定 NCCL 能选到哪个 GID；选错了就是[第七章](#七容器内验证与排障)常见坑表里的 `NCCL_IB_GID_INDEX` 问题。

## 三、为什么 CNI overlay 不够

### 1. 默认路径：veth + overlay

默认 CNI（Calico、Cilium、Flannel 等）给每个 Pod 创建一对 veth，一端在 Pod 的网络命名空间里叫 `eth0`，另一端接在宿主机的网桥或路由表上；跨节点流量再经 VXLAN/IPIP 封装或 BGP 路由。这条路径的每个环节都是内核 TCP/IP 协议栈：

![默认路径：veth 加 overlay 的数据流](/img/in-post/rdma-networking-in-containers-default-path.svg)

对 NCCL 的 socket transport 来说，这条路径的带宽上限由 CPU 拷贝和协议栈决定，通常远低于网卡线速，还要消耗大量 CPU 核。整条路径完全回落到这里时，busbw 通常比裸机的三分之一还低得多，而且 CPU 打满；"三分之一"更常见的来源是 IB 通了但少了 GPUDirect RDMA 或少了几张网卡（[第七章第 5 节](#5-回答核心问题三层排查表)）。

### 2. NCCL 想走的路：`/dev/infiniband` + GPUDirect RDMA

NCCL 的 IB transport 需要的是另一条路：

![NCCL 想走的路：GPUDirect RDMA](/img/in-post/rdma-networking-in-containers-gpudirect-rdma-path.svg)

内核协议栈完全不参与数据搬运，CPU 只负责下发工作请求。第二章列的五样里，overlay 完全没有给的是下面三样。NCCL 各在源码里的哪里检查：

1. **设备文件**：NCCL 必需的是 `/dev/infiniband/uverbsN`，每个 RDMA 设备一个。`/dev/infiniband/rdma_cm` 和 `umadN`/`issmN` 这类管理设备由 shared device plugin 一并挂进来，NCCL 建连不用它们（perftest 加 `-R` 时才用 `rdma_cm`）。NCCL 2.32.3 的 `src/transport/net_ib/init.cc` 在 `ncclIbInit` 里调 `ibv_get_device_list` 枚举设备；容器里没有这些文件，就是 `NET/IB : No device found.`，然后按 `src/plugin/net.cc` 里内部插件的顺序（IB 之后是 Socket）回落到 `NET/Socket`。
2. **GPUDirect RDMA 的内核支持**：`ibGdrSupportInitOnce`（`net_ib/gdr.cc`）检查三个路径中是否有一个存在：`/sys/module/nvidia_peermem/version`、`/sys/kernel/mm/memory_peers/nv_mem/version`、`/sys/kernel/mm/memory_peers/nv_mem_nc/version`；`ncclIbDmaBufSupport` 试探 `ibv_reg_dmabuf_mr` 是否可用。两者都没有，网卡就只能读写 host 内存，数据要在 GPU 与 host 之间多拷一次。
3. **一个 RDMA 侧的 IP**：NCCL 的 IB transport 用一个 IP 接口做带外（OOB）握手（`ncclFindInterfaces`，受 `NCCL_SOCKET_IFNAME` 影响）；RoCE 还要用网卡的 IP 决定 GID（`ncclIbGetGidIndex`）。这个 IP 通常来自 IPoIB 子接口或 RoCE 网卡本身，而不是 overlay。

### 3. 两条路径的对照

| 项目 | overlay（默认 CNI） | RDMA 直通（Multus + device plugin） |
|---|---|---|
| Pod 网络 | `eth0` (veth) · Pod CIDR 地址 | `eth0` 保留 + `net1`（host-device/macvlan/ipoib）· RDMA 侧地址 |
| 设备文件 | 无 | `/dev/infiniband/{uverbsN,rdma_cm,umadN,...}` |
| 数据路径 | GPU→host→内核栈→veth→封装→网卡 | GPU 显存 ⇄ HCA（GPUDirect RDMA） |
| CPU 参与 | 每字节拷贝 + 协议处理 | 只下发工作请求 |
| NCCL 日志 | `"Using network Socket"` | `"Using network IB"` + `"via NET/IB/N/GDRDMA"` |
| 隔离 | 由 `NetworkPolicy` 管 | RDMA 流量绕过 `NetworkPolicy` |
| 节点前提 | 无 | OFED/DOCA 驱动 · `nvidia_peermem` 或 DMA-BUF · netns 模式匹配 |

Table: overlay 与 RDMA 直通的对照

## 四、第二张网卡：Multus 与 NetworkAttachmentDefinition

### 1. Multus 的位置：thin 与 thick

Multus CNI 是一个"元插件"：它把配置写成 `/etc/cni/net.d/00-multus.conf`，containerd 只调到它一个 CNI，它再把 ADD/DEL 调用分发给默认网络插件和若干附加网络插件（delegate）。v4.3.2 有两种部署形态（`docs/thick-plugin.md`）：

- **thin**：`/opt/cni/bin/multus` 是一个完整的二进制，每次 CNI 调用都由它直接读 kubeconfig、查 API、调 delegate；部署文件 `deployments/multus-daemonset.yml`。
- **thick**：节点上的 `multus-shim` 只负责把 CNI 参数通过 unix socket 转给常驻的 `multus-daemon`，后者取 `NetworkAttachmentDefinition`、算 `RuntimeConfig`、调 delegate；部署文件 `deployments/multus-daemonset-thick.yml`，daemon 配置默认在 `/etc/cni/net.d/multus.d/daemon-config.json`。

thick 的好处是有了一个常驻进程可以做缓存、指标和更复杂的逻辑，代价是多一个 DaemonSet 和一次本地 RPC。Network Operator 部署的是它自己打包的 Multus 镜像（`secondaryNetwork.multus`），用 `deploymentType` 选形态，默认 `thin`；同一段的 `config` 在 thin 下是 Multus 的 CNI 配置，在 thick 下是 daemon 的 `daemon-config.json`。

Multus 的配置选项（`docs/configuration.md`）里和本篇相关的有三个：

- `clusterNetwork` 或 `delegates` 指定默认网络；
- `namespaceIsolation` 限制 Pod 只能引用本 namespace 的 NAD；
- `readinessindicatorfile` 让 Multus 等默认网络就绪再工作——GPU 训练 Pod 起不来时，先看这个文件是否存在。

### 2. `NetworkAttachmentDefinition` 与三个注解

附加网络用 CRD `NetworkAttachmentDefinition`（API 组 `k8s.cni.cncf.io/v1`，Network Plumbing WG 的事实标准）描述，`spec.config` 就是一段 CNI 配置 JSON。Pod 用注解引用它。Multus v4.3.2 用到三个关键注解（前两个是 `pkg/k8sclient/k8sclient.go` 里的常量，`network-status` 来自 network-attachment-definition-client 的 `NetworkStatusAnnot`，由 `SetPodNetworkStatusAnnotation` 写回）：

- **k8s.v1.cni.cncf.io/networks**：Pod 上：要挂哪些附加网络。逗号分隔的名字，或 JSON 数组（可带 interface、ips、mac、gateway）
- **k8s.v1.cni.cncf.io/resourceName**：NAD 上：这个网络要消耗哪个 device plugin 资源；Multus 据此把 kubelet 分配的设备信息传给 delegate
- **k8s.v1.cni.cncf.io/network-status**：Pod 上（Multus 写回）：每个接口的名字、IP、MAC、是否默认路由

`networks` 注解跨 namespace 引用写成 `<namespace>/<name>`；`resourceName` 把 NAD 与第五章的 device plugin 关联起来——Pod 请求了 `nvidia.com/hostdev: 1`，kubelet 分配了某个 PCI 设备，Multus 从 kubelet 的设备分配记录（checkpoint 文件或 PodResources API）读到结果，再以 `deviceID` 传给 `host-device` 或 `sriov` CNI，让 CNI 知道要把哪张网卡搬进 Pod：

![resourceName 怎样把 device plugin 分到的网卡交给 CNI：同一个 PCI 地址从分配记录走到 net1](/img/in-post/rdma-networking-in-containers-device-id.svg)

**说明**：

- 橙色是同一个资源名，出现在三处：Pod 的请求、NAD 的注解、kubelet 的记录。三处写得不一样，就查不到分配结果。
- 绿色是同一个 PCI 地址。Pod 和 NAD 里都没有它，分配之后才有。
- macvlan 和 IPoIB 不需要这个注解：它们在 `master` 指定的网口上建子接口，不搬网卡。

网卡也可以不经 device plugin、改由 DRA 按属性分配，还能和 GPU 成对，见[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)。本篇的 RDMA 网卡走 device plugin。

### 3. 四种接入方式

RDMA 网卡进 Pod 的第二张网卡有四种常见接法。它们决定的是**IP 接口**怎么进 Pod；RDMA 设备文件由第五章的 device plugin 负责，两者是正交的。下图中，创建 Pod 时分别走 CNI 和 device plugin 两个扩展点（CNI 由 containerd 在建沙箱时调用，device plugin 由 kubelet 调用），前者给 Pod 两个 IP 接口（`eth0` 走内核协议栈；`net1` 也是内核接口，但 NCCL 只用它做握手），后者把 `/dev/infiniband/*` 挂进容器；NCCL 的数据面最终只经 verbs 直达 HCA，两条链在此汇合。唯一的交叉点是 NAD 上的 `resourceName` 注解——host-device/sriov 接法需要 CNI 知道 device plugin 分到了哪张网卡。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：RDMA 网卡进 Pod 的两条链：CNI 扩展点给 Pod eth0 与 net1 两个 IP 接口，device plugin 把 /dev/infiniband/* 挂进去
flowchart TB
    PodSpec["<b>Pod spec</b><br/>• annotations: k8s.v1.cni.cncf.io/networks: rdma-net<br/>• resources.limits: rdma/rdma_shared_device_a: 1"]
    subgraph ipchain["IP 接口这条链（第四章，CNI 扩展点）"]
        Kubelet1["<b>kubelet → containerd</b><br/>• kubelet 经 CRI 让 containerd 建沙箱<br/>• containerd 调 CNI ADD"]
        NAD["<b>NAD rdma-net</b><br/>• spec.config = CNI JSON<br/>• 注解 resourceName（host-device/sriov 才需要）"]
        Multus["<b>Multus 元插件</b><br/>• 读 networks 注解<br/>• 取 NAD，逐个调 delegate"]
        DefCNI["<b>默认 CNI</b><br/>• Calico / Cilium / Flannel"]
        Delegate["<b>delegate CNI</b><br/>• ipoib / macvlan / host-device / sriov<br/>• 调 NAD 里 ipam 指定的插件分 IP"]
        Eth0["<b>eth0：veth + overlay IP</b><br/>• Service / NetworkPolicy / DNS 只认它<br/>• 数据走内核协议栈"]
        Net1["<b>net1：RDMA 侧 IP</b><br/>• IPoIB 子接口 / macvlan / VF<br/>• 内核接口，只承担 OOB 握手与 RoCE GID"]
    end
    subgraph devchain["设备文件这条链（第五章，device plugin 扩展点）"]
        Kubelet2["<b>kubelet</b><br/>• 准入 Pod 时调 device plugin Allocate"]
        DP["<b>RDMA device plugin</b><br/>• rdma-shared-dev-plugin（一组 PF × rdmaHcaMax）<br/>• 或 SR-IOV device plugin（一 VF 一 Pod）"]
        DevFiles["<b>RDMA 设备文件</b><br/>• /dev/infiniband/uverbsN umadN issmN rdma_cm<br/>• 以 rwm 挂进容器<br/>• 需 IPC_LOCK"]
    end
    Verbs["<b>NCCL IB transport</b><br/>• 用户态 verbs 经 uverbsN 下发工作请求<br/>• 数据 GPU 显存 ⇄ HCA（GPUDirect RDMA），绕过内核协议栈"]

    PodSpec --> Kubelet1
    PodSpec --> Kubelet2
    Kubelet1 --> Multus
    NAD --> Multus
    Multus --> DefCNI --> Eth0
    Multus --> Delegate --> Net1
    Kubelet2 --> DP --> DevFiles
    DP -. "分配结果（PCI deviceID）经 resourceName 注解传给 delegate" .-> Delegate
    Net1 -- "握手" --> Verbs
    DevFiles -- "数据面" --> Verbs

    classDef kernel fill:#fde2e2,stroke:#c0392b;
    classDef bypass fill:#e3f4e1,stroke:#2e7d32;
    classDef oob fill:#fff4d6,stroke:#b7791f;
    class Eth0 kernel;
    class Net1 oob;
    class Verbs,DevFiles bypass;
```

红色是走内核协议栈的数据路径（NCCL 回落到 socket 时用的就是它），黄色是只做控制面的接口，绿色是 RDMA 数据面。四种接法的差别只在 `Delegate → Net1` 这一格：

| 接入方式 | CNI 类型 | 进 Pod 的是什么 | 独占性 | 适用 |
|---|---|---|---|---|
| host-device | host-device | 整个 PF（或一个 VF）netdev 被 move 进 Pod netns，宿主机上看不到它了 | 一个 netdev 一个 Pod | SR-IOV VF；或每节点 Pod 数 ≤ 网卡数的训练 |
| macvlan | macvlan | 在以太网 PF 上创建的 macvlan 子接口，自己的 MAC 与 IP | 多个 Pod 共享 PF | RoCE；多个 Pod 共享一张网卡的 IP 平面 |
| IPoIB | ipoib | 在 IB PF 上创建的 IPoIB 子接口 | 多个 Pod 共享 PF | InfiniBand；NCCL 只用它做握手，数据走 verbs |
| SR-IOV | sriov | 分配到的 VF，带 VLAN/MAC 配置 | 一个 VF 一个 Pod | 需要强隔离或 exclusive netns 的场景 |

Table: 四种接入方式的对照

Network Operator 用三个 CRD 把前三种包装成"填几个字段就生成 NAD"（sriov 的 NAD 通常由 SR-IOV Network Operator 的 `SriovNetwork` 生成，本文未核对其源码）：

- `HostDeviceNetwork`（`api/v1alpha1/hostdevicenetwork_types.go`）：`spec.networkNamespace`、`spec.resourceName`、`spec.ipam`；生成的 NAD 模板在 `manifests/state-hostdevice-network/0010-hostdevice-net-cr.yml`，`type: host-device`，并带 `k8s.v1.cni.cncf.io/resourceName` 注解指向 `sriovDevicePlugin` 上报的资源；
- `MacvlanNetwork`（`macvlannetwork_types.go`）：`spec.master`、`spec.mode`、`spec.mtu`、`spec.ipam`；
- `IPoIBNetwork`（`ipoibnetwork_types.go`）：`spec.master`、`spec.ipam`；NAD 模板 `manifests/state-ipoib-network/0010-ipoib-net-cr.yaml`，`type: ipoib`。

`ipam` 字段是一段 JSON，Network Operator 的例子用它自己的 `nv-ipam`（`{"type":"nv-ipam","poolName":"my-pool"}`，由 `NicClusterPolicy.spec.nvIpam` 部署），也可以用 `static`，或另外安装的 `whereabouts`（v26.10.1 的 Network Operator 不部署它）。

也可以直接写 NAD。IB 集群配 shared device plugin 时：

```yaml title="nad-ipoib.yaml"
apiVersion: k8s.cni.cncf.io/v1
kind: NetworkAttachmentDefinition
metadata:
  name: rdma-net
  namespace: default
spec:
  config: '{
    "cniVersion": "0.3.1",
    "name": "rdma-net",
    "type": "ipoib",
    "master": "ibs3f1",
    "ipam": {
      "type": "nv-ipam",
      "poolName": "rdma-pool"
    }
  }'
```

`poolName` 指向一个 `IPPool` 对象，它要建在 Network Operator 所在的命名空间里：

```yaml title="ippool.yaml"
apiVersion: nv-ipam.nvidia.com/v1alpha1
kind: IPPool
metadata:
  name: rdma-pool
  namespace: nvidia-network-operator
spec:
  subnet: 192.168.100.0/24
  perNodeBlockSize: 30      # 每个节点分 30 个地址，/24 够 8 个节点
```

`master` 是宿主机上的 IPoIB 接口名，各节点要一致（或按节点分别建 NAD）。RoCE 集群把 `type` 换成 `macvlan`、`master` 换成以太网接口、加 `"mode": "bridge"`。host-device 变体（配套代码里的 `nad-hostdevice.yaml`）不写 `master`，而是加注解 `k8s.v1.cni.cncf.io/resourceName: nvidia.com/hostdev`，由 CNI 从 device plugin 的分配结果里得知要搬哪张网卡——它要求 `NicClusterPolicy` 里配了 `sriovDevicePlugin`（资源名 `nvidia.com/hostdev`，第五章第 2 节），Pod 也要请求这个资源。Pod 侧（片段）：

```yaml title="Pod 侧的 networks 注解（片段）"
metadata:
  annotations:
    k8s.v1.cni.cncf.io/networks: rdma-net
```

**8 张网卡要挂几个 `net`，看链路：**

- **InfiniBand 一个就够。** IP 只用来握手，数据走哪张网卡由 NCCL 按 LID 寻址。
- **RoCE 要让 8 张网卡都有 GID。** 宿主机上 8 张网卡都配了可路由的 IP、节点又是 shared netns 时，容器能直接用宿主机网卡的 GID（[第九章](#1-没有-rdma-网卡用-soft-roce-逐条验证)的实验里就是这样通的）。宿主机没配 IP，或者用 SR-IOV 给每个 Pod 单独的 VF，就要给 Pod 挂 `net1` 到 `net8`，每张网卡一个。

挂多个写成 `rdma-net-0,rdma-net-1,...`，或用 JSON 数组并指定 `interface` 名。

## 五、把 RDMA 设备给容器

### 1. RDMA shared device plugin：一个 HCA 给很多 Pod

k8s-rdma-shared-dev-plugin v1.5.4 的模型很简单：把宿主机上的每个 RDMA 网卡（按 selector 过滤后）当作一个"共享设备"，对外上报 `rdmaHcaMax` 个同名资源副本；任何 Pod 请求一个副本，就把这组网卡的**全部** RDMA 字符设备挂进容器。配置文件（默认 `/k8s-rdma-shared-dev-plugin/config.json`，由 ConfigMap 挂入）的结构在 `pkg/types/types.go`：

```text title="rdma-shared-dev-plugin 的 config.json 结构"
UserConfigList
  periodicUpdateInterval   秒；0 关闭；不设默认 60（README）
  configList[]             每项一个资源
    resourceName           资源名后缀，如 rdma_shared_device_a
    resourcePrefix         默认 "rdma"（resources_manager.go 的 rdmaHcaResourcePrefix）→ 资源名 rdma/rdma_shared_device_a
    rdmaHcaMax             上报多少个副本；每个 Pod 请求 1 就是"最多 rdmaHcaMax 个 Pod 共用"
    devices[]              按接口名选网卡（等价于 selectors.ifNames）
    selectors              vendors / deviceIDs / drivers / ifNames / linkTypes；同一 selector 内 OR，selector 之间 AND
```

Network Operator 的例子（`example/crs/mellanox.com_v1alpha1_nicclusterpolicy_cr.yaml`）是 `resourceName: rdma_shared_device_a`，`rdmaHcaMax: 63`，`selectors.vendors: ["15b3"]`、`deviceIDs: ["101b"]`——15b3 是 Mellanox 的 PCI vendor ID，101b 是 ConnectX-6 的 device ID。这就是总纲里提到的 `rdma/rdma_shared_device_a` 的出处。

分配时发生什么（`pkg/resources/server.go`）：`Allocate` 对每个容器返回同一份 `deviceSpec`——非 CDI 模式下是 `ContainerAllocateResponse.Devices`，CDI 模式下（`useCdi`）是以 `nvidia.com` 为前缀的 CDI 注解。`deviceSpec` 由 `getDevicesSpec` 汇总所有匹配网卡的 `GetRdmaSpec()`，而 `pkg/resources/rdma_device_spec.go` 的 `Get` 用 `utils.GetRdmaDevices(pciAddress)` 从 PCI 地址找到 RDMA 设备再列出其字符设备，每个以 `HostPath == ContainerPath`、权限 `rwm` 挂入。`VerifyRdmaSpec` 要求 `rdma_cm`、`umad`、`uverbs` 三类设备都在（`requiredRdmaDevices`）。也就是说，Pod 请求 `rdma/rdma_shared_device_a: 1` 之后，容器里会出现该资源下所有网卡的 `/dev/infiniband/uverbsN`、`umadN`、`issmN` 与共享的 `/dev/infiniband/rdma_cm`。

用一台 8 张网卡的节点走一遍：

1. **过滤**：节点上 8 张 ConnectX-7 的 vendor 都是 `15b3`，selector 全部命中，归进同一个资源 `rdma/rdma_shared_device_a`。
2. **上报**：插件向 kubelet 报 63 个设备。这个数和网卡数无关，就是 `rdmaHcaMax`。
3. **分配**：Pod 请求 1 个，节点剩 62 个。
4. **挂载**：容器里出现 `uverbs0` 到 `uverbs7` 全部 8 个。请求 1 个和请求 2 个，拿到的设备文件一样多。

要注意两点：

- 它**没有**做 GPU 亲和。一个 8 卡 8 网卡的节点配成一个资源，Pod 拿到的是 8 张网卡的设备文件，由 NCCL 自己按 PCIe 距离选卡；想让 Pod 只看到某几张，要拆成多个 `configList` 项（用 `ifNames` 分组）并请求对应的资源名。
- 它**要求** RDMA 子系统处于 shared netns 模式：`resources_manager.go` 的 `ValidateRdmaSystemMode` 调 `netlink.RdmaSystemGetNetnsMode`，返回 `exclusive` 就报错退出（见本章第 4 节）。

从 Pod 被调度到这台节点，到 NCCL 选定走 IB，设备文件和第二张网卡分别在下面几步里出现：

```mermaid
%% 图：一个训练 Pod 从创建到 NCCL 初始化：设备文件与 net1 各在哪一步出现
sequenceDiagram
    autonumber
    participant K as kubelet
    participant DP as RDMA device plugin
    participant RT as containerd
    participant M as Multus
    participant IB as ipoib CNI
    participant API as API server
    participant N as 容器里的 NCCL
    K->>DP: Allocate(rdma/rdma_shared_device_a: 1)
    DP-->>K: Devices[]：/dev/infiniband/uverbs0–7、umad0–7、issm0–7、rdma_cm（rwm）
    K->>RT: RunPodSandbox：建 Pod 的 netns
    RT->>M: CNI ADD
    Note over M: 先调默认 CNI 建 eth0
    M->>API: 读 Pod 注解 networks: rdma-net，取 NAD rdma-net
    M->>IB: CNI ADD（master ibs3f1，ipam nv-ipam）
    IB-->>M: net1：192.168.100.0/24 里的一个地址
    M->>API: 写回 Pod 注解 network-status（eth0、net1）
    K->>RT: CreateContainer：带上第 2 步的 Devices[]
    Note over N: 进程启动
    N->>N: ncclIbInit 枚举 /dev/infiniband/uverbs*，找到 8 个 HCA
    N->>N: 按 NCCL_SOCKET_IFNAME=net1 选带外接口，与对端握手
    Note over N: 第 10 步枚举不到设备就回落 Socket，只探测这一次
```

**说明**：

- 设备文件和第二张网卡走两条互不相干的路：前者在第 1–2 步由 device plugin 决定、第 9 步随容器创建挂入；后者在第 3–8 步由 CNI 建好。两者只在第 10、11 步的 NCCL 进程里汇合。
- 第 8 步写回的 `network-status` 注解是从集群外确认 net1 存在的唯一入口；第 10 步的结果只在 NCCL 日志里（第七章第 3 节）。
- 图里是 IPoIB 加 shared 插件的组合；host-device / sriov 接法在第 6 步多一步：CNI 按 NAD 的 `resourceName` 注解，从第 2 步的分配结果里找出要搬进 Pod 的那张网卡。

### 2. SR-IOV device plugin：一个 VF 给一个 Pod

另一条路是把物理网卡切成 SR-IOV 虚拟功能（VF），每个 VF 有独立的 PCI 地址、独立的 RDMA 设备，由 SR-IOV network device plugin 作为独立资源上报，一个 Pod 拿一个。Network Operator 通过 `NicClusterPolicy.spec.sriovDevicePlugin` 部署它，配置格式是那个插件自己的 `resourceList`（`example/crs/mellanox.com_v1alpha1_nicclusterpolicy_cr-full.yaml`）：

```json title="SR-IOV device plugin 的 resourceList"
{
  "resourceList": [
    {
      "resourcePrefix": "nvidia.com",
      "resourceName": "hostdev",
      "selectors": { "vendors": ["15b3"], "isRdma": true }
    }
  ]
}
```

`isRdma: true` 让插件在分配 VF 时一并挂入该 VF 的 RDMA 字符设备。VF 的创建本身不在这个插件里——由 SR-IOV Network Operator 的 `SriovNetworkNodePolicy`（`numVfs`、`nicSelector`、`isRdma`，`example/sriov-network/`）或节点脚本完成；SR-IOV network device plugin 与 SR-IOV Network Operator 的源码本文没有核对，字段以 Network Operator v26.10.1 的示例为准。

### 3. 两种插件的对照

![共享插件与 SR-IOV 插件：资源计数对应什么，Pod 里看到什么](/img/in-post/rdma-networking-in-containers-shared-vs-sriov.svg)

**说明**：

- 共享插件的资源只是一个计数：容量 63 表示最多 63 个 Pod 来领，每个 Pod 领到的都是全部 8 张网卡的设备文件。
- SR-IOV 插件的一个资源单位就是一个 VF：Pod A 的容器里只有 VF0 的设备文件和网卡，看不到 VF1。
- 共享插件要求 RDMA netns 为 shared，SR-IOV 通常配 exclusive；这个模式是全节点一个开关，所以一台节点通常只用其中一种。

| 项目 | `rdma-shared-dev-plugin` | SR-IOV device plugin（+ VF） |
|---|---|---|
| 资源粒度 | 一个 PF（或一组 PF）× `rdmaHcaMax` 个副本 | 一个 VF 一个资源单位 |
| Pod 拿到什么 | 该组所有 PF 的 `/dev/infiniband/*` | 自己那个 VF 的 `/dev/infiniband/*`（`isRdma`） |
| 隔离 | 无：同节点 Pod 共享 HCA 的队列、带宽、错误域 | PCI 级：VF 有自己的队列与 QP 配额；带宽仍共享物理端口 |
| netns 模式 | 要求 shared | 通常配 exclusive（`rdma-cni` 把 VF 的 RDMA 设备搬进 Pod netns） |
| IP 接口 | 正交：另配 macvlan/ipoib/host-device | 通常 sriov CNI 直接把 VF netdev 搬进 Pod |
| 每节点 Pod 数上限 | `rdmaHcaMax`（软限制） | VF 数（硬件与固件上限；每 PF 的 VF 数以 NVIDIA 文档为准） |
| GPU 亲和 | 靠 NCCL 自选或拆多个资源 | 可以按 PF 分资源池，Pod 请求对应池 |
| 虚拟机 / 迁移 | 不涉及 | VF 直通的 VM 无法热迁移；容器场景无此约束但 VF 重配要清空 Pod |
| 适用 | 训练集群：节点独占（一个 8 卡任务占满节点），简单可靠，NCCL 自己看到全部网卡 | 多租户共享节点、要审计流量、要 exclusive netns 的场景；每 Pod 一两张卡的推理或开发环境 |

Table: 两种 device plugin 的对照

训练集群的主流做法是 shared plugin：训练任务通常独占节点，隔离是多余的，而 NCCL 看到全部网卡反而更好选。SR-IOV 的价值在多租户和网络策略执行，代价是 VF 配置、固件依赖与更多的运维面。

### 4. RDMA 子系统的 netns 模式：shared 与 exclusive

Linux RDMA 子系统有一个节点级的开关，决定 RDMA 设备与网络命名空间的关系：

![RDMA netns 的两种模式：宿主机和两个 Pod 各看得到哪些 RDMA 设备](/img/in-post/rdma-networking-in-containers-netns-modes.svg)

**说明**：

- **shared（默认）**：所有 netns 都看得到所有 RDMA 设备，能不能用只看有没有设备文件。RDMA 流量与 netns 无关，所以 NetworkPolicy 管不到它。shared device plugin 只在这个模式下工作。
- **exclusive**：每个 RDMA 设备只属于一个 netns，默认是宿主机的。配合 SR-IOV，rdma-cni 在 Pod 创建时把 VF 对应的 RDMA 设备移进 Pod 的 netns，别的 Pod 就算挂了设备文件也看不到它。

用 iproute2 的 `rdma` 命令查看和修改（[手册页](https://man7.org/linux/man-pages/man8/rdma-system.8.html)）：

```bash title="查看和修改 RDMA netns 模式"
rdma system show                    # netns shared | exclusive
rdma system set netns exclusive     # 只要已经有别的网络命名空间，就报 Device or resource busy
rdma dev set mlx5_1 netns <名字>    # exclusive 模式下把设备移进一个 netns
```

节点上一有容器在跑，就已经有别的网络命名空间，这时改不动。所以要在节点初始化时就定下来：给内核模块加参数 `ib_core netns_mode=0`（0 是 exclusive），写进 `/etc/modprobe.d/`。Network Operator 的 OFED 驱动容器挂了 `/etc/modprobe.d/ib_core.conf`（`manifests/state-ofed-driver/0050_ofed-driver-ds.yaml`），就是为了用上这个设置。

### 5. 容器还需要什么：`IPC_LOCK` 与 memlock

RDMA 注册内存需要把页锁定，容器默认的 `RLIMIT_MEMLOCK` 通常很小。所有官方示例（rdma-shared-dev-plugin `example/test-hca-pod.yaml`、Network Operator `example/rdma-gpu-test-pod1.yml`）都给容器加了 `securityContext.capabilities.add: ["IPC_LOCK"]`。

`IPC_LOCK` 和 `ulimit -l` 满足一个就行。内核注册内存时（`drivers/infiniband/core/umem.c` 的 `ib_umem_get`），要锁的页数超过 `RLIMIT_MEMLOCK`、进程又没有 `CAP_IPC_LOCK`，才返回 `ENOMEM`。所以：

- 有 `IPC_LOCK` 时内核不看上限，但 `ulimit -l` 显示的还是原来那个小数字，不能拿它判断有没有权限，要看进程的 `CapEff`。
- [第九章](#1-没有-rdma-网卡用-soft-roce-逐条验证)的实验里，两样各给一个都能跑通，两样都没有就在注册内存时退出。
- 两样都没有时，`ibv_reg_mr` 失败，NCCL 报 `Call to ibv_reg_mr failed with error …`（`src/misc/ibvwrap.cc` 的 `IBV_PTR_CHECK_ERRNO`）并退出。它发生在选定 IB 之后的建连阶段，不会回落到 Socket。

## 六、Network Operator 与 GPU Operator 的配合

### 1. `NicClusterPolicy`：一个 CR 部署整条网络栈

NVIDIA Network Operator v26.10.1 的核心 CRD 是 `NicClusterPolicy`（API 组 `mellanox.com/v1alpha1`，`api/v1alpha1/nicclusterpolicy_types.go`）。它是集群级（`scope=Cluster`）单例，控制器只处理名为 `nic-cluster-policy` 的那一个实例（`pkg/consts/consts.go` 的 `NicClusterPolicyResourceName`，`controllers/nicclusterpolicy_controller.go` 据此忽略其他名字）。`NicClusterPolicySpec` 的字段与本篇相关的部分：

```text title="NicClusterPolicySpec 的相关字段"
spec.ofedDriver                  OFEDDriverSpec：DOCA-OFED 驱动容器（image/repository/version，upgradePolicy、探针、env、
                                 certConfig/repoConfig、forcePrecompiled、terminationGracePeriodSeconds）
spec.rdmaSharedDevicePlugin      DevicePluginSpec：镜像 + config（第五章的 JSON 原样放进去）+ useCdi
spec.sriovDevicePlugin           DevicePluginSpec：镜像 + config（resourceList JSON）+ useCdi
spec.secondaryNetwork            SecondaryNetworkSpec：multus（MultusSpec，可带 config、deploymentType）· cniPlugins（containernetworking 插件集）· ipoib（IPoIB CNI）
spec.nvIpam                      NVIPAMSpec：nv-ipam 控制器与 CNI，enableWebhook
spec.ibKubernetes                IBKubernetesSpec：IB 分区（PKey/GUID）管理，pKeyGUIDPoolRangeStart/End、ufmSecret
spec.nicFeatureDiscovery         NICFeatureDiscoverySpec：配合 NFD 打网卡标签
spec.nicConfigurationOperator    NicConfigurationOperatorSpec：网卡固件参数
spec.docaTelemetryService        DOCATelemetryServiceSpec
spec.nodeAffinity / tolerations  DaemonSet 的调度约束
```

DOCA-OFED 驱动容器由 `ofedDriver` 字段配置（类型注释写的是 "DOCA-OFED Driver Container"），示例镜像是 `nvcr.io/nvidia/mellanox/doca-driver:doca3.6.1-26.10-016000-0`。`ofedDriver` 的 `Env` 可以传 `docs/mofed-container-env-vars.md` 列出的变量，例如 `UNLOAD_THIRD_PARTY_RDMA_MODULES`。`OFEDDriverSpec` 里的 `upgradePolicy`（`autoUpgrade`、`maxParallelUpgrades`、`drain`、`safeLoad`、`waitForCompletion`）决定驱动升级时怎么排空节点——驱动升级要重载 `mlx5_core`，所有用着网卡的 Pod 都会断，这是训练集群最需要谨慎的运维动作之一（`docs/host-ofed.md` 与 `docs/automatic-ofed-upgrade.md`）。

一份最小的 `NicClusterPolicy`：

```yaml title="nicclusterpolicy.yaml：最小 NicClusterPolicy"
apiVersion: mellanox.com/v1alpha1
kind: NicClusterPolicy
metadata:
  name: nic-cluster-policy
spec:
  ofedDriver:
    image: doca-driver
    repository: nvcr.io/nvidia/mellanox
    version: doca3.6.1-26.10-016000-0
    forcePrecompiled: false
    upgradePolicy:
      autoUpgrade: true
      maxParallelUpgrades: 1
      drain:
        enable: true
        force: true
        deleteEmptyDir: true
        timeoutSeconds: 300
  rdmaSharedDevicePlugin:
    image: k8s-rdma-shared-dev-plugin
    repository: nvcr.io/nvidia/mellanox
    version: network-operator-v26.10.1
    config: |
      {
        "configList": [
          {
            "resourceName": "rdma_shared_device_a",
            "rdmaHcaMax": 63,
            "selectors": {
              "vendors": ["15b3"],
              "linkTypes": ["infiniband"]
            }
          }
        ]
      }
  secondaryNetwork:
    multus:
      image: multus-cni
      repository: nvcr.io/nvidia/mellanox
      version: network-operator-v26.10.1
    cniPlugins:
      image: plugins
      repository: nvcr.io/nvidia/mellanox
      version: network-operator-v26.10.1
    ipoib:
      image: ipoib-cni
      repository: nvcr.io/nvidia/mellanox
      version: network-operator-v26.10.1
  nvIpam:
    image: nvidia-k8s-ipam
    repository: nvcr.io/nvidia/mellanox
    version: network-operator-v26.10.1
    enableWebhook: false
```

镜像 tag 来自仓库示例，实际以随 Operator 发布的 values 为准。`rdmaSharedDevicePlugin.config` 与 `sriovDevicePlugin.config` 都是"原样透传"的字符串，Operator 只负责生成 ConfigMap 和 DaemonSet（`manifests/state-rdma-shared-device-plugin/`），不校验里面的 JSON——写错了要去 device plugin 的日志里找。

### 2. GPU Operator 的一半：`driver.rdma`

GPUDirect RDMA 需要 GPU 驱动侧的 `nvidia_peermem` 模块（把显存作为 RDMA 可注册的 peer memory 暴露给 `ib_core`），它属于 GPU 驱动包而不是网卡驱动。GPU Operator v26.7.3 的 `ClusterPolicy`（`api/nvidia/v1/clusterpolicy_types.go`）在 `DriverSpec` 里有：

- `spec.driver.rdma.enabled`：`GPUDirectRDMASpec.Enabled`，在驱动 DaemonSet 里保留 `nvidia-peermem-ctr` sidecar，并给驱动容器设 `GPU_DIRECT_RDMA_ENABLED=true`（`controllers/object_controls.go`）；
- `spec.driver.rdma.useHostMofed`：`GPUDirectRDMASpec.UseHostMOFED`，OFED 装在宿主机而不是 Network Operator 容器里时，把 `/usr/src` 从宿主机挂进来编 peermem，并设 `USE_HOST_MOFED=true`；
- `spec.gds.enabled`：GPUDirect Storage，存储到显存的 DMA 路径，归[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html#2-几种方案与-gpudirect-storage)；
- `spec.gdrcopy.enabled`：`GDRCopySpec`，`gdrdrv` 驱动。

驱动 DaemonSet 模板 `assets/state-driver/0500_daemonset.yaml` 里可以看到这套机制的形状：`nvidia-peermem-ctr` 容器运行 `nvidia-driver reload_nvidia_peermem`，探针是 `nvidia-driver probe_nvidia_peermem`；它挂了 `/run/mellanox/drivers`（`mountPropagation: HostToContainer`）——这正是 Network Operator 的 OFED 容器把驱动树发布到宿主机的路径（`manifests/state-ofed-driver/0050_ofed-driver-ds.yaml` 同样挂 `/run/mellanox/drivers`）。`transformPeerMemoryContainer` 在 `rdma.enabled` 为假时把这个 sidecar 从 DaemonSet 里删掉。validator（`cmd/nvidia-validator/main.go`）用 `lsmod | grep nvidia_peermem` 确认模块加载并写 `nvidia-peermem-ready` 状态文件。

### 3. 两个 Operator 的顺序

**为什么有先后。** `nvidia_peermem` 要针对当前的 OFED 内核模块编译，并在它之后加载。所以 Network Operator 的 OFED 驱动先就位，GPU Operator 的驱动容器再启动；OFED 升级重载后，由 `nvidia-peermem-ctr` 的 `reload_nvidia_peermem` 重新加载。

**怎样知道 OFED 就绪。** 看一个文件：OFED 容器就绪后在宿主机的 `/run/mellanox/drivers` 下写出 `.driver-ready`。Network Operator 的 OFED 容器探针查的是它，GPU Operator 的 validator 也查它（`MOFED.runValidation`）。两个 Operator 之间靠的就是这个宿主机路径。

> [!NOTE] 节点标签 `network.nvidia.com/operator.mofed.wait` 是给谁看的
>
> Network Operator 也用节点标签表达「OFED 尚未就绪」：节点或 `mofed-container` 未 Ready 时为 `"true"`，都 Ready 后改为 `"false"`，标签并不删除（`controllers/mofed_wait_labels.go`、`pkg/nodeinfo/attributes.go` 的 `NodeLabelWaitOFED`）。用它的是 Network Operator Helm values 里 `sriovOperatorConfig.configDaemonNodeSelector`。GPU Operator 在 `internal/nodeinfo/attributes.go` 里定义了同名常量，但 v26.7.3 的控制器并不读它，所以排查 GPU 侧时不用看这个标签。

两个 Operator 各自的 Helm 参数与安装顺序以 NVIDIA 文档为准。整条链是这样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两个 Operator 的顺序：Network Operator 的 OFED 驱动先就位并写出 .driver-ready，GPU Operator 的驱动容器再启动并加载 nvidia_peermem
flowchart TB
    NCP["<b>Network Operator</b><br/>NicClusterPolicy.spec.ofedDriver"]
    OFED["<b>OFED / DOCA 驱动容器 DaemonSet</b><br/>• 加载 mlx5_core<br/>• 加载 ib_core<br/>• 加载 ib_uverbs<br/>• 加载 rdma_cm"]
    Publish["<b>驱动树发布到宿主机</b><br/>/run/mellanox/drivers"]
    WaitLabel["<b>节点标签</b><br/>• network.nvidia.com/operator.mofed.wait<br/>• OFED 就绪前为 true，就绪后改为 false"]
    CP["<b>GPU Operator</b><br/>ClusterPolicy.spec.driver.rdma.enabled = true"]
    GPUDrv["<b>GPU 驱动容器 DaemonSet</b><br/>nvidia / nvidia_uvm / nvidia_modeset"]
    Peermem["<b>nvidia-peermem-ctr sidecar</b><br/>• 挂 /run/mellanox/drivers（HostToContainer）<br/>• reload_nvidia_peermem：针对当前 ib_core 编译并加载"]
    Validator["<b>validator</b><br/>lsmod 有 nvidia_peermem → 写 nvidia-peermem-ready 状态文件"]
    Ready["Pod 里 NCCL 日志出现 via NET/IB/N/GDRDMA"]
    Upgrade["<b>OFED 升级（upgradePolicy）</b><br/>• drain 节点 → 重载 mlx5_core<br/>• 所有用着网卡的 Pod 断开"]

    NCP --> OFED --> Publish
    OFED --> WaitLabel
    CP --> GPUDrv --> Peermem
    Publish -- ".driver-ready 出现 = OFED 就绪" --> GPUDrv
    Publish -- "peermem 必须针对这套 ib_core 编译、在其后加载" --> Peermem
    Peermem --> Validator --> Ready
    Upgrade --> OFED
    Upgrade -. "重载后 probe_nvidia_peermem 失败，sidecar 重新 reload" .-> Peermem

    classDef netop fill:#e3f0fb,stroke:#1f5f99;
    classDef gpuop fill:#e3f4e1,stroke:#2e7d32;
    classDef warn fill:#fde2e2,stroke:#c0392b;
    class NCP,OFED,Publish,WaitLabel netop;
    class CP,GPUDrv,Peermem,Validator gpuop;
    class Upgrade warn;
```

蓝色属于 Network Operator，绿色属于 GPU Operator；两条实线跨色边就是全部耦合点。红色的 OFED 升级会把整条链从头重跑一遍，所以训练集群上要配 `maxParallelUpgrades: 1` 与 `drain`。

### 4. `nvidia_peermem` 与 DMA-BUF

GPUDirect RDMA 有两条内核路径，NCCL 2.32.3 两条都探测：

| 项目 | `nvidia_peermem` | DMA-BUF |
|---|---|---|
| 机制 | NVIDIA 驱动附带的模块，向 `ib_core` 注册 peer memory client，`ib_core` 注册显存时回调它 | 内核通用的 dma-buf 框架：CUDA 导出显存为 dma-buf fd，网卡驱动用 `ibv_reg_dmabuf_mr` 注册 |
| 需要什么 | `nvidia_peermem` 模块（GPU Operator `driver.rdma`）+ OFED 的 `ib_core` | 支持 dma-buf 的内核、驱动、rdma-core、开源 GPU 内核模块或同等支持（版本以 NVIDIA 文档为准） |
| NCCL 如何探测 | `ibGdrSupportInitOnce` 查 `/sys/module/nvidia_peermem/version`（`net_ib/gdr.cc`）→ `ptrSupport |= NCCL_PTR_CUDA` | `ncclIbDmaBufSupport` 试探 `ibv_reg_dmabuf_mr`；`NCCL_DMABUF_ENABLE`（`init.cc`，默认 1）控制是否使用 |
| 容器里怎么看 | <code>lsmod &#124; grep nvidia_peermem</code> | `NCCL_DEBUG=INFO` 里有 `DMA-BUF is available on GPU device N`；`lsmod` 无 peermem，GDRDMA 仍然出现 |
| 运维 | OFED 升级后要重载；版本要匹配 | 无额外模块，但对内核与驱动版本的下限更高 |

Table: nvidia_peermem 与 DMA-BUF 的对照

对平台来说两者是可替换的：只要 NCCL 日志里出现 `via NET/IB/N/GDRDMA` 就说明 GPUDirect RDMA 生效了。没有 `/GDRDMA` 时有两种可能：两条路都没铺好，或者路铺好了、但 GPU 到网卡的拓扑距离超过了 `NCCL_NET_GDR_LEVEL`。后一种情况 NCCL 自己知道（`src/graph/paths.cc` 的 `ncclTopoCheckGdr`），但那行日志是 TRACE 级，发布版不打印，要用 `nvidia-smi topo -m` 看距离来区分。

## 七、容器内验证与排障

### 1. 验证清单

在一个请求了 RDMA 资源的 Pod 里，按这个顺序验证，每一步不通就不用看下一步：

| 步骤 | 命令 | 期望 | 不满足说明 |
|---|---|---|---|
| 1 | `ls /dev/infiniband` | `uverbsN umadN issmN rdma_cm` | Pod 没请求 `rdma/…` 资源，查 `resources.limits`（请求了但节点 Allocatable 为 0 时，Pod 会停在 Pending，走不到这一步） |
| 2 | `ibv_devinfo` | 列出 HCA，`state PORT_ACTIVE`，`link_layer` | 设备文件在但 verbs 库读不到：驱动/rdma-core 版本；端口 DOWN 查交换机 |
| 3 | `rdma link` | 每个 HCA 端口 `state ACTIVE`，netdev 对应关系 | exclusive 模式下看不到设备：netns 模式与插件不匹配 |
| 4 | `ip -d addr` | 除 `eth0` 外有 `net1`（IPoIB/macvlan/host-device） | Multus 注解没生效：看 `network-status` 注解与 multus 日志 |
| 5 | <code>capsh --print &#124; grep cap_ipc_lock</code>；没有 `capsh` 就看 `/proc/self/status` 的 `CapEff` | 有 `cap_ipc_lock`（`CapEff` 含 `0x4000` 这一位） | 没有这个能力时再看 `ulimit -l`，上限也小，`ibv_reg_mr` 就会失败 |
| 6 | `ib_write_bw`（perftest，两 Pod 之间）；再加 `--use_cuda` 测显存到显存 | 两次都接近网卡线速 | 不加 `--use_cuda` 就慢：GID/路由/交换机，与 NCCL 无关；不加也报注册内存失败：查 `IPC_LOCK` 与 `ulimit -l`；只有加了才失败：显存注册不了，查 peermem 或 DMA-BUF；只有加了才慢：看 GPU 到网卡的距离 |
| 7 | `all_reduce_perf` + `NCCL_DEBUG=INFO` | `"Using network IB"`、`"via NET/IB/…/GDRDMA"` | 见第 3、4 节 |

Table: RDMA Pod 的验证清单

第 1～5 步在没有 GPU 的节点上也能做，是平台层的责任；第 6 步验证 RDMA 网络本身；第 7 步才轮到 NCCL。

### 2. 容器里跑 nccl-tests

nccl-tests 2.22.0 的多机模式靠 MPI（`src/control_mpi.h` 用 `MPI_Comm_rank/size` 定 rank、`MPI_Bcast` 分发 `ncclUniqueId`），配套代码里的 `nccl-tests-job.yaml` 用一个 Indexed Job 起两个 Pod：index 1 跑 sshd，index 0 等对端就绪后 `mpirun`。生产上这一步由 MPI Operator 或 Kubeflow Trainer 的 MPI runtime 自动化，这里手写是为了看清每一层。关键片段：

```yaml title="nccl-tests-job.yaml 的关键片段"
apiVersion: v1
kind: Service
metadata:
  name: nccl-tests
spec:
  clusterIP: None                   # headless：Pod 得到 nccl-tests-<index>.nccl-tests 的稳定 DNS
  selector:
    job-name: nccl-tests
---
apiVersion: batch/v1
kind: Job
metadata:
  name: nccl-tests
spec:
  completionMode: Indexed
  completions: 2
  parallelism: 2
  template:
    metadata:
      annotations:
        k8s.v1.cni.cncf.io/networks: rdma-net     # 第四章的 NAD；Pod 里出现 net1
    spec:
      subdomain: nccl-tests
      restartPolicy: Never
      containers:
      - name: nccl
        image: registry.example.com/nccl-tests:2.22.0-mpi   # 自建：nccl-tests make MPI=1 + openssh
        securityContext:
          capabilities:
            add: ["IPC_LOCK"]
        resources:
          limits:
            nvidia.com/gpu: 8
            rdma/rdma_shared_device_a: 1
        env:
        - name: NCCL_DEBUG
          value: INFO
        - name: NCCL_DEBUG_SUBSYS
          value: INIT,NET
        - name: NCCL_SOCKET_IFNAME
          value: net1                 # Multus 挂进来的 RDMA 侧接口，不是 eth0
        # - name: NCCL_IB_HCA
        #   value: mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
      # ... 省略：ssh 密钥 Secret 的挂载、按 JOB_COMPLETION_INDEX 分支的 command（1 起 sshd，0 跑 mpirun）、
      #     podAntiAffinity 让两 Pod 落在不同节点
```

index 0 最终执行的命令与裸机一致：

```bash title="index 0 最终执行的 mpirun"
mpirun -np 16 -N 8 -H nccl-tests-0.nccl-tests:8,nccl-tests-1.nccl-tests:8 \
  -x NCCL_DEBUG -x NCCL_DEBUG_SUBSYS -x NCCL_SOCKET_IFNAME -x NCCL_IB_HCA -x LD_LIBRARY_PATH \
  ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1 -n 20 -w 5 -c 0 -T 600
```

`-T 600` 让网络不通时得到一个错误而不是一个永远不退出的 Job。

**没有 RDMA 网卡的集群**：同一份 Job 去掉 `rdma/...` 请求与 `networks` 注解，改成 `hostNetwork: true` 与 `hostIPC: true`，`NCCL_SOCKET_IFNAME` 指向宿主机的物理网卡名。这样测出的是 socket 路径的数字，意义在于走通"两 Pod 的 NCCL 能互相发现并完成 all_reduce"这一整条流程，并把 `NET/Socket` 的日志形态看一遍——之后在真 RDMA 集群上看到 `NET/Socket` 就知道是回落了。如果宿主机有 RDMA 网卡但没装 device plugin，再加一个 `hostPath: /dev/infiniband` 的挂载与 `privileged: true`，就是"不经 device plugin 的直通"，只适合验证，不适合生产。

### 3. 读 `NCCL_DEBUG=INFO`：只看"走了哪条路"

本篇只需要 INFO 日志里的这几行（`NCCL_DEBUG_SUBSYS=INIT,NET` 足够）：

| 行 | 出处（NCCL 2.32.3） | 含义 |
|---|---|---|
| `NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB … ; OOB net1:192.168.100.11<0>` | `src/transport/net_ib/init.cc` | IB transport 初始化成功；列出全部 HCA、每个的链路层（IB 或 RoCE）与 OOB 接口。设备数 < 期望 → selector 只选了部分网卡、`NCCL_IB_HCA` 漏写，或有端口不是 ACTIVE |
| `NET/IB : No device found.` | `src/transport/net_ib/init.cc` | 容器里没有 uverbs 设备，或 `NCCL_IB_HCA` 一个都没匹配上 → 之后会看到下一行的 Socket |
| `NET/Socket : Using [0]eth0:10.244.2.6<0>` | `src/transport/net_socket/common.cc` | socket transport 用的接口。若这是最终选择，就是回落 |
| `Using network IB   /   Using network Socket` | `src/init.cc` | 最终选择。看到 Socket 就不用再看带宽了 |
| `Channel 00/0 : 0[0] -> 8[0] [send] via NET/IB/0/GDRDMA` | `src/transport/net.cc` | 每个跨机连接用的网卡编号<br/>有 `/GDRDMA` 说明 GPUDirect RDMA 生效，没有 `/GDRDMA` 就是经 host 内存中转<br/>(PCI) 后缀是 GDR 的 PCI 模式 |
| `DMA-BUF is available on GPU device 0` | `src/init.cc` | GPU 这一侧支持 DMA-BUF。这一行在、连接行却没有 `/GDRDMA`，先用 `nvidia-smi topo -m` 看 GPU 到网卡的距离 |

Table: NCCL_DEBUG=INFO 里要看的几行

只要最终选择是 `Using network IB`、`NET/IB : Using` 列出了正确数量的 HCA、OOB 接口是 `net1`、每个 channel 都有 `GDRDMA`，网络这一层就是通的；再慢就不是平台层的问题，而是 NCCL 调优或硬件的范围。按这个顺序读，就是一棵四层决策树，每一层的"否"分支都对应一个明确的修法：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：读 NCCL_DEBUG=INFO 的四层决策树：Using network 是 IB 还是 Socket，HCA 数够不够，OOB 接口是否 net1，每个 channel 有没有 GDRDMA
flowchart TB
    Start["<b>环境变量</b><br/>• NCCL_DEBUG=INFO<br/>• NCCL_DEBUG_SUBSYS=INIT,NET"]
    Q1{"Using network<br/>IB 还是 Socket？"}
    Sock["<b>Using network Socket：回落了</b><br/>• 前面必有 NET/IB : No device found.<br/>• 容器里没有 uverbs：Pod 没请求 rdma/… 资源<br/>• 有 uverbs：NCCL_IB_HCA 写成了 netdev 名，一个都没匹配上"]
    Q2{"NET/IB : Using<br/>HCA 数够？"}
    FewHCA["<b>NET/IB : Using 列出的 HCA 少于期望</b><br/>• NCCL_IB_HCA 漏写、^ 排除过多<br/>• 或 shared plugin 的 selector 只选了部分网卡<br/>• 或有端口不是 ACTIVE"]
    Q3{"OOB 接口<br/>是 net1？"}
    OOB["<b>OOB eth0:10.244…：握手走了 overlay</b><br/>• 握手慢、偶发 timeout<br/>• 设 NCCL_SOCKET_IFNAME=net1"]
    Q4{"每个 channel<br/>都有 /GDRDMA？"}
    NoGDR["<b>via NET/IB/N 后没有 /GDRDMA</b><br/>• 数据经 host 内存中转，带宽明显下降<br/>• 宿主机 lsmod 无 nvidia_peermem → 开 driver.rdma.enabled<br/>• 模块在：nvidia-smi topo -m 看距离，PHB / SYS 超过默认的 NCCL_NET_GDR_LEVEL"]
    OK["<b>网络这一层是通的</b><br/>再慢看大消息 busbw：NCCL 调优或硬件问题，不在平台层"]

    Start --> Q1
    Q1 -- "Socket" --> Sock
    Q1 -- "IB" --> Q2
    Q2 -- "否" --> FewHCA
    Q2 -- "是" --> Q3
    Q3 -- "否" --> OOB
    Q3 -- "是" --> Q4
    Q4 -- "否" --> NoGDR
    Q4 -- "是" --> OK

    classDef bad fill:#fde2e2,stroke:#c0392b;
    classDef good fill:#e3f4e1,stroke:#2e7d32;
    class Sock,FewHCA,OOB,NoGDR bad;
    class OK good;
```

### 4. 常见的坑

| 现象 | 原因 | 怎么定位 / 修 |
|---|---|---|
| `Using network Socket`；带宽是裸机的几分之一 | Pod 没请求 RDMA 资源 → 容器无 uverbs → `"No device found"` → 回落<br/>或 `NCCL_IB_HCA` 写成 netdev 名（要写 `mlx5_N`），一个设备都没匹配上，结果相同 | `ls /dev/infiniband`：空的就给 Pod 加 `rdma/…` 请求<br/>不空就用 `ibv_devinfo` 的名字对照 `NCCL_IB_HCA` |
| `Using network IB` 但 HCA 数少于预期 | `NCCL_IB_HCA` 漏写了几张，或 `^` 排除过多<br/>shared plugin 的 selector 只选了部分<br/>有端口不是 ACTIVE，被 NCCL 跳过 | 看 `"NET/IB : Using"` 那一行列了哪些<br/>`ibv_devinfo` 对照<br/>`NCCL_IB_HCA` 支持前缀匹配、`^` 排除与 `=` 精确（`net_ib/init.cc`） |
| 初始化报 `Bootstrap : no socket interface found` 后退出 | `NCCL_SOCKET_IFNAME` 指向 Pod 里不存在的接口（复制了宿主机上的 `ens1f0`） | 容器里 `ip addr` 看真实名字（Multus 默认叫 `net1`，不是宿主机名） |
| 握手慢、偶发 timeout | `NCCL_SOCKET_IFNAME` 没设，NCCL 选了 `eth0`（overlay）做 OOB<br/>overlay 的 MTU/NAT 有时会拖慢或阻断 | 显式设为 RDMA 侧接口<br/>确认两 Pod 的 `net1` 互通（`ping`） |
| RoCE：`ibv_devinfo` 正常但 NCCL 连不上 | GID 选错：IPv4 vs IPv6、RoCE v1 vs v2 | 2.32.3 默认按 `NCCL_IB_ROCE_VERSION_NUM=2` 与 `NCCL_IB_ADDR_FAMILY` 自动选（`ncclIbGetGidIndex`）<br/>不对时用 `NCCL_IB_GID_INDEX` 固定<br/>`show_gids`（MLNX_OFED/DOCA 附带脚本）看每个 index 对应的地址 |
| IB 通、无 GDRDMA、带宽明显低于裸机 | `nvidia_peermem` 没加载 / 版本不匹配 / GPU Operator 未开 rdma | 宿主机 `lsmod`<br/>`ClusterPolicy` `spec.driver.rdma.enabled`<br/>validator 的 `nvidia-peermem-ready` 状态 |
| 只有部分 GPU 的连接行没有 `/GDRDMA` | 这些 GPU 与网卡之间要经过 CPU（`PHB`）或跨 NUMA（`SYS`），超过默认的 `PXB`（Grace 这类 GPU 与 CPU 用 C2C 相连的平台默认放宽到 `P2C`） | `nvidia-smi topo -m`；这是硬件布局或 `NCCL_NET_GDR_LEVEL` 的问题 |
| `Call to ibv_reg_mr failed with error …` | 没有 `IPC_LOCK`，memlock 上限又太小 | 看 `CapEff` 有没有 `cap_ipc_lock`；`securityContext.capabilities.add IPC_LOCK` |
| Pod Pending，事件 Insufficient `rdma/…` | `rdmaHcaMax` 太小、device plugin 未在该节点运行，或 selector 没匹配到网卡、上报 0 | `kubectl describe node` 看 `rdma/*` 的 Allocatable<br/>调大 `rdmaHcaMax`；看 `DaemonSet` 的 `nodeSelector` 与 NFD 标签；看 device plugin 日志 |
| `rdma-shared-dev-plugin` 启动即退出，请求 `rdma/…` 的 Pod 停在 Pending | 节点处于 exclusive netns 模式 | `rdma system show`；`ValidateRdmaSystemMode` 只接受 shared |

Table: 常见的坑：现象、原因、定位

### 5. 回答核心问题：三层排查表

8 节点 64 卡，容器里 all_reduce 带宽只有裸机的三分之一，按 Pod 的网络配置、device plugin 的资源分配、NCCL 的环境变量三个层面排查：

| 层面 | 可能的问题 | 现象 | 证据在哪 | 修在哪 |
|---|---|---|---|---|
| Pod 的网络配置 | 没有第二张网卡：忘了 `networks` 注解，或 NAD 不在 Pod 的 namespace（`namespaceIsolation`） | 设了 `NCCL_SOCKET_IFNAME=net1`：报错退出<br/>没设：握手走 `eth0` | `kubectl get pod -o yaml` 看 `network-status`<br/>容器里 `ip addr` 只有 `eth0` | 加注解<br/>NAD 放对 namespace 或关 `namespaceIsolation`<br/>检查 multus 的 `readinessindicatorfile` |
| ^^ | 第二张网卡在但不通：IPAM 冲突、子网不同、交换机 VLAN | 握手超时，报错 | 两 Pod 之间 `ping net1`<br/>`ib_write_bw` | 修 NAD 的 `ipam`<br/>IPoIB 的 `pkey`<br/>RoCE 的 VLAN |
| ^^ | NCCL 的 OOB 走了 overlay | 握手慢，数据仍走 IB，带宽不变 | 日志 `"OOB eth0:10.244…"` | `NCCL_SOCKET_IFNAME=net1` |
| device plugin 的分配 | Pod 根本没请求 `rdma/…` | **变慢**：回落 Socket | `ls /dev/infiniband` 为空 | 加 `resources.limits` |
| ^^ | 请求了但节点上报 0 | Pod 停在 Pending | `describe node` 的 Allocatable | 修 selector（`vendors`、`deviceIDs`、`ifNames`）<br/>确认 `DaemonSet` 跑在这些节点 |
| ^^ | 只分到了一部分网卡（selector 按 `ifNames` 只选了几张） | **变慢**：只用这几张 | `"NET/IB : Using"` 列出的 HCA 少于 8 | 一个资源覆盖全部网卡，或按 GPU 亲和拆资源并让 Pod 请求全部 |
| ^^ | 少了 `IPC_LOCK`，memlock 上限又小 | 报错退出 | `"Call to ibv_reg_mr failed"` | `securityContext` |
| ^^ | 节点是 exclusive 模式但用了 shared plugin | Pod 停在 Pending | plugin 启动即退出 | 统一 netns 模式与插件类型 |
| NCCL 的环境变量 | `NCCL_IB_HCA` 漏写或 `^` 排除过多 | **变慢**：只用剩下的几张 | `"Using"` 行 HCA 数不对 | 按 `ibv_devinfo` 的名字写；注意 `^` 与 `=` 语义 |
| ^^ | `NCCL_IB_HCA` 写成 netdev 名 | **变慢**：回落 Socket | `ls /dev/infiniband` 不空，日志却是 `"No device found"` | 改成 `mlx5_N` |
| ^^ | `NCCL_SOCKET_IFNAME` 是宿主机的接口名 | 报错退出 | `"Bootstrap : no socket interface found"` | 改为容器内名字 |
| ^^ | `NCCL_NET_GDR_LEVEL` 太严，或 peermem 没加载且没有 DMA-BUF | **变慢**：经 host 内存中转 | 连接行没有 `/GDRDMA`；`lsmod` 与 `nvidia-smi topo -m` 区分是哪一种 | 开 `driver.rdma.enabled`；按拓扑调 `GDR_LEVEL` |
| ^^ | RoCE 的 GID 自动选择不对 | 建连报错，或带宽极低 | `show_gids` 对照日志里选中的 GID | `NCCL_IB_GID_INDEX` 固定 |

Table: 三层排查表

"三分之一"这个数字能缩小范围：任务还在跑、日志里没有报错，先看表里标着**变慢**的几行。下面的比例是经验量级，不是实测。如果是 socket 回落，通常比三分之一还差得多（而且 CPU 打满）；如果是三分之一到一半，更像是 IB 通了但没有 GDRDMA（数据多经一次 host 内存），或者 8 张网卡只用上了 2～3 张（selector 只选了部分、或 `NCCL_IB_HCA` 写漏了）。先看 `Using network` 那一行，再数 `NET/IB : Using` 列出的设备，两个信息就能把范围缩到一层。

![带宽只有裸机三分之一时 NCCL 走的是哪条路](/img/in-post/rdma-networking-in-containers-one-third-bandwidth.svg)

**说明**：

- 横轴是容器里 `all_reduce` 的带宽与裸机的比值，红色虚线是题目里的三分之一。
- 落在三分之一到一半的两行都已经走上 IB，差的是[全局图](#3-平台的机制全局图)里的 ② 这一段：要么数据多绕一次主机内存，要么 8 张网卡只用上两三张。
- 回落 Socket 对应全局图里的 ④，带宽远低于三分之一，没有固定的数。

## 八、代价与边界

### 1. 在内核和进程里各留下什么

RDMA 这条路留下的东西分布在 etcd、节点内核、容器和进程内存里，其中最容易出问题的一档不在任何 API 对象里。

| 对象 | 谁创建 | 住在哪里 | 活多久 |
|---|---|---|---|
| `NetworkAttachmentDefinition` | 管理员 | etcd | 长期——它是"第二张网卡长什么样"的类型定义 |
| OFED / DOCA 驱动、`nvidia_peermem` | Network Operator 与 GPU Operator 的驱动容器 | 宿主机内核 | 到节点重启或驱动升级；两个 Operator 还要协调先后顺序 |
| RDMA 子系统的 netns 模式（shared / exclusive） | 节点配置 | 节点内核 | 到改配置或重启；节点级的开关，决定容器里能不能看到自己的 RDMA 设备 |
| 容器里的第二块网卡（SR-IOV 的 VF，或共享的 HCA） | Multus 加 RDMA / SR-IOV device plugin | 容器的 netns | Pod 的一生 |
| NCCL 选定的通信路径（IB 还是 socket、GDR 开不开） | NCCL 自己，初始化时枚举 `/dev/infiniband/uverbs*` **探测一次** | 进程内存 | 进程的一生——探测不到就**静默降级**，中途不会再试 |

Table: RDMA 网络这一层在内核和进程里留下的东西

**说明**：

**1、四个地方，四种可见性。**etcd 里的类型定义 `kubectl` 就能看；内核那一档（驱动、netns 模式）要 ssh 上节点看；容器里的第二块网卡要进 Pod 用 `ip addr` 看，或读 Pod 上的 `network-status` 注解；最麻烦的是 NCCL 选的路径——它不在任何 API 对象里，`kubectl` 看不到，只能从日志里倒推。

**2、NCCL 选的路要单独确认。**能力探测只在进程启动时做一次，探测不到不报错，只是**降级**：没有 IB 设备就走 socket，没有 peermem 和 DMA-BUF 就经 host 内存中转。于是"平台铺好了 RDMA"和"引擎真的走了 RDMA"是两件事，要分别确认，后者只能靠读 `NCCL_DEBUG=INFO`。

### 2. 每个机制引入的新问题


| 机制 | 引入的新问题 | 不该用 / 要小心的场景 |
|---|---|---|
| Multus 第二张网卡 | Pod 有两个网络平面，`Service`/`NetworkPolicy`/`DNS` 只管一个<br/>IPAM 是新组件（nv-ipam/whereabouts）要运维<br/>CNI 链多一跳，Pod 创建变慢 | 只有一两台 RDMA 节点的集群——手工 `hostNetwork` 更简单<br/>Pod 数超过 IPAM 池 |
| `rdma-shared-dev-plugin` | 无隔离：一个 Pod 的错误流量影响同节点其他 Pod<br/>`rdmaHcaMax` 是软限制，不是带宽配额<br/>要求 shared netns，与 exclusive 的方案互斥 | 多租户共享节点且需要审计/限速——用 SR-IOV<br/>需要 exclusive netns 的安全要求 |
| SR-IOV device plugin | VF 数受固件限制<br/>VF 配置改动要清空节点<br/>需要 SR-IOV Network Operator 或等价的节点配置 | 训练集群（节点独占，隔离多余、VF 的 QP 配额可能反而限制 NCCL）<br/>没有专人维护固件/驱动矩阵 |
| exclusive netns | 全节点一个模式<br/>与 shared plugin 互斥<br/>切换需要节点上没有在用的 RDMA 设备 | 需要同节点混跑 shared 与 exclusive 需求的场景（不可能） |
| Network Operator + 驱动容器 | 驱动升级 = 重载 `mlx5_core` = 所有用网卡的 Pod 断开<br/>与 GPU Operator 的顺序依赖<br/>两个 Operator 的版本矩阵 | 宿主机已经由别的流程管 OFED（用 `useHostMofed` 并放弃 Operator 管驱动）<br/>内核版本不在预编译镜像列表里（`forcePrecompiled` 会失败） |
| GPUDirect RDMA（peermem） | 驱动/OFED/内核三方版本耦合<br/>peermem 与 OFED 的加载顺序 | GPU 与网卡跨 NUMA 的机器——GDR 被 NCCL 自己关掉，装了也没用 |
| DMA-BUF | 对内核/驱动版本下限高 | 老内核、老驱动 |
| 容器内 nccl-tests 验证 | 需要 MPI 或等价的多进程启动<br/>两 Pod 要跨节点 | 没写 `podAntiAffinity` 时两 Pod 可能落同一节点（测不到网络）<br/>没有 gang scheduling 时一个 Pod 起来、另一个 Pending，`mpirun` 等到 `-T 600` 超时 |

Table: 每个机制引入的新问题

### 3. RDMA 流量绕过 K8s 的网络模型

NetworkPolicy、Service mesh、eBPF 数据面对 verbs 流量一无所知。安全与审计要在 IB 分区（pkey，Network Operator 的 `ibKubernetes`）、RoCE 的 VLAN、或 SR-IOV + exclusive netns 这一层做，不能指望 K8s 原生对象。

## 九、实践

配套代码：[ai-learning-labs/gpu-cluster-and-resources/rdma](https://github.com/arganzheng/ai-learning-labs/tree/main/gpu-cluster-and-resources/rdma)。分两部分：第 1 节不需要 RDMA 网卡，输出是真跑出来的；第 2 节需要两台带 InfiniBand 网卡的 8 卡机器，步骤按源码和官方示例写成，**没有在真硬件上跑过**。

### 1. 没有 RDMA 网卡：用 Soft-RoCE 逐条验证

Linux 内核自带 `rdma_rxe` 模块，能在普通以太网卡上模拟出一个 RoCE 设备。协议在 CPU 上跑，带宽没有参考意义，但设备文件、锁内存、GID、netns 这几条走的是同一套内核代码，正好用来验证第二章那张表。

```bash title="装上模块，在普通网卡上建一个 RDMA 设备"
sudo modprobe rdma_rxe
sudo rdma link add rxe0 type rxe netdev eth0
```

下面的输出来自 GitHub Actions 的 Ubuntu 虚拟机（内核 7.0.0，docker 容器，perftest 的 `ib_write_bw` 做收发），完整输出在 `expected/out.txt`。

**设备文件。** 不挂设备文件时，容器在 sysfs 里看得到 `rxe0`，但打不开：

```console title="容器不加 --device"
$ ls /sys/class/infiniband
rxe0
$ ls /dev/infiniband
ls: cannot access '/dev/infiniband': No such file or directory
$ ibv_devinfo
No IB devices found
```

加上 `--device /dev/infiniband/uverbs0`，`ibv_devinfo` 就列出 `rxe0`，`state` 是 `PORT_ACTIVE`，`link_layer` 是 `Ethernet`。排障时只看 `/sys/class/infiniband` 会误判，要看 `/dev/infiniband`。

**锁内存的权限。** 两个容器之间跑 `ib_write_bw`，每次只改一个条件：

| memlock 上限 | `IPC_LOCK` | `ulimit -l` 显示 | `CapEff` | 结果 |
|---|---|---|---|---|
| 64 KB | 没给 | 64 | `00000000a80425fb` | `Couldn't allocate MR`，退出码 1 |
| 64 KB | 给了 | **64** | `00000000a80465fb` | 跑通 |
| 不限 | 没给 | unlimited | `00000000a80425fb` | 跑通 |

Table: memlock 与 IPC_LOCK 的三种组合

第二行说明了为什么不能拿 `ulimit -l` 判断：它还是 64，但已经能注册内存了。两个 `CapEff` 只差 `0x4000` 这一位，就是 `CAP_IPC_LOCK`。

**GID 与 netns。** 让容器用自己的网络命名空间，看它的 IP 和读到的 GID：

```console title="容器的 IP 是 172.17.0.2，GID 却是宿主机网卡的"
$ ip -br addr
lo               UNKNOWN        127.0.0.1/8 ::1/128
eth0@if15        UP             172.17.0.2/16
$ cat /sys/class/infiniband/rxe0/ports/1/gids/1
0000:0000:0000:0000:0000:ffff:0a01:0072
```

`0a01:0072` 换成十进制是 `10.1.0.114`，宿主机网卡的地址。shared 模式下 GID 表不分 netns，两个容器用这个 GID 照样连得通。这也是 RDMA 流量绕过 Pod 网络的直接证据：包的源地址不是 Pod 的 IP。

**exclusive 模式。** 已经有容器网络时改不动，要在加载模块时就设好：

```console title="改成 exclusive，容器里就看不到设备了"
$ sudo rdma system set netns exclusive
error: Device or resource busy
$ sudo modprobe ib_core netns_mode=0          # 先卸掉所有 RDMA 模块再加载
$ rdma system
netns exclusive privileged-qkey off monitor on copy-on-fork on
$ docker run --rm --device /dev/infiniband/uverbs0 rdma-lab:1 ibv_devinfo
No IB devices found
```

设备文件照样挂进去了，容器还是找不到设备。下一步本该是用 `rdma dev set rxe0 netns …` 把它移进容器，但 Soft-RoCE 不支持，报 `Operation not supported`，这一步要真网卡才能验证。

### 2. 有 RDMA 网卡的集群：装驱动、建 net1、跑 nccl-tests

需要两台 8 卡机器，各有 InfiniBand 网卡，已经装好 GPU Operator。清单在 `k8s/` 目录：

```text title="rdma/k8s/ 目录"
nicclusterpolicy.yaml        第六章的最小 NicClusterPolicy
ippool.yaml                  nv-ipam 的地址段，net1 从这里分 IP
nad-ipoib.yaml               net1：在 IB 网口上建 IPoIB 子接口
nad-hostdevice.yaml          变体：把整张网卡或一个 VF 搬进 Pod，注释里有 macvlan 的写法
rdma-plugin-configmap.yaml   不用 Network Operator、单独部署 shared device plugin 时才要
nccl-tests-job.yaml          两个 Pod：1 号跑 sshd，0 号跑 mpirun
```

1. **装网卡驱动。** 按 NVIDIA 文档用 Helm 装 Network Operator，再 `kubectl apply -f nicclusterpolicy.yaml`。等 `mofed`、`rdma-shared-dp-ds` 和 nv-ipam 的 Pod 都 Ready。
2. **让网卡能读写显存。** GPU Operator 的 `driver.rdma.enabled` 默认是 `false`，走 `nvidia_peermem` 要改成 `true`；走 DMA-BUF 不用改。GPU 驱动先于 OFED 装好的，改完要等驱动 Pod 重启一次，`nvidia_peermem` 才针对新的 `ib_core` 加载。
3. **确认节点报上来了。** `kubectl describe node <节点>` 的 Allocatable 里有 `rdma/rdma_shared_device_a: 63`。是 0 就回头查 selector。
4. **建 `net1`。** `kubectl apply -f ippool.yaml -f nad-ipoib.yaml`，`master` 改成自己机器上的 IPoIB 口。RoCE 换成 macvlan；SR-IOV 换 `nad-hostdevice.yaml`，同时在 `NicClusterPolicy` 里加 `sriovDevicePlugin`、Pod 改请求 `nvidia.com/hostdev`。
5. **跑 nccl-tests。** 先建 ssh 密钥的 Secret（命令写在清单开头），再 `kubectl apply -f nccl-tests-job.yaml`。只看 0 号 Pod 的日志：

```bash title="看 0 号 Pod 的日志"
kubectl logs -l job-name=nccl-tests,batch.kubernetes.io/job-completion-index=0 -c nccl --tail=-1
```

读日志的顺序是：先在 `NET/IB : Using` 那一行数网卡，再看 `Using network` 是不是 `IB`，再找 `GDRDMA`，最后看大消息的 busbw。

## 十、本文小结

### 1. 要点回顾

- **NCCL 走 RDMA 时要什么**
  - 建 MR、QP、CQ 要经 `/dev/infiniband/uverbsN` 进内核；收发数据时进程写门铃、网卡 DMA，不进内核。
  - 缺设备文件、缺 GPUDirect RDMA、网卡离得远，NCCL 不报错，只是变慢。
  - 缺锁内存的权限、缺 RDMA 侧的 IP，直接报错退出。
  - InfiniBand 的 IP 只用来握手，一个就够；RoCE 的 GID 由 IP 生成，每张网卡都要有。
- **为什么不够**
  - 默认 CNI 给 Pod 一张 veth 走 overlay，数据经 host 内存与内核协议栈
  - NCCL 需要三样：`/dev/infiniband` 设备文件、peermem/DMA-BUF 注册显存、一个 RDMA 侧 IP 做握手
  - 缺前两样不报错，只是降级：没有设备文件就回落（`"NET/IB : No device found."` → `"Using network Socket"`），没有 peermem/DMA-BUF 就经 host 内存中转
  - 缺 RDMA 侧 IP 或锁内存的权限会直接报错，不回落
- **第二张网卡**
  - Multus（thin 或 thick）当元插件；`NetworkAttachmentDefinition`（`k8s.cni.cncf.io/v1`）装 CNI 配置
  - Pod 注解 `k8s.v1.cni.cncf.io/networks` 引用 NAD；NAD 注解 `k8s.v1.cni.cncf.io/resourceName` 关联 device plugin；Multus 写回 `network-status`
  - 四种接入：
    - host-device：整卡/VF 独占
    - macvlan：RoCE 共享
    - ipoib：IB 共享
    - sriov：VF 独占，带 VLAN/MAC
  - Network Operator 的 `HostDeviceNetwork` / `MacvlanNetwork` / `IPoIBNetwork` 生成前三种的 NAD
- **设备进容器**
  - `rdma-shared-dev-plugin`：`configList[].resourceName/rdmaHcaMax/selectors` → `rdma/<name>` 资源，Allocate 挂该组网卡全部 uverbs/umad/issm + `rdma_cm`；要求 netns shared，无隔离、无 GPU 亲和
  - SR-IOV device plugin：一 VF 一 Pod，`isRdma` 挂 VF 的 RDMA 设备，通常配 exclusive netns
  - 容器要 `IPC_LOCK`（或足够大的 memlock）；缺了 `ibv_reg_mr` 报错退出
  - `rdma system set netns shared|exclusive` 是节点级全局开关
- **两个 Operator**
  - `NicClusterPolicy`（`mellanox.com/v1alpha1`）：
    - `ofedDriver`：DOCA-OFED 驱动容器
    - `rdmaSharedDevicePlugin` / `sriovDevicePlugin`：config 原样透传
    - `secondaryNetwork.{multus,cniPlugins,ipoib}`、`nvIpam`
  - `ClusterPolicy` 的 `spec.driver.rdma.{enabled,useHostMofed}` 管 nvidia-peermem sidecar
  - 顺序：OFED 先、GPU 驱动后
  - `nvidia_peermem` 与 DMA-BUF 二选一即可，NCCL 都能探测
- **验证**
  - 顺序：`ls /dev/infiniband` → `ibv_devinfo` → `rdma link` → `ip addr` → `CapEff` 有没有 `IPC_LOCK` → `ib_write_bw` → nccl-tests
  - INFO 日志看这几行：
    - `NET/IB : Using`：数 HCA、看 OOB 接口
    - `Using network IB/Socket`
    - `via NET/IB/N/GDRDMA`
    - 没有 `/GDRDMA`：模块没加载，或网卡太远（`nvidia-smi topo -m`）
- **核心问题**（任务还在跑、只是慢，查未请求资源、部分网卡、`IB_HCA`、GDR；其余几项的表现是报错或 Pending）
  - Pod 网络：注解、NAD、IPAM、OOB 接口
  - device plugin：未请求、selector、部分网卡、`IPC_LOCK`、netns 模式
  - NCCL 环境：`IB_HCA` 名字与 `^=` 语义、`SOCKET_IFNAME` 容器内名字、`NET_GDR_LEVEL`、RoCE 的 `GID_INDEX`

### 2. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎需求 | K8s 的空缺 | 平台机制 | 代价 |
|---|---|---|---|
| NCCL 要一个 RDMA 侧 IP 做握手 | 一 Pod 一网卡，只有 overlay | Multus + `NetworkAttachmentDefinition`（host-device / macvlan / ipoib） | 第二个网络平面<br/>IPAM 组件<br/>Pod 创建慢 |
| NCCL 要打开 `/dev/infiniband/*` | 没有 RDMA 资源类型，设备不进容器 | `rdma-shared-dev-plugin`（`rdma/<name>`）或 SR-IOV device plugin（一 VF 一 Pod） | shared 无隔离<br/>SR-IOV 运维重<br/>netns 模式全节点二选一 |
| 网卡要直接读写显存 | 内核模块不归 K8s 管 | Network Operator `ofedDriver` + GPU Operator `driver.rdma`（`nvidia_peermem`）或 DMA-BUF | 三方版本耦合<br/>驱动升级断网<br/>跨 NUMA 时无效 |
| 注册内存要 pin | 容器默认 memlock 很小 | `securityContext` `IPC_LOCK` | 放宽了一项隔离 |
| "走了哪条路"要可验证 | K8s 只知道 Pod Running | 容器内清单 + `NCCL_DEBUG=INFO` 判读 | 需要 MPI/多 Pod 启动；要人读日志 |

Table: 引擎需求 → K8s 空缺 → 平台机制 → 代价：RDMA 网络

### 3. 本篇涉及的源码与 CRD 位置

| 项目 | 路径 | 关键符号 / 内容 |
|---|---|---|
| Multus CNI v4.3.2 | `pkg/k8sclient/k8sclient.go` | `networkAttachmentAnnot`（`k8s.v1.cni.cncf.io/networks`）· `resourceNameAnnot`（…`/resourceName`）· `defaultNetAnnot`<br/>`GetNetAttachDef`<br/>`getKubernetesDelegate` 读 `resourceName` |
| ^^ | `pkg/draclient/draclient.go` | `GetPodResourceMap`：按 `ResourceClaim` 分配结果查 `ResourceSlice`，读设备属性 `k8s.cni.cncf.io/resourceName` / `deviceID` |
| ^^ | `docs/thick-plugin.md` · `deployments/multus-daemonset{,-thick}.yml` | `thin/thick` 两种形态；`daemon-config.json` |
| ^^ | `docs/configuration.md` | `clusterNetwork/delegates` · `namespaceIsolation` · `readinessindicatorfile` |
| ^^ | `docs/how-to-use.md` · `examples/macvlan-pod.yml` | NAD 与 networks 注解的写法（JSON 形式含 `interface/ips/gateway`） |
| k8s-rdma-shared-dev-plugin v1.5.4 | `pkg/types/types.go` | `UserConfigList.configList/periodicUpdateInterval`<br/>`UserConfig.resourceName/resourcePrefix/rdmaHcaMax/devices/selectors`<br/>`Selectors.vendors/deviceIDs/drivers/ifNames/linkTypes` |
| ^^ | `pkg/resources/resources_manager.go` | `rdmaHcaResourcePrefix` = `"rdma"`；`ValidateRdmaSystemMode`（拒绝 exclusive） |
| ^^ | `pkg/resources/server.go` | `Allocate`（Devices 或 CDI 注解）<br/>`resourceName` = `prefix/name`<br/>`rdmaHcaMax` 个 Device<br/>`cdiResourcePrefix` = `"nvidia.com"` |
| ^^ | `pkg/resources/rdma_device_spec.go` · `pkg/utils/utils.go` | `requiredRdmaDevices`（`rdma_cm/umad/uverbs`）<br/>`Get`<br/>`VerifyRdmaSpec`<br/>`GetRdmaDevices` |
| ^^ | `deployment/k8s/base/configmap.yaml` · `example/test-hca-pod.yaml` | 配置示例；`IPC_LOCK` 与 `rdma/hca_shared_devices_a` 请求 |
| NVIDIA Network Operator v26.10.1 | `api/v1alpha1/nicclusterpolicy_types.go` | `NicClusterPolicySpec.ofedDriver/rdmaSharedDevicePlugin/sriovDevicePlugin/secondaryNetwork/nvIpam/ibKubernetes/`…<br/>`OFEDDriverSpec`<br/>`DevicePluginSpec.useCdi`<br/>`SecondaryNetworkSpec.multus/cniPlugins/ipoib`<br/>`MultusSpec.deploymentType`<br/>`DriverUpgradePolicySpec` |
| ^^ | `api/v1alpha1/groupversion_info.go` | `mellanox.com/v1alpha1` |
| ^^ | `api/v1alpha1/{hostdevicenetwork,ipoibnetwork,macvlannetwork}_types.go` | `networkNamespace/resourceName/master/mode/mtu/ipam` |
| ^^ | `manifests/state-hostdevice-network/0010-hostdevice-net-cr.yml` | 生成的 NAD：type `host-device` + `resourceName` 注解 |
| ^^ | `manifests/state-ipoib-network/0010-ipoib-net-cr.yaml` | 生成的 NAD：type `ipoib` + `master` |
| ^^ | `manifests/state-ofed-driver/0050_ofed-driver-ds.yaml` | `/run/mellanox/drivers` · `/dev/infiniband` · `/etc/modprobe.d/ib_core.conf` |
| ^^ | `manifests/state-rdma-shared-device-plugin/` | `ConfigMap` 与 `DaemonSet`（`hostNetwork`，挂 `/dev`） |
| ^^ | `example/crs/*.yaml` · `example/*.yml` · `example/sriov-network/` | `NicClusterPolicy` 示例<br/>`rdma-gpu-test-pod`<br/>SR-IOV 的 `isRdma` |
| ^^ | `controllers/mofed_wait_labels.go` · `pkg/nodeinfo/attributes.go` | `network.nvidia.com/operator.mofed.wait` |
| ^^ | `docs/host-ofed.md` · `docs/mofed-container-env-vars.md` | 宿主机 OFED 与 Operator 共存；驱动容器 env |
| NVIDIA GPU Operator v26.7.3 | `api/nvidia/v1/clusterpolicy_types.go` | `DriverSpec.GPUDirectRDMA`（json `rdma`）：`Enabled/UseHostMOFED`<br/>`GDRCopySpec`（`gdrcopy`） |
| ^^ | `controllers/object_controls.go` | `transformPeerMemoryContainer`；`GPU_DIRECT_RDMA_ENABLED` / `USE_HOST_MOFED` / `MOFED_ENABLED` |
| ^^ | `assets/state-driver/0500_daemonset.yaml` | `nvidia-peermem-ctr`（`reload_nvidia_peermem` / `probe_nvidia_peermem`）· `/run/mellanox/drivers` 挂载 |
| ^^ | `cmd/nvidia-validator/main.go` | `nvidia-peermem-ready`；`lsmod` 检查 |
| ^^ | `internal/nodeinfo/attributes.go` | `NodeLabelWaitOFED` |
| NCCL 2.32.3（仅日志与变量） | `src/transport/net_ib/{init,connect,gdr,p2p}.cc` | `NCCL_IB_HCA`（`^/=` 语义）· `NCCL_IB_GID_INDEX` · `NCCL_IB_ROCE_VERSION_NUM` · `NCCL_IB_ADDR_FAMILY` · `ncclIbGetGidIndex` · `ibGdrSupportInitOnce`（`nvidia_peermem`）· `ncclIbDmaBufSupport` · `"NET/IB : Using …; OOB …"` · `"NET/IB : No device found."` |
| ^^ | `src/transport/net_socket/common.cc` · `src/misc/socket.cc` | `"NET/Socket : Using …"`；`NCCL_SOCKET_IFNAME` |
| ^^ | `src/bootstrap.cc` | `"Bootstrap : no socket interface found"` |
| ^^ | `src/init.cc` · `src/plugin/net.cc` | `"Using network %s"`<br/>`NCCL_NET`<br/>`NCCL_DMABUF_ENABLE`<br/>`"DMA-BUF is available on GPU device %d"`<br/>内部插件顺序 IB → Socket |
| ^^ | `src/transport/net.cc` · `src/graph/paths.cc` | `"via NET/%s/%d/GDRDMA"`<br/>`NCCL_NET_GDR_LEVEL`<br/>`ncclTopoCheckGdr`（判定日志是 TRACE 级）<br/>`ncclTopoNeedFlush` |
| nccl-tests 2.22.0 | `src/common.cu` · `src/control_mpi.h` | 参数表<br/>MPI 的使用<br/>`-T` 超时 |

Table: 本篇涉及的源码与 CRD 位置

## 十一、自测

1. 节点 A 的进程对节点 B 发起一次 RDMA WRITE。这一路上哪些步骤要进内核？B 的进程会不会被唤醒？

   <details markdown="1"><summary>答案</summary>

   数据路径上一步都不进内核：A 的进程写 WQE、敲门铃都是用户态的内存写，网卡按 lkey 读 A 的 MR、按 rkey 写 B 的 MR，完成写进 A 的 CQ。内核只在之前建 MR、QP、CQ 和映射门铃页时经 `/dev/infiniband/uverbsN` 参与。B 的进程和内核都不会被唤醒；要让 B 知道数据到了，得用 RDMA WRITE WITH IMM 在 B 的 CQ 里留一条完成。

   </details>

2. NCCL 日志出现 `NET/IB : No device found.` 然后 `Using network Socket`，容器里 `ls /dev/infiniband` 是空的——问题在哪一层？

   <details markdown="1"><summary>答案</summary>

   device plugin 层：Pod 没申请 `rdma/<name>` 资源，所以 RDMA 设备没有挂进容器。selectors 没匹配到网卡、或 netns 模式与 plugin 要求不符（shared plugin 要 shared）时，节点上报的是 0，申请了资源的 Pod 会停在 Pending，不会跑到这一步。

   </details>

3. Multus 的 NAD 上 `k8s.v1.cni.cncf.io/resourceName` 注解做什么？漏了会怎样？

   <details markdown="1"><summary>答案</summary>

   把这个 NAD 与 device plugin 的资源名（如 `nvidia.com/hostdev` 或 SR-IOV 的 VF 资源）关联：Multus 从 kubelet 的设备分配记录里取出分到的设备，以 `deviceID` 传给 `host-device` 或 `sriov` CNI。只有这两种接法需要它；漏了，CNI 不知道该把哪张网卡搬进 Pod。macvlan / ipoib 配 RDMA shared device plugin 时不需要这个注解：IP 接口与 `/dev/infiniband` 设备文件是两条独立的链。

   </details>

4. host-device、macvlan、ipoib、sriov 四种接入各适合什么？各自的代价？

   <details markdown="1"><summary>答案</summary>

   host-device：整张网卡或一个 VF 独占进 Pod，性能最好、隔离最好，但一节点能起的 Pod 数受网卡 / VF 数限制；macvlan：多个 Pod 共享一张 RoCE 网卡（各有 MAC），性能好、无隔离；ipoib：IB 网卡上的 IP over IB 共享，最灵活、bootstrap 方便，但只是控制面，数据面仍靠 verbs；sriov：分配一个 VF，CNI 再给它配 VLAN/MAC，一个 VF 一个 Pod，隔离最强、可配 exclusive netns，代价是 VF 配置、固件依赖和 SR-IOV Network Operator 那一套运维面。

   </details>

5. 容器里 `ib_write_bw --use_cuda` 报注册显存失败，最可能缺什么？

   <details markdown="1"><summary>答案</summary>

   去掉 `--use_cuda` 再跑一次来区分：

   - 不加也失败：主机内存同样锁不住，Pod 没有 `IPC_LOCK` capability，`ulimit -l` 又太小。NCCL 会在建连时报 `Call to ibv_reg_mr failed` 退出。
   - 只有加了才失败：宿主机没加载 `nvidia_peermem`，也没有可用的 DMA-BUF。NCCL 不报错，关掉 GDR、经主机内存中转。

   </details>

6. GPU 与网卡在容器里被分到了不同 PCIe root complex 下，NCCL 会怎样？日志里怎么看出来？怎么修？

   <details markdown="1"><summary>答案</summary>

   `NCCL_NET_GDR_LEVEL` 默认 `PXB`（GPU 与 CPU 用 C2C 相连的平台放宽到 `P2C`），路径超过它 GDR 被关，数据经主机内存中转，带宽打折。日志里连接行没有 `/GDRDMA`，但不会说原因（判定那行是 TRACE 级）；`DMA-BUF is available` 在、或宿主机有 `nvidia_peermem`，而 `nvidia-smi topo -m` 里这对 GPU 与网卡是 `PHB` 或 `SYS`，就是距离的问题。修：让 device plugin 的 GPU 与 RDMA 分配带拓扑亲和（SR-IOV plugin + 节点拓扑、或每 GPU 一个 rdma 资源组），而不是直接放宽 `GDR_LEVEL`。

   </details>

[^q0]: 任务还在跑、只是慢，说明 NCCL 安静地降级了：没走 IB、没开 GDRDMA，或少用了网卡。同样三个层面里还有一些问题会直接报错或让 Pod Pending，不会表现成三分之一。三分之一到一半更像是 IB 通了但没有 GDRDMA（数据多经一次主机内存），或 8 张网卡只用上了 2～3 张；完全回落 Socket 通常比三分之一还差得多，而且 CPU 打满。**Pod 的网络配置**（影响握手，表现是报错或握手慢，IB 的数据带宽不变）：没有第二张网卡（忘了 `k8s.v1.cni.cncf.io/networks` 注解，或 NAD 不在 Pod 的 namespace），容器里 `ip addr` 只有 `eth0`；第二张网卡在但不通（IPAM 冲突、子网不同、交换机 VLAN）；NCCL 的带外握手走了 overlay，日志是 `OOB eth0:10.244…`（[第四章](#四第二张网卡multus-与-networkattachmentdefinition)）。**device plugin 的资源分配**：变慢的有两种：Pod 没请求 `rdma/…` 资源，容器里 `ls /dev/infiniband` 为空，日志 `NET/IB : No device found.` → `Using network Socket`；selector 只选了部分网卡，`NET/IB : Using` 列出的 HCA 少于 8。直接暴露的有：缺 `IPC_LOCK` 且 memlock 太小，报 `Call to ibv_reg_mr failed` 退出；节点上报 0，或节点是 exclusive netns 模式却用了 shared plugin，Pod 停在 Pending（[第五章](#五把-rdma-设备给容器)）。**NCCL 的环境变量**：变慢的有：`NCCL_IB_HCA` 漏写或 `^` 排除过多，只用上部分网卡；写成 netdev 名，一个都没匹配上，回落 Socket；`NCCL_NET_GDR_LEVEL` 太严，或宿主机没加载 `nvidia_peermem` 又没有 DMA-BUF，channel 行没有 `/GDRDMA`。报错的有：`NCCL_SOCKET_IFNAME` 写成宿主机的接口名，报 `Bootstrap : no socket interface found`；RoCE 的 GID 自动选择不对，用 `NCCL_IB_GID_INDEX` 固定。排查按验证清单的顺序：`ls /dev/infiniband` → `ibv_devinfo` → `rdma link` → `ip -d addr` → `CapEff` 里有没有 `IPC_LOCK` → 两个 Pod 之间 `ib_write_bw` → 最后 `all_reduce_perf` 加 `NCCL_DEBUG=INFO`，看 `Using network` 那一行，再数 `NET/IB : Using` 列出的设备（[第七章](#七容器内验证与排障)）。
