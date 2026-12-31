---
layout: post
series: communication-and-interconnect
title: "通信与互联（04）：NCCL 架构（上）——初始化：看清机器，建好 channel 和时间表"
subtitle: "NCCL Architecture, Part 1: Initialization — Topology, Channels and the Tuning Table"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-06-08
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 NCCL 2.32.3 发布于本文日期之后。

训练脚本里一句 `dist.all_reduce(t)`，底下是 NCCL 在搬数据。[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)讲了 ring 算法每一步该传哪一块，[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)和[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)讲了卡与卡、机器与机器之间有哪些路。NCCL 把两头接上：它看清这台机器有哪些路，再用这些路把数据送到对端。

NCCL 的工作分初始化和执行两个阶段。本篇讲**初始化**：创建 communicator 时做一次，看清机器、建好 channel，再填好一张时间表（NCCL 叫调优表），记下每种算法要花多久。每次 `all_reduce` 怎样用上它们，由[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)讲。

本篇要回答三个问题：

> **一个进程刚启动时，只知道自己是几号 rank。NCCL 怎样知道机器里有哪些路、同时能走几条？[^q0] 准备好的 channel 和连接，在内存里到底是什么？[^q1] 还不知道要传多大的数据，NCCL 怎么就能提前给每种算法估好时间？[^q2]**

## 一、总览：NCCL 的全貌与初始化的产物

### 1. NCCL 的两个阶段

上、下两篇一起回答一个问题：**训练脚本里一句 `dist.all_reduce(t)`，NCCL 怎样知道该走哪条路、用哪种算法，又怎样把数据送到对端？**

NCCL 分两段来做。**初始化**在 `ncclCommInitRank` 里完成：一组要互相通信的 rank 建立一个 **communicator**。它可以慢，几百毫秒到几秒，但只做一次。**执行**在每次 `ncclAllReduce` 时发生，必须快，所以只查表、填参数，不再做任何搜索。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：NCCL 架构总图（上篇视角）：蓝色的初始化是本篇的内容，灰色的执行是下篇的内容
flowchart TB
  subgraph INIT["上篇：初始化 ncclCommInitRank，与消息大小无关，只做一次"]
    direction TB
    A["<b>看清机器</b><br/>• bootstrap：各 rank 互相找到<br/>• 拓扑探测：PCIe 树、NVLink、网卡<br/>• 路径计算：每对设备的类型与带宽"]
    B["<b>找出能走的路</b><br/>• 图搜索：放得下几条 ring 和 tree"]
    C["<b>建好 channel 与连接</b><br/>• 一条 ring 变成一条 channel<br/>• 到邻居的 buffer、head、tail"]
    T["<b>填好调优表</b><br/>• 算法 × 协议，每格一对延迟和带宽"]
    A -->|"机器的图、每条路多宽"| B
    B -->|"几条、GPU 的顺序"| C
    B -->|"几条、每条多宽"| T
  end
  subgraph RUN["下篇：执行 ncclAllReduce，每次调用只查表、不搜索"]
    direction TB
    S["<b>选算法和协议</b><br/>• 代入消息大小，取最快的一格"]
    K["<b>切分并启动 kernel</b><br/>• 一个 kernel，每条 channel 一个 block"]
    P["<b>把数据送到对端</b><br/>• 机器内：kernel 直接写对端显存<br/>• 跨机器：proxy 线程交给网卡"]
    S -->|"算法、协议、channel 数"| K
    K -->|"一步步收、累加、发"| P
  end
  T -. "调优表：查表取最小" .-> S
  C -. "channel、连接、buffer" .-> K
  classDef on fill:#dbeafe,stroke:#1d4ed8,stroke-width:3px;
  classDef off fill:#f3f4f6,stroke:#9ca3af,color:#6b7280;
  class A,B,C,T on;
  class S,K,P off;
```

初始化交给执行两样东西，就是图里的两条虚线：**channel 与连接**，说明数据可以怎样走；**调优表**，说明每种走法要花多久。两篇的分工是：

| 篇 | 讲哪一段 | 回答什么 |
|---|---|---|
| 上篇（本篇） | 初始化 | 机器里有哪些路、同时能走几条<br/>channel 和连接在内存里是什么<br/>还不知道消息多大，怎样先给每种算法估好时间 |
| [下篇](/nccl-architecture-execution-how-one-all-reduce-runs.html) | 执行 | 不同的机器为什么选出不同的算法和协议，不让它选要付出什么代价<br/>1 MB 数据怎样切、由谁搬，对端怎样知道写完了<br/>跨机器时为什么还要一个 CPU 线程 |

Table: 上、下两篇各回答什么

### 2. 本篇的主线

本篇按初始化的先后顺序组织，每一步都用上一步的结果：先让各个 rank 互相找到，再把机器画成图，在图上算路径、找 ring；有了 ring，一边建 channel 和连接，一边给每种算法和协议估出延迟和带宽。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：看清机器、找出能走的路，再建好 channel 与连接、填好调优表，最后在日志里逐项核对
flowchart TB
  subgraph SEE["看清机器（第二到四章）"]
    direction TB
    C2["<b>bootstrap（第二章）</b><br/>• 各 rank 互相找到<br/>• 交换信息、取一致的值"]
    C3["<b>拓扑探测（第三章）</b><br/>• 机器画成一张图<br/>• 每条链路标上带宽"]
    C4["<b>路径计算（第四章）</b><br/>• 每两个设备之间走哪条路<br/>• 能不能直连、能不能 GDR"]
    C2 -->|"知道同机有谁"| C3
    C3 -->|"有了图和带宽"| C4
  end
  subgraph FIND["找出能走的路（第五章）"]
    C5["<b>图搜索（第五章）</b><br/>• 放得下几条 ring、每条多宽<br/>• 拼成全局的 ring 和 tree"]
  end
  subgraph CONN["建好 channel 与连接（第六、七章）"]
    direction TB
    C6["<b>channel（第六章）</b><br/>• 一条 channel 里装着什么<br/>• 条数怎样定、多了有什么代价"]
    C7["<b>连接与 buffer（第七章）</b><br/>• P2P、SHM、NET 三种连法<br/>• buffer、head、tail 在哪块内存"]
    C6 -->|"每条 channel 都要有通往邻居的连接"| C7
  end
  subgraph TUNE["填好调优表（第八、九章）"]
    direction TB
    C8["<b>候选（第八章）</b><br/>• 七种算法 × 三种协议<br/>• 这台机器上哪些能用"]
    C9["<b>调优表（第九章）</b><br/>• 每种组合一对延迟和带宽"]
    C8 -->|"剩下的候选，各填一格"| C9
  end
  C10["<b>读初始化日志（第十章）</b><br/>• 在日志里找到以上每一步"]
  C4 -->|"路径的类型和带宽"| C5
  C5 -->|"ring、tree 的条数和顺序"| C6
  C5 -->|"条数、每条的带宽"| C8
  C7 -->|"对照真实输出"| C10
  C9 -->|"对照真实输出"| C10
  classDef see fill:#e8f0fe,stroke:#3367d6;
  classDef find fill:#fff3e0,stroke:#ef6c00;
  classDef conn fill:#e8f5e9,stroke:#2e7d32;
  classDef tune fill:#fce4ec,stroke:#ad1457;
  classDef log fill:#f3e5f5,stroke:#7b1fa2;
  class C2,C3,C4 see;
  class C5 find;
  class C6,C7 conn;
  class C8,C9 tune;
  class C10 log;
```

**说明**：

- **bootstrap**：各个 rank 分布在不同的进程和机器上，先要互相找到（[第二章](#二bootstrap各个-rank-怎样互相找到)）。
- **拓扑探测**：把 GPU、网卡、交换芯片和它们之间的链路画成一张图（[第三章](#三拓扑探测把机器画成一张图)）。
- **路径计算**：在图上算出每两个设备之间怎样走、有多宽、经不经过 CPU（[第四章](#四路径计算两个设备之间怎样走)）。
- **图搜索**：找出能同时放下几条 ring（[第五章](#五图搜索放得下几条-ring)）。
- **channel**：一条 ring 对应一条 channel，数据就是分给各条 channel 去搬的（[第六章](#六channel一条-ring-变成一条-channel)）。
- **连接与 buffer**：每条 channel 要有通往邻居的连接，连接里是中转 buffer 和两个计数器（[第七章](#七连接与-buffer怎样连到对端)）。
- **候选**：排除这台机器用不了的算法和协议（[第八章](#八候选哪些算法和协议能用)）。
- **调优表**：给剩下的每种组合填一对延迟和带宽（[第九章](#九调优表给每种组合填延迟和带宽)）。
- **读初始化日志**：以上每一步都会在日志里留下一行（[第十章](#十读初始化日志)）。

### 3. 先用 1 MB 把全程走一遍

后面几章讲的都是准备工作。为了知道它们在为什么做准备，先看一次 all_reduce 从头到尾发生了什么。

两台机器，每台 4 张 H100，机器内是 NVLink，机器间是 InfiniBand。8 个 rank 对 1 MB（$$2^{20}$$ 字节，262144 个 float32）做一次 all_reduce：

1. **选**：按 1 MB 去查调优表，假设选出 Ring 算法、Simple 协议。
2. **切**：1 MB 切成 8 份，交给 8 条 **channel**，每条 128 KiB，同时搬。
3. **搬**：每条 channel 上，8 个 rank 排成一个环。每个 rank 从前一个收一块、加上自己的、写给后一个，一共 14 步。
4. **过网**：对端在另一台机器上时，GPU 先写进本机的 buffer，再由一个 CPU 线程（**proxy**）让网卡发走。

channel 0 上的环是这样走的：

![channel 0 的 ring 在两台机器上的走法：机器内三跳直接写对端显存，3→4 与 7→0 两跳经网卡](/img/in-post/nccl-architecture-two-machine-ring.svg)

8 跳里有 6 跳在机器内，2 跳跨机器。对着这个过程，就能看出初始化要准备什么：

| 执行时要用到 | 初始化怎样准备 |
|---|---|
| 一共几条 channel，每条上谁排在谁后面 | 看清机器，搜出 ring（第二到六章） |
| 写到对端哪个地址，怎样知道那里能不能写 | 建好连接和 buffer（第七章） |
| 1 MB 该用哪种算法、哪种协议 | 填好调优表（第八、九章） |

Table: 执行要用的东西与初始化的对应关系

本篇会反复用到两个词，先说清楚：

- **算法**决定数据按什么路线走。Ring 是所有 rank 排成环，一步传给下一个；Tree 是先沿树往上汇总，再从根往下发；NVLS 是交给 NVSwitch 累加。
- **协议**决定数据写进对端的 buffer 之后，怎样让对端知道可以读了。一共三种，各有取舍：

| 协议 | 怎样通知 | 每步延迟 | 带宽效率 |
|---|---|---|---|
| LL | 每 8 字节数据带一个 8 字节标记 | 最低 | 50% |
| LL128 | 每 120 字节数据带一个 8 字节标记，要求 NVLink | 居中 | 约 94% |
| Simple | 写完一整块，再推一个计数器 | 最高 | 接近 100% |

Table: 三种协议的取舍（机制见下篇[「三种协议」](/nccl-architecture-execution-how-one-all-reduce-runs.html#六三种协议对端怎样知道数据到了)一章）

### 4. NCCL 里有哪些对象

初始化和执行各留下一批对象。它们分布在四个地方：主机内存、显存、proxy 线程、另一个进程也能看到的共享内存；活的时间也差别很大。读后面的章节时，可以随时回来查这张表：

| 对象 | 谁创建 | 在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| communicator<br/>`ncclComm` | `ncclCommInitRank` | 主机内存，每个 rank 一个 | 到 `ncclCommDestroy` | 本进程；GPU 只看到拷进显存的一份精简副本 |
| 拓扑 XML<br/>`ncclXml` | 每个 rank 探测自己的 GPU，同机再合并 | 主机内存 | 转成拓扑图之后释放 | 本 rank；合并后同机各 rank 内容一致 |
| 拓扑图<br/>`ncclTopoSystem` | 由 XML 转换 | 主机内存 | 同 communicator | 只有 CPU 上的代码 |
| 搜索结果<br/>`ncclTopoGraph` | 图搜索，每种图一份 | 主机内存 | 同 communicator | 只有 CPU 上的代码；各 rank 必须一致 |
| channel<br/>`ncclChannel`、`ncclDevChannel` | 初始化时建，条数由搜索结果定 | 主机内存一份，显存一份 | 同 communicator | 每个 block 只读自己那一条 |
| ring、tree<br/>`ncclRing`、`ncclTree` | 拼接全局 ring 和 tree 时 | 装在 channel 里 | 同 communicator | kernel 开头整块拷进片上存储 |
| 连接与 buffer<br/>`ncclConnector`、`ncclConnInfo` | 第一次用到那种算法时 | P2P：buffer 在接收方显存<br/>SHM：主机共享内存<br/>NET：开了 GDR 时在显存，否则在主机内存 | 同 communicator | 每条 channel、每个对端、每个方向各一份 |
| `head`、`tail`<br/>`ncclSendMem`、`ncclRecvMem` | 跟连接一起 | P2P：显存<br/>NET：主机内存，有 GDRCopy 时在显存 | 同连接 | P2P：两张卡的 kernel<br/>NET：kernel 与 proxy 线程，这是两者之间唯一的同步 |
| 调优表<br/>`generalLatencies`、`generalBandwidths` | 初始化的收尾阶段 | 主机内存 | 同 communicator | CPU 上选算法的代码；tuner 插件可以改 |
| proxy 的服务线程<br/>`ncclProxyService` | 初始化时 | CPU | 到 communicator 销毁 | 本机各 rank 通过 socket 跟它通话 |
| proxy 的推进线程<br/>`ncclProxyProgress` | 第一次需要时 | CPU | 到 communicator 销毁 | 轮询本 GPU 所有 channel 的工作 |
| 任务<br/>`ncclTaskColl` | 每次 `ncclAllReduce` 一个 | 主机内存 | 到所在的 group 结束 | 只有 CPU 上的代码 |
| 一次启动的内容<br/>`ncclKernelPlan` | group 结束时 | 主机内存，参数拷给 kernel | 一次启动 | CPU 上的代码和这一次 kernel |
| 给 proxy 的工作单<br/>`ncclProxyOp`、`ncclProxyArgs` | 每次启动，跨机的 channel 各一份 | 工作单在主机共享内存；proxy 取走后变成自己内存里的 `ncclProxyArgs` | 一次操作 | proxy 线程；借用邻居网卡（PXN）时，由另一个进程投进来 |

Table: NCCL 的主要对象：谁创建、在哪里、活多久、谁能看见

前九种和服务线程是初始化准备的（连接推迟到第一次用），本篇逐个讲；最后几种每次执行时才有，由下篇讲。

### 5. 本文的章节安排

本篇以 NCCL 2.32.3 为准，路径都相对仓库根目录。看清机器、图搜索、调优表几章用一台 **8 卡 A100 + NVSwitch** 的机器举例，它的数字比较整；只有讲路径时换成一台没有 NVLink 的 PCIe 机器，因为它的路径类型更多。channel 和连接两章沿用上面两台机器、8 个 rank 的例子。文中的延迟和带宽都由 NCCL 源码里的常数和公式算出，是模型值，不是实测。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | bootstrap | uniqueId 里有什么<br/>怎样连成一个环<br/>两次 AllGather |
| 三 | 拓扑探测 | 图里的节点和链路<br/>信息从哪里来<br/>链路带宽 |
| 四 | 路径计算 | 带宽取最小、类型取最差<br/>拓扑图和路径在内存里的样子<br/>路径类型词表<br/>P2P、GDR 判定与 PXN |
| 五 | 图搜索 | 搜什么、怎样搜<br/>拼成全局 ring<br/>double binary tree |
| 六 | channel | 为什么要多条<br/>一条里装着什么<br/>条数怎样定、有什么代价 |
| 七 | 连接与 buffer | 三种 transport<br/>一条连接里的对象<br/>8 个 slot 与 head、tail<br/>什么时候建 |
| 八 | 候选 | 七种算法<br/>哪些组合会被禁用 |
| 九 | 调优表 | 一个公式<br/>逐项代入 A100<br/>表在内存里的样子<br/>各算法的公式 |
| 十 | 读初始化日志 | 逐段看<br/>改拓扑文件做实验 |
| 十一 | 本文小结 | 要点、怎样看到这些对象、源码位置 |
| 十二 | 自测 | 七道题 |

Table: 本文的章节安排

## 二、bootstrap：各个 rank 怎样互相找到

### 1. uniqueId：一个地址加一个暗号

16 个 rank 刚启动时，谁也不知道别人在哪里。NCCL 的办法是：由 rank 0 开一个监听端口，把地址告诉所有人，大家都来连它。

这个地址装在 `ncclUniqueId` 里，一共 128 字节：前 8 字节是一个随机数（magic，相当于暗号），接着是 rank 0 的 IP 和端口，其余基本是 0。`ncclGetUniqueId` 生成它，怎样发给别的 rank 由框架负责：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：ncclUniqueId 从生成到使用：rank 0 的进程起一个监听线程，把地址和 magic 写进 128 字节，经带外渠道发给所有 rank，各 rank 凭它连上 root
flowchart TB
  G["<b>rank 0 的进程：ncclGetUniqueId</b><br/>• 起一个 root 线程，监听一个端口<br/>• 生成 8 字节随机的 magic"]
  U["<b>ncclUniqueId：128 字节</b><br/>• 前 8 字节：magic<br/>• 接着：root 的 IP 与端口<br/>• 其余：全 0"]
  O["<b>带外渠道（NCCL 不管）</b><br/>• PyTorch：rank 0 写进 TCPStore，其他 rank 从 store 读<br/>• MPI：MPI_Bcast"]
  R["<b>每个 rank：ncclCommInitRank(…, id, rank)</b><br/>• 按 id 里的地址连 root<br/>• 先发 magic，root 发现不对就断开"]
  G --> U --> O --> R
```

magic 用来防止串线：两个作业碰巧连到同一个地址时，暗号不同，连接会被拒绝。

> [!NOTE] bootstrap 选错网卡是初始化卡住的常见原因
> 机器上有多张网卡时，bootstrap 可能选中 docker0 或没有路由的管理网，别的 rank 连不上，初始化就一直等。先看日志 `Bootstrap: Using eth0:10.0.0.1<0>` 里的接口对不对，不对就用 `NCCL_SOCKET_IFNAME` 指定。它只管 bootstrap 和 Socket 传输，不影响 IB 网卡的选择；IB 用 `NCCL_IB_HCA` 选（[《通信调优与排障（上）》的「参数：改哪一个」](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#六参数改哪一个)一章）。

> [!NOTE] 几个相关的变量
> - `NCCL_COMM_ID=ip:port`：不用随机端口，由 rank 0 在指定的地址上监听，magic 用固定值。
> - `NCCL_OOB_NET_ENABLE=1`：bootstrap 不走 TCP，改走网络插件（例如 IB）。
> - rank 超过 256 个时，NCCL 会让它们错开时间去连 root，避免同时涌上来；`NCCL_UID_STAGGER_THRESHOLD`、`NCCL_UID_STAGGER_RATE` 可以调。

### 2. 连成一个环

所有 rank 都只跟 root 说话，root 会成为瓶颈。所以 root 只做一次介绍：收齐地址后，把下一个 rank 的地址告诉每个 rank。此后大家连成一个 TCP 环，不再经过 root：

```mermaid
%% 图：bootstrap 建环的三步：各 rank 把监听地址报给 root，root 回给每个 rank 下一跳的地址，之后所有 AllGather 都在这个环上双向进行
flowchart TB
  subgraph S1["第 1 步：各 rank 把自己的监听地址发给 root"]
    direction TB
    R1["<b>rank 0（root）</b><br/>地址来自 uniqueId"]
    A1["rank 1"] --> R1
    A2["rank 2"] --> R1
    A3["rank 3"] --> R1
  end
  subgraph S2["第 2 步：root 把 rank r+1 的地址回给 rank r"]
    direction TB
    R2["<b>rank 0（root）</b><br/>收齐 4 个地址"]
    R2 -- "rank 1 的地址" --> B0["rank 0 记下 next = 1"]
    R2 -- "rank 2 的地址" --> B1["rank 1 记下 next = 2"]
    R2 -- "rank 3 的地址" --> B2["rank 2 记下 next = 3"]
    R2 -- "rank 0 的地址" --> B3["rank 3 记下 next = 0"]
  end
  subgraph S3["第 3 步：此后的 bootstrapAllGather 只在环上双向收发，⌊n/2⌋ 步"]
    direction LR
    C0["rank 0"] <--> C1["rank 1"] <--> C2["rank 2"] <--> C3["rank 3"] <--> C0
  end
  S1 ~~~ S2
  S2 ~~~ S3
  classDef root fill:#fff3e0,stroke:#ef6c00;
  class R1,R2 root;
```

这几步读写的是下面三份内存。还是 4 个 rank，这里放在两台机器上，IP 分别是 `10.0.0.1` 和 `10.0.0.2`：

![bootstrap 用到的三份内存：128 字节的 uniqueId，root 线程的两张地址表，rank 1 手里的 bootstrapState](/img/in-post/nccl-architecture-bootstrap-state.svg)

**说明**：

- **uniqueId**：各 rank 用 `addr` 找到 root，用 `magic` 证明自己是同一个作业的。`nRanks` 只在给已有的 communicator 增加 rank 时才用，平时是 0。
- **root 的两张表**（第 1 步）：每个 rank 报上两个地址。`rankAddressesRoot[j]` 是 rank j 等 root 回话的地方；`rankInfo[j]` 是 rank j 等环上前一个 rank 来连的地方。
- **下一跳**（第 2 步）：root 把 `rankInfo[2]` 发给 rank 1。rank 1 连过去，就有了通往 rank 2 的 `ring.socket.send`；同样，rank 0 会连过来，成为它的 `ring.socket.recv`。root 的工作到此结束。
- **两个地址数组**（第 3 步）：刚连上环时，rank 1 只知道自己的地址。第一轮 AllGather 之后四项都填满，以后 rank 1 要跟任何一个 rank 单独通话，或者找它的 proxy，都直接查这两个数组。

有了环，就能做 **AllGather**：每个 rank 拿出自己的一份，最后人人都有全部的份。这个 AllGather 走 CPU 和 TCP，速度不快，但只在初始化时用。

### 3. 两次 AllGather：先交换身份，再交换搜索结果

初始化的主体在 `initTransportsRank`（`src/init.cc`）。它以两次 AllGather 为骨架，中间夹着各 rank 自己的计算：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：initTransportsRank 的骨架：两次 AllGather 夹着本地的拓扑探测与搜图，收齐后取一致值、拼全局 ring 和 tree，再填调优表
flowchart TB
  A["<b>第一次 AllGather：我是谁</b><br/>• rank、GPU 的 PCI 地址、所在主机<br/>• NCCL 版本、是否支持 GDR"]
  B["<b>收齐后检查</b><br/>• 数出有几台机器<br/>• 版本不一致：报错退出<br/>• 两个 rank 用同一张 GPU：报错"]
  C["<b>各 rank 自己算</b><br/>• 拓扑探测（第三章）<br/>• 路径计算（第四章）<br/>• 图搜索（第五章）"]
  D["<b>第二次 AllGather：我搜到了什么</b><br/>• 每种图的 channel 数、带宽、路径类型<br/>• 本 rank 在 ring 和 tree 里的位置"]
  E["<b>取一致的值</b><br/>• channel 数、带宽取最小<br/>• 路径类型取最差"]
  F["<b>拼成全局的 ring 和 tree</b>"]
  G["<b>收尾</b><br/>• 起 proxy 的服务线程<br/>• 填调优表（第九章）<br/>• 把 channel 信息拷到显存"]
  A --> B --> C --> D --> E --> F --> G
  classDef ag fill:#e3f2fd,stroke:#1565c0;
  class A,D ag;
```

下面用 2 台机器、每台 2 张卡看两次交换的数据。节点 A 的两张卡之间有 NVLink，节点 B 的只有 PCIe：

![initTransportsRank 的两次 AllGather：第一次交换 ncclPeerInfo，第二次交换各 rank 的搜图结果，收齐后所有 rank 取同样的最小值或最差值](/img/in-post/nccl-architecture-allgather-data.svg)

**说明**：

- 第一次收齐后，看主机标识（hostHash）有几种，就知道有几台机器。
- 第二次收齐后，A 搜出 16 条、B 搜出 12 条，大家都用 12 条；A 的路径是 NVLink、B 的是 PCIe，大家都按 PCIe 算。

**取一致的值这一步不能省。** 执行时每个 rank 都是自己查表选算法，没有人统一指挥。如果 A 按自己的数字选了 Tree，B 按自己的数字选了 Ring，两边互相等不到对方的数据，就卡住了。

## 三、拓扑探测：把机器画成一张图

### 1. 图里有什么

一台双路服务器，每个 CPU 下面挂着 GPU 和网卡，没有 NVLink。NCCL 把它画成这样一张图（`ncclTopoSystem`）：

![双路 PCIe 机器的 ncclTopoSystem：节点类型与链路类型](/img/in-post/nccl-architecture-topo-graph.svg)

常见的节点有六种：

| 节点 | 是什么 |
|---|---|
| `GPU` | 一张 GPU |
| `NVS` | NVSwitch |
| `PCI` | PCIe 交换芯片（switch）或桥 |
| `CPU` | 一个 NUMA 域，通常对应一颗 CPU |
| `NIC` | 一张网卡 |
| `NET` | 网卡上的一个端口 |

Table: 拓扑图里常见的六种节点

每条链路带两个属性：**类型**（NVLink、PCIe、CPU 间互联、网络）和**带宽**（GB/s）。后面的路径计算和图搜索都只看这张图，不再去问硬件。

> [!NOTE] 2.32.3 的图里还有几种节点
> 一张物理 GPU 可以切成几个逻辑 GPU，所以 2.32.3 多了一种 `DEV` 节点代表物理 GPU：PCIe 和 NVLink 都接在 `DEV` 上，`GPU` 再通过一条「本机」链路（`LINK_LOC`，5000 GB/s）连到 `DEV`。它不改变任何路径的带宽和类型，所以本篇的图和手算都省略它；读日志时会看到。另外还有 `GIN`、`RMA`、`CXB`，用于 GPU 直接操作网卡等场景。

### 2. 信息从哪里来

每个 rank 只探测自己那张 GPU，再把同一台机器上各 rank 的结果合起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：ncclTopoGetSystem 的探测流程：选 XML 起点，只探测本 rank 的 GPU 和网卡，节点内 AllGather 融合成整机拓扑，再转成图结构
flowchart TB
  S{"设置了 NCCL_TOPO_FILE？"}
  F1["<b>从文件读 XML</b>"]
  V{"有 nvidia-topologyd 的<br/>virtualTopology.xml？"}
  F2["<b>读虚拟化环境给的 XML</b>"]
  F3["<b>从空的 &lt;system&gt; 开始</b>"]
  G["<b>探测本 rank 的 GPU</b><br/>• 从 /sys 读 PCIe：沿 GPU 往上走到 CPU<br/>• 从 NVML 读 NVLink：每条连到谁"]
  N["<b>探测网卡</b><br/>• 向 net 插件要设备列表和速率<br/>• 从 /sys 读它挂在哪里<br/>• 按需把同一张卡的多个端口合并"]
  M["<b>节点内融合</b><br/>• 收齐同机各 rank 的 XML<br/>• 按 PCI 地址合并成整机的树"]
  D["<b>按需导出</b><br/>• NCCL_TOPO_DUMP_FILE"]
  O["<b>转成图结构</b><br/>• 给每条链路填上带宽"]
  S -->|"是"| F1
  S -->|"否"| V
  V -->|"有"| F2
  V -->|"没有"| F3
  F1 --> G
  F2 --> G
  F3 --> G
  G --> N --> M --> D --> O
  classDef fuse fill:#fff3e0,stroke:#ef6c00;
  class M fuse;
```

中间结果是一份 XML，结构和 PCIe 的树形一致。设 `NCCL_TOPO_DUMP_FILE` 可以把它导出来看。下面是 8 卡 A100 + NVSwitch 机器的一个片段（示意，删掉了重复的分枝和无关的属性）：

```text title='精简的 topo XML（8 卡 A100 + NVSwitch，示意）'
<system version="1">
  <cpu numaid="0" arch="x86_64" vendor="AuthenticAMD">
    <pci busid="0000:41:00.0" link_speed="16.0 GT/s PCIe" link_width="16">     <!-- PCIe switch -->
      <pci busid="0000:47:00.0" link_speed="16.0 GT/s PCIe" link_width="16">
        <gpu dev="0" sm="80" rank="0" gdr="1">
          <nvlink target="0000:c4:00.0" count="2" tclass="0x068000"/>   <!-- 到 NVSwitch 0，2 条 -->
          <nvlink target="0000:c5:00.0" count="2" tclass="0x068000"/>
          <!-- 共 6 个 NVSwitch，12 条 -->
        </gpu>
      </pci>
      <pci busid="0000:43:00.0" link_speed="16.0 GT/s PCIe" link_width="16">
        <nic>
          <net name="mlx5_0" dev="0" speed="200000" port="1" gdr="1"/>
        </nic>
      </pci>
    </pci>
  </cpu>
  <cpu numaid="1"> <!-- 其余 GPU 和网卡 --> </cpu>
</system>
```

**说明**：

- GPU 0 和 `mlx5_0` 挂在同一个 PCIe switch 下，两者之间不用经过 CPU。
- `<nvlink>` 的 `count` 相加是 12 条，决定这张卡的 NVLink 总带宽。
- `sm="80"` 是 GPU 的计算能力版本（A100），决定每条 NVLink 算多少带宽。
- `speed="200000"` 是网卡速率，单位 Mb/s，即 200 Gb/s。

### 3. 链路带宽怎样填

NCCL 不去实测链路，而是按型号查常数，数值取得比标称值低一些。下面都是单向带宽：

| 链路 | 怎样算 | 例子（GB/s） |
|---|---|---|
| NVLink | 条数 × 每条带宽 | A100：$$12 \times 20 = 240$$<br/>H100：$$18 \times 20.6 \approx 371$$<br/>B200：$$18 \times 40.1 \approx 722$$ |
| PCIe | 按代数和宽度 | Gen4 x16：24<br/>Gen5 x16：48 |
| 网卡 | 速率 ÷ 8 | HDR 200 Gb/s：25<br/>NDR 400 Gb/s：50 |
| 两颗 CPU 之间 | 按 CPU 型号查表 | AMD Zen 2：16<br/>Intel：6 ～ 40 |

Table: NCCL 给各种链路填的单向带宽

A100 的 NVLink 标称是单向 300 GB/s，NCCL 按 240 算。这些数用来比较哪条路更宽、能放下几条 ring，不用来预测实际速度，所以偏保守没有关系。

## 四、路径计算：两个设备之间怎样走

### 1. 带宽取最小，类型取最差

有了图，NCCL 从每个设备出发做一次广度优先搜索，算出它到其他设备的路径。一条路径记两个值：

- **带宽**：沿途各段的最小值。最窄的一段决定能走多快。
- **类型**：沿途各段里最差的一种。经过 CPU 就比只经过 PCIe switch 差。

拿上一章那台双路机器，算 GPU 0 到 GPU 4：

![双路 PCIe 机器的 ncclTopoSystem：GPU 0 到 GPU 4 的四跳路径](/img/in-post/nccl-architecture-topo-path.svg)

| 跳 | 从哪到哪 | 这一段的带宽 | 到这里为止的带宽 | 这一段的类型 | 到这里为止的类型 |
|---|---|---:|---:|---|---|
| 1 | GPU 0 → PCIe switch | 24 | 24 | `PIX` | `PIX` |
| 2 | PCIe switch → CPU 0 | 24 | 24 | `PHB`：到了 CPU | `PHB` |
| 3 | CPU 0 → CPU 1 | 16 | 16 | `SYS`：跨 CPU | `SYS` |
| 4 | CPU 1 → GPU 4 | 24 | 16 | `PHB` | `SYS` |

Table: GPU 0 到 GPU 4 的路径逐跳计算（带宽单位 GB/s，单向）

源码里，这个规则在 `ncclTopoSetPaths` 的几行中：

```cpp title='ncclTopoSetPaths：路径类型的合成（src/graph/paths.cc，节选）'
if (node->type == PCI && remNode->type == PCI) type = PATH_PXB;     // 从一个 PCIe 桥到另一个
if (link->type == LINK_PCI && (node->type == CPU || link->remNode->type == CPU)) type = PATH_PHB;  // 到了 CPU
remPath->type = std::max(path->type, type);                        // 编号越大越差，取最差的
```

结果是 16 GB/s、类型 `SYS`。两张卡之间有几条路可走时，先选类型好的，类型相同再选带宽大的。

### 2. 拓扑图和路径在内存里的样子

算好的路径存在哪里、后面怎样取用？还是 GPU 0 到 GPU 4 这条路径，它在内存里是这样的：

![拓扑图和路径在内存里的样子：ncclTopoSystem 按类型存节点，GPU 0 的 paths[GPU] 里存着到 GPU 4 的路径，list 指向沿途四条链路](/img/in-post/nccl-architecture-topo-memory.svg)

**说明**：

- **节点**：`ncclTopoSystem` 按类型分成几个数组，一种类型一个。这台机器只画了两张 GPU，所以 `nodes[GPU]` 有两项：下标 0 是 GPU 0，下标 1 是 GPU 4。
- **链路**：每个节点的 `links[]` 只记跟它**直接相连**的设备，所以一条物理链路在两端的节点里各存一份。上一章的探测填的就是这一部分。
- **路径**：每个节点的 `paths[类型]` 是一个数组，那种类型的每个设备占一项。本章的广度优先搜索填的就是这一部分：`bw` 是上面手算的 16，`type` 是 `SYS`，`count` 是 4 跳。
- **`list`** 里只有指针，指向沿途每个节点的 `links[]`。图搜索在一条路径上占用带宽时，就顺着它逐段去扣。

后面所有「这两个设备之间怎样走」的问题，都只是取一次 `paths[类型][下标]`，不用重新搜。

### 3. 路径类型词表

路径类型从好到坏排成一列，后面的判断都是拿它跟一个门限比：

| 类型 | 含义 | 常见情形 |
|---|---|---|
| `NVL` | 只经过 NVLink（含 NVSwitch） | 同一台 H100 机器的两张卡 |
| `NVB` | NVLink，经另一张 GPU 转一跳 | 两张卡没有直接相连的 NVLink |
| `C2C` | GPU 与 CPU 之间的 NVLink-C2C | Grace Hopper |
| `PIX` | 经过一个 PCIe switch | GPU 和它旁边的网卡 |
| `PXB` | 经过多个 PCIe switch，不经 CPU | 同一颗 CPU 下的两组 switch |
| `P2C` | 先走 C2C 到 CPU，再走 PCIe 到网卡 | Grace Hopper 的 GPU 到网卡 |
| `PXN` | 先走 NVLink 到另一张 GPU，再到它的网卡 | 借邻居的网卡 |
| `PHB` | 经过 CPU 的 PCIe 根 | 同一颗 CPU 下，没有共同的 switch |
| `SYS` | 跨两颗 CPU | 上面手算的例子 |
| `NET` | 经过网络 | 两台机器 |

Table: NCCL 的路径类型，从好到坏

`nvidia-smi topo -m` 打出的矩阵用的是同一套词：`NV#` 对应 `NVL`，`PIX`、`PXB`、`PHB`、`SYS` 同名，`NODE` 归入 `PHB`。能看懂那张矩阵，就能预测 NCCL 会给每对设备什么类型（[《硬件互联》的「读拓扑」](/hardware-interconnect-pcie-nvlink-and-topology.html#六读拓扑两个设备之间走哪条路)一章）。

### 4. P2P 与 GDR 的判定

路径类型首先决定两件事：两张 GPU 能不能直接读写对方的显存（P2P），网卡能不能直接读写显存（GPUDirect RDMA，GDR）。两者的规则相似，都要求**硬件支持，并且路径不经过 CPU**：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：P2P 与 GDR 的判定：都拿路径类型和门限比，超了就改经主机内存中转
flowchart LR
  subgraph P2P["ncclTopoCheckP2p：GPU a 与 GPU b"]
    direction TB
    P0{"同一台机器？"}
    P1{"路径类型不差于 PXB？<br/>NCCL_P2P_LEVEL 可改"}
    P2{"驱动允许互相访问？"}
    PY["<b>走 P2P</b><br/>kernel 直接读写对端显存"]
    PN["<b>不走 P2P</b><br/>同机落到 SHM，跨机走 NET"]
    P0 -->|"是"| P1
    P0 -->|"否"| PN
    P1 -->|"是"| P2
    P1 -->|"否：PHB、SYS"| PN
    P2 -->|"是"| PY
    P2 -->|"否"| PN
  end
  subgraph GDR["ncclTopoCheckGdr：GPU g 与网卡 n"]
    direction TB
    G0{"网卡与 GPU 都支持 GDR？"}
    G1{"路径类型不差于 P2C？<br/>NCCL_NET_GDR_LEVEL 可改"}
    G2{"发送方向（网卡读显存）：<br/>NCCL_NET_GDR_READ 允许？"}
    GY["<b>GDRDMA</b><br/>网卡直接读写显存"]
    GN["<b>不用 GDR</b><br/>经主机内存中转"]
    G0 -->|"是"| G1
    G0 -->|"否"| GN
    G1 -->|"是"| G2
    G1 -->|"否：PHB、SYS"| GN
    G2 -->|"是，或者是接收方向"| GY
    G2 -->|"否"| GN
  end
  P2P ~~~ GDR
  classDef ok fill:#e8f5e9,stroke:#2e7d32;
  classDef no fill:#fdecea,stroke:#c62828;
  class PY,GY ok;
  class PN,GN no;
```

> [!NOTE] 和这两个判断有关的开关与警告
> - `NCCL_P2P_DISABLE=1`：所有 GPU 之间都不用 P2P。
> - `NCCL_NET_GDR_READ`：发送方向（网卡读显存）要不要用 GDR。默认 A100 起打开，更早的 GPU 只在有 NVLink 时打开。
> - 报错 `P2P is disabled between NVLINK connected GPUs …`：拓扑上有 NVLink，驱动却说不能互访，通常是硬件或驱动的问题，初始化会失败。`NCCL_IGNORE_DISABLED_P2P=1` 可以跳过这个检查继续跑，但问题还在，这两张卡之间会慢很多。

刚才手算的 GPU 0 与 GPU 4 是 `SYS`，超过 `PXB`，所以这一对不走 P2P，落到 SHM。只有两张 GPU 的 AMD 机器是例外，门限放宽到 `SYS`。

跨机时最常查的是 GDR。连接日志末尾没有 `/GDRDMA`，多半是 GPU 和网卡之间要经过 CPU（`PHB`），或者 GDR 需要的内核模块没有加载（[《RDMA 与 GPUDirect》的「GPUDirect RDMA」](/rdma-and-gpudirect.html#八gpudirect-rdma)一章）。应该先换一张离得近的网卡，确实没有才考虑把 `NCCL_NET_GDR_LEVEL` 放宽。

### 5. PXN：借邻居的网卡

GPU 1 要用网卡 0 发数据，而网卡 0 挂在 GPU 0 旁边。直接走要经过 CPU，但 GPU 1 和 GPU 0 之间有 NVLink，可以先把数据放进 GPU 0 的显存，再由 GPU 0 旁边的网卡发出去：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：PXN 改写 GPU 到 NIC 的路径：默认要绕 CPU（PHB），PXN 先经 NVLink 把数据放进 GPU 0 的显存，再由 rank 0 的 proxy 从 PCIe switch 0 交给 NIC 0
flowchart LR
  subgraph D["默认路径：类型 PHB，经过 CPU"]
    direction TB
    D1["GPU 1"] -->|"PCIe"| D2["PCIe switch 1"] -->|"PCIe"| D3["CPU 0 的 root complex"] -->|"PCIe"| D4["PCIe switch 0"] -->|"PCIe"| D5["NIC 0"]
  end
  subgraph X["PXN 路径：类型 PXN"]
    direction TB
    X1["GPU 1"] -->|"NVLink：写进 GPU 0 显存"| X2["<b>GPU 0</b><br/>NIC 0 的本地 GPU"] -->|"PCIe，不经 CPU"| X4["PCIe switch 0"] -->|"rank 0 的 proxy 发起 RDMA"| X5["NIC 0"]
  end
  D ~~~ X
  classDef bad fill:#fdecea,stroke:#c62828;
  classDef good fill:#e8f5e9,stroke:#2e7d32;
  class D3 bad;
  class X2 good;
```

这种走法叫 **PXN**。它主要用在 rail-optimized 的集群里：每台机器的第 $$i$$ 张网卡都接到第 $$i$$ 组交换机上，用同号的网卡通信，中间经过的交换机最少（[《硬件互联》的「集群级拓扑」](/hardware-interconnect-pcie-nvlink-and-topology.html#十集群级拓扑fat-tree-与-rail-optimized)一章）。PXN 只改发送方向，接收仍由本地 GPU 自己收。日志里写作 `via NET/IB/0(1)/GDRDMA`，括号里是帮忙转发的 rank。

> [!NOTE] 什么时候会用 PXN
> GPU g 到网卡 n 的路径，要下面几条都满足才会改成 PXN（p 是离 n 最近的 GPU）：
>
> 1. p 到 n 不经过 CPU；
> 2. p 与 g 在同一台机器，之间是 NVLink；
> 3. 从 p 走更宽，或者从 g 直接走要经过 CPU。
>
> `NCCL_PXN_DISABLE=1` 可以关掉。

## 五、图搜索：放得下几条 ring

### 1. 搜什么

知道了每条链路多宽，NCCL 要回答：**在这台机器里，能同时放下几条 ring，每条多宽？** 这个「几条」就是 channel 数的来源。

先看最简单的情形。8 卡 A100，每张卡到 NVSwitch 单向 240 GB/s。一条 ring 经过每张卡一次，要占用它一份发送带宽和一份接收带宽：

![一张 A100 的 240 GB/s 链路：每条 40 放得下 6 条，复制成 12 条、每条 20，再试每条 30 只放得下 8 条](/img/in-post/nccl-architecture-link-budget.svg)

1. 先按每条 40 GB/s 放：$$240 / 40 = 6$$ 条，正好用完。
2. 6 条太少。一条 ring 会变成一条 channel，由 GPU 上的一个 block（占一个计算单元的一组线程）来搬，A100 的一个 block 搬不动 40 GB/s。所以把 6 条复制一遍、每条减半，变成 12 条、每条 20。
3. 再试能不能让每条快一点：每条 30 只放得下 8 条，不到 12 条，不采用。

结果是 **12 条、每条 20 GB/s**，总带宽仍是 240。

放到真实的机器上，还要决定每条 ring 按什么顺序经过各张 GPU、从哪张网卡进出。搜索的结果存在 `ncclTopoGraph` 里：

![ncclTopoGraph 的输出：标量字段，intra[] 按 c × ngpus + i 存每个 channel 的 GPU 顺序，inter[] 存进出的 NIC](/img/in-post/nccl-architecture-topo-graph-struct.svg)

**说明**：

- `nChannels`、`bwIntra`、`bwInter`：几条、机器内每条多宽、出机器每条多宽。
- `typeIntra`、`typeInter`：这些 ring 用到的最差路径类型，后面决定能不能用 LL128。
- `intra[]`：每条 ring 经过 GPU 的顺序。
- `inter[]`：每条 ring 从哪张网卡进、从哪张出，多机时才用。

ring、tree、NVLS 各搜一张这样的图。

### 2. 怎样搜

搜索用的是深度优先：从一张 GPU 出发，每一步选一条还有余量的链路走到下一张 GPU，走遍所有 GPU 就得到一条 ring，并从沿途链路上扣掉它占的带宽；然后接着找下一条。

每条的带宽不是连续地试，而是从一张固定的速度表里取，比如 A100 用 40、30、20、18、15、12…。在一个速度下搜完，如果结果已经用满链路，就停；否则按固定的顺序放宽一个条件，重新搜：

```mermaid
%% 图：拓扑搜索的循环：DFS 找 channel，不完美就按顺序放宽一项重搜，两个出口是完美解与用尽放宽项后的最优解
flowchart TB
  S0["<b>起点</b><br/>• 从速度表取第一个不超过链路带宽的速度<br/>• 要求每条 ring 的顺序相同"]
  S1["<b>深度优先搜索</b><br/>• 沿有余量的链路走遍所有 GPU<br/>• 每找到一条，从链路上扣掉带宽"]
  Q1{"用满了链路？"}
  RL["<b>第一遍：按顺序只放宽一项</b><br/>1. 允许各条 ring 的顺序不同<br/>2. 换更简单的 tree 形状<br/>3. 允许更差的路径类型<br/>4. 允许进出用不同的网卡<br/>5. 速度降一档"]
  QANY{"放宽项用尽：<br/>有过任何解？"}
  P2["<b>第二遍</b><br/>• 每条带宽够高时：条数 ×2、每条 ÷2<br/>• 再试升一档速度，能保持条数就采用"]
  FB["<b>退化</b><br/>• 按 GPU 编号 1 条 ring，带宽 0.1<br/>• 日志 falling back to simple order"]
  OUT["<b>ncclTopoGraph</b><br/>条数、每条带宽、路径类型<br/>GPU 顺序、网卡"]
  S0 --> S1 --> Q1
  Q1 -->|"是"| P2
  Q1 -->|"否，还有可放宽项"| RL
  RL -->|"重搜"| S1
  Q1 -->|"否"| QANY
  QANY -->|"是，取最优的那个"| P2
  QANY -->|"否"| FB
  P2 --> OUT
  FB --> OUT
  classDef good fill:#e8f5e9,stroke:#2e7d32;
  classDef bad fill:#fdecea,stroke:#c62828;
  classDef q fill:#fff8e1,stroke:#f9a825;
  class P2,OUT good;
  class FB bad;
  class Q1,QANY q;
```

搜索有步数上限，超过就放弃这个分枝，所以大机器上得到的不一定是最优解。

> [!NOTE] 三代 GPU 的速度表和复制条件
> 速度表随 GPU 代数变化：A100 从 40 起往下试；H100 机器内从 60 起（60、50、40、30…），出机器从 48 起；B200 机器内从 90 起。
>
> 「条数 ×2、每条 ÷2」要求每条不低于 25 GB/s；H100 起，每条低于 50 GB/s 且已经多于 4 条时不再复制，因为它的一个 block 搬得更快。

上一节的三步，就是这个流程在 A100 上的走法：第 1 步是第一遍，一次就用满了链路；第 2、3 步是第二遍。下面的动画逐步演示：

{% include anim.html name="nccl-architecture-search-steps" title="8 卡 A100 + NVSwitch 的 ring 搜索：6 条 40 GB/s 复制成 12 条 20 GB/s 的逐步演示" %}

### 3. 把每台机器的一段接成全局的 ring

搜索只看一台机器。多机时，每台机器搜出来的是一段：从网卡进，经过所有 GPU，再从网卡出。第二次 AllGather 之后，`connectRings` 把上一台的出口接到下一台的入口，首尾相接就是一个环。以 2 台、每台 4 卡为例：

![connectRings：节点 A 内 rank 0→3→2→1 走 NVLink，ringSend rank 1 经 IB（NET/1）接节点 B 的 ringRecv rank 4；节点 B 内 4→7→6→5，ringSend rank 5 经 IB 接回节点 A 的 ringRecv rank 0](/img/in-post/nccl-architecture-connect-rings.svg)

图里每台机器上，接收数据的 GPU 叫 `ringRecv`，把数据发往下一台的叫 `ringSend`。一圈 8 跳里，6 跳走 NVLink，2 跳走网络。跨网络的跳数等于机器数，第九章算延迟时要用。允许进出用不同的网卡时（`NCCL_CROSS_NIC`），相邻两条 ring 会在奇数号的机器上对调，让它们走不同的交换机。

### 4. double binary tree

Ring 的步数随 rank 数增长，机器多了就慢。NCCL 还准备了 tree：数据先沿树往上汇总到根，再从根往下发，步数只随机器数的对数增长。

一棵树有个浪费：叶子只向上发一份、向下收一份，中间的节点却要收两份、发两份，各台机器的链路用得不均匀。NCCL 建两棵互补的树，各承担一半数据（[《集合通信原语与代价模型》的「tree all_reduce 与 double binary tree」](/collective-communication-primitives-and-cost-model.html#六tree-与-recursive-halving-doubling对数步数的-all_reduce)一章）。8 台机器时长这样：

![ncclGetDtree(nNodes = 8)：树 0 由 ncclGetBtree 建成，根 0；树 1 是镜像 r → 7−r，根 7；树 0 的内部节点 0 4 2 6 在树 1 里都是叶子，叶子 1 3 5 7 在树 1 里都是内部节点](/img/in-post/nccl-architecture-dtree.svg)

**说明**：

- 图里一个圆点是一台机器。机器内的 8 张 GPU 排成一条链，链头负责跟别的机器通信。
- 右边的树是左边的镜像：左边的 $$r$$ 换成 $$7 - r$$。
- 每台机器在一棵树里是叶子，在另一棵里是中间节点，合起来各台机器的负担就均匀了。

从最远的 GPU 到根，要走机器内 7 步加机器间 $$\log_2 8 = 3$$ 步。

> [!NOTE] 树的父子关系怎样算
> `ncclGetBtree` 用 rank 的二进制来定。设 $$b$$ 是 rank 最低的那个 1 所代表的值，例如 rank 6 是 `110`，$$b = 2$$。父节点是「清掉这一位，再把高一位置 1」：`110` → `100`，即 4；算出来超过节点数时，只清掉这一位。子节点是 rank $$\pm\, b/2$$，即 5 和 7。$$b = 1$$ 的都是叶子。rank 0 是根，单独处理。

> [!NOTE] 树的三种形状
> 机器内的 8 张 GPU 里，由谁来跟网卡打交道，有三种安排：
>
> - `TREE`：跟父节点、两个子节点的通信都由第一张 GPU 负责；
> - `SPLIT_TREE`：第一张 GPU 管父节点，第二张管子节点；
> - `BALANCED_TREE`：第一张管父节点和一个子节点，第二张管另一个子节点。
>
> 搜索先试最均衡的 `BALANCED_TREE`。H100 起会退到 `TREE`，网卡的流量都压在第一张 GPU 上，所以第九章给 Tree 的带宽再乘 0.85。

## 六、channel：一条 ring 变成一条 channel

### 1. 为什么要有多条 channel

GPU 上搬数据的是 kernel 里的线程。一个 kernel 分成若干个 **block**，一个 block 占用一个 SM（GPU 的一个计算单元）。单个 block 每秒能读写的数据有限，NCCL 的调优常数给一个 block 的上限是 20 ～ 40 GB/s 这个量级；而一张 H100 的 NVLink，单向有 400 多 GB/s。只用一个 block，链路大部分时间空着。

所以 NCCL 把数据切成几份，每份交给一个 block，几个 block 同时搬。**每一份数据，连同搬它的 block、它走的环、它用的连接，合起来叫一条 channel。**

### 2. 一条 channel 里装着什么

搜出来的每条 ring，初始化时都变成一条 channel。它不只是一段数据的编号，里面有四样东西（下面的例子是第一章的两台机器、8 个 rank）：

| 装着的东西 | 本篇例子里 rank 1 的 channel 0 | 用在哪里 |
|---|---|---|
| 环上的邻居 | prev = 0，next = 2 | kernel 从 prev 收、向 next 发 |
| 树上的父子 | up、down[3] | 执行时选了 Tree 才用 |
| 到邻居的连接 | 从 rank 0 收一条，向 rank 2 发一条 | [第七章](#七连接与-buffer怎样连到对端) |
| 执行它的 block | kernel 的 block 0 | 下篇的[「kernel」](/nccl-architecture-execution-how-one-all-reduce-runs.html#五kernelgpu-怎样执行一步-ring)一章 |

Table: 一条 channel 里装着的四样东西

不同的 channel 可以有不同的环。channel 0 是 0→1→2→3→…，channel 1 可以是 0→3→2→1→…，这样能把更多链路用起来。环的顺序就是第五章 `intra[]` 里的那一行。

### 3. channel 数怎样定

搜索给出的条数还不是最终的 channel 数，后面还有两次调整：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：8 卡 A100 上 channel 数的三层决定：搜出 12 条、翻倍到 24、环境变量裁剪，执行期再按消息大小缩
flowchart TB
  A["<b>图搜索</b><br/>12 条，每条 20 GB/s"]
  B["<b>初始化时翻倍</b><br/>12 × 2 = 24 条<br/>两棵互补的树各用一半"]
  C["<b>按环境变量裁剪</b><br/>• NCCL_MAX_NCHANNELS：截断<br/>• NCCL_MIN_NCHANNELS：补齐"]
  D{"<b>每次执行：按消息大小缩减</b><br/>Simple：每条 channel 至少分到 32 KB<br/>LL：至少 4 KB（Ring 再乘 rank 数）"}
  E1["<b>1 MB，Ring + Simple</b><br/>1 MB ÷ 32 KB = 32，24 条全用"]
  E2["<b>64 KB，Ring + Simple</b><br/>64 KB ÷ 32 KB = 2，只用 2 条"]
  A --> B --> C --> D
  D -->|"大消息"| E1
  D -->|"小消息"| E2
```

**说明**：

- **翻倍**是为了 double binary tree：前一半 channel 走第一棵树，后一半走第二棵。ring 也跟着翻倍，但走的还是原来那些链路，总带宽没有变多。
- **每条至少 32 KB** 由两个数相乘得到：Simple 一个 block 用 512 个线程，每个线程至少分到 64 字节。

> [!NOTE] 其他几个数量
> - 除了环境变量，创建 communicator 时也可以用 `ncclConfig_t` 的 `minCTAs`、`maxCTAs` 限制条数。
> - NVLS 和点对点收发各有自己的 channel 数，日志同一行后面的 `nvls channels`、`p2p channels` 就是，分别用 `NCCL_NVLS_NCHANNELS`、`NCCL_MIN_P2P_NCHANNELS` / `NCCL_MAX_P2P_NCHANNELS` 调。
> - 条数减到够少之后，还会继续减每个 block 的线程数。线程数的上限用 `NCCL_NTHREADS`、`NCCL_LL128_NTHREADS` 调，每个线程至少分到多少字节用 `NCCL_THREAD_THRESHOLDS` 调。

最终的条数在日志里是 `24 coll channels, …`。大消息的带宽上不去时，先看它是不是被 `NCCL_MAX_NCHANNELS` 压低了；小消息的延迟偏高时，看它是不是被 `NCCL_MIN_NCHANNELS` 抬高了。

### 4. channel 多了有什么代价

channel 数要在两件事之间取舍：

- **带宽**：大消息希望多开几条，直到链路被填满。再多就没有用了，因为所有 channel 共用同一批 NVLink 和网卡。
- **固定开销**：每多一条 channel，就多一个 block、多一套握手，跨机时还多一份交给 CPU 线程的工作。占用的 SM 多了，还会跟同时运行的计算 kernel 抢资源。

拿 64 KB 的消息算一下。切给 8 条 channel，每条 8 KB；再按 8 个 rank 切，一步只搬 1 KB，每一步却照样要等一次对端。这时切得越细越慢。所以执行时 NCCL 会按消息大小减少 channel：Simple 协议下，一条 channel 至少分到 32 KB 才值得开，64 KB 的消息只用 2 条，1 MB 的消息最多用 32 条。

channel 还占显存。每条连接的接收端要给三种协议各留一块 buffer：Simple 4 MiB、LL 512 KiB、LL128 约 4.7 MiB，合计约 9.2 MiB。32 条 channel 的环，每张卡光接收 buffer 就要 $$32 \times 9.2 \approx 294\ \text{MiB}$$；跨机的连接，发送端也要一份。显存紧张时，可以用 `NCCL_MAX_NCHANNELS` 把条数压下来。

## 七、连接与 buffer：怎样连到对端

### 1. 三种 transport

channel 0 上，rank 1 要把数据发给 rank 2，rank 3 要发给 rank 4。前一对在同一台机器里，后一对不在，能用的办法不一样。NCCL 把「怎样把数据送到对端」的一种实现叫一个 **transport**：

| transport | 数据怎样走 | 什么时候用 |
|---|---|---|
| P2P | 本卡的 kernel 直接写对端的显存，走 NVLink 或 PCIe | 同一台机器，且两张卡之间的路不经过 CPU |
| SHM | 先写进主机共享内存，对端再读走 | 同一台机器，但 P2P 用不了 |
| NET | 交给网卡，经网络送到对端 | 跨机器 |

Table: 三种点对点 transport

对每一对要通信的 rank，NCCL 按 P2P、SHM、NET 的顺序逐个问「能不能连」，第一个回答能的就用它：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：selectTransport 对一对 rank 依次问三种 transport，第一个回答可以的就用
flowchart TB
  Q1{"<b>P2P</b><br/>同一台机器、路径不经过 CPU<br/>且驱动允许两张卡互相访问？"}
  Q2{"<b>SHM</b><br/>同一台机器<br/>且两个 rank 能看到同一个 /dev/shm？"}
  T1["<b>P2P</b><br/>日志 via P2P/CUMEM"]
  T2["<b>SHM</b><br/>日志 via SHM/direct"]
  T3["<b>NET</b><br/>日志 via NET/IB/0/GDRDMA"]
  Q1 -->|"是"| T1
  Q1 -->|"否"| Q2
  Q2 -->|"是"| T2
  Q2 -->|"否：跨机，或容器各有各的 /dev/shm"| T3
```

第一章的例子里，rank 1 → 2 用 P2P，rank 3 → 4 用 NET。「路径不经过 CPU」的准确判据，见[「P2P 与 GDR 的判定」](#4-p2p-与-gdr-的判定)一节。

每建好一条连接，NCCL 在日志里打一行。对照着看，就知道每一跳走的是哪条路：

| 日志行 | 含义 |
|---|---|
| `Channel 00/0 : 1[1] -> 2[2] via P2P/CUMEM` | 直接写对端显存。`CUMEM` 是把显存共享给另一个进程的方式；两个 rank 在同一进程里时是 `P2P/direct pointer` |
| `Channel 00/0 : 0[0] -> 2[2] via P2P/indirect/1[1]` | 两张卡没有直接相连的 NVLink，经第三张卡转一跳 |
| `Channel 00 : 0[0] -> 4[4] via SHM/direct` | 经主机共享内存 |
| `Channel 00/0 : 3[3] -> 4[0] [send] via NET/IB/0/GDRDMA` | 经 0 号 IB 网卡，网卡直接读显存 |
| `Channel 00/0 : 3[3] -> 8[0] [send] via NET/IB/0(1)/GDRDMA` | 借 rank 1 旁边的网卡发送，也就是 PXN |

Table: 日志里的连接行（`1[1]` 是「rank 1，它在本机是 1 号卡」）

跨机的行末尾没有 `/GDRDMA`，说明网卡没有直接读写显存，数据要先拷到主机内存再发。多机性能远差于预期时，先查这一处。

> [!NOTE] 不走点对点连接的两种：NVLS 与 CollNet
> 有些硬件能在交换机里做累加，不需要 GPU 一跳一跳地传。**NVLS** 用的是 NVSwitch：各卡把数据写到一个所有 GPU 共享的多播地址，交换机加好再发回来。**CollNet** 用的是 InfiniBand 交换机（SHARP）。它们各有自己的建立过程，不参加上面的选择。什么机器会用到，见[「七种算法」](#1-七种算法)一节。
>
> NVLS 要求驱动和 GPU 都支持多播（日志 `NVLS multicast support is available`），默认自动判断，`NCCL_NVLS_ENABLE=0` 可以关掉。CollNet 要装 SHARP 插件，机器数不少于 `NCCL_COLLNET_NODE_THRESHOLD`（默认 2）。

### 2. 一条连接里有什么

以 rank 1 → rank 2 为例。rank 1 的 kernel 要把数据写进 rank 2 的显存，得先知道写到哪个地址，还要知道那里现在能不能写。这些信息放在连接里：

- **buffer**：对端显存里的一块中转区，三种协议各一块。
- **tail**：发送方写了多少，由发送方往前推，接收方看它。
- **head**：接收方读走了多少，由接收方往前推，发送方看它。

![channel 1 到 rank next 的发送连接（P2P）：主机内存、本卡显存与对端显存里的对象](/img/in-post/nccl-architecture-channel-objects.svg)

**说明**：

- 上半部分在主机内存。CPU 找一条连接，走的是 `comm->channels[1].peers[next]->send[0].conn`，`next` 就是 `ring.next`。最后找到的 `ncclConnInfo` 里，就是上面三样东西的地址。`peers` 里还有 CollNet 和 NVLS 的项，图里省略了。
- 连接建好后，这些地址拷一份到显存（绿色箭头），kernel 只看显存里的这一份。拷过去的 `ncclDevChannelPeer` 只留 `ncclConnInfo`，不带 `transportComm`、`proxyConn`，这两个字段只有 CPU 用。
- 下半部分是三样东西的位置：buffer 和 `tail` 在对端（接收方）的显存，`head` 在本卡（发送方）的显存。**每个计数器都放在要反复读它的那一方**，这样等待时读的是自己的显存，不用跨 NVLink。接收端的 `ncclConnInfo` 正好反过来：`tail` 和 buffer 在自己的显存，`head` 指向发送方。
- `connFifo` 只在跨机时用，这里是空指针。

换成另外两种 transport，连接里还是这三样东西，只是放的地方不同：

| transport | Simple buffer | `tail` | `head` |
|---|---|---|---|
| P2P（直接写） | 接收方显存 | 接收方显存 | 发送方显存 |
| SHM | 主机共享内存 | 主机共享内存 | 主机共享内存 |
| NET（开 GDR） | 两端各一份，都在显存 | 两端各一份，都在主机内存 | 两端各一份，都在主机内存 |

Table: 三种 transport 的 buffer 与计数器在哪块内存

跨机时，两台机器各有一套 buffer 和计数器，中间由网卡搬。它们怎样配合，跟 proxy 线程一起讲，见下篇的[「跨机连接的两端」](/nccl-architecture-execution-how-one-all-reduce-runs.html#2-跨机连接的两端)一节。

> [!NOTE] A100 上反过来：由接收方来读
> 两张 A100 之间走 NVLink 时，NCCL 默认改用 P2P read：Simple 的 buffer 放在发送方的显存里，由接收方来读。head、tail 的作用不变。

### 3. 一块 buffer 分成 8 个 slot

如果 buffer 只能放一块数据，发送方写完就得停下，等接收方读完才能写下一块。NCCL 把 Simple 的 4 MiB buffer 分成 8 格（`NCCL_STEPS`），每格 512 KiB，叫一个 **slot**。发送方写第 3 格时，接收方可以同时读第 1 格。

双方的约定只有三条：

1. 发送方把第 `step` 次的数据写进第 `step % 8` 个 slot，写完把 `tail` 加 1。
2. 接收方看到 `tail` 前进，就读那个 slot，读完把 `head` 加 1。
3. 没被读走的 slot 不能覆盖，所以发送方要等到 `step < head + 8` 才能写。

用两个计数器就能算出任意时刻的状态：

$$
\text{等着被读的 slot 数} = \text{tail} - \text{head}, \qquad \text{空闲的 slot 数} = 8 - (\text{tail} - \text{head})
$$

![一条连接的 Simple buffer：8 个 slot 与 head 和 tail 计数器，head = 2、tail = 5 时 slot 2 到 4 等着被读，slot 5 起可写](/img/in-post/nccl-architecture-steps-fifo.svg)

图里 `head = 2`、`tail = 5`：$$5 - 2 = 3$$ 个 slot 等着被读，还空着 5 个，发送方可以从 slot 5 接着写，写到 slot 7 之后绕回 slot 0。

> [!NOTE] Ring + Simple 实际一次推进几格
> 上面按「一次写一个 slot」讲。Ring + Simple 的 all_reduce 为了少握手，一次写 2 个 slot 才推一次 `tail`，一块数据占 4 个 slot。所以源码和日志里看到的 `tail`、`head` 是 2 个 2 个地涨。第一章的例子里一块只有 16 KiB，第一个 slot 就装下了，后面几格是空的，计数照样往前走。

> [!NOTE] Java 经验参照：环形缓冲与 head / tail
> 这是 `ArrayBlockingQueue` 的结构：固定容量的数组，生产者在队满时等，消费者取走后让出一格。有两处不同。`ArrayBlockingQueue` 让等待的线程睡下去，由对方唤醒；NCCL 两边都是自旋，不停地读计数器。`ArrayBlockingQueue` 的数组在同一个进程里；这里的数组在另一张卡的显存里，「入队」是一次跨 NVLink 或跨网络的写。

### 4. 连接什么时候建

8 条 channel、三种算法、每种算法的邻居都不同，全部提前连好既慢又占显存。NCCL 默认**用到了再建**（lazy connect）：初始化只准备好 channel，第一次有 all_reduce 选中 Ring，才去建环上的连接。

```mermaid
%% 图：lazy connect：Init COMPLETE 时还没有 ring 连接，第一次 all_reduce 时补建，之后直接启动 kernel
sequenceDiagram
  participant App as 训练进程（主线程）
  participant Init as ncclCommInitRank
  participant G as groupLaunch
  participant GPU as GPU kernel
  App->>Init: ncclCommInitRank
  Init-->>App: Init COMPLETE（channel 已准备，还没有连接）
  App->>G: 第一次 ncclAllReduce，选中 Ring
  Note over G: Ring 还没连过
  G->>G: 建环上的连接，打出 Connected all rings
  G->>GPU: 启动 kernel（这一次多花几十到几百毫秒）
  App->>G: 第二次 ncclAllReduce
  G->>GPU: 连接已在，直接启动 kernel
```

所以下面两个现象都是正常的：

- 日志里 `Connected all rings` 出现在 `Init COMPLETE` 之后。
- 第一次 all_reduce 比后面的慢几十到几百毫秒。测性能时要先跑几次预热；给第一次通信设超时，也要留出这段时间（[《PyTorch 的通信栈》的「错误处理与超时」](/pytorch-communication-stack-processgroupnccl-and-streams.html#八错误处理与超时watchdog-与-abort-hook)一章）。

设 `NCCL_RUNTIME_CONNECT=0` 可以改回初始化时全部建好。

`ncclSend`、`ncclRecv` 的连接始终是用到才建，第一次跟某个 rank 收发时建一条。

> [!NOTE] 读源码：每种 transport 都实现同样几个动作
> `src/transport/` 下每种 transport 的发送端和接收端各有一组函数：`canConnect` 回答能不能连；`setup` 分配 buffer，把自己的地址准备好；`connect` 拿到对端的地址，建成连接；`proxyProgress` 是 proxy 线程的推进函数，跨机的 transport 才有实际内容。

> [!NOTE] 要不要调大 buffer
> `NCCL_BUFFSIZE` 可以改 Simple 的 4 MiB。只有当「链路带宽 × 往返延迟」超过 4 MiB，也就是 8 个 slot 都写满了、第一个确认还没回来时，调大才有用，例如长距离的 RoCE。一般不用动。

## 八、候选：哪些算法和协议能用

### 1. 七种算法

NCCL 2.32.3 有七种算法，日志和环境变量里用的就是这些名字：

| 算法 | 数据怎样走 | 什么时候能用 |
|---|---|---|
| Ring | 所有 GPU 排成环，一步传给下一个 | 总是可用 |
| Tree | 机器间 double binary tree，机器内一条链 | 总是可用，只做 all_reduce |
| NVLS | 数据写给 NVSwitch，由交换机累加后发回来 | H100 起，有 NVSwitch；多机时还要配 SHARP |
| NVLSTree | 机器内 NVLS，机器间 tree | 同上，用于多机，不要求 SHARP |
| CollNetDirect | 机器内各 GPU 直接交换，机器间由 IB 交换机累加（SHARP） | 装了 SHARP 插件 |
| CollNetChain | 机器内一条链，机器间同上 | 装了 SHARP 插件 |
| PAT | 步数是对数级，用来解决大规模下 Ring 步数太多 | 只做 all_gather、reduce_scatter；每台机器一张卡，或多机且有 NVLS |

Table: NCCL 的七种算法

不同的操作能用的算法也不同：broadcast 和 reduce 只有 Ring；all_gather 和 reduce_scatter 有 Ring、PAT、NVLS、CollNetDirect；all_reduce 除 PAT 外都可以。

NVLS 省在哪里，可以按每张卡发出的数据量比。8 张卡、每张 $$S$$ 字节：

- **Ring**：每张卡发出 $$\frac{2(n-1)}{n} S = 1.75 S$$，分 14 步，一步等一步。
- **NVLS**：每张卡把自己的 $$S$$ 交给交换机，再发一次自己负责的那 $$S/8$$ 结果，共 $$1.125 S$$，没有逐跳的等待。

> [!NOTE] 对称内存 kernel 和 copy engine
> 2.32.3 里还有两类不在这张表里的实现。应用用 `ncclCommWindowRegister` 把 buffer 注册成**对称内存**后，NCCL 会把 18 个专用 kernel 和 2 种用 copy engine 搬数据的办法也放进候选，跟表里的算法一起比时间（`NCCL_SYM_KERNEL` 控制）。没有注册，或者设了 `NCCL_ALGO`，就不会用它们。

### 2. 哪些组合会被禁用

七种算法乘三种协议有 21 种组合，大部分在初始化时就排除了。all_reduce 的判断过程是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：算法 / 协议候选集的决策链：Ring、Tree 配 LL、Simple 总是可用，三道门决定 LL128、NVLS、CollNet 能不能加
flowchart TB
  IN["<b>起点：总是可用</b><br/>• Ring、Tree × LL、Simple"]
  Q128{"<b>门 1：LL128</b><br/>机器内路径都是 NVLink（不差于 NVB），<br/>GPU 到网卡不经 CPU，各卡都支持？"}
  QNVS{"<b>门 2：NVLS</b><br/>有 NVSwitch、H100 起、<br/>驱动支持多播？"}
  QN1{"只有一台机器？"}
  QCN{"<b>门 3：CollNet</b><br/>装了 SHARP 插件、<br/>机器数够多？"}
  ENV["<b>环境变量</b><br/>NCCL_ALGO、NCCL_PROTO 再排除一部分"]
  SEL["<b>执行时的候选</b><br/>比时间，取最快的"]
  IN --> Q128
  Q128 -->|"是：加 Ring、Tree × LL128"| QNVS
  Q128 -->|"否：不用 LL128"| QNVS
  QNVS -->|"否"| QCN
  QNVS -->|"是"| QN1
  QN1 -->|"是：加 NVLS + Simple"| QCN
  QN1 -->|"否：加 NVLSTree + Simple"| QCN
  QCN -->|"是：加 CollNetChain + Simple，<br/>有 NVSwitch 再加 CollNetDirect 与多机 NVLS"| ENV
  QCN -->|"否"| ENV
  ENV --> SEL
  classDef q fill:#fff8e1,stroke:#f9a825;
  classDef out fill:#e8f5e9,stroke:#2e7d32;
  class Q128,QNVS,QN1,QCN q;
  class SEL out;
```

**说明**：

- **门 1** 来自 LL128 的前提：128 字节的写要按顺序整体生效，NVLink 保证，PCIe 不保证。所以纯 PCIe 的机器没有 LL128。日志里搜索结果写着 `type PIX/…`，就是它被禁用的原因。
- **门 2、门 3** 加进来的算法都只有 Simple 一种协议。

剩下的候选，下一章给每一个填上延迟和带宽。

## 九、调优表：给每种组合填延迟和带宽

### 1. 一个公式：延迟加传输时间

对每一种组合，NCCL 用同一个公式估时间：

$$
T(S) = \text{lat} + \frac{S}{1000 \times \text{bw}}
$$

$$S$$ 是消息的字节数；$$\text{bw}$$ 的单位是 GB/s，1 GB/s 等于每微秒 1000 字节，所以 $$T$$ 的单位是微秒。

- **lat** 是跟消息大小无关的部分：一共多少步，每步固定要等多久。
- **bw** 是算法带宽：把整个 $$S$$ 做完 all_reduce 的速度。

小消息的时间由 lat 决定，大消息由 bw 决定。每种组合的 lat 和 bw 在初始化时算好（`src/tuning/`），执行时只代入 $$S$$，选 $$T$$ 最小的。lat 和 bw 都不含 $$S$$，所以不知道消息多大也能提前填好。

### 2. 代入 8 卡 A100：Ring 配三种协议

第五章搜出 12 条 ring、每条 20 GB/s。先算 **lat**：

$$
\text{lat} = \underbrace{8.4}_{\text{启动开销}} + \underbrace{2(n-1)}_{14\ \text{步}} \times \underbrace{3.4}_{\text{每步}} = 56.0\ \text{µs}
$$

8.4 和 3.4 是源码里的常数，3.4 是 Simple 协议的每步延迟。

再算 **bw**。12 条 ring 加起来，每张卡每秒能发 $$12 \times 20 = 240$$ GB。而 all_reduce 每处理 $$S$$ 字节，每张卡要发 $$1.75 S$$，所以：

$$
\text{bw} = \frac{240}{1.75} = 240 \times \frac{8}{14} = 137.1\ \text{GB/s}
$$

另外两种协议用同样的办法算，不同只在启动开销、每步延迟和协议效率：

| 组合 | lat（µs） | 每秒能发多少（GB/s） | bw（GB/s） |
|---|---:|---|---:|
| Ring + LL | $$6.6 + 14 \times 0.6 = 15.0$$ | 效率 50% 是 120，但 LL 有上限 87.7 | 50.1 |
| Ring + LL128 | $$14 + 14 \times 1.9 = 40.6$$ | $$240 \times 0.92 = 220.8$$ | 126.2 |
| Ring + Simple | $$8.4 + 14 \times 3.4 = 56.0$$ | 240 | 137.1 |

Table: 8 卡 A100 上 Ring 配三种协议的延迟和带宽（模型值）

从上到下，延迟越来越高，带宽也越来越高。没有哪一种总是最好，要看消息有多大，这就是执行时还要再选一次的原因。

### 3. 表在内存里的样子

算出来的数填进两个三维数组：`generalLatencies` 放 lat，`generalBandwidths` 放 bw，下标都是［操作］［算法］［协议］。8 卡 A100 上，all_reduce 这一页是：

![8 卡 A100 的调优表：操作、算法、协议三维数组，取出 AllReduce 一页，Tree 和 Ring 两行填了延迟和带宽](/img/in-post/nccl-architecture-tuning-table.svg)

**说明**：

- 绿色一行就是上一节手算的三个组合，第一格 `generalLatencies[4][1][0] = 15.0` 是 Ring + LL 的延迟。
- 蓝色一行是 Tree，用下一节的公式算。
- 灰色的格子是第八章排除掉的组合，填 −1，执行时直接跳过：A100 没有 NVLS，这台机器没装 SHARP，PAT 不支持 all_reduce。
- 整张表只有 $$5 \times 7 \times 3 = 105$$ 格。执行时最多看一页里的 21 格，所以每次 all_reduce 都查一遍也很快。

### 4. 其他算法的公式

其他算法的 lat 和 bw 结构相同，只是步数和折算系数不同。

**延迟**，$$n$$ 是 rank 数，$$N$$ 是机器数，$$p$$ 是每台机器的 GPU 数：

| 算法 | lat | 为什么 |
|---|---|---|
| Ring | $$\text{base} + (2(n-1) - 2(N-1)) \times \text{内} + 2(N-1) \times \text{外}$$ | 其中 $$2(N-1)$$ 步跨网络 |
| Tree | $$\text{base} + 2 \times ((p-1) \times \text{内} + \log_2 N \times \text{外})$$ | 上去一趟、下来一趟 |
| NVLS | 25 µs | 一次多播累加的固定开销，与卡数无关 |
| NVLSTree | $$25 + 2 \times \log_2 N \times \text{外}$$ | 机器内一次 NVLS，机器间上下两趟 |

Table: 各算法 lat 的算式（「内」「外」是机器内、跨机每步的延迟）

每步延迟是源码里的常数：

| 每步延迟（µs） | LL | LL128 | Simple |
|---|---:|---:|---:|
| 启动开销 base（Ring） | 6.6 | 14.0 | 8.4 |
| 启动开销 base（Tree） | 6.8 | 14.0 | 8.4 |
| Ring，NVLink | 0.6 | 1.9 | 3.4 |
| Ring，PCIe | 1.0 | 2.5 | 5.7 |
| Ring，跨网络 | 2.7 | 4.0 | 14.0 |
| Tree，NVLink | 0.6 | 1.25 | 4.0 |
| Tree，PCIe | 1.0 | 1.9 | 4.0 |
| Tree，跨网络 | 5.0 | 8.5 | 14.0 |
| NVLSTree，跨网络 | | | 20.9 |

Table: 调优模型的延迟常数（`src/tuning/cost_model.cc`）

**带宽**，先算每张卡每秒能发多少（记作 busBw），再折成算法带宽：

| 组合 | busBw | 折成 bw |
|---|---|---|
| Ring + Simple | 条数 × 每条带宽 | $$\times\, \frac{n}{2(n-1)}$$ |
| Ring + LL128 | 上面的 92%，不超过每条 channel 的上限 | 同上 |
| Ring + LL | 上面的 50%，不超过 LL 的总上限 | 同上 |
| Tree | 条数 × 每条带宽的 92%，也受每条 channel 的上限约束；H100 起再 × 0.85 | $$\times\, 0.5$$：上去一趟、下来一趟 |
| NVLS、NVLSTree | 条数 × 每条带宽 × 0.85 × $$\frac{7}{8}$$ × 2，不超过出机器的带宽 | $$\times\, \frac{n}{2(n-1)}$$ |

Table: 各组合带宽的算式（NVLS 的系数按 8 条 channel、H100 写）

<details markdown="1"><summary>完整的常数：CollNet、PAT，以及各代 GPU 的带宽上限（点开看）</summary>

| 每步延迟（µs，只有 Simple） | CollNetDirect | CollNetChain | NVLS | NVLSTree | PAT |
|---|---:|---:|---:|---:|---:|
| NVLink | 3.7 | 2.8 | 25 | 25 | 4.0 |
| PCIe | 3.7 | 2.8 | 不可用 | 不可用 | 4.0 |
| 跨网络 | 31 | 30 | 18 | 20.9 | 14 |

Table: 其余五种算法的每步延迟

| 上限（GB/s） | A100 | H100 | B200 |
|---|---|---|---|
| LL 总上限，单机 | 87.7 | 141 | 282.4 |
| Ring + LL128，每条 channel | 20 | 36.7 | 40 |
| Tree，每条 channel | 24 / 23.6 / 17.8 | 38.7 / 41.4 / 36 | 70 / 42.8 / 24 |
| Tree + LL128，每条 channel | 20 | 36.7 / 36.7 / 29 | 55.6 / 36.7 / 20 |
| NVLSTree，每条 channel | 24 / 23.6 / 17.8 | — / 57.7 / 45.5 | — / 96 / 80 |

Table: 带宽上限（斜杠分开的三个数依次是 1 台、2 台、4 台以上）

多机时 LL 的总上限按 CPU 选：Intel 是 39（2 台）、20.4（4 台以上），AMD 是 22.5、19。

另外两种算法的 lat，$$p$$ 是每台机器的 GPU 数：

- CollNetDirect：$$2 \times (\text{内} + (p-1) \times 0.4) + \text{外}$$，0.4 µs 是逐个 GPU 收发的开销。
- PAT：$$8 + \log_2 N \times \text{外} / 3.5 + n \times 2.8$$，仍有一项随 rank 数增长；带宽再乘 0.75。

</details>

多机时「每条带宽」取出机器的那一份（bwInter），因为瓶颈在网卡；一台或两台 A100 / H100 时取机器内的（bwIntra）。

表里的数是按公式算的，执行时还会对个别情形再修正，见下篇的[「代入消息大小，取最快的」](/nccl-architecture-execution-how-one-all-reduce-runs.html#1-代入消息大小取最快的)一节。

## 十、读初始化日志

### 1. 逐段看

设 `NCCL_DEBUG=INFO`、`NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING,ENV`，前面每一步的结果都会打出来。下面是两台 8 卡 A100（每张卡一张 200 Gb/s 网卡，AMD CPU）在 rank 0 上的关键行。它是按源码的格式串和前面的公式拼出来的示意，每行开头的 `主机:进程号:线程号 [卡号] NCCL INFO` 省略了（实际排查时看线程号，能分出这一行是主线程还是 proxy 线程打的）：

```text title='两机 16 卡 A100 的初始化日志（示意，省略行首）'
Bootstrap: Using eth0:10.0.0.1<0>
NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB … [7]mlx5_7:1/IB [RO]; OOB eth0:10.0.0.1<0>
Using network IB

=== System : maxBw 24.0 totalBw 240.0 ===
CPU/0-0 (1/2/0)
+ PCI[24.0] - PCI/0-41000 (…)
              + PCI[24.0] - DEV/0-47000 (…)
                            + LOC[5000.0] - GPU/0-47000
                            + NVL[240.0] - NVS/0-0
              + PCI[24.0] - NIC/0-43000
                            + NET[25.0] - NET/0-0 (0/…/1/25.000000)

Pattern 4, crossNic 0, nChannels 8, bw 24.000000/24.000000, type NVL/PIX, sameChannels 1

comm 0x55d0c0 rank 0 nRanks 16 nNodes 2 localRanks 8 localRank 0 MNNVL 0
Channel 00/16 :    0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
Ring 00 : 15 -> 0 -> 1
Tree 0 : -1 -> 0 -> 1/8/-1
Tree 8 : 8 -> 0 -> 1/-1/-1

  Algorithm   |                           Tree                  |                           Ring                  |
  Protocol    |             LL |          LL128 |         Simple |             LL |          LL128 |         Simple |
    AllReduce |    25.2/  11.2 |    48.5/  80.0 |    92.4/  88.3 |    68.0/  12.0 |    78.0/  85.3 |   204.4/ 102.4 |
16 coll channels, 16 collnet channels, 0 nvls channels, 32 p2p channels, 32 p2p channels per peer
Init COMPLETE
```

**说明**：

- **bootstrap 与网络**（第二章）：接口是 `eth0`；`Using network IB` 说明用上了 InfiniBand，如果是 `Socket`，跨机会慢一个数量级。
- **拓扑**（第三章）：`NVL[240.0]` 是 12 条 NVLink × 20；`NET[25.0]` 是 200 Gb/s 网卡。`maxBw 24.0` 是到网卡这条路的上限，被 PCIe Gen4 的 24 卡住。
- **搜索结果**（第五章）：`Pattern 4` 是 ring。8 条、每条 24。单机时是 12 条 20；两机时每条 ring 都要进出一张网卡，8 张网卡就只有 8 条。
- **全局 ring 和 tree**（第五章）：`15 -> 0 -> 1` 是 rank 0 的前一个和后一个。`-1 -> 0 -> 1/8/-1` 的意思是 rank 0 在第一棵树里没有父节点，子节点是本机的 1 和另一台机器的 8；在第二棵树里它的父节点是 8。
- **调优表**（第九章）：每格是「延迟 / 带宽」。Ring + Simple 是 $$8.4 + 28 \times 6 + 2 \times 14 = 204.4$$：AMD CPU 的机器内每步取 $$2 \times 3 = 6$$ µs。带宽是 $$8 \times 24 \times 16/30 = 102.4$$，用的是搜索出来的 8 条，不是翻倍后的 16 条。
- **channel 数**（第六章）：搜出 8 条，翻倍成 `16 coll channels`。

`Init COMPLETE` 之后，才会出现 `Channel 00/0 : … via …` 这样的连接行，因为连接是第一次用到时才建的。那部分日志和每次选出的组合，见下篇的[「读执行日志」](/nccl-architecture-execution-how-one-all-reduce-runs.html#八读执行日志)一章。

> [!NOTE] 环境变量到底生效了没有
> NCCL 第一次读到某个变量时会打一行 `NCCL_ALGO set by environment to …`（`ENV` 子系统）。设了变量却没有这一行，说明它没有传到这个进程。算法和协议最后开了哪些，看同一个子系统的 `Enabled NCCL Func/Proto/Algo Matrix`。

### 2. 改拓扑文件，看结果怎样变

想确认自己理解了这条链，可以骗一下 NCCL：用 `NCCL_TOPO_DUMP_FILE` 导出 XML，改掉一处，再用 `NCCL_TOPO_FILE` 喂回去。机器没有变，所以性能不作数，只看日志里的选择：

| 改动 | 预期看到 |
|---|---|
| 删掉所有 `<nvlink …/>` | 搜索结果的类型从 `NVL` 变成 `PIX` 或 `PHB`<br/>条数减少<br/>LL128 的格子变成 `-1.0/ -1.0`，即被禁用 |
| 把 `count="2"` 改成 `"1"` | `NVL[120.0]`，单机的 ring 从 12 条变成 6 条 |
| 把网卡所在的 `<pci>` 移到另一个 `<cpu>` 下 | GPU 到网卡变成 `SYS`<br/>连接行没有 `/GDRDMA` |

Table: 改拓扑文件观察选择的变化

> [!NOTE] 搜索结果也能导出和改写
> `NCCL_GRAPH_DUMP_FILE` 导出图搜索的结果，里面有每条 ring 的 GPU 顺序、条数和每条的带宽；改完用 `NCCL_GRAPH_FILE` 喂回去，NCCL 就跳过搜索，直接按它填调优表。

<details markdown="1"><summary>导出的搜索结果长什么样（点开看）</summary>

```xml title='NCCL_GRAPH_DUMP_FILE 的一个片段（两机 16 卡，示意，只留 ring 的一条）'
<graphs version="1">
  <graph id="0" pattern="4" crossnic="0" nchannels="8" speedintra="24" speedinter="24"
         typeintra="NVL" typeinter="PIX" samechannels="1">
    <channel>
      <net dev="0"/>
      <gpu dev="0"/> <gpu dev="1"/> <gpu dev="2"/> <gpu dev="3"/>
      <gpu dev="4"/> <gpu dev="5"/> <gpu dev="6"/> <gpu dev="7"/>
      <net dev="0"/>
    </channel>
    <!-- 其余 7 条 -->
  </graph>
  <graph id="1" pattern="1"> <!-- tree --> </graph>
</graphs>
```

</details>

## 十一、本文小结

### 1. 要点回顾

- **初始化与执行**：初始化看清机器、建好 channel、填好调优表，跟消息大小无关，每个 communicator 做一次。
- **bootstrap**：uniqueId 是 rank 0 的地址加一个暗号。两次 AllGather，先交换身份，再交换搜索结果，并取一致的值；不一致就会卡住。
- **拓扑**：每个 rank 探测自己的 GPU，同机的合并成一张图，链路带宽按型号查常数。
- **路径**：带宽取沿途最小，类型取沿途最差，算好后存在每个节点的 `paths[]` 里。不经过 CPU，才能用 P2P 和 GDR。
- **图搜索**：找出能同时放下几条 ring。8 卡 A100 是 12 条 20 GB/s，翻倍成 24 条 channel。
- **channel**：一条环、到邻居的连接、执行它的 block，合起来是一条 channel。多了能填满链路，也多了固定开销和显存。
- **连接**：里面是 buffer、`tail`、`head` 三样东西的地址。同机优先 P2P，不行用 SHM，跨机用 NET。Simple 的 4 MiB 分成 8 个 slot，两个计数器就够判断能写还是能读。连接到第一次用时才建。
- **候选**：Ring、Tree 配 LL、Simple 总是可用；NVLink 才有 LL128，NVSwitch 才有 NVLS。
- **调优表**：每种组合填一对 lat 和 bw，$$T = \text{lat} + S / (1000 \times \text{bw})$$，执行时代入 $$S$$ 就能比较。

准备工作到这里就齐了。[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)从一次 `ncclAllReduce` 调用开始，看这些东西怎样被用起来。

### 2. 怎样看到这些对象

| 对象 | 怎样看到 |
|---|---|
| 拓扑 XML | `NCCL_TOPO_DUMP_FILE` 导出 |
| 拓扑图 | 日志 `=== System …` 之后的几行 |
| 搜索结果 | 日志 `Pattern …`<br/>`NCCL_GRAPH_DUMP_FILE` 导出 |
| channel | 日志 `Channel 00/16 : …`、`Ring 00 : …`、`… coll channels` |
| 连接 | 日志 `… via P2P/CUMEM`、`… via NET/IB/0/GDRDMA` |
| 调优表 | `NCCL_DEBUG_SUBSYS=TUNING` |

Table: 初始化留下的对象，以及怎样看到它们

### 3. 源码位置

| 主题 | 文件（NCCL 2.32.3） | 从哪个函数看起 |
|---|---|---|
| 初始化骨架 | `src/init.cc` | `initTransportsRank` |
| bootstrap | `src/bootstrap.cc` | `bootstrapInit`、`bootstrapAllGather` |
| 拓扑探测 | `src/graph/xml.cc`<br/>`src/graph/topo.cc` | `ncclTopoFillGpu`<br/>`ncclTopoGetSystem` |
| 拓扑图的结构、带宽常数 | `src/graph/topo.h` | `ncclTopoNode`、`ncclTopoLinkList`<br/>`ncclTopoNVLinkBw` |
| 路径 | `src/graph/paths.cc` | `ncclTopoSetPaths`、`ncclTopoCheckP2p`、`ncclTopoCheckGdr` |
| 图搜索 | `src/graph/search.cc` | `ncclTopoCompute`、`ncclTopoSearchRec` |
| 拼接 ring 和 tree | `src/graph/connect.cc`<br/>`src/graph/trees.cc` | `ncclTopoPostset`<br/>`ncclGetDtree` |
| channel 与连接的结构 | `src/include/comm.h`<br/>`src/include/device.h` | `ncclChannel`<br/>`ncclConnInfo` |
| transport | `src/transport.cc`<br/>`src/transport/` | `ncclTransports[]`<br/>`p2p.cc`、`shm.cc`、`net.cc` |
| 调优常数与禁用规则 | `src/tuning/cost_model.cc` | `ncclTuningCostModelInit` |
| 各算法的公式 | `src/tuning/ring.cc`、`tree.cc`、`nvls.cc` | `ncclTuningRingModelInit` |

Table: 本篇涉及的源码位置

## 十二、自测

1. 两个 rank 的 NCCL 如果各自按自己搜到的带宽选算法，不取一致的值，会发生什么？

   <details markdown="1"><summary>答案</summary>

   可能一个选了 Ring、另一个选了 Tree，双方等的是不同的对端，永远等不到，通信卡住。所以第二次 AllGather 之后，条数和带宽取最小、路径类型取最差，保证每个 rank 查的是同一张表。

   </details>

2. 一条路径经过三段：PCIe 24 GB/s（`PIX`）、到 CPU 24 GB/s（`PHB`）、PCIe 24 GB/s（`PHB`）。它的带宽和类型是什么？这两张 GPU 能用 P2P 吗？

   <details markdown="1"><summary>答案</summary>

   带宽 24 GB/s，类型 `PHB`。`PHB` 比默认门限 `PXB` 差，不能用 P2P，同一台机器内会走 SHM。

   </details>

3. 执行时想知道 GPU 0 到 GPU 4 之间多宽、经不经过 CPU，要不要重新搜一遍图？

   <details markdown="1"><summary>答案</summary>

   不用。初始化时已经算好，存在 GPU 0 这个节点的 `paths[GPU]` 数组里，按下标取出 `bw` 和 `type` 就行。

   </details>

4. 把 8 卡 A100 的 NVLink 从 12 条减到 6 条（单向 120 GB/s），图搜索会得到几条 ring、每条多宽？

   <details markdown="1"><summary>答案</summary>

   先按 40 放，$$120 / 40 = 3$$ 条，用满；再复制成 6 条、每条 20。再试每条 30 只放得下 4 条，不到 6 条，不采用。

   </details>

5. 一条连接的 `head = 10`、`tail = 17`。有几个 slot 等着被读？发送方还能写几个？下一次写进哪个 slot？

   <details markdown="1"><summary>答案</summary>

   等着被读的有 $$17 - 10 = 7$$ 个，还能写 $$8 - 7 = 1$$ 个，下一次写进第 $$17 \bmod 8 = 1$$ 个 slot。

   </details>

6. 第一次 all_reduce 花了 300 ms，后面每次不到 1 ms，是出问题了吗？

   <details markdown="1"><summary>答案</summary>

   不是。连接默认到第一次用到某种算法时才建，第一次调用包含了建连接的时间。

   </details>

7. 日志的搜索结果是 `type PIX/PIX`，调优表里 LL128 的格子是 `-1.0/ -1.0`。为什么？

   <details markdown="1"><summary>答案</summary>

   第一个 `PIX` 是机器内的路径类型，说明 GPU 之间只有 PCIe。LL128 要求 128 字节的写按顺序整体生效，PCIe 不保证，所以被禁用。

   </details>

[^q0]: 先靠 bootstrap：每个 rank 拿到同一个 uniqueId，里面是 rank 0 的地址，大家连过去后排成一个 TCP 环，互相交换信息。然后每个 rank 探测自己那张 GPU 和网卡，同机的合并成一张拓扑图，在图上算出每两个设备之间的带宽和路径类型；再搜索链路上能同时放下几条 ring。8 卡 A100 上是 12 条、每条 20 GB/s。详见[第二章](#二bootstrap各个-rank-怎样互相找到)到[第五章](#五图搜索放得下几条-ring)。
[^q1]: channel 是一个 `ncclChannel` 结构，装着环上的前后邻居、树上的父子，以及到每个邻居的连接。连接的核心是 `ncclConnInfo`，里面是三样东西的地址：中转 buffer、`tail`（写了多少）、`head`（读走了多少）。机器内它们在两张卡的显存里，跨机时 buffer 在显存、计数器在主机内存。连接建好后拷一份到显存给 kernel 用。详见[第六章](#六channel一条-ring-变成一条-channel)、[第七章](#七连接与-buffer怎样连到对端)。
[^q2]: 时间拆成两部分：$$T = \text{lat} + S / (1000 \times \text{bw})$$。lat 由步数和每步延迟决定，bw 由搜出来的条数、每条带宽和协议效率决定，都跟消息大小 $$S$$ 无关，所以初始化时就能填好；执行时只要代入 $$S$$ 比大小。详见[第九章](#九调优表给每种组合填延迟和带宽)。
