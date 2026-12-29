---
layout: post
series: communication-and-interconnect
title: "通信与互联（04）：NCCL 架构——拓扑探测、channel、算法与协议"
subtitle: "NCCL Architecture: Topology Detection, Channels, Algorithms and Protocols"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-09
---

前三篇把"硬件能做到什么"的上限摆出来了：[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)给出 α-β 模型和 ring all_reduce 的 $$T_{\text{ring}} = 2(n-1)\,\alpha + \frac{2(n-1)}{n}\cdot\frac{S}{\beta}$$；[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)给 α 和 β 填上数字——NVLink 每 GPU 双向合计 600/900 GB/s（A100/H100），PCIe 4.0 x16 单向约 32 GB/s，IB NDR 单向 50 GB/s——并用 `nvidia-smi topo -m` 的 `NV#`/`PIX`/`PXB`/`PHB`/`SYS` 描述任意两个设备之间的路径；[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)讲清了跨机时网卡如何绕过 CPU 和主机内存直接读写显存。这些都是"能力"。本篇讲的是 NCCL 如何把这些能力**组织**成一次集合通信：它怎么知道机器长什么样、怎么决定数据走哪条路、怎么把一个 all_reduce 切成多少条并行的流、用哪种算法和协议、以及 GPU 上的 kernel 与 CPU 上的线程如何配合把字节送上网卡。

NCCL 对大多数使用者是一个黑盒：`ncclCommInitRank` 之后它就"能用"，`NCCL_DEBUG=INFO` 之后它打出几百行看不懂的日志。但它的结构并不复杂，可以压缩成两段路径。**初始化期**（`ncclCommInitRank`）做的是一次性的、与消息无关的决策：探测拓扑、算路径、搜 ring 和 tree、决定 channel 数、为每一种算法×协议组合填一张预估时间的表。**执行期**（`ncclAllReduce`）做的是与消息相关的决策：查那张表选出最快的算法×协议、决定用几个 channel、把工作切好、启动一个 kernel，需要跨机时再由 CPU 上的 proxy 线程替 kernel 驱动网卡。本篇按这个顺序把两段路径走一遍，每一步都指到 NCCL 2.28.9 源码里对应的文件和函数。

和前几篇一样，"两本账"贯穿全文。带宽的账在 NCCL 里对应三样东西：图搜索算出的每 channel 带宽、channel 数、协议的有效载荷比例（Simple 接近 100%，LL128 约 94%，LL 50%）。延迟的账对应另外三样：算法的步数（ring 是 $$2(n-1)$$ 步、tree 是 $$O(\log n)$$ 步）、每步的硬件延迟（NVLink 上零点几到几微秒、网络上十几微秒）、以及 kernel 启动与 proxy 响应的固定开销。NCCL 的调优模型本质上就是把这两本账相加取最小，本篇第八章会把它的常数表逐项摊开。

本篇要回答总纲提出的核心问题：

> **同一次 8 卡 all_reduce，NCCL 在 NVSwitch 机器上选了 NVLS + Simple，在没有 NVSwitch 的 NVLink 机器上选了 Ring + LL128，在纯 PCIe 机器上只剩 Simple / LL，跨 32 台机器时小消息选了 Tree、大消息选了 NVLSTree。它是根据什么做出这些不同决定的？[^q0] 强行用 `NCCL_ALGO=Ring` 会付出什么？[^q1]**

读完本篇你应该能拿着一份 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING` 的日志，说出每一行是初始化的哪一步打出来的、NCCL 在这台机器上看到了什么拓扑、搜出了几条什么样的 ring、为这次调用选了哪个算法和协议、为什么。本篇的 comm-probe 增量 `nccl_log_reader.py` 就是把这件事自动化。

依照系列惯例，本文的性能数字要么来自源码里的模型常数（`src/graph/tuning.cc`、`src/graph/topo.h`），要么是可推导的理论值或"通常能达到"的区间，全部**非实测**。源码路径以 NCCL 2.28.9（2025-11 发布）为准；2.29 起 `src/transport/net_ib.cc` 拆成了目录，更新的版本可能继续调整目录结构，阅读时以你手上的版本对照。

## 一、总览：一次 ncclAllReduce 的两段路径

一次 `ncclAllReduce` 的字节在物理上只有两条路可走：节点内由 GPU kernel 直接写进对端显存，跨机由 CPU 上的 proxy 线程把一块数据交给网卡。NCCL 的全部复杂度在**谁决定走哪条、切成几份、用哪种协议**——这些决定在 `ncclCommInitRank` 里一次做完，`ncclAllReduce` 只是查结果。所以本篇按一次调用的时间顺序组织：初始化期依次是第二到八章，执行期是第九章；第十章回过头读一份 INFO 日志，把前面每一章的决策在日志里逐行找出来，再改拓扑文件看决策怎么变。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：初始化期从 bootstrap 一步步算出调优表，执行期查表启 kernel、交给 proxy，最后回到 INFO 日志逐行对上
flowchart TB
  subgraph INIT["初始化期 ncclCommInitRank：与消息无关，只做一次（第二到八章）"]
    direction TB
    B2["<b>初始化：uniqueId 与 bootstrap（第二章）</b><br/>• uniqueId 里是 rank 0 的监听地址<br/>• bootstrap 环与 AllGather<br/>• initTransportsRank 的两次 AllGather"]
    B3["<b>拓扑探测（第三章）</b><br/>• /sys 的 PCIe 树、NVML 的 NVLink、net 插件的 NIC<br/>• 节点内融合成整机的 XML 树<br/>• 链路带宽是怎么填的"]
    B4["<b>路径计算（第四章）</b><br/>• BFS 给每对设备一个 path type 与带宽<br/>• P2P 与 GDR 的 level 判定<br/>• PXN：借邻居的 NIC"]
    B5["<b>图搜索（第五章）</b><br/>• 在节点内找 nChannels 条 ring / tree<br/>• connect.cc 拼成全局 ring 与 tree<br/>• double binary tree"]
    B6["<b>transport 与 channel（第六章）</b><br/>• 四种 transport 与选择顺序、lazy connect<br/>• channel 既是并行度单位，也是资源单位<br/>• nChannels 与 buffer 的取舍"]
    B7["<b>算法与协议（第七章）</b><br/>• 七种算法、三种协议<br/>• 效率与延迟排序<br/>• 哪些组合会被禁用"]
    B8["<b>调优模型（第八章）</b><br/>• ncclTopoTuneModel 给每个组合填 lat 与 bw<br/>• 执行期按消息大小查表取最小<br/>• NCCL_ALGO / NCCL_PROTO 与 tuner 插件"]
    B2 -->|"rank 之间能通话了，各自探测本机"| B3
    B3 -->|"有了拓扑树，算每对设备之间的路"| B4
    B4 -->|"路径定了，在上面找 ring 与 tree"| B5
    B5 -->|"图定了，建连接、分 channel"| B6
    B6 -->|"这些 channel 上能跑哪些算法与协议"| B7
    B7 -->|"每个可用组合估一个时间"| B8
  end
  E9["<b>执行期：enqueue、kernel 与 proxy（第九章）</b><br/>• 任务入队、聚合、查表选算法 × 协议<br/>• 一个 kernel、nChannels 个 block，设备侧原语<br/>• proxy 线程替 GPU 驱动网卡"]
  L10["<b>读一份 INFO 日志（第十章）</b><br/>• 每一步的决策逐行对上日志<br/>• 改拓扑文件，看决策怎么变<br/>• 这一层的检查清单"]
  B8 -->|"每次调用只查表，不搜索"| E9
  E9 -->|"跑完一次，回到日志里把上面每一步对上"| L10
  classDef init fill:#e8f0fe,stroke:#3367d6;
  classDef run fill:#e8f5e9,stroke:#2e7d32;
  classDef log fill:#f3e5f5,stroke:#7b1fa2;
  class B2,B3,B4,B5,B6,B7,B8 init;
  class E9 run;
  class L10 log;
```

**说明**：

- **初始化：uniqueId 与 bootstrap**：uniqueId 是 rank 0 进程的监听地址加一个随机 magic，由带外渠道发给所有 rank；之后初始化期要交换的一切都在这个 TCP 环上 AllGather（[第二章](#二初始化uniqueid-与-bootstrap)）。
- **拓扑探测**：每个 rank 只探测自己那张 GPU，节点内再把各自的 XML 融合成整机的树，所以每个 rank 看到的拓扑一样（[第三章](#三拓扑探测从-sys-和-nvml-到-xml-树)）。
- **路径计算**：路径类型取沿途最差的一段，`NCCL_P2P_LEVEL` 与 `NCCL_NET_GDR_LEVEL` 按它判定节点内走不走 P2P、跨机开不开 GDR（[第四章](#四路径计算path-type-与带宽)）。
- **图搜索**：从一张离散速度表里取一档带宽，回溯找尽可能多的 channel，再拼成全局的 ring 与 double binary tree（[第五章](#五图搜索在拓扑上找-ring-与-tree)）。
- **transport 与 channel**：四种 transport 按 P2P、SHM、NET、CollNet 的顺序尝试；channel 既是并行度单位（一条 ring 或一棵 tree、一个 kernel block），也是资源单位（每 peer 每方向一份 buffer）（[第六章](#六transport-与-channel)）。
- **算法与协议**：七种算法 × 三种协议里哪些可用由拓扑决定，纯 PCIe 上 LL128 是关的（[第七章](#七算法与协议)）。
- **调优模型**：每个可用组合填一对 lat 与 bw，执行期按消息大小算出时间、取最小（[第八章](#八调优模型nccl-如何估算时间)）。
- **执行期**：`ncclAllReduce` 在 host 侧只做查表和填结构体；kernel 的每个 block 走一条 ring 或 tree，跨机的每一步由 proxy 线程替 GPU 交给网卡（[第九章](#九执行期enqueuekernel-与-proxy)）。
- **读一份 INFO 日志**：拓扑、路径、channel、transport、调优表都能在 `NCCL_DEBUG=INFO` 日志里逐行对上；改一份拓扑文件重跑，就能看到决策跟着变（[第十章](#十看一看与测一测读一份-info-日志)）。

初始化期的产物最终决定字节走哪条路。下图把它们和执行期的两段路径画在一起，每个方框标出在哪一章展开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 ncclAllReduce 的两段路径：初始化期把机器拓扑算成 channel 与调优表，执行期查表启一个 kernel，字节经 NVLink 直达对端显存或经 proxy 上网卡
flowchart TB
  subgraph INIT["初始化期 ncclCommInitRank：与消息无关，只做一次"]
    direction TB
    B["<b>bootstrap（第二章）</b><br/>uniqueId 里是 rank 0 的监听地址，TCP 环上两次 AllGather"]
    X["<b>拓扑探测 → ncclTopoSystem（第三章）</b><br/>• /sys 的 PCIe 树<br/>• NVML 的 NVLink<br/>• net 插件的 NIC"]
    P["<b>路径计算（第四章）</b><br/>BFS 给每对设备一个类型与带宽，类型取沿途最差的一段"]
    G["<b>图搜索 → ncclTopoGraph（第五章）</b><br/>在节点内找 nChannels 条 ring / tree，每条一份带宽配额"]
    C["<b>connect 与 channel（第六章）</b><br/>局部图拼成全局 ring 与 double binary tree，channel 复制一倍"]
    T["<b>调优表 latencies / bandwidths（第七章、第八章）</b><br/>每个组合一对 lat 与 bw"]
    B --> X --> P --> G --> C --> T
  end
  subgraph RUN["执行期 ncclAllReduce：每次调用，只查表不搜索"]
    direction TB
    E["<b>enqueue 与 plan（第九章）</b><br/>任务入队、聚合、查表选算法 × 协议，按消息大小缩 channel 数"]
    K["<b>一个 kernel，nChannels 个 block（第九章）</b><br/>每 block 一条 ring / tree，用 primitives 收发"]
    E --> K
  end
  T -. "查表取最小" .-> E
  C -. "channel、连接、buffer" .-> K
  K -- "节点内：直接写对端显存" --> NVL["<b>NVLink / PCIe P2P（第六章）</b><br/>P2P 不可用时经主机共享内存 SHM 中转"]
  K -- "跨机：写满一个 slot，tail 前进" --> PX["<b>proxy 线程（第九章）</b><br/>GPU 不能提交 RDMA，CPU 线程替它 isend / test，只靠 head / tail 同步"]
  PX --> NIC["<b>网卡</b><br/>开了 GPUDirect RDMA 就直接读显存"]
  NVL --> PEER["<b>对端 GPU 显存（第八章）</b><br/>两本账在这条路径上相加"]
  NIC --> PEER
  LOG["<b>读一份 INFO 日志（第十章）</b><br/>• 每一步的决策逐行对上日志<br/>• 改拓扑文件，看决策怎么变<br/>• 这一层的检查清单"]
  PEER -- "跑完一次，回到日志里把上面每一步对上" --> LOG
  classDef init fill:#e8f0fe,stroke:#3367d6;
  classDef run fill:#e8f5e9,stroke:#2e7d32;
  classDef hw fill:#fff3e0,stroke:#ef6c00;
  class B,X,P,G,C,T init;
  class E,K run;
  class NVL,PX,NIC,PEER hw;
  classDef log fill:#f3e5f5,stroke:#7b1fa2;
  class LOG log;
```

- **bootstrap**：uniqueId 是 rank 0 进程的监听地址加一个随机 magic，必须由带外渠道发给所有 rank；之后初始化期要交换的一切都在这个 TCP 环上 AllGather（[第二章](#二初始化uniqueid-与-bootstrap)）。
- **拓扑探测**：每个 rank 只探测自己那张 GPU，节点内再把各自的 XML 融合成整机的树，所以每个 rank 看到的拓扑一样（[第三章](#三拓扑探测从-sys-和-nvml-到-xml-树)）。链路带宽填的是 NCCL 自己的保守估计，只用来排序和比较，不做绝对预测（[「链路带宽是怎么填的」一节](#4-链路带宽是怎么填的)）。
- **路径计算**：路径类型有序，一条路径取最差的一段；`NCCL_P2P_LEVEL` 与 `NCCL_NET_GDR_LEVEL` 的默认门限都是 `PXB`，这是「节点内落到 SHM」和「GDR 被关掉」的唯一判据（[第四章](#四路径计算path-type-与带宽)）。
- **图搜索**：带宽不是连续搜的，而是从一张离散速度表里取一档，再回溯找尽可能多的 channel；8 卡 A100 + NVSwitch 上的结果是 12 条 20 GB/s 的 ring（[第五章](#五图搜索在拓扑上找-ring-与-tree)）。
- **connect 与 channel**：channel 既是并行度单位（一条 ring 或一棵 tree、一个 kernel block、一份 proxy 工作），也是资源单位（每 peer 每方向约 9 MiB buffer）（[第六章](#六transport-与-channel)）。
- **调优表**：七种算法 × 三种协议里哪些可用由拓扑决定（纯 PCIe 上 LL128 是关的），每个可用组合填一对 lat 与 bw（[第七章](#七算法与协议)、[第八章](#八调优模型nccl-如何估算时间)）。
- **enqueue 与 plan**：`ncclAllReduce` 在 host 侧只做查表和填结构体，没有搜索；一个 group 里的多个操作可以合并进同一次 kernel 启动（[第九章](#九执行期enqueuekernel-与-proxy)）。
- **kernel 与 primitives**：每个 block 的循环是「等对端就绪 → 读、归约、写 → 通知对端」，等待全是自旋（[「设备侧原语」一节](#4-设备侧原语)）。
- **NVLink / PCIe P2P 与 SHM**：节点内不需要 CPU 参与搬数据，kernel 直接读写对端显存；P2P 被路径类型挡住时才落到 SHM，多两次主机内存往返（[「四种 transport 与选择顺序」一节](#1-四种-transport-与选择顺序)）。
- **proxy 线程与网卡**：跨机的每一步都要 CPU 线程推进，而它是一个线程为整张卡的所有 channel 轮询，被抢占就是小消息抖动加大消息掉带宽（[「proxy 线程：GPU 不能驱动网卡」一节](#5-proxy-线程gpu-不能驱动网卡)）。
- **对端 GPU 显存**：一次集合通信的时间就是这条路径上的两本账相加，NCCL 的调优模型是这个加法的参数化版本（[第八章](#八调优模型nccl-如何估算时间)）。
- **读一份 INFO 日志**：初始化期每一步都把结果打进 `NCCL_DEBUG=INFO` 日志，拓扑、路径、channel、transport、调优表都能逐行对上；改一份拓扑文件重跑，就能看到决策跟着变（[第十章](#十看一看与测一测读一份-info-日志)）。

图里的对象寿命差别很大，而且它们分布在四个地方：host 内存、显存、另一个线程、另一个进程的共享内存。

| 对象 | 谁创建 | 活在哪 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `ncclComm` | `ncclCommInitRank` | host 内存，每个 rank 一个 | 到 `ncclCommDestroy` | 本进程；设备侧只看到 `devCommSetup` 拷进显存的精简副本 |
| topo XML | `ncclTopoFillGpu` / `ncclTopoFillNet`<br/>节点内由 `ncclTopoFuseXml` 融合 | host 内存里的字符串树，可用 `NCCL_TOPO_DUMP_FILE` 落盘 | 转成 `ncclTopoSystem` 后就 `free` 掉 | 本 rank；融合后同节点各 rank 内容一致 |
| `ncclTopoSystem` | `ncclTopoGetSystemFromXml` | host 内存（`comm->topo`） | 整个 comm，`commFree` 才 `ncclTopoFree` | 只有 host 侧代码，kernel 看不到 |
| `ncclTopoGraph`（五种 pattern） | `ncclTopoCompute`<br/>第二次 AllGather 后各 rank 取最小值对齐 | host 内存（`comm->graphs[]`） | 整个 comm | host 侧；各 rank 必须一致，否则会选出不同算法而 hang |
| channel（`ncclChannel`） | `initChannel` / `setupChannel`，条数由 `ncclTopoPostset` 定 | host 一份，`devCommSetup` 把 `ncclDevChannel` 拷进显存 | 整个 comm | 设备侧每个 block 只读自己那一条 |
| ring / tree 结构 | `ncclBuildRings` / `ncclGetDtree`，装进 channel | 与 channel 同在（`ring.prev/next/userRanks`、`tree.up/down`） | 整个 comm | kernel 开头整块拷进 shared memory |
| 连接（`ncclConnector`）与 FIFO buffer | transport 的 `setup` / `connect`，首次用到该算法时才建 | P2P 在显存、用 cuMem / IPC 句柄导给对端<br/>SHM 在主机共享内存<br/>NET 开 GDR 时在显存、否则在 pinned host 内存（发送侧 LL 的 buffer 始终在 host） | 整个 comm | 每 channel、每 peer、每方向各一份，对端靠句柄映射 |
| `head` / `tail` 计数器 | 与连接一起分配（`ncclSendMem` / `ncclRecvMem`） | NET 路径上在 pinned host 内存；同进程且开了 GDRCopy 同步时，发送侧的 `head`、接收侧的 `tail` 放显存，让 CPU 直接写 | 整个 comm | GPU kernel 与 proxy 线程都读写，这是两者唯一的同步点 |
| proxy service 线程 | `ncclProxyCreate` | host，一个 `proxyState` 一个线程 | 到 comm 销毁时 `pthread_join` | 本地 rank 通过 socket / UDS 与它通话 |
| proxy progress 线程 | 第一次需要时由 service 线程 `ncclProxyProgressCreate` | host，同上 | 同上 | 它轮询本 GPU 所有 channel 的 `ncclProxyArgs` |
| proxy op（`ncclProxyOp` → `ncclProxyArgs`） | 执行期生成，`ncclProxySaveOp` 投进 op 池 | op 池在 `/dev/shm` 的共享内存里，锁是 process-shared | 一次集合通信，`done` 后回收 | 本 GPU 的 progress 线程；PXN 时由另一个进程投进来 |
| `ncclTaskColl` | `taskAppend`，每次 `ncclAllReduce` 一个 | host 内存，`comm->planner` 里按大小排序 | 到本 group 结束、被装进 kernel plan | 只有 host 侧 |
| `ncclKernelPlan` | `scheduleCollTasksToPlan` | host 内存，加上拷给 kernel 的参数 | 一次 kernel 启动，结束后由 `reclaimer` 回收 | host 侧与这一次 kernel |
| 调优表 `latencies` / `bandwidths` | `ncclTopoTuneModel`，初始化最后一步 | host 内存（`comm->latencies` / `comm->bandwidths`） | 整个 comm | host 侧的 `ncclTopoGetAlgoTime`；tuner 插件可以改 |

Table: NCCL 关键对象的创建者、存放位置、寿命与可见范围

### 1. 初始化期与执行期

**初始化期：`ncclCommInitRank`**（`src/init.cc: ncclCommInitRankDev → initTransportsRank`）

| 阶段 | 做什么 | 源码 |
|---|---|---|
| bootstrap | 用 uniqueId 里的地址连上 root，建 TCP 环，两次 AllGather 交换 peerInfo 与图信息 | `src/bootstrap.cc`<br/>`bootstrapInit` / `bootstrapAllGather` |
| topo detect | 读 `/sys` 与 NVML 建 XML，节点内各 rank 的 XML 融合 | `src/graph/xml.cc`<br/>`src/graph/topo.cc: ncclTopoGetSystem` |
| paths | BFS 算出 GPU / NIC / CPU 两两之间的路径类型与带宽 | `src/graph/paths.cc: ncclTopoComputePaths` |
| search | 按 pattern 搜 ring / tree / nvls / collnet 图 | `src/graph/search.cc: ncclTopoCompute` |
| connect | 节点内图拼成全局 ring 与 double binary tree | `src/graph/connect.cc`<br/>`ncclTopoPreset` / `ncclTopoPostset` |
| channels | 决定 nChannels，复制 channel，建 p2p 调度表 | `src/graph/connect.cc`<br/>`src/channel.cc`<br/>`src/init.cc` |
| tuning | 为每个 (函数, 算法, 协议) 填 latency 与 bandwidth | `src/graph/tuning.cc: ncclTopoTuneModel` |
| proxy | 起 proxy service 线程（progress 线程按需再起） | `src/proxy.cc: ncclProxyCreate` |

Table: ncclCommInitRank 初始化期的阶段与源码

**执行期：`ncclAllReduce`**（`src/collectives.cc → src/enqueue.cc: ncclEnqueueCheck`）

| 阶段 | 做什么 | 源码 |
|---|---|---|
| group | 隐式 `ncclGroupStart/End`，任务入队 | `src/group.cc`<br/>`ncclGroupEndInternal → groupLaunch` |
| prepare | 按大小聚合任务，查表选 算法 × 协议，定 channel 数 | `src/enqueue.cc`<br/>`ncclPrepareTasks → getAlgoInfo` |
| (lazy connect) | 首次用到某算法时才真正建 transport 连接 | `src/transport/generic.cc: ncclTransportRingConnect` … |
| plan | 把工作切到 channel，生成 kernel 参数与 proxyOp | `src/enqueue.cc: scheduleCollTasksToPlan` |
| launch | 一个 kernel，nChannels 个 block | `src/enqueue.cc`<br/>`ncclLaunchKernel → cuLaunchKernelEx` |
| kernel | 每个 block 跑一条 ring / tree，用 primitives 收发 | `src/device/all_reduce.h`<br/>`src/device/primitives.h`<br/>`src/device/prims_*.h` |
| proxy progress | CPU 线程替 GPU 提交 isend / irecv、轮询完成 | `src/proxy.cc: ncclProxyProgress`<br/>`src/transport/net.cc` |

Table: ncclAllReduce 执行期的阶段与源码

初始化期的决策全部与消息大小无关，所以它可以慢（几百毫秒到几秒），但只做一次。执行期每次调用都要走，所以它必须快——`ncclAllReduce` 在 host 侧的路径是查表和填结构体，没有搜索。

### 2. 两本账在 NCCL 里对应什么

调优模型（`src/graph/tuning.cc`）给每一种 (集合操作, 算法, 协议) 组合两个数：`latencies[coll][algo][proto]`（微秒）和 `bandwidths[coll][algo][proto]`（GB/s，已经换算成算法带宽）。执行期 `ncclTopoGetAlgoTime` 用它们算预估时间：

$$
T(\text{algo}, \text{proto}, S) = \text{lat} \times \text{latCount} + \frac{S}{1000 \times \text{bw}}
$$

这就是[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 $$\alpha + S/\beta$$，只不过 α 和 β 是按算法、协议和这台机器的拓扑分别算出来的。带宽的账决定 `bw`：图搜索的每 channel 带宽 × channel 数 × 协议效率 × 算法的 busbw 到 algbw 的换算比。延迟的账决定 `lat`：基础延迟 + 步数 × 每步硬件延迟。第八章会逐项拆。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 初始化 | 版本与源码目录说明<br/>uniqueId 里有什么<br/>bootstrap 怎么建环<br/>`NCCL_SOCKET_IFNAME` 控制哪一段 |
| 三 | 拓扑探测 | XML 树的节点类型<br/>从 /sys 与 NVML 读什么<br/>链路带宽常数<br/>`NCCL_TOPO_DUMP_FILE` 样例 |
| 四 | 路径计算 | BFS 与 path type 合成规则<br/>LOC…SYS 词表<br/>`NCCL_P2P_LEVEL` / `NCCL_NET_GDR_LEVEL` 如何用它 |
| 五 | 图搜索 | ncclTopoGraph 的输入输出<br/>两个 pass 的搜索<br/>double binary tree<br/>`NCCL_GRAPH_DUMP_FILE` 样例 |
| 六 | transport 与 channel | P2P/SHM/NET/CollNet 的选择顺序<br/>lazy connect<br/>channel 是什么<br/>nChannels 怎么定<br/>两本账 |
| 七 | 算法与协议 | ncclAlgoStr 的七种算法<br/>Simple / LL / LL128 的机制与效率<br/>哪些组合会被禁用 |
| 八 | 调优模型 | ncclTopoTuneModel 的常数表<br/>ncclTopoGetAlgoTime<br/>回答核心问题<br/>`NCCL_ALGO/PROTO` 与 tuner 插件 |
| 九 | 执行期 | ncclEnqueueCheck → group → plan → 一个 kernel<br/>primitives<br/>proxy 线程<br/>send/recv 配对 |
| 十 | 读日志 | INFO 日志的格式与逐行解读<br/>改拓扑文件观察决策变化<br/>排障检查清单 |
| 十一 | 小结 | 要点、检查项、源码位置、comm-probe 增量 `nccl_log_reader.py` |
| 十二 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、初始化：uniqueId 与 bootstrap

### 1. 版本与目录说明

本篇以 NCCL 源码树的 v2.28.9-1 tag 为准。这个版本的 `src/` 里除了本篇主要读的 `init.cc`、`bootstrap.cc`、`graph/`、`transport/`、`enqueue.cc`、`group.cc`、`proxy.cc`、`device/` 之外，还有几个较新的目录：`src/register/`（用户 buffer 注册，让 kernel 直接读写用户 buffer 而不经中转 buffer）、`src/scheduler/`（对称内存路径的调度）、`src/ras/`（RAS 子系统，运行时诊断）、`src/plugin/`（net / tuner / profiler / env 四类插件的加载）、`src/symmetric` 与 `src/device/symmetric/`（对称内存 kernel）。它们不在本篇主线上，涉及处顺带提及。

### 2. ncclGetUniqueId 里装的是什么

`ncclUniqueId` 是一个 128 字节的不透明结构（`NCCL_UNIQUE_ID_BYTES`，`src/nccl.h.in`）。`ncclGetUniqueId`（`src/init.cc`）调用 `bootstrapGetUniqueId`（`src/bootstrap.cc`）：由 rank 0 所在进程创建一个监听 socket，把它的地址和一个随机 magic 写进这 128 字节。这就是为什么它必须由一个进程生成、再通过带外渠道（MPI broadcast、PyTorch 的 TCPStore、文件）发给所有 rank——它是所有 rank 找到彼此的唯一线索。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：ncclUniqueId 从生成到使用：rank 0 的进程起一个监听线程，把地址和 magic 写进 128 字节，经带外渠道发给所有 rank，各 rank 凭它连上 root
flowchart TB
  G["<b>rank 0 的进程：ncclGetUniqueId</b><br/>• bootstrapCreateRoot：起 root 线程，在选好的网卡上监听一个端口（设了 NCCL_COMM_ID 时 root 改由 rank 0 在那个地址上起）<br/>• magic：8 字节随机数（设了 NCCL_COMM_ID 时是固定值）"]
  U["<b>ncclUniqueId：128 字节</b><br/>• 前 8 字节：magic<br/>• 接着：root 的 socket 地址（IP 与端口）<br/>• 其余：全 0"]
  O["<b>带外渠道（NCCL 不管）</b><br/>• PyTorch：rank 0 写进 TCPStore，其他 rank 从 store 读<br/>• MPI：MPI_Bcast"]
  R["<b>每个 rank：ncclCommInitRank(…, id, rank)</b><br/>• bootstrapInit 按 id 里的地址连 root<br/>• 连接建立时先发 magic，root 收到的 magic 不对就断开"]
  G --> U --> O --> R
```

**说明**：uniqueId 本身不含任何拓扑或 rank 信息，只是「root 在哪、暗号是什么」。两个作业恰好连到同一个地址时，magic 不同，连接会被 `socketFinalizeAccept` 拒掉。

监听在哪张网卡上由两件事决定：如果设置了 `NCCL_COMM_ID`（形如 `ip:port`），`bootstrapNetInit` 用 `ncclFindInterfaceMatchSubnet` 找同一子网的接口；否则 `ncclFindInterfaces` 按 `NCCL_SOCKET_IFNAME`（`src/misc/socket.cc`）挑选。`NCCL_SOCKET_IFNAME` 影响的只是 **bootstrap 和 Socket transport** 走哪张网卡，不影响 IB 数据面（IB 的选择由 `NCCL_IB_HCA` 控制，见[《nccl-tests、调优与排障》的「调优参数按作用层分类」一节](/nccl-tests-tuning-and-debugging-hangs.html#五调优参数按作用层分类)）。多网卡机器上 bootstrap 走错网卡（比如走到 docker0 或没有路由的管理网）是"初始化 hang"的经典原因，日志里对应的一行是 `Bootstrap: Using eth0:10.0.0.1<0>`。

### 3. bootstrap 环与 AllGather

`bootstrapInit`（`src/bootstrap.cc`）的流程：

1. 每个 rank 创建自己的监听 socket，把地址发给 root（uniqueId 里的那个地址）。rank 数超过 `NCCL_UID_STAGGER_THRESHOLD`（默认 256）时按 `NCCL_UID_STAGGER_RATE` 错开连接时间，避免几千个 rank 同时砸向 root。
2. root 收齐所有 rank 的地址后，把 rank $$r+1$$ 的地址发给 rank $$r$$。于是每个 rank 只知道自己的下一跳，形成一个 TCP **环**。
3. 之后所有 `bootstrapAllGather` 都在这个环上做：默认的 TCP 实现（`socketRingAllGather`）每一步同时向 next 和 prev 各发一份、从两边各收一份，$$\lfloor n/2 \rfloor$$ 步收齐（$$n$$ 为偶数时最后一步只走一个方向）；`NCCL_OOB_NET_ENABLE=1` 改走 net 插件时（`netRingAllGather`）是单向的 $$n-1$$ 步，正好一圈。这是 $$O(n)$$ 步的朴素实现，只在初始化用，不追求性能。

四个 rank 时的三步如下图。root 只在第 1、2 步出现，第 3 步起它和别人一样只跟自己的 prev / next 说话：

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

bootstrap 还提供 `bootstrapSend/Recv`（点对点，按需建 socket）和 `bootstrapIntraNodeAllGather`（节点内子集），后面拓扑融合和 transport 连接信息交换都靠它们。默认走 TCP；`NCCL_OOB_NET_ENABLE=1` 可以改走 net 插件（比如 IB），这是新版本加的。

### 4. initTransportsRank 的两次 AllGather

`initTransportsRank`（`src/init.cc`）开头的注释直接写了它的骨架：

```cpp title='initTransportsRank 开头注释：两次 AllGather'
// We use 2 AllGathers
// 1. { peerInfo, comm, compCap}
// 2. { nChannels, graphInfo, topoRanks }
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：initTransportsRank 的骨架：两次 AllGather 夹着本地的拓扑探测与搜图，收齐后取一致值、拼全局 ring / tree，再建连接
flowchart TB
  A["<b>第一次 AllGather：ncclPeerInfo</b><br/>• rank、cudaDev、busId、hostHash、pidHash<br/>• NCCL 版本、gdrSupport、shmDev"]
  B["<b>收齐后检查</b><br/>• 按 hostHash 数出 nNodes<br/>• 版本不一致：报错退出<br/>• 两个 rank 用同一张 GPU：报错"]
  C["<b>本地计算（各 rank 各算各的）</b><br/>• ncclTopoGetSystem：探测并融合整机拓扑<br/>• ComputePaths、Trim：算路径、删不可达的 GPU<br/>• 按 GPU 设 CPU 亲和<br/>• ncclTopoCompute：搜 ring、tree、NVLS 等图"]
  D["<b>第二次 AllGather：搜图结果与 topoRanks</b><br/>• 每种算法的 nChannels、bwIntra / bwInter、typeIntra / typeInter、crossNic<br/>• 本 rank 在节点内 ring 的收发位置、tree 的父子"]
  E["<b>取一致值</b><br/>• channel 数、带宽取最小<br/>• 路径类型、crossNic 取最差"]
  F["<b>ncclTopoPostset</b><br/>• 把各节点的局部图拼成全局 ring 和 tree"]
  G["<b>建连接与收尾</b><br/>• 起 proxy 线程，按 ring / tree 建 transport 连接<br/>• ncclTopoTuneModel、devCommSetup<br/>• 节点内 barrier"]
  A --> B --> C --> D --> E --> F --> G
  classDef ag fill:#e3f2fd,stroke:#1565c0;
  class A,D ag;
```

第一次 AllGather 交换 `ncclPeerInfo`：rank、cudaDev、busId（PCI 地址）、hostHash、pidHash、NCCL 版本、是否支持 GDR、shmDev 等。收齐后每个 rank 能算出 `nNodes`（有几个不同的 hostHash）、检查版本一致（不一致直接 `WARN("Mismatched NCCL version detected")` 退出）、检查有没有两个 rank 用了同一张 GPU。

第一次和第二次之间是本地计算：拓扑探测、路径、图搜索。第二次 AllGather 交换每个 rank 搜出来的图信息（每种算法的 `nChannels`、`bwIntra/bwInter`、`typeIntra/typeInter`、`crossNic`）和 `ncclTopoRanks`（本 rank 在节点内 ring 里的 prev/next、tree 的 parent/child）。收齐后所有 rank 对每种图取**最小 channel 数、最小带宽、最大路径类型**——保证所有 rank 的调优模型一致，否则不同 rank 可能选出不同的算法，那就是 hang。然后 `ncclTopoPostset` 把各节点的局部图拼成全局 ring 和 tree。

![initTransportsRank 的两次 AllGather：第一次交换 ncclPeerInfo，第二次交换各 rank 的搜图结果，收齐后所有 rank 取同样的最小值或最差值](/img/in-post/nccl-architecture-allgather-data.svg)

整个初始化的最后是 `ncclTopoTuneModel`、`devCommSetup`（把 channel、peer 连接信息拷到设备内存）和一次节点内 barrier。

## 三、拓扑探测：从 /sys 和 NVML 到 XML 树

### 1. 节点类型与链路类型

NCCL 内部的拓扑是一个图，节点类型六种，链路类型和路径类型共用一套编号（`src/graph/topo.h`）：

节点类型：`GPU`、`PCI`（桥/switch）、`NVS`（NVSwitch）、`CPU`（实为 NUMA 域）、`NIC`、`NET`（NIC 上的一个端口/设备）。路径类型、字符串（`topo.cc: topoPathTypeStr`）和同号的链路类型：

| 编号 | 路径类型 | 字符串 | 同号的链路类型 |
|---|---|---|---|
| 0 | `PATH_LOC` | `LOC` | `LINK_LOC` |
| 1 | `PATH_NVL` | `NVL` | `LINK_NVL` |
| 2 | `PATH_NVB` | `NVB` | |
| 3 | `PATH_C2C` | `C2C` | `LINK_C2C` |
| 4 | `PATH_PIX` | `PIX` | `LINK_PCI` |
| 5 | `PATH_PXB` | `PXB` | |
| 6 | `PATH_P2C` | `P2C` | |
| 7 | `PATH_PXN` | `PXN` | |
| 8 | `PATH_PHB` | `PHB` | |
| 9 | `PATH_SYS` | `SYS` | `LINK_SYS` |
| 10 | `PATH_NET` | `NET` | `LINK_NET` |
| 11 | `PATH_DIS` | `DIS` | |

Table: NCCL 拓扑图的路径类型、字符串与同号的链路类型

每条链路带一个带宽 `bw`（GB/s）。链路类型与路径类型"尽量对齐"（源码注释原话），所以 `NVL` 既是"一条 NVLink"也是"经 NVLink 的路径"，`PIX`/`PXB`/`PHB`/`SYS` 则只有路径含义——它们是 PCIe 路径按经过什么合成出来的。这套词表就是[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》的「读拓扑」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#五读拓扑nvidia-smi-topo--mlspci--tv-与-topo--mp)里 `nvidia-smi topo -m` 用的那套，多出的几个是 NCCL 自己的：`NVB`（经一个中间 GPU 的 NVLink 两跳）、`C2C`（Grace-Hopper 的 CPU-GPU 链路）、`P2C`（GPU 经 C2C 到 CPU 再经 PCIe 到 NIC）、`PXN`（GPU 经 NVLink 到另一个 GPU 再到它的 NIC）。

以一台双路、没有 NVLink 的 PCIe 机器为例，`ncclTopoGetSystemFromXml` 建出来的图长这样：

![双路 PCIe 机器的 ncclTopoSystem：节点类型与链路类型](/img/in-post/nccl-architecture-topo-graph.svg)

**说明**：

- 节点就是 XML 树里的元素：`<cpu>` 变 CPU，`<pci>`（桥、switch）变 PCI，`<gpu>` 变 GPU，`<nic>` 与它下面的 `<net>` 分别变 NIC 与 NET。
- 每条连线在两端各存一份（`ncclTopoLink` 记着对端节点、类型、带宽），所以图是无向的。
- CPU 0 与 CPU 1 之间的 `LINK_SYS` 不来自 XML，是建图时按两个 `<cpu>` 补上的，带宽按 CPU 型号查表（下面「链路带宽是怎么填的」一节）。

### 2. 探测流程

`ncclTopoGetSystem`（`src/graph/topo.cc`）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：ncclTopoGetSystem 的探测流程：选 XML 起点，只探测本 rank 的 GPU 和网卡，节点内 AllGather 融合成整机拓扑，再转成图结构
flowchart TB
  S{"设置了 NCCL_TOPO_FILE？"}
  F1["<b>从文件读 XML</b>"]
  V{"有 nvidia-topologyd 的<br/>virtualTopology.xml？"}
  F2["<b>读虚拟化环境给的 XML</b>"]
  F3["<b>从空的 &lt;system&gt; 开始</b>"]
  G["<b>探测本 rank 的 GPU</b><br/>• 沿 /sys 从 busId 走到 root complex，建 &lt;pci&gt; 链<br/>• 挂到对应 NUMA 节点的 &lt;cpu&gt; 下<br/>• NVML 查 sm 和每条 NVLink 的对端"]
  N["<b>探测网卡</b><br/>• 向 net 插件要设备列表和属性<br/>• 沿 pciPath 建 &lt;pci&gt; 链，末端挂 &lt;nic&gt;<br/>• 按需把同一张卡的多个端口合并"]
  T["<b>ncclTopoTrimXml</b><br/>• 删掉文件里多余的分枝"]
  M["<b>节点内融合</b><br/>• bootstrapIntraNodeAllGather 收齐同机各 rank 的 XML<br/>• 按 busId 合并成整机的树"]
  D["<b>按需 dump</b><br/>• NCCL_TOPO_DUMP_FILE"]
  O["<b>ncclTopoGetSystemFromXml</b><br/>• XML 转成 ncclTopoSystem 图结构"]
  S -->|"是"| F1
  S -->|"否"| V
  V -->|"有"| F2
  V -->|"没有"| F3
  F1 --> G
  F2 --> G
  F3 --> G
  G --> N --> T --> M --> D --> O
  classDef fuse fill:#fff3e0,stroke:#ef6c00;
  class M fuse;
```

1. 如果设置了 `NCCL_TOPO_FILE`，从文件读 XML；否则尝试 `/var/run/nvidia-topologyd/virtualTopology.xml`（虚拟化环境下由 nvidia-topologyd 提供）；都没有就从空的 `<system version="1">` 开始。
2. **只探测本进程管的那张 GPU**：`ncclTopoFillGpu`（`src/graph/xml.cc`）从 busId 出发，沿 `/sys/class/pci_bus/…` 和 `/sys/bus/pci/devices/…` 向上走到 root complex，每一级创建一个 `<pci>` 节点，读 `class`、`vendor`、`device`、`link_speed`、`link_width`；到顶后挂到对应 NUMA 节点的 `<cpu>` 下（`numaid`、`affinity` 来自 `/sys/devices/system/node/nodeN/cpumap`，`arch`/`vendor`/`familyid`/`modelid` 来自 `/proc/cpuinfo` 之类）。GPU 本身用 NVML 查 `sm`（计算能力）和 NVLink：对每条 link 调 `ncclNvmlDeviceGetNvLinkRemotePciInfo` 得到对端 busId，按对端合并计数写成 `<nvlink target="…" count="…" tclass="…"/>`，`tclass` 是对端 PCI class——`0x068000` 是 NVSwitch、`0x03` 是 GPU、`0x068001` 是 CPU（C2C）。
3. 网卡：`ncclTopoProcessNet` 向 net 插件（默认 IB 或 Socket）要设备列表和属性（`getProperties`：pciPath、speed、port、guid、gdrSupport、maxComms），`ncclTopoFillNet` 沿 pciPath 同样建出 `<pci>` 链，末端挂 `<nic><net …/></nic>`。这一步还做 NIC fusion（`NCCL_NET_MERGE_LEVEL`），把同一物理卡的多个端口合成一个虚拟设备。
4. `ncclTopoTrimXml` 删掉没有 `keep="1"` 标记的分枝（从文件导入时多余的部分）。
5. **节点内融合**：每个 rank 只有自己那张 GPU 的树，通过 `bootstrapIntraNodeAllGather` 把同一 host 上所有 rank 的 XML 收齐，`ncclTopoFuseXml` 按 busId 合并成整机的树。这就是为什么每个 rank 看到的拓扑是整机的，而不只是自己那张卡。
6. 如果设置了 `NCCL_TOPO_DUMP_FILE` 且本 rank 是 `NCCL_TOPO_DUMP_FILE_RANK`（默认 0），把融合后的 XML 写到文件。
7. `ncclTopoGetSystemFromXml` 把 XML 转成 `ncclTopoSystem` 图结构。

第 6 步的 dump 是 `initTransportsRank` 单独调了一次 `ncclTopoGetSystem(comm, NULL, dumpXmlFile)`，与真正建图那次分开。所以 dump 出来的是 **NCCL 看到的原始拓扑**，不含后面 trim 掉的不可达 GPU。

### 3. 一个精简的 topo XML 样例

下面是一台 8 卡 A100 + NVSwitch + 每 GPU 一张 HDR 网卡的机器 dump 出来的样子（**示意**，删掉了大部分重复分枝和无关属性；属性名以 `src/graph/xml.cc` / `topo.cc` 读取的为准）：

```text title='精简的 topo XML 样例（8 卡 A100 + NVSwitch）'
<system version="1">
  <cpu host_hash="0x..." numaid="0" affinity="ffff,ffffffff" arch="x86_64" vendor="AuthenticAMD" familyid="23" modelid="49">
    <pci busid="0000:40:00.0" class="0x060400" vendor="0x1022" device="0x1483" link_speed="16.0 GT/s PCIe" link_width="16">
      <pci busid="0000:41:00.0" class="0x060400" link_speed="16.0 GT/s PCIe" link_width="16">     <!-- PCIe switch -->
        <pci busid="0000:47:00.0" class="0x030200" vendor="0x10de" device="0x20b0" link_speed="16.0 GT/s PCIe" link_width="16">
          <gpu dev="0" sm="80" rank="0" gdr="1">
            <nvlink target="0000:c4:00.0" count="2" tclass="0x068000"/>   <!-- 到 NVSwitch 0，2 条 link -->
            <nvlink target="0000:c5:00.0" count="2" tclass="0x068000"/>
            <!-- ... 共 6 个 NVSwitch，12 条 link -->
          </gpu>
        </pci>
        <pci busid="0000:43:00.0" class="0x020700" vendor="0x15b3" device="0x101b" link_speed="16.0 GT/s PCIe" link_width="16">
          <nic>
            <net name="mlx5_0" dev="0" speed="200000" port="1" latency="0.000000" guid="0x..." maxconn="131072" gdr="1"/>
          </nic>
        </pci>
      </pci>
    </pci>
  </cpu>
  <cpu numaid="1" ...> ... </cpu>   <!-- 其余 GPU/NIC 分枝略 -->
</system>
```

**说明**：

- GPU 和 NIC 挂在同一个 `<pci>`（PCIe switch）下，所以它们之间的路径是 `PIX`；
- 两个 `<cpu>` 是两个 NUMA 域，跨域的路径是 `SYS`；
- `<nvlink>` 的 `count` 决定 NVLink 带宽；
- `sm="80"` 决定 NVLink 每 link 的带宽常数和调优表的档位。

### 4. 链路带宽是怎么填的

`ncclTopoGetSystemFromXml` 建图时按 `src/graph/topo.h` 里的常数给链路带宽（全部是 NCCL 自己的**保守估计**，单位 GB/s，不是硬件标称）：

| 链路 | 带宽（GB/s） | 源码 |
|---|---|---|
| NVLink 每 link | SM60 18.0 · SM70 20.0 · SM80 20.0 · SM86 12.0 · SM90 20.6 · SM100 40.1<br/>GPU→NVS/GPU 链路带宽 = count × 每 link 带宽：A100 12×20 = 240，H100 18×20.6 ≈ 371，B200 18×40.1 ≈ 722 | `ncclTopoNVLinkBw` |
| PCIe | width × speed / 80，speed 单位 100 Mbps/lane：Gen3 x16 = 16×60/80 = 12，Gen4 = 24，Gen5 = 48<br/>`PCI_BW = 12.0` 是 Gen3 x16 的基准，多处判断用它 | `ncclTopoAddPci` |
| CPU 间（QPI/UPI） | Intel BDW 6 · SKL 10 · SRP 22 · ERP 40<br/>AMD 16<br/>ARM 6<br/>POWER9 32<br/>Intel 上 P2P 流量走 64B TLP，额外乘 6/5 的开销（`INTEL_P2P_OVERHEAD`） | `ncclTopoGetInterCpuBw` |
| NET | speed(Mbps) / 8000：HDR 200000 → 25，NDR 400000 → 50；未知时按 10 Gbps | `ncclTopoAddNet` |
| LOC | `LOC_BW = 5000`，自己到自己 | |

Table: 建图时链路带宽的填法：NVLink、PCIe、CPU 间

和《硬件互联》的标称值比：A100 NVLink 单向标称 300 GB/s，NCCL 用 240；PCIe 4.0 x16 单向标称 32 GB/s，NCCL 用 24。NCCL 有意用"通常能达到"的数，因为这些数只用来**排序和比较**（走哪条路、搜几条 ring），不用来做绝对预测。日志里 `=== System : maxBw 240.0 totalBw 240.0 ===` 打的就是这套数。

## 四、路径计算：path type 与带宽

### 1. BFS 与 path type 的合成规则

`ncclTopoComputePaths`（`src/graph/paths.cc`）对每一个 CPU、GPU、NET、NVS 节点调 `ncclTopoSetPaths`，从该节点出发做一次 BFS，给图里其他节点写上"到它的路径"：经过的链路列表、路径带宽（沿途链路带宽的最小值）、路径类型。类型的合成规则就几条：

```cpp title='ncclTopoSetPaths：路径类型的合成规则'
// src/graph/paths.cc: ncclTopoSetPaths（节选）
int type = link->type == LINK_NET ? LINK_LOC : link->type;            // 起点是链路类型
if (node->type == PCI && remNode->type == PCI) type = PATH_PXB;        // 桥到桥：跨了多个 PCIe switch
if (link->type == LINK_PCI && (node->type == CPU || link->remNode->type == CPU)) type = PATH_PHB;  // 经过 CPU
if (node->type == GPU && path->type == PATH_NVL && type == PATH_NVL && remPath->count > 1) type = PATH_NVB;  // 经中间 GPU 的 NVLink
remPath->type = std::max(path->type, type);                           // 整条路径取最"远"的一段
```

"取最大"是关键：路径类型是有序的，`LOC < NVL < NVB < C2C < PIX < PXB < P2C < PXN < PHB < SYS < NET`，一条路径的类型由它最差的一段决定。经过 CPU 就至少是 `PHB`；跨了两个 CPU（走了 `LINK_SYS`）就是 `SYS`。还有一条限制：只允许把 GPU 当作**一跳**中转（`path->count > 1` 时不再经 GPU 转发），这就是 `NVB` 的来源——没有 NVSwitch 的 NVLink 机器（比如 4 卡 NVLink 桥接）上两卡之间可能没有直连，经另一张卡转一跳。

拿一台双路 AMD 机器上两个 NUMA 域里的 GPU 0 与 GPU 4 手算一遍，一共四跳（类型编号用上一节那张表，`LINK_PCI` 与 `PATH_PIX` 同为 4、`LINK_SYS` 与 `PATH_SYS` 同为 9）：

![双路 PCIe 机器的 ncclTopoSystem：GPU 0 到 GPU 4 的四跳路径](/img/in-post/nccl-architecture-topo-path.svg)


| 跳 | 这一跳 | 链路类型 | 链路带宽 | 这一跳合成出的类型 | 累计路径类型 | 累计路径带宽 |
|---|---|---|---:|---|---|---:|
| 1 | GPU 0 → PCIe switch | `LINK_PCI`（4） | 24 | 两端都不是 CPU，沿用链路类型 `PIX`（4） | `PIX`（4） | 24 |
| 2 | PCIe switch → CPU 0 | `LINK_PCI`（4） | 24 | 一端是 CPU → `PHB`（8） | `PHB`（8） | 24 |
| 3 | CPU 0 → CPU 1 | `LINK_SYS`（9） | 16 | 沿用 `SYS`（9） | `SYS`（9） | 16 |
| 4 | CPU 1 → GPU 4 | `LINK_PCI`（4） | 24 | 一端是 CPU → `PHB`（8） | `SYS`（9），取最大 | 16 |

Table: GPU 0 到 GPU 4 的路径类型与带宽手算（双路 AMD、PCIe Gen4 x16）

带宽取沿途最小值，落在 CPU 间那段的 16 GB/s（`AMD_BW`）；类型取沿途最大值，是 `SYS`。下一节的 `ncclTopoCheckP2p` 默认门限是 `PXB`（5），`SYS`（9）超了，所以这一对 GPU 不走 P2P，连接会落到 SHM。

### 2. LOC…SYS 词表与 nvidia-smi topo 的对应

[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)里 `nvidia-smi topo -m` 的六个等级与 NCCL 词表一一对应：`NV#`↔`NVL`、`PIX`、`PXB`、`PHB`、`NODE`（同 CPU 不同 root complex）在 NCCL 里没有单独等级、归入 `PHB`、`SYS`↔`SYS`。NCCL 多出的 `NVB`/`C2C`/`P2C`/`PXN` 是 `nvidia-smi` 不区分的。所以看懂《硬件互联》那张矩阵，就能预测 NCCL 会给每对设备打什么类型。

`NCCL_DEBUG_SUBSYS=GRAPH` 下 `ncclTopoPrintPaths` 会把每个节点到所有 GPU/NET 的路径打出来，格式是 `GPU/0-0-7000 (2/240.0/NVL)`——括号里是跳数/带宽/类型。

### 3. P2P 与 GDR 的 level 判定

路径算好之后，两个判定函数用路径类型做决定，它们的环境变量共用这套词表：

**`ncclTopoCheckP2p`**：两个 GPU 之间能否用 P2P transport（直接读写对端显存）。默认门限 `p2pLevel = PATH_PXB`——路径类型 ≤ PXB 才走 P2P，经过 CPU（PHB/SYS）不走。AMD CPU 且只有 2 张 GPU 时放宽到 `SYS`。用户可以用 `NCCL_P2P_LEVEL`（值是 `LOC`/`NVL`/`PIX`/`PXB`/`PHB`/`SYS`，或旧式数字）覆盖，`NCCL_P2P_DISABLE=1` 等价于 `LOC`（谁也不 P2P）。判定为不能 P2P 的 GPU 对，路径会被 `addInterStep` 改写成"经本地 CPU 中转"，后面选 transport 时就落到 SHM。此外还要通过 NVML 查 `cudaDeviceCanAccessPeer`——如果拓扑说有 NVLink 而 NVML 说不能 P2P，NCCL 会 `WARN("P2P is disabled between NVLINK connected GPUs …")`，这通常是硬件或驱动问题，`NCCL_IGNORE_DISABLED_P2P=1` 只是压住警告。

**`ncclTopoCheckGdr`**：某个 GPU 到某个 NET 设备能否用 GPUDirect RDMA。前提是 NIC 和 GPU 都报告 `gdrSupport`（[《RDMA 与 GPUDirect》的「GPUDirect RDMA」一节](/rdma-and-gpudirect.html#八gpudirect-rdma)讲的 `nvidia-peermem` 或 DMA-BUF）。然后看距离：默认 `netGdrLevel = PATH_PXB`，`NCCL_NET_GDR_LEVEL` 覆盖。距离 > 门限就打 `GPU Direct RDMA Disabled for GPU %d / HCA %lx (distance %d > %d)`，此后这条 GPU→NIC 路径被改写成经 CPU（数据先拷到主机内存再发，《RDMA 与 GPUDirect》讲过这条路多两次 PCIe 传输）。发送方向（`read=1`，NIC 从显存读）还受 `NCCL_NET_GDR_READ` 控制，默认 Ampere 之前只在有 NVLink 时开。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：ncclTopoCheckP2p 与 ncclTopoCheckGdr 的判定：都拿第四章算出的路径类型和门限比，超了就把路径改写成经 CPU 中转
flowchart LR
  subgraph P2P["ncclTopoCheckP2p：GPU a 与 GPU b"]
    direction TB
    P0{"同一台机器？"}
    P1{"路径类型 ≤ p2pLevel？<br/>默认 PXB，NCCL_P2P_LEVEL 覆盖"}
    P2{"cudaDeviceCanAccessPeer？"}
    PY["<b>走 P2P transport</b><br/>kernel 直接读写对端显存"]
    PN["<b>不走 P2P</b><br/>路径改成经本地 CPU，落到 SHM"]
    P0 -->|"是"| P1
    P0 -->|"否"| PN
    P1 -->|"是"| P2
    P1 -->|"否：PHB、SYS"| PN
    P2 -->|"是"| PY
    P2 -->|"否"| PN
  end
  subgraph GDR["ncclTopoCheckGdr：GPU g 与 NIC n"]
    direction TB
    G0{"NIC 与 GPU 都报告 gdrSupport？"}
    G1{"路径类型 ≤ netGdrLevel？<br/>默认 PXB，NCCL_NET_GDR_LEVEL 覆盖"}
    G2{"发送方向（NIC 读显存）：<br/>NCCL_NET_GDR_READ 允许？"}
    GY["<b>GDRDMA</b><br/>网卡直接读写显存"]
    GN["<b>不用 GDR</b><br/>经 pinned 主机内存中转，日志里没有 /GDRDMA"]
    G0 -->|"是"| G1
    G0 -->|"否"| GN
    G1 -->|"是"| G2
    G1 -->|"否：distance 8 > 5"| GN
    G2 -->|"是，或者是接收方向"| GY
    G2 -->|"否"| GN
  end
  P2P ~~~ GDR
  classDef ok fill:#e8f5e9,stroke:#2e7d32;
  classDef no fill:#fdecea,stroke:#c62828;
  class PY,GY ok;
  class PN,GN no;
```

这两个门限是"比一比"阶段最常查的东西：日志里没有 `GDRDMA` 字样、或者 `GPU Direct RDMA Disabled … distance 8 > 5`，就是 GPU 和 NIC 跨了 root complex（PHB=8），要么换 NIC 亲和，要么明确接受 `NCCL_NET_GDR_LEVEL=SYS` 的代价。

### 4. PXN：借邻居的 NIC

`ncclTopoComputePaths` 最后一段处理 PXN（PCI × NVLink）：如果 GPU g 到 NIC n 的路径不好（比如要过 CPU），但同节点另一张 GPU p 到 n 是 PXB 以内且 g 到 p 有 NVLink，就把 g→n 的路径改成 g→p→n，类型 `PXN`。数据先经 NVLink 到 p 的显存，再由 p 的 proxy 发到 n。这让 rail-optimized 网络（[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》的「集群级拓扑」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#八集群级拓扑fat-tree-与-rail-optimized)）上每个 GPU 都能用"自己 rail"的 NIC，也让多个 GPU 的流量在一张 NIC 上聚合。`NCCL_PXN_DISABLE=1` 关掉。日志里的表现是 `via NET/IB/0(1)/GDRDMA`——括号里的 1 是中转 rank——以及 `Connected all rings, use ring PXN 1 GDR 1`。

以 GPU 1 要往 NIC 0 发数据为例。NIC 0 挂在 GPU 0 的 PCIe switch 下，GPU 1 和 GPU 0 之间有 NVLink：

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

`paths.cc` 只在下面四个条件都满足时才改写 GPU g 到 NIC n 的路径：

1. NIC n 的本地 GPU p（离它最近的那张）到 n 的路径不超过 `P2C`（`NCCL_PXN_C2C=0` 时是 `PXB`）；
2. p 与 g 之间是 NVLink；
3. p 与 g 在同一台机器；
4. p 到 n 的带宽比 g 到 n 高，或者 g 到 n 要经过 CPU。

只改发送方向：接收仍由本地 GPU 自己收，和 `net.cc` 的做法一致。

## 五、图搜索：在拓扑上找 ring 与 tree

### 1. ncclTopoGraph：输入与输出

`initTransportsRank` 为每种算法准备一个 `ncclTopoGraph`（`src/include/graph.h`）并调 `ncclTopoCompute`（`src/graph/search.cc`）：

| id | pattern | minChannels | maxChannels | 说明 |
|---|---|---|---|---|
| 0 | `NCCL_TOPO_PATTERN_RING`（4） | 1 | `MAXCHANNELS/2` = 32 | |
| 1 | `NCCL_TOPO_PATTERN_BALANCED_TREE`（1） | `ringGraph.nChannels` | `ringGraph.nChannels` | tree 的 channel 数被钉成和 ring 一样 |
| 2 | `NCCL_TOPO_PATTERN_TREE`（3），collNet=1 | 同上 | 同上 | CollNetChain，仅 collnet 可用时搜 |
| 4 | `NCCL_TOPO_PATTERN_COLLNET_DIRECT`（6） | 1 | `MAXCHANNELS` | 仅 collnet 可用时搜 |
| 3 | `NCCL_TOPO_PATTERN_NVLS`（5） | 1 | `MAXCHANNELS` | 仅 NVLS 可用时搜 |

Table: 五种 ncclTopoGraph 的 pattern 与 channel 数范围

输出是 `nChannels`、每 channel 的 `bwIntra`（节点内）与 `bwInter`（出节点，经 NIC）、`typeIntra/typeInter`（用到的最差路径类型）、`sameChannels`、以及每个 channel 的 GPU 顺序 `intra[c*ngpus + i]` 和进出 NIC `inter[2c]`/`inter[2c+1]`。**搜索只在本节点的拓扑上做**：一条"channel"在这里是节点内 GPU 的一个排列，加上从哪个 NIC 进、从哪个 NIC 出。节点间怎么接是下一节 `connect.cc` 的事。

拿本章第 5 节 `NCCL_GRAPH_DUMP_FILE` 样例里 8 卡 A100 的 ring 图看，输出存成这样：

![ncclTopoGraph 的输出：标量字段，intra[] 按 c × ngpus + i 存每个 channel 的 GPU 顺序，inter[] 存进出的 NIC](/img/in-post/nccl-architecture-topo-graph-struct.svg)


三种 tree pattern 的区别是 NIC 流量怎么分：

1. `TREE`：所有 NIC 流量都经第一个 GPU。
2. `SPLIT_TREE`：父方向在第一个 GPU、子方向在第二个。
3. `BALANCED_TREE`：父和一个子在第一个 GPU、另一个子在第二个。

Hopper 及之后（`ccMin >= 90`）搜索时会把 `BALANCED_TREE` 退化成 `TREE`——调优模型里对应 `maxTreePattern == NCCL_TOPO_PATTERN_TREE` 时 tree 带宽乘 0.85。

### 2. 搜索过程

`ncclTopoCompute` 的目标是**在给定每 channel 带宽的前提下，找到尽可能多的 channel**，然后再试着提高带宽。带宽不是连续搜的，而是从一个离散表里取：

```cpp title='search.cc 里的离散速度表'
// src/graph/search.cc
float speedArrayIntra[]     = { 40.0, 30.0, 20.0, 18.0, 15.0, 12.0, 10.0, 9.0, 7.0, 6.0, 5.0, 4.0, 3.0 };
float speedArrayInter[]     = { 48.0, 30.0, 28.0, 24.0, 20.0, 18.0, 15.0, 12.0, 10.0, 9.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.4, 1.2, 0.24, 0.12 };
float sm90SpeedArrayIntra[] = { 60.0, 50.0, 40.0, 30.0, 24.0, 20.0, 15.0, 12.0, 11.0, 6.0, 3.0 };
float sm90SpeedArrayInter[] = { 48.0, 45.0, 42.0, 40.0, 30.0, 24.0, 22.0, 20.0, 17.5, 15.0, 12.0, 6.0, 3.0, 2.4, 1.2, 0.24, 0.12 };
// sm100 系列更高，略
```

流程（简化）：

1. 从表里第一个不超过 `system->maxBw` 的速度开始，把 `bwIntra = bwInter = speed`。
2. `ncclTopoSearchRec` 做深度优先回溯：从第一个 GPU（或先选一个 NIC）出发，每一步沿路径类型 ≤ `typeIntra` 且剩余带宽 ≥ `speed` 的链路走到下一个 GPU（`ncclTopoFollowPath` 会从沿途链路上"扣掉"这份带宽），ring 要求走完所有 GPU 回到起点，tree 要求走完所有 GPU。找到一条就记为一个 channel，继续找下一条，直到带宽扣完或到 `maxChannels`。搜索有步数预算（`NCCL_SEARCH_TIMEOUT` 等），到了就放弃这个分枝。
3. 两种情况算找到了"完美解"、停止：`time == -1`（channel 数达到 `maxChannels`），或已存的解 channel 数 × 带宽 ≥ `totalBw`。否则**第一个 pass** 依次放宽：允许各 channel 不同（`sameChannels=0`）→ 换更简单的 tree pattern → 允许更差的 `typeIntra`/`typeInter` → 允许 crossNic（进出不同 NIC，`NCCL_CROSS_NIC`）→ 降一档速度重来。
4. 有解后进入**第二个 pass**：`ncclTopoDupChannels` 在带宽够高时（`bwIntra >= 25`；sm90 起 `bwIntra < 50` 且已多于 4 条时不复制）把 channel 复制一倍、每条带宽减半；然后尝试升一档速度看能不能保持同样的 channel 数，凑不够就不采用，搜索预算用完或升到最高档为止。
5. 完全找不到时退化为"按 GPU 编号顺序的 1 条 ring，带宽 0.1"，并打 `Could not find a path for pattern %d, falling back to simple order`。

```mermaid
%% 图：拓扑搜索的循环：DFS 找 channel，不完美就按顺序放宽一项重搜，两个出口是完美解与用尽放宽项后的最优解
flowchart TB
  S0["<b>起点</b><br/>• 从 speedArray 取第一个 ≤ maxBw 的速度<br/>• bwIntra = bwInter = speed，sameChannels = 1"]
  S1["<b>ncclTopoSearchRec：DFS 回溯</b><br/>• 沿 type ≤ typeIntra 且余量 ≥ speed 的链路走遍所有 GPU<br/>• 每找到一条就从链路上扣带宽、记一个 channel"]
  Q1{"完美解?<br/>nChannels × bw ≥ totalBw<br/>或 time == -1"}
  RL["<b>第一个 pass：按顺序只放宽一项</b><br/>1. 允许各 channel 不同 (sameChannels = 0)<br/>2. 换更简单的 tree pattern<br/>3. 放宽 typeIntra / typeInter<br/>4. 允许 crossNic (进出不同 NIC)<br/>5. speed 降一档"]
  QANY{"放宽项用尽：<br/>有过任何解?"}
  P2["<b>第二个 pass</b><br/>• bwIntra ≥ 25 时 ncclTopoDupChannels：channel ×2、带宽 ÷2<br/>• 再试升一档速度，能保持 channel 数就采用"]
  FB["<b>退化</b><br/>• 按 GPU 编号 1 条 ring，bw 0.1<br/>• falling back to simple order"]
  OUT["<b>ncclTopoGraph</b><br/>nChannels、bwIntra/bwInter<br/>typeIntra/typeInter、intra#91;#93; GPU 顺序、inter#91;#93; NIC"]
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

结果由 `ncclTopoPrintGraph` 打出：`Pattern 4, crossNic 0, nChannels 12, bw 20.000000/20.000000, type NVL/PIX, sameChannels 1`，后面每行一个 channel 的 GPU 顺序（多机时首尾带 NET）。以 8 卡 A100 + NVSwitch 为例，GPU→NVS 链路 240 GB/s（12 条 NVLink × 20），`totalBw` 也是 240，`speedArrayIntra` 从 40 开始：每条 ring 在每条链路上扣 40，正好放下 6 条，6 × 40 = 240 命中 `nChannels*bwInter >= totalBw`，第一个 pass 就此结束；`ncclTopoDupChannels` 再把 6 条复制成 12 条、每条带宽减半；第二个 pass 试 30，每条链路最多放 8 条，凑不够 12 条，最终得到 **12 条 20 GB/s 的 ring**。这就是 A100 机器日志里常见的 `nChannels 12, bw 20.0/20.0` 的来源。

{% include anim.html name="nccl-architecture-search-steps" title="8 卡 A100 + NVSwitch 的 ring 搜索：6 条 40 GB/s 复制成 12 条 20 GB/s 的逐步演示" %}

### 3. 从节点内图到全局 ring 与 tree：connect.cc

`ncclTopoPreset`（`src/graph/connect.cc`）在第二次 AllGather 前，把本节点每个 channel 的 `intra[]` 翻译成"本 rank 在这条 ring 里的 prev/next、这条 ring 在本节点的入口 rank（`ringRecv`）和出口 rank（`ringSend`）、tree 的本节点父/子候选"，装进 `ncclTopoRanks` 发出去。

`ncclTopoPostset` 收齐所有节点后：

- **`connectRings`**：把节点 $$n$$ 的出口接到节点 $$n+1$$ 的入口，所有节点的局部路径就串成一个全局环。`NCCL_CROSS_NIC=2` 且解带 crossNic 时，奇数节点把相邻两个 channel 的 ring 交换，让相邻 ring 走不同 rail。
- **`connectTrees`**：调 `ncclGetDtree` 在**节点**之间建 double binary tree（每个节点是树的一个顶点），再把节点内的 GPU 链接进去——节点内是一条链（`intra[]` 顺序），链头（`treeToParent`）负责和父节点通信，`treeToChild0/1` 负责和两个子节点通信。日志 `Tree 0 : -1 -> 0 -> 1/8/-1` 的格式是 `up -> me -> down[0]/down[1]/down[2]`。
- **channel 复制**：`nChannels = min(MAXCHANNELS, nChannels*2)`——每个搜出来的 channel 变两个，第二份跑另一棵树（double binary tree 的两棵），ring 则完全相同。这是为什么 12 变 24。Hopper 多机且节点内带宽高时还会再翻一倍到 16 以上。
- 最后按 `NCCL_MIN_NCHANNELS` / `NCCL_MAX_NCHANNELS`（旧名 `NCCL_MIN_NRINGS`/`NCCL_MAX_NRINGS`，`ncclMinNchannels`/`ncclMaxNchannels`）和 `ncclConfig_t` 的 `minCTAs`/`maxCTAs` 裁剪或复制，`ncclBuildRings` 从 prev/next 数组重建每条 ring 并校验它确实回到起点、包含所有 rank，rank 0 打出 `Channel %02d/%02d : 0 1 2 3 …`（`src/graph/rings.cc: dumpLine`）。

以两节点、每节点 4 卡为例（**示意**），search.cc 给每个节点的是一条"NIC 进 → 4 个 GPU → NIC 出"的局部路径，`connectRings` 只做一件事——把出口接到下一个节点的入口：

![connectRings：节点 A 内 rank 0→3→2→1 走 NVLink，ringSend rank 1 经 IB（NET/1）接节点 B 的 ringRecv rank 4；节点 B 内 4→7→6→5，ringSend rank 5 经 IB 接回节点 A 的 ringRecv rank 0](/img/in-post/nccl-architecture-connect-rings.svg)

- 节点内图（search.cc 每节点一份，GPU 顺序 = `intra[]`）：两个节点都是 `NET/1 -> GPU0 -> GPU3 -> GPU2 -> GPU1 -> NET/1`。节点 A 是 `ringRecv=0`、`ringSend=1`；节点 B 的 rank = 4 + 本地 GPU 号，所以是 `ringRecv=4`、`ringSend=5`。
- `connectRings`：节点 n 的 `ringSend` 接节点 n+1 的 `ringRecv`，就是图里两条 IB 边。

日志里（rank 0 视角）拼出来的结果：

```text title='connect.cc 拼出的全局 ring：rank 0 视角的日志'
Channel 01/xx :  0  3  2  1  4  7  6  5     rings.cc: dumpLine，全局顺序
Ring 01 : 5 -> 0 -> 3                      prev=5 在另一台机器，next=3 在本机
```

一圈 8 步里 6 步走 NVLink、2 步走 IB——这就是第八章 ring 延迟公式里 `nsteps - nInterSteps` 与 `nInterSteps` 的来源。

### 4. double binary tree

`src/graph/trees.cc` 只有一百多行。`ncclGetBtree` 用位运算建一棵"叶节点和内部节点交替"的二叉树：rank 的最低置位比特决定它在第几层，父节点是把该比特清零再置高一位，两个子节点是加减半个比特。`ncclGetDtree` 用它建两棵树：偶数个节点时第二棵是第一棵的**镜像**（rank $$r$$ 映射到 $$n-1-r$$），奇数时是**平移一位**。效果是：在第一棵树里是叶子的节点，在第二棵里是内部节点，反之亦然。[《集合通信原语与代价模型》的「tree all_reduce 与 double binary tree」一节](/collective-communication-primitives-and-cost-model.html#六tree-all_reduce-与-double-binary-tree)讲过朴素二叉树的带宽只有一半（叶子只发不收或只收不发），两棵互补的树各承担一半数据，把带宽补回来——这里就是它的实现。

8 个节点时两棵树长这样（顶点是**节点**而不是 GPU；节点内 GPU 挂成链）：

![ncclGetDtree(nNodes = 8)：树 0 由 ncclGetBtree 建成，根 0；树 1 是镜像 r → 7−r，根 7；树 0 的内部节点 0 4 2 6 在树 1 里都是叶子，叶子 1 3 5 7 在树 1 里都是内部节点](/img/in-post/nccl-architecture-dtree.svg)

每个节点在一棵树里是叶子（只收或只发），在另一棵里是内部节点；两棵树各跑一半数据，两个方向的链路都被用上。

`ncclGetBtree(rank)` 的位运算，b = rank 的最低置位比特：

- 父 = `(rank ^ b) | (b << 1)`：清掉 b，再置上高一位；越界则只清掉 b，即 `rank ^ b`。
- 子 = `rank - b/2` 和 `rank + b/2`；b = 1 的 rank 是叶子，没有子。
- rank 0 是根，单独处理：没有父，只有一个子 `bit >> 1`（bit 是 ≥ nNodes 的最小 2 的幂），8 节点时就是 4。

8 个节点逐个算一遍，结果就是上图的树 0：

| rank | 二进制 | b | 父 | 子 |
|---:|:---:|---:|:---|:---|
| 0 | `000` | — | 无（根） | 4 |
| 1 | `001` | 1 | `0b000 + 0b010` = 2 | 无（叶子） |
| 2 | `010` | 2 | `0b000 + 0b100` = 4 | 1、3 |
| 3 | `011` | 1 | `0b010 + 0b010` = 2 | 无（叶子） |
| 4 | `100` | 4 | `0b000 + 0b1000` = 8，越界 → 0 | 2、6 |
| 5 | `101` | 1 | `0b100 + 0b010` = 6 | 无（叶子） |
| 6 | `110` | 2 | `0b100 + 0b100` = 4 | 5、7 |
| 7 | `111` | 1 | `0b110 + 0b010` = 6 | 无（叶子） |

表：ncclGetBtree 在 8 个节点上的计算（父 = 清掉 b 后的值 + b 左移一位）

两节点时退化为 `0 -> 1` 与 `1 -> 0`，对应第十章日志里 `Tree 0 : -1 -> 0 -> 1/8/-1`（rank 0 是第一棵树的根）和 `Tree 8 : 8 -> 0 -> …`（第二棵树里 hostB 的 8 是 rank 0 的父）。

树的深度记在 `channel->tree.depth = nRanks/nNodes - 1 + log2i(nNodes)`：节点内链的长度加节点间树的高度。8 卡 × 32 节点：$$7 + 5 = 12$$。

### 5. NCCL_GRAPH_DUMP_FILE 样例

`ncclTopoDumpGraphs` 在 `NCCL_GRAPH_DUMP_FILE` 设置时把五种图写成 XML（`ncclTopoGetXmlFromGraph`）。两机 16 卡的样例（**示意**，只保留 ring 图的前两个 channel）：

```text title='NCCL_GRAPH_DUMP_FILE 输出样例'
<graphs version="1">
  <graph id="0" pattern="4" crossnic="0" nchannels="8" speedintra="24" speedinter="24" latencyinter="0" typeintra="NVL" typeinter="PIX" samechannels="1">
    <channel>
      <net dev="0"/>
      <gpu dev="0"/> <gpu dev="1"/> <gpu dev="2"/> <gpu dev="3"/> <gpu dev="4"/> <gpu dev="5"/> <gpu dev="6"/> <gpu dev="7"/>
      <net dev="0"/>
    </channel>
    <channel>
      <net dev="1"/>
      <gpu dev="1"/> <gpu dev="0"/> <gpu dev="3"/> <gpu dev="2"/> <gpu dev="5"/> <gpu dev="4"/> <gpu dev="7"/> <gpu dev="6"/>
      <net dev="1"/>
    </channel>
    <!-- ... -->
  </graph>
  <graph id="1" pattern="1" ...> ... </graph>   <!-- tree；id 4/2 是 collnet direct/chain；id 3 是 nvls，每个 channel 只列一个 gpu（head） -->
</graphs>
```

这个文件可以改了再用 `NCCL_GRAPH_FILE` 喂回去（`ncclTopoCompute` 开头就检查它），跳过搜索。`nchannels`、`speedintra/speedinter`、`typeintra/typeinter` 会直接进调优模型——第十章会用它做实验。

## 六、transport 与 channel

### 1. 四种 transport 与选择顺序

`src/transport.cc` 里 `ncclTransports[]` 的顺序就是尝试顺序：

```cpp title='ncclTransports[]：四种 transport 的尝试顺序'
struct ncclTransport* ncclTransports[NTRANSPORTS+1] = {
  &p2pTransport,      // src/transport/p2p.cc   同机 GPU 直接读写对端显存（NVLink 或 PCIe P2P）
  &shmTransport,      // src/transport/shm.cc   同机，经主机共享内存中转
  &netTransport,      // src/transport/net.cc   跨机，经 net 插件（IB / Socket / 第三方）
  &collNetTransport,  // src/transport/coll_net.cc  跨机，交换机内归约（IB SHARP）
  &profilerTransport  // 不是真 transport
};
```

`selectTransport` 对一对 (self, peer) 按顺序调各 transport 的 `canConnect`，第一个说行的就用。三个 `canConnect` 各看什么：

1. P2P：依赖[第四章](#四路径计算path-type-与带宽)的 `ncclTopoCheckP2p`，也就是路径类型是否在 `NCCL_P2P_LEVEL` 以内。
2. SHM：要求同 host（`hostHash` 相同）且没有设 `NCCL_SHM_DISABLE`。
3. NET：总是可以。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：selectTransport 对一对 rank 依次问三个 canConnect，第一个回答可以的就用
flowchart TB
  Q1{"<b>P2P</b><br/>同一台机器、路径类型 ≤ NCCL_P2P_LEVEL<br/>且 cudaDeviceCanAccessPeer？"}
  Q2{"<b>SHM</b><br/>没设 NCCL_SHM_DISABLE、同一个 hostHash<br/>且两个 rank 能看到同一个 /dev/shm？"}
  T1["<b>P2P</b><br/>日志 via P2P/CUMEM、P2P/indirect"]
  T2["<b>SHM</b><br/>日志 via SHM/direct/direct"]
  T3["<b>NET</b><br/>日志 via NET/IB/0/GDRDMA"]
  Q1 -->|"是"| T1
  Q1 -->|"否"| Q2
  Q2 -->|"是"| T2
  Q2 -->|"否：跨机，或容器各有各的 /dev/shm"| T3
```

所以同机默认 P2P，P2P 不行（跨 root complex 且没放宽 `NCCL_P2P_LEVEL`）落 SHM，跨机 NET。每个 transport 有 `send`/`recv` 两个 `ncclTransportComm`，各含 `setup`（分配 buffer、准备连接信息）、`connect`（拿到对端信息后建立连接）、`proxyProgress`（proxy 线程的推进函数，只有 NET/CollNet 有实质内容）等回调。

日志里每条连接一行，格式随 transport（`src/transport/p2p.cc` / `shm.cc` / `net.cc` 的 `INFO(NCCL_INIT|…)`）：

| 日志行 | 含义 |
|---|---|
| `Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM` | 同进程内是 P2P/direct pointer<br/>多进程用 cuMem 导出句柄<br/>老路径是 P2P/IPC |
| `Channel 00/0 : 0[0] -> 2[2] via P2P/indirect/1[1]` | NVB：经 GPU1 中转 |
| `Channel 00 : 0[0] -> 4[4] via SHM/direct/direct` | 经共享内存；CE 表示用 copy engine 搬 |
| `Channel 00/0 : 7[7] -> 8[0] [send] via NET/IB/0/GDRDMA` | 经 IB 设备 0，开了 GPUDirect RDMA |
| `Channel 00/0 : 15[7] -> 0[0] [receive] via NET/IB/0/GDRDMA` | 同上，接收方向 |
| `Channel 00/0 : 3[3] -> 8[0] [send] via NET/IB/0(1)/GDRDMA` | PXN：经 rank 1 的 proxy 用它的 NIC 0 |

Table: 日志里的连接行：P2P、SHM、NET/IB/GDRDMA、PXN

`%d[%d]` 是 `rank[nvmlDev]`。没有 `/GDRDMA` 后缀就是数据要经主机内存——这是"多机远差于单机"时第一个要查的字样。

NVLS（`src/transport/nvls.cc`）不在这个数组里，它不是点对点 transport：`ncclNvlsInit` 检查 `NCCL_NVLS_ENABLE`（默认 2 = 自动）、驱动是否有 `cuMulticastCreate`、设备是否 `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED`，然后 `ncclNvlsSetup` 用 CUDA 的 multicast object 建一块所有 GPU 共享的多播地址空间，NVSwitch 在这块地址上做归约与广播。CollNet 同样单独走 `ncclCollNetSetup`，需要 collnet 插件（SHARP）且节点数 ≥ `NCCL_COLLNET_NODE_THRESHOLD`（默认 2）。

### 2. 连接何时建立：lazy connect

2.28 默认 `comm->runtimeConn = cuMemSupport && NCCL_RUNTIME_CONNECT(默认 1)`。开着时，`initTransportsRank` 只对每个 channel 调 `setupChannel`（分配 channel 结构、填 ring 的 userRanks），**不**建 ring/tree 连接；`ncclNvlsSetup`、`ncclCollNetSetup` 也只做资源准备。真正的 `ncclTransportRingConnect` / `ncclTransportTreeConnect` / `ncclNvlsTreeConnect` / `ncclTransportPatConnect`（`src/transport/generic.cc`）在**第一次有集合操作用到该算法时**才调——`ncclPrepareTasks` 发现 `comm->initAlgoChannels[algo] == false` 就标记 `algoNeedConnect`，`groupLaunch` 在 `ncclCollPreconnect` 里补建。所以日志里 `Connected all rings, use ring PXN 0 GDR 1` 和 `Connected all trees` 出现在 `Init COMPLETE` 之后、第一次 all_reduce 之前，是正常的；第一次 all_reduce 比后面慢几十到几百毫秒也是正常的（这对 PyTorch 侧的 timeout 有影响，[《PyTorch 的通信栈》的「错误处理与超时」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#八错误处理与超时watchdog-与-abort-hook)会提）。

```mermaid
%% 图：lazy connect：Init COMPLETE 时还没有 ring 连接，第一次 all_reduce 在 groupLaunch 里补建，之后的调用直接启动 kernel
sequenceDiagram
  participant App as 训练进程（主线程）
  participant Init as ncclCommInitRank
  participant G as groupLaunch
  participant GPU as GPU kernel
  App->>Init: ncclCommInitRank
  Init-->>App: Init COMPLETE（每个 channel 只做了 setupChannel）
  App->>G: 第一次 ncclAllReduce，选中 Ring
  Note over G: ncclPrepareTasks 看到 initAlgoChannels[Ring] == false，标记 algoNeedConnect
  G->>G: ncclCollPreconnect → ncclTransportRingConnect，打出 Connected all rings
  G->>GPU: 启动 kernel（这一次多花几十到几百毫秒）
  App->>G: 第二次 ncclAllReduce
  G->>GPU: 连接已在，直接启动 kernel
```

send/recv 的连接则一直是按需的：`ncclSend/ncclRecv` 第一次碰到某个 peer 时，`p2pTaskAppend` 把 `connectSend/connectRecv[peer]` 的位图置上，`groupLaunch` 通过 `ncclP2PPreconnectFunc` → `ncclTransportP2pSetup` 建立。

### 3. channel 是什么

一个 channel（`struct ncclChannel`，`src/include/comm.h`；设备侧 `ncclDevChannel`）拥有：

- **一条 ring 与一棵 tree 的拓扑**：`ring.prev/next/userRanks`、`tree.up/down[3]`，以及 `collnetDirect`、`collnetChain`、`nvls` 结构（`src/include/device.h`）。
- **到每个 peer 的连接**：`peers[peer]->send[NCCL_MAX_CONNS]` / `recv[NCCL_MAX_CONNS]`，每个 `ncclConnector` 里是 `ncclConnInfo`：三种协议各一块 buffer（`buffs[NCCL_NUM_PROTOCOLS]`）、`head`/`tail` 两个 64 位计数器、`connFifo`（GPU 告诉 proxy 每一步多少字节）。连接是**每 channel、每 peer、每方向**独立的。
- **kernel 里的一个 block**：`ncclLaunchKernel` 的 grid 是 `countOneBits(plan->channelMask)`，每个 block 在 `ncclKernelMain` 里用 `channelMask` 算出自己的 `channelId`，把该 channel 的结构拷进 shared memory，然后只沿这条 ring/tree 工作。
- **一份 proxy 工作**：跨机时每个 channel 在 proxy 线程里有自己的 `ncclProxyArgs`，独立推进。

所以 channel 是 NCCL 的**并行度单位**：一次 all_reduce 的 S 字节被切成 nChannels 份，每份在自己的 ring 上独立跑完整个算法，互不同步。它同时也是**资源单位**：每个 channel 每个 peer 每方向的 buffer 是 Simple 4 MiB + LL 512 KiB + LL128 约 4.7 MiB（`DEFAULT_BUFFSIZE`、`DEFAULT_LL_BUFFSIZE`、`DEFAULT_LL128_BUFFSIZE`，`src/init.cc`），32 个 channel 的 ring 就是 32 × 2 方向 × 约 9 MiB ≈ 600 MiB 显存。这是 `NCCL_MAX_NCHANNELS` 除了性能之外的另一个用途。

![channel 1 到 rank next 的发送连接（P2P）：主机内存、本卡显存与对端显存里的对象](/img/in-post/nccl-architecture-channel-objects.svg)

**说明**：

- CPU 侧找到一条连接的路径是 `comm->channels[1].peers[next]->send[0].conn`，`next` 就是 `ring.next`。`peers` 里还有 Collnet 与 NVLS 的项，图里省略。
- kernel 用的是显存里的另一份：`ncclDevChannelPeer` 只留 `ncclConnInfo`，不带 `transportComm`、`proxyConn` 这些只有 CPU 用的字段。`ncclDevChannel.peers` 也是指针数组，图里直接连到它的 `[next]` 一项指向的对象。
- 图的下半部分是没走 copy engine、也没开 P2P read 的 P2P 连接：发送端的 `head` 在本卡，`tail` 与 Simple buffer 在对端。接收端的 `ncclConnInfo` 反过来，`tail` 与 buffer 在本卡，`head` 指向发送端。
- 跨机（NET）时 `connFifo` 指向主机内存里的 8 项数组；上面这种 P2P 连接的 `connFifo` 是空指针。

### 4. nChannels 怎么定

三层决定：

1. **图搜索**给出 ring 的 `nChannels`（第五章，由节点内带宽 / 每 channel 速度决定，A100 NVSwitch 是 12）。
2. **`ncclTopoPostset`** 翻倍（12 → 24），Hopper 多机可能再翻倍，然后被 `NCCL_MAX_NCHANNELS`/`maxCTAs` 截断、`NCCL_MIN_NCHANNELS`/`minCTAs` 补齐。这是 `comm->nChannels`，日志 `%d coll channels, %d collnet channels, %d nvls channels, %d p2p channels, %d p2p channels per peer` 的第一个数。NVLS 的 channel 数另算（`NVLS_NCHANNELS_SM90 = 16`，`NCCL_NVLS_NCHANNELS` 覆盖）；p2p 的 channel 数是 `ncclTopoComputeP2pChannels` 按 NVLink 带宽 / 每 NIC 2 条算出后向上取 2 的幂（`NCCL_MIN_P2P_NCHANNELS`/`NCCL_MAX_P2P_NCHANNELS`）。
3. **执行期按消息大小缩减**：`topoGetAlgoInfo`（`src/enqueue.cc`）从 `comm->nChannels` 开始，`while (nBytes < nc * nt * threadThreshold) nc--`。`nt` 是该算法×协议的最大线程数（Simple 512 或 256、LL 512、LL128 640，`NCCL_NTHREADS`/`NCCL_LL128_NTHREADS` 覆盖），`threadThreshold` 是每线程至少要分到的字节数（`NCCL_LL_THREAD_THRESHOLD = 8`，LL128 8，Simple 64，ring+LL 再乘 nRanks；`NCCL_THREAD_THRESHOLDS` 覆盖）。Simple 一个 channel 至少要 512 × 64 = 32 KB 才值得开——1 MB 的消息最多用 32 个 channel，64 KB 只用 2 个。channel 数够小之后再减线程数。LL 一个 channel 只要 512 × 8 = 4 KB，同样 64 KB 可以用 16 个。日志 `AllReduce: 65536 Bytes -> Algo Tree proto LL channel{Lo..Hi}={0..15}` 里的 `channel{Lo..Hi}` 就是这一步的结果。

以 8 卡 A100 + NVSwitch、Ring + Simple 为例，三层依次是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：8 卡 A100 上 nChannels 的三层决定：搜出 12 条、Postset 翻倍到 24、环境变量裁剪，执行期再按消息大小缩
flowchart TB
  A["<b>图搜索（第五章）</b><br/>ring 图 nChannels = 12，每条 20 GB/s"]
  B["<b>ncclTopoPostset</b><br/>12 × 2 = 24，即 comm->nChannels"]
  C["<b>裁剪（只在设置了时）</b><br/>• NCCL_MAX_NCHANNELS / maxCTAs：截断<br/>• NCCL_MIN_NCHANNELS / minCTAs：补齐"]
  D{"<b>执行期 topoGetAlgoInfo</b><br/>Ring + Simple：nt = 512，每线程至少 64 B<br/>nBytes &lt; nc × 32 KB 时 nc 减 1"}
  E1["<b>1 MB 的 all_reduce</b><br/>1 MB ≥ 24 × 32 KB，24 个 channel 全用"]
  E2["<b>64 KB 的 all_reduce</b><br/>缩到 2 个 channel"]
  A --> B --> C --> D
  D -->|"大消息"| E1
  D -->|"小消息"| E2
```

### 5. buffer 与 NCCL_STEPS

每条连接的 Simple buffer（默认 4 MiB，`NCCL_BUFFSIZE` 覆盖）被切成 `NCCL_STEPS = 8` 个 slot，每个 512 KiB。三方的约定只有三条：

1. 发送方写第 `step % 8` 个 slot，写完把 `tail` 加一。
2. 接收方看到 `tail` 前进就读那个 slot，读完把 `head` 加一。
3. 发送方要等到 `step < head + 8` 才能写——也就是空闲 slot 数 = `head + 8 − tail`。

这里的「加一」按一次写一个 slot（`sliceSteps` = 1）说。Ring + Simple 的 all_reduce 一次写 2 个 slot（`ALLREDUCE_SLICESTEPS` = `NCCL_STEPS / 4`），`tail`、`head` 每次加 2，写之前要等 `step + 2 ≤ head + 8`。

![一条连接的 Simple buffer：8 个 slot 与 head 和 tail 计数器，head = 2、tail = 5 时 slot 2 到 4 在飞、slot 5 起可写](/img/in-post/nccl-architecture-steps-fifo.svg)

这是一个深度为 8 的流水线：任意时刻最多 8 个 slot 在飞。跨机时 proxy 线程也按同样的 `head`/`tail` 协议与 GPU 交互（[第九章](#九执行期enqueuekernel-与-proxy)）。`NCCL_BUFFSIZE` 调大只对"链路带宽 × 往返延迟 > 8 × 512 KiB"的场景有意义，比如长距离 RoCE；一般不动。

> [!NOTE] Java 经验参照：环形缓冲与 head / tail
> 这正是 `ArrayBlockingQueue` 的结构：固定容量的数组、两个单调前进的下标、生产者在队满时等待、消费者取走后让出一格。NCCL 这里的 `head` / `tail` 也是单调递增的 64 位计数，取模才得到数组下标，所以不需要"区分空与满"的技巧。对不上的地方有两处：`ArrayBlockingQueue` 用一把锁加两个条件变量让线程睡下去，NCCL 两边都是自旋（GPU 在 `waitPeer` 里转，proxy 在 `test` 里轮询），没有唤醒机制；而且这个数组不在同一个地址空间里——P2P 时它在对端显存（P2P read 时 Simple buffer 在发送端），跨机时两端各有一份（哪一端开 GDR 哪一端在显存，PXN 时发送那份在 proxy 所在的卡；否则在 pinned 主机内存，发送侧 LL 始终在主机内存），由网卡搬运，所以"入队"是一次 RDMA write，不是一次 `offer`。

### 6. 两本账：channel 数的取舍

**带宽的账**：一个 block（一个 channel）的 NVLink 吞吐是有限的——搜索给的每 channel 20 GB/s 就是经验上限，`perChMaxRingLL128Bws`/`perChMaxTreeBws` 表里也是每 channel 20–40 GB/s 量级。要把 240 GB/s 的 NVLink 或 8 张 NIC 打满，就必须有足够多的 channel。大消息时 nChannels 越大越好，直到链路饱和。

**延迟的账**：每个 channel 是一个 block，多一个 block 就多一份 shared memory 加载、多一份 `head/tail` 握手、多占一个 SM（与计算 kernel 抢）；跨机时每个 channel 是一份独立的 proxy 工作、一组独立的 QP。消息小到每 channel 分不到几十 KB 时，切分本身的固定开销超过并行收益。所以 `topoGetAlgoInfo` 按大小缩 channel。`NCCL_MIN_NCHANNELS` 抬高下限的常见后果是小消息延迟变差、以及 SM 占用增加打断计算通信重叠（[《PyTorch 的通信栈》的「async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)）。

排查时：如果 nccl-tests 曲线大消息端上不去而拓扑正确，看日志里 `coll channels` 是不是被 `NCCL_MAX_NCHANNELS` 或 `maxCTAs` 压低了；如果小消息延迟异常高，看 `channel{Lo..Hi}` 是不是被 `NCCL_MIN_NCHANNELS` 撑大了。

## 七、算法与协议

### 1. 七种算法

`src/init.cc` 定义了名字，顺序就是 `NCCL_ALGO_*` 的编号：

```cpp title='ncclAlgoStr 与 ncclProtoStr：算法与协议的名字'
const char* ncclAlgoStr[NCCL_NUM_ALGORITHMS] = { "Tree", "Ring", "CollNetDirect", "CollNetChain", "NVLS", "NVLSTree", "PAT" };
const char* ncclProtoStr[NCCL_NUM_PROTOCOLS] = { "LL", "LL128", "Simple" };
```

| 算法 | 形状 | 延迟、带宽与适用范围 |
|---|---|---|
| Tree | 节点间 double binary tree + 节点内链；all_reduce 先 reduce 到根再 broadcast 下来（`runTreeUpDown` / `runTreeSplit`） | 延迟 O(log nNodes)，带宽比 ring 低（模型里 ×0.92，Hopper 上再 ×0.85） |
| Ring | [《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)里的 ring：reduce_scatter + all_gather 各 n-1 步（`runRing`） | 带宽最优，延迟 O(n) |
| CollNetDirect | 节点内每个 GPU 直接和"head"交换，head 通过 collnet 插件（IB SHARP）在交换机里归约 | 最多 8 GPU/节点 |
| CollNetChain | 节点内是一条链，链头走 collnet | |
| NVLS | NVLink SHARP：Hopper 起，NVSwitch 内做归约；数据写到多播地址，交换机归约后多播回来 | 2.17 引入；单机直接用，多机与 collnet 组合（NVLS 节点内 + SHARP 节点间） |
| NVLSTree | 节点内 NVLS + 节点间 tree | 多机且没有 SHARP 时的 NVLS 路径 |
| PAT | Parallel Aggregated Trees（约 2.23 引入）：log 步数的 Bruck 类算法，解决大规模下 ring 的 O(n) 延迟 | 只用于 all_gather / reduce_scatter，只在每节点 1 GPU 时启用（`ncclPatEnable`: nNodes == nRanks） |

Table: 七种算法各自的形状与适用范围

哪些算法能跑哪些集合操作在 `ncclTopoTuneModel` 里写死：

- broadcast/reduce 只有 Ring；
- all_gather/reduce_scatter 只有 Ring、PAT、NVLS、CollNetDirect；
- all_reduce 除 PAT 外都可以。

总纲提到的"NVLS、PAT 的加入版本"以你手上版本的 `ncclAlgoStr` 为准——这一行 grep 一下就知道有几种。

### 2. 三种协议的机制

协议决定"一个 GPU 怎么知道对端已经写完了一块数据"。三种协议是三种同步机制，代价不同。

**Simple**（`src/device/prims_simple.h`）。数据和控制分离：发送方把数据写进对端 buffer 的一个 slot（512 KiB），然后**内存屏障**（`fence_acq_rel_sys`，系统范围的 acquire-release fence），再推进 `tail` 计数器（`st_relaxed_sys_global`）。接收方轮询 `tail`（`ld_volatile_global`），看到前进了就知道整个 slot 的数据已经可见。一次同步覆盖 512 KiB，摊销后同步开销接近零，**带宽效率 ≈ 100%**。代价是那个 fence：它要等本 GPU 之前所有的写对系统可见（跨 PCIe/NVLink/网卡），在 NVLink 上是微秒级，再加上接收方轮询到 flag 的往返，是三种协议里**延迟最高**的——NCCL 自己的调优表给 NVLink 的每步延迟就是 Simple 3.4–4.0 µs 对 LL 0.6 µs（`src/graph/tuning.cc` 的 `hwLatencies`）。

**LL**（Low Latency，`src/device/prims_ll.h`）。把 flag 和数据打包在一起：

{% raw %}
```cpp title="ncclLLFifoLine：8 字节数据 + 8 字节 flag"
union ncclLLFifoLine {
  struct { uint32_t data1; uint32_t flag1; uint32_t data2; uint32_t flag2; };  // 8 字节数据 + 8 字节 flag
  uint64_t v[2];
  int4 i4;
};
// 发送：一条 16 字节的 volatile store，数据和 flag 原子地一起落地
asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(&dst->i4), "r"((uint32_t)val), "r"(flag), "r"((uint32_t)(val >> 32)), "r"(flag) : "memory");
// 接收：反复 16 字节 volatile load，直到两个 flag 都等于期望值
do {
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(data1), "=r"(flag1), "=r"(data2), "=r"(flag2) : "l"(&src->i4) : "memory");
} while ((flag1 != flag) || (flag2 != flag));
```
{% endraw %}

16 字节的 store 在 GPU 上是原子的，所以接收方看到 flag 对了，同一行里的 8 字节数据一定也对了——**不需要 fence**，也不需要单独的 `tail` 往返。发送方仍按 `head` 流控：`waitSend` 等到 `head + 8 > step` 才写下一个 slot。flag 就是 step 编号（`NCCL_LL_FLAG(step+1)`），单调递增，接收方不必清零。代价显而易见：每 16 字节只有 8 字节是数据，**带宽效率 50%**。它是**延迟最低**的协议，用于小消息。`ncclLLFifoLine` 的注释还解释了 flag 为什么放在数据**后面**：网络可能不是原子地送达 16 字节，但 IB/RDMA 保证 8 字节原子、socket 保证顺序，flag 在后就不会"flag 到了数据没到"。

**LL128**（`src/device/prims_ll128.h`）。LL 的思路，但把粒度放大到 128 字节：一个 warp 的 8 个线程各持 16 字节组成一个 128 字节的 line，其中 **120 字节数据 + 8 字节 flag**（`NCCL_LL128_LINESIZE 128`、`NCCL_LL128_DATAELEMS 15`，即 15 个 8 字节数据 + 1 个 8 字节 flag；`flagThread = (tid % 8) == 7`，每 8 个线程里第 8 个的高 8 字节存 flag）。接收方只检查 flag 那 8 字节。这依赖一个硬件保证：**128 字节的写在 NVLink 上按顺序、整体可见**——flag 可见时同一 line 的 120 字节一定可见。PCIe 不给这个保证，所以两张 GPU 直接通信时，LL128 只在 NVLink 路径上启用。发送到网络时 GPU 写的是 proxy 的 buffer，要求 GPU 到网卡的路径不经过 CPU（完整条件见[「哪些组合会被禁用」一节](#4-哪些组合会被禁用)），buffer 在 sysmem 时 proxy 要逐 line 检查 flag（`sendProxyProgress` 里对 LL128 的特殊处理）。**带宽效率 120/128 = 93.75%**（调优模型用 0.92），延迟介于 LL 和 Simple 之间。节点内 P2P 时发送方不做 fence、也不写 `tail`，接收方只认 flag；只有连接带 `connFifo`（走 proxy / 网络）时，`postSend` 才在每个 step 末尾做一次 `__threadfence`（Hopper 上 `__threadfence_system`）再推 `tail`，让 proxy 知道这个 slot 可以发。发送方和 LL 一样按 `head` 流控（`waitSend`）。比 Simple 便宜的原因是数据自身带 flag，接收方不用等一次 `tail` 往返。

两种"数据自带 flag"的 line 布局对照如下——效率 50% 与 93.75% 就是从格子数直接读出来的：

![LL 与 LL128 的 line 布局：LL 一行 16 B 依次是 data1、flag1、data2、flag2，数据占 50%；LL128 一行 128 B 由一个 warp 里 8 个线程各 16 B 拼成，120 B 数据加 t7 高 8 B 的 flag，占 93.75%](/img/in-post/nccl-architecture-ll-lines.svg)

- LL 的接收方：16 B volatile load，直到 flag1 == flag2 == 期望值；flag 在数据之后，网络上 8 B 原子/有序送达也不会出现"flag 到了数据没到"。
- LL128 的接收方只查 F；依赖 NVLink 上 128 B 写整体按序可见，PCIe 不给这个保证，所以节点内 LL128 只在 NVLink 路径上启用。

### 3. 效率与延迟排序

| 协议 | 有效载荷 | 同步方式 | 延迟 | 带宽 | 典型消息区间（非实测，以 tuning 表为准） |
|---|---|---|---|---|---|
| LL | 8/16 = 50% | 16 B 原子 store 自带 flag，无 fence | 最低 | 最低 | 几十 KB 以下 |
| LL128 | 120/128 ≈ 94% | 128 B line 自带 flag，NVLink 顺序保证 | 中 | 接近 | 几十 KB ～ 几十 MB（NVLink 节点内常是默认） |
| Simple | ≈ 100% | 512 KiB slot + fence + head/tail | 最高 | 最高 | 大消息；PCIe / 网络路径上的默认 |

Table: 三种协议的有效载荷、同步方式、延迟与带宽

调优表里的硬件延迟常数（`hwLatencies`，微秒，NVLink 上 Ring 的 LL/LL128/Simple）是 0.6 / 1.9 / 3.4；PCIe 上 1.0 / 2.5 / 5.7；网络上 2.7 / 4.0 / 14.0——这是"每一步"的延迟，ring 要乘 $$2(n-1)$$。

### 4. 哪些组合会被禁用

`ncclTopoTuneModel` 最后有一段 enable/disable 逻辑，决定 `comm->bandwidths[coll][algo][proto]` 是否被清零（清零 = 永不选）：

- `NCCL_PROTO` / `NCCL_ALGO` 环境变量：`parseList` 支持 `ring,tree`、`^LL128`（排除）、`allreduce:tree;broadcast:ring`（按集合操作分别指定）。rank 0 会打 `NCCL_ALGO set by environment to …` 和一张 `Enabled NCCL Func/Proto/Algo Matrix`。
- **LL128 默认"条件启用"**（`protoEnable = 2`）：要求节点内路径类型 ≤ `NVB`（必须是 NVLink）、节点间路径类型 ≤ `PXB`（Hopper 起放宽到 `PXN`/`P2C`，`NCCL_LL128_C2C`）、所有 GPU 计算能力相同且 ≥ 7.0。**纯 PCIe 机器上 LL128 是关的**。
- 剩下的清零规则按"谁依赖什么"分两类：
  - 算法整行清零：单机禁 NVLSTree；没有 collnet 插件时禁 CollNetDirect 与 CollNetChain，多机的 NVLS 也一起禁；没有 NVSwitch 时禁 CollNetDirect。
  - 只保留 Simple 一列：NVLS、NVLSTree、CollNetDirect、CollNetChain、PAT 这五种算法的 LL / LL128 组合一律为 0（collnet 那两行的源码注释只有一句 `Not used`）。

把这些判定按 all_reduce 串起来，就是"初始化的拓扑输入 → 执行期候选集"的决策链（第八章的手算只在候选集里比大小）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：算法 / 协议候选集的决策链：Ring、Tree、LL、Simple 总是可用，三道门决定 LL128、NVLS、CollNet 能不能加
flowchart TB
  IN["<b>输入与起点</b><br/>• 输入：typeIntra / typeInter、有无 NVS、nNodes、collnet 插件、计算能力<br/>• 起点：Ring、Tree、LL、Simple 总是可用，三道门决定还能加什么"]
  Q128["门 1  typeIntra ≤ NVB 且 typeInter ≤ PXB (Hopper 起 PXN/P2C)<br/>且各 GPU 计算能力相同且 ≥ 7.0 ?"]
  QNVS["门 2  有 NVSwitch、Hopper 起、驱动支持 cuMulticast ?"]
  QN1["nNodes == 1 ?"]
  QCN["门 3  有 collnet 插件且 nNodes ≥ NCCL_COLLNET_NODE_THRESHOLD ?"]
  ENV["NCCL_ALGO / NCCL_PROTO 再清零一部分，rank 0 打印 Enabled Func/Proto/Algo Matrix"]
  SEL["<b>执行期候选集</b><br/>• bandwidths#91;coll#93;#91;algo#93;#91;proto#93; ≠ 0 的组合<br/>• ncclTopoGetAlgoTime 对每个候选算 T = lat × latCount + S / (1000 × bw)，取最小"]
  IN --> Q128
  Q128 -->|"是：+ Ring/Tree 的 LL128"| QNVS
  Q128 -->|"否：LL128 全为 0 (纯 PCIe、混卡)"| QNVS
  QNVS -->|"否：NVLS / NVLSTree 全为 0"| QCN
  QNVS -->|"是"| QN1
  QN1 -->|"是：+ NVLS+Simple"| QCN
  QN1 -->|"否：+ NVLSTree+Simple"| QCN
  QCN -->|"是：+ CollNetChain+Simple，有 NVSwitch 再 + CollNetDirect 与多机 NVLS"| ENV
  QCN -->|"否：CollNet 全为 0，多机 NVLS = 0"| ENV
  ENV --> SEL
  classDef q fill:#fff8e1,stroke:#f9a825;
  classDef out fill:#e8f5e9,stroke:#2e7d32;
  class Q128,QNVS,QN1,QCN q;
  class SEL out;
```

所以"NCCL 为什么不用 LL128"的答案几乎总是路径类型：日志里 `type PIX/PIX` 或 `type PHB/…` 就是原因。

## 八、调优模型：NCCL 如何估算时间

### 1. ncclTopoTuneModel：给每个组合填 lat 与 bw

这个函数（`src/graph/tuning.cc`）在初始化最后、连接建好之后调用一次，输入是四张图的 `nChannels/bwIntra/bwInter/typeIntra/typeInter`、`nRanks`、`nNodes`、计算能力档位（Volta/Ampere/Hopper/Blackwell），输出两张三维表。它的常数全在 `ncclTunerConstantsDefaults`，这里摘要：

| 常数（µs） | 硬件 | Tree | Ring | CollNetDirect | CollNetChain | NVLS | NVLSTree | PAT |
|---|---|---|---|---|---|---|---|---|
| `baseLatencies` | | {6.8,14.0,8.4} | {6.6,14.0,8.4} | 0 | 0 | 0 | 0 | 8.0 |
| `hwLatencies` | NVLINK | {0.6,1.25,4.0} | {0.6,1.9,3.4} | {-,-,3.7} | {-,-,2.8} | {-,-,25} | {-,-,25} | {-,-,4.0} |
| ^^ | PCI | {1.0,1.9,4.0} | {1.0,2.5,5.7} | {-,-,3.7} | {-,-,2.8} | 不可用 | 不可用 | {-,-,4.0} |
| ^^ | NET | {5.0,8.5,14} | {2.7,4.0,14.0} | {-,-,31} | {-,-,30} | {-,-,18} | {-,-,20.9} | {-,-,14} |

Table: ncclTopoTuneModel 的常数：基础延迟 `baseLatencies[algo][proto]` 与硬件延迟 `hwLatencies[hw][algo][proto]`（花括号里依次是 LL / LL128 / Simple，`-` 表示该协议不可用）

带宽上限的几个常数：

- `llMaxBws[cpu/gpu][nNodes 档]`（GB/s）：Volta/Intel {39, 39, 20.4}，Ampere/AMD {87.7, 22.5, 19}，Hopper {141, 45, 35}，Blackwell 翻倍。每行三个数对应 1、2、≥ 4 个节点。单机按 GPU 代际选行；多机按 CPU 选行，Intel 用第一行，AMD 用第二行
- 每 channel 上限：`perChMaxRingLL128Bws` Hopper {36.7, 36.7, 36.7}，`perChMaxTreeBws` Hopper {38.7, 41.4, 36.0}
- `nvlsEfficiency`：Hopper 0.85，Blackwell 0.74

对每个 (coll, algo, proto)，带宽这样算（`busBw` 是链路承载的流量，最后换成算法带宽）：

| 步骤 / 组合 | 怎么算 | 系数的来处 |
|---|---|---|
| 起点 | `nNodes <= 2` 或算法是 CollNet 时 `bw = graph.bwIntra`，否则 `bw = graph.bwInter`<br/>`busBw = graph.nChannels × bw` | 三节点起瓶颈在网络，所以取出节点的那份带宽；CollNet 例外，它的归约在交换机里做 |
| Ring + LL | `busBw = min(llMaxBw, busBw × 0.5)` | LL 的有效载荷 50%，另外还有一个绝对上限 `llMaxBws` |
| Ring + LL128 | `busBw = min(busBw × 0.92, nChannels × perChMaxRingLL128Bw)` | LL128 的 120/128，再受每 channel 上限约束 |
| Tree（all_reduce） | `busBw = min(busBw × 0.92, nChannels × perChMaxTreeBw)`<br/>Tree + LL 再 `min(busBw/3.8, llMaxBw)`<br/>Tree + LL128 再 `min(busBw × (单机 7/9，多机 120/128), nChannels × perChMaxTreeLL128Bw)` | 同一条链路上下两趟都要走 |
| Tree 且 pattern 退化成 `TREE`（Hopper） | 再 × 0.85 | 这种 pattern 下所有 NIC 流量都挤在第一个 GPU |
| NVLS | `intraBw = bwIntra × nvlsEfficiency × (nCh-1)/nCh × 2`<br/>`bw = min(intraBw, interBw)` | all_reduce 的两个阶段在 NVSwitch 里流水，所以乘 2 |
| PAT | 再 × 0.75 | |
| 最后换成算法带宽 | `算法带宽 = busBw × ratio`<br/>Ring / NVLS / NVLSTree 乘 `nRanks/nsteps`（all_reduce 即 $$n/(2(n-1))$$）<br/>Tree / CollNet 乘 0.5 | [《集合通信原语与代价模型》的「algbw 与 busbw」一节](/collective-communication-primitives-and-cost-model.html#七algbw-与-busbw)里那个换算的反向 |

Table: 调优表里 busBw 的折算与换成算法带宽的系数

延迟这样算（`intraLat` 取 NVLINK 或 PCI 表，`interLat` 取 NET 表再加图的 `latencyInter`，Simple 再加一次 flush 延迟）：

| 算法 | lat 的公式 | 公式里的量 |
|---|---|---|
| Ring | `base + (nsteps − nInterSteps) × intraLat + nInterSteps × interLat` | `nsteps = 2(nRanks−1)`<br/>all_reduce 的 `nInterSteps = 2(nNodes−1)`<br/>多机时 `intraLat` 至少取 netOverhead（Intel 1 µs、AMD 2 µs，Simple 再 ×3） |
| Tree | `base + 2 × ((nRanks/nNodes − 1) × intraLat + log2(nNodes) × interLat)` | 节点内一条链 + 节点间 $$\log_2$$ 层树，reduce 与 broadcast 两趟所以乘 2 |
| CollNetDirect | `base + 2 × (min(1, ppn−1) × intraLat + (ppn−1) × 0.4) + interLat` | `ppn = nRanks/nNodes`，每节点 GPU 数；0.4 µs 是源码注释里的 arity 串行化开销 |
| NVLS | `intraLat`（NVLink 档是 25 µs），多机再加 `interLat` | 式子里没有 nRanks：一次多播归约的固定开销 |
| NVLSTree | `base + intraLat + 2 × log2(nNodes) × interLat` | 节点内一步 NVLS，节点间仍是树的上下两趟 |
| PAT | `base + log2(nNodes) × interLat/3.5 + nRanks × 2.8` | 节点间是 log 项，但还留着一个与 nRanks 成正比的线性项 |

Table: 调优表里各算法 lat 的公式

rank 0 在 `NCCL_DEBUG_SUBSYS=TUNING` 下把整张表打出来，格式 `%8.1f/%6.1f` 即 `延迟/带宽`：

```text title='NCCL_DEBUG_SUBSYS=TUNING 打印的 lat / bw 表'
  Algorithm   |                    Tree                   |                    Ring                   |             CollNetDirect          |
  Protocol    |       LL |    LL128 |   Simple |       LL |    LL128 |   Simple |       LL |    LL128 |   Simple |
 Max NThreads |      512 |      640 |      512 |      512 |      640 |      512 |        0 |        0 |      640 |
    Broadcast |     ...（Broadcast/Reduce 只有 Ring 非零；AllGather/ReduceScatter 略）
    AllReduce |    15.2/ 29.1 |    31.5/ 85.9 |    64.4/110.4 |    15.0/ 50.1 |    40.6/126.2 |    56.0/137.1 |     0.0/  0.0 |     0.0/  0.0 |     0.0/  0.0 |
```

（**示意**，AllReduce 一行是按上面的公式对"8 卡 A100 单机、ring 图 12 channel × 20 GB/s"算出来的。公式里的 nChannels 是图搜索给出的 12，不是 `ncclTopoPostset` 翻倍后的 24：翻倍后的 channel 走的还是同一批链路，总带宽没有变多。Ring+Simple busBw 240 → algbw 240 × 8/14 = 137.1，lat 8.4 + 14 × 3.4 = 56.0；Tree+Simple busBw min(240 × 0.92, 12 × 24) = 220.8 → × 0.5 = 110.4，lat 8.4 + 2 × 7 × 4.0 = 64.4；Ring+LL 受 llMaxBw 87.7 限制 → 87.7 × 8/14 = 50.1。你的机器上这张表的数字会不同，但格式一样，`nccl_log_reader.py` 会直接解析它。）

### 2. ncclTopoGetAlgoTime 与执行期的选择

执行期 `getAlgoInfo`（`src/enqueue.cc`）对每个可用的 (algo, proto) 调 `ncclTopoGetAlgoTime`：

```cpp title='ncclTopoGetAlgoTime：按表估算每个组合的时间'
ncclResult_t ncclTopoGetAlgoTime(struct ncclComm* comm, int coll, int algorithm, int protocol, size_t nBytes, int numPipeOps, float* time) {
  float bw = comm->bandwidths[coll][algorithm][protocol];
  float lat = comm->latencies[coll][algorithm][protocol];
  if (bw == 0) { *time = -1.0; return ncclSuccess; }                       // 被禁用
  int logSize = log2i(nBytes>>6);
  if (algorithm == NCCL_ALGO_TREE && coll == ncclFuncAllReduce && logSize >= 0 && logSize < 23) bw *= treeCorrectionFactor[protocol][logSize];
  if (algorithm == NCCL_ALGO_RING && protocol == NCCL_PROTO_SIMPLE && comm->nNodes > 1
      && coll == ncclFuncAllReduce && nBytes/(comm->nChannels*comm->nRanks) >= 64) {
    lat *= comm->minCompCap < 80 ? 1.9 : 1.4; // Plateau effect of ring
  }
  int latCount = algorithm == NCCL_ALGO_RING ? numPipeOps : DIVUP(numPipeOps, NCCL_MAX_DEV_WORK_BATCH_COLLS);
  *time = lat * latCount + nBytes / (1000 * bw);                            // µs：bw 是 GB/s，nBytes/1000/bw
  return ncclSuccess;
}
```

`treeCorrectionFactor` 是一张 23 项的经验表（64 B 到 256 MB，按 2 的幂），中等大小时把 tree 的带宽打 0.4～0.7 的折——源码注释承认"Trees are not perfectly sticking to the model for medium sizes"。`numPipeOps` 是同一 group 里聚合的操作数：ring 每个操作都付一次延迟，tree 因为流水线每 `NCCL_MAX_DEV_WORK_BATCH_COLLS` 个才付一次。

`topoGetAlgoInfo` 取时间最小的组合，`NCCL_ALGO_PROTO_IGNORE`（-1）的跳过。如果一个都没有（比如 `NCCL_ALGO=NVLS` 但机器不支持），报 `Error : no algorithm/protocol available for function … NCCL_ALGO was set to …`——这是错误配置最直接的表现。有 tuner 插件时先让插件改 `collCostTable` 再选。

### 3. 回答核心问题

下面的手算是**简化模型**：只用上一节的基础公式，忽略 `treeCorrectionFactor` 以及与消息大小相关的协议修正（多机 Ring+Simple 的 plateau ×1.4 算进去了），目的是看清三台机器上各组合的相对位置；真实的调优表以 `NCCL_DEBUG_SUBSYS=TUNING` 打印出来的为准。

三台机器，同一个 8 卡（或 8 卡×N 节点）all_reduce，用上面的公式走一遍。所有数字都是模型输出（非实测），图的参数写明假设。

**机器一：8 卡 H100 + NVSwitch（单机）。** 可用算法：Ring、Tree、NVLS（有 NVSwitch、Hopper、`nvlsSupport`）。ring 图 nChannels = 12、bwIntra = 30：每张卡的 NVLink 是 18 × 20.6 = 370.8 GB/s，放得下 6 条 60 GB/s 的 ring，再复制成 12 条 30。NVLS 图 nChannels = 8（每 GPU 一个 head）、bwIntra = 40。

| 组合 | busBw（GB/s） | 算法带宽（GB/s） | lat（µs） | 代入 |
|---|---:|---:|---:|---|
| Ring+Simple | 360 | 205.7 | 56.0 | `12×30 = 360`，`360×8/14 = 205.7`；`8.4 + 14×3.4` |
| Ring+LL128 | 331 | 189.3 | 40.6 | `min(360×0.92, 12×36.7) = 331`；`14 + 14×1.9` |
| Ring+LL | 141 | 80.6 | 15.0 | `min(141, 360×0.5) = 141`（撞上 `llMaxBw`）；`6.6 + 14×0.6` |
| NVLS+Simple | 476 | 272.0 | 25 | `intraBw = 40×0.85×7/8×2 = 59.5`，`8×59.5 = 476`，`476×8/14 = 272.0` |

Table: 机器一（8 卡 H100 + NVSwitch）各组合的 busBw、算法带宽与延迟

带宽的账 NVLS 占优：ring 里每张卡每个方向要走 $$\frac{2(n-1)}{n}S = 1.75S$$，而且要串行走 $$2(n-1)$$ 步；NVLS 把归约交给 NVSwitch，每张卡把自己的 $$S$$ 字节交给交换机，再加上自己负责的那 $$S/8$$ 归约结果，每个方向约 $$1.125S$$，一步完成、没有逐跳等待。算法带宽因此是 272 对 206 GB/s。延迟的账 NVLS 也不差：25 µs 是一次多播归约的固定开销，而 Ring+Simple 的 14 步累计 56 µs。所以只有 Ring+LL（15.0 µs）在小消息上能赢：解 $$15.0 + S/80.6\text{e}3 < 25 + S/272\text{e}3$$ 得 $$S \lesssim 1.15\ \text{MB}$$。**模型结论：约 1.15 MB 以下 Ring+LL，以上全部 NVLS+Simple。** 这就是总纲说的"NVSwitch 机器上选了 NVLS + Simple"。

**机器二：没有 NVSwitch 的机器。** 要分两种情况，因为 LL128 的启用条件是节点内路径 ≤ NVB：

- 如果是 **NVLink 直连但没有 NVSwitch**（比如 8 张卡的 NVLink 各连几个邻居、不是任意两张都直连），`typeIntra = NVL/NVB`，NVLS 不可用（没有 NVS 节点），LL128 可用。假设是 A100 这一代，ring 图 nChannels = 4、bwIntra = 20，路径都是直连（`NVL`）：
  - Ring+LL：`min(87.7, 80×0.5) = 40`，算法带宽 22.9 GB/s，lat 15.0 µs；
  - Ring+LL128：`min(80×0.92, 4×20) = 73.6`，算法带宽 42.1 GB/s，lat 40.6 µs；
  - Ring+Simple：80，算法带宽 45.7 GB/s，lat 56 µs。

  两两求交点：约 1.3 MB 以下是 Ring+LL，1.3 ～ 8.1 MB 是 Ring+LL128，8.1 MB 以上是 Ring+Simple。DDP 的 25 MB bucket 落到 Simple，几 MB 的 TP all_reduce 落到 LL128。**这就是开头说的"没有 NVSwitch 的 NVLink 机器上选了 Ring + LL128"，它只占中间这一段。** 如果有的 GPU 对要经另一张卡转一跳（`NVB`），延迟改查 PCI 那一档，两个分界变成约 1.4 MB 和 21 MB。
- 如果是**纯 PCIe**（GPU 间只有 PCIe switch 或 CPU），`typeIntra ≥ PIX`，**LL128 被禁用**，`intraHw = PCI`，NVLS 不可用。Ring+Simple（lat 8.4 + 14×5.7 = 88 µs）对大消息，Ring/Tree+LL 对小消息。此时 Tree 的每步延迟（PCI 表 Tree Simple 4.0 < Ring 5.7）和更少的步数让 Tree 在中等消息上更有竞争力。

**机器三：32 节点 × 8 卡 = 256 rank，节点内 NVSwitch，节点间 IB。** 多机时 `bw = bwInter`，假设每张卡配一张 100 Gb/s 网卡，ring 图 nChannels = 8、bwInter = 12（一张网卡一条），NVLS 图同样是 8 条 12，Hopper。CPU 没指明，这里按 Intel 算：多机 ring 的节点内每步延迟至少取 `getNetOverhead` 的 1 µs（AMD 是 2 µs），Simple 再 ×3；LL 的带宽上限取 `llMaxBws` 里 Intel、≥ 4 节点档的 20.4。

ring 图的 `busBw = 8 × 12 = 96`；Ring 系和 NVLSTree 的算法带宽乘 `256/510`，Tree 系乘 0.5；ring 的 510 步里 62 步过网络、448 步在节点内。

| 组合 | busBw 的代入（GB/s） | 算法带宽（GB/s） | lat（µs） | lat 的代入 |
|---|---|---:|---:|---|
| Ring+Simple | 96 | 48.2 | 2400 | `8.4 + 448×max(3.4, 1×3) + 62×14`<br/>大消息再吃 ×1.4 的 plateau = 3360 |
| Ring+LL128 | `min(96×0.92, 8×36.7) = 88.3` | 44.3 | 1113 | `14 + 448×max(1.9, 1) + 62×4.0` |
| Ring+LL | `min(20.4, 96×0.5) = 20.4` | 10.2 | 622 | `6.6 + 448×max(0.6, 1) + 62×2.7` |
| Tree+Simple | `min(96×0.92, 8×36.0) = 88.3`<br/>再 ×0.85（Hopper 的 `TREE` pattern）= 75.1 | 37.5 | 204 | `8.4 + 2×(7×4.0 + 5×14)` |
| Tree+LL128 | `min(88.3×120/128, 8×29.0) = 82.8`<br/>再 ×0.85 = 70.4 | 35.2 | 116.5 | `14 + 2×(7×1.25 + 5×8.5)` |
| Tree+LL | `min(88.3/3.8, 20.4) = 20.4`<br/>再 ×0.85 = 17.3 | 8.7 | 65 | `6.8 + 2×(7×0.6 + 5×5.0)` |
| NVLSTree+Simple | `8 × min(12×0.85×7/8×2, 12) = 96` | 48.2 | 234 | `0 + 25 + 2×5×20.9` |

Table: 机器三（32 节点 × 8 卡）各组合的 busBw、算法带宽与延迟

延迟的账差了一个数量级：ring 要走 510 步，其中 62 步过网络；tree 只要节点内 7 步 + 节点间 $$\log_2 32 = 5$$ 步、再乘 2。带宽的账 ring 比 tree 好 30%（Simple 对 Simple）。NVLSTree 两头都占：节点内一次 NVLS 归约代替 7 步的链，节点间仍是 5 层的树，lat 只有 234 µs；节点内不再占 tree 那份折扣，带宽与 ring 相同，都是 48.2 GB/s。带宽相同、延迟少一个数量级，所以 **Ring 在任何大小上都不是最快的**。

剩下的是 Tree 和 NVLSTree 之间的交点：

- $$65.2 + S/8.7\text{e}3 = 116.5 + S/35.2\text{e}3$$ 得约 0.59 MB，以下 Tree+LL，以上 Tree+LL128；
- $$116.5 + S/35.2\text{e}3 = 234 + S/48.2\text{e}3$$ 得约 15.3 MB，以上是 NVLSTree+Simple（算上 `treeCorrectionFactor` 对 tree 的折扣，交点前移到约 11 MB）。

**几 MB 以内的消息走 Tree，25 MB 的 DDP bucket 和更大的梯度分片走 NVLSTree。** 这就是"跨 32 台机器时小消息选了 Tree、大消息选了 NVLSTree"。没有 NVSwitch 或关掉 NVLS（`NCCL_NVLS_ENABLE=0`）时，两百多 MB 以下仍是 Tree，再往上 Ring+LL128 的 44.3 GB/s 才追回它多付的 900 µs。

把机器三七个组合的 $$T(S)$$ 画在一张对数坐标图上，每个消息大小上最低的那条线就是 NCCL 的选择：

![机器三（32 节点 × 8 卡）各算法 × 协议的预估时间 T(S) = lat + S / (1000 × bw)，最小值依次落在 Tree+LL、Tree+LL128、NVLSTree+Simple 上](/img/in-post/nccl-architecture-tuning-curves.svg)


把三台机器的结果按消息大小摊平，就是一张"区间 → 组合"的表（交叉点都是上面几个方程解出来的模型值）：

| 机器 | 消息区间 | 模型选出的组合 | 赢在哪 |
|---|---|---|---|
| 机器一：8 卡 H100 + NVSwitch | < 约 1.15 MB | Ring+LL | 延迟 15.0 µs 最低，NVLS 那 25 µs 的固定开销还摊不掉 |
| ^^ | > 约 1.15 MB | NVLS+Simple | 算法带宽 272 GB/s，是 Ring+Simple 的 1.3 倍 |
| 机器二：有 NVLink 无 NVSwitch | < 约 1.3 MB | Ring+LL | 延迟 15.0 µs 最低 |
| ^^ | 约 1.3 ～ 8.1 MB | Ring+LL128 | 延迟比 Simple 少 15 µs，带宽只差 3.6 GB/s |
| ^^ | > 约 8.1 MB | Ring+Simple | 带宽 45.7 比 42.1 GB/s 高 |
| 机器三：32 节点 × 8 卡 | < 约 0.6 MB | Tree+LL | 65 µs，延迟最低 |
| ^^ | 约 0.6 ～ 15 MB | Tree+LL128 | 延迟 116.5 µs，带宽已是 Tree+LL 的 4 倍 |
| ^^ | > 约 15 MB | NVLSTree+Simple | 带宽 48.2 GB/s 与 ring 相同，延迟只有 234 µs |

Table: 三台机器上模型选出的算法 × 协议随消息大小的变化（简化模型，非实测）

几个决定用的是同一个公式，不同的只是输入：

- 机器一的输入里有 NVLS 图且 NVLink 延迟低；
- 机器二的输入里 `typeIntra` 决定 LL128 开不开、有没有 NVS 决定 NVLS 有没有；
- 机器三的输入里 `nNodes = 32` 让 ring 的步数项爆掉，有 NVSwitch 又让 NVLSTree 可用。

### 4. 强行 NCCL_ALGO=Ring 的代价

把上面三台机器的 Ring 与自动选择相减：

| 机器 | 消息 | 自动选择 | 强行 Ring | 结果 |
|---|---|---|---|---|
| 机器一（H100 NVSwitch） | 1 GB | NVLS+Simple 25 + 3676 = 3701 µs | Ring+Simple 56 + 4861 = 4917 µs | 慢 1.33×（带宽的账：每方向流量 1.75S 对 1.125S） |
| ^^ | 64 KB | Ring+LL 15.0 + 0.8 = 15.8 µs | Ring+LL 同上 | 无代价（本来就是 Ring） |
| 机器三（32 节点） | 25 MB | NVLSTree+Simple 234 + 519 = 753 µs | Ring+LL128 1113 + 564 = 1677 µs | 慢 2.2×（延迟的账：510 步） |
| ^^ | 64 KB | Tree+LL 65 + 7.6 ≈ 73 µs | Ring+LL 622 + 6.4 ≈ 628 µs | 慢 8.6× |
| ^^ | 1 GB | NVLSTree+Simple 234 + 20752 = 20986 µs | Ring+LL128 1113 + 22557 = 23670 µs | 慢 1.13×（消息大到延迟占不到 5%，差距收窄） |

Table: 强行 NCCL_ALGO=Ring 相对自动选择慢多少

结论：`NCCL_ALGO=Ring` 在单机 NVSwitch 上损失的是带宽（放弃了交换机内归约），在大规模多机上损失的是延迟（$$O(n)$$ 步），在这两台机器上只有单机 1 MB 以下的小消息不受影响。它在没有 NVSwitch 的机器上才没有代价：那里自动选的本来就是 Ring。它常被当作"稳定性开关"使用（排除 NVLS/CollNet 的兼容性问题、或让不同 rank 数下的浮点归约顺序一致），这时要知道付的是哪本账。同理，`NCCL_PROTO=Simple` 是在放弃小消息的延迟，`NCCL_PROTO=LL` 是在放弃一半带宽。

### 5. NCCL_ALGO / NCCL_PROTO 的语法与 tuner 插件

`parseList`（`src/graph/tuning.cc`）的语法：元素用逗号分隔，`^` 前缀表示排除，`函数名:` 前缀限定集合操作，分号分隔多组，第一组可以没有前缀。源码注释里的例子：

```text title='NCCL_ALGO / NCCL_PROTO 的按集合操作写法'
NCCL_ALGO="ring,collnetdirect;allreduce:tree,collnetdirect;broadcast:ring"
NCCL_PROTO="LL,Simple;allreduce:^LL"
NCCL_PROTO="^LL128;allreduce:LL128"
```

名字不区分大小写，必须是 `ncclAlgoStr`/`ncclProtoStr` 里的（`Tree Ring CollNetDirect CollNetChain NVLS NVLSTree PAT`；`LL LL128 Simple`），写错直接 `Unrecognized element token`。

不想改环境变量而想用自己的规则，用 **tuner 插件**：`NCCL_TUNER_PLUGIN=<so 名>`（`src/plugin/tuner.cc`），接口在 `src/include/plugin/tuner/tuner_v5.h`，只有三个函数：

```c title='tuner_v5.h 的 init 与 getCollInfo 接口'
// ext-tuner/example/nccl/tuner_v5.h（节选）
ncclResult_t (*init)(void** ctx, uint64_t commId, size_t nRanks, size_t nNodes, ncclDebugLogger_t logFunction,
                     ncclNvlDomainInfo_v5_t* nvlDomainInfo, ncclTunerConstants_v5_t* constants);
ncclResult_t (*getCollInfo)(void* context, ncclFunc_t collType, size_t nBytes,
                            int numPipeOps, float** collCostTable, int numAlgo, int numProto,
                            int regBuff, int* nChannels);
ncclResult_t (*finalize)(void* context);
```

`init` 拿到的 `constants` 就是上面那张 `ncclTunerConstantsDefaults`，插件可以改它（比如把某个 `hwLatencies` 改成你实测的）；`getCollInfo` 拿到 NCCL 已经算好的 `collCostTable[algo][proto]`（就是 `ncclTopoGetAlgoTime` 的输出），可以改任何一格、或直接把不想要的置为 `NCCL_ALGO_PROTO_IGNORE`，还可以返回 `nChannels`。`ext-tuner/example/` 是一个读 CSV 配置的完整实现，`nccl_tuner.conf` 的每一行是 `collective_type,min_bytes,max_bytes,algorithm,protocol,channels,nNodes,nRanks,numPipeOps,regBuff`——按消息大小区间指定算法协议。它比环境变量精细得多，也是[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)调优时"先测出曲线、再把交叉点写进配置"的落地方式。

## 九、执行期：enqueue、kernel 与 proxy

### 1. 从 ncclAllReduce 到任务队列

`ncclAllReduce`（`src/collectives.cc`）填一个 `ncclInfo` 然后调 `ncclEnqueueCheck`（`src/enqueue.cc`）。后者的骨架：

```cpp title='ncclAllReduce 到 ncclEnqueueCheck：只是入队'
NCCLCHECK(ncclGroupStartInternal());        // 隐式 group：每个集合调用都在一个 group 里
NCCLCHECKGOTO(ncclCommEnsureReady(info->comm), ret, fail);
NCCLCHECKGOTO(ArgsCheck(info), ret, fail);   // 参数检查：count、datatype、op、指针
INFO(NCCL_COLL,"%s: opCount %lx sendbuff %p recvbuff %p count %zu datatype %d op %d root %d comm %p [nranks=%d] stream %p", ...);
NCCLCHECKGOTO(taskAppend(info->comm, info), ret, fail);   // 只是入队
// ...
NCCLCHECK(ncclGroupEndInternal());          // 如果这是最外层 group，这里触发真正的调度与启动
```

`taskAppend` 把集合操作变成一个 `ncclTaskColl` 放进 `comm->planner.collSorter`（按大小排序），把 send/recv 变成 `ncclTaskP2p` 挂到对应 peer 上。**此时没有任何 GPU 工作发生。**如果用户没有显式 `ncclGroupStart`，`ncclGroupDepth` 从 1 减到 0，`ncclGroupEndInternal` 立刻执行 `groupLaunch`。如果在显式 group 里，就等用户的 `ncclGroupEnd`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：隐式 group 与显式 group：ncclGroupDepth 回到 0 的那一刻才 groupLaunch，之前的调用都只是入队
flowchart LR
  subgraph I["单独调用：隐式 group"]
    direction TB
    I1["<b>ncclAllReduce</b><br/>ncclGroupStartInternal：depth 0 → 1"]
    I2["<b>taskAppend</b><br/>ncclTaskColl 进 collSorter"]
    I3["<b>ncclGroupEndInternal</b><br/>depth 1 → 0：立刻 groupLaunch"]
    I1 --> I2 --> I3
  end
  subgraph E["显式 group：两个 all_reduce"]
    direction TB
    E0["<b>ncclGroupStart</b><br/>depth 0 → 1"]
    E1["<b>ncclAllReduce(A)</b><br/>depth 1 → 2 → 1，只入队"]
    E2["<b>ncclAllReduce(B)</b><br/>depth 1 → 2 → 1，只入队"]
    E3["<b>ncclGroupEnd</b><br/>depth 1 → 0：A、B 一起 groupLaunch"]
    E0 --> E1 --> E2 --> E3
  end
  I ~~~ E
  classDef go fill:#e8f5e9,stroke:#2e7d32;
  class I3,E3 go;
```

### 2. 聚合、选算法、分 channel

`groupLaunch`（`src/group.cc`）依次：为需要预连接的 p2p peer 建连接（异步线程）→ 对每个 comm 调 `ncclPrepareTasks` → 需要时 `ncclCollPreconnect` 补建该算法的连接 → `ncclTasksRegAndEnqueue` → `doLaunches`。

`ncclPrepareTasks`（`src/enqueue.cc`）：

1. 把任务按 (函数, 归约操作, 数据类型) 分桶。同一桶里**大小相差不到 4 倍的任务聚合**成一个 `agg` 去查调优表（`while (aggEnd->trafficBytes < 4*aggBeg->trafficBytes)`），这样一个 group 里 10 个 1 MB 的 all_reduce 按"10 个 1 MB 流水"而不是"1 个 10 MB"或"10 个独立的"来估时间——`numPipeOps` 就是这里传进去的。
2. `getAlgoInfo` → `topoGetAlgoInfo` 选出算法、协议、`nMaxChannels`、`nWarps`（第八章第 2 节、第六章第 4 节）。
3. 第一次用到某算法时标记需要连接。

{% raw %}`scheduleCollTasksToPlan` 再把任务放进 `ncclKernelPlan`：每个任务占 `channelLo..channelHi` 一段连续 channel，`calcCollChunking` 算每个 channel 每步搬多少（chunk），需要网络的生成 `ncclProxyOp`。rank 0 打 `AllReduce: %ld Bytes -> Algo %s proto %s channel{Lo..Hi}={%d..%d}`。一个 plan 就是一次 kernel 启动能装下的工作（受 `NCCL_WORK_ARGS_BYTES` 等限制），装不下就多个 plan、多次启动。{% endraw %}

### 3. 一个 kernel、nChannels 个 block

`ncclLaunchKernel`（`src/enqueue.cc`）：

```cpp title='ncclLaunchKernel：grid = nChannels 个 block'
int nChannels = countOneBits(plan->channelMask);
dim3 grid = {(unsigned)nChannels, 1, 1};
dim3 block = {(unsigned)plan->threadPerBlock, 1, 1};
// ... Hopper 起可设 cluster（NCCL_CGA_CLUSTER_SIZE）与 MEM_SYNC_DOMAIN
CUCHECKGOTO(cuLaunchKernelEx(&launchConfig, fn, nullptr, extra), ret, do_return);
```

kernel 名形如 `ncclDevKernel_AllReduce_Sum_f32_RING_LL128`（`src/device/generate.py` 生成，profiler 里看到的就是它）。`ncclKernelMain`（`src/device/common.h`）里每个 block：用 `channelMask` 算自己是第几个置位 → 得到 `channelId`；warp 0 把 `ncclKernelComm` 拷进 shared memory、warp 1 拷本 channel 的 `ncclDevChannel`、其余 warp 加载工作批（`loadWorkBatchToShmem`）；然后按 `funcId` 跳到 `RunWorkBatch<coll, ty, redop, algo, proto>::run()`，批里还有下一批就继续，直到 `nextBatchIx == -1`。**同一个 kernel 可以顺序执行多个集合操作**（一个 group 里的），这是 group 减少 kernel 启动次数的机制。

任务、channel、block 三者的映射（**示意**，一个 group 里两个 all_reduce）：

group 里的两个任务：

- A = 1 MB → `Algo Ring proto Simple channel{Lo..Hi}={0..7}`
- B = 8 KB → `Algo Tree proto LL channel{Lo..Hi}={0..1}`

![一个 group 里两个 all_reduce 合成一次 cuLaunchKernelEx，grid = 8：work batch 0 里 8 个 block 各处理 A 的 1/8，work batch 1 只有 block 0、1 各处理 B 的 1/2，其余 block 在 batch 0 后 nextBatchIx == -1 结束](/img/in-post/nccl-architecture-group-kernel.svg)

1. batch 0：8 个 block 各沿自己那条 ring 跑完整个 ring 算法，处理 A 的 1/8。
2. batch 1：只有 ch 0/1 的 block 再沿 tree 跑 B 的 1/2，其余 block 直接退出。

每个 block 的开头都一样：`channelMask` → `channelId` → 拷 `ncclDevChannel` 进 shmem → 按 batch 的 `funcId` 跳到 `RunWorkBatch<...algo,proto>::run()`。

不同 channel 之间没有任何同步——同一份数据被切成 8 份各走各的 ring，这就是第六章说"channel 是并行度单位"的含义。

### 4. 设备侧原语

`src/device/all_reduce.h` 的 `runRing` 就是[《集合通信原语与代价模型》的「ring all_reduce 的推导」一节](/collective-communication-primitives-and-cost-model.html#五ring-all_reduce-的推导)那套 ring 算法的逐字翻译：

```cpp title='all_reduce.h 的 runRing：ring 算法逐字翻译'
Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0> prims(tid, nthreads, &ring->prev, &ring->next, work->sendbuff, work->recvbuff, ...);
for (elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
  prims.directSend(offset, offset, nelem);                            // step 0：把自己的一块发给 next
  for (int j = 2; j < nranks; ++j) prims.directRecvReduceDirectSend(offset, offset, nelem);   // k-2 步：收、归约、发
  prims.directRecvReduceCopyDirectSend(offset, offset, nelem, /*postOp=*/true);               // 第 k-1 步：得到最终结果，写回并发出
  for (int j = 1; j < nranks - 1; ++j) prims.directRecvCopyDirectSend(offset, offset, nelem);  // k-2 步：all_gather 转发
  prims.directRecv(offset, nelem);                                    // 最后一块
}
```

`Primitives` 模板按 `Proto` 分派到 `prims_simple.h` / `prims_ll.h` / `prims_ll128.h`，`Fan` 说明收几路发几路（ring 是 1 收 1 发，tree 是最多 3 收 1 发）。每个原语内部是"等对端就绪（`waitPeer`/`readLL`）→ 从 recv buffer 读、与本地数据归约、写到 send buffer 或用户 buffer（`reduceCopy`）→ 通知对端（`postPeer`/flag）"。`direct` 前缀表示可能直接读写对端（或用户）buffer 而不经中转（`NCCL_P2P_READ`/`NCCL_P2P_WRITE`、`src/register/` 的注册 buffer）。

Tree 的 all_reduce（`runTreeUpDown` / `runTreeSplit`）是两段：先沿 `down[]` 收、归约、往 `up` 发（reduce），根拿到全量后再沿 `down[]` 广播。`nthreads` 在 tree 上被分成两半分别跑上行和下行（`runTreeSplit`），这是为什么 Tree 的线程数总是 `NCCL_MAX_NTHREADS`。

### 5. proxy 线程：GPU 不能驱动网卡

GPU kernel 能直接读写对端显存（P2P）、能读写主机内存（SHM），但**不能提交 RDMA 请求**——verbs 的 `ibv_post_send` 是 CPU 侧的库调用，需要 CPU 写 QP 的 doorbell（[《RDMA 与 GPUDirect》的「Work Request、Completion Queue 与轮询」一节](/rdma-and-gpudirect.html#1-work-requestcompletion-queue-与轮询)）。所以跨机时要有一个 CPU 线程替 GPU 做这件事（每个 communicator 一个），这就是 proxy。

`ncclProxyCreate`（`src/proxy.cc`）在初始化时起 `ncclProxyService` 线程（处理连接建立等控制消息，本地 rank 通过 socket/UDS 与它通话），进度线程 `ncclProxyProgress` 在第一次需要时由 service 线程创建。进度线程的主循环：

```cpp title='proxy 线程主循环：progressOps 与取新 op'
do {
  int idle = 1;
  ncclResult_t ret = progressOps(proxyState, state, state->active, &idle);   // 对每个活跃的 ProxyArgs 调其 progress 函数
  // ...
  if (idle || !state->active || (++proxyOpAppendCounter == ncclParamProgressAppendOpFreq())) {
    ret = ncclProxyGetPostedOps(proxyState, &added);                          // 从 GPU 侧 enqueue 时投递的 proxyOp 队列取新工作
    if (added == 0) sched_yield();
  }
} while ((state->stop == 0 || (state->stop == 1 && state->active)) && __atomic_load_n(proxyState->abortFlag, __ATOMIC_ACQUIRE) == 0);
```

NET transport 的 `sendProxyProgress`（`src/transport/net.cc`）对每个 channel 的每个 sub 维护三个游标 `posted`（已放给 GPU 写的 slot）、`transmitted`（已交给网卡的）、`done`（网卡已完成的），每一轮：

1. `posted < done + maxDepth` 时向前推 `posted`（`maxDepth = min(8, 16 / nsubs)`，专用、共享 buffer 用同一个式子）。ring / tree 用的专用 buffer 这一步不写 `head`；send/recv 默认用的共享 buffer 才在这一步写 `sendMem->head = base + posted − NCCL_STEPS`，告诉 GPU 有新 slot 可写；
2. 看 `recvMem->tail`（GPU 写完一个 slot 后推进），如果 `connFifo[slot].size != -1` 说明 GPU 填好了这个 slot（LL 不看 `tail`，直接逐 line 验 flag；LL128 在 sysmem 时也要逐 line 验 flag），调 `ncclNet->isend`；
3. 对 `done < transmitted` 的请求调 `ncclNet->test`，完成了就推 `done`；专用 buffer 在这一步写 `sendMem->head = base + done`，GPU 可以复用该 slot。

接收侧 `recvProxyProgress` 对称：先 `irecv` 把 slot 交给网卡，完成后（GDR 时可能还要 `iflush` 确保数据对 GPU 可见）推 `recvMem->tail` 让 GPU 去读。所有 GPU–proxy 之间的同步都靠 `head`/`tail` 这两个 64 位计数器，位于 GPU 能读写的内存里（`gdcSync` 开着时用 GDRCopy 让 CPU 直接写显存里的计数器，省一次 PCIe 往返——[《RDMA 与 GPUDirect》的「GDRCopy 与 GPUDirect 家族」一节](/rdma-and-gpudirect.html#九gdrcopy-与-gpudirect-家族)讲的 GDRCopy 用途）。

![发送侧一个 sub 的 posted、transmitted、done 与 8 个 slot 的快照](/img/in-post/nccl-architecture-proxy-cursors.svg)

**说明**：

- 画的是 ring / tree 用的专用 buffer、Simple 协议、`sliceSteps` = 1 的情形。三个游标都是 op 内的步数，加上 `base`（这个 op 的起始步）再对 8 取模才是 slot。
- 蓝色是 `done` 到 `transmitted`，等网卡完成，`requests` 里有请求句柄（发完不清，其余 slot 可能留着旧句柄，proxy 不看）；橙色是 `transmitted` 到 `tail − base`，GPU 已写完、等 `isend`；绿色到 `posted` 为止，归 GPU 写。
- slot 7 的 `size` 已经填了而 `tail` 还没推到，所以 Simple 和 LL128 下 proxy 发送前要同时看 `size != -1` 和 `tail > base + transmitted` 两个条件（LL 不看 `tail`，改为逐 line 验 flag）。
- `posted − done` = 8，窗口已满；`done` 再前进一步，slot 2 才能重新交给 GPU。专用 buffer 下 proxy 写给 GPU 的 `head` 是 `base + done`。
- 三个游标只有 proxy 读写，GPU 看到的只有 `head`、`tail` 与 `connFifo`。

{% include anim.html name="nccl-architecture-proxy-steps" title="发送侧一个 sub 的 posted、transmitted、done 的逐步演示（Tree + Simple，nsteps 缩小为 10）" %}

一个 slot 从发送端 GPU 写入到接收端 GPU 读走，五个参与者之间谁等谁：

```mermaid
%% 图：proxy 线程与 GPU kernel 的协作：一个 slot 从发送端 GPU 写入到接收端 GPU 读走，只靠 head / tail 计数器同步
sequenceDiagram
  participant GK as 发送端 GPU kernel
  participant SP as 发送端 proxy
  participant NET as 网卡 / 网络
  participant RP as 接收端 proxy
  participant RK as 接收端 GPU kernel
  Note over GK,RK: GPU 与 proxy 之间只靠 head / tail 两个 64 位计数器同步
  SP->>SP: posted++（专用 buffer 不写 head）
  RP->>NET: irecv(slot)，先把接收 slot 交给网卡
  GK->>GK: 归约后把 chunk 写进 slot
  GK->>SP: recvMem.tail++，connFifo 记下该 slot 的字节数
  SP->>NET: 轮询看到 tail 前进，isend(slot)，transmitted++
  NET->>NET: RDMA write，GDR 时直接落对端显存
  loop 每轮 progress
    SP->>NET: test(request)
  end
  NET-->>SP: 发送完成，done++
  SP->>GK: 写 sendMem.head（slot 可复用）
  NET-->>RP: test 返回接收完成，GDR 时再 iflush
  RP->>RK: recvMem.tail++（数据可读）
  RK->>RK: waitPeer 自旋看到 tail 前进，读 slot、归约、继续
  RK->>RP: head++（slot 已消费，可再 irecv）
  Note over GK,RK: 每个 channel 一份 ProxyArgs 独立推进，最多 NCCL_STEPS = 8 个 slot 在飞
```

GPU 侧的等待全部是自旋（`waitPeer`），proxy 侧的等待是 `test` 轮询——任何一环停下来，另一环就永远等着。

为什么它是 hang 和性能问题的常见源头：

- 它是**一个 CPU 线程**在为这个 communicator 的所有 channel 轮询（每个 communicator 一个，不是每张 GPU 一个）。被抢占（CPU 超卖、绑核不当、`NCCL_PROXY_CPUSET` 没设而落在忙核上）就直接表现为小消息延迟抖动和大消息带宽掉一截。`[Proxy Progress] Device %d CPU core %d` 这行日志告诉你它跑在哪个核。
- GPU 侧 kernel 在 `waitPeer` 里自旋等 `head`/`tail`，proxy 不推进它就永远等。所以"网络断了 / 对端 rank 死了 / QP 出错"在 GPU 上的表现是 kernel 自旋不退出，profiler 里是一条无限长的 `ncclDevKernel_*`——这是[《nccl-tests、调优与排障》的「hang 的分类与定位工具」一节](/nccl-tests-tuning-and-debugging-hangs.html#六hang-的分类与定位工具)里 `cuda-gdb` 看到"kernel 在自旋"的来源。
- 出错时 proxy 把 `asyncResult` 置位、打 `[Proxy Progress] … [Progress Thread]`，但 kernel 侧要靠 `abortFlag` 才会退出——`ncclCommAbort` 做的就是置这个 flag。
- `NCCL_PROXY_DUMP_SIGNAL` 可以指定一个信号，收到时 `ncclDumpProxyState` 把所有活跃 proxyOp 的游标打出来——每个 channel 停在 `posted/transmitted/done` 的哪一步，一看便知是 GPU 没写、网卡没发、还是对端没收。

节点内 P2P/SHM 不需要 proxy 推进数据，但 SHM 用 copy engine 的模式和 P2P 的某些注册路径也会用到 proxy 的控制面。

### 6. group 语义与 send/recv 配对

`ncclGroupStart/End` 的语义是"这之间的所有调用作为一个整体调度"。三个后果：

1. **聚合**：同一 comm 的多个集合操作进同一个 plan，一次 kernel 启动（第 3 节）；多个 comm（一个进程管多张 GPU）的操作并行启动。DDP 把多个 bucket 的 all_reduce 放进一个 group、多 GPU 单进程的场景都靠这个。
2. **调优时的流水线折扣**：`numPipeOps` > 1 时 tree 的延迟只算一次。
3. **send/recv 必须成对放在 group 里**。`ncclSend` 和 `ncclRecv` 各自只是入队；如果 rank A 调 `ncclSend(to B)` 时不在 group 里，`ncclGroupEndInternal` 立刻启动一个只有 send 的 kernel，这个 kernel 会在 `waitPeer` 里等 B 的接收 buffer 腾出空位；B 的接收由 B 的 `ncclRecv` 启动的 kernel 来做，而它排在同一条 stream 上、B 自己的 send kernel 之后——如果 B 也先调了 `ncclSend(to A)`，两个 send kernel 都在等对方收，两个 recv kernel 都排在它们后面，**死锁**。放在同一个 group 里，`ncclP2pSchedule`（`src/init.cc`）会把本轮所有 peer 的 send 和 recv 按固定的轮次表（每轮和一个 peer 互发互收）排进同一个 kernel 的不同 channel，同时进行，不存在"先后"。这也是为什么 `ncclSend/ncclRecv` 的连接是按 peer 懒建的，且 `p2pnChannels` 要是 2 的幂——channel 到 peer 的映射是位运算（`ncclP2pChannelForPart`）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：rank A 与 rank B 互发互收：不放进 group 时两个 send kernel 互等、recv kernel 排在后面，放进 group 时 send 与 recv 在同一个 kernel 里同时跑
flowchart LR
  subgraph N["不在 group 里：死锁"]
    direction TB
    subgraph NA["rank A 的 stream"]
      direction TB
      NA1["<b>send kernel</b><br/>等 B 腾出接收空位"] --> NA2["<b>recv kernel</b><br/>排队，启动不了"]
    end
    subgraph NB["rank B 的 stream"]
      direction TB
      NB1["<b>send kernel</b><br/>等 A 腾出接收空位"] --> NB2["<b>recv kernel</b><br/>排队，启动不了"]
    end
    NA ~~~ NB
  end
  subgraph Y["ncclGroupStart … ncclGroupEnd：正常"]
    direction TB
    subgraph YA["rank A：一个 kernel，两件事同时跑"]
      direction TB
      YA1["send 给 B"]
      YA2["从 B recv"]
    end
    subgraph YB["rank B：一个 kernel，两件事同时跑"]
      direction TB
      YB1["send 给 A"]
      YB2["从 A recv"]
    end
    YA ~~~ YB
  end
  N ~~~ Y
  classDef bad fill:#fdecea,stroke:#c62828;
  classDef good fill:#e8f5e9,stroke:#2e7d32;
  class NA1,NB1,NA2,NB2 bad;
  class YA1,YA2,YB1,YB2 good;
```

《nccl-tests、调优与排障》的 hang 分类里"send/recv 没有配对"就是第 3 条；[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)里 PyTorch 的 `batch_isend_irecv` 和 `_coalescing_manager` 就是为了把这些调用包进一个 group。

> [!NOTE] Java 经验参照：参与方必须一致的栅栏
> 用过 `CyclicBarrier(4)` 的人踩过同一个坑：只要有一方没来 `await`，或者有人按 `CyclicBarrier(3)` 构造，所有线程就一起挂在那里，栈里看不出谁错了。集合通信是同一种约束，而且更严：每个 rank 都要调这一次集合操作，而且 count 与 datatype 必须相同（NCCL 文档的原话是"Failure to do so will result in undefined behavior, including hangs, crashes, or data corruption"），调用的先后次序也要一致——本节那个 send/recv 死锁就是次序不一致的最小例子。这也是[第二章](#二初始化uniqueid-与-bootstrap)里第二次 AllGather 要对各 rank 的图取最小值的原因——参数不一致会让它们选出不同算法，等价于参与方对不上。对不上的地方是：`CyclicBarrier` 的参与方数写在构造函数里，一眼能对；NCCL 的"参与方"是分布在几十台机器上的调用序列，只能靠日志里的 `opCount` 对齐（`NCCL_DEBUG_SUBSYS=COLL` 会打每次调用的 `opCount`）。

## 十、看一看与测一测：读一份 INFO 日志

### 1. 日志格式

`src/debug.cc` 决定每行的前缀。`NCCL_DEBUG` 取 `VERSION`/`WARN`/`INFO`/`ABORT`/`TRACE`；`NCCL_DEBUG_SUBSYS` 是逗号分隔的子系统列表，可用值 `INIT COLL P2P SHM NET GRAPH TUNING ENV ALLOC CALL PROXY NVLS BOOTSTRAP REG PROFILE RAS ALL`，前缀 `^` 表示排除；默认掩码是 `INIT|BOOTSTRAP|ENV`。每个环境变量被 `NCCL_PARAM` 宏（`src/include/param.h` → `src/misc/param.cc: ncclLoadParam`）第一次读取时都会打一行 `%s set by environment to %lld`（子系统 ENV），所以 `NCCL_DEBUG_SUBSYS=ENV` 是"设的变量到底生效了没"的直接答案。`NCCL_DEBUG_FILE` 可以按 `%h`（hostname）、`%p`（pid）分文件。`~/.nccl.conf` 与 `/etc/nccl.conf`（`NCCL_CONF_FILE`）里的键值会被当成环境变量读入。

INFO 行的格式是 `hostname:pid:tid [cudaDev] NCCL INFO <消息>`。看 `tid` 能区分是谁打的：主线程、proxy service 线程、progress 线程、异步连接线程的 tid 不同，`Connected all rings` 常由另一个 tid 打出（异步预连接线程）。

### 2. 逐行解读

下面是两机 16 卡 A100 + NVSwitch + 每 GPU 一张 HDR 网卡、`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING,ENV` 下 rank 0 的关键行（**示意**，按各 `INFO()` 的格式串拼出，删去了大量重复行；`…` 是省略）：

```text title='两机 16 卡 A100 的 NCCL_DEBUG=INFO 日志逐行'
hostA:12345:12345 [0] NCCL INFO Bootstrap: Using eth0:10.0.0.1<0>
hostA:12345:12345 [0] NCCL INFO NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB … [7]mlx5_7:1/IB [RO]; OOB eth0:10.0.0.1<0>
hostA:12345:12345 [0] NCCL INFO Using network IB
hostA:12345:12345 [0] NCCL INFO ncclCommInitRank comm 0x55d0c0 rank 0 nranks 16 cudaDev 0 nvmlDev 0 busId 47000 commId 0x9a3f… - Init START
hostA:12345:12345 [0] NCCL INFO === System : maxBw 240.0 totalBw 240.0 ===
hostA:12345:12345 [0] NCCL INFO CPU/0-0 (1/2/0)
hostA:12345:12345 [0] NCCL INFO + PCI[24.0] - PCI/0-0-40000
hostA:12345:12345 [0] NCCL INFO               + PCI[24.0] - GPU/0-0-47000 (0)
hostA:12345:12345 [0] NCCL INFO                             + NVL[240.0] - NVS/0-0-0
hostA:12345:12345 [0] NCCL INFO               + PCI[24.0] - NIC/0-0-43000
hostA:12345:12345 [0] NCCL INFO                             + NET[25.0] - NET/0-0-0 (0/…/1/25.000000)
hostA:12345:12345 [0] NCCL INFO ==========================================
hostA:12345:12345 [0] NCCL INFO GPU Direct RDMA Enabled for GPU 0 / HCA 0 (distance 4 <= 5), read 1 mode Default
hostA:12345:12345 [0] NCCL INFO NVLS multicast support is not available on dev 0 (NVLS_NCHANNELS 0)
hostA:12345:12345 [0] NCCL INFO Pattern 4, crossNic 0, nChannels 8, bw 24.000000/24.000000, type NVL/PIX, sameChannels 1
hostA:12345:12345 [0] NCCL INFO  0 : NET/0-0-0 GPU/0-0-47000 GPU/0-0-4e000 GPU/0-0-87000 … GPU/0-0-ce000 NET/0-0-0
hostA:12345:12345 [0] NCCL INFO Pattern 1, crossNic 0, nChannels 8, bw 24.000000/24.000000, type NVL/PIX, sameChannels 1
hostA:12345:12345 [0] NCCL INFO comm 0x55d0c0 rank 0 nRanks 16 nNodes 2 localRanks 8 localRank 0 MNNVL 0
hostA:12345:12345 [0] NCCL INFO Channel 00/16 :    0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
hostA:12345:12345 [0] NCCL INFO Channel 01/16 :    0   3   2   1   5   4   7   6   8  11  10   9  13  12  15  14
hostA:12345:12345 [0] NCCL INFO Ring 00 : 15 -> 0 -> 1
hostA:12345:12345 [0] NCCL INFO Tree 0 : -1 -> 0 -> 1/8/-1
hostA:12345:12345 [0] NCCL INFO Tree 8 : 8 -> 0 -> 1/-1/-1
hostA:12345:12345 [0] NCCL INFO Trees [0] 1/8/-1->0->-1 [1] 1/8/-1->0->-1 … [8] 1/-1/-1->0->8 …
hostA:12345:12345 [0] NCCL INFO threadThresholds 8/8/64 | 128/8/64 | 512 | 512
hostA:12345:12345 [0] NCCL INFO   Algorithm   |                    Tree                   |                    Ring                   | …
hostA:12345:12345 [0] NCCL INFO   Protocol    |       LL |    LL128 |   Simple |       LL |    LL128 |   Simple | …
hostA:12345:12345 [0] NCCL INFO     AllReduce |    25.2/ 11.2 |    48.5/ 80.0 |    92.4/ 88.3 |    68.0/ 12.0 |    78.0/ 85.3 |   204.4/102.4 | …
hostA:12345:12345 [0] NCCL INFO 16 coll channels, 16 collnet channels, 0 nvls channels, 32 p2p channels, 32 p2p channels per peer
hostA:12345:12345 [0] NCCL INFO ncclCommInitRank comm 0x55d0c0 rank 0 nranks 16 cudaDev 0 nvmlDev 0 busId 47000 commId 0x9a3f… - Init COMPLETE
hostA:12345:12401 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM
hostA:12345:12401 [0] NCCL INFO Channel 00/0 : 15[7] -> 0[0] [receive] via NET/IB/0/GDRDMA
hostA:12345:12401 [0] NCCL INFO Connected all rings, use ring PXN 0 GDR 1
hostA:12345:12401 [0] NCCL INFO Channel 00/0 : 0[0] -> 8[0] [send] via NET/IB/0/GDRDMA
hostA:12345:12401 [0] NCCL INFO Connected all trees
hostA:12345:12345 [0] NCCL INFO AllReduce: 1073741824 Bytes -> Algo Ring proto Simple channel{Lo..Hi}={0..15}
hostA:12345:12345 [0] NCCL INFO AllReduce: 26214400 Bytes -> Algo Ring proto LL128 channel{Lo..Hi}={0..15}
hostA:12345:12345 [0] NCCL INFO AllReduce: 65536 Bytes -> Algo Tree proto LL channel{Lo..Hi}={0..15}
```

**说明**：

- **Bootstrap 与网络**：`Bootstrap: Using eth0:…` 是 bootstrap 走的接口（第二章）；`NET/IB : Using [0]mlx5_0:1/IB …` 列出 IB 插件看到的所有设备（`[序号]设备名:端口/链路层`，`[RO]` 是 relaxed ordering）；`Using network IB` 是最终选定的 net 插件——如果这里是 `Socket`，跨机性能会差一个数量级，先查 IB 插件为什么没加载。
- **拓扑打印**（`ncclTopoPrint`）：`maxBw/totalBw` 是 GPU 出口的最大/总带宽；缩进的树就是第三章的图，`PCI[24.0]` 是 Gen4 x16、`NVL[240.0]` 是 12 link × 20、`NET[25.0]` 是 HDR。GPU 后括号里是 rank，NET 后括号是 `(collSupport/asic/port/bw)`。
- **GDR 判定**：`distance 4 <= 5` 即 `PIX ≤ PXB`，开了 GPUDirect RDMA；`read 1` 表示发送方向也开。如果这里是 `Disabled … distance 8 > 5`，说明 GPU 与 NIC 跨了 root complex。
- **NVLS**：A100 上不可用，H100 上会是 `is available … (NVLS_NCHANNELS 16)`。
- **图搜索结果**：`Pattern 4`（ring）8 条、每条 24/24 GB/s、节点内 NVL、节点间 PIX、各 channel 相同。多机时 ring 要进出网卡，每张 HDR 网卡 25 GB/s，正好放一条 24，8 张网卡就是 8 条；单机没有这个限制，才是第五章的 12 条 20；每行一条 channel 的 GPU 顺序，首尾是进出 NIC（同一个，`crossNic 0`）。`Pattern 1` 是 balanced tree，channel 数被钉成和 ring 一样。
- **全局 ring**：`Channel 00/24 : 0 1 2 … 15` 是 rank 0 视角的第 0 条 ring 的完整顺序（`dumpLine`），共 16 条（8 × 2）；channel 8 与 channel 0 相同（复制）。`Ring 00 : 15 -> 0 -> 1` 是本 rank 在这条 ring 上的 prev/next——15 在另一台机器上，说明这条 ring 在这里跨机。
- **全局 tree**：`Tree 0 : -1 -> 0 -> 1/8/-1`：rank 0 是第一棵树的根（up=-1），子节点是本机的 1（节点内链的下一个）和 hostB 的 8（节点间树的子）。`Tree 8 : 8 -> 0 -> 1/-1/-1`：第二棵树里 rank 0 的父是 8——double binary tree 的镜像。`Trees` 一行是所有 channel 的汇总，格式 `[c] down0/down1/down2->me->up`。
- **channel 与阈值**：`16 coll channels … 32 p2p channels`；`threadThresholds 8/8/64 | 128/8/64 | 512 | 512` 依次是 Tree 的 LL/LL128/Simple、Ring 的 LL/LL128/Simple（Ring+LL 是 8 × 16 rank = 128）、CollNetDirect、CollNetChain。`[Proxy Progress] Device 0 CPU core 12`（本例中省略）告诉你推进网络收发的 proxy 线程落在哪个核。
- **调优表**：格式见第八章，这里是两机 16 卡的版本（`hw = NET`，`nNodes ≤ 2` 时带宽仍用 `bwIntra`）。Ring+Simple 的 204.4 µs 是 $$8.4 + (30-2) \times 6 + 2 \times 14$$——30 步里 2 步跨网络（每步 14 µs）；28 步在 NVLink 上，每步本是 3.4 µs，但多机 ring 的节点内每步至少取 netOverhead，这台是 AMD CPU，2 µs，Simple 再 ×3 就是 6 µs。Ring+LL 的 68.0（$$6.6 + 28 \times 2 + 2 \times 2.7$$）、Ring+LL128 的 78.0（$$14 + 28 \times 2 + 2 \times 4.0$$）同理，节点内每步都取 2 µs；Ring+Simple 的带宽是 $$8 \times 24 \times 16/30 = 102.4$$，这里的 8 是图的 nChannels，不是翻倍后的 16。Tree+Simple 的 92.4 µs 是 $$8.4 + 2 \times (7 \times 4.0 + 1 \times 14)$$。Ring+LL 的带宽被多机的 `llMaxBw`（AMD CPU、2 节点档 22.5）压到 12.0——这就是为什么多机 LL 只会出现在极小消息上。你的日志里以实际打印为准，`nccl_log_reader.py` 直接用它算预测。
- **连接**（`Init COMPLETE` 之后、另一个 tid）：节点内 `P2P/CUMEM`，跨机 `NET/IB/0/GDRDMA`；`Connected all rings, use ring PXN 0 GDR 1` 说明所有 ring 连接都用上了 GDR、没有用 PXN。
- **算法选择**（`TUNING` 子系统，rank 0）：1 GB → Ring+Simple 用满 16 个 channel；25 MB → Ring+LL128，预估 385 µs，Tree+LL128 是 413 µs（两机只有 2 步跨网络，ring 的延迟不吃亏）；64 KB → Tree+LL，每个 channel 分到 4 KB，正好用满 16 个。这三行就是核心问题在这台机器上的答案。

### 3. 改拓扑文件，观察决策变化

把 `NCCL_TOPO_DUMP_FILE` 导出的 XML 改一改再用 `NCCL_TOPO_FILE` 喂回去，是理解决策链最直接的实验（在单机上也能做；改的是 NCCL 对机器的**认知**，不是机器本身，所以性能结果不作数，只看日志里决策怎么变）：

| 实验 | 改动 | 预期看到 |
|---|---|---|
| 去掉 NVLink | 删掉所有 <nvlink …/> | type PIX/… 或 PHB<br/>nChannels 降到 2～4<br/>LL128 消失（Enabled 矩阵里为 0）<br/>小消息选 LL |
| 把 NIC 挪到另一个 NUMA | 把 <nic> 所在 <pci> 剪到另一个 <cpu> 下 | GPU Direct RDMA Disabled … distance 9 > 5；连接行没有 /GDRDMA |
| 把 NVLink count 减半 | count="2" → "1" | NVL[120.0]；ring nChannels 从 12 降到 6（×2 后 12） |

Table: 改拓扑文件观察 NCCL 决策变化的实验

同样，`NCCL_GRAPH_DUMP_FILE` 导出的图改 `nchannels`、`speedintra` 后用 `NCCL_GRAPH_FILE` 喂回去，可以直接看到调优表随 channel 数与带宽的变化，而不必重新搜索。

### 4. 比一比：这一层的检查清单

理论与实测有差距时，先按下面十步的顺序看日志（[《nccl-tests、调优与排障》的「决策树」一节](/nccl-tests-tuning-and-debugging-hangs.html#九决策树)会把它并入完整的决策树）：

1. `Using network` 是不是 IB（或你期望的插件）？不是 → 插件加载 / `NCCL_NET` / `NCCL_IB_HCA` / 权限。
2. `Bootstrap: Using` 的接口对不对？错 → `NCCL_SOCKET_IFNAME`（只影响 bootstrap 与 Socket 数据面）。
3. 拓扑打印里 NVL 带宽 = link 数 × 每 link？PCI 是 Gen4/5 x16？少了 → 硬件/驱动/容器把设备藏了；`nvidia-smi topo -m` 对照。
4. `GPU Direct RDMA Enabled`？连接行有 `/GDRDMA`？没有 → GPU/NIC 亲和（distance > 5）或 nvidia-peermem 没加载；确认后再考虑 `NCCL_NET_GDR_LEVEL`。
5. 节点内连接是 P2P 还是 SHM？SHM → 跨 root complex 且 `NCCL_P2P_LEVEL` 默认 PXB；或 NVML 报 P2P 不可用。
6. `Pattern 4` 的 nChannels × bw 是否接近 maxBw？type 是否 NVL？不是 → 图搜索退化；看有没有 `falling back to simple order`。
7. `coll channels` 数是否被 `NCCL_MAX_NCHANNELS` / `maxCTAs` 压低？是 → 大消息带宽上限被砍。
8. `Enabled Func/Proto/Algo Matrix`：LL128 是否为 0？NVLS 是否为 0？是 → 路径类型不满足（PIX 以上）/ 驱动不支持；不要硬开。
9. `AllReduce: N Bytes -> Algo … proto … channel{Lo..Hi}`：与调优表算出来的最小值一致？不一致 → 有 tuner 插件或 `NCCL_ALGO/PROTO` 在生效。
10. `[Proxy Progress] Device d CPU core c`：这个核是否被绑给了别的忙进程？是 → `NCCL_PROXY_CPUSET` 或调度器亲和。

## 十一、本文小结

### 1. 要点回顾

- **两段路径**：`ncclCommInitRank` 做与消息无关的决策（拓扑→路径→图→channel→调优表），`ncclAllReduce` 只查表、切 channel、启一个 kernel
- **bootstrap**：uniqueId 是 rank 0 的监听地址 + magic；TCP 环上做 AllGather；`NCCL_SOCKET_IFNAME` 只管这一段和 Socket 数据面
- **拓扑**：每 rank 探测自己的 GPU（/sys 走 PCIe 树，NVML 查 NVLink）+ net 插件报 NIC，节点内 XML 融合；`NCCL_TOPO_DUMP_FILE` 导出
- **带宽常数**：NVLink 每 link 20/20.6/40.1（A100/H100/B200），PCIe = width×speed/80（Gen4 x16 = 24），NET = Mbps/8000；都是保守估计
- **路径**：BFS，类型取沿途最差一段：LOC<NVL<NVB<C2C<PIX<PXB<P2C<PXN<PHB<SYS；`NCCL_P2P_LEVEL` / `NCCL_NET_GDR_LEVEL` 默认 PXB
- **图搜索**：在节点内找 nChannels 条每条 bw 的 ring/tree，离散速度表，两个 pass；connect.cc 拼成全局 ring 与 double binary tree，channel ×2
- **transport**：P2P → SHM → NET → CollNet 顺序尝试；NVLS 单独走 multicast；2.28 默认 lazy connect，首次用到某算法才连
- **channel**：一条 ring/tree + 每 peer 每方向的 buffer/连接 + kernel 的一个 block + 一份 proxy 工作；nChannels 由图×2、env 裁剪、按消息大小缩
- **算法**：Tree Ring CollNetDirect CollNetChain NVLS NVLSTree PAT（`ncclAlgoStr` 顺序）
- **协议**：
  - LL：8+8 字节原子 store，无 fence，50%
  - LL128：120/128，依赖 NVLink 写序，~94%；节点内路径要 ≤ NVB，跨机路径要 ≤ PXB（Hopper 起 PXN）
  - Simple：512 KiB slot + fence，≈100%
- **调优**：T = lat×latCount + S/(1000×bw)；lat = base + 步数×每步硬件延迟；bw = nCh×每 ch 带宽×协议效率×算法换算；常数在 tuning.cc
- **核心问题**：
  - NVSwitch 机：NVLS 交换机内归约，每方向流量 1.125S 对 ring 的 1.75S，延迟 25 µs 也不高 → NVLS+Simple（约 1.15 MB 以上），更小的消息 Ring+LL
  - 有 NVLink 无 NVSwitch：NVLS 不可用、LL128 可用 → 约 1.3 MB 以下 Ring+LL，到 8 MB 是 Ring+LL128，再往上 Ring+Simple；纯 PCIe：LL128 被禁 → Ring/Tree + Simple/LL
  - 32 节点：ring 510 步 vs tree 2×(7+5) 步，延迟差一个量级 → 约 15 MB 以下 Tree，以上 NVLSTree+Simple（带宽与 ring 相同，延迟 234 µs）
- **强行 Ring**：单机 NVSwitch 大消息慢约 1.3×（带宽账）；32 节点 25 MB 慢 2.2×、64 KB 慢 8.6×（延迟账）；没有 NVSwitch 的机器上本来就选 Ring，没有代价
- **执行期**：group 聚合 → 4 倍以内的任务合并查表 → 一个 kernel nChannels 个 block → 每 block 一条 ring/tree 用 primitives 收发
- **proxy**：GPU 不能 post RDMA；CPU 线程按 head/tail 与 GPU 同步，替它 isend/irecv/test；单线程、被抢占即抖动；kernel 自旋等它
- **send/recv**：必须同 group：否则 send kernel 等对端的 recv，而两边的 recv kernel 都排在自己的 send kernel 后面，启动不了 → 死锁

### 2. 排障检查项 / 决策要点

| 现象 | 先看 | 再看 |
|---|---|---|
| 多机远差于单机 | Using network 是否 IB<br/>连接行是否 /GDRDMA<br/>GDR distance | NCCL_IB_HCA、PXN、NIC 亲和、crossNic |
| 单机大消息上不去 | 拓扑打印 NVL 带宽<br/>Pattern 4 nChannels×bw<br/>coll channels 数 | NCCL_MAX_NCHANNELS / maxCTAs、是否落到 SHM |
| 小消息延迟高 | 选了什么 proto（LL128 是否被禁）；channel{Lo..Hi} 是否过大 | NCCL_MIN_NCHANNELS、proxy 线程所在核、跨 NUMA |
| NCCL_ALGO/PROTO 不生效 | ENV 子系统有没有 "set by environment"；Enabled 矩阵 | tuner 插件 NCCL_TUNER_PLUGIN 是否加载 |
| "no algorithm/protocol available" | NCCL_ALGO/PROTO 指定了机器不支持的组合 | 去掉 env 或按 ncclAlgoStr 拼写 |
| 初始化 hang | Bootstrap: Using 的接口；NCCL_COMM_ID 子网 | 防火墙、NCCL_SOCKET_IFNAME、NCCL_OOB_NET_ENABLE |
| 第一次集合操作特别慢 | 正常：lazy connect（Connected all rings 在 Init COMPLETE 之后） | PyTorch 侧 timeout 是否够 |
| kernel 长时间自旋 | proxy 是否还活着；NCCL_PROXY_DUMP_SIGNAL 看游标 | 对端 rank 是否存活<br/>网络<br/>send/recv 是否配对 |
| 决策：要不要设 NCCL_ALGO | 先用 TUNING 日志看自动选择与调优表；用 nccl-tests 扫描确认交叉点 | 再写进 tuner 配置而不是全局 env |

Table: NCCL 排障检查项与决策要点

### 3. 本篇涉及的源码与工具位置

| 主题 | 路径（NCCL 2.28.9） | 函数 / 符号 |
|---|---|---|
| 入口与初始化骨架 | `src/init.cc` | `ncclGetUniqueId`、`ncclCommInitRank`、`ncclCommInitRankDev`、`initTransportsRank`、`computeBuffSizes`、`ncclAlgoStr`、`ncclProtoStr` |
| bootstrap | `src/bootstrap.cc`、`src/misc/socket.cc` | `bootstrapNetInit`、`bootstrapGetUniqueId`、`bootstrapInit`、`bootstrapAllGather`、`bootstrapIntraNodeAllGather`；`NCCL_SOCKET_IFNAME`、`NCCL_COMM_ID`、`NCCL_OOB_NET_ENABLE` |
| 拓扑 XML | `src/graph/xml.cc`、`src/graph/xml.h` | `ncclTopoFillGpu`、`ncclTopoFillNet`、`ncclTopoTrimXml`、`ncclTopoFuseXml`、`ncclTopoGetXmlFromFile`、`ncclTopoDumpXmlToFile` |
| 拓扑图 | `src/graph/topo.cc`、`src/graph/topo.h` | `ncclTopoGetSystem`、`ncclTopoGetSystemFromXml`、`ncclTopoAddPci/Nic/Net/Cpu/NvLinks`、`ncclTopoPrint`、`ncclTopoNVLinkBw`、`topoPathTypeStr`、带宽常数；`NCCL_TOPO_FILE`、`NCCL_TOPO_DUMP_FILE`、`NCCL_TOPO_DUMP_FILE_RANK`、`NCCL_IGNORE_CPU_AFFINITY` |
| 路径 | `src/graph/paths.cc` | `ncclTopoComputePaths`、`ncclTopoSetPaths`、`ncclTopoCheckP2p`、`ncclTopoCheckGdr`、`ncclGetLevel`、`ncclTopoTrimSystem`、`ncclTopoComputeP2pChannels`；`NCCL_P2P_LEVEL`、`NCCL_P2P_DISABLE`、`NCCL_NET_GDR_LEVEL`、`NCCL_NET_GDR_READ`、`NCCL_PXN_DISABLE`、`NCCL_IGNORE_DISABLED_P2P`、`NCCL_MIN/MAX_P2P_NCHANNELS` |
| 图搜索 | `src/graph/search.cc`、`src/include/graph.h` | `ncclTopoCompute`、`ncclTopoSearchRec`、`ncclTopoDupChannels`、`ncclTopoPrintGraph`、`ncclTopoDumpGraphs`、`speedArray*`、`NCCL_TOPO_PATTERN_*`；`NCCL_GRAPH_FILE`、`NCCL_GRAPH_DUMP_FILE`、`NCCL_GRAPH_DUMP_FILE_RANK`、`NCCL_CROSS_NIC` |
| ring / tree 拼接 | `src/graph/connect.cc`、`rings.cc`、`trees.cc` | `ncclTopoPreset`、`ncclTopoPostset`、`connectRings`、`connectTrees`、`ncclMinNchannels`、`ncclMaxNchannels`、`ncclBuildRings`、`dumpLine`、`ncclGetBtree`、`ncclGetDtree`；`NCCL_MIN_NCHANNELS`、`NCCL_MAX_NCHANNELS` |
| 调优 | `src/graph/tuning.cc` | `ncclTopoTuneModel`、`ncclTopoGetAlgoTime`、`parseList`、`ncclTunerConstantsDefaults`、`treeCorrectionFactor`；`NCCL_ALGO`、`NCCL_PROTO`、`NCCL_NTHREADS`、`NCCL_LL128_NTHREADS`、`NCCL_THREAD_THRESHOLDS`、`NCCL_NET_OVERHEAD`、`NCCL_PAT_ENABLE`、`NCCL_LL128_C2C` |
| tuner 插件 | `src/plugin/tuner.cc`、`src/include/plugin/tuner/tuner_v5.h`、`ext-tuner/example/` | `ncclTunerPluginLoad`、`init`/`getCollInfo`/`finalize`、`nccl_tuner.conf`；`NCCL_TUNER_PLUGIN` |
| transport | `src/transport.cc`、`src/transport/{p2p,shm,net,coll_net,nvls,generic}.cc` | `ncclTransports[]`、`selectTransport`、`ncclTransportP2pSetup`、`ncclTransportRingConnect`、`ncclTransportTreeConnect`、`ncclTransportPatConnect`、`ncclNvlsInit`、`ncclNvlsSetup`、`sendProxyProgress`、`recvProxyProgress`；`NCCL_SHM_DISABLE`、`NCCL_NVLS_ENABLE`、`NCCL_NVLS_NCHANNELS`、`NCCL_COLLNET_ENABLE`、`NCCL_COLLNET_NODE_THRESHOLD`、`NCCL_RUNTIME_CONNECT` |
| channel 与 buffer | `src/channel.cc`、`src/include/device.h`、`src/include/comm.h` | `initChannel`、`ncclChannel`、`ncclConnInfo`、`ncclRing`、`ncclTree`、`NCCL_STEPS`、`MAXCHANNELS`、`ncclLLFifoLine`、`NCCL_LL128_*`；`NCCL_BUFFSIZE`、`NCCL_LL_BUFFSIZE`、`NCCL_LL128_BUFFSIZE` |
| enqueue | `src/enqueue.cc`、`src/collectives.cc` | `ncclEnqueueCheck`、`taskAppend`、`ncclPrepareTasks`、`getAlgoInfo`、`topoGetAlgoInfo`、`updateCollCostTable`、`scheduleCollTasksToPlan`、`calcCollChunking`、`ncclLaunchKernel`；`NCCL_CGA_CLUSTER_SIZE`、`NCCL_WORK_ARGS_BYTES` |
| group | `src/group.cc` | `ncclGroupStart/End`、`ncclGroupEndInternal`、`groupLaunch`、`ncclCollPreconnect`、`doLaunches`、`ncclGroupDepth`；`NCCL_LAUNCH_MODE` |
| proxy | `src/proxy.cc` | `ncclProxyCreate`、`ncclProxyService`、`ncclProxyProgress`、`progressOps`、`ncclProxyGetPostedOps`、`ncclProxySaveOp`、`ncclDumpProxyState`；`NCCL_PROXY_CPUSET`、`NCCL_PROXY_DUMP_SIGNAL`、`NCCL_PROGRESS_APPENDOP_FREQ`、`NCCL_PROXY_APPEND_BATCH_SIZE` |
| 设备侧 | `src/device/common.h`、`all_reduce.h`、`primitives.h`、`prims_simple.h`、`prims_ll.h`、`prims_ll128.h`、`generate.py` | `ncclKernelMain`、`loadWorkBatchToShmem`、`runRing`、`runTreeUpDown`、`runTreeSplit`、`Primitives<…>`、`waitPeer`、`postPeer`、`readLL`、`storeLL`、`flagThread` |
| 日志与参数 | `src/debug.cc`、`src/misc/param.cc`、`src/include/param.h` | `ncclDebugInit`、`ncclDebugLog`、`NCCL_PARAM`、`ncclLoadParam`、`ncclGetEnv`；`NCCL_DEBUG`、`NCCL_DEBUG_SUBSYS`、`NCCL_DEBUG_FILE`、`NCCL_CONF_FILE` |
| 较新目录 | `src/register/`、`src/scheduler/`、`src/ras/`、`src/plugin/` | 用户 buffer 注册<br/>对称内存调度<br/>RAS<br/>net / tuner / profiler / env 插件加载 |

Table: 本篇涉及的源码与工具位置

### 4. comm-probe 本篇增量：nccl_log_reader.py

**做什么**：读一份（或多个 rank 拼在一起的）`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING` 日志，提取：网络插件、bootstrap 接口、拓扑摘要（maxBw、GDR 判定）、图搜索结果（每种 pattern 的 nChannels/bw/type）、全局 ring（`Channel xx/yy`）与 tree（`Trees`）、channel 数、每条连接用的 transport、调优表（每个算法×协议的 lat/bw）、以及每次集合操作的算法协议决策。然后对每次决策，用调优表算出 NCCL 自己的预估时间，再用[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 `cost_model.py`（α-β 模型，输入《硬件互联》填的链路 α、β）算理论时间，三者并列，供[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)与 nccl-tests 实测对照。

**输入**：日志文件路径；可选 `--alpha-us`、`--beta-gbps`（给 `cost_model.py`）。**输出**：一段结构化摘要（也可 `--json`）。

关键实现（Python 3，约 90 行，正则全部对应本篇引用的 `INFO()` 格式串）：

```python title='nccl_log_reader.py 全文'
#!/usr/bin/env python3
"""nccl_log_reader.py: parse NCCL_DEBUG=INFO logs (INIT,GRAPH,TUNING) and compare with cost_model."""
import re, sys, json, argparse, collections
from cost_model import ring_allreduce_time   # 《集合通信原语与代价模型》：T = 2(n-1)α + 2(n-1)/n · S/β，单位 µs / GB/s

LINE   = re.compile(r'^(?P<host>\S+):(?P<pid>\d+):(?P<tid>\d+) \[(?P<dev>\d+)\] NCCL INFO (?P<msg>.*)$')
PATS = {   # 与源码 INFO() 格式串一一对应（文件: 函数）
  'net':      re.compile(r'^Using network (\S+)'),                                             # init.cc: commAlloc
  'boot':     re.compile(r'^Bootstrap: Using (\S+)'),                                          # bootstrap.cc: bootstrapNetInit
  'system':   re.compile(r'^=== System : maxBw ([\d.]+) totalBw ([\d.]+) ==='),                 # topo.cc: ncclTopoPrint
  'gdr':      re.compile(r'^GPU Direct RDMA (Enabled|Disabled) for GPU (\d+) / HCA (\S+) \(distance (\d+) [<>]=? (\d+)\)'),  # paths.cc
  'graph':    re.compile(r'^Pattern (\d+), crossNic (\d+), nChannels (\d+), bw ([\d.]+)/([\d.]+), type (\w+)/(\w+), sameChannels (\d)'),  # search.cc
  'comm':     re.compile(r'^comm \S+ rank (\d+) nRanks (\d+) nNodes (\d+) localRanks (\d+)'),  # init.cc
  'ring':     re.compile(r'^Channel (\d+)/(\d+) :((?:\s+\d+)+)$'),                              # rings.cc: dumpLine
  'trees':    re.compile(r'^Trees((?: \[\d+\] -?\d+/-?\d+/-?\d+->\d+->-?\d+)+)'),               # init.cc
  'nchan':    re.compile(r'^(\d+) coll channels, (\d+) collnet channels, (\d+) nvls channels, (\d+) p2p channels'),  # init.cc
  'conn':     re.compile(r'^Channel (\d+)/\d+ : (\d+)\[\d+\] -> (\d+)\[\d+\](?: \[(send|receive)\])? via (\S+)'),   # p2p.cc / net.cc
  'connshm':  re.compile(r'^Channel (\d+) : (\d+)\[\d+\] -> (\d+)\[\d+\] via (SHM\S*)'),        # shm.cc
  'connected':re.compile(r'^Connected (all rings|all trees|NVLS tree|binomial trees)(, use ring PXN (\d) GDR (\d))?'),  # generic.cc / nvls.cc
  'env':      re.compile(r'^(NCCL_\w+) set by environment to (.+)$'),                          # param.cc / tuning.cc / paths.cc
  'algohdr':  re.compile(r'^  Algorithm   \|(.*)$'),                                            # tuning.cc: ncclTopoTuneModel
  'protohdr': re.compile(r'^  Protocol    \|(.*)$'),
  'tunerow':  re.compile(r'^\s*(Broadcast|Reduce|AllGather|ReduceScatter|AllReduce) \|(.*)$'),
  'decision': re.compile(r'^(AllReduce|AllGather|ReduceScatter|Broadcast|Reduce): (\d+) Bytes -> Algo (\w+) proto (\w+) channel\{Lo\.\.Hi\}=\{(\d+)\.\.(\d+)\}'),  # enqueue.cc
}
PATTERN_NAME = {1: 'BalancedTree', 2: 'SplitTree', 3: 'Tree', 4: 'Ring', 5: 'NVLS', 6: 'CollNetDirect'}

def parse(path):
    r = collections.defaultdict(list); r['env'] = {}; r['tuning'] = {}; algos = protos = None
    for raw in open(path, errors='replace'):
        m = LINE.match(raw.rstrip('\n'))
        if not m: continue
        msg = m['msg']
        for key, pat in PATS.items():
            g = pat.match(msg)
            if not g: continue
            if key == 'env':       r['env'][g[1]] = g[2]
            elif key == 'graph':   r['graphs'].append(dict(pattern=PATTERN_NAME.get(int(g[1]), g[1]), crossNic=int(g[2]), nChannels=int(g[3]),
                                                         bwIntra=float(g[4]), bwInter=float(g[5]), typeIntra=g[6], typeInter=g[7], same=int(g[8])))
            elif key == 'ring':    r['rings'].append((int(g[1]), int(g[2]), [int(x) for x in g[3].split()]))
            elif key == 'trees':   r['trees'] = re.findall(r'\[(\d+)\] (-?\d+)/(-?\d+)/(-?\d+)->(\d+)->(-?\d+)', g[1])
            elif key == 'conn':    r['conns'].append(dict(ch=int(g[1]), src=int(g[2]), dst=int(g[3]), dir=g[4] or 'p2p', via=g[5]))
            elif key == 'connshm': r['conns'].append(dict(ch=int(g[1]), src=int(g[2]), dst=int(g[3]), dir='p2p', via=g[4]))
            elif key == 'algohdr': algos = [a for a in re.findall(r'\b(Tree|Ring|CollNetDirect|CollNetChain|NVLS|NVLSTree|PAT)\b', g[1])]
            elif key == 'protohdr':protos = list(dict.fromkeys(re.findall(r'\b(LL128|LL|Simple)\b', g[1])))   # 表按 3 个算法一块打印，每块重复协议头
            elif key == 'tunerow' and algos and protos:      # 每格 "lat/bw"，按 algos × protos 展开
                cells = re.findall(r'([\d.]+)/\s*([\d.]+)', g[2])
                tab = r['tuning'].setdefault(g[1], {})
                for i, (lat, bw) in enumerate(cells):
                    a, p = algos[i // len(protos)], protos[i % len(protos)]
                    tab[(a, p)] = (float(lat), float(bw))
            elif key == 'decision':r['decisions'].append(dict(func=g[1], bytes=int(g[2]), algo=g[3], proto=g[4], chLo=int(g[5]), chHi=int(g[6])))
            else:                  r[key].append(g.groups())
            break
    return r

def nccl_model_time_us(tab, algo, proto, nbytes):
    lat, bw = tab.get((algo, proto), (None, 0.0))    # tuning.cc: ncclTopoGetAlgoTime（忽略 treeCorrectionFactor / plateau）
    return None if not bw else lat + nbytes / (1000.0 * bw)

def report(r, alpha_us, beta_gbps):
    nranks = int(r['comm'][0][1]) if r['comm'] else None
    print(f"network={r['net'][0][0] if r['net'] else '?'}  bootstrap={r['boot'][0][0] if r['boot'] else '?'}  nRanks={nranks}  nNodes={r['comm'][0][2] if r['comm'] else '?'}")
    for g in r['graphs']:  print(f"graph {g['pattern']:<14} nChannels={g['nChannels']:<3} bw={g['bwIntra']}/{g['bwInter']} type={g['typeIntra']}/{g['typeInter']} crossNic={g['crossNic']}")
    if r['nchan']:         print(f"channels coll/collnet/nvls/p2p = {'/'.join(r['nchan'][0])}")
    via = collections.Counter(c['via'].split('/')[0] + ('/GDRDMA' if 'GDRDMA' in c['via'] else '') for c in r['conns'])
    print("transports:", dict(via), " rings:", len(r['rings']), " gdr:", [(e[0], e[1], e[3]) for e in r['gdr']][:4])
    for k, v in r['env'].items(): print(f"env {k}={v}")
    tab = r['tuning'].get('AllReduce', {})
    for d in r['decisions']:
        chosen = nccl_model_time_us(tab, d['algo'], d['proto'], d['bytes'])
        best = min(((nccl_model_time_us(tab, a, p, d['bytes']) or 1e18, a, p) for (a, p) in tab), default=(None, '?', '?'))
        ab = ring_allreduce_time(nranks, d['bytes'], alpha_us, beta_gbps) if nranks else None
        print(f"{d['func']} {d['bytes']:>12} B -> {d['algo']}+{d['proto']} ch[{d['chLo']}..{d['chHi']}] | nccl-model {chosen and round(chosen,1)} µs"
              f" (table-min {best[1]}+{best[2]} {round(best[0],1) if best[0] else '?'}) | alpha-beta ring {ab and round(ab,1)} µs")

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('log'); ap.add_argument('--alpha-us', type=float, default=3.4); ap.add_argument('--beta-gbps', type=float, default=240.0); ap.add_argument('--json', action='store_true')
    a = ap.parse_args(); r = parse(a.log)
    if a.json: print(json.dumps({k: (v if not isinstance(v, dict) or k != 'tuning' else {f: {f'{x}+{y}': z for (x, y), z in t.items()} for f, t in v.items()}) for k, v in r.items()}, default=str, indent=1))
    else: report(r, a.alpha_us, a.beta_gbps)
```

**说明**：

- `nccl-model` 是 NCCL 用自己的调优表对**它选的**组合算出的时间；
- `table-min` 是同一张表里的最小值及其组合——两者不同就说明有 `NCCL_ALGO`/`NCCL_PROTO` 或 tuner 插件在干预；
- `alpha-beta ring` 是《集合通信原语与代价模型》的模型用《硬件互联》实测的 α、β 算的 ring 理论时间——它与 `nccl-model` 的差距是"NCCL 的经验常数 vs 你机器的实际链路"，与《nccl-tests、调优与排障》里 nccl-tests 实测的差距是"模型 vs 现实"。

《PyTorch 的通信栈》往上走一层：PyTorch 是如何使用 NCCL 的。本篇讲清了 `ncclAllReduce` 返回时 kernel 只是被放进了 stream，那么框架侧的"异步"、"重叠"、"wait"到底各自意味着什么？

> **`work = dist.all_reduce(t, async_op=True)` 返回时，通信开始了吗？`work.wait()` 返回时，通信完成了吗？在此期间修改 `t` 会发生什么？**

## 十二、自测

1. `ncclCommInitRank` 与 `ncclAllReduce` 各做什么？为什么第一次集合通信特别慢？

   <details markdown="1"><summary>答案</summary>

   InitRank：bootstrap、拓扑探测、路径、图搜索、channel、调优表——所有与消息无关的决策；AllReduce：查表选算法协议、切 channel、启一个 kernel。2.28 默认 lazy connect，某个算法第一次被用到时才建 transport 连接，所以首次调用慢。

   </details>

2. LL、LL128、Simple 三种协议各怎么传数据、效率多少、各适合什么？

   <details markdown="1"><summary>答案</summary>

   LL：8 字节数据 + 8 字节 flag 一起原子 store，无 fence，50% 效率，延迟最低，小消息；LL128：128 字节里 120 字节数据，依赖 NVLink 的写序保证，约 94%，节点内只在 NVLink 路径启用，跨机要求 GPU 到网卡不经过 CPU，中等消息；Simple：512 KiB slot + fence 同步，接近 100%，延迟高，大消息。

   </details>

3. NCCL 路径类型 `LOC < NVL < NVB < C2C < PIX < PXB < P2C < PXN < PHB < SYS` 里，`NCCL_P2P_LEVEL` 与 `NCCL_NET_GDR_LEVEL` 的默认边界在哪？意味着什么？

   <details markdown="1"><summary>答案</summary>

   都是 `PXB`——路径可以经过一级（`PIX`）或多级（`PXB`）PCIe switch，只要不经过 CPU 就允许 GPU 直连 / GDR；要经过 CPU 的 root complex（`PHB`）或跨 socket（`SYS`）就不允许，数据改走主机内存（SHM / staging）。

   </details>

4. 一个 channel 是什么？nChannels 怎么定？消息小的时候 channel 数为什么会缩？

   <details markdown="1"><summary>答案</summary>

   一条 ring / tree + 每 peer 每方向的 buffer 与连接 + kernel 的一个 block + 一份 proxy 工作；由图搜索得到的条数 ×2、再被 `NCCL_MIN/MAX_NCHANNELS` 裁剪；小消息切成太多 channel 每个只剩几 KB，固定开销占比高，按消息大小缩到够用为止。

   </details>

5. proxy 线程是什么？为什么跨节点每步要经它、节点内 P2P 不用？它带来什么风险？

   <details markdown="1"><summary>答案</summary>

   GPU 不能 post RDMA 请求，NCCL 每个 comm 有一个 CPU proxy 线程按 head / tail 与 kernel 同步，替它 isend / irecv / test；节点内 NVLink P2P 由 kernel 直接读写对端显存。proxy 是单线程，被抢占（CPU 亲和不对、跨 NUMA、系统噪声）就抖动，kernel 自旋等它。

   </details>

[^q0]: 决策在 `ncclCommInitRank` 里做完、与单次消息无关：探测拓扑（`/sys` 的 PCIe 树 + NVML 的 NVLink + net 插件的 NIC）→ 计算每对设备的路径类型与带宽 → 图搜索出 nChannels 条 ring / tree → 建 transport → 用调优模型 $$T = \text{lat} \times \text{latCount} + S / (1000 \times \text{bw})$$ 为每个（算法, 协议, 消息大小）算预计时间填成表；`ncclAllReduce` 只查表选最小的（[第三](#三拓扑探测从-sys-和-nvml-到-xml-树)至[八章](#八调优模型nccl-如何估算时间)）。几个决定的账：NVSwitch 机器上 NVLS 可用——交换机内做归约，每卡每个方向的 NVLink 流量约 $$1.125S$$，ring 是 $$1.75S$$，所以约 1.15 MB 以上选 NVLS + Simple，更小的选 Ring + LL；有 NVLink 无 NVSwitch 时 LL128 可用（依赖 NVLink 的写序保证，约 94% 效率），约 1.3 ～ 8 MB 之间 Ring + LL128 最快；纯 PCIe 上 LL128 被禁（PCIe 不保证写序），只剩 Simple（带宽好、延迟高）与 LL（50% 效率、延迟低）；跨 32 台机器时 ring 要 510 步、tree 只要 $$2 \times (7 + 5)$$ 步，延迟差一个数量级，所以约 15 MB 以下选 Tree；再大就选 NVLSTree + Simple，带宽与 ring 相同，延迟只有 234 µs（[第七章](#七算法与协议)、[第八章](#八调优模型nccl-如何估算时间)）。
[^q1]: 单机 NVSwitch 上大消息慢约 1.3 倍（带宽账：ring 每个方向的 NVLink 流量是 NVLS 的约 1.6 倍）；32 节点上 25 MB 慢约 2.2 倍、64 KB 慢约 8.6 倍（延迟账：步数），1 GB 也还慢 1.13 倍；没有 NVSwitch 的机器本来就选 Ring，没有代价。详见[第七章](#七算法与协议)、[第八章](#八调优模型nccl-如何估算时间)。
