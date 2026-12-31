---
layout: post
series: communication-and-interconnect
title: "通信与互联（03）：RDMA 与 GPUDirect——绕过 CPU 和主机内存的数据通路"
subtitle: "RDMA and GPUDirect: Bypassing the CPU and Host Memory"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-06-07
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 NCCL 2.32.3 发布于本文日期之后。

[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)给出了节点间链路的物理上限：一张 NDR InfiniBand 网卡 400 Gb/s，约 50 GB/s 单向；一张 HDR 200 Gb/s，约 25 GB/s。也给出了它挂在哪里：每张 GPU 配一张网卡，两者在同一个 PCIe switch 下（`nvidia-smi topo -m` 里的 `PIX` 或 `PXB`），走 PCIe 4.0 x16（单向约 32 GB/s）或 PCIe 5.0 x16（单向约 64 GB/s）。这些数字是链路的能力，不是软件能拿到的带宽。软件拿到多少，取决于数据从显存到网线之间经过了什么。

TCP/IP 的路径上有内核协议栈、至少两次内存拷贝和一个必须参与每个包收发的 CPU。这条路径在 10 Gb/s 时代设计得很合理，到 400 Gb/s 时代它的每一段都成了瓶颈：拷贝吃掉内存带宽，协议处理吃掉 CPU 核，中断和上下文切换吃掉延迟。RDMA（Remote Direct Memory Access）把这三件事全部从路径上拿掉：网卡直接读写应用的内存，内核不参与数据面，CPU 只负责下发请求和收完成通知。GPUDirect RDMA 再进一步，让"应用的内存"可以是显存——网卡的 DMA 引擎直接读写 GPU 的 HBM，主机内存彻底退出数据面。

这一篇讲这两件事怎么工作、怎么用、怎么坏。verbs 接口是 C，NCCL 的 `src/transport/net_ib/` 是它在 Linux 上的 RDMA 传输实现（Socket 传输是回退路径），后面[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)的 proxy 线程、[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)的 `NCCL_IB_*` 环境变量、[《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html)的 KV 传输，都建立在本篇的概念上。读完本篇，`NCCL_DEBUG=INFO` 日志里 `via NET/IB/0/GDRDMA` 和 `NET/IB : Got completion ... status=12` 这两行应该都能读懂。

本篇要回答总纲提出的核心问题：

> **一段显存里的数据要发到另一台机器的显存，走 TCP、走 RDMA 不开 GPUDirect、走 RDMA 开 GPUDirect，分别经过几次拷贝、经过哪些 PCIe 链路？[^q0] 各自的带宽上限是多少？[^q1]**

依照系列惯例，本文的性能数字要么是标称值与可推导的理论上限，要么以"通常能达到"的区间给出，非实测。带宽数字每次出现都标注"单向"或"双向合计"。源码以 NCCL 2.32.3 的 `src/transport/net_ib/`、`src/misc/ibvwrap.cc`、`src/misc/gdrwrap.cc` 为准。

## 一、总览：三条路径与两本账

本篇按三条路径展开。第二章算清路径 A（TCP）的代价。第三到七章沿路径 B（RDMA，数据经主机内存中转）走一遍，章的顺序就是一次 RDMA WRITE 的先后：先建对象、注册内存、建连，再发送与完成，最后上网线，走一条或多条路径。第八、九章是路径 C（GPUDirect RDMA），只把路径 B 里 MR 指向的内存换成显存。第十章把三条路径上每一处的检查项收拢。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：路径 A 说明为什么需要 RDMA，路径 B 按一次 RDMA WRITE 的先后走完第三到七章，路径 C 把 MR 换成显存，最后合到诊断工具
flowchart TB
    A["<b>路径 A：TCP（第二章）</b><br/>• 两次拷贝，主机内存每字节访问 4 次<br/>• 每个 MSS 一次协议处理，400 Gb/s 原理上跑不满<br/>• RDMA 的三个承诺：旁路内核、零拷贝、卸载到网卡"]
    subgraph PB["路径 B：RDMA，数据经主机内存中转（第三到七章）"]
        direction TB
        B3["<b>建对象（第三章）</b><br/>• PD、QP、CQ<br/>• SQ、CQ 在用户态内存，QP 上下文在网卡<br/>• 末节：NCCL 只用 RC QP"]
        B4["<b>注册内存（第四章）</b><br/>• MR：pin 页，地址写进 MPT / MTT<br/>• lkey / rkey<br/>• 末节：NCCL 的 MR cache"]
        B5["<b>建连（第五章）</b><br/>• 带外交换 QPN、GID、rkey<br/>• QP 状态机 RESET → INIT → RTR → RTS<br/>• 末节：NCCL 用自己的 TCP"]
        B6["<b>发送与完成（第六章）</b><br/>• 写 WQE、写门铃、网卡 DMA、轮询 CQE<br/>• 四种操作：WRITE、WRITE + IMM、READ、SEND<br/>• 同一组 QPN、rkey、地址跟到对端<br/>• 末节：NCCL 用 RDMA WRITE + IMM 和 FIFO"]
        B7["<b>链路层与多路径（第七章）</b><br/>• InfiniBand：LID、信用流控<br/>• RoCE v2：GID、PFC + ECN<br/>• 多 QP、自适应路由、MRC"]
        B3 -->|"还缺网卡能读写的内存"| B4
        B4 -->|"rkey 和 QPN 要交给对端"| B5
        B5 -->|"QP 到了 RTS 才能发"| B6
        B6 -->|"包上网线，走一条路还是多条路"| B7
    end
    subgraph PC["路径 C：GPUDirect RDMA（第八、九章）"]
        direction TB
        C8["<b>GPUDirect RDMA（第八章）</b><br/>• MR 注册的换成显存，网卡经 BAR1 读写<br/>• GDR_LEVEL、GDR_READ、flush"]
        C9["<b>GDRCopy 与 GPUDirect 家族（第九章）</b><br/>• CPU 也经 BAR1 读写显存<br/>• GPUDirect P2P、Storage、Async"]
        C8 -->|"同一个 BAR1 映射交给 CPU"| C9
    end
    D["<b>测一测与排障（第十章）</b><br/>• ibstat、show_gids、ib_write_bw --use_cuda<br/>• 按顺序查，或按现象查"]
    A -->|"去掉内核，CPU 不再碰数据"| B3
    B4 -->|"注册的内存换成显存"| C8
    B7 --> D
    C9 --> D
    classDef pa fill:#fdecea,stroke:#c62828;
    classDef pb fill:#e3f2fd,stroke:#1565c0;
    classDef pc fill:#e8f5e9,stroke:#2e7d32;
    classDef diag fill:#fff3e0,stroke:#ef6c00;
    class A pa;
    class B3,B4,B5,B6,B7 pb;
    class C8,C9 pc;
    class D diag;
```

**说明**：

- **路径 A：为什么需要 RDMA**：TCP 的瓶颈在拷贝、协议处理和中断，400 Gb/s 下每一项都够不上；三条路径的对照表给出各自的拷贝次数与带宽上限（[第二章](#二为什么需要-rdma)）。
- **路径 B ① 建对象**：CPU 退出数据面的代价是一组先建好的对象：PD 是保护域，QP 是一对发送 / 接收队列，CQ 收完成（[第三章](#三verbs-对象pdqp-与-cq)）。
- **路径 B ② 注册内存**：网卡只认注册过的内存。注册要 pin 页、写翻译表，GB 级要几百毫秒，所以在初始化时做完、用 cache 复用（[第四章](#四内存注册mr-与-mr-cache)）。
- **路径 B ③ 建连**：RC QP 要拿到对端的 QPN、地址和 rkey，走完状态机才能收发；这些信息走带外通道交换（[第五章](#五连接建立)）。
- **路径 B ④ 发送与完成**：数据面只剩写 WQE、写门铃、轮询 CQ；NCCL 用单边的 RDMA WRITE，接收方先把目标地址经 FIFO 告诉发送方（[第六章](#六发送与完成单边与双边操作)）。
- **路径 B ⑤ 链路层与多路径**：同一套 verbs，地址怎么填、网络要不要配无损是 InfiniBand 与 RoCE v2 的差别；一条大流怎样用上多条路径，有多 QP、自适应路由和 MRC 三种办法（[第七章](#七链路层与多路径infinibandroce-v2多-qp-与-mrc)）。
- **路径 C：GPUDirect RDMA**：注册的对象换成显存后，网卡经 BAR1 直接读写 HBM，主机内存退出数据面；能不能开由 PCIe 路径决定（[第八章](#八gpudirect-rdma)）。
- **路径 C：GDRCopy 与 GPUDirect 家族**：同一个 BAR1 映射也能交给 CPU，用来读写小块的同步变量（[第九章](#九gdrcopy-与-gpudirect-家族)）。
- **测一测与排障**：设备状态、GID 表、带宽与延迟、内核模块与权限各有一个工具，最后合成一份检查清单（[第十章](#十测一测与排障诊断工具)）。

### 1. 从显存到对端显存的三条路径

一段显存发到另一台机器的显存，有三条路径：

![显存到对端显存的三条路径：TCP、RDMA、RDMA + GDR](/img/in-post/rdma-and-gpudirect-three-paths.svg)

**说明**：

- **路径 A**：CPU 要把数据从用户态拷进内核的 skb，再为每个 MSS 做协议处理。
- **路径 B**：GPU 把数据写进一块 pinned 的主机内存，网卡直接读走，CPU 不碰数据。
- **路径 C**：网卡直接读显存，主机内存退出数据面。

三张图各放到一台 8 卡机器的真实结构上，见[第二章](#二为什么需要-rdma)（A）、[第三章](#三verbs-对象pdqp-与-cq)（B）、[第八章](#八gpudirect-rdma)（C）的开头。

三条路径的**数据面**差别是拷贝次数和 PCIe 跳数，**控制面**差别是 CPU 参与的深度。RDMA 把 CPU 参与的控制面从"每个包"降到"每个 Work Request"——对 NCCL 这种一次 RDMA WRITE 搬几十 KB 到几 MB 的用法，就是每个消息一次（分段、重传、ACK 都由网卡在协议层完成），GPUDirect 把数据面从"两跳 PCIe 加一次主机内存往返"降到"PCIe switch 内部一跳"。[第二章的对照表](#4-三条路径的对照表)给每条路径算出带宽上限，那张表是本篇核心问题的答案。

### 2. 两本账在这一层的形态

**带宽的账**：路径上每一段的带宽取最小值。

- 路径 A 的最小值通常是 CPU 拷贝能力（一个核的 `memcpy` 在 10 GB/s 量级（经验值，随内存代际与是否跨 NUMA 变化，用 `sysbench memory` 或 `mbw` 在本机测），且拷贝在内存总线上是读加写两倍流量）。
- 路径 B 的最小值取决于几张卡在发。只有一张卡在发时是 min(网卡, PCIe x16)；整机一起发时，同一个 PCIe switch 下的两张卡分一条到 CPU 的 x16 上行，PCIe 5.0 上每卡最多 32 GB/s，低于 NDR 网卡的 50 GB/s。
- 路径 C 的最小值是 min(网卡, PCIe x16)——A100 配 PCIe 4.0 x16 单向 32 GB/s，配 HDR 25 GB/s 正好塞得下；H100 配 PCIe 5.0 x16 单向 64 GB/s，配 NDR 50 GB/s 也塞得下。

每一代"GPU + 网卡"的搭配都是按 PCIe 不成为瓶颈来配的。

**延迟的账**：一次 RDMA WRITE 的单向延迟在同一交换机下通常 1–2 µs——InfiniBand 与配置正确的 RoCE v2 在这个口径下并无差别（OSU 在同一平台、同一张 ConnectX-4 100 Gbps 上测得 IB 单向 1.05 µs、RoCE 单向 1.03 µs）；TCP 同机房 RTT 约 20–50 µs。差一个数量级，来源是内核协议栈、中断、上下文切换和拷贝。但 RDMA 的延迟里还有两项 TCP 没有的固定开销：**连接建立**（QP 状态机要走三步、带外交换连接信息）和**内存注册**（pin 页、建翻译表，GB 级 buffer 要几十到几百 ms）。这两项决定了 RDMA 程序的结构：连接与注册在初始化时一次做完，数据面只做 post 与 poll。NCCL 的 MR cache、`ncclCommRegister`，[《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html)里 KV 传输层预注册整个 KV pool，都是这本账的产物。

### 3. 本文的章节安排

| 路径 | 章 | 主题 | 内容 |
|---|---|---|---|
| A：TCP | 二 | 为什么需要 RDMA | TCP 路径的拷贝与 CPU 代价<br/>kernel bypass / zero copy / CPU offload<br/>三条路径对照表（核心问题） |
| B：RDMA，经主机内存 | 三 | 建对象：verbs 对象 | device → context → PD / QP / CQ<br/>RC / UC / UD 与 QP 的容量<br/>NCCL 只用 RC QP |
| | 四 | 注册内存：MR 与 MR cache | lkey 与 rkey<br/>pin 页与地址翻译，注册为什么慢<br/>NCCL 的 ncclIbMrCache 与 ncclCommRegister |
| | 五 | 建连 | QP 状态机，`NCCL_IB_TIMEOUT` / `RETRY_CNT`<br/>交换什么信息<br/>TCP 还是 `rdma_cm`<br/>NCCL 的建连 |
| | 六 | 发送与完成 | WR、post 与 poll<br/>RDMA WRITE / READ 与 SEND / RECV<br/>一次 RDMA WRITE 的完整过程<br/>NCCL 为什么用 RDMA WRITE + IMM<br/>`net_ib/` 的 FIFO 机制<br/>用到的对象各在哪、活多久 |
| | 七 | 链路层与多路径 | LID 与 GID、信用流控与 PFC + ECN<br/>`NCCL_IB_GID_INDEX`、`NCCL_IB_TC`<br/>多 QP、自适应路由、MRC |
| C：GPUDirect RDMA | 八 | GPUDirect RDMA | 网卡 DMA 到显存的机制<br/>nvidia-peermem 与 DMA-BUF<br/>`NCCL_NET_GDR_LEVEL` / `GDR_READ`<br/>flush<br/>PCIe 拓扑限制 |
| | 九 | GDRCopy 与 GPUDirect 家族 | CPU 直接读写显存映射<br/>NCCL 用它做什么<br/>GPUDirect P2P / Storage |
| 三条路径 | 十 | 测一测与排障 | ibstat / `ibv_devinfo` / `show_gids` / rdma link / `ib_write_bw` --use_cuda；按顺序的检查清单与按现象的排障 |
| | 十一 | 本文小结 | 要点、源码位置、comm-probe 的 `rdma_write.c` |
| | 十二 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、为什么需要 RDMA

这一章是路径 A：同一段显存经 TCP 发出去，每一步落在哪条链路上、花多少 CPU 和内存带宽。算清它，就知道 RDMA 要拿掉的是什么。

![路径 A：TCP，数据经用户态 staging 拷进内核 skb，主机内存访问 4 次](/img/in-post/rdma-and-gpudirect-path-a.svg)

**说明**：

- **红线是数据，橙色虚线是控制**，编号是先后顺序。只画发送端，路径 B、C 的图用同样的画法。
- **主机内存分三行**：用户态、内核态，以及驱动划给网卡的一块（ICM）。路径 A 的 ② 是核把数据从用户态拷进内核态的 skb。
- **内存控制器与 root complex**：两者都在 CPU 封装里。数据进出主机内存要经过内存控制器，进出 PCIe 要经过 root complex，所以 400 Gb/s 下它们是汇聚点（[「算一算」一节](#2-算一算cpu-与内存能不能喂饱-400-gbs)）。
- **核**：做 ② 拷贝和 ③ 协议处理，每个 MSS 一次。

### 1. TCP 发送一段显存的完整路径

假设应用要把 GPU 上 1 GB 的数据经 TCP 发出去：

![TCP 发送 1 GB 显存的四步：在哪条链路上、主机内存被访问几次](/img/in-post/rdma-and-gpudirect-path-tcp.svg)

图里的 ①～④ 就是下表的四行：

| 步骤 | 做什么 | 执行者 | 经过的总线 | 内存流量（读+写） |
|---|---|---|---|---|
| 1 | `cudaMemcpy` D2H 到 staging | GPU DMA | GPU PCIe x16 | 1 GB 写主机内存 |
| 2 | `send(fd, staging, ...)` | CPU | 内存总线 | 读 1 GB + 写 1 GB（拷入 socket buffer） |
| 3 | 协议栈：分段、校验、TCP 状态 | CPU | — | 每个 MSS 一次（约 1500 或 9000 字节） |
| 4 | NIC DMA 从 skb 取数据 | NIC DMA | NIC PCIe x16 | 读 1 GB |

Table: TCP 发送 1 GB 显存：每一步的执行者、总线与内存流量

接收侧对称：NIC DMA 写 skb → CPU 拷到用户 buffer → `cudaMemcpy` H2D。

数据面每端至少两次搬运（步骤 1 和 2），主机内存被访问四次（1 写、2 读、2 写、4 读）。控制面上 CPU 要为每一个 MSS 做协议处理——即便有 TSO / GRO / LRO 这些卸载，每个 socket 仍然只能由一个核驱动，多流并发才能用上多核。

### 2. 算一算：CPU 与内存能不能喂饱 400 Gb/s

400 Gb/s 是 50 GB/s 单向。发送端的三种资源各要多少：

| 资源 | 一张 400 Gb/s 网卡要多少 | 8 张网卡 | 一台双路服务器有多少 |
|---|---|---|---|
| CPU 核 | 单条长流一个核约驱动 42 Gb/s，跑满要 10–25 个核 | 80–200 个核 | 96–192 个核 |
| 内存带宽，只发送 | 4 次访问 × 50 = 200 GB/s | 1.6 TB/s | 约 600 GB/s（两路 8 通道 DDR5-4800） |
| 内存带宽，收发同时 | 400 GB/s | 3.2 TB/s | 约 600 GB/s |

Table: TCP 路径跑满 400 Gb/s 需要的 CPU 与内存带宽

每一项怎么来的，见[《网络》的「CPU 与内存带宽花在哪」一节](/network-following-a-tcp-message-from-send-to-recv.html#2-cpu-与内存带宽花在哪)；那里数据本来就在主机内存里，每端访问 3 次，这里多了一次从显存拷下来的写。42 Gb/s 是开满卸载（TSO/GRO、jumbo frame、packet steering）后单条长流上的最好情况，长短流混跑时降到约 24 Gb/s（《Understanding Host Network Stack Overheads》，SIGCOMM 2021）。结论：**TCP 路径在 400 Gb/s 上不是"慢一点"，而是原理上跑不满**，因为它让主机内存和 CPU 成为每个字节都要经过的中转站。

延迟的账也一样。TCP 单向延迟里，中断、软中断、拷贝、系统调用、协议处理各占几微秒，一次 RTT 在同机房通常 20–50 µs：机架内的小消息在空载时约 23 µs、改用 busy-polling 能压到 18 µs（Google Snap，SOSP 2019），有负载时中位数回到约 47 µs（Homa，USENIX ATC 2021）。对一次 decode 阶段几十 KB 的 all_reduce，α 项就是全部。

### 3. RDMA 的三个承诺

RDMA 通过三个设计把上面每一项成本移走：

- **kernel bypass（内核旁路）**：数据面的所有操作——提交发送、提交接收、轮询完成——由用户态直接写网卡的门铃寄存器和读网卡写回的完成队列完成，不经过系统调用和内核协议栈。内核只在控制面参与：打开设备、分配保护域、注册内存、建立连接。
- **zero copy（零拷贝）**：网卡的 DMA 引擎直接从应用注册过的 buffer 读数据、直接写到对端应用注册过的 buffer。没有 socket buffer，没有中间拷贝。前提是 buffer 必须**事先注册**（[第四章](#四内存注册mr-与-mr-cache)），网卡要知道它的物理地址且它不能被换出。
- **CPU offload（CPU 卸载）**：可靠传输——分段、重传、顺序、拥塞控制——全部由网卡硬件完成。CPU 每个**消息**（不是每个包）只做两件事：post 一个 Work Request，poll 一个 Work Completion，所以一个核就能驱动一张 400 Gb/s 网卡。NCCL 里驱动网卡的是 proxy 线程（每个 communicator 一个，`ncclCommSplit` 时选了共享资源的子 communicator 与父共用），它不做可靠传输，只做三件事：GPU kernel 把一块数据写进 buffer 后，替它 post RDMA WRITE；轮询 CQ；收完以后更新 GPU 能看到的 flag，需要时先做一次 flush（[第八章](#4-flush为什么收完还要读一次)）。GPU 自己不能驱动网卡，原因见[《NCCL 架构（下）》的「proxy：跨机时谁来操作网卡」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#七proxy跨机时谁来操作网卡)。

![TCP 与 RDMA WRITE：数据经过哪些层、拷贝几次](/img/in-post/rdma-networking-in-containers-tcp-vs-rdma.svg)

**说明**：

- 图里两端的数据都在主机内存里，只比较软件层；显存那一段见[第 4 节](#4-三条路径的对照表)。两栏的六层相同，上面三层是发送端，下面三层是接收端。
- 左栏 TCP：发送端进程调 `send()` 进内核，CPU 把数据拷进 socket 缓冲区（拷贝 1）；接收端网卡发中断叫醒内核，协议栈收包、重组，CPU 再把数据拷给阻塞在 `recv()` 上的进程（拷贝 2）。
- 右栏 RDMA WRITE：标「内核旁路」的两层，数据不经过；标「零拷贝」的两段，是网卡 DMA 直接读写进程的 MR；分段和重传写在网卡的框里，就是 CPU 卸载。接收端进程不会被唤醒。

三者合起来，路径 A 的四次主机内存访问变成路径 B 的两次（GPU 拷进来、网卡读出去），CPU 从每包参与变成每消息参与。再加上 GPUDirect RDMA，主机内存访问变成零次。

> [!NOTE] Java 经验参照：零拷贝止于内核，RDMA 止于对端 CPU
> `FileChannel.transferTo` 的文档说，许多操作系统能把字节直接从文件系统缓存送到目标 channel 而不真的拷贝它们；`ByteBuffer.allocateDirect` 则让 JVM 尽力直接在这块堆外缓冲上做本地 I/O，省掉进出 Java 堆的中转。这两件事省掉的都是**本机内部**的拷贝：协议栈照跑、中断照来、对端的 CPU 照样要把数据从 socket 里读出来。三个承诺里只有 zero copy 与它们同类，kernel bypass 和 CPU offload 是 Java 这一层拿不到的——尤其是单边 WRITE，连对端的进程都不必醒来（[第六章](#六发送与完成单边与双边操作)）。

### 4. 三条路径的对照表

这是本篇核心问题的答案。默认节点：8 卡 H100、PCIe 5.0 x16、每 GPU 一张 NDR 400 Gb/s 网卡，GPU 与网卡在同一 PCIe switch 下；括号里是 A100 + PCIe 4.0 + HDR 的数字。所有带宽为单向理论上限，非实测。

| | 路径 A：TCP | 路径 B：RDMA，无 GDR | 路径 C：RDMA + GPUDirect RDMA |
|---|---|---|---|
| 每端拷贝次数 | 2（PCIe D2H/H2D + CPU memcpy） | 1（PCIe D2H/H2D 到 pinned staging） | 0 |
| 主机内存在数据面上 | 是，每字节访问 4 次 | 是，每字节访问 2 次 | 否 |
| 每端经过的 PCIe 链路 | 4 段：GPU x16、switch 上行 x16（到 root complex）、switch 上行 x16（回来）、NIC x16 | 同路径 A，4 段 | 2 段：GPU x16、NIC x16，在 PCIe switch 内转发，不到 root complex |
| CPU 参与 | 每个 MSS：协议栈 + 拷贝 | 每个消息：post / poll | 每个消息：post / poll |
| 单流带宽上限 | 受单核限制，通常几十 Gb/s | 只有一张卡在发：min(NIC 50 GB/s, PCIe 5.0 64 GB/s) = 50 GB/s<br/>整机一起发：同 switch 的 2 张卡分一条 x16 上行，每卡 ≤ 32 GB/s<br/>收发同时：每卡 ≤ 16 GB/s<br/>（A100/PCIe 4.0：25、16、8 GB/s） | min(NIC 50 GB/s, PCIe 5.0 64 GB/s) = 50 GB/s（A100/HDR：min(25, 32) = 25 GB/s） |
| 8 卡 8 网卡合计 | 受 CPU 核数与内存带宽限制，很难接近 8 × 50 GB/s | 先被 4 条 switch 上行卡住：只发送 ≤ 4 × 64 = 256 GB/s<br/>要跑满 8 × 50 GB/s，主机内存流量是只发送 800 GB/s、收发同时 1600 GB/s，也超过两个 socket 的内存带宽 | 8 × 50 = 400 GB/s，主机内存流量 0 |
| 小消息单向延迟量级 | 10–25 µs（同机房 RTT 20–50 µs 的一半） | 2–5 µs + 一次 PCIe 拷贝 | 1–2 µs（IB 与配置正确的 RoCE v2 相当） |

Table: TCP、RDMA 与 GPUDirect RDMA 三条路径的对照

**说明**：

- **路径 B 卡在 PCIe switch 的上行**。[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)里那台 8 卡机器，每个 switch 下挂 2 张 GPU 和 2 张网卡，只有一条 x16 连到 CPU。发送时 GPU 把数据写上去，占上行；网卡把数据读下来，占下行。一个 switch 下两张 GPU 同时发，上行这个方向就要两张卡分：PCIe 5.0 每卡 32 GB/s，PCIe 4.0 每卡 16 GB/s，都低于各自的网卡（50 和 25 GB/s）。再同时接收，网卡往内存写也占上行，每卡又减半。只测一张卡看不出来，8 张卡一起跑就慢了。再加上 NCCL 非 GDR 路径下是 GPU kernel 直接往主机 buffer 写（[《NCCL 架构（下）》的「proxy：跨机时谁来操作网卡」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#七proxy跨机时谁来操作网卡)会讲 proxy 与 staging buffer），实际能到网线上的带宽比这个上限还低。这就是 GPUDirect RDMA 不是"锦上添花"而是"必需"的原因。
- **路径 C 的上限被 PCIe 而不是网卡限制**。H100 + NDR 是 min(50, 64)，PCIe 有 14 GB/s 余量；如果把 NDR 网卡插到 PCIe 4.0 的机器上，上限立刻降到 32 GB/s，网卡浪费三分之一。
- **路径 C 要求 GPU 和网卡在同一 PCIe switch 下**。跨 root complex 时 DMA 要穿过 CPU 的 PCIe 控制器和 socket 间互联（UPI / Infinity Fabric），带宽随平台差异很大：NCCL 对跨 socket 这一段按 CPU 型号估 6–40 GB/s，但这是互联本身的估值，root complex 转发 P2P 时实测可能只剩几 GB/s 甚至 1 GB/s 量级；有的平台干脆不支持 P2P 事务，NCCL 会因为 `NCCL_NET_GDR_LEVEL` 默认值而拒绝开 GDR（第八章）。

## 三、verbs 对象：PD、QP 与 CQ

![路径 B：RDMA 不开 GPUDirect，数据经注册成 MR 的 pinned staging 中转，核只碰 SQ、CQ 与门铃](/img/in-post/rdma-and-gpudirect-path-b.svg)

**说明**：

- **主机内存的三行**：
  - 用户态：应用的 buffer，以及路径 B、C 的 SQ 和 CQ。SQ、CQ 由用户态驱动在进程里分配，网卡直接读写，核读写它们不用进内核。
  - 内核态：TCP 的 skb，以及 PD、MR、QP、CQ 在内核里的记录（uverbs 对象）。后者只在建对象、注册、建连时用到。
  - ICM：驱动划给网卡的一块主机内存，放 QP 上下文、MPT、MTT 的完整表，网卡片上只缓存正在用的部分。
- **数据**：GPU 写进用户态的 MR，网卡从那里读走，主机内存只中转一次，不进内核态。
- **核**：NCCL 的 proxy 线程，每个消息只做 ② 写 WQE、③ 写门铃、⑧ 轮询 CQ（[「Work Request、Completion Queue 与轮询」一节](#1-work-requestcompletion-queue-与轮询)）。
- **门铃页**：网卡上的一页寄存器（UAR），打开设备时映射进进程地址空间。核往里写一次，就通知了网卡 SQ 里有新的 WQE，不经过内核。写门铃之前，驱动先把 SQ 的生产者计数写进主机内存里的 doorbell record；只 post 一条小 WR 时，mlx5 还可以走 BlueFlame，把整条 WQE 经门铃页直接写给网卡，省掉 ④ 那次读。
- **QP 上下文与 MPT / MTT 缓存**：QP 上下文记着 SQ 在哪、对端的 QPN 和 PSN，建连时填好（[第五章](#五连接建立)）。MPT / MTT 把 lkey、rkey 和虚拟地址翻成总线地址，注册时写好；⑤ 里网卡就是查它找到 MR 的物理页（[第四章](#四内存注册mr-与-mr-cache)）。

第三到七章沿路径 B 走一遍。路径 B 上 CPU 不再碰数据，代价是先在用户态内存、内核和网卡里建好一组对象。这一章建对象：打开网卡，分配 PD，建 CQ 和 QP。图中蓝框是这一章建出来的东西：用户态的 SQ、CQ，内核里的 uverbs 记录，网卡上的 QP 上下文（完整表在 ICM）和分给 QP 的门铃页，核上跑的是之后操作它们的 proxy 线程。

![路径 B 上的第三章：建 verbs 对象（SQ、CQ 在用户态内存，QP 上下文在网卡）](/img/in-post/rdma-and-gpudirect-pathb-ch3.svg)

### 1. 对象层级

RDMA 的用户态接口叫 **verbs**，由 rdma-core 的 `libibverbs` 提供，头文件 `<infiniband/verbs.h>`。Linux 上它有两套实现：

- **用户态**：`libibverbs` 加上网卡厂商的用户态驱动（provider）。ConnectX-4 及以后的网卡用 mlx5，ConnectX-3 用 mlx4。NCCL、MPI 走的是这一套，本篇讲的也是它。
- **内核态**：内核的 `ib_core` 提供同名的一套接口，给 NFS over RDMA、iSER 这类内核模块用。

verbs 不是 socket 那种"一个 fd 搞定一切"的接口，而是一组显式的对象，层级如下：

![verbs 对象层级：device、context、PD、MR、QP、CQ](/img/in-post/rdma-and-gpudirect-verbs-objects.svg)

- `ibv_device`：网卡（HCA）本身，`ibv_get_device_list()` 枚举，名字如 `mlx5_0`
- `ibv_context`：打开设备得到的句柄，`ibv_open_device()`；所有后续对象挂在它下面
  - `ibv_pd`：Protection Domain，`ibv_alloc_pd()`；隔离边界：MR 与 QP 必须属于同一 PD 才能配合使用
    - `ibv_mr`：Memory Region，`ibv_reg_mr()`；一段被 pin 住、网卡知道物理地址的内存，附带 lkey / rkey
    - `ibv_qp`：Queue Pair，`ibv_create_qp()`；一条连接 = 一个发送队列 + 一个接收队列
  - `ibv_cq`：Completion Queue，`ibv_create_cq()`；网卡把完成通知写到这里，可被多个 QP 共享

一个端口（port）上还有 `ibv_port_attr`（`ibv_query_port()`：链路层类型、LID、MTU、状态）和 GID 表（`ibv_query_gid()`）。这些是建连接时要交换的信息，[第五章](#五连接建立)讲。

### 2. Queue Pair 的三种类型

QP 是 RDMA 里"连接"的载体，由一个 Send Queue 和一个 Receive Queue 组成，各自绑定一个 CQ（可以是同一个）。类型决定传输语义：

| 类型 | 全称 | 可靠性 | 连接 | 支持的操作 | 典型用途 |
|---|---|---|---|---|---|
| RC | Reliable Connected | 可靠、有序 | 点对点 | SEND/RECV、RDMA WRITE/READ、原子 | NCCL、MPI、存储；本篇全部内容 |
| UC | Unreliable Connected | 不可靠、有序 | 点对点 | SEND/RECV、RDMA WRITE | 很少用 |
| UD | Unreliable Datagram | 不可靠 | 无连接 | SEND/RECV（≤ MTU） | 管理流量、IPoIB、某些 RPC |

Table: QP 的三种类型：RC、UC、UD

RC 是唯一同时提供可靠性和单边操作的类型。它的代价是每对通信方要一个 QP，n 个节点全互联需要 O(n²) 个 QP，每个 QP 在网卡上占用一份上下文（片上或主机内存缓存，具体大小随网卡型号而异）。

一个 QP 的容量在创建时定死：`cap.max_send_wr` / `max_recv_wr`（队列深度）、`max_send_sge` / `max_recv_sge`（每个 WR 最多几个分散聚合段）、`max_inline_data`（多小的数据可以直接塞进 WR 而不用 DMA）。

### 3. NCCL 怎样建这些对象

- **加载 verbs**：封装在 `src/misc/ibvwrap.cc`，每个 verbs 函数有一个 `wrap_ibv_*` 版本，用 `dlopen` 加载 `libibverbs.so`（`src/misc/ibvsymbols.cc` 里的 `LOAD_SYM_VERSION` 按符号版本取 `ibv_reg_mr_iova2` 与 `ibv_reg_dmabuf_mr`）。NCCL 的二进制因此不依赖 rdma-core，机器上没有 IB 时自动回退到 Socket 传输。
- **初始化顺序**：`net_ib/connect.cc` 的 `ncclIbInitCommDevBase` 先 `wrap_ibv_alloc_pd`（每设备一个 PD，引用计数共享），再 `wrap_ibv_create_cq`，CQ 深度随 QP 数增加。
- **只用 RC**：建 QP 时填 `qpCreateAttrs.type = IBV_QPT_RC`。ring / tree 里每个 rank 只和少数邻居通信，QP 数不是问题；对全互联的 all_to_all 则是，MoE 训练在超大规模上会碰到。
- **容量**：`max_send_wr = 2*MAX_REQUESTS`（因为一次发送可能拆成一个 RDMA_WRITE 加一个 RDMA_WRITE_WITH_IMM，[第六章](#4-nccl-为什么主要用-rdma-write)讲）、`max_recv_wr = MAX_REQUESTS`、SGE 各 1、inline 默认 0（`NCCL_IB_USE_INLINE`）。

## 四、内存注册：MR 与 MR cache

![路径 B 上的第四章：注册内存（MR 被 pin 住，翻译表写进 MPT / MTT）](/img/in-post/rdma-and-gpudirect-pathb-ch4.svg)

QP 建好了，网卡还不能读写任何内存：它只认注册过的内存。这一章注册：把 staging buffer 的页 pin 住，把地址写进网卡的 MPT / MTT，换回 lkey 和 rkey。图中蓝框是这一步碰到的东西：用户态的 MR、内核里的 MR 记录、ICM 里的完整翻译表和网卡上的缓存。

### 1. Memory Region：lkey 与 rkey

`ibv_reg_mr(pd, addr, length, access)` 把一段虚拟地址区间交给网卡。它做三件事（细节在[下一节](#2-注册做了什么)）：把这些页 pin 在物理内存里、把虚拟到物理的映射写进网卡的翻译表、返回两个 32 位的 key：

- **lkey**（local key）：本地 post Work Request 时放在 `ibv_sge.lkey` 里，告诉网卡"这段本地地址属于哪个 MR"；
- **rkey**（remote key）：交给对端，对端在 RDMA WRITE / READ 的 `wr.rdma.rkey` 里带上它，本地网卡收到后据此校验"对端是否有权访问这段内存"。

`access` 标志决定权限：`IBV_ACCESS_LOCAL_WRITE`（本地接收要写）、`IBV_ACCESS_REMOTE_WRITE`（允许对端 RDMA WRITE）、`IBV_ACCESS_REMOTE_READ`（允许对端 RDMA READ）、`IBV_ACCESS_REMOTE_ATOMIC`。`net_ib/reg.cc` 的 `ncclIbRegMrDmaBufInternal2` 用的是四个全开，再视 `NCCL_IB_PCI_RELAXED_ORDERING` 加上 `IBV_ACCESS_RELAXED_ORDERING`（允许 PCIe 写乱序到达以提高带宽，需要 `ibv_reg_mr_iova2`）。

rkey 是 RDMA 安全模型的全部：拿到 rkey + 地址的人就能读写那段内存，网卡只校验 rkey 与 PD、地址范围、权限位是否匹配。所以 rkey 只在受信任的网络里通过带外通道交换，NCCL 通过 bootstrap TCP socket 交换。

### 2. 注册做了什么

网卡的 DMA 引擎用物理地址（准确说是 IOMMU 后的总线地址）访问内存，而应用手里是虚拟地址。`ibv_reg_mr` 要把这个鸿沟填平，三步：

1. **pin 页**：调用内核把区间内的每一页 `get_user_pages`，标记为不可换出、不可迁移。否则网卡按旧物理地址写，数据落到不知道谁的内存里。
2. **建翻译表**：把每一页的物理地址写进网卡的 **MTT**（Memory Translation Table，mlx5 上通过 UMR 或直接 firmware 命令）。网卡收到带虚拟地址与 rkey 的请求时，先查 MPT（Memory Protection Table，按 key 索引，存权限与范围）再查 MTT 翻译。翻译表存在主机内存里，网卡上有 cache（类似 TLB），miss 时要多一次 PCIe 读。
3. **返回 key**：lkey / rkey 是 MPT 的索引加一个 8 位的 key 版本。

一段内存注册之后，它在三个地方各有一份表示；对端的请求到达时，网卡就是按这两张表把 rkey 和远端地址翻成一次 PCIe 事务的：

![内存注册做了什么：一段 MR 在应用、内核与网卡里的三份表示](/img/in-post/rdma-and-gpudirect-mr-translation.svg)

反注册（`ibv_dereg_mr`）逆过来：清 MTT、unpin。两者都是系统调用加 firmware 命令，慢。

### 3. 算一算：注册要多久，注册多少

注册的成本与**页数**成正比。以 4 KB 页计，1 GB 有 262144 页；每页 pin 加写 MTT 是微秒量级（经验值，与内核版本、IOMMU、是否 THP 有关），所以 1 GB 的注册要**上百毫秒**。用 2 MB 大页能把页数除以 512，时间降到几毫秒。GPU 显存注册（GPUDirect RDMA）走 `nvidia-peermem` 的 2 MB 页表，也是这个量级。

翻译表的容量也有账：一张网卡的 MTT 条目有上限，具体值查 `ibv_devinfo -v` 的 `max_mr` 与 `max_mr_size`，主机内存 4 KB 页注册 1 TB 需要 2.7 亿条目，会碰到上限；显存以 2 MB 页注册 80 GB 只需 4 万条。

这就是为什么 RDMA 程序绝不在数据面上做注册：一次 16 MB 的传输在 50 GB/s 下只要 0.3 ms，而注册这 16 MB（4096 页）就要几 ms。**注册必须在初始化时做，且做一次用很多次**。两种策略：

- **预注册的 staging buffer**：申请一大块、注册一次，数据发送前拷进去。多一次拷贝，但注册成本为零。NCCL 的 channel buffer 就是这样（每个 channel 每种协议一块：Simple 默认 4 MiB，由 `NCCL_BUFFSIZE` 控制；LL 512 KiB、LL128 约 4.7 MiB，各有自己的变量 `NCCL_LL_BUFFSIZE`、`NCCL_LL128_BUFFSIZE`）：在连接建立时注册一次，后面所有传输都经它中转。
- **注册用户 buffer + 缓存**：直接注册应用的 buffer，避免拷贝，用 cache 避免重复注册。适合同一块 buffer 反复使用的场景（训练的梯度 buffer、推理的 KV pool）。

> [!NOTE] Java 经验参照：直接缓冲区的分配建议与 MR 注册
> `ByteBuffer` 的文档建议把直接缓冲区留给"大的、长期存活的、会被底层本地 I/O 用到的"那些，因为它的分配和释放比堆内缓冲贵。MR 注册是同一条经验的加强版：注册不只是分配，还要 pin 页、写网卡的翻译表，GB 级 buffer 要几百毫秒，所以 NCCL 的 channel buffer 在建连接时注册一次、之后反复用，用户 buffer 靠 `ncclCommRegister` 在训练循环之前注册好。对不上的地方是：直接缓冲区只是不在 GC 堆上，页仍然可以被操作系统换出，网卡也不知道它在哪；MR 多出来的正是"钉住页"和"把物理地址告诉网卡"这两件事。

### 4. NCCL 的 MR cache

`net_ib/` 里每个网卡设备有一个 `struct ncclIbMrCache`（`slots`、`capacity`、`population`），`ncclIbRegMrDmaBufInternal2` 是所有注册的入口：

```cpp title='ncclIbRegMrDmaBufInternal2：MR cache 的查找与注册'
// src/transport/net_ib/reg.cc, ncclIbRegMrDmaBufInternal2（2.32.3，有删节）
uintptr_t addr = (uintptr_t)data & -pageSize;                         // 按页对齐
size_t pages = ((uintptr_t)data + size - addr + pageSize-1)/pageSize;
std::lock_guard<std::mutex> lock(ncclIbDevs[base->ibDevN].mutex);
for (int slot=0; /*true*/; slot++) {
  if (slot == cache->population || addr < cache->slots[slot].addr) {  // 没命中：注册
    // ... 扩容 cache
    if (fd != -1) {                                                    // DMA-BUF 路径
      NCCLCHECK(wrap_ibv_reg_dmabuf_mr(&mr, base->pd, offset, pages*pageSize, addr, fd, flags));
    } else if (relaxedOrdering) {
      NCCLCHECK(wrap_ibv_reg_mr_iova2(&mr, base->pd, (void*)addr, pages*pageSize, addr, flags));
    } else {
      NCCLCHECK(wrap_ibv_reg_mr(&mr, base->pd, (void*)addr, pages*pageSize, flags));
    }
    // ... 插入 slot（按地址有序），refs = 1
    return ncclSuccess;
  } else if ((addr >= cache->slots[slot].addr) &&
      ((addr-cache->slots[slot].addr)/pageSize+pages) <= cache->slots[slot].pages) {
    cache->slots[slot].refs += 1;                                      // 命中：加引用
    *mhandle = cache->slots[slot].mr;
    return ncclSuccess;
  }
}
```

cache 是一个按起始地址排序的数组，查找是线性扫描（条目数不多，线性扫描足够快）；命中的条件是请求区间完全落在某个已注册区间内；`ncclIbDeregMr` 减引用，到 0 才真正 `wrap_ibv_dereg_mr`。这个 cache 服务的对象是 NCCL 内部的 channel buffer 与用户注册的 buffer，`regIsGlobal = 1`（`ncclIbGetPhysProperties`）表示一次注册对该设备上的所有连接有效。

用三个已注册的区间走一遍，页大小 4 KB：

![MR cache 的一次命中与一次未命中：命中只加引用计数，未命中才注册并按地址插入](/img/in-post/rdma-and-gpudirect-mr-cache-lookup.svg)

**说明**：

- **请求 A** 起点没对齐，先向下对齐到页边界再数页数。它整个落在 slot 1 里，只加一次引用。
- **请求 B** 不在任何区间里。数组有序，扫到第一个起点比它大的 slot 就能断定没命中，新条目就插在这个位置。
- 只重叠一部分也算没命中，会另外注册一段。

### 5. 用户 buffer 注册：`ncclCommRegister`

NCCL 2.19 起提供 `ncclCommRegister(comm, buff, size, &handle)` / `ncclCommDeregister`（`src/register/register.cc`），让应用把自己的 buffer 预先注册到 communicator 上。注册后，集合通信若发现输入输出 buffer 已注册，可以让网卡（或 NVLink 对端）直接读写用户 buffer，跳过 channel buffer 的中转——这是 NCCL 的"user buffer registration"，对大消息能省掉一次显存内拷贝并减少 kernel 的工作量。

实现是两级：`ncclRegister` 维护 communicator 级的 `ncclRegCache`（结构与 `ncclIbMrCache` 几乎相同：按地址排序、区间包含即命中、引用计数），真正到网络层的注册发生在第一次使用时，由 `src/transport/net.cc` 的 `ncclNetLocalRegisterBuffer` / `ncclNetGraphRegisterBuffer` 通过 proxy 调用网络插件的 `regMrDmaBuf`（DMA-BUF 可用时）或 `regMr`（回退到 peermem）。开关是 `NCCL_LOCAL_REGISTER`（默认 1）与 `NCCL_GRAPH_REGISTER`（CUDA Graph 捕获时自动注册，默认 1）。PyTorch 侧对应 `TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK` 之类的机制把 Caching Allocator 分出的大块自动注册——[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)再讲。

延迟的账：注册是同步的、慢的，`ncclCommRegister` 应该在训练循环之前调用；在第一次集合通信时才触发的注册会让那一次通信明显变慢，profiler 里会看到一个孤立的长通信。

## 五、连接建立

![路径 B 上的第五章：建连（QP 上下文填上对端的 QPN、GID、PSN）](/img/in-post/rdma-and-gpudirect-pathb-ch5.svg)

rkey 只对本机有用，对端要拿到它，还要拿到本端 QP 的编号和地址，QP 才能从 RESET 推到可以收发的 RTS。这一章建连：两端经带外的 TCP 交换这些信息，填进 QP 上下文。

### 1. QP 状态机

一个新建的 QP 处于 RESET 状态，不能收发。要能通信，它必须按顺序经过三次 `ibv_modify_qp`：

![QP 状态机：RESET → INIT → RTR → RTS 各需什么](/img/in-post/rdma-and-gpudirect-qp-state-machine.svg)

- **INIT**：设本地端口、分区 key、访问权限。到 INIT 后就可以 `ibv_post_recv`（这是为什么要在建连接前就 post 好 recv WR）。
- **RTR（Ready To Receive）**：填入对端的 QPN 和地址（Address Vector `ah_attr`：IB 用 `dlid`，RoCE 用 `grh.dgid` + `sgid_index`）、路径 MTU、期待的起始 PSN（Packet Sequence Number）。到 RTR 后可以接收对端的数据。
- **RTS（Ready To Send）**：设本地的重传参数与发送起始 PSN。到 RTS 后可以 `ibv_post_send`。

`timeout` 的单位是 $$4.096\,\mu s \times 2^{\text{timeout}}$$，一个包发出后这么久没收到 ACK 算一次超时，超过 `retry_cnt` 次网卡就报错。

### 2. 需要交换什么

RTR 需要对端的信息，所以在 INIT 和 RTR 之间必须有一次**带外交换**。双方各自把下面这些打包发给对方：

- **QPN**：本地 QP 的编号（qp->qp_num），对端填到 dest_qp_num
- **LID**：InfiniBand 的本地标识（16 位，子网管理器分配），对端填到 ah_attr.dlid
- **GID**：128 位全局标识（RoCE 必需；IB 跨子网时用），对端填到 ah_attr.grh.dgid
- **MTU**：本端口的 active_mtu，双方取最小
- **PSN**：起始包序号（可以都用 0）
- **rkey + 地址**：如果对端要做单边操作，还要告诉它自己的 buffer 地址和 rkey

![两端的 QP 上下文：交换 metadata 前只有本地字段，交换后各自填上对端的 QPN、GID 与 MTU](/img/in-post/rdma-and-gpudirect-qp-context-exchange.svg)

**说明**：

- **交换前**：QP 在 INIT，只有本地就能定的字段，不知道对端是谁。
- **交换后**：本端的 `dest_qp_num` 填对端的 0x2b7，对端的填本端的 0x1a2，两边对称。图里是 RoCE，对端地址用 GID，按它映射的 IPv4 写；IB 子网内这一格换成 LID。
- **rkey 不在 QP 上下文里**：它随每个 WR 走，见[第六章](#3-一次-rdma-write-的完整过程)。

状态机的三步和这次带外交换是交错的：哪一步必须等对端、哪一步可以先做、为什么 recv WR 要在交换之前就 post 好，见下图。

```mermaid
%% 图：QP 建连的时序：本地独立完成 INIT 并先 post recv，再经 TCP 交换 ncclIbConnectionMetadata，才能把 QP 推到 RTR / RTS
sequenceDiagram
    participant A as 本端（ncclIbConnect）
    participant B as 对端（ncclIbAccept）
    Note over A,B: 各自独立：ibv_alloc_pd、ibv_create_cq、ibv_create_qp（QP 处于 RESET）
    Note over A,B: 各自独立：ibv_modify_qp 到 INIT，只需本地 pkey_index、port_num、access_flags
    Note over A,B: INIT 后即可 ibv_post_recv，此时对端还发不出任何包，recv WR 一定先于数据就位
    A->>B: TCP 连接（bootstrap socket，走 NCCL_SOCKET_IFNAME 指定的网卡）
    A->>B: 本端 ncclIbConnectionMetadata：QPN、LID/GID、MTU、FIFO 的地址与 rkey
    B->>A: 对端 ncclIbConnectionMetadata
    Note over A,B: 有了对端 QPN 与地址向量，才能 ibv_modify_qp 到 RTR（可收）
    Note over A,B: 再填本地 timeout、retry_cnt、sq_psn，ibv_modify_qp 到 RTS（可发）
    A->>B: 第一个 RDMA WRITE：对端已在 RTR 且 recv WR 已就位，不会 RNR NAK
```

### 3. 带外通道：TCP 还是 rdma_cm

交换这些信息有两条路：

- **自己用 TCP**：双方本来就有 IP 连通性（bootstrap 也要用），开一个 socket 把 metadata 结构体发过去。简单、可控、与网络类型无关。
- **`librdmacm`**：rdma-core 提供的连接管理库，用类似 socket 的 API（`rdma_create_id` / `rdma_resolve_addr` / `rdma_connect` / `rdma_accept`），走 IB 的 CM 协议或 RoCE 的 UDP 端口 4791 交换信息，并自动做路径解析、把 QP 推到 RTS。perftest 的 `ib_write_bw -R` 用它；UCX、libfabric 在底层也用它。

### 4. NCCL 的建连

- **三步各是一个函数**：`net_ib/connect.cc` 的 `ncclIbQpInit`（在 `ncclIbQpCreate` 之后）、`ncclIbQpRtr`、`ncclIbQpRts`。
- **重传参数**：`timeout` 取 `NCCL_IB_TIMEOUT`（默认 20，约 4.3 秒），`retry_cnt` 取 `NCCL_IB_RETRY_CNT`（默认 7），`rnr_retry = 7` 表示无限重试。重试 7 次、约 30 秒后网卡报 `IBV_WC_RETRY_EXC_ERR`（status 12）。NCCL 日志里 `Got completion from peer ... with status=12` 意味着对端在 30 秒内没有回应：链路断了、对端进程死了，或者 RoCE 网络丢包严重到重传都救不回来。
- **metadata 的内容**：`struct ncclIbConnectionMetadata` 里有 `qpInfo[]`（每个 QP 的 `qpn` 加 ECE 扩展信息）、`devs[]`（每个物理设备的 `lid`、`ib_port`、`mtu`、`link_layer`、`gid`、`rkey`）、`addr`（发送方给出 FIFO 的地址，接收方要往这里 RDMA WRITE；接收方给出完成记录的地址）、`tc`、`sl`。
- **带外通道用自己的 TCP**：`ncclIbConnect` 里 `ncclSocketInit` + `ncclSocketConnect` 到 `ncclIbListen` 监听的地址，然后 `ncclSocketProgress` 把 `ncclIbConnectionMetadata` 发过去；`ncclIbAccept` 对称地收。这个 socket 是 NCCL 的 bootstrap 基础设施（`src/misc/socket.cc`，走 `NCCL_SOCKET_IFNAME` 指定的网卡）的一部分，[《NCCL 架构（上）》的「bootstrap：各个 rank 怎样互相找到」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#二bootstrap各个-rank-怎样互相找到)讲 bootstrap 时会再见到它。选 TCP 的理由是 NCCL 本来就有 socket 层、要处理多设备合并（`NCCL_IB_MERGE_NICS`）与多 QP 这些 `rdma_cm` 不直接支持的场景。整个过程是非阻塞状态机（`enum ncclIbCommState`），因为 NCCL 要同时建几百条连接。

延迟的账：一条 RC 连接的建立包含 TCP 三次握手、一次 metadata 往返、三次 `ibv_modify_qp`（每次都要进内核并与固件交互，是数十微秒量级的经验观察），总计通常在毫秒级。8 卡 × 32 节点的 ring 加 tree，每个 rank 要建的连接数是 channel 数 × 邻居数，几十到上百条，这是 `ncclCommInitRank` 在大规模上要花几秒到几十秒的原因之一。

## 六、发送与完成：单边与双边操作

![路径 B 上的第六章：发送与完成（WQE、门铃、DMA、CQE）](/img/in-post/rdma-and-gpudirect-pathb-ch6.svg)

对象、内存和连接都在初始化时建好，数据面只剩每个消息一次的发送与完成：核写 WQE、写门铃，网卡读 WQE、查 MTT、DMA 读数据，最后写 CQE，核轮询拿到。图中编号与[路径 B 的图](#三verbs-对象pdqp-与-cq)一致。这一章讲这几步用到的 verbs 调用、单边与双边两类操作，以及 NCCL 怎么用 RDMA WRITE。

### 1. Work Request、Completion Queue 与轮询

数据面只有三个动作：

- **ibv_post_send(qp, &send_wr, &bad_wr)**：把一个或一串 ibv_send_wr 放进 Send Queue，敲门铃
- **ibv_post_recv(qp, &recv_wr, &bad_wr)**：把一个 ibv_recv_wr 放进 Receive Queue，为对端的 SEND 准备落地 buffer
- **ibv_poll_cq(cq, n, wc_array)**：从 CQ 取出最多 n 个 ibv_wc，非阻塞，返回实际取到的个数

每个 WR 带一个 64 位的 `wr_id`，原样回到完成里的 `ibv_wc.wr_id`，用来把完成和请求对上。`send_flags` 里 `IBV_SEND_SIGNALED` 决定要不要产生完成，`IBV_SEND_INLINE` 让小数据直接放进 WR，`next` 把几个 WR 链成一串一次 post。其余字段在[第 3 节的图](#3-一次-rdma-write-的完整过程)里逐个看。

**规则**：

- **接收要先 post**。对端的 SEND（以及 RDMA_WRITE_WITH_IMM）到达时，本地 Receive Queue 里必须已有一个 recv WR 等着，否则网卡回 RNR NAK（Receiver Not Ready），发送方按 `rnr_retry` 重试，重试用尽即 `IBV_WC_RNR_RETRY_EXC_ERR`。NCCL 的 `ncclIbIrecv` 在每个 QP 上 `wrap_ibv_post_recv` 一个 0 SGE 的 recv WR，就是为了接对端的 WITH_IMM。
- **不 signaled 的 send 也占队列**。Send Queue 里的 WR 直到某个它之后的 signaled WR 完成被 poll 出来才算释放。全部用 unsignaled 会把队列填满且永远清不掉。`net_ib/p2p.cc` 的 `ncclIbPostFifo` 里那段长注释讲的就是这个坑：它周期性地给 FIFO 写请求加 `IBV_SEND_SIGNALED`，保证队列会被排空。

轮询是纯用户态自旋，没有系统调用；也可以 `ibv_req_notify_cq` + `ibv_get_cq_event` 走中断等待，延迟明显高于自旋但不烧 CPU。NCCL 的 proxy 线程用自旋轮询（`ncclIbTest` 里的 `wrap_ibv_poll_cq(cq, 4, wcs, &wrDone)`），这是它需要一个专用核的原因，也是"proxy 线程被抢占导致通信慢"的根源——[《NCCL 架构（下）》的「proxy：跨机时谁来操作网卡」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#七proxy跨机时谁来操作网卡)再讲。

### 2. 两类语义

verbs 提供两类数据操作：

**双边（two-sided）：SEND / RECV**。发送方 post SEND，接收方事先 post RECV 指定落地 buffer；数据到达后双方各得到一个完成。语义与 socket 的 send/recv 接近，但接收方要预先准备 buffer，且不知道对方要发多大——只能按最大值准备。接收方 CPU 参与每一个消息（post RECV、poll WC）。

**单边（one-sided）：RDMA WRITE / RDMA READ**。发起方直接指定对端的地址和 rkey，网卡把数据写到（或从）对端内存。**对端的 CPU 和软件完全不参与**，也不会得到任何完成通知——数据就静静地出现在它的内存里。发起方得到一个本地完成，表示数据已经离开本地（WRITE）或已经到达本地（READ）。

WRITE 的完整过程在[下一节](#3-一次-rdma-write-的完整过程)。READ 反过来，把对端 MR 拉回本地：

![一次 RDMA READ：A 的网卡把 B 的 MR 读回自己的 MR](/img/in-post/rdma-networking-in-containers-rdma-read.svg)

**说明**：

- ① A 的进程把 READ 的 WQE 写进 SQ，再写门铃页。WQE 的字段和 WRITE 一样：本地地址和 lkey 指明数据落到哪，对端地址和 rkey 指明从哪读。
- ② A 的网卡向 B 的网卡发读请求。请求里只有对端地址、rkey 和长度，不带数据。
- ③ B 的网卡按 rkey 查翻译表，校验地址范围和读权限（B 注册 MR 时要带 `IBV_ACCESS_REMOTE_READ`），再 DMA 读出 B 的 MR。
- ④ 读响应带着数据回到 A 的网卡。
- ⑤ A 的网卡按 lkey 查翻译表，DMA 写进 A 的 MR。
- ⑥ A 的网卡往 CQ 写一条 CQE。A 的进程轮询到它，数据就已经在自己的 MR 里了。B 这边只有网卡在干活，进程和内核都不知道被读过。

| 操作 | 数据方向 | 发起方要知道对端地址和 rkey | 对端进程事先要做什么 | 对端 CQ 里有没有完成 |
|---|---|---|---|---|
| RDMA WRITE | 本地 MR → 对端 MR | 要 | 不用做什么 | 没有 |
| RDMA WRITE WITH IMM | 本地 MR → 对端 MR，另带 32 位立即数 | 要 | 在 RQ 里放一个接收请求 | 有，带着立即数 |
| RDMA READ | 对端 MR → 本地 MR | 要 | 不用做什么 | 没有 |
| SEND / RECV | 本地缓冲区 → 对端 RECV 指定的缓冲区 | 不要 | post 一个 RECV，指定数据落到哪 | 有 |

Table: verbs 的几种传输操作

单边操作的优点正是它的缺点：对端不知道数据到了。要通知对端，有三种办法：

1. **RDMA WRITE WITH IMMEDIATE**：变体 `IBV_WR_RDMA_WRITE_WITH_IMM`，写数据的同时附带 32 位立即数，对端会消耗一个 recv WR 并产生一个 `IBV_WC_RECV_RDMA_WITH_IMM` 完成，`wc.imm_data` 里是那 32 位。对端不需要为数据准备 recv buffer（recv WR 可以 0 SGE），只需要 poll。
2. **数据里带 flag**：把 buffer 的最后几个字节当作标志位，接收方轮询内存。依赖 RDMA WRITE 的"最后一个字节最后到达"顺序保证，NCCL 的 LL / LL128 协议就是这种思路，[《NCCL 架构（下）》的「三种协议：对端怎样知道数据到了」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#六三种协议对端怎样知道数据到了)讲。
3. **再发一个 SEND**：多一次操作，延迟多一个 α。

### 3. 一次 RDMA WRITE 的完整过程

以跨机、开了 GPUDirect RDMA 的一次写为例，先看谁在什么时候动：

```mermaid
%% 图：一次 RDMA WRITE 的 α 由哪几段组成：proxy 线程提交、网卡读显存、交换机转发、对端写显存、完成通知
sequenceDiagram
  participant P as proxy 线程（CPU）
  participant N as 本端网卡
  participant G as 本端 GPU 显存
  participant S as 交换机（两层 fat-tree 三跳）
  participant N2 as 对端网卡
  participant G2 as 对端 GPU 显存
  Note over G: 数据已在显存里就位
  P->>N: ① 写 Work Request、敲门铃（用户态，几百纳秒）
  N->>G: ② DMA 读请求
  G-->>N: 数据回到网卡（PCIe 一次往返，约 1 µs）
  N->>S: ③ 发出数据包
  S->>N2: 逐跳转发（每跳亚微秒级）
  N2->>G2: ④ DMA 写入显存
  N2-->>N: ACK
  N-->>P: ⑤ 完成通知（CQE），proxy 轮询到
  Note over P,G2: 对照：NVLink 上同样一次写不到 1 µs，也没有 ① 和 ⑤
```

① 和 ⑤ 有 CPU 参与，② 和 ④ 在 PCIe 上，③ 是网络，端到端 1.5–3 µs（非实测）。再看这几步里真正被读写的记录。下面写 64 KiB，路径 MTU 4096，QP 编号沿用[建连那张图](#2-需要交换什么)：

![一次 64 KiB 的 RDMA WRITE：WQE、QP 上下文、包头、MPT 与 MTT、CQE，同一个值用同一种颜色](/img/in-post/rdma-and-gpudirect-write-records.svg)

**说明**：

- **WQE**：前半是本地的来源（addr、lkey、长度），后半是对端的目标（remote_addr、rkey）。WQE 里没有对端的 QPN，它在 QP 上下文里，建连时就填好了。
- **包头**：每个包都带对端 QPN 和递增的 PSN，网卡靠 PSN 判断有没有丢包。目标地址和 rkey 只在首包里，立即数只在末包里。
- **MPT 与 MTT**：接收方网卡用 rkey 找到 MPT 条目，核对地址在范围内、权限是 REMOTE_WRITE，再按偏移查 MTT 得到总线地址。这个例子注册的是显存，总线地址落在 GPU 的 BAR1 里。
- **CQE**：接收方 CPU 只看到这一条。`imm_data` 是发送方填的 65536，NCCL 用它表示大小；`qp_num` 是接收方自己的 QP。
- 错误也从 CQE 里看：`status` 不是 `IBV_WC_SUCCESS` 就是出错，NCCL 日志里最常见的 12 是 `IBV_WC_RETRY_EXC_ERR`。

### 4. NCCL 为什么主要用 RDMA WRITE

读 `net_ib/p2p.cc` 的 `ncclIbMultiSend`，NCCL 发送数据的核心就是一段 RDMA WRITE：

```cpp title='ncclIbMultiSend：NCCL 发送数据就是一段 RDMA WRITE'
// src/transport/net_ib/p2p.cc, ncclIbMultiSend（2.32.3，有删节）
for (int r=0; r<nreqs; r++) {
  struct ibv_send_wr* wr = comm->wrs+r;
  // ...
  wr->opcode = IBV_WR_RDMA_WRITE;
  wr->send_flags = 0;                          // 数据 WR 不产生完成
  wr->wr.rdma.remote_addr = slots[r].addr;     // 接收方在 FIFO 里告诉我们的目标地址
  wr->next = wr + 1;
}
// 默认按下标匹配（BY_INDEX），立即数里放大小；按 ID 匹配时放请求编号
uint32_t immData = comm->base.recvMatchingScheme == BY_ID ? (uint32_t)(reqs[0]->id % UINT32_MAX) : reqs[0]->send.size;
// ...
struct ibv_send_wr* lastWr = comm->wrs+nreqs-1;
if (nreqs > 1 ||
    (!(comm->base.remOooRq && comm->base.localOooRq) && comm->ar && reqs[0]->send.size > ncclIbArThreshold)) {
  // When Adaptive Routing is enabled, send the bulk of the data first as an
  // RDMA Write.
  lastWr++;
  // ...
}
lastWr->wr_id = wr_id;
lastWr->opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
lastWr->imm_data = htobe32(immData);
lastWr->send_flags = IBV_SEND_SIGNALED;        // 只有最后一个 WR 产生完成
```

它选 RDMA WRITE 而不是 SEND，原因有四：

- **接收方不需要为每个消息 post 带 buffer 的 RECV**。SEND 要求接收方预先 post 一个足够大的 recv buffer，且 buffer 大小必须按最大消息准备；RDMA WRITE 的目标地址由接收方在 FIFO 里精确告知，数据直接落到它最终该在的位置（GDR 下就是 GPU 的 channel buffer）。
- **接收方 CPU 不参与数据面**。NCCL 的接收方是 GPU kernel 在轮询 channel buffer 的 flag（Simple 协议）或数据自带的 flag（LL / LL128），proxy 线程只需知道"这次接收完成了"以更新计数。RDMA WRITE 让数据直接进显存，proxy 什么也不用搬。
- **用 immediate 传大小**。`immData = reqs[0]->send.size`：接收方在 `ncclIbTest` 里 poll 到 `IBV_WC_RECV_RDMA_WITH_IMM` 时，把 `wc->imm_data` 记进这个请求的完成记录（`cmplsRecords->sizes[0]`），从而得知实际收了多少字节——这就是 NCCL 检测接收完成的机制。多个请求合并（multi-send，`nreqs > 1`）时，立即数放不下多个大小，NCCL 改为把一组大小 RDMA WRITE 到对端的完成记录里。
- **与 adaptive routing 兼容**。IB 网络开 adaptive routing 后包可能走不同路径乱序到达，`RDMA_WRITE_WITH_IMM` 的完成要等它之前所有数据落地才产生（RC 语义保证），所以大于 `NCCL_IB_AR_THRESHOLD`（默认 8192 字节）的消息拆成"一个大 RDMA_WRITE + 一个 0 字节 RDMA_WRITE_WITH_IMM"，让立即数在数据全部到达后才触发对端完成。

RDMA READ 不用来搬集合通信的数据，2.32.3 里只在三种地方出现：

- **GDR 接收后的 flush**（`ncclIbIflush`）：读一次自己刚收到的缓冲区，保证数据已经落进显存，[第八章](#4-flush为什么收完还要读一次)解释为什么需要它。
- **端口故障切换**（`net_ib/p2p_resiliency.cc`，默认关闭）：一个端口出错后，发送方读对端的完成记录，确认哪些数据已经到了、哪些要重发。
- **单边接口的 get**（`net_ib/gin.cc`）：上层要读对端内存时用，和 all-reduce 这类集合通信无关。

### 5. 接收方怎么告诉发送方"往哪写"

单边 WRITE 需要发送方知道对端的地址和 rkey。NCCL 的做法是一个**反向的 FIFO**（`struct ncclIbSendFifo`）：接收方先把地址写给发送方，发送方才写数据。

```mermaid
%% 图：接收方告诉发送方往哪写：先 post recv 并用 RDMA WRITE 送 FIFO 元素，发送方每轮检查一次、到了再发数据，末尾 WITH_IMM 产生对端完成
sequenceDiagram
    participant RP as 接收方 proxy
    participant RN as 接收方 NIC
    participant SN as 发送方 NIC
    participant SP as 发送方 proxy
    RP->>RN: ncclIbIrecv：每个 QP post 一个 0 SGE 的 recv WR
    RP->>RN: ncclIbPostFifo：post RDMA WRITE，内容是 FIFO 元素 (addr, size, rkeys, tag, idx)
    RN->>SN: FIFO 元素落到发送方 comm 的 ctsFifo 槽位（64 字节）
    Note over SP: 每轮调 ncclIbIsend：首元素 idx 等于 fifoHead+1 才校验 tag
    SP->>SN: ncclIbMultiSend：post RDMA WRITE 链（数据，send_flags = 0，不产生完成）
    SP->>SN: 末尾一个 RDMA WRITE WITH IMM（imm_data = size，IBV_SEND_SIGNALED）
    SN->>RN: 数据包直达 slots 里给出的 addr（GDR 下就是 GPU channel buffer）
    SN->>RN: WITH IMM（AR 开启且消息大于阈值时是 0 字节）
    RN-->>SN: ACK（RC 可靠传输，由网卡完成）
    RN->>RP: CQE IBV_WC_RECV_RDMA_WITH_IMM，消耗那个 0 SGE recv WR
    SN->>SP: CQE IBV_WC_RDMA_WRITE，wr_id 对应本次请求
    Note over RP,SP: 双方 ncclIbTest 各 poll 到一个完成，接收方由 wc.imm_data 得知收了多少字节
```

**说明**：

1. 接收方 `ncclIbIrecv`：为每个 QP post 一个 0 SGE 的 recv WR。
2. 接收方 `ncclIbPostFifo`：把 `{addr, size, rkeys[], tag, idx}` 用 RDMA WRITE 写到发送方的 `comm->ctsFifo[slot]`。
3. 发送方 `ncclIbIsend`：看 `slots[0].idx == fifoHead+1`（对端的 FIFO 元素到了）是否成立；不成立就返回 `request = NULL`，proxy 下一轮再调。`nreqs > 1` 时首元素到了，其余元素自旋等齐。
4. 发送方校验 tag，`ncclIbMultiSend`：RDMA WRITE 数据到 `slots[r].addr` / `rkeys`。
5. 接收方 `ncclIbTest` 轮询 CQ，收到 `RECV_RDMA_WITH_IMM`，记录 `imm_data` 为大小。

两侧 proxy 与两侧网卡之间谁等谁：接收方先动（post recv、写 FIFO），发送方在 FIFO 首元素到达前每次调 `ncclIbIsend` 都直接返回，由 proxy 下一轮再试；数据 WRITE 本身不产生对端完成，是最后那个 WITH_IMM 让接收方的 CQ 里冒出一个 CQE。

`ncclIbSendFifo` 每个元素 64 字节（`static_assert` 保证 32 字节对齐），含 `addr`、`size`、`rkeys[NCCL_IB_MAX_DEVS_PER_NIC]`（合并多网卡时每设备一个 rkey）、`nreqs`、`tag`、`idx`。这是一个"接收方驱动"（receiver-driven）的设计：接收方先说"准备好了，这里是地址"，发送方才写。它也是 NCCL 的一种流控——发送方永远不会写到接收方没准备好的地方，channel buffer 里的 `NCCL_STEPS` 个 slot 通过这个 FIFO 循环复用。

![ncclIbSendFifo 的字段布局、两侧的 fifo 数组与 idx 判定](/img/in-post/rdma-and-gpudirect-sendfifo-layout.svg)

**说明**：

- 两侧的数组形状相同：`NET_IB_MAX_REQUESTS` = 256 行，每行 `NCCL_NET_IB_MAX_RECVS` = 8 个元素。图里每次只收一个请求（`nreqs` = 1），只用每行的第 0 个。
- 接收方在 `remCtsFifo.elems[slot]` 里填好元素，`idx` 填 `fifoHead + 1`，用 RDMA WRITE 写到发送方 `ctsFifo` 的同一个 slot，然后 `fifoHead` 加 1。两侧各有一个 `fifoHead`，各数各的。
- 发送方只比较 `ctsFifo[slot][0].idx` 与 `fifoHead + 1`：相等说明元素到了；不等就返回 `request = NULL`，由 proxy 下一轮再调 `ncclIbIsend`。
- `idx` 不取模，一直递增，同一个 slot 隔 256 次才复用，前一轮留下的 `idx` 不会等于这一轮的期望值；发完后发送方还把 `ctsFifo[slot][0]` 整个清零。

在两本账上：一次数据传输的延迟是"FIFO 写（一次 RDMA WRITE，约 1–2 µs）+ 数据写 + 完成"，比纯 SEND/RECV 多一个 α，但 NCCL 的 FIFO 是流水化的——接收方总是提前 post 好多个 slot，稳态下 FIFO 写不在关键路径上。带宽上，每次数据传输额外的开销只有 64 字节的 FIFO 元素和一个 0 字节的 IMM，可以忽略。

{% include anim.html name="rdma-and-gpudirect-gdr-write-steps" title="路径 C 上一次 RDMA WRITE 的逐步演示（512 KiB、1 个 QP、IB 开 adaptive routing）" %}

### 6. 这些对象各在哪、活多久

第三到六章建出来和用到的对象，汇总成一张表，「活在哪」一列对应[路径 B 的图](#三verbs-对象pdqp-与-cq)里的位置：

| 对象 | 谁创建 | 活在哪 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `ibv_context`（设备句柄） | `ibv_open_device`，每张网卡一个 | 用户态句柄 + 内核的 uverbs 对象 | 到 `ibv_close_device` | 仅本进程 |
| PD（Protection Domain） | `ibv_alloc_pd`<br/>NCCL 每张网卡一个，按 `pdRefs` 引用计数共享（`ncclIbInitCommDevBase`） | 内核里的记录（uverbs）与网卡里的保护域编号 | 引用计数回到 0 才 `ibv_dealloc_pd` | 仅本端：MR 与 QP 必须同 PD 才能配合 |
| MR（Memory Region） | `ibv_reg_mr` / `ibv_reg_dmabuf_mr`<br/>NCCL 统一走 `ncclIbRegMrDmaBufInternal2` 的 cache | pin 住的页在用户态内存（路径 B）或显存（路径 C）<br/>翻译表在 ICM 的 MPT / MTT，网卡缓存一部分 | cache 引用计数回到 0 才真正反注册 | 本端凭 lkey，对端凭 rkey |
| lkey / rkey | `ibv_reg_mr` 返回的两个 32 位数 | 只是数字，填在 `sge.lkey` 与 `wr.rdma.rkey` 里 | 与 MR 同寿 | lkey 不出本机<br/>rkey 要带外交给对端（[第五章](#五连接建立)） |
| QP（Queue Pair） | `ibv_create_qp`<br/>NCCL 每条连接 `NCCL_IB_QPS_PER_CONNECTION` 个，轮转分配到合并的网卡上 | SQ / RQ 在用户态内存<br/>QP 上下文在 ICM，网卡缓存正在用的 | 到 `ibv_destroy_qp`，即连接关闭 | 本端持句柄<br/>对端只知道它的 QPN |
| CQ（Completion Queue） | `ibv_create_cq`<br/>NCCL 每个通信端每网卡一个，深度 `2*MAX_REQUESTS*nqps` | 用户态内存里的一圈 CQE，网卡写进来、核直接读 | 到 `ibv_destroy_cq` | 仅本端，可被多个 QP 共享 |
| WR（Work Request） | 调用者填 `ibv_send_wr` 结构，`ibv_post_send` 把这条链挂进发送队列 | 结构体在调用者这边<br/>队列条目在 QP 的发送队列里 | 队列条目要等它之后某个 signaled 完成被 poll 出来才释放<br/>WR 指向的数据 buffer 要等完成后才能改（inline 除外） | 仅本端 |
| 门铃页（doorbell，UAR） | 不是 verbs 对象，应用看不到<br/>mlx5 驱动在打开设备时把网卡的门铃页映射进进程，建 QP 时分给它一个 | 网卡上的寄存器，映射在进程地址空间里 | 设备打开期间 | 仅本进程<br/>`ibv_post_send` 里由驱动写它 |
| pinned 页 | `ibv_reg_mr` 时内核做的 `get_user_pages` | 主机物理内存，不可换出、不可迁移 | 到反注册 | 对应用透明，网卡凭总线地址访问 |
| GPU BAR1 映射 | `nvidia-peermem` 的 `nvidia_p2p_get_pages`，或 DMA-BUF 的 `cuMemGetHandleForAddressRange` + attach | 显存，同时出现在 PCIe 地址空间的 BAR1 窗口里 | MR 存续期间 | 网卡（对它发 PCIe 事务）<br/>开了 GDRCopy 时 CPU 也能直接读写（[第九章](#九gdrcopy-与-gpudirect-家族)） |

Table: verbs 与 GPUDirect 的关键对象：谁创建、活在哪、活多久、谁能看见

## 七、链路层与多路径：InfiniBand、RoCE v2、多 QP 与 MRC

![路径 B 上的第七章：链路层（网线与交换机：InfiniBand 或 RoCE v2）](/img/in-post/rdma-and-gpudirect-pathb-ch7.svg)

数据离开网卡以后走的是链路层。verbs 和上面几章都不变，变的是网线另一端：InfiniBand 交换机，或者以太网交换机加 RoCE v2。这一章讲三处差别：建连时地址怎么填，网络要不要配成无损，一条大流怎样用上多条路径。

### 1. 同一套 verbs，两种链路

RDMA 的 verbs 接口与传输语义（RC / UC / UD、WRITE / READ / SEND）是 InfiniBand 规范定义的；RoCE（RDMA over Converged Ethernet）把 IB 的传输层原样搬到以太网上：

|  | InfiniBand | RoCE v2 |
|---|---|---|
| 链路层 | IB 链路层，专用交换机 | 以太网，普通以太网交换机 |
| 网络层 | IB 网络层（GRH 可选） | IPv4 / IPv6（IB 传输报文封装在 UDP 4791 里） |
| 寻址 | LID（16 位，子网管理器 SM 分配）；GID 由端口 GUID 生成 | GID = IPv6 地址或 IPv4 映射地址（RoCE 没有 LID），由网卡上配的 IP 生成：没配 IP，就没有能跨机用的 GID |
| 路由 | SM 计算的转发表，子网内 LID 转发 | 普通 IP 路由，可跨三层 |
| 无损保证 | 链路层信用（credit-based）流控 | PFC（Priority Flow Control）逐跳暂停 |
| 拥塞控制 | IB CC（较少启用）+ adaptive routing | ECN 标记 + DCQCN（网卡侧速率控制） |
| MTU | 256 B … 4096 B（active_mtu，通常 4096） | 同以太网，通常 1024 … 4096 B 的 IB MTU |
| 管理 | 需要 SM（opensm 或交换机内置） | 不需要 SM；靠 DHCP / 静态 IP 与 ARP |
| `ibv_devinfo` 里的 `link_layer` | `InfiniBand` | `Ethernet` |

Table: InfiniBand 与 RoCE v2 的逐层对照

对上层软件——包括 NCCL——两者几乎透明：同一个 `libibverbs`，同一个 `mlx5` 驱动，同一份 `net_ib/` 代码。差别集中在两处：**地址向量的填法**与**网络配置的正确性**。

### 2. 寻址：LID 还是 GID

IB 子网内，`ah_attr.is_global = 0`，只填 `dlid`；RoCE 没有 LID，必须 `is_global = 1`，填 `grh.dgid`（对端 GID）、`grh.sgid_index`（本端用哪个 GID 发）、`hop_limit`、`traffic_class`。`ncclIbQpRtr` 的分支正是按 `linkLayer == IBV_LINK_LAYER_ETHERNET` 走 GRH 路径；IB 路径下若两端 subnet prefix 不同，还会用 FLID（IB 路由器场景，`NCCL_IB_ROUTABLE_FLID_GID_INDEX`）。

RoCE 的 GID 表是问题的来源。一个端口的 GID 表通常有多个条目：每个 IP 地址（IPv4 与 IPv6、每个 VLAN）各有 RoCE v1 和 RoCE v2 两个 GID。`show_gids`（Mellanox OFED 自带脚本）能列出来：

```text title='show_gids 的输出：GID 索引、IPv4、RoCE 版本'
DEV     PORT  INDEX  GID                                       IPv4            VER   DEV
mlx5_0  1     0      fe80:0000:0000:0000:xxxx:xxff:fexx:xxxx                   v1    eth0
mlx5_0  1     1      fe80:0000:0000:0000:xxxx:xxff:fexx:xxxx                   v2    eth0
mlx5_0  1     2      0000:0000:0000:0000:0000:ffff:0a00:0105  10.0.1.5        v1    eth0
mlx5_0  1     3      0000:0000:0000:0000:0000:ffff:0a00:0105  10.0.1.5        v2    eth0
```

要跨三层路由必须用 RoCE v2 的 IPv4 映射 GID（这里是索引 3）。选错索引的后果是连接建立能成功（metadata 通过 TCP 交换不受影响）但第一个 RDMA 包发不到对端，最终 `IBV_WC_RETRY_EXC_ERR`。

### 3. `NCCL_IB_GID_INDEX` 为什么经常要手工指定

`net_ib/connect.cc` 的 `ncclIbGetGidIndex` 是 NCCL 的选择逻辑，它是一棵两层的判定树：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：NCCL 怎么给一个端口挑 GID 索引：IB 看有没有可路由的 FLID，RoCE 先看 NCCL_IB_GID_INDEX，否则遍历 GID 表按地址族、RoCE 版本与地址前缀择优
flowchart TB
  S["<b>ncclIbGetGidIndex</b><br/>为这张网卡的这个端口挑一个本端 GID 索引"]
  S --> Q1{"端口的 link_layer 是 InfiniBand？"}
  Q1 -- "是" --> F{"NCCL_IB_ROUTABLE_FLID_GID_INDEX 指的那条 GID<br/>FLID 字段非 0？"}
  F -- "是" --> FU["<b>用这条</b><br/>IB 路由器场景，跨子网要走 FLID"]
  F -- "否" --> Z["<b>用索引 0</b><br/>IB 子网内靠 dlid 寻址，GID 不参与"]
  Q1 -- "否：RoCE" --> Q2{"NCCL_IB_GID_INDEX 大于等于 0？"}
  Q2 -- "是" --> U["<b>用用户指定的索引</b><br/>也就是 show_gids 里目标 IP 那条 v2 行"]
  Q2 -- "否：自动选" --> LP["<b>遍历 GID 表</b><br/>• 当前选择从索引 0 起<br/>• 索引 1 到 gid_tbl_len − 1 逐个当候选<br/>• 每次调 ncclUpdateGidIndex 比较"]
  LP --> C{"候选的地址族、RoCE 版本、地址前缀都对，<br/>且不是 link-local？"}
  C -- "都对" --> R["<b>换成这个候选</b><br/>继续看下一个索引"]
  C -- "有一项不对" --> K["<b>保持当前选择</b><br/>继续看下一个索引"]
```

判定树里 RoCE 那一侧的三个条件各由一个环境变量给出：

- **地址族**：`NCCL_IB_ADDR_FAMILY`，默认 IPv4；
- **RoCE 版本**：`NCCL_IB_ROCE_VERSION_NUM`，默认 2，值从 `/sys/class/infiniband/<dev>/ports/<port>/gid_attrs/types/<index>` 读；
- **地址前缀**：`NCCL_IB_ADDR_RANGE`，形如 `10.0.1.0/24`，不设就不筛。

`NCCL_IB_GID_INDEX`（`ncclParamIbGidIndex`）默认 -1，即走自动选择。近几年版本的自动选择在"一个端口一个 IPv4"的简单配置下通常能选对；需要手工指定的情形是：

- 端口有多个 IP（多 VLAN、bond 的子接口），自动选择可能挑到不可路由的那个；
- 需要用 IPv6 而没设 `NCCL_IB_ADDR_FAMILY`；
- 老版本 NCCL（2.18 之前）没有自动选择，默认索引 0 是 RoCE v1 link-local，跨三层必挂——这是 "RoCE 一定要设 `NCCL_IB_GID_INDEX=3`" 这条经验的来源；
- 混用不同厂商的网卡，GID 表布局不同。

检查方法：`show_gids` 找到目标 IP 对应的 v2 行，把 INDEX 填给 `NCCL_IB_GID_INDEX`；用 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET` 看出错时打印的 `localGid` / `remoteGids`（`ncclIbTest` 出错时在 RoCE 链路上会把两端 GID 一起打出来，就是给这个用的）。

### 4. 无损与拥塞：信用流控 vs PFC + ECN

RDMA 的 RC 传输假设**网络基本不丢包**：它的重传是 go-back-N（丢一个包，之后的全部重发），一次超时要等 $$4.096\,\mu s \times 2^{\text{timeout}}$$ 量级，丢包率千分之一就能把带宽打掉一半以上。

InfiniBand 的链路层信用机制保证不丢：接收方按 buffer 空间发信用，发送方只在有信用时发包，逐跳、逐 VL（Virtual Lane）执行，硬件级、无需配置。拥塞靠 adaptive routing 分散和（较少启用的）IB CC 处理。

以太网天生会丢包，RoCE v2 靠两套机制凑出近无损。一套只管紧邻的一跳，一套跨越整条路径：

![RoCE 的两套机制：PFC 逐跳暂停，ECN 与 CNP 端到端降速](/img/in-post/hardware-interconnect-pfc-ecn.svg)

**1、PFC（Priority Flow Control，802.1Qbb）：逐跳的硬保证。** 某个优先级（RoCE 流量通常放在优先级 3）的入口队列长度超过阈值时，交换机向紧邻的上一跳发 PAUSE 帧，让它停发。拥塞持续存在时，PAUSE 会从拥塞点一跳一跳传回源端，沿途每一跳的队列都被按住，与拥塞无关的流也跟着变慢。微软在 SIGCOMM 2016 的论文《RDMA over Commodity Ethernet at Scale》里把这类被连累的流叫 victim flow，并记下了他们在生产网络里真的撞上的 PFC 死锁，所以大规模部署时 PFC 用得很谨慎。

**2、ECN（Explicit Congestion Notification）：端到端的软调节。** 交换机在队列开始积压时给经过的包打标记，标记随数据走到接收方；接收方网卡回一个 CNP（Congestion Notification Packet）给发送方，发送方网卡上的 DCQCN 算法据此降速。要等标记走完这一圈才生效，好处是降速发生在源头，不会把上游链路一起按住。

两者的分工：DCQCN 先把速率压下来，顺带减少 PAUSE 帧的数量；真正防住丢包的仍然是 PFC，它是最后一道防线。这些配置分布在交换机（PFC 优先级、ECN 阈值、DSCP 到队列的映射）和网卡（DSCP 值、DCQCN 参数）两边，任何一边没配对，表现就是多机 nccl-tests 的大消息带宽远低于单机，而且抖动大。

NCCL 这一侧能影响的只有**流量分类**：`NCCL_IB_TC`（`ncclParamIbTc`，默认 -1，在 `ncclIbQpRtr` 里填到 `grh.traffic_class`）决定 RoCE 包的 DSCP 值（TC 的高 6 位），交换机按它映射到优先级队列；`NCCL_IB_SL`（`ncclParamIbSl`）对应 IB 的 Service Level。集群网络为 RoCE 配置的无损优先级如果对应 DSCP 26（TC = 104），NCCL 必须设 `NCCL_IB_TC=104` 才能落到无损队列——否则流量走有损队列，表现为多机带宽随规模急剧下降、日志里偶发 status 12。`NCCL_IB_FIFO_TC` 可以给控制面的 FIFO 写单独指定一个 TC（比如更高优先级），避免控制消息排在大数据后面。

带宽的账上，配置正确的 RoCE v2 与同速率 IB 的大消息带宽相近（都能到线速的 90% 以上）；延迟的账上，**空载、同 ToR 单跳、小消息的条件下两者的单向延迟都在 1 µs 量级**，RoCE 并不天生更慢：OSU 在同一平台、同一张 ConnectX-4 100 Gbps 上测得 IB 单向 1.05 µs、RoCE 单向 1.03 µs。差别不在空载延迟，而在**它需要一整套无损配置才能保持这个延迟**——PFC 加 ECN/DCQCN 一旦配错或网络进入有损与排队状态，尾延迟就会跑掉：微软在 2 万台服务器的生产数据中心里用 512 字节探测测到的 RDMA RTT p99 是 90 µs（同期 TCP 是 700 µs），而网络几乎空载时 RDMA p99 只有 50 µs——同一套 RoCE，p99 在排队下涨了近一倍（《RDMA over Commodity Ethernet at Scale》，SIGCOMM 2016）。这才是"IB 更省心、RoCE 更便宜但需要网络团队"这条经验的技术内容。

### 5. 一条大流怎样用上多条路径：多 QP 与自适应路由

leaf 与 spine 之间有很多条上行，但一条 RC QP 默认只走其中一条：以太网用 ECMP 按流的五元组算哈希，IB 由子网管理器静态算路由。AI 训练的流少而大，两条大流落在同一条上行上就各拿一半带宽，旁边的上行却空着（[《硬件互联》的「fat-tree 与超额订阅」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#1-fat-tree-与超额订阅)）。解决办法有两类。

**第一类：把一条大流拆成多个 QP。** 每个 QP 单独哈希，落到不同上行的概率变大。NCCL 有两个参数：`NCCL_IB_QPS_PER_CONNECTION`（默认 1）决定每条连接建几个 QP，`NCCL_IB_SPLIT_DATA_ON_QPS`（默认 0）决定同一个消息要不要切到所有 QP 上。4 个 QP、连续 4 个 256 KiB 的消息，两种设置下的分布是：

![4 个 QP、4 个 256 KiB 消息：默认按消息轮转，打开切分后每个消息分到 4 个 QP](/img/in-post/rdma-and-gpudirect-multi-qp-split.svg)

**说明**：

- **选 QP**：消息编号 id 的第 i 块走 `(id × 每个消息用的 QP 数 + i) % QP 总数`。默认每个消息只用 1 个 QP（合并了多张网卡时，每张网卡 1 个），所以依次轮转。
- **切块**：打开切分后，`ncclIbMultiSend` 把消息按 128 字节对齐切开（`IB_WRITE_CHUNK_ALIGNMENT`，各设备速率不同时按速率分配大小），依次 post。
- **代价**：切分后每个消息变成更多更小的 WR，小消息延迟略增，QP 上下文也占得更多。RoCE 网络上 ECMP 哈希不均时，`NCCL_IB_QPS_PER_CONNECTION=2` 或 `4` 是常见的调优项；IB 上通常靠交换机的自适应路由就够了。

**第二类：让交换机逐包选路（adaptive routing，AR）。** 同一个 QP 的包走不同路径，会乱序到达。

`NCCL_IB_ADAPTIVE_ROUTING`（默认 -2 表示自动：IB 链路层开、RoCE 关）决定 `comm->ar`，进而决定是否把大消息拆成"RDMA_WRITE + 0 字节 WITH_IMM"两个 WR——原因在[第六章](#4-nccl-为什么主要用-rdma-write)：立即数必须在数据全部落地后才触发完成。`NCCL_IB_AR_THRESHOLD` 默认 8192 字节，小于它的消息不拆。

RoCE 上默认关，原因在网络和网卡，不在 NCCL。以太网 fabric 默认用 ECMP 按流哈希，一条 QP 的包始终走同一条路径，本来就不乱序。要在以太网上逐包选路，两端都得支持：

- **交换机逐包自适应路由**：例如 NVIDIA Spectrum-X 的 Spectrum-4 交换机把同一条流的包喷洒（packet spraying）到多条路径上（[NVIDIA 2024-10 的 SuperNIC 介绍](https://developer.nvidia.com/blog/powering-next-generation-ai-networking-with-nvidia-supernics/)）；
- **接收端网卡做乱序放置**：OOO（Out-of-Order，乱序）data placement 让乱序到达的包直接写进目标内存，而不是当成丢包、触发重传。[MLNX_OFED 文档](https://docs.nvidia.com/networking/display/mlnxofedv23102131201lts/out-of-order+(ooo)+data+placement)写明 ConnectX-5 起、RC / XRC / DC QP 支持，按 QP 配置；NVIDIA 介绍 SuperNIC 时把它叫作 direct data placement。

缺一边时开 AR 都不划算：fabric 不喷洒，`NCCL_IB_ADAPTIVE_ROUTING=1` 只是让每个大消息多付一个 WR；fabric 喷洒而网卡不做乱序放置，乱序包按丢包重传，带宽反而下降。NCCL 能保证的只是"立即数最后到"这一半，另一半是交换机和网卡的配置，所以它在 RoCE 上默认不开。

> [!NOTE] NCCL 2.32.3 里两个默认关闭的网络选项
> - **乱序接收队列**：`NCCL_IB_OOO_RQ`（默认 0）用 mlx5 的能力建一种允许乱序的 QP（`MLX5DV_QP_CREATE_OOO_DP`），要求两端网卡都支持并且 AR 开着。打开后大消息不再拆成两个 WR，接收方改用立即数里的请求编号匹配。
> - **端口故障切换**：`NCCL_IB_RESILIENCY_PORT_FAILOVER`（默认 0）在合并了多张网卡时起作用。一张网卡出错后，发送方先用 RDMA READ 读对端的完成记录，查出哪些块已经送到，只把没送到的换到另一张网卡的 QP 上重发。`NCCL_IB_RESILIENCY_PORT_RECOVERY`（默认 0）再尝试把坏掉的端口恢复回来。

### 6. MRC：把多路径做进传输层

多 QP 是软件在 RC 之上绕，自适应路由要交换机和网卡配合。**MRC（Multipath Reliable Connection）**把多路径做进传输协议本身：它扩展 RoCEv2，面向普通的 best-effort 以太网（[论文](https://arxiv.org/html/2606.18170)）。和 RC 相比改了三处：

- **选路**：发送端网卡在每个包里填一个 EV（Entropy Value），逐包变化，网络按它选路径；也可以用 SRv6 由发送端直接指定经过哪些交换机。一条连接的包就这样散到多条路径上。
- **乱序**：每个包都带自己要写到的内存地址，先到先写。在途的包数有上限（一个滑动窗口），两端各用一张位图记哪些 PSN 到了。
- **丢包**：接收端用 SACK 报告缺哪些包，发送端只补缺的，不再像 RC 那样从丢的那个包开始全部重发。

| | 单个 RC QP | NCCL 多 QP | 自适应路由 | MRC |
|---|---|---|---|---|
| 一条连接能走几条路径 | 1 | 最多等于 QP 数，看哈希 | 多条，逐包 | 多条，逐包 |
| 谁决定路径 | 交换机按流哈希，或子网管理器 | 同左，每个 QP 各算一次 | 交换机 | 发送端网卡 |
| 乱序怎么办 | 不乱序 | 每个 QP 内不乱序，NCCL 等齐所有 QP | 接收端网卡做乱序放置 | 协议本身允许乱序写入 |
| 丢一个包 | 从它开始全部重发 | 同左，只影响一个 QP | 仍按 RC 的规则重传 | 只补缺的 |
| 要改什么 | 无 | 环境变量 | 交换机与网卡都要支持 | 两端网卡都要支持，不能和 RC 互通 |

Table: 一条大流用上多条路径的几种做法

编程接口上，注册内存仍用 `libibverbs`，QP 和 CQ 换成新的一组 `mrc_qp`、`mrc_cq`，数据操作只留 WRITE 和 WRITE WITH IMM，正好是 NCCL 用的那两种。MRC 于 2026 年 5 月公开，[规范经 OCP 发布](https://www.opencompute.org/documents/ocp-mrc-1-0-pdf)，做在 800 Gb/s 一代的网卡里，OpenAI 称[已用在自己最大的 GB200 集群上](https://openai.com/index/mrc-supercomputer-networking/)。NCCL 2.32.3 的 `net_ib/` 里没有针对它的代码，所以本文其余部分仍以 RC 为准。

## 八、GPUDirect RDMA

第八、九章是路径 C。它和路径 B 只差一处：第四章注册的内存从主机内存里的 staging buffer 换成显存，网卡经 GPU 的 BAR1 直接读写 HBM。对象、建连、发送与完成、链路层都和路径 B 一样。

![路径 C：RDMA + GPUDirect RDMA，网卡经 BAR1 读显存，在 PCIe switch 内转发](/img/in-post/rdma-and-gpudirect-path-c.svg)

**说明**：

- **PCIe switch**：路径 A、B 的数据要从 switch 上行到 root complex 再下来，路径 C 在 switch 内转发。GPU 与网卡之间如果要经过 root complex，NCCL 默认不开 GDR（[「`NCCL_NET_GDR_LEVEL`」一节](#2-nccl_net_gdr_level距离多远还开-gdr)）。
- **BAR1 窗口**：一段显存映射进 GPU 的 BAR1 后出现在 PCIe 地址空间里，网卡对这段地址发读写，就是在读写 HBM（[「网卡怎么 DMA 到显存」一节](#1-网卡怎么-dma-到显存)）。
- **主机内存**：数据不再经过，但 SQ、CQ 还在里面，核照样要写 WQE、写门铃、轮询 CQ。

### 1. 网卡怎么 DMA 到显存

PCIe 上任何设备都可以向另一个设备的 BAR（Base Address Register）窗口发起读写事务——这是 PCIe P2P，[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)讲过。GPU 把一部分显存映射进它的 BAR1（A100 / H100 的 BAR1 大小与显存相当，需要 Large BAR 支持），网卡的 DMA 引擎向 BAR1 里的地址发 PCIe 读写，就直接访问了显存。数据在 PCIe switch 内从网卡的下行口转到 GPU 的下行口，不上 root complex，不进主机内存。

问题在于软件：`ibv_reg_mr` 拿到一个地址，要 pin 页、查物理地址。显存的虚拟地址在 CPU 的页表里没有物理页——它是 GPU 的地址空间。所以 RDMA 驱动需要一个"如何把这个地址翻译成 BAR1 里的总线地址"的插件，有两条路：

- **`nvidia-peermem` 内核模块**（旧名 `nv_peer_mem`）：向 RDMA 子系统注册一个 peer memory client；`ibv_reg_mr` 收到显存地址时，`ib_core` 发现不是普通内存，调 `nvidia-peermem` → NVIDIA 驱动的 `nvidia_p2p_get_pages` 拿到 BAR1 里的物理页（2 MB 粒度）→ 写进 MTT。对应用透明：还是 `ibv_reg_mr(pd, cudaMalloc 的指针, ...)`。要求 `nvidia-peermem` 模块已加载（`lsmod | grep peermem`），且它是 out-of-tree 的，随 NVIDIA 驱动一起编译。
- **DMA-BUF**：Linux 内核标准的跨设备 buffer 共享机制。应用调 `cuMemGetHandleForAddressRange(&fd, ptr, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0)` 让 NVIDIA 驱动为这段显存导出一个 dma-buf 文件描述符，再 `ibv_reg_dmabuf_mr(pd, offset, length, iova, fd, access)` 让网卡驱动 attach 这个 dma-buf、拿到映射。不需要 `nvidia-peermem`，走内核主线 API（内核 5.12+，rdma-core 34+，对应符号版本 `IBVERBS_1.12`，CUDA 11.7+，NVIDIA 开源内核模块或 R515+ 驱动）。这是未来的方向，也是容器与不能加载第三方模块的环境里的唯一选择。

两条路从同一个显存指针出发，在不同层分叉，最后汇合到同一张网卡翻译表；NCCL 的选择顺序是先试 DMA-BUF、失败再落到 peermem：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：网卡怎么 DMA 到显存：先试 DMA-BUF 导出 fd 再 ibv_reg_dmabuf_mr，失败则落到 nv_peermem 的 ibv_reg_mr
flowchart TB
  APP["<b>显存指针</b><br/>• cudaMalloc 返回的设备地址<br/>• NCCL channel buffer 或用户 buffer"]
  Q1{"DMA-BUF 可用？<br/>ncclIbDmaBufSupport 且 dmaBufSupported"}
  APP --> Q1
  Q1 -- "是" --> CUH["<b>cuMemGetHandleForAddressRange</b><br/>NVIDIA 驱动为这段显存导出 dma-buf fd"]
  CUH --> REGD["ibv_reg_dmabuf_mr(pd, offset, len, iova = addr, fd)"]
  REGD --> ATT["<b>ib_core / mlx5</b><br/>• dma_buf_attach + map<br/>• 拿到 BAR1 总线地址的 sg 表（内核主线 API）"]
  Q1 -- "否：FALL-THROUGH to nv_peermem" --> REGM["<b>ibv_reg_mr(pd, 显存指针, len)</b><br/>与注册主机内存的调用完全一样"]
  REGM --> IBC["<b>ib_core：普通 pin 页失败</b><br/>查询已注册的 peer memory client"]
  IBC --> PM["<b>nvidia-peermem（out-of-tree 模块）</b><br/>nvidia_p2p_get_pages，2 MB 页粒度"]
  PM --> ATT2["BAR1 里的物理页列表"]
  ATT --> MTT["<b>写进 NIC 的 MPT / MTT</b><br/>返回 lkey / rkey"]
  ATT2 --> MTT
  MTT --> DMA["<b>之后的 NIC DMA</b><br/>• 直接对 BAR1 地址发 PCIe 读写<br/>• 不经 root complex，主机内存不在数据面"]
  classDef dmabuf fill:#e8f4fd,stroke:#3a7bd5;
  classDef peer fill:#fff3e0,stroke:#e08a1e;
  classDef common fill:#e9f7ef,stroke:#2e8b57;
  class CUH,REGD,ATT dmabuf;
  class REGM,IBC,PM,ATT2 peer;
  class MTT,DMA common;
```

> [!NOTE] NCCL 怎样探测这两条路
> - `ncclIbGdrSupport`：检查 `/sys/kernel/mm/memory_peers/nv_mem/version`、`/sys/kernel/mm/memory_peers/nv_mem_nc/version` 或 `/sys/module/nvidia_peermem/version` 三个路径之一是否存在（`ibGdrSupportInitOnce`），存在则 `props->ptrSupport |= NCCL_PTR_CUDA`。
> - `ncclIbDmaBufSupport`：用 `fd = -1` 试调一次 `ibv_reg_dmabuf_mr`，返回 `EOPNOTSUPP` / `EPROTONOSUPPORT` 说明内核或驱动不支持，其他错误（`EBADF`）说明支持；支持则 `props->ptrSupport |= NCCL_PTR_DMABUF`。
> - `src/init.cc` 的 `dmaBufSupported` 再检查 GPU 侧：`NCCL_DMABUF_ENABLE`（默认 1）、CUDA 驱动 ≥ 11.7、`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` 为真。日志 `DMA-BUF is available on GPU device 0` 就是它打的。
> - `src/transport/net.cc` 注册 channel buffer 时，若 `resources->useDmaBuf` 则 `cuMemGetHandleForAddressRange` + `regMrDmaBuf`，否则 "FALL-THROUGH to nv_peermem GDR path" 调 `regMr`。用户 buffer 注册（`ncclNetLocalRegisterBuffer` 一路）同样先试 DMA-BUF、失败 `goto peermem`。
>
> `NCCL_IB_DATA_DIRECT`（默认 1）是更新的一条路：ConnectX-8 一类网卡的 "data direct" 能力，通过 `mlx5dv_reg_dmabuf_mr` 加 `MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT` 标志，让 NIC 用与 GPU 直连的专用 PCIe 路径。以你手上的网卡为准。

### 2. `NCCL_NET_GDR_LEVEL`：距离多远还开 GDR

网卡 DMA 显存虽然在 PCIe 电气上总是可能的，性能却强烈依赖路径。NCCL 在 `src/graph/paths.cc` 的 `ncclTopoCheckGdr` 里按拓扑距离决定要不要开：

```cpp title='ncclTopoCheckGdr：NCCL_NET_GDR_LEVEL 的判定'
// src/graph/paths.cc, ncclTopoCheckGdr（2.32.3，有删节）
if (net->net.gdrSupport == 0) return ncclSuccess;   // 网卡不支持（peermem / dmabuf 都没有）
if (gpu->gpu.gdrSupport == 0) return ncclSuccess;   // GPU 不支持
if (read) { /* NCCL_NET_GDR_READ 的逻辑，见下 */ }
int netGdrLevel = PATH_PXB;                          // 默认：可以跨多级 PCIe switch，不能过 CPU
if (ncclParamNetGdrC2c()) {                          // 默认 1：C2C 平台上经 CPU 到网卡也放行
  // ... MloPart 的特殊情形
  netGdrLevel = PATH_P2C;
}
NCCLCHECK(ncclGetLevel(&ncclTopoUserGdrLevel, NULL, "NCCL_NET_GDR_LEVEL"));
if (ncclTopoUserGdrLevel != -2) netGdrLevel = ncclTopoUserGdrLevel;
int distance = gpu->paths[NET][n].type;
// ... PXN：用中转 GPU 到网卡的距离代替
if (distance > netGdrLevel) return ncclSuccess;     // 太远：不开，gdrMode 保持 Disable
// ... C2C 平台上路径经过 PCIe 时用 ncclTopoGdrModePci
*gdrMode = ncclTopoGdrModeDefault;
```

`distance` 是[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)里 `nvidia-smi topo -m` 的那套等级（NCCL 的 `src/include/graph.h` 里从近到远是 `LOC` 0 < `NVL` 1 < `NVB` 2 < `C2C` 3 < `PIX` 4 < `PXB` 5 < `P2C` 6 < `PXN` 7 < `PHB` 8 < `SYS` 9，[《NCCL 架构（上）》的「路径计算：两个设备之间怎样走」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#四路径计算两个设备之间怎样走)讲 `paths.cc` 怎么算出来），默认阈值在 x86 机器上等于 `PATH_PXB`（`PATH_P2C` 只出现在 Grace 这类 C2C 平台上）：GPU 与网卡在同一 PCIe switch 下（`PIX`）或经过多层 switch 但不经过 CPU（`PXB`）才开 GDR；要经过 CPU root complex（`PHB`）或跨 socket（`SYS`）就不开，退回主机内存 staging。原因是[第二章对照表后的第三条说明](#4-三条路径的对照表)：跨 root complex 的 P2P 事务在有的平台上带宽只有几 GB/s 甚至更低，比走主机内存还慢，或者干脆不工作（IOMMU / ACS 配置）。`NCCL_NET_GDR_LEVEL=SYS` 可以强制开，只应在确认硬件路径可用（用 `ib_write_bw --use_cuda` 测过）后使用。

判定结果看建连接时的日志：`Channel 00/0 : 0[0] -> 8[0] [send] via NET/IB/0/GDRDMA` 末尾有 `/GDRDMA`，说明这条连接开了 GDR；没有这个后缀，就去看 `nvidia-smi topo -mp` 里这张 GPU 和网卡的距离，再查 peermem / DMA-BUF。这个函数自己的判定日志是 TRACE 级，正式发布的库里不打印。

### 3. `NCCL_NET_GDR_READ`：发送方向为什么默认更谨慎

GDR 有两个方向：接收（网卡**写**显存）和发送（网卡**读**显存）。`ncclTopoCheckGdr` 的 `read` 参数区分它们，`NCCL_NET_GDR_READ`（`ncclParamNetGdrRead`，默认 -2）控制发送方向：

- 0：发送永不用 GDR（数据先由 GPU 写到主机 buffer，网卡再从主机读）；
- 1：发送也用 GDR；
- -2（默认）：Ampere（`cudaCompCap >= 80`）及之后无条件开；之前的架构只在该 GPU 有 NVLink 连接（或单卡）时开。

原因是 PCIe 的读比写贵：写是 posted（发出即完成），读是 non-posted（要等数据回来），网卡对显存的读需要多个 outstanding 请求才能填满带宽，早期 GPU 的 PCIe 读响应能力有限，GDR 读在有其他 PCIe 流量时反而慢于 GPU 自己把数据写到主机。Ampere 之后不再是问题，默认全开。

### 4. flush：为什么收完还要读一次

网卡把数据 DMA 写进显存后，向 CPU（proxy 线程）写完成；proxy 更新 flag，GPU kernel 看到 flag 去读数据。PCIe 上"数据写到 GPU"与"完成写到 CPU"是两条不同的路径，PCIe 的顺序模型不保证 GPU 看到 flag 时数据已经全部落在 HBM 里（可能还在 GPU 的 PCIe 入口 buffer 里）。解决办法是 proxy 在通知 GPU 之前对刚收到的 buffer 做一次 **RDMA READ**（本地 loopback QP，读回 1 字节）：READ 的响应必须等之前所有到达该地址的写都可见，这样 READ 完成即意味着数据已就位。

竞争的双方是"数据到 HBM"与"CQE 到 CPU"这两条互不保序的 PCIe 路径，flush 用一次 non-posted 读把它们串起来：

```mermaid
%% 图：flush 为什么收完还要读一次：数据到 HBM 与 CQE 到 CPU 是两条互不保序的 PCIe 路径，一次 RDMA READ 把它们串起来
sequenceDiagram
    participant NIC as 本地 NIC
    participant HBM as GPU 显存（channel buffer）
    participant PX as proxy 线程（CPU）
    participant K as GPU kernel
    NIC->>HBM: RDMA WRITE 数据（PCIe posted write）<br/>可能还停在 GPU 的 PCIe 入口 buffer
    NIC->>PX: CQE RECV_RDMA_WITH_IMM<br/>另一条 PCIe 路径，写到主机内存的 CQ
    Note over NIC,PX: 两条路径互不保序<br/>CPU 看到 CQE 时，数据未必已经落到 HBM
    PX->>NIC: ncclIbIflush：对 loopback QP post 一个 RDMA READ<br/>读回刚收的 buffer 开头 1 字节
    NIC->>HBM: PCIe 读（non-posted）<br/>响应必须等此前所有到达该地址的写可见
    HBM-->>NIC: 读响应
    NIC->>PX: CQE RDMA READ 完成，等价于"数据已在 HBM"
    PX->>K: 更新接收 tail / flag<br/>在主机内存，或经 GDRCopy 写进显存
    K->>HBM: 轮询到 flag 后读数据，此时保证完整
    Note over NIC,K: Hopper（compCap 大于等于 90）的 PCIe 实现保序<br/>ncclTopoNeedFlush 判定不需要 flush，省下 1–2 µs
```

这就是 `ncclIbIflush` 的 `IBV_WR_RDMA_READ` 与 `gpuFlush.qp`（一个连到自己的 QP，第一次 flush 时由 `ncclIbCreateFlushQp` 建好，`remoteQpNum` 填的是自己的 QPN）。`rComm->flushEnabled` 在 GDR 可用且 `NCCL_GDR_FLUSH_DISABLE` 为 0 时置 1。`paths.cc` 的 `ncclTopoNeedFlush` 进一步决定要不要真的 flush：`cudaCompCap >= 90`（Hopper）时不需要，Hopper 的 PCIe 实现保证了顺序；C2C 平台数据走 PCIe、flag 走 C2C 的组合要强制 flush；`NCCL_NET_FORCE_FLUSH` 可强制。GDRCopy 提供了另一种 flush 方式（`NCCL_GDRCOPY_FLUSH_ENABLE`，用 CPU 经 BAR1 读一下显存），下一章讲。

{% include anim.html name="rdma-and-gpudirect-flush-steps" title="GDR 接收后 flush 的逐步演示（Ampere 接收方，512 KiB 进 slot 0，flush 读 1 字节）" %}

延迟的账：一次 loopback RDMA READ 约 1–2 µs，在每个接收的关键路径上。这是 Ampere 上跨机小消息比 Hopper 多出一两微秒的原因之一。

### 5. PCIe 拓扑对 GDR 的限制

GDR 路径可用且高效的条件是：

- GPU 与网卡在同一 PCIe switch 下（`PIX`），或经多层 switch 但不过 CPU（`PXB`）；这是 8 卡 8 网卡机器的标准设计，每对 GPU + NIC 挂在一个 switch 上；
- 主板 BIOS 关闭了 ACS（Access Control Services）在 switch 下行口上的 P2P 重定向，或 IOMMU 配置允许 P2P；ACS 开着时 P2P 事务被强制送到 root complex 做检查，带宽骤降——这是"topo 显示 PIX 但 GDR 很慢"的最常见原因；
- 网卡与 GPU 的 PCIe 代际与宽度匹配：任何一端 x8 或降代都成为瓶颈（`lspci -vv` 看 `LnkSta`）；
- 一张网卡只服务一张 GPU；两张 GPU 共享一张 NDR 时每张只有 25 GB/s。

NCCL 在 GPU 找不到近的网卡时有一个补救：PXN（PCI × NVLink），让数据先经 NVLink 到一张离网卡近的 GPU，再由它做 GDR。`ncclTopoCheckGdr` 里 `distance == PATH_PXN` 那段就是用中转 GPU 的距离来判断。[《NCCL 架构（上）》的「PXN：借邻居的网卡」一节](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#5-pxn借邻居的网卡)讲 channel 与 transport 时会回到 PXN。

## 九、GDRCopy 与 GPUDirect 家族

### 1. GDRCopy：CPU 直接读写显存

GPUDirect RDMA 解决的是"网卡访问显存"；还有一个更小的问题：**CPU 怎么低延迟地读写显存里的几个字节**。`cudaMemcpy` 走 DMA 引擎，一次调用的固定开销在微秒量级——搬 MB 级数据时可以忽略，对 8 字节的 flag 就是全部代价。GDRCopy（`libgdrapi`，内核模块 `gdrdrv`）把一段显存通过 BAR1 映射到 CPU 的虚拟地址空间，CPU 之后用普通的 load / store 访问它——一次 PCIe 事务，不到 1 µs：

- **gdr_open()**：打开 /dev/gdrdrv
- **gdr_pin_buffer(g, dptr, size, ...)**：pin 这段显存，拿到 BAR1 里的物理地址
- **gdr_map(g, handle, &va, size)**：mmap 到 CPU 虚拟地址
- **gdr_copy_to_mapping / from_mapping**：CPU 写 / 读（内部是带 write-combining 优化的 memcpy）

代价是 BAR1 空间（A100 / H100 够大）和 CPU 对 BAR1 的写是 posted、读是 non-posted（读在 1 µs 量级，比写慢一个数量级以上，所以 BAR1 适合写 flag、不适合当内存读）。

### 2. NCCL 用它做什么

`src/misc/gdrwrap.cc` 用 `dlopen("libgdrapi.so")` 加载上面这些符号，`ncclGdrCudaCalloc` 是封装：分配一块显存、pin、映射，返回 GPU 指针与 CPU 指针各一个。开关 `NCCL_GDRCOPY_ENABLE`（`src/init.cc`，**默认 0**），开了以后三处使用：

- `NCCL_GDRCOPY_FIFO_ENABLE`（默认 1，在 GDRCopy 开启的前提下）：把 host 到 device 的 work FIFO（`comm->workFifoBuf`，kernel 参数队列）放在显存里，CPU 通过 GDRCopy 写，GPU 读本地显存而不是跨 PCIe 读主机内存；
- `NCCL_GDRCOPY_SYNC_ENABLE`（`src/transport/net.cc`，默认 1）：proxy 线程更新的接收 tail（`gdcSync`）放在显存里，GPU kernel 轮询本地 HBM 而不是主机内存，省掉 GPU 每次轮询跨 PCIe 的读延迟（约 1 µs）；
- `NCCL_GDRCOPY_FLUSH_ENABLE`（默认 0）：用 CPU 经 BAR1 读一下显存代替 RDMA READ 做 flush。

这些都是**延迟的账**上的优化：把 GPU 与 proxy 之间的同步变量放到"读的一方本地"，让轮询不跨 PCIe。对小消息（decode 阶段的 TP all_reduce、LL 协议）有效，对大消息带宽没有影响。默认关闭是因为需要 `gdrdrv` 模块且收益随平台而异；[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html)讨论推理侧延迟时会再评估它。

### 3. GPUDirect 家族的其余成员

GPUDirect 是一个品牌，下面是一族"让 X 直接访问显存、绕开主机内存"的技术：

| 成员 | 谁访问显存 | 经过什么 | 本系列的位置 |
|---|---|---|---|
| GPUDirect P2P | 另一张 GPU | NVLink 或 PCIe P2P | [《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)：NVLink / PCIe 拓扑<br/>[《NCCL 架构（上）》的「连接与 buffer：怎样连到对端」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#七连接与-buffer怎样连到对端)：NCCL 的 P2P transport<br/>[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html)：CUDA IPC 与 custom all-reduce |
| GPUDirect RDMA | 网卡 | PCIe P2P（BAR1） | 本篇 |
| GPUDirect Storage | NVMe / 存储网卡 | PCIe P2P（cuFile API） | [《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html)提及：NIXL 的 GDS 后端<br/>数据加载与 checkpoint 不在系列范围内 |
| GPUDirect Async | GPU 自己触发网卡 | GPU 写网卡门铃 | NCCL 的设备侧网络（device-side networking，`ncclNetDeviceHandle_t`）方向，本系列不展开 |

Table: GPUDirect 家族：P2P、RDMA、Storage、Async

GPUDirect P2P 与 RDMA 的底层机制是同一个：PCIe 事务直达 GPU 的 BAR1（NVLink 是 NVIDIA 私有链路，另有一套地址翻译）。GDRCopy 也是 BAR1 映射的应用。整个家族的共同点是：显存可以映射到 PCIe 地址空间，任何设备都能对它发事务。

## 十、测一测与排障：诊断工具

### 1. 设备与链路状态：`ibstat`、`ibv_devinfo`、`rdma link`

```bash title='设备与链路状态：ibstat、ibv_devinfo、rdma link'
ibstat                       # 每个 HCA 每个端口：State (Active/Down)、Physical state (LinkUp)、Rate (400)、LID、link_layer
ibv_devinfo -v               # verbs 视角：fw_ver、max_qp、max_mr、max_mr_size、active_mtu、port state；-v 才有 MR 上限
rdma link                    # iproute2 的 rdma 子命令：link mlx5_0/1 state ACTIVE physical_state LINK_UP netdev eth0
rdma dev                     # 设备列表与 node_guid
```

要看的字段：

- `State: Active`（不是 `Initializing`，那表示 IB 子网管理器没跑起来或 RoCE 的以太网口没 UP）；
- `Rate` 与预期一致（400 而不是 200 或 100，降速通常是线缆或光模块问题）；
- `Link layer: InfiniBand` 还是 `Ethernet`，决定后面一切配置；
- `active_mtu`（IB 通常 4096，RoCE 取决于以太网 MTU，9000 的以太网 MTU 才能用 4096 的 IB MTU）。

### 2. RoCE 的 GID 表：`show_gids`

[第七章](#2-寻址lid-还是-gid)已给出输出格式。要确认的是：目标 IP 对应的 RoCE v2 行的 INDEX 就是 `NCCL_IB_GID_INDEX` 该填的值（或者确认 NCCL 的自动选择在 `NCCL_DEBUG_SUBSYS=NET` 日志里选到了它）。多网卡机器每张网卡都要看，且各网卡的索引可能不同——`NCCL_IB_GID_INDEX` 是全局的一个值，如果不同网卡的正确索引不同，只能靠自动选择或统一网络配置。没有 `show_gids` 脚本时可以直接读 `/sys/class/infiniband/mlx5_0/ports/1/gids/*` 与 `gid_attrs/types/*`。

### 3. 带宽与延迟：perftest 的 `ib_write_bw` 与 `--use_cuda`

perftest 是 RDMA 层的 nccl-tests。三个常用的测试：

```bash title='perftest 的 ib_write_bw：主机内存版与 --use_cuda 版'
# 服务端与客户端各跑一条，-d 指定网卡，-x 指定 GID 索引（RoCE 必需），-F 忽略 CPU 频率警告
# 主机内存 → 主机内存：这是网卡与网络的上限
server$ ib_write_bw -d mlx5_0 -x 3 -F --report_gbits -s 1048576 -n 10000
client$ ib_write_bw -d mlx5_0 -x 3 -F --report_gbits -s 1048576 -n 10000 <server-ip>

# GPU 显存 → GPU 显存：这是 GPUDirect RDMA 路径；--use_cuda=N 指定 GPU 编号；perftest 需以 CUDA 支持编译
server$ ib_write_bw -d mlx5_0 -x 3 -F --report_gbits -s 1048576 --use_cuda=0
client$ ib_write_bw -d mlx5_0 -x 3 -F --report_gbits -s 1048576 --use_cuda=0 <server-ip>

# 延迟：ib_write_lat 报单向延迟的 typical / average / 99% 分位
client$ ib_write_lat -d mlx5_0 -x 3 -F -s 8 <server-ip>

# DMA-BUF 路径（较新 perftest）：--use_cuda_dmabuf；多 QP：-q 4；用 rdma_cm 建连：-R
```

四个预期数字（非实测，"通常能达到"）：

- **主机内存版带宽**：NDR 400 Gb/s 上 1 MB 消息约 370–390 Gb/s（46–49 GB/s）。
- **`--use_cuda` 版带宽**：GPU 与网卡同 switch、大消息、PCIe 5.0 时，应与主机内存版相差 5% 左右。
- **PCIe 4.0 上的上限**：A100 + NDR 会被 PCIe 卡在约 25–28 GB/s，即 200–220 Gb/s。
- **延迟**：`ib_write_lat` 的 8 字节单向延迟在 IB 上通常 1–2 µs，配置正确的 RoCE v2 在同一量级。

**观察亲和差距**：把 `--use_cuda=0` 换成一张跨 root complex 的 GPU（`nvidia-smi topo -mp` 里与 `mlx5_0` 是 `SYS` 的那张），带宽会明显下降，差的平台掉到几 GB/s 甚至 1 GB/s 量级，也可能直接测试失败——这就是[第二章](#4-三条路径的对照表)说的跨 root complex 可能很慢甚至不可用的实证，也是 `NCCL_NET_GDR_LEVEL` 默认不允许 `SYS` 的理由。

### 4. 模块与权限：`lsmod`、`ulimit`

```bash title='模块与权限检查：peermem、memlock、/dev/infiniband'
lsmod | grep -E "peermem|nv_peer|gdrdrv"       # nvidia_peermem（GDR，peermem 路径）；gdrdrv（GDRCopy）
cat /sys/module/nvidia_peermem/version         # NCCL 的 ncclIbGdrSupport 就是查这个路径
ulimit -l                                      # memlock 上限：注册内存要 pin，要够大；进程有 CAP_IPC_LOCK 时不受它限制
ls /dev/infiniband/                            # uverbs0 ... rdma_cm；容器要挂进来
lspci -vv -s <NIC bdf> | grep -E "LnkSta|LnkCap"   # 网卡实际协商的 PCIe 代际与宽度
```

容器里这三项最容易缺，表现各不相同：

- **`/dev/infiniband` 没挂**：NCCL 找不到 IB 设备，回落到 Socket，不报错。
- **宿主机没加载 `nvidia-peermem`，也没有 DMA-BUF**：仍然走 IB，但没有 GDR，数据经主机内存中转，不报错。
- **`ulimit -l` 太小，又没给 `IPC_LOCK` capability**：`ibv_reg_mr` 返回 `ENOMEM`，NCCL 日志是 `ibv_reg_mr failed`，通信报错退出，不会回落。

### 5. 排障：按顺序查，或按现象查

还不知道哪里有问题时，从下往上按顺序查：

1. **网卡状态**：ibstat：Active？Rate 对？link_layer 是预期的？
2. **GDR 可用**：`lsmod | grep peermem` 或 NCCL 日志 "DMA-BUF is available"；再看连接行 `via NET/IB/<n>` 后面有没有 `/GDRDMA`，有才说明这条连接真的在用 GDR
3. **GPU–NIC 亲和**：nvidia-smi topo -mp：每张 GPU 到它的网卡是 PIX/PXB；NCCL 日志里每个 rank 选的 HCA 是近的那张
4. **PCIe 链路**：lspci LnkSta：GPU 与 NIC 都是预期代际 × x16；ACS 关闭
5. **RDMA 层带宽**：ib_write_bw 主机内存版 ≈ 线速 90%+；--use_cuda 版 ≈ 主机内存版；否则问题在 RDMA 层以下
6. **RoCE 配置**：show_gids 索引对；NCCL_IB_TC 对应无损队列的 DSCP；交换机 PFC/ECN 已开；ib_write_bw 无重传（perftest 不直接报，看网卡计数器 rdma statistics / ethtool -S 的 np_cnp_sent、rp_cnp_handled、out_of_sequence）
7. **多网卡选择**：NCCL_IB_HCA 限定到正确的网卡集合（"^" 排除，"=" 精确匹配；见 net_ib/init.cc 对 NCCL_IB_HCA 的解析）；确认没混入管理网口
8. **内存注册**：ulimit -l 够大，或进程有 CAP_IPC_LOCK；NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET 里没有 ibv_reg_mr failed；大 buffer 首次通信慢是注册在数据面上
9. **超时与重传**：日志 status=12（RETRY_EXC）→ 对端不可达或严重丢包；status=13（RNR_RETRY_EXC）→ 对端没 post recv（通常是对端 hang 了）

这 9 条中前 5 条不需要 NCCL，用系统工具和 perftest 就能做；这也是它们应该先做的原因——NCCL 之上的一切问题，都以"RDMA 层本身能跑到线速"为前提。

已经看到具体现象时，直接对号入座：

- **多机带宽远低于单机、或 NCCL 日志出现 `NET/Socket`**：RDMA 没被使用。查上面第 1、7、8 条，再看 `/dev/infiniband` 是否可见、`NCCL_IB_DISABLE` 有没有被误设。
- **日志里 `via NET/IB/<n>` 后面没有 `/GDRDMA`**：GDR 没开，GPU 与网卡亲和不对或 peermem / DMA-BUF 不可用。查 `nvidia-smi topo -mp`、`lsmod | grep peermem`、`DMA-BUF is available` 日志。不要直接设 `NCCL_NET_GDR_LEVEL=SYS`，先用 `ib_write_bw --use_cuda` 证明跨 root complex 路径能跑。
- **RoCE 上连接建立成功但传数据即 status=12**：GID 索引或 TC 错、或网络没配无损。`show_gids` 对索引；`NCCL_IB_TC` 对 DSCP；看网卡的 CNP / out_of_sequence 计数器。
- **status=12 偶发、伴随带宽抖动**：丢包与重传。RoCE 查 PFC / ECN；IB 查线缆误码（`ibqueryerrors`）；两者都可试 `NCCL_IB_QPS_PER_CONNECTION=2` 分散路径。
- **status=13（RNR）**：对端没有 post recv，通常对端 rank 已 hang 或崩溃，不是网络问题——转[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)的 hang 排查。
- **第一次集合通信特别慢、之后正常**：内存注册在数据面上发生。大 buffer 用 `ncclCommRegister` 预注册（PyTorch 侧的对应机制见[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)）；检查是否用了大页。
- **A100 + NDR 网卡只跑到 200 Gb/s 出头**：这是 PCIe 4.0 x16 单向 32 GB/s 的上限（扣掉协议开销约 28 GB/s），不是故障。
- **`ib_write_bw` 主机内存版就不到线速**：问题在 NCCL 与 GPU 之下——网卡 PCIe 降速（`LnkSta`）、固件、MTU、线缆。先解决它。

## 十一、本文小结

### 1. 要点回顾

三条路径在 H100 + PCIe 5.0 + NDR 上（单向）：

| | 每端拷贝 | 主机内存每字节访问 | 带宽上限 |
|---|---|---|---|
| TCP | 2 次 | 4 次 | 单流几十 Gb/s |
| RDMA，无 GDR | 1 次 | 2 次 | 单卡 50 GB/s，整机一起发每卡 ≤ 32 GB/s |
| RDMA + GDR | 0 次 | 0 次 | 50 GB/s，每卡都能跑满 |

Table: 三条路径的拷贝次数与带宽上限

- **初始化时做一次的三件事**：建对象（PD、QP、CQ，NCCL 只用 RC QP），注册内存（pin 页、写 MTT，GB 级要百毫秒，靠 MR cache 复用），建连（交换 QPN、GID、rkey，RESET → INIT → RTR → RTS）。
- **每个消息做一次的事**：写 WQE、写门铃、轮询 CQ，不进内核。接收方先经 FIFO 给出地址和 rkey，发送方 RDMA WRITE 数据，最后一个 WR 带立即数触发对端完成。
- **链路层**：IB 用 LID 和信用流控；RoCE v2 用 GID，要选对索引（`show_gids` 的 v2 行）和 TC（`NCCL_IB_TC` 落到无损队列）。
- **多路径**：一个 RC QP 默认走一条路。软件可以多建 QP，交换机可以逐包选路，MRC 把逐包多路径做进协议。
- **GPUDirect RDMA**：MR 换成显存，网卡经 BAR1 读写。`NCCL_NET_GDR_LEVEL` 默认 `PXB`，跨 root complex 不开；Ampere 上收完要用一次 RDMA READ 做 flush，Hopper 不需要。
- **GDRCopy**：CPU 经同一个 BAR1 映射读写显存里的 flag，默认关闭，只影响延迟。

### 2. 本篇涉及的源码与工具位置

<details markdown="1"><summary>展开源码与工具位置表（NCCL 2.32.3）</summary>

以 NCCL 2.32.3 源码树为准。

| 位置 | 内容 |
|---|---|
| `src/transport/net_ib/p2p.cc` `ncclIbIsend` / `ncclIbMultiSend` | 发送路径：等 FIFO、构造 `IBV_WR_RDMA_WRITE` 链 + 末尾 `IBV_WR_RDMA_WRITE_WITH_IMM`、按 QP 轮转 post |
| `src/transport/net_ib/p2p.cc` `ncclIbIrecv` / `ncclIbPostFifo` | 接收路径：每 QP post 0 SGE recv WR；把 `ncclIbSendFifo`（addr / size / rkeys / tag / idx）RDMA WRITE 到发送方 |
| `src/transport/net_ib/p2p.cc` `ncclIbTest` | 轮询 CQ<br/>`IBV_WC_RECV_RDMA_WITH_IMM` 的 `imm_data` 作为接收大小<br/>错误时打印 status、opcode、两端 GID |
| `src/transport/net_ib/p2p.cc` `ncclIbIflush` | GDR 接收后的 flush：对自身 loopback QP 发 `IBV_WR_RDMA_READ` |
| `src/transport/net_ib/connect.cc` `ncclIbQpCreate` / `ncclIbQpInit` / `ncclIbQpRtr` / `ncclIbQpRts` | QP 状态机三步<br/>RC 类型<br/>IB 用 dlid、RoCE 用 GRH<br/>timeout / retry_cnt 来源 |
| `src/transport/net_ib/connect.cc` `ncclIbConnect` / `ncclIbAccept` / `ncclIbListen` | 用 `ncclSocket*` 交换 `ncclIbConnectionMetadata`；非阻塞状态机 `ncclIbCommState` |
| `src/transport/net_ib/connect.cc` `ncclIbGetGidIndex` | RoCE 下 GID 索引的自动选择；`NCCL_IB_GID_INDEX` / `NCCL_IB_ROCE_VERSION_NUM` / `NCCL_IB_ADDR_FAMILY` |
| `src/transport/net_ib/reg.cc` `ncclIbRegMrDmaBufInternal2` / `ncclIbMrCache` / `ncclIbDeregMr` | 注册缓存：按页对齐、区间包含命中、引用计数；`ibv_reg_mr` / `ibv_reg_mr_iova2` / `ibv_reg_dmabuf_mr` 三条路 |
| `src/transport/net_ib/gdr.cc`、`init.cc` `ncclIbGdrSupport` / `ncclIbDmaBufSupport` / `ncclIbGetPhysProperties` | 探测 peermem（`/sys/module/nvidia_peermem/version` 等）与 DMA-BUF（试调 `ibv_reg_dmabuf_mr`）；填 `ptrSupport` |
| `src/transport/net_ib/` 各文件 `NCCL_PARAM(...)` | `NCCL_IB_GID_INDEX`、`IB_TIMEOUT`、`IB_RETRY_CNT`、`IB_SL`、`IB_TC`、`IB_AR_THRESHOLD`、`IB_ADAPTIVE_ROUTING`、`IB_PCI_RELAXED_ORDERING`、`IB_USE_INLINE`、`IB_FIFO_TC`、`IB_QPS_PER_CONNECTION`、`IB_SPLIT_DATA_ON_QPS`、`IB_DISABLE`、`IB_MERGE_NICS`、`GDR_FLUSH_DISABLE`；`NCCL_IB_HCA` 由 `ncclGetEnv` 读取 |
| `src/misc/ibvwrap.cc` / `src/misc/ibvsymbols.cc` | `wrap_ibv_*` 封装；`dlopen` libibverbs，按 `IBVERBS_1.8` / `IBVERBS_1.12` 取 `ibv_reg_mr_iova2` / `ibv_reg_dmabuf_mr` |
| `src/misc/gdrwrap.cc` | `dlopen` libgdrapi：`gdr_open` / `gdr_pin_buffer` / `gdr_map` / `gdr_copy_to_mapping`；`ncclGdrCudaCalloc` |
| `src/init.cc` `initGdrCopy` / `dmaBufSupported` | `NCCL_GDRCOPY_ENABLE`（默认 0）、`NCCL_GDRCOPY_FIFO_ENABLE`、`NCCL_DMABUF_ENABLE`（默认 1）与 `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` |
| `src/graph/paths.cc` `ncclTopoCheckGdr` / `ncclTopoNeedFlush` | `NCCL_NET_GDR_LEVEL`（默认 PXB）、`NCCL_NET_GDR_READ`（默认 -2）、`NCCL_NET_GDR_C2C`、`NCCL_NET_FORCE_FLUSH`；Hopper 不 flush |
| `src/transport/net.cc` 发送/接收 `proxySetup` 一路、`ncclNetLocalRegisterBuffer` | channel buffer 与用户 buffer 的注册：先 `cuMemGetHandleForAddressRange` + `regMrDmaBuf`，回退 `regMr`；`NCCL_GDRCOPY_SYNC_ENABLE` / `GDRCOPY_FLUSH_ENABLE` |
| `src/register/register.cc` `ncclCommRegister` / `ncclRegister` | 用户 buffer 注册的 communicator 级缓存 `ncclRegCache`；`NCCL_LOCAL_REGISTER` |
| 工具 | `ibstat`、`ibv_devinfo -v`、`rdma link`、`show_gids`、`ib_write_bw` / `ib_write_lat`（perftest，`--use_cuda`、`-x`、`-q`、`-R`）、`lsmod`、`ulimit -l`、`lspci -vv` |

Table: 本篇涉及的源码与工具位置

</details>

### 3. comm-probe 本篇增量：`rdma_write.c`

**它做什么**：两台机器之间用 `libibverbs` 建一条 RC 连接，客户端把一块 buffer 用 `IBV_WR_RDMA_WRITE_WITH_IMM` 写到服务端的 buffer，服务端从 CQ 的 `IBV_WC_RECV_RDMA_WITH_IMM` 得知完成并校验内容；报告耗时与带宽。编译时加 `-DUSE_CUDA` 把 buffer 换成 `cudaMalloc` 的显存，走 GPUDirect RDMA。它复现的是 NCCL `net_ib/` 的最小骨架：PD / MR / CQ / RC QP、TCP 带外交换、三步状态机、WRITE + IMM、poll。

**输入输出**：

| 步骤 | 命令 / 输出 |
|---|---|
| 编译 | `gcc -O2 rdma_write.c -o rdma_write -libverbs`<br/>显存版：`nvcc -O2 -DUSE_CUDA -x c rdma_write.c -o rdma_write_cuda -libverbs -lcuda` |
| 运行 | `server$ ./rdma_write -d mlx5_0 -g 3 -s 268435456`<br/>`client$ ./rdma_write -d mlx5_0 -g 3 -s 268435456 <server-ip>`<br/>`-g` 是 GID 索引（RoCE 必填，IB 填 0 或省略），`-s` 是字节数 |
| 输出 | `[client] wrote 268435456 bytes in 5.600 ms -> 47.9 GB/s`<br/>`[server] opcode 129 imm 268435456 bytes`<br/>数字示意，非实测；129 是 `IBV_WC_RECV_RDMA_WITH_IMM` |
| 对照 | `ib_write_bw -d mlx5_0 -x 3 -s 268435456 [--use_cuda=0]`<br/>不同 GPU（`PIX` 与 `SYS`）各跑一遍，记录到 `topo_map.py` 的输出里 |

Table: rdma_write.c 的编译、运行、输出与对照

**关键实现片段**（约 110 行，去掉了参数解析、TCP 辅助函数 `tcp_listen_accept` / `tcp_connect` / `xchg`、错误检查宏与资源释放；完整版约 250 行）：

<details markdown="1"><summary>展开 rdma_write.c</summary>

```c title='rdma_write.c 的主体'
// rdma_write.c -- comm-probe：最小 RDMA WRITE（RC QP，TCP 带外交换）
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef USE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#endif

struct conn_info {               // 带外交换的全部内容：QPN、LID、GID、buffer 地址、rkey
  uint32_t qpn; uint16_t lid; uint8_t gid[16]; uint64_t addr; uint32_t rkey;
} __attribute__((packed));

static struct ibv_context *open_dev(const char *name) {
  int n; struct ibv_device **list = ibv_get_device_list(&n); struct ibv_context *ctx = NULL;
  for (int i = 0; i < n; i++)
    if (!name || !strcmp(ibv_get_device_name(list[i]), name)) { ctx = ibv_open_device(list[i]); break; }
  ibv_free_device_list(list);
  return ctx;
}

static struct ibv_wc poll_one(struct ibv_cq *cq) {  // 自旋轮询到一个完成；NCCL 的 ncclIbTest 做同样的事
  struct ibv_wc wc; int n;
  do { n = ibv_poll_cq(cq, 1, &wc); } while (n == 0);
  if (n < 0 || wc.status != IBV_WC_SUCCESS) {
    fprintf(stderr, "wc status %d (%s)\n", wc.status, ibv_wc_status_str(wc.status)); exit(1);
  }
  return wc;
}

int main(int argc, char **argv) {
  const char *dev = "mlx5_0", *server_ip = NULL; int gid_idx = 0, port = 1; size_t size = 1 << 28;
  // ... 解析 -d -g -s 与可选的 server-ip（客户端）

  struct ibv_context *ctx = open_dev(dev);
  struct ibv_port_attr pattr; ibv_query_port(ctx, port, &pattr);
  union ibv_gid gid; ibv_query_gid(ctx, port, gid_idx, &gid);
  struct ibv_pd *pd = ibv_alloc_pd(ctx);

  // 1. buffer：主机内存，或 -DUSE_CUDA 时的显存（GPUDirect RDMA）
  void *buf;
#ifdef USE_CUDA
  cudaMalloc(&buf, size);                                    // 设备指针
#else
  buf = aligned_alloc(4096, size);
#endif
  // 2. 注册：peermem 路径下显存指针可以直接传给 ibv_reg_mr；DMA-BUF 路径见下文
  struct ibv_mr *mr = ibv_reg_mr(pd, buf, size, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (!mr) { perror("ibv_reg_mr"); return 1; }             // 显存注册失败 → 检查 lsmod | grep peermem

  // 3. CQ 与 RC QP
  struct ibv_cq *cq = ibv_create_cq(ctx, 16, NULL, NULL, 0);
  struct ibv_qp_init_attr qia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
    .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 1 } };
  struct ibv_qp *qp = ibv_create_qp(pd, &qia);

  // 4. RESET → INIT
  struct ibv_qp_attr a = { .qp_state = IBV_QPS_INIT, .pkey_index = 0, .port_num = port,
    .qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE };
  ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);

  // 服务端：先 post 一个 0 SGE 的 recv WR，用来接 WRITE_WITH_IMM 的立即数（INIT 状态即可 post recv）
  if (!server_ip) { struct ibv_recv_wr rwr = { .wr_id = 2 }, *bad; ibv_post_recv(qp, &rwr, &bad); }

  // 5. 带外交换：TCP 发送本地 conn_info，接收对端的（NCCL 用 bootstrap socket 交换 ncclIbConnectionMetadata）
  struct conn_info me = { .qpn = qp->qp_num, .lid = pattr.lid, .addr = (uintptr_t)buf, .rkey = mr->rkey }, peer;
  memcpy(me.gid, gid.raw, 16);
  int sock = server_ip ? tcp_connect(server_ip, 18515) : tcp_listen_accept(18515);
  xchg(sock, &me, &peer, sizeof me);

  // 6. INIT → RTR：填入对端 QPN 与地址向量。IB 子网内用 dlid；RoCE（或指定了 GID）必须用 GRH
  memset(&a, 0, sizeof a);
  a.qp_state = IBV_QPS_RTR; a.path_mtu = pattr.active_mtu; a.dest_qp_num = peer.qpn; a.rq_psn = 0;
  a.max_dest_rd_atomic = 1; a.min_rnr_timer = 12;
  a.ah_attr.port_num = port; a.ah_attr.dlid = peer.lid;
  if (pattr.link_layer == IBV_LINK_LAYER_ETHERNET || gid_idx > 0) {
    a.ah_attr.is_global = 1; memcpy(a.ah_attr.grh.dgid.raw, peer.gid, 16);
    a.ah_attr.grh.sgid_index = gid_idx; a.ah_attr.grh.hop_limit = 64;   // 此处还可设 grh.traffic_class（对应 NCCL_IB_TC）
  }
  ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                        IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);

  // 7. RTR → RTS：本地重传参数。timeout=14 → 4.096us * 2^14 ≈ 67 ms；NCCL 用 20（≈ 4.3 s）与 retry_cnt 7
  memset(&a, 0, sizeof a);
  a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = 0; a.max_rd_atomic = 1;
  ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                        IBV_QP_MAX_QP_RD_ATOMIC);

  if (server_ip) {
    // 8a. 客户端：填充 buffer（显存版用 cudaMemset），post 一个 RDMA WRITE WITH IMM，立即数放字节数
    struct ibv_sge sge = { .addr = (uintptr_t)buf, .length = (uint32_t)size, .lkey = mr->lkey };
    struct ibv_send_wr wr = { .wr_id = 1, .sg_list = &sge, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE_WITH_IMM,
      .send_flags = IBV_SEND_SIGNALED, .imm_data = htonl((uint32_t)size) }, *bad;
    wr.wr.rdma.remote_addr = peer.addr; wr.wr.rdma.rkey = peer.rkey;   // 对端在带外交换里给的地址与 rkey
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    ibv_post_send(qp, &wr, &bad);
    poll_one(cq);                                            // 本地完成：数据已被对端网卡 ACK
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("[client] wrote %zu bytes in %.3f ms -> %.1f GB/s\n", size, ms, size / ms / 1e6);
  } else {
    // 8b. 服务端：什么都不用做，等 CQ 里出现 RECV_RDMA_WITH_IMM——这就是"对端 CPU 不参与"
    struct ibv_wc wc = poll_one(cq);
    printf("[server] opcode %d imm %u bytes\n", wc.opcode, ntohl(wc.imm_data));   // 期待 IBV_WC_RECV_RDMA_WITH_IMM
    // ... 校验 buffer 内容（显存版先 cudaMemcpy D2H）
  }
  // ... 一次 TCP 握手确保双方都完成后再 ibv_destroy_qp / ibv_destroy_cq / ibv_dereg_mr / ibv_dealloc_pd / ibv_close_device
  return 0;
}
```

</details>

五处与正文的对应：

- `conn_info` 就是 `ncclIbConnectionMetadata` 的最小子集；
- 服务端提前 post 的 0 SGE recv 对应 `ncclIbIrecv` 里的 `wrap_ibv_post_recv`；
- `IBV_WR_RDMA_WRITE_WITH_IMM` + `IBV_SEND_SIGNALED` 对应 `ncclIbMultiSend` 的 `lastWr`；
- `poll_one` 对应 `ncclIbTest`；
- RTR 里 IB 与 RoCE 的分支对应 `ncclIbQpRtr`。

与 NCCL 的差别是这里没有 FIFO——地址与 rkey 在建连接时一次性交换，因为只写一块 buffer。

**显存版需要改什么**：上面的代码在 `nvidia-peermem` 加载的机器上，`-DUSE_CUDA` 编译后不需要改任何 verbs 调用——`ibv_reg_mr` 接受 `cudaMalloc` 返回的指针，这是 peermem 路径"对应用透明"的含义。若没有 peermem（或想验证 DMA-BUF 路径），把第 2 步换成：

```c title='显存版：DMA-BUF 注册 MR 的关键几行'
#ifdef USE_CUDA_DMABUF
  int fd; CUresult r = cuMemGetHandleForAddressRange(&fd, (CUdeviceptr)buf, size,
                                                     CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "no DMA-BUF support (driver/kernel/GPU)\n"); return 1; }
  // offset 0、长度 size、iova 用 buf 自身的地址：这样对端 RDMA WRITE 的 remote_addr 仍是 buf 的设备指针
  struct ibv_mr *mr = ibv_reg_dmabuf_mr(pd, 0, size, (uint64_t)buf, fd,
                                        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  close(fd);                                                 // MR 持有对 dma-buf 的引用，fd 可以关
#endif
```

这正是 NCCL `src/transport/net.cc` 的做法：`cuMemGetHandleForAddressRange` → `regMrDmaBuf` → `close(dmabuf_fd)`；`net_ib/reg.cc` 的 `ncclIbRegMrDmaBufInternal2` 用 `addr` 同时作为 `iova`，让远端地址空间与设备指针一致。DMA-BUF 版需要 `ibv_reg_dmabuf_mr` 存在（rdma-core ≥ 34，`IBVERBS_1.12`）、CUDA ≥ 11.7、内核 ≥ 5.12 且 NVIDIA 驱动支持——`cudaDeviceGetAttribute(..., cudaDevAttrDmaBufSupported ...)` 或 CUDA driver API 的 `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` 可以先查。

**要观察的三件事**：

1. 主机内存版与 `ib_write_bw` 的数字应接近。
2. 显存版在 `PIX` 亲和下应与主机内存版接近，换到 `SYS` 亲和的 GPU 后带宽下降、甚至 `ibv_reg_mr` 或 WRITE 失败——这就是 `NCCL_NET_GDR_LEVEL` 默认值的实证。
3. 把 `-s` 从 8 字节扫到 256 MB，画出的曲线小消息端是 α（约 2 µs 一次 WRITE + 完成），大消息端逼近 min(NIC, PCIe)，与[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 `cost_model.py` 的 α-β 拐点对照：$$S^* = \alpha \beta \approx 2\,\mu s \times 50\ \text{GB/s} = 100\ \text{KB}$$——小于 100 KB 的消息在这条链路上是延迟主导的。

《NCCL 架构》进入 NCCL 本身。本篇讲清了网卡能做什么、一次 RDMA WRITE 怎么发出去；[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html)、[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)讲 NCCL 如何把 8 卡 × N 节点的 GPU、NVLink、PCIe、网卡组织成若干条 ring 和 tree，为每条建立 P2P / SHM / NET 传输，选算法、选协议、切 channel，让 proxy 线程替 GPU 驱动本篇的 `ncclIbIsend` / `ncclIbIrecv`：

> **同一次 8 卡 all_reduce，NCCL 在 NVSwitch 机器上选了 NVLS + Simple，在没有 NVSwitch 的 NVLink 机器上选了 Ring + LL128，在纯 PCIe 机器上只剩 Simple / LL，跨 32 台机器时选了 Tree。它是根据什么做出这三个不同决定的？强行用 `NCCL_ALGO=Ring` 会付出什么？**

## 十二、自测

1. RDMA 的三个承诺是什么？各解决 TCP 路径的哪个问题？

   <details markdown="1"><summary>答案</summary>

   kernel bypass（数据面无系统调用，解决每个 MSS 的 CPU 参与与上下文切换）、zero copy（网卡直接读写注册过的用户 buffer，解决协议栈的多次拷贝）、CPU offload（可靠传输、重传在网卡上做，解决 CPU 成为带宽瓶颈）。

   </details>

2. verbs 的 PD、MR、QP、CQ 各是什么？NCCL 用哪种 QP、数据面是哪三个调用？

   <details markdown="1"><summary>答案</summary>

   PD 保护域（隔离资源）、MR 注册过的内存区域（带 lkey / rkey）、QP 一对发送 / 接收队列（连接的端点）、CQ 完成队列；NCCL 只用 RC（可靠连接）QP；数据面是 `ibv_post_send` / `ibv_post_recv` / `ibv_poll_cq`。

   </details>

3. 内存注册为什么慢？NCCL 怎么避免在数据面上注册？

   <details markdown="1"><summary>答案</summary>

   注册要 pin 页并写网卡的地址转换表（MTT），每页微秒级，GB 级 buffer 百毫秒级；NCCL 用 `ncclIbMrCache` 缓存已注册区域、用 `ncclCommRegister` 让用户预注册大 buffer——第一次集合通信特别慢通常就是注册在数据面上发生了。

   </details>

4. RDMA WRITE 与 SEND/RECV 差在哪？NCCL 为什么用 WRITE + WITH_IMM？

   <details markdown="1"><summary>答案</summary>

   WRITE 是单边：对端 CPU 不参与、但发送方要知道对端地址与 rkey；SEND/RECV 是双边：对端要先 post recv。NCCL 让接收方先把 buffer 地址与 rkey 经 FIFO 告知发送方，发送方直接 WRITE 数据、最后一个 WR 带立即数（大小）触发对端的完成事件——省掉对端的 recv 匹配与拷贝。

   </details>

5. 日志里只有 `via NET/IB/0`、没有 `/GDRDMA`，`nvidia-smi topo -m` 显示这张 GPU 到 `mlx5_0` 是 `PHB`。该做什么、不该做什么？

   <details markdown="1"><summary>答案</summary>

   含义是 GDR 没开：GPU 与网卡的 PCIe 路径类型超过了 `PXB`（跨 root complex），数据走主机 staging。该做：检查 `nvidia-smi topo -mp` 的 GPU–NIC 亲和、进程是否绑到了对的 GPU / NIC、peermem 或 DMA-BUF 是否可用；不该做：直接设 `NCCL_NET_GDR_LEVEL=SYS`——先用 `ib_write_bw --use_cuda` 证明跨 root complex 的 P2P 路径真的能跑且带宽可接受。

   </details>

[^q0]: **TCP**：每端 2 次拷贝（PCIe D2H/H2D + CPU memcpy），主机内存每字节访问 4 次；PCIe 4 段（GPU x16、switch 上行到 root complex、再下行回 switch、NIC x16）；每个 MSS 要 CPU 参与。**RDMA 不开 GDR**：每端 1 次拷贝（到 pinned staging），主机内存每字节访问 2 次，PCIe 链路同上；数据面无系统调用，CPU 只在每个消息 post / poll。**RDMA + GPUDirect**：0 次拷贝，主机内存不在数据面上，GPU x16 与 NIC x16 各一次、在 PCIe switch 内转发，不到 root complex。详见[第二章](#二为什么需要-rdma)的三路径对照表与[第八章](#八gpudirect-rdma)。
[^q1]: TCP 单流受单核限制，通常几十 Gb/s，8 卡 8 网卡也很难接近 8 × 50 GB/s。RDMA 无 GDR 只有一张卡在发时约 min(NIC 50 GB/s, PCIe 5.0 64 GB/s) = 50 GB/s；整机一起发，同一个 PCIe switch 下的两张卡分一条 x16 上行，每卡最多 32 GB/s，收发同时最多 16 GB/s（A100 / PCIe 4.0 是 16 和 8 GB/s）。RDMA + GDR 是 min(NIC, PCIe) = 50 GB/s（A100 / HDR：25 GB/s），8 卡 400 GB/s、主机内存流量 0；单向延迟 1–2 µs（IB 与配置正确的 RoCE v2 相当），TCP 单向 10–25 µs。详见[第二章](#二为什么需要-rdma)、[第八章](#八gpudirect-rdma)。
