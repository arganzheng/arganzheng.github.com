---
layout: post
series: communication-and-interconnect
title: "通信与互联（00·一）：机器——服务器的部件、PCIe 设备、DMA 与中断"
subtitle: "The Machine: Server Parts, PCIe Devices, DMA and Interrupts"
tags: [PCIe, DMA, Linux, GPU, AI-Infra]
catalog: true
date: 2026-06-02 08:00:00
---

本系列后面每一篇都在同一台机器上做文章：数据从 GPU 显存出发，经过 PCIe 到网卡，再由网卡送出机箱；中途可能落在主机内存里，由 CPU 上的一个线程推进。[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)讲这些链路各有多快，[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)讲网卡怎样绕过内核，[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)讲 NCCL 怎样从 `/sys` 读出拓扑。它们都默认读者知道几件更底层的事：CPU 怎样找到一块设备、怎样给它下命令，设备怎样自己读写内存，做完以后怎样告诉 CPU。本文把这几件事讲清楚。

> **一台 8 卡 GPU 服务器里有哪些部件，它们之间连的是什么线？[^q0] CPU 怎样找到一块 PCIe 设备、怎样给它下命令？[^q1] 设备怎样不经过 CPU 自己读写内存？[^q2] 设备做完一件事，CPU 怎么知道？[^q3] 为什么同一块内存，一颗 CPU 读得快，另一颗读得慢？[^q4]**

本文是机器这一层。进程的虚拟地址、页表、pinned memory、IOMMU 和进程间共享属于操作系统，GPU 的执行与显存、TCP 的收发路径各有一篇，都在本系列 00 的后几篇里。文中的命令在任何一台 Linux 服务器上都能执行，有 NVIDIA GPU 和 RDMA 网卡时看到的内容更完整；本文不展示命令输出，只说明每个字段的含义。

## 一、总览

本文按 CPU 和一块设备打交道的先后顺序组织。先认清机箱里有哪些部件、它们之间是什么线（第二章），再看 CPU 自己这一侧：核、内存控制器和 NUMA（第三章）。然后是设备这一侧：CPU 先要找到设备、给它下命令（第四章），命令里写着数据在哪，设备据此自己去读写内存（第五章），搬完以后用中断或者被轮询的方式让 CPU 知道（第六章）。第七章讲操作系统怎样把这些交给软件，包括本系列反复出现的 kernel bypass 的硬件基础。第八章用一次跨机发送把前面各章串起来，并标出后面各篇分别展开哪一段。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从机箱里的部件出发，分 CPU 一侧与设备一侧，走完 CPU 与一块设备打交道的全过程
flowchart TB
  A["<b>一台 GPU 服务器里的部件（第二章）</b><br/>• 两层托盘：GPU 底板与主板<br/>• 五种连接：NVLink、PCIe、UPI、内存通道、网线"]
  B["<b>CPU、内存与 NUMA（第三章）</b><br/>• socket、核、内存控制器<br/>• 本地内存与远端内存<br/>• 设备也属于某个 NUMA 节点"]
  C["<b>找到设备、给它下命令（第四章）</b><br/>• PCIe 树与 BDF<br/>• 配置空间与 BAR<br/>• MMIO 与门铃"]
  D["<b>DMA：设备自己读写内存（第五章）</b><br/>• 描述符环与 head / tail<br/>• 设备用的是总线地址<br/>• 设备之间的 P2P"]
  E["<b>做完了怎么告诉 CPU（第六章）</b><br/>• MSI-X 中断<br/>• 轮询完成队列"]
  F["<b>驱动、/sys 与 /dev（第七章）</b><br/>• 驱动绑定设备<br/>• /sys 里的设备描述<br/>• 把门铃映射给用户态"]
  G["<b>一次跨机发送（第八章）</b><br/>• 每个部件做哪一步<br/>• 后面各篇展开哪一段"]
  A -->|"CPU 这一侧"| B
  A -->|"设备这一侧"| C
  C -->|"门铃响了，设备去取命令和数据"| D
  B -->|"DMA 读写的就是这块内存"| D
  D -->|"搬完了"| E
  E -->|"这些步骤由内核还是用户态来做"| F
  F -->|"串成一次发送"| G
  classDef hw fill:#f5f5f5,stroke:#616161;
  classDef cpu fill:#fff8e1,stroke:#f9a825;
  classDef dev fill:#e3f2fd,stroke:#1565c0;
  classDef sw fill:#e8f5e9,stroke:#2e7d32;
  class A hw;
  class B cpu;
  class C,D,E dev;
  class F,G sw;
```

**说明**：

- **一台 GPU 服务器里的部件**：GPU、NVSwitch、CPU、内存、PCIe switch、网卡在机箱里的位置，以及它们之间五种不同的连接（[第二章](#二一台-gpu-服务器里的部件)）。
- **CPU、内存与 NUMA**：每颗 CPU 有自己的内存和 PCIe 设备，访问另一颗 CPU 的内存要过 UPI（[第三章](#三cpu内存与-numa)）。
- **找到设备、给它下命令**：CPU 靠 PCIe 枚举找到设备，靠 BAR 把设备的寄存器放进地址空间，写一个门铃寄存器就是给设备下命令（[第四章](#四cpu-怎样找到设备怎样给它下命令)）。
- **DMA**：命令和数据都放在内存里，设备用自己的 DMA 引擎去取，CPU 不搬数据（[第五章](#五dma设备自己读写内存)）。
- **做完了怎么告诉 CPU**：设备发一个中断，或者 CPU 的一个核一直盯着完成队列（[第六章](#六做完了怎么告诉-cpu中断与轮询)）。
- **驱动、/sys 与 /dev**：内核驱动接管设备，在 `/sys` 里描述它；把门铃页映射给用户态，数据面就不用再进内核（[第七章](#七驱动sys-与-dev软件看到的机器)）。
- **一次跨机发送**：把上面的步骤按时间排开，对上后面各篇（[第八章](#八一次跨机发送里各部件做了什么)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 部件 | 两层托盘<br/>五种连接与各自的带宽量级<br/>每个部件在本系列里的角色 |
| 三 | CPU 与 NUMA | socket、核、内存控制器<br/>本地访问与远端访问<br/>设备的 NUMA 归属 |
| 四 | 找到设备、下命令 | PCIe 树与 BDF<br/>配置空间<br/>BAR 与物理地址空间<br/>MMIO 与门铃 |
| 五 | DMA | 为什么要 DMA<br/>描述符环<br/>设备用的地址<br/>设备之间的 P2P |
| 六 | 中断与轮询 | MSI-X<br/>轮询完成队列<br/>两种方式怎么选 |
| 七 | 驱动与 /sys | 驱动绑定<br/>/sys 里的设备描述<br/>/dev、mmap 与 kernel bypass |
| 八 | 串起来 | 一次跨机发送的七步<br/>后面各篇展开哪一段 |
| 九 | 本文小结 | — |
| 十 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、一台 GPU 服务器里的部件

### 1. 两层托盘

以 HGX 一类的 8 卡训练服务器为例，机箱里分两层：

![8 卡 GPU 服务器的内部：主板托盘与 GPU 托盘（示意）](/img/in-post/server-hardware-server-physical.svg)

**说明**：

- **GPU 托盘（下层）**：一块 GPU 底板（HGX baseboard），上面装 8 个 SXM 模块和几颗 NVSwitch 芯片。每个 SXM 模块是一张 GPU：中间是 GPU 芯片，两侧是 HBM 显存，它们在同一个封装里。GPU 之间的 NVLink 是这块底板上的走线，全部接到 NVSwitch。
- **主板托盘（上层）**：两颗 CPU 插在插座（socket）里，每颗两侧插着一排内存条（DIMM）；两颗 CPU 之间的 UPI 是主板走线。几颗 PCIe switch 芯片把 CPU 的 PCIe 通道分出去，每颗下面接 GPU 和网卡。
- **两层之间**：每张 GPU 一条 PCIe x16 连接（线缆或板间连接器），接到上层的 PCIe switch。GPU 和 CPU、和网卡说话，走的都是这条连接。
- **网卡**：插在 x16 插槽里的 PCIe 卡，端口露在机箱后面板，线缆接到机房里的 leaf 交换机。

各厂商的具体布局不同（PCIe switch 可能在 GPU 底板上，网卡可能做成模块），但部件和它们之间的连接关系是一样的。PCIe 插槽、SXM 模块、网卡的照片和局部特写在[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)第二、三、四章的开头。

### 2. 五种连接

机箱里的线按用途分五种，物理形态和带宽差别都很大：

| 连接 | 连的是谁 | 物理形态 | 带宽量级 | 详见 |
|---|---|---|---|---|
| NVLink | GPU ↔ NVSwitch ↔ GPU | GPU 底板上的 PCB 走线 | H100 每卡单向 450 GB/s | [《硬件互联》第三章](/hardware-interconnect-pcie-nvlink-and-topology.html#三nvlink-与-nvswitch) |
| PCIe | CPU ↔ PCIe switch ↔ GPU、网卡 | 主板走线、插槽、两层之间的线缆 | 5.0 x16 单向约 64 GB/s | [《硬件互联》第二章](/hardware-interconnect-pcie-nvlink-and-topology.html#二pcielane代际root-complex-与-p2p) |
| UPI | CPU ↔ CPU | 主板走线 | NCCL 对 Sapphire Rapids 估单向 22 GB/s | [《硬件互联》第六章](/hardware-interconnect-pcie-nvlink-and-topology.html#六numa-与亲和) |
| 内存通道 | CPU ↔ 内存条 | 主板走线、DIMM 插槽 | DDR5-4800 每通道 38.4 GB/s，读写共用 | 本文第三章 |
| 网线 | 网卡 ↔ leaf 交换机 | 光纤或铜缆（DAC） | NDR 单向 50 GB/s | [《硬件互联》第四章](/hardware-interconnect-pcie-nvlink-and-topology.html#四网卡与网络infinibandroce-与-8-卡-8-网卡) |

Table: 一台 GPU 服务器里的五种连接

前四种都在机箱里，只有网线出机箱。内存通道和其他四种不同：它不分方向，一个通道同一时刻要么读要么写，表里的 38.4 GB/s 是读写合计的上限（4800 MT/s × 每次 8 字节）。

### 3. 每个部件在本系列里的角色

| 部件 | 它做什么 | 在后面哪篇出场 |
|---|---|---|
| GPU（SM 与 HBM） | 算、存数据；通信的起点和终点 | 全部 |
| NVSwitch | 节点内任意两张 GPU 之间的一跳交换 | 《硬件互联》《NCCL 架构》 |
| CPU 核 | 跑 NCCL 的 proxy 线程、PyTorch 的 watchdog 线程，替 GPU 推进网卡 | 《NCCL 架构》《PyTorch 通信栈》 |
| 主机内存 | 网卡不能直接读写显存时的中转站；描述符、完成队列也放在这里 | 《RDMA 与 GPUDirect》《硬件互联》第七章 |
| PCIe switch | 把一条上行分给 GPU 和网卡；同一个 switch 下的设备互访不经过 CPU | 《硬件互联》 |
| 网卡 | 节点之间唯一的出口；自己做 DMA 和可靠传输 | 《RDMA 与 GPUDirect》 |

Table: 服务器部件在本系列里的角色

## 三、CPU、内存与 NUMA

### 1. socket、核与内存控制器

一颗 CPU 插在主板的一个插座里，所以服务器上「一颗 CPU」常叫一个 **socket**。一个 socket 里有几十个核，此外还有两样东西与本系列有关：

- **内存控制器**：它管着这颗 CPU 的几条内存通道，每条通道上插一到两根内存条。Intel Sapphire Rapids 每颗 8 条 DDR5 通道，AMD Genoa 每颗 12 条。这些内存条只挂在这一颗 CPU 上。
- **root complex**：PCIe 树的树根，也在 CPU 里（第四章）。插在这颗 CPU 下面的 GPU、网卡，都从它这里接入。

两颗 CPU 之间用 UPI（Ultra Path Interconnect，Intel）或 Infinity Fabric（AMD）连起来。一个核要读另一颗 CPU 那边的内存或设备，请求要先过 UPI。

![两颗 CPU 的 NUMA 结构：本地访问、远端访问与设备 DMA](/img/in-post/server-hardware-numa.svg)

**说明**：

- **本地访问**（绿色）：CPU0 的核读 CPU0 内存控制器下的内存，不出这颗 CPU。
- **远端访问**（橙色）：CPU0 的核读 CPU1 那边的内存，请求经 UPI 到 CPU1，由 CPU1 的内存控制器读出来再送回。延迟更高，带宽受 UPI 限制。
- **设备 DMA**（红色虚线）：挂在 CPU1 下面的网卡往 CPU0 的内存里写数据，要先进 CPU1 的 root complex，再过 UPI。

### 2. NUMA 节点：本地与远端

操作系统把「一颗 CPU、它的内存、它下面的 PCIe 设备」叫一个 **NUMA 节点**（Non-Uniform Memory Access，非一致内存访问：访问不同位置的内存，代价不一样）。双路服务器一般有两个 NUMA 节点；BIOS 里也可以把一颗 CPU 再切成几个节点（Intel 的 SNC、AMD 的 NPS），这时一台机器有四个或更多节点。

远端访问慢多少，平台差别很大，要在本机用 Intel MLC 之类的工具测；内核给出的是一张相对距离表，本地记 10，远端常见 20 或 21。在 Linux 上可以这样看：

```bash title='看 NUMA 节点、每个节点的核与内存'
numactl -H                              # 每个节点的 CPU 列表、内存大小、节点间距离表
lscpu | grep -i numa                    # 每个节点有哪些核
cat /sys/devices/system/node/node0/cpulist
```

Linux 默认把一页内存分配在**第一次写它的那个核**所在的节点上（first touch）。一块 buffer 落在哪个节点，取决于哪个线程第一次写它，而不是谁调用了分配函数。所以 NCCL 初始化时先把线程的 CPU 亲和设到 GPU 所在 NUMA 节点的核上，分配完主机侧的 buffer 再恢复原来的亲和；进程被绑错了节点，buffer 就落在远端，GPU 和网卡每次 DMA 都要过 UPI。

### 3. 设备也属于某个 NUMA 节点

每块 PCIe 设备挂在某一颗 CPU 的 root complex 下面，就属于那颗 CPU 的 NUMA 节点。内核把它写在 `/sys/bus/pci/devices/<设备地址>/numa_node` 里（设备地址的格式见下一章）。`nvidia-smi topo -m` 里 `SYS` 的意思就是两块设备分属两个 NUMA 节点、它们之间的路径要过 UPI。这件事对通信的影响，以及 NCCL 怎样按它绑核、选网卡，在[《硬件互联》第六章](/hardware-interconnect-pcie-nvlink-and-topology.html#六numa-与亲和)展开。

## 四、CPU 怎样找到设备、怎样给它下命令

### 1. PCIe 树与 BDF

PCIe 是一棵树：树根是 CPU 里的 root complex，它有若干个 root port；root port 下面可以直接接设备，也可以接 PCIe switch，switch 再分出更多端口。树的叶子是设备，PCIe 里叫 endpoint：GPU、网卡、NVMe 盘都是。

树上每一个设备功能有一个地址，叫 **BDF**（Bus、Device、Function，总线号、设备号、功能号），前面再加一个 PCI 域号，写成 `0000:17:00.0`：域 `0000`，总线 `17`，设备 `00`，功能 `0`。一张双口网卡常有两个功能（`.0` 和 `.1`），各算一个设备。本系列里 `lspci`、`/sys`、`nvidia-smi`、NCCL 日志里出现的 `busId`，说的都是这个地址。

开机时，固件和内核把整棵树走一遍：在每个可能的 BDF 上读配置空间的头两个字节，读到 `0xFFFF` 就说明那里没有设备，读到别的值就是一块设备的厂商号。这个过程叫**枚举**。枚举完，内核知道了每块设备在哪、是什么、要多大的地址窗口（下一节）。

```bash title='看 PCIe 树与设备'
lspci -tv                      # 树形：root port → switch → 设备
lspci -nn | grep -i -E 'nvidia|mellanox'   # 每块 GPU、网卡的 BDF、厂商号与设备号
```

### 2. 配置空间：设备的身份证

每个设备功能有一块**配置空间**：前 256 字节是所有 PCI 设备都有的标准头，PCIe 把它扩展到 4 KB。CPU 用专门的配置读写访问它，里面与本系列有关的字段：

| 字段 | 含义 | 例子 |
|---|---|---|
| Vendor ID | 厂商号 | NVIDIA `0x10de`，Mellanox（NVIDIA 网卡）`0x15b3` |
| Device ID | 型号 | 驱动按「厂商号 + 型号」决定由谁接管 |
| Class Code | 设备类别 | `0x0302` 3D 控制器（数据中心 GPU），`0x0207` InfiniBand 控制器，`0x0200` 以太网控制器 |
| BAR0～BAR5 | 设备要的地址窗口，以及系统分给它的起始地址 | 下一节 |
| Capability 链表 | 可选功能的寄存器组 | PCIe 链路能力与状态（`LnkCap`、`LnkSta`）、MSI-X（第六章）、ACS、MaxPayload 与 MaxReadReq |

Table: 配置空间里与本系列有关的字段

`lspci -vvv -s <BDF>` 把这块空间解码成可读的文字；[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)里查链路宽度、ACS、MaxReadReq 的命令，读的都是这里的寄存器。

### 3. BAR：把设备放进地址空间

CPU 访问内存用的是物理地址。一台机器的物理地址空间里，并不全是内存条：有一段一段的地址分给了设备。设备在配置空间的 BAR（Base Address Register，基址寄存器）里声明「我要一个多大的窗口」，枚举时固件或内核给它分一段物理地址，写回 BAR。从此以后，CPU 对这段地址的读写不会落到内存条上，而是变成发给这块设备的 PCIe 事务。这叫 **MMIO**（Memory-Mapped I/O，内存映射 I/O）。

窗口大小是这样问出来的：软件往 BAR 写全 1，再读回来，设备把它不能改的低位保持为 0，读回值里低位 0 的个数就是窗口大小的对数。

![配置空间里的 BAR 与物理地址空间：一段段地址分给内存条，另一些分给 GPU 和网卡的寄存器与显存窗口](/img/in-post/server-hardware-bar-address-map.svg)

**说明**：

- **内存条**：物理地址空间里的两段（低段与高段），中间留出的一段给 32 位的设备窗口用。
- **网卡的 BAR0**：网卡的寄存器，其中有一批**门铃**页（下一节）。
- **GPU 的 BAR0**：GPU 的控制寄存器，驱动用它配置 GPU。
- **GPU 的 BAR1**：一扇通往显存的窗口。落在这段地址上的读写被 GPU 转成对显存的读写。A100、H100 打开 Large BAR 以后，BAR1 和整块显存一样大。网卡直接读写显存的 GPUDirect RDMA、CPU 直接读写显存的 GDRCopy，都靠这扇窗口（[《RDMA 与 GPUDirect》第八章](/rdma-and-gpudirect.html#八gpudirect-rdma)）。

```bash title='看一块设备的 BAR'
lspci -vvv -s 0000:17:00.0 | grep -i region      # Region 0/1/3: 起始地址与大小
cat /sys/bus/pci/devices/0000:17:00.0/resource   # 每行一个 BAR：起始、结束、标志
nvidia-smi -q -d MEMORY | grep -A3 BAR1          # GPU BAR1 的大小与已用
```

### 4. MMIO 与门铃：给设备下命令

有了 BAR，CPU 给设备下命令就是往 BAR 里的某个地址写一个值。这样的访问有两个特点，决定了驱动的写法：

1. **写是 posted 的，读要等回复**。CPU 写一个 MMIO 地址，这个写变成一个 PCIe 事务发出去，CPU 不等设备确认就继续往下执行；读一个 MMIO 地址则要等设备把值送回来，要跨一趟 PCIe，大约一微秒。所以驱动尽量只写不读。
2. **不走 CPU 缓存**。MMIO 地址被映射成不可缓存（或写合并），每次读写都真的到达设备，不会停在 cache 里。

所以设备的寄存器不适合装大段数据。真正的命令（发哪块数据、多长、发给谁）写在主机内存里的一个队列中，CPU 只往设备的一个寄存器写一个数，告诉它「队列里有新东西了，到第几条为止」。这个寄存器叫**门铃**（doorbell）。网卡、GPU、NVMe 盘都是这个模式：

- 网卡：发送队列里放发送请求，门铃里写新的队尾位置（第五章）。
- GPU：CUDA 驱动把 kernel 启动、拷贝等命令写进内存里的命令缓冲，再写 GPU 的门铃寄存器。
- NVMe：提交队列加门铃，结构与网卡几乎一样。

## 五、DMA：设备自己读写内存

### 1. 为什么要 DMA

假设网卡要发 1 MB 数据。如果让 CPU 把数据一字一字地写进网卡的 BAR，CPU 的一个核要一直忙着，而且 MMIO 写一次只带几个字节到几十个字节，远远喂不饱一张 400 Gb/s 的网卡。

DMA（Direct Memory Access，直接内存访问）反过来：设备上有自己的 **DMA 引擎**，它能主动向主机内存的地址发 PCIe 读写事务。CPU 只告诉设备「数据在内存的哪里、多长」，搬运由设备自己完成，CPU 在这期间可以干别的。网卡、NVMe 盘有 DMA 引擎；GPU 有专门做拷贝的 copy engine，`cudaMemcpy` 在主机内存和显存之间搬数据用的就是它。

### 2. 描述符环：CPU 和设备之间的约定

CPU 怎样把「数据在哪里」告诉设备？靠放在主机内存里的一个环形队列。队列的每一项叫**描述符**，写着一块数据的地址、长度和几个标志位。CPU 和设备各管一个下标：

![描述符环：CPU 写描述符并推进 tail，设备读到 tail 为止并推进 head，完成后写完成队列](/img/in-post/server-hardware-dma-ring.svg)

**说明**：

- **发送队列**：主机内存里的一个数组，首尾相接当成环用。CPU 往里写描述符，每写一个就把 **tail**（队尾，下一个要写的位置）加一。
- **门铃**：CPU 写完描述符，把新的 tail 写进网卡 BAR 里的门铃寄存器。网卡由此知道「从 head 到 tail 之间是新活」。
- **head**：网卡处理到哪里了。网卡用 DMA 读出 head 处的描述符，再按描述符里的地址用 DMA 读出数据，发出去，然后 head 加一。
- **完成队列**：网卡每做完一条，就用 DMA 往主机内存里另一个环（完成队列）写一条完成记录。CPU 读完成队列，就知道哪些描述符指向的 buffer 可以复用了。
- **队列满**：tail 追上 head 时队列满了，CPU 要等网卡处理掉一些。两个下标只由各自的一方推进，所以不需要锁。

一次发送按时间顺序是这样的：

```mermaid
%% 图：网卡发送一块数据的七步：CPU 只写描述符和门铃，数据由网卡的 DMA 引擎自己读
sequenceDiagram
  participant CPU as CPU 核（驱动或用户态库）
  participant MEM as 主机内存
  participant NIC as 网卡（DMA 引擎）
  CPU->>MEM: ① 在发送队列 tail 处写描述符：地址、长度
  CPU->>NIC: ② MMIO 写门铃：新的 tail
  NIC->>MEM: ③ DMA 读描述符
  NIC->>MEM: ④ DMA 读数据
  NIC->>NIC: ⑤ 组包，发上网线
  NIC->>MEM: ⑥ DMA 写完成队列
  CPU->>MEM: ⑦ 读完成队列（中断唤醒，或一直轮询），回收 buffer
```

CPU 在这七步里只做了 ①、② 和 ⑦，数据本身一个字节也没经过 CPU。RDMA 的 Work Queue 与 Completion Queue 就是这套结构，只是由用户态直接操作（第七章，以及[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html#4-work-requestcompletion-queue-与轮询)）。

### 3. 设备用的是总线地址

描述符里写的地址，是设备在 PCIe 上发事务时用的地址，叫**总线地址**（bus address）或 DMA 地址。它不是进程里的虚拟地址：设备不知道哪个进程的页表长什么样。没有 IOMMU 时，总线地址就是物理地址；有 IOMMU 时，它是 IOMMU 再翻一次的地址。

这带来两个约束，都由驱动和操作系统负责：

1. 软件交给设备的 buffer，要先查出它的总线地址，写进描述符。一块在虚拟地址上连续的 buffer，在物理上可能是分散的几页，所以描述符常常是「地址 + 长度」的列表（scatter-gather list）。
2. 设备在读写期间，这几页不能被操作系统换出到磁盘、也不能被挪到别的物理位置，否则设备会读到别人的数据。这就是 pinned（锁页）内存的由来。

虚拟地址、页表、pinned memory 和 IOMMU 都属于操作系统，在本系列 00 的下一篇（操作系统：内存、进程与并发）里展开。

### 4. 设备之间直接 DMA：P2P

DMA 的目标不一定是内存条。第四章说过，GPU 的 BAR1 是一扇通往显存的窗口，它也是一段 PCIe 地址。网卡的 DMA 引擎如果把 BAR1 里的地址当成目标，读写就落在 GPU 的显存上，数据不经过主机内存。这叫 **PCIe P2P**（peer-to-peer）。

- GPU 之间没有 NVLink 时，GPU0 的 copy engine 向 GPU1 的 BAR1 写，就是 PCIe 上的 GPU P2P。
- 网卡向 GPU 的 BAR1 读写，就是 GPUDirect RDMA。

P2P 事务在 PCIe 树上走哪条路（同一个 switch 内转发，还是上行到 root complex），决定了它能跑多快，甚至能不能跑。这是[《硬件互联》第二章](/hardware-interconnect-pcie-nvlink-and-topology.html#3-p2p-事务走-switch-与走-root-complex)的内容。

## 六、做完了怎么告诉 CPU：中断与轮询

### 1. 中断：MSI-X

设备做完一件事，可以**发一个中断**。PCIe 上的中断本身也是一次内存写，叫 MSI-X（Message Signaled Interrupts，扩展版）：设备往一个特殊的地址写一个值，CPU 的中断控制器认得这个地址，就打断某个核正在做的事，转去执行驱动注册的中断处理函数。处理函数读完成队列，唤醒在等这件事的线程。

- 一块设备最多可以有 2048 个 MSI-X 向量，网卡通常每个队列一个，分别绑到不同的核上，这样多个队列的中断不会挤在一个核上。
- `/proc/interrupts` 列出每个中断向量在每个核上触发了多少次；`/proc/irq/<号>/smp_affinity_list` 决定它落在哪些核上。
- 网卡一般会**合并中断**：等几个完成凑在一起，或者等一小段时间，再发一个中断，用一点延迟换更少的打断。

中断的代价在于打断与唤醒：保存和恢复现场，中断处理，再把睡着的线程调度回来，加起来是微秒级。[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html#二为什么需要-rdma)引用的测量里，同机房 TCP 一次往返空载约 23 µs，改用忙轮询能压到 18 µs，差出来的一部分就是中断和唤醒。

### 2. 轮询：一个核盯着完成队列

另一种做法是不要中断：让一个线程在一个核上反复读完成队列，看下一条完成记录是否已经写进来。完成记录是网卡用 DMA 写进主机内存的，CPU 读的是自己的缓存，网卡一写，那条缓存行就失效，CPU 下一次读就看到新值。

- **延迟**：设备一写完，下一次循环就能看到，没有打断和唤醒，亚微秒级。
- **代价**：这个核一直在转，100% 占用，不能干别的；它一旦被别的进程抢走，完成就没人处理了。

本系列里到处是轮询：RDMA 的 `ibv_poll_cq`，NCCL proxy 线程的主循环，以及 GPU kernel 自己在显存里自旋等一个 flag（NCCL 的 LL 协议、vLLM 的 custom all-reduce、DeepEP）。最后这种在 GPU 上的轮询，原理和这里一样，在 GPU 那一篇讲。

### 3. 两种方式怎么选

![中断与轮询的时间线：同一个完成，中断要经过打断、处理与唤醒，轮询在下一次循环就看到（示意）](/img/in-post/server-hardware-irq-vs-poll.svg)

| 方式 | 从设备写完到线程看到 | CPU 代价 | 本系列里谁用 |
|---|---|---|---|
| 中断 | 微秒级：打断、处理函数、唤醒线程 | 没事时不占 CPU | TCP 协议栈；RDMA 的 `ibv_get_cq_event` 等待模式 |
| 轮询 | 亚微秒：下一次循环 | 独占一个核 | NCCL proxy 线程、RDMA 的 `ibv_poll_cq`、GPU 上的 flag 自旋 |

Table: 中断与轮询的对比

通信库在乎的是每一步的固定延迟，也就是代价模型里的 α，所以数据面几乎都选轮询，代价是一个专用的核。这也是 NCCL 要求 proxy 线程绑核、不能被抢占的原因（[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html#5-proxy-线程gpu-不能驱动网卡)）。

## 七、驱动、/sys 与 /dev：软件看到的机器

### 1. 驱动绑定到设备

枚举完成后，内核拿每块设备的「厂商号 + 型号」去找能接管它的驱动。驱动是一个内核模块，接管设备时它要做几件事：把 BAR 映射进内核的地址空间，在主机内存里分配描述符环和完成队列并把它们的总线地址告诉设备，申请 MSI-X 向量，最后在 `/dev` 下建出设备文件，给用户态程序打开。

```bash title='看每块设备由哪个驱动接管、加载了哪些模块'
lspci -k -s 0000:17:00.0       # Kernel driver in use: 当前接管它的驱动
lsmod | grep -E 'nvidia|mlx5|ib_|gdrdrv'
```

本系列会碰到的内核模块：

| 模块 | 做什么 | 在后面哪篇出场 |
|---|---|---|
| `nvidia` | NVIDIA GPU 的主驱动，建 `/dev/nvidia0` 等设备文件 | 全部 |
| `nvidia_uvm` | 统一内存（managed memory）的缺页处理 | GPU 那一篇 |
| `mlx5_core` | NVIDIA（Mellanox）ConnectX 网卡的核心驱动 | 《RDMA 与 GPUDirect》 |
| `mlx5_ib`、`ib_core`、`ib_uverbs` | RDMA 子系统；`ib_uverbs` 建 `/dev/infiniband/uverbs0`，给用户态的 verbs 库用 | 《RDMA 与 GPUDirect》 |
| `nvidia_peermem` | 让 RDMA 子系统能把显存地址翻成 BAR1 里的总线地址 | 《RDMA 与 GPUDirect》第八章 |
| `gdrdrv` | GDRCopy 的内核部分，把 BAR1 映射给用户态 | 《RDMA 与 GPUDirect》第九章 |

Table: 本系列涉及的内核模块

### 2. /sys：内核对硬件的描述

内核把它知道的每块 PCIe 设备做成 `/sys/bus/pci/devices/<BDF>/` 下的一个目录，每个文件是一项属性，用 `cat` 就能读。本系列用到的：

| 文件 | 内容 | 谁读它 |
|---|---|---|
| `vendor`、`device`、`class` | 配置空间里的厂商号、型号、类别 | NCCL 判断一块设备是 GPU 还是网卡 |
| `numa_node`、`local_cpulist` | 设备所属的 NUMA 节点、离它近的核 | NCCL 绑核；`nvidia-smi topo -m` 的 CPU Affinity 列 |
| `current_link_speed`、`current_link_width`<br/>`max_link_speed`、`max_link_width` | PCIe 链路当前与最大的速率、宽度 | NCCL 估算 PCIe 带宽；排查链路降级 |
| `resource`、`resource0`… | 每个 BAR 的地址范围；`resourceN` 可以被 `mmap` | 用户态驱动、调试工具 |
| `driver` | 指向接管它的驱动 | 排查「设备没被驱动接管」 |
| 目录本身的路径 | `/sys/devices/pci0000:16/0000:16:02.0/0000:17:00.0`：从 root port 一路下来的每一级 | NCCL 由此还原出整棵 PCIe 树 |

Table: /sys 里与本系列有关的设备属性

最后一行是 NCCL 拓扑探测的起点：它把每块 GPU 和网卡在 `/sys/devices` 下的真实路径一级一级拆开，就知道两块设备在哪个 switch 下汇合、要不要经过 root complex（[《NCCL 架构》第三章](/nccl-architecture-topology-channels-algorithms-and-protocols.html#三拓扑探测从-sys-和-nvml-到-xml-树)）。

### 3. /dev、mmap 与 kernel bypass

用户态程序要用设备，先 `open` 它在 `/dev` 下的设备文件。接下来有两种用法：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：用户态给设备下命令的两条路：每次经系统调用进内核，或把门铃页映射进进程后直接写
flowchart TB
  APP["<b>用户态程序</b><br/>• 要发一块数据"]
  subgraph K["经内核（TCP socket）"]
    direction TB
    SYS["<b>系统调用</b><br/>• send / write / ioctl<br/>• 用户态切到内核态"]
    DRV["<b>内核驱动</b><br/>• 拷贝或锁住 buffer<br/>• 写描述符、写门铃"]
    SYS --> DRV
  end
  subgraph U["不经内核（RDMA verbs、CUDA）"]
    direction TB
    LIB["<b>用户态库</b><br/>• libibverbs、libcuda<br/>• 描述符环在进程自己的内存里"]
    DB["<b>映射进进程的门铃页</b><br/>• 初始化时 mmap 一次<br/>• 之后直接写，不进内核"]
    LIB --> DB
  end
  APP -->|"每次发送"| SYS
  APP -->|"每次发送"| LIB
  DRV --> DEV["<b>设备</b><br/>• DMA 读描述符和数据"]
  DB --> DEV
  classDef k fill:#fbe9e7,stroke:#c0392b;
  classDef u fill:#e8f5e9,stroke:#2e7d32;
  class SYS,DRV k;
  class LIB,DB u;
```

**说明**：

- **经内核**：每发一次都要一次系统调用，从用户态切进内核态，由驱动写描述符和门铃。TCP 的 `send` 还要把数据从用户 buffer 拷进内核的 socket buffer。一次系统调用本身就要上百纳秒，再加上拷贝。
- **不经内核**：初始化时，驱动把网卡 BAR 里属于这个进程的一页门铃，通过 `mmap` 映射进进程的地址空间，描述符环也放在进程自己注册过的内存里。之后每次发送，用户态库直接写描述符、直接写门铃，不进内核。这就是 **kernel bypass**，RDMA 的数据面靠的就是它（[《RDMA 与 GPUDirect》第二章](/rdma-and-gpudirect.html#二为什么需要-rdma)）。CUDA 也是一样：libcuda 把命令写进内存里的命令缓冲，再写一个映射给用户态的门铃，大多数 kernel 启动不进内核。
- **内核还管什么**：kernel bypass 只绕开数据面。打开设备、分配队列、注册内存、建立连接这些控制面操作，仍然走系统调用，由驱动检查权限。

## 八、一次跨机发送里，各部件做了什么

把前面各章串起来。节点 A 上一个进程要把主机内存里的 1 MB 数据，经 RDMA 网卡写到节点 B 的主机内存里（不开 GPUDirect RDMA，数据已经在主机内存）：

```mermaid
%% 图：一次跨机 RDMA 写的七步：用户态写描述符和门铃，两端网卡各自 DMA，发送端轮询完成队列
sequenceDiagram
  participant P as proxy 线程（节点 A 的一个核）
  participant MA as 节点 A 主机内存
  participant NA as 节点 A 网卡
  participant NB as 节点 B 网卡
  participant MB as 节点 B 主机内存
  P->>MA: ① 写描述符：本地地址、长度、对端地址
  P->>NA: ② 写映射进进程的门铃（MMIO，不进内核）
  NA->>MA: ③ DMA 读描述符，再 DMA 读 1 MB 数据
  NA->>NB: ④ 经 leaf / spine 交换机发出
  NB->>MB: ⑤ DMA 写进对端内存（对端 CPU 不参与）
  NB-->>NA: ⑥ 回确认
  NA->>MA: ⑦ DMA 写完成队列；proxy 线程轮询看到
```

| 步骤 | 用到本文哪一章 | 后面哪篇展开 |
|---|---|---|
| proxy 线程跑在哪个核、buffer 落在哪个 NUMA 节点 | 第三章 | 《硬件互联》第六章、《NCCL 架构》 |
| ① ② 描述符与门铃，不进内核 | 第四、五、七章 | 《RDMA 与 GPUDirect》 |
| ③ ⑤ 网卡 DMA；数据在显存里时改由网卡读写 BAR1 | 第五章 | 《RDMA 与 GPUDirect》第八章 |
| ③ 这次 DMA 经过的 PCIe 路径有多快 | 第四章 | 《硬件互联》第二、五章 |
| ④ 交换网 | 第二章 | 《硬件互联》第八章 |
| ⑦ 轮询完成队列 | 第六章 | 《RDMA 与 GPUDirect》《NCCL 架构》 |

Table: 一次跨机发送的各步对应的章节

## 九、本文小结

- **部件与连接**
  - 8 卡服务器分 GPU 托盘（SXM 模块、NVSwitch）与主板托盘（CPU、内存、PCIe switch、网卡）。
  - 五种连接：NVLink（底板走线）、PCIe（主板走线与线缆）、UPI、内存通道、网线；只有网线出机箱。
- **CPU 与 NUMA**
  - 一个 socket 有自己的内存控制器和 root complex；一颗 CPU、它的内存和设备是一个 NUMA 节点。
  - 跨节点访问要过 UPI；Linux 默认按第一次写的核分配内存，所以先绑核再分配 buffer。
- **找到设备、下命令**
  - PCIe 是一棵树，设备地址是 BDF；枚举时读配置空间，得到厂商号、型号、类别和 BAR。
  - BAR 把设备的寄存器和显存窗口放进物理地址空间，CPU 读写这些地址就是 MMIO。
  - MMIO 写不等确认、读要等一趟 PCIe；命令放内存，门铃只写一个数。
- **DMA**
  - 设备的 DMA 引擎自己读写主机内存；CPU 和设备靠描述符环与 head / tail 下标约定，完成写进完成队列。
  - 设备用总线地址，buffer 在读写期间不能被换出或挪动。
  - DMA 的目标也可以是另一块设备的 BAR：GPU P2P、GPUDirect RDMA。
- **通知 CPU**
  - 中断（MSI-X）不占 CPU，但有打断和唤醒的微秒级延迟；轮询亚微秒，独占一个核。
  - 通信库的数据面几乎都轮询。
- **软件看到的机器**
  - 驱动按厂商号与型号接管设备；`/sys/bus/pci/devices/<BDF>/` 给出 NUMA 归属、链路状态和 PCIe 树上的路径。
  - 把门铃页 `mmap` 给用户态，数据面就不用进内核：RDMA 和 CUDA 都这样做。

## 十、自测

1. 一个 BDF 写成 `0000:3b:00.1`，它和 `0000:3b:00.0` 是什么关系？

   <details markdown="1"><summary>答案</summary>

   同一块设备（同总线 `3b`、同设备号 `00`）的两个功能，常见于双口网卡的两个端口。每个功能有自己的配置空间、BAR 和驱动实例。

   </details>

2. 驱动给网卡下发送命令，为什么不把要发的数据直接写进网卡的寄存器？

   <details markdown="1"><summary>答案</summary>

   MMIO 写一次只带几个到几十个字节，靠 CPU 一笔笔写，一个核忙不过来也喂不饱网卡。命令和数据都放在主机内存里，CPU 只写门铃，数据由网卡的 DMA 引擎自己去读。

   </details>

3. 驱动为什么尽量避免读设备的寄存器？

   <details markdown="1"><summary>答案</summary>

   MMIO 写是 posted 的，CPU 不等确认；读要等设备把值沿 PCIe 送回来，约一微秒，CPU 在这期间干等。

   </details>

4. 发送队列里 head 是 5，tail 是 9。网卡还要处理几条描述符？谁会把 tail 改成 10？

   <details markdown="1"><summary>答案</summary>

   4 条（下标 5、6、7、8）。tail 只由 CPU 推进：CPU 在下标 9 写入新描述符后把 tail 改成 10，再把 10 写进门铃。

   </details>

5. 一块 buffer 由绑在 NUMA 节点 0 的线程分配，再交给绑在节点 1 的线程第一次写。在 Linux 默认策略下，它的物理页大多在哪个节点？

   <details markdown="1"><summary>答案</summary>

   节点 1。默认策略按第一次写（触发缺页）的那个核所在的节点分配物理页，分配调用本身（`malloc`）只是保留虚拟地址。

   </details>

6. 网卡的 DMA 引擎往 GPU 的显存里写数据，目标地址落在哪里？这叫什么？

   <details markdown="1"><summary>答案</summary>

   落在 GPU 的 BAR1 窗口里，GPU 把对 BAR1 的写转成对显存的写。这是 PCIe P2P，用在网卡上就是 GPUDirect RDMA。

   </details>

7. 一个通信库的数据面换成中断等待完成，CPU 占用下降了，什么会变差？为什么？

   <details markdown="1"><summary>答案</summary>

   每一步的固定延迟（α）变大：每个完成都要经过中断、处理函数和线程唤醒，微秒级；轮询在下一次循环就能看到，亚微秒。小消息的通信时间主要由 α 决定，会明显变慢。

   </details>

8. RDMA 的数据面「不进内核」，那么打开设备、注册内存这些操作也不进内核吗？

   <details markdown="1"><summary>答案</summary>

   要进。kernel bypass 只绕开数据面：初始化时驱动把门铃页 `mmap` 给进程之后，发送和轮询完成都在用户态完成；打开设备、分配队列、注册内存、建立连接仍是系统调用，由驱动检查权限。

   </details>

[^q0]: 分两层托盘：GPU 托盘上是 8 个 SXM 模块（GPU 芯片和 HBM）与 NVSwitch，主板托盘上是两颗 CPU、内存条、PCIe switch 和网卡；两层之间每张 GPU 一条 PCIe x16 连接。五种连接：NVLink 是 GPU 底板上的走线（H100 每卡单向 450 GB/s），PCIe 是主板走线、插槽和线缆（5.0 x16 单向约 64 GB/s），UPI 是两颗 CPU 之间的主板走线，内存通道连 CPU 和内存条（DDR5-4800 每通道 38.4 GB/s，读写共用），网线连网卡和 leaf 交换机（NDR 单向 50 GB/s）。详见[第二章](#二一台-gpu-服务器里的部件)。
[^q1]: 开机时固件和内核枚举 PCIe 树，在每个 BDF 上读配置空间，读到厂商号就说明有设备；配置空间还给出型号、类别和 BAR。系统给每个 BAR 分一段物理地址，此后 CPU 读写这段地址就是对设备寄存器的 MMIO。下命令时，命令本身写在主机内存的队列里，CPU 只往设备的门铃寄存器写一个新的队尾下标。详见[第四章](#四cpu-怎样找到设备怎样给它下命令)。
[^q2]: 设备有自己的 DMA 引擎，能主动向主机内存（或另一块设备的 BAR）发 PCIe 读写。CPU 在内存里的描述符环中写下数据的总线地址和长度，推进 tail 并写门铃；设备读描述符、读写数据、推进 head，完成后往完成队列写一条记录。数据不经过 CPU。详见[第五章](#五dma设备自己读写内存)。
[^q3]: 两种方式：设备发一个 MSI-X 中断（本身是一次对特殊地址的内存写），打断某个核去跑处理函数、唤醒等待的线程，微秒级；或者一个核一直轮询完成队列，设备一写下一次循环就看到，亚微秒级，但独占这个核。通信库的数据面几乎都用轮询。详见[第六章](#六做完了怎么告诉-cpu中断与轮询)。
[^q4]: 每颗 CPU 有自己的内存控制器，内存条只挂在一颗 CPU 上。核访问本 CPU 的内存是本地访问；访问另一颗 CPU 的内存要经 UPI 到对方的内存控制器再送回，延迟更高、带宽受 UPI 限制。一颗 CPU 加它的内存和设备是一个 NUMA 节点。详见[第三章](#三cpu内存与-numa)。
