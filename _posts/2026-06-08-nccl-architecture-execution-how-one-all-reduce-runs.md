---
layout: post
date: 2026-06-08 12:00:00
series: communication-and-interconnect
title: "通信与互联（05）：NCCL 架构（下）——执行：一次 all_reduce 怎样选算法、搬数据"
subtitle: "NCCL Architecture, Part 2: Execution — How One all_reduce Picks an Algorithm and Moves Data"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 NCCL 2.32.3 发布于本文日期之后。

[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html)讲完了初始化：NCCL 看清机器，搜出能同时放下几条 ring，建好了 channel 和到邻居的连接，又在调优表里给每种「算法 × 协议」填好延迟和带宽。

还有一件事没有定：那时不知道要传多大的数据，所以路和时间都有了，用哪一种还没有选。本篇接着走主线的后一段，**执行**。从一次 `ncclAllReduce` 调用开始，先选，再切，最后把数据送到对端。

> **同一个 all_reduce，在带 NVSwitch 的单机、只有 NVLink 直连的单机、只有 PCIe 的单机、32 台机器上，NCCL 选的算法和协议各不相同。它根据什么选？[^q0] 如果设 `NCCL_ALGO=Ring` 不让它选，要付出什么代价？[^q1] 选好之后，1 MB 数据怎样切开、由谁搬给下一张卡，对端又怎样知道数据已经写完？[^q2] 跨机器时，为什么还要一个 CPU 线程？[^q3]**

## 一、总览：从一次调用到数据送达

### 1. 本篇在整体中的位置

两篇一起回答的问题是：**训练脚本里一句 `dist.all_reduce(t)`，NCCL 怎样知道该走哪条路、用哪种算法，又怎样把数据送到对端？**下面是上篇的同一张总图，这次高亮的是执行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：NCCL 架构总图（下篇视角）：蓝色的执行是本篇的内容，灰色的初始化是上篇讲过的内容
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
  class A,B,C,T off;
  class S,K,P on;
```

两条虚线是上篇交下来的东西，本篇一开始就要用：

| 上篇留下的 | 里面是什么 | 本篇在哪里用 |
|---|---|---|
| 调优表 | 每种「算法 × 协议」一对延迟和带宽 | 第二、三章查表 |
| channel | 环上的前后邻居、树上的父子 | 第四章切分，第五章按环走 |
| 连接 | buffer（分成 8 个 slot）、`tail`（写了多少）、`head`（读走了多少）的地址 | 第五章写 buffer，第六章通知，第七章过网 |

Table: 初始化交给执行的三样东西

### 2. 本篇的主线

本篇按一次调用的时间顺序组织：先查表选出算法和协议，再把任务切给各条 channel、启动 kernel；kernel 一步步收、累加、发，每一步靠协议通知对端；对端在另一台机器上时，最后一段交给 proxy 线程。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：按消息大小选出算法和协议，切分后启动 kernel，把数据送到对端，最后在日志里核对
flowchart TB
  subgraph PICK["选算法和协议（第二、三章）"]
    direction TB
    C2["<b>查表（第二章）</b><br/>• 代入消息大小，取最快的一格<br/>• 小消息少用几条 channel<br/>• 怎样干预选择"]
    C3["<b>四台机器上的选择（第三章）</b><br/>• 各选出什么、为什么<br/>• 强行 Ring 的代价"]
    C2 -->|"把四台机器的数代进去"| C3
  end
  subgraph CUT["切分并启动 kernel（第四章）"]
    C4["<b>入队与切分（第四章）</b><br/>• 任务入队，group 结束时启动<br/>• 1 MB 的三层切分<br/>• 一个 kernel，8 个 block"]
  end
  subgraph MOVE["把数据送到对端（第五到七章）"]
    direction TB
    C5["<b>kernel（第五章）</b><br/>• 一步 ring：收、累加、发<br/>• send 与 recv 为什么要同组"]
    C6["<b>三种协议（第六章）</b><br/>• 对端怎样知道数据到了<br/>• 同一份数据的三种摆法"]
    C7["<b>proxy（第七章）</b><br/>• 替 GPU 操作网卡<br/>• 工作单、三个游标"]
    C5 -->|"写完一块，要通知对端"| C6
    C6 -->|"对端在另一台机器上"| C7
  end
  C8["<b>读执行日志（第八章）</b><br/>• 每次选了什么，跟表对不对得上"]
  C3 -->|"算法、协议定了"| C4
  C4 -->|"每个 block 搬自己那条 channel"| C5
  C7 -->|"对照真实输出"| C8
  classDef pick fill:#fce4ec,stroke:#ad1457;
  classDef cut fill:#fff3e0,stroke:#ef6c00;
  classDef move fill:#e8f5e9,stroke:#2e7d32;
  classDef log fill:#f3e5f5,stroke:#7b1fa2;
  class C2,C3 pick;
  class C4 cut;
  class C5,C6,C7 move;
  class C8 log;
```

**说明**：

- **查表**：把消息大小代进调优表，哪种组合最快就用哪种（[第二章](#二查表按消息大小选出算法和协议)）。
- **四台机器上的选择**：把数字代进去，回答开头的前两个问题（[第三章](#三四台机器上的选择)）。
- **入队与切分**：`ncclAllReduce` 只是登记任务，到 group 结束才切分数据、启动 kernel（[第四章](#四入队与切分从-ncclallreduce-到一个-kernel)）。
- **kernel**：GPU 上的一个 kernel 完成全部的收、累加、发（[第五章](#五kernelgpu-怎样执行一步-ring)）。
- **三种协议**：数据写进对端的 buffer 之后，对端怎样知道可以读了（[第六章](#六三种协议对端怎样知道数据到了)）。
- **proxy**：GPU 写好数据，CPU 线程替它交给网卡（[第七章](#七proxy跨机时谁来操作网卡)）。
- **读执行日志**：每次选了什么、连接走的哪条路，都能在日志里看到（[第八章](#八读执行日志)）。

### 3. 贯穿全篇的例子

讲「选」的第二、三章，用上篇那台 8 卡 A100，再加上四台配置不同的机器。

讲「搬」的第四到七章，用上篇开头的例子：两台机器，每台 4 张 H100，8 个 rank 对 1 MB（262144 个 float32）做一次 all_reduce，8 条 channel。channel 0 的环是 0→1→2→3→4→5→6→7→0，其中 3→4 和 7→0 跨机器。这几章固定用 **Ring + Simple** 来讲。真实运行时，NCCL 对 1 MB 往往会选延迟更低的组合；用 Ring + Simple 是因为它的动作最完整，别的协议省掉的步骤，在它身上都能看到。

### 4. 本文的章节安排

本篇的源码以 NCCL 2.32.3 为准，路径都相对仓库根目录。文中的延迟和带宽数字来自 NCCL 源码里的常数，是模型值，不是实测。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 查表 | 代入消息大小，取最快的<br/>两种组合在哪里换手<br/>用几条 channel<br/>怎样干预 |
| 三 | 四台机器上的选择 | 逐台算<br/>按消息大小汇总<br/>强行 Ring 的代价 |
| 四 | 入队与切分 | 任务队列与 group<br/>1 MB 的三层切分<br/>从任务到 kernel 参数<br/>一个 kernel、8 个 block |
| 五 | kernel | 一步 ring<br/>14 步拼成一次 all_reduce<br/>send 与 recv 的死锁 |
| 六 | 三种协议 | 通知对端的难处<br/>Simple、LL、LL128<br/>三种协议对照 |
| 七 | proxy | 为什么需要 CPU 线程<br/>两端各有哪些内存<br/>一个 slot 过网的全程<br/>工作单怎样交接<br/>三个游标、卡住与抖动 |
| 八 | 读执行日志 | 连接行与选择行<br/>用脚本核对 |
| 九 | 本文小结 | 本篇要点<br/>两篇合起来的全过程<br/>源码位置 |
| 十 | 自测 | 九道题 |

Table: 本文的章节安排

## 二、查表：按消息大小选出算法和协议

### 1. 代入消息大小，取最快的

上篇给每种组合填好了 lat 和 bw。现在消息大小 $$S$$ 知道了，代进同一个公式，算出每格要多久，取最小的：

$$
T(S) = \text{lat} + \frac{S}{1000 \times \text{bw}}
$$

还是 8 卡 A100。Ring + Simple 的 lat 是 56.0 µs、bw 是 137.1 GB/s，代入 1 MiB：$$T = 56.0 + 1048576 / 137100 = 56.0 + 7.6 = 63.6\ \text{µs}$$。每一格都这样算一遍：

![同一张调优表代入两种大小：1 MiB 时 Ring + LL 最小，25 MiB 时 Ring + Simple 最小](/img/in-post/nccl-architecture-tuning-lookup.svg)

**说明**：

- **1 MiB**：传输只要几微秒到几十微秒，lat 占大头。Ring + LL 的 lat 最低，35.9 µs，选它。
- **25 MiB**：传输要两百多微秒，bw 占大头。Ring + Simple 的 bw 最高，247 µs，选它。Ring + LL128 只慢 1 µs，说明这个大小正好在两者换手的位置附近。
- 表没有变，变的只是 $$S$$。这次查表在 CPU 上做，只是几十次乘除。

> [!NOTE] 公式之外的三处修正
> - **Ring + Simple 的 plateau**：多机时消息稍大（每条 channel、每个 rank 分到 64 字节以上），实测比公式慢，源码把 lat 乘 1.4（A100、H100）。
> - **Tree 的中等消息**：实测比公式慢，源码有一张 24 项的系数表（`treeCorrectionFactor`），按消息大小给 Tree 的带宽打折。
> - **多机 Ring 的机器内每步**：至少取网络的软件开销，Intel CPU 是 1 µs，AMD 是 2 µs，Simple 再乘 3。
>
> 另外，一个 group 里放了几个操作时，Ring 的 lat 会按操作个数累加，Tree 等则摊薄。

### 2. 两种组合在哪里换手

什么大小该换协议，让两个时间相等就能解出来。LL 与 LL128：

$$
15.0 + \frac{S}{50100} = 40.6 + \frac{S}{126200} \quad\Rightarrow\quad S \approx 2.1\ \text{MB}
$$

同样算 LL128 与 Simple，约 24 MB。所以在 8 卡 A100 上，2.1 MB 以下用 LL，2.1 ～ 24 MB 用 LL128，再大用 Simple。

> [!NOTE] 换手点附近的 Tree
> 只看上面那张表，2.0 ～ 2.45 MB 之间 Tree + LL128 会比两种 Ring 都略快。算上前面说的 `treeCorrectionFactor`，这一段就没有了，LL 直接换成 LL128。

### 3. 这次用几条 channel

算法和协议定了，还要定这次用几条 channel。初始化准备了 24 条，小消息用不上这么多：

- **Simple**：每条 channel 至少分到 32 KB。1 MB ÷ 32 KB = 32，24 条全用；64 KB ÷ 32 KB = 2，只用 2 条。
- **LL**：每条至少 4 KB，Ring 再乘 rank 数。

原因是切得太细反而慢：每条 channel 每一步都要等一次对端，搬的数据再少，这个等待也省不掉（上篇[「channel 多了有什么代价」](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#4-channel-多了有什么代价)一节）。

### 4. 怎样干预选择

想改变选择，有两种办法。

**环境变量** `NCCL_ALGO`、`NCCL_PROTO` 限定候选。逗号分隔，`^` 表示排除，可以按操作分别指定：

```text title='NCCL_ALGO / NCCL_PROTO 的写法'
NCCL_ALGO=^NVLS,NVLSTree                     # 除这两种以外都可以
NCCL_PROTO="LL,Simple;allreduce:^LL"         # 默认 LL 和 Simple；all_reduce 不用 LL
```

指定了机器不支持的组合，NCCL 会报 `no algorithm/protocol available`。

**tuner 插件** 更细：可以按消息大小、机器数、rank 数分别指定。NCCL 自带一个示例（`plugins/tuner/example/`），读一个 CSV 文件，一行一条规则：

```text title='tuner 示例插件的配置（nccl_tuner.conf）'
# 操作, 最小字节, 最大字节, 算法, 协议, channel 数, 机器数, rank 数（-1 表示不限）
allreduce,1048577,4294967295,ring,ll128,-1,-1,-1
```

插件拿到的是 NCCL 已经估好的时间表，它可以改其中任何一格，也可以在初始化时改掉模型的常数，例如换成你实测的每步延迟；2.32.3 的接口（v6）还允许改每次搬的块大小。实测曲线和模型不一致时，应该用它修正那一段，而不是用环境变量把所有大小都固定成一种（[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)）。

## 三、四台机器上的选择

把公式代进开头的四台机器。为了看清主次，下面的手算不含 `treeCorrectionFactor`，它的影响单独说明。

### 1. 机器一：8 卡 H100，有 NVSwitch

每张卡的 NVLink 单向 371 GB/s，搜出 12 条 ring、每条 30。NVLS 可用，有 8 条 channel、每条 40。

| 组合 | lat（µs） | busBw（GB/s） | bw（GB/s） |
|---|---:|---|---:|
| Ring + LL | 15.0 | 141（LL 的总上限） | 80.6 |
| Ring + LL128 | 40.6 | $$360 \times 0.92 = 331$$ | 189.3 |
| Ring + Simple | 56.0 | $$12 \times 30 = 360$$ | 205.7 |
| **NVLS + Simple** | 25.0 | $$8 \times 40 \times 0.85 \times \tfrac{7}{8} \times 2 = 476$$ | **272.0** |

Table: 机器一各组合的延迟与带宽（模型值）

NVLS 的带宽最高，延迟也只有 25 µs，只有 Ring + LL 的 15 µs 比它低。两者的交点是 1.15 MB。**1.15 MB 以下用 Ring + LL，以上全部用 NVLS + Simple。**

### 2. 机器二：NVLink 直连，没有 NVSwitch

假设是 A100 这一代，卡与卡之间用 NVLink 直接相连，搜出 4 条 ring、每条 20。没有 NVSwitch，所以没有 NVLS；路径是 NVLink，所以 LL128 可用。

| 组合 | lat（µs） | busBw（GB/s） | bw（GB/s） |
|---|---:|---|---:|
| Ring + LL | 15.0 | $$80 \times 0.5 = 40$$ | 22.9 |
| **Ring + LL128** | 40.6 | $$80 \times 0.92 = 73.6$$ | **42.1** |
| Ring + Simple | 56.0 | $$4 \times 20 = 80$$ | 45.7 |

Table: 机器二各组合的延迟与带宽（模型值）

**1.3 MB 以下用 Ring + LL，1.3 ～ 8.2 MB 用 Ring + LL128，再大用 Ring + Simple。** 与机器一相比，少了 NVLS，三种协议就按消息大小依次接手。

如果有的两张卡要经另一张卡转一跳（`NVB`），延迟改查 PCIe 那一档，两个分界变成约 1.4 MB 和 21 MB。

### 3. 机器三：只有 PCIe

同样是 A100，卡与卡之间只有 PCIe，都在一组 PCIe switch 下，搜出 2 条 ring、每条 12。路径类型是 `PIX` 或 `PXB`，LL128 被禁用。

| 组合 | lat（µs） | busBw（GB/s） | bw（GB/s） |
|---|---:|---|---:|
| Ring + LL | $$6.6 + 14 \times 1.0 = 20.6$$ | $$24 \times 0.5 = 12$$ | 6.9 |
| Ring + Simple | $$8.4 + 14 \times 5.7 = 88.2$$ | $$2 \times 12 = 24$$ | 13.7 |
| Tree + LL | $$6.8 + 14 \times 1.0 = 20.8$$ | 5.8 | 2.9 |
| Tree + Simple | $$8.4 + 14 \times 4.0 = 64.4$$ | $$24 \times 0.92 = 22.1$$ | 11.0 |

Table: 机器三各组合的延迟与带宽（模型值）

**小消息用 Ring + LL，约 1 MB 以上用 Ring + Simple。** 按表里的数字，0.8 ～ 1.35 MB 之间 Tree + Simple 略快；算上 `treeCorrectionFactor` 对 Tree 的折扣，这一段就没有了，直接在 0.93 MB 处换手。

### 4. 机器四：32 台 × 8 卡 H100

每张卡配一张 400 Gb/s 网卡（单向 50 GB/s），一共 256 个 rank，CPU 是 Intel。搜出 8 条 ring、每条 45，正好一张网卡一条；NVLS 图也是 8 条。

先看延迟。Ring 要走 $$2 \times 255 = 510$$ 步，其中 62 步跨网络。Tree 只要走机器内 7 步、机器间 $$\log_2 32 = 5$$ 步，上下各一趟：

| 组合 | lat 的代入 | lat（µs） | bw（GB/s） |
|---|---|---:|---:|
| Ring + LL | $$6.6 + 448 \times 1 + 62 \times 2.7$$ | 622 | 10.2 |
| Ring + LL128 | $$14 + 448 \times 1.9 + 62 \times 4.0$$ | 1113 | 147.4 |
| Ring + Simple | $$8.4 + 448 \times 3.4 + 62 \times 14$$，大消息再 × 1.4 | 2400 / 3360 | 180.7 |
| **Tree + LL** | $$6.8 + 2 \times (7 \times 0.6 + 5 \times 5.0)$$ | **65.2** | 8.7 |
| **Tree + LL128** | $$14 + 2 \times (7 \times 1.25 + 5 \times 8.5)$$ | 116.5 | 98.6 |
| Tree + Simple | $$8.4 + 2 \times (7 \times 4.0 + 5 \times 14)$$ | 204.4 | 122.4 |
| **NVLSTree + Simple** | $$25 + 2 \times 5 \times 20.9$$ | 234 | **182.7** |

Table: 机器四各组合的延迟与带宽（模型值）

带宽的算法和前面相同，列出两个：

- Ring + Simple：$$8 \times 45 = 360$$，$$360 \times 256 / 510 = 180.7$$。
- NVLSTree：每条 channel 的机器内是 $$40 \times 0.85 \times \tfrac{7}{8} \times 2 = 59.5$$，出机器是 48，还有每条 channel 45.5 的上限，取最小的 45.5；$$45.5 \times 8 \times 256 / 510 = 182.7$$。

NVLSTree 的带宽和 Ring + Simple 几乎相同，延迟却只有它的十分之一。所以 **Ring 在任何大小上都不是最快的**。把七条 $$T(S)$$ 画出来，每个大小上最低的一条就是 NCCL 的选择：

![机器四（32 节点 × 8 卡）各算法 × 协议的预估时间 T(S) = lat + S / (1000 × bw)，最小值依次落在 Tree+LL、Tree+LL128、NVLSTree+Simple 上](/img/in-post/nccl-architecture-tuning-curves.svg)

**约 0.5 MB 以下用 Tree + LL，0.5 ～ 25 MB 用 Tree + LL128，再大用 NVLSTree + Simple。** 算上 `treeCorrectionFactor`，两个分界分别提前到 0.24 MB 和 20 MB。DDP 默认 25 MiB 一个的梯度桶，正好落在换手的位置附近。

如果没有 NVSwitch，或者用 `NCCL_NVLS_ENABLE=0` 关掉 NVLS，Tree 要一直用到约 400 MB；再往上，Ring 更高的带宽才补得回它多付的延迟。

### 5. 四台机器放在一起

| 机器 | 消息大小 | 选出的组合 | 赢在哪里 |
|---|---|---|---|
| 一：8 卡 H100 + NVSwitch | < 1.15 MB | Ring + LL | 延迟最低，15 µs |
| ^^ | > 1.15 MB | NVLS + Simple | 交换机累加，带宽 272 GB/s |
| 二：NVLink 直连 | < 1.3 MB | Ring + LL | 延迟最低 |
| ^^ | 1.3 ～ 8.2 MB | Ring + LL128 | 延迟比 Simple 少 15 µs，带宽只差 8% |
| ^^ | > 8.2 MB | Ring + Simple | 带宽最高 |
| 三：纯 PCIe | < 约 1 MB | Ring + LL | 延迟最低 |
| ^^ | > 约 1 MB | Ring + Simple | LL128 不能用，只剩 Simple |
| 四：32 台 × 8 卡 | < 0.5 MB | Tree + LL | 步数少，65 µs |
| ^^ | 0.5 ～ 25 MB | Tree + LL128 | 延迟仍低，带宽是 LL 的 11 倍 |
| ^^ | > 25 MB | NVLSTree + Simple | 带宽最高，延迟 234 µs |

Table: 四台机器上按消息大小选出的组合（简化模型，非实测）

公式只有一个，结果不同是因为输入不同：

- **有没有 NVSwitch**，决定有没有 NVLS。机器一有，机器二、三没有。
- **机器内是不是 NVLink**，决定有没有 LL128。机器三没有。
- **有几台机器**，决定步数。机器四上 Ring 的 510 步把它排除了。

> [!NOTE] 模型和实测差多少
> NVIDIA 随源码公布了 2.31.2 的实测（`docs/perf/v2.31.2-1.md`）：8 卡 H100、8 GB 消息，all_reduce 的总线带宽是 483 GB/s。模型给机器一的 NVLS 算出 476 GB/s，很接近。中小消息的差距通常更大，要在自己的机器上用 nccl-tests 测。

### 6. 强行 Ring 的代价

有人把 `NCCL_ALGO=Ring` 当作求稳的开关，例如为了绕开 NVLS、CollNet 的兼容问题，或者想让浮点数累加的顺序固定下来。它的代价可以直接从上面的表里算出来：

| 机器 | 消息 | 自动选择 | 强行 Ring | 慢多少 |
|---|---|---|---|---:|
| 一：8 卡 H100 | 64 KB | Ring + LL | 相同 | 没有 |
| ^^ | 25 MiB | NVLS，121 µs | Ring + LL128，179 µs | 1.48 倍 |
| ^^ | 1 GiB | NVLS，3973 µs | Ring + Simple，5276 µs | 1.33 倍 |
| 四：32 台 | 64 KB | Tree + LL，73 µs | Ring + LL，628 µs | 8.6 倍 |
| ^^ | 25 MiB | NVLSTree，377 µs | Ring + LL128，1291 µs | 3.4 倍 |
| ^^ | 1 GiB | NVLSTree，6.1 ms | Ring + LL128，8.4 ms | 1.37 倍 |

Table: 强行 `NCCL_ALGO=Ring` 相对自动选择的代价（模型值）

两台机器损失的东西不同：

- **单机 NVSwitch** 损失带宽：放弃了交换机累加，每张卡要多发一半以上的数据。
- **多机** 损失延迟：510 步对 24 步。消息越小，延迟占比越大，慢得越多。

机器二、三本来就选 Ring，设不设都一样。同样的道理，`NCCL_PROTO=Simple` 放弃的是小消息的延迟，`NCCL_PROTO=LL` 放弃的是一半以上的带宽。

## 四、入队与切分：从 ncclAllReduce 到一个 kernel

### 1. ncclAllReduce 只是入队

调用 `ncclAllReduce` 时，GPU 还没有开始搬数据。这个函数检查参数，把一个任务放进队列；到了一个 **group** 结束时，NCCL 才把队列里的任务一起变成 kernel 启动。

group 是 `ncclGroupStart()` 和 `ncclGroupEnd()` 之间的一段。没有写 group 时，每次调用自成一个 group，效果就是入队之后立刻启动：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：隐式 group 与显式 group：嵌套深度回到 0 的那一刻才启动 kernel，之前的调用都只是入队
flowchart LR
  subgraph I["单独调用：隐式 group"]
    direction TB
    I1["<b>ncclAllReduce</b><br/>group 深度 0 → 1"]
    I2["<b>taskAppend</b><br/>任务进队列"]
    I3["<b>隐式 group 结束</b><br/>深度 1 → 0：立刻启动"]
    I1 --> I2 --> I3
  end
  subgraph E["显式 group：两个 all_reduce"]
    direction TB
    E0["<b>ncclGroupStart</b><br/>深度 0 → 1"]
    E1["<b>ncclAllReduce(A)</b><br/>深度 1 → 2 → 1，只入队"]
    E2["<b>ncclAllReduce(B)</b><br/>深度 1 → 2 → 1，只入队"]
    E3["<b>ncclGroupEnd</b><br/>深度 1 → 0：A、B 一起启动"]
    E0 --> E1 --> E2 --> E3
  end
  I ~~~ E
  classDef go fill:#e8f5e9,stroke:#2e7d32;
  class I3,E3 go;
```

启动之前，NCCL 在 CPU 上做三件事：

1. 按消息大小查表，选出算法和协议（第二章）。
2. 把数据切给各条 channel（下一节）。
3. 跨机的 channel，各写一张工作单交给 proxy 线程，说明一共有多少步、每步多大（第七章）。

第一次用到某种算法时，中间还要先建好它的连接。

然后启动 kernel，函数返回。kernel 被放进用户给的 CUDA stream 里排队，`ncclAllReduce` 返回时通信可能还没开始。

### 2. 1 MB 的三层切分

设消息大小为 $$S$$，channel 数为 $$C$$，rank 数为 $$n$$。ring 算法要求每条 channel 的数据再按 rank 数切成 $$n$$ 块，一步搬一块：

$$
\text{一条 channel 的数据} = \frac{S}{C}, \qquad \text{一步搬的一块} = \frac{S}{C \times n}
$$

代入 1 MB 的例子：一条 channel 分到 $$1\ \text{MiB} / 8 = 128\ \text{KiB}$$，一步搬 $$128\ \text{KiB} / 8 = 16\ \text{KiB}$$。

![1 MiB 数据的三层切分：按 channel 切成 128 KiB，按 rank 切成 16 KiB，一步写进对端的一个 slot](/img/in-post/nccl-architecture-data-split.svg)

图里的橙色从上跟到下：channel 0 分到的 128 KiB，其中的块 1，写进对端 buffer 的一个 slot。slot 是 buffer 里的一格，一块 Simple buffer 有 8 个（上篇[「一块 buffer 分成 8 个 slot」](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#3-一块-buffer-分成-8-个-slot)一节）。

8 条 channel 各走各的环，中间没有任何同步。其中一条慢了，另外几条照常往前走；全部走完，这次 all_reduce 才算完成。

> [!NOTE] 数据很大时，一块装不进一个 slot
> 上面的式子有上限。Ring + Simple 的一块（源码叫 chunk）最多占 4 个 slot，也就是 2 MiB。一条 channel 的数据超过 $$2\ \text{MiB} \times n$$ 时，kernel 把整个 ring 流程重复几轮，每轮搬 $$2\ \text{MiB} \times n$$。计算在 `src/enqueue/enqueue.cc` 的 `calcCollChunking`。

### 3. 一个 kernel，8 个 block

一次启动只有一个 kernel，block 数等于用到的 channel 数：

```cpp title='ncclLaunchKernel：一条 channel 一个 block（src/enqueue/enqueue.cc，节选）'
int nChannels = countOneBits(plan->channelMask);          // 这次用到几条 channel
dim3 grid  = {(unsigned)nChannels, 1, 1};                 // 就有几个 block
dim3 block = {(unsigned)plan->threadPerBlock, 1, 1};      // 每个 block 几百个线程
```

本篇的例子有 8 个 block。block 0 从显存里取出 channel 0 的信息（prev、next、连接），之后只管 channel 0 那 128 KiB。这些信息一开始就拷进 shared memory（SM 上的片上存储），之后反复读它不用走显存。

### 4. 从任务队列到 kernel 参数

一个 group 里有好几个操作时，它们可以合进同一个 kernel，省掉多次启动。下图的 group 里有两个 all_reduce：A 是 1 MB，用 8 条 channel；B 是 8 KB，只用 2 条：

![一个 group 里两个 all_reduce 合成一个 kernel，grid = 8：work batch 0 里 8 个 block 各处理 A 的 1/8，work batch 1 只有 block 0、1 各处理 B 的 1/2，其余 block 在 batch 0 后结束](/img/in-post/nccl-architecture-group-kernel.svg)

1. batch 0：8 个 block 各搬 A 的 1/8。
2. batch 1：block 0 和 1 接着各搬 B 的一半，其余 6 个 block 已经结束。

block 怎么知道自己有几批工作、每批搬哪一段？答案在 kernel 的参数里。这两个 all_reduce 从入队到变成 kernel 参数，内存里依次是这样三份东西：

![从任务队列到 kernel 参数：collTaskQueue 链表，ncclKernelPlan，kernelArgs 里的 ncclDevWorkBatch 数组和两份 ncclDevWorkColl](/img/in-post/nccl-architecture-task-to-kernel.svg)

**说明**：

- **① 任务链表**：两次 `ncclAllReduce` 各留下一个 `ncclTaskColl`，记着用户的 buffer 和个数。查表的结果也填回这里。
- **② 一次启动的内容**：`channelMask` 是用到哪些 channel，一位代表一条；1 的个数就是 block 数。跨机的 channel 另写一份 `ncclProxyOp`，稍后交给 proxy。
- **③ 传给 kernel 的参数**：
  - `ncclDevWorkBatch` 数组的前 8 项，正好是 8 个 block 各自的第一批，block $$i$$ 直接读第 $$i$$ 项，不用查找。
  - `nextJump` 指出下一批在后面第几项。block 0 做完第 0 项，跳 8 项到第 8 项，就是 B 的那一份；block 2 的 `nextJump` 是 0，做完就结束。
  - `ncclDevWorkColl` 说明一个操作怎样切：从哪条 channel 到哪条 channel，每条多少个数。同一个操作的所有 block 共用一份，各自按 channel 号算出自己那一段。

> [!NOTE] group 的三个作用
> - **合并**：操作和数据类型相同、大小相差不到 4 倍的任务合在一起选算法，放进同一次 kernel 启动。DDP 把几个梯度桶放进一个 group，省的就是启动次数。一次装不下时，才分几次启动。
> - **估时间时打折**：Tree 等算法把几个操作的延迟摊在一起算，Ring 仍按个数累加。
> - **同时启动**：一个进程管几张 GPU 时，各个 communicator 的 kernel 一起启动，不会互相等。

在 profiler 里，这个 kernel 的名字形如 `ncclDevKernel_AllReduce_Sum_f32_RING_SIMPLE`，从名字就能看出操作、数据类型、算法和协议。

## 五、kernel：GPU 怎样执行一步 ring

### 1. 一步 ring：收、累加、发

现在看 block 0 里真正搬数据的一步。为了看清数值，把一块缩小成 4 个数。rank 0 的这一块是 `1 2 3 4`，rank 1 自己的是 `10 20 30 40`：

![rank 1 执行 ring 的一步：等 tail，读接收 slot 与自己的数据相加，写进 rank 2 的 slot，推 rank 2 的 tail，再推 rank 0 的 head](/img/in-post/nccl-architecture-one-step.svg)

1. **等**：rank 1 反复读自己显存里的 `tail`，直到 rank 0 把它推到 1，说明 `1 2 3 4` 已经写好。它还要等 rank 2 有空闲的 slot。
2. **读、加、写**：从接收 slot 读一个数，加上自己的，写进 rank 2 的 slot。这三个动作是同时流水进行的，不会先把整块读完再加。`11 22 33 44` 直接落在 rank 2 的显存里。
3. **通知**：做一次屏障，再把 rank 2 的 `tail` 加 1。
4. **归还**：把 rank 0 那边的 `head` 加 1，告诉它这个 slot 可以再写。

在源码（`src/device/prims_simple.h`）里，第 1 步叫 `waitPeer`，第 2 步叫 `reduceCopy`，第 3、4 步叫 `postPeer`。GPU 上所有的等待都是自旋：对端不推计数器，kernel 就一直转下去。

> [!NOTE] 能省掉中转 buffer 的情况
> 如果用户的 buffer 事先注册过，或者两个 rank 在同一个进程里，发送方可以直接写进对端的用户 buffer，不经过 slot，少一次拷贝。源码里函数名带 `direct` 前缀，指的就是有这种可能。

### 2. 14 步拼成一次 all_reduce

ring all_reduce 一共 $$2(n-1) = 14$$ 步：前 7 步边传边加（reduce-scatter），后 7 步把加好的块传一圈（all-gather）。推导见[《集合通信原语与代价模型》的「ring all_reduce 的推导」](/collective-communication-primitives-and-cost-model.html#五ring-all_reduce-的推导)一章。kernel 里的代码和推导一一对应：

```cpp title='runRing 的主体（src/device/all_reduce.h，省略偏移计算）'
prims.directSend(...);                                    // ① 把自己的一块发给 next
for (int j = 2; j < nranks; ++j)
  prims.directRecvReduceDirectSend(...);                  // ② 收、加、发
prims.directRecvReduceCopyDirectSend(..., /*postOp=*/true); // ③ 收、加，得到最终结果，存下来并发出
for (int j = 1; j < nranks - 1; ++j)
  prims.directRecvCopyDirectSend(...);                    // ④ 收到别人加好的块，存下来并转发
prims.directRecv(...);                                    // ⑤ 收最后一块，存下来
```

把 $$n = 8$$ 代进去，数一数每个 rank 发了几次：

| 代码 | 执行次数 | 收 | 加 | 发 | 存进结果 |
|---|---:|:---:|:---:|:---:|:---:|
| ① | 1 | | | ✓ | |
| ② | 6 | ✓ | ✓ | ✓ | |
| ③ | 1 | ✓ | ✓ | ✓ | ✓ |
| ④ | 6 | ✓ | | ✓ | ✓ |
| ⑤ | 1 | ✓ | | | ✓ |

Table: 8 个 rank 时 `runRing` 各段的执行次数与动作

发：$$1 + 6 + 1 + 6 = 14$$ 次；收：$$6 + 1 + 6 + 1 = 14$$ 次；存进结果：$$1 + 6 + 1 = 8$$ 块，正好是这条 channel 的 128 KiB。每次发 16 KiB，一条 channel 发出 224 KiB，8 条一共 1.75 MiB，等于 $$\frac{2(n-1)}{n} S$$。

上一节图里的那一步是 ②。换成 Tree 算法，动作还是收、加、发，只是「从谁收、发给谁」换成树上的父子：先从最多 3 个子节点收、加，发给父节点；根得到结果后，再沿树往下发。一个 block 的线程分成两半，一半管向上，一半管向下，两个方向同时进行。

### 3. send 和 recv 要放进同一个 group

all_reduce 里每个 rank 同时在收和发，一个 kernel 就做完了。点对点的 `ncclSend` 和 `ncclRecv` 不同，它们是两次调用，不注意就会死锁。

rank A 和 rank B 要交换数据，都先调 `ncclSend`、再调 `ncclRecv`：

- **不写 group**：两边各自先启动一个只管 send 的 kernel。数据量超过 buffer 时，send kernel 要等对方来读，而对方的 recv kernel 排在同一条 stream 里、自己的 send kernel 后面。两边都等不到。
- **写在同一个 group 里**：NCCL 把 send 和 recv 排进同一个 kernel 的不同 channel，同时进行，没有先后。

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

PyTorch 的 `batch_isend_irecv` 做的就是把一批 send 和 recv 包进一个 group。跟多个 rank 互相收发时，NCCL 按一张固定的轮次表安排：每一轮跟一个 rank 互发互收，所有 rank 用同一张表，所以不会互相等。

> [!NOTE] Java 经验参照：参与方必须一致的栅栏
> 用过 `CyclicBarrier(4)` 的人踩过同一个坑：有一方没来 `await`，其余线程就一起挂住，从栈里看不出谁错了。集合通信是同一种约束，而且更严：每个 rank 都要调用，数据个数和类型要相同，调用的先后次序也要一致。不同之处在于，`CyclicBarrier` 的参与方数写在构造函数里，一眼能看到；NCCL 的参与方是分布在几十台机器上的调用序列，只能靠日志里的 `opCount`（第几次调用，`NCCL_DEBUG_SUBSYS=COLL` 时打印）来对齐。个数或类型对不上时，NCCL 文档说后果是未定义的，可能卡住、崩溃，也可能得到错误的数据。

## 六、三种协议：对端怎样知道数据到了

### 1. 难处：数据和通知可能不按顺序到

rank 1 把 16 KiB 写进 rank 2 的 slot，再把 `tail` 加 1。rank 2 一直在看 `tail`，看到它变了就去读 slot。

问题出在顺序上。这两次写由 rank 1 发出，在 rank 2 那边却不一定按这个顺序生效：写要经过缓存、NVLink，后发的可能先到。如果 `tail` 先到，rank 2 就会读到还没写完的 slot，得到错误的结果，而且不会报错。

三种**协议**就是保证「看到通知时，数据一定已经在了」的三种办法。

### 2. Simple：写完一整块，再加计数器

- **怎样知道数据到了**：发送方写完整块数据，执行一次**内存屏障**（fence），等前面所有的写都对外可见，再把 `tail` 加 1。
- **代价**：屏障要等，在 NVLink 上是微秒级，所以三种协议里 Simple 每步延迟最高。
- **什么时候用**：大消息。一次屏障管 512 KiB，分摊下来几乎不占时间，buffer 里放的也全是数据。

### 3. LL：每 8 字节数据自带一个标记

LL 是 Low Latency 的缩写。它把标记和数据放在一起写：

- **怎样知道数据到了**：GPU 的一次 16 字节写是**原子**的，要么全部生效，要么都没生效。LL 每次写 16 字节，8 字节放数据，8 字节放标记（flag）。接收方反复读这 16 字节，标记对了，同一行的数据就一定也到了。
- **代价**：一半的字节是标记，带宽效率只有 50%。
- **什么时候用**：小消息。不需要屏障，每步延迟最低。

标记的值是 step 的编号，每一步都不同，所以接收方不会把上一轮留下的旧数据当成新数据，也不用清零。

源码里，一行就是一个 16 字节的结构，写和读各是一条指令：

{% raw %}
```cpp title="LL 的一行、一次写、一次读（src/include/device.h、src/device/prims_ll.h，节选）"
union ncclLLFifoLine {
  struct { uint32_t data1; uint32_t flag1; uint32_t data2; uint32_t flag2; };  // 8 字节数据 + 8 字节标记
  int4 i4;
};
// 写：一条 16 字节的 store，数据和标记一起生效
asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
             :: "l"(&dst->i4), "r"((uint32_t)val), "r"(flag), "r"((uint32_t)(val >> 32)), "r"(flag) : "memory");
// 读：反复读这 16 字节，直到两个标记都对
do {
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(data1), "=r"(flag1), "=r"(data2), "=r"(flag2) : "l"(&src->i4) : "memory");
} while ((flag1 != flag) || (flag2 != flag));
```
{% endraw %}

LL 没有用 `tail`，但发送方仍然要看 `head`：没被读走的 slot 不能覆盖，这一条对三种协议都成立。

### 4. LL128：每 128 字节只留一个标记

LL128 沿用 LL 的思路，把一行从 16 字节放大到 128 字节：

- **怎样知道数据到了**：一行 128 字节，前 120 字节放数据，最后 8 字节放标记。接收方只看标记。
- **代价**：它依赖一个硬件保证，即 128 字节的写整体、按顺序生效。NVLink 给这个保证，PCIe 不给。所以两张卡之间没有 NVLink 时不能用 LL128。
- **什么时候用**：NVLink 机器上的中等消息。带宽效率 $$120 / 128 \approx 94\%$$，延迟介于另外两种之间。

一行 128 字节由 8 个线程合写，每个线程 16 字节，标记由第 8 个线程写在末尾。

LL 和 LL128 一行里的字节是这样排的：

![LL 与 LL128 的 line 布局：LL 一行 16 B 依次是 data1、flag1、data2、flag2，数据占 50%；LL128 一行 128 B 由一个 warp 里 8 个线程各 16 B 拼成，120 B 数据加末尾 8 B 的 flag，占 93.75%](/img/in-post/nccl-architecture-ll-lines.svg)

> [!NOTE] LL 的一行为什么拆成 data1、flag1、data2、flag2
> 数据要经过网络时，16 字节不一定整体到达，但网络能保证 8 字节是整体到达的。LL 把一行分成两半，每半 4 字节数据后面跟 4 字节标记。两个标记都对，两半的数据就都到了。

### 5. 同一份数据在三种协议下的摆法

把同一份 120 字节的数据（15 个 8 字节的数）分别按三种协议写进 buffer，占的地方差别很大：

![同一份 120 B 数据在三种协议下的摆法：Simple 占 120 B 另加计数器，LL 占 240 B，LL128 占 128 B](/img/in-post/nccl-architecture-protocol-cells.svg)

| 协议 | 占用 buffer | 带宽效率 | 怎样保证先有数据后有通知 | 每步延迟（NVLink、Ring） | 适合 |
|---|---:|---:|---|---:|---|
| LL | 240 B | 50% | 16 字节的写是原子的 | 0.6 µs | 小消息 |
| LL128 | 128 B | 约 94% | NVLink 上 128 字节整体按序生效 | 1.9 µs | 中等消息，只在 NVLink 上 |
| Simple | 120 B | 接近 100% | 写完整块后做一次屏障 | 3.4 µs | 大消息 |

Table: 三种协议的占用、效率与延迟（每步延迟是 NCCL 调优模型的常数，非实测）

拿 1 MB 的例子看这两本账。一步搬 16 KiB，按一条 channel 20 GB/s 算，搬数据本身只要 $$16384 / 20000 \approx 0.8\ \text{µs}$$，而 Simple 每步的固定延迟是 3.4 µs。时间主要花在等通知上，不在搬数据上。所以真实的 NCCL 在这个大小往往选 LL：每步固定延迟只有 0.6 µs，多占一倍带宽也值得。多大的消息该换协议，就是第二章算出来的那几个分界。

> [!NOTE] LL128 跨机时多做的事
> 数据要过网时，写进 buffer 的数据由 CPU 上的 proxy 线程发走（第七章）。proxy 要知道一个 slot 什么时候写满，所以 kernel 在每个 slot 写完后也要做一次屏障，再推 `tail`。同时，GPU 到网卡的路不能经过 CPU，否则写的顺序没有保证。

## 七、proxy：跨机时谁来操作网卡

### 1. 为什么需要一个 CPU 线程

channel 0 走到 rank 3 → rank 4，对端在另一台机器上，kernel 没法直接写它的显存，要请网卡代劳。

让网卡干活，要把一个「发送这段内存」的请求放进网卡的队列（queue pair，QP），再写一下网卡的寄存器，告诉它有新请求（这个动作叫 doorbell）。在常规的集合通信里，这些步骤由 CPU 上的网络库完成，GPU 上的 kernel 调不了（[《RDMA 与 GPUDirect》的「Work Request、Completion Queue 与轮询」](/rdma-and-gpudirect.html#1-work-requestcompletion-queue-与轮询)一节）。

所以 NCCL 为每个 communicator 起一个 CPU 线程，专门替 GPU 操作网卡，叫 **proxy 线程**。两边的分工是：

- **GPU 上的 kernel**：照旧收、加、写，只是写的地方换成本机的一块发送 buffer。
- **proxy 线程**：看到一个 slot 写满了，就让网卡把它发走。

数据本身不经过 CPU。开了 GPUDirect RDMA 时，发送 buffer 就在显存里，网卡直接读显存。

> [!NOTE] GPU 自己操作网卡
> 新的网卡和驱动已经允许 GPU 直接写 doorbell，NCCL 里对应的部分叫 GIN（`src/gin/`）。DeepEP 用的就是这类办法，见[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)。本篇讲的 all_reduce 仍然走 proxy。

### 2. 跨机连接的两端

rank 3 → rank 4 跨机器。GPU 没法直接写另一台机器的显存，所以两台机器上各有一套 buffer 和计数器，中间由网卡搬：

![跨机连接的两端各有哪些内存：buffer 在显存，head、tail、connFifo 在主机内存](/img/in-post/nccl-architecture-net-connection.svg)

图里的数字沿用上篇讲 slot 时的那一组：rank 3 已经写了 5 个 slot（`tail = 5`），网卡已经发完 2 个（`head = 2`）。

**说明**：

- **buffer 在显存**：开了 GDR，网卡直接读 rank 3 的显存、写 rank 4 的显存。没有 GDR 时，两边的 buffer 都放在主机内存，要多两次拷贝。
- **LL 是例外**：发送端的 LL buffer 始终在主机内存。proxy 要逐行检查标记才知道数据写完没有，CPU 读主机内存比读显存快得多。
- **`head`、`tail` 在主机内存**：机器内那一跳，这两个计数器由两张卡互相看；这里由 GPU 和本机的 proxy 线程互相看，放在两边都读得到的主机内存里。装了 GDRCopy 时，由 proxy 推的那个计数器改放在显存，GPU 读起来更近。
- **`connFifo[8]`**：每个 slot 一项。GPU 写完一个 slot，在这里填上字节数，proxy 才知道要发多长；发完后改回 −1，表示这一项空了。
- **两台机器的计数器各管各的**：机器 A 的 `tail` 到了 5，机器 B 的 `tail` 才到 2，差的 3 个还没过网。

### 3. 一个 slot 怎样过网

发送端和接收端各有一个 proxy，kernel 与 proxy 之间只靠上一节的 `head`、`tail` 互相通知。跟着 rank 3 写好的一个 slot，看它怎样到达 rank 4：

```mermaid
%% 图：一个 slot 从 rank 3 的 kernel 写入到 rank 4 的 kernel 读走，GPU 与 proxy 之间只靠 head / tail 同步
sequenceDiagram
  participant GK as rank 3 的 kernel
  participant SP as 机器 A 的 proxy
  participant NET as 网卡 / 网络
  participant RP as 机器 B 的 proxy
  participant RK as rank 4 的 kernel
  RP->>NET: irecv：先告诉网卡收到的数据放哪个 slot
  GK->>GK: 收、加，写进发送 slot
  GK->>SP: 在 connFifo 里填字节数，tail 加 1
  SP->>NET: 看到 tail 前进，isend 这个 slot
  NET->>NET: RDMA write，直接落进 rank 4 的显存
  loop 每一轮
    SP->>NET: test：发完了吗
  end
  NET-->>SP: 发送完成
  SP->>GK: 推 head：这个 slot 可以再写
  NET-->>RP: 接收完成
  RP->>RK: tail 加 1：数据可读
  RK->>RK: 看到 tail 前进，读 slot、加、继续往后发
  RK->>RP: head 加 1：这个 slot 可以再收
```

和机器内的一跳比，多了两次 GPU 与 CPU 之间的通知、一次网络往返。NCCL 的调优模型里，Simple 在 NVLink 上每步 3.4 µs，跨网络每步 14 µs。

> [!NOTE] 接收完成后的 flush
> 网卡报告「收完了」时，数据可能还在 PCIe 的路上，没有真正进显存。需要时，接收端的 proxy 会让网卡再读一次显存，把前面的写都逼到位，然后才推 `tail`。源码里叫 `iflush`。

### 4. 工作单怎样交给 proxy

proxy 是另一个线程，它怎么知道有活要干？启动 kernel 的主线程把第四章那些 `ncclProxyOp` 放进一块共享内存；proxy 线程取走，挂到自己的一条链表上，然后一遍遍地推进：

![proxy 的工作单怎样变成活跃列表：共享内存里的 ops 用下标串成链，取下来后成为 active 链表上的 ncclProxyArgs](/img/in-post/nccl-architecture-proxy-lists.svg)

图里是连续两次 all_reduce，rank 3 有两条 channel 要跨机，这里画了前三份工作单。

**说明**：

- **共享内存里的链**：`ops[]` 是一个固定大小的数组，`nextOps` 是第一份的下标，每份的 `next` 是下一份的下标，−1 表示到头。用下标而不用指针，是因为 PXN 时工作单由另一个进程投进来，同一块共享内存在两个进程里的地址不同。
- **`opCount`** 是第几次操作。集合操作用偶数（最低一位留给点对点收发作标记），所以相邻两次是 0 和 2。
- **`next` 连不同的连接**：channel 0 和 channel 4 是两条连接，互不相干，proxy 每一轮都推一遍。
- **`nextPeer` 连同一条连接上的下一次操作**：两次 all_reduce 用的是同一条连接、同一组 slot，第二次必须等第一次全部发完才能开始。

proxy 线程的主循环就是在维护这张图：

```cpp title='proxy 线程的主循环（src/proxy.cc，节选）'
do {
  int idle = 1;
  progressOps(proxyState, state, state->active, &idle);   // 对每份工作推一遍三个游标
  if (idle || !state->active || (++proxyOpAppendCounter == ncclParamProgressAppendOpFreq())) {
    ncclProxyGetPostedOps(proxyState, &added);            // 取新的工作单
    if (added == 0) sched_yield();                        // 没有新工作就让出 CPU
  }
} while (/* 没有要求停止，也没有 abort */);
```

除了这个推进线程，每个 communicator 还有一个服务线程（`ncclProxyService`），负责建连接这类控制消息。

### 5. proxy 的三个游标

每份 `ncclProxyArgs` 里最重要的是三个游标。proxy 不会发一个 slot 就停下来等，它同时盯着 8 个 slot，用游标记住各自走到哪里：

- **posted**：允许 GPU 写到第几步。
- **transmitted**：已经交给网卡到第几步。
- **done**：网卡已经发完到第几步。

三个游标依次追赶：$$\text{done} \le \text{transmitted} \le \text{posted}$$，而且 $$\text{posted} - \text{done} \le 8$$，因为一共只有 8 个 slot。下图是某一刻的快照：

![发送侧一条 channel 的 posted、transmitted、done 与 8 个 slot 的快照](/img/in-post/nccl-architecture-proxy-cursors.svg)

**说明**：

- 蓝色（step 2 ～ 4）：已交给网卡，等它发完。
- 橙色（step 5、6）：GPU 写完了，等 proxy 交给网卡。
- 绿色（step 7 ～ 9）：归 GPU 写，其中 step 7 正在写。
- `posted − done = 8`，窗口已经用满。网卡发完 step 2，`done` 前进到 3，slot 2 才能重新交给 GPU。
- 三个游标只有 proxy 自己看。GPU 能看到的仍然只有 `head`、`tail` 和 `connFifo`。`base` 是这次操作开始之前这条连接已经用掉的步数，本例是 16，所以 `head = 16 + 2 = 18`。

proxy 每一轮循环，依次推这三个游标：

1. 有空闲的 slot，就推 `posted`。
2. 看 `tail` 和 `connFifo`，GPU 写完了一个 slot，就调 `isend` 交给网卡，推 `transmitted`。
3. 调 `test` 问网卡，发完了就推 `done`，并把新的 `head` 写给 GPU。

{% include anim.html name="nccl-architecture-proxy-steps" title="发送侧 posted、transmitted、done 三个游标的逐步演示（Tree + Simple，步数缩小为 10）" %}

接收侧的 proxy 对称：先把空的 slot 交给网卡去收，收完推 `tail` 让 GPU 读，GPU 读完推 `head`，slot 又可以拿去收。

> [!NOTE] 几种例外
> - LL 协议下 proxy 不看 `tail`，直接逐行检查标记；LL128 的 buffer 在主机内存时也要逐行检查。
> - `ncclSend` / `ncclRecv` 默认让多条连接共用一块 buffer，`head` 在第 1 步推 `posted` 时就写。
> - 计数器默认在主机内存，GPU 要跨 PCIe 去读。装了 GDRCopy 时，CPU 可以直接写显存里的计数器，省掉这一趟（[《RDMA 与 GPUDirect》的「GDRCopy 与 GPUDirect 家族」](/rdma-and-gpudirect.html#九gdrcopy-与-gpudirect-家族)一章）。

### 6. proxy 出问题时的表现

一次跨机通信里，kernel 等 proxy，proxy 等网卡，网卡等对端。任何一环停下，前面的都跟着等。对应到现象上：

- **抖动、带宽掉一截**：proxy 是一个 CPU 线程，要为这个 communicator 的所有 channel 轮询。CPU 核被别的进程抢走，它就推得慢。日志 `[Proxy Progress] Device 0 CPU core 12` 告诉你它在哪个核上，`NCCL_PROXY_CPUSET` 可以指定。
- **kernel 永远不结束**：网络断了、对端进程退出了，`head` 和 `tail` 就再也不动。GPU 上的 kernel 只会自旋，profiler 里看到的是一条没有尽头的 `ncclDevKernel_*`。
- **怎样让它停下**：`ncclCommAbort` 会置一个 abort 标志，kernel 自旋时会顺带检查它，看到就退出。

要弄清停在哪一环，可以用 `NCCL_PROXY_DUMP_SIGNAL` 指定一个信号，发给进程后 NCCL 会打印每个操作的三个游标：`transmitted` 停住，是 GPU 没写完；`done` 停住，是网卡没发完。系统的排查方法见[《通信调优与排障（下）》的「为什么会一直等，有哪几类」](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#三为什么会一直等有哪几类)一章。

## 八、读执行日志

### 1. 连接行与选择行

接着看上篇那份日志：两台 8 卡 A100，每张卡一张 200 Gb/s 网卡。`Init COMPLETE` 之后，第一次 all_reduce 会补建连接，每次选择也会打一行（`NCCL_DEBUG_SUBSYS` 要包含 `TUNING`）：

```text title='两机 16 卡 A100 的执行日志（示意，省略行首）'
Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM/read
Channel 00/0 : 15[7] -> 0[0] [receive] via NET/IB/0/GDRDMA
Connected all rings, use ring PXN 0 GDR 1
AllReduce: 65536 Bytes -> Algo Tree proto LL channel{Lo..Hi}={0..15} cgaClusterSize 0
AllReduce: 26214400 Bytes -> Algo Ring proto LL128 channel{Lo..Hi}={0..15} cgaClusterSize 0
AllReduce: 1073741824 Bytes -> Algo Ring proto Simple channel{Lo..Hi}={0..15} cgaClusterSize 0
```

**说明**：

- **连接**：机器内是 P2P，A100 上由接收方来读（`/read`）；跨机带 `/GDRDMA`，说明 GDR 生效。各种写法的含义见上篇[「三种 transport」](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#1-三种-transport)一节。
- **选择**：64 KB 用 Tree + LL，25 MiB 用 Ring + LL128，1 GiB 用 Ring + Simple。只有两台机器时，Ring 跨网络只有 2 步，延迟不算高，所以大消息仍用 Ring。

性能不对时该按什么顺序查这些行，见[《通信调优与排障（上）》的判别树](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#八慢的判别树)一章。

### 2. 用脚本检查选择是否符合调优表

日志里既有调优表，又有每次的选择，可以让脚本核对：按表算出来最快的组合，和实际选的是不是同一个。不一致，就说明有环境变量或 tuner 插件在起作用（或者正好落在公式之外的修正上）。

<details markdown="1"><summary>nccl_log_reader.py（点开看全文）</summary>

```python title='nccl_log_reader.py'
#!/usr/bin/env python3
"""读 NCCL_DEBUG=INFO 日志（INIT,GRAPH,TUNING），核对每次选择是不是调优表里最快的。"""
import re, sys

PREFIX   = re.compile(r'^\S+:\d+:\d+ \[\d+\] NCCL INFO ')
COMM     = re.compile(r'comm \S+ rank \d+ nRanks (\d+) nNodes (\d+)')
GRAPH    = re.compile(r'Pattern (\d+), crossNic \d+, nChannels (\d+), bw ([\d.]+)/([\d.]+), type (\w+)/(\w+)')
CONN     = re.compile(r'Channel \d+(?:/\d+)? : \d+\[\d+\] -> \d+\[\d+\](?: \[\w+\])? via (\S+)')
ALGOS    = re.compile(r'\s*Algorithm\s*\|(.*)')
ROW      = re.compile(r'\s*AllReduce \|(.*)')
CELL     = re.compile(r'(-?[\d.]+)/\s*(-?[\d.]+)')
DECISION = re.compile(r'AllReduce: (\d+) Bytes -> Algo (\w+) proto (\w+) channel\{Lo\.\.Hi\}=\{(\d+)\.\.(\d+)\}')
PROTOS   = ['LL', 'LL128', 'Simple']

table, algos, seen = {}, [], {}
for raw in open(sys.argv[1], errors='replace'):
    msg = PREFIX.sub('', raw.rstrip('\n'))
    if m := COMM.match(msg):
        print(f'{m[1]} 个 rank，{m[2]} 台机器')
    elif (m := GRAPH.match(msg)) and m[1] == '4':
        print(f'ring：{m[2]} 条，每条 {float(m[3]):g}/{float(m[4]):g} GB/s，路径 {m[5]}/{m[6]}')
    elif m := CONN.match(msg):
        seen[m[1]] = seen.get(m[1], 0) + 1
    elif m := ALGOS.match(msg):
        algos = m[1].replace('|', ' ').split()              # 表按三种算法一块打印
    elif m := ROW.match(msg):
        for i, (lat, bw) in enumerate(CELL.findall(m[1])):  # 每格是 lat/bw，被禁用的 bw 不大于 0
            if float(bw) > 0:
                table[algos[i // 3], PROTOS[i % 3]] = float(lat), float(bw)
    elif m := DECISION.match(msg):
        size, chosen = int(m[1]), (m[2], m[3])
        t = {k: lat + size / (1000 * bw) for k, (lat, bw) in table.items()}
        if chosen not in t:
            print(f'{size:>11} B  {"+".join(chosen)}：表里没有这一格')
            continue
        best = min(t, key=t.get)
        note = '一致' if best == chosen else f'表里最快的是 {"+".join(best)} {t[best]:.0f} µs'
        print(f'{size:>11} B  {"+".join(chosen):<12} channel {m[4]}-{m[5]}  估 {t[chosen]:.0f} µs  {note}')
print('连接：', '，'.join(f'{k} × {v}' for k, v in seen.items()))
```

</details>

拿这份日志（连同上篇的初始化部分）跑，输出是：

```text title='nccl_log_reader.py 的输出'
ring：8 条，每条 24/24 GB/s，路径 NVL/PIX
16 个 rank，2 台机器
      65536 B  Tree+LL      channel 0-15  估 31 µs  一致
   26214400 B  Ring+LL128   channel 0-15  估 385 µs  表里最快的是 Tree+LL128 376 µs
 1073741824 B  Ring+Simple  channel 0-15  估 10690 µs  一致
连接： P2P/CUMEM/read × 1，NET/IB/0/GDRDMA × 1
```

64 KB 和 1 GiB 都一致。25 MiB 那一行，按表算是 Tree + LL128 略快（376 对 385 µs），NCCL 却选了 Ring + LL128。原因是第二章提到的 `treeCorrectionFactor`：这个大小上 Tree 的带宽要打折，折后是 413 µs。脚本只按表算，没有包含这类修正，所以两者很接近时不一致是正常的；相差很多才要去查环境变量和 tuner 插件。

## 九、本文小结

### 1. 要点回顾

- **选择**：把消息大小代进调优表，取最快的一格。小消息看 lat，大消息看 bw。小消息还会少用几条 channel。
- **四台机器**：有 NVSwitch 的单机，大消息用 NVLS；NVLink 直连，LL、LL128、Simple 依次接手；纯 PCIe 没有 LL128；32 台时用 Tree 和 NVLSTree。
- **强行 Ring**：单机 NVSwitch 的大消息慢 1.3 ～ 1.5 倍，32 台的小消息慢 8.6 倍，本来就选 Ring 的机器没有代价。
- **入队与切分**：`ncclAllReduce` 只入队，group 结束才启动。1 MB 按 channel 切成 128 KiB，再按 rank 切成 16 KiB，一步搬一块；channel 之间不同步。
- **kernel**：一条 channel 一个 block；每一步是等、读加写、通知、归还。`nextJump` 把一个 block 的几批工作串起来。
- **协议**：都在保证「看到通知时数据已经到了」。Simple 靠屏障，效率接近 100%、延迟最高；LL 靠 16 字节原子写，效率 50%、延迟最低；LL128 靠 NVLink 的 128 字节按序写，效率约 94%。
- **proxy**：跨机时两台机器各有一套 buffer 和计数器。kernel 写好 slot，CPU 线程按工作单替它操作网卡。它停了，kernel 就一直自旋。

### 2. 两篇合起来：一句 all_reduce 的全过程

回到两篇共同的问题：**训练脚本里一句 `dist.all_reduce(t)`，NCCL 怎样知道该走哪条路、用哪种算法，又怎样把数据送到对端？**

答案是一条前后相接的线，每一步都用上一步的结果：

1. **先认识彼此和机器。** 各 rank 靠一个地址连成环，交换信息，再把机器画成一张图，算出每两个设备之间多宽、经不经过 CPU（上篇[第二章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#二bootstrap各个-rank-怎样互相找到)到[第四章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#四路径计算两个设备之间怎样走)）。
2. **知道了每条路多宽，就能算出同时放得下几条 ring**（上篇[第五章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#五图搜索放得下几条-ring)）。
3. **每条 ring 变成一条 channel**，配上到邻居的 buffer、`tail` 和 `head`，数据就有路可走了（上篇[第六章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#六channel一条-ring-变成一条-channel)、[第七章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#七连接与-buffer怎样连到对端)）。
4. **条数和带宽也决定了时间。** 每种「算法 × 协议」的延迟和带宽都跟消息大小无关，所以能提前填成调优表（上篇[第八章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#八候选哪些算法和协议能用)、[第九章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#九调优表给每种组合填延迟和带宽)）。
5. **调用时消息大小有了，代进表里取最快的一格**，机器不同，表不同，选出来的也就不同（[第二章](#二查表按消息大小选出算法和协议)、[第三章](#三四台机器上的选择)）。
6. **选定之后，数据按 channel、按 rank 切开**，一个 kernel 里每个 block 管一条 channel（[第四章](#四入队与切分从-ncclallreduce-到一个-kernel)）。
7. **每个 block 一步步收、累加、发**，靠协议保证对端看到通知时数据已经到了（[第五章](#五kernelgpu-怎样执行一步-ring)、[第六章](#六三种协议对端怎样知道数据到了)）。
8. **对端在另一台机器上时，由 proxy 线程替 GPU 操作网卡**，把最后一段路走完（[第七章](#七proxy跨机时谁来操作网卡)）。

所以性能不对时，也沿这条线往回找：先看选了什么（第 5 步），再看表是怎样填出来的（第 4 步），最后看机器有没有被认对（第 1、2 步）。

### 3. 源码位置

| 主题 | 文件（NCCL 2.32.3） | 从哪个函数看起 |
|---|---|---|
| 执行时的选择 | `src/enqueue/enqueue.cc` | `ncclGetAlgoInfo` |
| tuner 插件 | `src/include/plugin/tuner/tuner_v6.h`<br/>`plugins/tuner/example/` | `getCollInfo` |
| 入队与 group | `src/enqueue/enqueue.cc`<br/>`src/group.cc` | `ncclEnqueueCheck`<br/>`groupLaunch` |
| 切分与启动 | `src/enqueue/enqueue.cc` | `calcCollChunking`、`finishPlan`、`ncclLaunchKernel` |
| 任务与启动内容的结构 | `src/include/comm.h`<br/>`src/include/device.h` | `ncclTaskColl`、`ncclKernelPlan`<br/>`ncclDevWorkBatch`、`ncclDevWorkColl` |
| ring 的执行 | `src/device/all_reduce.h` | `runRing` |
| 三种协议 | `src/device/prims_simple.h`<br/>`src/device/prims_ll.h`<br/>`src/device/prims_ll128.h` | `waitPeer`、`postPeer`<br/>`storeLL`、`readLL`<br/>`flagThread` |
| proxy | `src/proxy.cc`<br/>`src/transport/net.cc` | `ProxyAppend`、`ncclProxyProgress`<br/>`sendProxyProgress` |
| 两篇都没有展开的部分 | `src/register/`<br/>`src/scheduler/`<br/>`src/ras/`<br/>`src/plugin/` | 注册用户 buffer<br/>对称内存 kernel 的调度<br/>运行时诊断<br/>net、tuner、profiler 等插件的加载 |

Table: 本篇涉及的源码位置

## 十、自测

1. 8 卡 A100 上，64 KB 的 all_reduce，Ring + LL 与 Ring + Simple 各要多久？

   <details markdown="1"><summary>答案</summary>

   Ring + LL：$$15.0 + 65536 / 50100 = 16.3\ \text{µs}$$。Ring + Simple：$$56.0 + 65536 / 137100 = 56.5\ \text{µs}$$。小消息的时间几乎全是 lat。

   </details>

2. 为什么强行 Ring 在 32 台机器上，64 KB 慢 8.6 倍，1 GiB 只慢 1.37 倍？

   <details markdown="1"><summary>答案</summary>

   Ring 的问题是步数多、延迟高。64 KB 的时间几乎全是延迟（628 对 73 µs）；1 GiB 的时间主要在传输上，延迟占比小，差距就小了。

   </details>

3. 两台机器共 16 张卡，对 4 MiB 数据做 Ring all_reduce，用 16 条 channel。一条 channel 分到多少，一步搬多少，一共几步？

   <details markdown="1"><summary>答案</summary>

   一条 channel 分到 $$4\ \text{MiB} / 16 = 256\ \text{KiB}$$；一步搬 $$256 / 16 = 16\ \text{KiB}$$；一共 $$2 \times (16 - 1) = 30$$ 步。

   </details>

4. 一个 block 的第一批工作 `nextJump = 8`，另一个是 `nextJump = 0`。它们做完第一批之后各做什么？

   <details markdown="1"><summary>答案</summary>

   前一个往后跳 8 项，接着做同一条 channel 的下一批；后一个没有下一批，直接结束。

   </details>

5. Simple 协议里，如果去掉写 `tail` 之前的那次屏障，会发生什么？LL 为什么不需要屏障？

   <details markdown="1"><summary>答案</summary>

   `tail` 可能先于数据生效，接收方读到没写完的 slot，结果错误而且不报错。LL 的数据和标记在同一次 16 字节的原子写里，标记到了数据一定也到了。

   </details>

6. 两张卡之间只有 PCIe，没有 NVLink。三种协议哪种不能用？为什么？

   <details markdown="1"><summary>答案</summary>

   LL128。它靠「128 字节的写整体、按顺序生效」来省掉大部分标记，PCIe 不给这个保证。

   </details>

7. 一条跨机连接，发送端 `tail = 5`、`head = 2`，接收端 `tail = 2`、`head = 1`。哪些 slot 已经到了对端、还没被 GPU 读走？哪些还没过网？

   <details markdown="1"><summary>答案</summary>

   接收端 $$2 - 1 = 1$$ 个：slot 1 到了还没读。发送端 $$5 - 2 = 3$$ 个：slot 2、3、4 还没发完。

   </details>

8. 同一条跨机连接上连续发起两次 all_reduce。proxy 会不会同时推进这两次？

   <details markdown="1"><summary>答案</summary>

   不会。第二次挂在第一次的 `nextPeer` 上，等第一次的 `done` 走到头才开始，因为两次共用同一组 slot。不同连接上的操作用 `next` 相连，会一起推进。

   </details>

9. 训练卡住了，profiler 里某张卡的 `ncclDevKernel_AllReduce_…` 一直不结束。这说明这张卡坏了吗？

   <details markdown="1"><summary>答案</summary>

   不能说明。这个 kernel 在自旋等 `head` 或 `tail`，推它们的可能是另一张卡的 kernel、本机的 proxy 线程，或者更远的 rank。要沿着环往前找最先停下的那一个。

   </details>

[^q0]: 初始化时给每种能用的「算法 × 协议」填了一对延迟和带宽；执行时按 $$T = \text{lat} + S / (1000 \times \text{bw})$$ 代入消息大小，选最快的。四台机器的输入不同：有 NVSwitch 才有 NVLS，所以单机 H100 在 1.15 MB 以上用 NVLS + Simple；NVLink 直连的机器没有 NVLS 但有 LL128，LL、LL128、Simple 随消息变大依次接手；纯 PCIe 不保证写的顺序，没有 LL128；32 台时 Ring 要走 510 步，Tree 只要 24 步，所以小消息用 Tree，约 25 MB 以上用 NVLSTree。详见[第二章](#二查表按消息大小选出算法和协议)、[第三章](#三四台机器上的选择)。
[^q1]: 单机 NVSwitch 上放弃了交换机累加，大消息慢 1.3 ～ 1.5 倍；32 台机器上多走了几百步，64 KB 慢 8.6 倍、25 MiB 慢 3.4 倍、1 GiB 慢 1.37 倍；没有 NVSwitch 的单机本来就选 Ring，没有代价。以上是调优模型的估算，不是实测。详见[「强行 Ring 的代价」](#6-强行-ring-的代价)一节。
[^q2]: 1 MB 先按 8 条 channel 切成 128 KiB 一段，每段再按 8 个 rank 切成 16 KiB 一块，一步搬一块，一共 14 步。同一台机器里，由本卡 kernel 的一个 block 读接收 slot、加上自己的数据、直接写进下一张卡显存里的 slot；跨机时写进本机的发送 slot，由 proxy 线程交给网卡。通知靠协议：Simple 写完整块后做一次内存屏障，再把 `tail` 加 1；LL 把 8 字节数据和 8 字节标记放在一次 16 字节的原子写里；LL128 在 128 字节的末尾放一个 8 字节标记，依赖 NVLink 按顺序整体生效。三种办法都保证看到通知时数据已经到了。详见[第四章](#四入队与切分从-ncclallreduce-到一个-kernel)、[第五章](#五kernelgpu-怎样执行一步-ring)、[第六章](#六三种协议对端怎样知道数据到了)。
[^q3]: 在常规的集合通信里，向网卡提交发送请求、查询是否完成，都由 CPU 上的网络库完成，GPU 上的 kernel 调不了。所以每个 communicator 有一个 proxy 线程，看到 kernel 写好一个 slot 就调 `isend`，发完再推 `head` 把 slot 还给 kernel。数据本身不经过 CPU。详见[第七章](#七proxy跨机时谁来操作网卡)。
