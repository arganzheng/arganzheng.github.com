---
layout: slides
title: "通信与互联：从 NCCL 到 RDMA"
subtitle: "系列精华 · 每篇正文一页，每页算两本账：带宽的账与延迟的账"
permalink: /slides/communication-and-interconnect.html
series: communication-and-interconnect
date: 2026-07-03 23:30:00 +0800
author: arganzheng
description: "《通信与互联：从 NCCL 到 RDMA》系列的分享用幻灯片：α-β 模型与 ring all-reduce、PCIe / NVLink / IB 的真实带宽、RDMA 与 GPUDirect 的三条路径、NCCL 的初始化与执行、ProcessGroupNCCL 的 stream 语义、nccl-tests 曲线与六类 hang、小消息 all_reduce 的后端与 KV 传输、MoE 的 all-to-all 与 DeepEP。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> 每一次通信都在算**两本账——带宽的账与延迟的账**——分清在算哪本账，才知道该换算法、该换硬件、还是什么都不用换。

$$
T = \underbrace{\text{步数} \times \alpha}_{\text{延迟的账}} + \underbrace{\text{每 rank 字节数} / \beta}_{\text{带宽的账}},\qquad
\text{拐点}\ S^* = n\,\alpha\,\beta
$$

| 账 | 看什么 |
|---|---|
| 带宽 $$\beta$$ | 链路速率、算法的带宽效率、协议的有效载荷比例 |
| 延迟 $$\alpha$$ | 步数、握手次数、kernel 启动、proxy 线程响应；MoE decode 再加**发起速率** |

各篇同一个四段法：算一算 → 看一看 → 测一测 → 比一比；留下诊断工具集 comm-probe。

<aside class="notes" markdown="1">
总纲：/communication-and-interconnect-for-ai-infra.html。
</aside>

---

## 各篇怎么连起来：先造尺子，再填数

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
flowchart TB
    N1["01 α-β 模型"]
    N1 --> N2["02 硬件互联"]
    N1 --> N3["03 RDMA 与 GPUDirect"]
    N2 & N3 --> N4["04 NCCL（上）初始化"]
    N4 --> N5["05 NCCL（下）执行"]
    N5 --> N6["06 PyTorch 的通信栈"]
    N6 --> N7["07 排障（上）慢"]
    N6 --> N8["08 排障（下）卡住与出错"]
    N6 --> N9["09 推理（上）小消息"]
    N3 --> N10["10 推理（下）KV 传输"]
    N5 --> N11["11 MoE 的通信"]
```

<!-- v -->

### 一次 all_reduce 的全路径：两本账在末端分叉

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 140}}}%%
flowchart LR
    PY["<b>dist.all_reduce</b><br/>c10d、Work、stream（06）"]
    H["<b>NCCL host 侧</b><br/>查调优表选算法与协议（04、05）"]
    D["<b>NCCL kernel</b><br/>每 channel 一个 block（05）"]
    NVL["<b>节点内 NVLink</b><br/>单向 450 GB/s（02）"]
    NET["<b>proxy 上网卡</b><br/>RDMA + GDR，单向 50 GB/s（02、03）"]
    ACC{"落在 α-β 拐点哪一侧（01）"}
    BW["<b>带宽的账</b><br/>换链路、换算法、合并消息"]
    LAT["<b>延迟的账</b><br/>减等待，逼出直接读写对端（09）与 GPU 自己发（11）"]
    PY --> H --> D
    D --> NVL --> ACC
    D --> NET --> ACC
    ACC -->|"大"| BW
    ACC -->|"小"| LAT
```

<aside class="notes" markdown="1">
总纲「一次 all_reduce 的数据路径」那张全篇机制图的精简版：每一篇负责这条路径上的一段，[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)与[下篇](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)的测量与排障贯穿全程；KV cache 跨机传输（10）走的是网卡那一支，点对点。
</aside>

---

## 00 · 前置篇：机器、操作系统、GPU、网络

**正文默认的单机与网络基础，四篇各跟着一个对象走一遍**

| 前置篇 | 读正文时最常用到的结论 |
|---|---|
| 机器 | CPU 写门铃下命令，网卡、GPU 自己 DMA；同一 PCIe switch 下可以 P2P |
| 操作系统 | DMA 的内存要钉住、注册；同机 rank 靠共享内存和传 fd 共享 buffer |
| GPU | 一个 channel 一个 block、占一个 SM；跨进程访问显存要导出再映射 |
| 网络 | TCP 一个来回 20–50 µs，大头在两端主机；RDMA 拿掉的正是这几段 |

<aside class="notes" markdown="1">
原文 /gpu-server-how-the-parts-work-together.html、/os-following-a-rank-from-launch-to-exit.html、/gpu-following-a-communication-kernel-from-launch-to-completion.html、/network-following-a-tcp-message-from-send-to-recv.html。熟悉的可以跳过；正文遇到 DMA、页表、block、五元组这类概念时回来查。常被混用的名字有对照：网卡在 PCIe、Linux（网络接口 / RDMA 设备）和 NCCL（NIC / NET）里各叫什么，见网络篇第三章；stream 与硬件队列、block 怎样落到 SM，见 GPU 篇第二、三章。
</aside>

<!-- v -->

### 描述符环与完成队列：CPU 只写描述符和门铃

![描述符环与完成队列：写描述符、敲门铃、网卡读和写完成、轮询按有效位认新记录，绕环后有效位翻转，最后队列满](/img/in-post/gpu-server-how-the-parts-work-together-ring-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /gpu-server-how-the-parts-work-together.html 五.2 与六.2，原文里这张图可以逐步播放。发送队列 8 格，head = tail = 2；CPU 写描述符 2–5，tail = 6，MMIO 把 6 写进门铃；网卡 DMA 读描述符 2 和数据、发出，head = 3，DMA 写 CQ[3] 有效位 1，轮询线程在 ci = 3 读到 1 = 期望位 1，处理，ci = 4。CPU 写 6、7、0、1，tail 绕回 2；CQ[7] 之后 ci 绕回 0，期望位翻成 0，CQ[0] 里上一圈的旧记录（有效位 1）不被当成新的，不用清零。最后 tail = 7、head = 0，再加一就撞上：队列满。
</aside>

<!-- v -->

### 第一次写 buf[0]：走页表、缺页、重新执行

![第一次写 buf[0]：TLB 不命中、四级页表走到空表项、缺页补页、重新执行后 TLB 命中](/img/in-post/os-following-a-rank-from-launch-to-exit-fault-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /os-following-a-rank-from-launch-to-exit.html 三.2 与三.3，原文里这张图可以逐步播放。0x7f8040403010 切成 255 / 1 / 2 / 3 和偏移 0x010；TLB 不命中，CR3 → L1[255] → L2[1] → L3[2] → L4[3]，第 4 级表项为空：malloc 只建了 VMA。缺页：查 VMA 合法，在当前核的 NUMA 节点分配一页清零（first touch），set_pte_at 填表项；重新执行写，物理地址 0x15010（物理页号为示意），TLB 记下这一项，下一次直接命中。
</aside>

<!-- v -->

### 一条 TCP 消息：RDMA 拿掉了哪几段

![同一条路径的两种走法：TCP 与 RDMA](/img/in-post/net-basics-rdma-bypass.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
TCP：系统调用、拷进内核、协议栈、中断与 NAPI、唤醒、拷给应用，每一段都在主机里，都是微秒量级；网络一跳空载约 1 µs。RDMA：用户态直接写描述符敲门铃，网卡直接读写注册过的应用 buffer，分段确认重传由网卡做，内核这一列空了。没拿掉的是网络里的排队和丢包。原文 /network-following-a-tcp-message-from-send-to-recv.html 第八章。
</aside>

<!-- v -->

### 丢一段：乱序队列、SACK 与快速重传

![TCP 丢一段后的快速重传：发送端重传队列与接收端乱序队列](/img/in-post/network-following-a-tcp-message-from-send-to-recv-retransmit-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /network-following-a-tcp-message-from-send-to-recv.html 四.3，原文里这张图可以逐步播放。5 段各 1448 字节，序号 0、1448、2896、4344、5792，段 2 丢失。段 3、4、5 进乱序队列，每到一段回一次 ACK 1448，SACK 块扩到 2896–7240。Linux 6.12 默认用 RACK：sacked_out 到 3（tcp_reordering 默认 3）时判段 2 丢失、立即重传；补齐后一次 ACK 7240，snd_una 从 1448 跳到 7240，段 2–5 一起释放。只多一个来回；最后一段丢了要等尾部探测或 RTO，约 200 ms。
</aside>

---

## 01 · α-β 模型：1 GB 与 64 KB 是两本不同的账

**ring 带宽项与 n 无关——1 GB ≈ 70 ms、64 KB ≈ 145 µs**

![ring all_reduce 的 T(S) 双对数曲线：延迟项水平渐近线与带宽项斜线在 S* = nαβ 处相交；n 变大整条曲线左端抬高、拐点右移，链路变快只压低右半段](/img/in-post/collective-communication-primitives-and-cost-model-alpha-beta-regimes.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
原文 /collective-communication-primitives-and-cost-model.html。`busbw` = `algbw` × $$2(n-1)/n$$；8 卡 IB 拐点约 2 MB；tree 2⌈log₂n⌉ 步。「通信慢就换更快的网卡」——延迟主导的小消息对 β 不敏感。
结论原文：$$T_{ring} = 2(n-1)\alpha + \frac{2(n-1)}{n}\frac{S}{\beta}$$——带宽项与 n 无关、延迟项随 n 线性增长；8 卡 IB 上 **1 GB 约 70 ms（延迟占 0.2%）、64 KB 约 145 µs（带宽占 3%）**。
各篇关键词：01 造一把尺子 T = α + S/β；02 给 β 填真实数字 PCIe / NVLink / IB；03 给 α 填真实数字——绕过 CPU；04 看清机器、建 channel、填调优表；05 查表选算法、切分、搬数据；06 ProcessGroupNCCL、stream、重叠；07 曲线与参数；08 Flight Recorder；09 小消息 all_reduce；10 KV 传输；11 all-to-all、DeepEP、GPU 发起。
</aside>

<!-- v -->

### 从并行策略到理论时间：一条推算链

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
flowchart LR
    W["<b>并行策略</b><br/>DP 梯度桶、TP 激活、MoE token、decode 小张量——定下 n 与 S"]
    A["<b>算法</b><br/>ring 走 2(n−1) 步、每步 S/n 字节"]
    M["<b>α-β 两项相加</b><br/>步数 × α ＋ 每 rank 字节数 / β"]
    B["<b>换算成带宽</b><br/>algbw = S / T，busbw = algbw × 原语系数"]
    W --> A --> M --> B
```

每一环都能单独核对：步数错了查算法，β 错了查链路，busbw 与硬件标称对不上才是真异常。

<aside class="notes" markdown="1">
原文第四章（并行策略产生的通信）、第五和第六章（ring 与 tree 算法）、第二章（α-β 模型）、第七章（algbw 与 busbw）各讲这条链的一环。原语给的是"每 rank 至少要收多少字节"的下界；两级算法把节点内、节点间分开各算一遍。
</aside>

<!-- v -->

### 五种并行各调用哪个原语

**DP、FSDP 能藏到计算后面，TP 在关键路径上，MoE 走 all_to_all**

| 策略 | 原语 | 传什么 | 能否藏到计算后面 |
|---|---|---|---|
| DP | all_reduce | 梯度，一桶 25 MiB | 能，反向中边算边发 |
| FSDP | all_gather / reduce_scatter | 一层参数 / 一层梯度 | 能，预取、重叠 |
| TP | all_reduce | 激活的部分和，32 MB | 不能，每层前向 2 次、反向 2 次 |
| PP | send / recv | 激活 / 激活梯度 | 靠 1F1B 调度隐藏 |
| MoE / EP | all_to_all | token，每层 2 次 | 难，n(n−1) 条流同时走 |

<aside class="notes" markdown="1">
原文第四章「训练：五种并行的通信模式」有一张图，画出每种并行里四张 GPU 的 buffer 怎么在计算与通信之间变化（PP 是 4 阶段 × 4 micro-batch 的时间线）。八个原语调用前后各 rank 的 buffer、五条组合等式各有一张图，在原文第三章。
</aside>

<!-- v -->

### ring all_reduce：3 步 reduce_scatter + 3 步 all_gather

![ring all_reduce：缩小成 4 个 rank × 4 块](/img/in-post/collective-communication-primitives-and-cost-model-ring-allreduce-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /collective-communication-primitives-and-cost-model.html 五.2–五.3，原文里这张图可以逐步播放。4 个 rank，rank r 第 k 块取 4r + k + 1：reduce_scatter 第 s 步 rank r 发第 (r − s + 1) mod 4 块的部分和，下游加上自己那块，3 步后 rank r 持有完整的第 (r + 1) mod 4 块；all_gather 3 步把完整块沿环传下去，4 个 rank 都得到 [28, 32, 36, 40]。每个 rank 每步收发各 S/4，共 1.5 S = 2(n − 1)/n · S，n = 8 时 1.75 S。
</aside>

<!-- v -->

### 二叉树 all_reduce：内部节点一个方向扛 2S

![二叉树 all_reduce：缩小成 8 个 rank、每个 rank 1 个数](/img/in-post/collective-communication-primitives-and-cost-model-btree-allreduce-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /collective-communication-primitives-and-cost-model.html 六.1–六.2，原文里这张图可以逐步播放。树形是 NCCL 2.32.3 `ncclGetBtree` 给 8 个 rank 建的那棵，rank r 的值取 r + 1：reduce 3 步 r2 = 9、r6 = 21、r4 = 35、r0 = 36，broadcast 3 步原路发回。内部节点 reduce 阶段入向 2 块、broadcast 阶段出向 2 块，带宽项 4S / β，是 ring 的两倍；NCCL 默认 `runTreeSplit` 一半线程 reduce、一半 broadcast，按块流水同时进行，图里按阶段拆开画。
</aside>

<!-- v -->

### ring 与 tree：卡数一多，小消息差 100 倍

**1 GB 时两者接近，64 KB 时 ring 随 n 线性涨、tree 按 log₂ n 涨**

![ring 与 double binary tree 的 T 随卡数 n 的变化：1 GB 与 64 KB](/img/in-post/collective-communication-primitives-and-cost-model-ring-vs-tree-by-n.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第六章第 4 节。α = 10 µs、β = 25 GB/s。ring 步数 2(n−1)，tree 步数 2⌈log₂ n⌉；带宽项 ring 是 2(n−1)/n · S/β，双树约 2S/β。1 GB 时 n 约 64 起 tree 更快；64 KB 在 1024 卡上 ring 20.5 ms、tree 205 µs。
</aside>

<!-- v -->

### 平坦 ring 跨节点：每步都等最慢的那条边

**32 条边里 4 条跨节点，每个节点 8 张网卡只用到两张**

![32 卡平坦 ring 跨 4 个节点：28 条边走 NVLink，4 条跨节点的边经网卡](/img/in-post/collective-communication-primitives-and-cost-model-flat-ring-across-nodes.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第八章第 1 节。两级算法先节点内 reduce_scatter，再让每列卡走各自的网卡做节点间 all_reduce（只搬 S/p），最后节点内 all_gather：4 节点 × 8 卡、1 GB 时 16 ms 对平坦 ring 的 78 ms。
</aside>

---

## 02 · 硬件互联：节点内三个量级

**厂商标的 NVLink 带宽是双向合计，β 要用单向**

| 链路 | 单向带宽 | 备注 |
|---|---|---|
| NVLink A100 / H100 / Blackwell | 300 / **450** / 900 GB/s | 厂商 600 / 900 / 1800 是双向合计 |
| PCIe x16 3.0 / 4.0 / 5.0 | ≈ 16 / 32 / 64 GB/s | 网卡速率约为 PCIe 链路的 78% |
| IB HDR / NDR | 25 / 50 GB/s | 200 / 400 Gb/s |
| 整机 NVLink 容量 | 网卡总带宽的 **9 倍** | 跨机是瓶颈的根源 |

<aside class="notes" markdown="1">
原文 /hardware-interconnect-pcie-nvlink-and-topology.html。
结论原文：单向带宽 NVLink 几百 GB/s、PCIe 与网卡几十、跨 socket 个位数到几十；`nvidia-smi topo -m` 的六个等级就是 NCCL 决策的输入；**厂商标的 NVLink 带宽是双向合计，β 要用单向**。两个口径要说清：PCIe 的 16/32/64 GB/s 是裸速率，大块传输实测约八成、小块 DMA 低得多；「网卡约为 PCIe 的 78%」是网卡净线速除以 PCIe 槽裸带宽的设计留量，不是协议效率。
</aside>

<!-- v -->

### 一台 8 卡服务器里的部件

**NVLink 是底板走线，PCIe 是主板走线加线缆，只有节点之间才是网线**

![8 卡 GPU 服务器的内部：主板托盘与 GPU 托盘（示意）](/img/in-post/server-hardware-server-physical.svg)

<aside class="notes" markdown="1">
原文《机器：一台 GPU 服务器里的部件怎样协作》第二章。下层 GPU 托盘是 HGX 底板：8 个 SXM 模块和 NVSwitch，NVLink 是底板 PCB 里的铜线；上层是 CPU、内存、PCIe switch 和网卡，每个 switch 一条 x16 上行接 CPU、四条 x16 下行接 2 张 GPU 和 2 张网卡，四条下行共用一条上行。各厂商布局不同，只看部件和连接。
</aside>

<!-- v -->

### GPU 到 GPU 的五条路径

**一条路径的带宽由最慢的一段决定：root complex、UPI 或网卡**

![GPU 到 GPU 的五条路径与三个量级的带宽](/img/in-post/hardware-interconnect-five-paths.svg)

<aside class="notes" markdown="1">
原文第一章第 1 节。路径指数据从发送方显存到接收方显存经过的链路与部件。①～④ 节点内、⑤ 节点间；左边的名字就是 `topo -m` 的等级。③、④ 大部分是 PCIe，带宽却被 root complex 转发和 UPI 拉低。
</aside>

<!-- v -->

### `topo -m` 的六个等级在 PCIe 树上的位置

**等级只取决于两个设备之间经过了哪几层：switch、host bridge、UPI**

![nvidia-smi topo -m 的六个等级：从 GPU0 看一棵双路 PCIe 树上的每个设备](/img/in-post/hardware-interconnect-topo-levels.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第五章第 1 节。PIX 同一个 switch；PXB 经多级 switch、不到 CPU；PHB 进 root complex；NODE 同一 NUMA 的两个 host bridge 之间；SYS 跨 UPI；GPU 之间有 NVLink 时 topo -m 报 NV#，只看 PCIe 要用 topo -mp。NCCL 的 P2P 与 GDR 默认门限都是 PXB，即不经过 CPU。
</aside>

<!-- v -->

### NVLink 与 IB 的拐点都在约 5.6 MB

**α 与 β 同时差约 7 倍，拐点不动，整条曲线抬高 7 倍**

![NVLink 与 IB 上 8 卡 ring all_reduce 的 T(S)：延迟项、带宽项与拐点](/img/in-post/hardware-interconnect-nvlink-vs-ib-curves.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文第三章第 3 节。T = 14α + 1.75 S/β。NVLink 取每步 1.9 µs（LL128）、β 371 GB/s；IB 取每步 14 µs（Simple）、β 50 GB/s。拐点 S = 14αβ/1.75，两条链路的 αβ 几乎相同。
</aside>

<!-- v -->


### 要点

- 选网卡的规则：带宽最大、其次路径最近——GPU0 配 NIC0 不配 NIC4

<!-- v -->


### 常见误区

- 「拓扑是 `PIX` 所以 P2P 一定快」——ACS / IOMMU 可能把 switch 内 P2P 重定向到 root complex；`p2pBandwidthLatencyTest` 对比、查 `ACSCtl`
- 「排除了 ACS，PCIe 就该跑满」——还要看 `DevCtl` 的 MaxReadReq、MaxPayload 与 Relaxed Ordering

---

## 03 · RDMA 与 GPUDirect：显存到对端显存的三条路

**TCP 2 次拷贝、RDMA 1 次、RDMA + GDR 0 次——上限 min(NIC, PCIe)**

![显存到对端显存的三条路径：TCP、RDMA、RDMA + GDR](/img/in-post/rdma-and-gpudirect-three-paths.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /rdma-and-gpudirect.html。
</aside>

<!-- v -->

### 路径 B：核只碰 SQ、CQ 与门铃，数据经 MR 中转

**准备一次做完（建对象、注册、建连），数据面每个消息 ②③⑧ 三步**

![路径 B：RDMA 不开 GPUDirect，数据经注册成 MR 的 pinned staging 中转，核只碰 SQ、CQ 与门铃](/img/in-post/rdma-and-gpudirect-path-b.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第三到七章按这张图的先后排：三 建对象（SQ、CQ 在用户态内存，QP 上下文在网卡 / ICM），四 注册内存（MR pin 页、写 MPT / MTT），五 建连（交换 QPN、GID、rkey），六 发送与完成（② 写 WQE、③ 写门铃、④ 网卡读 WQE、⑤ 查 MTT 读 MR、⑦ 写 CQE、⑧ 轮询），七 链路层（IB 或 RoCE v2）。可靠传输在网卡上，NCCL 的 proxy 线程只做 post 和 poll。
</aside>

<!-- v -->

### GPUDirect RDMA：网卡在 PCIe switch 内直接读显存

**PCIe 从 4 段降到 2 段，主机内存从 2 次降到 0 次**

![路径 C：RDMA + GPUDirect RDMA，网卡在 PCIe switch 内直接读显存](/img/in-post/rdma-and-gpudirect-path-c.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
对比路径 B（不开 GDR）：GPU 先拷进 pinned 主机内存，网卡再从那里读，上行、下行各穿一次 root complex 和内存控制器。控制面（橙色虚线）与路径 B 相同，SQ、CQ 仍在主机内存。GPU 与网卡之间要经过 root complex 时，NCCL 默认不开 GDR（NCCL_NET_GDR_LEVEL 默认 PXB）。
</aside>

<!-- v -->

### RDMA READ：把对端内存拉回来

![一次 RDMA READ：A 的网卡把 B 的 MR 读回自己的 MR](/img/in-post/rdma-networking-in-containers-rdma-read.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
READ 与 WRITE 用同一套 MR、QP、CQ：读请求不带数据，B 的网卡校验 rkey 后 DMA 读出 MR，响应带数据回到 A，A 的网卡写进本地 MR 再写 CQE；B 的进程和内核都不参与。NCCL 发数据用 WRITE（最后一个带 IMM），READ 只用在 `ncclIbIflush`。
</aside>

<!-- v -->

### 路径 C 上一次 RDMA WRITE：核写 WQE、门铃、轮询，网卡搬数据

![路径 C 上一次 RDMA WRITE 的全流程：GPU、proxy 线程、主机内存、网卡与对端逐步做了什么](/img/in-post/rdma-and-gpudirect-gdr-write-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rdma-and-gpudirect.html 六.4，原文里这张图可以逐步播放。一次发送 512 KiB（4 MiB buffer 分 8 个 step），1 张 IB 网卡、1 个 QP。IB 默认开 adaptive routing，消息大于 8192 字节，所以 ncclIbMultiSend 一次 post 两个 WR：WQE0 是 RDMA WRITE 524288 字节、send_flags = 0；WQE1 是 0 字节的 WRITE WITH IMM，imm_data = 524288、signaled。门铃先写主机内存里的 doorbell record，再 MMIO 写 UAR；网卡 DMA 读回两条 WQE，按 lkey 查 MTT、经 BAR1 读 HBM，在 switch 内转发，MTU 4096 时切成 128 个包。对端按 rkey 写显存、回 ACK，本端只为 WQE1 出一个 CQE，proxy ibv_poll_cq 取到后推 sendHead。
</aside>

<!-- v -->

### flush：数据停在 PCIe 入口，CQE 先到 CPU

![GDR 接收后的 flush：数据停在 PCIe 入口、CQE 先到 CPU，一次 RDMA READ 把两条路串起来](/img/in-post/rdma-and-gpudirect-flush-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rdma-and-gpudirect.html 八.4，原文里这张图可以逐步播放。Ampere 接收方，GDR 收 512 KiB 进 slot 0：posted 写可能还停在 GPU 的 PCIe 入口，CQE 已经写进主机内存的 CQ。proxy 调 ncclIbIflush，对 loopback QP 发一个 1 字节的 RDMA READ；non-posted 读不能越过之前的 posted 写，读响应回来时数据已在 HBM，proxy 才推 tail。Hopper（cudaCompCap ≥ 90）needFlush = 0，省掉这次约 1–2 µs 的 READ；C2C 平台（GPU 到网卡不超过 PXB、到 CPU 走 C2C）仍强制 flush。
</aside>

<!-- v -->

### 零拷贝的前提：一段内存先要被注册

![内存注册做了什么：一段 MR 在应用、内核与网卡里的三份表示](/img/in-post/rdma-and-gpudirect-mr-translation.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
`ibv_reg_mr` 做两件事：把页锁住不让换出 / 迁移，把虚拟地址到物理地址的映射灌进网卡的 MTT，换回一对 lkey / rkey。网卡此后用 rkey 直接写对端物理页，不经对端 CPU——这就是单边操作的底座，代价是注册本身是慢路径，所以 NCCL 要缓存 MR。
</aside>

<!-- v -->

### 数字

| 量 | 数 |
|---|---|
| 上限 min(NIC, PCIe) | H100 / PCIe 5.0 / NDR = 50 GB/s；A100 / PCIe 4.0 / HDR = 25；**A100 配 NDR 被卡在 32** |
| 延迟 | IB 与 RoCE 单向都约 1 µs（往返约 2）、TCP RTT 约 20–50 µs |
| `NCCL_NET_GDR_LEVEL` | 默认 `PXB`（同一 switch 下才开 GDR） |
| `NCCL_IB_TIMEOUT=20` | 4.3 s × 7 次重传 ≈ 30 s 后 status=12 |

<!-- v -->


### 常见误区

- 「RDMA 不开 GDR 也差不了多少」——数据要绕到 CPU 再回来，同一个 PCIe switch 下的两张卡分一条 x16 上行：整机一起发时 H100 每卡 ≤ 32 GB/s、A100 ≤ 16 GB/s，都低于各自的网卡
- 「连接行没有 `/GDRDMA` 就设 `GDR_LEVEL=SYS`」——跨 root complex 的 P2P 可能只有单向几 GB/s；先修亲和，再用 `ib_write_bw --use_cuda` 证明路径能跑
- 「RoCE 上打开 `NCCL_IB_ADAPTIVE_ROUTING` 就能分散拥塞」——还要交换机逐包喷洒、网卡做乱序放置；缺一边，不是白付一个 WR 就是乱序重传

---

## 04 · NCCL 架构（上）：初始化看清机器、填好表

**跟消息大小无关的事只做一次，执行时代入 S 就能比较**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
flowchart TB
    subgraph INIT["初始化期 ncclCommInitRank：与消息无关，只做一次"]
        direction LR
        B["<b>bootstrap</b><br/>uniqueId 带 rank 0 的地址，TCP 环上两次 AllGather"]
        X["<b>拓扑探测与路径计算</b><br/>PCIe 树、NVLink、网卡；每对设备一个类型与带宽"]
        G["<b>图搜索与 channel</b><br/>nChannels 条 ring / tree，拼成全局环与双二叉树"]
        T["<b>调优表</b><br/>每个算法 × 协议一对 lat 与 bw"]
        B --> X --> G --> T
    end
    subgraph RUN["执行期 ncclAllReduce：每次调用"]
        direction LR
        E["<b>enqueue</b><br/>查表取 T 最小的组合，按消息大小缩 channel 数"]
        K["<b>一个 kernel，nChannels 个 block</b><br/>节点内直写对端显存，跨机推 tail 让 proxy 上网卡"]
        E --> K
    end
    INIT --> RUN
```

<aside class="notes" markdown="1">
所以 `NCCL_DEBUG=INFO` 里那几行 TUNING / channel 日志是 init 时打的，执行期一行都不打——排障要看的决策全在启动那几百毫秒里。
</aside>

<!-- v -->

### 连接与 buffer：8 个 slot、两个计数器

![一条连接的 Simple buffer：8 个 slot 与 head 和 tail 计数器](/img/in-post/nccl-architecture-steps-fifo.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /nccl-architecture-initialization-topology-channels-and-tuning-table.html 第七章。一条连接就是三样东西的地址：buffer、tail（写了多少）、head（读走了多少）。Simple 的 4 MiB 分成 8 个 slot；tail − head 小于 8 就能写，大于 0 就能读。连接到第一次用时才建，所以第一次集合通信慢是正常的。
</aside>

<!-- v -->

### A100 ×8 的 ring 搜索：6 × 40 复制成 12 × 20

![8 卡 A100 + NVSwitch 的 ring 搜索：6 条 40 GB/s 复制成 12 条 20 GB/s](/img/in-post/nccl-architecture-search-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nccl-architecture-initialization-topology-channels-and-tuning-table.html 五.2，原文里这张图可以逐步播放。每卡 12 条 NVLink × 20 = 240 GB/s，totalBw = 240。speed 从 40 开始，每条 ring 在每条链路上扣 40，余量 200、160、120、80、40、0，共 6 条；6 × 40 = 240 ≥ totalBw，第一个 pass 结束。`ncclTopoDupChannels`（bwIntra 40 ≥ 25）复制成 12 条、每条 20。第二个 pass 试 30，最多 8 条不到 12 条，不采用。日志里的 `nChannels 12, bw 20.0/20.0` 就是这么来的。
</aside>

<!-- v -->

### 8 卡 A100 的调优表：每格一对 lat 与 bw

![8 卡 A100 的调优表：操作、算法、协议三维数组，Tree 和 Ring 两行填了延迟和带宽](/img/in-post/nccl-architecture-tuning-table.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /nccl-architecture-initialization-topology-channels-and-tuning-table.html 第九章。T = lat + S / (1000 × bw)。lat 由步数和每步延迟决定，bw 由搜出来的条数、每条带宽和协议效率决定，都跟 S 无关，所以能提前填。
</aside>

---

## 05 · NCCL 架构（下）：换台机器就换算法

**公式只有一个，输入不同：有没有 NVSwitch、NVLink，几台机器**

| 机器 | 选择 | 为什么 |
|---|---|---|
| NVSwitch（H100 ×8） | 1.15 MB 以上 NVLS + Simple | 交换机做归约，带宽最高 |
| NVLink 直连 | LL → LL128 → Simple，1.3 / 8.2 MB 换手 | LL128 约 94% 载荷，靠 NVLink 写序 |
| 纯 PCIe | LL → Simple，约 1 MB 换手 | 不保证写序，没有 LL128 |
| 32 台 × 8 卡 | Tree，约 25 MB 以上 NVLSTree | ring 510 步 vs tree 24 步 |

<aside class="notes" markdown="1">
原文 /nccl-architecture-execution-how-one-all-reduce-runs.html 第三章。T = lat + S / (1000 × bw)，代入消息大小取最快的一格，数字都是调优模型的估算。
</aside>

<!-- v -->

### 32 节点：每个消息大小取最低的那条线

**Tree+LL → Tree+LL128 → NVLSTree+Simple，交叉点 0.5 / 25 MB**

![机器四（32 节点 × 8 卡）各算法 × 协议的预估时间 T(S)](/img/in-post/nccl-architecture-tuning-curves.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
T(S) = lat + S / (1000 × bw)，七个组合的 lat 与 bw 是原文「机器四」那张表的模型值，非实测。ring 的 510 步让它的 lat 高出一个量级；NVLSTree 带宽与 ring 相同、lat 只有 234 µs，所以 ring 在任何大小上都不是最快的。算上 treeCorrectionFactor，两个交叉点提前到 0.24 和 20 MB。
</aside>

<!-- v -->

### 1 MB 怎样切：按 channel，再按 rank

![1 MiB 数据的三层切分：按 channel 切成 128 KiB，按 rank 切成 16 KiB，一步写进对端的一个 slot](/img/in-post/nccl-architecture-data-split.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /nccl-architecture-execution-how-one-all-reduce-runs.html 第四章。8 条 channel 各拿 128 KiB，每段按 8 个 rank 切成 16 KiB，一步搬一块，一共 14 步；channel 之间不同步。
</aside>

<!-- v -->

### 对端怎样知道数据到了：三种协议

![同一份 120 B 数据在三种协议下的摆法：Simple 占 120 B 另加计数器，LL 占 240 B，LL128 占 128 B](/img/in-post/nccl-architecture-protocol-cells.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /nccl-architecture-execution-how-one-all-reduce-runs.html 第六章。Simple 写完整块、过内存屏障再加计数器，效率接近 100%、延迟最高；LL 每 8 字节数据配 8 字节标记，一次 16 字节原子写，效率 50%、延迟最低；LL128 每 128 字节留 8 字节标记，约 94%，依赖 NVLink 按顺序送达。
</aside>

<!-- v -->

### proxy 的三个游标：posted、transmitted、done

![发送侧一个 sub 的 posted、transmitted、done 逐步推进](/img/in-post/nccl-architecture-proxy-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /nccl-architecture-execution-how-one-all-reduce-runs.html 七.5，原文里这张图可以逐步播放。Tree + Simple（sliceSteps = 1），专用 buffer，base = 16、nsteps = 10，maxDepth = min(8, 16 / nsubs) = 8。proxy 先把 posted 推到 8，窗口满；GPU 先填 connFifo size 再写 tail = 17；proxy 看到 size ≠ −1 且 tail 前进才 isend；GPU 写到 tail = 24 后在 step 8 等 head；test 完成后 size 复位、done = 1、head = base + done = 17，slot 0 交回 GPU 装 step 8，slot 1 随后装 step 9。Ring + Simple 的 all_reduce 每次走 2 个 slot。
</aside>

<!-- v -->

### 强行 Ring 的代价

| 机器 | 消息 | 慢多少（模型值） | 损失的是 |
|---|---|---|---|
| 单机 H100 | 25 MiB / 1 GiB | 1.48 / 1.33 倍 | 带宽：放弃交换机累加 |
| 32 台 | 64 KB | 8.6 倍 | 延迟：510 步对 24 步 |
| 32 台 | 25 MiB / 1 GiB | 3.4 / 1.37 倍 | 延迟为主 |
| 没有 NVSwitch 的单机 | 任意 | 没有 | 本来就选 Ring |

<!-- v -->


### 常见误区

- 「设 `NCCL_ALGO` / `NCCL_PROTO` 是常规调优」——常是三年前留下的 env；先看 TUNING 日志与 nccl-tests 扫描，再写 tuner 配置

---

## 06 · PyTorch 的通信栈：三个「不一定」

**`wait()` 不是等通信完成，是当前 stream 等 end event；CPU 全程不停**

![async_op=True 时两条 stream、两个 event 与一个 Work](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-async-streams-events.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /pytorch-communication-stack-processgroupnccl-and-streams.html。重叠的来源与失效的来源是同一套编排。
</aside>

<!-- v -->

### 重叠成立，和它两种失效的样子

![重叠成立与两种失效的 GPU 时间线](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-overlap-timelines.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
三段的 kernel 长度完全一样，变的只是怎么排。第一段没人等；第二段是**当前 stream 等 NCCL stream**（`wait()` 放早了，CPU 侧看不出任何异常）；第三段是**CPU 等 GPU**（`.item()` 的同步拷贝，或显存碎片触发的 `cudaFree`），空洞更长，因为新 kernel 也发不出去。
</aside>

<!-- v -->

### `wait()` 插错 stream

![wait() 插错 stream：A 上发起、B 上等待](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-wait-wrong-stream.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
`wait()` 只往「调用它时的当前 stream」插等待。A 上发起、B 上 wait，A 上的 `t.add_` 和 NCCL kernel 同时写 `t`。在要用结果的那条 stream 上调 `wait()`。
</aside>

<!-- v -->

### GEMM 占满 SM 时，NCCL 等谁

![GEMM 占满 SM 时 NCCL kernel 什么时候能跑](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-sm-contention.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
block 不会被抢占，优先级只决定下一个空出来的 SM 给谁。`TORCH_NCCL_HIGH_PRIORITY=1` 让通信早完，代价是 GEMM 的尾部 straggler。示意图，非实测。
</aside>

<!-- v -->

### async 期间动 `t`：哪种会出错

![async all_reduce 期间动 t 的三种情形](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-modify-t-cases.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
`async_op=True` 到 `wait()` 之间，`t` 归 NCCL stream。只读也不行；`del t` 安全是因为 shelf 持有引用。
</aside>

<!-- v -->

### 同步 2.34 ms，异步 1.46 ms

![同一次 all_reduce 与 GEMM：同步要 2.34 ms，异步要 1.46 ms](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-sync-async-timeline.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-communication-stack-processgroupnccl-and-streams.html 四.4。25 MB 跨机 all_reduce 的带宽项约 875 µs，一个 8192³ 的 BF16 GEMM 约 1.46 ms。同步模式排在同一条 stream 上，两段相加；异步模式各在一条 stream 上，通信藏在计算后面。按典型值推算。
</aside>

<!-- v -->

### async all_reduce 逐时刻：两条 stream 与块 B 的持有者

![async all_reduce 时 CPU、当前 stream、NCCL stream 与块 B 持有者的逐时刻变化](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-stash-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-communication-stack-processgroupnccl-and-streams.html 四.3，原文里这张图可以逐步播放。块 B = 0x7f3a00000000、4 MB。all_reduce 返回时 B 有 3 个持有者：t、work（`outputs_`）、shelf；`del t` 后剩 2 个，u 拿到另一块 C。`wait()` 先在当前 stream 上插对 end event 的等待，再清空 shelf，剩 work 1 个；`del work` 后 B 才回池，v 拿到 B，v.fill_ 排在屏障后，NCCL kernel 完成才执行。
</aside>

<!-- v -->

### 推理为什么绕开 ProcessGroupNCCL

![PyNccl 与 ProcessGroupNCCL 的一次 all_reduce：少走了哪几步](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-pynccl-vs-pg.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
70B、TP=8 的 decode 每 token 160 次 16 KB 的 all_reduce，全是 α；每次少几步 host 开销就是每 token 少约 0.5 ms（非实测）。
</aside>

<!-- v -->

### 数字

| 量 | 数 |
|---|---|
| watchdog | 每 1 s 查一遍；超时默认 10 分钟；发现的 rank 自己写 Flight Recorder，等 15 s 后退出，不通知别的 rank |
| DDP bucket 25 MiB | 节点内带宽项约 97 µs、跨机约 875 µs |
| 1000 个 25 KB 各做一次 vs 合并一次 | 延迟项差 1000 倍——bucket 存在的理由 |

<!-- v -->


### 常见误区

- 「`work.wait()` 阻塞 CPU 到通信完成」——CPU 只在 `TORCH_NCCL_BLOCKING_WAIT`、barrier、显式 synchronize 时阻塞
- 「trace 里 NCCL kernel 很长 = 带宽不够」——本 rank 先到、在自旋等别人；**kernel 最短的是最晚到的 straggler**

---

## 07 · 通信调优与排障（上）：慢在哪一层

**左端看 α、右端看 β；一次只改一处，比整条曲线**

![ring 模型下的 busbw 曲线：延迟主导区、拐点区、带宽主导区，以及 α 翻倍、β 减半、中段凹陷三种偏差的形状](/img/in-post/nccl-tests-tuning-and-debugging-hangs-busbw-curve.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
原文 /communication-tuning-finding-the-slow-layer-with-nccl-tests.html。慢从下往上查：先硬件上限，再 NCCL 拿到多少，最后框架有没有浪费。8×H100 节点内拐点约 9 MB（Ring，β≈370；开 NVLS 约 12 MB）、64 卡跨机约 92 MB（α≈3.9 µs、β≈370），到 90% 平台约 9 倍拐点。讲的时候务必点一句口径：α 是每跳（NCCL 另有整次调用的 baseLatencies），β 是 ring 上每一跳的总带宽，跨机时等于整节点网卡之和（8 张 NDR 是 400 GB/s），不是一张网卡的 50；两节点选 Tree 时打印值可以超过它。
</aside>

<!-- v -->

### 参考线与参数优先级

| 参考线 | 值 |
|---|---|
| 8×H100 节点内 all_reduce busbw | 350–480 GB/s（Ring 约 360–375、NVLS 约 470–482） |
| 2 节点 ×8 H100 NDR，跨机 busbw | 330–470 GB/s（ring 的上限是 8 张网卡合计 400，选 Tree 时可超过） |
| 拐点与平台 | 8×H100 节点内约 9 MB（Ring）、64 卡跨机约 92 MB；到 90% 平台约 9 倍拐点 |
| 参数优先级 | env > `NCCL_CONF_FILE`（未设时读 `~/.nccl.conf`，二选一）> `/etc/nccl.conf` > 代码默认值 |

<!-- v -->

### 跨机时 α 取平均：7 跳 NVLink 配 1 跳网络

![两台机器一圈 16 跳：7 跳 NVLink 配 1 跳网络](/img/in-post/communication-tuning-two-node-ring-hops.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /communication-tuning-finding-the-slow-layer-with-nccl-tests.html 第四章。(7 × 3 + 10) / 8 ≈ 3.9 µs；机器内约 370 GB/s，比网络的 400 还窄，所以 β 取 370。典型参数，非实测。
</aside>

<!-- v -->

### 跨机 ring 的 busbw 上限 = 整节点网卡之和

![跨机 ring all_reduce：每节点出网卡的字节与 busbw 上限](/img/in-post/nccl-tests-tuning-and-debugging-hangs-hier-bytes.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
每条 ring 在节点边界过一次网卡，每节点出网卡 2(n−1)/n · S，正好和 busbw 的校正系数约掉。8 张 NDR 是 400 GB/s，打掉协议开销通常 330–370；公开数据里的 469 是两节点选了 Tree，每节点只发约 S。
</aside>

<!-- v -->


### 常见误区

- 「reduce_scatter 比 nccl-tests 基线慢两成，是 NCCL 慢」——TP 占满节点时 DP / PP / CP 共用一张网卡，窗口下限是字节总和 / β
- 「容器里 NCCL 初始化失败，设 `NCCL_SHM_DISABLE=1`」——proxy 的操作池也在 `/dev/shm`，Docker 默认 64 MB 不够，要 `--shm-size=1g`

---

## 08 · 通信调优与排障（下）：找出没到的 rank

**报错的是在等的 63 个 rank，出问题的那个一声不响**

![63 个 rank 的队列里都有一项，唯独 rank 5 是空的](/img/in-post/communication-debugging-rank-queues.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /communication-debugging-finding-the-missing-rank-with-flight-recorder.html 第二章。rank 5 在存 checkpoint，手里没有未完成的集合通信，watchdog 没有东西可判；其余 63 个在下一次 all_reduce 上等满 10 分钟，各自写 dump、等 15 s、退出。kernel 自旋无超时，唯一计时器是 c10d 的 watchdog。
</aside>

<!-- v -->

### hang 的六类

| hang 类型 | 各 rank 最后一次操作 |
|---|---|
| A 形状或 dtype 不一致<br/>B 调用顺序 / 次数不一致<br/>C send / recv 不配对<br/>D 两个 communicator 交叉等待 | **不一致**——Flight Recorder 对齐 `collective_seq_id` 找出谁 |
| E 某 rank 崩了或卡在非通信代码<br/>F 网络或硬件真的断了 | 一致——看进程数、dmesg 与 py-spy |

<!-- v -->

### 六类 hang：4 个 rank 各停在哪里

![六类 hang：4 个 rank 各停在哪里](/img/in-post/nccl-tests-tuning-and-debugging-hangs-six-hangs.svg){: style="max-height: 440px"}

<!-- v -->

### 每样工具什么时候能用

![从卡住到进程退出：每样工具什么时候能用](/img/in-post/communication-debugging-tool-window.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /communication-debugging-finding-the-missing-rank-with-flight-recorder.html 第四章。py-spy、gdb、ncclras（默认端口 28028）、调试服务 torch.distributed.debug（默认端口 25999，要提前在脚本里打开）都不用等超时；进程退出以后只剩 Flight Recorder 的文件。
</aside>

<!-- v -->

### 按序号对齐：三种一眼能认的样子

![把各 rank 的记录按序号对齐：三种一眼能认的样子](/img/in-post/communication-debugging-fr-align-grid.svg){: style="max-height: 440px"}

<!-- v -->

### rank 2 少调一次：账本、hang 与 fr_trace 配对

![rank 2 少调一次 all_reduce：Flight Recorder 账本、hang、dump 与 fr_trace 配对](/img/in-post/nccl-tests-tuning-and-debugging-hangs-fr-skip-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /communication-debugging-finding-the-missing-rank-with-flight-recorder.html 第五章。seq 4 = [1M]、5 = [2M]、6 = [3M]；rank 2 跳过 [2M]，它的 [3M] 记在 seq 5。NCCL kernel 不带序号，三个 [2M] 与 [3M] 配成第 5 次，字节数对不上，全体自旋；10 分钟后各 rank 超时，各写各的 dump。fr_trace 从 rank 0 的第一条起按 `collective_seq_id` 找对手：seq 4 FULLY_MATCHED，seq 5 SIZE_OR_SYNTAX_MISMATCH，culprit = rank 2，之后不再配对。每次都是 [1M] 时一路配对成功（数据已错位），到 seq 7 rank 2 缺条目才 hang。
</aside>

<!-- v -->

### 判别树：先数进程，再比 Flight Recorder

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
flowchart LR
    S["<b>watchdog 报 timeout</b><br/>先收齐进程数、py-spy、FR dump、NCCL WARN、dmesg"]
    S --> Q1{"进程数够吗"}
    Q1 -->|"少了"| E1["<b>类 E：崩溃</b>"]
    Q1 -->|"都在"| Q2{"各 rank 的 FR 记录一致吗"}
    Q2 -->|"同序号、都未完成"| F1["<b>类 F：网络或硬件</b>"]
    Q2 -->|"报 MISMATCH"| AB["<b>类 A / B：形状或次数不一致</b>"]
    Q2 -->|"少一条、末条 completed"| E2["<b>类 E：卡在通信之外</b>"]
    Q2 -->|"p2p 找不到配对"| C2["<b>类 C：send / recv 不配对</b>"]
    Q2 -->|"停在不同 PG"| D2["<b>类 D：多 communicator 交叉</b>"]
```

<aside class="notes" markdown="1">
第一层就是"所有 rank 都在等同一个不存在的东西，还是有一个 rank 在等别的东西"：前者查基础设施，后者查代码。</aside>

<!-- v -->


### 常见误区

- 「所有 rank 停在 all_reduce 是 NCCL 的 bug」——任何一个 rank 掉队，其余在等的都会 timeout
- 「把 timeout 调大就好」——它只是计时器，checkpoint、数据加载卡住也算在里面
- 「每个 rank 都有 dump」——掉队的 rank 可能没有，缺的那份就是线索

---

## 09 · 推理侧的通信（上）：省的是等待

**14 次握手 → 2 次 → 0 次：多读字节，换少等几次**

![两本账：梯度 bucket 与 decode 的 all_reduce 时间各由什么决定](/img/in-post/inference-communication-two-books.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /inference-communication-small-all-reduce-bypassing-nccl.html。8 卡 TP decode 每层两次 128 KB（8 × 8192 × 2 B）的 all_reduce，搬数据只要 0.5 到 2 µs，其余全是固定开销。custom all-reduce 把 NCCL ring 的 14 次握手变成 2 次，FlashInfer 用 NVSwitch 多播连这 2 次也不要。对照的是 NCCL 默认的 ring，数字按调优常数推算，不是实测。
</aside>

<!-- v -->

### 17 µs 与 10 µs：时间花在哪

![8 卡 128 KB all_reduce：NCCL 与 custom all-reduce 的时间各花在哪几段](/img/in-post/inference-communication-nccl-vs-custom-time.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
decode 每层两次一百多 KB 的 all_reduce，主要是固定开销和串行握手。NCCL 是 6.6 + 14 × 0.6 + 1.6 ≈ 17 µs；custom AR 是 6.6 + 2 次 barrier 1.2 + 读 7 份数据 2.0 ≈ 10 µs。省的是握手次数，读的字节反而更多。全部是模型推算，非实测。
</aside>

<!-- v -->

### flag 同步：start 与 end 为什么要两组

![custom all-reduce 的 flag 同步：barrier_at_start 与 barrier_at_end](/img/in-post/inference-communication-flag-barrier-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /inference-communication-small-all-reduce-bypassing-nccl.html 三.2，原文里这张图可以逐步播放。world_size = 4、block 0，进入时 _flag = 6：start 用 7、end 用 8。每个 rank 写一行、读一列；rank 2 迟到时其余三列卡在残留的 5。rank 0 先进 barrier_at_end 写 8：若与 start 共用数组，会把 rank 2 还没读到的 7 盖成 8，rank 2 永远自旋，所以要两组计数器。一次调用 _flag 加 2，start 里残留的是 f − 2。
</aside>

<!-- v -->

### FlashInfer one-shot：数据到了就是信号

![FlashInfer one-shot：4 张卡各写一次多播地址，在自己显存的接收区里等齐后相加](/img/in-post/inference-communication-fi-oneshot-slots.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /inference-communication-small-all-reduce-bypassing-nccl.html 第四章。写一次多播地址，交换机送到每张卡的接收区；接收区事先填成 −0.0，变了就说明数据到了，不用单独交换 flag。消息更大时，PyTorch 对称内存让交换机把和算好再返回。
</aside>

<!-- v -->

### 每次调用由谁做：按消息大小

![按消息大小看 TP all_reduce 落到哪个后端（8×H100）](/img/in-post/inference-communication-backend-by-size.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /inference-communication-small-all-reduce-bypassing-nccl.html 第五章。八个后端按固定顺序判断接不接。8 卡 H100、vLLM 0.35.0 默认：128 KB 以内 FlashInfer one-shot，到 512 KB two-shot，到 64 MB torch 对称内存，再大 PyNccl。custom all-reduce（8 卡 < 256 KB）在 FlashInfer 用不了或开了 VLLM_BATCH_INVARIANT 时接手。紧跟 RMSNorm 的 all_reduce 默认融合成一个 kernel，不经过这条链。
</aside>

<!-- v -->


### 要点与误区

- 不能用在梯度同步上：消息小、一台机器、地址固定、只求和、出错就重启，五个前提一条都不满足
- 「vLLM 的小消息都走 custom all-reduce」——8 卡 H100 默认先归 FlashInfer，看启动日志里实际启用的后端

---

## 10 · 推理侧的通信（下）：KV cache 跨机传输

**4096 token 是 1.25 GiB：8 张网卡 3.4 ms，挤到一张 27 ms**

![KV 传输的账：8 张网卡并行 3.4 ms，挤到一张 27 ms](/img/in-post/inference-communication-kv-transfer-budget.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /inference-communication-kv-cache-transfer-across-machines.html。Llama-3-70B 每 token 320 KB，TP8 每 rank 160 MiB，一张 400 Gb/s 网卡约 3.4 ms，不到 prefill 本身的 3%。纯 β 的点对点账。
</aside>

<!-- v -->

### 为什么不用 NCCL

![为什么 KV 传输不用 NCCL：成员变化与失败隔离](/img/in-post/inference-communication-why-not-nccl.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第四章。对端随时变、不求和、不能打扰正在跑的计算、出错不能连累别的请求，四条 NCCL 都做不到，单边 RDMA 都满足。
</aside>

<!-- v -->

### 两边卡数不同：按 KV head 对应

![异构 TP 下的 KV head 映射（8 个 KV head）](/img/in-post/inference-communication-kv-head-mapping.svg){: style="max-height: 440px"}

<!-- v -->

### 一个请求从头到尾：decode 侧来读

![NixlConnector 一个请求的生命周期：1～3 握手，4～7 prefill，8～17 decode 侧读取、通知、开始生成](/img/in-post/inference-communication-nixl-request-timeline.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第五章。默认 pull：decode 侧 READ，读完自动通知，prefill 侧数够所有读的 rank 才释放；没有心跳则 30 s 租约到期收回。也可以由 prefill 侧来写（push）：NixlPushConnector 或 MooncakeConnector。
</aside>

<!-- v -->


### 传得慢，先查什么

- 走了哪条路：UCX 退到 `tcp` / `cuda_copy`、经主机内存中转，都不报错，只是慢
- 每张卡是不是用了自己的网卡（`topo -mp`、`UCX_NET_DEVICES`）
- 对照 `ib_write_bw --use_cuda`：低一两成正常，低一倍以上就是走错了路

---

## 11 · MoE 的通信：网卡带宽与发起速率

**decode 逐份直写 = 1024 条 7.4 KB 消息——IBGDA 让 warp 自己发**

| 量 | 数 |
|---|---|
| 每 token | FP8 dispatch 59 KB、BF16 combine 115 KB |
| 跨节点比例 | 1 − 1/N |
| 去重份数 $$N(1-(1-1/N)^k)(1-1/N)$$ | 7 → 4.6 → 3.2 |
| prefill 一层 | 5.6–12.5 ms |
| decode 一层 | 理论 429 µs、DeepEP README 487 µs；3/4 是字节、40–60 µs 是 α |

<aside class="notes" markdown="1">
原文 /moe-communication-all-to-all-deepep-and-gpu-initiated.html。
结论原文：通信矩阵由路由决定、每步不同、最慢的 rank 决定时间；prefill **按节点去重**把网卡上的份数从 7 压到 3.2；decode 逐份直写是 1024 条 7.4 KB 的消息，**CPU proxy 给不了发起速率，IBGDA 让 warp 自己写 WQE 与 doorbell**。
</aside>

<!-- v -->

### 一个 token 的来回：网卡上一个节点只走一份

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 150}}}%%
flowchart LR
    A["<b>router + 写发送 buffer</b><br/>每 token 选 k 个专家<br/>FP8 转换、按目标分段"]
    B1["<b>同节点</b><br/>远程写对端<br/>channel 队列"]
    B2["<b>跨节点</b><br/>一次 RDMA WRITE<br/>最窄的一段"]
    F["<b>对端同号 GPU</b><br/>再经 NVLink<br/>转发给目标卡"]
    E["<b>recv_x → GEMM</b><br/>最慢的 rank<br/>决定整层"]
    C["<b>combine 回来</b><br/>转置的矩阵<br/>BF16"]
    A --> B1 --> E
    A --> B2 --> F --> E
    E --> C
```

<aside class="notes" markdown="1">
「网卡上一个节点只走一份」就是 7 → 3.2 那笔账的机制：先 RDMA 到对端节点的同号 GPU，再由它 NVLink 分发，剩下两跳落在快 9 倍的链路上。

细节：发起网卡那一跳的是 CPU proxy（NCCL）或 warp 自己（DeepEP 的 normal 与 low-latency kernel，都经 NVSHMEM 的 IBGDA）；跨节点只传一份、由对端同号 GPU 按 SourceMeta 转发，是「网卡上一个节点只走一份」的来源；各 rank 收到的 token 数不同，combine 复用 dispatch 的 handle。
</aside>

<!-- v -->

### channel 队列：发送方推 tail，接收方推 head

![NVLink channel 队列的 head / tail：8 个槽、每批 3 个 token 的逐步过程](/img/in-post/moe-communication-nvl-queue-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /moe-communication-all-to-all-deepep-and-gpu-initiated.html 四.3，原文里这张图可以逐步播放。缩小为 8 个槽、每批 3 个（真实 8 rank 配置每批 6、容量 256）：发送方读 head = 0、写槽 0–2、tail = 3；接收方读到 tail = 3，拷到 recv_x[10..12]（10 = rank_prefix_matrix 的 4 + channel_prefix_matrix 的 6），head = 3；发送方再写到 tail = 9（槽 6、7、0 回绕），已用 6、空位 2 < 3 自旋；接收方取走 6 个、head = 9，发送方继续。tail 是 release / acquire，head 只用 relaxed 写回。
</aside>

<!-- v -->

### LL dispatch：计数随数据走

![LL dispatch 的计数随数据走：领槽号、完成计数器到 2·TAG、发 −n−1、接收方解码](/img/in-post/moe-communication-ll-count-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /moe-communication-all-to-all-deepep-and-gpu-initiated.html 五.2，原文里这张图可以逐步播放。rank 0 的 3 个 token、top-2：atomicAdd 领槽号，写进对端 [本地专家][src][槽]；完成计数器 = TAG + (TAG − sum) + 每条 +1，到 2048 = 2·TAG 才发计数，由负责该专家的 warp group 发、只等本专家。e0、e1、e2、e3 发 2、0、3、1 个，写 −3、−1、−4、−2；接收方读到 −4 解出 3，atomicAdd packed_recv_count 领起点 0；−1 表示「到了，但 0 个」。
</aside>

<!-- v -->

### IBGDA：warp 占 WQE、按序提交、批量敲门铃

![IBGDA：warp 占 WQE 槽、按序提交、每 4 条消息敲一次门铃](/img/in-post/moe-communication-ibgda-doorbell-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /moe-communication-all-to-all-deepep-and-gpu-initiated.html 五.4，原文里这张图可以逐步播放。warp A、B 原子加 resv_head 领 WQE 0、1；B 先写完也要等 A 把 ready_head 推到 1。message 0–2 不敲门铃，message 3 时 (3 + 1) % 4 = 0：atomicMax prod_idx → 4、写 DBR、写 BF 门铃，网卡经 PCIe 取 WQE 0–3。message 4 不敲，随后的计数 AMO 占 WQE 5、必定 post，prod_idx → 6，一次门铃把 4、5 一起交出。
</aside>

<!-- v -->


### 要点

- NCCL 的 all_to_all 在 decode 不够用：先交换份数、CPU 等一次，录不进 CUDA Graph；发送都由一个 CPU 线程提交
- DeepEP V2 把 normal 与 low-latency 合成一个接口，底座换成 NCCL 的 GIN
- vLLM 的 `auto` 不会选 DeepEP：多台机器要自己指定

<!-- v -->


### 常见误区

- 「MoE 的 decode 通信是纯延迟问题」——EP=64 时 6.6 MB 过单向 50 GB/s 的网卡本身就要 132 µs；瓶颈是发起速率

---

## 两本账在各篇里

| 篇 | 带宽的账 β | 延迟的账 α |
|---|---|---|
| 01 | ring 带宽项与 n 无关 | 延迟项随 n 线性；拐点 nαβ |
| 02 | 单向 450 GB/s、PCIe 78% | 路径等级 PIX / PXB / SYS |
| 03 | 上限 min(NIC, PCIe) | IB 单向约 1 µs；0 拷贝 |
| 04、05 | LL 50% / LL128 94% / Simple 100% | ring 510 步 vs tree 24 步 |
| 06 | bucket 25 MiB | 1000 次 vs 1 次差 1000 倍 |
| 07 | 曲线右端、参考线 | 曲线左端 |
| 09、10 | KV 传输 3.4 ms | 握手 14 → 2 → 0 次 |
| 11 | prefill 去重 7 → 3.2 | decode 发起速率 |

<aside class="notes" markdown="1">
08（卡住与出错）不算账，查的是谁没到。
</aside>

---

## 常见误区

- 「通信慢就换更快的网卡」——先判断消息在拐点哪一侧
- 「algbw 能和硬件带宽比」——用 busbw
- 「H100 的 NVLink 是 900 GB/s」——单向 450
- 「拓扑是 PIX 所以 P2P 一定快」——ACS / IOMMU 可能重定向
- 「RDMA 不开 GDR 也差不了多少」——主机内存带宽顶住
- 「Ring 是 all_reduce 的最优算法」——只在带宽账上
- 「`work.wait()` 阻塞 CPU」——只是 stream 等 event
- 「NCCL kernel 很长 = 带宽不够」——是在等 straggler
- 「所有 rank 停在 all_reduce 是 NCCL 的 bug」——找没到的 rank
- 「MoE decode 通信是纯延迟问题」——3/4 是字节，瓶颈是发起速率
{: .fragments}

---

## 带走这几条

| 篇 | 一个公式 / 一个数 |
|---|---|
| 01 | $$T_{ring} = 2(n-1)\alpha + \frac{2(n-1)}{n}\frac{S}{\beta}$$；$$S^* = n\alpha\beta$$ |
| 02、03 | NVLink 单向 300 / 450 / 900；NDR 50；拷贝 2 / 1 / 0 次 |
| 04、05 | T = lat + S / (1000 × bw)；LL 50% / LL128 94% |
| 06 | `wait()` 是 stream 等 end event；watchdog 10 分钟 |
| 07、08 | 左 α 右 β，90% 平台 ≈ 9 倍拐点；找没到的 rank |
| 09、10 | 128 KB 约 17 → 10 µs（模型推算）；KV 320 KB / token |
| 11 | 去重 7 → 3.2；decode 487 µs，3/4 是字节 |

---

## 下一步

- **往上**：《大规模训练工程》——这些原语怎么组成 DP / TP / PP / EP；《大模型推理系统揭秘》——TP decode 的 all_reduce 后端与 PD 分离的 KV 传输
- **往下**：《GPU Kernel 工程》——通信 kernel 也是 kernel
- **实践**：comm-probe 在任何新机器上跑一遍
- 原文总纲：`/communication-and-interconnect-for-ai-infra.html`；通关自测在系列总结
