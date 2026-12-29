---
layout: post
series: communication-and-interconnect
title: "通信与互联（09）：系列总结与通关自测"
subtitle: "Communication and Interconnect: Series Recap and Final Self-Test"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
date: 2026-07-03 20:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：随正文升到 PyTorch 2.16.0、NCCL 2.32.3、vLLM 0.35.0（《NCCL 架构》《推理侧的通信》两篇仍是原版本）。变了的结论：communicator 在建组时创建；watchdog 每 1 s 一轮、没有 heartbeat；跨机 busbw 上限是整节点网卡之和，64 卡拐点约 92 MB。

八篇正文回答了一个问题：**一次 all_reduce 从调用到完成，数据在 PCIe、NVLink、InfiniBand 上是怎么流动的，为什么有时候是带宽的问题、有时候是延迟的问题**。[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)造尺子（α-β 模型与 ring 的推导），[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)与[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)给尺子填上真实刻度（链路带宽、拓扑等级、RDMA 的三条路径），[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)讲 NCCL 如何在这些刻度上做决定，[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)讲 PyTorch 如何使用 NCCL 而不浪费它，[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)把前五篇变成一条曲线和一棵决策树，[《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)与[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)把同一套方法用到推理的 decode TP、PD 分离和 MoE 的 all_to_all 上——那里 NCCL 不再是答案，绕开它的三种办法各自付了什么代价。

本文不讲新内容，做三件事：把八篇压成一张表与八段回顾，把贯穿八篇的几条线拎出来，然后给一套三段式的通关自测——判断与计算、跨篇综合、面试题。各篇末尾的自测检验的是"这一篇读懂了没有"，这里检验的是"八篇能不能连起来用"：面对一次慢的或卡住的通信，能不能先算出理论值、再说出数据走了哪条路、再指出问题在哪一层。

> **读完这八篇，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是"读过"还是"掌握"了？[^q2]**

下图是整个系列，箭头是**推导或前置上的依赖**（箭头尾端的结论被箭头头端当作前提），不是阅读顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 205}}}%%
%% 图：通信与互联系列全景：先造 α-β 尺子，再给 β 与 α 填数，汇合到 NCCL
flowchart TB
    N1["<b>01 集合通信原语与代价模型</b><br/>• 造一把尺子：$$T = \alpha + S/\beta$$<br/>• α-β 模型与 ring all_reduce 的推导"]
    N1 --> N2["<b>02 硬件互联</b><br/>给 $$\beta$$ 填上真实数字：PCIe / NVLink / IB"]
    N1 --> N3["<b>03 RDMA 与 GPUDirect</b><br/>给 $$\alpha$$ 填上真实数字：绕过 CPU"]
    N2 & N3 --> N4["<b>04 NCCL 架构</b><br/>在探测到的拓扑上选 ring / tree、channel、协议"]
    N4 --> N5["<b>05 PyTorch 的通信栈</b><br/>• ProcessGroupNCCL<br/>• stream<br/>• 重叠"]
    N5 --> N6["<b>06 nccl-tests、调优与排障</b><br/>把前五篇变成一条曲线与一棵决策树"]
    N4 & N5 --> N7["<b>07 推理侧的通信</b><br/>• custom all-reduce<br/>• KV 传输"]
    N4 & N5 --> N8["<b>08 MoE 的通信</b><br/>• all-to-all<br/>• DeepEP<br/>• GPU 发起"]

```

## 一、总览：系列回答的问题与主线

系列的主张是：**每一次通信都在算两本账——带宽的账与延迟的账——分清在算哪本账，才知道该换算法、该换硬件、还是什么都不用换**。带宽的账看链路速率、算法的带宽效率、协议的有效载荷比例；延迟的账看步数、握手次数、kernel 启动、proxy 线程的响应，到 MoE 的 decode 还要加上一项发起速率。八篇用同一个四段法（算一算 → 看一看 → 测一测 → 比一比）在各自的层上把两本账各算一遍，并留下一套能在任何新机器上跑一遍的诊断工具集 comm-probe。

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 公式 |
|---|---|---|---|
| [第一篇：集合通信原语与代价模型](/collective-communication-primitives-and-cost-model.html) | 8 卡 1 GB 的 all_reduce 在 25 GB/s 链路上要多久？64 KB 呢？为什么一个对带宽敏感、一个对延迟敏感？ | $$T = \text{步数} \times \alpha + \text{每 rank 字节数} / \beta$$；ring 的带宽项与 $$n$$ 无关、延迟项随 $$n$$ 线性增长，拐点 $$S^* = n\alpha\beta$$ 把消息分到两本账 | $$T_{\text{ring}} = 2(n-1)\alpha + \frac{2(n-1)}{n}\frac{S}{\beta}$$<br/>1 GB 约 70 ms（延迟 0.2%）、64 KB 约 145 µs（带宽 3%）<br/>busbw = algbw × $$\frac{2(n-1)}{n}$$<br/>8 卡 IB 拐点约 2 MB<br/>tree $$2\lceil\log_2 n\rceil$$ 步 |
| [第二篇：硬件互联](/hardware-interconnect-pcie-nvlink-and-topology.html) | `NV12` / `PIX` / `SYS` 各意味着什么带宽和路径？NCCL 为什么给 GPU0 选 NIC0 不选 NIC4？ | 节点内三个量级（NVLink 几百 GB/s、PCIe 与网卡几十、跨 socket 个位数到几十）<br/>`nvidia-smi topo -m` 的六个等级就是 NCCL 决策的输入<br/>选网卡的规则是带宽最大、其次路径最近 | NVLink 单向 A100 300 / H100 450 / Blackwell 900 GB/s（厂商 600 / 900 / 1800 是双向合计）<br/>PCIe x16 单向 3.0 / 4.0 / 5.0 ≈ 16 / 32 / 64 GB/s<br/>HDR 25、NDR 50 GB/s<br/>网卡速率约为 PCIe 链路的 78%<br/>整机 NVLink 容量是网卡总带宽的 9 倍 |
| [第三篇：RDMA 与 GPUDirect](/rdma-and-gpudirect.html) | 显存到对端显存，走 TCP、RDMA 无 GDR、RDMA + GDR，各几次拷贝、走哪些 PCIe 链路、上限多少？ | TCP 每端 2 次拷贝、主机内存每字节访问 4 次、原理上跑不满 400 Gb/s<br/>RDMA 无 GDR 1 次拷贝<br/>RDMA + GDR 0 次拷贝、PCIe switch 内一跳，上限 min(NIC, PCIe) | H100 / PCIe 5.0 / NDR = 50 GB/s，A100 / PCIe 4.0 / HDR = 25 GB/s，A100 配 NDR 被卡在 32 GB/s<br/>延迟 IB 与 RoCE 单向都约 1 µs（往返约 2 µs）、TCP RTT 约 20–50 µs<br/>`NCCL_NET_GDR_LEVEL` 默认 `PXB`<br/>`NCCL_IB_TIMEOUT=20` → 4.3 s × 7 次 ≈ 30 s 后 status=12 |
| [第四篇：NCCL 架构](/nccl-architecture-topology-channels-algorithms-and-protocols.html) | 同一次 8 卡 all_reduce，NCCL 为什么在 NVSwitch 机上选 NVLS + Simple、NVLink 机上选 Ring + LL128、PCIe 机上只剩 Simple / LL、32 节点选 Tree 或 NVLSTree？强行 Ring 付出什么？ | 决策全部在 `ncclCommInitRank` 里做完（拓扑 → 路径 → 图搜索 → channel → 调优表），`ncclAllReduce` 只查表；调优表就是 α-β 模型按算法 × 协议 × 拓扑分别算出的 lat 与 bw | $$T = \text{lat} \times \text{latCount} + S / (1000 \times \text{bw})$$<br/>LL 50%、LL128 约 94%、Simple 接近 100%<br/>LL128 节点内要 NVLink，跨机要网卡不过 CPU<br/>32 节点 ring 510 步 vs tree $$2 \times (7 + 5)$$ 步<br/>强行 Ring：NVSwitch 1 GB 慢约 1.3 倍、32 节点 25 MB 慢 2.2 倍、64 KB 慢 8.6 倍 |
| [第五篇：PyTorch 的通信栈](/pytorch-communication-stack-processgroupnccl-and-streams.html) | `async_op=True` 返回时通信开始了吗？`wait()` 返回时完成了吗？期间改 `t` 会怎样？ | 三个"不一定"换成 stream 与 event 的精确陈述：NCCL stream 等当前 stream 的 event，`wait()` 是当前 stream 等 end event，CPU 全程不停；重叠的来源与失效的来源是同一套编排 | communicator 建组时创建<br/>watchdog 每 1 s 查一遍、超时默认 10 分钟，写 dump 后再等 15 s 退出<br/>25 MB bucket 节点内约 97 µs、跨机约 875 µs 带宽项<br/>1000 个 25 KB 各做一次 vs 合并一次：延迟项 1000 倍差<br/>DDP bucket 25 MiB |
| [第六篇：nccl-tests、调优与排障](/nccl-tests-tuning-and-debugging-hangs.html) | 64 卡任务第 3000 步 hang 在 all_reduce：是谁、是哪一次、为什么等到 timeout 才暴露？ | 曲线左端看 α、右端看 β、拐点 $$S_{\text{knee}} = n\alpha\beta$$<br/>hang 分六类，前四类各 rank 最后一次操作不一致、后两类一致<br/>Flight Recorder 按 `collective_seq_id` 对齐给出 culprit | 到 90% 平台约 $$9\,S_{\text{knee}}$$<br/>8×H100 节点内拐点约 9 MB（Ring）、64 卡跨机约 92 MB<br/>参考线 8×H100 单机 350–480 GB/s、2 节点 ×8 H100 NDR 跨机 busbw 330–470（ring 的上限是整节点网卡之和 400，两节点选 Tree 时可以超过）<br/>参数优先级 env > `NCCL_CONF_FILE` > `~/.nccl.conf` > `/etc/nccl.conf`<br/>kernel 自旋无超时，唯一计时器是 c10d 的 watchdog |
| [第七篇：推理侧的通信](/inference-communication-custom-all-reduce-and-kv-transfer.html) | 8 卡 TP decode 每层两次 128 KB 的 all_reduce，按模型 NCCL 约 17 µs、custom all-reduce 约 10 µs，7 µs 省在哪？为什么不能用在梯度同步上？ | decode TP 是纯 α 的账：省的是同步，14 步握手 → 2 次 barrier；kernel 启动两边一样（这组对照的前提是传统 NCCL ring，未开对称内存）；KV 传输是纯 β 的点对点账，单边 RDMA 比 NCCL 更自然 | 128 KB = 8 × 8192 × 2 B<br/>NCCL Ring + LL 模型 6.6 + 14 × 0.6 ≈ 15 µs<br/>custom AR 最多 36 个 block、8 卡 < 256 KB one-shot、上限 8 MB、只能节点内<br/>开对称内存后 8 卡 custom AR 的优势区间只剩 (16 KiB, 128 KiB)<br/>Llama-3-70B 每 token KV 320 KB，4096 token 1.25 GiB，TP8 每 rank 160 MiB，400 Gb/s 约 3.4 ms |
| [第八篇：MoE 的通信](/moe-communication-all-to-all-deepep-and-gpu-initiated.html) | EP=64 跨 8 节点，一层 dispatch + combine 每 token 跨多少链路、搬多少字节、走几步？NCCL 的 all_to_all 为什么在 decode 不够用，DeepEP 怎么做到几百微秒？ | 通信矩阵由路由决定、每步不同、最慢的 rank 决定时间<br/>prefill 是网卡带宽的账（按节点去重把网卡上的份数从 7 压到 3.2）<br/>decode 是发起速率的账（DeepEP low-latency 逐份直写，1024 条 7.4 KB 消息，CPU proxy 给不了，IBGDA 让 warp 自己写 WQE 与 doorbell；NCCL 先按对端合并，约 224 次网络发送） | FP8 dispatch 59 KB / token、BF16 combine 115 KB<br/>跨节点比例 $$1 - 1/N$$<br/>去重份数 $$N(1 - (1 - 1/N)^k)(1 - 1/N)$$：7 → 4.6 → 3.2<br/>prefill 一层 5.6–12.5 ms<br/>decode 理论 429 µs、README 487 µs，其中 3/4 是字节、40–60 µs 是 α |

Table: 八篇的核心问题、结论与必记公式

正文之前的四篇前置篇不属于这条主线，它们讲正文默认读者熟悉的单机与网络基础：

| 前置篇 | 回答的问题 | 一句话结论 | 必记 |
|---|---|---|---|
| [机器：一台 GPU 服务器里的部件怎样协作](/gpu-server-how-the-parts-work-together.html) | 网卡怎样知道要发的数据在哪，发完了又怎样告诉 CPU？ | 驱动把地址写进主机内存里的描述符环、敲门铃，网卡自己 DMA；做完写回完成，发中断或被轮询 | 门铃是一次 MMIO 写<br/>设备 DMA 用总线地址<br/>同一块内存跨 socket 访问更慢（NUMA） |
| [操作系统：一个 rank 从启动到退出](/os-following-a-rank-from-launch-to-exit.html) | 网卡要读一块 buffer，为什么必须先把它锁住、注册？ | 网卡按物理（总线）地址 DMA、不处理缺页；不钉住的页会被换出或迁移 | 页表把虚拟页映射到物理页<br/>注册 = 钉住 + 把映射交给网卡<br/>IOMMU 按设备翻译总线地址 |
| [GPU：一个通信 kernel 从发起到完成](/gpu-following-a-communication-kernel-from-launch-to-completion.html) | 为什么多开一个 NCCL channel，同时跑着的 GEMM 就可能变慢？ | 一个 channel 是一个 block，驻留在一个 SM 上自旋到通信结束，多一个 channel 就少一个 SM 给 GEMM | A100 108 个 SM、H100 SXM 132 个<br/>NCCL 每个 block 最多 640 线程<br/>LL 一次 16 字节写里数据和 flag 各半 |
| [网络：一条 TCP 消息从发出到收到](/network-following-a-tcp-message-from-send-to-recv.html) | TCP 走一个来回要几十微秒，时间花在哪里，RDMA 省掉的是哪几段？ | 网络一跳空载约 1 µs，大头在两端主机的系统调用、拷贝、协议栈、中断与唤醒；RDMA 拿掉的就是这些 | MTU 1500 时每段 1448 字节，线速里 94.1% 是数据<br/>RTO 最少 200 ms<br/>TCP 同机房 RTT 20–50 µs |

Table: 四篇前置篇的问题、结论与必记

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：前置篇四篇一节，正文八篇各一节；核心问题、结论、必记、常见误解 |
| 三 | 贯穿八篇的四条线：两本账与拐点、谁来发起、拓扑等级与 GDR 的条件、绕开 NCCL 的三种办法 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 7 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 0. 前置篇：机器、操作系统、GPU 与网络

四篇前置篇各跟着一个对象走一遍：一块设备和 CPU 打交道的过程、一个 rank 进程的一生、一个通信 kernel、一条 TCP 消息。它们的核心问题和结论见上面的[前置篇表](#一总览系列回答的问题与主线)，下面只列读正文时最常用到的结论：

- **机器**：网卡、GPU 都是 PCIe 设备，CPU 写门铃下命令，设备自己 DMA 读写主机内存；GPU 和网卡在同一个 PCIe switch 下时可以 P2P，不经过 CPU（《硬件互联》《RDMA 与 GPUDirect》的前提）。
- **操作系统**：一个 rank 是一个进程，里面有 PyTorch 的 watchdog、NCCL 的 proxy 等线程；设备 DMA 的内存要钉住、注册；同机 rank 之间靠共享内存和传 fd 共享 buffer（《NCCL 架构》《PyTorch 的通信栈》的前提）。
- **GPU**：CPU 调用只是入队，stream 内保序、stream 间靠 event；一个 channel 一个 block、一个 block 占一个 SM；跨进程访问显存要导出句柄或 fd 再映射；LL 协议靠 16 字节写的原子性省掉 fence（《NCCL 架构》《推理侧的通信》的前提）。
- **网络**：`send` 返回不等于送到；连不上先分 refused 和 timed out；NCCL 的 bootstrap 走 `NCCL_SOCKET_IFNAME` 选中的网卡；ECMP 和 RSS 都按连接哈希，一条连接只走一条路、只用一个核（《RDMA 与 GPUDirect》《nccl-tests、调优与排障》的前提）。

**常见误解**："GPU-Util 100% 说明 GPU 在算"——通信 kernel 自旋等数据也是 100%。另一个："Socket 传输慢就是网卡慢"——单条 TCP 连接先受限于一个核，还要看 NCCL 挑中的是不是管理网口。

### 1. [第一篇：集合通信原语与代价模型](/collective-communication-primitives-and-cost-model.html)——α-β 模型与 ring all-reduce

**核心问题**：8 张卡做一次 1 GB 的 all_reduce，链路单向 25 GB/s，ring 算法理论上要多久？改成 64 KB 呢？这两个数字为什么分别对带宽和延迟敏感？

**结论**：任何集合通信由 $$n$$、$$S$$（上层决定）与 $$\alpha$$、$$\beta$$（底层决定）四个量描述，算法把 $$(n, S)$$ 变成"走几步、每步搬多少字节"，于是 $$T = \text{步数} \times \alpha + \text{每 rank 字节数} / \beta$$——前一项是延迟的账，后一项是带宽的账。ring all_reduce = reduce_scatter + all_gather，各 $$n - 1$$ 步、每步 $$S/n$$ 字节：带宽项 $$\to 2S/\beta$$ 与 $$n$$ 无关（大消息最优），延迟项 $$2(n-1)\alpha$$ 随 $$n$$ 线性增长（小消息、大规模失败）。两项相等的拐点 $$S^* = n\alpha\beta$$ 决定一个消息算哪本账：带宽侧换链路、多网卡有用；延迟侧只有减步数（tree 的 $$2\lceil\log_2 n\rceil$$）、降 α、合并有用。nccl-tests 的 algbw = $$S/T$$ 随 $$n$$ 变，busbw = algbw × 系数是唯一能与链路单向带宽直接比的数字。

**必记**：

- $$T_{\text{ring}} = 2(n-1)\alpha + \frac{2(n-1)}{n}\frac{S}{\beta}$$；8 卡、25 GB/s、α = 10 µs：1 GB 约 70 ms（延迟 0.2%），64 KB 约 145 µs（带宽 3%）。
- busbw 系数 = 每 rank 至少接收的字节：all_reduce $$\frac{2(n-1)}{n}$$，all_gather / reduce_scatter / all_to_all $$\frac{n-1}{n}$$，broadcast / reduce 1。
- 拐点：
  - 单消息 $$\alpha\beta$$，集合通信 $$n\alpha\beta$$
  - 8 卡 IB ring 约 2 MB
  - 链路越快拐点越大
- tree $$2\lceil\log_2 n\rceil$$ 步，朴素二叉树带宽只有 ring 一半，double binary tree 补回 $$2S/\beta$$；1024 卡 64 KB：ring 约 20 ms、tree 约 205 µs。
- 分层：节点间每网卡只扛 $$S/p$$，4 节点 32 卡快 4.8 倍；典型 α：IB 一步 5–20 µs、NVLink 2–5 µs（非实测）。

**常见误解**："换更快的网卡通信就会更快"——对延迟主导的小消息无效，拐点反而后移。另一个："busbw 超过链路带宽是测错了"——NVLS、两级算法下 ring 的系数不适用，超过是正常的。

### 2. [第二篇：硬件互联](/hardware-interconnect-pcie-nvlink-and-topology.html)——PCIe、NVLink、NVSwitch 与网络拓扑

**核心问题**：`nvidia-smi topo -m` 里 GPU0 到 GPU1 是 `NV12`、到 NIC0 是 `PIX`、到 NIC4 是 `SYS`。这三个词各自意味着什么带宽和什么路径？为什么 NCCL 会为 GPU0 选 NIC0 而不是 NIC4？

**结论**：节点内三种链路差一个量级：NVLink（经 NVSwitch 任意两卡全带宽，节点内 β 是常数）、PCIe（GPU 与网卡、CPU 之间）、跨 socket 的 UPI；节点间是 IB 或 RoCE。PCIe 是树：同 switch 下的 P2P 在 switch 内转发（`PIX` / `PXB`），经 root complex（`PHB` / `NODE`）打折且可能不支持，跨 socket（`SYS`）最差；ACS 会把 switch 内 P2P 重定向到 root complex，是"拓扑完美但 P2P 慢"的首要嫌疑。`topo -m` 的六个等级与 NCCL `topo.h` 的 `PATH_*` 一一对应，是 NCCL 决策的输入；`NCCL_P2P_LEVEL` 与 `NCCL_NET_GDR_LEVEL` 默认边界都是 `PXB`（不跨 CPU）。NCCL 选网卡的规则是带宽最大、其次路径最近，所以 GPU0 选 `PIX` 的 NIC0。8 卡配 8 张网卡、每张与自己的 GPU 同 switch，让每个 GPU 都有一条 `PIX` 路径并行用满节点间带宽；rail-optimized 组网把同编号 GPU 收在同一台 leaf 下，NCCL 用 PXN 经 NVLink 转发跨 rail 流量。

**必记**：

- 单向带宽：
  - NVLink A100 300 / H100 450 / Blackwell 900 GB/s（厂商 600 / 900 / 1800 是双向合计）
  - PCIe x16 3.0 / 4.0 / 5.0 ≈ 16 / 32 / 64 GB/s（大块传输约 80–90%，小块 DMA 低得多）
  - HDR 25、NDR 50 GB/s
  - UPI 在 NCCL 估算里 6–40 GB/s
- NCCL 内部常数：NVLink 每链路 20 / 20.6 / 40.1 GB/s（A100 / H100 / B200），PCIe = width × speed / 80（Gen4 x16 = 24）。
- 网卡速率约为 PCIe 链路的 78%（HDR / 4.0、NDR / 5.0、800G / 6.0）；整机 NVLink 交换容量约是网卡总带宽的 9 倍——分层算法的物理依据。
- RoCE v2 必须配 PFC + ECN / DCQCN，否则 Go-Back-N 重传让带宽崩塌；IB 有链路层信用流控天然无损。
- NUMA 亲和影响 proxy 线程与 host staging，不影响 NVLink 路径；`NCCL_IGNORE_CPU_AFFINITY=1`、`NCCL_PROXY_CPUSET`。

**常见误解**："`PIX` 就一定快"——ACS / IOMMU 可能把 P2P 重定向，先用 `p2pBandwidthLatencyTest` 对比开关。另一个："900 GB/s 就是 β"——那是双向合计，单向 450。

### 3. [第三篇：RDMA 与 GPUDirect](/rdma-and-gpudirect.html)——绕过 CPU 和主机内存的数据通路

**核心问题**：一段显存里的数据要发到另一台机器的显存，走 TCP、走 RDMA 不开 GPUDirect、走 RDMA 开 GPUDirect，分别经过几次拷贝、经过哪些 PCIe 链路？各自的带宽上限是多少？

**结论**：TCP 每端 2 次拷贝、主机内存每字节访问 4 次、每个 MSS 要 CPU 参与——喂满一张 400 Gb/s 网卡要约 10–25 个核（用尽商用网卡的 offload 后单核约 42 Gb/s，长短流混跑时掉到约 24 Gb/s），8 张网卡收发同时满速，在主机内存上产生 3.2 TB/s 流量，原理上跑不满。RDMA 的三个承诺（kernel bypass、zero copy、CPU offload）把 CPU 参与降到每个消息一次 post / poll；不开 GDR 仍有 1 次到 pinned staging 的拷贝，同一个 PCIe switch 下的两张卡还要分一条到 CPU 的 x16 上行，整机一起发时每卡最多 32 GB/s（PCIe 5.0）；GPUDirect RDMA 让网卡 DMA 经 PCIe P2P 直接读写 GPU BAR1，0 拷贝、switch 内折返、上限 min(NIC, PCIe x16)。verbs 对象 device → PD → {MR(lkey / rkey), QP, CQ}，NCCL 只用 RC QP，用 RDMA WRITE + WITH_IMM（接收方经 FIFO 告知地址与 rkey，末尾 WR 带立即数触发对端完成）。注册要 pin 页并写 MTT，GB 级 buffer 百毫秒级，所以必须在初始化时做——MR cache、`ncclCommRegister`、KV pool 预注册都是这本账的产物。GDR 的前提是 GPU 与网卡同 root complex，默认 `PXB` 之外 NCCL 拒绝开 GDR、改走 host staging。

**必记**：

- 三条路径：
  - TCP 2 次拷贝 / 4 次主机内存访问
  - RDMA 无 GDR 1 次 / 2 次
  - RDMA + GDR 0 次 / 0 次
- 上限：
  - H100 / PCIe 5.0 / NDR = 50 GB/s
  - A100 / PCIe 4.0 / HDR = 25 GB/s
  - A100 配 NDR 被卡在 32 GB/s（扣协议开销约 28）
  - 8 卡 GDR 合计 400 GB/s、主机内存流量 0
- 延迟：空载、同 ToR 单跳、小消息下 IB 与 RoCE 的**单向**延迟都在 1 µs 量级（OSU 的 osu_latency 在同一台 ConnectX-4 上测得 IB EDR 1.05 µs、RoCE 1.03 µs），往返约 2 µs；TCP RTT 约 20–50 µs（空载约 23 µs，busy-polling socket 可到 18 µs，有负载时中位约 47 µs）。IB 与 RoCE 的差别不在空载延迟，而在 RoCE 要靠 PFC + ECN / DCQCN 才无损，生产环境里 RDMA 的 p99 可达 90 µs。RDMA 还多两项初始化开销——连接建立与内存注册。
- 连接与重传：
  - QP 状态机 RESET → INIT → RTR → RTS
  - `NCCL_IB_TIMEOUT=20` 一次 4.3 s × `RETRY_CNT=7` ≈ 30 s 后 status=12
  - status=13（RNR）= 对端没 post recv，通常对端已 hang
- GDR 两条路：
  - `nvidia-peermem` 或 DMA-BUF
  - Ampere 接收后需 RDMA READ flush，Hopper 不需要
  - RoCE 要选对 GID 索引与 `NCCL_IB_TC`

**常见误解**："连接行里没有 `/GDRDMA` 就设 `NCCL_NET_GDR_LEVEL=SYS`"——先用 `ib_write_bw --use_cuda` 证明跨 root complex 的路径能跑，多数该修的是 GPU–NIC 亲和。另一个："RDMA 就是快的 TCP"——它的程序结构必须是初始化时连接与注册、数据面只 post 与 poll。

### 4. [第四篇：NCCL 架构](/nccl-architecture-topology-channels-algorithms-and-protocols.html)——拓扑探测、channel、算法与协议

**核心问题**：同一次 8 卡 all_reduce，NCCL 在 NVSwitch 机器上选了 NVLS + Simple，在没有 NVSwitch 的 NVLink 机器上选了 Ring + LL128，在纯 PCIe 机器上只剩 Simple / LL，跨 32 台机器时小消息选了 Tree、大消息选了 NVLSTree。它是根据什么做出这些不同决定的？强行用 `NCCL_ALGO=Ring` 会付出什么？

**结论**：NCCL 是两段路径。`ncclCommInitRank` 做与消息无关的决策：bootstrap → 拓扑探测（`/sys` 走 PCIe 树、NVML 查 NVLink）→ 路径计算（类型取沿途最差一段）→ 图搜索（nChannels 条 ring / tree，拼成全局 ring 与 double binary tree）→ transport（P2P → SHM → NET → CollNet，NVLS 单独走 multicast，2.28 默认 lazy connect）→ 调优表。`ncclAllReduce` 只查表选最小的 $$T = \text{lat} \times \text{latCount} + S / (1000 \times \text{bw})$$，切 channel，启一个 kernel、nChannels 个 block 各跑一条环；跨机时 CPU proxy 线程替 GPU isend / irecv / test。几个决定的账分别是：

1. **NVSwitch 机器**：NVLS 让交换机做归约、一步完成，每卡每个方向约 $$1.125S$$，而 ring 是 $$1.75S$$ 且串行 14 步，所以约 1 MB 以上全部选 NVLS，更小的选 Ring + LL。
2. **有 NVLink 无 NVSwitch / 纯 PCIe**：前者 LL128 可用（依赖 NVLink 写序保证），后者 LL128 被禁，只剩 Simple 与 LL。
3. **32 节点**：ring 510 步 vs tree $$2 \times (7 + 5)$$ 步，延迟差一个量级，约 15 MB 以下选 Tree；再大选 NVLSTree + Simple，带宽与 ring 相同，延迟只有 234 µs。

**必记**：

- 协议：
  - LL 8 + 8 字节原子 store、无 fence、50%
  - LL128 120 / 128 字节、约 94%；节点内要 NVLink，跨机路径 ≤ `PXB`（Hopper 起 `PXN`）
  - Simple 512 KiB slot + fence、接近 100%、延迟最高
- 路径类型 `LOC < NVL < NVB < C2C < PIX < PXB < P2C < PXN < PHB < SYS`；`NCCL_P2P_LEVEL` / `NCCL_NET_GDR_LEVEL` 默认 `PXB`。
- channel = 一条 ring / tree + 每 peer 每方向的 buffer 与连接 + kernel 的一个 block + 一份 proxy 工作；nChannels = 图搜索条数 × 2，被 `NCCL_MIN/MAX_NCHANNELS` 裁剪，按消息大小缩。
- 强行 Ring 的代价分两本账：
  - 带宽账：H100 NVSwitch 1 GB 慢约 1.33 倍（NVLS 的 3701 µs 对 Ring 的 4917 µs）
  - 延迟账：32 节点 25 MB 慢约 2.2 倍（753 → 1677 µs）、64 KB 慢约 8.6 倍（73 → 628 µs）
  - 没有 NVSwitch 的机器本来就选 Ring，没有代价
- send / recv 必须同一个 group，否则死锁；第一次集合通信慢是 lazy connect，正常。

**常见误解**："NCCL 每次调用都在搜索最优算法"——搜索与建表全在初始化期，执行期只查表。另一个："proxy 只是辅助线程"——GPU 不能 post RDMA，跨节点每一步都经它，单线程、被抢占即抖动，是很多性能问题与 hang 的源头。

### 5. [第五篇：PyTorch 的通信栈](/pytorch-communication-stack-processgroupnccl-and-streams.html)——ProcessGroupNCCL、stream 语义与计算通信重叠

**核心问题**：`work = dist.all_reduce(t, async_op=True)` 返回时，通信开始了吗？`work.wait()` 返回时，通信完成了吗？在此期间修改 `t` 会发生什么？

**结论**：一次调用穿过 `distributed_c10d.py` → `ProcessGroup` → `Backend` → `ProcessGroupNCCL::all_reduce` 四层，热路径全是 host 侧异步操作。`async_op=True` 时 NCCL kernel 排在内部 stream 上：内部 stream 先等当前 stream 的 event，kernel 跑完 record end event；`wait()` = 当前 stream 等那个 end event，CPU 不阻塞。所以返回 ≠ 开始、wait 返回 ≠ 完成；wait 前在当前 stream 上读写 `t` 是数据竞争；`del t` 反而安全（`WorkNCCL` 把输入放进 `InputTensorShelf`）。`async_op=False` 直接排在当前 stream，Python 侧返回 `None`。重叠的条件是不同 stream + 无隐式同步 + SM 有余量，杀手是 `.item()`、`synchronize`、Caching Allocator 的 `cudaFree`、`wait()` 放太早、同 stream。合并靠 DDP bucket：先 flatten 再发一次，把 N 次 $$2(n-1)\alpha$$ 变成 1 次；`_coalescing_manager` 只省 Python 往返，仍是 N 次 kernel launch。communicator 在建组时就创建。watchdog 每 1 s 查异步错误与 host 时钟超时，发现的 rank 自己写 Flight Recorder，等 15 s 后退出，不通知别的 rank。

**必记**：

- 25 MB bucket、8 卡 H100：每 rank 收发约 43.75 MB，NVLink 单向 450 GB/s 带宽项约 97 µs，跨机 50 GB/s 网卡约 875 µs；一个 $$8192^3$$ BF16 GEMM 在 H100 SXM 上约 1.45–1.5 ms（cuBLAS 实测 752 TFLOPS，约峰值 76%），足够藏一到两次。
- 1000 个 25 KB 各做一次：延迟项 $$1000 \times 2(n-1)\alpha$$，节点内小消息**一次调用**（含 kernel launch 与框架开销，与 nccl-tests 的 8 字节 2–3 µs 不是一个口径）10–30 µs，1000 次就是 10–30 ms；合并成 25 MB 一次带宽项约 100 µs。
- CPU 只在 `TORCH_NCCL_BLOCKING_WAIT`、显式 timeout、`barrier`、用户自己的 synchronize 时阻塞。
- 超时是 host 时钟、从入队起算、默认 10 分钟；stream 前面积压 10 分钟的计算同样超时。
- 几个默认值：
  - `TORCH_NCCL_ASYNC_ERROR_HANDLING` 代码默认 3，torchrun 替 worker 设成 1
  - `TORCH_FR_BUFFER_SIZE` 默认 2000
  - `expandable_segments:True` 减少 `cudaFree`

**常见误解**："`work.wait()` 阻塞 CPU 到通信完成"——它只在当前 stream 上插一个 wait event。另一个："trace 里 NCCL kernel 很长说明通信慢"——多半是本 rank 先到、在自旋等 straggler，kernel 最短的那个才是最晚到的。

### 6. [第六篇：nccl-tests、调优与排障](/nccl-tests-tuning-and-debugging-hangs.html)——从带宽曲线到 hang

**核心问题**：一个 64 卡训练任务在第 3000 步 hang 住，所有 rank 的日志都停在 all_reduce。是谁的问题、是哪一次 all_reduce、为什么会等到 timeout 才暴露？

**结论**：一次 `dist.all_reduce` 穿过六层，三种现象方向不同：慢从下往上（先硬件与网络的上限，再 NCCL 拿到多少，最后框架是否浪费），卡从上往下（先用 Flight Recorder 判断是否调用不一致），错几乎只在框架与数值层。曲线左端看 α、右端看 β、拐点 $$S_{\text{knee}} = n\alpha\beta$$、到 90% 平台约 $$9\,S_{\text{knee}}$$；平台低是 β 的问题（路径、GDR、channel），左端偏低是 α 的问题（协议、跨 NUMA、proxy），中段偏离是切换点。hang 等到 timeout 才暴露，是因为 NCCL kernel 自旋无超时、CPU 早已返回，唯一计时器是 c10d watchdog 的超时。六类 hang：参数不一致、次数不一致、send / recv 不配对、多 communicator 交叉、某 rank 崩或卡在别处、网络硬件——前四类各 rank 最后一次操作不一致，后两类一致。Flight Recorder 记录每次集合通信的 seq、形状、dtype、栈与状态，`fr_trace.py` 按 `collective_seq_id` 对齐给出 culprit rank。

**必记**：

- 拐点（典型值）。两个输入的口径：α 是**每步/每跳**的延迟（NCCL 另有整次调用的 `baseLatencies`，所以它不等于 8 B 那一行的 16–22 µs），β 是 **ring 上每一跳的总带宽**（跨机时是整节点网卡之和，不是一张网卡）。8×H100 节点内 α 约 3 µs、β 约 370 GB/s（Ring）→ 约 9 MB、90% 平台约 80 MB；开 NVLS（β 约 480）→ 约 12 MB、约 105 MB；64 卡 NDR α 约 3.9 µs（8 跳里 7 跳走 NVLink、1 跳走网络的平均）、β 约 370 GB/s → 约 92 MB、约 830 MB。
- 参考线（busbw 口径）：
  - 8×H100 NVSwitch 单机 350–480 GB/s（Ring 约 360–375、NVLS 约 470–482，可超单向 450）
  - 8×A100 单机 220–240
  - PCIe-only 10–25（估算）
  - 跨机：2 节点 ×8 H100 NDR 330–470、HDR 约 195；每节点 1 张 NDR 45–50（估算）
  - 跨机 ring 的 busbw 上限是整节点网卡的单向总带宽：8 张 NDR 是 400 GB/s，8 张 HDR 是 200，1 张 NDR 是 50；两节点选 Tree 时可以超过
- 总 rank 数 = 进程 × `-t` × `-g`；`-w` 默认仅 1，`-c 0` 关校验。
- 调参：
  - 优先级 env > `NCCL_CONF_FILE` > `~/.nccl.conf` > `/etc/nccl.conf`，整数参数只读一次
  - 应设 `IB_HCA`、`SOCKET_IFNAME`、RoCE 的 `GID_INDEX` / `TC`
  - 几乎不动 `NTHREADS`、`BUFFSIZE`、`IB_TIMEOUT`
- timeout 约束 enqueue → end event 的墙钟、不区分原因，所以 checkpoint / dataloader 卡住表现为 NCCL timeout；NCCL 2.24 起的 RAS / `ncclras` 是 NCCL 侧的 opCount 对齐。

**常见误解**："所有 rank 都停在 all_reduce，所以是网络或 NCCL 的问题"——多数是某个 rank 多发或少发了一次，FR 对齐后第一处不一致就是答案。另一个："中段有台阶是配置问题"——Tree → Ring、LL128 → Simple 的切换本身就有几个百分点的不连续。

### 7. [第七篇：推理侧的通信](/inference-communication-custom-all-reduce-and-kv-transfer.html)——custom all-reduce 与 KV 传输

**核心问题**：8 卡 TP 的 decode，每层两次 128 KB 的 all_reduce。按模型估算，NCCL 一次约 17 微秒，custom all-reduce 约 10 微秒。这 7 微秒省在哪里？为什么这个方法不能用在训练的梯度同步上？

**结论**：decode 的 TP all_reduce 是纯 α 的账：128 KB 在 NVLink 上 $$S/\beta$$ 不到 1 µs，NCCL 的约 17 µs 是 6.6 µs 基础开销、Ring + LL 的 14 步串行握手 8.4 µs、搬数据 1.6 µs；custom all-reduce 同样的基础开销，加 2 次 barrier 1.2 µs、读 7 份数据 2.0 µs，约 10 µs。差的 7 µs 来自同步步数。kernel 启动两边一样，在 CUDA Graph 里回放时都不付。vLLM 的 custom all-reduce 用 CUDA IPC 把 8 张卡的 buffer 互相映射、用 `Signal` flag 做 barrier、一个最多 36 个 block 的 kernel：one-shot 每卡直接读 7 个对端的完整数据本地归约（2 次 barrier、不经 channel buffer、bit 级一致），8 卡 256 KB 以下用它，以上 two-shot。它不能用于训练，因为它为"小消息、节点内、地址固定"设计：

1. one-shot 每卡读 $$(n-1)S$$，大消息的带宽账立刻输（上限 8 MB）。
2. 只能节点内。
3. buffer 必须预先 IPC 注册且固定，而梯度桶每步的地址和大小都在变。
4. 无重叠编排、无容错。

KV 传输回到带宽的账但是点对点、动态对端、无归约、要与计算解耦、按请求隔离失败，所以用单边 RDMA：`KVConnector` 把 scheduler 侧决策与 worker 侧传输分开，NixlConnector 由 decode 侧 READ prefill 侧已注册的 KV block。

**必记**：

- 128 KB = 8 × 8192 × 2 B；80 层每步 160 次，按模型每次省约 7 µs，每步约 1.1 ms。
- custom AR：
  - `kMaxBlocks = 36`
  - 8 卡 < 256 KB one-shot
  - `max_size` 默认 8 MB，启用 torch symm mem 时 H100 8 卡收紧到 256 KB
  - 8 卡上 (16 KB, 128 KB) 之外 NCCL symm mem 反而更快
- 后端链（v0.23.0）：NCCL symm mem（可选）→ quick reduce（ROCm）→ FlashInfer（可选）→ custom AR → torch symm mem → PyNccl；PyNccl 用 ctypes 直调 libnccl，stream 由调用者传、无 watchdog、可捕获。
- KV：每 token 每层 $$2 \times \text{num\_kv\_heads} \times \text{head\_dim} \times \text{dtype}$$；Llama-3-70B 320 KB / token，4096 token 1.25 GiB，TP8 每 rank 160 MiB，400 Gb/s 约 3.4 ms（理论）——与 decode 一步同量级。
- 自己写原语的判据：消息 < 几百 KB、节点内、地址固定、每步上百次、失败可整体重启——五条都满足才值得。

**常见误解**："custom all-reduce 在所有小消息上都赢"——vLLM 记下的 8 卡基准里，2K–16K 是 NCCL 对称内存更快。另一个："KV 传输用 NCCL send/recv 就行"——communicator 是静态成员集合、失败即全体 abort，与动态对端、按请求隔离的需求相反。

### 8. [第八篇：MoE 的通信](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)——all-to-all、DeepEP 与 GPU 发起的通信

**核心问题**：一层 MoE 的 dispatch + combine，在 EP=64 跨 8 节点时，每个 token 要跨多少条链路、搬多少字节、走几步？为什么 NCCL 的 all_to_all 在 decode 时不够用，DeepEP 又是怎么把它做到几百微秒以内的？

**结论**：dispatch 与 combine 是两次 all_to_all 形状的通信、互为转置，通信矩阵由路由决定、每步不同、最慢的 rank 决定时间。每 token $$k$$ 份拷贝：hidden 7168、top-8 时 FP8 dispatch 59 KB、BF16 combine 115 KB，比 dense 层的 TP all_reduce 多 3–5 倍。均匀路由下 $$1 - 1/N$$ 出节点；平坦 all_to_all 每 token 7 份走网卡，DeepEP normal kernel 按节点去重（先 RDMA 到对端同号 GPU、再 NVLink 转发，与[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html) PXN、[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html) rail 是同一件事）压到 4.6 份，4 节点 group routing 再压到 3.2 份——prefill 一层从 12.5 ms 压到 5.6 ms，网卡始终是瓶颈。decode 的 128 token 切成 1024 条 7.4 KB 消息，理论 429 µs、README 487 µs，3/4 是字节；要在 173 µs 内发完约 6 条 / µs，NCCL 由单个 CPU proxy 逐条发起给不了；NCCL 自己的走法是先打包、按对端合并，每方向约 224 次网络发送，但要先交换 counts + D2H 同步、不可捕获。DeepEP 的回答：NVSHMEM 对称堆 + IBGDA 让 warp 直接写 WQE、更新 doorbell record、敲映射进 GPU 地址空间的网卡 doorbell，拿掉 proxy 的通知延迟与 CPU 软件路径，留下硬件的 α；low-latency kernel 预留 worst-case 接收槽位、计数随数据原子加、无 host 同步、可捕获。

**必记**：

- 每份拷贝：
  - BF16 14,336 B
  - FP8 + per-128 scale 7,168 + 224 = 7,392 B
  - 每 token dispatch 59 KB（FP8）、combine 115 KB
- 走网卡的份数：
  - 平坦 $$k(1 - 1/N)$$
  - 去重 $$N(1 - (1 - 1/N)^k)(1 - 1/N)$$
  - $$N = k = 8$$：7.00 → 4.59 → 3.15
  - 每 rank 网卡字节 212 → 139 → 95 MB（4096 token）
- 时间：
  - $$T_{\text{a2a}} \approx \alpha_{\text{step}} + \max(B_{\text{NIC}} / \beta_{\text{NIC}},\ B_{\text{NVL}} / \beta_{\text{NVL}})$$
  - 一轮 $$n - 1$$ 条并发流
  - 变长 split 多两次 α 加一次 host 同步
- EP=64：prefill 一层 12.5 / 8.2 / 5.6 ms；decode 理论 429 µs、README 487 µs（dispatch 173、combine 314），α 约 40–60 µs。
- Megatron 三种 dispatcher：
  - allgather（字节与 $$k$$ 无关）、alltoall（A2A(EP) + AG(TP)）、flex + `_DeepepManager`
  - DeepEP normal 默认 20 SM、每 2 SM 一个 channel
  - `NVSHMEM_IB_ENABLE_IBGDA=1`
  - vLLM `--all2all-backend` 默认 `auto`，多数机器上落到 `allgather_reducescatter`，Blackwell 上会选 FlashInfer 的 one-sided 后端

**常见误解**："prefill 十几毫秒比 decode 几百微秒更难"——prefill 是带宽账、可流水可重叠；decode 条数多、在关键路径上，瓶颈是发起速率。另一个："EP=64 的 decode 是纯延迟账"——6.6 MB 过 50 GB/s 网卡本身就要 132 µs，README 的 173 µs 里 3/4 是字节。

## 三、贯穿全系列的几条线

### 1. 两本账与拐点：同一个 API，两种相反的答案

整个系列反复算的是同一个式子。下图是量与量之间的依赖，箭头是「决定」，不是数据流向：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：一次通信的时间由哪些量决定：n 与 S 经算法变成步数与字节，链路与协议决定 α 与 β，拐点把消息分到两本账
flowchart TB
    NS["<b>n、S</b><br/>参与者数与每 rank 字节，<br/>由并行策略与框架给定"]
    PATH["<b>链路与路径</b><br/>• NVLink / PCIe / 网卡<br/>• PIX … SYS、GDR 开不开"]
    ALG["<b>算法 × 协议</b><br/>• 把 n、S 变成走几步、每步搬多少字节<br/>• Ring / Tree / NVLS，LL / LL128 / Simple"]
    AL["<b>α：每步的固定开销</b><br/>链路延迟 + 协议握手 + kernel launch"]
    BE["<b>β：有效带宽</b><br/>链路速率 × 路径折扣 × 有效载荷比例"]
    T["<b>$$T = \text{步数} \times \alpha + \text{每 rank 字节} / \beta$$</b>"]
    K["<b>拐点 $$S^* = n\alpha\beta$$</b><br/>消息落在哪一侧，决定算哪本账"]
    L["<b>延迟的账</b><br/>• 减步数：Tree、NVLS、one-shot<br/>• 降 α：LL、NVLink、CUDA IPC<br/>• 合并：DDP bucket、group"]
    BW["<b>带宽的账</b><br/>• 换链路、多网卡、开 GDR<br/>• 提高有效载荷：LL → LL128 → Simple<br/>• 更多 channel"]
    ISS["<b>第三项：发起速率 × 条数</b><br/>• 上千条小消息时 α 不再只付一次<br/>• CPU proxy 线程 → IBGDA"]
    NS --> ALG
    PATH --> ALG
    PATH --> AL
    PATH --> BE
    ALG --> AL
    ALG --> BE
    NS --> T
    AL --> T
    BE --> T
    T --> K
    K --> L
    K --> BW
    L --> ISS
```

逐个节点落在哪一篇：

- **n、S**：上层给的两个输入，本系列不讨论怎么切模型，只把它们当作已知——[《集合通信原语与代价模型》的「总览：三个变量、两本账、一条曲线」一节](/collective-communication-primitives-and-cost-model.html#一总览三个变量两本账一条曲线)。
- **链路与路径**：β 的物理上限与 α 的下限都在这里，六个拓扑等级同时决定 GDR 开不开——[《硬件互联》的「读拓扑」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#五读拓扑nvidia-smi-topo--mlspci--tv-与-topo--mp)、[《RDMA 与 GPUDirect》的「GPUDirect RDMA」一节](/rdma-and-gpudirect.html#八gpudirect-rdma)。
- **算法 × 协议**：NCCL 的调优表就是把每个（算法, 协议, 拓扑）组合的 lat 与 bw 预先算好——[《NCCL 架构》的「调优模型」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#八调优模型nccl-如何估算时间)。
- **α 与 β**：填数的两篇分别是[《RDMA 与 GPUDirect》的「为什么需要 RDMA」一节](/rdma-and-gpudirect.html#二为什么需要-rdma)（单向约 1 µs 对 TCP RTT 约 20–50 µs）与[《硬件互联》的「NVLink 与 NVSwitch」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#三nvlink-与-nvswitch)（几百 GB/s 对几十）。
- **T 与拐点**：公式与拐点的推导在[《集合通信原语与代价模型》的「α-β 模型」一节](/collective-communication-primitives-and-cost-model.html#二α-β-模型)，画成曲线在[《nccl-tests、调优与排障》的「带宽曲线的读法」一节](/nccl-tests-tuning-and-debugging-hangs.html#三带宽曲线的读法)。
- **延迟的账**：框架层的合并与重叠在[《PyTorch 的通信栈》的「async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)，推理侧把它推到极端在[《推理侧的通信》的「算一算：decode 阶段 TP all_reduce 的账」一节](/inference-communication-custom-all-reduce-and-kv-transfer.html#二算一算decode-阶段-tp-all_reduce-的账)。
- **带宽的账**：链路、GDR、channel 三件事分别在[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)、[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)与[《NCCL 架构》的「transport 与 channel」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#六transport-与-channel)。
- **发起速率 × 条数**：α-β 模型里没有这一项，是 decode 的 all_to_all 逼出来的——[《MoE 的通信》的「low-latency kernel 与 GPU 发起的通信」一节](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#五deepep-的-low-latency-kernel-与-gpu-发起的通信)。

[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)建立的度量在其后七篇里一次也没有换过。$$T = \text{步数} \times \alpha + \text{每 rank 字节数} / \beta$$，拐点 $$S^* = n\alpha\beta$$，一个消息在拐点哪一侧决定它算哪本账。[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)给 β 填数（NVLink 几百、PCIe 与网卡几十、跨 socket 更低），[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)给 α 填数（RDMA 单向约 1 µs、TCP RTT 约 20–50 µs）并指出 RDMA 有 TCP 没有的两项固定开销（连接建立、内存注册）。[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)里 NCCL 的调优表就是这个模型按算法 × 协议 × 拓扑分别算出的 lat 与 bw，每一处取舍两本账的答案都相反：更多 channel 提高带宽却增加小消息延迟，LL 协议延迟最低却只有 50% 带宽，Tree 把 510 步压到 24 步却损失 30% 带宽。

[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)把两本账用在框架层：重叠能省的是带宽项的全部时间（上限由计算时间是否 ≥ 通信时间决定），但省不掉 α——每次调用的 launch 与握手仍然发生；合并（DDP bucket）则是把 1000 次延迟主导的调用变成 1 次带宽主导的调用。[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)把拐点画成曲线：8×H100 节点内约 9 MB、64 卡跨机约 92 MB，DDP 默认 25 MB 的 bucket 在单机刚过拐点、在 64 卡只到平台的两成左右——这也是大规模下 NCCL 为中等消息选 Tree 的原因。

[《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)与[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)是两个极端。decode TP 的 128 KB 在 NVLink 上 $$S/\beta$$ 不到 1 µs，全部是 α，所以 custom all-reduce 的全部收益是"14 步握手 → 2 次 barrier"（相对传统 NCCL ring；开了 NCCL 对称内存后 8 卡上它的优势区间只剩 16 KiB–128 KiB），它放弃的正是带宽的账（上限 8 MB）；KV 传输的 1.25 GiB 全部是 β，所以用单边 RDMA 跑满网卡，放弃的是集合语义。MoE 的 prefill 是网卡带宽的账（按节点去重把 7 份压到 3.2 份），decode 则给延迟的账加了第三项——发起速率 × 条数。每一篇都在各自的层上把两本账各算一遍，这是"分清在算哪本账"这一主张的全部内容。

### 2. 谁来发起：从 proxy 线程到 GPU 自己写 WQE

一条从[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)开始、在[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)收尾的线。《RDMA 与 GPUDirect》讲 RDMA 的数据面只有 post 与 poll，CPU 每个消息只做这两件事，"一个核能驱动一张 400 Gb/s 网卡，NCCL 的 proxy 线程就是这样一个核"。[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)讲这个核在 NCCL 里的位置：GPU kernel 不能 post RDMA 请求，每个 communicator 一个 CPU proxy 线程按 head / tail 与 kernel 同步、替它 isend / irecv / test；它是单线程，被抢占即抖动，kernel 自旋等它——节点内 NVLink P2P 由 kernel 直接读写对端显存，不经它。[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)的 NUMA 亲和、[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)"小消息 time 偏高先查 proxy 线程被抢占"、[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)"NCCL 侧没有阻塞"都是这条线的排障侧。

[《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)给出第一种绕开：custom all-reduce 用 CUDA IPC 让 kernel 直接读写对端显存，节点内不需要任何发起者，flag 就是同步；但它只能节点内。[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)给出第二种：DeepEP low-latency 把 decode 的一次 dispatch 逐份直写成 1024 条消息，要在 173 µs 内发完，约 6 条 / µs，一个 CPU 线程的 `ibv_post_send` 加 GPU–CPU flag 往返在微秒量级，给不了；IBGDA 让 warp 自己写 WQE、更新 doorbell record、敲映射进 GPU 地址空间的网卡 doorbell，发起者从一个 CPU 线程变成几百个 warp，拿掉的是 proxy 的通知延迟、CPU 软件路径与串行化，留下的是硬件的 α。[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)"GPU 不能提交 RDMA 请求所以要 proxy"这句话，到了《MoE 的通信》不再是铁律：NCCL 自己的 GIN 设备端 API（`nccl_ep` 建在它上面）与 PyTorch 的 NVSHMEM 后端 `all_to_all_vdev` 正在把同一能力搬进通用库。

### 3. 拓扑等级与 GDR 的条件：一组词在五篇里的位置

[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)引入 `nvidia-smi topo -m` 的六个等级 `NV#` / `PIX` / `PXB` / `PHB` / `NODE` / `SYS`，并说它们不只是"看看"，而是 NCCL 决策的输入。[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)讲 GPUDirect RDMA 的前提正是这组词：GPU 与网卡在同一 PCIe switch 下（`PIX` / `PXB`）DMA 在 switch 内折返，跨 root complex 带宽可能只有几 GB/s、有的平台不支持 P2P，所以 `NCCL_NET_GDR_LEVEL` 默认 `PXB`，超过它时连接行 `via NET/IB/<n>` 末尾就没有 `/GDRDMA`。[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)把它变成 NCCL 内部的 `LOC < NVL < NVB < C2C < PIX < PXB < P2C < PXN < PHB < SYS`，路径类型取沿途最差一段，`NCCL_P2P_LEVEL` 与 `NCCL_NET_GDR_LEVEL` 用同一组词控制某种路径最多能跨多远。

[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)的决策树里，"多机远差于单机"第一层就是这组词：`via NET/IB/<dev>` 里的 dev 与 `topo -m` 对照、`GDRDMA` 有没有出现、`NCCL_IB_HCA` 有没有把管理网口混进来。[《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)里 KV 传输慢的检查清单是同一套（`topo -mp`、`UCX_NET_DEVICES`、GDR 可用性），[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)里 DeepEP 把跨节点 token 先 RDMA 到同号 GPU 再 NVLink 转发，与[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)的 PXN、[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)的 rail-optimized 是同一件事——同编号 GPU 走同一台 leaf 一跳到达，跨 rail 的流量经 NVLink 转发。平台工程师给任务提的要求（每 GPU 一张网卡、GPU 与 NIC 同 switch、同号 GPU 同 rail、GPU–NIC 映射每台机器一致）全部可以从这组词推出来。

### 4. 绕开 NCCL 的三种办法，各付了什么

[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)与[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)解释 NCCL 与 ProcessGroupNCCL 为什么长成那样：多 channel、流水、协议握手是为了逼近大消息的链路上限；内部 stream、event、watchdog、InputTensorShelf 是为了让训练框架安全地异步使用它。《推理侧的通信》与《MoE 的通信》的三种绕开，每一种放弃的都是这些设计里的某一部分：

1. **custom all-reduce** 放弃多 channel 与流水（最多 36 个 block、one-shot 每卡读 $$(n-1)S$$），换来 14 步握手 → 2 次 barrier。
2. **KV 传输** 放弃集合语义与静态 communicator，换来动态对端、与计算解耦、按请求隔离失败，代价是[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)的预注册（GB 级百毫秒，所以整个 KV pool 在初始化时注册）。
3. **DeepEP 的 low-latency kernel** 用 worst-case 显存换掉 counts 交换与 host 同步、用 IBGDA 换掉 proxy，换来可捕获与几百微秒的 decode，但只适合几百 token 以内。

还有一种绕开的不是 NCCL，而是它上面的 c10d：**PyNccl** 用 ctypes 直调 libnccl，放弃 watchdog 与 stream 编排，换来 stream 控制权与可捕获。

[《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)的判据把这条线收成一句话：消息小、节点内或对称 buffer 可达、地址固定、每步上百次、失败可整体重启——满足这些才值得自己写原语，否则用 NCCL。[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)的 proxy、[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)的 watchdog、[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)的注册代价，分别解释了每一条为什么必要。

| 概念 | 出现的篇 | 关系 |
|---|---|---|
| α-β 模型、拐点 $$S^* = n\alpha\beta$$ | 一、四、五、六、七、八 | 一推导<br/>四是 NCCL 调优表的形式<br/>五用它算重叠与合并<br/>六画成曲线<br/>七、八分别推到纯 α 与纯 β 的极端 |
| busbw 系数 $$\frac{2(n-1)}{n}$$ | 一、四、六 | 一定义<br/>四解释 NVLS 下为何"超标"<br/>六用它读参考线 |
| 拓扑等级 `PIX` / `PXB` / `SYS` | 二、三、四、六、七 | 二定义<br/>三给 GDR 条件<br/>四是 `NCCL_*_LEVEL` 的词表<br/>六、七是排障第一层 |
| 每 GPU 一张网卡、rail、PXN、同号 GPU 转发 | 二、四、八 | 二给物理理由（78%、9 倍）<br/>四 NCCL 用 PXN<br/>八 DeepEP 按节点去重 |
| RDMA WRITE / READ、注册、MR cache | 三、四、七、八 | 三定义<br/>四 NCCL 用 WRITE + IMM<br/>七 KV 预注册、decode 侧 READ<br/>八 NVSHMEM 对称堆 |
| proxy 线程 → IBGDA | 三、四、六、八 | 三"一个核驱动一张网卡"<br/>四 proxy 的位置与风险<br/>六排障项<br/>八 GPU 自己发起 |
| stream / event、可捕获 | 五、七、八 | 五定义语义与重叠条件<br/>七 custom AR 与 PyNccl 为可捕获绕开 c10d<br/>八 LL kernel 无 host 同步所以可捕获 |
| 合并小消息 | 一、五、六 | 一"合并是延迟侧唯一有效的对策之一"<br/>五 DDP bucket 省延迟，`_coalescing_manager` 不省<br/>六"框架没合并"是左端偏高的原因之一 |
| watchdog、timeout、Flight Recorder | 五、六 | 五给机制（1 s、10 分钟、15 s 后退出）；六给排障（六类 hang、`fr_trace.py`） |
| all_to_all 的 $$n(n-1)$$ 条流 | 一、八 | 一留下一句话；八展开为 MoE 的字节、去重与发起速率 |

Table: 贯穿八篇的概念及其关系

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| 通信慢就换更快的网卡 | 延迟主导的小消息对 β 不敏感，链路越快拐点越大 | 先判断消息在拐点哪一侧：64 KB 在 8 卡 IB 上 145 µs 里带宽只占 3% | [《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html) |
| algbw 能和硬件带宽比 | algbw = $$S/T$$ 随 $$n$$ 变 | busbw = algbw × 系数，链路跑满时等于单向带宽、与 $$n$$ 无关 | [《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html) |
| H100 的 NVLink 是 900 GB/s 的 β | 900 是双向合计 | 单向 450 GB/s；A100 300、Blackwell 900 | [《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html) |
| 拓扑是 `PIX`，P2P 就一定快 | ACS / IOMMU 可能把 switch 内 P2P 重定向到 root complex | 用 `p2pBandwidthLatencyTest` 对比 P2P 开关、查 `ACSCtl` | [《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html) |
| RDMA 不开 GDR 也差不了多少 | 主机内存仍在数据面上，同一个 PCIe switch 下的两张卡分一条 x16 上行：整机一起发时每卡 ≤ 32 GB/s（PCIe 5.0）、≤ 16 GB/s（PCIe 4.0），收发同时再减半 | GDR 是必需：0 拷贝、switch 内一跳、上限 min(NIC, PCIe) | [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html) |
| 连接行没有 `/GDRDMA` 就设 `NCCL_NET_GDR_LEVEL=SYS` | 跨 root complex 的 P2P 可能只有几 GB/s 或不支持 | 先修 GPU–NIC 亲和；要放宽先用 `ib_write_bw --use_cuda` 证明路径能跑 | [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html) |
| Ring 是 all_reduce 的最优算法 | 只在带宽账上最优；延迟项随 $$n$$ 线性增长 | NVSwitch 上 1 GB NVLS 快约 1.3 倍<br/>32 节点 64 KB Tree 快 8.6 倍、25 MB NVLSTree 快 2.2 倍 | [《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html) |
| 设 `NCCL_ALGO` / `NCCL_PROTO` 是常规调优手段 | 自动选择基于调优表，手工覆盖常是三年前留下的 env | 先看 TUNING 日志与 nccl-tests 扫描确认交叉点，再写进 tuner 配置 | [《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)、[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html) |
| `work.wait()` 阻塞 CPU 到通信完成 | 它只是当前 stream 等 end event | CPU 只在 `TORCH_NCCL_BLOCKING_WAIT`、barrier、显式 synchronize 时阻塞 | [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html) |
| trace 里 NCCL kernel 很长 = 通信带宽不够 | 本 rank 先到、在自旋等别人 | 对照各 rank trace，kernel 最短的是最晚到的 straggler | [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html) |
| 所有 rank 停在 all_reduce，是 NCCL 的 bug | kernel 自旋无超时，唯一计时器是 watchdog，任何 rank 掉队都表现为全体 timeout | 用 Flight Recorder 对齐序号找 culprit；六类 hang 里四类是调用不一致 | [《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html) |
| custom all-reduce 在所有小消息上都赢 | vLLM 记下的 8 卡基准：2K–16K 与 128K 以上是 NCCL 对称内存更快 | 8 卡 (16 KB, 128 KB) 是优势区间，更小的消息 NCCL 对称内存更快 | [《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html) |
| MoE 的 decode 通信是纯延迟问题 | EP=64 时 6.6 MB 过 50 GB/s 网卡本身就要 132 µs | README 173 µs 里 3/4 是字节，α 约 40 µs；瓶颈是发起速率 | [《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. 16 卡跨机 ring all_reduce 一个 256 MB 的梯度，每 GPU 一张 NDR 网卡（β 取 50 GB/s）、α 取 10 µs：理论时间多少？延迟占比多少？busbw 大约多少？

   <details markdown="1"><summary>答案</summary>

   带宽项 $$\frac{2 \times 15}{16} \times 256\,\text{MB} / 50\,\text{GB/s} = 1.875 \times 256 / 50 \approx 9.6$$ ms；延迟项 $$30 \times 10$$ µs = 0.3 ms；合计约 9.9 ms，延迟占 3%。busbw = $$1.875 \times 256\,\text{MB} / 9.9\,\text{ms} \approx 48.5$$ GB/s——接近 50 GB/s 的链路，带宽主导。注意这是题目设定的**平坦 ring**（把 16 条链路都当成网卡）算出来的，每一跳都只有一张网卡；真机上节点内的跳走 NVLink，每条 ring 只在节点边界过网卡，各条 ring 分到不同的网卡，上限是整节点网卡之和，nccl-tests 打印的 busbw 会高一个量级（见[《nccl-tests、调优与排障》的「三条参考线」一节](/nccl-tests-tuning-and-debugging-hangs.html#3-三条参考线)）。

   </details>

2. 2 节点 × 8 卡、每 GPU 一张 HDR 网卡（实际可达 β 约 22 GB/s）、α 约 10 µs：nccl-tests 曲线的拐点和 90% 平台大约在哪？DDP 默认 25 MB 的 bucket 落在哪一段？

   <details markdown="1"><summary>答案</summary>

   $$S_{\text{knee}} = n\alpha\beta = 16 \times 10\,\mu\text{s} \times 22\,\text{GB/s} \approx 3.5$$ MB；90% 平台约 $$9 \times 3.5 \approx 32$$ MB。25 MB 在拐点之后、90% 平台之前，busbw 大约在平台的 80–90%，还没完全跑满。

   </details>

3. 8 卡 ring all_gather，拼接后总量 2 GB，β = 25 GB/s、α = 10 µs：每 rank 收多少字节？时间多少？algbw 与 busbw 各多少？

   <details markdown="1"><summary>答案</summary>

   每 rank 收 $$\frac{n-1}{n}S = \frac{7}{8} \times 2\,\text{GB} = 1.75$$ GB；$$n - 1 = 7$$ 步延迟 70 µs 可忽略，时间约 $$1.75 / 25 = 70$$ ms；algbw = $$2\,\text{GB} / 70\,\text{ms} \approx 28.6$$ GB/s，busbw = algbw × $$\frac{7}{8}$$ ≈ 25 GB/s——all_gather 的 algbw 高于链路，busbw 与 all_reduce 一样落在链路带宽上。

   </details>

4. A100 服务器插 NDR 400 Gb/s 网卡，`ib_write_bw --use_cuda` 稳定在 28 GB/s 左右。是故障吗？

   <details markdown="1"><summary>答案</summary>

   不是。A100 的 PCIe 4.0 x16 裸速率 32 GB/s，扣掉 128b/130b 编码是 31.5，再扣事务层开销约 28 GB/s——这是这条 PCIe 链路的上限，GPU 侧实测通常落在 25–26 GB/s；NDR 的 50 GB/s 被 PCIe 卡住，网卡浪费三分之一。网卡净线速约为 PCIe 槽裸带宽的 78% 才是匹配的搭配（HDR 配 4.0、NDR 配 5.0）——这个比例是设计留量，不是协议效率。

   </details>

5. `nvidia-smi topo -m` 里 GPU2 到它"应该用"的网卡 NIC2 是 `PHB`。NCCL 默认会怎样？带宽账变成哪条路径？该先做什么？

   <details markdown="1"><summary>答案</summary>

   `PHB` 超过 `NCCL_NET_GDR_LEVEL` 默认的 `PXB`，NCCL 不开 GDR，连接行 `via NET/IB/<n>` 末尾没有 `/GDRDMA`；数据改走[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)的路径 B：GPU → 主机 pinned staging → NIC，每端多 1 次 PCIe 拷贝、主机内存回到数据面，上限受 PCIe 与主机内存共享限制。先查 `nvidia-smi topo -mp` 与 `/sys/bus/pci/devices/*/numa_node`——大概率是网卡插错槽位或 GPU–NIC 映射与其他机器不一致；不要直接放宽到 `SYS`。

   </details>

6. 在 8 卡 NVLink 机器上对一个 4 MB 的 all_reduce 强制 `NCCL_PROTO=LL`，带宽账付出什么？在纯 PCIe 机器上 `NCCL_PROTO=LL128` 会怎样？

   <details markdown="1"><summary>答案</summary>

   LL 每 16 字节里只有 8 字节数据，有效载荷 50%，带宽项翻倍——4 MB 在 NVLink 上已经过了 LL 的优势区间，NCCL 默认会选 LL128（约 94%）或 Simple。纯 PCIe 上 LL128 被禁（PCIe 不保证写序），指定它会得到 "no algorithm/protocol available" 一类错误，只能在 Simple 与 LL 之间选。

   </details>

7. 发起 5 个 `async_op=True` 的 all_reduce 后，在调用它们的 `wait()` 之前对一个与通信无关的 tensor 调了 `.item()`。重叠还在吗？

   <details markdown="1"><summary>答案</summary>

   不在。`.item()` 是到 pageable 内存的 `cudaMemcpy`，等于当前 stream 同步加 CPU 阻塞：CPU 停在这一行，后续计算 kernel 无法提前入队，GPU 队列跑空，trace 上出现空洞、通信独占 GPU。与 tensor 是否参与通信无关——它同步的是 stream，不是那个 tensor。

   </details>

8. 4 节点 × 8 卡 = 32 rank：ring 与 NCCL 的 tree（节点内链 + 节点间树）各走几步？延迟账差多少倍？

   <details markdown="1"><summary>答案</summary>

   ring $$2(n-1) = 62$$ 步；tree 节点内 7 步 + 节点间 $$\log_2 4 = 2$$ 步、再乘 2 = 18 步。延迟账差约 3.4 倍（32 节点时是 510 vs 24，差一个数量级），带宽账 ring 好 30%——所以 4 节点上 Tree 的优势区间比 32 节点窄得多，交叉点更早回到 Ring。

   </details>

9. TP=4 的 decode，batch 32 token、hidden 4096、BF16：每层 all_reduce 多大？在 8 卡 H100 节点上取 4 卡做 TP，默认配置下会走哪个后端？60 层模型一步做几次、假设每次省 5 µs 是多少？

   <details markdown="1"><summary>答案</summary>

   $$32 \times 4096 \times 2$$ B = 256 KB。4 卡 H100 的 `CUSTOM_ALL_REDUCE_MAX_SIZES` 是 32 MB，256 KB 走 custom all-reduce（4 卡 32 KB–256 KB 是它相对 NCCL symm mem 的优势区间）。每层 attention 与 MLP 各一次，60 层 120 次，每次省 5 µs 就是每步 0.6 ms。

   </details>

10. hidden 4096、top-4、EP 跨 4 节点、FP8 dispatch（per-128 scale）：每份拷贝多少字节？每 token dispatch 多少字节？平坦 all_to_all 与按节点去重下每 token 各走网卡几份？

    <details markdown="1"><summary>答案</summary>

    每份 $$4096 + (4096 / 128) \times 4 = 4096 + 128 = 4224$$ B；每 token $$4 \times 4224 \approx 16.9$$ KB。平坦 $$k(1 - 1/N) = 4 \times 3/4 = 3$$ 份；去重 $$N(1 - (1 - 1/N)^k)(1 - 1/N) = 4 \times (1 - 0.75^4) \times 0.75 \approx 2.05$$ 份——$$k$$ 与 $$N$$ 都小时去重收益（3 → 2.05）比 DeepSeek-V3 形状（7 → 4.6）小。

    </details>

### B. 跨篇综合（5 题）

1. DDP 默认 25 MB 的 bucket，在 8 卡 H100 单机与 64 卡跨机（NDR 每 GPU）上各处在曲线哪一段？NCCL 会为它选什么算法？框架侧还能做什么？

   <details markdown="1"><summary>答案</summary>

   - [《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)：单机拐点约 9 MB（Ring），25 MB 刚过拐点；64 卡拐点约 92 MB，25 MB 只到平台的两成左右。
   - [《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)：64 卡 25 MB 上 ring 的步数太多。32 节点算例里 25 MB 选 NVLSTree，比 Ring 快约 2.2 倍（753 µs 对 1677 µs）；没有 NVSwitch 时选 Tree，仍比 Ring 快约 2 倍。
   - [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)：bucket 本身已是合并，框架侧能做的是保证重叠不被 `.item()`、`cudaFree`、`wait()` 放早杀掉，以及调大 `bucket_cap_mb` 让消息离平台更近（代价是重叠的粒度变粗）。

   </details>

2. 两机 16 卡 nccl-tests 的大消息 busbw 只有单机的 1/30，而不是预期的 1/8–1/10。按层列出你要看的东西。

   <details markdown="1"><summary>答案</summary>

   [《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)的决策树"多机远差于单机"，按层往下看：

   1. 先看 `NCCL_DEBUG=INFO` 是 `Using network IB` 还是 `Socket`（回落到 Socket 说明[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)讲的那条 RDMA 路径根本没被用上——查 `ibstat`、`ulimit -l`、`NCCL_IB_HCA`）。
   2. 再看连接行末尾有没有 `/GDRDMA`（没有就是 GDR 没开，数据经主机内存，见《RDMA 与 GPUDirect》）。
   3. 再对照 `via NET/IB/<dev>` 的 dev 与[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)里 `topo -m` 的 `PIX` 网卡是否一致、`NET/IB : Using` 列了几张网卡（每节点网卡数 < GPU 数时上限被分摊）。
   4. RoCE 查 PFC / ECN 与丢包计数（《硬件互联》、《RDMA 与 GPUDirect》）。
   5. 最后用《RDMA 与 GPUDirect》的 `ib_write_bw --use_cuda` 分段测：主机内存版就不到线速，问题在 NCCL 之下。

   </details>

3. PD 分离里 decode 实例要从 prefill 实例拉 1.25 GiB 的 KV。为什么用单边 RDMA 而不是 NCCL？带宽上限由什么决定？GDR 不可用时会怎样？

   <details markdown="1"><summary>答案</summary>

   - [《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)：点对点、动态对端、无归约、要与计算解耦、按请求隔离失败，NCCL 的静态 communicator 与集合语义相反；vLLM 由 decode 侧 READ。
   - [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)：单边 READ / WRITE 对端 CPU 不参与，需要对端地址与 rkey，所以 KV pool 要在初始化时整体注册（GB 级注册百毫秒级，不能在数据面上做）。
   - [《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)：上限是每 GPU 一张的 400 Gb/s 网卡（50 GB/s）而不是 NVLink，TP8 每 rank 160 MiB 约 3.4 ms；GPU 与 NIC 要 `PIX`。GDR 不可用时回到《RDMA 与 GPUDirect》的路径 B：`kv_buffer_device=cpu`，多一次 PCIe 拷贝、主机内存回到数据面。

   </details>

4. custom all-reduce 与 DeepEP 的 low-latency kernel 都绕开了 NCCL，各自在算哪本账？它们共同依赖什么、共同放弃了什么？

   <details markdown="1"><summary>答案</summary>

   - [《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)：custom AR 算的是 α——128 KB 在 NVLink 上不到 1 µs，省的是同步，14 步握手 → 2 次 barrier（对照的是传统 NCCL ring；开对称内存后 8 卡的优势区间只剩 16 KiB–128 KiB）。
   - [《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)：DeepEP low-latency kernel 算的是发起速率——逐份直写 1024 条 7.4 KB 消息要 6 条 / µs，CPU proxy 给不了，IBGDA 让 warp 自己写 WQE。
   - **共同依赖**：预先建立、地址固定的对称 / IPC 显存（custom all-reduce 的 IPC 句柄与 `RankData`，DeepEP 的 NVSHMEM 对称堆与 worst-case 槽位），因此都能捕获进 CUDA Graph（不好捕获的是 [ProcessGroupNCCL](/pytorch-communication-stack-processgroupnccl-and-streams.html) 的 watchdog、event 与 CPU 侧逻辑；vLLM 用 PyNccl 直接调 NCCL，也能捕获）。
   - **共同放弃**：[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)里多 channel 流水换来的大消息带宽；跨节点通用性（custom all-reduce）或大 batch（low-latency kernel 的 `num_max_dispatch_tokens_per_rank`）；容错。

   </details>

5. 64 卡任务第 3000 步 hang。用[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)、[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)、[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)、[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)各一条线索，说出你判断"是代码还是环境"的顺序。

   <details markdown="1"><summary>答案</summary>

   - [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)：等的是 watchdog 的 host 时钟 10 分钟，超时后自动 dump Flight Recorder（默认开启，2000 条）。
   - [《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)：`fr_trace.py` 对齐——各 rank 最后一次操作不一致（seq、形状、dtype）是前四类 hang，是代码（第 3000 步而不是第 1 步，最常见是数据相关的分支或空 tensor）；一致则是后两类，转环境。
   - [《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)：环境侧看 proxy 线程是否还活着（`NCCL_PROXY_DUMP_SIGNAL`）、对端 rank 是否存活、send / recv 是否配对在同一 group。
   - [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)：日志 `status=12` 是传输超时（约 30 s 后出现，查线缆、GID、PFC），`status=13` 是 RNR——对端没 post recv，通常对端已 hang 或崩溃，回到 hang 排查而不是网络。

   </details>

### C. 面试题（7 题）

1. profiler 说通信占了迭代时间的 40%。你怎么判断该换算法、换硬件，还是什么都不用换？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 先算账：消息多大、几个参与者，用 $$T = \text{步数} \times \alpha + \text{字节} / \beta$$ 算理论值，看在拐点 $$S^* = n\alpha\beta$$ 哪一侧。
   2. 延迟侧（几十 KB）：合并、减步数（Tree）、降 α（LL、NVLink），换网卡无效。
   3. 带宽侧（几百 MB）：看链路走对没有（`via P2P` 还是 `SHM`、`GDRDMA` 有没有）、channel 数、协议。
   4. 与 nccl-tests 基线比：训练 kernel 时长远长于基线是 straggler 或 SM 争抢，不是带宽。
   5. 重叠有没有发生——通信藏在计算后面时 40% 可能不需要处理。
   6. 是否有 straggler：对照各 rank 的 trace。
   7. 是否有别的通信组共用同一张网卡：TP 占满节点时 DP / PP / CP 都压在每 GPU 的网卡上，一个窗口的下限是经这张网卡的字节总和 / β，单组对照 nccl-tests 基线会把被分走的带宽误判成 NCCL 慢。

   **追问方向**：怎么从曲线反推 α 与 β；重叠失效的常见原因；多个通信组共用网卡时怎么按进程组限 SM（`config.max_ctas`）、怎么分网卡份额（`config.traffic_class` 加交换机 QoS）。

   **好答案与一般答案的区别**：一般答案直接列环境变量；好答案先把这次通信归到某一本账、再对照理论值与 nccl-tests 基线，最后才谈调参。

   </details>

2. 讲一遍 `dist.all_reduce(t)` 从 Python 调用到字节上网线经过了什么。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. c10d：`distributed_c10d.py` → `ProcessGroup` 算子 → `ProcessGroupNCCL::all_reduce`（communicator 建组时已创建，`ncclUniqueId` 经 TCPStore 分发）、选 stream、让它等当前 stream 的 event、输入放进 `InputTensorShelf`、`ncclAllReduce`、record end event、交给 watchdog。
   2. NCCL 执行期：查调优表选算法 × 协议、切 channel、一个 kernel nChannels 个 block；初始化期已做完拓扑探测、路径、图搜索、transport。
   3. 节点内：kernel 经 NVLink P2P 直接读写对端显存，LL / LL128 / Simple 决定 flag 与数据怎么放。
   4. 跨节点：kernel 写 channel buffer，proxy 线程 post RDMA WRITE + IMM，网卡经 GPUDirect 直接 DMA 显存（同 switch 下不到 root complex）。
   5. 对端反向走一遍。
   6. 完成：end event 被记录，`wait()` 让当前 stream 等它。

   **追问方向**：`async_op` 两种模式的 stream 差别；第一次调用为什么慢（lazy connect）；GDR 不生效时数据走哪。

   **好答案与一般答案的区别**：一般答案停在 "NCCL 做 ring all_reduce"；好答案能说出每一层的文件位置与两本账在该层的形态。

   </details>

3. 你为 8 卡 H100 训练集群写硬件与网络的验收要求，会写哪几条，各基于什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 每 GPU 一张网卡、与 GPU 同 PCIe switch（`topo -m` 全 `PIX` / `PXB`）——GDR 的条件与并行用满节点间带宽。
   2. 网卡与 PCIe 匹配（NDR 配 5.0，约 78%），否则被 PCIe 卡住。
   3. `nvidia-smi topo -m` GPU–GPU 全 `NV18`，`nvlink -s` 无 inactive，`-p2p r` 无 `NS`。
   4. ACS 关闭、IOMMU 确认，`p2pBandwidthLatencyTest` 对比。
   5. NUMA Affinity 列有值，每台机器 GPU–NIC 映射一致（`topo_map.py` diff）。
   6. RoCE 必须配 PFC + ECN，IB 检查 `ibstat` Rate。
   7. rail-optimized 组网、任务整机同 leaf 组分配。
   8. 验收数字：nvbandwidth、`ib_write_bw --use_cuda` 接近线速，nccl-tests 单机平台 350–480 GB/s、两机 ×8 H100 NDR 的跨机 busbw 330–470 GB/s（8 张网卡合计 400，两节点选 Tree 时可以超过）。

   **追问方向**：fat-tree 超额订阅对跨 leaf β 的影响；容器里 GDR 需要什么（peermem / DMA-BUF、IPC namespace）；IBGDA 的驱动要求。

   **好答案与一般答案的区别**：一般答案说"要有 IB 和 NVLink"；好答案给出每条要求背后的路径类型、带宽比例与验收数字。

   </details>

4. 为什么同一个 NCCL 在不同机器上选不同的算法与协议？什么时候该手工设 `NCCL_ALGO`？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 决策来自调优表 $$T = \text{lat} \times \text{latCount} + S / (1000 \times \text{bw})$$，lat 与 bw 按拓扑、算法、协议分别算。
   2. NVSwitch → NVLS 可用，交换机内归约一步完成，约 1 MB 以上胜 ring。
   3. 有 NVLink 无 NVSwitch → LL128 可用（依赖 NVLink 写序），约 1.3 到 8 MB 之间 Ring + LL128，更小 Ring + LL，更大 Ring + Simple。
   4. 纯 PCIe → LL128 被禁，只剩 Simple / LL。
   5. 多节点 → ring 步数 $$2(n-1)$$ 线性增长，tree 只要节点内 $$p - 1$$ 加节点间 $$\log_2 N$$、再乘 2，中小消息选 Tree；有 NVSwitch 时大消息选 NVLSTree。
   6. 手工设的代价：H100 NVSwitch 1 GB 强行 Ring 慢 1.3 倍、32 节点 25 MB 慢 2.2 倍、64 KB 慢 8.6 倍；只有 TUNING 日志与 nccl-tests 扫描证明自动选择在某个大小上明显错时才覆盖，且写进 tuner 配置而不是全局 env。

   **追问方向**：LL / LL128 / Simple 各怎么传数据；channel 数怎么定、小消息为什么缩；tuner 插件接口。

   **好答案与一般答案的区别**：一般答案背"小消息 Tree、大消息 Ring"；好答案能用两本账解释每台机器上的交叉点为什么在那里。

   </details>

5. 推理团队说 TP decode 的 all_reduce 延迟太高，要不要自己写一个通信原语？给出判断依据。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 先算：128 KB 在 NVLink 上 $$S/\beta$$ 不到 1 µs，全部是 α，NCCL 模型约 15 µs（基础开销 6.6 µs + 14 步 × 0.6 µs）。
   2. 先看走了哪个后端：vLLM 已有 custom AR（8 卡 < 256 KB one-shot）、torch symm mem（256 KB–64 MB 多播）、PyNccl 兜底，启动日志有后端列表与禁用原因。
   3. TP 是否跨节点——跨节点就没有 IPC 路径，应改用 PP。
   4. 自己写的五条判据：消息 < 几百 KB、节点内或对称 buffer 可达、地址固定、每步上百次、失败可整体重启。
   5. 代价：放弃大消息带宽（one-shot 读 $$(n-1)S$$）、跨节点、重叠编排与容错。
   6. 收益量级：80 层 160 次、按模型每次省约 7 µs 就是每步约 1.1 ms——前提是基线为传统 NCCL ring；若 NCCL 已启用对称内存，8 卡上 custom AR 的优势区间只剩 16 KiB–128 KiB，128 KB 及以上收益为负。

   **追问方向**：CUDA Graph 捕获时 IPC 地址怎么处理（`register_graph_buffers`）；为什么最小的消息上 NCCL 对称内存反而更快；PyNccl 为什么绕开 ProcessGroupNCCL。

   **好答案与一般答案的区别**：一般答案说"custom all-reduce 快"；好答案先证明这是 α 的账、再确认现有后端链的落点、再用五条判据决定。

   </details>

6. 设计一个 EP=64、跨 8 节点的 MoE 层的通信方案，prefill 与 decode 分别怎么做？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 先算字节：hidden 7168、top-8，FP8 dispatch 59 KB / token、BF16 combine 115 KB，跨节点比例 7/8。
   2. prefill 是网卡带宽的账：按节点去重（RDMA 到同号 GPU 再 NVLink 转发）把每 token 网卡份数 7 → 4.6，group-limited routing 限 4 节点 → 3.2，一层从 12.5 ms 压到 5.6 ms；用 DeepEP normal kernel 在 comm stream 上占 20 个 SM，与专家 GEMM 重叠。
   3. decode 是发起速率的账：1024 条 7.4 KB 消息，用 DeepEP low-latency（IBGDA、worst-case 槽位、无 host 同步、可捕获），双 micro-batch 用 `return_recv_hook` 让 RDMA 在无 kernel 时进行。
   4. 不用 NCCL 路径的原因：变长 split 要先交换 counts + D2H 同步、不可捕获；改成逐份直写又要 6 条 / µs，CPU proxy 给不了。
   5. 负载：专家热点让最慢的 rank 决定时间，看 `num_tokens_per_rank` 与 `*_wait_recv_cost_stats`，用 EPLB。
   6. 硬件要求：网卡支持 IBGDA、`NVSHMEM_IB_ENABLE_IBGDA=1`、EP 的节点数与 group routing 匹配。

   **追问方向**：EP 与 TP / DP 叠加时多出哪些通信；`all_to_all_vdev` 与 GIN 是什么；为什么 decode 不是纯延迟账。

   **好答案与一般答案的区别**：一般答案说"用 DeepEP"；好答案分开两种形态各算一遍账，说出去重与 group routing 各压掉多少、LL kernel 用什么换了什么。

   </details>

7. 解释 TCP、RDMA、RDMA + GPUDirect 三条路径的差别，以及为什么 400 Gb/s 时代 GPUDirect 是必需而不是锦上添花。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. TCP：每端 2 次拷贝、主机内存每字节 4 次访问、每个 MSS 要 CPU，跑满一张 400 Gb/s 网卡要约 10–25 个核（全 offload 下单核约 42 Gb/s，长短流混跑约 24 Gb/s），8 张网卡收发同时满速在主机内存上 3.2 TB/s——原理上跑不满。
   2. RDMA 三个承诺（kernel bypass、zero copy、CPU offload）把 CPU 参与降到每个消息 post / poll，但不开 GDR 仍有 1 次到 pinned staging 的拷贝，A100 / PCIe 4.0 上 D2H 与 NIC DMA 共享主机内存、实际不到 25 GB/s。
   3. GDR：网卡经 PCIe P2P 直接 DMA GPU BAR1，0 拷贝、switch 内一跳，上限 min(NIC, PCIe) = 50 GB/s（H100），8 卡 400 GB/s、主机内存流量 0。
   4. 条件：GPU 与 NIC 同 root complex（默认 `PXB`）、peermem 或 DMA-BUF、Ampere 需 flush。
   5. 延迟：空载同 ToR 单跳下 IB 与 RoCE 的单向延迟都在 1 µs 量级（往返约 2 µs），TCP RTT 约 20–50 µs；IB 与 RoCE 的差别在 RoCE 要靠 PFC + ECN / DCQCN 才无损、生产环境 p99 可达 90 µs。RDMA 还多了连接建立与注册两项初始化开销。

   **追问方向**：NCCL 为什么用 WRITE + IMM 而不是 SEND / RECV；MR cache 为什么存在；RoCE 与 IB 在寻址与拥塞控制上的差别。

   **好答案与一般答案的区别**：一般答案说"RDMA 绕过内核所以快"；好答案能算出 CPU 核数与内存带宽为什么在 400 Gb/s 上成为硬上限，并说出 GDR 的拓扑条件。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出八篇各讲什么；知道 α-β、ring、busbw、`PIX` / `SYS`、GDR、LL / LL128 / Simple、proxy、watchdog、Flight Recorder、custom all-reduce、IBGDA 这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一份 nccl-tests 曲线或一份 `NCCL_DEBUG=INFO` 日志，能指出它在哪一层偏离理论值<br/>拿到一次 hang 的 FR dump 能说出是代码还是环境 |
| 能教人 | C 组每题能给出全部要点并预判追问；能解释八篇里每个反直觉结论（换快网卡对小消息无效、busbw 可以超过链路带宽、Tree 在大规模上比 Ring 快一个量级、`wait()` 不阻塞 CPU、所有 rank 停在同一处却只有一个 rank 有责任、custom AR 在最小消息上输给 NCCL、EP=64 的 decode 有 3/4 是字节）为什么成立 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的"必记"，再回该篇正文；能在一台新机器上按 comm-probe 的顺序跑一遍（画拓扑 → 测链路 → nccl-tests 对照 → 检查重叠与后端 → 算 all_to_all 的账）并解释每一处差距，才算真正掌握。

## 六、下一步

八篇讨论的只是通信层：数据如何在 GPU 之间、节点之间流动，由哪些软硬件承载，代价是多少，如何测量与排障。以下方向与它紧邻，但不在范围内：

- **并行策略的设计**：数据并行、张量并行、流水线并行、专家并行、FSDP / ZeRO 的分片规则与配置选择，在[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。本系列只把它们产生的通信模式（哪种原语、多大消息、多少参与者、在不在关键路径上）作为输入，不讨论怎么切分模型。
- **训练系统的容错与弹性**：节点失败后的恢复、checkpoint、弹性伸缩，同在上面那个系列。本系列[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)讨论如何定位一次 hang，但不讨论定位之后如何自动恢复训练。
- **推理引擎的调度与 KV cache 管理**：continuous batching、分页管理、prefix caching、PD 分离的调度策略，在[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)。本系列[《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)只讨论 KV 从一张卡搬到另一张卡的传输层，不讨论何时搬、搬谁。
- **kernel 内部**：一个 CUDA kernel 的访存与占用率怎么优化，在[《GPU Kernel 工程》](/gpu-kernel-engineering.html)。本系列会读 NCCL 的设备侧原语源码，也会讲 vLLM 的 custom all-reduce kernel 与 DeepEP 的 dispatch / combine kernel 的结构，但不优化它们。
- **模型作为计算对象的算量**：参数量、FLOPs、KV cache 字节，在[《现代 LLM 结构：从 GPT-2 到今天的演进》](/llm-architecture-evolution-roadmap-from-gpt2.html)——本系列用到的每 token KV 字节与 hidden 维度从那里出发。
- **通用网络知识**：TCP/IP、以太网交换、路由。假设读者作为后端工程师已经具备；本系列只讲 RDMA 与 GPU 相关的部分。
- **集群网络的物理设计与运维**：交换机选型、布线、fat-tree 的层数与超额订阅比。[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)会在拓扑一节提及它们对通信的影响，但不展开。
- **NVIDIA 之外的通信栈**：AMD 的 RCCL 与 CUDA 版 NCCL 高度对应，华为 HCCL、Intel oneCCL 结构类似；正文在相关位置提及，不展开。
- 本系列在整张地图上的位置（计算栈的「GPU 计算软件栈」）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《通信与互联：从 NCCL 到 RDMA》](/communication-and-interconnect-for-ai-infra.html)。

[^q0]: 八个：这次通信传了多少字节、多少参与者、理论上要多久、是延迟还是带宽主导（α-β 模型、拐点 $$S^* = n\alpha\beta$$）；数据走了哪条物理链路、上限多少（`nvidia-smi topo -m` 的六个等级、NVLink / PCIe / IB 的单向带宽）；跨机时经过主机内存了吗、GPUDirect 生效了吗（三条路径、`NCCL_NET_GDR_LEVEL`）；NCCL 为什么选这个算法与协议、切了几个 channel（调优表、LL / LL128 / Simple、Ring / Tree / NVLS）；框架侧有没有浪费它、重叠发生了吗（stream / event 语义、重叠杀手、合并）；实测曲线和理论差在哪、hang 住是谁在哪一次操作上（曲线读法、六类 hang、Flight Recorder）；推理的小消息为什么绕开 NCCL、KV 该用什么传（custom all-reduce 的 α 账、单边 RDMA）；MoE 一层 all_to_all 搬多少字节、decode 为什么不能靠 proxy（每 token $$k$$ 份、按节点去重、发起速率与 IBGDA）。详见[第二章](#二逐篇回顾)。
[^q1]: $$T_{\text{ring}} = 2(n-1)\alpha + \frac{2(n-1)}{n}\frac{S}{\beta}$$，8 卡 25 GB/s 上 1 GB 约 70 ms、64 KB 约 145 µs；拐点 $$S^* = n\alpha\beta$$、90% 平台约 $$9\,S^*$$；busbw = algbw × $$\frac{2(n-1)}{n}$$；NVLink 单向 A100 300 / H100 450 GB/s，PCIe 4.0 / 5.0 x16 单向 32 / 64 GB/s，HDR 25 / NDR 50 GB/s，网卡约为 PCIe 的 78%；GDR 上限 min(NIC, PCIe)，A100 配 NDR 卡在 32 GB/s；`NCCL_P2P_LEVEL` / `NCCL_NET_GDR_LEVEL` 默认 `PXB`；LL 50%、LL128 94%、Simple 接近 100%；32 节点 ring 510 步 vs tree 24 步；watchdog 1 s、timeout 10 分钟、超时后 15 s 退出；64 卡跨机拐点约 92 MB；8×H100 拐点约 9 MB（Ring，α 是每跳）、单机平台 350–480 GB/s、跨机 busbw 330–470 GB/s；decode TP 128 KB、NCCL 模型 15 µs、custom AR 14 步 → 2 步、8 卡 < 256 KB one-shot、上限 8 MB、开对称内存后优势区间只剩 16 KiB–128 KiB；Llama-3-70B KV 320 KB / token；MoE FP8 dispatch 59 KB、BF16 combine 115 KB、网卡份数 7 → 4.6 → 3.2、EP=64 decode 429 / 487 µs。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章的三段自测：A 组 10 题判断与计算（至少 8 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 7 道面试题（每题说出一半以上要点）；D 组的表给出"读过 / 掌握 / 能教人"三级的表现，最后一条判据是能在一台新机器上按 comm-probe 的顺序跑一遍并解释每一处差距。详见[第五章](#五通关自测)。
