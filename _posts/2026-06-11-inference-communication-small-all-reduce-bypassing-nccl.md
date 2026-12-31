---
layout: post
series: communication-and-interconnect
title: "通信与互联（09）：推理侧的通信（上）——小消息 all_reduce 为什么绕开 NCCL"
subtitle: "Communication in Inference, Part 1: Why Small all_reduce Calls Bypass NCCL"
tags: [NCCL, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-06-11
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0、NCCL 2.32.3 发布于本文日期之后。

前面几篇讲的通信，默认场景是训练：一次传几十 MB，参与的卡固定，通信还可以和计算重叠。[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)里的多条 channel、分块流水、三种协议，都是为这种大消息准备的。

推理里的通信不一样。大模型生成文字分两个阶段：**prefill** 把整段输入一次算完，**decode** 每次只生成一个 token。模型一张卡放不下时，用张量并行（Tensor Parallelism，TP）把每层拆到几张卡上，每层要做两次 all_reduce 把各卡的结果加起来。decode 一步只有几个 token，每次 all_reduce 只有几十到几百 KB，但一步要做一百多次。

[vLLM](# "tip: 使用最广的开源大模型推理引擎之一，负责把请求拼成 batch、调度 prefill 和 decode、管理 KV cache")没有直接用 NCCL 做这件事，而是自己写了一个 all_reduce kernel，后来又接入了更快的几种。本篇讲清楚它为什么这样做，以及这些 kernel 怎样工作：

> **8 卡 TP 的 decode，每层两次 128 KB 的 all_reduce。按模型估算，NCCL 一次约 17 微秒，vLLM 的 custom all-reduce 约 10 微秒。这 7 微秒省在哪里？[^q0] 有了 NVSwitch 的多播，还能再省掉什么？[^q1] 一次调用到底由谁来做？[^q2] decode 会录成 CUDA Graph 反复回放，录的时候还不知道对端地址，怎么办？[^q3] 为什么这套做法不能用在训练的梯度同步上？[^q4]**

本文的源码以 vLLM v0.35.0、它锁定的 FlashInfer 0.7.6.post1、NCCL 2.32.3、PyTorch 2.16.0 为准。文中的时间都是用公开标称值和 NCCL 调优常数推算的，不是某台机器的测量结果。

## 一、总览：推理里的两类通信

### 1. 两篇一起回答什么

推理里值得单独讲的通信有两类：

![推理里的两类通信：机器内 decode 的 all_reduce，与机器之间的 KV cache 传输](/img/in-post/inference-communication-two-paths.svg)

第二类来自 **PD 分离**：把 prefill 和 decode 放到两组机器上，互不打扰。prefill 算出来的 KV cache（每个 token 在每层留下的 K 和 V，decode 每一步都要读）就得从一组机器搬到另一组。

两类通信都没有走 NCCL 的常规路径，但原因相反：

| | decode 的 all_reduce | KV cache 传输 |
|---|---|---|
| 一次多大 | 几十到几百 KB | 几百 MB 到几 GB |
| 多久一次 | 每层两次，一步一百多次 | 每个请求一次 |
| 时间花在哪 | 每次调用的固定开销（α） | 字节除以带宽（β） |
| 参与者 | 固定的几张卡，在一台机器里 | 一对一，请求来了才知道是谁 |
| 要不要求和 | 要 | 不要 |
| 要的是什么 | 少等几次 | 跑满网卡，不占 GPU |
| 由谁搬 | GPU 上的一个小 kernel | 网卡 |

Table: 推理里两类通信的对照

两篇各讲一类。它们没有先后依赖，放在一起是因为用的是同一把尺子：先算清时间花在 α 还是 β 上，再决定由谁来搬。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：推理侧通信总图（上篇视角）：蓝色的 all_reduce 是本篇的内容，灰色的 KV cache 传输是下篇的内容
flowchart TB
  subgraph UP["上篇：decode 的 all_reduce，省的是每次调用的固定开销"]
    direction TB
    A1["<b>算账</b><br/>• 128 KB 搬过去只要 0.5～2 µs<br/>• 时间花在一次次握手上"]
    A2["<b>换 kernel</b><br/>• 直接读对端显存<br/>• 让 NVSwitch 多播、求和"]
    A3["<b>用起来</b><br/>• 每次选一个后端<br/>• 录进 CUDA Graph"]
    A1 -->|"少握手，不必少传字节"| A2 -->|"不止一种，各有适合的大小"| A3
  end
  subgraph DOWN["下篇：KV cache 传输，要的是跑满网卡、不占 GPU"]
    direction TB
    B1["<b>算账</b><br/>• 一个请求 1.25 GiB<br/>• 8 张网卡并行约 3.4 ms"]
    B2["<b>交给网卡</b><br/>• 单边 RDMA：READ 或 WRITE<br/>• 双方的 GPU 继续算别的"]
    B3["<b>用起来</b><br/>• 注册、握手、传输、通知<br/>• 传输库怎样选路"]
    B1 -->|"一对一、不求和、不打扰计算"| B2 -->|"谁发起、怎样知道传完了"| B3
  end
  UP ~~~ DOWN
  classDef on fill:#dbeafe,stroke:#1d4ed8,stroke-width:3px;
  classDef off fill:#f3f4f6,stroke:#9ca3af,color:#6b7280;
  class A1,A2,A3 on;
  class B1,B2,B3 off;
```

| 篇 | 回答的问题 |
|---|---|
| 上（本篇） | 小消息 all_reduce 为什么绕开 NCCL，绕开之后由谁来做 |
| [下](/inference-communication-kv-cache-transfer-across-machines.html) | KV cache 怎样从 prefill 机器搬到 decode 机器，为什么用单边 RDMA |

Table: 两篇各回答什么

### 2. 本篇的主线

本篇按「先算账，再看怎样省，最后看怎样用」组织。省的办法有两步：先让一张卡直接读别人的显存，把 14 次握手降到 2 次；再借 NVSwitch 的多播，连这 2 次也省掉。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算出时间花在握手上，再看两种省法，然后看 vLLM 怎样选、怎样录进 CUDA Graph，最后是边界与排障
flowchart TB
  subgraph WHY["时间花在哪（第二章）"]
    C2["<b>算账（第二章）</b><br/>• 一步 160 次，每次 128 KB<br/>• NCCL：14 次握手一次接一次"]
  end
  subgraph HOW["怎样省（第三、四章）"]
    direction TB
    C3["<b>custom all-reduce（第三章）</b><br/>• 用 CUDA IPC 直接读对端显存<br/>• 开头、结尾各握手一次"]
    C4["<b>让 NVSwitch 帮忙（第四章）</b><br/>• 写一次，交换机送到每张卡<br/>• 数据到了就是信号，不再握手"]
    C3 -->|"剩下的 2 次握手也能省"| C4
  end
  subgraph USE["怎样用起来（第五、六章）"]
    direction TB
    C5["<b>每次选哪个后端（第五章）</b><br/>• 挨个问：这一次你接不接<br/>• 大小、拓扑各对应谁"]
    C6["<b>录进 CUDA Graph（第六章）</b><br/>• 录的时候对端地址未知<br/>• 先占槽位，录完再填"]
    C5 -->|"decode 要整段回放"| C6
  end
  subgraph EDGE["边界与排障（第七、八章）"]
    direction TB
    C7["<b>为什么不能用于训练（第七章）</b><br/>• 五个前提，梯度同步一个都不满足"]
    C8["<b>测一测与排障（第八章）</b><br/>• 先看日志里走了哪个后端"]
    C7 ~~~ C8
  end
  C2 -->|"省握手，不是省字节"| C3
  C4 -->|"有好几种 kernel 了"| C5
  C6 -->|"省出来的代价是什么"| C7
  classDef why fill:#fce4ec,stroke:#ad1457;
  classDef how fill:#e3f2fd,stroke:#1565c0;
  classDef use fill:#e8f5e9,stroke:#2e7d32;
  classDef edge fill:#fff3e0,stroke:#ef6c00;
  class C2 why;
  class C3,C4 how;
  class C5,C6 use;
  class C7,C8 edge;
```

**说明**：

- **算账**：128 KB 搬过去只要 0.5～2 µs，其余十几微秒都是固定开销，其中最大的一块是 14 次握手（[第二章](#二算账decode-的-all_reduce-时间花在哪)）。
- **custom all-reduce**：vLLM 自己写的 kernel，机制最简单，也是理解后面几种的基础（[第三章](#三custom-all-reduce直接读对端显存)）。
- **让 NVSwitch 帮忙**：FlashInfer 和 PyTorch 对称内存都用交换机的多播，8 卡 H100 上默认先用的就是 FlashInfer（[第四章](#四让-nvswitch-帮忙多播和交换机求和)）。
- **每次选哪个后端**：一条固定顺序的判断链，看大小、类型和拓扑（[第五章](#五每次调用选哪个后端)）。
- **录进 CUDA Graph**：decode 不再逐个启动 kernel，而是整段回放（[第六章](#六录进-cuda-graph对端地址怎样填进去)）。
- **为什么不能用于训练**：这些 kernel 快，是因为去掉了训练需要的东西（[第七章](#七为什么不能用在训练的梯度同步上)）。
- **测一测与排障**：延迟不对时，按什么顺序查（[第八章](#八测一测与排障)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 算账 | 一次多大、一步几次、NCCL 的 17 µs 与 custom all-reduce 的 10 µs 各由什么组成 |
| 三 | custom all-reduce | CUDA IPC、两次 barrier、one-shot 与 two-shot、什么时候能用 |
| 四 | 让 NVSwitch 帮忙 | FlashInfer 的多播与 −0 哨兵、PyTorch 对称内存、几种做法放在一起比 |
| 五 | 每次调用选哪个后端 | TP 组里有什么、判断链、PyNccl、按大小和拓扑各落到谁 |
| 六 | 录进 CUDA Graph | 能录的三个条件、空槽位怎样变成对端地址 |
| 七 | 为什么不能用于训练 | 五个前提逐条对照 |
| 八 | 测一测与排障 | 从启动日志查到 kernel 名，对照 nccl-tests |
| 九 | 本文小结 | 要点、决策、测试脚本 |
| 十 | 自测 | 6 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、算账：decode 的 all_reduce 时间花在哪

### 1. 一次多大，一步几次

张量并行把每层拆到几张卡上，有两个地方要把各卡的结果加起来：attention 的输出投影之后，MLP 的 down projection 之后。加的是形状为 `[token 数, hidden]` 的张量。decode 每个请求一步只算一个 token，所以 token 数就是 batch 大小：

$$
S = \text{token 数} \times \text{hidden} \times \text{每元素字节数}
$$

以 Llama-3-70B 为例，hidden = 8192，BF16 每个元素 2 字节：

| batch | 一次 all_reduce 的大小 |
|---:|---|
| 1 | 8192 × 2 = 16 KB |
| 8 | 8 × 8192 × 2 = 128 KB |
| 32 | 512 KB |
| 128 | 2 MB |

Table: Llama-3-70B 在不同 batch 下，一次 all_reduce 的大小

模型有 80 层，每层 2 次，一个 decode step 就是 160 次。batch 8 时一步总共 20 MB，但它是 **160 次 128 KB，不是一次 20 MB**，后面的问题都从这里来。

![一个 decode step 里的 160 次 all_reduce](/img/in-post/inference-communication-ar-per-step.svg)

### 2. 搬数据只要 0.5 到 2 µs

8 张 H100 经 NVSwitch 相连，每张卡单向带宽 450 GB/s（标称）。128 KB 的 all_reduce，两种做法各要搬多久：

- **ring**：每张卡收 $$\frac{2(n-1)}{n} S = 1.75 \times 128$$ KB = 224 KB，约 0.5 µs。
- **每张卡直接读其他 7 张卡的数据**：收 7 × 128 KB = 896 KB，约 2 µs。

[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html#二α-β-模型)把一次通信的时间拆成两部分：每次调用的固定开销 α，和字节数除以带宽。这里固定开销有十几微秒（下一小节算），搬数据只有 0.5 到 2 µs。所以 **decode 的 all_reduce 要省的是固定开销，多搬一点数据没关系**。

它在一个 decode step 里占多大？70B 模型分到 8 张卡，每张 17.5 GB 权重，每步至少要从显存读一遍，H100 显存带宽约 3.35 TB/s，至少 5.2 ms。160 次 all_reduce 的时间与它对比：

| 每次 all_reduce | 一步 160 次 | 相当于读一遍权重的 |
|---:|---:|---:|
| 17 µs | 2.7 ms | 52% |
| 10 µs | 1.6 ms | 31% |

Table: 一个 decode step 里 all_reduce 的总时间（Llama-3-70B、8 卡 H100，推算）

每次省 7 µs，一步就省约 1.1 ms。

![decode 的 all_reduce 是纯延迟：带宽项、α 与一个 step 的分量](/img/in-post/inference-communication-decode-budget.svg)

### 3. NCCL 的固定开销有哪些

NCCL 源码里有一张调优表，用来估算每种算法的时间（[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#九调优表给每种组合填延迟和带宽)讲过它怎样用）。小消息的延迟由两个数决定：每次调用付一次的基础开销，和每走一步付一次的握手开销。

| 常数（µs） | 算法 | LL | LL128 | Simple |
|---|---|---:|---:|---:|
| 基础开销 `baseLatencies` | Tree | 6.8 | 14.0 | 8.4 |
| ^^ | Ring | 6.6 | 14.0 | 8.4 |
| 每一步 `hwLatencies`（NVLink） | Tree | 0.6 | 1.25 | 4.0 |
| ^^ | Ring | 0.6 | 1.9 | 3.4 |
| ^^ | NVLS | - | - | 25 |

Table: NCCL 2.32.3 `ncclTunerConstantsDefaults` 里和小消息有关的常数

8 卡的 ring 做一次 all_reduce 要走 $$2(n-1) = 14$$ 步，代进去：

| 算法与协议 | 基础开销 + 步数 × 每步 | 延迟 |
|---|---|---:|
| Ring + LL | 6.6 + 14 × 0.6 | ≈ 15.0 µs |
| Tree + LL | 6.8 + 2 × 7 × 0.6 | ≈ 15.2 µs |
| NVLS + Simple | 单独的常数 | 25 µs |
| Ring + LL128 | 14.0 + 14 × 1.9 | ≈ 40.6 µs |
| Ring + Simple | 8.4 + 14 × 3.4 | ≈ 56.0 µs |

Table: 8 卡单机各组合的 all_reduce 延迟（按上表常数推算，不是实测）

最快的也要 15 µs，其中一大半是握手：

![NCCL 在小消息上的固定开销：基础开销加 14 步串行握手](/img/in-post/inference-communication-nccl-latency-parts.svg)

**说明**：

- **基础开销**：CPU 上准备参数、启动 kernel，加上 kernel 自己的开头和结尾。
- **每一步的 0.6 µs**：等上一张卡的 flag 到达、读数据、相加、写给下一张卡、写 flag。第 k 步要用第 k−1 步的结果，所以 14 步只能一步接一步。
- **协议**：LL 协议每 8 字节数据带 8 字节 flag，浪费一半带宽，换来最低的每步延迟。LL128 和 Simple 带宽高，但每步更慢，小消息上不划算。
- **proxy 线程不在这笔账里**：一台机器内走 NVLink，数据由 GPU kernel 直接搬，proxy 只参与建立连接。TP 一旦跨机器，每步都要经过 proxy 提交网卡请求、等它完成，延迟会跳到几十微秒。

### 4. 17 µs 与 10 µs：7 µs 省在哪里

vLLM 的 custom all-reduce 换了一种走法：每张卡直接读其他 7 张卡的数据，自己加。中间不需要接力，只在开头和结尾各等一次大家。

它没有现成的耗时模型，这里借用 NCCL 的常数：基础开销同样算 6.6 µs，每次握手同样算 0.6 µs。一次 128 KB 逐项对比：

| 开销 | NCCL（Ring + LL） | custom all-reduce | NCCL 多付 |
|---|---:|---:|---:|
| 基础开销 | 6.6 µs | 6.6 µs（假设相同） | 0 |
| 等对端 | 14 次 × 0.6 = 8.4 µs | 2 次 × 0.6 = 1.2 µs | 7.2 µs |
| 搬数据 | 224 KB，约 1.6 µs | 896 KB，约 2.0 µs | −0.4 µs |
| 合计 | 约 17 µs | 约 10 µs | 约 7 µs |

Table: 8 卡 128 KB all_reduce 的开销逐项对比（按 NCCL 调优常数推算，不是实测）

![8 卡 128 KB all_reduce：NCCL 与 custom all-reduce 的时间各花在哪几段](/img/in-post/inference-communication-nccl-vs-custom-time.svg)

**说明**：

- **差额全部来自少等几次**：每张卡的输入一开始就都在各自的显存里，没有理由排队接力。
- **搬数据反而多付一点**：它读 4 倍的字节，但走满 NVLink 的 450 GB/s。NCCL 给 Ring + LL 估的 all_reduce 带宽是 80.6 GB/s（按 128 KB 输入算），所以只差 0.4 µs。
- **启动 kernel 不在差额里**：vLLM 用 NCCL 时也是直接调 `ncclAllReduce`，两边都只启动一个 kernel，而且 decode 时两边都能录进 CUDA Graph。

所以这 7 µs 是用**多读字节**换**少等几次**。消息小的时候划算；消息大了，多读的字节会超过省下的等待。

> [!NOTE] 对比的是 NCCL 的默认路径
> 表里的 NCCL 是默认的 ring，数据要经 channel buffer 中转。NCCL 也能打开对称内存，直接读写对端，固定开销会小很多，vLLM 团队测过 8 卡时 128 KB 以上反而是它更快。这条路默认关闭，[第四章](#4-pytorch-对称内存让交换机把和算好)再讲。

## 三、custom all-reduce：直接读对端显存

让一张卡读到另一张卡的显存，要解决三件事：怎样拿到对端的地址，怎样知道对端的数据准备好了，读完怎样通知对端可以改了。本章按这个顺序讲。

实现分两层：GPU kernel 在 `csrc/custom_all_reduce.cuh`，启用判断和缓冲区管理在 Python 的 `CustomAllreduce` 类。

### 1. IPC 与共享缓冲区：让一张卡读到别人的显存

[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)讲过 GPUDirect P2P：有 NVLink 或 PCIe 相连的两张卡，一张卡上的 kernel 可以直接读写另一张卡的显存。但 vLLM 的每张卡由一个单独的进程管，一个进程里的指针，另一个进程不认识。

**CUDA IPC** 解决的就是这件事，分三步：

1. 拥有显存的进程用 `cudaIpcGetMemHandle` 把一块显存导出成**句柄**，一小段可以发给别人的数据。
2. 各进程互相交换句柄。vLLM 用 gloo 在 CPU 上交换。
3. 拿到句柄的进程用 `cudaIpcOpenMemHandle` 打开它，得到一个**自己能用的指针**，指向对方那张卡的显存。

> [!NOTE] Java 经验参照：映射同一块内存的两个进程
> 两个 Java 进程用 `FileChannel.map` 映射 `/dev/shm` 下的同一个文件，各拿到一个 `MappedByteBuffer`，底层是同一批物理页。CUDA IPC 是同样的思路，有三处不同：映射的是**另一张卡**的显存，访问要经 NVLink 或 PCIe；双方约定的不是文件路径，而是交换来的句柄；对方什么时候能看见写入，操作系统不管，要靠下一节的 flag 自己做。

`CustomAllreduce` 启动时用这个办法建两组共享缓冲区，再加一张地址表：

![rank 0 进程里的三组指针（4 张卡）：meta_ptrs 与 buffer_ptrs 各指向每张卡上的一块显存，rank_data 的一个槽位记着同一个缓冲区在各张卡上的地址](/img/in-post/inference-communication-rank-pointers.svg)

```python title="CustomAllreduce.__init__ 创建两组共享缓冲区和地址表"
# vllm/distributed/device_communicators/custom_all_reduce.py，有删节

# !ref car-meta
self.meta_ptrs = self.create_shared_buffer(ops.meta_size() + max_size, group=group, uncached=True)
# ...

# !ref car-buffer
self.buffer_ptrs = self.create_shared_buffer(max_size, group=group)
# ...

# !ref car-rank-data
self.rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=self.device)
self._ptr = ops.init_custom_ar(self.meta_ptrs, self.rank_data, rank, self.fully_connected)
ops.register_buffer(self._ptr, self.buffer_ptrs)
```

- [`meta_ptrs`](#car-meta)：每张卡一块。前面是握手用的 flag（`Signal`），后面是 `max_size` 字节的中间结果区，给 two-shot 用。
- [`buffer_ptrs`](#car-buffer)：每张卡一块输入缓冲区。逐个启动 kernel 时，输入张量每次在不同地址，来不及交换句柄，就先拷到这块事先共享好的缓冲区里。用 CUDA Graph 时不需要这次拷贝（[第六章](#六录进-cuda-graph对端地址怎样填进去)）。
- [`rank_data`](#car-rank-data)：地址表，共 8 MB。每个槽位是一个 `RankData`，记着「同一个缓冲区在各张卡上的地址」。kernel 只要拿到一个槽位，就知道该去哪几个地方读。

```cpp title="custom_collective_common.cuh：RankData 与 RankSignals"
constexpr int kMaxCustomCollectiveRanks = 16;
struct __align__(16) RankData    { const void* ptrs[kMaxCustomCollectiveRanks]; };
struct __align__(16) RankSignals { Signal* signals[kMaxCustomCollectiveRanks]; };
```

数组长度是 16，因为同一套结构也给 16 卡的 all_gather 用；all_reduce 最多 8 张卡。

### 2. 用 flag 互相等：barrier_at_start 与 barrier_at_end

有了地址还不能马上读：对端可能还没把输入算完。读完也不能马上走：对端可能要改写自己的输入，而别人还没读完。所以 kernel 开头、结尾各要等一次大家。

等的办法是 **flag**：每张卡的 `Signal` 里给每个对端留一个计数器。

```cpp title="custom_collective_common.cuh：Signal 结构"
constexpr int kMaxBlocks = 36;
using FlagType = uint32_t;
struct Signal {
  alignas(128) FlagType start[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType end[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType _flag[kMaxBlocks];  // 本地的期望值，每次 barrier 加 1
};
```

kernel 由最多 36 个 block 并行执行（block 是 GPU 上一组一起调度的线程），每个 block 各等各的，互不影响。每个 block 的前 n 个线程，一个线程负责一个对端：

```cpp title="barrier_at_start：写给对端，再等对端写来"
template <int ngpus>
DINLINE void barrier_at_start(const RankSignals& sg, Signal* self_sg, int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->start[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->start[blockIdx.x][threadIdx.x];
    // !ref bar-write
    st_flag_volatile(peer_counter_ptr, flag);
    // !ref bar-wait
    while (ld_flag_volatile(self_counter_ptr) != flag);
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}
```

- [写](#bar-write)：线程 i 把新的计数值写到 rank i 的显存里，告诉它「我到了」。
- [等](#bar-wait)：线程 i 反复读**自己**显存里 rank i 的那一格，直到它变成同样的值。

把 4 张卡的 flag 排成一个矩阵，每张卡**写一行、读一列**：

![barrier_at_start 的 flag 矩阵：行是写入的 rank，列是 flag 所在的 rank；rank 0 写第 0 行、读第 0 列](/img/in-post/inference-communication-flag-matrix.svg)

{% include anim.html name="inference-communication-flag-barrier-steps" title="一次调用里 start 与 end 两次 flag 交换的逐步演示（缩小为 4 张卡、block 0）" %}

**说明**：

- **所有对端同时等**：8 个线程各等一个，所以等 7 个对端和等 1 个花的时间差不多，都是一次 NVLink 往返。这就是上一章只算 0.6 µs 的原因。
- **为什么 start 和 end 分两组**：快的卡可能已经到了结尾，慢的卡还在开头等。两处共用一个计数器，快的卡再加 1，慢的卡就永远等不到自己期望的值。
- **旧值不会误触发**：计数器只增不减。一次调用里开头、结尾各加 1，所以 `start` 格子里留着的是上一次的值，比这次期望的小 2。

[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html#六三种协议对端怎样知道数据到了)讲的 LL 协议也用 flag，区别在频率：NCCL 每 8 字节数据就带一个 flag，而且每接力一步都要等；这里整个 kernel 只交换两次，中间全是直接读。

> [!NOTE] 两种写法：volatile 与 release / acquire
> `barrier_at_start` 用的是便宜的 `st.volatile`：只保证这次写入真的发出去，不保证**在它之前的写入**对端已经能看见。kernel 开头还没有写过数据，够用。
>
> two-shot 中间那次等待不同：对端看到 flag 之后，马上要来读我刚算好的中间结果，必须保证它先看到数据、再看到 flag。这里换成 `st.release.sys` 与 `ld.acquire.sys`，慢一点。
>
> Java 里 `volatile` 字段自带 release / acquire 语义，相当于后一种；前一种接近 `VarHandle.setOpaque`。

### 3. 搬数据：one-shot 与 two-shot

等齐以后怎样读，有两种做法。以 4 张卡、输入切成 c0～c3 四段为例：

![one-shot 与 two-shot 的数据流对照（4 张卡）：one-shot 每张卡读全部 4 份输入，自己算出完整结果；two-shot 先各算一段放进中间结果区，再从 4 张卡各读回一段拼成完整结果](/img/in-post/inference-communication-oneshot-twoshot.svg)

**one-shot**：每张卡把所有人的完整输入都读过来，自己加。每张卡算的是同样的东西，算了 4 遍，但只等 2 次。所有卡都按 rank 0、1、2、3 的顺序累加，所以各卡的结果逐位相同，不会因为浮点加法的顺序不同而有出入。

```cpp title="cross_device_reduce_1stage"
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  using P = typename packed_t<T>::P;   // 16 字节一组，BF16 时是 8 个数
  using A = typename packed_t<T>::A;   // 对应的 float 累加器
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    // !ref ar-reduce
    ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}
```

- [`packed_reduce`](#ar-reduce)：从 `dp.ptrs[0]` 到 `dp.ptrs[n-1]` 各读 16 字节，用 float 相加，再转回 BF16。`dp` 就是上一节的一个地址槽位，除了自己那份，其余都是经 NVLink 读的。
- 所有卡都按 rank 0、1、2… 的顺序加，所以每张卡得到的结果逐位相同。

**two-shot**：每张卡只负责 1/n。先从所有人那里读自己负责的那一段，加好放进中间结果区；等一次；再从每张卡的中间结果区各读回一段，拼成完整结果。总共也是等 2 次，但第二次是上面说的慢一点的那种，数据还要多经过一次显存。

两者的取舍，按 8 卡算：

| | one-shot | two-shot |
|---|---|---|
| 每张卡经 NVLink 收到 | $$(n-1)S = 7S$$ | $$\frac{2(n-1)}{n}S = 1.75S$$ |
| 128 KB 时 | 896 KB，2.0 µs | 224 KB，0.5 µs |
| 256 KB 时 | 1792 KB，4.1 µs | 448 KB，1.0 µs |
| 多付的 | 字节 | 一次带可见性保证的等待，中间结果多写、多读一遍 |

Table: 8 卡 one-shot 与 two-shot 的对比（按 450 GB/s 推算）

源码把 8 卡的切换点定在 256 KB，这时 one-shot 多读的字节约合 3 µs，已经超过 two-shot 多付的开销。[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html#六tree-与-recursive-halving-doubling对数步数的-all_reduce)里 ring 和 tree 的取舍是同一个道理。

```cpp title="CustomAllreduce::allreduce：按卡数与字节数选 kernel"
if (world_size_ == 2) {
  KL(ngpus, cross_device_reduce_1stage);
} else if (fully_connected_) {
  if ((world_size_ <= 4 && bytes < 512 * 1024) ||
      (world_size_ <= 8 && bytes < 256 * 1024)) {
    KL(ngpus, cross_device_reduce_1stage);
  } else {
    KL(ngpus, cross_device_reduce_2stage);
  }
}
```

调试时可以用环境变量 `VLLM_CUSTOM_ALLREDUCE_ALGO` 强制其中一种（`oneshot` 或 `twoshot`）。

> [!NOTE] 为什么最多只用 36 个 block
> 一个 block 有 512 个线程，每个线程一次处理 16 字节，所以 16 KB 用 2 个 block，128 KB 用 16 个，288 KB 起用满 36 个。源码注释说 36 是在 A100、A10、A30、T4、V100 上逐个试出来的，猜测是太多 block 同时发 NVLink 请求会互相争用。

### 4. 什么时候能用

custom all-reduce 要同时满足两组条件。**启动时**判一次，不满足就整个进程不用它；**每次调用**再看这一次的大小和对齐，不满足就把这一次交给别的后端：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：custom all-reduce 用不用得上：启动时判一次的条件，与每次调用再判的条件
flowchart TB
    subgraph init["启动时：CustomAllreduce.__init__，只判一次"]
        I1["<b>开关</b><br/>• 没有设 --disable-custom-all-reduce<br/>• 编译了 CUDA 部分"]
        I2{"2、4、6、8 卡，<br/>同一台机器？"}
        I3{"NVLink 全互联，<br/>或只有 2 卡？"}
        I4{"P2P 可用？"}
        I5["<b>启用</b><br/>• 建 IPC 共享缓冲区<br/>• 定下大小上限"]
        OFF["<b>整个进程不用它</b><br/>• 日志里有对应的警告"]
        I1 --> I2
        I2 -->|"是"| I3
        I3 -->|"是"| I4
        I4 -->|"是"| I5
        I2 -->|"否"| OFF
        I3 -->|"否"| OFF
        I4 -->|"否"| OFF
    end
    subgraph call["每次调用：should_custom_ar"]
        C1{"小于上限？"}
        C2{"16 字节对齐、连续？"}
        C3["<b>走 custom all-reduce</b><br/>• 例：batch 8 的 128 KB，用 one-shot"]
        NEXT["<b>这一次交给别的后端</b><br/>• 例：batch 32 的 512 KB"]
        C1 -->|"是"| C2
        C2 -->|"是"| C3
        C1 -->|"否"| NEXT
        C2 -->|"否"| NEXT
    end
    I5 --> C1
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    class I2,I3,I4,C1,C2 dec;
    class I5,C3 ok;
    class OFF,NEXT bad;
```

**说明**：

- **为什么要全互联**：每张卡同时读 7 个对端，只要有一对走 PCIe，就会拖慢全部。检测用 `pynvml.nvmlDeviceGetP2PStatus` 逐对查 NVLink。
- **为什么 2 卡例外**：源码注释说，两张 PCIe 直连的卡上它仍然比 NCCL 快；四张以上 PCIe 卡提升很小，不值得。
- **P2P 怎样检测**：默认只问驱动能不能互相访问（`VLLM_SKIP_P2P_CHECK` 默认为真）。设成 0 会真的开两个进程，用 IPC 写一块显存再读回来核对，排障时用。核对结果存在 `VLLM_CACHE_ROOT` 下的 `gpu_p2p_access_cache_for_*.json`，改了硬件或驱动后要先删掉它。
- **大小上限**：自己的缓冲区默认 8 MB。torch 对称内存也启用时会按 GPU 和卡数收紧，8 卡 H100 是 256 KB，超过的让给它（[第五章](#4-按消息大小各落到谁)）。
- **8 卡 H100 上默认轮不到它**：FlashInfer 也能用时，小消息先归 FlashInfer。custom all-reduce 要求的条件最少，是 FlashInfer 用不了时的后备。

## 四、让 NVSwitch 帮忙：多播和交换机求和

custom all-reduce 已经把 14 次握手降到 2 次，剩下的问题是：**这 2 次还能不能省？**8 张 H100 之间是 NVSwitch（[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)讲过它的结构），而它除了转发，还会两件事：

- **多播**：几张卡各拿出一块同样大小的显存，绑到同一个「多播地址」上。往这个地址写一次，交换机把数据复制到每张卡的对应位置。
- **求和**：对多播地址读一次，交换机把每张卡对应位置的数读出来、加好，只返回一个和。

vLLM 里有两个后端用到它们：FlashInfer 用多播，PyTorch 对称内存两样都用。

### 1. FlashInfer one-shot：数据到了就是信号

[FlashInfer](# "tip: 一个开源的大模型推理算子库，提供 attention、采样、量化矩阵乘和多卡通信的 CUDA kernel")的做法换了一个方向。custom all-reduce 是「等大家都准备好，我去**读**每个人的」，FlashInfer 是「我把自己的**写**给每个人，然后在自己的显存里等别人的」。

用 4 张卡、输入分别是 1、2、3、4 走一遍：

![FlashInfer one-shot：4 张卡各写一次多播地址，在自己显存的接收区里等齐后相加](/img/in-post/inference-communication-fi-oneshot-slots.svg)

1. 每张卡有一块接收区，按 rank 分格，事先全部填成 **−0.0**。
2. 每张卡把自己的输入写到多播地址，**只写一次**，交换机送到 4 张卡的同一格。
3. 每张卡反复读**自己显存**里的接收区。某一格还是 −0.0，就是那个 rank 的数据还没到；变成别的值，就是到了。
4. 到齐以后，按 rank 0、1、2、3 的顺序相加，得到 10。

**这里没有单独的握手**：数据本身就是信号。custom all-reduce 要先交换一次 flag 再读，一来一回；这里数据写过来就完事，读的一方只看自己的显存，不用再跨 NVLink 问一次。

用 −0.0 当「还没到」的标记，有一个问题：真实数据里要是正好有 −0.0，就会一直等下去。所以写之前先检查一遍，把 −0.0 换成 +0.0。两者数值相等，求和结果不变。

关键几行在 `oneshotAllreduceFusionKernel` 里：

```cpp title="trtllm_mnnvl_allreduce.cuh：FlashInfer one-shot 的主干"
// FlashInfer 0.7.6.post1，include/flashinfer/comm/trtllm_mnnvl_allreduce.cuh，有删节
val.packed = loadPacked<PackedType>(&params.shardPtr[threadOffset]);   // 自己的 16 字节
// !ref fi-sanitize
sanitizeLamportPayload<PackedType, T>(val);

reinterpret_cast<PackedType*>(
// !ref fi-write
    &stagePtrMcast[token * tokenDim * WorldSize + params.rank * tokenDim])[packedIdx] = val.packed;

// !ref fi-clear
flag.clearDirtyLamportBuf(params.inputPtrs[params.rank], -1);

// !ref fi-wait
utils::waitOneshotRemoteRanks<...>(remoteValues, stagePtrLocal, token, tokenDim, packedIdx);
packedAccum = utils::reduceOneshotDeterministic<...>(remoteValues, val);
```

- [`sanitizeLamportPayload`](#fi-sanitize) 把数据里的 −0.0 换成 +0.0。
- [写多播地址](#fi-write)：下标先按 token 分段，段内再按 rank 分格，和上图的格子一致。
- [清理上一次用过的槽](#fi-clear)：下一节讲。
- [`waitOneshotRemoteRanks`](#fi-wait) 轮询的是 `stagePtrLocal`，也就是自己的显存。

### 2. 为什么要三个槽轮换

用过的格子里留着这一次的数据，下一次调用如果接着用，会把旧数据当成新数据。所以每次用完都要重新填成 −0.0，而填这件事不能让下一次调用等着。FlashInfer 准备了三份接收区，轮着用：

![FlashInfer 的三个槽：每次调用一个收数据、一个清理、一个备用](/img/in-post/inference-communication-fi-three-slots.svg)

- `current` 是这一次收数据的槽，`dirty` 是上一次用过的槽。kernel 一边等数据，一边把 `dirty` 槽写回 −0.0。
- kernel 结束时更新：`current` 变成 `(current + 1) % 3`，刚用过的槽变成 `dirty`。
- **两个槽不够**：各张卡的进度不一样。快的那张可能已经开始下一次调用、往下一个槽里写了，慢的那张还在这一次里。下一个槽必须在**这一次开始之前**就已经清好，所以要多留一个。

> [!NOTE] 源码里为什么叫 Lamport
> 接收方不看单独的完成标志，只凭数据本身的变化判断「这一份已经是新的」，这种办法在源码里叫 Lamport 协议。NCCL 的 LL 协议也是同一类想法：[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html#六三种协议对端怎样知道数据到了)讲过，它在每 8 字节数据旁边放一个 8 字节的 flag，一起写过去。FlashInfer 连这个 flag 也省了，用数据里不会出现的一个值代替。

### 3. FlashInfer two-shot：大一点就分头求和

one-shot 里每张卡都要收下别人的整份数据。8 张卡、每份 128 KB，就是收 896 KB。消息再大，收的字节会变成主要开销，这时换成 two-shot：每张卡只负责一部分 token 的求和，再把和多播出去。

![FlashInfer two-shot：token 按编号分给各张卡求和，再把和多播到每张卡](/img/in-post/inference-communication-fi-twoshot.svg)

接收区因此分成两段：`SCATTER` 段放别人写来的、归自己求和的 token，`BROADCAST` 段放大家多播回来的和。两段都用 −0.0 判断到没到，所以要等两次，但仍然没有单独的握手。

切换点看的是「token 数 × hidden × 卡数 × 每元素字节」有没有超过 1 MiB（`MNNVL_ONE_SHOT_THRESHOLD`）。Llama-3-70B、8 卡、BF16：

$$
8\ \text{token} \times 8192 \times 8\ \text{卡} \times 2\ \text{B} = 1\ \text{MiB}
$$

正好等于阈值，所以 batch 8（128 KB）还走 one-shot，batch 9 开始走 two-shot。

### 4. PyTorch 对称内存：让交换机把和算好

**对称内存**（symmetric memory）是 PyTorch 的一套接口：每个 rank 分配一块同样大小的显存，互相映射，有 NVSwitch 时再绑一个多播地址。它和 CUDA IPC 做的是同一件事，多出来的是多播地址。

vLLM 的 `SymmMemCommunicator` 用它做更大的 all_reduce，这次用上了交换机的求和：

![NVSwitch 多播归约：一次 load 拿回 4 张卡的和](/img/in-post/inference-communication-multimem.svg)

- 每张卡只负责 1/n 的数据。对自己那一段的多播地址读一次（`multimem.ld_reduce`），拿回来的就是 n 张卡的和。
- 再把和写回多播地址（`multimem.st`），交换机送到每张卡。
- 读之前要确认每张卡的输入都放好了，结束前要确认大家都写完了，所以头尾各有一次同步，这一点和 custom all-reduce 一样。
- 输入要先拷进对称内存，结果再拷出来，多两次卡内拷贝。

它按架构和卡数选算子：

```python title="symm_mem.py：按 world size 选 multimem 或 two-shot"
# vllm/distributed/device_communicators/symm_mem.py，有删节
_WORLD_SIZES_MULTIMEM = {"9.0": [4, 6, 8], "10.0": [6, 8], "10.3": [6, 8], "10.7": [6, 8]}
# ...
if use_multimem:
    torch.ops.symm_mem.multimem_all_reduce_(self.buffer[: inp.numel()], "sum", self.group.group_name)
else:
    torch.ops.symm_mem.two_shot_all_reduce_(self.buffer[: inp.numel()], "sum", self.group.group_name)
```

H100（9.0）上 4、6、8 卡用交换机求和，2 卡用普通的 P2P two-shot，和 custom all-reduce 的 two-shot 同构。只接受 BF16；H100 8 卡上限 64 MB，4 卡 32 MB。这就是[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#八候选哪些算法和协议能用)讲的 NVLS 算法用的底层能力。

> [!NOTE] NCCL 自己也有对称内存
> 设 `VLLM_USE_NCCL_SYMM_MEM=1` 后，vLLM 用 `ncclMemAlloc` 分配显存、`ncclCommWindowRegister` 注册窗口，NCCL 的 kernel 就能直接用对端地址，不再经过 channel buffer 中转，并且能用 NVLS。这条路是让 NCCL 少付固定开销，而不是绕开它，默认关闭。
>
> `all_reduce_utils.py` 的注释记录了 vLLM 团队在 H100 与 GB200 上测的 8 卡结果：2～16 KB 和 128 KB 以上 NCCL 对称内存更快，32～64 KB custom all-reduce 更快。注释只给了数字，没有写原因。

### 5. 几种做法放在一起

同一次 8 卡、128 KB 的 all_reduce（S = 128 KB），各种做法要等几次、经 NVLink 收发多少：

| 做法 | 等几次对端 | 每张卡收到 | 每张卡发出 | 卡内额外拷贝 |
|---|---|---:|---:|---|
| NCCL ring（LL） | 14 次握手，一次接一次 | 224 KB | 224 KB | 经 channel buffer 中转 |
| custom one-shot | 2 次 barrier | 896 KB | 896 KB | 无（录进 CUDA Graph 时） |
| custom two-shot | 2 次 barrier | 224 KB | 224 KB | 无（录进 CUDA Graph 时） |
| FlashInfer one-shot | 没有 barrier，等 1 次数据 | 896 KB | 128 KB | 无 |
| FlashInfer two-shot | 没有 barrier，等 2 次数据 | 224 KB | 128 KB | 无 |
| torch 对称内存（交换机求和） | 2 次同步 | 128 KB | 144 KB | 拷进、拷出各一次 |

Table: 8 卡 128 KB all_reduce，几种做法的等待次数与收发字节（按算法推算）

**说明**：

- **小消息看第二列**：128 KB 的搬运时间最多 2 µs，等几次才是主要差别，所以 FlashInfer 排在最前。
- **大消息看第三列**：交换机求和收到的字节最少，几百 KB 以上由它接手。
- **没有一种全占优**：custom all-reduce 等的次数多一些，但不需要 NVSwitch 多播，条件最宽，所以仍然留在链上。

vLLM 源码里有一处实测记录：单机有 NVSwitch 时，在 H200 与 B200 上，4 卡和 8 卡 TP 用多播版的 decode 吞吐，比 FlashInfer 的另一个后端 `trtllm`（靠读对端显存）高约 3～5%。所以默认先试多播版（源码里叫 `mnnvl`），建不起来再退回 `trtllm`。

### 6. 顺手把后面的 RMSNorm 也做了

一层里 all_reduce 之后，紧跟着就是残差相加和 RMSNorm。它们要读的正是 all_reduce 刚算出来的和。分成三个 kernel，就要把同一份数据写回显存、再读出来两次。

FlashInfer 的 kernel 可以在求和之后，直接在寄存器里接着做残差和 RMSNorm，一次写出结果。vLLM 用编译期的图替换做这件事：打开 `torch.compile` 后，把「all_reduce + RMSNorm」这一对换成一个融合算子（`AllReduceFusionPass`）。在 H100 和 Blackwell 上，TP 大于 1 时默认打开。

**这会影响怎样看日志和 profiler**：被融合的 all_reduce 不再经过第五章的选择链，profiler 里也看不到单独的 all_reduce。它的大小上限和 FlashInfer 一样，8 卡 H100 是 0.5 MB。

## 五、每次调用选哪个后端

前面讲了四种做法，vLLM 里实际有八种。这一章讲一次 all_reduce 到来时，由谁来做。

### 1. TP 组里有什么

vLLM 把一组协作的进程封装成 `GroupCoordinator`：TP、PP、DP、EP 各一个。每个里面有三样东西：

- `cpu_group`：gloo 后端，只在 CPU 上传控制信息，例如交换 IPC 句柄。
- `device_group`：PyTorch 的 NCCL 后端，兜底用。
- `device_communicator`：真正干活的，CUDA 上是 `CudaCommunicator`，各种 all_reduce 后端都挂在它下面。

![GroupCoordinator 里有什么：TP 组才有快速后端](/img/in-post/inference-communication-group-coordinator.svg)

**只有 TP 组才建快速后端**，判断看的是组名：

```python title="CudaCommunicator.__init__：组名决定可用后端"
# vllm/distributed/device_communicators/cuda_communicator.py，有删节
if unique_name.split(":")[0] != "tp":
    # custom allreduce or torch symm mem can be used only by tp
    use_custom_allreduce = False
    use_torch_symm_mem = False
    use_flashinfer_allreduce = False
else:
    use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
    use_torch_symm_mem = envs.VLLM_ALLREDUCE_USE_SYMM_MEM
    use_flashinfer_allreduce = envs.VLLM_ALLREDUCE_USE_FLASHINFER and not envs.VLLM_BATCH_INVARIANT
    # ...
```

PP 的 send / recv、DP 的同步次数少，不值得为它们各占一份缓冲区。

> [!NOTE] 为什么 vLLM 的 all_reduce 总是返回新张量
> 模型代码调的是 `tensor_model_parallel_all_reduce(x)`，里面经过一个注册好的自定义算子 `torch.ops.vllm.all_reduce(x, group_name=...)`。`torch.compile` 不能把任意 Python 对象传进自定义算子，只能传字符串，所以要按名字查回 `GroupCoordinator`；自定义算子也不能既改输入又返回结果，所以一律返回新张量。

### 2. 挨个问：这一次你接不接

`CudaCommunicator.all_reduce` 是一串判断：每个后端有自己的 `should_*`，不接就问下一个。**哪些后端存在**，启动时就定了；**这一次由谁做**，每次调用都要重新判断，因为要看这一次的大小和类型。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：CudaCommunicator.all_reduce 的后端选择链：八个后端按固定顺序判断，绿色的四个默认会用到
flowchart TB
    IN["<b>一次 TP 组的 all_reduce</b><br/>• 先算好：FlashInfer 这次接不接"]
    B1["<b>① NCCL 对称内存</b><br/>• 要设 VLLM_USE_NCCL_SYMM_MEM=1<br/>• FlashInfer 不接时才轮到它"]
    B2["<b>② QuickReduce</b><br/>• 只在 AMD MI300 系列上有"]
    B3["<b>③ FlashInfer PCIe IPC</b><br/>• 要手动打开，给没有 NVLink 的机器用"]
    B4["<b>④ FlashInfer</b><br/>• 二维、连续，fp16 / bf16 / fp32<br/>• 8 卡 H100 不超过 0.5 MB"]
    B5["<b>⑤ AITER</b><br/>• 只在 AMD 上有"]
    B6["<b>⑥ custom all-reduce</b><br/>• 16 B 对齐、连续<br/>• 8 卡 H100 小于 256 KB"]
    B7["<b>⑦ torch 对称内存</b><br/>• 只接 BF16<br/>• 8 卡 H100 不超过 64 MB"]
    B8["<b>⑧ PyNccl</b><br/>• 什么都接"]
    IN --> B1
    B1 -->|"不接"| B2 -->|"不接"| B3 -->|"不接"| B4 -->|"不接"| B5 -->|"不接"| B6 -->|"不接"| B7 -->|"不接"| B8
    classDef pick fill:#d4edda,stroke:#2e7d32;
    classDef opt fill:#f1f3f5,stroke:#868e96;
    class B4,B6,B7,B8 pick;
    class B1,B2,B3,B5 opt;
```

**说明**：

- FlashInfer 排在第四个，但它接不接是**最先算好**的。它要接，第一个 NCCL 对称内存就直接跳过；中间两个默认都不存在，所以默认配置下实际最先被用到的就是它。
- PyNccl 也被关掉时（`VLLM_DISABLE_PYNCCL=1`），最后退到 `torch.distributed.all_reduce`，主要给测试用。
- `VLLM_BATCH_INVARIANT=1` 要求同一个请求不论和谁拼在一起，结果都逐位相同。这时 FlashInfer 和两种对称内存都不用，只留 custom all-reduce；超过上限的消息它切成几块依次做。

启动时有一行日志，把这个组实际启用的后端按顺序列出来。8 卡 H100、默认配置下，按源码应当是（日志格式取自 `_log_all_reduce_backend_selection`，内容按配置推出，不是实测输出）：

```text title="启动日志：TP 组实际启用的 all_reduce 后端"
Using ['FLASHINFER', 'CUSTOM', 'SYMM_MEM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0' out of potential backends: ['FLASHINFER_PCIE_IPC', 'FLASHINFER', 'NCCL_SYMM_MEM', 'QUICK_REDUCE', 'AITER_CUSTOM', 'CUSTOM', 'SYMM_MEM', 'PYNCCL'].
```

列表里是**可能**被选中的，每一次具体走哪个还要看大小。FlashInfer 的接收区第一次用到时才分配，分配失败会把它关掉，所以还要看后面有没有 `Failed to initialize FlashInfer` 这样的警告。

### 3. PyNccl：兜底时为什么不用 torch.distributed

轮到 NCCL 时，vLLM 也没有走 PyTorch 的 `torch.distributed`，而是用 Python 的 ctypes 直接调用 `libnccl.so`。`pynccl_wrapper.py` 的文件头写了原因，它试过三种办法：

- **cupy**：建 communicator 时经常卡住。
- **`torch.distributed`**：`all_reduce` 里夹着许多别的 CUDA 调用，录制 CUDA Graph 时不允许。
- **写 C++ 绑定**：换一个 NCCL 版本就要重新编译。

ctypes 封装只做一件事：加载动态库、声明函数签名。换 NCCL 版本只要改环境变量 `VLLM_NCCL_SO_PATH`。

```python title="PyNcclCommunicator.all_reduce"
# vllm/distributed/device_communicators/pynccl.py，有删节
def all_reduce(self, in_tensor, out_tensor=None, op=ReduceOp.SUM, stream=None):
    if out_tensor is None:
        out_tensor = torch.empty_like(in_tensor)
    if stream is None:
        stream = current_stream()
    self.nccl.ncclAllReduce(
        buffer_type(in_tensor.data_ptr()), buffer_type(out_tensor.data_ptr()),
        in_tensor.numel(), ncclDataTypeEnum.from_torch(in_tensor.dtype),
        ncclRedOpTypeEnum.from_torch(op), self.comm, cudaStream_t(stream.cuda_stream),
    )
    return out_tensor
```

和 [ProcessGroupNCCL](/pytorch-communication-stack-processgroupnccl-and-streams.html#三processgroupnccl-的对象模型) 相比有三点不同，都是推理的需要：

- **stream 由调用者给**：直接用当前 stream，NCCL 的 kernel 和模型的 kernel 排在同一条队列里，不需要内部 stream 和 event。推理的前向是一层接一层的，本来就没有「通信和反向计算重叠」这回事。
- **能录进 CUDA Graph**：除了 `ncclAllReduce` 本身，没有别的 CUDA 调用（[第六章](#六录进-cuda-graph对端地址怎样填进去)）。
- **没有 watchdog 线程**：不检测超时，也不会自动 abort。推理里一张卡出错，整个实例重启，用不上这套机制，也少一个线程抢 CPU。

![PyNccl 自己建一个 NCCL communicator，和 ProcessGroupNCCL 的互不相干](/img/in-post/inference-communication-pynccl-two-comms.svg)

它的 communicator 是自己用 `ncclCommInitRank` 建的，`ncclUniqueId` 经 gloo 的 `cpu_group` 广播。销毁时 `ncclCommAbort` 要放进一个带超时的后台线程：它会一直等到所有录了这个 communicator 的 CUDA Graph 都销毁，在主线程里调会把自己锁死。

### 4. 按消息大小：各落到谁

把几张阈值表合在一起，8 张 H100、hidden 8192 的机器上是这样：

![按消息大小看 TP all_reduce 落到哪个后端（8×H100）](/img/in-post/inference-communication-backend-by-size.svg)

| 消息大小 | 默认由谁做 | 机制 | 时间花在哪 |
|---|---|---|---|
| 128 KB 及以下（batch 1～8） | FlashInfer one-shot | 写一次多播，等数据 | 等 1 次 |
| 128 KB 到 512 KB（batch 9～32） | FlashInfer two-shot | 分头求和再多播 | 等 2 次，字节开始有分量 |
| 512 KB 到 64 MB | torch 对称内存 | 交换机求和 | 两者各占一部分 |
| 64 MB 以上 | PyNccl | NCCL 自己选算法 | 几乎全是搬字节 |

Table: 8 卡 H100 默认配置下各大小的 all_reduce 由谁做（v0.35.0，按源码阈值推出）

custom all-reduce 在这张表里没有出现，它在这些情况下接手：

- 关掉了 FlashInfer（`VLLM_ALLREDUCE_USE_FLASHINFER=0`），或者它建不起来；
- 张量不满足 FlashInfer 的条件：不是二维、不连续，或者一行的字节数不是 16 的整数倍；
- 开了 `VLLM_BATCH_INVARIANT=1`。

> [!NOTE] 阈值随卡和卡数变化
> 上面是 8 张 H100 的数。几个常见组合的上限：
>
> | GPU | 卡数 | FlashInfer | custom all-reduce | torch 对称内存 |
> |---|---:|---:|---:|---:|
> | H100（9.0） | 2 | 64 MB | 8 MB | 64 MB |
> | ^^ | 4 | 2 MB | 8 MB | 32 MB |
> | ^^ | 8 | 0.5 MB | 256 KB | 64 MB |
> | B200（10.0） | 8 | 128 MB | 1 MB | 128 MB |
> | B300（10.3） | 8 | 128 MB | 4 MB | 64 MB |
>
> Table: 几个常见组合下各后端的消息上限（v0.35.0）
>
> custom all-reduce 的表里 H100 4 卡写的是 32 MB、2 卡是 64 MB，但它自己的缓冲区默认只有 8 MB，两者取小。B200、B300 的 FlashInfer 上限另有一张实测调过的表，比融合用的那张大得多。

### 5. 按拓扑：各能用谁

| 拓扑 | FlashInfer | custom all-reduce | torch 对称内存 | PyNccl |
|---|---|---|---|---|
| 8 卡 NVSwitch | 可用 | 可用 | 可用 | 兜底 |
| 8 卡只有 PCIe | 多播建不起来，退到 `trtllm`，能否建成取决于对称内存能否互相映射 | 不可用：两卡以上要求 NVLink 全互联 | 不可用：没有多播 | 兜底 |
| 2 卡 PCIe | 同上 | 可用（两卡例外） | 不可用：没有多播 | 兜底 |
| TP 跨机器，走网卡 | 不可用 | 不可用 | 不可用 | 全部走它 |
| TP 跨机器，机器间有 NVLink（GB200 NVL72 一类） | 可用，限 Blackwell 及以后 | all_reduce 不可用 | 有上限表且多播能建立时可用 | 兜底 |

Table: 拓扑对各 all_reduce 后端可用性的影响（v0.35.0）

看「TP 跨机器，走网卡」这一行：每层两次 all_reduce 都要经过网卡和 proxy 线程，一次从十几微秒变成几十微秒，一步 160 次就多出几毫秒到十几毫秒。**TP 不要跨机器，跨机器用 PP**，这条经验的依据就在这里。

> [!NOTE] 同一套机制还能做 all_gather 和 reduce_scatter
> vLLM 的 `CustomAllreduce` 类还提供 all_gather 和 reduce_scatter，用的是同一套 IPC 映射和 barrier：all_gather 就是 one-shot 去掉求和，把读到的几份依次摆好。在 Blackwell 上它们也有多播版本，可以跨机器的 NVLink；all_reduce 没有，仍然限在一台机器、最多 8 张卡。

## 六、录进 CUDA Graph：对端地址怎样填进去

前面几章把一次 all_reduce 在 GPU 上的时间压短了。还有一块固定开销在 CPU 上：每启动一个 kernel，CPU 要花几微秒准备参数、提交命令。decode 一步有几百个 kernel，加起来不少。

[CUDA Graph](/gpu-following-a-communication-kernel-from-launch-to-completion.html) 的办法是**录一次，之后整段回放**：第一次把一步里的所有 kernel 和它们的参数录下来，以后一条命令就让 GPU 按顺序全部执行，CPU 不再逐个准备。vLLM 的 decode 默认就这样跑，通信当然也得能录进去。

### 1. 能录进去的三个条件

- **录的时候只能有允许的调用。** 录制期间不能分配显存、不能等 stream、不能查询 event。这是 PyNccl 绕开 `torch.distributed` 的原因。
- **参数在回放时仍然有效。** 录下来的是指针的值，不是指针指向的内容。所以每次回放时，输入必须还在同一个地址。vLLM 用固定的输入缓冲区和一个专用的显存池保证这一点。
- **每个 rank 录的是同一串通信。** 顺序对不上，回放时就互相等不到，和[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#三为什么会一直等有哪几类)讲的「调用顺序不一致」是同一个问题。

![all_reduce 能被 CUDA Graph 捕获的三个条件](/img/in-post/inference-communication-capture-conditions.svg)

FlashInfer 和 torch 对称内存天然满足第二条：它们收发数据用的是启动时就分配好、互相映射过的缓冲区，地址不会变。

custom all-reduce 多一个麻烦：它直接读对端的**输入张量**，kernel 参数里要有对端的地址。而录制的时候，每个 rank 只知道自己这次的输入在哪，对端的要等大家都录完、互相交换句柄才知道。

### 2. 先占槽位，录完再填

办法是让 kernel 参数指向一个**槽位**，而不是直接放地址。[第三章](#1-ipc-与共享缓冲区让一张卡读到别人的显存)讲过，`rank_data` 是显存里的一排槽位，每个槽位放「同一个缓冲区在各张卡上的地址」。槽位本身的地址是固定的，里面的内容可以晚一点再写：

![CUDA Graph 捕获、注册、回放时，RankData 槽位里分别是什么](/img/in-post/inference-communication-rank-data-replay.svg)

代码里对应的步骤：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：register_graph_buffers 的三个阶段：捕获时预留 RankData 槽位，捕获结束后交换 IPC 句柄填满它，回放时读到完整地址
flowchart TB
    subgraph cap["捕获时：每次 all_reduce 都占一个新槽位"]
        C1["<b>预留槽位</b><br/>• ptrs = d_rank_data_base_ + k<br/>• 地址固定，内容为空"]
        C2["<b>登记输入</b><br/>• graph_unreg_buffers_.push_back(input)<br/>• 只记下本 rank 的输入地址"]
        C1 --> C2
    end
    subgraph reg["捕获结束：register_graph_buffers"]
        R1["<b>导出句柄</b><br/>• 找到输入所在那块分配的起点<br/>• cudaIpcGetMemHandle 导出句柄，另记偏移"]
        R2["<b>交换句柄</b><br/>• 经 gloo 逐个 rank 广播"]
        R3["<b>打开句柄</b><br/>• 起点 + 偏移 = 对端地址"]
        R4["<b>填槽位</b><br/>• cudaMemcpy 一次写进显存"]
        R1 --> R2 --> R3 --> R4
    end
    subgraph rep["回放"]
        P1["<b>graph.replay()</b><br/>• kernel 从槽位读出 n 个地址<br/>• 直接读对端显存"]
    end
    C2 --> R1
    R4 --> P1
    classDef pend fill:#fff3cd,stroke:#b8860b;
    classDef done fill:#d4edda,stroke:#2e7d32;
    class C1 pend;
    class R4,P1 done;
```

捕获时的分支在 C++ 里是这几行：

```cpp title="CustomAllreduce::allreduce：捕获期间的处理"
if (status == cudaStreamCaptureStatusActive) {
  ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();   // 预留一个 RankData 槽位
  graph_unreg_buffers_.push_back(input);                    // 记下本 rank 的输入地址
} else {
  auto it = buffers_.find(input);                           // 不在捕获：必须是注册过的地址
  // ...
}
```

**说明**：

- **句柄为什么要带偏移**：IPC 句柄只能对一整块显存分配导出，而输入张量往往在一大块的中间，所以要先找到这一块的起点，再单独记下偏移。
- **交换为什么用广播**：gloo 的 `all_gather_object` 在 inference mode 下不能用，源码改成每个 rank 轮流广播一次。
- **为什么不去重**：两次 all_reduce 用到同一个地址时，也照样各占一个槽位。各 rank 的分配情况可能不同，这张卡上地址重复，另一张卡上未必重复，去重会让槽位对不齐。
- **会不会用完**：一个槽位 128 字节，8 MB 能放 65536 个。源码注释说最大的模型用到不足 1 万个。

### 3. 录制之前先空跑一次

`graph_capture` 把上面的步骤串起来。正式录制之前还有一次 warmup，这时 custom all-reduce **不真的通信**，只返回一个同样大小的空张量：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：graph_capture 一次走完：warmup 只模拟分配，正式捕获用输入地址，退出时注册对端地址，之后回放
flowchart TB
    G["<b>GroupCoordinator.graph_capture()</b><br/>• 准备一条捕获用的 stream<br/>• 进入 ca_comm.capture()"]
    Q{"当前 stream 在捕获？"}
    W["<b>warmup</b><br/>• 只返回 torch.empty_like(input)<br/>• 让显存分配的顺序和正式捕获一致"]
    C["<b>正式捕获</b><br/>• 不拷贝，直接用输入地址<br/>• PyNccl 的 ncclAllReduce 同样进 graph"]
    R["<b>退出 capture()</b><br/>• register_graph_buffers 填满槽位"]
    P["<b>graph.replay()</b><br/>• CPU 不再逐个启动 kernel"]
    G --> Q
    Q -->|"否"| W
    W -->|"再跑一次，这次在捕获"| Q
    Q -->|"是"| C
    C --> R --> P
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    class Q dec;
    class G,W,C,R step;
    class P ok;
```

- 真的通信没有必要，但**分配这一步不能省**：PyTorch 的显存分配器会复用刚释放的块，少分配一个张量，后面所有张量的地址都会错位。
- 不在 CUDA Graph 里时，输入每次地址都不同，只能先拷到启动时注册好的缓冲区再做，多一次卡内拷贝。源码注释估计不到总延迟的 1%。
- 录进 graph 之后，NCCL 的 CPU 部分也不再执行。`ncclLaunchKernelBefore_NoUncapturedCuda`、`ncclLaunchKernel`、`ncclLaunchKernelAfter_NoCuda` 这几个函数名就标明了哪几段里不能有录不进去的调用。回放时 NCCL 只剩 GPU 上的 14 次握手，这正是[第二章](#4-17-µs-与-10-µs7-µs-省在哪里)那笔账不算启动开销的原因。

## 七、为什么不能用在训练的梯度同步上

这些 kernel 比 NCCL 快，训练为什么不用？因为它们快的原因，就是去掉了训练需要的东西。以 custom all-reduce 为例，它有五个前提，梯度同步一个都不满足：

![custom AR 的五条前提：decode 全满足，梯度同步全违反](/img/in-post/inference-communication-train-vs-decode.svg)

**1、消息要小。** 梯度一次同步约 25 MB，超过了 8 MB 的上限。就算放宽，one-shot 每张卡要读 7 × 25 = 175 MB，two-shot 也没有流水，最多 36 个 block，跑不满 NVLink。NCCL 的多 channel、分块流水正是为这个大小准备的，[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#九调优表给每种组合填延迟和带宽)算过它能接近链路上限。

**2、只能在一台机器里。** 它靠直接读对端显存的地址，参与的卡必须在同一个 NVLink 或 PCIe 域里。训练几乎总是跨机器。

**3、地址要固定，还要提前交换。** 每个输入地址都要在各 rank 之间交换一次 IPC 句柄。推理的 graph 录一次、用到底；训练的梯度张量由显存分配器管，每次迭代地址都可能变。

**4、只做求和。** kernel 里写死了加法。训练还要取平均、带系数的求和等。

**5、出错就整个重启。** barrier 是死等，没有超时：一张卡挂了，其他卡永远转下去。推理可以整个实例重启；训练需要 [watchdog 和 Flight Recorder](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#三为什么会一直等有哪几类) 找出是谁没到。

FlashInfer 和对称内存放宽了其中一部分，例如大小上限和 Blackwell 上的跨机器 NVLink，但后三条是一样的。所以结论不变：**它们是 NCCL 去掉通用性之后剩下的最小实现**，去掉的那些，decode 用不到，训练离不开。

## 八、测一测与排障

### 1. decode 变慢：先看走了哪个后端

现象是每个 token 的延迟比预期高，或者 profiler 里通信 kernel 时间长：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：TP all_reduce 慢的判别树：先看启动日志里的后端列表，再看 TP 是否跨机器，最后和 nccl-tests 同尺寸比
flowchart TB
    START["<b>decode 每个 token 延迟高</b><br/>• profiler 里通信 kernel 时间长<br/>• 先找启动日志 Using [...] all-reduce backends"]
    START --> Q1{"后端列表里有什么？"}
    Q1 -->|"只有 PYNCCL"| DIS["<b>快速后端都没启用</b><br/>• 往上找 disabled / Failed to initialize 警告<br/>• 对照下一小节的表"]
    Q1 -->|"有 FLASHINFER 或 CUSTOM"| Q2{"TP 跨机器吗？"}
    Q2 -->|"跨，走网卡"| MULTI["<b>多机 TP</b><br/>• 每次几十 µs 是正常的<br/>• 该改成 PP，而不是调通信"]
    Q2 -->|"不跨"| K["<b>看 kernel 名和消息大小</b><br/>• 对照下面的 kernel 名表<br/>• batch 大时换后端是正常的"]
    K --> Q3{"比 nccl-tests 同尺寸慢？"}
    Q3 -->|"慢"| SLOW["<b>问题在框架这一侧</b><br/>• 是否没有录进 CUDA Graph<br/>• 是否每次都多了一次拷贝"]
    Q3 -->|"不慢"| FINE["<b>通信已经正常</b><br/>• 延迟要从别处省：batch 大小、计算"]
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef leaf fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    class Q1,Q2,Q3 dec;
    class K,MULTI,FINE leaf;
    class DIS,SLOW bad;
```

profiler 里的 kernel 名和后端的对应：

| kernel 名 | 后端 |
|---|---|
| `oneshotAllreduceFusionKernel` / `twoshotAllreduceKernel` | FlashInfer；可能是融合了 RMSNorm 的版本 |
| `cross_device_reduce_1stage` / `cross_device_reduce_2stage` | custom all-reduce |
| `multimem_all_reduce_kernel` | torch 对称内存 |
| `ncclDevKernel_AllReduce_*` | PyNccl |

Table: 从 kernel 名认出后端

和 nccl-tests 对照时，用同一台机器跑 `all_reduce_perf -b 16K -e 4M -g 8`，读小消息那一段（读法见[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#三读机器内的曲线)）。PyNccl 不应明显高于它，FlashInfer 和 custom all-reduce 应明显低于它。

### 2. 后端没启用：看警告对原因

| 日志里的话 | 原因 | 怎么办 |
|---|---|---|
| `Failed to initialize FlashInfer All Reduce workspace` | 多播地址建不起来 | 没有 NVSwitch 时正常；有的话查 Fabric Manager |
| `falling back to trtllm backend for single node` | 同上，已退到不用多播的版本 | 同上 |
| `unsupported world size` | TP 卡数不在支持的列表里（all_reduce 要 2、4、6、8） | 改 TP 卡数 |
| `not supported on more than two PCIe-only GPUs` | 没有检测到 NVLink 全互联 | `nvidia-smi topo -m` 看是不是全为 `NV#` |
| `lacks GPU P2P capability or P2P test failed` | 卡之间不能直接读显存 | 删掉缓存的检测结果重测；容器加 `--ipc=host` |
| `does not share an NVLink fabric` | TP 跨了机器，机器间没有 NVLink | 改用 PP 跨机器 |
| `missing custom allreduce library` | 安装的 vLLM 没有编译这部分 | 换成带 CUDA 的安装包 |
| `multicast operations are not supported` | 没有 NVSwitch 多播 | 正常，对称内存自动关闭 |

Table: 启动日志里的警告与原因（v0.35.0）

另外确认没有设 `--disable-custom-all-reduce`、`VLLM_ALLREDUCE_USE_FLASHINFER=0`、`VLLM_BATCH_INVARIANT=1`。

### 3. 容器里最常见的两个坑

- **IPC namespace 没有共享**：custom all-reduce 要打开别的进程导出的句柄，每个 rank 一个容器时要加 `--ipc=host`，否则 P2P 检测失败。
- **改了可见设备，没删缓存**：P2P 检测结果缓存在 `VLLM_CACHE_ROOT` 下的 `gpu_p2p_access_cache_for_*.json`，文件名带 `CUDA_VISIBLE_DEVICES`。物理卡换了、这个变量没变，就会读到旧结果。

## 九、本文小结

### 1. 回到开头的问题

- **7 µs 省在哪里**：NCCL 的 ring 有 14 次一个等一个的握手，custom all-reduce 只在开头和结尾各等一次。多读的字节只多花 0.4 µs。
- **NVSwitch 又省了什么**：把数据写到多播地址，每张卡只写一次；接收方看自己显存里的 −0.0 有没有变，连那 2 次握手也不要了。
- **一次调用由谁做**：八个后端按固定顺序判断。8 卡 H100 默认是 FlashInfer（512 KB 以内）→ torch 对称内存（64 MB 以内）→ PyNccl。decode 的小消息多半还会和后面的 RMSNorm 融合成一个 kernel，不经过这条链。
- **对端地址未知怎么办**：kernel 参数指向一个固定的槽位，录完以后再把地址填进槽位。
- **为什么不用于训练**：消息小、一台机器、地址固定、只求和、出错就重启，五个前提训练都不满足。

![两本账：梯度 bucket 与 decode 的 all_reduce 时间各由什么决定](/img/in-post/inference-communication-two-books.svg)

这张图是全篇的依据：同一个 all_reduce，训练的梯度看带宽，decode 看延迟。消息大小决定了该往哪个方向优化。

### 2. 用的时候怎样决定

- **TP 放在哪里**：放在一台机器、NVLink 全互联的卡上；要跨机器就用 PP。
- **要不要改后端设置**：默认就好。要求结果逐位可复现时才开 `VLLM_BATCH_INVARIANT`，代价是小消息退回 custom all-reduce。
- **什么时候值得自己写通信 kernel**：消息在几百 KB 以内、在一台机器里、地址固定、一步上百次、出错可以整个重启，**五条都满足**才值得。

### 3. 测一测：tp_ar_bench.py

用 `torchrun` 起 N 个进程，只初始化 vLLM 的分布式环境和 TP 组，对一组大小分别测「逐个启动」和「CUDA Graph 回放」的延迟，再和单独调用 PyNccl 对照：

```python title="comm-probe/tp_ar_bench.py"
# comm-probe/tp_ar_bench.py —— torchrun --nproc_per_node 8 tp_ar_bench.py [--no-custom-ar]
# 对照：VLLM_ALLREDUCE_USE_FLASHINFER=0 torchrun ... ；nccl-tests: all_reduce_perf -b 16K -e 4M -f 2 -g 8
import argparse, os, torch, torch.distributed as dist
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (init_distributed_environment, ensure_model_parallel_initialized,
                              get_tp_group, graph_capture)
from vllm.distributed.parallel_state import set_custom_all_reduce

def bench(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / iters          # µs / 次

def on(comm):
    return comm is not None and not comm.disabled

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-custom-ar", action="store_true")
    ap.add_argument("--hidden", type=int, default=8192)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    set_custom_all_reduce(not args.no_custom_ar)     # 等价于 --disable-custom-all-reduce
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(world, rank, "env://", rank)
        ensure_model_parallel_initialized(tensor_model_parallel_size=world, pipeline_model_parallel_size=1)
    tp = get_tp_group()
    dc = tp.device_communicator
    if rank == 0:
        print("backends:", "FLASHINFER" if on(dc.fi_ar_comm) else "-", "CUSTOM" if on(dc.ca_comm) else "-",
              "SYMM_MEM" if on(dc.symm_mem_comm) else "-", "PYNCCL")
        print(f"{'tokens':>6} {'bytes':>9} {'eager_us':>9} {'graph_us':>9} {'pynccl_us':>10}")
    for tokens in (1, 8, 16, 32, 128, 512):
        x = torch.randn(tokens, args.hidden, dtype=torch.bfloat16, device="cuda")
        eager = bench(lambda: tp.all_reduce(x))
        with graph_capture(device=x.device) as ctx:                 # 触发 ca_comm.capture()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=ctx.stream):
                y = tp.all_reduce(x)
        graph = bench(g.replay)
        pyn = bench(lambda: dc.pynccl_comm.all_reduce(x)) if dc.pynccl_comm else float("nan")
        dist.barrier()
        if rank == 0:
            print(f"{tokens:>6} {x.numel() * 2:>9} {eager:>9.1f} {graph:>9.1f} {pyn:>10.1f}")

if __name__ == "__main__":
    main()
```

**怎样看结果**：

- `eager_us` 应明显低于 `pynccl_us`，在 128 KB 以内几乎不随大小变化，因为时间都是固定开销。
- `graph_us` 再低一些，少的是 CPU 启动 kernel 的部分，这是 decode 真正付的时间。
- 分别加 `VLLM_ALLREDUCE_USE_FLASHINFER=0`、`VLLM_ALLREDUCE_USE_SYMM_MEM=0` 再跑，数字跳变的位置就是[第五章那张图](#4-按消息大小各落到谁)里各段的边界。
- `pynccl_us` 应接近 nccl-tests 同样大小的 `time(us)`；差得远就先查环境。

需要一台 8 卡 H100 一类的机器才能跑出这几条边界，笔记本上跑不了。

### 4. 源码与工具位置

<details markdown="1"><summary>展开：本篇涉及的源码文件与工具</summary>

| 内容 | 位置 |
|---|---|
| custom all-reduce 的 kernel | vLLM `csrc/custom_all_reduce.cuh`：`cross_device_reduce_1stage`、`cross_device_reduce_2stage`、`CustomAllreduce::allreduce` / `register_buffer` / `register_graph_buffers` / `get_graph_buffer_ipc_meta` |
| 握手与共用结构 | `csrc/custom_collective_common.cuh`：`Signal`、`RankData`、`RankSignals`、`barrier_at_start`、`barrier_at_end`、`st_flag_release` / `ld_flag_acquire`、`packed_reduce`、`kMaxBlocks` / `defaultBlockLimit` |
| torch 绑定 | `csrc/custom_all_reduce.cu`：`init_custom_ar`、`all_reduce`、`meta_size`、`allocate_shared_buffer_and_handle`、`open_mem_handle` |
| 同一套机制的 all_gather / reduce_scatter | `csrc/custom_all_gather_reduce_scatter.cuh`、`csrc/mnnvl_lamport.cuh` |
| Python 侧 | `vllm/distributed/device_communicators/custom_all_reduce.py`：`CustomAllreduce.__init__` / `should_custom_ar` / `custom_all_reduce` / `capture` / `register_graph_buffers` / `create_shared_buffer`、`_can_p2p` |
| 阈值表与 P2P 检测 | `all_reduce_utils.py`：`CUSTOM_ALL_REDUCE_MAX_SIZES`、`SYMM_MEM_ALL_REDUCE_MAX_SIZES`、`FI_MNNVL_ALLREDUCE_MAX_SIZE_MB`、`NCCL_SYMM_MEM_ALL_REDUCE_CONFIG`、`gpu_p2p_access_check`、`can_actually_p2p`；`vllm/config/compilation.py`：`FI_ALLREDUCE_FUSION_MAX_SIZE_MB` |
| 后端选择链 | `cuda_communicator.py`：`CudaCommunicator.__init__` / `all_reduce` / `_log_all_reduce_backend_selection` |
| PyNccl | `pynccl.py`：`PyNcclCommunicator`、`register_nccl_symmetric_ops`；`pynccl_wrapper.py`：`NCCLLibrary`；`vllm/utils/nccl.py`：`find_nccl_library`；`pynccl_allocator.py`：`is_symmetric_memory_enabled` |
| FlashInfer 接入 | `flashinfer_all_reduce.py`：`FlashInferAllReduce.should_use_fi_ar` / `_resolve_fi_ar_backend`；`vllm/compilation/passes/fusion/allreduce_rms_fusion.py`：`AllReduceFusionPass` |
| FlashInfer 的 kernel | FlashInfer `include/flashinfer/comm/trtllm_mnnvl_allreduce.cuh`：`oneshotAllreduceFusionKernel`、`twoshotAllreduceKernel`、`LamportFlags`；`flashinfer/comm/trtllm_mnnvl_ar.py`：`MNNVLAllReduceFusionWorkspace`、`MNNVL_ONE_SHOT_THRESHOLD` |
| 对称内存 | `symm_mem.py`：`SymmMemCommunicator`；PyTorch `torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryOps.cu`：`multimem_all_reduce_kernel` |
| AMD 上的后端 | `quick_all_reduce.py`：`QuickAllReduce`；`aiter_custom_all_reduce.py`：`AiterCustomAllreduce` |
| 组管理 | `vllm/distributed/parallel_state.py`：`GroupCoordinator`（`all_reduce`、`_all_reduce_out_place`、`graph_capture`）、`get_tp_group`、`set_custom_all_reduce` |
| NVLink 全互联检测 | `vllm/platforms/cuda.py`：`is_fully_connected`；`nvlink_fabric.py`：`get_symmetric_memory_topology` |
| 环境变量 | `vllm/envs.py`：`VLLM_ALLREDUCE_USE_FLASHINFER`、`VLLM_FLASHINFER_ALLREDUCE_BACKEND`、`VLLM_ALLREDUCE_USE_SYMM_MEM`、`VLLM_USE_NCCL_SYMM_MEM`、`VLLM_NCCL_SO_PATH`、`VLLM_DISABLE_PYNCCL`、`VLLM_SKIP_P2P_CHECK`、`VLLM_BATCH_INVARIANT`；`csrc` 里的 `VLLM_CUSTOM_ALLREDUCE_ALGO` |
| NCCL 调优常数 | NCCL `src/tuning/cost_model.cc`：`ncclTunerConstantsDefaults`（`baseLatencies`、`hwLatencies`）；`src/enqueue/enqueue.cc`：`ncclLaunchPrepare`、`ncclLaunchKernel` |
| 工具 | `nvidia-smi topo -m`、nccl-tests `all_reduce_perf`、torch profiler |

Table: 本篇涉及的源码与工具位置

</details>

### 5. 留给下篇的

本篇的消息小、参与者固定、要求和，所以由 GPU 上的一个小 kernel 来搬，省的是一次次等待。

KV cache 传输把这几条全反过来：一个请求有 1 GB 多，对端是谁要等请求来了才知道，不需要求和，而且两边的 GPU 都在忙别的，不能占用。这时该由谁来搬、怎样知道搬完了？[《推理侧的通信（下）——KV cache 怎样跨机传输》](/inference-communication-kv-cache-transfer-across-machines.html)回答这个问题。

## 十、自测

1. 8 卡 TP、hidden 8192、batch 8 的 decode 一步，每次 all_reduce 多大？80 层的模型一步做几次？

   <details markdown="1"><summary>答案</summary>

   $$8 \times 8192 \times 2$$ B = 128 KB。每层 attention 与 MLP 各一次，80 层共 160 次。按模型每次省约 7 µs，每步省约 1.1 ms。

   </details>

2. one-shot 与 two-shot 的 custom all-reduce 各怎么做？8 张 H100、关掉 FlashInfer 时，300 KB 的 all_reduce 由谁做？

   <details markdown="1"><summary>答案</summary>

   one-shot：每张卡读全部 $$n-1$$ 个对端的完整数据，在本地求和，收 $$(n-1)S$$。two-shot：先各算 $$1/n$$ 再互相读回，收 $$\frac{2(n-1)}{n}S$$。两者都是 2 次 barrier。

   300 KB 由 torch 对称内存做：它开着时 custom all-reduce 的上限收紧到 256 KB，所以 two-shot 默认走不到。再设 `VLLM_ALLREDUCE_USE_SYMM_MEM=0`，256 KB 到 8 MB 才是 custom two-shot。

   </details>

3. FlashInfer one-shot 每张卡收到的字节和 custom one-shot 一样多，它为什么能更快？真实数据里有 −0.0 会怎样？

   <details markdown="1"><summary>答案</summary>

   省的是等待：没有单独的 barrier，数据写到多播地址后，接收方只轮询自己的显存。每张卡发出的字节也从 7 份降到 1 份。

   写之前会把 −0.0 换成 +0.0，否则接收方会一直以为数据没到。两者数值相等，和不变。

   </details>

4. 默认配置、8 张 H100、hidden 8192，batch 8 和 batch 9 分别走 FlashInfer 的哪一种？batch 40 呢？

   <details markdown="1"><summary>答案</summary>

   batch 8：8 × 8192 × 8 × 2 = 1 MiB，正好不超过阈值，走 one-shot。batch 9 走 two-shot。batch 40 是 640 KB，超过 FlashInfer 的 0.5 MB，也超过 custom 的 256 KB，由 torch 对称内存做。

   </details>

5. 录 CUDA Graph 时还不知道对端的输入地址，kernel 参数怎么填？

   <details markdown="1"><summary>答案</summary>

   参数填的是 `RankData` 槽位的地址，槽位先空着。录完以后各 rank 交换 IPC 句柄，把算出来的对端地址写进槽位。回放时 kernel 参数没变，从槽位里读到完整的地址。

   </details>

6. 有人想把 custom all-reduce 用到 DDP 的梯度同步上，在一台 8 卡机器里训练。最先碰到哪个限制？

   <details markdown="1"><summary>答案</summary>

   大小。梯度桶约 25 MB，超过 8 MB 的上限。即使放宽，one-shot 每张卡要读 175 MB，two-shot 没有流水，都跑不满 NVLink，不如 NCCL。其次是梯度张量的地址每次迭代都可能变，没法提前交换句柄。

   </details>

[^q0]: 省在等待的次数。按 NCCL 的调优常数，8 卡 Ring + LL 是 6.6 µs 基础开销 + 14 次一个等一个的握手（每次 0.6 µs，共 8.4 µs）+ 搬数据约 1.6 µs，合计约 17 µs。custom all-reduce 让每张卡直接读 7 个对端的显存，只在开头和结尾各等一次，是 6.6 + 1.2 + 2.0 ≈ 10 µs。差额来自 14 次握手变成 2 次；多读的字节反而多付约 0.4 µs。kernel 启动不在差额里，因为两边都能录进 CUDA Graph。详见[第二章](#二算账decode-的-all_reduce-时间花在哪)、[第三章](#三custom-all-reduce直接读对端显存)。
[^q1]: 连剩下的 2 次握手也能省。FlashInfer 让每张卡把数据写到多播地址，写一次，交换机送到每张卡的接收区；接收区事先填成 −0.0，变了就说明数据到了，不用再单独交换 flag。消息更大时，PyTorch 对称内存让交换机直接把和算好再返回，收到的字节最少。详见[第四章](#四让-nvswitch-帮忙多播和交换机求和)。
[^q2]: 八个后端按固定顺序判断，看这一次的大小、类型和拓扑。8 张 H100、默认配置下：512 KB 以内是 FlashInfer（128 KB 以内 one-shot），到 64 MB 是 torch 对称内存，再大是 PyNccl；custom all-reduce 在 FlashInfer 不能用时接手 256 KB 以内的消息。紧跟着 RMSNorm 的 all_reduce 默认会在编译时融合成一个 FlashInfer kernel，不经过这条链。详见[第五章](#五每次调用选哪个后端)。
[^q3]: kernel 参数不直接放对端地址，而是指向显存里一个 `RankData` 槽位，槽位的地址是固定的。录的时候槽位空着；录完以后各 rank 交换 IPC 句柄，把对端地址填进去；回放时 kernel 从槽位里读到完整地址。详见[第六章](#六录进-cuda-graph对端地址怎样填进去)。
[^q4]: 它有五个前提：消息小（上限 8 MB，梯度桶约 25 MB）、只在一台机器里、地址固定且提前交换过、只做求和、出错就整个重启。梯度同步一条都不满足。详见[第七章](#七为什么不能用在训练的梯度同步上)。
