---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（11）：Attention Kernel——FlashAttention 与 PagedAttention"
subtitle: "Attention Kernels: FlashAttention and PagedAttention"
tags: [CUDA, Triton, FlashAttention, vLLM, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-12
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0、Triton v3.8.0 发布于本文日期之后。

attention 由前几篇写过的东西拼成：两个矩阵乘，中间夹一个按行的 softmax。每一个单独写都会了，拼在一起却慢得出奇：4096 个 token，中间结果有 64 MiB，输入输出加起来才 4 MiB。

这一篇先解决这件事，也就是 FlashAttention。然后换到推理：每一步只有一行 Q，KV cache 又是一页一页散着放的，瓶颈和写法都变了。

> **序列长 4096、head dim 128 的 attention，标准实现和 FlashAttention 各要从显存读写多少？[^q0]**

> **decode 每生成一个 token 要读多少 KV cache，这决定了什么？[^q1]**

> **decode 只有一行 Q，怎样让 100 多个 SM 都有活干？[^q2]**

## 一、总览

### 1. 本篇的主线

第二章算账：标准实现的时间花在搬中间结果上。第三章的 FlashAttention 让中间结果不出 SM。第四章讲 FlashAttention-2 和 -3 怎样继续榨 Tensor Core。

第五章开始讲推理。先是掩码和长短不一的 batch，再看 prefill 和 decode 为什么瓶颈相反，然后专门讲 decode 怎样读分页的 KV。第八章把前面的做法写成代码。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先让中间结果不进显存，再换到推理，最后写成代码
flowchart TB
    subgraph G1["FlashAttention：算法与排布（第二到四章）"]
        direction TB
        C2["<b>先算账（第二章）</b><br/>• S、P 往返显存要多久<br/>• online softmax 回顾"]
        C3["<b>FlashAttention（第三章）</b><br/>• 每个 tile 做什么，手算一行<br/>• K、V 要重读几遍<br/>• 重读的字节为什么不去显存"]
        C4["<b>FlashAttention-2 与 -3（第四章）</b><br/>• 循环顺序与 warp 分工<br/>• 寄存器和共享内存怎样分<br/>• exp 成了瓶颈，ping-pong 盖住它<br/>• 反向怎样重算 P"]
        C2 -->|"S、P 根本不必写回显存"| C3
        C3 -->|"搬运不再是瓶颈，接着省别的"| C4
    end
    subgraph G2["推理：长短不一、只算一行、分页存放（第五到七章）"]
        direction TB
        C5["<b>掩码与变长 batch（第五章）</b><br/>• 因果掩码、滑动窗口：跳过整块<br/>• packed 布局"]
        C6["<b>prefill 与 decode（第六章）</b><br/>• Q 很长：算力是瓶颈<br/>• Q 只有一行：带宽是瓶颈<br/>• GQA 帮了哪一边"]
        C7["<b>decode 怎样读分页的 KV（第七章）</b><br/>• 地址：查 block table<br/>• 手写 CUDA：v1 一个 block 读到尾，v2 切段再合并<br/>• 现役的 Triton 版：一个 kernel 管两种阶段"]
        C5 -->|"一批里既有长 Q 也有一行的 Q"| C6
        C6 -->|"decode 只剩读 KV 这一件事"| C7
    end
    subgraph G3["写成代码（第八章）"]
        direction TB
        C8["<b>实现（第八章）</b><br/>• 完整的 Triton 版，看编译结果，对答案<br/>• CUDA 核心循环，对照 FA2 源码<br/>• 各后端用了哪几个手段"]
    end
    C4 -->|"推理时输入的样子变了"| C5
    C7 -->|"把这些拼成一个 kernel"| C8
    classDef algo fill:#e3f2fd,stroke:#1565c0
    classDef infer fill:#fff3e0,stroke:#b45309
    classDef impl fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4 algo
    class C5,C6,C7 infer
    class C8 impl
```

**说明**：

- **先算账**：标准实现要 69 微秒，其中算只要 28 微秒，其余都在等显存（[第二章](#二先算账时间花在搬中间结果上)）。
- **FlashAttention**：把 K、V 切成小块扫过去，每块算完就扔，只留下每行三个量（[第三章](#三flashattention中间结果只活一个-tile)）。
- **FlashAttention-2 与 -3**：显存不再是瓶颈之后，依次解决并行度、线程间同步、exp 太慢（[第四章](#四flashattention-2-与--3让-tensor-core-不停)）。
- **掩码与变长 batch**：看不到的块整个不算，长短不一的序列首尾相接（[第五章](#五掩码与变长-batch)）。
- **prefill 与 decode**：同一个公式，Q 的行数不同，一个缺算力，一个缺带宽（[第六章](#六prefill-与-decode同一个公式两种瓶颈)）。
- **分页的 KV**：先查表再读；一条序列切成几段，交给几个 block 一起读（[第七章](#七decode-怎样读分页的-kv)）。
- **实现**：Triton 版能直接运行，CUDA 版给出核心循环，再对照 FA2 的源码（[第八章](#八实现)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先算账 | attention 的三步<br/>标准实现搬 132 MiB<br/>online softmax 回顾 |
| 三 | FlashAttention | 每个 tile 做什么<br/>手算一行<br/>K、V 重读几遍，从哪里读 |
| 四 | FlashAttention-2 与 -3 | 循环顺序<br/>warp 分工<br/>寄存器与共享内存<br/>exp 与 ping-pong<br/>反向 |
| 五 | 掩码与变长 batch | 因果掩码<br/>滑动窗口<br/>packed 布局 |
| 六 | prefill 与 decode | 两种瓶颈<br/>GQA<br/>两种请求拼一批 |
| 七 | decode 怎样读分页的 KV | block table<br/>手写版 v1、v2<br/>`triton_unified_attention` 与 `reduce_segments` |
| 八 | 实现 | Triton 版、编译结果、对答案<br/>CUDA 核心循环与 FA2 源码<br/>各后端的手段 |
| 九 | 本文小结 | 执行全貌、要点与速查表 |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

### 2. 数字与版本

硬件按 A100：显存 2.0 TB/s，BF16 峰值 312 TFLOPS，拐点 156 FLOP/byte，108 个 SM，L2 40 MB。涉及 H100 时会写明。

版本是 vLLM v0.35.0、Triton v3.8.0、PyTorch v2.14.0、FlashAttention v2.8.3.post2。**只有一处例外**：手写 CUDA 的 `paged_attention` 取自 vLLM v0.24.0。它在 v0.25.0 被删掉，v0.24.0 是最后带着它的稳定版。

本文没有 GPU 实测数据，时间都是推算，论文里的数字会注明。寄存器、共享内存和指令条数来自真实的编译产物，用 [Compiler Explorer](https://godbolt.org/) 上的 Triton 3.7.0 编译。

KV cache 怎样分配、换出、共享前缀，是推理引擎调度层的事，本篇只讲 kernel 怎样**读**它。

## 二、先算账：时间花在搬中间结果上

### 1. attention 的三步

一个 head 的 attention 是三步：

$$
S = \frac{QK^T}{\sqrt{d}}, \qquad P = \mathrm{softmax}(S), \qquad O = PV
$$

$$Q$$、$$K$$、$$V$$、$$O$$ 都是 $$N \times d$$。$$S$$ 是分数，$$P$$ 是概率，都是 $$N \times N$$，softmax 按行做。

本文的例子固定为 $$N = 4096$$、$$d = 128$$、BF16，一个 head。于是：

- $$Q$$、$$K$$、$$V$$、$$O$$ 各 $$4096 \times 128 \times 2$$ 字节，**1 MiB**。
- $$S$$、$$P$$ 各 $$4096 \times 4096 \times 2$$ 字节，**32 MiB**。

中间结果一个就顶输入的 32 倍。序列再长一倍，它涨四倍，输入只涨一倍。

### 2. 标准实现要搬 132 MiB

直接写就是 PyTorch 的三行：`q @ k.transpose(-1, -2)`、`softmax`、`@ v`。这是三个 kernel，前一个写回显存，后一个再读出来：

```mermaid
%% 图：标准实现与 FlashAttention：前者三个 kernel 让 S、P 往返显存，后者一个 kernel 让它们只留在 SM 里
flowchart LR
    subgraph std["标准实现：三个 kernel"]
        direction TB
        q1["Q、K（显存，各 1 MiB）"] --> g1["第一个矩阵乘"]
        g1 -- "写 S，32 MiB" --> s1["S（显存）"]
        s1 -- "读 32 MiB" --> sm1["softmax"]
        sm1 -- "写 P，32 MiB" --> p1["P（显存）"]
        p1 -- "读 32 MiB" --> g2["第二个矩阵乘"]
        v1["V（显存，1 MiB）"] --> g2
        g2 -- "写 O，1 MiB" --> o1["O（显存）"]
    end
    subgraph fa["FlashAttention：一个 kernel"]
        direction TB
        q2["<b>Q、K、V 的一小块</b><br/>从显存搬进共享内存"] --> g3["<b>第一个矩阵乘</b><br/>S 的一小块，在寄存器里"]
        g3 --> sm2["<b>online softmax</b><br/>P 的一小块，在寄存器里"]
        sm2 --> g4["<b>第二个矩阵乘</b><br/>累加到 O，在寄存器里"]
        g4 -- "全部扫完写一次，1 MiB" --> o2["O（显存）"]
    end
    std ~~~ fa

    classDef hbm fill:#fde2e2,stroke:#c0392b
    classDef chip fill:#dff5e1,stroke:#1e8449
    classDef k fill:#dde9f7,stroke:#2e6da4
    class q1,s1,p1,v1,o1,o2 hbm
    class q2,g3,sm2,g4 chip
    class g1,sm1,g2 k
```

先看左边。红色是显存里的数据，$$S$$ 和 $$P$$ 各写一次、读一次，一共 $$4 \times 32 = 128$$ MiB。加上 $$Q$$、$$K$$、$$V$$、$$O$$ 的 4 MiB，合计 **132 MiB**。中间还要加掩码、做 dropout 的话，每一步再多一次读写。

要算多少？两个矩阵乘各 $$2N^2d$$，一共 $$4N^2d = 8.6$$ GFLOP。

| | 数量 | 除以 | 时间 |
|---|---:|---:|---:|
| 搬 | 132 MiB（138 MB） | 2.0 TB/s | **69 微秒** |
| 算 | 8.6 GFLOP | 312 TFLOPS | **28 微秒** |

Table: 标准 attention 的两个下界（N = 4096，d = 128，单 head，A100）

每搬 1 字节只算 62 次，低于拐点 156，卡在显存带宽上。Tensor Core 有一大半时间在等。

**所以问题不是算得太多，而是一个 $$N \times N$$ 的中间结果不该写出去。** 上图右边就是 FlashAttention 的做法。

### 3. 先回顾 online softmax

$$S$$ 不写出去，就只能算一块、用一块、扔一块。麻烦在 softmax：它要先知道整行的最大值，才能算指数；要先知道整行的指数和，才能归一化。只看到一块，怎么往下算？

[《按行归约（下）》](/row-wise-reduction-softmax-and-layernorm.html#三online-softmax一遍求出最大值与指数和)讲过办法：一行只留两个数，$$m$$ 是目前的最大值，$$l$$ 是目前的指数和。来了新的 $$x$$：

$$
m_{\text{new}} = \max(m, x), \qquad l_{\text{new}} = l \cdot e^{m - m_{\text{new}}} + e^{x - m_{\text{new}}}
$$

最大值变大时，旧的 $$l$$ 乘一个系数 $$e^{m - m_{\text{new}}}$$ 就能修正，不用回头看旧数据。

**FlashAttention 就是把同一个系数也乘到输出 $$O$$ 上。** 下一章只讲这一件事。

## 三、FlashAttention：中间结果只活一个 tile

### 1. 每个 tile 做什么

把 $$Q$$ 按行切成 $$B_r$$ 行一块，$$K$$、$$V$$ 按行切成 $$B_c$$ 行一块。一个 block 拿 $$Q$$ 的一块 $$Q_i$$，沿着 $$K$$、$$V$$ 的块 $$j = 1, 2, 3, \dots$$ 扫过去：

![一个 block 沿 K、V 的块扫过去，每一块做了什么](/img/in-post/attention-kernels-flash-tile-scan.svg)

它一路只带着三样东西，每行一份：最大值 $$m$$（从 $$-\infty$$ 开始）、指数和 $$l$$（从 0 开始）、还没归一化的输出 $$O$$（从 0 开始）。每来一块 $$K_j$$、$$V_j$$，做五步：

1. **算分数**：$$S = Q_i K_j^T$$，$$B_r \times B_c$$ 大小，留在寄存器里。
2. **更新最大值**：每行取 $$m_{\text{new}} = \max(m, S \text{ 的行最大值})$$。
3. **算指数**：$$\tilde P = e^{S - m_{\text{new}}}$$，修正系数 $$\alpha = e^{m - m_{\text{new}}}$$。
4. **先修正，再累加**：$$l \leftarrow \alpha l + \tilde P \text{ 的行和}$$，$$O \leftarrow \alpha O + \tilde P V_j$$。
5. **换上新的最大值**：$$m \leftarrow m_{\text{new}}$$，丢掉 $$S$$ 和 $$\tilde P$$。

扫完所有块，$$O$$ 除以 $$l$$，写回显存。

第 4 步的两个式子是同一个道理。$$l$$ 是「指数的和」，$$O$$ 是「指数乘 $$V$$ 的和」，都是以旧的最大值为基准加起来的，换基准时乘同一个 $$\alpha$$。

写成公式，每一块 $$Q_i$$ 要的结果是：

$$
O_i = \frac{\sum_j e^{S_{ij} - m_i}\, V_j}{\sum_j e^{S_{ij} - m_i}\, \mathbf{1}}
$$

分子分母都是对 $$j$$ 求和，所以能一块一块加。

### 2. 手算一行

缩小到 $$d = 1$$，$$Q$$ 取 2 行，$$K$$、$$V$$ 各 4 行，每次扫 2 行：

{% include anim.html name="attention-kernels-flash-online-tiles" title="一个 block 沿 K、V 的块更新 (m, l, O) 的逐步演示（2 行 Q、2 个 tile、d = 1）" %}

把其中第 0 行单独列出来。它的四个分数是 $$[1, 3, 2, 5]$$，对应的 $$V$$ 是 $$[10, 20, 30, 40]$$：

| | tile 1 | tile 2 |
|---|---|---|
| $$S$$ | 1，3 | 2，5 |
| $$m_{\text{new}}$$ | 3 | 5 |
| $$\alpha$$ | 0（第一块，没有旧的） | $$e^{3-5} = 0.1353$$ |
| $$\tilde P$$ | 0.1353，1 | 0.0498，1 |
| $$l$$ | 1.1353 | $$1.1353 \times 0.1353 + 1.0498 = 1.2034$$ |
| $$O$$ | $$1.353 + 20 = 21.35$$ | $$21.35 \times 0.1353 + 1.494 + 40 = 44.38$$ |

Table: Q 第 0 行逐块更新的过程

最后 $$44.38 \div 1.2034 = 36.88$$。

核对：整行一次算 softmax，得 $$[0.0152, 0.1125, 0.0414, 0.8310]$$，和 $$V$$ 相乘再加起来，也是 36.88。

从头到尾，寄存器里最多只有 2 个分数。真实的 kernel 里，这个数是 $$B_r \times B_c$$，和 $$N$$ 无关。

### 3. K、V 要重读几遍

$$S$$ 和 $$P$$ 不用搬了，代价是 $$K$$、$$V$$ 要多读。每一块 $$Q_i$$ 都要把 $$K$$、$$V$$ 从头扫到尾，所以它们各被读 $$N / B_r$$ 遍：

$$
\text{搬的元素数} = \underbrace{2Nd}_{Q、O} + \underbrace{\frac{N}{B_r} \cdot 2Nd}_{K、V}
$$

取常用的 $$B_r = 128$$：$$4096 \div 128 = 32$$ 遍，每遍 2 MiB，共 64 MiB。加上 $$Q$$、$$O$$ 是 **66 MiB**，标准实现的一半。

$$B_r$$ 越大，重读越少：取 256 就是 16 遍，合计 34 MiB。但 $$B_r$$ 受片上空间限制，[第四章](#3-寄存器和共享内存怎样分)会看到 128 已经很满。

> [!NOTE] 论文里的写法
> FlashAttention 论文（Dao 等，2022）把片上能放的元素数记为 $$M$$，搬运量写成 $$\Theta(N^2 d^2 / M)$$，标准实现是 $$\Theta(Nd + N^2)$$。$$d^2$$ 比 $$M$$ 小，所以省。
>
> 它的取法是 $$B_c = M / (4d)$$，$$B_r = \min(B_c, d)$$。代进去带上常数，两者的比是 $$8d^2/M$$ 比 4。$$M$$ 取 100 KiB 的 BF16，也就是 51200 个，比值 0.64，只省三分之一。**省得多不多，主要不看这个公式，要看下一节。**

### 4. 重读的字节从哪里来

66 MiB 要是都从显存读，要 35 微秒，仍然比算（28 微秒）慢。FlashAttention 能快，靠的是**重读大多在 L2 里命中**。

单个 head 很明显：$$K$$、$$V$$ 一共 2 MiB，L2 有 40 MB，第一遍从显存读进来，后面 31 遍都在 L2 里。

真实情况是 32 个 head 一起算，$$K$$、$$V$$ 共 64 MiB，超过了 40 MB。这时要看哪些 block 同时在跑。grid 的第一维是 $$Q$$ 的块，同一个 head 的 32 个 block 挨着启动：

![1024 个 block 按启动顺序排，同时在跑的只跨 7 个 head](/img/in-post/attention-kernels-launch-order.svg)

一个 block 用 64 KiB 共享内存，一个 SM 放 2 个，108 个 SM 同时跑 216 个，只涉及 7 个 head，14 MiB，L2 放得下。如果 grid 换个顺序，让 32 个 head 的第一块先跑，就会同时要 64 MiB。**grid 哪一维在前，决定了 L2 帮不帮得上忙。**

L2 都命中的话，显存流量就只剩 $$Q$$、$$K$$、$$V$$、$$O$$ 各一次，4 MiB：

| | 标准实现 | FlashAttention，重读都去显存 | FlashAttention，重读都在 L2 |
|---|---:|---:|---:|
| 从显存搬 | 132 MiB | 66 MiB | 4 MiB |
| 搬要多久 | 69 微秒 | 35 微秒 | 2 微秒 |
| 算要多久 | 28 微秒 | 28 微秒 | 28 微秒 |
| 每字节算几次 | 62 | 124 | 约 2000 |
| 瓶颈 | 显存带宽 | 显存带宽 | **算力** |

Table: L2 命中与否，瓶颈完全不同（单 head，A100，推算）

真实情况在后两列之间，跑起来以后可以用 ncu 看 L2 命中率。但方向很清楚：显存让出来了，接下来要让 Tensor Core 一直有活干。

> [!NOTE] FlashAttention 不省计算
> 它算的比标准实现还多一点：每个 tile 要多做 $$B_r \times d$$ 次乘法来修正 $$O$$，最后还要除以 $$l$$。这些和两个矩阵乘比是小头。它省的全是搬运。

## 四、FlashAttention-2 与 -3：让 Tensor Core 不停

### 1. 循环顺序：让 O 留在寄存器里

两层循环，谁在外？上一章是固定 $$Q$$ 的一块，去扫 $$K$$、$$V$$。这其实是 FlashAttention-2（Dao，2023）的顺序。第一版正好相反：固定 $$K$$、$$V$$ 的一块，去扫 $$Q$$。

第一版的问题在 $$O$$。每换一块 $$Q$$，手里的 $$m$$、$$l$$、$$O$$ 就要写回显存，把下一块的读进来。

| | FlashAttention（1） | FlashAttention-2 |
|---|---|---|
| 外层固定 | $$K$$、$$V$$ 的一块 | $$Q$$ 的一块 |
| 一个 block 负责 | 一个 head | 一个 head 里 $$Q$$ 的一块 |
| $$K$$、$$V$$ | 每块读 1 次 | 读 $$N / B_r$$ 遍，多在 L2 命中 |
| $$Q$$ | 读 $$N / B_c$$ 遍 | 读 1 次 |
| $$m$$、$$l$$、$$O$$ | 每一步都从显存读出、更新、写回 | **一直在寄存器里，最后写 1 次** |
| block 数（1 条序列，32 head） | 32 | $$32 \times 32 = 1024$$ |

Table: 两种循环顺序

最后一行同样重要。推理时经常只有一两条序列，32 个 block 填不满 108 个 SM。按 $$Q$$ 切开就有 1024 个。

### 2. warp 分工：按 Q 的行切

一个 block 里有几个 warp，一块 $$S$$ 怎么分给它们？

![第一版按 K 的列分给 warp，第二版按 Q 的行分](/img/in-post/attention-kernels-split-k-vs-split-q.svg)

softmax 按行做，关键是**一行在不在同一个 warp 手里**：

- **按列分**：每个 warp 只有一行的四分之一。求行最大值、行和都要跨 warp，每个 tile 都要写共享内存、`__syncthreads()`、再读回来。$$\tilde P V$$ 的部分和也要跨 warp 加。
- **按行分**：一行完整地在一个 warp 里，用 shuffle 就能归约，warp 之间完全不用通信。代价是每个 warp 都要读完整的 $$K_j$$、$$V_j$$，但那是从共享内存读，比同步便宜得多。

FlashAttention-2 改成了按行分。

更细一点，`mma` 的输出里一行 8 个数在同一个 quad 的 4 个线程手里（[《Tensor Core GEMM（上）》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#2-为什么这样分)），横着接多少个小块都是这 4 个线程。所以每行的归约只要两次 `__shfl_xor_sync`。

### 3. 寄存器和共享内存怎样分

$$B_r$$ 为什么取 128，不取 256？看 FlashAttention-2 在 A100 上的真实配置：$$d = 128$$，tile 128×64，4 个 warp，每个 warp 管 32 行。

![FA2 一个 block 的寄存器、共享内存，以及 K、V 两块缓冲怎样交替](/img/in-post/attention-kernels-fa2-budget.svg)

**寄存器几乎用满了。** 一个 warp 的 32 行，$$O$$ 要 $$32 \times 128 \div 32 = 128$$ 个，$$S$$ 要 64 个，加起来 192 个。$$Q$$ 要是也放进来，再加 64 个就是 256 个，超过上限 255。

所以 $$Q$$ 留在共享内存里，每个 tile 重新 `ldmatrix` 一次。源码里对应的开关叫 `Is_Q_in_regs`，这个配置下是 `false`。只有行数少、寄存器有富余时，$$Q$$ 才值得常驻。

**共享内存放 $$Q$$ 的 32 KiB，$$K$$、$$V$$ 各一块 16 KiB**，共 64 KiB，一个 SM 正好放 2 个 block。

$$K$$、$$V$$ 各只有一块缓冲，也能边搬边算：算 $$S$$ 时只用 $$K$$，$$V$$ 的缓冲就可以接收数据；$$S$$ 一算完，$$K$$ 的缓冲空了，立刻发下一块 $$K$$。两块缓冲轮流用，搬运和计算就叠在了一起。

> [!NOTE] 共享内存大一点，tile 就换一种选法
> FlashAttention-2 对 $$d = 256$$ 写了两套配置。A100 每个 SM 最多 164 KB，用 128×64 的 tile，一个 block 128 KiB，一个 SM 放 1 个。H100 有 228 KB，改用 64×64，一个 block 96 KiB，一个 SM 就放得下 2 个。
>
> 共享内存越大，每次能装进来的 $$Q$$、$$K$$、$$V$$ 越多，或者能同时跑的 block 越多。同一个 kernel 换到新一代硬件上，往往先要重新选 tile。

论文报告 FlashAttention-2 在 A100 上能到 BF16 峰值的 50%–73%。

### 4. exp 成了瓶颈

搬运和同步都解决了，剩下的是 softmax 自己。每个分数要做一次 `exp`，由专门的特殊函数单元（SFU）来算，它比 Tensor Core 慢得多。

算一个 $$S$$ 的元素，矩阵乘要 $$4d = 512$$ FLOP，也就是 256 次乘加；`exp` 要 1 次。按每个 SM 每周期的能力算：

| | Tensor Core | 矩阵乘要几个周期 | SFU | `exp` 要几个周期 | `exp` 相当于矩阵乘的 |
|---|---:|---:|---:|---:|---:|
| A100 | 1024 次乘加 | 0.25 | 16 次 | 0.0625 | 1/4 |
| H100 | 2048 次乘加 | 0.125 | 16 次 | 0.0625 | **1/2** |

Table: 每个分数的矩阵乘与 exp 各要多少周期（BF16，d = 128）

H100 的 Tensor Core 快了一倍，SFU 每周期还是 16 次，`exp` 的份量就翻了倍。做 `exp` 的时候 Tensor Core 要是闲着，三分之一的时间就没了。

FlashAttention-3（Shah 等，2024，只用于 Hopper）的办法是**让两组线程错开**：

![没有 ping-pong 和有 ping-pong 时，Tensor Core 与 SFU 的忙闲](/img/in-post/attention-kernels-fa3-pingpong.svg)

一个 block 里有两组算的线程，各管 $$Q$$ 的一块。一组做 softmax 时，另一组在用 Tensor Core。这就是[《Tensor Core GEMM（下）》](/tensor-core-gemm-hopper-and-cutlass.html#4-两个-consumer-怎么配合)讲过的 ping-pong，那里盖住的是写回，这里盖住的是 `exp`。

其余的手段也都是那一篇讲过的：

- 一组线程专门用 TMA 搬数据，并把寄存器让给算的两组。
- 矩阵乘换成异步的 `wgmma`，直接从共享内存读 $$K$$、$$V$$。
- 单独一组线程内部也重叠：这一块在做 softmax，下一块的 $$QK^T$$ 已经发出去了。代价是要多放一份 $$S$$。

论文报告 H100 上 BF16 前向约 740 TFLOPS，是峰值的 75%。

怎样知道自己的 kernel 是不是卡在这里？看 ncu 的 `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`，它是 Tensor Core 的利用率。Compute 的 Speed of Light 很高，这个数却很低，说明时间花在了 Tensor Core 外面。attention 里多半就是 `exp` 所在的 XU pipe，其次是类型转换和地址计算（[《剖析一个 kernel》](/kernel-profiling-from-lower-bound-to-ncu.html#6-尾部执行单元与源码行)）。

> [!NOTE] FP8 的 attention
> H100 上 FP8 的峰值是 BF16 的两倍，FlashAttention-3 用它能接近 1.2 PFLOPS（论文数字）。多出两件事：
>
> - **控制误差**：每一块单独取 scale，还用随机正交矩阵把离群的大值摊平。
> - **V 要换存放方式**：FP8 的 `wgmma` 只接受按 $$k$$ 连续存放的 B，而 $$PV$$ 里 $$V$$ 是反过来的，要先在共享内存里重排一次。BF16 的 `wgmma` 两种都接受。

### 5. 反向：P 不存，重算

训练时反向要用到 $$P$$。标准实现把它存下来：4096 长、32 个 head、batch 8，一层就是 8 GiB。

FlashAttention 只存两样：输出 $$O$$，和每行一个数

$$
L = m + \ln l
$$

它是整行的 logsumexp，代码里叫 `lse`。有了它，反向重算一遍 $$S$$，就能**一步得到** $$P = e^{S - L}$$，不用再一块一块地修正。

接着用上面的第 0 行：$$L = 5 + \ln 1.2034 = 5.185$$。于是 $$e^{1 - 5.185} = 0.0152$$，$$e^{3 - 5.185} = 0.1125$$，$$e^{2 - 5.185} = 0.0414$$，$$e^{5 - 5.185} = 0.8310$$，和直接算的一样。

代价是多一个矩阵乘。反向本来有 4 个：

| 要算的 | 怎么算 |
|---|---|
| $$V$$ 的梯度 | $$P^T\, dO$$ |
| $$P$$ 的梯度 | $$dO\, V^T$$ |
| $$Q$$ 的梯度 | $$dS\, K$$ |
| $$K$$ 的梯度 | $$dS^T\, Q$$ |

Table: attention 反向的 4 个矩阵乘

加上重算的 $$QK^T$$ 是 5 个，从前向的 2 倍变成 2.5 倍。多算四分之一，省下 8 GiB 显存，也省掉了读写它的时间。

## 五、掩码与变长 batch

### 1. 因果掩码：看不到的块整个跳过

语言模型里第 $$i$$ 个 token 只能看前面的，$$S$$ 只有左下三角有用。分块之后，大部分判断可以整块做：

![因果掩码与滑动窗口下，S 的块分成哪几类](/img/in-post/attention-kernels-causal-sliding-window.svg)

看左图。右上的块整个跳过，$$K$$、$$V$$ 也不用读，计算和搬运都省一半。左下的块全都有用，不用掩码。只有对角线上的块，要逐个元素把看不到的设成 $$-\infty$$。

所以主循环写成**两段**：一段跑不用掩码的块，一段跑对角块。绝大多数迭代里就没有判断和多余的指令。FlashAttention-2 和 Triton 的教程都这样写。

### 2. 滑动窗口：左边也跳过

Mistral 一类的模型只看最近的 $$W$$ 个 token。这时左边也能裁掉，见上图右半边：右上和左下都空着，只剩中间一条带。

一块 $$Q$$ 有 $$B_r$$ 行，它们要看的列加起来是 $$W + B_r - 1$$ 列。边界对齐时，要扫 $$(W + B_r) / B_c$$ 块。$$W = 512$$、$$B_r = 128$$、$$B_c = 64$$，就是 10 块，和序列多长没有关系；边界没对齐时多一块。总的计算量从 $$N^2$$ 级降到 $$NW$$ 级。

> [!WARNING] 整行都被遮住时会出 NaN
> 裁剪之后，一行在某一块里可能一个有效的都没有。要是它前面也没有，$$m$$ 还是 $$-\infty$$，$$S - m$$ 就成了 $$(-\infty) - (-\infty)$$，得 NaN。
>
> 办法是算指数时换一个有限的数。vLLM 的 `softmax_step` 写的是 `safe_m_j = tl.where(m_j > float("-inf"), m_j, 0.0)`，只在指数里用它，$$m$$ 本身仍然保留 $$-\infty$$。

### 3. 一批里长短不一：首尾相接

一个 batch 里各条序列长度不同。补齐到最长，短的那些就白占显存、白算。FlashAttention 的 `varlen` 接口把它们首尾相接，另给一个前缀和数组 `cu_seqlens`：

![补齐的布局与首尾相接的布局](/img/in-post/attention-kernels-padded-vs-packed.svg)

第 $$b$$ 条序列就是第 `cu_seqlens[b]` 到 `cu_seqlens[b+1]` 行。

grid 怎么开？每条序列的块数不一样，有两种做法：

- **按最长的开**：grid 是「最长序列的块数 × 序列数」，超出自己长度的 block 一进来就返回。FlashAttention-2 这样做。
- **所有块排成一排**：grid 只有一维，block 拿着自己的编号，在 `cu_seqlens` 上二分查找，得出是哪条序列的第几块。vLLM 的 Triton 版这样做，函数叫 `find_seq_idx`。

第二种不怕长短悬殊。推理时一条 2000、七条只有 1，按最长的开就几乎全是空的。

推理时 $$K$$、$$V$$ 不在这一批里，在 KV cache 里。所以 vLLM 调用 FlashAttention 时，$$K$$、$$V$$ 传整个 cache，另给两个参数：`seqused_k` 说每条序列用到多长，`block_table` 说它放在哪些块里（[第七章](#1-地址先查-block-table)）。这是 vLLM 维护的分支加上的。

## 六、prefill 与 decode：同一个公式，两种瓶颈

### 1. prefill：Q 很长，缺算力

prefill 一次处理整个 prompt。$$Q$$ 有几百到几千行，形状和训练一样，前面几章的结论都适用：一份 $$K$$、$$V$$ 被很多行 $$Q$$ 用到，瓶颈在 Tensor Core。

### 2. decode：Q 只有一行，缺带宽

decode 每一步只送进一个新 token。每个 head 的 $$Q$$ 只有一行，却要和整个上下文的 $$K$$、$$V$$ 算一遍。

以 Llama-3-8B 为例：32 层，8 个 KV head，head dim 128，BF16。每个 token 存的 KV 是

$$
32 \times 8 \times 128 \times 2\,(K, V) \times 2\ \text{字节} = 128\ \text{KiB}
$$

上下文有 4096 个 token，**每生成一个 token 就要读 512 MiB**；8192 个就是 1 GiB。

读这么多，算得却很少。一个 KV head、一个位置，$$K$$ 和 $$V$$ 共 $$4d$$ 字节，每行 $$Q$$ 只做 $$4d$$ 次计算。Llama-3-8B 有 32 个 query head 分享 8 个 KV head，每份 KV 被 $$g = 4$$ 行 $$Q$$ 用到：

$$
\frac{4d \cdot g}{4d} = g = 4\ \text{FLOP/byte}
$$

拐点是 156，差了 39 倍。KV 改用 FP8 存，字节减半，也只到 8。kernel 写得再好，时间也就是「KV 的字节数除以带宽」。prefill 同样按 KV 的字节算，是 $$N_q \cdot g$$，$$Q$$ 有几百行，就越过拐点了。

再把权重算进来。decode 每一步还要把 15.0 GB 权重读一遍（[《FLOPs、字节与 Roofline》](/transformer-flops-bytes-and-roofline.html#四访存量每一步要从-hbm-读什么)）：

![batch 乘上下文越大，KV 占的份量越重](/img/in-post/attention-kernels-decode-bytes.svg)

「batch × 上下文」到 11.4 万个 token 时，例如 batch 28、每条 4096，读 KV 和读权重一样久。再往上，时间主要花在读 KV 上。

能动的地方只有两类。一类是让字节变少：KV 量化到 FP8 减半，GQA 直接少存几份。另一类是让带宽用满，这是 kernel 的事，[第七章](#七decode-怎样读分页的-kv)专讲。

### 3. GQA：把同一份 KV 的几个 head 放进一个 tile

GQA 让 $$g$$ 个 query head 共用一个 KV head，显存里只存一份。但 kernel 要是给每个 query head 开一个 block，同一份 KV 还是会被读 $$g$$ 次，只能指望 L2：

![GQA 的两种分法：每个 query head 一个 block，或者几个 head 拼进同一个 tile](/img/in-post/attention-kernels-gqa-packing.svg)

下半部分是更好的办法：把这 $$g$$ 个 head 的 $$Q$$ 拼成 $$g$$ 行，放进同一个 tile。KV 读进来一次，$$g$$ 行都用上。FlashAttention-2 是上半部分的分法，靠 L2；vLLM 的 Triton 版是下半部分的。

decode 特别受益。原来是一行乘一个矩阵，`mma` 的 16 行里只有 1 行有用；现在有 4 行。

### 4. 一批里两种都有

推理引擎会把长 prompt 切成几段（chunk），每一步算一段，和其他请求的 decode 拼在一起：

![一个 batch 里，A 在 prefill 第二段，B、C 在 decode](/img/in-post/attention-kernels-chunked-prefill-batch.svg)

A 这一步送进 4 行 $$Q$$，前面已有 8 个 token；B、C 各送进 1 行。对 kernel 来说，它们没有本质区别，都是两个数：**这一步有几行 $$Q$$，前面有多少上下文。** 第 $$q$$ 行的绝对位置是「上下文长度 + $$q$$」，它能看到的 key 就到这里为止，要扫几块也由此算出。按这两个数去写，一个 kernel 就能同时处理 prefill 和 decode。下一章最后会看到 vLLM 就是这样做的。

## 七、decode 怎样读分页的 KV

decode 只剩一件事：把 KV 尽快读进来。先看它放在哪里，再看两代 kernel 怎样读。

### 1. 地址：先查 block table

每条序列最后会有多长，事先不知道。按最大长度预留，大部分显存会空着。PagedAttention（Kwon 等，2023）把 KV cache 切成固定大小的块，每块放 $$B$$ 个 token，用到时才分配。一条序列的块在显存里东一个西一个，由一张 **block table** 记着第几个逻辑块在哪个物理块：

![block table：逻辑块到物理块](/img/in-post/attention-kernels-block-table.svg)

图里 $$B = 16$$。要读 token 37 的 $$K$$：

1. $$37 \div 16$$，商 2 余 5，它在逻辑块 2 的第 5 个位置。
2. 查表，`block_table[s][2] = 5`，在物理块 5。
3. 从物理块 5 的开头，跳到第 5 个 token 的位置去读。

比连续存放多了一次查表，读一个 `int32`，几乎总在缓存里。**要读的 KV 字节数一点没变，所以瓶颈还是带宽。**

块取多大，是 kernel 和显存之间的取舍：

| 每块 token 数 | 一个 KV head 的 $$K$$ 连续多长 | 4096 个 token 查几个表项 | 每条序列最后一块平均空着 |
|---:|---:|---:|---:|
| 16 | 4 KiB | 256 | 8 个 token，1 MiB |
| 32 | 8 KiB | 128 | 16 个 token，2 MiB |
| 64 | 16 KiB | 64 | 32 个 token，4 MiB |

Table: 块大小的取舍（Llama-3-8B，BF16，空位按 32 层合计）

最小的 4 KiB 也有 32 条 cache line，跳一次的开销已经摊得很薄。块再大，对 kernel 的好处就不多了，主要是表短一些，管理起来省事。vLLM 现在默认 64。

### 2. 手写版 v1：一个 block 从头读到尾

先看 vLLM 早期手写的 CUDA kernel，叫 `paged_attention`。它只做 decode，不用 Tensor Core：$$Q$$ 只有一行，算得本来就少。

> [!NOTE] 为什么还要看一个已经删掉的 kernel
> 从 v0.25.0 起，vLLM 的源码里不再有它。但它把线程、warp、块的对应关系全写在明面上，最容易看清分页的 KV 是怎样被读的。后面现役的版本由 Triton 编译，这些细节都藏了起来。
>
> 这一节和第 4 节的代码取自 v0.24.0，本文只有这两节例外。

grid 是 `(num_heads, num_seqs, 1)`：**一条序列的一个 query head 交给一个 block**，每个 block 128 个线程，4 个 warp。它分三段，第一段算 $$QK^T$$：

```cpp title="csrc/libtorch_stable/attention/attention_kernels.cuh：QK 段"
  const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;
...
  // !ref v1-loop +1
  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx;
       block_idx += NUM_WARPS) {
...
    // !ref v1-table +1
    const int64_t physical_block_number =
        static_cast<int64_t>(block_table[block_idx]);
...
    for (int i = 0; i < NUM_TOKENS_PER_THREAD_GROUP; i++) {
      const int physical_block_offset =
          (thread_group_idx + i * WARP_SIZE) % BLOCK_SIZE;
      const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
      K_vec k_vecs[NUM_VECS_PER_THREAD];

#pragma unroll
      for (int j = 0; j < NUM_VECS_PER_THREAD; j++) {
        // !ref v1-addr +2
        const cache_t* k_ptr =
            k_cache + physical_block_number * kv_block_stride +
            kv_head_idx * kv_head_stride + physical_block_offset * x;
        const int vec_idx = thread_group_offset + j * THREAD_GROUP_SIZE;
        const int offset1 = (vec_idx * VEC_SIZE) / x;
        const int offset2 = (vec_idx * VEC_SIZE) % x;

        if constexpr (KV_DTYPE == Fp8KVCacheDataType::kAuto) {
          // !ref v1-load +1
          k_vecs[j] = *reinterpret_cast<const K_vec*>(
              k_ptr + offset1 * BLOCK_SIZE * x + offset2);
        } else {
...
        }
      }
...
      // !ref v1-dot +1
      float qk = scale * Qk_dot<scalar_t, THREAD_GROUP_SIZE>::dot(
                             q_vecs[thread_group_offset], k_vecs);
...
      if (thread_group_offset == 0) {
...
        const bool mask = token_idx >= seq_len;
        // !ref v1-logits
        logits[token_idx - start_token_idx] = mask ? 0.f : qk;
...
        qk_max = mask ? qk_max : fmaxf(qk_max, qk);
      }
    }
  }
```

以 $$B = 16$$、BF16、$$d = 128$$ 为例，跟着一个 warp 走：

- **4 个 warp 轮流领块**：[warp 0 拿逻辑块 0、4、8……](#v1-loop)，warp 1 拿 1、5、9……
- 领到一块，[查一次表](#v1-table)，[算出地址](#v1-addr)。
- **两个线程管一个 token**，一个 warp 正好管 16 个。每个线程[一次读 8 字节](#v1-load)，两个合起来是这个 token 的 8 个维度，读 16 次读完 128 维。
- 两个线程把各自的点积[加到一起](#v1-dot)，再乘 scale，[写进共享内存的 `logits`](#v1-logits)。

{% include anim.html name="attention-kernels-paged-v1-qk-steps" title="QK 段两个 warp 轮流查 block table、跳到物理块读 K 的逐步演示（缩小为 2 个 warp、seq_len = 60）" %}

32 个线程每人只读 8 字节，怎样才不浪费？靠 $$K$$ 的存放顺序。形状是 `[num_blocks, num_kv_heads, head_size/x, block_size, x]`，BF16 时 `x` 是 8：

![K cache 一个 (block, kv_head) 内的布局](/img/in-post/attention-kernels-kcache-layout.svg)

16 个 token 的同一段维度排在一起。32 个线程的 32 段 8 字节，连成 256 字节，正好两条 cache line。**数据怎样存，由 kernel 怎样读来定。**

> [!NOTE] 后两段：softmax 与 PV
> **softmax** 用的是普通的三遍做法，不是 online。一个 block 手里有整条序列的分数，都在共享内存里，先求最大值，再求指数和，再归一化。求最大值和求和都是 warp 内 shuffle，再经共享内存跨 warp（[《按行归约（上）》](/row-wise-reduction-shared-memory.html)的两级归约）。
>
> **PV** 把块再走一遍。$$V$$ 的形状是 `[num_blocks, num_kv_heads, head_size, block_size]`，token 在最里面，每个线程一次读 16 字节，是 8 个 token 的同一个维度，乘上概率，加进寄存器。最后同样两级归约，由 warp 0 写出。

`logits` 有多长，共享内存就要多大，每个 token 4 字节。A100 每个 SM 最多 164 KB，约 4 万个 token 就到顶了。

### 3. v1 慢在哪：在路上的字节不够

一个 memory-bound 的 kernel，要的是把带宽用满。[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html#1-要多少字节在飞littles-law)算过：带宽乘延迟，就是任何时刻必须在路上的字节数。A100 上是 2.0 TB/s 乘 600 纳秒，约 **1.2 MB**。

v1 在 batch 1 时有多少？

- 一个 warp 读完一块才去读下一块，最多有一块的 $$K$$ 在路上，4 KiB。
- 一个 block 有 4 个 warp，16 KiB。
- 32 个 query head 就是 32 个 block，但 4 个 head 读的是同一份 KV，真正从显存来的只有 8 份。

一共 $$8 \times 16 = 128$$ KiB，除以 600 纳秒，**0.22 TB/s，只有峰值的 11%**。108 个 SM 里，有 76 个根本没分到 block。

这是上限的推算，实际只会更低。batch 大了会好转，因为 block 数按序列数增加。

### 4. 手写版 v2：每 512 个 token 一段

办法和[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html#1-block-不够split-k)里的 split-K 一样：block 不够，就把一条序列切成几段，各算各的，最后合起来。

v2 每 512 个 token 切一段，grid 变成 `(num_heads, num_seqs, 段数)`：

```mermaid
%% 图：v1 与 v2：v1 一个 block 走完整条序列，v2 按 512 个 token 切段，再用另一个 kernel 合并
flowchart LR
    subgraph v1["v1：一条序列、一个 head，一个 block"]
        direction TB
        a1["<b>block (h, s)</b><br/>从第一个 token 读到最后一个"] --> b1["<b>整条序列的分数进共享内存</b><br/>两级归约得 m、l"] --> c1["累加 PV，写 O"]
    end
    subgraph v2["v2：每 512 个 token 一个 block"]
        direction TB
        p0["<b>block (h, s, 0)</b><br/>token 0–511"] --> r0["m₀、l₀、O₀"]
        p1["<b>block (h, s, 1)</b><br/>token 512–1023"] --> r1["m₁、l₁、O₁"]
        p2["<b>block (h, s, 2)</b><br/>剩下的"] --> r2["m₂、l₂、O₂"]
        r0 & r1 & r2 --> red["<b>合并的 kernel</b><br/>• m 取最大的<br/>• l、O 换到同一个 m 再相加"]
    end
    v1 ~~~ v2

    classDef lo fill:#fde2e2,stroke:#c0392b
    classDef hi fill:#dff5e1,stroke:#1e8449
    class a1,b1,c1 lo
    class p0,p1,p2,r0,r1,r2,red hi
```

4096 个 token 切 8 段，在路上的字节也变成 8 倍，1 MiB，上限约 1.75 TB/s，峰值的 87%。共享内存也不再随序列变长，每段最多 512 个分数，2 KiB。

每段各算出自己的 $$m_i$$、$$l_i$$ 和 $$O_i$$，怎样合？[《按行归约（下）》](/row-wise-reduction-softmax-and-layernorm.html#2-两份-m-l-怎样合成一份)讲过两份 $$(m, l)$$ 怎样合，再带上 $$O$$ 就行：

$$
m = \max_i m_i, \qquad l = \sum_i l_i\, e^{m_i - m}, \qquad O = \frac{1}{l}\sum_i O_i\, l_i\, e^{m_i - m}
$$

$$O_i$$ 是各段已经归一化过的，所以先乘回 $$l_i$$。

拿[第三章的第 0 行](#2-手算一行)验证，分数 $$[1, 3]$$ 和 $$[2, 5]$$ 各为一段：

| | 第 0 段 | 第 1 段 | 合并 |
|---|---:|---:|---:|
| $$m$$ | 3 | 5 | 5 |
| $$l$$ | 1.1353 | 1.0498 | $$1.1353 \times 0.1353 + 1.0498 = 1.2034$$ |
| $$O$$ | 18.81 | 39.53 | $$(18.81 \times 0.1536 + 39.53 \times 1.0498) \div 1.2034 = 36.88$$ |

Table: 两段各自算完再合并，和一块一块扫的结果相同

合并的 kernel 照公式写：

```cpp title="csrc/libtorch_stable/attention/attention_kernels.cuh：合并各段"
  float global_exp_sum = 0.0f;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    float l = shared_max_logits[i];
    // !ref v2-rescale
    float rescaled_exp_sum = exp_sums_ptr[i] * expf(l - max_logit);
    global_exp_sum += rescaled_exp_sum;
    shared_exp_sums[i] = rescaled_exp_sum;
  }
  __syncthreads();
  global_exp_sum = block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], global_exp_sum);
  const float inv_global_exp_sum = __fdividef(1.0f, global_exp_sum + 1e-6f);
...
  for (int i = threadIdx.x; i < HEAD_SIZE; i += NUM_THREADS) {
    float acc = 0.0f;
    for (int j = 0; j < num_partitions; ++j) {
      // !ref v2-merge +1
      acc += to_float(tmp_out_ptr[j * HEAD_SIZE + i]) * shared_exp_sums[j] *
             inv_global_exp_sum;
    }
    from_float(out_ptr[i], acc);
  }
```

注意名字：代码里的 `l` 是某一段的最大值，对应公式的 $$m_i$$。[第一处](#v2-rescale)算 $$l_i e^{m_i - m}$$，[第二处](#v2-merge)按它加权求和。

三个量要从一个 kernel 交到另一个 kernel，中间放在显存里：

![paged_attention v1 与 v2 的共享内存，以及显存里 max_logits、exp_sums、tmp_out 的下标](/img/in-post/attention-kernels-v1-v2-memory.svg)

图里的序列长 1300，切成 512、512、276 三段。同一个（序列，head）的三段挨着放，合并时连续读。每段只写 130 个数，相比它读的 512 个 token，可以忽略。

> [!NOTE] Java 经验参照：并行 stream 的 combiner
> `Stream.reduce(identity, accumulator, combiner)` 并行时把流切成几段，每段从 `identity` 开始用 `accumulator` 逐个吸收，再用 `combiner` 两两合并。
>
> 这里一一对应：$$(m, l, O)$$ 是部分结果，`identity` 是 $$(-\infty, 0, 0)$$，逐块更新是 `accumulator`，上面的公式是 `combiner`。Javadoc 要求两者相容，这里也因为相容，才能随意切段。浮点加法的顺序变了，最后几位会不同，`DoubleStream.sum()` 的文档也这样提醒。
>
> 不同的是，Java 的部分结果留在堆上直接交过去；这里要写进显存，再由另一个 kernel 读回来。

> [!NOTE] 同一个办法的其他名字
> FlashAttention 仓库叫它 Flash-decoding，参数是 `num_splits`；FlashInfer 叫 split-KV。
>
> 合并公式还有一个用处：结果分两处算出来时。vLLM 的 `merge_attn_states` 就做这件事，用在 KV 分散在几张卡上的时候（decode context parallel）：旧的上下文算一份，这一步新来的 token 算一份，再合并。它传的是 $$L = m + \ln l$$，一个数代替两个，两份的权重就是 $$e^{L_1 - L_{\max}}$$ 和 $$e^{L_2 - L_{\max}}$$ 归一化。

### 5. 现役的 Triton 版：一个 kernel 管两种阶段

vLLM v0.35.0 里，对应的 kernel 是 `kernel_unified_attention`，用 Triton 写。它和 v2 的思路相同，都是查表、切段、合并，但多做了三件事：prefill 也归它管，几个 query head 一起算，用上了 Tensor Core。

**一块 Q 怎样拼。** `BLOCK_M` 是 16 行，$$g = 4$$ 时装 4 个 token、每个 4 个 head：

```python title="vllm/v1/attention/ops/triton_unified_attention.py：一块 Q 是谁的"
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    # !ref ua-seq
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    if IS_3D:
        # !ref ua-segm
        segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(
            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
        )
        if segm_idx >= num_active_segments:
            return
...
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    # !ref ua-pos
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
```

- grid 的第二维是 **KV head**，不是 query head。同一份 KV 只有一个 program 去读。
- 第 `m` 行[属于第 `m // g` 个 token](#ua-pos)、组里第 `m % g` 个 head，就是上一章 GQA 图里的拼法。
- [`resolve_seq_and_query_len`](#ua-seq) 查出这一块属于哪条序列、这一步有几行 $$Q$$、整条序列多长。decode 和 prefill 的差别只在这几个数上：decode 时 16 行里只有 4 行有效，其余遮掉。

**怎样读分页的 KV。** 主循环沿 KV 一次走一个 tile，decode 时 16 个 token，prefill 时 32 个：

```python title="vllm/v1/attention/ops/triton_unified_attention.py：主循环"
    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        # !ref ua-table +2
        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
        ).to(tl.int64)
...
            # !ref ua-koff +5
            k_offset = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + offs_d[:, None] * stride_k_cache_3
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            )
            # K : (HEAD_SIZE, TILE_SIZE)
            K_load = tl.load(
                key_cache_ptr + k_offset,
                mask=dim_mask[:, None] & tile_mask[None, :],
                other=0.0,
            )
...
            S += score_scale * tl.dot(Q, K)
...
        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )
...
        # !ref ua-step +1
        M, L, P, alpha = softmax_step(S, M, L)
        acc = acc * alpha[:, None]
...
            acc += tl.dot((P * p_scale).to(V.dtype), V) / p_scale
```

[查表](#ua-table)是对 tile 里的每个 token 各查一次，得到一排物理块号，再[算出一排地址](#ua-koff)。写法上不要求一个 tile 落在同一块里。[最后两步](#ua-step)就是第三章的 online softmax。

**什么时候切段。** decode 的 block 太少时，grid 加上第三维，固定 16 段，源码里叫 3D：

- 条件是 $$Q$$ 的块数不超过 `128 // num_kv_heads`。Llama-3-8B 是 $$128 \div 8 = 16$$，也就是**不超过 16 条序列就切段**。
- 超过了，光靠序列数和 head 数已经有 128 个以上的 program，超过 108 个 SM，切段反而白白多一次合并。
- 一条序列一步送进好几个 token 时（投机解码），不超过 8 个也可以切。

一条序列切成几段，由 [`split_k_segment_layout`](#ua-segm) 算：

![一条 1300 个 token 的序列，v1 不切，v2 每 512 个切一段，unified 最多切 16 段](/img/in-post/attention-kernels-segments.svg)

v2 是**每段长度固定**，短序列切不出几段。unified 是**段数固定**：1300 个 token 是 82 个 tile，每段 6 个 tile，切出 14 段。1300 个 token 时，v2 只有 3 个 block 去读，unified 有 14 个。

滑动窗口的模型只切窗口里的那一段，免得前面几段一个有用的 token 都没有。

### 6. `reduce_segments`：把各段合起来

各段把 `acc`、$$m$$、$$l$$ 写进显存，由第二个 kernel 合并，每个（token，query head）一个 program：

```python title="vllm/v1/attention/ops/triton_unified_attention.py：reduce_segments 的合并"
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    # Empty segments must not set the maximum. Unvisited segments retain
    # the M=-inf,L=1 initial state.
    # !ref rs-valid
    valid_segment = segm_mask & (segm_expsum > 0) & (segm_max != float("-inf"))
    segm_max = tl.where(valid_segment, segm_max, float("-inf"))
    # !ref rs-max
    overall_max = tl.max(segm_max)

    # load and rescale segment exp sums
    # !ref rs-scale
    segment_scale = tl.where(valid_segment, tl.exp(segm_max - overall_max), 0.0)
    segm_expsum = segm_expsum * segment_scale
    # !ref rs-sum
    overall_expsum = tl.sum(segm_expsum)
...
    # !ref rs-out +1
    segm_output *= segment_scale[:, None]
    acc_sum = tl.sum(segm_output, axis=0)
    # safely divide by overall_expsum, returning 0.0 if overall_expsum is 0
    # !ref rs-div
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)
```

和 v2 逐步对照：

- [求全局的 $$m$$](#rs-max)，[每段的系数 $$e^{m_i - m}$$](#rs-scale)，[求全局的 $$l$$](#rs-sum)。
- [各段的输出乘系数再相加](#rs-out)，[最后除一次](#rs-div)。这里存的是**还没归一化**的 `acc`，所以不用像 v2 那样乘回 $$l_i$$。
- 多了[一步检查](#rs-valid)：没有任何有效 token 的段，$$m$$ 还是 $$-\infty$$，要先排除，否则会算出 NaN。

用刚才的数字：两段的 `acc` 是 21.35 和 41.49，系数是 0.1353 和 1。$$(21.35 \times 0.1353 + 41.49) \div 1.2034 = 36.88$$，还是同一个数。

### 7. 两代放在一起

KV 的存放顺序也变了：

![同一个物理块里，token 3 的 K 在两种存放顺序下的位置](/img/in-post/attention-kernels-kv-layouts.svg)

v1 为自己的读法专门排了一种顺序。unified 用的是普通的 `[num_blocks, block_size, num_kv_heads, head_size]`，一个 token 的 128 维连着放，256 字节。Triton 编译出来是每个线程读 16 字节，同样能合并。写入也简单：新 token 的 8 个 head 连成 2 KiB，一次写完。

| | v1 | v2 | unified（v0.35.0） |
|---|---|---|---|
| 写法 | CUDA | CUDA | Triton |
| 管哪个阶段 | decode | decode | prefill 与 decode |
| 一个 block 负责 | 一个 query head | 一个 query head 的一段 | 一个 KV head，$$g$$ 个 query head 一起，切段时是其中一段 |
| 怎样切段 | 不切 | 每段 512 个 token | 最多 16 段，序列多时不切 |
| softmax | 整条序列三遍 | 每段三遍 | online |
| 矩阵乘 | 普通乘加 | 普通乘加 | Tensor Core |
| 共享内存 | 随序列变长 | 固定 | 固定 |
| 同一份 KV 被读几次 | $$g$$ 次，靠 L2 挡 | $$g$$ 次，靠 L2 挡 | 1 次 |
| batch 1、4096 个 token 的 block 数 | 32 | 256 | 128 |

Table: vLLM 三个读分页 KV 的 kernel（block 数按 Llama-3-8B 算）

**没变的是思路：查表找到块，切段让更多 SM 一起读，再用同一个公式合起来。**

## 八、实现

### 1. 完整的 Triton 版前向

下面是一个能运行的 FlashAttention 前向，支持因果掩码和 GQA。输入是连续存放的 `[B, H, N, d]`，不带分页：

```python title="flash_attn_triton.py：带因果掩码与 GQA 的前向"
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner(
    acc, l_i, m_i, q,
    K_base, V_base, stride_kn, stride_vn,
    offs_m, offs_d, qk_scale,
    lo, hi, N_CTX,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
):
    # 遍历 [lo, hi) 里的 KV 块，lo 是 BLOCK_N 的倍数
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < N_CTX
        # K 的转置：[HEAD_DIM, BLOCK_N]
        k = tl.load(K_base + offs_n[None, :] * stride_kn + offs_d[:, None],
                    mask=kv_mask[None, :], other=0.0)
        # !ref tf-s
        qk = tl.dot(q, k) * qk_scale          # 已含 1/sqrt(d) 与 log2(e)
        if MASKED:
            allowed = (offs_m[:, None] >= offs_n[None, :]) & kv_mask[None, :]
        else:
            allowed = kv_mask[None, :]
        qk = tl.where(allowed, qk, float("-inf"))
        # !ref tf-soft +4
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V_base + offs_n[:, None] * stride_vn + offs_d[None, :],
                    mask=kv_mask[:, None], other=0.0)
        # !ref tf-pv
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij
    return acc, l_i, m_i


@triton.jit
def _attn_fwd(
    Q, K, V, O, Lse,
    stride_qz, stride_qh, stride_qm,
    stride_kz, stride_kh, stride_kn,
    stride_vz, stride_vh, stride_vn,
    stride_oz, stride_oh, stride_om,
    H_Q, N_CTX, sm_scale,
    GROUP: tl.constexpr,        # H_Q // H_KV
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    # !ref tf-grid +1
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H_Q
    off_hq = off_hz % H_Q
    # !ref tf-gqa
    off_hk = off_hq // GROUP     # query head -> KV head

    Q_base = Q + off_z * stride_qz + off_hq * stride_qh
    K_base = K + off_z * stride_kz + off_hk * stride_kh
    V_base = V + off_z * stride_vz + off_hk * stride_vh
    O_base = O + off_z * stride_oz + off_hq * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = offs_m < N_CTX
    q = tl.load(Q_base + offs_m[:, None] * stride_qm + offs_d[None, :],
                mask=q_mask[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634

    if IS_CAUSAL:
        # !ref tf-diag
        diag_lo = start_m * BLOCK_M
        # 第一段：对角线左边的块，不用掩码
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q, K_base, V_base, stride_kn, stride_vn,
            offs_m, offs_d, qk_scale, 0, diag_lo, N_CTX,
            BLOCK_N=BLOCK_N, MASKED=False)
        # 第二段：对角线上的块，逐个元素遮
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q, K_base, V_base, stride_kn, stride_vn,
            offs_m, offs_d, qk_scale, diag_lo, tl.minimum(diag_lo + BLOCK_M, N_CTX), N_CTX,
            BLOCK_N=BLOCK_N, MASKED=True)
    else:
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q, K_base, V_base, stride_kn, stride_vn,
            offs_m, offs_d, qk_scale, 0, N_CTX, N_CTX,
            BLOCK_N=BLOCK_N, MASKED=False)

    acc = acc / l_i[:, None]
    # !ref tf-lse
    lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
    tl.store(Lse + off_hz * N_CTX + offs_m, lse, mask=q_mask)
    tl.store(O_base + offs_m[:, None] * stride_om + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=q_mask[:, None])


def flash_attn_fwd(q, k, v, causal=True, sm_scale=None,
                   BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=3):
    """q: [B, Hq, N, d]；k, v: [B, Hkv, N, d]；返回 (o, lse)。"""
    B, Hq, N, D = q.shape
    Hkv = k.shape[1]
    assert k.shape == v.shape and k.shape[0] == B and k.shape[2] == N and k.shape[3] == D
    assert Hq % Hkv == 0 and D in (16, 32, 64, 128, 256)
    assert BLOCK_M % BLOCK_N == 0
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    o = torch.empty_like(q)
    lse = torch.empty((B, Hq, N), device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(N, BLOCK_M), B * Hq)
    _attn_fwd[grid](
        q, k, v, o, lse,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        Hq, N, sm_scale,
        GROUP=Hq // Hkv, HEAD_DIM=D,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, IS_CAUSAL=causal,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o, lse
```

- **[grid](#tf-grid)** 是（$$Q$$ 的块，batch × head），$$Q$$ 的块在前，同一个 head 挨着启动。[GQA 只要一次整除](#tf-gqa)。
- **[第一个矩阵乘](#tf-s)、[online softmax](#tf-soft)、[第二个矩阵乘](#tf-pv)** 就是第三章的五步。
- **用 `exp2` 不用 `exp`**：硬件有以 2 为底的指令 `ex2.approx`，用 `exp` 要多乘一次。所以把 $$\log_2 e$$ 提前乘进 scale，全程以 2 为底，最后[把 `lse` 换回自然对数](#tf-lse)。
- **不会出 NaN**：每行遇到的第一个 tile 里，至少有一列看得到，因为[对角块的起点](#tf-diag)不超过这一行的编号。

### 2. 编译出来什么样

Triton 没有提「按行分还是按列分」，编译器会怎样选？P 又有没有在寄存器里直接接着用？把上面的 kernel 换几组参数编译，看主循环里有什么：

| tile，warp 数 | warp 怎样分 | 循环里读写共享内存换手 | 循环里的 `bar.sync` | 寄存器溢出 |
|---|---|---|---:|---:|
| 128×64，8 个 | 按行 | 没有 | 2 | 0 |
| 128×64，4 个 | 按行 | 没有 | 2 | 90 |
| 64×64，4 个 | **按列** | 36 次写，20 次读 | 9 | 0 |
| 64×64，2 个 | **按列** | 52 次写，20 次读 | 9 | 37 |

Table: 同一个 kernel 换 tile 与 warp 数的编译结果（d = 128，sm_80，非因果，Triton 3.7.0）

**第一行是最好的一组**，也是函数的默认值。softmax 和 P 都没有经过共享内存，和 FlashAttention-2 手写的一样。$$Q$$ 也留在共享内存里，每个 tile 用 `ldmatrix` 重装。

**把 `BLOCK_M` 减到 64，编译器就改成按列分了。** 每个 tile 的最大值、行和、$$P$$ 都要经共享内存换手，多出 7 次同步，正是第四章说要避免的。

原因在编译器选 warp 分法的规则（v3.8.0 的 `warpsPerTileV2`）：两个 `tl.dot` 首尾相接时，结果的行数不少于列数就按行分，否则按列分。第二个矩阵乘的结果是 $$O$$，形状 `BLOCK_M × HEAD_DIM`。所以 A100 上要记住一条：**`BLOCK_M` 不要小于 head dim。**

第二行说明另一头也有边界：4 个 warp 时每个线程的累加器太多，寄存器放不下，溢出了 90 处。换到 H100（`sm_90`）没有这个问题，编译器总是按行分。

> [!NOTE] 为什么 $$P$$ 能直接接着用
> `mma` 的输出 C 和输入 A，每个线程拿的位置是对得上的。两个相邻的 16×8 输出，正好拼成一个 16×16 的输入：
>
> ![C 累加器到 A fragment 的寄存器复用](/img/in-post/attention-kernels-c-to-a-fragment.svg)
>
> 线程手里的 4 个 FP32 转成 BF16，两两装进一个寄存器，就是下一条 `mma` 的 A 的一半。一次共享内存都不用碰。

### 3. 对答案与计时

和 PyTorch 的 `F.scaled_dot_product_attention` 对照：

```python title="flash_attn_triton.py：与 PyTorch 对照并计时"
def check(B=2, Hq=32, Hkv=8, N=4096, D=128, causal=True, dtype=torch.bfloat16):
    torch.manual_seed(0)
    q = torch.randn(B, Hq, N, D, device="cuda", dtype=dtype)
    k = torch.randn(B, Hkv, N, D, device="cuda", dtype=dtype)
    v = torch.randn(B, Hkv, N, D, device="cuda", dtype=dtype)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
    out, lse = flash_attn_fwd(q, k, v, causal=causal)
    torch.testing.assert_close(out, ref, rtol=1.6e-2, atol=1e-2)
    # lse 和 FP32 参考对照：每次只为一个 head 存下 N x N 的 S（64 MiB）
    g = Hq // Hkv
    causal_mask = torch.ones(N, N, device="cuda", dtype=torch.bool).triu(1)
    for b in range(B):
        for h in range(Hq):
            s = (q[b, h].float() @ k[b, h // g].float().T) / math.sqrt(D)
            if causal:
                s = s.masked_fill(causal_mask, float("-inf"))
            torch.testing.assert_close(lse[b, h], torch.logsumexp(s, dim=-1),
                                       rtol=1e-3, atol=1e-3)
    print("ok")


def bench(B=1, Hq=32, Hkv=8, N=4096, D=128, causal=True, dtype=torch.bfloat16):
    q = torch.randn(B, Hq, N, D, device="cuda", dtype=dtype)
    k = torch.randn(B, Hkv, N, D, device="cuda", dtype=dtype)
    v = torch.randn(B, Hkv, N, D, device="cuda", dtype=dtype)
    flops = 4 * B * Hq * N * N * D * (0.5 if causal else 1.0)
    ms_tri = triton.testing.do_bench(lambda: flash_attn_fwd(q, k, v, causal=causal))
    ms_ref = triton.testing.do_bench(
        lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True))
    print(f"triton : {ms_tri:.3f} ms  {flops / ms_tri / 1e9:.1f} TFLOPS")
    print(f"sdpa   : {ms_ref:.3f} ms  {flops / ms_ref / 1e9:.1f} TFLOPS")


if __name__ == "__main__":
    check()
    check(N=4000)                 # 不是 128 的倍数，走到补齐的行
    check(causal=False)
    bench()
```

**容差**：两边的 $$P$$ 都转成了 BF16，分块不同，加的顺序也不同，差到百分之一是正常的，所以 `out` 的容差放到 `1e-2`。`lse` 全程 FP32，可以严得多。`out` 的误差明显超过它，多半是掩码边界或 GQA 的对应写错了。

**该有多快**：32 个 head、因果，计算量是 137 GFLOP，除以 312 TFLOPS，下界 **0.44 毫秒**。`F.scaled_dot_product_attention` 在 A100 上这种输入通常走 FlashAttention-2，按论文的 50%–73% 算，是 0.6–0.9 毫秒。Triton 版没有实测，预计略慢一些。计时后先看溢出是不是 0，再看 Tensor Core 利用率。

> [!NOTE] 和 Triton 官方教程的差别
> 官方教程的 06 号就是 fused attention，还带反向。结构相同，有三处不同：
>
> - 用 tensor descriptor 读写，H100 上会编译成 TMA。
> - 看不到的位置加 $$-10^6$$，不是设成 $$-\infty$$，免得出 NaN。
> - 循环写成 `tl.range(..., warp_specialize=...)`，打开后编译器自动分出专门搬数据的线程，对应第四章 FlashAttention-3 的分工。

### 4. CUDA 版的核心循环

手写时，上面的一轮循环要写成什么样？下面是骨架，**不能直接编译**，省略了搬运、寄存器对应和边界处理。取 64×64 的 tile，4 个 warp，每个 warp 16 行：

```cpp title="flash_attn_skeleton.cu：一个 warp 的核心循环（骨架）"
// 每个线程手里：
//   Q       ：16 x 128，BF16，32 个寄存器，一直留着
//   S / P   ：16 x 64，FP32，32 个寄存器
//   O       ：16 x 128，FP32，64 个寄存器
//   m、l    ：各 2 个，本线程负责第 lane/4 行和第 lane/4 + 8 行
__device__ void attn_one_warp(/* ... */) {
  float acc_o[16][4] = {0};
  float m_row[2] = {-INFINITY, -INFINITY};
  float l_row[2] = {0.f, 0.f};

  for (int n_block = n_block_min; n_block < n_block_max; ++n_block) {
    // (0) K_j、V_j 已经由 cp.async 搬进共享内存
    // (1) S = Q K^T：8 x 8 = 64 条 mma
    float acc_s[8][4] = {0};
    for (int kk = 0; kk < 8; ++kk)
      for (int nn = 0; nn < 8; ++nn)
        mma_m16n8k16_bf16(acc_s[nn], frag_q[kk], ldmatrix_k(smem_k, nn, kk));

    // (2) 先乘 scale，再求行最大值
    // !ref sk-scale +1
    for (int nn = 0; nn < 8; ++nn)
      for (int e = 0; e < 4; ++e) acc_s[nn][e] *= scale_log2e;
    float m_new[2];
    for (int r = 0; r < 2; ++r) {
      float mx = m_row[r];
      for (int nn = 0; nn < 8; ++nn) mx = fmaxf(mx, fmaxf(acc_s[nn][2*r], acc_s[nn][2*r+1]));
      // !ref sk-quad +1
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      m_new[r] = mx;
    }
    // (3) 修正 l 和 O，算 P 和行和
    for (int r = 0; r < 2; ++r) {
      float alpha = exp2f(m_row[r] - m_new[r]);
      l_row[r] *= alpha;
      for (int nn = 0; nn < 16; ++nn) { acc_o[nn][2*r] *= alpha; acc_o[nn][2*r+1] *= alpha; }
      float rs = 0.f;
      for (int nn = 0; nn < 8; ++nn) {
        acc_s[nn][2*r]   = exp2f(acc_s[nn][2*r]   - m_new[r]);
        acc_s[nn][2*r+1] = exp2f(acc_s[nn][2*r+1] - m_new[r]);
        rs += acc_s[nn][2*r] + acc_s[nn][2*r+1];
      }
      rs += __shfl_xor_sync(0xffffffff, rs, 1);
      rs += __shfl_xor_sync(0xffffffff, rs, 2);
      l_row[r] += rs;  m_row[r] = m_new[r];
    }
    // (4) P 从 C 的摆法换成 A 的摆法，只在寄存器里转 BF16
    // !ref sk-pack +1
    uint32_t frag_p[4][4];
    pack_c_to_a_bf16(acc_s, frag_p);
    // (5) O += P V：4 x 16 = 64 条 mma
    // !ref sk-v +2
    for (int kk = 0; kk < 4; ++kk)
      for (int nn = 0; nn < 16; ++nn)
        mma_m16n8k16_bf16(acc_o[nn], frag_p[kk], ldmatrix_v_trans(smem_v, nn, kk));
    // (6) 发起下一块的 cp.async，同步，换缓冲
  }
  // O /= l，写回；lse = (m + log2(l)) * ln2
}
```

- **[两次 shuffle](#sk-quad) 就求出行最大值**：一行的数都在同一个 quad 手里。
- **[先乘 scale 再求最大值](#sk-scale)**：反过来就错了。某一行最大是 200，scale 是 0.1，先求最大值得 200，指数变成 $$20 - 200 = -180$$，下溢成 0，整行的 $$l$$ 是 0，最后 0 除以 0 得 NaN。
- **[`pack_c_to_a_bf16`](#sk-pack)** 就是上面那张 C 到 A 的图，寄存器号这样对应：

```cpp title="flash_attn_skeleton.cu：pack_c_to_a_bf16 的对应关系"
frag_p[kk][0] = pack(acc_s[2*kk][0],     acc_s[2*kk][1]);      // 行 g，    列 0-7 里的两个
frag_p[kk][1] = pack(acc_s[2*kk][2],     acc_s[2*kk][3]);      // 行 g + 8，列 0-7 里的两个
frag_p[kk][2] = pack(acc_s[2*kk + 1][0], acc_s[2*kk + 1][1]);  // 行 g，    列 8-15 里的两个
frag_p[kk][3] = pack(acc_s[2*kk + 1][2], acc_s[2*kk + 1][3]);  // 行 g + 8，列 8-15 里的两个
```

- **[$$V$$ 要转置着装](#sk-v)**：$$PV$$ 里 $$V$$ 是 $$k \times n$$，和 $$K$$ 的方向相反，用 `ldmatrix` 的转置形式。

这里每个 warp 只有 16 行，$$Q$$ 常驻也只要 128 个寄存器。FlashAttention-2 是 32 行，就放不下了。

### 5. 对照 FlashAttention-2 的源码

真实的主循环在 `flash_fwd_kernel.h`，用 CuTe 写，每一步都能和骨架对上：

```cpp title="csrc/flash_attn/src/flash_fwd_kernel.h：不用掩码的那一段循环"
    for (; n_block >= n_block_min; --n_block) {
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
        clear(acc_s);
        // !ref fl-waitk
        FLASH_NAMESPACE::cp_async_wait<0>();
        __syncthreads();
...
        // !ref fl-copyv
        FLASH_NAMESPACE::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, tVgV, tVsV, tKVcKV, tKVpKV);
        cute::cp_async_fence();

        // !ref fl-gemm +3
        FLASH_NAMESPACE::gemm(
            acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
            smem_thr_copy_Q, smem_thr_copy_K
        );
...
        // !ref fl-waitv
        FLASH_NAMESPACE::cp_async_wait<0>();
        __syncthreads();
        if (n_block > n_block_min) {
...
            // !ref fl-copyk
            FLASH_NAMESPACE::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, tKgK, tKsK, tKVcKV, tKVpKV);
...
            cute::cp_async_fence();
        }
...
        // !ref fl-soft
        softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/Is_local>(acc_s, acc_o, params.scale_softmax_log2);

        Tensor rP = FLASH_NAMESPACE::convert_type<Element>(acc_s);
...
        // !ref fl-ptoa
        Tensor tOrP = make_tensor(rP.data(), FLASH_NAMESPACE::convert_layout_acc_Aregs<typename Kernel_traits::TiledMma>(rP.layout()));

        // !ref fl-pv
        FLASH_NAMESPACE::gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
    }
```

- **循环倒着走**，从最后一块到第一块。因果掩码的对角块在最后，先单独跑完（上面还有一段带掩码的循环），剩下的都不用掩码。
- **$$K$$、$$V$$ 交替搬**：[等 $$K$$ 到](#fl-waitk)，[发 $$V$$](#fl-copyv)，[算 $$S$$](#fl-gemm)，[等 $$V$$ 到](#fl-waitv)，[发下一块 $$K$$](#fl-copyk)，再做 [softmax](#fl-soft) 和[第二个矩阵乘](#fl-pv)。就是第四章两块缓冲轮流用的那张图。
- **[$$P$$ 当成 A 用](#fl-ptoa)**：`convert_layout_acc_Aregs` 只改 Layout，不动数据（[《Tensor Core GEMM（下）》](/tensor-core-gemm-hopper-and-cutlass.html#2-fragment-就是一个-layout)讲过 Layout 是什么）。
- **三个文件分工**：循环在这里，`softmax.h` 更新 $$m$$、$$l$$、$$O$$，`mask.h` 把看不到的位置设成 $$-\infty$$。
- **行和的 shuffle 推迟到最后**：每个 tile 只要各线程自己加，中途用不到完整的 $$l$$；最大值每个 tile 都要用，省不掉。

### 6. decode 时，unified 编译出来什么样

第七章的 `kernel_unified_attention`，按 Llama-3-8B 的 decode 编译（tile 16，切段），主循环是这样：

- **warp 按列分**：一块只有 16 行，正好一条 `mma`，没法再按行分给 4 个 warp。所以每个 tile 都要跨 warp 归约，有 9 次 `bar.sync`。
- **查表不妨碍合并**：$$K$$、$$V$$ 都用 `cp.async` 每线程 16 字节地搬。
- **没有做到边搬边算**：查表要先读一次显存，占掉流水的一级。`num_stages` 取默认的 3 时，$$K$$、$$V$$ 只有一块缓冲，循环里是 `wait_group 0`，要等数据全到了才往下走。加到 5 才有两块缓冲。

decode 受限于带宽，最后一条听上去很要紧。但切成 16 段之后，有 128 个 program 同时在读，一个在等，别的在搬。改成 5 快不快，要实测才知道。

### 7. 各后端用了哪几个手段

自己写 kernel 之前，先看看有没有现成的。vLLM v0.35.0 在 NVIDIA 卡上主要有三个后端：

| | FlashAttention | FlashInfer | Triton |
|---|---|---|---|
| 写法 | CUDA 和 CuTe 手写 | CUDA，用到时现场编译 | Triton |
| 按 $$Q$$ 的行分 warp | 有 | 有；$$Q$$ 不超过 16 行时改成按列 | 编译器选，见上 |
| 专门搬数据的线程、ping-pong | H100 用 FlashAttention-3 时有 | H100 上有，改自 FlashAttention-3 | 没有 |
| 分页的 KV | vLLM 维护的分支加了 `block_table` | 本来就支持 | 每个 token 查表 |
| 切段 | `num_splits`，可以提前算好 | 在 CPU 上先规划，按各序列的长短分配 | 固定 16 段 |
| 适合 | prefill，长 $$Q$$ | decode，长短不一的 batch | 新的掩码或 KV 格式，改起来最快；AMD 也能用 |

Table: vLLM v0.35.0 三个主要 attention 后端用到的手段

默认的先后顺序是 FlashAttention、FlashInfer、Triton，前面的不支持才用后面的。Blackwell 上做因果 attention 时 FlashInfer 提到最前。H100 用 FlashAttention-3，Blackwell 用 FlashAttention-4，其余用 FlashAttention-2。想自己指定，用 `--attention-backend`。

> [!NOTE] 不在 vLLM 里时
> PyTorch 的 `F.scaled_dot_product_attention` 自己不是 kernel，而是按输入在几种实现里挑：FlashAttention-2、cuDNN、xFormers 派生的省显存版，都不合适时用三步的普通写法。`torch.nn.attention.sdpa_kernel` 可以强制指定。
>
> cuDNN 是 NVIDIA 的闭源库，在 H100 上训练时很强。xFormers 是更早的省显存实现，现在多见于视觉模型。

选哪个，看瓶颈在哪边：

- **$$Q$$ 长**：看谁更能喂满 Tensor Core，用 FlashAttention。
- **$$Q$$ 只有一行**：看谁更会切段、能把带宽用满，FlashInfer 的规划最细。
- **要加新的掩码、偏置或 KV 格式**：改 Triton 最省事。

## 九、本文小结

### 1. 执行全貌回顾

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：一个 attention kernel 从头到尾：数据从哪来，在片上怎么走，切段时怎样合
flowchart TB
    subgraph SRC["从哪里读"]
        direction TB
        QH["<b>Q</b><br/>• prefill：很多行<br/>• decode：每个 head 一行，g 个 head 拼一块"]
        KVH["<b>K、V</b><br/>• 训练：连续存放<br/>• 推理：查 block table 找到物理块"]
    end
    subgraph LOOP["一个 block：沿 K、V 一块块扫"]
        direction TB
        SM["<b>共享内存</b><br/>Q 的一块，K、V 各一到两块缓冲"]
        S["<b>S = QKᵀ</b><br/>Tensor Core，结果在寄存器"]
        SOFT["<b>online softmax</b><br/>• 更新 m、l，得到 α<br/>• P = exp(S − m)"]
        PV["<b>O = αO + PV</b><br/>P 直接当 A，O 一直在寄存器"]
        SM --> S --> SOFT --> PV
        PV -->|"S、P 丢掉，下一块"| SM
    end
    subgraph END["收尾"]
        direction TB
        ONE["<b>没切段</b><br/>O ÷ l，写回；训练再存一个 L"]
        MANY["<b>切了段</b><br/>• 各段写出 O、m、l<br/>• 另一个 kernel 合并"]
    end
    SRC -->|"cp.async 或 TMA"| LOOP
    PV -->|"一个 block 扫完整条"| ONE
    PV -->|"一个 block 只扫一段"| MANY
```

| 对象 | 谁产生、何时 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| $$S$$、$$P$$ 的一块 | 每个 tile 算出来 | 寄存器，同一组寄存器先放 $$S$$ 再放 $$P$$ | 一个 tile | 本线程 |
| $$m$$、$$l$$ | 每个 tile 更新 | 寄存器，每行一个 | 整个扫描 | 管这一行的线程 |
| $$O$$ 的累加器 | 开始时清零，每个 tile 累加 | 寄存器 | 整个扫描 | 本线程 |
| $$Q$$ 的一块 | 开始时搬进来 | 共享内存，行数少时放寄存器 | 整个扫描 | 整个 block |
| $$K$$、$$V$$ 的一块 | 每个 tile 搬一次 | 共享内存；重读时来自 L2 | 一个 tile | 整个 block |
| $$L = m + \ln l$$ | 扫完时写出 | 显存，每行一个数 | 到反向用完 | 反向的 kernel |
| 各段的 $$O$$、$$m$$、$$l$$ | 切段时各 block 写出 | 显存里的中间缓冲 | 到合并完 | 合并的 kernel |
| block table | 推理引擎每一步更新 | 显存 | 一步 | 所有 block |

Table: attention kernel 里各对象的产生者、存放位置、寿命与可见范围

### 2. 要点回顾

- **慢在搬中间结果**：标准实现搬 132 MiB，其中 128 MiB 是 $$S$$ 和 $$P$$。
- **FlashAttention 省的是搬运，不省计算**。$$S$$ 和 $$P$$ 只活一个 tile，每行只留 $$m$$、$$l$$ 和 $$O$$。
- **重读要靠 L2 接住**。不命中的话，66 MiB 仍然卡在显存带宽上。
- **瓶颈一路在移动**：先是显存，然后是 warp 之间的同步，再是 `exp`。FlashAttention 三代各解决一个。
- **`BLOCK_M` 不要小于 head dim**：A100 上 Triton 会改成按列分 warp，每个 tile 多 7 次同步。
- **decode 只看带宽**：每个 token 每字节 KV 只算 $$g$$ 次，要做的是少存字节、多几个 SM 一起读。
- **切段能成立，是因为 $$(m, l, O)$$ 可以合并**。v2、`reduce_segments`、Flash-decoding 是同一个公式。
- **分页只改地址，不改字节数**。

### 3. 速查表

| | 标准实现 | FlashAttention（$$B_r = 128$$） |
|---|---:|---:|
| $$Q$$、$$K$$、$$V$$、$$O$$ 各一次 | 4 MiB | 4 MiB |
| $$S$$、$$P$$ 往返 | 128 MiB | 0 |
| $$K$$、$$V$$ 重读 | 0 | 62 MiB，多在 L2 命中 |
| 合计 | 132 MiB | 66 MiB，显存实际接近 4 MiB |
| 计算 | 8.6 GFLOP | 8.6 GFLOP，外加少量修正 |
| 瓶颈 | 显存带宽，69 微秒 | 算力，28 微秒（L2 命中时） |

Table: 标准实现与 FlashAttention（N = 4096，d = 128，单 head，BF16，A100）

| | FlashAttention（1） | FlashAttention-2 | FlashAttention-3 |
|---|---|---|---|
| 解决什么 | $$S$$、$$P$$ 往返显存 | $$O$$ 往返显存，warp 间同步，block 太少 | `exp` 时 Tensor Core 空着 |
| 外层循环 | $$K$$、$$V$$ | $$Q$$ | $$Q$$ |
| warp 分工 | 按 $$K$$ 的列 | 按 $$Q$$ 的行 | 一组搬，两组算，ping-pong |
| 硬件 | Turing、Ampere | Ampere 起 | 只有 H100 这一代 |

Table: FlashAttention 三代

| | prefill | decode |
|---|---|---|
| $$Q$$ 的行数 | $$N_q$$，几百到几千 | 1 |
| 每读 1 字节 KV 算几次 | $$N_q \cdot g$$ | $$g$$ |
| 瓶颈 | Tensor Core | 显存带宽 |
| 时间下界 | 计算量 ÷ 峰值 | （权重 + batch × 上下文 × 128 KiB）÷ 带宽 |
| 主要手段 | 按行分 warp、流水、ping-pong | GQA 拼块、切段、KV 量化 |

Table: prefill 与 decode（每 token 的 KV 按 Llama-3-8B，BF16）

| 出现什么 | 先查什么 |
|---|---|
| 输出有 NaN | 整行被遮住时减了 $$-\infty$$；scale 在求最大值之后才乘 |
| 输出整体偏差大 | 掩码边界；query head 到 KV head 的对应 |
| Compute 高，Tensor Core 利用率低 | 循环里有没有换手和多余的同步；`exp`、类型转换 |
| 寄存器溢出 | 每个 warp 管的行数太多；$$Q$$ 是不是没必要常驻 |
| decode 带宽上不去 | 同时在读的 block 够不够；要不要切段 |

Table: attention kernel 常见问题与检查顺序

这一篇的 $$Q$$、$$K$$、$$V$$ 都是 BF16。把数换成 8 位、4 位，要读的字节还能再减，但 kernel 里多了 scale 和零点要处理。下一篇[《量化 GEMM——W4A16、FP8 与 NVFP4》](/quantized-gemm-w4a16-fp8-and-nvfp4.html)讲这件事。

## 十、自测

1. $$N = 8192$$、$$d = 128$$、32 个 head、BF16：标准实现每层的 $$S$$ 多大？FlashAttention 把它放在哪里？

   <details markdown="1"><summary>答案</summary>

   $$32 \times 8192^2 \times 2 = 4$$ GiB。FlashAttention 每次只算一块，比如 128×64，放在寄存器里，用完就丢。

   </details>

2. $$K$$、$$V$$ 要被重读几遍？既然要重读，为什么还快？

   <details markdown="1"><summary>答案</summary>

   $$N / B_r$$ 遍，$$Q$$ 的每一块都要从头扫到尾。快是因为重读大多在 L2 命中：同一个 head 的 block 挨着启动，同时在跑的只涉及几个 head，KV 放得进 L2。$$B_r$$ 越大重读越少，但它受寄存器和共享内存限制。

   </details>

3. FlashAttention-2 比第一版多用上了 Tensor Core，改了哪几处？

   <details markdown="1"><summary>答案</summary>

   - 外层循环换成 $$Q$$ 的块，$$O$$、$$m$$、$$l$$ 一直留在寄存器里，不再每步往返显存。
   - warp 按 $$Q$$ 的行分，一行归一个 warp，softmax 不用跨 warp 同步。
   - 按 $$Q$$ 的块切开之后 block 多了，序列少的时候也能填满 SM。

   </details>

4. decode，batch 32，每条上下文 8192，Llama-3-8B，H100（3.35 TB/s）：一步至少多久？

   <details markdown="1"><summary>答案</summary>

   KV 是 $$32 \times 8192 \times 128$$ KiB = 32 GiB，也就是 34.4 GB。加上权重 15.0 GB，共 49.4 GB，除以 3.35 TB/s，约 **14.7 毫秒**。KV 占了七成。

   </details>

5. 一段的 $$(m, l, O)$$ 是 $$(2,\ 1.5,\ 10)$$，另一段是 $$(4,\ 2,\ 20)$$，$$O$$ 都已经归一化。合并后是多少？

   <details markdown="1"><summary>答案</summary>

   $$m = 4$$。第一段的系数是 $$e^{2-4} = 0.1353$$，所以 $$l = 1.5 \times 0.1353 + 2 = 2.203$$。

   $$O = (10 \times 1.5 \times 0.1353 + 20 \times 2) \div 2.203 = 42.03 \div 2.203 = 19.08$$。

   </details>

6. 把第八章的 Triton kernel 改成 `BLOCK_M=64`、`num_warps=4`，$$d = 128$$，在 A100 上结果对不对，速度会怎样？

   <details markdown="1"><summary>答案</summary>

   结果是对的。但 `BLOCK_M` 小于 head dim，编译器会按列分 warp，每个 tile 的 softmax 和 $$P$$ 都要经共享内存换手，同步从 2 次变成 9 次。$$K$$、$$V$$ 的重读也多了一倍。预计会变慢，慢多少要实测。

   </details>

[^q0]: 标准实现约 **132 MiB**：$$S$$、$$P$$ 各 32 MiB，都要写出去再读回来，共 128 MiB，加上 $$Q$$、$$K$$、$$V$$、$$O$$ 的 4 MiB。FlashAttention 约 **66 MiB**：$$Q$$、$$O$$ 各 1 MiB，$$K$$、$$V$$ 按 $$B_r = 128$$ 重读 32 遍，64 MiB。重读大多在 L2 命中，真正到显存的接近 4 MiB，瓶颈就从显存带宽变成了算力。详见[第二章](#二先算账时间花在搬中间结果上)和[第三章](#三flashattention中间结果只活一个-tile)。
[^q1]: Llama-3-8B 每个 token 的 KV 是 128 KiB，上下文有 $$s$$ 个 token，每步就要读 $$128\ \text{KiB} \times s$$，4096 个是 512 MiB。每字节只算 $$g = 4$$ 次，远低于拐点 156，所以一步的时间下界就是（权重 + batch × $$s$$ × 128 KiB）除以带宽。batch × $$s$$ 超过约 11.4 万，读 KV 就比读权重还久。能做的只有两类：让字节变少（GQA、KV 量化，或者换成 MLA 这样的压缩结构），让带宽用满（切段）。分页只改地址，不改字节数。详见[第六章](#六prefill-与-decode同一个公式两种瓶颈)。
[^q2]: 把 KV 沿序列切成几段，每段交给一个 block，各自算出 $$(m, l, O)$$，再用一个小 kernel 合并。能这样做，是因为两份 $$(m, l, O)$$ 换到同一个最大值之后可以直接相加。vLLM 手写的 v2 每 512 个 token 一段；现役的 `triton_unified_attention` 最多切 16 段，由 `reduce_segments` 合并。batch 1、8 个 KV head 时是 128 个 block，够 108 个 SM 分。详见[第七章](#七decode-怎样读分页的-kv)。
