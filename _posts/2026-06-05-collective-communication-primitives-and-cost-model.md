---
layout: post
series: communication-and-interconnect
title: "通信与互联（01）：集合通信原语与代价模型——α-β 模型与 ring all-reduce"
subtitle: "Collective Communication Primitives and the Alpha-Beta Cost Model: Deriving Ring All-Reduce"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-06-05
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.16.0、NCCL 2.32.3 发布于本文日期之后。

总纲把这个系列要回答的问题定为一句话：一次 all_reduce 从调用到完成，数据在 PCIe、NVLink、InfiniBand 上是怎么流动的，为什么有时候是带宽的问题、有时候是延迟的问题。要回答它，先得有一把尺子。没有尺子，nccl-tests 打出来的 `busbw 23.1 GB/s` 只是一个数字，profiler 里 `ncclDevKernel_AllReduce` 的 145 µs 也只是一个数字，你不知道它们是好是坏、离上限多远、差的那部分该去哪一层找。

这一篇造这把尺子。它不碰任何硬件、不读 NCCL 的源码，只做三件事：把描述一条链路的 **α-β 模型**建立起来，把集合通信的**原语**定义清楚，再把 **ring**、**tree** 和 **recursive halving-doubling** 三种 all_reduce 算法在这个模型上推导出理论时间。推导的产物是几个公式和一个几十行的 Python 脚本，后面各篇的每一个实测数字都要拿来和它比。

尺子的刻度是两本账。**带宽的账**问：这次通信一共要在链路上搬多少字节，链路每秒能搬多少；**延迟的账**问：这次通信要分几步走，每一步有多少与字节数无关的固定开销。同一个 all_reduce，1 GB 的梯度几乎只有第一本账，64 KB 的 decode 张量几乎只有第二本账。分不清这两本账，就会在延迟主导的场景里升级网卡，在带宽主导的场景里合并小消息——两者都不会有任何效果。

本篇的核心问题就是把这两本账各算一遍：

> **8 张卡做一次 1 GB 的 all_reduce，链路单向 25 GB/s，ring 算法理论上要多久？[^q0] 改成 64 KB 呢？[^q1] 这两个数字为什么分别对带宽和延迟敏感？[^q2]**

回答它需要的全部材料是：ring all_reduce 走 $$2(n-1)$$ 步、每个 rank 收发 $$\frac{2(n-1)}{n}S$$ 字节，以及一个 α 的量级。有了这三样，答案是两行算术；没有它们，答案只能靠测。本篇的目标是让读者在没有机器的情况下也能写出这两行算术，并且知道实测值应该落在哪个范围、超出范围时该怀疑哪一层。

依照系列惯例，本篇的性能数字全部是**理论下界或典型量级**，不是实测。链路带宽用公开标称值（InfiniBand HDR 单向 25 GB/s、NDR 单向 50 GB/s；NVLink 与 PCIe 的数字由[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)展开），每步延迟 α 用数量级估计（InfiniBand 上一步 5–20 µs、NVLink 上几 µs），文中会反复标注"典型量级、非实测"。[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)会用 nccl-tests 把这些数字换成你手上机器的真实值。

## 一、总览：三个变量、两本账、一条曲线

从"谁在通信、通信多少"可以一路算到"理论上要多久"，再换算成 nccl-tests 打印的那两个带宽。本篇按这个顺序组织：先立起计时的尺子 α-β 模型（第二章），再定义要计时的对象——原语的语义与下界（第三章），并说明训练与推理各用到哪些原语、$$n$$ 和 $$S$$ 是多少（第四章）；然后用这把尺子量 all_reduce 的算法：步数随 $$n$$ 线性增长的 ring（第五章），步数随 $$\log_2 n$$ 增长的 tree 与 recursive halving-doubling（第六章）；接着把量出的时间换成 nccl-tests 的带宽口径（第七章），再把单层算法扩到节点内外两层（第八章），最后把真实的消息大小放到曲线上，看各落在哪一段（第九章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先立尺子、定对象，再量 ring、tree 与 halving-doubling，换成带宽口径，扩到两层，最后落到曲线上
flowchart TB
    subgraph G1["尺子与对象（第二到四章）"]
        direction TB
        C2["<b>α-β 模型（第二章）</b><br/>• 一条消息：T = α + S/β<br/>• 拐点 S* = αβ<br/>• 模型忽略了什么"]
        C3["<b>集合通信原语（第三章）</b><br/>• 八个原语的语义<br/>• 组合与对偶<br/>• 每个原语每 rank 至少搬多少字节"]
        C4["<b>训练与推理需要哪些原语（第四章）</b><br/>• 训练：五种并行的通信模式<br/>• 推理：两种几乎相反的模式<br/>• 只定三件事：谁发、多大、几个参与者"]
        C2 -->|"尺子有了，定义要计时的对象"| C3
        C3 -->|"哪些原语真会用到，n 和 S 多大"| C4
    end
    subgraph G2["用尺子量算法（第五、六章）"]
        direction TB
        C5["<b>ring all_reduce（第五章）</b><br/>• reduce_scatter + all_gather 逐步推导<br/>• 2(n−1) 步，每步 S/n 字节<br/>• 集体拐点 S* = nαβ"]
        C6["<b>tree 与 recursive halving-doubling（第六章）</b><br/>• 二叉树的延迟：2 log₂ n，切块流水<br/>• 两棵互补的树，把带宽补回来<br/>• halving-doubling：步数少、带宽也满<br/>• 三种算法对照"]
        C5 -->|"ring 的步数随 n 线性涨"| C6
    end
    C7["<b>algbw 与 busbw（第七章）</b><br/>• algbw = S / T<br/>• busbw = algbw × 原语系数<br/>• 只有 busbw 能与链路带宽比"]
    C8["<b>分层与多级算法（第八章）</b><br/>• 节点内与节点间：两个 α、两个 β<br/>• 两级 all_reduce 的代价<br/>• 分层的代价与前提"]
    C9["<b>把消息大小的谱放到曲线上（第九章）</b><br/>• 真实消息从几十 KB 到 GB，各在哪一段<br/>• 一次训练迭代的通信账<br/>• 从实测数字反推该查哪一层"]
    C4 -->|"用这把尺子量 all_reduce 的算法"| C5
    C6 -->|"量出的 T 换成 nccl-tests 的口径"| C7
    C7 -->|"单层算法扩到节点内外两层"| C8
    C8 -->|"真实的消息落在曲线哪一段"| C9
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef algo fill:#e3f2fd,stroke:#1565c0;
    classDef bw fill:#fff8e1,stroke:#f9a825;
    classDef tier fill:#f3e5f5,stroke:#7b1fa2;
    classDef spec fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3,C4 base;
    class C5,C6 algo;
    class C7 bw;
    class C8 tier;
    class C9 spec;
```

**说明**：

- **α-β 模型**：每一步付一次固定开销 $$\alpha$$，每个字节付 $$1/\beta$$；消息大小相对拐点 $$S^* = \alpha\beta$$ 的位置决定哪一项主导（[第二章](#二α-β-模型)）。
- **集合通信原语**：语义决定数据流向，组合与对偶让算法可以互相翻转；每个原语每 rank 至少要搬的字节数是带宽账的地板（[第三章](#三集合通信原语语义组合与下界)）。
- **训练与推理需要哪些原语**：五种并行与推理的两种模式各用哪个原语、多大、几个参与者，定下 $$n$$ 和 $$S$$（[第四章](#四训练与推理需要哪些原语)）。
- **ring all_reduce**：带宽账等于下界，延迟账随 $$n$$ 线性涨，核心问题的两个数字在这里算出（[第五章](#五ring-all_reduce-的推导)）。
- **tree 与 recursive halving-doubling**：步数降到 $$\log_2 n$$ 量级。tree 靠两棵互补的树把带宽补回来；halving-doubling 每步换一个对端，两本账都接近最优，代价在别处（[第六章](#六tree-与-recursive-halving-doubling对数步数的-all_reduce)）。
- **algbw 与 busbw**：algbw 是用户关心的数，busbw 乘回原语系数，是唯一能与链路带宽直接比的数（[第七章](#七algbw-与-busbw)）。
- **分层与多级算法**：节点内快、节点间慢，两级算法让两层各算一笔账（[第八章](#八分层与多级算法)）。
- **把消息大小的谱放到曲线上**：几十 KB、几十 MB、GB 三个量级各落在曲线哪一段，各自的对策不同（[第九章](#九把消息大小的谱放到曲线上)）。

### 1. 问题的形状

任何一次集合通信都可以用四个量描述：参与者数 $$n$$、数据量 $$S$$（字节）、每步固定开销 $$\alpha$$（秒）、链路带宽 $$\beta$$（字节/秒）。前两个由上层决定——多少张卡、多大的张量；后两个由硬件和软件栈决定——什么链路、什么协议、多少层软件参与一次握手。这一篇的任务是给出从这四个量到时间 $$T$$ 的函数：

![四个量：n、S 由上层决定，α、β 由底层决定。n、S 经算法变成“走几步、每步搬多少字节”，再和 α、β 一起代入 T = 步数 × α + 每 rank 搬运字节数 / β，前一项是延迟的账，后一项是带宽的账](/img/in-post/collective-communication-primitives-and-cost-model-four-quantities.svg)

算法是中间那一层：ring 把 all_reduce 变成 $$2(n-1)$$ 步、每步 $$S/n$$ 字节；tree 把它变成 $$2\log_2 n$$ 步、每步更大的块。同一个 $$(n, S, \alpha, \beta)$$，不同算法给出不同的 $$T$$，而且两本账上的优劣往往相反（第五、六章）。

### 2. 一条曲线

把 $$T$$ 换算成带宽（$$S/T$$ 的某个归一化，第七章讲 algbw 与 busbw 的区别）、以 $$S$$ 为横轴画出来，就是 nccl-tests 输出的那条曲线：

![busbw 随消息大小的曲线：延迟主导、拐点、平台。8 卡 IB ring all_reduce 的理论 busbw，双对数坐标，左端斜率 1 上升，拐点 S* = nαβ ≈ 2 MB，右端趋于 β = 25 GB/s](/img/in-post/collective-communication-primitives-and-cost-model-busbw-curve.svg)

图里的曲线按第五章的参数算（8 卡 IB ring，α = 10 µs、β = 25 GB/s），busbw = S / (nα + S/β)。

左端的斜坡是延迟主导：时间几乎不随 $$S$$ 变，所以带宽随 $$S$$ 线性增长；右端的平台是带宽主导：时间随 $$S$$ 线性增长，带宽饱和在链路速率乘以算法效率。拐点的位置由 $$\alpha$$、$$\beta$$、步数共同决定，对 8 卡 IB 上的 ring all_reduce 大约在 MB 量级（第五章算）。《通信调优与排障（上）》的[「读机器内的曲线」一章](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#三读机器内的曲线)会讲这条曲线的每种异常形状对应哪一层的问题，本篇先把它"应该长什么样"算出来。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | α-β 模型 | 一条消息的 T = α + S/β<br/>拐点 S* = αβ<br/>模型忽略了什么 |
| 三 | 集合通信原语 | 八个原语的语义、组合与对偶关系、每个原语每 rank 至少搬多少字节 |
| 四 | 训练与推理的通信模式 | DP / FSDP / TP / PP / MoE / 推理 TP / PD 分离各用哪个原语、多大、几个参与者 |
| 五 | ring `all_reduce` | `reduce_scatter` + `all_gather` 的完整推导、4 rank 逐步图、核心问题的两个数字 |
| 六 | tree 与 recursive halving-doubling | log n 的延迟、切块流水、单棵树的带宽为什么差、double binary tree、halving-doubling、三种算法对照 |
| 七 | algbw 与 busbw | nccl-tests 的两个带宽怎么算、各原语的系数、为什么只有 busbw 能和链路比 |
| 八 | 分层与多级算法 | 节点内快、节点间慢：两级 `all_reduce` 的代价、为什么平坦 ring 跨节点吃亏 |
| 九 | 消息大小的谱 | 几十 KB / 几十 MB / GB 三个量级各在曲线哪一段、各自的对策、一次训练迭代的通信账、从实测数字反推该查哪一层 |
| 十 | 小结 | 要点、推算链与七个量、公式速查、comm-probe 的 `cost_model.py` |
| 十一 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、α-β 模型

### 1. 一条消息：T = α + S/β

Hockney 在 1994 年给出的模型把一条点对点消息的传输时间写成两项之和：

$$
T(S) = \alpha + \frac{S}{\beta}
$$

$$\alpha$$（秒）是与消息大小无关的固定开销，$$\beta$$（字节/秒）是稳态下每秒能搬多少字节。这两个参数的物理含义在 GPU 通信里各自摊开是这样的：

**α 里面有什么**：

- kernel 启动、参数下发
- 两端的握手：接收方准备好了没有（flag / credit）
- 线缆与交换机上的传播时延（每跳几百 ns ~ µs）
- 跨机时 CPU proxy 线程发现请求、提交 RDMA 的响应时间
- 接收方轮询到完成标志的时间

**β 里面有什么**：

- 链路的物理速率（NVLink 一条链路、IB 一个端口）
- 链路的协议效率（PCIe 包头、IB 报文头、NCCL 协议的 flag 开销）
- 实际能同时用上几条链路（channel 数）
- 端到端最慢的一段（PCIe → NIC → 网络 → NIC → PCIe 的最小值）

把这两张清单放到一条跨节点消息的路径上：

![一条消息的 α 和 β 落在路径的哪里：α 的五项标在发生的位置，β 是各段单向带宽的最小值](/img/in-post/collective-communication-primitives-and-cost-model-alpha-beta-on-path.svg)

模型说的是：一条链路在 $$S \to 0$$ 时时间趋于 $$\alpha$$，在 $$S \to \infty$$ 时带宽趋于 $$\beta$$。它对单条消息是一个相当好的近似，实测的 $$T(S)$$ 曲线通常就是一条直线加一个截距。

**例子**：取 InfiniBand HDR 的典型量级：$$\alpha = 10$$ µs，$$\beta = 25$$ GB/s，也就是每微秒搬 25,000 字节。为了能手算，这里的 KB / MB 按 $$10^3$$ / $$10^6$$ 算：

| $$S$$ | $$S/\beta$$ | $$T = \alpha + S/\beta$$ | 延迟占比 |
|---:|---:|---:|---:|
| 0 | 0 | 10 µs | 100% |
| 25 KB | 1 µs | 11 µs | 91% |
| 250 KB | 10 µs | 20 µs | 50% |
| 2.5 MB | 100 µs | 110 µs | 9% |
| 25 MB | 1,000 µs | 1,010 µs | 1% |

Table: 一条 IB HDR 消息的两本账（α = 10 µs、β = 25 GB/s；典型量级、非实测）

$$S$$ 每大十倍，带宽项跟着大十倍，延迟项一动不动。表里第三行两项正好相等，那个 $$S$$ 就是下一节要定义的拐点。

### 2. 拐点 S* = αβ

两项相等时的消息大小叫拐点，记作 $$S^*$$：

$$
\alpha = \frac{S^*}{\beta} \quad\Longrightarrow\quad S^* = \alpha \beta
$$

小于 $$S^*$$ 的消息，时间的一半以上是 α；大于 $$S^*$$ 的消息，时间的一半以上是 $$S/\beta$$。这个数只依赖链路，与算法无关，是判断"这条链路上多大的消息才算大"的标尺。几种链路的典型量级（**数量级估计，非实测**；α 取的是一次 NCCL 步骤级的端到端固定开销，不是裸链路的传播时延）：

| 链路 | β（单向） | α（每步，典型量级） | S\* = αβ |
|---|---|---|---|
| NVLink（节点内，NVSwitch） | ~200 GB/s（**保守输入**，取 8 卡 ring 每 rank 的下限量级；标称 H100 单向 450 GB/s） | ~3 µs | ~600 KB |
| PCIe 4.0 x16 | 32 GB/s | ~5 µs | ~160 KB |
| InfiniBand HDR | 25 GB/s | 5 ~ 20 µs | 125 KB ~ 500 KB |
| InfiniBand NDR | 50 GB/s | 5 ~ 20 µs | 250 KB ~ 1 MB |

Table: 几种链路的 β、α 与拐点 S\*（量级估计）

这里的 α 是每一步（每一跳）的固定开销，不是整次集合通信的；NVLink 的 β 是刻意取低的保守值。后文的算例都用表里的数：IB 取 α = 10 µs、β = 25 GB/s，NVLink 取 α = 3 µs、β = 200 GB/s。

> [!NOTE] 这两个数和 NCCL 自己的估算怎样对上
> NCCL 按下面两组常数估算每种算法要多久。其中 LL、LL128、Simple 是它的三种传输协议，差别在接收方怎样知道数据到了（[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)讲）。
>
> - **α**：`src/tuning/cost_model.cc` 的 `hwLatencies` 按「硬件 × 算法 × 协议」给出每步的延迟。NVLink 上 ring 是 LL 0.6 µs、LL128 1.9 µs、Simple 3.4 µs；PCIe 上 ring Simple 5.7 µs；跨网卡时 ring 是 LL 2.7 µs、LL128 4.0 µs、Simple 14 µs。整次操作还要再加一个与步数无关的 `baseLatencies`（ring 的三种协议分别是 6.6 / 14.0 / 8.4 µs），包含 kernel 启动与一次性的准备。本篇写「IB 上一步 5–20 µs」，覆盖的是跨网卡三种协议再摊上这一项的范围；「NVLink 上一步 2–5 µs」对的是 Simple。
> - **β**：`src/graph/topo.h` 给出每条 NVLink 的可用带宽，A100 是 20.0 GB/s × 12 条 = 240 GB/s，H100 是 20.6 × 18 ≈ 371 GB/s。本篇取 200 GB/s，算出的时间偏长，结论偏保守。

**链路越快，拐点越大**。NDR 的 α 与 HDR 差不多（延迟主要来自软件与握手，不是线速），但 β 翻倍，所以同样一条 256 KB 的消息在 HDR 上是带宽主导、在 NDR 上接近拐点。换更快的网卡对小消息帮助不大，这就是原因。

### 3. 模型忽略了什么

α-β 模型没有算进去的：

- **多条链路并行**。一张 GPU 有 18 条 NVLink、一台机器有 8 张网卡；NCCL 用多个 channel 同时走多条路，等效 β 是它们之和。模型里的 β 应理解为"这次通信实际用上的总带宽"，而不是单条链路。
- **双向**。NVLink、PCIe、IB 都是全双工，一个 rank 同时发和收互不抢带宽。本篇所有 β 都指**单向**，ring 的每个 rank 同时在发和在收，所以只算一个方向即可。
- **拷贝与归约**。数据到达接收端后还要做归约、可能要在 buffer 之间拷贝；这些消耗 GPU 的访存带宽而不是链路带宽，在 NVLink 这种链路速度接近显存速度一个数量级以内的场合不能完全忽略。
- **拥塞与竞争**。多个流共享一条链路或一台交换机时 β 会下降、α 会抖动；all_to_all 和多任务共享网络时尤其明显。
- **同步**。集合通信要所有 rank 都到了才能开始，最慢的 rank 决定开始时间；模型里的 $$T$$ 是从"所有人都到了"起算的。straggler 问题不在模型里，但在 profiler 里非常常见。

这些都是模型与实测之间的差距来源，也就是"比一比"要解释的东西。

### 4. 集合通信在模型里

把 α-β 模型用到集合通信上只需要一步：算法决定这次通信分几步、每一步每个 rank 搬多少字节；每一步付一次 α，字节数除以 β 累加。写成通式：

$$
T_{\text{coll}} = (\text{步数}) \cdot \alpha + \frac{\text{每 rank 收发的字节数}}{\beta}
$$

这里隐含了一个假设：每一步所有 rank 同时在收发，链路是全双工的，所以时间由单个 rank 单方向的字节数决定。步数是延迟账，字节数是带宽账。第五、六章对每种算法数的就是这两个量。

## 三、集合通信原语：语义、组合与下界

### 1. 八个原语

集合通信（collective）是一组进程（rank）**同时参与**、语义上一次完成的数据交换。与点对点 send/recv 的区别在于：每个 rank 调用同一个函数，参数里没有"发给谁"，数据的流向由原语的定义决定。下面用 $$n = 4$$、每个 rank 持有一段数据的方式给出八个原语的语义。记 rank $$i$$ 的输入为 $$x_i$$。

> [!NOTE] Java 经验参照：CyclicBarrier 的参与方必须一致
> `new CyclicBarrier(8)` 要等 8 个线程都调用 `await()` 才放行：少一个，其余七个全部卡在那里——参与方有几个是建对象时定下的，调用处只管 `await()`，参数里没有"等谁"。集合通信是同一回事——communicator 里的 8 个 rank 必须都调用 `all_reduce`，而且多个集合操作在各 rank 上的调用顺序要一致，有一个 rank 漏调或两个 rank 把 `all_reduce` 和 `reduce_scatter` 的顺序对调，整个 communicator 就停住。对不上的地方有两处：barrier 只同步、不搬数据，而原语还规定了每个 rank 的输入和输出；barrier 的带超时版本 `await(timeout, unit)` 会抛 `TimeoutException`，集合通信的卡住要等 watchdog 或 NCCL 的超时才暴露出来（[《PyTorch 的通信栈》的「错误处理与超时」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#八错误处理与超时watchdog-与-abort-hook)）。

![八个原语：每个 rank 的 buffer 在调用前后的内容（n = 4）。颜色表示数据来自哪个 rank，灰色是 ⊕ 归约结果，[j] 是第 j 块；前三行左右两个原语互为对偶](/img/in-post/collective-communication-primitives-and-cost-model-eight-primitives.svg)

| 原语 | | r0 | r1 | r2 | r3 |
|---|---|---|---|---|---|
| broadcast（root = 0） | <span style="white-space:nowrap">输入</span> | x0 | - | - | - |
| ^^ | <span style="white-space:nowrap">输出</span> | x0 | x0 | x0 | x0 |
| reduce（root = 0） | <span style="white-space:nowrap">输入</span> | x0 | x1 | x2 | x3 |
| ^^ | <span style="white-space:nowrap">输出</span> | x0 ⊕ x1 ⊕ x2 ⊕ x3 | - | - | - |
| all_reduce | <span style="white-space:nowrap">输入</span> | x0 | x1 | x2 | x3 |
| ^^ | <span style="white-space:nowrap">输出</span> | x0 ⊕ x1 ⊕ x2 ⊕ x3 | x0 ⊕ x1 ⊕ x2 ⊕ x3 | x0 ⊕ x1 ⊕ x2 ⊕ x3 | x0 ⊕ x1 ⊕ x2 ⊕ x3 |
| all_gather | <span style="white-space:nowrap">输入</span> | x0 | x1 | x2 | x3 |
| ^^ | <span style="white-space:nowrap">输出</span> | [x0 x1 x2 x3] | [x0 x1 x2 x3] | [x0 x1 x2 x3] | [x0 x1 x2 x3] |
| reduce_scatter | <span style="white-space:nowrap">输入</span> | x0[0] x0[1] x0[2] x0[3] | x1[0] x1[1] x1[2] x1[3] | x2[0] x2[1] x2[2] x2[3] | x3[0] x3[1] x3[2] x3[3] |
| ^^ | <span style="white-space:nowrap">输出</span> | x0[0] ⊕ x1[0] ⊕ x2[0] ⊕ x3[0] | x0[1] ⊕ x1[1] ⊕ x2[1] ⊕ x3[1] | x0[2] ⊕ x1[2] ⊕ x2[2] ⊕ x3[2] | x0[3] ⊕ x1[3] ⊕ x2[3] ⊕ x3[3] |
| all_to_all | <span style="white-space:nowrap">输入</span> | x0[0] x0[1] x0[2] x0[3] | x1[0] x1[1] x1[2] x1[3] | x2[0] x2[1] x2[2] x2[3] | x3[0] x3[1] x3[2] x3[3] |
| ^^ | <span style="white-space:nowrap">输出</span> | x0[0] x1[0] x2[0] x3[0] | x0[1] x1[1] x2[1] x3[1] | x0[2] x1[2] x2[2] x3[2] | x0[3] x1[3] x2[3] x3[3] |
| scatter（root = 0） | <span style="white-space:nowrap">输入</span> | x[0] x[1] x[2] x[3] | - | - | - |
| ^^ | <span style="white-space:nowrap">输出</span> | x[0] | x[1] | x[2] | x[3] |
| gather（root = 0） | <span style="white-space:nowrap">输入</span> | x0 | x1 | x2 | x3 |
| ^^ | <span style="white-space:nowrap">输出</span> | [x0 x1 x2 x3] | - | - | - |

Table: 八个原语的语义（n = 4）

**说明**：

- ⊕ 是归约算子：两个张量对应位置的元素逐个运算，可以是 sum（默认）、max、min、prod 或 avg。以 sum 为例，x0 ⊕ x1 就是两个张量逐元素相加，结果的形状不变。
- 表里的 - 表示这个 rank 没有输入，或者不产生输出。
- reduce_scatter 和 all_to_all 的输入里，每个 $$x_i$$ 切成 4 块 $$x_i[0..3]$$。
- all_to_all：第 i 个 rank 的第 j 块发给第 j 个 rank，等于矩阵转置。
- send / recv：点对点，一个 rank 发、一个 rank 收，必须配对。

**S 指什么**：四类原语的口径不一样。

- broadcast、reduce、all_reduce：$$S$$ 是每个 rank 的 buffer 大小，也是最终结果的大小；
- all_gather：$$S$$ 指拼接后的总大小，每 rank 输入 $$S/n$$；
- reduce_scatter：$$S$$ 指输入总大小，每 rank 输出 $$S/n$$；
- all_to_all：$$S$$ 是每 rank 的输入总量，也等于输出总量。

这与 nccl-tests 打印的 `size` 列一致，[第七章](#1-两个定义与-nccl-tests-的源码)核对源码时会看到它是怎么算的。

**归约的顺序**：$$\oplus$$ 在浮点上不满足结合律，不同算法、不同 rank 数会给出比特级不同的结果，这是《通信调优与排障（下）》的[「结果不对」一章](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#七结果不对)要处理的"结果不稳定"一类问题的来源，此处只需记住 all_reduce 不保证各 rank 结果的比特一致性——NCCL 实际上保证了（所有 rank 收到同一份归约结果），但不同次运行、不同算法之间不保证。

### 2. 组合与对偶

八个原语之间有两组关系。第一组是**组合**：

- `all_reduce = reduce_scatter + all_gather`——ring all_reduce 的基础，第五章
- `all_reduce = reduce + broadcast`——tree all_reduce 的基础，第六章
- `all_gather = n 次 broadcast`（每次换一个 root）
- `reduce_scatter = reduce + scatter`
- `all_to_all = n 次 scatter`（每次换一个 root）

![五条组合等式：每条拆成两步，看每一步之后各 rank 的 buffer。第一条是 ring 的骨架，第二条是 tree 的骨架；n 次 broadcast / scatter 只画出第一次（root = r0）和最终结果](/img/in-post/collective-communication-primitives-and-cost-model-compositions.svg)

第一条等式里，reduce_scatter 之后每个 rank 持有结果的 $$1/n$$（且已经归约完），再 all_gather 把这 $$n$$ 段拼起来，每个 rank 就有了完整结果。两个子操作都是**带宽最优**的：每个 rank 只需收发 $$\frac{n-1}{n}S$$ 字节，而不需要任何 rank 接收全部 $$n$$ 份数据。

第二条给出另一种分解：先把所有数据归约到一个 root，再从 root 广播出去。它的步数可以做到 $$O(\log n)$$，但 root 要接收 $$n$$ 份数据，除非用树形流水化，否则带宽差。

第二组关系是**对偶**：把一个原语的数据流反过来、把"复制"换成"归约"，就得到另一个：

| 原语 | 对偶原语 | 数据流 |
|---|---|---|
| broadcast | reduce | 一对多复制 ⟷ 多对一归约 |
| scatter | gather | 一对多分发 ⟷ 多对一收集 |
| all_gather | reduce_scatter | 多对多复制 ⟷ 多对多归约 |

Table: 三组对偶原语

对偶的意义是实现上的：一个 all_gather 算法把箭头反过来、在接收端加一个 $$\oplus$$ 就是 reduce_scatter 算法，两者的步数和字节数完全一样。所以后面分析 ring 的 reduce_scatter 阶段时，all_gather 阶段的代价可以直接复用。

### 3. 每个原语至少要搬多少字节

完成一个原语，**每个 rank 至少要接收多少字节**，与用什么算法无关。它给出带宽账的下界，任何算法都不可能低于它。

- broadcast：每个非 root 的 rank 必须收到全部 $$S$$，下界 $$S$$；
- reduce：root 必须收到其他 $$n-1$$ 个 rank 的贡献。朴素做法 root 接收 $$(n-1)S$$；用树或链把归约分摊出去，每个 rank 接收 $$S$$ 即可（每个中间节点接收、归约、上传），下界 $$S$$；
- all_gather：每个 rank 已有 $$S/n$$，还缺 $$\frac{n-1}{n}S$$，下界 $$\frac{n-1}{n}S$$；
- reduce_scatter：每个 rank 最终持有 $$S/n$$ 的归约结果，这一段需要其他 $$n-1$$ 个 rank 各贡献 $$S/n$$，共 $$\frac{n-1}{n}S$$，且归约可以边收边做，下界 $$\frac{n-1}{n}S$$；
- all_reduce：可以证明（Patarasuk 与 Yuan 2009 年的结果）任何 all_reduce 算法每个 rank 至少收发 $$\frac{2(n-1)}{n}S$$——直觉上就是 reduce_scatter 与 all_gather 的下界相加，两者缺一不可；
- all_to_all：每个 rank 要发出 $$\frac{n-1}{n}S$$（留一块给自己）、接收同样多，下界 $$\frac{n-1}{n}S$$。

| 原语 | 每 rank 接收字节数下界 | 备注 |
|---|---|---|
| broadcast | S | 非 root 都要拿到全部 |
| reduce | S | 流水化后中间节点各收 S |
| all_reduce | 2(n-1)/n · S | → 2S（n 大时），reduce_scatter + all_gather |
| all_gather | (n-1)/n · S | → S |
| reduce_scatter | (n-1)/n · S | → S |
| all_to_all | (n-1)/n · S | → S；但是 n-1 个不同的目标 |

Table: 每个原语每 rank 接收字节数的下界

这张表就是第七章 busbw 系数的来源：nccl-tests 把测得的 $$S/T$$ 乘上这一列的系数，得到"链路实际承载的流量速率"，它才能和链路带宽比。

表里 all_to_all 的字节数下界与 all_gather 相同，但流量模式完全不同——all_gather 的每一块要发给所有人，可以走环流水化；all_to_all 的每一块只发给一个特定的人，$$n$$ 个 rank 之间是 $$n(n-1)$$ 条不同的流。这意味着它无法从"绕环一圈"里得到好处，而在跨节点时会同时压满所有链路，是 MoE 训练最难对付的通信模式。

![all_gather 与 all_to_all：字节数下界相同，流量模式不同。左：块沿环接力，4 条流；右：每两个 rank 之间一来一回，12 条流](/img/in-post/collective-communication-primitives-and-cost-model-all-gather-vs-all-to-all.svg)

## 四、训练与推理需要哪些原语

### 1. 训练：五种并行的通信模式

并行策略本身不在本系列范围内，这里只把每一种策略**产生的通信**当作输入记下来：用哪个原语、消息多大、几个参与者、在不在关键路径上。以一个 7B 参数、hidden 4096、32 层、bf16 的 dense 模型和一个 MoE 模型为例，数字取量级。

![五种并行策略的通信：传什么、怎么传。DP 各卡梯度 all_reduce 成同一份；FSDP 先 all_gather 拼出一层参数、反向后 reduce_scatter 梯度；TP 各卡的部分和 all_reduce 成完整激活；PP 相邻阶段 send / recv 激活与激活梯度；MoE / EP 两次 all_to_all 分发 token、收回结果](/img/in-post/collective-communication-primitives-and-cost-model-parallelism-primitives.svg)

| 策略 | 原语 | 每次消息大小（量级） | 参与者 n | 关键路径 |
|---|---|---|---|---|
| DP | all_reduce（梯度） | DDP 按 bucket 发，默认 25 MiB 一桶（`kDefaultBucketBytesCap`）<br/>整体梯度 7B × 2 B = 14 GB（fp32 28 GB） | DP 度：8 ~ 数千 | 反向中可重叠 |
| FSDP | all_gather（参数） | 一层参数：~200 M × 2 B ≈ 400 MB | 分片组：8 ~ 数百 | 前向/反向都在，可预取重叠 |
| ^^ | reduce_scatter（梯度） | ^^ | ^^ | 反向中重叠 |
| TP | all_reduce（激活） | tokens × hidden × 2 B：4096 tokens × 4096 × 2 B = 32 MB | TP 度：2 ~ 8 | 每层 2 次，几乎无法重叠 |
| PP | send / recv（激活） | micro-batch × seq × hidden × 2 B：1 × 4096 × 4096 × 2 B = 32 MB | 2（点对点） | 阶段之间，靠 1F1B 调度隐藏 |
| MoE / EP | all_to_all（token） | tokens × top-k × hidden × 2 B，分散到 n 个目标 | EP 度：8 ~ 64 | 每层 2 次（分发 + 收回） |

Table: 五种并行策略产生的通信：原语、消息大小、参与者、关键路径

**DP 的 all_reduce 是带宽账的典型**：25 MiB 的桶、总量十几 GB，反向传播一边算一边发，通信时间能否被计算掩盖取决于带宽而不是延迟。`kDefaultBucketBytesCap = 25 * 1024 * 1024` 定义在 PyTorch 的 `torch/csrc/distributed/c10d/reducer.hpp`（以 PyTorch 2.16.0 为准），第一个桶更小（`kDefaultFirstBucketBytes` 为 1 MiB），目的是让反向刚开始就有东西可发。

**TP 的 all_reduce 在关键路径上**。Megatron 风格的张量并行每一层有两次 all_reduce（attention 输出和 MLP 输出），下一步计算依赖它的结果，没有东西可以和它重叠。所以 TP 一般不出节点：8 卡 NVLink 上一次 32 MB 的 all_reduce 是几百 µs 量级，跨 IB 就是几 ms，乘以每层两次、几十层，差距直接体现在迭代时间上。

**FSDP 把 all_reduce 拆成了 reduce_scatter + all_gather**——正好是第三章的第一条组合等式。每个参数 all_gather 一次、梯度 reduce_scatter 一次，合起来是 $$\frac{2(n-1)}{n}S$$，与 DP 相同，只是两半分别放在前向和反向。PyTorch 2.16.0 的 FSDP2（`fully_shard`）默认比这多一次：`reshard_after_forward=True`，每层前向算完就把拼出来的参数释放掉，反向前再 all_gather 一遍，总量是 $$\frac{3(n-1)}{n}S$$。多出来的这一半换的是显存：不用把全部层的完整参数留到反向。

**MoE 的 all_to_all** 消息大小取决于路由结果，每次不一样，且 $$n(n-1)$$ 条流同时打满链路；它是目前训练里最考验网络的模式，后面几篇多处会回到它。

### 2. 推理：两种几乎相反的模式

推理侧的通信模式只有两种，但两者对通信层的要求几乎相反。

**TP all_reduce**。prefill 阶段与训练的 TP 一样是几十 MB 的激活；decode 阶段每一步只处理每个序列一个 token，消息是 batch × hidden × 2 B。batch 8、hidden 8192 是 128 KB；batch 32 是 512 KB。每层两次，一个 80 层的模型每生成一个 token 要做 160 次这样的 all_reduce。这是**延迟账的典型**：按第五章的模型，8 卡 NVLink 上 128 KB 的 ring all_reduce 时间 97% 是 α，带宽多少无关紧要。[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html)的 custom all-reduce 就是为这个区间设计的。

**PD 分离的 KV 传输**。prefill 实例算完一个请求的 KV cache 后要把它搬到 decode 实例。每个 token 每层的 KV 大小是 $$2 \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes}$$，乘以层数再乘以序列长度。以 80 层、8 个 KV head（GQA）、head_dim 128、bf16 为例：每 token $$2 \times 8 \times 128 \times 2 \times 80 = 327{,}680$$ 字节，即 320 KiB；一个 4096 token 的 prompt 是 1.34 GB。它是点对点的、目标动态、不需要归约、要与 decode 的计算完全解耦——这些特征让它更适合单边 RDMA（WRITE 或 READ）而不是集合通信（见《推理侧的通信》的[「要搬多少」一章](/inference-communication-kv-cache-transfer-across-machines.html#二要搬多少一个请求-125-gib)）。它是**带宽账的典型**：1.34 GB 在 50 GB/s 的 NDR 上是 27 ms，α 几乎可以忽略。

那 320 KB 是这样数出来的：

![一个 token 的 KV cache 有多大：80 层 × K、V × 8 head × 128 × 2 B = 320 KB](/img/in-post/collective-communication-primitives-and-cost-model-kv-per-token.svg)

## 五、ring all_reduce 的推导

### 1. 朴素做法为什么不行

最直接的 all_reduce：所有 rank 把 $$S$$ 发给 rank 0，rank 0 归约后广播回去。带宽账：rank 0 要接收 $$(n-1)S$$、再发出 $$(n-1)S$$，8 卡 1 GB 就是 7 GB 进、7 GB 出，全部压在一张卡的一条链路上，其他 7 张卡的链路几乎闲着。时间 $$\approx 2(n-1)S/\beta$$，随 $$n$$ 线性变差。延迟账倒是不错——2 步。

![朴素 all_reduce 与 ring 的每卡收发量：8 卡、1 GB。朴素做法 rank 0 收发各 7 GB，其余卡各 1 GB；ring 每卡收发各 1.75 GB](/img/in-post/collective-communication-primitives-and-cost-model-naive-vs-ring-load.svg)

ring 的思想是把 rank 0 的活分给所有人：数据切成 $$n$$ 块，每个 rank 负责归约其中一块，负责的那块归约完了再传给所有人。这样每一步所有 rank 的链路都在满负荷工作，没有人闲着。

### 2. reduce_scatter 阶段：4 个 rank 逐步看

把 rank 排成环，rank $$r$$ 只向 rank $$(r+1) \bmod n$$ 发送、只从 rank $$(r-1) \bmod n$$ 接收。每个 rank 的数据切成 $$n$$ 块，记 rank $$r$$ 的第 $$k$$ 块为 $$c_k^{(r)}$$。以 $$n = 4$$ 为例，初始状态：

| | 块 0 | 块 1 | 块 2 | 块 3 |
|---|---|---|---|---|
| rank 0 | $$c_0^{(0)}$$ | $$c_1^{(0)}$$ | $$c_2^{(0)}$$ | $$c_3^{(0)}$$ |
| rank 1 | $$c_0^{(1)}$$ | $$c_1^{(1)}$$ | $$c_2^{(1)}$$ | $$c_3^{(1)}$$ |
| rank 2 | $$c_0^{(2)}$$ | $$c_1^{(2)}$$ | $$c_2^{(2)}$$ | $$c_3^{(2)}$$ |
| rank 3 | $$c_0^{(3)}$$ | $$c_1^{(3)}$$ | $$c_2^{(3)}$$ | $$c_3^{(3)}$$ |

Table: ring reduce_scatter 初始状态：4 个 rank 各 4 块

规则：第 $$s$$ 步（$$s = 1, \dots, n-1$$）rank $$r$$ 把自己手上第 $$(r - s + 1) \bmod n$$ 块的**当前部分和**发给下游，同时从上游收到第 $$(r - s) \bmod n$$ 块的部分和，加到自己那块上。

用数字跟一遍块 0。让 rank $$r$$ 第 $$k$$ 块的初值是 $$4r + k + 1$$，块 0 在四个 rank 上就是 1、5、9、13，和是 28：

![ring 上的块 0：第 1 到 3 步 1 → 6 → 15 → 28，第 4 到 6 步把 28 传给其余 rank](/img/in-post/collective-communication-primitives-and-cost-model-ring-one-block.svg)

- 第 1 步，rank 0 把 1 发给 rank 1，rank 1 算出 1 + 5 = **6**；
- 第 2 步，rank 1 把 6 发给 rank 2，得 6 + 9 = **15**；
- 第 3 步，rank 2 把 15 发给 rank 3，得 15 + 13 = **28**，块 0 的归约完成；
- 第 4–6 步是下一节的 all_gather：28 原样传给 rank 0、1、2。

其余三块同时在做同样的事，只是起点错开一个 rank，所以每一步 4 条边都在用。4 块一起看：

{% include anim.html name="collective-communication-primitives-and-cost-model-ring-allreduce-steps" title="ring all_reduce 的逐步演示（缩小为 4 个 rank × 4 块、每块 1 个数）：reduce_scatter 3 步，all_gather 3 步" %}

动画用的是同一组初值，每一行只画这一步有变化的那一块。用 `{0,1}` 表示"已累加了 rank 0 和 rank 1 的贡献"，把第 3 步结束时 4 个 rank 手上全部 16 块的状态摊开看，能看出 ring 的流水线结构——每一列（同一块）在 4 个 rank 上恰好是 1、2、3、4 份贡献的"阶梯"，完整的那份落在对角线上：

![第 3 步结束时 16 块的完整状态：阶梯与对角线。底色越深累加的 rank 越多，✓ 为已含全部 4 个 rank 贡献的块](/img/in-post/collective-communication-primitives-and-cost-model-ring-reduce-scatter-state.svg)

- 每列：4 份部分和分别累加了 1/2/3/4 个 rank 的贡献
- 每行：只有对角线上的 ✓ 块进入 all_gather 阶段，其余 3 块是早已发出的旧部分和

$$n - 1 = 3$$ 步之后，每个 rank 手上恰好有一块是完整归约结果：rank $$r$$ 持有第 $$(r+1) \bmod n$$ 块。这就是 reduce_scatter 的语义（块的归属是轮转的，不影响后续）。每一步每个 rank 发出一块 $$S/n$$ 字节、收进一块 $$S/n$$ 字节，两个方向同时进行。代价：

$$
T_{\text{RS}} = (n-1)\,\alpha + (n-1)\cdot\frac{S/n}{\beta} = (n-1)\,\alpha + \frac{n-1}{n}\cdot\frac{S}{\beta}
$$

### 3. all_gather 阶段

接下来的 $$n-1$$ 步，每个 rank 把手上刚完成的那块沿环传下去，收到的完整块直接覆盖本地对应位置（不再归约），再把它继续传给下游，即上面动画的第 4–6 步。用 rank × 块 的网格看这三步，完整块（#）从 reduce_scatter 留下的对角线开始，每步沿环向下游多铺一格，直到铺满：

![rank × 块网格：完整块从对角线铺满。第 3、4、5、6 步后的状态，深绿为这一步新收到的块](/img/in-post/collective-communication-primitives-and-cost-model-ring-all-gather-grid.svg)

步数与字节数与 reduce_scatter 阶段完全相同（第三章说的对偶关系）：

$$
T_{\text{AG}} = (n-1)\,\alpha + \frac{n-1}{n}\cdot\frac{S}{\beta}
$$

### 4. 总代价与它的两个极限

两段相加：

$$
T_{\text{ring}} = 2(n-1)\,\alpha + \frac{2(n-1)}{n}\cdot\frac{S}{\beta}
$$

每个 rank 收发的字节数是 $$\frac{2(n-1)}{n}S$$——正是第三章给出的 all_reduce 下界，所以 ring 是带宽最优的。两个极限：

- **$$n \to \infty$$ 时带宽项 $$\to 2S/\beta$$**，与参与者数无关。1000 张卡和 8 张卡做同样大小的 all_reduce，带宽项几乎一样（$$\frac{2 \cdot 999}{1000} = 1.998$$ 对 $$\frac{2 \cdot 7}{8} = 1.75$$）。这是 ring 在大消息上无可替代的原因：加机器不会让每张卡的通信量变多。
- **延迟项 $$2(n-1)\alpha$$ 随 $$n$$ 线性增长**。8 张卡 14 步，1024 张卡 2046 步；α 取 10 µs 时分别是 140 µs 和 20 ms。这是 ring 在小消息、大规模上失败的原因：一个 64 KB 的消息在 1024 卡的环上要走 20 ms，比数据本身的传输时间大四个量级。

$$\frac{2(n-1)}{n}$$ 这个系数后面会反复出现：它是 busbw 的校正因子（第七章），也是 NCCL 调优模型里 ring 的步数系数（[「看一看：NCCL 的调优模型里就是这几个公式」一节](#7-看一看nccl-的调优模型里就是这几个公式)）。

### 5. 核心问题的两个数字

取 $$n = 8$$，$$\beta = 25$$ GB/s（HDR 单向标称，$$25 \times 10^9$$ B/s），$$\alpha = 10$$ µs（IB 上一步的典型量级，非实测）。

**S = 1 GB（$$10^9$$ 字节）**：

$$
\begin{aligned}
\text{延迟项} &= 2 \times 7 \times 10\ \mu\text{s} = 140\ \mu\text{s} \\
\text{带宽项} &= \frac{14}{8} \times \frac{10^9}{25 \times 10^9}\ \text{s} = 1.75 \times 40\ \text{ms} = 70\ \text{ms} \\
T_{\text{ring}} &\approx 70.14\ \text{ms}
\end{aligned}
$$

延迟项占 0.2%。α 就算估错 5 倍（50 µs）也只让总时间变化 1%。这个数字只对 β 敏感：换 NDR（50 GB/s）时间减半；链路只跑出 80% 带宽，时间长 25%。

**S = 64 KB（65,536 字节）**：

$$
\begin{aligned}
\text{延迟项} &= 140\ \mu\text{s} \\
\text{带宽项} &= 1.75 \times \frac{65536}{25 \times 10^9}\ \text{s} = 1.75 \times 2.62\ \mu\text{s} = 4.6\ \mu\text{s} \\
T_{\text{ring}} &\approx 145\ \mu\text{s}
\end{aligned}
$$

带宽项占 3%。这个数字只对 α 和步数敏感：

- 换 NDR 几乎没有变化（少 2.3 µs）；
- 把 α 从 10 µs 降到 5 µs，时间几乎减半；
- 把 8 卡改成 4 卡（6 步），时间从 145 µs 降到 63 µs。

两个数字对不同变量敏感的原因，就是 $$T_{\text{ring}}$$ 两项在 $$S$$ 上的不同阶：第一项是常数，第二项与 $$S$$ 成正比。$$S$$ 差 15,000 倍，两项的比例从 3% : 97% 翻到 97% : 3%。

顺便算出 algbw 与 busbw（定义见第七章）：1 GB 时 algbw $$= 10^9 / 0.07014 \approx 14.3$$ GB/s，busbw $$= 14.3 \times 1.75 \approx 24.9$$ GB/s，几乎就是链路的 25 GB/s；64 KB 时 algbw $$\approx 0.45$$ GB/s，busbw $$\approx 0.79$$ GB/s，只有链路的 3%。这两个 busbw 数字就是[「一条曲线」一节](#2-一条曲线)那条理论 busbw 曲线两端的值。

### 6. ring 的集体拐点：S* = nαβ

第二章的拐点 $$S^* = \alpha\beta$$ 是单条消息的。对整个 ring all_reduce，令两项相等：

$$
2(n-1)\,\alpha = \frac{2(n-1)}{n}\cdot\frac{S^*_{\text{ring}}}{\beta} \quad\Longrightarrow\quad S^*_{\text{ring}} = n\,\alpha\,\beta
$$

拐点随 $$n$$ 线性右移。8 卡 IB（α = 10 µs，β = 25 GB/s）的拐点是 $$8 \times 250\ \text{KB} = 2$$ MB；64 卡是 16 MB；1024 卡是 256 MB。也就是说在 1024 卡的平坦 ring 上，一个 25 MiB 的 DDP bucket 仍然是延迟主导的——这就是大规模训练要用 tree 或分层算法的原因，第六、八章讲。

把 $$T_{\text{ring}}(S)$$ 画在双对数坐标上，两项各自是一条直线（延迟项水平、带宽项斜率 1），曲线就是两条渐近线的"圆角拼接"，拐点是它们的交点：

![ring all_reduce 的 \\(T(S)\\) 双对数曲线：延迟项水平渐近线与带宽项斜线在 \\(S^*=n\alpha\beta\\) 处相交；n 变大整条曲线左端抬高、拐点右移，链路变快只压低右半段](/img/in-post/collective-communication-primitives-and-cost-model-alpha-beta-regimes.svg)

三条曲线的差别正是两本账的差别：n 从 8 到 64，左端平台抬高 9 倍（步数 ×9）、拐点从 2 MB 右移到 16 MB，而右端几乎不动（$$\frac{2(n-1)}{n}$$ 只从 1.75 到 1.97）；换成 NVLink，右半段整体下压 8 倍（β ×8），左端平台只降到 42 µs（α 从 10 µs 到 3 µs）——所以 64 KB 的消息在两种链路上都在平台段，链路带宽对它无关紧要。

反过来，从 nccl-tests 曲线上读出拐点位置，除以 $$n\beta$$，就反推出这台机器上一步的 α。

## 六、tree 与 recursive halving-doubling：对数步数的 all_reduce

### 1. 二叉树的延迟：2 log₂ n

ring 的延迟随 $$n$$ 线性增长，因为环上每一步只能把信息往前传一格。要在 $$O(\log n)$$ 步内让每个 rank 拿到所有人的贡献，需要每一步让"知道的人"翻倍——这就是树。用第三章的第二条组合等式：all_reduce = reduce + broadcast。reduce 阶段数据沿二叉树向根归约，broadcast 阶段结果从根向叶广播。以 $$n = 8$$、一棵深度为 3 的二叉树为例：

![NCCL 的二叉树形状：rank 0 为根，奇数 rank 全是叶子。r0 → r4 → r2、r6，r2 → r1、r3，r6 → r5、r7](/img/in-post/collective-communication-primitives-and-cost-model-nccl-btree.svg)

- reduce：叶 → 根，3 步；每个内部节点收两个孩子的数据、加上自己、发给父亲
- broadcast：根 → 叶，3 步；每个内部节点收父亲的结果、转发给两个孩子
- 这是 NCCL 实际使用的形状：rank 0 为根、只有一个孩子，其余节点按编号二进制里最低位 1 的位置决定层级；奇数 rank 全是叶子

步数 $$2\lceil\log_2 n\rceil$$：8 卡 6 步（对 14 步），1024 卡 20 步（对 2046 步）。1024 卡、α = 10 µs 时延迟项从 20 ms 降到 200 µs，差 100 倍。这是 tree 存在的全部理由。

{% include anim.html name="collective-communication-primitives-and-cost-model-btree-allreduce-steps" title="二叉树 all_reduce 的逐步演示（缩小为 8 个 rank、每个 rank 1 个数）：reduce 3 步，broadcast 3 步" %}

### 2. 切块流水：为什么带宽项不乘树的深度

数据从叶子到根要过 3 跳。如果每一跳都等上一跳把整份数据收齐再往上送，时间是 $$3(\alpha + S/\beta)$$，树越深带宽项越差。NCCL 的做法是把数据切成小块，收到一块就往上送一块：

![一条数据在树上逐跳上传：整段发 12 拍，切块流水 6 拍](/img/in-post/collective-communication-primitives-and-cost-model-tree-pipeline.svg)

图里取 r1 → r2 → r4 → r0 这条路，数据切成 4 块，一拍是一条链路搬一块的时间：

- **整段发**：每跳 4 拍，3 跳共 3 × 4 = 12 拍。
- **切块流水**：r1 → r2 送出块 0 之后，r2 → r4 从第 2 拍就开始送它，每一跳只比上一跳晚 1 拍，共 4 + (3 − 1) = 6 拍。

一般地，$$h$$ 跳、$$k$$ 块，每块 $$S/k$$ 字节，共 $$k + h - 1$$ 拍：

$$
T_{\text{pipeline}} \approx h\,\alpha + (k + h - 1)\cdot\frac{S/k}{\beta} \;\xrightarrow{\;k \gg h\;}\; h\,\alpha + \frac{S}{\beta}
$$

块切得够细时，跳数只留在延迟项里：第一块要付 $$h$$ 次 $$\alpha$$，后面的块紧跟着前一块走，不再各付一遍。所以下面算带宽账时，只数每条链路总共要搬多少字节，不用再乘树的深度。

### 3. 单棵二叉树的带宽账：为什么只有一半

延迟账赢了，看带宽账。reduce 阶段一个内部节点每处理一块要**从两个孩子各收一块**、发一块给父亲；整个阶段它的入向链路要承载 $$2S$$，出向 $$S$$。broadcast 阶段反过来：入向 $$S$$，出向 $$2S$$。叶子节点在 reduce 阶段只发不收（入向 0，出向 $$S$$），broadcast 阶段只收不发。

![单棵二叉树 reduce 阶段每个 rank 的入向与出向字节数：内部节点 r4、r2、r6 入向 2S，叶子入向 0](/img/in-post/collective-communication-primitives-and-cost-model-btree-link-load.svg)

时间由最忙的链路决定。reduce 阶段瓶颈是内部节点的入向 $$2S$$，broadcast 阶段是内部节点的出向 $$2S$$，两阶段相加：

$$
T_{\text{tree,naive}} \approx 2\lceil\log_2 n\rceil\,\alpha + \frac{4S}{\beta}
$$

对比 ring 的带宽项 $$\frac{2(n-1)}{n}\frac{S}{\beta} \approx 2S/\beta$$，朴素二叉树只有**一半**的带宽。原因是：树上一半的 rank 是叶子，它们在每个阶段只用了链路的一个方向；另一半是内部节点，它们的一个方向要扛两倍流量。链路是全双工的，但树的结构让每个方向都只有一半的节点在用。

这个 $$4S$$ 有一个前提：reduce 全部做完，broadcast 才开始。两段也可以重叠，根归约完一块就立刻往下广播这一块。NCCL 就是这样做的：`src/device/all_reduce.h` 的 `runTreeSplit` 把 kernel 的线程分成两组，一组做 reduce，一组做 broadcast，同时跑。重叠之后，内部节点的入向要同时扛两个孩子的 $$2S$$ 和父亲发下来的 $$S$$，共 $$3S$$，出向也是 $$3S$$。单棵树的带宽项从 $$4S/\beta$$ 降到 $$3S/\beta$$，仍然不如 ring 的 $$2S/\beta$$。

### 4. double binary tree：两棵互补的树

补救的办法是 2019 年 NCCL 2.4 引入的 double binary tree：建**两棵**树，第二棵的结构使得**第一棵里的叶子在第二棵里是内部节点、反之亦然**；数据切成两半，各走一棵树。

![double binary tree：两棵互补的树各处理一半数据。树 A 是 ncclGetBtree，树 B 是它的镜像（r → 7 − r），A 的内部节点在 B 里全是叶子，反之亦然](/img/in-post/collective-communication-primitives-and-cost-model-double-binary-tree.svg)

（$$n$$ 为偶数时 NCCL 的第二棵树是第一棵树的镜像，rank $$r$$ 换成 $$n-1-r$$；奇数时把 rank 编号平移一位；见 NCCL 2.32.3 `src/graph/trees.cc` 里的 `ncclGetBtree` 与 `ncclGetDtree`，由[《NCCL 架构（上）》的「图搜索：放得下几条 ring」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#五图搜索放得下几条-ring)展开。）

现在算每个 rank 的链路负载。对树 A 来说 rank 3 是叶子，reduce 阶段入向 0、出向 $$S/2$$；对树 B 它是内部节点，入向 $$2 \times S/2 = S$$、出向 $$S/2$$。两棵树同时进行，rank 3 在 reduce 阶段的入向总量是 $$S$$、出向 $$S$$。反过来 rank 2 在 A 里是内部节点、在 B 里是叶子，账目一样。broadcast 阶段对称，也是入向 $$S$$、出向 $$S$$。每个 rank 都如此（两个根只有一个孩子，负载更轻，不构成瓶颈）。把单棵树和两棵树的每个方向的负载并排列出来，就能看到"补回一半"是怎么发生的：

| 阶段 | 方向 | 单棵树：叶子 | 单棵树：内部节点 | 双树：任一 rank（一棵里是叶、另一棵里是内部） |
|---|---|---|---|---|
| reduce | 入向 | 0 | **2S** ← 瓶颈 | 0 + 2·(S/2) = S |
| ^^ | 出向 | S | S | S/2 + S/2 = S |
| broadcast | 入向 | S | S | S/2 + S/2 = S |
| ^^ | 出向 | 0 | **2S** ← 瓶颈 | 0 + 2·(S/2) = S |
| 合计（瓶颈方向） | | | 2S + 2S = **4S** | S + S = **2S** |

Table: 单棵树与双树下各 rank 的链路负载

单棵树里每个阶段都有一半 rank 的一个方向空着（叶子的入向、内部节点的出向），另一半 rank 的对应方向扛 $$2S$$；双树让每个 rank 在两棵树里各扮一个角色，每个方向的负载都被拉平到 $$S$$。于是：

$$
T_{\text{tree,double}} \approx 2\lceil\log_2 n\rceil\,\alpha + \frac{2S}{\beta}
$$

带宽项回到了 $$2S/\beta$$，与 ring 的极限相同。reduce 与 broadcast 重叠时也是这个数：每个方向在两段里各扛 $$S$$，合起来仍是 $$2S$$。两棵互补的树把每个 rank 两个方向的链路都用满了，代价是每个 rank 要同时维护两组连接、两条流水线。

### 5. recursive halving-doubling：每步换一个对端

ring 带宽最优但要 $$2(n-1)$$ 步，tree 步数少但要两棵树才能把带宽补回来。**recursive halving-doubling** 用另一种办法同时拿到两样：每一步与一个不同的 rank 成对交换，交换的数据量逐步减半，再逐步加倍。它和 ring 一样是 reduce_scatter + all_gather。以 $$n = 8$$ 为例，reduce_scatter 走 3 步：

![recursive halving-doubling 在 8 个 rank 上每一步与谁交换、交换多少](/img/in-post/collective-communication-primitives-and-cost-model-halving-doubling-peers.svg)

- 第 1 步，编号隔 4 的两个 rank 配对，各把数据的一半发给对方，收到后相加。此后 r0–r3 只负责前一半，r4–r7 只负责后一半。
- 第 2 步，隔 2 的配对，把剩下的一半再对半分，交换 $$S/4$$。
- 第 3 步，隔 1 的配对，交换 $$S/8$$。每个 rank 手上剩下 $$S/8$$，已经含全部 8 份贡献。

all_gather 把这三步倒过来走：交换 $$S/8$$、$$S/4$$、$$S/2$$，手上的完整数据每步翻一倍。

用 4 个 rank 和第五章那组初值看每一步之后手上有什么，灰格是已经交给对方、不再负责的块：

![recursive halving-doubling 每一步之后各 rank 手上的块：4 个 rank × 4 块，初值 4r + k + 1](/img/in-post/collective-communication-primitives-and-cost-model-halving-doubling-cells.svg)

跟着 r0 走：

1. 第 1 步与 r2 交换，把块 2、3 交出去，收到 r2 的块 0、1，得 1 + 9 = 10、2 + 10 = 12；
2. 第 2 步与 r1 交换，把块 1（12）交出去，收到 r1 的块 0（18），得 10 + 18 = **28**；
3. 第 3 步再与 r1 交换完整块，拿到 32；
4. 第 4 步再与 r2 交换，拿到 36、40。

第 2 步用的 18 已经是 r1 与 r3 的和 5 + 13，所以两步就收齐了 4 份贡献。ring 要 3 步，因为它每步只多收 1 份。

两本账：reduce_scatter 的字节数是 $$\frac{S}{2} + \frac{S}{4} + \dots + \frac{S}{n} = \frac{n-1}{n}S$$，all_gather 相同，步数各 $$\log_2 n$$：

$$
T_{\text{HD}} = 2\log_2 n\;\alpha + \frac{2(n-1)}{n}\cdot\frac{S}{\beta}
$$

延迟项与 tree 相同，带宽项与 ring 相同。MPI 实现很早就用它（算法见 [Thakur 等 2005 年的论文](https://doi.org/10.1177/1094342005051521)），[Gloo](https://github.com/pytorch/gloo/blob/main/docs/algorithms.md) 有 `allreduce_halving_doubling`，昇腾的 [HCCL](https://www.hiascend.com/document/detail/en/canncommercial/850/commlib/hcclug/hcclug_000114.html) 在服务器之间也支持它，称作 RHD。NCCL 2.32.3 的算法表里没有它：表里是 TREE、RING、两种 COLLNET、两种 NVLS 和 PAT。公式里看不出来的代价有三条：

- **对端每步都换**。ring 的每个 rank 只有一进一出两条固定连接，halving-doubling 要与 $$\log_2 n$$ 个 rank 各建一条，而每一步只用其中一条，其余的闲着。
- **要求任意两个 rank 之间都有满带宽**。第 1 步 8 个 rank 分成 4 对，同时在最远的距离上各搬 $$S/2$$。经过超额订阅的交换机，或多条流撞到同一条链路时，β 就达不到公式里的值；ring 只用相邻 rank 之间的链路。
- **$$n$$ 最好是 2 的幂**。否则要先把多出来的 rank 并到别人身上，做完再还回去，多出额外的步数和流量。

### 6. 三种算法对照

| | ring | double binary tree | recursive halving-doubling |
|---|---|---|---|
| 步数（延迟账） | $$2(n-1)$$ | $$2\lceil\log_2 n\rceil$$ | $$2\log_2 n$$（$$n$$ 是 2 的幂） |
| 每 rank 字节数（带宽账） | $$\frac{2(n-1)}{n}S$$<br/>n = 8：1.75 S<br/>n = 1024：1.998 S | 约 $$2S$$，与 n 无关 | $$\frac{2(n-1)}{n}S$$，与 ring 相同 |
| 带宽效率 | 最优（等于下界） | 比 ring 多搬 $$\frac{n}{n-1}$$ 倍<br/>NCCL 调优模型另乘 0.92 经验系数 | 最优（等于下界） |
| 每 rank 的连接 | 一进一出，固定 | 两棵树的父亲与孩子，固定 | $$\log_2 n$$ 个对端，每步换一个 |
| 对网络的要求 | 只要相邻 rank 之间跑满 | 树上的父子之间跑满 | 任意两个 rank 之间跑满 |
| 适合的区间 | 大消息、小规模、节点内 | 小消息、大规模、跨节点 | 规模大、网络无超额订阅、$$n$$ 是 2 的幂 |

Table: ring、double binary tree 与 recursive halving-doubling 的两本账对照

| n | S | ring | double binary tree | recursive halving-doubling |
|---|---|---|---|---|
| 8 | 1 GB | 140 µs + 70 ms ≈ 70.1 ms | 60 µs + 80 ms ≈ 80.1 ms | 60 µs + 70 ms ≈ 70.1 ms |
| ^^ | 64 KB | 140 µs + 4.6 µs ≈ 145 µs | 60 µs + 5.2 µs ≈ 65 µs | 60 µs + 4.6 µs ≈ 65 µs |
| 1024 | 1 GB | 20.5 ms + 80 ms ≈ 100 ms | 200 µs + 80 ms ≈ 80.2 ms | 200 µs + 80 ms ≈ 80.1 ms |
| ^^ | 64 KB | 20.5 ms + 5 µs ≈ 20.5 ms | 200 µs + 5 µs ≈ 205 µs | 200 µs + 5 µs ≈ 205 µs |

Table: 三种算法的算例（α = 10 µs，β = 25 GB/s；非实测）

把 ring 和 tree 的卡数 n 从 4 连续变到 1024，两种消息各画一对曲线，圆点是表里的数。halving-doubling 在 1 GB 时贴着两条曲线中较低的一条，在 64 KB 时与 tree 重合，没有另画：

![ring 与 double binary tree 的 T 随卡数 n 的变化：1 GB 时两者接近，n 约 64 起 tree 更快；64 KB 时 ring 随 n 线性增长](/img/in-post/collective-communication-primitives-and-cost-model-ring-vs-tree-by-n.svg)

tree 的曲线是台阶状的：步数 $$2\lceil\log_2 n\rceil$$ 只在 n 跨过 2 的幂时才加 2。

ring 与 tree 之间的结论：8 卡以内、消息大，ring 赢一点；规模一大或消息一小，tree 赢很多。ring 的唯一优势是带宽账上那个 $$\frac{n-1}{n}$$，$$n = 8$$ 时值 12.5%，$$n = 64$$ 时只剩 1.6%。所以实际系统里 tree 是跨节点的默认，ring 是节点内的默认——NCCL 的选择大致就是这样，只是它还有 NVLS、CollNet 等更多选项，见[《NCCL 架构（上）》的「候选：哪些算法和协议能用」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#八候选哪些算法和协议能用)。

### 7. 看一看：NCCL 的调优模型里就是这几个公式

NCCL 自己也用 ring 和 tree 的这几个公式。NCCL 2.32.3 的代价模型在 `src/tuning/` 目录里，每种算法一个文件，为每种（原语 × 算法 × 协议）估算时间时，步数正是这样定义的：

```cpp title='src/tuning 里的步数与 tree 的 0.92 系数'
// src/tuning/tuning_general.cc, ncclTuningGetNsteps（NCCL 2.32.3）
if (coll == ncclFuncAllReduce) {
  return 2 * (nRanks - 1);
} else if (coll == ncclFuncReduceScatter || coll == ncclFuncAllGather) {
  return nRanks - 1;
} else {
  return nRanks;
}

// src/tuning/tree.cc, ncclTuningTreeModelInit（NCCL 2.32.3，删节）
if (c == ncclFuncAllReduce) busBw = std::min(busBw * .92, comm->graphs[algo].nChannels * perChMaxTreeBw);
// ...
if (c == ncclFuncAllReduce) {
  comm->tuningContext.generalLatencies[c][algo][proto] +=
    2 * ((comm->nRanks / comm->nNodes - 1) * intraLat + log2i(comm->nNodes) * interLat);
}
```

ring all_reduce 走 $$2(n-1)$$ 步、reduce_scatter 与 all_gather 走 $$n-1$$ 步，与第五章一致；tree 的带宽乘 0.92 的经验系数，延迟按"节点内链 + 节点间树"算——后一条是第八章分层算法的内容。NCCL 用这套 α-β 模型给每个候选算法打分、选最快的那个，`NCCL_ALGO` / `NCCL_PROTO` 环境变量（在 `src/tuning/cost_model.cc` 与 `src/tuning/tuning.cc` 里以 `ncclGetEnv("NCCL_ALGO")` 读取）可以覆盖这个选择。[《NCCL 架构（上）》的「调优表：给每种组合填延迟和带宽」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#九调优表给每种组合填延迟和带宽)会把这张调优表整个读一遍。

## 七、algbw 与 busbw

### 1. 两个定义与 nccl-tests 的源码

nccl-tests 对每一个消息大小打印两个带宽。**algbw**（algorithm bandwidth）是最直接的定义：

$$
\text{algbw} = \frac{S}{T}
$$

"用户看到的带宽"——传了 $$S$$ 字节的数据、花了 $$T$$ 秒。**busbw**（bus bandwidth）把 algbw 乘上第三章那张表里的系数，换算成"每个 rank 的链路上实际流过的字节速率"。以 nccl-tests 2.22.0 的 `src/all_reduce.cu` 的 `AllReduceGetBw` 为准：

```cpp title='nccl-tests 的 AllReduceGetBw：algbw 与 busbw'
// nccl-tests src/all_reduce.cu
void AllReduceGetBw(size_t count, size_t typesize, double sec, double* algBw, double* busBw, int nranks) {
  double baseBw = (double)(count * typesize) / 1.0E9 / sec;

  *algBw = baseBw;
  double factor = ((double)(2*(nranks - 1)))/((double)nranks);
  *busBw = baseBw * factor;
}
```

`/ 1.0E9` 说明 nccl-tests 的 GB/s 是 $$10^9$$ 字节每秒，与网卡的 Gb/s 换算一致（HDR 200 Gb/s = 25 GB/s），与 GiB 无关；`factor` 就是 $$\frac{2(n-1)}{n}$$。

其他原语各在同名 `.cu` 文件的 `*GetBw` 函数里，写法一样，只有两处不同：

- **`factor`**：all_gather、reduce_scatter、all_to_all 是 $$\frac{n-1}{n}$$，broadcast 与 reduce 是 1。
- **`baseBw`**：all_gather、reduce_scatter、all_to_all 多乘一个 `nranks`。这里的 `count` 是每个 rank 的那一份（`AllGatherGetCollByteCount` 把 `sendcount` 设为 `count/nranks`），乘回 `nranks` 后 $$S$$ 是总量，与第三章的约定一致。

`nranks` 由 `common.cu` 的 `BenchTime` 传入，等于 `nProcs * nThreads * nGpus`，即 communicator 的总 rank 数。

### 2. 各原语的系数表

| 原语 | nccl-tests 里的 S | busbw / algbw | n=8 时 | n→∞ |
|---|---|---|---|---|
| all_reduce | 每 rank 的 buffer | 2(n-1)/n | 1.75 | 2 |
| all_gather | n 份拼接后的总量 | (n-1)/n | 0.875 | 1 |
| reduce_scatter | 输入总量（n × 每 rank 输出） | (n-1)/n | 0.875 | 1 |
| all_to_all | 每 rank 输入总量 | (n-1)/n | 0.875 | 1 |
| broadcast | buffer 大小 | 1 | 1 | 1 |
| reduce | buffer 大小 | 1 | 1 | 1 |

Table: 各原语的 busbw / algbw 系数表

系数就是第三章"每 rank 至少接收多少字节"那一列除以 $$S$$。它假设的是**带宽最优算法**下每个 rank 的链路流量；用其他算法（比如朴素树）实际流量会更多，但 busbw 仍按这个系数算——所以 busbw 是"等效 ring 流量"的口径，不是链路的实测流量。

### 3. 为什么只有 busbw 能与链路带宽比较

拿第五章的数字看。8 卡 1 GB 的 ring all_reduce 理论 70.14 ms，algbw = 14.3 GB/s。这个数字与 25 GB/s 的链路没有直接关系：把 8 卡换成 2 卡，同样的链路、同样跑满，$$T = 2 \times 1 \times 10\ \mu\text{s} + 1.0 \times 40\ \text{ms} \approx 40$$ ms，algbw 变成 25 GB/s；换成 64 卡，$$T = 126 \times 10\ \mu\text{s} + 1.97 \times 40\ \text{ms} \approx 80$$ ms，algbw 变成 12.5 GB/s。链路一直是那条链路、一直是满的，algbw 却随 $$n$$ 变。

busbw 把 $$\frac{2(n-1)}{n}$$ 乘回去：2 卡 25.0 GB/s，8 卡 24.9 GB/s，64 卡 24.6 GB/s——**只要链路跑满、延迟项可忽略，busbw 就等于链路单向带宽，与 n 无关**。把这几组数并排（S = 1 GB，β = 25 GB/s，α = 10 µs，ring，非实测）：

| n | 步数 × α | 每 rank 字节数 / β | T | algbw = S/T | 系数 2(n-1)/n | busbw |
|---|---|---|---|---|---|---|
| 2 | 20 µs | 1.00 × 40 ms | 40.0 ms | 25.0 GB/s | 1.00 | 25.0 GB/s |
| 8 | 140 µs | 1.75 × 40 ms | 70.1 ms | 14.3 GB/s | 1.75 | 24.9 GB/s |
| 64 | 1.26 ms | 1.97 × 40 ms | 80.0 ms | 12.5 GB/s | 1.97 | 24.6 GB/s |
| 1024 | 20.5 ms | 1.998 × 40 ms | 100.4 ms | 10.0 GB/s | 1.998 | 19.9 GB/s |

Table: 不同卡数下 all_reduce 的 algbw 与 busbw

![algbw 与 busbw 随卡数 n 的变化：链路一直跑满，algbw 从 25 降到 10 GB/s，busbw 贴着 25 GB/s](/img/in-post/collective-communication-primitives-and-cost-model-algbw-busbw-by-n.svg)

algbw 一列随 $$n$$ 从 25 掉到 10，busbw 一列在 25 附近不动。（1024 卡的 ring 会降到 19.9 GB/s，但那 20% 是 2046 步的 α 账，不是链路的账；换 tree 就回到 24.9。）这就是它能与硬件标称值直接比的原因：nccl-tests 的 busbw 平台是 23 GB/s、链路是 25 GB/s，你立刻知道链路效率 92%；如果平台是 12 GB/s，你知道差了一倍，该去查路径、GDR、channel 数（[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)）。

algbw 回答用户的问题："1 GB 梯度多久能同步完"——它就是 $$S/T$$，与你关心的张量直接相关。busbw 回答工程师的问题："链路跑满了没有"。看曲线时看 busbw，算迭代时间时用 algbw。

在节点内用 NVSwitch 的 NVLS 或跨节点用 SHARP 时，归约在交换机里完成，每个 rank 实际只需发一份、收一份（$$\approx S$$ 而不是 $$2S$$），此时按 $$\frac{2(n-1)}{n}$$ 算出来的 busbw 会**超过**链路单向带宽。这不是测错，是 busbw 的 ring 等效口径在非 ring 算法下的表现。《NCCL 架构》讲 NVLS 时会回到这一点；第八章的两级算法算例里也会看到同样的现象。

### 4. 测一测、比一比：从曲线上能读出什么

把本篇的模型和 nccl-tests 的曲线对起来，有四个可以直接读出的量。[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)会展开工具用法，这里给出读法：

![从 nccl-tests 的 busbw 曲线上读出四个量：① 右端平台、② 半高处的拐点、③ 左端的斜线、④ 不同卡数的平台是否重合](/img/in-post/collective-communication-primitives-and-cost-model-busbw-curve-readings.svg)

- **右端平台高度 vs β**：平台是 busbw 的饱和值，理论上等于链路单向带宽乘以协议效率。8 卡 HDR 上应在 22–24 GB/s（"通常能达到"，非实测）。这个上界来自 RDMA 层：裸 `ib_write_bw` 的大消息带宽是端口速率的 92–97%，HDR 上 23–24.5 GB/s（见《硬件互联》的「网卡与网络」一节；厂商验收线也在这个水平，AMD Instinct 对 400G 口的单向合格线是 390 Gbps，即 97.5%），NCCL 的 busbw 再扣掉协议 flag 与 channel 调度，落在它下沿一点。平台远低于 22 GB/s，是路径或配置问题，不是算法问题。
- **左端平台 vs 步数 × α**：最小消息的时间 $$T_{\min} \approx (\text{步数}) \times \alpha$$。8 卡 ring 在 IB 上若 $$T_{\min} = 140$$ µs，则 α ≈ 10 µs；若是 400 µs，α ≈ 30 µs，该查跨 NUMA、proxy 线程、协议选择。
- **拐点位置 vs nαβ**：曲线达到平台一半高度的 $$S$$ 大约是 $$n\alpha\beta$$。已知 $$n$$ 和 β，反推 α；与左端平台反推的 α 对不上，说明中间段有额外开销（比如算法切换点选得不好）。
- **不同 n 的曲线平台是否重合**：按 busbw 画，2 卡与 8 卡的平台应该基本重合；不重合说明拓扑上某些 rank 之间的路径比其他 rank 差（比如跨了 PCIe switch 或 NUMA）。

这四条是本篇给《通信调优与排障（上）》"比一比"的检查项，它们不需要机器，只需要模型。

## 八、分层与多级算法

### 1. 两个 β、两个 α

到目前为止的模型假设所有链路一样。真实的集群不是：节点内 8 张卡通过 NVSwitch 互联，每张卡单向几百 GB/s、一步几 µs；节点之间每张卡一张 400 Gb/s 网卡，单向 50 GB/s、一步十几 µs。按标称值算，两者带宽差 7–9 倍（H100 NVLink 单向 450 GB/s 对网卡 50 GB/s 是 9 倍；用 NCCL 自己的可用估算 371 GB/s 算是 7.4 倍），延迟差约 4 倍（NCCL 调优表里 NET 档 Ring Simple 14 µs 对 NVLink 档 3.4 µs）。这里比的是每张卡对每张卡。

一个跨 4 个节点、32 张卡的平坦 ring 会怎样？环上 32 条边中有 4 条跨节点（每个节点进一条、出一条），28 条在节点内。ring 的每一步所有 rank 同时收发，一步的时间由**最慢的那条边**决定；带宽项是 $$\frac{2(n-1)}{n}\frac{S}{\beta_{\min}}$$，$$\beta_{\min}$$ 是节点间链路。更糟的是每个节点只有一条出边跨节点，8 张网卡只用了 1 张——除非 NCCL 建多条环让不同的环从不同网卡出去（它确实这么做，这就是 channel，见[《NCCL 架构（上）》的「channel：一条 ring 变成一条 channel」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#六channel一条-ring-变成一条-channel)）。

![32 卡平坦 ring 跨 4 个节点：28 条边走 NVLink，4 条跨节点的边经网卡，每个节点只有 N7 在发、N0 在收](/img/in-post/collective-communication-primitives-and-cost-model-flat-ring-across-nodes.svg)

分层的思路是让数据在快的链路上多走、在慢的链路上少走。

### 2. 两级 all_reduce 的代价

$$N$$ 个节点、每节点 $$p$$ 张卡（$$n = Np$$）。节点内参数 $$(\alpha_i, \beta_i)$$，节点间 $$(\alpha_e, \beta_e)$$。三步：

- **第 1 步**：节点内 reduce_scatter；p 个 rank 的 ring，S 字节；→ 每张卡持有 S/p 的节点内归约结果
- **第 2 步**：节点间 all_reduce；每张卡与其他节点上同一位置的卡组成一个 N-rank 的环，走自己的网卡；→ p 个并行的 N-rank ring，各 S/p 字节
- **第 3 步**：节点内 all_gather；p 个 rank 的 ring，S 字节；→ 每张卡拿到完整结果

把 $$N = 4$$ 个节点、每节点 $$p = 8$$ 张卡排成 4 × 8 的网格（行 = 节点，列 = 卡在节点内的位置），三步分别是"横着走"和"竖着走"：

![两级 all_reduce 的三步：节点内 ring、节点间 ring、节点内 ring。上：第 1、3 步每个节点内 8 张卡一个 8-rank ring（NVLink，S 字节）；下：第 2 步每一列 4 张卡一个 4-rank ring（各搬 S/8，走各自的网卡），8 条 ring 同时进行](/img/in-post/collective-communication-primitives-and-cost-model-two-level-all-reduce.svg)

第 1 步之后第 $$j$$ 列的卡持有的是本节点第 $$j$$ 块（$$S/p$$）的节点内归约结果，所以第 2 步只需要**同一列**的 4 张卡之间做 all_reduce；4 个节点各 8 张网卡，每张网卡恰好服务一列。

把规模缩到 2 个节点、每节点 2 张卡，用第五章那组初值看数据怎样变：

![两级 all_reduce 每一步之后各 rank 手上的块：2 个节点 × 2 张卡，初值 4r + k + 1](/img/in-post/collective-communication-primitives-and-cost-model-two-level-cells.svg)

- 第 1 步后，r0 手上是节点 0 的块 0、1 之和 1 + 5 = 6、2 + 6 = 8，r2 手上是节点 1 的同一对块 22、24；
- 第 2 步，r0 只需要和 r2 交换：6 + 22 = **28**，8 + 24 = **32**。r1 与 r3 同时用另一对网卡做块 2、3；
- 第 3 步在节点内把两半拼齐。跨节点的链路上，每张网卡只搬了一半数据。

代价：

$$
T_{\text{2-level}} = \underbrace{2\left[(p-1)\,\alpha_i + \frac{p-1}{p}\frac{S}{\beta_i}\right]}_{\text{节点内两段}} + \underbrace{2(N-1)\,\alpha_e + \frac{2(N-1)}{N}\cdot\frac{S/p}{\beta_e}}_{\text{节点间}}
$$

关键在节点间那一项的分子：$$S/p$$ 而不是 $$S$$。节点间要搬的总字节数没有少（$$p$$ 张卡各搬 $$S/p$$），但被摊到了 $$p$$ 张网卡上，每张网卡只需承载 $$1/p$$。

**例子**：$$N = 4$$，$$p = 8$$，$$S = 1$$ GB，$$\beta_e = 25$$ GB/s，$$\alpha_e = 10$$ µs，$$\beta_i = 200$$ GB/s（**保守输入**，取 8 卡 ring 每 rank 在 NVSwitch 上的下限量级，非实测；NCCL 自己的可用估算是 A100 约 240、H100 约 371 GB/s，多 channel 下更高，所以下面算出的节点内那一段是上界），$$\alpha_i = 3$$ µs：

| 段 | 延迟项 | 带宽项 | 小计 |
|---|---:|---:|---:|
| 两级：节点内 reduce_scatter | 7 × 3 µs = 21 µs | 7/8 × 1 GB / 200 GB/s = 4.4 ms | 4.4 ms |
| 两级：节点间 all_reduce | 6 × 10 µs = 60 µs | 6/4 × 125 MB / 25 GB/s = 7.5 ms | 7.5 ms |
| 两级：节点内 all_gather | 7 × 3 µs = 21 µs | 7/8 × 1 GB / 200 GB/s = 4.4 ms | 4.4 ms |
| 两级合计 | 0.1 ms | 16.3 ms | **16.4 ms** |
| 平坦 ring（32 rank，每步受节点间链路限制，每节点一张网卡承载全部跨节点流量） | 62 × 10 µs = 0.6 ms | 62/32 × 1 GB / 25 GB/s = 77.5 ms | **78 ms** |

Table: 两级与平坦 ring 的代价对比：16 ms 对 78 ms（N = 4、p = 8、S = 1 GB；非实测）

差 4.8 倍。差距的来源就是 $$S/p$$：节点间那一段从 77.5 ms 降到 7.5 ms，代价是节点内多走两段共 8.8 ms。当 $$\beta_i \gg \beta_e$$ 时这笔交换永远划算。

第七章说过 busbw 在非 ring 算法下会超过链路带宽，这里就是一个例子：两级算法的 algbw $$= 1\ \text{GB} / 16.4\ \text{ms} \approx 61$$ GB/s，busbw $$= 61 \times \frac{62}{32} \approx 118$$ GB/s，远超网卡的 25 GB/s——因为大部分字节走的是 NVLink。

### 3. 延迟账上的分层

分层对延迟账同样有效，且更明显。上面的两级算法步数是 $$2(p-1) + 2(N-1) = 14 + 6 = 20$$，平坦 ring 是 62；如果节点间用 tree，步数是 $$2(p-1) + 2\log_2 N = 14 + 4 = 18$$。更重要的是哪些步付小 α、哪些步付大 α：

![两级 ring 与平坦 ring 的延迟项：32 卡、4 个节点，每一格是一步](/img/in-post/collective-communication-primitives-and-cost-model-two-level-latency.svg)

- **两级**：14 步付 $$\alpha_i = 3$$ µs，6 步付 $$\alpha_e = 10$$ µs，合计 102 µs。
- **平坦 ring**：每一步都有 4 条边跨节点、28 条边在节点内。最坏的估法是每一步都等最慢的那条边，62 步全按 $$\alpha_e$$ 算，合计 620 µs。这是上界：一块数据自己走的 62 跳里只有约 8 跳跨节点，NCCL 的调优模型就按这个混合来算。

第六章第 7 节引用的 NCCL tree 延迟公式 $$2\,[(p-1)\,\alpha_i + \log_2 N \cdot \alpha_e]$$ 正是这个结构：节点内一条链（$$p - 1$$ 步）、节点间一棵树（$$\log_2 N$$ 步），reduce 与 broadcast 各一遍。NCCL 的 tree 算法本身就是分层的。

### 4. 分层的代价与前提

分层不是免费的，上面那笔账有三个前提：

1. **"同一位置的卡"之间有独立的网卡**，即每 GPU 一张 NIC。这就是《硬件互联》的[「集群级拓扑：fat-tree 与 rail-optimized」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#十集群级拓扑fat-tree-与-rail-optimized)讲的 rail-optimized 设计的原因。
2. **节点内的链路确实比节点间快得多**。PCIe 机器上 $$\beta_i$$ 可能只有 $$\beta_e$$ 的一两倍，分层的收益就小。
3. **$$p$$ 张网卡能同时跑满**。NIC 与 GPU 的 PCIe 亲和不对时跑不满，见《硬件互联》的[「NUMA 与亲和」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#九numa-与亲和)与[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)。

另外，节点内两段各自要付 $$(p-1)\alpha_i$$，小消息时这一项不可忽略：64 KB 的 all_reduce 在两级算法下是 $$14 \times 3 + 6 \times 10 = 102$$ µs，仍是纯延迟主导，分层帮不了它——它需要的是更少的步数（tree）、更低的 α（协议、custom kernel）或者干脆不做这么小的通信（合并）。

## 九、把消息大小的谱放到曲线上

### 1. 三个量级、三种账

把第四章的所有消息放到一条对数轴上：

![训练与推理的消息大小放到一条对数轴上：decode TP all_reduce 128–512 KB，DDP bucket 25 MiB，TP/PP 激活 32 MB，FSDP 一层 400 MB，KV cache 1.3 GB，全部梯度 14 GB；下方是 8 卡 IB ring 的延迟主导、拐点区、带宽主导三段](/img/in-post/collective-communication-primitives-and-cost-model-message-size-spectrum.svg)

三段按延迟占比划分：超过 80% 算延迟主导，低于 20% 算带宽主导，中间是拐点区。8 卡 IB ring 的拐点 $$S^* \approx 2$$ MB，两个分界就是 $$S^*/4 \approx 512$$ KB 和 $$4S^* \approx 8$$ MB。NVLink 上拐点右移到约 5 MB。

逐个算出时间和延迟占比。以 8 卡为单位，两种链路（IB HDR：α = 10 µs、β = 25 GB/s；NVLink：α = 3 µs、β = 200 GB/s；均为典型量级、非实测），ring all_reduce：

| 消息 | 场景 | IB HDR 8 卡 T | IB 延迟占比 | NVLink 8 卡 T | NVLink 延迟占比 |
|---|---|---|---|---|---|
| 64 KB | decode TP，batch 4 | 145 µs | 97% | 43 µs | 99% |
| 128 KB | decode TP，batch 8 | 149 µs | 94% | 43 µs | 97% |
| 512 KB | decode TP，batch 32 | 177 µs | 79% | 47 µs | 90% |
| 2 MB | ring 拐点（IB） | 287 µs | 49% | 60 µs | 70% |
| 25 MiB | DDP 一个 bucket | 1.98 ms | 7% | 271 µs | 15% |
| 32 MB | prefill / 训练 TP 激活 | 2.5 ms | 6% | 336 µs | 13% |
| <span style="white-space:nowrap">400 MB</span> | FSDP 一层 all_gather（用 (n-1)/n 系数） | 14 ms | 0.5% | 1.8 ms | 1.2% |
| 1 GB | 大梯度 / KV cache 量级 | 70 ms | 0.2% | 8.8 ms | 0.5% |

Table: 64 KB 到 1 GB：IB 与 NVLink 8 卡的时间与延迟占比

**说明**：

- **几十到几百 KB（decode TP）**：IB 上 79%–97%、NVLink 上 90% 以上的时间是延迟。换更快的链路几乎无效；有效的是减少步数（tree、one-shot 的 custom all-reduce）、降低每步的 α（LL 协议、绕开 kernel 启动与 proxy）、或减少通信次数。《推理侧的通信》里的 custom all-reduce 把 8 卡 128 KB 从 NCCL 的约 17 µs 降到约 10 µs（按 NCCL 调优常数推算，见[「custom all-reduce」一章](/inference-communication-small-all-reduce-bypassing-nccl.html#三custom-all-reduce直接读对端显存)），省的全是 α。
- **几 MB 到几十 MB（DDP bucket、TP/PP 激活）**：IB 上处于拐点附近到带宽主导之间，两本账都要看；NVLink 上已经是带宽主导。DDP 把桶设成 25 MiB 而不是 1 MB，就是为了把梯度同步从拐点左边推到右边——8 卡 IB 上 25 个 1 MiB 的消息要 $$25 \times (140 + 73)\ \mu\text{s} \approx 5.3$$ ms，一个 25 MiB 的消息只要 1.98 ms。
- **几百 MB 到 GB（FSDP 大层、KV cache、整体梯度）**：纯带宽主导。看的是链路速率、算法效率、能否用上所有网卡、GDR 是否生效、能否与计算重叠。α 估错一个量级对结果没有影响。

### 2. 一次训练迭代的通信账

**例子**：7B dense 模型、bf16 梯度 14 GB、64 卡 DDP（8 节点 × 8 卡）、每卡一张 NDR 网卡（50 GB/s 单向）、两级 ring：

| 段 | 算式 | 时间 |
|---|---|---:|
| 节点间 | 每张卡承载 14 GB / 8 = 1.75 GB，$$N = 8$$ 的 ring：2×7/8 × 1.75 GB / 50 GB/s | 61 ms |
| 节点内两段 | 各 7/8 × 14 GB / 200 GB/s = 61 ms，与节点间同量级 | 122 ms |
| 延迟 | 14 × 3 µs + 14 × 10 µs | 0.2 ms，可忽略 |
| 合计 | | **≈ 183 ms** |

Table: 7B 模型 64 卡 DDP 一次梯度 all_reduce 的账（8 节点 × 8 卡，节点间 NDR 50 GB/s、节点内 200 GB/s；非实测）

节点内的两段各要在 NVLink 上搬 $$\frac{7}{8} \times 14$$ GB，与节点间的时间相当。真实的 NCCL 用多 channel 让节点内多条 ring 并行，实际 $$\beta_i$$ 能用到更高（H100 NVSwitch 上 all_reduce 的 busbw 通常能到 300–400 GB/s 量级，非实测），节点内的份额会缩小；但"节点内不是免费的"这一点在 FSDP 这种通信量不比 DP 少、又不能完全重叠的场合会体现出来。反向传播如果是 500 ms，183 ms 的通信能否藏进去，取决于[《PyTorch 的通信栈》的「async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)讲的重叠机制。

### 3. 比一比：从一个实测数字反推该查哪一层

拿到实测数字后，先用下一章的 `cost_model.py` 输入 $$n$$、$$S$$、链路标称 β、量级 α，得到理论时间与 busbw，再按延迟占比分三路查：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从一个实测数字反推该查哪一层：先算理论值，按延迟占比分三个区间，各区间查不同的东西
flowchart TB
  M["<b>实测：n、S、T</b><br/>• cost_model.py 算 T_model 与 busbw<br/>• 延迟占比 = 步数 × α ÷ T_model"]
  Q{"延迟占比？"}
  B["<b>带宽主导（低于 20%）</b><br/>• busbw 实测 ÷ 标称 ≥ 80%：正常<br/>• 50–80%：查协议效率与 channel 数<br/>• 低于 50%：查路径、GDR、走没走 IB"]
  K["<b>拐点区（20%～80%）</b><br/>• 两本账都算<br/>• 先确认 β 正常，再看 α"]
  L["<b>延迟主导（高于 80%）</b><br/>• T ÷ 步数 反推每步 α<br/>• IB 5–20 µs、NVLink 2–5 µs 算正常<br/>• 偏高：查协议、跨 NUMA、proxy、框架同步"]
  M --> Q
  Q -- "低于 20%" --> B
  Q -- "20%～80%" --> K
  Q -- "高于 80%" --> L
```

**说明**：

- **带宽主导**：比 busbw。低于标称的一半，多半是路径不对：走了 PCIe 而非 NVLink、走了 Socket 而非 IB，或 GDR 没有生效。路径怎样查见[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)与[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)。
- **延迟主导**：比每步的 α。协议选择见[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)，框架侧的同步见[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)。
- **拐点区**：先查 β，因为 β 的问题更容易定位。
- **模型不适用的情形**：all_to_all（流量模式不同）、有 straggler（所有 rank 等最慢的）、通信与计算重叠时被抢了 SM。这些在 profiler 里表现为通信时间远大于模型值，且方差大。

逐项怎样测、怎样排，见[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)。

## 十、本文小结

### 1. 要点回顾

- **模型**：一条消息 $$T = \alpha + S/\beta$$，拐点 $$S^* = \alpha\beta$$。链路越快拐点越大，换快网卡对小消息无效。
- **原语**：每个 rank 至少要接收的字节数由原语决定，与算法无关，它就是 busbw 的系数。`all_reduce = reduce_scatter + all_gather` 是 ring 与 halving-doubling 的骨架，`all_reduce = reduce + broadcast` 是 tree 的骨架。
- **ring**：带宽项与 $$n$$ 几乎无关，延迟项随 $$n$$ 线性增长，所以大消息最优，小消息、大规模时最差。核心问题的 1 GB 约 70 ms，只对 β 敏感；64 KB 约 145 µs，只对 α 与步数敏感。
- **tree 与 halving-doubling**：步数都是 $$2\log_2 n$$。单棵树的带宽比 ring 差，两棵互补的树把它补回 $$2S/\beta$$；halving-doubling 两本账都接近最优，代价是对端每步都换、要求任意两点满带宽。
- **algbw 与 busbw**：algbw 回答「这个张量多久同步完」；busbw 在链路跑满时等于链路单向带宽，是唯一能与硬件标称值直接比的数。NVLS、两级算法下它可以超过链路带宽。
- **分层**：节点间每张网卡只搬 $$S/p$$，4 节点 32 卡的算例快 4.8 倍。NCCL 的 tree 本身就是「节点内链 + 节点间树」。
- **消息大小**：decode 的 TP all_reduce（几十到几百 KB）是纯延迟，要减步数、降 α 或合并；DDP 的桶、TP 激活（几十 MB）两本账都要算；FSDP 大层与 KV cache（几百 MB 以上）是纯带宽，看链路、多网卡和重叠。

### 2. 推算链与七个量

把全文的量连起来，每个方框是一个要定下来的量，箭头是谁决定谁：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：从并行策略到理论时间的推算链：原语的下界、算法的步数与字节数、α-β 代入、algbw 与 busbw 的换算
flowchart TB
    W["<b>并行策略产生的通信</b><br/>• DP 的梯度桶、TP 的激活、MoE 的 token、decode 的小张量<br/>• 定下参与者数 n 与数据量 S（第四章）"]
    P["<b>原语：语义与下界</b><br/>• 八个原语、三组对偶、两条组合等式<br/>• 每 rank 至少要收多少字节（第三章）"]
    A["<b>算法：走几步、每步搬多少</b><br/>• ring：2(n−1) 步，每步 S/n 字节（第五章）<br/>• double binary tree：2⌈log₂ n⌉ 步（第六章）<br/>• halving-doubling：2 log₂ n 步（第六章）<br/>• 两级：节点内与节点间分开算（第八章）"]
    HW["<b>硬件与软件栈：α 和 β</b><br/>• α：握手、kernel 启动、proxy 响应、传播时延<br/>• β：链路单向速率 × 协议效率 × 用上几条（第二章）"]
    M["<b>α-β 模型：两项相加</b><br/>• 延迟的账 = 步数 × α<br/>• 带宽的账 = 每 rank 字节数 / β（第二章）"]
    BW["<b>换算成带宽</b><br/>• algbw = S / T：用户关心的数<br/>• busbw = algbw × 原语系数：能与链路比的数（第七章）"]
    D["<b>落到曲线上的哪一段</b><br/>• 拐点把消息分成延迟主导、拐点区、带宽主导<br/>• 三段的对策完全不同（第九章）"]
    W -->|"n、S"| A
    P -->|"下界与 busbw 系数"| A
    A -->|"步数、每 rank 字节数"| M
    HW -->|"α、β"| M
    M -->|"T"| BW
    M -->|"延迟占比"| D
    BW -->|"busbw 的平台与左端"| D
```

| 量 | 由谁决定 | 什么时候定下来 | 想改它要动哪一层 | 本文位置 |
|---|---|---|---|---|
| $$n$$（参与者数） | 并行切分的度：DP / TP / EP 的度、节点数 | 建 communicator 时，一次作业内不变 | 改并行配置<br/>或改成分层算法，把一个大 $$n$$ 拆成节点内 $$p$$ 与节点间 $$N$$ | [第四章](#1-训练五种并行的通信模式)、[第八章](#八分层与多级算法) |
| $$S$$（数据量） | 张量大小 × dtype；DDP 是桶上限 | 每次调用时，一次迭代内可以各不相同 | 合并小消息、调桶大小、换低精度 | [第四章](#四训练与推理需要哪些原语)、[第九章](#九把消息大小的谱放到曲线上) |
| $$\alpha$$（每步固定开销） | 软件栈为主：kernel 启动、握手、proxy 响应，加上线缆与交换机的传播时延 | 链路与协议选定后，每一步付一次 | 换协议与实现（少一次握手、少一层软件）<br/>或换更短的路径 | [「一条消息」一节](#1-一条消息t--α--sβ) |
| $$\beta$$（有效带宽） | 链路单向速率 × 协议效率 × 实际用上的链路数 | 机器选型与路径确定后 | 换链路、开 GDR、多 channel / 多网卡 | [「模型忽略了什么」一节](#3-模型忽略了什么) |
| 步数 | 算法 | 选定算法时 | ring 换 tree 或 halving-doubling（$$2(n-1)$$ 变 $$2\lceil\log_2 n\rceil$$）、分层 | [第五章](#4-总代价与它的两个极限)、[第六章](#1-二叉树的延迟2-log-n) |
| 每 rank 收发字节数 | 原语的下界 × 算法效率 | 选定算法时 | ring 已经等于下界，再降只能减 $$S$$ | [第三章](#3-每个原语至少要搬多少字节)、[第五章](#4-总代价与它的两个极限) |
| busbw 系数 | 只看原语和 $$n$$，与算法无关 | 原语确定时 | 不可调——它是口径，不是性能 | [第七章](#2-各原语的系数表) |

Table: 一次集合通信里的七个量：由谁决定、什么时候定下来、想改它要动哪一层

### 3. 公式速查

| | 公式 | 说明 |
|---|---|---|
| 单条消息 | T = α + S/β | 拐点 S\* = αβ |
| 集合通信通式 | T = 步数 × α + 每 rank 字节数 / β | β 为单向；全双工下收发不互抢 |

Table: α-β 模型

| 算法 | 步数（延迟账） | 每 rank 字节数（带宽账） | 拐点 |
|---|---|---|---|
| ring all_reduce | 2(n-1) | 2(n-1)/n · S → 2S | S\* = nαβ |
| ring all_gather | n-1 | (n-1)/n · S → S | ^^ |
| ring reduce_scatter | n-1 | (n-1)/n · S → S | ^^ |
| 单棵二叉树 all_reduce | 2⌈log₂n⌉ | 4S（reduce 与 broadcast 先后做）<br/>3S（两段重叠） | |
| double binary tree | 2⌈log₂n⌉ | 2S | |
| recursive halving-doubling | 2 log₂n | 2(n-1)/n · S | S\* = n log₂n · αβ / (n-1) |
| 两级 ring（N 节点 × p） | 2(p-1) 内 + 2(N-1) 外 | 2(p-1)/p · S / β<sub>i</sub> + 2(N-1)/N · (S/p) / β<sub>e</sub> | |
| 朴素 reduce + bcast | 2 | (n-1)S 进 + (n-1)S 出（root） | |

Table: 各算法的步数、字节数与拐点

| | 定义 |
|---|---|
| algbw | S / T |
| busbw | all_reduce：algbw × 2(n-1)/n<br/>all_gather / reduce_scatter / all_to_all：algbw × (n-1)/n<br/>broadcast / reduce：algbw × 1 |
| S 的口径 | all_gather 为拼接后总量<br/>reduce_scatter 为输入总量<br/>其余为每 rank buffer |

Table: nccl-tests 的两个带宽（GB/s = 10⁹ B/s）

| | 典型值 |
|---|---|
| β | IB HDR 25 GB/s · IB NDR 50 GB/s · PCIe 4.0 x16 32 GB/s · NVLink 8 卡 ring 每 rank ~200 GB/s（保守输入，NCCL 可用估算 A100 约 240、H100 约 371 GB/s） |
| α | 每步：IB 上 5–20 µs · NVLink 上 2–5 µs（Simple 档）；整次操作另加基础项，Ring 的 LL / LL128 / Simple 为 6.6 / 14.0 / 8.4 µs |
| 8 卡 | IB ring 拐点 ~2 MB · NVLink ring 拐点 ~5 MB |
| 从曲线反推 | α ≈ T<sub>min</sub> / 步数<br/>β ≈ busbw 平台 / 协议效率<br/>α ≈ 拐点 S / (nβ) |

Table: 典型量级（非实测；单向）

| S | T | algbw / busbw | 结论 |
|---|---|---|---|
| 1 GB | 140 µs + 70 ms ≈ 70.1 ms | algbw 14.3 · busbw 24.9 GB/s | 带宽主导，对 β 敏感 |
| 64 KB | 140 µs + 4.6 µs ≈ 145 µs | algbw 0.45 · busbw 0.79 GB/s | 延迟主导，对 α 与步数敏感 |

Table: 核心问题（n=8，β=25 GB/s，α=10 µs）

### 4. comm-probe 本篇增量：cost_model.py

comm-probe 的第一个工具是本篇公式的可执行版本。输入 $$n$$、$$S$$、α、β 与算法，输出理论时间、延迟占比、algbw 与 busbw。它不联网、不需要 GPU，后面各篇的每一个实测数字都拿它做参照。

<details markdown="1"><summary>cost_model.py 全文与逐项说明</summary>

```python title='cost_model.py 全文'
#!/usr/bin/env python3
"""comm-probe / cost_model.py -- alpha-beta cost model for collectives.

T = steps * alpha + bytes_per_rank / beta
algbw = S / T ; busbw = algbw * factor(coll, n)   (factor follows nccl-tests src/*.cu)
"""
import argparse, math

UNITS = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30}

def parse_size(s):
    s = s.strip().lower().rstrip("b")
    for u, mult in UNITS.items():
        if s.endswith(u):
            return int(float(s[:-1]) * mult)
    return int(float(s))

def busbw_factor(coll, n):
    if coll == "all_reduce":
        return 2 * (n - 1) / n
    if coll in ("all_gather", "reduce_scatter", "all_to_all"):
        return (n - 1) / n
    return 1.0                                  # broadcast / reduce

def ring(coll, n, S, alpha, beta):
    """returns (latency_part, bandwidth_part) for a ring on one link of bandwidth beta."""
    if coll == "all_reduce":
        steps, nbytes = 2 * (n - 1), 2 * (n - 1) / n * S
    elif coll in ("all_gather", "reduce_scatter", "all_to_all"):
        steps, nbytes = n - 1, (n - 1) / n * S
    else:                                       # broadcast / reduce: pipelined chain
        steps, nbytes = n - 1, S
    return steps * alpha, nbytes / beta

def tree(coll, n, S, alpha, beta):
    """double binary tree all_reduce: 2*ceil(log2 n) steps, 2S per rank."""
    if coll != "all_reduce":
        raise SystemExit("tree model implemented for all_reduce only")
    return 2 * math.ceil(math.log2(n)) * alpha, 2 * S / beta

def halving_doubling(coll, n, S, alpha, beta):
    """recursive halving-doubling all_reduce: 2*log2 n steps, ring's byte count; n must be 2^k."""
    if coll != "all_reduce" or n & (n - 1):
        raise SystemExit("hd model: all_reduce only, n must be a power of two")
    return 2 * int(math.log2(n)) * alpha, 2 * (n - 1) / n * S / beta

def ring_allreduce_time(n, S, alpha_us, beta_gbps):
    """importable helper for later tools (nccl_log_reader.py, plot_sweep.py): returns T in us."""
    lat, bw = ring("all_reduce", n, S, alpha_us * 1e-6, beta_gbps * 1e9)
    return (lat + bw) * 1e6

def two_level(coll, n, S, alpha, beta, ppn, alpha_i, beta_i):
    """intra reduce_scatter -> inter ring all_reduce on S/ppn -> intra all_gather."""
    if coll != "all_reduce":
        raise SystemExit("2level model implemented for all_reduce only")
    l1, b1 = ring("reduce_scatter", ppn, S, alpha_i, beta_i)       # == all_gather cost
    l2, b2 = ring("all_reduce", n // ppn, S / ppn, alpha, beta)
    return 2 * l1 + l2, 2 * b1 + b2

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, required=True, help="number of ranks")
    p.add_argument("--size", required=True, help="S, e.g. 64K, 25M, 1G (total bytes)")
    p.add_argument("--alpha", type=float, default=10.0, help="per-step latency, us")
    p.add_argument("--beta", type=float, default=25.0, help="link bandwidth, GB/s (1e9 B/s)")
    p.add_argument("--algo", choices=["ring", "tree", "hd", "2level"], default="ring")
    p.add_argument("--coll", default="all_reduce",
                   choices=["all_reduce", "all_gather", "reduce_scatter",
                            "all_to_all", "broadcast", "reduce"])
    p.add_argument("--ppn", type=int, default=8, help="ranks per node (2level)")
    p.add_argument("--alpha-intra", type=float, default=3.0, help="intra-node alpha, us")
    p.add_argument("--beta-intra", type=float, default=200.0, help="intra-node beta, GB/s")
    a = p.parse_args()

    S, alpha, beta = parse_size(a.size), a.alpha * 1e-6, a.beta * 1e9
    if a.algo == "ring":
        lat, bw = ring(a.coll, a.n, S, alpha, beta)
    elif a.algo == "tree":
        lat, bw = tree(a.coll, a.n, S, alpha, beta)
    elif a.algo == "hd":
        lat, bw = halving_doubling(a.coll, a.n, S, alpha, beta)
    else:
        lat, bw = two_level(a.coll, a.n, S, alpha, beta, a.ppn,
                            a.alpha_intra * 1e-6, a.beta_intra * 1e9)
    T = lat + bw
    algbw = S / T / 1e9
    busbw = algbw * busbw_factor(a.coll, a.n)
    print(f"{a.coll:14s} {a.algo:6s} n={a.n:<4d} S={a.size:>5s}  T={T*1e6:11.1f} us  "
          f"lat={100*lat/T:5.1f}%  algbw={algbw:7.2f}  busbw={busbw:7.2f} GB/s")

if __name__ == "__main__":
    main()
```

**说明**：

- `parse_size` 里 `1G` 是 $$2^{30}$$ 字节，与 nccl-tests `-b`/`-e` 参数的口径一致，所以下面表里 1G 的时间是 75.3 ms 而不是正文用 $$10^9$$ 算的 70 ms；
- β 的单位是 $$10^9$$ B/s，与 nccl-tests 和网卡的口径一致；
- `ring` 函数对 broadcast / reduce 用的是流水化链（$$n-1$$ 步、每 rank $$S$$ 字节），与 NCCL 的 ring broadcast 一致；
- `tree` 只实现了 double binary tree 的 all_reduce，`halving_doubling` 要求 $$n$$ 是 2 的幂；
- `two_level` 假设每张卡有自己的节点间链路。

</details>

一组示例运行（默认 α = 10 µs、β = 25 GB/s；`2level` 默认节点内 α = 3 µs、β = 200 GB/s）：

```text title='cost_model.py 的输出：各算法在几个消息大小下的账'
$ for s in 64K 2M 25M 1G; do ./cost_model.py --n 8 --size $s; done
all_reduce     ring   n=8    S=  64K  T=      144.6 us  lat= 96.8%  algbw=   0.45  busbw=   0.79 GB/s
all_reduce     ring   n=8    S=   2M  T=      286.8 us  lat= 48.8%  algbw=   7.31  busbw=  12.80 GB/s
all_reduce     ring   n=8    S=  25M  T=     1975.0 us  lat=  7.1%  algbw=  13.27  busbw=  23.23 GB/s
all_reduce     ring   n=8    S=   1G  T=    75301.9 us  lat=  0.2%  algbw=  14.26  busbw=  24.95 GB/s

$ ./cost_model.py --n 8 --size 64K --algo tree
all_reduce     tree   n=8    S=  64K  T=       65.2 us  lat= 92.0%  algbw=   1.00  busbw=   1.76 GB/s
$ ./cost_model.py --n 8 --size 64K --algo hd;  ./cost_model.py --n 8 --size 1G --algo hd
all_reduce     hd     n=8    S=  64K  T=       64.6 us  lat= 92.9%  algbw=   1.01  busbw=   1.78 GB/s
all_reduce     hd     n=8    S=   1G  T=    75221.9 us  lat=  0.1%  algbw=  14.27  busbw=  24.98 GB/s
$ ./cost_model.py --n 1024 --size 64K;  ./cost_model.py --n 1024 --size 64K --algo tree
all_reduce     ring   n=1024 S=  64K  T=    20465.2 us  lat=100.0%  algbw=   0.00  busbw=   0.01 GB/s
all_reduce     tree   n=1024 S=  64K  T=      205.2 us  lat= 97.4%  algbw=   0.32  busbw=   0.64 GB/s

$ ./cost_model.py --n 32 --size 1G;  ./cost_model.py --n 32 --size 1G --algo 2level
all_reduce     ring   n=32   S=   1G  T=    83835.0 us  lat=  0.7%  algbw=  12.81  busbw=  24.82 GB/s
all_reduce     2level n=32   S=   1G  T=    17550.3 us  lat=  0.6%  algbw=  61.18  busbw= 118.54 GB/s

$ ./cost_model.py --n 8 --size 128K --alpha 3 --beta 200          # NVLink 上的 decode TP all_reduce
all_reduce     ring   n=8    S= 128K  T=       43.1 us  lat= 97.3%  algbw=   3.04  busbw=   5.32 GB/s
$ ./cost_model.py --n 8 --size 1G --coll all_gather
all_gather     ring   n=8    S=   1G  T=    37651.0 us  lat=  0.2%  algbw=  28.52  busbw=  24.95 GB/s
```

**说明**：

- 第一组是第五章的核心问题与第九章的谱（2 MB 处延迟占比 48.8%，正是拐点）；
- 第二组是第六章对照表里的数：halving-doubling 在 64 KB 时与 tree 一样快，在 1 GB 时与 ring 一样快；
- 第三组是第八章两级算法的 4.8 倍与 busbw 超过链路的现象；
- 最后两行分别是《推理侧的通信》要处理的 decode 场景，以及 all_gather 的 busbw 与 all_reduce 一样落在链路带宽上、algbw 却不同。

后面几篇对这个脚本的使用方式是：《硬件互联》的[「测一测：每段链路的实际带宽」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#五测一测每段链路的实际带宽)用 `nvbandwidth` 与 `ib_write_bw` 测出你机器上真实的 β，《通信调优与排障（上）》用 nccl-tests 最小消息的时间反推 α，把默认值换掉；然后每一条实测曲线都与它输出的理论值比，差距就是那一篇要解释的东西。

### 5. 本篇涉及的源码与工具位置

| 路径 | 内容 |
|---|---|
| nccl-tests `src/all_reduce.cu` | `AllReduceGetBw`：algbw = S/T，busbw 系数 $$2(n-1)/n$$；`AllReduceGetCollByteCount` |
| nccl-tests `src/all_gather.cu`、`src/reduce_scatter.cu`、`src/alltoall.cu` | `AllGatherGetBw`、`ReduceScatterGetBw`、`AlltoAllGetBw`：baseBw 乘 `nranks` 得总量，系数 $$(n-1)/n$$ |
| nccl-tests `src/broadcast.cu`、`src/reduce.cu` | `BroadcastGetBw`、`ReduceGetBw`：系数 1 |
| nccl-tests `src/common.cu` | `BenchTime` 计时后调用 `collTest->getBw(...)`；`nranks = nProcs * nThreads * nGpus` |
| NCCL 2.32.3 `src/tuning/` | `ncclTuningGetNsteps`、`ncclTuningTreeModelInit`：ring 步数 $$2(n-1)$$ / $$n-1$$，tree 带宽 ×0.92，tree 延迟 $$2[(p-1)\alpha_i + \log_2 N\,\alpha_e]$$；读取 `NCCL_ALGO` / `NCCL_PROTO` |
| NCCL 2.32.3 `src/graph/trees.cc` | `ncclGetBtree`、`ncclGetDtree`：单棵与 double binary tree 的构造 |
| PyTorch `torch/csrc/distributed/c10d/reducer.hpp` | `kDefaultBucketBytesCap = 25 MiB`、`kDefaultFirstBucketBytes = 1 MiB`（DDP bucket 默认值） |
| comm-probe `cost_model.py` | 本篇增量，见下 |

Table: 本篇涉及的源码与工具位置

模型里的 α 和 β 目前都是量级估计。[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)给它们填上真实的数字：一台 8 卡服务器内部有哪些链路、每条多快、GPU 到 GPU 和 GPU 到网卡的路径怎么选，以及为什么两张看起来一样的卡之间的带宽可以差一个量级。

> **`nvidia-smi topo -m` 里 GPU0 到 GPU1 是 `NV12`、到 NIC0 是 `PIX`、到 NIC4 是 `SYS`。这三个词各自意味着什么带宽和什么路径？为什么 NCCL 会为 GPU0 选 NIC0 而不是 NIC4？**

## 十一、自测

1. all_reduce、all_gather、reduce_scatter、broadcast 每个 rank 至少要接收多少字节（总数据 $$S$$、$$n$$ 个 rank）？这一列在 nccl-tests 里对应什么？

   <details markdown="1"><summary>答案</summary>

   all_reduce $$\frac{2(n-1)}{n}S$$；all_gather 与 reduce_scatter $$\frac{n-1}{n}S$$；broadcast $$S$$。就是 busbw = algbw × 系数里的系数——让不同原语、不同 $$n$$ 的结果都能与链路单向带宽直接比。

   </details>

2. 单条链路 $$\alpha = 5$$ µs、$$\beta = 50$$ GB/s，一条消息多大时延迟与带宽各占一半？换成 $$\beta = 100$$ GB/s 呢？这说明什么？

   <details markdown="1"><summary>答案</summary>

   $$S^* = \alpha\beta = 250$$ KB；换快链路后 500 KB——链路越快拐点越大，更多消息落到延迟主导区，换快网卡对小消息无效。

   </details>

3. ring、double binary tree、recursive halving-doubling 在 8 卡上各走几步？每个 rank 各搬多少字节？32 节点（256 卡）呢？

   <details markdown="1"><summary>答案</summary>

   8 卡：ring $$2(n-1) = 14$$ 步、$$1.75S$$；double binary tree $$2\lceil\log_2 8\rceil = 6$$ 步、约 $$2S$$；halving-doubling 6 步、$$1.75S$$。256 卡：ring 510 步，另外两种都是 16 步，延迟项差约 32 倍；三者的字节数都接近 $$2S$$。

   </details>

4. 4 节点各 8 卡、每节点 8 张网卡做 all_reduce，分层算法怎么走？节点间流量每张网卡是平坦 ring 的几分之一？

   <details markdown="1"><summary>答案</summary>

   节点内 reduce_scatter（NVLink）→ 每张卡拿自己那 1/8 与其他节点同号卡做节点间 all_reduce（$$S/8$$，8 张网卡并行）→ 节点内 all_gather。节点间每张网卡搬 $$\frac{2 \times 3}{4} \times \frac{S}{8} \approx 0.19S$$，平坦 ring 里跨节点的那张网卡要搬 $$\frac{62}{32}S \approx 1.94S$$，约是它的十分之一；算上节点内多走的两段，总时间快 4.8 倍。

   </details>

5. algbw 与 busbw 各回答什么问题？为什么只有 busbw 能与硬件标称值比？NVLS 下 busbw 超过链路带宽是错的吗？

   <details markdown="1"><summary>答案</summary>

   algbw = $$S/T$$，随 $$n$$ 变，回答“这个张量多久同步完”；busbw = algbw × 系数，链路跑满时等于链路单向带宽、与 $$n$$ 无关。NVLS 让交换机做归约，每张卡每个方向只走约 $$S$$ 多一点（自己的数据上去一次、结果下来一次），ring 每个方向要走 $$\frac{2(n-1)}{n}S$$，8 卡是 $$1.75S$$。实际链路流量低于 ring 的假设，按 ring 系数折算出的 busbw 自然超过链路带宽——不是错，是系数不适用。

   </details>

[^q0]: 用 α-β 模型：ring all_reduce 的时间 $$T = 2(n-1)\alpha + \frac{2(n-1)}{n}\frac{S}{\beta}$$。$$n = 8$$、$$\beta = 25$$ GB/s、取 $$\alpha = 10$$ µs：带宽项 $$\frac{14}{8} \times 1\,\text{GB} / 25\,\text{GB/s} = 70$$ ms，延迟项 $$14 \times 10$$ µs = 0.14 ms，合计约 **70 ms**，延迟只占 0.2%。详见[第二章](#二α-β-模型)、[第五章](#五ring-all_reduce-的推导)。
[^q1]: 带宽项 $$\frac{14}{8} \times 64\,\text{KB} / 25\,\text{GB/s} = 4.5$$ µs，延迟项 140 µs，合计约 **145 µs**，带宽只占 3%。详见[第五章](#五ring-all_reduce-的推导)。
[^q2]: ring 的带宽项 $$\to 2S/\beta$$ 与 $$n$$ 无关，是大消息的最优；延迟项 $$2(n-1)\alpha$$ 随 $$n$$ 线性增长，小消息、大规模时它主导。两者相等的拐点 $$S^* = n\alpha\beta$$，8 卡 IB 约 2 MB——一个消息在拐点哪一侧，决定它算哪本账：1 GB 在带宽侧，换更快的链路、多网卡才有用；64 KB 在延迟侧，换快网卡无效，只有减少步数（tree 的 $$2\lceil\log_2 n\rceil$$ 步）、降低 $$\alpha$$（NVLink、LL 协议）、把多次小通信合并成一次才有用。训练的梯度桶（25 MiB）在带宽侧，decode TP 的 all_reduce（几十到几百 KB）在延迟侧，这就是两类系统通信优化方向完全不同的原因。详见[第五章](#五ring-all_reduce-的推导)、[第六章](#六tree-与-recursive-halving-doubling对数步数的-all_reduce)、[第九章](#九把消息大小的谱放到曲线上)。
