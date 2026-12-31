---
layout: post
series: large-scale-training
title: "大规模训练工程（02）：并行策略全景——每种并行切的是哪种状态"
subtitle: "A Map of Parallelism: Which State Does Each Strategy Shard"
tags: [Megatron, DeepSpeed, torchtitan, Distributed Training, Parallelism, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-06-14
---

> **更新 @2026-12-29**：版本换到 Megatron Core 0.21.0、DeepSpeed 0.20.4、torchtitan v0.5.0、PyTorch 2.16.0。变了的结论：FSDP2 不设 `reduce_dtype` 时，梯度按参数自己的 dtype 归约，fp32 参数的归约字节数因此是 bf16 的两倍；第八章三框架对照表按新版重写。通信量全部按十进制单位给出，ZeRO-3 / FSDP 的通信写明了每个 micro-batch 做几遍，Llama 3 405B 三档配置按论文 Table 4 代入。

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)算出了一个数字：混合精度 + Adam 下，每个参数在训练时要占 16 字节。一个 70B 的模型光是参数、梯度和优化器状态就是 1.13 TB，还没算激活；405B 是 6.5 TB。任何一张 80 GB 的卡都放不下其中的零头。所以这些字节必须被切开放到很多卡上——**怎么切**，就是并行策略的全部内容。

习惯上并行策略被当作一组 API：DDP、FSDP、`ColwiseParallel`、`Schedule1F1B`、`--tensor-model-parallel-size 8`。这样理解的问题是你记住了十几个名字，却回答不了"这个配置为什么慢"。换一个角度：训练的状态只有四样——参数、梯度、优化器状态、激活——每一种并行策略无非是决定**这四样东西的哪一样、沿哪个维度、切到哪一组卡上**，然后为这个决定付出**一种特定形态的通信**。六种策略各付一种代价：

- DP 什么都不切、只切数据，代价是每步一次梯度 all-reduce。
- ZeRO-3 把三种常驻状态都切了，代价是前向和反向之前都要 all-gather 参数，默认每个 micro-batch 都做一遍。
- TP 切矩阵，代价是每层四次激活大小的集合通信。
- PP 切层，代价是气泡。
- CP 切序列，代价是 K/V 在卡间流动。
- EP 切专家，代价是 all-to-all。

把每种策略写成同一行——**切哪种状态 / 每 step 通信量 / 走哪条链路 / 能否与计算重叠 / 适用条件**——它们就能放进一张表里比较，「该用几维并行、每维多少」也就变成一道算术题。本篇就是把这张表填满。

本篇的核心问题：

> **每种并行都在"复制"和"切分"之间做交换：复制多占显存，切分多花通信。给定一个模型和一个集群的拓扑（节点内 NVLink、节点间 InfiniBand），每个维度的通信量是多少、走哪条链路、和计算能不能重叠？[^q0] 这决定了它该放在几维并行的哪一层。**

本篇讲公式和通信量，不进框架的代码，那是[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)到[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)的内容。五个通信原语（all-reduce、all-gather、reduce-scatter、all-to-all、send/recv）只用它们的**语义和每卡通信量**，耗时由链路带宽决定。

## 一、总览

### 1. 通信量的口径

本篇的「通信量」指**一张卡在一个 step 内发出的数据量**。链路是全双工的，收和发同时进行、数量相等，只算一边。$$n$$ 张卡做一次通信，每卡要发多少：

| 原语 | 每卡通信量（与 S 同单位） | 近似 | S 的含义 |
|---|---|---|---|
| all-reduce(S) | 2(n−1)/n · S | ≈ 2S | S 为每卡 buffer 大小 |
| all-gather(S) | (n−1)/n · S | ≈ S | S 为拼接后的总大小 |
| reduce-scatter(S) | (n−1)/n · S | ≈ S | S 为输入总大小 |
| all-to-all(S) | (n−1)/n · S | ≈ S | S 为每卡输入总大小；n(n−1) 条独立的流 |
| send/recv(S) | S | S | 点对点 |

Table: 五个原语的每卡通信量

其中有一条等式后面反复用到：**all-reduce = reduce-scatter + all-gather**，两半各约 $$S$$，合计约 $$2S$$。图和表里把这三个原语简写成 AR、RS、AG。

**单位**：写成 $$N$$、$$sbh$$ 的都是**元素数**，乘以每个数的字节才是字节，bf16 乘 2。例如「通信 $$2N$$」是 $$2N$$ 个元素，bf16 下 $$4N$$ 字节。每个表头都注明是元素还是字节，GB 都是 $$10^9$$ 字节。

**符号**沿用[《训练任务的状态解剖》的速查表](/training-state-anatomy-memory-and-mfu.html#2-符号与公式速查)：$$N$$ 是参数量（个数），$$s$$、$$b$$、$$h$$、$$a$$、$$L$$ 是序列长、micro-batch 的序列数、隐藏维、注意力头数、层数；$$m$$ 是每个 DP 副本一个 step 里的 micro-batch 数。$$N_d$$、$$N_t$$、$$N_p$$、$$N_c$$、$$N_e$$ 是数据、张量、流水线、上下文、专家五个并行度，也就是每一维用几张卡。

### 2. 并行是状态的放置方案

每种并行要回答同一个问题：参数、梯度、优化器状态、激活这四种状态，各是复制还是切开？下图一列是一种并行，一行是一种状态。实心圆是切开，空心圆是复制，橙色是部分切开或临时拼全；列底是它的主要通信与链路：

![四种训练状态在六种并行下的切分与主通信](/img/in-post/parallelism-states-grid.svg)

**说明**：

- 「切」的格子越多，显存越省，每一个「切」都对应一种通信。
- 左边是**数据并行系**（DP、ZeRO、FSDP）：同一份参数有几个副本，副本之间怎样分工。副本各算各的数据，ZeRO 再把副本之间重复的状态分掉。
- 右边是**模型并行系**（TP、SP、CP、PP、EP）：一份模型怎样切开，分别按矩阵、序列、层、专家切。
- 两系相互独立，真实配置是两者相乘：模型先切成 $$N_t N_p$$ 份，每份再有 $$N_d N_c$$ 个副本，副本之间用 ZeRO 的某一级分片。

推理也用同样的切法，但只有权重和 KV cache 两种状态，没有梯度和优化器状态，所以没有 ZeRO。本篇只讲训练。

### 3. 本文的章节安排

先讲数据并行系，再讲模型并行系的四种切法，最后把各维组合起来，代入 Llama 3 405B：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先在副本之间切（数据并行系），再把一份模型按矩阵、序列、层、专家切开（模型并行系），最后组合成多维并行
flowchart TB
    subgraph dpg["数据并行系：几个副本怎样分工"]
        C2["<b>数据并行与 ZeRO（第二章）</b><br/>• DP 什么都不切，通信 2N<br/>• ZeRO-1/2/3 依次切优化器状态、梯度、参数<br/>• 多个 micro-batch 时参数取几次<br/>• FSDP1 与 FSDP2、HSDP"]
    end
    subgraph mpg["模型并行系：一份模型怎样切开"]
        direction TB
        C3["<b>张量并行与序列并行（第三章）</b><br/>• 列切与行切配对，每层 2 + 2 次 all-reduce<br/>• 在关键路径上，锁在节点内<br/>• SP 把 all-reduce 拆成 AG + RS"]
        C4["<b>上下文并行（第四章）</b><br/>• Ring Attention：K/V 沿环流动<br/>• Ulysses：按头 all-to-all，GQA 的影响"]
        C5["<b>流水线并行（第五章）</b><br/>• 气泡率 (p − 1)/m<br/>• 1F1B、interleaved、zero-bubble"]
        C6["<b>专家并行（第六章）</b><br/>• 路由 → dispatch → 专家 → combine<br/>• all-to-all 通信量与负载不均"]
        C3 -->|"序列太长，TP 又到顶了"| C4
        C4 -->|"一层放得下了，全部层还放不下"| C5
        C5 -->|"MoE 的专家单独切"| C6
    end
    C7["<b>组合：多维并行与 Llama 3 405B（第七章）</b><br/>• 五元组大表<br/>• 组合顺序 TP → CP → PP → DP<br/>• 405B 每卡放什么、每 step 搬多少<br/>• 用代码对账"]
    C2 -->|"副本放不下一份模型，就切模型本身"| C3
    C6 -->|"各维叠成一个配置"| C7
    classDef dp fill:#e3f2fd,stroke:#1565c0;
    classDef mp fill:#e8f5e9,stroke:#2e7d32;
    classDef comb fill:#fff3e0,stroke:#ef6c00;
    class C2 dp;
    class C3,C4,C5,C6 mp;
    class C7 comb;
```

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 数据并行与 ZeRO | DP 的 2N<br/>ZeRO-1/2/3 各切什么<br/>2N 怎样变成 3N<br/>m 个 micro-batch 时 all-gather 几次<br/>FSDP1 与 FSDP2、HSDP |
| 三 | 张量并行与序列并行 | 2×2 矩阵手算列切与行切<br/>每层 2 + 2 次 all-reduce<br/>为什么不出节点<br/>SP 把 all-reduce 拆成 AG + RS |
| 四 | 上下文并行 | 为什么 TP/SP 不够<br/>Ring Attention 与 Ulysses<br/>GQA 的影响 |
| 五 | 流水线并行 | 气泡率的推导<br/>GPipe → 1F1B → interleaved → zero-bubble |
| 六 | 专家并行 | 一个 token 的六步<br/>all-to-all 通信量<br/>负载不均<br/>分块流水<br/>EP 组与 DP 组 |
| 七 | 组合与实例 | 五元组大表<br/>组合顺序与 rank 排布<br/>Llama 3 405B<br/>用代码对账<br/>原语对应表 |
| 八 | 小结 | 一张总表、三框架对照、源码位置 |
| 九 | 自测 | 7 道题 |

Table: 本文的章节安排

二到六章各有一段「亲手验证」：4 个 CPU 进程用 `torch.distributed` 的 gloo 后端真的通信，把并行的结果与单进程逐格对数。文中贴的输出都是脚本 [`02_parallelism_toys.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/large-scale-training/02_parallelism_toys.py) 跑出来的，十秒跑完，不需要 GPU。

## 二、数据并行与 ZeRO：切优化器状态、梯度、参数

### 1. DP：什么都不切，通信 2N

数据并行是最朴素的放置方案：每张卡持有全部 $$16N$$ 字节的常驻状态，各自处理不同的数据，反向结束后把梯度求平均，再各自做完全相同的优化器步骤。每卡显存 $$16N$$ 与 $$N_d$$ 无关——DP 不省显存，只加吞吐。

通信只有一处：$$N$$ 个 bf16 梯度的 all-reduce。按第一章的口径每卡搬 $$\frac{2(N_d-1)}{N_d}N \approx 2N$$ 个元素、$$4N$$ 字节。70B 模型是 282 GB，每张卡、每一步都要搬这么多。这个数字与 $$N_d$$ 几乎无关（8 卡是 $$1.75N$$，1024 卡是 $$1.998N$$），这是 ring / 分层 all-reduce 带宽最优的结果，也是 DP 能扩展到上千卡的原因。

它能扩展的另一个原因是**重叠**：反向传播是从最后一层往前算的，某一层的梯度算完就可以开始 all-reduce，不必等整个反向结束。DDP 把参数按反向顺序分成若干 bucket（默认 25 MiB 一桶，PyTorch 2.16.0 `torch/csrc/distributed/c10d/reducer.hpp` 的 `kDefaultBucketBytesCap`），一个桶内的梯度都就位就发出去。只要每层的通信时间小于该层的反向计算时间，DP 的通信就被完全藏住，step 时间与单卡一样。这个条件在 $$N_d$$ 增大时不会变差（通信量不随 $$N_d$$ 变），只在**计算变少**时变差——micro-batch 太小、或者模型被 TP/PP 切得太碎，每层的反向时间就盖不住它的梯度通信了。

> [!NOTE] Java 经验参照：梯度 bucket 与批量刷盘
> `BufferedOutputStream` 把零散的小写入攒在一个定长数组里，满了才真正落盘，用一次大 I/O 摊薄每次的固定开销。DDP 的梯度 bucket 是同一个结构：默认 25 MiB 一桶，装满即发，而攒的同时反向还在往前算，正好把通信叠在计算上。不一样的地方在"刷"这个动作——它是一次集合通信，组内每张卡都要对同一个桶一起发起，顺序也必须一致，所以 `DistributedDataParallel` 的文档要求各进程的参数注册顺序完全相同（`torch/nn/parallel/distributed.py` 的类文档），默认配置下第一次迭代后还会按 rank 0 的梯度就位顺序重建桶（`Reducer::rebuild_buckets`）；`BufferedOutputStream` 只有本地一方，什么时候 flush 没有对端在等。

### 2. ZeRO-1 / ZeRO-2：切优化器状态与梯度，通信量不变

DP 的浪费在优化器状态：$$N_d$$ 张卡各存一份完全相同的 fp32 主参数、一阶矩、二阶矩（$$12N$$ 字节），然后各自做一遍完全相同的更新。ZeRO（Rajbhandari et al. 2020）的观察是这份状态可以按参数切成 $$N_d$$ 份，每张卡只负责更新自己那 $$1/N_d$$ 的参数。

**ZeRO-1** 只切优化器状态。每卡显存从 $$16N$$ 降到 $$4N + 12N/N_d$$。通信上，梯度 all-reduce 被拆成两半：先 **reduce-scatter**，让每张卡拿到自己负责的那 $$1/N_d$$ 梯度的归约结果（$$\approx N$$ 元素）；各自更新自己的参数分片后，再 **all-gather** 把更新后的 bf16 参数拼回每张卡（$$\approx N$$ 元素）。合计仍是 $$2N$$，与 DP 完全相同——因为 all-reduce 本来就等于 reduce-scatter + all-gather，ZeRO-1 只是在两者之间插入了优化器步骤。

**ZeRO-2** 再切梯度。观察是：reduce-scatter 之后，每张卡只需要自己负责的那 $$1/N_d$$ 梯度，其余 $$(N_d-1)/N_d$$ 可以在 reduce-scatter 完成的瞬间释放。于是梯度显存也降到 $$2N/N_d$$，每卡 $$2N + 14N/N_d$$。通信量仍是 $$2N$$——什么都没多。实现上要求梯度按 bucket 在反向过程中即时 reduce-scatter 并释放，而不是攒到反向结束。即时归约也意味着有梯度累积时每个 micro-batch 的反向都要做一次 reduce-scatter，$$2N$$ 是 $$m = 1$$ 的数。

Megatron 的分布式优化器（`megatron/core/optimizer/distrib_optimizer.py`）就是 ZeRO-1 这一级，`--use-distributed-optimizer` 打开；它的 reduce-scatter 与 all-gather 都以 bucket 为单位与计算重叠（[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html) 展开）。

**亲手验证 all-reduce = reduce-scatter + all-gather**（`02_parallelism_toys.py zero`）。4 个进程，进程 $$r$$ 的"梯度"是 8 个数 $$10r + [0, 1, \ldots, 7]$$。DP 做一次 all-reduce；ZeRO-1 换成 reduce-scatter（进程 $$r$$ 只拿到第 $$r$$ 段两个元素的和）→ 各自"更新"自己那段（这里用 ×0.5 代替优化器）→ all-gather 拼回：

```text title="ZeRO-1 toy 的输出：RS + AG == AR × 0.5"
all-reduce 结果        : [60.0, 64.0, 68.0, 72.0, 76.0, 80.0, 84.0, 88.0]
reduce-scatter 段(进程0): [60.0, 64.0] ← 正是 all-reduce 结果的前两个元素
all-gather 后 0.5×和   : [30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0, 44.0]
RS + AG == AR × 0.5 ?  : True
```

60 = 0 + 10 + 20 + 30 是四个进程第 0 个元素之和。reduce-scatter 之后进程 0 手里只有两个数——这就是 ZeRO-2 能把梯度显存降到 $$2N/N_d$$ 的原因：其余六个数它再也不需要了。

同一个 8 参数的小模型在四种放置下各跑一步（`02_parallelism_toys.py zero` 的后半段），每张卡的常驻元素数与通信量：

```text title="zero toy 的输出：四种放置的常驻量（元素）与每卡通信量（字节）"
模式       参数   梯度   优化器   AR B   RS B   AG B   ≈xN  参数与单进程最大误差
DP        8    8    16     48      0      0   2.0  0.0e+00
ZeRO-1    8    8     4      0     24     24   2.0  0.0e+00
ZeRO-2    8    2     4      0     24     24   2.0  0.0e+00
ZeRO-3    2    2     4      0     24     48   3.0  0.0e+00
（≈xN 用 4 卡精确值 (n−1)/n·N = 6 个 fp32 元素折算；每卡通信字节按每个原语分别计）
```

三种量同时能对上：

1. 常驻列是本章第 4 节显存表的缩影（优化器 16 → 4，梯度 8 → 2，参数 8 → 2）。
2. 通信列是 2N / 2N / 2N / 3N 在 4 卡上的精确值——ZeRO-3 的 all-gather 是 48 字节，比 ZeRO-1/2 多一次，原因见下一节。
3. 最后一列是更新后参数与单进程跑一遍的差，四种放置都是 0，说明切分只换了存储方式、不换结果。

### 3. ZeRO-3：切参数，通信 2N → 3N

#### 3.1 一个 micro-batch：2N 怎样变成 3N

前两级不碰参数。bf16 参数在每张卡上是完整的，因为前向和反向都要用完整的参数做矩阵乘。**ZeRO-3** 把参数也切成 $$N_d$$ 份，每卡只常驻 $$2N/N_d$$ 字节；用到哪一层，再临时把那一层 **all-gather** 回来，用完释放。每卡常驻降到 $$16N/N_d$$ 字节，所有常驻状态都被 $$N_d$$ 均分。

代价是通信量从 $$2N$$ 涨到 $$3N$$ 个元素。先看一个 step 只有一个 micro-batch 的情形，逐项列出：

| 阶段 | 通信 | 全部层合计（元素） | 说明 |
|---|---|---:|---|
| 前向 | 每层执行前 all-gather 该层参数 | ≈ N | 新增 |
| 反向 | 每层反向前再次 all-gather 该层参数 | ≈ N | 新增（前向后释放了） |
| 反向 | 每层梯度算完 reduce-scatter | ≈ N | 原有 |
| 优化器后 | 不再需要 all-gather 参数 | 0 | 原 ZeRO-1 的那次省掉了：下一步前向本来就要 all-gather |
| **合计** | | **3N** | |

Table: ZeRO-3 通信量从 2N 到 3N 的逐项（m = 1）

下图把四级放到同一条 step 时间轴上，标出通信落在哪个阶段：

![四级 ZeRO 在一个 step 里的通信（m = 1）](/img/in-post/parallelism-zero-step-comm.svg)

图里橙色的两格容易算漏。ZeRO-1/2 的优化器步骤后为什么要 all-gather，ZeRO-3 为什么不要？

- ZeRO-1/2 的每张卡常驻**完整**的 bf16 参数，但优化器只更新了自己那 $$1/N_d$$。不把别人更新好的部分拼回来，下一步前向就会用到旧参数，所以 step 之后必须 all-gather 一次。
- ZeRO-3 的每张卡本来就只常驻自己那 $$1/N_d$$，更新完就是最新的，没有"旧的完整参数"需要刷新。下一步前向用到哪层，再 all-gather 哪层，拼出来的已经是新参数。

所以这次 all-gather 没有消失，从「step 之后」挪到了「下一步前向」。ZeRO-3 净增的只有反向前的那一次。

以一层、4 张卡为例，把四种状态和每一步的通信都画出来：

![ZeRO-3 一层在 4 张卡上走完一个 step 的状态与通信](/img/in-post/parallelism-zero3-layer-step.svg)

**说明**：

- 参数、梯度、优化器状态都只常驻 1/4，激活按 batch 天然分开，四种状态都没有冗余。
- 参数要拼两次：① 前向前一次；② 前向算完就释放，所以 ③ 反向前又要一次。
- ⑤ 的梯度 reduce-scatter 和 ZeRO-1/2 一样。
- 合计 $$N + N + N = 3N$$，比 ZeRO-1/2 的 $$N + N = 2N$$ 多出来的就是 ③。

如果前向后**不释放**参数，③ 就省了，通信回到 $$2N$$，代价是完整的 bf16 参数留在卡上，显存变成 $$2N + 14N/N_d$$ 字节，与 ZeRO-2 相同。**ZeRO-3 多花 $$N$$ 个元素的通信，换来 $$2N(1 - 1/N_d)$$ 字节的显存**。

> [!NOTE] 用完就释放，具体多快由框架定
> - FSDP2 默认一层的前向或反向做完就释放，开关是 `reshard_after_forward`。
> - DeepSpeed 用两个阈值。近期还会用到的参数先留着（`stage3_max_reuse_distance`，默认 10 亿个元素以内）；留在卡上的总量以 `stage3_max_live_parameters`（默认也是 10 亿个元素）为限。

#### 3.2 m 个 micro-batch 时 all-gather 几次

上面的 $$3N$$ 是一个 micro-batch 的账。实际训练常把一个 step 分成 $$m$$ 个 micro-batch，梯度累加起来，最后才更新一次参数。这时参数要取几次，梯度要归约几次？

一个 step 之内参数不变，梯度最后也只要一份总和。所以参数取一次、梯度归约一次就够，合计 $$2N$$。能不能做到，看两样东西肯不肯留在卡上：**取回来的完整参数**，和**还没归约的完整梯度**。torchtitan v0.5.0 有两个开关控制它们，下图是 $$m = 4$$ 时三种设置的一个 step：

![4 个 micro-batch 时 FSDP 三种设置的时间轴：默认取参数 8 次、归约 4 次；延迟归约取 5 次、归约 1 次；再加前向后不释放，取 1 次、归约 1 次](/img/in-post/parallelism-strategies-which-state-to-shard-fsdp-accumulation.svg)

**说明**：

- **① 默认**：每个 micro-batch 都把 3.1 的三次通信走一遍，前向前取、反向前再取、反向后归约。卡上除了正在算的那一层，不留完整的参数和梯度。
- **② 延迟归约**：前 $$m - 1$$ 个 micro-batch 反向之后不归约，也不释放参数，前向之后仍然释放。第 1 个 micro-batch 取 2 次；后面每个的前向直接用留着的参数，只在反向前取 1 次。合计 $$2 + (m - 1) = m + 1$$ 次。
- **③ 再加前向后不释放**：参数第一次取回来就一直留着，直到最后一次反向。取 1 次，归约 1 次。

| 设置（torchtitan 的 `parallelism` 字段） | all-gather 次数 | reduce-scatter 次数 | 每 step 合计（元素） | 多占的显存 |
|---|---:|---:|---:|---|
| ① 默认 | 2m | m | 3N · m | 无 |
| ② `fsdp_defer_gradient_reduction=True` | m + 1 | 1 | (m + 2)N | 完整梯度，从第 1 次反向留到最后一次反向<br/>完整参数，每次反向后留到下一次前向 |
| ③ 再加 `fsdp_reshard_after_forward="never"` | 1 | 1 | 2N | 完整梯度，同上<br/>完整参数，留到最后一次反向 |

Table: FSDP2 在梯度累积下每 step 的通信次数（m 个 micro-batch，无 PP）

**例子**：70B 先用 TP 切成 8 份，每卡要管的那份是 $$N_{\text{local}} = 70.55 / 8 = 8.82$$B 个参数，再在 128 张卡上做 FSDP。$$m = 4$$，全部按 bf16：

| 设置 | 每 step 每卡（元素） | 每 step 每卡（字节） | 50 GB/s 的 IB 上要多久 | 最多多占的显存（字节） |
|---|---:|---:|---:|---:|
| ① 默认 | 12 N_local | 212 GB | 4.2 s | 0 |
| ② 延迟归约 | 6 N_local | 106 GB | 2.1 s | 17.6 GB 梯度 + 17.6 GB 参数 |
| ③ 再加前向后不释放 | 2 N_local | 35 GB | 0.7 s | 17.6 GB 梯度 + 17.6 GB 参数 |

Table: 70B、TP 8、FSDP 128 卡、m = 4 的三档通信量

DP 和 ZeRO-1 没有这个问题：完整的参数和梯度本来就常驻，只在最后一次反向归约一次，$$m$$ 是多少都是 $$2N$$。ZeRO-2 归约后就释放梯度，所以每个 micro-batch 都要归约一次。

> [!NOTE] 源码里是哪几行
> torchtitan 的 `_forward_backward_body()`（`torchtitan/training_engine.py`）在每个 micro-batch 之前调用 FSDP2 的 `set_requires_gradient_sync()` 与 `set_reshard_after_backward()`，参数都是「是不是最后一个 micro-batch」。PyTorch 的 `FSDPParamGroup.post_backward()` 看这两个开关，决定归不归约、释不释放。
>
> 梯度用 fp32 归约时，reduce-scatter 那几份的字节数要翻倍。[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)按这个口径给 70B 选配置。

#### 3.3 预取为什么能把通信盖住

all-gather 不一定让计算等着。算第 $$i$$ 层的时候，网卡可以同时去取第 $$i + 1$$ 层，这叫**预取**。反向同样，reduce-scatter 则跟在每层反向后面发。只要一层的通信时间不超过一层的计算时间，通信就完全藏在计算后面。

**例子**：还是 70B、TP 8、FSDP 128 卡，$$s = 8192$$、$$b = 1$$，矩阵乘按峰值的 50% 估：

- 一层有 8.556 亿个参数，每卡管 1/8，all-gather 一次 $$8.556 \times 10^8 / 8 \times 2 = 214$$ MB，50 GB/s 上约 4.3 ms。
- 一层前向是 $$2 \times 8.556 \times 10^8 \times 8192$$ FLOP，加上注意力的 $$2s^2h$$，再除以 8，约 1.9 TFLOP，在 $$989 \times 50\%$$ 的速度下约 3.8 ms。
- 4.3 比 3.8 长，前向盖不住。$$b = 2$$ 时计算变成 7.6 ms，通信不变，就盖住了。

**通信量只跟参数有关，计算量跟 token 数成正比**，所以 micro-batch 越大越容易盖住。ZeRO-3 比 DP 要求更高的带宽：DP 只在最后一次反向里归约，ZeRO-3 默认每个 micro-batch 都要藏下 $$3N$$。

#### 3.4 四级各需要什么完整状态

下图把四级放到 4 张卡上，标出哪一级切了哪种状态：

![四级 ZeRO 下每张卡持有的参数、梯度与优化器状态](/img/in-post/parallelism-zero-stages.svg)

上图只说明每张卡**常驻**什么。前向和反向总要用完整的参数，反向也总会先算出本卡数据的完整梯度。四级的差别在于，这些完整的状态是常驻的，还是临时拼出来的：

| 级别 | 前向时 | 反向时 | 优化器步骤 |
|---|---|---|---|
| DP | 完整参数常驻，不通信 | 完整梯度逐层产生<br/>按 bucket all-reduce，每卡得到完整的平均梯度 | 每卡把全部参数更新一遍（各卡算的完全一样） |
| ZeRO-1 | 完整参数常驻，不通信 | 完整梯度逐层产生并保留<br/>reduce-scatter 后每卡只用自己那 $$1/N_d$$ | 每卡只更新自己那 $$1/N_d$$<br/>再 all-gather 拼回完整 bf16 参数 |
| ZeRO-2 | 完整参数常驻，不通信 | 完整梯度只在一个 bucket 内临时存在<br/>reduce-scatter 后其余部分立即释放 | 同 ZeRO-1 |
| ZeRO-3 | 每层临时 all-gather 完整参数，算完释放 | 每层再 all-gather 一次完整参数<br/>本层完整梯度临时存在，reduce-scatter 后只留 $$1/N_d$$ | 每卡只更新自己那 $$1/N_d$$<br/>不 all-gather |

Table: 四级 ZeRO 在前向、反向、优化器步骤里临时需要的完整状态

### 4. 每卡显存表：70B、N_d = 64

把 70.6B 参数（Llama 3 70B）、$$N_d = 64$$ 代入，字节数以 GB（$$10^9$$）计：

| 级别 | 参数（bf16，GB） | 梯度（bf16，GB） | 优化器状态（fp32×3，GB） | 常驻合计 | 每 step 通信（元素，$$m = 1$$） | 通信形态 |
|---|---:|---:|---:|---:|---|---|
| DP (ZeRO-0) | 141.2 | 141.2 | 847.2 | 1129.6 GB | 2N | all-reduce |
| ZeRO-1 | 141.2 | 141.2 | 13.2 | 295.6 GB | 2N | reduce-scatter + all-gather |
| ZeRO-2 | 141.2 | 2.2 | 13.2 | 156.6 GB | 2N | 同上，梯度即时释放 |
| ZeRO-3 | 2.2 | 2.2 | 13.2 | 17.6 GB | 3N（默认再乘 $$m$$） | AG (fwd) + AG (bwd) + RS |

Table: 70B、N_d = 64 下各 ZeRO 级别的每卡显存与通信

三级之间的显存台阶分别是 $$12N$$、$$2N$$、$$2N$$——优化器状态是最大的一块，所以 ZeRO-1 一步就拿掉了 74%，这也是为什么 Megatron 长期只做到 ZeRO-1 而不觉得亏。表里没有激活：$$s = 8192$$、$$b = 1$$ 时一层 34sbh ≈ 2.3 GB，80 层 180 GB，ZeRO 一个字节都不帮它——切激活是 TP/SP/CP/PP 和重计算的事。

### 5. FSDP1 与 FSDP2：FlatParameter 与 per-parameter DTensor

FSDP 是 ZeRO-3 在 PyTorch 里的原生实现，有两代。两代的差别在"按什么切"。**例子**：一个 wrap 单元里只有两个参数，W 形状 [4, 4]、b 形状 [4]，切到 2 张卡上。

![FSDP1 的 FlatParameter 切分与 FSDP2 的逐参数 Shard(0) 切分](/img/in-post/parallelism-fsdp1-vs-fsdp2.svg)

**FSDP1：拍平再切**（`torch/distributed/fsdp/fully_sharded_data_parallel.py` 的 `FullyShardedDataParallel`）

- 一个 wrap 单元（通常是一个 Transformer 层）内的所有参数拍平拼接成一个一维的 `FlatParameter`（`torch/distributed/fsdp/_flat_param.py`，由 `FlatParamHandle` 管理），再均匀切成 $$N_d$$ 段。
- 好处是每层只有一次 all-gather 和一次 reduce-scatter，通信效率高。
- 代价是原始参数的形状、dtype、`requires_grad` 都被抹掉了：
  - 同一个 `FlatParameter` 里的参数必须同 dtype，要一起冻结或一起训练；
  - 和 TP 组合时要专门适配；
  - checkpoint 里的分片是"一维大张量的第 $$k$$ 段"，不对应任何一个具体参数。
- `torch/distributed/fsdp/api.py` 的 `ShardingStrategy` 枚举把 ZeRO 三级映射为 `FULL_SHARD`（ZeRO-3）、`SHARD_GRAD_OP`（ZeRO-2）、`NO_SHARD`（DDP），另有 `HYBRID_SHARD`（见下节）。

**FSDP2：每个参数各自切**（`torch/distributed/fsdp/_fully_shard/` 下的 `fully_shard()`）

- 每个参数各自沿第 0 维切成 $$N_d$$ 份，分片是一个 placement 为 `Shard(0)` 的 `DTensor`。
- 一次 `fully_shard(module)` 调用把该 module 的参数编成一个通信组 `FSDPParamGroup`（`_fsdp_param_group.py`），组内每个参数对应一个 `FSDPParam`（`_fsdp_param.py`，维护 sharded / unsharded 两种状态的切换）。
- 通信次数没有因此变多，因为通信仍是按组做的：

| 时机 | 调用 | 做什么 |
|---|---|---|
| 前向前 | `FSDPParamGroup.unshard()` | 组内所有参数的分片拷进一个连续 buffer，做**一次** all-gather（`_fsdp_collectives.py` 的 `foreach_all_gather`），拷出后各参数恢复原形状 |
| 前向后 | `reshard()` | 释放完整参数，只留分片 |
| 反向前 | `unshard()` | 再 all-gather 一次（前向后释放了才需要） |
| 反向后 | `post_backward()` | 梯度拷进连续 buffer，做一次 reduce-scatter（`foreach_reduce`） |

Table: FSDP2 一个通信组在一个 micro-batch 里的通信（默认设置）

参数的身份保留下来，带来三点好处：

- 不同参数可以用不同 dtype，可以单独冻结。
- 能与 TP 的 DTensor 自然组合：一个参数同时有 `Shard(0)` 的 FSDP 维和 `Shard(1)` 的 TP 维。
- checkpoint 能按参数名重分片（[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)）。

`_fsdp_api.py` 里还有两个常用开关：

- `MixedPrecisionPolicy`：all-gather 出来的参数用什么 dtype 计算，reduce-scatter 用什么 dtype 归约。后一项 `reduce_dtype` 不设时，跟随参数自己的 dtype：fp32 参数配 `param_dtype=bf16`，all-gather 每参数 2 字节，reduce-scatter 却是 4 字节。要按本篇的 $$3N$$（三次都按 bf16 计）来算，得显式写 `reduce_dtype=torch.bfloat16`。
- `reshard_after_forward`：本章 3.1 里 $$3N$$ 与 $$2N$$ 之间的开关。它还可以是一个整数：前向后不完全释放，而是重分片到一个更小的组（例如节点内 8 卡），让反向的 all-gather 只在节点内做。

两代的显存与通信量相同，差别在**可组合性**：FSDP2 是 torchtitan 与 PyTorch 原生 TP/PP/CP 组合的基础，[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) 的对照会反复用到。

### 6. HSDP：节点内切、节点间复制

ZeRO-3 每个 micro-batch 的 $$3N$$ 通信全在 DP 组上；当 $$N_d$$ 跨越几十个节点时，这 $$3N$$ 走的是 InfiniBand，而且 all-gather 是在关键路径附近的（预取深度有限）。**HSDP**（Hybrid Sharded Data Parallel）把 DP 维拆成两层：在一个 $$N_s$$ 卡的分片组内做 ZeRO-3（通常 $$N_s = 8$$ 或几个节点），分片组之间做普通 DP 复制（$$N_r = N_d / N_s$$ 个副本）。把 $$N_d = 16$$ 张卡排成 $$N_r \times N_s = 2 \times 8$$ 的网格，两种通信各走网格的一个方向：

![HSDP 的 2 × 8 网格：节点内分片、节点间复制](/img/in-post/parallelism-hsdp-grid.svg)

| 项 | HSDP（$$N_s$$ 卡一组，显存是字节，通信是元素） | 走哪条链路 | 备注 |
|---|---|---|---|
| 显存 | $$16N / N_s$$ | — | 只被分片组均分，$$N_s$$ 小则显存大 |
| 分片组内通信 | AG + AG + RS ≈ $$3N$$，默认每个 micro-batch 一遍 | NVLink（$$N_s = 8$$ 时） | ZeRO-3 的全部大头 |
| 副本间通信 | reduce-scatter 之后的梯度分片做 all-reduce，每卡 $$2(N_r - 1)/N_r \times N/N_s \approx 2N/N_s$$ | IB | 量比 $$3N$$ 小了 $$N_s$$ 倍 |

Table: HSDP 的显存、通信与链路

它的取舍是：把大头 $$3N$$ 挪到快链路上，跨节点只剩 $$2N/N_s$$，代价是显存只省 $$N_s$$ 倍。70B 用 $$N_s = 8$$ 每卡要 141 GB，放不下；$$N_s = 64$$ 才是 17.6 GB。所以 HSDP 的 $$N_s$$ 是"刚好放得下"的最小值，不是越小越好。FSDP2 里 HSDP 由传入的 2D `DeviceMesh` 决定：`fully_shard(module, mesh=mesh_2d)` 时参数 placement 为 `(Replicate(), Shard(0))`，`_fsdp_common.py` 的 `HSDPMeshInfo` 同时持有 shard 与 replicate 两个进程组；`_fsdp_api.py` 的 `DataParallelMeshDims` 则允许在一个更高维的 SPMD mesh 上指定哪些维是 shard、哪些是 replicate。

## 三、张量并行与序列并行

### 1. 列切与行切的配对

张量并行把一个线性层的权重矩阵切开。对 $$Y = XA$$（Megatron 的记法，$$X$$ 是 $$[\text{tokens}, h]$$ 的激活，$$A$$ 是 $$[h, h']$$ 的权重），有两种切法：

![张量并行的列切与行切](/img/in-post/parallelism-tp-column-row-split.svg)

| 切法 | 每卡持有 | 输入 | 输出 | 通信 |
|---|---|---|---|---|
| 列切（column-parallel）$$A = [A_1 \mid A_2 \mid \cdots \mid A_t]$$ | $$A_i$$：$$h \times h'/t$$ | $$X$$ 完整（每卡一份） | $$Y_i = X A_i$$ 是 $$Y$$ 的第 $$i$$ 列块，按列分布在各卡 | 输入不需通信 |
| 行切（row-parallel）$$A = [A_1 ; A_2 ; \cdots ; A_t]$$ | $$A_i$$：$$h/t \times h'$$ | $$X$$ 必须按列切成 $$X_i$$ | $$Y = \sum_i X_i A_i$$，每卡一个部分和 | 输出需要 all-reduce |

Table: 列切与行切的对比

两种切法的**例子**：$$N_t = 2$$，输入 $$X = [1, 2]$$（1 个 token、$$h = 2$$），两个权重矩阵

$$
A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix},\qquad
B = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix},\qquad
\text{单卡：}\ Y = XA = [1{\cdot}1 + 2{\cdot}3,\ 1{\cdot}2 + 2{\cdot}4] = [7, 10],\quad Z = YB = [7, 20]
$$

| | 卡 0 | 卡 1 | 拼起来 / 加起来 |
|---|---|---|---|
| **列切 A**：卡 $$i$$ 持第 $$i$$ 列 | $$A_0 = \binom{1}{3}$$ | $$A_1 = \binom{2}{4}$$ | |
| $$Y_i = X A_i$$，X 每卡一份完整的 | $$Y_0 = 1{\cdot}1 + 2{\cdot}3 = 7$$ | $$Y_1 = 1{\cdot}2 + 2{\cdot}4 = 10$$ | $$[Y_0 \mid Y_1] = [7, 10] = Y$$ ✓ 不需通信 |
| **行切 B**：卡 $$i$$ 持第 $$i$$ 行 | $$B_0 = (1, 0)$$ | $$B_1 = (0, 2)$$ | |
| $$Z_i = Y_i B_i$$，输入正好是上一步自己那块 | $$Z_0 = 7 \cdot (1, 0) = [7, 0]$$ | $$Z_1 = 10 \cdot (0, 2) = [0, 20]$$ | $$Z_0 + Z_1 = [7, 20] = Z$$ ✓ 一次 all-reduce |

Table: 2×2 例子里列切与行切的每卡计算

从数字里能看到两点：

1. 列切的输出 $$Y_i$$ 就是行切需要的输入——**中间不用任何通信就接上了**。
2. 行切各卡算出的是**部分和**（$$[7, 0]$$ 和 $$[0, 20]$$ 单独看都不对），必须相加才是答案，这就是 all-reduce 的来源。

如果 A 和 B 之间有一个逐元素的激活函数（ReLU、GELU），它作用在 $$Y_i$$ 上与作用在完整 $$Y$$ 上结果相同，所以不影响这个结论。

Megatron-LM（Shoeybi et al. 2019）的洞见是把两者**配对**：MLP 的第一个线性层列切、第二个行切。列切的输出 $$Y_i$$ 正好是行切需要的按列分布的输入 $$X_i$$，中间的 GELU 是逐元素的、不需要完整向量——于是整个 MLP 只在末尾做一次 all-reduce。注意力同理：Q/K/V 投影列切（每卡持 $$a/N_t$$ 个头，头之间的计算天然独立），输出投影行切，末尾一次 all-reduce。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
%% 图：列切与行切的配对：Q/K/V 与 W1 列切，O 与 W2 行切，一个 Transformer 层只在两处 all-reduce
flowchart LR
    X1[X] --> QKV["<b>列切 Q/K/V</b><br/>每卡 a/t 个头"] --> ATT["<b>每卡自己头的注意力</b><br/>（头之间独立，无通信）"] --> O["行切 O"] --> AR1(("all-reduce")) --> R1["+ 残差 → LayerNorm"]
    X1 -.残差.-> R1
    R1 --> W1["列切 W1"] --> GELU["GELU"] --> W2["行切 W2"] --> AR2(("all-reduce")) --> R2["+ 残差 → LayerNorm"]
    R1 -.残差.-> R2
    classDef col fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef row fill:#fff7e0,stroke:#c98a00,color:#222
    classDef ar fill:#fee2e2,stroke:#b91c1c,color:#222
    class QKV,W1 col
    class O,W2 row
    class AR1,AR2 ar
```

落到一个 Transformer 层的六个线性层上，规律只有一条——**产生"每卡一份独立分量"的层列切，把分量合回去的层行切**：

| Transformer 里的层 | 切法 | 为什么 |
|---|---|---|
| Q / K / V 投影 | 列切 | 输出维是"头"，每卡拿 $$a / N_t$$ 个头，头之间的注意力互不依赖 |
| 注意力本身（softmax(QKᵀ)V） | 本地计算 | 每卡只算自己那些头，不需要别的卡的任何东西 |
| 输出投影 O | 行切 | 输入维是"头"，正好是上一步各卡手里的分量；输出是部分和 → all-reduce |
| FFN 第一层（gate / up、W1） | 列切 | 输出维是 FFN 中间维 $$4h$$，切开后每卡一段 |
| 激活函数（GELU / SwiGLU） | 本地计算 | 逐元素，作用在自己那一段上 |
| FFN 第二层（down、W2） | 行切 | 输入维是 FFN 中间维，正好是上一步的分量；输出部分和 → all-reduce |

Table: Transformer 层六个线性层的切法

所以一层只有两次 all-reduce（O 之后、W2 之后），而不是六次。LayerNorm、embedding 这类不是"列切→行切"配对的层，在 TP 组内要么复制、要么按词表切（embedding 的词表切法在 Megatron 里是 `VocabParallelEmbedding`，输出也要一次 all-reduce）。

状态上，TP 是最"干净"的切分：权重被切成 $$1/N_t$$，它的梯度和优化器状态自然也是 $$1/N_t$$，**不需要任何额外通信来维持分片**——这与 ZeRO 形成对比，ZeRO-3 为了维持参数分片，每个 micro-batch 要 all-gather 两次。LayerNorm 的权重、偏置这类小参数在 TP 组内是复制的。

### 2. 每层 2 + 2 次 all-reduce 与通信量

前向每层两次 all-reduce（注意力后一次、MLP 后一次），每次的载荷是一个完整的激活张量 $$s \cdot b \cdot h$$ 个元素。反向也是两次：行切层前向的 all-reduce 在反向是恒等（梯度直接分发），而列切层前向的恒等（输入广播）在反向变成 all-reduce（各卡对 $$X$$ 的梯度要求和）——两者互为共轭，所以反向的 all-reduce 出现在与前向不同的位置，但次数相同。用 Megatron 论文的记法（$$f$$：前向恒等、反向 all-reduce；$$g$$：前向 all-reduce、反向恒等），一个 MLP 块的前向与反向是：

![张量并行 MLP 块里 f 与 g 的前向、反向通信](/img/in-post/parallelism-tp-conjugate-fg.svg)

前向的 all-reduce 在块尾（$$g$$），反向的 all-reduce 在块头（$$f$$）；注意力块同理。每层四次，每次每卡 $$\frac{2(N_t-1)}{N_t} \cdot sbh \cdot 2$$ 字节。

回到上一节的数字，反向也能手算。令损失 $$= \sum Z$$，则 $$dZ = [1, 1]$$，每张卡拿到一份完整的 $$dZ$$（$$g$$ 的反向是恒等）：

| | 卡 0 | 卡 1 | 与单卡对照 |
|---|---|---|---|
| $$dB_i = Y_i^{\mathsf T} dZ$$ | $$7 \cdot [1, 1] = [7, 7]$$ | $$10 \cdot [1, 1] = [10, 10]$$ | 单卡 $$dB = Y^{\mathsf T} dZ = \binom{7\ 7}{10\ 10}$$，按**行**拼 ✓ |
| $$dY_i = dZ\, B_i^{\mathsf T}$$ | $$[1,1]\cdot(1,0)^{\mathsf T} = 1$$ | $$[1,1]\cdot(0,2)^{\mathsf T} = 2$$ | 单卡 $$dY = [1, 2]$$，按列拼 ✓ 不需通信 |
| $$dA_i = X^{\mathsf T} dY_i$$ | $$\binom{1}{2} \cdot 1 = \binom{1}{2}$$ | $$\binom{1}{2} \cdot 2 = \binom{2}{4}$$ | 单卡 $$dA = \binom{1\ 2}{2\ 4}$$，按**列**拼 ✓ |
| $$dX_i = dY_i A_i^{\mathsf T}$$ | $$1 \cdot (1, 3) = [1, 3]$$ | $$2 \cdot (2, 4) = [4, 8]$$ | 单卡 $$dX = dY A^{\mathsf T} = [5, 11]$$ = $$[1,3] + [4,8]$$ ✓ **一次 all-reduce**（$$f$$） |

Table: 2×2 例子里 TP 反向的每卡计算

权重的梯度 $$dA_i$$、$$dB_i$$ 每卡只算自己那一块、正好就是自己持有的那一块的梯度——这是上一节末尾说的"参数、梯度、优化器状态的切分不需要额外通信"的具体含义。唯一要通信的是对输入的梯度 $$dX$$：两卡各有一个部分和，相加才对。

代入 Llama 3 405B（$$h = 16384$$，$$s = 8192$$，$$b = 1$$，bf16），$$N_t = 8$$：

- 一个激活张量是 $$8192 \times 16384 \times 2 = 268$$ MB，一次 all-reduce 每卡发 $$2 \times 7/8 \times 268 = 470$$ MB。
- 每层 4 次，是 1.88 GB。
- 一个 PP stage 约 8 层（126 / 16），每 step 16 个 micro-batch：$$1.88 \times 126/16 \times 16 \approx$$ **237 GB**，走 NVLink。这是所有并行维度里最大的一项。

这 237 GB 与 $$N_t$$ 几乎无关（系数 $$2(N_t-1)/N_t$$），但每卡的**计算**随 $$N_t$$ 减少——TP 越大，同样的通信配越少的计算，通信占比线性上升。这是 TP 不能无限加大的第一个原因。

### 3. 用两个进程亲手验证 f 与 g

Megatron `mappings.py` 里的 $$f$$、$$g$$ 就是两个 `autograd.Function`，一个前向什么都不做、反向 all-reduce，另一个反过来。把它们写出来接在上面的小矩阵上（`02_parallelism_toys.py tp`，完整代码见脚本）：

```python title="Megatron 的 f 与 g：两个 autograd.Function"
class F(torch.autograd.Function):          # _CopyToModelParallelRegion
    @staticmethod
    def forward(ctx, x): return x            # ① 前向恒等：X 每卡一份完整的
    @staticmethod
    def backward(ctx, gx):
        gx = gx.clone(); dist.all_reduce(gx); return gx   # ② 反向：dX 的部分和相加

class G(torch.autograd.Function):          # _ReduceFromModelParallelRegion
    @staticmethod
    def forward(ctx, x):
        x = x.clone(); dist.all_reduce(x); return x       # ③ 前向：Z 的部分和相加
    @staticmethod
    def backward(ctx, gx): return gx         # ④ 反向恒等：dZ 每卡一份完整的

Ai = A[:, t:t+1].requires_grad_()            # ⑤ 卡 t 持 A 的第 t 列、B 的第 t 行
Bi = B[t:t+1, :].requires_grad_()
Z = G.apply(torch.relu(F.apply(X) @ Ai) @ Bi) # ⑥ 列切 → ReLU → 行切 → g
Z.sum().backward()                           # ⑦ 反向自动走 g（恒等）→ 本地 → f（all-reduce）
```

两个进程各持一半权重（另外两个进程只旁观），输出：

```text title="TP toy 的输出：前向与反向对照单卡"
前向  进程0: Y_0 = [[7.0]]  Z_0 = Y_0 B_0 = [[7.0, 0.0]]
      进程1: Y_1 = [[10.0]]  Z_1 = Y_1 B_1 = [[0.0, 20.0]]
      g all-reduce → Z = [[7.0, 20.0]]  单卡 Z = [[7.0, 20.0]]
反向  dB_0 = [[7.0, 7.0]]  dB_1 = [[10.0, 10.0]]  单卡 dB = [[7.0, 7.0], [10.0, 10.0]] （按行拼起来）
      dA_0 = [[1.0], [2.0]]  dA_1 = [[2.0], [4.0]]  单卡 dA = [[1.0, 2.0], [2.0, 4.0]] （按列拼起来）
      f all-reduce → dX = [[5.0, 11.0]]  单卡 dX = [[5.0, 11.0]]
TP 前向 + 反向与单卡逐格相等: True
```

与上面两张手算表逐格一致。这 20 行就是 TP 的全部机制。

### 4. 为什么 TP 不出节点

上一节说 $$N_t$$ 越大，通信占比越高。还有一个更硬的原因：这四次 all-reduce **在关键路径上**。行切层的输出必须归约完才能加残差、过 LayerNorm、进下一个子层；列切层反向对 $$X$$ 的梯度必须归约完才能继续往前传。没有别的计算可以填进这段等待（Megatron 的 `LinearWithGradAccumulationAndAsyncCommunication` 能把反向里对输入的梯度 all-reduce 与对权重的梯度 GEMM 重叠，能藏一部分但不是全部）。

> [!NOTE] Java 经验参照：关键路径上的集合通信与 CyclicBarrier
> `CyclicBarrier.await()` 的开销有两部分：同步本身不产出任何结果，以及最慢的那个线程决定全体何时继续。TP 每层那四次 all-reduce 有同样的两部分——组内每张卡都要到场，最慢的一张定节奏，而下一个 GEMM 就在等它，等待时间直接加进 step 时间。对不上的是 all-reduce 还要**搬数据**：它的耗时主要由载荷（$$sbh$$ 个元素）和链路带宽决定，而不是参与者的多少，所以把 $$N_t$$ 从 8 降到 4 并不能让它便宜一半（系数只是 $$2(N_t-1)/N_t$$）——`CyclicBarrier` 没有载荷这一项。

TP 的每一次通信都直接加在 step 时间上。405B 一次搬 470 MB，每 step 要做 $$4 \times 126/16 \times 16 = 504$$ 次：

- NVLink 上按 250 GB/s 算，一次约 1.9 ms，一个 step 约 0.95 s。
- 跨节点的 IB 按 50 GB/s 算，一次约 9.4 ms，一个 step 约 4.7 s，而 405B 的整个 step 才 6.4 s 左右（第七章）。

所以 TP 几乎只在 NVLink 域内用，$$N_t \le 8$$ 成了惯例，NVL72 一类机器上可以更大。TP 收成一行：**切参数、梯度、优化器状态与层内激活；每层 $$4 \times 2sbh$$ 个元素；NVLink；不可重叠；节点内**。

### 5. SP：把 all-reduce 拆成 all-gather + reduce-scatter，激活再降 N_t 倍

TP 切了层**内**的激活（Q/K/V、FFN 中间态按头 / 按列分布），但层**边界**处的激活——LayerNorm 的输入输出、dropout、残差流——在每张 TP 卡上是完整复制的：$$sbh$$ 个元素、$$N_t$$ 份。Korthikanti et al. 2022（Megatron 的激活重计算论文）算过，一层激活 $$sbh(34 + 5as/h)$$ 里，TP 切不到的部分是 $$10sbh$$，随 $$N_t$$ 增大它的占比越来越高。

**序列并行**（Megatron 意义下的 SP，注意与后面的 CP 区分）把这部分沿序列维切成 $$N_t$$ 份：LayerNorm、dropout、残差加法都是逐 token 的，切开序列不影响结果。切开后进入列切线性层前要把序列拼回来（**all-gather**），行切线性层的输出原本要 all-reduce、现在改成 **reduce-scatter**（归约的同时按序列切开），正好落回序列并行的布局：

| | 层边界（LN、dropout、残差） | 进列切层前 | 行切层之后 | 层边界 |
|---|---|---|---|---|
| 无 SP | $$X$$ 完整，每卡一份（$$sbh$$） | 直接进 | **all-reduce** | 完整 |
| 有 SP | $$X_i$$，每卡 $$1/t$$ 的序列（$$sbh/t$$） | **all-gather** 拼回完整序列 | **reduce-scatter**：归约的同时按序列切开 | 每卡 $$1/t$$ |

Table: 有无 SP 时层边界的通信

通信量：一次 all-gather $$\approx S$$ 加一次 reduce-scatter $$\approx S$$，等于一次 all-reduce 的 $$\approx 2S$$——**分文未加**。反向对称（all-gather 的反向是 reduce-scatter，reduce-scatter 的反向是 all-gather）。收益是那 $$10sbh$$ 也被 $$N_t$$ 均分，一层的激活变成 $$\frac{sbh}{N_t}(34 + 5as/h)$$，整层都被切了。因为不花钱，Megatron 里 SP 总是随 TP 一起开（`--sequence-parallel`），torchtitan 的 TP 也默认带 SP。它顺带还改变了 PP 的载荷：层边界处的张量现在是 $$sbh/N_t$$ 而不是 $$sbh$$，Megatron `megatron/core/pipeline_parallel/schedules.py` 的 `get_tensor_shapes()` 在 `sequence_parallel` 打开时把序列长除以 TP 大小，正是这一点。

### 6. 两种写法

PyTorch 用 DTensor 声明每个张量怎样分布，通信**从布局推导出来**：输出从「按列切」变成「完整」，框架就自动插入一次 all-reduce。Megatron 则是手写的，$$f$$、$$g$$ 和 SP 的两种通信各是一个 `autograd.Function`。类名见[第八章的源码位置](#3-本篇涉及的源码位置)，实现见[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)与[《torchtitan》](/torchtitan-architecture-and-source-guide.html)。

## 四、上下文并行

### 1. 为什么 TP/SP 还不够

TP + SP 把一层的激活切成 $$1/N_t$$，但 $$N_t \le 8$$。序列变长时，激活随 $$s$$ 线性增长，注意力的计算量随 $$s^2$$ 增长。以 405B、$$s = 131072$$、TP = 8、126 层分成 16 个 stage 为例，算一张卡上的激活：

- **不重计算**：每层 $$34sbh/8 = 9.1$$ GB，每个 stage 约 8 层，一个 micro-batch 就要 73 GB。
- **全量重计算**：每层只留输入，$$2sbh/8 = 0.54$$ GB。但流水线里最多有 16 个 micro-batch 同时没做完（第五章），$$8 \times 16 \times 0.54 \approx 69$$ GB，加上 13 GB 常驻状态，仍然超过 80 GB。

需要一个能超过 8、能跨节点的维度来切序列，这就是**上下文并行**（CP）。

CP 与 SP 的区别：SP 只切层边界处那些逐 token 的算子，注意力本身仍在完整序列上算（all-gather 拼回来了）；CP 把**注意力本身**也沿序列切开，每张卡只持有 $$s/N_c$$ 个 token 的 Q/K/V，全程不拼回完整序列。困难在于注意力不是逐 token 的：每个 query 要看到全部 key/value。两种做法解决这个困难。

### 2. Ring Attention：K/V 沿环流动

Ring Attention（Liu et al. 2023）让每张卡固定持有自己那块 Q，把 K/V 块沿环传递：第 $$j$$ 步用来自第 $$(i-j) \bmod N_c$$ 张卡的 K/V 块算一个局部注意力，同时把手上的 K/V 块发给下一张卡、接收上一张卡的。$$N_c - 1$$ 步后每块 Q 看过了全部 K/V；局部结果用 online-softmax 的方式合并（与 FlashAttention 分块的合并方式相同）。

局部结果怎样合并？softmax 的麻烦在分母：$$\text{softmax}(s)_j = e^{s_j} / \sum_k e^{s_k}$$，要看过全部 key 才知道，而每张卡一次只看到一块。办法是每块只记三个数：

- $$m$$：本块的最大分数，防溢出用。
- $$l = \sum e^{s_k - m}$$：分母的部分和。
- $$\text{acc} = \sum e^{s_k - m} v_k$$：分子的部分和。

两块合并时，各自的 $$l$$、$$\text{acc}$$ 乘上 $$e^{m_i - m_{\text{new}}}$$，对齐到同一个最大值再相加。**例子**：一个 query、四个 key 分两块，分数 $$s = [1, 0 \mid 2, 0]$$，$$v_1..v_4 = (1,0), (0,1), (1,1), (2,0)$$：

| | 块 1（key 1, 2） | 块 2（key 3, 4） | 合并（$$m = \max(1, 2) = 2$$，块 1 乘 $$e^{1-2} = 0.368$$） |
|---|---|---|---|
| $$m$$ | 1 | 2 | 2 |
| $$l = \sum e^{s - m}$$ | $$e^0 + e^{-1} = 1.368$$ | $$e^0 + e^{-2} = 1.135$$ | $$1.368 \times 0.368 + 1.135 = 1.639$$ |
| $$\text{acc} = \sum e^{s - m} v$$ | $$(1.000, 0.368)$$ | $$(1.271, 1.000)$$ | $$(1.000, 0.368) \times 0.368 + (1.271, 1.000) = (1.639, 1.135)$$ |
| 输出 $$\text{acc} / l$$ | | | $$(1.000, 0.693)$$ |

Table: 两块 softmax 统计量的合并

对照一次算完的完整 softmax：$$e^s = (2.718, 1, 7.389, 1)$$，分母 $$12.107$$，权重 $$(0.225, 0.083, 0.610, 0.083)$$，输出 $$0.225(1,0) + 0.083(0,1) + 0.610(1,1) + 0.083(2,0) = (1.000, 0.693)$$——完全一致（合并后的 $$l = 1.639$$ 正是 $$12.107 / e^2$$）。分块的顺序、块数都不影响结果，所以 K/V 块可以按环上任何顺序到达。

**亲手验证**（`02_parallelism_toys.py ring`，或别名 `cp`）：8 个 token 切到 4 个进程，每个进程持自己那 2 个 token 的 Q/K/V，用 `dist.isend` / `dist.recv` 把 K/V 块沿环传 3 步，每收到一块就按上表合并一次：

```text title="Ring Attention toy：每步每卡用的 K/V 块"
序列 8 个 token，4 张卡各 2 个；每步每卡用的 K/V 块（第一个数是本卡的）：
  卡 0: K/V 块 [0, 3, 2, 1]
  卡 1: K/V 块 [1, 0, 3, 2]
  卡 2: K/V 块 [2, 1, 0, 3]
  卡 3: K/V 块 [3, 2, 1, 0]
Ring 4 步合并后与完整注意力的最大误差（各卡）: ['6.0e-08', '1.2e-07', '3.0e-07', '1.2e-07']
```

每一列四张卡用的块各不相同——同一时刻环上四个 K/V 块都在被用，没有一张卡在等；这就是下图右半那张表。

![Ring Attention：K/V 块沿环传递的四步](/img/in-post/parallelism-ring-attention.svg)

把它缩小到 4 张卡各持 1 个 token，就能看清每一步的数值。每张卡用三个数记录进度：见过的最大分数 $$m$$、分母 $$l$$、加权和 $$O$$，收到新的 K/V 块就按前面的表合并一次，最后输出 $$O / l$$。这里带因果 mask，所以卡 0 只需要算 1 块，卡 3 要算满 4 块：

{% include anim.html name="parallelism-ring-attention-steps" title="Ring Attention 逐步演示：4 张卡各 1 个 token，带因果 mask" %}

通信是**点对点的 send/recv**，每步传一个 K/V 块。每卡每层：前向接收 $$N_c - 1$$ 个 K/V 块；反向再接收一遍 K/V（重算局部注意力需要）并传递累积的 dK/dV，约为前向的两倍。每个 K/V 块的大小是 $$\frac{s}{N_c} \cdot b \cdot 2 \cdot h_{kv} \cdot 2$$ 字节（K 和 V 各一份，$$h_{kv}$$ 是 K/V 的总维度：MHA 下等于 $$h$$，GQA 下是 $$\text{kv\_heads} \times \text{head\_dim}$$；再有 TP 时除以 $$N_t$$）。合计：

$$
V_{\text{ring}} \approx 3\,(N_c - 1)\cdot\frac{s\,b}{N_c}\cdot 2h_{kv}\cdot 2 \;\approx\; 12\,s\,b\,h_{kv}\ \text{字节／层}
$$

注意这个量**与 $$N_c$$ 几乎无关**：不论切成几份，每张卡都要把整个序列的 K/V 看一遍。它的好处在别处：通信是点对点、可以与当前块的注意力计算完全重叠（算第 $$j$$ 块时收第 $$j+1$$ 块），只要一块的注意力计算时间大于一块 K/V 的传输时间。所以 Ring Attention 可以跨节点、$$N_c$$ 可以很大。

同样是切序列，还有一种更简单的做法：不走环，前向一次 **all-gather** 收齐全部 K/V，反向把 dK/dV **reduce-scatter** 回去，每卡每层约 $$8\,s\,b\,h_{kv}$$ 字节（$$2(N_c - 1)$$ 个 K/V 块）。它比 Ring 少搬一遍 K/V，但注意力要等 K/V 到齐才能开始，通信露在关键路径上。

因果 mask 下还要平衡负载：靠后的 Q 块要看更多的 K/V 块。把序列切成 $$2N_c = 8$$ 块（$$N_c = 4$$），块 $$j$$ 的 Q 要看 K/V 块 $$0..j$$，工作量是 $$j + 1$$。标准做法是**头尾配对**，第 $$i$$ 张卡拿第 $$i$$ 块和第 $$2N_c - 1 - i$$ 块：

| 分配方式（工作量，单位是 K/V 块） | 卡 0 | 卡 1 | 卡 2 | 卡 3 | 最忙 / 最闲 |
|---|---|---|---|---|---|
| 顺序分配 | {0, 1} = 1 + 2 = 3 | {2, 3} = 7 | {4, 5} = 11 | {6, 7} = 15 | 5 |
| 头尾配对 | {0, 7} = 1 + 8 = 9 | {1, 6} = 9 | {2, 5} = 9 | {3, 4} = 9 | 1（全部相等） |

Table: 因果 mask 下 CP 两种分配方式的负载

### 3. Ulysses：按头 all-to-all

DeepSpeed-Ulysses（Jacobs et al. 2023）换一个思路：注意力对**头**是独立的。每张卡持有 $$s/N_c$$ 个 token 的全部头，算 Q/K/V 投影后做一次 **all-to-all**，变成持有全部 $$s$$ 个 token 的 $$a/N_c$$ 个头——这时每张卡可以对自己的头做完整的、不需要任何通信的注意力；算完再 all-to-all 回到按序列切的布局，进输出投影。

![Ulysses：all-to-all 把按序列切换成按头切](/img/in-post/parallelism-ulysses-all-to-all.svg)

前向四次 all-to-all（Q、K、V、O），反向四次，每次载荷是一个激活张量 $$\frac{s}{N_c} b h$$（MHA）：

$$
V_{\text{ulysses}} \approx 8\cdot\frac{N_c - 1}{N_c}\cdot\frac{s\,b\,h}{N_c}\cdot 2 \;\approx\; \frac{16\,s\,b\,h}{N_c}\ \text{字节／层}
$$

GQA 下 K、V 两次的载荷只有 $$h_{kv}$$ 宽，8 次里有 4 次变小，总量是 $$\approx 8\,sb(h + h_{kv})/N_c$$ 字节／层。

与 Ring 相反，Ulysses 的通信量随 $$N_c$$ **下降**——$$N_c$$ 越大每卡持有的序列越短，all-to-all 搬的就越少。但它有一个硬约束：$$N_c$$ 不能超过头数（GQA 下是 K/V 头数，否则要复制 K/V 头），而且 all-to-all 在关键路径上、$$N_c(N_c-1)$$ 条流同时打满链路，跨节点时对网络的压力比 ring 的点对点大得多。

`02_parallelism_toys.py ulysses` 把这个转置真跑一遍：8 个 token、4 个头，4 个进程各持 2 个 token 的全部头；`all_to_all_single` 按第 0 维均分，发送缓冲区第 $$j$$ 段装的是"发给进程 $$j$$ 的那个头的本卡 token"，接收缓冲区第 $$j$$ 段就是进程 $$j$$ 发来的本卡头：

```text title="Ulysses toy 的输出：all-to-all 前后的形状与误差"
按序列切 [2, 4, 4] → all-to-all → 按头切 [8, 1, 4]（本卡 1 个头、全部 token）→ all-to-all 回 [2, 4, 4]
Ulysses 与单进程完整注意力的最大误差（各卡）: ['0.0e+00', '0.0e+00', '0.0e+00', '0.0e+00']
```

误差是 0：注意力逐头独立，换的只是"哪个头在哪张卡上算"，求和顺序都与单进程一致。

### 4. 两者对比与 GQA 的影响

| | Ring Attention | Ulysses |
|---|---|---|
| 切的状态 | Q/K/V/激活 沿 $$s$$ 切 $$1/N_c$$ | 同，但注意力内部临时按头切 |
| 通信形态 | send/recv 环，$$N_c - 1$$ 步 | all-to-all，每层 4 + 4 次 |
| 每卡每层通信量（字节，bf16） | $$\approx 12\, s b h_{kv}$$（与 $$N_c$$ 无关） | $$\approx 8\, s b (h + h_{kv}) / N_c$$，MHA 下是 $$16\, s b h / N_c$$ |
| 能否重叠 | 是（与分块注意力计算流水） | 否（关键路径） |
| $$N_c$$ 上限 | 无 | ≤ 头数（GQA：≤ K/V 头数） |
| 与 TP 组合 | K/V 块再除以 $$N_t$$ | 头数再除以 $$N_t$$，上限更紧 |

Table: Ring Attention 与 Ulysses 的对比

GQA 改变了两者的比较。MHA 下 $$h_{kv} = h$$，Ring 每层 $$12sbh$$ 对 Ulysses 的 $$16sbh/N_c$$，$$N_c = 8$$ 时 Ring 多搬 6 倍。Llama 3 405B 有 128 个头、8 个 K/V 头，$$h_{kv} = h/16$$：Ring 缩到 $$0.75\,sbh$$，Ulysses 是 $$8.5\,sbh/N_c$$，$$N_c = 8$$ 时 1.06 sbh、$$N_c = 16$$ 时 0.53 sbh，两者已经是同一量级。

真正排除 Ulysses 的是头数上限：8 个 K/V 头先被 TP = 8 分完，每张卡只剩 1 个，$$N_c$$ 不能再大于 1（除非复制 K/V 头）。所以 GQA + TP 的大模型只能在"注意力内部不换布局"的做法里选：Ring，或者 all-gather K/V。Llama 3 论文选的是后者：先 all-gather K 和 V，再用本卡的 Q 块算注意力。论文承认这段通信露在关键路径上，理由有两条：更容易支持文档 mask 之类不同形状的注意力 mask；GQA 下 K/V 很小，注意力的计算又随 $$s^2$$ 增长，all-gather 的时间可以忽略。CP 收成一行：**切激活（含注意力）；每层字节数 Ring $$\approx 12sbh_{kv}$$、all-gather K/V $$\approx 8sbh_{kv}$$、Ulysses $$\approx 8sb(h + h_{kv})/N_c$$；可跨节点；Ring 可重叠，另两种不可；长序列必需**。

对后面的组合，有一点要记住：**CP 的各卡持有同一份参数的副本，梯度要在 DP × CP 上归约**。PyTorch 的 CP 是实验 API，用 `context_parallel()` 把 SDPA 换成 ring 版本；Megatron 的在 Transformer Engine 的注意力内核里，位置见[第八章](#3-本篇涉及的源码位置)。

## 五、流水线并行

### 1. 按层切，用 micro-batch 填满

流水线并行把 $$L$$ 层切成 $$N_p$$ 段（stage），每段放在一组卡上，激活按顺序从 stage 0 流到 stage $$N_p - 1$$，梯度反向流回。状态上它与 TP 一样干净：参数、梯度、优化器状态都被切成 $$1/N_p$$，不需要通信来维持；激活方面，每张卡只持有自己 stage 的层的激活。通信只有 stage 边界处的激活（前向）与激活的梯度（反向），是**点对点** send/recv，载荷是一个层边界处的张量（$$sbh$$，有 SP 时 $$sbh/N_t$$）——所有并行维度里最小的通信量，而且不在关键路径上（下面讲的调度就是为了让它不在）。

代价是一个新的东西：**气泡**。一个 batch 从 stage 0 进入到 stage $$N_p - 1$$ 出来之前，后面的 stage 没事可做；反向同理。把 batch 切成 $$m$$ 个 micro-batch 依次送入，让不同 stage 同时处理不同的 micro-batch，才能填满流水线。

PP 的机制本身很短，可以先亲手跑一遍再看调度（`02_parallelism_toys.py pp`）：4 层各放一个进程、4 个 micro-batch，前向 `recv` 上一 stage 的激活 → 算自己这层 → `send` 给下一 stage；反向 `recv` 下一 stage 传回的激活梯度 → `backward` 累积到本层权重 → 把对输入的梯度 `send` 回上一 stage。GPipe 顺序（先做完 4 个前向再做 4 个反向）：

- 4 stage × 4 micro-batch，GPipe 调度；各 stage 权重梯度与单卡的最大误差: ['2.4e-07', '2.4e-07', '2.4e-07', '1.5e-08']
- 每个 stage 只保存了自己那一层的参数与 4 个 micro-batch 的输入激活（反向要用）

第二条要留意：反向要用前向的输入激活，所以 stage 0 在开始第一个反向之前，手里攥着全部 4 个 micro-batch 的激活。这就是 GPipe 的显存问题，1F1B 要解决它。

### 2. GPipe 与气泡率 (p − 1)/m 的推导

记 $$p = N_p$$，每个 micro-batch 在一个 stage 上前向耗时 $$t_f$$、反向 $$t_b$$（通常 $$t_b \approx 2t_f$$）。GPipe（Huang et al. 2019）的调度是先把 $$m$$ 个 micro-batch 的前向全部做完，再做全部反向。下图上半是 $$p = 4$$、$$m = 4$$ 的时间表，横轴是时间，每行一个 stage，F 是前向、B 是反向（这里反向按 2 倍时长画）。两头各有 $$p - 1$$ 格空白，就是气泡：

![GPipe 与 1F1B 的流水线时间表](/img/in-post/parallelism-pipeline-gpipe-vs-1f1b.svg)

看任何一个 stage：它做了 $$m$$ 次前向和 $$m$$ 次反向，有用时间 $$m(t_f + t_b)$$。但整条流水线从第一个前向开始到最后一个反向结束的总时间，等于 stage 0 的时间线长度：前向阶段最后一个 micro-batch 要在 stage $$p-1$$ 做完，stage 0 才能开始反向，中间 stage 0 空等 $$(p-1)t_f$$；反向阶段对称，空等 $$(p-1)t_b$$。所以：

$$
T_{\text{total}} = m(t_f + t_b) + (p-1)(t_f + t_b), \qquad
\frac{T_{\text{bubble}}}{T_{\text{ideal}}} = \frac{(p-1)(t_f+t_b)}{m(t_f+t_b)} = \frac{p-1}{m}
$$

气泡占**总时间**的比例是 $$\frac{p-1}{m + p - 1}$$。$$p = 16$$、$$m = 16$$ 时是 48%——一半时间在等；要把它压到 10% 以下需要 $$m \ge 9(p-1) = 135$$。**气泡率只与 $$p$$ 和 $$m$$ 有关，与模型大小、卡的快慢无关**，这是 PP 的根本约束：$$m$$ 由 global batch 除以 $$N_d$$ 再除以 micro-batch 大小决定，不能随意加大；$$p$$ 由显存决定，不能随意减小。

把 $$\frac{p-1}{m}$$ 画出来（纵轴是相对理想时间的倍数）：三条实线是 $$p = 4, 8, 16$$，同色的虚线是 interleaved $$v = 2$$ 的 $$\frac{p-1}{2m}$$——同一个 $$m$$ 上虚线正好是实线的一半：

![流水线气泡率随 micro-batch 数的变化](/img/in-post/parallelism-bubble-rate.svg)

`02_parallelism_toys.py bubble` 把正文用到的几组 $$p$$、$$m$$、$$v$$ 都算了一遍：

```text title="bubble toy 的输出：气泡占总时间的比例"
气泡率（占总时间，t_b = t_f）：(p-1)/(v·m + p - 1)
  p    m   v GPipe/1F1B interleaved
  4    4   1      42.9%       42.9%
  4    8   1      27.3%       27.3%
  8    8   1      46.7%       46.7%
  8   16   1      30.4%       30.4%
 16   16   1      48.4%       48.4%
 16   16   8      48.4%       10.5%
 16  135   1      10.0%       10.0%
 16   32   8      31.9%        5.5%
```

$$p = 16$$、$$m = 16$$ 的 48% 与 $$m = 135$$ 的 10% 就是上面的结论。$$v = 8$$ 的两行是第 4 节的 interleaved，对应 Llama 3 405B：16384 卡时 $$m = 16$$，10.5%；8192 卡时 $$m = 32$$，5.5%。

### 3. 1F1B：不减气泡，减显存

GPipe 的另一个问题是显存：stage 0 在开始反向前要保存全部 $$m$$ 个 micro-batch 的激活。1F1B（PipeDream-Flush，Narayanan et al. 2021）在进入稳态后交替做一次前向、一次反向，让每个 micro-batch 的激活尽早被反向消费掉。上图下半就是 $$p = 4$$、$$m = 8$$ 的 1F1B 时间表（反向按等长画，便于看清交替）。

气泡的总量没有变（仍是前向填充 $$p-1$$ 格、反向排空 $$p-1$$ 格，$$\frac{p-1}{m}$$），但任一时刻每个 stage 在途的 micro-batch 数不超过 $$p$$（stage $$i$$ 是 $$p - i$$），激活显存从 $$O(m)$$ 降到 $$O(p)$$，与 $$m$$ 无关——这让 $$m$$ 可以放大去压气泡。1F1B 是所有生产框架的默认调度。

Megatron 的 `forward_backward_pipelining_without_interleaving()` 里，stage $$i$$ 先发 $$p - i - 1$$ 个前向（`num_warmup_microbatches`），然后每轮一前一反，最后做完剩下的 $$p - i - 1$$ 个反向。在途数就是它的 `input_tensors` 列表长度：前向 `append`、反向 `pop(0)`。下面把 $$p = 4$$、$$m = 8$$ 的 22 个时隙逐段排开，每个 stage 下面一行是在途数：

{% include anim.html name="parallelism-strategies-which-state-to-shard-1f1b-steps" title="1F1B 逐时隙推进与每个 stage 在途激活数的逐步演示（p = 4、m = 8，反向按等长画）" %}

> [!NOTE] 读 PyTorch 打印的 1F1B 调度表
> PyTorch 2.16.0 的 `Schedule1F1B` 能打印自己的调度表，最后一个 rank 的前向会从 F1 编到 F4，而不是 F0 到 F3。这是生成表格的代码差了一格：它的 warm-up 前向数是 0，计数器在稳态循环里先加 1 再写入。真正执行的 `_step_microbatches()` 从 0 数起，不受影响。

### 4. Interleaved 1F1B：用更多 stage 换更小的气泡

气泡 $$(p-1)(t_f + t_b)$$ 里的 $$t_f$$、$$t_b$$ 是**一个 stage** 的前向 / 反向时间。如果把每张卡上的层再切成 $$v$$ 段（virtual stage / model chunk），让流水线有 $$pv$$ 个 stage、每张卡轮流负责其中 $$v$$ 个不相邻的 stage，那么每个 stage 只有原来 $$1/v$$ 的层，$$t_f$$、$$t_b$$ 缩小 $$v$$ 倍，而填充和排空的格数由卡数 $$p$$ 决定不变：

$$
\frac{T_{\text{bubble}}}{T_{\text{ideal}}} = \frac{(p-1)(t_f + t_b)/v}{m(t_f + t_b)} = \frac{p-1}{v\,m}
$$

$$p = 2$$ 张卡、$$v = 2$$，共 4 个 stage，卡 0 持 stage {0, 2}、卡 1 持 stage {1, 3}（上标是 stage 编号，同一个 micro-batch 在两张卡之间往返两次）。$$m$$ 取 4（$$m = 2$$ 时全是 warm-up 和 cool-down，没有稳态）。顺序按 Megatron 的 `get_schedule_table()` 与 `get_pp_rank_microbatches()`：micro-batch 每 $$p$$ 个一组，组内先走完 chunk 0 再走 chunk 1；卡 $$r$$ 先发 $$(p - r - 1) \times 2 + (v - 1) \times p$$ 个前向（卡 0 四个、卡 1 两个），之后一前一反；反向沿用同一顺序，但 chunk 倒过来，先 stage 2 后 stage 0。每格是一个 chunk 的前向或反向，按依赖最早开始排：

| 时间 → | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 卡 0 | F0⁰ | F1⁰ | F0² | F1² | F2⁰ | B0² | F3⁰ | B1² | F2² | B0⁰ | F3² | B1⁰ | · | B2² | · | B3² | B2⁰ | B3⁰ |
| 卡 1 | · | F0¹ | F1¹ | F0³ | B0³ | F1³ | B1³ | F2¹ | B0¹ | F3¹ | B1¹ | F2³ | B2³ | F3³ | B3³ | B2¹ | B3¹ | · |

Table: Interleaved 1F1B 的时间表

每张卡 16 格里只有 2 格气泡。不交错时一格整段等于这里的两格，气泡是 4 格，两者之比正是 $$\frac{p-1}{m}$$ 与 $$\frac{p-1}{vm}$$ 之比：

{% include anim.html name="parallelism-strategies-which-state-to-shard-interleaved-steps" title="Interleaved 1F1B 中 micro-batch 在两张卡之间往返的逐步演示（p = 2、v = 2、m = 4）" %}

代价有三项：

1. stage 边界从 $$p - 1$$ 个变成 $$pv - 1$$ 个，PP 的点对点通信量乘以 $$v$$。
2. 调度更复杂。
3. 每张卡在途的激活也多了：上例卡 0 最多攥着 5 份半段的激活，不交错时是 2 份整段，合 4 份半段。

Megatron 的 `--num-layers-per-virtual-pipeline-stage` 就是这个 $$v$$。$$p = 16$$、$$m = 16$$、$$v = 8$$ 时气泡从 48% 降到 10.5%。

### 5. Zero-bubble：把反向拆成两半

反向其实是两件事：

- **B**：对**输入**求梯度。上一个 stage 在等它。
- **W**：对**权重**求梯度。谁都不等它，优化器步骤之前算完就行。

1F1B 把两者绑在一起，上一个 stage 要多等一个 W。Qi et al. 2023 把它们拆开：B 做完立刻往前传，W 推后，填进原本的空格里。下图是 3 张卡、4 个 micro-batch，F、B、W 各占一格：

![1F1B 与 zero-bubble 的时间表：B 与 W 绑在一起时共 18 格、每张卡空 6 格；拆开后共 14 格、每张卡空 2 格](/img/in-post/parallelism-strategies-which-state-to-shard-zero-bubble.svg)

**说明**：

- 红箭头是 micro-batch 0 的梯度往前传。上半图每往前传一张卡要 2 格，下半图只要 1 格，卡 0 早 2 格开始反向。
- 越靠后的卡，W 推得越晚：卡 0 做完 B 就做 W，卡 1 晚一个 micro-batch，卡 2 晚两个。推后的 W 正好填进尾部的空格。
- 每张卡做的都是 12 格，空等从 6 格降到 2 格，正好 1/3。
- 激活要等 W 做完才能释放。1F1B 三张卡在途的 micro-batch 最多是 3、2、1 个，下半图是 3、3、3 个。靠后的卡多占了，但最多的那张卡没有变多。

这个调度叫 ZB-H1，峰值显存与 1F1B 相同，气泡减到约三分之一。同一条思路还有几种变体：

- **ZB-H2**：再把优化器步骤的同步点后移，理论上零气泡，代价是激活显存更高。
- **ZB-V**：每张卡放两个 stage，卡 $$i$$ 持 stage $$i$$ 和 $$2p - 1 - i$$。F、B、W 一样长时零气泡。
- **DualPipe**（DeepSeek-V3）：两个方向的数据在流水线上同时流动，用双份参数换更多的重叠机会。

这些调度不改变 PP 的状态放置与通信总量（DualPipe 的双份参数除外），只改变时间轴上的排列。

### 6. 通信量与链路

PP 的通信量是所有维度里最小的：每个 micro-batch 在每个 stage 边界前向传一个 $$sbh/N_t$$（有 SP）的张量、反向传一个同样大小的梯度。Llama 3 405B、$$N_t = 8$$：一个张量 33.5 MB，16 个 micro-batch、前向 + 反向，每卡每 step **1.07 GB**，约是 TP 的 1/220。它又是点对点、不在关键路径上（在 1F1B 稳态下 stage $$i$$ 发出前向激活后立即开始做一个反向，接收方也有自己的活干），所以它是最适合放在跨节点链路上、甚至跨机柜链路上的维度。PP 收成一行：**切参数、梯度、优化器状态、激活（按层）；每 step $$2m \cdot sbh/N_t$$；IB；可重叠；气泡率 $$(p-1)/(vm)$$ 要求 $$m \gg p$$**。

### 7. 两种写法

PyTorch 把每种调度做成一个类，展开成一张按时间步排列的动作表再逐步执行；Megatron 用过程式的函数，1F1B 和 interleaved 各一个。对照见[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)，类名见[第八章](#3-本篇涉及的源码位置)。

## 六、专家并行

### 1. MoE 的状态形态

MoE 把每层的 FFN 换成 $$E$$ 个专家，每个 token 由路由器选 $$k$$ 个（通常 $$k = 1$$ 或 2）专家处理。参数量随 $$E$$ 线性增长，但每个 token 的计算量只与 $$k$$ 有关——这是 MoE 的全部吸引力，也是它的状态形态与 dense 模型的全部差别：**参数很多、每个参数被很少的 token 用到**。

对放置来说这意味着：专家参数不能像 dense 参数那样靠 TP 切——一个专家的 FFN 矩阵本来就不大（与 dense 的 FFN 同尺寸），切成 8 份每份的 GEMM 太小、效率差；也不适合完全靠 ZeRO-3 切——每层前向要 all-gather 全部 $$E$$ 个专家的参数，但每张卡的 token 只用其中 $$k$$ 个。自然的方案是**专家并行**：

- 把 $$E$$ 个专家分到 $$N_e$$ 张卡上，每卡 $$E/N_e$$ 个。
- 专家参数、梯度、优化器状态各切 $$1/N_e$$，不需要通信维持。
- 非专家部分（注意力、embedding）在 EP 组内是复制的，仍靠 DP/ZeRO 或 TP 切。

### 2. 一个 token 的旅程：路由 → dispatch → 专家 → combine

一个 MoE 层在 EP 下的完整流程，用最小的例子走一遍：$$N_e = 2$$ 张卡、$$E = 4$$ 个专家（卡 0 持 E0、E1，卡 1 持 E2、E3）、每卡 3 个 token、$$k = 1$$（每个 token 只去一个专家，便于看清；$$k = 2$$ 时每个 token 复制两份，其余不变）。

![EP 的 dispatch 与 combine：token 送到专家所在的卡再送回](/img/in-post/parallelism-ep-dispatch-combine.svg)

| 步 | 做什么 | 例子里发生了什么 | 通信 |
|---|---|---|---|
| ① 路由 | 一个小线性层给每个 token 对 $$E$$ 个专家打分，softmax 后取 top-$$k$$，记下专家编号与权重 | 卡 0：$$t_0 \to E2,\ t_1 \to E0,\ t_2 \to E3$$；卡 1：$$t_3 \to E1,\ t_4 \to E2,\ t_5 \to E0$$ | 无（路由器权重每卡一份） |
| ② 按目标卡排序 | 专家编号 ÷ 每卡专家数 = 目标卡；把 token 按目标卡排好，数出"发给每张卡几个" | 卡 0 发给 [卡 0, 卡 1] = [1, 2]；卡 1 发给 [2, 1] | 先交换一次这些计数（几个整数），双方才知道要收多少 |
| ③ dispatch | 一次 all-to-all：第 $$i$$ 卡发给第 $$j$$ 卡的那段 token 到达第 $$j$$ 卡 | 卡 0 收到 $$t_1, t_3, t_5$$；卡 1 收到 $$t_0, t_2, t_4$$ | **all-to-all**，载荷 = 本卡 token 数 × $$k$$ × $$h$$ |
| ④ 本地专家计算 | 收到的 token 再按专家分组，每个专家对自己那批做一个 FFN（两个 GEMM + 激活） | 卡 0：E0 ← {$$t_1, t_5$$}，E1 ← {$$t_3$$}；卡 1：E2 ← {$$t_0, t_4$$}，E3 ← {$$t_2$$} | 无 |
| ⑤ combine | 第二次 all-to-all，split 与 ③ 互换，结果回到 token 原来的卡与原来的位置 | $$t_0$$ 的结果从卡 1 回到卡 0 的第 0 个位置 | **all-to-all**，载荷同 ③ |
| ⑥ 加权求和 | $$k$$ 份结果按路由权重相加，再加残差 | $$k = 2$$ 时若 $$t_0$$ 选了 E2（0.62）与 E0（0.28）：$$y_0 = 0.62\,E2(x_0) + 0.28\,E0(x_0)$$ | 无 |

Table: 一个 token 在 MoE 层的旅程

④ 里每个专家的 GEMM 都很小（例子里 1–2 个 token；真实训练里每专家几十到几千个 token），所以实现上把一张卡上所有专家的 GEMM 打包成一个 **grouped GEMM**（一次 kernel 启动、按段处理），而不是逐个专家发 kernel——这是 MoE 的算力效率问题，本篇不展开。

**反向**走完全相同的路、方向相反：损失对 $$y$$ 的梯度经过 ⑥ 的加权 → 经 ⑤ 的反向（一个 dispatch 形状的 all-to-all）回到专家所在的卡 → 专家的两个 GEMM 反向，得到**专家权重的梯度**（只在持有它的卡上，不需要任何归约——与 TP 一样"免费"）与对输入的梯度 → 经 ③ 的反向（一个 combine 形状的 all-to-all）回到 token 原来的卡。所以每层前向 2 次、反向 2 次 all-to-all，与 TP 的 2 + 2 次 all-reduce 对称。all-to-all 的反向是"split 互换的 all-to-all"这件事，本章第 7 节的代码里就是十行。

### 3. all-to-all 通信量

每层前向两次 all-to-all，反向再两次。每次的载荷是本卡的 token 数 × $$k$$ × $$h$$（每个 token 被复制 $$k$$ 份），其中 $$\frac{N_e - 1}{N_e}$$ 要出卡（剩下 $$1/N_e$$ 的专家碰巧在本卡）：

$$
V_{\text{EP}} \approx 4 \cdot \frac{N_e - 1}{N_e}\cdot \frac{s\,b}{N_c}\cdot k\,h \cdot 2\ \text{字节／层}
$$

**例子**：$$h = 8192$$、bf16，一个 token 的隐藏向量是 $$8192 \times 2 = 16$$ KB，$$k = 2$$ 时 dispatch 发 32 KB、combine 收 32 KB，反向再来一遍。8192 个 token、$$N_e = 8$$：每层每卡 $$4 \times 7/8 \times 8192 \times 32\ \text{KB} \approx 0.9$$ GB。

与 TP 每层的 $$8sbh$$ 个元素量级相同（$$k = 2$$ 时正好相等），但形态完全不同：TP 的 all-reduce 是环状流水化的、每步只与邻居通信；all-to-all 是 $$N_e(N_e - 1)$$ 条独立的流同时发生，跨节点时同时压满所有网卡，没有环可以借力。它也在关键路径上——专家的 GEMM 要等 token 到齐。所以 EP 与 TP 一样偏爱节点内，但它比 TP 更能容忍跨节点（可以按专家分块流水化，第 5 节），而 $$N_e$$ 常常需要大于 8（专家数 64 到 256 时每卡只放几个专家才划算）。

### 4. 负载不均：通信与计算的双重代价，容量因子与辅助损失

上面的通信量假设 token 均匀分到各专家。路由器不保证这一点：热门专家收到的 token 可能是平均值的几倍。不均衡在两个地方付费：

- **通信**：all-to-all 的每卡时间由**收到最多 token 的那张卡**决定，其余卡等它；不均衡度 $$\rho$$（最忙的卡的负载 / 平均负载）直接乘在通信时间上。
- **计算**：最忙的专家所在的卡要算 $$\rho$$ 倍的 GEMM，同一 step 内其他卡等它——这是一个结构性的 straggler，每层都发生。

有多不均？本章第 7 节的 toy（8 个专家、$$k = 2$$、随机初始化的路由器、64 个 token）跑出来是：

```text title="MoE toy 的负载不均：各进程与各专家收到的 token 数"
各进程收到的 token 数: [42, 32, 13, 41]   平均 32，最忙 / 平均 = ρ = 1.31
每个专家收到的 token 数: [21, 21, 19, 13, 12, 1, 19, 22]   平均 16
```

一个专家只收到 1 个 token、另一个 22 个——这是**未经训练**的路由器的典型状态，也是为什么下面两种手段几乎总是打开的。

**容量因子**（capacity factor）给每个专家设一个上限 $$C$$，超出的 token 被丢弃（不经过专家，只走残差）或溢出到次选专家：

$$
C = \left\lceil \text{CF} \times \frac{T \cdot k}{E} \right\rceil,\qquad
\text{例：}\ T = 64,\ k = 2,\ E = 8,\ \text{CF} = 1.25 \ \Rightarrow\ C = \lceil 1.25 \times 16 \rceil = 20
$$

$$T k / E$$ 是"完全均匀时每个专家该收到几个"（例子里 16），CF 是容许超出的倍数。上面那组负载里 21、21、22 三个专家超过 20，各丢 1–2 个 token。代价是训练信号被截断：被丢的 token 这一层等于没学；好处是通信与计算的上界确定了，buffer 可以预分配。

**辅助损失**（load balancing loss）从根上让路由器均匀。记 $$f_e$$ 为路由到专家 $$e$$ 的 token 比例，$$P_e$$ 为路由器给专家 $$e$$ 的平均概率，Switch Transformer 的辅助损失是：

$$
\alpha E \sum_e f_e P_e
$$

- 两者都均匀（都是 $$1/E$$）时取最小值 $$\alpha$$。某个专家既常被选中，又被给了高概率，它就变大。
- 它与主目标冲突，有时最好的专家就该多干活，所以 $$\alpha$$ 很小，在 $$10^{-2}$$ 量级。
- DeepSeek-V3 不用辅助损失：给每个专家一个可调的偏置，加到路由分数上，负载高就调低，不进梯度。

EP 收成一行，通信量要带上 $$\rho$$：**切专家的参数、梯度、优化器状态与路由后的激活；每层 $$4 \cdot \rho \cdot \frac{sb}{N_c} k h$$ 个元素；all-to-all；不可重叠（可分块流水）；尽量节点内，负载均衡是前提**。

### 5. 分块流水：把 all-to-all 藏进专家计算

本章第 3 节说 all-to-all 在关键路径上——专家要等 token 到齐。但"到齐"可以是分批的：把本卡的 token 切成几块，第 0 块在算专家时第 1 块正在路上：

| 时间 → | $$t_0$$ | $$t_1$$ | $$t_2$$ | $$t_3$$ | $$t_4$$ |
|---|---|---|---|---|---|
| dispatch（通信） | 块 0 | 块 1 | 块 2 | 块 3 | |
| 专家 GEMM（计算） | | 块 0 | 块 1 | 块 2 | 块 3 |
| combine（通信） | | | 块 0 | 块 1 | 块 2 … |

Table: all-to-all 分块流水的时间表

设一层的 dispatch、计算、combine 各占 4 格，切成 4 块后每块各占 1 格，总时间从 12 格变成 6 格：

![不分块与分块流水的时间对照：12 格变成 6 格](/img/in-post/parallelism-ep-chunk-pipeline.svg)

不分块时一层的时间是 $$T_{\text{dispatch}} + T_{\text{GEMM}} + T_{\text{combine}}$$；分块流水后接近 $$\max(T_{\text{通信}}, T_{\text{计算}})$$ 加一头一尾的填充。能藏多少取决于两者哪个更长：跨节点 IB 上 all-to-all 慢、专家 GEMM 又因为 token 少而短，经常是通信更长、藏不干净——这就是 EP 仍然"尽量节点内"的原因。

实际系统从两个方向缩短这段等待：

- **让 all-to-all 本身更快**：DeepSeek-V3 的 DeepEP 把节点间 IB 与节点内 NVLink 两段分开走，token 先经 IB 到目标节点的某一张卡，再经 NVLink 到目标卡，$$N_e(N_e-1)$$ 条流里跨节点的那部分变少。Megatron 的 `MoEFlexTokenDispatcher` 就是接 DeepEP 一类后端的 dispatcher。
- **拿别的计算盖住它**：Megatron 的 `--overlap-moe-expert-parallel-comm`（文档里叫 Combined 1F1B）把第 $$i$$ 个 micro-batch 的反向与第 $$i+1$$ 个的前向交错执行，一个在等 all-to-all 时，另一个在算。它重叠的是两个 micro-batch，不是把一个 micro-batch 的 token 切块。

### 6. EP 与 DP/TP 的组合

EP 的进程组与 DP 组是**同一批卡的不同用法**：一个 EP 组的 $$N_e$$ 张卡处理的是 $$N_e$$ 个不同的 micro-batch（它们本来是 DP 副本），只是专家层在它们之间交换 token。所以 EP 不增加总卡数，$$N_e$$ 从 $$N_d$$ 里划出来：专家参数的 DP 组大小是 $$N_d / N_e$$（Megatron 称为 expert data parallel），非专家参数的 DP 组仍是 $$N_d$$。同一批卡的两种分组如下（$$N_d = 8$$、$$N_e = 4$$、$$E = 16$$ 个专家）：

| DP rank | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| EP 组（all-to-all 组） | EP 组 0 | EP 组 0 | EP 组 0 | EP 组 0 | EP 组 1 | EP 组 1 | EP 组 1 | EP 组 1 |
| 本卡专家 | E0–3 | E4–7 | E8–11 | E12–15 | E0–3 | E4–7 | E8–11 | E12–15 |
| 专家 DP 组（大小 $$N_d / N_e = 2$$） | a = {0, 4} | b = {1, 5} | c = {2, 6} | d = {3, 7} | a | b | c | d |
| 非专家 DP 组（注意力 / embedding） | 全部 8 卡 | | | | | | | |

Table: EP 组与 DP rank 的对应

ZeRO 对两组参数分别按各自的 DP 组分片：专家参数在 2 卡的组里切，非专家参数在 8 卡的组里切。EP 也可以与 TP 组合，专家内部再切，但如第 1 节所说通常不划算，多数 MoE 配置让专家层的 TP 为 1。

> [!NOTE] Megatron 的三种 token dispatcher
> - `MoEAlltoAllTokenDispatcher`：本章讲的 all-to-all，也是默认值。
> - `MoEAllGatherTokenDispatcher`：$$N_e$$ 很小时的替代，把全部 token all-gather 过来，各卡挑自己专家的。
> - `MoEFlexTokenDispatcher`：接 DeepEP 一类后端。

### 7. 用 4 个进程亲手跑一遍 EP

`02_parallelism_toys.py ep`：8 个专家、$$k = 2$$，4 个进程各持 2 个专家、各有 16 个 token（$$h = 4$$）。路由器随机初始化、四个进程同一份。核心是 ② 到 ⑥ 这几步，all-to-all 用 `dist.all_to_all_single(out, in, out_splits, in_splits)`，它的反向就是 split 互换：

```python title="EP toy：A2A 的 autograd.Function 与 dispatch/combine"
class A2A(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out_splits, in_splits):
        ctx.splits = (in_splits, out_splits)
        out = x.new_empty(sum(out_splits), x.shape[1])
        dist.all_to_all_single(out, x, out_splits, in_splits); return out
    @staticmethod
    def backward(ctx, g):                                  # 反向：split 互换的 all-to-all
        in_splits, out_splits = ctx.splits
        gx = g.new_empty(sum(in_splits), g.shape[1])
        dist.all_to_all_single(gx, g, in_splits, out_splits); return gx, None, None

w, eid = torch.softmax(x @ W_router, 1).topk(k, 1)        # ① 路由：每 token 选 k 个专家
flat_x, flat_e = x.repeat_interleave(k, 0), eid.reshape(-1)  # ② 每 token 复制 k 份
dst = flat_e // per_rank                                   #    目标进程 = 专家编号 // 每进程专家数
order = torch.argsort(dst, stable=True)                    #    按目标进程排好
send = torch.bincount(dst, minlength=WORLD).tolist()       #    发给每个进程几个
dist.all_to_all_single(recv_t, torch.tensor(send))         #    先交换计数，才知道收多少
xin = A2A.apply(flat_x[order], recv, send)                 # ③ dispatch
for j in range(per_rank):                                  # ④ 本地专家逐个算自己那批
    sel = recv_e == rank * per_rank + j
    yout[sel] = torch.tanh(xin[sel] @ W_local[j])
yback = A2A.apply(yout, send, recv)                        # ⑤ combine：split 互换
y[order] = yback                                           #    还原发送前的顺序
out = (flat_w[:, None] * y).reshape(T, k, h).sum(1)        # ⑥ 按路由权重加权求和
```

参考答案是"每个 token 自己去查全部 8 个专家"（等价于 EP 组只有一张卡），梯度则把四个进程的参考梯度 all-reduce 后取本进程那两个专家的部分：

```text title="EP toy 的输出：dispatch 矩阵与正确性校验"
dispatch 矩阵：第 i 行 = 进程 i 发给进程 0..3 的 token 数
  进程 0: [10, 8, 2, 12]   合计 32
  进程 1: [10, 6, 3, 13]   合计 32
  进程 2: [11, 10, 3, 8]   合计 32
  进程 3: [11, 8, 5, 8]   合计 32
各进程收到的 token 数: [42, 32, 13, 41]   平均 32，最忙 / 平均 = ρ = 1.31
每个专家收到的 token 数: [21, 21, 19, 13, 12, 1, 19, 22]   平均 16；容量因子 1.25 → 容量 C = ⌈1.25×64×2/8⌉ = 20，超过 C 的专家: [0, 1, 7]
EP 前向与「每个 token 自己算」的最大误差（各进程）: ['0.0e+00', '0.0e+00', '0.0e+00', '0.0e+00']
EP 本地专家梯度与完整梯度的最大误差（各进程）  : ['9.5e-07', '4.8e-07', '4.8e-07', '4.8e-07']
```

输出里能看到三件事：

1. 每个进程**发出**的都是 32 个（16 token × 2），**收到**的却从 13 到 42——这就是 $$\rho$$。
2. dispatch 矩阵的每一列之和就是每个进程收到的数，第 2 列最小，因为进程 2 的两个专家（E4、E5）冷门。
3. 前向误差是 0（同样的浮点数以同样的顺序相加），反向 $$10^{-6}$$ 量级（累加顺序不同）——专家权重的梯度只在持有它的进程上、且不需要归约就已经是完整的，验证了本章第 2 节"与 TP 一样免费"的说法。

## 七、组合：多维并行与 Llama 3 405B

### 1. 五元组大表

把前五章收进一张表。先要两条链路的带宽，都是单向标称值：节点内 8 张卡之间的 NVLink，H100 是 450 GB/s，8 卡集合通信通常能用到每卡 200–300 GB/s；节点之间每张卡一块 InfiniBand 网卡，NDR 是 50 GB/s。两者实际差 5–10 倍。

通信量一栏是每卡每 step 的**元素数**，bf16 乘 2 得字节。$$N_{\text{local}} = N / (N_t N_p)$$ 是本卡那份参数，$$L_s = L / N_p$$ 是每个 stage 的层数。「激活」指一个层边界处的张量，$$\frac{s}{N_c} b h$$ 个元素。

| 策略 | 切哪种状态 | 每卡每 step 通信量（元素） | 链路 | 重叠 | 适用条件 |
|---|---|---|---|---|---|
| DP (DDP) | 无（切数据） | all-reduce 2N_local | IB | 是 | 模型放得下一张卡；N_d 任意 |
| ZeRO-1 | 优化器状态 1/N_d | RS N + AG N = 2N_local | IB | 是 | 优化器状态是显存大头（74%） |
| ZeRO-2 | + 梯度 1/N_d | 同上，m = 1 时 2N_local；RS 每个 micro-batch 一次 | IB | 是 | 梯度需即时归约释放 |
| ZeRO-3/FSDP | + 参数 1/N_d | AG + AG + RS = 3N_local，默认每个 micro-batch 一遍 → 3N_local·m | IB | 是 | 带宽充足；延迟归约 (m+2)N_local，再加不 reshard 2N_local |
| HSDP | 参数/梯度/优化器 1/N_s | 组内 3N_local·m（NVLink）+ 组间 AR 2N_local/N_s | NVLink+IB | 是 | 中等模型，跨节点带宽紧 |
| TP | 参数/梯度/优化器 1/N_t + 层内激活 | 4 × AR(激活) × 层数/stage × m ≈ 8·sbh·L_s·m/N_c | NVLink | 否 | N_t ≤ 8；GEMM 够大 |
| SP | 层边界激活再切 1/N_t | 与 TP 相同（AR → AG + RS） | NVLink | 否 | 总是随 TP 打开 |
| CP (Ring) | 激活（含注意力）1/N_c | 3(N_c−1) × K/V 块 ≈ 6·sb·h_kv·L_s·m/N_t | IB | 是 | 长序列；GQA 下极便宜 |
| CP (Ulysses) | 同上 | 8 次 all-to-all ≈ 4·sb(h + h_kv)·L_s·m/(N_c·N_t) | IB | 否 | N_c ≤ K/V 头数 / N_t |
| PP | 参数/梯度/优化器/激活 按层 1/N_p | 2 × 激活/N_t × m × v（send/recv） | IB | 是 | m ≫ p；气泡 (p−1)/(vm) |
| EP | 专家参数/梯度/优化器 1/N_e | 4 × ρ × all-to-all(token·k·h) × L_s × m | IB/NVLink | 部分 | MoE<br/>负载均衡<br/>N_e 从 N_d 划出 |

Table: 并行策略五元组大表

从两个维度看这张表：

- **按通信量**：TP 最大、DP/ZeRO-1 次之（只与 $$N_{\text{local}}$$ 成正比、与 $$N_d$$ 无关）、CP 与 EP 视模型而定、PP 最小。
- **按链路要求**：TP 与 EP 在关键路径上必须快链路；CP（Ring）、PP、DP 都能重叠，可以跨节点。

"通信量大"和"必须快链路"是两件事。TP 的通信量在数值上常常是最大的一项，但真正把它锁在节点内的是**它在关键路径上**：column-parallel 的输出经过 all-reduce 才能进下一个 GEMM，没有东西可以和它重叠。DP 的通信量也不小，但它是一大块可以在反向传播期间慢慢发的数据，对延迟不敏感，只要带宽够。PP 的通信量最小、又不在关键路径上，所以它是最适合放在最慢链路上的那一维。

### 2. 组合顺序：TP → CP → PP → DP 及原因

#### 2.1 按什么顺序定每一维

多维并行是这些策略的乘积，卡数 $$N_{\text{GPU}} = N_t N_c N_p N_d$$。选择每一维的大小有一个几乎固定的顺序，它来自上表的"链路"和"重叠"两栏：

| 步 | 维度 | 约束 | 为什么选它 |
|---|---|---|---|
| 第一步 | TP | 受节点内卡数限制（≤ 8），受 GEMM 效率限制（h/N_t 不能太小） | 把一层放进一张卡（层内激活 + 该层参数），并把层边界激活切 1/N_t（SP） |
| 第二步 | CP | 序列长到 TP/SP 切完仍放不下一层激活时才需要；Ring 与 all-gather K/V 可跨节点 | N_c 由 s 决定 |
| 第三步 | PP | 越小越好（气泡），但受"每卡显存放得下 L/N_p 层的 16N/(N_t N_p) + 在途激活"约束 | 把 L 层的参数 + 优化器状态放进 N_t × N_p 张卡 |
| 第四步 | DP | 用满剩余的卡：N_d = N_GPU / (N_t N_c N_p) | ZeRO-1 几乎总是打开（不花通信）；如果 PP 放不下、或 N_p 太大气泡不可接受，用 ZeRO-3/FSDP 代替一部分 PP |

Table: 多维并行的组合顺序

每一步都是一个"放得下吗"的判断，放不下就在当前维度上加，直到 PP 的气泡不可接受时才改用 ZeRO-3/FSDP 兜底：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：并行组合顺序 TP → CP → PP → DP：每步都是「放得下吗」的判断，PP 气泡不可接受时改用 ZeRO-3 / FSDP
flowchart TB
    S["给定模型 N、序列 s、集群 N_GPU 卡（节点内 8 卡 NVLink）"] --> Q1{"一层的参数 + 层内激活<br/>放得进一张卡？"}
    Q1 -->|"否"| T["<b>TP = 2..8</b><br/>• 锁在节点内，SP 随手打开<br/>• 上限：8 卡 与 $$h/N_t$$ 的 GEMM 效率"]
    Q1 -->|"是"| T1["TP = 1"]
    T --> Q2{"TP/SP 切完后一层激活<br/>仍放不下（s 很长）？"}
    T1 --> Q2
    Q2 -->|"是"| C["<b>CP 由 s 决定，Ring 或 all-gather K/V 可跨节点</b><br/>GQA + TP 下 Ulysses 不可行"]
    Q2 -->|"否"| C1["CP = 1"]
    C --> Q3{"$$16N/(N_t N_p)$$ + 在途激活<br/>放得进每卡显存？"}
    C1 --> Q3
    Q3 -->|"否，且 m 仍远大于 p"| P["<b>PP 加一档</b><br/>气泡 (p-1)/(vm) 随之上升"]
    P --> Q3
    Q3 -->|"否，且气泡已不可接受"| Z["<b>改用 ZeRO-3 / FSDP（或 HSDP）</b><br/>代替一部分 PP"]
    Q3 -->|"是"| D["<b>DP = N_GPU ÷ (N_t · N_c · N_p)</b><br/>• 用满剩余的卡<br/>• ZeRO-1 几乎总是打开（不花通信）"]
    Z --> D
    classDef q fill:#fff3d6,stroke:#b58a1a;
    classDef act fill:#e3eefc,stroke:#3a6fb0;
    classDef fb fill:#fde2e2,stroke:#b03a3a;
    class Q1,Q2,Q3 q;
    class T,T1,C,C1,P,D act;
    class Z fb;
```

这个顺序的理由：

- **TP 最先**。它的通信不可重叠，必须走 NVLink，节点内 8 张卡是唯一的候选。
- **CP 其次**。它决定每卡的序列长度，也就决定后面各维看到的激活大小。Ring 的 K/V 块可以跨节点。
- **PP 再次**。通信量最小、点对点、可重叠，能放在最慢的链路上。它是每卡显存放不放得下参数的最后一道闸。
- **DP 最后**。它不切模型，只把切好的一份模型复制 $$N_d$$ 次，用满剩下的卡。

70B 在 1024 张卡上怎样按这个顺序一步步算，见[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)。

#### 2.2 rank 怎样排到物理卡上

决策的顺序是 TP 在前、DP 在后。把 rank 映射到物理卡时，看的是另一件事：**通信量最大、最不能等的维度放在相邻的卡上，通信量最小、最能等的放在最远的卡上**。Megatron 的默认顺序是 `"tp-cp-ep-dp-pp"`，TP 的 rank 变化最快，拿到同节点的相邻卡；PP 变化最慢，拿到最远的卡。以 2 个节点、各 4 卡，TP = DP = PP = 2 为例：

![两节点 8 卡上 TP、DP、PP 组的排布与链路](/img/in-post/parallelism-mesh-8cards.svg)

框架给每一组卡建一个通信子，PyTorch 里叫 `ProcessGroup`；`DeviceMesh` 把各维的通信子按名字收在一起。`02_parallelism_toys.py mesh` 按 Megatron 的规则算出各组：

```text title="mesh toy 的输出：8 卡上 TP/DP/PP 的分组"
world=8（2 节点 × 4 卡），parallel_size(tp,cp,ep,dp,pp)=[2, 1, 1, 2, 2]，order='tp-cp-ep-dp-pp'
rank = tp_r + 2·dp_r + 4·pp_r；TP 最内、TP rank 相邻。物理节点按 rank // 4 连续映射：节点 0 是 ranks 0–3（pp=0），节点 1 是 ranks 4–7（pp=1）。
  TP 组 [0, 1]  同节点
  TP 组 [2, 3]  同节点
  TP 组 [4, 5]  同节点
  TP 组 [6, 7]  同节点
  DP 组 [0, 2]  同节点
  DP 组 [1, 3]  同节点
  DP 组 [4, 6]  同节点
  DP 组 [5, 7]  同节点
  PP 组 [0, 4]  跨节点
  PP 组 [1, 5]  跨节点
  PP 组 [2, 6]  跨节点
  PP 组 [3, 7]  跨节点
节点 0 ranks: [0, 1, 2, 3]
节点 1 ranks: [4, 5, 6, 7]
```

真实配置里 TP = 8 就占满一个节点，DP 组跨节点，PP 组相隔 $$N_t N_d$$ 个 rank，更远。PP 放在最外层的链路上，因为它每 step 只搬约 1 GB，DP 要搬十几 GB。

### 3. Llama 3 405B 代入

#### 3.1 三档配置

Llama 3 论文（Dubey et al. 2024）给出的 405B 训练配置有三档（Table 4），全局 batch 都是 1600 万 token：

| 卡数 | TP | CP | PP | DP | 序列长 $$s$$ | 每个 DP 组的序列数 | MFU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 8 | 1 | 16 | 64 | 8192 | 32 | 43% |
| 16384 | 8 | 1 | 16 | 128 | 8192 | 16 | 41% |
| 16384 | 8 | **16** | 16 | 8 | 131072 | 16 | 38% |

Table: Llama 3 论文 Table 4 的三档 405B 配置

模型：126 层、$$h = 16384$$、128 个头、8 个 K/V 头、词表 128256，$$N = 405.85 \times 10^9$$。

#### 3.2 每张卡放什么

取 16384 卡、$$s = 8192$$ 这一档，优化器用 ZeRO-1 式的分布式优化器：

| 项 | 计算 | 每卡 |
|---|---|---:|
| 每卡参数份额 | $$N_{local} = 405.85B / (8 \times 16)$$ | 3.17B |
| bf16 参数 | $$2 \times 3.17B$$ | 6.3 GB |
| bf16 梯度 | | 6.3 GB |
| 优化器（fp32 × 3） | $$12 \times 3.17B / N_d = 38\ \text{GB} / 128$$ | 0.3 GB（ZeRO-1 把 38 GB 切成 0.3 GB） |
| 常驻合计 | | ≈ 13.0 GB（12.1 GiB） |
| 每层激活（每卡） | $$34 \times 8192 \times 16384 / 8$$（FlashAttention，SP 已切 $$1/N_t$$，$$b = 1$$） | 570 MB |
| 每 stage 层数与峰值激活 | $$126 / 16 \approx 8$$ 层；1F1B 下 stage 0 在途 ≤ 16 个 micro-batch → $$8 \times 16 \times 570$$ MB | ≈ 73 GB |

Table: Llama 3 405B 的状态放置

**说明**：

- 常驻状态只有 13 GB，80 GB 显存的大头是**在途激活**。
- 13 GB 加 73 GB 已经超过 80 GB。按 Llama 式层的系数（405B 是 38.25，见[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html#5-三档模型的激活与-logits)），激活还要再多 12%。
- 选择性重计算帮不上：$$34sbh$$ 里本来就没有分数矩阵。加大 $$v$$ 只会让在途激活更多。能用的是按层或全量重计算，或者减少在途的 micro-batch。

Llama 3 论文说 405B 在 8K 序列上没有开激活重计算，靠的是可调的流水线调度，加上主动释放后面不再用到的张量（包括每个 stage 的输入输出）。所以 73 GB 是按标准 1F1B 在途数算出来的上界。

#### 3.3 每个 step 搬多少

全局 batch 是 1600 万 token，即 2048 条序列，128 个 DP 副本每个 16 条，$$b = 1$$ 则 $$m = 16$$。每一项都按「一次多少 → 每层几次 → 几层 → 几个 micro-batch」乘出来：

| 维度 | 一次多少（字节） | 每层几次 | 几层 | 几个 micro-batch | 每卡每 step（字节） | 链路 |
|---|---|---:|---:|---:|---:|---|
| TP | 一次 all-reduce：2 × 7/8 × 268 MB = 470 MB | 4 | 126 / 16 = 7.875 | 16 | 237 GB | NVLink |
| PP | 一个层边界张量：268 / 8 = 33.5 MB | 每个 stage 2 次：发激活、发梯度 | — | 16 | 1.07 GB | IB |
| DP | 一次归约加一次取参数：6.3 + 6.3 GB | 每 step 1 次 | — | — | 12.6 GB | IB |

Table: Llama 3 405B 每卡每 step 的通信量（16384 卡、s = 8192）

这些要放进多长的时间里？每 token 2524 GFLOP，整个 step 是 $$4.2 \times 10^{22}$$ FLOP。16384 张卡按 989 TFLOPS 算至少 2.6 s，41% MFU 下约 6.4 s。于是：

- TP 平均每卡 $$237 / 6.4 \approx 37$$ GB/s，只有 NVLink 供得起。
- DP 按 50 GB/s 要 0.25 s，远小于 6.4 s，又能与反向重叠，走 IB 没有问题。

#### 3.4 长上下文档多搬了什么

第三档 $$s = 131072$$，CP = 16，每卡仍是 8192 个 token，$$m$$ 仍是 16。所以 TP 的 237 GB、PP 的 1.07 GB 不变；DP 组是 $$N_d \times N_c = 128$$ 个副本，仍是 12.6 GB。多出来的只有 CP。

一个 K/V 块是 8192 个 token × 2 份（K、V）× 1024 / 8 维 × 2 字节 = 4.19 MB。其中 1024 是 8 个 K/V 头的总维度，再被 TP 切成 8 份：

| 做法 | 一次多少（字节） | 每层几次 | 每卡每 step（字节，× 7.875 层 × 16） | 能否重叠 |
|---|---|---:|---:|---|
| Ring | 4.19 MB | 3 × 15 = 45 | 24 GB | 能 |
| all-gather K/V（Llama 3 的做法） | 4.19 MB | 2 × 15 = 30 | 16 GB | 不能；全部露出也只有 16 / 50 ≈ 0.3 s |
| Ulysses | 15/16 × (33.5 + 2.1) MB | 4 | 17 GB | 不可行：N_c = 16，每张 TP 卡只有 1 个 K/V 头 |

Table: Llama 3 405B 长上下文档的 CP 通信量

序列长了 16 倍，跨节点只多搬 16 到 24 GB，与 DP 同一量级。这是 GQA 的功劳：K/V 的总维度只有 $$h$$ 的 1/16。

#### 3.5 16 个 stage 的气泡怎样压下去

16384 卡的两档 $$m$$ 都是 16。不交错时气泡占总时间 $$15 / (16 + 15) = 48\%$$，光这一项就让 MFU 不超过 52%，与论文报告的 41% 和 38% 很难相容。论文第 3.3 节写明用的是 interleaved 调度，每个流水线 rank 上放 $$V$$ 个 stage，气泡率 $$\frac{PP - 1}{V \cdot M}$$。$$v = 8$$ 时，气泡占总时间 $$(15/8) / (16 + 15/8) = 10.5\%$$。

### 4. 用代码对账

本章的公式写成了 `train-ledger` 的 `ledger/parallel.py`，在[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html#5-把公式写成代码与正文对数)的账本上加了并行维度，不依赖 torch：

| 对象 | 字段或函数 | 对应正文 |
|---|---|---|
| `ParallelConfig`（输入） | `tp`、`pp`、`dp`、`cp`、`ep`：五个并行度<br/>`zero_stage`、`hsdp_shard`：DP 一侧切到哪一级<br/>`reshard_after_forward`、`defer_grad_reduction`：ZeRO-3 / FSDP 每 step 取几次参数、归约几次梯度<br/>`sequence_parallel`、`cp_kind`：SP 开关，CP 用 Ring、all-gather K/V 还是 Ulysses<br/>`micro_batch`、`num_microbatches`、`vp`：PP 的 $$b$$、$$m$$、$$v$$ | 第二至六章 |
| `Placement.per_gpu`（输出） | 每卡的参数、梯度、优化器状态字节（`StateBytes`） | 第二章第 4 节、本章 3.2 |
| `Placement.comms`（输出） | 每条 `Comm`：维度、原语、链路、每卡每 step 发出的字节、能否重叠 | 本章第 1 节 |
| `Placement.bubble_fraction`（输出） | PP 气泡占总时间的份额 | 第五章第 2 节、本章 3.5 |

Table: ledger/parallel.py 的接口

用它跑 405B 的三种放置：前两组是 Llama 3 的两档 16384 卡配置，第三组假设不切模型、只用 FSDP（梯度按 bf16 计）：

```text title="python3 -m ledger.parallel 的输出：405B 的三组配置"
llama3-405b: s=8192 tp=8 cp=1 pp=16 dp=128 zero=1 mb=1 m=16 v=1 -> 16384 GPUs
  per-GPU state : params    6.34 GB  grads    6.34 GB  optim  297.26 MB  total   12.98 GB
  activation/layer/GPU (34sbh, 1 mb):  570.43 MB   layers/stage 7.9   tokens/GPU/mb 8192
  PP bubble fraction: 0.484
  tp  all_gather      nvlink   118.38 GB  overlap=partial
  tp  reduce_scatter  nvlink   118.38 GB  overlap=partial
  pp  send_recv       ib         1.07 GB  overlap=yes
  dp  reduce_scatter  ib         6.29 GB  overlap=yes
  dp  all_gather      ib         6.29 GB  overlap=yes
  total per GPU per step:  250.42 GB  (nvlink  236.76 GB, ib   13.66 GB)
llama3-405b: s=131072 tp=8 cp=16 pp=16 dp=8 zero=1 mb=1 m=16 v=1 -> 16384 GPUs
  per-GPU state : params    6.34 GB  grads    6.34 GB  optim  297.26 MB  total   12.98 GB
  activation/layer/GPU (34sbh, 1 mb):  570.43 MB   layers/stage 7.9   tokens/GPU/mb 8192
  PP bubble fraction: 0.484
  tp  all_gather      nvlink   118.38 GB  overlap=partial
  tp  reduce_scatter  nvlink   118.38 GB  overlap=partial
  cp  send_recv       ib        23.78 GB  overlap=yes
  pp  send_recv       ib         1.07 GB  overlap=yes
  dp  reduce_scatter  ib         6.29 GB  overlap=yes
  dp  all_gather      ib         6.29 GB  overlap=yes
  total per GPU per step:  274.20 GB  (nvlink  236.76 GB, ib   37.44 GB)
llama3-405b: s=8192 tp=1 cp=1 pp=1 dp=16384 zero=3 defer=False reshard=True mb=1 m=1 v=1 -> 16384 GPUs
  per-GPU state : params   49.54 MB  grads   49.54 MB  optim  297.26 MB  total  396.34 MB
  activation/layer/GPU (34sbh, 1 mb):    4.56 GB   layers/stage 126.0   tokens/GPU/mb 8192
  PP bubble fraction: 0.000
  dp  reduce_scatter  ib       811.66 GB  overlap=yes
  dp  all_gather      ib         1.62 TB  overlap=yes
  total per GPU per step:    2.43 TB  (nvlink    0.00 B, ib    2.43 TB)
```

**结论**：

1. **与手算一致**。前两组的 TP 237 GB、DP 12.6 GB、PP 1.07 GB、Ring 的 24 GB、48% 的气泡，与第 3 节逐项相同。
2. **ZeRO-3 替代不了模型并行**。第三组每卡常驻只有 396 MB，但有三道坎：
   - 激活放不下：一层 4.56 GB × 126 层是 575 GB。
   - 通信太大：每个 micro-batch 每卡要在 IB 上搬 2.43 TB，50 GB/s 下近 49 秒。$$3N$$ 作用在**整个模型**上，而 TP × PP = 128 能把 $$N$$ 缩到 1/128。
   - batch 不够分：每 step 只有 2048 条序列，16384 张卡每卡一条就要 16384 条。
3. **这里只有字节，没有时间**。换成时间要加上链路带宽、重叠效率、重计算和 micro-batch 大小，[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)接着算，用的是同一个脚本和 70B 的几组配置。

### 5. 原语 ↔ 并行对应表

反过来，从通信原语看它服务于谁：

| 原语 | 语义 | 每卡通信量（与 S 同单位） | 服务于 |
|---|---|---|---|
| all-reduce | 所有卡的 buffer 求和，结果每卡一份 | ≈ 2S | DP 梯度<br/>TP（无 SP）每层 2 + 2 次<br/>HSDP 组间梯度 |
| all-gather | 每卡一段，拼成完整的一份给每卡 | ≈ S | ZeRO-1/2 更新后的参数<br/>ZeRO-3/FSDP 前向与反向前的参数<br/>SP 进列切层前的激活 |
| reduce-scatter | 每卡一份完整输入，求和后每卡拿一段 | ≈ S | ZeRO-1/2/3 的梯度<br/>SP 行切层后的激活 |
| all-to-all | 第 i 卡的第 j 块发给第 j 卡（转置） | ≈ S<br/>n(n−1) 条流 | EP 的 token dispatch / combine<br/>Ulysses 的 Q/K/V/O 转置 |
| send / recv | 一对一 | S | PP 的 stage 边界激活与梯度<br/>Ring Attention 的 K/V 块 |

Table: 通信原语与并行策略的对应

可以这么理解：**复制的状态用 all-reduce，分片的状态用 all-gather 和 reduce-scatter，按路由或按维度转置的激活用 all-to-all，流水和环用 send/recv**。看一个训练任务的通信里各原语的占比，就能反推它的并行配置。

## 八、本文小结

### 1. 要点回顾

| 策略 | 切什么 | 每卡通信（元素） | 放哪条链路 |
|---|---|---|---|
| DP | 只切数据 | 每 step 2N | IB，藏在反向里 |
| ZeRO-1 / ZeRO-2 | 优化器状态 / 再加梯度 | 每 step 2N（ZeRO-2 每个 micro-batch 归约一次） | IB，可重叠 |
| ZeRO-3 / FSDP | 再加参数 | 每个 micro-batch 3N<br/>延迟归约后每 step (m + 2)N，再加不释放是 2N | IB，可重叠，要求带宽高 |
| HSDP | 同 ZeRO-3，只在 N_s 卡的组内切 | 组内 3N，组间 2N / N_s | 组内 NVLink，组间 IB |
| TP + SP | 矩阵，连同层边界激活 | 每层 8sbh | NVLink，不可重叠，N_t ≤ 8 |
| CP | 序列，连同注意力 | 每层 Ring 6sb·h_kv<br/>all-gather K/V 4sb·h_kv | IB；Ring 可重叠 |
| PP | 层 | 每个 micro-batch 2 个层边界张量 | IB，最远；代价是气泡 (p − 1)/(vm) |
| EP | 专家 | 每层 4ρ · token 数 · k · h | 尽量 NVLink，可分块流水 |

Table: 各策略切什么、搬多少、放哪里

1. **并行策略是状态的放置方案**。四种状态各选复制还是切开，每个「切」对应一种通信。
2. **组合顺序 TP → CP → PP → DP**。不可重叠又量大的放最近，可重叠的放远。
3. **405B 的实例**（TP 8 / PP 16 / DP 128）：每卡常驻 13 GB，在途激活可达 73 GB；每 step TP 237 GB 走 NVLink，DP 12.6 GB、PP 1.07 GB 走 IB。
4. **流水线调度的分工**：1F1B 不减气泡，把在途激活从 $$O(m)$$ 降到 $$O(p)$$；interleaved 把气泡除以 $$v$$；zero-bubble 把 W 推后去填空格。

接下来三篇进框架的源码，读的时候可以一直带着这个问题：

> **一个 bf16 参数在 Megatron-LM、DeepSpeed、torchtitan 里各自存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？**

### 2. 三框架各覆盖哪些

三个框架实现的是同一张表，覆盖的格子和默认的取向不同，源码细节是后面四篇的内容（[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)、[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)）：

| | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| DP/ZeRO | DDP + 分布式优化器（ZeRO-1）；Megatron-FSDP（到 ZeRO-3）：v2 为主线，v1 与 PyTorch FSDP2 后端计划弃用 | ZeRO-1/2/3 全部<br/>offload<br/>ZeRO++ 的分层与量化通信 | FSDP2 `fully_shard`（ZeRO-3）<br/>`fsdp_reshard_after_forward`、`fsdp_defer_gradient_reduction` 调每 step 的通信次数<br/>HSDP 由 2D mesh |
| TP + SP | `ColumnParallelLinear` / `RowParallelLinear`，手写 `mappings.py` 的通信 | 自带 AutoTP（可与 ZeRO-3 组合），或用 Megatron 的层 | `ColumnParallelLinear` / `RowParallelLinear`，`forward` 里显式发通信<br/>布局由 `ShardingConfig` 声明 |
| CP | Transformer Engine 的 ring attention；dp-cp 组归约梯度 | DeepSpeed-Ulysses（按头 all-to-all） | 注意力内核前 all-gather K/V，或 Ulysses（按头 all-to-all） |
| PP | `schedules.py` 的 1F1B / interleaved，过程式写法 | `pipe/` 引擎，1F1B 与 DualPipeV | `torch.distributed.pipelining` 的 `Schedule*` 类，声明式动作表 |
| EP | `token_dispatcher.py`（all-to-all / all-gather / flex） | MoE 层 + expert parallel 组 | `token_dispatcher.py`（all-to-all / DeepEP / HybridEP） |
| 进程组 | `parallel_state.py` 建组，order "tp-cp-ep-dp-pp"<br/>以 `ProcessGroupCollection` 传递 | `groups.py` | DeviceMesh（`device_mesh.py`），维度命名 |

Table: 三框架对并行策略的覆盖

选择上的差异，多数能从通信量解释：

- Megatron 长期只做 ZeRO-1，是因为 ZeRO-1 拿掉了 74% 的显存却不花通信，其余靠 TP/PP 解决；
- DeepSpeed 从 ZeRO-3 出发，是因为它对用户模型零侵入；
- torchtitan 用 FSDP2 + DTensor，是因为 per-parameter 分片让各维度可以自由组合。

### 3. 本篇涉及的源码位置

| 路径 | 内容 |
|---|---|
| PyTorch 2.16.0 `torch/distributed/fsdp/_fully_shard/_fully_shard.py` | `fully_shard()`：per-parameter `Shard(0)` DTensor 分片<br/>`mesh` 为 2D 时是 HSDP<br/>`reshard_after_forward` 在 $$2N$$ 与 $$3N$$ 之间切换（可为整数：重分片到更小的组）<br/>`FSDPModule` 的 `set_requires_gradient_sync()`、`set_reshard_after_backward()` |
| torchtitan v0.5.0 `torchtitan/training_engine.py`、`torchtitan/config/parallelism.py` | `_forward_backward_body()`：延迟归约时逐个 micro-batch 设置上面两个开关<br/>`fsdp_defer_gradient_reduction`（默认 `False`）、`fsdp_reshard_after_forward`（默认无 PP 时释放、有 PP 时不释放） |
| PyTorch 2.16.0 `torch/distributed/fsdp/_fully_shard/_fsdp_param.py`、`_fsdp_param_group.py` | `FSDPParam`（单个参数的 sharded / unsharded 状态）<br/>`FSDPParamGroup` 的 `unshard()` / `reshard()` / `post_backward()`<br/>`FSDPCommContext` 的 all-gather copy-in / all-gather / reduce-scatter / all-reduce 四条 stream |
| PyTorch 2.16.0 `torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py`、`_fsdp_api.py`、`_fsdp_common.py` | `foreach_all_gather()`、`foreach_reduce()`（一组参数拼成一次集合通信）<br/>`MixedPrecisionPolicy`、`DataParallelMeshDims`<br/>`HSDPMeshInfo` |
| PyTorch 2.16.0 `torch/distributed/fsdp/fully_sharded_data_parallel.py`、`_flat_param.py`、`api.py` | FSDP1：`FullyShardedDataParallel`、`FlatParameter` / `FlatParamHandle`、`ShardingStrategy`（`FULL_SHARD` / `SHARD_GRAD_OP` / `NO_SHARD` / `HYBRID_SHARD`） |
| PyTorch 2.16.0 `torch/distributed/tensor/parallel/style.py`、`api.py` | `ColwiseParallel`（权重 `Shard(0)`、输出 `Shard(-1)`）、`RowwiseParallel`（权重 `Shard(1)`、输入 `Shard(-1)`、输出 `Replicate()`）、`SequenceParallel`；`parallelize_module()` |
| PyTorch 2.16.0 `torch/distributed/pipelining/schedules.py` | `ScheduleGPipe`、`Schedule1F1B`（`PipelineScheduleSingle`）<br/>`ScheduleInterleaved1F1B`、`ScheduleLoopedBFS`、`ScheduleInterleavedZeroBubble`、`ScheduleZBVZeroBubble`、`ScheduleDualPipeV`（`PipelineScheduleMulti` / `_PipelineScheduleRuntime`）<br/>`get_schedule_class()` |
| PyTorch 2.16.0 `torch/distributed/tensor/experimental/_context_parallel/_attention.py`、`_load_balancer.py` | `context_parallel()`、`_templated_ring_attention()`、`_AllToAllRotater` / `_AllGatherRotater`、`set_rotate_method()`；`_HeadTailLoadBalancer` |
| PyTorch 2.16.0 `torch/distributed/device_mesh.py` | `DeviceMesh`、`init_device_mesh()`；`DeviceMesh.__getitem__` 按名取子 mesh、`_flatten()` 合并维度——HSDP 与多维组合的底座 |
| PyTorch 2.16.0 `torch/csrc/distributed/c10d/reducer.hpp` | `kDefaultBucketBytesCap`（DDP 25 MiB bucket） |
| Megatron Core 0.21.0 `megatron/core/tensor_parallel/layers.py` | `ColumnParallelLinear`（`gather_output`）、`RowParallelLinear`（`input_is_parallel`）、`LinearWithGradAccumulationAndAsyncCommunication`（反向 all-reduce 与权重梯度 GEMM 重叠） |
| Megatron Core 0.21.0 `megatron/core/tensor_parallel/mappings.py` | `_CopyToModelParallelRegion` / `_ReduceFromModelParallelRegion`（无 SP 的共轭对）；`_GatherFromSequenceParallelRegion` / `_ReduceScatterToSequenceParallelRegion`（SP 的共轭对） |
| Megatron Core 0.21.0 `megatron/core/parallel_state.py` | `initialize_model_parallel()` 默认 `order="tp-cp-ep-dp-pp"`、`RankGenerator`；返回 `ProcessGroupCollection`（含 `dp_cp` 组） |
| Megatron Core 0.21.0 `megatron/core/pipeline_parallel/schedules.py` | `forward_backward_pipelining_without_interleaving()`（1F1B）、`forward_backward_pipelining_with_interleaving()`、`get_forward_backward_func()`；`get_tensor_shapes()`（SP 时 PP 载荷除以 $$N_t$$） |
| Megatron Core 0.21.0 `megatron/core/transformer/moe/token_dispatcher.py`、`moe_utils.py` | `MoEAlltoAllTokenDispatcher`、`MoEAllGatherTokenDispatcher`、`MoEFlexTokenDispatcher`；`switch_load_balancing_loss_func()`、`get_capacity()` |

Table: 本篇涉及的源码位置

### 4. 配套代码

[`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training) 里，`02_parallelism_toys.py` 是本篇的小实验（`zero`、`tp`、`ring`、`ulysses`、`pp`、`ep`、`bubble`、`mesh`），`train-ledger/ledger/parallel.py` 是第七章第 4 节的账本。都不需要 GPU；文中的 GB 数是按公式算的账。

## 九、自测

1. DP、ZeRO-1、ZeRO-2、ZeRO-3 各切什么？每 step 的通信量各多少（以参数量 $$N$$ 计）？

   <details markdown="1"><summary>答案</summary>

   DP 不切，$$2N$$；ZeRO-1 切优化器状态，$$2N$$；ZeRO-2 再切梯度，$$2N$$（all-reduce 本来就是 RS + AG）；ZeRO-3 再切参数，每个 micro-batch $$3N$$（前向 AG $$N$$ + 反向 AG $$N$$ + RS $$N$$；省掉了优化器后的 AG），默认 $$m$$ 个 micro-batch 就是 $$3N \cdot m$$。单位都是元素，bf16 乘 2 得字节。显存分别是 16、$$4 + 12/N_d$$、$$2 + 14/N_d$$、$$16/N_d$$ 字节 / 参数。

   </details>

2. TP 为什么必须锁在节点内、$$N_t \le 8$$？SP 改变了什么？

   <details markdown="1"><summary>答案</summary>

   TP 的 all-reduce 在每层的关键路径上（下一层要等结果），不可与计算重叠，且载荷 $$sbh$$ 每层 4 次——只有 NVLink 的带宽扛得住。70B 一次每卡要发 235 MB，走 50 GB/s 的 IB 约 4.7 ms，乘 4 次 × 80 层，一个 micro-batch 就多等 1.5 s。SP 把 all-reduce 拆成 all-gather + reduce-scatter，通信量不变，但层边界的激活（LayerNorm、dropout）也被切成 $$1/N_t$$。

   </details>

3. PP $$p = 8$$、micro-batch 数 $$m = 16$$：气泡占理想时间的多少？interleaved $$v = 4$$ 呢？代价是什么？

   <details markdown="1"><summary>答案</summary>

   $$\frac{p-1}{m} = 7/16 = 44\%$$（占总时间 $$7/23 = 30\%$$）；interleaved $$\frac{p-1}{vm} = 7/64 = 11\%$$；代价是 P2P 通信次数乘 $$v$$、每个 virtual stage 更小。

   </details>

4. Llama 3 405B 用 TP 8 / PP 16 / DP 128，每 step 三个维度的通信量各约多少、走哪条链路？为什么这样放？

   <details markdown="1"><summary>答案</summary>

   TP 约 237 GB 走 NVLink（不可重叠、量大、节点内）；DP 约 12.6 GB 走 IB（可与反向重叠）；PP 约 1 GB 走 IB（点对点、可重叠、最少）。规则：不可重叠且量大的放最近，可重叠的放远。

   </details>

5. 为什么长上下文用 CP 而不是把 TP 开更大？GQA 在这里起什么作用？

   <details markdown="1"><summary>答案</summary>

   TP 切的是隐藏维，序列长 $$s$$ 不变、每卡激活仍随 $$s$$ 增长，且 $$N_t \le 8$$ 已到顶；CP 切序列，每卡只有 $$s / N_c$$ 的激活。CP 的通信是传 K/V，GQA 让 405B 的 K/V 只有 Q 的 1/16。Llama 3 的 CP = 16 用 all-gather K/V，每 step 只多约 16 GB 的 IB 通信；换成 Ring 约 24 GB，但可以和注意力计算重叠。

   </details>

6. TP 的 MLP 块里，为什么权重梯度 $$dA_i$$、$$dB_i$$ 不需要通信，而对输入的梯度 $$dX$$ 需要一次 all-reduce？EP 里专家权重的梯度呢？

   <details markdown="1"><summary>答案</summary>

   $$dA_i = X^{\mathsf T} dY_i$$、$$dB_i = Y_i^{\mathsf T} dZ$$ 只用到本卡持有的那一列 / 那一行对应的分量，算出来就是本卡那块权重的完整梯度（第三章的 2×2 例子：$$dA_0 = (1, 2)^{\mathsf T}$$ 正是单卡 $$dA$$ 的第 0 列）；$$dX_i = dY_i A_i^{\mathsf T}$$ 每卡只是一个部分和（$$[1,3]$$ 与 $$[4,8]$$），必须相加成 $$[5, 11]$$——这就是 $$f$$ 的反向。EP 同理：专家权重只在一张卡上，收到的 token 就是它的全部输入，梯度算出来就是完整的，不需要归约；需要通信的是 token 的梯度原路 all-to-all 回去。

   </details>

7. 一个 step 有 $$m = 8$$ 个 micro-batch，用 FSDP2，参数要 all-gather 几次、梯度要 reduce-scatter 几次？打开延迟归约呢？再设前向后不释放呢？

   <details markdown="1"><summary>答案</summary>

   默认 16 次加 8 次，合计 $$24N$$ 个元素。延迟归约后 $$m + 1 = 9$$ 次加 1 次，$$10N$$，代价是完整梯度一直留着、反向后完整参数留到下一次前向。再设前向后不释放，1 次加 1 次，$$2N$$，代价是完整参数和完整梯度都留到最后一次反向。

   </details>

[^q0]: 把每种并行看成**状态的放置方案**：四种状态（参数、梯度、优化器状态、激活）各选复制还是切分，每个「切」对应一种通信、一个时机、一条链路。**DP 系**：DP 什么都不切、每 step 通信 $$2N$$（梯度 all-reduce），与卡数无关、可与反向重叠；ZeRO-1 切优化器状态、ZeRO-2 再切梯度，通信仍 $$2N$$；ZeRO-3 / FSDP 切参数，前向和反向前都要 all-gather，每个 micro-batch 通信 $$3N$$ 个元素——在 DP 组上，可放节点间，能重叠（[第二章](#二数据并行与-zero切优化器状态梯度参数)）。**模型并行系**：TP 列切 + 行切配对，每层前向 2 次反向 2 次 all-reduce、载荷是激活 $$sbh$$，在关键路径上不可重叠，所以锁在 NVLink 内、$$N_t \le 8$$；SP 把它拆成 all-gather + reduce-scatter（[第三章](#三张量并行与序列并行)）；CP 切序列，attention 用 Ring 或 all-gather 传 K/V，GQA 下 K/V 小，可以跨节点（[第四章](#四上下文并行)）；PP 按层切，通信最小（层边界激活、点对点、可重叠），代价是气泡 $$\frac{p-1}{m}$$（[第五章](#五流水线并行)）；EP 切专家，每层 all-to-all、在关键路径上（[第六章](#六专家并行)）。**放哪一层**：通信不可重叠且量大的放最近（TP 节点内），可重叠的可以放远（DP、PP 节点间），组合顺序 TP → CP → PP → DP。Llama 3 405B 的 TP 8 / PP 16 / DP 128 每 step：TP 237 GB 走 NVLink、DP 12.6 GB 走 IB、PP 1.07 GB 走 IB（[第七章](#七组合多维并行与-llama-3-405b)）。
