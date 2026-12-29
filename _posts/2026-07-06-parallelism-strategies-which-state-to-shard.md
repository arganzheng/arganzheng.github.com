---
layout: post
series: large-scale-training
title: "大规模训练工程（02）：并行策略全景——每种并行切的是哪种状态"
subtitle: "A Map of Parallelism: Which State Does Each Strategy Shard"
tags: [Megatron, DeepSpeed, torchtitan, Distributed Training, Parallelism, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：版本换到 Megatron Core 0.21.0、DeepSpeed 0.20.4、torchtitan v0.5.0、PyTorch 2.16.0。变了的结论：FSDP2 不设 `reduce_dtype` 时，梯度按参数自己的 dtype 归约，fp32 参数的归约字节数因此是 bf16 的两倍；第七章三框架对照表的 TP、CP、PP、EP 几行按新版重写。通信量全部按十进制单位给出，ZeRO-3 / FSDP 的通信写明了每个 micro-batch 做几遍，Llama 3 405B 三档配置按论文 Table 4 代入。

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)算出了一个数字：混合精度 + Adam 下，每个参数在训练时要占 16 字节。一个 70B 的模型光是参数、梯度和优化器状态就是 1.13 TB，还没算激活；405B 是 6.5 TB。任何一张 80 GB 的卡都放不下其中的零头。所以这些字节必须被切开放到很多卡上——**怎么切**，就是并行策略的全部内容。

习惯上并行策略被当作一组 API：DDP、FSDP、`ColwiseParallel`、`Schedule1F1B`、`--tensor-model-parallel-size 8`。这样理解的问题是你记住了十几个名字，却回答不了"这个配置为什么慢"。换一个角度：训练的状态只有四样——参数、梯度、优化器状态、激活——每一种并行策略无非是决定**这四样东西的哪一样、沿哪个维度、切到哪一组卡上**，然后为这个决定付出**一种特定形态的通信**。六种策略各付一种代价：

- DP 什么都不切、只切数据，代价是每步一次梯度 all-reduce。
- ZeRO-3 把三种常驻状态都切了，代价是前向和反向之前都要 all-gather 参数，默认每个 micro-batch 都做一遍。
- TP 切矩阵，代价是每层四次激活大小的集合通信。
- PP 切层，代价是气泡。
- CP 切序列，代价是 K/V 在卡间流动。
- EP 切专家，代价是 all-to-all。


把每种策略写成同一个五元组——**切哪种状态 / 每 step 通信量 / 走哪条链路 / 能否与计算重叠 / 适用条件**——它们就可以放在同一张表里比较，而"该用几维并行、每维多少"这个问题也就变成了一道有公式可套的算术题。本篇就是把这张表填满。

本篇的核心问题：

> **每种并行都在"复制"和"切分"之间做交换：复制多占显存，切分多花通信。给定一个模型和一个集群的拓扑（节点内 NVLink、节点间 InfiniBand），每个维度的通信量是多少、走哪条链路、和计算能不能重叠？[^q0] 这决定了它该放在几维并行的哪一层。**

本篇不碰任何一个框架的进程组代码（那是 [《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html) 到 [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) 的内容），只在每一节末尾指出 PyTorch 2.16.0 与 Megatron Core 0.21.0 里对应实现的位置，方便读者按图索骥。通信原语（all-reduce、all-gather、reduce-scatter、all-to-all、send/recv）只用它们的**语义和每卡通信量**，耗时当作由链路带宽决定的黑盒。

## 一、总览

本篇按「切哪种状态」组织。第二章是数据并行系：副本之间只切数据，ZeRO 再把副本之间重复的优化器状态、梯度、参数分掉。第三到六章是模型并行系，把一份模型分别按矩阵（TP / SP）、序列（CP）、层（PP）、专家（EP）切开，每种切法付一种通信。第七章把各维组合起来：按通信量和是否在关键路径上决定每一维放在哪条链路上，再代入 Llama 3 405B。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先在副本之间切（数据并行系），再把一份模型按矩阵、序列、层、专家切开（模型并行系），最后组合成多维并行
flowchart TB
    C2["<b>数据并行与 ZeRO（第二章）</b><br/>• DP 什么都不切，通信 2N<br/>• ZeRO-1/2/3 依次切优化器状态、梯度、参数<br/>• FSDP1 与 FSDP2、HSDP"]
    MP["<b>模型并行系：把一份模型切开（第三至六章）</b><br/>• 张量并行与序列并行（第三章）<br/>◦ 列切与行切的配对，每层 2 + 2 次 all-reduce<br/>◦ 在关键路径上，锁在节点内<br/>◦ SP 把 all-reduce 拆成 AG + RS<br/>• 上下文并行（第四章）<br/>◦ Ring Attention：K/V 沿环流动<br/>◦ Ulysses：按头 all-to-all，GQA 的影响<br/>• 流水线并行（第五章）<br/>◦ 气泡率 (p − 1)/m<br/>◦ 1F1B、interleaved、zero-bubble<br/>• 专家并行（第六章）<br/>◦ 路由 → dispatch → 专家 → combine<br/>◦ all-to-all 通信量与负载不均"]
    C7["<b>组合：多维并行与 Llama 3 405B（第七章）</b><br/>• 五元组大表<br/>• 组合顺序 TP → CP → PP → DP<br/>• Llama 3 405B 代入、三框架对照"]
    C2 -->|"副本放不下一份模型，就切模型本身"| MP
    MP -->|"各维叠成一个配置"| C7
    C7 -->|"五元组和 405B 代入写成代码，八组配置跑一遍"| LED["<b>train-ledger：用代码把本篇的账算一遍（第八章）</b><br/>• ledger/parallel.py：ParallelConfig → 每卡状态与通信<br/>• 405B 三组、70B 五组配置的输出<br/>• 只用 FSDP 训 405B：每个 micro-batch 每卡在 IB 上搬 2.4 TB"]
    classDef dp fill:#e3f2fd,stroke:#1565c0;
    classDef mp fill:#e8f5e9,stroke:#2e7d32;
    classDef comb fill:#fff3e0,stroke:#ef6c00;
    classDef led fill:#f3e5f5,stroke:#6a1b9a;
    class C2 dp;
    class MP mp;
    class C7 comb;
    class LED led;
```

**说明**：

- **数据并行与 ZeRO**：DP 每卡一份完整状态，通信 $$2N$$；ZeRO-3 / FSDP 三种常驻状态都切，通信涨到每个 micro-batch $$3N$$（[第二章](#二数据并行与-zero切优化器状态梯度参数)）。
- **张量并行与序列并行**：切矩阵，参数、梯度、优化器状态跟着切，代价是层边界处激活大小的集合通信（[第三章](#三张量并行与序列并行)）。
- **上下文并行**：切序列，连注意力一起切开，K/V 在卡间点对点流动、可与计算重叠（[第四章](#四上下文并行)）。
- **流水线并行**：按层切，通信最小，代价是气泡（[第五章](#五流水线并行)）。
- **专家并行**：只切专家那部分参数，通信换成 all-to-all，量随路由和负载不均浮动（[第六章](#六专家并行)）。
- **组合**：各维的通信量、链路和能否重叠放进同一张表，得出 TP → CP → PP → DP 的组合顺序，代入 Llama 3 405B（[第七章](#七组合多维并行与-llama-3-405b)）。
- **train-ledger**：把各维的切分和通信写成 `ledger/parallel.py`，算出 405B 与 70B 八组配置的每卡状态、通信量和气泡，与第七章的表逐项对上（[第八章](#八train-ledger用代码把本篇的账算一遍)）。

### 1. 符号与记账口径

本篇沿用[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的记账符号，用到的复述如下：

| 符号 | 含义 |
|---|---|
| $$N$$ | 参数量（个数）。混合精度 + Adam 下每参数 16 字节：bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + fp32 一阶矩 4 + fp32 二阶矩 4 → 常驻状态 16N 字节（fp32 累加梯度则 18N） |
| $$N_d, N_t, N_p, N_c, N_e$$ | 五个并行度：数据 / 张量 / 流水 / 上下文 / 专家。放在一起是因为它们的乘积就是总卡数：$$N_{\text{GPU}} = N_t \cdot N_c \cdot N_p \cdot N_d$$。EP 不在乘积里：专家层的 $$N_e$$ 张卡就是 DP 副本里的卡，只是在专家层换一种分组（例如 $$N_d = 8$$、$$N_e = 4$$ 时，8 张卡对注意力层是 8 个 DP 副本，对专家层是 2 个 EP 组、每组 4 卡各持 1/4 的专家），所以总卡数不变，见[第六章第 6 节](#6-ep-与-dptp-的组合) |
| $$s, b, h, a, L$$ | 序列长、micro-batch 大小、隐藏维、注意力头数、层数。放在一起是因为激活的大小由这五个数决定（《训练任务的状态解剖》里的 $$34sbh$$ 每层） |
| $$m$$ | 每个 DP 副本每 step 的 micro-batch 数（梯度累积步数） |

Table: 本篇沿用的记账符号

**通信量的口径**：本篇所有"通信量"指**一张卡在一个 step 内发出的字节数**（全双工链路上收发同时进行、数量相等）。对 $$n$$ 个参与者、有效载荷 $$S$$ 字节，五个原语的每卡通信量是：

| 原语 | 每卡通信量 | 近似 | S 的含义 |
|---|---|---|---|
| all-reduce(S) | 2(n−1)/n · S | ≈ 2S | S 为每卡 buffer 大小 |
| all-gather(S) | (n−1)/n · S | ≈ S | S 为拼接后的总大小 |
| reduce-scatter(S) | (n−1)/n · S | ≈ S | S 为输入总大小 |
| all-to-all(S) | (n−1)/n · S | ≈ S | S 为每卡输入总大小；n(n−1) 条独立的流 |
| send/recv(S) | S | S | 点对点 |

Table: 五个原语的每卡通信量

以及一条后面反复使用的等式：**all-reduce = reduce-scatter + all-gather**，两半各 $$\approx S$$，合计 $$\approx 2S$$。用 N 计量时，$$N$$ 个 bf16 梯度做一次 all-reduce，每卡搬 $$\approx 2N$$ 个元素，即 $$4N$$ 字节；本篇按 ZeRO 论文的习惯把它写成"$$2N$$ 的通信量"，单位是元素，乘以 dtype 字节数才是字节。第四章的 Ring 与 Ulysses 两个公式直接给字节，公式后面都注明了。

### 2. 并行是状态的放置方案

| 系 | 策略 | 参数 | 梯度 | 优化器状态 | 激活 | 主要通信（每卡每 step，$$m = 1$$） |
|---|---|---|---|---|---|---|
| <span style="white-space:nowrap">数据并行系</span> | DP (DDP) | 复制 | 复制→归约 | 复制 | 按 batch 切（天然） | 梯度 all-reduce ≈ 2N |
| ^^ | ZeRO-1 | 复制 | 复制→归约 | 切 1/N_d | 按 batch 切 | 梯度 RS + 参数 AG ≈ 2N |
| ^^ | ZeRO-2 | 复制 | 切 1/N_d | 切 1/N_d | 按 batch 切 | 梯度 RS + 参数 AG ≈ 2N |
| ^^ | ZeRO-3 / FSDP | 切 1/N_d | 切 1/N_d | 切 1/N_d | 按 batch 切<br/>前向、反向前临时 all-gather 一层参数 | 参数 AG ×2 + 梯度 RS ≈ 3N（元素），默认每个 micro-batch 一遍 |
| <span style="white-space:nowrap">模型并行系</span> | TP | 切 1/N_t | 切 1/N_t | 切 1/N_t | 按 h（头 / FFN 列）切 1/N_t，层边界处完整 | 每层前向 2 次、反向 2 次 all-reduce，载荷 sbh |
| ^^ | SP（Megatron，附在 TP 上） | 随 TP | 随 TP | 随 TP | 层边界处也按 s 切 1/N_t | 把 TP 的 all-reduce 换成 AG + RS，总量不变 |
| ^^ | CP | 复制 | 复制→归约 | 复制 | 按 s 切 1/N_c，含注意力本身 | K/V 块沿环 send/recv |
| ^^ | PP | 切 1/N_p | 切 1/N_p | 切 1/N_p | 只持有本 stage 的层；同时在途 ≤ N_p 个 micro-batch | stage 边界 send/recv 激活与梯度 |
| ^^ | EP | 专家切 1/N_e | 专家切 1/N_e | 专家切 1/N_e | token 按路由结果 all-to-all 到专家所在卡 | 每层 dispatch + combine，前向、反向各 2 次 all-to-all |

Table: 六种并行各切哪种状态

**每一行"切"的格子越多，显存越省；每一个"切"都对应一种通信**。

下图是同一张表：每个格子是这一行对这一种状态的处理——实心圆是切分、空心圆是复制、橙色是"部分切分或临时拼全"；列底是这种并行的主要通信与链路。

![四种训练状态在六种并行下的切分与主通信](/img/in-post/parallelism-states-grid.svg)

逐列看这张图，也就是二到六章各自要讲的那一列：

- **DP**（[第二章](#二数据并行与-zero切优化器状态梯度参数)）：四种状态都是复制的，只有"梯度→归约"那一格有通信——每 step 一次 all-reduce，走节点间链路，可与反向重叠。
- **ZeRO-1 / 2 / 3 与 FSDP**（[第二章](#二数据并行与-zero切优化器状态梯度参数)）：把优化器状态、梯度、参数依次切到 DP 组上；ZeRO-3 在参数那一格多出一次 all-gather，$$m = 1$$ 时通信从 $$2N$$ 涨到 $$3N$$；有梯度累积时，默认每个 micro-batch 都要付一遍 $$3N$$。
- **TP / SP**（[第三章](#三张量并行与序列并行)）：参数、梯度、优化器状态这三个"切"是免费的（矩阵切开后梯度和优化器状态自然跟着切），代价全在激活那一格——层内切开的激活要在层边界处拼回来，每层前向 2 次、反向 2 次集合通信，而且在关键路径上，所以锁在 NVLink 内。
- **CP**（[第四章](#四上下文并行)）：参数仍然是复制的，切的是激活里连注意力一起算的那部分；K/V 块在卡间点对点流动，可与分块注意力重叠。
- **PP**（[第五章](#五流水线并行)）：三个状态按层切，同样不产生通信，代价是 stage 之间传激活和**气泡**。
- **EP**（[第六章](#六专家并行)）：只切专家那部分参数，通信形态换成 all-to-all，量随路由结果和负载不均浮动。

从这张图还能看出，**数据并行系（DP/ZeRO/FSDP）与模型并行系（TP/SP/PP/CP/EP）是正交的**，表里第一列就是这个分组：

- 数据并行系决定"同一个参数的几份副本之间如何分工"：副本之间切的是数据，ZeRO 再把副本之间重复的状态分掉。
- 模型并行系决定"一份模型如何被切开"：按矩阵的列 / 行（TP）、按层（PP）、按序列（CP）、按专家（EP）。
- 一个真实配置是两者的乘积：模型被 TP/PP 切成 $$N_t N_p$$ 份，每份再有 $$N_d N_c$$ 个副本，副本之间用 ZeRO 的某一级分片。

SP 不单独占一维：它复用 TP 的进程组，参数、梯度、优化器状态都跟着 TP 切，只是把 TP 在层边界处仍然完整的那部分激活也按序列切开，所以放在模型并行系、紧跟 TP。CP 和 EP 的卡数也不另乘：CP 对参数来说是副本（梯度在 DP × CP 上归约），EP 的卡从 DP 里划出。

同一套切法在推理侧也用（[《Multi-GPU：一张卡不够时如何扩展？》](/multi-gpu-scaling-strategies.html)里的 TP / PP / EP / DP），但账完全不同，因为**推理只有两种状态**——权重与 KV cache——没有梯度、没有优化器状态、没有为反向保存的激活。下表对照两边，看每种并行在训练里多出来的那部分是什么：

| 策略 | 训练侧切什么、代价是什么（本篇） | 推理侧切什么、代价是什么 | 差别的来源 |
|---|---|---|---|
| DP | 复制模型，切数据<br/>每 step 梯度 all-reduce $$2N$$，可与反向重叠 | 复制模型，各副本独立服务不同请求<br/>**副本之间不通信**（只有调度器分发请求） | 推理没有梯度要归约，DP 退化成"多开几个实例" |
| ZeRO / FSDP | 切优化器状态 / 梯度 / 参数<br/>前向前 all-gather 参数 | **不存在**<br/>没有优化器状态和梯度可切<br/>权重放不下时用 TP / PP | ZeRO 切的三种状态推理侧有两种根本没有 |
| TP | 切权重 + 层内激活<br/>每层前向 2 次、反向 2 次 all-reduce，载荷 $$sbh$$<br/>不可重叠 → NVLink | 切权重 + **KV cache**（按头切）<br/>每层前向 2 次 all-reduce<br/>decode 时 $$s = 1$$、载荷只有 $$bh$$（Llama 70B、b = 32 每次 512 KiB），但每生成一个 token 都要走 80 层 × 2 次 | 训练在意**带宽**（载荷大），推理在意**延迟**（载荷小、次数多、每次都在出 token 的关键路径上） |
| PP | 切层<br/>气泡 $$(p-1)/m$$ 用 micro-batch 填<br/>边界传激活 + 梯度 | 切层 + 对应层的 KV cache<br/>气泡用**并发请求**填，请求长短不一所以更难填满<br/>边界只传前向激活 | 训练的 $$m$$ 由 batch 决定、可控；推理的"m"是在线流量，不可控 |
| CP | 切序列 + 注意力本身<br/>K/V 沿环流动，前向 + 反向 | 切长 prompt 的 prefill（<span class="inline-tip" data-tip="prefill context parallel：把一条长 prompt 的 prefill 切到多张卡上">PCP</span>）或 decode 时的 KV cache（DCP） | 推理侧 decode 阶段每步只有 1 个 query，切的是 KV cache 而不是激活 |
| EP | 切专家参数 / 梯度 / 优化器状态<br/>每层 dispatch + combine 各一次 all-to-all，反向再两次 | 切专家权重<br/>每层 dispatch + combine，无反向<br/>更在意小批次下 all-to-all 的延迟 | 反向的两次 all-to-all 与负载不均的梯度效应是训练独有的 |

Table: 训练侧与推理侧并行策略的对照

**推理侧的并行是本篇的子集**——去掉所有与梯度、优化器状态有关的行和列，剩下的就是《Multi-GPU：一张卡不够时如何扩展？》讨论的东西；反过来，推理侧对延迟的极端敏感（decode 每步只算一个 token）是本篇用不上的约束。两篇都需要理解的读者，建议先读本篇把"四种状态"看全，再看那一篇里哪两种消失了。本篇专注训练侧，即"状态有四种、每一种怎么切"。

**能亲手跑的部分**：本篇二到六章各有一段"亲手验证"，用 `torch.distributed` 的 gloo 后端在**一台笔记本的 4 个 CPU 进程**之间真的做 all-reduce / reduce-scatter / all-gather / all-to-all / send-recv——语义与 NCCL 在 GPU 之间完全一样，只是慢——把并行版的结果与单进程算一遍的参考值逐格对数。脚本是 [`ai-learning-labs/large-scale-training/02_parallelism_toys.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/large-scale-training/02_parallelism_toys.py)，全部跑完十秒，不需要 GPU。文中贴的输出都是它跑出来的。

### 3. 五元组与两条链路

每种并行的五元组里，"走哪条链路"和"能否重叠"是决定它放在哪一层的关键。集群有两种链路：节点内 8 张卡之间的 NVLink（H100 标称单向 450 GB/s，8 卡集合通信通常能用到每卡 200–300 GB/s 量级）和节点之间每卡一张的 InfiniBand（NDR 标称单向 50 GB/s）。两者带宽差 5–10 倍。

| 策略 | 通信量（每卡每 step） | 形态 | 在关键路径上？ |
|---|---|---|---|
| TP | 4 × 2 × (激活 s·b·h) × 每 stage 层数 × m | 集合 | 是；下一步 GEMM 等它 → 必须 NVLink |
| CP (ring) | 3 × (N_c−1) × 每卡 K/V 块 × 层数 × m | 点对点环 | 否；与注意力分块计算重叠 → 可跨节点 |
| PP | 2 × 层边界激活 × m | 点对点 | 否；调度掩盖 → 跨节点 |
| DP / ZeRO | DP、ZeRO-1：2N_local，每 step 一次<br/>ZeRO-3：默认每个 micro-batch 3N_local，即 3N_local × m（单位都是元素） | 集合 | 否；与反向重叠 → 跨节点，但量大 |
| EP | 4 × 路由 token × 层数 × m | all-to-all | 是；专家计算等它 → 尽量节点内 |

Table: 各并行策略的通信量、形态与是否在关键路径上

"通信量大"和"必须快链路"是两件事。TP 的通信量在数值上常常是最大的一项，但真正把它锁在节点内的是**它在关键路径上**：column-parallel 的输出经过 all-reduce 才能进下一个 GEMM，没有东西可以和它重叠。DP 的通信量也不小，但它是一大块可以在反向传播期间慢慢发的数据，对延迟不敏感，只要带宽够。PP 的通信量最小、又不在关键路径上，所以它是最适合放在最慢链路上的那一维。

第七章会给出 TP → CP → PP → DP 的组合顺序；用最小的集群先感受一下这个顺序落到 rank 上的样子——2 个节点、各 4 卡，TP = DP = PP = 2：

![两节点 8 卡上 TP、DP、PP 组的排布与链路](/img/in-post/parallelism-mesh-8cards.svg)

rank 编号不是随手排的，而是 Megatron `parallel_state.py` 的默认顺序 `"tp-cp-ep-dp-pp"` 生成的（第七章细讲）：TP 维变化最快拿到相邻 rank，PP 最慢拿到最远的卡。`02_parallelism_toys.py mesh` 按同一套规则真算出各组：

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

如果每节点放 8 张卡、TP = 8，TP 仍在节点内；这时 DP 组才会跨节点走 IB。

### 4. 本篇出现的对象：谁创建、活在哪一侧、活多久

二到六章讲的六种切法，落到代码里就是下面这些对象。它们的差别不只在"切什么"，还在**谁把它建起来、它住在 CPU 还是 GPU、活一个 step 还是活整个任务、哪些 rank 认得它**——后面每讲一种切法，都是往这张表里添一行：

| 对象 | 本篇章节 | 谁创建 | 活在哪一侧 | 生命周期 | 哪些 rank 看得见 |
|---|---|---|---|---|---|
| ProcessGroup（一个并行维度的通信子） | 第一、七章 | `torch.distributed.init_process_group()`<br/>Megatron `parallel_state.py` 的 `initialize_model_parallel()` 用 `RankGenerator` 按 `"tp-cp-ep-dp-pp"` 逐维建组 | CPU 侧句柄 + 每张卡上的 NCCL 通信子 | 整个任务 | 只有组内的 rank 持有本组句柄 |
| DeviceMesh | 第二、七章 | `torch/distributed/device_mesh.py` 的 `init_device_mesh()`；`mesh["tp"]` 与 `_flatten()` 取子 mesh | CPU 侧，按维度持有上面的 ProcessGroup | 整个任务 | mesh 覆盖的全部 rank，各持同一份视图 |
| 参数分片 | 第二章 | FSDP2 `fully_shard()` 把每个参数变成 `Shard(0)` 的 `DTensor`<br/>FSDP1 由 `FlatParamHandle` 切 `FlatParameter` | GPU 显存，常驻 | 整个任务 | 本 rank 只认自己那一段；`DTensor` 带全局形状，所以能按参数名重分片 |
| all-gather 出来的完整参数 | 第二章 | `FSDPParamGroup.unshard()` → `foreach_all_gather()` | GPU，临时的连续 buffer | 前向一段 + 反向一段，`reshard()` 即释放<br/>`reshard_after_forward=False` 时常驻 | 同一个 FSDP 组内每张卡各有一份相同的副本 |
| 梯度 bucket | 第二章 | DDP 的 `Reducer`（25 MiB，`kDefaultBucketBytesCap`）<br/>Megatron 的 `_ParamAndGradBucket` / `_ParamAndGradBucketGroup` | GPU，连续 buffer | 一个 step：反向中装满即发，归约后（ZeRO-2 起）只留本 rank 那一段 | 组内各 rank 的划分与归约顺序必须一致 |
| 优化器状态分片（fp32 主参数、一阶矩、二阶矩） | 第二章 | Megatron `DistributedOptimizer` 的 `shard_fp32_from_float16_groups`<br/>FSDP2 下就是建在 `DTensor` 上的普通优化器 | GPU（可 offload 到 CPU） | 整个任务 | 只有本 rank；它只更新自己那 $$1/N_d$$ |
| 在途激活队列（每个 micro-batch 的输入激活） | 第五章 | `torch/distributed/pipelining/stage.py` 的 `PipelineStage`<br/>Megatron 的 `forward_backward_pipelining_without_interleaving()` | GPU，本 stage 的卡 | 从该 micro-batch 的前向到它的反向；1F1B 下 stage $$i$$ 同时在途 $$p - i$$ 个 | 只有本 stage 的卡 |
| 环上流动的 K/V 块 | 第四章 | `context_parallel()` 里的 `_RingRotater`（`_AllToAllRotater` / `_AllGatherRotater`） | GPU，CP 组内 | 一次注意力调用之内，每步换一块 | 依次被 CP 组的每张卡看到一遍 |
| dispatch / combine 的 token buffer 与 split 计数 | 第六章 | `MoEAlltoAllTokenDispatcher`：`input_splits` / `output_splits` / `num_global_tokens_per_local_expert` | GPU；计数先用一次小的集合通信交换（Megatron 用 all-gather 取全局分布） | 一个 MoE 层的前向；反向按互换的 split 再建一次 | EP 组内 |
| 路由结果（专家编号与权重） | 第六章 | MoE 层的路由线性层（容量与辅助损失在 `moe_utils.py`） | GPU，本 rank | 从路由算出到 combine 回来加权求和 | 只有本 rank——combine 回来要靠它还原 token 顺序 |

Table: 本篇涉及的核心对象：创建者、所在侧、生命周期与可见范围

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 数据并行与 ZeRO | DP 的 2N<br/>ZeRO-1/2/3 各切什么<br/>3N 的推导与梯度累积下的次数<br/>FSDP1 vs FSDP2<br/>HSDP |
| 三 | 张量并行与序列并行 | 列切 + 行切的配对（2×2 矩阵手算一遍）<br/>Transformer 里哪层列切、哪层行切<br/>每层 2 + 2 次 all-reduce 与 f / g 共轭（两个进程亲手验证）<br/>为什么不出节点<br/>SP 把 all-reduce 拆成 AG + RS |
| 四 | 上下文并行 | 为什么 TP/SP 不够<br/>Ring Attention 与 Ulysses 的通信形态<br/>GQA 的影响 |
| 五 | 流水线并行 | GPipe → 1F1B → interleaved → zero-bubble<br/>气泡率 (p-1)/m 的推导<br/>通信量最小 |
| 六 | 专家并行 | 专家的状态形态<br/>一个 token 的旅程：路由 → dispatch → 专家 → combine<br/>all-to-all 通信量<br/>负载不均、容量因子与辅助损失<br/>分块流水把 all-to-all 藏起来<br/>EP 与 DP/TP 的组合<br/>4 个进程亲手跑一遍 |
| 七 | 组合与实例 | 五元组大表<br/>组合顺序 TP → CP → PP → DP 及原因<br/>Llama 3 405B 代入<br/>原语对应表<br/>三框架对照 |
| 八 | train-ledger：用代码算账 | `ledger/parallel.py` 的接口与代码<br/>405B 三组、70B 五组配置的输出<br/>与第七章的对账：为什么 ZeRO-3 替代不了模型并行 |
| 九 | 小结 | 要点、源码位置 |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、数据并行与 ZeRO：切优化器状态、梯度、参数

### 1. DP：什么都不切，通信 2N

数据并行是最朴素的放置方案：每张卡持有全部 $$16N$$ 字节的常驻状态，各自处理不同的数据，反向结束后把梯度求平均，再各自做完全相同的优化器步骤。每卡显存 $$16N$$ 与 $$N_d$$ 无关——DP 不省显存，只加吞吐。

通信只有一处：$$N$$ 个 bf16 梯度的 all-reduce。按第一章的口径每卡搬 $$\frac{2(N_d-1)}{N_d}N \approx 2N$$ 个元素、$$4N$$ 字节。70B 模型是 282 GB——每张卡、每一步。这个数字与 $$N_d$$ 几乎无关（8 卡是 $$1.75N$$，1024 卡是 $$1.998N$$），这是 ring / 分层 all-reduce 带宽最优的结果，也是 DP 能扩展到上千卡的原因。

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

同一个 8 参数的小模型在四种放置下各跑一步（`02_parallelism_toys.py zero` 的后半段），每张卡的常驻元素数与通信量：

```text title="zero toy 的输出：四种放置的常驻元素数与每卡通信字节"
模式       参数   梯度   优化器   AR B   RS B   AG B   ≈xN  参数与单进程最大误差
DP        8    8    16     48      0      0   2.0  0.0e+00
ZeRO-1    8    8     4      0     24     24   2.0  0.0e+00
ZeRO-2    8    2     4      0     24     24   2.0  0.0e+00
ZeRO-3    2    2     4      0     24     48   3.0  0.0e+00
（≈xN 用 4 卡精确值 (n−1)/n·N = 6 个 fp32 元素折算；每卡通信字节按每个原语分别计）
```

三种量同时能对上：

1. 常驻列是本章第 4 节显存表的缩影（优化器 16 → 4，梯度 8 → 2，参数 8 → 2）。
2. 通信列是 2N / 2N / 2N / 3N 在 4 卡上的精确值——ZeRO-3 比 ZeRO-1/2 多的就是一次参数 all-gather（48 B = 两次 ≈N，其中一次是反向前的，另一次本来就在下步前向）。
3. 最后一列是更新后参数与单进程跑一遍的差，四种放置都是 0，说明切分只换了存储方式、不换结果。

60 = 0 + 10 + 20 + 30 是四个进程第 0 个元素之和。reduce-scatter 之后进程 0 手里只有两个数——这就是 ZeRO-2 能把梯度显存降到 $$2N/N_d$$ 的原因：其余六个数它再也不需要了。

### 3. ZeRO-3：切参数，通信 2N → 3N

前两级不碰参数：bf16 参数 $$2N$$ 在每张卡上是完整的，因为前向和反向都要用完整的参数做 GEMM。**ZeRO-3** 把参数也切成 $$N_d$$ 份，每卡只常驻 $$2N/N_d$$；用到哪一层时再临时把那一层的参数 **all-gather** 回来，用完就可以释放。释放得多快由框架定：FSDP2 默认一层的前向或反向做完就释放；DeepSpeed 有两个阈值，近期还会用到的参数（`stage3_max_reuse_distance`，默认 10 亿个元素以内）先留着，同时留在卡上的总量以 `stage3_max_live_parameters`（默认也是 10 亿个元素）为限。每卡显存降到 $$16N/N_d$$——所有常驻状态都被 $$N_d$$ 均分。

代价是通信量从 $$2N$$ 涨到 $$3N$$（单位是元素；bf16 下乘 2 才是字节）。先看一个 step 只有一个 micro-batch 的情形，逐项列出：

| 阶段 | 通信 | 全部层合计 | 说明 |
|---|---|---:|---|
| 前向 | 每层执行前 all-gather 该层参数 | ≈ N | 新增 |
| 反向 | 每层反向前再次 all-gather 该层参数 | ≈ N | 新增（前向后释放了） |
| 反向 | 每层梯度算完 reduce-scatter | ≈ N | 原有 |
| 优化器后 | 不再需要 all-gather 参数 | 0 | 原 ZeRO-1 的那次省掉了：下一步前向本来就要 all-gather |
| **合计** | | **3N** | |

Table: ZeRO-3 通信量从 2N 到 3N 的逐项（m = 1，单位是元素）

下图把四级放到同一条 step 时间轴上，标出通信落在哪个阶段：

![四级 ZeRO 在一个 step 里的通信（m = 1）](/img/in-post/parallelism-zero-step-comm.svg)

推导里有一个容易漏的抵消，就是图里橙色的两格。ZeRO-1/2 的优化器步骤后为什么要 all-gather？

- ZeRO-1/2 的每张卡常驻**完整**的 bf16 参数，但优化器只更新了自己那 $$1/N_d$$。不把别人更新好的部分拼回来，下一步前向就会用到旧参数，所以 step 之后必须 all-gather 一次。
- ZeRO-3 的每张卡本来就只常驻自己那 $$1/N_d$$，更新完就是最新的，没有"旧的完整参数"需要刷新。下一步前向用到哪层，再 all-gather 哪层，拼出来的已经是新参数。

所以这次 all-gather 并没有消失，而是从 ZeRO-1/2 的"step 之后"挪到了 ZeRO-3 的"下一步前向"；ZeRO-3 净增的只有反向前的再一次 all-gather。如果前向后**不释放**参数（FSDP 的 `reshard_after_forward=False`），反向那次 all-gather 也省掉，通信回到 $$2N$$，代价是完整的 bf16 参数 $$2N$$ 常驻——这时它的显存是 $$2N + 14N/N_d$$，与 ZeRO-2 相同。**ZeRO-3 的 $$3N$$ 是用 $$1N$$ 的通信换 $$2N(1 - 1/N_d)$$ 的显存**。

有梯度累积时要再乘上次数。一个 step 有 $$m$$ 个 micro-batch，ZeRO-1 和 Megatron 的分布式优化器只在最后一个反向时归约一次，$$2N$$ 不变。ZeRO-3 / FSDP2 默认每个 micro-batch 都把上面那张表走一遍：前向前取一次参数、反向前再取一次，反向后归约一次。所以一个 step 是 $$3N \times m$$。torchtitan v0.5.0 有两个开关能减少次数：

| 设置（torchtitan 的 `parallelism` 字段） | all-gather 次数 | reduce-scatter 次数 | 每 step 合计（元素） | 累积期间多占的显存 |
|---|---:|---:|---:|---|
| 默认 | $$2m$$ | $$m$$ | $$3N \cdot m$$ | 无 |
| `fsdp_defer_gradient_reduction=True` | $$m + 1$$ | 1 | $$(m + 2)N$$ | 未归约的完整梯度；反向做完的层，完整参数留到下一次前向 |
| 再加 `fsdp_reshard_after_forward="never"` | 1 | 1 | $$2N$$ | 完整梯度和完整 bf16 参数都留到 step 结束 |

Table: FSDP2 在梯度累积下每 step 的通信次数（m 个 micro-batch，无 PP）

第二行的 $$m + 1$$ 按源码逐个 micro-batch 推出来。延迟归约时，训练循环在除最后一个以外的 micro-batch 上调用 `set_requires_gradient_sync(False)` 和 `set_reshard_after_backward(False)`（`torchtitan/training_engine.py` 的 `_forward_backward_body()`），反向之后不归约、也不释放参数，但前向之后仍然释放：

- 第 1 个 micro-batch：前向前取一次，前向后释放；反向前再取一次，反向后留着。共 2 次。
- 第 2 到第 $$m$$ 个：前向直接用留着的参数，不取；前向后释放，反向前取一次。各 1 次。

合计 $$2 + (m - 1) = m + 1$$ 次。70B、TP = 8、分片组 128 卡、$$m = 4$$ 时，每卡那份参数是 $$N_{\text{local}} = 8.82$$B，三档分别是 12、6、2 个 $$N_{\text{local}}$$，bf16 下 212、106、35 GB。梯度用 fp32 归约时 reduce-scatter 那几份要翻倍，[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)按这个口径算。

一个 micro-batch 里的这 $$3N$$，每一份都能重叠。前向的 all-gather 可以预取（算第 $$i$$ 层时 all-gather 第 $$i+1$$ 层），反向同样；reduce-scatter 与 DP 一样跟着反向走。所以 ZeRO-3 在带宽充足时 step 时间接近 DP，只是"带宽充足"的门槛更高：$$m = 1$$ 时比 DP 高 50%；有梯度累积时 DP 只在最后一个反向归约一次，ZeRO-3 默认每个 micro-batch 都要在自己的计算时间里藏下 $$3N$$。

下图把四级放到 4 张卡上，标出哪一级切了哪种状态：

![四级 ZeRO 下每张卡持有的参数、梯度与优化器状态](/img/in-post/parallelism-zero-stages.svg)

上图是静态的放置，只说明每张卡**常驻**什么。一个 step 里各卡还会临时拼出完整的状态。以 ZeRO-3 的一层为例（4 张卡），把四种状态都画上，每一步标出发生的通信：

![ZeRO-3 一层在 4 张卡上走完一个 step 的状态与通信](/img/in-post/parallelism-zero3-layer-step.svg)

从图里能直接读出 $$2N \to 3N$$（$$m = 1$$）的来历：

- 参数、梯度、优化器状态都只常驻 1/4，激活按 batch 天然切开，四种状态都没有冗余。
- 代价是参数要拼两次：① 前向前一次，③ 反向前又一次，因为 ② 前向算完就把完整参数释放了。
- ⑤ 的梯度 reduce-scatter 和 ZeRO-1/2 一样。ZeRO-1/2 在 step 后还有一次参数 all-gather，ZeRO-3 不需要，它变成了下一 step 的 ①。
- 所以 ZeRO-3 比 ZeRO-1/2 净多的就是 ③ 这一次 all-gather：$$N + N + N = 3N$$ 对 $$N + N = 2N$$。

四级都按这个思路看：前向、反向要用完整的参数做 GEMM，反向会先算出本卡数据的完整梯度，差别只在这些完整状态是常驻的还是临时拼出来的。

| 级别 | 前向时 | 反向时 | 优化器步骤 |
|---|---|---|---|
| DP | 完整参数常驻，不通信 | 完整梯度逐层产生<br/>按 bucket all-reduce，每卡得到完整的平均梯度 | 每卡把全部参数更新一遍（各卡算的完全一样） |
| ZeRO-1 | 完整参数常驻，不通信 | 完整梯度逐层产生并保留<br/>reduce-scatter 后每卡只用自己那 $$1/N_d$$ | 每卡只更新自己那 $$1/N_d$$<br/>再 all-gather 拼回完整 bf16 参数 |
| ZeRO-2 | 完整参数常驻，不通信 | 完整梯度只在一个 bucket 内临时存在<br/>reduce-scatter 后其余部分立即释放 | 同 ZeRO-1 |
| ZeRO-3 | 每层临时 all-gather 完整参数，算完释放 | 每层再 all-gather 一次完整参数<br/>本层完整梯度临时存在，reduce-scatter 后只留 $$1/N_d$$ | 每卡只更新自己那 $$1/N_d$$<br/>不 all-gather |

Table: 四级 ZeRO 在前向、反向、优化器步骤里临时需要的完整状态

### 4. 每卡显存表：70B、N_d = 64

把 70.6B 参数（Llama 3 70B）、$$N_d = 64$$ 代入，字节数以 GB（$$10^9$$）计：

| 级别 | 参数 (bf16) | 梯度 (bf16) | 优化器 (fp32×3) | 常驻合计 | 每 step 通信（元素，$$m = 1$$） | 通信形态 |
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
- `reshard_after_forward`：本章第 3 节里 $$3N$$ 与 $$2N$$ 之间的开关。它还可以是一个整数：前向后不完全释放，而是重分片到一个更小的组（例如节点内 8 卡），让反向的 all-gather 只在节点内做。

两代的显存与通信量相同，差别在**可组合性**：FSDP2 是 torchtitan 与 PyTorch 原生 TP/PP/CP 组合的基础，[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) 的对照会反复用到。

### 6. HSDP：节点内切、节点间复制

ZeRO-3 每个 micro-batch 的 $$3N$$ 通信全在 DP 组上；当 $$N_d$$ 跨越几十个节点时，这 $$3N$$ 走的是 InfiniBand，而且 all-gather 是在关键路径附近的（预取深度有限）。**HSDP**（Hybrid Sharded Data Parallel）把 DP 维拆成两层：在一个 $$N_s$$ 卡的分片组内做 ZeRO-3（通常 $$N_s = 8$$ 或几个节点），分片组之间做普通 DP 复制（$$N_r = N_d / N_s$$ 个副本）。把 $$N_d = 16$$ 张卡排成 $$N_r \times N_s = 2 \times 8$$ 的网格，两种通信各走网格的一个方向：

![HSDP 的 2 × 8 网格：节点内分片、节点间复制](/img/in-post/parallelism-hsdp-grid.svg)

| 项 | HSDP（$$N_s$$ 卡一组） | 走哪条链路 | 备注 |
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

代入 Llama 3 405B（$$h = 16384$$，$$s = 8192$$，$$b = 1$$，bf16）：一个激活张量 268 MB，$$N_t = 8$$ 的一次 all-reduce 每卡搬 470 MB，每层四次 1.88 GB；一个 PP stage 约 8 层、每 step 16 个 micro-batch，每卡每 step $$4 \times 470\ \text{MB} \times 126 / 16 \times 16 \approx$$ **237 GB** 走 NVLink。这是所有并行维度里数值上最大的一项。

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

与上面两张手算表逐格一致。这 20 行就是 TP 的全部机制；生产实现多出来的是把 $$f$$ / $$g$$ 换成 all-gather / reduce-scatter（SP，本章第 5 节）、把反向的 all-reduce 与权重梯度的 GEMM 重叠（`LinearWithGradAccumulationAndAsyncCommunication`），以及把它们塞进几十层里。

### 4. 为什么 TP 不出节点

第二个原因更硬：这四次 all-reduce **在关键路径上**。行切层的输出必须归约完才能加残差、过 LayerNorm、进下一个子层；列切层反向对 $$X$$ 的梯度必须归约完才能继续往前传。没有别的计算可以填进这段等待（Megatron 的 `LinearWithGradAccumulationAndAsyncCommunication` 能把反向里对输入的梯度 all-reduce 与对权重的梯度 GEMM 重叠，能藏一部分但不是全部）。

> [!NOTE] Java 经验参照：关键路径上的集合通信与 CyclicBarrier
> `CyclicBarrier.await()` 的开销有两部分：同步本身不产出任何结果，以及最慢的那个线程决定全体何时继续。TP 每层那四次 all-reduce 有同样的两部分——组内每张卡都要到场，最慢的一张定节奏，而下一个 GEMM 就在等它，等待时间直接加进 step 时间。对不上的是 all-reduce 还要**搬数据**：它的耗时主要由载荷（$$sbh$$ 个元素）和链路带宽决定，而不是参与者的多少，所以把 $$N_t$$ 从 8 降到 4 并不能让它便宜一半（系数只是 $$2(N_t-1)/N_t$$）——`CyclicBarrier` 没有载荷这一项。

所以 TP 的每一次通信都直接加在 step 时间上，它对**延迟**和**带宽**都敏感。8 卡 NVLink 上一次几百 MB 的 all-reduce 是一两毫秒；跨 IB 是十几毫秒；乘以每层四次、几十层、十几个 micro-batch，差别是 step 时间的几倍。这就是 TP 几乎只在 NVLink 域内使用、$$N_t \le 8$$（NVL72 一类机器上可以更大）成为惯例的原因。放到第一章的五元组里：TP **切参数、梯度、优化器状态与层内激活；每层 $$4 \times 2sbh$$ 元素；NVLink；不可重叠；节点内**。

### 5. SP：把 all-reduce 拆成 all-gather + reduce-scatter，激活再降 N_t 倍

TP 切了层**内**的激活（Q/K/V、FFN 中间态按头 / 按列分布），但层**边界**处的激活——LayerNorm 的输入输出、dropout、残差流——在每张 TP 卡上是完整复制的：$$sbh$$ 个元素、$$N_t$$ 份。Korthikanti et al. 2022（Megatron 的激活重计算论文）算过，一层激活 $$sbh(34 + 5as/h)$$ 里，TP 切不到的部分是 $$10sbh$$，随 $$N_t$$ 增大它的占比越来越高。

**序列并行**（Megatron 意义下的 SP，注意与后面的 CP 区分）把这部分沿序列维切成 $$N_t$$ 份：LayerNorm、dropout、残差加法都是逐 token 的，切开序列不影响结果。切开后进入列切线性层前要把序列拼回来（**all-gather**），行切线性层的输出原本要 all-reduce、现在改成 **reduce-scatter**（归约的同时按序列切开），正好落回序列并行的布局：

| | 层边界（LN、dropout、残差） | 进列切层前 | 行切层之后 | 层边界 |
|---|---|---|---|---|
| 无 SP | $$X$$ 完整，每卡一份（$$sbh$$） | 直接进 | **all-reduce** | 完整 |
| 有 SP | $$X_i$$，每卡 $$1/t$$ 的序列（$$sbh/t$$） | **all-gather** 拼回完整序列 | **reduce-scatter**：归约的同时按序列切开 | 每卡 $$1/t$$ |

Table: 有无 SP 时层边界的通信

通信量：一次 all-gather $$\approx S$$ 加一次 reduce-scatter $$\approx S$$，等于一次 all-reduce 的 $$\approx 2S$$——**分文未加**。反向对称（all-gather 的反向是 reduce-scatter，reduce-scatter 的反向是 all-gather）。收益是那 $$10sbh$$ 也被 $$N_t$$ 均分，一层的激活变成 $$\frac{sbh}{N_t}(34 + 5as/h)$$，整层都被切了。因为不花钱，Megatron 里 SP 总是随 TP 一起开（`--sequence-parallel`），torchtitan 的 TP 也默认带 SP。它顺带还改变了 PP 的载荷：层边界处的张量现在是 $$sbh/N_t$$ 而不是 $$sbh$$，Megatron `megatron/core/pipeline_parallel/schedules.py` 的 `get_tensor_shapes()` 在 `sequence_parallel` 打开时把序列长除以 TP 大小，正是这一点。

### 6. 实现的位置

PyTorch 2.16.0 用 DTensor 表达 TP：`torch/distributed/tensor/parallel/style.py` 的 `ColwiseParallel` 把 `nn.Linear` 的权重按 `Shard(0)` 分布（PyTorch 的 `Linear` 存的是 $$A^T$$，第 0 维就是输出维，对应 Megatron 的列切）、输入为 `Replicate()`、输出为 `Shard(-1)`；`RowwiseParallel` 把权重按 `Shard(1)` 分布、输入 `Shard(-1)`、输出 `Replicate()`——从 `Shard(-1)` 到 `Replicate()` 的 redistribute 就是那次 all-reduce，由 DTensor 自动插入。`SequenceParallel` 让 LayerNorm / RMSNorm / Dropout 在序列维 `Shard(1)` 的输入上运行，与前后两个线性层之间的 all-gather / reduce-scatter 同样由 redistribute 生成。`api.py` 的 `parallelize_module()` 把一张 `{子模块名: ParallelStyle}` 的计划应用到模型上。这套实现的特点是**通信是从 placement 推导出来的，不是手写的**。

Megatron Core 0.21.0 则是手写的：`megatron/core/tensor_parallel/layers.py` 的 `ColumnParallelLinear`（`gather_output` 控制是否在输出处 all-gather）与 `RowParallelLinear`（`input_is_parallel` 表示输入已按列分布）；`mappings.py` 里每种通信是一个 `autograd.Function`——`_CopyToModelParallelRegion`（前向恒等、反向 all-reduce）、`_ReduceFromModelParallelRegion`（前向 all-reduce、反向恒等）这一对是无 SP 的 TP；`_GatherFromSequenceParallelRegion` 与 `_ReduceScatterToSequenceParallelRegion` 这一对是有 SP 的 TP。共轭关系在类名里就写明了。

## 四、上下文并行

### 1. 为什么 TP/SP 还不够

TP + SP 把一层的激活切成 $$1/N_t$$，但 $$N_t \le 8$$。当 $$s$$ 从 8K 长到 128K 时，激活线性增长 16 倍，注意力的 $$s^2$$ 项（即使有 FlashAttention 不物化分数矩阵，计算量仍是 $$s^2$$）增长 256 倍；单层 $$34sbh/8$$ 在 $$h = 16384$$、$$s = 131072$$ 时是 9 GB。405B 的 126 层分成 16 个 stage，每段约 8 层，不重算的话一个 micro-batch 就要 73 GB。全量重计算时每层只留输入（$$2sbh/8 = 0.54$$ GB），但流水线里最多有 16 个 micro-batch 同时在途，$$8 \times 16 \times 0.54 \approx 69$$ GB，加上 13 GB 常驻状态仍然超过 80 GB。需要一个能超过 8、能跨节点的维度来切序列——这就是**上下文并行**（CP）。

CP 与 SP 的区别：SP 只切层边界处那些逐 token 的算子，注意力本身仍在完整序列上算（all-gather 拼回来了）；CP 把**注意力本身**也沿序列切开，每张卡只持有 $$s/N_c$$ 个 token 的 Q/K/V，全程不拼回完整序列。困难在于注意力不是逐 token 的：每个 query 要看到全部 key/value。两种做法解决这个困难。

### 2. Ring Attention：K/V 沿环流动

Ring Attention（Liu et al. 2023）让每张卡固定持有自己那块 Q，把 K/V 块沿环传递：第 $$j$$ 步用来自第 $$(i-j) \bmod N_c$$ 张卡的 K/V 块算一个局部注意力，同时把手上的 K/V 块发给下一张卡、接收上一张卡的。$$N_c - 1$$ 步后每块 Q 看过了全部 K/V；局部结果用 online-softmax 的方式合并（与 FlashAttention 分块的合并方式相同）。

"合并"具体是怎么做的？softmax 的麻烦在分母：$$\text{softmax}(s)_j = e^{s_j} / \sum_k e^{s_k}$$，分母要看全所有 key 才知道，可每张卡一次只看到一块。办法是每块只记三个数——本块的最大分数 $$m$$（防溢出用）、分母的部分和 $$l = \sum e^{s_k - m}$$、分子的部分和 $$\text{acc} = \sum e^{s_k - m} v_k$$——两块合并时把各自的 $$l$$、$$\text{acc}$$ 乘上 $$e^{m_i - m_{\text{new}}}$$ 对齐到同一个最大值再相加。一个 query、四个 key 分两块的例子（分数 $$s = [1, 0 \mid 2, 0]$$，$$v_1..v_4 = (1,0), (0,1), (1,1), (2,0)$$）：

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

因果 mask 下还有一个负载均衡问题：靠后的 Q 块要算更多的 K/V 块，靠前的少；标准做法是把序列按"头尾配对"的方式分块（第 $$i$$ 张卡持有第 $$i$$ 块和第 $$2N_c - 1 - i$$ 块），让每张卡的计算量相等：

因果 mask 下把序列切成 $$2N_c = 8$$ 块（$$N_c = 4$$），块 $$j$$ 的 Q 要看 K/V 块 $$0..j$$，工作量是 $$j + 1$$ 个 K/V 块：

| 分配方式 | 卡 0 | 卡 1 | 卡 2 | 卡 3 | 最忙 / 最闲 |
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

真正排除 Ulysses 的是头数上限：8 个 K/V 头先被 TP = 8 分完，每张卡只剩 1 个，$$N_c$$ 不能再大于 1（除非复制 K/V 头）。所以 GQA + TP 的大模型只能在"注意力内部不换布局"的做法里选：Ring，或者 all-gather K/V。Llama 3 论文选的是后者：先 all-gather K 和 V，再用本卡的 Q 块算注意力。论文承认这段通信露在关键路径上，理由有两条：更容易支持文档 mask 之类不同形状的注意力 mask；GQA 下 K/V 很小，注意力的计算又随 $$s^2$$ 增长，all-gather 的时间可以忽略。放进五元组：CP **切激活（含注意力）；每层字节数 Ring $$\approx 12sbh_{kv}$$、all-gather K/V $$\approx 8sbh_{kv}$$、Ulysses $$\approx 8sb(h + h_{kv})/N_c$$；可跨节点；Ring 可重叠，另两种不可；长序列必需**。

PyTorch 2.16.0 里 CP 是实验 API：`torch/distributed/tensor/experimental/_context_parallel/_attention.py` 的 `context_parallel()` 上下文管理器把 SDPA 替换为 ring 版本（`_templated_ring_attention()`），K/V 块的传递方式有两种 `_RingRotater`——`_AllToAllRotater`（逐步点对点交换）与 `_AllGatherRotater`（一次 all-gather 全部 K/V，换通信量换步数），由 `set_rotate_method()` 选择；因果负载均衡在 `_load_balancer.py` 的 `_HeadTailLoadBalancer`。Megatron 的 CP 在 Transformer Engine 的注意力内核里实现，`parallel_state.py` 单独维护 CP 进程组，梯度归约用 `dp_cp` 组——这一点第七章组合时会用到：**CP 的各卡持有同一份参数的副本，梯度要在 DP × CP 上归约**。

## 五、流水线并行

### 1. 按层切，用 micro-batch 填满

流水线并行把 $$L$$ 层切成 $$N_p$$ 段（stage），每段放在一组卡上，激活按顺序从 stage 0 流到 stage $$N_p - 1$$，梯度反向流回。状态上它与 TP 一样干净：参数、梯度、优化器状态都被切成 $$1/N_p$$，不需要通信来维持；激活方面，每张卡只持有自己 stage 的层的激活。通信只有 stage 边界处的激活（前向）与激活的梯度（反向），是**点对点** send/recv，载荷是一个层边界处的张量（$$sbh$$，有 SP 时 $$sbh/N_t$$）——所有并行维度里最小的通信量，而且不在关键路径上（下面讲的调度就是为了让它不在）。

代价是一个新的东西：**气泡**。一个 batch 从 stage 0 进入到 stage $$N_p - 1$$ 出来之前，后面的 stage 没事可做；反向同理。把 batch 切成 $$m$$ 个 micro-batch 依次送入，让不同 stage 同时处理不同的 micro-batch，才能填满流水线。

PP 的机制本身很短，可以先亲手跑一遍再看调度（`02_parallelism_toys.py pp`）：4 层各放一个进程、4 个 micro-batch，前向 `recv` 上一 stage 的激活 → 算自己这层 → `send` 给下一 stage；反向 `recv` 下一 stage 传回的激活梯度 → `backward` 累积到本层权重 → 把对输入的梯度 `send` 回上一 stage。GPipe 顺序（先做完 4 个前向再做 4 个反向）：

- 4 stage × 4 micro-batch，GPipe 调度；各 stage 权重梯度与单卡的最大误差: ['2.4e-07', '2.4e-07', '2.4e-07', '1.5e-08']
- 每个 stage 只保存了自己那一层的参数与 4 个 micro-batch 的输入激活（反向要用）

注意最后一句：反向要用前向的输入激活，所以 stage 0 在开始第一个反向之前手里攥着全部 4 个 micro-batch 的激活——这就是下面 GPipe 显存问题的来源，也是 1F1B 要解决的事。

### 2. GPipe 与气泡率 (p − 1)/m 的推导

记 $$p = N_p$$，每个 micro-batch 在一个 stage 上前向耗时 $$t_f$$、反向 $$t_b$$（通常 $$t_b \approx 2t_f$$）。GPipe（Huang et al. 2019）的调度是先把 $$m$$ 个 micro-batch 的前向全部做完，再做全部反向：

下图上半是 $$p = 4$$、$$m = 4$$ 的时间表（横轴时间、每行一个 stage，F 是前向、B 是反向），两头各有 $$p - 1$$ 格空白——气泡。

看任何一个 stage：它做了 $$m$$ 次前向和 $$m$$ 次反向，有用时间 $$m(t_f + t_b)$$。但整条流水线从第一个前向开始到最后一个反向结束的总时间，等于 stage 0 的时间线长度：前向阶段最后一个 micro-batch 要在 stage $$p-1$$ 做完，stage 0 才能开始反向，中间 stage 0 空等 $$(p-1)t_f$$；反向阶段对称，空等 $$(p-1)t_b$$。所以：

$$
T_{\text{total}} = m(t_f + t_b) + (p-1)(t_f + t_b), \qquad
\frac{T_{\text{bubble}}}{T_{\text{ideal}}} = \frac{(p-1)(t_f+t_b)}{m(t_f+t_b)} = \frac{p-1}{m}
$$

气泡占**总时间**的比例是 $$\frac{p-1}{m + p - 1}$$。$$p = 16$$、$$m = 16$$ 时是 48%——一半时间在等；要把它压到 10% 以下需要 $$m \ge 9(p-1) = 135$$。**气泡率只与 $$p$$ 和 $$m$$ 有关，与模型大小、卡的快慢无关**，这是 PP 的根本约束：$$m$$ 由 global batch 除以 $$N_d$$ 再除以 micro-batch 大小决定，不能随意加大；$$p$$ 由显存决定，不能随意减小。

把 $$\frac{p-1}{m}$$ 画出来（纵轴是相对理想时间的倍数）：三条实线是 $$p = 4, 8, 16$$，同色的虚线是 interleaved $$v = 2$$ 的 $$\frac{p-1}{2m}$$——同一个 $$m$$ 上虚线正好是实线的一半：

![流水线气泡率随 micro-batch 数的变化](/img/in-post/parallelism-bubble-rate.svg)

`02_parallelism_toys.py bubble` 把正文用过的几组 $$p, m, v$$ 都算一遍，再打印 PyTorch `Schedule1F1B` 为 $$p = 4$$、$$m = 4$$ 生成的调度表：

<details markdown="1"><summary>bubble toy 的完整输出</summary>

```text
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

PyTorch 真生成：Schedule1F1B._get_pipeline_order(p=4, m=4)（_format_pipeline_order 输出）：
        Rank 0            Rank 1            Rank 2            Rank 3
Step 0: 0F0               1F0               2F0               3F1
Step 1: 0F1               1F1               2F1               3B0
Step 2: 0F2               1F2               2B0               3F2
Step 3: 0F3               1B0               2F2               3B1
Step 4: 0B0               1F3               2B1               3F3
Step 5: 0B1               1B1               2F3               3B2
Step 6: 0B2               1B2               2B2               3F4
Step 7: 0B3               1B3               2B3               3B3
Step 8: 0REDUCE_GRAD      1REDUCE_GRAD      2REDUCE_GRAD      3REDUCE_GRAD
Step 9: 0WAIT_REDUCE_GRAD 1WAIT_REDUCE_GRAD 2WAIT_REDUCE_GRAD 3WAIT_REDUCE_GRAD
```

</details>

表里的三组数在正文各处用到：$$p = 16, m = 16$$ 的 48% 与 $$m = 135$$ 的 10% 是上一段的结论；$$p = 16, m = 16, v = 8$$ 的 10.5% 是第七章 Llama 3 405B 在 16384 卡上用的数字；$$m = 32$$ 那一行对应它在 8192 卡上的配置，每个 DP 组分到 32 条序列，不交错时 31.9%、$$v = 8$$ 时 5.5%。

下半张表要按源码读。`_get_pipeline_order()` 先给每个 rank 排一串动作，用 `None` 占住等待的格子（rank $$r$$ 先空 $$r$$ 格，再发 $$p - r - 1$$ 个前向，然后一前一反）；`_add_reduce_grad()` 再把 `None` 全部丢掉，所以「Step k」是这个 rank 自己的第 k 个动作，不是全局时隙。rank 3 那一列是 F1…F4 而不是 F0…F3（$$m = 4$$ 时根本没有 micro-batch 4）：rank 3 的 warm-up 前向数是 0，计数器 `forward_mb` 在稳态循环里先加 1 再写入，这是生成这张表时的差一错误。真正执行的是 `Schedule1F1B._step_microbatches()`：stage $$i$$ 先发 $$\min(m, p - i)$$ 个前向，再一反一前交替，前向编号从 0 数起，不受这个错误影响。按时隙排开的样子见下一节的图和逐步演示。

### 3. 1F1B：不减气泡，减显存

GPipe 的另一个问题是显存：stage 0 在开始反向前要保存全部 $$m$$ 个 micro-batch 的激活。1F1B（PipeDream-Flush，Narayanan et al. 2021）在进入稳态后交替做一次前向、一次反向，让每个 micro-batch 的激活尽早被反向消费掉：

下图下半是 $$p = 4$$、$$m = 8$$ 的 1F1B 时间表：

两种调度画在同一张图上对比（GPipe 里反向按 2 倍时长画，1F1B 按等长画以便看清交替）：

![GPipe 与 1F1B 的流水线时间表](/img/in-post/parallelism-pipeline-gpipe-vs-1f1b.svg)

气泡的总量没有变（仍是前向填充 $$p-1$$ 格、反向排空 $$p-1$$ 格，$$\frac{p-1}{m}$$），但任一时刻每个 stage 在途的 micro-batch 数不超过 $$p$$（stage $$i$$ 是 $$p - i$$），激活显存从 $$O(m)$$ 降到 $$O(p)$$，与 $$m$$ 无关——这让 $$m$$ 可以放大去压气泡。1F1B 是所有生产框架的默认调度。

Megatron 的 `forward_backward_pipelining_without_interleaving()` 里，stage $$i$$ 先发 $$p - i - 1$$ 个前向（`num_warmup_microbatches`），然后每轮一前一反，最后做完剩下的 $$p - i - 1$$ 个反向。在途数就是它的 `input_tensors` 列表长度：前向 `append`、反向 `pop(0)`。下面把 $$p = 4$$、$$m = 8$$ 的 22 个时隙逐段排开，每个 stage 下面一行是在途数：

{% include anim.html name="parallelism-strategies-which-state-to-shard-1f1b-steps" title="1F1B 逐时隙推进与每个 stage 在途激活数的逐步演示（p = 4、m = 8，反向按等长画）" %}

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

Qi et al. 2023 的观察是反向本身可以拆成两个独立的部分：对**输入**的梯度 $$B$$（下一个 stage 等的是它）和对**权重**的梯度 $$W$$（谁都不等它，只要在优化器步骤前算完）。1F1B 把两者绑在一起，$$W$$ 无谓地占据了关键路径。把 $$W$$ 拆出来、塞进原本的气泡里，气泡就能大幅缩小；再配合把优化器步骤的同步点后移，理论上可以做到零气泡（ZB-H2），代价是激活显存更高；ZB-H1 在与 1F1B 相同的显存下把气泡减到约三分之一。ZB-V 用 $$v = 2$$ 的 V 形 stage 分配（卡 $$i$$ 持 stage $$i$$ 和 $$2p - 1 - i$$）在 $$t_f = t_B = t_W$$ 的假设下达到零气泡；DeepSeek-V3 的 DualPipe 进一步让前向与反向的两个方向在流水线上同时流动，用双份参数换更多的重叠机会。

这些调度都不改变 PP 的状态放置与通信总量（DualPipe 的参数双份除外），只改变时间轴上的排列。它们的共同前提是 $$W$$ 可以延后——这要求框架把 `backward` 拆成 `backward_input` 与 `backward_weight` 两个可以分别调用的操作，是 `torch.distributed.pipelining` 与 Megatron 都专门做过的事。

### 6. 通信量与链路

PP 的通信量是所有维度里最小的：每个 micro-batch 在每个 stage 边界前向传一个 $$sbh/N_t$$（有 SP）的张量、反向传一个同样大小的梯度。Llama 3 405B、$$N_t = 8$$：一个张量 33.5 MB，16 个 micro-batch、前向 + 反向，每卡每 step **1.07 GB**，约是 TP 的 1/220。它又是点对点、不在关键路径上（在 1F1B 稳态下 stage $$i$$ 发出前向激活后立即开始做一个反向，接收方也有自己的活干），所以它是最适合放在跨节点链路上、甚至跨机柜链路上的维度。放进五元组：PP **切参数、梯度、优化器状态、激活（按层）；每 step $$2m \cdot sbh/N_t$$；IB；可重叠；气泡率 $$(p-1)/(vm)$$ 要求 $$m \gg p$$**。

### 7. 实现的位置

PyTorch 2.16.0 的 `torch/distributed/pipelining/schedules.py` 把调度做成了可枚举的类：单 stage 每卡的 `ScheduleGPipe` 与 `Schedule1F1B`（基类 `PipelineScheduleSingle`）；多 stage 每卡的 `ScheduleInterleaved1F1B`、`ScheduleLoopedBFS`、`ScheduleInterleavedZeroBubble`（论文的 ZB-H1 / ZB1P）、`ScheduleZBVZeroBubble`（ZB-V，要求每卡恰好两个 stage）、`ScheduleDualPipeV`（基类 `PipelineScheduleMulti`，运行时是 `_PipelineScheduleRuntime`，它把调度表达成一张按时间步排列的动作表——前向、反向输入、反向权重、send、recv——逐步执行）；`get_schedule_class()` 按名字取类。每个 stage 是 `stage.py` 的 `PipelineStage`，负责 send/recv 与形状推断。Megatron 0.21.0 的 `megatron/core/pipeline_parallel/schedules.py` 是过程式写法：`forward_backward_pipelining_without_interleaving()` 是 1F1B，`forward_backward_pipelining_with_interleaving()` 是 interleaved 1F1B，`get_forward_backward_func()` 按 PP 与 VP 大小选择其一；点对点在 `p2p_communication.py`。两种写法的对照是 [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) 的内容。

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

代一组数：$$h = 8192$$、bf16，一个 token 的隐藏向量是 $$8192 \times 2 = 16$$ KB；$$k = 2$$ 则 dispatch 发出 32 KB、combine 收回 32 KB；反向再一遍。8192 个 token、$$N_e = 8$$：每层每卡 $$4 \times 7/8 \times 8192 \times 32\ \text{KB} \approx 0.9$$ GB。

与 TP 的每层 $$8sbh$$ 量级相同（$$k = 2$$ 时正好相等），但形态完全不同：TP 的 all-reduce 是环状流水化的、每步只与邻居通信；all-to-all 是 $$N_e(N_e - 1)$$ 条独立的流同时发生，跨节点时同时压满所有网卡，没有环可以借力。它也在关键路径上——专家的 GEMM 要等 token 到齐。所以 EP 与 TP 一样偏爱节点内，但它比 TP 更能容忍跨节点（可以按专家分块流水化，第 5 节），而 $$N_e$$ 常常需要大于 8（专家数 64 到 256 时每卡只放几个专家才划算）。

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

$$T k / E$$ 是"完全均匀时每个专家该收到几个"（例子里 16），CF 是容许超出的倍数。上面那组负载里 21、21、22 三个专家超过 20，各丢 1–2 个 token。代价是训练信号被截断：被丢的 token 这一层等于没学；好处是通信与计算的上界确定了，buffer 可以预分配。推理侧一般不丢 token（会改变输出），负载不均要靠别的办法解决，例如把热门专家多放几份（见[《Multi-GPU》的「热门专家：多放几份」](/multi-gpu-scaling-strategies.html#7-热门-expert多放几份)）。

**辅助损失**（load balancing loss）从根上让路由器均匀：记 $$f_e$$ 为路由到专家 $$e$$ 的 token 比例、$$P_e$$ 为路由器给专家 $$e$$ 的平均概率，Switch Transformer 的辅助损失是 $$\alpha E \sum_e f_e P_e$$——两者都均匀（$$= 1/E$$）时取最小值 $$\alpha$$，某个专家既常被选中（$$f_e$$ 大）又被给了高概率（$$P_e$$ 大）时变大。它与主目标冲突（有时最好的专家就该多干活），所以 $$\alpha$$ 很小（$$10^{-2}$$ 量级）。DeepSeek-V3 换了一种"无辅助损失"的做法：给每个专家一个可调偏置加到路由分数上，负载高就调低，不进梯度。Megatron 的 `megatron/core/transformer/moe/moe_utils.py` 里 `switch_load_balancing_loss_func()` 与 `get_capacity()` 分别对应这两种手段。放进五元组时 EP 的通信量要带上 $$\rho$$：**切专家的参数、梯度、优化器状态与路由后的激活；每层 $$4 \cdot \rho \cdot \frac{sb}{N_c} k h$$；all-to-all；不可重叠（可分块流水）；尽量节点内，负载均衡是前提**。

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

ZeRO 对两组参数分别按各自的 DP 组分片：专家参数在 2 卡的组里切，非专家参数在 8 卡的组里切——这是本篇 `ledger/parallel.py` 里 MoE 那几行除法的来源。Megatron 0.21.0 的 `parallel_state.py` 里 EP 是 rank 排布 `"tp-cp-ep-dp-pp"` 中的一维，`megatron/core/transformer/moe/token_dispatcher.py` 里 `MoEAlltoAllTokenDispatcher` 是本节描述的 all-to-all 实现，也是 `moe_token_dispatcher_type` 的默认值；`MoEAllGatherTokenDispatcher` 是 $$N_e$$ 很小时的替代（all-gather 全部 token、各卡挑自己专家的）。EP 与 TP 的组合（专家再做 TP）在 Megatron 里也支持，但如第 1 节所说通常不划算，多数 MoE 配置让专家层的 TP 为 1。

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

把前五章收进一张表。通信量一栏是每卡每 step 的**元素数**（乘以 dtype 字节数得到字节，bf16 乘 2），$$N_{\text{local}} = N / (N_t N_p)$$ 是本卡持有的参数份额；"激活"指一个层边界处的张量 $$\frac{s}{N_c} b h$$ 个元素。

| 策略 | 切哪种状态 | 每 step 通信量（每卡） | 链路 | 重叠 | 适用条件 |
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

### 2. 组合顺序：TP → CP → PP → DP 及原因

多维并行是这些策略的乘积，卡数 $$N = N_t N_c N_p N_d$$。选择每一维的大小有一个几乎固定的顺序，它来自上表的"链路"和"重叠"两栏：

| 步 | 维度 | 约束 | 为什么选它 |
|---|---|---|---|
| 第一步 | TP | 受节点内卡数限制（≤ 8），受 GEMM 效率限制（h/N_t 不能太小） | 把一层放进一张卡（层内激活 + 该层参数），并把层边界激活切 1/N_t（SP） |
| 第二步 | CP | 序列长到 TP/SP 切完仍放不下一层激活时才需要；Ring 与 all-gather K/V 可跨节点 | N_c 由 s 决定 |
| 第三步 | PP | 越小越好（气泡），但受"每卡显存放得下 L/N_p 层的 16N/(N_t N_p) + 在途激活"约束 | 把 L 层的参数 + 优化器状态放进 N_t × N_p 张卡 |
| 第四步 | DP | 用满剩余的卡：N_d = N / (N_t N_c N_p) | ZeRO-1 几乎总是打开（不花通信）；如果 PP 放不下、或 N_p 太大气泡不可接受，用 ZeRO-3/FSDP 代替一部分 PP |

Table: 多维并行的组合顺序

每一步都是一个"放得下吗"的判断，放不下就在当前维度上加，直到 PP 的气泡不可接受时才改用 ZeRO-3/FSDP 兜底：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：并行组合顺序 TP → CP → PP → DP：每步都是「放得下吗」的判断，PP 气泡不可接受时改用 ZeRO-3 / FSDP
flowchart TB
    S["给定模型 N、序列 s、集群 N 卡（节点内 8 卡 NVLink）"] --> Q1{"一层的参数 + 层内激活<br/>放得进一张卡？"}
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
    Q3 -->|"是"| D["<b>DP = $$N / (N_t N_c N_p)$$</b><br/>• 用满剩余的卡<br/>• ZeRO-1 几乎总是打开（不花通信）"]
    Z --> D
    classDef q fill:#fff3d6,stroke:#b58a1a;
    classDef act fill:#e3eefc,stroke:#3a6fb0;
    classDef fb fill:#fde2e2,stroke:#b03a3a;
    class Q1,Q2,Q3 q;
    class T,T1,C,C1,P,D act;
    class Z fb;
```

为什么是这个顺序？TP 必须最内层，因为它的通信不可重叠、必须走 NVLink，节点内 8 张卡是唯一的候选。CP 其次：Ring 的 K/V 块流动可以跨节点，但它与 TP 组的相互作用最紧（K/V 块要除以 $$N_t$$），且它决定每卡的序列长度、进而决定后面所有维度的激活大小。PP 再外：它的通信量最小、可重叠、点对点，能放在最慢的链路上；它是**确定每卡显存能否放下参数**的最后一道闸。DP 最外：它不切模型，只是把整个模型（已被 TP/CP/PP 切好的一份）复制 $$N_d$$ 次；从状态的角度看，一个 DP 副本 = 一份完整模型，所以它逻辑上包着其他所有维度。

要区分两件事：**逻辑嵌套**与**物理 rank 排布**。逻辑上 DP 最外，但在把 rank 映射到物理卡时，框架把**通信量最大、最不能等的维度放在编号最相邻（同节点）的卡上**，通信量最小、最能等的维度放在最远的卡上——Megatron `parallel_state.py` 的 `initialize_model_parallel()` 默认 rank 顺序是 `"tp-cp-ep-dp-pp"`（`RankGenerator` 按它生成各进程组）：TP 变化最快（同节点），PP 变化最慢（最远），DP 在两者之间。

**例子**：TP = 4、DP = 2、PP = 2（CP = EP = 1），16 卡 = 2 节点 × 8，order `tp-cp-ep-dp-pp`，rank = tp + 4·dp + 8·pp——tp 变化最快、拿到相邻的 rank，pp 变化最慢、拿到最远的卡：

| 节点（链路） | pp | dp | tp = 0 | tp = 1 | tp = 2 | tp = 3 | 组 |
|---|---|---|---|---|---|---|---|
| 节点 0（NVLink） | 0 | 0 | 0 | 1 | 2 | 3 | TP 组 {0, 1, 2, 3}：同节点相邻 |
| 节点 0（NVLink） | 0 | 1 | 4 | 5 | 6 | 7 | DP 组 {0, 4}、{1, 5}…：本例在节点内 |
| 节点 1（IB 跨节点） | 1 | 0 | 8 | 9 | 10 | 11 | PP 组 {0, 8}、{1, 9}…：跨节点，只走每 step 最小的那 1 GB |
| 节点 1（IB 跨节点） | 1 | 1 | 12 | 13 | 14 | 15 | |

Table: 16 卡 TP=4、DP=2、PP=2 的 rank 布局

真实配置里 TP = 8 就占满一个节点，DP 组已经跨节点，PP 组则跨得更远（相隔 $$N_t N_d$$ 个 rank）。也就是说物理上 PP 而不是 DP 被放到最外层的链路上，因为 PP 只有 1 GB 而 DP 有十几 GB。"TP 最内、DP 最外"说的是决策顺序与状态嵌套，"PP 最远"说的是链路分配——两者不矛盾，都是从上表推出来的。

### 3. Llama 3 405B 代入

Llama 3 论文（Dubey et al. 2024）给出的 405B 训练配置有三档（Table 4），全局 batch 都是 1600 万 token：

| 卡数 | TP | CP | PP | DP | 序列长 $$s$$ | 每个 DP 组的序列数 | MFU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 8 | 1 | 16 | 64 | 8192 | 32 | 43% |
| 16384 | 8 | 1 | 16 | 128 | 8192 | 16 | 41% |
| 16384 | 8 | **16** | 16 | 8 | 131072 | 16 | 38% |

Table: Llama 3 论文 Table 4 的三档 405B 配置

模型：126 层、$$h = 16384$$、128 个头、8 个 K/V 头、词表 128256，$$N = 405.85 \times 10^9$$。

**状态放置**（16K GPU、$$s = 8192$$ 档，ZeRO-1 式的分布式优化器）：

| 项 | 计算 | 结果 |
|---|---|---:|
| 每卡参数份额 | $$N_{local} = 405.85B / (8 \times 16)$$ | 3.17B |
| bf16 参数 | $$2 \times 3.17B$$ | 6.3 GB |
| bf16 梯度 | | 6.3 GB |
| 优化器（fp32 × 3） | $$12 \times 3.17B / N_d = 38\ \text{GB} / 128$$ | 0.3 GB（ZeRO-1 把 38 GB 切成 0.3 GB） |
| 常驻合计 | | ≈ 13.0 GB（12.1 GiB） |
| 每层激活（每卡） | $$34 \times 8192 \times 16384 / 8$$（FlashAttention，SP 已切 $$1/N_t$$，$$b = 1$$） | 570 MB |
| 每 stage 层数与峰值激活 | $$126 / 16 \approx 8$$ 层；1F1B 下 stage 0 在途 ≤ 16 个 micro-batch → $$8 \times 16 \times 570$$ MB | ≈ 73 GB |

Table: Llama 3 405B 的状态放置

最后一行说明了两件事：

1. 常驻状态只有 13 GB，80 GB 显存的大头是**在途激活**；
2. 13 GB 加 73 GB 已经超过 80 GB；按 Llama 式层的系数（405B 是 38.25，见[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html#3-三档模型的激活)），激活还要再多 12%。选择性重计算在这里帮不上：$$34sbh$$ 里本来就没有分数矩阵；加大 $$v$$ 只会让在途激活更多。能用的是按层或全量重计算，或者减少在途的 micro-batch（[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)）。

Llama 3 论文说 405B 在 8K 序列上没有开激活重计算，靠的是可调的流水线调度，加上主动释放后面不再用到的张量（包括每个 stage 的输入输出）。所以 73 GB 是按标准 1F1B 在途数算出来的上界。

**通信量**（global batch 16M token → 每 step 2048 个序列，每个 DP 副本 16 个，$$b = 1$$ 则 $$m = 16$$；每 token 2524 GFLOP，整步 $$4.2 \times 10^{22}$$ FLOP，16384 × 989 TFLOPS 标称下限 2.6 s，41% MFU 下 step 约 6.4 s）：

| 维度 | 计算 | 每卡每 step | 链路 | 备注 |
|---|---|---:|---|---|
| TP | 4 × AR(268 MB) × 8 层 × 16 mb = 4 × 470 MB × 126 | ≈ 237 GB | NVLink | 237 GB / 6.4 s ≈ 37 GB/s 每卡平均 |
| PP | 2 × 33.5 MB × 16 mb | ≈ 1.07 GB | IB | |
| DP | RS(6.3 GB) + AG(6.3 GB) | ≈ 12.6 GB | IB | 与反向重叠；12.6 GB / 50 GB/s = 0.25 s ≪ 6.4 s |
| CP | — | — | | $$N_c = 1$$ |

Table: Llama 3 405B 各维度的通信量

长上下文档（$$s = 131072$$，CP = 16，每卡仍是 8192 个 token；每个 DP 组 16 条序列，$$b = 1$$ 则 $$m = 16$$）：

| 维度 | 计算 | 每卡每 step | 链路 | 备注 |
|---|---|---:|---|---|
| TP | 每卡序列长和 $$m$$ 都不变，与上面相同 | ≈ 237 GB | NVLink | |
| CP（Ring） | K/V 块 = 8192 × 2 × (1024 / 8) × 2 B = 4.19 MB；3 × 15 × 4.19 MB × 126/16 层 × 16 mb | ≈ 24 GB | IB | 可与注意力重叠 |
| CP（all-gather K/V，Llama 3 的做法） | 2 × 15 × 4.19 MB × 126/16 层 × 16 mb | ≈ 16 GB | IB | 在关键路径上，全部露出也只有 16 / 50 ≈ 0.3 s |
| CP（Ulysses） | 4 × 15/16 × (33.5 + 2.1) MB × 126/16 层 × 16 mb | ≈ 17 GB | IB | $$N_c = 16 >$$ K/V 头数 / $$N_t$$ = 1，不可行 |
| PP | 2 × 33.5 MB × 16 | ≈ 1.07 GB | IB | |
| DP | $$N_d \times N_c = 128$$ 个副本，RS + AG | 仍 ≈ 12.6 GB | IB | |
| 气泡 | $$(16 - 1)/(16 + 15)$$（$$v = 1$$）；$$v = 8$$ 时 $$(15/8)/(16 + 15/8)$$ | 48% / 10.5% | | |

Table: Llama 3 405B 长上下文档的通信量

CP 那一行是 GQA 的功劳：K/V 总维度 1024 只有 $$h$$ 的 1/16，再被 TP 切 8 份，每卡每块 K/V 只有 4 MB，序列长 16 倍，跨节点通信只多了 16 GB（all-gather）到 24 GB（Ring）。这正是"CP 放在 TP 之外、PP 之内"的实例——它跨节点，通信量与 DP 是同一量级。

气泡一行则解释了为什么 405B 的 PP = 16 不是灾难：16384 卡两档的 $$m$$ 都是 16，$$v = 1$$ 的气泡是 48%，光这一项就让 MFU 上限只剩 52%，与论文报告的 41% 和 38% 很难相容，所以实际调度里 stage 必须再切（interleaved，$$v > 1$$）；论文第 3.3 节写明用的就是 interleaved 调度，每个流水线 rank 上放 $$V$$ 个 stage，气泡率 $$\frac{PP - 1}{V \cdot M}$$。这是 [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) 比较两种 1F1B 实现、[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html) 讨论 micro-batch 与 $$v$$ 取值的起点。

### 4. 三框架对照

三个框架实现的是同一张表，但各自覆盖的格子与默认取向不同——源码细节是后面四篇的内容（[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)、[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)）：

| | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| DP/ZeRO | DDP + 分布式优化器（ZeRO-1）；Megatron-FSDP（到 ZeRO-3）：v2 为主线，v1 与 PyTorch FSDP2 后端计划弃用 | ZeRO-1/2/3 全部<br/>offload<br/>ZeRO++ 的分层与量化通信 | FSDP2 `fully_shard`（ZeRO-3）<br/>`fsdp_reshard_after_forward`、`fsdp_defer_gradient_reduction` 调每 step 的通信次数<br/>HSDP 由 2D mesh |
| TP + SP | `ColumnParallelLinear` / `RowParallelLinear`，手写 `mappings.py` 的通信 | 自带 AutoTP（可与 ZeRO-3 组合），或用 Megatron 的层 | `ColumnParallelLinear` / `RowParallelLinear`，`forward` 里显式发通信<br/>布局由 `ShardingConfig` 声明 |
| CP | Transformer Engine 的 ring attention；dp-cp 组归约梯度 | DeepSpeed-Ulysses（按头 all-to-all） | 注意力内核前 all-gather K/V，或 Ulysses（按头 all-to-all） |
| PP | `schedules.py` 的 1F1B / interleaved，过程式写法 | `pipe/` 引擎，1F1B 与 DualPipeV | `torch.distributed.pipelining` 的 `Schedule*` 类，声明式动作表 |
| EP | `token_dispatcher.py`（all-to-all / all-gather / flex） | MoE 层 + expert parallel 组 | `token_dispatcher.py`（all-to-all / DeepEP / HybridEP） |
| 进程组 | `parallel_state.py` 建组，order "tp-cp-ep-dp-pp"<br/>以 `ProcessGroupCollection` 传递 | `groups.py` | DeviceMesh（`device_mesh.py`），维度命名 |

Table: 三框架对并行策略的覆盖

三者对同一格子的选择差异，多数可以从五元组解释：

- Megatron 长期只做 ZeRO-1，是因为 ZeRO-1 拿掉了 74% 的显存却不花通信，其余靠 TP/PP 解决；
- DeepSpeed 从 ZeRO-3 出发，是因为它对用户模型零侵入；
- torchtitan 用 FSDP2 + DTensor，是因为 per-parameter 分片让各维度可以自由组合。

### 5. 原语 ↔ 并行对应表

通信原语与并行策略的对应关系见下表，本系列只用到这五个原语的语义与通信量：

| 原语 | 语义 | 每卡通信量 | 服务于 |
|---|---|---|---|
| all-reduce | 所有卡的 buffer 求和，结果每卡一份 | ≈ 2S | DP 梯度<br/>TP（无 SP）每层 2 + 2 次<br/>HSDP 组间梯度 |
| all-gather | 每卡一段，拼成完整的一份给每卡 | ≈ S | ZeRO-1/2 更新后的参数<br/>ZeRO-3/FSDP 前向与反向前的参数<br/>SP 进列切层前的激活 |
| reduce-scatter | 每卡一份完整输入，求和后每卡拿一段 | ≈ S | ZeRO-1/2/3 的梯度<br/>SP 行切层后的激活 |
| all-to-all | 第 i 卡的第 j 块发给第 j 卡（转置） | ≈ S<br/>n(n−1) 条流 | EP 的 token dispatch / combine<br/>Ulysses 的 Q/K/V/O 转置 |
| send / recv | 一对一 | S | PP 的 stage 边界激活与梯度<br/>Ring Attention 的 K/V 块 |

Table: 通信原语与并行策略的对应

可以这么记：**all-reduce 给复制的状态用，all-gather / reduce-scatter 给分片的状态用，all-to-all 给按路由或按维度转置的激活用，send/recv 给流水和环用**。看到一个训练任务的通信 profile 里各原语的占比，就能反推它的并行配置。

## 八、train-ledger：用代码把本篇的账算一遍

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) 的账本给出一个模型的四类状态字节数；本篇给它加上并行维度：输入 `ParallelConfig(tp, pp, dp, cp, ep, zero_stage, …)`，输出每卡常驻状态与每 step 各并行维度、各原语的通信字节数，以及 PP 气泡率。它只依赖《训练任务的状态解剖》的 `ledger.model.ModelSpec` 与 `ledger.memory.state_bytes()`，不依赖 torch。

### 1. 接口

| 对象 | 字段或函数 | 对应正文 |
|---|---|---|
| `ParallelConfig`（输入） | `tp`、`pp`、`dp`、`cp`、`ep`：五个并行度<br/>`zero_stage`、`hsdp_shard`：DP 一侧切到哪一级<br/>`reshard_after_forward`、`defer_grad_reduction`：ZeRO-3 / FSDP 每 step 取几次参数、归约几次梯度<br/>`sequence_parallel`、`cp_kind`：SP 开关，CP 用 Ring、all-gather K/V 还是 Ulysses<br/>`micro_batch`、`num_microbatches`、`vp`：PP 的 $$b$$、$$m$$、$$v$$ | 第二至六章 |
| `Placement.per_gpu`（输出） | 每卡的参数、梯度、优化器状态字节（`StateBytes`） | 第二章第 4 节、第七章第 3 节 |
| `Placement.comms`（输出） | 每条 `Comm`：维度、原语、链路、每卡每 step 发出的字节、能否重叠 | 第七章第 1 节五元组大表 |
| `Placement.bubble_fraction`（输出） | PP 气泡占总时间的份额 | 第五章第 2 节 |
| 依赖 | [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的 `ModelSpec`、`StateBytes`、`state_bytes()` | — |

Table: ledger/parallel.py 的接口

### 2. 代码

```python title="ledger/parallel.py（一）：原语的字节数与并行配置"
"""train-ledger / ledger/parallel.py -- parallelism as state placement.

Input : ModelSpec + StateBytes (from article 1) + ParallelConfig
Output: per-GPU state bytes and per-step communication bytes, broken down
        by parallel dimension and by collective type.

Interface relied upon from article 1 (kept minimal on purpose):
  ledger.model.ModelSpec   fields: layers, hidden, heads, vocab, seq_len,
                           ffn_hidden, params  (optional: kv_heads)
  ledger.memory.StateBytes fields: params_bytes, grads_bytes, optim_bytes
  ledger.memory.state_bytes(model, precision, optimizer) -> StateBytes
No torch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ledger.model import ModelSpec
from ledger.memory import StateBytes, state_bytes

# --------------------------------------------------------------------------
# collectives: bytes each rank sends (== receives) for a payload of S bytes.
# S follows the usual convention: all_reduce -> per-rank buffer; all_gather /
# reduce_scatter / all_to_all -> total (concatenated) size; send_recv -> message.
# --------------------------------------------------------------------------
def coll_bytes(kind: str, n: int, S: float) -> float:
    if n <= 1 and kind != "send_recv":
        return 0.0
    if kind == "all_reduce":
        return 2 * (n - 1) / n * S
    if kind in ("all_gather", "reduce_scatter", "all_to_all"):
        return (n - 1) / n * S
    if kind == "send_recv":
        return S
    raise ValueError(kind)


@dataclass
class MoESpec:
    num_experts: int = 1
    topk: int = 1
    expert_fraction: float = 0.0     # share of params living in experts
    capacity_factor: float = 1.0     # >1 models padding / imbalance (rho)


@dataclass
class ParallelConfig:
    tp: int = 1
    pp: int = 1
    dp: int = 1
    cp: int = 1
    ep: int = 1
    zero_stage: int = 0              # 0 = DDP, 1/2/3 = ZeRO-1/2/3 (3 == FSDP)
    sequence_parallel: bool = True   # Megatron SP inside the TP group
    cp_kind: str = "ring"            # "ring" | "allgather" | "ulysses"
    reshard_after_forward: bool = True   # ZeRO-3 / FSDP2: free full params after forward
    defer_grad_reduction: bool = False   # ZeRO-3 / FSDP2: reduce-scatter only once per step
    hsdp_shard: int | None = None    # HSDP: shard group size (None = flat)
    micro_batch: int = 1
    num_microbatches: int = 1
    vp: int = 1                      # virtual stages per PP rank (interleaved 1F1B)
    act_bytes: int = 2               # bf16 activations
    moe: MoESpec = field(default_factory=MoESpec)

    @property
    def world(self) -> int:
        return self.tp * self.pp * self.dp * self.cp

    @property
    def grad_replicas(self) -> int:
        """ranks holding a replica of the same parameter shard: gradients are
        reduced over dp x cp (Megatron's dp-cp group)."""
        return self.dp * self.cp


@dataclass
class Comm:
    dim: str                         # "tp" | "cp" | "pp" | "dp" | "ep"
    kind: str                        # collective type
    link: str                        # "nvlink" | "ib"
    bytes: float                     # per GPU per step (sent)
    overlap: str                     # "yes" | "partial" | "no"


@dataclass
class Placement:
    per_gpu: StateBytes
    comms: list[Comm]
    bubble_fraction: float           # PP bubble as share of total step time
    tokens_per_gpu_per_mb: int

    def total_bytes(self, dim: str | None = None) -> float:
        return sum(c.bytes for c in self.comms if dim is None or c.dim == dim)

    def by_kind(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for c in self.comms:
            out[c.kind] = out.get(c.kind, 0.0) + c.bytes
        return out
```

**说明**：

- 通信量按第一章的口径计算：`coll_bytes` 返回每卡**发出**的字节数，all-reduce 用 $$2(n-1)/n$$、其余三个集合原语用 $$(n-1)/n$$。

```python title="ledger/parallel.py（二）：每卡常驻状态、一层激活与气泡率"
def _shard_factors(cfg: ParallelConfig) -> tuple[float, float, float]:
    """(params, grads, optim) divisors from the ZeRO stage over the DP replicas."""
    n = cfg.grad_replicas if cfg.hsdp_shard is None else cfg.hsdp_shard
    p = n if cfg.zero_stage >= 3 else 1
    g = n if cfg.zero_stage >= 2 else 1
    o = n if cfg.zero_stage >= 1 else 1
    return p, g, o


def per_gpu_state(model: ModelSpec, st: StateBytes, cfg: ParallelConfig) -> StateBytes:
    """model-parallel (tp, pp, ep) divides every byte; ZeRO divides by stage."""
    fp, fg, fo = _shard_factors(cfg)
    mp = cfg.tp * cfg.pp
    dense, expert = 1.0 - cfg.moe.expert_fraction, cfg.moe.expert_fraction

    def split(total: float, zero_div: float) -> float:
        # expert params are additionally split by EP; their DP group is dp/ep
        d = total * dense / mp / zero_div
        e = total * expert / (mp * cfg.ep) / max(zero_div / cfg.ep, 1.0)
        return d + e

    return StateBytes(
        params_bytes=int(split(st.params_bytes, fp)),
        grads_bytes=int(split(st.grads_bytes, fg)),
        optim_bytes=int(split(st.optim_bytes, fo)),
    )


def activation_bytes_per_layer(model: ModelSpec, cfg: ParallelConfig, flash: bool = True) -> float:
    """Korthikanti et al. 2022: s*b*h*(34 + 5*a*s/h) bytes per layer, divided by
    TP (with SP the whole term) and by CP; FlashAttention drops the 5*a*s/h term."""
    s, b, h, a = model.seq_len, cfg.micro_batch, model.hidden, model.heads
    per = s * b * h * 34.0
    if not flash:
        per += 5.0 * a * s * s * b
    return per / (cfg.tp * cfg.cp)


def pp_bubble_fraction(p: int, m: int, vp: int = 1) -> float:
    """1F1B / GPipe: (p-1) idle slots against m useful ones per stage.
    Interleaved 1F1B with vp chunks shrinks each slot by 1/vp."""
    if p <= 1:
        return 0.0
    bubble = (p - 1) / vp
    return bubble / (m + bubble)
```

**说明**：

- 气泡率返回的是占总时间的份额 $$\frac{(p-1)/v}{m + (p-1)/v}$$。
- 这里的激活估算只给一层、一个 micro-batch 的数，在途 micro-batch 数与重计算策略是 [《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html) 的内容。

```python title="ledger/parallel.py（三）：place() 逐维度记通信"
def place(model: ModelSpec, st: StateBytes, cfg: ParallelConfig) -> Placement:
    L_stage = model.layers / cfg.pp
    m = cfg.num_microbatches
    tok = model.seq_len * cfg.micro_batch // cfg.cp            # tokens per GPU per micro-batch
    S_act = tok * model.hidden * cfg.act_bytes                 # one activation tensor
    comms: list[Comm] = []

    # ---- TP: 2 collectives fwd + 2 bwd per layer on an activation-sized tensor
    if cfg.tp > 1:
        per_call = coll_bytes("all_reduce", cfg.tp, S_act)     # AG + RS pair costs the same
        total = 4 * per_call * L_stage * m
        if cfg.sequence_parallel:
            comms.append(Comm("tp", "all_gather", "nvlink", total / 2, "partial"))
            comms.append(Comm("tp", "reduce_scatter", "nvlink", total / 2, "partial"))
        else:
            comms.append(Comm("tp", "all_reduce", "nvlink", total, "no"))

    # ---- CP: ring passes K,V blocks (and dK,dV in bwd); "allgather" gathers K,V once and
    #      reduce-scatters dK,dV; Ulysses all-to-alls Q,O (width h) and K,V (width kv_dim)
    if cfg.cp > 1:
        kv_heads = getattr(model, "kv_heads", None) or model.heads
        head_dim = model.hidden // model.heads
        kv_block = tok * 2 * (kv_heads * head_dim / cfg.tp) * cfg.act_bytes       # K and V, this rank's heads
        if cfg.cp_kind == "ring":
            per_layer = 3 * (cfg.cp - 1) * kv_block            # fwd: K,V ; bwd: K,V + dK,dV
            comms.append(Comm("cp", "send_recv", "ib", per_layer * L_stage * m, "yes"))
        elif cfg.cp_kind == "allgather":
            total = (cfg.cp - 1) * kv_block * L_stage * m      # fwd: K,V ; bwd: dK,dV, same size
            comms.append(Comm("cp", "all_gather", "ib", total, "no"))
            comms.append(Comm("cp", "reduce_scatter", "ib", total, "no"))
        else:
            per_layer = 4 * coll_bytes("all_to_all", cfg.cp, S_act / cfg.tp + kv_block / 2)
            comms.append(Comm("cp", "all_to_all", "ib", per_layer * L_stage * m, "no"))

    # ---- PP: activations cross stage boundaries; with SP the tensor is 1/tp of S_act
    if cfg.pp > 1:
        S_pp = S_act / (cfg.tp if cfg.sequence_parallel else 1)
        comms.append(Comm("pp", "send_recv", "ib", 2 * S_pp * m * cfg.vp, "yes"))

    # ---- DP / ZeRO / FSDP / HSDP on this GPU's own (tp, pp) shard of the model
    n = cfg.grad_replicas
    local_params = st.params_bytes / (cfg.tp * cfg.pp)         # bf16 params on this rank
    local_grads = st.grads_bytes / (cfg.tp * cfg.pp)
    if n > 1:
        shard_n = cfg.hsdp_shard or n
        repl_n = n // shard_n
        if cfg.zero_stage == 0:
            comms.append(Comm("dp", "all_reduce", "ib", coll_bytes("all_reduce", n, local_grads), "yes"))
        else:
            # passes per step. ZeRO-1 reduces once, after the last micro-batch; ZeRO-2/3 reduce
            # after every backward. ZeRO-1/2 gather updated params once; ZeRO-3 gathers before
            # each forward and backward unless the full params are kept.
            rs = 1 if cfg.zero_stage == 1 or cfg.defer_grad_reduction else m
            if cfg.zero_stage < 3:
                ag = 1
            elif cfg.defer_grad_reduction:                     # params kept between a backward and the next forward
                ag = m + 1 if cfg.reshard_after_forward else 1
            else:
                ag = 2 * m if cfg.reshard_after_forward else m
            comms.append(Comm("dp", "reduce_scatter", "ib", rs * coll_bytes("reduce_scatter", shard_n, local_grads), "yes"))
            comms.append(Comm("dp", "all_gather", "ib", ag * coll_bytes("all_gather", shard_n, local_params), "yes"))
            if repl_n > 1:                                     # HSDP: reduce across replica groups
                comms.append(Comm("dp", "all_reduce", "ib",
                                  coll_bytes("all_reduce", repl_n, local_grads / shard_n), "yes"))

    # ---- EP: dispatch + combine all-to-all, fwd and bwd, on routed tokens
    if cfg.ep > 1 and cfg.moe.num_experts > 1:
        routed = tok * model.hidden * cfg.act_bytes * cfg.moe.topk * cfg.moe.capacity_factor
        per_layer = 4 * coll_bytes("all_to_all", cfg.ep, routed)
        comms.append(Comm("ep", "all_to_all", "ib", per_layer * L_stage * m, "partial"))

    return Placement(per_gpu_state(model, st, cfg), comms,
                     pp_bubble_fraction(cfg.pp, m, cfg.vp), tok)
```

**说明**：

- TP 的 all-gather + reduce-scatter 对与一次 all-reduce 等价，所以 SP 打开时只是把同一份量拆成两行记。
- CP 的 K/V 块用 `kv_heads`（GQA）并除以 TP；`ModelSpec` 若没有 `kv_heads` 字段则退化为 MHA。
- DP 一段用的是本卡的 $$N_{\text{local}}$$——TP/PP 切了之后 DP 组内交换的只是本卡那一份；`grad_replicas` 是 $$N_d \times N_c$$，因为 CP 各卡持有同一份参数。
- ZeRO-3 / FSDP 的次数由 `reshard_after_forward` 和 `defer_grad_reduction` 两个开关决定，对应第二章第 3 节「FSDP2 在梯度累积下每 step 的通信次数」那张表。
- HSDP 通过 `hsdp_shard` 打开，多出一行组间 all-reduce；它按 torchtitan 的做法每 step 只做一次。

`report()` 调 `state_bytes()` 与 `place()`，按下一节输出的格式逐行打印：配置一行、每卡状态一行、一层激活一行、气泡率一行、每条 `Comm` 一行、按链路分的合计一行；`fmt()` 沿用《训练任务的状态解剖》的 `ledger/memory.py`，按十进制单位换算。`report()` 只管打印，这里不贴。文件末尾用它跑八组配置：

```python title="ledger/parallel.py（四）：八组配置"
if __name__ == "__main__":
    from ledger.model import llama3_405b, llama3_70b

    # Llama 3 405B, 16384 GPUs (Table 4 of the Llama 3 paper), global batch 16M tokens
    # s = 8192: TP=8 CP=1 PP=16 DP=128, 16 sequences per DP group
    m405 = llama3_405b()
    report(m405, ParallelConfig(tp=8, cp=1, pp=16, dp=128, zero_stage=1,
                                micro_batch=1, num_microbatches=16))
    # s = 131072: TP=8 CP=16 PP=16 DP=8, 16 sequences per DP group
    m405_long = llama3_405b(); m405_long.seq_len = 131072
    report(m405_long, ParallelConfig(tp=8, cp=16, pp=16, dp=8, zero_stage=1,
                                     micro_batch=1, num_microbatches=16))
    # same model, ZeRO-3 / FSDP only over 16384 GPUs; one sequence per GPU
    report(m405, ParallelConfig(dp=16384, zero_stage=3, micro_batch=1, num_microbatches=1))
    # 70B on 1024 GPUs, 512 sequences per step: two PP placements ...
    m70 = llama3_70b()
    report(m70, ParallelConfig(tp=8, pp=8, dp=16, zero_stage=1, num_microbatches=32))
    report(m70, ParallelConfig(tp=8, pp=4, dp=32, zero_stage=1, num_microbatches=16, vp=2))
    # ... and TP + FSDP without PP: default, deferred reduction, and no reshard after forward
    for defer, reshard in ((False, True), (True, True), (True, False)):
        report(m70, ParallelConfig(tp=8, dp=128, zero_stage=3, num_microbatches=4,
                                   defer_grad_reduction=defer, reshard_after_forward=reshard))
```

### 3. 输出与对账

运行输出（`python -m ledger.parallel`，`ledger/model.py` 里的 `llama3_405b()` / `llama3_70b()` 是 [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) 定义的模型规格，`kv_heads=8`；1 GB = $$10^9$$ 字节，梯度按 bf16 计）：

```text title="python -m ledger.parallel 的输出：405B 与 70B 的八组配置"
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
llama3-70b: s=8192 tp=8 cp=1 pp=8 dp=16 zero=1 mb=1 m=32 v=1 -> 1024 GPUs
  per-GPU state : params    2.20 GB  grads    2.20 GB  optim  826.80 MB  total    5.24 GB
  activation/layer/GPU (34sbh, 1 mb):  285.21 MB   layers/stage 10.0   tokens/GPU/mb 8192
  PP bubble fraction: 0.179
  tp  all_gather      nvlink   150.32 GB  overlap=partial
  tp  reduce_scatter  nvlink   150.32 GB  overlap=partial
  pp  send_recv       ib         1.07 GB  overlap=yes
  dp  reduce_scatter  ib         2.07 GB  overlap=yes
  dp  all_gather      ib         2.07 GB  overlap=yes
  total per GPU per step:  305.86 GB  (nvlink  300.65 GB, ib    5.21 GB)
llama3-70b: s=8192 tp=8 cp=1 pp=4 dp=32 zero=1 mb=1 m=16 v=2 -> 1024 GPUs
  per-GPU state : params    4.41 GB  grads    4.41 GB  optim  826.80 MB  total    9.65 GB
  activation/layer/GPU (34sbh, 1 mb):  285.21 MB   layers/stage 20.0   tokens/GPU/mb 8192
  PP bubble fraction: 0.086
  tp  all_gather      nvlink   150.32 GB  overlap=partial
  tp  reduce_scatter  nvlink   150.32 GB  overlap=partial
  pp  send_recv       ib         1.07 GB  overlap=yes
  dp  reduce_scatter  ib         4.27 GB  overlap=yes
  dp  all_gather      ib         4.27 GB  overlap=yes
  total per GPU per step:  310.27 GB  (nvlink  300.65 GB, ib    9.62 GB)
llama3-70b: s=8192 tp=8 cp=1 pp=1 dp=128 zero=3 defer=False reshard=True mb=1 m=4 v=1 -> 1024 GPUs
  per-GPU state : params  137.80 MB  grads  137.80 MB  optim  826.80 MB  total    1.10 GB
  activation/layer/GPU (34sbh, 1 mb):  285.21 MB   layers/stage 80.0   tokens/GPU/mb 8192
  PP bubble fraction: 0.000
  tp  all_gather      nvlink   150.32 GB  overlap=partial
  tp  reduce_scatter  nvlink   150.32 GB  overlap=partial
  dp  reduce_scatter  ib        70.00 GB  overlap=yes
  dp  all_gather      ib       140.01 GB  overlap=yes
  total per GPU per step:  510.66 GB  (nvlink  300.65 GB, ib  210.01 GB)
llama3-70b: s=8192 tp=8 cp=1 pp=1 dp=128 zero=3 defer=True reshard=True mb=1 m=4 v=1 -> 1024 GPUs
  per-GPU state : params  137.80 MB  grads  137.80 MB  optim  826.80 MB  total    1.10 GB
  activation/layer/GPU (34sbh, 1 mb):  285.21 MB   layers/stage 80.0   tokens/GPU/mb 8192
  PP bubble fraction: 0.000
  tp  all_gather      nvlink   150.32 GB  overlap=partial
  tp  reduce_scatter  nvlink   150.32 GB  overlap=partial
  dp  reduce_scatter  ib        17.50 GB  overlap=yes
  dp  all_gather      ib        87.50 GB  overlap=yes
  total per GPU per step:  405.65 GB  (nvlink  300.65 GB, ib  105.00 GB)
llama3-70b: s=8192 tp=8 cp=1 pp=1 dp=128 zero=3 defer=True reshard=False mb=1 m=4 v=1 -> 1024 GPUs
  per-GPU state : params  137.80 MB  grads  137.80 MB  optim  826.80 MB  total    1.10 GB
  activation/layer/GPU (34sbh, 1 mb):  285.21 MB   layers/stage 80.0   tokens/GPU/mb 8192
  PP bubble fraction: 0.000
  tp  all_gather      nvlink   150.32 GB  overlap=partial
  tp  reduce_scatter  nvlink   150.32 GB  overlap=partial
  dp  reduce_scatter  ib        17.50 GB  overlap=yes
  dp  all_gather      ib        17.50 GB  overlap=yes
  total per GPU per step:  335.65 GB  (nvlink  300.65 GB, ib   35.00 GB)
```

每一组都对应正文的一处：

- **第 1、2 组**是第七章第 3 节的 Llama 3 两档 16384 卡配置。TP 的 237 GB、DP 的 12.6 GB、PP 的 1.07 GB、CP（按 Ring 计）的 24 GB、48% 的气泡都从这里来。把 `cp_kind` 换成 `"allgather"`，CP 一项是 15.9 GB。
- **第 3 组**是"如果 405B 只用 FSDP"。常驻状态只有 396 MB，但有三道坎：
  1. batch 不够分。每 step 只有 2048 条序列，16384 张卡每卡一条要 16384 条，是原来的 8 倍。
  2. 激活放不下。一层 4.56 GB × 126 层是 575 GB。
  3. 通信太大。每个 micro-batch 每卡要在 IB 上搬 2.43 TB，50 GB/s 下近 49 秒。$$3N$$ 作用在**整个模型**上，而 TP × PP = 128 能把 $$N$$ 缩到 1/128。
- **第 4、5 组**是 70B 在 1024 卡、每 step 512 条序列下的两种 PP 放置。TP 8 / PP 8 与 TP 8 / PP 4 的 NVLink 流量一样（TP 通信只与总层数和每卡每 step 的序列数有关），差别在 PP 的气泡（18% 对 8.6%，后者用了 $$v = 2$$）和每卡常驻显存（5.24 GB 对 9.65 GB）。
- **第 6 到 8 组**去掉 PP，换成分片组 128 卡的 FSDP。PP = 1，每卡那份参数是第 5 组的 4 倍，$$m = 4$$。默认设置每 step 在 IB 上搬 210 GB，是第 5 组的约 22 倍；打开延迟归约降到 105 GB；再加前向后不 reshard 降到 35 GB，约 3.6 倍，代价是累积期间常驻完整的 bf16 参数和完整的梯度。输出里的 `per-GPU state` 只算分片，不含这两份。它们放不放得下、藏不藏得住，[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)接着算。

这个脚本给出的是**每卡显存与通信量**，还没有时间。把通信量换成时间需要链路带宽与重叠效率，把气泡率换成 MFU 需要 micro-batch 大小与重计算策略——这些是 [《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html) 的内容。而在此之前，先要看清三个框架各自是怎么把本篇的每一行变成代码的。

## 九、本文小结

### 1. 要点回顾

- 并行策略是**状态的放置方案**：四种状态（参数、梯度、优化器状态、激活）× 六种切法，每一个"切"对应一种通信。DP 系（DP/ZeRO/FSDP）决定同一参数的副本之间如何分工，模型并行系（TP/PP/CP/EP）决定一份模型如何切开，两者正交，真实配置是乘积。
- **DP** 什么都不切、通信 $$2N$$，与 $$N_d$$ 无关、可与反向重叠。**ZeRO-1** 切优化器状态（拿掉 74% 显存）、**ZeRO-2** 再切梯度，通信仍是 $$2N$$（all-reduce = reduce-scatter + all-gather）。**ZeRO-3** 切参数，每个 micro-batch 通信 $$3N$$ 个元素：前向 all-gather 新增 $$N$$，反向 all-gather 新增 $$N$$，省掉优化器后的 all-gather $$N$$，净增 $$N$$；不 reshard 则回到 $$2N$$、显存等于 ZeRO-2。有 $$m$$ 个 micro-batch 时默认是 $$3N \cdot m$$，延迟归约是 $$(m+2)N$$，再加不 reshard 是 $$2N$$。
- **FSDP1** 把一层拍平成 `FlatParameter`；**FSDP2** 每参数一个 `Shard(0)` 的 DTensor，通信次数相同、可组合性质变。**HSDP** 组内 ZeRO-3 走 NVLink、组间 all-reduce 只剩 $$2N/N_s$$，代价是显存只省 $$N_s$$ 倍。
- **TP** 列切 + 行切配对，每层前向 2 次、反向 2 次 all-reduce，载荷是激活 $$sbh$$；参数/梯度/优化器状态的切分免费；通信在关键路径上、不可重叠，所以锁在 NVLink 内、$$N_t \le 8$$。**SP** 把 all-reduce 拆成 all-gather + reduce-scatter，通信不变、层边界激活再切 $$1/N_t$$，总是随 TP 打开。
- **CP** 切注意力本身。Ring Attention 点对点传 K/V，每层 $$\approx 12sbh_{kv}$$ 字节、与 $$N_c$$ 无关、可重叠、可跨节点、$$N_c$$ 无上限；Ulysses 每层 8 次 all-to-all，MHA 下 $$\approx 16sbh/N_c$$ 字节，随 $$N_c$$ 下降但 $$N_c \le$$ K/V 头数 $$/ N_t$$。GQA + TP 下 Ulysses 被头数上限排除，剩 Ring 和 all-gather K/V；Llama 3 用的是 all-gather K/V。
- **PP** 按层切，通信最小（$$2m$$ 个层边界张量，点对点、可重叠），代价是气泡 $$\frac{p-1}{m}$$（相对理想时间）、$$\frac{p-1}{m+p-1}$$（占总时间）。1F1B 不减气泡、把激活从 $$O(m)$$ 降到 $$O(p)$$；interleaved 用 $$v$$ 个 virtual stage 把气泡降到 $$\frac{p-1}{vm}$$、通信乘 $$v$$；zero-bubble 把反向拆成 $$B$$ 与 $$W$$、用 $$W$$ 填气泡。
- **EP** 切专家：路由 → 按目标卡排序 → dispatch（all-to-all）→ 本地专家 grouped GEMM → combine（split 互换的 all-to-all）→ 加权求和；反向原路返回，每层 2 + 2 次 all-to-all、载荷 token × $$k$$ × $$h$$，$$N_e(N_e-1)$$ 条流、在关键路径上，分块流水能藏一部分；负载不均 $$\rho$$ 同时乘在通信与计算上，容量因子 $$C = \lceil \text{CF} \cdot Tk/E \rceil$$ 定上界、辅助损失或偏置调路由；$$N_e$$ 从 $$N_d$$ 里划出，专家参数的 DP 组是 $$N_d/N_e$$。
- **训练 vs 推理**：推理只有权重与 KV cache 两种状态，ZeRO 系整个消失、DP 退化成多实例、TP 切 KV cache 且每个 decode step 都在关键路径上（在意延迟而非带宽）、PP 用并发请求而不是 micro-batch 填气泡。推理侧的并行是本篇的子集。
- 本篇的每个机制都能在**一台笔记本的 4 个 CPU 进程**上用 gloo 后端真跑（[`ai-learning-labs/large-scale-training/02_parallelism_toys.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/large-scale-training/02_parallelism_toys.py)）：RS + AG = AR、TP 的 f / g、Ring Attention 的 send/recv + online softmax、GPipe 的激活前传梯度回传、EP 的两次 all-to-all，前向与反向都与单进程逐格相等。
- **组合顺序** TP → CP → PP → DP：TP 不可重叠必须节点内；CP 决定每卡序列长；PP 是放下参数的最后一道闸、通信最小可放最远；DP 用满其余的卡、逻辑上包着一切。物理 rank 排布把 PP 放最远（Megatron 默认 `"tp-cp-ep-dp-pp"`）。
- **Llama 3 405B**（TP 8 / PP 16 / DP 128，$$s$$ = 8K）：每卡常驻 13 GB、在途激活可达 73 GB；每 step TP 237 GB NVLink、DP 12.6 GB IB、PP 1.07 GB IB；$$m = 16$$、$$v = 1$$ 的气泡是 48%，stage 必须再切（论文用 interleaved 调度）。长上下文档 CP = 16 只多 16 GB（all-gather K/V）到 24 GB（Ring）的 IB 通信，GQA 是原因。

### 2. 本篇涉及的源码位置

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
| [`ai-learning-labs/large-scale-training/02_parallelism_toys.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/large-scale-training/02_parallelism_toys.py) | 本篇的 toy：`zero` / `tp` / `ring` / `ulysses` / `pp` / `ep` / `bubble` / `mesh`，4 个 CPU 进程 + gloo，十秒跑完 |
| train-ledger `ledger/parallel.py` | 并行配置 → 每卡状态与通信量，代码、输出与对账见[第八章](#八train-ledger用代码把本篇的账算一遍) |

Table: 本篇涉及的源码位置

> **一个 bf16 参数在 Megatron-LM、DeepSpeed、torchtitan 里各自存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？**

## 十、自测

1. DP、ZeRO-1、ZeRO-2、ZeRO-3 各切什么？每 step 的通信量各多少（以参数量 $$N$$ 计）？

   <details markdown="1"><summary>答案</summary>

   DP 不切，$$2N$$；ZeRO-1 切优化器状态，$$2N$$；ZeRO-2 再切梯度，$$2N$$（all-reduce 本来就是 RS + AG）；ZeRO-3 再切参数，每个 micro-batch $$3N$$（前向 AG $$N$$ + 反向 AG $$N$$ + RS $$N$$；省掉了优化器后的 AG），默认 $$m$$ 个 micro-batch 就是 $$3N \cdot m$$。单位都是元素，bf16 乘 2 得字节。显存分别是 16、$$4 + 12/N_d$$、$$2 + 14/N_d$$、$$16/N_d$$ 字节 / 参数。

   </details>

2. TP 为什么必须锁在节点内、$$N_t \le 8$$？SP 改变了什么？

   <details markdown="1"><summary>答案</summary>

   TP 的 all-reduce 在每层的关键路径上（下一层要等结果），不可与计算重叠，且载荷 $$sbh$$ 每层 4 次——只有 NVLink 的带宽与延迟扛得住；跨节点走 IB 每层几十 µs × 4 × 80 层就是几十 ms。SP 把 all-reduce 拆成 all-gather + reduce-scatter，通信量不变，但层边界的激活（LayerNorm、dropout）也被切成 $$1/N_t$$。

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

7. 推理系统（vLLM）也有 DP / TP / PP / EP，为什么没有 ZeRO？它的 TP 与训练的 TP 在意的东西为什么不同？

   <details markdown="1"><summary>答案</summary>

   ZeRO 切的是优化器状态、梯度、参数三种常驻状态里的前两种（ZeRO-3 才切参数），推理没有前两种，也没有反向可以把 all-gather 藏进去，所以没有 ZeRO；权重放不下时直接 TP / PP。训练的 TP 每次 all-reduce 载荷是 $$sbh$$（几百 MB），在意带宽；推理 decode 时 $$s = 1$$、载荷只有 $$bh$$（几百 KB），但每生成一个 token 要走 80 层 × 2 次、每一次都在出 token 的关键路径上，在意延迟。

   </details>

[^q0]: 把每种并行看成**状态的放置方案**：四种状态（参数、梯度、优化器状态、激活）各选复制还是切分，每个「切」对应一种通信、一个时机、一条链路。**DP 系**：DP 什么都不切、每 step 通信 $$2N$$（梯度 all-reduce），与卡数无关、可与反向重叠；ZeRO-1 切优化器状态、ZeRO-2 再切梯度，通信仍 $$2N$$；ZeRO-3 / FSDP 切参数，前向和反向前都要 all-gather，每个 micro-batch 通信 $$3N$$ 个元素——在 DP 组上，可放节点间，能重叠（[第二章](#二数据并行与-zero切优化器状态梯度参数)）。**模型并行系**：TP 列切 + 行切配对，每层前向 2 次反向 2 次 all-reduce、载荷是激活 $$sbh$$，在关键路径上不可重叠，所以锁在 NVLink 内、$$N_t \le 8$$；SP 把它拆成 all-gather + reduce-scatter（[第三章](#三张量并行与序列并行)）；CP 切序列，attention 用 Ring 或 all-gather 传 K/V，GQA 下 K/V 小，可以跨节点（[第四章](#四上下文并行)）；PP 按层切，通信最小（层边界激活、点对点、可重叠），代价是气泡 $$\frac{p-1}{m}$$（[第五章](#五流水线并行)）；EP 切专家，每层 all-to-all、在关键路径上（[第六章](#六专家并行)）。**放哪一层**：通信不可重叠且量大的放最近（TP 节点内），可重叠的可以放远（DP、PP 节点间），组合顺序 TP → CP → PP → DP。Llama 3 405B 的 TP 8 / PP 16 / DP 128 每 step：TP 237 GB 走 NVLink、DP 12.6 GB 走 IB、PP 1.07 GB 走 IB（[第七章](#七组合多维并行与-llama-3-405b)）。
