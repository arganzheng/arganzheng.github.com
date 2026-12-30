---
layout: post
series: large-scale-training
title: "大规模训练工程（01）：训练任务的状态解剖——显存账与 MFU"
subtitle: "Anatomy of Training State: Memory Accounting and MFU"
tags: [Megatron, DeepSpeed, torchtitan, Distributed Training, MFU, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：Megatron Core 0.18.0 → 0.21.0，PyTorch 2.13.0 → 2.16.0。Megatron 的 FLOP 估算改由各层自己的 `estimate_flops()` 给出，第六章第 3 节按新源码重写；第四章第 3 节补上 Llama 式层（SwiGLU、GQA）自己的激活系数，每卡可用显存的范围重算。

一张 H100 有 80 GB 显存、标称 989 TFLOPS 的 bf16 算力。一个 70B 参数的模型，用 bf16 混合精度加 Adam 训练，参数、梯度和[优化器状态](# "tip: 优化器为每个参数额外维护的数：AdamW 是一阶矩 m、二阶矩 v 各一个 fp32，再加一份 fp32 主参数，共 12 字节/参数，占混合精度训练常驻显存的 3/4；第二章第 1 节展开")加在一起是 1.13 TB——是那张卡的 14 倍。序列长 8192 时，它每一层的激活值还要 2.3 GB（按论文的标准 Transformer 层算，每层约 34·s·b·h 字节，$$34 \times 8192 \times 1 \times 8192 \approx 2.28 \times 10^9$$；系数 34 的逐项来源见[第四章第 1 节](#1-公式与各项来源)），80 层就是 180 GB；换成 Llama 自己的 SwiGLU 层还要再多两成（[第四章第 3 节](#3-三档模型的激活)）。每个 token 的前向加反向要 4.5×10¹¹ 次浮点运算，一条 8192 token 的序列在一张卡上就算满了也要 3.7 秒。

这几个数字是本系列后面各篇的全部起点，每一篇都在回答其中一句话：

- 并行策略：1.13 TB 放到哪些卡上。
- micro-batch 与激活重计算：180 GB 的激活怎么塞进剩下的显存。
- MFU 调优：3.7 秒的理论下限实际跑成了多少。
- checkpoint：这 1.13 TB 里哪些必须落盘、多久落一次。
- 容错：一部分卡消失后这些字节怎么重建。

不先把这些数字算出来，后面的每一个决定都只能靠试。

算这些数字不需要 GPU，只需要一套一致的记账方法：训练任务的状态只有四样——**参数、梯度、优化器状态、激活**——每一样有明确的字节数公式、明确的生命周期；算力只有一个主项——每个参数每个 token 6 FLOP（前向一次乘加 2 FLOP，反向对输入、对权重各一次乘加 4 FLOP；第六章第 1 节推导）——加一个随序列长度增长的注意力项。把它们与硬件的两个数字（显存容量、峰值 FLOPS）放在一起，就得到显存够不够、step 时间下限是多少、MFU 是多少这三个答案。

这一篇不讨论任何并行策略，也不进入任何框架的进程组代码。它只做一件事：把这套记账方法建立起来，给出符号、公式、三档模型（Llama 3 的 8B、70B、405B）在 $$s = 8192$$ 下的完整数字，并与 Megatron Core 0.21.0 里做同一件事的两段源码——`megatron/training/theoretical_memory_usage.py` 与 `megatron/training/training.py` 的 `num_floating_point_operations()`——逐项对上。

本篇的核心问题：

> **一个 70B 参数、序列长 8192 的模型，在一张 80 GB 的 H100 上，参数与优化器状态要多少字节？[^q0] 一层的激活要多少？[^q1] 每个 token 要多少 FLOP？[^q2] 把它们与 80 GB 和 989 TFLOPS 放在一起，就知道后面每一篇要解决的是什么。**

文中所有硬件峰值都是**标称值**（H100 SXM bf16 dense 989 TFLOPS、A100 312 TFLOPS），所有字节数都用十进制单位（1 GB = 10⁹ 字节）除非特别注明 GiB；涉及论文的数字在首次出现处注明出处。

## 一、总览

### 1. 四种状态与一张卡

Llama 3 的 8B，最小的那一档，bf16 混合精度加 Adam、按 Megatron 默认的 fp32 累加梯度，四种状态加上一层一层算出来的激活，再放一点非张量开销，是多少？

![Llama 3 8B 的显存账放进一张 80 GB H100：bf16 参数 2N、fp32 梯度 4N、fp32 主参数 4N、Adam m 4N、Adam v 4N 合计 18N = 144.5 GB，加上激活与 logits 42.8 GB（按标准层 34sbh）、非张量开销约 10 GiB，堆叠条约 198 GB，超出 80 GB 容量线约 118 GB](/img/in-post/training-state-budget-overview.svg)

图中每段数字的单位是 GB（10^9 字节）。「8B」是取整的叫法，Llama 3 8B 实际有 8,030,261,248 个参数，约 8.03B，所以 bf16 参数是 2 字节 × 8.03B = 16.06 GB，四舍五入就是 16.1；fp32 的四段同理，4 × 8.03 = 32.1 GB。

常驻状态 144.5 GB、激活 42.8 GB（按第四章的标准层公式；Llama 式层是 50.3 GB）、非张量开销约 10 GiB，合计约 198 GB——一张 80 GB 的卡只装得下其中的四成，整根堆叠条是容量线的约 2.5 倍。后面每一篇做的事都可以在这张图上标出来：ZeRO 是把右边四段按 DP 切到别的卡上，TP/PP 是把每一段按张量或按层切开，重计算是把激活那一段换成再算一次，offload 是把它们暂时挪到内存。

训练引擎围绕状态组织。一个训练任务在任一时刻持有的全部数据可以归成四类：

| 状态 | 何时存在 | 字节数由什么决定 | 谁切它（见[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)） |
|---|---|---|---|
| 参数 θ | 常驻 | N × 2（bf16 计算副本） | TP / PP / ZeRO-3 |
| 梯度 ∇θ | 反向产生，优化器后清零 | N × 2（bf16）<br/>N × 4（fp32 累加） | TP / PP / ZeRO-2 |
| 优化器状态 | 常驻 | N × 12（fp32 主参数 4 + Adam m 4 + v 4） | TP / PP / ZeRO-1 |
| 激活 A | 前向产生，反向消费 | s · b · h · L × 常数 | TP/SP、CP、PP、重计算 |

Table: 训练的四种状态及其字节数

表里的"每参数字节"取的是 bf16 混合精度 + AdamW 这个最常见的配置：

- 参数：前向和反向用的是 bf16 副本，每参数 2 字节。
- 梯度：bf16 是 2 字节；改用 fp32 累加和归约时是 4 字节（Megatron 的默认，第三章第 3 节）。
- 优化器状态：fp32 主参数和 Adam 的两个矩各 4 字节，共 12 字节。

三项合起来是 16 或 18 字节/参数，第三章逐项推导。

前三样是**参数量 $$N$$ 的线性函数**，系数由精度与优化器决定，与 batch 大小、序列长度无关；第四样是**每次前向喂进去多少 token 的线性函数**，与参数量无关（只与 $$h$$、$$L$$ 有关）。这两条线在一张卡的显存里相加，超过容量就放不下。整个第二、三、四章就是把这两条线的系数推出来。

### 2. 两本账：字节与 FLOP

训练的性能也只有两本账。**字节的账**决定一个配置能不能跑：四种状态加上显存之外的开销要小于每卡容量。**FLOP 的账**决定它最快能跑多快：每 token 的 FLOP 数乘以每 step 的 token 数，除以卡数乘以峰值算力，就是 step 时间的下限；观测到的 step 时间与这个下限之比就是 MFU。

| 账 | 公式 |
|---|---|
| 字节的账 | 16N（或 18N）+ 激活(s, b, h, L) + 非张量开销 ≤ 每卡显存 |
| FLOP 的账 | step 时间下限 = tokens/step × FLOP/token ÷ (卡数 × 峰值 FLOPS)<br/>MFU = step 时间下限 ÷ 实测 step 时间 |

Table: 字节的账与 FLOP 的账

![两本账：左边字节账（状态 + 激活 + 开销 ≤ 每卡可用显存 61–72 GiB，8B 的 16N = 128.5 GB 单卡放不下）；右边 FLOP 账（tokens/step × FLOP/token ÷ 卡数 × 峰值 = step 下限，70B 4M token 1024 卡下限 1.86 s，实测 4.5 s 即 MFU 41.3%）](/img/in-post/training-state-two-ledgers.svg)

两本账的公式都很短，容易算错的是**系数**：每参数到底 16 字节还是 18 字节、激活里那个 34 从哪来、6N 的 N 算不算 embedding、注意力的 $$s^2$$ 项要不要乘 1/2。本篇的大部分篇幅花在把这些系数的来源讲清楚，并与 Megatron 源码里的同一个系数对上。

### 3. 记账符号

全系列使用同一套符号，后续各篇会在总览里复述用到的部分：

| 符号 | 含义 | 备注 |
|---|---|---|
| $$N$$ | 参数量（个数） | 不是字节数：bf16 参数是 2N 字节，16 字节/参数的常驻状态是 16N 字节 |
| $$s$$ | 序列长 | 与 $$b$$、$$h$$、$$L$$ 一起决定激活大小：激活 ∝ s·b·h·L |
| $$b$$ | micro-batch 大小 | 每卡每次前向的序列数 |
| $$h$$ | 隐藏维 | |
| $$a$$ | 注意力头数 | 只出现在注意力分数矩阵的 $$5as$$ 项里 |
| $$L$$ | 层数 | |
| $$f$$ | FFN 中间维 | FFN 中间层的宽度（每个 token 在 FFN 里先从 $$h$$ 维升到 $$f$$ 维再降回 $$h$$），是维度不是个数；与 $$V$$ 一起决定参数量里除 $$h^2$$ 之外的两大项 |
| $$V$$ | 词表大小 | logits 的大小 s·b·V |
| $$N_d$$、$$N_t$$、$$N_p$$ | 数据 / 张量 / 流水线并行度 | 本篇全部为 1 |
| $$N_c$$、$$N_e$$ | 上下文 / 专家并行度 | 本篇全部为 1 |
| $$m$$ | 每个 DP 副本每 step 的 micro-batch 数 | 即梯度累积步数 |
| $$B$$ | global batch，以 token 计 | $$B = s \cdot b \cdot m \cdot N_d$$ |
| $$\delta$$ | 一次 checkpoint 的开销时间 | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) |
| $$M$$ | 集群的平均故障间隔 MTBF | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)、[《容错与弹性》](/fault-tolerance-and-elastic-training.html) |

Table: 全系列的记账符号

这些符号分成三组：

- $$s, b, h, a, L$$ 是模型与 batch 的形状参数，五个一起决定激活；
- $$f, V$$ 与 $$h$$、$$L$$ 一起决定参数量；
- $$N_d \ldots N_e$$ 是五个并行度，后面各篇会用它们做分母。

三档模型的尺寸（Llama 3 论文 Table 3；$$V$$ 取 128256，含特殊 token）：

| 模型 | L | h | a | kv heads | f | V | N |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama 3 8B | 32 | 4096 | 32 | 8 | 14336 | 128256 | 8.03 B |
| Llama 3 70B | 80 | 8192 | 64 | 8 | 28672 | 128256 | 70.55 B |
| Llama 3 405B | 126 | 16384 | 128 | 8 | 53248 | 128256 | 405.85 B |

Table: 三档 Llama 3 模型的尺寸

$$N$$ 由[第八章](#八train-ledger用代码把本篇的账算一遍)的 `ledger/model.py` 按每层 $$2h^2 + 2h\cdot h_{kv} + 3hf + 2h$$、加两份 $$Vh$$ 的 embedding（输入与输出不共享）算出，与官方公布的参数量一致到小数点后一位。

### 4. 本文的章节安排

章节顺序就是这两本账的计算顺序。字节一侧先认清对象（有哪几样、各活多久），再逐项算字节（常驻、激活、张量之外的开销），最后与每卡可用显存比大小；FLOP 一侧先定出每 token 的运算量，除以卡数与峰值得到 step 时间的下限，再用下限与实测之比得到 MFU。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从模型规格与硬件两个数字出发，字节一侧算到能不能跑，FLOP 一侧算到 MFU
flowchart TB
    IN["<b>输入：模型规格与一张卡的两个数字</b><br/>• L、h、a、f、V 定出参数量 N<br/>• s、b 定出每次前向喂进去多少 token<br/>• 每卡 80 GB 显存、峰值 989 TFLOPS"]
    subgraph bytes["字节的账：这个配置能不能跑（第二到五章）"]
        direction TB
        ST["<b>状态清单与生命周期（第二章）</b><br/>• 参数、梯度、优化器状态按 N 常驻<br/>• 激活前向堆高、反向释放<br/>• 激活峰在前向末、梯度峰在反向末"]
        RES["<b>常驻字节：16N 或 18N（第三章）</b><br/>• bf16 参数 2 加梯度 2，fp32 梯度则是 4<br/>• fp32 主参数 4 加 Adam 两个矩 8"]
        ACT["<b>激活字节：每层 sbh(34 + 5as/h)（第四章）</b><br/>• FlashAttention 拿掉 5as/h<br/>• 输出层另加 logits 的 6sbV"]
        OVH["<b>张量之外的开销（第五章）</b><br/>• CUDA context、NCCL buffer、库 workspace<br/>• allocator 的缓存块与碎片<br/>• 80 GB 里只有 61–72 GiB 能给张量"]
        ST -->|"对象清楚了，先算常驻的三样"| RES
        RES -->|"再算唯一与 N 无关的一样"| ACT
        ACT -->|"公式之外还占着十来个 GiB"| OVH
    end
    FIT{"常驻 + 激活 + 开销<br/>≤ 每卡可用显存？"}
    subgraph flops["FLOP 的账：最快能跑多快（第六、七章）"]
        direction TB
        SIX["<b>算力账：6N 与注意力项（第六章）</b><br/>• 每参数每 token 前向 2、dgrad 2、wgrad 2<br/>• 注意力分数每层 12sh，因果 mask 减半<br/>• 四个数相除得到 step 时间下限"]
        UTIL["<b>MFU 与 HFU（第七章）</b><br/>• MFU 是下限与实测 step 时间之比<br/>• HFU 把重计算也算进分子<br/>• 千卡 dense 做到 40% 以上是好成绩"]
        SIX -->|"下限有了，和实测比"| UTIL
    end
    IN --> ST
    IN --> SIX
    OVH --> FIT
    FIT -- "放不下：切到多卡或用算力换激活" --> NEXT["<b>并行策略与重计算</b><br/>《并行策略全景》"]
    FIT -- "放得下，才有实测 step 时间" --> UTIL
    UTIL -- "第三到七章的公式写成代码，三档模型跑一遍、逐项对数" --> LED["<b>train-ledger：用代码把本篇的账算一遍（第八章）</b><br/>• model / memory / flops 三个文件，不依赖 torch<br/>• 输出三档模型的字节、FLOP/token、step 下限<br/>• 70B 例子复现 MFU 41.3%、HFU 42.3% / 55.1%"]
    classDef by fill:#e3f2fd,stroke:#1565c0
    classDef fl fill:#fff3e0,stroke:#b45309
    classDef io fill:#eceff1,stroke:#546e7a
    classDef led fill:#e8f5e9,stroke:#2e7d32
    class ST,RES,ACT,OVH by
    class SIX,UTIL fl
    class IN,NEXT io
    class LED led
```

**说明**：

- **输入：模型规格与一张卡的两个数字**：七个形状参数加两个硬件数，本篇所有结论都只从它们推。
- **状态清单与生命周期**：十几个有名字的对象，哪几样常驻、哪几样瞬态、峰值各在一个 step 的哪一刻（[第二章](#二四种状态与它们在一个-step-内的生命周期)）。
- **常驻字节：16N 或 18N**：参数、梯度、优化器状态三样都是 $$N$$ 的线性函数，系数由精度与优化器定（[第三章](#三混合精度的字节账16-与-18)）。
- **激活字节：每层 sbh(34 + 5as/h)**：唯一与 $$N$$ 无关的一样，由每次前向的 token 数定（[第四章](#四激活的字节账sbh34--5ash)）。
- **张量之外的开销**：不出现在任何公式里，但每次配置都要为它留出十来个 GiB（[第五章](#五显存之外为什么-80-gb-只有-70-多-gb-可用)）。
- **常驻 + 激活 + 开销是否 ≤ 每卡可用显存**：字节账的全部输出就是这一个判断。
- **算力账：6N 与注意力项**：每 token 的 FLOP 由 6N 加一个随序列长增长的注意力项组成，再除以卡数与峰值得到 step 时间下限（[第六章](#六算力账6n-与注意力项)）。
- **MFU 与 HFU**：下限与实测的比值；两个口径的差只在重计算算不算（[第七章](#七mfu-与-hfu)）。
- **train-ledger：用代码把本篇的账算一遍**：第三到七章的公式写成三个不依赖 torch 的文件，跑出的数字与正文各章的表逐项对上（[第八章](#八train-ledger用代码把本篇的账算一遍)）。
- **并行策略与重计算**：放不下时的出路，也是本篇之后每一篇的入口（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 四种状态的生命周期 | 一个 step 的时间线<br/>常驻与瞬态<br/>峰值在哪一刻<br/>三框架里每种状态的存放 |
| 三 | 混合精度的字节账 | 为什么要 fp32 主参数<br/>16 字节的推导<br/>18 字节的来源<br/>Megatron 的 18 与 6 + 12/d<br/>三档模型表 |
| 四 | 激活的字节账 | `sbh(34` + 5as/h) 逐项来源<br/>FlashAttention 去掉 5as/h 的条件<br/>三档模型表<br/>Megatron 的 18 + 4f/h 与 10 + 24/t |
| 五 | 显存之外的开销 | CUDA context 与库 workspace<br/>NCCL buffer<br/>caching allocator 的 reserved 与碎片<br/>80 GB 的预算表 |
| 六 | 算力账 | 6N 的来源<br/>注意力的 s² 项与因果 mask<br/>`num_floating_point_operations()` 对照<br/>三档模型 FLOP/token 与 step 下限 |
| 七 | MFU 与 HFU | PaLM 的定义<br/>重计算为什么抬高 HFU 不抬高 MFU<br/>同一例子算两遍<br/>参考水平<br/>Megatron 的 TFLOP/s/GPU 日志 |
| 八 | train-ledger：用代码算账 | `ledger/model.py`、`memory.py`、`flops.py` 与 `cli.py`<br/>三档模型的输出<br/>与第三至七章逐项对账 |
| 九 | 小结 | 要点、符号与公式速查、源码位置 |
| 十 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、四种状态与它们在一个 step 内的生命周期

### 1. 每种状态是什么

四种状态按"常驻还是瞬态"分成两列，一个 step 里的前向、反向、优化器更新和 cast 把它们串成一个循环。

![四种状态的全景](/img/in-post/training-state-four-states-overview.svg)

**参数**是模型本身。混合精度下它有两份：一份低精度（bf16）用来做前向和反向的 GEMM，一份 fp32 的"主参数"（master weights）由优化器持有、只在优化器步骤被读写。两份都是常驻的——bf16 那份每层前向都要用，fp32 那份每步都要更新。

业界常见的划分是"参数、梯度、优化器状态、激活"四类，其中 fp32 主参数有两种归法：ZeRO 论文把它与 Adam 的两个矩合记为 $$K = 12$$ 字节的优化器状态，Megatron 的 `theoretical_memory_usage.py` 也是这么算的（18 = 2 + 4 + 12）；另一些资料把它算作"参数"的一部分（参数 6 字节 + 优化器 8 字节）。本篇采用前者，理由有两点。

**1、它们的读写时机相同。** fp32 主参数与 Adam 的两个矩都只在 `optimizer.step()` 里被读写，其余时间静静占着显存。这里说的"生命周期相同"是这个意思，不是说训练结束后主参数会消失——它当然会随 checkpoint 保存下来，Adam 的矩也一样会。

**2、它们是作为一个整体被切分的。** Megatron 的分布式优化器把内层优化器的 `param_groups["params"]` 直接换成本 rank 那一片 fp32 主参数（`megatron/core/optimizer/distrib_optimizer.py` 的 `DistributedOptimizer._build_model_and_main_param_groups()` 构造的 `shard_fp32_from_float16_groups`），Adam 于是只为这一片建两个矩——12 字节是一起按 DP 度切开的，归到一类账才好算。

读别的资料时留意一下作者用的是哪种归法，两种算出来的总字节数是一样的。

**梯度**是反向传播的产物。它在反向过程中逐层产生（从最后一层往前），在优化器步骤被消费，随后清零。所以梯度的显存在反向结束、优化器开始前达到峰值——那一刻全部 $$N$$ 个梯度同时存在。它的 dtype 有两种选择，是 16 字节与 18 字节的分水岭（第三章）。

**优化器状态**是优化器为每个参数维护的历史信息。Adam 需要一阶矩 $$m$$ 和二阶矩 $$v$$，各一个 fp32 数——这是 8 字节；加上 fp32 主参数 4 字节，共 12 字节，占混合精度训练常驻状态的 3/4。它们只在优化器步骤被读写，其余时间静静地占着显存。SGD with momentum 只要 4 字节，Adafactor 之类的分解式优化器接近 0，但大模型预训练几乎无一例外用 AdamW，所以本系列默认 12 字节。

**激活**是前向传播中为反向保留的中间结果：每个线性层的输入（算权重梯度要用）、每个非线性的输入（算它的导数要用）、注意力的 softmax 输出、dropout 的 mask……它们在前向逐层产生、在反向逐层释放，生命周期恰好与梯度**互补**：前向结束时激活最多、梯度为零；反向结束时激活为零、梯度最多。

四类状态在显存里不是四个张量，而是十几个有名字的对象，各自由不同的代码创建、活在不同的一侧、活不同长的时间。后面各章的字节都落在这张表的某一行上（"谁能看见"一列里的 $$N_d$$ 是 DP 度）：

| 对象 | 谁创建它 | 活在哪一侧 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| bf16 计算参数 `param.data` | 建模型时由 `nn.Module` 创建；Megatron 把它改指向 `_ParamAndGradBuffer` 的参数 buffer | GPU | 整个训练 | 本 rank 一份，TP/PP 下只是自己那一片；DP 组内各副本数值相同 |
| fp32 主参数 | 优化器初始化时（Megatron `DistributedOptimizer` 的 `shard_fp32_from_float16_groups`） | GPU；offload 时在主机内存 | 整个训练 | 分布式优化器 / ZeRO-1 下本 rank 只持有 $$1/N_d$$ |
| bf16 `param.grad` | autograd 算完该参数的 wgrad 时 | GPU | 一层反向的瞬间——Megatron 的反向 hook 把它加进 `main_grad` 后立刻置 `None` | 本 rank 私有 |
| fp32 梯度 buffer `param.main_grad` | 包 DDP 时 `_ParamAndGradBuffer` 一次性分配的连续内存，`param.main_grad` 是它的一个视图 | GPU | 整个训练：每 step 清零而不释放 | 本 rank 写入；DP 归约后组内一致 |
| Adam 两个矩 `exp_avg`、`exp_avg_sq` | 第一次 `optimizer.step()` 时惰性创建（`torch/optim/adam.py` 的 `_init_group()`） | GPU；offload 时在主机内存 | 整个训练 | 同主参数，按 DP 切时本 rank 只有 $$1/N_d$$ |
| Adam 的 `step` 计数器 | 同上 | 主机内存（非 capturable / fused 时故意放 CPU，省 kernel 启动） | 整个训练 | 本 rank 私有 |
| 激活（autograd 保存的张量） | 前向每个算子保存自己反向要用的输入或输出 | GPU | 从产生到对应层反向结束，最长一个 micro-batch | 本 rank 私有；TP/SP 下每 rank 只有自己那一片 |
| logits 与交叉熵的 fp32 副本 | 输出层与 loss | GPU | 一个 micro-batch 的前向到反向 | 只有 PP 的最后一个 stage 有 |
| 优化器更新的临时值 | 非融合的 foreach 实现为一组参数分配 | GPU | 一次 `optimizer.step()` 之内 | 本 rank 私有 |
| CUDA context 与库的 kernel | 进程第一次执行 CUDA 操作时由驱动创建 | GPU，不经过 PyTorch 分配器 | 进程存活期间 | 本进程 |
| NCCL 的收发与协议 buffer | 每个 `ProcessGroup` 第一次通信时惰性建 communicator | GPU，`cudaMalloc` 直接分配 | 该 `ProcessGroup` 存活期间 | 该通信组的成员各有一份 |
| allocator 的缓存块与碎片 | PyTorch caching allocator | GPU | 进程存活期间，`empty_cache()` 才还给驱动 | 本 rank 私有 |

Table: 本篇涉及的对象：谁创建、活在哪一侧、活多久、谁能看见

**说明**：

1. **同一类状态可能有多个对象**：梯度就有瞬态的 bf16 `param.grad` 与常驻的 fp32 `main_grad` 两个，字节账算的是后者。
2. **"活在 GPU 上"不等于"在 PyTorch 分配器里"**：CUDA context 与 NCCL buffer 都是直接 `cudaMalloc` 的，`torch.cuda.memory_reserved()` 看不到它们，这是[第五章](#五显存之外为什么-80-gb-只有-70-多-gb-可用)那十来个 GiB 的来源。

「谁用谁」的一个最小**例子**：一个两层网络，批次里的样本按行排：

$$H = XW_1 + b_1,\qquad A = \mathrm{ReLU}(H),\qquad Z = AW_2 + b_2$$

最后用 $$Z$$ 和标签 $$Y$$ 算交叉熵 $$L$$，$$m$$ 是 batch 大小。反向从 $$L$$ 往回走，每一步要用的东西列成表：

| 反向步骤 | 计算 | 需要什么 | 要从前向存下来的 |
| :--- | :--- | :--- | :--- |
| 输出层梯度 | $$G_Z = \partial L / \partial Z = (P - Y)/m$$ | 预测概率 $$P$$、标签 $$Y$$ | 图里省略（见图下说明） |
| 第二层权重梯度 | $$dW_2 = A^T G_Z$$ | 前向的 $$A$$、$$G_Z$$ | **$$A$$** |
| 对 $$A$$ 的梯度 | $$G_A = G_Z W_2^T$$ | $$G_Z$$、参数 $$W_2$$ | 无，$$W_2$$ 是常驻参数 |
| 穿过 ReLU | $$G_H = G_A \odot \mathbb{1}[H > 0]$$ | $$G_A$$、ReLU 当时每个位置开没开 | **$$H$$ 的符号**（存 $$H$$ 或 $$A$$ 也行） |
| 第一层权重梯度 | $$dW_1 = X^T G_H$$ | 前向的 $$X$$、$$G_H$$ | **$$X$$** |

Table: 反向每一步需要的量与必须从前向存下的中间结果

最后一列加粗的三样，就是下图「保存」那一行。$$W_2$$ 在反向时也要读，但参数本来就一直在显存里，所以单独画成灰色虚线框，不算激活。

![反向要用前向的哪些量：x、H 的符号、A 三样要存；W2 是常驻参数不是激活](/img/in-post/training-state-activation-who-uses.svg)

图和表都做了简化。偏置省掉了：$$db_1$$、$$db_2$$ 只是把 $$G_H$$、$$G_Z$$ 按行求和，不用额外存东西。$$G_Z = (P - Y)/m$$ 对应 softmax 加取平均的交叉熵，算它要的 $$P$$ 和 $$Y$$ 没画进图。$$X$$ 是原始输入，不求梯度，所以 $$dX = G_H W_1^T$$ 不算，$$W_1$$ 也就不用读。图表达的是反向需要哪些信息；PyTorch 实际存哪些张量跟算子实现有关，《[深度学习基础（03）：反向传播](/backpropagation-by-hand.html)》的「激活为什么要存」里打出了同一个网络的真实清单。

还要区分「激活」的三个意思：说 ReLU 是激活**函数**（一个 $$f$$），说它算出来的 $$a = f(z)$$ 是激活**值**，而训练显存里的「激活」是前向为反向保存的**全部张量**——远比狭义的 $$a = f(z)$$ 大。下图把一层 Transformer 的保存量按实测字节排开，狭义的「激活值」只占一小条。

![激活的三个意思：激活函数、激活值、显存里的全部保存张量；狭义激活值只占 17%](/img/in-post/training-state-activation-three-meanings.svg)

本系列说「激活」都指第③种；常见说法「激活 = a = f(z)」只是第②种狭义口径，按它算会漏掉约 8 成显存。

激活和梯度的互补可以按层拆开来看。下图以 4 层为例，每一行是一层，横轴是一个 step 的时间槽：

![激活与梯度逐层的生命周期](/img/in-post/training-state-activation-grad-lifecycle.svg)

- **激活先进后出。** 第 1 层的激活最先产生，却要等反向走到最后才用得上，所以留得最久；第 L 层的激活刚产生就被反向消费。
- **梯度后产生的后用。** 反向从第 L 层往前走，第 L 层的梯度最先产生，但所有层的梯度都要等到 `optimizer.step()` 才被消费，然后一起清零。
- **两种状态在反向阶段此消彼长。** 每走完一个 Bi，就释放一层激活、多出一层梯度，这就是下一节时间线里两个三角形的来源。

### 2. 一个 step 的时间线

下图是四种状态在一个 step 内的占用（单卡、无并行、$$m = 1$$；曲线的形状由 `01_state_toys.py timeline` 在一个 L=8 的小模型上真量出来——`saved_tensors_hooks` 记激活进出、`post-accumulate` hook 记每块梯度到账，纵轴再按 8B 的表格数字线性换算）：

![四种状态在一个 step 内的显存占用随时间的变化：bf16 参数 2N 与 fp32 主参数加 Adam m、v 12N 是两条常驻的水平带；激活在前向阶段逐层堆高、在反向阶段逐层释放，峰在前向末；梯度在反向阶段逐层填满、在 optimizer.step() 后清零，峰在反向末。曲线形状来自 toy 的 saved_tensors_hooks 与梯度 hook，纵轴按 8B 尺寸换算](/img/in-post/training-state-step-timeline.svg)

**说明**：

**1、峰值不在同一时刻**：激活的峰值在前向结束处，梯度的峰值在反向结束处，两者不同时达到最大。所以"参数 + 梯度 + 优化器状态 + 激活"简单相加是一个**保守的**上界；精确的峰值是 $$\max(\text{前向末}, \text{反向末})$$，取决于激活总量与梯度总量谁大。70B、$$b = 1$$、有 FlashAttention 时，激活是 182 GB，bf16 梯度是 141 GB，两者同一量级、激活略大，峰值就落在前向末。如果梯度 buffer 是常驻的（Megatron 的 `main_grad` 每 step 清零而不释放），前向末那一刻梯度的显存也已经占着，简单相加就是峰值本身。

**2、优化器步骤自己有临时显存**：Adam 更新时要读 $$m$$、$$v$$、梯度、主参数，写回 $$m$$、$$v$$、主参数，再把 fp32 主参数 cast 成 bf16 覆盖计算参数。融合的 Adam kernel（`apex` / `torch._fused_adamw_`）几乎不需要额外空间；非融合的 foreach 实现可能为一组参数分配一份临时值。这是 Megatron 的 `compute_activation_memory_without_sp()` 最后乘 1.05 的那 5% 的一部分（第四章）。

**3、梯度累积不改变峰值**：$$m > 1$$ 时前 $$m - 1$$ 个 micro-batch 的反向把梯度累加进同一块 buffer，激活在每个 micro-batch 的反向后释放，所以每个 micro-batch 的峰值形状与上图相同，只是梯度那一层从第二个 micro-batch 起一直是满的。这就是为什么**激活的账按一个 micro-batch 算**（本篇的 $$b$$ 都是 micro-batch 大小），而 global batch 只影响 step 时间不影响显存——直到流水线并行让多个 micro-batch 同时在途（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的[「流水线并行」](/parallelism-strategies-which-state-to-shard.html#五流水线并行)一章）。

### 3. 三框架里每种状态存在哪

这四种状态在三个框架里都存在，但"两份参数"和"梯度的 dtype"的安排不同。这是本系列"框架线"的第一张对照表，只讲结果，实现细节留到框架三篇——[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)：

| 框架 | bf16 计算参数 | 梯度 | fp32 主参数 + Adam 矩 | 每参数字节（常驻） |
|---|---|---|---|---|
| Megatron-LM | 模型持有，常驻 | 默认 fp32 `main_grad`（连续 buffer，bf16 grad 逐层累加进去后释放） | 优化器持有；分布式优化器打开时按 DP 切 | 默认：2 + 4 + 12 = 18<br/>分布式优化器：2 + 4 + 12/N_d = 6 + 12/N_d |
| DeepSpeed ZeRO（bf16） | 模型持有，常驻（Stage 3 下分片，用到时 all-gather） | bf16；Stage 2/3 下 reduce-scatter 后只留本卡分片 | 优化器持有 fp32 分区 | 不切：2 + 2 + 12 = 16<br/>Stage 1：2 + 2 + 12/N_d = 4 + 12/N_d<br/>Stage 2：2 + (2 + 12)/N_d<br/>Stage 3：(2 + 2 + 12)/N_d = 16/N_d，外加当前层 all-gather 出的 bf16 参数 |
| torchtitan（FSDP2 默认策略） | 没有常驻的 bf16 副本：FSDP2 前向前 all-gather 出当前层的 bf16 副本，用完即释放 | reduce-scatter 用 fp32，结果是 fp32 分片梯度 | 分片参数本身就是 fp32，不另存主参数；Adam 矩 fp32 | 常驻：(4 + 4 + 8)/N_d = 16/N_d（fp32 分片参数、fp32 分片梯度、m 与 v）<br/>瞬态：当前层 all-gather 出的 bf16 副本 |

Table: 三框架里每种状态存在哪

三者的每参数字节在 16–18 之间，差别只在**梯度用 bf16 还是 fp32**，以及**fp32 主参数是"另一份"还是"参数本身"**。torchtitan 里，FSDP2 的分片参数就是 fp32 的，`MixedPrecisionPolicy(param_dtype=bfloat16)` 让 all-gather 出来的完整参数是 bf16 临时副本，前向后释放；所以它没有"两份常驻参数"，bf16 那 2 字节只在当前层存在。三种安排的常驻字节数不同，但**全部落在 16N 到 18N 的区间**（再除以各自的分片度），这就是下一章要推导的数。

## 三、混合精度的字节账：16 与 18

### 1. 为什么需要 fp32 主参数

bf16 有 8 位指数、7 位尾数，能表示的相对精度约 $$2^{-8} \approx 0.4\%$$。一个典型的参数更新量是学习率乘梯度，量级在 $$10^{-4}$$ 到 $$10^{-6}$$ 倍参数值——远小于 bf16 能分辨的 0.4%。如果直接在 bf16 参数上做 $$\theta \leftarrow \theta - \eta g$$，绝大多数更新会被舍入成零，训练停滞。所以优化器必须在 fp32 上累加更新，再把结果 cast 成 bf16 给下一步的前向用。这就是"主参数"：它不是冗余，是 bf16 训练能收敛的前提。fp32 训练不需要它（参数本身就是 fp32），但 GEMM 慢一倍以上、显存也多一倍，大模型预训练已经不这样做。

同样的道理适用于 Adam 的两个矩：$$v \leftarrow \beta_2 v + (1 - \beta_2) g^2$$ 每步只把 $$v$$ 改动千分之一（$$\beta_2 = 0.999$$），在 bf16 的 0.4% 分辨率下这个增量大部分会被舍掉。问题不在表示范围（bf16 与 fp32 的指数位一样多），而在**累加精度**，所以两个矩也必须 fp32。

### 2. 16 字节的推导

**例子**：一个 $$1024 \times 1024$$ 的线性层权重有 $$2^{20} = 1{,}048{,}576$$ 个参数，bf16 混合精度 + Adam 下它在显存里有五份：

| 这一份是什么 | 精度 | 每参数字节 | 这个矩阵占多少 |
|---|---|---:|---:|
| 前向反向用的计算参数 | bf16 | 2 | 2.10 MB |
| 反向算出来的梯度 | bf16 | 2 | 2.10 MB |
| 优化器更新的 fp32 主参数 | fp32 | 4 | 4.19 MB |
| Adam 一阶矩 m | fp32 | 4 | 4.19 MB |
| Adam 二阶矩 v | fp32 | 4 | 4.19 MB |
| **合计** | | **16** | **16.78 MB** |

Table: 一个 1024×1024 线性层在 bf16 + Adam 下的五份字节

每一格都是一次乘法：$$2 \times 1{,}048{,}576 = 2.10 \times 10^6$$ 字节，$$4 \times 1{,}048{,}576 = 4.19 \times 10^6$$ 字节，五份加起来 $$16 \times 2^{20}$$ 字节，正好 16 MiB。**模型本身只占其中的 1/8**（2 字节里的 1 份），另外 7/8 是为了"能把它更新好"而存在的。把 1,048,576 换成任意的 $$N$$，这张表就是下面的每参数口径。

于是 bf16 混合精度 + Adam 下，每个参数的常驻字节：

| 项 | 精度 | 字节 |
|---|---|---:|
| 参数（计算用） | bf16 | 2 |
| 梯度 | bf16 | 2 |
| 主参数 | fp32 | 4 |
| Adam 一阶矩 m | fp32 | 4 |
| Adam 二阶矩 v | fp32 | 4 |
| **合计** | | **16 字节 / 参数** |

Table: bf16 混合精度 + Adam 下每参数的常驻字节

分成三类就是本篇 `StateBytes` 的三个字段：`params_bytes = 2N`、`grads_bytes = 2N`、`optim_bytes = 12N`。优化器一类占 75%，这是 ZeRO-1 只切优化器状态就能省掉 3/4 显存的原因（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的[「数据并行与 ZeRO」](/parallelism-strategies-which-state-to-shard.html#二数据并行与-zero切优化器状态梯度参数)一章）。

这张表可以在 CPU 上量出来：`01_state_toys.py bytes` 用一个小模型真跑一步，fp32 主参数与 Adam 两个矩照 Megatron 的方式手动维护，然后遍历所有张量统计真实字节：

<details markdown="1"><summary>toy 输出：逐项对上 16N</summary>

```text
== bytes：小模型 L=2 h=256 f=688 V=1000，Megatron 式混合精度手动管理
  bf16 参数       3.93 MB   公式 2N =  3.93 MB   一致
  bf16 梯度       3.93 MB   公式 2N =  3.93 MB   一致
  fp32 主参数     7.86 MB   公式 4N =  7.86 MB   一致
  Adam m          7.86 MB   公式 4N =  7.86 MB   一致
  Adam v          7.86 MB   公式 4N =  7.86 MB   一致
  常驻合计       31.42 MB   16N = 31.42 MB   N = 1.96 M
  若梯度 fp32（Megatron 默认 main_grad）：18N = 35.35 MB（多出 2N = 3.93 MB）
```

</details>

这个 16 与 ZeRO 论文（Rajbhandari et al. 2020）的 $$K = 12$$ 是同一件事：论文把 fp16 参数与梯度记为 $$2N + 2N$$，把 fp32 主参数与两个矩合记为 $$KN = 12N$$，总计 $$(2 + 2 + K)N = 16N$$。

### 3. 18 字节：fp32 梯度

如果梯度不是 bf16 而是 fp32，每参数变成 $$2 + 4 + 4 + 4 + 4 = 18$$ 字节。为什么会有人多花这 2 字节？因为**梯度要累加**：$$m$$ 个 micro-batch 的梯度加在一起，再在 $$N_d$$ 个 DP 副本间求和。每一次加法都在 bf16 上舍入一次，累加 $$m \times N_d$$ 次后误差不可忽略——尤其是 Megatron 的 DP all-reduce 直接在梯度 buffer 上做，归约的中间结果也是 bf16 的。Megatron 因此在 bf16 训练下**默认**用 fp32 累加与归约梯度（`megatron/training/arguments.py` 的 `validate_args()` 在 `args.bf16` 且未指定 `--grad-reduce-in-bf16` 时把 `accumulate_allreduce_grads_in_fp32` 置为 True），bf16 的 `param.grad` 算出后立刻加进 fp32 的 `param.main_grad`（`megatron/core/distributed/distributed_data_parallel.py` 里的反向 hook 做 `param.main_grad.add_(param.grad.data)`），`param.grad` 随即释放。注意这时**没有一份持久的 bf16 梯度**——它只在每层反向的瞬间存在——所以 18 字节的构成是 2 + 4 + 12，而不是 2 + 2 + 4 + 12 = 20。

既然 bf16 累加有误差，16 字节的配置（bf16 梯度）为什么还能用？要把"存一个梯度"和"反复累加梯度"分开看：

- **存一个梯度用 bf16 没问题。** GEMM 在 Tensor Core 里按 fp32 累加，只在写出结果时舍入一次，相对误差不超过 $$2^{-8} \approx 0.4\%$$。mini-batch 梯度本身就是对真实梯度的带噪估计，采样噪声比这个大得多，优化器对方向上千分之几的扰动并不敏感。
- **反复累加才会出问题。** 同一块 bf16 buffer 上加 $$m \times N_d$$ 次，每次舍入的误差会叠加；累加和变大以后，新加进来的小项还会被整个舍掉，和第 1 节主参数的问题是同一个原因。
- **误差大小取决于规模。** $$m$$ 和 $$N_d$$ 都不大时，bf16 累加的误差在可接受范围内，16 字节的配置照样能收敛；Megatron 也保留了 `--grad-reduce-in-bf16`，用精度换一半的 DP 通信量。DP 规模大、梯度累积步数多时，才值得多花 2 字节换 fp32。

所以常见的折中是：计算和存储可以用 bf16，累加和归约尽量用 fp32。

> [!NOTE] Java 经验参照：累加器要比被加数宽
>
> Java 里把上百万个 `float` 累加进一个 `float` 变量，和累加进一个 `double` 再转回来，结果能差出好几个有效位；写统计代码的惯例因此是"存 `float`、累 `double`"。这里是同一件事：bf16 梯度存得起，但在同一块 buffer 上累加 $$m \times N_d$$ 次就要换宽的累加器。
>
> 不一样的地方是量级与位置。`float` 有 24 位尾数，bf16 只有 8 位，所以这个效应在 bf16 上严重得多；而且 GEMM 本身在 Tensor Core 里已经是 fp32 累加，需要加宽的只有跨 micro-batch 与跨 rank 的那层累加，这才是 Megatron 把 `main_grad` 做成 fp32 而不是把整个前向改成 fp32 的原因。

总纲里"若梯度以 fp32 累加再多 2 字节到 18 字节"说的就是这件事：从 16 到 18 是 bf16 梯度换成 fp32 梯度，多出 2 字节；这份 fp32 梯度同时也是 DP 归约的对象，所以 DP 通信量也随之翻倍（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)里 $$2N$$ 的通信按 dtype 折算字节时要留意）。

fp16 训练与 bf16 一样是 16 字节，只是多一个 loss scale 标量和溢出检查；fp32 训练是 $$4 + 4 + 8 = 16$$（没有主参数），与 bf16 相同——但 GEMM 的速度差一倍以上。

### 4. Megatron 的 18 与 6 + 12/d

Megatron 把这笔账写在 `megatron/training/theoretical_memory_usage.py` 的 `compute_weight_and_optimizer_memory()` 里。函数先按结构公式算参数量（注意力 $$2h^2(1 + g/a)$$、MLP $$2hf \times 3/2$$（SwiGLU）、norm、embedding），再按 TP/PP/EP 算出"最重的那个模型分片"上的参数数，最后乘每参数字节数：

```python title="theoretical_memory_usage.py：num_bytes_per_parameter"
def num_bytes_per_parameter(data_parallel_size):
    # This estimator assumes bf16 training: bf16 model params, fp32 main gradients,
    # fp32 main params, and fp32 Adam states. See docs/user-guide/features/dist_optimizer.md.
    return 18 if not optimizer.use_distributed_optimizer else 6 + (12 / data_parallel_size)
```

18 就是上一节的 2 + 4 + 12；`6 + 12/d` 是分布式优化器（ZeRO-1）下的每参数字节：bf16 参数 2 与 fp32 梯度 4 不切，fp32 主参数与两个矩 12 按 DP 度 $$d$$ 切。同一仓库 `docs/user-guide/features/dist_optimizer.md` 里的表格列出了三种精度组合：fp16 参数 + fp16 梯度 20 / $$4 + 16/d$$（fp16 下 Megatron 把主参数与梯度都放进优化器分片），bf16 参数 + fp32 梯度 18 / $$6 + 12/d$$，fp32 参数 + fp32 梯度 16 / $$8 + 8/d$$。这三行与本章的推导完全一致，是检验记账方法的一个好锚点。把四种组合按字节画成条，就能看出"不切的部分"与"按 $$d$$ 切的部分"各是哪几块：

![四种精度组合下每参数字节的条形图，每格宽度与字节数成正比：bf16 参数 + bf16 梯度 = 2 + 2 + [4 + 4 + 4] = 16 → 4 + 12/d；bf16 参数 + fp32 梯度 = 2 + 4 + [4 + 4 + 4] = 18 → 6 + 12/d；fp16 参数 + fp16 梯度 = 2 + 2 + [4 + 4 + 4 + 4] = 20 → 4 + 16/d；fp32 参数 + fp32 梯度 = 4 + 4 + [4 + 4] = 16 → 8 + 8/d。红色括号内是分布式优化器按 DP 度 d 切分的部分](/img/in-post/training-state-bytes-per-parameter.svg)

`report_theoretical_memory()` 在训练日志里把这个数与激活估算一起打印（`training.py` 的 `training_log()` 在第一次报告显存时调用它，随后 `report_memory()` 打印 `torch.cuda.memory_allocated()` 等实测值），理论与实测并排，是[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)的[「train-ledger：三框架的常驻显存与通信对账」](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html#九train-ledger三框架的常驻显存与通信对账)要用的工具。

### 5. 三档模型的常驻状态

把 $$N$$ 代进去，bf16 + Adam（16 字节）与 Megatron 默认（18 字节）两列：

| 模型 | N | bf16 参数 | bf16 梯度 | fp32 主参数 + Adam | 合计 16N | 合计 18N（fp32 梯度） |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3 8B | 8.03 B | 16.1 GB | 16.1 GB | 96.4 GB | 128.5 GB | 144.5 GB |
| Llama 3 70B | 70.55 B | 141.1 GB | 141.1 GB | 846.6 GB | 1.13 TB | 1.27 TB |
| Llama 3 405B | 405.85 B | 811.7 GB | 811.7 GB | 4.87 TB | 6.49 TB | 7.31 TB |

Table: 三档模型的常驻状态

**结论**：

1. **8B 在一张 80 GB 的卡上也放不下**——128 GB 的常驻状态，还没算激活；"单卡训 8B"只能靠 ZeRO/FSDP 把它切到至少两张卡，或者把优化器状态 offload 到 CPU。
2. 70B 的 1.13 TB 是 14 张 H100 的显存总和，即便切得毫无浪费也至少要 15 张卡起步。
3. 405B 的 6.49 TB 就是[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)里 checkpoint 的大小量级——checkpoint 里存参数与优化器状态（bf16 参数其实可以从 fp32 主参数恢复，所以严格说是 $$12N$$ 到 $$14N$$），一次要落盘 5–6 TB。

这张表是[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的起点：所有并行策略都在回答"这几 TB 放到哪里"。

## 四、激活的字节账：sbh(34 + 5as/h)

### 1. 公式与各项来源

Korthikanti et al. 2022（*Reducing Activation Recomputation in Large Transformer Models*，Megatron 的激活重计算论文）给出一个标准 Transformer 层为反向保留的激活字节数：

$$
A_{\text{layer}} = s\,b\,h\left(34 + 5\,\frac{a\,s}{h}\right)
$$

假设是：激活为 fp16/bf16（2 字节，mask 1 字节），MLP 中间维 $$f = 4h$$，MHA（$$h_{kv} = h$$），有 dropout，不做任何重计算。34 与 5 是逐个张量数出来的（论文 4.1 节；下面的数是每 token、每层的字节，乘回 $$sb$$ 即得总量）：

| 块 | 为反向保留的张量 | 每 token 字节 |
|---|---|---:|
| 注意力 | Q/K/V 投影的输入 | 2h |
| 注意力 | QKᵀ 的输入：Q 与 K | 4h |
| 注意力 | softmax 输出（2as）+ softmax dropout mask（1as）+ dropout 输出即 PV 的输入（2as） | 5as |
| 注意力 | PV 的输入：V | 2h |
| 注意力 | 输出投影的输入 | 2h |
| 注意力 | 输出 dropout mask | 1h |
| **注意力小计** | | **11h + 5as** |
| MLP | 第一个线性层的输入 | 2h |
| MLP | GELU 的输入（f = 4h 宽） | 8h |
| MLP | 第二个线性层的输入（4h 宽） | 8h |
| MLP | dropout mask | 1h |
| **MLP 小计** | | **19h** |
| 两个 LayerNorm | 各保留一份输入 2h | 4h |
| **每层每 token** | 11h + 19h + 4h = 34h，外加 5as | **34h + 5as** → 每层 sbh(34 + 5as/h) |

Table: 每层为反向保留的张量与每 token 字节

这张表里的每一项都是"面积"，下图按每 token 字节数把一层的激活画成比例条：

![一层 Transformer 激活的逐项面积：34sbh 部分（注意力、MLP、LayerNorm 各项）只占小头，5as²b 的注意力分数矩阵占大头并以灰色斜线标出——FlashAttention 不物化它](/img/in-post/training-state-activation-breakdown.svg)

公式是纸面口径；PyTorch 实际为反向保存的张量可以用 `saved_tensors_hooks` 量出来。`01_state_toys.py activations` 照论文的结构搭一个 GPT 块（两个 LayerNorm、有 dropout 的多头注意力、4h GELU MLP，bf16，朴素注意力即分数矩阵物化），把每个保存下来的张量按来源分组：

<details markdown="1"><summary>toy 输出：实测 1.18× 公式，差异逐项有因</summary>

```text
  ln1   激活  66.0 KB   公式 512 B/tok → 65.5 KB   除输入 2h 外还保存 mean/rstd（bf16，各 1 个/位置）
  qkv   激活 196.6 KB   公式 512 B/tok → 65.5 KB   三个投影各自保存同一份输入；论文按共享输入计一次
  qk^t  激活 131.1 KB   公式 1024 B/tok → 131.1 KB
  softmax 激活 65.5 KB   公式  512 B/tok →  65.5 KB
  attn_dropout 激活 65.5 KB  公式 256 B/tok → 32.8 KB  公式按 bool mask 1 B/元素；CPU 的 _dropout_impl 按输入 dtype 存 bf16（2 B）
  pv    激活 131.1 KB   公式 1024 B/tok → 131.1 KB  V + dropout 后的注意力矩阵
  out_proj 激活 65.5 KB  公式 512 B/tok → 65.5 KB   线性层为 wgrad 保存输入
  out_dropout 激活 65.5 KB  公式 256 B/tok → 32.8 KB  同上（CUDA 的 fused native_dropout 才存 bool 1 B）
  ln2   激活  66.0 KB   公式 512 B/tok → 65.5 KB
  fc1   激活  65.5 KB   公式 512 B/tok → 65.5 KB
  gelu  激活 262.1 KB   公式 2048 B/tok → 262.1 KB
  fc2   激活 262.1 KB   公式 2048 B/tok → 262.1 KB
  mlp_dropout 激活 65.5 KB  公式 256 B/tok → 32.8 KB  bf16 mask 同上
  激活小计：实测 1508.4 KB / 层，公式 1278.0 KB，比值 1.180
  另保存权重（是参数不是激活，不计入公式）：1574.9 KB
```

</details>

实测比公式多 18%，每一项差异都能指出原因：

- **QKV 三投影各存一份相同输入**（t1 保存三次而不是一次）——论文按逻辑算子记账，autograd 按节点记账。
- **dropout mask 在 CPU 上按输入 dtype 存 bf16（2 B/元素）而非论文假设的 bool（1 B/元素）**，三个 dropout 各多一倍。源码看 `aten/src/ATen/native/Dropout.cpp`：`F.dropout` → `dropout()` 只有 `is_fused_kernel_acceptable`（输入在 CUDA/XPU/lazy 等加速设备上）才走 fused `native_dropout`——那个 kernel 保存的是 bool mask（1 B，正是论文口径）；CPU 落到 `_dropout_impl`，它先 `at::empty_like(input)` 造一个与输入同 dtype 的 `noise` 再 `bernoulli_`，于是 toy 在 CPU 上存的是 bf16 张量。换到 GPU 训练时这一项自动变回 1 B/元素、与公式一致。
- **LayerNorm 额外保存 mean 与 rstd**（每位置两个数），公式只计输入。
- 保存的 **1574.9 KB 权重不在公式里**——那是参数不是激活；反向的 wgrad 需要 W 在场，参数本来就是常驻的，不为反向多占。

结论是论文的 34 与 5as/h 是对的口径，但 autograd 的账本更细、按节点算重复项——估算激活显存时用公式，对账时要知道这点差。

34 这个系数里，**24 是可以被张量并行切开的**（Q、K、V、PV 输出、GELU 前后的 MLP 中间态——按头或按列分布在 TP 卡上），**10 是切不开的**（两个 LayerNorm 的输入 4h、注意力与 MLP 的输入各 2h、两个 dropout mask 各 1h——每张 TP 卡上都是完整的），这是[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的[「张量并行与序列并行」](/parallelism-strategies-which-state-to-shard.html#三张量并行与序列并行)一章里 "10 + 24/t" 的来源。把这些被保留的张量标在一层的数据通路上（每个节点标的是**该算子为反向保留的输入/输出**，蓝色可被 TP 切开、橙色每张 TP 卡都完整保留）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一层为反向保留的激活：橙色六项 10h 切不开，蓝色四个节点 24h 可按 TP 切开，softmax 一项是 5as
flowchart TB
    subgraph attn["LayerNorm 1 + 注意力块：保留 13h + 5as"]
        LN1["<b>LayerNorm 1</b><br/>保留输入 2h"]
        QKV["<b>Q/K/V 投影</b><br/>保留输入 2h"]
        SC["<b>$$QK^T$$</b><br/>保留 Q、K 共 4h"]
        SM["<b>softmax + attn dropout</b><br/>• 保留 softmax 输出 2as<br/>• 保留 mask 1as<br/>• 保留 dropout 输出 2as"]
        PV["<b>PV → 输出投影</b><br/>• 保留 V 2h<br/>• 保留输出投影的输入 2h"]
        DO1["<b>输出 dropout</b><br/>保留 mask 1h"]
        LN1 --> QKV --> SC --> SM --> PV --> DO1
    end
    subgraph mlp["LayerNorm 2 + MLP 块：保留 21h"]
        LN2["<b>LayerNorm 2</b><br/>保留输入 2h"]
        FC1["<b>第一个线性层 h→4h</b><br/>保留输入 2h"]
        GE["<b>GELU → 第二个线性层 4h→h</b><br/>• 保留 GELU 输入 8h<br/>• 保留第二个线性层的输入 8h"]
        DO2["<b>dropout</b><br/>保留 mask 1h"]
        LN2 --> FC1 --> GE --> DO2
    end
    DO1 -- "残差相加" --> LN2
    classDef tp fill:#dbeafe,stroke:#1d4ed8;
    classDef full fill:#ffedd5,stroke:#c2410c;
    class SC,SM,PV,GE tp;
    class LN1,QKV,DO1,LN2,FC1,DO2 full;
```

橙色六项合计 $$2 + 2 + 1 + 2 + 2 + 1 = 10$$；蓝色四个节点里按 $$h$$ 计的项合计 $$4 + (2 + 2) + (8 + 8) = 24$$，softmax 一项就是分数矩阵的 $$5as$$（同样按头切开）。

$$5as$$ 这一项与其他项性质不同：它随 $$s^2$$ 增长（乘回 $$sb$$ 后是 $$5as^2b$$），来自 softmax 输出、dropout mask 和 dropout 输出这三个 $$[b, a, s, s]$$ 的张量——注意力分数矩阵。当 $$s = 8192$$、$$a = 64$$、$$h = 8192$$ 时 $$5as/h = 320$$，是 34 的十倍：**不用 FlashAttention 的话，一层激活 90% 以上是分数矩阵**。

### 2. FlashAttention 之后

FlashAttention（Dao et al. 2022）分块计算注意力，从不把 $$[s, s]$$ 的分数矩阵写进显存；反向时它重算分数矩阵，只需前向保留每行的 softmax 归一化常数（logsumexp，$$a \cdot s \cdot b$$ 个 fp32，相对 $$sbh$$ 可以忽略）。于是 $$5as/h$$ 一项**整个消失**，每层激活退化为 $$34sbh$$，与 $$s$$ 呈线性关系。注意这个"消失"有两个条件和一份代价：

- 注意力用的是 FlashAttention 或同类融合 kernel（PyTorch 的 `scaled_dot_product_attention` 的 flash / memory-efficient 后端、Transformer Engine 的 fused attention）。用朴素的 `softmax(QKᵀ)V` 实现，这一项就回来了。
- 注意力 dropout 为零或由 kernel 内部用随机数种子重放，不物化 mask。大模型预训练普遍不用注意力 dropout。
- 代价是反向多算一次 $$QK^T$$：每层每 token $$2sh$$ FLOP，因果 mask 下减半为 $$sh$$，占 70B 模型 FLOP 的 1.2%。Korthikanti 论文的"选择性重计算"省的是同一份显存，但它把整段注意力的前向（$$QK^T$$ 与 $$PV$$）都重跑一遍，因果 mask 下是 $$2sh$$、占 2.4%，是 FlashAttention 的两倍。

本系列后续的所有激活估算都默认 FlashAttention，即每层 $$34sbh$$；只在讨论"为什么长序列训练必须有 CP"时把 $$s^2$$ 的**计算量**（而不是显存）拿回来。

### 3. 三档模型的激活

$$s = 8192$$、$$b = 1$$、bf16、无重计算：

| 模型 | h | a | 34sbh 每层 | 5as²b 每层（无 Flash） | 全部层 34sbh·L | + logits（bf16 + fp32） |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3 8B | 4096 | 32 | 1.14 GB | 10.7 GB | 36.5 GB | 42.8 GB |
| Llama 3 70B | 8192 | 64 | 2.28 GB | 21.5 GB | 182.5 GB | 188.8 GB |
| Llama 3 405B | 16384 | 128 | 4.56 GB | 42.9 GB | 574.9 GB | 581.3 GB |

Table: 三档模型在 s = 8192 下的激活

34 是标准层的系数：MLP 用 $$4h$$ 宽的 GELU，K、V 与 Q 同宽，带 dropout。Llama 的层换成了 SwiGLU 和 GQA，也没有 dropout，保存的张量要重新列一遍：

| 块 | 为反向保留的张量 | 每 token 字节 | 70B（$$h_{kv} = h/8$$、$$f = 3.5h$$） |
|---|---|---:|---:|
| 两个 RMSNorm | 各保留一份输入 2h | 4h | 4h |
| 注意力 | Q/K/V 投影的输入 | 2h | 2h |
| 注意力 | Q、K、V | 2h + 4h_kv | 2.5h |
| 注意力 | 输出投影的输入 | 2h | 2h |
| MLP | gate 与 up 两个投影的共同输入 | 2h | 2h |
| MLP | SiLU 的输入 gate | 2f | 7h |
| MLP | 逐元素相乘的两个输入：SiLU(gate) 与 up | 4f | 14h |
| MLP | down 投影的输入（乘积） | 2f | 7h |
| **每层每 token** | | **12h + 4h_kv + 8f** | **40.5h** |

Table: Llama 式层为反向保留的张量与每 token 字节（FlashAttention、无 dropout、SwiGLU 不用融合 kernel）

70B 的系数是 40.5，约为 34 的 1.2 倍。多出来的主要是 SwiGLU：GELU 那种 MLP 只存两份 $$4h$$ 宽的中间量（$$16h$$ 字节），SwiGLU 要存四份 $$3.5h$$ 宽的（$$28h$$ 字节）。三档模型按各自的 $$h_{kv}$$ 与 $$f$$ 代入：

| 模型 | 系数 | 每层 | 全部层 | + logits |
|---|---:|---:|---:|---:|
| Llama 3 8B | 41 | 1.38 GB | 44.0 GB | 50.3 GB |
| Llama 3 70B | 40.5 | 2.72 GB | 217.4 GB | 223.7 GB |
| Llama 3 405B | 38.25 | 5.13 GB | 646.9 GB | 653.2 GB |

Table: 三档模型按 Llama 式层计算的激活（s = 8192、b = 1）

**说明**：

- 用 `saved_tensors_hooks` 在 CPU 上量一个 $$h_{kv} = h/8$$、$$f = 3.5h$$ 的 Llama 式小块，实测是 44.8h。比 40.5h 多出的 4h 来自两个 RMSNorm：归一化之后、乘可学习权重之前的中间量又各存了一份（2h）。
- 融合的 SwiGLU kernel 只存一份 $$2f$$ 宽的输入（gate 与 up 拼在一起，$$4f$$ 字节）和 down 投影的输入（$$2f$$ 字节），系数降到 33.5。
- 本系列的公式和图仍以论文的 34sbh 为基准，便于和论文、Megatron 对照；要给 Llama 式模型定配置时，激活一项乘 1.2。

最后一列加上了 logits：输出层的 $$[s, V]$$ 张量在 bf16 是 $$2sV$$，交叉熵通常再在 fp32 上留一份 $$4sV$$，$$V = 128256$$ 时一条序列是 6.3 GB——它不随 $$L$$ 增长，但比一层的激活还大，是流水线并行最后一个 stage 显存偏高的原因之一，也是各框架都有"融合交叉熵 / 分块 logits"的原因。

把这张表与第三章的表放在一起看：**70B 的激活（$$b = 1$$，182 GB）与它的 bf16 梯度（141 GB）是同一量级**，而 8B 的激活（36 GB）已经是它 bf16 参数（16 GB）的两倍。激活不是小数目；它随 micro-batch 线性增长，$$b = 4$$ 时 70B 就是 730 GB。这就是为什么[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的 TP/SP/CP 要切它、[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)要用重计算换它。

### 4. Megatron 源码：18 + 4f/h 与 10 + 24/t

`theoretical_memory_usage.py` 里有两个激活估算函数，对应论文的两种情形。

`compute_activation_memory()` 用于**序列并行 + 选择性重计算**（`report_theoretical_memory()` 在 `TransformerConfig` 的 `sequence_parallel` 打开且 `recompute_granularity == 'selective'` 时选它）。它的每层公式是：

```python title="compute_activation_memory：每层 18 + 4f/h"
activation_memory = (sequence_length * micro_batch_size * transformer.hidden_size) * (
    18 + (4 * (transformer.ffn_hidden_size / transformer.hidden_size))
)
```

$$f = 4h$$ 时 $$18 + 4 \times 4 = 34$$，正是论文的系数；Megatron 把它写成 $$18 + 4f/h$$ 以适应 SwiGLU 等 $$f \ne 4h$$ 的结构（Llama 3 70B 的 $$f = 3.5h$$，系数是 32）。它只是把 GELU 层那两份 MLP 中间量按 $$f$$ 缩放，没有数 SwiGLU 多出来的两份，所以比上一节的 40.5 低两成。没有 $$5as/h$$ 项——因为函数假设选择性重计算，分数矩阵不保留。随后乘 `num_layers`，加 embedding 层的输入与 dropout（乘在途 micro-batch 数 `pipeline_model_parallel_size`），interleaved 调度再乘一个 $$1 + \frac{p-1}{pv}$$ 的惩罚因子，PP = 1 时加 logits 的 $$4sbh(1 + V/h)$$，最后整体除以 `tensor_model_parallel_size`——因为 SP 打开时整层激活都被 TP 均分（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)）。

`compute_activation_memory_without_sp()` 用于**没有 SP**（或非选择性重计算）的情形，每层公式是：

```python title="compute_activation_memory_without_sp：每层 10 + 24/t"
per_layer_memory = sequence_length * micro_batch_size * transformer.hidden_size * (10 + (24 / transformer.tensor_model_parallel_size))
```

这就是上一节说的"34 = 10 + 24"：24 被 TP 切开，10 不被切。这一支同样不含 $$5as/h$$，末尾额外乘了 1.05 作为优化器临时 buffer 与杂项的估计（`overhead_factor = 1.05`）。

两支都**假设分数矩阵不落地**——Megatron 认为在它的默认配置下这是常态。如果读者用朴素注意力训练，Megatron 的理论值会显著低估。这是拿 `report_theoretical_memory()` 的输出与 `torch.cuda.max_memory_allocated()` 对账时第一个要核对的假设。

### 5. 重计算的位置

激活是四种状态里唯一**可以用算力换回来**的：不保留，反向时重新算一遍前向。粒度有三种：

1. **全量重计算**：每层只留层输入（$$2sbh$$），反向前把整层再算一遍，代价是多一次前向、约 33% 的额外 FLOP。
2. **选择性重计算**：只重算注意力里 $$QK^T$$、softmax、$$PV$$ 这一段，省掉分数矩阵；FlashAttention 的 kernel 本来就不存分数矩阵，再开它基本省不到显存。
3. **按层重计算**：只对其中若干层做全量重计算（Megatron 的 `recompute_granularity` / `recompute_method` / `recompute_num_layers`，见 `megatron/core/transformer/transformer_config.py` 的 `TransformerConfig`）。

它对显存账与算力账的双重影响是[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)的[「激活重计算与 offload」](/thousand-gpu-configuration-and-mfu-tuning.html#四激活重计算与-offload)一章，本篇只需记住：**重计算改变的是激活那一层，也改变[第七章](#七mfu-与-hfu) MFU 与 HFU 的差**。

## 五、显存之外：为什么 80 GB 只有 70 多 GB 可用

前两章的字节数都是**张量**。但 `nvidia-smi` 看到的显存占用总是比张量的总和大几 GB 到十几 GB，OOM 时 PyTorch 的报错里 "reserved" 也总比 "allocated" 大。这些差额来自四类东西，它们不出现在任何公式里，但每一次配置都要为它们预留。

### 1. CUDA context 与库的 workspace

每个进程在 GPU 上第一次执行 CUDA 操作时创建 context，它包含加载的 kernel 代码、常量、本地内存栈等。一个只 import 了 PyTorch 的进程约几百 MB；加载 cuBLAS、cuDNN、NCCL、Transformer Engine、FlashAttention 之后，全部 kernel 常驻可以到 1 GB 量级（CUDA 12.2 起 `CUDA_MODULE_LOADING=LAZY` 成为默认，kernel 只在首次调用时加载，减轻了这一项）。这部分不经过 PyTorch 的分配器，在 `torch.cuda.memory_reserved()` 里**看不到**，只能从 `torch.cuda.mem_get_info()`（直接查询驱动的空闲/总量）与 `memory_reserved()` 的差里推出来。

库还要 workspace。cuBLAS 的每个 handle 在每个 stream 上一块 workspace，PyTorch 2.16.0 对 Hopper 与 Blackwell 默认 32 MiB（`aten/src/ATen/cuda/CublasHandlePool.cpp` 的 `getChosenWorkspaceSize()`，由 `CUBLAS_WORKSPACE_CONFIG` 覆盖），从 caching allocator 里分配，所以计入 reserved。cuDNN、Transformer Engine 的 FP8 GEMM 也各有 workspace。这些通常合计几百 MB。

### 2. NCCL 的 buffer

每个 NCCL communicator 为每个 channel 分配收发 buffer（`NCCL_BUFFSIZE` 默认 4 MiB）以及 LL / LL128（low latency / low latency 128，NCCL 的两种低延迟协议，用 flag 代替内存屏障）协议的专用 buffer，一个 communicator 在几十到几百 MB 之间。一个多维并行的训练进程有多个 communicator：TP 组、DP 组、PP 的相邻 stage、CP 组、embedding 组……PyTorch 为每个 `ProcessGroup` 惰性创建 NCCL communicator，第一次在该组通信时分配。所以**NCCL 的显存在第一个 step 才出现**，几百 MB 到 2–3 GB，取决于组的数量与 channel 数。它也是通过 `cudaMalloc` 直接分配的，不在 `memory_reserved()` 里。本系列把集合通信当黑盒，但这一项在显存预算里不能漏。

### 3. Caching allocator：reserved、allocated 与碎片

PyTorch 不为每个张量调用 `cudaMalloc`——那太慢，而且会与 NCCL 等异步操作产生同步。它用一个 caching allocator（`c10/cuda/CUDACachingAllocator.cpp`）向驱动申请大块 **segment**，再在 segment 内切 **block** 分给张量；张量释放时 block 回到缓存池而不还给驱动。于是有三个不同的数：

| 数 | 含义 | 怎么读 |
|---|---|---|
| allocated | 张量实际占用的字节（所有活着的 block 之和） | `torch.cuda.memory_allocated()` |
| reserved | allocator 向驱动申请、尚未归还的字节（所有 segment 之和） | `torch.cuda.memory_reserved()` |
| device used | 驱动看到的本进程占用：reserved + context + NCCL + 其他库 | `torch.cuda.mem_get_info()` 的差 / nvidia-smi |

Table: caching allocator 的三个数

三个数是层层包含的关系，哪些东西落在哪一层、哪些根本不经过 allocator，见下图：

![三个数的包含关系与每一块的典型大小：最外层是驱动看到的本进程占用（上限约 79.6 GiB）；其中 CUDA context + 库 kernel（0.5–1 GiB）与 NCCL buffer（1–3 GiB）由 cudaMalloc 直接分配、不在 reserved 里；reserved 是 allocator 持有的全部 segment，内含 allocated（bf16 参数 2N、梯度 2N/4N、优化器状态 12N、激活约 34sbhL 加 logits、库 workspace 0.2–0.5 GiB）以及缓存的空闲 block 与碎片（reserved 的 5–15%）；另留 2–4 GiB 的 OOM 安全边际](/img/in-post/training-state-memory-nesting.svg)

> [!NOTE] Java 经验参照：三个数对应 JVM 的 used / committed / RSS
>
> `MemoryUsage.getUsed()`（活对象）、`getCommitted()`（JVM 已向操作系统要到的堆）和进程的 RSS 是同一种三层结构：allocated 对 used、reserved 对 committed、`nvidia-smi` 看到的占用对 RSS。JVM 的 metaspace、线程栈与 direct buffer 不在堆里，正好对应这里的 CUDA context 与 NCCL buffer 不在 reserved 里。
>
> 不一样的地方有两个。一是 GC 会移动对象来消除碎片，caching allocator 不会移动已分配的 block——它只能靠 `expandable_segments` 在虚拟地址层面把物理块拼起来，所以碎片要靠配置和分配顺序处理。二是显存没有交换空间：堆用满了先触发 Full GC，显存用满了直接 OOM 退出，这也是预算表要留 2–4 GiB 安全边际的原因。

`torch.cuda.memory_stats()`（`torch/cuda/memory.py`）返回全部计数器，键的形式是 `"{stat}.{pool}.{current|peak|allocated|freed}"`，常看的几个：

- `allocated_bytes`、`reserved_bytes`：就是上面的 allocated 与 reserved，带 `.peak` 后缀的是峰值；
- `active_bytes`：活着的 block 加上已释放但因为有 stream 事件未完成而暂不能复用的 block；
- `inactive_split_bytes`：碎片——segment 里被切出、当前空闲、但相邻 block 在用而无法合并的部分；
- `requested_bytes`：用户实际请求的字节，与 `allocated_bytes` 的差是分配器的对齐与舍入开销；
- `num_alloc_retries`：`cudaMalloc` 失败后释放缓存重试的次数——不为零说明已经在 OOM 边缘；
- `num_ooms`：真正抛出 OOM 的次数。

Megatron 的 `training_log()` 在 `--log-memory-to-tensorboard` 时记录的就是其中的 `reserved_bytes.all.current`、`allocated_bytes.all.current`、`allocated_bytes.all.peak`。

reserved 与 allocated 的差有两个来源。一是**缓存**：反向释放的激活 block 留在池里等下一个 step 复用，这是设计如此，不是浪费——但它意味着 reserved 在第一个 step 后就基本等于峰值 allocated 加上碎片。

二是**碎片**。一次请求落在小池还是大池、向驱动要多大一块 segment，由几个常数决定（都在 `c10/core/AllocatorConfig.h`，判断逻辑是 `c10/cuda/CUDACachingAllocator.cpp` 的 `get_allocation_size()`）：

| 常数 | 值 | 管什么 |
|---|---:|---|
| `kMinBlockSize` | 512 字节 | 所有请求先按它向上对齐 |
| `kSmallSize` | 1 MiB | 不超过它的请求走小池 |
| `kSmallBuffer` | 2 MiB | 小池 segment 的大小 |
| `large_segment_size()` | 20 MiB | 1 MiB 到 10 MiB 之间的请求所在 segment 的大小（可用 `large_segment_size_mb` 改） |
| `kMinLargeAlloc` | 10 MiB | 不小于它的请求单独占一个 segment |
| `kRoundLarge` | 2 MiB | 单独占 segment 时请求向上取整的粒度 |

Table: caching allocator 决定分池与 segment 大小的常数

大池里不同大小的张量交替分配释放，会留下大量无法合并的空洞，典型的训练进程碎片在 reserved 的 5–15%。`PYTORCH_ALLOC_CONF`（2.16.0 推荐的通用名字，旧名 `PYTORCH_CUDA_ALLOC_CONF` 仍接受，见 `c10/core/AllocatorConfig.cpp`）的 `expandable_segments:True` 让 segment 可以通过虚拟地址映射按需扩展，把多个物理块拼成一个连续的虚拟区间，大幅降低碎片，是长序列、变长 batch 训练的常用设置；`garbage_collection_threshold` 与 `max_split_size_mb` 是另两个相关开关。

### 4. 一张 H100 的预算

把以上各项放进一张 80 GB（`mem_get_info()` 报告约 79.6 GiB）的卡：

| 项目 | 典型量级（GiB） | 在 `memory_reserved()` 里？ |
|---|---:|---|
| 总容量 | 79.6 | |
| CUDA context + 全部库的 kernel | 0.5 – 1.0 | 否 |
| NCCL communicators（多维并行、多个组） | 1 – 3 | 否 |
| cuBLAS / cuDNN / TE workspace | 0.2 – 0.5 | 是 |
| caching allocator 碎片 + 对齐 | reserved 的 5–15% | 是（`inactive_split_bytes`） |
| OOM 安全边际（峰值抖动、临时 buffer） | 2 – 4 | — |
| **可以分给四种状态的张量** | **约 61 – 72** | |

Table: 一张 H100 的显存预算

最后一行按两头算：每项都取大值，$$(79.6 - 1 - 3 - 4) \times 0.85 \approx 61$$ GiB；每项都取小值，$$(79.6 - 0.5 - 1 - 2) \times 0.95 \approx 72$$ GiB（库 workspace 只有零点几 GiB，不影响取整）。换成十进制是 65–77 GB，这就是"80 GB 的卡实际只有 70 多 GB 可用"的来源；组多、碎片重的配置会掉到 70 GB 以下。[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)的配置推导把这一章的内容记成一笔 8 GB 的固定预留：静态状态加在途激活再加 8 GB 不超过 80 GB，留给张量的就是 72 GB（约 67 GiB），落在这个范围的中间。

### 5. 对账的工具

Megatron 的 `report_memory()`（`megatron/training/utils/common_utils.py`）在第一次报告时打印 `memory_allocated` / `max_memory_allocated` / `memory_reserved` / `max_memory_reserved` 四个数，`--log-device-memory-used` 时再加 `torch.cuda.device_memory_used()`——三层数字一次看全：张量、allocator、驱动。与它并排打印的 `report_theoretical_memory()` 给理论值。两者的差按本章的四类逐项归因，就是《三个框架对比》的[「train-ledger：三框架的常驻显存与通信对账」](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html#九train-ledger三框架的常驻显存与通信对账)用的方法。`torch.cuda.memory._record_memory_history()` 加 `memory_snapshot()`（Megatron 的 `--record-memory-history` 打开记录、`--memory-snapshot-path` 指定 pickle 路径，`training_log()` 在日志间隔 dump）能进一步给出每个 block 是哪行代码分配的，是碎片与泄漏排查的工具。

## 六、算力账：6N 与注意力项

### 1. 每参数每 token 6 FLOP

一个权重矩阵 $$W \in \mathbb{R}^{n \times k}$$ 在前向里参与一次 GEMM：一个 token 的输入 $$x \in \mathbb{R}^{n}$$ 乘 $$W$$ 得到 $$k$$ 个输出，每个输出是 $$n$$ 次乘加——$$2nk$$ FLOP，即**每个参数 2 FLOP**。反向要算两个 GEMM：对输入的梯度 $$\partial x = \partial y \, W^T$$（dgrad，$$2nk$$）和对权重的梯度 $$\partial W = x^T \partial y$$（wgrad，$$2nk$$），合计**每个参数 4 FLOP**。前向加反向就是每参数每 token **6 FLOP**：

$$
\text{FLOP/token} \approx 6N
$$

三个 GEMM 各自读什么、写什么，见下图；它也解释了第四章"为什么每个线性层的输入要保留到反向"——wgrad 要用它：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：每参数每 token 6 FLOP：前向一个 GEMM 2 FLOP，反向 dgrad 与 wgrad 各 2 FLOP，wgrad 要读保留的 x
flowchart TB
    subgraph fwd["前向：1 个 GEMM，每参数 2 FLOP"]
        Xin["<b>输入 x #91;tokens, n#93;</b><br/>保留到反向（这就是激活）"]
        W["<b>权重 W #91;n, k#93;</b><br/>bf16 计算参数"]
        Y["<b>输出 y = x W #91;tokens, k#93;</b><br/>2nk FLOP / token"]
        Xin --> Y
        W --> Y
    end
    subgraph bwd["反向：2 个 GEMM，每参数 4 FLOP"]
        dY["上游梯度 $$\partial y$$ #91;tokens, k#93;"]
        dX["<b>dgrad：$$\partial x = \partial y \, W^T$$</b><br/>2nk FLOP / token，传给前一层"]
        dW["<b>wgrad：$$\partial W = x^T \partial y$$</b><br/>2nk FLOP / token，累加进梯度 buffer"]
        dY --> dX
        dY --> dW
    end
    Y ~~~ dY
    W -.->|"读 $$W^T$$"| dX
    Xin -.->|"读保留的 x"| dW
    classDef act fill:#dbeafe,stroke:#1d4ed8;
    classDef wt fill:#ffedd5,stroke:#c2410c;
    class Xin act;
    class W,dW wt;
```

同一段画成数据流：wgrad 要读前向保留的 x，这正是第四章"激活为什么留到反向"的原因。

![6N 的来历：前向一个 GEMM 每参数 2 FLOP；反向 dgrad 与 wgrad 各一个 GEMM 各 2 FLOP；注意力另有 QK^T 与 PV 的 s^2 项](/img/in-post/training-state-flops-per-parameter.svg)

`01_state_toys.py flops` 用 `torch.utils.flop_counter` 把一个小模型的前向加反向 FLOP 真数一遍：

<details markdown="1"><summary>toy 输出：实测与 6N + 注意力项几乎精确相等</summary>

```text
== flops：小模型 L=2 h=256 f=688 V=1000，s=64 b=2
  实测 FLOP：前向 0.454 GFLOP，反向 0.907 GFLOP，合计 1.361
  6N·tokens（N 全部参数）:          1.508 GFLOP
  6·N_gemm·tokens + 注意力(全 mask)： 1.362 GFLOP
  实测 / 6N = 0.902   实测 / (6N+注意力) = 0.999
```

</details>

两个读数各说明一件事：

1. 实测 / 6N = 0.90：输入 embedding 是查表、不做 GEMM，$$6N$$ 把它多算了进来；这个小模型的 $$V$$ 相对 $$h$$ 很大，embedding 占了参数的 13%。注意力分数项（这里按全 mask 计）又补回了一部分。
2. 实测 / (6·N_gemm + 全 mask 注意力项) = 0.999——6N 的口径只要补上 $$N_{\text{GEMM}}$$ 与注意力项，和硬件真实执行的 GEMM 工作量在小模型尺度上精确对应。

严格地说，这里的参数数应是**参与 GEMM 的参数数** $$N_{\text{GEMM}}$$。三类参数分别这样处理：

- 输入 embedding 是查表，不算；
- 输出层 $$[h, V]$$ 是一个真正的 GEMM，要算；
- LayerNorm、bias、RMSNorm 的权重参与的是逐元素运算，量级是 $$h$$ 而不是 $$h^2$$，忽略。

对 Llama 3 70B，$$N_{\text{GEMM}} = 68.45\text{B（层）} + 1.05\text{B（输出层）} = 69.5\text{B}$$，与总参数量 $$N = 70.55\text{B}$$ 差 1.5%，所以工程上直接写 $$6N$$，本系列也不再区分。

这个 6 里没有激活函数、softmax、LayerNorm、残差加法、优化器更新——它们都是 $$O(sbh)$$ 而不是 $$O(sbh^2)$$，在 $$h$$ 为几千时占比不到 1%。也没有重计算：重计算是硬件真实执行的 FLOP，但不是模型"需要"的 FLOP，第七章会用这个区别定义 MFU 与 HFU。

### 2. 注意力的 s² 项

注意力有两个不涉及权重的 GEMM：$$QK^T$$（$$[s, d] \times [d, s]$$）和 $$PV$$（$$[s, s] \times [s, d]$$），每个头 $$2s^2d$$ FLOP，$$a$$ 个头合计 $$2s^2h$$，两个 GEMM $$4s^2h$$——这是**每条序列**前向的量。除以 $$s$$ 得每 token 前向 $$4sh$$，乘 3（前向 + 两个反向 GEMM）得每 token 每层 $$12sh$$，$$L$$ 层：

$$
\text{FLOP/token} = 6N + 12\,L\,s\,h \quad (\text{全 mask})
$$

因果 mask 下分数矩阵只有下三角有效，FlashAttention 一类实现会跳过上三角的块，所以有效计算量减半：$$6Lsh$$。Megatron 按因果减半计（下节）。这一项与 $$6N$$ 的比是 $$\frac{6Lsh}{6 \cdot 12Lh^2} \approx \frac{s}{12h}$$（用 $$N \approx 12Lh^2$$），$$s = 8192$$、$$h = 8192$$ 时约 8%，$$s = 128K$$ 时约 130%——**长上下文训练里注意力的 FLOP 超过所有 GEMM 之和**，这是[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的[「上下文并行」](/parallelism-strategies-which-state-to-shard.html#四上下文并行)一章的算力背景。

### 3. Megatron 的 num_floating_point_operations()

`megatron/training/training.py` 的 `num_floating_point_operations(model_config, batch_size, *, sequence_length, ...)` 计算**一个 global batch** 的 FLOP，训练日志里的 `throughput per GPU (TFLOP/s/GPU)` 就是它除以 step 时间、$$10^{12}$$ 与卡数。结构分两层：每种层的类方法 `estimate_flops()` 只报自己**前向**的 FLOP，内层函数 `transformer_flops()` 按层数加总，最后统一乘 3。标准 Transformer 用到的两个 `estimate_flops()` 是这样的：

```python title="MLP 与 SelfAttention 的 estimate_flops（节选）"
# megatron/core/transformer/mlp.py，MLP.estimate_flops
projections = 3 if config.gated_linear_unit else 2
return 2 * projections * total_real_tokens_in_batch * config.hidden_size * config.ffn_hidden_size

# megatron/core/transformer/attention.py，SelfAttention.estimate_flops
projection_size = config.kv_channels * heads
flops = (
    4
    * total_real_tokens_in_batch
    * projection_size
    * (hidden + hidden * config.num_query_groups / heads)
    + 2 * seqlen_squared_sum_in_batch * projection_size
)
```

加总的骨架只有几行：

```python title="transformer_flops：按层数加总，再乘 3（节选）"
forward += num_dense_layers * estimate(MLP)
forward += num_standard_attention_layers * estimate(attention_type)
forward += 2 * total_real_tokens_in_batch * hidden_size * vocab_size  # 输出层，省略了 MTP 项
return 3 * forward + expanded  # expanded 只有 DSA 的索引器才非零
```

各层报的数里已经含「一次乘加 = 2 FLOP」，最后的 3 是前向加两次反向 GEMM，$$3 \times 2 = 6$$ 就是上一节的 6。乘完 3 之后，总式分成两段：

- **与 token 数线性**的一段，乘 `total_real_tokens_in_batch`：MLP 每层 $$3 \times 2 \times 3hf = 18hf$$（SwiGLU 三个矩阵），注意力投影每层 $$3 \times 4h^2(1 + g/a) = 12h^2(1 + g/a)$$，logits $$6hV$$。
- **与 $$\sum_i L_i^2$$ 成正比**的一段，是注意力分数：前向每层 $$2h \sum_i L_i^2$$。$$QK^T$$ 与 $$PV$$ 两个 GEMM 本来是 $$4h \sum_i L_i^2$$，因果 mask 减半得到 2；乘 3 之后每层 $$6h \sum_i L_i^2$$。

$$\sum_i L_i^2$$ 默认取 $$b \cdot s^2$$，代进去正是上一节因果减半后的 $$6Lsh$$ 每 token。它做成参数，是为了 packed sequence（THD 布局）下按真实子序列长度计，而不是按 padding 后的 $$s^2$$ 高估。这套估算还覆盖 MoE（只算路由到的 top-k 专家）、MLA（multi-head latent attention，把 KV 压成低秩隐向量的 attention）、MTP（multi-token prediction，一次预测多个 token 的模块）、Mamba 混合层，本篇不展开。

注意 Megatron 的 FLOP 里**不含重计算**——`transformer_flops()` 和各层的 `estimate_flops()` 都没有与 `recompute_granularity` 相关的项。所以 Megatron 日志里的 TFLOP/s/GPU 是**模型 FLOP** 口径，除以峰值就是下一章的 MFU 而不是 HFU。

### 4. 三档模型的 FLOP/token 与 step 时间下限

$$s = 8192$$，因果注意力：

| 模型 | N | 6N | 6N + 6Lsh（精确） | 一条 8192 序列的 FLOP | 一张 H100 的下限（989 TFLOPS） |
|---|---:|---:|---:|---:|---:|
| Llama 3 8B | 8.03 B | 48 GFLOP | 51 GFLOP | 4.2 × 10¹⁴ | 0.43 s |
| Llama 3 70B | 70.55 B | 423 GFLOP | 449 GFLOP | 3.7 × 10¹⁵ | 3.72 s |
| Llama 3 405B | 405.85 B | 2435 GFLOP | 2524 GFLOP | 2.1 × 10¹⁶ | 20.9 s |

Table: 三档模型的 FLOP/token 与 step 时间下限

"下限"的意思是：如果这条序列的每一个 FLOP 都以 989 TFLOPS 的速度执行、没有任何通信、气泡、kernel 启动与显存带宽瓶颈，需要这么久。实际训练的 step 时间做到这个下限的 2.5 倍以内——即 MFU 40%——就是好成绩（第七章）。

把它放大到一个真实的 step：70B、global batch 4M token（$$2^{22} = 4{,}194{,}304$$）、1024 张 H100：

$$
T_{\text{step}} \ge \frac{4.19 \times 10^6 \times 4.49 \times 10^{11}}{1024 \times 9.89 \times 10^{14}} = 1.86\ \text{s}
$$

40% MFU 下是 4.65 s。15T token 的预训练要 $$15 \times 10^{12} / 4.19 \times 10^6 = 3.6 \times 10^6$$ 个 step，每个 4.65 s，1024 卡上约 193 天；换成 8192 卡是 24 天。这是[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)配置推导的目标函数——每一个 MFU 百分点在这个尺度上值几天。

## 七、MFU 与 HFU

### 1. PaLM 的定义

PaLM 论文（Chowdhery et al. 2022，附录 B）定义 **Model FLOPs Utilization（MFU）**为：观测到的吞吐（token/s）与系统在峰值 FLOPS 下能达到的理论最大吞吐之比。理论最大吞吐 = 卡数 × 峰值 FLOPS ÷ 每 token 的**模型 FLOP**（上一章的 $$6N + $$ 注意力项，不含重计算）。等价地：

$$
\text{MFU} = \frac{\text{tokens/s} \times \text{FLOP/token}_{\text{model}}}{N_{\text{GPU}} \times \text{峰值 FLOPS}}
$$

PaLM 同时定义了 **Hardware FLOPs Utilization（HFU）**：硬件实际执行的 FLOP（含重计算）与峰值之比。两者的分子只差重计算那一项。PaLM 选 MFU 作为报告口径的理由是：HFU 依赖实现——开了全量重计算，硬件多执行 1/3 的 FLOP，HFU 就"好看"了 1/3，但训练一个 token 的**时间**没有变快——而 MFU 只依赖模型与硬件，是可以跨系统、跨实现比较的数。

这个定义有两个约定：

1. "峰值 FLOPS"用**dense** 的标称值（H100 bf16 989 TFLOPS，不是带结构化稀疏的 1979）。
2. 模型 FLOP 是否包含注意力的 $$s^2$$ 项没有统一惯例：PaLM 附录 B 的公式包含它，很多工程报告直接用 $$6N$$。$$s = 8192$$ 时两者差 6%（70B），报告 MFU 时应注明口径。本系列一律用带因果注意力项的精确值，与 Megatron 的 `num_floating_point_operations()` 一致。

### 2. 重计算：HFU 上升，MFU 不变

全量激活重计算让每层的前向执行两次：正常前向 + 反向前的重算。每参数每 token 的硬件 FLOP 从 $$2 + 4 = 6$$ 变成 $$2 + 2 + 4 = 8$$：

$$
\text{HFU}_{\text{full}} = \text{MFU} \times \frac{8}{6} = \frac{4}{3}\,\text{MFU}
$$

选择性重计算（只重算注意力分数）多的只是前向那部分 $$QK^T$$ 与 $$PV$$：每层每 token $$2sh$$（因果），70B 上是模型 FLOP 的 2.4%，MFU 40% 时 HFU 只高约 1 个百分点。FlashAttention 内建的重算只有 $$QK^T$$，再减半，是 1.2%。

于是同一个训练任务，开全量重计算之后：step 时间变长（多算了 1/3 的前向）→ tokens/s 下降 → MFU **下降**；而 HFU 的分子也乘了 4/3，抵消了大部分下降，甚至可能上升（重计算的 GEMM 形状规整、kernel 效率高）。**HFU 上升不等于训练变快**。这是为什么读任何"利用率"数字时要先问它是哪一个。两个口径逐项对比：

| | MFU | HFU |
|---|---|---|
| 分子里的 FLOP/token | 模型 FLOP：$$6N + 6Lsh$$，不含重计算 | 硬件实际执行的 FLOP：模型 FLOP + 重计算 |
| 分母 | $$N_{\text{GPU}} \times$$ 峰值 FLOPS（dense 标称） | 同左 |
| 依赖什么 | 只依赖模型与硬件，可跨系统比较 | 还依赖实现（重计算策略、kernel 融合） |
| 开全量重计算后 | step 变慢 → tokens/s 下降 → **下降** | 分子 × 4/3，基本抵消，**不变或上升** |
| 只开选择性重计算 / FlashAttention | 几乎不变 | 比 MFU 高约 1 个 / 0.5 个百分点 |
| 能换算成什么 | 训练要跑多少天 | GPU 忙不忙 |
| 谁在报告 | PaLM、Llama 3 Table 4、Megatron 的 TFLOP/s/GPU ÷ 峰值 | Narayanan et al. 2021 的 52%（含重计算那次前向） |

Table: MFU 与 HFU 的差别

### 3. 同一个例子算两遍

70B、1024 张 H100、global batch 4M token，实测 step 时间 4.5 s。下图是两个口径的分子——同一个 step，MFU 与 HFU 只在"算不算重计算"上不同：

![MFU 与 HFU 的分子：模型需要的计算（MFU 分子）加选择性重计算的一小块，或全量重计算的一整段（HFU 分子）；同一例子 MFU 41.3%、HFU 42.3%（选择性）或 55.1%（全量）](/img/in-post/training-state-mfu-vs-hfu.svg)

| 量 | 计算 | 结果 |
|---|---|---:|
| tokens/s | 4,194,304 / 4.5 | 932 K token/s |
| 模型 FLOP/token | 第六章精确值 | $$4.49 \times 10^{11}$$ |
| 模型 FLOP/s（全集群） | $$932 \times 10^3 \times 4.49 \times 10^{11}$$ | $$4.19 \times 10^{17}$$ |
| 峰值 FLOP/s（全集群） | $$1024 \times 9.89 \times 10^{14}$$ | $$1.013 \times 10^{18}$$ |
| **MFU** | $$4.19 \times 10^{17} / 1.013 \times 10^{18}$$ | **41.3%** |

Table: 70B / 1024 H100 例子的 MFU 计算

假设这个 4.5 s 是**开了全量重计算**才把激活塞进显存的：

| 量 | 计算 | 结果 |
|---|---|---:|
| 硬件 FLOP/token | $$4.49 \times 10^{11} \times 4/3$$ | $$5.99 \times 10^{11}$$ |
| **HFU** | $$41.3\% \times 4/3$$ | **55.1%** |

Table: 全量重计算下的 HFU 计算

如果只是选择性重计算（重跑 $$QK^T$$ 与 $$PV$$）：

| 量 | 计算 | 结果 |
|---|---|---:|
| 额外 FLOP/token | $$2 L s h = 2 \times 80 \times 8192 \times 8192$$ | $$1.07 \times 10^{10}$$（占模型 FLOP 的 2.4%） |
| **HFU** | $$41.3\% \times 1.024$$ | **42.3%** |

Table: 选择性重计算下的额外 FLOP

不开重计算、只用 FlashAttention 时，内建的重算是其中 $$QK^T$$ 那一半，$$5.4 \times 10^9$$ FLOP/token（1.2%），HFU 是 41.8%。

同一个 4.5 s，三个数字：MFU 41.3%、HFU 42.3% 或 55.1%。用[第八章](#八train-ledger用代码把本篇的账算一遍)的 `cli.py --model 70b --tokens 4194304 --gpus 1024 --step-time 4.5` 可以复现这三个数。对训练团队有意义的只有 41.3%——它直接换算成"这 15T token 要跑多少天"；55.1% 只说明 GPU 忙不忙，不说明忙得有没有用。

### 4. 参考水平

几个公开的锚点（全部为论文报告值）：

| 来源 | 硬件 | 利用率 | 口径说明 |
|---|---|---|---|
| Narayanan et al. 2021（Megatron-LM，SC'21） | 3072 × A100，1T 模型 | 52%（163 TFLOPS） | 论文的 FLOP 公式 96 s L h²(…) 含全量重计算的那次前向（8 而不是 6），按 PaLM 术语更接近 HFU |
| Chowdhery et al. 2022（PaLM） | 6144 × TPU v4，540B | 46.2% MFU | PaLM 自己的定义；同表给 MT-NLG 530B 30.2% MFU |
| Llama 3 论文（Dubey et al. 2024）Table 4 | 8192 × H100，405B | 43%（430 TFLOPS） | bf16 MFU；TP 8 / CP 1 / PP 16 / DP 64，s = 8192，每个 DP 组 32 条序列 |
| 同上 | 16384 × H100 | 41%（400 TFLOPS） | TP 8 / CP 1 / PP 16 / DP 128，s = 8192，每个 DP 组 16 条 |
| 同上 | 16384 × H100，长上下文 | 38%（380 TFLOPS） | TP 8 / CP 16 / PP 16 / DP 8，s = 131072，每个 DP 组 16 条 |

Table: 公开报告的 MFU 参考水平

从这几个数得到本系列反复使用的判断标准：**千卡 H100 上 dense 模型做到 40% 以上是好成绩；做不到 30% 说明有明确的问题**（气泡、通信未重叠、重计算过度、数据等待、straggler 之一或几个）。[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)的[「MFU 损失的七项拆解」](/thousand-gpu-configuration-and-mfu-tuning.html#六mfu-损失的七项拆解)就是把目标 MFU 与实测之间的差逐项归因。

Llama 3 的 405B 从 8K 卡到 16K 卡，MFU 掉了 2 个点（43% → 41%）。论文给的原因是 batch：全局 batch 保持 1600 万 token 不变，DP 组从 64 个变成 128 个，每组分到的序列就从 32 条降到 16 条。每组的 micro-batch 少了，流水线的气泡占比随之上升（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的[「流水线并行」](/parallelism-strategies-which-state-to-shard.html#五流水线并行)一章）。

### 5. Megatron 的 TFLOP/s/GPU 日志

打开 `--log-throughput` 后，Megatron 每个日志间隔打印 `throughput per GPU (TFLOP/s/GPU)`，计算方式在 `training_log()` 里：

```python title="training_log：TFLOP/s/GPU 的计算"
llm_world_size = cfg.get_model_world_size()
throughput = num_floating_point_operations(
    cfg.model, batch_size, sequence_length=sequence_length, ...
) / (elapsed_time_per_iteration * 10**12 * llm_world_size)
```

分子是第六章的模型 FLOP（不含重计算），所以这个数除以峰值就是 MFU：430 TFLOP/s/GPU 在 H100 上是 43%。`compute_throughputs_and_append_to_progress_log()` 另外维护整个任务从启动以来的累计吞吐（`Job throughput` 与 `Cumulative throughput`），把 checkpoint、重启、故障的时间都摊进去——这是[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的[「故障率数学：从 MTBF 到有效训练时间」](/fault-tolerance-and-elastic-training.html#二故障率数学从-mtbf-到有效训练时间)一章的一个原始数据源。

## 八、train-ledger：用代码把本篇的账算一遍

练手项目 `train-ledger/` 的第一批文件是本篇公式的可执行版本：输入模型结构、精度、优化器、micro-batch、每 step token 数、卡数与峰值算力，输出四种状态的字节数、FLOP/token、step 时间下限、MFU 与 HFU。它不依赖 torch，后面各篇会持续给它加文件（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)加 `ledger/parallel.py`，它 import 的正是这里的 `ModelSpec`、`StateBytes` 与 `state_bytes()`）。配套的 `01_state_toys.py` 在 CPU 上用真实张量把同一笔账量出来，子命令 `bytes` / `activations` / `flops` / `timeline` 的输出已分别贴在第三、四、六章里，`timeline` 还给第二章的时间线提供了曲线形状。

### 1. 接口

| 文件 | 输入 | 输出 | 对应正文 |
|---|---|---|---|
| `ledger/model.py` | 层数、隐藏维、头数、K/V 头数、FFN 维、词表、序列长 | `ModelSpec`，其 `params` 就是参数量 $$N$$ | 总览「记账符号」的三档模型表 |
| `ledger/memory.py` | `ModelSpec`、精度、优化器、micro-batch | `state_bytes()`：参数、梯度、优化器状态三项字节<br/>`activation_bytes_per_layer()`：标准层的一层激活<br/>`llama_activation_bytes_per_layer()`：Llama 式层的一层激活<br/>`activation_bytes()`：全部层加 logits | 第三、四章 |
| `ledger/flops.py` | `ModelSpec`、每 step token 数、卡数、峰值、实测 step 时间 | `flops_per_token()`、`step_time_lower_bound()`、`mfu()`、`hfu()` | 第六、七章 |
| `cli.py` | 命令行参数 | 一档或三档模型的账 | — |

Table: train-ledger 第一批文件的接口

### 2. 代码

`ledger/model.py`——模型规格与参数量：

```python title="ledger/model.py：模型规格与参数量"
"""train-ledger / ledger/model.py -- model specification and parameter count.

ModelSpec describes a dense decoder-only Transformer (Llama style: RMSNorm,
GQA, SwiGLU MLP, untied input/output embeddings). No torch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelSpec:
    name: str
    layers: int            # L
    hidden: int            # h
    heads: int             # a
    vocab: int             # V
    seq_len: int           # s (training sequence length)
    ffn_hidden: int        # f (SwiGLU: three h x f matrices)
    kv_heads: int | None = None     # GQA groups; None = MHA
    tie_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def kv_dim(self) -> int:
        return (self.kv_heads or self.heads) * self.head_dim

    @property
    def layer_params(self) -> int:
        h, f = self.hidden, self.ffn_hidden
        attn = h * h + 2 * h * self.kv_dim + h * h      # Wq, Wk, Wv, Wo
        mlp = 3 * h * f                                 # gate, up, down
        norms = 2 * h                                   # two RMSNorms
        return attn + mlp + norms

    @property
    def embedding_params(self) -> int:
        emb = self.vocab * self.hidden
        return emb if self.tie_embeddings else 2 * emb

    @property
    def params(self) -> int:
        """N: total trainable parameters."""
        return self.layers * self.layer_params + self.embedding_params + self.hidden

    @property
    def non_embedding_params(self) -> int:
        return self.params - self.embedding_params


def llama3_8b() -> ModelSpec:
    return ModelSpec("llama3-8b", layers=32, hidden=4096, heads=32, vocab=128256,
                     seq_len=8192, ffn_hidden=14336, kv_heads=8)


def llama3_70b() -> ModelSpec:
    return ModelSpec("llama3-70b", layers=80, hidden=8192, heads=64, vocab=128256,
                     seq_len=8192, ffn_hidden=28672, kv_heads=8)


def llama3_405b() -> ModelSpec:
    return ModelSpec("llama3-405b", layers=126, hidden=16384, heads=128, vocab=128256,
                     seq_len=8192, ffn_hidden=53248, kv_heads=8)
```

`ledger/memory.py`——四种状态的字节数：

```python title="ledger/memory.py：四种状态的字节数"
"""train-ledger / ledger/memory.py -- bytes of the four training states.

state_bytes(model, precision, optimizer) -> StateBytes    resident: params, grads, optim
activation_bytes_per_layer(model, micro_batch, flash)     transient: one layer, one micro-batch
llama_activation_bytes_per_layer(model, micro_batch)      same, for a SwiGLU + GQA block
No torch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

from ledger.model import ModelSpec

# bytes per parameter: compute-dtype params, grads, and the fp32 master copy
# (only when the compute dtype is not fp32).
PRECISION = {
    "fp32":          dict(param=4, grad=4, master=0),   # 16 B/param with Adam
    "bf16":          dict(param=2, grad=2, master=4),   # 16 B/param with Adam
    "bf16-fp32grad": dict(param=2, grad=4, master=4),   # Megatron default: 18 B/param
    "fp16":          dict(param=2, grad=2, master=4),   # 16 B + loss scale
}
OPTIMIZER = {"adam": 2, "adamw": 2, "sgd-momentum": 1, "sgd": 0}   # fp32 slots / param


@dataclass
class StateBytes:
    params_bytes: int
    grads_bytes: int
    optim_bytes: int     # fp32 master params + optimizer moments

    @property
    def total(self) -> int:
        return self.params_bytes + self.grads_bytes + self.optim_bytes


def bytes_per_param(precision: str, optimizer: str) -> tuple[int, int, int]:
    p = PRECISION[precision]
    return p["param"], p["grad"], p["master"] + 4 * OPTIMIZER[optimizer]


def state_bytes(model: ModelSpec, precision: str = "bf16", optimizer: str = "adam") -> StateBytes:
    n = model.params
    bp, bg, bo = bytes_per_param(precision, optimizer)
    return StateBytes(params_bytes=n * bp, grads_bytes=n * bg, optim_bytes=n * bo)


def activation_bytes_per_layer(model: ModelSpec, micro_batch: int = 1, flash: bool = True) -> float:
    """Korthikanti et al. 2022: s*b*h*(34 + 5*a*s/h) bytes per layer, bf16 activations.
    The 5*a*s/h term is the materialised score matrix (softmax out, dropout mask,
    dropout out); FlashAttention never stores it, so flash=True drops it."""
    s, b, h, a = model.seq_len, micro_batch, model.hidden, model.heads
    total = 34.0 * s * b * h
    if not flash:
        total += 5.0 * a * s * s * b
    return total


def llama_activation_bytes_per_layer(model: ModelSpec, micro_batch: int = 1) -> float:
    """One Llama block (RMSNorm, GQA, unfused SwiGLU, no dropout, FlashAttention), bf16.
    Per token: norm inputs 4h + QKV input 2h + Q 2h + K, V 4*kv_dim + output-projection
    input 2h + MLP input 2h + SwiGLU gate, silu(gate), up, product 8f."""
    h, f = model.hidden, model.ffn_hidden
    return model.seq_len * micro_batch * (12.0 * h + 4.0 * model.kv_dim + 8.0 * f)


def activation_bytes(model: ModelSpec, micro_batch: int = 1, flash: bool = True) -> float:
    """All layers, one micro-batch, no recompute, plus logits (bf16 + fp32 copy for the loss)."""
    logits = model.seq_len * micro_batch * model.vocab * (2 + 4)
    return model.layers * activation_bytes_per_layer(model, micro_batch, flash) + logits


def fmt(b: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(b) < 1000 or unit == "TB":
            return f"{b:7.2f} {unit}"
        b /= 1000
```

`ledger/flops.py`——FLOP/token、MFU/HFU 与 step 时间下限：

```python title="ledger/flops.py：FLOP/token、MFU/HFU 与 step 时间下限"
"""train-ledger / ledger/flops.py -- FLOPs per token, MFU / HFU, step-time bound.
No torch dependency.
"""
from __future__ import annotations

from ledger.model import ModelSpec

H100_SXM_BF16_DENSE = 989e12        # nominal, no sparsity
A100_SXM_BF16_DENSE = 312e12


def flops_per_token(model: ModelSpec, causal: bool = True) -> float:
    """Forward + backward FLOPs per token.
    6 x (every parameter that sits in a GEMM: non-embedding params + output head h*V):
      forward 2 FLOP/param, backward 4 (dgrad + wgrad).
    + attention scores: QK^T and PV are 2*s*h each per token forward, x3 with backward
      = 12*s*h per layer; a causal mask halves the useful work (Megatron counts it so)."""
    gemm_params = model.non_embedding_params + model.hidden * model.vocab
    attn = 12.0 * model.layers * model.seq_len * model.hidden
    return 6.0 * gemm_params + (attn / 2 if causal else attn)


def flops_per_token_6n(model: ModelSpec) -> float:
    """The textbook 6N, N = all parameters."""
    return 6.0 * model.params


def recompute_factor(model: ModelSpec, policy: str) -> float:
    """hardware FLOPs / model FLOPs under an activation-recompute policy."""
    if policy == "none":
        return 1.0
    if policy == "full":                 # one extra forward: (2 + 4 + 2) / 6
        return 4.0 / 3.0
    if policy == "selective":            # only the two score matmuls are recomputed
        return 1.0 + 2.0 * model.layers * model.seq_len * model.hidden / flops_per_token(model)
    raise ValueError(policy)


def mfu(model: ModelSpec, tokens_per_sec: float, n_gpus: int, peak_flops: float) -> float:
    """PaLM: observed tokens/s over the tokens/s a system at peak FLOPS would reach,
    counting only the FLOPs the model needs (recompute excluded)."""
    return tokens_per_sec * flops_per_token(model) / (n_gpus * peak_flops)


def hfu(model: ModelSpec, tokens_per_sec: float, n_gpus: int, peak_flops: float,
        recompute: str = "none") -> float:
    """Hardware FLOPs utilisation: mfu() with the recomputed FLOPs counted as useful."""
    return mfu(model, tokens_per_sec, n_gpus, peak_flops) * recompute_factor(model, recompute)


def step_time_lower_bound(model: ModelSpec, tokens_per_step: int, n_gpus: int,
                          peak_flops: float = H100_SXM_BF16_DENSE, mfu_target: float = 1.0) -> float:
    """seconds/step if every GPU sustained mfu_target x peak on the model's own FLOPs."""
    return tokens_per_step * flops_per_token(model) / (n_gpus * peak_flops * mfu_target)
```

`cli.py`——把三者串起来。`report()` 对一档模型逐行打印上面几个函数的结果，每一行对应下一节输出里的一行：

```python title="cli.py：把三者串起来"
#!/usr/bin/env python3
"""train-ledger / cli.py -- states, FLOPs and the step-time bound for one model.

  python cli.py                                   # Llama 3 8B / 70B / 405B, s = 8192
  python cli.py --model 70b --tokens 4194304 --gpus 1024 --step-time 4.5
"""
import argparse

from ledger.model import llama3_8b, llama3_70b, llama3_405b
from ledger.memory import (state_bytes, activation_bytes_per_layer, activation_bytes,
                           llama_activation_bytes_per_layer, fmt)
from ledger.flops import (flops_per_token, flops_per_token_6n, step_time_lower_bound,
                          mfu, hfu, H100_SXM_BF16_DENSE)

MODELS = {"8b": llama3_8b, "70b": llama3_70b, "405b": llama3_405b}


def report(m, a):
    st = state_bytes(m, a.precision, a.optimizer)
    print(f"== {m.name}: L={m.layers} h={m.hidden} a={m.heads} kv={m.kv_heads} "
          f"f={m.ffn_hidden} V={m.vocab} s={m.seq_len}")
    print(f"  N = {m.params / 1e9:.2f} B   ({a.precision} + {a.optimizer}: {st.total / m.params:.0f} B/param)")
    print(f"  params {fmt(st.params_bytes)}  grads {fmt(st.grads_bytes)}  optim {fmt(st.optim_bytes)}"
          f"  resident {fmt(st.total)}")
    print(f"  activation/layer (b={a.micro_batch}): {fmt(activation_bytes_per_layer(m, a.micro_batch))} flash"
          f" | {fmt(activation_bytes_per_layer(m, a.micro_batch, flash=False))} materialised scores"
          f" | all layers + logits {fmt(activation_bytes(m, a.micro_batch))}")
    llama = llama_activation_bytes_per_layer(m, a.micro_batch)
    print(f"  Llama block/layer (b={a.micro_batch}): {fmt(llama)}"
          f" | all layers {fmt(m.layers * llama)}")
    print(f"  FLOPs/token: 6N = {flops_per_token_6n(m) / 1e9:.0f} GFLOP, with causal attention"
          f" = {flops_per_token(m) / 1e9:.0f} GFLOP;  one {m.seq_len}-token sequence on one H100"
          f" >= {step_time_lower_bound(m, m.seq_len, 1, a.peak):.2f} s")
    if a.tokens and a.gpus:
        t = step_time_lower_bound(m, a.tokens, a.gpus, a.peak)
        print(f"  {a.tokens / 2**20:.0f} Mi tokens/step on {a.gpus} GPUs: >= {t:.2f} s at 100%,"
              f" {t / a.mfu:.2f} s at {a.mfu:.0%} MFU")
        if a.step_time:
            tps = a.tokens / a.step_time
            print(f"  observed {a.step_time} s/step = {tps / 1e3:.0f} K tokens/s -> "
                  f"MFU {mfu(m, tps, a.gpus, a.peak):.1%}  HFU(selective) "
                  f"{hfu(m, tps, a.gpus, a.peak, 'selective'):.1%}  HFU(full) {hfu(m, tps, a.gpus, a.peak, 'full'):.1%}")
    print()
```

`cli.py` 的 `__main__` 部分只用 argparse 读九个参数，再对选中的模型逐个调用 `report()`，这里不贴：`--model`（`8b` / `70b` / `405b`，缺省三档都算）、`--precision`（缺省 `bf16`）、`--optimizer`（`adam`）、`--micro-batch`（1）、`--tokens`（每 step token 数）、`--gpus`、`--peak`（缺省 H100 的 989e12）、`--mfu`（目标 MFU，缺省 0.4）、`--step-time`（实测秒 / step）。

### 3. 输出与对账

运行 `python cli.py` 输出三档模型的账（`ledger/` 目录下要有一个空的 `__init__.py`）：

```text title="python cli.py 的输出：三档模型的账"
== llama3-8b: L=32 h=4096 a=32 kv=8 f=14336 V=128256 s=8192
  N = 8.03 B   (bf16 + adam: 16 B/param)
  params   16.06 GB  grads   16.06 GB  optim   96.36 GB  resident  128.48 GB
  activation/layer (b=1):    1.14 GB flash |   11.88 GB materialised scores | all layers + logits   42.81 GB
  Llama block/layer (b=1):    1.38 GB | all layers   44.02 GB
  FLOPs/token: 6N = 48 GFLOP, with causal attention = 51 GFLOP;  one 8192-token sequence on one H100 >= 0.43 s

== llama3-70b: L=80 h=8192 a=64 kv=8 f=28672 V=128256 s=8192
  N = 70.55 B   (bf16 + adam: 16 B/param)
  params  141.11 GB  grads  141.11 GB  optim  846.64 GB  resident    1.13 TB
  activation/layer (b=1):    2.28 GB flash |   23.76 GB materialised scores | all layers + logits  188.84 GB
  Llama block/layer (b=1):    2.72 GB | all layers  217.43 GB
  FLOPs/token: 6N = 423 GFLOP, with causal attention = 449 GFLOP;  one 8192-token sequence on one H100 >= 3.72 s

== llama3-405b: L=126 h=16384 a=128 kv=8 f=53248 V=128256 s=8192
  N = 405.85 B   (bf16 + adam: 16 B/param)
  params  811.71 GB  grads  811.71 GB  optim    4.87 TB  resident    6.49 TB
  activation/layer (b=1):    4.56 GB flash |   47.51 GB materialised scores | all layers + logits  581.29 GB
  Llama block/layer (b=1):    5.13 GB | all layers  646.86 GB
  FLOPs/token: 6N = 2435 GFLOP, with causal attention = 2524 GFLOP;  one 8192-token sequence on one H100 >= 20.91 s
```

第七章的例子（70B、1024 卡、4.5 s/step），以及 Megatron 默认的 18 字节：

```text title="cli.py 算第七章的例子：70B、1024 卡、4.5 s/step"
$ python cli.py --model 70b --tokens 4194304 --gpus 1024 --step-time 4.5
== llama3-70b: ...
  4 Mi tokens/step on 1024 GPUs: >= 1.86 s at 100%, 4.65 s at 40% MFU
  observed 4.5 s/step = 932 K tokens/s -> MFU 41.3%  HFU(selective) 42.3%  HFU(full) 55.1%

$ python cli.py --model 70b --precision bf16-fp32grad
  N = 70.55 B   (bf16-fp32grad + adam: 18 B/param)
  params  141.11 GB  grads  282.21 GB  optim  846.64 GB  resident    1.27 TB
```

70B 这一档的输出与正文各章的数字：

| 输出项 | 输出值 | 正文出处 |
|---|---:|---|
| `resident`（bf16 + Adam） | 1.13 TB | 第三章第 5 节，16N 列 |
| `resident`（`bf16-fp32grad`） | 1.27 TB | 第三章第 5 节，18N 列 |
| `activation/layer` flash | 2.28 GB | 第四章第 3 节，34sbh 每层 |
| `Llama block/layer` | 2.72 GB | 第四章第 3 节，40.5sbh 每层 |
| `materialised scores` | 23.76 GB | 第四章第 3 节，2.28 + 21.5（5as²b 每层） |
| `all layers + logits` | 188.84 GB | 第四章第 3 节，188.8 GB |
| `FLOPs/token` | 449 GFLOP | 第六章第 4 节 |
| 一条序列、一张 H100 的下限 | 3.72 s | 第六章第 4 节 |
| 4 Mi token、1024 卡的下限 | 1.86 s | 第六章第 4 节 |
| MFU / HFU（选择性）/ HFU（全量） | 41.3% / 42.3% / 55.1% | 第七章第 3 节 |

Table: cli.py 的 70B 输出与正文的对账

**说明**：

- `ModelSpec.params` 按 Llama 结构（GQA、SwiGLU、RMSNorm、不共享的输入输出 embedding）计，与 Megatron `compute_weight_and_optimizer_memory()` 的结构公式是同一套算法的简化版（没有 MoE / MLA / MTP 分支）。
- `state_bytes()` 的 `precision` 字符串对应第三章的四种组合，`"bf16"` 是 16 字节，`"bf16-fp32grad"` 是 Megatron 默认的 18 字节。
- `activation_bytes_per_layer()` 用论文的标准层系数 34，与 Megatron 的 $$18 + 4f/h$$ 在 $$f = 4h$$ 时相同；`llama_activation_bytes_per_layer()` 按 SwiGLU + GQA 层实际保留的张量计，70B 是 40.5。前者用来和论文对照，后者用来给 Llama 式模型定配置。
- `flops_per_token()` 的 `causal=True` 与 Megatron 一致；`recompute_factor()` 的 `"selective"` 重算的是 $$QK^T$$ 与 $$PV$$ 两个 GEMM；FlashAttention 内建的重算只有 $$QK^T$$，是它的一半。
- 这个脚本没有并行维度：它算的是"整个模型放在一张无限大的卡上"的账。[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)给它加上 TP/PP/DP/CP/EP 与 ZeRO 级别，回答这 1.13 TB 怎么切、切了之后每 step 要搬多少字节。

## 九、本文小结

### 1. 要点回顾

- 训练的全部状态是四样：参数、梯度、优化器状态、激活。前三样是 $$N$$ 的线性函数，常驻或每 step 满一次；激活是每 micro-batch token 数的线性函数，前向堆高、反向释放。激活峰值在前向末，梯度峰值在反向末，两者不同时。
- bf16 混合精度 + Adam 每参数 16 字节：bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + fp32 一阶矩 4 + 二阶矩 4。fp32 主参数不是冗余——bf16 的 0.4% 相对精度存不下 $$10^{-5}$$ 量级的更新。Megatron 默认 fp32 累加梯度，18 字节（2 + 4 + 12），分布式优化器下 $$6 + 12/N_d$$。
- 三档模型的常驻状态：8B 128 GB、70B 1.13 TB、405B 6.49 TB。8B 单卡也放不下；70B 至少 15 张 H100 的显存；405B 的数就是它 checkpoint 的量级。
- 激活每层 $$sbh(34 + 5as/h)$$（Korthikanti et al. 2022）；34 = 10（TP 切不开）+ 24（TP 切得开）；$$5as/h$$ 是分数矩阵，FlashAttention 不物化它，条件是用融合 kernel、注意力 dropout 不落地。$$s = 8192$$、$$b = 1$$：8B 每层 1.14 GB、70B 2.28 GB、405B 4.56 GB；不用 Flash 则各乘 10 倍。Llama 式层（SwiGLU + GQA）的系数是 $$12 + 4h_{kv}/h + 8f/h$$，70B 为 40.5，约 1.2 倍。logits 一条序列 6.3 GB。
- Megatron 的 `compute_activation_memory()` 用 $$18 + 4f/h$$（SP + 选择性重计算），`compute_activation_memory_without_sp()` 用 $$10 + 24/t$$；两者都不含 $$5as/h$$。
- 80 GB 的卡：CUDA context 0.5–1 GiB、NCCL 1–3 GiB、库 workspace、allocator 碎片 5–15%、安全边际——留给张量的约 61–72 GiB。`memory_allocated` < `memory_reserved` < 驱动看到的占用，三层数字分别对应张量、allocator、进程。
- 每参数每 token 6 FLOP（前向 2、dgrad 2、wgrad 2），严格是参与 GEMM 的参数 $$N_{\text{GEMM}}$$（含输出层，不含输入 embedding），与总参数量 $$N$$ 差约 1.5%，工程上不区分；注意力分数每层每 token $$12sh$$，因果减半为 $$6sh$$。70B、$$s = 8192$$：449 GFLOP/token；一条序列在一张 H100 上下限 3.72 s；4M token/step、1024 卡下限 1.86 s。
- MFU（PaLM）= 观测 token/s × 模型 FLOP/token ÷（卡数 × 峰值），不含重计算；HFU 含重计算。全量重计算 HFU = 4/3 MFU。同一个 4.5 s：MFU 41.3%、HFU 42.3%（选择性）或 55.1%（全量重计算）。Megatron 论文 A100 上 52%（含重计算），PaLM 46.2% MFU，Llama 3 405B 38–43% MFU；千卡 H100 dense 40% 以上是好成绩。
- Megatron 的 `num_floating_point_operations()` 把各层 `estimate_flops()` 报的前向 FLOP（一次乘加算 2）加总再乘 3，因果减半、按 $$\sum L_i^2$$ 算注意力、不含重计算；日志里的 TFLOP/s/GPU 除以峰值就是 MFU。

### 2. 符号与公式速查

**符号**

| 符号 | 含义 |
|---|---|
| N · s · b · h · a · L · f · V | 参数量 · 序列长 · micro-batch · 隐藏维 · 头数 · 层数 · FFN 维 · 词表 |
| N_d · N_t · N_p · N_c · N_e | 数据 / 张量 / 流水 / 上下文 / 专家并行度 |
| m · B | 梯度累积步数 · global batch（token）= s·b·m·N_d |
| δ · M | 一次 checkpoint 的开销时间 · 集群 MTBF |

Table: 符号速查

**字节**

| 项 | 公式 |
|---|---|
| 常驻状态（bf16 + Adam） | 16N = 2N 参数 + 2N 梯度 + 12N（fp32 主参数 + m + v） |
| 常驻状态（fp32 梯度，Megatron） | 18N = 2N + 4N + 12N；分布式优化器 (6 + 12/N_d)N |
| 激活 / 层 / micro-batch | sbh(34 + 5as/h)<br/>FlashAttention → 34sbh<br/>TP+SP → 34sbh/N_t<br/>34 = 10 + 24<br/>Llama 式层：sb(12h + 4h_kv + 8f)，70B 为 40.5sbh |
| logits | s·b·V·(2 + 4) |
| 每卡可用 | ≈ 总容量 − context − NCCL − workspace − 碎片 − 边际 ≈ 61–72 GiB（80 GB 卡） |

Table: 字节公式速查

**FLOP 与时间**

| 项 | 公式 |
|---|---|
| FLOP / token | 6N + 6Lsh（因果；全 mask 为 12Lsh），N = 参与 GEMM 的参数 ≈ N |
| step 下限 | T ≥ B × FLOP/token ÷ (N_GPU × 峰值) |
| MFU | tokens/s × FLOP/token ÷ (N_GPU × 峰值)，不含重计算 |
| HFU | MFU × 硬件 FLOP / 模型 FLOP<br/>全量重计算 × 4/3<br/>选择性 × (1 + 2Lsh / FLOP/token)<br/>FlashAttention 内建重算 × (1 + Lsh / FLOP/token) |
| 参考 | H100 989 TFLOPS（bf16 dense，标称）<br/>A100 312<br/>千卡 dense 好成绩 ≥ 40% MFU |

Table: FLOP 与时间公式速查

**三档模型 @ s = 8192, b = 1**

| 模型 | N | 16N | 激活/层（34sbh） | 全部激活 + logits | FLOP/token | 单卡单序列下限 |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 8.03 B | 128 GB | 1.14 GB | 42.8 GB | 51 GFLOP | 0.43 s |
| 70B | 70.55 B | 1.13 TB | 2.28 GB | 188.8 GB | 449 GFLOP | 3.72 s |
| 405B | 405.85 B | 6.49 TB | 4.56 GB | 581.3 GB | 2524 GFLOP | 20.9 s |

Table: 三档模型在 s = 8192 下的速查数字

### 3. 本篇涉及的源码位置

| 路径 | 内容 |
|---|---|
| Megatron Core 0.21.0 `megatron/training/theoretical_memory_usage.py` | `compute_weight_and_optimizer_memory()`：按结构公式算参数量、最重分片，内部 `num_bytes_per_parameter()` 返回 18 或 $$6 + 12/d$$<br/>`compute_activation_memory()`（SP + 选择性重计算，每层 $$18 + 4f/h$$，除以 TP）<br/>`compute_activation_memory_without_sp()`（每层 $$10 + 24/t$$，×1.05）<br/>`report_theoretical_memory()` 按 `sequence_parallel` / `recompute_granularity` 选分支 |
| Megatron Core 0.21.0 `docs/user-guide/features/dist_optimizer.md` | 每参数字节表：fp16 20 / $$4 + 16/d$$，bf16 18 / $$6 + 12/d$$，fp32 16 / $$8 + 8/d$$ |
| Megatron Core 0.21.0 `megatron/training/training.py` | `num_floating_point_operations()` 及内层 `transformer_flops()`（各层前向 FLOP 加总后乘 3，不含重计算）<br/>`training_log()` 计算 `throughput`（TFLOP/s/GPU）、在 `--log-memory-to-tensorboard` 时记录 `torch.cuda.memory_stats()` 的 `reserved_bytes` / `allocated_bytes`、首次报告时调用 `report_theoretical_memory()` 与 `report_memory()`<br/>`compute_throughputs_and_append_to_progress_log()` |
| Megatron Core 0.21.0 `megatron/core/transformer/attention.py`、`mlp.py` | `SelfAttention.estimate_flops()`（投影项加按 $$\sum L_i^2$$ 算、已因果减半的分数项）、`MLP.estimate_flops()`（SwiGLU 三个矩阵） |
| Megatron Core 0.21.0 `megatron/training/utils/common_utils.py` | `report_memory()`：allocated / max allocated / reserved / max reserved（/ device memory used） |
| Megatron Core 0.21.0 `megatron/training/arguments.py` | `validate_args()`：bf16 下默认 `accumulate_allreduce_grads_in_fp32 = True`（18 字节的来源），`--grad-reduce-in-bf16` 关闭 |
| Megatron Core 0.21.0 `megatron/core/distributed/distributed_data_parallel.py`、`param_and_grad_buffer.py` | 反向 hook `param.main_grad.add_(param.grad.data)`；`_ParamAndGradBuffer` 的连续梯度 buffer，dtype 由 `grad_reduce_in_fp32` 决定 |
| Megatron Core 0.21.0 `megatron/core/transformer/transformer_config.py` | `TransformerConfig.recompute_granularity` / `recompute_method` / `recompute_num_layers` |
| PyTorch 2.16.0 `torch/cuda/memory.py` | `memory_stats()`（键 `allocated_bytes` / `reserved_bytes` / `active_bytes` / `inactive_split_bytes` / `requested_bytes` / `num_alloc_retries` / `num_ooms`）、`memory_allocated()`、`memory_reserved()`、`max_memory_allocated()`、`mem_get_info()`、`memory_summary()`、`_record_memory_history()` |
| PyTorch 2.16.0 `c10/core/AllocatorConfig.h`、`AllocatorConfig.cpp` | `kMinBlockSize` 512、`kSmallSize` 1 MiB、`kSmallBuffer` 2 MiB、`kMinLargeAlloc` 10 MiB、`kRoundLarge` 2 MiB、`large_segment_size()` 默认 20 MiB；环境变量 `PYTORCH_ALLOC_CONF`（旧名 `PYTORCH_CUDA_ALLOC_CONF`）与 `expandable_segments` 等选项 |
| PyTorch 2.16.0 `c10/cuda/CUDACachingAllocator.cpp` | caching allocator 本体：segment / block、小池与大池、expandable segments |
| PyTorch 2.16.0 `aten/src/ATen/cuda/CublasHandlePool.cpp` | `getChosenWorkspaceSize()`：Hopper / Blackwell 默认 32 MiB cuBLAS workspace，`CUBLAS_WORKSPACE_CONFIG` 覆盖 |
| train-ledger `ledger/model.py`、`ledger/memory.py`、`ledger/flops.py`、`cli.py` | 本篇公式的可执行版本，代码、输出与对账见[第八章](#八train-ledger用代码把本篇的账算一遍) |

Table: 本篇涉及的源码位置

> **每种并行都在"复制"和"切分"之间做交换：复制多占显存，切分多花通信。给定一个模型和一个集群的拓扑，每个维度的通信量是多少、走哪条链路、和计算能不能重叠？**

## 十、自测

1. 8B、70B、405B 三档模型 bf16 + Adam 的常驻训练状态各多少？分别至少要几张 80 GB 的 H100 才放得下状态本身？

   <details markdown="1"><summary>答案</summary>

   128 GB、1.13 TB、6.49 TB；按每卡 72 GB（67 GiB）可用：2、16、91 张——这还没算激活。405B 的 6.49 TB 也是它 checkpoint 的量级。

   </details>

2. fp32 主参数是冗余吗？去掉它会怎样？

   <details markdown="1"><summary>答案</summary>

   不是。每步更新 $$\Delta w / w$$ 在 $$10^{-5}$$ 量级，bf16 的相对精度只有 $$2^{-8} \approx 0.4\%$$，用 bf16 存主参数会把更新舍掉、参数不动（《[浮点格式、数值稳定性与混合精度](/floating-point-formats-and-mixed-precision.html)》）；所以 4 字节主参数必须留，这是 16 字节里最不能省的一项。

   </details>

3. 激活公式 $$sbh(34 + 5as/h)$$ 里 34 与 $$5as/h$$ 各是什么？FlashAttention 拿掉哪一项？

   <details markdown="1"><summary>答案</summary>

   34 = 10（TP 切不开的部分：LayerNorm 输入等）+ 24（TP 切得开的：QKV、MLP 中间量等）字节 / 元素；$$5as/h$$ 是注意力分数矩阵 $$s \times s$$ 的贡献（softmax 输出、dropout mask、dropout 输出），随序列长平方增长；FlashAttention 不物化它、反向重算，条件是用融合 kernel 且注意力 dropout 不落地。

   </details>

4. 观测 4.5 s / step，理论下限 1.86 s，MFU 多少？开全量重计算时 HFU 是多少？

   <details markdown="1"><summary>答案</summary>

   MFU = 1.86 / 4.5 = 41.3%；全量重计算多一次前向（FLOP ×4/3），HFU = 41.3% × 4/3 = 55.1%——HFU 好看但用户只关心 MFU，报告时要说清用的是哪个。

   </details>

5. `memory_allocated`、`memory_reserved`、`nvidia-smi` 看到的占用三个数字分别对应什么？80 GB 里为什么只有 61–72 GiB 能给张量？

   <details markdown="1"><summary>答案</summary>

   分别是当前张量占用、caching allocator 从驱动拿到的总量（含缓存与碎片）、进程占用（再含 CUDA context、NCCL buffer、cuBLAS workspace）；context 0.5–1 GiB、NCCL 1–3 GiB、库 workspace、碎片 5–15%、安全边际，扣完约 61–72 GiB。

   </details>

[^q0]: bf16 混合精度 + Adam 每参数 16 字节（bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + 两个矩 8），70B 是 **1.13 TB**——一张 80 GB 的卡连 1/14 都放不下，至少 15 张卡的显存只放状态；Megatron 默认 fp32 累加梯度是 18 字节，分布式优化器下每卡 $$6 + 12/N_d$$。而 80 GB 里真正能给张量的只有 61–72 GiB（CUDA context、NCCL、workspace、碎片各扣一块）。详见[第二章](#二四种状态与它们在一个-step-内的生命周期)、[第三章](#三混合精度的字节账16-与-18)、[第五章](#五显存之外为什么-80-gb-只有-70-多-gb-可用)。
[^q1]: $$sbh(34 + 5as/h)$$ 字节：$$s = 8192$$、$$b = 1$$、$$h = 8192$$ 时 70B 每层 **2.28 GB**（用 FlashAttention 不物化 $$5as/h$$ 的分数矩阵；不用则乘 10 倍），80 层就是 182 GB，还有 logits 一条序列 6.3 GB；换成 Llama 自己的 SwiGLU + GQA 层，系数从 34 变成 40.5，每层 2.72 GB——激活比状态更需要切开或重算。详见[第四章](#四激活的字节账sbh34--5ash)。
[^q2]: 每参数每 token 6 FLOP（前向 2、dgrad 2、wgrad 2）加注意力分数每层 $$6sh$$（因果减半），70B、$$s = 8192$$ 是 **449 GFLOP / token**；一条 8192 的序列在一张 H100 上下限 3.72 s，4M token / step、1024 卡下限 1.86 s。MFU = 观测 token/s × 模型 FLOP/token ÷（卡数 × 峰值），不含重计算；千卡 dense 拿到 40% 以上就是好成绩。详见[第六章](#六算力账6n-与注意力项)、[第七章](#七mfu-与-hfu)。
