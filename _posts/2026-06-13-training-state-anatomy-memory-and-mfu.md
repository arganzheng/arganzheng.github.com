---
layout: post
series: large-scale-training
title: "大规模训练工程（01）：训练任务的状态解剖——显存账与 MFU"
subtitle: "Anatomy of Training State: Memory Accounting and MFU"
tags: [Megatron, DeepSpeed, torchtitan, Distributed Training, MFU, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-06-13
---

> **更新 @2026-12-29**：Megatron Core 0.18.0 → 0.21.0，PyTorch 2.13.0 → 2.16.0。Megatron 的 FLOP 估算改由各层自己的 `estimate_flops()` 给出，第六章第 2 节的提示块按新源码写；第四章第 3 节补上 Llama 式层（SwiGLU、GQA）自己的激活系数，每卡可用显存的范围重算。

一张 H100 有 80 GB 显存、标称 989 TFLOPS 的 bf16 算力。一个 70B 参数的模型，用 bf16 混合精度加 Adam 训练，参数、梯度和[优化器状态](# "tip: 优化器为每个参数额外维护的数：AdamW 是一阶矩 m、二阶矩 v 各一个 fp32，再加一份 fp32 主参数，共 12 字节/参数，占混合精度训练常驻显存的 3/4；第三章逐项推导")加在一起是 1.13 TB——是那张卡的 14 倍。序列长 8192 时，它每一层的激活值还要 2.3 GB（按论文的标准 Transformer 层算，每层约 34·s·b·h 字节，$$34 \times 8192 \times 1 \times 8192 \approx 2.28 \times 10^9$$；系数 34 的逐项来源见[第四章第 1 节](#1-标准块的-34-从哪来)），80 层就是 180 GB；换成 Llama 自己的 SwiGLU 层还要再多两成（[第四章第 3 节](#3-llama-的-swiglu-块是多少)）。每个 token 的前向加反向要 4.5×10¹¹ 次浮点运算，一条 8192 token 的序列在一张卡上就算满了也要 3.7 秒。

这几个数字是本系列后面各篇的全部起点，每一篇都在回答其中一句话：

- 并行策略：1.13 TB 放到哪些卡上。
- micro-batch 与激活重计算：180 GB 的激活怎么塞进剩下的显存。
- MFU 调优：3.7 秒的理论下限实际跑成了多少。
- checkpoint：这 1.13 TB 里哪些必须落盘、多久落一次。
- 容错：一部分卡消失后这些字节怎么重建。

不先把这些数字算出来，后面的每一个决定都只能靠试。

算这些数字不需要 GPU，只需要一套一致的记账方法：训练任务的状态只有四样——**参数、梯度、优化器状态、激活**——每一样有明确的字节数公式、明确的生命周期；算力只有一个主项——每个参数每个 token 6 FLOP（前向一次乘加 2 FLOP，反向对输入、对权重各一次乘加 4 FLOP；第六章第 1 节推导）——加一个随序列长度增长的注意力项。把它们与硬件的两个数字（显存容量、峰值 FLOPS）放在一起，就得到显存够不够、step 时间下限是多少、MFU 是多少这三个答案。

这一篇不讨论任何并行策略，也不进入任何框架的进程组代码。它只做一件事：把这套记账方法建立起来，给出公式、三档模型（Llama 3 的 8B、70B、405B）在 $$s = 8192$$ 下的完整数字，并与 Megatron Core 0.21.0 里做同一件事的两段源码——`megatron/training/theoretical_memory_usage.py` 与 `megatron/training/training.py` 的 `num_floating_point_operations()`——逐项对上。

本篇的核心问题：

> **一个 70B 参数、序列长 8192 的模型，在一张 80 GB 的 H100 上，参数与优化器状态要多少字节？[^q0] 一层的激活要多少？[^q1] 每个 token 要多少 FLOP？[^q2] 把它们与 80 GB 和 989 TFLOPS 放在一起，就知道后面每一篇要解决的是什么。**

文中所有硬件峰值都是**标称值**（H100 SXM bf16 dense 989 TFLOPS、A100 312 TFLOPS），所有字节数都用十进制单位（1 GB = 10⁹ 字节）除非特别注明 GiB；涉及论文的数字在首次出现处注明出处。

## 一、总览

### 1. 四种状态与一张卡

Llama 3 的 8B 是最小的一档。用 bf16 混合精度加 Adam 训练，梯度按 Megatron 的默认设置用 fp32 累加，它要多少显存？

![Llama 3 8B 的显存账放进一张 80 GB H100：bf16 参数 2N、fp32 梯度 4N、fp32 主参数 4N、Adam m 4N、Adam v 4N 合计 18N = 144.5 GB，加上激活与 logits 42.8 GB（按标准层 34sbh）、非张量开销约 10 GiB，堆叠条约 198 GB，超出 80 GB 容量线约 118 GB](/img/in-post/training-state-budget-overview.svg)

**说明**：

- 前五段是**常驻状态**，大小只跟参数量有关。Llama 3 8B 实际有 8,030,261,248 个参数，约 8.03B：bf16 参数是 2 字节 × 8.03B = 16.1 GB，fp32 的四段各是 4 × 8.03 = 32.1 GB，合计 144.5 GB。
- 第六段是**激活**：前向算出来、留给反向用的中间结果，42.8 GB。它跟每次喂进去多少 token 有关，跟参数量无关。
- 最后一段是张量之外的开销，约 10 GiB。
- 合计约 198 GB，是容量线的约 2.5 倍，一张 80 GB 的卡只装得下其中的四成。

后面各篇做的事都能在这张图上标出来：把常驻的几段分到别的卡上，把每一段按张量或按层切开，用重算换掉激活那一段，或者把某一段暂时挪到主机内存。

### 2. 本文的章节安排

训练的性能只有两本账。**字节的账**决定一个配置能不能跑：四种状态加上张量之外的开销，要小于每卡容量。**FLOP 的账**决定它最快能跑多快：每 token 的 FLOP 乘以每 step 的 token 数，除以卡数与峰值，就是 step 时间的下限；下限与实测 step 时间之比就是 MFU。本文按这两本账的计算顺序组织：先算字节（第二到五章），再算 FLOP（第六、七章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从模型规格与硬件两个数字出发，字节一侧算到能不能跑，FLOP 一侧算到 MFU
flowchart TB
    IN["<b>输入：模型规格与一张卡的两个数字</b><br/>• L、h、a、f、V 定出参数量 N<br/>• s、b 定出每次前向喂进去多少 token<br/>• 每卡 80 GB 显存、峰值 989 TFLOPS"]
    subgraph bytes["字节的账：这个配置能不能跑（第二到五章）"]
        direction TB
        ST["<b>四种状态与生命周期（第二章）</b><br/>• 参数、梯度、优化器状态只跟 N 有关<br/>• 激活前向堆高、反向释放<br/>• 激活峰在前向末、梯度峰在反向末"]
        RES["<b>常驻字节：16N 或 18N（第三章）</b><br/>• bf16 参数 2 加梯度 2，fp32 梯度则是 4<br/>• fp32 主参数 4 加 Adam 两个矩 8"]
        ACT["<b>激活字节：每层 sbh(34 + 5as/h)（第四章）</b><br/>• 标准块 34，FlashAttention 拿掉 5as/h<br/>• Llama 70B 的 SwiGLU 块 40.5<br/>• 哪些能被 TP 切开"]
        OVH["<b>张量之外的开销（第五章）</b><br/>• CUDA context 与 NCCL buffer<br/>• allocator 的缓存块与碎片<br/>• 80 GB 里只有 61–72 GiB 能给张量"]
        ST -->|"对象清楚了，先算常驻的三样"| RES
        RES -->|"再算唯一与 N 无关的一样"| ACT
        ACT -->|"公式之外还占着十来个 GiB"| OVH
    end
    FIT{"常驻 + 激活 + 开销<br/>≤ 每卡可用显存？"}
    subgraph flops["FLOP 的账：最快能跑多快（第六、七章）"]
        direction TB
        SIX["<b>算力账：6N 与注意力项（第六章）</b><br/>• 每参数每 token 前向 2、dgrad 2、wgrad 2<br/>• 注意力分数每层 12sh，因果 mask 减半<br/>• 四个数相除得到 step 时间下限"]
        UTIL["<b>MFU 与 HFU（第七章）</b><br/>• MFU 是下限与实测 step 时间之比<br/>• HFU 把重计算也算进分子<br/>• 千卡 dense 做到 40% 以上是好成绩<br/>• 公式写成代码，与正文逐项对数"]
        SIX -->|"下限有了，和实测比"| UTIL
    end
    IN --> ST
    IN --> SIX
    OVH --> FIT
    FIT -- "放不下：切到多卡或用算力换激活" --> NEXT["<b>并行策略与重计算</b><br/>《并行策略全景》"]
    FIT -- "放得下，才有实测 step 时间" --> UTIL
    classDef by fill:#e3f2fd,stroke:#1565c0
    classDef fl fill:#fff3e0,stroke:#b45309
    classDef io fill:#eceff1,stroke:#546e7a
    class ST,RES,ACT,OVH by
    class SIX,UTIL fl
    class IN,NEXT io
```

**说明**：

- **四种状态与生命周期**：四种状态各是什么，哪几样常驻、哪几样来去，峰值在一个 step 的哪一刻（[第二章](#二四种状态与它们在一个-step-内的生命周期)）。
- **常驻字节**：参数、梯度、优化器状态都是参数量 $$N$$ 的线性函数，系数由精度与优化器定（[第三章](#三混合精度的字节账16-与-18)）。
- **激活字节**：唯一与 $$N$$ 无关的一样，由每次前向的 token 数定（[第四章](#四激活的字节账sbh34--5ash)）。
- **张量之外的开销**：不出现在任何公式里，但每次配置都要留出来（[第五章](#五张量之外的开销80-gb-里有多少能给张量)）。
- **算力账**：每 token 的 FLOP 是 6N 加一个随序列变长的注意力项，除以卡数与峰值得到 step 时间下限（[第六章](#六算力账6n-与注意力项)）。
- **MFU 与 HFU**：下限与实测的比值；两个口径只差重计算算不算（[第七章](#七mfu-与-hfu)）。
- **并行策略与重计算**：放不下时的出路，从[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)开始讲。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 四种状态的生命周期 | 四种状态各是什么<br/>反向要用前向的哪些量<br/>「激活」的三个意思<br/>一个 step 的时间线 |
| 三 | 混合精度的字节账 | 参数量怎样算<br/>为什么要 fp32 主参数<br/>16 字节与 18 字节<br/>优化器状态按卡数切开：6 + 12/d<br/>三档模型、三个框架 |
| 四 | 激活的字节账 | 标准块的 34<br/>FlashAttention 去掉 5as/h<br/>Llama 的 SwiGLU 块<br/>哪些能被 TP 切<br/>三档模型与 logits<br/>Megatron 的两个估算函数 |
| 五 | 张量之外的开销 | CUDA context、NCCL、allocator<br/>80 GB 逐项扣到 61–72 GiB<br/>对账工具与对象总表 |
| 六 | 算力账 | 6N 的来源<br/>注意力的 s² 项<br/>三档模型的 step 下限 |
| 七 | MFU 与 HFU | PaLM 的定义<br/>重计算的影响<br/>同一个例子算两遍<br/>公开的参考水平<br/>用代码对账 |
| 八 | 小结 | 要点、公式速查、源码位置 |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、四种状态与它们在一个 step 内的生命周期

### 1. 四种状态各是什么

#### 1.1 参数、梯度、优化器状态、激活

前向、反向、优化器更新和 cast 把四种状态串成一个循环。参数和优化器状态一直在显存里，梯度和激活在一个 step 内来去：

![四种状态的全景](/img/in-post/training-state-four-states-overview.svg)

**参数**是模型本身。混合精度下它有两份：一份 bf16，用来做前向和反向的矩阵乘；一份 fp32，叫**主参数**（master weights），由优化器持有，只在更新时读写。两份都常驻。

**梯度**在反向里从最后一层往前逐层产生，优化器更新时用掉，随后清零。反向结束、更新开始之前，全部 $$N$$ 个梯度同时在显存里。它可以是 bf16，也可以是 fp32，这是 16 字节与 18 字节的分界（第三章）。

**优化器状态**是优化器为每个参数维护的历史。Adam 要一阶矩 $$m$$ 和二阶矩 $$v$$，各一个 fp32 数，共 8 字节；加上 fp32 主参数的 4 字节，共 12 字节。它们只在更新时读写，其余时间占着显存不动。SGD with momentum 只要 4 字节，Adafactor 之类接近 0；大模型预训练基本都用 AdamW，本系列默认 12 字节。

**激活**是前向为反向留下的中间结果，前向逐层产生，反向逐层释放。具体留哪些，下一小节用一个两层网络说明。

| 状态 | 何时存在 | 字节数由什么决定 |
|---|---|---|
| 参数 | 常驻 | N × 2（bf16 计算副本） |
| 梯度 | 反向产生，更新后清零 | N × 2（bf16）<br/>N × 4（fp32 累加） |
| 优化器状态 | 常驻 | N × 12（fp32 主参数 4 + Adam m 4 + v 4） |
| 激活 | 前向产生，反向消费 | 每次前向的 token 数 × 隐藏维 × 层数 × 系数 |

Table: 训练的四种状态及其字节数

前三样跟参数量 $$N$$ 成正比，与 batch、序列长无关。第四样跟每次前向的 token 数成正比，与 $$N$$ 无关。两部分在一张卡的显存里相加，超过容量就放不下。

> [!NOTE] fp32 主参数算参数还是算优化器状态
> 两种归法都有。ZeRO 论文把它和 Adam 的两个矩合记为 $$K = 12$$ 字节的优化器状态，Megatron 的 `theoretical_memory_usage.py` 也这么算；另一些资料把它算进参数，于是写成「参数 6 字节 + 优化器 8 字节」。总数一样。
>
> 本篇用前一种，因为主参数和两个矩总是一起行动：
>
> - 读写时机相同，都只在 `optimizer.step()` 里用到。
> - 分到多张卡时一起切。Megatron 的分布式优化器先把主参数切成本 rank 的一片（`DistributedOptimizer._build_model_and_main_param_groups()` 里的 `shard_fp32_from_float16_groups`），Adam 只为这一片建两个矩。

#### 1.2 反向要用前向的哪些量

看一个两层网络，批次里的样本按行排：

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

> [!NOTE] 图和表省略了什么
> - 偏置：$$db_1$$、$$db_2$$ 只是把 $$G_H$$、$$G_Z$$ 按行求和，不用额外存东西。
> - $$G_Z = (P - Y)/m$$ 对应 softmax 加取平均的交叉熵，算它要的 $$P$$ 和 $$Y$$ 没画进图。
> - $$X$$ 是原始输入，不求梯度，所以不算 $$dX = G_H W_1^T$$，也就不用读 $$W_1$$。
> - PyTorch 实际存哪些张量跟算子实现有关，[《深度学习基础（03）：反向传播》](/backpropagation-by-hand.html)的「激活为什么要存」里打出了同一个网络的真实清单。

#### 1.3 「激活」的三个意思

同一个词有三种用法：ReLU 是激活**函数**；它算出来的 $$a = f(z)$$ 是激活**值**；训练显存里的「激活」是前向为反向保存的**全部张量**。下图把一层 Transformer 的保存量按实测字节排开，激活值只占 17%：

![激活的三个意思：激活函数、激活值、显存里的全部保存张量；狭义激活值只占 17%](/img/in-post/training-state-activation-three-meanings.svg)

本系列说「激活」都指第三种。只按 $$a = f(z)$$ 估，会漏掉约八成显存。

#### 1.4 激活与梯度逐层此消彼长

下图以 4 层为例，每一行是一层，横轴是一个 step 的时间槽：

![激活与梯度逐层的生命周期](/img/in-post/training-state-activation-grad-lifecycle.svg)

- **激活先进后出。** 第 1 层的激活最先产生，却要等反向走到最后才用得上，所以留得最久；第 L 层的激活刚产生就被反向消费。
- **梯度后产生的后用。** 反向从第 L 层往前走，第 L 层的梯度最先产生，但所有层的梯度都要等到 `optimizer.step()` 才被消费，然后一起清零。
- **两种状态在反向阶段此消彼长。** 每走完一个 Bi，就释放一层激活、多出一层梯度，下一节的时间线里，激活下降、梯度上升就是这样来的。

### 2. 一个 step 的时间线

下图是四种状态在一个 step 内的占用（单卡、无并行、$$m = 1$$；曲线的形状由 `01_state_toys.py timeline` 在一个 L=8 的小模型上真量出来——`saved_tensors_hooks` 记激活进出、`post-accumulate` hook 记每块梯度到账，纵轴再按 8B 的表格数字线性换算）：

![四种状态在一个 step 内的显存占用随时间的变化：bf16 参数 2N 与 fp32 主参数加 Adam m、v 12N 是两条常驻的水平带；激活在前向阶段逐层堆高、在反向阶段逐层释放，峰在前向末；梯度在反向阶段逐层填满、在 optimizer.step() 后清零，峰在反向末。曲线形状来自 toy 的 saved_tensors_hooks 与梯度 hook，纵轴按 8B 尺寸换算](/img/in-post/training-state-step-timeline.svg)

**说明**：

**1、峰值不在同一时刻**：激活的峰值在前向结束处，梯度的峰值在反向结束处，两者不同时达到最大。所以"参数 + 梯度 + 优化器状态 + 激活"简单相加是一个**保守的**上界；精确的峰值是 $$\max(\text{前向末}, \text{反向末})$$，取决于激活总量与梯度总量谁大。70B、$$b = 1$$、有 FlashAttention 时，激活是 182 GB，bf16 梯度是 141 GB，两者同一量级、激活略大，峰值就落在前向末。如果梯度 buffer 是常驻的（Megatron 的 `main_grad` 每 step 清零而不释放），前向末那一刻梯度的显存也已经占着，简单相加就是峰值本身。

**2、优化器步骤自己有临时显存**：Adam 更新时读 $$m$$、$$v$$、梯度、主参数，写回 $$m$$、$$v$$、主参数，再把主参数 cast 成 bf16 覆盖计算参数。融合的 Adam kernel（`torch._fused_adamw_` 等）几乎不用额外空间；非融合的 foreach 实现可能为一组参数分配一份临时值。

**3、梯度累积不改变峰值**：一个 step 可以分成 $$m$$ 个 micro-batch 依次前向、反向，梯度累加进同一块 buffer，激活在每个 micro-batch 的反向后释放。每个 micro-batch 的峰值形状都和上图一样，只是从第二个起，梯度那一层一直是满的。所以**激活按一个 micro-batch 算**，本篇的 $$b$$ 都是 micro-batch 的序列数。global batch 只影响 step 时间，不影响显存。例外是[流水线并行](/parallelism-strategies-which-state-to-shard.html#五流水线并行)，它让多个 micro-batch 同时在途。

## 三、混合精度的字节账：16 与 18

### 1. 参数量 N：三档 Llama 3

字节数都从参数量 $$N$$ 出发。Llama 3 一层有这些矩阵，$$h$$ 是隐藏维，$$h_{kv}$$ 是 K/V 的总维度（K/V 头数 × 每头维度），$$f$$ 是 FFN 中间维：

- 注意力：$$W_Q$$ 与 $$W_O$$ 各 $$h^2$$，$$W_K$$ 与 $$W_V$$ 各 $$h \cdot h_{kv}$$。
- FFN：SwiGLU 的 gate、up、down 三个矩阵，各 $$h \cdot f$$。
- 两个 RMSNorm，各 $$h$$。

$$L$$ 层加起来，再加输入、输出两张 embedding 表（各 $$V \cdot h$$，不共享）和最后一个 RMSNorm：

$$
N = L\,(2h^2 + 2h\,h_{kv} + 3hf + 2h) + 2Vh + h
$$

以 70B 为例：$$h = 8192$$、$$h_{kv} = 1024$$、$$f = 28672$$，一层是 $$1.342 + 0.168 + 7.046 \approx 8.556$$ 亿，80 层 684.5 亿；embedding 两张表 21.0 亿。合计 705.5 亿。

| 模型 | L | h | a | kv heads | f | V | N |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama 3 8B | 32 | 4096 | 32 | 8 | 14336 | 128256 | 8.03 B |
| Llama 3 70B | 80 | 8192 | 64 | 8 | 28672 | 128256 | 70.55 B |
| Llama 3 405B | 126 | 16384 | 128 | 8 | 53248 | 128256 | 405.85 B |

Table: 三档 Llama 3 模型的尺寸

三档尺寸来自 Llama 3 论文 Table 3，$$V$$ 取 128256（含特殊 token）。算出的 $$N$$ 与官方公布的一致到小数点后一位。

### 2. 为什么需要 fp32 主参数

bf16 有 8 位指数、7 位尾数，相对精度约 $$2^{-8} \approx 0.4\%$$（来历见[《浮点格式、数值稳定性与混合精度》](/floating-point-formats-and-mixed-precision.html)）。一次更新的大小是学习率乘梯度，通常只有参数值的 $$10^{-4}$$ 到 $$10^{-6}$$。更新比分辨率小得多，直接加在 bf16 参数上会被舍入掉。

下图让一个参数从 1.0 开始，每步加 0.003。0.003 已经比真实更新大几十倍，bf16 仍然一步都不动：

![参数每步加 0.003：直接在 bf16 上加，八步都是 1.0；在 fp32 主参数上加，走到 1.024，cast 成 bf16 后第 2 步起变成 1.0078](/img/in-post/training-state-anatomy-memory-and-mfu-bf16-master-step.svg)

**说明**：

- 第一行：1.0 + 0.003 = 1.003，离 1.0 比离下一个 bf16 数 1.0078 近，写回时又成了 1.0。
- 第二行：fp32 有 24 位有效位，0.003 每步都留得下来。
- 第三行是前向用的 bf16 参数，由主参数 cast 而来。攒够两步，它就从 1.0 变成 1.0078；到第 8 步是 1.0234。

所以更新必须在 fp32 上累加，再 cast 成 bf16 给下一步前向用。Adam 的两个矩也一样：$$v \leftarrow \beta_2 v + (1 - \beta_2) g^2$$ 每步只改动千分之一（$$\beta_2 = 0.999$$），小于 0.4%，也要用 fp32。bf16 与 fp32 的指数位一样多，问题不在能表示多大的数，在累加的精度。

全程用 fp32 训练就不需要主参数，但矩阵乘慢一倍以上，激活也多一倍，大模型预训练已经不这样做。

### 3. 16 字节的推导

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

每一格都是一次乘法：$$2 \times 1{,}048{,}576 = 2.10 \times 10^6$$ 字节，$$4 \times 1{,}048{,}576 = 4.19 \times 10^6$$ 字节。五份加起来是 $$16 \times 2^{20}$$ 字节，正好 16 MiB。前向和反向用的参数只占其中 1/8，优化器状态占 12/16，也就是 75%。把 1,048,576 换成 $$N$$，常驻状态就是 $$2N + 2N + 12N = 16N$$ 字节。

<details markdown="1"><summary>在 CPU 上用一个小模型真跑一步，逐个张量统计字节：与 16N 一致</summary>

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

### 4. 18 字节：fp32 梯度

梯度改用 fp32，每参数就是 $$2 + 4 + 12 = 18$$ 字节。多花这 2 字节，是因为**梯度要累加**：$$m$$ 个 micro-batch 的梯度先加在一起，再在 $$N_d$$ 份数据并行的副本之间求和。每加一次舍入一次，和变大以后，新来的小项会整个被舍掉：

![0.01 反复累加：fp32 buffer 加 1000 次得 10.00；bf16 buffer 加到第 350 次是 4.0，之后不再变化，因为 4.0 处相邻两个 bf16 数相隔 0.0313](/img/in-post/training-state-anatomy-memory-and-mfu-bf16-grad-accumulate.svg)

**说明**：

- 前 300 次 bf16 有误差，但还跟得上：第 100 次是 1.0469，准确值是 1.00。
- 加到 4.0 以后，bf16 相邻两个数相隔 0.0313，0.01 不到一半，加多少次都是 4.0。准确值是 10.00，差了六成。
- 这里把 1000 个相同的数顺序相加，是为了看清原因。真实梯度有正有负，all-reduce 也不是逐个相加，误差没有这么极端。

Megatron 因此在 bf16 训练下**默认**用 fp32 累加和归约梯度。反向算出一层的 bf16 `param.grad`，hook 立刻把它加进常驻的 fp32 `param.main_grad`，随后释放。bf16 梯度只在一层反向的瞬间存在，所以是 2 + 4 + 12，不是 2 + 2 + 4 + 12。这份 fp32 梯度也是 DP 归约的对象，通信字节数随之翻倍。

**bf16 梯度的 16 字节配置仍然可用**，要把两件事分开看：

- **存一个梯度，bf16 够用。** 矩阵乘在 Tensor Core 里按 fp32 累加，写出时只舍入一次，相对误差不超过 0.4%。mini-batch 梯度本身的采样噪声比这大得多。
- **反复累加，误差才会叠起来。** $$m$$ 和 $$N_d$$ 都不大时误差可以接受。Megatron 保留了 `--grad-reduce-in-bf16`，用精度换一半的 DP 通信量。

> [!NOTE] Java 经验参照：累加器要比被加数宽
>
> Java 里把上百万个 `float` 累加进一个 `float` 变量，和累加进一个 `double` 再转回来，结果能差出好几个有效位；写统计代码的惯例因此是"存 `float`、累 `double`"。这里是同一件事：bf16 梯度存得起，但在同一块 buffer 上累加 $$m \times N_d$$ 次就要换宽的累加器。
>
> 不一样的地方是量级与位置。`float` 有 24 位尾数，bf16 只有 8 位，所以这个效应在 bf16 上严重得多；而且 GEMM 本身在 Tensor Core 里已经是 fp32 累加，需要加宽的只有跨 micro-batch 与跨 rank 的那层累加，这才是 Megatron 把 `main_grad` 做成 fp32 而不是把整个前向改成 fp32 的原因。

> [!NOTE] fp16 与 fp32 训练各是多少
> - fp16：参数、梯度、主参数、两个矩与 bf16 一样是 16 字节，另有一个 loss scale 标量和溢出检查。
> - fp32：$$4 + 4 + 8 = 16$$ 字节，没有主参数。字节数和 bf16 相同，但矩阵乘慢一倍以上。

### 5. 优化器状态按卡数切开：6 + 12/d

数据并行时，$$d$$ 张卡各存一份相同的优化器状态。把这 12 字节切成 $$d$$ 份、每张卡只存并只更新自己那一份，每参数就从 18 字节降到 $$6 + 12/d$$。这个做法叫 ZeRO-1，在 Megatron 里叫分布式优化器，[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#二数据并行与-zero切优化器状态梯度参数)讲它要付什么通信。

Megatron 用同一个数估算显存，写在 `megatron/training/theoretical_memory_usage.py` 的 `compute_weight_and_optimizer_memory()` 里：

```python title="theoretical_memory_usage.py：num_bytes_per_parameter"
def num_bytes_per_parameter(data_parallel_size):
    # This estimator assumes bf16 training: bf16 model params, fp32 main gradients,
    # fp32 main params, and fp32 Adam states. See docs/user-guide/features/dist_optimizer.md.
    return 18 if not optimizer.use_distributed_optimizer else 6 + (12 / data_parallel_size)
```

它的文档 `docs/user-guide/features/dist_optimizer.md` 列了三种精度组合，加上本章的 bf16 梯度共四种。哪些字节按 $$d$$ 切，画成条就清楚了：

![四种精度组合下每参数字节的条形图，每格宽度与字节数成正比：bf16 参数 + bf16 梯度 = 2 + 2 + [4 + 4 + 4] = 16 → 4 + 12/d；bf16 参数 + fp32 梯度 = 2 + 4 + [4 + 4 + 4] = 18 → 6 + 12/d；fp16 参数 + fp16 梯度 = 2 + 2 + [4 + 4 + 4 + 4] = 20 → 4 + 16/d；fp32 参数 + fp32 梯度 = 4 + 4 + [4 + 4] = 16 → 8 + 8/d。红色括号内是分布式优化器按 DP 度 d 切分的部分](/img/in-post/training-state-bytes-per-parameter.svg)

fp16 那一行是 20 字节：Megatron 在 fp16 下另存一份 fp32 梯度，和主参数一起放进优化器分片，所以切完是 $$4 + 16/d$$。

### 6. 三档模型的常驻状态

把 $$N$$ 代进去，bf16 + Adam（16 字节）与 Megatron 默认（18 字节）两列：

| 模型 | N | bf16 参数 | bf16 梯度 | fp32 主参数 + Adam | 合计 16N | 合计 18N（fp32 梯度） |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3 8B | 8.03 B | 16.1 GB | 16.1 GB | 96.4 GB | 128.5 GB | 144.5 GB |
| Llama 3 70B | 70.55 B | 141.1 GB | 141.1 GB | 846.6 GB | 1.13 TB | 1.27 TB |
| Llama 3 405B | 405.85 B | 811.7 GB | 811.7 GB | 4.87 TB | 6.49 TB | 7.31 TB |

Table: 三档模型的常驻状态

**结论**：

1. **8B 在一张 80 GB 的卡上也放不下**，常驻状态就有 128 GB，还没算激活。要么切到至少两张卡，要么把优化器状态挪到主机内存（offload）。
2. 70B 的 1.13 TB 是 14 张 H100 的显存总和，即便切得毫无浪费也至少要 15 张卡起步。
3. 405B 的 6.49 TB 就是[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)里 checkpoint 的大小量级——checkpoint 里存参数与优化器状态（bf16 参数其实可以从 fp32 主参数恢复，所以严格说是 $$12N$$ 到 $$14N$$），一次要落盘 5–6 TB。

### 7. 三个框架各存几份

三个框架的差别只有两处：梯度用 bf16 还是 fp32；fp32 主参数是另存一份，还是参数本身就是 fp32。$$N_d$$ 是数据并行的卡数，ZeRO 的 Stage 1、2、3 依次把优化器状态、梯度、参数也按 $$N_d$$ 切开。表里的两种通信：all-gather 是各卡把自己的一片拼成完整的一份，reduce-scatter 是各卡求和后每卡只留一片：

| 框架 | bf16 计算参数 | 梯度 | fp32 主参数 + Adam 矩 | 每参数字节（常驻） |
|---|---|---|---|---|
| Megatron-LM | 模型持有，常驻 | 默认 fp32 `main_grad`（连续 buffer，bf16 grad 逐层累加进去后释放） | 优化器持有；分布式优化器打开时按 DP 切 | 默认：2 + 4 + 12 = 18<br/>分布式优化器：2 + 4 + 12/N_d = 6 + 12/N_d |
| DeepSpeed ZeRO（bf16） | 模型持有，常驻（Stage 3 下分片，用到时 all-gather） | bf16；Stage 2/3 下 reduce-scatter 后只留本卡分片 | 优化器持有 fp32 分区 | 不切：2 + 2 + 12 = 16<br/>Stage 1：2 + 2 + 12/N_d = 4 + 12/N_d<br/>Stage 2：2 + (2 + 12)/N_d<br/>Stage 3：(2 + 2 + 12)/N_d = 16/N_d，外加当前层 all-gather 出的 bf16 参数 |
| torchtitan（FSDP2 默认策略） | 没有常驻的 bf16 副本：FSDP2 前向前 all-gather 出当前层的 bf16 副本，用完即释放 | reduce-scatter 用 fp32，结果是 fp32 分片梯度 | 分片参数本身就是 fp32，不另存主参数；Adam 矩 fp32 | 常驻：(4 + 4 + 8)/N_d = 16/N_d（fp32 分片参数、fp32 分片梯度、m 与 v）<br/>瞬态：当前层 all-gather 出的 bf16 副本 |

Table: 三框架里每种状态存在哪

torchtitan 的分片参数本身就是 fp32，不另存主参数。用到某一层时，它把这一层的参数从各卡收齐（all-gather）成一份 bf16 副本，用完释放。所以那 2 字节只在当前层存在。

三种安排的常驻字节都落在 $$16N$$ 到 $$18N$$，再除以各自的分片度。实现细节见[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)。

## 四、激活的字节账：sbh(34 + 5as/h)

先约定四个符号：$$s$$ 是序列长，$$b$$ 是 micro-batch 的序列数，$$h$$ 是隐藏维，$$a$$ 是注意力头数。一次前向喂进 $$sb$$ 个 token，所以下面都先算**一个 token 在一层里留下多少字节**，再乘 $$sb$$。

### 1. 标准块的 34 从哪来

Korthikanti et al. 2022（*Reducing Activation Recomputation in Large Transformer Models*）给出一个标准 Transformer 层为反向保留的激活：

$$
A_{\text{layer}} = s\,b\,h\left(34 + 5\,\frac{a\,s}{h}\right)
$$

「标准」指：激活用 fp16 / bf16，每个数 2 字节，dropout mask 每个数 1 字节；MLP 是 $$4h$$ 宽的 GELU；K、V 与 Q 同宽（MHA）；带 dropout；不做重计算。34 和 5 是逐个张量加出来的：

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

每一项都是「宽度 × 每个数的字节」。例如第一个线性层的输入是 $$h$$ 个 bf16 数，$$2h$$ 字节；GELU 的输入是 $$4h$$ 个，$$8h$$ 字节。Q/K/V 三个投影读的是同一个输入，只算一份。

$$5as$$ 来自注意力分数矩阵。每个头有一张 $$s \times s$$ 的矩阵，一个 token 分到一行 $$s$$ 个数，$$a$$ 个头就是 $$as$$ 个。softmax 输出 2 字节、mask 1 字节、dropout 输出 2 字节，合计 5。它随 $$s$$ 增长：$$s = 8192$$、$$a = 64$$、$$h = 8192$$ 时 $$5as/h = 320$$，是 34 的十倍。

![一层 Transformer 激活的逐项面积：34sbh 部分（注意力、MLP、LayerNorm 各项）只占小头，5as²b 的注意力分数矩阵占大头并以灰色斜线标出——FlashAttention 不物化它](/img/in-post/training-state-activation-breakdown.svg)

<details markdown="1"><summary>在 CPU 上量一遍：实测是公式的 1.18 倍，差在哪里</summary>

`saved_tensors_hooks` 能记下 PyTorch 为反向保存的每个张量。按论文的结构搭一个 GPT 块（bf16、分数矩阵物化），按来源分组：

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

差的 18% 来自三处：

- **Q/K/V 三个投影各存一份相同的输入**。论文按共享输入计一次，autograd 按节点计三次。
- **dropout mask 在 CPU 上存成 bf16**，每个数 2 字节。CPU 走 `_dropout_impl`，先造一个与输入同 dtype 的 `noise`；CUDA 走融合的 `native_dropout`，存的是 1 字节的 bool，与论文一致。
- **LayerNorm 另存 mean 与 rstd**，每个位置两个数。

另外保存的 1574.9 KB 是权重。参数本来就常驻，不算激活。

</details>

### 2. FlashAttention 之后，5as/h 消失

FlashAttention（Dao et al. 2022）分块计算注意力，不把 $$[s, s]$$ 的分数矩阵写进显存。前向只多留每行 softmax 的归一化常数（logsumexp），一个头一行一个 fp32，可以忽略；反向时重算分数。于是 $$5as/h$$ 整项消失，每层激活是 $$34sbh$$，与 $$s$$ 成正比。

这要满足两个条件：

1. 注意力用 FlashAttention 一类的融合 kernel：PyTorch `scaled_dot_product_attention` 的 flash / memory-efficient 后端，或 Transformer Engine 的 fused attention。手写 `softmax(QKᵀ)V` 时这一项就回来了。
2. 注意力 dropout 为零，或由 kernel 用随机数种子重放，不存 mask。大模型预训练普遍不用注意力 dropout。

代价是反向多算一次 $$QK^T$$：每层每 token $$2sh$$ FLOP，因果 mask 下减半为 $$sh$$，占 70B 模型 FLOP 的 1.2%。Korthikanti 论文的"选择性重计算"省的是同一份显存，但它把整段注意力的前向（$$QK^T$$ 与 $$PV$$）都重跑一遍，因果 mask 下是 $$2sh$$、占 2.4%，是 FlashAttention 的两倍。

本系列后面的激活估算都默认用 FlashAttention。

### 3. Llama 的 SwiGLU 块是多少

Llama 的层与标准块有三处不同，要重新列一遍：

- **没有 dropout**，两个 mask 都不用存。
- **GQA**：8 个 K/V 头，K、V 的总宽度 $$h_{kv}$$ 比 $$h$$ 小，70B 是 $$h/8$$。
- **SwiGLU**：$$\text{down}(\text{SiLU}(\text{gate}(x)) \odot \text{up}(x))$$，中间宽度 $$f$$，70B 是 $$3.5h$$。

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

把两种块逐项对齐，一格是 $$1h$$ 字节：

![一个 token 在一层里留下的激活：标准块 34h，Llama 3 70B 的块 40.5h；橙色每张 TP 卡都要存完整的一份，蓝色能被 TP 切开](/img/in-post/training-state-anatomy-memory-and-mfu-two-blocks.svg)

**说明**：

- 省的有两处：K、V 从 $$4h$$ 降到 $$0.5h$$；注意力和 MLP 各一个 dropout mask 不用存，省 $$2h$$。
- MLP 的中间量更费。GELU 只有两个中间张量要存，$$8h + 8h = 16h$$。SwiGLU 有四个：SiLU 求导要用 gate，逐元素相乘求导要用两个乘数 SiLU(gate) 与 up，down 求权重梯度要用乘积。每个 $$7h$$，共 $$28h$$。
- 合计 $$34 - 3.5 - 2 + 12 = 40.5$$，是标准块的约 1.2 倍。乘上 8192 个 token，每层从 2.28 GB 变成 2.72 GB。

> [!NOTE] 实际实现会偏离 40.5
> - **多一点**：用 `saved_tensors_hooks` 在 CPU 上量一个 $$h_{kv} = h/8$$、$$f = 3.5h$$ 的小块，实测 44.8h。多出的约 4h 来自两个 RMSNorm：归一化之后、乘可学习权重之前的中间量又各存了一份（2h）。
> - **少一点**：融合的 SwiGLU kernel 只存一份 $$2f$$ 宽的输入（gate 与 up 拼在一起，$$4f$$ 字节）和 down 的输入（$$2f$$ 字节），系数降到 33.5。

论文和 Megatron 都用 34，本系列的公式和图也以 $$34sbh$$ 为基准，便于对照；给 Llama 式模型定配置时，激活一项乘 1.2。

### 4. 哪些能被 TP 切

张量并行（TP）把一层的矩阵按列或按行切到 $$t$$ 张卡上，每张卡只算自己那几个头、自己那一段 FFN。上图里：

- **蓝色能切开**：Q、K、V、输出投影的输入按头分，MLP 的中间量按列分，每张卡只有 $$1/t$$。
- **橙色切不开**：norm 的输入、注意力与 MLP 的输入、dropout mask 都是层与层之间那个完整的 $$h$$ 维向量，每张卡要存完整的一份。

标准块是 $$10 + 24$$，Llama 70B 的块是 $$8 + 32.5$$。每卡的系数就是：

| 每卡激活系数 | t = 1 | t = 2 | t = 4 | t = 8 |
|---|---:|---:|---:|---:|
| 标准块，10 + 24/t | 34 | 22 | 16 | 13 |
| Llama 70B 的块，8 + 32.5/t | 40.5 | 24.25 | 16.1 | 12.1 |
| 标准块再加序列并行，34/t | 34 | 17 | 8.5 | 4.25 |

Table: 每张 TP 卡上一层激活的系数（乘 sbh 得字节）

$$t = 8$$ 时，标准块每卡 13 份里有 10 份是切不开的。把这一部分也按序列切开的办法叫序列并行（SP），第三行是切完的结果，做法见[《并行策略全景》的「张量并行与序列并行」](/parallelism-strategies-which-state-to-shard.html#三张量并行与序列并行)。

下图把标准块的 34 标在一层的数据通路上，每个框写的是这个算子为反向保留的张量：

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

### 5. 三档模型的激活与 logits

$$s = 8192$$、$$b = 1$$、bf16、无重计算：

| 模型 | h | a | 标准块每层 34sbh | 分数矩阵每层 5as²b（无 Flash） | Llama 块的系数 | Llama 块每层 | 全部层：标准块 / Llama 块 | 加 logits：标准块 / Llama 块 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 3 8B | 4096 | 32 | 1.14 GB | 10.7 GB | 41 | 1.38 GB | 36.5 / 44.0 GB | 42.8 / 50.3 GB |
| Llama 3 70B | 8192 | 64 | 2.28 GB | 21.5 GB | 40.5 | 2.72 GB | 182.5 / 217.4 GB | 188.8 / 223.7 GB |
| Llama 3 405B | 16384 | 128 | 4.56 GB | 42.9 GB | 38.25 | 5.13 GB | 574.9 / 646.9 GB | 581.3 / 653.2 GB |

Table: 三档模型在 s = 8192、b = 1 下的激活

**logits** 是输出层算出的 $$[s, V]$$ 张量，$$V$$ 是词表大小。bf16 存一份 $$2sV$$，交叉熵通常再留一份 fp32 的 $$4sV$$。$$V = 128256$$ 时一条序列是 6.3 GB，比一层的激活还大。它不随层数增长，但按层切到多卡时，只有拿到最后几层的卡要付，这是那些卡显存偏高的原因之一，也是各框架提供融合交叉熵、分块 logits 的原因。

激活不是小数目。70B 在 $$b = 1$$ 时，激活 182 GB，和它的 bf16 梯度（141 GB）同一量级；8B 的激活（36 GB）是它 bf16 参数（16 GB）的两倍多。它随 micro-batch 线性增长，70B 到 $$b = 4$$ 就是 730 GB。

### 6. Megatron 的两个估算函数

`theoretical_memory_usage.py` 里有两个激活估算函数，每层的系数就是前面推出的两种情形：

| 函数 | 什么时候用 | 每层系数 | 对应本章 |
|---|---|---|---|
| `compute_activation_memory()` | 序列并行 + 选择性重计算 | (18 + 4f/h) ÷ t | f = 4h 时是 34/t |
| `compute_activation_memory_without_sp()` | 没有序列并行，或不是选择性重计算 | 10 + 24/t | 第 4 节的第一行，末尾再乘 1.05 作为杂项余量 |

Table: Megatron Core 0.21.0 的两个激活估算函数

**说明**：

- 两个函数都**不含 $$5as/h$$**，也就是假设分数矩阵不落地。用手写注意力训练时，它们会大幅低估。
- 对 Llama 式模型，$$18 + 4f/h$$ 也偏低。70B 的 $$f = 3.5h$$，它给出 32；它只是把 GELU 那两份中间量按 $$f$$ 缩放，没有数 SwiGLU 多出来的两份，比 40.5 低两成。
- 第一个函数在层之外还加 embedding 的输入与 dropout；流水线并行时乘在途的 micro-batch 数；没有流水线并行时加 logits 的 $$4sbh(1 + V/h)$$。

### 7. 用重计算换掉激活

激活是四种状态里唯一**可以用算力换回来**的：前向不保留，反向时再算一遍。粒度有三种：

1. **全量重计算**：每层只留层输入（$$2sbh$$），反向前把整层再算一遍，代价是多一次前向、约 33% 的额外 FLOP。
2. **选择性重计算**：只重算注意力里 $$QK^T$$、softmax、$$PV$$ 这一段，省掉分数矩阵；FlashAttention 的 kernel 本来就不存分数矩阵，再开它基本省不到显存。
3. **按层重计算**：只对其中若干层做全量重计算（Megatron 的 `recompute_granularity` / `recompute_method` / `recompute_num_layers`，见 `megatron/core/transformer/transformer_config.py` 的 `TransformerConfig`）。

重计算少占的是激活，多花的是算力，第七章会看到它怎样拉开 MFU 与 HFU。选哪种粒度见[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)。

## 五、张量之外的开销：80 GB 里有多少能给张量

前两章的字节数都是**张量**。`nvidia-smi` 看到的占用总比张量的总和大几 GB 到十几 GB，差额来自下面几类东西。

### 1. CUDA context 与库的 workspace

每个进程第一次执行 CUDA 操作时创建 context，里面有加载的 kernel 代码、常量、本地内存栈。只 import 了 PyTorch 的进程约几百 MB；加上 cuBLAS、cuDNN、NCCL、Transformer Engine、FlashAttention 的全部 kernel，可以到 1 GB 量级。CUDA 12.2 起默认 `CUDA_MODULE_LOADING=LAZY`，kernel 首次调用时才加载，这一项会小一些。它不经过 PyTorch 的分配器，在 `torch.cuda.memory_reserved()` 里看不到。

库还要 workspace。PyTorch 2.16.0 给 cuBLAS 的每个 handle、每个 stream 一块，Hopper 与 Blackwell 默认 32 MiB（由 `CUBLAS_WORKSPACE_CONFIG` 覆盖）；cuDNN 和 Transformer Engine 的 FP8 矩阵乘也各有一块。合计通常几百 MB，从 PyTorch 的分配器里分配。

### 2. NCCL 的 buffer

每个 NCCL communicator（一组互相通信的卡）为每个 channel 分配收发 buffer（`NCCL_BUFFSIZE` 默认 4 MiB），以及 [LL / LL128](# "tip: low latency / low latency 128，NCCL 的两种低延迟协议，用 flag 代替内存屏障") 协议的专用 buffer，一个 communicator 几十到几百 MB。训练进程往往同时在好几个组里，每种并行各一个，合计几百 MB 到 2–3 GB。

PyTorch 在一个组第一次通信时才建 communicator，所以**这笔显存在第一个 step 才出现**。它由 `cudaMalloc` 直接分配，也不在 `memory_reserved()` 里。

### 3. Caching allocator：allocated、reserved 与碎片

#### 3.1 三个数各指什么

PyTorch 不为每个张量调用 `cudaMalloc`，那样太慢。它的 caching allocator 向驱动申请大块 **segment**，在里面切出 **block** 分给张量；张量释放时，block 回到缓存池，不还给驱动。于是有三个数：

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

#### 3.2 reserved 比 allocated 多出什么

**一是缓存**。反向释放的激活 block 留在池里，等下一个 step 复用。这是有意的，不是浪费。第一个 step 之后，reserved 基本等于 allocated 的峰值加上碎片。

**二是碎片**。不同大小的张量交替分配、释放，会留下合并不了的空洞，典型的训练进程在 reserved 的 5–15%。设 `PYTORCH_ALLOC_CONF=expandable_segments:True`，segment 可以靠虚拟地址映射按需扩展，把多个物理块拼成一段连续地址，碎片会少很多，长序列、变长 batch 的训练常用它。

> [!NOTE] 一次请求向驱动要多大一块
> 由 `c10/core/AllocatorConfig.h` 里的几个常数决定：
>
> - 所有请求先向上对齐到 512 字节。
> - 不超过 1 MiB 的走小池，小池的 segment 是 2 MiB。
> - 1 MiB 到 10 MiB 之间的，放进 20 MiB 的 segment（`large_segment_size_mb` 可改）。
> - 不小于 10 MiB 的单独占一个 segment，大小向上取整到 2 MiB。
>
> 另两个相关开关是 `garbage_collection_threshold` 与 `max_split_size_mb`。

> [!NOTE] memory_stats 里常看的计数器
> `torch.cuda.memory_stats()` 的键形如 `"{stat}.{pool}.{current|peak|allocated|freed}"`：
>
> - `allocated_bytes`、`reserved_bytes`：上面的两个数，带 `.peak` 的是峰值。
> - `active_bytes`：活着的 block，加上已释放但 stream 事件未完成、暂不能复用的 block。
> - `inactive_split_bytes`：碎片，即切出来的空闲部分，因为相邻 block 在用而合并不了。
> - `requested_bytes`：用户实际请求的字节，与 `allocated_bytes` 之差是对齐的开销。
> - `num_alloc_retries`：`cudaMalloc` 失败后释放缓存重试的次数，不为零说明已在 OOM 边缘。
> - `num_ooms`：真正抛出 OOM 的次数。

### 4. 一张 H100 的预算

80 GB 的 H100，`mem_get_info()` 报告约 79.6 GiB。把上面几项依次扣掉，另留 2–4 GiB 应付峰值抖动：

![从 79.6 GiB 逐项扣到能分给张量的部分：每项取小值剩 72.3 GiB，每项取大值剩 60.9 GiB](/img/in-post/training-state-anatomy-memory-and-mfu-budget-waterfall.svg)

**说明**：

- 每项取小值：$$(79.6 - 0.5 - 1 - 2) \times 0.95 \approx 72$$ GiB。每项取大值：$$(79.6 - 1 - 3 - 4) \times 0.85 \approx 61$$ GiB。换成十进制是 65–78 GB。
- 碎片占的是 reserved 的比例，所以放在最后，按剩余部分的 5% 或 15% 扣。右边扣得最多的就是它。
- 库 workspace 也从 allocator 里分配，算在剩下的这部分里，占 0.2–0.5 GiB。

[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)把这些记成一笔 8 GB 的固定预留，留给张量 72 GB，约 67 GiB，落在这个范围的中间。

### 5. 对账的工具

- **`report_theoretical_memory()`**：Megatron 第一次报告显存时打印理论值，用的就是前两章的公式。
- **`report_memory()`**：紧接着打印 allocated、max allocated、reserved、max reserved 四个实测值；加 `--log-device-memory-used` 再打印驱动看到的占用。
- **`torch.cuda.memory._record_memory_history()`** 加 `memory_snapshot()`：给出每个 block 是哪行代码分配的，用来查碎片与泄漏。Megatron 用 `--record-memory-history` 打开，`--memory-snapshot-path` 指定输出。

理论与实测的差，按本章的几类逐项归因。[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)用这个办法比较三个框架的常驻显存。

### 6. 显存里的对象总表

到这里，占显存的东西都出现过了。它们不是四个张量，而是十几个对象，由不同的代码创建，活不同长的时间：

| 对象 | 谁创建它 | 活在哪一侧 | 活多久 | 哪些卡有 |
|---|---|---|---|---|
| bf16 计算参数 `param.data` | 建模型时由 `nn.Module` 创建；Megatron 把它改指向 `_ParamAndGradBuffer` 的参数 buffer | GPU | 整个训练 | 每卡一份；切开模型时只有自己那一片 |
| fp32 主参数 | 优化器初始化时（Megatron `DistributedOptimizer` 的 `shard_fp32_from_float16_groups`） | GPU；offload 时在主机内存 | 整个训练 | 每卡一份；按 $$N_d$$ 切时只有 $$1/N_d$$ |
| bf16 `param.grad` | autograd 算完该参数的 wgrad 时 | GPU | 一层反向的瞬间——Megatron 的反向 hook 把它加进 `main_grad` 后立刻置 `None` | 每卡各有自己的 |
| fp32 梯度 buffer `param.main_grad` | 包 DDP 时 `_ParamAndGradBuffer` 一次性分配的连续内存，`param.main_grad` 是它的一个视图 | GPU | 整个训练：每 step 清零而不释放 | 每卡一份；DP 归约后各副本一致 |
| Adam 两个矩 `exp_avg`、`exp_avg_sq` | 第一次 `optimizer.step()` 时惰性创建（`torch/optim/adam.py` 的 `_init_group()`） | GPU；offload 时在主机内存 | 整个训练 | 同主参数 |
| Adam 的 `step` 计数器 | 同上 | 主机内存（非 capturable / fused 时故意放 CPU，省 kernel 启动） | 整个训练 | 每卡各有自己的 |
| 激活（autograd 保存的张量） | 前向每个算子保存自己反向要用的输入或输出 | GPU | 从产生到对应层反向结束，最长一个 micro-batch | 每卡各有自己的，内容不同 |
| logits 与交叉熵的 fp32 副本 | 输出层与 loss | GPU | 一个 micro-batch 的前向到反向 | 只有持有输出层的卡 |
| 优化器更新的临时值 | 非融合的 foreach 实现为一组参数分配 | GPU | 一次 `optimizer.step()` 之内 | 每卡各有自己的 |
| CUDA context 与库的 kernel | 进程第一次执行 CUDA 操作时由驱动创建 | GPU，不经过 PyTorch 分配器 | 进程存活期间 | 本进程 |
| NCCL 的收发与协议 buffer | 每个 `ProcessGroup` 第一次通信时惰性建 communicator | GPU，`cudaMalloc` 直接分配 | 该 `ProcessGroup` 存活期间 | 该通信组的成员各有一份 |
| allocator 的缓存块与碎片 | PyTorch caching allocator | GPU | 进程存活期间，`empty_cache()` 才还给驱动 | 每卡各有自己的 |

Table: 本篇涉及的对象：谁创建、活在哪一侧、活多久、哪些卡有

梯度有两个对象：瞬态的 bf16 `param.grad` 与常驻的 fp32 `main_grad`，字节账算的是后者。

## 六、算力账：6N 与注意力项

### 1. 每参数每 token 6 FLOP

一个权重矩阵 $$W$$ 形状 $$[n, k]$$，一个 token 的输入是 $$n$$ 维向量。训练时它参与三次矩阵乘，每次都是 $$nk$$ 次乘加，也就是 $$2nk$$ FLOP，**每个参数 2 FLOP**：

1. **前向**：$$y = xW$$。
2. **反向，对输入求梯度**（dgrad）：$$dX = dY\,W^T$$，传给前一层。
3. **反向，对权重求梯度**（wgrad）：$$dW = x^T dY$$，累加进梯度 buffer。

![6N 的来历：前向一个 GEMM 每参数 2 FLOP；反向 dgrad 与 wgrad 各一个 GEMM 各 2 FLOP；注意力另有 QK^T 与 PV 的 s^2 项](/img/in-post/training-state-flops-per-parameter.svg)

wgrad 要读前向的输入 $$x$$，这就是第四章里每个线性层的输入都要留到反向的原因。三次加起来，每参数每 token **6 FLOP**：

$$
\text{FLOP/token} \approx 6N
$$

两个梯度公式的推导见[《深度学习基础（03）：反向传播》](/backpropagation-by-hand.html)。

这里的 $$N$$ 严格说是**参与矩阵乘的参数** $$N_{\text{GEMM}}$$：

- 输入 embedding 是查表，不算；
- 输出层 $$[h, V]$$ 是一个真正的 GEMM，要算；
- LayerNorm、bias、RMSNorm 的权重参与的是逐元素运算，量级是 $$h$$ 而不是 $$h^2$$，忽略。

对 Llama 3 70B，$$N_{\text{GEMM}} = 68.45\text{B（层）} + 1.05\text{B（输出层）} = 69.5\text{B}$$，与总参数量 $$N = 70.55\text{B}$$ 差 1.5%，所以工程上直接写 $$6N$$，本系列也不再区分。

激活函数、softmax、norm、残差加法、优化器更新都没算，它们与 $$h$$ 成正比，不是 $$h^2$$，$$h$$ 几千时占比不到 1%。重计算也没算：硬件确实执行了，但不是模型需要的，第七章用这个区别定义 MFU 与 HFU。

<details markdown="1"><summary>在 CPU 上数一遍：实测与 6N + 注意力项只差 0.1%</summary>

```text
== flops：小模型 L=2 h=256 f=688 V=1000，s=64 b=2
  实测 FLOP：前向 0.454 GFLOP，反向 0.907 GFLOP，合计 1.361
  6N·tokens（N 全部参数）:          1.508 GFLOP
  6·N_gemm·tokens + 注意力(全 mask)： 1.362 GFLOP
  实测 / 6N = 0.902   实测 / (6N+注意力) = 0.999
```

- 实测 / 6N = 0.90：$$6N$$ 把输入 embedding 也算了进来。这个小模型的 $$V$$ 相对 $$h$$ 很大，embedding 占了参数的 13%；注意力项又补回一部分。
- 换成 $$N_{\text{GEMM}}$$ 并加上注意力项（按全 mask 计），比值是 0.999。

</details>

### 2. 注意力的 s² 项

注意力里还有两次不涉及权重的矩阵乘。前向时，每个头：

- $$QK^T$$ 是 $$[s, d] \times [d, s]$$，$$2s^2d$$ FLOP，$$d$$ 是每个头的维度。
- $$PV$$ 是 $$[s, s] \times [s, d]$$，也是 $$2s^2d$$ FLOP。

$$a$$ 个头合计 $$4s^2h$$，这是一条序列的量。除以 $$s$$ 个 token 是 $$4sh$$；反向各有两次，乘 3 得每层每 token $$12sh$$。因果 mask 下只有下三角有用，FlashAttention 一类实现会跳过上三角的块，减半成 $$6sh$$：

$$
\text{FLOP/token} = 6N + 6\,L\,s\,h \quad (\text{因果 mask；全 mask 是 } 12Lsh)
$$

这一项随序列变长。用 $$N \approx 12Lh^2$$ 估算，它与 $$6N$$ 之比约是 $$\frac{s}{12h}$$：$$h = 8192$$ 时，$$s = 8192$$ 约 8%，$$s = 128K$$ 约 130%。**长上下文训练里，注意力的 FLOP 会超过其余所有矩阵乘之和**，这是[上下文并行](/parallelism-strategies-which-state-to-shard.html#四上下文并行)要解决的问题之一。

> [!NOTE] Megatron 怎样算同一个数
> `megatron/training/training.py` 的 `num_floating_point_operations()` 计算一个 global batch 的 FLOP。每种层的 `estimate_flops()` 只报自己**前向**的 FLOP：
>
> ```python title="MLP 与 SelfAttention 的 estimate_flops（节选）"
> # megatron/core/transformer/mlp.py，MLP.estimate_flops
> projections = 3 if config.gated_linear_unit else 2
> return 2 * projections * total_real_tokens_in_batch * config.hidden_size * config.ffn_hidden_size
>
> # megatron/core/transformer/attention.py，SelfAttention.estimate_flops
> projection_size = config.kv_channels * heads
> flops = (
>     4
>     * total_real_tokens_in_batch
>     * projection_size
>     * (hidden + hidden * config.num_query_groups / heads)
>     + 2 * seqlen_squared_sum_in_batch * projection_size
> )
> ```
>
> `transformer_flops()` 按层数加总，最后统一乘 3（前向一次、反向两次）：
>
> ```python title="transformer_flops：按层数加总，再乘 3（节选）"
> forward += num_dense_layers * estimate(MLP)
> forward += num_standard_attention_layers * estimate(attention_type)
> forward += 2 * total_real_tokens_in_batch * hidden_size * vocab_size  # 输出层，省略了 MTP 项
> return 3 * forward + expanded  # expanded 只有 DSA 的索引器才非零
> ```
>
> 与正文的公式对照：
>
> - 一次乘加已按 2 FLOP 计，$$3 \times 2 = 6$$，就是每参数 6 FLOP。
> - 注意力分数前向是 $$2h\sum_i L_i^2$$，$$L_i$$ 是第 $$i$$ 条序列的长度。两次矩阵乘本来是 4，因果减半成 2；乘 3 后每 token 正是 $$6sh$$。
> - 用 $$\sum_i L_i^2$$ 而不是 $$b s^2$$，是为了一行里拼了多条短序列时，按真实长度计。
> - **不含重计算**，所以日志里的 TFLOP/s/GPU 除以峰值是 MFU，不是 HFU。

### 3. 三档模型的 FLOP/token 与 step 时间下限

$$s = 8192$$，因果注意力：

| 模型 | N | 6N | 6N + 6Lsh（精确） | 一条 8192 序列的 FLOP | 一张 H100 的下限（989 TFLOPS） |
|---|---:|---:|---:|---:|---:|
| Llama 3 8B | 8.03 B | 48 GFLOP | 51 GFLOP | 4.2 × 10¹⁴ | 0.43 s |
| Llama 3 70B | 70.55 B | 423 GFLOP | 449 GFLOP | 3.7 × 10¹⁵ | 3.72 s |
| Llama 3 405B | 405.85 B | 2435 GFLOP | 2524 GFLOP | 2.1 × 10¹⁶ | 20.9 s |

Table: 三档模型的 FLOP/token 与 step 时间下限

「下限」的意思是：每一个 FLOP 都以 989 TFLOPS 执行，没有通信、没有等待、不受显存带宽限制，需要这么久。

把它放大到一个真实的 step：70B、global batch 4M token（$$2^{22} = 4{,}194{,}304$$）、1024 张 H100：

$$
T_{\text{step}} \ge \frac{4.19 \times 10^6 \times 4.49 \times 10^{11}}{1024 \times 9.89 \times 10^{14}} = 1.86\ \text{s}
$$

40% MFU 下是 4.65 s。15T token 的预训练要 $$15 \times 10^{12} / 4.19 \times 10^6 = 3.6 \times 10^6$$ 个 step，每个 4.65 s，1024 卡上约 193 天，8192 卡上约 24 天。在这个尺度上，MFU 每差一个百分点就是几天。

## 七、MFU 与 HFU

### 1. PaLM 的定义

PaLM 论文（Chowdhery et al. 2022，附录 B）定义 **Model FLOPs Utilization（MFU）**：观测到的吞吐，与系统在峰值 FLOPS 下能达到的最大吞吐之比。

$$
\text{MFU} = \frac{\text{tokens/s} \times \text{FLOP/token}_{\text{model}}}{N_{\text{GPU}} \times \text{峰值 FLOPS}}
$$

分子里的 FLOP/token 是上一章的**模型 FLOP**，不含重计算。

同一篇论文还定义了 **Hardware FLOPs Utilization（HFU）**：硬件实际执行的 FLOP（含重计算）与峰值之比。PaLM 选 MFU 作报告口径，因为 HFU 跟实现有关：开了全量重计算，硬件多执行 1/3 的 FLOP，HFU 好看了，训练一个 token 的时间却没有变短。

这个定义有两个约定：

1. "峰值 FLOPS"用**dense** 的标称值（H100 bf16 989 TFLOPS，不是带结构化稀疏的 1979）。
2. 模型 FLOP 是否包含注意力的 $$s^2$$ 项没有统一惯例：PaLM 附录 B 的公式包含它，很多工程报告直接用 $$6N$$。$$s = 8192$$ 时两者差 6%（70B），报告 MFU 时应注明口径。本系列一律用带因果注意力项的精确值，与 Megatron 的 `num_floating_point_operations()` 一致。

### 2. 重计算：HFU 上升，MFU 不变

全量激活重计算让每层的前向执行两次：正常前向 + 反向前的重算。每参数每 token 的硬件 FLOP 从 $$2 + 4 = 6$$ 变成 $$2 + 2 + 4 = 8$$：

$$
\text{HFU}_{\text{full}} = \text{MFU} \times \frac{8}{6} = \frac{4}{3}\,\text{MFU}
$$

选择性重计算只重跑 $$QK^T$$ 与 $$PV$$，每层每 token $$2sh$$（因果），70B 上是模型 FLOP 的 2.4%。FlashAttention 内建的重算只有 $$QK^T$$，是 1.2%。

于是同一个任务打开全量重计算之后，step 变长，tokens/s 下降，MFU **下降**；HFU 的分子乘了 4/3，抵消大部分下降，甚至可能上升。**HFU 上升不等于训练变快**，读任何利用率数字都要先问是哪一个。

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

70B、1024 张 H100、global batch 4M token，实测 step 时间 4.5 s。先算 MFU：

| 量 | 计算 | 结果 |
|---|---|---:|
| tokens/s | 4,194,304 / 4.5 | 932 K token/s |
| 模型 FLOP/token | 第六章精确值 | $$4.49 \times 10^{11}$$ |
| 模型 FLOP/s（全集群） | $$932 \times 10^3 \times 4.49 \times 10^{11}$$ | $$4.19 \times 10^{17}$$ |
| 峰值 FLOP/s（全集群） | $$1024 \times 9.89 \times 10^{14}$$ | $$1.013 \times 10^{18}$$ |
| **MFU** | $$4.19 \times 10^{17} / 1.013 \times 10^{18}$$ | **41.3%** |

Table: 70B / 1024 H100 例子的 MFU 计算

再看三种重计算设置下，同一个 4.5 s 的 HFU：

| 设置 | 每 token 多执行的 FLOP | 占模型 FLOP | HFU |
|---|---|---:|---:|
| FlashAttention 内建重算 | $$Lsh = 80 \times 8192 \times 8192 = 5.4 \times 10^9$$ | 1.2% | 41.8% |
| 选择性重计算 | $$2Lsh = 1.07 \times 10^{10}$$ | 2.4% | 42.3% |
| 全量重计算 | $$\frac{1}{3} \times 4.49 \times 10^{11} = 1.50 \times 10^{11}$$ | 33.3% | 55.1% |

Table: 同一个 4.5 s，三种重计算设置下的 HFU

![MFU 与 HFU 的分子：模型需要的计算（MFU 分子）加选择性重计算的一小块，或全量重计算的一整段（HFU 分子）；同一例子 MFU 41.3%、HFU 42.3%（选择性）或 55.1%（全量）](/img/in-post/training-state-mfu-vs-hfu.svg)

对训练团队有意义的是 41.3%，它直接换算成这 15T token 要跑多少天。55.1% 只说明 GPU 忙不忙，不说明忙得有没有用。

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

由此得到本系列反复使用的标准：**千卡 H100 上，dense 模型做到 40% 以上是好成绩；不到 30% 说明有明确的问题**，例如流水线的空等、没有被计算盖住的通信、重计算过度、等数据、个别卡偏慢。[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)把目标与实测之间的差逐项归因。

Llama 3 的 405B 从 8K 卡到 16K 卡，MFU 从 43% 掉到 41%。论文给的原因是 batch：全局 batch 保持 1600 万 token，DP 组从 64 个变成 128 个，每组分到的序列从 32 条降到 16 条，流水线空等的占比随之上升（[《并行策略全景》的「流水线并行」](/parallelism-strategies-which-state-to-shard.html#五流水线并行)）。

> [!NOTE] 从 Megatron 日志里读 MFU
> 打开 `--log-throughput`，每个日志间隔会打印 `throughput per GPU (TFLOP/s/GPU)`。它是 `num_floating_point_operations()` 除以 step 时间、卡数和 $$10^{12}$$，分子不含重计算，所以除以峰值就是 MFU：430 TFLOP/s/GPU 在 H100 上是 43%。
>
> `Job throughput` 与 `Cumulative throughput` 是整个任务启动以来的累计吞吐，把 checkpoint、重启、故障的时间都摊了进去，[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)会用到。

### 5. 把公式写成代码，与正文对数

本篇的公式写成程序叫 `train-ledger`，不依赖 torch。核心是两个函数。第一个是激活，对应第四章的两种块：

```python title="ledger/memory.py：标准块与 Llama 块的一层激活（字节，bf16）"
def activation_bytes_per_layer(model, micro_batch=1, flash=True):
    s, b, h, a = model.seq_len, micro_batch, model.hidden, model.heads
    total = 34.0 * s * b * h                 # ① 标准块
    if not flash:
        total += 5.0 * a * s * s * b         # ② 分数矩阵，FlashAttention 不存
    return total

def llama_activation_bytes_per_layer(model, micro_batch=1):
    h, f = model.hidden, model.ffn_hidden
    return model.seq_len * micro_batch * (12.0 * h + 4.0 * model.kv_dim + 8.0 * f)   # ③ Llama 块
```

第二个是每 token 的 FLOP，对应第六章：

```python title="ledger/flops.py：每 token 的 FLOP"
def flops_per_token(model, causal=True):
    gemm_params = model.non_embedding_params + model.hidden * model.vocab   # ④ 不含输入 embedding，含输出层
    attn = 12.0 * model.layers * model.seq_len * model.hidden               # ⑤ QK^T 与 PV，前向加反向
    return 6.0 * gemm_params + (attn / 2 if causal else attn)
```

用它们算三档模型：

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

本章的例子：

```text title="cli.py 算 70B、1024 卡、4.5 s/step"
$ python cli.py --model 70b --tokens 4194304 --gpus 1024 --step-time 4.5
  4 Mi tokens/step on 1024 GPUs: >= 1.86 s at 100%, 4.65 s at 40% MFU
  observed 4.5 s/step = 932 K tokens/s -> MFU 41.3%  HFU(selective) 42.3%  HFU(full) 55.1%
```

| 输出项 | 70B 的值 | 正文出处 |
|---|---:|---|
| `resident` | 1.13 TB | 第三章第 6 节，16N 列 |
| `activation/layer` flash | 2.28 GB | 第四章第 5 节，标准块每层 |
| `materialised scores` | 23.76 GB | 第四章第 5 节，2.28 + 21.5 |
| `Llama block/layer` | 2.72 GB | 第四章第 5 节，Llama 块每层 |
| `FLOPs/token` | 449 GFLOP | 第六章第 3 节 |
| 一条序列、一张 H100 的下限 | 3.72 s | 第六章第 3 节 |
| 4 Mi token、1024 卡的下限 | 1.86 s | 第六章第 3 节 |
| MFU 与两种 HFU | 41.3%、42.3%、55.1% | 本章第 3 节 |

Table: cli.py 的 70B 输出与正文的对账

这个账本算的是「整个模型放在一张无限大的卡上」。[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)给它加上并行维度，回答 1.13 TB 怎么切、每个 step 要搬多少字节。

## 八、本文小结

### 1. 要点回顾

![两本账：左边字节账（状态 + 激活 + 开销 ≤ 每卡可用显存 61–72 GiB，8B 的 16N = 128.5 GB 单卡放不下）；右边 FLOP 账（tokens/step × FLOP/token ÷ 卡数 × 峰值 = step 下限，70B 4M token 1024 卡下限 1.86 s，实测 4.5 s 即 MFU 41.3%）](/img/in-post/training-state-two-ledgers.svg)

1. **四种状态**：参数、梯度、优化器状态跟参数量 $$N$$ 成正比；激活跟每次前向的 token 数成正比。激活的峰值在前向末，梯度的峰值在反向末。
2. **常驻字节**：bf16 + Adam 每参数 16 字节（2 + 2 + 12）；Megatron 默认用 fp32 累加梯度，18 字节；优化器状态按 $$d$$ 张卡切开后是 $$6 + 12/d$$。fp32 主参数不能省，bf16 存不下每步的小更新。
3. **激活字节**：标准块每层 $$34sbh$$，其中 10 份 TP 切不开；Llama 70B 的块是 40.5，约 1.2 倍。分数矩阵的 $$5as/h$$ 靠 FlashAttention 去掉。
4. **每卡可用**：80 GB 的卡扣掉 context、NCCL、碎片和安全边际，能给张量的约 61–72 GiB。
5. **FLOP 与下限**：每 token $$6N + 6Lsh$$。70B、$$s = 8192$$ 是 449 GFLOP；4M token、1024 张 H100，一个 step 最快 1.86 s。
6. **MFU 与 HFU**：MFU 不含重计算，能换算成训练天数；HFU 含重计算，只说明 GPU 忙不忙。千卡 H100 上 40% 以上的 MFU 是好成绩。

### 2. 符号与公式速查

**符号**（全系列通用）

| 符号 | 含义 |
|---|---|
| N | 参数量（个数，不是字节数） |
| s · b · h · a · L | 序列长 · micro-batch 的序列数 · 隐藏维 · 注意力头数 · 层数 |
| h_kv · f · V | K/V 总维度 · FFN 中间维 · 词表大小 |
| N_d · N_t · N_p · N_c · N_e | 数据 / 张量 / 流水线 / 上下文 / 专家并行度，本篇全部为 1 |
| m · B | 每个 DP 副本每 step 的 micro-batch 数 · global batch（token），B = s·b·m·N_d |
| δ · M | 一次 checkpoint 的开销时间 · 集群的平均故障间隔 MTBF |

Table: 符号速查

**公式**

| 项 | 公式 |
|---|---|
| 常驻状态（字节） | 16N；fp32 梯度 18N；优化器状态按 N_d 切：(6 + 12/N_d)N |
| 激活 / 层 / micro-batch（字节） | 标准块 sbh(34 + 5as/h)，FlashAttention 下 34sbh<br/>Llama 块 sb(12h + 4h_kv + 8f)<br/>TP：10 + 24/N_t；TP + SP：34/N_t |
| logits（字节） | s·b·V·(2 + 4) |
| FLOP / token | 6N + 6Lsh（因果；全 mask 为 12Lsh） |
| step 下限 | B × FLOP/token ÷ (卡数 × 峰值) |
| MFU | tokens/s × FLOP/token ÷ (卡数 × 峰值) |
| HFU | MFU × 倍数<br/>全量重计算 4/3<br/>选择性 1 + 2Lsh ÷ FLOP/token |

Table: 公式速查

三档模型的数字见[第三章第 6 节](#6-三档模型的常驻状态)（常驻状态）、[第四章第 5 节](#5-三档模型的激活与-logits)（激活）和[第六章第 3 节](#3-三档模型的-floptoken-与-step-时间下限)（FLOP 与下限）。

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

Table: 本篇涉及的源码位置

### 4. 配套代码

[`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training) 里，`01_state_toys.py` 是本篇在 CPU 上的四个小实验（`bytes`、`activations`、`flops`、`timeline`），`train-ledger/` 是第七章第 5 节的账本。都不需要 GPU；文中的 H100 数字是按公式算的账。

## 九、自测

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

   分别是当前张量占用、caching allocator 从驱动拿到的总量（含缓存与碎片）、进程占用（再含 CUDA context、NCCL buffer、cuBLAS workspace）；从 79.6 GiB 里扣 context 0.5–1、NCCL 1–3、安全边际 2–4，再扣 5–15% 的碎片，剩约 61–72 GiB。

   </details>

6. Llama 3 70B 的块里，SwiGLU 要为反向存哪四个张量？只按 GELU 的两份估，会低估多少？

   <details markdown="1"><summary>答案</summary>

   gate、SiLU(gate)、up、二者的乘积，每个 $$3.5h$$ 宽、$$7h$$ 字节，共 $$28h$$。按两份估是 $$14h$$，少 $$14h$$，占整层 $$40.5h$$ 的约 35%。

   </details>

[^q0]: bf16 混合精度 + Adam 每参数 16 字节（bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + 两个矩 8），70B 是 **1.13 TB**——一张 80 GB 的卡连 1/14 都放不下，至少 15 张卡的显存只放状态；Megatron 默认 fp32 累加梯度是 18 字节，分布式优化器下每卡 $$6 + 12/N_d$$。而 80 GB 里真正能给张量的只有 61–72 GiB（CUDA context、NCCL、workspace、碎片各扣一块）。详见[第二章](#二四种状态与它们在一个-step-内的生命周期)、[第三章](#三混合精度的字节账16-与-18)、[第五章](#五张量之外的开销80-gb-里有多少能给张量)。
[^q1]: $$sbh(34 + 5as/h)$$ 字节：$$s = 8192$$、$$b = 1$$、$$h = 8192$$ 时 70B 每层 **2.28 GB**（用 FlashAttention 不物化 $$5as/h$$ 的分数矩阵；不用则乘 10 倍），80 层就是 182 GB，还有 logits 一条序列 6.3 GB；换成 Llama 自己的 SwiGLU + GQA 层，系数从 34 变成 40.5，每层 2.72 GB——激活比状态更需要切开或重算。详见[第四章](#四激活的字节账sbh34--5ash)。
[^q2]: 每参数每 token 6 FLOP（前向 2、dgrad 2、wgrad 2）加注意力分数每层 $$6sh$$（因果减半），70B、$$s = 8192$$ 是 **449 GFLOP / token**；一条 8192 的序列在一张 H100 上下限 3.72 s，4M token / step、1024 卡下限 1.86 s。MFU = 观测 token/s × 模型 FLOP/token ÷（卡数 × 峰值），不含重计算；千卡 dense 拿到 40% 以上就是好成绩。详见[第六章](#六算力账6n-与注意力项)、[第七章](#七mfu-与-hfu)。
