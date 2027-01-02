---
layout: post
series: large-scale-training
title: "大规模训练工程（07）：千卡配置与调优（上）——70B 放进 1024 张 H100，并行度怎样一步步算出来"
subtitle: "Configuring a Thousand-GPU Job (I): Deriving Parallelism, Micro-batch and Recompute for 70B on 1024 H100s"
tags: [Megatron, torchtitan, Distributed Training, MFU, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-06-19
---

> **更新 @2027-01-02**：版本为 Megatron Core 0.21.0、torchtitan v0.5.0、DeepSpeed 0.20.4、PyTorch 2.16.0。与本篇有关的变化：torchtitan 的重计算改成按 region 点名，默认几乎不重算矩阵乘法，并能把选中的激活搬到 CPU；H100 上的 Float8 训练已从 torchtitan 移除。第二章新增一节，讲换到 GB200 / GB300 NVL72 时 TP、EP、PP、DP 各怎么变。

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)算出了一个训练任务的字节账和 FLOP 账，[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)讲了每种并行切哪种状态、通信多少，[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)把这些做法对到了 Megatron、DeepSpeed、torchtitan 的代码上。本篇和下篇把它们用到一个具体任务上：一个 70B 的 dense 模型，1024 张 H100。

配置一个千卡任务没法靠试。TP、PP、DP、CP 四个并行度，加上 micro-batch 和重计算，组合有几十种；每试一种都要启动 1024 张卡跑上几十分钟。所以配置是**算出来**的：先用显存账排除放不下的组合，再用通信量和气泡排除明显亏的，剩下两三个候选。上篇做这套推导，到「预期 MFU 42%」为止；[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)把它跑起来，看实测为什么只有 32%。

本篇要回答的核心问题是：

> **一个 70B dense 模型，1024 张 H100（128 节点 × 8 卡），序列长 8192，每 step 4M token。TP、PP、DP、CP 各取多少？[^q0] micro-batch 取多大？[^q1] 要不要重计算？[^q2] 这组配置预期跑到多少 MFU？[^q3]**

本篇的数字分两类：

- **硬件数字**取公开标称值：H100 SXM bf16 dense 989 TFLOPS、HBM 80 GB、NVLink 单向 450 GB/s、每张 GPU 一块 400 Gb/s 网卡即单向 50 GB/s。
- **显存与时间**是按公式算出的账本数字，不是实测。字节一律用十进制（1 GB = 10⁹ 字节）。

## 一、总览

配置一个千卡任务分五步。上篇讲前两步：从规格算出一组配置，并给出它应该跑到多少 MFU；后三步在下篇。

![千卡配置与调优的全过程：① 规格（Llama 3 70B、1024 张 H100、s = 8192、每 step 4M token）→ ② 算配置（TP、PP、DP、CP，micro-batch，要不要重计算，预期 MFU 42%）→ ③ 跑基准（100 个稳态 step、一份 profiler trace，实测 MFU 32%）→ ④ 拆差距（七项损失各多少、折成 MFU 点）→ ⑤ 处置（重叠、融合、编译，隔离慢卡，8 卡验证再外推）。前两步是本篇，后三步是下篇；两条回边：结构或 batch 不对时回去改并行度，改了开关后重跑基准](/img/in-post/thousand-gpu-configuration-deriving-parallelism-overview.svg)

两篇按**任务跑起来没有**来分：上篇只用公开规格和公式，一张卡都不用；下篇要有跑出来的 trace 才能往下做。

| 篇 | 哪几步 | 回答什么 |
|---|---|---|
| 上篇（本篇） | ① 规格<br/>② 算配置 | TP、PP、DP、CP 各取多少，micro-batch 取多大，要不要重计算<br/>这组配置应该跑到多少 MFU |
| [下篇](/thousand-gpu-tuning-finding-lost-mfu.html) | ③ 跑基准<br/>④ 拆差距<br/>⑤ 处置 | 实测比预期低，差距落在哪几项<br/>先修哪一项，怎样修<br/>怎样先在 8 卡上验证 |

Table: 上、下两篇各回答什么

### 1. 本篇的主线

「算配置」这一步内部也有先后：先定下不能动的边界，再在边界里依次定并行度、micro-batch、重计算，最后用定好的配置算出预期 MFU。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从规格定出三个硬约束，依次定并行度、micro-batch、重计算，最后算出预期 MFU
flowchart TB
    C2["<b>输入与三个硬约束（第二章）</b><br/>• Llama 3 70B、1024 张 H100、s = 8192<br/>• 理论下限 1.86 s/step，每层激活 342 MB<br/>• 每卡 80 GB、TP 只走 NVLink、global batch 给定"]
    C3["<b>定并行度（第三章）</b><br/>• TP 8：NVLink 域就这么大<br/>• PP 4、交错 v = 4：在途 95 层<br/>• DP 32 用 ZeRO-1，不用 FSDP<br/>• CP 1：序列不够长"]
    C4["<b>定 micro-batch（第四章）</b><br/>• b = 1，梯度累积 m = 16<br/>• b = 2 时显存超线、气泡翻倍"]
    C5["<b>放不下时：重计算与 offload（第五章）</b><br/>• 全量、选择性、按层三种代价<br/>• 差一点放不下用按层重计算<br/>• offload 在 PCIe 上只能搬一部分"]
    C6["<b>预期 MFU：七项各留多少（第六章）</b><br/>• 七项相加 3.84 s，MFU 约 48%<br/>• 另留余量 0.59 s，目标 42%"]
    C2 -->|"边界定了，枚举并行度"| C3
    C3 -->|"d 定了，m = B / (d × b)"| C4
    C4 -->|"b 再大就放不下"| C5
    C5 -->|"重计算省了显存，回去重选 b"| C4
    C4 -->|"b = 1 放得下，配置定了"| C6
    classDef in fill:#e8f5e9,stroke:#2e7d32;
    classDef act fill:#e8f2ff,stroke:#3d6fb4;
    classDef out fill:#fff7e0,stroke:#c8a038;
    class C2 in;
    class C3,C4,C5 act;
    class C6 out;
```

**说明**：

- **输入与三个硬约束**：模型、集群、batch 这几个数决定了后面每一步能选什么（[第二章](#二输入与三个硬约束)）。
- **定并行度**：顺序是 TP → PP → DP → CP，每一步的上限由上一步的结果决定（[第三章](#三定并行度tp--pp--dp--cp)）。
- **定 micro-batch**：global batch 是给定的，能选的只是它怎么切（[第四章](#四定-micro-batch)）。
- **重计算与 offload**：用算力或 PCIe 带宽换显存，只在放不下时用（[第五章](#五放不下时重计算与-offload)）。
- **预期 MFU**：给七项损失各定一个正常范围，加起来就是预期的 step 时间（[第六章](#六预期-mfu七项各留多少)）；下篇拿实测与它对照。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 全过程与本篇的主线 |
| 二 | 输入与三个硬约束 | 模型与集群<br/>三个与配置无关的数<br/>显存、链路、global batch 三条约束<br/>NVL72 上 TP 的上限 |
| 三 | 定并行度 | TP 为什么取 8<br/>PP 取几<br/>交错之后在途激活多少<br/>DP 用 ZeRO-1 还是 FSDP<br/>什么时候要 CP<br/>候选 A 与 B 的对照 |
| 四 | 定 micro-batch | b 小的代价<br/>b 大的代价<br/>三个框架里怎么设 |
| 五 | 放不下时：重计算与 offload | 三种重计算的代价<br/>按层重计算：b = 2 时省多少<br/>Megatron 与 torchtitan 怎么配<br/>激活 offload |
| 六 | 预期 MFU：七项各留多少 | 七项损失<br/>七项的预算<br/>余量与目标 42% |
| 七 | 本文小结 | 要点<br/>配套代码 |
| 八 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、输入与三个硬约束

### 1. 模型与集群

模型取 Llama 3 70B 的结构：

| 符号 | 含义 | 取值 |
|---|---|---|
| $$L$$ | 层数 | 80 |
| $$h$$ | 隐藏维 | 8192 |
| $$a$$ | 注意力头数 | 64（8 个 KV 头） |
| — | FFN 中间维 | 28672（SwiGLU） |
| $$V$$ | 词表大小 | 128256 |
| $$N$$ | 参数量 | 70.55B；其中输入 embedding 1.05B，参与矩阵乘法的 69.5B |
| $$s$$ | 序列长 | 8192 |
| $$B$$ | global batch，每 step 的序列数 | 512 条，即 4Mi = 4,194,304 个 token |

Table: 模型与 batch 的规格

集群是 128 个节点 × 8 张 H100 SXM。节点内 8 张卡经 NVSwitch 两两直连，每张卡有一块 400 Gb/s 网卡连到节点外。

后面还会用到几个配置符号：张量并行度 $$t$$、流水线并行度 $$p$$、数据并行度 $$d$$、上下文并行度 $$c$$，四者之积等于卡数；micro-batch $$b$$ 是一次前向喂进去的序列数；$$m$$ 是每个 step 每条流水线上的 micro-batch 个数。

### 2. 三个与配置无关的数

不管怎么配，下面三个数都不变：

1. **静态状态 1.27 TB**。bf16 混合精度加 Adam，每个参数存 bf16 参数 2 字节、fp32 主参数 4 字节、Adam 两个矩各 4 字节；梯度按 Megatron 的默认用 fp32 累积，再加 4 字节，合计 18 字节（逐项推导见[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)）。$$70.55\text{B} \times 18 \approx 1.27\text{ TB}$$，平均到 1024 张卡只有 1.24 GB。只要切得够细，静态状态放得下；怎么切决定的是通信量。
2. **理论下限 1.86 s/step**。每个 token 的前向加反向是 $$6N$$ FLOP 加因果注意力的 $$6Lhs$$：

   $$
   6 \times 69.5\text{B} + 6 \times 80 \times 8192 \times 8192 \approx 4.17 \times 10^{11} + 0.32 \times 10^{11} = 4.49 \times 10^{11}
   $$

   每 step 乘 4.19M 个 token 是 $$1.88 \times 10^{18}$$ FLOP，分到 1024 张卡、按 989 TFLOPS 算是 **1.86 s**。MFU 就是这 1.86 s 除以实测的 step 时间：MFU 42% 对应 4.43 s/step、约 95 万 token/s。
3. **每层激活 342 MB**。一层要为反向保存的激活，按 Korthikanti et al. 2022 是每个 micro-batch $$34sbh$$ 字节。开张量并行加序列并行后除以 $$t$$；FlashAttention 不存 $$s \times s$$ 的分数矩阵，公式里的那一项可以去掉。$$t = 8$$、$$b = 1$$ 时是 $$34 \times 8192 \times 8192 / 8 \approx 285\text{ MB}$$。34 是标准层的系数，Llama 的 SwiGLU 层要多存几份中间量，系数约 40.5，是 34 的 1.2 倍，所以本篇的激活一律再乘 1.2：**每层每 micro-batch 约 342 MB**。

### 3. 约束一：每卡显存不超过 80 GB

每张卡要装下三样东西：

$$
\text{静态状态} + \text{在途激活} + 8\text{ GB 开销} \le 80\text{ GB}
$$

- **静态状态**：这张卡分到的参数、梯度、优化器状态，取决于 TP、PP 把参数切成几份，以及 DP 把优化器状态再切成几份。
- **在途激活**：已经做完前向、还没做反向的那些层的激活。它取决于流水线调度，第三章第 3 节专门算。
- **8 GB 开销**：最后一个 stage 的 logits（$$s \times V \times 6 / t \approx 0.8\text{ GB}$$，bf16 一份、fp32 一份）、CUDA context、各个通信组的 NCCL buffer、分配器碎片，约占 80 GB 的一成。

这是唯一一条放不下就跑不起来的约束。

### 4. 约束二：TP 的通信只能走 NVLink

一张卡对外有两条路：节点内的 NVLink，单向 450 GB/s；节点外的网卡，单向 50 GB/s，差了 9 倍。

张量并行（TP）每层都要通信，而且通信夹在两次矩阵乘法之间，后一次要等它的结果。开序列并行（SP）后，一层的前向有 2 次 all-gather、2 次 reduce-scatter，反向再来 4 次，每次每卡收发 $$\frac{t-1}{t} \cdot sbh \cdot 2$$ 字节。$$t = 8$$、$$b = 1$$ 时：

$$
8 \times \frac{7}{8} \times 8192 \times 8192 \times 2 \approx 0.94\text{ GB}
$$

一层一个 micro-batch 要搬 0.94 GB。同样这一层的计算，按 989 TFLOPS 算约 5.8 ms，按实际能跑到的六成多约 9 ms（第六章第 2 节）。0.94 GB 走 NVLink 要 2.1 ms，可以和计算重叠；走网卡要 19 ms，比计算还长一倍。所以 **TP 组不能跨出 NVLink 域**。8 卡的 H100 机器上，一个域就是一个节点，$$t \le 8$$。

其余三种并行的通信量都小得多，可以走网卡：

| 并行方式 | 每 step 每卡的通信量 | 链路 |
|---|---|---|
| TP + SP | 每层每 micro-batch $$8 \times \frac{t-1}{t} \times sbh \times 2$$ 字节 | NVLink |
| PP | 每个 stage 边界每 micro-batch 前向、反向各一次 $$sbh \times 2 / t$$ 字节 | 网卡；量小，怕延迟 |
| DP + ZeRO-1 | 梯度 reduce-scatter 一次（fp32，4 字节）+ 参数 all-gather 一次（bf16，2 字节），合计约 $$6 N_{local}$$ 字节 | 网卡；可与反向和下一次前向重叠 |
| DP + FSDP | 默认每个 micro-batch 都要 all-gather 两次参数、reduce-scatter 一次梯度 | 网卡（第三章第 4 节） |

Table: 四种并行每 step 每卡的通信量（$$N_{local}$$ 是 TP、PP 切过之后这张卡持有的参数个数；推导见《并行策略全景》）

通信时间超了不会跑不起来，只会变慢，所以除了 TP 这一条，其余通信量是用来比较候选的指标，不是约束。

### 5. NVL72 上，TP 组可以跨主机，但不必开得更大

上一节的限制是 NVLink 域，不是主机。GB200 NVL72 把这两者分开了：一个机柜 18 个计算托盘，每个托盘是一台主机、4 张卡，72 张卡全在一个 NVLink 域里，每卡单向 900 GB/s（硬件见[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html#2-nvswitchany-to-any-全带宽)）。

![8 卡 H100 机器与 NVL72 机柜上的 TP 组和专家并行组。左边两个节点各 8 张卡，一个 TP8 组占满一个节点，走 NVLink 搬 0.94 GB 要 2.1 ms，TP16 要跨节点走网卡，约 20 ms。右边一个机柜 18 个托盘、每个 4 张卡，TP8 占两个托盘，跨主机仍走 NVLink，要 1.0 ms；64 张卡的专家并行组占 16 个托盘，也在域内；出机柜才走网卡](/img/in-post/thousand-gpu-configuration-deriving-parallelism-nvlink-domain.svg)

**说明**：

- **TP8 跨了两台主机，通信照样快**。同样搬 0.94 GB，H100 的 NVLink 要 2.1 ms，NVL72 要 1.0 ms；走网卡要 19 ms。
- **出了机柜还是网卡**。72 卡以外，差距从 9 倍变成 18 倍，TP 组更不能跨机柜。

域大了，$$t$$ 是不是该跟着开大？通信量几乎不变，每张卡的计算却按 $$t$$ 缩短，通信占的比例每翻一倍 $$t$$ 就接近翻倍：

| $$t$$ | 每层每 micro-batch 的通信量 | 走 900 GB/s 的 NVLink | 每层计算（沿用上节 9 ms 的口径） | 通信 ÷ 计算 |
|---:|---:|---:|---:|---:|
| 8 | 0.94 GB | 1.0 ms | 9 ms | 12% |
| 16 | 1.01 GB | 1.1 ms | 4.5 ms | 25% |
| 32 | 1.04 GB | 1.2 ms | 2.3 ms | 51% |

Table: NVL72 上把 TP 开大，通信占比的变化（计算仍按 H100 算；Blackwell 算得更快，占比还要更高）

所以 NVL72 放宽的是 TP 的上限，不是推荐值。NVIDIA 公开的 Llama 3.1 405B 配方里，1024 张 H100 用 TP 8，256 张 GB200 或 GB300 只用 TP 2 到 4。单卡显存大了，不用靠 TP 把模型切那么细，是其中一个原因。

四种并行在 NVL72 上的变化：

| 并行方式 | 8 卡 H100 机器 | NVL72 |
|---|---|---|
| TP | 上限 8，一个节点 | 上限放宽到一个机柜；显存放得下就取小 |
| 专家并行（EP） | 超过 8 就跨节点，all-to-all 走网卡 | 受益最大：64 卡一组仍在域内，DeepSeek-V3 的公开配方取 32 到 64 |
| PP | 走网卡，量小 | 同一机柜内的相邻 stage 走 NVLink，跨机柜的走网卡 |
| DP | 走网卡，靠重叠藏起来 | 跨机柜的部分不变 |

Table: NVLink 域从 8 卡变成 72 卡，四种并行各有什么变化

表里的公开配方见 Megatron Bridge 的[性能汇总](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/docs/performance-summary.md)和[历史版本](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/docs/performance-summary-archive.md)。本篇后面仍按 8 卡一台的 H100 算。

### 6. 约束三：global batch 是给定的

每 step 的 512 条序列由训练配方决定，它影响收敛，不是性能参数。配置能决定的只是它怎么切：

$$
B = d \times b \times m
$$

![global batch 的积木：一格是一个 micro-batch（b 条序列、8192 个 token），m 格叠成一个 DP 副本的一步，d 列拼成 global batch；候选 A 是 d = 32、b = 1、m = 16](/img/in-post/thousand-gpu-configuration-deriving-parallelism-batch-blocks.svg)

**说明**：

- **$$d$$ 个 DP 副本**：每个副本是一整条流水线，各自处理 $$B/d$$ 条序列。
- **每个副本分 $$m$$ 次喂进去**：一次 $$b$$ 条。$$m$$ 次的梯度加在一起，再做一次优化器更新，所以 $$m$$ 也叫梯度累积步数。
- **开流水线时，$$m$$ 同时是流水线的 micro-batch 个数**：流水线靠这 $$m$$ 个 micro-batch 把各个 stage 填满。

卡数变了，只能动 $$d$$ 和 $$m$$，不能动 $$B$$。

> [!NOTE] 梯度累积为什么等价于一次大 batch
>
> 前提是每个 micro-batch 的 loss 要除以累积步数，否则梯度是均值的 $$m$$ 倍。配套代码里的 `07_config_toys.py accum` 在 CPU 上把一次 $$b = 16$$ 的前向反向，与 16 次 $$b = 1$$ 的累积比了一遍：
>
> ```text
> 一次 b=16 大 batch 的 loss = 1.018233
> micro-batch × 16 累积：每步 loss/16 累加梯度，再一次 opt.step()
> 两种走法参数最大误差 = 7.45e-09（只有浮点累加顺序的差别）
> 注意：不除 16 的话梯度是均值的 16 倍——累积里 loss 必须按步数平均
> ```

## 三、定并行度：TP → PP → DP → CP

四个并行度按固定顺序定，因为每一步能选的范围由上一步决定：

![四步定并行度的判据：TP 的上限是 NVLink 域的卡数并开 SP；PP 要放下参数份额与在途激活，优先用交错调度压气泡；DP 用满剩下的卡，看每卡每 step 的 token 数决定用 ZeRO-1 还是 FSDP；CP 只在序列长到一层放不下时启用；之后定 micro-batch 与重计算、用账本筛出两三个候选，最后跑基准、拆七项损失](/img/in-post/thousand-gpu-configuration-deriving-parallelism-decision-flow.svg)

**说明**：

- **TP 先定**：它的上限来自硬件（NVLink 域），与模型无关。
- **PP 再定**：TP 定了，每卡还剩多少参数才知道；PP 把它再切 $$p$$ 份。
- **DP 用满剩下的卡**：$$d = 1024 / (t \cdot p \cdot c)$$。
- **CP 最后看**：它只在序列很长时需要，用掉的卡从 $$d$$ 里扣。

### 1. TP 为什么取 8

H100 机器上的上限是 8（第二章第 4 节）。剩下的问题是取 8 还是更小的 4。

TP 从 8 降到 4，每张卡的静态状态和每层激活都翻倍：一层一个 micro-batch 的激活从 342 MB 涨到 684 MB。PP 救不了激活：流水线把层分给更多 stage，每个 stage 却要同时存更多 micro-batch，在途的总层数不降（第 3 节）。代进显存公式：

| 配置 | 静态 | 在途激活 | 合计（含 8 GB） |
|---|---|---|---|
| TP4 / PP4 / DP64，交错 $$v = 4$$ | 27.3 GB | 95 层 × 684 MB = 65.0 GB | 100 GB ✗ |
| TP4 / PP8 / DP32，交错 $$v = 2$$ | 14.1 GB | 115 层 × 684 MB = 78.7 GB | 101 GB ✗ |
| TP4 / PP16 / DP16，不交错 | 7.4 GB | 80 层 × 684 MB = 54.8 GB | 70.2 GB ✓ |

Table: TP 取 4 时的三种 PP（b = 1，不重计算）

唯一放得下的是 PP16。每个 stage 只有 5 层，没法再分成多个交错的 chunk；$$m = 512 / 16 = 32$$，气泡率 $$\frac{p-1}{m} = 15/32 \approx 47\%$$，几乎一半时间在等。所以 **$$t = 8$$**。

TP 一定要配序列并行（SP）。不开 SP，TP 的通信是 all-reduce，层边界的激活每张卡存一整份；开了 SP，all-reduce 拆成 all-gather 加 reduce-scatter，通信量不变，层边界的激活也按 $$t$$ 切开，第二章的 285 MB 就是按开了 SP 算的。

| 框架 | TP 与 SP 的写法 |
|---|---|
| Megatron Core 0.21.0 | `--tensor-model-parallel-size 8 --sequence-parallel` |
| torchtitan v0.5.0 | `ParallelismConfig.tensor_parallel_degree = 8`，`enable_sequence_parallel` 默认已开 |

Table: TP 与 SP 在两个框架里的写法

### 2. PP 取几

$$t = 8$$ 之后，每张卡还持有 $$N/8 = 8.8\text{B}$$ 个参数。流水线并行（PP）把 80 层按顺序切成 $$p$$ 段，每段放一组卡上，每张卡的参数再除以 $$p$$。

以候选 A（$$p = 4$$）为例，一张卡持有 $$70.55\text{B} / 32 = 2.2\text{B}$$ 个参数，逐项算静态状态：

| 项 | 算式 | 结果 |
|---|---|---|
| bf16 参数 | 2.2B × 2 字节 | 4.4 GB |
| fp32 梯度 | 2.2B × 4 字节 | 8.8 GB |
| 优化器状态（ZeRO-1 再切 $$d = 32$$ 份） | 2.2B × 12 字节 ÷ 32 | 0.8 GB |
| 合计 |  | 14.1 GB |

Table: 候选 A 一张卡的静态状态

同样的算法，$$p = 2$$（候选 B）是 27.3 GB，$$p = 1$$（候选 C）是 53.7 GB。

$$p$$ 越大，静态状态越小，代价是**气泡**：流水线刚开始时后面的 stage 在等第一个 micro-batch 传过来，结束时前面的 stage 已经没有活干。按 1F1B 调度，空着的时间占比是

$$
\text{气泡率} = \frac{p-1}{m}
$$

候选 A 的 $$d = 1024/32 = 32$$，$$m = 512 / 32 = 16$$，气泡率 $$3/16 = 18.8\%$$；候选 B 的 $$m = 8$$，气泡率 $$1/8 = 12.5\%$$，都太高。

**交错调度**（interleaved 1F1B）把每张卡的层再分成 $$v$$ 个不相邻的 chunk。候选 A 取 $$v = 4$$，stage 0 持有层 1–5、21–25、41–45、61–65，一个 micro-batch 要在 4 个 stage 之间绕 4 圈。每一圈只走 5 层，后面的 stage 等得更短，气泡率除以 $$v$$：

$$
\frac{p-1}{m \cdot v} = \frac{3}{16 \times 4} = 4.7\%
$$

候选 B 每 chunk 10 层，气泡率降到 $$1/32 = 3.1\%$$。压气泡先用交错，而不是加大 $$m$$：$$m$$ 由 $$B$$、$$d$$、$$b$$ 决定，要加大它只能减小 $$b$$ 或 $$d$$。交错的代价是在途激活变多，这是下一节的内容。

| 框架 | PP 与交错调度的写法 |
|---|---|
| Megatron Core 0.21.0 | `--pipeline-model-parallel-size 4 --num-virtual-stages-per-pipeline-rank 4`；调度在 `schedules.py` 的 `forward_backward_pipelining_with_interleaving()` |
| torchtitan v0.5.0 | `pipeline_parallel_degree = 4`，`pipeline_parallel_schedule = "Interleaved1F1B"`；调度是 PyTorch `torch/distributed/pipelining/schedules.py` 的 `ScheduleInterleaved1F1B` |

Table: PP 与交错调度在两个框架里的写法

PP 的通信只有层边界的激活和它的梯度：每个 micro-batch、每个 chunk 边界前向反向各一次 $$sbh \times 2 / t = 16.8\text{ MB}$$。候选 A 每 step 是 $$16 \times 2 \times 16.8\text{ MB} \times 4 \approx 2.1\text{ GB}$$，候选 B 是 1.1 GB，比 DP 的通信小一个量级。

### 3. 交错之后在途激活多少

**在途激活**是一张卡此刻存着的、前向做完还没做反向的激活。流水线里第一个 stage 存得最多：它最早开始前向，要等最后一个 stage 做完才轮到反向。

不交错时，1F1B 让第一个 stage 先做 $$p - 1$$ 个 micro-batch 的前向（warmup），再做一个前向，然后开始前向、反向交替。手上最多存 $$p$$ 个 micro-batch，每个存本 stage 的 $$L/p$$ 层，合计 $$p \times L/p = L = 80$$ 层，与 $$p$$ 无关。

交错之后存得更多。Megatron 的 `get_pp_rank_microbatches()`（`megatron/core/pipeline_parallel/schedules.py`）给第一个 stage 安排的 warmup 是

$$
(p-1) \times 2 + (v-1) \times p
$$

个 chunk 的前向，稳态再做一个前向才开始第一个反向。每个 chunk 是 $$L/(pv)$$ 层：

![候选 A 的 stage 0 在第一个反向开始时存着哪些激活。上：不交错（v = 1），warmup 3 个 micro-batch 加 1 个，4 个 × 20 层 = 80 层，27.4 GB。下：交错（v = 4），warmup 共 (v − 1) · p + (p − 1) · 2 = 18 个 chunk 前向：micro-batch 0–3 依次过 chunk 0、1、2、3，再送 micro-batch 4、5 过 chunk 0；稳态再做 micro-batch 6 的 chunk 0，共 19 个 chunk × 5 层 = 95 层，32.5 GB](/img/in-post/thousand-gpu-configuration-deriving-parallelism-inflight-chunks.svg)

| 候选 | $$p$$、$$v$$ | warmup + 1 | 每 chunk 层数 | 在途层数 | 在途激活（× 342 MB） |
|---|---|---|---|---|---|
| A | 4、4 | $$3 \times 2 + 3 \times 4 + 1 = 19$$ | 5 | 95 | 32.5 GB |
| B | 2、4 | $$1 \times 2 + 3 \times 2 + 1 = 9$$ | 10 | 90 | 30.8 GB |
| C | 1、— | 一次只有一个 micro-batch | 80 | 80 | 27.4 GB |

Table: 三个候选第一个 stage 的在途激活（b = 1，不重计算）

Megatron 自己估算激活时乘的系数 $$1 + \frac{p-1}{pv}$$（`megatron/training/theoretical_memory_usage.py`）给出同样的数：候选 A 是 $$80 \times (1 + 3/16) = 95$$ 层，候选 B 是 $$80 \times (1 + 1/8) = 90$$ 层。

把静态状态、在途激活、8 GB 开销摞起来，就是一张卡的显存：

![一张卡的显存条（GB，十进制）。候选 A（TP8/PP4/DP32）：bf16 参数 4.4、fp32 梯度 8.8、优化器分片 0.8、在途激活 32.5、开销 8，合计 54.6 GB，放得下。候选 B（TP8/PP2/DP64）：8.8、17.6、0.8、30.8、8，合计 66.1 GB，放得下。候选 C（TP8/PP1/DP128）：17.6、35.3、0.8、27.4、8，合计 89.1 GB，超出 80 GB](/img/in-post/thousand-gpu-configuration-deriving-parallelism-memory-bars.svg)

**说明**：

- **候选 C 不重计算放不下**：参数没被 PP 切，静态状态就占了 53.7 GB。
- **候选 A、B 都放得下，不需要重计算**：这是本篇第一个结论。
- **PP 不减少激活**：从 C 到 A，每卡的层数从 80 降到 20，在途激活反而从 27.4 GB 涨到 32.5 GB。PP 省的是静态状态；能减少激活的是 micro-batch、SP、CP 和重计算。

### 4. DP 用 ZeRO-1 还是 FSDP

PP 定了，DP 用满剩下的卡：候选 A 的 $$d = 1024/(8 \times 4) = 32$$，候选 B 是 64。三个维度在 128 个节点上的排布是：

![候选 A 的 rank 排布：横向 32 列是 DP 组号 dp = 0…31，纵向 4 行是流水线 stage pp = 0…3（rank 0–255、256–511、512–767、768–1023）；一格是一个 TP 组，即一个节点内的 8 张卡](/img/in-post/thousand-gpu-configuration-deriving-parallelism-candidate-a-rank-layout.svg)

**说明**：

- **一格是一个 TP 组**：节点内 8 张卡，TP 通信走 NVSwitch。
- **一列是一条流水线**：节点 k、32+k、64+k、96+k 各放一个 stage，p2p 走网卡。
- **一行同号 GPU 是一个 DP 组**：一行 32 个节点的第 i 张卡，共 8 × 4 = 32 个 DP 组同时在跑，每块网卡被自己那一组占用。
- **排布顺序**：Megatron `initialize_model_parallel()` 默认 `order="tp-cp-ep-dp-pp"`，TP 变化最快、PP 最慢；torchtitan 的 DeviceMesh 维度顺序 `pp, dp, cp, tp` 结果相同。

**ZeRO-1**（Megatron 的分布式优化器 `--use-distributed-optimizer`）只切优化器状态。每个 step 最后一个 micro-batch 的反向里，梯度 reduce-scatter 一次；优化器更新完，bf16 参数 all-gather 一次。候选 A 每卡持有 2.2B 个参数，梯度按默认的 fp32 归约：

$$
2.2\text{B} \times (4 + 2) \approx 13.2\text{ GB}, \quad 13.2 / 50 \approx 0.26\text{ s}
$$

候选 B 每卡参数多一倍，是 26.5 GB、0.53 s。两段都能和计算重叠，怎样重叠见[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html#1-dp梯度-reduce-scatter-与反向重叠)。加 `--grad-reduce-in-bf16` 后梯度在 bf16 里累积和归约，降到 8.8 GB / 0.18 s 和 17.6 GB / 0.35 s，梯度 buffer 也减半，代价是 $$m$$ 个 micro-batch 的梯度在 bf16 里累加，精度变差。

另一种做法是不用 PP，DP 这一维用 **FSDP**（ZeRO-3，参数也切）：TP8 + FSDP128。静态状态按每参数 16 字节（torchtitan 的写法）全部切开，每卡只有 $$70.55\text{B} \times 16 / 1024 \approx 1.1\text{ GB}$$，没有气泡；$$m = 512/128 = 4$$，一次只有一个 micro-batch 在途，激活 27.4 GB。

代价在通信。每卡持有 TP 份额 $$8.82\text{B}$$ 个参数，all-gather 一遍是 bf16 的 17.65 GB，reduce-scatter 一遍按 torchtitan 默认的 fp32 归约（`PrecisionConfig.reduce_dtype="float32"`）是 35.3 GB。一个 step 做几遍，取决于梯度累积期间参数和梯度留不留在卡上，torchtitan 有三档设置（次数的推导见[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)）：

| 档 | 设置 | 每 step 次数 | 网卡通信 / 卡 | 按 50 GB/s | 每卡显存 |
|---|---|---|---|---|---|
| ① 默认 | `fsdp_defer_gradient_reduction=False` | AG 2m = 8<br/>RS m = 4 | 4 × (17.65 + 17.65 + 35.3) ≈ 282 GB | 5.6 s | 1.1 + 27.4 + 8 ≈ 37 GB |
| ② 推迟归约 | `fsdp_defer_gradient_reduction=True` | AG m + 1 = 5<br/>RS 1 | 5 × 17.65 + 35.3 ≈ 124 GB | 2.5 s | 再加常驻的未分片 fp32 梯度 35.3 GB，≈ 72 GB |
| ③ 再加前向后不释放参数 | 再加 `fsdp_reshard_after_forward="never"` | AG 1<br/>RS 1 | 17.65 + 35.3 ≈ 53 GB | 1.1 s | 再加常驻的完整 bf16 参数 17.65 GB，≈ 89 GB ✗ |
| ③ 且按 bf16 归约 | 再加 `reduce_dtype="bfloat16"` | AG 1<br/>RS 1 | 17.65 + 17.65 ≈ 35 GB | 0.7 s | 未分片梯度减半，≈ 72 GB |

Table: TP8 + FSDP128 每 step 每卡的通信与显存（m = 4）

**说明**：

- **① 的次数**：每个 micro-batch 前向前取一遍参数、前向后释放，反向前再取一遍，反向后归约梯度并释放。
- **② 的次数**：`torchtitan/training_engine.py` 的 `_forward_backward_body()` 只在最后一个累积步打开梯度同步和反向后释放。前 3 个累积步的反向之后，梯度留在未分片的 fp32 buffer 里累加，参数也不释放；但前向之后仍然释放，每次反向前要再取一遍，共 $$1 + 4 = 5$$ 次。
- **③ 的次数**：前向后也不释放，第一次取来的完整参数一直留到最后一个反向结束。

三档没有一档比 ZeRO-1 划算：

1. **① 压不住**：5.6 s 比约 3 s 的实际计算还长，怎么重叠都要多出 2 s 以上。
2. **② 盖不全**：2.5 s 大半能藏进计算，但最后一个反向要盖住 0.7 s 的 fp32 reduce-scatter，显存也到了 72 GB。
3. **③ 放不下或贴线**：通信降到 0.7–1.1 s，可以藏住，代价是 89 GB 放不下，或者改 bf16 归约后 72 GB 贴着 80 GB 线。即使取 ③，35–53 GB 的通信量仍多于候选 A 的 13.2 GB 和候选 B 的 26.5 GB，换来的只是省掉 0.14 s 左右的气泡。

根本原因是**每卡每 step 只有 4096 个 token**（4M ÷ 1024）。参数切分的通信量按参数算，不随 token 数摊薄；PP 先把每卡参数再除以 $$p$$，ZeRO-1 每 step 只搬一遍参数和梯度。所以每卡 token 少时选 **PP + ZeRO-1**。

> [!NOTE] Llama 3 405B 怎么配
>
> Llama 3 论文里 8K 序列那一档在 16384 张卡上用 TP8 / CP1 / PP16 / DP128。它也是先用 PP16 把每卡参数降到 TP 份额的 1/16，DP 这一维才用 FSDP，并且前向后不重新分片参数，对应上表的 ③。HSDP 把 all-gather 限制在节点内也能省一部分网卡通信，但节点内的 8 张卡已经被 TP 占了。

### 5. 什么时候要 CP

上下文并行（CP）把一条序列切到 $$c$$ 张卡上，每张卡只存 $$s/c$$ 个 token 的激活。$$s = 8192$$ 时用不着：开了 SP 和 FlashAttention，一层的激活是 342 MB，注意力的 FLOP 只占 7%。

序列拉长到 32K，两个数都变了：

- **激活**：一层涨到 $$342\text{ MB} \times 4 \approx 1.37\text{ GB}$$，候选 A 在途 95 层就是 130 GB，放不下。
- **注意力的比重**：注意力 FLOP 随 $$s$$ 线性涨，占每 token FLOP 的比例从 7% 升到 $$\frac{6 \times 80 \times 8192 \times 32768}{4.17 \times 10^{11} + 1.29 \times 10^{11}} \approx 23.6\%$$。

这时才需要 CP（Megatron `--context-parallel-size`，torchtitan `context_parallel_degree`）。CP 的卡从 $$d$$ 里扣；Megatron 在卡之间传 K/V，torchtitan 可以在 K/V all-gather 与 Ulysses 的 all-to-all 之间选。本篇 $$c = 1$$。

### 6. 候选 A 与 B 的对照

![70B 放进 1024 张 H100 的四步：① TP = 8，层内切权重、锁节点内 NVLink，静态 14.1 GB；② PP = 4，80 层分 4 段、交错 v = 4，激活 32.5 GB；③ DP = 32，补满 1024、ZeRO-1 通信可盖；④ CP = 1，余量留在这里。得到候选 A：8·4·32·1、v4、m16、预期 MFU 41–43%。候选 B（TP8/PP2/DP64）也放得下：每卡多 13 GB 静态、DP 通信翻倍、气泡略低](/img/in-post/thousand-gpu-configuration-deriving-parallelism-four-steps.svg)

| 项目 | 候选 A | 候选 B | 备注 |
|---|---|---|---|
| TP / PP / DP / CP | 8 / 4 / 32 / 1 | 8 / 2 / 64 / 1 | $$t \cdot p \cdot d = 1024$$ |
| 交错 $$v$$ | 4（每 chunk 5 层） | 4（每 chunk 10 层） |  |
| micro-batch $$b$$ | 1 | 1 | 第四章 |
| 梯度累积 $$m$$ | 16 | 8 | $$m = B/(d \cdot b)$$ |
| 气泡率 | 4.7% | 3.1% | $$(p-1)/(m v)$$ |
| 每卡静态状态 | 14.1 GB | 27.3 GB | ZeRO-1，fp32 梯度 |
| 每卡在途激活 | 32.5 GB | 30.8 GB | 95 层、90 层 × 342 MB |
| 每卡总显存 | 54.6 GB | 66.1 GB | 含 8 GB 开销 |
| DP 通信 / step / 卡 | 13.2 GB → 0.26 s | 26.5 GB → 0.53 s | 网卡 50 GB/s，可重叠 |
| TP 通信 / step / 卡 | 0.94 GB × 20 层 × 16 = 300 GB | 0.94 GB × 40 层 × 8 = 300 GB | NVLink 450 GB/s → 0.67 s，要与 GEMM 重叠 |
| PP 通信 / step / 卡 | 2.1 GB | 1.1 GB | 量小，怕延迟 |
| 理论计算时间 | 1.86 s | 1.86 s | 与配置无关 |

Table: 候选 A 与候选 B 的推导表

B 比 A 每卡多 13 GB 静态状态（在途激活少 1.7 GB，总计多约 11.5 GB），DP 通信翻倍，气泡略低。两者都是合理的起点。后文以 **A** 为主线：它的显存余量还够以后加 CP 或拉长序列，不用重新设计。

> [!NOTE] 枚举一遍：39 组里哪些放得下
>
> 这套过滤可以在 CPU 上枚举：TP 取 {1, 2, 4, 8}，PP 取能整除 80 的值，CP 取 {1, 2}，DP 补满 1024；$$v$$ 取不超过 4、能整除每 stage 层数的最大值，在途层数按第 3 节的规则数；显存按同一个公式算。下面是配套代码 `07_config_toys.py config` 的输出：
>
> ```text
> 70B / 1024 H100，L=80，b=1，过滤口径：static + 在途激活（不重计算，×1.2）+ 8 GB 开销 < 80 GB
>  tp  pp   dp  cp  v    m layers | static GB  act GB total GB
>   8  16    4   2  1  128     80 |       4.1    13.7     25.8
>   8   8    8   2  2   64    115 |       7.4    19.7     35.1
>   8   4   16   2  4   32     95 |      14.1    16.3     38.3
>   8  16    8   1  1   64     80 |       4.1    27.4     39.5
>   4  16    8   2  1   64     80 |       7.4    27.4     42.8
>   8   2   32   2  4   16     90 |      27.3    15.4     50.7
>   8   4   32   1  4   16     95 |      14.1    32.5     54.6  <- 候选 A
>   8   8   16   1  2   32    115 |       7.4    39.4     54.8
>   4   8   16   2  2   32    115 |      14.1    39.4     61.4
>   8   2   64   1  4    8     90 |      27.3    30.8     66.1  <- 候选 B
>   4   4   32   2  4   16     95 |      27.3    32.5     67.8
>   4  16   16   1  1   32     80 |       7.4    54.8     70.2
>   8   1   64   2  1    8     80 |      53.7    13.7     75.4
>   2  16   16   2  1   32     80 |      14.1    54.8     76.8
>
> 通过过滤 14/39 组；TP8/PP1/DP128（候选 C）89.1 GB 越界
> b=2 时候选 A：m=8，在途 95 层，总计 87.1 GB
> b=2 时候选 B：m=4，在途 90 层，总计 96.9 GB
> ```
>
> 表按总显存从小到大排，只过滤不打分。排在 A 前面的六组，要么开了 CP = 2（$$s = 8192$$ 用不着），要么是 PP16 不交错（气泡 $$15/64 \approx 23\%$$）。TP = 4 或 2 的组合都要 CP = 2 或 PP16 才放得下，对应第 1 节的结论。

## 四、定 micro-batch

并行度定了，$$d = 32$$，每条流水线每 step 处理 16 条序列。剩下的选择是 $$b$$：一次喂 $$b$$ 条，喂 $$m = 16/b$$ 次。

### 1. b 小的代价：kernel 短

$$b = 1$$ 时矩阵乘法并不小。开了 SP，每张卡只存 $$s \cdot b / t = 1024$$ 个 token 的激活，但进线性层之前先 all-gather 回整条序列，所以矩阵乘法的 M 维是 $$s \cdot b = 8192$$；FFN 的权重每卡是 $$8192 \times 3584$$（28672 / 8）。这个形状 H100 跑得满。

$$b$$ 小的代价在 kernel 的个数和长短：

- **一个 micro-batch 的 kernel 个数与 $$b$$ 无关**：每层每个 micro-batch 都要发同样那几十个 kernel。
- **一个 step 的 kernel 个数与 $$m$$ 成正比**：$$b$$ 减半，$$m$$ 翻倍，kernel 个数翻倍，每个 kernel 的时长减半。

kernel 越短越多，norm、RoPE 这些小 kernel 和 CPU 发射 kernel 的开销占比就越高。这两项在预算里分别是「kernel 效率」和「CPU 发射」（第六章）。

### 2. b 大的代价：激活与气泡

$$b$$ 大有两个代价：

1. **激活与 $$b$$ 成正比**：在途层数由调度决定，不随 $$b$$ 变；每层的激活随 $$b$$ 翻倍。
2. **气泡随 $$b$$ 变大**：$$m = 16/b$$ 变小，气泡率 $$\frac{p-1}{m v}$$ 变大。

把 $$b$$ 从 1 拨到 4：

| $$b$$ | GEMM 的 M 维 | A：$$m$$ | A：气泡 v=1 → v=4 | A：每卡显存 | B：$$m$$ | B：气泡 v=1 → v=4 | B：每卡显存 |
|---|---|---|---|---|---|---|---|
| 1 | 8192 | 16 | 18.8% → 4.7% | 54.6 GB | 8 | 12.5% → 3.1% | 66.1 GB |
| 2 | 16384 | 8 | 37.5% → 9.4% | 87.1 GB ✗ | 4 | 25% → 6.3% | 96.9 GB ✗ |
| 4 | 32768 | 4 | 75% → 18.8% | ~131 GB ✗ | 2 | 50% → 12.5% | ~145 GB ✗ |

Table: micro-batch 大小对气泡与显存的影响

**说明**：

- **$$b = 2$$**：$$m$$ 减半，第一个 stage 在途的 chunk 数仍是 19（A）和 9（B），每层激活翻倍到 684 MB，A 的在途激活 65 GB。
- **$$b = 4$$**：$$m$$ 小到 warmup 排不满，在途的都是 80 层，每层 1.37 GB。

![micro-batch b 的两头约束（候选 A）：b = 1 可行；b = 2 时 m 从 16 降到 8、气泡 9.4%、每卡约 87 GB 放不下，要按层重计算；b = 4 时气泡 18.8%、约 131 GB，不可行。左边 b 太小：kernel 短、CPU 发射占比高；右边 b 太大：显存、气泡涨。不重计算只能 b = 1；要拉长 kernel 只能减小 p 或不用 PP](/img/in-post/thousand-gpu-configuration-deriving-parallelism-microbatch-bounds.svg)

所以这组规格下不重计算只能取 **$$b = 1$$**，$$m = 16$$。想把 kernel 拉长，要么配按层重计算取 $$b = 2$$（第五章第 2 节），要么减小 $$p$$（候选 B），要么不用 PP（FSDP，通信见第三章第 4 节）。三条约束在这里互相牵制。

### 3. 三个框架里怎么设

| 框架 | 写法 | $$m$$ 怎么来 |
|---|---|---|
| Megatron Core 0.21.0 | `--micro-batch-size 1 --global-batch-size 512` | `megatron/core/num_microbatches_calculator.py` 的 `get_num_microbatches()` 算出 $$B/(d \cdot b)$$ |
| DeepSpeed 0.20.4 | `train_micro_batch_size_per_gpu` / `gradient_accumulation_steps` | 直接写 |
| torchtitan v0.5.0 | 按 token 数设：`TrainingConfig.num_tokens_per_microbatch_per_dp_rank` / `num_tokens_per_train_step`；PP 的 micro-batch 个数是 `num_pp_microbatches` | 梯度累积步数是 `num_tokens_per_train_step // (num_tokens_per_microbatch_per_dp_rank × num_pp_microbatches × dp)`，每个累积步里再走 `num_pp_microbatches` 个流水 micro-batch，两者之积是本篇的 $$m$$；除不尽时直接报错 |

Table: micro-batch 与梯度累积在三个框架里的写法

> [!NOTE] 序列打包：b = 1 也能装多个文档
>
> 一条 8192 token 的「序列」可以由多个短文档拼成，注意力用文档边界做 mask。$$b = 1$$ 不变，padding 浪费的 token 却没了。Megatron 的 packed sequence 要求 `--micro-batch-size 1`（`arguments.py` 里有对应断言）。打包怎么做见[《训练数据管线》](/training-data-pipeline-sample-to-token.html)。

> [!NOTE] batch 渐增期不要做基准
>
> 训练配方常要求前期用小 global batch。Megatron 的 `--rampup-batch-size <start> <increment> <samples>`（`megatron/training/config/training_config.py` 的 `rampup_batch_size`，已标记 deprecated 并指向 `step_batch_size_schedule`）让 $$B$$ 按样本数线性增长，$$m$$ 随之变化。渐增期的 $$m$$ 小、气泡率高，MFU 曲线前段偏低是正常的。

## 五、放不下时：重计算与 offload

候选 A 在 $$b = 1$$ 时放得下，不需要本章。本章回答：如果想取 $$b = 2$$，或者换一个更大的模型、更长的序列，差的那几 GB 怎么省。

### 1. 三种重计算的代价

**激活重计算**是前向时不存某些激活，反向需要时再把那段前向重算一遍，用算力换显存。按「重算哪一段」分三种：

| 策略 | 存什么 | 每层激活（候选 A） | 多算多少 |
|---|---|---|---|
| 不重计算 | 全部 | 285 MB | 0 |
| 全量（full） | 每层只存输入 $$sbh \cdot 2/t$$ | 16.8 MB，省约 94% | 反向前重做整层前向：+33% FLOP |
| 选择性（selective） | 存矩阵乘法的输入输出，重算注意力核心（QKᵀ、softmax、PV） | 用 FlashAttention 时几乎不省 | +2.4% FLOP（$$s = 8192$$，因果 mask） |
| 按层（每个 chunk 重算前 N 层） | 这 N 层只存输入，其余全存 | 按比例 | 按比例：每卡 20 层里重算 4 层是 +6.7% |

Table: 三种重计算策略与代价（每层激活按标准层的 285 MB，未乘 1.2）

![三种重计算的激活显存与额外计算（候选 A，每层 285 MB）：不重计算 285 MB、+0%；选择性约 285 MB（不省）、+2.4%；按层 4/20 平均每层约 231 MB、+6.7%；全量 16.8 MB、+33%。下方是 toy 实测：选择性存 72.4% 激活、+4.8% FLOP，全量存 10.3%、+33.3% FLOP](/img/in-post/thousand-gpu-configuration-deriving-parallelism-recompute-bars.svg)

**说明**：

- **全量**：多一次前向。前向占 $$2N$$、反向 $$4N$$，多一次前向就是 $$2/6 = 33\%$$。MFU 不计重算的 FLOP，所以这 33% 全部变成损失。
- **选择性在 FlashAttention 下几乎不省**：它原本要省的是注意力的 $$s \times s$$ 分数矩阵，这正是激活里最大的一项。FlashAttention 本来就不存它，反向时在 kernel 里重算，收益已经被 kernel 拿走了。Megatron 的 `recompute_modules` 默认仍是 `["core_attn"]`，开着它在 TE fused attention 下只是多花 2.4% 的算力，开之前要用 `torch.cuda.memory_stats()` 确认真的省了显存。
- **按层**：可以按层数线性调，显存差一点时最经济，下一节算一个例子。

> [!NOTE] toy：三种策略在一个朴素注意力块上的实测
>
> `07_config_toys.py recompute` 用一个标准 Transformer 块：朴素注意力（分数矩阵物化、不带 mask）、4h GELU MLP，$$s = h = 512$$。激活字节用 `saved_tensors_hooks` 量（同一份存储只计一次），FLOP 用 `FlopCounterMode` 量。两种重计算各跑两遍：整段重放对应 Megatron 的 checkpoint，early stop 是 PyTorch 非重入 checkpoint 的默认行为：
>
> ```text
>      none: 反向期保存的激活  116.0 MiB（100.0%），FLOP  45.10 G（100.0%）
> selective: 反向期保存的激活   84.0 MiB（ 72.4%），FLOP  47.24 G（104.8%）  整段重放
> selective: 反向期保存的激活   84.0 MiB（ 72.4%），FLOP  46.17 G（102.4%）  early stop
>      full: 反向期保存的激活   12.0 MiB（ 10.3%），FLOP  60.13 G（133.3%）  整段重放
>      full: 反向期保存的激活   12.0 MiB（ 10.3%），FLOP  55.83 G（123.8%）  early stop
> ```
>
> - **选择性省的是分数矩阵**：朴素注意力存了 softmax 输出 $$[b, a, s, s]$$，选择性省掉它，激活降到 72.4%。70B 配置用 FlashAttention，本来就不存它。
> - **选择性多算 4.8%**：注意力两个矩阵乘法的前向是每 token $$4sh$$，整层前向加反向是 $$72h^2 + 12sh$$，$$s = h$$ 时比值 $$4/84 \approx 4.8\%$$；70B 用因果 mask、$$s = h$$，减半为 2.4%。
> - **全量多算 33.3%**，与上表一致。early stop 只多算 23.8%：反向需要的张量一凑齐就停，块末尾的 PV 与 fc2 不再重算。

### 2. 按层重计算：b = 2 时省多少

候选 A 取 $$b = 2$$，每卡 87.1 GB，超了约 7 GB。Megatron 的 `recompute_method="block"` 在每个 chunk 里只重算前 `recompute_num_layers` 层。取 1，逐步算：

1. **重算哪些层**：每卡 4 个 chunk，每个 chunk 重算 1 层，即每卡 20 层里重算 4 层。
2. **在途的哪些层只存输入**：在途 19 个 chunk，每个 chunk 的第一层只存输入，共 19 层。
3. **每层省多少**：$$b = 2$$ 时一层激活 $$570\text{ MB} \times 1.2 \approx 684\text{ MB}$$，只存输入是 $$2 \times 16.8 \approx 34\text{ MB}$$，省 650 MB。
4. **合计**：$$19 \times 650\text{ MB} \approx 12.4\text{ GB}$$，每卡降到 $$87.1 - 12.4 \approx 74.7\text{ GB}$$，放得下。
5. **代价**：多算 $$4/20 \times 33\% \approx 6.7\%$$ 的 FLOP，是全量重计算的五分之一。

换来的是 $$m$$ 从 16 降到 8，kernel 长一倍；气泡也从 4.7% 翻到 9.4%。值不值，要在下篇的基准里比 step 时间。

### 3. Megatron 与 torchtitan 怎么配

| 框架 | 重计算的写法 |
|---|---|
| Megatron Core 0.21.0 | `TransformerConfig` 的 `recompute_granularity`（`selective` / `full`）、`recompute_method`（`uniform` / `block`）、`recompute_num_layers`、`recompute_modules` |
| DeepSpeed 0.20.4 | 配置里的 `activation_checkpointing` 段（`partition_activations`、`cpu_checkpointing`），实现在 `deepspeed/runtime/activation_checkpointing/checkpointing.py` |
| torchtitan v0.5.0 | `activation_remat`：`None` / `DefaultActivationRematConfig` / `FullActivationRematConfig` / 自己点名 region（`torchtitan/distributed/activation_remat.py`） |

Table: 重计算在三个框架里的写法

Megatron 按模块和层数选，torchtitan 按 **region** 选：模型代码给一段有意义的计算起名字，例如 `attention.wo.linear` 是一次矩阵乘法，`attention.wo.tp_reduce` 是紧跟着的那次 reduce-scatter，配置按名字说这段保存还是重算。下图是一个 Llama block 的前向在四种写法下的去处：

![一个 Llama block 前向的 14 步在四种策略下的去处：不重计算时全部存 GPU；默认策略重算两个 norm、RoPE 与 SwiGLU 激活，其余存 GPU；offload 示例把 block 输入与 attention 的各 region 搬到 CPU；全量策略只存 block 输入](/img/in-post/thousand-gpu-configuration-deriving-parallelism-remat-regions.svg)

| 写法 | 存什么 | 重算什么 |
|---|---|---|
| `activation_remat=None` | autograd 需要的全部 | 无 |
| `DefaultActivationRematConfig()` | 所有 region | region 之外的 norm、RoPE、激活函数；MoE 的专家 `w13` 投影 |
| `FullActivationRematConfig()` | 每个 block 的输入 | 整个 block，包括矩阵乘法与 TP 通信 |
| `ActivationRematConfig(save_regions=[…], recompute_regions=[…])` | 点名的 region | 其余 |

Table: torchtitan 的四种重计算写法

**说明**：

1. **默认策略在 dense 模型上几乎不多算**：矩阵乘法和 TP 通信都有 region 名，全部保存，重算的只有逐元素运算。它和 Megatron 的 selective 目标相反：Megatron 重算 `core_attn`，torchtitan 恰好把 attention 存下来。
2. **差一点放不下时点名重算**：从 `save_regions=["*"]` 开始，把最占显存的 region 逐个加进 `recompute_regions`。`BlockRematOverride(blocks=["layers.0", …])` 只改某几层，对应上一节的按层重计算。`torch_remat` 的 `collect_trace()` 能列出每个 region 保留了多少字节。
3. **官方 recipe 的 70B 不是千卡的答案**：`llama3_70b()` 用 `FullActivationRematConfig` 配 TP8。8 卡上 70B 没有 PP 和 DP 可以分显存，只能全量重算；千卡上候选 A 不需要。

> [!NOTE] Megatron 重计算的参数族
>
> 字段在 `megatron/core/transformer/transformer_config.py` 的 `TransformerConfig` 里，CLI 由 `megatron/training/argument_utils.py` 的 `ArgumentGroupFactory` 从字段自动生成（下划线换连字符）：
>
> - `recompute_granularity`：`None` / `selective` / `full`。
> - `recompute_method`：`uniform`（每 `recompute_num_layers` 层为一组重算）/ `block`（每个 chunk 只重算前 N 层）。
> - `recompute_num_layers`：uniform 时每组层数，block 时每个 chunk 重算的层数；selective 时必须为 None。
> - `recompute_modules`：selective 时重算哪些子模块，可选 `core_attn` / `moe_act` / `layernorm` / `mla_up_proj` / `mlp` / `moe` / `shared_experts`。
> - `distribute_saved_activations`：把保存的激活沿 TP 组切开，与 SP 互斥。
> - `--recompute-activations`：`arguments.py` 里的快捷方式，等价于 `--recompute-granularity selective`。
>
> `__post_init__` 做合法性检查：`full` 必须配 `recompute_method` 与 `recompute_num_layers`；`selective` 不能带 `recompute_num_layers`。实现入口是 `TransformerBlock` 调 `checkpointed_forward()`（`megatron/core/activation_policy/recompute/recompute.py`），底层用 `megatron/core/tensor_parallel/random.py` 的 `CheckpointFunction`：它保存并恢复 TP 的随机数状态，这是 Megatron 不直接用 `torch.utils.checkpoint` 的原因。PP 下还有 `num_microbatches_with_partial_activation_checkpoints`，只对前若干个 micro-batch 重计算（它们在 1F1B 里存活最久），没有 CLI 参数，要在代码里设。

> [!NOTE] PyTorch 的 checkpoint 两条路径
>
> `torch/utils/checkpoint.py` 有两条路径：`use_reentrant=True` 用一个 autograd Function 包住整段前向，不支持 `torch.autograd.grad`，与 FSDP 的 hook 有兼容问题；`use_reentrant=False` 用 saved-tensor hooks 实现，是推荐的写法。选择性重计算用 `create_selective_checkpoint_contexts(policy_fn)`，policy 按 op 返回 `CheckpointPolicy`（`MUST_SAVE` / `PREFER_SAVE` / `MUST_RECOMPUTE` / `PREFER_RECOMPUTE`）。难处是 policy 只看得到 `aten::mm` 这样的算子名，分不出它是 attention 投影还是路由门，这正是 torchtitan 改用 region 名字的原因。

### 4. 激活 offload

重计算用算力换显存，**offload** 用 PCIe 带宽换显存：前向后把激活拷到 CPU 的 pinned memory，反向前拷回来。

拷得过来吗？H100 的 PCIe 5.0 x16 单向约 64 GB/s。候选 A 一层一个 micro-batch 的激活 342 MB，来回各一次：

$$
2 \times 342\text{ MB} / 64\text{ GB/s} \approx 10.7\text{ ms}
$$

同一层一个 micro-batch 的前向加反向，按标称峰值是 $$1.86\text{ s} / (20 \times 16) \approx 5.8\text{ ms}$$，按实际效率约 9 ms。整层全搬，PCIe 一直占满也跟不上计算。所以 H100 上只挑一部分激活搬，并且只在显存实在放不下时才划算。

torchtitan 的 offload 是重计算策略的一部分：每个保存下来的 region，除了「存 GPU」还可以选「搬到 CPU」。搬运由 `ActivationOffloader`（`torchtitan/distributed/activation_offload.py`）完成。官方 recipe `llama3_8b_activation_offload()` 搬走 block 输入和 attention 的全部 region：

```python title="torchtitan_recipes/models/llama3.py：llama3_8b_activation_offload() 的核心配置"
config.activation_remat = DefaultActivationRematConfig(
    offload_block_input=True,
    offload_regions=["attention.*"],
    block_overrides=[
        BlockRematOverride(blocks=[last_block], offload_block_input=False, offload_regions=[]),
    ],
)
```

**说明**：

- **搬运时机**：一个 block 是一组。前向结束后用单独的 stream 拷到 CPU，下一个 block 前向完成后释放显存；反向走到后一个 block 时提前拷回。
- **最后一个 block 不搬**：它的前向与反向之间只隔着 loss，没有计算可以盖住拷贝。
- **小张量不搬**：不到 1 MiB 的跳过。

recipe 的注释给了一组实测：4 张 GB300、FSDP、每 rank 8K token，峰值显存少 8.4 GiB，吞吐不变。这组数字不能搬到 H100：GB300 的 CPU–GPU 走 NVLink-C2C，每个方向约 200 GB/s，是 PCIe 5.0 x16 的三倍。

Megatron 有两层实现：`--cpu-offloading-num-layers N` 整层搬（与 PP 和重计算互斥），以及细粒度的 `fine_grained_activation_offloading` 加 `offload_modules`（`core_attn`、`attn_proj`、`qkv_linear` 等，实现在 `megatron/core/pipeline_parallel/fine_grained_activation_offload.py`）。PyTorch 原生是 `torch/autograd/graph.py` 的 `save_on_cpu`。注意名字相近的 `parallelism.fsdp_enable_cpu_offloading` 搬的是 FSDP 的参数、梯度和优化器状态，不是激活。

本篇的 70B 配置不需要 offload，它适合长序列（$$s \ge 64\text{K}$$）或单机微调这类显存极端紧张的场景。

## 六、预期 MFU：七项各留多少

配置定了：候选 A，TP8 / PP4（$$v = 4$$）/ DP32 / CP1，$$b = 1$$，$$m = 16$$，不重计算。它应该跑到多少 MFU？

### 1. 七项损失

一个 step 的时间是理论计算时间加上七项损失：

$$
T_{step} = T_{ideal} + \sum_{i=1}^{7} \Delta_i, \qquad \text{MFU} = \frac{T_{ideal}}{T_{step}}
$$

$$T_{ideal} = 1.86\text{ s}$$（第二章第 2 节）。七项是：

| 项 | 是什么 |
|---|---|
| ① 气泡 | 流水线 warmup 与 cooldown 时 stage 空等 |
| ② 未重叠的通信 | 通信没被计算盖住、计算只能等的时间 |
| ③ 重计算 | 反向里重做的前向 |
| ④ 数据等待 | GPU 空着等下一个 batch |
| ⑤ kernel 效率 | kernel 都在跑，但矩阵乘法没到峰值，加上 norm、RoPE 这些不计 FLOP 的 kernel |
| ⑥ CPU 发射 | GPU 空着等 CPU 把下一个 kernel 发出来 |
| ⑦ straggler | 别的卡慢，这张卡在集合通信里等它 |

Table: 一个 step 里的七项损失

每一项在 profiler 时间线上长什么样、怎么量，见[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html#二七项各在时间线上什么样)。这里只给每一项一个正常范围。

### 2. 七项的预算

**⑤ kernel 效率**最大，单独算。实际计算时间分三块：

| 部分 | 理论时间 | 能跑到峰值的多少 | 实际时间 |
|---|---|---|---|
| 线性层的矩阵乘法（$$6N$$） | 1.73 s | 约 80% | 2.16 s |
| 注意力（$$6Lhs$$，FlashAttention） | 0.13 s | 约 50% | 0.27 s |
| norm、RoPE、SwiGLU 激活、残差加法、loss、优化器等其他 kernel | 0 | — | 约 0.57 s |
| 合计 | 1.86 s |  | 约 3.0 s |

Table: 候选 A 的实际计算时间

80%、50% 和 0.57 s 都是估计值，不是实测。换成自己用 profiler 量出的数，后面的预算跟着重算。

实际计算约 3.0 s，比理论多 1.14 s，就是 ⑤ 的预算；1.86 / 3.0 ≈ 62%。其余六项：

| 项 | 正常范围 | 候选 A 的预算 |
|---|---|---|
| ① 气泡 | 气泡率 × 实际计算时间 | 3.0 × 4.7% ≈ 0.14 s |
| ② 未重叠通信 | TP 的 0.67 s 藏住一半到三分之二，剩 0.2–0.4 s；DP 尾部 0.05–0.1 s | 0.3–0.5 s |
| ③ 重计算 | 不开为 0；按层 4/20 为 +6.7%；全量 +33% | 0 |
| ④ 数据等待 | 预取够深时接近 0 | 0 |
| ⑤ kernel 效率 | 上表 | 1.14 s |
| ⑥ CPU 发射 | $$b = 1$$ 时每卡每 step 有 320 次「一层 × 一个 micro-batch」，每次约 0.6 ms | 0.2 s |
| ⑦ straggler | 健康集群的卡间差异小于 2–3% | 0.1 s |
| 七项合计 |  | 1.88–2.08 s |

Table: 候选 A 七项损失的预算

### 3. 余量与目标 42%

七项加上理论时间：

$$
1.86 + 1.88 \sim 2.08 = 3.74 \sim 3.94\text{ s}，\text{中值 } 3.84\text{ s}，\text{MFU } 47\% \sim 50\%
$$

这是一切顺利时的数。还有一些时间不属于七项中任何一项：优化器 step 前后的同步、日志、stage 之间层数不完全均衡、step 之间的抖动。它们没法单独估，所以另留 **0.59 s 余量**，约占 4.43 s 的 13%：

![候选 A 一个 step 的时间预算（秒）：理论计算 1.86（MFU 100%）；加 ⑤ kernel 效率 1.14、① 气泡 0.14、② 未重叠通信 0.3–0.5、⑥ CPU 发射 0.2、⑦ straggler 0.1，到 3.84 s（MFU 48%，七项相加的中值）；再加余量 0.59，到 4.43 s（MFU 42%）。③ 重计算、④ 数据等待的预算为 0](/img/in-post/thousand-gpu-configuration-deriving-parallelism-step-budget.svg)

预期 step 时间 4.3–4.5 s，**MFU 41–43%，设计目标 42%**（4.43 s/step，约 95 万 token/s）。作为参照，Llama 3 论文在 8K–16K 张 H100 上报告 38–43%，Megatron-LM 论文在 A100 上报告 52%。1024 卡的 70B dense 做到 42% 是合理目标，做不到 35% 就说明有明确的问题。

这张预算表的用处不在总数，而在**每一项的正常范围**：下篇拿实测的七项去对照它，超出范围的那几项就是要改的。

## 七、本文小结

### 1. 要点回顾

- **推导顺序**：TP → PP → DP → CP，每一步的上限由上一步决定。
- **三个硬约束**：每卡显存（静态 + 在途激活 + 8 GB）≤ 80 GB；TP 通信只能走 NVLink，$$t \le 8$$；global batch 512 条是给定的，$$B = d \cdot b \cdot m$$。
- **TP 取 8**：取 4 时每层激活翻倍，只有不交错的 PP16 放得下，气泡约 47%。
- **PP 取 4，交错 $$v = 4$$**：气泡从 18.8% 降到 4.7%；第一个 stage 在途 19 个 chunk × 5 层 = 95 层，激活 32.5 GB。PP 减的是静态状态，不是激活。
- **DP 32 用 ZeRO-1**：每卡每 step 只有 4096 个 token，FSDP128 默认档通信 282 GB、5.6 s；调到最省也有 35–53 GB，显存还到 72–89 GB。
- **CP 取 1**：$$s = 8192$$ 用不着；到 32K 每层激活 1.37 GB、注意力占 FLOP 的 24% 才需要。
- **候选 A**：TP8 / PP4 / DP32 / CP1，$$b = 1$$，$$m = 16$$，每卡 54.6 GB，不重计算。候选 B（PP2 / DP64）66.1 GB 也可行。
- **micro-batch**：$$b$$ 小的代价是 kernel 短而多，大的代价是激活和气泡；$$b = 2$$ 每卡 87.1 GB，要配按层重计算（省 12.4 GB、+6.7% FLOP）。
- **重计算**：全量 +33% FLOP、省 94% 激活；选择性在 FlashAttention 下几乎不省；按层最经济；先确认放不下再开。offload 在 H100 的 PCIe 上只能搬一部分。
- **预期 MFU**：理论 1.86 s；七项预算相加 3.84 s（48%）；另留 0.59 s 余量，目标 4.43 s，**42%**。

### 2. 配套代码

`ai-learning-labs/large-scale-training/07_config_toys.py`：`config` 枚举 39 组并行度并按显存过滤（第三章第 6 节），`accum` 验证梯度累积与大 batch 等价（第二章第 6 节），`recompute` 量三种重计算策略的激活与 FLOP（第五章第 1 节）。

配置算出来了，预期 42%。[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)把它跑起来：

> **跑出来只有 32%，缺的 10 个点去了哪里？每一项在 profiler 时间线上长什么样，先修哪一项？**

## 八、自测

1. 70B、1024 卡、TP8 / PP4 / DP32、global batch 512 条、$$b = 1$$：$$m$$ 是多少？不交错和 $$v = 4$$ 时气泡率各是多少？

   <details markdown="1"><summary>答案</summary>

   每条流水线 512 / 32 = 16 条序列，$$b = 1$$ 所以 $$m = 16$$。不交错 $$\frac{p-1}{m} = 3/16 = 18.8\%$$；$$v = 4$$ 时再除以 4，$$3/64 = 4.7\%$$。

   </details>

2. 为什么 TP 不能取 16？为什么也不取 4？

   <details markdown="1"><summary>答案</summary>

   取 16 时 TP 组跨出节点，每层每 micro-batch 0.94 GB 的通信要走 50 GB/s 的网卡，约 19 ms，比这一层约 9 ms 的计算还长，盖不住。取 4 时每层激活翻倍到 684 MB；PP 不减在途层数，PP4、PP8 都超过 100 GB，只有不交错的 PP16 放得下（70.2 GB），气泡 15/32 ≈ 47%。

   </details>

3. 候选 A 第一个 stage 在途多少层？为什么比不交错多？

   <details markdown="1"><summary>答案</summary>

   Megatron 给第一个 stage 安排 $$(p-1) \times 2 + (v-1) \times p = 6 + 12 = 18$$ 个 chunk 的 warmup 前向，稳态再做 1 个才开始反向，共 19 个 chunk × 5 层 = 95 层，32.5 GB。不交错时 warmup 只有 $$p - 1$$ 个 micro-batch，共 $$p$$ 个 × 20 层 = 80 层。交错把每圈缩短到 5 层，后面的 stage 等得短，第一个 stage 却要先送出更多 chunk 才能等到第一个反向。

   </details>

4. 同样 1024 卡，为什么不用 TP8 + FSDP128 代替 PP？用数字说明。

   <details markdown="1"><summary>答案</summary>

   每卡每 step 只有 4096 个 token。每卡持有 8.82B 个参数，默认每个 micro-batch 都 all-gather 两遍（bf16，每遍 17.65 GB）、reduce-scatter 一遍（fp32，35.3 GB），$$m = 4$$ 时每 step 约 282 GB、5.6 s，比约 3 s 的计算还长。推迟归约并且前向后不释放参数，一个 step 只取一遍、归约一遍，降到 53 GB（bf16 归约 35 GB），但每卡显存到 89 GB（bf16 归约 72 GB）；通信仍多于候选 A 的 13.2 GB。

   </details>

5. 候选 A 想取 $$b = 2$$，差多少显存？用按层重计算怎么补，代价是什么？

   <details markdown="1"><summary>答案</summary>

   $$b = 2$$ 时每层激活 684 MB，在途仍是 95 层，每卡 87.1 GB，超 7 GB。`recompute_method="block"`、`recompute_num_layers=1`：每个 chunk 重算第一层，在途 19 个 chunk 的第一层只存 34 MB 的输入，省 $$19 \times 650\text{ MB} \approx 12.4\text{ GB}$$，降到约 74.7 GB。每卡 20 层里重算 4 层，多算 6.7% FLOP；同时 $$m$$ 降到 8，气泡升到 9.4%。

   </details>

6. 为什么 Megatron 默认的选择性重计算（`core_attn`）在 70B 配置上几乎不省显存？

   <details markdown="1"><summary>答案</summary>

   选择性重计算原本省的是注意力的 $$s \times s$$ 分数矩阵。FlashAttention 本来就不存它，反向时在 kernel 内重算；剩下要存的都是矩阵乘法的输入输出，选择性重计算不碰它们。开着它只多花约 2.4% 的算力。

   </details>

7. 预期 MFU 42% 是怎么来的？七项相加为什么只到 48%？

   <details markdown="1"><summary>答案</summary>

   理论 1.86 s，加 ⑤ kernel 效率 1.14 s（实际计算约 3.0 s）、① 气泡 0.14 s、② 未重叠通信 0.3–0.5 s、⑥ CPU 发射 0.2 s、⑦ straggler 0.1 s，③ ④ 为 0，合计 3.74–3.94 s，中值 3.84 s，MFU 约 48%。优化器同步、日志、stage 不均衡、抖动不属于任何一项，另留 0.59 s 余量，4.43 s 对应 42%。

   </details>

[^q0]: 顺序是 TP → PP → DP → CP。**TP 8**：TP 每层每 micro-batch 通信 0.94 GB，只能走 NVLink；取 4 时只有不交错的 PP16 放得下，气泡约 47%。**PP 4，交错 $$v = 4$$**：气泡 4.7%，第一个 stage 在途 95 层。**DP 32 用 ZeRO-1**：每卡每 step 只有 4096 个 token，FSDP 的参数通信摊不薄。**CP 1**：$$s = 8192$$ 用不着。候选 A 每卡 54.6 GB；候选 B（PP2 / DP64）66.1 GB 也可行。详见[第三章](#三定并行度tp--pp--dp--cp)。
[^q1]: **$$b = 1$$**，$$m = 16$$。$$b$$ 小的代价是 kernel 短而多；$$b = 2$$ 时激活翻倍、每卡 87.1 GB，气泡也从 4.7% 翻到 9.4%。详见[第四章](#四定-micro-batch)。
[^q2]: **不需要**：候选 A 每卡 54.6 GB。差一点放不下时用按层重计算（$$b = 2$$ 时每 chunk 重算 1 层，省 12.4 GB、多算 6.7%）；全量 +33% FLOP；选择性在 FlashAttention 下几乎不省。详见[第五章](#五放不下时重计算与-offload)。
[^q3]: 理论 1.86 s/step；七项预算相加 3.84 s（MFU 约 48%）；另留 0.59 s 余量，目标 **42%**，即 4.43 s/step、约 95 万 token/s。详见[第六章](#六预期-mfu七项各留多少)。
