---
layout: post
title: 大规模训练工程：从并行策略到容错恢复（总纲）
subtitle: Large-Scale Training Engineering, from Parallelism to Fault Tolerance
tags: [Megatron, DeepSpeed, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-06-12 22:00:00
---


## 内容简介

> **更新 @2026-12-29**：全系列版本换到 PyTorch 2.16.0、Megatron Core 0.21.0、DeepSpeed v0.20.4、torchtitan v0.5.0、torchft v0.3.1、NVRx v0.7.1。影响最大的变化：PyTorch 换了 NCCL 后端，超时后直接终止进程；NVRx 删掉了进程内重启，改用作业内重启加热备节点；torchtitan 的数据加载、重计算、编译和 TP 写法都换了。

《大规模训练工程：从并行策略到容错恢复》是一组共十四篇正文加一篇总结的系列文章，面向已经会用 PyTorch 写训练循环、了解 DDP、准备把训练任务从几张卡放大到几百几千张卡的工程师，系统讲解一个大规模训练任务是如何被**配置、跑满、并且长期跑住**的。

它回答的问题是：

> **一个千卡训练任务，怎么配、怎么跑满、怎么跑一个月不倒？[^q0]**

这三个问题对应三种完全不同的工程：

| 问题 | 内容 | 是哪一类工程 |
|---|---|---|
| 怎么配 | 显存账 · 并行策略 · 框架选型 | 静态的资源规划问题 |
| 怎么跑满 | MFU · 通信 / 计算重叠 · micro-batch | 稳态的性能工程问题 |
| 怎么不倒 | checkpoint · 容错 · 稳定性 · 可观测 | 长时的可靠性工程问题 |

Table: 三个问题对应的三种工程

单卡训练只有第一个问题的影子（模型放得下吗），多卡训练把第二个问题带进来（通信是不是白等了），而千卡级、持续几周的训练把第三个问题变成主角：Llama 3 405B 在 16K 张 H100 上训练，54 天的统计窗口里发生了 466 次任务中断，其中 419 次是意外中断——平均每三小时一次。在这个尺度上，"能跑起来"和"能跑完"之间隔着本系列的后半部分。

系列的组织原则来自训练引擎自身的结构：**训练引擎围绕状态组织**。一个训练任务的全部状态就是四样东西——参数、梯度、优化器状态、激活值。后面每一类工程都是在对这四样东西做一件事：

1. 并行策略决定它们**放在哪张卡上**；
2. checkpoint 把其中两样（参数与优化器状态）连同数据位置和随机状态**写到持久存储**；
3. 容错是在一部分卡消失之后**重建它们**；
4. 稳定性是保证它们的**数值不跑飞**。

把这四样东西的字节数、位置、生命周期追踪清楚，就是理解训练引擎的全部。

系列以三个框架为源码阅读对象：**Megatron-LM**（Megatron Core）、**DeepSpeed** 和 **torchtitan**。它们代表了三种不同的设计取向——Megatron 从模型结构出发切分，DeepSpeed 从优化器状态出发切分，torchtitan 用 PyTorch 原生的 DTensor 与 FSDP2 把切分做成可组合的——对照着读，比只读其中一个更容易看清"哪些是必然的，哪些是选择"。


## 缩写

{% include glossary-table.html series="large-scale-training" %}

## 为什么写这个系列？

### 训练任务的成本让"跑满"成为硬指标

一千张 H100 一天的租金约 6 万美元（按 2.5 美元 / 卡时）。同一个任务，MFU（Model FLOPs Utilization）从 35% 提到 45%，意味着同样的预算多训练 30% 的 token，或者提前一周结束。这不是"锦上添花"的优化，而是训练团队每天都在盯的数字。

但 MFU 不是调几个参数就能上去的。它取决于并行维度的搭配、micro-batch 的大小、激活重计算的策略、通信与计算的重叠程度、数据加载是否跟得上、以及有没有一张卡在拖慢所有人。这些因素互相牵制：TP 越大通信越多，PP 越深气泡越大，全量激活重计算省显存但多算约三分之一的 FLOP。要在这个多维空间里找到好的配置，靠试是试不出来的，必须先会算。这套算法由四篇给出：[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)和[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)把显存、通信量与 MFU 变成可以手算的公式，[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)把公式变成一组具体配置，[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)把算出来和跑出来的差额逐项拆开。

### 千卡任务的故障是常态，不是异常

按 Llama 3 的数据反推，一张 GPU 平均约 5 万小时（5.8 年）才坏一次；但一千张卡放在一起，故障率是它的一千倍，约两天坏一次。Llama 3 论文给出的数字是：16K 张 H100，54 天，419 次意外中断，其中约 78% 归因于确认或疑似的硬件问题，GPU 本身（含 HBM）占了 58.7%。同一篇论文报告他们仍然维持了超过 90% 的有效训练时间，而且只有 3 次需要显著的人工介入。

这两组数字之间的差距，就是容错工程的价值：checkpoint 写得够快够频繁、故障能被自动检测、任务能被自动重启、坏卡能被自动隔离、重启后数据顺序和随机状态能精确恢复。每一环都是具体的工程问题，有具体的数学（多久存一次 checkpoint 最优？）和具体的源码（`torch.distributed.checkpoint` 的异步保存是怎么实现的？）。它们分属[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)、[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)、[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)和[《训练数据管线》](/training-data-pipeline-sample-to-token.html)四篇。

### 三个框架的取舍值得对照着看

Megatron-LM、DeepSpeed、torchtitan 都能把一个几百亿参数的模型训起来，但它们回答"状态放在哪"这个问题的方式不同：

| 框架 | 怎么切 | 强项 |
|---|---|---|
| Megatron-LM | 按模型结构切：TP 切矩阵、PP 切层、SP/CP 切序列，DP 在最外层 | 极致性能与 NVIDIA 硬件特性的紧密集成（Transformer Engine、FP8） |
| DeepSpeed | 按优化器状态切：ZeRO-1/2/3 逐级分片优化器状态、梯度、参数 | 对用户模型代码的低侵入与 offload 能力 |
| torchtitan | 用 PyTorch 原生原语组合：DTensor、FSDP2、TP、PP、CP 都是 torch.distributed 的公开 API | 可读性与可组合性，是 PyTorch 分布式功能的参考实现 |

Table: Megatron-LM、DeepSpeed 与 torchtitan 的取舍

这三种取向不是谁对谁错，而是不同约束下的不同选择。只读一个框架，容易把它的选择当成必然；对照着读，才能分清哪些是分布式训练本身的要求（例如优化器状态一定要以 fp32 存在某处），哪些是框架的历史包袱或设计偏好。

### 现有材料的断层

- **论文**（Megatron-LM 的三篇、ZeRO、PaLM、Llama 3、torchtitan）给出了方法和数字，但不讲怎么配、怎么排障；
- **框架文档**告诉你每个参数是什么意思，不告诉你在给定模型和集群下应该选什么；
- **博客和教程**大多停在"用 DeepSpeed 训一个 7B 模型"，很少触及 checkpoint 格式、故障率数学、straggler、silent data corruption；
- **一线团队的经验**散落在论文的附录、issue 的讨论和内部文档里，没有被系统整理。

本系列想填补的是从"能在 8 卡上跑通 FSDP"到"能为一个千卡任务做出配置决策、并对它的长期运行负责"之间的那段路。


## 适合哪些读者？

### 准备把训练任务放大的工程师

你已经在 8 张或几十张卡上用 DDP、FSDP 或 DeepSpeed 训过模型，任务能跑。现在模型更大、卡更多、时间更长，你需要回答：用哪种并行、每个维度多少、显存够不够、MFU 能到多少、checkpoint 怎么存、挂了怎么恢复。本系列是为这个阶段准备的。

### 训练平台与训练基础设施团队

你负责的不是某一个模型，而是让所有训练任务在集群上跑得快、跑得稳。你需要理解引擎对资源层提出了什么要求——checkpoint 的 I/O 模式、故障检测的信号、弹性伸缩的接口、需要采集哪些指标——才能设计出合适的调度、存储和监控。[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)、[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)、[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)和[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)四篇是直接材料。

### 想读懂 Megatron / DeepSpeed / torchtitan 源码的开发者

这三个项目的核心目录是本系列的源码阅读线。读完后你应该能在 `megatron/core/` 或 `torchtitan/` 里定位任何一个并行策略、checkpoint 策略或训练循环环节的实现，并有能力修改它。

### 做训练性能分析与调优的工程师

你需要判断一个训练任务的 MFU 为什么只有 30%：是气泡、是通信没重叠、是激活重计算过度、是数据加载拖后腿、还是某张卡慢。本系列的显存账、通信量估算和可观测方法是这项工作的工具。


## 系列的整体主线

篇目的顺序不是按难度排的，而是按**量与量之间的依赖**排的：显存账决定要不要切分，切分方案决定通信量，分片边界决定 checkpoint 怎么写，checkpoint 开销与集群的故障间隔一起决定存多久一次。后一个量算不出来，总是因为前一个量没算清。

```mermaid
%% 图：从模型与集群规格到真实吞吐的量与量依赖
flowchart TB
    SPEC["<b>模型与集群规格</b><br/>• 参数量、层数、隐藏维、头数、序列长<br/>• 卡数、单卡 80 GB、BF16 约 989 TFLOPS<br/>• 节点内 NVLink、节点间 InfiniBand"]
    MEM["<b>每卡字节数与每 token FLOP（《训练任务的状态解剖》）</b><br/>• 参数、梯度、优化器状态：每参数 16 或 18 字节<br/>• 激活：$$sbh(34 + 5as/h)$$<br/>• 算力：每 token $$6N$$ FLOP"]
    MTBF["<b>集群平均故障间隔 $$M$$（《容错与弹性（上）》）</b><br/>• 单卡 MTBF 除以卡数<br/>• 检测、重启、重新加载各花多久"]
    SHARD["<b>切分方案与通信量（《并行策略全景》）</b><br/>• 哪种状态被切、切成几份<br/>• 每 step 每卡的通信字节数<br/>• 走 NVLink 还是 InfiniBand"]
    FRAME["<b>分片边界与进程组（《Megatron-LM》《DeepSpeed》《torchtitan》《三个框架对比》）</b><br/>• 连续 buffer、ds_tensor、DTensor 三种住法<br/>• 何时 all-gather、何时释放"]
    MFU["<b>MFU 与 step 时间（《千卡配置与调优》上、下）</b><br/>• 上：定 TP、PP、DP、CP 和 micro-batch，算出预期 MFU<br/>• 下：实测比预期低，拆成七项逐项找回"]
    CKPT["<b>checkpoint 开销 $$\delta$$（《分布式 checkpoint》）</b><br/>• 写多少字节由分片布局决定<br/>• 异步保存只暴露 staging 那一段"]
    TAU["<b>checkpoint 间隔 $$\tau \approx \sqrt{2\delta M}$$</b><br/>• 故障后平均要重算 $$\tau/2$$<br/>• 重算能不能走出同一条曲线，看数据能否从同一个样本接上（《训练数据管线》）"]
    EFF["<b>有效训练时间（《容错与弹性》上、下，《训练稳定性》《长时训练的可观测与运维》）</b><br/>• 有用训练时间除以总时间<br/>• 扣掉：保存停顿、检测、重启、加载、重算<br/>• 还要扣掉：慢卡拖慢的时间、loss 跳了之后的回退"]
    COST["<b>真实吞吐</b><br/>• MFU × 有效训练时间<br/>• 每个 token 的 GPU 小时与金额"]

    SPEC --> MEM
    SPEC -->|"卡数"| MTBF
    MEM -->|"一张卡放不下"| SHARD
    SHARD --> FRAME
    FRAME --> MFU
    FRAME -->|"分片布局"| CKPT
    CKPT --> TAU
    MTBF --> TAU
    MTBF -->|"故障频率"| EFF
    TAU -->|"回退损失"| EFF
    MFU --> COST
    EFF --> COST
```

**说明**：

- **模型与集群规格**：系列唯一的外部输入，全部后续量都是它的函数。规格一变（换硬件、加长序列），下面每个量都要重算。
- **每卡字节数与每 token FLOP**（[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)）：把规格换算成字节和 FLOP。它给出的是**需求**，和单卡 80 GB 一比就知道缺多少。
- **集群平均故障间隔**（[「一次故障丢多少训练时间」](/fault-tolerance-fast-recovery.html#二一次故障丢多少训练时间)）：只由卡数决定，与切分方案无关，所以它和显存账并列、而不在它之后。
- **切分方案与通信量**（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)）：把"放不下"换成"切成几份"，代价是通信字节数与链路。它的输出是 MFU 的输入之一。
- **分片边界与进程组**（[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)、[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)）：同一个切分方案，三个框架把边界画在不同的地方（[「分片在内存里长什么样」](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html#二分片在内存里长什么样)）。这个边界是图里唯一同时流向性能和可靠性两侧的量：它既决定通信能不能重叠，也决定 checkpoint 要写哪些字节。
- **MFU 与 step 时间**（[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)、[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)）：上篇把显存账、通信量与分片边界合成一个预期值，下篇把预期和实测的差额拆回具体项目（[「拆一次 42% → 32%」](/thousand-gpu-tuning-finding-lost-mfu.html#三拆一次-42--32)）。
- **checkpoint 开销**（[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)）：由分片布局推出要写多少字节、写成几个文件，再由异步保存决定其中多少暴露在 step 时间里。
- **checkpoint 间隔**（[「多久存一次」](/distributed-checkpoint-format-async-save-and-resharding.html#三多久存一次)）：$$\delta$$ 与 $$M$$ 两条线在这里汇合，缺一个都算不出 $$\tau$$。全系列用到的 $$\delta$$、$$M$$ 和间隔都取自这一章的表。
- **有效训练时间**（[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)、[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)、[《训练稳定性》](/training-stability-loss-spikes.html)、[《训练数据管线》](/training-data-pipeline-sample-to-token.html)、[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)）：重算只是其中一项。检测多快由监控决定，慢卡和算错的卡不会让训练停下、要另外去找，loss 跳了要主动回退，所以这几篇都指向它。
- **真实吞吐**：MFU 和有效训练时间是两个独立的乘数，只提一个的收益会被另一个吃掉——这是系列分成前后两半的理由（[「一次事故多少钱」](/long-running-training-observability-and-operations.html#4-一次事故多少钱)把两者折成同一种钱）。

十四篇文章就按这条依赖链推进：

| 篇 | 主题 | 内容 |
|---|---|---|
| [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) | 显存账与 MFU 的定义 | 四种状态的字节数<br/>激活的公式<br/>MFU 与 HFU |
| [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html) | 每种并行切的是哪种状态 | DP / ZeRO / FSDP<br/>TP、SP、CP、PP、EP<br/>通信量与走哪条链路 |
| [《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html) | 按模型结构切 | 进程组<br/>连续 buffer 与 bucket<br/>分布式优化器<br/>1F1B |
| [《DeepSpeed》](/deepspeed-architecture-and-source-guide.html) | 从优化器状态切起 | 扁平分区<br/>参数碎片 `ds_tensor`<br/>预取与释放<br/>流水线引擎 |
| [《torchtitan》](/torchtitan-architecture-and-source-guide.html) | 用 PyTorch 原生原语组合 | DeviceMesh 与 DTensor<br/>FSDP2<br/>流水线动作表 |
| [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) | 三个框架用同一口径对账 | 显存<br/>通信<br/>选型判据 |
| [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html) | 70B 放进 1024 张 H100，并行度怎样定 | TP → PP → DP → CP<br/>micro-batch<br/>预期 MFU |
| [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html) | MFU 只有 32%，缺的 10 个点怎样找回 | 七项损失<br/>通信藏进计算<br/>融合、FP8、编译 |
| [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) | 状态怎样落盘、怎样读回 | 多久存一次<br/>分片写与异步<br/>换卡数加载 |
| [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html) | 训练停了，怎样最快恢复 | 有效训练时间的公式<br/>检测、重启、加载、重算<br/>热备节点与副本组 |
| [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) | 训练没停，但有卡慢了或算错了 | 计算时间与等待时间<br/>重跑分清三种原因<br/>隔离与体检 |
| [《训练稳定性》](/training-stability-loss-spikes.html) | loss 跳了，怎样归因和处置 | 事前记哪些信号<br/>五种成因<br/>裁剪、跳过、回退、改配置 |
| [《训练数据管线》](/training-data-pipeline-sample-to-token.html) | 一个样本号怎样变成 token | 三次查表<br/>打包与 mask<br/>精确恢复 |
| [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) | 几周的任务怎样值守 | 采集与告警<br/>停住与变慢<br/>值班与成本 |

Table: 十四篇的主题与内容

从[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)到[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)是**静态与稳态**：任务开始前怎么算、怎么配，跑起来后怎么跑满。从[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)到[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)是**长时**：几周的运行中会发生什么、怎么让它们不致命。

### 全系列共用的状态对象口径

上面每个量都落在某个具体对象上。这张表是全系列的口径：同一个名字在哪一篇出现，指的都是这里的同一个东西。四种"训练状态"（参数、梯度、优化器状态、激活值）之外，还有几样东西同样决定能不能恢复——数据游标、随机数状态、进程组——它们不占显存账的大头，但缺一样就无法精确续训。

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| 训练精度参数（bf16） | 模型构建后由分片包装接管：Megatron `distributed/distributed_data_parallel.py`、DeepSpeed `zero/partition_parameters.py`、PyTorch `fully_shard` | GPU HBM | 整个任务常驻；ZeRO-3 与 FSDP2 下只常驻本 rank 的分片 | 本 rank 只持有分片<br/>要完整张量必须 all-gather |
| 梯度 | 反向传播写入；Megatron 累加进 `distributed/param_and_grad_buffer.py` 的连续 buffer（`_ParamAndGradBuffer`） | GPU HBM，bucket 内连续 | 反向产生，优化器 step 后清零或释放 | 本 rank 先只有本地梯度<br/>reduce-scatter 或 all-reduce 之后才是全局梯度 |
| 优化器状态（fp32 主参数、一阶矩、二阶矩） | 优化器初始化：Megatron `optimizer/distrib_optimizer.py`、DeepSpeed ZeRO、FSDP2 下的 DTensor 优化器 | GPU HBM，可 offload 到主机内存 | 整个任务常驻 | 每 rank 只看自己的字节区间或分片<br/>要看全量只能通过 checkpoint 的 metadata |
| 激活值 | 前向传播 | GPU HBM | 前向产生、反向消费；开了重计算的只活在重算窗口内 | 只有持有这段 micro-batch 与序列切片的 rank |
| 通信 buffer | 进程组初始化与每次集合通信：NCCL 的缓冲区、DCP 的 staging 缓冲 | GPU HBM 加主机 pinned 内存 | 进程组存续期间；单次通信的临时 buffer 随调用释放 | 框架内部<br/>不进 checkpoint，但要计入显存账 |
| DeviceMesh 与 ProcessGroup | 初始化阶段：Megatron `core/parallel_state.py`、torchtitan `distributed/parallelism_context.py` 的 `ParallelismContext` | CPU 侧 Python 对象，加设备侧 communicator | 整个任务；弹性重启后重建 | 每 rank 看到自己所属的各维子组 |
| checkpoint 的 state_dict、planner、storage writer | 保存时刻：`torch/distributed/checkpoint/` 的 `state_dict_saver.py`、`planner.py`、`filesystem.py` | GPU → 主机 pinned 内存（`staging.py` 的 `DefaultStager`）→ 存储 | 一次保存调用；异步保存延长到后台写完 | `metadata.py` 让所有 rank 看到全局形状与分片位置 |
| 数据加载器游标与 shuffle 索引 | dataset 构建：Megatron `core/datasets/gpt_dataset.py`、torchtitan `components/dataloader.py` | CPU 侧，在 dataloader 的 worker 进程里 | 整个任务，必须进 checkpoint | 每个 DP rank 一份自己的游标 |
| 随机数状态 | 初始化 seed；TP 域内另有独立的 dropout RNG（Megatron `tensor_parallel/random.py` 的 RNG tracker） | CPU 与设备各一份 | 整个任务，必须进 checkpoint | 每 rank 自己的一份 |
| 计时与故障检测记录 | 训练循环：Megatron `core/timers.py`、NVIDIA Resiliency Extension 的 `fault_tolerance` | CPU 侧 | 从一个 step 到一个告警窗口 | 监控侧与值班人<br/>不进 checkpoint |

Table: 一次训练任务里的核心状态对象

四条交织的线索：

- **状态线**：参数 · 梯度 · 优化器状态 · 激活值——在哪张卡、多少字节、什么时候存、怎么恢复。
- **算账线**：显存账 → 通信量 → MFU → checkpoint 间隔 → 有效训练时间。
- **框架线**：Megatron-LM · DeepSpeed · torchtitan 在每个主题下的实现对照。
- **运维线**：日志与指标 → 故障检测 → 自动恢复 → 值班手册。


## 章节结构与分章导读

### 1. 训练任务的状态解剖：显存账与 MFU

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)

- **核心问题**：**一个 70B 参数、序列长 8192 的模型，参数与优化器状态要多少字节？一层的激活要多少？每个 token 要多少 FLOP？[^q1]**
- **读完能做什么**：给出任意模型和硬件，手算每卡显存、step 时间下限和 MFU。
- **和其他篇的关系**：全系列的记账方法在这里定下，不涉及任何并行。算出来放不下，才有下一篇的切分。

### 2. 并行策略全景：每种并行切的是哪种状态

[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)

- **核心问题**：**每种并行把哪种状态切开，因此多了多少通信，走哪条链路，能不能和计算同时进行？[^q2]**
- **读完能做什么**：看到一组 TP / PP / DP / CP / EP 和 ZeRO 级别，说出每张卡放什么、每个 step 传多少，以及哪一维必须留在节点内。
- **和其他篇的关系**：用[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的账给每种切法标价；只讲方案，框架怎样实现留给后面四篇。

### 3. Megatron-LM：按模型结构切的架构与源码导读

[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)

- **核心问题**：**一个 bf16 参数在 Megatron 里存在哪里，什么时候通信，它的 fp32 主副本在哪张卡上？[^q3]**
- **读完能做什么**：在 `megatron/core/` 里找到任何一种并行的实现，说出一个参数在一个 step 里经过哪些对象。
- **和其他篇的关系**：三篇框架导读用同一个小模型、同一组数值，可以逐格对照。

### 4. DeepSpeed：从优化器状态切起的架构与源码导读

[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)

- **核心问题**：**同一个参数在 ZeRO Stage 3 里存在哪里，什么时候拼回来，什么时候释放？[^q4]**
- **读完能做什么**：解释 `param.data` 为什么是空的，读懂预取和释放的几个阈值各管什么。
- **和其他篇的关系**：与[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)相反：参数平时不在卡上，用到才拼。

### 5. torchtitan：用 PyTorch 原生原语组合并行的架构与源码导读

[《torchtitan》](/torchtitan-architecture-and-source-guide.html)

- **核心问题**：**同一个参数在 torchtitan 里存在哪里，什么时候拼回来，什么时候释放？[^q5]**
- **读完能做什么**：从一份配置读出 DeviceMesh、每个权重的切法和流水线的动作表，并能改动它。
- **和其他篇的关系**：切法与[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)相近，但用的是 PyTorch 的公开接口：DTensor、FSDP2、`torch.distributed.pipelining`。

### 6. 三个框架对比：Megatron-LM、DeepSpeed 与 torchtitan

[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)

- **核心问题**：**同一个模型、同样多的卡，三个框架在显存和通信上各差多少，差在哪一步，该选哪一个？[^q6]**
- **读完能做什么**：按自己的 micro-batch 数和链路带宽，算出参数通信摊不摊得薄，据此选框架。
- **和其他篇的关系**：把前三篇的结果放到同一口径下比较，结论是下一篇选 ZeRO-1 而不是 FSDP 的依据。

### 7. 千卡配置与调优（上）：并行度怎样一步步算出来

[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)

- **核心问题**：**70B、1024 张 H100、序列长 8192、每 step 4M token，TP、PP、DP、CP 和 micro-batch 各取多少，要不要重计算，预期多少 MFU？[^q7]**
- **读完能做什么**：对自己的模型和集群走同一套推导，得到一组配置和它的预期 step 时间。
- **和其他篇的关系**：用到[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的显存账、[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的通信量和[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)的判据。得到的预期 MFU 是下篇的起点。

### 8. 千卡配置与调优（下）：缺的 MFU 怎样找回来

[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)

- **核心问题**：**预期 42%，实测只有 32%，缺的 10 个点去了哪里，先修哪一项？[^q8]**
- **读完能做什么**：在 profiler 时间线上认出七种损失，算出每项占几个点，再选对应的处置。
- **和其他篇的关系**：承接上篇的配置。其中「某张卡慢」一项的定位方法在[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)。

### 9. 分布式 checkpoint：格式、异步保存与重分片恢复

[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)

- **核心问题**：**405B 的 checkpoint 要让训练停多久？异步写的代价是什么？剩 15 个节点时能不能直接加载？[^q9]**
- **读完能做什么**：由状态大小、存储带宽和故障间隔算出多久存一次，判断要不要异步，知道换卡数时哪些东西不能照搬。
- **和其他篇的关系**：写多少字节由[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)讲的分片布局决定。保存停顿是下一篇有效训练时间公式的输入。

### 10. 容错与弹性（上）：训练停了，怎样最快恢复

[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)

- **核心问题**：**一次故障从发生到追回进度要多久，检测、重启、加载、重算各占多少，先缩短哪一段？[^q10]**
- **读完能做什么**：算出自己集群的有效训练时间，在整体重启、热备节点、副本组三种恢复方式里选一种。
- **和其他篇的关系**：接着[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的存储间隔往下算。只处理训练停下来的故障。

### 11. 容错与弹性（下）：训练没停，怎样找出慢的卡和算错的卡

[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)

- **核心问题**：**一张卡慢了，所有 rank 的 step 时间都一样长，怎样知道是哪一张？结果算错了，怎样分清是卡还是数据？[^q11]**
- **读完能做什么**：用计算时间找出慢的 rank，用重跑区分偶发错误、坏卡和坏数据，再把卡隔离掉。
- **和其他篇的关系**：上篇的故障会报错或卡住，这一篇的不会。排除了硬件，loss 仍然异常，就进入下一篇。

### 12. 训练稳定性：loss 跳了，怎样归因和处置

[《训练稳定性》](/training-stability-loss-spikes.html)

- **核心问题**：**第 137,000 步 loss 从 2.1 跳到 4.8，是数据、学习率还是数值精度？回退到哪一步，跳过多少？[^q12]**
- **读完能做什么**：列出开训前就要记的信号，从曲线分辨五种成因，在裁剪、跳过、回退、改配置里选一种。
- **和其他篇的关系**：硬件没有问题，问题在数值。回退要用[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的 checkpoint，跳过哪些数据要靠下一篇的样本号。

### 13. 训练数据管线：一个样本号怎样变成 token

[《训练数据管线》](/training-data-pipeline-sample-to-token.html)

- **核心问题**：**一个样本号经过哪几步变成 GPU 上的一行 token？任务重启或换了卡数，怎样一个不多、一个不少地接上？[^q13]**
- **读完能做什么**：说出 checkpoint 里要存什么才能接上数据，哪些改动会让它悄悄断掉，以及数据拖慢训练时先查哪里。
- **和其他篇的关系**：为[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的恢复和[《训练稳定性》](/training-stability-loss-spikes.html)的跳过补上数据这一半。

### 14. 长时训练的可观测与运维

[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)

- **核心问题**：**开训前要采哪些信号，什么情况才叫醒人？训练停住了，怎样找到缺席的那个 rank？step 从 12 秒变成 40 秒，没有报错，十分钟内怎样找到原因？[^q14]**
- **读完能做什么**：为一个跑几周的任务定出要采集的指标、该叫醒人的告警和值班步骤，并按省下的钱排优先级。
- **和其他篇的关系**：把前面各篇的信号和处置收进一份值班流程。

### 15. 系列总结与通关自测

[《系列总结与通关自测》](/large-scale-training-series-recap-and-self-test.html)不讲新内容：一张「问题、结论、必记数字」的总表，逐篇回顾，几条贯穿线与常见误区，再加三组通关自测。各篇末尾的自测检验一篇读懂了没有，这一篇检验十四篇能不能连起来用。

## 贯穿全系列的实践线

系列的练手项目是**一套"训练账本"（ledger）工具与一个从 8 卡长到可外推千卡的 Llama 风格训练配置**。选这个形态是因为千卡集群不是每个读者都能拿到的，但计算与方法是可以在 8 卡上验证、再用数学外推的。项目的每一部分对应一篇：

| 篇 | 项目的这一部分 | 内容 |
|---|---|---|
| [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) | 显存与 MFU 计算器 | 四类状态字节数<br/>6N 算力<br/>step 时间下限 |
| [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html) | 计算器加并行维度 | TP/PP/DP/CP/EP<br/>ZeRO 级别<br/>每 step 通信量 |
| [《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html) | Megatron 运行配置 | TP2×PP2×DP2，分布式优化器 |
| [《DeepSpeed》](/deepspeed-architecture-and-source-guide.html) | DeepSpeed 运行配置 | ZeRO-3 最小循环 |
| [《torchtitan》](/torchtitan-architecture-and-source-guide.html) | torchtitan 运行配置 | FSDP4×TP2 |
| [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) | 三框架对照运行 | 同一小模型<br/>显存、通信与计算对账 |
| [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html) | 计算器加配置推导 | 候选配置的显存与 step 预算 |
| [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html) | 8 卡 Llama 3 8B 调优 | 配置矩阵<br/>profiler 拆解<br/>外推到 1024 卡 |
| [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) | DCP 异步 checkpoint | 保存开销测量<br/>换并行配置加载 |
| [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html) | 恢复演练 | 杀一个 rank<br/>杀一个副本组 |
| [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) | 慢卡与错卡演练 | 拖慢一个 rank<br/>篡改一个梯度 |
| [《训练稳定性》](/training-stability-loss-spikes.html) | 稳定性信号 | 数值信号记录<br/>注入一个坏 batch |
| [《训练数据管线》](/training-data-pipeline-sample-to-token.html) | 数据管线核对 | 杀掉再恢复，样本序列要一样 |
| [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) | 指标面板与值班手册 | 三层指标<br/>告警规则<br/>hang 演练 |

Table: 训练账本项目在各篇的部分

十四篇走完，读者手上有三样东西：

1. 一个能对任意模型与集群规格给出显存、通信量与 MFU 预期的计算器；
2. 一份在 8 卡上验证过、并有外推依据的训练配置；
3. 一套包含 checkpoint、故障恢复、数值监控和告警的运行方案。

它不是一个千卡任务，但它是接手一个千卡任务时需要带的全部东西。

与它平行的源码阅读线：

| 篇 | 项目 | 文件 |
|---|---|---|
| [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) | Megatron-LM | `megatron/training/theoretical_memory_usage.py`<br/>各层的 `estimate_flops()` |
| [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html) | PyTorch | `torch/distributed/fsdp/_fully_shard/`<br/>`torch/distributed/tensor/parallel/`<br/>`torch/distributed/pipelining/schedules.py` |
| [《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html) | Megatron-LM | `megatron/core/parallel_state.py`<br/>`megatron/core/tensor_parallel/`<br/>`megatron/core/pipeline_parallel/`<br/>`megatron/core/distributed/`<br/>`megatron/core/optimizer/distrib_optimizer.py` |
| [《DeepSpeed》](/deepspeed-architecture-and-source-guide.html) | DeepSpeed | `deepspeed/runtime/engine.py`<br/>`deepspeed/runtime/zero/stage_1_and_2.py`<br/>`deepspeed/runtime/zero/stage3.py`<br/>`deepspeed/runtime/zero/partition_parameters.py`<br/>`deepspeed/runtime/pipe/` |
| [《torchtitan》](/torchtitan-architecture-and-source-guide.html) | torchtitan | `torchtitan/train.py`<br/>`torchtitan/trainer.py`<br/>`torchtitan/training_engine.py`<br/>`torchtitan/distributed/parallelism_context.py`<br/>`torchtitan/distributed/{fsdp,pipeline_parallel}.py`<br/>`torchtitan/models/base/sharding.py`<br/>`torchtitan/models/common/decoder_sharding.py` |
| [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html) | PyTorch | `torch/utils/checkpoint.py` |
| | torchtitan | `torchtitan/distributed/{activation_remat,activation_offload}.py` |
| [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html) | Megatron-LM | `megatron/core/pipeline_parallel/schedules.py`<br/>`megatron/core/tensor_parallel/` |
| | torchtitan | `torchtitan/distributed/local_compile.py` |
| [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) | PyTorch | `torch/distributed/checkpoint/{state_dict_saver,planner,filesystem,resharding,staging}.py` |
| | Megatron-LM | `megatron/core/dist_checkpointing/`<br/>`megatron/training/checkpointing.py` |
| | torchtitan | `torchtitan/components/checkpointer/` |
| [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html) | PyTorch | `torch/distributed/run.py`<br/>`torch/distributed/elastic/agent/server/`<br/>`torch/distributed/elastic/rendezvous/` |
| | torchft | `torchft/manager.py`<br/>`torchft/process_group.py` |
| | Megatron-LM | `megatron/training/ft_integration.py` |
| [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) | Megatron-LM | `megatron/core/rerun_state_machine.py` |
| [《训练稳定性》](/training-stability-loss-spikes.html) | Megatron-LM | `megatron/core/optimizer/clip_grads.py` |
| [《训练数据管线》](/training-data-pipeline-sample-to-token.html) | Megatron-LM | `megatron/core/datasets/{indexed_dataset,blended_dataset,gpt_dataset}.py` |
| | torchtitan | `torchtitan/components/data/` |
| [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) | PyTorch | `torch/distributed/flight_recorder/` |
| | Megatron-LM | `megatron/core/timers.py` |
| | torchtitan | `torchtitan/observability/metrics.py` |

Table: 各篇平行的源码阅读线


## 前置要求与说明

### 前置要求

- 会用 PyTorch 写完整的训练循环：模型、优化器、学习率调度、混合精度（`torch.autocast`、bf16）；
- 用过 `DistributedDataParallel`，知道 `torchrun` 怎么启动多进程、rank 与 world size 是什么、进程组是什么；
- 知道 all-reduce、all-gather、reduce-scatter、all-to-all 的语义（不要求了解实现）；
- 了解 Transformer decoder 的结构：embedding、注意力、MLP、LayerNorm 各有什么参数；
- 能读 Python 源码，能用 `torch.profiler` 或 Nsight Systems 看时间线；
- 至少一台 8 卡 GPU 机器（Ampere 或更新）用于实践；千卡级的内容以计算外推和公开数据为主。

不要求：

- 用过 Megatron-LM、DeepSpeed 或 torchtitan；
- 有千卡任务的运维经验；
- 了解 NCCL 内部或 CUDA 编程。

### 框架与版本基线

- PyTorch **v2.16.0**（2026-12 发布）；它是 torchtitan v0.5.0 对齐并验证的版本，推理类系列用的是 vLLM 固定的 v2.14.0；重点使用 FSDP2（`fully_shard`）、DTensor、`torch.distributed.checkpoint`、`torch.distributed.pipelining`、torchrun 与 Flight Recorder；
- Megatron-LM 以 **Megatron Core 0.21.0**（`core_v0.21.0`，2026-12 发布）为准，源码路径以 `megatron/core/` 与 `megatron/training/` 为主；参数名和默认值变化较快，正文随文标注；
- DeepSpeed 以 **v0.20.4**（2026-12 发布）为准，源码路径以 `deepspeed/runtime/` 为主；
- torchtitan 以 **v0.5.0** 为准、torchft 以 **v0.3.1** 为准（torchft 官方只测到 PyTorch 2.15，和 2.16 的组合没有官方验证）；
- NVIDIA Resiliency Extension 以 **v0.7.1**（2026-11 发布）为准；
- 硬件以 **H100 SXM（80 GB HBM3，BF16 dense 约 989 TFLOPS）** 为默认分析对象，节点内 8 卡 NVLink、节点间 InfiniBand；给出的公开 MFU 与故障数字均注明来源（Megatron-LM 论文、PaLM 论文、Llama 3 论文），实测会因集群与版本而异。

### 关于"千卡"

正文中的"千卡"指 1024 张 GPU 量级（128 节点 × 8 卡），这是当前 dense 模型预训练的常见规模；万卡级的任务在方法上与之相同，差别在故障率再高一个量级、通信拓扑更复杂，正文会在相关位置标注。


## 章节目录

1. [训练任务的状态解剖：显存账与 MFU](/training-state-anatomy-memory-and-mfu.html)
2. [并行策略全景：每种并行切的是哪种状态](/parallelism-strategies-which-state-to-shard.html)
3. [Megatron-LM：按模型结构切的架构与源码导读](/megatron-lm-architecture-and-source-guide.html)
4. [DeepSpeed：从优化器状态切起的架构与源码导读](/deepspeed-architecture-and-source-guide.html)
5. [torchtitan：用 PyTorch 原生原语组合并行的架构与源码导读](/torchtitan-architecture-and-source-guide.html)
6. [三个框架对比：Megatron-LM、DeepSpeed 与 torchtitan](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)
7. [千卡配置与调优（上）：并行度怎样一步步算出来](/thousand-gpu-configuration-deriving-parallelism.html)
8. [千卡配置与调优（下）：缺的 MFU 怎样找回来](/thousand-gpu-tuning-finding-lost-mfu.html)
9. [分布式 checkpoint：格式、异步保存与重分片恢复](/distributed-checkpoint-format-async-save-and-resharding.html)
10. [容错与弹性（上）：训练停了，怎样最快恢复](/fault-tolerance-fast-recovery.html)
11. [容错与弹性（下）：训练没停，怎样找出慢的卡和算错的卡](/fault-tolerance-stragglers-and-silent-corruption.html)
12. [训练稳定性：loss 跳了，怎样归因和处置](/training-stability-loss-spikes.html)
13. [训练数据管线：一个样本号怎样变成 token](/training-data-pipeline-sample-to-token.html)
14. [长时训练的可观测与运维](/long-running-training-observability-and-operations.html)
15. [系列总结与通关自测](/large-scale-training-series-recap-and-self-test.html)


## 最终目标

读完这套系列之后，面对任何一个大规模训练任务——无论是自己配的、别人交接的、还是出了问题要接手排查的——读者应该能够回答：

| 问题 | 答案在哪一篇的哪一章 |
|---|---|
| 每张卡上放了哪些状态、多少字节？ | [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的[「混合精度的字节账：16 与 18」](/training-state-anatomy-memory-and-mfu.html#三混合精度的字节账16-与-18) |
| 每个 step 走了多少通信、走哪条链路？ | [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的[「组合：多维并行与 Llama 3 405B」](/parallelism-strategies-which-state-to-shard.html#七组合多维并行与-llama-3-405b) |
| 这个框架把参数与优化器状态存在哪里？ | [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)的[「分片在内存里长什么样」](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html#二分片在内存里长什么样) |
| 并行度和 micro-batch 怎么定？MFU 应该是多少？ | [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)的[「定并行度」](/thousand-gpu-configuration-deriving-parallelism.html#三定并行度tp--pp--dp--cp)与[「预期 MFU」](/thousand-gpu-configuration-deriving-parallelism.html#六预期-mfu七项各留多少) |
| 实际 MFU 差在哪一项？ | [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)的[「七项各在时间线上什么样」](/thousand-gpu-tuning-finding-lost-mfu.html#二七项各在时间线上什么样) |
| checkpoint 多久存一次？换卡数能不能加载？ | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的[「多久存一次」](/distributed-checkpoint-format-async-save-and-resharding.html#三多久存一次)与[「换了卡数怎样读回」](/distributed-checkpoint-format-async-save-and-resharding.html#六换了卡数怎样读回) |
| 坏一张卡会损失多少时间？怎么缩短？ | [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)的[「一次故障丢多少训练时间」](/fault-tolerance-fast-recovery.html#二一次故障丢多少训练时间) |
| 哪张卡慢了，哪张卡算错了？ | [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)的[「慢的卡：定位是谁、为什么慢」](/fault-tolerance-stragglers-and-silent-corruption.html#三慢的卡定位是谁为什么慢)与[「算错的卡：重跑一遍，分清三种原因」](/fault-tolerance-stragglers-and-silent-corruption.html#五算错的卡重跑一遍分清三种原因) |
| loss 跳了，回退到哪一步、跳过哪些数据？ | [《训练稳定性》](/training-stability-loss-spikes.html)的[「处置：裁剪、跳过、回退、改配置」](/training-stability-loss-spikes.html#五处置裁剪跳过回退改配置) |
| 重启之后，数据从哪个样本接上？ | [《训练数据管线》](/training-data-pipeline-sample-to-token.html)的[「怎样精确恢复」](/training-data-pipeline-sample-to-token.html#六怎样精确恢复) |
| 卡住了或变慢了，值班时按什么顺序查？ | [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)的[「停住」](/long-running-training-observability-and-operations.html#四停住找到缺席的那个-rank)与[「变慢」](/long-running-training-observability-and-operations.html#五变慢step-从-12-秒变成-40-秒) |

Table: 读完大规模训练系列后应能回答的问题

最终目标是三种能力：

1. **配置能力**：给定模型与集群规格，算出显存、通信量与 MFU 预期，做出并行与 checkpoint 配置，并解释每个决定的理由；
2. **诊断能力**：面对 MFU 偏低、step 时间抖动、hang、loss spike，用信号与数字而不是猜测定位原因；
3. **运维能力**：为一个持续数周的训练任务设计 checkpoint、容错、监控与告警方案，让它在硬件持续出故障的前提下把有效训练时间维持在 90% 以上。

这是 AI-Infra 引擎层里"训练"这一半的全部：把模型、kernel 与通信组织成一个能跑一个月不倒的系统。

[^q0]: 三个问题是三种工程。**怎么配**（静态资源规划）：先算显存账——每参数 16 字节的训练状态 + 激活，决定 ZeRO / FSDP 分片与 TP / PP / DP / EP 的组合（TP 不出节点、PP 跨节点、DP 最外层），再选框架（Megatron-LM / DeepSpeed / torchtitan）。**怎么跑满**（性能工程）：目标是 MFU 40% 以上，手段是通信与计算重叠（梯度桶、PP 的 1F1B / interleaved、EP 的 all-to-all 隐藏）、激活重算与 offload 的取舍、数据加载不拖后腿、用 profiler 找 bubble。**怎么跑一个月不倒**（可靠性工程）：按单卡约 5 万小时坏一次算，1024 卡约两天一次故障、16K 卡约 3 小时一次；靠分布式 checkpoint（间隔由 Young 公式定，存储慢时用异步保存）、故障检测与自动替换节点、弹性重启、loss spike 的回滚与跳 batch、以及监控（梯度范数、吞吐、NCCL 超时）。系列按这三类分篇。
[^q1]: 参数与优化器状态每参数 16 字节，70B 是 1.13 TB，至少要 15 张 80 GB 的卡才放得下；激活每层 2.28 GB（标准块）或 2.72 GB（Llama 的块）；每个 token 449 GFLOP，1024 张卡跑 4M token 最快 1.86 s。详见[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)。
[^q2]: DP 和 ZeRO-1 每个 step 传 $$2N$$ 个元素，ZeRO-3 / FSDP 把参数也切开，每个 micro-batch 传 $$3N$$，都可以和计算重叠，能走节点间链路。TP 切矩阵，传的是激活，量大又难重叠，要留在节点内。CP 切序列，传 K、V；PP 按层切，通信最少，代价是气泡；EP 切专家，每层一次来回的 all-to-all。详见[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)。
[^q3]: 完整的 bf16 参数常驻在一段连续 buffer 里，从不释放；梯度在最后一个 micro-batch 里逐 bucket 归约；fp32 主副本按区间切开，每张卡只存自己那 $$1/N_d$$。详见[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)。
[^q4]: 平时只有 $$1/N_d$$ 的碎片 `ds_tensor`；算到某一层之前由 hook 拼回完整参数，近期不再用就释放；fp32 主副本也只有 $$1/N_d$$。详见[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)。
[^q5]: 常驻的只有 fp32 分片，它就是主副本；每层算之前转成 bf16 并拼回完整参数，算完释放，前向、反向各一次。详见[《torchtitan》](/torchtitan-architecture-and-source-guide.html)。
[^q6]: 8 路数据并行、默认设置下，Megatron 每卡常驻 7.5 字节 / 参数，另两家 2 字节，差在完整的 bf16 参数和 fp32 梯度留不留。通信一遍是 6、6、8 字节 / 参数，Megatron 每个 step 一遍，另两家每个 micro-batch 一遍。模型不能改写选 DeepSpeed；放得下、要跑得最快选 Megatron；要切参数或者常改并行策略选 torchtitan。详见[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)。
[^q7]: TP 8、PP 4（每个 stage 交错成 4 块）、DP 32、CP 1，micro-batch 取 1 条序列，每个 step 16 个。每卡 54.6 GB，不需要重计算。七项预算相加约 48%，留出余量后目标 42%，即 4.43 s。详见[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)。
[^q8]: 构造的例子里，通信没藏住、CPU 发射、kernel 效率和重计算这几项配置问题占约 7 个点，慢卡约 2 个点，气泡和数据等待各约半个点。先修配置，再查硬件，最后才动并行结构。详见[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)。
[^q9]: 看存储的聚合带宽：每卡只写约 350 MB，500 GB/s–1 TB/s 时停 6–11 s，100 GB/s 时约一分钟。异步写让训练只等拷贝，代价是主机内存里多一份、两次保存不能重叠。15 个节点能直接加载，因为磁盘上记的是每一块在完整张量里的位置；global batch 和数据位置要另外处理。详见[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)。
[^q10]: 16K 卡、保存停顿 10 s 时，崩溃约 11 分钟、hang 约 21 分钟。保存要停几分钟，先缩短保存停顿；已经是十秒量级，hang 不到故障的一半先缩短重启，超过一半先缩短检测。详见[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)。
[^q11]: 比计算时间，不比 step 时间：慢的 rank 计算长、等待短。算错了就用同样的数据和随机数重跑：同一张卡再算结果变了，是偶尔算错；换一张卡才变，是原来那张卡坏；都不变，查数据和配置。详见[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)。
[^q12]: 看 loss 之外的曲线：param norm、max attention logit、各 rank 的最大 loss、grad norm、梯度里零的个数，各对应一种成因，再用重跑确认。PaLM 的经验是回退约 100 步，跳过 200–500 个 batch；查到了具体的坏 batch，只跳那几步。详见[《训练稳定性》](/training-stability-loss-spikes.html)。
[^q13]: 按权重选来源，查三张索引表，得到文档片段，按字节偏移读出 token，再切给各个 rank。checkpoint 里存「训练已用掉的样本数」：Megatron 存一个全局整数，换卡数也能接上；torchtitan 按 DP rank 存迭代器状态，换了 DP 数会报错。详见[《训练数据管线》](/training-data-pipeline-sample-to-token.html)。
[^q14]: 采三层：任务层看最近一步完成的时刻和 MFU，进程层看每个 rank 的计算时间，硬件层看时钟、XID 和链路错误；没人处理就会一直损失 GPU 小时的才叫醒人。停住了，把各 rank 的通信记录按序号对齐，第一个对不上的地方就是缺席的那次。变慢了，先问是少数 rank 还是全体：少数查那几张卡，全体依次查数据、CPU 侧、网络。详见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)。
