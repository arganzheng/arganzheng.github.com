---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（12）：分布式 PyTorch（上）——DDP 与 FSDP2：计算不切开"
subtitle: "Distributed PyTorch, Part 1: DDP and FSDP2, the Computation Stays Whole"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-02-21
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

本系列前面各篇都在一张卡上。换成一个 80 亿参数的模型，一张卡就不够了：每个参数是 fp32，占 4 字节；它的梯度 4 字节；Adam 还要给它存 m、v 两个量，各 4 字节。合计 16 字节，8.03 × 10⁹ 个参数就是 128.5 GB，激活值还没算，而一张 H100 只有 80 GB 显存。模型小一些、放得下的时候，又常常嫌一张卡算得慢。

这两种情况都要加卡。加卡之后的问题是：

> **多卡怎样算出和单卡一样的梯度？参数放不下时怎样切？通信能不能藏在计算后面？[^q0]**

本文按下面这条线来回答：

> **每种并行策略，都是对训练中的五类状态（数据、参数、梯度、优化器状态、激活值）各自做一个决定：复制还是分片。每个决定对应一种集合通信原语和一个通信时机；所有决定加起来，决定了显存占用和通信量。**

分布式的内容分上、下两篇。本文是上篇，讲**计算不切开**的两种策略：DDP 和 FSDP2。每条样本仍然在一张卡上从头算到尾，卡与卡之间传的是梯度和参数。下篇[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)讲**计算也切开**的四种策略：TP、PP、CP、EP，一条样本要几张卡合作才能算完。

全文用同一个 2 行 4 列的小矩阵 W 做例子，从 DDP 一直跟到 FSDP2，每一步的数字都可以手算。

## 一、总览：为什么需要多卡

### 1. 两篇共同的问题与分工

上、下两篇一起回答一个问题：**把一个模型的训练放到多张卡上，数据、参数、梯度、优化器状态、激活值各放在哪，卡与卡之间要传什么？**

两篇的分界是**一条样本的计算切不切开**。上篇不切：每条样本在一张卡上从头算到尾，分到各张卡上的是数据和状态。下篇切开：一条样本要几张卡合作才能算完。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：分布式 PyTorch 两篇的主线：上篇（蓝色）计算不切开，下篇（灰色）把计算也切开
flowchart TB
    subgraph UP["上篇：计算不切开，一条样本在一张卡上算完"]
        direction TB
        A1["<b>通信底座</b><br/>• 进程组与集合通信原语<br/>• 一次通信要多久"]
        A2["<b>DDP</b><br/>• 只把数据分给各张卡<br/>• 传梯度：加快训练，不省显存"]
        A3["<b>DTensor 与 FSDP2</b><br/>• 写明一个 Tensor 怎样分在多张卡上<br/>• 参数、梯度、优化器状态各存 1/N，用前凑齐"]
        A4["<b>运行时与案例</b><br/>• 启动、checkpoint、排错<br/>• 从 8 卡扩到 4 机"]
        A1 -->|"最简单的用法：只同步梯度"| A2
        A2 -->|"状态太大，一张卡放不下"| A3
        A3 -->|"真正跑起来"| A4
    end
    subgraph DOWN["下篇：计算也切开，一条样本要几张卡合作"]
        direction TB
        B1["<b>四种切法</b><br/>• TP：切一层内部<br/>• PP：切层与层之间<br/>• CP：切序列<br/>• EP：切 expert"]
        B2["<b>组合与选择</b><br/>• 多维 mesh 把几种切法叠起来<br/>• 按什么顺序选"]
        B3["<b>案例</b><br/>• 70B 模型<br/>• 128k 序列"]
        B1 -->|"几种一起用"| B2
        B2 -->|"拿真实规模算一遍"| B3
    end
    A3 -->|"一层太大、层数太多、序列太长、expert 太多"| B1
    classDef on fill:#dbeafe,stroke:#1d4ed8,stroke-width:3px,color:#222
    classDef off fill:#f3f4f6,stroke:#9ca3af,color:#6b7280
    class A1,A2,A3,A4 on
    class B1,B2,B3 off
```

| 篇 | 计算 | 策略 | 回答什么 |
|---|---|---|---|
| 上篇（本篇） | 不切开 | DDP、FSDP2 | 多卡怎样算出和单卡一样的梯度<br/>参数放不下时怎样分到各张卡上<br/>通信能不能藏在计算后面 |
| [下篇](/pytorch-distributed-tp-pp-cp-and-ep.html) | 切开 | TP、PP、CP、EP | 一层太大、层数太多、序列太长、expert 太多，各切哪里<br/>切开之后卡与卡之间传什么<br/>几种切法怎样组合 |

Table: 上、下两篇各回答什么

### 2. 两个极限

单卡训练有两个独立的上限：

- **吞吐极限**：GPU 已经饱和，每秒处理的样本数到顶，训练时间只能靠加卡缩短；
- **容量极限**：模型状态加激活值超过显存，一张卡根本放不下。

两个极限需要不同的解法。吞吐极限只需要**更多的卡各算一部分数据**，模型本身不用动；容量极限则必须**把模型状态或计算切开放到多张卡上**。前者是数据并行，后者是各种形式的模型并行。真实的大模型训练两个极限同时碰到，所以两类策略要组合使用。

### 3. 五类状态，两种选择

一次训练 step 涉及五类状态：数据、参数、梯度、优化器状态、激活值。对每一类，多卡训练都要回答同一个问题：每张卡持有完整的一份（**复制**），还是只持有 1/N（**分片**）。这里 **N 表示参与某个并行维度的进程数**（只有一个维度时就是总进程数 world size），**P 表示模型参数量**（个数，乘以每参数字节数才是字节）：

| 状态 | 大小 | 复制的含义 | 分片的含义 |
|---|---|---|---|
| 数据（一个 batch） | ∝ batch | 每卡算同样的数据，无意义 | 每卡算不同的 1/N，这是"并行"的来源 |
| 参数 | P | 每卡一份完整模型 | 每卡持有 1/N；用时凑齐（FSDP），或不凑齐、连计算一起切开（TP / PP / EP） |
| 梯度 | P | 每卡各算一份，必须同步 | 每卡只保留自己负责的 1/N |
| 优化器状态 | 2P（Adam 的 m、v） | 每卡各自更新，结果相同 | 每卡只更新自己负责的 1/N 参数 |
| 激活值 | ∝ batch × 序列长度 × hidden × 层数 | 每卡持有自己那份数据的激活 | 按序列或按 hidden 维切开 |

Table: 五类训练状态的复制与分片含义

复制和分片各有代价，而且代价刚好互补（分片的两种用法见下一节）：

| 决定 | 显存 | 通信 |
|---|---|---|
| 复制 | N 份 | 需要让 N 份保持一致 → 同步（all-reduce） |
| 分片 | 1/N | 先凑齐再算 → 聚合（all-gather）、用完再分发（reduce-scatter）<br/>计算也切开 → 不聚合，rank 之间传部分结果（激活值） |

Table: 复制与分片各自的显存与通信含义

> [!NOTE] 五类状态与「显存四块」的对应
> 按显存归属分块时，常说的四块是权重、梯度与优化器状态、激活、KV cache。这里换了一种分法，按「并行时能不能独立决定复制还是分片」来分：
>
> - 梯度和优化器状态在 ZeRO 里分开决定，所以拆成两类；
> - KV cache 只有推理才有，不在训练的五类里；
> - 数据占的显存很少，但它决定每张卡看什么，所以单列。

> [!NOTE] Java 经验参照：副本与分库分表
> 这两种选择和后端存储的两种扩展方式是同一个结构：加副本，每个节点一份完整数据，写入要同步到所有副本，扩的是吞吐而不是容量；分库分表，每个节点只有 1/N，扩的是容量，代价是跨分片查询：要么先把数据聚到一处再算，要么每个分片各自算完、只汇总结果（scatter-gather）。下一节的两种用法就是这两种查询方式。不同之处在于同步的频率：训练里每个 step 都要同步或聚合一次，而且是全体参与的集合通信，没有「异步复制、最终一致」这一档。

于是每个"复制还是分片"的决定，都同时决定了三件事：**这类状态占多少显存、需要哪种通信原语、通信发生在 step 的哪个时刻**。这就是本文的主线。

### 4. 计算切不切：两种用法的差别

「复制还是分片」说的是状态**存**在哪。状态分片之后还有第二个问题：用它做计算时，**计算本身切不切**。上下两篇就按这个问题分开：

![DDP、FSDP2 与 TP、PP、CP、EP 对五类状态的决定：上篇计算不切开，下篇计算也切开](/img/in-post/pytorch-distributed-ddp-and-fsdp2-map.svg)

**说明**：

- **上篇（高亮）**：DDP 只分片数据；FSDP2 把参数、梯度、优化器状态也分片。两者的「一条样本」一列相同：在一张卡上算完。
- **下篇**：四种策略的「一条样本」都要 4 张卡合作，所以 rank 之间传的变成激活值。TP 和 PP 组里各 rank 处理同一份数据，所以「数据」一列是满的。

同样是把参数分片，两类做法的差别列在下表：

| 对比项 | 先凑齐再算 | 计算也切开 |
|---|---|---|
| 代表 | ZeRO-3 / FSDP | TP、PP、CP、EP |
| 计算时的分片 | 用前 all_gather 成完整的一份，用完释放 | 一直是分片，不凑齐 |
| 每个 rank 执行的计算 | 完整的一层，和单卡时一样 | 一层的一部分（TP）<br/>一部分层（PP）<br/>序列的一段（CP）<br/>一部分 expert（EP） |
| 一条样本的一次前向 | 在一个 rank 上算完 | 要多个 rank 合作才算完 |
| rank 之间传什么 | 参数、梯度 | 激活值：各 rank 算出的部分结果 |
| 单层必须放进一张卡 | 是 | 否 |
| 通常的叫法 | 数据并行 | 模型并行 |

Table: 分片状态的两种用法：先凑齐再算与计算也切开

FSDP 的名字是 Fully Sharded **Data Parallel**：它分片的是状态的存储，计算没有切，所以和 DDP 一样属于数据并行。TP / PP / CP / EP 才是把一次前向拆到多张卡上。

**例子**：一个 Linear 层 y = xW，W 是 2 行 4 列，N = 2。

![同一个 Linear 层 y = xW：FSDP 先凑齐再算，TP 列并行把计算也切开](/img/in-post/pytorch-distributed-training-gather-vs-split.svg)

**说明**：

1. **FSDP**：两个 rank 各存 W 的一行。算这一层之前做一次 all_gather，两边都有了完整的 W；rank 0 用自己的输入 x_a = [1, 1] 算出 [6, 8, 10, 12]，rank 1 用自己的输入 x_b = [1, 0] 算出 [1, 2, 3, 4]。两个输出各自完整，互不相干。算完后各自丢掉收来的那一行。
2. **TP 列并行**：两个 rank 各存 W 的两列，不做 all_gather。两边拿同一个输入 x = [1, 1]，rank 0 算出 [6, 8]，rank 1 算出 [10, 12]，各是输出的一半，拼起来才是 [6, 8, 10, 12]。完整的 W 从头到尾没有在任何一张卡上出现过。

这个区别决定了两类策略各自解决什么问题：

- 先凑齐再算，省的是**静态显存**（参数、梯度、优化器状态），代价是每层多一次参数的 all_gather；单层的完整参数和它的激活值仍然要放进一张卡。
- 计算也切开，才能处理**单层就放不下**或**一条序列的激活值就放不下**的情况；代价是通信落在前向的关键路径上，下一步计算要等它。

后面各章继续用这个 W 和 x_a、x_b。

### 5. 本篇的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本文主线：通信底座 → DDP → DTensor 与 DeviceMesh → ZeRO 与 FSDP2 → 运行时 → 案例
flowchart TB
    C2["<b>通信底座（第二章）</b><br/>• 进程、rank 与进程组<br/>• 集合通信原语<br/>• ring all_reduce 与通信成本<br/>• 通信也是异步的"]
    C3["<b>DDP（第三章）</b><br/>• 只分片数据，同步梯度<br/>• Reducer 把通信藏进反向<br/>• 梯度累积、未使用的参数、不等长输入"]
    C4["<b>DTensor 与 DeviceMesh（第四章）</b><br/>• Shard、Replicate、Partial 各装什么<br/>• redistribute 时发生哪种通信<br/>• matmul 怎样推出结果的摆放"]
    C5["<b>ZeRO 与 FSDP2（第五章）</b><br/>• 三级分片各省什么<br/>• 凑齐、计算、归约、更新<br/>• 包多大一块、prefetch、HSDP"]
    C6["<b>运行时（第六章）</b><br/>• torchrun、数据切分、checkpoint<br/>• hang 怎么查<br/>• 加卡后没有变快怎么查"]
    C7["<b>案例：8 卡到 4 机（第七章）</b><br/>• 1B 模型，8 卡 DDP<br/>• 8B 模型，8 卡 FSDP2<br/>• 8B 模型，32 卡 FSDP2 与 HSDP"]
    C2 -- "最简单的用法：只同步梯度" --> C3
    C3 -- "想把状态也切开，要先能描述「切成什么样」" --> C4
    C4 -- "用它描述每一份参数" --> C5
    C5 -- "真正启动和排错" --> C6
    C6 -- "串成一次扩容" --> C7
    classDef comm fill:#fde7c8,stroke:#c98a00,color:#222
    classDef strat fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef ops fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef case fill:#f4f4f4,stroke:#888,color:#222
    class C2 comm
    class C3,C4,C5 strat
    class C6 ops
    class C7 case
```

**说明**：

- **通信底座**：同一份脚本起 N 个进程，按进程组参加集合通信；每种原语的耗时可以用 α + β 模型估算，通信同样是异步的（[第二章](#二通信底座进程进程组与集合通信)）。
- **DDP**：复制模型、切分数据，Reducer 按桶在反向过程中 all_reduce 梯度；它提高吞吐，不省显存（[第三章](#三ddp复制模型切分数据同步梯度)）。
- **DTensor 与 DeviceMesh**：PyTorch 用它们写明一个 Tensor 在多张卡上怎样摆放，摆放方式一变就发生一次通信（[第四章](#四dtensor-与-devicemesh一个-tensor-怎样放在多张卡上)）。
- **ZeRO 与 FSDP2**：参数、梯度、优化器状态都分片，每层用前 all_gather、用后 reduce_scatter，计算本身不切（[第五章](#五zero-与-fsdp2把状态也分片)）。
- **运行时**：`torchrun` 启动、数据切分与随机性、分片 checkpoint、hang 和扩展效率的排查（[第六章](#六运行时启动数据checkpoint-与排错)）。
- **案例**：从公开的模型和硬件规格出发，推算 1B 模型用 DDP、8B 模型用 FSDP2、再扩到 4 机时的显存和时间下界（[第七章](#七案例8-卡到-4-机)）。

这些部件在一次训练里是这样接起来的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：分布式训练的运行链：从 torchrun 起进程到集合通信与链路
flowchart TB
    LAUNCH["<b>torchrun（第六章）</b><br/>• 每台机器起 nproc_per_node 个进程<br/>• 设 RANK / LOCAL_RANK / WORLD_SIZE"]
    RANKS["<b>N 个 rank 进程（第二章）</b><br/>• 同一份脚本起 N 次（SPMD），各绑一张 GPU<br/>• 各自持有五类状态的副本或分片"]
    MESH["<b>进程组与 DeviceMesh（第二、四章）</b><br/>• init_process_group 建默认组<br/>• DeviceMesh 按维度切出子组"]
    PG["<b>ProcessGroupNCCL（第二章）</b><br/>• 集合通信原语变成 NCCL 的通信 Kernel<br/>• 异步发起时在通信 Stream 上执行，返回 Work 句柄"]
    WIRE["<b>链路：NVLink / InfiniBand（第二章）</b><br/>• 带宽决定通信能否藏进计算"]
    OPS["<b>运行时（第六章）</b><br/>• DistributedSampler 切数据<br/>• DCP 存分片 checkpoint<br/>• Flight Recorder 查 hang"]
    LAUNCH --> RANKS --> MESH
    MESH -- "DDP、FSDP2 在这里发起集合通信（第三、五章）" --> PG
    PG --> WIRE
    RANKS -. "喂数据 / 存盘 / 排障" .-> OPS
    classDef comm fill:#fde68a,stroke:#b45309;
    class PG,WIRE comm;
```

- **torchrun**：启动器。在每台机器上起 `nproc_per_node` 个进程，用环境变量告诉每个进程它的 rank；进程失败时整体重启。
- **rank 进程**：同一份脚本被启动 N 次，得到 N 个进程，每个进程有一个编号（rank），各绑一张 GPU。进程之间没有主从，谁也不调度谁；训练的五类状态就存在这些进程各自的 GPU 上。
- **进程组与 DeviceMesh**：集合通信的参与者名单。默认组含全部 rank，`DeviceMesh` 把 rank 排成多维网格，每一维是一组子进程组。
- **ProcessGroupNCCL**：通信后端。策略发出的 `all_reduce`、`all_gather`、`reduce_scatter` 等在这里变成 GPU 上的 NCCL Kernel；异步发起时跑在独立的通信 Stream 上，调用方拿到 `Work` 句柄。
- **链路**：节点内 NVLink，节点间 InfiniBand。通信量除以带宽，再与计算时间比较，决定一种配置能否接近线性扩展。
- **运行时**：`DistributedSampler` 让各 rank 看到不同的数据，DCP 保存分片状态及其布局，Flight Recorder 记录每次集合通信，用于排查 hang。

### 6. 符号约定

后文的显存和通信量计算反复用到以下符号：

- **P**：模型参数量（个）。bf16 参数占 2P 字节，fp32 占 4P 字节；Adam + 混合精度的静态状态共 16P 字节（fp32 参数、梯度、m、v 各 4 字节，与[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的口径相同）
- **N**：某个并行维度上的进程数（并行度）；只有一个维度时等于 world size
- **B**：每个进程一次处理的序列数（per-rank batch）
- **S**：序列长度（token 数）
- **H**：hidden 维度
- **L**：Transformer 层数
- **α, β**：一次通信的固定延迟、单位字节的传输时间（β = 1/带宽），见第二章「成本模型：α + β 与 Ring」

一个 Transformer 层的激活值是 B × S × H 的若干倍，倍数由层内结构决定（第七章会数出来），所以「激活值」在公式里都写成 ∝ B·S·H。

### 7. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 通信底座 | SPMD、进程组与后端、集合通信原语、成本模型、通信也是异步的 |
| 三 | DDP | 只分片数据、Reducer、显存与通信账、三种使用上的细节 |
| 四 | DTensor 与 DeviceMesh | 三种 Placement、redistribute、matmul 的摆放推导 |
| 五 | ZeRO 与 FSDP2 | 三级分片、六步数值例子、分片单元、prefetch、HSDP |
| 六 | 运行时 | `torchrun`、数据切分、checkpoint、hang 与扩展效率的排查 |
| 七 | 案例：8 卡到 4 机 | 1B 用 DDP，8B 用 FSDP2，再扩到 32 卡 |
| 八 | 本文小结 | |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、通信底座：进程、进程组与集合通信

### 1. SPMD 执行模型

PyTorch 分布式训练采用 **SPMD**（Single Program, Multiple Data，一份程序、多份数据）模型：**同一份 Python 脚本被启动 N 次，成为 N 个独立进程，每个进程绑定一张 GPU**。没有 master 进程调度 worker，没有中心节点持有全局状态；每个进程执行相同的代码，只是处理的数据不同、持有的状态分片不同。

几个基本概念：

| 概念 | 含义 | 取值 | 谁给的 |
|---|---|---|---|
| Node | 一台机器 | | |
| World Size | 进程总数 | 节点数 × 每节点进程数 | `torchrun` 设环境变量 `WORLD_SIZE` |
| Rank | 进程的全局编号，唯一标识一个进程 | 整数，0 ~ World Size − 1 | `torchrun` 设环境变量 `RANK` |
| Local Rank | 进程在**本机内**的编号 | 整数，0 ~ 每节点进程数 − 1 | `torchrun` 设环境变量 `LOCAL_RANK` |

Table: SPMD 的四个基本概念

Rank 用来在集合通信里指明「谁」，Local Rank 用来选**本机的哪张 GPU**。两者要分开，是因为多机时 Rank 不能当 GPU 编号用。以 2 台机器、每台 4 张卡为例：

| 机器 | `RANK` | `LOCAL_RANK` | 绑定的 GPU |
|---|---|---|---|
| node 0 | 0、1、2、3 | 0、1、2、3 | `cuda:0` ~ `cuda:3` |
| node 1 | 4、5、6、7 | 0、1、2、3 | `cuda:0` ~ `cuda:3` |

Table: 2 机 × 4 卡时每个进程的 RANK 与 LOCAL_RANK

node 1 上 Rank 为 5 的进程，本机只有 `cuda:0` ~ `cuda:3`，没有 `cuda:5`；它的 Local Rank 是 1，所以绑 `cuda:1`。单机时两个编号相等。`init_process_group` 不读 `LOCAL_RANK`，绑卡是脚本自己做的，见下面第 5、6 行。

一个最小的分布式脚本：

```python title="一个最小的分布式脚本"
import os, torch, torch.distributed as dist

# !ref spmd-init
dist.init_process_group(backend="nccl")             # 从环境变量读取 RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT
rank, world = dist.get_rank(), dist.get_world_size()
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

t = torch.ones(4, device="cuda") * rank             # 每个进程的数据不同
dist.all_reduce(t)                                  # 所有进程调用同一个集合通信
print(rank, t)                                      # 每个进程都得到 0+1+...+(world-1)

dist.destroy_process_group()
```

用 `torchrun --nproc_per_node=8 script.py` 启动，就会有 8 个进程运行这段代码。启动机制见第六章「启动：torchrun」。

[`init_process_group`](#spmd-init) 读的 `MASTER_ADDR` / `MASTER_PORT` 名字里有 master，但它不是调度 worker 的主进程。这个地址上跑的是一个 **TCPStore**：一个键值存储服务，开在 rank 0 所在的机器上，各 rank 作为客户端连上去。它的用途只有一个：让互不认识的进程**找到彼此**（rendezvous）。

- 各 rank 启动后都连到这个地址，确认 World Size 个进程到齐。
- 建立 NCCL 连接时，一个 rank 生成 `ncclUniqueId` 写进 TCPStore，其余 rank 读出来，据此加入同一个 NCCL communicator。

连接建好之后，梯度、参数、激活值都在 GPU 之间直接传，不经过 TCPStore；它也不分配任务、不持有模型状态。所以「没有 master」指的是训练过程没有主从，启动时仍然需要一个大家都知道的地址。

SPMD 的关键后果是：**代码中每一处集合通信，都必须被所有参与的进程以相同的顺序调用**。如果 rank 0 走了 `if` 分支多调用了一次 `all_reduce`，而其他 rank 没有，rank 0 会一直等待。这是分布式训练中最常见的 hang 成因，第六章「hang 怎么查」会讲怎样定位。

> [!NOTE] Java 经验参照：SPMD 与微服务
> 微服务所在的那种「分布式」和 SPMD 在几个基本假设上相反：
>
> | | 微服务 | SPMD 训练 |
> |---|---|---|
> | 角色 | 异构：gateway / order / payment 各跑各的代码 | 同构：N 个 rank 跑同一份脚本 |
> | 交互 | RPC，调用方与被调方两两请求-响应 | 集合通信，组内所有进程同时参与，每步对齐一次 |
> | 一致性 | 服务间通常是最终一致，靠幂等与补偿 | 每步强一致：DDP 下各 rank 的参数始终相同 |
> | 协调者 | 注册中心、配置中心常驻 | 没有；rendezvous 之后各 rank 对等 |
>
> Table: 微服务与 SPMD 训练的对照
>
> Java 生态里更接近 SPMD 的是 Spark / Flink 一个 stage 内的 task：同一段代码在所有分区上跑。区别是 Spark 有 driver 调度 task、失败的 task 可以单独重跑，SPMD 两样都没有。

### 2. 进程组与后端

`init_process_group` 创建**默认进程组**（World），包含所有进程。集合通信总是在某个进程组内进行；不指定 `group` 参数时用默认组。

进程组由**通信后端**实现：

| 后端 | 设备 | 用途 |
|---|---|---|
| **NCCL** | GPU | NVIDIA 集合通信库，GPU 训练的唯一实际选择；直接走 NVLink / PCIe / InfiniBand，数据不经过 CPU |
| **Gloo** | CPU（也支持 GPU 但慢） | CPU 训练、调试、以及少数需要在 CPU 上做的控制面通信（如 `monitored_barrier`） |
| **MPI** | 两者 | 需要自行编译，HPC 环境使用 |

Table: 进程组的通信后端

后端决定了原语的实现方式和性能，不影响 Python 层的语义。

**子进程组**让一部分进程单独通信，用 `dist.new_group` 创建：

```python title="dist.new_group 建子进程组"
group = dist.new_group(ranks=[0, 1, 2, 3])       # 必须所有进程都调用，即使自己不在组里
```

组一多，手工管理就容易出错。PyTorch 用 DeviceMesh 代替手工建组，见第四章。

### 3. 集合通信原语

#### 3.1 每种原语做什么

集合通信（Collective Communication）是所有并行策略的构件。和点对点通信（一个进程发给另一个）不同，集合通信由组内**所有进程同时参与**，每个进程贡献一部分输入、得到一部分输出。

以 4 个进程为例，每个进程持有一个数据块，方框表示该 rank 上的数据：

![集合通信原语：4 个 rank 的数据流](/img/in-post/pytorch-distributed-training-collectives.svg)

图里没有画的还有两种：

- `barrier`：只同步、不搬数据，所有人到齐后才继续。
- `send` / `recv`：点对点搬数据，一个 rank 发给另一个，不需要全组参与。

> [!NOTE] Java 经验参照：barrier 与 CyclicBarrier
> `dist.barrier()` 的语义与 `java.util.concurrent.CyclicBarrier.await()` 相同：所有参与者到齐才放行。区别是参与者是跨机器的进程而不是同一个 JVM 里的线程，所以「有人没来」时没有 `BrokenBarrierException` 通知其他人，只能靠超时发现。

对应的 API（`torch.distributed` 命名空间）：

```python title="对应的 torch.distributed API"
dist.broadcast(t, src=0)
dist.all_reduce(t, op=dist.ReduceOp.SUM)                  # 原地，op 可为 SUM / AVG / MAX / MIN / PRODUCT
dist.all_gather_single(out, t)                            # out.shape[0] == N * t.shape[0]
dist.reduce_scatter_single(out, t)                        # t.shape[0] == N * out.shape[0]
dist.all_to_all_single(out, t)
dist.barrier()
dist.send(t, dst=1);  dist.recv(t, src=0)
```

很多代码里写的是 `all_gather_into_tensor` 和 `reduce_scatter_tensor`：它们是 `all_gather_single`、`reduce_scatter_single` 的别名，参数相同，为兼容保留，新代码用 `_single` 结尾的名字。

对照上图，每个原语在并行策略中的用途：

| 原语 | 主线中的角色 | 用在哪 |
|---|---|---|
| broadcast | 让复制的状态初始一致 | DDP 构造时分发参数 |
| all_reduce | 让复制的状态保持一致 | DDP 同步梯度；TP（切一层内部）合并部分和 |
| all_gather | 把分片的状态临时凑齐 | FSDP 前向 / 反向前聚合参数 |
| reduce_scatter | 把完整结果分回各分片 | FSDP 反向后归约梯度 |
| all_to_all | 重新划分维度 | EP（切 expert）的 token 分发 |
| send / recv | 相邻 stage 传递 | PP（切层与层之间）；CP（切序列） |

Table: 集合通信原语在并行策略中的用途

表里的 TP、PP、CP、EP 在下篇展开，本文用到的是前四种。

> [!NOTE] Java 经验参照：集合通信与 Spark 的聚合、shuffle
> 用过 Spark 的读者可以这样对应数据流向：
>
> | 原语 | Spark 里数据流向相同的操作 |
> |---|---|
> | all_reduce | `reduce` 得到一个结果，再 `broadcast` 给所有 executor |
> | all_gather | `collect()` 拿到全部分区，再 `broadcast` 回去 |
> | all_to_all | shuffle：每个上游分区把第 i 段发给下游分区 i |
>
> Table: 集合通信原语与 Spark 操作的数据流向对应
>
> 对应的只是数据流向。Spark 的结果先回到 driver 再下发；集合通信没有 driver，数据在 rank 之间直接走 GPU 到 GPU 的链路，输入输出都是每个进程显存里的 Tensor。

#### 3.2 all_reduce 可以拆成两半

有一个恒等式后文会反复用到：

> **all_reduce = reduce_scatter + all_gather**

先做 reduce_scatter，每个 rank 得到归约结果的 1/N；再做 all_gather，把这 N 个 1/N 拼起来，每个 rank 都有完整的归约结果。

DDP 和 FSDP 的差别可以用它说清楚：**DDP 用 all_reduce 同步梯度，每个 rank 拿到完整的梯度；FSDP 只做 reduce_scatter 那一半，每个 rank 只留下自己负责的 1/N**。NCCL 的 Ring all_reduce 内部也正是先后做这两半，下一节用数字走一遍。

### 4. 成本模型：α + β 与 Ring

#### 4.1 一次传输要多久

一次点对点传输的时间用 **α + β 模型**近似：

```text title="α + β 模型"
T(n) = α + β · n        α：延迟（固定开销，微秒级）    β：每字节传输时间 = 1 / 带宽    n：字节数
```

小消息由 α 主导，大消息由 β·n 主导。**消息越小越浪费，所以要把小消息合并成大消息**：DDP 把梯度攒成桶再发（第三章），FSDP 的分片单元不能太小（第五章），都是这个原因。

#### 4.2 Ring all_reduce 分步走一遍

集合通信的成本取决于算法。最常用的 **Ring** 算法把 N 个进程排成环，每个进程只和左右邻居通信。设 N = 4，每个 rank 的数据切成 a、b、c、d 四块。前半程是 reduce_scatter：每一步每个 rank 把一块发给右邻（rank 3 的右邻是 rank 0），同时收左邻发来的一块，累加到自己那份上。第 s 步 rank i 发的是块 (i−s) mod 4，也就是上一步刚累加完的那块：

| rank | 初始 | 第 1 步 | 第 2 步 | 第 3 步（结束） |
|---|---|---|---|---|
| rank 0 | a₀ b₀ c₀ d₀ | 发 d₀ → rank 1<br/>收 c₃：c₀+c₃ | 发 c₀+c₃ → rank 1<br/>收 b₂+b₃：b₀+b₂+b₃ | 发 b₀+b₂+b₃ → rank 1<br/>收 a₁+a₂+a₃：持有 **Σa** |
| rank 1 | a₁ b₁ c₁ d₁ | 发 a₁ → rank 2<br/>收 d₀：d₀+d₁ | 发 d₀+d₁ → rank 2<br/>收 c₀+c₃：c₀+c₁+c₃ | 发 c₀+c₁+c₃ → rank 2<br/>收 b₀+b₂+b₃：持有 **Σb** |
| rank 2 | a₂ b₂ c₂ d₂ | 发 b₂ → rank 3<br/>收 a₁：a₁+a₂ | 发 a₁+a₂ → rank 3<br/>收 d₀+d₁：d₀+d₁+d₂ | 发 d₀+d₁+d₂ → rank 3<br/>收 c₀+c₁+c₃：持有 **Σc** |
| rank 3 | a₃ b₃ c₃ d₃ | 发 c₃ → rank 0<br/>收 b₂：b₂+b₃ | 发 b₂+b₃ → rank 0<br/>收 a₁+a₂：a₁+a₂+a₃ | 发 a₁+a₂+a₃ → rank 0<br/>收 d₀+d₁+d₂：持有 **Σd** |

Table: Ring all-reduce 的 reduce_scatter 阶段：N=4 逐步

N−1 步后，每个 rank 持有**一块**的完整归约结果，这正是 reduce_scatter 的输出。再做 N−1 步 all_gather（同样的环，只传递不累加），每个 rank 就有全部四块的归约结果。

**例子**：四个 rank 的数据分别是 [1, 2, 3, 4]、[5, 6, 7, 8]、[1, 0, 2, 1]、[3, 2, 0, 1]，按列相加应得 [10, 10, 12, 14]。

![4 个 rank 上 ring all_reduce 的数值过程：前三步边传边加，后三步只传递](/img/in-post/pytorch-distributed-ddp-and-fsdp2-ring-cells.svg)

**说明**：

1. **第 1 步**：rank 1 把块 a 的 5 发给 rank 2，rank 2 算出 1 + 5 = 6。同一时刻其余三个 rank 也各发一块，四条链路都在用。
2. **第 2 步**：rank 2 把 6 发给 rank 3，得 3 + 6 = 9。
3. **第 3 步**：rank 3 把 9 发给 rank 0，得 1 + 9 = 10，即 1 + 5 + 1 + 3。这时 rank 0 有完整的 Σa，rank 1、2、3 分别有完整的 Σb、Σc、Σd。
4. **再传 3 步**：四个完整的块沿环转一圈，每个 rank 都得到 [10, 10, 12, 14]。

#### 4.3 总成本与进程数的关系

对大小为 n 字节的数据，成本是：

```text title="Ring all_reduce 的成本"
reduce_scatter 阶段    N-1 步，每步每个 rank 发送并接收 n/N 字节
all_gather 阶段        N-1 步，每步每个 rank 发送并接收 n/N 字节

all_reduce 总时间  ≈ 2(N-1) · α  +  2 · (N-1)/N · β · n
```

带宽项 `2(N-1)/N · β · n` 在 N 很大时趋近 `2βn`，**几乎不随进程数增长**。例子里 N = 4，每个 rank 共发送 6 次，每次 n/4，合计 1.5n。单独的 all_gather 和 reduce_scatter 各是它的一半。

本文后面写「通信量」时用两个口径，会分别注明：

- **逻辑量**：交给原语的完整数据的大小，all_reduce 按 2 倍计（两半各一次）；
- **ring 收发量**：每个 rank 实际发送的字节数，是逻辑量的 (N−1)/N，接收量相同。

> [!NOTE] NCCL 还有哪些算法和协议
> 延迟项 `2(N-1)α` 随 N 线性增长，卡数多或消息小时 Ring 不再合适，NCCL 会换别的算法：
>
> - **Tree**：双二叉树，延迟 O(log N)，带宽略低；
> - **NVLS**：Hopper 起 NVSwitch 可以在交换机内做归约，GPU 只需发一次、收一次；
> - **CollNet**：把 Tree / NVLS 与 IB 交换机的 SHARP 归约结合，用于跨节点。
>
> NCCL 还按消息大小选择**协议**：`LL`（8 字节数据加标志位一起发，延迟最低）、`LL128`（128 字节粒度，兼顾延迟与带宽）、`Simple`（大块传输，带宽最高）。算法和协议都由 NCCL 根据拓扑和消息大小自动选，`NCCL_ALGO` / `NCCL_PROTO` 可以强制指定，通常只用于基准实验。

#### 4.4 带宽由链路决定

- **NVLink（节点内 GPU 间，H100）**：双向合计 900 GB/s，即单向 450 GB/s
- **PCIe Gen5 x16**：单向约 64 GB/s；GPU 与 CPU、或没有 NVLink 的 GPU 之间
- **InfiniBand NDR（节点间，每张网卡）**：400 Gb/s，即单向 50 GB/s；一台 8 卡机器通常配 8 张网卡，每 GPU 一张
- **以太网 100 GbE**：单向约 12 GB/s

按每张 GPU 分到的带宽算，**节点内是节点间的 9 倍**。所以多机训练要先想好哪种通信留在节点内，第五章的 HSDP 就是这样设计的。

跨节点的环并不只用一张网卡。NCCL 会同时建几条环（日志里叫 channel），把数据分摊到各条环上，每条从不同的网卡出节点。8 张网卡都用上时，跨节点这一段的总带宽是单向 8 × 50 = 400 GB/s，接近节点内的 450；如果只有一张网卡，就只剩 50。

`nccl-tests` 报告两个带宽：**algbw**（算法带宽）= 数据量 / 时间，是用户视角的速度；**busbw**（总线带宽）= algbw × 2(N−1)/N（all_reduce 时），换算成链路实际承载的流量，用来和硬件规格比较。看 busbw 接近 NVLink 或 IB 的标称值，说明通信库和硬件都正常；看 algbw 才知道自己的 all_reduce 要多久。

### 5. 通信也是异步的

#### 5.1 通信也是 GPU 上的 Kernel

**Kernel** 在本系列里指 CUDA Kernel：一个由 CPU 提交、在 GPU 上执行的函数。它不是 ATen 算子：算子是 CPU 侧的函数，`torch.matmul` 这样一次算子调用，最后一步才是向 GPU 提交一个或几个 Kernel（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)里的 Kernel launch）。多卡训练的进程里，Kernel 按来源分成两类：

| 对比项 | 计算 Kernel | 通信 Kernel |
|---|---|---|
| 谁提交 | ATen 算子：矩阵乘、逐元素运算、归一化等 | NCCL：`dist.all_reduce` 等集合通信被调用时 |
| 做什么 | 读写本卡显存里的 Tensor，算出结果 | 把本卡 Tensor 的数据送给其他 rank，接收对方送来的数据<br/>归约类原语边收边做加法 |
| 排在哪条 Stream | 计算 Stream | 异步发起（`async_op=True`）：PyTorch 为通信另建的 Stream<br/>同步发起：当前 Stream |
| Profiler 里的名字 | 各算子自己的 Kernel 名 | `ncclDevKernel_` 开头 |

Table: 计算 Kernel 与通信 Kernel

所以 [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)建立的异步模型在这里延伸：**NCCL 的集合通信也是 GPU 上的 Kernel**，异步发起时运行在 PyTorch 为通信专门创建的 CUDA Stream 上，与计算 Stream 并行。

> [!NOTE] Profiler 里通信 Kernel 的名字
> 通信 Kernel 和集合通信原语不是一一对应。以 PyTorch v2.16.0 的 CUDA wheel 所依赖的 NCCL 2.32.3 为例（`src/device/generate.py`）：
>
> - **归约类**（all_reduce、reduce_scatter）：按原语、数据类型、算法（Ring 或 Tree）各生成一个，名字如 `ncclDevKernel_AllReduce_f32_RING`，即 fp32 的 all_reduce。求和、求最大值等归约运算不分开生成，用的是同一个 Kernel。
> - **不归约的**（all_gather、broadcast）：只搬数据，名字里没有运算和类型，如 `ncclDevKernel_AllGather_RING`。
> - **send / recv**：共用 `ncclDevKernel_SendRecv`。
> - **all_to_all**：没有专门生成的 Kernel。各 rank 等长切分时，PyTorch 调 `ncclAlltoAll`（NCCL 2.28 起提供）；切分不等长时，PyTorch 自己发一组 `ncclSend` / `ncclRecv`，Profiler 里看到的是 `ncclDevKernel_SendRecv`。
> - **其余组合**：走通用的 `ncclDevKernel_Generic`。
>
> 名字末尾的 `RING` 只说明这个 Kernel 为哪种算法做了特化：除了 Tree，其余算法都借用 `RING` 的 Kernel，所以不能单凭名字判断这次通信走的算法和协议。

#### 5.2 wait() 等的是谁

```python title="async_op=True：通信在后台进行"
work = dist.all_reduce(t, async_op=True)     # 立即返回 Work 句柄，通信在后台进行
...                                          # 这里可以继续提交计算 Kernel
work.wait()                                  # 让当前 Stream 等待通信完成（是 Stream 间的依赖，不阻塞 CPU）
```

这三行代码涉及三个执行者：CPU 线程、计算 Stream、NCCL 通信 Stream。它们在同一条时间轴上的关系如下图：

![async_op=True：CPU 线程、compute stream、NCCL stream 的时间线](/img/in-post/pytorch-distributed-training-async-op-timeline.svg)

1. CPU 把 layer L 的反向 kernel 提交到 compute stream。
2. CPU 调 `all_reduce(t, async_op=True)`，立即拿到 Work 句柄，CPU 不阻塞；NCCL stream 上的 kernel 先等 layer L 把 t 算完。
3. CPU 提交 layer L-1 的反向 kernel。之后两条 stream 同时在 GPU 上跑：compute stream 算 layer L-1（占用 SM），NCCL stream 跑 `ncclDevKernel_AllReduce`（占用网络 / 拷贝引擎）。
4. CPU 调 `work.wait()`，同样立即返回。它只是让 compute stream 等 NCCL stream 上的一个事件。
5. CPU 提交依赖 t 的后续 kernel。它排在等待之后，事件完成、t 可用时才开始执行。

`async_op=False`（默认）时，NCCL 后端不用通信 Stream，直接把通信 Kernel 排进当前 Stream（`nccl2/ProcessGroupNCCLUtils.cpp` 的 `getOperationStream`）。效果与异步发起后立刻 `wait()` 相同：后面的计算排在通信之后，通信与计算没有重叠，但 CPU 仍然**不**阻塞。真正的 CPU 阻塞只发生在 `.item()`、`synchronize()` 这类[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讨论过的同步点。

> [!NOTE] Java 经验参照：Work 与 CompletableFuture
> `Work` 的角色像 `CompletableFuture`：发起异步操作时拿到句柄，之后再要求「完成后才继续」。但 `CompletableFuture.join()` 阻塞的是调用它的 Java 线程；NCCL 后端的 `work.wait()` 默认只在 GPU 上登记「计算 Stream 等通信 Stream 的一个事件」，Python 线程立即往下走。所以在 `wait()` 前后用 `time.time()` 计时量不出通信耗时，要看 Profiler 的 GPU 时间线。

#### 5.3 什么时候重叠得了

有了异步发起，反向传播还在算前面几层的梯度时，后面几层的梯度已经可以在通信 Stream 上做 all_reduce。两条 Stream 主要占用 GPU 的不同资源：计算用 SM，通信用网络和拷贝引擎。DDP 的桶（第三章）和 FSDP 的 prefetch（第五章）都靠它把通信藏在计算后面。

有两个限制：

- **通信 Kernel 也占用少量 SM**：NCCL 用一部分 SM 做数据搬运和归约，重叠期间计算会慢一些；
- **换一条 Stream 不等于重叠**：如果下一步计算**依赖**通信结果，再多的 Stream 也只能等。要重叠，就得让通信的输出不是紧接着那步计算的输入。

## 三、DDP：复制模型，切分数据，同步梯度

### 1. 只分片数据

`DistributedDataParallel` 是最简单的并行策略，五类状态的决定是：

| 状态 | 决定 | 说明 |
|---|---|---|
| 数据 | 分片 | 每个 rank 处理 batch 的 1/N |
| 参数 | 复制 | |
| 梯度 | 复制 | 各自算，然后 all_reduce 求平均，使所有 rank 的梯度一致 |
| 优化器状态 | 复制 | 各自更新，因为梯度一致、初始参数一致，更新后参数仍一致 |
| 激活值 | 各自 | 随本 rank 的数据 |

Table: DDP 对五类状态的决定

数学上，N 个 rank 各算 batch/N 个样本的梯度再取平均，与单卡算整个 batch 的梯度等价，条件有三个：

- loss 对样本取平均；
- 各 rank 的样本数相同；
- 模型里没有 BatchNorm 这类跨样本计算的层。

满足时，DDP 训练等同于用 N 倍 batch 的单卡训练（浮点归约顺序的差异除外），学习率等超参数应按大 batch 调整。

**例子**：两个 rank 都存着完整的 W。rank 0 的样本是 x_a = [1, 1]，rank 1 的样本是 x_b = [1, 0]；每个 rank 的 loss 取输出 y = xW 的各元素之和。

![DDP 一步的梯度：两个 rank 各算各的，all_reduce 取平均后完全相同](/img/in-post/pytorch-distributed-ddp-and-fsdp2-grad-average.svg)

**说明**：

- **各自的梯度**：loss 是输出之和，所以 ∂L/∂W 的第 k 行每个元素都等于 x 的第 k 个分量。rank 0 得到 [[1,1,1,1], [1,1,1,1]]，rank 1 得到 [[1,1,1,1], [0,0,0,0]]。
- **取平均**：第一行 (1 + 1) / 2 = 1，第二行 (1 + 0) / 2 = 0.5。
- **与单卡对照**：一张卡同时算 x_a、x_b 两条样本、loss 取两条的平均，得到的梯度也是 [[1,1,1,1], [0.5,0.5,0.5,0.5]]。

换成 DDP 的 API，训练循环和单卡几乎一样，梯度同步藏在 `backward()` 里：

```python title="DDP 的用法"
from torch.nn.parallel import DistributedDataParallel as DDP

model = Block(...).cuda(local_rank)
model = DDP(model, device_ids=[local_rank])           # 构造时从 rank 0 broadcast 参数，保证初始一致
optimizer = torch.optim.AdamW(model.parameters())

for x in loader:                                       # loader 用 DistributedSampler 切分数据（第六章）
    loss = model(x).pow(2).mean()
    loss.backward()                                    # 反向过程中 DDP 自动 all_reduce 梯度
    optimizer.step()                                   # 每个 rank 各自更新，结果一致
    optimizer.zero_grad()
```

### 2. Reducer：把 all_reduce 藏进反向

DDP 的核心组件是 C++ 实现的 **Reducer**。它在构造时给每个参数注册一个 autograd hook（`grad_accumulator->add_post_hook`，挂在[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)里计算图末端那个把梯度累积进 `.grad` 的节点 `AccumulateGrad` 上，节点执行完后调用），当某个参数的梯度在反向中算完，hook 通知 Reducer。

如果每个参数算完就单独 all_reduce，会有几百到几千次小消息，时间都花在固定延迟 α 上。Reducer 把参数分成**桶（Bucket）**，`bucket_cap_mb` 默认 25，即每桶 25 MiB；一个桶内所有参数的梯度都就位后，对整个桶发起一次异步 all_reduce：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：Reducer 把 all_reduce 藏进反向：梯度 hook 通知 Reducer，桶满即对整个桶发起一次异步 all_reduce
flowchart TB
    subgraph grads["反向传播：梯度按 layer 4 → 1 的顺序陆续就位"]
        G4["<b>grad(layer 4)</b><br/>AccumulateGrad post hook"]
        G3["<b>grad(layer 3)</b><br/>AccumulateGrad post hook"]
        G2["<b>grad(layer 2)</b><br/>AccumulateGrad post hook"]
        G1["<b>grad(layer 1)</b><br/>AccumulateGrad post hook"]
    end
    subgraph buckets["Reducer 的桶：按梯度就位顺序划分，显式传 bucket_cap_mb=25 时每桶 ≈ 25 MiB"]
        B0["<b>bucket 0</b><br/>layer 4 + layer 3 的梯度（连续内存）"]
        B1["<b>bucket 1</b><br/>layer 2 + layer 1 的梯度（连续内存）"]
    end
    G4 -- "hook 通知 Reducer" --> B0
    G3 -- "hook 通知 Reducer" --> B0
    G2 -- "hook 通知 Reducer" --> B1
    G1 -- "hook 通知 Reducer" --> B1
    B0 -- "桶内参数全部就位" --> AR0["<b>异步 all_reduce(bucket 0)</b><br/>• 在通信 Stream 上执行<br/>• 与 layer 2、1 的反向计算重叠"]
    B1 -- "桶内参数全部就位" --> AR1["<b>异步 all_reduce(bucket 1)</b><br/>• 在通信 Stream 上执行<br/>• 最后一个桶，无法重叠"]
    AR0 --> W["<b>backward() 返回前</b><br/>• 等待所有桶完成<br/>• 归约结果就在桶内存里（gradient_as_bucket_view）"]
    AR1 --> W
    classDef comm fill:#fde68a,stroke:#b45309;
    classDef bucket fill:#dbeafe,stroke:#1d4ed8;
    class AR0,AR1 comm;
    class B0,B1 bucket;
```

在时间轴上展开就是：

![Reducer 的时间轴：桶就位即发起 all_reduce](/img/in-post/pytorch-distributed-training-reducer-timeline.svg)

反向是从最后一层往前算的，所以桶按梯度就位的顺序划分，让最先算完梯度的参数落在第一个桶。具体怎样分桶，取决于处在哪个阶段：

| 情形 | 桶怎样划分 |
|---|---|
| 默认配置，第一次迭代 | 不切分：上限是 `sys.maxsize`（`_ddp_init_helper`），同 dtype、同设备的参数都在一个桶里，全部就位才归约；同时记录实际的就位顺序 |
| 默认配置，第二次迭代起 | 前向之前按记录的顺序和 `bucket_cap_mb` 重建一次（`rebuild_buckets`）；没有显式传 `bucket_cap_mb` 时首桶上限是 1 MiB，让第一次通信早点开始 |
| `find_unused_parameters=True` 且没开 `static_graph` | 从构造起就按参数注册顺序的**逆序**分桶，之后不重建 |

Table: DDP 三种情形下的分桶方式

这就是 DDP 的「通信与计算重叠」：除最后一个桶外，通信都可以藏在反向计算之后。桶大小是权衡：桶越大，α 项越少，但第一个桶就位得越晚、最后一个桶露出来的越多。

Reducer 内部靠几张下标表找到每个参数在桶里的位置：

![Reducer 的参数定位表、Bucket 的字段与 gradient_as_bucket_view 的内存差别](/img/in-post/pytorch-distributed-training-reducer-buckets.svg)

**说明**（4 个参数，各 3276800 个 fp32 即 12.5 MiB，`bucket_cap_mb=25`，桶已按梯度就位顺序重建）：

- **两个下标就能定位**：layer 3 的参数下标是 2，`variable_locators_[2]` = `{0, 1}`，即 `buckets_[0]` 的第 1 项。桶里的 `variable_indices`、`offsets`、`lengths`、`bucket_views_in` 都用这个桶内序号。
- **`gradients` 是一块连续内存**：`bucket_views_in[i]` 是其中一段的视图，起点 `offsets[i]`，长度 `lengths[i]`，单位是元素个数。
- **`pending` 归零就发起 all_reduce**：归约的对象是整个 `gradients`。桶按桶号顺序发起，`buckets_[1]` 先就位也要等 `buckets_[0]`。
- **`gradient_as_bucket_view` 决定 `.grad` 指向哪里**：`False` 时是单独的内存，归约前后各拷一次；`True` 时就是桶里那一段，省一次拷贝和一份梯度显存。`.grad` 还不是视图时（例如第一次 backward，或被清成 `None` 之后），梯度先拷进桶，再让 `.grad` 指过去。

{% include anim.html name="pytorch-distributed-training-reducer-steps" title="DDP Reducer 中梯度逐个就位、pending 归零、按桶号顺序发 all_reduce 的逐步演示（缩小为 4 个参数、2 个桶、2 个 rank，layer 3 的梯度最后就位）" %}

### 3. 显存账与通信账

DDP 复制了参数、梯度和优化器状态，每个 rank 的静态显存与单卡相同，都是 16P 字节。8B 模型就是 128.5 GB，**无论多少张卡，DDP 都放不下**。它只解决吞吐极限；每卡的 batch 小了，激活值会少，静态部分一字节不少。

通信只有每 step 一次的梯度 all_reduce。fp32 梯度是 4P 字节，all_reduce 按 2 倍计，逻辑量 2 × 4P = 8P 字节；按元素个数说就是 2P。第五章讲 ZeRO 时会拿这个数作比较。

> [!NOTE] 带宽很小时压缩梯度：register_comm_hook
> DDP 允许替换桶的通信逻辑，hook 拿到整个桶的 Tensor，返回一个 Future：
>
> ```python
> from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
> model.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)   # 梯度转成 bf16 再归约，通信量减半
> ```
>
> bf16 的办法几乎不损失精度。带宽再小，例如跨数据中心或走以太网，可以用 PowerSGD：把梯度矩阵近似成两个小矩阵的乘积，只传这两个小矩阵。一个 1000 × 1000 的梯度有 100 万个数，取秩为 1 时只传 1000 + 1000 = 2000 个。代价是压缩有损，要确认精度还能接受：
>
> ```python
> from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook
> state = powerSGD_hook.PowerSGDState(
>     process_group=None,
>     matrix_approximation_rank=1,   # 秩越小，压缩得越多，误差越大
>     start_powerSGD_iter=1000,      # 前 1000 步照常归约，训练初期对梯度误差敏感
> )
> model.register_comm_hook(state, powerSGD_hook.powerSGD_hook)
> ```
>
> 一个 DDP 实例只能注册一个 hook，两种办法选一种。

### 4. 三种要小心的用法

三种情况都和 Reducer「等所有梯度就位、等所有 rank 到齐」的做法有关。

#### 4.1 梯度累积

如果每次 `backward()` 都同步，累积 4 次就通信 4 次。`no_sync()` 关闭中间几次的同步：

```python title="no_sync 做梯度累积"
import contextlib

for i, x in enumerate(loader):
    ctx = model.no_sync() if (i + 1) % 4 != 0 else contextlib.nullcontext()
    with ctx:
        (model(x).pow(2).mean() / 4).backward()       # 除以 4：累积的是平均；前 3 次只累积，不通信
    if (i + 1) % 4 == 0:
        optimizer.step(); optimizer.zero_grad()      # 第 4 次 backward 同步累积后的梯度
```

#### 4.2 未使用的参数

Reducer 等待桶内所有参数的梯度就位。如果某次前向有参数没参与计算（条件分支跳过了某个子模块），它的梯度不会来，所在的桶就不会发起 all_reduce。后果分两种：

- **所有 rank 跳过同一个参数**：这次 `backward()` 正常返回，但没发起的桶没有归约；下一次前向抛 `RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one.`。
- **各 rank 跳过的参数不同**：有的 rank 发起了归约，有的没有。拿两个进程、只有 rank 0 用到某个参数的情形来说：rank 0 停在第一次 `backward()` 里等 rank 1；rank 1 的第一次 `backward()` 正常返回，到下一次前向抛出上面的错误。

`find_unused_parameters=True` 让 DDP 在每次前向后遍历计算图，找出未使用的参数并标记为就位，代价是每步多一次图遍历。更好的做法是让模型结构不随输入变化；计算图每次都相同时，还可以用 `static_graph=True` 告诉 DDP，省掉这项检查。

#### 4.3 不等长的输入

各 rank 的数据量不同时，先跑完的 rank 退出循环，其他 rank 的 all_reduce 就等不到它。`Join` 上下文让先结束的 rank 继续参与「影子」集合通信，直到所有人结束：

```python title="Join 处理不等长输入"
from torch.distributed.algorithms.join import Join
with Join([model]):
    for x in loader: ...
```

更常见的做法是让 `DistributedSampler` 保证等长（第六章「数据切分与随机性」）。

> [!NOTE] DDP 与 BatchNorm、随机数、torch.compile 一起用时
> - **BatchNorm**：每个 rank 只看到自己的样本，统计量是局部的。`nn.SyncBatchNorm.convert_sync_batchnorm(model)` 让 BN 在前向时用 all_gather 收集各 rank 的均值、标准差倒数和样本数，合成全局统计量后再归一化。LayerNorm 按样本归一化，没有这个问题。
> - **随机数**：Dropout 等操作在各 rank 上应使用**不同**的随机数，参数初始化应**相同**。后者由 DDP 构造时的 broadcast 保证。
> - **torch.compile**：`torch.compile(DDP(model))` 时，Dynamo 的 DDPOptimizer 会在桶边界插入 graph break（见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。否则整张图的反向是一个整体，所有梯度同时就位，桶的重叠就失效了。

### 5. DDP 什么时候够用

模型能放进单卡、激活值也留有余量时，DDP 是首选：用法简单，通信只有梯度这一份，几乎没有额外的计算。放不下时，就要把参数、梯度和优化器状态也切开。切开之前，先要有一种写法，能说清一个 Tensor 切成了什么样、哪张卡拿着哪一块。

## 四、DTensor 与 DeviceMesh：一个 Tensor 怎样放在多张卡上

PyTorch 用三个对象描述「切成什么样」：

- **DeviceMesh**：参与的 rank 排成的网格；
- **Placement**：Tensor 在网格的某一维上怎样摆放；
- **DTensor**：一个逻辑上完整的 Tensor，由本地那一块数据、一个 mesh 和每个 mesh 维上的一个 Placement 组成。

FSDP2 的参数、下篇 TP 的参数、分布式 checkpoint 里存的东西，都是 DTensor。

### 1. DeviceMesh：把 rank 排成网格

设有 2 台机器、每台 8 张卡，希望「机器之间」和「机器之内」各做一种通信。用 DeviceMesh 把 16 个 rank 排成 2 行 8 列：

```python title="init_device_mesh 把进程按 2×8 网格组织"
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh("cuda", mesh_shape=(2, 8), mesh_dim_names=("node", "gpu"))
#   gpu  →   0  1  2  3  4  5  6  7
#   node ↓   8  9 10 11 12 13 14 15
mesh["gpu"].get_group()      # 本进程所在的那一行，如 rank 3 得到 {0..7}
mesh["node"].get_group()     # 本进程所在的那一列，如 rank 3 得到 {3, 11}
```

每一行、每一列都是一个子进程组，由 DeviceMesh 建好。`torchrun` 给同一台机器上的进程连续编号，`init_device_mesh` 又按 rank 顺序逐行填写，所以**最后一维自然落在同一台机器内**。

### 2. 三种 Placement：Shard、Replicate、Partial

先看最简单的一维网格：两个 rank，`init_device_mesh("cpu", (2,))`。同一个 W 有几种摆法：

![同一个 2×4 的 W 在两个 rank 上的四种摆法：Shard(0)、Shard(1)、Replicate、Partial](/img/in-post/pytorch-distributed-ddp-and-fsdp2-placements.svg)

**说明**：

- **`Shard(dim)`**：沿第 dim 维切开，每个 rank 存一段。`Shard(0)` 按行切，`Shard(1)` 按列切。
- **`Replicate()`**：每个 rank 存完整的一份。
- **`Partial()`**：每个 rank 存的形状是完整的，但值只是一个加数，所有 rank 的值**相加**才是真正的 W。它对应「梯度算完了、还没归约」的状态，例如上一章 all_reduce 之前的梯度。

四种摆法的 `shape` 都是 (2, 4)，因为 DTensor 的形状说的是逻辑上完整的那个 Tensor；`to_local()` 返回本 rank 实际存的那一块，`full_tensor()` 把它凑成完整的。下面这段不需要 GPU，用 `torchrun --nproc_per_node=2 dt.py` 就能跑：

```python title="dt.py：同一个 W 的四种摆法"
import torch, torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor

dist.init_process_group("gloo")
rank = dist.get_rank()
mesh = init_device_mesh("cpu", (2,))                       # 一维网格：[0, 1]
W = torch.tensor([[1., 2, 3, 4], [5, 6, 7, 8]])

row = distribute_tensor(W, mesh, [Shard(0)])               # 按行切：各存一行
col = distribute_tensor(W, mesh, [Shard(1)])               # 按列切：各存两列
rep = distribute_tensor(W, mesh, [Replicate()])            # 各存完整的一份
part = [[[1., 1, 1, 1], [2, 2, 2, 2]], [[0., 1, 2, 3], [3, 4, 5, 6]]]
par = DTensor.from_local(torch.tensor(part[rank]), mesh, [Partial()])   # 各存一份加数

for name, t in [("Shard(0)", row), ("Shard(1)", col), ("Replicate", rep), ("Partial", par)]:
    print(rank, name, tuple(t.shape), t.to_local().tolist())
    assert t.full_tensor().equal(W)                        # 凑齐后都是同一个 W
```

rank 1 打印的四行（两个进程的输出会交错）：

```text title="rank 1 的输出"
1 Shard(0) (2, 4) [[5.0, 6.0, 7.0, 8.0]]
1 Shard(1) (2, 4) [[3.0, 4.0], [7.0, 8.0]]
1 Replicate (2, 4) [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
1 Partial (2, 4) [[0.0, 1.0, 2.0, 3.0], [3.0, 4.0, 5.0, 6.0]]
```

网格有几维，就要写几个 Placement。在上面 2 × 8 的网格上写 `[Replicate(), Shard(0)]`，意思是「两台机器各有完整的一份，机器内部按行切给 8 张卡」。第五章的 HSDP 就是这种摆法。

### 3. redistribute：换一种摆法会发生哪种通信

`redistribute` 把一个 DTensor 从一种 Placement 换成另一种，逻辑上的值不变。换法不同，用到的集合通信也不同：

![W 的五种摆法转换：all_gather、all_to_all、all_reduce、reduce_scatter 和不通信](/img/in-post/pytorch-distributed-ddp-and-fsdp2-redistribute.svg)

| 从 | 到 | 通信 | 每个 rank 做的事 |
|---|---|---|---|
| `Shard(0)` | `Replicate()` | all_gather | 收齐全部行 |
| `Shard(0)` | `Shard(1)` | all_to_all | 把自己的行切成 N 段，第 i 段给 rank i |
| `Partial()` | `Replicate()` | all_reduce | 相加，每人拿全部 |
| `Partial()` | `Shard(0)` | reduce_scatter | 相加，每人只拿自己那一行 |
| `Replicate()` | `Shard(0)` | 无 | 从完整的一份里切下自己那一行 |

Table: redistribute 的五种转换与对应的集合通信

接着上面的脚本加两行，就能看到转换的结果：

```python title="接着 dt.py：换一种摆法"
print(rank, row.redistribute(mesh, [Shard(1)]).to_local().tolist())   # rank 0：[[1.0, 2.0], [5.0, 6.0]]
print(rank, par.redistribute(mesh, [Shard(0)]).to_local().tolist())   # rank 1：[[5.0, 6.0, 7.0, 8.0]]
```

第二章的恒等式在表里也能看到：`Partial → Replicate`（all_reduce）等于先 `Partial → Shard(0)`（reduce_scatter）再 `Shard(0) → Replicate`（all_gather）。

### 4. matmul：由输入的摆放推出输出的摆放

对 DTensor 做运算时，每个 rank 只用自己本地的那一块算，DTensor 负责推出「本地算出来的东西拼成什么」。以 Y = XW 为例，X 的形状记作 [m, k]，W 是 [k, n]，Y 是 [m, n]：

$$Y_{mn} = \sum_k X_{mk} W_{kn}$$

三个下标里选一个切开，就得到三种能直接在本地算的摆法：

| 切哪个下标 | X | W | Y | 为什么 |
|---|---|---|---|---|
| m（X 的行） | `Shard(0)` | `Replicate()` | `Shard(0)` | 每个 rank 算 Y 的几行，互不重叠 |
| n（W 的列） | `Replicate()` | `Shard(1)` | `Shard(1)` | 每个 rank 算 Y 的几列，互不重叠 |
| k（求和的下标） | `Shard(1)` | `Shard(0)` | `Partial()` | 每个 rank 只加了一部分 k，还要把各 rank 的结果相加 |

Table: Y = XW 的三种切法与输出的 Placement

把 x_a、x_b 摞成 X = [[1, 1], [1, 0]]，W 还是原来那个，三种切法的数值如下：

![X 乘 W 的三种切法：切 m、切 n、切 k 时两个 rank 各算什么](/img/in-post/pytorch-distributed-ddp-and-fsdp2-matmul-placement.svg)

**说明**：

- **切 m**：rank 0 拿第一行 [1, 1]，算出 [6, 8, 10, 12]；rank 1 拿第二行 [1, 0]，算出 [1, 2, 3, 4]。这就是 DDP 的前向。
- **切 n**：rank 0 用 W 的前两列，算出 Y 的前两列。这是下篇 TP 的列并行。
- **切 k**：rank 0 用 X 的第一列乘 W 的第一行，得到 [[1,2,3,4], [1,2,3,4]]；rank 1 得到 [[5,6,7,8], [0,0,0,0]]。相加是 [[6,8,10,12], [1,2,3,4]]，与前两种相同。这是下篇 TP 的行并行。

**反向也按同一条规则推**。W 的梯度是 Xᵀ 乘以 Y 的梯度，形状是 [k, m] 乘 [m, n]，这时 m 变成了求和的下标。DDP 切的正是 m，所以 W 的梯度推出来是 `Partial()`：每个 rank 手里只是自己那部分样本的贡献。接下来有两种选择：

- 转成 `Replicate()`，即 **all_reduce**：每个 rank 拿到完整的梯度，这是 DDP；
- 转成 `Shard(0)`，即 **reduce_scatter**：每个 rank 只留自己那几行的梯度，这是 FSDP。

（`Partial()` 默认按求和归约；DDP 和 FSDP 还要再除以 N，得到平均。）

> [!NOTE] 输入的摆放不在表里时
> 如果 X 和 W 的摆放凑不成上面任何一种，例如都是 `Shard(0)`，DTensor 会先对其中一个做 `redistribute`，换到某个合法的组合再算；有多种换法时，按估算的通信代价选便宜的。逐元素的算子也有类似的规则：两个 `Partial` 相加，结果仍是 `Partial`，不用通信；`relu(Partial)` 必须先归约成 `Replicate`，因为各加数分别取 relu 再相加，不等于和的 relu。

有了这套写法，FSDP2 可以用一句话说清楚：**参数平时是 `Shard(0)`，计算前换成 `Replicate()`，算出的梯度从 `Partial()` 换回 `Shard(0)`**。

## 五、ZeRO 与 FSDP2：把状态也分片

### 1. ZeRO 的三级分片

DDP 中的冗余显而易见：N 个 rank 持有 N 份完全相同的参数、梯度和优化器状态。**ZeRO**（Zero Redundancy Optimizer，DeepSpeed 提出）逐级消除这些冗余，每一级多分片一类状态：

![DDP 与 ZeRO 三级：4 个 rank 各存参数、梯度、优化器状态的哪几段](/img/in-post/pytorch-distributed-ddp-and-fsdp2-zero-cells.svg)

| 阶段 | 分片的状态 | 每 rank 静态显存（字节） | N=8 时 | 通信量（元素数） |
|---|---|---|---|---|
| DDP | 无 | 16P | 16P | 2P |
| **ZeRO-1** | 优化器状态 | 4P + 12P/N | 5.5P | 2P |
| **ZeRO-2** | + 梯度 | 2P + 14P/N | 3.75P | 2P |
| **ZeRO-3** | + 参数 | 16P/N | 2P | 3P |

Table: DDP 与 ZeRO 三级分片的显存与通信量

同样是 16 字节/参数，两种实现的拆法不同：

| 实现 | 参数 | 梯度 | fp32 主参数 | Adam 的 m、v | 合计（字节/参数） |
|---|---:|---:|---:|---:|---:|
| DeepSpeed / Megatron 式 | 2（bf16） | 2（bf16） | 4 | 8 | 16 |
| FSDP2（fp32 分片） | 4（fp32，本身就是主参数） | 4（fp32） | 无 | 8 | 16 |

Table: 16 字节/参数的两种拆法

图和表按第一种拆法算，优化器状态指 fp32 主参数 + m + v，共 12P。

每一级的逻辑：

- **ZeRO-1**：优化器状态是最大的一块（12P）。每个 rank 只负责更新 1/N 的参数，就只需要这 1/N 的优化器状态，以及这 1/N 参数的完整梯度，刚好是 reduce_scatter 的输出。更新之后再 all_gather，把新参数发给所有人。通信量 P + P = 2P，与 DDP 相同。
- **ZeRO-2**：既然只更新 1/N 的参数，其余 (N−1)/N 的梯度在 reduce_scatter 之后就没用了，可以立刻释放。梯度从 2P 降到 2P/N 字节，通信量不变。
- **ZeRO-3**：参数也分片。前向算到某一层时 all_gather 这层的完整参数，算完释放；反向再 all_gather 一次，算完梯度后 reduce_scatter。通信量 P + P + P = **3P**。

3P 对 2P 说的是**元素数**，字节数还要乘各自的 dtype。常见配置里参数用 bf16 传、梯度用 fp32 归约：

- ZeRO-3：2 × P × 2 + P × 4 = **8P 字节**；
- DDP 归约 fp32 梯度：2 × P × 4 = **8P 字节**。

两者相同。只有参数与梯度的 dtype 一样时，ZeRO-3 才多出 50%。

PyTorch 中 ZeRO-1 对应 `ZeroRedundancyOptimizer`（配合 DDP 使用），ZeRO-3 对应 **FSDP**（Fully Sharded Data Parallel）；FSDP 的 `reshard_after_forward=False` 接近 ZeRO-2（见「前向之后要不要释放完整参数」）。

### 2. FSDP2 的一步：凑齐、计算、归约、更新

FSDP 把模型分成若干**分片单元**，通常一个 Transformer block 是一个单元。每个单元在一步训练里经历下面的循环：

![分片单元在 step 中的状态循环](/img/in-post/pytorch-distributed-training-fsdp-unit-state-cycle.svg)

**例子**：把只有一个 W 的层交给 FSDP2。W 按 `Shard(0)` 分片，两个 rank 的样本和 loss 与第三章 DDP 的例子相同，学习率 0.1 的 SGD：

![FSDP2 一步的数值：W 从分片、凑齐、前向、反向、归约到更新](/img/in-post/pytorch-distributed-ddp-and-fsdp2-fsdp-steps.svg)

**说明**：

1. **平时**：rank 0 存 [1, 2, 3, 4]，rank 1 存 [5, 6, 7, 8]。
2. **all_gather**（`Shard(0) → Replicate()`）：两边都有了完整的 W。
3. **前向**：rank 0 算 [1, 1] × W = [6, 8, 10, 12]，rank 1 算 [1, 0] × W = [1, 2, 3, 4]。算完释放收来的完整 W。
4. **反向**：再 all_gather 一次 W，算出完整形状的梯度。rank 0 是两行全 1；rank 1 第一行全 1、第二行全 0。这时梯度的摆放是 `Partial()`。
5. **reduce_scatter**（`Partial() → Shard(0)`，取平均）：rank 0 只留第一行 (1 + 1) / 2 = 1，rank 1 只留第二行 (1 + 0) / 2 = 0.5。
6. **更新**：rank 0 得 1 − 0.1 × 1 = 0.9，依次为 [0.9, 1.9, 2.9, 3.9]；rank 1 得 5 − 0.1 × 0.5 = 4.95，依次为 [4.95, 5.95, 6.95, 7.95]。

与 DDP 对照：平均后的梯度同样是 [[1,1,1,1], [0.5,0.5,0.5,0.5]]，区别只在每个 rank 留下全部还是留下自己那一行。

模型有很多层时，这个循环逐层进行，任何时刻只有**一层**（prefetch 时两层）的完整参数在显存里。静态显存约为 16P/N 加上这一两层的完整参数，所以能训练超过单卡容量的模型。

### 3. fully_shard：给模型套上 FSDP2

#### 3.1 用法

FSDP2 的入口是 `fully_shard` 函数，对每个分片单元调用一次：

```python title="FSDP2：fully_shard 与 MixedPrecisionPolicy"
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh("cuda", (world_size,))
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

with torch.device("meta"):                             # 先在 meta 设备上构造，不分配真实内存
    model = Transformer(...)
for block in model.blocks:
    fully_shard(block, mesh=mesh, mp_policy=mp)        # 每个 block 是一个分片单元
fully_shard(model, mesh=mesh, mp_policy=mp)            # 根模块：处理 embedding、输出层等剩余参数
model.to_empty(device="cuda")                          # 分片后再分配：每卡只分配自己的 1/N
model.init_weights()                                   # 各 rank 初始化自己的分片（需要模型提供确定性初始化）

optimizer = torch.optim.AdamW(model.parameters())      # 参数已是 DTensor，优化器只更新本地分片
```

meta 设备上的 Tensor 只有形状、没有数据。如果先在 CPU 上造出完整模型再分片，8B 的 fp32 参数是 32 GB，8 个进程就要同时占用 257 GB 内存。

`fully_shard` 要自底向上调用：先 block，后根模块。根模块那一次管理不属于任何 block 的参数，即 embedding、最后的 norm 和输出投影。

#### 3.2 调用之后模型变成什么样

- **参数**：`module` 的每个参数被替换为 DTensor，默认沿第 0 维分片。`param.to_local()` 拿到本地分片，`param.full_tensor()` 触发 all_gather 得到完整参数。
- **hook**：前向 hook 负责 all_gather 和释放；反向 hook 负责 all_gather、释放和 reduce_scatter。
- **优化器**：分片后的梯度挂在 DTensor 参数的 `.grad` 上，优化器看到的就是普通的参数和梯度，只更新本地那一份。
- **模块**：`module` 还是原来的对象，`model.xxx` 的访问路径不变；只是 `type(module)` 变成动态生成的子类 `FSDP<原类名>`，多了 `set_*` 系列控制方法，`isinstance(module, 原类)` 仍成立。

all_gather 和 reduce_scatter 不排在计算 Stream 上，而是各有专用的 Stream（`_fsdp_param_group.py` 的 `FSDPCommContext`）：

- **all-gather copy-in Stream**：把本地分片拷进发送缓冲区；
- **all-gather Stream**：执行 all_gather；
- **reduce-scatter Stream**：执行 reduce_scatter；
- **all-reduce Stream**：只有 HSDP 用，做复制维上的 all_reduce。

#### 3.3 混合精度：参数以什么 dtype 存、以什么 dtype 传

上面代码里的 `MixedPrecisionPolicy` 管三个地方：

- **本地分片**：始终是 fp32，优化器在 fp32 上更新；
- **`param_dtype`**：all_gather 之前把 fp32 分片转成 bf16，通信量减半，计算也用 bf16；
- **`reduce_dtype`**：reduce_scatter 用的 dtype。不写时跟随参数梯度的 dtype，fp32 参数就用 fp32 归约。fp32 的累加误差小，代价是梯度的通信量比 bf16 多一倍。

它和[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)的 `autocast` 不同：`autocast` 在每个算子入口决定转不转 dtype，`MixedPrecisionPolicy` 在凑齐参数的时候就转好了。

> [!NOTE] FSDP1 与 FSDP2 的差别
> `FullyShardedDataParallel` 是第一代实现，新代码用 `fully_shard`。读旧代码时对照下表：
>
> | | FSDP2 | FSDP1 |
> |---|---|---|
> | 参数表示 | 逐参数 DTensor | FlatParameter（把一组参数拍平拼接） |
> | 模块类型 | 不变，无 wrapper | `FullyShardedDataParallel` 包装类 |
> | state_dict | 直接是 DTensor，无需特殊上下文 | 需要 `state_dict_type` 上下文切换 full / sharded / local |
> | 显存 | 确定性释放，峰值更低 | 依赖 recordStream，释放时机不确定 |
> | 灵活性 | 同一单元内可混合 frozen 参数、不同 dtype 参数 | FlatParameter 要求同 dtype、同 requires_grad |
>
> Table: FSDP2 与 FSDP1 的差别

### 4. 两个影响性能的选择

#### 4.1 一个分片单元包多大

| 分片单元 | 后果 |
|---|---|
| 太大（整个模型一个单元） | all_gather 一次拿到全部参数 → 峰值显存 = 完整模型，FSDP 失去意义 |
| 太小（每个 Linear 一个单元） | 通信碎成上千次小 all_gather → 被 α 项吃掉，无法重叠 |
| 合适（Transformer block） | 参数量足够大（几十 MB 以上），数量适中（几十个） |

Table: 分片单元粒度的三种选择

所以标准做法是每个 Transformer block 一个单元，再对根模块调用一次。

#### 4.2 前向之后要不要释放完整参数

`reshard_after_forward` 决定前向算完后，收来的完整参数是释放还是留到反向：

| `reshard_after_forward` | 行为 | 对应 |
|---|---|---|
| `None`（默认） | 非根模块按 `True`，根模块按 `False`：根模块的参数在反向一开始就要用，释放了马上又得收回来 | 见下两行 |
| `True` | 前向后释放，反向再 all_gather 一次 | ZeRO-3，通信 3P 个元素，显存最省 |
| `False` | 前向后保留到反向 | 接近 ZeRO-2，通信 2P 个元素，显存多 2P 字节（bf16 完整参数） |
| 整数 k | 前向后重新分片到 k 个 rank（而非 N） | 节点内保留、节点间释放的折中 |

Table: reshard_after_forward 的取值

### 5. prefetch：提前凑齐下一层

如果每层计算前才发起 all_gather，计算就要等它完成，通信完全露在外面。FSDP2 的做法是 **prefetch**：在计算第 i 层时，就在 all-gather Stream 上发起第 i+1 层的 all_gather。

![prefetch：all-gather 流提前一层](/img/in-post/pytorch-distributed-training-fsdp-prefetch-timeline.svg)

反向同理：算 layer i 的梯度时预取 layer i−1 的参数；layer i 的梯度一算完就交给 reduce-scatter 流，和前一层的反向重叠。

代价是显存中同时存在两层的完整参数。FSDP2 默认就有隐式 prefetch：前向靠 CPU 跑在 GPU 前面，下一层的 all_gather 在单独的 all-gather 流上提前发出；反向按本次前向记录的 post-forward 顺序倒着预取前一层（`_backward_prefetch`）。显式控制：

```python title="显式控制 forward/backward prefetch"
for i, block in enumerate(model.blocks):
    if i + 1 < len(model.blocks):
        block.set_modules_to_forward_prefetch([model.blocks[i + 1]])
    if i > 0:
        block.set_modules_to_backward_prefetch([model.blocks[i - 1]])
```

重叠是否真的发生，要在 Profiler 时间线里看通信 Kernel 是否与计算 Kernel 并排（第六章「加卡后没有变快怎么查」）。

### 6. 与梯度累积、torch.compile 一起用

梯度累积用 `set_requires_gradient_sync`，作用与 DDP 的 `no_sync()` 相同：

```python title="set_requires_gradient_sync 做梯度累积"
for i, x in enumerate(loader):
    model.set_requires_gradient_sync((i + 1) % 4 == 0)      # False：反向后不 reduce_scatter，梯度以完整形态累积在本地
    (model(x).pow(2).mean() / 4).backward()
    if (i + 1) % 4 == 0:
        optimizer.step(); optimizer.zero_grad()
```

不同步的那几步，梯度还没归约，必须以**完整**的形状留在本地，并按 `reduce_dtype` 存放。fp32 时每卡多出 4P × (N−1)/N 字节：8B 模型、8 卡是 32.1 × 7/8 = 28.1 GB。`set_reshard_after_backward(False)` 可以进一步在累积期间保留完整参数，省掉重复的 all_gather，用显存换通信。

与 `torch.compile` 组合时，**先编译每个 block，再 `fully_shard`**：FSDP2 的 hook 在模块边界，编译的图在 block 内部，不跨越通信。

> [!NOTE] 显存还不够时：CPUOffloadPolicy
> `fully_shard(block, mesh=mesh, offload_policy=CPUOffloadPolicy())` 把分片后的参数、梯度和优化器状态放到 CPU 内存，计算时才搬到 GPU，优化器在 CPU 上更新。GPU 上只剩激活值和当前层的参数；代价是每层参数要经过 PCIe 往返，单向 64 GB/s，比 NVLink 慢得多。通常只在显存不够、又不能加卡时使用。

### 7. 跨节点时的 HSDP

#### 7.1 FSDP 每步传多少

以 8B 模型、8 卡、参数 bf16、梯度 fp32 为例：

| 项 | 算式 | 结果 |
|---|---|---:|
| 两次 all_gather | 2 × 8.03e9 × 2 B | 32.1 GB |
| 一次 reduce_scatter | 8.03e9 × 4 B | 32.1 GB |
| 逻辑量 | 上两项之和 | 64.2 GB |
| 每 rank ring 收发 | 64.2 × 7/8 | 56.2 GB |
| NVLink 上的时间下界 | 56.2 GB ÷ 单向 450 GB/s | 125 ms |

Table: 8B 模型 8 卡 FSDP2 每步的通信量与时间下界

（根模块默认 `reshard_after_forward=False`，它的参数反向时不用再收一次，所以实际略少于表中的数。）

把 8 卡直接扩到 4 机 32 卡，每卡的 ring 收发量变成 64.2 × 31/32 = 62.2 GB，几乎没变，但环要跨节点。更麻烦的是时机：每一层的计算都要**等**这一层的参数从 31 个 rank 收齐，网络慢一点，前向和反向就都停下来等。

#### 7.2 HSDP：节点内分片，节点间复制

**HSDP**（Hybrid Sharded Data Parallel）用一个二维 mesh，让这两种通信分开走：

```python title="HSDP：2D mesh 分片加复制"
mesh = init_device_mesh("cuda", (num_nodes, gpus_per_node), mesh_dim_names=("replicate", "shard"))
fully_shard(block, mesh=mesh)    # 2D mesh：在 shard 维分片，在 replicate 维复制
```

以 4 节点 × 8 卡为例，这个 2D mesh 的排布和两类通信各走哪条链路：

![4 节点 × 8 卡的 2D mesh 排布与两类通信的链路](/img/in-post/pytorch-distributed-training-hsdp-2d-mesh.svg)

- shard 组 = 一行，如 {0..7}：参数在组内分片，all_gather / reduce_scatter 在行内进行，走 NVLink。
- replicate 组 = 一列，如 {0,8,16,24}：参数在各节点间复制，对自己持有的 1/8 梯度分片做 all_reduce，走 IB。

用第四章的写法，参数的摆放是 `[Replicate(), Shard(0)]`：同一份参数在两个 mesh 维上做了不同的决定。

8B 模型在 4 机 32 卡上，每个节点每步送出去的数据量（各卡之和）对比如下：

| 对比项 | 32 卡 FSDP | HSDP（4 × 8） |
|---|---|---|
| 跨节点传什么 | 参数和梯度 | 只有梯度 |
| 每个节点每步送出 | 62.2 GB（环上每一段都要流过这么多） | 8 × 2 × 3/4 × (32.1 / 8) = 48.2 GB |
| 计算要不要等跨节点通信 | 要：每层计算前等参数 | 不用：参数在节点内凑齐，梯度的归约可以和前面几层的反向重叠 |
| 每卡静态显存 | 16P / 32 = 4.0 GB | 16P / 8 = 16.1 GB |

Table: 32 卡 FSDP 与 HSDP 的跨节点通信和显存

跨节点的字节数只少了两成多，**HSDP 的主要好处是把计算必须等的参数 all_gather 留在节点内**。代价是每个节点持有完整的一份状态，每卡静态显存不再随节点数下降。

> [!NOTE] Java 经验参照：分片乘副本
> HSDP 的布局就是 Kafka 的 partition × replica、Elasticsearch 的 shard × replica：先分片解决容量，再给每个分片加副本。目的不同：存储系统加副本是为了可用性，一个副本挂了由另一个接替；HSDP 的副本是为了让更多的卡各算一份数据，任何一个 rank 挂掉整个作业照样要重启。

## 六、运行时：启动、数据、checkpoint 与排错

### 1. 启动：torchrun

SPMD 需要有人把同一脚本启动 N 次、告诉每个进程它的 rank、并让它们找到彼此。这就是 `torchrun`（`torch.distributed.run`）：

```bash title="torchrun 单机与多机启动"
# 单机 8 卡
torchrun --nproc_per_node=8 train.py

# 2 机 16 卡：两台机器执行同一条命令
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_id=job1 \
         --rdzv_backend=c10d --rdzv_endpoint=node0:29400 train.py
```

`--rdzv_id` 是作业编号，同一作业的机器要一致。`c10d` 方式下节点编号由各机器会合时协商得出，不用传 `--node_rank`（它只对 `--rdzv_backend=static` 有效）。

`torchrun` 在每台机器上 fork 出 `nproc_per_node` 个进程，为每个进程设置环境变量：

- **RANK**：全局 rank
- **LOCAL_RANK**：本机内 rank
- **WORLD_SIZE**：总进程数
- **LOCAL_WORLD_SIZE**：本机进程数
- **MASTER_ADDR / MASTER_PORT**：rank 0 所在地址，用于初始化时的 rendezvous

`init_process_group()` 不带参数时读这些变量。

`torchrun` 还能自动重启（`--max-restarts`）：某个进程失败时杀掉所有进程，再全部重新启动，由训练脚本从 checkpoint 恢复。这是由集合通信决定的：**任何一个 rank 挂掉，集合通信就无法完成，整个作业必须重启**。

> [!NOTE] Java 经验参照：故障模型
> 微服务把部分失败当常态，用熔断、重试、降级把故障隔离在一个实例里。这些手段在这里用不上：一次集合通信缺一个参与者就无法完成，没有可以降级返回的「部分结果」。训练作业的容错只有一种，全体停下、从最近的 checkpoint 重来；`--max-restarts` 只是把这个动作自动化。

### 2. 数据切分与随机性

数据并行要求每个 rank 看到不同的数据。`DistributedSampler` 把数据集的索引按 rank 交错切分：

```python title="DistributedSampler 与 set_epoch"
sampler = DistributedSampler(dataset, shuffle=True)               # 自动读取 rank / world_size
loader = DataLoader(dataset, batch_size=per_rank_batch, sampler=sampler, num_workers=4, pin_memory=True)

for epoch in range(epochs):
    sampler.set_epoch(epoch)                                       # 否则每个 epoch 的 shuffle 顺序相同
    for x in loader: ...
```

**例子**：10 个样本、4 个 rank。每个 rank 取 ⌈10 / 4⌉ = 3 个，共需 12 个，于是从头再借 2 个补齐：

| rank | `shuffle=False` | `shuffle=True`，`seed=0`，epoch 0 | epoch 1 |
|---|---|---|---|
| 0 | 0、4、8 | 4、3、6 | 5、0、7 |
| 1 | 1、5、9 | 1、9、2 | 6、8、4 |
| 2 | 2、6、**0** | 7、0、4 | 1、9、5 |
| 3 | 3、7、**1** | 5、8、1 | 2、3、6 |

Table: DistributedSampler 把 10 个样本分给 4 个 rank（粗体是补齐时重复的样本）

- **各 rank 必须等长**：`drop_last=False`（默认）时重复几个样本来补齐，`drop_last=True` 时丢掉尾巴。如果 rank 0 多跑一个 batch，它会多做一次反向里的 all_reduce，其他 rank 却已经退出，训练就停在那里。
- **每个 epoch 要调 `set_epoch`**：排列由 `seed + epoch` 决定，不调的话每个 epoch 的顺序都一样。
- **各 rank 的 `seed` 必须相同**：每个 rank 各自算出同一个全局排列，再取自己的那几个。seed 不同，切分就会重叠或遗漏，而且不会报错。

其余的随机性：参数初始化各 rank 应一致；Dropout 各 rank 应不同，常见做法是用 `seed + rank` 设随机种子。

> [!NOTE] Java 经验参照：DistributedSampler 与 consumer group
> 结果上它像 Kafka 的 consumer group：一个 topic 的 partition 被组内 consumer 互不重叠地分走。机制上相反：consumer group 由 group coordinator 分配并在成员变化时 rebalance；`DistributedSampler` 没有协调者，每个 rank 用相同的 `seed` 和 `epoch` 各自算出同一个全局排列，再按自己的 rank 取第 rank、rank + N、rank + 2N … 个索引。

### 3. checkpoint

单卡 checkpoint 是 `torch.save(model.state_dict())`。FSDP2 的参数是分片的，每个 rank 只有 1/N，于是有三种存法：

| 方式 | 做法 | 结果 |
|---|---|---|
| Full state_dict | 在 rank 0 上 all_gather 出完整参数再保存 | 一份文件；需要 rank 0 有足够 CPU 内存放下整个模型；保存慢 |
| Sharded state_dict | 每个 rank 保存自己的分片 | N 份文件；快；但加载时并行度必须相同 |
| DCP | `torch.distributed.checkpoint`：每个 rank 保存自己的分片，另存一份元数据，记录每块在完整 Tensor 里的位置 | 加载时可以换一种切法 |

Table: 分布式 checkpoint 的三种选择

**DCP**（Distributed Checkpoint）是推荐方案：

```python title="DCP 保存与加载"
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

# 保存：每个 rank 并行写自己的分片
model_sd, optim_sd = get_state_dict(model, optimizer)               # 参数是 DTensor 也不用特殊处理
dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id="ckpt/step_1000")

# 加载：可以是不同的并行配置
model_sd, optim_sd = get_state_dict(model, optimizer)
dcp.load({"model": model_sd, "optim": optim_sd}, checkpoint_id="ckpt/step_1000")
set_state_dict(model, optimizer, model_state_dict=model_sd, optim_state_dict=optim_sd)
```

**例子**：2 个 rank 以 `Shard(0)` 存出 W，目录里有三个文件：

- `__0_0.distcp`：rank 0 写的 [1, 2, 3, 4]；
- `__1_0.distcp`：rank 1 写的 [5, 6, 7, 8]；
- `.metadata`：W 的完整形状是 [2, 4]，由两块组成，一块从 [0, 0] 开始、大小 [1, 4]，另一块从 [1, 0] 开始、大小 [1, 4]。

换成 4 个 rank、用 `Shard(1)` 加载时，每个 rank 要 W 的一列。DCP 查元数据，得知这一列分布在两个文件里，于是从两个文件各读一个元素：rank 0 得到 [[1], [5]]，rank 3 得到 [[4], [8]]。所以 8 卡训练的 checkpoint 可以在 16 卡上恢复。

`dcp.async_save` 先把分片拷到 CPU 再在后台写盘，训练只停顿拷贝的时间。`dcp_to_torch_save` 可以把 DCP 格式转成单文件的 `torch.save` 格式，供非分布式加载。

完整的 checkpoint 包含 fp32 参数、m、v，每个参数 12 字节。8B 模型是 8.03e9 × 12 = 96 GB，存一次要多久取决于存储带宽。

> [!NOTE] Java 经验参照：checkpoint 与 Flink 的 savepoint
> DCP「按新的并行度重新切分」的能力，对应 Flink 从 savepoint 恢复时改并行度：两者保存的都是带布局元数据的分片状态，而不是「第 k 个进程的内存」。容错方式也相近，失败后回到上一个 checkpoint。不同的是训练没有可重放的输入日志和 exactly-once 语义：回滚之后把丢掉的那些 step 重新算一遍即可，所以 checkpoint 间隔只是「失败时重算多少」与「平时写盘多少」之间的权衡。

### 4. hang 怎么查

#### 4.1 三类成因

分布式训练的主要故障形态不是报错，而是**所有进程静止不动**：某些 rank 在等一个不会到来的集合通信。

- **集合通信不匹配**：某个 rank 多调或少调了一次，或调用顺序不同、Tensor 形状不同。常见来源：条件分支、数据量不等、只在 rank 0 做的 logging 里含集合通信、异常在某个 rank 被吞掉；
- **计算图不一致**：DDP 中各 rank 用到的参数不同（第三章「未使用的参数」）；
- **硬件或网络**：某张卡挂了、IB 链路断了、NCCL 内部错误。

#### 4.2 排查顺序

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：训练 hang 的排查决策树：从「所有 rank 都卡住吗」开始，到 py-spy 看栈、检查集合通信一致性与网络
flowchart TB
    S["训练静止不动（hang）"]
    Q1{"所有 rank 都卡住？"}
    ONE["<b>部分 rank 没卡：看它们在干什么</b><br/>• 提前 return<br/>• 异常被吞<br/>• 已进入下一个 epoch 或退出"]
    Q2{"py-spy dump 各 rank 的栈：<br/>都停在同一处集合通信？"}
    Q3{"集合通信的调用次数 / 顺序 / shape<br/>各 rank 是否一致？"}
    FIX1["<b>找不一致的来源</b><br/>• if 分支<br/>• 只在 rank 0 的 logging 里做通信<br/>• DDP 各 rank 用到的参数不同（find_unused_parameters）"]
    Q4{"各 rank 数据量相等？"}
    FIX2["<b>某 rank 多跑一步 backward</b><br/>• DistributedSampler 补齐<br/>• drop_last<br/>• Join"]
    NET["<b>网络或 NCCL 环境</b><br/>• NCCL_DEBUG=INFO 看 ring 是否建立、走的是否 IB<br/>• nvidia-smi 看卡是否掉了<br/>• nccl-tests 测裸带宽"]
    FR["<b>工具</b><br/>• TORCH_DISTRIBUTED_DEBUG=DETAIL 逐次校验<br/>• Flight Recorder：默认开启，超时自动转储<br/>• torchfrtrace 直接指出谁缺席"]
    S --> Q1
    Q1 -- "否" --> ONE
    Q1 -- "是" --> Q2
    Q2 -- "否：停在不同的调用" --> Q3
    Q2 -- "是：同一处，都在等" --> NET
    Q3 -- "不一致" --> FIX1
    Q3 -- "一致" --> Q4
    Q4 -- "不等" --> FIX2
    Q4 -- "相等" --> NET
    Q3 -.-> FR
    classDef fix fill:#dcfce7,stroke:#15803d;
    classDef tool fill:#f3f4f6,stroke:#6b7280;
    class ONE,FIX1,FIX2,NET fix;
    class FR tool;
```

#### 4.3 用到的工具

```python title="init_process_group 设超时"
dist.init_process_group(backend="nccl", timeout=timedelta(minutes=10))   # 默认就是 10 分钟；超时后 watchdog 中止进程，不会永远等待
```

```bash title="hang 排查的三个工具"
TORCH_DISTRIBUTED_DEBUG=DETAIL        # 在每次集合通信前校验所有 rank 的调用是否一致（很慢，仅调试用）
NCCL_DEBUG=WARN                       # NCCL 层面的错误
py-spy dump --pid <pid>               # 对每个 rank 打印 Python 栈，比较各 rank 停在哪一行
```

**Flight Recorder** 记录每个 rank 最近若干次集合通信的元信息（哪个原语、什么形状、是否完成）。v2.16.0 默认就开着：缓冲区存最近 2000 条（`TORCH_FR_BUFFER_SIZE`），集合通信超时或出错时自动写盘（`TORCH_FR_DUMP_ON_TIMEOUT`），文件默认在 `~/.cache/torch/` 下。通常只需要改写盘位置，再用 `torchfrtrace` 分析：

```bash title="Flight Recorder：dump 与分析"
mkdir -p /tmp/fr
TORCH_FR_DUMP_TEMP_FILE=/tmp/fr/trace_rank_ torchrun ...   # 文件名是这个前缀加 rank 编号
torchfrtrace --prefix trace_rank_ /tmp/fr                   # 哪个 rank 缺了哪次调用，或形状不匹配
```

多机时先把各台机器的文件收到同一个目录，`torchfrtrace` 默认要求所有 rank 的文件齐全。它直接回答"谁没来"，比对着 N 个 rank 的日志猜要快得多。

> [!NOTE] Java 经验参照：hang 与死锁
> Java 的死锁是线程之间循环等待对方持有的锁，`jstack` 能直接报出环。集合通信的 hang 没有环，是 N 个参与者里有人**缺席**（没调用、调用顺序不同、已经退出），其余的人一直等。诊断动作相同：拿到所有参与者的栈再比较，`py-spy dump` 相当于 `jstack`，只是要对每个 rank 各做一次。`TORCH_DISTRIBUTED_DEBUG=DETAIL` 类似 `-ea`、`-Xcheck:jni`，开了很慢但能在出错的那次调用上报错。另外，这里的 Flight Recorder 与 JDK Flight Recorder（JFR）只是同名：它不采样 CPU 和内存，只记录最近若干次集合通信的元信息。

### 5. 加卡后没有变快怎么查

#### 5.1 先算扩展效率

```text title="扩展效率的定义"
扩展效率 = 吞吐(N 卡) / (N × 吞吐(1 卡))
```

效率低于预期时，用 Profiler 的时间线看通信有没有和计算重叠。通信 Kernel 出现在独立的 Stream 泳道上，名字以 `ncclDevKernel_` 开头：

- **重叠成功**：通信泳道上的 Kernel 与计算泳道上的 Kernel 在时间上并排；
- **重叠失败**：通信 Kernel 执行期间计算泳道是空白，说明计算在等通信。

#### 5.2 再按原因找

| 原因 | 时间线上的样子 | 怎么办 |
|---|---|---|
| 通信没有重叠 | 通信期间计算泳道空白 | 检查 prefetch、桶大小、`find_unused_parameters` |
| 通信量超过计算能藏的量 | 通信比计算还长 | 换策略（FSDP → HSDP）、用 bf16 归约、增大每卡 batch |
| 某个 rank 慢（straggler） | 其他 rank 的通信 Kernel 很长，但实际传输很短 | 查数据加载、降频、CPU 争抢、NUMA 绑定 |
| 每卡 batch 太小 | 计算 Kernel 短而零碎，GPU 有空隙 | 增大每卡 batch，或减少卡数 |
| 链路没跑满 | 通信 Kernel 比「通信量 ÷ 带宽」长得多 | 用下面的命令查拓扑和裸带宽 |

Table: 扩展效率低的五种原因

怀疑链路时按这个顺序查：

1. `nvidia-smi topo -m` 看物理拓扑：`NV#` 是 NVLink 链路数，`PIX` / `PXB` / `PHB` / `SYS` 是经过 PCIe 的不同层级；GPU 与它的网卡应在同一个 PCIe switch 下，才能用 GPUDirect RDMA（数据不经过 CPU 内存）。
2. `NCCL_DEBUG=INFO` 看 NCCL 识别到的拓扑是否一致，要看的几行见下表。
3. `nccl-tests` 测裸带宽（第二章讲的 busbw），与硬件标称值对照，区分是网络问题还是应用问题。

| 日志行的开头 | 后面跟的内容 | 用来确认什么 |
|---|---|---|
| `Channel 00/08 :` | 一串 rank 编号 | 第 0 条 ring（共 8 条）的顺序，同一节点的 rank 应当相邻 |
| `NET/IB : Using` | 每张网卡的 `[编号]设备名:端口/IB` | 用了哪些 IB 网卡；没有这一行说明没用上 NCCL 内置的 IB 传输 |
| `Connected all rings` | `use ring PXN … GDR …` | ring 已建好；`GDR 1` 表示开了 GPUDirect RDMA |
| `Connected all trees` | 无 | tree 已建好 |

Table: NCCL_DEBUG=INFO 日志里要看的几行

#### 5.3 为什么加卡很难线性

即使没有任何故障，效率也会随卡数下降：

- **通信时间**：带宽项 2βn 不随 N 减少，延迟项 2(N−1)α 随 N 增加；
- **同步等待**：每一步所有 rank 必须到齐，最慢的决定速度；rank 越多，出现慢 rank 的概率越大；
- **计算效率**：总 batch 不变时，每卡的 batch 随 N 变小，Kernel 变小，GPU 利用率下降；
- **算法效率**：总 batch 随 N 增大时，超过某个大小后每个样本带来的收益递减，需要更多样本才能收敛。这一项不影响吞吐，工程上靠调整学习率和 warmup 来补偿。

> [!NOTE] Java 经验参照：Amdahl 定律与 USL
> 调过线程池或连接池的读者见过同样形状的曲线。按 Universal Scalability Law 的说法：不能与计算重叠的通信相当于串行部分（争用项），加多少卡都不缩短；同步等待相当于一致性代价（相干项），参与者越多越可能等到一个慢的，这一项会让曲线过了某个 N 之后掉头向下。注意 USL 惯用的系数也叫 α、β，与本文成本模型里的延迟 α、带宽倒数 β 不是同一组量。第四组原因（算法效率）不在这类模型里：它不降低吞吐，降低的是每个样本的价值。

## 七、案例：8 卡到 4 机

这一章把前面的公式用在公开的模型和硬件规格上，算出每种配置的显存，以及计算和通信的**时间下界**。所有数字都是**推算**，不是实测；真实的 step 时间一定比下界长，长多少要在自己的机器上测。

### 1. 设定与算式

**硬件**：每台机器 8 张 H100 SXM。

| 规格 | 数值 |
|---|---|
| 显存 | 80 GB |
| bf16 稠密算力（峰值） | 989 TFLOPS |
| NVLink | 双向 900 GB/s，单向 450 GB/s |
| 网卡 | 每卡一张 NDR，单向 50 GB/s；每台机器 8 张，合计单向 400 GB/s |

Table: 案例用的硬件规格

**模型**：Llama 3 结构的两个尺寸，序列长度 S = 4096。

| 模型 | L | H | FFN 宽度 | 词表 | 参数量 P |
|---|---:|---:|---:|---:|---:|
| 1B（embedding 与输出层共享权重） | 16 | 2048 | 8192 | 128256 | 1.236 × 10⁹ |
| 8B | 32 | 4096 | 14336 | 128256 | 8.030 × 10⁹ |

Table: 案例用的两个模型

**每卡显存**由三部分组成：

- **静态状态**：DDP 是 16P 字节，FSDP2 是 16P/N 字节，另加 prefetch 时两层、根模块一份的完整 bf16 参数。
- **激活值**：8B 的结构里，每层每个 token 要为反向保存约 48H 字节（bf16）：attention 部分有 7 个宽度为 H 的 Tensor，14H；MLP 部分有 3 个宽度为 H 的和 4 个宽度为 FFN（3.5H）的，6H + 28H = 34H。1B 的 FFN 是 4H，同样数得 52H。
- **logits**：每个 token 一份词表宽的 bf16 结果，再转成 fp32 算 loss，共 6 × 128256 字节。

（48H 是在同结构的小模型上用 `torch.autograd.graph.saved_tensors_hooks` 数出来的。不含框架和通信缓冲区的开销，实际占用会再多一些。）

**计算量**：每个 token 的前向加反向约为 6 × P′ + 6 × L × H × S 次浮点运算。P′ 是参与矩阵乘的参数（8B 要减去只查表的 embedding）；前向每个参数一次乘、一次加，反向是前向的两倍，所以是 6。第二项是 attention 分数的计算，已按因果掩码减半。

- 1B：6 × 1.236e9 + 6 × 16 × 2048 × 4096 = 8.22 × 10⁹ FLOP/token
- 8B：6 × 7.505e9 + 6 × 32 × 4096 × 4096 = 4.83 × 10¹⁰ FLOP/token

### 2. 第一步：1B 模型，8 卡 DDP

每卡 4 条序列，共 4 × 4096 = 16384 个 token。

| 项 | 算式 | 结果 |
|---|---|---:|
| 静态状态 | 16 × 1.236e9 | 19.8 GB |
| 激活值 | 52 × 2048 × 16 层 × 16384 | 27.9 GB |
| logits | 6 × 128256 × 16384 | 12.6 GB |
| **每卡显存** | 三项之和 | **60.3 GB** |
| 计算时间下界 | 8.22e9 × 16384 ÷ 989e12 | 136 ms |
| 梯度 all_reduce，ring 收发 | 2 × 7/8 × 4 × 1.236e9 | 8.65 GB |
| 通信时间下界 | 8.65 ÷ 450 | 19 ms |

Table: 1B 模型 8 卡 DDP 的推算

显存放得下，用 DDP：

```python title="第一步：DDP 加 torch.compile"
model = torch.compile(DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True))
```

通信约为计算的 14%，而且可以按桶藏在反向后面，只有最后一个桶露在外面。DDP 在这里很合适。

### 3. 第二步：8B 模型，8 卡 FSDP2

换成 8B，DDP 每卡的静态状态就是 16 × 8.03e9 = 128.5 GB，加多少张卡都放不下。改用 FSDP2，每卡仍是 4 条序列。

激活值也要处理：48 × 4096 × 32 层 × 16384 = 103 GB，同样放不下。于是对每个 block 做 activation checkpointing：前向只保存 block 的输入（2H 字节），反向算到这一层时再把这一层的前向重算一遍，计算量多出约 1/3。

| 项 | 算式 | 结果 |
|---|---|---:|
| 静态状态 | 16 × 8.03e9 ÷ 8 | 16.1 GB |
| 两层 + 根模块的完整参数 | 0.87 + 2.10 | 3.0 GB |
| 激活值：各层的输入 | 2 × 4096 × 32 层 × 16384 | 4.3 GB |
| 激活值：重算的那一层 | 48 × 4096 × 16384 | 3.2 GB |
| logits | 6 × 128256 × 16384 | 12.6 GB |
| **每卡显存** | 各项之和 | **39.2 GB** |
| 计算时间下界 | 4.83e10 × 16384 × 4/3 ÷ 989e12 | 1.07 s |
| ring 收发 | 第五章算过 | 56.2 GB |
| 通信时间下界 | 56.2 ÷ 450 | 125 ms |

Table: 8B 模型 8 卡 FSDP2 的推算

```python title="第二步：FSDP2 加 activation checkpointing"
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

mesh = init_device_mesh("cuda", (8,))
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
with torch.device("meta"):
    model = Transformer(...)
for i, block in enumerate(model.blocks):
    model.blocks[i] = checkpoint_wrapper(block)            # 先包 checkpointing
    fully_shard(model.blocks[i], mesh=mesh, mp_policy=mp)  # 再分片
fully_shard(model, mesh=mesh, mp_policy=mp)
model.to_empty(device="cuda"); model.init_weights()
```

通信约为计算的 12%，靠 prefetch 可以大部分藏住。这时每步的时间主要由计算决定，继续加卡才有意义。

### 4. 第三步：4 机 32 卡，FSDP2 与 HSDP

再加 3 台机器，总 batch 保持 32 条不变，每卡从 4 条减到 1 条。计算时间缩到 1/4：1.07 ÷ 4 = 0.27 s。比较两种做法：

| 项 | 32 卡 FSDP2 | HSDP（4 × 8） |
|---|---|---|
| 静态状态 | 128.5 ÷ 32 = 4.0 GB | 128.5 ÷ 8 = 16.1 GB |
| 其余（参数 3.0 + 激活 1.9 + logits 3.2） | 8.0 GB | 8.0 GB |
| **每卡显存** | **12.0 GB** | **24.1 GB** |
| 计算时间下界 | 266 ms | 266 ms |
| 节点内通信 | 与跨节点是同一个环 | 56.2 GB ÷ 450 = 125 ms |
| 跨节点通信 | 62.2 GB ÷ 400 = 156 ms | 每卡 2 × 3/4 × 4.0 = 6.0 GB，÷ 50 = 120 ms |
| 计算要等哪一部分 | 参数的 all_gather（跨节点） | 参数的 all_gather（只在节点内） |

Table: 8B 模型在 4 机 32 卡上的推算

两张图把三步放在一起看：

![案例各步的每卡显存（推算）：DDP 放不下 8B，FSDP2 降到 39 GB，HSDP 介于 FSDP2 的 8 卡与 32 卡之间](/img/in-post/pytorch-distributed-ddp-and-fsdp2-case-memory.svg)

![案例各步的计算与通信时间下界（推算）：扩到 32 卡后计算缩短、通信几乎不变](/img/in-post/pytorch-distributed-ddp-and-fsdp2-case-bounds.svg)

**说明**：

- **通信占比上升**：FSDP2 从 8 卡到 32 卡，通信与计算之比从 12% 升到 59%。每卡的通信量几乎不变（56.2 → 62.2 GB），计算却少了 3/4。总 batch 不变时，加卡迟早会到通信藏不住的一步。
- **HSDP 的两段通信可以同时进行**：125 ms 走 NVLink，120 ms 走网卡，是两条不同的链路。跨节点的只有梯度归约，不挡住下一步计算；FSDP2 则每一层都要等跨节点的参数。
- **代价是显存**：HSDP 每卡多 12 GB。这里 24.1 GB 离 80 GB 还远，所以选 HSDP。
- **网卡少时差别更大**：156 ms 的前提是 8 张网卡都用上。如果每台机器只有一张 50 GB/s 的网卡，FSDP2 的参数和梯度要 62.2 ÷ 50 = 1.24 s 才能传完，是计算时间的 4.7 倍。
- **每卡 batch 不变是另一种扩法**：如果每卡仍放 4 条、总 batch 变成 128 条，计算时间还是 1.07 s，通信占比就仍在 15% 左右。代价是每步的总 batch 变大，学习率要重新调。

### 5. 在自己的机器上验证

推算只能告诉你哪种配置**不可能**，真实的数字按下面的步骤测：

1. **裸带宽**：用 `nccl-tests` 的 `all_reduce_perf`、`all_gather_perf`、`reduce_scatter_perf` 测 busbw，把上面的 450 和 400 换成实测值；
2. **显存**：跑 3 步之后看 `torch.cuda.max_memory_allocated()`，与表里的每卡显存对照；
3. **step 时间**：预热后取几十步的平均，在计时前后调用 `torch.cuda.synchronize()`；
4. **重叠**：用 Profiler 录两三步，看通信 Kernel 是否与计算 Kernel 并排；
5. **扩展效率**：先测 8 卡，再测 32 卡，用同一个总 batch 算效率。

模型再大时，HSDP 会先碰到显存的上限：70B 的静态状态是 1129 GB，分到节点内 8 张卡，每卡 141 GB。这时要把计算也切开，见下篇[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)。

## 八、本文小结

### 1. 主线

- **五类状态，两种选择**：数据、参数、梯度、优化器状态、激活值，每一类要么复制（每卡一份，要同步），要么分片（每卡 1/N，用时要凑齐）。
- **DDP**：只分片数据。静态显存 16P 字节，每步一次梯度 all_reduce，Reducer 按桶把它藏进反向。
- **DTensor**：用 `Shard`、`Replicate`、`Partial` 写明一个 Tensor 怎样摆放；换一种摆法就是一次集合通信。
- **FSDP2**：参数平时是 `Shard(0)`，计算前 all_gather 成 `Replicate()`，梯度从 `Partial()` reduce_scatter 回 `Shard(0)`。静态显存 16P/N 字节，靠 prefetch 重叠。
- **HSDP**：节点内分片、节点间复制，让计算必须等的 all_gather 留在节点内。
- **一个恒等式**：all_reduce = reduce_scatter + all_gather。DDP 做整个，FSDP 只做前一半。

### 2. 选配置时先问两个问题

- **每卡显存放不放得下？** 静态状态 DDP 是 16P，FSDP2 是 16P/N，HSDP 是 16P 除以节点内卡数；再加激活值和 logits。
- **通信能不能藏在计算后面？** 用通信量除以带宽，与计算时间比较；还要看计算是不是在等它。

### 3. 与前几篇的关系

- [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)的 autograd hook：DDP 的 Reducer 和 FSDP2 的反向 hook 都挂在它上面；
- [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)的 Sampler：`DistributedSampler` 是它的多卡版本；
- [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)的混合精度与 checkpoint：在这里变成 `MixedPrecisionPolicy` 和 DCP；
- [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)的 graph break：DDP 在桶边界切图，FSDP2 先编译 block 再分片；
- [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的异步 Stream 与同步点：通信 Stream 和计算 Stream 的重叠建立在它上面。

### 4. 本文涉及的源码位置

| 路径 | 内容 |
|---|---|
| `torch/distributed/distributed_c10d.py` | `init_process_group`、集合通信的 Python API、进程组管理 |
| `torch/csrc/distributed/c10d/nccl2/`、`ProcessGroupGloo.cpp`、`Work.hpp`（后两个在 `c10d/` 下） | NCCL / Gloo 后端；异步通信的 `Work` 句柄 |
| `torch/csrc/distributed/c10d/reducer.cpp`、`torch/nn/parallel/distributed.py` | DDP：Reducer 的梯度桶与 all_reduce 触发；Python 包装 |
| `torch/distributed/tensor/`、`torch/distributed/device_mesh.py` | DTensor 与 `DeviceMesh`；matmul 的摆放规则在 `tensor/_ops/_matrix_ops.py` |
| `torch/distributed/fsdp/_fully_shard/` | FSDP2：`fully_shard`、分片单元、prefetch、all_gather / reduce_scatter 的调度 |
| `torch/distributed/checkpoint/`、`torch/distributed/run.py`、`torch/distributed/elastic/` | 分布式 checkpoint；`torchrun` 与弹性启动 |

Table: 本文涉及的源码位置

DDP 和 FSDP2 有同一个前提：一条样本能在一张卡上算完。模型或序列再大，这个前提就不成立了：

> **一层算不完、层数太多、序列太长、expert 太多，各切哪里？切开之后，卡与卡之间要传什么？**

这是[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)的内容。

## 九、自测

1. DDP 在 8 卡上训 8B 模型（fp32 参数、AdamW、混合精度），每卡的静态显存是多少？换成 64 卡呢？

   <details markdown="1"><summary>答案</summary>

   每卡一份完整的参数、梯度、m、v：$$8.03 \times 10^9 \times 16 = 128.5$$ GB，一张 80 GB 的卡放不下。换成 64 卡还是 128.5 GB，因为 DDP 只切数据，其余都复制。

   </details>

2. DDP 的梯度 all_reduce 为什么能与反向计算重叠？哪一部分重叠不了？

   <details markdown="1"><summary>答案</summary>

   `Reducer` 把参数按梯度就位的顺序分桶。一个桶内的梯度全部就位（由 autograd hook 通知），就在通信 Stream 上发起异步 all_reduce，这时计算 Stream 还在算更靠前的层。最后一个桶就位时反向已经算完，它的通信重叠不了，`backward()` 返回前要等它。

   </details>

3. W 是 4 行 2 列，在 2 个 rank 上按 `Shard(0)` 摆放。换成 `Replicate()`、`Shard(1)` 各要什么通信？换完后每个 rank 存几个数？

   <details markdown="1"><summary>答案</summary>

   原来每个 rank 存 2 行，共 4 个数。换成 `Replicate()` 用 all_gather，每个 rank 存全部 8 个数；换成 `Shard(1)` 用 all_to_all，每个 rank 存 4 行 1 列，共 4 个数。

   </details>

4. Y = XW，X 是 `Shard(1)`，W 是 `Shard(0)`。Y 是什么摆放？要让每个 rank 都拿到完整的 Y，还要做什么？

   <details markdown="1"><summary>答案</summary>

   切的是求和的下标 k，每个 rank 只加了一部分，所以 Y 是 `Partial()`。再做一次 all_reduce，换成 `Replicate()`。

   </details>

5. FSDP2 把参数切到 8 卡，前向和反向到某一层时各做什么通信？每步的通信字节数与 DDP 相比如何？

   <details markdown="1"><summary>答案</summary>

   前向：all_gather 这一层的完整参数，算完释放，只留自己的 1/8。反向：再 all_gather 一次，算出梯度后 reduce_scatter，每卡只留自己那 1/8 的梯度，优化器也只更新这 1/8。按元素数是 3P 对 2P；参数 bf16、梯度 fp32 时，两者都是 8P 字节。

   </details>

6. 对 rank 0 调用 `work = dist.all_reduce(t, async_op=True)` 后，不调 `work.wait()` 就在 GPU 上读 `t`，会怎样？调了 `wait()`，CPU 会停下来等吗？

   <details markdown="1"><summary>答案</summary>

   通信在另一条 Stream 上，计算 Stream 不会等它，可能读到还没归约完的数据。`wait()` 让计算 Stream 等通信完成；NCCL 后端默认不阻塞 CPU，Python 线程立即往下走。

   </details>

[^q0]: 三问的答案都来自**五类状态 × 复制或分片**。**和单卡一样的梯度**：每个 rank 算自己那部分样本的梯度，再取平均；loss 取平均、各 rank 样本数相同、没有跨样本的层时，与单卡大 batch 等价。DDP 用 all_reduce 做这件事（[第三章](#三ddp复制模型切分数据同步梯度)）。**参数放不下**：FSDP2 把参数、梯度、优化器状态都按 `Shard(0)` 切成 1/N，算到某一层才 all_gather 出完整参数，用完释放；反向算出的梯度 reduce_scatter 回各自的分片（[第五章](#五zero-与-fsdp2把状态也分片)）。切法用 DTensor 的 Placement 描述，换一种摆法就是一次集合通信（[第四章](#四dtensor-与-devicemesh一个-tensor-怎样放在多张卡上)）。**通信藏在计算后面**：集合通信异步发起时跑在单独的 Stream 上，只要紧接着的计算不依赖它就能重叠（[第二章](#二通信底座进程进程组与集合通信)）；DDP 靠分桶，FSDP2 靠 prefetch，跨节点时用 HSDP 把计算必须等的通信留在节点内。启动、存盘和排错见[第六章](#六运行时启动数据checkpoint-与排错)，用公开规格推算的一次扩容见[第七章](#七案例8-卡到-4-机)。
