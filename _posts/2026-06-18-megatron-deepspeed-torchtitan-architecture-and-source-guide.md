---
layout: post
series: large-scale-training
title: "大规模训练工程（06）：三个框架对比——Megatron-LM、DeepSpeed 与 torchtitan"
subtitle: "Megatron-LM, DeepSpeed and torchtitan Compared"
tags: [Megatron, DeepSpeed, torchtitan, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-06-18
---

> **更新 @2026-12-29**：版本换到 Megatron Core 0.21.0、DeepSpeed 0.20.4、torchtitan v0.5.0、PyTorch 2.16.0（原为 0.18.0、0.19.2、v0.3.0、2.13.0）。变了的结论：DeepSpeed 自带的 AutoTP 能与 ZeRO-3 组合，流水线多了 DualPipeV 调度；torchtitan 的 `ShardingConfig` 只声明布局，TP 的通信写在模块里；Megatron 的进程组改为显式传递，FSDP 以 v2 为主线。

> [!NOTE]
> 本文源码引用以 Megatron Core 0.21.0、DeepSpeed 0.20.4、torchtitan v0.5.0、PyTorch 2.16.0 为准。文中的显存和通信数字多数按公式或源码规则推算；DeepSpeed 与 FSDP2 同时活着的完整参数和 DP 通信量，用 8 个 CPU 进程实测过（[`04_06_live_params.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/large-scale-training/04_06_live_params.py)）。没有在 8 张 GPU 上跑过，第七章给出核对的方法。

前三篇各读了一个框架：[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)让完整的 bf16 参数常驻，[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)把参数切成碎片、用时取回，[《torchtitan》](/torchtitan-architecture-and-source-guide.html)只留 fp32 分片。分开看，每种做法都说得通；放到同一个模型、同样多的卡上，差别才看得出大小：每张卡常驻的显存差近四倍，累积 8 个 micro-batch 时通信量差到十倍，而且方向相反。本篇只做比较，把这两笔账算清楚，再由它们推出该选哪一个。读完应当能回答：

> **同一个模型、同样多的卡，三个框架在显存和通信上各差多少？差在哪一步？什么情况下该选哪一个？[^q0]**

## 一、总览

### 1. 同一个参数，三种住法

三个框架做的是同一件事：把一张卡放不下的参数、梯度和优化器状态分到多张卡上。分歧在于从哪里下手：

|  | Megatron-LM | DeepSpeed | torchtitan |
|---|---|---|---|
| 出发点 | 模型结构：TP 切矩阵、PP 切层 | 优化器状态：ZeRO 逐级切 | 参数的表示：DTensor |
| bf16 参数 | 完整的一份，一直在 | 只有 $$1/N_d$$ 的碎片，用时取回 | 不常驻，用时由 fp32 分片转出来 |
| fp32 主参数 | 优化器里的 $$1/N_d$$ 拷贝 | 优化器里的 $$1/N_d$$ 拷贝 | 就是那份参数分片 |
| 模型代码 | 要用它的层写 | 任意 `nn.Module` | 要用它的 Module 协议写 |

Table: 三个框架怎样放同一个参数

「DP 组」指数据并行的那一组卡，组里有 $$N_d$$ 张；切成 $$1/N_d$$ 都是在这一组里切。

### 2. 同一个模型、同样 8 张卡

比较要控制变量。这里用同一个模型（Llama 3.2 1B 的形状，embedding 与输出层不共用权重，$$N = 1{,}498{,}482{,}688$$ 个参数），都只开数据并行，$$N_d = 8$$，默认精度。每张卡常驻的显存是：

![同一个模型、都用 8 路数据并行时每卡常驻的显存：Megatron 11.2 GB，DeepSpeed 与 torchtitan 各 3.0 GB](/img/in-post/megatron-deepspeed-torchtitan-architecture-and-source-guide-resident-same-basis.svg)

显存省下来，通信就要多付。设一个 step 累积 $$m$$ 个 micro-batch：

| $$N_d = 8$$ | Megatron | DeepSpeed Stage 3 | torchtitan |
|---|---:|---:|---:|
| 常驻（字节 / 参数） | $$2 + 4 + 12/8 = 7.5$$ | $$16/8 = 2$$ | $$16/8 = 2$$ |
| 常驻（每卡） | 11.2 GB | 3.0 GB | 3.0 GB |
| 临时的完整 bf16 参数（每卡最高） | 0，已在常驻里 | 2.44 GB（默认阈值） | 0.65 GB |
| 每 step 通信（字节 / 参数） | 6 | $$6m$$ | $$8m$$ |
| 每 step 每卡发出 | 7.9 GB | 最多 $$7.9m$$ GB | 最多 $$10.5m$$ GB |

Table: 同模型、同卡数、默认设置下的显存与通信

**省显存的两家，通信要乘 m；不乘 m 的那家，显存多出近四倍**。第三章解释前三行，第四章解释后两行，第六章由这张表推出怎么选。

### 3. 各自的常用配置

实际使用时，三个框架很少都只开数据并行。三篇导读用的 8 卡配置各是最自然的那一种，每卡常驻的显存是：

![三个框架各用自己的 8 卡配置时，每卡参数相关的常驻显存（按账本预测）](/img/in-post/compare-f1-resident-memory.svg){: .clickable alt="三根横向堆叠条，每段上方标出该段的 dtype 与名称：Megatron TP2×PP2×DP2 ZeRO-1 分五段（bf16 参数 0.75、fp32 梯度 1.50、fp32 主参数 0.75、Adam m 0.75、Adam v 0.75）合计 4.50 GB；DeepSpeed ZeRO-3 DP8 五段（bf16 参数、bf16 梯度、fp32 主参数、Adam m、Adam v）合计 3.00 GB；torchtitan FSDP4×TP2 四段（fp32 参数＝主参数、fp32 梯度、Adam m、Adam v 各 0.618）合计 2.47 GB（括注不绑定为 3.00）。"}

这三个合计**不能直接比大小**，因为同时有三处不同：

| | Megatron | DeepSpeed | torchtitan |
|---|---:|---:|---:|
| 并行配置 | TP 2 × PP 2 × DP 2 | DP 8 | FSDP 4 × TP 2 |
| ① DP 组大小 $$N_d$$ | 2 | 8 | 4 |
| ② 参数总数 | 1,498,482,688 | 1,498,482,688 | 1,235,814,400（共用词表） |
| ③ 每 step 的样本数 | 16 | 16 | 8 |
| 合计 | 4.50 GB | 3.00 GB | 2.47 GB |

Table: 三份 8 卡配置差在哪

- **Megatron 从 11.2 降到 4.5 GB**：靠的是 TP 和 PP 把每张卡要管的参数降到 1/4，这正是它的用法，先切模型，再切优化器状态。
- **torchtitan 比 DeepSpeed 少 0.53 GB**：全部来自共用词表。不共用时两者都是 3.00 GB。

### 4. 本文的章节安排

先看分片本身长什么样，再看它在一个 step 里怎样变成显存和通信，然后比较代码结构，最后选型并给出核对方法：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从分片的样子，到显存与通信两笔账，再到代码结构和选型
flowchart TB
    C2["<b>分片在内存里长什么样（第二章）</b><br/>• 23 个数切给两张卡的四种切法<br/>• 同一个参数走完一个 step"]
    subgraph COST["两笔账"]
        direction TB
        C3["<b>显存（第三章）</b><br/>• 完整参数一直在，还是用时才在<br/>• 常驻之外还有临时的"]
        C4["<b>通信（第四章）</b><br/>• 元素数 × 精度 × 次数<br/>• 差距主要来自次数"]
        C3 -->|"少留的显存，换成多传的次数"| C4
    end
    C5["<b>进程组与 1F1B（第五章）</b><br/>• 谁持有分片、谁发起通信<br/>• 分组和调度各写在哪一层"]
    C6["<b>怎么选（第六章）</b><br/>• 模型能不能改写<br/>• 通信能不能被计算盖住"]
    C7["<b>8 卡的预期账与核对（第七章）</b><br/>• 三份配置逐项预测<br/>• 用探针读显存、数通信次数"]
    C2 -->|"完整参数留不留，决定两笔账"| C3
    C4 -->|"这些通信由哪段代码发出"| C5
    C4 -->|"通信账给出判据"| C6
    C5 -->|"改策略要动多少代码"| C6
    C6 -->|"选好之后，跑之前先算"| C7
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    classDef d fill:#f3e5f5,stroke:#7b1fa2
    class C2 a
    class C3,C4 b
    class C5 c
    class C6,C7 d
```

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 分片在内存里长什么样 | 四种切法的边界；同一个参数的数值对照；三种容器 |
| 三 | 显存 | 逐项时序表；完整参数何时在卡上；常驻与临时放在一起看 |
| 四 | 通信 | 每参数几个字节、一个 step 几遍；两个能减少次数的开关 |
| 五 | 进程组与 1F1B | 职责怎样分给各个类；三种分组方式；同一个调度的三种写法 |
| 六 | 怎么选 | 三个判断和一张决策图；取舍表；三条路在哪里分开又合流 |
| 七 | 8 卡的预期账 | 常驻、DP 通信、TP 与 PP 通信、集合通信次数；探针 |

Table: 本文的章节安排

符号沿用[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#1-通信量的口径)：$$N$$ 是参数个数，$$N_d$$、$$N_t$$、$$N_p$$ 是数据、张量、流水线的并行度，$$m$$ 是每个 DP 副本每 step 的 micro-batch 数。RS、AG 是 reduce-scatter、all-gather 的缩写。通信量只算发出的那一边。

## 二、分片在内存里长什么样

### 1. 23 个数切给两张卡

三篇导读共用的小模型有三个参数：`A` 是 4 × 3，`B` 是 2 × 3，`c` 有 5 个数，一共 23 个。切给两张卡，边界落在哪里取决于用什么容器装。蓝框归卡 0，橙框归卡 1，图里多画了一行 FSDP1，它是 FSDP2 的前身：

![23 个元素的四种切法](/img/in-post/compare-f5-shard-layouts.svg){: .clickable alt="四行条带，每格一个元素：Megatron 把 c、B、A 逆序拍平进一段 buffer、pad 到 24、两半各 12 均分（rank1 拿到 A[1:12] 加 1 个 pad）；DeepSpeed 每个参数各自 pad 均分（c 切成 3 和 2 加一个 pad）；FSDP1 全部拍平成 FlatParameter 再均分（rank0 正好是完整的 A）；FSDP2 每个参数沿第 0 维 DTensor Shard(0)（A 切成 2 和 2 行、B 各 1 行、c 切成 3 和 2）。边框蓝=r0、橙=r1。"}

- **Megatron**：所有参数先拼成一段连续内存，再从中间切开。切点落在 `A` 的第 0 和第 1 个数之间，与参数边界无关。
- **DeepSpeed**：每个参数各自拉平成一维，各自均分。`A` 归卡 0 的是前 6 个数。
- **FSDP1**：先拼再切，和 Megatron 一样丢掉了参数边界。
- **FSDP2**：每个参数沿第 0 维切。`A` 归卡 0 的是前两行，还是一个 2 × 3 的矩阵。

`A` 的前 6 个数和前两行恰好是同样的数，区别在分片自己知道多少：DeepSpeed 的碎片只是 6 个数，FSDP2 的分片知道自己是「某个 4 × 3 矩阵的前两行」。

> [!NOTE] 真实的 Megatron buffer 里还有空隙
>
> 图里参数首尾相接。实际上每个参数的起点对齐到 64 个元素，每个 bucket 的末尾补到 `lcm(N_d, 128)` 的倍数（`optimizer/param_layout.py`），这样切点和通信都落在对齐的地址上。

### 2. 同一个参数走完一个 step

边界不同，算出来的结果应当一样。下图把三篇导读里的格子图并排，只留 `A` 的前三个数。初值、每个 micro-batch 的梯度、学习率都相同：

![三个框架里 A 的前三个数走完同一个 step：常驻的参数、两个 micro-batch 的通信与梯度、更新后的主参数、下一次前向用的 bf16 参数](/img/in-post/megatron-deepspeed-torchtitan-architecture-and-source-guide-one-param.svg)

从上往下看：

- **结果相同**：更新后的主参数都是 0.499，下一次前向用的 bf16 参数都是 0.49805，逐位一致。
- **中间的梯度差一点**：DeepSpeed 是 0.78125，另两家是 0.78003。DeepSpeed 默认用 bf16 累加梯度，低位被舍掉；另两家用 fp32。
- **通信的时机不同**：第一个 micro-batch 里，Megatron 完全不通信，另两家已经传了三次。
- **最后两行就是全文的两笔账**：Megatron 常驻 288 字节、发出 72 字节；DeepSpeed 是 192 和 144；torchtitan 是 192 和 192。

> [!NOTE] Megatron 那一列的数在两张卡上
>
> 切点在 `A[0]` 之后，所以 `A[0]` 的主参数由卡 0 更新，`A[1]`、`A[2]` 的由卡 1 更新。图里把三个数排在一起，是为了和另两列对照。两张卡更新完，下一个 step 的 all-gather 才让每张卡都拿到三个新值。

### 3. 三种容器能做什么

分片用什么装，决定了框架以外的代码能不能用它：

| 容器 | 分片记得什么 | 换并行度时怎样加载 checkpoint |
|---|---|---|
| Megatron 的 `_ParamAndGradBuffer` | 只有字节区间；属于哪个参数要查布局表 | 用偏移还原出每个参数，再按 `ShardedTensor` 重新切 |
| DeepSpeed 的 `ds_tensor` | 完整形状和分区信息记在 `ds_*` 属性里，是私有约定 | 各 rank 的分区原样落盘；换并行度要先转成 universal checkpoint |
| torchtitan 的 `DTensor` | 全局形状、所在网格、每条轴的放法 | PyTorch 的 DCP 直接按参数名重新切 |

Table: 三种分片容器与 checkpoint

它们各有长处：连续内存能整块发送，不用打包；`ds_tensor` 每个参数独立，可以放到 CPU 或 SSD，也可以量化；`DTensor` 与 TP、DCP、梯度裁剪组合时不用额外适配。重新切分的过程见[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)。

> [!NOTE] Java 经验参照：按偏移寻址的分片 vs 自描述的分片
>
> Megatron 的 buffer 像一块按偏移寻址的 `ByteBuffer`：整块读写最快，但"第 12 到 24 字节属于哪个参数的哪一行"只存在于另一份布局表里，换并行度就得重算偏移。`DTensor` 更像一条带 schema 的记录（Avro、Protobuf 那类）：分片自己带着全局形状和 placement，所以换并行度可以按名字重新分配。不一样的地方：`DTensor` 的 schema 是运行时元数据而不是磁盘格式，落盘时仍要经 DCP 转成文件；Java 里带 schema 的记录通常 schema 本身就是序列化格式。

## 三、显存：常驻的和临时的

### 1. 逐项对照

下表按一个参数在一个 step 里经历的事情排列。$$N_d$$ 是 DP 组的大小：

| | Megatron（分布式优化器） | DeepSpeed Stage 3 | torchtitan（FSDP2） |
|---|---|---|---|
| 常驻的参数 | 完整 bf16 | $$1/N_d$$ 的 bf16 碎片 | $$1/N_d$$ 的 fp32 分片 |
| 何时有完整 bf16 参数 | 始终 | 从预取到释放 | 该层前向、反向期间 |
| 何时释放 | 从不 | 近期不再用时 | 该层算完 |
| 梯度 | 完整 fp32，常驻 | 归约后 $$1/N_d$$，默认 bf16 | 归约后 $$1/N_d$$，fp32 |
| fp32 主参数 | $$1/N_d$$ 的拷贝 | $$1/N_d$$ 的拷贝，可放 CPU | 就是常驻的分片 |
| `step()` 里 | 更新，写回 bf16 | 更新，写回 bf16 碎片 | 直接更新 |
| 更新后谁来补齐 | 下一次前向的 all-gather（开 overlap 时） | 下一次前向照常取回 | 下一次前向照常取回 |
| 常驻字节 / 参数 | $$2 + 4 + 12/N_d$$ | $$(2 + 2 + 12)/N_d$$ | $$(4 + 4 + 8)/N_d$$ |
| 随时读 `param` 得到什么 | 完整的参数 | 空张量，要用 `GatheredParameters` 借出 | DTensor，`full_tensor()` 取完整的 |

Table: 一个参数在三个框架里的状态

画到时间轴上，蓝条是显存里有完整 bf16 参数的时间：

![三框架里一个 DP 组内的一个参数在一个 step 里的时序](/img/in-post/megatron-deepspeed-torchtitan-one-step-timeline.svg)

### 2. 临时的完整参数占多少

常驻的两行 $$16/N_d$$ 看起来一样，但 DeepSpeed 和 torchtitan 还要为取回来的完整参数留显存。这一项差别不小：

![同一个模型、8 路数据并行，一个 micro-batch 里完整 bf16 参数占的显存：Megatron 是 3.0 GB 平线，torchtitan 前向每次一层 0.12 GB，反向换层时两层 0.24 GB，最高 0.65 GB；DeepSpeed 在默认阈值下升到停止线 2 GB 附近走平，反向开头最高 2.44 GB，再逐层下降](/img/in-post/megatron-deepspeed-torchtitan-architecture-and-source-guide-live-params.svg)

- **Megatron 是平线**：3.0 GB 已经算在常驻里，不是额外的。
- **DeepSpeed 是一块高台**：每进一个 module，协调器都再往后预取约 5e7 个元素；活着的达到 1e9 个（按 bf16 换算是 2 GB）才停。两个尖峰都超过了这条线，因为预取是整个参数一起取的，词表矩阵一个就有 0.53 GB。规则见[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#六stage-3二预取释放与停止线)。
- **torchtitan 是一条矮线**：前向每次一层，0.12 GB；反向进入一层时就取前一层，换层时有两层，0.24 GB。开头和前向、反向交界处凸起来，是因为词表矩阵。

> [!NOTE] 这张图是怎么来的
>
> DeepSpeed 和 torchtitan 两条是实测：8 个 CPU 进程，模型每维缩到 1/8，DeepSpeed 的阈值缩到 1/64，结果乘 64 换回原尺寸。torchtitan 那条直接调 PyTorch 的 `fully_shard`，分组方式照抄 torchtitan。每次取回、释放之后记一次，不含分配器的碎片。虚线是 `stage3_max_live_parameters` 的默认值。横轴是 CPU 发出操作的次序，不是时间；GPU 上 CPU 走在前面，前向的下一层会提前开始传。

### 3. 合起来看

| $$N_d = 8$$，每卡 | 常驻 | 临时最高 | 合计 |
|---|---:|---:|---:|
| Megatron | 11.2 GB | 0 | 11.2 GB |
| DeepSpeed，默认阈值 | 3.0 GB | 2.44 GB | 5.4 GB |
| torchtitan | 3.0 GB | 0.65 GB | 3.6 GB |

Table: 参数、梯度、优化器状态合计的显存（不含激活）

换成 Llama 3 8B（$$N = 8 \times 10^9$$），常驻分别约 60、16、16 GB。Megatron 的 60 GB 在 80 GB 的卡上几乎不给激活留位置，所以它要先用 TP、PP 把每张卡管的参数切小。DeepSpeed 的停止线按元素数设，不随模型变大；给它留临时显存时，不能只按一两层估。

## 四、通信：元素数 × 精度 × 次数

### 1. 只数元素会得出错的结论

《并行策略全景》给出的结论是：ZeRO-1 通信 $$2N$$ 个元素，ZeRO-3 是 $$3N$$。只看这两个数，ZeRO-3 多传一半。要比较三个框架，还得再乘两样东西：每次用什么精度，一个 step 做几遍。

| | 元素数 | × 精度，得到字节 / 参数 | × 次数 |
|---|---|---|---|
| Megatron | RS + AG = $$2N$$ | 梯度 fp32 4 + 参数 bf16 2 = 6 | 1 |
| DeepSpeed Stage 3 | AG + AG + RS = $$3N$$ | 2 + 2 + 梯度 bf16 2 = 6 | $$m$$ |
| torchtitan | AG + AG + RS = $$3N$$ | 2 + 2 + 梯度 fp32 4 = 8 | $$m$$ |

Table: DP 通信的三个因子（默认设置）

- **乘上精度，Megatron 和 DeepSpeed 一样**：都是 6 字节。DeepSpeed 多取一次参数，但它的梯度是 bf16，正好抵消。
- **乘上次数，差距才拉开**：累积 $$m$$ 次，后两家就多 $$m$$ 倍。

### 2. 为什么有的乘 m，有的不乘

下图是 $$m = 4$$ 的一个 step，每个格子是一次通信，数字是每个参数的字节：

![累积 4 个 micro-batch 时每个参数的通信：Megatron 归约一次、取回一次共 6 字节，DeepSpeed 24 字节，torchtitan 32 字节](/img/in-post/megatron-deepspeed-torchtitan-architecture-and-source-guide-comm-by-m.svg)

原因在有没有地方放：

- **Megatron 有完整的梯度 buffer**，前三个 micro-batch 的梯度直接加在本地，最后一次才归约。参数也一直是完整的，更新之后补齐一次就够。
- **另两家没有**。梯度反向完就要归约成 $$1/N_d$$，才能释放完整的那份；参数用完就扔，下一个 micro-batch 只能重取。

所以乘不乘 $$m$$，和常驻多不多，是同一个选择的两面。

换成同一个 1.5B 模型、$$N_d = 8$$，每次通信每卡要发 7/8 份：

| 每 step 每卡发出 | $$m = 1$$ | $$m = 4$$ | $$m = 8$$ |
|---|---:|---:|---:|
| Megatron | 7.9 GB | 7.9 GB | 7.9 GB |
| DeepSpeed Stage 3，上界 | 7.9 GB | 31 GB | 63 GB |
| torchtitan，上界 | 10.5 GB | 42 GB | 84 GB |

Table: 同模型、同卡数时 DP 通信随 m 的变化（按公式）

> [!NOTE] 后两行为什么是上界
>
> 公式假设每个参数都取回两次。两家都有可以不取第二次的参数：
>
> - **DeepSpeed**：前向后半段取回的参数留到反向。这个模型实测每个 micro-batch 取回 1.34N，共发出 6.1 GB，不是 7.9 GB。
> - **torchtitan**：embedding 的反向不读权重，输出层前向后不释放，这两块只取一次。词表占这个模型的 35%，所以每个 micro-batch 实测 9.6 GB。
>
> 模型变大时，词表的占比和能留到反向的比例都下降，两家都越来越接近公式。

### 3. 次数能不能降下来

能，但都要拿显存换：

| | 做法 | 每 step 字节 / 参数 | 代价 |
|---|---|---:|---|
| torchtitan | `fsdp_defer_gradient_reduction=True` | $$2(m + 1) + 4$$ | 累积期间留着完整的梯度；参数从反向留到下一次前向 |
| torchtitan | 再加 `fsdp_reshard_after_forward="never"` | 6 | 完整的参数也一直留着 |
| DeepSpeed | `engine.coalesce_grad_reduction()` | $$4m + 2$$ | 累积期间留着完整的梯度；参数仍每次取回 |
| 都适用 | 加大 micro-batch，减小 $$m$$ | 按新的 $$m$$ 算 | 激活变多 |

Table: 减少通信次数的几种做法

$$m = 4$$ 时实测 torchtitan 的三种设置，每个参数发 29.2、12.6、6.35 字节，公式是 32、14、6。前两个少，是因为词表矩阵不用每次都取；最后一个多出 0.35，是词表矩阵在反向末尾又被预取了一次。

torchtitan 的两个开关全打开，通信就和 Megatron 一样是 6 字节，临时显存也和 Megatron 一样要放完整的参数和梯度。《并行策略全景》的[「m 个 micro-batch 时 all-gather 几次」](/parallelism-strategies-which-state-to-shard.html#32-m-个-micro-batch-时-all-gather-几次)一节有逐步的推导。

### 4. 通信的形状

总量之外，形状也不同，影响能不能和计算重叠：

- **Megatron 是两大块**：归约在最后一个反向里按 bucket 陆续发出，取回在下一个前向里陆续发出。两个 `--overlap-*` 开关打开后，都与计算同时进行。
- **另两家是很多小块**：每层三次，分散在整个前反向里。要靠预取把下一层的通信藏在这一层的计算后面。只要每层的通信比计算短，就能藏住；反过来，每一层都会露出一截。

第六章用这一点得出选型的判据。

## 五、进程组与 1F1B：写在哪一层

### 1. 谁持有分片，谁发起通信

同样的职责，三个框架分给了不同的类。黄色是持有分片、发起集合通信的类：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：三个框架的分工：Megatron 是 DDP + DistributedOptimizer 两个类，DeepSpeed 是 ZeRO 优化器包装类，torchtitan 是 FSDP 负责一切通信
flowchart TB
    subgraph MG["Megatron Core"]
        direction TB
        MG_S["<b>schedules.py</b><br/>经 4 个回调驱动 DDP"]
        MG_D["<b>DistributedDataParallel</b><br/>• _ParamAndGradBuffer<br/>• 梯度 hook / reduce-scatter<br/>• 前向 pre-hook 发起参数 all-gather"]
        MG_O["<b>DistributedOptimizer</b><br/>• fp32 主参数 $$1/N_d$$ 分片<br/>• Adam 后写回本 rank 的 bf16 段"]
        MG_M["<b>模型层：core/transformer</b><br/>必须用它的层写"]
        MG_S --> MG_D
        MG_D <--> MG_O
        MG_D --> MG_M
        MG_O ~~~ MG_M
    end
    subgraph DS["DeepSpeed"]
        direction TB
        DS_E["<b>DeepSpeedEngine</b><br/>• forward / backward / step<br/>• 判断梯度累积边界"]
        DS_Z["<b>ZeRO 优化器包装类</b><br/>• stage_1_and_2 / stage3<br/>• 分片 + hook + 全部通信"]
        DS_U["<b>用户 optimizer</b><br/>只看到 fp32 分区"]
        DS_M["<b>任意 nn.Module，零侵入</b><br/>Stage 3 下参数是空壳"]
        DS_E --> DS_Z
        DS_Z --> DS_U
        DS_E --> DS_M
        DS_U ~~~ DS_M
    end
    subgraph TT["torchtitan"]
        direction TB
        TT_T["<b>Trainer.train_step</b><br/>不发参数和梯度的通信"]
        TT_F["<b>fully_shard（FSDP2）</b><br/>• hook 内 unshard / reshard<br/>• reduce-scatter，全部通信"]
        TT_O["<b>torch.optim.AdamW</b><br/>普通优化器，更新 fp32 分片"]
        TT_M["<b>Module 协议 + ShardingConfig</b><br/>参数是 DTensor"]
        TT_T --> TT_F
        TT_T --> TT_O
        TT_F --> TT_M
        TT_F ~~~ TT_O
        TT_O ~~~ TT_M
    end
    classDef comm fill:#fde68a,stroke:#b45309;
    classDef plain fill:#e0f2fe,stroke:#0369a1;
    class MG_D,MG_O,DS_Z,TT_F comm;
    class MG_M,DS_M,DS_U,TT_M,TT_O plain;
```

- **Megatron 分成两个类**：DDP 管通信，优化器管切分，两者通过回调配合。能把重叠做得很细，但改一处常要动另一处。
- **DeepSpeed 收进一个包装类**：用户的优化器和模型都被它接管，对外只露出三个调用。
- **torchtitan 全交给 FSDP**：优化器就是普通的 `torch.optim.AdamW`，不知道参数被切过。

### 2. 同样 8 张卡，三种分组

![8 张卡的三种分组](/img/in-post/compare-f6-process-groups.svg){: .clickable alt="三行各 8 个 rank 小卡片，卡内色条含义标在每行右侧：Megatron TP2×PP2×DP2 色条＝TP 组（TP [0,1][2,3][4,5][6,7]、DP [0,2][1,3][4,6][5,7]、PP [0,4][1,5][2,6][3,7]）；DeepSpeed ZeRO-3 色条＝同一 DP 组（DP [0..7]）；torchtitan dp_shard4×TP2 色条＝dp_shard 组（TP [0,1][2,3][4,5][6,7]、dp_shard [0,2,4,6][1,3,5,7]）。"}

第一行和第三行是[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#三8-卡任务与进程组)和[《torchtitan》](/torchtitan-architecture-and-source-guide.html#二devicemesh-与-dtensor一张网格一份布局)里的分组，都把 TP 放在最内维，让通信最频繁的卡挨在一起。组从哪来不同：

- **Megatron 自己枚举**：`RankGenerator(order="tp-cp-ep-dp-pp")` 算出每种组的成员，装进 `ProcessGroupCollection`，显式传给各个对象。
- **DeepSpeed 优先用别人的**：外部传入 `mpu` 就问它要；没有就把全部卡当作一个 DP 组。
- **torchtitan 用网格**：把全部卡排成有名字的多维数组，按轴名取组。

<details markdown="1"><summary>三框架进程组管理的完整对照表</summary>

|   | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| 数据结构 | ProcessGroupCollection<br/>模块级全局变量 + get_*_group()（弃用中） | 模块级 mpu 委托 + 字典 | ParallelismContext 持有的 DeviceMesh 视图 |
| rank 排布 | RankGenerator(order="tp-cp-ep-dp-pp") | 外部 mpu 决定；pipe 用 ProcessTopology | _unflatten 的维度顺序 (pp, dp_replicate, dp_shard, cp, tp) |
| DP 组 | dp / dp-cp / expt-dp / intra-inter 两层 | world 克隆 或 mpu.get_data_parallel_group() | dp_shard / dp_replicate / loss（dp×cp） |
| TP 组 | tp；expert-tp 可与 dense-tp 不同 | mpu 或 AutoTP 的 mesh | tp |
| PP 组 | pp + embedding / position-embedding 组 | PipelineParallelGrid | pp（stage 之间由 PipelineStage 自己 send/recv） |
| CP 组 | cp；梯度在 dp-cp 上归约 | sequence-parallel 组（Ulysses） | cp；fully_shard 把 dp_shard×cp 合成 shard 维 |
| EP 组 | ep / tp-ep / tp-ep-pp / expt-dp | ep 与 expt-dp，按 ep_size 命名 | ep / edp_shard |
| ZeRO/FSDP 分片组 | intra_distributed_optimizer_instance | dp（Stage 3 另有 hpZ 二级组） | dp_shard（+cp） |
| gloo 孪生 | 每组一个 | — | — |
| 显式传递 | pg_collection，新代码的要求 | mpu 参数 | parallelism_context 到处传 |

Table: 三框架进程组管理的对照表

</details>

### 3. 同一个调度，三种写法

1F1B 规定每个 stage 先做哪个前向、再做哪个反向。2 个 stage、4 个 micro-batch 时，三个框架的计算顺序完全相同，写在代码里的样子不同：

![PP=2、4 个 micro-batch 的 1F1B：上面是两个 stage 的计算次序，下面是 stage 0 在 Megatron、DeepSpeed、PyTorch 里的写法](/img/in-post/megatron-deepspeed-torchtitan-architecture-and-source-guide-1f1b-three-forms.svg)

| | Megatron：三段循环 | DeepSpeed：指令流 | PyTorch：动作表 |
|---|---|---|---|
| 顺序写在哪 | `forward_backward_pipelining_without_interleaving()` 的代码里 | `TrainSchedule.steps()` 每次产出一组指令 | 一串 `_Action` |
| 谁来执行 | 函数自己 | `PipelineEngine._exec_schedule()` 查表调用 | `_PipelineScheduleRuntime` 逐个解释 |
| 换一种调度 | 另写一个函数，交错版约一千行 | 另写一个生成器，如 `DualPipeVSchedule` | 换一张表 |
| 和参数切分组合 | 与自己的 DDP、优化器深度配合 | 只能配 Stage 0、1 | 取回和归约也是表里的动作 |

Table: 1F1B 在三个框架里的写法

越往右越容易改，越往左越容易做到极致：Megatron 没有解释开销，能把发和收打包成一次通信；PyTorch 每个动作都要经过一次派发，换来 zero-bubble 这类新调度只需换表。

> [!NOTE] PyTorch 的表和实际执行
>
> - 单 stage 的 `Schedule1F1B` 实际走自己的过程式循环，不查表；交错和 zero-bubble 才由 `_PipelineScheduleRuntime` 执行，见[《torchtitan》](/torchtitan-architecture-and-source-guide.html#七流水线逐行读动作表)。
> - 直接打印 `Schedule1F1B._get_pipeline_order()`，最后一个 stage 的前向编号是 `1F1` 到 `1F4`，比实际大 1。这只影响显示，执行时的编号从 0 数起。

> [!NOTE] Java 经验参照：三种调度写法
>
> 这三种写法在 Java 后端里都见过：过程式循环是把流程写死在方法体里；`TrainSchedule.steps()` 是 `Iterator`，把"下一步做什么"交给调用方逐个取；`_Action` 表加 `_PipelineScheduleRuntime` 是解释器那一套——流程变成数据，执行器查表派发，于是改流程只用改数据。不一样的地方：这里的表是启动时一次生成的静态表，不像 JVM 那样有热点编译把解释开销抹掉，所以每步的派发开销是实打实付出的，这正是 Megatron 坚持过程式的理由。

## 六、怎么选

### 1. 先看模型能不能改写

三个框架对模型代码的要求不同，这常常先于性能把选项筛掉：

- **DeepSpeed 接受任意 `nn.Module`**。已有的训练脚本，包上 engine 就能开 ZeRO-3。
- **Megatron 要用 `megatron/core/transformer` 的层**，外部模型要重写并转换权重。
- **torchtitan 要用它的 Module 协议**，层是普通的 PyTorch 代码，改写量小一些。

### 2. 再看完整的参数和梯度放不放得下

把每张卡在 TP、PP 之后要管的参数记作 $$N_{\text{local}} = N/(N_t N_p)$$。Megatron 的默认做法要常驻 $$(6 + 12/N_d)N_{\text{local}}$$ 字节：

- **放得下**：留着它，通信就不乘 $$m$$。
- **放不下**：要么加大 TP、PP 把 $$N_{\text{local}}$$ 降下来，要么连参数一起切，用 ZeRO-3 或 FSDP2。TP、PP 需要框架支持模型的切法；切参数则对模型没有要求。

### 3. 再看通信能不能被计算盖住

切参数的两家，通信和计算都要做 $$m$$ 遍。由此得到一条判据：**多累积几次，摊不薄 ZeRO-3 和 FSDP2 的通信**。拿同一个 1.5B 模型算一遍，假设 DP 组跨节点，每张卡 50 GB/s：

- **一个 micro-batch 的计算**：一条 8192 个 token 的序列，约 $$(6 \times 1.236 \times 10^9 + 12 \times 16 \times 2048 \times 8192) \times 8192 \approx 8.7 \times 10^{13}$$ FLOP。按 H100 的 989 TFLOPS、跑到一半算，约 0.18 s。
- **一遍 DP 通信**：Megatron 7.9 GB，约 0.16 s；DeepSpeed 按 $$3N$$ 的上界也是 7.9 GB；torchtitan 按上界 10.5 GB，约 0.21 s。

| 通信时间 / 计算时间 | $$m = 1$$ | $$m = 4$$ | $$m = 16$$ |
|---|---:|---:|---:|
| Megatron | 0.89 | 0.22 | 0.06 |
| DeepSpeed Stage 3，上界 | 0.89 | 0.89 | 0.89 |
| torchtitan，上界 | 1.19 | 1.19 | 1.19 |

Table: 跨节点时 DP 通信与计算的比例（推算，计算按 50% 利用率假设）

后两行是上界。这个模型按实测的字节算，是 0.70 和 1.09；模型越大越接近上界。它不会因为 $$m$$ 变大而下降，Megatron 的比例则随 $$m$$ 成反比下降。比例接近或超过 1，通信就可能比计算长，预取也藏不住，step 时间跟着变长。所以：

- **累积多、DP 组跨节点、带宽又紧**：不宜用默认设置的 ZeRO-3 或 FSDP2。用 Megatron 的分布式优化器，或者打开 torchtitan 那两个开关。
- **非切参数不可时**，要降的是这个比例本身：每个 micro-batch 多放 token；先用 TP 把 $$N_{\text{local}}$$ 降下来；把 FSDP 的组限制在节点内，跨节点只归约梯度（HSDP）。单个节点内的 NVLink 带宽高几倍，比例随之下降。

[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)把同样的算法用到 70B、1024 张卡上。

### 4. 一张决策图

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：由模型约束、显存和通信三个判断得出的选型
flowchart TB
    Q1{"模型能改写成<br/>框架自己的层吗"}
    Q2{"切完 TP、PP 后，完整参数和<br/>fp32 梯度放得下吗"}
    Q3{"经常要改并行策略吗"}
    Q4{"累积多、跨节点、带宽紧吗"}
    DS["<b>DeepSpeed</b><br/>• 包裹任意 nn.Module<br/>• ZeRO-3，可卸载到 CPU<br/>• 通信紧时加大 micro-batch"]
    MG["<b>Megatron-LM</b><br/>• 分布式优化器<br/>• 通信不乘 m<br/>• TP、PP、MoE 都手写了重叠"]
    TT["<b>torchtitan</b><br/>• FSDP2 + TP<br/>• 并行度是配置里的几个数"]
    TT2["<b>先降通信比例</b><br/>• 加大 TP 或 micro-batch<br/>• 延迟归约，或 HSDP"]
    Q1 -->|"不能"| DS
    Q1 -->|"能"| Q2
    Q2 -->|"放得下"| Q3
    Q2 -->|"放不下，要切参数"| Q4
    Q3 -->|"不常改，要跑得最快"| MG
    Q3 -->|"常改，做研究"| TT
    Q4 -->|"否"| TT
    Q4 -->|"是"| TT2
    TT2 --> TT
    classDef q fill:#f5f5f5,stroke:#607d8b
    classDef d fill:#fff3e0,stroke:#b45309
    classDef m fill:#e3f2fd,stroke:#1565c0
    classDef t fill:#e8f5e9,stroke:#2e7d32
    class Q1,Q2,Q3,Q4 q
    class DS d
    class MG m
    class TT,TT2 t
```

三个框架的边界在移动：Megatron 有了切参数的 Megatron-FSDP，DeepSpeed 的 AutoTP 能与 ZeRO-3 组合。具体到某个版本，再对照下表：

|   | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| 数据并行 | ZeRO-1（分布式优化器）；Megatron-FSDP 可到 ZeRO-3 | ZeRO-1 / 2 / 3，可卸载到 CPU、SSD | FSDP2（ZeRO-3）、HSDP；没有 ZeRO-1 / 2 |
| 模型并行 | TP + SP、PP、CP、EP 全套 | AutoTP 或外部 TP；自带 PP；Ulysses；EP | TP + SP、PP、CP、EP 全套 |
| 配置 | 几百个命令行参数，启动时检查约束 | JSON | Python 函数，有类型检查 |
| 调试 | 参数随时可读；要懂 buffer 布局 | 参数常是空张量，要借出来才能读 | 分片自带形状；FSDP 的通信在 hook 里 |
| checkpoint | 按偏移还原后可换并行度 | 按 rank 存，换并行度先转换 | DCP 直接换并行度 |
| 主要代价 | 代码耦合深，外部模型接入难 | 六个阈值要调；Stage 2、3 不能配流水线 | 依赖 PyTorch 侧的实现是否到位 |

Table: 三框架取舍表

### 5. 三条路在哪里分开，又在哪里合流

把前面几章叠在一起看。三个框架在「切什么」上分开；到了「谁发起通信」，DeepSpeed 和 torchtitan 走到了一起，Megatron-FSDP 也加入进来；到 checkpoint 又因为容器不同再次分开：

```mermaid
%% 图：三个框架从同一个问题分叉、合流、再分叉的四层
flowchart TB
    Q["<b>同一个问题</b><br/>• 一张卡放不下完整的参数、梯度与优化器状态<br/>• 谁来切，切出来的那一份住在什么容器里"]

    Q --> MS
    Q --> DS
    Q --> TS

    MS["<b>Megatron：切字节区间（第二章）</b><br/>• 参数先拍进一段连续 buffer<br/>• 切点按字节落，可落在参数内部<br/>• 容器：_ParamAndGradBuffer"]
    DS["<b>DeepSpeed：切每个参数（第二章）</b><br/>• 每个参数各自 pad 后均分<br/>• 分片是带 ds_* 属性的张量<br/>• 容器：ds_tensor"]
    TS["<b>torchtitan：切每个参数（第二章）</b><br/>• 每个参数沿一维切，多数是 Shard(0)<br/>• 分片自带 mesh 与全局形状<br/>• 容器：DTensor"]

    MS --> MC["<b>通信由优化器与 DDP 发起（第四章）</b><br/>• 反向末尾：reduce-scatter 梯度<br/>• 下一步前向：all-gather 参数<br/>• 每个 step 共 2N 个元素"]
    DS --> HK
    TS --> HK
    MS -.->|"Megatron-FSDP 切参数时"| HK

    HK["<b>通信由每层的 hook 发起（第三、四章）</b><br/>• 前向、反向前取回参数<br/>• 算完释放<br/>• 每个 micro-batch 共 3N 个元素"]

    MC --> MK["<b>checkpoint 按字节区间（第二章）</b><br/>• dist_checkpointing 的 ShardedTensor<br/>• 靠 buffer 偏移重建参数"]
    HK -->|"私有约定"| DK["<b>checkpoint 按 rank（第二章）</b><br/>• ZeRO 分区原样落盘<br/>• 换并行度先转 universal"]
    HK -->|"分片自描述"| TK["<b>checkpoint 按参数名（第二章）</b><br/>• DCP 直接读写 DTensor<br/>• 换并行度就是一次重分片"]
```

三家都在往同一个方向走：分片的信息从框架内部的偏移和约定，变成数据自己带着的属性。Megatron-FSDP v2 给参数、梯度、优化器状态各写一个放法，DeepSpeed 用 DeviceMesh 表达 AutoTP，torchtitan 用 `ShardingConfig` 声明布局。

## 七、8 卡的预期账与核对方法

选好配置之后，先算出该看到什么数，再去跑。对得上，说明配置真的按预想生效；对不上，差在哪一项也能看出来。这一章对三篇导读里的 8 卡配置各算一遍。**除了 DeepSpeed 的 DP 通信，都是预测，没有实测**。配置全文在[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#1-一份-8-卡的-runsh)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#1-一份-json-配置)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html#1-一次运行是一个-python-函数)。

### 1. 预测

| 每卡 | Megatron<br/>TP 2 × PP 2 × DP 2 | DeepSpeed<br/>ZeRO-3，DP 8 | torchtitan<br/>FSDP 4 × TP 2 |
|---|---:|---:|---:|
| 要管的参数 $$N_{\text{local}}$$ | 375M | 1,498M | 618M |
| 常驻：参数 | 0.75 GB | 0.38 GB | 0.62 GB |
| 常驻：梯度 | 1.50 GB | 0.38 GB | 0.62 GB |
| 常驻：优化器状态 | 2.25 GB | 2.25 GB | 1.24 GB |
| **常驻合计** | **4.50 GB** | **3.00 GB** | **2.47 GB** |
| 每 step 的 micro-batch 数 $$m$$ | 8 | 2 | 1 |
| 每 step 发出：DP | 1.1 GB | 12.3 GB（实测） | 3.5 GB |
| 每 step 发出：TP | 10.7 GB | — | 4.3 GB |
| 每 step 发出：PP | 0.13 GB | — | — |

Table: 三份 8 卡配置的预测值

DP 通信按[第四章](#四通信元素数--精度--次数)的三个因子算，再乘 $$(N_d - 1)/N_d$$：

- **Megatron**：$$6 \times 375\text{M} \times 1/2 \approx 1.1$$ GB，$$m = 8$$ 不影响。
- **DeepSpeed**：$$6 \times 1{,}498\text{M} \times 7/8 \times 2 \approx 15.7$$ GB。这是每个参数都取回两次的上界。默认阈值下实测 12.3 GB：两个 micro-batch 各取回 1.34N、归约 N。
- **torchtitan**：共用的词表单元只取一次，要逐项算：

| 这一项 | 算式 | 每卡 |
|---|---|---:|
| 前向 all-gather | $$2N/2$$ 字节 | 1.236 GB |
| 反向 all-gather，词表单元不用再取 | $$2N/2$$ − 128256 × 2048 字节 | 0.973 GB |
| reduce-scatter，fp32 | $$4N/2$$ 字节 | 2.472 GB |
| 小计 × 3/4 | 4.681 × 3/4 | 3.51 GB |

Table: torchtitan 每 step 的 DP 通信逐项（TP 2，所以都除以 2）

TP 和 PP 传的是激活，与参数量无关：

- **Megatron 的 TP**：每层每个 micro-batch 10 次集合通信，前向 4 次、反向 6 次。反向多出的 2 次，是列切层为了算权重梯度，把输入再 all-gather 一遍。每次 $$8192 \times 2048 \times 2 \times 1/2 \approx 16.8$$ MB，乘 10 次、8 层、$$m = 8$$。
- **torchtitan 的 TP**：列切层把 all-gather 后的输入留到反向，所以每层 8 次。一个 micro-batch 有两条序列，每次 33.6 MB，乘 8 次、16 层。
- **Megatron 的 PP**：每张卡每个 micro-batch 只往一个方向发一份 16.8 MB，乘 $$m = 8$$。

### 2. 集合通信的次数

字节数在 profiler 里不直接显示，次数可以直接读到，而且能验证结构：

| 每 step 每卡 | all-gather | reduce-scatter |
|---|---|---|
| Megatron 的 DP | 约等于 bucket 数 | 约等于 bucket 数 |
| Megatron 的 TP | 6 次 × 8 层 × 8 = 384 | 4 次 × 8 层 × 8 = 256 |
| DeepSpeed | 23 次 × 2 = 46（实测）；同一批预取的参数合成一次，所以不等于层数 | 26 次 × 2 = 52（实测）；攒满一个 bucket 发一次 |
| torchtitan 的 DP | 16 层 × 2 + 词表单元 1 = 33 | 17 |
| torchtitan 的 TP | 4 次 × 16 层 = 64 | 4 次 × 16 层 = 64 |

Table: 集合通信次数的预测

### 3. 用探针读数

探针在每个 step 的边界读显存，再挑几步用 `torch.profiler` 数 NCCL 的 kernel。step 边界上激活已经释放，这时的 `allocated` 就是常驻：

```python title="probe_memory.py：读常驻显存、数集合通信（节选）"
import contextlib, re
from collections import Counter
import torch
from torch.profiler import ProfilerActivity, profile

# kernels are named like ncclDevKernel_AllGather_RING_LL, ncclDevKernel_ReduceScatter_...
COLL = re.compile(r"nccl(?:Dev)?Kernel_(AllGather|ReduceScatter|AllReduce|SendRecv)", re.I)

@contextlib.contextmanager
def probe_step(records: list, count_comm: bool = False):
    torch.cuda.synchronize()
    resident = torch.cuda.memory_stats()["allocated_bytes.all.current"]   # activations are gone here
    torch.cuda.reset_peak_memory_stats()
    prof = profile(activities=[ProfilerActivity.CUDA]) if count_comm else contextlib.nullcontext()
    with prof:
        yield
        torch.cuda.synchronize()
    comm = Counter()
    if count_comm:
        for evt in prof.key_averages():
            if m := COLL.search(evt.key):
                comm[m.group(1)] += evt.count
    records.append(dict(resident=resident, comm=dict(comm),
                        peak=torch.cuda.memory_stats()["allocated_bytes.all.peak"]))
```

跑过几步之后再取数：第一步还没有优化器状态，torchtitan 前两步还在为录制 CUDA graph 做准备。

- **常驻对不上**：先看梯度是否在 step 边界被释放。Megatron 的梯度 buffer 只置零、不释放，应当算进去；torchtitan 的 `.grad` 在下一次 `zero_grad()` 才释放，读数的位置不同就会差 0.62 GB。DeepSpeed 偏高时，看有多少小参数低于 `stage3_param_persistence_threshold` 而没被切开。
- **次数对不上**：多半是某个开关没生效。例如 torchtitan 看到 17 次 all-gather 而不是 33 次，说明前向后没有释放参数。
- **峰值不用对**：峰值还包含激活、临时参数和 NCCL 的 buffer。它怎样估，见[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html#四激活的字节账sbh34--5ash)。

次数和字节的类型可以对着[《并行策略全景》的五元组表](/parallelism-strategies-which-state-to-shard.html#1-五元组大表)逐行找。

## 八、本文小结

1. **同口径比，常驻差近四倍**：8 路数据并行时，Megatron 7.5 字节 / 参数，DeepSpeed 和 torchtitan 都是 2。后两家还要给临时的完整参数留地方；DeepSpeed 默认设置下实测最高 2.44 GB，torchtitan 0.65 GB。
2. **通信差在次数**：默认精度下一遍是 6、6、8 字节 / 参数；Megatron 每个 step 一遍，另两家每个 micro-batch 一遍。
3. **两笔账是一个选择**：把完整的参数和梯度留在卡上，就只传一遍；不留，就每个 micro-batch 都传。
4. **判据**：累积多、跨节点带宽紧时，默认的 ZeRO-3 和 FSDP2 摊不薄通信；要么留住参数和梯度，要么降低每个 micro-batch 的通信计算比。
5. **容器决定可组合性**：字节区间最快，`ds_tensor` 最灵活，`DTensor` 自带形状和放法，换并行度、换调度最容易。

本篇用的模型只有 1.5B 个参数、8 张卡。模型换成 70B、卡换成 1024 张时，TP、PP、DP 各取多少，下一篇 [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)一步步算出来。

三个框架的源码位置表在各自导读的「本文小结」里。本篇额外用到的是：

| 路径 | 内容 | 本文 |
|---|---|---|
| Megatron `megatron/core/optimizer/param_layout.py` | `pad_param_start()`、`pad_bucket_end()`：buffer 的对齐规则 | 第二章 |
| DeepSpeed `deepspeed/runtime/zero/partitioned_param_coordinator.py` | 取回、预取、释放的规则 | 第三章 |
| DeepSpeed `deepspeed/runtime/pipe/schedule.py` | `TrainSchedule.steps()`、`DualPipeVSchedule` | 第五章 |
| torchtitan `torchtitan/distributed/fsdp.py`、`training_engine.py` | 词表单元不释放；延迟归约的三个开关 | 第三、四章 |
| PyTorch `torch/distributed/pipelining/schedules.py` | `_Action`、`_PipelineScheduleRuntime` | 第五章 |

Table: 本篇涉及的源码位置

配套代码在 [`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training)：`03_06_one_param.py` 打印第二章三列对照图的全部数字，并断言三个框架更新后的参数一致，是单进程模拟；`06_compare_toys.py` 用两个 CPU 进程打印四种切法。都不需要 GPU。

## 九、自测

1. 都用 $$N_d$$ 路数据并行，三个框架每参数常驻多少字节？$$N_d$$ 很大时各趋向多少？

   <details markdown="1"><summary>答案</summary>

   Megatron 是 $$2 + 4 + 12/N_d$$，趋向 6：完整的 bf16 参数和 fp32 梯度切不掉。DeepSpeed Stage 3 和 torchtitan 都是 $$16/N_d$$，趋向 0，但还要给临时取回的完整参数留显存，那一部分不随 $$N_d$$ 下降。

   </details>

2. 「ZeRO-3 通信 $$3N$$，ZeRO-1 通信 $$2N$$，所以多一半」，这句话漏了什么？

   <details markdown="1"><summary>答案</summary>

   漏了精度和次数。Megatron 的梯度是 fp32，DeepSpeed 的是 bf16，一遍都是 6 字节 / 参数，一样多。真正的差别是次数：前者每个 step 一遍，后者每个 micro-batch 一遍。

   </details>

3. 每个 step 有 4 个 micro-batch，都只开数据并行。三个框架的 DP 通信各是多少字节 / 参数（不计 $$(N_d-1)/N_d$$）？

   <details markdown="1"><summary>答案</summary>

   Megatron $$4 + 2 = 6$$；DeepSpeed $$(2 + 2 + 2) \times 4 = 24$$；torchtitan $$(2 + 2 + 4) \times 4 = 32$$。

   </details>

4. 跨节点训练时 FSDP2 的通信盖不住。把累积次数从 4 加到 16，有用吗？

   <details markdown="1"><summary>答案</summary>

   默认设置下没用。通信和计算都多做四遍，比例不变。有用的是改变每个 micro-batch 的比例（多放 token、加大 TP），或者减少次数（延迟归约、前向后不释放），代价是显存。

   </details>

5. 同一个参数，DeepSpeed 累加后的梯度是 0.78125，Megatron 是 0.78003，为什么更新后的参数还是一样？

   <details markdown="1"><summary>答案</summary>

   差别来自累加的精度：bf16 对 fp32。第一步 Adam 的更新量约等于学习率乘梯度的正负号，梯度差一点不影响它。差别留在 $$m$$ 和 $$v$$ 里，以后的 step 会慢慢显出来。

   </details>

6. 换一种流水线调度，三个框架各要动什么？

   <details markdown="1"><summary>答案</summary>

   Megatron 另写一个执行函数；DeepSpeed 另写一个指令生成器，执行器不变；PyTorch 换一张动作表，取回、归约、收发由同一组变换函数插进去。

   </details>

7. torchtitan 的 8 卡配置里，profiler 数到 33 次 FSDP 的 all-gather，怎么来的？

   <details markdown="1"><summary>答案</summary>

   16 个 Transformer 层各取回两次，是 32 次；embedding、最后的 norm 和输出层共用权重，合成一个单元，前向后不释放，只取一次。一共 33 次。

   </details>

[^q0]: 同一个模型、8 路数据并行、默认设置：Megatron 每卡常驻 7.5 字节 / 参数，另两家 2 字节，差近四倍，差在完整的 bf16 参数和 fp32 梯度留不留。通信一遍是 6、6、8 字节 / 参数；Megatron 每个 step 一遍，另两家每个 micro-batch 一遍，累积 $$m$$ 次就乘 $$m$$（[第四章](#四通信元素数--精度--次数)）。模型不能改写，选 DeepSpeed；放得下完整的参数和梯度、要跑得最快，选 Megatron；要切参数或者常改并行策略，选 torchtitan，但累积多、跨节点带宽紧时，要先把通信降下来（[第六章](#六怎么选)）。
