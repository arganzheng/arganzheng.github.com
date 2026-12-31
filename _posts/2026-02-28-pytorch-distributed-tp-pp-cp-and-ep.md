---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（13）：分布式 PyTorch（下）——TP、PP、CP 与 EP：把计算也切开"
subtitle: "Distributed PyTorch, Part 2: TP, PP, CP and EP, Splitting the Computation"
tags: [PyTorch, AI, AI-Infra]
catalog: true
date: 2026-02-28 12:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

上篇[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)把训练的五类状态（数据、参数、梯度、优化器状态、激活值）分给多张卡，每一类选择复制还是分片。DDP 只分片数据；FSDP2 把参数、梯度、优化器状态也切成 1/N，算到哪一层就把哪一层的参数凑齐。两者有一个共同点：**每条样本仍在一张卡上从头算到尾**。

这个前提会在四种情况下出问题：

- **一层太大**：凑齐一层的参数、放下它的激活值，一张卡已经很吃力；或者每步传全部参数太慢。
- **层数太多**：模型大到每个节点存一份状态都放不下，而跨节点的带宽又不够逐层凑齐参数。
- **序列太长**：128k 个 token 的一条样本，激活值就超过一张卡。
- **expert 太多**：MoE 模型的参数是稠密模型的许多倍，每个 token 却只用其中几个。

> **一层算不完、层数太多、序列太长、expert 太多，各切哪里？切开之后，卡与卡之间要传什么？[^q0]**

本文继续用上篇那个 2 行 4 列的矩阵 W 和两条样本 x_a = [1, 1]、x_b = [1, 0]，从 TP 的前向、反向一直跟到多维 mesh。

## 一、总览：把计算也切开

### 1. 上篇讲了什么，本文接着讲什么

![DDP、FSDP2 与 TP、PP、CP、EP 对五类状态的决定：本文讲下半部分，计算也切开](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-map.svg)

**说明**：

- **一条样本**：DDP、FSDP2 在 1 张卡上算完；TP、CP、EP 要几张卡合算，PP 是几张卡接力。
- **rank 之间传什么**：上篇传的是梯度和参数，大小由参数量决定；本文的四种策略传的是激活值，大小由 batch 和序列长度决定。
- **时机**：激活值是下一步计算的输入，通信往往在前向的关键路径上，不容易藏到计算后面。这是「计算也切开」的主要代价。

上篇的两样东西在本文直接使用：

- **集合通信原语与成本**：all_reduce = reduce_scatter + all_gather；用 ring 时，每个 rank 的收发量是逻辑量的 (N−1)/N。
- **DTensor 的摆放**：`Shard(dim)` 是沿第 dim 维切开，`Replicate()` 是每卡一份，`Partial()` 是每卡一个加数。Y = XW 切 W 的列，Y 是分片的；切求和的下标，Y 是 `Partial()`。

### 2. 本文的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本文主线：四种切法 → 组合与选择 → 案例
flowchart TB
    P["<b>四种切法，各解决一个问题（第二至五章）</b><br/>• TP（第二章）：一层太大，切一层内部<br/>• PP（第三章）：层数太多，切层与层之间<br/>• CP（第四章）：序列太长，切序列<br/>• EP（第五章）：expert 太多，切 expert"]
    C["<b>组合与选择（第六章）</b><br/>• 多维 mesh<br/>• 决策顺序<br/>• 每种切法的状态与通信"]
    E["<b>案例：70B 与 128k 序列（第七章）</b><br/>• 先选策略<br/>• 再算通信账"]
    P -- "几种切法叠在一起" --> C
    C -- "拿两个真实规模算一遍" --> E
    classDef strat fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef combo fill:#f3e5f5,stroke:#8e24aa,color:#222
    classDef case fill:#f4f4f4,stroke:#888,color:#222
    class P strat
    class C combo
    class E case
```

**说明**：

- **四种切法**是并列的，彼此不依赖，可以单独读：TP 切一层内部的矩阵（[第二章](#二tp切一层内部)），PP 切层与层之间（[第三章](#三pp切层与层之间)），CP 切序列（[第四章](#四cp切序列)），EP 切 expert（[第五章](#五ep切-expert)）。
- **组合与选择**：真实的训练常常几种一起用，用多维 mesh 叠起来（[第六章](#六组合与选择)）。
- **案例**：用公开的模型和硬件规格，推算 70B 模型和 128k 序列该选哪种切法、通信要多久（[第七章](#七案例70b-与-128k-序列)）。

推理没有反向和优化器状态，所以用不到 ZeRO / FSDP；本文只讲训练。

### 3. 符号约定

- **P**：模型参数量（个）
- **N**：某个并行维度上的进程数（并行度）
- **B**：每个进程组一次处理的序列数；**S**：序列长度（token 数）
- **H**：hidden 维度；**L**：Transformer 层数
- **K**：PP 的 stage 数；**M**：PP 的 micro-batch 数

激活值按 bf16 计，每个数 2 字节。「逻辑量」指交给原语的数据大小，all_reduce 按 2 倍计（reduce_scatter 和 all_gather 各一次），与上篇口径相同。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| | **四种切法** | |
| 二 | TP：切一层内部 | 列并行与行并行、反向的通信、PyTorch 的 API、Sequence Parallel、异步 TP |
| 三 | PP：切层与层之间 | 气泡、GPipe 与 1F1B、PyTorch 的 API |
| 四 | CP：切序列 | Ring Attention、zigzag 切分、PyTorch 的 API |
| 五 | EP：切 expert | dispatch 与 combine、负载不均 |
| | **合起来用** | |
| 六 | 组合与选择 | 多维 mesh、决策顺序、两张汇总表 |
| 七 | 案例：70B 与 128k 序列 | 选策略，算通信账 |
| 八 | 本文小结 | |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、TP：切一层内部

**张量并行**（Tensor Parallel，TP）把一个 Linear 层的权重矩阵切开，TP 组内的每个 rank 用自己那一块算一部分输出，**处理的是同一份数据**。

### 1. 两种切法：列并行与行并行

#### 1.1 原理

一个 Linear 层 Y = XW，X 是 [tokens, H_in]，W 是 [H_in, H_out]。切 W 有两种方向：

| 切法 | 每个 rank 持有 | 本地计算 | 输入 | 输出 | 通信 |
|---|---|---|---|---|---|
| 列并行（Colwise）<br/>按输出维切 | W = [W₀ \| W₁ \| W₂ \| W₃]<br/>W 的 H_out/N 列 | Yᵢ = X Wᵢ | X 完整（复制） | Yᵢ 是 Y 的第 i 段列<br/>Y = [Y₀ \| Y₁ \| Y₂ \| Y₃]：各 rank 的输出互不重叠，拼起来才是 Y | 无 |
| 行并行（Rowwise）<br/>按输入维切 | W = [W₀ ; W₁ ; W₂ ; W₃]<br/>W 的 H_in/N 行 | Zᵢ = Xᵢ Wᵢ | Xᵢ 是 X 的第 i 段列（分片） | Zᵢ 是完整形状的部分和<br/>Z = Z₀ + Z₁ + Z₂ + Z₃：各 rank 的输出必须相加 | all_reduce |

Table: 列并行与行并行的两种切法

列并行的输入是复制的、输出是分片的；行并行的输入是分片的、输出是部分和。**列并行的输出分片形状恰好是行并行需要的输入分片**，所以两者可以直接相连，中间不用通信：

![列并行接行并行：中间无需通信](/img/in-post/pytorch-distributed-training-tp-colwise-then-rowwise.svg)

这正是 Transformer MLP 的结构：第一个 Linear（H → 4H）列并行，激活函数逐元素在分片上独立算，第二个 Linear（4H → H）行并行，末尾一次 all_reduce。中间 4H 维的激活从头到尾都是分片的，**不需要凑齐**，整个 MLP 前向只通信一次。

#### 1.2 数值例子

两条样本摞成 X = [[1, 1], [1, 0]]，每行一个 token。第一层是 W，第二层取 V = [[1, 0], [0, 1], [1, 1], [1, −1]]（省去激活函数，便于手算）。单卡的结果是：

- Y = XW = [[6, 8, 10, 12], [1, 2, 3, 4]]
- Z = YV：第一行是 [6 + 10 + 12, 8 + 10 − 12] = [28, 6]，第二行是 [1 + 3 + 4, 2 + 3 − 4] = [8, 1]

两张卡做 TP：

![TP 前向的数值：W 按列切、V 按行切，最后 all_reduce 得到与单卡相同的结果](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-tp-forward.svg)

**说明**：

1. **列并行**：rank 0 用 W 的前两列，算出 Y 的前两列 [[6, 8], [1, 2]]；rank 1 算出后两列 [[10, 12], [3, 4]]。Y 的摆放是 `Shard(1)`。
2. **行并行**：V 的前两行正好与 Y 的前两列相乘，所以 rank 0 直接用手里的 Y 乘 V 的前两行，得 [[6, 8], [1, 2]]；rank 1 得 [[22, −2], [7, −1]]。Z 的摆放是 `Partial()`，两边都只是加数。
3. **all_reduce**：6 + 22 = 28，8 − 2 = 6，1 + 7 = 8，2 − 1 = 1，与单卡一致。

### 2. 反向也要通信：f 和 g

训练不只有前向。把列并行和行并行的边界看成两个算子 f 和 g（Megatron-LM 的记法）：

![f 和 g 的前向与反向](/img/in-post/pytorch-distributed-training-tp-f-and-g.svg)

| 算子 | 前向 | 反向 |
|---|---|---|
| f | 恒等（X 已复制，直接用） | all_reduce（每个 rank 算出的 ∂L/∂X 只是自己分片贡献的部分，要求和） |
| g | all_reduce（部分和 → 完整 Z） | 恒等（∂L/∂Z 已复制，每个 rank 直接用） |

Table: f 和 g 在前向与反向中的通信

f 和 g 互为**共轭**：一个前向通信、反向不通信，另一个反过来。所以一个 MLP 在训练中通信两次：前向 g 处一次，反向 f 处一次。Attention 同理（下一节）。一个 Transformer 层 = Attention + MLP，**训练中每层每 step 共 4 次 all_reduce**。

接着上面的数字，设 loss 是 Z 的全部元素之和，那么 ∂L/∂Z 全是 1。两张卡的反向：

![TP 反向的数值：W、V 的梯度各算各的，∂L/∂X 要 all_reduce](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-tp-backward.svg)

**说明**：

1. **∂L/∂Y**：∂L/∂Z 两边都有，各乘自己那两行 V 的转置。rank 0 得 [[1, 1], [1, 1]]，rank 1 得 [[2, 0], [2, 0]]。这就是 g 的反向：不通信。
2. **∂L/∂W = Xᵀ × ∂L/∂Y**：rank 0 得 W 前两列的梯度 [[2, 2], [1, 1]]，rank 1 得后两列的 [[4, 0], [2, 0]]，拼起来就是单卡的梯度 [[2, 2, 4, 0], [1, 1, 2, 0]]。
3. **∂L/∂X**：X 的每个元素影响 Y 的全部 4 列，而每张卡只有两列。rank 0 算出 [[3, 11], [3, 11]]，rank 1 算出 [[6, 14], [6, 14]]，都只是一部分。
4. **all_reduce**：相加得 [[9, 25], [9, 25]]，这才是要传给前一层的梯度。这就是 f 的反向：要通信。

权重的梯度不需要通信：每个 rank 持有自己的那一块权重，它的梯度只依赖本地的输入和输出梯度，算完就是最终值。TP 的参数、梯度、优化器状态都是分片的，分片之间没有冗余，所以不用归约。

### 3. Attention、Embedding 和输出层怎样切

#### 3.1 Attention 按 head 切

q、k、v 的三个投影是列并行，每个 rank 得到 heads/N 个 head 的 q、k、v（H/N 列刚好是 heads/N 个 head 拼起来）；attention 计算在 head 之间独立，各 rank 本地完成；输出投影是行并行，末尾 all_reduce。要求 head 数能被 N 整除；GQA（几个 q 的 head 共用一组 k、v）时，k、v 的 head 数也要能整除。

> [!NOTE] q、k、v 合并成一个 Linear 时
> 有的实现把 q、k、v 合并成一个输出 3H 列的 Linear。直接对它做列并行，每个 rank 拿到相邻的 3H/N 列：N = 2 时，rank 0 拿到的是整个 q 和半个 k，不是「一半的 q、一半的 k、一半的 v」。要么拆成三个 Linear，要么在切分时先按 head 重排权重。

#### 3.2 Embedding 按词表切

每个 rank 持有词表的 1/N 行（行并行的变体）。查表时，不在自己范围内的 token 输出 0，然后 all_reduce：只有一个 rank 贡献非零值，求和就等于查表结果。

#### 3.3 输出层和 loss

输出投影 H → V 列并行，logits 按 vocab 维分片为 [B, S, V/N]。logits 是训练中最大的单个激活（V 通常 32k～256k），all_gather 它代价很高。`loss_parallel` 直接在分片的 logits 上算 cross-entropy：

1. 每个 rank 求本地 vocab 段的最大值，all_reduce（MAX）得到每个位置的全局最大值，减掉它以防 exp 溢出；
2. 每个 rank 求本地段的 exp 之和，all_reduce（SUM）得到 softmax 分母；
3. 目标 token 落在哪个 rank 的段里，就由哪个 rank 取出它的 log 概率，其余 rank 填 0，再 all_reduce 一次得到 loss。

三次 all_reduce 的数据都是 [B, S] 大小，通信量从 B·S·V 降到 B·S 量级。

### 4. PyTorch 的 TP API

设 `mesh` 是一个带 `tp` 维的 DeviceMesh。`parallelize_module` 按一张表，把指定的子模块换成并行版本：

```python title="PyTorch 的 TP API：parallelize_module 与 tp_plan"
from torch.distributed.tensor.parallel import (
    parallelize_module, ColwiseParallel, RowwiseParallel, SequenceParallel, PrepareModuleInput, loss_parallel
)
from torch.distributed.tensor import Shard, Replicate

tp_mesh = mesh["tp"]

parallelize_module(model, tp_mesh, {
    "tok_embeddings": RowwiseParallel(input_layouts=Replicate()),         # vocab 切分
    "output":         ColwiseParallel(output_layouts=Shard(-1), use_local_output=False),   # logits 保持 vocab 分片
})
for block in model.blocks:
    parallelize_module(block, tp_mesh, {
        "attn.wq":   ColwiseParallel(),
        "attn.wk":   ColwiseParallel(),
        "attn.wv":   ColwiseParallel(),
        "attn.wo":   RowwiseParallel(),
        "mlp.fc1":   ColwiseParallel(),
        "mlp.fc2":   RowwiseParallel(),
    })
    block.attn.n_heads //= tp_mesh.size()          # 本地只有 heads/N 个 head，view 时用本地数

with loss_parallel():
    loss = F.cross_entropy(logits, targets)        # logits 是 vocab 分片的 DTensor
```

`parallelize_module` 把指定子模块的参数替换成对应 Placement 的 DTensor（`ColwiseParallel` → 权重 `Shard(0)`，`RowwiseParallel` → `Shard(1)`，注意 PyTorch 的 Linear 权重是 [out, in]），并在模块的输入/输出边界按 `input_layouts` / `output_layouts` 插入通信。默认 `use_local_output=True`，模块输出是普通的本地 Tensor，所以 attention 内部的 view / transpose 按本地 shape 写即可——这就是 `n_heads //= N` 那行的原因。

用上面的例子对照：把 W、V 放进两个 `nn.Linear`，分别用 `ColwiseParallel` 和 `RowwiseParallel`，weight 的 Placement 就是 `Shard(0)` 和 `Shard(1)`。因为 `nn.Linear` 存的是 [out, in]，与数学上的 W 互为转置，所以「按 W 的列切」成了「按 weight 的第 0 维切」。

### 5. 通信量与适用范围

TP 每次 all_reduce 的数据是一层的输入或输出激活 [B, S, H]，即 2·B·S·H 字节。每层 4 次（前向 2、反向 2），all_reduce 的逻辑量按 2 倍计，每 step 共：

$$4 \times 2 \times 2BSH \times L = 16\,BSHL \text{ 字节}$$

**例子**：Llama 3 8B 的结构（H = 4096，L = 32），B = 4、S = 4096，TP 度 N = 8，硬件是 H100。

| 项 | 算式 | 结果 |
|---|---|---:|
| 每次 all_reduce 的数据 | 2 × 4 × 4096 × 4096 | 134 MB |
| 每 step 逻辑量 | 134 MB × 4 × 32 × 2 | 34.4 GB |
| 每 rank ring 收发 | 34.4 × 7/8 | 30.1 GB |
| 节点内的时间下界 | 30.1 ÷ 单向 450 GB/s | 67 ms |
| 跨节点的时间下界 | 30.1 ÷ 单向 50 GB/s（每卡一张网卡） | 602 ms |
| 每卡的计算时间下界 | 4.83 × 10¹⁰ FLOP/token × 16384 ÷ 8 ÷ 989 TFLOPS | 100 ms |

Table: 8B 结构 TP=8 每步的通信量与时间下界（推算）

（4.83 × 10¹⁰ 是 8B 模型每个 token 前向加反向的计算量，算法见上篇的案例。）

与 FSDP2 的关键区别有两点：

- **传的东西**：FSDP2 传参数和梯度，∝ P；TP 传激活，∝ B·S·H·L。B 加倍，TP 的通信也加倍，计算同样加倍，所以两者之比与 B 无关。
- **时机**：TP 的 all_reduce 在计算的**关键路径**上，下一个算子的输入依赖它。67 ms 要直接加在 100 ms 的计算上；跨节点时是 602 ms，远超计算本身。

所以：

- TP 通常只在 NVLink 范围内做，TP 度不超过节点内的 GPU 数（常见是 8）；
- TP 度越大，每张卡的矩阵越小，GPU 利用率越低；
- H 越大越划算：计算 ∝ H²，通信 ∝ H。

### 6. Sequence Parallel：把复制的激活也切掉

#### 6.1 原理

TP 下层的输入/输出激活是复制的。LayerNorm、Dropout、残差相加作用在这些复制的激活上，N 个 rank 算了 N 遍一样的东西，还各存了一份。**Sequence Parallel**（Megatron-LM 的 SP，与 CP 不同）把这些区域的激活按**序列维**切分，每个 rank 只持有 S/N 个 token 的 LayerNorm 输入输出。

进出 TP 区域时的转换，正是那个恒等式：

- **原来**：g 是 all_reduce（部分和 → 完整），f 是恒等；
- **现在**：g 是 reduce_scatter（部分和 → 序列分片，每 rank 只拿 S/N 个 token 的完整和），f 是 all_gather（序列分片 → 完整，进入列并行前凑齐所有 token）；
- **反向**：g 的反向是 all_gather，f 的反向是 reduce_scatter。

下图是一个 Transformer 子层（以 MLP 为例）从进到出的过程：哪段激活是序列分片、哪段是 hidden 分片、哪里发生通信。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：Sequence Parallel 的一个子层：TP 区域外激活按序列维分片，f 处 all_gather、g 处 reduce_scatter
flowchart TB
    S0["<b>LayerNorm / Dropout / 残差</b><br/>激活按序列维分片：每 rank 持有 S/N 个 token"]
    F["<b>f：all_gather（序列维）</b><br/>凑齐全部 S 个 token → 复制的输入"]
    subgraph tp["TP 区域（激活按 hidden 维 / head 维分片）"]
        COL["<b>Column parallel（fc1 / wq wk wv）</b><br/>输出 #91;S, 4H/N#93;"]
        LOCAL["<b>gelu / attention</b><br/>本地计算，激活仍分片"]
        ROW["<b>Row parallel（fc2 / wo）</b><br/>输出 #91;S, H#93; 部分和"]
        COL --> LOCAL --> ROW
    end
    G["<b>g：reduce_scatter（序列维）</b><br/>归约 + 分片：每 rank 只拿 S/N 个 token 的完整和"]
    S1["<b>下一段 LayerNorm / 残差</b><br/>激活按序列维分片"]
    REMARK["<b>与不用 SP 时对照</b><br/>• 原来 g 处的一次 all_reduce = reduce_scatter + all_gather<br/>• 拆成两半后通信量不变，TP 区域外的激活按 TP 度切成 1/N<br/>• 反向：g 的反向是 all_gather，f 的反向是 reduce_scatter"]
    S0 --> F --> COL
    ROW --> G --> S1
    S1 ~~~ REMARK
    classDef comm fill:#fde68a,stroke:#b45309;
    classDef seqshard fill:#dbeafe,stroke:#1d4ed8;
    classDef remark fill:#f3f4f6,stroke:#6b7280;
    class F,G comm;
    class S0,S1 seqshard;
    class REMARK remark;
```

#### 6.2 数值例子

上面 TP 例子的 Z 有两行，正好是两个 token。打开 SP 之后：

![Sequence Parallel 的数值：reduce_scatter 之后每张卡只留一个 token，进入下一次列并行前再 all_gather](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-sp-cells.svg)

**说明**：

1. 行并行的输出仍是两份部分和，摆放是 `Partial()`。
2. **reduce_scatter**（`Partial() → Shard(0)`，沿 token 切）：rank 0 只留 token 0 的 [28, 6]，rank 1 只留 token 1 的 [8, 1]。
3. LayerNorm 和残差逐 token 计算，各算各的。图里省略了数值变化，只表示谁拿着哪个 token。
4. **all_gather**（`Shard(0) → Replicate()`）：下一次列并行之前，两边再凑齐两个 token。

reduce_scatter 加 all_gather 的总通信量与一次 all_reduce 相同，所以 SP **不增加通信**，却把 TP 区域外的激活降到 1/N。它通常与 TP 一起开。

#### 6.3 用法

```python title="Sequence Parallel 的 tp_plan"
parallelize_module(block, tp_mesh, {
    "attn_norm": SequenceParallel(),                                          # LayerNorm 输入按 Shard(1)（序列维）
    "attn":      PrepareModuleInput(input_layouts=Shard(1), desired_input_layouts=Replicate()),   # f：all_gather
    "attn.wq":   ColwiseParallel(), "attn.wk": ColwiseParallel(), "attn.wv": ColwiseParallel(),
    "attn.wo":   RowwiseParallel(output_layouts=Shard(1)),                    # g：reduce_scatter 而不是 all_reduce
    "mlp_norm":  SequenceParallel(),
    "mlp":       PrepareModuleInput(input_layouts=Shard(1), desired_input_layouts=Replicate()),
    "mlp.fc1":   ColwiseParallel(), "mlp.fc2": RowwiseParallel(output_layouts=Shard(1)),
})
```

（真实的激活是 [B, S, H]，序列在第 1 维，所以代码里是 `Shard(1)`；上面的例子省去了 B，序列在第 0 维。）

### 7. 异步 TP：让关键路径上的通信也能重叠

「TP 的 all_reduce 无法重叠」，在「整块通信、整块计算」的粒度上是对的。**异步 TP**（微流水线）把 all_gather + 矩阵乘、矩阵乘 + reduce_scatter 各拆成若干块，块间流水：

![异步 TP：all_gather 与 matmul 分块流水](/img/in-post/pytorch-distributed-training-async-tp-all-gather-matmul.svg)

拆成 4 块之后，第 0 块是本 rank 自己的分片，不用等远端传输，matmul 先开算；算它的同时去拿第 1 块，之后每块的传输都藏在上一块的 matmul 后面。

PyTorch 用**对称内存**（`torch.distributed._symmetric_memory`，节点内 GPU 直接读写彼此显存）做块间的细粒度传输。v2.16.0 里 `_pipelined_multi_all_gather_and_consume` 的顺序是：

1. 各 rank 先把本地分片拷进对称内存里自己的缓冲区，过一道 `barrier`；
2. 算本地分片；
3. 按 `(step + rank) % group_size` 依次拷贝远端分片并计算。奇数步放在 backend stream，偶数步放在当前 stream。同一条流上拷贝和 matmul 是串行的，重叠来自两条流交替。

{% include anim.html name="pytorch-distributed-training-async-tp-steps" title="异步 TP 中 rank 1 在两条流上交替拷贝远端分片、计算 matmul 的逐步演示（缩小为 TP = 4、每个分片 1 × 2）" %}

> [!NOTE] 在 torch.compile 里打开异步 TP
> Inductor 可以在编译时识别 SP 的 all_gather → matmul 和 matmul → reduce_scatter，自动换成上面的流水实现。开关是私有接口，默认关闭：
>
> ```python
> torch._inductor.config._micro_pipeline_tp = True
> model = torch.compile(model)
> ```
>
> 对称内存不需要另外启用，进程组建好即可用；整个模块在 v2.16.0 的文档里标为 alpha，接口可能变化。

## 三、PP：切层与层之间

**流水线并行**（Pipeline Parallel，PP）把模型按层分成 K 段（stage），每段放在一张卡（或一个 TP 组）上，数据像流水线一样依次经过：

- **stage 0（卡 0）**：embedding + layer 1-8
- **stage 1（卡 1）**：layer 9-16
- **stage 2（卡 2）**：layer 17-24
- **stage 3（卡 3）**：layer 25-32 + 输出层 + loss

通信只有相邻 stage 之间的 send / recv：前向传边界激活 [B, S, H]，反向传它的梯度。一个边界每步共 2 × 2·B·S·H 字节，而 TP 每一层就有 4 次 all_reduce。它是点对点的，不需要所有 rank 同步，**可以跨节点**。这是 PP 相对 TP 的优势。

对五类状态的决定：

- **参数 / 梯度 / 优化器状态**：按层分片，每 stage 只有自己的层，不需要任何归约
- **激活值**：按层分片，只有 stage 边界的激活需要传输
- **数据**：一个 batch 再切成几小份（micro-batch），依次流过所有 stage

### 1. 气泡

问题是**气泡（bubble）**：stage 1 必须等 stage 0 算完才能开始，反向同理。如果一个 batch 整体流过，任何时刻只有一个 stage 在工作，利用率 1/K。解法是把 batch 切成 M 个 **micro-batch**，让多个 micro-batch 在不同 stage 上同时流动。

### 2. 调度：前向和反向按什么顺序排

#### 2.1 GPipe 与 1F1B

**GPipe**：所有 micro-batch 先做完前向，再做反向：

![GPipe 调度：K=4，M=4](/img/in-post/pytorch-distributed-training-pp-gpipe.svg)

气泡占总时间的比例 ≈ (K−1) / (M+K−1)：M=4、K=4 时是 43%，M=32、K=4 时是 9%。

M 越大气泡越小，但 GPipe 要把 M 个 micro-batch 的激活全部保存到反向开始，激活显存 ∝ M。

**1F1B**：进入稳态后，每个 stage 做一次前向就紧接着做一次（更早的 micro-batch 的）反向：

![1F1B 调度：K=4，M=8](/img/in-post/pytorch-distributed-training-pp-1f1b.svg)

图按真实时间轴画，M 取 8 才看得到稳态。stage 0 做完 F₃ 之后，B₀ 要等 stage 3、2、1 依次把梯度传回来才能开始，中间三格就是等待；总长和 GPipe 一样是 2(M+K−1) 格。

气泡与 GPipe 相同，但任一时刻每个 stage 最多持有 K 个 micro-batch 的激活（而不是 M 个），**显存不随 M 增长**，于是可以放心增大 M 来压气泡。这是训练 PP 的默认调度。

#### 2.2 进一步压小气泡

- **Interleaved 1F1B**：每个 rank 持有 v 段**不连续**的层（如 rank 0 持有 layer 1-4 和 17-20），相当于 stage 数变成 vK，每段变短，气泡缩小到约 1/v；代价是 stage 边界数变成 v 倍，通信量也 v 倍。
- **Zero Bubble**：把反向拆成两半。对输入的梯度在关键路径上，前一个 stage 等着它；对权重的梯度什么时候算都行，可以填进原来的气泡里。

| 调度 | 气泡 | 激活显存（每 stage） | 通信 |
|---|---|---|---|
| GPipe | (K−1)/(M+K−1) | ∝ M | 每边界 2 次 / micro-batch |
| 1F1B | 同上 | ∝ K | 同上 |
| Interleaved 1F1B | 上者 / v | ∝ K（略高） | × v |
| Zero Bubble | → 0 | 更高 | 同 1F1B |

Table: 四种流水线调度的气泡、激活显存与通信

### 3. PyTorch 的 PP API

`torch.distributed.pipelining`（2.4 起进入主库，v2.16.0 的文档仍标为 alpha）提供 stage 抽象和上述调度。手工切分是最可控的方式：

```python title="torch.distributed.pipelining 手工切分"
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleInterleaved1F1B

# 每个 rank 只构造自己那段模型；其他 stage 的层根本不存在于本进程
layers_per_stage = len(model.blocks) // num_stages
stage_mod = StageModule(model, start=rank * layers_per_stage, end=(rank + 1) * layers_per_stage,
                        has_embedding=(rank == 0), has_head=(rank == num_stages - 1))
stage = PipelineStage(stage_mod, stage_index=rank, num_stages=num_stages, device=device)
schedule = Schedule1F1B(stage, n_microbatches=16, loss_fn=loss_fn)

for x, y in loader:
    if rank == 0:                    schedule.step(x)                          # 第一个 stage 喂输入
    elif rank == num_stages - 1:     schedule.step(target=y, losses=losses)    # 最后一个 stage 算 loss
    else:                            schedule.step()                           # 中间 stage 只传递
    optimizer.step(); optimizer.zero_grad()
```

`schedule.step` 内部按调度表执行 micro-batch 的前向、反向和 stage 间的 send / recv；micro-batch 的梯度在本 stage 内累积，最后由普通的优化器更新。`Schedule1F1B` 要求 micro-batch 数不少于 stage 数。

也可以让框架自动切分：`pipeline()` 用 `torch.export` 追踪整个模型（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)的导出机制），在指定的模块边界切开：

```python title="pipeline() 自动切分"
from torch.distributed.pipelining import pipeline, SplitPoint
pipe = pipeline(model, mb_args=(example_x,), split_spec={"blocks.8": SplitPoint.BEGINNING, "blocks.16": SplitPoint.BEGINNING, "blocks.24": SplitPoint.BEGINNING})
stage = pipe.build_stage(rank, device)
```

代价是模型必须可追踪，且完整模型要先构造出来（可以在 meta 设备上）。

stage 划分不均匀时，最慢的 stage 决定节奏。第一段有 embedding，最后一段有输出层和 loss，按层数平分往往不均匀，常见做法是首尾 stage 少放一两层。

## 四、CP：切序列

TP 和 PP 切的主要是参数。当序列很长（32k、128k 以上）时，瓶颈变成**激活值**：每层激活 ∝ B·S·H，attention 的 score 矩阵 ∝ S²（SDPA 不物化它，但计算量仍 ∝ S²）。以 8B 的结构（H = 4096）为例，B = 1、S = 131072 时，光是一层的输入 [1, S, H] 就有 1.07 GB；FSDP2 不分片激活，32 层的输入都要留在一张卡上。

**上下文并行**（Context Parallel，CP）把序列切成 N 段，每个 rank 持有 S/N 个 token 的全部激活。对五类状态的决定：

- **激活值**：按序列维分片，每 rank 持有 S/N 个 token
- **参数 / 梯度 / 优化器状态**：复制（CP 组内），像 DDP 一样在反向中归约
- **数据**：同一批序列，每个 rank 处理其中一段

Transformer 中除了 attention，所有算子都是逐 token 的（Linear、LayerNorm、gelu 都不跨 token），序列分片后各 rank 独立算，不需要通信。**只有 attention 需要看到全部 token 的 K 和 V**。

### 1. Ring Attention：K、V 沿环传一圈

每个 rank 持有自己那段的 Q、K、V，要算的是本地 Q 对**全部** K、V 的 attention。做法是 Q 不动，K、V 块沿环传递，每一步算手里这一块。N = 4 时：

| | step 0 | step 1 | step 2 | step 3 |
|---|---|---|---|---|
| rank 0 | KV₀ | KV₃ | KV₂ | KV₁ |
| rank 1 | KV₁ | KV₀ | KV₃ | KV₂ |
| rank 2 | KV₂ | KV₁ | KV₀ | KV₃ |
| rank 3 | KV₃ | KV₂ | KV₁ | KV₀ |

Table: Ring Attention：每步各 rank 持有的 K/V 块

**说明**：

- 第 j 步 rank i 手里是 KV 块 (i−j) mod 4：算完就发给右邻 rank i+1，同时从左邻 rank i−1 收下一块。
- 传输可以与本步的 attention 计算重叠，只要一块的计算时间大于传输时间，通信就能藏住。
- 4 步后每个 Q 都见过全部四块，结果与不切分时相同。

**分块算完怎样合并**：attention 的输出是 V 的加权平均，权重是 exp(分数) 除以总和。每块先算自己的加权平均，再记下自己的权重总和，合并时按权重总和再平均一次。这种做法叫 **online softmax**。

用一个 Q 和四个 K 演示：exp(分数) 依次是 1、3、2、2，V 依次是 1、2、3、5，前两个在块 0，后两个在块 1。

| | 权重总和 | 块内的加权平均 |
|---|---|---|
| 块 0 | 1 + 3 = 4 | (1×1 + 3×2) / 4 = 1.75 |
| 块 1 | 2 + 2 = 4 | (2×3 + 2×5) / 4 = 4 |
| 合并 | 4 + 4 = 8 | (4×1.75 + 4×4) / 8 = **2.875** |
| 不分块 | 1 + 3 + 2 + 2 = 8 | (1×1 + 3×2 + 2×3 + 2×5) / 8 = 23/8 = **2.875** |

Table: online softmax 的合并与不分块的结果相同

（实现里保存的是权重总和的对数，合并用 logsumexp，避免 exp 溢出。）

### 2. 通信量

前向时，每个 rank 要拿到其余 N−1 段的 K 和 V。K、V 各是 [B, S, H]、bf16，共 4·B·S·H 字节，每层收发 4·B·S·H·(N−1)/N。反向要再传一次 K、V，还要传它们的梯度，所以每步约是前向的 3 倍，即 12·B·S·H·L 字节。

与 TP 是同一量级，但**可以重叠**；用 GQA 时 K、V 的 head 数少，通信量随之减少，例如 8B 的 K、V 只有 H/4 宽，通信量也降到 1/4。

### 3. zigzag 切分：让各 rank 算得一样多

因果掩码下，每个 token 只看自己和前面的 token，越靠后算得越多。按顺序切，后面的 rank 就更忙：

![因果 attention 的两种切法：按顺序切时四个 rank 分别算 3、7、11、15 格，zigzag 时各 9 格](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-zigzag.svg)

**说明**：

- **按顺序切**：8 个 token、4 个 rank，rank 0 拿 q0、q1，只算 1 + 2 = 3 格；rank 3 拿 q6、q7，要算 7 + 8 = 15 格。所有 rank 都等 rank 3。
- **zigzag**：把序列切成 2N 块，rank i 拿第 i 块和倒数第 i 块（从 0 数起），一头一尾配对。rank 0 算 1 + 8 = 9 格，rank 1 算 2 + 7 = 9 格，四个 rank 都是 9。

每个 rank 的 token 很多时，按顺序切的差距趋近于 2N − 1 倍：第一个 rank 只算自己那块的下三角（半块），最后一个 rank 算 N − 1 个整块加半块。N = 8 时差 15 倍。

### 4. PyTorch 的 CP API

```python title="PyTorch 的 CP API"
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import set_rotate_method   # 下划线模块，私有接口

cp_mesh = mesh["cp"]
set_rotate_method("alltoall")          # 每步把 K/V 块传给右邻；不调用时默认是 "allgather"

with context_parallel(cp_mesh, buffers=[x, position_ids], buffer_seq_dims=[1, 1], no_restore_buffers={x, position_ids}):
    loss = model(x, position_ids).pow(2).mean()      # 上下文内 SDPA 被替换为 ring attention；输入按序列维自动切分
    loss.backward()
```

进入 `context_parallel` 时，`buffers` 沿指定维切成本地分片，`F.scaled_dot_product_attention` 被替换成 ring 版本，模型代码不用改。默认就用 zigzag 切分，所以要求 attention 是因果的（`is_causal=True`）。API 在 `experimental` 命名空间，文档标为 prototype，接口可能变化。

两种传递方式的差别在显存：

- **`allgather`（默认）**：第一块 attention 算完后，用一次 all_gather 把其余 K、V 全部收齐，之后各步从收好的缓冲区里取。每个 rank 要放下全部 K、V，省不了这部分显存。
- **`alltoall`**：每步只收一块、发一块，就是上面讲的 ring，手里始终只有当前块和正在接收的下一块。

CP 组内参数是复制的，所以 CP 通常与 FSDP2 共用 mesh 维：FSDP2 在 dp × cp 展平后的维度上分片参数，梯度归约自然覆盖了 CP 组。

> [!NOTE] 另一种切序列的办法：Ulysses
> Ulysses（DeepSpeed）不传 K、V 的整块，而是在 attention 之前用一次 all_to_all，把「按序列切」换成「按 head 切」，每个 rank 算几个完整的 head，算完再换回来。每个 rank 每次只收发自己那 S/N 个 token 的激活，比收齐全部 K、V 少；但并行度不能超过 head 数。

## 五、EP：切 expert

MoE（Mixture of Experts）模型的 MLP 由 E 个 expert 组成，每个 token 由 router 选 top-k 个 expert 计算。参数量 ∝ E，但每个 token 的计算量只 ∝ k。E=64、k=2、每个 expert 与稠密 FFN 同大时，FFN 部分的参数是稠密模型的 64 倍，计算只有 2 倍。这带来它的分布式难点：**参数太多放不下，但每个 expert 的计算又太小，不值得再用 TP 切开**。

**专家并行**（Expert Parallel，EP）把 E 个 expert 分到 N 个 rank，每个 rank 持有 E/N 个 expert 的完整参数：

- **参数（expert）**：按 expert 分片，每 rank E/N 个完整 expert；
- **参数（attention 等稠密部分）**：不受 EP 影响，由 DP / TP 决定；
- **激活值**：token 被路由到 expert 所在的 rank 计算，再送回来。

### 1. 一个 token 的往返：dispatch 与 combine

一个 MoE 层分四步：

- **router**：每个 token 算出选中的 top-k 个 expert 及权重（本地）；
- **dispatch**：第一次 all_to_all，把 token 的 hidden 发到所选 expert 所在的 rank；
- **expert 计算**：每个 rank 对收到的 token 跑本地的 expert；
- **combine**：第二次 all_to_all，结果按原顺序送回 token 所属的 rank，按权重加和。

从 rank 0 的一批 token 出发，看它们在 EP 组里走了一圈的路径（rank 1 的 token 走的是对称的路径）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：EP 中一批 token 的路径：router 选 expert，两次 all_to_all 分别做 dispatch 与 combine，都在关键路径上
flowchart TB
    T0["<b>Rank 0 的 token</b><br/>hidden #91;B·S, H#93;"]
    R0["<b>router（本地）</b><br/>每个 token 选 top-k 个 expert 及权重"]
    A2A1["<b>第一次 all_to_all：dispatch</b><br/>• 把 token 的 hidden 发到所选 expert 所在的 rank<br/>• 每 token 发出 k 份，通信量 k·B·S·H"]
    E0["<b>Rank 0 本地 expert 0 ~ E/N-1</b><br/>grouped GEMM，每个 expert 一个小矩阵乘"]
    E1["<b>Rank 1 本地 expert E/N ~ 2E/N-1</b><br/>grouped GEMM"]
    A2A2["<b>第二次 all_to_all：combine</b><br/>• expert 输出按 token 归属送回原 rank<br/>• 每 token 收回 k 份，通信量 k·B·S·H"]
    C0["<b>Rank 0 combine</b><br/>按 router 权重加权求和，恢复 token 原顺序"]
    BOTTLE["<b>瓶颈：两次 all_to_all 都在关键路径上</b><br/>• expert 计算要等 dispatch 到齐<br/>• combine 要等所有 expert 算完<br/>• 偏好 NVLink，跨节点靠分块流水重叠"]
    T0 --> R0 --> A2A1
    A2A1 --> E0
    A2A1 --> E1
    E0 --> A2A2
    E1 --> A2A2
    A2A2 --> C0
    C0 ~~~ BOTTLE
    classDef comm fill:#fde68a,stroke:#b45309;
    classDef expert fill:#dcfce7,stroke:#15803d;
    classDef remark fill:#f3f4f6,stroke:#6b7280;
    class A2A1,A2A2 comm;
    class E0,E1 expert;
    class BOTTLE remark;
```

**例子**：2 个 rank、4 个 expert，rank 0 有 expert 0、1，rank 1 有 expert 2、3。每个 token 用一个数代表它的 hidden，k = 1；expert e 的计算是把数乘以 e + 1。

![EP 中 6 个 token 的一次往返：选 expert、送出、计算、送回原位置](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-ep-tokens.svg)

**说明**：

1. **router**：rank 0 的三个 token 10、11、12 分别选 expert 0、3、2；rank 1 的 20、21、22 分别选 1、0、3。
2. **dispatch**：rank 0 留下 10，把 11、12 发给 rank 1；rank 1 留下 22，把 20、21 发给 rank 0。
3. **expert 计算**：11 在 rank 1 上由 expert 3 处理，得 11 × 4 = 44；其余同理。
4. **combine**：44 送回 rank 0 的第二个位置。rank 0 最后是 [10, 44, 36]，rank 1 是 [40, 21, 88]。

### 2. 通信量

每个 token 发 k 份 hidden 出去，再收 k 份回来，每层前向 2 × k × 2·B·S·H 字节；反向把梯度沿原路再传一遍，合计 8·k·B·S·H 字节，其中 1/N 留在本卡、不用传。与 TP 一样在关键路径上，所以 EP 也偏好 NVLink。

### 3. 训练时的两个问题

#### 3.1 负载不均

router 是学出来的，热门 expert 可能收到比别的 expert 多得多的 token，持有它的 rank 就拖慢所有人。常用两种办法：

- **负载均衡辅助 loss**：鼓励 router 均匀地选；
- **capacity factor**：限制每个 expert 每步最多接收的 token 数，超出的 token 不经过 expert，直接走残差。

> [!NOTE] Java 经验参照：按 key 路由与热 key
> dispatch 相当于按 key 把记录 shuffle 到分片，key 是 router 选出的 expert 编号；热门 expert 就是热 key，持有它的 rank 就是倾斜的分片。数据系统处理倾斜靠加盐、拆分热 key，路由规则不变；这里的「哈希函数」是学出来的 router，所以可以直接用辅助 loss 改路由本身，或者用 capacity factor 丢掉超额的 token——后者在数据系统里不可接受，在训练里只是少了一点信号。

#### 3.2 两套数据并行组

EP 通常与数据并行组合。以 64 卡、EP = 8、数据并行 = 8 为例：

| 参数 | 有几份 | 梯度在哪个组里归约 |
|---|---|---|
| 稠密部分（attention、norm 等） | 64 张卡各一份 | 64 卡的组 |
| 一个 expert | 8 份，8 个数据并行副本里各一份 | 持有它的那 8 张卡组成的组 |

Table: EP=8、数据并行=8 时两类参数的归约组

两类参数要用不同的进程组归约，FSDP2 也要分别施加在两组参数上。这是 EP 在训练中多出来的复杂度。

## 六、组合与选择

### 1. 多维 mesh：把几种切法叠起来

用两维的 mesh 组合 FSDP2 和 TP。先看 4 张卡的小例子：mesh 是 2 × 2，竖着是 dp 维，横着是 tp 维，W 还是那个 2 × 4 的矩阵。

![2×2 mesh 上的 W：平时各存四分之一，dp 维 all_gather 之后，每行两张卡各有 W 的两列](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-mesh-2d.svg)

**说明**：

- **平时**：tp 维按列切，dp 维再按行切，每张卡只存 2 个数。rank 2 存的是 [5, 6]。
- **算这一层之前**：FSDP2 只在 dp 维做 all_gather，rank 0 和 rank 2 都得到 [[1, 2], [5, 6]]，即 TP 列并行要用的那两列。
- **计算**：rank 0、1 是一个 TP 组，合作算样本 x_a；rank 2、3 是另一个 TP 组，合作算样本 x_b。
- **算完之后**：dp 维做 reduce_scatter，梯度回到四分之一。

写成代码，先 TP、后 FSDP2。下面是 2 机 16 卡：

```python title="2 机 16 卡的 dp × tp mesh"
mesh = init_device_mesh("cuda", (2, 8), mesh_dim_names=("dp", "tp"))
for block in model.blocks:
    parallelize_module(block, mesh["tp"], tp_plan)           # 先 TP：节点内 8 卡切分每一层
    fully_shard(block, mesh=mesh["dp"])                      # 再 FSDP：跨节点 2 路分片 + 数据并行
fully_shard(model, mesh=mesh["dp"])
```

> [!NOTE] 两次切在同一维上
> 图里 dp 维按行切、tp 维按列切，是为了看得清楚。FSDP2 默认沿 weight 的第 0 维切，而 `ColwiseParallel` 的 weight 也是沿第 0 维切的。这时一维先被 TP 切一次，再被 FSDP2 切一次，DTensor 同样能描述，不用自己处理。

维度的顺序要与机器对齐：`torchrun` 给同一台机器上的进程连续编号，`init_device_mesh` 按 rank 顺序逐行填写，所以**最后一维落在同一台机器内**，应当留给 TP。如果写成 `(8, 2)`、维度名 `("tp", "dp")`，TP 组就会跨节点，每次 all_reduce 就要走慢得多的网卡。

加上别的切法，就是更多的维：

- 加 PP：`("pp", "dp", "tp")`；
- 加 CP：`("dp", "cp", "tp")`，FSDP2 用 `mesh["dp", "cp"]` 展平后的维。

数据和随机数也要跟着 mesh 分：

- **数据**：`DistributedSampler` 的 `num_replicas` 和 `rank` 要用数据并行维的大小和编号（`mesh["dp"].size()`、`mesh["dp"].get_local_rank()`），不能用 world size。同一个 TP 组或 PP 组内的 rank 必须拿到相同的样本。
- **Dropout**：不同的 dp 编号用不同的种子；TP 组内作用在复制的激活上时，各 rank 的随机数必须相同，否则复制的激活就不一致了。

### 2. 决策顺序

先看模型和数据提出了什么要求，再看机器的带宽：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：并行策略的决策顺序：先看序列与 MoE，再看状态放不放得下、跨节点带宽够不够，剩下的卡给数据并行
flowchart TB
    Q1{"一条序列的激活<br/>单卡放不下？"}
    CP["<b>加 CP</b><br/>• 与 FSDP2 共用维度<br/>• 可跨节点"]
    Q2{"是 MoE 模型？"}
    EP["<b>加 EP</b><br/>• 优先节点内<br/>• EP × TP ≤ 节点内卡数"]
    Q3{"状态（16P）按节点内卡数<br/>分片，放得下？"}
    FSDP["<b>DDP、FSDP2 或 HSDP</b><br/>• 单卡放得下：DDP<br/>• 只有一个节点：FSDP2<br/>• 多个节点：HSDP"]
    Q4{"跨节点带宽够逐层<br/>凑齐参数？"}
    A["<b>FSDP2 跨节点分片</b><br/>• 每卡 batch 太小时，再加节点内 TP"]
    B["<b>节点内 TP + 跨节点 PP</b><br/>• TP 与 SP 一起开<br/>• micro-batch 数远大于 stage 数"]
    DP["<b>剩余的卡给数据并行维</b><br/>最外层，提高吞吐"]
    Q1 -- "是" --> CP --> Q2
    Q1 -- "否" --> Q2
    Q2 -- "是" --> EP --> Q3
    Q2 -- "否" --> Q3
    Q3 -- "是" --> FSDP --> DP
    Q3 -- "否" --> Q4
    Q4 -- "够" --> A --> DP
    Q4 -- "不够" --> B --> DP
    classDef pick fill:#dcfce7,stroke:#15803d;
    class CP,EP,FSDP,A,B,DP pick;
```

**说明**：

- **CP、EP 由任务决定**：序列长、模型是 MoE，才需要它们。
- **TP 与 PP 由状态和带宽决定**：FSDP2 能放下、通信藏得住，就不必把计算切开。
- **每卡至少一条样本**是数据并行的硬限制。卡数超过总 batch 的条数时，只能靠 TP、PP、CP 让几张卡合作算一条。

### 3. 每种切法的状态与通信

先看五类状态怎样放：

| 策略 | 计算 | 数据 | 参数、梯度、优化器状态 | 激活值 | 每卡静态显存（字节） |
|---|---|---|---|---|---|
| DDP | 不切 | 分片 | 复制 | 各自的样本 | 16P |
| FSDP2 | 不切，用前凑齐 | 分片 | 分片 | 各自的样本 | 16P/N |
| HSDP | 不切，用前凑齐 | 分片 | 节点内分片，节点间复制 | 各自的样本 | 16P/N（N 为节点内卡数） |
| TP（+ SP） | 切层内 | 复制 | 层内分片 | 层中间分片；边界复制，开 SP 后按序列分片 | 16P/N |
| PP | 切层间 | 各 stage 依次处理同一批 | 按层分片 | 按层分片 | 约 16P/K |
| CP | 切序列 | 按序列切段 | 复制 | 按序列分片 | 16P；与 FSDP2 共用维度时为 16P/N |
| EP | 切 expert | 分片 | expert 分片，稠密部分复制 | token 送到 expert 所在的卡 | expert 部分除以 N |

Table: 各并行策略下五类状态的摆放

再看通信。通信量是一步的逻辑量，包含前向和反向；参数按 bf16 传、梯度按 fp32 归约、激活是 bf16：

| 策略 | 原语 | 时机 | 计算要不要等它 | 每步逻辑量（字节） |
|---|---|---|---|---|
| DDP | all_reduce | 反向中，按桶 | 不用，除最后一个桶 | 8P |
| FSDP2 | all_gather × 2、reduce_scatter | 每层计算前后 | 参数要等，可以 prefetch | 8P |
| HSDP | 节点内同 FSDP2；节点间 all_reduce | 同上 | 只等节点内的 | 节点内 8P，节点间 8P/N |
| TP（+ SP） | all_reduce（SP：reduce_scatter + all_gather） | 每层前向 2 次、反向 2 次 | 要 | 16·B·S·H·L |
| PP | send / recv | stage 边界 | 要，靠 micro-batch 错开 | 每个边界 4·B·S·H |
| CP | send / recv 或 all_gather | 每层 attention 内 | 可以重叠 | ≈ 12·B·S·H·L，GQA 时按 K、V 的宽度减少 |
| EP | all_to_all × 2 | 每个 MoE 层 | 要 | 8·k·B·S·H·L_moe |

Table: 各并行策略的通信

遇到一种新的并行策略，也可以按这两张表的列去问：计算切不切，参数怎样放，传什么、什么时候传、计算要不要等它。

## 七、案例：70B 与 128k 序列

沿用上篇案例的硬件：每台机器 8 张 H100（80 GB，bf16 峰值 989 TFLOPS），NVLink 单向 450 GB/s，每卡一张单向 50 GB/s 的网卡。以下所有数字都是按公开规格做的**推算**：时间按峰值算力和标称带宽计算，是下界，不是实测。

### 1. 70B 模型，4 机 32 卡

#### 1.1 先看放不放得下

Llama 3 70B 的结构是 L = 80、H = 8192、FFN 宽 28672、词表 128256，参数量 P = 70.55 × 10⁹。静态状态 16P = 1129 GB：

| 分片方式 | 每卡静态状态 | 80 GB 的卡 |
|---|---:|---|
| 节点内 8 卡分片（HSDP） | 141 GB | 放不下 |
| 16 卡分片 | 70.6 GB | 只剩 9 GB 给激活和完整参数，太紧 |
| 32 卡分片 | 35.3 GB | 放得下 |

Table: 70B 的静态状态按不同卡数分片

所以至少要把状态切到 32 份。切成 32 份有三种办法，下面用同样的设定比较：总 batch 32 条、S = 4096、每个 block 都做 activation checkpointing。

- **A**：FSDP2 直接跨 32 卡，每卡 1 条；
- **B**：TP = 8 在节点内，FSDP2 = 4 跨节点；
- **C**：TP = 8 在节点内，PP = 4 跨节点，micro-batch 数 M = 32。

三者的计算量相同。70B 每个 token 约 4.33 × 10¹¹ FLOP（算法同上篇），每卡的计算时间下界是 4.33e11 × 4096 × 4/3 ÷ 989e12 = **2.39 s**。

#### 1.2 再算通信账

**A：FSDP2 跨 32 卡**。逻辑量 8P = 564.4 GB，每卡 ring 收发 × 31/32 = 546.8 GB。环跨节点，每台机器 8 张网卡合计单向 400 GB/s：546.8 ÷ 400 = **1.37 s**，是计算的 57%。

**B：TP = 8 × FSDP2 = 4**，有两份通信：

- **TP，节点内**：每个 TP 组 8 条序列，一次 all_reduce 是 2 × 8 × 4096 × 8192 = 537 MB；每层 4 次、80 层、ring 收发 × 2 × 7/8，共 300.6 GB，÷ 450 = **0.67 s**，在关键路径上；
- **FSDP2，跨节点**：每个 TP rank 只有 P/8 的参数，在 4 个节点间收发 8P/8 × 3/4 = 52.9 GB，每卡走自己的网卡，÷ 50 = **1.06 s**，可以 prefetch。

**C：TP = 8 × PP = 4**，也有两份通信和一份气泡：

- **TP，节点内**：同 B，**0.67 s**；
- **PP，跨节点**：一个边界上 32 条序列的激活共 2 × 32 × 4096 × 8192 = 2.15 GB，由 8 个 TP rank 分担（开 SP 时每人只有 1/8 的 token），各 0.27 GB。中间的 stage 前向发一次、反向发一次，共 0.54 GB，÷ 50 = **11 ms**；
- **气泡**：(K − 1) / (M + K − 1) = 3/35 = **8.6%** 的时间空闲。

放在一起，再加一列「每台机器只有一张网卡」的情形：

| 方案 | 关键路径上的通信 | 可以重叠的通信 | 其他代价 | 每台机器只有一张 50 GB/s 网卡时的跨节点时间 |
|---|---|---|---|---|
| A：FSDP2 = 32 | 无（prefetch 生效时） | 1.37 s，跨节点 | 每卡至少 1 条样本，总 batch 不能少于 32 条 | 546.8 ÷ 50 = 10.9 s |
| B：TP = 8、FSDP2 = 4 | 0.67 s，节点内 | 1.06 s，跨节点 | 每卡的矩阵变小 | 8 × 52.9 ÷ 50 = 8.5 s |
| C：TP = 8、PP = 4 | 0.67 s，节点内 | 约 11 ms，跨节点 | 气泡 8.6%，stage 要切均匀 | 8 × 0.54 ÷ 50 = 0.09 s |

Table: 70B 在 32 卡上三种方案的通信（推算，计算时间下界均为 2.39 s）

**说明**：

- **网卡配满时先试 A**：每卡显存按上篇的算法约 53 GB，放得下；跨节点通信 1.37 s，比 2.39 s 的计算短，靠 prefetch 有机会藏住，而且模型代码不用改。
- **跨节点慢时选 C**：每台机器只有一张网卡，A、B 的跨节点通信都是计算的 3 倍以上，怎样重叠也藏不住；C 几乎不受影响，代价是固定的 0.67 s 和气泡。
- **B 用在卡数多于样本数的时候**：想用 64 卡、总 batch 仍是 32 条时，A 分不到每卡一条；TP 让 8 张卡合作算同样的几条，数据并行度只需要 8。

（TP 的 0.67 s 按每层 4 次 all_reduce 算；做 checkpointing 时重算前向还会多传一些，这里没有计入。）

### 2. 8B 模型，128k 序列

#### 2.1 先看放不放得下

序列长度 S = 131072，每步 1 条。模型用上篇的 8B，状态已经用 FSDP2 分到 8 卡，每个 block 做 checkpointing。每个 token 占的激活不变，但 token 数是 4096 的 32 倍：

| 项 | 每卡完整的一条（131072 个 token） | CP = 8（每卡 16384 个 token） |
|---|---:|---:|
| 静态状态（8 卡分片） | 16.1 GB | 16.1 GB |
| 两层 + 根模块的完整参数 | 3.0 GB | 3.0 GB |
| 各层的输入：2 × 4096 × 32 层 × token 数 | 34.4 GB | 4.3 GB |
| 重算的那一层：48 × 4096 × token 数 | 25.8 GB | 3.2 GB |
| logits：6 × 128256 × token 数 | 100.9 GB | 12.6 GB |
| **合计** | **180 GB** | **39.2 GB** |

Table: 8B 模型在 128k 序列下的每卡显存（推算）

FSDP2 帮不上忙：它切的是状态，超出的是激活值。数据并行也帮不上忙：一条序列已经不能再分。只有把序列切开，CP = 8 之后每卡 16384 个 token，与上篇「每卡 4 条、每条 4096」的显存完全一样。

mesh 上不用增加卡：同样 8 张卡，既是 CP 组，也是 FSDP2 的分片组。

#### 2.2 再算通信账

**计算**：每个 token 的 FLOP 是 6 × 7.505e9 + 6 × 32 × 4096 × 131072 = 1.48 × 10¹¹，其中 attention 的一项占 70%（4096 长时只占 7%）。8 张卡分担，每卡 1.48e11 × 16384 × 4/3 ÷ 989e12 = **3.27 s**。

**CP 的通信**：8B 用 GQA，K、V 各只有 1024 宽。

- 每层每遍，每卡要收其余 7/8 的 K、V：7/8 × 131072 × 2 × 1024 × 2 字节 = 470 MB；
- 前向一遍，反向再传 K、V 和它们的梯度，共 3 遍，32 层：470 MB × 3 × 32 = 45.1 GB；
- NVLink 单向 450 GB/s：**100 ms**，约为计算的 3%，而且可以与计算重叠（checkpointing 重算时还要再传一遍 K、V，没有计入）。

长序列下 CP 很划算：attention 的计算 ∝ S²，要传的 K、V 只 ∝ S，序列越长，通信占比越小。

### 3. 在自己的机器上验证

1. 用 `nccl-tests` 分别测节点内和跨节点的带宽，替换上面的 450 和 50；
2. 先只开一种切法，确认 loss 与少量卡、同样总 batch 的结果一致，再叠加下一种；
3. 用 Profiler 看关键路径上的通信：TP 的 all_reduce 应当只出现在节点内的 Stream 上，PP 的 stage 之间不应有大段空白；
4. 看各 rank 的 `torch.cuda.max_memory_allocated()`：PP 看首尾 stage，EP 看热门 expert 所在的卡。

## 八、本文小结

### 1. 四种切法

- **TP**：切一层内部的矩阵。列并行的输出直接接行并行，一个 MLP 前向只通信一次；反向再通信一次。通信在关键路径上，留在节点内。SP 把边界上复制的激活也切掉，不增加通信。
- **PP**：切层与层之间。只在 stage 边界传激活，适合跨节点；代价是气泡，1F1B 让激活显存不随 micro-batch 数增长。
- **CP**：切序列。只有 attention 需要通信，K、V 沿环传递，可以与计算重叠；zigzag 切分让各 rank 算得一样多。
- **EP**：切 expert。token 经 all_to_all 送到 expert 所在的卡，算完再送回来。

### 2. 两篇合起来：多卡训练怎样一步步选

两篇共同的问题是：**把一个模型的训练放到多张卡上，数据、参数、梯度、优化器状态、激活值各放在哪，卡与卡之间要传什么？**

1. **先看单卡缺什么。** 放得下、只嫌慢，加卡分数据；放不下，就要把状态或计算切开（上篇[第一章](/pytorch-distributed-ddp-and-fsdp2.html#一总览为什么需要多卡)）。
2. **只嫌慢，用 DDP。** 每张卡一份完整的模型，各算一部分数据，每步同步一次梯度（上篇[第三章](/pytorch-distributed-ddp-and-fsdp2.html#三ddp复制模型切分数据同步梯度)）。
3. **状态放不下，用 FSDP2。** 参数、梯度、优化器状态各存 1/N，算到哪一层就把哪一层凑齐（上篇[第四章](/pytorch-distributed-ddp-and-fsdp2.html#四dtensor-与-devicemesh一个-tensor-怎样放在多张卡上)、[第五章](/pytorch-distributed-ddp-and-fsdp2.html#五zero-与-fsdp2把状态也分片)）。
4. **到这里计算都没有切开。** 传的是参数和梯度，∝ P，容易与计算重叠；条件是一条样本必须能在一张卡上算完。
5. **单层太大、层数太多、序列太长、expert 太多，就把计算也切开**，分别用 TP、PP、CP、EP（[第二章](#二tp切一层内部)到[第五章](#五ep切-expert)）。传的变成激活值，∝ B·S·H，多数在关键路径上，下一步计算要等它。
6. **真实的训练把几种叠起来用。** 多维 DeviceMesh 的每一维给一种策略，最后一维留在节点内（[第六章](#六组合与选择)）。

从 DDP 到 EP，每选一种都是在回答同样两个问题：**每张卡的显存降到多少，多出来的通信能不能藏在计算后面。**

[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)里的两样东西也在本文出现：`pipeline()` 用 `torch.export` 切 stage，异步 TP 由 Inductor 改写图里的通信。

### 3. 本文涉及的源码位置

| 路径 | 内容 |
|---|---|
| `torch/distributed/tensor/parallel/` | TP：`ColwiseParallel`、`RowwiseParallel`、`SequenceParallel`、`loss_parallel` |
| `torch/distributed/_symmetric_memory/` | 异步 TP 用的对称内存与分块流水 |
| `torch/distributed/pipelining/` | PP 的 stage、`pipeline()` 与各种调度 |
| `torch/distributed/tensor/experimental/_context_parallel/` | CP 的 `context_parallel` 与 ring attention |

Table: 本文涉及的源码位置

到这里，PyTorch 的执行系统从单卡讲到了多机。最后一个问题是：这样一个横跨 Python、C++、CUDA、编译器和分布式运行时的框架，怎样保证每次改动不破坏正确性和性能？这是[《PyTorch 的工程体系》](/pytorch-engineering-system.html)的内容。

## 九、自测

1. TP 把 `nn.Linear(4096, 14336)` 按列切到 4 卡，每卡的权重形状是什么？输出怎么拼？接下来的 `Linear(14336, 4096)` 该怎么切？

   <details markdown="1"><summary>答案</summary>

   数学上 $$W_1$$ 是 $$[4096, 14336]$$，按列切每卡 $$[4096, 3584]$$；PyTorch 的 `nn.Linear` 权重存成 `[out, in]`，所以每卡的 `weight.shape` 是 `[3584, 4096]`（`ColwiseParallel` 对应 `Shard(0)`）。输出各是 `[B, S, 3584]`，不用拼，直接把后一个矩阵按行切：数学上 $$[3584, 4096]$$，`weight.shape` 为 `[4096, 3584]`（`RowwiseParallel` 对应 `Shard(1)`）。每卡算出部分和，最后一次 all_reduce 得到完整输出。

   </details>

2. 正文的 TP 例子里，如果 x_b 改成 [0, 1]，两张卡在行并行之后各得到什么部分和？相加是多少？

   <details markdown="1"><summary>答案</summary>

   第二个 token 的 Y 是 W 的第二行 [5, 6, 7, 8]。rank 0 拿 [5, 6]，乘 V 的前两行得 [5, 6]；rank 1 拿 [7, 8]，乘 [[1, 1], [1, −1]] 得 [15, −1]。相加是 [20, 5]。

   </details>

3. 为什么 TP 的反向要对 ∂L/∂X 做 all_reduce，而 ∂L/∂W 不用？

   <details markdown="1"><summary>答案</summary>

   X 在每张卡上是同一份，它影响 Y 的全部列，每张卡只算出自己那几列带来的贡献，要相加才完整。W 的每一列只在一张卡上，它的梯度只由那张卡的计算决定，算完就是最终值。

   </details>

4. K = 4 个 stage、M = 8 个 micro-batch，气泡占多大比例？改用 1F1B 能减少气泡吗？

   <details markdown="1"><summary>答案</summary>

   (K − 1) / (M + K − 1) = 3 / 11 ≈ 27%。1F1B 的气泡与 GPipe 相同，它减少的是激活显存：每个 stage 最多持有 K 个 micro-batch 的激活，不随 M 增长。显存省下来之后可以增大 M，气泡才跟着变小。

   </details>

5. 8 个 token、2 个 rank，做因果 attention。按顺序切，两个 rank 各算几格？zigzag 呢？

   <details markdown="1"><summary>答案</summary>

   第 i 个 token（从 0 数起）要算 i + 1 格，总共 36 格。按顺序切：rank 0 拿前 4 个，1 + 2 + 3 + 4 = 10；rank 1 是 5 + 6 + 7 + 8 = 26。zigzag 切成 4 块，每块 2 个 token：rank 0 拿第 0、3 块，1 + 2 + 7 + 8 = 18；rank 1 拿第 1、2 块，3 + 4 + 5 + 6 = 18。

   </details>

6. 正文的 EP 例子里，如果 6 个 token 全都选了 expert 0，会发生什么？训练时怎样避免？

   <details markdown="1"><summary>答案</summary>

   rank 1 的 3 个 token 全部发给 rank 0，rank 0 要算 6 个，rank 1 一个也没有，只能等。训练时用负载均衡辅助 loss 鼓励 router 均匀地选，或用 capacity factor 限制每个 expert 接收的 token 数，超出的直接走残差。

   </details>

[^q0]: **切哪里**：一层太大用 **TP** 切层内的矩阵，列并行接行并行（[第二章](#二tp切一层内部)）；层数太多用 **PP** 按层分成几个 stage，micro-batch 依次流过（[第三章](#三pp切层与层之间)）；序列太长用 **CP** 沿序列切开（[第四章](#四cp切序列)）；expert 太多用 **EP** 把 expert 分到各卡（[第五章](#五ep切-expert)）。**传什么**：都是激活值。TP 每层前向、反向各两次 all_reduce；PP 在 stage 边界 send / recv；CP 在 attention 里传 K、V；EP 用两次 all_to_all 把 token 送出去、再送回来。除 CP 外，这些通信大多在关键路径上，所以 TP 和 EP 尽量留在节点内，PP 用来跨节点。怎样选、怎样叠见[第六章](#六组合与选择)，70B 和 128k 序列的推算见[第七章](#七案例70b-与-128k-序列)。
