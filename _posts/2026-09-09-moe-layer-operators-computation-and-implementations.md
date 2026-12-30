---
layout: post
series: operator-development
title: "算子开发（07）：MoE 层（上）：算什么、怎样分段、现有实现"
subtitle: "The MoE Layer, Part 1: What It Computes, How It Is Split into Stages, and the Existing Expert Implementations"
tags: [Operator, Kernel, vLLM, MoE, Quantization, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

MoE（Mixture of Experts，混合专家）模型把每层 decoder 里的 [FFN](# "tip: feed-forward network，前馈网络。Transformer 每层 attention 之后的那个两层全连接：升维、激活、降维。") 换成一组结构相同、权重不同的 FFN，每一个叫一个**专家**；每个 token 只进其中几个。Qwen3-Next-80B-A3B 每层 512 个专家，每个 token 选 10 个；DeepSeek-V3 每层 256 个，选 8 个。

对引擎来说，这一层要做四件事：

1. **路由**：给每个 token 在所有专家上打分，选出分数最高的 k 个专家和各自的权重；
2. **分发**：把 token 送到它选中的专家所在的位置。专家分布在多张卡上时，这一步是跨卡通信；
3. **专家计算**：每个专家对分给自己的 token 算一遍 FFN；
4. **合并**：把一个 token 在 k 个专家上的结果按权重加回一行，跨卡时先把结果送回原来的卡。

每一件都有多种做法。vLLM v0.35.0 的 `vllm/model_executor/layers/fused_moe/` 下，`router/` 有 18 个文件，`prepare_finalize/`（分发与合并）有 15 个，`experts/`（专家计算）有 44 个，`configs/` 里还有 369 个调优 JSON。[《算子开发》总纲](/operator-development-from-kernel-to-engine.html)把算子按「实现绑了什么」分类：RMSNorm 什么都不绑，低比特线性层绑权重的布局，attention 绑 KV cache。MoE 层同时绑三样：专家权重的布局、跨卡通信方式、本步的 token 数。前两样在构造模型时就定了，第三样每一步才知道。要说清「用哪个实现」怎样决定，先得知道这一层算什么、vLLM 把它拆成了哪几段、每一段有哪些现成的做法。本文讲这三件事，选择、调参和接入放在[《MoE 层（下）：选择、调参与接入》](/moe-layer-operators-selection-and-integration.html)。本文的核心问题是：

> **一个 MoE 层算什么，怎样从逐个专家循环变成一次 kernel 启动做完所有专家的矩阵乘？[^q0] vLLM 把这一层拆成哪几段，相邻两段靠什么对上，现有的专家实现差在哪里？[^q1]**

读完本文，读者应该能自己写出一个 MoE 层的最小实现，说得出 vLLM 里一个 MoE 层由哪几段组成、每段的输入输出是什么，以及几种现有专家实现各自怎样排序、怎样摆权重、在哪里做加权求和。

## 一、总览

本文先讲算法再讲结构。第二、三章不涉及引擎：MoE 层算什么，怎样从最笨的写法改到一次启动做完所有专家，最后写一个 Triton kernel。第四到六章看 vLLM：一层分成哪四段，专家分在多张卡上时 token 怎样走，现成的专家实现各差在哪。第七章把最小实现照同样的办法拆开。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从 MoE 层算什么，到它怎样分段、每一段有哪些实现
flowchart TB
    subgraph GA["算法（第二、三章）"]
        direction TB
        C2["<b>MoE 层算什么（第二章）</b><br/>• 打分、选专家、专家 FFN、加权求和<br/>• 7 个 token、4 个专家、每个选 2 个<br/>• 逐专家循环为什么慢，fused 指什么"]
        C3["<b>自己实现一个最小的（第三章）</b><br/>• 朴素版：逐专家掩码<br/>• 排序版：重排、分段乘、还原<br/>• 补齐到块大小，Triton kernel"]
        C2 -- "照公式写出来" --> C3
    end
    subgraph GB["vLLM 的结构（第四到六章）"]
        direction TB
        C4["<b>一层分成四段（第四章）</b><br/>• 路由、prepare、专家计算、finalize<br/>• 加权求和由谁做"]
        C5["<b>专家分在多张卡上（第五章）</b><br/>• 全部收齐，或只发给需要的卡<br/>• 三种激活格式"]
        C6["<b>现有的专家实现（第六章）</b><br/>• 交索引，还是搬成连续的一段<br/>• Triton、DeepGEMM、CUTLASS、TRT-LLM、Marlin"]
        C4 -- "prepare 和 finalize 为什么要单独成段" --> C5
        C5 -- "收到的数据交给谁算" --> C6
    end
    C7["<b>动手：把最小实现拆成两段（第七章）</b><br/>• 5 个类拼出 3 种合法的层"]
    C3 -- "这几步各放在哪一段" --> C4
    C6 -- "照这个分法自己拆一遍" --> C7
    classDef algo fill:#e3f2fd,stroke:#1565c0
    classDef struct fill:#fff3e0,stroke:#b45309
    classDef hands fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 algo
    class C4,C5,C6 struct
    class C7 hands
```

**说明**：

- **算什么**：公式、一批能手算的 token、朴素做法慢在哪（[第二章](#二moe-层算什么)）；
- **自己写**：朴素版、排序版、补齐，再写成一个 GPU kernel（[第三章](#三自己实现一个最小的)）；
- **四段**：每段的输入输出，谁调谁（[第四章](#四vllm-把一层分成四段)）；
- **多张卡**：两种通信办法，和它们带来的三种数据摆法（[第五章](#五专家分在多张卡上)）；
- **专家实现**：六种实现各包办哪几步（[第六章](#六现有的专家实现)）；
- **动手**：把最小实现拆成能互换的两段（[第七章](#七动手把最小实现拆成两段)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | MoE 层算什么 | 公式<br/>7 个 token 的例子<br/>逐专家循环为什么慢<br/>fused 的含义 |
| 三 | 自己实现一个最小的 | 路由与单个专家的 FFN<br/>朴素版<br/>排序版与四个索引数组<br/>补齐到块大小<br/>Triton 分组矩阵乘 |
| 四 | vLLM 把一层分成四段 | 四段与两种接口<br/>一次前向怎样串起来<br/>加权求和由谁做<br/>路由段<br/>runner |
| 五 | 专家分在多张卡上 | 两种通信办法<br/>激活格式<br/>17 个 prepare/finalize 类怎么分<br/>组合数从相乘变成相加 |
| 六 | 现有的专家实现 | 先看差别<br/>Triton、DeepGEMM、CUTLASS、TRT-LLM、Marlin<br/>batched 格式<br/>AITER、CPU 与其他<br/>对照表 |
| 七 | 动手：把最小实现拆成两段 | 三种拼法与格式检查 |
| 八 | 本文小结 |  |
| 九 | 自测 | 4 道题 |
| 十 | 附录 | 路由器的选择顺序<br/>基类与方法参数<br/>17 个 prepare/finalize 类<br/>experts 的 44 个文件 |

表：本文的章节安排

符号沿用 vLLM 源码里的字母。手算用全系列共用的那一批 token（R0 在 prefill，有 3 个 token；R1 到 R4 在 decode，各 1 个），真实尺寸用和[《线性注意力与 SSM》](/linear-attention-and-ssm-operators.html)同一个模型：

| 符号 | 含义 | 手算例子 | Qwen3-Next-80B-A3B |
|---|---|---:|---:|
| M | 本步进入这一层的 token 数 | 7 | 每步不同 |
| E | 专家数 | 4 | 512 |
| top_k | 每个 token 选几个专家 | 2 | 10 |
| K | 隐藏维度（FFN 的输入、输出宽度） | 2 | 2048 |
| N | 每个专家的 FFN 中间维度 | 2 | 512 |

表：MoE 层的五个尺寸（真实尺寸取自[官方配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json)）

## 二、MoE 层算什么

### 1. 公式

一个 token 的隐藏向量 $$x_t$$（K 维）进入 MoE 层，输出是它选中的几个专家的 FFN 结果的加权和：

$$
y_t = \sum_{e \in S_t} g_{t,e} \cdot \mathrm{FFN}_e(x_t), \qquad \mathrm{FFN}_e(x) = W_{2,e}\,\sigma(W_{1,e}\,x)
$$

**说明**：

- $$S_t$$：token t 选中的 top_k 个专家的编号；
- $$g_{t,e}$$：token t 分给专家 e 的权重，由路由算出；
- $$W_{1,e}$$、$$W_{2,e}$$：专家 e 的两个权重矩阵，先升到中间维度 N，再降回 K；
- $$\sigma$$：激活。多数 MoE 模型用带门控的 SiLU：$$W_{1,e}$$ 有 2N 行，前 N 行的结果叫 gate，后 N 行叫 up，激活是 $$\mathrm{silu}(\text{gate}) \odot \text{up}$$，输出 N 维。vLLM 把这类激活叫 gated（`MoEActivation.is_gated`），不带门控的那几种名字以 `_NO_MUL` 结尾。

用一个 token 走一遍。4 个专家，每个 token 选 2 个；为了能手算，激活用不带门控的 ReLU：

![token t0 在 MoE 层里走过的四步](/img/in-post/moe-layer-operators-computation-and-implementations-one-token.svg)

公式里的求和号是一个内层循环，写成代码是两层 `for`：

```python title="MoE 层公式对应的两层循环"
for t in range(M):                  # 每个 token
    y[t] = 0
    for s in range(top_k):          # 它选中的每个专家
        e = topk_ids[t][s]
        y[t] += topk_weights[t][s] * ffn(x[t], w1[e], w2[e])
```

路由的做法是给每个 token 一行 E 个分数（router logits，由一个 K → E 的线性层算出），再从分数里选专家。最常见的一种是 softmax → 取最大的 top_k 个 → 把这 top_k 个概率除以它们的和，让权重加起来等于 1。vLLM 把它记作 `RoutingMethodType.RenormalizeNaive`；`config.py` 的这个枚举里还列着 DeepSeek-V3 的分组 top-k、sigmoid 打分等十几种。

### 2. 7 个 token 的例子

一批里有 5 个请求的 7 个 token，各自独立地打分、选专家：

![7 个 token 各选了哪两个专家](/img/in-post/moe-layer-operators-computation-and-implementations-who-goes-where.svg)

- **横着看**：每个 token 正好进 2 个专家；**竖着看**：每个专家分到几个 token 不一定，这一步是 5、2、4、3；
- **和请求无关**：t0 到 t2 是 R0 的，t3 是 R1 的，它们都选了 e0，就在 e0 那里排在一起算。这一点和[《LoRA》](/lora-operators.html)不同，那里一行用哪份权重由它的请求决定；
- **省在哪**：每个 token 把 4 个专家都算一遍再把没选中的乘 0，是 28 次 FFN，现在是 14 次。Qwen3-Next 是 512 选 10，只算约五十分之一。

例子的全部输入。路由分数取成整数的自然对数，softmax 之后正好是这些整数除以 10：

| token | 输入 x | exp(路由分数)：e0、e1、e2、e3 | 选中的专家与权重 |
|---|---|---|---|
| t0 | [1, 2] | 6、2、1、1 | e0 0.75，e1 0.25 |
| t1 | [2, 0] | 1、1、2、6 | e3 0.75，e2 0.25 |
| t2 | [1, 3] | 3、1、5、1 | e2 0.625，e0 0.375 |
| t3 | [−1, 1] | 5、1、1、3 | e0 0.625，e3 0.375 |
| t4 | [0, 1] | 1、6、2、1 | e1 0.75，e2 0.25 |
| t5 | [2, 1] | 5、1、3、1 | e0 0.625，e2 0.375 |
| t6 | [1, 1] | 6、1、1、2 | e0 0.75，e3 0.25 |

表：手算例子的输入与路由结果

| 专家 | W1（2×2） | W2（2×2） |
|---|---|---|
| e0 | [[1, 0], [0, 1]] | [[1, 1], [0, 1]] |
| e1 | [[1, −1], [0, 2]] | [[2, 0], [0, 1]] |
| e2 | [[0, 1], [1, 0]] | [[1, 0], [1, 1]] |
| e3 | [[−1, 0], [1, 1]] | [[1, −1], [0, 2]] |

表：手算例子里四个专家的权重

选中的专家写成张量 `topk_ids`，权重是 `topk_weights`，形状都是 (M, top_k) = (7, 2)。一行里的两个位置下文叫 slot 0、slot 1；把 14 个（token，专家）对按「先 token、后 slot」排成一列，编号 r = t × 2 + s，叫**展平下标**，后面的图都用它。

### 3. 逐专家循环为什么慢

![逐专家循环与一次做完：各启动几次 kernel](/img/in-post/moe-layer-operators-computation-and-implementations-launches.svg)

照公式直接写，有两种循环顺序，在 GPU 上都慢：

1. **逐 token 循环**：外层 M、内层 top_k，每次是一个向量乘一个矩阵。M × top_k 次小矩阵乘各启动一次 kernel，完全没有批处理；
2. **逐专家循环**：外层 E，每个专家用掩码挑出分给自己的行，做两次矩阵乘，再写回。启动次数随 E 线性增长：每个专家至少要做一次取行、两次矩阵乘、一次激活、一次写回，Qwen3-Next 的 512 个专家都分到 token 时，一层就是 2560 次启动；而且每个专家分到几行要等掩码算完才知道，每次矩阵乘的行数都不同，行数少的专家用不满一次启动。

逐专家循环是参考实现的写法，vLLM 的测试就拿它当比较对象（[《MoE 层（下）：选择、调参与接入》的「测试与验收」](/moe-layer-operators-selection-and-integration.html#八测试与验收)）。

### 4. fused 的含义

快的做法是把「先 token、后 slot」的那一列（token，专家）对**按专家重新排序**，让同一个专家的行挨在一起。上图的下半就是这样：排好之后，每个专家对应连续的一段行，一个 kernel 就可以把所有专家的矩阵乘做完：它把行切成固定大小的块，每个块里的行属于同一个专家，处理这个块的线程读这个专家的权重。这种「一次启动里做一组形状不同的矩阵乘」叫 grouped GEMM（分组矩阵乘，[GEMM](# "tip: general matrix multiply，通用矩阵乘。") 是矩阵乘 kernel 的通称）。

vLLM 目录名 `fused_moe` 里的 fused 指的就是这件事加上它前后的步骤合在一起。`modular_kernel.py` 开头的注释把专家计算这一段的内容写成：

```text title="vllm/model_executor/layers/fused_moe/modular_kernel.py：文件头注释（v0.35.0，节选）"
# * FusedMoEExpertsModular - an abstract base class for the main fused
#   MoE operation, i.e matmul + act_mul + optionally quant + matmul.
```

即：第一次矩阵乘（乘 $$W_1$$）、激活与门控相乘、需要时把中间结果量化、第二次矩阵乘（乘 $$W_2$$）。块内的矩阵乘怎么写，[《Triton——块级编程与编译器的边界》的「vLLM 的 `fused_moe_kernel`：grouped GEMM」一节](/triton-block-level-programming.html#2-vllm-的-fused_moe_kernelgrouped-gemm)逐行讲过 Triton 版；排序和补齐的 CUDA kernel 在[《量化与融合 kernel——推理系统的其余部分》的「MoE 的 kernel 流水线」一章](/quantization-and-fused-kernels.html#六moe-的-kernel-流水线)。本文不重讲内层循环，讲这一层的其余部分。

## 三、自己实现一个最小的

先用 PyTorch 在 CPU 上写朴素版和排序版，验证算得对；再把「分段乘」那一步写成一个 Triton kernel。两个版本共用路由和单个专家的 FFN。

### 1. 路由与单个专家的 FFN

```python title="最小实现：路由与一个专家的 FFN"
import torch
import torch.nn.functional as F


def route(router_logits, top_k):
    """softmax → top-k → 归一化。返回 (topk_weights, topk_ids)，形状都是 (M, top_k)。"""
    probs = torch.softmax(router_logits.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(probs, top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights, topk_ids


def expert_ffn(x, w1, w2, gated):
    """x: (m, K)；w1: (2N, K)（门控）或 (N, K)（不门控）；w2: (K, N)。返回 (m, K)。"""
    h = x @ w1.T
    if gated:
        gate, up = h.chunk(2, dim=-1)  # 前 N 列是 gate，后 N 列是 up
        h = F.silu(gate) * up
    else:
        h = torch.relu(h)
    return h @ w2.T
```

**说明**：

- 权重的形状照 vLLM 的约定：全部专家的第一组权重叠成 `w1`，形状 (E, 2N, K)，第二组叠成 `w2`，形状 (E, K, N)。vLLM 里这两个参数叫 `w13_weight` 和 `w2_weight`：Mixtral 的 checkpoint 把 gate、down、up 三个投影叫 w1、w2、w3，gate 和 up 拼成一个张量所以叫 w13；
- `expert_ffn` 的 `x` 可以是多行：分给同一个专家的 token 一起乘，这就是一次普通的矩阵乘。

### 2. 朴素版：逐专家掩码

![朴素版：轮到一个专家，按掩码取行、算、写回](/img/in-post/moe-layer-operators-computation-and-implementations-naive-mask.svg)

```python title="最小实现：朴素版 moe_naive"
def moe_naive(x, w1, w2, topk_weights, topk_ids, gated):
    M, K = x.shape
    E = w1.shape[0]
    top_k = topk_ids.shape[1]
    # 第 r 行是 token r // top_k 的一份拷贝，r = t * top_k + s
    x_rep = x.repeat_interleave(top_k, dim=0)
    flat_ids = topk_ids.reshape(-1)
    out = torch.zeros(M * top_k, w2.shape[1], dtype=x.dtype)
    for e in range(E):
        mask = flat_ids == e
        if mask.any():
            out[mask] = expert_ffn(x_rep[mask], w1[e], w2[e], gated)
    # 按 (token, slot) 排好的 (M, top_k, K) 乘权重再对 slot 求和
    return (out.view(M, top_k, -1) * topk_weights.unsqueeze(-1).to(x.dtype)).sum(dim=1)
```

**说明**：

- `x_rep` 把每个 token 复制 top_k 份，得到 M × top_k 行，第 r 行对应展平下标 r；
- 循环里每个专家用 `mask` 取出自己的行，算完写回同样的位置，所以 `out` 仍按展平下标排列，可以直接看成 (M, top_k, K)；
- 最后一行就是公式里的加权求和。

### 3. 排序版与四个索引数组

排序版把朴素版循环里的「取行」和「写回」提到循环外面，各做一次：

![排序版：14 行按专家重排、分段相乘、再放回原位](/img/in-post/moe-layer-operators-computation-and-implementations-sort-and-restore.svg)

跟着 e1（橙色）看：它的两行原来是第 1、8 行，排好后是第 5、6 行，乘完再回到第 1、8 行。写成代码：

```python title="最小实现：排序版 permute、grouped_ffn、unpermute_and_reduce"
def permute(x, topk_ids, num_experts):
    top_k = topk_ids.shape[1]
    flat_ids = topk_ids.reshape(-1)
    # !ref perm-order
    order = torch.argsort(flat_ids, stable=True)
    counts = torch.bincount(flat_ids, minlength=num_experts)
    offsets = torch.zeros(num_experts + 1, dtype=torch.long)
    # !ref perm-offsets
    offsets[1:] = torch.cumsum(counts, dim=0)
    inv = torch.empty_like(order)
    # !ref perm-inv
    inv[order] = torch.arange(order.numel())
    # !ref perm-gather
    x_perm = x[order // top_k]
    return x_perm, order, offsets, inv


def grouped_ffn(x_perm, offsets, w1, w2, gated):
    """每个专家对自己那一段连续的行做 FFN。GPU 上这个循环在一个 kernel 里完成。"""
    out = torch.empty(x_perm.shape[0], w2.shape[1], dtype=x_perm.dtype)
    bounds = offsets.tolist()
    for e in range(w1.shape[0]):
        lo, hi = bounds[e], bounds[e + 1]
        if hi > lo:
            out[lo:hi] = expert_ffn(x_perm[lo:hi], w1[e], w2[e], gated)
    return out


def unpermute_and_reduce(y_perm, inv, topk_weights):
    M, top_k = topk_weights.shape
    # !ref unperm
    y = y_perm[inv]
    return (y.view(M, top_k, -1) * topk_weights.unsqueeze(-1).to(y.dtype)).sum(dim=1)


def moe_sorted(x, w1, w2, topk_weights, topk_ids, gated):
    x_perm, order, offsets, inv = permute(x, topk_ids, w1.shape[0])
    y_perm = grouped_ffn(x_perm, offsets, w1, w2, gated)
    return unpermute_and_reduce(y_perm, inv, topk_weights)
```

**说明**：

- [`order`](#perm-order)：按专家编号做稳定排序得到的排列，`order[p]` 是排序后第 p 行对应的展平下标 r。稳定排序保证同一个专家里的行保持原来的 token 顺序；
- [`offsets`](#perm-offsets)：每个专家分到几行的前缀和，专家 e 的行是 `x_perm[offsets[e]:offsets[e+1]]`；
- [`inv`](#perm-inv)：`order` 的逆排列，`inv[r]` 是展平下标 r 排序后所在的行 p；
- [取输入行](#perm-gather)：展平下标 r 对应的 token 是 `r // top_k`，所以不需要先把 `x` 复制 top_k 份，直接按 `order // top_k` 取行；
- [还原](#unperm)：`y_perm[inv]` 的第 r 行是排序后第 `inv[r]` 行，结果回到展平下标的顺序，之后的加权求和和朴素版相同。

代码里的几个小数组，在例子里各是什么数：

![排序用到的四个数组在内存里各是什么数](/img/in-post/moe-layer-operators-computation-and-implementations-index-arrays.svg)

两个版本放在一起跑，先用手算例子，再用随机输入和带门控的 SiLU：

```python title="最小实现：调用两个版本并比较"
x, router_logits, w1, w2 = toy()            # 第二章的 7 个 token、4 个专家
topk_weights, topk_ids = route(router_logits, top_k=2)
y_naive = moe_naive(x, w1, w2, topk_weights, topk_ids, gated=False)
y_sorted = moe_sorted(x, w1, w2, topk_weights, topk_ids, gated=False)
print("朴素版输出 =", y_naive.tolist())
print("排序版输出 =", y_sorted.tolist())

torch.manual_seed(0)
M, E, top_k, K, N = 64, 8, 2, 32, 48
x = torch.randn(M, K)
w1 = torch.randn(E, 2 * N, K) / K**0.5       # 门控：2N 行
w2 = torch.randn(E, K, N) / N**0.5
topk_weights, topk_ids = route(torch.randn(M, E), top_k)
y_naive = moe_naive(x, w1, w2, topk_weights, topk_ids, gated=True)
y_sorted = moe_sorted(x, w1, w2, topk_weights, topk_ids, gated=True)
torch.testing.assert_close(y_naive, y_sorted, rtol=1e-5, atol=1e-5)
```

```text title="moe_min.py 的输出（PyTorch 2.2.2，CPU；节选）"
== 1. 手算例子 ==
topk_ids     = [[0, 1], [3, 2], [2, 0], [0, 3], [1, 2], [0, 2], [0, 3]]
order   (排序后第 p 行 ← 展平下标 r) = [0, 5, 6, 10, 12, 1, 8, 3, 4, 9, 11, 2, 7, 13]
offsets (专家 e 的行区间)           = [0, 5, 7, 11, 14]
inv     (展平下标 r → 排序后的行 p) = [0, 5, 11, 7, 8, 1, 2, 12, 6, 9, 3, 10, 4, 13]
朴素版输出 = [[2.25, 2.5], [-1.5, 3.5], [3.375, 3.625], [1.0, 0.625], [0.25, 1.75], [2.25, 1.75], [1.0, 1.75]]
排序版输出 = [[2.25, 2.5], [-1.5, 3.5], [3.375, 3.625], [1.0, 0.625], [0.25, 1.75], [2.25, 1.75], [1.0, 1.75]]
最大差     = 0.0
== 3. 随机输入，门控 SiLU ==
每个专家分到的行数 = [16, 16, 13, 21, 12, 20, 16, 14]
最大差             = 0.0
assert_close 通过
```

**说明**：

- 手算例子：两个版本的输出逐位相同，四舍五入到 4 位小数后和图里最后一行一致；
- 随机输入、带门控 SiLU 的那一组，64 个 token 的 128 个（token，专家）对分给 8 个专家 12 到 21 行不等，两个版本的最大差也是 0.0：两边对每个专家都是同样的行按同样的顺序做同样的矩阵乘，只是取行和写回的方式不同。

### 4. 补齐到块大小

GPU 上的 grouped GEMM 把行按固定大小的块处理，一个块只能属于一个专家。专家分到的行数不是块大小的整数倍时，要在段尾补空位。vLLM 的 `moe_align_block_size` 做的就是「排序 + 补齐」，它的输出布局可以用几行 Python 复现：

```python title="最小实现：复现 moe_align_block_size 的输出布局"
def align_block_size(topk_ids, block_size, num_experts):
    flat_ids = topk_ids.reshape(-1).tolist()
    pad = len(flat_ids)                      # 补位的值：M * top_k，不是任何合法的展平下标
    sorted_token_ids, expert_ids = [], []
    for e in range(num_experts):
        rows = [r for r, eid in enumerate(flat_ids) if eid == e]
        num_blocks = (len(rows) + block_size - 1) // block_size
        rows = rows + [pad] * (num_blocks * block_size - len(rows))
        sorted_token_ids += rows
        expert_ids += [e] * num_blocks       # 每个块一项：这个块属于哪个专家
    return sorted_token_ids, expert_ids, len(sorted_token_ids)
```

对手算例子取块大小 4：

![按 4 行一块补齐：每块只有一个专家，不满的填空位](/img/in-post/moe-layer-operators-computation-and-implementations-padding.svg)

```text title="moe_min.py 的输出（PyTorch 2.2.2，CPU；节选第 2 段）"
== 2. 补齐到 BLOCK_SIZE_M = 4 ==
sorted_token_ids       = [0, 5, 6, 10, 12, 14, 14, 14, 1, 8, 14, 14, 3, 4, 9, 11, 2, 7, 13, 14]
expert_ids             = [0, 0, 1, 2, 3]
num_tokens_post_padded = 20
```

**说明**：

- 补位填的是 M × top_k = 14。kernel 读到的下标只要不小于有效行数就跳过，这和 `moe_align_block_size` 的文档字符串里的例子一致：12 个（token，专家）对、块大小 4 时，补位填 12；
- 14 行有效数据占了 20 个位置，将近三分之一是空的。块越大，每个块里的矩阵乘越划算，补的空位也越多；token 少的时候空位占比高。这就是块大小要随 token 数调整的原因，vLLM 每步怎样取这个数见[《MoE 层（下）：选择、调参与接入》的「每步：按 token 数定分块参数」](/moe-layer-operators-selection-and-integration.html#五每步按-token-数定分块参数)；
- 一行也没分到的专家不占块：CUDA 实现里每个专家的行数是 `CEILDIV(expert_count, block_size) * block_size`，0 行向上取整还是 0。

### 5. 用 Triton 写分组矩阵乘

排序版里的 `grouped_ffn` 还是一个 Python 循环，每个专家启动一次。搬到 GPU 上要让一次启动做完所有专家，难在三处：

1. **行数不整齐**：各专家分到的行数不同，靠上一节的补齐变成一样大的行块；
2. **每块用不同的权重**：一个 program 只处理一个行块，用 `expert_ids` 查这一块该读哪个专家的权重；
3. **省掉搬运**：不先把输入排成连续的一段，而是在 kernel 里按下标取行，结果也按下标直接写回原位。

![Triton 分组矩阵乘：一个 program 按索引取行、乘一个专家的权重、写回原位](/img/in-post/moe-layer-operators-computation-and-implementations-triton-program.svg)

```python title="最小的分组矩阵乘 Triton kernel"
@triton.jit
def grouped_gemm_kernel(a_ptr, w_ptr, c_ptr, sorted_token_ids_ptr, expert_ids_ptr,
                        num_valid, row_div, IN, OUT, stride_am, stride_w0, stride_w1, stride_cm,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)                          # 第几个行块
    pid_n = tl.program_id(1)                          # 输出列的第几段
    # !ref gg-expert
    e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)  # 整个块只有一个专家
    # !ref gg-rows +1
    r = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
    row_mask = r < num_valid                          # 补位的下标是 M * top_k，挡掉
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < OUT
    # !ref gg-div
    a_rows = r // row_div                             # 展平下标 → 输入的第几行
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # !ref gg-loop +8
    for k in range(0, tl.cdiv(IN, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < IN
        a = tl.load(a_ptr + a_rows[:, None] * stride_am + offs_k[None, :],
                    mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + e * stride_w0 + offs_n[None, :] * stride_w1 + offs_k[:, None],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, w, input_precision="ieee")
    # !ref gg-store +1
    tl.store(c_ptr + r[:, None] * stride_cm + offs_n[None, :], acc,
             mask=row_mask[:, None] & n_mask[None, :])


def grouped_gemm(a, w, num_rows, sorted_token_ids, expert_ids, row_div,
                 block_m, block_n=16, block_k=16):
    """a：(行数, IN)；w：(E, OUT, IN)。返回 (num_rows, OUT)，第 r 行对应展平下标 r。"""
    c = torch.empty(num_rows, w.shape[1], dtype=torch.float32, device=a.device)
    grid = (expert_ids.numel(), triton.cdiv(w.shape[1], block_n))
    grouped_gemm_kernel[grid](
        a, w, c, sorted_token_ids, expert_ids,
        num_rows, row_div, w.shape[2], w.shape[1],
        a.stride(0), w.stride(0), w.stride(1), c.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return c
```

**说明**：

- [查专家](#gg-expert)：整个行块只有一个专家，读一个数就够；
- [取下标](#gg-rows)：补位的下标是 M × top_k，不小于有效行数，`row_mask` 把它挡掉，读时取 0、写时跳过；
- [换算成输入的行](#gg-div)：第一次乘时输入是 x，一行一个 token，除以 top_k；第二次乘时输入是中间结果，已经一行一个 r，除以 1；
- [乘加循环](#gg-loop)：每次取 `BLOCK_K` 列输入和权重的对应一块，用 `tl.dot` 累加；
- [写回](#gg-store)：直接写到第 r 行。不同 program 的 r 不重叠，不需要同步；
- `grid` 的第 0 维是行块数。例子里是 5，一次启动就覆盖 4 个专家。

一层调两次，中间在两次之间做激活：

```python title="用这个 kernel 拼出一层 MoE"
def moe_triton(x, w1, w2, topk_weights, topk_ids, gated, block_m):
    M, top_k = topk_ids.shape
    ids, experts, _ = align_block_size(topk_ids, block_m, w1.shape[0])
    ids = torch.tensor(ids, dtype=torch.int32, device=x.device)
    experts = torch.tensor(experts, dtype=torch.int32, device=x.device)
    h = grouped_gemm(x, w1, M * top_k, ids, experts, top_k, block_m)
    if gated:
        gate, up = h.chunk(2, dim=-1)
        h = F.silu(gate) * up
    else:
        h = torch.relu(h)
    h = h.contiguous()
    y = grouped_gemm(h, w2, M * top_k, ids, experts, 1, block_m)
    return (y.view(M, top_k, -1) * topk_weights.unsqueeze(-1)).sum(dim=1)
```

和第 2 节的 `moe_naive` 对拍。随机输入那一组故意让列数不是块长的整数倍，并且让专家 3 一个 token 也分不到：

```text title="triton_grouped_gemm.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.16.0 CPU、Triton 3.9.0）"
设备 cpu
手算例子：BLOCK_M =  4， 5 个行块， 20 个位置里补位  6 个，最大差 0.00e+00，allclose True
输出 = [[2.25, 2.5], [-1.5, 3.5], [3.375, 3.625], [1.0, 0.625], [0.25, 1.75], [2.25, 1.75], [1.0, 1.75]]
每个专家分到的行数 = [15, 13, 14, 0, 18]
随机输入：BLOCK_M =  4，17 个行块， 68 个位置里补位  8 个，最大差 3.58e-07，allclose True
随机输入：BLOCK_M = 16， 5 个行块， 80 个位置里补位 20 个，最大差 3.58e-07，allclose True
```

- 这是用 Triton 的解释器在 CPU 上逐个 program 执行的，只验证算得对，不反映速度；
- 块从 4 换到 16，结果不变，补位从 8 个变成 20 个；
- vLLM 的 `fused_moe_kernel` 是同一个骨架，多了量化、路由权重、不在本卡的专家这几种处理，见[第六章第 2 节](#2-tritonexperts索引交给-kernel不搬数据)。

## 四、vLLM 把一层分成四段

### 1. 四段与两种接口

同样的 7 个 token，在 vLLM 里走四段：

![同一批 7 个 token 走过四段，每段产出什么](/img/in-post/moe-layer-operators-computation-and-implementations-four-stages.svg)

第三章的重排、分段乘、还原都在「专家计算」这一段里。`modular_kernel.py` 的文件头注释写的就是这四段：

```text title="vllm/model_executor/layers/fused_moe/modular_kernel.py：文件头注释（v0.35.0，节选）"
# This file defines a set of base classes used to make MoE kernels more modular.
# The goal is to be able to utilize different communication mechanisms with
# any fused MoE kernel without needing to have combinatoric implementations.
#
# The fused moe kernels are broken down into the following components:
#
# [Router] → [Quantize-Dispatch] → [Permute-Experts-Unpermute] → [Combine]
```

**说明**：

- **Router**：路由，输出 `topk_weights` 和 `topk_ids`；
- **Quantize-Dispatch**：把输入量化成专家 kernel 要的类型（专家权重是 FP8 时输入也要变成 FP8），跨卡时把 token 发到专家所在的卡。单卡时这一段只做量化；
- **Permute-Experts-Unpermute**：最小实现里的 permute、分段矩阵乘、unpermute 都在这一段里；
- **Combine**：跨卡时把结果送回 token 原来的卡，再做加权求和；
- Quantize-Dispatch 和 Combine 由**同一个类**实现，叫 prepare/finalize。注释给的理由是两头可能用同一套集合通信机制，必须配套。

接口有两种：

| 接口 | 专家段拿到什么 | 路由由谁做 | 代表 |
|---|---|---|---|
| Modular | `topk_weights`、`topk_ids` | vLLM 的 router | `TritonExperts`、`DeepGemmExperts`、`MarlinExperts` |
| Monolithic | `router_logits` | 专家 kernel 自己 | `TrtLlmBf16ExpertsMonolithic`、`AiterW4A16ExpertsMonolithic` |

表：MoE 专家实现的两种接口

Monolithic 接口留给那些把路由和专家计算做进同一个 kernel 的外部库：它们要的是路由分数，不是选好的专家。prepare/finalize 也相应地有 Modular 和 Monolithic 两个基类，`FusedMoEKernel` 构造时检查两段必须同为 Modular 或同为 Monolithic，混搭抛 `ValueError`。

### 2. 一次前向怎样串起来

Modular 接口下一次前向的数据流：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：Modular 接口下一次 MoE 前向的数据流与各段的输入输出
flowchart TB
    IN["<b>输入</b><br/>• hidden_states：(M, K)<br/>• router_logits：(M, E)"]
    RT["<b>路由：FusedMoERouter.select_experts</b><br/>• 输出 topk_weights：(M, top_k)<br/>• 输出 topk_ids：(M, top_k)"]
    PR["<b>prepare：FusedMoEPrepareAndFinalizeModular.prepare</b><br/>• 按需量化输入，跨卡时把 token 发到专家所在的卡<br/>• 输出 a1q，形状由激活格式决定<br/>• 跨卡时一并输出本卡收到的 topk_ids、topk_weights"]
    EX["<b>专家计算：FusedMoEExpertsModular.apply</b><br/>• 重排、第一次矩阵乘、激活、第二次矩阵乘、还原<br/>• 结果写进框架分配好的 fused_out"]
    FN["<b>finalize：FusedMoEPrepareAndFinalizeModular.finalize</b><br/>• 跨卡时把结果送回 token 原来的卡<br/>• 用专家段指定的 TopKWeightAndReduce 加权求和<br/>• 结果写进 output：(M, K)"]
    IN --> RT
    RT -- "topk_weights、topk_ids" --> PR
    PR -- "a1q、a1q_scale、每个专家的 token 数" --> EX
    EX -- "fused_out" --> FN
```

每一段是一个基类，具体做法是它的子类；基类要实现哪些方法、方法的参数是什么，见[附录第 2 节](#2-基类要实现的方法与参数)。`FusedMoEKernelModularImpl.apply` 把这几步串起来：

```python title="vllm/model_executor/layers/fused_moe/modular_kernel.py：FusedMoEKernelModularImpl.apply（v0.35.0，节选）"
output = hidden_states.new_empty(
    (
        *hidden_states.shape[:-1],
        self.fused_experts.output_hidden_dim(hidden_states.size(-1)),
    )
)

local_num_experts = w1.shape[0]
if global_num_experts == -1:
    global_num_experts = local_num_experts

apply_router_weight_in_prepare = (
    apply_router_weight_on_input
    and self.router_weight_application == RouterWeightApplication.PREPARE
)
# !ref mk-prepare +7
a1q, a1q_scale, expert_tokens_meta, topk_ids, topk_weights = self._prepare(
    hidden_states,
    topk_weights,
    topk_ids,
    global_num_experts,
    expert_map,
    apply_router_weight_in_prepare,
)

# !ref mk-experts +15
fused_out = self._fused_experts(
    in_dtype=hidden_states.dtype,
    a1q=a1q,
    a1q_scale=a1q_scale,
    w1=w1,
    w2=w2,
    topk_weights=topk_weights,
    topk_ids=topk_ids,
    activation=activation,
    global_num_experts=global_num_experts,
    local_num_experts=local_num_experts,
    expert_map=expert_map,
    apply_router_weight_on_input=apply_router_weight_on_input,
    expert_tokens_meta=expert_tokens_meta,
    output_alias=output,
)

# !ref mk-finalize +9
return self._finalize(
    output,
    fused_out,
    hidden_states,
    topk_weights,
    topk_ids,
    apply_router_weight_on_input,
    shared_experts=shared_experts,
    shared_experts_input=shared_experts_input,
)
```

节选省略了 LoRA 上下文的两处读写，和专家段返回「未做加权求和的结果」时提前返回的分支。

**说明**：

- [`_prepare`](#mk-prepare)：调 `self.prepare_finalize.prepare(...)`，`topk_ids`、`topk_weights` 被它的返回值覆盖；
- [`_fused_experts`](#mk-experts)：先调 `moe_problem_size` 取出 (E, M, N, K, top_k)，再调两次 `workspace_shapes` 向 workspace manager 要临时区，然后调 `self.fused_experts.apply(...)`。分发之后本卡一个 token 也没有（M = 0）时直接返回空张量；
- [`_finalize`](#mk-finalize)：调 `self.prepare_finalize.finalize(output, fused_out, topk_weights, topk_ids, apply_router_weight_on_input, self.fused_experts.finalize_weight_and_reduce_impl())`。最后一个参数是专家段交给 finalize 的那个加权求和对象。prepare/finalize 支持异步时，`_finalize` 走另一个分支：先发起跨卡合并，在等它完成之前算共享专家，见[《MoE 层（下）：选择、调参与接入》的「共享专家和跨卡合并怎样重叠」](/moe-layer-operators-selection-and-integration.html#六共享专家和跨卡合并怎样重叠)。

### 3. 加权求和由谁做

![加权求和的两种分工](/img/in-post/moe-layer-operators-computation-and-implementations-who-reduces.svg)

加权求和可以放在专家段里（重排回来的时候顺手乘权重、相加），也可以放在 finalize 里（跨卡的 combine kernel 本来就要把几份结果合起来）。两段要商量好，不能都做也不能都不做。办法是专家段通过 `finalize_weight_and_reduce_impl()` 交出一个 `TopKWeightAndReduce` 对象，finalize 拿它来用。`topk_weight_and_reduce.py` 里有四个实现：

| 类 | 专家段的输出 | finalize 做什么 |
|---|---|---|
| `TopKWeightAndReduceNoOP` | (M, K)，已经加权求和 | 什么都不做，必要时拷进 `output` |
| `TopKWeightAndReduceContiguous` | (M, top_k, K)，没乘权重 | 乘权重，调 `ops.moe_sum` 对 top_k 求和 |
| `TopKWeightAndReduceNaiveBatched` | (本卡专家数, 每个专家的最大 token 数, K) | 按 `topk_ids` 找到每个 token 在各专家格子里的行，乘权重后加回 |
| `TopKWeightAndReduceDelegate` | 没乘权重 | 专家段不指定做法，由 prepare/finalize 自己挑一个合适的 |

表：`TopKWeightAndReduce` 的四个实现

`Delegate` 的用法：`BatchedTritonExperts` 返回它，单卡的 `BatchedPrepareAndFinalize.finalize` 看到 `Delegate` 就换成 `TopKWeightAndReduceNaiveBatched`，而 DeepEP 的 finalize 把加权求和交给自己的 combine kernel。

### 4. 路由段：`router/`

路由段的基类是 `FusedMoERouter`（`router/fused_moe_router.py`），对外只有一个方法：

```python title="vllm/model_executor/layers/fused_moe/router/fused_moe_router.py：FusedMoERouter.select_experts 的签名（v0.35.0）"
def select_experts(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    topk_indices_dtype: torch.dtype | None = None,
    *,
    input_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
```

**说明**：

- 返回 `(topk_weights, topk_ids)`。两个张量必须连续存放，否则抛 `ValueError`：专家 kernel 把它们当成紧凑的缓冲区读，不看 stride；
- `topk_indices_dtype` 来自 prepare/finalize 的 `topk_indices_dtype()`：各家跨卡通信库对下标类型有要求，DeepEP 要 int64，FlashInfer 的 one-sided 要 int32，没有要求的返回 `None`；
- 子类实现的是 `BaseRouter._compute_routing`。`BaseRouter._select_experts` 是模板：检查 [EPLB](# "tip: expert parallel load balancing，专家并行负载均衡：把热门专家多放几份副本，路由时把逻辑专家编号映射成物理副本编号。") 状态 → 调 `_compute_routing` → 把逻辑专家编号映射成物理副本编号 → 转换下标类型。

具体用哪个路由器类，由 `create_fused_moe_router` 按模型的打分方式选，顺序见[附录第 1 节](#1-路由器的选择顺序)。默认的 `FusedTopKRouter` 调 `fused_topk`，它在 CUDA 上走 `ops.topk_softmax` 或 `ops.topk_sigmoid`（`csrc/moe/topk_softmax_kernels.cu`），一次启动里做完 softmax、取 top-k 和归一化。

路由段和专家段之间还有一条耦合：`RoutingMethodType`。Modular 的专家实现不关心路由方式；Monolithic 的要自己做路由，所以必须用 `_supports_routing_method` 声明支持哪几种，不支持的在选择时被筛掉。

### 5. runner：把几段串起来

模型代码调用 `FusedMoEFactory(...)`（`layer.py`，v0.35.0 里有 56 个参数），它构造三样东西并返回一个 `MoERunner`：

- 一个路由器（`create_fused_moe_router`）；
- 一个 `RoutedExperts`（`routed_experts.py`）：持有 `w13_weight`、`w2_weight` 等参数，以及一个 `quant_method`，后者持有选好的 `FusedMoEKernel`；
- `MoERunner`（`runner/moe_runner.py`）：每步的入口。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：一次 MoE 前向从 MoERunner.forward 到专家 kernel 的调用链
flowchart TB
    A["<b>MoERunner.forward(hidden_states, router_logits)</b><br/>• 模型的 decoder 层每步调一次"]
    B["<b>torch.ops.vllm.moe_forward</b><br/>• 自定义算子，把控制权转回 runner<br/>• CPU 上不经过算子，直接调 Python 函数"]
    C["<b>MoERunner._forward_impl</b><br/>• 需要时先启动共享专家、算路由分数<br/>• 朴素的跨卡分发：把各卡的输入 all-gather 到一起"]
    D{"quant_method.is_monolithic ?"}
    E["<b>router.select_experts</b><br/>• 得到 topk_weights、topk_ids"]
    F["<b>routed_experts.forward_modular</b><br/>• quant_method.apply<br/>• moe_kernel.apply：prepare、专家计算、finalize"]
    G["<b>routed_experts.forward_monolithic</b><br/>• 把 router_logits 直接交给专家 kernel"]
    H["<b>收尾</b><br/>• 加上共享专家的输出<br/>• 张量并行时做 all-reduce"]
    A --> B --> C --> D
    D -- "否" --> E --> F --> H
    D -- "是" --> G --> H
```

**说明**：

- `moe_forward` 是用 `direct_register_custom_op` 注册的自定义算子（注册一个 PyTorch 算子要交什么，见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)）。它的实现只有一行：按层的名字找到 runner，调 `_forward_impl`。这样做是为了让 `torch.compile` 把整个 MoE 层看成一个不透明的节点；配套的 `_moe_forward_fake` 只按输入形状返回一个空张量，供编译器推导形状；
- runner 还管几件专家 kernel 之外的事：[共享专家](# "tip: 有些模型（DeepSeek 系列）在路由专家之外还有每个 token 都要过的专家，叫 shared experts。它是一个普通的 FFN，输出和路由专家的输出相加。")、latent MoE 的输入输出变换、张量并行时最后的 all-reduce。共享专家怎样和跨卡合并重叠见[《MoE 层（下）：选择、调参与接入》的「共享专家和跨卡合并怎样重叠」](/moe-layer-operators-selection-and-integration.html#六共享专家和跨卡合并怎样重叠)；另外两件不属于「选哪个专家实现」，本文不展开；
- 跨卡的专家并行怎样和数据并行、张量并行叠加，见[《Multi-GPU：一张卡不够时如何扩展？》的「EP (Expert Parallelism)：把 Expert 分到各张卡」一章](/multi-gpu-scaling-strategies.html#五ep-expert-parallelism把-expert-分到各张卡)。

## 五、专家分在多张卡上

prepare 和 finalize 为什么要单独成段？单卡时它们几乎不做事；专家一多，一张卡放不下，要把专家分到几张卡上（专家并行），这时 token 得去找专家，算完再回来。怎样去、怎样回，有不同的办法。

### 1. 两种通信办法

例子：2 张卡，卡 0 放 e0、e1，卡 1 放 e2、e3；R0 的 3 个 token 在卡 0 上，R1 到 R4 的在卡 1 上。

![专家分在两张卡上，做法一：收齐全部 token，各算各的专家](/img/in-post/moe-layer-operators-computation-and-implementations-two-cards-allgather.svg)

![专家分在两张卡上，做法二：只发给需要的卡](/img/in-post/moe-layer-operators-computation-and-implementations-two-cards-alltoall.svg)

| 做法 | 每张卡收到什么 | 怎样合并 | vLLM 里 |
|---|---|---|---|
| 收齐全部 | 所有卡的 token | 各卡先把自己的部分加权求和，再跨卡相加 | 默认的 `allgather_reducescatter` |
| 按需发送 | 只有选了本卡专家的 token | 结果送回原来的卡，在那里加权求和 | DeepEP、FlashInfer NVLink、NIXL、Mooncake、MoRI 等 |

表：专家并行的两种通信办法

所以 prepare 和 finalize 必须是同一个类：怎样发出去，就得怎样收回来。各种通信库自己的做法见[《MoE 的通信——all-to-all、DeepEP 与 GPU 发起的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#七框架里的封装megatron-的-token-dispatcher-与-vllm-的-all2all-后端)。

### 2. 激活格式：收到的数据怎么摆

prepare 的输出要直接喂给专家段，两边对数据的摆法必须一致。这个摆法叫激活格式，`FusedMoEActivationFormat` 有三个值：

| 值 | 形状 | 含义 |
|---|---|---|
| `Standard` | (token 数, K) | 一行一个 token，和输入的摆法相同 |
| `BatchedExperts` | (专家数, 每个专家的最大 token 数, K) | 每个专家一格，格子里是分给它的 token |
| `PaddedStandard` | (行数上限, K) | 和 `Standard` 相同，但行数是上限，尾部或中间有无效行；无效行的 `topk_ids` 全是 −1 |

表：`FusedMoEActivationFormat` 的三个值

用上一节卡 0 收到的 6 个 token 来看：

![同样 6 个 token 的三种摆法（激活格式）](/img/in-post/moe-layer-operators-computation-and-implementations-activation-formats.svg)

**说明**：

- `BatchedExperts` 里 token 已经按专家分好了，专家段不用再排序，每个专家对自己那一格的前几行做矩阵乘。每个专家的 token 数由 `ExpertTokensMetadata.expert_num_tokens` 带过来；
- 这个格式是跨卡通信带来的：DeepEP 的 low-latency 模式（[《MoE 的通信——all-to-all、DeepEP 与 GPU 发起的通信》的「DeepEP 的 low-latency kernel 与 GPU 发起的通信」一章](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#五deepep-的-low-latency-kernel-与-gpu-发起的通信)）按专家收数据，收到的缓冲区就是每个专家一格；
- `PaddedStandard` 来自 DeepEP v2：接收方不做一次设备同步就不知道实际收到了多少行，于是按最坏情况分配，多出来的行是无效的；
- 专家段声明的格式要「包含」prepare 输出的格式。`is_superset` 的规则只有一条非平凡的：声明 `PaddedStandard` 的专家实现也能吃 `Standard`（没有无效行是有无效行的特例），反过来不行；`BatchedExperts` 只和自己兼容。

一个层用哪种格式，在选专家实现之前就由跨卡通信方式定下了：

```python title="vllm/model_executor/layers/fused_moe/config.py：FusedMoEConfig.activation_format（v0.35.0，节选）"
conf = self.moe_parallel_config
if (
    conf.use_deepep_ll_kernels
    or conf.use_nixl_ep_kernels
    or conf.use_mooncake_ep_kernels
    or conf.use_alltoall_batched_kernels
    or self.moe_backend == "batched_triton"
):
    return FusedMoEActivationFormat.BatchedExperts
elif conf.use_deepep_v2_kernels:
    return FusedMoEActivationFormat.PaddedStandard
else:
    return FusedMoEActivationFormat.Standard
```

### 3. 17 个 prepare/finalize 类怎么分

`prepare_finalize/` 下 15 个实现文件里有 17 个 prepare/finalize 类。用哪个由部署参数决定，和量化格式无关：`all2all_utils.py` 的 `maybe_make_prepare_finalize` 按 `--all2all-backend` 和并行配置构造其中一个。对选专家实现来说，只要看它们输出哪种格式：

| 输出的格式 | 几个类 | 有哪些 |
|---|---:|---|
| Standard | 11 | 单卡、`allgather_reducescatter`、DeepEP high-throughput、FlashInfer NVLink、MoRI、MoonEP |
| BatchedExperts | 5 | DeepEP low-latency、NIXL、Mooncake、`alltoall_batched`、`batched_triton` |
| PaddedStandard | 1 | DeepEP v2 |

表：17 个 prepare/finalize 类按输出格式分

完整的类名和触发条件见[附录第 3 节](#3-prepare_finalize-的-17-个类)。

**说明**：

- 「用 all2all kernel」的条件是 `FusedMoEParallelConfig.use_all2all_kernels`：开了专家并行，并且数据并行、[PCP](# "tip: prefill context parallel，vLLM 的一种并行方式：把 prefill 序列的计算拆给多个 rank。")、序列并行至少有一个大于 1；
- `--all2all-backend` 的默认值是 `auto`，`_resolve_all2all_backend` 把它解析成 `allgather_reducescatter`，只有在判断出部署适合 FlashInfer one-sided 时才换成后者；
- 每个类还有一个 `output_is_reduced()`。它告诉 runner：finalize 出来的结果是不是已经把各卡的份都加好了，runner 据此决定最后还要不要做 all-reduce；
- 除了激活格式，还有一处会影响专家实现的选择：专家实现的 `_supports_parallel_config` 是否接受这种通信方式。

### 4. 组合数从相乘变成相加

如果不分段，一个「DeepEP low-latency + FP8 + DeepGEMM」的 MoE 层和一个「单卡 + FP8 + DeepGEMM」的 MoE 层是两个不同的整层实现，通信方式数乘以专家 kernel 数都要写一遍。分段之后要写的是：17 个 prepare/finalize 类加上 `experts/` 里的专家类，两边各写各的。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：四段各自的可选实现，以及相邻两段之间靠什么对上
flowchart TB
    R["<b>路由（router/）</b><br/>• FusedTopKRouter<br/>• GroupedTopKRouter<br/>• FusedTopKBiasRouter<br/>• CustomRoutingRouter、ZeroExpertRouter、CPURouter 等"]
    P["<b>prepare（prepare_finalize/，17 个类）</b><br/>• 输出 Standard 的 11 个：NoDPEP、NaiveDPEP、DeepEP HT 等<br/>• 输出 BatchedExperts 的 5 个：DeepEP LL、NIXL、Mooncake 等<br/>• 输出 PaddedStandard 的 1 个：DeepEP v2"]
    X["<b>专家计算（experts/）</b><br/>• 声明 Standard：CUTLASS、FlashInfer、Marlin、AITER、CPU 等<br/>• 声明 PaddedStandard：Triton、DeepGEMM、TRT-LLM 的 Modular 版<br/>• 声明 BatchedExperts：各家的 batched 版"]
    W["<b>加权求和（4 个类）</b><br/>• NoOP<br/>• Contiguous<br/>• NaiveBatched<br/>• Delegate"]
    F["<b>finalize</b><br/>• 和 prepare 是同一个对象"]
    R -- "topk_indices_dtype：prepare 规定下标类型" --> P
    P -- "激活格式：专家声明的格式要包含 prepare 的" --> X
    X -- "finalize_weight_and_reduce_impl()" --> W
    W -- "finalize 调用它" --> F
```

**说明**：

- 两段能不能拼在一起，由三样东西决定：接口同为 Modular 或同为 Monolithic；激活格式满足 `is_superset`；专家实现的 `_supports_parallel_config` 接受这种通信方式。前两条在 `make_moe_kernel` 和 `FusedMoEKernel` 构造时检查，第三条在选择时检查；
- 所以不是任意两个都能拼：`CutlassExpertsFp8` 声明 `Standard`，和 `DeepEPLLPrepareAndFinalize`（`BatchedExperts`）拼不起来，要换成 `CutlassBatchedExpertsFp8`。同一个 kernel 库常常要写 standard 和 batched 两个专家类，区别只在取输入和写输出的方式；
- 加一种新的跨卡通信库，只要写一个 prepare/finalize 类，输出三种格式之一，现有的专家实现里声明了这种格式的都能直接用；加一种新的专家 kernel 同理。

SGLang v1.0.0 也把这一层分成两段，目录是 `python/sglang/srt/layers/moe/` 下的 `token_dispatcher/`（分发与合并）和 `moe_runner/`（各后端的专家计算）。两段之间怎么对上，做法不同：它不让两边各自声明格式，而是按（分发输出格式，runner 后端）成对登记转换函数，例如 `moe_runner/deep_gemm.py` 里有 `@register_pre_permute("standard", "deep_gemm")`、`@register_pre_permute("deepep_ll", "deep_gemm")`、`@register_pre_permute("deepep_normal", "deep_gemm")` 等几个。支持哪些组合，看的是登记了哪些对。

## 六、现有的专家实现

### 1. 先看差别

同样的几步，每种实现自己包办的不一样：

![六种专家实现各包办哪几步](/img/in-post/moe-layer-operators-computation-and-implementations-who-does-what.svg)

最要紧的差别在「搬输入」这一列：

![专家 e2 的 4 行怎样交给 kernel：交索引，还是搬成连续的一段](/img/in-post/moe-layer-operators-computation-and-implementations-index-or-copy.svg)

- **只交索引**：省一次整块拷贝和一次还原；代价是 kernel 每次取输入多查一次下标，输入行在显存里不连续；
- **搬成连续的一段**：多一次拷贝和一次还原；好处是矩阵乘读到的是连续的行。外部库的接口就这样定的，包它的专家类没有选择。

另外两处差别是权重加载后要不要换一种摆法，和加权求和在哪里做。下面逐个看，最后有一张对照表。

### 2. `TritonExperts`：索引交给 kernel，不搬数据

`experts/triton_moe.py` 的 `TritonExperts` 是覆盖面最广的一个：CUDA、ROCm 和 Intel GPU 上都能用，未量化、INT8、FP8 的几种 scale 粒度都支持，所有并行配置都接受。它的 `apply` 分六步：

1. `try_get_optimal_moe_config(...)`：按本步的 token 数取分块参数（[《MoE 层（下）：选择、调参与接入》的「每步：按 token 数定分块参数」](/moe-layer-operators-selection-and-integration.html#五每步按-token-数定分块参数)）；
2. `_prepare_expert_assignment(...)`：调 `moe_align_block_size`，得到第三章第 4 节的 `sorted_token_ids`、`expert_ids`、`num_tokens_post_padded`；
3. 第一次 `invoke_fused_moe_triton_kernel`：乘 `w1`，结果写进 (M, top_k, 2N) 的中间缓冲；
4. 激活：`silu(gate) * up`，量化模型在这里顺便把结果量化；
5. 第二次 `invoke_fused_moe_triton_kernel`：乘 `w2`，同时在 kernel 里乘上路由权重，结果写进 (M, top_k, K)；
6. `ops.moe_sum`：对 top_k 求和，写进 `output`。

第 2 步只产出索引，输入的行没有被搬动。骨架和第三章第 5 节自己写的那个一样，kernel 自己按索引取输入、按索引写输出：

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：fused_moe_kernel 取行、选专家、写回（v0.35.0，节选）"
offs_token_id = pid_m * BLOCK_SIZE_M + offs
# !ref tk-load
offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)

token_mask = offs_token < num_valid_tokens

# !ref tk-expert
off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

# !ref tk-a +2
a_ptrs = a_ptr + (
    offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
)

# !ref tk-c +1
c_rows = offs_token_id if C_IS_SORTED else offs_token
c_ptrs = c_ptr + stride_cm * c_rows[:, None] + stride_cn * offs_cn[None, :]
```

节选只留了四处，空行处省略了补位分支、取权重块、内层的乘加循环和乘路由权重的部分。

**说明**：

- 一个 Triton program 处理行方向的第 `pid_m` 个块。[它读 `sorted_token_ids` 的这一段](#tk-load)，得到 `BLOCK_SIZE_M` 个展平下标；不小于有效行数的是补位，被 `token_mask` 挡掉；
- [`expert_ids[pid_m]`](#tk-expert) 是这个块属于哪个专家，后面用它在 `w1` 或 `w2` 里定位权重；等于 −1 表示这个专家不在本卡，直接往输出写 0；
- [输入的地址](#tk-a)用 `offs_token // top_k` 算：展平下标除以 top_k 就是 token 编号，和第三章 `x[order // top_k]` 是同一件事，只是发生在 kernel 里；
- [输出的地址](#tk-c)默认用展平下标 `offs_token`：结果直接写到「先 token、后 slot」的位置，所以不需要单独的 unpermute。`C_IS_SORTED` 是一个特例：H100 上满足一串条件时，第一次乘的结果按排好的顺序存，第二次乘就能用 [TMA](# "tip: Tensor Memory Accelerator，Hopper 起的硬件单元，一条指令搬一整块连续的数据。") 整块读；
- 权重不需要换摆法：未量化时 `convert_to_unquantized_kernel_format` 对 Triton 后端只做 `.contiguous()`；
- 加权求和在自己这一段做完，`finalize_weight_and_reduce_impl()` 返回 `TopKWeightAndReduceNoOP`；
- 它声明的格式是 `PaddedStandard`，所以单卡（`Standard`）和 DeepEP v2 都能配。

内层的乘加循环、`GROUP_SIZE_M` 怎样让相邻的块复用缓存里的权重，见[《Triton——块级编程与编译器的边界》的「vLLM 的 `fused_moe_kernel`：grouped GEMM」一节](/triton-block-level-programming.html#2-vllm-的-fused_moe_kernelgrouped-gemm)。

### 3. `DeepGemmExperts`：把输入搬成连续的段

`experts/deep_gemm_moe.py` 的 `DeepGemmExperts` 调外部库 [DeepGEMM](# "tip: DeepSeek 开源的 FP8 矩阵乘库，kernel 在运行时按形状 JIT 编译。") 的分组矩阵乘。这个库的接口要求输入是一块连续的矩阵，每个专家占连续的一段，并且每段的行数对齐到它规定的倍数。所以它和 Triton 版相反，要真的把数据搬一遍：

1. `deepgemm_moe_permute(...)`：把量化后的输入按专家重排，拷进一块新的缓冲 `a1q_perm`，每个专家的段补齐到对齐值；同时得到 `grouped_layout`（每一行属于哪个专家）和逆排列 `inv_perm`；
2. `m_grouped_fp8_gemm_nt_contiguous((a1q, a1q_scale), (w1, self.w1_scale), mm1_out, grouped_layout)`：第一次分组矩阵乘；
3. `_act_mul_quant(...)`：激活、门控相乘、把结果量化成 FP8；激活是 SiLU 时这三件事在一个 kernel 里做；
4. 第二次 `m_grouped_fp8_gemm_nt_contiguous`；
5. `deepgemm_unpermute_and_reduce(...)`：按 `inv_perm` 还原，同时乘路由权重、求和。

**说明**：

- **输入格式**：`PaddedStandard`；
- **量化格式**：只接受两种。`_supports_quant_scheme` 写的是（`kFp8Static128BlockSym`，`kFp8Dynamic128Sym`），即权重按 128 × 128 的块各一个 scale、激活每 128 个元素动态算一个 scale 的 FP8；以及 Blackwell 上的 MXFP8；
- **权重布局**：类上有一个静态方法 `prepare_fp8_weights`，加载后调 `prepare_fp8_moe_layer_for_deepgemm` 把权重和 scale 处理成 DeepGEMM 要的形式；
- **平台**：`is_deep_gemm_supported()`，文档字符串写的是只支持 Hopper 和 Blackwell，另外要求 `VLLM_USE_DEEP_GEMM` 没被关掉、装了 `deep_gemm`、找得到 12.9 以上的 nvcc（库要用它做 JIT）；
- **不带门控的激活**不支持：`_supports_no_act_and_mul()` 返回 `False`。

FP8 的 DeepGEMM 后端实际登记的类不是它，而是 `TritonOrDeepGemmExperts`：一个同时持有 `DeepGemmExperts` 和 `TritonExperts` 的包装，每步按形状挑一个（[《MoE 层（下）：选择、调参与接入》的「其他每步才定的事」](/moe-layer-operators-selection-and-integration.html#5-其他每步才定的事)）。

### 4. `CutlassExpertsFp8`：vLLM 自己的 CUTLASS 分组矩阵乘

`experts/cutlass_moe.py` 的 `CutlassExpertsFp8` 用 vLLM 仓库里用 [CUTLASS](# "tip: NVIDIA 的 C++ 模板库，用来组装 GEMM kernel。") 写的分组矩阵乘（`csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm90.cu` 和 `grouped_mm_c3x_sm100.cu`，Python 入口是 `ops.cutlass_moe_mm`）。数据也要搬：

1. `moe_permute(...)`：一个 CUDA kernel（`csrc/moe/moe_permute_unpermute_op.cu`）把输入按专家重排，同时返回 `expert_first_token_offset`（第三章的 `offsets`）和 `inv_perm`；
2. `ops.get_cutlass_moe_mm_problem_sizes_from_expert_offsets(...)`：由 `offsets` 算出每个专家那一次矩阵乘的 (行, 列, 内维)，共 E 组，放进 `problem_sizes1`、`problem_sizes2`；
3. `ops.cutlass_moe_mm(mm1_out, a1q, w1, a1q_scale, w1_scale, expert_offsets, problem_sizes1, ...)`；
4. `apply_moe_activation`，再 `ops.scaled_fp8_quant` 把中间结果量化；
5. 第二次 `ops.cutlass_moe_mm`；
6. `moe_unpermute(...)`：还原，同时乘路由权重、求和。

**说明**：

- **输入格式**：`Standard`。batched 格式有另一个类 `CutlassBatchedExpertsFp8`，共用同一个矩阵乘入口，区别是跳过第 1、6 步（数据已经按专家分好），直接从每个专家的 token 数算 `problem_sizes`；
- **量化格式**：FP8 的三种组合：权重逐通道 + 激活逐 token 动态、权重逐张量 + 激活逐张量动态、权重和激活都是逐张量静态。不支持按块的 FP8；
- **平台**：`cutlass_group_gemm_supported()`：CUDA 平台，compute capability 低于 9.0 或不低于 11.0 的直接排除，其余的问编译进来的 C++ 实现；
- **并行配置**：不接受 DeepEP high-throughput 和两种 FlashInfer NVLink；
- **自动选择时默认不参与**：`Fp8MoEMethod` 调 oracle 时传 `allow_vllm_cutlass=False`，只有 compressed-tensors 的 W8A8 FP8 和在线 FP8 量化两条路径传 `True`。

CUTLASS 的 GEMM 是怎样由模板拼出来的，见[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html)。

### 5. FlashInfer TRT-LLM：路由也在 kernel 里

`experts/trtllm_bf16_moe.py` 包的是 [FlashInfer](# "tip: 一个 LLM 推理 kernel 库。它的 fused_moe 模块里有一组整层的 MoE kernel，vLLM 源码里称为 TRTLLM-Gen。") 里的 TRT-LLM 整层 kernel。同一个文件有两个专家类：

- `TrtLlmBf16ExpertsMonolithic`：Monolithic 接口，调 `flashinfer.fused_moe.trtllm_bf16_moe(routing_logits=router_logits, routing_bias=..., hidden_states=..., gemm1_weights=..., gemm2_weights=..., top_k=..., routing_method_type=..., ...)`。路由、排序、两次矩阵乘、激活、加权求和都在这一次调用里；
- `TrtLlmBf16ExpertsModular`：Modular 接口，调 `trtllm_bf16_routed_moe(topk_ids=(topk_ids, topk_weights), ...)`，路由由 vLLM 做。

**说明**：

- **输入格式**：Monolithic 版是 `Standard`；Modular 版是 `PaddedStandard`，类的文档字符串写的理由是这个 kernel 按 tile 跳过无效行，能直接吃 DeepEP v2 的输出；
- **权重布局**：kernel 要求中间维是 128 的倍数，并且权重按它的 BlockMajorK 块布局摆放。`convert_to_unquantized_kernel_format` 对这个后端先把中间维补零到 128 的倍数，再调 `convert_moe_weights_to_flashinfer_trtllm_block_layout`；
- **平台**：`_supports_current_device()` 要求 CUDA、compute capability 是 10.x（Blackwell），并且装的 FlashInfer 里有这个 kernel；
- **并行配置**：两个类互补。Monolithic 版只接受「不用 all2all kernel」或 `allgather_reducescatter`；Modular 版只接受其余的 all2all 后端（DeepEP high-throughput 除外）。所以 oracle 的 `backend_to_kernel_cls` 对这个后端返回的是 `[TrtLlmBf16ExpertsMonolithic, TrtLlmBf16ExpertsModular]`，按顺序问，同一部署里只有一个会答应；
- **路由方式**：Monolithic 版用 `_supports_routing_method` 列出它的 kernel 实现了的 7 种（`DeepSeekV3`、`Llama4`、`Renormalize`、`RenormalizeNaive`、`SigmoidRenorm`、`MiniMax2`、`Sigmoid`）；专家数超过 2048 时在 `is_supported_config` 里被拒；
- 工作区由 FlashInfer 自己管，`workspace_shapes` 的前两项返回 `(0,)`。

同一个目录里 `trtllm_fp8_moe.py`、`trtllm_nvfp4_moe.py`、`trtllm_mxfp4_moe.py` 是同一套做法用在不同量化格式上，各有 Monolithic 和 Modular 两个类。

### 6. `MarlinExperts`：只量化权重

`experts/marlin_moe.py` 的 `MarlinExperts` 用 Marlin 的 MoE 版 kernel（`csrc/moe/marlin_moe_wna16/`，入口 `ops.moe_wna16_marlin_gemm`）。Marlin 是做「权重低比特、激活 16 bit」矩阵乘的 kernel，权重解包和矩阵乘在同一个 kernel 里；它在线性层上的做法是《低比特线性层》的内容，kernel 内层见[《量化与融合 kernel——推理系统的其余部分》的「Weight-only 量化 GEMM（W4A16）」一章](/quantization-and-fused-kernels.html#三weight-only-量化-gemmw4a16)。

**说明**：

- **排序**：和 Triton 版一样用 `moe_align_block_size`，只交索引不搬数据。块大小不查表，由一个循环定：在 8、16、32、48、64 里取第一个使「平均每个专家的行数 ÷ 块大小」小于 0.9 的；
- **量化格式**：`_supports_quant_scheme` 要求激活的量化键是 `None`，权重键在 11 个里：INT4、INT8、FP8 的三种粒度、MXFP4、MXFP8、NVFP4 等。`executed_activation_key` 返回 `None`，意思是不管 checkpoint 要求激活怎么量化，它实际跑的都是不量化的激活。一个 W8A8 的 FP8 模型交给它，会被当成 W8A16 跑；这种替换默认只打一条警告，设了 `VLLM_STRICT_QUANT_SCHEME=1` 时变成拒绝；
- **权重布局**：加载后必须重排。INT4、INT8 权重的路径在 `oracle/int_wna16.py` 的 `_process_weights_marlin`：调 `ops.gptq_marlin_moe_repack` 重排权重，再用 `marlin_moe_permute_scales` 重排 scale；
- **平台**：CUDA，compute capability 7.5 以上；
- **输入格式**：`Standard`；batched 版是 `BatchedMarlinExperts`。

### 7. batched 格式的实现

跨卡通信用 DeepEP low-latency、NIXL、Mooncake 时，激活格式是 `BatchedExperts`，上面几个 Standard 的专家类都用不了。对应的 batched 版本是：

| Standard 版 | batched 版 | 文件 |
|---|---|---|
| `TritonExperts` | `BatchedTritonExperts` | `experts/fused_batched_moe.py` |
| `DeepGemmExperts` | `BatchedDeepGemmExperts` | `experts/batched_deep_gemm_moe.py` |
| `CutlassExpertsFp8` | `CutlassBatchedExpertsFp8` | `experts/cutlass_moe.py` |
| `MarlinExperts` | `BatchedMarlinExperts` | `experts/marlin_moe.py` |
| `FlashInferCuteDSLExperts` | `FlashInferCuteDSLBatchedExperts` | `experts/flashinfer_cutedsl_batched_moe.py` |

表：几个专家实现的 Standard 版与 batched 版

batched 版的专家类构造时多两个参数：`max_num_tokens`（每个专家那一格最多放多少 token）和 `num_dispatchers`（有多少张卡往这里发数据）。`FusedMoEExperts.__init__` 检查这一点：声明 `BatchedExperts` 的类必须给这两个参数，其他格式的类不许给。`make_moe_kernel` 从 prepare/finalize 对象上取 `max_num_tokens_per_rank()` 和 `num_dispatchers()` 填进去。这是 prepare/finalize 的两个抽象方法出现在基类里的原因。

`BatchedTritonExperts` 的 `finalize_weight_and_reduce_impl()` 返回 `TopKWeightAndReduceDelegate`：它只把每个专家格子里的结果算出来，加权求和交给通信库的 combine。

### 8. AITER、CPU 与其他

- **AITER（ROCm）**：`experts/rocm_aiter_moe.py` 的 `AiterExperts` 及其按格式分的子类（`AiterUnquantizedExperts`、`AiterFp8BlockExperts`、`AiterFp8TensorExperts`、`AiterFp8ChannelExperts`、`AiterMxfp4Experts`、`AiterInt4Experts`）调 AMD 的 AITER 库。输入量化和矩阵乘在库的一个融合 kernel 里做，所以 `expects_unquantized_inputs` 为真（和 MoRI 通信库配对时除外：那时量化在分发时做，以减少传输量）。它读的专家映射表是 0/1 掩码而不是局部编号，类上有 `consumes_expert_mask = True` 这个标记；
- **CPU**：`experts/cpu_moe.py` 的 `CPUUnquantizedExperts` 是可移植的向量化分组矩阵乘，x86、Arm、Power 各有一个子类；oracle 的顺序是先问体系结构专用的三个，最后是可移植版。同一个文件里还有 FP8、MXFP4、INT4、INT8 的 CPU 专家类；
- **FlashInfer 的其他几种**：`FlashInferExperts`（`flashinfer_cutlass_moe.py`）用 FlashInfer 里的 CUTLASS 分组矩阵乘；`flashinfer_cutedsl*.py` 用它的 CuTe DSL kernel；`FlashInferMoeEpExperts` 把跨卡分发、矩阵乘、合并做进一个 kernel，配 `PassThroughPrepareAndFinalize`；
- **Humming**：`experts/fused_humming_moe.py` 有三个类，对应库里的两种分组矩阵乘和 batched 格式：`HummingIndexedExperts`（`GemmType.INDEXED`）、`HummingGroupedExperts`（`GemmType.GROUPED_CONTIGUOUS`）、`BatchedHummingGroupedExperts`（声明 `BatchedExperts`）。

### 9. 对照表

| 专家类 | 接口 | 声明的激活格式 | 排序结果怎样交给 kernel | 加载后权重的处理 | 加权求和 | kernel 位置 |
|---|---|---|---|---|---|---|
| `TritonExperts` | Modular | PaddedStandard | 只交索引，kernel 按索引取行 | 不变 | 自己做（NoOP） | `fused_moe.py`（Triton） |
| `DeepGemmExperts` | Modular | PaddedStandard | 拷成按专家连续、对齐的缓冲 | `prepare_fp8_weights` | 自己做（NoOP） | 外部库 `deep_gemm` |
| `CutlassExpertsFp8` | Modular | Standard | 拷成按专家连续的缓冲，另给每个专家的问题尺寸 | 不变 | 自己做（NoOP），在 `moe_unpermute` 里 | `csrc/quantization/w8a8/cutlass/moe/` |
| `TrtLlmBf16ExpertsMonolithic` | Monolithic | Standard | kernel 内部完成，连路由一起 | 中间维补到 128 的倍数，转成块布局 | kernel 内部 | 外部库 `flashinfer` |
| `MarlinExperts` | Modular | Standard | 只交索引 | `gptq_marlin_moe_repack` 重排 | 自己做（NoOP） | `csrc/moe/marlin_moe_wna16/` |
| `BatchedTritonExperts` | Modular | BatchedExperts | 不需要：输入已按专家分格 | 不变 | 交给 finalize（Delegate） | `fused_batched_moe.py`（Triton） |

表：六个专家实现的对照

## 七、动手：把最小实现拆成两段

把第三章的最小实现照这个分法拆开。先是三种加权求和和两种 prepare/finalize：

```python title="分段的最小实现：激活格式、加权求和、两种 prepare/finalize"
class ActivationFormat(Enum):
    STANDARD = "standard"          # (num_tokens, hidden)
    BATCHED = "batched_experts"    # (num_experts, max_tokens_per_expert, hidden)


class ReduceNoOp:
    def apply(self, output, expert_out, topk_weights, topk_ids):
        output.copy_(expert_out)


class ReduceContiguous:            # expert_out: (M, top_k, K)，没乘权重
    def apply(self, output, expert_out, topk_weights, topk_ids):
        output.copy_((expert_out * topk_weights.unsqueeze(-1)).sum(dim=1))


class ReduceBatched:               # expert_out: (E, T, K)
    def apply(self, output, expert_out, topk_weights, topk_ids):
        output.zero_()
        for e in range(expert_out.shape[0]):
            hit = topk_ids == e                               # (M, top_k)
            tokens = hit.any(dim=1).nonzero().flatten()       # 按 token 序，与 prepare 一致
            weight = (hit * topk_weights).sum(dim=1)[tokens]
            output[tokens] += expert_out[e, : tokens.numel()] * weight.unsqueeze(-1)


class ReduceDelegate:
    """专家段不做加权求和，也不指定做法，由 prepare/finalize 段决定。"""


class NoEPPrepareFinalize:
    activation_format = ActivationFormat.STANDARD

    def prepare(self, x, topk_weights, topk_ids, num_experts):
        return x, None

    def finalize(self, output, expert_out, topk_weights, topk_ids, reduce_impl):
        if isinstance(reduce_impl, ReduceDelegate):
            reduce_impl = ReduceContiguous()
        reduce_impl.apply(output, expert_out, topk_weights, topk_ids)


class BatchedPrepareFinalize:
    activation_format = ActivationFormat.BATCHED

    def prepare(self, x, topk_weights, topk_ids, num_experts):
        M, K = x.shape
        hits = (topk_ids.unsqueeze(0) == torch.arange(num_experts).view(-1, 1, 1)).any(
            dim=2
        )                                                     # (E, M)
        expert_num_tokens = hits.sum(dim=1)
        capacity = int(expert_num_tokens.max())
        batched = torch.zeros(num_experts, capacity, K, dtype=x.dtype)
        for e in range(num_experts):
            tokens = hits[e].nonzero().flatten()
            batched[e, : tokens.numel()] = x[tokens]
        return batched, expert_num_tokens

    def finalize(self, output, expert_out, topk_weights, topk_ids, reduce_impl):
        if isinstance(reduce_impl, ReduceDelegate):
            reduce_impl = ReduceBatched()
        reduce_impl.apply(output, expert_out, topk_weights, topk_ids)
```

三个专家实现，各自声明格式和加权求和的做法：

```python title="分段的最小实现：三个专家实现"
class SortedExperts(Experts):      # Standard；排序、矩阵乘、还原、加权求和全在这一段
    def finalize_weight_and_reduce_impl(self):
        return ReduceNoOp()

    def apply(self, output, a, w1, w2, topk_weights, topk_ids, expert_num_tokens):
        output.copy_(moe_sorted(a, w1, w2, topk_weights, topk_ids, self.gated))


class MaskedExperts(Experts):      # Standard；只输出 (M, top_k, K)，只做门控 FFN
    supports_non_gated = False

    def finalize_weight_and_reduce_impl(self):
        return ReduceDelegate()

    def apply(self, output, a, w1, w2, topk_weights, topk_ids, expert_num_tokens):
        M, top_k = topk_ids.shape
        a_rep = a.repeat_interleave(top_k, dim=0)
        flat_ids = topk_ids.reshape(-1)
        out = output.view(M * top_k, -1)
        for e in range(w1.shape[0]):
            mask = flat_ids == e
            if mask.any():
                out[mask] = expert_ffn(a_rep[mask], w1[e], w2[e], self.gated)


class BatchedExperts(Experts):     # Batched；专家 e 只算自己那一格的前几行
    activation_format = ActivationFormat.BATCHED

    def finalize_weight_and_reduce_impl(self):
        return ReduceDelegate()

    def apply(self, output, a, w1, w2, topk_weights, topk_ids, expert_num_tokens):
        output.zero_()
        for e in range(w1.shape[0]):
            n = int(expert_num_tokens[e])
            if n:
                output[e, :n] = expert_ffn(a[e, :n], w1[e], w2[e], self.gated)
```

拼装的类检查格式，然后按 prepare → 专家计算 → finalize 的顺序调：

```python title="分段的最小实现：MoEKernel"
class MoEKernel:
    def __init__(self, prepare_finalize, experts):
        # !ref mini-check +8
        if experts.activation_format != prepare_finalize.activation_format:
            raise ValueError(
                "%s expects %s activations but the selected prepare/finalize uses %s"
                % (
                    type(experts).__name__,
                    experts.activation_format.value,
                    prepare_finalize.activation_format.value,
                )
            )
        self.prepare_finalize = prepare_finalize
        self.experts = experts

    def apply(self, x, w1, w2, topk_weights, topk_ids):
        M, K = x.shape
        E, top_k = w1.shape[0], topk_ids.shape[1]
        output = torch.empty(M, K, dtype=x.dtype)

        a, expert_num_tokens = self.prepare_finalize.prepare(x, topk_weights, topk_ids, E)

        reduce_impl = self.experts.finalize_weight_and_reduce_impl()
        # !ref mini-alloc +5
        if a.dim() == 3:
            expert_out = torch.empty(E, a.shape[1], K, dtype=x.dtype)
        elif isinstance(reduce_impl, ReduceNoOp):
            expert_out = torch.empty(M, K, dtype=x.dtype)
        else:
            expert_out = torch.empty(M, top_k, K, dtype=x.dtype)
        self.experts.apply(expert_out, a, w1, w2, topk_weights, topk_ids, expert_num_tokens)

        self.prepare_finalize.finalize(output, expert_out, topk_weights, topk_ids, reduce_impl)
        return output
```

**说明**：

- [格式检查](#mini-check)对应 vLLM 的 `make_moe_kernel`，报错的句式也照它写；
- [分配专家段的输出](#mini-alloc)对应 vLLM 的 `workspace_shapes`：框架不知道专家段要多大的输出，vLLM 让专家类自己报形状，这里简化成按格式和加权求和的做法分三种；
- 三个专家类的基类 `Experts` 只有三样默认值：`activation_format = ActivationFormat.STANDARD`、`supports_non_gated = True`，和构造时存下的 `gated`；
- 两个 prepare/finalize 类、三个专家类，写了 5 个类，能拼出 3 种合法的层：`NoEP + Sorted`、`NoEP + Masked`、`Batched + Batched`。`NoEP + Batched` 在构造时被格式检查拒绝。

```python title="分段的最小实现：三种拼法和参考实现比较"
reference = moe_naive(x, w1, w2, topk_weights, topk_ids, gated=True)
combos = [
    (NoEPPrepareFinalize, SortedExperts),
    (NoEPPrepareFinalize, MaskedExperts),
    (BatchedPrepareFinalize, BatchedExperts),
]
for pf_cls, experts_cls in combos:
    kernel = MoEKernel(pf_cls(), experts_cls(gated=True))
    out = kernel.apply(x, w1, w2, topk_weights, topk_ids)
    torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-5)

MoEKernel(NoEPPrepareFinalize(), BatchedExperts(gated=True))   # ValueError
```

```text title="moe_modular.py 的输出（PyTorch 2.2.2，CPU；节选第 1、2 段）"
== 1. 三种拼法都和参考实现一致 ==
NoEPPrepareFinalize      + SortedExperts   最大差 = 0.00e+00
NoEPPrepareFinalize      + MaskedExperts   最大差 = 0.00e+00
BatchedPrepareFinalize   + BatchedExperts  最大差 = 0.00e+00
== 2. 格式对不上的拼法在构造时被拒 ==
ValueError: BatchedExperts expects batched_experts activations but the selected prepare/finalize uses standard
```

三种合法的拼法和参考实现 `moe_naive` 的最大差都是 0；`NoEP + Batched` 在构造 `MoEKernel` 时抛出 `ValueError`，没有走到计算。

## 八、本文小结

1. **MoE 层算什么**：路由给每个 token 选 top_k 个专家和权重，每个 token 只在选中的专家里算 FFN，结果按权重相加。7 个 token、4 个专家、top-2 的例子里算 14 次 FFN，全算是 28 次。逐专家循环的 kernel 启动次数随专家数线性增长；fused 的做法是把（token，专家）对按专家排序，让一个 kernel 做完所有专家的矩阵乘。
2. **最小实现**：排序版比朴素版多三个索引数组。`order` 是按专家的稳定排序，`offsets` 是每个专家行数的前缀和，`inv` 是 `order` 的逆排列；取输入用 `order // top_k`，还原用 `y_perm[inv]`。GPU 上每个专家的段还要补齐到块大小的整数倍，补位填 M × top_k。Triton kernel 一个 program 处理一个行块，按 `expert_ids` 找权重、按下标取行和写回，一次启动做完所有专家。
3. **分段**：vLLM 把一层拆成路由、prepare、专家计算、finalize 四段，prepare 和 finalize 由同一个类实现。专家段和 prepare/finalize 之间靠三样东西对上：同为 Modular 或 Monolithic、激活格式（`Standard`、`BatchedExperts`、`PaddedStandard`）、专家类的 `_supports_parallel_config`。加权求和由谁做，通过 `TopKWeightAndReduce` 对象商定。专家分在多张卡上时，或者每张卡收齐全部 token，或者只把 token 发给需要的卡。分段之后，17 个 prepare/finalize 类和 `experts/` 里的专家类各写各的。
4. **现有的专家实现**差在三处：排序结果是只交索引（Triton、Marlin）还是拷成连续缓冲（DeepGEMM、CUTLASS）；权重加载后要不要换摆法；加权求和在专家段做还是交给 finalize。FlashInfer TRT-LLM 的 Monolithic 版连路由一起做。

专家段能和哪些 prepare/finalize 拼在一起、能做哪些量化格式，都写在专家类的能力声明里。vLLM 构造模型时就是逐个询问这些声明来选实现的；这个过程、常见部署各选到哪个实现、每步才定的参数，以及怎样自己加一种实现，在[《MoE 层（下）：选择、调参与接入》](/moe-layer-operators-selection-and-integration.html)。

**配套代码**：`ai-learning-labs/operator-development/moe-layer/`。`moe_min.py` 是第三章的朴素版、排序版和补齐布局，`triton_grouped_gemm.py` 是第三章第 5 节的 Triton kernel，`moe_modular.py` 的第 1、2 段是第七章的分段实现。两个 `moe_*.py` 只依赖 PyTorch，在笔记本的 CPU 上就能跑完；`triton_grouped_gemm.py` 要装 Triton 3.8 及以上，没有显卡时加 `TRITON_INTERPRET=1`。它们验证的都是算得对。第六章讲的 Triton、DeepGEMM、CUTLASS、FlashInfer 等真实实现需要对应的 NVIDIA 或 AMD 显卡，本文通过读源码讲它们的做法，没有运行。

## 九、自测

1. 3 个 token、3 个专家、top-2，`topk_ids = [[2, 0], [1, 2], [0, 2]]`。写出按专家稳定排序后的 `order`、`offsets` 和 `inv`。

   <details markdown="1"><summary>答案</summary>
   展平后 `flat_ids = [2, 0, 1, 2, 0, 2]`。专家 0 的展平下标是 1、4，专家 1 是 2，专家 2 是 0、3、5，所以 `order = [1, 4, 2, 0, 3, 5]`，`offsets = [0, 2, 3, 6]`。`inv[r]` 是 r 在 `order` 里的位置：`inv = [3, 0, 2, 4, 1, 5]`。
   </details>

2. 第 1 题的数据，块大小取 2，`sorted_token_ids` 多长？补位填什么值？`expert_ids` 是什么？

   <details markdown="1"><summary>答案</summary>
   三个专家分到 2、1、3 行，各补齐到 2 的倍数是 2、2、4，`sorted_token_ids` 长 8，`num_tokens_post_padded` 是 8。补位填 M × top_k = 6。`sorted_token_ids = [1, 4, 2, 6, 0, 3, 5, 6]`，共 4 个块，`expert_ids = [0, 1, 2, 2]`。
   </details>

3. `DeepEPV2PrepareAndFinalize` 能和 `CutlassExpertsFp8` 拼成一个 `FusedMoEKernel` 吗？和 `TritonExperts` 呢？

   <details markdown="1"><summary>答案</summary>
   和 `CutlassExpertsFp8` 不能：DeepEP v2 输出 `PaddedStandard`，`CutlassExpertsFp8` 声明 `Standard`，`Standard.is_superset(PaddedStandard)` 为假，它不知道要跳过无效行。和 `TritonExperts` 能：它声明的就是 `PaddedStandard`。
   </details>

4. `BatchedTritonExperts` 的 `finalize_weight_and_reduce_impl()` 返回 `TopKWeightAndReduceDelegate`。它和 `BatchedPrepareAndFinalize` 配对时，加权求和实际由哪个类做？

   <details markdown="1"><summary>答案</summary>
   `TopKWeightAndReduceNaiveBatched`。`BatchedPrepareAndFinalize.finalize` 看到 `Delegate` 就换成 `TopKWeightAndReduceNaiveBatched(self.rank)`，它按 `topk_ids` 找到每个 token 在各专家格子里的行，乘权重后加回 (M, K) 的输出。
   </details>

## 十、附录

### 1. 路由器的选择顺序

`router/router_factory.py` 的 `create_fused_moe_router` 按固定的优先级选一个路由器类：

| 优先级 | 类 | 条件 |
|---:|---|---|
| 1 | `ZeroExpertRouter` | `zero_expert_type` 不为空 |
| 2 | `CPURouter` | 平台是 CPU：一个类覆盖 CPU 专家实现支持的全部路由方式 |
| 3 | `GroupedTopKRouter` | `use_grouped_topk` 为真（DeepSeek-V3 的分组 top-k），且分组不能退化成普通 top-k |
| 4 | `CustomRoutingRouter` | 模型给了 `custom_routing_function` |
| 5 | `FusedTopKBiasRouter` | 有 `e_score_correction_bias` 或 `hash_indices_table` |
| 6 | `AiterSharedRoutedFusedMoERouter` | ROCm 上启用了 AITER 的共享专家融合 |
| 7 | `FusedTopKRouter` | 以上都不是 |

表：`create_fused_moe_router` 的选择顺序

`router/` 目录里其余的文件是给特定模型和平台的：`gate_linear.py` 是算路由分数的那个线性层，`bf16x3_router_gemm_sm90.py`、`bf16x3_router_gemm_sm100.py`、`bf16x3_router_gemm_rocm.py` 是它的专用矩阵乘，`dsv4_topk.py` 是一个 Triton 写的 top-k kernel（文件名里的 dsv4 指 DeepSeek V4），`routing_simulator_router.py` 在设了 `VLLM_MOE_ROUTING_SIMULATION_STRATEGY` 时顶替选中的路由器，用来模拟路由结果。

### 2. 基类要实现的方法与参数

| 基类（`modular_kernel.py`） | 管哪一段 | 子类必须实现 | 什么时候被调 |
|---|---|---|---|
| `FusedMoEPrepareAndFinalize` | prepare/finalize 两种接口的公共部分 | `activation_format`<br/>`topk_indices_dtype()`<br/>`max_num_tokens_per_rank()`<br/>`num_dispatchers()`<br/>`output_is_reduced()` | 构造 kernel 时：检查格式，给 batched 的专家类取构造参数；`topk_indices_dtype()` 和 `output_is_reduced()` 每步由 runner 读 |
| `FusedMoEPrepareAndFinalizeModular` | Quantize-Dispatch 与 Combine | `prepare(...)`<br/>`finalize(...)` | 每步各一次，专家计算的前后 |
| `FusedMoEPrepareAndFinalizeMonolithic` | 同上，Monolithic 接口 | `prepare(a1, router_logits, ...)`<br/>`finalize(fused_expert_output)` | 每步各一次 |
| `FusedMoEExperts` | 专家段两种接口的公共部分：能力声明 | `activation_format()`<br/>`_supports_current_device()`<br/>`_supports_no_act_and_mul()`<br/>`_supports_quant_scheme(...)`<br/>`_supports_activation(...)`<br/>`_supports_parallel_config(...)` | 构造时，oracle 逐个候选询问（[《MoE 层（下）：选择、调参与接入》的「构造时：怎样选出专家实现」](/moe-layer-operators-selection-and-integration.html#三构造时怎样选出专家实现)） |
| `FusedMoEExpertsModular` | Permute-Experts-Unpermute | `workspace_shapes(...)`<br/>`finalize_weight_and_reduce_impl()`<br/>`apply(...)` | 每步：先问工作区形状，再调 `apply` |
| `FusedMoEExpertsMonolithic` | 路由 + 专家计算 | `apply(hidden_states, w1, w2, router_logits, ...)`<br/>`_supports_routing_method(...)`<br/>`_supports_router_logits_dtype(...)` | 每步一次 |
| `TopKWeightAndReduce` | 加权求和 | `apply(output, fused_expert_output, topk_weights, topk_ids, apply_router_weight_on_input)` | 每步，在 `finalize` 里 |
| `FusedMoEKernel` | 把一个 prepare/finalize 和一个专家实现拼成一个可调用的对象 | 不继承（`@final`） | 构造一次，每步调它的 `apply` |

表：`modular_kernel.py` 里各个基类管的段和要实现的方法

每步都被调的两个方法的参数：

- **`prepare(a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input, quant_config, defer_input_quant)`**，返回五元组：
  1. 量化并分发之后的输入 `a1q`；
  2. 它的量化 scale（没量化时是 `None`）；
  3. 一个 `ExpertTokensMetadata`，里面是本卡每个专家分到的 token 数（单卡的实现返回 `None`）；
  4. 分发之后本卡收到的 `topk_ids`；
  5. 分发之后本卡收到的 `topk_weights`。后两项只有跨卡的实现才返回，单卡返回 `None`，框架沿用原来的；
- **`apply(output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input)`**：`hidden_states` 就是 `prepare` 返回的 `a1q`；`w1`、`w2` 是层上的 `w13_weight`、`w2_weight`；`workspace13`、`workspace2` 是框架按 `workspace_shapes` 的返回值分配的两块临时显存；结果写进 `output`。

**说明**：

- `expert_map`：专家并行时用的映射表，长度是全局专家数，把全局专家编号映射成本卡的局部编号，不在本卡的专家是 −1；
- `defer_input_quant`：有些专家 kernel 把输入量化和矩阵乘做在一次调用里，这时 `prepare` 不量化，把原始输入交下去。专家实现用 `expects_unquantized_inputs` 属性声明这一点，基类默认是 `False`；
- `apply_router_weight_on_input`：少数模型（top_k = 1 的）要求把路由权重乘在输入上而不是输出上；
- `workspace13` 这个名字的意思是第一次和第三次要用的临时区共用一块：第一次矩阵乘的输出用完之后，第二次矩阵乘的输出可以复用同一块显存。

### 3. `prepare_finalize/` 的 17 个类

| 类 | 什么时候用 | 激活格式 | finalize 的输出已跨卡合并 |
|---|---|---|---|
| `MoEPrepareAndFinalizeNoDPEPModular` / `…Monolithic` | 不用 all2all kernel，且 `dp_size` 为 1：单卡或纯张量并行 | Standard | 否 |
| `MoEPrepareAndFinalizeNaiveDPEPModular` / `…Monolithic` | `--all2all-backend allgather_reducescatter`，或数据并行但没开专家并行 | Standard | 否 |
| `DeepEPHTPrepareAndFinalize` | `deepep_high_throughput` | Standard | 是 |
| `DeepEPLLPrepareAndFinalize` | `deepep_low_latency` | BatchedExperts | 是 |
| `DeepEPV2PrepareAndFinalize` | `deepep_v2` | PaddedStandard | 是 |
| `FlashInferNVLinkOneSidedPrepareAndFinalize` | `flashinfer_nvlink_one_sided` | Standard | 是 |
| `FlashInferNVLinkTwoSidedPrepareAndFinalize` | `flashinfer_nvlink_two_sided` | Standard | 是 |
| `NixlEPPrepareAndFinalize` | `nixl_ep` | BatchedExperts | 是 |
| `MooncakeEPPrepareAndFinalize` | `mooncake_ep` | BatchedExperts | 是 |
| `MoonEPPrepareAndFinalize` | `moonep` | Standard | 是 |
| `MoriPrepareAndFinalize` | `mori_high_throughput`、`mori_low_latency`，或 `mori` 且未启用 EPv2 | Standard | 是 |
| `MoriEPv2PrepareAndFinalize` | `mori` 且启用 EPv2 | Standard | 是 |
| `AllToAllBatchedPrepareAndFinalize` | `alltoall_batched`（XPU） | BatchedExperts | 是 |
| `BatchedPrepareAndFinalize` | XPU 上 `--moe-backend batched_triton`；也是 batched 格式的单卡参考实现 | BatchedExperts | 否 |
| `PassThroughPrepareAndFinalize` | 专家实现自己做分发和合并（FlashInfer 的 MoE-EP 整体 kernel） | Standard | 是 |

表：`prepare_finalize/` 下的 17 个类（两行各含 Modular、Monolithic 两个类）

### 4. `experts/` 的 44 个文件

`experts/` 下除 `__init__.py` 外有 44 个文件。按技术栈归类：

| 技术栈 | 文件数 | 文件（省略 `_moe.py` 后缀） | kernel 在哪里 |
|---|---:|---|---|
| vLLM 自己的 Triton kernel 及其派生 | 9 | `triton`<br/>`fused_batched`<br/>`int4_emulation`、`nvfp4_emulation`、`mxfp8_emulation`、`ocp_mx_emulation`<br/>`mxfp8_native`、`lut_b`、`rdna3_int4_int8` | `fused_moe/fused_moe.py` 的 `fused_moe_kernel`；排序与求和在 `csrc/moe/moe_align_sum_kernels.cu` |
| vLLM 自己的 CUTLASS kernel | 1 | `cutlass`（5 个专家类） | `csrc/quantization/` 下；FP8 的在 `w8a8/cutlass/moe/` |
| DeepGEMM | 2 | `deep_gemm`、`batched_deep_gemm` | 外部库 `deep_gemm`，运行时 JIT 编译 |
| 运行时二选一的包装 | 3 | `fallback`（基类）、`triton_deep_gemm`、`triton_cutlass` | 包装上面两类 |
| FlashInfer | 12 | `trtllm_bf16`、`trtllm_fp8`、`trtllm_nvfp4`、`trtllm_mxfp4`、`trtllm_mxint4`、`trtllm_lora`<br/>`flashinfer_cutlass`<br/>`flashinfer_cutedsl`、`flashinfer_cutedsl_batched`、`flashinfer_cutedsl_sm90`<br/>`flashinfer_b12x`、`flashinfer_moe_ep` | 外部库 `flashinfer` |
| Marlin | 1 | `marlin` | `csrc/moe/marlin_moe_wna16/` |
| Humming | 1 | `fused_humming` | 外部库 `humming-kernels` |
| `triton_kernels`（gpt-oss 的 MXFP4） | 1 | `gpt_oss_triton_kernels` | 外部库 `triton_kernels` |
| AMD GPU | 6 | `rocm_aiter`、`aiter_mxfp4_w4a16`、`aiter_mxfp4_w4a4`、`aiter_mxfp4_w4a8`、`aiter_mxfp8`<br/>`rdna3` | 外部库 AITER；`rdna3` 是 vLLM 自带的 HIP kernel（`csrc/rocm/moe_q_gemm_rdna3.cu`） |
| CPU | 3 | `cpu`、`cpu_int4`、`zentorch` | 通过 `torch.ops` 调用的 CPU 算子（`_C`、`zentorch`） |
| Intel GPU | 1 | `xpu` | Intel GPU 平台的算子 |
| MoonEP 配套 | 1 | `moonep_experts` | 外部库 MoonEP |
| 不是专家实现 | 3 | `lora_context.py`、`lora_experts_mixin.py`、`ocp_mx_routed_dequant.py` | LoRA 的上下文与混入类，按路由反量化的工具函数 |

表：`experts/` 下 44 个文件按技术栈归类

另有两个专家类放在 `fused_moe/` 顶层而不在 `experts/` 里：`hpc_moe.py` 的 `HPCExperts` 和 `b12x.py` 的 `B12xExperts`。

名字里带 `emulation` 的几个文件不是为了快：它们继承 `TritonExperts`，用普通的 Triton kernel 模拟一种量化格式的算术，给没有原生 kernel 的硬件兜底，或者用来验证精度。`lut_b_moe.py` 的文档字符串写了做法：权重在加载时一次性反量化成模型的数据类型，每次矩阵乘之前对激活做一遍「量化再反量化」。

[^q0]: 一个 token 进 MoE 层，路由先在所有专家上打分，选出分数最高的 top_k 个专家和各自的权重（常见做法是 softmax → 取最大的 top_k 个 → 除以它们的和）；token 只在选中的专家里算 FFN，结果按权重相加。7 个 token、4 个专家、top-2 的例子里算 14 次 FFN，全算是 28 次。照公式逐个专家循环，kernel 启动次数随专家数线性增长，每次矩阵乘的行数还不同。fused 的做法是把 M × top_k 个（token，专家）对按专家稳定排序，让同一个专家的行挨在一起，一个 grouped GEMM kernel 做完所有专家的矩阵乘。排序版比朴素版多三个索引数组：`order`（排序后第 p 行来自哪个展平下标）、`offsets`（每个专家行数的前缀和）、`inv`（`order` 的逆排列）；取输入用 `order // top_k`，还原用 `y_perm[inv]`。GPU 上每个专家的段还要补齐到块大小的整数倍，补位填 M × top_k，这是 `moe_align_block_size` 的输出布局。详见[第二章](#二moe-层算什么)、[第三章](#三自己实现一个最小的)。

[^q1]: 四段：路由（Router）、量化与分发（prepare）、重排 + 专家矩阵乘 + 还原（专家计算）、送回与合并（finalize）；prepare 和 finalize 由同一个类实现，因为两头用同一套跨卡通信机制。相邻两段靠三样东西对上：同为 Modular 或同为 Monolithic 接口；激活格式满足 `is_superset`（`Standard`、`BatchedExperts`、`PaddedStandard`，声明 `PaddedStandard` 的专家也能吃 `Standard`）；专家类的 `_supports_parallel_config` 接受这种通信方式。加权求和由谁做，通过专家段交出的 `TopKWeightAndReduce` 对象商定。分段之后，17 个 prepare/finalize 类和 `experts/` 里的专家类各写各的，组合数从相乘变成相加。现有的专家实现差在三处：排序结果是只交索引（Triton、Marlin）还是拷成按专家连续的缓冲（DeepGEMM、CUTLASS）；权重加载后要不要换摆法（DeepGEMM、Marlin、TRT-LLM 要换）；加权求和在专家段做还是交给 finalize（batched 版交给 finalize）。FlashInfer TRT-LLM 的 Monolithic 版连路由一起做。详见[第四章](#四vllm-把一层分成四段)、[第五章](#五专家分在多张卡上)、[第六章](#六现有的专家实现)。
