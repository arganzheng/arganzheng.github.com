---
layout: post
series: operator-development
title: "算子开发（05）：MoE 层"
subtitle: "The MoE Layer: Routing, Dispatch, Expert Computation, Combine and How the Pieces Are Assembled"
tags: [Operator, Kernel, vLLM, MoE, Quantization, AI-Infra]
catalog: true
updated: 2026-12-19
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

MoE（Mixture of Experts，混合专家）模型把每层 decoder 里的 [FFN](# "tip: feed-forward network，前馈网络。Transformer 每层 attention 之后的那个两层全连接：升维、激活、降维。") 换成一组结构相同、权重不同的 FFN，每一个叫一个**专家**；每个 token 只进其中几个。Mixtral-8x7B 每层 8 个专家，每个 token 选 2 个；DeepSeek-V3 每层 256 个专家，每个 token 选 8 个。

对引擎来说，这一层要做四件事：

1. **路由**：给每个 token 在所有专家上打分，选出分数最高的 k 个专家和各自的权重；
2. **分发**：把 token 送到它选中的专家所在的位置。专家分布在多张卡上时，这一步是跨卡通信；
3. **专家计算**：每个专家对分给自己的 token 算一遍 FFN；
4. **合并**：把一个 token 在 k 个专家上的结果按权重加回一行，跨卡时先把结果送回原来的卡。

每一件都有多种做法。vLLM v0.35.0 的 `vllm/model_executor/layers/fused_moe/` 下，`router/` 有 18 个文件，`prepare_finalize/`（分发与合并）有 15 个，`experts/`（专家计算）有 44 个，`configs/` 里还有 369 个调优 JSON。[《算子开发》总纲](/operator-development-from-kernel-to-engine.html)把算子按「实现绑了什么」分类：RMSNorm 什么都不绑，低比特线性层绑权重的布局，attention 绑 KV cache。MoE 层同时绑三样：专家权重的布局、跨卡通信方式、本步的 token 数。前两样在构造模型时就定了，第三样每一步才知道。本文的核心问题是：

> **一个 MoE 层同时绑着专家权重的布局、跨卡通信方式和本步的 token 数，「用哪个实现」这个决定是怎样拆成几次做的，各在什么时候做？[^q0] 要给 vLLM 加一种专家计算的实现，要写哪个类、实现哪些方法、在哪里登记？[^q1]**

读完本文，读者应该能自己写出一个 MoE 层的最小实现，说得出 vLLM 里一个 MoE 层由哪几段组成、每段的输入输出是什么，并能照着接口给它加一种专家计算的实现。

## 一、总览

本文按**一个决定最早能在什么时候做**来组织。第二、三章不涉及引擎：先把 MoE 层算什么讲清，再用 PyTorch 写出朴素版和排序版两个最小实现。第四、五章讲结构：vLLM 把这一层拆成哪几段，现有的专家实现各落在哪一段、怎么做。第六、七章讲两次决定：构造时按量化格式、平台和跨卡方式选专家实现，每步再按 token 数查分块参数。第八、九章是落地：加一种实现要写什么，怎么测。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从 MoE 层算什么，到它怎样分段、分两次选实现
flowchart TB
    subgraph GA["算法（第二、三章）"]
        direction TB
        C2["<b>MoE 层算什么（第二章）</b><br/>• 公式与四步：路由打分、选专家、专家 FFN、加权求和<br/>• 4 个 token、4 个专家、top-2 的手算例子<br/>• 逐专家循环为什么慢，fused 指什么"]
        C3["<b>最小实现（第三章）</b><br/>• 朴素版：逐专家掩码<br/>• 排序版：permute、分段矩阵乘、unpermute<br/>• vLLM 补齐到块大小的索引布局"]
        C2 -- "照公式写出来" --> C3
    end
    subgraph GB["结构（第四、五章）"]
        direction TB
        C4["<b>层的分段结构（第四章）</b><br/>• 路由、prepare、专家计算、finalize 四段<br/>• 每个基类要实现的方法和被调用的时机<br/>• 激活格式决定哪两段能拼在一起"]
        C5["<b>现有的专家实现（第五章）</b><br/>• Triton、DeepGEMM、CUTLASS、FlashInfer TRT-LLM、Marlin<br/>• 各自的输入格式、权重布局、kernel 位置"]
        C4 -- "专家计算这一段有哪些做法" --> C5
    end
    subgraph GC["两次决定（第六、七章）"]
        direction TB
        C6["<b>构造时：选专家实现（第六章）</b><br/>• 按量化格式分的 oracle<br/>• 候选顺序与 is_supported_config 的 14 项检查<br/>• 手动指定与选不到时的报错"]
        C7["<b>每步：查分块参数（第七章）</b><br/>• 按 token 数 M 取最近的键<br/>• 369 个调优 JSON 与默认配置<br/>• CUDA Graph 捕获时 M 固定"]
        C6 -- "实现定了，参数还没定" --> C7
    end
    subgraph GD["落地（第八、九章）"]
        direction TB
        C8["<b>接进 vLLM（第八章）</b><br/>• 写一个 FusedMoEExpertsModular 子类<br/>• 在 oracle 里登记，树外插件的入口"]
        C9["<b>测试与验收（第九章）</b><br/>• 组合测试与参考实现<br/>• 容忍度，怎样确认选中了谁"]
        C8 -- "写完怎么验" --> C9
    end
    C3 -- "排序、矩阵乘、还原各放在哪一段" --> C4
    C5 -- "这么多实现怎么选" --> C6
    C7 -- "自己加一种" --> C8
    classDef algo fill:#e3f2fd,stroke:#1565c0
    classDef struct fill:#fff3e0,stroke:#b45309
    classDef decide fill:#e8f5e9,stroke:#2e7d32
    classDef land fill:#f3e5f5,stroke:#6a1b9a
    class C2,C3 algo
    class C4,C5 struct
    class C6,C7 decide
    class C8,C9 land
```

**说明**：

- **算法 ① MoE 层算什么**：公式、一个能手算的例子、朴素做法的开销和 fused 的含义（[第二章](#二moe-层算什么)）。
- **算法 ② 最小实现**：CPU 上的朴素版和排序版，排序用到的三个索引数组（[第三章](#三最小实现朴素版与排序版)）。
- **结构 ① 层的分段结构**：`modular_kernel.py` 的几个基类各管哪一段，`router/`、`runner/`、`prepare_finalize/`、`experts/` 四个目录里各有什么（[第四章](#四层的分段结构)）。
- **结构 ② 现有的专家实现**：六种实现的做法和差别（[第五章](#五现有的专家实现)）。
- **两次决定 ① 构造时**：`fused_moe/oracle/` 怎样选出一个专家实现类（[第六章](#六构造时的决定选专家实现)）。
- **两次决定 ② 每步**：`try_get_optimal_moe_config` 怎样按 token 数取分块参数（[第七章](#七每步的决定按-token-数查分块参数)）。
- **落地 ① 接进 vLLM**：新增一种专家实现的步骤和骨架代码（[第八章](#八接进-vllm加一种专家实现)）。
- **落地 ② 测试与验收**：`tests/kernels/moe/` 的组织和比较对象（[第九章](#九测试与验收)）。

全文用到的符号沿用 vLLM 源码里的字母：

| 符号 | 含义 | Mixtral-8x7B | 本文的手算例子 |
|---|---|---:|---:|
| M | 本步进入这一层的 token 数 | 每步不同 | 4 |
| E | 专家数 | 8 | 4 |
| top_k | 每个 token 选几个专家 | 2 | 2 |
| K | 隐藏维度（FFN 的输入、输出宽度） | 4096 | 2 |
| N | FFN 的中间维度 | 14336 | 2 |

表：MoE 层的五个尺寸

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | MoE 层算什么 | 公式<br/>手算例子<br/>朴素做法为什么慢<br/>fused 的含义 |
| 三 | 最小实现 | 路由与单个专家的 FFN<br/>朴素版<br/>排序版与三个索引数组<br/>补齐到块大小 |
| 四 | 层的分段结构 | 四段与两种接口<br/>每个基类管哪一段<br/>激活格式<br/>加权求和由谁做<br/>路由段<br/>runner<br/>prepare_finalize 的 17 个类<br/>experts 的 44 个文件<br/>组合数从相乘变成相加<br/>动手：把最小实现拆成两段 |
| 五 | 现有的专家实现 | Triton<br/>DeepGEMM<br/>vLLM CUTLASS<br/>FlashInfer TRT-LLM<br/>Marlin<br/>batched 格式的实现<br/>AITER、CPU 与其他<br/>对照表 |
| 六 | 构造时的决定 | 选择发生在哪里<br/>oracle 基类<br/>`is_supported_config` 的检查顺序<br/>各格式的候选顺序<br/>跨卡通信怎样筛掉候选<br/>手动指定<br/>选不到时<br/>选中之后的权重转换 |
| 七 | 每步的决定 | 取配置的入口<br/>查找顺序<br/>文件名与内容<br/>默认配置<br/>每步定下的其他事<br/>和 CUDA Graph 的关系 |
| 八 | 接进 vLLM | 四步<br/>骨架代码<br/>在 oracle 里登记<br/>树外插件 |
| 九 | 测试与验收 | 测试目录<br/>组合测试<br/>容忍度<br/>确认选中了谁 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 8 道题 |

表：本文的章节安排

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

公式里的求和号是一个内层循环，写成代码是两层 `for`：

```python title="MoE 层公式对应的两层循环"
for t in range(M):                  # 每个 token
    y[t] = 0
    for s in range(top_k):          # 它选中的每个专家
        e = topk_ids[t][s]
        y[t] += topk_weights[t][s] * ffn(x[t], w1[e], w2[e])
```

路由的做法是给每个 token 一行 E 个分数（router logits，由一个 K → E 的线性层算出），再从分数里选专家。最常见的一种是 softmax → 取最大的 top_k 个 → 把这 top_k 个概率除以它们的和，让权重加起来等于 1。vLLM 把它记作 `RoutingMethodType.RenormalizeNaive`；`config.py` 的这个枚举里还列着 DeepSeek-V3 的分组 top-k、sigmoid 打分等十几种。

### 2. 手算例子

4 个 token、4 个专家、top-2，K = N = 2。为了能手算，激活用不带门控的 ReLU；路由分数取成整数的自然对数，softmax 之后正好是这些整数除以行和。

| token | 输入 x | exp(路由分数)：e0、e1、e2、e3 |
|---|---|---|
| t0 | [1, 2] | 6、2、1、1 |
| t1 | [2, 0] | 1、1、2、6 |
| t2 | [1, 3] | 3、1、5、1 |
| t3 | [−1, 1] | 5、1、1、3 |

表：手算例子的输入与路由分数

| 专家 | W1（2×2） | W2（2×2） |
|---|---|---|
| e0 | [[1, 0], [0, 1]] | [[1, 1], [0, 1]] |
| e1 | [[1, −1], [0, 2]] | [[2, 0], [0, 1]] |
| e2 | [[0, 1], [1, 0]] | [[1, 0], [1, 1]] |
| e3 | [[−1, 0], [1, 1]] | [[1, −1], [0, 2]] |

表：手算例子里四个专家的权重

**① 路由打分与 ② 选专家**。每行的四个数加起来都是 10，softmax 就是各除以 10；取最大的两个，再除以这两个的和：

| token | softmax | 选中的专家 | 归一化后的权重 |
|---|---|---|---|
| t0 | 0.6、0.2、0.1、0.1 | e0、e1 | 0.6 ÷ 0.8 = 0.75，0.2 ÷ 0.8 = 0.25 |
| t1 | 0.1、0.1、0.2、0.6 | e3、e2 | 0.75，0.25 |
| t2 | 0.3、0.1、0.5、0.1 | e2、e0 | 0.5 ÷ 0.8 = 0.625，0.3 ÷ 0.8 = 0.375 |
| t3 | 0.5、0.1、0.1、0.3 | e0、e3 | 0.625，0.375 |

表：手算例子的路由结果

写成两个张量：`topk_ids = [[0, 1], [3, 2], [2, 0], [0, 3]]`，`topk_weights = [[0.75, 0.25], [0.75, 0.25], [0.625, 0.375], [0.625, 0.375]]`，形状都是 (M, top_k) = (4, 2)。一行里的两个位置下文叫 slot 0、slot 1。

**③ 专家 FFN**。一共 M × top_k = 8 个（token，专家）对。把它们按「先 token、后 slot」排成一列，编号 r = t × top_k + s，下文叫展平下标：

| r | token | slot | 专家 | x | h = W1·x | relu(h) | FFN = W2·relu(h) |
|---:|---|---:|---|---|---|---|---|
| 0 | t0 | 0 | e0 | [1, 2] | [1, 2] | [1, 2] | [3, 2] |
| 1 | t0 | 1 | e1 | [1, 2] | [−1, 4] | [0, 4] | [0, 4] |
| 2 | t1 | 0 | e3 | [2, 0] | [−2, 2] | [0, 2] | [−2, 4] |
| 3 | t1 | 1 | e2 | [2, 0] | [0, 2] | [0, 2] | [0, 2] |
| 4 | t2 | 0 | e2 | [1, 3] | [3, 1] | [3, 1] | [3, 4] |
| 5 | t2 | 1 | e0 | [1, 3] | [1, 3] | [1, 3] | [4, 3] |
| 6 | t3 | 0 | e0 | [−1, 1] | [−1, 1] | [0, 1] | [1, 1] |
| 7 | t3 | 1 | e3 | [−1, 1] | [1, 0] | [1, 0] | [1, 0] |

表：手算例子的 8 次专家 FFN

以 r = 1 为例：$$W_1 x = [1 \times 1 + (-1) \times 2,\ 0 \times 1 + 2 \times 2] = [-1, 4]$$，ReLU 之后是 [0, 4]，$$W_2 \cdot [0, 4] = [2 \times 0 + 0 \times 4,\ 0 \times 0 + 1 \times 4] = [0, 4]$$。

**④ 加权求和**：

| token | 计算 | 输出 y |
|---|---|---|
| t0 | 0.75 × [3, 2] + 0.25 × [0, 4] | [2.25, 2.5] |
| t1 | 0.75 × [−2, 4] + 0.25 × [0, 2] | [−1.5, 3.5] |
| t2 | 0.625 × [3, 4] + 0.375 × [4, 3] | [3.375, 3.625] |
| t3 | 0.625 × [1, 1] + 0.375 × [1, 0] | [1, 0.625] |

表：手算例子的加权求和

t0 这一行走过的四步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：token t0 在 MoE 层里走过的四步
flowchart TB
    X["<b>输入</b><br/>• x = (1, 2)<br/>• 路由分数的 exp：6、2、1、1"]
    R["<b>① 路由打分</b><br/>• softmax：0.6、0.2、0.1、0.1"]
    T["<b>② 选专家</b><br/>• top-2：e0、e1<br/>• 归一化权重：0.75、0.25"]
    F0["<b>③ 专家 e0 的 FFN</b><br/>• 输出 (3, 2)"]
    F1["<b>③ 专家 e1 的 FFN</b><br/>• 输出 (0, 4)"]
    Y["<b>④ 加权求和</b><br/>• 0.75 × (3, 2) + 0.25 × (0, 4)<br/>• y = (2.25, 2.5)"]
    X --> R --> T
    T -- "x 送到 e0" --> F0
    T -- "x 送到 e1" --> F1
    F0 -- "权重 0.75" --> Y
    F1 -- "权重 0.25" --> Y
```

4 个 token 各选 2 个专家，一共算 8 次 FFN。如果让每个 token 把 4 个专家都算一遍再把没选中的乘以 0，是 16 次。MoE 层省下的就是这一半：Mixtral 是 8 选 2，只算四分之一；DeepSeek-V3 是 256 选 8，只算三十二分之一。

### 3. 朴素做法为什么慢

照公式直接写，有两种循环顺序，在 GPU 上都慢：

1. **逐 token 循环**：外层 M、内层 top_k，每次是一个向量乘一个矩阵。M × top_k 次小矩阵乘各启动一次 kernel，完全没有批处理；
2. **逐专家循环**：外层 E，每个专家用掩码挑出分给自己的行，做两次矩阵乘，再写回。启动次数随 E 线性增长：每个专家至少要做一次取行、两次矩阵乘、一次激活、一次写回，256 个专家都分到 token 时，一层就是上千次启动；而且每个专家分到几行要等掩码算完才知道，每次矩阵乘的行数都不同，行数少的专家用不满一次启动。

逐专家循环是参考实现的写法，vLLM 的测试就拿它当比较对象（[第九章](#九测试与验收)）。

### 4. fused 的含义

快的做法是把「先 token、后 slot」的那一列（token，专家）对**按专家重新排序**，让同一个专家的行挨在一起：

| 排序后的行 p | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 专家 | e0 | e0 | e0 | e1 | e2 | e2 | e3 | e3 |
| 来自展平下标 r | 0 | 5 | 6 | 1 | 3 | 4 | 2 | 7 |
| token | t0 | t2 | t3 | t0 | t1 | t2 | t1 | t3 |

表：手算例子里 8 个（token，专家）对按专家排序后的顺序

排好之后，每个专家对应连续的一段行：e0 是第 0–2 行，e1 是第 3 行，e2 是第 4–5 行，e3 是第 6–7 行。一个 kernel 就可以把所有专家的矩阵乘做完：它把行切成固定大小的块，每个块里的行属于同一个专家，处理这个块的线程读这个专家的权重。这种「一次启动里做一组形状不同的矩阵乘」叫 grouped GEMM（分组矩阵乘，[GEMM](# "tip: general matrix multiply，通用矩阵乘。") 是矩阵乘 kernel 的通称）。

vLLM 目录名 `fused_moe` 里的 fused 指的就是这件事加上它前后的步骤合在一起。`modular_kernel.py` 开头的注释把专家计算这一段的内容写成：

```text title="vllm/model_executor/layers/fused_moe/modular_kernel.py：文件头注释（v0.35.0，节选）"
# * FusedMoEExpertsModular - an abstract base class for the main fused
#   MoE operation, i.e matmul + act_mul + optionally quant + matmul.
```

即：第一次矩阵乘（乘 $$W_1$$）、激活与门控相乘、需要时把中间结果量化、第二次矩阵乘（乘 $$W_2$$）。块内的矩阵乘怎么写，[《Triton——块级编程与编译器的边界》的「vLLM 的 `fused_moe_kernel`：grouped GEMM」一节](/triton-block-level-programming.html#2-vllm-的-fused_moe_kernelgrouped-gemm)逐行讲过 Triton 版；排序和补齐的 CUDA kernel 在[《量化与融合 kernel——推理系统的其余部分》的「MoE 的 kernel 流水线」一章](/quantization-and-fused-kernels.html#六moe-的-kernel-流水线)。本文不重讲内层循环，讲这一层的其余部分。

## 三、最小实现：朴素版与排序版

这一章用 PyTorch 在 CPU 上写两个版本，验证的是算得对。两个版本共用路由和单个专家的 FFN。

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

### 3. 排序版与三个索引数组

排序版把朴素版循环里的「取行」和「写回」提到循环外面，各做一次：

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

对手算例子，`topk_ids` 展平是 `[0, 1, 3, 2, 2, 0, 0, 3]`，三个数组是：

| 下标 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat_ids[r]`（展平下标 r 的专家） | 0 | 1 | 3 | 2 | 2 | 0 | 0 | 3 |
| `order[p]`（排序后第 p 行来自哪个 r） | 0 | 5 | 6 | 1 | 3 | 4 | 2 | 7 |
| `order[p] // 2`（取哪个 token 的输入） | 0 | 2 | 3 | 0 | 1 | 2 | 1 | 3 |
| `inv[r]`（展平下标 r 排到了第几行） | 0 | 3 | 6 | 4 | 5 | 1 | 2 | 7 |

表：手算例子的 permute 与 unpermute 索引

`offsets = [0, 3, 4, 6, 8]`：e0 占第 0–2 行，e1 占第 3 行，e2 占第 4–5 行，e3 占第 6–7 行。验算 `inv`：展平下标 5（t2 选 e0）在 `order` 里排在第 1 位，所以 `inv[5] = 1`。

整条数据流和每一步的形状：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：排序版一次前向的数据流，括号里是手算例子的形状
flowchart TB
    A["<b>输入</b><br/>• x：(M, K) = (4, 2)<br/>• topk_ids、topk_weights：(M, top_k) = (4, 2)"]
    B["<b>permute</b><br/>• order、inv：长度 M × top_k = 8<br/>• offsets：长度 E + 1 = 5<br/>• x_perm：(8, 2)，同一专家的行相邻"]
    C["<b>分段矩阵乘</b><br/>• 专家 e 处理 x_perm 的第 offsets(e) 到 offsets(e+1) 行<br/>• y_perm：(8, 2)"]
    D["<b>unpermute</b><br/>• 按 inv 取行，回到先 token 后 slot 的顺序<br/>• 看成 (M, top_k, K) = (4, 2, 2)"]
    F["<b>加权求和</b><br/>• 乘 topk_weights，对 slot 求和<br/>• y：(M, K) = (4, 2)"]
    A --> B --> C --> D --> F
```

两个版本放在一起跑，先用手算例子，再用随机输入和带门控的 SiLU：

```python title="最小实现：调用两个版本并比较"
x, router_logits, w1, w2 = toy()            # 第二章的 4 个 token、4 个专家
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

```text title="moe_min.py 的输出（PyTorch 2.2.2，CPU；节选第 1、3 段，第 2 段在下一节）"
== 1. 手算例子 ==
topk_ids     = [[0, 1], [3, 2], [2, 0], [0, 3]]
topk_weights = [[0.75, 0.25], [0.75, 0.25], [0.625, 0.375], [0.625, 0.375]]
order   (排序后第 p 行 ← 展平下标 r) = [0, 5, 6, 1, 3, 4, 2, 7]
offsets (专家 e 的行区间)           = [0, 3, 4, 6, 8]
inv     (展平下标 r → 排序后的行 p) = [0, 3, 6, 4, 5, 1, 2, 7]
朴素版输出 = [[2.250000238418579, 2.5], [-1.5, 3.5], [3.375, 3.625], [1.0, 0.625]]
排序版输出 = [[2.250000238418579, 2.5], [-1.5, 3.5], [3.375, 3.625], [1.0, 0.625]]
最大差     = 0.0
== 3. 随机输入，门控 SiLU ==
每个专家分到的行数 = [16, 16, 13, 21, 12, 20, 16, 14]
最大差             = 0.0
assert_close 通过
```

**说明**：

- 手算例子：两个版本的输出逐位相同（最大差 0.0）。8 个数里 7 个和第二章「加权求和」表里的值逐位相同，t0 的第一个分量是 2.250000238418579，比手算的 2.25 大约多 2.4 × 10⁻⁷；
- 这个差来自路由权重，不来自 FFN。手算把 softmax 当成「整数除以 10」，程序是对 `log(6)`、`log(2)` 等 float32 的数做 softmax，t0 那一行得到 0.60000008、0.20000002，归一化后 `topk_weights[0][0]` 是 0.7500000596（上面的输出把权重四舍五入到 4 位小数，显示成 0.75），另一个是 0.25。0.7500000596 × 3 + 0.25 × 0 就是 2.2500002；这一行的第二个分量 0.7500000596 × 2 + 0.25 × 4 的精确值正好落在 2.5 和下一个 float32 的正中间，按「舍入到偶数」得到 2.5。其余三行的权重恰好是 0.75、0.25、0.625、0.375；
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

对手算例子取块大小 4（四个专家分到 3、1、2、2 行）：

| 块 | `expert_ids` | `sorted_token_ids` 在这个块里的 4 项 | 其中有效的行数 |
|---:|---:|---|---:|
| 0 | 0 | 0、5、6、**8** | 3 |
| 1 | 1 | 1、**8**、**8**、**8** | 1 |
| 2 | 2 | 3、4、**8**、**8** | 2 |
| 3 | 3 | 2、7、**8**、**8** | 2 |

表：手算例子补齐到块大小 4 之后的索引布局（粗体是补位）

```text title="moe_min.py 的输出（PyTorch 2.2.2，CPU；节选第 2 段）"
== 2. 补齐到 BLOCK_SIZE_M = 4 ==
sorted_token_ids       = [0, 5, 6, 8, 1, 8, 8, 8, 3, 4, 8, 8, 2, 7, 8, 8]
expert_ids             = [0, 1, 2, 3]
num_tokens_post_padded = 16
```

**说明**：

- `sorted_token_ids` 长 16，`num_tokens_post_padded` 是 16，`expert_ids` 是 `[0, 1, 2, 3]`；
- 补位填的是 M × top_k = 8。kernel 读到的下标只要不小于有效行数就跳过，这和 `moe_align_block_size` 的文档字符串里的例子一致：12 个（token，专家）对、块大小 4 时，补位填 12；
- 8 行有效数据占了 16 个位置，一半是空的。块越大，每个块里的矩阵乘越划算，补的空位也越多；token 少的时候空位占比高。这就是块大小要随 token 数调整的原因，[第七章](#七每步的决定按-token-数查分块参数)讲 vLLM 每步怎样取这个数；
- 一行也没分到的专家不占块：CUDA 实现里每个专家的行数是 `CEILDIV(expert_count, block_size) * block_size`，0 行向上取整还是 0。

## 四、层的分段结构

### 1. 四段与两种接口

最小实现里，路由、permute、分段矩阵乘、unpermute、加权求和是五个函数。vLLM 把它们归成四段，`modular_kernel.py` 的文件头注释画了出来：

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

### 2. 每个基类管哪一段

| 基类（`modular_kernel.py`） | 管哪一段 | 子类必须实现 | 什么时候被调 |
|---|---|---|---|
| `FusedMoEPrepareAndFinalize` | prepare/finalize 两种接口的公共部分 | `activation_format`<br/>`topk_indices_dtype()`<br/>`max_num_tokens_per_rank()`<br/>`num_dispatchers()`<br/>`output_is_reduced()` | 构造 kernel 时：检查格式，给 batched 的专家类取构造参数；`topk_indices_dtype()` 和 `output_is_reduced()` 每步由 runner 读 |
| `FusedMoEPrepareAndFinalizeModular` | Quantize-Dispatch 与 Combine | `prepare(...)`<br/>`finalize(...)` | 每步各一次，专家计算的前后 |
| `FusedMoEPrepareAndFinalizeMonolithic` | 同上，Monolithic 接口 | `prepare(a1, router_logits, ...)`<br/>`finalize(fused_expert_output)` | 每步各一次 |
| `FusedMoEExperts` | 专家段两种接口的公共部分：能力声明 | `activation_format()`<br/>`_supports_current_device()`<br/>`_supports_no_act_and_mul()`<br/>`_supports_quant_scheme(...)`<br/>`_supports_activation(...)`<br/>`_supports_parallel_config(...)` | 构造时，oracle 逐个候选询问（第六章） |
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

`FusedMoEKernelModularImpl.apply` 把这几步串起来：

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
- [`_finalize`](#mk-finalize)：调 `self.prepare_finalize.finalize(output, fused_out, topk_weights, topk_ids, apply_router_weight_on_input, self.fused_experts.finalize_weight_and_reduce_impl())`。最后一个参数是专家段交给 finalize 的那个加权求和对象。

### 3. 激活格式：哪两段能拼在一起

prepare 的输出要直接喂给专家段，两边对数据的摆法必须一致。这个摆法叫激活格式，`FusedMoEActivationFormat` 有三个值：

| 值 | 形状 | 含义 |
|---|---|---|
| `Standard` | (token 数, K) | 一行一个 token，和输入的摆法相同 |
| `BatchedExperts` | (专家数, 每个专家的最大 token 数, K) | 每个专家一格，格子里是分给它的 token |
| `PaddedStandard` | (行数上限, K) | 和 `Standard` 相同，但行数是上限，尾部或中间有无效行；无效行的 `topk_ids` 全是 −1 |

表：`FusedMoEActivationFormat` 的三个值

手算例子在两种格式下的摆法（`Standard` 就是输入本身，四行 t0–t3）。`BatchedExperts` 是一个 4 × 3 × 2 的张量：

| 专家 | 第 0 行 | 第 1 行 | 第 2 行 | 这个专家的 token 数 |
|---|---|---|---|---:|
| e0 | t0 的 x | t2 的 x | t3 的 x | 3 |
| e1 | t0 的 x | 全 0 | 全 0 | 1 |
| e2 | t1 的 x | t2 的 x | 全 0 | 2 |
| e3 | t1 的 x | t3 的 x | 全 0 | 2 |

表：手算例子在 `BatchedExperts` 格式下的摆法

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

### 4. 加权求和由谁做

加权求和可以放在专家段里（重排回来的时候顺手乘权重、相加），也可以放在 finalize 里（跨卡的 combine kernel 本来就要把几份结果合起来）。两段要商量好，不能都做也不能都不做。办法是专家段通过 `finalize_weight_and_reduce_impl()` 交出一个 `TopKWeightAndReduce` 对象，finalize 拿它来用。`topk_weight_and_reduce.py` 里有四个实现：

| 类 | 专家段的输出 | finalize 做什么 |
|---|---|---|
| `TopKWeightAndReduceNoOP` | (M, K)，已经加权求和 | 什么都不做，必要时拷进 `output` |
| `TopKWeightAndReduceContiguous` | (M, top_k, K)，没乘权重 | 乘权重，调 `ops.moe_sum` 对 top_k 求和 |
| `TopKWeightAndReduceNaiveBatched` | (本卡专家数, 每个专家的最大 token 数, K) | 按 `topk_ids` 找到每个 token 在各专家格子里的行，乘权重后加回 |
| `TopKWeightAndReduceDelegate` | 没乘权重 | 专家段不指定做法，由 prepare/finalize 自己挑一个合适的 |

表：`TopKWeightAndReduce` 的四个实现

`Delegate` 的用法：`BatchedTritonExperts` 返回它，单卡的 `BatchedPrepareAndFinalize.finalize` 看到 `Delegate` 就换成 `TopKWeightAndReduceNaiveBatched`，而 DeepEP 的 finalize 把加权求和交给自己的 combine kernel。

### 5. 路由段：`router/`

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

默认的 `FusedTopKRouter` 调 `fused_topk`，它在 CUDA 上走 `ops.topk_softmax` 或 `ops.topk_sigmoid`（`csrc/moe/topk_softmax_kernels.cu`），一次启动里做完 softmax、取 top-k 和归一化。目录里其余的文件是给特定模型和平台的：`gate_linear.py` 是算路由分数的那个线性层，`bf16x3_router_gemm_sm90.py`、`bf16x3_router_gemm_sm100.py`、`bf16x3_router_gemm_rocm.py` 是它的专用矩阵乘，`dsv4_topk.py` 是一个 Triton 写的 top-k kernel（文件名里的 dsv4 指 DeepSeek V4），`routing_simulator_router.py` 在设了 `VLLM_MOE_ROUTING_SIMULATION_STRATEGY` 时顶替选中的路由器，用来模拟路由结果。

路由段和专家段之间还有一条耦合：`RoutingMethodType`。Modular 的专家实现不关心路由方式；Monolithic 的要自己做路由，所以必须用 `_supports_routing_method` 声明支持哪几种，不支持的在选择时被筛掉。

### 6. runner：把几段串起来

模型代码调用 `FusedMoEFactory(...)`（`layer.py`，v0.35.0 里有 57 个参数），它构造三样东西并返回一个 `MoERunner`：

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

- `moe_forward` 是用 `direct_register_custom_op` 注册的自定义算子（注册一个 PyTorch 算子要交什么，见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)）。它的实现只有一行：按层的名字找到 runner，调 `_forward_impl`。这样做是为了让 `torch.compile` 把整个 MoE 层看成一个不透明的节点；配套的 `_moe_forward_fake` 只按输入形状返回一个空张量，供编译器推导形状；
- runner 还管几件专家 kernel 之外的事：[共享专家](# "tip: 有些模型（DeepSeek 系列）在路由专家之外还有每个 token 都要过的专家，叫 shared experts。它是一个普通的 FFN，输出和路由专家的输出相加。")、latent MoE 的输入输出变换、张量并行时最后的 all-reduce。这些不属于「选哪个专家实现」，本文不展开；
- 跨卡的专家并行怎样和数据并行、张量并行叠加，见[《Multi-GPU：一张卡不够时如何扩展？》的「EP (Expert Parallelism)」一章](/multi-gpu-scaling-strategies.html#五ep-expert-parallelism)。

### 7. `prepare_finalize/` 的 17 个类

`prepare_finalize/` 下 15 个实现文件里有 17 个 prepare/finalize 类。用哪个由部署参数决定，和量化格式无关：`all2all_utils.py` 的 `maybe_make_prepare_finalize` 按 `--all2all-backend` 和并行配置构造其中一个。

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

**说明**：

- 「用 all2all kernel」的条件是 `FusedMoEParallelConfig.use_all2all_kernels`：开了专家并行，并且数据并行、[PCP](# "tip: prefill context parallel，vLLM 的一种并行方式：把 prefill 序列的计算拆给多个 rank。")、序列并行至少有一个大于 1；
- `--all2all-backend` 的默认值是 `auto`，`_resolve_all2all_backend` 把它解析成 `allgather_reducescatter`，只有在判断出部署适合 FlashInfer one-sided 时才换成后者；
- 最后一列是 `output_is_reduced()` 的返回值。它告诉 runner：finalize 出来的结果是不是已经把各卡的份都加好了，runner 据此决定最后还要不要做 all-reduce；
- 各种跨卡通信方式本身的做法，[《MoE 的通信——all-to-all、DeepEP 与 GPU 发起的通信》的「框架里的封装：Megatron 的 token dispatcher 与 vLLM 的 all2all 后端」一章](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#七框架里的封装megatron-的-token-dispatcher-与-vllm-的-all2all-后端)讲过。对本文来说，prepare/finalize 这一段只有两个属性会影响专家实现的选择：激活格式，和专家实现的 `_supports_parallel_config` 是否接受这种通信方式。

### 8. `experts/` 的 44 个文件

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

### 9. 组合数从相乘变成相加

如果不分段，一个「DeepEP low-latency + FP8 + DeepGEMM」的 MoE 层和一个「单卡 + FP8 + DeepGEMM」的 MoE 层是两个不同的整层实现，通信方式数乘以专家 kernel 数都要写一遍。分段之后要写的是：17 个 prepare/finalize 类加上 `experts/` 里的专家类，两边各写各的。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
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

SGLang v0.5.19 也把这一层分成两段，目录是 `python/sglang/srt/layers/moe/` 下的 `token_dispatcher/`（分发与合并）和 `moe_runner/`（各后端的专家计算）。两段之间怎么对上，做法不同：它不让两边各自声明格式，而是按（分发输出格式，runner 后端）成对登记转换函数，例如 `moe_runner/deep_gemm.py` 里有 `@register_pre_permute("standard", "deep_gemm")`、`@register_pre_permute("deepep_ll", "deep_gemm")`、`@register_pre_permute("deepep_normal", "deep_gemm")` 等几个。支持哪些组合，看的是登记了哪些对。

### 10. 动手：把最小实现拆成两段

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

## 五、现有的专家实现

这一章讲六种专家实现各是怎么做的。它们的差别集中在三处：排序的结果以什么形式交给 kernel，权重要不要在加载后换一种摆法，加权求和在哪里做。

### 1. `TritonExperts`：索引交给 kernel，不搬数据

`experts/triton_moe.py` 的 `TritonExperts` 是覆盖面最广的一个：CUDA、ROCm 和 Intel GPU 上都能用，未量化、INT8、FP8 的几种 scale 粒度都支持，所有并行配置都接受。它的 `apply` 分六步：

1. `try_get_optimal_moe_config(...)`：按本步的 token 数取分块参数（第七章）；
2. `_prepare_expert_assignment(...)`：调 `moe_align_block_size`，得到第三章第 4 节的 `sorted_token_ids`、`expert_ids`、`num_tokens_post_padded`；
3. 第一次 `invoke_fused_moe_triton_kernel`：乘 `w1`，结果写进 (M, top_k, 2N) 的中间缓冲；
4. 激活：`silu(gate) * up`，量化模型在这里顺便把结果量化；
5. 第二次 `invoke_fused_moe_triton_kernel`：乘 `w2`，同时在 kernel 里乘上路由权重，结果写进 (M, top_k, K)；
6. `ops.moe_sum`：对 top_k 求和，写进 `output`。

第 2 步只产出索引，输入的行没有被搬动。kernel 自己按索引取输入、按索引写输出：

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
- [输出的地址](#tk-c)默认用展平下标 `offs_token`：结果直接写到「先 token、后 slot」的位置，所以不需要单独的 unpermute；
- 权重不需要换摆法：未量化时 `convert_to_unquantized_kernel_format` 对 Triton 后端只做 `.contiguous()`；
- 加权求和在自己这一段做完，`finalize_weight_and_reduce_impl()` 返回 `TopKWeightAndReduceNoOP`；
- 它声明的格式是 `PaddedStandard`，所以单卡（`Standard`）和 DeepEP v2 都能配。

内层的乘加循环、`GROUP_SIZE_M` 怎样让相邻的块复用缓存里的权重，见[《Triton——块级编程与编译器的边界》的「vLLM 的 `fused_moe_kernel`：grouped GEMM」一节](/triton-block-level-programming.html#2-vllm-的-fused_moe_kernelgrouped-gemm)。

### 2. `DeepGemmExperts`：把输入搬成连续的段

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

FP8 的 DeepGEMM 后端实际登记的类不是它，而是 `TritonOrDeepGemmExperts`：一个同时持有 `DeepGemmExperts` 和 `TritonExperts` 的包装，每步按形状挑一个（第七章第 5 节）。

### 3. `CutlassExpertsFp8`：vLLM 自己的 CUTLASS 分组矩阵乘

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

CUTLASS 的 GEMM 是怎样由模板拼出来的，见[《Tensor Core、CUTLASS 与 CuTe》](/tensor-cores-cutlass-and-cute.html)。

### 4. FlashInfer TRT-LLM：路由也在 kernel 里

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

### 5. `MarlinExperts`：只量化权重

`experts/marlin_moe.py` 的 `MarlinExperts` 用 Marlin 的 MoE 版 kernel（`csrc/moe/marlin_moe_wna16/`，入口 `ops.moe_wna16_marlin_gemm`）。Marlin 是做「权重低比特、激活 16 bit」矩阵乘的 kernel，权重解包和矩阵乘在同一个 kernel 里；它在线性层上的做法是《低比特线性层》的内容，kernel 内层见[《量化与融合 kernel——推理系统的其余部分》的「Weight-only 量化 GEMM（W4A16）」一章](/quantization-and-fused-kernels.html#三weight-only-量化-gemmw4a16)。

**说明**：

- **排序**：和 Triton 版一样用 `moe_align_block_size`，只交索引不搬数据。块大小不查表，由一个循环定：在 8、16、32、48、64 里取第一个使「平均每个专家的行数 ÷ 块大小」小于 0.9 的；
- **量化格式**：`_supports_quant_scheme` 要求激活的量化键是 `None`，权重键在 11 个里：INT4、INT8、FP8 的三种粒度、MXFP4、MXFP8、NVFP4 等。`executed_activation_key` 返回 `None`，意思是不管 checkpoint 要求激活怎么量化，它实际跑的都是不量化的激活。一个 W8A8 的 FP8 模型交给它，会被当成 W8A16 跑；这种替换默认只打一条警告，设了 `VLLM_STRICT_QUANT_SCHEME=1` 时变成拒绝；
- **权重布局**：加载后必须重排。INT4、INT8 权重的路径在 `oracle/int_wna16.py` 的 `_process_weights_marlin`：调 `ops.gptq_marlin_moe_repack` 重排权重，再用 `marlin_moe_permute_scales` 重排 scale；
- **平台**：CUDA，compute capability 7.5 以上；
- **输入格式**：`Standard`；batched 版是 `BatchedMarlinExperts`。

### 6. batched 格式的实现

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

### 7. AITER、CPU 与其他

- **AITER（ROCm）**：`experts/rocm_aiter_moe.py` 的 `AiterExperts` 及其按格式分的子类（`AiterUnquantizedExperts`、`AiterFp8BlockExperts`、`AiterFp8TensorExperts`、`AiterFp8ChannelExperts`、`AiterMxfp4Experts`、`AiterInt4Experts`）调 AMD 的 AITER 库。输入量化和矩阵乘在库的一个融合 kernel 里做，所以 `expects_unquantized_inputs` 为真（和 MoRI 通信库配对时除外：那时量化在分发时做，以减少传输量）。它读的专家映射表是 0/1 掩码而不是局部编号，类上有 `consumes_expert_mask = True` 这个标记；
- **CPU**：`experts/cpu_moe.py` 的 `CPUUnquantizedExperts` 是可移植的向量化分组矩阵乘，x86、Arm、Power 各有一个子类；oracle 的顺序是先问体系结构专用的三个，最后是可移植版。同一个文件里还有 FP8、MXFP4、INT4、INT8 的 CPU 专家类；
- **FlashInfer 的其他几种**：`FlashInferExperts`（`flashinfer_cutlass_moe.py`）用 FlashInfer 里的 CUTLASS 分组矩阵乘；`flashinfer_cutedsl*.py` 用它的 CuTe DSL kernel；`FlashInferMoeEpExperts` 把跨卡分发、矩阵乘、合并做进一个 kernel，配 `PassThroughPrepareAndFinalize`；
- **Humming**：`experts/fused_humming_moe.py` 有三个类，对应库里的两种分组矩阵乘和 batched 格式：`HummingIndexedExperts`（`GemmType.INDEXED`）、`HummingGroupedExperts`（`GemmType.GROUPED_CONTIGUOUS`）、`BatchedHummingGroupedExperts`（声明 `BatchedExperts`）。

### 8. 对照表

| 专家类 | 接口 | 声明的激活格式 | 排序结果怎样交给 kernel | 加载后权重的处理 | 加权求和 | kernel 位置 |
|---|---|---|---|---|---|---|
| `TritonExperts` | Modular | PaddedStandard | 只交索引，kernel 按索引取行 | 不变 | 自己做（NoOP） | `fused_moe.py`（Triton） |
| `DeepGemmExperts` | Modular | PaddedStandard | 拷成按专家连续、对齐的缓冲 | `prepare_fp8_weights` | 自己做（NoOP） | 外部库 `deep_gemm` |
| `CutlassExpertsFp8` | Modular | Standard | 拷成按专家连续的缓冲，另给每个专家的问题尺寸 | 不变 | 自己做（NoOP），在 `moe_unpermute` 里 | `csrc/quantization/w8a8/cutlass/moe/` |
| `TrtLlmBf16ExpertsMonolithic` | Monolithic | Standard | kernel 内部完成，连路由一起 | 中间维补到 128 的倍数，转成块布局 | kernel 内部 | 外部库 `flashinfer` |
| `MarlinExperts` | Modular | Standard | 只交索引 | `gptq_marlin_moe_repack` 重排 | 自己做（NoOP） | `csrc/moe/marlin_moe_wna16/` |
| `BatchedTritonExperts` | Modular | BatchedExperts | 不需要：输入已按专家分格 | 不变 | 交给 finalize（Delegate） | `fused_batched_moe.py`（Triton） |

表：六个专家实现的对照

「只交索引」和「拷成连续缓冲」是两种取舍：前者省一次整块拷贝，kernel 里每次取输入多一次间接寻址，输入行在显存里不连续；后者多一次拷贝和一次还原，矩阵乘读到的是连续的行。外部库的接口是定死的，包它的专家类没有选择；vLLM 自己的 Triton kernel 选了前者。

## 六、构造时的决定：选专家实现

### 1. 选择发生在哪里

一个 MoE 层的 `RoutedExperts` 构造时要拿到一个 `quant_method`：模型没量化时是 `UnquantizedFusedMoEMethod`，量化模型由量化配置给出（FP8 checkpoint 是 `Fp8MoEMethod`，以此类推）。选择专家实现的调用就在这个对象的 `__init__` 里：

```python title="vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py：UnquantizedFusedMoEMethod.__init__（v0.35.0，节选）"
def __init__(self, moe: FusedMoEConfig):
    super().__init__(moe)
    self.unquantized_backend, self.experts_cls = select_unquantized_moe_backend(
        moe_config=self.moe,
    )
```

这时权重还没加载，选出来的只是一个类。整个过程分三个时间点：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：选专家实现、转换权重、拼装 kernel 三个时间点
flowchart TB
    subgraph T1["构造模型时"]
        direction TB
        A["<b>quant_method.__init__</b><br/>• 调 select_*_moe_backend，传入层配置和两个量化键<br/>• 得到 (后端枚举值, 专家类)"]
        B["<b>maybe_roundup_sizes</b><br/>• 按选中的后端把隐藏维、中间维向上取整<br/>• create_weights 按取整后的尺寸分配参数"]
        A --> B
    end
    subgraph T2["权重加载之后"]
        direction TB
        C["<b>convert_to_*_kernel_format</b><br/>• 把权重换成选中的后端要的摆法"]
        D["<b>make_moe_kernel</b><br/>• maybe_make_prepare_finalize 构造 prepare/finalize<br/>• 检查激活格式，构造专家对象<br/>• 拼成 FusedMoEKernel"]
        E["<b>experts.process_weights_after_loading(layer)</b><br/>• 专家对象自己需要层上数据的收尾工作"]
        C --> D --> E
    end
    subgraph T3["每一步"]
        direction TB
        F["<b>moe_kernel.apply</b><br/>• prepare、专家计算、finalize"]
    end
    B -- "加载 checkpoint" --> C
    E --> F
```

`fused_moe/oracle/` 下每种量化格式一个文件，各有一个 `select_*_moe_backend` 函数：

| 文件 | 管哪种格式 | 后端枚举 | 选择函数 |
|---|---|---|---|
| `unquantized.py` | 不量化（bf16、fp16） | `UnquantizedMoeBackend` | `select_unquantized_moe_backend` |
| `fp8.py` | FP8 权重（激活 FP8 或 16 bit） | `Fp8MoeBackend` | `select_fp8_moe_backend` |
| `mxfp8.py` | MXFP8 | 复用 `Fp8MoeBackend` | `select_mxfp8_moe_backend` |
| `int8.py` | INT8 权重 + INT8 激活 | `Int8MoeBackend` | `select_int8_moe_backend` |
| `int_wna16.py` | INT4 或 INT8 权重 + 16 bit 激活（GPTQ、AWQ 等） | `WNA16MoEBackend` | `select_wna16_moe_backend` |
| `nvfp4.py` | NVFP4 | `NvFp4MoeBackend` | `select_nvfp4_moe_backend` |
| `mxfp4.py` | MXFP4（gpt-oss、DeepSeek V4 等） | `Mxfp4MoeBackend` | `select_mxfp4_moe_backend` |
| `w4a8.py` | INT4 权重 + FP8 激活 | `W4A8MoeBackend` | `select_w4a8_moe_backend` |
| `w4a8_int8.py` | INT4 权重 + INT8 激活 | `W4A8Int8MoeBackend` | `select_w4a8_int8_moe_backend` |

表：`fused_moe/oracle/` 下按量化格式分的九个文件

按格式分文件的原因和低比特线性层一样：量化格式决定权重在显存里是什么样子，支持不同格式的 kernel 是完全不同的几批，候选表没有交集。

### 2. oracle 基类

`oracle/base.py` 的 `MoEKernelOracle` 是公共基类，九个文件里有八个各定义了一个子类（`w4a8.py` 还没有，它直接调专家类的 `is_supported_config`）。基类的文档字符串说明了现状：各 oracle 目前只需要提供 `name` 和 `backend_to_kernel_cls`，其余方法是迁移的目标，「仍按模块各自实现，所以只声明、不强制」。基类声明的 `select_backend` 默认抛 `NotImplementedError`，实际的选择流程写在各文件的模块级函数 `select_*_moe_backend` 里，基类提供的是它们共用的三个零件：

**1、`try_backend`：问一个后端的各个专家类，返回第一个答应的。**

```python title="vllm/model_executor/layers/fused_moe/oracle/base.py：MoEKernelOracle.try_backend（v0.35.0，节选）"
rejected: list[Rejection] = []
act_quant_key = (
    self.activation_key if activation_key is _UNSET else activation_key
)
if kernel_classes is None:
    kernel_classes = self.backend_to_kernel_cls(backend)
# !ref tb-loop +13
for kernel_cls in kernel_classes:
    supported, reason = kernel_cls.is_supported_config(
        kernel_cls,
        self.moe_config,
        self.weight_key,
        act_quant_key,
        self.moe_config.activation_format,
    )
    if supported:
        return kernel_cls, rejected
    logger.debug_once(
        self.make_log_unsupported(backend, reason, backend_name=backend_name)
    )
    rejected.append((kernel_cls, reason))
return None, rejected
```

**说明**：

- 一个后端枚举值可以对应几个专家类，`backend_to_kernel_cls` 按优先顺序返回它们。例如 FlashInfer TRT-LLM 后端是 `[Monolithic 版, Modular 版]`，Humming 后端是 `[BatchedHummingGroupedExperts, HummingGroupedExperts, HummingIndexedExperts]`；
- [循环](#tb-loop)对每个类调 `is_supported_config`，传进去的是这一层的 `FusedMoEConfig`、权重和激活的量化键、以及这一层的激活格式；
- `Rejection` 是一个类型别名：`tuple[type[mk.FusedMoEExperts], str | None]`，即（被拒的专家类，理由）。返回值的第二项是在赢家之前被拒的全部记录，一类一条；
- 被拒只记一条 debug 日志，要不要因此报错由调用方决定。

**2、`return_or_raise`：同样的询问，没有类答应时抛 `ValueError`。** 部署者手动指定后端时用它。错误消息由 `make_log_unsupported` 拼出，带最后一条拒绝理由：

```python title="vllm/model_executor/layers/fused_moe/oracle/base.py：MoEKernelOracle.make_log_unsupported（v0.35.0，节选）"
since = f" since {reason}" if reason else ""
lora = "LoRA " if is_lora else ""
name = backend.value if backend_name is None else backend_name
return (
    f"{self.name} MoE {lora}backend '{name}' does not support the "
    f"deployment configuration{since}."
)
```

**3、`make_moe_kernel`：选定专家类之后拼装。** 这是 `base.py` 里的一个模块级函数：调 `maybe_make_prepare_finalize(...)` 构造 prepare/finalize，检查 `experts_cls.activation_format().is_superset(prepare_finalize.activation_format)`，格式是 batched 时取 `max_num_tokens_per_rank()` 和 `num_dispatchers()`，构造专家对象，返回 `mk.FusedMoEKernel(prepare_finalize, experts)`。

### 3. `is_supported_config` 的检查顺序

每个专家类回答「这个部署我能不能做」的方法是基类 `FusedMoEExperts.is_supported_config`。它按固定的顺序做 14 项检查，第一项不满足就返回 `(False, 理由)`：

| 顺序 | 检查的内容 | 专家类用哪个方法声明 | 理由（前缀都是 `kernel does not support`） |
|---:|---|---|---|
| 1 | 当前平台和 GPU 型号 | `_supports_current_device()` | `current device …` |
| 2 | 模型的激活不带门控时，kernel 能不能做 | `_supports_no_act_and_mul()` | `no act_and_mul MLP layer` |
| 3 | 激活函数 | `_supports_activation(activation)` | `… activation` |
| 4 | 量化格式 | `_supports_quant_scheme(weight_key, executed_key)` | `quantization scheme …` |
| 5 | 并行配置与跨卡通信方式 | `_supports_parallel_config(moe_parallel_config)` | `parallel config …` |
| 6 | 层有哈希路由表，而 Monolithic kernel 不会做 | `_supports_hash_routing()` | `hash routing` |
| 7 | 层要求在路由之后调整路由结果，而 kernel 是 Monolithic 的 | `is_monolithic()` | `routes adjusted after routing` |
| 8 | 路由方式 | `_supports_routing_method(...)` | `routing method …` |
| 9 | 路由分数的数据类型 | `_supports_router_logits_dtype(...)` | `router logits dtype …` |
| 10 | 隐藏维度 | `_supports_shape(hidden_dim)` | `… hidden dim is not supported` |
| 11 | 激活格式 | `activation_format().is_superset(...)` | `… activation format` |
| 12 | 开了 `VLLM_BATCH_INVARIANT` 时，kernel 的输出是否与 batch 里 token 的顺序无关 | `_supports_batch_invariance()` | `batch invariance` |
| 13 | 层启用了 LoRA | `supports_lora()` | `LoRA` |
| 14 | kernel 实际执行的激活量化和 checkpoint 要求的不一致 | `executed_activation_key(...)` | 由 `check_activation_quant_fallback` 给出 |

表：`FusedMoEExperts.is_supported_config` 的 14 项检查

**说明**：

- 第 1–5 项对应的五个方法在基类里是抽象的，每个专家类必须写。其余的有默认值：第 8、9、10 项默认答应，第 6、12、13 项默认不支持；
- 量化格式用 `QuantKey` 表示（`quantization/utils/quant_utils.py`）：数据类型加上 scale 的描述（scale 的类型、是静态存在 checkpoint 里还是运行时动态算、按什么粒度分组）。`kFp8Static128BlockSym` 读作「FP8、静态 scale、128 × 128 一块、对称量化」。权重一个键，激活一个键，未量化是 `None`；
- 第 4 项传给专家类的激活键是 `executed_key`，即这个 kernel 实际会执行的激活量化。多数类原样返回 checkpoint 要求的键；只量化权重的 kernel（Marlin）返回 `None`。第 14 项再比较两者：不一致时默认只警告，`VLLM_STRICT_QUANT_SCHEME=1` 时拒绝；
- 专家类可以重写 `is_supported_config` 加自己的检查，先调基类的再补：`TritonExperts` 加了「专家数向上取整到 32 的倍数之后要小于 1024」（`moe_align_block_size` 的限制），TRT-LLM 的类加了「专家数不超过 2048」。

### 4. 各格式的候选顺序

自动选择（`--moe-backend auto`，默认值）时，各 oracle 先排出一个有序的候选表，再从前往后 `try_backend`，第一个有专家类答应的后端胜出。候选表的排法各文件不同：

| 格式 | 候选顺序（自动选择时） | 按平台和配置的调整 |
|---|---|---|
| 不量化 | CUDA：FlashInfer TRT-LLM → FlashInfer CUTLASS → Triton → Batched Triton<br/>ROCm：AITER → Triton → Batched Triton<br/>Intel GPU：XPU → Triton<br/>CPU：只有 CPU | Hopper（9.x）：FlashInfer CuTe DSL 插到最前，TRT-LLM 和 FlashInfer CUTLASS 挪到最后<br/>`dp_size` 大于 1：FlashInfer CUTLASS 挪到最后<br/>激活是 SWIGLUOAI：两个 FlashInfer 后端挪到最后<br/>Intel GPU 且格式是 batched：Batched Triton → XPU |
| FP8 | AITER → FlashInfer TRT-LLM → FlashInfer CUTLASS → DeepGEMM → vLLM CUTLASS → Triton → Marlin → Humming → Batched DeepGEMM → Batched vLLM CUTLASS → Batched Triton → XPU → CPU W8A8 → CPU → HPC | Hopper（9.0）且是按 128 分块的 FP8：专家并行时 FlashInfer CUTLASS 提到最前，否则 Triton 提到最前<br/>Blackwell（10.x）+ DeepEP v2 + 按 128 分块的 FP8：TRT-LLM 提到最前<br/>Intel GPU：XPU 提到最前<br/>CPU：CPU W8A8、CPU 提到最前<br/>调用方没传 `allow_vllm_cutlass` 时去掉两个 vLLM CUTLASS |
| MXFP8 | FlashInfer TRT-LLM → DeepGEMM → FlashInfer CuTe DSL（batched）→ Marlin → XPU → AITER（FlyDSL）→ AITER（Triton）→ Humming → Triton（原生 MXFP8）→ 模拟实现 | 无 |
| INT8（W8A8） | Triton → Humming → CPU | 无 |
| INT4 / INT8 权重 + 16 bit 激活 | GPU：RDNA3 INT4-INT8 → RDNA3 →（ROCm 上）AITER → FlashInfer TRT-LLM → Marlin → Batched Marlin → Triton → Humming → 模拟实现<br/>CPU：Zen CPU → CPU<br/>Intel GPU：只有 XPU | 无 |
| NVFP4 | FlashInfer TRT-LLM → FlashInfer CuTe DSL → 它的 batched 版 → FlashInfer CUTLASS → vLLM CUTLASS → Marlin → Humming → 模拟实现 | 模型设了 `swiglu_limit` 时只留实现了截断的后端 |
| MXFP4 | TRT-LLM（激活 bf16）→ TRT-LLM（激活 MXFP8）→ AITER 的四种 → Triton → FlashInfer CUTLASS 的两种 → vLLM CUTLASS → Marlin → Batched Marlin → Humming → XPU → CPU → 模拟实现 | compute capability 11.x、12.x：Triton 挪到 Batched Marlin 之后 |
| INT4 权重 + FP8 激活 | vLLM CUTLASS → Humming | 无 |
| INT4 权重 + INT8 激活 | 只有 CPU INT4 | 非 CPU 平台抛 `NotImplementedError` |

表：各量化格式自动选择时的候选顺序（vLLM v0.35.0）

**说明**：

- 候选表里的后端不都适用于当前机器。FP8 的表在 CUDA 上也以 AITER 开头，它在 `is_supported_config` 的第 1 项（平台）就被拒，然后轮到下一个。平台的筛选一部分写在排表的函数里，一部分留给各专家类的 `_supports_current_device`；
- 带 Humming 的几张表都经过 `prioritize_humming`：在偏好 Humming 的 GPU 型号上把它挪到紧挨 Marlin 的前面；
- MXFP4 那一行是 `select_mxfp4_moe_backend` 用的表，选之前还要按 checkpoint 要求的激活量化过滤一遍；DeepSeek V4 走另一个函数 `select_deepseek_v4_mxfp4_moe_backend`；
- 这些顺序里有源码注释给出理由的：Hopper 上不量化时「其余两个 FlashInfer 的未量化 MoE kernel 比 Triton 慢」；Blackwell + DeepEP v2 时 TRT-LLM 提前，因为 DeepEP v2 按最坏情况分配、带无效行，而 TRT-LLM 的 kernel 按 tile 跳过无效行，其他后端会把所有行都算一遍。

用 Hopper 上的两个部署走一遍 FP8 的流程。模型是按 128 × 128 分块的 FP8（权重键 `kFp8Static128BlockSym`，激活键 `kFp8Dynamic128Sym`），256 个专家，门控 SiLU：

**情形一：H100 单卡，`--moe-backend auto`。** `_get_priority_backends` 走到「Hopper + 分块 FP8」的分支，没开专家并行，Triton 被提到最前。`try_backend(TRITON)` 问 `TritonExperts`：平台是 CUDA，通过；激活带门控，通过；量化键这一对在它的列表里（CUDA 平台对 FP8 的要求是 compute capability 8.9 以上），通过；并行配置全部接受；激活格式方面，这一层是 `Standard`，它声明 `PaddedStandard`，包含；它自己加的检查，256 向上取整到 32 的倍数还是 256，小于 1024，通过。第一个候选就选中，后面的不再问。

**情形二：同样的模型，开了专家并行和数据并行，`--all2all-backend deepep_low_latency`。** 这一层的激活格式变成 `BatchedExperts`；专家并行时 FlashInfer CUTLASS 被提到最前。候选里声明 `Standard` 或 `PaddedStandard` 的专家类（`FlashInferExperts`、`TritonOrDeepGemmExperts`、`TritonExperts`、`MarlinExperts` 等）即使前面的检查都过了，也过不了第 11 项，因为 `BatchedExperts` 只和自己兼容。能答应的只剩声明 `BatchedExperts` 的：Humming 后端里的 `BatchedHummingGroupedExperts`、Batched DeepGEMM、Batched Triton。它们之间谁胜出，看表里的先后和各自的平台、量化格式检查；`BatchedTritonExperts` 在 CUDA 上支持这一对量化键，排在最后兜底。

### 5. 跨卡通信方式怎样筛掉候选

情形二说明了跨卡通信方式对专家实现的限制走的是两条路：

| 通信方式（`--all2all-backend`） | 这一层的激活格式 | 还能选的专家类 |
|---|---|---|
| 不用 all2all kernel<br/>`allgather_reducescatter`<br/>`deepep_high_throughput`<br/>FlashInfer NVLink 两种<br/>`moonep`、`mori` | Standard | 声明 `Standard` 或 `PaddedStandard` 的，再扣掉 `_supports_parallel_config` 不接受这种通信方式的 |
| `deepep_v2` | PaddedStandard | 只有声明 `PaddedStandard` 的：`TritonExperts`、`DeepGemmExperts`、TRT-LLM 的 Modular 版、Humming 的两个 |
| `deepep_low_latency`<br/>`nixl_ep`<br/>`mooncake_ep`<br/>`alltoall_batched` | BatchedExperts | 只有声明 `BatchedExperts` 的：各家的 batched 版 |

表：跨卡通信方式对可选专家实现的限制

`_supports_parallel_config` 是第二道筛子，各类写的条件不同。几个例子：`CutlassExpertsFp8` 不接受 DeepEP high-throughput 和两种 FlashInfer NVLink（源码注释写的是它们分发之后的布局和 Standard 格式的分组矩阵乘不兼容）；`MarlinExperts` 只不接受 FlashInfer NVLink two-sided；`AiterExperts` 不接受两种 FlashInfer NVLink；`TritonExperts` 和 `DeepGemmExperts` 全部接受。

### 6. 手动指定：`--moe-backend`

`vllm/config/kernel.py` 的 `KernelConfig.moe_backend` 对应命令行的 `--moe-backend`。它的类型是 `MoEBackend = InTreeMoEBackend | str`：`InTreeMoEBackend` 是一个有 26 个值的 `Literal`（`auto`、`triton`、`batched_triton`、`deep_gemm`、`cutlass`、`flashinfer_trtllm`、`flashinfer_cutlass`、`flashinfer_cutedsl`、`marlin`、`humming`、`aiter`、`emulation` 等），另外接受硬件插件登记的名字。传进来的名字先转成小写、把 `-` 换成 `_`，再由 `validate_moe_backend` 检查：既不在这 26 个里，也不在当前平台的 `get_moe_backends()` 里，就抛 `ValueError`。

这个名字是跨量化格式通用的，每个 oracle 要把它翻译成自己的枚举值。翻译不了就报错：

```python title="vllm/model_executor/layers/fused_moe/oracle/unquantized.py：map_unquantized_backend（v0.35.0）"
def map_unquantized_backend(runner_backend: MoEBackend) -> UnquantizedMoeBackend:
    """Map user's MoEBackend to UnquantizedMoeBackend."""
    mapping = {
        "triton": UnquantizedMoeBackend.TRITON,
        "batched_triton": UnquantizedMoeBackend.BATCHED_TRITON,
        "flashinfer_trtllm": UnquantizedMoeBackend.FLASHINFER_TRTLLM,
        "flashinfer_cutlass": UnquantizedMoeBackend.FLASHINFER_CUTLASS,
        "flashinfer_cutedsl": UnquantizedMoeBackend.FLASHINFER_CUTEDSL,
        "aiter": UnquantizedMoeBackend.AITER,
    }
    if backend := mapping.get(runner_backend):
        return backend
    raise ValueError(
        f"moe_backend='{runner_backend}' is not supported for unquantized MoE. "
        f"Expected one of {list(mapping.keys())}."
    )
```

**说明**：

- 对一个 bf16 模型写 `--moe-backend deep_gemm`，走到这里抛 `ValueError`：DeepGEMM 只做 FP8，未量化的映射表里没有它；
- 有一组例外。`select_unquantized_moe_backend` 在翻译之前先判断：名字是 `humming`、`marlin`、`rdna3`、`rdna3_int4_int8` 这四个只做量化的后端之一时，不报错，按 `auto` 处理。源码注释给的理由是量化模型里也会有没量化的 MoE 层（被排除在量化之外的层，或者量化模型的未量化 MTP 草稿头），不应该因为它们让整个模型起不来；
- 激活格式是 batched 时，名字会被换成对应的 batched 版：未量化的 `triton` 换成 `BATCHED_TRITON`，FP8 的 `deep_gemm`、`triton`、`cutlass` 分别换成各自的 batched 版；
- 翻译成功后调 `return_or_raise`。指定的后端不支持当前部署时直接报错，不退回自动选择。

还有两组环境变量在自动选择里起作用，都写在 `select_fp8_moe_backend` 里：`VLLM_USE_DEEP_GEMM`、`VLLM_MOE_USE_DEEP_GEMM` 两个里有一个被显式设置时，两个都为真就直接选 DeepGEMM，有一个为假就把 DeepGEMM 从候选里去掉；`VLLM_ROCM_USE_AITER`、`VLLM_ROCM_USE_AITER_MOE` 对 AITER 起类似的作用。

### 7. 选不到时

自动选择把候选表走完都没有后端答应时，各 oracle 的行为不完全一样：

| oracle | 选不到时 |
|---|---|
| 不量化 | `NotImplementedError("No Unquantized MoE backend supports the deployment configuration.")` |
| FP8 | CUDA、ROCm 上抛 `NotImplementedError`；其他平台返回 `(Fp8MoeBackend.NONE, None)`，留给硬件插件处理 |
| INT8 | `NotImplementedError`，消息里带权重键和激活键，并提示设 `VLLM_LOGGING_LEVEL=DEBUG` 看每个后端的理由 |
| MXFP4 | `NotImplementedError`，消息里列出全部候选和每条拒绝理由 |
| INT4 权重 + FP8 激活 | `NotImplementedError`，消息里是每个专家类的拒绝理由 |
| MXFP8 | `ValueError("No MXFP8 MoE backends available.")` |
| NVFP4 | `NotImplementedError`，不带各候选的理由 |
| INT4 / INT8 权重 + 16 bit 激活 | `NotImplementedError`，消息里带权重键和激活键，不带各候选的理由 |

表：各 oracle 自动选择失败时的行为

**说明**：

- 候选表走完没有后端答应，结果就是报错。表尾的模拟实现也只是一个候选，要自己通过 `is_supported_config`；
- 多数 oracle 的错误消息不带拒绝理由，理由在 debug 日志里：`try_backend` 每拒绝一个类就 `logger.debug_once` 一条。排查「为什么没选中某个后端」的第一步是把日志级别调到 DEBUG 重新启动；
- 手动指定时的 `ValueError` 带最后一个被问的专家类的理由。一个后端对应几个专家类时，前面几个类的理由同样只在 debug 日志里。

选择机制的几种设计（有序表首个命中、全部求值取最高、静默回退与报错）之间的比较，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 8. 选中之后：权重转换

专家类选定以后，权重才加载；加载完再按选中的后端转换。未量化的转换函数是 `convert_to_unquantized_kernel_format`：

| 选中的后端 | 对 `w13_weight`、`w2_weight` 做什么 |
|---|---|
| Triton | `.contiguous()`，摆法不变 |
| FlashInfer CUTLASS | 带门控时把 `w13` 的前后两半对调：kernel 要的顺序是 up 在前、gate 在后 |
| FlashInfer CuTe DSL（Hopper） | 把 gate、up 按 32 行一组交错排列，让 kernel 收尾阶段的每个线程同时拿到一对（up，gate） |
| FlashInfer TRT-LLM | 中间维补零到 128 的倍数，转成块布局 |
| AITER | 调 `rocm_aiter_ops.shuffle_weights` 重排，并在张量上打 `is_shuffled` 标记 |
| MoonEP | 把权重拆成 gate、up、down 三个按全局专家编号寻址的张量 |

表：未量化时各后端对专家权重的转换

转换之后，层上的参数就只有选中的那个 kernel 能读。这是「专家实现在构造时定、之后不能换」的原因，和低比特线性层选中 kernel 之后重排权重是同一件事。FP8 的转换多一层间接：`convert_to_fp8_moe_kernel_format` 去专家类上找静态方法 `prepare_fp8_weights`，有就调它，没有就原样使用。把转换写在专家类上而不是 oracle 的分支里，好处是树外的专家类也能带自己的权重布局。

尺寸的取整发生得更早。`UnquantizedFusedMoEMethod.maybe_roundup_sizes` 在分配参数之前调 `unquantized_round_up_hidden_size_and_intermediate_size`：TRT-LLM 把中间维取整到 128 的倍数，FlashInfer CuTe DSL 取整到 32，AITER 取整到 64 或 128。跨卡通信库也可能要求隐藏维取整（`maybe_roundup_layer_hidden_size`）。所以后端必须在 `create_weights` 之前选好。

## 七、每步的决定：按 token 数查分块参数

### 1. 取配置的入口

专家实现在构造时定了，但 Triton 的 `fused_moe_kernel` 还有一组编译期常量没定：行、列、内维三个方向的块大小，相邻的行块几个一组，每个 block 用多少 warp，软件流水线几级。它们的最优值和本步有多少 token 有关（第三章第 4 节：块大了补位多，块小了每块的矩阵乘不划算），而 token 数每步才知道。`TritonExperts.apply` 每次被调，第一件事是取这组参数：

```python title="vllm/model_executor/layers/fused_moe/experts/triton_moe.py：TritonExperts.apply 取配置（v0.35.0，节选）"
E, num_tokens, N, K, top_k_num = self.moe_problem_size(
    hidden_states, w1, w2, topk_ids
)

if global_num_experts == -1:
    global_num_experts = E

config = try_get_optimal_moe_config(
    w1.size(),
    w2.size(),
    top_k_num,
    self.quant_config.config_name(hidden_states.dtype),
    num_tokens,
    block_shape=self.block_shape,
)
```

`num_tokens` 就是 M。返回的 `config` 是一个字典，其中的 `BLOCK_SIZE_M` 交给 `moe_align_block_size` 做补齐，整个字典作为编译期常量传给 Triton kernel。

### 2. 查找顺序

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：try_get_optimal_moe_config 与 _get_configured_moe_config（v0.35.0，节选）"
def _get_configured_moe_config(
    w2_shape: tuple[int, ...],
    dtype: str | None,
    M: int,
    block_shape: list[int] | None = None,
) -> dict[str, int] | None:
    """Config from an override or a tuned file, or None if neither applies."""
    from vllm.model_executor.layers.fused_moe import get_config

    # !ref cfg-override +2
    override_config = get_config()
    if override_config:
        return override_config

    E, N = _moe_config_shape(w2_shape, dtype)
    block_n = block_shape[0] if block_shape else 0
    block_k = block_shape[1] if block_shape else 0
    # !ref cfg-file
    configs = get_moe_configs(E, N, dtype, block_n, block_k)
    if configs:
        # Pick the config tuned for the closest batch size
        # !ref cfg-closest
        return configs[min(configs.keys(), key=lambda x: abs(x - M))]
    return None


def try_get_optimal_moe_config(
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
    block_shape: list[int] | None = None,
) -> dict[str, int]:
    config = _get_configured_moe_config(w2_shape, dtype, M, block_shape)
    if config is None:
        E, N = _moe_config_shape(w2_shape, dtype)
        # !ref cfg-default
        config = get_default_config(M, E, N, w1_shape[2], top_k, dtype, block_shape)
    return config
```

**说明**：

- [覆盖值](#cfg-override)：`fused_moe/__init__.py` 里有一个上下文管理器 `override_config`，进入时把一份配置存进模块级变量。调优脚本用它强制每个候选配置，平时是空的；
- [读文件](#cfg-file)：`get_moe_configs` 按 (E, N, 量化方式, 块形状) 和 GPU 型号拼出文件名，先找环境变量 `VLLM_TUNED_CONFIG_FOLDER` 指的目录，再找 `fused_moe/configs/`；找到就把整个 JSON 读成「M → 配置」的字典。它带 `functools.lru_cache`，每组参数只读一次盘；设了 `VLLM_BATCH_INVARIANT` 时直接返回 `None`；
- [取最近的键](#cfg-closest)：文件里只有若干个 M 的配置，本步的 M 不在其中时，取差的绝对值最小的那个键。两个键一样近时，`min` 返回先遇到的，也就是文件里靠前（较小）的那个；
- [默认配置](#cfg-default)：没有文件时调 `get_default_config`，按 M 的大小分段给一组经验值。这时 `get_moe_configs` 会打一条警告：`Using default MoE config. Performance might be sub-optimal!`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：每步按 token 数 M 取分块参数的查找顺序
flowchart TB
    S["<b>TritonExperts.apply</b><br/>• 本步 token 数 M<br/>• 权重形状给出 E、N"]
    A{"override_config 设了配置？"}
    B{"用户目录或 configs/ 下有对应文件？"}
    C["<b>取最近的键</b><br/>• 文件里是若干个 M 的配置<br/>• 取与本步 M 差得最少的那个"]
    D["<b>get_default_config</b><br/>• 按 M 分段的经验值<br/>• 打一条警告"]
    R["<b>config 字典</b><br/>• BLOCK_SIZE_M 交给 moe_align_block_size<br/>• 整个字典作为 Triton kernel 的编译期常量"]
    S --> A
    A -- "是" --> R
    A -- "否" --> B
    B -- "有" --> C --> R
    B -- "没有" --> D --> R
```

### 3. 文件名与内容

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：get_config_file_name（v0.35.0）"
def get_config_file_name(
    E: int, N: int, dtype: str | None, block_shape: list[int] | None = None
) -> str:
    device_name = get_device_name_as_file_name()
    # Set device_name to H200 if a device from the H200 family is detected
    if "H200" in device_name.split("_"):
        device_name = "NVIDIA_H200"
    dtype_selector = "" if not dtype else f",dtype={dtype}"
    block_shape_selector = (
        "" if not block_shape or not all(block_shape) else f",block_shape={block_shape}"
    ).replace(" ", "")
    return f"E={E},N={N},device_name={device_name}{dtype_selector}{block_shape_selector}.json"  # noqa: E501
```

**说明**：

- `E`：专家数。`N`：取自 `w2` 的最后一维，是 FFN 的中间维度；张量并行把中间维切开，所以它是每张卡上的那一份。Mixtral 的中间维是 14336，TP = 2 时 N = 7168；
- `device_name`：`torch.cuda.get_device_name()` 的返回值，空白和斜杠换成下划线。H200 系列的几个型号统一成 `NVIDIA_H200`；
- `dtype`：量化方式的字符串，例如 `fp8_w8a8`、`int4_w4a16`；未量化时这一段没有；
- `block_shape`：按块量化时的块形状，例如 `[128,128]`。

`configs/` 目录里有 369 个 JSON：198 个文件名带 `dtype=`，75 个带 `block_shape=`，另有 2 个以 `_down.json` 结尾，是给第二次矩阵乘单独调的配置。按 GPU 型号数，最多的是 `NVIDIA_H100_80GB_HBM3`（62 个）、`NVIDIA_H200`（55 个）、`NVIDIA_B200` 和 `AMD_Instinct_MI300X`（各 35 个）。

以 `E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json` 为例（Mixtral-8x7B、bf16、H100、TP = 2）。它有 18 个键：1、2、4、8、16、24、32、48、64、96、128、256、512、1024、1536、2048、3072、4096。其中四个：

```json title="vllm/model_executor/layers/fused_moe/configs/E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json（v0.35.0，节选 4 个键）"
{
    "1": {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 64,
        "num_warps": 4,
        "num_stages": 4
    },
    "64": {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 4
    },
    "128": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 4
    },
    "1024": {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 16,
        "num_warps": 8,
        "num_stages": 4
    }
}
```

行方向的块 `BLOCK_SIZE_M` 随 M 变大：M 不超过 32 时是 16，48 到 96 是 32，128 到 512 是 64，1024 以上是 128。本步 M = 300 时，最近的键是 256（差 44；到 512 差 212），用 `BLOCK_SIZE_M = 64` 的那一组。把查表写成几行：

```python title="按 token 数取最近的键（TUNED 是上面那个文件读成的字典，键是整数）"
def block_config_for(num_tokens, tuned=TUNED):
    key = min(tuned.keys(), key=lambda m: abs(m - num_tokens))
    return key, tuned[key]


for num_tokens in (1, 3, 20, 40, 300, 5000):
    key, cfg = block_config_for(num_tokens)
    print("M = %4d → 取键 %4d → BLOCK_SIZE_M = %3d" % (num_tokens, key, cfg["BLOCK_SIZE_M"]))
```

```text title="moe_modular.py 的输出（PyTorch 2.2.2，CPU；节选第 4 段）"
== 4. 每步按 token 数查分块参数 ==
M =    1 → 取键    1 → BLOCK_SIZE_M =  16
M =    3 → 取键    2 → BLOCK_SIZE_M =  16
M =   20 → 取键   16 → BLOCK_SIZE_M =  16
M =   40 → 取键   32 → BLOCK_SIZE_M =  16
M =  300 → 取键  256 → BLOCK_SIZE_M =  64
M = 5000 → 取键 4096 → BLOCK_SIZE_M = 128
```

### 4. 默认配置

`get_default_config(M, E, N, K, topk, dtype, block_shape)` 有三个分支：按块量化的 FP8、INT4/INT8 权重的 `moe_wna16` kernel、其余（bf16、fp16、逐张量的 FP8）。第三个分支是这样分段的：

| 参数 | 取值规则 |
|---|---|
| `BLOCK_SIZE_M` | M ≤ 32 取 16；M ≤ 96 取 32；M ≤ 512 取 64；更大取 128 |
| `BLOCK_SIZE_N` | M ≤ 64 取 64；否则 128 |
| `BLOCK_SIZE_K` | FP8 或 M ≤ 64 取 128；否则 64 |
| `GROUP_SIZE_M` | 平均每个专家的 token 数（M ÷ E）大于 128 时取 16；否则 1 |
| `num_warps` | M ≤ 128 取 4；否则 8 |
| `num_stages` | ROCm 固定 2；CUDA 上 M ≤ 32 取 4，否则 3 |

表：`get_default_config` 对 bf16、fp16 和逐张量 FP8 的默认分块参数

源码注释对这些规则的解释：小 batch 受访存限制，偏向内维方向更长的块；大 batch 受计算限制，偏向更大的行、列块和更多的 warp；把相邻的行块编成组，是为了让它们在二级缓存里复用同一块权重，只有每个专家的行块够多时才有用。

### 5. 每步定下的其他事

token 数还影响另外几个每步才做的决定，它们写在各专家类的 `apply` 里，不经过任何选择层：

1. **要不要排序**。`_prepare_expert_assignment` 里有一个 `naive_block_assignment` 分支：没有专家映射表、权重不在主机内存里、`num_tokens * top_k * 4 <= global_num_experts` 等几个条件同时成立时，跳过 `moe_align_block_size`，让每个（token，专家）对各占一个块。条件的意思是这一步激活的专家只占全部专家的一小部分，几乎没有两个 token 落在同一个专家上，排序没有收益；
2. **DeepGEMM 还是 Triton**。`TritonOrDeepGemmExperts._select_experts_impl` 每步判断：`is_deep_gemm_e8m0_used()` 为真时固定用 DeepGEMM；否则调 `_valid_deep_gemm`，M 不小于 DeepGEMM 的对齐值、N 和 K 是对齐值的倍数、N 大于 512、权重和输入都连续时用 DeepGEMM，其余情况用 Triton。日志里写的是「不是错误，回退到 Triton」；
3. **CUTLASS 的 swap-AB**。`run_cutlass_moe_fp8` 里 `swap_ab = a1q.size(0) <= 64`：重排后的行数不超过 64 时换一种矩阵乘的摆法；
4. **Marlin 的块大小**。第五章第 5 节的那个循环，按「平均每个专家的行数」取块大小。

**说明**：

- 第 2 条是一个每步都在两个专家实现之间切换的例子。它之所以可行，是因为 `FallbackExperts` 要求两个实现支持同样的量化格式、激活、并行配置（各个 `_supports_*` 都是两者取「与」），并且吃同一份权重：`TritonOrDeepGemmExperts` 直接用 `DeepGemmExperts.prepare_fp8_weights` 作为自己的权重转换；
- 所以「每步的决定」能动的范围有一个边界：不改变权重的摆法、不改变和 prepare/finalize 约定的格式。在这个范围内，分块参数、要不要排序、同一份权重上的两个 kernel 二选一，都可以每步定；
- 这些每步的选择只打 debug 日志或者完全不打，`_valid_deep_gemm` 的几条 `logger.debug_once` 是为数不多的记录。

### 6. 和 CUDA Graph 的关系

[CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动录下来，之后一次提交整串重放，省掉每次启动的 CPU 开销。") 重放时不执行 Python（[《GPU 执行：如何让每个 Token 算得更快？》的「CUDA Graph：静态执行图捕获与重放」一节](/gpu-execution-kernels-and-graphs.html#2-cuda-graph静态执行图捕获与重放)）。`try_get_optimal_moe_config`、`naive_block_assignment` 的判断、`_select_experts_impl` 都是 Python，它们只在**捕获**那一次执行，选出的 kernel 和编译期常量被录进图里。对 MoE 层这意味着：

- 「每步查一次」在开了 CUDA Graph 的 decode 路径上实际是「每个捕获尺寸查一次」。vLLM 为一组 batch 大小各录一张图，实际的 batch 向上补齐到最近的捕获尺寸；MoE 层看到的 M 是补齐后的行数；
- 补出来的行不该进专家。`router/base_router.py` 的 `get_moe_padding_mask` 返回「当前 batch 里哪些行是 CUDA Graph 或数据并行的补位」，路由器把这些行的专家编号写成 −1，后面的分发和专家计算跳过它们。这个行为由 `VLLM_MOE_SKIP_PADDING` 控制，默认开；
- 每个专家分到几行是数据决定的，每步都不同，但这不妨碍录图：行数存在显存里的张量中（`num_tokens_post_padded`、`sorted_token_ids`、`expert_ids`），kernel 运行时读，索引数组按最坏情况分配大小。会随数据变的只是张量的内容，不是形状和 kernel 的启动序列；
- 依赖外部库在运行时按形状挑 kernel 的实现要小心。`DeepGemmExperts.apply` 里有一处 `mk_alignment_scope(align_used)`，源码注释写的是不这样限制的话，DeepGEMM 自己挑的块大小在 CUDA Graph 重放时可能读错专家编号。

调优文件是怎样生成的（`benchmarks/kernels/benchmark_moe.py`，对 18 个 batch 大小各搜一遍分块参数），配置文件不带 kernel 版本带来的问题，缺配置时谁会发现，见[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)。

## 八、接进 vLLM：加一种专家实现

### 1. 四步

1. **写一个专家类**。放在 `experts/` 下，继承 `mk.FusedMoEExpertsModular`（自己做路由的 kernel 继承 `FusedMoEExpertsMonolithic`）。必须实现的方法有九个：
   - `activation_format()`
   - `_supports_current_device()`
   - `_supports_no_act_and_mul()`
   - `_supports_quant_scheme(weight_key, activation_key)`
   - `_supports_activation(activation)`
   - `_supports_parallel_config(moe_parallel_config)`
   - `workspace_shapes(...)`
   - `finalize_weight_and_reduce_impl()`
   - `apply(...)`
2. **定权重的摆法**。kernel 要的权重布局和 checkpoint 加载出来的不一样时：FP8 写静态方法 `prepare_fp8_weights`；其他格式在对应 oracle 文件的 `convert_to_*_kernel_format` 里加一个分支。需要把维度取整的，在 `*_round_up_hidden_size_and_intermediate_size` 里加一个分支。需要层上其他数据的收尾工作写在 `process_weights_after_loading(layer)`；
3. **在 oracle 里登记**（第 3 节）；
4. **加进测试**（第九章），有分块参数的 kernel 再准备调优配置。

### 2. 骨架代码

这个专家类把第三章的排序版搬进 vLLM 的接口。它不是 vLLM 源码，是对照 v0.35.0 的基类写的示例：只支持未量化、带门控的 SiLU、不做专家并行，专家计算用 PyTorch 原语。

```python title="新增一种专家实现的骨架（对照 vLLM v0.35.0 的 FusedMoEExpertsModular 接口写的示例）"
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey


class SortedTorchExperts(mk.FusedMoEExpertsModular):
    # ---- 能力声明：oracle 在构造模型时逐项询问 ----
    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        # !ref sk-format
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # !ref sk-parallel
        return not moe_parallel_config.use_ep

    # ---- 每步：框架先问工作区和输出的形状 ----
    def workspace_shapes(
        self, M, N, K, topk, global_num_experts, local_num_experts,
        expert_tokens_meta, activation,
    ):
        # !ref sk-workspace
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        # !ref sk-reduce
        return TopKWeightAndReduceNoOP()

    # ---- 每步：专家计算 ----
    def apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
        expert_tokens_meta, apply_router_weight_on_input,
    ):
        M, top_k = topk_ids.shape
        E = w1.shape[0]
        flat_ids = topk_ids.reshape(-1).long()
        # !ref sk-pad
        flat_ids = torch.where(flat_ids < 0, E, flat_ids)
        order = torch.argsort(flat_ids, stable=True)
        counts = torch.bincount(flat_ids, minlength=E + 1)
        bounds = [0] + torch.cumsum(counts, dim=0).tolist()
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)

        x_perm = hidden_states[order // top_k]
        y_perm = torch.zeros_like(x_perm)
        for e in range(E):
            lo, hi = bounds[e], bounds[e + 1]
            if hi > lo:
                gate, up = (x_perm[lo:hi] @ w1[e].T).chunk(2, dim=-1)
                y_perm[lo:hi] = (F.silu(gate) * up) @ w2[e].T

        y = y_perm[inv].view(M, top_k, -1)
        if not apply_router_weight_on_input:
            y = y * topk_weights.unsqueeze(-1).to(y.dtype)
        # !ref sk-output
        output.copy_(y.sum(dim=1))
```

**说明**：

- [激活格式](#sk-format)声明 `Standard`：只能和输出 `Standard` 的 prepare/finalize 配。声明 `PaddedStandard` 才能配 DeepEP v2，那要求实现能容忍尾部未初始化的无效行，并且先支持专家并行（见下一条）；
- [并行配置](#sk-parallel)：专家并行时 `w1` 里只有本卡的专家，`topk_ids` 是全局编号，要先过 `expert_map` 换成局部编号、并丢掉不在本卡的。骨架没做这一步，所以声明不支持，oracle 在专家并行的部署里会跳过它；
- [补位行](#sk-pad)：`topk_ids` 里可能有 −1。`VLLM_MOE_SKIP_PADDING` 默认是开的，路由器把 CUDA Graph 和数据并行补出来的行的专家编号写成 −1，专家实现必须跳过它们。骨架把 −1 归到第 E 个桶里，循环只走前 E 个桶，这些行的输出保持 0；
- [工作区](#sk-workspace)：前两项是两块临时显存的形状，不需要时返回 `(0,)`；第三项是专家段输出的形状。这里自己做完加权求和，输出就是 (M, K)。输出 (M, top_k, K) 的实现把第三项写成那个形状，并让 `finalize_weight_and_reduce_impl` 返回 `TopKWeightAndReduceDelegate` 或 `TopKWeightAndReduceContiguous`；
- [加权求和](#sk-reduce)返回 `NoOP`，和上一条对应；
- [结果](#sk-output)必须写进传进来的 `output`，不能返回一个新张量：框架可能把 `output` 直接指向最终的输出缓冲，省一次拷贝；
- 构造函数沿用基类的：`__init__(self, moe_config, quant_config)`。`self.moe_config`、`self.quant_config` 以及 `self.w1_scale`、`self.a1_scale` 等一组属性由基类提供；
- 一个真实的 GPU 实现，`apply` 里的循环换成对自己 kernel 的调用；排序可以直接用 `moe_align_block_size`（只要索引）或 `moe_permute` / `moe_unpermute`（要连续的缓冲）。

### 3. 在 oracle 里登记

以未量化为例，要改 `oracle/unquantized.py` 的四处，外加配置里的一处：

1. `UnquantizedMoeBackend` 枚举里加一个成员；
2. `backend_to_kernel_cls` 里加一个分支，返回 `[SortedTorchExperts]`（在分支里才 `import`，避免为没选中的后端加载依赖）；
3. `_get_priority_backends` 里把它放进对应平台的候选表。位置决定优先级：排在 Triton 前面，它能答应的部署就不再问 Triton；
4. `map_unquantized_backend` 的映射表里加一个名字，让 `--moe-backend` 能指到它；
5. `vllm/config/kernel.py` 的 `InTreeMoEBackend` 里加同一个名字，否则命令行参数在校验时就被拒。

需要权重转换的，再改 `convert_to_unquantized_kernel_format`。

### 4. 树外插件

不改 vLLM 仓库的硬件插件有三个入口：

**1、`Platform.get_moe_backends()`。** 插件的平台类重写这个类方法，返回「后端名字 → 专家类」的字典：

```python title="树外平台登记 MoE 专家实现（示例）"
class MyPlatform(Platform):
    @classmethod
    def get_moe_backends(cls) -> dict[str, type["FusedMoEExperts"]]:
        return {"my_fp8": MyFp8Experts}
```

**说明**：

- 名字是小写加下划线，不能和 26 个树内的名字重复，重复时 `get_oot_backends` 抛 `ValueError`；字典的顺序就是自动选择时的优先顺序；
- `--moe-backend my_fp8` 能通过校验：`validate_moe_backend` 会查这个字典；
- 选择走 `MoEKernelOracle.select_oot_backend`：指定了名字就只问那一个类，不支持时报错；`auto` 时按字典顺序逐个问，全被拒时打一条警告，退回树内的选择；
- v0.35.0 里只有 FP8 的 oracle 接了这个入口：`Fp8MoEKernelOracle` 设了 `oot_backend = Fp8MoeBackend.OOT`，`select_fp8_moe_backend` 在处理树内后端之前先调 `select_oot_backend()`。其他八个 oracle 没有设 `oot_backend`，基类里它的默认值是 `None`，`select_oot_backend` 直接返回 `None`。

**2、整层替换的 `CustomOp`。** `UnquantizedFusedMoEMethod` 是用 `@CustomOp.register("unquantized_fused_moe")` 登记的 [`CustomOp`](# "tip: vLLM 里按平台选 forward 方法的基类：一个平台一个 forward_* 方法，构造时选一个存起来。树外平台走 forward_oot。")。平台是树外平台时，`select_unquantized_moe_backend` 不选任何专家类，直接返回 `(UnquantizedMoeBackend.OOT, None)`；`process_weights_after_loading` 走到这个后端就返回，不转换权重、不拼 kernel，源码注释写的是「OOT 自己处理」。插件用 `CustomOp.register_oot` 换掉这个类，自己实现从权重处理到前向的全部内容。

**3、`PluggableLayer`。** [`PluggableLayer`](# "tip: vLLM 里另一个基类：不按平台分 forward 方法，而是让树外平台在构造时把整个层的类换掉。") 的 `__new__` 在构造对象时查一张树外注册表，查到就实例化插件登记的类。MoE 层里有四处是它的子类：`RoutedExperts`（`@PluggableLayer.register("routed_experts")`）、`GateLinear`（`"gate_linear"`）、路由器的基类 `FusedMoERouter`、runner 的接口类 `MoERunnerInterface`。插件用 `register_oot` 登记替换的类，例如把 `RoutedExperts` 换成一个按自己的方式存放专家权重的类。

三个入口的粒度不同：第一个只换专家计算这一段，路由、prepare/finalize、runner 都沿用 vLLM 的，能和现有的跨卡通信方式组合，是代价最小的；后两个把更大的一块交给插件，插件要自己负责的也更多。`CustomOp` 和 `PluggableLayer` 在整个引擎里的分工，见[《算子的运行与排障》的「CustomOp、IR 算子与 PluggableLayer 的分工」一节](/operator-runtime-and-troubleshooting.html#2-customopir-算子与-pluggablelayer-的分工)。

## 九、测试与验收

### 1. 测试目录

`tests/kernels/moe/` 下有 84 个 `test_*.py`。和本文各章对应的：

| 测什么 | 文件 |
|---|---|
| 排序与补齐、permute / unpermute | `test_moe_align_block_size.py`<br/>`test_moe_permute_unpermute.py` |
| 路由 | `test_fused_topk.py`<br/>`test_grouped_topk.py`<br/>`test_routing.py` |
| prepare/finalize × 专家实现的组合 | `test_modular_kernel_combinations.py`<br/>工具在 `modular_kernel_tools/` |
| 单个专家实现 | `test_cutlass_moe.py`<br/>`test_deepgemm.py`<br/>`test_batched_moe.py`<br/>`test_trtllm_bf16_moe.py` 等 |
| oracle 的选择 | `test_moe_kernel_oracle.py`<br/>`test_unquantized_backend_selection.py` |
| 整层 | `test_moe.py`<br/>`test_moe_layer.py` |

表：`tests/kernels/moe/` 里和本文各章对应的测试文件

### 2. 组合测试

`test_modular_kernel_combinations.py` 是分段设计的直接验证：它把登记过的 prepare/finalize 类和专家类两两配对，合法的组合各跑一遍，和参考实现比。

登记在 `modular_kernel_tools/mk_objects.py`：

```python title="tests/kernels/moe/modular_kernel_tools/mk_objects.py：register_experts 的签名（v0.35.0）"
def register_experts(
    kind,
    activation_format: mk.FusedMoEActivationFormat,
    supported_dtypes: list[torch.dtype | str],
    blocked_quantization_support: bool,
    needs_matching_quant: bool = False,
    needs_deep_gemm: bool = False,
    needs_aiter: bool = False,
):
```

**说明**：

- 这个文件里有 13 处 `register_experts(...)` 调用和 8 处 `register_prepare_and_finalize(...)` 调用，登记的类包括 `TritonExperts`、`BatchedTritonExperts`、`NaiveBatchedExperts`、`DeepGemmExperts`、`BatchedDeepGemmExperts`、`TritonOrDeepGemmExperts`、`CutlassExpertsFp8`、`CutlassBatchedExpertsFp8`、`CutlassExpertsFp4`、`FlashInferExperts`、两个 TRT-LLM 的 Modular 类和 AITER 的专家类；哪些实际参与取决于当前机器装了哪些库；
- prepare/finalize 按「登记时有没有给后端名」分成单卡和多卡两组。`test_modular_kernel_combinations_singlegpu` 用单卡组，`test_modular_kernel_combinations_multigpu` 用多卡组、起 2 个进程，GPU 不够或没装对应的通信库时跳过；
- `generate_valid_test_cases` 对 K = 2048、N = 1024、E = 32、bf16、每种量化配置、每种激活、每对（prepare/finalize，专家）做笛卡尔积，筛掉不合法的组合；每个用例里 M 取 32 和 64，top_k 取 4 和 1 各跑一遍；
- 新增的专家类在这里加一行 `register_experts(...)`，就进入和全部 prepare/finalize 的组合测试。

### 3. 和谁比，容忍度多大

参考实现是 `tests/kernels/utils.py` 的 `torch_experts`，写法就是第三章的朴素版：把输入复制 top_k 份，逐专家用掩码取行，两次矩阵乘，最后乘权重求和。量化的情形它用 PyTorch 原语把量化、反量化显式写出来（按块量化的用 `native_w8a8_block_matmul`）。

```python title="tests/kernels/moe/test_modular_kernel_combinations.py：容忍度（v0.35.0，节选）"
if config.quant_dtype == "nvfp4" or config.weight_dtype == "mxfp4":
    atol = 1e-1 if config.K < 4096 else 2e-1
    rtol = 1e-1 if config.K < 4096 else 2e-1
else:
    atol = 3e-2
    rtol = 3e-2
```

**说明**：

- bf16、FP8、INT8 用 `atol = rtol = 3e-2`；4 bit 的浮点格式（NVFP4、MXFP4）放宽到 0.1，隐藏维 4096 以上放宽到 0.2；
- 容忍度取得宽，是因为 MoE 层串了两次矩阵乘和一次激活，量化模型中间还有一次动态量化，舍入误差逐级放大；测试用的数据类型是 bf16，它只有 8 位有效二进制位；
- 比较用 `torch.testing.assert_close`。ROCm 上 AITER 的 FP8 kernel 用硬件的 FP8 点积，和「反量化成 fp32 再乘」的参考实现在可表示值的边界上差得更多，测试对它改用 `check_accuracy(..., percent=0.9)`，允许不超过一成的元素超出容忍度。

### 4. 确认选中了谁

一个新实现通过了单元测试，不等于模型跑起来时用的是它。确认的办法从易到难：

1. **启动日志（INFO）**。`make_moe_kernel` 打一条 `Using <prepare/finalize 的类名>`，例如 `Using MoEPrepareAndFinalizeNoDPEPModular`。专家类的名字不在 INFO 级别；
2. **启动日志（DEBUG）**。设 `VLLM_LOGGING_LEVEL=DEBUG`：选中的后端打一条 `Using … MoE backend out of potential backends: […]`，每个被拒的专家类打一条 `… MoE backend '…' does not support the deployment configuration since …`。看得到选中了谁，也看得到排在它前面的为什么没选上；
3. **调优配置的日志**。找到调优文件时 `get_moe_configs` 打一条 INFO：`Using configuration from <路径> for MoE layer.`；没找到时打警告 `Using default MoE config. Performance might be sub-optimal!`。后一条只说明 Triton 的专家实现在用默认分块参数，不代表选错了后端；
4. **读层上的对象**。用 `LLM.apply_model` 遍历模块，找到 `RoutedExperts`，读 `quant_method.moe_kernel.fused_experts` 和 `quant_method.moe_kernel.prepare_finalize` 的类型。每层各有一个，这是唯一能逐层确认的办法；
5. **profiler**。每步都在两个实现之间切换的情形（`TritonOrDeepGemmExperts`），构造时看到的只是包装类，实际跑的是哪个 kernel 要看 profiler 里的 kernel 名字。

排查的一般顺序，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 十、本文小结

1. **MoE 层算什么**：路由给每个 token 选 top_k 个专家和权重，每个 token 只在选中的专家里算 FFN，结果按权重相加。4 个 token、4 个专家、top-2 的例子里算 8 次 FFN，全算是 16 次。逐专家循环的 kernel 启动次数随专家数线性增长；fused 的做法是把（token，专家）对按专家排序，让一个 kernel 做完所有专家的矩阵乘。
2. **最小实现**：排序版比朴素版多三个索引数组。`order` 是按专家的稳定排序，`offsets` 是每个专家行数的前缀和，`inv` 是 `order` 的逆排列；取输入用 `order // top_k`，还原用 `y_perm[inv]`。GPU 上每个专家的段还要补齐到块大小的整数倍，补位填 M × top_k。
3. **分段**：vLLM 把一层拆成路由、prepare、专家计算、finalize 四段，prepare 和 finalize 由同一个类实现。专家段和 prepare/finalize 之间靠三样东西对上：同为 Modular 或 Monolithic、激活格式（`Standard`、`BatchedExperts`、`PaddedStandard`）、专家类的 `_supports_parallel_config`。加权求和由谁做，通过 `TopKWeightAndReduce` 对象商定。分段之后，17 个 prepare/finalize 类和 `experts/` 里的专家类各写各的。
4. **现有的专家实现**差在三处：排序结果是只交索引（Triton、Marlin）还是拷成连续缓冲（DeepGEMM、CUTLASS）；权重加载后要不要换摆法；加权求和在专家段做还是交给 finalize。FlashInfer TRT-LLM 的 Monolithic 版连路由一起做。
5. **第一次决定在构造时**：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend`，按平台和配置排出候选，逐个 `try_backend`；每个专家类用 `is_supported_config` 的 14 项检查回答能不能做。跨卡通信方式通过激活格式和 `_supports_parallel_config` 筛候选。选中之后才转换权重、拼 kernel，之后不能再换。手动指定用 `--moe-backend`，指定的后端不支持时报错，不退回自动选择；自动选择走完候选表没人答应也报错。
6. **第二次决定在每步**：`TritonExperts.apply` 按本步 token 数 M 调 `try_get_optimal_moe_config`，顺序是覆盖值、用户目录、`configs/` 下的 369 个 JSON（取最近的键）、默认配置。同样每步才定的还有要不要排序、DeepGEMM 还是 Triton。这些决定只能在不改变权重摆法和激活格式的范围内做。开了 CUDA Graph 时它们只在捕获时执行，M 是捕获尺寸。
7. **加一种专家实现**：写一个 `FusedMoEExpertsModular` 的子类，实现六个能力声明和 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`；在对应 oracle 的枚举、`backend_to_kernel_cls`、候选表、名字映射里登记。树外插件用 `Platform.get_moe_backends()`（v0.35.0 只有 FP8 的 oracle 接了）、`CustomOp.register_oot` 或 `PluggableLayer.register_oot`。
8. **测试**：`test_modular_kernel_combinations.py` 把登记的 prepare/finalize 类和专家类两两配对，和逐专家循环的 `torch_experts` 比，bf16、FP8、INT8 的容忍度是 3e-2。确认线上选中了谁，要看 DEBUG 日志或读层上的 `quant_method.moe_kernel`。

**落地顺序**：

1. 先用 PyTorch 原语把专家计算写成一个 `FusedMoEExpertsModular` 子类，声明 `Standard`，自己做加权求和，在组合测试里和 `torch_experts` 对上；
2. 把 `apply` 里的计算换成自己的 kernel，确定它要的权重摆法，写权重转换；
3. 按实际能力收紧六个 `_supports_*`：宁可少报，让 oracle 落到别的后端，也不要答应了做不对；
4. 在 oracle 里登记，先排在候选表的末尾，用 `--moe-backend` 手动指定验证；有了性能数据再往前挪；
5. kernel 有分块参数的，补上默认值和目标 GPU 的调优配置；
6. 需要支持 DeepEP low-latency 一类通信方式的，再写一个声明 `BatchedExperts` 的版本。

**配套代码**：`ai-learning-labs/operator-development/moe-layer/`。`moe_min.py` 是第三章的朴素版、排序版和补齐布局，`moe_modular.py` 是第四章的分段实现和第七章的查表。两个脚本只依赖 PyTorch，在笔记本的 CPU 上就能跑完；它们验证的是算得对。第五章讲的 Triton、DeepGEMM、CUTLASS、FlashInfer 等真实实现需要对应的 NVIDIA 或 AMD 显卡，本文通过读源码讲它们的做法，没有运行。

## 十一、自测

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

5. H100 单卡上跑一个按 128 × 128 分块的 FP8 MoE 模型，`--moe-backend auto`，没有设置任何相关环境变量。选中哪个专家类？候选表里排在第一位的 AITER 为什么不影响结果？

   <details markdown="1"><summary>答案</summary>
   `TritonExperts`。`_get_priority_backends` 对「compute capability 9.0 + 分块 FP8」有一个分支：没开专家并行时把 Triton 提到候选表最前，所以第一个被问的就是它，它的各项检查都通过。AITER 这时排在第二位，根本没被问到；即使被问到，它的 `_supports_current_device()` 在 CUDA 上也返回假。
   </details>

6. 对一个 bf16 的 MoE 模型分别写 `--moe-backend deep_gemm` 和 `--moe-backend marlin`，各发生什么？

   <details markdown="1"><summary>答案</summary>
   `deep_gemm`：`map_unquantized_backend` 的映射表里没有它，抛 `ValueError`，消息列出未量化支持的六个名字。`marlin`：`select_unquantized_moe_backend` 把 `humming`、`marlin`、`rdna3`、`rdna3_int4_int8` 这四个只做量化的名字当作 `auto` 处理，不报错，按候选表自动选择。
   </details>

7. Mixtral-8x7B、bf16、H100、TP = 2，本步 M = 40。`try_get_optimal_moe_config` 取调优文件里的哪个键？`BLOCK_SIZE_M` 是多少？

   <details markdown="1"><summary>答案</summary>
   文件是 `E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json`。40 到键 32 和键 48 的距离都是 8，`min` 返回先遇到的，键按文件里的顺序是 32 在前，所以取 32，`BLOCK_SIZE_M = 16`。（键 48 的 `BLOCK_SIZE_M` 是 32，两者不同。）
   </details>

8. `TritonOrDeepGemmExperts` 每步在两个专家实现之间切换，为什么不需要两份权重？按同样的道理，能不能做一个每步在 `TritonExperts` 和 `MarlinExperts` 之间切换的包装？

   <details markdown="1"><summary>答案</summary>
   它的两个实现吃同一份权重：包装类用 `DeepGemmExperts.prepare_fp8_weights` 做权重转换，转换后仍是按块的 FP8 权重加 scale，Triton 的 kernel 也能读（scale 用 E8M0 格式时例外，那时包装类固定走 DeepGEMM）；`FallbackExperts` 的各个 `_supports_*` 是两者取「与」，保证两个实现支持的量化格式一致。Triton 和 Marlin 不行：Marlin 要求权重经过 `gptq_marlin_moe_repack` 重排，重排后的布局 Triton 的 kernel 读不了，每步切换就得在显存里存两份权重。
   </details>

[^q0]: 拆成两次。第一次在构造模型时：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend`，选出一个专家类。这一次用到的是构造时就知道的东西：量化格式（权重键和激活键）、平台和 GPU 型号、并行配置与跨卡通信方式（后者先定下激活格式，再通过 `is_supported_config` 的第 5、11 项筛掉候选）。权重加载之后按选中的后端转换布局，`make_moe_kernel` 把 prepare/finalize 和专家对象拼成 `FusedMoEKernel`；权重布局和激活格式从此固定，专家实现不能再换。第二次在每一步：`TritonExperts.apply` 按本步 token 数 M 调 `try_get_optimal_moe_config` 取分块参数（覆盖值 → 用户目录 → `configs/` 下的调优 JSON 取最近的键 → 默认配置），同样每步才定的还有要不要排序、`TritonOrDeepGemmExperts` 用哪个 kernel。每步的决定只能在不改变权重摆法和激活格式的范围内做；开了 CUDA Graph 时它们只在捕获时执行一次，M 是捕获尺寸。详见[第六章](#六构造时的决定选专家实现)、[第七章](#七每步的决定按-token-数查分块参数)。

[^q1]: 写一个 `FusedMoEExpertsModular` 的子类（kernel 自己做路由的继承 `FusedMoEExpertsMonolithic`），实现九个方法：六个能力声明 `activation_format`、`_supports_current_device`、`_supports_no_act_and_mul`、`_supports_quant_scheme`、`_supports_activation`、`_supports_parallel_config`，以及每步用到的 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`。kernel 要的权重布局和 checkpoint 不同时，FP8 写静态方法 `prepare_fp8_weights`，其他格式改对应 oracle 的 `convert_to_*_kernel_format`。登记在 `fused_moe/oracle/` 下对应量化格式的文件里：后端枚举、`backend_to_kernel_cls`、候选表的位置、`--moe-backend` 名字的映射，名字还要加进 `vllm/config/kernel.py` 的 `InTreeMoEBackend`。树外插件不改仓库：平台类重写 `get_moe_backends()` 返回名字到专家类的字典（v0.35.0 只有 FP8 的 oracle 会查它），或者用 `CustomOp.register_oot`、`PluggableLayer.register_oot` 换掉更大的一块。详见[第八章](#八接进-vllm加一种专家实现)。
