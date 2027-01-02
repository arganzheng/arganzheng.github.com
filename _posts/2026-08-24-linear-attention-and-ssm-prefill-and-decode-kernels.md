---
layout: post
series: operator-development
title: "算子开发（08）：线性注意力与 SSM（上）——递推式与 prefill、decode 两套 kernel"
subtitle: "Linear Attention and SSM Operators, Part 1: The Recurrence and Its Two Kernels, Chunked Prefill and Per-Step Decode"
tags: [Operator, Kernel, vLLM, Mamba, Linear-Attention, SSM, Triton, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-08-24
---

> **更新 @2026-12-31**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。Triton kernel 的运行输出取自 Triton 3.8.0 的解释器。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

**线性注意力**把 attention 的计算换了个顺序：去掉 softmax，每个 token 的 K、V 先乘起来、加进一个固定大小的矩阵 S，新来的 q 只读 S：

![同样三个 token：普通 attention 与线性 attention 的计算顺序](/img/in-post/long-context-cost-linear-vs-softmax.svg)

- **为什么引入**：普通 attention 要留着每个历史 token 的 K、V，上下文越长，占的显存和每步要读的都越多。S 的大小固定，读 10 个 token 和读 10 万个一样大；
- **代价**：历史被压进一个小矩阵，单独某一条不一定还取得准。所以实际模型大多隔几层留一层普通 attention。

**SSM**（状态空间模型，代表是 Mamba）不是从 attention 改来的，但同样是「一个固定大小的状态，每个 token 更新一次」，算子的写法和线性注意力几乎一样，所以放在一起讲。

> [!NOTE] 现在是主流吗
>
> - 混合着用已经是主流选项之一：Qwen3.5 整个系列、Kimi、GLM 的一些型号都这样做。例如 GLM-5.3-Flash 用 KDA（Kimi 提出的一种线性注意力）和稀疏 attention 混合（[模型卡](https://huggingface.co/zai-org/GLM-5.3-Flash)）；
> - 全部换成线性层的大模型很少见；
> - 也有不走这条路的：DeepSeek-V4 用的是稀疏 attention，MiniMax 用过之后在 M2 又回到了普通 attention。
>
> 来龙去脉、各模型的层比例见[《长上下文的成本与结构手段》的「线性 attention 是什么，为什么引入」](/long-context-cost-and-structural-remedies.html#1-线性-attention-是什么为什么引入)和[「现在是主流吗」](/long-context-cost-and-structural-remedies.html#5-现在是主流吗混合架构的层比例)。

这类层在引擎里怎么实现？以 Qwen3-Next-80B-A3B 为例，它有 48 层，每 4 层里只有 1 层是 attention，另外 3 层是 [Gated DeltaNet](# "tip: 一种线性注意力：每个 head 维护一个定长的状态矩阵，每来一个 token 先按门控遗忘一部分，再按 delta rule 改写状态里与这个 key 相关的那部分。论文 arXiv 2412.06464。")（下文简称 GDN）。两种层在模型代码里各是一行：

```python title="vllm/model_executor/models/qwen3_next.py：Qwen3NextDecoderLayer（v0.35.0，节选）"
if self.layer_type == "linear_attention":
    self.linear_attn = QwenGatedDeltaNetAttention(
        config,
        vllm_config=vllm_config,
        prefix=f"{prefix}.linear_attn",
        gqa_interleaved_layout=True,
        reduce_results=not self.use_attn_reduce_scatter_for_moe,
    )
elif self.layer_type == "full_attention":
    self.self_attn = Qwen3NextAttention(
        config,
        model_config=model_config,
        cache_config=cache_config,
        quant_config=quant_config,
        reduce_results=not self.use_attn_reduce_scatter_for_moe,
        prefix=f"{prefix}.self_attn",
    )
```

attention 层读一块随序列增长的 KV cache。GDN 层也绑一份跨步存在的状态，但它**不随序列增长**：每个请求在每个 GDN 层只有一个 conv_state（最近 3 个卷积输入）和一个 ssm_state（一组递推状态矩阵），Qwen3-Next 上合计约 1.05 MiB，第 10 个 token 和第 10 万个 token 时一样大。每来一个 token，这份状态被**原地改写**一次。[Mamba2](# "tip: 一种状态空间模型（SSM，state space model）层：每个 head 维护一个定长状态，每个 token 按输入决定的衰减系数把旧状态缩小，再加上这个 token 的贡献。论文 arXiv 2405.21060。") 一类的 SSM 层、Ring-linear 一类的线性注意力层也是这样。

本文的核心问题是：

> **同一个递推式，为什么 prefill 和 decode 要用两套 kernel？[^q0] 每个 token 都要先读旧状态、再改写它，prefill 时一块里的几十个 token 怎么能同时算？[^q1] 现成的 kernel 有好几套，用哪一套由谁决定？[^q2]**

读完本文，应该能自己写出 GDN 的 prefill 和 decode 两个 Triton kernel，看得懂 vLLM 里 GDN 和 Mamba2 的真实实现，并说得出一张卡上会选中哪一套。

递推式本身的推导（线性注意力为什么能写成递推、三种算法的成本、delta rule 的含义）见《现代 LLM 结构》的[《长上下文的成本与结构手段》](/long-context-cost-and-structural-remedies.html#四换掉-attention线性-attentionssm-与混合架构)，本文只把实现要用到的部分重写一遍。

## 一、总览

### 1. 两篇合起来回答什么

两篇围绕一个问题：**一个「状态定长、每步原地改写」的层，在推理引擎里怎样算、状态怎样管**。按「算一次」和「跨步保存」分开：上篇讲给定旧状态怎样算出输出和新状态，也就是算法和 kernel，包括现成的几套怎样选；下篇讲这份状态在两步之间放在哪、被覆盖后怎样找回、由引擎的哪些代码传递。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：两篇合起来：从递推式到接进 vLLM
flowchart TB
    subgraph U["上篇：怎样算"]
        direction TB
        U1["<b>算什么</b><br/>• 历史压成一个定长状态，每个 token 改写一次<br/>• 同一个结果的三种算法"]
        U2["<b>怎样写</b><br/>• prefill：一次几百个 token，按块并行<br/>• decode：一次一个 token，读、更新、写回"]
        U3["<b>有哪些现成的，怎样选</b><br/>• GDN、Mamba2、Lightning Attention<br/>• 按平台与开关选 kernel"]
        U1 -- "按块、单步各写一套" --> U2
        U2 -- "真实的 kernel 怎样做这几步" --> U3
    end
    subgraph D["下篇：状态怎样管"]
        direction TB
        D1["<b>状态放在哪</b><br/>• 每个请求一格，和 KV cache 共用块池"]
        D2["<b>怎样回到过去</b><br/>• 每步都被覆盖，要提前另存"]
        D3["<b>怎样接进 vLLM、怎样验收</b>"]
        D1 -- "原地改写，旧状态没了" --> D2
        D2 -- "存取都要引擎配合" --> D3
    end
    U3 -- "kernel 会算了，状态由谁分配、怎样退回" --> D1
    style U fill:#f3f8fd,stroke:#1565c0
    style D fill:#f4faf5,stroke:#2e7d32
```

| 篇 | 回答的问题 | 读完能做什么 |
|---|---|---|
| 上（本文） | 递推式怎样写成 prefill、decode 两套 kernel；现成的有哪些，怎样选 | 写出两个 Triton kernel，读懂 vLLM 的真实实现 |
| [下](/linear-attention-and-ssm-state-and-integration.html) | 状态放在显存哪里；每步都被覆盖，要回到过去怎么办；怎样接进引擎、怎样验收 | 把一种新的这类层接进 vLLM，并支持 prefix caching 和投机解码 |

表：上、下两篇的分工

下篇只用到上篇的两样东西：一个请求一格定长状态；每步读出来、改写、写回去。

### 2. 本篇主线

本篇按**从公式到真实 kernel** 的顺序走：先讲清算什么，再自己写 prefill 和 decode，最后看 vLLM 的实现和选择规则。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：上篇主线：从递推式到 prefill、decode 两套 kernel
flowchart TB
    C2["<b>这类层算什么（第二章）</b><br/>• 线性注意力、Gated DeltaNet、Mamba2 的递推式<br/>• 短卷积与 conv_state<br/>• 逐 token、整段矩阵、按块：同一个结果"]
    subgraph W["自己写（第三、四章）"]
        direction TB
        C3["<b>prefill：按块（第三章）</b><br/>• 块内解一个小方程组，两个 token 手算<br/>• 与状态无关的部分并行，状态沿块串行<br/>• PyTorch 参考，加一份 Triton 版"]
        C4["<b>decode：一步（第四章）</b><br/>• 按槽位读状态、更新、写回<br/>• PyTorch 参考与 Triton kernel"]
        C3 -- "最后一块的状态，交给 decode 接着用" --> C4
    end
    subgraph V["现有实现与选择（第五到七章）"]
        direction TB
        C5["<b>vLLM 的 GDN（第五章）</b><br/>• 一批 token 怎样分到两套 kernel<br/>• prefill 六步，decode 一步"]
        C6["<b>Mamba2 与其他实现（第六章）</b><br/>• SSD 五步与单步更新<br/>• 短卷积、Lightning Attention"]
        C7["<b>什么时候选哪种（第七章）</b><br/>• 层的类型定后端，层里再按平台选 kernel"]
        C5 --> C6 --> C7
    end
    C2 -- "把三种算法里的两种写成代码" --> C3
    C4 -- "真实 kernel 走同样的步骤" --> C5
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    class C2,C3,C4 a
    class C5,C6,C7 b
```

**说明**：

- **算什么**：三种层的公式，以及它们为什么都是「带衰减的线性注意力」；同一组数用三种算法各算一遍（[第二章](#二这类层算什么)）；
- **写 ① prefill**：先用两个 token 手算一遍，写成 PyTorch，再写成三个 Triton kernel（[第三章](#三自己写-prefill按块)）；
- **写 ② decode**：从槽位读状态、更新一次、写回，同样是 PyTorch 参考加 Triton kernel（[第四章](#四自己写-decode一步)）；
- **看 ① GDN**：vLLM 的一层里 decode 和 prefill 各调哪些 kernel，和自己写的逐步对应（[第五章](#五vllm-的-gdn-是怎么做的)）；
- **看 ② 其他实现**：Mamba2、短卷积、Lightning Attention（[第六章](#六mamba2-与其他实现)）；
- **怎么选**：没有 attention 那样的优先级表，后端由层的类型一对一定下，kernel 按平台和开关选（[第七章](#七什么时候选哪种)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 这类层算什么 | 线性注意力<br/>Gated DeltaNet<br/>Mamba2<br/>短卷积与 conv_state<br/>三种算法：逐 token、整段矩阵、按块 |
| 三 | 自己写 prefill：按块 | 逐 token 递推<br/>一块之内：解一个方程组<br/>和逐 token 对照<br/>先掩码再取指数<br/>拆出 u 和 w<br/>Triton 版：三个 kernel |
| 四 | 自己写 decode：一步 | 状态槽位与 PyTorch 参考<br/>Triton kernel<br/>短卷积的 prefill 与 decode |
| 五 | vLLM 的 GDN | 一批 token 分到两套 kernel<br/>prefill 的六步<br/>其余几套 prefill kernel<br/>decode 的四个 kernel |
| 六 | Mamba2 与其他实现 | Mamba2<br/>短卷积<br/>Lightning Attention<br/>对比表 |
| 七 | 什么时候选哪种 | 两层选择<br/>GDN 的 kernel<br/>Mamba2 的开关<br/>判断表 |
| 八 | 本文小结 | 要点<br/>落地顺序与配套代码 |
| 九 | 自测 | 9 道题 |
| 十 | 附录 | Mamba-1 的并行前缀扫描<br/>先取指数为什么出 NaN<br/>kernel 从哪来 |

表：本文的章节安排

**两个例子**贯穿全文：

- **小例子**和[《LoRA》](/lora-operators.html)、[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)是同一批：5 个请求、7 个 token。R1 到 R4 在 decode，各 1 个 token；R0 在 prefill，有 3 个 token（t0、t1、t2），它们的 K、V 就是开头那张图里的。手算都用这 3 个 token，矩阵小到 2 × 2；
- **真实尺寸**用 Qwen3-Next-80B-A3B，取自它的[官方配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json)：48 层，每 4 层 1 层 attention，即 36 层 GDN、12 层 attention；GDN 层 16 个 key head、32 个 value head，head 维都是 128，卷积宽 4；attention 层 2 个 KV head，head 维 256；bf16。

## 二、这类层算什么

### 1. 线性注意力：把历史压成一个矩阵

attention 的一个 head 在第 $$t$$ 步要用全部历史的 $$k_j$$、$$v_j$$：$$o_t = \sum_{j \le t} \mathrm{softmax}_j(q_t^\top k_j)\, v_j$$。去掉 softmax，求和就能提前做掉：

$$
S_t = S_{t-1} + k_t v_t^\top,\qquad o_t = S_t^\top q_t
$$

$$S_t$$ 是一个 $$d_k \times d_v$$ 的矩阵，把前 $$t$$ 个 token 的 key、value 外积累加在一起。decode 时只要存它，不用存每个 token 的 K、V；读出时 $$S_t^\top q_t = \sum_{j \le t} (q_t^\top k_j)\, v_j$$，和去掉 softmax 的 attention 相等。

实际模型都给旧状态乘一个 0 到 1 之间的衰减 $$\gamma_t$$，让太久以前的 token 慢慢淡出：

$$
S_t = \gamma_t S_{t-1} + k_t v_t^\top
$$

写成循环（一个 head）：

```python title="带衰减的线性注意力：一个 head 的递推"
S = zeros(d_k, d_v)
for t in range(T):
    S = gamma[t] * S + outer(k[t], v[t])   # 先衰减旧状态，再加上本 token 的外积
    o[t] = S.T @ q[t]                       # 用 q 读出：d_v 维
```

拿 R0 的 3 个 token 算一遍，衰减取 0.5：

![线性注意力逐 token 更新状态（衰减 0.5）](/img/in-post/linear-attention-and-ssm-operators-state-steps.svg)

- **写**：t2 来时，旧状态先乘 0.5，再加上 k 和 v 的外积（k 的每个数乘整行 v）；
- **读**：q 的两个数是两行的权重，(1, 1) 就是两行相加；
- **不衰减时**（$$\gamma = 1$$）最后的状态是 [[4, 1], [3, 3]]，读出 (7, 4)，就是开头那张图的结果。

Ring-linear 一类模型用的 Lightning Attention 就是这个式子，每个 head 一个固定的 $$\gamma$$。

### 2. Gated DeltaNet：先遗忘，再只写差额

GDN 在线性注意力上改了两处：衰减 $$\alpha_t$$ 由当前 token 算出；写进状态的不是 $$v_t$$ 本身，而是「新值减去状态里已经存着的旧值」：

$$
u_t = \beta_t\,\big(v_t - \alpha_t S_{t-1}^\top k_t\big),\qquad
S_t = \alpha_t S_{t-1} + k_t u_t^\top,\qquad
o_t = S_t^\top q_t
$$

差别在同一个 key 写第二次时最明显：

![同一个 key 写两次：线性注意力累加，GDN 改写](/img/in-post/linear-attention-and-ssm-operators-delta-write.svg)

线性注意力只会往上加，旧内容只能靠衰减慢慢淡掉；GDN 直接改掉。公式里的几个量：

- $$\alpha_t S_{t-1}^\top k_t$$ 是衰减后的状态在 $$k_t$$ 方向上存着的 value，$$u_t$$ 只写差额，$$\beta_t$$（0 到 1）决定改写多少；
- $$\alpha_t = \exp(g_t)$$，$$g_t = -\exp(A_{\log})\cdot\mathrm{softplus}(a_t + b_{dt})$$，$$A_{\log}$$、$$b_{dt}$$ 是每个 value head 一个的参数，$$a_t$$ 是这个 token 投影出来的一个数；$$\beta_t = \mathrm{sigmoid}(b_t)$$（配置里 `linear_allow_neg_eigval` 为真时再乘 2）；
- $$q_t$$、$$k_t$$ 先做 [L2 归一化](# "tip: 把向量除以它的长度（各分量平方和的平方根），归一化后长度为 1。")，$$q_t$$ 再乘 $$1/\sqrt{d_k}$$。

### 3. Mamba2：同一个递推，换一套名字

Mamba2 的一个 head 维护一个 $$P \times N$$ 的状态 $$h$$（$$P$$ 是 head 维 `head_dim`，$$N$$ 是 `d_state`）。每个 token 带来 $$x_t$$（$$P$$ 维）、$$B_t$$、$$C_t$$（$$N$$ 维）和一个步长 $$\Delta_t$$：

$$
h_t = \exp(\Delta_t A)\, h_{t-1} + \Delta_t\, x_t B_t^\top,\qquad
y_t = h_t C_t + D\, x_t
$$

**说明**：

- $$A$$ 是每个 head 一个的负数，$$\exp(\Delta_t A)$$ 落在 0 到 1 之间，就是衰减；$$\Delta_t = \mathrm{softplus}(dt_t + b_{dt})$$；
- $$D\,x_t$$ 是一条跳过状态的直连，和递推无关。

还是 t2 这个 token、同一份状态，两种写法并排看：

![Mamba2 和线性注意力：同一份状态换名字、换方向](/img/in-post/linear-attention-and-ssm-operators-mamba2-names.svg)

| 带衰减的线性注意力 | Mamba2 | 形状（一个 head） |
|---|---|---|
| $$q_t$$ | $$C_t$$ | $$N$$ |
| $$k_t$$ | $$B_t$$ | $$N$$ |
| $$v_t$$ | $$\Delta_t x_t$$ | $$P$$ |
| $$\gamma_t$$ | $$\exp(\Delta_t A)$$ | 标量 |
| $$S_t$$（$$d_k \times d_v$$） | $$h_t^\top$$ | $$N \times P$$ |

表：Mamba2 与带衰减的线性注意力的对应

这就是 Mamba2 论文说的 SSD（state space duality）：Mamba2 是一种 key、query 维度为 $$N$$、衰减为标量的线性注意力。所以下面的按块算法对三种层都适用，第三章的 PyTorch 参考也只写一套。

### 4. 短卷积与 conv_state

Mamba2 和 GDN 在递推之前，都先让投影出来的向量过一个**逐通道的因果卷积**：宽度 $$w = 4$$，每个通道一组 4 个权重，第 $$t$$ 个输出只看第 $$t-3$$ 到 $$t$$ 个输入，再过 [SiLU](# "tip: 一种激活函数，silu(x) = x · sigmoid(x)，逐元素计算。")：

$$
y_t[c] = \mathrm{silu}\Big(\sum_{j=0}^{w-1} W[c, j]\; x_{t-w+1+j}[c]\Big)
$$

![短卷积的窗口与 conv_state 怎样左移](/img/in-post/linear-attention-and-ssm-operators-conv-window.svg)

decode 时第 $$t$$ 步要用到前 3 个 token 的输入，所以每个请求要留**最近 $$w - 1 = 3$$ 个输入**，这就是 conv_state；每步左移一格。GDN 里过卷积的是 q、k、v 拼在一起的向量，Qwen3-Next 上是 $$128 \times 16 \times 2 + 128 \times 32 = 8192$$ 个通道，conv_state 是 $$3 \times 8192$$ 个数。

| 状态 | 存什么 | 每步怎么变 | Qwen3-Next 一个 GDN 层 |
|---|---|---|---|
| conv_state | 最近 $$w-1$$ 个卷积输入 | 左移一格，补进本步的输入 | $$3 \times 8192$$ |
| ssm_state | 递推状态 $$S$$ | $$S \leftarrow \alpha S + k u^\top$$ | $$32 \times 128 \times 128$$ |

表：一个 GDN 层每个请求的两份状态

LFM2 一类模型的 `ShortConv` 层只有卷积、没有递推，只存 conv_state。

### 5. 同一个结果的三种算法

上面的递推一次处理一个 token。decode 正好每步 1 个 token，这样算就行；prefill 一次有几千个 token，一个一个来要排队几千步。同一个式子还有另外两种算法，都拿 R0 的 3 个 token 算。

**1、逐 token 递推。** 就是第 1 节那张图：3 个 token 走 3 步，输出 (1, 0)、(0, 2)、(6.25, 3)。

**2、整段矩阵。** 把递推展开，$$o_t = \sum_{j \le t} \gamma^{t-j}(q_t^\top k_j)\, v_j$$：每个输出是前面所有 v 的加权和，系数是「q 和 k 的点积」乘「隔了几步就衰减几次」：

![整段矩阵：用一张 T × T 的系数表一次算完](/img/in-post/linear-attention-and-ssm-operators-whole-matrix.svg)

**3、按块。** 折中：把序列切成长 $$C$$ 的块，块内用整段矩阵，块与块之间只传一个状态：

![按块：块内矩阵乘，块间传一个状态](/img/in-post/linear-attention-and-ssm-operators-chunked.svg)

写成式子，第 $$c$$ 块的输出和块末状态是（$$i$$、$$j$$ 是块内序号，从 1 数起）：

$$
o_i = \underbrace{\gamma^{i}\, S_{[c-1]}^\top q_i}_{\text{块间项}} + \underbrace{\sum_{j \le i} \gamma^{i-j} (q_i^\top k_j)\, v_j}_{\text{块内项}},\qquad
S_{[c]} = \gamma^{C} S_{[c-1]} + \sum_{j=1}^{C} \gamma^{C-j} k_j v_j^\top
$$

| 算法 | $$T$$ 个 token 要排队几步 | 中间结果多大 | 能用矩阵乘吗 | 谁用 |
|---|---|---|---|---|
| 逐 token 递推 | $$T$$ | 一个状态 | 不能，都是逐元素乘加 | decode |
| 整段矩阵 | 1 | $$T \times T$$ 的系数表 | 能 | 不直接用，和 attention 一样是 $$O(T^2)$$ |
| 按块 | $$T / C$$ | 每块一张 $$C \times C$$ 的系数表 | 能 | prefill |

表：三种算法的代价

三种算法结果相同，所以能接力：prefill 按块算完，把最后的状态写进这个请求的槽位，decode 从同一个槽位接着走。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
%% 图：prefill 按块扫描与 decode 单步更新读写同一个状态槽位
flowchart TB
    subgraph PF["prefill：一个请求的 T 个 token（按块扫描）"]
        direction LR
        P0["<b>读初始状态</b><br/>• 新请求：全 0<br/>• 续算：从槽位读"]
        P1["<b>块 1</b><br/>• 块内：C × C 的矩阵乘<br/>• 块间：读进入时的状态"]
        P2["<b>块 2 … 块 T/C</b><br/>• 同块 1<br/>• 各块的块内项可以并行"]
        P3["<b>写回槽位</b><br/>• 只写最后一块的末状态"]
        P0 --> P1 -- "块末状态" --> P2 --> P3
    end
    subgraph DC["decode：每步 1 个 token（单步更新）"]
        direction LR
        D0["<b>读槽位</b><br/>• 一个 d_v × d_k 的状态"]
        D1["<b>更新一次</b><br/>• 衰减、写差额、读出<br/>• 逐元素运算，没有矩阵乘"]
        D2["<b>原地写回</b><br/>• 旧状态被覆盖"]
        D0 --> D1 --> D2
    end
    PF -. "下一步从同一个槽位接着走" .-> DC
```

**说明**：

- decode 每个请求只有 1 个 token，按块没有意义，单步 kernel 一次把「读状态、更新、写回」做完；
- 两套 kernel 读写的是同一个状态槽位，所以一个请求可以先 prefill、再 decode，也可以在 [chunked prefill](# "tip: 把一个长 prompt 的 prefill 切成几段，分几步做完，每步和别的请求的 decode 拼成一个 batch。") 时分几段 prefill，每段从槽位读出上一段留下的状态。

GDN 的块内多一步：每个 token 写进状态的 $$u_i$$ 要先减旧值，旧值里又有块内前面的 token 刚写的，所以整块的 $$u$$ 满足一个 $$C \times C$$ 的下三角方程组（推导见[《长上下文的成本与结构手段》的「同一个算式的三种算法」](/long-context-cost-and-structural-remedies.html#4-同一个算式的三种算法递归并行分块)一节）。[第三章第 2 节](#2-一块之内解一个方程组)先用两个 token 手算，再写成代码。

按块算法有一个前提：**一个 head 的所有通道共用同一份衰减**，块内才能只算一张系数表，用矩阵乘一次做完。线性注意力、GDN、Mamba2 一个 head 在一个 token 上只有一个衰减系数，都满足。Mamba2 的前身 Mamba-1 每个通道的衰减各不相同，要换一种并行办法，见[附录第 1 节](#1-mamba-1为什么不能按块并行)。

## 三、自己写 prefill：按块

一个 head 的 q、k 是 `[T, d_k]`，v 是 `[T, d_v]`，门控 `g`（log 空间的衰减）、`beta` 是 `[T]`，状态按 $$[d_k, d_v]$$ 存。前五节只用 PyTorch，在 CPU 上跑；第 6 节写成 Triton。

### 1. 参考答案：逐 token 递推

```python title="GDN 的逐 token 递推（delta=False 时就是带衰减的线性注意力）"
def recurrent(q, k, v, g, beta, S0, delta=True):
    """逐 token 递推。q、k: [T, dk]，v: [T, dv]，g、beta: [T]，S0: [dk, dv]。"""
    S = S0.clone()
    out = []
    for t in range(q.shape[0]):
        alpha = torch.exp(g[t])
        S = alpha * S                                   # 先遗忘
        if delta:
            # !ref rec-u
            u = beta[t] * (v[t] - S.T @ k[t])           # 只写「新值 - 旧值」
        else:
            u = v[t]                                    # 线性注意力 / Mamba2：直接写
        S = S + torch.outer(k[t], u)
        out.append(S.T @ q[t])
    return torch.stack(out), S
```

这就是第二章第 2 节的三个式子。[算 $$u$$ 的这一行](#rec-u)用的 `S` 已经乘过 $$\alpha_t$$，所以减去的是 $$\alpha_t S_{t-1}^\top k_t$$，和 vLLM 的 kernel 先 `b_h *= exp(b_g)` 再 `b_v -= …` 的顺序一致。

`delta=False` 时就是第二章第 1 节那张图里的三步。

后面每写一种更快的算法，都和它比。

### 2. 一块之内：解一个方程组

#### 2.1 两个 token 手算一遍

GDN 每个 token 写进状态的是 $$u$$（新值减旧值），旧值要从状态里读，状态里又有前一个 token 刚写进去的。看起来只能一个一个来。取一个最小的例子：$$d_k = 2$$、$$d_v = 1$$，每个 token 衰减 0.5，$$\beta = 1$$，初始状态全 0，

- t0：$$k_0 = (1, 0)$$，$$v_0 = 10$$；
- t1：$$k_1 = (0.6, 0.8)$$，$$v_1 = 20$$。

**逐 token 算**：

1. t0：状态是 0，旧值是 0，$$u_0 = 10 - 0 = 10$$，写入后状态是 (10, 0)；
2. t1：状态先衰减成 (5, 0)，沿 $$k_1$$ 读出旧值 $$5 \times 0.6 + 0 \times 0.8 = 3$$，$$u_1 = 20 - 3 = 17$$。

**换一个看法**：t1 读到的 3，全部来自 t0 写进去的 $$u_0$$。$$u_0$$ 传到 t1 要乘两个数，一个是衰减 0.5，一个是两个 key 的点积 $$k_1^\top k_0 = 0.6$$，合起来 0.3。于是

$$
u_0 = 10,\qquad u_1 = 20 - 0.3\,u_0 \;\Longleftrightarrow\; 0.3\,u_0 + u_1 = 20
$$

两个 token 就是两个方程。系数 0.3 只由 k 和衰减决定，**不用等 $$u_0$$ 算出来就能知道**，所以整块的系数可以先用矩阵乘一次算好，再解这个方程组：

![一块两个 token：逐 token 算和解方程组得到同样的 u](/img/in-post/linear-attention-and-ssm-prefill-and-decode-kernels-two-token-solve.svg)

线性注意力和 Mamba2 没有「减旧值」，写进去的就是 $$v$$，这一步不用做。

#### 2.2 一般形式

一块有 $$n$$ 个 token，块起点的状态是 $$S_0$$。记三个量：

- $$G_i = \sum_{j \le i} g_j$$：块内累计的 log 衰减；
- $$\gamma_i = e^{G_i}$$：块起点的状态衰减到第 $$i$$ 个 token 时乘的系数；
- $$\Gamma_{ij} = \gamma_i / \gamma_j$$：第 $$j$$ 个 token 写进去的东西衰减到第 $$i$$ 个 token 时乘的系数。

第 $$i$$ 个 token 读到的旧值有两个来源：块起点的状态，和块内前面各个 token 写进去的 $$u_j$$。把后者移到左边：

$$
u_i + \sum_{j<i} \underbrace{\beta_i\, \Gamma_{ij}\,(k_i^\top k_j)}_{M_{ij}}\, u_j = \beta_i\big(v_i - \gamma_i\, S_0^\top k_i\big)
$$

写成矩阵就是 $$(I + M)\,U = R$$：

- $$I + M$$ 是下三角、对角线为 1 的矩阵，手算里就是 [[1, 0], [0.3, 1]]；
- $$R$$ 只和块起点的状态有关，手算里 $$S_0 = 0$$，$$R$$ 就是 (10, 20)。

#### 2.3 写成代码

一块的计算分四步：算系数，解出 $$U$$，算两项输出，把块末状态递给下一块。对照第二章第 5 节「按块」那张图看。

```python title="一块的计算：解下三角方程组，再算块间项和块内项"
def chunk_forward(q, k, v, g, beta, S0, delta=True):
    """一块：块内全是矩阵运算，只读块起点的状态 S0，返回输出和块末的状态。"""
    n = q.shape[0]
    G = torch.cumsum(g, 0)                               # log 累计衰减，gamma_i = exp(G_i)
    gam = torch.exp(G)
    causal = torch.ones(n, n, dtype=torch.bool).tril()   # j <= i 为 True
    # Gam[i, j] = gamma_i / gamma_j；j > i 处先填 -inf，取指数后为 0
    # !ref ch-gam
    Gam = (G[:, None] - G[None, :]).masked_fill(~causal, float("-inf")).exp()
    if delta:
        # (I + M) U = R：下三角方程组，M 是块内 token 两两之间 k 的相似度
        # !ref ch-m +1
        M = (beta[:, None] * Gam * (k @ k.T)).tril(-1)
        R = beta[:, None] * (v - gam[:, None] * (k @ S0))
        # !ref ch-solve +1
        U = torch.linalg.solve_triangular(torch.eye(n, dtype=q.dtype) + M, R,
                                          upper=False, unitriangular=True)
    else:
        U = v
    # !ref ch-out
    out = gam[:, None] * (q @ S0) + ((q @ k.T) * Gam) @ U   # 块间项 + 块内项
    # !ref ch-state
    S_end = gam[-1] * S0 + k.T @ (torch.exp(G[-1] - G)[:, None] * U)
    return out, S_end


def chunked(q, k, v, g, beta, S0, C=4, delta=True):
    """按块扫描：块与块之间只传一个 [dk, dv] 的状态。"""
    S = S0
    outs = []
    for s in range(0, q.shape[0], C):
        # !ref ch-loop +1
        o, S = chunk_forward(q[s:s + C], k[s:s + C], v[s:s + C],
                             g[s:s + C], beta[s:s + C], S, delta)
        outs.append(o)
    return torch.cat(outs), S
```

**说明**：

- [`Gam`](#ch-gam) 是块内两两之间的衰减比 $$\Gamma_{ij}$$，只有 $$j \le i$$ 有意义。`j > i` 的位置先填成 $$-\infty$$ 再取指数，得到的是精确的 0；反过来先取指数再乘掩码，块长 64 时会出 NaN，见[第 4 节](#4-块内衰减比先掩码再取指数)；
- [`M` 和 `R`](#ch-m) 是上面方程组的左右两边。`k @ k.T` 是块内 key 两两的内积，乘上衰减比 `Gam`、`beta`，`tril(-1)` 只留严格下三角；
- [`solve_triangular`](#ch-solve) 解出整块的 $$U$$。$$U$$ 就是这一块里每个 token 真正写进状态的值；
- [输出](#ch-out)是块间项（用 $$q$$ 读块起点的状态，乘衰减 $$\gamma_i$$）加块内项（一个下三角的 $$n \times n$$ 矩阵乘 $$U$$），和第二章第 5 节的式子同形，只是 $$v$$ 换成了 $$U$$；
- [块末状态](#ch-state)是起点状态衰减到块末，再加上每个 token 写进去的 $$k_j u_j^\top$$ 衰减到块末；
- [外层循环](#ch-loop)是唯一串行的地方：块 $$c$$ 要等块 $$c-1$$ 的末状态。

`delta=False` 时 `U = v`，这就是带衰减的线性注意力的按块算法，Mamba2 也走这条路。

### 3. 和逐 token 对得上

```python title="随机输入下，逐 token 递推与几种块长的按块算法对照"
def make_inputs(T, dk, dv, dtype):
    q = torch.randn(T, dk, dtype=dtype) * dk ** -0.5
    k = torch.nn.functional.normalize(torch.randn(T, dk, dtype=dtype), dim=-1)
    v = torch.randn(T, dv, dtype=dtype)
    g = torch.nn.functional.logsigmoid(torch.randn(T, dtype=dtype))   # g < 0
    beta = torch.sigmoid(torch.randn(T, dtype=dtype))
    return q, k, v, g, beta


torch.manual_seed(0)
T, dk, dv = 10, 8, 8
for dtype in (torch.float64, torch.float32):
    q, k, v, g, beta = make_inputs(T, dk, dv, dtype)
    S0 = torch.zeros(dk, dv, dtype=dtype)
    o_rec, S_rec = recurrent(q, k, v, g, beta, S0)
    for C in (1, 4, 16):
        o_chk, S_chk = chunked(q, k, v, g, beta, S0, C=C)
        print(f"{str(dtype):14s} 块长 {C:2d}: 输出最大差 {(o_rec - o_chk).abs().max().item():.2e}"
              f"  末状态最大差 {(S_rec - S_chk).abs().max().item():.2e}")
```

`make_inputs` 按 GDN 的取值范围造输入：k 做 L2 归一化，`g = logsigmoid(·)` 小于 0，`beta = sigmoid(·)` 落在 0 到 1。

```text title="PyTorch 2.2.2 CPU 上的输出"
torch.float64  块长  1: 输出最大差 1.11e-16  末状态最大差 0.00e+00
torch.float64  块长  4: 输出最大差 2.22e-16  末状态最大差 1.11e-16
torch.float64  块长 16: 输出最大差 2.78e-16  末状态最大差 1.11e-16
torch.float32  块长  1: 输出最大差 1.19e-07  末状态最大差 2.98e-08
torch.float32  块长  4: 输出最大差 1.19e-07  末状态最大差 5.96e-08
torch.float32  块长 16: 输出最大差 2.38e-07  末状态最大差 5.96e-08
```

**说明**：

- 块长 1 就是逐 token 递推，块长 16 大于 $$T = 10$$，整段是一块，就是一次性矩阵形式；差都在各自精度的舍入误差内；
- float32 下的差在 $$10^{-7}$$ 量级。真实 kernel 用 bf16 输入、fp32 累加，块内矩阵乘和逐步更新的舍入顺序不同，差会大得多，v0.35.0 的测试因此给 bf16 另定一档更宽的容忍度。

同一套代码跑 Mamba2：按第二章第 3 节的表，把 `C`、`B`、`dt * x` 当成 q、k、v，`A * dt` 当成 `g`，`delta=False`，和按 Mamba2 原式写的递推比：

```python title="Mamba2 当成不带 delta 修正的线性注意力"
P, N = 4, 8                                           # head_dim、d_state
x = torch.randn(T, P, dtype=torch.float64)
B = torch.randn(T, N, dtype=torch.float64)
Cm = torch.randn(T, N, dtype=torch.float64)
dt = torch.nn.functional.softplus(torch.randn(T, dtype=torch.float64))
A = -torch.rand((), dtype=torch.float64)              # 每个 head 一个负数
h = torch.zeros(P, N, dtype=torch.float64)            # Mamba2 的状态按 [P, N] 存
y_ref = []
for t in range(T):
    h = torch.exp(A * dt[t]) * h + dt[t] * torch.outer(x[t], B[t])
    y_ref.append(h @ Cm[t])
y_ref = torch.stack(y_ref)
y_chk, _ = chunked(Cm, B, dt[:, None] * x, A * dt, torch.ones(T, dtype=torch.float64),
                   torch.zeros(N, P, dtype=torch.float64), C=4, delta=False)
print(f"Mamba2 递推 与 按块线性注意力：输出最大差 {(y_ref - y_chk).abs().max().item():.2e}")
```

```text title="PyTorch 2.2.2 CPU 上的输出"
Mamba2 递推 与 按块线性注意力：输出最大差 1.78e-15
```

### 4. 块内衰减比：先掩码，再取指数

`Gam` 里 $$j > i$$ 的那一半用不上，去掉它的顺序有讲究。$$g_t < 0$$，累计的 $$G$$ 一路变小，所以右上角的 $$G_i - G_j$$ 是**正数**，取指数得到大于 1 的数，块越长、衰减越强就越大：

![块内衰减：先取指数会出 NaN，先掩码不会](/img/in-post/linear-attention-and-ssm-operators-mask-then-exp.svg)

**说明**：

- 图里为了只画 4 × 4，把衰减取得很强（$$g = -30$$）。真实的块长是 64，每个 token $$g = -2$$（$$\alpha = e^{-2} \approx 0.135$$）就会出同样的问题：右上角是 $$e^{63 \times 2} = e^{126}$$，而 fp32 的 `exp` 在指数超过 88.72 时上溢成 inf；
- **先取指数再乘 0/1 掩码**：inf × 0 是 NaN，输出坏掉；
- **先掩码再取指数**：右上角填 $$-\infty$$，取指数后是精确的 0，后面乘什么都还是 0；
- 写 Triton kernel 时也可以先取指数，再用 `tl.where` **选**掉右上角（选择不做乘法），FLA 就是这样；不能用乘以 0/1 掩码代替选择。

块长 64 的实验、反向时的问题、FLA 和 SSD 两种 kernel 写法的源码，在[附录第 2 节](#2-先取指数为什么出-nan实验与两种-kernel-写法)。

### 5. 把块起点状态拆出方程组：u 和 w

#### 5.1 为什么要拆

第 2 节的右端项 $$R$$ 里有块起点状态 $$S_0$$，所以第 $$c$$ 块的方程组要等第 $$c-1$$ 块算完才能解，解方程这一步也得排队。

![把进来的状态拆出方程组：排队的部分变短](/img/in-post/linear-attention-and-ssm-operators-split-u-w.svg)

左边的 $$(I + M)$$ 只和本块的 $$k$$、$$g$$、$$\beta$$ 有关，方程又是线性的，可以把右端项拆成两半分别解：

$$
U = (I + M)^{-1}\beta\,(v - \gamma\, k S_0) = \underbrace{(I + M)^{-1}\beta v}_{u} - \underbrace{(I + M)^{-1}\beta\gamma k}_{w}\; S_0
$$

- **第一遍，各块同时算**：$$u$$ 是 $$[n, d_v]$$，$$w$$ 是 $$[n, d_k]$$，两个都与 $$S_0$$ 无关；
- **第二遍，沿块排队**：状态到了，只做 $$U = u - w S$$ 这一次 $$[n, d_k] \times [d_k, d_v]$$ 的矩阵乘，再更新状态。

这个拆法叫 [WY 表示](# "tip: 把若干个 Householder 型的秩一更新的连乘，写成单位阵减一个低秩矩阵乘积的形式，这样一串更新可以一次用矩阵乘做完。")，来自 [DeltaNet 的并行化论文](https://arxiv.org/abs/2406.06484)。

#### 5.2 还是那两个 token

$$I + M$$ 仍是 [[1, 0], [0.3, 1]]，两个右端项各解一次：

- $$u$$：右端 $$\beta v = (10, 20)$$，解出 (10, 17)；
- $$w$$：右端 $$\beta\gamma k$$，第 0 行是 $$0.5 \times (1, 0) = (0.5, 0)$$，第 1 行是 $$0.25 \times (0.6, 0.8) = (0.15, 0.2)$$。第 1 行减去 0.3 乘第 0 行，得 (0, 0.2)。

![u、w 只解一次，换一个初始状态只重做一次乘法和减法](/img/in-post/linear-attention-and-ssm-prefill-and-decode-kernels-u-w-two-token.svg)

- 初始状态全 0：$$wS = (0, 0)$$，$$U = u = (10, 17)$$，就是第 2 节的结果；
- 初始状态是 (4, 10)（前一块留下的）：$$wS = (0.5 \times 4,\; 0.2 \times 10) = (2, 2)$$，$$U = (8, 15)$$。逐 token 核对：t0 时状态衰减成 (2, 5)，旧值 2，$$u_0 = 10 - 2 = 8$$，状态变成 (10, 5)；t1 时衰减成 (5, 2.5)，旧值 $$5 \times 0.6 + 2.5 \times 0.8 = 5$$，$$u_1 = 20 - 5 = 15$$。

$$u$$、$$w$$ 一直没有重算。

#### 5.3 写成代码

```python title="先并行算各块的 u、w，再沿块串行做 U = u − wS"
def chunk_u_w(k, v, g, beta):
    """与块起点状态无关的部分：u = (I+M)^-1 beta v，w = (I+M)^-1 beta gamma k。"""
    n = k.shape[0]
    G = torch.cumsum(g, 0)
    causal = torch.ones(n, n, dtype=torch.bool).tril()
    Gam = (G[:, None] - G[None, :]).masked_fill(~causal, float("-inf")).exp()
    A = torch.eye(n, dtype=k.dtype) + (beta[:, None] * Gam * (k @ k.T)).tril(-1)
    u = torch.linalg.solve_triangular(A, beta[:, None] * v,
                                      upper=False, unitriangular=True)
    w = torch.linalg.solve_triangular(A, (beta * torch.exp(G))[:, None] * k,
                                      upper=False, unitriangular=True)
    return u, w


T, C = 10, 4
q, k, v, g, beta = make_inputs(T, dk, dv, torch.float64)
# 非零的初始状态（续算）
S0 = torch.randn(dk, dv, dtype=torch.float64)
# !ref uw-par +1
uw = [chunk_u_w(k[s:s + C], v[s:s + C], g[s:s + C], beta[s:s + C])
      for s in range(0, T, C)]
S = S0
for c, s in enumerate(range(0, T, C)):
    u, w = uw[c]
    # !ref uw-ser
    U = u - w @ S
    G = torch.cumsum(g[s:s + C], 0)
    S = torch.exp(G[-1]) * S + k[s:s + C].T @ (torch.exp(G[-1] - G)[:, None] * U)
_, S_rec = recurrent(q, k, v, g, beta, S0)
_, S_chk = chunked(q, k, v, g, beta, S0, C=C)
print(f"u、w 两遍 与 递推：末状态最大差 {(S - S_rec).abs().max().item():.2e}"
      f"  与 chunked：{(S - S_chk).abs().max().item():.2e}")
```

```text title="PyTorch 2.2.2 CPU 上的输出"
u、w 两遍 与 递推：末状态最大差 1.11e-16  与 chunked：1.11e-16
```

**说明**：

- [第一遍](#uw-par)对每块各解两次三角方程组，块与块之间没有依赖；
- [第二遍](#uw-ser)是唯一串行的循环，每块只做一次矩阵乘加一次状态更新，不再解方程；
- 初始状态取了随机的非零值，相当于 chunked prefill 的续算，验证的正是 $$S_0$$ 拆得对不对。

### 6. Triton 版：三个 kernel

#### 6.1 怎样分工

上一节的两遍，加上算输出，正好是三个 kernel。用一个 40 token 的请求、块长 16（切成 16 + 16 + 8）看它们各开哪些 [program](# "tip: Triton 里 GPU 并行执行的单位：每个 program 跑同一份 kernel 代码，用自己的编号决定处理哪一块数据。")：

![三个 kernel 各开哪些 program：只有中间一个沿块排队](/img/in-post/linear-attention-and-ssm-prefill-and-decode-kernels-triton-prefill-programs.svg)

| kernel | 一个 program 负责 | 读 | 写 | 块与块之间 |
|---|---|---|---|---|
| `gdn_uw_kernel` | 一块 × 一个 value head | k、v、g、β | G、u、w | 同时算 |
| `gdn_chain_kernel` | $$d_v$$ 方向的一段 × 一个 value head，走完所有块 | k、G、u、w、槽位里的状态 | U、每块开始时的状态 h、末状态写回槽位 | **排队** |
| `gdn_out_kernel` | 一段 × 一块 × 一个 value head | q、k、G、U、h | 输出 o | 同时算 |

表：最小 GDN prefill 的三个 kernel

**说明**：

- 中间那个 kernel 每走到一块，先把这时的状态存进 `h[c]`。有了 `h`，第三个 kernel 的每块都能直接拿到自己开始时的状态，不用再排队；
- 中间那个 kernel 按 $$d_v$$ 方向切段：状态按 $$[d_v, d_k]$$ 存（和 vLLM 一样，是公式里 $$S$$ 的转置），$$U = u - wS$$ 里 $$d_v$$ 的每一列各算各的，切开互不影响。

Triton 里 program、`tl.arange`、带掩码的 `tl.load` / `tl.store` 是什么，见《GPU Kernel 工程》的[《Triton——块级编程与编译器的边界》的「四个原语」](/triton-block-level-programming.html#2-四个原语program_idarangeloadstoremask)一节。

#### 6.2 第一个 kernel：在块内解方程组

```python title="triton_gdn_prefill.py：gdn_uw_kernel，各块同时解方程组"
@triton.jit
def gdn_uw_kernel(
    k, v, g, beta,         # k：[T, H, K]；v：[T, HV, V]；g、beta：[T, HV]
    G, u, w,               # 输出：[T, HV]、[T, HV, V]、[T, HV, K]
    T,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    C: tl.constexpr, BK: tl.constexpr, BVF: tl.constexpr,
):
    i_c = tl.program_id(0)                 # 第几块
    i_hv = tl.program_id(1)
    i_h = i_hv // (HV // H)
    o_c = tl.arange(0, C)                  # 块内序号
    o_t = i_c * C + o_c                    # 绝对位置
    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BVF)
    # !ref pf-mask +2
    m_t = o_t < T
    m_tk = m_t[:, None] & (o_k < K)[None, :]
    m_tv = m_t[:, None] & (o_v < V)[None, :]

    b_k = tl.load(k + (o_t[:, None] * H + i_h) * K + o_k[None, :], mask=m_tk, other=0).to(tl.float32)
    b_v = tl.load(v + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], mask=m_tv, other=0).to(tl.float32)
    b_g = tl.load(g + o_t * HV + i_hv, mask=m_t, other=0).to(tl.float32)
    b_beta = tl.load(beta + o_t * HV + i_hv, mask=m_t, other=0).to(tl.float32)

    b_G = tl.cumsum(b_g, 0)                                       # 块内累计 log 衰减
    # !ref pf-m +2
    strict = o_c[:, None] > o_c[None, :]                          # 严格下三角
    b_Gam = tl.where(strict, tl.exp(b_G[:, None] - b_G[None, :]), 0.0)
    b_M = b_beta[:, None] * b_Gam * tl.dot(b_k, tl.trans(b_k))    # [C, C]

    b_u = b_beta[:, None] * b_v                                   # 两个右端项，都与状态无关
    b_w = (b_beta * tl.exp(b_G))[:, None] * b_k
    # !ref pf-solve +5
    for j in range(C):                                            # 前代：第 j 行已定，从后面各行减掉它的贡献
        m_j = tl.sum(tl.where(o_c[None, :] == j, b_M, 0.0), 1)    # M 的第 j 列
        u_j = tl.sum(tl.where(o_c[:, None] == j, b_u, 0.0), 0)
        w_j = tl.sum(tl.where(o_c[:, None] == j, b_w, 0.0), 0)
        b_u -= m_j[:, None] * u_j[None, :]
        b_w -= m_j[:, None] * w_j[None, :]

    tl.store(G + o_t * HV + i_hv, b_G, mask=m_t)
    tl.store(u + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], b_u, mask=m_tv)
    tl.store(w + (o_t[:, None] * HV + i_hv) * K + o_k[None, :], b_w, mask=m_tk)
```

**说明**：

- [掩码](#pf-mask)：最后一块只有 8 个 token，块长还是 16，`m_t` 挡住越界的行；读进来是 0，后面算出的也是 0；
- [系数矩阵](#pf-m)：`k` 和自己的转置做一次 `tl.dot`，得到 `[C, C]` 的点积表，乘上衰减比和 β。右上角用 `tl.where` 选掉，不用乘法；
- [前代](#pf-solve)：下三角、对角线为 1 的方程组从上往下解。第 `j` 行此刻已经定了，把它乘系数，从后面各行减掉。手算里 `j = 0` 时做的就是 $$20 - 0.3 \times 10 = 17$$。`u`、`w` 共用一个 `M`，一起解；
- Triton 的寄存器张量不能按变量下标取一行，所以取第 `j` 行写成「选出这一行、其余置 0，再求和」。

#### 6.3 第二个 kernel：沿块传状态

```python title="triton_gdn_prefill.py：gdn_chain_kernel，一个 program 走完所有块"
@triton.jit
def gdn_chain_kernel(
    k, G, u, w,
    U, h,                  # 输出：[T, HV, V]；[NC, HV, V, K]，每块开始时的状态
    state, slot, stride_slot,
    T,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    C: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):
    i_v = tl.program_id(0)                 # V 方向第几段
    i_hv = tl.program_id(1)
    i_h = i_hv // (HV // H)
    o_c = tl.arange(0, C)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_vk = (o_v < V)[:, None] & (o_k < K)[None, :]
    off_vk = i_hv * V * K + o_v[:, None] * K + o_k[None, :]

    p_state = state + slot * stride_slot + off_vk
    b_h = tl.load(p_state, mask=m_vk, other=0).to(tl.float32)     # [BV, BK]
    # !ref pf-loop
    for i_c in range(tl.cdiv(T, C)):                              # 唯一串行的循环：每块一步
        # !ref pf-h
        tl.store(h + i_c * HV * V * K + off_vk, b_h, mask=m_vk)   # 记下这一块开始时的状态
        o_t = i_c * C + o_c
        m_t = o_t < T
        m_tk = m_t[:, None] & (o_k < K)[None, :]
        m_tv = m_t[:, None] & (o_v < V)[None, :]
        b_w = tl.load(w + (o_t[:, None] * HV + i_hv) * K + o_k[None, :], mask=m_tk, other=0)
        b_u = tl.load(u + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], mask=m_tv, other=0)
        # !ref pf-u
        b_U = b_u - tl.dot(b_w, tl.trans(b_h))                    # U = u - w S
        tl.store(U + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], b_U, mask=m_tv)

        last = tl.minimum((i_c + 1) * C, T) - 1                   # 这一块的最后一个 token
        g_last = tl.load(G + last * HV + i_hv)
        b_G = tl.load(G + o_t * HV + i_hv, mask=m_t, other=0)
        b_dec = tl.where(m_t, tl.exp(g_last - b_G), 0.0)          # 每个 token 的写入衰减到块末
        b_k = tl.load(k + (o_t[:, None] * H + i_h) * K + o_k[None, :], mask=m_tk, other=0).to(tl.float32)
        # !ref pf-upd
        b_h = tl.exp(g_last) * b_h + tl.dot(tl.trans(b_U * b_dec[:, None]), b_k)
    # !ref pf-store
    tl.store(p_state, b_h.to(p_state.dtype.element_ty), mask=m_vk)  # 末状态写回槽位
```

**说明**：

- [循环](#pf-loop)是整个 prefill 里唯一排队的地方：40 个 token 走 3 步，不是 40 步；
- [先存后改](#pf-h)：进入第 `c` 块时先把状态写进 `h[c]`，再更新；
- [这一行](#pf-u)就是 $$U = u - wS$$。状态按 $$[d_v, d_k]$$ 存，所以转置一下；
- [更新](#pf-upd)和 `chunk_forward` 的最后一行相同：旧状态衰减到块末，加上每个 token 写入的内容衰减到块末；
- 走完最后一块，[末状态写回槽位](#pf-store)，decode 从这里接着走。

#### 6.4 第三个 kernel：算输出

读入的写法和前两个相同，下面从计算开始：

```python title="triton_gdn_prefill.py：gdn_out_kernel（节选：读入之后）"
# !ref pf-inter
b_o = tl.exp(b_G)[:, None] * tl.dot(b_q, tl.trans(b_h))
# !ref pf-intra +2
causal = o_c[:, None] >= o_c[None, :]
b_A = tl.where(causal, tl.dot(b_q, tl.trans(b_k)) * tl.exp(b_G[:, None] - b_G[None, :]), 0.0)
b_o += tl.dot(b_A, b_U)                                       # 块内项
tl.store(o + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_tv)
```

[块间项](#pf-inter)用 q 读自己这块开始时的状态，[块内项](#pf-intra)是一张下三角的系数表乘 `U`。启动函数把三个 kernel 依次调一遍：

```python title="triton_gdn_prefill.py：gdn_prefill，依次启动三个 kernel"
def gdn_prefill(q, k, v, g, beta, state, slot, C=16, BV=16):
    """一个请求的 T 个 token：读 state[slot] 当初始状态，算完把末状态写回 state[slot]。"""
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    NC, NV = triton.cdiv(T, C), triton.cdiv(V, BV)
    BK, BVF = triton.next_power_of_2(K), triton.next_power_of_2(V)
    f32 = dict(dtype=torch.float32, device=q.device)
    G = torch.empty(T, HV, **f32)
    u, U = torch.empty(T, HV, V, **f32), torch.empty(T, HV, V, **f32)
    w = torch.empty(T, HV, K, **f32)
    h = torch.empty(NC, HV, V, K, **f32)
    o = torch.empty_like(v)
    dims = dict(H=H, HV=HV, K=K, V=V, C=C, BK=BK)
    gdn_uw_kernel[(NC, HV)](k, v, g, beta, G, u, w, T, BVF=BVF, **dims)
    gdn_chain_kernel[(NV, HV)](k, G, u, w, U, h, state, slot, state.stride(0), T, BV=BV, **dims)
    gdn_out_kernel[(NV, NC * HV)](q, k, G, U, h, o, T, BV=BV, **dims)
    return o, h
```

#### 6.5 对拍

参考答案还是第 1 节的 `recurrent`。取 2 个 key head、4 个 value head、$$d_k = 20$$、$$d_v = 24$$（都不是 2 的幂），槽位 2 里先放一份非零的状态，跑 40 个 token 的 prefill：

```text title="triton_gdn_prefill.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.2.2 CPU、Triton 3.8.0）"
设备 cpu；40 个 token，块长 16，切成 3 块；h 的形状 (3, 4, 24, 20)
一次 prefill 对逐 token 递推：输出最大差 2.68e-07，末状态最大差 1.19e-07
  h[0] 对递推走完  0 个 token 的状态：最大差 0.00e+00
  h[1] 对递推走完 16 个 token 的状态：最大差 2.09e-07
  h[2] 对递推走完 32 个 token 的状态：最大差 3.58e-07
别的槽位 [0, 1, 3] 原样未动：True
接着 decode 2 步（同一个槽位）：输出最大差 4.47e-08
分 23 + 17 两段 prefill：输出最大差 2.68e-07，末状态最大差 1.19e-07
```

除了输出和末状态，还查了三件事：

- 每块开始时的状态 `h` 等于递推走到那里的状态；
- 用第四章的 decode kernel 从同一个槽位接着走，结果和一口气递推一致；
- 分两段 prefill 和一次做完一致，第二段是从槽位里读初始状态的。

> [!NOTE] 解释器只验证数值
>
> `TRITON_INTERPRET=1` 时，Triton 在 CPU 上逐个 program 执行 kernel，不编译成 GPU 代码。它能查出算错、越界、掩码漏写，看不出速度，也查不出只在编译时才报的错。

#### 6.6 和 FLA 的真实 kernel 差在哪

| 对比项 | 本节 | FLA（vLLM v0.35.0） |
|---|---|---|
| 一次几个请求 | 1 个 | 变长 batch，`chunk_indices` 记每块属于哪个请求 |
| 块长 | 16 | 64 |
| 解方程组 | 逐行前代 | 先求 $$(I + M)^{-1}$$：16 × 16 的对角小块逐行求逆，再用矩阵乘拼到 64 × 64，之后 u、w 各是一次矩阵乘 |
| 分成几个 kernel | 3 个 | 6 步，前四步对应这里的第一个 |
| 中间结果 | 全部 fp32 | u、w、h 按 q、k、v 的类型存（bf16） |

表：最小 prefill 与 FLA 分块 kernel 的差别

块长 64 时逐行前代要走 64 步，每步只做逐元素乘加；先求逆再相乘，大部分工作变成矩阵乘，能用上 [Tensor Core](# "tip: NVIDIA GPU 上专做小矩阵乘加的硬件单元，只接矩阵乘，逐元素运算用不上它。")。六步各做什么见[第五章第 2 节](#2-prefillfla-的六步)。

## 四、自己写 decode：一步

### 1. 读槽位、更新、写回

引擎里的状态不是一个个单独的张量，而是一个大张量按请求分槽位：`state_pool[slot]` 是一个请求的状态。decode 一步从槽位读出状态，更新一次，再原地写回：

![状态按槽位存放：decode 读一次写一次，prefill 只写末状态](/img/in-post/linear-attention-and-ssm-operators-state-slots.svg)

和 KV cache 的差别在槽位 3：R1 已经算了 7 个 token，仍然只占这一格。写成代码：

```python title="decode 一步：从槽位读状态，更新一次，原地写回（recurrent 见第三章第 1 节）"
def decode_step(state_pool, slot, q, k, v, g, beta, delta=True):
    S = state_pool[slot]
    o, S_new = recurrent(q[None], k[None], v[None], g[None], beta[None], S, delta)
    state_pool[slot] = S_new                             # 覆盖写：旧状态没了
    return o[0]
```

把一个 10 token 的请求拆成「prefill 7 个（按块，块长 4）+ decode 3 步」，和一口气递推 10 步比：

```python title="prefill 7 个 token 写进槽位 2，再 decode 3 步"
pool = torch.zeros(4, dk, dv)                        # 4 个槽位，0 号留作空槽
slot = 2
o_pre, pool[slot] = chunked(q[:7], k[:7], v[:7], g[:7], beta[:7], pool[slot], C=4)
o_dec = torch.stack([decode_step(pool, slot, q[t], k[t], v[t], g[t], beta[t])
                     for t in range(7, 10)])
o_ref, S_ref = recurrent(q, k, v, g, beta, torch.zeros(dk, dv))
```

```text title="PyTorch 2.2.2 CPU 上的输出"
prefill 7 + decode 3 与递推 10 步：输出最大差 5.96e-08  槽位里的状态最大差 2.98e-08
```

这里的「0 号留作空槽」和 vLLM 一致：块号 0 是空块（`NULL_BLOCK_ID`），[CUDA Graph](# "tip: CUDA 的一个功能：把一串 kernel 调用连同它们的参数录下来，之后一次提交重放。只录了几档 batch 大小，真实 batch 要补齐到最近的一档。") 补齐出来的行都指向它，单步 kernel 读到 0 号直接返回。

### 2. 写成 Triton kernel

#### 2.1 要解决什么，怎样分工

`decode_step` 搬到 GPU 上，算的东西不变，难在数据怎么找、怎么分：

1. **按槽位找状态**：一个 batch 里各请求的状态散在大张量的不同槽位里，kernel 拿 `state_indices` 查自己的槽位；补齐的行指向 0 号空块，要早退，不碰任何状态；
2. **状态块一直留在寄存器里**：一步 decode 读写整个状态（Qwen3-Next 一个 GDN 层 1 MiB），每个元素只做几次乘加，耗时取决于搬多少字节。读进来、更新、写回在同一个 program 里一次做完，中间不落显存；
3. **形状不整齐**：`tl.arange` 的长度必须是 2 的幂，$$d_k$$、$$d_v$$ 不是块长的整数倍时，越界的行列靠掩码挡住；
4. **精度**：状态存成 bf16 或 fp32，读进来一律转成 fp32 再算。

**怎么分工。** 状态池按 `[num_slots, HV, V, K]` 连续存放：每个槽位、每个 value head 一个 $$[d_v, d_k]$$ 的矩阵，和 vLLM 的 GDN ssm_state 一样是公式里 $$S$$ 的转置。一个 program 负责（一个请求，一个 value head，$$d_v$$ 方向的一段 `BV` 行），读写这个 head 状态里 `[BV, BK]` 的一块；`BK` 是 $$d_k$$ 向上取的 2 的幂，整个 $$d_k$$ 放进一块。grid 开两维：`(cdiv(V, BV), N × HV)`。Triton 里 program、`tl.arange`、带掩码的 `tl.load` / `tl.store` 是什么，见[《Triton——块级编程与编译器的边界》的「四个原语」](/triton-block-level-programming.html#2-四个原语program_idarangeloadstoremask)一节。

![一个 program 读写的状态块：按 state_indices 找槽位，掩码挡住越界的行列](/img/in-post/linear-attention-and-ssm-operators-triton-decode-tile.svg)

**说明**：

- 这张图用的是下面测试的尺寸，不是 R0–R4：为了看清掩码，$$d_k$$、$$d_v$$ 要取得不整齐。4 个请求、2 个 key head、4 个 value head，$$d_k = 20$$、$$d_v = 24$$，`BK = 32`、`BV = 16`，grid 是 `(2, 16)`，一共 32 个 program；
- 请求 1 指向 0 号空块，它的 8 个 program 只把输出写成 0 就返回；
- 高亮的是 `program_id = (1, 2)`：请求 0、value head 2、$$d_v$$ 方向第 2 段。它的 16 行里只有 8 行（行 16–23）在 $$d_v = 24$$ 以内，32 列里只有 20 列在 $$d_k = 20$$ 以内，其余靠掩码不读不写。

#### 2.2 代码

```python title="最小的 GDN decode Triton kernel：按槽位读状态、走一步递推、原地写回"
@triton.jit
def gdn_decode_kernel(
    q, k, v, g, beta,      # q、k：[N, H, K]；v：[N, HV, V]；g、beta：[N, HV]
    o,                     # [N, HV, V]
    state,                 # [num_slots, HV, V, K]，原地读写
    state_indices,         # [N]：每个请求的槽位号
    stride_slot,           # state.stride(0) = HV * V * K
    H: tl.constexpr, HV: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
):
    # !ref tri-pid +4
    i_v = tl.program_id(0)                 # V 方向第几段
    i_nh = tl.program_id(1)                # 请求 × value head
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)                # GQA：HV // H 个 value head 共用一个 key head

    # !ref tri-mask +4
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    p_o = o + (i_n * HV + i_hv) * V + o_v

    # !ref tri-slot +4
    slot = tl.load(state_indices + i_n).to(tl.int64)
    if slot <= 0:                          # 空槽位：输出写 0，不读写状态
        zero = tl.zeros([BV], dtype=tl.float32)
        tl.store(p_o, zero.to(p_o.dtype.element_ty), mask=mask_v)
        return

    # !ref tri-ptr +1
    p_h = state + slot * stride_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h, mask=mask_h, other=0).to(tl.float32)          # [BV, BK]
    off_qk = (i_n * H + i_h) * K + o_k
    b_q = tl.load(q + off_qk, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(k + off_qk, mask=mask_k, other=0).to(tl.float32)
    off_v = (i_n * HV + i_hv) * V + o_v
    b_v = tl.load(v + off_v, mask=mask_v, other=0).to(tl.float32)
    b_g = tl.load(g + i_n * HV + i_hv).to(tl.float32)
    b_beta = tl.load(beta + i_n * HV + i_hv).to(tl.float32)

    # !ref tri-upd +3
    b_h *= tl.exp(b_g)                                       # 衰减
    b_u = b_beta * (b_v - tl.sum(b_h * b_k[None, :], 1))     # delta 修正：只写差额
    b_h += b_u[:, None] * b_k[None, :]                       # 外积更新
    b_o = tl.sum(b_h * b_q[None, :], 1)                      # 读出

    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
    # !ref tri-store
    tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=mask_h)  # 写回同一个槽位


def gdn_decode(q, k, v, g, beta, state, state_indices, BV=16):
    N, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    BK = triton.next_power_of_2(K)         # 整个 K 放进一块（vLLM 也要求 NK = 1）
    o = torch.empty_like(v)
    # !ref tri-grid
    grid = (triton.cdiv(V, BV), N * HV)
    gdn_decode_kernel[grid](
        q, k, v, g, beta, o, state, state_indices, state.stride(0),
        H=H, HV=HV, K=K, V=V, BK=BK, BV=BV,
    )
    return o
```

**说明**：

- [program 编号](#tri-pid)：第 0 维是 $$d_v$$ 方向第几段，第 1 维把请求和 value head 压在一起，再拆开；`i_h` 是这个 value head 共用的 key head，q、k 按它读。[grid](#tri-grid) 和这两维一一对应；
- [下标与掩码](#tri-mask)：`o_k` 是 0 到 `BK − 1`，`o_v` 是这一段的 `BV` 个行号；`mask_k`、`mask_v` 标出哪些落在 $$d_k$$、$$d_v$$ 以内，`mask_h` 是两者的外积，形状 `[BV, BK]`。越界的位置读时取 0、写时跳过；
- [查槽位](#tri-slot)：`<= 0` 和 vLLM 的单步 kernel 一样，0 号是空块，`PAD_SLOT_ID = -1` 也一起挡住。早退前把输出写成 0，也和 vLLM 的 packed decode 一致；
- [状态指针](#tri-ptr)：连续存放的 `[num_slots, HV, V, K]` 里，元素 `[slot, i_hv, r, c]` 的偏移是 `slot × HV·V·K + i_hv × V·K + r × K + c`。`o_v[:, None]` 和 `o_k[None, :]` 广播出 `[BV, BK]` 个地址，一次 `tl.load` 把整块读进寄存器。`slot` 先转成 int64：槽位号乘上一个槽位的元素数（Qwen3-Next 上 52 万多），几千个槽位就超出 int32；
- [四行更新](#tri-upd)和第三章第 1 节的 `recurrent` 一行对一行（下表）。状态按 $$[d_v, d_k]$$ 存，所以 `S.T @ k` 在这里是「每行乘 `b_k` 再按行求和」；
- 每一步都是矩阵乘向量，没有 `tl.dot`：Tensor Core 帮不上忙，时间花在读写 `b_h` 上；
- [写回](#tri-store)用读进来时的同一组地址。不同 program 写的是互不重叠的块（不同请求的槽位不同；同一请求的不同 head、不同段落在不同地址），不需要同步。

| `recurrent`（CPU 参考） | kernel | 做什么 |
|---|---|---|
| `S = alpha * S` | `b_h *= tl.exp(b_g)` | 衰减 |
| `u = beta[t] * (v[t] - S.T @ k[t])` | `b_u = b_beta * (b_v - tl.sum(b_h * b_k[None, :], 1))` | delta 修正 |
| `S = S + torch.outer(k[t], u)` | `b_h += b_u[:, None] * b_k[None, :]` | 外积更新 |
| `out.append(S.T @ q[t])` | `b_o = tl.sum(b_h * b_q[None, :], 1)` | 读出 |

表：Triton kernel 与 CPU 参考逐行对应

#### 2.3 和 vLLM 的单步 kernel 差在哪

和 vLLM v0.35.0 的 `fused_recurrent_gated_delta_rule_packed_decode` 比，结构相同，多了三样：

- **输入**：是卷积后拼在一起的 `mixed_qkv`，q、k、v 按偏移从同一行里取；$$g$$、$$\beta$$ 在 kernel 里由 `A_log`、`a`、`dt_bias`、`b` 现算，q、k 的 L2 归一化和 $$1/\sqrt{d_k}$$ 缩放也在 kernel 里做；
- **`BV` 按卡调**：默认取 `min(next_power_of_2(V), 32)`；B200 一类上 batch × head 不超过 64 时取 4，fp32 状态取 8；H200 上 fp32 状态取 4。`num_warps = 1`；
- **grid 可能是三维**：batch × head 超过 65535 时改成 `(NV, HV, B)`，因为 CUDA 的 grid 第 2、3 维最大 65535。

> [!NOTE] 源码位置
>
> `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py`：kernel 在 257–340 行（空槽位早退在 301–304 行），启动函数在 438–524 行（`BV` 的取值在 460–480 行，三维 grid 在 491–494 行）。`NULL_BLOCK_ID`、`PAD_SLOT_ID` 在 `vllm/v1/attention/backends/utils.py` 的 55、56 行。

#### 2.4 对拍

对拍用 CPU 参考：每个请求、每个 value head 调一次 `recurrent` 走一步。覆盖这几种情况：

- 多个请求，[GQA](# "tip: Grouped-Query Attention：几个 value head 共用一组 key head，这里是 4 个 value head、2 个 key head。")；
- 一个空槽位；
- $$d_k$$ 和 $$d_v$$ 都不是块长的整数倍；
- 连走两步，第二步读的是第一步写回的状态。

```python title="和 CPU 参考对拍：多个请求、空槽位、K、V 不是块长的整数倍"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NULL_BLOCK_ID = 0  # vllm/v1/attention/backends/utils.py:56；补齐的行指向它


def reference(q, k, v, g, beta, state, state_indices):
    """CPU 参考：每个请求、每个 value head 调一次 recurrent 走一步。"""
    o = torch.zeros_like(v)
    state = state.clone()
    H, HV = q.shape[1], v.shape[1]
    for n in range(q.shape[0]):
        slot = int(state_indices[n])
        if slot <= NULL_BLOCK_ID:
            continue
        for hv in range(HV):
            h = hv // (HV // H)
            S = state[slot, hv].T                  # 槽位里按 [V, K] 存，recurrent 要 [K, V]
            out, S_new = recurrent(q[n, h][None], k[n, h][None], v[n, hv][None],
                                   g[n, hv][None], beta[n, hv][None], S)
            o[n, hv] = out[0]
            state[slot, hv] = S_new.T
    return o, state


def make_step(N, H, HV, K, V):
    q = torch.randn(N, H, K) * K ** -0.5
    k = torch.nn.functional.normalize(torch.randn(N, H, K), dim=-1)
    v = torch.randn(N, HV, V)
    g = torch.nn.functional.logsigmoid(torch.randn(N, HV))
    beta = torch.sigmoid(torch.randn(N, HV))
    return q, k, v, g, beta


torch.manual_seed(0)
N, H, HV, K, V = 4, 2, 4, 20, 24       # K、V 都不是块长（BK = 32、BV = 16）的整数倍
num_slots = 6
state_indices = torch.tensor([3, NULL_BLOCK_ID, 1, 5], dtype=torch.int32)  # 第 2 行是补齐行
state0 = torch.randn(num_slots, HV, V, K)

state_ref = state0.clone()
state_dev = state0.clone().to(DEVICE)
idx_dev = state_indices.to(DEVICE)
print(f"设备 {DEVICE}；N={N}，H={H}，HV={HV}，K={K}，V={V}；"
      f"state_indices={state_indices.tolist()}")
for step in range(2):                  # 连走两步：第二步读的是第一步写回的状态
    inputs = make_step(N, H, HV, K, V)
    o_ref, state_ref = reference(*inputs, state_ref, state_indices)
    o = gdn_decode(*(t.to(DEVICE) for t in inputs), state_dev, idx_dev)
    o, st = o.cpu(), state_dev.cpu()
    ok = torch.allclose(o, o_ref, atol=1e-5) and torch.allclose(st, state_ref, atol=1e-5)
    print(f"第 {step + 1} 步：输出最大差 {(o - o_ref).abs().max().item():.2e}，"
          f"状态最大差 {(st - state_ref).abs().max().item():.2e}，allclose {ok}")
used = [s for s in state_indices.tolist() if s > NULL_BLOCK_ID]
untouched = [s for s in range(num_slots) if s not in used]
same = torch.equal(st[untouched], state0[untouched])
print(f"空槽位和没被引用的槽位 {untouched} 原样未动：{same}")
print(f"空槽位那一行的输出全为 0：{bool((o[1] == 0).all())}")
```

```text title="triton_gdn_decode.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.2.2 CPU、Triton 3.8.0）"
设备 cpu；N=4，H=2，HV=4，K=20，V=24；state_indices=[3, 0, 1, 5]
第 1 步：输出最大差 2.38e-07，状态最大差 2.38e-07，allclose True
第 2 步：输出最大差 1.19e-07，状态最大差 2.38e-07，allclose True
空槽位和没被引用的槽位 [0, 2, 4] 原样未动：True
空槽位那一行的输出全为 0：True
```

**说明**：

- 没有 GPU 时用 `TRITON_INTERPRET=1 python triton_gdn_decode.py`：Triton 的解释器在 CPU 上逐个 program 执行 kernel，张量放在 CPU 上，32 个 program 几秒跑完；
- 除了输出和状态对得上，还检查两件事：空槽位 0 和没被任何请求引用的槽位 2、4 一个字节都没变，空槽位那一行的输出全是 0。少了其中任何一条，CUDA Graph 补齐的行就可能改写别人的状态；
- 容忍度取 `atol = 1e-5`：两边都是 fp32，差别只来自求和顺序。状态存 bf16 时要放宽，各种情况的容忍度见[《线性注意力与 SSM（下）》的「和逐 token 递推比」](/linear-attention-and-ssm-state-and-integration.html#1-和逐-token-递推比)。

### 3. 短卷积的 prefill 与 decode

递推之前的短卷积也有两种走法：prefill 把历史接在前面一次卷完，decode 每步拼一个 4 格的窗口（对照第二章第 4 节那张图）。

```python title="短卷积：prefill 一段算完，decode 每步只带最近 3 个输入"
def conv_prefill(x, w, conv_state):
    """一段输入一次算完；conv_state 是这段之前的最近 width-1 个输入（新请求全 0）。"""
    xx = torch.cat([conv_state, x], dim=-1)       # 把历史接在前面
    out = F.conv1d(xx[None], w[:, None, :], groups=x.shape[0])[0]
    return out, xx[:, -(w.shape[1] - 1):].clone()  # 新的 conv_state：最后 3 列


def conv_update(x_t, w, conv_state):
    """decode 一步：窗口 = conv_state + 本步一个输入，算一个输出，窗口左移一格。"""
    window = torch.cat([conv_state, x_t[:, None]], dim=-1)   # [dim, width]
    out = (window * w).sum(-1)
    conv_state.copy_(window[:, 1:])               # 原地覆盖
    return out
```

3 个通道、宽 4、6 个 token，前 4 个当 prefill、后 2 个 decode，和一次算完 6 个比（这里省掉了 SiLU，它是逐元素的，不影响对照）：

```text title="PyTorch 2.2.2 CPU 上的输出"
conv_state 形状： (3, 3)
prefill 4 + decode 2 与一次算完 6 个：最大差 1.19e-07
decode 2 步后的 conv_state 就是最后 3 个输入： True
```

`conv_update` 和 vLLM 的 CPU 回退实现 `causal_conv1d_update_torch` 是同一个做法：拼上历史、卷积、把最后 `state_len` 列拷回 conv_state。

## 五、vLLM 的 GDN 是怎么做的

GDN 的 kernel 大多改写自 flash-linear-attention（下文简称 FLA），用 Triton 写，放在 `vllm/third_party/flash_linear_attention/ops/`；各个 kernel 的来源见[附录第 3 节](#3-kernel-从哪来)。

### 1. 一批 token 怎样分到两套 kernel

一层 GDN 的前向分三段：输入投影、核心算子、门控归一化与输出投影。核心算子 `_forward_core` 把本步的 token 按请求分成 decode 和 prefill 两段。R1 到 R4 在 decode、R0 在 prefill 的那一批是这样走的：

![一层 GDN：混合批里短卷积一起算，之后 decode 和 prefill 各走各的 kernel](/img/in-post/linear-attention-and-ssm-prefill-and-decode-kernels-batch-split.svg)

一批里也可能全是 prefill 或全是 decode，这时有更省的融合 kernel：

| 这一批 | 短卷积 | 门控 | 递推 |
|---|---|---|---|
| 纯 prefill | `gdn_prefill_conv`：卷积和门控一个 kernel 做完。条件不满足时退回 `causal_conv1d_fn` | 已并进左边；退回时用 `fused_post_conv_prep` | 分块 kernel，算完用 `scatter_states` 把末状态写回槽位 |
| 纯 decode | `causal_conv1d_update`：每个请求一个窗口 | 并进右边 | `fused_recurrent_gated_delta_rule_packed_decode`：门控、L2 归一化、一步递推在一个 kernel 里，按槽位原地读写 |
| 混合 | 整批一次 `causal_conv1d_fn` | decode 段并进右边；prefill 段用 `fused_post_conv_prep` | decode 段用 `fused_sigmoid_gating_delta_rule_update`；prefill 段用分块 kernel，同第一行 |

表：一层 GDN 在三种批次下各调哪些 kernel（v0.35.0，CUDA，不开投机解码和 ReplaySSM）

**说明**：

- 混合批里 decode 在前、prefill 在后，这是 model runner 每步统一排好的，所以「分成两段」就是按 `num_decode_tokens` 切一刀；
- 混合批的短卷积不分段：decode 的请求相当于「长度为 1、已有历史」的 prefill，`causal_conv1d_fn` 从 conv_state 读历史就能一起算；
- 分块 kernel 用哪一套由[第七章第 2 节](#2-gdn-prefill-的-kernel)的规则选。选中 FLA 时，它要求各请求的初始状态是一个连续的 `[N, H, V, K]` 张量，所以先用 `gather_initial_states` 收拢，算完再 scatter。decode 的 kernel 直接拿槽位号去大张量里找，不用搬；
- 开投机解码时多一段「带草稿 token 的 decode」，见[《线性注意力与 SSM（下）》的「投机解码」](/linear-attention-and-ssm-state-and-integration.html#2-投机解码每个草稿-token-一个状态槽位)。

> [!NOTE] 源码位置
>
> 都在 `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`：`QwenGatedDeltaNetAttention.forward_cuda`（1453 行）、注册的核心算子 `vllm::qwen_gdn_attention_core`（2961 行）、`_forward_core`（1970 行）。decode 在前的排序是 model runner 的 `sort_batch_req_ids`。

### 2. prefill：FLA 的六步

#### 2.1 六个函数各做什么

![FLA 分块 GDN 的六步：哪些步各块同时算](/img/in-post/linear-attention-and-ssm-operators-fla-six-steps.svg)

Triton 的分块 prefill 是 `chunk_gated_delta_rule`，块长 `FLA_CHUNK_SIZE = 64`：

```python title="vllm/third_party/flash_linear_attention/ops/chunk.py：chunk_gated_delta_rule_fwd（v0.35.0，节选）"
g = chunk_local_cumsum(
    g, chunk_size=FLA_CHUNK_SIZE, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
)
# obtain WY representation. u is actually the new v.
A = chunk_scaled_dot_kkt_fwd(
    k=k, beta=beta, g=g, cu_seqlens=cu_seqlens,
    chunk_indices=chunk_indices, output_dtype=torch.float32,
)
A = solve_tril(
    A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype
)
w, u = recompute_w_u_fwd(
    k=k, v=v, beta=beta, A=A, g_cumsum=g,
    cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
)
h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
    k=k, w=w, u=u, g=g, initial_state=initial_state,
    output_final_state=output_final_state, cu_seqlens=cu_seqlens,
    chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
    checkpoint_state=checkpoint_state, checkpoint_offsets=checkpoint_offsets,
)
o = chunk_fwd_o(
    q=q, k=k, v=v_new, h=h, g=g, scale=scale,
    cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, core_attn_out=core_attn_out,
)
```

（参数按行合并过，调用顺序和参数名与源码相同。）六步和第三章的代码一一对应：

| 步 | FLA 的函数（文件） | 做什么 | 对应 PyTorch 参考 | 对应最小 Triton 版 | 块间 |
|---:|---|---|---|---|---|
| 1 | `chunk_local_cumsum`（`cumsum.py`） | 每块内对 $$g$$ 求前缀和 | `G = cumsum(g)` | `gdn_uw_kernel` | 同时算 |
| 2 | `chunk_scaled_dot_kkt_fwd`（`chunk_scaled_dot_kkt.py`） | 块内 $$\beta_i \Gamma_{ij} k_i^\top k_j$$ 的严格下三角 | `M` | ^^ | 同时算 |
| 3 | `solve_tril`（`solve_tril.py`） | 求 $$(I + M)^{-1}$$ | `solve_triangular` 的一半 | ^^ | 同时算 |
| 4 | `recompute_w_u_fwd`（`wy_fast.py`） | $$u = (I+M)^{-1}\beta v$$，$$w = (I+M)^{-1}\beta\gamma k$$ | 解方程的另一半 | ^^ | 同时算 |
| 5 | `chunk_gated_delta_rule_fwd_h`（`chunk_delta_h.py`） | 沿块走一遍：$$U = u - w S$$，更新状态，记下每块开始时的状态 $$h$$ | 第二遍的循环 | `gdn_chain_kernel` | **排队** |
| 6 | `chunk_fwd_o`（`chunk_o.py`） | 块间项 + 块内项 | `out = …` | `gdn_out_kernel` | 同时算 |

表：FLA 分块 GDN 的六步与自己写的两版的对应

第 5 步的 kernel 里，排队的就是 `for i_t in range(NT)` 这个循环（NT 是块数），循环体里是 `b_v = u - w @ h`。每一步的块内计算是若干个 $$64 \times 64$$、$$64 \times 128$$ 的小矩阵乘，Triton 里是 `tl.dot`，写法见《GPU Kernel 工程》的[《Triton——块级编程与编译器的边界》的「matmul」一节](/triton-block-level-programming.html#4-matmul60-行)。

#### 2.2 每块开始时的状态存成一个数组

第 5 步要排队，第 6 步不用，靠的是中间多出的一个数组 `h`：第 5 步每进一块，先把手里的状态存一份；第 6 步每块各取自己那一份。用第二章那 3 个 token、块长 2 看：

![第 5 步写 h，第 6 步读 h：每块开始时的状态各存一份](/img/in-post/linear-attention-and-ssm-prefill-and-decode-kernels-chunk-entry-states.svg)

- t0、t1 是块 1，进来时状态全 0，存进 `h[0]`；
- t2 是块 2，进来时是「处理完 t1」的状态 [[0.5, 0], [0, 2]]，存进 `h[1]`；
- 走完最后一块的状态不进 `h`，写回槽位。

代价是一块临时显存，形状 `[B, NT, H, V, K]`。例如 2050 个 token 分成 33 块，每块 32 个 head，每个 head 一个 $$128 \times 128$$ 的 bf16 矩阵，共 33 MiB，这次 forward 结束就释放。

> [!NOTE] 为什么启动时要先跑一遍假输入
>
> 这些 kernel 带 `@triton.autotune`，第一次调用时逐组试参数，要用额外的显存。vLLM 启动时先试跑一次、量出显存，再把剩下的大部分分给 KV cache；如果等第一个真实请求来了才试，就会 OOM。所以试跑时 `_warmup_prefill_kernels()` 用 64 个 token 的假输入把 `chunk_gated_delta_rule` 跑一遍。结果全局缓存，只有第一个 GDN 层付这笔时间。

### 3. 其余几套 prefill kernel

其余几个 prefill kernel 算的是同一个式子，入口和数据约定不同：

- **FlashInfer**：包在 `fi_chunk_gated_delta_rule` 里，调 `flashinfer.gdn_prefill.chunk_gated_delta_rule`。门控要先 `exp` 成 $$\alpha$$ 再传（FLA 系的接口传的是 log 空间的 $$g$$），H100 上第一次运行要 JIT 编译；
- **CuTe DSL**（`gdn_chunk_cutedsl/`）：三个 kernel 文件 `kernel_kkt_inv_uw.py`、`kernel_h.py`、`kernel_o.py`，正好是上表的 2–4、5、6 步；
- **AITER FlyDSL / HIP / [SYCL](# "tip: Khronos 制定的跨厂商 C++ 异构编程标准，vLLM 在 Intel GPU 上的 kernel 用它写。") / CPU**：分别给 MI300 一类（AMD 数据中心 GPU）、[RDNA3.5](# "tip: AMD 消费级与集成显卡的一代架构，gfx1150 到 gfx1153。")、Intel [XPU](# "tip: vLLM 对 Intel GPU 的平台名，kernel 用 SYCL 写。") 和 CPU。SYCL 是整层融合的算子，选了它连卷积和 decode 也一起换掉。

### 4. decode：一个 kernel 做完门控和一步递推

#### 4.1 循环体

decode 的 kernel 每个 Triton program 负责（一个请求，一个 value head，$$d_v$$ 方向的一段），把 $$[BV, BK]$$ 的状态整块读进寄存器，跑一遍循环（decode 时 $$T = 1$$），再写回。[第四章第 2 节](#2-写成-triton-kernel)的 kernel 就是这个结构，只是门控、L2 归一化由调用方先算好。循环体是逐行照第二章第 2 节的式子写的：

```python title="vllm/third_party/flash_linear_attention/ops/fused_recurrent.py：fused_recurrent_gated_delta_rule_fwd_kernel（v0.35.0，节选）"
for i_t in range(0, T):
    b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
    b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)

    if USE_QK_L2NORM_IN_KERNEL:
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_q = b_q * scale
    # [BV, BK]
    if not IS_KDA:
        b_g = tl.load(p_g).to(tl.float32)
        # !ref gdn-decay
        b_h *= exp(b_g)
    else:
        b_gk = tl.load(p_gk).to(tl.float32)
        b_h *= exp(b_gk[None, :])
    # [BV]
    # !ref gdn-delta +5
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    if IS_BETA_HEADWISE:
        b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
    else:
        b_beta = tl.load(p_beta).to(tl.float32)
    b_v *= b_beta
    # [BV, BK]
    # !ref gdn-write
    b_h += b_v[:, None] * b_k[None, :]
    # [BV]
    # !ref gdn-out
    b_o = tl.sum(b_h * b_q[None, :], 1)
```

**说明**：

- 状态 `b_h` 的形状是 `[BV, BK]`：kernel 按 $$[d_v, d_k]$$ 存，是上面公式里 $$S$$ 的转置。[`b_h *= exp(b_g)`](#gdn-decay) 是 $$\alpha_t S_{t-1}$$；
- [这几行](#gdn-delta)先减去旧值、再乘 $$\beta_t$$，得到 $$u_t$$；[这一行](#gdn-write)把 $$u_t k_t^\top$$ 加进状态；[这一行](#gdn-out)用 $$q_t$$ 读出；
- `IS_KDA` 分支是 Kimi 的 KDA（Kimi Delta Attention）：衰减不是每个 head 一个数，而是每个 key 维度一个数（`b_gk` 是长度 $$d_k$$ 的向量）。vLLM 把它和 GDN 的单步写在同一个 kernel 里。KDA 的 prefill 是另一组函数（`kda.py` 的 `chunk_kda`），步骤相同：衰减只随 key 维度变、不随通道变，先乘到 q、k 上，块内仍是矩阵乘。

#### 4.2 四个 kernel 各在什么时候用

差别在输入和写回：

| kernel | 文件 | 什么时候用 | 和上面那段循环的差别 |
|---|---|---|---|
| `fused_recurrent_gated_delta_rule_packed_decode` | `fused_recurrent.py` | 纯 decode 的 batch、不开投机解码，`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` 为 1（默认） | 直接读卷积后拼在一起的 q、k、v，门控也在 kernel 里算 |
| `fused_sigmoid_gating_delta_rule_update` | `fused_sigmoid_gating.py` | 混合 batch 里的 decode 段；带草稿 token 的 decode 在下一行的 CUDA kernel 不可用时 | 在 kernel 里由 `A_log`、`a`、`dt_bias`、`b` 算 $$g$$、$$\beta$$ |
| `fused_gdn_decode_post_conv_mtp` | `csrc/gdn/fused_gdn_decode_kernel.cu` | 带草稿 token 的 decode，`VLLM_GDN_DECODE_KERNEL=cuda`（默认）且模型满足条件 | 卷积后的拆分、门控、多 token 递推在一个 CUDA kernel 里；名字里的 [MTP](# "tip: Multi-Token Prediction：模型自带的额外预测层，一次多猜几个 token，常用作投机解码的草稿来源。") 指这种带草稿 token 的 decode |
| `fused_recurrent_gated_delta_rule_replayssm` | `fused_recurrent_replayssm.py` | `--use-replayssm`（默认关），模型声明了 `SupportsReplaySSM`（Qwen3.5 等），不开投机解码 | 不每步写回整个状态：每步只往环形缓冲里追加几个向量，缓冲满了或到块边界才把状态写回一次（[《线性注意力与 SSM（下）》的「ReplaySSM」](/linear-attention-and-ssm-state-and-integration.html#3-replayssm输入环形缓冲加低频检查点)） |

表：GDN decode 的四个 kernel（v0.35.0）

单步更新是逐元素运算：每个 token 读写一遍 $$32 \times 128 \times 128$$ 个状态元素，只做几次乘加，耗时由搬多少字节决定。ReplaySSM 那一行省的是其中写回的那一半。

## 六、Mamba2 与其他实现

### 1. Mamba2：SSD 五步与 selective_state_update

#### 1.1 prefill：SSD 五步

`MambaMixer2` 的前向同样先分 decode、prefill 两段。prefill 走 `mamba_chunk_scan_combined_varlen`，里面五步：

![Mamba2 SSD 的五步：哪些步各块同时算](/img/in-post/linear-attention-and-ssm-operators-ssd-five-steps.svg)

| 步 | 函数（文件） | 做什么 |
|---:|---|---|
| 1 | `_chunk_cumsum_fwd`（`ssd_chunk_state.py`） | 算 $$\Delta = \mathrm{softplus}(dt + b_{dt})$$，块内求 $$A\Delta$$ 的前缀和 |
| 2 | `_chunk_state_fwd`（`ssd_chunk_state.py`） | 每块单独算「从 0 状态出发」的块末状态 |
| 3 | `_state_passing_fwd`（`ssd_state_passing.py`） | 沿块串行：把各块的块末状态按衰减接起来，得到每块进入时的真实状态 |
| 4 | `_bmm_chunk_fwd`（`ssd_bmm.py`） | 块内 $$C B^\top$$ |
| 5 | `_chunk_scan_fwd`（`ssd_chunk_scan.py`） | 块间项 + 块内项，加上 $$D x$$ |

表：Mamba2 SSD 分块 prefill 的五步

和 GDN 比少了解三角方程组那两步（没有 delta 修正，$$U = v$$），串行的部分同样只有沿块传状态那一步。源码里的注释直接指向 [Mamba2 作者的博客](https://goombalab.github.io/blog/2024/mamba2-part3-algorithm/)，那里有一份最小实现。

两个细节和 GDN 不同：

- **块对齐到绝对位置**：Mamba2 的块边界落在每个请求自己的 token 位置的 `chunk_size` 整数倍上，块长由模型配置给（`model_config.get_mamba_chunk_size()`）。chunked prefill 从一个块中间续算时，第一块只补到下一个整数倍。这样不管 prefill 被切成几段，块的划分都一样，数值也一样；
- **末状态直接写回槽位**：`final_states_out=ssm_state`、`final_state_indices=state_indices_tensor_p`，第 3 步直接把各请求的末状态写进大张量的槽位，不用 GDN 那样先收拢再写回。

#### 1.2 decode：selective_state_update

decode 走 `selective_state_update`（`mamba_ssm.py`）。它前面有一层分发，按 `--mamba-backend` 选 Triton（默认）、FlashInfer 或 CPU 的实现。

循环体里和第二章第 3 节的式子对应的几行：

```python title="vllm/model_executor/layers/mamba/ops/mamba_ssm.py：_selective_scan_update_kernel（v0.35.0，节选）"
dB = B[None, :] * dt[:, None] if not TIE_HDIM else B * dt
state = state * dA + dB * x[:, None]
...
out = tl.sum(state * C[None, :], axis=1)
if HAS_D:
    out += x * D
```

`dA` 在前面算好：`dA = fast_exp(A * dt)`，Mamba2 里 `A`、`dt` 每个 head 一个，`dA` 是标量。

### 2. 短卷积：causal_conv1d_fn 与 causal_conv1d_update

两个都是 Triton，都在 `vllm/model_executor/layers/mamba/ops/causal_conv1d.py`：

- `causal_conv1d_fn`：prefill 和混合批，变长 batch，按 `query_start_loc` 找每个请求的起止；`has_initial_state` 为真的请求从 conv_state 读历史，算完把每个请求最后 3 个输入写回它的槽位；
- `causal_conv1d_update`：纯 decode，每个请求 1 个（投机解码时 $$1 + K$$ 个）token，和第四章第 3 节的 `conv_update` 一样拼窗口、算、左移。

conv_state 每个槽位默认按 `[state_len, dim]` 存（`SD` 布局，`dim` 连续），kernel 要的是 `[dim, state_len]`，层里用 `transpose(-1, -2)` 换步长、不搬数据；设 `VLLM_SSM_CONV_STATE_LAYOUT=DS` 就直接按 `[dim, state_len]` 存。

### 3. Lightning Attention：线性注意力的另一套 kernel

`BailingMoELinearAttention` 用的是第二章第 1 节的式子，每个 head 一个固定衰减 $$e^{-s_h}$$（$$s_h$$ 按 [ALiBi](# "tip: 一种位置编码：给每个 head 一个固定斜率，注意力分数按距离线性扣分。这里只借用它生成各 head 斜率的公式。") 的斜率公式生成）。prefill 调 `lightning_attention`，decode 调 `_linear_attn_decode_kernel`：

```python title="vllm/model_executor/layers/lightning_attn.py：_linear_attn_decode_kernel（v0.35.0，节选）"
# Compute key-value outer product
kv_outer = k[:, None] * v[None, :]
...
# Apply decay to previous KV cache
ratio = tl.exp(-ratio)
kv_ptr = kv_cache_ptr + cache_offset + cache_d_offsets
kv_cache_old = tl.load(kv_ptr, mask=kv_mask, other=0.0)
kv_outer = kv_outer + ratio * kv_cache_old

# Compute attention output
output = q[:, None].to(tl.float32) * kv_outer
output = tl.sum(output, axis=0)

# Update KV cache and store output
tl.store(kv_ptr, kv_outer, mask=kv_mask)
```

它的状态按 $$[d_k, d_v]$$ 存（`kv_outer = k[:, None] * v[None, :]`），和 GDN 的 $$[d_v, d_k]$$ 正好互为转置。只有一份状态，没有 conv_state。

### 4. 各实现对比

| 实现 | 算什么 | prefill 的串行步数 | decode 每 token 读写 | 状态布局 | 平台 |
|---|---|---|---|---|---|
| FLA 分块 GDN（Triton） | GDN、KDA | $$T/64$$ | — | `[n_v, d_v, d_k]` | CUDA、ROCm、XPU |
| FlashInfer GDN prefill | GDN | 分块 | — | 同上 | H100（JIT）；SM100、SM120 一类需 CUDA 13 |
| CuTe DSL GDN | GDN | 分块 | — | 同上 | SM100、SM110，需 CUDA 13，手动指定 |
| FLA 单步 GDN（Triton） | GDN、KDA | — | 一次状态读写 | 同上 | CUDA、ROCm |
| Mamba2 SSD（Triton） | Mamba2 | $$T/\text{chunk}$$ | — | `[heads, head_dim, d_state]` | CUDA、ROCm、XPU |
| FlashInfer SSD | Mamba2 | 分块 | — | 同上 | SM100、SM103，head_dim 64、d_state 128、bf16 |
| `selective_state_update`（Triton / FlashInfer / CPU） | Mamba2 | — | 一次状态读写 | 同上 | 各平台 |
| Lightning Attention（Triton） | 带固定衰减的线性注意力 | 分块 | 一次状态读写 | `[heads, d_k, d_v]` | GPU |
| `causal_conv1d_fn`、`_update`（Triton） | 短卷积 | 无递推 | 读写 3 个输入 | `[3, dim]` | 各 GPU；CPU 换成 C++ |

表：v0.35.0 里线性注意力与 SSM 各实现的对比

## 七、什么时候选哪种

### 1. 两层选择：层类定后端，层里再选 kernel

attention 层选后端时，平台给一张优先级表，后端逐个自报能不能用（[《attention 后端与 KV cache（下）》的「能力检查」](/attention-backends-selection-and-integration.html#3-能力检查每个后端自己说行不行)）。这类层没有这一套：**层的类型一旦定了，后端就定了**。每个层类用 `mamba_type` 说自己是哪一种，查一张枚举表：

```python title="vllm/v1/attention/backends/registry.py：MambaAttentionBackendEnum（v0.35.0，节选）"
MAMBA2 = "vllm.v1.attention.backends.mamba2_attn.Mamba2AttentionBackend"
SHORT_CONV = "vllm.v1.attention.backends.short_conv_attn.ShortConvAttentionBackend"
LINEAR = "vllm.v1.attention.backends.linear_attn.LinearAttentionBackend"
GDN_ATTN = "vllm.v1.attention.backends.gdn_attn.GDNAttentionBackend"
# Placeholder for third-party/custom backends - must be registered before use
# set to None to avoid alias with other backend, whose value is an empty string
CUSTOM = None
```

`get_mamba_attn_backend`（`vllm/v1/attention/selector.py`）拿着枚举成员直接取类，唯一的检查是：开了 `VLLM_BATCH_INVARIANT` 而后端不支持时报错。没有候选、没有排序。

| `mamba_type` | 后端类 | 层类 | v0.35.0 里的模型 |
|---|---|---|---|
| `MAMBA2` | `Mamba2AttentionBackend` | `MambaMixer2` | Mamba2、Nemotron-H、Falcon-H1、Zamba2、Granite 4.0 混合版 |
| `GDN_ATTN` | `GDNAttentionBackend` | `QwenGatedDeltaNetAttention`<br/>`KimiGatedDeltaNetAttention`（KDA） | Qwen3-Next、Qwen3.5、Qwen4Exp、OLMo 混合版<br/>用 KDA 的：Kimi Linear、GLM-5.3-Flash、Bailing MoE V3<br/>Kimi K3 的 KDA 层覆盖 `get_attn_backend`，用自己的 `KimiK3KDAAttentionBackend` |
| `LINEAR` | `LinearAttentionBackend` | `BailingMoELinearAttention`（覆盖 `get_attn_backend`，返回子类 `BailingLinearAttentionBackend`） | Bailing MoE Linear（Ring-linear） |
| `SHORT_CONV` | `ShortConvAttentionBackend` | `ShortConv` | LFM2 系<br/>Zaya 的 CCA 层自己实现，只复用这个后端的元数据 |

表：这类层的后端由层类型一对一决定（v0.35.0）

同一个后端下用哪个 kernel，在层的构造函数里定，靠的是平台判断和几个命令行开关。

### 2. GDN prefill 的 kernel

`ChunkGatedDeltaRule` 是一个 `CustomOp`（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)讲过它的分发方式），构造时调 `_resolve_gdn_prefill_backend` 决定 `forward` 指向哪个方法。NVIDIA 上的规则：

```python title="vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py：_resolve_gdn_prefill_backend（v0.35.0，节选）"
if not current_platform.is_cuda():
    return backend, "triton"

supports_flashinfer = False
supports_cutedsl = False

if current_platform.is_device_capability(90):
    supports_flashinfer = head_k_dim == head_v_dim == 128
elif (
    current_platform.is_device_capability_family(100)
    and head_k_dim == 128
    and current_platform.get_cuda_runtime_major() >= 13
):
    supports_flashinfer = head_v_dim == 128
    supports_cutedsl = True
elif (
    current_platform.is_device_capability_family(110)
    and head_k_dim == 128
    and current_platform.get_cuda_runtime_major() >= 13
):
    supports_cutedsl = True
elif (
    current_platform.is_device_capability_family(120)
    and head_k_dim == 128
    and current_platform.get_cuda_runtime_major() >= 13
):
    # The in-tree CuteDSL kernel targets SM100/SM110 only, so it stays off here.
    supports_flashinfer = head_v_dim == 128

# !ref gdn-auto
if backend in ["flashinfer", "auto"] and supports_flashinfer:
    return backend, "flashinfer"
if backend == "cutedsl" and supports_cutedsl:
    return backend, "cutedsl"
return backend, "triton"
```

**说明**：

- `is_device_capability(90)` 指[计算能力](# "tip: NVIDIA 给每代 GPU 架构的版本号：A100 是 8.0，H100 是 9.0，B200 是 10.0；下文的 SM90、SM100 就是 9.0、10.0。") 9.0（H100），`family(100)` 是 10.x（B200 一类），`family(110)`、`family(120)` 是 11.x、12.x；
- `backend` 来自 `--gdn-prefill-backend`（可选 `flashinfer`、`triton`、`cutedsl`、`aiter_flydsl`、`sycl`、`hip`），不给时是 `auto`；
- [`auto` 的规则](#gdn-auto)：硬件和维度满足 FlashInfer 就用 FlashInfer，否则 Triton/FLA。CuTe DSL 只有显式指定才用，而且只支持 10.x 和 11.x；
- 指定了 `flashinfer` 或 `cutedsl` 但条件不满足：打一条 warning，退回 Triton。

AMD 上走另一段判断，`auto` 的结果按卡分：

| 卡 | `auto` 选 | 条件 | 手动指定而不可用时 |
|---|---|---|---|
| MI300 一类 | AITER FlyDSL | AITER 带这组 kernel，激活是 bf16，$$d_k = d_v = 128$$ | `aiter_flydsl` 不可用：报错；可用但类型、维度不合：退回 Triton |
| gfx1151（RDNA3.5） | HIP | 编译时带了这个 kernel，激活是 bf16 或 fp16，$$d_k = d_v = 128$$ | `hip` 同上；它还能在 gfx1150 到 gfx1153 上手动指定 |
| 其他 | Triton/FLA | — | — |

表：ROCm 上 GDN prefill 的 kernel（v0.35.0）

选中谁会打一行日志，怎样对日志见[《线性注意力与 SSM（下）》的「确认选中了哪个 kernel」](/linear-attention-and-ssm-state-and-integration.html#3-确认选中了哪个-kernel)。

### 3. GDN decode 的 kernel

decode 没有命令行开关，按 batch 的组成走[第五章第 4 节](#4-decode一个-kernel-做完门控和一步递推)表里的几条路。有两个环境变量能改它：

| 环境变量 | 管哪一段 | 取值 |
|---|---|---|
| `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` | 纯 decode、不带草稿 token 的 batch | 默认 `1`，用 packed decode；设 `0` 改走 `fused_sigmoid_gating_delta_rule_update` |
| `VLLM_GDN_DECODE_KERNEL` | 投机解码时带草稿 token 的那段 | 默认 `cuda`，用融合的 CUDA kernel `fused_gdn_decode_post_conv_mtp`，条件不满足时退回 Triton；显式设了 `cuda` 而不满足则报错；设 `triton` 直接用 Triton |

表：影响 GDN decode 的两个环境变量

融合的 CUDA kernel 要求 bf16、$$d_k = d_v = 128$$、[非交错](# "tip: 交错与否指投影输出里各组 q、k、v 的排列顺序：交错是一组一组地 q、k、v 挨着放，非交错是所有 q、所有 k、所有 v 各自连成一段。")的 GQA 布局、计算能力 8.0 以上等。Qwen3-Next 构造 GDN 层时传的是 `gqa_interleaved_layout=True`，所以走 Triton；Qwen3.5 传的是 `False`，这一条满足。

### 4. Mamba2 的 kernel 开关

| 开关 | 取值 | 管什么 | 约束 |
|---|---|---|---|
| `--mamba-backend` | `triton`（默认）、`flashinfer`、`cpu` | decode 的 `selective_state_update` | `flashinfer` 要装 FlashInfer；CPU 平台上 `triton` 自动改成 `cpu` |
| `--mamba-ssu-algorithm` | `auto`、`simple`、`vertical`、`horizontal` | FlashInfer 单步 kernel 内部的算法 | 只能和 `--mamba-backend flashinfer` 一起用 |
| `--mamba-prefill-backend` | `triton`（默认）、`flashinfer` | prefill 的 SSD | `flashinfer` 只在 SM100、SM103，且 head_dim 64、d_state 128、bf16，否则启动报错；要存 prefix caching 检查点的 prefill 仍走 Triton |

表：Mamba2 的 kernel 开关（`vllm/config/mamba.py`，v0.35.0）

和 GDN 不同，Mamba2 的开关不满足条件时**报错**而不是退回，配置检查和 `MambaMixer2` 的构造函数都直接抛 `ValueError`。

> [!NOTE] CPU：导入时把函数换掉
>
> CPU 上不走上面任何一套，而是在模块导入时把函数名整个替换掉：
>
> ```python title="vllm/model_executor/layers/mamba/ops/causal_conv1d.py（v0.35.0，文件末尾）"
> if current_platform.is_cpu():
>     from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
>         causal_conv1d_fn_cpu,
>         causal_conv1d_update_cpu,
>     )
>
>     causal_conv1d_fn = causal_conv1d_fn_cpu  # type: ignore
>     causal_conv1d_update = causal_conv1d_update_cpu  # type: ignore
> ```
>
> `ssd_combined.py` 对 SSD 做了同样的事。GDN 层则在构造时把 `_forward_method` 指向 `forward_cpu`，整层的卷积和递推交给注册在 `torch.ops.vllm` 下的 `cpu_gdn_attention_core`。

### 5. 判断表

| 层 | 硬件 | 条件 | prefill 用 | decode 用 |
|---|---|---|---|---|
| GDN | H100（SM90） | $$d_k = d_v = 128$$，默认 `auto` | FlashInfer（首次 JIT） | FLA packed decode |
| ^^ | B200 一类（SM100） | $$d_k = d_v = 128$$，CUDA 运行时 ≥ 13 | FlashInfer；指定 `cutedsl` 时 CuTe DSL | 同上 |
| ^^ | SM110 | 同上 | 默认 Triton/FLA；指定 `cutedsl` 时 CuTe DSL | 同上 |
| ^^ | SM120 | 同上 | FlashInfer；不支持 CuTe DSL | 同上 |
| ^^ | A100 等其他 NVIDIA，或上面的条件不满足 | — | Triton/FLA | 同上 |
| ^^ | MI300 一类 | AITER 可用、bf16、$$d_k = d_v = 128$$ | AITER FlyDSL | AITER 的 Triton decode；AITER 不可用时同 CUDA |
| ^^ | gfx1151（RDNA3.5） | HIP kernel 已构建、bf16 或 fp16、$$d_k = d_v = 128$$ | HIP | 同上 |
| ^^ | Intel XPU | `_xpu_C` 带 GDN 算子 | SYCL 整层算子 | SYCL 整层算子 |
| ^^ | CPU | — | `cpu_gdn_attention_core`（底下是 `_C` 里的 C++ 算子） | 同左 |
| Mamba2 | NVIDIA / AMD GPU | 默认 | Triton SSD | Triton `selective_state_update` |
| ^^ | SM100、SM103 | head_dim 64、d_state 128、bf16，加 `--mamba-prefill-backend flashinfer` | FlashInfer SSD | 加 `--mamba-backend flashinfer` 时 FlashInfer |
| ^^ | CPU | — | C++ SSD | C++ 单步 |
| 短卷积 | GPU / CPU | — | Triton / C++ | Triton / C++ |

表：线性注意力与 SSM 层在各平台上用哪个 kernel（vLLM v0.35.0 默认行为）

**说明**：

- 两种层的默认值不一样：GDN 的 `auto` 在 FlashInfer 支持的卡上自动用它；Mamba2 的 FlashInfer 要显式打开，因为条件更窄、不满足会报错；
- 表里没有一格是「这类层整个跑不了」：GDN 和 Mamba2 都有 Triton 写的通用实现兜底，这一点和 attention 后端（选不到就报错）不同；
- 换推理框架也是这个格局：SGLang v1.0.1 里 GDN、KDA、Mamba2、Lightning、短卷积各有自己的后端类，Mamba2 的单步 kernel 同样在 `triton` 和 `flashinfer` 之间选。

## 八、本文小结

- **算什么**：线性注意力、Gated DeltaNet、Mamba2 都是「带衰减的线性注意力」：每个 head 一个定长状态矩阵，每 token 先衰减、再写入、再读出。GDN 写入前先减去旧值，Mamba2 的 $$C$$、$$B$$、$$\Delta x$$ 就是 q、k、v。递推前还有一个宽度 4 的短卷积，要留最近 3 个输入；
- **两套 kernel**：同一个式子有递推、矩阵、按块三种算法，结果相同。prefill 用按块：块内矩阵乘，块间只串行传一个状态（GDN 块长 64）；decode 用单步：读槽位、更新、写回。能按块，前提是一个 head 的所有通道共用同一份衰减；
- **块内怎么并行**：每个 token 要减的旧值里有前面 token 刚写的，整块写成一个下三角方程组 $$(I + M)U = R$$ 一次解出来。把块起点状态拆出去，得到与状态无关的 $$u$$、$$w$$，沿块排队的只剩 $$U = u - wS$$；
- **一个数值陷阱**：块内的衰减比 $$e^{G_i - G_j}$$ 右上角是正指数，块长 64、衰减强时 fp32 也会上溢，要先掩码再取指数，或用选择而不是乘法去掉；
- **decode 的 GPU kernel**：一个 program 管一个请求、一个 value head 的 `[BV, BK]` 状态块：按槽位号找状态、空槽位早退、掩码挡住越界的行列、fp32 算完原地写回；
- **现成的实现**：vLLM v0.35.0 的 GDN kernel 改写自 flash-linear-attention（Triton，分块六步），Mamba2 的改写自 state-spaces/mamba（Triton，SSD 五步），另有 FlashInfer、CuTe DSL、AITER、HIP、SYCL、CPU 几套；不依赖 pip 上的 `fla`、`mamba_ssm`；
- **怎么选**：后端由层类型一对一定下，kernel 在层的构造函数里按平台和 `--gdn-prefill-backend`、`--mamba-backend`、`--mamba-prefill-backend` 选，有 Triton 兜底。

算完的状态存在哪里、每步都被覆盖之后怎样回到过去、怎样接进引擎，见[《线性注意力与 SSM（下）——状态的存放、回退与接入》](/linear-attention-and-ssm-state-and-integration.html)。

**落地顺序**（自己写这类算子时）：

1. 写逐 token 递推的参考实现，再写按块实现，两者在 fp64 下对到舍入误差；
2. 写 decode 一步：先在 CPU 上按槽位读写，再写成 GPU kernel，和 CPU 版对拍（多请求、空槽位、非整块长度）；补齐行指向 0 号槽位时跳过；
3. 写 prefill 的 GPU kernel：先单请求，核对输出、末状态和每块开始时的状态；再接上 decode，核对接力；最后做变长 batch。

**配套代码**：[`operator-development/linear-attention-ssm/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/linear-attention-ssm)，本文用到这几个脚本：

| 脚本 | 对应 | 要什么 |
|---|---|---|
| `linear_attn_hand.py` | 第二章的手算 | CPU、PyTorch |
| `gdn_solve_hand.py` | 第三章两个 token 的方程组 | ^^ |
| `gated_delta_rule.py` | 第三章第 1–5 节、第四章第 1 节、附录第 2 节 | ^^ |
| `conv_state.py` | 第四章第 3 节 | ^^ |
| `mamba1_scan.py` | 附录第 1 节 | ^^ |
| `triton_gdn_prefill.py` | 第三章第 6 节 | Triton 3.8 及以上；没有显卡时加 `TRITON_INTERPRET=1` |
| `triton_gdn_decode.py` | 第四章第 2 节 | ^^ |

表：本文用到的脚本

文中贴的输出除另行注明的外，都是在一台 Intel Mac、PyTorch 2.2.2（CPU）上跑出来的。第五、六章讲的 FLA、SSD、FlashInfer、CuTe DSL 等真实 kernel 需要对应的 GPU，本文只读它们的源码，没有运行。

## 九、自测

1. 第二章第 1 节的例子里，若 $$\gamma$$ 改成 1（不衰减），t2 的输出是多少？
   <details markdown="1"><summary>答案</summary>

   三个外积直接相加：[[1, 0], [0, 0]] + [[0, 0], [0, 2]] + [[3, 1], [3, 1]] = [[4, 1], [3, 3]]。q = (1, 1) 是两行相加，得 (7, 4)。

   </details>

2. 第三章的两 token 例子里，初始状态换成 (2, 0)，$$U$$ 是多少？要重解方程组吗？
   <details markdown="1"><summary>答案</summary>

   不用重解。$$u = (10, 17)$$、$$w$$ = [[0.5, 0], [0, 0.2]] 都和状态无关。$$wS = (0.5 \times 2,\; 0.2 \times 0) = (1, 0)$$，$$U = u - wS = (9, 17)$$。逐 token 核对：t0 时状态衰减成 (1, 0)，旧值 1，$$u_0 = 9$$，状态变成 (10, 0)；t1 时衰减成 (5, 0)，旧值 3，$$u_1 = 17$$。

   </details>

3. GDN 的按块 prefill 里，FLA 的六步哪一步是沿块串行的？块长 64 时，一个 8192 token 的 prompt 串行几步？第 6 步为什么不用排队？
   <details markdown="1"><summary>答案</summary>

   第 5 步 `chunk_gated_delta_rule_fwd_h`（`chunk_delta_h.py` 里的 `for i_t in range(NT)`）。$$8192 / 64 = 128$$ 步。第 5 步每进一块都把当时的状态存进数组 `h`，第 6 步每块各取自己那一份，互不等待。

   </details>

4. 块长 64、每个 token 的 $$g = -2$$，在 fp32 下用 `torch.exp(G[:, None] - G[None, :]) * mask` 算块内衰减比，会出什么问题？怎么改？
   <details markdown="1"><summary>答案</summary>

   右上角的 $$G_i - G_j$$ 最大是 $$63 \times 2 = 126$$，超过 fp32 `exp` 的上溢阈值 88.72，190 个位置成了 inf，乘掩码的 0 变成 NaN；输出的块内项再乘 $$U$$，把 NaN 摊进 19 整行（末状态不受影响）。改成先把 $$j > i$$ 的位置填 $$-\infty$$ 再取指数，右上角是精确的 0；kernel 里也可以像 FLA 那样用 `tl.where` 选掉，或像 SSD 那样先把指数截到 0 以下。

   </details>

5. decode 的 Triton kernel 读到槽位号 0 时做什么？少了这一步会怎样？
   <details markdown="1"><summary>答案</summary>

   把这一行的输出写成 0，直接返回，不读写状态。0 号是空块，CUDA Graph 补齐出来的行都指向它；不早退的话，这些行会往 0 号里写，还会算出没有意义的输出。

   </details>

6. 一批里 R1 到 R4 在 decode、R0 在 prefill，GDN 层的短卷积调哪个函数？换成 5 个请求都在 decode 呢？
   <details markdown="1"><summary>答案</summary>

   混合批整批调一次 `causal_conv1d_fn`，decode 的请求相当于长度为 1、已有历史的 prefill。全是 decode 时调 `causal_conv1d_update`，每个请求一个窗口。

   </details>

7. 在 H100 上跑 Qwen3-Next，不加任何开关，GDN 的 prefill 和 decode 各用哪个 kernel？想换成 FLA 的 Triton prefill 要加什么？
   <details markdown="1"><summary>答案</summary>

   prefill：FlashInfer（SM90 且 $$d_k = d_v = 128$$，`auto` 选它，首次 JIT 编译）；decode：FLA 的 `fused_recurrent_gated_delta_rule_packed_decode`（纯 decode batch），混合 batch 的 decode 段用 `fused_sigmoid_gating_delta_rule_update`。加 `--gdn-prefill-backend triton`。

   </details>

8. 在计算能力 12.0 的卡上（CUDA 运行时 13，$$d_k = d_v = 128$$）指定 `--gdn-prefill-backend cutedsl`，实际用哪个？
   <details markdown="1"><summary>答案</summary>

   Triton/FLA，并打一条 warning。CuTe DSL 的 kernel 只支持 10.x 和 11.x；指定了它就不会再考虑 FlashInfer。不指定时，这张卡上 `auto` 会选 FlashInfer。

   </details>

9. Mamba-1 的 prefill 为什么不能像 Mamba-2 那样按块用矩阵乘？
   <details markdown="1"><summary>答案</summary>

   Mamba-1 的 $$A$$ 是 $$[D, N]$$，一个 token 的衰减 $$\exp(\Delta_t[d] A[d, n])$$ 每个元素都不同，块内的系数因此每个通道一张 $$T \times T$$ 的表，没有一张能让所有通道共用。实际做法是把每个 $$(d, n)$$ 当一条一阶递推做并行前缀扫描（$$\log_2 T$$ 轮逐元素乘加，用不上 Tensor Core）。Mamba-2 的 $$A$$ 是一个数，指数与 $$n$$ 无关，块内就是 $$(C B^\top) \odot \Gamma$$ 再乘 $$\Delta x$$，两次矩阵乘。

   </details>

## 十、附录

### 1. Mamba-1：为什么不能按块并行

#### 1.1 每个状态元素都有自己的衰减

按块算法能让所有通道共用一张系数表，是因为一个 token 的衰减是一个数。Mamba2 的前身 Mamba（下文叫 Mamba-1）不是这样，它的每个状态元素都有自己的衰减：

![Mamba-1 与 Mamba-2：一个 token 的衰减形状与块内矩阵](/img/in-post/linear-attention-and-ssm-operators-mamba1-vs-mamba2.svg)

- **左边 Mamba-1**：每格一个衰减系数，块内的系数表每个通道一张，而且算每一格都要把 $$N$$ 个不同的指数加起来；
- **右边 Mamba-2**：整个 head 一个系数，一张系数表所有通道共用，两次矩阵乘就算完。论文（arXiv 2405.21060，2024）的摘要说，它的核心层比 Mamba-1 快 2–8 倍。

| 对比项 | Mamba-1（S6） | Mamba-2（SSD） |
|---|---|---|
| $$A$$ 的形状 | $$[D, N]$$ | 每个 head 一个数 |
| $$\Delta_t$$ | 每个通道一个 | 每个 head 一个 |
| 一个 token 的衰减 | $$[D, N]$$，各元素不同 | 一个数 |
| 块内的「注意力矩阵」 | 每个通道一个 $$T \times T$$，指数里带 $$n$$ | 一个 $$T \times T$$，所有通道共用 |
| prefill 的算法 | 并行前缀扫描，逐元素乘加 | 按块，块内矩阵乘 |
| 主要用到的计算单元 | [CUDA core](# "tip: GPU 上做普通标量 / 向量运算的单元，逐元素乘加都在这里做。") | [Tensor Core](# "tip: NVIDIA GPU 上专做小矩阵乘加的硬件单元，只接矩阵乘，逐元素运算用不上它。") |

表：Mamba-1 与 Mamba-2 的衰减形状和算法

vLLM v0.35.0 里只有 Mamba-2 这一形的 prefill kernel，正文讲的都是它。

#### 1.2 递推式

Mamba-1（论文 arXiv 2312.00752，2023）的核心层叫 S6（selective state space，选择性状态空间），递推和第二章第 3 节同一个样子，差别在衰减的形状。一层有 $$D$$ 个通道，每个通道一个 $$N$$ 维状态；$$A$$ 是一个 $$D \times N$$ 的矩阵（每个通道一组 $$N$$ 个衰减系数），步长 $$\Delta_t$$ 每个通道一个：

$$
h_t[d, n] = \exp\big(\Delta_t[d]\, A[d, n]\big)\, h_{t-1}[d, n] + \Delta_t[d]\, x_t[d]\, B_t[n],\qquad
y_t[d] = \sum_{n} C_t[n]\, h_t[d, n]
$$

Mamba2 把 $$A$$ 收成每个 head 一个负数、$$\Delta_t$$ 每个 head 一个数，一个 token 的衰减 $$\exp(\Delta_t A)$$ 就只剩一个数。

#### 1.3 为什么没有一张共用的系数表

记 $$c_i[d] = \sum_{m \le i} \Delta_m[d]$$（块内累计步长），照第二章第 5 节的办法展开块内项，Mamba-1 是：

$$
y_i[d] \mathrel{+}= \sum_{j \le i} \Big[\sum_n C_i[n]\, B_j[n]\, e^{A[d,n]\,(c_i[d] - c_j[d])}\Big]\, \Delta_j[d]\, x_j[d]
$$

方括号就是块内的系数，它的指数里带着 $$d$$：每个通道一张 $$T \times T$$ 的表，合起来是一个 $$[D, T, T]$$ 的张量，每个元素还要把 $$N$$ 个不同的指数项加起来。$$D$$ 有几千，逐个通道造表划不来。Mamba-2 的 $$A$$ 是一个数 $$a$$，累计步长 $$c$$ 也和 $$d$$ 无关，指数提到求和外面：

$$
\sum_n C_i[n]\, B_j[n]\, e^{a\,(c_i - c_j)} = (C B^\top)_{ij}\; \Gamma_{ij}
$$

$$C B^\top$$ 是一次矩阵乘，逐元素乘上衰减比 $$\Gamma$$（第三章第 2 节的 `Gam`）后再乘 $$\Delta x$$，又是一次矩阵乘。第二章第 3 节说「Mamba2 是一种线性注意力」，靠的是这一步。

#### 1.4 改用并行前缀扫描

每个 $$(d, n)$$ 是一条独立的一阶线性递推 $$h_t = a_t h_{t-1} + b_t$$（$$a_t$$ 是衰减，$$b_t = \Delta_t[d]\, x_t[d]\, B_t[n]$$）。先走 $$(a_j, b_j)$$ 再走 $$(a_i, b_i)$$，等于走一步 $$(a_i a_j,\; a_i b_j + b_i)$$，这个合成满足结合律，所以能用**并行前缀扫描**：第 1 轮每个位置和左边相距 1 的位置合成，第 2 轮相距 2，第 3 轮相距 4……$$\log_2 T$$ 轮后，每个位置都合成了从开头到自己的全部步骤。每一轮是对 $$T \times D \times N$$ 个元素的逐元素乘加：

```python title="Mamba-1：逐 token 递推与并行前缀扫描（T = 8，D = 4，N = 3）"
torch.manual_seed(0)
T, D, N = 8, 4, 3
f64 = torch.float64
x = torch.randn(T, D, dtype=f64)
dt = torch.nn.functional.softplus(torch.randn(T, D, dtype=f64))   # 每个通道一个步长
A = -torch.rand(D, N, dtype=f64)                                   # [D, N]
B = torch.randn(T, N, dtype=f64)
C = torch.randn(T, N, dtype=f64)

h = torch.zeros(D, N, dtype=f64)
y_ref = []
for t in range(T):
    h = torch.exp(dt[t][:, None] * A) * h + (dt[t] * x[t])[:, None] * B[t][None, :]
    y_ref.append(h @ C[t])
y_ref = torch.stack(y_ref)

# !ref m1-ab +1
a = torch.exp(dt[:, :, None] * A)                 # [T, D, N]：每个元素自己的衰减
b = (dt * x)[:, :, None] * B[:, None, :]          # [T, D, N]
step, rounds = 1, 0
while step < T:
    a_new, b_new = a.clone(), b.clone()
    # !ref m1-comb +1
    a_new[step:] = a[step:] * a[:-step]
    b_new[step:] = a[step:] * b[:-step] + b[step:]
    a, b = a_new, b_new
    step, rounds = step * 2, rounds + 1
y_scan = torch.einsum("tdn,tn->td", b, C)         # 扫完 b[t] 就是 h_t
print(f"Mamba-1：a、b 的形状 {tuple(a.shape)}，扫描 {rounds} 轮，"
      f"与递推的输出最大差 {(y_scan - y_ref).abs().max().item():.2e}")

# Mamba-1 的块内「注意力矩阵」：exp 里有 n，每个通道一个 T x T
cum = torch.cumsum(dt[:, :, None] * A, 0)         # [T, D, N]
causal = torch.ones(T, T, dtype=torch.bool).tril()
# !ref m1-decay +1
diff = cum[:, None] - cum[None, :]                # [T, T, D, N]
decay = diff.masked_fill(~causal[:, :, None, None], float("-inf")).exp()
L1 = torch.einsum("in,jn,ijdn->dij", C, B, decay)                  # [D, T, T]
y1 = torch.einsum("dij,jd->id", L1, dt * x)
print(f"Mamba-1 块内：衰减张量 {tuple(decay.shape)}，L 是 {tuple(L1.shape)}（每个通道一个），"
      f"输出最大差 {(y1 - y_ref).abs().max().item():.2e}")

# Mamba-2：A 是一个数，dt 每 token 一个，衰减与 d、n 无关
a2 = -0.5
dt2 = dt[:, 0]                                    # [T]
h = torch.zeros(D, N, dtype=f64)
y2_ref = []
for t in range(T):
    h = torch.exp(dt2[t] * a2) * h + dt2[t] * torch.outer(x[t], B[t])
    y2_ref.append(h @ C[t])
y2_ref = torch.stack(y2_ref)
G = torch.cumsum(dt2 * a2, 0)
Gam = (G[:, None] - G[None, :]).masked_fill(~causal, float("-inf")).exp()
# !ref m2-mm +1
L2 = (C @ B.T) * Gam                              # 一次矩阵乘 + 逐元素乘
y2 = L2 @ (dt2[:, None] * x)                      # 又一次矩阵乘：[T, T] @ [T, D]
print(f"Mamba-2 块内：L 是 {tuple(L2.shape)}（所有通道共用），"
      f"输出最大差 {(y2 - y2_ref).abs().max().item():.2e}")
```

```text title="PyTorch 2.2.2 CPU 上的输出"
Mamba-1：a、b 的形状 (8, 4, 3)，扫描 3 轮，与递推的输出最大差 8.88e-16
Mamba-1 块内：衰减张量 (8, 8, 4, 3)，L 是 (4, 8, 8)（每个通道一个），输出最大差 8.88e-16
Mamba-2 块内：L 是 (8, 8)（所有通道共用），输出最大差 8.88e-16
```

**说明**：

- [`a`、`b`](#m1-ab) 都是 `[T, D, N]`，每个元素有自己的衰减；[合成的两行](#m1-comb)就是 $$(a_i a_j,\; a_i b_j + b_i)$$，8 个 token 扫 3 轮；
- 每一轮只有逐元素乘加，用不上 Tensor Core。Mamba 论文的 kernel 把扫描放在片上做：从 [HBM](# "tip: High Bandwidth Memory，GPU 的显存，容量大、带宽高，但比片上存储慢得多。") 读 $$\Delta$$、$$A$$、$$B$$、$$C$$，只在 [SRAM](# "tip: GPU 片上的高速存储（共享内存、寄存器），容量以 KB 计。") 里展开 $$D \times N$$ 的状态、扫完，只把 $$y$$ 写回 HBM；
- Mamba-1 的块内「注意力矩阵」是 `(4, 8, 8)`：每个通道一个，算它要先造一个 `(8, 8, 4, 3)` 的[衰减张量](#m1-decay)再按 $$n$$ 求和；Mamba-2 只有[一个 `(8, 8)`](#m2-mm)，所有通道共用，两步都是矩阵乘；
- Mamba-2 的代价是表达力：一个 head 里所有通道、所有状态维共用同一个衰减。

### 2. 先取指数为什么出 NaN：实验与两种 kernel 写法

[第三章第 4 节](#4-块内衰减比先掩码再取指数)的结论是先掩码再取指数。这里给出块长 64 的实验，和真实 kernel 的两种处理办法。

#### 2.1 块长 64 的实验

先取指数、再乘掩码的写法是这样的（其余和第三章第 2 节的 `chunk_forward` 相同）：

```python title="反例：先对整个 n × n 取指数，再乘掩码"
Gam = torch.exp(G[:, None] - G[None, :])             # 上三角是 exp(正数)
lower = torch.tril(torch.ones(n, n, dtype=q.dtype), -1)
M = beta[:, None] * Gam * (k @ k.T) * lower          # inf * 0 = NaN
...
causal = torch.tril(torch.ones(n, n, dtype=q.dtype))
out = gam[:, None] * (q @ S0) + ((q @ k.T) * Gam * causal) @ U
```

把它记作 `chunk_forward_exp_first`，在块长 64、每个 token $$g = -2$$ 的 fp32 输入上和 `chunk_forward`、逐 token 递推比，再看反向：

```python title="块长 64、每个 token g = −2：先取指数与先掩码"
n = 64
g = torch.full((n,), -2.0)
G = torch.cumsum(g, 0)
diff = G[:, None] - G[None, :]
print(f"块长 {n}：G_i - G_j 最大 {diff.max().item():.0f}")
for dt_ in (torch.float32, torch.float16):
    limit = torch.log(torch.tensor(torch.finfo(dt_).max, dtype=torch.float32)).item()
    print(f"  {str(dt_):14s} 的 exp 在指数超过 {limit:.2f} 时上溢")
print("先取指数：inf 个数", torch.isinf(torch.exp(diff)).sum().item(),
      " 再乘掩码后 NaN 个数",
      torch.isnan(torch.exp(diff) * torch.tril(torch.ones(n, n), -1)).sum().item())
causal = torch.ones(n, n, dtype=torch.bool).tril()
safe = diff.masked_fill(~causal, float("-inf")).exp()
print("先掩码：inf 个数", torch.isinf(safe).sum().item(),
      " NaN 个数", torch.isnan(safe).sum().item())

q, k, v, _, beta = make_inputs(n, dk, dv, torch.float32)
S0 = torch.zeros(dk, dv)
o_rec, S_rec = recurrent(q, k, v, g, beta, S0)
o_bad, S_bad = chunk_forward_exp_first(q, k, v, g, beta, S0)
o_ok, S_ok = chunk_forward(q, k, v, g, beta, S0)
print(f"先取指数的 chunk_forward：{n} 行输出里 "
      f"{torch.isnan(o_bad).any(1).sum().item()} 行含 NaN，"
      f"末状态含 NaN {torch.isnan(S_bad).any().item()}")
print(f"先掩码的 chunk_forward：输出最大差 {(o_ok - o_rec).abs().max().item():.2e}"
      f"  末状态最大差 {(S_ok - S_rec).abs().max().item():.2e}")

# !ref nan-bwd +5
m = torch.tensor([True, False])
x1 = torch.tensor([1.0, 100.0], requires_grad=True)
torch.where(m, x1.exp(), torch.zeros(2)).sum().backward()
x2 = torch.tensor([1.0, 100.0], requires_grad=True)
x2.masked_fill(~m, float("-inf")).exp().sum().backward()
print("反向：先 exp 再 where", x1.grad.tolist(), " 先掩码再 exp", x2.grad.tolist())
```

```text title="PyTorch 2.2.2 CPU 上的输出"
块长 64：G_i - G_j 最大 126
  torch.float32  的 exp 在指数超过 88.72 时上溢
  torch.float16  的 exp 在指数超过 11.09 时上溢
先取指数：inf 个数 190  再乘掩码后 NaN 个数 190
先掩码：inf 个数 0  NaN 个数 0
先取指数的 chunk_forward：64 行输出里 19 行含 NaN，末状态含 NaN False
先掩码的 chunk_forward：输出最大差 1.19e-07  末状态最大差 5.96e-08
反向：先 exp 再 where [2.7182817459106445, nan]  先掩码再 exp [2.7182817459106445, 0.0]
```

**说明**：

- 190 个 inf：$$j - i \ge 45$$ 时 $$2(j - i) > 88.72$$，这样的 $$(i, j)$$ 有 $$19 + 18 + \dots + 1 = 190$$ 对。乘掩码把它们变成 NaN（inf × 0 在浮点里是 NaN）；
- `solve_triangular` 只读下三角，`M` 右上角的 NaN 没有进 `U`，末状态也就没事；输出里的 `(q @ k.T) * Gam * causal` 把 NaN 留在右上角，再乘 `U` 时摊进整行：第 0 到第 18 行（右边还有相距 45 以上的 token）全成了 NaN。末状态对、只坏一部分输出，单比末状态的测试抓不到它；
- fp16 的阈值只有 11.09，每个 token $$g = -0.2$$、块长 64 就上溢；bf16 的指数位和 fp32 一样多，阈值同为 88.72；
- 先掩码：`masked_fill(~causal, -inf)` 后 $$e^{-\infty} = 0$$，右上角是精确的 0，之后乘什么都还是 0；
- [反向](#nan-bwd)：用 `torch.where(causal, exp(diff), 0)` 前向不出 NaN，梯度会：被选掉的一边梯度是 0，链式法则里再乘 $$e^{100}$$ 一类的数，0 × inf = NaN。先掩码再取指数，前向反向都干净。

#### 2.2 FLA：取完指数再选

FLA 的分块 kernel 先在整个块上取指数，再用 `tl.where` 选：

```python title="vllm/third_party/flash_linear_attention/ops/chunk_scaled_dot_kkt.py：chunk_scaled_dot_kkt_fwd_kernel（v0.35.0，节选）"
if USE_G:
    p_g = g + bos * H + i_h + o_t * H
    b_g = tl.load(p_g, mask=m_t, other=0.0)
    b_g_diff = b_g[:, None] - b_g[None, :]
    b_A = b_A * exp(b_g_diff)
b_A = b_A * b_beta[:, None]

m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
b_A = tl.where(m_A, b_A, 0)
```

**说明**：

- `tl.where` 是逐元素选择，不做乘法：右上角算出来的 inf 或 NaN 直接被 0 换掉，不会漏进下三角。算块内项的 `chunk_o.py` 同样是先 `exp` 再 `tl.where`；
- `g` 在进这个 kernel 之前已经用 fp32 求过块内前缀和（`chunk_local_cumsum` 的 `output_dtype` 默认 `torch.float`），所以阈值是 88.72，不是 fp16 的 11.09；
- vLLM 里的这几个分块 kernel 只有前向，`tl.where` 在反向里的 NaN 问题不出现。

#### 2.3 SSD：取指数前先截断

Mamba2 的 SSD kernel 在取指数之前把指数截到 0 以下，右上角最大是 $$e^0 = 1$$，再按因果掩码选：

```python title="vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py：_chunk_scan_fwd_kernel（v0.35.0，节选）"
cb *= fast_exp(tl.minimum(dA_cs_m[:, None] - dA_cs_k[None, :], 0.0))
dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size - k, other=0.0).to(tl.float32)
cb *= dt_k
if IS_CAUSAL:
    mask = offs_m[:, None] >= k + offs_k[None, :]
    cb = tl.where(mask, cb, 0.0)
```

三种写法在下三角上的值完全一样，差别只在右上角那一半怎么处理。自己写 PyTorch 参考时用先掩码的写法；写 Triton kernel 时，`tl.where` 和截断都可以。

### 3. kernel 从哪来

vLLM v0.35.0 不依赖 pip 上的 `fla`（flash-linear-attention）或 `mamba_ssm` 包：`requirements/` 下没有它们，代码里也没有 `import fla`、`import mamba_ssm`。需要的 kernel 都改写后放进了仓库。下表「写法」一列里：

- [Triton](# "tip: OpenAI 的 GPU kernel 语言：用 Python 语法写按块处理的 kernel，由编译器生成 GPU 代码；NVIDIA、AMD、Intel 的 GPU 上都能编译。") 是 Python 语法的 kernel 语言，[CuTe DSL](# "tip: NVIDIA CUTLASS 4 提供的 Python DSL：用 Python 写 CuTe 风格的 kernel，运行时编译成 GPU 代码。") 是 [CUTLASS](# "tip: NVIDIA 开源的 C++ 模板库，用来写矩阵乘一类的高性能 kernel。") 的 Python 写法；
- 外部库 [FlashInfer](# "tip: 面向 LLM 推理的 kernel 库，提供 attention、采样、GDN、Mamba 等 kernel；部分 kernel 在第一次调用时现场编译（JIT）。") 给 NVIDIA GPU，[AITER](# "tip: AMD 的 AI Tensor Engine for ROCm：AMD 为自家 GPU 写的一组推理 kernel。") 给 AMD GPU。

| 路径 | 内容 | 写法 | 来源 |
|---|---|---|---|
| `vllm/third_party/flash_linear_attention/ops/` | GDN 的分块 prefill（`chunk.py` 等）、单步 decode（`fused_recurrent.py`、`fused_sigmoid_gating.py`）、L2 归一化、门控 RMSNorm、KDA | Triton | 改写自 flash-linear-attention（MIT 许可，文件头写明含有它的代码） |
| `vllm/model_executor/layers/mamba/ops/ssd_*.py` | Mamba2 的分块 prefill（SSD 五步） | Triton | 改写自 state-spaces/mamba v2.2.4 的 `ssd_combined.py` |
| `vllm/model_executor/layers/mamba/ops/mamba_ssm.py` | Mamba2 的单步 decode（`selective_state_update`） | Triton | 改写自 state-spaces/mamba v2.2.4 的 `selective_state_update.py`；vLLM 另附按 GPU 型号调好的参数（`configs/selective_state_update/` 下 34 个 JSON） |
| `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` | 短卷积的 prefill（`causal_conv1d_fn`）与 decode（`causal_conv1d_update`） | Triton | 改写自 Dao-AILab/causal-conv1d |
| `csrc/mamba/gdn_prefill_conv.cu` | GDN 纯 prefill 时把卷积和门控预处理融成一个 kernel | CUDA C++ | vLLM 自带 |
| `csrc/gdn/fused_gdn_decode_kernel.cu` | GDN 带草稿 token 的 decode：卷积后处理与递推融成一个 kernel | CUDA C++ | vLLM 自带；[ROCm](# "tip: AMD GPU 的软件栈，地位相当于 NVIDIA 的 CUDA。") 上用同名的 Triton 移植 |
| `vllm/model_executor/layers/mamba/ops/gdn_chunk_cutedsl/` | GDN 的分块 prefill，[Blackwell](# "tip: NVIDIA 的一代 GPU 架构，B200 属于这一代，计算能力 10.x。") 专用 | CuTe DSL | vLLM 自带，依赖 `nvidia-cutlass-dsl==4.8.0`（`requirements/cuda.txt:26`） |
| `vllm/model_executor/layers/lightning_attn.py` | Lightning Attention 的 prefill 与 decode | Triton | vLLM 自带 |
| `vllm/model_executor/layers/mamba/ops/cpu/`、`csrc/cpu/mamba_cpu.cpp` | CPU 上 Mamba2 的 SSD 与单步更新 | C++ + PyTorch | vLLM 自带 |
| `csrc/cpu/sgl-kernels/fla.cpp`、`conv.cpp` | CPU 上 GDN 的门控与递推、短卷积 | C++ | 文件头写明改编自 SGLang 的 `sgl-kernel/csrc/cpu` |
| FlashInfer（`flashinfer.gdn_prefill`、`flashinfer.mamba`） | GDN 分块 prefill、Mamba2 单步与分块 | CUDA（部分 [JIT](# "tip: just-in-time，第一次调用时才现场编译 kernel，编译结果缓存起来下次直接用。")） | 外部库，`flashinfer-python==0.7.6.post1`（`requirements/cuda.txt:13`） |
| AITER、`_rocm_C` | ROCm 上的 GDN prefill（[FlyDSL](# "tip: 随 AMD 的 AITER 安装的 Python kernel 语言（包名 flydsl），按线程写 kernel。")、[HIP](# "tip: ROCm 里仿 CUDA 的编程接口，CUDA 源码大多能机械地转成 HIP。")） | — | AITER 是外部库；HIP kernel 只在 RDNA3.5 构建 |

表：v0.35.0 里线性注意力与 SSM 的 kernel 从哪来

**说明**：

- 放进仓库而不是钉版本依赖，是[《算子的实现路线》](/operator-implementation-routes.html#6-调外部库用别人写好的-kernel自己只写一层封装)里「调外部库」的一种变体：省掉了一个版本钉，代价是上游的修复要手动同步；
- `vllm/third_party/flash_linear_attention/ops/` 下 20 个 `.py`、`vllm/model_executor/layers/mamba/` 下 42 个 `.py`（含子目录）。

[^q0]: 因为两边的 token 数不同，适合的算法不同。递推式有三种算法（逐 token、整段矩阵、按块），结果相同，成本不同。prefill 一次几千个 token，逐 token 要串行几千步且用不上矩阵乘单元，所以用按块：块内是矩阵乘，块间只串行传一个状态，GDN 块长 64 时 4096 个 token 串行 64 步。decode 每个请求只有 1 个 token，按块没有意义，单步 kernel 一次做完「读槽位、更新、写回」。两套 kernel 读写同一个槽位，所以能接力。详见[第二章第 5 节](#5-同一个结果的三种算法)和[第五章](#五vllm-的-gdn-是怎么做的)。
[^q1]: 一个 token 要减的旧值，来自块起点的状态和块内前面各 token 写进去的 $$u$$。后者的系数只由 k 和衰减决定，能先用矩阵乘一次算好，于是整块的 $$u$$ 满足一个下三角方程组，一次解出来。再把块起点状态从右端拆出去，连解方程也能各块同时做，沿块排队的只剩一次矩阵乘和一次状态更新。详见[第三章第 2 节](#2-一块之内解一个方程组)和[第 5 节](#5-把块起点状态拆出方程组u-和-w)。
[^q2]: 分两层。层的类型定后端，一对一，没有优先级表；层的构造函数再按平台、维度、数据类型和命令行开关选 kernel。GDN 的 prefill 默认 `auto`：H100、满足条件的 10.x 和 12.x 上用 FlashInfer，MI300 一类用 AITER FlyDSL，gfx1151 用 HIP，其余用 Triton/FLA。Mamba2 默认 Triton，FlashInfer 要显式打开。详见[第七章](#七什么时候选哪种)。
