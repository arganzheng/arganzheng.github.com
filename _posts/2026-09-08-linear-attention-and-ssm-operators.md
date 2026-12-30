---
layout: post
series: operator-development
title: "算子开发（06）：线性注意力与 SSM：带定长递推状态的算子"
subtitle: "Linear Attention and SSM Operators: Fixed-Size Recurrent State, Chunked Prefill Scan, Per-Step Decode Update and Hybrid Cache Integration"
tags: [Operator, Kernel, vLLM, Mamba, Linear-Attention, SSM, KV-Cache, AI-Infra]
catalog: true
---

> **更新 @2026-12-20**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。Triton kernel 的运行输出取自 Triton 3.9.0 的解释器（kernel 按 3.8.0 写，3.9.0 晚于本文日期）。

先交代背景。**线性注意力**是把 attention 的计算换了个顺序：去掉 softmax，每个 token 的 K、V 先乘起来、加进一个固定大小的矩阵 S，新来的 q 只读 S：

![同样三个 token：普通 attention 与线性 attention 的计算顺序](/img/in-post/long-context-cost-linear-vs-softmax.svg)

- **为什么引入**：普通 attention 要留着每个历史 token 的 K、V，上下文越长，占的显存和每步要读的都越多。S 的大小固定，读 10 个 token 和读 10 万个一样大；
- **代价**：历史被压进一个小矩阵，单独某一条不一定还取得准。所以实际模型大多隔几层留一层普通 attention；
- **现在是主流吗**：混合着用，已经是主流选项之一，Qwen3.5 整个系列、Kimi、GLM 的一些型号都这样做；全部换成线性层的大模型很少见。也有不走这条路的，DeepSeek-V4 用的是稀疏 attention，MiniMax 用过之后在 M2 又回到了普通 attention。

**SSM**（状态空间模型，代表是 Mamba）不是从 attention 改来的，但同样是「一个固定大小的状态，每个 token 更新一次」，算子的写法和线性注意力几乎一样，所以放在一篇里讲。这几点的来龙去脉、各模型的层比例见[《长上下文的成本与结构手段》的「线性 attention 是什么，为什么引入」](/long-context-cost-and-structural-remedies.html#1-线性-attention-是什么为什么引入)和[「现在是主流吗」](/long-context-cost-and-structural-remedies.html#5-现在是主流吗混合架构的层比例)。

本文讲它在引擎里怎么实现。Qwen3-Next-80B-A3B 有 48 层，每 4 层里只有 1 层是 attention，另外 3 层是 [Gated DeltaNet](# "tip: 一种线性注意力：每个 head 维护一个定长的状态矩阵，每来一个 token 先按门控遗忘一部分，再按 delta rule 改写状态里与这个 key 相关的那部分。论文 arXiv 2412.06464。")（下文简称 GDN）。两种层在模型代码里各是一行：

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

[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)讲的 attention 层要读一块跨步存在、随序列增长的 KV cache。GDN 层也绑一份跨步的状态，但它**不随序列增长**：每个请求在每个 GDN 层只有一个 conv_state（最近 3 个卷积输入）和一个 ssm_state（一组递推状态矩阵），Qwen3-Next 上合计约 1.05 MiB，第 10 个 token 和第 10 万个 token 时一样大。每来一个 token，这份状态被**原地改写**一次。[Mamba2](# "tip: 一种状态空间模型（SSM，state space model）层：每个 head 维护一个定长状态，每个 token 按输入决定的衰减系数把旧状态缩小，再加上这个 token 的贡献。论文 arXiv 2405.21060。") 一类的 SSM 层、Ring-linear 一类的线性注意力层也是这样。

这类层在 vLLM 里沿用了 attention 后端那一套框架：一个后端类、一个每步建元数据的 builder、一块从 KV cache 池里分出来的显存。本文的核心问题是：

> **这类层和 attention 后端一样要连「状态布局 + 每步元数据」一起交，它们差在哪里？[^q0] 同一个递推式，为什么 prefill 和 decode 要用两套 kernel？[^q1] 状态是覆盖式更新的，[prefix caching](# "tip: 多个请求有相同的开头（如同一段 system prompt）时，后来的请求直接复用先来的请求算好的缓存，从相同部分的末尾接着算。") 和[投机解码](# "tip: 先用一个小模型或额外的头一次猜出 K 个 token，再让大模型一步验证这 K 个 token，接受前面猜对的那几个。")要回到过去的某个状态时怎么办？[^q2]**

> **这类算子绑的是一份定长、原地改写的递推状态。状态的形状由层的维度定死，在启动时随 KV cache 一起分配；用哪个后端由层的类型定，用哪个 kernel 在构造层时按平台定；prefill 用「块内矩阵乘、块间传状态」的按块扫描 kernel，decode 用「读一个状态、更新一次、写回」的单步 kernel；要回到过去，只能靠提前把那个时刻的状态另存一份。**

递推式本身的推导（线性注意力为什么能写成递推、三种算法的成本、delta rule 的含义）见《现代 LLM 结构》的[《长上下文的成本与结构手段》](/long-context-cost-and-structural-remedies.html#四换掉-attention线性-attentionssm-与混合架构)，本文只把实现要用到的部分重写一遍。

## 一、总览

本文先讲这类层算什么、自己怎么写，再看 vLLM 的实现，最后讲接进引擎。和[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)、[《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html)用同一个骨架，方便逐章对照两类状态的差别；多出来的是第七章：状态每步都被覆盖，要回到过去的某个时刻怎么办。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：本篇主线：从递推式到一个接进 vLLM 的 GDN / Mamba2 层
flowchart TB
    subgraph GA["算什么、怎么写（第二、三章）"]
        direction TB
        C2["<b>这类层算什么（第二章）</b><br/>• 线性注意力、Gated DeltaNet、Mamba2 的递推式<br/>• 短卷积与 conv_state<br/>• 逐 token、整段矩阵、按块：三种算法同一结果"]
        C3["<b>自己实现一个最小的（第三章）</b><br/>• 逐 token 递推、按块并行<br/>• 先掩码再取指数、拆出 u 和 w<br/>• decode 一步：CPU 参考与 Triton kernel<br/>• 状态占多少字节"]
        C2 -- "把手算的三种算法写成代码" --> C3
    end
    subgraph GB["现有实现与选择（第四到六章）"]
        direction TB
        C4["<b>vLLM 的 GDN（第四章）</b><br/>• 一批 token 怎样分到两套 kernel<br/>• prefill 的六步、decode 的一步<br/>• 状态在显存里怎么放"]
        C5["<b>Mamba2 与其他实现（第五章）</b><br/>• SSD 五步与单步更新<br/>• 短卷积、Lightning Attention"]
        C6["<b>什么时候选哪种（第六章）</b><br/>• 层的类型定后端，层里再选 kernel"]
        C4 -- "换一种层，骨架不变" --> C5
        C5 -- "一个层有几套 kernel，怎么挑" --> C6
    end
    subgraph GC["接进引擎与验收（第七到九章）"]
        direction TB
        C7["<b>怎样回到过去的状态（第七章）</b><br/>• prefix caching：存快照<br/>• 投机解码：每个 token 一个槽位<br/>• ReplaySSM：检查点加重放"]
        C8["<b>接进 vLLM（第八章）</b><br/>• 后端两个类，计算在层里<br/>• 每步元数据、和 KV cache 共用块池<br/>• CUDA Graph"]
        C9["<b>测试与验收（第九章）</b><br/>• 和逐 token 递推比、容忍度"]
        C7 -- "这些槽位由引擎分配和传递" --> C8
        C8 -- "写完怎么验" --> C9
    end
    C3 -- "真实 kernel 走的是同样的步骤" --> C4
    C6 -- "单步算完了，还要能退回去" --> C7
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 a
    class C4,C5,C6 b
    class C7,C8,C9 c
```

**说明**：

- **算什么**：三种层的公式，以及它们为什么都是「带衰减的线性注意力」；同一组数用三种算法各算一遍（[第二章](#二这类层算什么)）；
- **自己写**：CPU 上的 PyTorch 代码加一个 Triton kernel，和逐 token 的结果对上（[第三章](#三自己实现一个最小的)）；
- **vLLM 的 GDN**：一层里 decode 和 prefill 各调哪些 kernel，状态在显存里怎么放（[第四章](#四vllm-的-gdn-是怎么做的)）；
- **其他实现**：Mamba2、短卷积、Lightning Attention（[第五章](#五mamba2-与其他实现)）；
- **怎么选**：没有 attention 那样的优先级表，后端由层的类型一对一定下（[第六章](#六什么时候选哪种)）；
- **回到过去**：三种办法各多存什么（[第七章](#七怎样回到过去的状态)）；
- **接进引擎**：后端类、元数据、块池、CUDA Graph（[第八章](#八接进-vllm)）；
- **测试**：和谁比、容忍度（[第九章](#九测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 这类层算什么 | 线性注意力<br/>Gated DeltaNet<br/>Mamba2<br/>短卷积与 conv_state<br/>三种算法：逐 token、整段矩阵、按块<br/>Mamba-1 差在哪 |
| 三 | 自己实现一个最小的 | 逐 token 递推<br/>按块并行<br/>两种算法对照<br/>先掩码再取指数<br/>拆出 u 和 w<br/>decode 一步与状态槽位<br/>Triton kernel<br/>conv_state<br/>状态占多少字节 |
| 四 | vLLM 的 GDN | 一层的一次调用<br/>prefill 的六步<br/>其余几套 prefill kernel<br/>decode 的 kernel<br/>状态布局 |
| 五 | Mamba2 与其他实现 | Mamba2<br/>短卷积<br/>Lightning Attention<br/>对比表 |
| 六 | 什么时候选哪种 | 两层选择<br/>GDN 的 kernel<br/>Mamba2 的开关<br/>CPU<br/>判断表 |
| 七 | 怎样回到过去的状态 | prefix caching<br/>投机解码<br/>ReplaySSM<br/>三种办法对比 |
| 八 | 接进 vLLM | 和 attention 后端对照<br/>层要实现的方法<br/>每步的元数据<br/>和 KV cache 共用块池<br/>CUDA Graph<br/>加一种新层的清单 |
| 九 | 测试与验收 | 和逐 token 递推比<br/>测试文件<br/>确认选中了哪个 kernel |
| 十 | 本文小结 |  |
| 十一 | 自测 | 10 道题 |
| 十二 | 附录 | Mamba-1 的并行前缀扫描<br/>kernel 从哪来 |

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

这就是 Mamba2 论文说的 SSD（state space duality）：Mamba2 是一种 key、query 维度为 $$N$$、衰减为标量的线性注意力。所以下面的按块算法对三种层都适用，第三章的代码也只写一套。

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

GDN 的块内多一步：每个 token 写进状态的 $$u_i$$ 要先减旧值，旧值里又有块内前面的 token 刚写的，所以整块的 $$u$$ 满足一个 $$C \times C$$ 的下三角方程组（推导见[《长上下文的成本与结构手段》的「同一个算式的三种算法」](/long-context-cost-and-structural-remedies.html#4-同一个算式的三种算法递归并行分块)一节）。[第三章第 2 节](#2-按块并行)的代码会把它解出来。

### 6. 能按块，靠的是一个 head 只有一个衰减

按块算法能把衰减提到求和外面，是因为一个 token 的衰减是一个数。Mamba2 的前身 Mamba（下文叫 Mamba-1）不是这样，它的每个状态元素都有自己的衰减：

![Mamba-1 与 Mamba-2：一个 token 的衰减形状与块内矩阵](/img/in-post/linear-attention-and-ssm-operators-mamba1-vs-mamba2.svg)

- **左边 Mamba-1**：每格一个衰减系数，块内的系数表每个通道一张，而且算每一格都要把 $$N$$ 个不同的指数加起来，写不成矩阵乘；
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

vLLM v0.35.0 里只有 Mamba-2 这一形的 prefill kernel，后面讲的都是它。Mamba-1 的公式和并行前缀扫描放在[附录第 1 节](#1-mamba-1-的并行前缀扫描)，不影响后面的内容。

## 三、自己实现一个最小的

这一章的代码只用 PyTorch，在 CPU 上跑。一个 head 的 q、k 是 `[T, d_k]`，v 是 `[T, d_v]`，门控 `g`（log 空间的衰减）、`beta` 是 `[T]`，状态按 $$[d_k, d_v]$$ 存。

### 1. 逐 token 递推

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

### 2. 按块并行

对照第二章第 5 节「按块」那张图：先在块内算出每个 token 要写的内容 $$U$$，再算两项输出，最后把块末状态递给下一块。

把一块内的 $$n$$ 个 token 一次算完。记块内的累计 log 衰减 $$G_i = \sum_{j \le i} g_j$$，$$\gamma_i = e^{G_i}$$（块起点状态衰减到第 $$i$$ 个 token 的系数），$$\Gamma_{ij} = \gamma_i / \gamma_j$$（第 $$j$$ 个 token 写进去的东西衰减到第 $$i$$ 个 token 的系数）。块内的 $$u$$ 满足：

$$
u_i + \sum_{j<i} \beta_i\, \Gamma_{ij}\,(k_i^\top k_j)\, u_j = \beta_i\big(v_i - \gamma_i\, S_0^\top k_i\big)
$$

左边是一个下三角、对角线为 1 的矩阵乘 $$U$$，右边只和块起点的状态 $$S_0$$ 有关。解出 $$U$$ 后，输出和块末状态都是矩阵乘：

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

- [`Gam`](#ch-gam) 是块内两两之间的衰减比 $$\Gamma_{ij}$$，只有 $$j \le i$$ 有意义。`j > i` 的位置先填成 $$-\infty$$ 再取指数，得到的是精确的 0；反过来先取指数再乘掩码，块长 64 时会出 NaN，见[第 4 节](#4-块内衰减比要先掩码再取指数)；
- [`M` 和 `R`](#ch-m) 是上面方程组的左右两边。`k @ k.T` 是块内 key 两两的内积，乘上衰减比 `Gam`、`beta`，`tril(-1)` 只留严格下三角；
- [`solve_triangular`](#ch-solve) 解出整块的 $$U$$。$$U$$ 就是这一块里每个 token 真正写进状态的值；
- [输出](#ch-out)是块间项（用 $$q$$ 读块起点的状态，乘衰减 $$\gamma_i$$）加块内项（一个下三角的 $$n \times n$$ 矩阵乘 $$U$$），和第二章第 5 节的式子同形，只是 $$v$$ 换成了 $$U$$；
- [块末状态](#ch-state)是起点状态衰减到块末，再加上每个 token 写进去的 $$k_j u_j^\top$$ 衰减到块末；
- [外层循环](#ch-loop)是唯一串行的地方：块 $$c$$ 要等块 $$c-1$$ 的末状态。

`delta=False` 时 `U = v`，这就是带衰减的线性注意力的按块算法，Mamba2 也走这条路。

### 3. 两种算法对得上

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
- float32 下的差在 $$10^{-7}$$ 量级。真实 kernel 用 bf16 输入、fp32 累加，块内矩阵乘和逐步更新的舍入顺序不同，差会大得多，第九章的容忍度就是按这个定的。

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

### 4. 块内衰减比要先掩码再取指数

![块内衰减：先取指数会出 NaN，先掩码不会](/img/in-post/linear-attention-and-ssm-operators-mask-then-exp.svg)

图里为了只画 4 × 4，把衰减取得很强（$$g = -30$$）。真实的块长是 64，$$g = -2$$ 就会出同样的问题。

`Gam` 里 $$j > i$$ 的那一半用不上，去掉它的顺序有讲究。$$g_t < 0$$，块内累计的 $$G$$ 单调递减；$$j > i$$ 时 $$G_i - G_j = -\sum_{i < m \le j} g_m > 0$$，取指数得到一个大于 1 的数，块越长、衰减越强就越大。GDN 的块长是 64，衰减强的 head 每个 token 的 $$g$$ 到 $$-2$$（$$\alpha = e^{-2} \approx 0.135$$）时，右上角是 $$e^{63 \times 2} = e^{126}$$，而 fp32 的 `exp` 在指数超过 88.72 时就上溢成 inf。

先取指数、再乘掩码的写法是这样的（其余和第 2 节的 `chunk_forward` 相同）：

```python title="反例：先对整个 n × n 取指数，再乘掩码"
Gam = torch.exp(G[:, None] - G[None, :])             # 上三角是 exp(正数)
lower = torch.tril(torch.ones(n, n, dtype=q.dtype), -1)
M = beta[:, None] * Gam * (k @ k.T) * lower          # inf * 0 = NaN
...
causal = torch.tril(torch.ones(n, n, dtype=q.dtype))
out = gam[:, None] * (q @ S0) + ((q @ k.T) * Gam * causal) @ U
```

把它记作 `chunk_forward_exp_first`，在块长 64、每个 token $$g = -2$$ 的 fp32 输入上和第 2 节的写法、逐 token 递推比，再看一眼反向：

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

真实 kernel 有两种处理办法。FLA 的分块 kernel 先在整个块上取指数，再用 `tl.where` 选：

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

- `tl.where` 是逐元素选择，不做乘法：右上角算出来的 inf 或 NaN 直接被 0 换掉，不会漏进下三角（`chunk_scaled_dot_kkt.py:85–93`；算块内项的 `chunk_o.py:118–126` 同样是先 `exp` 再 `tl.where`）；
- `g` 在进这个 kernel 之前已经用 fp32 求过块内前缀和（`chunk_local_cumsum` 的 `output_dtype` 默认 `torch.float`，`cumsum.py:216–223`），所以阈值是 88.72，不是 fp16 的 11.09；
- vLLM 拷进来的这几个分块 kernel 只有前向，`tl.where` 在反向里的 NaN 问题不出现。

Mamba2 的 SSD kernel 用另一种办法：取指数之前把指数截到 0 以下，右上角最大是 $$e^0 = 1$$，再按因果掩码选（`ssd_chunk_scan.py:440–445`）：

```python title="vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py：_chunk_scan_fwd_kernel（v0.35.0，节选）"
cb *= fast_exp(tl.minimum(dA_cs_m[:, None] - dA_cs_k[None, :], 0.0))
dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size - k, other=0.0).to(tl.float32)
cb *= dt_k
if IS_CAUSAL:
    mask = offs_m[:, None] >= k + offs_k[None, :]
    cb = tl.where(mask, cb, 0.0)
```

三种写法在下三角上的值完全一样，差别只在右上角那一半怎么处理。自己写 PyTorch 参考时用先掩码的写法；写 Triton kernel 时，`tl.where` 和截断都可以，但不能用乘以 0/1 掩码代替选择。

### 5. 把块起点状态拆出方程组：u 和 w

![把进来的状态拆出方程组：排队的部分变短](/img/in-post/linear-attention-and-ssm-operators-split-u-w.svg)

第 2 节的右端项 `R` 里有块起点状态 $$S_0$$，所以第 $$c$$ 块的方程组要等第 $$c-1$$ 块算完才能解，解方程这一步也成了串行的。左边的 $$(I + M)$$ 只和本块的 $$k$$、$$g$$、$$\beta$$ 有关，方程又是线性的，可以把右端项拆成两半分别解：

$$
U = (I + M)^{-1}\beta\,(v - \gamma\, k S_0) = \underbrace{(I + M)^{-1}\beta v}_{u} - \underbrace{(I + M)^{-1}\beta\gamma k}_{w}\; S_0
$$

$$u$$ 是 $$[n, d_v]$$，$$w$$ 是 $$[n, d_k]$$，两个都与 $$S_0$$ 无关，所有块可以同时算；沿块串行的只剩 $$U = u - w S$$ 这一次 $$[n, d_k] \times [d_k, d_v]$$ 的矩阵乘和状态更新：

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
- 初始状态取了随机的非零值，相当于 chunked prefill 的续算，验证的正是 $$S_0$$ 拆得对不对；
- 第四章第 2 节的 FLA 六步就是这个拆法：`solve_tril` 和 `recompute_w_u_fwd` 是第一遍，`chunk_gated_delta_rule_fwd_h` 里的 `b_v = u - w @ h` 是第二遍。这个拆法叫[WY 表示](# "tip: 把若干个 Householder 型的秩一更新的连乘，写成单位阵减一个低秩矩阵乘积的形式，这样一串更新可以一次用矩阵乘做完。")，来自 [DeltaNet 的并行化论文](https://arxiv.org/abs/2406.06484)。

### 6. decode 一步：读槽位、更新、写回

引擎里的状态不是一个个单独的张量，而是一个大张量按请求分槽位：`state_pool[slot]` 是一个请求的状态。decode 一步从槽位读出状态，更新一次，再原地写回：

![状态按槽位存放：decode 读一次写一次，prefill 只写末状态](/img/in-post/linear-attention-and-ssm-operators-state-slots.svg)

和 KV cache 的差别一眼能看出来：R1 已经算了 7 个 token，仍然只占槽位 3 这一格。写成代码：

```python title="decode 一步：从槽位读状态，更新一次，原地写回"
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

这里的「0 号留作空槽」和 vLLM 一致：块号 0 是空块（`NULL_BLOCK_ID = 0`，`vllm/v1/attention/backends/utils.py:56`），[CUDA Graph](# "tip: CUDA 的一个功能：把一串 kernel 调用连同它们的参数录下来，之后一次提交重放。只录了几档 batch 大小，真实 batch 要补齐到最近的一档。") 补齐出来的行都指向它，单步 kernel 读到 0 号直接返回（`vllm/third_party/flash_linear_attention/ops/fused_recurrent.py:114–116`）。

### 7. 用 Triton 写 GPU 版：decode 一步

第 6 节的 `decode_step` 搬到 GPU 上，算的东西不变，难在数据怎么找、怎么分：

1. **按槽位找状态**：一个 batch 里各请求的状态散在大张量的不同槽位里，kernel 拿 `state_indices` 查自己的槽位；补齐的行指向 0 号空块，要早退，不碰任何状态；
2. **状态块一直留在寄存器里**：一步 decode 读写整个状态（Qwen3-Next 一个 GDN 层 1 MiB），每个元素只做几次乘加，耗时取决于搬多少字节。读进来、更新、写回在同一个 program 里一次做完，中间不落显存；
3. **形状不整齐**：`tl.arange` 的长度必须是 2 的幂，$$d_k$$、$$d_v$$ 不是块长的整数倍时，越界的行列靠掩码挡住；
4. **精度**：状态存成 bf16 或 fp32，读进来一律转成 fp32 再算。

**怎么分工。** 状态池按 `[num_slots, HV, V, K]` 连续存放：每个槽位、每个 value head 一个 $$[d_v, d_k]$$ 的矩阵，和 vLLM 的 GDN ssm_state 一样是第 1 节 $$S$$ 的转置。一个 program 负责（一个请求，一个 value head，$$d_v$$ 方向的一段 `BV` 行），读写这个 head 状态里 `[BV, BK]` 的一块；`BK` 是 $$d_k$$ 向上取的 2 的幂，整个 $$d_k$$ 放进一块。grid 开两维：`(cdiv(V, BV), N × HV)`。Triton 里 program、`tl.arange`、带掩码的 `tl.load` / `tl.store` 是什么，见《GPU Kernel 工程》的[《Triton——块级编程与编译器的边界》的「四个原语」](/triton-block-level-programming.html#2-四个原语program_idarangeloadstoremask)一节。

![一个 program 读写的状态块：按 state_indices 找槽位，掩码挡住越界的行列](/img/in-post/linear-attention-and-ssm-operators-triton-decode-tile.svg)

**说明**：

- 这张图用的是下面测试的尺寸，不是 R0–R4：为了看清掩码，$$d_k$$、$$d_v$$ 要取得不整齐。4 个请求、2 个 key head、4 个 value head，$$d_k = 20$$、$$d_v = 24$$，`BK = 32`、`BV = 16`，grid 是 `(2, 16)`，一共 32 个 program；
- 请求 1 指向 0 号空块，它的 8 个 program 只把输出写成 0 就返回；
- 高亮的是 `program_id = (1, 2)`：请求 0、value head 2、$$d_v$$ 方向第 2 段。它的 16 行里只有 8 行（行 16–23）在 $$d_v = 24$$ 以内，32 列里只有 20 列在 $$d_k = 20$$ 以内，其余靠掩码不读不写。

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
- [查槽位](#tri-slot)：`<= 0` 和 vLLM 的单步 kernel 一样（`fused_recurrent.py:115`、`:301`），0 号是空块，`PAD_SLOT_ID = -1`（`vllm/v1/attention/backends/utils.py:55`）也一起挡住。早退前把输出写成 0，也和 vLLM 的 packed decode 一致（`fused_recurrent.py:301–304`）；
- [状态指针](#tri-ptr)：连续存放的 `[num_slots, HV, V, K]` 里，元素 `[slot, i_hv, r, c]` 的偏移是 `slot × HV·V·K + i_hv × V·K + r × K + c`。`o_v[:, None]` 和 `o_k[None, :]` 广播出 `[BV, BK]` 个地址，一次 `tl.load` 把整块读进寄存器。`slot` 先转成 int64：槽位号乘上一个槽位的元素数（Qwen3-Next 上 52 万多），几千个槽位就超出 int32；
- [四行更新](#tri-upd)和第 1 节的 `recurrent` 一行对一行（下表）。状态按 $$[d_v, d_k]$$ 存，所以 `S.T @ k` 在这里是「每行乘 `b_k` 再按行求和」；
- 每一步都是矩阵乘向量，没有 `tl.dot`：Tensor Core 帮不上忙，时间花在读写 `b_h` 上，这正是第七章第 3 节 ReplaySSM 想省的东西；
- [写回](#tri-store)用读进来时的同一组地址。不同 program 写的是互不重叠的块（不同请求的槽位不同；同一请求的不同 head、不同段落在不同地址），不需要同步。

| `recurrent`（CPU 参考） | kernel | 做什么 |
|---|---|---|
| `S = alpha * S` | `b_h *= tl.exp(b_g)` | 衰减 |
| `u = beta[t] * (v[t] - S.T @ k[t])` | `b_u = b_beta * (b_v - tl.sum(b_h * b_k[None, :], 1))` | delta 修正 |
| `S = S + torch.outer(k[t], u)` | `b_h += b_u[:, None] * b_k[None, :]` | 外积更新 |
| `out.append(S.T @ q[t])` | `b_o = tl.sum(b_h * b_q[None, :], 1)` | 读出 |

表：Triton kernel 与 CPU 参考逐行对应

和 vLLM v0.35.0 的 `fused_recurrent_gated_delta_rule_packed_decode`（`fused_recurrent.py:257–340` 是 kernel，`:438–524` 是启动函数）比，结构相同，多了三样：

- 输入是卷积后拼在一起的 `mixed_qkv`，q、k、v 按偏移从同一行里取；$$g$$、$$\beta$$ 在 kernel 里由 `A_log`、`a`、`dt_bias`、`b` 现算，q、k 的 L2 归一化和 $$1/\sqrt{d_k}$$ 缩放也在 kernel 里做；
- `BV` 默认取 `min(next_power_of_2(V), 32)`，再按卡调：B200 一类上 batch × head 不超过 64 时取 4，fp32 状态取 8；H200 上 fp32 状态取 4（`fused_recurrent.py:460–480`）；`num_warps = 1`（`:482`）；
- batch × head 超过 65535 时 grid 改成三维 `(NV, HV, B)`，因为 CUDA 的 grid 第 2、3 维最大 65535（`:491–494`）。

对拍用 CPU 参考：每个请求、每个 value head 调一次 `recurrent` 走一步，覆盖多个请求、[GQA](# "tip: Grouped-Query Attention：几个 value head 共用一组 key head，这里是 4 个 value head、2 个 key head。")、一个空槽位、$$d_k$$ 和 $$d_v$$ 都不是块长的整数倍，并连走两步，第二步读的是第一步写回的状态：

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

```text title="triton_gdn_decode.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.14.0 CPU、Triton 3.9.0）"
设备 cpu；N=4，H=2，HV=4，K=20，V=24；state_indices=[3, 0, 1, 5]
第 1 步：输出最大差 2.38e-07，状态最大差 2.38e-07，allclose True
第 2 步：输出最大差 2.38e-07，状态最大差 2.38e-07，allclose True
空槽位和没被引用的槽位 [0, 2, 4] 原样未动：True
空槽位那一行的输出全为 0：True
```

**说明**：

- 没有 GPU 时用 `TRITON_INTERPRET=1 python triton_gdn_decode.py`：Triton 的解释器在 CPU 上逐个 program 执行 kernel，张量放在 CPU 上，32 个 program 几秒跑完；
- 除了输出和状态对得上，还检查两件事：空槽位 0 和没被任何请求引用的槽位 2、4 一个字节都没变，空槽位那一行的输出全是 0。少了其中任何一条，CUDA Graph 补齐的行就可能改写别人的状态；
- 容忍度取 `atol = 1e-5`：两边都是 fp32，差别只来自求和顺序。状态存 bf16 时要放宽到第九章那一档。

### 8. conv_state

就是第二章第 4 节那张图的两种走法：prefill 把历史接在前面一次卷完，decode 每步拼一个 4 格的窗口。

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

`conv_update` 和 vLLM 的 CPU 回退实现 `causal_conv1d_update_torch`（`vllm/model_executor/layers/mamba/ops/cpu/causal_conv1d.py:119`）是同一个做法：拼上历史、卷积、把最后 `state_len` 列拷回 conv_state。

### 9. 状态占多少字节

![一层里一个请求：attention 的 KV 与 GDN 的状态各占多少](/img/in-post/linear-attention-and-ssm-operators-state-vs-kv.svg)

按 Qwen3-Next 的维度、bf16、[TP](# "tip: Tensor Parallelism，张量并行：把一层按 head 切到多张卡上，每张卡只存自己那几个 head 的权重和状态。") = 1，套 v0.35.0 的形状公式（`MambaStateShapeCalculator.gated_delta_net_state_shape`，`vllm/model_executor/layers/mamba/mamba_utils.py:266`）：

```python title="一个 GDN 层的状态字节数，和一个 attention 层每 token 的 KV 比"
BF16 = 2
layers, full_interval = 48, 4
n_full = layers // full_interval            # 12 层 full attention
n_gdn = layers - n_full                     # 36 层 GDN
nk, nv, dk, dv, conv_k = 16, 32, 128, 128, 4
kv_heads, head_dim = 2, 256

# 一个 GDN 层的两份状态
conv_dim = dk * nk * 2 + dv * nv            # q、k、v 三段拼在一起过卷积
conv_shape = (conv_k - 1, conv_dim)         # 默认 SD 布局：[width-1, dim]
ssm_shape = (nv, dv, dk)                    # [value head, V, K]
conv_bytes = (conv_k - 1) * conv_dim * BF16
ssm_bytes = nv * dv * dk * BF16
page = conv_bytes + ssm_bytes
print(f"conv_state {conv_shape}: {conv_bytes:,} B")
print(f"ssm_state  {ssm_shape}: {ssm_bytes:,} B")
print(f"一个 GDN 层一个请求：{page:,} B = {page / 2**20:.3f} MiB")
print(f"36 层 GDN 一个请求：{n_gdn * page:,} B = {n_gdn * page / 2**20:.2f} MiB，与序列长度无关")

# 同样一个 attention 层每个 token 的 KV
kv_per_tok = 2 * kv_heads * head_dim * BF16
print(f"一个 attention 层每 token 的 KV：{kv_per_tok:,} B")
print(f"一个 GDN 层的状态 = 一个 attention 层 {page / kv_per_tok:.0f} 个 token 的 KV")
print()
print(f"{'上下文':>8} {'12 层 KV':>12} {'36 层 GDN 状态':>14} {'若 48 层全是 attention':>22}")
for ctx in (1024, 4096, 32768, 262144):
    kv12 = n_full * kv_per_tok * ctx
    kv48 = layers * kv_per_tok * ctx
    print(f"{ctx:>8} {kv12 / 2**20:>9.0f} MiB {n_gdn * page / 2**20:>11.1f} MiB {kv48 / 2**20:>19.0f} MiB")
```

```text title="Python 3.12 上的输出"
conv_state (3, 8192): 49,152 B
ssm_state  (32, 128, 128): 1,048,576 B
一个 GDN 层一个请求：1,097,728 B = 1.047 MiB
36 层 GDN 一个请求：39,518,208 B = 37.69 MiB，与序列长度无关
一个 attention 层每 token 的 KV：2,048 B
一个 GDN 层的状态 = 一个 attention 层 536 个 token 的 KV

     上下文      12 层 KV    36 层 GDN 状态     若 48 层全是 attention
    1024        24 MiB        37.7 MiB                  96 MiB
    4096        96 MiB        37.7 MiB                 384 MiB
   32768       768 MiB        37.7 MiB                3072 MiB
  262144      6144 MiB        37.7 MiB               24576 MiB
```

**说明**：

- 一个 attention 层每 token 的 KV 是 K、V 各 $$2 \times 256$$ 个 bf16，2048 字节；一个 GDN 层的状态相当于 536 个 token 的 KV。短请求（几百个 token）上 GDN 状态反而比 KV 大，过了几千个 token 才明显省；
- 36 层 GDN 的状态和上下文长度无关，一直是 37.7 MiB；随上下文增长的只剩 12 层 attention 的 KV，是 48 层全 attention 的 1/4；
- ssm_state 占一个 GDN 层状态的 95.5%。它的数据类型默认跟模型一致（bf16），可以用 `--mamba-ssm-cache-dtype float32` 单独改成 fp32，那时 ssm_state 翻倍。

## 四、vLLM 的 GDN 是怎么做的

GDN 的 kernel 大多拷自 flash-linear-attention（下文简称 FLA），用 Triton 写，放在 `vllm/third_party/flash_linear_attention/ops/`；各个 kernel 的来源见[附录第 2 节](#2-kernel-从哪来)。

### 1. 一层 GDN 的一次调用

`QwenGatedDeltaNetAttention.forward_cuda`（`qwen_gdn_linear_attn.py:1453`）分三段：输入投影、核心算子、门控归一化与输出投影。核心算子是一个注册过的 PyTorch 算子 `vllm::qwen_gdn_attention_core`（`qwen_gdn_linear_attn.py:2961`），里面调 `_forward_core`（`qwen_gdn_linear_attn.py:1970`）。它把本步的 token 按请求分成 decode 和 prefill 两段，各走各的 kernel：

![一层 GDN：同一批里 decode 和 prefill 各走各的 kernel](/img/in-post/linear-attention-and-ssm-operators-batch-split.svg)

把纯 prefill、纯 decode 的 batch 也算上，完整的分法是：

| 步骤 | prefill 的 token | decode 的 token | 读写的状态 |
|---|---|---|---|
| 短卷积 | 纯 prefill 的 batch：`gdn_prefill_conv`（CUDA，卷积和门控预处理一起做）<br/>否则：`causal_conv1d_fn` | `causal_conv1d_update` | conv_state：读、写 |
| 门控预处理 | `fused_post_conv_prep`：拆 q、k、v，L2 归一化，算 $$g$$、$$\beta$$ | 并进下一步的 kernel | 无 |
| 递推 | 分块 kernel，由第六章第 2 节选定：Triton/FLA 时先用 `gather_initial_states` 把各请求的状态收拢成连续张量，再调 `chunk_gated_delta_rule`；FlashInfer 时走 `_forward_flashinfer_prefill`<br/>算完都用 `scatter_states` 把末状态写回槽位 | 纯 decode 的 batch：`fused_recurrent_gated_delta_rule_packed_decode`，门控、L2 归一化、一步递推在一个 kernel 里<br/>混合 batch 的 decode 段：`fused_sigmoid_gating_delta_rule_update`<br/>都按槽位原地读写 | ssm_state：读、写 |

表：一层 GDN 在 prefill 与 decode 两段各调哪些 kernel（v0.35.0，CUDA，不开投机解码）

**说明**：

- 混合 batch 里 decode 在前、prefill 在后，这是 model runner 每步统一排好的（`sort_batch_req_ids`），所以「分成两段」就是按 `num_decode_tokens` 切一刀；
- FLA 的分块 kernel 要求各请求的初始状态是一个连续的 `[N, H, V, K]` 张量，所以先 gather、算完再 scatter；decode 的 kernel 直接拿槽位号去大张量里找，不用搬；
- 开投机解码时多一段「带草稿 token 的 decode」，见[第七章第 2 节](#2-投机解码每个草稿-token-一个状态槽位)。

### 2. prefill：FLA 的六步分块 kernel

![FLA 分块 GDN 的六步：哪些步各块同时算](/img/in-post/linear-attention-and-ssm-operators-fla-six-steps.svg)

Triton 的分块 prefill 是 `chunk_gated_delta_rule`（`vllm/third_party/flash_linear_attention/ops/chunk.py:146`），块长 `FLA_CHUNK_SIZE = 64`：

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

（参数按行合并过，调用顺序和参数名与源码相同。）六步和第三章的 `chunk_forward` 一一对应：

| 步 | FLA 的函数（文件） | 做什么 | 对应最小实现 | 块间并行吗 |
|---:|---|---|---|---|
| 1 | `chunk_local_cumsum`（`cumsum.py`） | 每块内对 $$g$$ 求前缀和 | `G = cumsum(g)` | 各块独立 |
| 2 | `chunk_scaled_dot_kkt_fwd`（`chunk_scaled_dot_kkt.py`） | 块内 $$\beta_i \Gamma_{ij} k_i^\top k_j$$ 的严格下三角 | `M` | 各块独立 |
| 3 | `solve_tril`（`solve_tril.py`） | 求 $$(I + M)^{-1}$$ | `solve_triangular` 的一半 | 各块独立 |
| 4 | `recompute_w_u_fwd`（`wy_fast.py`） | $$u = (I+M)^{-1}\beta v$$，$$w = (I+M)^{-1}\beta\gamma k$$ | `R` 和解方程的另一半 | 各块独立 |
| 5 | `chunk_gated_delta_rule_fwd_h`（`chunk_delta_h.py`） | 沿块走一遍：$$U = u - w S$$，更新状态，记下每块进入时的状态 $$h$$ | `chunked` 的外层循环和 `S_end` | **串行** |
| 6 | `chunk_fwd_o`（`chunk_o.py`） | 块间项 + 块内项 | `out = …` | 各块独立 |

表：FLA 分块 GDN 的六步与最小实现的对应

**说明**：

- 第 2–4 步就是[第三章第 5 节](#5-把块起点状态拆出方程组u-和-w)的第一遍：方程组的右端项拆成与状态无关的 $$u$$ 和要乘状态的 $$w$$，对所有块并行做完；第 5 步是第二遍，只剩 $$U = u - w S$$ 这一次矩阵乘是串行的。`chunk_delta_h.py:190–204` 正是 `b_v = u - w @ h`，`:155` 的 `for i_t in range(NT)` 是那条串行的块链；
- 第 5 步顺带把每块进入时的状态存进 `h`，第 6 步各块就能并行。代价是一块临时显存：形状 `[B, NT, H, V, K]`，NT 是块数。例如 2050 个 token 分成 33 块，每块 32 个 head，每个 head 一个 $$128 \times 128$$ 的 bf16 矩阵，共 33 MiB，这次 forward 结束就释放；
- **autotune 要在显存占满之前跑完**。这些 kernel 带 `@triton.autotune`，第一次调用时逐组试参数，要用额外的显存。vLLM 启动时先试跑一次、量出显存，再把剩下的大部分分给 KV cache；如果等第一个真实请求来了才试，就会 OOM。所以试跑时 `_warmup_prefill_kernels()` 用 64 个 token 的假输入把 `chunk_gated_delta_rule` 跑一遍。结果全局缓存，只有第一个 GDN 层付这笔时间；
- 每一步的块内计算是若干个 $$64 \times 64$$、$$64 \times 128$$ 的小矩阵乘，Triton 里是 `tl.dot`。它的写法见《GPU Kernel 工程》的[《Triton——块级编程与编译器的边界》的「matmul」一节](/triton-block-level-programming.html#3-matmultldot-与-l2-swizzle)，分块算法的推导见 [DeltaNet 的并行化论文](https://arxiv.org/abs/2406.06484)，本文不重讲。

### 3. 其余几套 prefill kernel

其余几个 prefill kernel 算的是同一个式子，入口和数据约定不同：

- **FlashInfer**（`fi_chunk_gated_delta_rule`，`qwen_gdn_linear_attn.py:418`）：调 `flashinfer.gdn_prefill.chunk_gated_delta_rule`，门控要先 `exp` 成 $$\alpha$$ 再传（FLA 系的接口传的是 log 空间的 $$g$$），H100 上第一次运行要 JIT 编译；
- **CuTe DSL**（`gdn_chunk_cutedsl/`）：三个 kernel 文件 `kernel_kkt_inv_uw.py`、`kernel_h.py`、`kernel_o.py`，正好是上表的 2–4、5、6 步；
- **AITER FlyDSL / HIP / [SYCL](# "tip: Khronos 制定的跨厂商 C++ 异构编程标准，vLLM 在 Intel GPU 上的 kernel 用它写。") / CPU**：分别给 MI300 一类（AMD 数据中心 GPU）、[RDNA3.5](# "tip: AMD 消费级与集成显卡的一代架构，gfx1150 到 gfx1153。")、Intel [XPU](# "tip: vLLM 对 Intel GPU 的平台名，kernel 用 SYCL 写。") 和 CPU。SYCL 是整层融合的算子，选了它连卷积和 decode 也一起换掉。

### 4. decode：一个 kernel 做完门控和一步递推

decode 的 kernel 每个 Triton program 负责（一个请求，一个 value head，$$d_v$$ 方向的一段），把 $$[BV, BK]$$ 的状态整块读进寄存器，跑一遍循环（decode 时 $$T = 1$$），再写回。[第三章第 7 节](#7-用-triton-写-gpu-版decode-一步)的 kernel 就是这个结构，只是门控、L2 归一化由调用方先算好。循环体就是逐行照第二章第 2 节的式子写的：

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
- `IS_KDA` 分支是 Kimi 的 KDA（Kimi Delta Attention）：衰减不是每个 head 一个数，而是每个 key 维度一个数（`b_gk` 是长度 $$d_k$$ 的向量）。vLLM 把它和 GDN 写在同一个 kernel 里。

v0.35.0 的 GDN decode 有四条路，差别在输入和写回：

| kernel | 文件 | 什么时候用 | 和上面那段循环的差别 |
|---|---|---|---|
| `fused_recurrent_gated_delta_rule_packed_decode` | `fused_recurrent.py` | 纯 decode 的 batch、不开投机解码，`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` 为 1（默认） | 直接读卷积后拼在一起的 q、k、v，门控也在 kernel 里算 |
| `fused_sigmoid_gating_delta_rule_update` | `fused_sigmoid_gating.py` | 混合 batch 里的 decode 段；带草稿 token 的 decode 在下一行的 CUDA kernel 不可用时 | 在 kernel 里由 `A_log`、`a`、`dt_bias`、`b` 算 $$g$$、$$\beta$$ |
| `fused_gdn_decode_post_conv_mtp` | `csrc/gdn/fused_gdn_decode_kernel.cu` | 带草稿 token 的 decode，`VLLM_GDN_DECODE_KERNEL=cuda`（默认）且模型满足条件 | 卷积后的拆分、门控、多 token 递推在一个 CUDA kernel 里；名字里的 [MTP](# "tip: Multi-Token Prediction：模型自带的额外预测层，一次多猜几个 token，常用作投机解码的草稿来源。") 指这种带草稿 token 的 decode |
| `fused_recurrent_gated_delta_rule_replayssm` | `fused_recurrent_replayssm.py` | `--use-replayssm`（默认关），模型声明了 `SupportsReplaySSM`（Qwen3.5 等），不开投机解码 | 不每步写回整个状态：每步只往环形缓冲里追加几个向量，输出由检查点加缓冲现场重建，缓冲满了或到块边界才把状态写回一次（[第七章第 3 节](#3-replayssm输入环形缓冲加低频检查点)） |

表：GDN decode 的四个 kernel（v0.35.0）

单步更新是逐元素运算：每个 token 读写一遍 $$32 \times 128 \times 128$$ 个状态元素，只做几次乘加，耗时由搬多少字节决定。ReplaySSM 那一行省的是其中写回的那一半，做法见第七章第 3 节。

### 5. 状态在显存里怎么放

每种层的状态形状都由 `MambaStateShapeCalculator`（`mamba_utils.py:161`）给出，TP 切分时按 head 切：

| 层 | 状态 | 每个槽位的形状 | 默认数据类型 |
|---|---|---|---|
| GDN（`QwenGatedDeltaNetAttention`） | conv_state<br/>ssm_state | `[w − 1 + K, 2·n_k·d_k + n_v·d_v]`<br/>`[n_v, d_v, d_k]` | 模型的数据类型；ssm_state 可单独设 |
| Mamba2（`MambaMixer2`） | conv_state<br/>ssm_state | `[w − 1 + K, intermediate + 2·groups·d_state]`<br/>`[heads, head_dim, d_state]` | 同上 |
| Lightning（`BailingMoELinearAttention`） | 状态 | `[heads, head_dim, head_dim]` | 模型的数据类型 |
| 短卷积（`ShortConv`） | conv_state | `[w − 1 + K, dim]` | 同上 |

表：各类层每个槽位的状态形状（TP 切分前；K 是投机解码的草稿 token 数，不开时为 0；conv_state 为默认的 SD 布局）

这些状态不单独分配显存，而是和 attention 的 K、V 放在同一个 KV cache 池里：一个层的一个状态槽位就是池里的一页。下图是 Qwen3-Next 的情况，第八章第 4 节讲为什么页的大小会对齐成一样：

![混合模型里同一块显存装两种东西：attention 的 K、V 与 GDN 的定长状态](/img/in-post/linear-attention-and-ssm-operators-state-layout.svg)

**说明**：

- KV cache 默认的 [LBNHC](# "tip: KV cache 的一种物理布局，维度依次是层、块、token、head、通道：每层一段连续显存，层内按块排，块内先排 token 再排 head。") 布局下，每层（这里是「每组里的第 l 层」）一段连续显存，段内按块号排成一页一页；
- 块号此刻归哪个组，这一页就按那个组的方式解读：归 attention 组时是 576 个 token 的 K、V，归 GDN 组时是一个请求的 conv_state + ssm_state，后面补零到和 attention 页一样大；
- GDN 页的拆法在 `MambaBase.bind_kv_cache`（`abstract.py:37–51`）：把一页看成字节数组，按 `get_state_shape()`、`get_state_dtype()` 依次切出 conv_state、ssm_state 两个视图。层里的 `self.kv_cache[0]`、`self.kv_cache[1]` 就是这两个视图，形状是 `[num_blocks, …]`，第一维的下标就是块号，也就是状态槽位号；
- 不开 prefix caching 时，一个请求在一个 GDN 组里只占 1 块，块号在请求结束前不变。

## 五、Mamba2 与其他实现

### 1. Mamba2：SSD 五步与 selective_state_update

`MambaMixer2.conv_ssm_forward`（`mamba_mixer2.py:786`）同样先分 decode、prefill 两段。prefill 走 `mamba_chunk_scan_combined_varlen`（`ssd_combined.py:164`），里面五步：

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

decode 走 `selective_state_update`（`mamba_ssm.py:507`，下面是它的循环体）。它前面有一层分发（`ssu_dispatch.py`），按 `--mamba-backend` 选 Triton（默认）、FlashInfer 或 CPU 的实现。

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

- `causal_conv1d_fn`（`:513`）：prefill，变长 batch，按 `query_start_loc` 找每个请求的起止；`has_initial_state` 为真的请求从 conv_state 读历史，算完把每个请求最后 3 个输入写回它的槽位；
- `causal_conv1d_update`（`:1120`）：decode，每个请求 1 个（投机解码时 $$1 + K$$ 个）token，和第三章第 8 节的 `conv_update` 一样拼窗口、算、左移。

conv_state 每个槽位默认按 `[state_len, dim]` 存（`SD` 布局，`dim` 连续），kernel 要的是 `[dim, state_len]`，层里用 `transpose(-1, -2)` 换步长、不搬数据；设 `VLLM_SSM_CONV_STATE_LAYOUT=DS` 就直接按 `[dim, state_len]` 存（`mamba_utils.py:37–58`）。

### 3. Lightning Attention：线性注意力的另一套 kernel

`BailingMoELinearAttention` 用的是第二章第 1 节的式子，每个 head 一个固定衰减 $$e^{-s_h}$$（$$s_h$$ 按 [ALiBi](# "tip: 一种位置编码：给每个 head 一个固定斜率，注意力分数按距离线性扣分。这里只借用它生成各 head 斜率的公式。") 的斜率公式生成，`bailing_linear_attn.py:542`）。prefill 调 `lightning_attention`，decode 调 `_linear_attn_decode_kernel`（`vllm/model_executor/layers/lightning_attn.py:595`）：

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
| FlashInfer GDN prefill | GDN | 分块 | — | 同上 | H100（JIT）；B200 一类需 CUDA 13 |
| CuTe DSL GDN | GDN | 分块 | — | 同上 | SM100、SM110，需 CUDA 13，手动指定 |
| FLA 单步 GDN（Triton） | GDN、KDA | — | 一次状态读写 | 同上 | CUDA、ROCm |
| Mamba2 SSD（Triton） | Mamba2 | $$T/\text{chunk}$$ | — | `[heads, head_dim, d_state]` | CUDA、ROCm、XPU |
| FlashInfer SSD | Mamba2 | 分块 | — | 同上 | SM100、SM103，head_dim 64、d_state 128、bf16 |
| `selective_state_update`（Triton / FlashInfer / CPU） | Mamba2 | — | 一次状态读写 | 同上 | 各平台 |
| Lightning Attention（Triton） | 带固定衰减的线性注意力 | 分块 | 一次状态读写 | `[heads, d_k, d_v]` | GPU |
| `causal_conv1d_fn` / `_update`（Triton） | 短卷积 | 无递推 | 读写 3 个输入 | `[3, dim]` | 各 GPU；CPU 换成 C++ |

表：v0.35.0 里线性注意力与 SSM 各实现的对比

## 六、什么时候选哪种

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

`get_mamba_attn_backend`（`vllm/v1/attention/selector.py:236`）拿着枚举成员直接取类，唯一的检查是：开了 `VLLM_BATCH_INVARIANT` 而后端不支持时报错。没有候选、没有排序。

| `mamba_type` | 后端类 | 层类 | v0.35.0 里的模型 |
|---|---|---|---|
| `MAMBA2` | `Mamba2AttentionBackend` | `MambaMixer2` | Mamba2、Nemotron-H、Falcon-H1、Zamba2、Granite 4.0 混合版 |
| `GDN_ATTN` | `GDNAttentionBackend` | `QwenGatedDeltaNetAttention`<br/>`KimiGatedDeltaNetAttention`（KDA） | Qwen3-Next、Qwen3.5、OLMo 混合版；Kimi 系的 KDA 层（`vllm/models/kimi_k3/nvidia/kda.py` 的 `KimiK3DeltaAttention` 覆盖 `get_attn_backend`，用自己的 `KimiK3KDAAttentionBackend`） |
| `LINEAR` | `LinearAttentionBackend` | `BailingMoELinearAttention`（覆盖 `get_attn_backend`，返回子类 `BailingLinearAttentionBackend`） | Bailing MoE Linear（Ring-linear） |
| `SHORT_CONV` | `ShortConvAttentionBackend` | `ShortConv` | LFM2 系 |

表：这类层的后端由层类型一对一决定（v0.35.0）

同一个后端下用哪个 kernel，在层的构造函数里定，靠的是平台判断和几个命令行开关。

### 2. GDN prefill 的 kernel

`ChunkGatedDeltaRule` 是一个 `CustomOp`（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)讲过它的分发方式），构造时调 `_resolve_gdn_prefill_backend`（`qwen_gdn_linear_attn.py:206`）决定 `forward` 指向哪个方法。CUDA 部分：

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

- `is_device_capability(90)` 指[计算能力](# "tip: NVIDIA 给每代 GPU 架构的版本号：A100 是 8.0，H100 是 9.0，B200 是 10.0；下文的 SM90、SM100 就是 9.0、10.0。") 9.0（H100），`family(100)` 是 10.x（B200 一类），`family(120)` 是 12.x；
- `backend` 来自 `--gdn-prefill-backend`（可选 `flashinfer`、`triton`、`cutedsl`、`aiter_flydsl`、`sycl`、`hip`，`arg_utils.py:1987`），不给时是 `auto`；
- [`auto` 的规则](#gdn-auto)：硬件和维度满足 FlashInfer 就用 FlashInfer，否则 Triton/FLA。CuTe DSL 只有显式指定才用；
- 指定了 `flashinfer` 或 `cutedsl` 但条件不满足：打一条 warning，退回 Triton（`qwen_gdn_linear_attn.py:491–496`）。ROCm 上指定的 `aiter_flydsl`、`hip` 不可用时是报错，可用但维度不合也退回 Triton；
- 选中谁会打一行日志，格式是 `Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).`（`_log_gdn_backend_decision`，`qwen_gdn_linear_attn.py:377`）；H100 上跑 Qwen3-Next、不加开关时，按上面的规则第一个 `%s` 应是 `FlashInfer`。

### 3. GDN decode 的 kernel

decode 没有命令行开关，按 batch 的组成走第四章第 4 节表里的几条路。环境变量 `VLLM_GDN_DECODE_KERNEL`（`cuda` 或 `triton`，默认 `cuda`）只管投机解码时带草稿 token 的那段：`cuda` 用融合的 CUDA kernel `fused_gdn_decode_post_conv_mtp`，它要求 bf16、$$d_k = d_v = 128$$、[非交错](# "tip: 交错与否指投影输出里各组 q、k、v 的排列顺序：交错是一组一组地 q、k、v 挨着放，非交错是所有 q、所有 k、所有 v 各自连成一段。")的 GQA 布局、计算能力 8.0 以上等（`_fused_gdn_decode_unsupported_reason`，`qwen_gdn_linear_attn.py:1059`），不满足时退回 Triton 的 `fused_sigmoid_gating_delta_rule_update`；显式设了 `cuda` 而不满足则报错（`qwen_gdn_linear_attn.py:931–944`）。Qwen3-Next 构造 GDN 层时传的是 `gqa_interleaved_layout=True`，所以走 Triton。纯 decode、不带草稿 token 的 batch 走 packed decode，可以用 `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0` 关掉，改走 `fused_sigmoid_gating_delta_rule_update`。

### 4. Mamba2 的 kernel 开关

| 开关 | 取值 | 管什么 | 约束 |
|---|---|---|---|
| `--mamba-backend` | `triton`（默认）、`flashinfer`、`cpu` | decode 的 `selective_state_update` | `flashinfer` 要装 FlashInfer；CPU 平台上 `triton` 自动改成 `cpu`（`ssu_dispatch.py:495–503`） |
| `--mamba-ssu-algorithm` | `auto`、`simple`、`vertical`、`horizontal` | FlashInfer 单步 kernel 内部的算法 | 只能和 `--mamba-backend flashinfer` 一起用 |
| `--mamba-prefill-backend` | `triton`（默认）、`flashinfer` | prefill 的 SSD | `flashinfer` 只在 SM100、SM103，且 head_dim 64、d_state 128、bf16，否则启动报错；要存 prefix caching 检查点的 prefill 仍走 Triton |

表：Mamba2 的 kernel 开关（`vllm/config/mamba.py`，v0.35.0）

和 GDN 不同，Mamba2 的开关不满足条件时**报错**而不是退回：`MambaConfig.validate_prefill_backend`（`mamba.py:89`）和 `MambaMixer2.__init__`（`mamba_mixer2.py:558`）都直接抛 `ValueError`。

### 5. CPU：导入时把函数换掉

CPU 上不走上面任何一套，而是在模块导入时把函数名整个替换掉：

```python title="vllm/model_executor/layers/mamba/ops/causal_conv1d.py（v0.35.0，文件末尾）"
if current_platform.is_cpu():
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_fn_cpu,
        causal_conv1d_update_cpu,
    )

    causal_conv1d_fn = causal_conv1d_fn_cpu  # type: ignore
    causal_conv1d_update = causal_conv1d_update_cpu  # type: ignore
```

`ssd_combined.py:247–252` 对 SSD 做了同样的事。GDN 层则在构造时把 `_forward_method` 指向 `forward_cpu`（`qwen_gdn_linear_attn.py:775–781`），整层的卷积和递推交给注册在 `torch.ops.vllm` 下的 `cpu_gdn_attention_core`。

### 6. 判断表

| 层 | 硬件 | 条件 | prefill 用 | decode 用 |
|---|---|---|---|---|
| GDN | H100（SM90） | $$d_k = d_v = 128$$，默认 `auto` | FlashInfer（首次 JIT） | FLA packed decode |
| ^^ | B200 一类（SM100） | $$d_k = d_v = 128$$，CUDA 运行时 ≥ 13 | FlashInfer；指定 `cutedsl` 时 CuTe DSL | 同上 |
| ^^ | A100 等其他 NVIDIA | — | Triton/FLA | 同上 |
| ^^ | MI300 一类 | AITER 可用、bf16、$$d_k = d_v = 128$$ | AITER FlyDSL | AITER 的 Triton decode；AITER 不可用时同 CUDA |
| ^^ | Intel XPU | `_xpu_C` 带 GDN 算子 | SYCL 整层算子 | SYCL 整层算子 |
| ^^ | CPU | — | `cpu_gdn_attention_core`（底下是 `_C` 里的 C++ 算子） | 同左 |
| Mamba2 | NVIDIA / AMD GPU | 默认 | Triton SSD | Triton `selective_state_update` |
| ^^ | SM100、SM103 | head_dim 64、d_state 128、bf16，加 `--mamba-prefill-backend flashinfer` | FlashInfer SSD | 加 `--mamba-backend flashinfer` 时 FlashInfer |
| ^^ | CPU | — | C++ SSD | C++ 单步 |
| 短卷积 | GPU / CPU | — | Triton / C++ | Triton / C++ |

表：线性注意力与 SSM 层在各平台上用哪个 kernel（vLLM v0.35.0 默认行为）

**说明**：

- 默认值都是「能跑就快」：GDN 的 `auto` 在 FlashInfer 支持的卡上自动用它，Mamba2 的 FlashInfer 要显式打开，因为条件更窄、不满足会报错；
- 表里没有一格是「这类层整个跑不了」：GDN 和 Mamba2 都有 Triton 写的通用实现兜底，这一点和 attention 后端（选不到就报错）不同。

## 七、怎样回到过去的状态

attention 的 KV cache 是追加写的：第 8 个 token 的 K、V 一直在原处，要从第 8 个 token 接着算，只读前 8 个就行。递推状态是**覆盖写**的，算完第 9 个，「算完 8 个时」的状态就没了。可是有两件事偏偏要回到过去：

- **prefix caching**：另一个请求的开头和它相同，想从相同部分的末尾接着算；
- **投机解码**：一口气往前算了几个草稿 token，后来发现其中几个猜错了。

办法都是提前多存一点，差别在存什么。还用 R0 的 3 个 token：

![要回到处理完 t1 时的状态：三种办法](/img/in-post/linear-attention-and-ssm-operators-three-ways-back.svg)

图里最后一行说的「倒着减」：衰减 0.5 时 (3 + 0.5 × 2 − 3) ÷ 0.5 还能得回 2；衰减到 $$10^{-9}$$ 时，fp32 里 3 + 0.000000002 就是 3，倒推只能得 0。

### 1. prefix caching：按块边界留状态快照

请求可能在任何位置分叉，不可能每个位置都存一份，所以约定**只在块边界存**：

![prefix caching：跨块之前先拷一份，旧槽位就是快照](/img/in-post/linear-attention-and-ssm-operators-prefix-snapshot.svg)

**说明**：

- 第一行：R1 算完 8 个 token，8 是 4 的倍数，槽位 3 里此刻存的正好是「算完 8 个」的状态；
- 第二行：第 9 个 token 属于第 2 列，要换一个槽位。**先拷贝再算**：槽位 3 的 conv_state 和 ssm_state 拷进槽位 6，之后只改槽位 6，槽位 3 就成了快照；
- 第三行：R1 不再需要槽位 3，把它还给块池。内容还在，被挪作他用之前都能命中。

真实的 `block_size` 不是 4，Qwen3-Next 上是 576（原因见[第八章第 4 节](#4-状态和-kv-cache-共用一个块池)）。v0.35.0 里的具体做法：

1. **块大小对齐**：开 prefix caching 时 `mamba_block_size` 等于 attention 的 `block_size`（Qwen3-Next 上是 576），约定「第 p 块里存的是恰好算完 $$(p+1) \times 576$$ 个 token 时的状态」（`scheduler.py` 的 `_mamba_block_aligned_split` 注释）；
2. **块表按位置索引**：一个请求的块表一行有 $$\lceil \text{max\_model\_len} / 576 \rceil$$ 项，和 attention 一样按位置排；但同时只有 $$2 + K$$ 块是活的，更早的位置换成空块（`MambaManager.max_num_blocks_per_req` 的注释，`single_type_kv_cache_manager.py:1911–1917`）。`mamba_get_block_table_tensor` 从 `(seq_len − 1) // block_size` 那一列起取 $$1 + K$$ 块当 `state_indices`；
3. **跨块边界时先拷贝**：decode 走到新的一块时，model runner 在前向之前把上一块里的状态拷进新块（`precopy_mamba_align_fused_kernel`，`vllm/v1/worker/mamba_utils.py:563`），kernel 照常从新块读、往新块写；旧块里留下的就是块边界时刻的快照，算 hash 后可以被别的请求命中；
4. **prefill 切在块边界上**：调度器把 prefill 的每一段裁到块边界结束（`_mamba_block_aligned_split`，`scheduler.py:586`），因为状态只在一段结束时写出。层能在一次 prefill 内部导出中间状态时（`get_cache_checkpoint_alignment` 不返回 `None`），最后一段可以不切，由 kernel 在块边界处另写一份检查点：GDN 的 FLA 路径对齐到 64 个 token（`checkpoint_offsets` 参数，`chunk.py:187–192`），Mamba2 任意位置都行（builder 把一个块边界放在检查点上）；
5. **命中时从右往左找最近的快照**：`MambaManager.find_longest_cache_hit`（`single_type_kv_cache_manager.py:1994`）只要命中位置那一块的状态，更早的块用空块占位。

prefix caching 对混合的生成模型默认打开（`ModelConfig.is_prefix_caching_supported`，`vllm/config/model.py:2541`），对纯 Mamba 一类没有 attention 层的模型默认关闭。

### 2. 投机解码：每个草稿 token 一个状态槽位

投机解码一步验证 $$1 + K$$ 个 token，可能只接受其中前几个，算之前不知道是几个。v0.35.0 的做法是**每个 token 的状态都留一份**：

![投机解码：每个 token 的状态各写一格，接受几个就读第几格](/img/in-post/linear-attention-and-ssm-operators-spec-slots.svg)

**说明**：

- 图里 $$K = 2$$，这个请求占 3 个槽位，三个 token 处理完的状态就是第二章算过的那三个；
- 验证后接受了 t0、t1，下一步从第 1 列读，t2 那一列作废，不用清理，下一步直接覆盖。

源码里的落法：

- 每个请求多分 $$K$$ 块（`num_speculative_blocks = num_speculative_tokens`，`abstract.py:111–117`），`state_indices_tensor_d` 是 `[num_decodes, 1 + K]`；
- 单步 kernel 处理第 $$i$$ 个 token 后，把状态写进第 $$i$$ 列的槽位（`fused_recurrent.py:152–162` 的 `INPLACE_FINAL_STATE` 分支）；
- 下一步从第 `num_accepted_tokens − 1` 列读初始状态（`fused_recurrent.py:106–107`）。接受了几个，就从那一份接着走；
- conv_state 多留 $$K$$ 个输入（形状里的 `w − 1 + K`），回退时按接受数错开读。

开 prefix caching 时，验证后的状态位置可能不在块边界上，model runner 在步后再拷一次，把运行中的状态放回块对齐的位置（`postprocess_mamba_fused_kernel`，`mamba_utils.py:365`）。

`--use-replayssm` 打开时，Mamba2 换了一条路：不给草稿 token 留块，整个验证窗口从一个检查点出发、重放环里接受了的条目，见[下一节](#3-replayssm输入环形缓冲加低频检查点)；GDN 的 ReplaySSM 不支持投机解码。

### 3. ReplaySSM：输入环形缓冲加低频检查点

decode 每步都把整份状态读进来、再整份写回去；投机解码还要给每个草稿 token 多留一整份状态。两件事花的都是「整份状态」的读写和显存。可是一个 token 对状态的改动，只由它的 k、v 和衰减决定，几个小向量就能说清。ReplaySSM 平时只记这几个小向量：

![ReplaySSM：平时只往环里记一格，环满了才写回整份状态](/img/in-post/linear-attention-and-ssm-operators-replayssm-ring.svg)

开关是 `--use-replayssm`，默认关（`vllm/config/cache.py:323–337`；接口的注释写明还是实验性的，`vllm/model_executor/models/interfaces.py:1263–1268`）。它由四部分组成：

- **检查点**：槽位里的 ssm_state 不再每步更新，只在 flush 时写，存的是上次 flush 时的状态 $$S_0$$；
- **输入环形缓冲**：每步把这个 token 写进状态的那几样东西追加进一个长 $$L$$ 的环，GDN 是 $$u_t$$、$$k_t$$、$$g_t$$（`--replayssm-buffer-len`，默认 $$L = 16$$）；
- **现场重建**：要用状态时，从检查点出发把环里的 $$m$$ 个条目重放一遍：

$$
S = e^{\sum_{j=1}^{m} g_j}\, S_0 + \sum_{j=1}^{m} e^{\sum_{l > j} g_l}\; k_j u_j^\top
$$

右边第二项是一次 $$[d_k, m] \times [m, d_v]$$ 的小矩阵乘。GDN 的 kernel 里这一步的注释就是这个式子，`S = total_decay * S_0 + d_scaled . k_cache`（`fused_recurrent_replayssm.py:160`；kernel 按 $$[d_v, d_k]$$ 存，环里的 `d` 就是 $$u$$）；

- **flush（写回）**：环攒满 $$L$$ 步，或开 prefix caching 时走到块边界，这一步把重建出的状态加上本步的更新写回检查点，环从头开始（flush 分支 `fused_recurrent_replayssm.py:207–253`，不 flush 时追加环条目 `:254–271`；每步该不该 flush 由 `plan_replayssm_decode` 在 GPU 上排好，`vllm/model_executor/layers/mamba/ops/ssu_dispatch.py:72–94`）。

**说明**：

- 环和检查点在同一页里：开了 ReplaySSM，`gated_delta_net_state_shape` 在 conv_state、ssm_state 后面再加三份形状 `[HV, L, V]`、`[H, L, K]`、`[HV, L]`（`vllm/model_executor/layers/mamba/mamba_utils.py:266–295`），`bind_kv_cache` 照样按顺序切视图；bf16 模型的 `u`、`k` 环用 fp16，`g` 环用 fp32（`mamba_utils.py:118–136`）；
- 按 Qwen3-Next 的维度算一个 GDN 层、一个请求、不 flush 的一步：基线写回 $$32 \times 128 \times 128 = 524{,}288$$ 个数，ReplaySSM 只追加 $$32 \times 128 + 16 \times 128 + 32 = 6{,}176$$ 个。读没有省：检查点每步照样整份读，还要多读环；环本身多占 $$32 \times 16 \times 128 \times 2 + 16 \times 16 \times 128 \times 2 + 32 \times 16 \times 4 = 198{,}656$$ 字节显存（$$L = 16$$）。Qwen3-Next 本身没有声明 `SupportsReplaySSM`，这里只借它的维度算账。

环越长，flush 越少，但每步重放的条目越多。GDN 的环最长 32：`replayssm_config.py:41–43` 的注释写明，环再长就会寄存器溢出、重放的代价超过省下的写回，在 B200 上从 $$L = 64$$ 起比基线还慢；超过 32 时构造层就报错（`qwen_gdn_linear_attn.py:989–990`）。

两类层的落点：

| 对比项 | GDN | Mamba2 |
|---|---|---|
| kernel | `fused_recurrent_gated_delta_rule_replayssm` | 标准 decode：`selective_state_update_replayssm_output_only`<br/>投机解码：`selective_state_update_replayssm_spec` |
| 环里存什么 | $$u$$：`[HV, L, V]`<br/>$$k$$：`[H, L, K]`<br/>$$g$$：`[HV, L]` | $$x$$：`[heads, L, P]`<br/>$$\Delta$$：`[heads, L]`<br/>$$B$$：`[groups, L, N]` |
| 环长 | $$L \le 32$$ | 标准 decode $$L$$；投机解码或 FlashInfer 后端 $$L + 1 + K$$ |
| 投机解码 | 不支持，开了报错 | 支持：整个验证窗口从一个检查点出发 |
| 其他限制 | `--mamba-backend triton`<br/>不支持 `linear_allow_neg_eigval`<br/>不支持流水线并行 | `--mamba-backend triton` 或 `flashinfer`（后者 $$L \le 16$$）<br/>不支持流水线并行 |
| v0.35.0 里的模型 | Qwen3.5、Qwen4Exp | Nemotron-H 一类 |
| 依据 | `qwen_gdn_linear_attn.py:978–991`<br/>`mamba_utils.py:266–295` | `mamba_utils.py:207–241`、`:83–92`<br/>`selective_state_update_replayssm_spec.py:261–267` |

表：ReplaySSM 在 GDN 与 Mamba2 上的落点（v0.35.0）

Mamba2 的投机解码最能看出这个记法的好处。基线做法是给每个草稿 token 留一块状态，验证完按接受数挑一块（上一节）。ReplaySSM 下，一步验证 $$1 + K$$ 个 token 时，kernel 先从检查点重放上一步接受了的那几个环条目，再逐个扫这一步的 $$1 + K$$ 个 token 并把它们追加进环；下一步按新的接受数决定重放到哪一条。没被接受的条目只是不再被重放，所以不需要多留状态块：开 ReplaySSM 时 `get_mamba_num_speculative_blocks` 返回 0（`vllm/model_executor/layers/mamba/abstract.py:111–117`）。环里已有的条目加上这一步的窗口快装不下时，先把重放到的状态存成新的检查点（`selective_state_update_replayssm_spec.py:261–267` 的注释）。

### 4. 三种办法对比

| 办法 | 多存什么 | 能回到哪里 | 平时每步多做什么 | vLLM 用在哪 |
|---|---|---|---|---|
| 存快照 | 整份状态，每个块边界一份 | 只有块边界 | 只在跨块时拷贝一次 | prefix caching |
| 每个 token 一个槽位 | $$K$$ 份整状态 | 本步的任意一个 token | 每个 token 都整份写一次 | 投机解码（默认） |
| 检查点 + 重放 | 一个长 $$L$$ 的环，每格几个向量 | 检查点之后的任意一个 token | 读的时候现算 | `--use-replayssm` |

表：回到过去的状态的三种办法

## 八、接进 vLLM

### 1. 和 attention 后端对照：后端只有两个类

| | attention 后端 | 线性注意力 / SSM 后端 |
|---|---|---|
| 后端类 | `AttentionBackend` 子类：声明能力、指出另外两个类 | 同一个基类，`is_ssm()` 返回 `True`，只实现 `get_name`、`get_builder_cls` |
| builder | 每步把公共元数据加工成 kernel 要的 | 同左；基类 `BaseMambaAttentionMetadataBuilder`（`mamba_attn.py:94`），GDN 的单独写（`gdn_attn.py:204`） |
| 计算 | `AttentionImpl`：每层一个 | **没有 Impl**，计算写在层自己的 `forward` 里 |
| 状态 | 每 token 一份 K、V，随序列增长，按块分页 | 每请求一份定长状态，占一块；原地改写 |
| 每步元数据 | `slot_mapping`、`block_table`、`seq_lens` | `state_indices`、`has_initial_states`、`query_start_loc`、块边界 |
| 选择 | 优先级表 + `validate_configuration` | `mamba_type` 一对一；kernel 在层内选 |
| 选不到 | `ValueError`，没有兜底 | 有 Triton 兜底；显式指定的不可用时视 kernel 而定 |

表：attention 后端与线性注意力 / SSM 后端的对照（v0.35.0）

`AttentionBackend.get_impl_cls` 是抽象方法，`GDNAttentionBackend`、`Mamba2AttentionBackend` 都没实现它。这不出错，因为后端类从来不实例化，而这类层的构造函数里也不调 `get_impl_cls`。

### 2. 层要实现的方法

这类层都继承 `MambaBase`（`vllm/model_executor/layers/mamba/abstract.py:20`），它本身是 `AttentionLayerBase` 的子类，所以 model runner 收集 attention 层时会一并收集它们：

| 方法 | 什么时候被调 | 返回什么 |
|---|---|---|
| `get_state_shape()` | 启动时建 `MambaSpec`、`bind_kv_cache` 切视图 | 每份状态的形状，如 `(conv_shape, ssm_shape)` |
| `get_state_dtype()` | 同上 | 每份状态的数据类型 |
| `mamba_type`（属性） | `get_attn_backend` 查枚举；worker 按它找状态拷贝函数 | `MambaAttentionBackendEnum` 的一个成员 |
| `get_kv_cache_config(vllm_config)` | 启动时上报 KV cache 需求 | 基类已实现：用上面三项建 `MambaSpec`，交给 `MambaManager` |
| `get_attn_backend()` | 启动时分组、建 builder | 基类已实现：`get_mamba_attn_backend(self.mamba_type)` |
| `bind_kv_cache(kv_cache)` | KV cache 分配后 | 基类已实现：把 `[B, 1, 1, C]` 的字节页切成各份状态的视图，存进 `self.kv_cache` |
| `get_cache_checkpoint_alignment()` | 开 prefix caching 时 | 能在一次 prefill 里导出中间状态的 token 对齐粒度；导不出返回 `None`（默认） |

表：MambaBase 的方法（v0.35.0）

层自己还要做三件事：

1. **在构造函数里把自己登记进 `compilation_config.static_forward_context[prefix]`**（`mamba_mixer2.py:535–538`）。每步的元数据是一个以层名为键的字典，层在 `forward` 里用 `forward_context.attn_metadata[self.prefix]` 取自己那份；
2. **把「卷积 + 递推」包成一个注册过的 PyTorch 算子**，如 `vllm::mamba_mixer2`（`mamba_mixer2.py:1269`）、`vllm::qwen_gdn_attention_core`。算子名要在 `CompilationConfig._attention_ops`（`vllm/config/compilation.py:971`）里，编译时图在这里断开，算子在分段图之外每步真的执行；
3. **模型类实现 `IsHybrid`**（`interfaces.py:1036`）的三个类方法：`get_mamba_state_shape_from_config`、`get_mamba_state_dtype_from_config`、`get_mamba_state_copy_func`。前两个让平台在**模型构造之前**就算出状态页多大（下面第 4 节），第三个给 prefix caching 和投机解码拷贝状态用。

### 3. 每步的元数据

builder 的 `build` 每步每组跑一次，产出的就是几个小数组：

![一步的状态元数据在内存里是哪几个数组](/img/in-post/linear-attention-and-ssm-operators-metadata.svg)

- **上半**是贯穿全文的那一步：4 个 decode 请求的槽位号和 1 个 prefill 请求的槽位号分成两个数组，两套 kernel 各拿各的；
- **下半**是下一步，R0 的 prompt 还剩 7 个 token。上一步在位置 3 停下，离块边界还差 1 个，所以先补 1 个，再切整块。这样不管 prefill 分几次做，块的划分都一样。

`BaseMambaAttentionMetadata`（`mamba_attn.py:37`）里的主要字段：

| 字段 | 形状 | 含义 |
|---|---|---|
| `num_decodes`、`num_decode_tokens` | 标量 | 前多少个请求、多少个 token 是 decode |
| `num_prefills`、`num_prefill_tokens` | 标量 | 其余是 prefill |
| `state_indices_tensor_d` | `[num_decodes, 1 + K]` | decode 请求的状态槽位（块号）；第 1 列是当前状态，其余 K 列给草稿 token |
| `state_indices_tensor_p` | `[num_prefills]` | prefill 请求的状态槽位 |
| `query_start_loc_p` | `[num_prefills + 1]` | prefill 段里每个请求的起止（从 0 数） |
| `has_initial_states_p` | `[num_prefills]` | 这次 prefill 之前已有状态吗（chunked prefill 续算、命中 prefix cache） |
| `num_accepted_tokens` | `[num_decodes]` | 投机解码：上一步接受了几个 token，决定从哪一列读状态 |
| `cu_chunk_seqlen_p`、`last_chunk_indices_p`、`seq_idx_p` | 每块一项 | Mamba2：块的起止、每个请求的最后一块、每块属于哪个请求 |

表：BaseMambaAttentionMetadata 与 Mamba2 元数据的主要字段

块边界的切法照 `BaseMambaAttentionMetadataBuilder._compute_chunk_metadata`（`mamba_attn.py:283`）：一个块只装一个请求的 token；块边界落在请求自己的绝对位置的 `chunk_size` 整数倍上。去掉检查点那部分后是：

```python title="按 _compute_chunk_metadata 的规则切块（去掉了检查点分段），再算一个 batch 的元数据"
def compute_chunk_metadata(chunk_size, num_computed, query_start_loc_p):
    cu_chunk_seqlen, seq_idx, last_chunk_indices = [], [], []
    pos = 0
    for r in range(len(num_computed)):
        computed = num_computed[r]
        new = query_start_loc_p[r + 1] - query_start_loc_p[r]
        # !ref cm-fill +5
        if computed % chunk_size != 0:                       # 先把上一个块补满
            seq_idx.append(r)
            cu_chunk_seqlen.append(pos)
            n = min(-(-computed // chunk_size) * chunk_size - computed, new)
            pos += n
            new -= n
        for _ in range(-(-new // chunk_size)):
            seq_idx.append(r)
            cu_chunk_seqlen.append(pos)
            n = min(chunk_size, new)
            pos += n
            new -= n
        last_chunk_indices.append(len(cu_chunk_seqlen) - 1)
    cu_chunk_seqlen.append(pos)
    return cu_chunk_seqlen, seq_idx, last_chunk_indices


def build(names, query_lens, seq_lens, slots, chunk_size):
    query_lens, seq_lens = torch.tensor(query_lens), torch.tensor(seq_lens)
    block_table = torch.tensor(slots)[:, None]       # 不开 prefix caching：每请求 1 列 = 状态槽位
    num_decodes = int((query_lens == 1).sum())
    query_start_loc = torch.cat([torch.zeros(1, dtype=torch.long), query_lens.cumsum(0)])
    num_decode_tokens = int(query_start_loc[num_decodes])
    state_d, state_p = torch.split(block_table, [num_decodes, len(names) - num_decodes])
    query_start_loc_p = query_start_loc[num_decodes:] - num_decode_tokens
    num_computed = (seq_lens - query_lens)[num_decodes:]
    print("query_start_loc       ", query_start_loc.tolist())
    print("num_decodes / tokens  ", num_decodes, num_decode_tokens)
    print("state_indices_tensor_d", state_d.tolist())
    print("state_indices_tensor_p", state_p[:, 0].tolist())
    print("query_start_loc_p     ", query_start_loc_p.tolist())
    print("has_initial_states_p  ", (num_computed > 0).tolist())
    cu, seq_idx, last = compute_chunk_metadata(chunk_size, num_computed.tolist(),
                                               query_start_loc_p.tolist())
    print("cu_chunk_seqlen_p     ", cu)
    print("seq_idx_p             ", seq_idx)
    print("last_chunk_indices_p  ", last)


names, slots = ["R1", "R2", "R3", "R4", "R0"], [3, 4, 5, 7, 2]   # decode 在前、prefill 在后
print("第 n 步：R0 算 prompt 的前 3 个 token")
build(names, [1, 1, 1, 1, 3], [7, 4, 5, 2, 3], slots, chunk_size=4)
print("第 n + 1 步：R0 接着算后 7 个（它的 prompt 一共 10 个）")
build(names, [1, 1, 1, 1, 7], [8, 5, 6, 3, 10], slots, chunk_size=4)
```

```text title="PyTorch 2.2.2 CPU 上的输出"
第 n 步：R0 算 prompt 的前 3 个 token
query_start_loc        [0, 1, 2, 3, 4, 7]
num_decodes / tokens   4 4
state_indices_tensor_d [[3], [4], [5], [7]]
state_indices_tensor_p [2]
query_start_loc_p      [0, 3]
has_initial_states_p   [False]
cu_chunk_seqlen_p      [0, 3]
seq_idx_p              [0]
last_chunk_indices_p   [0]
第 n + 1 步：R0 接着算后 7 个（它的 prompt 一共 10 个）
query_start_loc        [0, 1, 2, 3, 4, 11]
num_decodes / tokens   4 4
state_indices_tensor_d [[3], [4], [5], [7]]
state_indices_tensor_p [2]
query_start_loc_p      [0, 7]
has_initial_states_p   [True]
cu_chunk_seqlen_p      [0, 1, 5, 7]
seq_idx_p              [0, 0, 0]
last_chunk_indices_p   [2]
```

**说明**：

- 块表就是状态槽位：不开 prefix caching 时，`mamba_get_block_table_tensor`（`backends/utils.py:1320`）把块表原样当成 `state_indices` 返回；
- 第 n + 1 步 R0 已经算了 3 个 token，块边界在绝对位置 4、8 上，所以本步的 7 个 token 先[补满上一个块](#cm-fill)（1 个），再切成 4 + 2，对应 `cu_chunk_seqlen_p` 的 [0, 1)、[1, 5)、[5, 7)；
- `has_initial_states_p` 告诉卷积和 SSD 的 kernel：第 n 步从全 0 开始，第 n + 1 步要从槽位 2 读初始状态；
- `prepare_chunk_indices` 一类要把 GPU 张量拷回 CPU 的计算都放在 `build` 里，用 builder 手里的 CPU 副本（`query_start_loc_cpu`）做，不在 `forward` 里同步（`mamba_attn.py:358–383`、`gdn_attn.py:383–423`）。这和 attention 后端「看数据才能定的事放进 `build`」是同一条规矩。

GDN 的元数据（`GDNAttentionMetadata`，`gdn_attn.py:150`）字段名不同，内容相同，另外多了投机解码用的 `spec_*` 一组和 FLA 的 `chunk_indices`、`chunk_offsets`。

### 4. 状态和 KV cache 共用一个块池

**一个请求占几块。** 层用 `MambaSpec`（`vllm/v1/kv_cache_interface.py:550`）上报需求：每份状态的形状和类型，页大小是各份字节数之和（每份按 `state_alignment` 对齐）。分配由 `MambaManager`（`vllm/v1/core/single_type_kv_cache_manager.py:1852`）管：

| 配置 | `mamba_block_size` | 一个请求同时占几块 | 依据 |
|---|---|---|---|
| 不开 prefix caching | `max_model_len` | $$1 + K$$ | `vllm/model_executor/models/config.py:1343–1344`、`single_type_kv_cache_manager.py:1896` |
| 开 prefix caching | 等于 attention 的 `block_size` | 最多 $$2 + K + 1$$（多出的 1 块给 prefill 检查点，层能导出检查点时才有） | `vllm/model_executor/models/config.py:1341–1342`、`single_type_kv_cache_manager.py:1892–1895` |

表：一个请求在一个 Mamba 组里占几块（K 是投机解码的草稿 token 数）

不开 prefix caching 时，一块代表整个序列，请求从头到尾就用这一块，每步原地改写。

**为什么页大小要对齐。** 所有 KV cache 组共用一个块池、一套块号，同一个块号在不同组里占同样多的字节，这要求各组的页一样大（[《KV Cache：LLM Serving 的第一号内存问题》的「分组」](/kv-cache-memory-core.html#2-分组kv-cache-group-与页大小统一)一节讲了这套分组）。attention 的页随 `block_size` 变，GDN 的页由状态形状定死，所以平台在启动时把 attention 的 `block_size` 调大，直到 attention 页装得下 GDN 页，再把 GDN 页补齐：

```python title="vllm/platforms/interface.py：Platform._align_hybrid_block_size（v0.35.0，节选）"
# Use minimum block size that satisfies both backend alignment and
# mamba page size compatibility
attn_block_size = kernel_block_alignment_size * cdiv(
    mamba_page_size,
    kernel_block_alignment_size * attn_page_size_1_token,
)
attn_block_size = backend_block_alignment * cdiv(
    attn_block_size, backend_block_alignment
)
...
if cache_config.block_size < attn_block_size:
    cache_config.block_size = attn_block_size
...
# Pad mamba page size to exactly match attention page size
attn_page_size = cache_config.block_size * attn_page_size_1_token
...
    cache_config.mamba_page_size_padded = attn_page_size
```

Qwen3-Next 上：GDN 页 1,097,728 字节，attention 每 token 2048 字节，`kernel_block_alignment_size` 取 `max(16, 64) = 64`（`FLASH_ATTN` 的最小 kernel 块是 16 的倍数，`CacheConfig.DEFAULT_BLOCK_SIZE = 64`）。按这个公式算：

```python title="照 _align_hybrid_block_size 的公式算 Qwen3-Next 的块大小（接上一段代码）"
from math import ceil
# 混合模型的块大小：让 attention 的一页装得下一个 GDN 页（_align_hybrid_block_size）
default_block, kernel_min = 64, 16          # CacheConfig.DEFAULT_BLOCK_SIZE；FLASH_ATTN 是 MultipleOf(16)
align = max(kernel_min, default_block)
attn_block = align * ceil(page / (align * kv_per_tok))
padded = attn_block * kv_per_tok
print()
print(f"attention 块大小调到 {attn_block} 个 token，一页 {padded:,} B；"
      f"GDN 页补齐 {100 * (padded - page) / page:.2f}%")
```

```text title="Python 3.12 上的输出"
attention 块大小调到 576 个 token，一页 1,179,648 B；GDN 页补齐 7.46%
```

**分组。** 36 层 GDN、12 层 attention，按「每组层数相同」切成 4 组：attention 1 组、GDN 3 组，各 12 层（`_get_kv_cache_groups_uniform_page_size`，`vllm/v1/core/kv_cache_planning.py:280`）。显存是一整块，4 个组从第 0 字节起重叠着看它（`get_kv_cache_config_from_groups`，`kv_cache_planning.py:513`）；一个块号同一时刻只归一个组，所以重叠是安全的。[第四章第 5 节](#5-状态在显存里怎么放)的图画的就是这个。

三个 GDN 组的元数据只差块表，GDN 的 builder 声明了 `supports_update_block_table`：第一组 `build`，后两组只调 `update_block_table` 换掉 `state_indices`（`gdn_attn.py:273–279`）。

### 5. CUDA Graph：只有纯 decode 能整图重放

| builder | `_cudagraph_support` | 依据 |
|---|---|---|
| `BaseMambaAttentionMetadataBuilder`（Mamba2、短卷积） | `UNIFORM_BATCH` | `mamba_attn.py:98` |
| `GDNAttentionMetadataBuilder` | `UNIFORM_BATCH` | `gdn_attn.py:206` |
| `LinearAttentionMetadataBuilder` | `UNIFORM_SINGLE_TOKEN_DECODE` | `linear_attn.py:60` |
| `BailingLinearAttentionMetadataBuilder` | `UNIFORM_BATCH` | `linear_attn.py:131–136` |

表：这类后端声明的 CUDA Graph 支持程度（v0.35.0）

级别的含义见[《attention 后端与 KV cache（下）》的「CUDA Graph 对后端的约束」](/attention-backends-selection-and-integration.html#五cuda-graph-对后端的约束)：model runner 取所有组里最低的一级，所以混合模型里只要有一个 GDN 层，整图重放就只能用在每个请求 token 数相同的 batch 上，实际就是纯 decode（含草稿 token）的 batch。`build_for_cudagraph_capture` 里直接断言了这一点：「Mamba only supports decode-only full CUDAGraph capture」（`mamba_attn.py:247–253`）。

三条约束在这类后端上的落法：

- **地址不变**：`state_indices_tensor_d`、`num_accepted_tokens` 都是 builder 在 `__init__` 里按最大 batch 预分配的缓冲区（`mamba_attn.py:142–155`），每步拷进去；
- **补齐的行不影响结果**：补出来的请求的槽位号填 `NULL_BLOCK_ID`（`mamba_attn.py:656`），kernel 见到 0 号直接返回，不会改写任何真实请求的状态；
- **分段图里在图外执行**：混合 batch 用分段图，`vllm::mamba_mixer2`、`vllm::qwen_gdn_attention_core` 等算子在断点列表里（`compilation.py:971–986`），每步由 Python 真的调用，prefill 的分块 kernel 可以按本步的长度自由启动。

### 6. 加一种新的这类层要实现什么

1. **层类**：继承 `MambaBase`（需要被树外插件替换的，再加 `PluggableLayer` 并 `@PluggableLayer.register(…)`），实现 `get_state_shape`、`get_state_dtype`、`mamba_type`；能在 prefill 内导出中间状态的，实现 `get_cache_checkpoint_alignment`；
2. **构造函数**：登记 `static_forward_context[prefix]`；按平台和开关选好 prefill、decode 用的 kernel；
3. **forward**：包一个 `direct_register_custom_op` 注册的算子，算子里从 forward context 取自己的元数据和 `self.kv_cache`，按 decode、prefill 两段调 kernel，prefill 的末状态写回 `state_indices_tensor_p` 指的槽位；新算子名加进 `CompilationConfig._attention_ops`；
4. **后端**：能复用现有的就复用（新层算的是 Mamba2 式的递推，用 `MAMBA2`；GDN 式的用 `GDN_ATTN`）。要新的：写 `AttentionBackend` 子类（`get_name`、`get_builder_cls`、`is_ssm` 返回 `True`）和 builder（多半继承 `BaseMambaAttentionMetadataBuilder`，在 `build` 里补自己要的字段），用 `register_backend(MambaAttentionBackendEnum.CUSTOM, "<类路径>", is_mamba=True)` 登记（`registry.py:360`），层的 `mamba_type` 返回 `CUSTOM`；
5. **模型类**：实现 `IsHybrid` 的三个类方法；状态拷贝函数用 `MambaStateCopyFuncCalculator` 里现成的（`get_conv_copy_spec` 按接受数错开、`get_temporal_copy_spec` 取对应列，`mamba_utils.py:357–418`）；
6. **测试**：第九章。

## 九、测试与验收

### 1. 和逐 token 递推比

参考实现就是第三章的 `recurrent`：一个 for 循环，每个 token 一步，fp32 或 fp64。被测的 kernel 有三类，各比不同的东西：

| 被测 | 和谁比 | 比什么 |
|---|---|---|
| 单步 kernel | 逐 token 递推 | 每步的输出，**以及写回槽位的状态** |
| 分块 kernel | 逐 token 递推，或 SSD 论文的最小实现 | 输出和末状态；切成几段 chunked prefill 与一次算完 |
| prefill + decode 接力 | 一口气算完 | 分块 kernel 留下的状态让单步 kernel 接着走，输出一致 |

表：线性注意力与 SSM kernel 的三类正确性测试

容忍度按数据类型和「是不是分块」分两档，取自 v0.35.0 的测试：

| 测试 | fp32 输入 | bf16 输入 |
|---|---|---|
| `selective_state_update` 对参考（`test_mamba_ssm.py:46–48`） | rtol 3e-4，atol 1e-3 | rtol 1e-2，atol 5e-2（ROCm、XPU、SM90 上 atol 再翻倍） |
| SSD 分块对最小实现（`test_mamba_ssm_ssd.py:223–226`） | atol 8e-3，rtol 5e-3 | atol 5e-2，rtol 5e-2 |
| 短卷积（`test_causal_conv1d.py:152–154`） | rtol 3e-4，atol 1e-3 | rtol 1e-2，atol 5e-2 |
| GDN 分块 prefill 对逐步 decode（`test_replayssm_prefill_decode_equivalence_gdn.py:45–50`） | —（分块 kernel 只收 bf16 的 q、k、v） | rtol 6e-2，atol 1e-1（状态 fp32、bf16 或 fp16） |
| FLA 分块 kernel 中途导出的检查点，对「只算到那里」的末状态（`tests/kernels/fla/test_chunk_gated_delta_rule.py:87–100`） | — | atol = rtol = 0（状态 fp32 或 bf16；q、k、v 为 bf16） |

表：v0.35.0 测试里的容忍度

**说明**：

- 分块与逐步两条路径的舍入顺序不同，GDN 那条测试的注释写明「Prefill (a chunked scan) and decode (a step recurrence) are different code paths, so they differ numerically」，所以容忍度比单步对参考宽；
- 检查点那条要求逐位相等：同一个 kernel、同一个舍入顺序，在中途存出的状态必须和「只算到那里」的末状态完全一样，否则 prefix caching 命中后接着算的结果会和不命中时不同；
- 只比输出不够：状态写错了，本步输出可能还对，下一步才错。单步 kernel 的测试都同时断言输出和状态（如 `test_mamba_ssm.py:76–77`）。

### 2. v0.35.0 的测试文件

| 位置 | 测什么 |
|---|---|
| `tests/kernels/mamba/test_mamba_ssm.py` | `selective_state_update`：单个、变长、带槽位号、带接受数 |
| `tests/kernels/mamba/test_mamba_ssm_ssd.py` | SSD 分块：对 `ssd_minimal_discrete`、连续 batch、chunked prefill 切段 |
| `tests/kernels/mamba/test_causal_conv1d.py` | 卷积的 prefill、decode、按槽位取、变长 |
| `tests/kernels/fla/` | FLA 的分块 GDN（检查点）、门控预处理、packed decode、sigmoid 门控单步 |
| `tests/kernels/mamba/test_gdn_prefill_flashinfer.py`、`test_gdn_prefill_cutedsl.py`、`test_gdn_chunked_rocm.py` | GDN 的各个 prefill kernel |
| `tests/kernels/mamba/test_replayssm_*.py` | ReplaySSM 与基线 decode、分块 prefill 的等价 |
| `tests/v1/attention/test_mamba_metadata_builder.py`、`test_gdn_metadata_builder.py`、`test_mamba_align_block_table.py` | builder 产出的元数据；prefix caching 时块表到 `state_indices` 的换算 |
| `tests/models/language/generation/test_hybrid.py` | 整模型：和 Hugging Face 比 [logprobs](# "tip: 模型给每个候选 token 的对数概率；拿它对比，比只对比生成的文字更灵敏。")；batch 大小、chunked prefill、CUDA Graph 补齐、prefix caching 开关前后输出一致 |

表：v0.35.0 里线性注意力与 SSM 的测试文件

`test_hybrid.py` 里的 `test_same_mamba_output_apc_on_vs_off` 一类测试直接对应第七章第 1 节：同一组 prompt，开和不开 prefix caching，输出必须相同。

### 3. 确认选中了哪个 kernel

启动日志里有三处可以对（下面是源码里的格式串）：

- `Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).`：GDN 的 prefill 选了谁，第一个 `%s` 是 `FlashInfer`、`CuteDSL`、`AITER FlyDSL`、`HIP`、`Triton/FLA` 之一（`qwen_gdn_linear_attn.py:397–410`；CPU 上另有一行，XPU 上不打）；
- `Using %s Mamba SSU backend.`：Mamba2 的单步 kernel，`%s` 是 `triton`、`flashinfer` 或 `cpu`（`ssu_dispatch.py:519`）；
- `Setting attention block size to %d tokens to ensure that attention page size is >= mamba page size.` 和 `Padding mamba page size by %.2f%% …`：混合模型的页对齐（`platforms/interface.py:1206–1238`）。按第八章第 4 节的公式，Qwen3-Next 在默认配置下这两个数应是 576 和 7.46。

## 十、本文小结

- 线性注意力、Gated DeltaNet、Mamba2 都是「带衰减的线性注意力」：每个 head 一个定长状态矩阵，每 token 先衰减、再写入、再读出。GDN 写入前先减去旧值，Mamba2 的 $$C$$、$$B$$、$$\Delta x$$ 就是 q、k、v。递推前还有一个宽度 4 的短卷积，要留最近 3 个输入；
- 同一个式子有递推、矩阵、按块三种算法，结果相同。prefill 用按块：块内矩阵乘，块间只串行传一个状态（GDN 块长 64）；decode 用单步：读槽位、更新、写回；
- 块内能写成矩阵乘，前提是一个 head 只有一个衰减系数；
- 块内的衰减比 $$e^{G_i - G_j}$$ 右上角是正指数，块长 64、衰减强时 fp32 也会上溢，要先掩码再取指数（或像 FLA 那样用选择而不是乘法去掉）；GDN 把块起点状态拆出方程组，得到与状态无关的 $$u$$、$$w$$，串行的只剩 $$U = u - wS$$；
- decode 的 GPU kernel 一个 program 管一个请求、一个 value head 的 `[BV, BK]` 状态块：按槽位号找状态、空槽位早退、掩码挡住越界的行列、fp32 算完原地写回；
- vLLM v0.35.0 的 GDN kernel 拷自 flash-linear-attention（Triton，分块六步），Mamba2 的拷自 state-spaces/mamba（Triton，SSD 五步），另有 FlashInfer、CuTe DSL、AITER、SYCL、CPU 几套；不依赖 pip 上的 `fla`、`mamba_ssm`；
- 后端由层类型一对一定下（`MambaAttentionBackendEnum` 4 个成员），kernel 在层的构造函数里按平台和 `--gdn-prefill-backend`、`--mamba-backend`、`--mamba-prefill-backend` 选，有 Triton 兜底；
- 后端只有声明类和 builder 两个类，计算写在层里；状态从 KV cache 池里分页，不开 prefix caching 时每个请求一块、原地改写。混合模型为了让页一样大，把 attention 的 `block_size` 调大（Qwen3-Next 上 576），再把状态页补齐；
- 覆盖式的状态回不去，要提前多存：prefix caching 在块边界存快照，投机解码给每个草稿 token 留一个槽位，ReplaySSM 存「检查点 + 最近几步的输入」、用时重放；
- CUDA Graph 只在纯 decode 的 batch 上整图重放。

**落地顺序**：

1. 写逐 token 递推的参考实现，再写按块实现，两者在 fp64 下对到舍入误差；
2. 写 decode 一步：先在 CPU 上按槽位读写，再写成 GPU kernel，和 CPU 版对拍（多请求、空槽位、非整块长度）；补齐行指向 0 号槽位时跳过；
3. 层类继承 `MambaBase`，给出状态形状和类型，选 `mamba_type`，把计算包成注册过的算子并加进断点列表；
4. 模型类实现 `IsHybrid`；
5. 测单步（输出和状态）、分块（对参考、切段对不切段）、prefill 接 decode、整模型开关 prefix caching 输出一致。

**配套代码**：[`operator-development/linear-attention-ssm/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/linear-attention-ssm) 下有 7 个脚本：`linear_attn_hand.py`（第二、七章的手算）、`gated_delta_rule.py`（第三章第 1–6 节）、`triton_gdn_decode.py`（第三章第 7 节）、`conv_state.py`、`state_bytes.py`（第三章第 8、9 节）、`mamba_metadata.py`（第八章第 3 节）、`mamba1_scan.py`（附录第 1 节）。除 `triton_gdn_decode.py` 外都在笔记本的 CPU 上就能跑，`state_bytes.py` 只用标准库，其余只依赖 PyTorch；文中贴的输出是在一台 Intel Mac、PyTorch 2.2.2（CPU）上跑出来的。`triton_gdn_decode.py` 要装 Triton 3.8 及以上：有 NVIDIA 或 AMD 显卡时直接跑，没有显卡时加 `TRITON_INTERPRET=1` 用解释器在 CPU 上跑（只验证数值，不反映速度）。第四、五、七章讲的 FLA、SSD、FlashInfer、CuTe DSL、ReplaySSM 等真实 kernel 需要对应的 GPU，本文只读它们的源码，没有运行。

## 十一、自测

1. Qwen3-Next 一个 GDN 层一个请求的 ssm_state 是什么形状，bf16 下占多少字节？上下文从 4K 涨到 32K，它变不变？
   <details markdown="1"><summary>答案</summary>

   `[32, 128, 128]`（value head 数，$$d_v$$，$$d_k$$），$$32 \times 128 \times 128 \times 2 = 1{,}048{,}576$$ 字节，即 1 MiB。不变：它和上下文长度无关，随上下文增长的只有 attention 层的 KV。

   </details>

2. 第二章第 1 节的例子里，若 $$\gamma$$ 改成 1（不衰减），t2 的输出是多少？
   <details markdown="1"><summary>答案</summary>

   三个外积直接相加：[[1, 0], [0, 0]] + [[0, 0], [0, 2]] + [[3, 1], [3, 1]] = [[4, 1], [3, 3]]。q = (1, 1) 是两行相加，得 (7, 4)。

   </details>

3. GDN 的按块 prefill 里，FLA 的六步哪一步是沿块串行的？块长 64 时，一个 8192 token 的 prompt 串行几步？
   <details markdown="1"><summary>答案</summary>

   第 5 步 `chunk_gated_delta_rule_fwd_h`（`chunk_delta_h.py` 里的 `for i_t in range(NT)`）。$$8192 / 64 = 128$$ 步。

   </details>

4. 不开 prefix caching、不开投机解码时，一个请求在一个 GDN 组里占几块？块号在请求生命周期里会变吗？
   <details markdown="1"><summary>答案</summary>

   1 块（`MambaManager.max_allocated_blocks_per_request` 返回 $$1 + 0$$）。不变：`mamba_block_size` 等于 `max_model_len`，一块覆盖整个序列，每步在这一块里原地改写。

   </details>

5. Qwen3-Next 在 vLLM 里 attention 的 `block_size` 为什么是 576 而不是默认的 64？
   <details markdown="1"><summary>答案</summary>

   所有组共用一套块号，各组的页必须一样大。GDN 的页是 1,097,728 字节，attention 每 token 2048 字节，按 `_align_hybrid_block_size` 取 64 的整数倍、使 attention 页 ≥ GDN 页：$$64 \times \lceil 1{,}097{,}728 / (64 \times 2048) \rceil = 64 \times 9 = 576$$。GDN 页再补齐到 $$576 \times 2048 = 1{,}179{,}648$$ 字节。

   </details>

6. 在 H100 上跑 Qwen3-Next，不加任何开关，GDN 的 prefill 和 decode 各用哪个 kernel？想换成 FLA 的 Triton prefill 要加什么？
   <details markdown="1"><summary>答案</summary>

   prefill：FlashInfer（SM90 且 $$d_k = d_v = 128$$，`auto` 选它，首次 JIT 编译）；decode：FLA 的 `fused_recurrent_gated_delta_rule_packed_decode`（纯 decode batch），混合 batch 的 decode 段用 `fused_sigmoid_gating_delta_rule_update`。加 `--gdn-prefill-backend triton`。

   </details>

7. 投机解码一步验证 4 个 token（K = 3），只接受了前 2 个。下一步 GDN 的单步 kernel 从哪里读初始状态？
   <details markdown="1"><summary>答案</summary>

   从这个请求 `state_indices_tensor_d` 的第 `num_accepted_tokens − 1 = 1` 列（从 0 数）指的槽位读：上一步处理第 2 个 token 后，kernel 把状态写进了这一列的槽位。

   </details>

8. 混合模型里只要有一个 GDN 层，含 prefill 的 batch 还能整图重放 CUDA Graph 吗？为什么？
   <details markdown="1"><summary>答案</summary>

   不能。GDN 的 builder 声明 `UNIFORM_BATCH`，model runner 取各组最低的一级，整图只用于每个请求 token 数相同的 batch（纯 decode，含草稿 token）；Mamba 的 `build_for_cudagraph_capture` 也断言只录 decode。含 prefill 的 batch 走分段图，GDN 算子在断点处、图外执行。

   </details>

9. 块长 64、每个 token 的 $$g = -2$$，在 fp32 下用 `torch.exp(G[:, None] - G[None, :]) * mask` 算块内衰减比，会出什么问题？怎么改？
   <details markdown="1"><summary>答案</summary>

   右上角的 $$G_i - G_j$$ 最大是 $$63 \times 2 = 126$$，超过 fp32 `exp` 的上溢阈值 88.72，190 个位置成了 inf，乘掩码的 0 变成 NaN；输出的块内项再乘 $$U$$，把 NaN 摊进 19 整行（末状态不受影响）。改成先把 $$j > i$$ 的位置填 $$-\infty$$ 再取指数，右上角是精确的 0；kernel 里也可以像 FLA 那样用 `tl.where` 选掉，或像 SSD 那样先把指数截到 0 以下。

   </details>

10. Mamba-1 的 prefill 为什么不能像 Mamba-2 那样在块内用矩阵乘？
    <details markdown="1"><summary>答案</summary>

    Mamba-1 的 $$A$$ 是 $$[D, N]$$，一个 token 的衰减 $$\exp(\Delta_t[d] A[d, n])$$ 每个元素都不同。块内项里 $$n$$ 同时出现在 $$C_i[n] B_j[n]$$ 和指数里，按 $$n$$ 求和提不出来，得不到 $$(C B^\top) \odot \Gamma$$ 的形式，只能把每个 $$(d, n)$$ 当一条一阶递推做并行前缀扫描（$$\log_2 T$$ 轮逐元素乘加，用不上 Tensor Core）。Mamba-2 的 $$A$$ 是一个数，指数与 $$n$$ 无关，块内就是 $$(C B^\top) \odot \Gamma$$ 再乘 $$\Delta x$$，两次矩阵乘。

    </details>

## 十二、附录

### 1. Mamba-1 的并行前缀扫描

Mamba-1（论文 arXiv 2312.00752，2023）的核心层叫 S6（selective state space，选择性状态空间），递推和第二章第 3 节同一个样子，差别在衰减的形状。一层有 $$D$$ 个通道，每个通道一个 $$N$$ 维状态；$$A$$ 是一个 $$D \times N$$ 的矩阵（每个通道一组 $$N$$ 个衰减系数），步长 $$\Delta_t$$ 每个通道一个：

$$
h_t[d, n] = \exp\big(\Delta_t[d]\, A[d, n]\big)\, h_{t-1}[d, n] + \Delta_t[d]\, x_t[d]\, B_t[n],\qquad
y_t[d] = \sum_{n} C_t[n]\, h_t[d, n]
$$

Mamba2 把 $$A$$ 收成每个 head 一个负数、$$\Delta_t$$ 每个 head 一个数，一个 token 的衰减 $$\exp(\Delta_t A)$$ 就只剩一个数。

**块内为什么写不成矩阵乘。** 记 $$c_i[d] = \sum_{m \le i} \Delta_m[d]$$（块内累计步长），照第二章第 5 节的办法展开块内项，Mamba-1 是：

$$
y_i[d] \mathrel{+}= \sum_{j \le i} \Big[\sum_n C_i[n]\, B_j[n]\, e^{A[d,n]\,(c_i[d] - c_j[d])}\Big]\, \Delta_j[d]\, x_j[d]
$$

方括号里的 $$n$$ 同时出现在 $$C_i[n] B_j[n]$$ 和指数里，求和提不出来：方括号是一个 $$[D, T, T]$$ 的张量，每个元素是 $$N$$ 个不同指数项的和，没有一处是两个矩阵相乘。Mamba-2 的 $$A$$ 是一个数 $$a$$，累计步长 $$c$$ 也和 $$d$$ 无关，指数提到求和外面：

$$
\sum_n C_i[n]\, B_j[n]\, e^{a\,(c_i - c_j)} = (C B^\top)_{ij}\; \Gamma_{ij}
$$

$$C B^\top$$ 是一次矩阵乘，逐元素乘上衰减比 $$\Gamma$$（第三章第 2 节的 `Gam`）后再乘 $$\Delta x$$，又是一次矩阵乘。第二章第 3 节说「Mamba2 是一种线性注意力」，靠的就是这一步。

**Mamba-1 怎么并行。** 每个 $$(d, n)$$ 是一条独立的一阶线性递推 $$h_t = a_t h_{t-1} + b_t$$（$$a_t$$ 是衰减，$$b_t = \Delta_t[d]\, x_t[d]\, B_t[n]$$）。先走 $$(a_j, b_j)$$ 再走 $$(a_i, b_i)$$，等于走一步 $$(a_i a_j,\; a_i b_j + b_i)$$，这个合成满足结合律，所以能用**并行前缀扫描**：第 1 轮每个位置和左边相距 1 的位置合成，第 2 轮相距 2，第 3 轮相距 4……$$\log_2 T$$ 轮后，每个位置都合成了从开头到自己的全部步骤。每一轮是对 $$T \times D \times N$$ 个元素的逐元素乘加：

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

### 2. kernel 从哪来

vLLM v0.35.0 不依赖 pip 上的 `fla`（flash-linear-attention）或 `mamba_ssm` 包：`requirements/` 下没有它们，代码里也没有 `import fla`、`import mamba_ssm`。需要的 kernel 都拷进了仓库。下表「写法」一列里，[Triton](# "tip: OpenAI 的 GPU kernel 语言：用 Python 语法写按块处理的 kernel，由编译器生成 GPU 代码；NVIDIA、AMD、Intel 的 GPU 上都能编译。") 是 Python 语法的 kernel 语言，[CuTe DSL](# "tip: NVIDIA CUTLASS 4 提供的 Python DSL：用 Python 写 CuTe 风格的 kernel，运行时编译成 GPU 代码。") 是 [CUTLASS](# "tip: NVIDIA 开源的 C++ 模板库，用来写矩阵乘一类的高性能 kernel。") 的 Python 写法；外部库 [FlashInfer](# "tip: 面向 LLM 推理的 kernel 库，提供 attention、采样、GDN、Mamba 等 kernel；部分 kernel 在第一次调用时现场编译（JIT）。") 给 NVIDIA GPU，[AITER](# "tip: AMD 的 AI Tensor Engine for ROCm：AMD 为自家 GPU 写的一组推理 kernel。") 给 AMD GPU：

| 路径 | 内容 | 写法 | 来源 |
|---|---|---|---|
| `vllm/third_party/flash_linear_attention/ops/` | GDN 的分块 prefill（`chunk.py` 等）、单步 decode（`fused_recurrent.py`、`fused_sigmoid_gating.py`）、L2 归一化、门控 RMSNorm、KDA | Triton | 从 flash-linear-attention 拷入（MIT 许可，文件头写明） |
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

- 拷进仓库而不是钉版本依赖，是[《算子的实现路线》](/operator-implementation-routes.html#6-调外部库用别人写好的-kernel自己只写一层封装)里「调外部库」的一种变体：省掉了一个版本钉，代价是上游的修复要手动同步；
- `vllm/third_party/flash_linear_attention/ops/` 下 20 个 `.py`、`vllm/model_executor/layers/mamba/` 下 42 个 `.py`（含子目录）。

[^q0]: 相同的是三样一起交：一种状态布局（从 KV cache 池里分页）、每步由 builder 建的元数据（哪些请求 decode、哪些 prefill、各自的状态槽位）、按这两样读写的 kernel，换实现要一起换。差别有四点：状态定长，不随序列增长，不开 prefix caching 时每个请求只占 1 块；每步原地改写，不是追加；后端只有声明类和 builder，计算写在层里，层类型一对一决定后端，不走优先级表；prefill 和 decode 是两套 kernel。详见[第八章](#八接进-vllm)。
[^q1]: 三种算法（逐 token 递推、一次性矩阵、按块）结果相同，成本不同。prefill 一次几千个 token，逐 token 要串行几千步且用不上矩阵乘单元，所以用按块：块内是矩阵乘，块间只串行传一个状态，GDN 块长 64 时 4096 个 token 串行 64 步。decode 每个请求只有 1 个 token，按块没有意义，单步 kernel 一次做完「读槽位、更新、写回」。两套 kernel 读写同一个槽位，所以能接力。详见[第二章第 5 节](#5-同一个结果的三种算法)和[第四章](#四vllm-的-gdn-是怎么做的)。
[^q2]: 只能提前另存。prefix caching：`mamba_block_size` 对齐到 attention 的 `block_size`，块 p 存算完 $$(p+1) \times$$ `block_size` 个 token 时的状态，decode 跨块时先把状态拷进新块、旧块留作快照，prefill 切在块边界（或由 kernel 在块边界导出检查点），命中时取最近的一份快照。投机解码：每个草稿 token 多分一块，单步 kernel 把每个 token 后的状态写进各自的槽位，下一步按接受数选一份读；conv_state 多留 K 个输入。开 `--use-replayssm` 时另存的是「检查点 + 最近若干步的输入」：任何时刻的状态都由检查点重放环里的条目得到，Mamba2 的投机解码因此不再多分状态块。详见[第七章](#七怎样回到过去的状态)。
