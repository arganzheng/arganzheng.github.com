---
layout: post
series: operator-development
title: "算子开发（06）：线性注意力与 SSM：带定长递推状态的算子"
subtitle: "Linear Attention and SSM Operators: Fixed-Size Recurrent State, Chunked Prefill Scan, Per-Step Decode Update and Hybrid Cache Integration"
tags: [Operator, Kernel, vLLM, Mamba, Linear-Attention, SSM, KV-Cache, AI-Infra]
catalog: true
---

> **更新 @2026-12-20**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

Qwen3-Next-80B-A3B 有 48 层，每 4 层里只有 1 层是 attention，另外 3 层是 [Gated DeltaNet](# "tip: 一种线性注意力：每个 head 维护一个定长的状态矩阵，每来一个 token 先按门控遗忘一部分，再按 delta rule 改写状态里与这个 key 相关的那部分。论文 arXiv 2412.06464。")（下文简称 GDN）。两种层在模型代码里各是一行：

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

[《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html)讲的 attention 层要读一块跨步存在、随序列增长的 KV cache。GDN 层也绑一份跨步的状态，但它**不随序列增长**：每个请求在每个 GDN 层只有一个 conv_state（最近 3 个卷积输入）和一个 ssm_state（一组递推状态矩阵），Qwen3-Next 上合计约 1.05 MiB，第 10 个 token 和第 10 万个 token 时一样大。每来一个 token，这份状态被**原地改写**一次。[Mamba2](# "tip: 一种状态空间模型（SSM，state space model）层：每个 head 维护一个定长状态，每个 token 按输入决定的衰减系数把旧状态缩小，再加上这个 token 的贡献。论文 arXiv 2405.21060。") 一类的 SSM 层、MiniMax 一类的线性注意力层都是这样。

这类层在 vLLM 里沿用了 attention 后端那一套框架：一个后端类、一个每步建元数据的 builder、一块从 KV cache 池里分出来的显存。本文的核心问题是：

> **这类层和 attention 后端一样要连「状态布局 + 每步元数据」一起交，它们差在哪里？[^q0] 同一个递推式，为什么 prefill 和 decode 要用两套 kernel？[^q1] 状态是覆盖式更新的，[prefix caching](# "tip: 多个请求有相同的开头（如同一段 system prompt）时，后来的请求直接复用先来的请求算好的缓存，从相同部分的末尾接着算。") 和[投机解码](# "tip: 先用一个小模型或额外的头一次猜出 K 个 token，再让大模型一步验证这 K 个 token，接受前面猜对的那几个。")要回到过去的某个状态时怎么办？[^q2]**

> **这类算子绑的是一份定长、原地改写的递推状态。状态的形状由层的维度定死，在启动时随 KV cache 一起分配；用哪个后端由层的类型定，用哪个 kernel 在构造层时按平台定；prefill 用「块内矩阵乘、块间传状态」的按块扫描 kernel，decode 用「读一个状态、更新一次、写回」的单步 kernel；要回到过去，只能靠提前把那个时刻的状态另存一份。**

递推式本身的推导（线性注意力为什么能写成递推、三种算法的成本、delta rule 的含义）见《现代 LLM 结构》的[《长上下文的成本与结构手段》](/long-context-cost-and-structural-remedies.html#四换掉-attention线性-attentionssm-与混合架构)，本文只把实现要用到的部分重写一遍。

## 一、总览

本文按**一类算子从算什么到接进引擎**的顺序组织，和[《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html)用同一个骨架，方便逐章对照两类状态的差别。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：本篇主线：从递推式到一个接进 vLLM 的 GDN / Mamba2 层
flowchart TB
    subgraph GA["算什么、怎么写（第二、三章）"]
        direction TB
        C2["<b>这类层算什么（第二章）</b><br/>• 线性注意力、Gated DeltaNet、Mamba2 的递推式<br/>• 短卷积与 conv_state<br/>• 3 个 token 手算：递推、矩阵、按块三种算法同一结果"]
        C3["<b>最小实现（第三章）</b><br/>• 逐 token 递推、按块并行、decode 一步<br/>• 状态槽位与 conv_state<br/>• Qwen3-Next 一个请求的状态与 KV cache 比"]
        C2 -- "把手算的三种算法写成代码" --> C3
    end
    subgraph GB["现有实现与选择（第四、五章）"]
        direction TB
        C4["<b>现有实现各怎么做（第四章）</b><br/>• GDN：FLA 的六步分块 kernel、单步 kernel<br/>• Mamba2：SSD 五步与 selective_state_update<br/>• 短卷积、Lightning Attention、状态布局"]
        C5["<b>什么时候选哪种（第五章）</b><br/>• 层类定后端，层里再选 kernel<br/>• GDN prefill 的六个 kernel、Mamba2 的三个开关<br/>• CPU 上导入时把函数换掉"]
        C4 -- "一个层有几套 kernel，怎么挑" --> C5
    end
    subgraph GC["接进引擎与验收（第六、七章）"]
        direction TB
        C6["<b>接进 vLLM（第六章）</b><br/>• 后端两个类，计算在层里<br/>• 每步元数据、和 KV cache 共用块池<br/>• prefix caching、投机解码、CUDA Graph"]
        C7["<b>测试与验收（第七章）</b><br/>• 和逐 token 递推比、容忍度<br/>• v0.35.0 的测试文件"]
        C6 -- "写完怎么验" --> C7
    end
    C3 -- "真实 kernel 在同样三步上各有取舍" --> C4
    C5 -- "自己写一个要实现什么" --> C6
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 a
    class C4,C5 b
    class C6,C7 c
```

**说明**：

- **算什么 ① 递推式**：三种层各自的公式，以及它们为什么能看成同一个「带衰减的线性注意力」；一个 3 个 token 的例子用三种算法各算一遍（[第二章](#二这类层算什么)）。
- **算什么 ② 最小实现**：CPU 上的 PyTorch 代码，按块和逐 token 的结果对上；decode 一步怎样读写状态槽位；一个请求的状态占多少字节（[第三章](#三自己实现一个最小的)）。
- **现有实现 ① 各 kernel 怎么做**：v0.35.0 里每一步由哪个 kernel 做、哪些来自外部库、状态在显存里怎么放（[第四章](#四现有实现各是怎么做的)）。
- **现有实现 ② 怎么选**：这类层没有 attention 那样的优先级表，后端由层的类型一对一定下，kernel 在层内部按平台和开关选（[第五章](#五什么时候选哪种)）。
- **接进引擎 ① 接口**：后端类、元数据、状态和 KV cache 怎样共用一个块池，prefix caching 与投机解码怎样处理覆盖式的状态（[第六章](#六接进-vllm)）。
- **接进引擎 ② 测试**：和谁比、容忍度、测试文件（[第七章](#七测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 这类层算什么 | 线性注意力<br/>Gated DeltaNet<br/>Mamba2<br/>短卷积与 conv_state<br/>手算：递推与矩阵形式<br/>按块：块内矩阵、块间传状态 |
| 三 | 最小实现 | 逐 token 递推<br/>按块并行<br/>两种算法对照<br/>decode 一步与状态槽位<br/>conv_state<br/>状态占多少字节 |
| 四 | 现有实现 | 目录与来源<br/>一层 GDN 的一次调用<br/>GDN 的 prefill kernel<br/>GDN 的 decode kernel<br/>Mamba2<br/>短卷积<br/>Lightning Attention<br/>状态布局<br/>对比表 |
| 五 | 什么时候选哪种 | 两层选择<br/>GDN prefill 的 kernel<br/>GDN decode 的 kernel<br/>Mamba2 的 kernel 开关<br/>CPU<br/>判断表 |
| 六 | 接进 vLLM | 和 attention 后端对照<br/>层要实现的方法<br/>每步的元数据<br/>和 KV cache 共用块池<br/>prefix caching<br/>投机解码<br/>CUDA Graph<br/>加一种新层的清单 |
| 七 | 测试与验收 | 和逐 token 递推比<br/>测试文件<br/>确认选中了哪个 kernel |
| 八 | 本文小结 |  |
| 九 | 自测 | 8 道题 |

表：本文的章节安排

版本：vLLM v0.35.0；练习代码在 PyTorch 2.2.2（CPU）上写成。贯穿全文的真实例子是 Qwen3-Next-80B-A3B，维度取自它的[官方配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json)：48 层，`full_attention_interval = 4`，即 36 层 GDN、12 层 attention；GDN 层 16 个 key head、32 个 value head，head 维都是 128，卷积宽 4；attention 层 2 个 KV head，head 维 256；bf16。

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

MiniMax 的 Lightning Attention 就是这个式子，每个 head 一个固定的 $$\gamma$$（vLLM 里 Ring-linear 一类模型的 `BailingMoELinearAttention` 用它）。

### 2. Gated DeltaNet：先遗忘，再只写差额

GDN 在线性注意力上改了两处：衰减 $$\alpha_t$$ 由当前 token 算出；写进状态的不是 $$v_t$$ 本身，而是「新值减去状态里已经存着的旧值」：

$$
u_t = \beta_t\,\big(v_t - \alpha_t S_{t-1}^\top k_t\big),\qquad
S_t = \alpha_t S_{t-1} + k_t u_t^\top,\qquad
o_t = S_t^\top q_t
$$

**说明**：

- $$\alpha_t S_{t-1}^\top k_t$$ 是衰减后的状态在 $$k_t$$ 方向上存着的 value，$$u_t$$ 只写差额，$$\beta_t$$（0 到 1）决定改写多少；
- $$\alpha_t = \exp(g_t)$$，$$g_t = -\exp(A_{\log})\cdot\mathrm{softplus}(a_t + b_{dt})$$，$$A_{\log}$$、$$b_{dt}$$ 是每个 value head 一个的参数，$$a_t$$ 是这个 token 投影出来的一个数；$$\beta_t = \mathrm{sigmoid}(b_t)$$（配置里 `linear_allow_neg_eigval` 为真时再乘 2）；
- $$q_t$$、$$k_t$$ 先做 [L2 归一化](# "tip: 把向量除以它的长度（各分量平方和的平方根），归一化后长度为 1。")，$$q_t$$ 再乘 $$1/\sqrt{d_k}$$。

vLLM v0.35.0 的单步 kernel 就是逐行照这个式子写的：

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

### 3. Mamba2：同一个递推，换一套名字

Mamba2 的一个 head 维护一个 $$P \times N$$ 的状态 $$h$$（$$P$$ 是 head 维 `head_dim`，$$N$$ 是 `d_state`）。每个 token 带来 $$x_t$$（$$P$$ 维）、$$B_t$$、$$C_t$$（$$N$$ 维）和一个步长 $$\Delta_t$$：

$$
h_t = \exp(\Delta_t A)\, h_{t-1} + \Delta_t\, x_t B_t^\top,\qquad
y_t = h_t C_t + D\, x_t
$$

**说明**：

- $$A$$ 是每个 head 一个的负数，$$\exp(\Delta_t A)$$ 落在 0 到 1 之间，就是衰减；$$\Delta_t = \mathrm{softplus}(dt_t + b_{dt})$$；
- $$D\,x_t$$ 是一条跳过状态的直连，和递推无关；
- 把 $$h$$ 转置成 $$N \times P$$ 再看，它和第 1 节的式子一一对上。

| 带衰减的线性注意力 | Mamba2 | 形状（一个 head） |
|---|---|---|
| $$q_t$$ | $$C_t$$ | $$N$$ |
| $$k_t$$ | $$B_t$$ | $$N$$ |
| $$v_t$$ | $$\Delta_t x_t$$ | $$P$$ |
| $$\gamma_t$$ | $$\exp(\Delta_t A)$$ | 标量 |
| $$S_t$$（$$d_k \times d_v$$） | $$h_t^\top$$ | $$N \times P$$ |

表：Mamba2 与带衰减的线性注意力的对应

这就是 Mamba2 论文说的 SSD（state space duality）：Mamba2 是一种 key、query 维度为 $$N$$、衰减为标量的线性注意力。所以下面的按块算法对三种层都适用，第三章的代码也只写一套。vLLM 的 decode kernel 里对应的两行：

```python title="vllm/model_executor/layers/mamba/ops/mamba_ssm.py：_selective_scan_update_kernel（v0.35.0，节选）"
dB = B[None, :] * dt[:, None] if not TIE_HDIM else B * dt
state = state * dA + dB * x[:, None]
...
out = tl.sum(state * C[None, :], axis=1)
if HAS_D:
    out += x * D
```

`dA` 在前面算好：`dA = fast_exp(A * dt)`，Mamba2 里 `A`、`dt` 每个 head 一个，`dA` 是标量。

### 4. 短卷积与 conv_state

Mamba2 和 GDN 在递推之前，都先让投影出来的向量过一个**逐通道的因果卷积**：宽度 $$w = 4$$，每个通道一组 4 个权重，第 $$t$$ 个输出只看第 $$t-3$$ 到 $$t$$ 个输入，再过 SiLU：

$$
y_t[c] = \mathrm{silu}\Big(\sum_{j=0}^{w-1} W[c, j]\; x_{t-w+1+j}[c]\Big)
$$

decode 时第 $$t$$ 步要用到前 3 个 token 的输入，所以每个请求要留**最近 $$w - 1 = 3$$ 个输入**，这就是 conv_state。GDN 里过卷积的是 q、k、v 拼在一起的向量，Qwen3-Next 上是 $$128 \times 16 \times 2 + 128 \times 32 = 8192$$ 个通道，conv_state 是 $$3 \times 8192$$ 个数。

| 状态 | 存什么 | 每步怎么变 | Qwen3-Next 一个 GDN 层 |
|---|---|---|---|
| conv_state | 最近 $$w-1$$ 个卷积输入 | 左移一格，补进本步的输入 | $$3 \times 8192$$ |
| ssm_state | 递推状态 $$S$$ | $$S \leftarrow \alpha S + k u^\top$$ | $$32 \times 128 \times 128$$ |

表：一个 GDN 层每个请求的两份状态

LFM2 一类模型的 `ShortConv` 层只有卷积、没有递推，只存 conv_state。

### 5. 手算：3 个 token 的递推与矩阵形式

取 $$d_k = d_v = 2$$、衰减固定为 $$\gamma = 0.5$$、3 个 token：

| $$t$$ | $$q_t$$ | $$k_t$$ | $$v_t$$ |
|---:|---|---|---|
| 1 | (1, 0) | (1, 0) | (1, 2) |
| 2 | (1, 1) | (0, 1) | (3, 0) |
| 3 | (0, 1) | (1, 1) | (2, 2) |

表：手算例子的 3 个 token

**1、逐 token 递推。** $$S$$ 写成两行，第 $$i$$ 行对应 key 的第 $$i$$ 维；$$o_t = S_t^\top q_t$$ 就是按 $$q_t$$ 把 $$S_t$$ 的两行加权相加：

| $$t$$ | $$\gamma S_{t-1}$$ | $$k_t v_t^\top$$ | $$S_t$$ | $$o_t$$ |
|---:|---|---|---|---|
| 1 | [[0, 0], [0, 0]] | [[1, 2], [0, 0]] | [[1, 2], [0, 0]] | 第 1 行 = (1, 2) |
| 2 | [[0.5, 1], [0, 0]] | [[0, 0], [3, 0]] | [[0.5, 1], [3, 0]] | 两行相加 = (3.5, 1) |
| 3 | [[0.25, 0.5], [1.5, 0]] | [[2, 2], [2, 2]] | [[2.25, 2.5], [3.5, 2]] | 第 2 行 = (3.5, 2) |

表：逐 token 递推的状态与输出

**2、一次性矩阵形式。** 把递推展开，$$o_t = \sum_{j \le t} \gamma^{t-j}(q_t^\top k_j)\, v_j$$。记 $$A_{tj} = \gamma^{t-j}\, q_t^\top k_j$$（$$j \le t$$，否则为 0）：

$$
A = \begin{pmatrix} 1 & 0 & 0 \\ 0.5 \times 1 & 1 & 0 \\ 0.25 \times 0 & 0.5 \times 1 & 1 \end{pmatrix}
= \begin{pmatrix} 1 & 0 & 0 \\ 0.5 & 1 & 0 \\ 0 & 0.5 & 1 \end{pmatrix},\qquad
O = A V = \begin{pmatrix} 1 & 2 \\ 3.5 & 1 \\ 3.5 & 2 \end{pmatrix}
$$

$$O$$ 的第 2 行是 $$0.5 \times (1, 2) + 1 \times (3, 0) = (3.5, 1)$$，第 3 行是 $$0 \times (1, 2) + 0.5 \times (3, 0) + 1 \times (2, 2) = (3.5, 2)$$。

**说明**：

- $$q_2^\top k_1 = (1,1)\cdot(1,0) = 1$$，乘 $$\gamma^1 = 0.5$$；$$q_3^\top k_1 = (0,1)\cdot(1,0) = 0$$，所以 $$A_{31} = 0$$；
- 三行输出和递推的 $$o_1, o_2, o_3$$ 逐项相同。矩阵形式没有串行的步骤，代价是一个 $$T \times T$$ 的中间矩阵 $$A$$，和 attention 一样是 $$O(T^2)$$。

### 6. 按块：块内矩阵、块间传状态

prefill 要一次处理几千个 token。逐 token 递推要串行几千步，每步只做一个 $$d_k \times d_v$$ 的逐元素更新，用不上 GPU 的矩阵乘单元；矩阵形式又是 $$O(T^2)$$。按块的算法取中间：把序列切成长 $$C$$ 的块，块内用矩阵形式，块与块之间只传一个状态。对带衰减的线性注意力，第 $$c$$ 块的输出和块末状态是（$$i$$、$$j$$ 是块内序号，从 1 数起）：

$$
o_i = \underbrace{\gamma^{i}\, S_{[c-1]}^\top q_i}_{\text{块间项}} + \underbrace{\sum_{j \le i} \gamma^{i-j} (q_i^\top k_j)\, v_j}_{\text{块内项}},\qquad
S_{[c]} = \gamma^{C} S_{[c-1]} + \sum_{j=1}^{C} \gamma^{C-j} k_j v_j^\top
$$

取 $$C = 2$$ 再算一遍上面的例子：

| 块 | 进入时的状态 | 块间项 | 块内项 | 输出 | 结束时的状态 |
|---|---|---|---|---|---|
| 1（token 1、2） | 全 0 | (0, 0)、(0, 0) | (1, 2)、(3.5, 1) | (1, 2)、(3.5, 1) | [[0.5, 1], [3, 0]] |
| 2（token 3） | [[0.5, 1], [3, 0]] | $$0.5 \times$$ 第 2 行 = (1.5, 0) | (2, 2) | (3.5, 2) | [[2.25, 2.5], [3.5, 2]] |

表：块长 2 的按块计算

块 1 结束时的状态就是递推的 $$S_2$$，块 2 结束时就是 $$S_3$$，输出也和前两种算法相同。三种算法算的是同一个式子，这是 prefill 能按块并行、decode 能接着 prefill 留下的状态往下走的依据。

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

- 按块扫描里，各块的块内项互不依赖，可以同时算；只有块间那条状态链是串行的，$$T$$ 个 token 只串行 $$T/C$$ 步。vLLM 里 GDN 的块长是 64，一个 4096 token 的 prompt 串行 64 步；
- decode 每个请求只有 1 个 token，按块没有意义，单步 kernel 一次把「读状态、更新、写回」做完；
- 两套 kernel 读写的是同一个状态槽位，所以一个请求可以先 prefill、再 decode，也可以在 [chunked prefill](# "tip: 把一个长 prompt 的 prefill 切成几段，分几步做完，每步和别的请求的 decode 拼成一个 batch。") 时分几段 prefill，每段从槽位读出上一段留下的状态。

GDN 的块内多一步：$$u_i$$ 依赖块内前面的 token 写进状态的东西，所以整块的 $$u$$ 满足一个 $$C \times C$$ 的下三角方程组（推导见[《长上下文的成本与结构手段》的「同一个算式的三种算法」](/long-context-cost-and-structural-remedies.html#3-同一个算式的三种算法递归并行分块)一节）。第三章的代码会把它解出来。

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

### 2. 按块并行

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
    Gam = torch.exp(G[:, None] - G[None, :])             # gamma_i / gamma_j
    lower = torch.tril(torch.ones(n, n, dtype=q.dtype), -1)
    if delta:
        # (I + M) U = R：下三角方程组，M 是块内 token 两两之间 k 的相似度
        # !ref ch-m +1
        M = beta[:, None] * Gam * (k @ k.T) * lower
        R = beta[:, None] * (v - gam[:, None] * (k @ S0))
        # !ref ch-solve +1
        U = torch.linalg.solve_triangular(torch.eye(n, dtype=q.dtype) + M, R,
                                          upper=False, unitriangular=True)
    else:
        U = v
    causal = torch.tril(torch.ones(n, n, dtype=q.dtype))
    # !ref ch-out
    out = gam[:, None] * (q @ S0) + ((q @ k.T) * Gam * causal) @ U   # 块间项 + 块内项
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

- [`M` 和 `R`](#ch-m) 是上面方程组的左右两边。`k @ k.T` 是块内 key 两两的内积，乘上衰减比 `Gam`、`beta`，只留严格下三角；
- [`solve_triangular`](#ch-solve) 解出整块的 $$U$$。$$U$$ 就是这一块里每个 token 真正写进状态的值；
- [输出](#ch-out)是块间项（用 $$q$$ 读块起点的状态，乘衰减 $$\gamma_i$$）加块内项（一个下三角的 $$n \times n$$ 矩阵乘 $$U$$），和第二章第 6 节的式子同形，只是 $$v$$ 换成了 $$U$$；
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
- float32 下的差在 $$10^{-7}$$ 量级。真实 kernel 用 bf16 输入、fp32 累加，块内矩阵乘和逐步更新的舍入顺序不同，差会大得多，第七章的容忍度就是按这个定的。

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

### 4. decode 一步：读槽位、更新、写回

引擎里的状态不是一个个单独的张量，而是一个大张量按请求分槽位：`state_pool[slot]` 是一个请求的状态。decode 一步从槽位读出状态，更新一次，再原地写回：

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

这里的「0 号留作空槽」和 vLLM 一致：块号 0 是空块（`NULL_BLOCK_ID = 0`，`vllm/v1/attention/backends/utils.py:56`），[CUDA Graph](# "tip: CUDA 的一个功能：把一串 kernel 调用连同它们的参数录下来，之后一次提交重放。只录了几档 batch 大小，真实 batch 要补齐到最近的一档。") 补齐出来的行都指向它，单步 kernel 读到 0 号直接返回（`fused_recurrent.py:114`）。

### 5. conv_state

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

### 6. 状态占多少字节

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

## 四、现有实现各是怎么做的

### 1. 目录与来源：哪些自带、哪些来自库

vLLM v0.35.0 不依赖 pip 上的 `fla`（flash-linear-attention）或 `mamba_ssm` 包：`requirements/` 下没有它们，代码里也没有 `import fla`、`import mamba_ssm`。需要的 kernel 都拷进了仓库。下表「写法」一列里，[Triton](# "tip: OpenAI 的 GPU kernel 语言：用 Python 语法写按块处理的 kernel，由编译器生成 GPU 代码；NVIDIA、AMD、Intel 的 GPU 上都能编译。") 是 Python 语法的 kernel 语言，[CuTe DSL](# "tip: NVIDIA CUTLASS 4 提供的 Python DSL：用 Python 写 CuTe 风格的 kernel，运行时编译成 GPU 代码。") 是 CUTLASS 的 Python 写法；外部库 [FlashInfer](# "tip: 面向 LLM 推理的 kernel 库，提供 attention、采样、GDN、Mamba 等 kernel；部分 kernel 在第一次调用时现场编译（JIT）。") 给 NVIDIA GPU，[AITER](# "tip: AMD 的 AI Tensor Engine for ROCm：AMD 为自家 GPU 写的一组推理 kernel。") 给 AMD GPU：

| 路径 | 内容 | 写法 | 来源 |
|---|---|---|---|
| `vllm/third_party/flash_linear_attention/ops/` | GDN 的分块 prefill（`chunk.py` 等）、单步 decode（`fused_recurrent.py`、`fused_sigmoid_gating.py`）、L2 归一化、门控 RMSNorm、KDA | Triton | 从 flash-linear-attention 拷入（MIT 许可，文件头写明） |
| `vllm/model_executor/layers/mamba/ops/ssd_*.py` | Mamba2 的分块 prefill（SSD 五步） | Triton | 改写自 state-spaces/mamba v2.2.4 的 `ssd_combined.py` |
| `vllm/model_executor/layers/mamba/ops/mamba_ssm.py` | Mamba2 的单步 decode（`selective_state_update`） | Triton | 改写自 state-spaces/mamba v2.2.4 的 `selective_state_update.py`；vLLM 另附按 GPU 型号调好的参数（`configs/selective_state_update/` 下 34 个 JSON） |
| `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` | 短卷积的 prefill（`causal_conv1d_fn`）与 decode（`causal_conv1d_update`） | Triton | 改写自 Dao-AILab/causal-conv1d |
| `csrc/mamba/gdn_prefill_conv.cu` | GDN 纯 prefill 时把卷积和门控预处理融成一个 kernel | CUDA C++ | vLLM 自带 |
| `csrc/gdn/fused_gdn_decode_kernel.cu` | GDN 带草稿 token 的 decode：卷积后处理与递推融成一个 kernel | CUDA C++ | vLLM 自带；ROCm 上用同名的 Triton 移植 |
| `vllm/model_executor/layers/mamba/ops/gdn_chunk_cutedsl/` | GDN 的分块 prefill，Blackwell 专用 | CuTe DSL | vLLM 自带，依赖 `nvidia-cutlass-dsl==4.8.0`（`requirements/cuda.txt:26`） |
| `vllm/model_executor/layers/lightning_attn.py` | Lightning Attention 的 prefill 与 decode | Triton | vLLM 自带 |
| `vllm/model_executor/layers/mamba/ops/cpu/`、`csrc/cpu/mamba_cpu.cpp` | CPU 上 Mamba2 的 SSD 与单步更新 | C++ + PyTorch | vLLM 自带 |
| `csrc/cpu/sgl-kernels/fla.cpp`、`conv.cpp` | CPU 上 GDN 的门控与递推、短卷积 | C++ | 文件头写明改编自 SGLang 的 `sgl-kernel/csrc/cpu` |
| FlashInfer（`flashinfer.gdn_prefill`、`flashinfer.mamba`） | GDN 分块 prefill、Mamba2 单步与分块 | CUDA（部分 JIT） | 外部库，`flashinfer-python==0.7.6.post1`（`requirements/cuda.txt:13`） |
| AITER、`_rocm_C` | ROCm 上的 GDN prefill（FlyDSL、HIP） | — | AITER 是外部库；HIP kernel 只在 RDNA3.5 构建 |

表：v0.35.0 里线性注意力与 SSM 的 kernel 从哪来

**说明**：

- 拷进仓库而不是钉版本依赖，是[《算子的实现路线》](/operator-implementation-routes.html#7-调外部库用别人写好的-kernel自己只写一层封装)里「调外部库」的一种变体：省掉了一个版本钉，代价是上游的修复要手动同步；
- `vllm/third_party/flash_linear_attention/ops/` 下 20 个 `.py`、`vllm/model_executor/layers/mamba/` 下 42 个 `.py`（含子目录）。

### 2. 一层 GDN 的一次调用

`QwenGatedDeltaNetAttention.forward_cuda`（`qwen_gdn_linear_attn.py:1453`）分三段：输入投影、核心算子、门控归一化与输出投影。核心算子是一个注册过的 PyTorch 算子 `vllm::qwen_gdn_attention_core`（`qwen_gdn_linear_attn.py:2961`），里面调 `_forward_core`（`qwen_gdn_linear_attn.py:1970`）。它把本步的 token 按请求分成 decode 和 prefill 两段，各走各的 kernel：

| 步骤 | prefill 的 token | decode 的 token | 读写的状态 |
|---|---|---|---|
| 短卷积 | 纯 prefill 的 batch：`gdn_prefill_conv`（CUDA，卷积和门控预处理一起做）<br/>否则：`causal_conv1d_fn` | `causal_conv1d_update` | conv_state：读、写 |
| 门控预处理 | `fused_post_conv_prep`：拆 q、k、v，L2 归一化，算 $$g$$、$$\beta$$ | 并进下一步的 kernel | 无 |
| 递推 | 分块 kernel，由第五章第 2 节选定：Triton/FLA 时先用 `gather_initial_states` 把各请求的状态收拢成连续张量，再调 `chunk_gated_delta_rule`；FlashInfer 时走 `_forward_flashinfer_prefill`<br/>算完都用 `scatter_states` 把末状态写回槽位 | 纯 decode 的 batch：`fused_recurrent_gated_delta_rule_packed_decode`，门控、L2 归一化、一步递推在一个 kernel 里<br/>混合 batch 的 decode 段：`fused_sigmoid_gating_delta_rule_update`<br/>都按槽位原地读写 | ssm_state：读、写 |

表：一层 GDN 在 prefill 与 decode 两段各调哪些 kernel（v0.35.0，CUDA，不开投机解码）

**说明**：

- 混合 batch 里 decode 在前、prefill 在后（builder 声明了 `reorder_batch_threshold = 1`，model runner 会把每个请求 1 个 token 的排到前面），所以「分成两段」就是按 `num_decode_tokens` 切一刀；
- FLA 的分块 kernel 要求各请求的初始状态是一个连续的 `[N, H, V, K]` 张量，所以先 gather、算完再 scatter；decode 的 kernel 直接拿槽位号去大张量里找，不用搬；
- 开投机解码时多一段「带草稿 token 的 decode」，见[第六章第 6 节](#6-投机解码每个草稿-token-一个状态槽位)。

### 3. GDN 的 prefill：FLA 的六步分块 kernel

默认的分块 prefill 是 `chunk_gated_delta_rule`（`vllm/third_party/flash_linear_attention/ops/chunk.py:146`），块长 `FLA_CHUNK_SIZE = 64`：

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

- 最小实现里 `R` 含 $$S_0$$，方程要等上一块的状态才能解。FLA 把它拆成与状态无关的 $$u$$ 和要乘状态的 $$w$$（[WY 表示](# "tip: 把若干个 Householder 型的秩一更新的连乘，写成单位阵减一个低秩矩阵乘积的形式，这样一串更新可以一次用矩阵乘做完。"))，第 3、4 步对所有块并行做完，第 5 步只剩 $$U = u - w S$$ 这一次矩阵乘是串行的。`chunk_delta_h.py:190–204` 正是 `b_v = u - w @ h`，`:155` 的 `for i_t in range(NT)` 是那条串行的块链；
- 第 5 步顺带把每块进入时的状态存进 `h`，第 6 步各块就能并行；
- 每一步的块内计算是若干个 $$64 \times 64$$、$$64 \times 128$$ 的小矩阵乘，Triton 里是 `tl.dot`。它的写法见《GPU Kernel 工程》的[《Triton——块级编程与编译器的边界》的「matmul」一节](/triton-block-level-programming.html#3-matmultldot-与-l2-swizzle)，分块算法的推导见 [DeltaNet 的并行化论文](https://arxiv.org/abs/2406.06484)，本文不重讲。

其余几个 prefill kernel 算的是同一个式子，入口和数据约定不同：

- **FlashInfer**（`fi_chunk_gated_delta_rule`，`qwen_gdn_linear_attn.py:418`）：调 `flashinfer.gdn_prefill.chunk_gated_delta_rule`，门控要先 `exp` 成 $$\alpha$$ 再传（FLA 系的接口传的是 log 空间的 $$g$$），H100 上第一次运行要 JIT 编译；
- **CuTe DSL**（`gdn_chunk_cutedsl/`）：三个 kernel 文件 `kernel_kkt_inv_uw.py`、`kernel_h.py`、`kernel_o.py`，正好是上表的 2–4、5、6 步；
- **AITER FlyDSL / HIP / SYCL / CPU**：分别给 MI300 一类（AMD 数据中心 GPU）、[RDNA3.5](# "tip: AMD 消费级与集成显卡的一代架构，gfx1150 到 gfx1153。")、Intel [XPU](# "tip: vLLM 对 Intel GPU 的平台名，kernel 用 SYCL 写。") 和 CPU。SYCL 是整层融合的算子，选了它连卷积和 decode 也一起换掉。

### 4. GDN 的 decode：一个 kernel 做完门控和一步递推

decode 的 kernel 每个 Triton program 负责（一个请求，一个 value head，$$d_v$$ 方向的一段），把 $$[BV, BK]$$ 的状态整块读进寄存器，跑第二章第 2 节那段循环（decode 时 $$T = 1$$），再写回。v0.35.0 的 GDN decode 有四条路：

| kernel | 文件 | 什么时候用 | 和上面那段循环的差别 |
|---|---|---|---|
| `fused_recurrent_gated_delta_rule_packed_decode` | `fused_recurrent.py` | 纯 decode 的 batch、不开投机解码，`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` 为 1（默认） | 直接读卷积后拼在一起的 q、k、v，门控也在 kernel 里算 |
| `fused_sigmoid_gating_delta_rule_update` | `fused_sigmoid_gating.py` | 混合 batch 里的 decode 段；带草稿 token 的 decode 在下一行的 CUDA kernel 不可用时 | 在 kernel 里由 `A_log`、`a`、`dt_bias`、`b` 算 $$g$$、$$\beta$$ |
| `fused_gdn_decode_post_conv_mtp` | `csrc/gdn/fused_gdn_decode_kernel.cu` | 带草稿 token 的 decode，`VLLM_GDN_DECODE_KERNEL=cuda`（默认）且模型满足条件 | 卷积后的拆分、门控、多 token 递推在一个 CUDA kernel 里 |
| `fused_recurrent_gated_delta_rule_replayssm` | `fused_recurrent_replayssm.py` | `--use-replayssm`（默认关） | 不每步写回整个状态，先把最近若干步的输入攒在环形缓冲里，攒满再一次性写回 |

表：GDN decode 的四个 kernel（v0.35.0）

单步更新是逐元素运算：每个 token 读写一遍 $$32 \times 128 \times 128$$ 个状态元素，只做几次乘加，耗时由搬多少字节决定。ReplaySSM 那一行就是冲着这个来的：省掉每步写回 1 MiB 的状态。

### 5. Mamba2：SSD 五步与 selective_state_update

`MambaMixer2.conv_ssm_forward`（`mamba_mixer2.py:786`）同样先分 decode、prefill 两段。prefill 走 `mamba_chunk_scan_combined_varlen`（`ssd_combined.py:164`），里面五步：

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

decode 走 `selective_state_update`（`mamba_ssm.py:507`，第二章第 3 节贴的就是它的循环体）。它前面有一层分发（`ssu_dispatch.py`），按 `--mamba-backend` 选 Triton（默认）、FlashInfer 或 CPU 的实现。

### 6. 短卷积：causal_conv1d_fn 与 causal_conv1d_update

两个都是 Triton，都在 `vllm/model_executor/layers/mamba/ops/causal_conv1d.py`：

- `causal_conv1d_fn`（`:513`）：prefill，变长 batch，按 `query_start_loc` 找每个请求的起止；`has_initial_state` 为真的请求从 conv_state 读历史，算完把每个请求最后 3 个输入写回它的槽位；
- `causal_conv1d_update`（`:1120`）：decode，每个请求 1 个（投机解码时 $$1 + K$$ 个）token，和第三章第 5 节的 `conv_update` 一样拼窗口、算、左移。

conv_state 每个槽位默认按 `[state_len, dim]` 存（`SD` 布局，`dim` 连续），kernel 要的是 `[dim, state_len]`，层里用 `transpose(-1, -2)` 换步长、不搬数据；设 `VLLM_SSM_CONV_STATE_LAYOUT=DS` 就直接按 `[dim, state_len]` 存（`mamba_utils.py:37–58`）。

### 7. Lightning Attention：线性注意力的另一套 kernel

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

### 8. 状态在显存里怎么放

每种层的状态形状都由 `MambaStateShapeCalculator`（`mamba_utils.py:161`）给出，TP 切分时按 head 切：

| 层 | 状态 | 每个槽位的形状 | 默认数据类型 |
|---|---|---|---|
| GDN（`QwenGatedDeltaNetAttention`） | conv_state<br/>ssm_state | `[w − 1 + K, 2·n_k·d_k + n_v·d_v]`<br/>`[n_v, d_v, d_k]` | 模型的数据类型；ssm_state 可单独设 |
| Mamba2（`MambaMixer2`） | conv_state<br/>ssm_state | `[w − 1 + K, intermediate + 2·groups·d_state]`<br/>`[heads, head_dim, d_state]` | 同上 |
| Lightning（`BailingMoELinearAttention`） | 状态 | `[heads, head_dim, head_dim]` | 模型的数据类型 |
| 短卷积（`ShortConv`） | conv_state | `[w − 1 + K, dim]` | 同上 |

表：各类层每个槽位的状态形状（TP 切分前；K 是投机解码的草稿 token 数，不开时为 0；conv_state 为默认的 SD 布局）

这些状态不单独分配显存，而是和 attention 的 K、V 放在同一个 KV cache 池里：一个层的一个状态槽位就是池里的一页。下图是 Qwen3-Next 的情况，第六章第 4 节讲为什么页的大小会对齐成一样：

![混合模型里同一块显存装两种东西：attention 的 K、V 与 GDN 的定长状态](/img/in-post/linear-attention-and-ssm-operators-state-layout.svg)

**说明**：

- KV cache 默认的 `LBNHC` 布局下，每层（这里是「每组里的第 l 层」）一段连续显存，段内按块号排成一页一页；
- 块号此刻归哪个组，这一页就按那个组的方式解读：归 attention 组时是 576 个 token 的 K、V，归 GDN 组时是一个请求的 conv_state + ssm_state，后面补零到和 attention 页一样大；
- GDN 页的拆法在 `MambaBase.bind_kv_cache`（`abstract.py:37–51`）：把一页看成字节数组，按 `get_state_shape()`、`get_state_dtype()` 依次切出 conv_state、ssm_state 两个视图。层里的 `self.kv_cache[0]`、`self.kv_cache[1]` 就是这两个视图，形状是 `[num_blocks, …]`，第一维的下标就是块号，也就是状态槽位号；
- 不开 prefix caching 时，一个请求在一个 GDN 组里只占 1 块，块号在请求结束前不变。

### 9. 各实现对比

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

## 五、什么时候选哪种

### 1. 两层选择：层类定后端，层里再选 kernel

attention 层选后端时，平台给一张优先级表，后端逐个自报能不能用（[《attention 后端与 KV cache》的「能力检查」](/attention-backends-and-kv-cache-operators.html#3-能力检查每个后端自己说行不行)）。这类层没有这一套：**层的类型一旦定了，后端就定了**。每个层类用 `mamba_type` 说自己是哪一种，查一张枚举表：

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

`ChunkGatedDeltaRule` 是一个 `CustomOp`（[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html)讲过它的分发方式），构造时调 `_resolve_gdn_prefill_backend`（`qwen_gdn_linear_attn.py:206`）决定 `forward` 指向哪个方法。CUDA 部分：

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

decode 没有命令行开关，按 batch 的组成走第四章第 4 节表里的几条路。环境变量 `VLLM_GDN_DECODE_KERNEL`（`cuda` 或 `triton`，默认 `cuda`）只管投机解码时带草稿 token 的那段：`cuda` 用融合的 CUDA kernel `fused_gdn_decode_post_conv_mtp`，它要求 bf16、$$d_k = d_v = 128$$、非交错的 [GQA](# "tip: Grouped-Query Attention 的分组方式：几个 value head 共用一组 key head。交错与否指投影输出里各组 q、k、v 的排列顺序。") 布局、计算能力 8.0 以上等（`_fused_gdn_decode_unsupported_reason`，`qwen_gdn_linear_attn.py:1059`），不满足时退回 Triton 的 `fused_sigmoid_gating_delta_rule_update`；显式设了 `cuda` 而不满足则报错（`qwen_gdn_linear_attn.py:931–944`）。Qwen3-Next 构造 GDN 层时传的是 `gqa_interleaved_layout=True`，所以走 Triton。纯 decode、不带草稿 token 的 batch 走 packed decode，可以用 `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0` 关掉，改走 `fused_sigmoid_gating_delta_rule_update`。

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

## 六、接进 vLLM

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

builder 的 `build` 每步每组跑一次。`BaseMambaAttentionMetadata`（`mamba_attn.py:37`）里的主要字段：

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


# 4 个请求，已按「decode 在前、prefill 在后」排好（reorder_batch_threshold = 1）
names = ["R0", "R1", "R2", "R3"]
query_lens = torch.tensor([1, 1, 7, 3])          # 本步各算几个 token
seq_lens = torch.tensor([10, 7, 13, 3])          # 算完本步后各有几个 token
block_table = torch.tensor([[5], [2], [7], [3]]) # 不开 prefix caching：每请求 1 列 = 状态槽位
chunk_size = 4

num_decodes = int((query_lens == 1).sum())
query_start_loc = torch.cat([torch.zeros(1, dtype=torch.long), query_lens.cumsum(0)])
num_decode_tokens = int(query_start_loc[num_decodes])
state_d, state_p = torch.split(block_table, [num_decodes, len(names) - num_decodes])
query_start_loc_p = query_start_loc[num_decodes:] - num_decode_tokens
num_computed = (seq_lens - query_lens)[num_decodes:]
has_initial_states_p = num_computed > 0

print("query_start_loc       ", query_start_loc.tolist())
print("num_decodes / tokens  ", num_decodes, num_decode_tokens)
print("state_indices_tensor_d", state_d.tolist())
print("state_indices_tensor_p", state_p[:, 0].tolist())
print("query_start_loc_p     ", query_start_loc_p.tolist())
print("has_initial_states_p  ", has_initial_states_p.tolist())
cu, seq_idx, last = compute_chunk_metadata(chunk_size, num_computed.tolist(),
                                           query_start_loc_p.tolist())
print("cu_chunk_seqlen_p     ", cu)
print("seq_idx_p             ", seq_idx)
print("last_chunk_indices_p  ", last)
```

例子是一个 4 个请求的 batch：R0、R1 在 decode（各 1 个 token），R2 在做 chunked prefill 的第二段（之前已算 6 个，本步 7 个），R3 是新请求（本步 3 个）。不开 prefix caching，四个请求的块表各一列：5、2、7、3。Mamba2 的 `chunk_size` 取 4 方便手算。

```text title="PyTorch 2.2.2 CPU 上的输出"
query_start_loc        [0, 1, 2, 9, 12]
num_decodes / tokens   2 2
state_indices_tensor_d [[5], [2]]
state_indices_tensor_p [7, 3]
query_start_loc_p      [0, 7, 10]
has_initial_states_p   [True, False]
cu_chunk_seqlen_p      [0, 2, 6, 7, 10]
seq_idx_p              [0, 0, 0, 1]
last_chunk_indices_p   [2, 3]
```

**说明**：

- 块表就是状态槽位：不开 prefix caching 时，`mamba_get_block_table_tensor`（`backends/utils.py:1320`）把块表原样当成 `state_indices` 返回；
- R2 已经算了 6 个 token，它的块边界落在绝对位置 8、12 上，所以本步的 7 个 token 先[补满上一个块](#cm-fill)（2 个），再切成 4 + 1，对应 `cu_chunk_seqlen_p` 的 [0, 2)、[2, 6)、[6, 7)；R3 从 0 开始，3 个 token 一块；
- `has_initial_states_p` 告诉卷积和 SSD 的 kernel：R2 要从槽位 7 读初始状态，R3 从全 0 开始；
- `prepare_chunk_indices` 一类要把 GPU 张量拷回 CPU 的计算都放在 `build` 里，用 builder 手里的 CPU 副本（`query_start_loc_cpu`）做，不在 `forward` 里同步（`mamba_attn.py:358–383`、`gdn_attn.py:383–423`）。这和 attention 后端「看数据才能定的事放进 `build`」是同一条规矩。

GDN 的元数据（`GDNAttentionMetadata`，`gdn_attn.py:150`）字段名不同，内容相同，另外多了投机解码用的 `spec_*` 一组和 FLA 的 `chunk_indices`、`chunk_offsets`。

### 4. 状态和 KV cache 共用一个块池

**一个请求占几块。** 层用 `MambaSpec`（`vllm/v1/kv_cache_interface.py:550`）上报需求：每份状态的形状和类型，页大小是各份字节数之和（每份按 `state_alignment` 对齐）。分配由 `MambaManager`（`vllm/v1/core/single_type_kv_cache_manager.py:1852`）管：

| 配置 | `mamba_block_size` | 一个请求同时占几块 | 依据 |
|---|---|---|---|
| 不开 prefix caching | `max_model_len` | $$1 + K$$ | `models/config.py:1343`、`single_type_kv_cache_manager.py:1896` |
| 开 prefix caching | 等于 attention 的 `block_size` | 最多 $$2 + K + 1$$（多出的 1 块给 prefill 检查点，层能导出检查点时才有） | `models/config.py:1341`、`single_type_kv_cache_manager.py:1892–1895` |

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

**分组。** 36 层 GDN、12 层 attention，按「每组层数相同」切成 4 组：attention 1 组、GDN 3 组，各 12 层（`_get_kv_cache_groups_uniform_page_size`，`vllm/v1/core/kv_cache_planning.py:280`）。显存是一整块，4 个组从第 0 字节起重叠着看它（`get_kv_cache_config_from_groups`，`kv_cache_planning.py:513`）；一个块号同一时刻只归一个组，所以重叠是安全的。第四章第 8 节的图画的就是这个。

三个 GDN 组的元数据只差块表，GDN 的 builder 声明了 `supports_update_block_table`：第一组 `build`，后两组只调 `update_block_table` 换掉 `state_indices`（`gdn_attn.py:273–279`）。

### 5. prefix caching：按块边界留状态快照

attention 的 KV cache 是追加写的，第 1000 个 token 的 K、V 一直留在原处，另一个请求共享前 1000 个 token 时直接引用那几块。递推状态是覆盖写的，第 1000 步的状态在第 1001 步就没了。要让别的请求从第 1000 个 token 接着算，**只能在当时另存一份**。v0.35.0 的做法：

1. **块大小对齐**：开 prefix caching 时 `mamba_block_size` 等于 attention 的 `block_size`（Qwen3-Next 上是 576），约定「第 p 块里存的是恰好算完 $$(p+1) \times 576$$ 个 token 时的状态」（`scheduler.py` 的 `_mamba_block_aligned_split` 注释）；
2. **块表按位置索引**：一个请求的块表一行有 $$\lceil \text{max\_model\_len} / 576 \rceil$$ 项，和 attention 一样按位置排；但同时只有 $$2 + K$$ 块是活的，更早的位置换成空块（`MambaManager.max_num_blocks_per_req` 的注释，`single_type_kv_cache_manager.py:1911–1917`）。`mamba_get_block_table_tensor` 从 `(seq_len − 1) // block_size` 那一列起取 $$1 + K$$ 块当 `state_indices`；
3. **跨块边界时先拷贝**：decode 走到新的一块时，model runner 在前向之前把上一块里的状态拷进新块（`precopy_mamba_align_fused_kernel`，`vllm/v1/worker/mamba_utils.py:563`），kernel 照常从新块读、往新块写；旧块里留下的就是块边界时刻的快照，算 hash 后可以被别的请求命中；
4. **prefill 切在块边界上**：调度器把 prefill 的每一段裁到块边界结束（`_mamba_block_aligned_split`，`scheduler.py:586`），因为状态只在一段结束时写出。层能在一次 prefill 内部导出中间状态时（`get_cache_checkpoint_alignment` 不返回 `None`），最后一段可以不切，由 kernel 在块边界处另写一份检查点：GDN 的 FLA 路径对齐到 64 个 token（`checkpoint_offsets` 参数，`chunk.py:187–192`），Mamba2 任意位置都行（builder 把一个块边界放在检查点上）；
5. **命中时从右往左找最近的快照**：`MambaManager.find_longest_cache_hit`（`single_type_kv_cache_manager.py:1994`）只要命中位置那一块的状态，更早的块用空块占位。

prefix caching 对混合的生成模型默认打开（`ModelConfig.is_prefix_caching_supported`，`vllm/config/model.py:2541`），对纯 Mamba 一类没有 attention 层的模型默认关闭。

### 6. 投机解码：每个草稿 token 一个状态槽位

投机解码一步验证 $$1 + K$$ 个 token，可能只接受其中前几个。attention 只要把没接受的 token 的 K、V 当作不存在；递推状态却已经一路更新到了第 $$1 + K$$ 个。v0.35.0 的做法是**每个 token 的状态都留一份**：

- 每个请求多分 $$K$$ 块（`num_speculative_blocks = num_speculative_tokens`，`abstract.py:111–117`），`state_indices_tensor_d` 是 `[num_decodes, 1 + K]`；
- 单步 kernel 处理第 $$i$$ 个 token 后，把状态写进第 $$i$$ 列的槽位（`fused_recurrent.py:152–162` 的 `INPLACE_FINAL_STATE` 分支）；
- 下一步从第 `num_accepted_tokens − 1` 列读初始状态（`fused_recurrent.py:106–107`）。接受了几个，就从那一份接着走；
- conv_state 多留 $$K$$ 个输入（形状里的 `w − 1 + K`），回退时按接受数错开读。

开 prefix caching 时，验证后的状态位置可能不在块边界上，model runner 在步后再拷一次，把运行中的状态放回块对齐的位置（`postprocess_mamba_fused_kernel`，`mamba_utils.py:365`）。

`--use-replayssm` 打开时，Mamba2 不再给每个草稿 token 留一块（`get_mamba_num_speculative_blocks` 返回 0），改为从一个检查点加最近几步的输入重算验证窗口。

### 7. CUDA Graph：只有纯 decode 能整图重放

| builder | `_cudagraph_support` | 依据 |
|---|---|---|
| `BaseMambaAttentionMetadataBuilder`（Mamba2、短卷积） | `UNIFORM_BATCH` | `mamba_attn.py:98` |
| `GDNAttentionMetadataBuilder` | `UNIFORM_BATCH` | `gdn_attn.py:206` |
| `LinearAttentionMetadataBuilder` | `UNIFORM_SINGLE_TOKEN_DECODE` | `linear_attn.py:60` |
| `BailingLinearAttentionMetadataBuilder` | `UNIFORM_BATCH` | `linear_attn.py:131–136` |

表：这类后端声明的 CUDA Graph 支持程度（v0.35.0）

级别的含义见[《attention 后端与 KV cache》的「CUDA Graph 对后端的约束」](/attention-backends-and-kv-cache-operators.html#8-cuda-graph-对后端的约束)：model runner 取所有组里最低的一级，所以混合模型里只要有一个 GDN 层，整图重放就只能用在每个请求 token 数相同的 batch 上，实际就是纯 decode（含草稿 token）的 batch。`build_for_cudagraph_capture` 里直接断言了这一点：「Mamba only supports decode-only full CUDAGraph capture」（`mamba_attn.py:247–253`）。

三条约束在这类后端上的落法：

- **地址不变**：`state_indices_tensor_d`、`num_accepted_tokens` 都是 builder 在 `__init__` 里按最大 batch 预分配的缓冲区（`mamba_attn.py:142–155`），每步拷进去；
- **补齐的行不影响结果**：补出来的请求的槽位号填 `NULL_BLOCK_ID`（`mamba_attn.py:656`），kernel 见到 0 号直接返回，不会改写任何真实请求的状态；
- **分段图里在图外执行**：混合 batch 用分段图，`vllm::mamba_mixer2`、`vllm::qwen_gdn_attention_core` 等算子在断点列表里（`compilation.py:971–986`），每步由 Python 真的调用，prefill 的分块 kernel 可以按本步的长度自由启动。

### 8. 加一种新的这类层要实现什么

1. **层类**：继承 `MambaBase`（需要被树外插件替换的，再加 `PluggableLayer` 并 `@PluggableLayer.register(…)`），实现 `get_state_shape`、`get_state_dtype`、`mamba_type`；能在 prefill 内导出中间状态的，实现 `get_cache_checkpoint_alignment`；
2. **构造函数**：登记 `static_forward_context[prefix]`；按平台和开关选好 prefill、decode 用的 kernel；
3. **forward**：包一个 `direct_register_custom_op` 注册的算子，算子里从 forward context 取自己的元数据和 `self.kv_cache`，按 decode、prefill 两段调 kernel，prefill 的末状态写回 `state_indices_tensor_p` 指的槽位；新算子名加进 `CompilationConfig._attention_ops`；
4. **后端**：能复用现有的就复用（新层算的是 Mamba2 式的递推，用 `MAMBA2`；GDN 式的用 `GDN_ATTN`）。要新的：写 `AttentionBackend` 子类（`get_name`、`get_builder_cls`、`is_ssm` 返回 `True`）和 builder（多半继承 `BaseMambaAttentionMetadataBuilder`，在 `build` 里补自己要的字段），用 `register_backend(MambaAttentionBackendEnum.CUSTOM, "<类路径>", is_mamba=True)` 登记（`registry.py:360`），层的 `mamba_type` 返回 `CUSTOM`；
5. **模型类**：实现 `IsHybrid` 的三个类方法；状态拷贝函数用 `MambaStateCopyFuncCalculator` 里现成的（`get_conv_copy_spec` 按接受数错开、`get_temporal_copy_spec` 取对应列，`mamba_utils.py:357–418`）；
6. **测试**：第七章。

## 七、测试与验收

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
| `tests/models/language/generation/test_hybrid.py` | 整模型：和 Hugging Face 比 logprobs；batch 大小、chunked prefill、CUDA Graph 补齐、prefix caching 开关前后输出一致 |

表：v0.35.0 里线性注意力与 SSM 的测试文件

`test_hybrid.py` 里的 `test_same_mamba_output_apc_on_vs_off` 一类测试直接对应第六章第 5 节：同一组 prompt，开和不开 prefix caching，输出必须相同。

### 3. 确认选中了哪个 kernel

启动日志里有三处可以对（下面是源码里的格式串）：

- `Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).`：GDN 的 prefill 选了谁，第一个 `%s` 是 `FlashInfer`、`CuteDSL`、`AITER FlyDSL`、`HIP`、`Triton/FLA` 之一（`qwen_gdn_linear_attn.py:397–410`；CPU 上另有一行，XPU 上不打）；
- `Using %s Mamba SSU backend.`：Mamba2 的单步 kernel，`%s` 是 `triton`、`flashinfer` 或 `cpu`（`ssu_dispatch.py:519`）；
- `Setting attention block size to %d tokens to ensure that attention page size is >= mamba page size.` 和 `Padding mamba page size by %.2f%% …`：混合模型的页对齐（`platforms/interface.py:1206–1238`）。按第六章第 4 节的公式，Qwen3-Next 在默认配置下这两个数应是 576 和 7.46。

## 八、本文小结

- 线性注意力、Gated DeltaNet、Mamba2 都是「带衰减的线性注意力」：每个 head 一个定长状态矩阵，每 token 先衰减、再写入、再读出。GDN 写入前先减去旧值，Mamba2 的 $$C$$、$$B$$、$$\Delta x$$ 就是 q、k、v。递推前还有一个宽度 4 的短卷积，要留最近 3 个输入；
- 同一个式子有递推、矩阵、按块三种算法，结果相同。prefill 用按块：块内矩阵乘，块间只串行传一个状态（GDN 块长 64）；decode 用单步：读槽位、更新、写回；
- vLLM v0.35.0 的 GDN kernel 拷自 flash-linear-attention（Triton，分块六步），Mamba2 的拷自 state-spaces/mamba（Triton，SSD 五步），另有 FlashInfer、CuTe DSL、AITER、SYCL、CPU 几套；不依赖 pip 上的 `fla`、`mamba_ssm`；
- 后端由层类型一对一定下（`MambaAttentionBackendEnum` 4 个成员），kernel 在层的构造函数里按平台和 `--gdn-prefill-backend`、`--mamba-backend`、`--mamba-prefill-backend` 选，有 Triton 兜底；
- 后端只有声明类和 builder 两个类，计算写在层里；状态从 KV cache 池里分页，不开 prefix caching 时每个请求一块、原地改写。混合模型为了让页一样大，把 attention 的 `block_size` 调大（Qwen3-Next 上 576），再把状态页补齐；
- 覆盖式的状态回不去，所以 prefix caching 在块边界存快照、prefill 切在块边界上，投机解码给每个草稿 token 留一个槽位；CUDA Graph 只在纯 decode 的 batch 上整图重放。

**落地顺序**：

1. 写逐 token 递推的参考实现，再写按块实现，两者在 fp64 下对到舍入误差；
2. 写 decode 一步：按槽位读写，补齐行指向 0 号槽位时跳过；
3. 层类继承 `MambaBase`，给出状态形状和类型，选 `mamba_type`，把计算包成注册过的算子并加进断点列表；
4. 模型类实现 `IsHybrid`；
5. 测单步（输出和状态）、分块（对参考、切段对不切段）、prefill 接 decode、整模型开关 prefix caching 输出一致。

**配套代码**：`ai-learning-labs/operator-development/linear-attention-ssm/` 下有 5 个脚本：`linear_attn_hand.py`（第二章的手算例子）、`gated_delta_rule.py`（递推、按块、decode 一步与 Mamba2 映射）、`conv_state.py`、`state_bytes.py`、`mamba_metadata.py`。都在 CPU 上跑，`state_bytes.py` 只用标准库，其余只依赖 PyTorch；真正的 kernel 要 NVIDIA 或 AMD 的 GPU，脚本只复现它们算的式子和 vLLM 的元数据，不复现性能。

## 九、自测

1. Qwen3-Next 一个 GDN 层一个请求的 ssm_state 是什么形状，bf16 下占多少字节？上下文从 4K 涨到 32K，它变不变？
   <details markdown="1"><summary>答案</summary>

   `[32, 128, 128]`（value head 数，$$d_v$$，$$d_k$$），$$32 \times 128 \times 128 \times 2 = 1{,}048{,}576$$ 字节，即 1 MiB。不变：它和上下文长度无关，随上下文增长的只有 attention 层的 KV。

   </details>

2. 第二章第 5 节的例子里，若 $$\gamma$$ 改成 1（不衰减），$$o_3$$ 是多少？
   <details markdown="1"><summary>答案</summary>

   $$S_3 = k_1v_1^\top + k_2v_2^\top + k_3v_3^\top$$ = [[1, 2], [0, 0]] + [[0, 0], [3, 0]] + [[2, 2], [2, 2]] = [[3, 4], [5, 2]]，$$q_3 = (0, 1)$$ 取第 2 行，$$o_3 = (5, 2)$$。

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

[^q0]: 相同的是三样一起交：一种状态布局（从 KV cache 池里分页）、每步由 builder 建的元数据（哪些请求 decode、哪些 prefill、各自的状态槽位）、按这两样读写的 kernel，换实现要一起换。差别有四点：状态定长，不随序列增长，不开 prefix caching 时每个请求只占 1 块；每步原地改写，不是追加；后端只有声明类和 builder，计算写在层里，层类型一对一决定后端，不走优先级表；prefill 和 decode 是两套 kernel。详见[第六章](#六接进-vllm)。
[^q1]: 三种算法（逐 token 递推、一次性矩阵、按块）结果相同，成本不同。prefill 一次几千个 token，逐 token 要串行几千步且用不上矩阵乘单元，所以用按块：块内是矩阵乘，块间只串行传一个状态，GDN 块长 64 时 4096 个 token 串行 64 步。decode 每个请求只有 1 个 token，按块没有意义，单步 kernel 一次做完「读槽位、更新、写回」。两套 kernel 读写同一个槽位，所以能接力。详见[第二章第 6 节](#6-按块块内矩阵块间传状态)和[第四章](#四现有实现各是怎么做的)。
[^q2]: 只能提前另存。prefix caching：`mamba_block_size` 对齐到 attention 的 `block_size`，块 p 存算完 $$(p+1) \times$$ `block_size` 个 token 时的状态，decode 跨块时先把状态拷进新块、旧块留作快照，prefill 切在块边界（或由 kernel 在块边界导出检查点），命中时取最近的一份快照。投机解码：每个草稿 token 多分一块，单步 kernel 把每个 token 后的状态写进各自的槽位，下一步按接受数选一份读；conv_state 多留 K 个输入。详见[第六章第 5 节](#5-prefix-caching按块边界留状态快照)和[第六章第 6 节](#6-投机解码每个草稿-token-一个状态槽位)。
