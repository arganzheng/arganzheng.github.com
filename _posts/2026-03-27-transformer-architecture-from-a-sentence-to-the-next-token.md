---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（01）：Transformer 长什么样——从一句话到下一个 token"
subtitle: "From the Original Transformer to the GPT-2 Decoder-only Stack"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
date: 2026-03-27
updated: 2026-12-17
---

> **本篇在系列中的位置。** 《Transformer 原理与实现》系列的第一篇。先看本系列要拆解的 GPT-2 small 总览，再回到 2017 年的 encoder-decoder Transformer，比较三条路线，最后逐个打开 GPT-2 的部件；[《一个 token 的旅程》](/transformer-token-journey-training-and-inference.html)让一个 token 在这张图上动起来，[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)再把它写成代码。完整地图见[总纲](/transformer-and-llm-structure-implementation-and-evolution.html)。

先从一张 GPT-2 small 的 decoder-only 结构图开始，再回到 2017 年的《Attention Is All You Need》，看 encoder-decoder 如何为翻译而设计、后来又分出哪三条路线。随后逐个打开模型部件，说明它们做什么、为什么在那里。

本文讲**静态结构**：把每个方框打开，说清它是什么、为什么在那里、里面的数怎么算。全篇用一个 4 维、3 个 token 的玩具例子把每一步**手算出来**，再用 GPT-2 small 的真实数字对照。读完这一篇，你应该能对着模型的 `config.json` 画出结构图；[《一个 token 的旅程》](/transformer-token-journey-training-and-inference.html)再讲一个 token 怎么在训练和推理时**流过**这些方框（动态线），[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)把这两篇画的图变成代码。

本篇要回答的核心问题是：

> **GPT-2 的 decoder-only 结构里，一个 token 的编号到词表上的概率分布要经过哪些运算？它与原始 Transformer 的 encoder-decoder 又有什么不同？[^q0]**

## 一、总览：从一句话到下一个 token

本系列要拆解的是 decoder-only 结构，以 GPT-2 small 为蓝本。第二、三章回到 2017 年的论文，解释这条路线从哪里来；第四章起再逐个打开它的部件。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先回到 2017 年的论文看 decoder-only 从哪里来，再按数据流过的顺序打开六种部件，最后叠成 GPT-2 small 并数出参数
flowchart TB
    subgraph ORI["这条路线从哪里来（第二、三章）"]
        direction TB
        C2["<b>原始 Transformer（第二章）</b><br/>• 为机器翻译设计的 encoder-decoder<br/>• cross-attention 去哪了"]
        C3["<b>三条路线（第三章）</b><br/>• encoder-only、decoder-only、encoder-decoder<br/>• decoder-only 为什么成为主流"]
        C2 -->|"后来拆成三种用法"| C3
    end
    subgraph PART["六种部件，按数据流过的顺序（第四至九章）"]
        direction TB
        C4["<b>token embedding（第四章）</b><br/>• 查表：编号 → 向量<br/>• 等价于 one-hot 乘矩阵"]
        C5["<b>位置 embedding（第五章）</b><br/>• attention 不知道顺序<br/>• 查位置表与 RoPE"]
        C6["<b>attention 子层（第六章）</b><br/>• Q、K、V 与 d = 4 的六步手算<br/>• 除以 √d、causal mask、多头"]
        C7["<b>FFN 子层（第七章）</b><br/>• 逐 token 的非线性变换<br/>• 占一层参数的三分之二"]
        C8["<b>残差连接与 LayerNorm（第八章）</b><br/>• 残差流：attention 跨列读，FFN 只读本列<br/>• pre-norm 与 post-norm"]
        C9["<b>lm_head（第九章）</b><br/>• 最后一次 LayerNorm 与投影到词表<br/>• 训练用全部行，推理只取最后一行<br/>• 与 embedding 表共享权重"]
        C4 -->|"查表丢了「第几个」"| C5
        C5 -->|"带上位置的向量互相看"| C6
        C6 -->|"看完之后每个 token 各自变换"| C7
        C7 -->|"两个子层怎样叠几十层"| C8
        C8 -->|"最后的向量变成词表上的分数"| C9
    end
    C10["<b>把它们叠起来（第十章）</b><br/>• 一个 block 的数据流<br/>• GPT-2 small 的 1.24 亿参数"]
    C3 -->|"以 GPT-2 small 为蓝本打开部件"| C4
    C9 -->|"部件拼成整台机器"| C10
    classDef ori fill:#fdecea,stroke:#c62828;
    classDef part fill:#e3f2fd,stroke:#1565c0;
    classDef all fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 ori;
    class C4,C5,C6,C7,C8,C9 part;
    class C10 all;
```

**说明**：

- **原始 Transformer**：2017 年的论文为机器翻译设计了 encoder-decoder，decoder 用 cross-attention 读 encoder 的输出（[第二章](#二从论文出发为机器翻译设计的-encoder-decoder)）。
- **三条路线**：后来的模型只留 encoder、只留 decoder 或两者都留；本系列以 decoder-only 的 GPT-2 为蓝本（[第三章](#三三条路线encoder-onlydecoder-only-与-encoder-decoder)）。
- **token embedding**：按编号取 embedding 表的一行，得到一个 768 维向量（[第四章](#四token-embedding把编号变成向量)）。
- **位置 embedding**：attention 对顺序不敏感，要另外告诉模型每个 token 在第几位（[第五章](#五位置-embedding告诉模型这是第几个-token)）。
- **attention 子层**：唯一让 token 之间交流的地方，用 $$d = 4$$、$$T = 3$$ 的例子手算每一步（[第六章](#六attention-子层让-token-互相看)）。
- **FFN 子层**：每个 token 各自过的两层小网络，提供非线性（[第七章](#七ffn-子层让每个-token-自己想一想)）。
- **残差连接与 LayerNorm**：让几十层能训得动，GPT-2 起用 pre-norm（[第八章](#八残差连接与-layernorm让几十层能训)）。
- **lm_head**：把最后的向量投影成 50257 个词上的分数，与 token embedding 共用一张表（[第九章](#九lm_head把向量变成词表上的分数)）。
- **把它们叠起来**：一个 block 的完整数据流，再逐项数出 GPT-2 small 的参数（[第十章](#十把它们叠起来)）。

一个语言模型做的事只有一件——**给定前面的 token，输出下一个 token 是词表里每一个词的概率**（[《算法工程师的数学（04）：概率入门——语言模型是一个条件分布》](/probability-basics-language-model-as-conditional-distribution.html)讲过它为什么是一个条件分布）。输入是一串整数（token 编号），输出是一张长度为词表大小 $$V$$ 的概率表。Transformer 就是从这串整数到那张概率表之间的那台机器，下图是它的全貌：

![decoder-only Transformer 的整体结构（GPT-2 small 的数字）。左：数据自下而上流动——token 编号查 embedding 表得到 768 维向量、加位置 embedding、经过 12 个相同的 block、最后一次 LayerNorm、lm_head 投影到 50257 个词的分数、softmax 得到概率；一个 block 展开为 LayerNorm → 多头 causal self-attention → 残差相加 → LayerNorm → FFN → 残差相加。右：attention 子层的内部——输入 x 是左图 LayerNorm 的输出，同一个 x 乘 \\(W_Q\\)、\\(W_K\\)、\\(W_V\\) 得到 \\(Q\\)、\\(K\\)、\\(V\\)，\\(QK^\top/\sqrt{64}\\) 打分、加 causal mask、softmax 成权重、用权重对 \\(V\\) 加权求和，12 个头拼接后乘 \\(W_O\\)](/img/in-post/transformer-01-decoder-only-stack.svg)

图分左右两半，都自下而上读：左半是整台机器，淡蓝底的框把**一个 block** 展开；右半把 block 里的 attention 子层放大。按数据流过的顺序，图里的节点依次是：

- **token 编号**：输入，$$T$$ 个整数，由分词器切出来；它是数据，不是模型的参数。
- **token embedding**：一张 50257 × 768 的参数表（代码里叫 `wte`，word token embedding），按编号取一行，每个 token 得到一个 768 维向量（第四章）。
- **位置 embedding**：一张 1024 × 768 的参数表（代码里叫 `wpe`，word position embedding），按"第几个 token"取一行，逐元素加到 token 向量上（第五章）。
- **残差流**：两次查表相加得到的 $$[T, 768]$$ 向量组，从 embedding 一直通到 lm_head 的主干。它不是参数，是每次前向现算出来的中间结果；图里的虚线是子层把输出加回主干的那条残差（第八章）。
- **block × 12**：12 个结构完全相同、参数各自一份的 block 串起来。每个 block 有两个子层：attention 子层和 FFN 子层。一个子层在图里占三样东西——一个 LayerNorm 框、一个变换框、一个「+」（残差连接：把子层的输出加回它的输入），按下面三步走（第十章）：
  1. 从残差流读出 $$x$$，做一次 LayerNorm。
  2. 做这个子层自己的变换：attention 子层是多头 causal self-attention，FFN 子层是 FFN。两个子层只有这一步不同。
  3. 把第 2 步的结果加回第 1 步读出的 $$x$$（没有做过 LayerNorm 的那一份），图里的虚线画的就是这条路。

  写成式子，两个子层分别是 $$x \leftarrow x + \text{Attention}(\text{LN}(x))$$ 和 $$x \leftarrow x + \text{FFN}(\text{LN}(x))$$。
- **attention 子层**（右半放大）：整张图里唯一让 token 之间交流的地方。右图最下面的「输入 x」就是左图 LayerNorm 框的输出。同一个 $$x$$ 分别乘三个矩阵得到 Q、K、V，Q 与 K 打分、加 causal mask 只保留左边、softmax 成权重，再用权重对 V 做加权求和：每个 token 的 V 先乘上自己的权重，再全部相加（写成矩阵就是权重表乘 V，图里的「权重 × V」）；12 个头各自在 64 维上算完再拼成 768 维，最后乘 $$W_O$$。这一子层的全部参数就是四个 768 × 768 的矩阵（第六章）。
- **FFN 子层**：每个 token 各自过一遍"768 → 3072 → GELU → 768"，参数是两个矩阵，占一个 block 的三分之二（第七章）。
- **LayerNorm**：每个子层读主干之前做一次，每个 block 两个；12 个 block 之后还有最后一次（`ln_f`）。每个 LayerNorm 只有缩放与偏移两个 768 维向量（第八章、第九章）。
- **lm_head 与 softmax**：lm_head（language model head，语言模型头）把 $$[T, 768]$$ 乘成词表上的 50257 个分数，与 token embedding 共用同一张表；softmax 没有参数，把分数变成概率（第九章）。$$[T, 50257]$$ 有 $$T$$ 行，第 $$i$$ 行是模型读完前 $$i + 1$$ 个 token 之后给下一个 token 打的分：训练时 $$T$$ 行都用，推理时只取最后一行去选下一个 token（[第九章第 2 节](#2-每一行分数预测的是哪个-token)）。

图里每个方框的输入和输出都是"若干个 768 维向量"——一个 token 一个向量，从头到尾形状不变（$$[T, d]$$，$$T$$ 是 token 数，$$d$$ 是隐藏维度，GPT-2 small 的 $$d = 768$$；只有最后 lm_head 把它变成 $$[T, V]$$）。这是 Transformer 能"一层层叠"的前提，也是读结构图时最重要的一条线索：**任何一个方框，问它的输入输出形状是什么，就知道它在干什么。**

### 1. 六种部件

图里有六种不同的东西：

| 部件 | 做什么 | 有没有参数 | 参数存在哪（nanoGPT 的 `state_dict` 键） | 每次前向的输出 | 哪章展开 |
|---|---|---|---|---|---|
| token embedding | 整数编号 → 向量（查表） | 有：$$V \times d$$ 的表 | `transformer.wte.weight` | $$[T, d]$$ | [第四章](#四token-embedding把编号变成向量) |
| 位置 embedding | 告诉模型"这是第几个 token" | 有（GPT-2）/ 无（RoPE） | `transformer.wpe.weight` | $$[T, d]$$，加到 token 向量上 | [第五章](#五位置-embedding告诉模型这是第几个-token) |
| attention 子层 | 每个 token 看别的 token、把有用的信息加到自己身上 | 有：四个矩阵，GPT-2 里都是 $$d \times d$$ | `transformer.h.{i}.attn.c_attn`（$$W_Q, W_K, W_V$$ 拼成一个）<br/>`transformer.h.{i}.attn.c_proj`（$$W_O$$） | $$[T, d]$$，加回残差流 | [第六章](#六attention-子层让-token-互相看) |
| FFN 子层 | attention 只是对 $$V$$ 加权平均（线性）；FFN 逐 token「放大 → GELU → 压回」，给模型提供非线性，也是主要参数与知识的所在 | 有：两个矩阵，$$d \times 4d$$ 与 $$4d \times d$$ | `transformer.h.{i}.mlp.c_fc`<br/>`transformer.h.{i}.mlp.c_proj` | $$[T, d]$$，加回残差流 | [第七章](#七ffn-子层让每个-token-自己想一想) |
| 残差连接 + LayerNorm | 让几十层能训得动 | LayerNorm 有 $$2d$$ 个；残差没有 | `transformer.h.{i}.ln_1`、`transformer.h.{i}.ln_2`<br/>最后一次是 `transformer.ln_f` | $$[T, d]$$ | [第八章](#八残差连接与-layernorm让几十层能训) |
| lm_head | 向量 → 词表上的分数 | 有：$$d \times V$$，常与 embedding 表共用 | `lm_head.weight`（与 `transformer.wte.weight` 是同一个张量） | $$[T, V]$$ | [第九章](#九lm_head把向量变成词表上的分数) |

Table: decoder-only Transformer 的六种部件：做什么、参数存在哪、输出什么形状

「参数存在哪」一列是代码里的变量名，不是公式。nanoGPT 沿用 GPT-2 原始代码的命名，一个键从左到右是一层层的属性：`transformer.h.0.attn.c_attn.weight` 是「主干 → 第 0 个 block → attention 子层 → `c_attn` 这个线性层 → 它的权重矩阵」。原始代码只写了缩写，各段通行的读法如下：

| 名字 | 全称 | 指什么 |
|---|---|---|
| `transformer` | | nanoGPT 里装着 embedding 表、12 个 block 和 `ln_f` 的容器 |
| `wte` | word token embedding | token embedding 表 |
| `wpe` | word position embedding | 位置 embedding 表 |
| `h`、`h.{i}` | hidden layers | 12 个 block 组成的列表，`h.{i}` 是第 `i` 个 block |
| `attn` | attention | block 里的 attention 子层 |
| `mlp` | multi-layer perceptron，多层感知机 | block 里的 FFN 子层 |
| `ln_1`、`ln_2`、`ln_f` | layer norm 1、2、final | attention 子层之前、FFN 子层之前、12 个 block 之后的 LayerNorm |
| `c_attn` | `c_` 见表下说明；attn 是 attention | $$W_Q, W_K, W_V$$ 拼成的一个 768 × 2304 的线性层 |
| `c_fc` | fc 是 fully connected，全连接 | FFN 的第一个线性层，768 → 3072 |
| `c_proj` | proj 是 projection，投影 | 子层的最后一个线性层，把结果变回 768 维再加回残差流。attention 子层和 FFN 子层各有一个，靠前面的 `attn.`、`mlp.` 区分 |
| `lm_head` | language model head，语言模型头 | 把最后的向量变成词表上分数的那一层（[第九章](#九lm_head把向量变成词表上的分数)解释为什么叫 head） |
| `.weight`、`.bias` | | 一个线性层或 LayerNorm 的权重和偏置，各是一个张量 |

Table: nanoGPT 参数名里各段的全称与含义

`c_` 这个前缀来自 GPT-2 的原始 TensorFlow 代码：那份代码里的线性层是用一个叫 `conv1d` 的函数写的（卷积核宽度为 1 的一维卷积，计算上等于全连接层），层的名字都以 `c_` 开头。nanoGPT 用的是 `nn.Linear`，名字保留下来，是为了能直接加载 OpenAI 发布的 GPT-2 权重。

attention 子层在公式里是四个矩阵，在权重文件里是两个线性层：

| 公式里的矩阵 | 权重文件里的线性层 | 形状 | 怎么对应 |
|---|---|---|---|
| $$W_Q, W_K, W_V$$ | `attn.c_attn` | 768 × 2304 | 三个 768 × 768 的矩阵横着拼在一起<br/>$$x$$ 乘一次得到 2304 维<br/>结果按 768 维切成三段，依次是 Q、K、V |
| $$W_O$$ | `attn.c_proj` | 768 × 768 | 一个矩阵对一个线性层 |

Table: attention 子层的四个矩阵与权重文件里两个线性层的对应

拼成一个只是为了一次矩阵乘法算完，结果与三个矩阵各乘一次完全相同。

**说明**：

- **$$W_O$$ 做什么**：12 个头各算出一个 $$[T, 64]$$ 的结果，并排拼成 $$[T, 768]$$。拼完之后，第 1–64 维只来自头 0，第 65–128 维只来自头 1，各头的结果互不相干。乘 $$W_O$$ 之后，输出的每一维都是这 768 个数的加权和，12 个头的结果混到了一起，然后加回残差流。手算例子在[第六章第 6 节](#6-多头12-个头各看各的)。
- **为什么叫 proj**：proj 是 projection（投影），这里指「乘一个矩阵，把向量变到另一组坐标里」。[原论文](https://arxiv.org/abs/1706.03762)把 $$W_Q, W_K, W_V, W_O$$ 都叫 projection，$$W_O$$ 的 O 是 output。GPT-2 的代码只把每个子层的最后一个线性层叫 `c_proj`，它的输出直接加回残差流：attention 子层的 `c_proj` 是 768 → 768，FFN 子层的 `c_proj` 是 3072 → 768。
- **形状**：GPT-2 里四个矩阵都是 768 × 768。这不是必须的，别的模型有不是方阵的，见[第六章第 7 节](#7-这一子层的参数)。

表里有两类东西，存放的位置和存活的时间不同：

- **参数**：「参数存在哪」一列列出的张量，`{i}` 是 block 的序号 0–11，block 里的每个 `nn.Linear` 与 LayerNorm 下面各有 `.weight`、`.bias` 两个张量。模型建好时分配，训练时被更新，存盘时按这些键写进权重文件；模型有多大，说的就是它们。
- **每次前向的输出**（激活值）：最后一列的 $$[T, d]$$ 张量，每次前向按输入现算，输入换了就全部重算。推理时算完下一层就可以丢；训练时要留到反向传播结束，占多少内存见[《一个 token 的旅程》的「loss 与反向」一节](/transformer-token-journey-training-and-inference.html#5-loss-与反向loss--每个参数的-grad)。

六种部件里，attention 是**唯一让 token 之间交流**的地方，其他五种都是"每个 token 各自算"——两次查表、FFN、残差 + LayerNorm、lm_head 都只看自己这一行。可以把 Transformer 想成 $$T$$ 条平行的流水线，只在 attention 那一站互相传递信息。

这张表和《算法工程师的数学》的《向量、矩阵与形状》里「[七个权重矩阵](/vectors-matrices-shapes-and-flops.html#1-七个权重矩阵)」一节数的是同一台机器，只是切法不同。那一节只数**一层 block 里带参数的矩阵**：attention 四个（$$W_Q, W_K, W_V, W_O$$）加 MLP 三个（Llama 的 $$W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$$），按形状规则算出 Llama-3-8B 一层 218M 参数、81% 在 MLP。本文数的是**整台机器有几种不同的东西**，所以多出了三样不在那七个里的部件——两张 embedding 表、LayerNorm 的 $$2d$$ 个数、以及 lm_head。

| 本文的部件 | 对应「七个权重矩阵」里的哪几个 | GPT-2 small 里的实际矩阵（nanoGPT 命名） | 两个模型的差别 |
|---|---|---|---|
| token embedding | 不在七个里 | `wte`：50257 × 768 | 查表不是矩阵乘，那一节的 FLOPs 账里不算它 |
| 位置 embedding | 不在七个里 | `wpe`：1024 × 768 | Llama 用 RoPE，没有这张表 |
| attention 子层 | $$W_Q, W_K, W_V, W_O$$ 四个 | `c_attn`：768 × 2304（$$W_Q, W_K, W_V$$ 三个拼成一个）<br/>`c_proj`：768 × 768 | GPT-2 的 K、V 与 Q 同宽；Llama-3 用 GQA，$$W_K, W_V$$ 只有 4096 × 1024 |
| FFN 子层 | $$W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$$ 三个 | `c_fc`：768 × 3072<br/>`c_proj`：3072 × 768 | `c_fc` 对应 $$W_{\text{up}}$$（放大）<br/>`c_proj` 对应 $$W_{\text{down}}$$（压回）<br/>GELU 对应 SiLU，都是没有参数的激活函数<br/>$$W_{\text{gate}}$$ 在 GPT-2 里没有对应的矩阵 |
| 残差连接 + LayerNorm | 不在七个里 | `ln_1`、`ln_2` 各 768 + 768 个数 | 残差没有参数；LayerNorm 只有缩放与偏置两个向量，不是矩阵 |
| lm_head | 不在七个里 | 与 `wte` 共享 | Llama 不共享，单独一个 4096 × 128256 |

Table: 本文的六种部件与「七个权重矩阵」的对应——七个矩阵全落在 attention 与 FFN 两个子层里，其余四种部件在那张表之外

FFN 那一行的两种写法（公式、形状、参数量）在[第七章第 2 节](#2-gpt-2-与-llama-的两种写法)。

所以那一节的 $$QK^\top$$、$$\mathrm{softmax}(\cdot)V$$ 是数据之间的运算、没有参数，这里的残差与 LayerNorm 同理；两边的数字也能互相印证——第十章第 2 节数出 GPT-2 small 一层 7.09M 参数，几乎全在 `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj` 这四个线性层里，两个 LayerNorm 只占 3072 个；把形状换成 Llama-3-8B 的，就是那一节的 218M。

### 2. 本文的章节安排

第一章先立路线图；第二、三章回到论文，解释 GPT-2 这条路线的来历；第四至九章按上一节表里六种部件的顺序逐个展开。第十章再把它们叠成一个 block、数出整台 GPT-2 small 的参数。

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 从一句话到下一个 token |
| 二 | 原始 Transformer | 机器翻译任务<br/>encoder、decoder 与 cross-attention<br/>d2l 10.7 的术语对照 |
| 三 | 三条路线 | encoder-only、decoder-only、encoder-decoder<br/>结构、目标与典型用途<br/>decoder-only 为什么成为主流<br/>本系列为什么以 GPT-2 为蓝本 |
| 四 | token embedding | 查表：编号 → 向量<br/>查表等价于 one-hot 乘矩阵 |
| 五 | 位置 embedding | attention 不知道顺序（换序实验）<br/>两种给位置的方法：查位置表与 RoPE |
| 六 | attention 子层 | 为什么需要它：GPT-2 真实的 attention 图<br/>Q / K / V 三个投影<br/>d = 4 的六步手算<br/>写成循环：两次求和的下标<br/>为什么除 √d、为什么 mask<br/>多头：怎么切、两个头的手算、为什么各头看的不一样<br/>这一子层的四个参数矩阵 |
| 七 | FFN 子层 | 为什么 attention 之后还要它<br/>GELU 与 4d<br/>d = 2 的小 FFN：非线性起了什么作用<br/>GPT-2 与 Llama 的两种写法<br/>FFN 占一层参数的三分之二<br/>知识存在哪 |
| 八 | 残差连接与 LayerNorm | 深了为什么训不动<br/>残差流：attention 跨列读，FFN 只读本列<br/>LayerNorm 手算<br/>pre-norm 与 post-norm：LayerNorm 在加号的哪一边 |
| 九 | lm_head | 最后一次 LayerNorm 与 lm_head<br/>主干与 head 的叫法<br/>每一行分数预测的是哪个 token：训练用全部行，推理只取最后一行<br/>与 embedding 表共享权重：logit 是内积 |
| 十 | 把它们叠起来 | 一个 block 的数据流<br/>GPT-2 small 的 1.24 亿参数逐项数出来 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 八道题 |

Table: 本文的章节安排

## 二、从论文出发：为机器翻译设计的 encoder-decoder

[《Attention Is All You Need》](https://arxiv.org/html/1706.03762v4)提出 Transformer 时，研究对象是机器翻译这样的序列到序列任务：encoder 把源句子变成一串表示，decoder 逐步生成目标句子。论文的 base 配置由四个数决定：

| 配置项 | 含义 | 论文 base 的取值 | GPT-2 small 里对应的数 |
|---|---|---|---|
| $$N$$ | 层数：encoder、decoder 各堆几个 block | 6 | 12（`n_layer`） |
| $$d_{\text{model}}$$ | 每个 token 的向量长度，也就是残差流的宽度；本文其余地方写作 $$d$$ | 512 | 768（`n_embd`） |
| $$h$$ | attention 头数：一个 attention 子层里并排几个头，每个头的宽度是 $$d_{\text{model}} / h$$ | 8，每头 64 维 | 12，每头 64 维（`n_head`） |
| $$d_{\text{ff}}$$ | FFN 中间层的宽度（ff 是 feed-forward）：FFN 先把 $$d_{\text{model}}$$ 维放大到 $$d_{\text{ff}}$$ 维，再压回 $$d_{\text{model}}$$ 维 | 2048 = 4 × 512 | 3072 = 4 × 768 |

Table: 原论文 base 配置的四个数与 GPT-2 small 的对应

encoder 每层由**双向 self-attention + FFN**组成，不加 causal mask，源句子的每个位置都能利用整句上下文。decoder 每层依次做**因果 self-attention + cross-attention + FFN**：因果 mask 保证预测目标位置时看不到未来；cross-attention 的 query 来自 decoder，key/value 读取 encoder 的输出。

![原始 Transformer（encoder-decoder）与 GPT（decoder-only）的对照。左两列是 2017 年的结构：encoder 的 block 是双向 self-attention + FFN，各接 Add & Norm；decoder 的 block 多一个 cross-attention 子层，\\(Q\\) 来自 decoder、\\(K\\) 和 \\(V\\) 来自 encoder 的输出。右列是 GPT：去掉整个 encoder（红色虚线框），cross-attention 随之消失，只保留带 causal mask 的 decoder，LayerNorm 改到子层之前](/img/in-post/transformer-01-encoder-decoder-vs-decoder-only.svg)

图分三列，每列都自下而上：

- **左列 encoder** 读整句英文，每个 block 是"双向 self-attention → Add & Norm → FFN → Add & Norm"。双向的意思是 self-attention 不加 mask，每个词能看到整句——它只负责"读懂"，不负责生成。
- **中列 decoder** 逐词生成中文。它的 block 比 encoder 多一个子层：causal self-attention 之后先做一次 **cross-attention**——Q 来自 decoder 自己，K、V 来自 encoder 的输出（图中横过来的那条线），"翻译到这里该看原文的哪个词"；然后才是 FFN。
- **右列 GPT** 是第一章总览的那台机器，第四章起会逐个拆开。红色虚线框住的两样东西被整个去掉：encoder 没了，cross-attention 自然也没了。剩下的 decoder block 只有 causal self-attention 与 FFN 两个子层，而且 LayerNorm 从子层之后（Add & Norm）挪到了子层之前（pre-norm，第八章）。

对照本文讲的结构，有四处不同：

| | encoder | 原始 decoder | GPT 的 decoder-only |
|---|---|---|---|
| self-attention 的 mask | 无：每个词可以看整句（双向） | 有：只看左边 | 有：只看左边 |
| cross-attention 子层 | 无 | 有：query 是自己，key / value 是 encoder 的输出 | **无** |
| 位置编码 | 固定的正弦函数 | 同 | GPT-2 学习式表 / Llama RoPE |
| 归一化位置 | post-norm | post-norm | pre-norm |

Table: encoder、原始 decoder 与 GPT 式 decoder-only 的差别

### cross-attention 去哪了
{: #cross-attention-去哪了}

decoder 的 cross-attention 不是让 decoder 再读一遍自己的前缀：它从 encoder 输出中取信息，因此可以将“已译出的目标前缀”与“输入源句”同时用于下一个词的预测。GPT-2 没有独立的 encoder 和源序列，因此没有这一子层；要参考的内容直接拼在输入前面（prompt），由 causal self-attention 读取。

### d2l 10.7 的 encoder-decoder 对照

[《动手学深度学习》10.7](https://d2l.ai/chapter_attention-mechanisms-and-transformers/transformer.html)中的 encoder 对应图中左列的双向 self-attention 与 FFN；decoder 对应中列的因果 self-attention、读取 encoder 输出的 cross-attention 与 FFN。这里保留它作为术语对照；后文只在切换到 GPT-2 时说明这些结构如何取舍，不重复画第二张对照图。

## 三、三条路线：encoder-only、decoder-only 与 encoder-decoder

它们共享 Transformer block 这一基本构件，区别主要在可见范围、预训练目标，以及模型如何接收任务输入、产出结果。

| 路线 | 结构 | 训练目标 | 典型用途 | 代表模型的应用与效果 | 年份 |
|---|---|---|---|---|---|
| encoder-only（[BERT](https://arxiv.org/html/1810.04805)） | 双向 self-attention encoder | Masked Language Modeling（原论文还加入 Next Sentence Prediction） | 文本表示、分类、抽取式问答 | BERT-large 发布时在 11 项任务上取得最好成绩：GLUE 80.5、SQuAD v1.1 F1 93.2<br/>2019 年 10 月起用于 [Google 搜索的查询理解](https://blog.google/products/search/search-language-understanding-bert/)<br/>现在主要用来做文本向量、检索重排和分类 | 2018 |
| decoder-only（[GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) / [GPT-2](https://openai.com/index/better-language-models/)） | 带 causal mask 的 decoder，无 encoder 与 cross-attention | 从左到右的 next-token prediction | 续写、开放式生成，也可把理解任务写成提示后的生成 | GPT-2（15 亿参数）不做微调，在 8 个语言模型数据集中的 7 个上取得当时最好成绩<br/>之后的 GPT-3 / GPT-4、Llama、DeepSeek 等对话与代码模型都是这条路线 | 2018 / 2019 |
| encoder-decoder（[T5](https://arxiv.org/html/1910.10683) / [BART](https://arxiv.org/html/1910.13461)） | 双向 encoder + 带 cross-attention 的 causal decoder | T5 的 span corruption 与 text-to-text；BART 的文本去噪重建 | 翻译、摘要等条件生成 | 原始 Transformer：WMT 2014 英德翻译 28.4 BLEU、英法 41.8 BLEU<br/>BART：摘要等生成任务上最多提高 6 ROUGE<br/>机器翻译和语音识别（Whisper）至今常用这种结构 | 2017 / 2019 |

Table: 三类 Transformer 路线的结构、目标与代表模型的效果

这张表描述的是几类代表模型及其原论文目标，不意味着某条路线只能做表中的一种任务。效果一列的数字来自各模型论文的摘要，是发布当时的成绩。

### decoder-only 为什么成为主流

GPT-2 之后的 LLM 大多走 decoder-only 这条路线。常见的解释有三条：

1. **训练和使用是同一件事。** 预训练的目标是预测下一个 token，使用时也是一个 token 一个 token 往后生成。
2. **一个接口做所有任务。** 任务说明和材料都写进同一段 token 序列，续写、问答、工具调用都是接着往下写，不用为每种任务另接一层。
3. **只有一种 block。** 没有 encoder，也没有 cross-attention。

训练时所有位置并行计算，这一条不算 decoder-only 独有：encoder-decoder 训练目标序列时同样并行。

### 本系列为什么以 GPT-2 为蓝本

GPT-2 结构完整，又足够小：

- [公开的 GPT-2 权重与配置](https://huggingface.co/openai-community/gpt2/blob/main/config.json)可以用 Hugging Face 的实现对拍。
- [nanoGPT 的训练配方与代码](https://github.com/karpathy/nanoGPT)可以在单张 GPU 上跑通从数据到生成的全过程。

把 GPT-2 拆明白之后，[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)再看 Llama 换掉了哪些部件。

## 四、token embedding：把编号变成向量

### 1. 查表

模型看到的不是字，是 token 编号（[《算法工程师的数学（01）：向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html)；分词器怎么切在[《预训练（02）：分词与词表——BPE、词表大小与 token 效率》](/tokenizer-vocabulary-and-token-efficiency.html)）。GPT-2 的词表有 50257 个 token，"The cat sat on the" 被切成 `[464, 3797, 3332, 319, 262]`。送进模型的就是这 5 个整数（一个形状为 $$[T]$$ 的整数张量，这里 $$T = 5$$），不是向量。

从文字到向量要走两步，本章的「查表」只指第二步：

1. **文字 → 编号**，由分词器完成。它按 BPE 的合并规则把字符串切成 token，再给出每个 token 在词表里的编号。这一步在模型之外，没有可训练参数。
2. **编号 → 向量**，这才是查表。模型里有一张 $$50257 \times 768$$ 的表（`wte`，word token embedding），每个编号占一行。编号 464 就取第 464 行，得到一个 768 维向量。

![token embedding 的两步。左边是分词结果：The cat sat on the 被切成 5 个 token，编号 464、3797、3332、319、262。右边是 wte 表，形状 [50257, 768]，按行号排列；每个编号取出同行号的一行，共 5 行，按句子顺序排成 [5, 768] 的输出。行 464 是 The、行 465 是 his，行 3797 是 cat、行 3798 是 esc：编号相邻，意思无关](/img/in-post/transformer-01-token-embedding-lookup.svg)

两步各用一张表，行数相同，内容不同：

| 对比项 | 词表 | `wte` |
|---|---|---|
| 一行是什么 | 一个 token 的字符串，第 464 行是 `"The"` | 768 个浮点数，第 464 行是 `"The"` 的向量 |
| 存在哪 | 分词器的文件（GPT-2 是 `vocab.json`） | 模型的权重文件 |
| 怎么来的 | 训练分词器时由 BPE 合并得到，之后不变 | 训练模型时学出来 |
| 用在哪一步 | 第 1 步：字符串 → 编号 | 第 2 步：编号 → 向量 |

Table: 词表与 wte：行号对齐的两张表

两张表靠同一个行号对上：词表把 `"The"` 变成 464，`wte` 用 464 取出向量。

行号能对上，不是建表时安排的，是训练的结果：

1. **先有词表。** 分词器先训练好，词表有多少行（50257）随之定下。
2. **建模型时，`wte` 只知道行数。** 配置里写 `vocab_size = 50257`，模型据此分配一张 50257 行的表，里面是随机数。这时第 464 行与 `"The"` 没有任何关系。
3. **训练把两者绑在一起。** 训练文本全部用这个分词器切。每次出现 `"The"`，模型读到的编号都是 464，被取出、被梯度更新的都是第 464 行。训练结束，第 464 行就成了 `"The"` 的向量。

**说明**：

- 词表不需要知道 `wte`。`wte` 需要知道的只有词表的行数，每一行对应哪个 token 是训练时学的。
- 权重和分词器必须成对使用。Hugging Face 上的模型仓库把 `vocab.json` 和权重文件放在一起，就是这个原因。
- 拿别的分词器给这份权重用，程序不会报错（只要编号小于 50257 就能取到一行），但取到的是别的 token 的向量，输出没有意义。
- 往词表里加 token，`wte` 要同步加行。新行是随机数，要再训练才有用。

`wte` 里的 $$50257 \times 768$$ 个数都是可训练参数。训练结束时，意思相近的词（cat / dog / kitten）的**行向量**方向接近。这不是设计出来的，是训练"顺便"学出来的。

接近的是行里的 768 个数，不是行号。行号由分词器训练时的合并顺序决定，和意思无关。取 [GPT-2 公开权重](https://huggingface.co/openai-community/gpt2)里 `wte` 的几行，算它们与 `" cat"` 那一行的余弦相似度（方向越接近越大，最大为 1）：

| token | 编号 | 与 `" cat"`（3797）的编号差 | 与 `" cat"` 那一行的余弦相似度 |
|---|---:|---:|---:|
| `" cats"` | 11875 | 8078 | 0.69 |
| `" dog"` | 3290 | 507 | 0.55 |
| `" kitten"` | 42143 | 38346 | 0.50 |
| `" car"` | 1097 | 2700 | 0.38 |
| `"esc"` | 3798 | 1 | 0.20 |

Table: GPT-2 small 的 wte 里，几个 token 与 " cat" 的编号差和行向量余弦相似度

`"esc"` 的编号紧挨着 `" cat"`，相似度却是表里最低的；`" kitten"` 的编号隔了三万八千多，相似度是 0.50。

表里多数 token 的引号内以一个空格开头，这个空格是 token 的一部分。GPT-2 的分词器不把空格单独切出来，而是把词前面的空格并进这个词的 token。同一串字母带不带空格是两个 token，编号不同，在 `wte` 里也是两行：

| 字符串 | 切出的 token | 编号 |
|---|---|---|
| `"The cat"` | `"The"`、`" cat"` | 464、3797 |
| `"concatenate"` | `"con"`、`"cat"`、`"en"`、`"ate"` | 1102、9246、268、378 |

Table: 带空格的 " cat" 与不带空格的 "cat" 是两个 token

**说明**：

- 句子中间的词前面都有空格，所以 cat 这个词对应的是 `" cat"`（3797）。不带空格的 `"cat"`（9246）出现在词的中间，例如 concatenate。
- 句首的 `"The"` 前面没有空格，编号 464；句中的 `" the"` 是 262。"The cat sat on the" 的五个 token 依次是 `"The"`、`" cat"`、`" sat"`、`" on"`、`" the"`。
- `"esc"` 不带空格，是一个出现在词中间的片段，所以它和 `" cat"` 只是编号相邻。

### 2. 查表等价于 one-hot 乘矩阵

编号只当行号用，不参与数值运算：464 是 `"The"`，465 是 `" his"`，两个数只差 1，两个词没有关系。

「取第 $$i$$ 行」可以写成一次矩阵乘法，乘的矩阵就是 `wte` 这张表本身。用 5 个 token 的词表、3 维向量举例，取编号 2 的那一行：

$$
\underbrace{\begin{pmatrix} 0 & 0 & 1 & 0 & 0 \end{pmatrix}}_{\text{编号 2 的 one-hot}}
\underbrace{\begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \\ 10 & 11 & 12 \\ 13 & 14 & 15 \end{pmatrix}}_{\text{embedding 表}\ [5,\ 3]}
= \underbrace{\begin{pmatrix} 7 & 8 & 9 \end{pmatrix}}_{\text{表的第 2 行}}
$$

**说明**：

- one-hot 是一个长度等于词表大小的向量，只有编号对应的那一位是 1，其余是 0。
- 乘法里每一行都乘上 one-hot 的一位再相加。乘 0 的行消失，乘 1 的那一行原样留下，结果就是表的第 2 行（行号从 0 数起）。
- 换成 GPT-2：one-hot 是 50257 维、只有第 464 位是 1，矩阵是 $$[50257, 768]$$ 的 `wte`，结果是 `wte` 的第 464 行。

这个乘法是数学上的写法，结果与真实实现完全相同，但真实实现不这么算：

- 模型的输入始终是整数 464，不会先变成 50257 维的 one-hot 向量。
- 取向量是按行号直接读，PyTorch 里写作 `wte.weight[464]`（`nn.Embedding` 做的就是这件事），读出 768 个数。
- 真去乘的话，一个 token 要做 50257 × 768 ≈ 3860 万次乘法，其中只有 768 次乘的是 1，其余都乘 0。

所以 embedding 不算矩阵乘法的 FLOPs（[《现代 LLM 结构（02）：前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)算账时单列）。这个等价关系的用处是说明 embedding 表就是一个线性层的权重，[第九章](#九lm_head把向量变成词表上的分数)的 `lm_head` 把同一张表反过来用。

这里先说明输入端的查表；稀疏梯度、词向量如何学出相似度，以及表示如何随上下文变化，见《[深度学习基础（09）：Embedding 与表示学习——从查表到句向量](/embedding-and-representation-learning.html#embedding-table)》「one-hot 与 embedding 表」和「从静态词向量到上下文表示」。

## 五、位置 embedding：告诉模型这是第几个 token

### 1. attention 不知道顺序

**第六章的 attention 完全不知道 token 的顺序。** 它把输入当成一个集合，而不是一个序列。用[第六章第 3 节](#3-六步手算d--4t--3)的玩具模型做个实验。那个模型里每个 token 的向量只有 4 个数（$$d = 4$$，GPT-2 是 768）：t0 = (1, 0, 1, 0)、t1 = (0, 1, 0, 1)、t2 = (1, 1, 0, 0)。attention 给每个输入 token 算出一个同样是 4 个数的输出向量。把三个 token 的顺序从 t0、t1、t2 打乱成 t2、t0、t1，各算一遍：

| 位置 | 原顺序：这个位置的 token | 原顺序：这个位置的输出向量 | 打乱后：这个位置的 token | 打乱后：这个位置的输出向量 |
|---|---|---|---|---|
| 0 | t0 | (0.92, 0.43, 0.57, 0.08) | t2 | (0.73, 0.73, 0.27, 0.27) |
| 1 | t1 | (0.43, 0.92, 0.08, 0.57) | t0 | (0.92, 0.43, 0.57, 0.08) |
| 2 | t2 | (0.73, 0.73, 0.27, 0.27) | t1 | (0.43, 0.92, 0.08, 0.57) |

Table: 打乱输入顺序，attention 的输出只是跟着换了位置——三个向量一个数都没变

**说明**：

- 括号里的 4 个数是一个 token 的输出向量，长度等于 $$d = 4$$，和词表大小无关。
- t0 的输出在两种顺序下都是 (0.92, 0.43, 0.57, 0.08)，只是从位置 0 挪到了位置 1；t1、t2 同理。
- 实验去掉了 causal mask（第六章第 5 节）。mask 规定每个 token 只能看左边，本身就用到了顺序；要看 attention 的计算自己分不分先后，得先把它拿掉。

输出集合完全相同，只是跟着输入换了位置。也就是说，对 attention 来说，"猫 追 狗"和"狗 追 猫"是同一个输入。这显然不行——语言的意思依赖顺序。所以必须**另外**把位置信息喂进去，这就是"位置编码"这个部件存在的全部理由。

**从公式看，attention 为什么分不出顺序。** 第 $$i$$ 个 token 的输出向量 $$o_i$$ 是所有 token 的 value 的加权和（[第六章第 3 节](#3-六步手算d--4t--3)一步一步算过）：

$$
o_i = \sum_{j} a_{ij}\, v_j, \qquad a_{ij} = \frac{\exp(q_i \cdot k_j / \sqrt{d})}{\sum_{m} \exp(q_i \cdot k_m / \sqrt{d})}
$$

**说明**：

- $$q_i = x_i W_Q$$ 只由第 $$i$$ 个 token 自己的向量 $$x_i$$ 算出，$$k_j = x_j W_K$$、$$v_j = x_j W_V$$ 只由 $$x_j$$ 算出。式子里没有任何一项用到 $$i$$、$$j$$ 这两个编号本身。
- $$\sum_j$$ 是把各个 token 的贡献加起来。加法的结果和先加谁后加谁无关，token 换个顺序，加的还是那几项。
- 所以 $$o_i$$ 只取决于两件事：$$x_i$$ 是什么，这句话里有哪些 token。它们排在第几位，式子里看不到。

把整句话写成矩阵，同样的结论是一行推导。$$X$$ 是 $$[T, d]$$ 的输入，每行一个 token；换序可以写成左乘一个置换矩阵 $$P$$（每行、每列只有一个 1，其余是 0，$$PX$$ 就是把 $$X$$ 的行重新排列）。记 $$\text{Attention}(X) = \text{softmax}(QK^\top / \sqrt{d})\, V$$：

$$
\text{Attention}(PX) = \text{softmax}\!\left(\frac{PQ\,(PK)^\top}{\sqrt{d}}\right) PV = P\,\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) P^\top P\, V = P\,\text{Attention}(X)
$$

**说明**：

1. **第一个等号**：$$Q = XW_Q$$、$$K = XW_K$$、$$V = XW_V$$ 都是 $$X$$ 右乘一个矩阵，$$X$$ 的行换了序，三者的行跟着换成同样的序，变成 $$PQ$$、$$PK$$、$$PV$$。
2. **第二个等号**：分数表从 $$QK^\top$$ 变成 $$P\,QK^\top P^\top$$，行和列按同一个顺序重排，表里的数没变。softmax 逐行做，一行里的数换了位置，每个数算出的权重不变，所以 softmax 之后仍是原来的权重表按同样的方式重排。
3. **第三个等号**：置换矩阵满足 $$P^\top P = I$$（换过去再换回来），中间两项消掉。

输入换序，输出跟着换成同样的序，每个向量的值不变。这个性质叫**置换等变**（permutation equivariance），上表的实验是它在 $$T = 3$$ 时的一个例子。FFN 和 LayerNorm 都是每个 token 各算各的，同样不看位置，所以不加位置信息、不加 mask 时，整个 Transformer 都分不出顺序。

**RNN、LSTM 不需要位置编码，顺序在它们的计算过程里。** RNN 一次读一个 token，手里维护一个状态 $$h$$，每读一个就更新一次：

$$
h_t = f(h_{t-1},\, x_t)
$$

第 $$t$$ 步的输入里有第 $$t - 1$$ 步的结果，先读谁、后读谁，算出来的状态不同。取一个能口算的更新式 $$h_t = 0.5\, h_{t-1} + x_t$$，三个词用一个数表示：猫 = 1、追 = 2、狗 = 3，$$h_0 = 0$$：

| 读入顺序 | $$h_1$$ | $$h_2$$ | $$h_3$$ |
|---|---:|---:|---:|
| 猫 追 狗 | 1 | 2.5 | 4.25 |
| 狗 追 猫 | 3 | 3.5 | 2.75 |

Table: 同样三个词按两种顺序读入 RNN，最后的状态不同

**说明**：

- 「猫 追 狗」读完是 4.25，「狗 追 猫」读完是 2.75。同样的三个词，顺序不同，结果不同。
- LSTM 在 $$h$$ 之外多了一个细胞状态和三个门，更新仍是一步接一步，顺序同样在递推里（[《深度学习基础（10）：RNN——从 LSTM 到 attention 的诞生》](/rnn-lstm-and-the-birth-of-attention.html)）。
- 代价是串行：第 $$t$$ 步必须等第 $$t - 1$$ 步算完，一句话的 $$T$$ 个位置不能同时算；相隔很远的两个词，信息要经过中间每一步才能传到。

| 模型 | 顺序信息从哪里来 | 一句话的各个位置能否同时算 |
|---|---|---|
| RNN、LSTM | 逐个读入，状态一步一步递推 | 不能，第 $$t$$ 步要等第 $$t - 1$$ 步 |
| CNN | 卷积核给窗口里每个相对位置各一组权重 | 能 |
| attention | 计算本身没有，要靠位置编码另外给 | 能 |

Table: 三类模型的顺序信息来源

attention 让任意两个位置一步就能互相看到，所有位置可以同时算，换来的是计算里不再带顺序，位置要单独给。

### 2. 两种给位置的方法

**方法一：再查一张表。** GPT-2 有一张 $$1024 \times 768$$ 的表（`wpe`，word position embedding）。第 $$i$$ 个位置取第 $$i$$ 行，**逐元素加**到 token 向量上；第 0 个位置的 cat 和第 7 个位置的 cat 因此变成不同的向量，attention 就能区分它们。

这张表也是训练学出来的。表有几行，由训练前定下的上下文长度决定。

GPT-2 的 `n_positions = 1024`，所以表有 1024 行；行数和上下文长度是同一个数。这种做法的代价是上限被**写死在参数里**：第 1025 个位置没有训练过的表行，推理时不能直接超过 1024；想加长，只能扩表并训练新增行。

**方法二：不加向量，转角度。** Llama 之后的模型用 RoPE（旋转位置编码）：不改输入向量，而是在 attention 算 $$q \cdot k$$ 之前，把 $$q$$、$$k$$ 按各自的位置旋转一个角度（[《算法工程师的数学（03）：正交与旋转、特征值与 <span class="inline-tip" data-tip="singular value decomposition：奇异值分解">SVD</span>》](/orthogonal-rotation-svd-and-low-rank.html)的正交矩阵），使得两者的内积只依赖**位置差**。它不需要那张表、外推到更长上下文也更自然。[《现代 LLM 结构（03）：位置编码与外推》](/positional-encoding-and-long-context.html)专门讲它；本篇的玩具例子和 GPT-2 都用方法一。

位置表只覆盖训练过的行数，RoPE 按位置现算旋转角度，没有表行数这道硬上限。但用 RoPE 的模型上下文也不能无限长，限制来自另外三处：

1. **训练时见过多长。** 训练数据是一段一段送进模型的，每段的 token 数有一个上限，这个上限就是训练长度（[《一个 token 的旅程》的「上下文长度：推理时序列能有多长」一节](/transformer-token-journey-training-and-inference.html#6-上下文长度推理时序列能有多长)）。模型只见过训练长度以内的位置差。Llama-3-8B 用 8K 上下文训练，直接拿去处理 32K 的输入，程序能跑，效果没有保证。模型标称的上下文长度（8K、128K）指的是训练覆盖到的长度。
2. **算量。** attention 的算量和 $$T \times T$$ 权重表随 $$T^2$$ 增长（第六章第 6 节）。
3. **显存。** 推理时每个处理过的 token 都要留着它的 K、V（[《一个 token 的旅程》的「KV cache」一节](/transformer-token-journey-training-and-inference.html#5-kv-cache为什么旧-token-不用重算)），占用随 $$T$$ 线性增长。

| 限制 | GPT-2（位置表） | Llama-3-8B（RoPE） |
|---|---|---|
| 参数里写死的上限 | 有，表只有 1024 行 | 没有 |
| 训练覆盖的长度 | 1024 | 8192 |
| 算量与显存随长度增长 | 有 | 有 |

Table: 上下文长度的三种限制：RoPE 只去掉了第一种

1024 在当时不算小：BERT 是 512，GPT-3 是 2048。后来的 128K 上下文，是在 RoPE 上配合专门的扩展方法、并在长序列上训练得到的，[《现代 LLM 结构（03）：位置编码与外推》](/positional-encoding-and-long-context.html)讲这些方法。

用上一节那两句话把两种方法各走一遍。为了能口算，token 向量取二维：猫 = (2, 0)、追 = (0, 2)、狗 = (2, 1)；方法一的位置表取 4 行：位置 0 = (1, 0)、1 = (0, 1)、2 = (−1, 0)、3 = (0, −1)；方法二让每个位置转 30°（$$q$$、$$k$$ 直接取 token 向量本身，省掉 $$W_Q, W_K$$）：

![两种给位置的方法，用「猫追狗」「狗追猫」算一遍。左：方法一把位置表的一行加到 token 向量上，同一个「猫」在第 0 位是 (3, 0)、在第 2 位是 (1, 0)，两句话送进 attention 的向量不同。右：方法二不改向量，打分时把 k 相对 q 按位置差旋转——「狗」在「猫」右边两格时转 +60°、内积 0.27，在左边两格时转 −60°、内积 3.73，不加位置时内积是 4](/img/in-post/transformer-01-position-two-methods.svg)

| | 猫追狗 | 狗追猫 | 「猫追狗」整体后移一位（前面多一个 token） |
|---|---|---|---|
| 方法一：token 向量 + 位置表那一行 | 猫@0 = (3, 0)，追@1 = (0, 3)，狗@2 = (1, 1) | 狗@0 = (3, 1)，追@1 = (0, 3)，猫@2 = (1, 0) | 猫@1 = (2, 1)，追@2 = (−1, 2)，狗@3 = (2, 0) |
| 方法二：猫 看 狗 的分数 $$q \cdot k$$ | 狗在猫右边 2 格，$$k$$ 相对 $$q$$ 转 +60°：**0.27** | 狗在猫左边 2 格，转 −60°：**3.73** | 位置差仍是 +2：**0.27**（不变） |

Table: 两种方法在「猫追狗」「狗追猫」上的数字：方法一改的是向量本身，方法二改的是打分；不加位置时猫·狗 = 4，两句话分不出来

- **方法一**：同一个「猫」在第 0 位是 (3, 0)、第 2 位是 (1, 0)，两句话送进 attention 的已经是两组不同的向量，上一节的换序实验不再成立。但它记的是**绝对**位置——整句后移一位，三个向量全变了，"猫@1 和猫@0 是同一个词"要靠训练自己学会；位置表有几行就只认几个位置。
- **方法二**：向量不动，打分时 $$q$$ 按自己的位置 $$m$$ 转 $$m\theta$$、$$k$$ 按位置 $$n$$ 转 $$n\theta$$，两个旋转合起来等于只把 $$k$$ 相对 $$q$$ 转 $$(n - m)\theta$$（[《算法工程师的数学（03）：正交与旋转、特征值与 SVD》](/orthogonal-rotation-svd-and-low-rank.html)：$$R(a)^\top R(b) = R(b - a)$$），所以分数只和**相对**位置差有关：猫看"右边两格的狗"永远是 0.27、看"左边两格的狗"永远是 3.73，整句后移分数不变——词序进了分数，而且天然是相对的。真实模型里 $$d_h = 128$$ 维被分成 64 对，每一对像这里的二维平面一样各转一个角度，只是转速不同，[《现代 LLM 结构（03）：位置编码与外推》](/positional-encoding-and-long-context.html)展开。

两种方法回答的是同一个问题：attention 是集合运算，顺序必须显式地喂给它。

## 六、Attention 子层：让 token 互相看

### 1. 为什么需要它

看这句话：**The cat sat on the mat because it was tired.** 要预测 "tired" 后面的词，模型得知道 "it" 指的是 cat 而不是 mat——这个信息在 7 个 token 之前。任何一个 token 单独看自己的向量都不够，它需要**看别的 token**，而且要知道该看谁、看多少。

attention 就是这个"看"的机制：对每个 token，算出它对句子里每个其他 token 的**关注权重**（一组和为 1 的数），然后按权重把那些 token 的向量加权平均、加到自己身上。这不是比喻——GPT-2 small 内部真的在这么做。

GPT-2 small 有 12 个 block，每个 block 的 attention 子层里并排放着 12 个**头**（head）：每个头各有自己的一套 $$W_Q, W_K, W_V$$，各算一张 $$T \times T$$ 的权重表，所以整个模型一共有 $$12 \times 12 = 144$$ 张这样的表（怎么切成 12 个头、为什么各头看的不一样，本章第 6 节讲）。下面取的是第 4 层的两个头处理这句话时的权重——模型自己学出来的，没有人告诉它 it 指 cat：

![GPT-2 small 处理 The cat sat on the mat because it was tired 时两个真实 attention 头的权重热力图：左边第 4 层第 11 头每个 token 几乎 100% 看上一个词；右边第 4 层第 3 头大多数 token 把注意力集中到主语 cat 上，it 那一行给 cat 的权重 0.84。下三角形是 causal mask：每个 token 只能看左边](/img/in-post/transformer-01-gpt2-attention-heads.svg)

左边那个头（第 4 层第 11 头）学会了"看上一个词"——每一行的权重几乎全部落在对角线左下一格；右边那个头（同一层的第 3 头）把句子里大部分 token 的注意力都指向主语 cat，"it" 那一行给 cat 的权重是 0.84。同一层的两个头、同样的输入，学出了完全不同的"该看谁"。两张图都是下三角形：右上角全是 0，因为每个 token 只能看它**左边**的 token（本章第 5 节讲为什么）。

有了这张图，attention 的三个问题就具体了：权重怎么算出来的（第 2–4 节）、为什么只能看左边（第 5 节）、为什么一个头不够要 12 个头（第 6 节）。

### 2. Q、K、V：三个投影

"该看谁、看多少"要有个打分的办法。最朴素的想法是用两个 token 向量的内积（[《算法工程师的数学（02）：内积、范数与余弦相似度》](/inner-product-norms-and-cosine-similarity.html)：内积大 = 方向接近）当分数。但这有个毛病：一个 token"想找什么"和它"是什么"通常不是一回事——"it" 想找的是一个名词，它自己却是个代词；用同一个向量既当问题又当答案，分数就只会奖励"和自身长得像的"。

所以 attention 给每个 token 算出**三个**不同的向量，各用一个可训练的矩阵从 $$x$$ 投影出来：

| 名字 | 公式 | 比喻 | 用来 |
|---|---|---|---|
| query $$q = x W_Q$$ | 查询 | "找什么" | 当打分的一方 |
| key $$k = x W_K$$ | 键 | "是什么、能被怎么找到" | 被打分的一方 |
| value $$v = x W_V$$ | 值 | "被选中后提供什么内容" | 被加权求和的一方 |

Table: attention 的三个投影：一个 token 在三种角色下的三个向量

分数是 $$q_i \cdot k_j$$：第 $$i$$ 个 token 的问题与第 $$j$$ 个 token 的答案对得上多少。三个矩阵 $$W_Q, W_K, W_V$$ 都是 $$d \times d$$（GPT-2 small：$$768 \times 768$$），是这个子层的主要参数。训练时模型会把 $$W_Q$$ 调成"把代词投影到'要找名词'的方向"、把 $$W_K$$ 调成"把名词投影到'是名词'的方向"——上面右图那个头就是这么来的。

三个向量分两件事用，以 "it" 看 "cat" 为例：

| 要回答的问题 | 由什么决定 | "it" 看 "cat" 时 |
|---|---|---|
| 看谁、看多少 | $$q_{\text{it}} \cdot k_{\text{cat}}$$，只用到 Q 和 K | 算出权重 0.84 |
| 看了之后拿到什么 | $$v_{\text{cat}}$$，只用到 V | "cat" 的 value 向量乘 0.84，加到 "it" 身上 |

Table: Q、K 与 V 的分工：以 "it" 看 "cat" 为例

**说明**：

- Q 和 K 只产出一个数（权重），不搬运任何内容。
- V 是被搬运的内容，它不描述「这是什么关系」。「指代」没有写在任何一个向量里：是这个头的 $$W_Q$$、$$W_K$$ 被训练成专门给「代词—它指的名词」这种配对打高分。
- 下一节的手算把 $$W_V$$ 取成单位矩阵，权重全部由 Q、K 算出，被加权的是 V，两件事可以分开看。

### 3. 六步手算：d = 4、T = 3

把公式写出来只有一行：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d}} + M\right) V
$$

$$M$$ 是 mask（第 5 节）。这行公式里每个符号都对应下面六步里的一步。取 $$d = 4$$、三个 token，投影矩阵用手写的小整数（让算出来的数能口算），$$W_V$$ 取单位矩阵（这样 $$V = x$$，加权求和后一眼能看出"混合了谁"）。先把四个矩阵摆出来——图里每一个数都能从它们口算出来：

$$
x = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{pmatrix},\quad
W_Q = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{pmatrix},\quad
W_K = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix},\quad
W_V = I_4
$$

$$x$$ 每行一个 token（t0、t1、t2），$$W_Q$$、$$W_K$$、$$W_V$$ 都是 $$[4, 4]$$。$$Q = xW_Q$$ 的第一行就是 t0 那行 $$(1, 0, 1, 0)$$ 乘 $$W_Q$$——挑出 $$W_Q$$ 的第 1 行与第 3 行相加，得 $$(2, 0, 1, 0)$$；三行都这么算：

$$
Q = xW_Q = \begin{pmatrix} 2 & 0 & 1 & 0 \\ 0 & 2 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{pmatrix},\quad
K = xW_K = \begin{pmatrix} 1 & 0 & 2 & 0 \\ 0 & 1 & 0 & 2 \\ 1 & 1 & 1 & 1 \end{pmatrix},\quad
V = xW_V = x
$$

这就是六步里的第 ① 步；后面五步全是在 $$Q$$、$$K$$、$$V$$ 上算：

![一个 attention 头的六步手算，\\(d=4\\)、\\(T=3\\)：① 输入 \\(x\\) 乘三个矩阵得到 \\(Q\\)、\\(K\\)、\\(V\\)；② \\(S=QK^\top\\) 得 \\(3\times3\\) 分数表；③ 除以 \\(\sqrt{4}=2\\)；④ causal mask 把右上角填成 \\(-\infty\\)；⑤ 逐行 softmax 得权重 \\(P\\)（每行和为 1，被 mask 的位置恰好为 0）；⑥ \\(out=PV\\)，\\(t_2\\) 那一行 \\(=0.27v_0+0.27v_1+0.45v_2=(0.73,0.73,0.27,0.27)\\)](/img/in-post/transformer-01-attention-by-hand.svg)

**说明**：

1. **投影**：$$Q = xW_Q$$、$$K = xW_K$$、$$V = xW_V$$（四个矩阵的值见图上方），三个都是 $$[3, 4]$$——每个 token 一行，三种角色各一份。
2. **打分** $$S = QK^T$$，形状 $$[3, 3]$$：$$S_{ij} = q_i \cdot k_j$$。第一行 $$(4, 0, 3)$$ 是 t0 的 query 与三个 key 的内积——t0 与自己对得最好（4），与 t1 完全不对（0）。这是[《算法工程师的数学（01）：向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html)说的"矩阵乘法的第三种看法：相似度表"。
   - 形状一定是 $$[T, T]$$：$$Q$$ 是 $$[T, d]$$，$$K^T$$ 是 $$[d, T]$$，乘出来每一对 token 一个分数。$$T = 1000$$ 时这张表是 1000 × 1000。
   - 行是提问的一方，列是被看的一方，表不对称：$$S_{02} = q_0 \cdot k_2 = 3$$，$$S_{20} = q_2 \cdot k_0 = 1$$。
   - 这是 self-attention 的情况。cross-attention 的 Q 和 K 来自两个序列，表的形状是「decoder 的 token 数 × encoder 的 token 数」。
3. **缩放**：除以 $$\sqrt{d} = 2$$，得 $$(2.0, 0.0, 1.5)$$。为什么要除，下一节。
4. **mask**：右上角（t0 看 t1、t2，t1 看 t2）填 $$-\infty$$。
5. **softmax**（[《算法工程师的数学（05）：从最大似然到交叉熵》](/from-maximum-likelihood-to-cross-entropy.html)）逐行：$$e^{-\infty} = 0$$，所以被 mask 的位置权重恰好为 0；t2 那一行 $$(0.5, 0.5, 1.0)$$ 变成 $$(0.27, 0.27, 0.45)$$——$$e^{1.0} / (e^{0.5} + e^{0.5} + e^{1.0}) = 2.72 / 6.02 = 0.45$$。每行和为 1。
6. **加权求和** $$\text{out} = PV$$：t2 的输出 $$= 0.27 \cdot v_0 + 0.27 \cdot v_1 + 0.45 \cdot v_2 = (0.73, 0.73, 0.27, 0.27)$$。t0 只能看自己，输出就是 $$v_0$$。

输出形状 $$[3, 4]$$ 与输入相同——所以它能被加回输入（第八章的残差），也能一层层叠。这段手算在配套脚本里与 PyTorch 的 `F.scaled_dot_product_attention(is_causal=True)` 对拍，最大差 $$6 \times 10^{-8}$$：

```python title='d=4、T=3 的因果注意力手算：与 F.scaled_dot_product_attention 对拍'
import math, torch, torch.nn.functional as F

x = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.], [1., 1., 0., 0.]])   # 3 个 token，d = 4
W_Q = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [1., 0., 1., 0.], [0., 1., 0., 1.]])
W_K = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
W_V = torch.eye(4)

Q, K, V = x @ W_Q, x @ W_K, x @ W_V                       # ① 三个投影，各 [3, 4]
S = Q @ K.T                                               # ② 分数表 [3, 3]
S = S / math.sqrt(4)                                      # ③ 除以 √d
mask = torch.tril(torch.ones(3, 3)).bool()                # ④ 下三角为 True
S = S.masked_fill(~mask, float("-inf"))                   #    右上角填 −∞
P = F.softmax(S, dim=-1)                                  # ⑤ 逐行 softmax → 权重
out = P @ V                                               # ⑥ 加权求和 [3, 4]

ref = F.scaled_dot_product_attention(Q[None, None], K[None, None], V[None, None], is_causal=True)[0, 0]
print((out - ref).abs().max())                            # tensor(5.9605e-08)
```

矩阵写法把两次求和藏在了乘号里。把 ②–⑥ 写成普通的 Python 循环，就能看清每一步沿哪一维求和：

```python title='同一个 attention 写成循环：两次求和分别沿特征维与 token 维'
for i in range(T):                       # 第 i 个 token 当 query
    for j in range(T):                   # 第 j 个 token 当 key
        # !ref loop-score
        S[i][j] = sum(Q[i][c] * K[j][c] for c in range(d)) / math.sqrt(d)
        if j > i:
            S[i][j] = float("-inf")      # causal mask：右边的 token 不许看
    P[i] = softmax(S[i])                 # 一行一行地归一化
    for c in range(d):
        # !ref loop-mix
        out[i][c] = sum(P[i][j] * V[j][c] for j in range(T))
```

两处 `sum` 求和的下标不同，这正是 attention 的要点：

1. [打分](#loop-score)沿**特征维** $$c$$ 求和：$$S_{ij} = \sum_c Q_{ic} K_{jc}$$，是第 $$i$$ 行 $$Q$$ 和第 $$j$$ 行 $$K$$ 的内积。$$K$$ 要转置，是因为矩阵乘法 $$AB$$ 拿 $$A$$ 的行去乘 $$B$$ 的列，而我们要的是 $$K$$ 的**行**，所以先把行翻成列。
2. [加权求和](#loop-mix)沿 **token 维** $$j$$ 求和：$$\text{out}_{ic} = \sum_j P_{ij} V_{jc}$$。第 $$i$$ 个 token 的输出里混进了第 $$j$$ 个 token 的 value，token 之间的信息就是在这一步传过去的。FFN、LayerNorm 里没有沿 token 维的求和，所以它们不交流。

{% include anim.html name="transformer-architecture-from-a-sentence-to-the-next-token-causal-rows-steps" title="按循环代码逐行算 causal attention 的逐步演示（d = 4、T = 3）：打分、mask、softmax、加权求和" %}

每个量的形状：

| 量 | 形状 | 一行是什么 |
|---|---|---|
| $$Q$$、$$K$$、$$V$$ | $$[T, d]$$ | 一个 token 的 query / key / value |
| $$S = QK^\top / \sqrt d$$ | $$[T, d] \times [d, T] = [T, T]$$ | 一个 query 对全部 key 的分数 |
| $$P = \text{softmax}(S + M)$$ | $$[T, T]$$ | 一个 query 的注意力权重，和为 1 |
| $$\text{out} = PV$$ | $$[T, T] \times [T, d] = [T, d]$$ | 一个 token 混合了左边各 token 后的新向量 |

Table: attention 六步里每个量的形状

`F.scaled_dot_product_attention` 是 PyTorch 2.0 起的内置函数，把 ②–⑥ 合成一个 kernel（[《GPU Kernel 工程（08）：Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html)讲 FlashAttention 怎么做到不写出那张 $$[T, T]$$ 的表）；nanoGPT 的 `CausalSelfAttention.forward` 两条路径都有：有这个函数就调它，没有就按 ②–⑥ 手写，见[《手搓 GPT（上）：nanoGPT model.py 逐行解析》的「`CausalSelfAttention`」一章](/nanogpt-model-py-line-by-line.html#三causalselfattention48-行装下一整个-attention-子层)。

### 4. 为什么除以 √d

把点积写开就是 $$q \cdot k = q_1k_1 + \cdots + q_dk_d$$：一共 $$d$$ 项，每项都是可能为正、也可能为负的数。这里说的**标准差**，可以先理解成这些和「典型地离 0 有多远」。

为什么是 $$\sqrt{d}$$，不是 $$d$$？这些项有正有负，会互相抵消一部分。若每项独立、均值为 0、方差为 1，独立项的方差可以相加：总和的方差是 $$d$$，标准差就是 $$\sqrt{d}$$（[《算法工程师的数学（04）：概率入门——语言模型是一个条件分布》](/probability-basics-language-model-as-conditional-distribution.html)用方差算过）。

用 $$d = 4$$ 做个能手算的例子：四项各为 $$+1$$ 或 $$-1$$，总和范围是 $$-4$$ 到 $$4$$；但正负通常会抵消，典型大小是 $$2 = \sqrt{4}$$，不是 4。用随机向量实测：

| $$d$$ | $$q \cdot k$$ 的标准差 | $$\sqrt{d}$$ | 除以 $$\sqrt{d}$$ 后 |
|---|---:|---:|---:|
| 4 | 1.99 | 2.00 | 1.00 |
| 64 | 8.01 | 8.00 | 1.00 |
| 128 | 11.33 | 11.31 | 1.00 |
| 1024 | 32.01 | 32.00 | 1.00 |

Table: 随机 q、k 的点积标准差随 d 按 √d 增长；除以 √d 后回到 1

**不除会怎样？** 取 $$d = 128$$，假设两个分数相差 10，softmax([10, 0]) 约为 $$(0.99995, 0.00005)$$：几乎全部权重都给了第一个 token。除以 $$\sqrt{128} \approx 11.3$$ 后，分数变成 $$(0.88, 0)$$，softmax 约为 $$(0.71, 0.29)$$，两个 token 都还能贡献信息。

饱和的 softmax 对分数变化也不敏感。对第一个概率 $$p_1$$，$$\partial p_1 / \partial s_1 = p_1(1-p_1)$$；上面两种情况的梯度分别约为 $$0.00005$$ 和 $$0.21$$。前者几乎不响应分数变化，学习就会变慢（[《算法工程师的数学（05）：从最大似然到交叉熵》](/from-maximum-likelihood-to-cross-entropy.html)）。除以 $$\sqrt{d}$$ 把分数拉回有区分度、又不饱和的区间。原论文把这个版本叫 **scaled dot-product attention**，"scaled" 就是指这一步。

### 5. 为什么 mask：只能看左边

mask 把"看未来的 token"的分数设成 $$-\infty$$，softmax 后权重为 0。为什么要禁止看未来？因为模型的任务是**预测下一个 token**：如果算第 3 个位置的输出时允许看到第 4 个 token，模型直接把它抄过来就是标准答案，什么都学不到。

原因在训练方式（[《一个 token 的旅程》的「Teacher forcing」一节](/transformer-token-journey-training-and-inference.html#4-teacher-forcinglogits--t-个-loss)）：训练时一句话的 $$T$$ 个位置**同时**各预测自己的下一个 token（一次前向算 $$T$$ 个 loss），mask 保证第 $$i$$ 个位置只用了前 $$i$$ 个 token 的信息，这样训练时的每个位置和推理时"只有前文"的情形完全一致。这也是它叫 **causal**（因果）attention、模型叫 decoder-only 的原因：只往一个方向看。第五章那个"换序实验"里去掉了 mask，所以输出严格只是换位置；加上 mask 之后，位置就有了"先后"的意义——但 mask 只告诉模型"谁在左边"，不告诉它"谁在左边第几个"，位置编码仍然不可少。

### 6. 多头：12 个头各看各的

第 1 节那两张热力图来自**同一层的两个不同的头**：一个看上一个词，一个看主语。如果这一层只有一套 $$W_Q, W_K, W_V$$，它只能学出一种"该看谁"的模式；语言里同时存在很多种关系（上一个词、指代、主谓、句首……），所以让一层里有 $$h$$ 套独立的投影，各算一张自己的权重表——这就是**多头**（multi-head）。

实现上不是把 $$d$$ 维的向量复制 $$h$$ 份，而是**切成 $$h$$ 段**：GPT-2 small 的 768 维切成 12 个头、每头 64 维（$$d_h = d / h$$）。每个头在自己的 64 维上做上一节的六步，得到一个 $$[T, 64]$$ 的输出，12 个拼回 $$[T, 768]$$，再过一个 $$W_O$$（$$768 \times 768$$）把各头的结果混合。

用第 3 节的玩具把这件事算一遍。$$d = 4$$ 切成 $$h = 2$$ 个头、每头 $$d_h = 2$$ 维：头 0 拿 $$Q$$、$$K$$、$$V$$ 的第 1–2 列，头 1 拿第 3–4 列，各自做六步。缩放除的是**每头的维度** $$\sqrt{d_h} = \sqrt 2$$，不是 $$\sqrt d$$。只看 t2 那一行：

| | 头 0（第 1–2 列） | 头 1（第 3–4 列） | 单头（4 列一起，第 3 节） |
|---|---|---|---|
| t2 的 query | (1, 1) | (0, 0) | (1, 1, 0, 0) |
| t0、t1、t2 的 key | (1, 0)、(0, 1)、(1, 1) | (2, 0)、(0, 2)、(1, 1) | 见第 3 节 $$K$$ |
| 分数 ÷ 缩放 | (0.71, 0.71, 1.41) | (0, 0, 0) | (0.5, 0.5, 1.0) |
| 权重 | (0.25, 0.25, 0.50) | (0.33, 0.33, 0.33) | (0.27, 0.27, 0.45) |
| t2 的输出 | (0.75, 0.75) | (0.33, 0.33) | (0.73, 0.73, 0.27, 0.27) |

Table: 把 d = 4 切成两个头：同一个 t2，两个头分出的权重不同

两个头对同一个 token 给出了两组不同的权重：头 0 偏向 t2 自己；头 1 里 t2 的 query 是零向量，三个分数全是 0，于是平均分给三个 token。两个头的输出拼起来是 $$(0.75, 0.75, 0.33, 0.33)$$，再乘 $$W_O$$。它和单头的结果不一样：多头不是把单头的计算拆开做，而是换成了一个不同的函数——每个头在自己的子空间里单独做 softmax。

拼起来的 4 个数里，前两个只来自头 0，后两个只来自头 1。$$W_O$$ 在这个玩具里是一个 $$4 \times 4$$ 的矩阵，取一个例子：

$$
(0.75,\ 0.75,\ 0.33,\ 0.33)
\begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{pmatrix}
= (1.08,\ 1.08,\ 0.33,\ 0.33)
$$

输出的第 1 个数是 $$0.75 \times 1 + 0.33 \times 1 = 1.08$$，同时用到了头 0 和头 1 的结果。不乘 $$W_O$$，输出的前两维永远只含头 0 的结果；$$W_O$$ 里的数是训练出来的，各头的结果按什么比例混合由它决定。

"切"这个字容易让人以为是把输入向量的 768 维分给 12 个头、每头只看其中 64 维——不是。被切的是**投影之后**的结果：$$W_Q$$ 是一个 $$768 \times 768$$ 的矩阵，$$x W_Q$$ 得到 768 维，再平均切成 12 段；而 $$W_Q$$ 的第 $$i$$ 段 64 列本身就是一个独立的 $$768 \times 64$$ 小矩阵 $$W_Q^{(i)}$$。所以"切成 12 段"等价于"12 个头各有一个从**整个** 768 维输入读进来的小投影"，每个头都能看到输入的全部信息，切分的位置本身没有任何讲究——按 64 维平均切只是为了把 12 个小矩阵拼成一个大矩阵、一次乘完。

那怎么保证各头看的方向不一样？**没有任何机制保证。** 12 套 $$W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$$ 只是随机初始化得不同，训练时梯度各自更新；"一个看上一个词、一个看主语"是训练"顺便"分工出来的结果，不是设计出来的。事实上也常常没分工好——GPT-2 里有不少头几乎只看第一个 token（相当于什么都不看），剪掉一层里的大部分头对效果影响很小[^heads]。多头的价值不在"保证每头一个方向"，而在于给了模型同时学多种关系的**容量**，用不用得上由训练决定。形状变化在 [《算法工程师的数学（01）：向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html)画过：

![多头 attention 的形状变化：Q [T, d] 先 reshape 成 [T, h, d_h]，再转置成 [h, T, d_h]，每个头拿到自己的 [T, d_h] 小矩阵各做一次 QKᵀ](/img/in-post/vectors-matrices-multi-head-reshape-transpose.svg)

两件常被问的事：

- **多头的代价是什么？** 打分与加权求和不增加算量：$$h$$ 个 $$[T, d_h]$$ 的小乘法加起来与一个 $$[T, d]$$ 的大乘法 FLOPs 相同（$$h \times 2T^2 d_h = 2T^2 d$$），$$W_Q, W_K, W_V$$ 的总大小也不变（12 个 $$768 \times 64$$ 拼起来就是一个 $$768 \times 768$$）。真正多出来的有两样：
  - **参数：$$W_O$$。** $$W_O$$ 与多头一起出现：它把 12 个头的 64 维结果混合起来，让每个输出维度都能看到所有头。单头时 $$W_V W_O$$ 可以合并成一个矩阵，不需要单独的 $$W_O$$。GPT-2 small 每层的 $$W_O$$ 有 $$768^2 \approx 0.59$$M 个参数，是 attention 子层的四分之一；每个 token 另需 $$2 \times 768^2 \approx 1.2$$M FLOPs。
  - **中间结果：权重表多了 $$h$$ 倍。** 六步手算第 ⑤ 步 softmax 得到权重表 $$P$$，形状是 $$[T, T]$$：一行对应一个 token，记录它分给其他 token 的注意力权重。
    - 单头每层有一张 $$[T, T]$$ 表；多头每层有 $$h$$ 张。
    - GPT-2 small 有 12 层、12 个头。$$T = 1024$$ 时，每层每个序列有 $$12 \times 1024 \times 1024 = 12{,}582{,}912$$ 个权重。bf16 每个占 2 字节，合计 $$25{,}165{,}824$$ 字节，约 25 MB（24 MiB）；12 层合计 $$301{,}989{,}888$$ 字节，约 0.30 GB（288 MiB）。
    - 常规训练的反向计算要用这些权重，求 value $$V$$ 和分数 $$S$$ 的梯度。
    - [《GPU Kernel 工程（08）：Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html)中的 FlashAttention 不把完整的 $$[T, T]$$ 表写入 GPU 的 HBM（high bandwidth memory，GPU 的显存）：它在片上 SRAM（static random-access memory，GPU 片上的小而快的存储） 分块计算 softmax 与加权和，反向时再重算。这样不必物化随 $$T^2$$ 增长的整张表，attention 的额外存储随 $$T$$ 而不是 $$T^2$$ 增长。
    - KV cache 不受影响：缓存的是 $$K, V$$ 各 $$[T, d]$$，切成几个头都一样大。
- **为什么每头只有 64 维还够用？** 每个头只需要判断一种关系，64 维足够表达"是不是名词""是不是上一个词"这类问题；真实模型从 GPT-2 到 Llama-3 都保持 $$d_h = 64$$–$$128$$，加大的是头数与层数。

### 7. 这一子层的参数

这一子层的参数就是前面几节一个个引出来的四个矩阵：

| 矩阵 | 哪一节、为什么引入 | 形状（GPT-2 small） | 参数量（含 768 维 bias） |
|---|---|---|---:|
| $$W_Q$$ | 第 2 节：打分要有"找什么"的一方 | 768 × 768 | 590,592 |
| $$W_K$$ | 第 2 节：被打分的一方"是什么"，与 $$W_Q$$ 分开才能不对称 | 768 × 768 | 590,592 |
| $$W_V$$ | 第 2 节：被选中后传什么内容，与打分解耦 | 768 × 768 | 590,592 |
| $$W_O$$ | 多头拼接后的输出投影，作用见第 6 节 | 768 × 768 | 590,592 |
| **合计** | | | **2,362,368 ≈ 2.36M** |

Table: GPT-2 small 一层 attention 子层的四个参数矩阵：来历、形状与数量

打分需要 $$W_Q$$、$$W_K$$；传递内容需要 $$W_V$$；多头之后把各头结果合起来需要 $$W_O$$，见第 6 节。

nanoGPT 把前三个矩阵拼成 `c_attn`（768 × 2304），把 $$W_O$$ 叫作 `c_proj`；参数表见第十章第 2 节。

Attention 本身没有参数：打分、softmax、加权求和都是固定运算，学习发生在四个投影矩阵里。

四个矩阵都是 $$d \times d$$，是原论文和 GPT-2 的取法，不是必须的。必须满足的只有三条：

1. $$W_Q, W_K, W_V$$ 的输入一侧是 $$d$$：它们读的是残差流。
2. $$W_O$$ 的输出一侧是 $$d$$：它的结果要加回残差流。
3. 每个头的 Q 与 K 一样宽：两者要做点积。

另一侧的宽度由头数和每头的维度决定。记 Q 的头数为 $$h$$、K 和 V 的头数为 $$h_{kv}$$、每头 $$d_h$$ 维，则 $$W_Q$$ 是 $$d \times (h \cdot d_h)$$，$$W_K, W_V$$ 是 $$d \times (h_{kv} \cdot d_h)$$，$$W_O$$ 是 $$(h \cdot d_h) \times d$$。原论文和 GPT-2 取 $$d_h = d / h$$、$$h_{kv} = h$$，四个就都成了 $$d \times d$$。这个取法没有限制，Llama-3-8B 和 Gemma 7B 就不是这么做的：

| 模型 | $$d$$ | Q 的头数 × 每头维度 | K、V 的头数 | $$W_Q$$ | $$W_K, W_V$$ | $$W_O$$ |
|---|---:|---|---:|---|---|---|
| 原论文 base | 512 | 8 × 64 = 512 | 8 | 512 × 512 | 512 × 512 | 512 × 512 |
| GPT-2 small | 768 | 12 × 64 = 768 | 12 | 768 × 768 | 768 × 768 | 768 × 768 |
| Llama-3-8B | 4096 | 32 × 128 = 4096 | 8 | 4096 × 4096 | 4096 × 1024 | 4096 × 4096 |
| Gemma 7B | 3072 | 16 × 256 = 4096 | 16 | 3072 × 4096 | 3072 × 4096 | 4096 × 3072 |

Table: 四个模型里 attention 四个矩阵的形状（按各模型公开的 config.json 计算）

**说明**：

- Llama-3-8B 的 K、V 只有 8 个头，每 4 个 Q 头共用一组 K、V，所以 $$W_K, W_V$$ 只有 1024 列。这种做法叫 GQA（grouped-query attention，分组查询注意力），见[《现代 LLM 结构（04）：Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)。
- Gemma 7B 的每头维度是 256，16 个头合起来 4096 维，比 $$d = 3072$$ 宽，四个矩阵都不是方阵。
- Llama 和 Gemma 的这四个线性层都不带 bias。四个矩阵的角色在所有模型里相同。

## 七、FFN 子层：让每个 token 自己想一想

### 1. attention 之后为什么还要一步

第六章第 3 节的第 ⑥ 步，输出是 $$V$$ 的**加权平均**。加权平均是线性运算——不管权重多聪明，输出永远在输入向量张成的空间里，不能"算出"新东西。而且到这一步为止整个模型都是线性的（查表、加法、矩阵乘），[《深度学习基础（03）：反向传播——手推一个两层网络》](/backpropagation-by-hand.html)说过：没有非线性，一百层等于一层。

所以每个 block 的第二个子层是一个小小的两层神经网络，**每个 token 各自过一遍**（token 之间完全不交流，所以叫 position-wise / 逐位置 FFN）：

$$
\text{FFN}(x) = \text{GELU}(x W_1 + b_1)\, W_2 + b_2, \qquad W_1 \in \mathbb{R}^{d \times 4d},\; W_2 \in \mathbb{R}^{4d \times d}
$$

先把 768 维放大到 3072 维，过一个非线性函数，再压回 768 维。GELU 是 ReLU 的平滑版本（[《深度学习基础（03）：反向传播——手推一个两层网络》](/backpropagation-by-hand.html)），负半轴不是硬截到 0 而是缓缓压到 0，GPT-2 起成为标配；公式与导数的完整对照见[《深度学习基础（04）：激活函数——从 sigmoid 到 SwiGLU》](/activation-functions-from-sigmoid-to-swiglu.html)。"4 倍"是原论文的经验选择，之后被沿用；Llama 换成三个矩阵的 SwiGLU（下一节），但"放大 → 非线性 → 压回"的形状没变。

GELU 的定义是 $$\text{GELU}(z) = z \cdot \Phi(z)$$，$$\Phi$$ 是标准正态分布的累积分布函数（一个服从标准正态分布的随机数小于 $$z$$ 的概率）：$$z$$ 很大时 $$\Phi \approx 1$$，输出约等于 $$z$$；$$z$$ 很负时 $$\Phi \approx 0$$，输出约等于 0。

| $$z$$ | $$\Phi(z)$$ | $$\text{GELU}(z) = z \cdot \Phi(z)$$ |
|---:|---:|---:|
| 2 | 0.977 | 1.954 |
| 1 | 0.841 | 0.841 |
| 0 | 0.500 | 0 |
| −1 | 0.159 | −0.159 |
| −2 | 0.023 | −0.046 |

Table: GELU 在五个输入上的取值

正数基本原样通过，负数被压到接近 0，但不恰好等于 0。

形状一路是 $$[T, 768] \xrightarrow{W_1} [T, 3072] \xrightarrow{\text{GELU}} [T, 3072] \xrightarrow{W_2} [T, 768]$$。$$W_1$$、$$W_2$$ 作用在最后一维上，$$T$$ 个 token 各乘各的，所以说它是逐位置的。

用 $$d = 2$$、中间层 4 维的小 FFN 看一下非线性起了什么作用（真实模型放大 4 倍，这里为了手算只放大 2 倍，bias 取 0）：

$$
W_1 = \begin{pmatrix} 1 & -1 & 1 & 0 \\ 0 & 1 & 1 & -1 \end{pmatrix},\qquad
W_2 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 0 & -1 \end{pmatrix}
$$

| 输入 $$x$$ | $$xW_1$$：4 个中间单元的值 | GELU 之后 | FFN 输出 | 去掉 GELU 的输出 |
|---|---|---|---|---|
| (1, −1) | (1, −2, 0, 1) | (0.84, −0.05, 0, 0.84) | (0.84, −0.89) | (1, −3) |
| (−1, 1) | (−1, 2, 0, −1) | (−0.16, 1.95, 0, −0.16) | (−0.16, 2.11) | (−1, 3) |

Table: 一个 d = 2 的小 FFN：输入取反，有 GELU 时输出不再跟着取反

去掉 GELU，两个矩阵乘起来就是一个 $$2 \times 2$$ 矩阵 $$W_1 W_2 = \begin{pmatrix} 2 & 0 \\ 1 & 3 \end{pmatrix}$$，输入取反输出也只是取反，两层等于一层。加上 GELU，第 2 个中间单元对 $$x = (1, -1)$$ 的值是 −2，几乎被关掉（−0.05）；对 $$-x$$ 是 2，几乎原样通过（1.95）。同一个单元对一种输入"打开"、对另一种"关闭"，输出就不再是输入的线性函数。第 4 节把这样一个按输入开关的中间单元看成表里的一条。

### 2. GPT-2 与 Llama 的两种写法

GPT-2 的 FFN 是两个矩阵夹一个激活函数。Llama 以及之后的大多数开源模型用三个矩阵的 SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元；Swish 是 SiLU 的另一个名字）。Llama 把放大的矩阵叫 up、压回的叫 down、多出来的叫 gate；上一节的 $$W_1$$、$$W_2$$ 按这个叫法就是 $$W_{\text{up}}$$、$$W_{\text{down}}$$：

$$
\begin{aligned}
\text{GPT-2：}\quad & \text{FFN}(x) = \text{GELU}(x W_{\text{up}} + b_1)\, W_{\text{down}} + b_2 \\
\text{Llama：}\quad & \text{FFN}(x) = \left[ \text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}}) \right] W_{\text{down}}
\end{aligned}
$$

$$\odot$$ 是逐元素相乘。Llama 的式子里没有 $$b$$，不是省略：它的线性层都不带偏置。

```mermaid
%% 图：GPT-2 small 与 Llama-3-8B 的 FFN：两个矩阵一条路，三个矩阵两条路
flowchart LR
    subgraph OLD["GPT-2 small：两个矩阵"]
        direction TB
        A0["x #91;T, 768#93;"] --> A1["<b>乘 $$W_{\text{up}}$$（c_fc）</b><br/>#91;T, 3072#93;"]
        A1 --> A2["<b>GELU</b><br/>无参数，#91;T, 3072#93;"]
        A2 --> A3["<b>乘 $$W_{\text{down}}$$（c_proj）</b><br/>#91;T, 768#93;"]
    end
    subgraph NEW["Llama-3-8B：三个矩阵"]
        direction TB
        B0["x #91;T, 4096#93;"] --> B1["<b>乘 $$W_{\text{gate}}$$（gate_proj）</b><br/>#91;T, 14336#93;"]
        B0 --> B2["<b>乘 $$W_{\text{up}}$$（up_proj）</b><br/>#91;T, 14336#93;"]
        B1 --> B5["<b>SiLU</b><br/>无参数，#91;T, 14336#93;"]
        B5 --> B3["<b>逐元素相乘</b><br/>无参数，#91;T, 14336#93;"]
        B2 --> B3
        B3 --> B4["<b>乘 $$W_{\text{down}}$$（down_proj）</b><br/>#91;T, 4096#93;"]
    end
    OLD ~~~ NEW
```

| 对比项 | GPT-2 small | Llama-3-8B |
|---|---|---|
| 矩阵 | 两个：$$W_{\text{up}}$$、$$W_{\text{down}}$$ | 三个：$$W_{\text{gate}}$$、$$W_{\text{up}}$$、$$W_{\text{down}}$$ |
| 权重文件里的名字 | `mlp.c_fc`、`mlp.c_proj` | `mlp.gate_proj`、`mlp.up_proj`、`mlp.down_proj` |
| 激活函数（无参数） | $$\text{GELU}(z) = z \cdot \Phi(z)$$ | $$\text{SiLU}(z) = z \cdot \sigma(z)$$，$$\sigma$$ 是 sigmoid |
| 中间宽度 | 3072，是 $$d$$ 的 4 倍 | 14336，是 $$d$$ 的 3.5 倍 |
| 偏置 | 两个线性层都有 | 没有 |
| 一层 FFN 的参数量 | 2 × 768 × 3072 + 3072 + 768 = 4,722,432 | 3 × 4096 × 14336 = 176,160,768 |

Table: GPT-2 small 与 Llama-3-8B 的 FFN 对照

用上一节的小 FFN 把两种写法各算一遍。输入仍是 $$x = (1, -1)$$，$$W_{\text{up}}$$、$$W_{\text{down}}$$ 就是上一节的 $$W_1$$、$$W_2$$。Llama 多出来的 $$W_{\text{gate}}$$ 取：

$$
W_{\text{gate}} = \begin{pmatrix} 2 & 0 & 1 & -1 \\ 0 & 1 & 1 & 1 \end{pmatrix}
$$

```mermaid
%% 图：同一个输入 x = (1, −1) 走两种 FFN：每个方框算出的数
flowchart LR
    subgraph OLD["GPT-2 的写法"]
        direction TB
        A0["x = (1, −1)"] --> A1["<b>乘 $$W_{\text{up}}$$</b><br/>u = (1, −2, 0, 1)"]
        A1 --> A2["<b>GELU</b><br/>(0.84, −0.05, 0, 0.84)"]
        A2 --> A3["<b>乘 $$W_{\text{down}}$$</b><br/>(0.84, −0.89)"]
    end
    subgraph NEW["Llama 的写法"]
        direction TB
        B0["x = (1, −1)"] --> B1["<b>乘 $$W_{\text{gate}}$$</b><br/>g = (2, −1, 0, −2)"]
        B0 --> B2["<b>乘 $$W_{\text{up}}$$</b><br/>u = (1, −2, 0, 1)"]
        B1 --> B5["<b>SiLU</b><br/>(1.76, −0.27, 0, −0.24)"]
        B5 --> B3["<b>逐元素相乘</b><br/>(1.76, 0.54, 0, −0.24)"]
        B2 --> B3
        B3 --> B4["<b>乘 $$W_{\text{down}}$$</b><br/>(1.76, 0.78)"]
    end
    OLD ~~~ NEW
```

中间那几个方框的输出都是 4 个数，每个数对应一个中间单元：

| 中间单元 | 「乘 $$W_{\text{up}}$$」的输出 $$u$$ | GPT-2「GELU」的输出 | 「乘 $$W_{\text{gate}}$$」的输出 $$g$$ | 「SiLU」的输出 | Llama「逐元素相乘」的输出 |
|---|---:|---:|---:|---:|---:|
| 第 1 个 | 1 | 0.84 | 2 | 1.76 | 1.76 × 1 = 1.76 |
| 第 2 个 | −2 | −0.05 | −1 | −0.27 | −0.27 × (−2) = 0.54 |
| 第 3 个 | 0 | 0 | 0 | 0 | 0 |
| 第 4 个 | 1 | 0.84 | −2 | −0.24 | −0.24 × 1 = −0.24 |

Table: 四个中间单元在两种写法下的值：第 1、4 个单元的 u 相同，GPT-2 的输出相同，Llama 的输出不同

**说明**：

- **GELU 和 SiLU 是同一类东西**：逐元素的激活函数，没有参数。$$W_{\text{gate}}$$ 不是激活函数，是多出来的第三个矩阵。
- **差别在一个单元的输出由几个数决定**。GPT-2 只看 $$u$$：第 1、4 个单元的 $$u$$ 都是 1，输出都是 0.84。Llama 看 $$u$$ 和 $$g$$ 两个数：这两个单元的 $$u$$ 相同，$$g$$ 一个是 2、一个是 −2，输出一个是 1.76、一个是 −0.24。$$g$$ 由另一个矩阵 $$W_{\text{gate}}$$ 算出，$$u$$ 通过多少、变不变号，由 $$g$$ 决定。
- **多一个矩阵，参数量没有按 1.5 倍涨**。中间宽度仍取 $$4d$$ 的话，三个矩阵是 $$12d^2$$ 个参数。把宽度缩到 $$\tfrac{8}{3}d$$，三个矩阵是 $$3 \times d \times \tfrac{8}{3}d = 8d^2$$，与两个矩阵的 $$2 \times d \times 4d = 8d^2$$ 相同。Llama-2-7B 就是这样取的：$$\tfrac{8}{3} \times 4096 \approx 10923$$，向上取到 256 的倍数是 11008。Llama-3-8B 在此基础上再乘 1.3，得到 14336（[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)有完整的算式）。
- **为什么换**：依据是实验。[Shazeer 2020《GLU Variants Improve Transformer》](https://arxiv.org/abs/2002.05202)在参数量和计算量相同的条件下比较了几种写法，SwiGLU 的效果好于 ReLU 和 GELU 的两矩阵 FFN。论文没有给出原因，原话是「We offer no explanation as to why these architectures seem to work」。此后 PaLM、Llama 和多数开源模型都用了它。
- **实现上 gate 和 up 常拼成一个矩阵**。两路读的是同一个 $$x$$，vLLM 的 Llama 实现把 $$W_{\text{gate}}$$ 和 $$W_{\text{up}}$$ 横着拼成 `gate_up_proj`（4096 × 28672），乘一次再把结果对半切开。这与 `c_attn` 把 $$W_Q, W_K, W_V$$ 拼成一个是同一个做法。

### 3. FFN 占一层参数的三分之二

算一下 GPT-2 一层的参数量（只算矩阵，不算偏置）：

| 子层 | 矩阵 | 参数量 | GPT-2 small（$$d = 768$$） |
|---|---|---:|---:|
| attention | 四个 $$d \times d$$ | $$4d^2$$ | 2.36M |
| FFN | $$d \times 4d$$ 与 $$4d \times d$$ | $$8d^2$$ | 4.72M |

Table: 一层里 attention 与 FFN 两个子层的参数量

FFN 占三分之二。Llama 上这个比例更高，约 80%（[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)的表）。「大模型的参数主要在 attention 里」是常见的误解：attention 决定看谁，参数的大头在 FFN。

### 4. 知识存在哪

可以把 FFN 理解成一张按内容查的表，每个中间单元是表里的一条：

1. **$$W_1$$ 的一列是这一条的 key。** 单元的值是输入 $$x$$ 与这一列的内积，$$x$$ 与这一列方向越接近，值越大。
2. **GELU 只留下对上的。** 内积为负的单元被压到接近 0。
3. **$$W_2$$ 的一行是这一条的 value。** FFN 的输出是各行按单元的值加权相加，再加回残差流。

拿第 1 节那个小 FFN 的第 2 个单元看：key 是 $$W_1$$ 的第 2 列 $$(-1, 1)$$，value 是 $$W_2$$ 的第 2 行 $$(0, 1)$$。

| 输入 $$x$$ | $$x$$ 与 key 的内积 | GELU 之后 | 这个单元加进输出的量 |
|---|---:|---:|---|
| (−1, 1) | 2 | 1.95 | 1.95 × (0, 1) = (0, 1.95) |
| (1, −1) | −2 | −0.05 | −0.05 × (0, 1) = (0, −0.05) |

Table: 小 FFN 的第 2 个单元：输入对上 key 时，value 被加进输出

GPT-2 small 的一层有 3072 个这样的单元。

**说明**：

- 真实模型里观察到了这种结构。[Geva 等 2021《Transformer Feed-Forward Layers Are Key-Value Memories》](https://arxiv.org/abs/2012.14913)发现：许多单元只在输入出现特定模式时取大值，浅层多是某些词或短语，深层多是某类主题；它们对应的 value 会抬高某些词在输出里的分数。
- MoE 复制的是 FFN：把一层的 FFN 换成多个专家，attention 不动（[《现代 LLM 结构（06）：MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html)）。

## 八、残差连接与 LayerNorm：让几十层能训

### 1. 残差流

第六、七章的两个子层都不是"输入进去、输出出来"，而是**把输出加回输入**：

$$
x \leftarrow x + \text{Attention}(\text{LN}(x)), \qquad x \leftarrow x + \text{FFN}(\text{LN}(x))
$$

这就是残差连接。[《深度学习基础（05）：训练为什么不稳定——初始化、归一化与残差》](/initialization-normalization-and-residual.html)讲了它的数学：让梯度能沿着"+"直接传回去，深网络才训得动。

可以这么理解：把那条从 embedding 一直通到 lm_head 的 $$[T, d]$$ 主干叫**残差流**（residual stream），每个子层都是从主干上读一份、算出一个"修正量"、再加回主干。12 层 = 24 次修正。GPT-2 small 的一个 token 从进到出，它的 768 维向量被修正了 24 次，每次修正量都比主干本身小得多——这也是为什么 Transformer 能到 100 层以上而 RNN 不行。

残差流（residual stream）这个叫法出自 [Elhage 等 2021《A Mathematical Framework for Transformer Circuits》](https://transformer-circuits.pub/2021/framework/index.html)。$$[T, d]$$ 的主干有 $$T$$ 行，每个 token 一行；把它画成 $$T$$ 列，每列是一个 token 自己的残差流。下图是 The cat sat 三个 token 过两个 block 的情形，LayerNorm 没有画：

![三个 token 各占一列残差流（只画 2 个 block，自下而上读）：每个 block 先过 attention 再过 FFN；attention 那一行有跨列的箭头，cat 那一列读 The，sat 那一列读 The 和 cat，只从左指向右；FFN 那一行每列只读自己；最上面是每列向量里含有的信息，第三列有 The、cat、sat 三个 token 的信息](/img/in-post/transformer-01-residual-stream-reads.svg)

**说明**：

- **attention 往一列里加的是别的 token 的信息。** 位置 $$i$$ 的 attention 读位置 $$0..i$$ 的向量，按权重加权求和（[第六章](#六attention-子层让-token-互相看)）。图里跨列的箭头只出现在 attention 那一行，而且只从左指向右，这是 causal mask 的结果。
- **FFN 往一列里加的是参数里存的信息。** 它只读本列的向量，向量与 $$W_1$$ 的哪些列对得上，就把 $$W_2$$ 里对应的行加进来（[第七章第 4 节](#4-知识存在哪)）。
- **两种子层的差别在读什么，不在有没有参数。** attention 的 $$W_Q, W_K, W_V, W_O$$ 同样是训练出来的，决定读谁、把读到的向量变成什么。FFN 能取出什么，也取决于前面的 attention 往这一列里加过什么。
- **block 2 的 attention 读到的是各列过完 block 1 之后的向量。** 所以左边的列也要一层一层往上算：它们每过一层，右边的列在下一层就能读到更新过的内容。
- **最右一列的向量里有全部三个 token 的信息**，第一列只有 The 自己的。[第九章第 2 节](#2-每一行分数预测的是哪个-token)说明推理时为什么只用最右一列的输出。

### 2. LayerNorm 做什么

每个子层读主干之前先做一次 **LayerNorm**（层归一化）：把一个 token 的 $$d$$ 维向量减去自己的均值、除以自己的标准差，再乘一个可学习的缩放 $$\gamma$$、加一个偏移 $$\beta$$（各 $$d$$ 个参数）。用一个 4 维向量手算：

$$
x = (2, 4, 4, 6) \;\to\; \mu = 4,\; \sigma^2 = 2 \;\to\; \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} = (-1.41,\, 0,\, 0,\, 1.41) \;\to\; \gamma \odot (\cdot) + \beta
$$

**说明**：

1. **求均值和方差**：均值 $$\mu = (2 + 4 + 4 + 6) / 4 = 4$$；减去均值得 $$(-2, 0, 0, 2)$$；平方 $$(4, 0, 0, 4)$$ 的平均就是方差 $$\sigma^2 = 2$$。
2. **减均值、除标准差**：$$(-2, 0, 0, 2)$$ 除以 $$\sqrt 2 = 1.41$$ 得 $$(-1.41, 0, 0, 1.41)$$。这一步之后，任何输入都变成均值 0、方差 1。$$\epsilon$$ 是 $$10^{-5}$$ 这样的小数，防止方差为 0 时除零。
3. **乘 $$\gamma$$、加 $$\beta$$**：$$\gamma \odot$$ 是逐元素相乘。若学到的 $$\gamma = (1, 1, 2, 2)$$、$$\beta = (0, 0, 0, 1)$$，输出是 $$(-1.41, 0, 0, 3.83)$$。归一化把尺度统一掉，$$\gamma$$、$$\beta$$ 再让模型按维度把需要的尺度和偏移学回来。
4. **输入是 $$[T, d]$$ 时**：均值和方差沿 $$d$$ 那一维算，$$T$$ 个 token 各得一对 $$(\mu, \sigma^2)$$。

**LayerNorm 保证每个子层看到的输入都在同一个尺度上。** 残差流上 24 次相加，向量的数值会越来越大。把上面的 $$x$$ 放大 10 倍再算一遍：

| 输入 | 均值 | 方差 | LayerNorm 的输出（$$\gamma$$ 全 1、$$\beta$$ 全 0） |
|---|---:|---:|---|
| $$(2, 4, 4, 6)$$ | 4 | 2 | $$(-1.41, 0, 0, 1.41)$$ |
| $$(20, 40, 40, 60)$$ | 40 | 200 | $$(-1.41, 0, 0, 1.41)$$ |

Table: 输入放大 10 倍，LayerNorm 的输出不变

**说明**：

- 两个输入方向相同、大小差 10 倍，归一化之后是同一个向量。主干上的数值长到多大，子层读到的都是这个尺度。
- 不归一化的话，attention 的分数 $$q \cdot k$$ 是两个向量的内积，$$q$$、$$k$$ 各放大 10 倍，分数放大 100 倍。三个分数 $$(0.2, 0.1, 0.3)$$ 的 softmax 是 $$(0.33, 0.30, 0.37)$$；放大 100 倍变成 $$(20, 10, 30)$$，softmax 是 $$(0.00, 0.00, 1.00)$$，权重全压在一个 token 上。这是[第六章第 4 节](#4-为什么除以-d)那个问题的另一个来源。

**LayerNorm 是每个 token 自己归一化，不跨 token，也不跨 batch。** 这是它和 CNN 里常用的 BatchNorm 的区别。下图是同一个 batch 里的 3 个 token，每个是 4 维向量：

![LayerNorm 与 BatchNorm 求均值和方差的范围](/img/in-post/transformer-01-layernorm-vs-batchnorm.svg)

**说明**：

- **LayerNorm 按行算**：token A 的均值和方差只用它自己的 4 个数，输出 $$(-1.41, 0, 0, 1.41)$$ 和同一批里别的 token 无关。
- **BatchNorm 按列算**：第 0 维的均值和方差用的是 A、B、C 三个 token 在这一维上的 2、4、6。把 B、C 换成 $$(2, 2, 2, 2)$$ 和 $$(2, 6, 6, 10)$$，A 的输出从 $$(-1.22, 0, 0, 1.22)$$ 变成 $$(0, 0, 0, 0)$$；LayerNorm 的输出仍是 $$(-1.41, 0, 0, 1.41)$$。
- **变长序列上的差别**：一个 batch 里的句子长短不一，推理时可能只有一句话，decode 的每一步只送进 1 个 token。BatchNorm 的统计量随这些情况变化，凑不出一批时只能改用训练时存下的平均值。LayerNorm 在训练和推理、任何 batch 大小和句长下都是同一种算法。

**Llama 把 LayerNorm 换成 RMSNorm，作用相同。** RMSNorm 不减均值，只除以均方根（root mean square，各元素平方的平均再开方），也没有 $$\beta$$：

$$
\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2}, \qquad y = \gamma \odot \frac{x}{\text{RMS}(x)}
$$

对同一个 $$x = (2, 4, 4, 6)$$：平方的平均是 $$(4 + 16 + 16 + 36) / 4 = 18$$，$$\text{RMS} = \sqrt{18} = 4.24$$，输出 $$(0.47, 0.94, 0.94, 1.41)$$（$$\gamma$$ 取全 1）。输入放大 10 倍，RMS 也放大 10 倍，输出不变，统一尺度的作用和 LayerNorm 一样。它比 LayerNorm 少算一次均值，少一组 $$\beta$$ 参数（[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)）。

### 3. pre-norm 与 post-norm

LayerNorm 可以放在「+」之后，也可以放在「+」之前：

| 名字 | 一个子层的公式 | LayerNorm 作用在哪 | 谁在用 |
|---|---|---|---|
| post-norm | $$x \leftarrow \text{LN}(x + \text{Sublayer}(x))$$ | 相加之后的主干 | 2017 年原论文、d2l 10.7 |
| pre-norm | $$x \leftarrow x + \text{Sublayer}(\text{LN}(x))$$ | 只作用在送进子层的那一份，主干不动 | GPT-2 及之后几乎所有大模型 |

Table: post-norm 与 pre-norm 的公式和用法

```mermaid
%% 图：post-norm 与 pre-norm 的一个子层：post-norm 在相加之后归一化，主干上每个子层都过一次 LayerNorm；pre-norm 只归一化送进子层的那一份，主干 x 原样通到相加
flowchart TB
    subgraph POST["post-norm（2017 原论文）"]
        direction TB
        PX["x"] --> PS["子层"]
        PS --> PA(("+"))
        PX -. "残差" .-> PA
        PA --> PL["LayerNorm"]
        PL --> PY["下一个子层的 x"]
    end
    subgraph PRE["pre-norm（GPT-2 起）"]
        direction TB
        QX["x"] --> QL["LayerNorm"]
        QL --> QS["子层"]
        QS --> QA(("+"))
        QX -. "残差" .-> QA
        QA --> QY["下一个子层的 x"]
    end
```

用上一节的 $$x = (2, 4, 4, 6)$$ 走一个子层。假设两种放法下子层算出的修正量都是 $$f = (1, -1, 1, -1)$$，LayerNorm 的 $$\gamma = 1$$、$$\beta = 0$$：

| 放法 | 相加的结果 $$x + f$$ | 写回主干的值 | 主干上发生了什么 |
|---|---|---|---|
| pre-norm | (3, 3, 5, 5) | (3, 3, 5, 5) | 原来的 $$x$$ 还在，只是多加了 $$f$$ |
| post-norm | (3, 3, 5, 5) | (−1, −1, 1, 1) | 相加的结果又被减均值 4、除标准差 1，$$x$$ 原来的数值大小没有留下 |

Table: 同一个 x 和同一个修正量，两种放法写回主干的值

![连续三个子层的主干。上：post-norm，主干上每个「+」后面都有一个 LayerNorm，梯度从输出传回输入要穿过 3 次 LayerNorm。下：pre-norm，LayerNorm 在分出去送进子层的支路上，主干上只有 3 个「+」，最后补一次 ln_f；梯度传回输入只过 ln_f 这一次归一化](/img/in-post/transformer-01-pre-norm-vs-post-norm-trunk.svg)

**说明**：

- post-norm 的主干上，每个子层后面都有一次 LayerNorm。GPT-2 small 有 24 个子层，换成 post-norm，从输出传回来的梯度要穿过 24 次归一化，每次都按当时的标准差重新缩放一遍。层数深了以后训练容易发散，要靠 warmup 和小学习率才稳得住（Xiong 等，2020）。
- pre-norm 的主干上只有一连串「+」。加法把梯度原样传回去（$$\partial (x + f)/\partial x$$ 里有一项恒为 1），所以梯度过了最后的 `ln_f` 之后，有一条直通 embedding、不再经过任何归一化的路，层数再多也是这样。
- pre-norm 的代价是主干在 12 个 block 里没有被归一化过，数值越加越大。所以 12 个 block 之后要补一次 `ln_f`（第一章总览图里「最后一次 LayerNorm」那个框），再进 lm_head。

## 九、lm_head：把向量变成词表上的分数

### 1. 最后一次 LayerNorm 与 lm_head

最后一个 block 出来的 $$[T, 768]$$ 过 `ln_f`，再乘 **lm_head**（$$768 \times 50257$$）得到每个位置在词表上的 50257 个分数（logits），softmax 之后就是"下一个 token 是谁"的概率。

lm_head 是 language model head 的缩写。深度学习里习惯把一个模型分成两段：

- **主干**（backbone，也叫 body）：前面的绝大部分层，把输入变成向量表示，不管后面拿这些向量做什么任务。GPT-2 的主干是两张 embedding 表加 12 个 block，代码里是 `transformer` 这个属性。
- **head**（头）：接在主干最后的一两层，把主干输出的向量变成某个任务要的结果。

名字来自把模型比作身体：结构图通常输入在下、输出在上，主干是躯干，接在最上面的一小段是头。这样分是因为主干可以复用：训练一次，换一个 head 就做另一个任务。三个常用库里的例子：

| 类 | 主干 | head | head 的输出 |
|---|---|---|---|
| Hugging Face `GPT2LMHeadModel` | `transformer`（`GPT2Model`） | `lm_head`：768 × 50257 的线性层 | 下一个 token 在词表上的分数 |
| Hugging Face `BertForSequenceClassification` | `bert`（`BertModel`） | `classifier`：768 × 类别数的线性层 | 每个类别的分数 |
| torchvision `FasterRCNN`（目标检测） | `backbone`（如 ResNet-50） | `rpn.head`、`roi_heads` | 候选框，每个框的类别和位置 |

Table: 三个常用模型类里的主干与 head

Hugging Face 文档对前两个类的描述分别是「with a language modeling head on top」和「with a sequence classification/regression head on top」。lm_head 就是做语言模型这个任务的 head。

形状是 $$[T, 768] \times [768, 50257] = [T, 50257]$$。第 $$v$$ 个分数是最后的向量 $$h$$ 与 lm_head 第 $$v$$ 列的内积：lm_head 的每一列代表一个词，$$h$$ 和哪个词的方向越接近，那个词的分数越高。

### 2. 每一行分数预测的是哪个 token

$$[T, 50257]$$ 的 $$T$$ 行预测的不是同一个 token。输入 The cat sat（$$T = 3$$）时，三行分别是：

![输入 The cat sat 时 lm_head 输出的三行分数：位置 0 只读得到 The，这一行给第 2 个 token 打分；位置 1 读得到 The、cat，给第 3 个 token 打分；位置 2 读得到全部三个 token，给第 4 个 token 打分。训练时语料是 The cat sat on，三行的答案分别是 cat、sat、on，三行都用；推理时前两行不用，只取最后一行做 softmax](/img/in-post/transformer-01-logits-rows-train-vs-infer.svg)

**说明**：

- **第 $$i$$ 行是「读完前 $$i + 1$$ 个 token 之后，下一个 token 是谁」的分数。** 它由位置 $$i$$ 的最终向量乘 lm_head 得到，causal mask 让这个向量只含 token $$0..i$$ 的信息（[第六章第 5 节](#5-为什么-mask只能看左边)）。
- **训练时 $$T$$ 行都用。** 每一行的正确答案就是语料里紧跟着的那个 token，一次前向得到 $$T$$ 个 loss（[《一个 token 的旅程》的「Teacher forcing」一节](/transformer-token-journey-training-and-inference.html#4-teacher-forcinglogits--t-个-loss)）。
- **推理时只取最后一行。** 前 $$T - 1$$ 行预测的 token 已经写在 prompt 里，不需要再预测；只有最后一行预测的是还没有的那个 token，对它做 softmax 再选出下一个 token。
- **前几行的预测可以和 prompt 里实际的 token 不一样。** 位置 0 只读得到 The，它给出的概率最高的词未必是 cat。这不影响结果：每个位置的输入始终是给定的 token，位置 1 读到的是 cat 的向量，与位置 0 那一行预测了什么无关；模型的预测只有最后一行的会被接到序列后面。
- **前面的位置没有白算。** 最后一个位置在每个 block 的 attention 里都要读前面各位置的向量（[第八章第 1 节](#1-残差流)的图），没有它们就没有最后一行。推理时用不上的只是前面位置各自的那一行分数。
- **所以推理时可以只对最后一个位置乘 lm_head。** nanoGPT 的推理分支写的是 `self.lm_head(x[:, [-1], :])`，输出 $$[1, 50257]$$，省掉前 $$T - 1$$ 行各一次 $$768 \times 50257$$ 的乘法（[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)）。block 里的计算省不掉，$$T$$ 个位置都要算。
- **生成第二个新 token 起，送进模型的可以只有 1 个 token。** 前面位置在每一层的 K、V 已经存进 KV cache，新 token 直接读；这时整条前向的形状是 $$[1, 768]$$，输出只有一行（[《一个 token 的旅程》的「KV cache」一节](/transformer-token-journey-training-and-inference.html#5-kv-cache为什么旧-token-不用重算)）。

### 3. 与 embedding 表共享权重

GPT-2 的 lm_head 直接**复用 embedding 表的转置**（tie weights）：查表是"编号 → 向量"，lm_head 是"向量 → 每个编号的分数"，用同一张表做两件事既省了 3860 万参数，又让"输入端相近的词在输出端也相近"。大模型（Llama-3-70B）通常不共享，因为 embedding 那点参数相对总量已经不重要（[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)）。

共享之后，"第 $$v$$ 个词的分数"就是 $$h$$ 与 embedding 表第 $$v$$ 行的内积，$$\text{logits} = h \, W_{\text{te}}^\top$$。用一张 3 个词、2 维的表手算：

| 词 | embedding 表里的行 | 与 $$h = (2, 1)$$ 的内积（logit） | softmax 后的概率 |
|---|---|---:|---:|
| cat | (1, 0) | 2.0 | 0.39 |
| dog | (0.8, 0.6) | 2.2 | 0.47 |
| mat | (0, 1) | 1.0 | 0.14 |

Table: 共享权重的 lm_head：logit 是最后的向量与每个词的 embedding 行的内积

模型要预测 dog，就得把最后的 $$h$$ 推到 dog 那一行的方向上。输入端把 dog 查成 $$(0.8, 0.6)$$，输出端用的是同一个 $$(0.8, 0.6)$$。

> [!NOTE] Java 经验参照：权重共享是两个字段引用同一个对象
> 共享不是把表复制一份再保持同步，而是两个字段指向同一个数组对象：nanoGPT 里是一句 `self.transformer.wte.weight = self.lm_head.weight`，此后内存里只有一份 50257 × 768 的参数。与 Java 里两个引用指向同一个 `float[][]` 一样，通过任何一边改，另一边看到的都是改后的值——训练时从输入端查表和从输出端打分传回来的两份梯度加在同一个张量上。不同的一点在存盘：`state_dict` 里它有两个键（`transformer.wte.weight` 与 `lm_head.weight`），数参数时只算一次。

## 十、把它们叠起来

### 1. 一个 block

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：一个 Transformer block 的数据流：残差流 x 进入，先 LayerNorm → 多头 causal self-attention → 加回 x，再 LayerNorm → FFN（768 → 3072 → GELU → 768）→ 加回 x；两条虚线是残差，输出形状与输入相同
flowchart TB
    X["x　[T, 768]　残差流"] --> LN1["LayerNorm"]
    LN1 --> ATT["<b>多头 causal self-attention</b><br/>12 头 × 64 维 → 拼接 → $$W_O$$"]
    ATT --> ADD1(("+"))
    X -. "残差" .-> ADD1
    ADD1 --> H["x'　[T, 768]"]
    H --> LN2["LayerNorm"]
    LN2 --> FFN["FFN：768 → 3072 → GELU → 768"]
    FFN --> ADD2(("+"))
    H -. "残差" .-> ADD2
    ADD2 --> Y["下一个 block 的 x　[T, 768]"]
```

这个图就是 nanoGPT `Block.forward` 的两行代码（[《手搓 GPT（上）：nanoGPT model.py 逐行解析》的「`MLP` 与 `Block`」一章](/nanogpt-model-py-line-by-line.html#四mlp-与-block)逐行讲）：

```python title='nanoGPT Block.forward 的两行'
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))
```

12 个这样的 block 串起来，各有自己的参数（$$12 \times 7.09$$M）。"层数"（`n_layer`）指的就是 block 的个数。

### 2. GPT-2 small 的 1.24 亿参数

把全文的部件加起来，就是 GPT-2 small 的参数量：

| 部件 | 形状 | 参数量 |
|---|---|---:|
| token embedding `wte` | 50257 × 768 | 38,597,376 |
| 位置 embedding `wpe` | 1024 × 768 | 786,432 |
| 每层 attention（$$W_Q, W_K, W_V$$ 合成一个 768 × 2304，加 $$W_O$$，各带 bias） | 768 × 2304 + 2304 + 768 × 768 + 768 | 2,362,368 |
| 每层 FFN | 768 × 3072 + 3072 + 3072 × 768 + 768 | 4,722,432 |
| 每层两个 LayerNorm | 2 × (768 + 768) | 3,072 |
| 一层合计 | | 7,087,872 |
| 12 层 | | 85,054,464 |
| `ln_f` | 768 + 768 | 1,536 |
| lm_head | 与 `wte` 共享 | 0 |
| **总计** | | **124,439,808** |

Table: GPT-2 small 的参数量逐项：embedding 占 31.6%，FFN 占每层的 66.6%

**说明**：

- embedding 在这个小模型里占了将近三分之一。模型越大，这一项占比越小：Llama-3-8B 是 13%，70B 是 1.5%。
- 12 层里三分之二的参数在 FFN。
- nanoGPT 的 `model.get_num_params()` 打印的是 123.65M，因为它默认不计 `wpe`（[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)）。
- 同一套算法用到 Llama 上，见[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)。

## 十一、本文小结

- 第一章先画出 GPT-2 small 的 decoder-only 总览；第二、三章回到为机器翻译设计的原始 encoder-decoder，说明 encoder、decoder、cross-attention 与三条路线的来历。
- GPT-2 是本系列拆解 decoder-only 的实践基线，不代表 Transformer 从一开始就是 decoder-only，也不表示 encoder-decoder 只能在 decoder 侧产生训练目标。
- 一个 decoder-only Transformer 只有**六种部件**：token embedding、位置 embedding、attention、FFN、残差 + LayerNorm、lm_head；从头到尾每个方框的输入输出都是 $$[T, d]$$ 的向量，所以能一层层叠。
- **attention 是唯一让 token 之间交流的地方**：每个 token 用 query 与所有 key 打分（$$QK^T$$），除 $$\sqrt{d}$$ 防止 softmax 饱和，mask 禁止看未来，softmax 得权重，加权求和 value。$$d = 4$$、$$T = 3$$ 的六步手算与 PyTorch 对拍差 $$6 \times 10^{-8}$$；GPT-2 真实的头学出了"看上一个词"与"it 指回 cat"。
- attention **不知道顺序**（换序实验：输出只是跟着换位置），所以必须另加位置信息：GPT-2 查一张位置表，Llama 用 RoPE 转角度。
- **FFN 是每个 token 各自过的两层小网络**，提供非线性，占一层参数的三分之二，知识主要存在这里。
- 沿残差流看，attention 往一个 token 的向量里加别的 token 的信息，FFN 加参数里存的信息；lm_head 输出 $$T$$ 行分数，训练用全部行，推理只取最后一行，前面的位置通过 attention 被最后一个位置读到。
- **残差流**让 24 次修正能训得动，**LayerNorm** 让每个子层看到同一尺度的输入；现代模型用 pre-norm，代价是末尾多一次 `ln_f`。
- GPT-2 small：12 层 × 7.09M + embedding 38.6M + 位置表 0.79M = **1.244 亿**，lm_head 与 embedding 共享。
- 原始 Transformer 是 encoder-decoder；GPT 去掉 encoder 与 cross-attention，把"要参考的内容"拼进输入用 self-attention 看。decoder-only 的统一生成目标与接口是常见的解释之一，不是唯一答案。

配套脚本 `attention_by_hand.py`（[ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)）打印本文六步手算的每一个中间矩阵、对拍 PyTorch、做换序实验、测 $$\sqrt{d}$$ 表；`tools/gen_gpt2_attention_heatmap.py` 生成第六章那张 GPT-2 真实 attention 图。

本篇画的是静态的结构。[《一个 token 的旅程》](/transformer-token-journey-training-and-inference.html)让数据流过这些方框：训练时一句话的 $$T$$ 个位置怎么同时算出 $$T$$ 个 loss、反向传播沿哪条路走回来；推理时 prefill 与 decode 有什么不同、KV cache 为什么能让每一步只算一个 token。

## 十二、自测

1. 原始 Transformer decoder 的 cross-attention 中，Q、K、V 分别来自哪里？GPT-2 为什么没有这一子层？

   <details markdown="1"><summary>答案</summary>

   Q 来自 decoder 当前表示，K、V 来自 encoder 输出；GPT-2 没有单独的源序列 encoder，于是也没有 cross-attention，参考内容直接放进 causal self-attention 的输入上下文。
   </details>

2. encoder 的双向 self-attention 与 decoder 的 causal self-attention 分别允许一个位置看到哪些 token？为什么生成目标序列时需要 causal mask？

   <details markdown="1"><summary>答案</summary>

   encoder 位置可以看源句中的前后位置；decoder 位置只能看目标序列中它左侧的已知 token。causal mask 避免训练预测位置时偷看未来目标 token，使生成时的可见信息与逐步解码一致。
   </details>

3. 一个 block 的输入是 $$[T, d]$$，输出是什么形状？为什么必须相同？

   <details markdown="1"><summary>答案</summary>

   也是 $$[T, d]$$。两个原因：残差连接要把子层输出**加回**输入，形状不同加不了；形状不变才能把任意多个 block 串起来，且 lm_head 只需要处理一种形状。见[第八章](#八残差连接与-layernorm让几十层能训)、[第十章](#十把它们叠起来)。
   </details>

4. GPT-2 的一层里，为什么 FFN 占参数的三分之二，而不是 attention？Llama-3-8B 的这个比例是多少？

   <details markdown="1"><summary>答案</summary>

   GPT-2：attention 四个 $$d \times d$$ 矩阵共 $$4d^2$$；FFN 是 $$d \times 4d$$ 加 $$4d \times d$$ 共 $$8d^2$$，占 $$8 / 12$$，即三分之二。attention 本身（打分、softmax、加权求和）没有参数，参数只在投影矩阵里。

   Llama-3-8B 的矩阵形状不同，比例也不同：attention 是 $$2 \times 4096 \times 4096 + 2 \times 4096 \times 1024 \approx 41.9$$M，FFN 是 $$3 \times 4096 \times 14336 \approx 176.2$$M，FFN 约占 80%。各模型的比例不一样，FFN 占大头这一点相同。见[第六章第 7 节](#7-这一子层的参数)、[第七章第 3 节](#3-ffn-占一层参数的三分之二)。
   </details>

5. GPT-2 的上下文上限是 1024 个 token，这个限制来自哪个部件？Llama 用 RoPE，没有这个部件，它的上下文可以无限长吗？

   <details markdown="1"><summary>答案</summary>

   来自位置 embedding 表：它的行数就是训练前定下的上下文长度（`n_positions` = 1024），上限写死在参数里，第 1025 个位置没有训练过的向量，要加长只能扩表再训。

   不能。Llama 用 RoPE，位置是一个现算的角度，任何位置都算得出来，参数里没有上限。但还有三种限制：模型只见过训练长度以内的位置差（Llama-3-8B 训练时每段最长 8K 个 token，它标称的上下文长度就是这个数），超过之后效果没有保证；attention 的算量随 $$T^2$$ 增长；KV cache 的显存随 $$T$$ 线性增长。[《现代 LLM 结构（03）：位置编码与外推》](/positional-encoding-and-long-context.html)讲怎样把训练长度之外的位置用起来。见[第五章第 2 节](#2-两种给位置的方法)。
   </details>

6. 原始 Transformer 的 decoder 有三个子层，GPT 只有两个，少了哪个？它的功能在 GPT 里由什么代替？

   <details markdown="1"><summary>答案</summary>

   少了 cross-attention（读 encoder 输出的那个）。GPT 把要参考的内容直接拼在输入前面（prompt），由 causal self-attention 去看——见[第二章的 cross-attention 说明](#cross-attention-去哪了)。
   </details>

7. 对 $$x = (1, 1, 3, 3)$$ 做 LayerNorm（$$\gamma$$ 全 1、$$\beta$$ 全 0，忽略 $$\epsilon$$），结果是什么？把 $$x$$ 换成 $$(10, 10, 30, 30)$$ 呢？

   <details markdown="1"><summary>答案</summary>

   $$\mu = 2$$，减均值得 $$(-1, -1, 1, 1)$$，方差 1，结果 $$(-1, -1, 1, 1)$$。$$(10, 10, 30, 30)$$ 的均值 20、方差 100，结果也是 $$(-1, -1, 1, 1)$$：LayerNorm 只保留一个 token 内各维的相对大小，整体放大多少倍都看不出来。见[第八章第 2 节](#2-layernorm-做什么)。
   </details>

8. 第六章第 6 节的两头手算里，头 1 给 t2 的权重为什么恰好是 $$(1/3, 1/3, 1/3)$$？两个头拼起来的输出为什么不等于单头的输出？

   <details markdown="1"><summary>答案</summary>

   t2 在头 1 上的 query 是 $$(0, 0)$$，与任何 key 的内积都是 0，三个分数相同，softmax 后平均分配。多头时每个头在自己的 2 维上单独做 softmax，得到的是另一组权重；单头是在 4 维上一起打分、只做一次 softmax，所以结果不同——多头不是单头计算的拆分。见[第六章第 6 节](#6-多头12-个头各看各的)。
   </details>

[^q0]: 六种部件：**embedding 查表**（编号 → 向量，否则编号只是任意整数）；**位置信息**（attention 是集合运算，不加它分不清词序）；**attention**（唯一让 token 互相看的地方：$$\text{softmax}(QK^T/\sqrt d + M)V$$，去掉它每个 token 只能看自己）；**FFN**（逐 token 的非线性变换，去掉它整个模型是线性的、存不了知识）；**残差 + LayerNorm**（去掉残差深了训不动，去掉 LayerNorm 残差流尺度失控）；最后 **lm_head** 把向量变成词表上的分数。详见[第四](#四token-embedding把编号变成向量)至[第九章](#九lm_head把向量变成词表上的分数)。

[^heads]: Michel, Levy & Neubig, *Are Sixteen Heads Really Better than One?* (NeurIPS 2019)：训好的 BERT / 机器翻译模型里，很多层在推理时只留一个头，效果几乎不变；Voita 等人同年的工作把 Transformer 翻译模型 48 个 encoder 头剪到 10 个，BLEU（bilingual evaluation understudy，机器翻译常用的自动评分指标） 只掉 0.15。
