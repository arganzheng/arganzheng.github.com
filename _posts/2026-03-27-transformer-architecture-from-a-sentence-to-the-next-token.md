---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（01）：Transformer 长什么样——从一句话到下一个 token"
subtitle: "From the Original Transformer to the GPT-2 Decoder-only Stack"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
date: 2026-03-27
updated: 2026-12-29
---

> **本篇在系列中的位置。** 《Transformer 原理与实现》系列的第一篇，讲静态结构：逐个打开 GPT-2 的部件，再拼成整个模型，最后回头看它从哪里来。[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)和[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)让一个 token 在这张图上动起来，[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)再把它写成代码；[《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)最后看训好的部件实际在做什么。完整地图见[总纲](/transformer-and-llm-structure-implementation-and-evolution.html)。

把 "The cat sat" 三个词交给 GPT-2，它会给出下一个词的概率：on 可能是多少，mat 可能是多少。本文讲中间的计算。

办法是一次只看一个部件：它解决什么问题，里面的数怎么算。全篇跟着同一句话 The cat sat 走，用一个每个 token 只有 4 个数的玩具模型手算，再用 GPT-2 small 的真实数字对照。到第八章，玩具模型的部件凑齐，这三个词会从编号一路算到概率。

读这一篇需要会矩阵乘法、内积和 softmax，在[《算法工程师的数学（01）：向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html)、[《算法工程师的数学（02）：内积、范数与余弦相似度》](/inner-product-norms-and-cosine-similarity.html)和[《算法工程师的数学（05）：从最大似然到交叉熵》](/from-maximum-likelihood-to-cross-entropy.html)里讲过。

本篇要回答的核心问题是：

> **GPT-2 里，一个 token 的编号要经过哪些运算，才变成下一个 token 的概率分布？少了其中任何一个部件会怎样？[^q0]**

## 一、总览：从一句话到下一个 token

本文先讲部件，后讲历史。第二至七章每章打开一个部件，后一个部件都是为了补上前一个没解决的问题；第八章把它们拼成 GPT-2 small；第九章再回到 2017 年的论文，那时图里的每个框都已经讲过。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：逐个打开六种部件，每个部件补上前一个留下的问题，拼成 GPT-2 small，再回头看它从哪里来
flowchart TB
    subgraph PART["六种部件（第二至七章）"]
        direction TB
        C2["<b>token embedding（第二章）</b><br/>• 查表：编号 → 向量<br/>• 等价于 one-hot 乘矩阵"]
        C3["<b>attention 子层（第三章）</b><br/>• Q、K、V 与 d = 4 的六步手算<br/>• 除以 √d、causal mask、多头"]
        C4["<b>位置 embedding（第四章）</b><br/>• 换序实验：输出只跟着换位置<br/>• 查位置表与 RoPE"]
        C5["<b>FFN 子层（第五章）</b><br/>• 从参数里取出知识，加进向量<br/>• 逐 token 的非线性变换<br/>• 占一层参数的三分之二"]
        C6["<b>残差连接与 LayerNorm（第六章）</b><br/>• 残差流：子层只往上加修正量<br/>• LayerNorm 统一尺度<br/>• pre-norm 与 post-norm"]
        C7["<b>lm_head（第七章）</b><br/>• 向量 → 每个词的分数<br/>• 训练用全部行，推理只取最后一行"]
        C2 -->|"向量里只有自己的信息"| C3
        C3 -->|"attention 分不出先后"| C4
        C4 -->|"只能取输入里已有的信息"| C5
        C5 -->|"两个子层要叠几十层"| C6
        C6 -->|"最后的向量要变成预测"| C7
    end
    C8["<b>把它们叠起来（第八章）</b><br/>• 一个 block 的数据流<br/>• The cat sat 从编号算到概率<br/>• GPT-2 small 的 1.24 亿参数"]
    C9["<b>这个结构从哪来（第九章）</b><br/>• 原始 Transformer 的 encoder-decoder<br/>• 三条路线与 decoder-only"]
    C7 -->|"部件齐了，拼成整个模型"| C8
    C8 -->|"用学过的部件回头看论文"| C9
    classDef part fill:#e3f2fd,stroke:#1565c0;
    classDef all fill:#e8f5e9,stroke:#2e7d32;
    classDef ori fill:#fdecea,stroke:#c62828;
    class C2,C3,C4,C5,C6,C7 part;
    class C8 all;
    class C9 ori;
```

**说明**：

- **token embedding**：按编号取表里的一行，把一个整数变成一个向量（[第二章](#二token-embedding把编号变成向量)）。
- **attention 子层**：每个 token 从左边的 token 那里取信息（[第三章](#三attention-子层让-token-互相看)）。
- **位置 embedding**：attention 分不出词的先后，位置要另外给（[第四章](#四位置-embedding告诉模型这是第几个-token)）。
- **FFN 子层**：attention 只能取输入里已有的信息，训练时学到的知识要从 FFN 的参数里取；每个 token 各自过一个两层小网络（[第五章](#五ffn-子层让每个-token-自己想一想)）。
- **残差连接与 LayerNorm**：让上面两个子层能叠几十层还训得动（[第六章](#六残差连接与-layernorm让几十层能训)）。
- **lm_head**：把最后的向量变成词表里每个词的分数（[第七章](#七lm_head把向量变成词表上的分数)）。
- **把它们叠起来**：先看一个 block，再用玩具模型完整算一遍，最后数 GPT-2 small 的参数（[第八章](#八把它们叠起来)）。
- **这个结构从哪来**：GPT-2 去掉了原始 Transformer 的哪一半，为什么（[第九章](#九这个结构从哪来原始-transformer-与三条路线)）。

### 1. 整个模型长什么样

一个语言模型做的事只有一件：**给定前面的 token，输出下一个 token 是词表里每一个词的概率**（[《算法工程师的数学（04）：概率入门——语言模型是一个条件分布》](/probability-basics-language-model-as-conditional-distribution.html)）。**token** 是分词器切出来的小段文字，可以先当成一个词；词表是全部 token 的清单，每个 token 有一个编号。模型的输入是一串编号，输出是一张长度为词表大小 $$V$$ 的概率表。下图是 GPT-2 small 从输入到输出的全貌：

![decoder-only Transformer 的整体结构（GPT-2 small 的数字）。左：数据自下而上流动——token 编号查 embedding 表得到 768 维向量、加位置 embedding、经过 12 个相同的 block、最后一次 LayerNorm、lm_head 投影到 50257 个词的分数、softmax 得到概率；一个 block 展开为 LayerNorm → 多头 causal self-attention → 残差相加 → LayerNorm → FFN → 残差相加。右：attention 子层的内部——输入 x 是左图 LayerNorm 的输出，同一个 x 乘 \\(W_Q\\)、\\(W_K\\)、\\(W_V\\) 得到 \\(Q\\)、\\(K\\)、\\(V\\)，\\(QK^\top/\sqrt{64}\\) 打分、加 causal mask、softmax 成权重、用权重对 \\(V\\) 加权求和，12 个头拼接后乘 \\(W_O\\)](/img/in-post/transformer-01-decoder-only-stack.svg)

图里的名词现在不用都懂，每个框后面都有一章。第一遍只看左半边，自下而上：

1. **编号变向量**：每个 token 从 embedding 表里取出 768 个数，再加上代表位置的 768 个数。
2. **过 12 个 block**：每个 block 做两件事，先用 attention 看别的 token，再用 FFN 各自加工。虚线是把结果加回原来的向量。
3. **向量变概率**：lm_head 给词表里的每个词打一个分，softmax 把分数变成概率。

右半边是 attention 子层的放大图，读完第三章再回来看。

看这张图时盯住形状。每个 token 一个向量，$$T$$ 个 token 就是 $$T$$ 行，写成 $$[T, d]$$，GPT-2 small 的 $$d = 768$$。从 embedding 到最后一个 block，形状一直是 $$[T, 768]$$，所以 block 能一个接一个地叠；只有 lm_head 把它变成 $$[T, V]$$。

### 2. 六种部件

| 部件 | 做什么 | 参数的形状 | 每次前向的输出 | 哪章展开 |
|---|---|---|---|---|
| token embedding | 编号 → 向量 | 一张 $$V \times d$$ 的表 | $$[T, d]$$ | [第二章](#二token-embedding把编号变成向量) |
| attention 子层 | 从左边的 token 取信息，加到自己的向量上 | 四个 $$d \times d$$ 的矩阵 | $$[T, d]$$，加回原来的向量 | [第三章](#三attention-子层让-token-互相看) |
| 位置 embedding | 告诉模型这是第几个 token | 一张 $$1024 \times d$$ 的表 | $$[T, d]$$，加到 token 的向量上 | [第四章](#四位置-embedding告诉模型这是第几个-token) |
| FFN 子层 | 从参数里取出训练时学到的知识，加到向量上；同时提供非线性变换 | 两个矩阵：$$d \times 4d$$ 与 $$4d \times d$$ | $$[T, d]$$，加回原来的向量 | [第五章](#五ffn-子层让每个-token-自己想一想) |
| 残差连接 + LayerNorm | 让几十层能训得动 | 残差没有参数；每个 LayerNorm 有两个长度为 $$d$$ 的向量 | $$[T, d]$$ | [第六章](#六残差连接与-layernorm让几十层能训) |
| lm_head | 向量 → 每个词的分数 | $$d \times V$$，与 token embedding 共用一张表 | $$[T, V]$$ | [第七章](#七lm_head把向量变成词表上的分数) |

Table: GPT-2 small 的六种部件：做什么、参数和输出是什么形状（$$V = 50257$$，$$d = 768$$）

六种部件里只有 attention 让 token 之间交流，其余五种都是每个 token 各算各的。可以把模型想成 $$T$$ 条平行的流水线，只在 attention 那一站互相传递信息。

这些部件在代码和权重文件里叫什么名字（`wte`、`c_attn`、`c_proj` 等），见[《手搓 GPT（上）》的「名字对照」一章](/nanogpt-model-py-line-by-line.html#十二名字对照nanogpthuggingface-gpt-2llama)。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 整个模型长什么样<br/>六种部件 |
| 二 | token embedding | 查表：编号 → 向量<br/>方向也有含义：相近的词、性别、单复数<br/>查表等价于 one-hot 乘矩阵<br/>玩具模型的 embedding 表 |
| 三 | attention 子层 | 为什么需要它：GPT-2 真实的 attention 图<br/>Q / K / V 三个投影<br/>d = 4 的六步手算，写成循环<br/>为什么除 √d、为什么 mask<br/>多头：怎么切、两个头的手算<br/>这一子层的四个参数矩阵 |
| 四 | 位置 embedding | attention 不知道顺序：换序实验、公式、与 RNN 对照<br/>两种给位置的方法：查位置表与 RoPE<br/>上下文能有多长 |
| 五 | FFN 子层 | 为什么 attention 之后还要它<br/>FFN 的结构：放大、非线性、压回<br/>知识主要存在 FFN 里：怎么存、怎么取、能存多少 |
| 六 | 残差连接与 LayerNorm | 残差流：attention 跨列读，FFN 只读本列<br/>LayerNorm 手算<br/>pre-norm 与 post-norm |
| 七 | lm_head | 最后一次 LayerNorm 与 lm_head<br/>每一行分数预测的是哪个 token<br/>与 embedding 表共享权重 |
| 八 | 把它们叠起来 | 一个 block 的数据流<br/>The cat sat 从编号算到概率<br/>GPT-2 small 的 1.24 亿参数 |
| 九 | 这个结构从哪来 | 原始 Transformer 与 cross-attention<br/>三条路线<br/>decoder-only 为什么成为主流 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 九道题 |

Table: 本文的章节安排

## 二、token embedding：把编号变成向量

### 1. 查表

模型看到的不是字，是 token 编号（[《算法工程师的数学（01）：向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html)）。GPT-2 的词表有 50257 个 token，"The cat sat on the" 被切成 `[464, 3797, 3332, 319, 262]`。送进模型的就是这 5 个整数（一个形状为 $$[T]$$ 的整数张量，这里 $$T = 5$$），不是向量。

从文字到向量要走两步，本章的「查表」只指第二步：

1. **文字 → 编号**，由分词器完成。它按 BPE（byte pair encoding，字节对编码：从单个字节开始，反复把最常相邻出现的两段合并成一段）的规则把字符串切成 token，再给出每个 token 在词表里的编号。这一步在模型之外，没有可训练参数。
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

> [!NOTE] 两张表的行号为什么能对上
> 不是建表时安排的，是训练的结果：
>
> 1. **先有词表。** 分词器先训练好，词表有多少行（50257）随之定下。
> 2. **建模型时，wte 只知道行数。** 配置里写 `vocab_size = 50257`，模型分配一张 50257 行的随机数表，这时第 464 行与 `"The"` 没有任何关系。
> 3. **训练把两者绑在一起。** 训练文本里每次出现 `"The"`，模型读到的编号都是 464，被取出、被更新的都是第 464 行。训练结束，它就成了 `"The"` 的向量。
>
> 所以权重和分词器必须成对使用。拿别的分词器配这份权重，程序不会报错，但取到的是别的 token 的向量，输出没有意义。往词表里加 token，`wte` 也要加行；新行是随机数，要再训练才有用。

> [!NOTE] 词前面的空格是 token 的一部分
> GPT-2 的分词器把词前面的空格并进这个词的 token，所以带不带空格是两个 token，在 `wte` 里也是两行：
>
> - `"The cat"` 切成 `"The"`（464）、`" cat"`（3797）。句子中间的词前面都有空格，cat 这个词对应的是 `" cat"`。
> - `"concatenate"` 切成 `"con"`、`"cat"`（9246）、`"en"`、`"ate"`。不带空格的 `"cat"` 出现在词的中间。
> - 句首的 `"The"` 是 464，句中的 `" the"` 是 262。

### 2. 方向也有含义

`wte` 里的 $$50257 \times 768$$ 个数都是训练出来的。训练之后，向量的方向带上了含义，可以从两方面看到。

#### 2.1 意思相近的词，方向接近

取 [GPT-2 公开权重](https://huggingface.co/openai-community/gpt2)里 `wte` 的几行，算它们与 `" cat"` 那一行的余弦相似度（方向越接近越大，最大为 1）：

| token | 编号 | 与 `" cat"`（3797）的编号差 | 与 `" cat"` 那一行的余弦相似度 |
|---|---:|---:|---:|
| `" cats"` | 11875 | 8078 | 0.69 |
| `" dog"` | 3290 | 507 | 0.55 |
| `" kitten"` | 42143 | 38346 | 0.50 |
| `" car"` | 1097 | 2700 | 0.38 |
| `"esc"` | 3798 | 1 | 0.20 |

Table: GPT-2 small 的 wte 里，几个 token 与 " cat" 的编号差和行向量余弦相似度

**说明**：

- 接近的是行里的 768 个数，不是行号。`"esc"` 的编号紧挨着 `" cat"`，相似度却最低；`" kitten"` 的编号隔了三万八千多，相似度是 0.50。
- 行号由分词器训练时的合并顺序决定，和意思无关。

#### 2.2 两行之差，对应一种含义

从 man 的向量走到 woman 的向量，要加上 woman − man 这个差。如果某个方向表示性别，king 走到 queen、father 走到 mother，加的应该是差不多的方向：

![同一种含义对应差不多的方向（二维示意）。左：man 到 woman、king 到 queen、father 到 mother 的三个箭头大致平行。右：cat 到 cats、dog 到 dogs 的两个箭头大致平行，和左边的方向几乎垂直](/img/in-post/transformer-01-embedding-directions.svg)

用同一份 GPT-2 权重算这几个差之间的余弦相似度，结果和图里画的一致：

| 两行的差 | 与 woman − man | 与 cats − cat |
|---|---:|---:|
| daughter − son | **0.56** | 0.04 |
| queen − king | **0.42** | 0.07 |
| mother − father | **0.40** | −0.02 |
| sister − brother | **0.39** | −0.01 |
| dogs − dog | 0.07 | **0.61** |
| cars − car | 0.03 | **0.45** |

Table: GPT-2 small 的 wte 里，几组向量之差的余弦相似度：性别一组、单复数一组

**说明**：

- 随便挑两对 token，差之间余弦相似度的绝对值平均只有 0.05 左右。表里同一组的 0.4～0.6 明显高出一截，不同组的接近 0，也就是几乎垂直：性别和单复数各占一个方向，互不干扰。
- 方向只是大致相同。取 king − man + woman，在 50257 行里找最接近的，第一名还是 king 自己（0.78），queen 排第二（0.71）。
- 后面每个子层做的事，都是在一个 token 的向量上加一个修正量。可以这么理解：**加一个修正量，就是把向量往某个含义的方向推一把。** 第三章的 attention 和第五章的 FFN 都会用到这个看法。

### 3. 查表等价于 one-hot 乘矩阵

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

这个等价关系说明 embedding 表就是一个线性层的权重，[第七章](#七lm_head把向量变成词表上的分数)的 `lm_head` 会把同一张表反过来用。

> [!NOTE] 真实实现不做这个乘法
> - 模型的输入始终是整数 464，不会先变成 50257 维的 one-hot 向量。取向量是按行号直接读，PyTorch 里写作 `wte.weight[464]`，`nn.Embedding` 做的就是这件事。
> - 真去乘的话，一个 token 要做 50257 × 768 ≈ 3860 万次乘法，其中只有 768 次乘的是 1，其余都乘 0。所以统计矩阵乘法的计算量时，embedding 不算在内。
> - 稀疏梯度、词向量如何学出相似度，见[《深度学习基础（09）：Embedding 与表示学习——从查表到句向量》](/embedding-and-representation-learning.html#embedding-table)。

### 4. 玩具模型的 embedding 表

后面几章用同一个玩具模型手算：词表只留 12 个词（$$V = 12$$），每个向量只有 4 个数（$$d = 4$$），这样每个词的分数都能写在图里。编号按字母顺序排，和词在句子里的先后无关；真实的 GPT-2 有 50257 个词，The、cat、sat 的编号是 464、3797、3332。表里的数是手挑的小整数，不是训练出来的；cat 与 dog、sat 与 ran、mat 与 rug 这样意思相近的词，挑的数也相近：

| 编号 | 词 | `wte` 的这一行 |
|---:|---|---|
| 0 | a | (1, 0, 1, 0) |
| 1 | cat | (0, 1, 0, 2) |
| 2 | dog | (0, 1, 0, 1) |
| 3 | fish | (0, 1, 1, 1) |
| 4 | is | (0, 0, 1, 1) |
| 5 | mat | (2, 0, 1, 1) |
| 6 | on | (2, 0, 1, 2) |
| 7 | ran | (1, 1, 0, 1) |
| 8 | rug | (1, 0, 1, 1) |
| 9 | sat | (1, 1, 0, 0) |
| 10 | The | (1, 0, 2, 0) |
| 11 | under | (1, 0, 0, 1) |

Table: 玩具模型的 embedding 表（V = 12、d = 4）

输入 The cat sat，编号是 `[10, 1, 9]`。依次取出第 10、1、9 行，按句子的顺序排好，得到一个 $$[3, 4]$$ 的矩阵：

$$
\begin{pmatrix} 1 & 0 & 2 & 0 \\ 0 & 1 & 0 & 2 \\ 1 & 1 & 0 & 0 \end{pmatrix}
\begin{matrix} \leftarrow \text{The（编号 10）} \\ \leftarrow \text{cat（编号 1）} \\ \leftarrow \text{sat（编号 9）} \end{matrix}
$$

查表得到的向量只取决于编号。不管前后是什么词，cat 查出来都是 (0, 1, 0, 2)。要让 cat 的向量知道前面是 The，得有一个能看别的 token 的部件，就是下一章的 attention。

## 三、Attention 子层：让 token 互相看

### 1. 为什么需要它

#### 1.1 同一个词，换个地方意思就变了

上一章查表得到的向量只取决于编号，可是同一个词放在不同的地方，意思不一样：

| 输入 | 查表得到的 tower 向量 | 这时 tower 应该表示 |
|---|---|---|
| a tower | 总是同一行 | 一座塔，又高又大 |
| the Eiffel tower | 总是同一行 | 埃菲尔铁塔：在巴黎，铁做的 |
| a miniature Eiffel tower | 总是同一行 | 埃菲尔铁塔的小模型，不再高大 |

Table: 同一个 tower，左边的词不同，意思不同，查表得到的向量却相同

要让向量跟着上文变，就得读左边的 token，算出一个修正量，加到 tower 的向量上，把它推向「埃菲尔铁塔」的方向。attention 子层算的就是这个修正量。

上文不一定在紧挨着的地方。看这句话：**The cat sat on the mat because it was tired.** 读到 "was" 时要预测下一个词是 "tired"，模型得知道 "it" 指的是 cat 而不是 mat：会累的是猫，不是垫子。cat 这个词在 7 个 token 之前。任何一个 token 单独看自己的向量都不够，它需要**看别的 token**，而且要知道该看谁、看多少。

attention 就是这个"看"的机制，对每个 token 做两步：

1. 算出它对左边每个 token（包括自己）的**关注权重**，一组和为 1 的数。
2. 按权重把那些 token 的向量加权平均，加到自己身上。

#### 1.2 GPT-2 里真实的权重表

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

#### 3.1 公式与要用的矩阵

把公式写出来只有一行：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d}} + M\right) V
$$

$$M$$ 是 mask（第 5 节）。这行公式里每个符号都对应下面六步里的一步。取 $$d = 4$$、三个 token（t0、t1、t2 依次是 The、cat、sat），投影矩阵用手写的小整数（让算出来的数能口算），$$W_V$$ 取单位矩阵（这样 $$V = x$$，加权求和后一眼能看出"混合了谁"）。先把四个矩阵摆出来，图里每一个数都能从它们口算出来。$$x$$ 的三行是 attention 读到的三个向量，由上一章的 embedding 加上位置、做过 LayerNorm 得到，这两步在第四章和第六章讲，这里先直接拿来用：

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

#### 3.2 六步

上面算 $$Q$$、$$K$$、$$V$$ 就是第 ① 步；后面五步全是在 $$Q$$、$$K$$、$$V$$ 上算：

![一个 attention 头的六步手算，\\(d=4\\)、\\(T=3\\)：① 输入 \\(x\\) 乘三个矩阵得到 \\(Q\\)、\\(K\\)、\\(V\\)；② \\(S=QK^\top\\) 得 \\(3\times3\\) 分数表；③ 除以 \\(\sqrt{4}=2\\)；④ causal mask 把右上角填成 \\(-\infty\\)；⑤ 逐行 softmax 得权重 \\(P\\)（每行和为 1，被 mask 的位置恰好为 0）；⑥ \\(out=PV\\)，\\(t_2\\) 那一行 \\(=0.27v_0+0.27v_1+0.45v_2=(0.73,0.73,0.27,0.27)\\)](/img/in-post/transformer-01-attention-by-hand.svg)

**说明**：

1. **投影**：$$Q = xW_Q$$、$$K = xW_K$$、$$V = xW_V$$（四个矩阵的值见图上方），三个都是 $$[3, 4]$$——每个 token 一行，三种角色各一份。
2. **打分** $$S = QK^T$$，形状 $$[3, 3]$$：$$S_{ij} = q_i \cdot k_j$$。第一行 $$(4, 0, 3)$$ 是 t0 的 query 与三个 key 的内积——t0 与自己对得最好（4），与 t1 完全不对（0）。这是[《算法工程师的数学（01）：向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html)说的"矩阵乘法的第三种看法：相似度表"。
   - 形状一定是 $$[T, T]$$：$$Q$$ 是 $$[T, d]$$，$$K^T$$ 是 $$[d, T]$$，乘出来每一对 token 一个分数。$$T = 1000$$ 时这张表是 1000 × 1000。
   - 行是提问的一方，列是被看的一方，表不对称：$$S_{02} = q_0 \cdot k_2 = 3$$，$$S_{20} = q_2 \cdot k_0 = 1$$。
   - Q 和 K 来自同一个序列，所以叫 **self-attention**（自注意力）。
3. **缩放**：除以 $$\sqrt{d} = 2$$，得 $$(2.0, 0.0, 1.5)$$。为什么要除，下一节。
4. **mask**：右上角（t0 看 t1、t2，t1 看 t2）填 $$-\infty$$。
5. **softmax**（[《算法工程师的数学（05）：从最大似然到交叉熵》](/from-maximum-likelihood-to-cross-entropy.html)）逐行：$$e^{-\infty} = 0$$，所以被 mask 的位置权重恰好为 0；t2 那一行 $$(0.5, 0.5, 1.0)$$ 变成 $$(0.27, 0.27, 0.45)$$——$$e^{1.0} / (e^{0.5} + e^{0.5} + e^{1.0}) = 2.72 / 6.02 = 0.45$$。每行和为 1。
6. **加权求和** $$\text{out} = PV$$：t2 的输出 $$= 0.27 \cdot v_0 + 0.27 \cdot v_1 + 0.45 \cdot v_2 = (0.73, 0.73, 0.27, 0.27)$$。t0 只能看自己，输出就是 $$v_0$$。

输出形状 $$[3, 4]$$ 与输入相同，所以它能被加回输入（第六章的残差），也能一层层叠。

每个量的形状：

| 量 | 形状 | 一行是什么 |
|---|---|---|
| $$Q$$、$$K$$、$$V$$ | $$[T, d]$$ | 一个 token 的 query / key / value |
| $$S = QK^\top / \sqrt d$$ | $$[T, d] \times [d, T] = [T, T]$$ | 一个 query 对全部 key 的分数 |
| $$P = \text{softmax}(S + M)$$ | $$[T, T]$$ | 一个 query 的注意力权重，和为 1 |
| $$\text{out} = PV$$ | $$[T, T] \times [T, d] = [T, d]$$ | 一个 token 混合了左边各 token 后的新向量 |

Table: attention 六步里每个量的形状

#### 3.3 写成代码

六步各占一行。结果与 PyTorch 的 `F.scaled_dot_product_attention(is_causal=True)` 对拍，最大差 $$6 \times 10^{-8}$$：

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

`F.scaled_dot_product_attention` 是 PyTorch 2.0 起的内置函数，把 ②–⑥ 合成一次调用；nanoGPT 的 `CausalSelfAttention.forward` 两条路径都有：有这个函数就调它，没有就按 ②–⑥ 手写，见[《手搓 GPT（上）：nanoGPT model.py 逐行解析》的「`CausalSelfAttention`」一章](/nanogpt-model-py-line-by-line.html#五causalselfattention48-行装下一整个-attention-子层)。

#### 3.4 写成循环：每一步沿哪一维求和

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

### 4. 为什么除以 √d

向量越长，点积的数值越大；数值太大，softmax 会把权重几乎全给一个 token，还学不动。除以 $$\sqrt{d}$$ 就是把数值拉回来。分三步看。

#### 4.1 点积有多大：典型大小是 √d

$$q \cdot k = q_1k_1 + \cdots + q_dk_d$$ 一共 $$d$$ 项，每项可能为正、也可能为负。用 $$d = 4$$ 手算：四项各为 $$+1$$ 或 $$-1$$，总和在 $$-4$$ 到 $$4$$ 之间；正负会抵消一部分，典型大小是 $$2 = \sqrt{4}$$，不是 4。

一般地，若每项独立、均值为 0、方差为 1，总和的方差是 $$d$$，标准差（可以先理解成「典型地离 0 有多远」）就是 $$\sqrt{d}$$（[《算法工程师的数学（04）：概率入门——语言模型是一个条件分布》](/probability-basics-language-model-as-conditional-distribution.html)用方差算过）。用随机向量实测：

| $$d$$ | $$q \cdot k$$ 的标准差 | $$\sqrt{d}$$ | 除以 $$\sqrt{d}$$ 后 |
|---|---:|---:|---:|
| 4 | 1.99 | 2.00 | 1.00 |
| 64 | 8.01 | 8.00 | 1.00 |
| 128 | 11.33 | 11.31 | 1.00 |
| 1024 | 32.01 | 32.00 | 1.00 |

Table: 随机 q、k 的点积标准差随 d 按 √d 增长；除以 √d 后回到 1

$$d = 128$$ 时，一个分数的典型大小是 11，两个分数相差 10 很平常。

#### 4.2 softmax 把差值变成倍数

softmax 先对每个分数取指数，再算各占几成。取指数之后，分数的**差**变成了权重的**倍数**：相差 10，权重就相差 $$e^{10} \approx 22026$$ 倍。

![softmax 把分数之差变成权重之比。上：分数 10 和 0 取指数得 22026 和 1，权重是 0.99995 和 0.00005，斜率 0.00005；除以根号 128 后分数是 0.88 和 0，取指数得 2.42 和 1，权重是 0.71 和 0.29，斜率 0.21。下：第一个 token 的权重随分数之差变化的曲线，差 0.88 处还陡，差 10 处已经平了](/img/in-post/transformer-01-softmax-saturation.svg)

除以 $$\sqrt{128} \approx 11.3$$ 之后，差值从 10 缩到 0.88，倍数从 22026 降到 2.4，两个 token 都还能贡献信息。

#### 4.3 权重全给一个 token，为什么不好

如果是训练出来的结果，把 0.999 的权重给最该看的 token 没有问题。问题出在训练刚开始时：

1. **给错了对象。** 参数还是随机的，哪个分数最高也是随机的，其他 token 的信息却几乎全被挡住。
2. **还改不过来。** 权重对分数的斜率是 $$p_1(1 - p_1)$$。图里不除时是 0.00005，分数变了权重几乎不动，传回来的梯度也约等于 0；除过之后是 0.21。这种状态叫 softmax **饱和**（[《算法工程师的数学（05）：从最大似然到交叉熵》](/from-maximum-likelihood-to-cross-entropy.html)）。

所以除以 $$\sqrt{d}$$ 不是要求权重平均，而是让训练从曲线还陡的地方开始。之后模型如果需要把权重集中到一个 token 上，可以把 $$W_Q$$、$$W_K$$ 的数值学大。原论文把这个版本叫 **scaled dot-product attention**，"scaled" 就是指这一步。

### 5. 为什么 mask：只能看左边

mask 把「看未来的 token」的分数设成 $$-\infty$$，softmax 后权重为 0。

**为什么禁止看未来**：模型的任务是**预测下一个 token**。算第 3 个位置的输出时如果能看到第 4 个 token，直接抄过来就是标准答案，什么都学不到。以 The cat sat on 为例：

| 位置 | 有 mask 时能看到 | 要预测 |
|---:|---|---|
| 0 | The | cat |
| 1 | The cat | sat |
| 2 | The cat sat | on |

Table: 训练时每个位置能看到什么、要预测什么

训练时这几个位置**同时**各预测自己的下一个 token（[《一个 token 的旅程（上）》的「Teacher forcing」一章](/transformer-token-journey-training.html#四teacher-forcinglogits--t-个-loss)）。有了 mask，每个位置只用左边的信息，和推理时「只有前文」的情形一致。这也是它叫 **causal**（因果）attention 的原因：只往一个方向看。

mask 只规定「谁在左边」，不告诉模型「谁在左边第几个」，这件事要靠下一章的位置 embedding。

> [!NOTE] 代码里的负无穷是怎么写的
> - **填 -inf**：`masked_fill(~mask, float("-inf"))`，本章代码和 nanoGPT 的手写路径都这么写。一行如果全被屏蔽，softmax 会得到 `nan`；causal mask 下每个 token 至少能看自己，不会出现。
> - **填该精度的最小值**：`torch.finfo(dtype).min`，FP16 是 −65504，BF16 和 FP32 约是 −3.4 × 10³⁸。Hugging Face Transformers 用这种写法。
> - **填 −1e9**：早期代码里常见。它超出 FP16 的范围，用 `masked_fill` 填进 FP16 的张量会直接报错。
> - **不填，直接跳过**：FlashAttention 这类实现知道右上角不用算，不建 mask 表，也不算那一半。

### 6. 多头：12 个头各看各的

#### 6.1 为什么要多个头

第 1 节那两张热力图来自同一层的两个头：一个看上一个词，一个看主语。一套 $$W_Q, W_K, W_V$$ 对每个 token 只算得出一组权重，同时要看上一个词、又要找主语，就只能折中。语言里的关系有很多种，所以让一层里有 $$h$$ 套独立的投影，各算一张自己的权重表，这就是**多头**（multi-head）。

#### 6.2 怎么切：切的是投影之后的结果

![GPT-2 small 的多头 attention。① x 的全部 768 维乘 768 × 768 的 \\(W_Q\\) 得到 Q，\\(W_Q\\) 的前 64 列算出 Q 的前 64 列，归头 0，K、V 同样；② 12 个头各用自己的 64 列做一遍六步，各有一张 [T, T] 的权重表和 [T, 64] 的输出；③ 12 段输出拼成 [T, 768]，乘 \\(W_O\\) 混合](/img/in-post/transformer-01-multi-head-overview.svg)

**说明**：

1. **投影，再切成 12 段。** 每段 $$d_h = 768 / 12 = 64$$ 列，一个头拿一段。看橙色：头 0 的 Q 是**整个** $$x$$ 乘 $$W_Q$$ 的前 64 列得到的。所以每个头都能读到输入的全部 768 维，不是只看其中 64 维。
2. **各算各的。** 每个头在自己的 64 列上做第 3 节的六步，缩放除的是每头的维度 $$\sqrt{d_h} = \sqrt{64}$$。
3. **拼接，再乘 $$W_O$$。** 12 个 $$[T, 64]$$ 拼回 $$[T, 768]$$，$$W_O$$（$$768 \times 768$$）把各头的结果混合起来。

代码里「切」就是改一下张量的形状，12 个头用一次矩阵乘法算完（[《算法工程师的数学（01）：向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html)）：

![多头 attention 的形状变化：Q [T, d] 先 reshape 成 [T, h, d_h]，再转置成 [h, T, d_h]，每个头拿到自己的 [T, d_h] 小矩阵各做一次 QKᵀ](/img/in-post/vectors-matrices-multi-head-reshape-transpose.svg)

#### 6.3 用两个头算一遍

用第 3 节的 $$Q$$、$$K$$、$$V$$，把 $$d = 4$$ 切成 $$h = 2$$ 个头，每头 2 列，缩放除以 $$\sqrt 2$$：

![d = 4 切成两个头的数值手算。Q、K、V 的前两列归头 0，后两列归头 1，各自打分、除以根号 2、加 mask、softmax、加权求和。sat 那一行用橙色：头 0 的权重是 0.25、0.25、0.50，输出 0.75、0.75；头 1 的权重是 0.33、0.33、0.33，输出 0.33、0.33；拼接后乘 \\(W_O\\)，得到 1.09、1.09、0.33、0.33](/img/in-post/transformer-01-multi-head-by-hand.svg)

跟着橙色的 sat 走一遍，两个头给出了两组不同的权重：

| sat 的 | 头 0（第 1–2 列） | 头 1（第 3–4 列） | 单头（4 列一起，第 3 节） |
|---|---|---|---|
| query | (1, 1) | (0, 0) | (1, 1, 0, 0) |
| 分数 ÷ 缩放 | (0.71, 0.71, 1.41) | (0, 0, 0) | (0.5, 0.5, 1.0) |
| 权重 | (0.25, 0.25, 0.50) | (0.33, 0.33, 0.33) | (0.27, 0.27, 0.45) |
| 输出 | (0.75, 0.75) | (0.33, 0.33) | (0.73, 0.73, 0.27, 0.27) |

Table: 把 d = 4 切成两个头：同一个 sat，两个头分出的权重不同

- **头 0** 偏向 sat 自己。
- **头 1** 里 sat 的 query 是零向量，三个分数全是 0，于是平均分给三个 token。
- **多头不是把单头的计算拆开做。** 每个头单独做一次 softmax，拼起来的 (0.75, 0.75, 0.33, 0.33) 和单头的输出不同。

#### 6.4 W_O 做什么：把各头的修正量加起来

拼起来的 4 个数里，前两个只来自头 0，后两个只来自头 1。乘 $$W_O$$ 之后，输出的第 1 个数是 $$0.752 \times 1 + 0.333 \times 1 = 1.085$$（图里写成 1.09），同时用到了两个头。

还可以换一种看法：把 $$W_O$$ 按行切成两块，前两行归头 0，后两行归头 1，各头用自己那块把 2 个数变回 4 个数，再相加：

$$
\underbrace{(0.75,\ 0.75) \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{pmatrix}}_{\text{头 0 的修正量 } (0.75,\ 0.75,\ 0,\ 0)}
+ \underbrace{(0.33,\ 0.33) \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{pmatrix}}_{\text{头 1 的修正量 } (0.33,\ 0.33,\ 0.33,\ 0.33)}
= (1.09,\ 1.09,\ 0.33,\ 0.33)
$$

**每个头各提一个修正量，全部加起来。** GPT-2 small 有 12 个头，就是 12 个 768 维的修正量相加，再加回这个 token 原来的向量：一个头加「前一个词是什么」，另一个头加「it 指的是 cat」。$$W_O$$ 里归某个头的那 64 行，决定这个头取来的内容写到哪个方向上。

#### 6.5 多头的代价

| 项目 | 和单头相比 | GPT-2 small 的数 |
|---|---|---|
| 打分、加权求和的算量 | 不变：$$h \times 2T^2 d_h = 2T^2 d$$ | $$12 \times 64 = 768$$，加起来一样宽 |
| $$W_Q, W_K, W_V$$ 的参数 | 不变：12 个 $$768 \times 64$$ 拼起来就是一个 $$768 \times 768$$ | 每层 $$3 \times 768^2 \approx 1.77$$M |
| $$W_O$$ | 多出来的。单头时 $$W_V W_O$$ 可以合并成一个矩阵 | 每层 $$768^2 \approx 0.59$$M 个参数，每个 token 约 1.2M FLOPs |
| 权重表 $$P$$ | 每层从一张 $$[T, T]$$ 变成 $$h$$ 张 | 12 层共 144 张，$$T = 1024$$ 时每张 1024 × 1024 |

Table: 多头和单头相比，多了什么、没多什么

权重表训练时占多少显存，见[《一个 token 的旅程（上）》的「为反向保存的东西」一节](/transformer-token-journey-training.html#3-为反向保存的东西激活值)。

> [!NOTE] 各个头会不会学成一样
> 没有机制保证它们不一样。12 套投影只是初始的随机数不同，训练时各自更新，「一个看上一个词、一个看主语」是训练出来的分工。分工也常常不充分：GPT-2 里有不少头几乎只看第一个 token；在 BERT 和翻译模型上，剪掉一层里的大部分头，效果只降一点[^heads]。多头给的是同时学多种关系的**容量**，用不用得上由训练决定。

> [!NOTE] 每头只有 64 维，够用吗
> 每个头只需要判断一种关系，64 维足够表达「是不是名词」「是不是上一个词」这类问题。GPT-2 从 small 到 15 亿参数的 XL，每头都是 64 维，加大的是头数与层数。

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

nanoGPT 把前三个矩阵拼成 `c_attn`（768 × 2304），把 $$W_O$$ 叫作 `c_proj`；参数表见第八章第 3 节。

Attention 本身没有参数：打分、softmax、加权求和都是固定运算，学习发生在四个投影矩阵里。

四个矩阵都是 $$d \times d$$，是 GPT-2 的取法，不是必须的。必须满足的只有三条：

1. $$W_Q, W_K, W_V$$ 的输入一侧是 $$d$$：它们读的是一个 token 的 $$d$$ 维向量。
2. $$W_O$$ 的输出一侧是 $$d$$：结果要加回这个向量（第六章的残差）。
3. 每个头的 Q 与 K 一样宽：两者要做点积。

另一侧的宽度由头数和每头的维度决定，不同的模型取法不同。

## 四、位置 embedding：告诉模型这是第几个 token

### 1. attention 不知道顺序

上一章的 attention 不知道 token 的顺序：它把输入当成一个集合，而不是一个序列。对它来说，「猫 追 狗」和「狗 追 猫」是同一个输入。下面先做实验，再看公式，最后和 RNN 对照。

#### 1.1 实验：换个顺序，输出变不变

仍用[上一章第 3 节](#3-六步手算d--4t--3)的三个 token，算同一个 attention，只是去掉 causal mask：

$$
\text{out} = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{4}}\right) V
$$

mask 规定每个 token 只能看左边，本身就用到了顺序；要看 attention 的计算自己分不分先后，得先把它拿掉。

先算 t0 这一个 token 的输出，它的 query 是 $$q_0 = (2, 0, 1, 0)$$。原顺序 t0、t1、t2 算一遍，打乱成 t2、t0、t1 再算一遍：

![换序实验里 t0 的输出算两遍。原顺序：query 对 t0、t1、t2 三个 key 的分数是 4、0、3，除以 2 得 2、0、1.5，softmax 得权重 0.57、0.08、0.35，加权求和得 0.92、0.43、0.57、0.08。打乱成 t2、t0、t1 后，同样三行换了先后，每行的数都没变，加起来的结果相同](/img/in-post/transformer-01-reorder-experiment.svg)

写成一行就是同样三项换了次序：

$$
\begin{aligned}
\text{原顺序：}\quad & 0.57\, v_0 + 0.08\, v_1 + 0.35\, v_2 = (0.92,\ 0.43,\ 0.57,\ 0.08) \\
\text{打乱后：}\quad & 0.35\, v_2 + 0.57\, v_0 + 0.08\, v_1 = (0.92,\ 0.43,\ 0.57,\ 0.08)
\end{aligned}
$$

t1、t2 照同样的步骤算，结果都一样：

| token | 对 t0、t1、t2 的权重 | 输出向量 | 原顺序时在 | 打乱后在 |
|---|---|---|---|---|
| t0 | (0.57, 0.08, 0.35) | (0.92, 0.43, 0.57, 0.08) | 位置 0 | 位置 1 |
| t1 | (0.08, 0.57, 0.35) | (0.43, 0.92, 0.08, 0.57) | 位置 1 | 位置 2 |
| t2 | (0.27, 0.27, 0.45) | (0.73, 0.73, 0.27, 0.27) | 位置 2 | 位置 0 |

Table: 打乱输入顺序，每个 token 的权重和输出向量都不变，只是跟着换了位置

语言的意思依赖顺序，所以位置信息必须**另外**给。

#### 1.2 从公式看：为什么分不出顺序

第 $$i$$ 个 token 的输出向量 $$o_i$$ 是所有 token 的 value 的加权和：

$$
o_i = \sum_{j} a_{ij}\, v_j, \qquad a_{ij} = \frac{\exp(q_i \cdot k_j / \sqrt{d})}{\sum_{m} \exp(q_i \cdot k_m / \sqrt{d})}
$$

1. **每一项都不含位置编号。** $$q_i$$ 只由第 $$i$$ 个 token 自己的向量算出，$$k_j$$、$$v_j$$ 只由第 $$j$$ 个 token 的向量算出。
2. **加法和先后无关。** token 换个顺序，加的还是那几项。

所以 $$o_i$$ 只取决于这个 token 是什么、句子里有哪些 token，不取决于它们排在第几位。这个性质叫**置换等变**（permutation equivariance）：输入换序，输出跟着换成同样的序，每个向量的值不变。FFN 和 LayerNorm 都是每个 token 各算各的，同样不看位置，所以不加位置信息、不加 mask 时，整个 Transformer 都分不出顺序。

> [!NOTE] 用矩阵写，同样的结论是一行推导
> $$X$$ 是 $$[T, d]$$ 的输入，每行一个 token。换序可以写成左乘一个置换矩阵 $$P$$：每行、每列只有一个 1，其余是 0，$$PX$$ 就是把 $$X$$ 的行重新排列。记 $$\text{Attention}(X) = \text{softmax}(QK^\top / \sqrt{d})\, V$$：
>
> $$
> \text{Attention}(PX) = \text{softmax}\!\left(\frac{PQ\,(PK)^\top}{\sqrt{d}}\right) PV = P\,\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) P^\top P\, V = P\,\text{Attention}(X)
> $$
>
> 1. **第一个等号**：$$Q = XW_Q$$、$$K = XW_K$$、$$V = XW_V$$ 都是 $$X$$ 右乘一个矩阵，$$X$$ 的行换了序，三者的行跟着换成同样的序，变成 $$PQ$$、$$PK$$、$$PV$$。
> 2. **第二个等号**：分数表从 $$QK^\top$$ 变成 $$P\,QK^\top P^\top$$，行和列按同一个顺序重排，表里的数没变。softmax 逐行做，一行里的数换了位置，每个数算出的权重不变，所以 softmax 之后仍是原来的权重表按同样的方式重排。
> 3. **第三个等号**：置换矩阵满足 $$P^\top P = I$$（换过去再换回来），中间两项消掉。

#### 1.3 对照：RNN 和 CNN 的顺序从哪里来

RNN 一次读一个 token，手里维护一个状态 $$h$$，每读一个就更新一次：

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

#### 2.1 方法一：再查一张表

GPT-2 有一张 $$1024 \times 768$$ 的表（`wpe`，word position embedding）。第 $$i$$ 个位置取第 $$i$$ 行，**逐元素加**到 token 向量上；第 0 个位置的 cat 和第 7 个位置的 cat 因此变成不同的向量，attention 就能区分它们。

这张表也是训练学出来的。表有几行，由训练前定下的上下文长度决定。

GPT-2 的 `n_positions = 1024`，所以表有 1024 行；行数和上下文长度是同一个数。这种做法的代价是上限被**写死在参数里**：第 1025 个位置没有训练过的表行，推理时不能直接超过 1024；想加长，只能扩表并训练新增行。

#### 2.2 方法二：不加向量，转角度

Llama 之后的模型用 RoPE（旋转位置编码）：不改输入向量，而是在 attention 算 $$q \cdot k$$ 之前，把 $$q$$、$$k$$ 按各自的位置旋转一个角度（[《算法工程师的数学（03）：正交与旋转、特征值与 <span class="inline-tip" data-tip="singular value decomposition：奇异值分解">SVD</span>》](/orthogonal-rotation-svd-and-low-rank.html)的正交矩阵），使得两者的内积只依赖**位置差**。它不需要那张表。本篇的玩具模型和 GPT-2 都用方法一，下面的 2 维例子把两种方法各算一遍。

#### 2.3 用同一个例子对比

用「猫 追 狗」「狗 追 猫」两句话把两种方法各走一遍。为了能口算，token 向量取二维：猫 = (2, 0)、追 = (0, 2)、狗 = (2, 1)；方法一的位置表取 4 行：位置 0 = (1, 0)、1 = (0, 1)、2 = (−1, 0)、3 = (0, −1)；方法二让每个位置转 30°（$$q$$、$$k$$ 直接取 token 向量本身，省掉 $$W_Q, W_K$$）：

![两种给位置的方法，用「猫追狗」「狗追猫」算一遍。左：方法一把位置表的一行加到 token 向量上，同一个「猫」在第 0 位是 (3, 0)、在第 2 位是 (1, 0)，两句话送进 attention 的向量不同。右：方法二不改向量，打分时把 k 相对 q 按位置差旋转——「狗」在「猫」右边两格时转 +60°、内积 0.27，在左边两格时转 −60°、内积 3.73，不加位置时内积是 4](/img/in-post/transformer-01-position-two-methods.svg)

| | 猫追狗 | 狗追猫 | 「猫追狗」整体后移一位（前面多一个 token） |
|---|---|---|---|
| 方法一：token 向量 + 位置表那一行 | 猫@0 = (3, 0)，追@1 = (0, 3)，狗@2 = (1, 1) | 狗@0 = (3, 1)，追@1 = (0, 3)，猫@2 = (1, 0) | 猫@1 = (2, 1)，追@2 = (−1, 2)，狗@3 = (2, 0) |
| 方法二：猫 看 狗 的分数 $$q \cdot k$$ | 狗在猫右边 2 格，$$k$$ 相对 $$q$$ 转 +60°：**0.27** | 狗在猫左边 2 格，转 −60°：**3.73** | 位置差仍是 +2：**0.27**（不变） |

Table: 两种方法在「猫追狗」「狗追猫」上的数字：方法一改的是向量本身，方法二改的是打分；不加位置时猫·狗 = 4，两句话分不出来

- **方法一**：同一个「猫」在第 0 位是 (3, 0)、第 2 位是 (1, 0)，两句话送进 attention 的已经是两组不同的向量，上一节的换序实验不再成立。但它记的是**绝对**位置——整句后移一位，三个向量全变了，"猫@1 和猫@0 是同一个词"要靠训练自己学会；位置表有几行就只认几个位置。
- **方法二**：向量不动，打分时 $$q$$ 按自己的位置 $$m$$ 转 $$m\theta$$、$$k$$ 按位置 $$n$$ 转 $$n\theta$$，两个旋转合起来等于只把 $$k$$ 相对 $$q$$ 转 $$(n - m)\theta$$（[《算法工程师的数学（03）：正交与旋转、特征值与 SVD》](/orthogonal-rotation-svd-and-low-rank.html)：$$R(a)^\top R(b) = R(b - a)$$），所以分数只和**相对**位置差有关：猫看"右边两格的狗"永远是 0.27、看"左边两格的狗"永远是 3.73，整句后移分数不变——词序进了分数，而且天然是相对的。真实模型里 $$d_h = 128$$ 维被分成 64 对，每一对像这里的二维平面一样各转一个角度，只是转速不同。

### 3. 上下文能有多长

位置表只覆盖训练过的行数，RoPE 按位置现算旋转角度，没有表行数这道硬上限。但用 RoPE 的模型上下文也不能无限长，限制来自另外三处：

1. **训练时见过多长。** 训练数据是一段一段送进模型的，每段的 token 数有一个上限，这个上限就是训练长度（[《一个 token 的旅程（下）》的「上下文长度」一章](/transformer-token-journey-inference.html#七上下文长度推理时序列能有多长)）。模型只见过训练长度以内的位置差。Llama-3-8B 用 8K 上下文训练，直接拿去处理 32K 的输入，程序能跑，效果没有保证。模型标称的上下文长度（8K、128K）指的是训练覆盖到的长度。
2. **算量。** attention 的算量和 $$T \times T$$ 权重表随 $$T^2$$ 增长（[第三章第 6 节](#6-多头12-个头各看各的)）。
3. **显存。** 推理时每个处理过的 token 都要留着它的 K、V（[《一个 token 的旅程（下）》的「KV cache」一章](/transformer-token-journey-inference.html#四kv-cache为什么旧-token-不用重算)），占用随 $$T$$ 线性增长。

| 限制 | GPT-2（位置表） | Llama-3-8B（RoPE） |
|---|---|---|
| 参数里写死的上限 | 有，表只有 1024 行 | 没有 |
| 训练覆盖的长度 | 1024 | 8192 |
| 算量与显存随长度增长 | 有 | 有 |

Table: 上下文长度的三种限制：RoPE 只去掉了第一种

### 4. 玩具模型的位置表

玩具模型用方法一。位置表取 4 行，最多能处理 4 个 token：

| 位置 | token | token 向量 | `wpe` 的这一行 | 相加 |
|---:|---|---|---|---|
| 0 | The | (1, 0, 2, 0) | (1, 0, 0, 0) | (2, 0, 2, 0) |
| 1 | cat | (0, 1, 0, 2) | (0, 1, 0, 0) | (0, 2, 0, 2) |
| 2 | sat | (1, 1, 0, 0) | (1, 1, 0, 0) | (2, 2, 0, 0) |
| 3 | | | (0, 0, 1, 0) | |

Table: The cat sat 的 token 向量加上位置表的一行

相加的结果做一次 LayerNorm，就是第三章手算 attention 时用的 t0、t1、t2。LayerNorm 怎么算，第六章讲。

## 五、FFN 子层：让每个 token 自己想一想

### 1. attention 之后为什么还要一步

过完 attention，一个 token 的向量里已经有了左边各个 token 的信息，还缺两样东西。

**1、输入里没有写的知识。** 读到 Michael Jordan，我们会想到他是球员、打篮球。这两个词没有写这些，attention 只能从输入里取，取不到。这些是训练时从大量文本里学到的，只能存在参数里。FFN 做的就是把它们加进向量：

| 走到哪一步 | Jordan 这个 token 的向量里有什么 | 从哪里来 |
|---|---|---|
| 查 embedding 表 | Jordan 这个词 | embedding 表 |
| 过 attention | 加上：前面的词是 Michael | 左边的 token |
| 过 FFN | 再加上：篮球、球员 | FFN 的参数 |

Table: Jordan 的向量每过一步多了什么信息

FFN 加进去的是**和这个人有关的信息**，不是直接给出下一个词。后面的句子问他从事什么运动、在哪支球队，都要用到这些信息；最后预测哪个词，由后面的层和 lm_head 决定。

**2、非线性变换。** attention 的输出是 $$V$$ 的加权平均，取来的内容从头到尾只乘过矩阵、做过平均。softmax 是非线性的，但它只决定「看谁、看多少」。[《深度学习基础（03）：反向传播——手推一个两层网络》](/backpropagation-by-hand.html)说过：没有非线性，一百个矩阵连乘等于一个矩阵。

这两样连在一起：「是 Michael Jordan 才加进篮球」是一个有条件的动作，对不上时要能关掉，靠的就是非线性。

### 2. FFN 的结构：放大、非线性、压回

FFN 是一个两层的小网络，**每个 token 各自过一遍**，token 之间不交流，所以也叫 position-wise（逐位置）FFN：

$$
\text{FFN}(x) = \text{GELU}(x W_1 + b_1)\, W_2 + b_2, \qquad W_1 \in \mathbb{R}^{d \times 4d},\; W_2 \in \mathbb{R}^{4d \times d}
$$

三步的形状是 $$[T, 768] \xrightarrow{W_1} [T, 3072] \xrightarrow{\text{GELU}} [T, 3072] \xrightarrow{W_2} [T, 768]$$：

1. **放大**：乘 $$W_1$$、加 $$b_1$$，768 个数变成 3072 个，也就是 3072 个**中间单元**的值。「4 倍」是原论文的经验选择，之后被沿用。
2. **非线性**：过 GELU，正数基本原样通过，负数被压到接近 0。
3. **压回**：乘 $$W_2$$、加 $$b_2$$，3072 个数变回 768 个，才能加回残差流。

> [!NOTE] GELU 是什么
> GELU 是 ReLU 的平滑版本：$$\text{GELU}(z) = z \cdot \Phi(z)$$，$$\Phi(z)$$ 是一个服从标准正态分布的随机数小于 $$z$$ 的概率。
>
> - $$z = 2$$ 时得 1.954，$$z = 1$$ 时得 0.841：正数基本原样通过。
> - $$z = -1$$ 时得 −0.159，$$z = -2$$ 时得 −0.046：负数被压到接近 0，但不恰好等于 0。
>
> 公式与导数的完整对照见[《深度学习基础（04）：激活函数——从 sigmoid 到 SwiGLU》](/activation-functions-from-sigmoid-to-swiglu.html)。

用一个小 FFN 看非线性起了什么作用。取 $$d = 2$$，中间层 4 个单元，bias 取 0：

$$
W_1 = \begin{pmatrix} 1 & -1 & 1 & 0 \\ 0 & 1 & 1 & -1 \end{pmatrix},\qquad
W_2 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 0 & -1 \end{pmatrix}
$$

| 输入 $$x$$ | $$xW_1$$：4 个中间单元的值 | GELU 之后 | FFN 输出 | 去掉 GELU 的输出 |
|---|---|---|---|---|
| (1, −1) | (1, −2, 0, 1) | (0.84, −0.05, 0, 0.84) | (0.84, −0.89) | (1, −3) |
| (−1, 1) | (−1, 2, 0, −1) | (−0.16, 1.95, 0, −0.16) | (−0.16, 2.11) | (−1, 3) |

Table: 一个 d = 2 的小 FFN：输入取反，有 GELU 时输出不再跟着取反

- **去掉 GELU**：输入取反，输出也只是取反。两个矩阵乘起来就是一个 $$2 \times 2$$ 矩阵，两层等于一层。
- **加上 GELU**：第 2 个单元对第一个输入的值是 −2，几乎被关掉（−0.05）；对第二个输入是 2，几乎原样通过（1.95）。同一个单元，对一种输入打开，对另一种关闭。

### 3. 知识主要存在 FFN 里

#### 3.1 FFN 像一张按内容查的表

每个中间单元可以看成表里的一条：

| 参数 | 在表里是什么 | 做什么 |
|---|---|---|
| $$W_1$$ 的一列 | key | 问一个问题，例如「这个向量说的是 Michael Jordan 吗」。$$x$$ 与它做内积，方向越接近，值越大 |
| $$b_1$$ 里对应的一个数 | 门槛 | 内积要超过多少才算对上 |
| GELU | 开关 | 没过门槛的压到接近 0 |
| $$W_2$$ 的一行 | value | 对上了就把这一行加进向量，例如「篮球」「球员」 |

Table: FFN 的一个中间单元：四个部分各做什么

FFN 的输出，就是各条 value 按单元的值加权相加。

#### 3.2 用 Michael Jordan 算一个单元

假设向量只有 5 维，每一维正好表示一个含义：Michael、Jordan、篮球、球员、水果。attention 已经把 Michael 的信息加到了 Jordan 上，所以 Jordan 这个位置的向量是 (1, 1, 0, 0, 0)。为了好算，用 ReLU 代替 GELU（负数变 0，正数不变）：

![FFN 的一个中间单元：key 是 (1, 1, 0, 0, 0)，偏置 −1，value 是 (0, 0, 1, 1, 0)。前面是 Michael 的 Jordan 算出 2 − 1 = 1，单元触发，向量里加进篮球和球员；Michael Jackson 的 Jackson、约旦河的 Jordan 都是 1 − 1 = 0，banana 是 0 − 1 = −1，过 ReLU 都是 0，向量不变](/img/in-post/transformer-01-ffn-unit-michael-jordan.svg)

**说明**：

- **两个条件都满足才触发。** Michael Jackson 只有 Michael，约旦河（the Jordan River）只有 Jordan，内积都是 1，减 1 后是 0；两个都有才得到 1。偏置把门槛定在 1，ReLU 把没过门槛的关掉。
- **没有非线性就做不到。** 去掉 ReLU，banana 那一行会带着 −1 去乘 value，向量里凭空减去一份「篮球」和「球员」。所以「提供非线性」和「存取知识」是同一件事的两面。
- **一条 value 可以同时加进好几样信息。** 除了篮球、球员，还可以有「芝加哥公牛队」「23 号」，都写在 $$W_2$$ 的同一行里。
- 换成 GELU，触发的单元得 0.84，没对上的得 0 或很小的负数，效果相近。

#### 3.3 能存多少条：FFN 占一层参数的三分之二

GPT-2 small 的一层有 3072 个这样的单元，相当于对每个向量同时问 3072 个问题，12 层共 36864 个。key 和 value 都是参数，所以 FFN 也是参数最多的子层（只算矩阵，不算偏置）：

| 子层 | 矩阵 | 参数量 | GPT-2 small（$$d = 768$$） |
|---|---|---:|---:|
| attention | 四个 $$d \times d$$ | $$4d^2$$ | 2.36M |
| FFN | $$d \times 4d$$ 与 $$4d \times d$$ | $$8d^2$$ | 4.72M |

Table: 一层里 attention 与 FFN 两个子层的参数量

「大模型的参数主要在 attention 里」是常见的误解：attention 决定看谁，参数的大头在 FFN。

#### 3.4 attention 与 FFN 怎么配合

输入 Michael Jordan plays the sport of，模型要用到「篮球」这条信息。它不在输入里，要两种子层配合着取出来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：attention 与 FFN 的配合：attention 把主语凑齐，FFN 从参数里加进相关信息，后面的 attention 再把用得上的搬到最后一个 token
flowchart TB
    A["<b>前几层的 attention：凑齐主语</b><br/>• Jordan 从左边取来 Michael 的信息<br/>• 它的向量现在代表 Michael Jordan 这个人"]
    F["<b>主语处的 FFN：加进相关信息</b><br/>• 向量与 Michael Jordan 的 key 对上<br/>• 加进篮球、球员、公牛队等信息"]
    B["<b>后面几层的 attention：搬运</b><br/>• 最后一个 token 前面有 sport，要找的是运动<br/>• 它从 Jordan 取来「篮球」这部分信息"]
    H["<b>lm_head：打分</b><br/>• 向量里有篮球的信息，basketball 的分数高"]
    A --> F --> B --> H
    classDef att fill:#e3f2fd,stroke:#1565c0;
    classDef ffn fill:#fff3e0,stroke:#ef6c00;
    class A,B att;
    class F ffn;
```

**attention 搬运已经在向量里的信息，FFN 加进参数里存的信息。** FFN 那一步并不知道后面要问什么，它把有关的信息都加进来；换成 Michael Jordan was born in，用上的就是另一部分。

#### 3.5 真实模型里的证据

- **观察到了 key 和 value 的结构。** [Geva 等 2021《Transformer Feed-Forward Layers Are Key-Value Memories》](https://arxiv.org/abs/2012.14913)发现：许多单元只在输入出现特定模式时取大值，浅层多是某些词或短语，深层多是某类主题；它们对应的 value 会抬高某些词在输出里的分数。
- **改 FFN 的参数，就能改掉一条知识。** [Meng 等 2022《Locating and Editing Factual Associations in GPT》](https://arxiv.org/abs/2202.05262)在 GPT-2 XL 上逐个部件测它对答案的影响：在主语的最后一个 token 处，起决定作用的是中间层的 FFN；在整句的最后一个 token 处，attention 更重要。论文用的例子是西雅图的地标 Space Needle（太空针塔）：只改其中一层 FFN 的 $$W_2$$，模型就改口说它在 Paris。上图的分工就是按这篇论文的结论画的。
- **在 GPT-2 small 上，用同一句话测到了这三步。** [《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)把三步逐个切断，看 basketball 的概率怎样变：凑齐主语在 0～2 层，主语处起作用的 FFN 也在前几层（论文用的 GPT-2 XL 有 48 层，在中间层），搬运在 7 层以后。

> [!NOTE] 是「主要」，不是「全部」
> attention 的四个矩阵、embedding 表也是训练出来的，也带有一部分知识。真实模型里也很少有哪个单元正好对应一条知识：一条知识由多层的许多单元一起写入，一个单元也会参与许多不相干的知识。上面一个单元存一条，是为了能手算。

## 六、残差连接与 LayerNorm：让几十层能训

### 1. 残差流

第三、五章的两个子层都不是"输入进去、输出出来"，而是**把输出加回输入**：

$$
x \leftarrow x + \text{Attention}(\text{LN}(x)), \qquad x \leftarrow x + \text{FFN}(\text{LN}(x))
$$

这就是残差连接。[《深度学习基础（05）：训练为什么不稳定——初始化、归一化与残差》](/initialization-normalization-and-residual.html)讲了它的数学：让梯度能沿着"+"直接传回去，深网络才训得动。式子里的 LN 是 LayerNorm，下一节讲。

#### 1.1 主干与修正量

把那条从 embedding 一直通到 lm_head 的 $$[T, d]$$ 主干叫**残差流**（residual stream），每个子层都是从主干上读一份、算出一个"修正量"、再加回主干。12 层 = 24 次修正。GPT-2 small 的一个 token 从进到出，它的 768 维向量被修正了 24 次。每个子层只需要学「在现有的向量上改多少」，不需要把整个向量重新算一遍；什么都不改时，输出 0 就行。

#### 1.2 每个 token 一列：attention 跨列读，FFN 只读本列

残差流这个叫法出自 [Elhage 等 2021《A Mathematical Framework for Transformer Circuits》](https://transformer-circuits.pub/2021/framework/index.html)。$$[T, d]$$ 的主干有 $$T$$ 行，每个 token 一行；把它画成 $$T$$ 列，每列是一个 token 自己的残差流。下图是 The cat sat 三个 token 过两个 block 的情形，LayerNorm 没有画：

![三个 token 各占一列残差流（只画 2 个 block，自下而上读）：每个 block 先过 attention 再过 FFN；attention 那一行有跨列的箭头，cat 那一列读 The，sat 那一列读 The 和 cat，只从左指向右；FFN 那一行每列只读自己；最上面是每列向量里含有的信息，第三列有 The、cat、sat 三个 token 的信息](/img/in-post/transformer-01-residual-stream-reads.svg)

**说明**：

- **attention 往一列里加的是别的 token 的信息。** 位置 $$i$$ 的 attention 读位置 $$0..i$$ 的向量，按权重加权求和（[第三章](#三attention-子层让-token-互相看)）。图里跨列的箭头只出现在 attention 那一行，而且只从左指向右，这是 causal mask 的结果。
- **FFN 往一列里加的是参数里存的信息。** 它只读本列的向量，向量与 $$W_1$$ 的哪些列对得上，就把 $$W_2$$ 里对应的行加进来（[第五章第 3 节](#3-知识主要存在-ffn-里)）。
- **两种子层的差别在读什么，不在有没有参数。** attention 的 $$W_Q, W_K, W_V, W_O$$ 同样是训练出来的，决定读谁、把读到的向量变成什么。FFN 能取出什么，也取决于前面的 attention 往这一列里加过什么。
- **block 2 的 attention 读到的是各列过完 block 1 之后的向量。** 所以左边的列也要一层一层往上算：它们每过一层，右边的列在下一层就能读到更新过的内容。
- **最右一列的向量里有全部三个 token 的信息**，第一列只有 The 自己的。[第七章第 2 节](#2-每一行分数预测的是哪个-token)说明推理时为什么只用最右一列的输出。

### 2. LayerNorm 做什么

#### 2.1 怎么算

每个子层读主干之前先做一次 **LayerNorm**（层归一化）：把一个 token 的 $$d$$ 维向量减去自己的均值、除以自己的标准差，再乘一个可学习的缩放 $$\gamma$$、加一个偏移 $$\beta$$（各 $$d$$ 个参数）。用一个 4 维向量手算：

$$
x = (2, 4, 4, 6) \;\to\; \mu = 4,\; \sigma^2 = 2 \;\to\; \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} = (-1.41,\, 0,\, 0,\, 1.41) \;\to\; \gamma \odot (\cdot) + \beta
$$

**说明**：

1. **求均值和方差**：均值 $$\mu = (2 + 4 + 4 + 6) / 4 = 4$$；减去均值得 $$(-2, 0, 0, 2)$$；平方 $$(4, 0, 0, 4)$$ 的平均就是方差 $$\sigma^2 = 2$$。
2. **减均值、除标准差**：$$(-2, 0, 0, 2)$$ 除以 $$\sqrt 2 = 1.41$$ 得 $$(-1.41, 0, 0, 1.41)$$。这一步之后，任何输入都变成均值 0、方差 1。$$\epsilon$$ 是 $$10^{-5}$$ 这样的小数，防止方差为 0 时除零。
3. **乘 $$\gamma$$、加 $$\beta$$**：$$\gamma \odot$$ 是逐元素相乘。若学到的 $$\gamma = (1, 1, 2, 2)$$、$$\beta = (0, 0, 0, 1)$$，输出是 $$(-1.41, 0, 0, 3.83)$$。归一化把尺度统一掉，$$\gamma$$、$$\beta$$ 再让模型按维度把需要的尺度和偏移学回来。
4. **输入是 $$[T, d]$$ 时**：均值和方差沿 $$d$$ 那一维算，$$T$$ 个 token 各得一对 $$(\mu, \sigma^2)$$。

#### 2.2 为什么要做：统一尺度

LayerNorm 保证每个子层看到的输入都在同一个尺度上。残差流上 24 次相加，向量的数值会越来越大。把上面的 $$x$$ 放大 10 倍再算一遍：

| 输入 | 均值 | 方差 | LayerNorm 的输出（$$\gamma$$ 全 1、$$\beta$$ 全 0） |
|---|---:|---:|---|
| $$(2, 4, 4, 6)$$ | 4 | 2 | $$(-1.41, 0, 0, 1.41)$$ |
| $$(20, 40, 40, 60)$$ | 40 | 200 | $$(-1.41, 0, 0, 1.41)$$ |

Table: 输入放大 10 倍，LayerNorm 的输出不变

**说明**：

- 两个输入方向相同、大小差 10 倍，归一化之后是同一个向量。主干上的数值长到多大，子层读到的都是这个尺度。
- 不归一化的话，attention 的分数 $$q \cdot k$$ 是两个向量的内积，$$q$$、$$k$$ 各放大 10 倍，分数放大 100 倍。三个分数 $$(0.2, 0.1, 0.3)$$ 的 softmax 是 $$(0.33, 0.30, 0.37)$$；放大 100 倍变成 $$(20, 10, 30)$$，softmax 是 $$(0.00, 0.00, 1.00)$$，权重全压在一个 token 上。这是[第三章第 4 节](#4-为什么除以-d)那个问题的另一个来源。

#### 2.3 和 BatchNorm 的区别

LayerNorm 是每个 token 自己归一化，不跨 token，也不跨 batch。这是它和 CNN 里常用的 BatchNorm 的区别。下图是同一个 batch 里的 3 个 token，每个是 4 维向量：

![LayerNorm 与 BatchNorm 求均值和方差的范围](/img/in-post/transformer-01-layernorm-vs-batchnorm.svg)

**说明**：

- **LayerNorm 按行算**：token A 的均值和方差只用它自己的 4 个数，输出 $$(-1.41, 0, 0, 1.41)$$ 和同一批里别的 token 无关。
- **BatchNorm 按列算**：第 0 维的均值和方差用的是 A、B、C 三个 token 在这一维上的 2、4、6。把 B、C 换成 $$(2, 2, 2, 2)$$ 和 $$(2, 6, 6, 10)$$，A 的输出从 $$(-1.22, 0, 0, 1.22)$$ 变成 $$(0, 0, 0, 0)$$；LayerNorm 的输出仍是 $$(-1.41, 0, 0, 1.41)$$。
- **变长序列上的差别**：一个 batch 里的句子长短不一，推理时可能只有一句话，逐个生成时每一步可能只送进 1 个 token。BatchNorm 的统计量随这些情况变化，凑不出一批时只能改用训练时存下的平均值。LayerNorm 在训练和推理、任何 batch 大小和句长下都是同一种算法。

### 3. pre-norm 与 post-norm

#### 3.1 差别在 LayerNorm 放在哪

LayerNorm 可以放在「+」之后，也可以放在「+」之前：

| 名字 | 一个子层的公式 | LayerNorm 作用在哪 | 谁在用 |
|---|---|---|---|
| post-norm | $$x \leftarrow \text{LN}(x + \text{Sublayer}(x))$$ | 相加之后的主干 | 2017 年原论文 |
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

#### 3.2 用一个子层算一遍

用上一节的 $$x = (2, 4, 4, 6)$$ 走一个子层。假设两种放法下子层算出的修正量都是 $$f = (1, -1, 1, -1)$$，LayerNorm 的 $$\gamma = 1$$、$$\beta = 0$$：

| 放法 | 相加的结果 $$x + f$$ | 写回主干的值 | 主干上发生了什么 |
|---|---|---|---|
| pre-norm | (3, 3, 5, 5) | (3, 3, 5, 5) | 原来的 $$x$$ 还在，只是多加了 $$f$$ |
| post-norm | (3, 3, 5, 5) | (−1, −1, 1, 1) | 相加的结果又被减均值 4、除标准差 1，$$x$$ 原来的数值大小没有留下 |

Table: 同一个 x 和同一个修正量，两种放法写回主干的值

#### 3.3 为什么 GPT-2 用 pre-norm

把子层连起来，差别就在主干上：

![连续三个子层的主干。上：post-norm，主干上每个「+」后面都有一个 LayerNorm，梯度从输出传回输入要穿过 3 次 LayerNorm。下：pre-norm，LayerNorm 在分出去送进子层的支路上，主干上只有 3 个「+」，最后补一次 ln_f；梯度传回输入只过 ln_f 这一次归一化](/img/in-post/transformer-01-pre-norm-vs-post-norm-trunk.svg)

**说明**：

- post-norm 的主干上，每个子层后面都有一次 LayerNorm。GPT-2 small 有 24 个子层，换成 post-norm，从输出传回来的梯度要穿过 24 次归一化，每次都按当时的标准差重新缩放一遍。层数深了以后训练容易发散，要靠 warmup 和小学习率才稳得住（Xiong 等，2020）。
- pre-norm 的主干上只有一连串「+」。加法把梯度原样传回去（$$\partial (x + f)/\partial x$$ 里有一项恒为 1），所以梯度过了最后的 `ln_f` 之后，有一条直通 embedding、不再经过任何归一化的路，层数再多也是这样。
- pre-norm 的代价是主干在 12 个 block 里没有被归一化过，数值越加越大。所以 12 个 block 之后要补一次 `ln_f`（总览结构图里「最后一次 LayerNorm」那个框），再进 lm_head。

## 七、lm_head：把向量变成词表上的分数

### 1. 最后一次 LayerNorm 与 lm_head

最后一个 block 出来的 $$[T, 768]$$ 过 `ln_f`，再乘 **lm_head**（$$768 \times 50257$$）得到每个位置在词表上的 50257 个分数（logits），softmax 之后就是"下一个 token 是谁"的概率。

形状是 $$[T, 768] \times [768, 50257] = [T, 50257]$$。第 $$v$$ 个分数是最后的向量 $$h$$ 与 lm_head 第 $$v$$ 列的内积：lm_head 的每一列代表一个词，$$h$$ 和哪个词的方向越接近，那个词的分数越高。

> [!NOTE] 为什么叫 head
> lm_head 是 language model head 的缩写。深度学习里习惯把模型分成两段：
>
> - **主干**（backbone，也叫 body）：前面的绝大部分层，把输入变成向量，不管后面做什么任务。GPT-2 的主干是两张 embedding 表加 12 个 block。
> - **head**：接在主干最后的一两层，把向量变成某个任务要的结果。结构图通常输入在下、输出在上，接在最上面的一小段就叫头。
>
> 这样分是因为主干可以复用，换一个 head 就做另一个任务。Hugging Face 的 `GPT2LMHeadModel` 接的是 768 × 50257 的 `lm_head`，给下一个 token 打分；`BertForSequenceClassification` 接的是 768 × 类别数的 `classifier`，给类别打分。它和 attention 的「头」是两回事。

### 2. 每一行分数预测的是哪个 token

$$[T, 50257]$$ 的 $$T$$ 行预测的不是同一个 token。输入 The cat sat（$$T = 3$$）时，三行分别是：

![输入 The cat sat 时 lm_head 输出的三行分数：位置 0 只读得到 The，这一行给第 2 个 token 打分；位置 1 读得到 The、cat，给第 3 个 token 打分；位置 2 读得到全部三个 token，给第 4 个 token 打分。训练时语料是 The cat sat on，三行的答案分别是 cat、sat、on，三行都用；推理时前两行不用，只取最后一行做 softmax](/img/in-post/transformer-01-logits-rows-train-vs-infer.svg)

**说明**：

- **第 $$i$$ 行是「读完前 $$i + 1$$ 个 token 之后，下一个 token 是谁」的分数。** 它由位置 $$i$$ 的最终向量乘 lm_head 得到，causal mask 让这个向量只含 token $$0..i$$ 的信息（[第三章第 5 节](#5-为什么-mask只能看左边)）。
- **训练时 $$T$$ 行都用。** 每一行的正确答案就是语料里紧跟着的那个 token，一次前向得到 $$T$$ 个 loss（[《一个 token 的旅程（上）》的「Teacher forcing」一章](/transformer-token-journey-training.html#四teacher-forcinglogits--t-个-loss)）。
- **推理时只取最后一行。** 前 $$T - 1$$ 行预测的 token 已经写在 prompt 里，不需要再预测；只有最后一行预测的是还没有的那个 token，对它做 softmax 再选出下一个 token。
- **所以最后一个位置的向量要装下预测所需的全部线索。** 输入侦探小说的最后几页，停在「凶手是」，下一个词只由最后一个 token 的向量算出。这个向量一开始只是「是」这个词查表得到的一行，前文里有用的线索，都要在一层层的 attention 里搬到它上面。

> [!NOTE] 前面几行有没有用
> - **前几行的预测可以和 prompt 里实际的 token 不一样。** 位置 0 只读得到 The，它给出的概率最高的词未必是 cat。这不影响结果：每个位置的输入始终是给定的 token，位置 1 读到的是 cat 的向量，与位置 0 那一行预测了什么无关；模型的预测只有最后一行的会被接到序列后面。
> - **前面的位置没有白算。** 最后一个位置在每个 block 的 attention 里都要读前面各位置的向量（[第六章第 1 节](#1-残差流)的图），没有它们就没有最后一行。推理时用不上的只是前面位置各自的那一行分数。

> [!NOTE] 推理时可以省掉的计算
> - **可以只对最后一个位置乘 lm_head。** nanoGPT 的推理分支写的是 `self.lm_head(x[:, [-1], :])`，输出 $$[1, 50257]$$，省掉前 $$T - 1$$ 行各一次 $$768 \times 50257$$ 的乘法（[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)）。block 里的计算省不掉，$$T$$ 个位置都要算。
> - **生成第二个新 token 起，送进模型的可以只有 1 个 token。** 前面位置在每一层的 K、V 已经存进 KV cache，新 token 直接读；这时整条前向的形状是 $$[1, 768]$$，输出只有一行（[《一个 token 的旅程（下）》的「KV cache」一章](/transformer-token-journey-inference.html#四kv-cache为什么旧-token-不用重算)）。

### 3. 与 embedding 表共享权重

GPT-2 的 lm_head 直接**复用 embedding 表的转置**（tie weights）：查表是"编号 → 向量"，lm_head 是"向量 → 每个编号的分数"，用同一张表做两件事既省了 3860 万参数，又让"输入端相近的词在输出端也相近"。更大的模型常常不共享，因为这张表占总参数的比例已经很小。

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

## 八、把它们叠起来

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

这个图就是 nanoGPT `Block.forward` 的两行代码（[《手搓 GPT（上）：nanoGPT model.py 逐行解析》的「`MLP` 与 `Block`」一章](/nanogpt-model-py-line-by-line.html#六mlp-与-block)逐行讲）：

```python title='nanoGPT Block.forward 的两行'
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))
```

12 个这样的 block 串起来，各有自己的参数（$$12 \times 7.09$$M）。"层数"（`n_layer`）指的就是 block 的个数。

### 2. The cat sat：从编号算到概率

#### 2.1 玩具模型的规模

现在部件齐了，用玩具模型把 The cat sat 完整算一遍。它和 GPT-2 small 走同样的步骤，只是小得多：

| 对比项 | 玩具模型 | GPT-2 small |
|---|---:|---:|
| 词表大小 $$V$$ | 12 | 50257 |
| 向量维度 $$d$$ | 4 | 768 |
| block 数 | 1 | 12 |
| 头数 | 1 | 12 |
| FFN 中间宽度 | 8 = 2 × 4 | 3072 = 4 × 768 |

Table: 玩具模型与 GPT-2 small 的规模

embedding 表、位置表、$$W_Q$$、$$W_K$$、$$W_V$$ 用前面几章的值，剩下的 $$W_O$$、$$W_1$$、$$W_2$$ 和 LayerNorm 的 $$\gamma$$、$$\beta$$ 见图后的代码。

#### 2.2 每一步的数值

下图自上而下读，三列是三个 token，sat 那一列用橙色标出来：

![The cat sat 三个 token 从编号走到概率的每一步数值：查 token embedding、加位置 embedding 得到残差流，LayerNorm 后过 attention 再加回残差流，LayerNorm 后过 FFN 再加回残差流，最后一次 LayerNorm、lm_head 打分、softmax；sat 一列全程橙色，最后 on 的概率最高，是 0.47](/img/in-post/transformer-01-toy-forward-trace.svg)

跟着橙色的 sat 走一遍：

1. **① ② 查表**：sat 的编号是 9，查到 embedding 表的第 9 行 (1, 1, 0, 0)；它在位置 2，再加上位置表的 (1, 1, 0, 0)，得到 (2, 2, 0, 0)。这是 sat 的残差流的起点。
2. **③ LayerNorm**：(2, 2, 0, 0) 的均值是 1，标准差是 1，归一化后是 (1, 1, −1, −1)。这一次 LayerNorm 取 $$\gamma = \beta = 0.5$$，得到 (1, 1, 0, 0)，就是第三章的 t2。
3. **④ attention**：第三章算出 t2 的加权和是 (0.73, 0.73, 0.27, 0.27)，乘 $$W_O$$ 得 (0.73, 0.73, 0.27, 1.00)。它混进了 The 和 cat 的内容，图里只有这一步有跨列的箭头。
4. **加回残差流**：(2, 2, 0, 0) + (0.73, 0.73, 0.27, 1.00) = (2.73, 2.73, 0.27, 1.00)。
5. **⑤ ⑥ LayerNorm 与 FFN**：归一化得 (0.97, 0.97, −1.31, −0.63)，FFN 输出 (0.84, −2.87, 0.98, 3.21)，再加回残差流，得 (3.57, −0.15, 1.25, 4.21)。
6. **⑦ ⑧ 打分**：最后一次 LayerNorm 得到 $$h = (0.77, -1.35, -0.55, 1.13)$$。它与 on 那一行 (2, 0, 1, 2) 的内积是 $$0.77 \times 2 - 0.55 \times 1 + 1.13 \times 2 = 3.25$$，12 个词里最高。
7. **⑨ softmax**：on 的概率是 0.47，其次是 mat 0.15、under 0.12。

三列各给出一个预测：读完 The 预测 cat，读完 The cat 预测 sat，读完 The cat sat 预测 on。生成时只用最后一列，训练时三列都用。

#### 2.3 FFN 这一步查到了什么

FFN 那一步的中间单元能看到第五章说的「按内容查的表」。8 个单元里，前三个的 key 分别对准三个 token 走到这一步时的向量：

| 中间单元 | key（$$W_1$$ 的一列） | The | cat | sat | value（$$W_2$$ 的一行） |
|---:|---|---:|---:|---:|---|
| 1 | (1, −1, 1, −1) | **3.85** | 0.00 | −0.17 | (−1, 1, −1, 1) |
| 2 | (−1, 1, −1, 1) | 0.00 | **4.00** | 0.51 | (1, 1, 0, −1) |
| 3 | (1, 1, −1, −1) | −0.17 | −0.04 | **3.88** | (0, −1, 0, 1) |

Table: 玩具 FFN 前三个中间单元过 GELU 之后的值：每个 token 主要激活一个单元

sat 激活的是第 3 个单元，于是它的 value (0, −1, 0, 1) 乘 3.88 加进输出。(0, −1, 0, 1) 与 on 那一行的内积是 2，与其余 11 个词的内积都是 1 或更小，所以 on 的分数被抬得最多。

#### 2.4 完整代码

整个模型写成代码如下，运行后就是图里的数。玩具的参数是为了演示挑出来的，真实模型的参数由训练得到：

```python title='玩具 GPT：The cat sat 从编号到概率的完整前向'
import math, torch, torch.nn.functional as F
torch.set_printoptions(precision=2, sci_mode=False)
M = lambda *rows: torch.tensor(rows, dtype=torch.float)

# V = 12，d = 4，最多 4 个位置
vocab = ["a", "cat", "dog", "fish", "is", "mat",
         "on", "ran", "rug", "sat", "The", "under"]
wte = M([1,0,1,0], [0,1,0,2], [0,1,0,1], [0,1,1,1],
        [0,0,1,1], [2,0,1,1], [2,0,1,2], [1,1,0,1],
        [1,0,1,1], [1,1,0,0], [1,0,2,0], [1,0,0,1])
wpe = M([1,0,0,0], [0,1,0,0], [1,1,0,0], [0,0,1,0])
W_Q = M([1,0,0,0], [0,1,0,0], [1,0,1,0], [0,1,0,1])
W_K = M([1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1])
W_V = torch.eye(4)
W_O = M([1,0,0,1], [0,1,0,0], [0,0,1,0], [0,0,0,1])
# FFN：W_1 是 [4, 8]，W_2 是 [8, 4]
W_1 = M([1,-1,1,-1,1,-1,1,0], [-1,1,1,-1,-1,1,0,0],
        [1,-1,-1,1,-1,1,0,0], [-1,1,-1,1,1,-1,0,1])
W_2 = M([-1,1,-1,1], [1,1,0,-1], [0,-1,0,1], [0,0,0,1],
        [0,1,0,0], [0,-1,0,0], [0,0,1,0], [-1,0,0,0])

def ln(x, gamma=1.0, beta=0.0):    # 每个 token 自己归一化
    x = x - x.mean(-1, keepdim=True)
    return gamma * x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + 1e-5) + beta

def attention(x):                                    # 唯一跨行读的一步
    Q, K, V = x @ W_Q, x @ W_K, x @ W_V
    S = Q @ K.T / math.sqrt(4)
    S = S.masked_fill(torch.triu(torch.ones_like(S), 1).bool(), float("-inf"))
    return F.softmax(S, dim=-1) @ V @ W_O

def ffn(x):
    return F.gelu(x @ W_1) @ W_2

ids = torch.tensor([10, 1, 9])                       # The cat sat
x = wte[ids] + wpe[:3];                print("embedding 相加\n", x)
x = x + attention(ln(x, 0.5, 0.5));    print("加上 attention\n", x)
x = x + ffn(ln(x));                    print("加上 FFN\n", x)
# lm_head 与 wte 共用一张表；打印每个位置概率最高的三个词
p = F.softmax(ln(x) @ wte.T, dim=-1)
for t, i in enumerate(ids):
    top = p[t].topk(3).indices
    print(vocab[i], "→", *[f"{vocab[j]} {p[t, j]:.2f}" for j in top])
```

```text title='玩具 GPT 的输出'
embedding 相加
 tensor([[2., 0., 2., 0.],
        [0., 2., 0., 2.],
        [2., 2., 0., 0.]])
加上 attention
 tensor([[    3.00,     0.00,     3.00,     1.00],
        [    0.12,     2.88,     0.12,     3.00],
        [    2.73,     2.73,     0.27,     1.00]])
加上 FFN
 tensor([[-0.69,  4.79, -0.05,  5.28],
        [ 3.23,  7.00, -0.04, -0.99],
        [ 3.57, -0.15,  1.25,  4.21]])
The → cat 0.56 dog 0.19 fish 0.08
cat → sat 0.46 ran 0.16 dog 0.12
sat → on 0.47 mat 0.15 under 0.12
```

**说明**：

- 主干只有四行：两次查表相加，加 attention 的输出，加 FFN 的输出，LayerNorm 后乘 `wte.T`。GPT-2 small 是把中间两行重复 12 次，每次用不同的参数。
- 第一次 LayerNorm（代码里的 `ln(x, 0.5, 0.5)`）用 $$\gamma = \beta = 0.5$$，另外两次 LayerNorm 用 $$\gamma = 1$$、$$\beta = 0$$，也就是只归一化。
- GPT-2 的线性层还各带一个偏置向量，玩具里省略了。

### 3. GPT-2 small 的 1.24 亿参数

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

- embedding 在这个小模型里占了将近三分之一。这张表只随 $$d$$ 线性增长，attention 和 FFN 的矩阵随 $$d^2$$ 增长，所以模型越大，它的占比越小。
- 12 层里三分之二的参数在 FFN。
- nanoGPT 的 `model.get_num_params()` 打印的是 123.65M，因为它默认不计 `wpe`（[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)）。

## 九、这个结构从哪来：原始 Transformer 与三条路线

前面拆的是 GPT-2。它的部件几乎都来自 2017 年的一篇论文，但论文里的模型比 GPT-2 多出一半。这一章用已经讲过的部件回头看那个模型，再看后来分出的三条路线。

### 1. 原始 Transformer：为机器翻译设计的 encoder-decoder

[《Attention Is All You Need》](https://arxiv.org/html/1706.03762v4)提出 Transformer 时，研究对象是机器翻译这样的序列到序列任务：encoder 把源句子变成一串表示，decoder 逐步生成目标句子。论文的 base 配置由四个数决定：

| 配置项 | 含义 | 论文 base 的取值 | GPT-2 small 里对应的数 |
|---|---|---|---|
| $$N$$ | 层数：encoder、decoder 各堆几个 block | 6 | 12（`n_layer`） |
| $$d_{\text{model}}$$ | 每个 token 的向量长度，也就是残差流的宽度 | 512 | 768（`n_embd`） |
| $$h$$ | attention 头数：一个 attention 子层里并排几个头，每个头的宽度是 $$d_{\text{model}} / h$$ | 8，每头 64 维 | 12，每头 64 维（`n_head`） |
| $$d_{\text{ff}}$$ | FFN 中间层的宽度（ff 是 feed-forward）：FFN 先把 $$d_{\text{model}}$$ 维放大到 $$d_{\text{ff}}$$ 维，再压回 $$d_{\text{model}}$$ 维 | 2048 = 4 × 512 | 3072 = 4 × 768 |

Table: 原论文 base 配置的四个数与 GPT-2 small 的对应

encoder（编码器）每层由**双向 self-attention + FFN**组成，不加 causal mask，源句子的每个位置都能利用整句上下文。decoder（解码器）每层依次做**causal self-attention + cross-attention + FFN**。**cross-attention**（交叉注意力）的算法和第三章的六步相同，只是 Q 和 K、V 来自两个序列：Q 来自 decoder，K、V 来自 encoder 的输出。所以它的分数表不是方阵，形状是「decoder 的 token 数 × encoder 的 token 数」。

![原始 Transformer（encoder-decoder）与 GPT（decoder-only）的对照。左两列是 2017 年的结构：encoder 的 block 是双向 self-attention + FFN，各接 Add & Norm；decoder 的 block 多一个 cross-attention 子层，\\(Q\\) 来自 decoder、\\(K\\) 和 \\(V\\) 来自 encoder 的输出。右列是 GPT：去掉整个 encoder（红色虚线框），cross-attention 随之消失，只保留带 causal mask 的 decoder，LayerNorm 改到子层之前](/img/in-post/transformer-01-encoder-decoder-vs-decoder-only.svg)

图分三列，每列都自下而上：

- **左列 encoder** 读整句英文，每个 block 是"双向 self-attention → Add & Norm → FFN → Add & Norm"。双向的意思是 self-attention 不加 mask，每个词能看到整句——它只负责"读懂"，不负责生成。
- **中列 decoder** 逐词生成中文。它的 block 比 encoder 多一个子层：causal self-attention 之后先做一次 **cross-attention**——Q 来自 decoder 自己，K、V 来自 encoder 的输出（图中横过来的那条线），"翻译到这里该看原文的哪个词"；然后才是 FFN。
- **右列 GPT** 就是第二至八章拆开的那台机器。红色虚线框住的两样东西被整个去掉：encoder 没了，cross-attention 自然也没了。剩下的 decoder block 只有 causal self-attention 与 FFN 两个子层，而且 LayerNorm 从子层之后（Add & Norm）挪到了子层之前（pre-norm，第六章第 3 节）。

三种 block 有四处不同：

| 对比项 | encoder | 原始 decoder | GPT 的 decoder-only |
|---|---|---|---|
| self-attention 的 mask | 无：每个词可以看整句（双向） | 有：只看左边 | 有：只看左边 |
| cross-attention 子层 | 无 | 有：query 是自己，key / value 是 encoder 的输出 | **无** |
| 位置编码 | 固定的正弦函数 | 同 | GPT-2 是学出来的表 |
| 归一化位置 | post-norm | post-norm | pre-norm |

Table: encoder、原始 decoder 与 GPT 式 decoder-only 的差别

### 2. cross-attention 去哪了

翻译时，decoder 要同时知道两件事：已经译出了什么（causal self-attention 读自己的前缀），原文说的是什么（cross-attention 读 encoder 的输出）。GPT-2 没有独立的 encoder 和源序列，因此没有这一子层；要参考的内容直接拼在输入前面（prompt），由 causal self-attention 读取。

### 3. 三条路线：encoder-only、decoder-only 与 encoder-decoder

后来的模型有的只留 encoder，有的只留 decoder，有的两者都留。它们共享 Transformer block 这一基本构件，区别主要在可见范围、预训练目标，以及模型如何接收任务输入、产出结果。

| 路线 | 结构 | 训练目标 | 典型用途 | 代表模型的应用与效果 | 年份 |
|---|---|---|---|---|---|
| encoder-only（[BERT](https://arxiv.org/html/1810.04805)） | 双向 self-attention encoder | Masked Language Modeling（原论文还加入 Next Sentence Prediction） | 文本表示、分类、抽取式问答 | BERT-large 发布时在 11 项任务上取得最好成绩：GLUE 80.5、SQuAD v1.1 F1 93.2<br/>2019 年 10 月起用于 [Google 搜索的查询理解](https://blog.google/products/search/search-language-understanding-bert/)<br/>现在主要用来做文本向量、检索重排和分类 | 2018 |
| decoder-only（[GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) / [GPT-2](https://openai.com/index/better-language-models/)） | 带 causal mask 的 decoder，无 encoder 与 cross-attention | 从左到右的 next-token prediction | 续写、开放式生成，也可把理解任务写成提示后的生成 | GPT-2（15 亿参数）不做微调，在 8 个语言模型数据集中的 7 个上取得当时最好成绩<br/>之后的 GPT-3 / GPT-4、Llama、DeepSeek 等对话与代码模型都是这条路线 | 2018 / 2019 |
| encoder-decoder（[T5](https://arxiv.org/html/1910.10683) / [BART](https://arxiv.org/html/1910.13461)） | 双向 encoder + 带 cross-attention 的 causal decoder | T5 的 span corruption 与 text-to-text；BART 的文本去噪重建 | 翻译、摘要等条件生成 | 原始 Transformer：WMT 2014 英德翻译 28.4 BLEU、英法 41.8 BLEU<br/>BART：摘要等生成任务上最多提高 6 ROUGE<br/>机器翻译和语音识别（Whisper）至今常用这种结构 | 2017 / 2019 |

Table: 三类 Transformer 路线的结构、目标与代表模型的效果

这张表描述的是几类代表模型及其原论文目标，不意味着某条路线只能做表中的一种任务。效果一列的数字来自各模型论文的摘要，是发布当时的成绩。

### 4. decoder-only 为什么成为主流

GPT-2 之后的 LLM 大多走 decoder-only 这条路线。常见的解释有三条：

1. **训练和使用是同一件事。** 预训练的目标是预测下一个 token，使用时也是一个 token 一个 token 往后生成。
2. **一个接口做所有任务。** 任务说明和材料都写进同一段 token 序列，续写、问答、工具调用都是接着往下写，不用为每种任务另接一层。
3. **只有一种 block。** 没有 encoder，也没有 cross-attention。

训练时所有位置并行计算，这一条不算 decoder-only 独有：encoder-decoder 训练目标序列时同样并行。

### 5. 本系列为什么以 GPT-2 为蓝本

GPT-2 结构完整，又足够小：

- [公开的 GPT-2 权重与配置](https://huggingface.co/openai-community/gpt2/blob/main/config.json)可以用 Hugging Face 的实现对拍。
- [nanoGPT 的训练配方与代码](https://github.com/karpathy/nanoGPT)可以在单张 GPU 上跑通从数据到生成的全过程。

## 十、本文小结

- GPT-2 只有**六种部件**：token embedding、attention、位置 embedding、FFN、残差 + LayerNorm、lm_head。从 embedding 到最后一个 block，数据的形状始终是 $$[T, d]$$，所以能一层层叠。
- **token embedding** 按编号取一行，同一个词查出来的向量总是一样的。
- **attention 是唯一让 token 之间交流的地方**：每个 token 用 query 与左边所有 key 打分（$$QK^\top$$），除以 $$\sqrt{d}$$ 防止 softmax 饱和，softmax 得权重，再对 value 加权求和。GPT-2 真实的头学出了"看上一个词"与"it 指回 cat"。
- attention **不知道顺序**（换序实验：输出只是跟着换位置），所以要另加位置信息：GPT-2 查一张位置表，RoPE 转角度。
- **FFN 是 token 的向量取得知识的主要地方**：输入里没写、训练时学到的内容，主要存在 FFN 的参数里，向量与 key 对上时，value 就加进向量。它是每个 token 各自过的两层小网络，同时提供非线性变换，占一层参数的三分之二。
- **残差流**上每个子层只加一个修正量，attention 加别的 token 的信息，FFN 加参数里存的信息；**LayerNorm** 让每个子层读到同一尺度的输入。GPT-2 用 pre-norm，代价是末尾多一次 `ln_f`。
- **lm_head** 输出 $$T$$ 行分数，训练用全部行，推理只取最后一行。
- GPT-2 small：12 层 × 7.09M + embedding 38.6M + 位置表 0.79M = **1.244 亿**参数，lm_head 与 embedding 共享。
- 原始 Transformer 是为翻译设计的 encoder-decoder；GPT 去掉 encoder 与 cross-attention，把要参考的内容拼进输入，用 self-attention 去看。

配套脚本 `attention_by_hand.py`（[ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)）打印六步手算的每一个中间矩阵、对拍 PyTorch、做换序实验、测 $$\sqrt{d}$$ 表；`tools/gen_gpt2_attention_heatmap.py` 生成第三章那张 GPT-2 真实 attention 图。

第二、三、五、七章里「方向有含义」「各头的修正量相加」「FFN 的单元像在提问」等几种看法，参考了 3Blue1Brown 的三课：[《Transformers, the tech behind LLMs》](https://www.3blue1brown.com/lessons/gpt/)、[《Attention in transformers, step-by-step》](https://www.3blue1brown.com/lessons/attention/)、[《How might LLMs store facts》](https://www.3blue1brown.com/lessons/mlp/)，那里有很好的动画。

本篇画的是静态的结构。接下来让数据流过这些方框：[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)讲训练，一句话的 $$T$$ 个位置怎么同时算出 $$T$$ 个 loss、反向传播沿哪条路走回来；[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)讲推理，怎么一个词一个词地往后写、怎么避免重复计算。

## 十一、自测

1. 第三章第 6 节的两头手算里，头 1 给 t2 的权重为什么恰好是 $$(1/3, 1/3, 1/3)$$？两个头拼起来的输出为什么不等于单头的输出？

   <details markdown="1"><summary>答案</summary>

   t2 在头 1 上的 query 是 $$(0, 0)$$，与任何 key 的内积都是 0，三个分数相同，softmax 后平均分配。多头时每个头在自己的 2 维上单独做 softmax，得到的是另一组权重；单头是在 4 维上一起打分、只做一次 softmax，所以结果不同——多头不是单头计算的拆分。见[第三章第 6 节](#6-多头12-个头各看各的)。
   </details>

2. GPT-2 的上下文上限是 1024 个 token，这个限制来自哪个部件？Llama 用 RoPE，没有这个部件，它的上下文可以无限长吗？

   <details markdown="1"><summary>答案</summary>

   来自位置 embedding 表：它的行数就是训练前定下的上下文长度（`n_positions` = 1024），上限写死在参数里，第 1025 个位置没有训练过的向量，要加长只能扩表再训。

   不能。Llama 用 RoPE，位置是一个现算的角度，任何位置都算得出来，参数里没有上限。但还有三种限制：模型只见过训练长度以内的位置差（Llama-3-8B 训练时每段最长 8K 个 token，它标称的上下文长度就是这个数），超过之后效果没有保证；attention 的算量随 $$T^2$$ 增长；KV cache 的显存随 $$T$$ 线性增长。见[第四章第 3 节](#3-上下文能有多长)。
   </details>

3. GPT-2 的一层里，为什么 FFN 占参数的三分之二，而不是 attention？

   <details markdown="1"><summary>答案</summary>

   attention 四个 $$d \times d$$ 矩阵共 $$4d^2$$；FFN 是 $$d \times 4d$$ 加 $$4d \times d$$ 共 $$8d^2$$，占 $$8 / 12$$，即三分之二。attention 的打分、softmax、加权求和都没有参数，参数只在投影矩阵里。见[第三章第 7 节](#7-这一子层的参数)、[第五章第 3 节](#3-知识主要存在-ffn-里)。
   </details>

4. 输入 Michael Jordan plays the sport of，模型要用到「篮球」这条信息。输入里没有它，它是从哪里来的？attention 和 FFN 各做了什么？把 Michael Jordan 换成 Michael Jackson，第五章第 3 节那个单元会不会触发？

   <details markdown="1"><summary>答案</summary>

   来自训练时学到的参数，主要是 FFN 的。前几层的 attention 把 Michael 的信息搬到 Jordan，让它的向量代表这个人；主语处的 FFN 用这个向量去对 $$W_1$$ 里的 key，对上后把 $$W_2$$ 里的 value 加进来，其中有篮球、球员等信息；后面几层的 attention 再把用得上的「篮球」搬到最后一个 token，供 lm_head 打分。

   不会触发。Jackson 那个位置的向量只有 Michael，内积是 1，减去门槛 1 得 0。见[第五章第 3 节](#3-知识主要存在-ffn-里)。
   </details>

5. 对 $$x = (1, 1, 3, 3)$$ 做 LayerNorm（$$\gamma$$ 全 1、$$\beta$$ 全 0，忽略 $$\epsilon$$），结果是什么？把 $$x$$ 换成 $$(10, 10, 30, 30)$$ 呢？

   <details markdown="1"><summary>答案</summary>

   $$\mu = 2$$，减均值得 $$(-1, -1, 1, 1)$$，方差 1，结果 $$(-1, -1, 1, 1)$$。$$(10, 10, 30, 30)$$ 的均值 20、方差 100，结果也是 $$(-1, -1, 1, 1)$$：LayerNorm 只保留一个 token 内各维的相对大小，整体放大多少倍都看不出来。见[第六章第 2 节](#2-layernorm-做什么)。
   </details>

6. 一个 block 的输入是 $$[T, d]$$，输出是什么形状？为什么必须相同？

   <details markdown="1"><summary>答案</summary>

   也是 $$[T, d]$$。两个原因：残差连接要把子层输出**加回**输入，形状不同加不了；形状不变才能把任意多个 block 串起来，且 lm_head 只需要处理一种形状。见[第六章](#六残差连接与-layernorm让几十层能训)、[第八章](#八把它们叠起来)。
   </details>

7. encoder 的双向 self-attention 与 decoder 的 causal self-attention 分别允许一个位置看到哪些 token？为什么生成目标序列时需要 causal mask？

   <details markdown="1"><summary>答案</summary>

   encoder 位置可以看源句中的前后位置；decoder 位置只能看目标序列中它左侧的已知 token。causal mask 避免训练预测位置时偷看未来目标 token，使生成时的可见信息与逐步解码一致。
   </details>

8. 原始 Transformer decoder 的 cross-attention 中，Q、K、V 分别来自哪里？GPT-2 为什么没有这一子层？

   <details markdown="1"><summary>答案</summary>

   Q 来自 decoder 当前表示，K、V 来自 encoder 输出；GPT-2 没有单独的源序列 encoder，于是也没有 cross-attention，参考内容直接放进 causal self-attention 的输入上下文。
   </details>

9. 原始 Transformer 的 decoder 有三个子层，GPT 只有两个，少了哪个？它的功能在 GPT 里由什么代替？

   <details markdown="1"><summary>答案</summary>

   少了 cross-attention（读 encoder 输出的那个）。GPT 把要参考的内容直接拼在输入前面（prompt），由 causal self-attention 去看——见[第九章第 2 节](#2-cross-attention-去哪了)。
   </details>

[^q0]: 依次是：**token embedding** 查表，把编号变成向量，没有它编号只是任意的整数；加上**位置 embedding**，没有它 attention 分不清词序；过 12 个 block，每个 block 里先是 **attention**（$$\text{softmax}(QK^\top/\sqrt d + M)V$$），没有它每个 token 只能看自己，再是 **FFN**，没有它模型基本只能用输入里写着的信息，取不到存在参数里的知识，也缺少逐 token 的非线性变换；两个子层都套着**残差连接与 LayerNorm**，没有残差深了训不动，没有 LayerNorm 向量的尺度会失控；最后 **lm_head** 给每个词打分，softmax 变成概率。完整的一遍计算见[第八章第 2 节](#2-the-cat-sat从编号算到概率)。

[^heads]: Michel, Levy & Neubig, *Are Sixteen Heads Really Better than One?* (NeurIPS 2019)：训好的 BERT / 机器翻译模型里，很多层在推理时只留一个头，效果几乎不变；Voita 等人同年的工作把 Transformer 翻译模型 48 个 encoder 头剪到 10 个，BLEU（bilingual evaluation understudy，机器翻译常用的自动评分指标） 只掉 0.15。
