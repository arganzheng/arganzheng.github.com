---
layout: post
title: Transformer 原理与实现：从论文到手搓 GPT-2（总纲）
subtitle: "Transformer Principles and Implementation: From the Paper to GPT-2"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-03-16
---

> **系列总览。** 从 Transformer 的静态结构开始，沿着一个 token 的旅程，再亲手写出并训练 GPT-2 风格的小模型。本系列由六篇正文与一篇系列总结组成。

## 总览：一个小模型从文本到续写

Transformer 的结构图里每个部件为什么在那里？训练与推理的一次前向分别做什么？一个最小 GPT 如何从公式落到代码，再从随机权重训练成会续写的模型？训好之后，里面的部件实际在做什么？六篇文章围绕同一个 GPT-2 结构的小模型回答这些问题。下图是这个模型从文本到续写经过的环节：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 GPT-2 结构的小模型从文本到续写经过的环节
flowchart TB
    TXT["<b>文本</b><br/>分词成一串 token 编号"]
    subgraph M["模型：同一套结构和参数，训练与推理共用"]
        direction TB
        EMB["<b>embedding</b><br/>token 表 + 位置表：编号 → 向量"]
        BLK["<b>N 个 block</b><br/>• attention 子层 + FFN 子层<br/>• 各带残差连接与 LayerNorm"]
        HEAD["<b>lm_head</b><br/>向量 → 词表上每个词的分数"]
        EMB --> BLK --> HEAD
    end
    subgraph TR["训练：每一步更新模型的参数，循环很多步"]
        direction TB
        LOSS["<b>loss</b><br/>• 每个位置预测下一个 token<br/>• 交叉熵取平均"]
        BACK["<b>反向与更新</b><br/>• 每个参数得到梯度<br/>• AdamW 走一步"]
        LOSS --> BACK
    end
    subgraph INF["推理：参数不再变"]
        direction TB
        PRE["<b>prefill</b><br/>• 整段 prompt 过一次前向<br/>• 留下 KV cache"]
        DEC["<b>decode</b><br/>• 每次只算 1 个新 token<br/>• 采样后接到末尾"]
        PRE --> DEC
    end
    subgraph IN["看内部：打开训好的模型"]
        direction TB
        LOOK["<b>看</b><br/>• 每个头把权重放在哪<br/>• 每一层之后答案是什么"]
        CUT["<b>关掉、切断</b><br/>• 少一个部件，loss 差多少<br/>• 一条知识走哪条路"]
        LOOK --> CUT
    end
    TXT --> M
    M --> TR
    M --> INF
    M --> IN
```

图里的五块分别由这几篇展开：

- **文本**：一段文本先变成整数数组才能进模型。[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)从 nanoGPT 的 `prepare.py` 读起。
- **模型**：[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)逐个打开 embedding、attention、FFN、残差与 LayerNorm、lm_head，说明每个部件的作用和形状；[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)把同一套结构对到 nanoGPT `model.py` 的六个类上。
- **训练**：[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)讲一步训练的数据流，包括 loss 怎么来、反向要保存什么、参数怎么更新；[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)读 `train.py` 的训练循环，并实际训出一个会续写的模型。
- **推理**：[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)讲 prefill、decode 与 KV cache；nanoGPT 的生成代码 `generate` 在[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)，它是不带 KV cache 的写法，每生成一个 token 都把整段重算一遍。
- **看内部**：[《打开训好的 GPT-2》](/inside-a-trained-gpt2-heads-layers-and-ablation.html)拿训好的 GPT-2 small，看每一层、每个头实际在做什么，再逐个关掉，看模型会差多少。

## 缩写

{% include glossary-table.html series="transformer-and-llm" %}

## 为什么写这个系列

主流语言模型都以 Transformer decoder 为主干，理解它们先要弄清同一套结构。但“知道它长什么样”和“能写出来”差得很远：知道 attention 与 FFN 大致怎么堆起来，不等于能说明每个部件承担什么作用、去掉或替换后会怎样。最直接的检验是能不能不看原文把它写出来、训出来。

现有材料常在这里断开：教材和课程能讲清结构或带读一段代码，却未必把静态结构、动态数据流、实现细节和训练过程接成一条可验证的路径；框架文档把不少细节封装在 API 里；只看公式又很难知道它们在代码中落在哪一行。本系列用同一个小模型把这些层次连起来，每一步都能在笔记本上验证。

## 适合哪些读者

### 想亲手写一个 Transformer 的人

你可能是算法方向的学生或转行者，读过 attention 的公式，却还没有从头写出并训练一个 Transformer。六篇正文按“图 → 数据流（先训练、后推理）→ 代码 → 训练 → 看内部”展开，每一步都有可以在笔记本上运行的代码和数字，不需要 GPU。

### 想把结构知识落到实现上的工程师

你希望看懂 PyTorch 或 HuggingFace 中的实现，或者想确认一个结构改动会影响哪些计算。本系列从最小例子开始，逐步对照框架实现与真实 GPT-2 配置。

### 做模型系统、需要理解模型前向的工程师

理解 embedding、attention、FFN、训练、prefill 与 decode 的基本数据流，是继续阅读现代模型结构和推理系统的基础。已经熟悉 Transformer 的读者也可以直接进入[现代 LLM 结构系列](/llm-architecture-evolution-roadmap-from-gpt2.html)。

## 系列的整体主线

六篇沿同一条路线逐步增加细节：先画出静态结构，再追踪一个 token 的数据流，先看训练、后看推理，然后把结构写成代码，再读训练脚本并实际训出一个会续写的模型，最后打开训好的 GPT-2 small，看每一层在做什么。全程使用小例子手算形状与结果，用 PyTorch 对拍数值，再与 nanoGPT、HuggingFace 的实现核对。

## 分章导读

### 01. Transformer 长什么样：从一句话到下一个 token

逐个打开 GPT-2 的六种部件：embedding、attention、位置、FFN、残差与 LayerNorm、lm_head，每个部件都从「前一个部件还缺什么」讲起。全篇跟着 The cat sat 三个词，用每个向量只有 4 个数的玩具模型手算，最后从编号一路算到下一个词的概率，再数出 GPT-2 small 的 1.24 亿参数。部件都讲完之后，回到[《Attention Is All You Need》](https://arxiv.org/html/1706.03762v4)的 encoder-decoder，看 GPT-2 这条路线从哪里来。

> **GPT-2 里，一个 token 的编号要经过哪些运算，才变成下一个 token 的概率分布？少了其中任何一个部件会怎样？**

实践：用 `attention_by_hand.py` 手算 attention 并与 PyTorch 对拍。

### 02. 一个 token 的旅程（上）——训练线：从语料到一次参数更新

跟着数据走完训练的一步：从语料里切出一个 batch，前向得到每个位置的分数，算出 $$T$$ 个 loss，反向给每个参数一份梯度，AdamW 再改参数。全程用一个 2 层、8 维、16 个词的玩具 GPT，每一站都有真实的形状和数字。

> **训练时一段 $$T$$ 个 token 的文本进入模型，为什么一次前向就能得到 $$T$$ 个训练信号？拿到这些信号之后，每个参数怎么知道该往哪边改、改多少？**

实践：运行 `token_journey.py`，查看逐位置 loss、梯度和 AdamW 一步里的每个量。

### 03. 一个 token 的旅程（下）——推理线：从 prompt 到逐个 token

先用最直接的办法生成：每圈前向一次，抽 1 个 token，接到末尾。再看它重算了什么，引出 KV cache，以及 prefill 和 decode 两个阶段的快慢与显存。用同一个玩具 GPT 验证有无 cache 的输出逐 token 一致，并测量生成速度。最后把训练的前向、prefill、decode 放回同一张结构图对照。

> **推理时为什么前面的 token 不用重算——KV cache 里存的是什么、省了什么、花了什么？**

实践：在 `token_journey.py` 中比较有无 KV cache 的结果与耗时。

### 04. 手搓 GPT（上）：nanoGPT model.py 逐行解析

先建一个 332 个参数的小模型，把训练、推理和生成都跑一遍，再逐行读 Karpathy 的 nanoGPT `model.py`，看《Transformer 长什么样》的结构与《一个 token 的旅程》上、下两篇的数据流各落在哪几行：拆解 Q/K/V 合并投影、多头变形、mask、残差、初始化、生成与权重加载，并对照 HuggingFace GPT-2。

> **一个能加载 GPT-2 权重、能训练、能生成的 Transformer，最少需要写哪些东西？**

实践：先照第二章建模型、训练 300 步，再运行 `nanogpt_walkthrough.py`，逐项对拍 vendored nanoGPT 与 HuggingFace 的输出。

### 05. 手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型

先用三条命令在莎士比亚剧本上训出一个会续写的小模型，再写一个 31 行的最小训练循环，然后逐块读 `train.py` 在它上面加了什么：数据、取 batch、学习率、梯度累积与 checkpoint。循环读完就改变层数，比较参数量、速度和验证 loss；GPU、多卡（DDP）和续训的代码放在最后。

> **从一个 1.1 MB 的文本文件到一个能续写它的模型，中间每一步的代码在哪、为什么那样写？把层数从 4 改到 2 或 8，loss 和速度各会怎样？**

实践：运行 nanoGPT 的 `prepare.py` 与 `train.py`，查看 2 / 4 / 8 层实验日志。

### 06. 打开训好的 GPT-2：每一层在做什么

装入训好的 GPT-2 small，先看后动手：统计 144 个头各在看谁，在每一层之后都让模型猜一次，找出照抄前文的几个头；再把位置表、残差、每一层、每个头逐个关掉，看 loss 变多少；最后追一条知识（Michael Jordan 打篮球）经过了哪几层，和第一篇画的分工图对照。

> **训好的 GPT-2 small 里，每一层、每个头实际在做什么？关掉其中一个，模型会差多少？**

实践：运行 `inside_gpt2.py` 的各个子命令，只做推理，在 CPU 上就能跑。

## nanoGPT 贯穿实践线

六篇共享一条能运行的代码线：`attention_by_hand.py` 验证 attention，`token_journey.py` 把它放进带 KV cache 的极小 GPT，`nanogpt_walkthrough.py` 对照 `model.py`，再用 `nanogpt/` 中的训练脚本和日志读懂 `train.py`，最后用 `inside_gpt2.py` 打开训好的 GPT-2。脚本及完整输出保存在 [ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)。

## 前置要求

- 了解矩阵乘法的形状规则、内积、softmax 与交叉熵；相关概念会在文中用到。
- 会读基本 Python 与 PyTorch 代码，能看懂 `nn.Linear`、`torch.matmul` 和 `softmax` 的调用。

不要求见过 Transformer 结构图、训练过模型、了解具体的位置编码或 attention 方法、写过 CUDA，也不需要 GPU。正文中的代码可以在 CPU 上运行；[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)的训练实验也可以在笔记本上跑。

## 章节目录

1. [Transformer 长什么样——从一句话到下一个 token](/transformer-architecture-from-a-sentence-to-the-next-token.html)
2. [一个 token 的旅程（上）——训练线：从语料到一次参数更新](/transformer-token-journey-training.html)
3. [一个 token 的旅程（下）——推理线：从 prompt 到逐个 token](/transformer-token-journey-inference.html)
4. [手搓 GPT（上）——nanoGPT model.py 逐行解析](/nanogpt-model-py-line-by-line.html)
5. [手搓 GPT（下）——nanoGPT train.py 与训一个会续写的模型](/nanogpt-train-py-and-training-a-model-that-writes.html)
6. [打开训好的 GPT-2——每一层在做什么](/inside-a-trained-gpt2-heads-layers-and-ablation.html)

[系列总结与通关自测](/transformer-principles-series-recap-and-self-test.html)

## 最终目标

读完本系列，能够解释 Transformer 各部件的作用，追踪训练与推理的数据流，在 nanoGPT 和 HuggingFace 实现中找到对应代码，从文本预处理开始训练一个能续写的小模型，并能打开一个训好的模型，用实验判断某个部件在做什么。

## 读完之后

接下来可以读[《现代 LLM 结构：从 GPT-2 到今天的演进》](/llm-architecture-evolution-roadmap-from-gpt2.html)：从熟悉的 GPT-2 出发，继续看今天的模型改了哪些结构，以及这些改动怎样改变成本。
