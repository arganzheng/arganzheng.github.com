---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（02）：一个 token 的旅程——训练线与推理线"
subtitle: "The Dynamic View: What Happens to a Token During Training and During Inference"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch 2.15（2026-10-28）、vLLM v0.27.1（2026-08-11）发布于本文日期之后。

> **本篇在系列中的位置。** 《Transformer 原理与实现》系列的第二篇。[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)给了静态结构，本篇讲 token 怎么流过它：训练线的 teacher forcing 与反向，推理线的 prefill、decode 与 KV cache；[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)把这两条动态线对应到 nanoGPT 的代码。完整地图见[总纲](/transformer-and-llm-structure-implementation-and-evolution.html)。

[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)把 Transformer 的每个方框打开看了一遍，但那是一张**静止**的图。同一台机器在两种场合下的运转方式很不一样：**训练**时一段文本的几千个 token 一起进去、几千个 loss 一起出来、梯度沿原路返回、几十亿参数各挪一小步；**推理**时先把用户的问题一次算完，然后一个字一个字往外吐，每吐一个字只算一个 token。不搞清这两条动态线，就解释不了几件天天碰到的事：为什么训练一次前向能同时算 $$T$$ 个位置的预测、为什么推理"第一个字慢、后面快"、KV cache 到底缓存了什么、为什么训练长上下文时"激活值"比参数本身还占显存。

这一篇用一个 2 层、8 维、16 个词的玩具 GPT 把两条线走通，每一步打印形状和数字；再用一个 $$d = 64$$、4 层的模型，prompt 256 个 token、生成 256 个 token，实测 KV cache 带来的加速：这个配置下约 4 倍，生成越长越大。

本篇要回答的核心问题是：

> **训练时一段 $$T$$ 个 token 的文本进入模型，为什么一次前向就能得到 $$T$$ 个训练信号？推理时为什么前面的 token 不用重算——KV cache 里存的是什么、省了什么、花了什么？[^q0]**

## 一、总览：同一台机器的两种运转方式

本篇按同一份参数的两种用法组织：第二章走训练线，第三章走推理线，两条线各按数据往前走的顺序分节；第四章把训练的前向、prefill、decode 三种走法放回同一张结构图，逐个方框对照计算量和显存。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先走训练线、再走推理线，最后把三种走法放回同一张结构图对照
flowchart TB
    subgraph LINES["两条动态线（第二、三章）"]
        direction TB
        C2["<b>训练线（第二章）</b><br/>• 语料 → batch → logits<br/>• teacher forcing：一次前向 T 个 loss<br/>• 反向、保存激活值、AdamW 更新"]
        C3["<b>推理线（第三章）</b><br/>• prefill 与 decode 的生成循环<br/>• 采样<br/>• KV cache 与上下文长度"]
        C2 -->|"训练好的参数冻结，拿去逐个生成 token"| C3
    end
    C4["<b>同一张结构图的三种走法（第四章）</b><br/>• 训练前向、prefill、decode 逐个方框对照<br/>• 计算量与显存：留下什么、留多久"]
    C3 -->|"两条线放回同一张结构图"| C4
    classDef lines fill:#e3f2fd,stroke:#1565c0;
    classDef cmp fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 lines;
    class C4 cmp;
```

**说明**：

- **训练线**：一段 $$T + 1$$ 个 token 错开一位做输入和目标，一次前向得到 $$T$$ 个 loss；反向要用的激活值一直留到反向结束（[第二章](#二训练线从语料到一次参数更新)）。
- **推理线**：prefill 一次算完 prompt，之后 decode 每步只算 1 个 token；KV cache 让旧 token 不用重算，代价是显存（[第三章](#三推理线从-prompt-到逐个-token)）。
- **三种走法**：同一张结构图、同一份参数，差别集中在位置 embedding 取第几行、attention 的 K、V 从哪里来（[第四章](#四同一张结构图的三种走法)）。

同一份参数有两种用法：训练时它在一个循环里被反复改写，推理时它被冻结、只读。下图左边是训练的一步，右边是一次推理请求：

![同一个模型的两条动态线。左：训练是一个循环——取一个 batch，前向得到 [B, T, V] 的 logits 并沿路保存激活值，B × T 个交叉熵平均成 loss，反向给每个参数一份 .grad，AdamW 更新参数，再取下一个 batch。右：推理时参数冻结——prompt 先做一次 prefill 并把每层的 K、V 写进 cache，然后在「只取最后位置的分布采样一个 token」与「只喂这 1 个 token 做 decode、读写 KV cache」之间循环，直到 EOS](/img/in-post/transformer-02-two-dynamic-lines.svg)

左半边，训练的一步：

- **batch**：从语料里取 $$B$$ 段，每段 $$T + 1$$ 个连续 token。输入是这一段的前 $$T$$ 个，目标是后 $$T$$ 个，两者错开一位，中间 $$T - 1$$ 个重叠，所以一共是 $$T + 1$$ 个而不是 $$2T$$ 个。每步换一批（第二章）。
- **logits**：一次前向的输出，形状 $$[B, T, V]$$，每个位置一行词表分数；$$T$$ 个位置同时各预测自己的下一个 token（第二章）。
- **激活值**：前向每一站的中间结果。反向要用，所以由 Autograd 的计算图持有到反向结束；大小与 $$B \times T$$ 成正比（第二章第 5 节）。
- **loss**：$$B \times T$$ 个交叉熵的平均，一个标量，也是反向的起点（第二章第 5 节）。
- **`.grad`**：`loss.backward()` 给每个参数算出的梯度，与参数同形状，挂在参数自己的 `.grad` 属性上（第二章第 5 节）。
- **AdamW 更新**：优化器读 `.grad`、更新自己为每个参数保存的两份动量（m、v），再原地改写参数；`zero_grad` 之后回到取 batch（第二章第 6 节）。

右半边，一次推理请求：

- **prefill**：prompt 的 $$T$$ 个 token 做一次前向，与训练的前向相同，但只用最后一个位置的分布；同时把每层的 K、V 写进 cache（第三章）。
- **采样**：从最后位置的词表分布里抽出一个 token，接到序列末尾（第三章）。
- **decode**：只喂刚抽出的 1 个 token 做前向，得到下一个分布；与采样交替循环，直到抽到结束符 EOS 或达到长度上限（第三章）。
- **KV cache**：每层、每个已处理 token 的 K 和 V。prefill 写入，decode 每步读全部、追加 1 个 token 的份；请求结束才释放（第三章第 5 节）。

两条线上一共有六种中间量与状态，产生的时机、存放的位置和存活的时间各不相同，显存账和「什么能丢、什么不能丢」都由这三项决定：

| 中间量 / 状态 | 什么时候产生 | 存在哪里 | 活多久 | 哪条线上有 | 大小跟什么成正比 |
|---|---|---|---|---|---|
| 参数 | 构造模型时创建并初始化，或从 checkpoint 载入 | 模型各层的 `nn.Parameter`（玩具模型里如 `wte.weight`、`blocks.0.attn.c_attn.weight`），在模型所在设备的内存里，用 GPU 时就是显存 | 整个训练 / 服务进程；训练时每步被原地改写，推理时只读 | 训练、推理 | 参数量，与 $$B$$、$$T$$ 无关（玩具模型 1,952 个数；Llama-3-8B bf16 16 GB） |
| 激活值 | 前向每一站算出输出时 | Autograd 计算图的节点引用着它们，不挂在模型的属性上 | 到本步 `loss.backward()` 走完为止 | 训练（推理在 `torch.no_grad()` 下不建计算图，中间结果用完即弃） | $$B \times T$$；朴素实现的 attention 权重表是 $$T^2$$ |
| logits | `lm_head` 输出时 | 前向返回的一个 $$[B, T, V]$$ 张量 | 训练：到本步反向结束<br/>推理：取出最后位置采样后丢弃 | 训练、推理 | $$B \times T \times V$$ |
| 梯度 | `loss.backward()` 时 | 每个参数的 `.grad` 属性，与参数同形状、同设备 | 到 `optimizer.zero_grad()` 为止，下一步重新算 | 训练 | 参数量 |
| 优化器状态（m、v） | 第一次 `optimizer.step()` 时为每个参数创建 | 优化器对象的 `state` 字典：每个参数两个同形状张量 `exp_avg`、`exp_avg_sq` | 整个训练过程，每步更新；续训要用，所以随 checkpoint 保存 | 训练 | 2 × 参数量 |
| KV cache | prefill 写入 $$T$$ 个 token 的份，decode 每步追加 1 个 | 每层一对张量，形状 $$[B, h, \text{已有 token 数}, d_h]$$；配套脚本里是每层一个含 `k`、`v` 两个键的字典，推理引擎里是专门管理的显存块 | 一次请求的生成过程；请求结束释放 | 推理 | 层数 × 已有 token 数（Llama-3-8B 128 KiB / token） |

Table: 两条动态线上的六种中间量与状态：何时产生、存在哪里、活多久

两条线共用[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)的全部结构，区别只在"进什么、算几次、留什么"。下面按这张图走：第二章走左半边的训练线，第三章走右半边的推理线，第四章把训练的前向、prefill、decode 三种走法放回那张结构图上，逐个方框对照。

本文的章节安排：

| 章 | 主题 | 节 |
|---|---|---|
| 二 | 训练线：从语料到一次参数更新（图 1 左半边） | 1. 语料的准备：语料 → 一个整数数组<br/>2. 取 batch：整数数组 → 一个 batch<br/>3. 前向：batch → logits<br/>4. teacher forcing：logits → $$T$$ 个 loss<br/>5. loss 与反向：loss → 每个参数的 `.grad`<br/>6. 更新：`.grad` → 新的参数 |
| 三 | 推理线：从 prompt 到逐个 token（图 1 右半边） | 1. 生成是一个循环<br/>2. 生成的前两步：送进什么、抽出什么<br/>3. prefill 与 decode：计算密集与访存密集<br/>4. 采样：从分布里抽一个 token<br/>5. KV cache：为什么旧 token 不用重算<br/>6. 上下文长度：推理时序列能有多长 |
| 四 | 同一张结构图的三种走法 | 1. 逐个方框对照<br/>2. attention 里的矩阵：各算了哪些格子<br/>3. 计算量：一次前向算几个 token<br/>4. 显存：留下什么、留多久<br/>5. 三种走法的对照表 |
| 五 | 本文小结 |  |
| 六 | 自测 | 十二道题 |

Table: 本文的章节安排

玩具模型：$$V = 16$$ 个词、$$d = 8$$、2 层、每层 2 个头、上下文上限 8。结构与 nanoGPT 完全一致（`wte` / `wpe` / `Block` / `ln_f` / `lm_head`），只多了一个可选的 KV cache——配套脚本 `token_journey.py` 就是本文全部数字的来源。下文所有形状、loss、梯度和计时都是这个玩具模型的实际输出，不是运行 nanoGPT 得到的；nanoGPT 的 GPT-2 small 换成 $$V = 50257$$、$$d = 768$$、12 层、上下文 1024，每一站的形状规律完全相同，只是数字变大。

## 二、训练线：从语料到一次参数更新

本章沿[图 1](#一总览同一台机器的两种运转方式) 的左半边走完训练的一步，每一节对应数据往前走的一段：

| 节 | 数据走到哪 | 图 1 里的方框 | 回答的问题 |
|---|---|---|---|
| 1 | 语料 → 一个整数数组 | 取 batch 之前的准备 | 训练读的是什么 |
| 2 | 整数数组 → 一个 batch | batch | 2.1 一段切几个 token<br/>2.2 从哪里切<br/>2.3 $$B$$ 和 $$T$$ 取多大 |
| 3 | batch → logits | 前向、logits | 每一站的形状 |
| 4 | logits → $$T$$ 个 loss | loss | 一次前向为什么有 $$T$$ 个训练信号<br/>每个位置的概率和 loss 怎么算 |
| 5 | loss → 每个参数的 `.grad` | 激活值、反向、`.grad` | 5.1 交叉熵<br/>5.2 反向沿哪条路<br/>5.3 为反向保存的激活值有多大 |
| 6 | `.grad` → 新的参数 | AdamW 更新 | 6.1 一个参数的一步<br/>6.2 `zero_grad`<br/>6.3 一步的完整清单 |

Table: 第二章的顺序：沿图 1 左半边走完训练的一步

### 1. 语料的准备：语料 → 一个整数数组

整份语料先用 tokenizer 编码一次，存成一个整数数组；训练循环只从这个数组里切段，不再接触文字，所以本章的图里画的大多是编号。nanoGPT 的 `prepare.py` 把编码结果写成 `train.bin`（一个 `uint16` 数组），`get_batch` 每次从这个文件里切（[《手搓 GPT（下）》的「数据：`prepare.py` 把文本变成整数」一章](/nanogpt-train-py-and-training-a-model-that-writes.html#二数据preparepy-把文本变成整数)）。

语料有多篇文档时，各篇编码后首尾相接，每篇末尾加一个分隔 token。用 GPT-2 的 tokenizer（tiktoken 的 `gpt2` 编码）处理两篇只有一句话的文档 `The cat sat on the mat.` 和 `The dog chased the cat.`，得到 15 个编号：

| 数组下标 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| token | The | cat | sat | on | the | mat | . | 分隔 | The | dog | chased | the | cat | . | 分隔 |
| 编号 | 464 | 3797 | 3332 | 319 | 262 | 2603 | 13 | 50256 | 464 | 3290 | 26172 | 262 | 3797 | 13 | 50256 |

Table: 两篇文档编码后接成一个数组

**说明**：

- 分隔 token 是 GPT-2 词表的最后一个，编号 50256，nanoGPT 处理 OpenWebText 的 `prepare.py` 在每篇文档后面加一个。
- 同一个词是同一个编号：两个 `cat` 都是 3797，句首的 `The` 都是 464；`the` 和 `The` 是两个 token（262 和 464）。

### 2. 取 batch：整数数组 → 一个 batch

一个 batch 是从上一节的整数数组里切出来的 $$B$$ 段。这一节分三小节：一段切几个 token，从数组的哪里切，$$B$$ 和 $$T$$ 取多大。

#### 2.1 一段切几个 token：T + 1 个

每段切 $$T + 1$$ 个连续 token。下图取 $$B = 2$$、$$T = 5$$：

![取一个 batch（B = 2、T = 5）：语料的 token 序列里切出两段，各 6 个连续 token；每段的前 5 个是输入、后 5 个是目标，两者错开一位；两段的输入行叠成形状 (2, 5) 的 x，目标行叠成形状 (2, 5) 的 y，x 与 y 同一格配成一对，一共 10 对](/img/in-post/transformer-02-batch-slicing.svg)

**说明**：

- 配套脚本 `token_journey.py` 没有语料，直接随机生成 2 × 6 个 0～15 的编号当作切出来的两段，图里的数字就是它生成的。
- 每段切 6 个，送进模型的是前 5 个。这 5 个位置每个都有自己的答案，都参与训练，所以这一步一共有 $$B \times T = 10$$ 个预测。第 6 个 token 不进模型，只当第 5 个位置的答案。
- 两段在语料里的起点互不相干，不必相邻。起点怎么定见[第 2.2 小节](#22-从哪里切随机起点与顺序切段)。

输入和目标各 $$T$$ 个，是同一段里错开一位的两个窗口。图里的第 0 段切出来的 6 个 token 是 `[5, 3, 8, 10, 14, 12]`：

| 这一段里的第几个 token | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| 切出来的 6 个 token | 5 | 3 | 8 | 10 | 14 | 12 |
| 输入：前 5 个 | 5 | 3 | 8 | 10 | 14 | |
| 目标：后 5 个 | | 3 | 8 | 10 | 14 | 12 |

Table: T = 5 时切出 6 个 token：输入和目标是错开一位的两个窗口

**说明**：

- 中间的 3、8、10、14 两边都用到，所以总共是 $$T + 1 = 6$$ 个 token，不是 $$2T = 10$$ 个。
- 多取的那 1 个（12）只当目标：它是输入最后一个位置要预测的答案。只取 $$T$$ 个的话，最后一个位置就没有答案可对。
- 「目标是输入右移一位」指的就是这个错位：输入第 $$i$$ 个位置的答案，是这一段里的第 $$i + 1$$ 个 token。

**段的边界不看句子，也不看文档。** 在第 1 节的数组里取 $$T = 5$$、起点是下标 4 的一段，切出下标 4～9 的 6 个 token：

| 这一段里的第几个 token | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| 切出来的 6 个 token | the | mat | . | 分隔 | The | dog |
| 输入：前 5 个 | the | mat | . | 分隔 | The | |
| 目标：后 5 个 | | mat | . | 分隔 | The | dog |

Table: 一段数据从句子中间开始，跨过两篇文档的边界

**说明**：

- 这一段从第一句的中间开始，到第二句的中间结束，还跨过了文档边界。随机起点和顺序切段都是按下标切，切到哪里算哪里。
- 这样做不影响训练：每个位置的任务都是「根据这一段里它前面的 token 预测下一个」，这个任务不要求前文是完整的句子。段开头的位置前文短，预测得差一些、loss 高一些，[本章第 4 节](#4-teacher-forcinglogits--t-个-loss)的表里「看到」只有 1、2 个 token 的那两行就是这种位置。
- 跨文档的位置同理：分隔 token 之后的 `The`，前文与它无关，相当于一篇新文档的开头。位置 2 的目标是分隔 token，模型从这类样本里学到一篇文档在哪里结束。
- 要求样本完整的是微调：对话、指令数据一条就是一个样本，按样本组 batch，短的样本补 padding，padding 的位置不算 loss。

**微调时怎么补 padding。** 一个 batch 是一个矩形的张量，每一行必须一样长，而微调的样本长短不一，所以把短的样本补到和这个 batch 里最长的一样长。下面两条样本，一条是 6 个 token `[5, 3, 8, 10, 14, 12]`，一条是 4 个 token `[7, 2, 9, 15]`，输入和目标仍然错开一位：

| | 位置 0 | 位置 1 | 位置 2 | 位置 3 | 位置 4 |
|---|---:|---:|---:|---:|---:|
| 样本 0 的输入 | 5 | 3 | 8 | 10 | 14 |
| 样本 0 的目标 | 3 | 8 | 10 | 14 | 12 |
| 样本 1 的输入 | 7 | 2 | 9 | pad | pad |
| 样本 1 的目标 | 2 | 9 | 15 | −100 | −100 |

Table: 两条长短不一的样本补成一个 batch：输入补 pad，目标补 −100

```python title='补过 padding 的 batch 怎么算 loss'
x = torch.tensor([[5, 3, 8, 10, 14],
                  [7, 2, 9,  0,  0]])        # 样本 1 只有 3 个输入，补 2 个 pad（这里用编号 0）
y = torch.tensor([[3, 8, 10, 14, 12],
                  [2, 9, 15, -100, -100]])   # 补出来的位置没有答案，目标写成 -100
# logits 是模型对 x 的前向输出，形状 [2, 5, V]
loss = F.cross_entropy(logits.view(-1, V), y.view(-1), ignore_index=-100)
```

**说明**：

- 输入里补的是一个专门的 pad token 的编号。GPT-2 的词表里没有 pad token，常见做法是拿结束符当 pad 用。
- 目标里补的是 −100，它是 `F.cross_entropy` 的 `ignore_index` 参数的默认值。目标等于这个值的位置不算 loss，取平均时也不进分母：这个 batch 的 loss 是 8 个位置的平均，不是 10 个。
- pad 补在右边。causal mask 让每个位置只读自己和左边的 token，样本 1 的位置 0～2 读不到右边的 pad，它们的输出和不补时一样。
- pad 的位置照样参与前向，算出的 logits 不用。一个 batch 里样本长短差得越多，白算的位置越多，所以微调时常把长度相近的样本放进同一个 batch。
- 预训练没有这一步：每段都切满 $$T + 1$$ 个 token，本来就一样长。

#### 2.2 从哪里切：随机起点与顺序切段

一个 batch 的 $$B$$ 段从语料的哪里取，常见的做法有两种。下图用同一份 25 个 token 的语料，$$B = 2$$、$$T = 4$$，两种方式各走 3 步，每个条是一段送进模型的 4 个输入位置：

![取 batch 的两种方式（B = 2、T = 4，语料 25 个 token，各走 3 步）：随机起点每步独立抽 2 个起点，各步的段互相重叠，也有位置一直没取到；顺序切段每步接着上一步往后取 8 个，每个位置恰好当一次输入，3 步走完一遍语料](/img/in-post/transformer-02-batch-sampling-two-ways.svg)

**随机起点**：每步独立抽 $$B$$ 个起点，从每个起点往后取一段。nanoGPT 的 `get_batch` 是这种取法：

```python title="随机起点：nanoGPT 的 get_batch（略去读文件和搬到 GPU 的部分）"
ix = torch.randint(len(data) - block_size, (batch_size,))
x = torch.stack([data[i : i + block_size] for i in ix])
y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
```

**说明**：

- 任何一个位置都可以当起点。图里语料有 25 个 token，起点可以是 0～20，共 21 个。
- 每次抽取互相独立，所以同一步的两段、不同步的段都可能重叠，也可能有位置很久取不到。图里 3 步之后，位置 5、6、12、14、15 已经取到 2 次，位置 0～2、18、23 还没当过输入。
- 没有「走完一遍语料」这回事，训练多久按步数算。
- 不用记任何状态，三行代码。

**顺序切段**：把语料从头到尾切成互不重叠的段，每步取接下来的 $$B$$ 段，取到末尾回到开头。Karpathy 复现 GPT-2 的 build-nanogpt 用的是这种取法（`DataLoaderLite`），最小的写法是：

```python title="顺序切段的最小写法"
buf = data[pos : pos + B * T + 1]
x = buf[:-1].view(B, T)
y = buf[1:].view(B, T)
pos += B * T
if pos + B * T + 1 > len(data):
    pos = 0
```

**说明**：

- 每步读 $$B \times T + 1$$ 个连续 token，前 $$B \times T$$ 个切成 $$B$$ 行当输入，整体右移一位再切成 $$B$$ 行当目标。每行最后一个位置的答案是下一段的第一个 token。
- 每个 token 恰好当一次输入，走完一遍叫一个 epoch。图里 3 步走完一遍。
- 段的边界是固定的。图里位置 8 每一遍都是一段的第一个 token，位置 11 的前文每一遍都只有 8、9、10 三个。随机起点下，同一个 token 每次落在段里的不同位置，前文有长有短。
- 同一步的 $$B$$ 段在语料里相邻，往往来自同一篇文档，内容相近。所以更常见的做法是先切好段，再把段的顺序打乱后组 batch。Hugging Face 的 `run_clm.py` 就是这样：`group_texts` 切段，DataLoader 每个 epoch 打乱一次。

一个 batch 里的段相邻还是不相邻，对模型的计算没有区别。$$B$$ 段各算各的：attention 只在同一段的 $$T$$ 个位置之间进行，第 0 段的任何位置都看不到第 1 段。把两段取成相邻的，第 1 段也不会把第 0 段当成前文。顺序切段里的「相邻」只是一种不重不漏走完语料的记账方式。

| 对比项 | 随机起点 | 顺序切段 |
|---|---|---|
| 起点怎么定 | 每步随机抽 $$B$$ 个 | 接着上一步结束的位置，每段往后挪 $$T$$ |
| 段与段是否重叠 | 可能重叠 | 不重叠 |
| 能切出多少种不同的段（语料 $$N$$ 个 token） | 约 $$N$$ 种，每个位置都能当起点 | 约 $$N / T$$ 种 |
| 走完一遍语料 | 没有这个概念，按步数算 | 约 $$N / (B \times T)$$ 步一遍 |
| 同一个 token 的前文长度 | 每次取到时不同 | 每一遍都相同 |
| 同一步里的 $$B$$ 段 | 来自语料各处 | 相邻；切好后打乱则来自各处 |
| 要记的状态 | 无 | 当前位置 `pos` |
| 例子 | nanoGPT | build-nanogpt、Hugging Face `run_clm.py` |

Table: 取 batch 的两种方式对比

语料小、要反复训练很多遍时，随机起点写起来最省事，每次切出的段也不一样。语料大到只过一遍左右时，顺序切段能保证每个 token 都用到一次、不重复。[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)用的是随机起点（[该文的「`get_batch`：穷人的 DataLoader」一章](/nanogpt-train-py-and-training-a-model-that-writes.html#五get_batch穷人的-dataloader)）。

#### 2.3 B 和 T 取多大

$$B$$ 和 $$T$$ 的大小由显存和算力决定，没有固定的公式。两个数各自影响的东西：

- **$$T$$**：上限是模型的上下文长度，预训练通常取满（[第三章第 6 节](#6-上下文长度推理时序列能有多长)）。$$T$$ 越大，一段里前文长的样本越多；attention 的算量按 $$T^2$$ 增长。
- **$$B$$**：一步处理 $$B \times T$$ 个位置，loss 和梯度是这些位置的平均。$$B$$ 越大，梯度里的随机波动越小，一步占的显存和时间也越多（[本文「为反向保存的东西：激活值」一节](#53-为反向保存的东西激活值)：激活值的占用正比于 $$B \times T$$）。
- **显存放不下想要的 $$B$$ 时用梯度累积**：连续算几个小 batch，梯度加在一起再更新一次，效果相当于一个大 batch（[《手搓 GPT（下）》的「训练循环：逐行」一章](/nanogpt-train-py-and-training-a-model-that-writes.html#九训练循环逐行)）。

| 配置 | $$B$$ | $$T$$ | 一次更新用到的 token 数 |
|---|---:|---:|---:|
| 本文的玩具模型 | 2 | 5 | 10 |
| nanoGPT 莎士比亚字符级（`config/train_shakespeare_char.py`） | 64 | 256 | 16,384 |
| nanoGPT 复现 GPT-2 small（`config/train_gpt2.py`，8 张卡） | 12，累积 5 × 8 = 40 个 batch | 1024 | 491,520 |

Table: 三种配置的 B、T 与一次更新用到的 token 数

复现 GPT-2 small 时，一张卡放不下更大的 $$B$$，每个 batch 只有 12 段；靠 8 张卡各累积 5 个 batch，一次更新用到约 49 万个 token。

### 3. 前向：batch → logits

把第 2 节切出的输入 `x`（形状 $$[2, 5]$$）送进模型，让 `token_journey.py` 把每一站的输出形状打印出来：

```text title='B=2、T=5 时每一站的输出形状'
输入 idx: (2, 5)  目标 targets: (2, 5)
  wte 查表                                 (2, 5, 8)      ← 每个 token 一个 8 维向量
  wpe 查表                                 (5, 8)         ← 5 个位置各一个向量，广播加到每段上
  block0.attn.c_attn（QKV 合在一起）        (2, 5, 24)     ← 3 × 8：Q、K、V 一次算出再切开
  block0.attn 输出                         (2, 5, 8)
  block0.mlp.c_fc（放大 4 倍）              (2, 5, 32)
  block0.mlp 输出                          (2, 5, 8)
  block0 输出（残差流）                     (2, 5, 8)
  block1 ……                                (2, 5, 8)
  ln_f                                     (2, 5, 8)
  lm_head → logits                         (2, 5, 16)     ← 每个位置 16 个分数
loss（标量）: 2.7805   ≈ ln(16) = 2.7726
```

下图画的是这份输出，条的宽度代表最后一维的大小：

![训练前向每一站的输出形状（B = 2、T = 5、d = 8、V = 16，数字取自上面的输出）：输入 idx 是 (2, 5) 的整数编号；wte 查表得 (2, 5, 8)，加上 (5, 8) 的位置向量；每个 block 里 c_attn 临时变宽到 (2, 5, 24) 再切成 Q、K、V，attention 输出回到 (2, 5, 8)，FFN 的 c_fc 放大到 (2, 5, 32) 再压回 (2, 5, 8)；两层之后 ln_f 仍是 (2, 5, 8)，lm_head 得到 (2, 5, 16) 的 logits，最后平均成一个标量 loss](/img/in-post/transformer-02-shape-flow.svg)

**说明**：

- 从 `wte` 到 `ln_f`，形状一直是 $$[B, T, d] = [2, 5, 8]$$——[《Transformer 长什么样》的「把它们叠起来」一章](/transformer-architecture-from-a-sentence-to-the-next-token.html#十把它们叠起来)说的"每个方框输入输出相同"在这里变成一列相同的数字；只有两处临时变宽（QKV 合并成 $$3d$$、FFN 放大到 $$4d$$）又缩回来。
- `lm_head` 之后是 $$[B, T, V] = [2, 5, 16]$$：**每个位置**都有一个词表分布，不只是最后一个。下一节的 teacher forcing 用的就是这一点。
- 随机初始化的 loss 恰好约等于 $$\ln V = \ln 16 = 2.77$$：模型还什么都不会，每个位置在 16 个词里均匀乱猜，交叉熵就是 $$\ln V$$（《[算法工程师的数学（05）：从最大似然到交叉熵——第一个要会推的 loss](/from-maximum-likelihood-to-cross-entropy.html)》）。GPT-2 词表 50257，训练开始时 loss 约 10.8，同理。
- loss 取指数叫**困惑度**（perplexity）：$$e^{2.77} = 16$$，相当于模型每个位置在 16 个 token 里均匀地猜。loss 降到 1.39 时困惑度是 4，相当于在 4 个里猜。

### 4. Teacher forcing：logits → T 个 loss

logits 的形状是 $$[2, 5, 16]$$：每段的 5 个位置各有一行 16 个分数，各自预测自己的下一个 token。第 0 段的输入是 `[5, 3, 8, 10, 14]`，目标是 `[3, 8, 10, 14, 12]`，5 个位置各预测一次、各算一个 loss：

| 位置 | 看到 | 预测 | 正确答案 | 模型给它的概率 | loss |
|---|---|---|---|---|---|
| 0 | `[5]` | 第 1 个 token | 3 | 0.068 | 2.693 |
| 1 | `[5, 3]` | 第 2 个 token | 8 | 0.065 | 2.734 |
| 2 | `[5, 3, 8]` | 第 3 个 token | 10 | 0.062 | 2.783 |
| 3 | `[5, 3, 8, 10]` | 第 4 个 token | 14 | 0.062 | 2.778 |
| 4 | `[5, 3, 8, 10, 14]` | 第 5 个 token | 12 | 0.061 | 2.803 |

Table: Teacher forcing：目标是输入右移一位，T 个位置各一个 loss

$$T$$ 个 loss 的平均是 2.7583，两段一起平均就是第 3 节输出里的 2.7805。

**「模型给它的概率」和「loss」两列怎么算。** 概率不是存在哪里的一个数，是每次前向用当前的参数现算出来的。以位置 0 为例：

1. 输入 token 5 查 `wte` 得到一个向量，位置 0 查 `wpe` 得到一个向量，两者相加，经过两个 block、`ln_f`、`lm_head`，得到 16 个分数（`logits[0, 0]`），词表里每个 token 一个。这一步只用到输入和参数，没有用到正确答案。
2. 16 个分数过 softmax 变成 16 个概率：每个分数 $$z$$ 取 $$e^z$$，再除以 16 个 $$e^z$$ 的和。token 3 的分数是 0.076，$$e^{0.076} = 1.078$$，16 个 $$e^z$$ 的和是 15.935，概率是 $$1.078 / 15.935 = 0.0677$$。
3. 正确答案是目标 `y` 在这个位置的值，这里是 3。它只在这一步用到：决定从 16 个概率里取哪一个。取出编号 3 的概率 0.0677，表里写成 0.068。
4. loss 是这个概率的负对数：$$-\ln 0.0677 = 2.693$$。

```python title='位置 0 的概率和 loss'
probs = F.softmax(logits[0, 0], dim=-1)   # 16 个概率
p = probs[3]                              # 正确答案 3 的概率
loss = -torch.log(p)
```

```text title='位置 0 的 16 个分数和 16 个概率（token_journey.py 的输出）'
位置 0 的 16 个 logits（下标 = token 编号）:
  0:+0.056  1:-0.024  2:+0.041  3:+0.076  4:+0.001  5:+0.094  6:-0.054  7:-0.015
  8:+0.025  9:-0.043  10:-0.035  11:-0.123  12:-0.044  13:-0.064  14:-0.002  15:+0.022
  softmax：token 3 的 e^z = 1.078，16 个 e^z 的和 = 15.935，概率 = 1.078 / 15.935 = 0.0677
位置 0 的 16 个概率（下标 = token 编号）:
  0:0.066  1:0.061  2:0.065  3:0.068  4:0.063  5:0.069  6:0.059  7:0.062
  8:0.064  9:0.060  10:0.061  11:0.055  12:0.060  13:0.059  14:0.063  15:0.064
  和 = 1.000；均匀乱猜是 1/16 = 0.0625；正确答案 3 的概率 0.0677，loss = -ln(0.0677) = 2.693
```

![位置 0 的 16 个概率：编号 0～15 各一根柱子，都在均匀乱猜的 1/16 = 0.0625 附近；正确答案是编号 3，概率 0.0677，这个位置的 loss 是 −ln 0.0677 = 2.693](/img/in-post/transformer-02-position0-probabilities.svg)

**说明**：

- 其余 4 行的算法相同，换成各自位置的 16 个概率和各自的正确答案。
- 模型还没训练，参数是随机初始值，16 个分数都接近 0，16 个概率都在 $$1/16 = 0.0625$$ 附近，所以 5 个 loss 都在 $$\ln 16 = 2.77$$ 附近。
- 正确答案的概率越接近 1，loss 越接近 0。为什么用负对数见[第二章第 5.1 小节](#51-交叉熵)。

**训练怎样改变这个概率。** 概率由参数算出，训练改的是参数：反向算出每个参数的梯度（[第二章第 5 节](#5-loss-与反向loss--每个参数的-grad)），优化器按梯度把参数改一点（[第二章第 6 节](#6-更新grad--新的参数)）。下一次前向，同样的输入算出的 16 个分数就不一样了，概率也跟着变。配套脚本在同一个 batch 上连续更新 100 步，每步之后重新前向一次：

```text title='同一个 batch 连续更新，位置 0 上正确答案 3 的分数、概率和 loss（token_journey.py 的输出）'
同一个 batch 连续更新：位置 0（看到 [5]，正确答案 3）的 logit、概率和 loss
  更新   0 步：token 3 的 logit +0.076  概率 0.068  位置 0 的 loss 2.693  batch 的 loss 2.7805
  更新   1 步：token 3 的 logit +0.091  概率 0.070  位置 0 的 loss 2.659  batch 的 loss 2.6832
  更新   2 步：token 3 的 logit +0.161  概率 0.075  位置 0 的 loss 2.585  batch 的 loss 2.6218
  更新   5 步：token 3 的 logit +0.395  概率 0.094  位置 0 的 loss 2.365  batch 的 loss 2.4186
  更新  10 步：token 3 的 logit +0.710  概率 0.129  位置 0 的 loss 2.051  batch 的 loss 2.0713
  更新  20 步：token 3 的 logit +1.506  概率 0.244  位置 0 的 loss 1.409  batch 的 loss 1.3909
  更新  50 步：token 3 的 logit +4.346  概率 0.868  位置 0 的 loss 0.142  batch 的 loss 0.1579
  更新 100 步：token 3 的 logit +6.200  概率 0.981  位置 0 的 loss 0.019  batch 的 loss 0.0190
```

![同一个 batch 更新 100 步前后位置 0 的 16 个概率：更新前都在 1/16 附近，正确答案 3 的概率是 0.068；100 步之后概率集中到编号 3，为 0.981。下面的表是更新 0、1、2、5、10、20、50、100 步之后正确答案 3 的概率和位置 0 的 loss](/img/in-post/transformer-02-probability-over-training.svg)

**说明**：

- 没有哪一步直接去改 0.068 这个数。每一步改的是模型的 1,952 个参数，概率是改完之后重新前向算出来的。
- token 3 的分数从 +0.076 升到 +6.200，比其余 15 个高出一截，softmax 之后概率就集中到 3。
- 这里反复用同一个 batch，是为了看清一个位置上的变化；模型只是把这 10 个答案背了下来。真实训练每步换一批，同一段前文后面在语料里可能跟着不同的 token，正确答案的概率不会都升到 1，而是接近语料里各个 token 在这段前文之后实际出现的比例。

![训练的一步：输入 The cat sat on the 的五个位置经过一次前向同时得到五个词表分布，目标是输入右移一位 cat sat on the mat，每个位置一个 −log p，平均成这一步的 loss；反向传播沿同一条路走回去，每个参数得到 .grad](/img/in-post/transformer-02-training-step-teacher-forcing.svg)

为什么一次前向能同时得到 5 个训练信号，而不是像推理那样一个一个来？两个条件：

1. **causal mask**（[《Transformer 长什么样》的「为什么 mask：只能看左边」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#5-为什么-mask只能看左边)）保证位置 $$i$$ 的输出只用了 token $$0..i$$ 的信息——所以位置 2 的预测"看到 [5, 3, 8] 预测下一个"，和推理时只有这三个 token 的情形**完全一样**，没有偷看答案。
2. **输入用真实文本，而不是模型自己刚预测的 token**。位置 3 的输入是真实文本里的 `10`，不是模型在位置 2 预测出来的那个 token。如果要等位置 2 预测完、把预测结果当作位置 3 的输入，5 个位置就得一个一个算；直接把真实文本喂进去，5 个位置互不依赖，可以并行算。这个做法叫 **teacher forcing**（老师把正确的前文直接喂给学生）。

于是一段 $$T$$ 个 token 的输入提供 $$T$$ 个训练样本，成本只是一次前向。这是 decoder-only 训练效率高的根本原因（《Transformer 长什么样》的「为什么 mask：只能看左边」一节提过这一点）。代价是训练时模型的前文全是真实文本，从没见过自己生成的前文；推理时前文是它自己生成的，错一个 token，后面就可能越错越远（exposure bias）。强化学习让模型在自己生成的文本上拿到反馈，见[《后训练（03）：在线 RL：PPO、GRPO 与 RLHF 三件套》](/online-rl-ppo-grpo-and-the-rlhf-trio.html)。

**这 $$T$$ 个样本的前文长度各不相同，依次是 1、2、……、$$T$$ 个 token。**

![一段 T = 5 的输入里的 5 个训练样本：位置 0 的样本只看到 5、目标是 3，位置 1 看到 5、3、目标是 8，……，位置 4 看到全部 5 个 token、目标是 12；前文长度依次是 1、2、3、4、5 个 token，右边的 token 被 causal mask 遮住](/img/in-post/transformer-02-prefix-lengths.svg)

**说明**：

- 每一行是一个训练样本：蓝色的 token 是它的前文，橙色的是它要预测的答案。5 行就是本节开头那张表的「看到」和「正确答案」两列。
- 5 行在同一次前向里算出，输入只送进去一次。灰色的 token 没有被删掉，是 causal mask 让这个位置的 attention 读不到它们。
- 所以训练练的不只是「看满 $$T$$ 个 token 之后预测下一个」。前文 1 个、2 个、……、$$T$$ 个 token 的情形，每一段数据都各练一次。nanoGPT 训练 GPT-2 small 时 $$T = 1024$$，一段数据里有前文长度 1～1024 的 1024 个样本。
- 推理时 prompt 不必凑满上下文长度：只要不超过训练用过的 $$T$$，这个长度在训练时就出现过（[第三章第 6.1 小节](#61-两个限制结构上的上限与训练用过的-t)）。
- 前文越短，能用的信息越少。训练好的模型在一段开头几个位置上的 loss 比后面的位置高；这里 5 个 loss 都在 2.77 附近，是因为模型还没训练，每个位置都在乱猜。

### 5. loss 与反向：loss → 每个参数的 .grad

#### 5.1 交叉熵

每个位置的 loss 是 $$-\log p_i(y_i)$$（《[算法工程师的数学（05）：从最大似然到交叉熵——第一个要会推的 loss](/from-maximum-likelihood-to-cross-entropy.html)》讲了它为什么是这个形状）：

- $$p_i$$ 是位置 $$i$$ 的词表分布，玩具模型里是 16 个概率。它是这个位置的 16 个 logits 过 softmax 得到的，每次前向用当前的参数现算。
- $$y_i$$ 是位置 $$i$$ 的正确答案，一个 token 编号，来自目标 `y`。
- $$p_i(y_i)$$ 是从 16 个概率里取出正确答案对应的那一个。

[第二章第 4 节](#4-teacher-forcinglogits--t-个-loss)算过位置 0：16 个概率里编号 3 的那个是 0.0677，loss 是 $$-\ln 0.0677 = 2.693$$；那一节还量了它怎样随训练升到 0.981。$$B \times T$$ 个 loss 取平均，得到一个标量——训练日志里那个数。

代码上就是一行：

```python title='交叉熵一行：F.cross_entropy'
loss = F.cross_entropy(logits.view(-1, V), targets.reshape(-1))   # [B·T, V] 对 [B·T]
```

`logits` 从 $$[2, 5, 16]$$ 拍平成 $$[10, 16]$$，`targets` 拍平成 $$[10]$$，10 个位置一起算。

![交叉熵之前的拍平：形状 (2, 5, 16) 的 logits 是两段各 5 个位置、每个位置一行 16 个分数，拍平成 10 行 16 列，第 0 段的 5 行在前、第 1 段的 5 行在后；targets 从 2 行 5 列拍平成 10 个数，与 10 行一一对应，每一行里正确答案所在的列就是同一行的 target](/img/in-post/transformer-02-flatten-logits.svg)

**说明**：

- 拍平只改形状，不改数。第 0 段的 5 行在前，第 1 段的 5 行在后，第 $$b$$ 段位置 $$t$$ 的那一行排到第 $$5b + t$$ 行。`targets` 按同样的顺序拍平，所以每一行 logits 配的还是它自己的正确答案。
- 要拍平，是因为 `F.cross_entropy` 按「一行一个样本」收输入：logits 是 $$[N, C]$$（$$N$$ 个样本、每个样本 $$C$$ 个类别的分数），目标是 $$[N]$$（每个样本一个类别编号）。这里 $$N = B \times T = 10$$，$$C = V = 16$$。
- 可以拍平，是因为 10 个位置的 loss 各算各的：每一行只用自己的 16 个分数和自己的答案，不管它来自哪一段、哪个位置。10 个 loss 最后取平均，分不分段结果一样。
- 不拍平、直接传 $$[2, 5, 16]$$ 会报错。输入多于两维时，`F.cross_entropy` 把第 1 维当作类别，$$[2, 5, 16]$$ 被读成「5 个类别」，和 $$[2, 5]$$ 的目标对不上。

> [!WARNING] 一个真实的坑：切片得到的 targets 不能用 view
> 这里 `targets` 是 `idx[:, 1:]` 切出来的，在内存里不连续，用 `.view(-1)` 会报错，要用 `.reshape(-1)`。[《PyTorch 深度实践（02）：Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲的 stride 问题在训练代码里长这样。

#### 5.2 反向沿哪条路

`loss.backward()` 从这个标量出发，沿前向的每一步反着走一遍（《[深度学习基础（03）：反向传播——手推一个两层网络](/backpropagation-by-hand.html)》的链式法则、[《PyTorch 深度实践（03）：自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)的 Autograd）：lm_head → `ln_f` → block1 的 FFN → block1 的 attention → block0 …… → `wpe`、`wte`。每个参数拿到一份和自己同形状的梯度：

```text title='backward 后每个参数拿到同形状的梯度'
  wte.weight                   参数 (16, 8)      梯度范数 1.0940
  wpe.weight                   参数 (8, 8)       梯度范数 0.6659
  blocks.0.ln_1.weight         参数 (8,)         梯度范数 0.0009
  blocks.0.attn.c_attn.weight  参数 (24, 8)      梯度范数 0.0493
  ……共 28 个参数张量、1,952 个数，每个都有 .grad
```

反向过 attention 时，梯度会**沿着注意力权重流回被关注的 token**：位置 4 的 loss 会通过 attention 权重影响 token 0 的表示。梯度从位置 4 到 token 0 只过一次 attention，中间不经过位置 1～3。RNN 的梯度也能传到远处的 token，但要沿时间一步一步往回乘，每过一步都可能变小（《[深度学习基础（10）：RNN——从 LSTM 到 attention 的诞生](/rnn-lstm-and-the-birth-of-attention.html)》）。

用[《Transformer 长什么样》的「六步手算：d = 4、T = 3」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-六步手算d--4t--3)看这条路。那里 t2 的输出是 $$\text{out}_2 = 0.27\,v_0 + 0.27\,v_1 + 0.45\,v_2$$。设 loss 对 $$\text{out}_2$$ 的梯度是 $$g = (1, 0, 0, 0)$$（反向从上游传下来的一个向量），按链式法则，每个 $$v_j$$ 拿到的梯度就是它的权重乘 $$g$$：

$$
\frac{\partial L}{\partial v_j} = P_{2j}\, g \quad\Rightarrow\quad v_0: (0.27, 0, 0, 0),\;\; v_1: (0.27, 0, 0, 0),\;\; v_2: (0.45, 0, 0, 0)
$$

正向时谁被关注得多，反向时谁拿到的梯度就多。一个 token 的 value 会被它右边**所有**位置看，所以它的梯度是所有这些位置的贡献之和。写成循环：

```python title='attention 反向：value 的梯度是各 query 位置按权重回传之和'
for j in range(T):                       # 被看的 token
    for c in range(d):
        dV[j][c] = sum(P[i][j] * dOut[i][c] for i in range(T))   # 沿 query 维求和
```

如果三个位置的输出都收到 $$g = (1, 0, 0, 0)$$，t0 的 value 拿到的第一维梯度是 $$1 + 0.12 + 0.27 = 1.39$$（t0、t1、t2 三行在第 0 列的权重之和），t1 是 $$0.88 + 0.27 = 1.15$$，t2 只有 $$0.45$$：越靠前的 token 被越多的位置看，收到的训练信号也越多。梯度同样会经过 $$P$$ 流回 $$Q$$ 和 $$K$$（改变"该看谁"），推导步骤多一些，这里只看 $$V$$ 这一支。

#### 5.3 为反向保存的东西：激活值

链式法则要用到前向的中间结果——算 $$W_1$$ 的梯度要有 FFN 的输入、算 $$V$$ 投影的梯度要有 attention 权重。所以前向时这些中间量不能丢，要一直留到反向用完。它们统称**激活值**（activations），每层要留：LayerNorm 的输入、Q / K / V、attention 权重 $$[B, h, T, T]$$、FFN 的 $$4d$$ 维中间量、各处的残差流……

激活值的大小与 $$B \times T$$ **成正比**，参数的大小与 $$B$$、$$T$$ 无关。玩具模型看不出来，换成 Llama-3-8B、$$B = 1$$、$$T = 8192$$、bf16（每个数 2 字节）粗算一遍。它的形状：32 层，$$d = 4096$$，32 个 query 头，K、V 各 1024 维（GQA，8 个 KV 头 × 128），FFN 中间层 14336 维、三个矩阵（gate、up、down）。只数反向一定要用到的大块，不数 LayerNorm 的均值方差、mask 这些小东西：

| 每层要留的东西 | 每个 token 多少个数 | 每层（8192 个 token） | 32 层 |
|---|---:|---:|---:|
| 两个 LayerNorm 各自的输入与输出 | $$4 \times 4096 = 16{,}384$$ | 0.25 GiB | 8 GiB |
| Q、K、V | $$4096 + 1024 + 1024 = 6{,}144$$ | 0.09 GiB | 3 GiB |
| attention 输出（$$W_O$$ 的输入） | 4,096 | 0.06 GiB | 2 GiB |
| FFN：gate、up 的输出，SiLU 的输出，相乘的结果 | $$4 \times 14336 = 57{,}344$$ | 0.88 GiB | 28 GiB |
| 小计（随 $$T$$ 线性增长） | 83,968 | 1.28 GiB | **41 GiB** |
| attention 权重 $$P$$：$$[h, T, T]$$ | $$32 \times 8192 = 262{,}144$$ | 4 GiB | **128 GiB** |

Table: Llama-3-8B、B = 1、T = 8192 训练时每层为反向保存的激活值（bf16 粗算）

参数只有 16 GB，而光是线性增长的那部分就有 41 GiB；朴素实现还要再存每层一张 $$[h, T, T]$$ 的权重表，每层 4 GiB（$$32 \times 8192^2 \times 2$$ 字节），32 层 128 GiB，而且随 $$T^2$$ 增长。FlashAttention 不存这张表，反向时重算，于是只剩那 41 GiB 左右（另加最后一层 $$[T, V]$$ 的 logits：$$8192 \times 128256$$ 个数，fp32 时 3.9 GiB）。推理时同一条 8K 的请求，KV cache 只要 1 GiB（第三章第 5.3 小节）。

同样的上下文长度，训练占的显存比推理多几十倍，所以有"激活值重算"（activation checkpointing：前向只留每层的输入，反向时把这一层再算一遍，用时间换显存）这类技术。[《大规模训练工程（01）：训练任务的状态解剖——显存账与 MFU》](/training-state-anatomy-memory-and-mfu.html)把参数、梯度、优化器状态、激活值四块放在一起算，[《大规模训练工程（07）：千卡配置实战——并行搭配、micro-batch、激活重计算与 MFU 调优》](/thousand-gpu-configuration-and-mfu-tuning.html)讲怎么在重算与显存之间取舍。

![前向与反向的配合：第一行是前向，从 wte + wpe 经 block0、block1、ln_f、lm_head 走到 loss；第二行是每一站在前向时存下的激活值（token 编号和位置编号、LayerNorm 的输入、Q/K/V、attention 权重、FFN 中间量、ln_f 的输出、logits 和目标）；第三行是反向，从交叉熵的反向出发，依次经过 lm_head、ln_f、block1、block0，最后到查表的反向，每一站读本站存下的激活值、收到右边一站传来的梯度，算出本站参数的 .grad，再把梯度传给左边一站](/img/in-post/transformer-02-forward-backward-activations.svg)

**说明**：

- 反向是一站一站往回走的：loss → `lm_head` → `ln_f` → block1 → block0 → `wte` / `wpe`。loss 不直接连到任何一站的 `.grad`，最左边的 `wte`、`wpe` 要等梯度穿过前面所有站才拿到自己的 `.grad`。
- 每一站做两件事：用右边传来的梯度和本站存下的激活值，算出本站参数的 `.grad`；再算出对本站输入的梯度，传给左边一站。
- 一站的反向算完，这一站存下的激活值就可以释放。
- loss 这一站没有参数，它只把反向的起点（loss 对自己的导数 1）变成对 logits 的梯度。
- 玩具模型和 nanoGPT 的 `lm_head` 与 `wte` 共用一个权重矩阵，图里这两站的 `.grad` 是同一个张量：`lm_head` 的反向先加进一份，查表的反向再加进一份。

### 6. 更新：.grad → 新的参数

有了每个参数的 `.grad`，优化器把参数沿梯度的反方向改一点（[《深度学习基础（06）：优化器——从 SGD 到 AdamW 与学习率调度》](/optimizers-from-sgd-to-adamw.html)推导了 AdamW）。这一节取一个参数，把这一步里读写的每个数列出来。

#### 6.1 一个参数的一步：梯度、m、v 与改动

AdamW 不是直接从参数里减去「学习率 × 梯度」。它为每个参数另存两个同形状的张量：

- **m**（PyTorch 里叫 `exp_avg`）：梯度的滑动平均，记的是这个参数最近一直往哪边改。
- **v**（PyTorch 里叫 `exp_avg_sq`）：梯度平方的滑动平均，记的是这个参数的梯度最近有多大。

每一步对每个参数 $$w$$ 做四件事。$$g$$ 是它的 `.grad`，$$t$$ 是第几步；配套脚本取学习率 $$\text{lr} = 0.01$$，其余用 PyTorch 的默认值：$$\beta_1 = 0.9$$、$$\beta_2 = 0.999$$、$$\epsilon = 10^{-8}$$、权重衰减系数 $$\lambda = 0.01$$。

1. 权重衰减：$$w \leftarrow w - \text{lr} \cdot \lambda \cdot w$$
2. 更新两个滑动平均：$$m \leftarrow \beta_1 m + (1 - \beta_1)\, g$$，$$v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2$$
3. 修正：$$\hat m = m / (1 - \beta_1^t)$$，$$\hat v = v / (1 - \beta_2^t)$$
4. 改参数：$$w \leftarrow w - \text{lr} \cdot \hat m / (\sqrt{\hat v} + \epsilon)$$

配套脚本取 `wte.weight` 第 3 行（token 3 的向量）的前 4 个数，打印它们在第 1 步里的每个量，再按上面四件事手算一遍，与优化器写回的结果对比：

```text title='wte.weight 第 3 行前 4 个数在 AdamW 第 1 步里的每个量（token_journey.py 的输出）'
wte.weight[3, 0:4]（token 3 的向量的前 4 个数）在这一步里：
  更新前的参数 w            +0.01330  -0.01570  +0.02719  -0.00781
  梯度 g = .grad            +0.14148  +0.07757  -0.12892  -0.07406
  m = exp_avg    = 0.1 g    +0.014148  +0.007757  -0.012892  -0.007406
  v = exp_avg_sq = 0.001 g² 2.002e-05  6.018e-06  1.662e-05  5.485e-06
  修正后 m̂ = m / 0.1        +0.14148  +0.07757  -0.12892  -0.07406
  修正后 √v̂ = √(v / 0.001)  0.14148  0.07757  0.12892  0.07406
  Adam 的一步 lr·m̂/(√v̂+eps) +0.01000  +0.01000  -0.01000  -0.01000
  权重衰减 lr·wd·w          +0.0000013  -0.0000016  +0.0000027  -0.0000008
  手算的新参数              +0.00329  -0.02570  +0.03719  +0.00219
  优化器写回的新参数        +0.00329  -0.02570  +0.03719  +0.00219
梯度很小的参数 blocks.0.ln_1.weight[0]：梯度 -0.000170，参数 1.00000 → 1.00990，变化 +0.00990
```

![AdamW 走一步读写的对象：上面是模型里的参数 wte.weight，有更新前的 .data 和这一步的 .grad；中间是优化器为它保存的状态 exp_avg、exp_avg_sq 和 step；优化器先读 .grad 更新这两个张量，再用它们算出这一步的改动，原地改写同一个参数的 .data。4 个数的改动大小都约等于学习率 0.01，方向与梯度相反](/img/in-post/transformer-02-adamw-step.svg)

**说明**：

- **m、v 存在优化器里，不在模型里。** `optimizer.state` 是一个以参数为键的字典，第一次 `step()` 时为每个参数创建 `exp_avg`、`exp_avg_sq`，初值全是 0。续训要接着用它们，所以 checkpoint 里除了参数还要存优化器状态。
- **第 1 步的改动大小等于学习率。** m、v 从 0 开始平均，第 1 步分别只有 $$0.1\,g$$ 和 $$0.001\,g^2$$；第 3 件事除以 0.1 和 0.001，把它们修正回 $$g$$ 和 $$g^2$$。第 4 件事于是变成 $$\text{lr} \cdot g / \lvert g \rvert$$：大小是 lr，方向与梯度相反。4 个数的梯度从 0.074 到 0.141 不等，改动都是 0.01000。
- **改动的大小与梯度的大小无关。** `blocks.0.ln_1.weight[0]` 的梯度只有 0.00017，是上面那几个的几百分之一，第 4 件事照样改了 0.01。SGD 的改动是 $$\text{lr} \cdot g$$，它只会改 0.0000017。
- **之后的步里，m、v 是多步梯度的平均。** 一个参数的梯度连续几步方向相同，m 接近梯度本身，改动接近 lr；方向来回变，m 里正负相抵，改动变小。
- **权重衰减在第 1 件事里起作用**，只按参数自己的大小缩小它，与梯度无关。`wte.weight` 这 4 个数在 0.01～0.03 之间，衰减量是 0.000001 量级，比 0.01 的改动小四个数量级。`ln_1.weight[0]` 是 1.0，衰减量是 $$0.01 \times 0.01 \times 1.0 = 0.0001$$，所以它的变化是 $$+0.01 - 0.0001 = +0.0099$$。
- **梯度一直是 0 的参数只剩权重衰减。** [第三章第 6.1 小节](#61-两个限制结构上的上限与训练用过的-t)里 `wpe` 的第 5～7 行，m、v 一直是 0，第 4 件事的改动是 0，每一步只被第 1 件事按比例缩小一点。
- nanoGPT 只对矩阵和 embedding 做权重衰减，偏置和 LayerNorm 的参数不做（[《手搓 GPT（上）》的「configure_optimizers 与 estimate_mfu」一章](/nanogpt-model-py-line-by-line.html#十configure_optimizers-与-estimate_mfu)）；玩具脚本用的是 PyTorch 的默认设置，所有参数都衰减。

#### 6.2 zero_grad：梯度是累加的

`loss.backward()` 不是把梯度写进 `.grad`，而是**加**到 `.grad` 上。配套脚本在参数不变的情况下，对同一个 batch 连着反向两次，中间不清零：

```text title='不调 zero_grad 连续反向两次：.grad 翻倍（token_journey.py 的输出）'
不调 zero_grad，同一个 batch 再反向一次（参数没变）：
  第 1 次反向之后的 .grad   +0.14148  +0.07757  -0.12892  -0.07406
  第 2 次反向之后的 .grad   +0.28296  +0.15515  -0.25784  -0.14812   是第 1 次的 2.0 倍
```

**说明**：

- 训练循环每一步都要调 `optimizer.zero_grad()`。漏掉的话，这一步的 `.grad` 里混着之前所有步的梯度，更新方向就不对了。
- 累加本身是有用的：梯度累积就是连续几次 `backward()` 不清零，攒够了再 `step()` 一次（[第二章第 2.3 小节](#23-b-和-t-取多大)）。
- 一个张量在计算图里被用了两次，两份梯度也是这样加在一起的。`lm_head` 与 `wte` 共用的那个权重矩阵就是这种情况（[第二章第 5.3 小节](#53-为反向保存的东西激活值)的图）。

#### 6.3 更新前后的 loss 与一步的完整清单

1,952 个参数都按上面的四件事改了一遍。同一个 batch 再前向一次：

```text title='AdamW 走一步：同一 batch 更新前后的 loss'
  更新前 2.7805 → 更新后 2.6832（同一 batch；真实训练每步换一个新 batch）
```

loss 降了 0.1。这是在**同一个 batch** 上量的，只说明更新方向对；模型有没有进步要看没训练过的数据上的 loss（[《LLM 时代的经典机器学习（01）：什么是学习——划分、泛化、过拟合与偏差-方差》](/what-is-learning-splits-generalization-and-bias-variance.html)讲训练集与验证集）。

到这里训练的一步走完了，也就是[《算法工程师的工具箱（03）：PyTorch 使用层（上）——五个对象与二十行训练循环》](/pytorch-in-use-five-objects-and-a-training-loop.html)那二十行的每一行在模型内部对应的事：

1. 取一个 batch：$$T + 1$$ 个连续 token → 输入 $$x$$ 与目标 $$y$$（右移一位）；
2. 前向：$$[B, T] \to [B, T, d] \to \cdots \to [B, T, V]$$，沿路保存激活值；
3. loss：$$B \times T$$ 个交叉熵取平均；
4. 反向：沿原路算出每个参数的 `.grad`，用完释放激活值；
5. 更新：AdamW 用 `.grad` 更新 m、v，再改参数；`zero_grad` 把 `.grad` 清零；
6. 换下一个 batch，回到 1。几十万步之后就是一个语言模型（[《手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型》的「实跑：0.8M 参数、2000 步、7 分钟」一章](/nanogpt-train-py-and-training-a-model-that-writes.html#十实跑08m-参数2000-步7-分钟)实训一个）。

## 三、推理线：从 prompt 到逐个 token

本章沿[图 1](#一总览同一台机器的两种运转方式) 的右半边走一次推理请求：

| 节 | 内容 | 图 1 里的方框 |
|---|---|---|
| 1 | 生成是一个循环：序列每步变长 1 个 token | 整个右半边 |
| 2 | 生成的前两步：送进什么、抽出什么 | prefill、decode |
| 3 | prefill 与 decode：计算密集与访存密集 | prefill、decode |
| 4 | 采样：从分布里抽一个 token | 采样 |
| 5 | KV cache：为什么旧 token 不用重算 | KV cache |
| 6 | 上下文长度：推理时序列能有多长，长到上限之后怎么办 | 循环的出口「达到长度上限」 |

Table: 第三章的顺序：沿图 1 右半边走一次推理请求

### 1. 生成是一个循环

推理时参数冻结，模型只做前向，而且是**一个 token 一个 token**地生成：

1. 把 prompt 当作初始的序列；
2. 用序列算出下一个 token 的分布；
3. 从分布里抽一个 token，接到序列末尾；
4. 回到第 2 步，直到抽到结束符（EOS）或达到长度上限。

**例子**：nanoGPT 载入 GPT-2 small 的权重，prompt 是 `The meaning of life is`（5 个 token），每步取概率最大的 token，生成的前 5 步：

| 步骤 | 这一步之前的序列 | 抽出的 token | 之后的序列 |
|---|---|---|---|
| 1 | The meaning of life is | not | The meaning of life is not |
| 2 | The meaning of life is not | the | The meaning of life is not the |
| 3 | The meaning of life is not the | same | The meaning of life is not the same |
| 4 | The meaning of life is not the same | as | The meaning of life is not the same as |
| 5 | The meaning of life is not the same as | the | The meaning of life is not the same as the |

Table: GPT-2 small 续写 The meaning of life is 的前 5 步：每步抽出 1 个 token，接到序列末尾

生成 12 个 token 之后的序列是 `The meaning of life is not the same as the meaning of death.\n\nThe`（输出取自[《手搓 GPT（上）》的「generate：温度、top-k、采样」一章](/nanogpt-model-py-line-by-line.html#八generate温度top-k采样)）。

**序列和送进模型的东西是两回事。** 序列一直在变长，新 token 总是接在它的末尾。每一步送进模型的是什么，有两种做法：

| 做法 | 每一步送进模型的 | 前面的 token 怎样起作用 |
|---|---|---|
| 不用 KV cache（nanoGPT 的 `generate`） | 整段序列：prompt 加上已生成的全部 token | 每一步都重新算一遍 |
| 用 KV cache（本文的玩具脚本、推理引擎） | 第 1 步是整个 prompt，之后每步只有刚抽出的 1 个 token | 它们的 K、V 已经存在 cache 里，新 token 做 attention 时去读 |

Table: 序列每步变长 1 个 token；送进模型的是整段还是 1 个 token，取决于用不用 KV cache

两种做法生成的序列完全相同（[第三章第 5.5 小节](#55-实测一致且更快)），差别只在算了多少。用 KV cache 时，第 1 步叫 prefill，之后的每一步叫 decode。玩具模型用这种做法走 5 步，prompt 是 `[3, 7, 1]`，每步取概率最大的：

```text title='玩具模型贪心生成 5 步：prefill 与 decode 的形状'
  prefill：输入 (1, 3)，每层 cache 里 K 的形状 (1, 2, 3, 4)  [B, h, 已有 token 数, d_h]
  decode 第 1 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 4, 4)，新 token 14
  decode 第 2 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 5, 4)，新 token 0
  decode 第 3 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 6, 4)，新 token 0
  ……
  生成: [3, 7, 1, 14, 0, 0, 0, 0]
```

**说明**：

- 最后一行的「生成」是序列：prompt 的 3 个 token 加上 5 个新 token。
- 每次 decode 的输入形状都是 (1, 1)，送进模型的只有 1 个 token；cache 里 K 的第三维从 3 长到 8，就是序列的长度。
- 玩具模型没有训练过，生成的 token 没有意义，这里看的是形状。

### 2. 生成的前两步：送进什么、抽出什么

配套脚本 `token_journey_decode_step.py` 把这次生成的前两步展开，打印每一步最后一个位置的分布里概率最高的三个 token：

| 步骤 | 送进模型的 token | 得到几行 logits | 概率最高的三个 token | 抽出 |
|---|---|---|---|---|
| prefill | 3、7、1，位置 0～2 | 3 行，只用最后 1 行 | 14：0.0701<br/>10：0.0687<br/>7：0.0650 | 14 |
| decode 第 1 步 | 14，位置 3 | 1 行 | 0：0.0698<br/>14：0.0697<br/>7：0.0676 | 0 |

Table: 玩具模型生成的前两步：送进什么、抽出什么

**说明**：

- prefill 算出 3 行 logits，前 2 行没有用到。它们预测的是第 1、2 个位置上的 token，而这两个 token 就在 prompt 里，是已知的。
- 抽出的 14 接在序列末尾，序列变成 `[3, 7, 1, 14]`。decode 第 1 步送进模型的只有 14 这 1 个 token，前面的 3、7、1 不再送：它们在 prefill 时算出的 K、V 已经存在 cache 里，14 做 attention 时去读（第三章第 5 节）。
- 模型没有训练过，16 个 token 的概率都在 $$1/16 = 0.0625$$ 附近，抽出哪个没有意义，这里看的是流程。

### 3. prefill 与 decode：计算密集与访存密集

这个循环分成两个阶段：

- **prefill**（预填充）：prompt 的 $$T$$ 个 token 做一次前向，和训练的前向**一模一样**，$$T$$ 个位置同时算，但只有最后一个位置的分布有用（它预测第一个新 token）。这一步以矩阵乘法为主，是"计算密集"阶段，决定用户等第一个 token 的时间 **TTFT**。
- **decode**（解码）：之后每一步只喂 **1 个**新 token（形状 $$[1, 1]$$），得到 1 个分布，抽 1 个 token。这一步计算量很小，但要把全部参数从显存读一遍，是"访存密集"阶段，决定相邻两个 token 之间的间隔。这个间隔有两个常见的名字：**TPOT**和 **ITL**。

"计算密集"和"访存密集"可以用 GPT-2 small 在一张 A100 上粗算出来。A100 的 bf16 峰值是 312 TFLOP/s，显存单向带宽约 2.0 TB/s；GPT-2 small 有 1.24 亿参数，bf16 下 249 MB。一个 token 过一遍模型约 $$2N = 249$$ MFLOPs（每个参数一次乘法一次加法，先不计 attention 打分的计算量）。

每个 token 的 K、V 占 12 层 × 2（K、V）× 768 维 × 2 字节 = 36 KiB。decode 假设每个请求读 1,023 个历史 token 的 K、V，再原地写入 1 个新 token 的 K、V，步末长度为 1,024。prefill 从空缓存起步，写入整段 prompt 的 K、V。

| 一次前向 | 算几个 token | 计算量 | 计算时间 | 读权重 | 读权重时间 | 读历史 KV | 写新增 KV | KV 读写时间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| decode，$$B = 1$$ | 1 | 249 MFLOPs | 0.0008 ms | 249 MB | 0.12 ms | 37.71 MB | 0.037 MB | 0.019 ms |
| decode，$$B = 32$$ | 32 | 7.97 GFLOPs | 0.026 ms | 249 MB | 0.12 ms | 1.207 GB | 1.18 MB | 0.604 ms |
| prefill，1,024 个 token | 1,024 | 255 GFLOPs | 0.82 ms | 249 MB | 0.12 ms | 0 | 37.75 MB | 0.019 ms |

Table: GPT-2 small 在 A100 上一次前向的算量与访存量；KV 时间用读写逻辑字节数之和除以峰值单向带宽粗算，不含激活读写或 attention 对本步新算出 K、V 的访问；各列时间不是实测延迟，不能直接相加当作一步的耗时

**说明**：

- decode 一步（$$B = 1$$）读权重的时间是计算时间的 150 倍，GPU 的算力几乎都在等数据。
- prefill 也只读一遍权重，但算 1,024 个 token，估算的计算时间比读权重或写 KV 的时间都长。
- decode 把多个请求拼成一个 batch，一次读权重出 32 个 token，摊到每个 token 的读权重时间从 0.12 ms 降到 0.004 ms。只看权重的话，$$B$$ 到 150 左右计算时间才追上读权重的时间。
- 历史 KV 不像权重那样能在请求之间摊薄：这里每多一个请求就多读约 37.71 MB。$$B = 32$$ 时，KV 读写折算为 0.604 ms，已经超过读权重的 0.12 ms。把权重和 KV 的字节数合起来算，平均每个 token 的访存时间从约 0.14 ms 降到 0.023 ms，但 decode 在这个长度下仍然是访存密集。
- 请求随时到达、随时结束，推理引擎每一步重新决定哪些请求进这个 batch，这叫 continuous batching（[《大模型推理系统揭秘（04）：Scheduler：GPU 这一轮到底给谁用？》](/scheduler-batch-and-fairness.html)）。这笔账的完整算法见[《现代 LLM 结构（02）：前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)的 Roofline 模型。

"第一个 token 慢、后面快"就是 prefill 与 decode 的区别在用户体验上的样子：

![一次请求的时间线（示意，不按比例）：先是一大段 prefill，把 T 个 prompt token 一次前向算完，结束时吐出第一个 token mat，这一段就是 TTFT；之后是一串很短的 decode，每段只算 1 个 token、吐出 because、it、was、tired……，相邻两个字的间隔就是 TPOT，每步都要把全部权重从显存读一遍](/img/in-post/transformer-02-prefill-decode-timeline.svg)

### 4. 采样：从分布里抽一个 token

每步得到的是词表上的一个分布，还要从里面定出一个 token。未训练的模型 16 个概率几乎一样，看不出各种做法的差别，这里换一个有高有低的分布：[第二章第 4 节](#4-teacher-forcinglogits--t-个-loss)里同一个 batch 更新 20 步之后位置 0 的 16 个 logits，正确答案 3 的概率是 0.244。

```text title='同一组 logits 上的贪心、温度与 top-k（token_journey.py 的输出）'
温度 1（原样 softmax）的 16 个概率:
  0:0.066  1:0.035  2:0.036  3:0.244  4:0.033  5:0.059  6:0.037  7:0.064
  8:0.138  9:0.036  10:0.061  11:0.033  12:0.021  13:0.066  14:0.034  15:0.037
贪心：取概率最大的，token 3，每次都一样
温度 1，按概率抽 10 次:   [15, 8, 5, 13, 8, 10, 3, 3, 8, 3]
温度 0.5（logits 先除以 0.5）的 16 个概率:
  0:0.040  1:0.011  2:0.012  3:0.548  4:0.010  5:0.032  6:0.013  7:0.037
  8:0.174  9:0.012  10:0.034  11:0.010  12:0.004  13:0.040  14:0.011  15:0.013
温度 0.5，按概率抽 10 次: [3, 3, 3, 5, 3, 3, 3, 3, 6, 8]
温度 2：最大的概率从 0.244 降到 0.131，抽 10 次: [3, 9, 1, 7, 3, 8, 8, 10, 11, 3]
top-k = 3：只留分数最高的 3 个 token，其余概率变成 0，留下的重新归一:
  token 3（0.244 → 0.545）、token 8（0.138 → 0.307）、token 0（0.066 → 0.148）
top-k = 3，按概率抽 10 次: [8, 3, 3, 3, 3, 8, 3, 3, 8, 3]
```

| 做法 | 怎么算 | token 3 的概率 | 抽 10 次，抽到几种 token |
|---|---|---:|---:|
| 贪心 | 取概率最大的那个，不抽 | — | 1 |
| 温度 1 | logits 原样过 softmax，按概率抽 | 0.244 | 6 |
| 温度 0.5 | logits 除以 0.5 再过 softmax | 0.548 | 4 |
| 温度 2 | logits 除以 2 再过 softmax | 0.131 | 7 |
| top-k = 3 | 只留分数最高的 3 个，其余概率置 0，重新归一 | 0.545 | 2 |

Table: 同一组 logits 上五种定出 token 的做法

**说明**：

- 贪心每次给出同一个 token，生成的文本容易重复。实际用的是**采样**：按概率随机抽。
- 温度是 softmax 之前除在 logits 上的一个数。小于 1 时分数之间的差距被拉大，概率向高分的 token 集中；大于 1 时分布变平。温度趋近 0 就是贪心。
- top-k 把排在 $$k$$ 名之后的 token 全部去掉，避免抽到概率很低的 token；top-p 的想法相同，按累计概率截断。
- nanoGPT 的 `generate` 就是"温度、top-k、按概率抽"三行，[《手搓 GPT（上）》的「generate：温度、top-k、采样」一章](/nanogpt-model-py-line-by-line.html#八generate温度top-k采样)用 5 个 logits 手算了一遍。更多采样策略见[《高效推理与压缩（01）：解码策略、采样与约束生成》](/decoding-strategies-sampling-and-constrained-generation.html)。
- 采样时同一个 prompt 每次生成的结果不同。评测要能复现，就固定随机种子，或者用贪心。

GPT-2 small 上同一个 prompt `The meaning of life is` 用三种设置各生成 12 个 token（输出同样取自《手搓 GPT（上）》的那一章）：

| 设置 | 生成的序列 |
|---|---|
| 温度 0.0001（相当于贪心） | The meaning of life is not the same as the meaning of death. |
| 温度 1.0，top-k = 50 | The meaning of life is as much in the beginning as it is in the end, |
| 温度 1.5，top-k = 50 | The meaning of life is far different of late times: A person who is going through |

Table: GPT-2 small 上同一个 prompt 在三种采样设置下的续写

### 5. KV cache：为什么旧 token 不用重算

#### 5.1 朴素做法在浪费什么

最朴素的 decode：每生成一个 token，把**整段序列**（prompt + 已生成的）重新前向一遍，取最后一个位置。生成第 100 个 token 时要算 $$T + 100$$ 个位置，其中 $$T + 99$$ 个上一步刚算过。总计算量随生成长度平方增长。nanoGPT 的 `generate` 就是这种写法：循环里每步执行 `logits, _ = self(idx_cond)`，把当前整段序列送进模型，没有 KV cache。

#### 5.2 旧 token 的 K、V 不随新 token 改变

哪些能省？回头看[《Transformer 长什么样》里 attention 的六步手算](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-六步手算d--4t--3)：位置 $$i$$ 的 **K 和 V** 只由 token $$i$$ 自己的向量算出（$$k_i = x_i W_K$$），而 causal mask 保证 $$x_i$$ 本身只依赖 token $$0..i$$——**后面来了新 token，前面所有位置的 K、V 一个数都不会变**（《[算法工程师的数学（04）：概率入门——语言模型是一个条件分布](/probability-basics-language-model-as-conditional-distribution.html)》用图讲过这条因果性）。既然不变，算一次存下来就行。至于 Q：只有新 token 需要 Q（只有它要做预测），旧 token 的 Q 用过就没用了。

拿六步手算里 $$d = 4$$、3 个 token 的玩具验证一下：在末尾追加第 4 个 token $$t_3 = (0, 0, 1, 1)$$，再算一遍 attention，看前三行的输出变不变：

| | t0 的输出 | t1 的输出 | t2 的输出 | t3 的输出 |
|---|---|---|---|---|
| 有 mask，3 个 token | (1, 0, 1, 0) | (0.12, 0.88, 0.12, 0.88) | (0.73, 0.73, 0.27, 0.27) | — |
| 有 mask，追加 t3 后 | (1, 0, 1, 0) | (0.12, 0.88, 0.12, 0.88) | (0.73, 0.73, 0.27, 0.27) | (0.62, 0.62, 0.38, 0.38) |
| 无 mask，3 个 token | (0.92, 0.43, 0.57, 0.08) | (0.43, 0.92, 0.08, 0.57) | (0.73, 0.73, 0.27, 0.27) | — |
| 无 mask，追加 t3 后 | (0.82, 0.38, 0.62, 0.18) | (0.38, 0.82, 0.18, 0.62) | (0.62, 0.62, 0.38, 0.38) | (0.62, 0.62, 0.38, 0.38) |

Table: 追加一个 token：有 causal mask 时前三行输出一个数都不变，没有 mask 时全变了

有 mask 时，前三行逐位相同，因为 t0、t1、t2 根本不看 t3；没有 mask（encoder 那种双向 attention）时，每个旧 token 都会去看新来的 t3，三行全变。这一层的输出就是下一层的输入，所以下一层旧 token 的 $$x$$ 也不变，它们的 K、V 也不变；一层一层推上去，**所有层**的旧 K、V 都不变。这条性质只对 causal 模型成立：双向模型每来一个新 token 都得把整段重算，没法这样缓存。

#### 5.3 cache 的读写：prefill 写入，decode 追加

旧 token 的 K、V 不变，算一次存下来就行：

![推理的 prefill 与 decode：prefill 把 The cat sat on the 五个 token 一次算完并把每层的 K、V 存进 cache，取最后一个位置的分布抽出 mat；之后每步 decode 只算新 token 的 Q、K、V，Q 去看 cache 里全部 K，新的 K、V 追加进 cache，cache 从 5 个长到 6、7、8 个](/img/in-post/transformer-02-prefill-decode-kv-cache.svg)

- prefill：$$T$$ 个 token 正常前向，**顺手把每层每个 token 的 K、V 存进 cache**——每层一对张量，形状 $$[B, h, T, d_h]$$（玩具模型：$$[1, 2, 3, 4]$$）。
- decode：新 token 只算自己的 Q、K、V；它的 Q 去和 cache 里全部 K 打分、加权 cache 里全部 V；它的 K、V **追加**到 cache 末尾（$$[1, 2, 3, 4] \to [1, 2, 4, 4] \to \cdots$$）。每步的计算量从"整段"降到"1 个 token 过一遍模型 + 看一遍 cache"。

代码上只是在 attention 的六步里加三行：

```python title='KV cache 只在 attention 里加三行'
if cache["k"] is not None:                               # decode：把旧 K、V 接在前面
    k = torch.cat([cache["k"], k], dim=2)                # [B, h, 旧长度 + 1, d_h]
    v = torch.cat([cache["v"], v], dim=2)
cache["k"], cache["v"] = k, v                            # 存回去，下一步接着用
att = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)         # q 只有 1 行，k 有全部历史
```

下面的动画沿用 5.2 的 $$d = 4$$ 玩具：prefill 写入 3 行 K、V；decode 只送入 $$t_3$$、只算它这一行，k、v 追加成 cache 的第 4 行，前 3 行原样不动。

{% include anim.html name="transformer-token-journey-training-and-inference-kv-append-steps" title="prefill 写入 cache、decode 只算新 token 一行并追加的逐步演示（缩小为 d = 4 单头，prefill 3 个 token、decode 1 个）" %}

**训练不需要 KV cache。** KV cache 省掉的是「同一段前文在相邻两次前向里重复算」的那部分，训练里没有这种重复：

1. 训练的一段数据只前向一次。$$T$$ 个位置的 K、V 在这一次前向里各算一次，同一次前向里就被右边的位置读过了：打分表有 $$T$$ 行，每一行读的都是这一份 K。没有第二次前向来重用它们。
2. 存到下一步也用不上。下一步换了一个 batch，token 不同；参数也刚被优化器改过，$$k_i = x_i W_K$$ 里的 $$W_K$$ 变了，旧的 K、V 和新的参数对不上。
3. 训练的前向也留着 K、V，但那是激活值：留给这一步的反向算梯度，反向结束就释放（[第二章第 5.3 小节](#53-为反向保存的东西激活值)）。

#### 5.4 decode 一步在 attention 里读写了什么

下图是 decode 第 1 步在第 0 层第 0 个头里读写的东西。prompt 是第三章的 `[3, 7, 1]`，新 token 是 14：

![decode 第 1 步在 attention 里读写了什么（第 0 层第 0 个头）：cache 里已有 prefill 写入的 3 行 K、3 行 V；新 token 14 只算自己的 q、k、v，k、v 追加成第 4 行，q 与 4 行 K 打分得到 4 个权重，权重乘 V 的 4 行相加得到这个头的输出](/img/in-post/transformer-02-decode-step-attention.svg)

**说明**：

- 进来时 cache 里的 K、V 各有 3 行，是 prefill 写入的。这一步没有重算它们，也没有把 3、7、1 再送进模型。
- `c_attn` 只算了 token 14 这 1 行，得到 q、k、v 各 4 维（$$d_h = d / h = 8 / 2 = 4$$）。k、v 追加到 cache 末尾，K 从 $$[1, 2, 3, 4]$$ 变成 $$[1, 2, 4, 4]$$。
- 打分表只有 1 行 4 格：q 分别与 4 行 K 点积。训练时 $$T = 5$$，打分表是 $$5 \times 5$$，每一行是一个位置的预测；decode 只有最后一个位置要预测，所以只剩一行。
- 这一行的 4 格对应位置 0～3，都在新 token 的左边或者是它自己，没有要遮掉的格子。脚本数出的被 mask 遮掉的格子数：训练 $$T = 5$$ 时每个头 10 个，prefill 3 个，decode 0 个。
- 4 个权重是 0.250、0.250、0.251、0.249，接近平均，因为模型没有训练过。
- q 用完就丢，后面没有哪一步会再以 token 14 为 query。

#### 5.5 实测：一致，且更快

有 cache 和没 cache 必须给出**完全相同**的结果，否则就是实现错了：

```text title='有无 cache 的生成结果完全一致'
  无 cache 生成: [3, 7, 1, 14, 0, 0, 0, 0]
  有 cache 生成: [3, 7, 1, 14, 0, 0, 0, 0]
  两者一致: True
```

把模型放大到 $$d = 64$$、4 层、prompt 256 个 token、生成 256 个。下面的耗时都来自配套脚本的同一次运行：8 核 Intel Xeon 云主机，PyTorch 2.15 CPU 版，默认 8 个线程，每个数取 5 次里最快的一次。

```text title='d=64、4 层、256+256 token：有 cache 快 4.2 倍'
  无 cache（每步重算整段，长度 256→512）: 0.86 s
  有 cache（每步只算 1 个 token）       : 0.21 s   快 4.2 倍
  代价：cache 里存着 4 层 × K、V × 512 token × 64 维 × 4 B = 1024 KiB
```

两种做法算的位置数差得很多。无 cache 时生成第 $$k$$ 个 token 要前向 $$256 + k - 1$$ 个位置，256 步合计 98,176 个；有 cache 时是 prefill 的 256 个加 256 次 decode 各 1 个，共 512 个，相差 192 倍。实测只快 4.2 倍，因为这个模型很小：一次前向的耗时大部分花在每次调用的固定开销上（Python 逐层调用、每个算子的启动），算 1 个位置和算几百个位置差不了多少。

改变生成长度，并单独量一次前向的耗时：

| 生成个数 | 无 cache 前向的位置数 | 有 cache 前向的位置数 | 位置数之比 | 无 cache 耗时 | 有 cache 耗时 | 实测加速比 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4,216 | 272 | 15.5 | 0.034 s | 0.013 s | 2.6 |
| 64 | 18,400 | 320 | 57.5 | 0.144 s | 0.047 s | 3.1 |
| 256 | 98,176 | 512 | 191.8 | 0.860 s | 0.206 s | 4.2 |
| 768 | 491,136 | 1,024 | 479.6 | 5.930 s | 0.652 s | 9.1 |

Table: 生成长度与 KV cache 的加速比（prompt 256 个 token，同一次运行，每格取 5 次里最快的一次）

```text title='一次前向的耗时：1 个 token 与 384 个 token'
一次前向的耗时：1 个 token 0.515 ms，384 个 token 3.049 ms，位置数差 384 倍，耗时只差 5.9 倍
```

**说明**：

- 生成越长，加速比越大：16 个 token 时 2.6 倍，768 个时 9.1 倍。无 cache 时要算的位置数随生成长度按平方增长，有 cache 时按线性增长。
- 加速比远小于位置数之比。一次前向 1 个 token 要 0.515 ms，384 个 token 只要 3.049 ms：固定开销占了大头。
- 加速比跟机器和线程数有关。这台机器上把脚本重跑几遍，256 + 256 的加速比在 3.8～5.9 倍之间，变化主要来自无 cache 那一格（0.72～1.15 s）；只用 1 个线程时是 16.5 倍，因为 384 个 token 的前向没有多核分担，变慢到 10 ms。
- 模型越大，一次前向里真正花在计算上的比例越高，加速比越接近位置数之比。真实的 LLM 上每步重算整段的代价与序列长度成正比，所以推理引擎的 decode 都用 KV cache。

有 cache 的耗时只是**接近**线性。生成个数从 256 到 768 是 3 倍，耗时从 0.206 s 到 0.652 s 是 3.2 倍：每一步 decode 随 cache 变长而变慢。

```text title='有 cache 时每一步 decode 的耗时，以及其中追加 K、V 的耗时'
  cache 里已有  256~ 320 个 token：每步 0.691 ms
  cache 里已有  512~ 576 个 token：每步 0.765 ms
  cache 里已有  960~1024 个 token：每步 0.840 ms
  其中把新 token 的 K、V 接到 cache 上（4 层合计）：
    cache 里已有  256 个 token：torch.cat（复制整份 cache）0.022 ms；写进预先分配好的张量 0.019 ms
    cache 里已有 1024 个 token：torch.cat（复制整份 cache）0.084 ms；写进预先分配好的张量 0.019 ms
```

**说明**：

- 每步从 0.691 ms 涨到 0.840 ms，多了 0.15 ms。
- 其中约 0.06 ms 来自 `torch.cat`：[第 5.3 小节](#53-cache-的读写prefill-写入decode-追加)那三行每步都新建一个张量，把整份旧 cache 复制过去，cache 越长复制越久。换成写进预先分配好的张量，这一项固定在 0.019 ms。
- 其余约 0.09 ms 脚本没有再拆。新 token 的 q 要和 cache 里全部 K 打分，这部分的计算量也随 cache 长度增长。
- 推理引擎不这样追加。vLLM 启动时把 KV cache 的显存一次分配好，切成固定大小的块，新 token 的 K、V 直接写进块里，不复制旧的（[《大模型推理系统揭秘（05）：KV Cache：LLM Serving 的第一号内存问题》](/kv-cache-memory-core.html)）。

#### 5.6 代价：显存

省下的是计算，花掉的是显存：每层、每个 token 都要存一份 K 和一份 V。Llama-3-8B：32 层 × 2（K、V）× 8 个 KV 头 × 128 维 × 2 字节（bf16）= **128 KiB / token**；一个 8K 上下文的请求 1 GiB，一张 80 GB 的卡除掉 16 GB 权重只能同时服务几十个这样的请求。[《现代 LLM 结构（04）：Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)整篇讲的是怎么把 K、V 做小：GQA 把 KV 头从 32 减到 8，已经省了 4 倍；DeepSeek-V2 的 MLA 把每个 token 的 K、V 压成一个低维向量再存。推理引擎这一侧要管理的是这块显存怎么分配给各个请求，vLLM 的 PagedAttention 做的就是这件事（[《大模型推理系统揭秘（05）：KV Cache：LLM Serving 的第一号内存问题》](/kv-cache-memory-core.html)）。

> [!NOTE] Java 经验参照：KV cache 是 memoization，不是可淘汰的缓存
> KV cache 的做法与 memoization 相同：结果只由输入决定，算一次存下来，以空间换时间。它与 Caffeine、Redis 这类缓存的差别在于条目不能随意淘汰——之后每一步 decode 都要读**全部**历史 token 的 K、V，缺一个 token 的份，新 token 的输出就是错的。显存不够时只能把整条请求的 cache 释放掉，之后从 prompt 重新 prefill。

### 6. 上下文长度：推理时序列能有多长

#### 6.1 两个限制：结构上的上限与训练用过的 T

模型的上下文长度是写在配置里的一个上限，nanoGPT 叫 `block_size`。训练时每段的输入长度 $$T$$ 不能超过它，推理时 prompt 加上已生成的 token 也不能超过它：

| 对比项 | 本文的玩具模型 | nanoGPT 训练 GPT-2 small |
|---|---|---|
| 上下文长度上限 | 8，`wpe` 有 8 行 | 1024，`wpe` 有 1024 行 |
| 训练时每段的输入长度 $$T$$ | 本文取 5 | 1024，`get_batch` 每段都切满 |
| 一段提供的训练样本的前文长度 | 1～5 | 1～1024 |
| 推理时能处理的序列长度 | 1～8 | 1～1024 |

Table: 训练时每段的长度 T 与模型的上下文长度上限

推理时的序列长度受两个限制：

1. **不能超过上下文长度上限**。这是硬限制：GPT-2 的位置表 `wpe` 只有 `block_size` 行，超过就查不到。生成到上限之后还要继续时怎么办，见[第 6.3 小节](#63-长到上限之后裁掉左边cache-作废)。
2. **不超过训练时用过的最大 $$T$$，效果才有保证**。这是软限制：超过了也能算，不报错，但模型没在这么长的序列上训练过。

$$T$$ 不会超过上限，所以有保证的长度是 1 到训练用过的最大 $$T$$。nanoGPT 把 $$T$$ 取满，训练的 $$T$$ 和上限是同一个数 `block_size`，两个限制合成一个。

**$$T$$ 比上限小的例子。** 玩具模型的上限是 8，`wpe` 有 8 行。每段取 $$T = 5$$ 时，前向里的位置编号是 `pos = torch.arange(5)`，只查 `wpe` 的第 0～4 行。配套脚本在一次反向之后打印 `wpe.weight.grad` 每一行的范数：

```text title='T = 5 时 wpe.weight.grad 各行的范数（token_journey.py 的输出）'
wpe.weight.grad 各行的范数（T = 5，前向只查了第 0～4 行）:
  第 0 行 0.3102  第 1 行 0.3684  第 2 行 0.3969  第 3 行 0.1387
  第 4 行 0.1863  第 5 行 0.0000  第 6 行 0.0000  第 7 行 0.0000
```

![T = 5 训练时的位置表 wpe：wpe.weight 有 8 行，训练的前向只查第 0～4 行，这 5 行的梯度范数非零；第 5～7 行没有被查到，梯度范数是 0。推理时序列长到 8 个 token，第 6～8 个 token 查到的是梯度一直是 0 的第 5～7 行](/img/in-post/transformer-02-wpe-rows-trained.svg)

**说明**：

- 梯度说的是「这个数变一点，loss 变多少」。第 5～7 行没有进入这次前向的计算，改它们不影响 loss，所以梯度是 0（反向见[第二章第 5 节](#5-loss-与反向loss--每个参数的-grad)）。
- 每一步都取 $$T = 5$$，这三行每一步的梯度都是 0。优化器不会把它们往有用的方向改，它们一直是随机初始化的值，权重衰减只会把它们按比例缩小。
- 推理时序列长到 6 个 token，第 6 个 token 的位置编号是 5，加到它的词向量上的是 `wpe` 的第 5 行，一个没训练过的随机向量。程序不报错，但这个位置的输出没有保证；它后面的 token 做 attention 时会读到它，也跟着受影响。
- 反过来，比 $$T$$ 短的长度都有保证：一段长 $$T$$ 的训练数据包含前文长度 1～$$T$$ 的全部情形（[第二章第 4 节](#4-teacher-forcinglogits--t-个-loss)），所以推理时 prompt 不必凑满上下文长度。
- 模型标称的上下文长度（GPT-2 的 1024、Llama-3-8B 的 8K）既是结构上的上限，也是训练覆盖到的最大长度。

#### 6.2 没训练过的长度为什么没有保证

参数是训练一步一步改出来的，每一步改的依据只有这一步的 loss，loss 又只由训练时出现过的输入算出。没出现过的输入，没有任何一步为它改过参数，模型在它上面算出什么，都没有被纠正过。超过训练长度时有两种这样的输入：

1. **没训练过的位置向量。** `wpe` 第 5～7 行是随机初始值。后面各层学会的是怎样使用第 0～4 行训练出来的向量，一个随机向量会被它们当成什么，取决于它碰巧像哪一行。
2. **没出现过的前文长度。** 位置向量也可以不靠训练，固定的正弦编码、Llama 的 RoPE 都没有要训练的位置表（[《Transformer 长什么样》的「两种给位置的方法」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-两种给位置的方法)）。这时每个位置的向量都有确定的值，但各层参数仍然只在前文 1～5 个 token 时被 loss 约束过，它们学到的规律能不能用到更长的前文上，训练没有检查过。

**例子**：配套脚本 `token_journey_train_length.py` 用一个能学会的小任务把这两种情况分开量。每条序列由两个随机 token 交替组成：

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 输入 | 7 | 2 | 7 | 2 | 7 | 2 | 7 | 2 |
| 目标 | 2 | 7 | 2 | 7 | 2 | 7 | 2 | 7 |

Table: 实验用的序列：两个随机 token 交替，从位置 1 起答案就是前一个位置的 token

位置 0 的答案猜不到，loss 应该在 $$\ln 16 = 2.77$$ 附近；从位置 1 起，模型只要学会「看前一个位置」就能全对。词表 16、上下文长度上限 8、$$d = 32$$、2 层 2 头，训练 3000 步，每步 64 条序列。训练三个模型，都用长度 8 的新序列逐位置量 loss：

| 模型 | 位置向量 | 训练时每段的 $$T$$ |
|---|---|---:|
| A | 可训练的位置表 `wpe` | 5 |
| B | 固定的正弦编码，不训练，8 个位置都有确定的值 | 5 |
| C | 可训练的位置表 `wpe` | 8 |

Table: 三个模型：位置向量的来源与训练长度

```text title='三个模型在长度 8 的序列上逐位置的 loss（token_journey_train_length.py 的输出）'
A. 位置表可训练，训练 T = 5
  位置           0       1       2       3       4       5       6       7
  loss       2.786   0.000   0.000   0.000   0.000   5.031   0.001   2.537
  猜对的比例  0.064   1.000   1.000   1.000   1.000   0.396   1.000   0.604
  wpe 各行的范数 0.624  0.527  0.457  0.353  0.442  0.095  0.112  0.110

B. 固定正弦位置，训练 T = 5
  位置           0       1       2       3       4       5       6       7
  loss       2.793   0.001   0.000   0.000   0.000   0.000   0.003   0.000
  猜对的比例  0.060   1.000   1.000   1.000   1.000   1.000   1.000   1.000

C. 位置表可训练，训练 T = 8
  位置           0       1       2       3       4       5       6       7
  loss       2.788   0.000   0.000   0.000   0.000   0.000   0.000   0.000
  猜对的比例  0.060   1.000   1.000   1.000   1.000   1.000   1.000   1.000
```

**说明**：

- **模型 A 是第 1 种情况。** 训练过的位置 1～4 全对。位置 5 的 loss 是 5.031，比乱猜的 2.77 还高，只猜对 39.6%；位置 7 猜对 60.4%；位置 6 碰巧全对。`wpe` 第 5～7 行的范数约 0.1，还是初始值的大小，训练过的 5 行是 0.35～0.62。「没有保证」就是这个样子：有的位置能用，有的不能，事先不知道是哪些。
- **模型 C 和 A 只差训练长度。** 结构相同、上限相同，训练时每段取满 8，8 个位置全对。
- **模型 B 是第 2 种情况，这个任务上没有出问题。** 位置向量有确定的值，$$T = 5$$ 训练，位置 5～7 也全对。这个任务的规律「答案是前一个位置的 token」在每个位置都一样，模型学到的东西正好能用到更长的前文上。所以第 2 种情况是「没有保证」，不是「一定不行」。
- **真实的 LLM 上，第 2 种情况通常不行。** 自然语言里要学的规律比「看前一个位置」复杂得多。论文《Extending Context Window of Large Language Models via Positional Interpolation》（Chen 等，2023）报告：用 RoPE、训练长度 2048 的 LLaMA 7B，在 PG19 上窗口 2048 时困惑度是 7.20，直接用到 4096 及更长的窗口上困惑度超过 1000，与没训练过的模型相当（论文表 1）。论文的做法是把位置编号按比例缩回训练过的范围，再微调 1000 步，窗口 8192 时困惑度是 6.95（论文表 3）。RoPE 怎样编码位置、为什么超过训练长度会出问题，见[《现代 LLM 结构（03）：位置编码与外推》](/positional-encoding-and-long-context.html)。

#### 6.3 长到上限之后：裁掉左边，cache 作废

序列长到上下文长度上限之后还要继续生成，nanoGPT 的 `generate` 每步先裁掉最左边的 token，只把最后 `block_size` 个送进模型：

```python title='nanoGPT 的 generate：超过 block_size 就只留最后 block_size 个 token'
idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
```

玩具模型的上限是 8。本章第 1 节生成的 `[3, 7, 1, 14, 0, 0, 0, 0]` 正好 8 个 token，配套脚本接着生成第 9 个：

```text title='序列长到上限 8 之后裁掉最左边的 token（token_journey.py 的输出）'
直接送进 9 个 token：IndexError（wpe 只有 8 行，位置 8 查不到）
第 9 个 token 是 0；裁掉最左边 1 个之后送进模型的是 [7, 1, 14, 0, 0, 0, 0, 0]
留下的 7 个旧 token，位置编号各减 1：7:1→0  1:2→1  14:3→2  0:4→3  0:5→4  0:6→5  0:7→6
第 0 层：这 7 个 token 裁之前与裁之后的 K，最大相差 0.1633（K 的数值范围 ±0.1404）
第 1 层：这 7 个 token 裁之前与裁之后的 K，最大相差 0.2178（K 的数值范围 ±0.1790）
所以 cache 里的 K、V 全部作废：这一步要把 8 个 token 重新前向一遍，之后每生成一个 token 都是如此
```

| 序列里的第几个 token | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| token | 3 | 7 | 1 | 14 | 0 | 0 | 0 | 0 | 0 |
| 裁之前的位置编号 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 放不下 |
| 裁之后的位置编号 | 裁掉 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |

Table: 裁掉最左边 1 个 token 之后，留下的每个 token 的位置编号都减 1

**说明**：

- 留下的 7 个 token 还是原来那些，但位置编号各减了 1，加到词向量上的换成了 `wpe` 的上一行，进第 0 层的向量就变了。第 0 层的 K 最大相差 0.1633，和 K 本身的数值一样大。
- cache 里存的是按旧位置算出的 K、V，一个都不能再用。到上限之后，每生成一个 token 都要把 8 个 token 重新前向一遍，相当于每步做一次 prefill。
- 不用绝对位置编号也躲不开重算。被裁掉的 token 3 之前被它右边的每个 token 看过，从第 1 层起，留下的每个 token 的输入里都有它的信息；把它拿掉，这些层的 K、V 也要变。
- nanoGPT 的 `generate` 本来就不用 cache，每步都重算整段，所以裁左边对它没有额外的代价。
- 推理服务不在生成中途这样滑动。以 vLLM v0.27.1 为例，上下文长度上限是 `max_model_len`：
  - 请求进来时检查 prompt 的 token 数加上请求的输出 token 数，超过 `max_model_len` 就返回错误 `This model's maximum context length is …`（`vllm/renderers/params.py` 的 `TokenizeParams._token_len_check`）。
  - 请求里带了 `truncate_prompt_tokens` 时不报错，按这个数截断 prompt 再处理。
  - 没有指定 `max_tokens` 时，取 `max_model_len` 减去 prompt 长度（`vllm/v1/engine/input_processor.py`）。
  - 生成过程中序列长到 `max_model_len`，这个请求就结束，状态是 `FINISHED_LENGTH_CAPPED`（`vllm/v1/core/sched/utils.py` 的 `check_stop`）。

## 四、同一张结构图的三种走法

### 1. 逐个方框对照

[《Transformer 长什么样》的整体结构图](/transformer-architecture-from-a-sentence-to-the-next-token.html#一总览从一句话到下一个-token)里的每个方框，训练的前向、prefill、decode 都要经过，用的也是同一份参数。下图把三种走法并排放在结构旁边，每一格是玩具模型在这个方框上实际跑出的形状：

![同一张结构图的三种走法（玩具模型，d = 8、2 个头、V = 16）：左列是自下而上的结构，右边三列是训练的前向（B = 2、T = 5）、prefill（prompt 3 个 token）、decode 第 1 步（1 个新 token）在每个方框上的形状和做法；黄底红框标出与训练的前向不同的格子：位置 embedding 的行号、K 和 V 写进或接到 cache、打分表只有 1 行、输出的用法、留下的东西](/img/in-post/transformer-02-three-passes-on-structure.svg)

**说明**（自下而上）：

- **输入**：训练送进 $$B$$ 段已知的文本；prefill 送进整个 prompt；decode 只送进上一步抽出的 1 个 token。
- **token embedding**：三种走法查的是同一张 `wte` 表，查几行取决于送进几个 token。
- **位置 embedding**：训练和 prefill 从第 0 行取起。decode 只取 1 行，行号是这个 token 在整段序列里的位置，也就是 cache 里已有的 token 数；配套脚本用 `pos_offset` 参数传这个数。取成第 0 行的话，模型会把新 token 当成序列的第一个。
- **LayerNorm、FFN、残差相加**：都是每个 token 各算各的，三种走法只差 token 的个数：10 个、3 个、1 个。
- **attention**：token 之间唯一交流的方框，三种走法的差别集中在这里。训练时 Q、K、V 行数相同，打分表是方的，mask 遮掉右上三角。prefill 的计算与训练相同，多做一件事：把 K、V 存进 cache。decode 时 Q 只有 1 行，K、V 是 cache 里的全部历史加上新算的 1 行，打分表是 $$1 \times 4$$ 的一行。
- **`lm_head`**：送进几个位置就得到几行 logits。训练用全部 $$B \times T$$ 行算 loss，prefill 只用最后一行，decode 只有一行。
- **留下的东西**：训练把激活值留到反向结束；prefill 和 decode 把 K、V 留到请求结束。

### 2. attention 里的矩阵：各算了哪些格子

三种走法的差别集中在 attention。第 0 层第 0 个头里的 Q、K、V 和打分表，按真实的行列数画，每一格是一个数；第四行是不用 KV cache 的 decode，用来和第三行对比。

![attention 里的矩阵，四种走法各算了哪些格子（玩具模型第 0 层第 0 个头）：训练的前向新算 Q、K、V 各 5 行，打分表 5 × 5 遮掉 10 格，全部留作激活值；prefill 新算各 3 行，打分表 3 × 3 遮掉 3 格，K、V 写进 cache；有 KV cache 的 decode 第 1 步只新算 1 行，K、V 另从 cache 读出 3 行，打分表只有 1 × 4；没有 KV cache 的 decode 第 1 步把 4 个 token 全部重算，打分表 4 × 4 遮掉 6 格，其中 3 行 prefill 已经算过](/img/in-post/transformer-02-attention-cells-four-passes.svg)

**说明**：

- 列数四行都一样：Q、K、V 每行 $$d_h = 4$$ 个数，由模型结构决定。变的只有行数，也就是这一次前向送进了几个 token。
- 训练和 prefill 的 Q、K 行数相同，打分表是方的。第 $$i$$ 行是位置 $$i$$ 的 q 给每个位置的 k 打的分，右上三角是它右边的位置，被 mask 遮掉。
- 有 cache 的 decode 是唯一 Q 和 K 行数不同的走法：Q 只有新 token 的 1 行，K、V 是 cache 里的 3 行加新算的 1 行。打分表的 4 格都在新 token 的左边或者是它自己，没有要遮的。
- 第三行和第四行算出的最后一行完全相同（[第三章第 5.5 小节](#55-实测一致且更快)验证过）。KV cache 省掉的就是第四行里红色的格子：Q、K、V 各 3 行，打分表的前 3 行。
- 没有 cache 时红色的部分每一步都要重算，而且每步多一行：下一步是 5 个 token、打分表 $$5 \times 5$$。
- 两种框是两种「留下」。橙色虚线框里的都是激活值，为这一步的反向留着，反向结束就释放；绿色框里的 K、V 为后面每一步 decode 留着，请求结束才释放。
- 图里画的是一段、一个头的那一份。训练时这样的有 $$2 \times 2 = 4$$ 份（2 段、2 个头），推理时 2 份；两层各有一套。

### 3. 计算量：一次前向算几个 token

| 一次前向 | 训练的前向<br/>$$B = 2$$、$$T = 5$$ | prefill<br/>prompt 3 个 token | decode 第 1 步<br/>有 KV cache | decode 第 1 步<br/>没有 KV cache |
|---|---:|---:|---:|---:|
| 送进的 token 数 | 10 | 3 | 1 | 4 |
| 每层打分表的格数（所有头） | 100 | 18 | 8 | 32 |
| 其中被 mask 遮掉 | 40 | 6 | 0 | 12 |
| 读的参数 | 1,952 | 1,952 | 1,952 | 1,952 |
| 从 KV cache 读的数 | 0 | 0 | 96 | 0 |
| 用到的 logits 行数 | 10 | 1 | 1 | 1 |
| 前向之后 | 反向、更新 | 采样 | 采样 | 采样 |

Table: 玩具模型上四种走法一次前向的计算量

**说明**：

- attention 之外的方框都是每个 token 各算各的，计算量与送进的 token 数成正比：10、3、1、4。
- 打分表的格数是「Q 的行数 × K 的行数」再乘头数和段数。训练和 prefill 的打分表随序列长度按平方增长；有 cache 的 decode 一步只有 1 行，随 cache 里的 token 数线性增长。
- 不管送进几个 token，一次前向都要把 1,952 个参数全部读一遍。训练读一遍算 10 个 token，decode 读一遍只算 1 个。GPT-2 small 在 A100 上粗算（[第三章第 3 节](#3-prefill-与-decode计算密集与访存密集)）：1024 个 token 的 prefill 计算 0.82 ms、读权重 0.12 ms；decode 1 个 token 计算 0.0008 ms，读权重还是 0.12 ms。
- 有 cache 的 decode 还要把 cache 里的 K、V 全部读一遍：这里是 2 层 × K、V 两份 × 3 个 token × 8 维 = 96 个数，每生成一个 token 多 32 个。
- prefill 算出 3 行 logits，只用最后 1 行。前两个位置没有白算：它们的 K、V 进了 cache，后面每一步 decode 都要读。
- 训练的一步在前向之后还有反向和更新，反向的计算量约是前向的两倍。推理没有这两步。

单看一步，没有 cache 的 decode 只是多算了 3 个 token。差别在累计：没有 cache 时第 $$i$$ 步要前向整段的 $$T + i - 1$$ 个位置，生成 $$k$$ 个 token 累计 $$kT + k(k - 1)/2$$ 个；有 cache 时是 prefill 的 $$T$$ 个加每步 1 个，累计 $$T + k$$ 个。

```python title='生成 k 个 token 累计前向的位置数'
def positions_without_cache(T, k):
    total = 0
    for i in range(1, k + 1):       # 第 i 步
        total += T + i - 1          # 把当前整段序列重新前向一遍
    return total                    # = k·T + k(k-1)/2

def positions_with_cache(T, k):
    return T + k                    # prefill 算 T 个，之后每步只算 1 个
```

![生成 k 个 token 累计前向的位置数（prompt 256 个 token）：没有 KV cache 时每步重算整段，生成 256 个 token 累计 98,176 个位置、768 个 token 累计 491,136 个，随 k 按平方增长；有 KV cache 时累计 512 个和 1,024 个，随 k 线性增长，在同一个坐标里几乎贴着横轴](/img/in-post/transformer-02-cumulative-positions.svg)

**说明**：

- 图里取 $$T = 256$$，每条线上标出的四个点是 $$k$$ = 16、64、256、768，与[第三章第 5.5 小节](#55-实测一致且更快)那张表里的位置数一致。
- 红线是 $$k$$ 的二次函数，蓝线是一次函数。生成 768 个 token 时两者相差 480 倍。
- 这张图比的是前向的位置数，不是耗时。实测的加速比小得多（那张表里 768 个 token 是 9.1 倍），因为小模型一次前向的耗时大部分是固定开销。

### 4. 显存：留下什么、留多久

玩具模型的 KV cache 只有 96 个数，看不出量级。换成 Llama-3-8B、上下文 8K，条长按 GB 画。

![Llama-3-8B、上下文 8K 时显存里放了什么（条长按 GB 画）：训练的一步（B = 1、T = 8192）是参数 16 GB、梯度 32 GB、优化器状态 96 GB、激活值 41 GiB，合计约 188 GB；prefill 一个 8K 的请求是参数 16 GB 加 KV cache 1 GiB；decode 每生成 1 个 token，KV cache 再加 128 KiB；同时服务 48 个这样的请求，KV cache 是 48 GiB，合计约 68 GB](/img/in-post/transformer-02-memory-bars-llama3.svg)

**说明**：

- 训练那一条按 bf16 混合精度加 AdamW 的常见配置算，口径与[《大规模训练工程（01）：训练任务的状态解剖——显存账与 MFU》](/training-state-anatomy-memory-and-mfu.html)相同：前向和反向用的参数是 bf16，每个 2 字节；梯度按 fp32 累加，每个 4 字节；优化器状态每个参数 12 字节，是一份 fp32 的参数加 m、v。Llama-3-8B 有 80.3 亿个参数，三项是 16 GB、32 GB、96 GB。
- 激活值 41 GiB 是[第二章第 5.3 小节](#53-为反向保存的东西激活值)算出的随 $$T$$ 线性增长的部分。朴素实现的 attention 权重表另有 128 GiB，没有画进去。
- 训练的四段里只有激活值与 $$B \times T$$ 有关，其余三段只跟参数量有关。$$B = 1$$ 时合计已经是一张 80 GB 卡的两倍多。
- 推理在参数之外只有 KV cache。每个 token 128 KiB，一个 8K 的请求 1 GiB（[第三章第 5.6 小节](#56-代价显存)），在图里是参数右边的一条细线。
- 推理的显存是被并发的请求数撑大的：48 个 8K 的请求，KV cache 是 48 GiB，超过了参数本身。

激活值和 KV cache 的另一个差别是活多久。

![显存随时间的变化（示意，不按比例）：训练连续三步里参数和优化器状态一直在，激活值在每一步的前向里涨到峰值、反向时释放，梯度在反向时算出、更新后清掉，三步是三个相同的锯齿；一次推理请求里参数只读，prefill 写入整个 prompt 的 K、V，decode 每步追加 1 个 token 的份，KV cache 一级级上涨，请求结束才释放](/img/in-post/transformer-02-memory-over-time.svg)

**说明**：

- 训练的显存每一步涨落一次。前向每过一站多留一份激活值，前向结束时到峰值；反向每走完一站释放这一站的激活值，同时写下这一站参数的梯度；更新之后 `zero_grad` 清掉梯度，回到起点。
- 训练没有跨步累积的东西：下一步换一个 batch，锯齿的形状不变。显存够不够，看的是一步里的峰值。
- 推理的前向也有中间结果，但 `torch.no_grad()` 下没有计算图持有它们，每一站的输出传给下一站之后就释放。图里只画了 prefill 那一次；decode 每步只算 1 个 token，中间结果很小，没有画。
- KV cache 只涨不落。prefill 一次写入整个 prompt 的份，之后每步多一个 token 的份，中途不能丢掉任何一段（[第三章第 5.6 小节](#56-代价显存)），请求结束时一次释放。显存够不够，看的是同时在生成的请求一共有多少个 token。
- 图的高度是示意。真实比例见上一张图：训练的峰值是参数的十几倍，一个请求的 KV cache 只有参数的十六分之一。

### 5. 三种走法的对照表

| | 训练 | 推理 prefill | 推理 decode |
|---|---|---|---|
| 前向次数 | 每个训练步 1 次 | 每个请求 1 次 | 每生成一个 token 1 次 |
| 一次前向的输入形状 | $$[B, T]$$，$$T$$ 几千 | $$[B, T]$$，$$T$$ = prompt 长度 | $$[B, 1]$$ |
| causal mask | $$T \times T$$ 下三角 | 同左 | 新 token 看全部历史，天然满足，不需要 mask 矩阵 |
| dropout | 配置了才开（`model.train()`）；nanoGPT 预训练默认 dropout = 0 | 关（`model.eval()`） | 关 |
| 有用的输出位置 | 全部 $$T$$ 个 | 只有最后 1 个 | 那 1 个 |
| 保存的中间量 | 激活值（为反向，用完释放） | 每层的 K、V（存进 cache） | 追加 K、V |
| 反向 / 更新 | 有 | 无 | 无 |
| 显存大头 | 参数 + 梯度 + 优化器状态 + 激活值 | 参数 + KV cache | 参数 + KV cache |
| 瓶颈 | 计算 + 激活值显存 | 计算（TTFT） | 访存：每步读全部权重 + cache（TPOT） |
| 采样 | 无：目标是真实 token | 从最后位置的分布抽 1 个 | 同左 |

Table: 训练、prefill、decode 三种运转方式的差别

一个常见的误解是"推理就是训练的前向"。对 prefill 大致成立；decode 完全是另一种形态——$$[B, 1]$$ 的输入、没有 mask 矩阵、靠 cache 而不是靠重算、瓶颈在访存而不在计算。推理引擎（vLLM、TensorRT-LLM）的大部分工程都在优化 decode 这一形态，[《大模型推理系统揭秘（01）：为什么 LLM Serving 比传统 DL 推理难？》](/why-llm-serving-is-hard.html)从这里讲起。

## 五、本文小结

- **训练线**：$$T + 1$$ 个连续 token → 输入与右移一位的目标 → 一次前向得到 $$[B, T, V]$$ 的 logits → $$B \times T$$ 个交叉熵取平均 → 反向沿原路给每个参数一份梯度 → AdamW 用梯度更新 m、v 再改参数（第 1 步每个参数的改动大小都约等于学习率）→ `zero_grad` 清掉累加的梯度。
- 一次前向能同时得到 $$T$$ 个训练信号，靠两件事：**causal mask** 让每个位置的预测只用前文（与推理一致），**teacher forcing** 让每个位置的输入用真实文本，不等模型自己预测（位置间可并行）。
- 反向要用前向的中间量，所以**激活值**必须保存到反向结束；它与 $$B \times T$$ 成正比，长上下文训练时比参数还大（Llama-3-8B、$$T = 8192$$：线性部分约 41 GiB，朴素实现的 attention 权重表再加 128 GiB，参数 16 GB）。
- **推理线**：prefill 一次算完 prompt（同训练前向，只取最后位置），之后每步 decode 只算 1 个 token；"第一个字慢、后面快"就是这两个阶段。decode 一步读全部权重只算 1 个 token（GPT-2 small 在 A100 上读 0.12 ms、算 0.0008 ms），所以是访存密集。
- **KV cache**：causal 结构下旧 token 的 K、V 不随新 token 改变，算一次存下来；实测有 / 无 cache 输出完全一致、生成 256 个 token 快约 4 倍，生成越长加速比越大；代价是每层每 token 一份 K、V（Llama-3-8B 128 KiB / token）。
- **上下文长度**：推理时的序列不能超过上下文长度上限，不超过训练用过的最大 $$T$$ 效果才有保证（玩具模型 $$T = 5$$ 训练，位置 5 的 loss 是 5.031，比乱猜的 2.77 还高）。序列长到上限后裁掉最左边的 token，留下的 token 位置全变，cache 整体作废。
- 训练、prefill、decode 是三种不同的运转形态，走的是同一张结构图、同一份参数。逐个方框看，差别集中在两处：位置 embedding 取第几行，attention 里 K、V 从哪里来、存到哪里去。此外还有 dropout、保存什么、瓶颈在哪的不同。KV cache 省掉的是旧 token 的 Q、K、V 和打分表里它们的那几行；训练的显存每一步涨落一次，峰值在前向结束时，推理的 KV cache 在一次请求里只涨不落（Llama-3-8B、8K：训练的一步约 188 GB，一个请求的 KV cache 1 GiB）。

配套脚本 `token_journey.py`（[ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)）实现了带 KV cache 的极小 GPT，打印本文的形状、逐位置 loss、梯度、AdamW 一步里的每个量、采样、有 / 无 cache 的一致性与计时、裁掉左边 token 前后的 K；`token_journey_decode_step.py` 复用同一个模型，打印 prefill 与 decode 第 1 步在 attention 里的形状、权重和抽出的 token；`token_journey_train_length.py` 是第三章第 6.2 小节三个模型的实验。

到这里，两篇的图都画完了：[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)画的是静态结构（每个方框是什么、形状怎么变），这一篇画的是动态线（训练的「teacher forcing → T 个 loss → 反向 → 更新」，推理的「prefill → decode → KV cache」）。[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)把它们变成代码：330 行、6 个类，每一行对应到这两篇的哪个方框、哪一步。

## 六、自测

1. 一段 $$T = 2048$$ 的训练数据，一次前向为模型提供了多少个"预测下一个 token"的训练信号？靠什么保证这些信号没有偷看答案？

   <details markdown="1"><summary>答案</summary>

   2048 个（每个位置一个；最后一个位置预测第 2049 个 token，所以取 $$T + 1$$ 个 token）。靠 causal mask：位置 $$i$$ 的输出只依赖 token $$0..i$$。见[第二章第 4 节](#4-teacher-forcinglogits--t-个-loss)。
   </details>

2. 随机初始化的 GPT-2（词表 50257）训练开始时 loss 大约是多少？为什么？

   <details markdown="1"><summary>答案</summary>

   约 $$\ln 50257 = 10.8$$。随机模型在每个位置对词表均匀乱猜，正确答案的概率约 $$1/V$$，交叉熵 $$= -\ln(1/V) = \ln V$$。玩具模型 $$V = 16$$ 时是 2.78，见[第二章第 3 节](#3-前向batch--logits)。
   </details>

3. 训练 Llama-3-8B、$$T = 8192$$ 时，为什么显存里"激活值"比 16 GB 的参数还大？推理同样的上下文为什么没有这个问题？

   <details markdown="1"><summary>答案</summary>

   反向传播要用前向的中间量（每层的输入、Q/K/V、attention 权重、FFN 中间量），它们必须保存到反向结束，大小与 $$B \times T$$ 成正比。推理没有反向，中间量用完即弃，只需要留每层的 K、V（KV cache）。见[第二章第 5.3 小节](#53-为反向保存的东西激活值)、[第三章第 5.6 小节](#56-代价显存)。
   </details>

4. KV cache 为什么只存 K 和 V、不存 Q？

   <details markdown="1"><summary>答案</summary>

   Q 只在"做预测的那个位置"用一次：新 token 的 Q 去看所有 K。旧 token 的 Q 在它自己那一步用完就没用了——之后没有人再以它为 query。而旧 token 的 K、V 每一步都被新 token 看，所以要存。见[第三章第 5.2 小节](#52-旧-token-的-kv-不随新-token-改变)。
   </details>

5. 一个请求 prompt 256 个 token、生成 256 个 token。无 KV cache 时一共前向了多少个 token 位置？有 cache 时呢？实测的加速比为什么远小于两者之比？

   <details markdown="1"><summary>答案</summary>

   无 cache：生成第 $$k$$ 个 token 时前向 $$256 + k - 1$$ 个位置，$$\sum_{k=1}^{256}(255 + k) = 98{,}176$$ 个。有 cache：prefill 256 个，之后每次 decode 1 个；配套脚本做了 256 次 decode，共 512 个（第一个新 token 由 prefill 给出，严格说只需要 255 次）。两者相差 192 倍，实测是 4.2 倍：模型很小，一次前向的耗时大部分是每次调用的固定开销，算 1 个位置和算几百个位置差不了多少。见[第三章第 5.5 小节](#55-实测一致且更快)。
   </details>

6. decode 每步的输入形状是 $$[B, 1]$$，为什么说它是"访存密集"而 prefill 是"计算密集"？

   <details markdown="1"><summary>答案</summary>

   每步不管算几个 token，全部参数都要从显存读一遍；prefill 一次读参数算 $$T$$ 个 token，平均每个 token 摊到的读取量小、计算多；decode 一次读参数只算 1 个 token，读的时间远大于算的时间：GPT-2 small 在 A100 上 decode 一步读 249 MB 要 0.12 ms，算 249 MFLOPs 只要 0.0008 ms。见[第三章第 3 节](#3-prefill-与-decode计算密集与访存密集)、[第四章](#四同一张结构图的三种走法)。
   </details>

7. 玩具模型的上下文长度上限是 8，训练时每段取 $$T = 5$$。一次反向之后 `wpe.weight.grad` 第 6 行（行号 5）的范数是多少？推理时序列长到第 6 个 token 会不会报错？

   <details markdown="1"><summary>答案</summary>

   范数是 0：前向的位置编号是 0～4，行号 5 没有被查到，改它不影响 loss。不会报错，上限是 8；但第 6 个 token 查到的是一行没训练过的随机向量，这个位置的输出没有保证。见[第三章第 6.1 小节](#61-两个限制结构上的上限与训练用过的-t)。
   </details>

8. 一个双向 attention 的 encoder（不加 causal mask）能不能像 GPT 那样用 KV cache 逐 token 处理输入？

   <details markdown="1"><summary>答案</summary>

   不能。没有 mask 时每个旧 token 都会看新来的 token，追加一个 token 后旧 token 这一层的输出全变（玩具例子里 t0 从 $$(0.92, 0.43, 0.57, 0.08)$$ 变成 $$(0.82, 0.38, 0.62, 0.18)$$），下一层的 K、V 随之全变，缓存失效。见[第三章第 5.2 小节](#52-旧-token-的-kv-不随新-token-改变)。
   </details>

9. 玩具模型的 prompt 有 3 个 token，prefill 之后做 decode 第 1 步。这一步位置 embedding 取 `wpe` 的第几行？第 0 层 attention 的打分表是什么形状？

   <details markdown="1"><summary>答案</summary>

   取第 3 行：新 token 是整段序列的第 4 个，前面已有 3 个 token 在 cache 里。打分表是 $$[1, 2, 1, 4]$$：1 个请求、2 个头、Q 只有新 token 这 1 行、K 有 cache 里的 3 行加新追加的 1 行。见[第四章](#四同一张结构图的三种走法)、[第三章第 5.4 小节](#54-decode-一步在-attention-里读写了什么)。
   </details>

10. AdamW 第 1 步，学习率 0.01。参数甲的梯度是 0.14，参数乙的梯度是 −0.00017，不计权重衰减，两个参数各改动多少？

    <details markdown="1"><summary>答案</summary>

    甲 −0.01，乙 +0.01。第 1 步修正之后 $$\hat m = g$$、$$\sqrt{\hat v} = \lvert g \rvert$$，改动是 $$-\text{lr} \cdot g / \lvert g \rvert$$：大小等于学习率，方向与梯度相反，与梯度的大小无关。见[第二章第 6.1 小节](#61-一个参数的一步梯度mv-与改动)。
    </details>

11. $$B = 4$$、$$T = 8$$ 的一个 batch，要从整数数组里取出多少个 token？输入和目标各是什么形状？

    <details markdown="1"><summary>答案</summary>

    36 个：每段 $$T + 1 = 9$$ 个连续 token，4 段。输入是每段的前 8 个，目标是后 8 个，形状都是 $$[4, 8]$$，目标是输入右移一位。见[第二章第 2.1 小节](#21-一段切几个-tokent--1-个)。
    </details>

12. 一组 logits 过 softmax 之后，分数最高的三个 token 是 token 3、token 8、token 0，概率分别是 0.244、0.138、0.066（token 13 的概率四舍五入后也是 0.066，分数比 token 0 略低，排第四）。top-k = 3 之后这三个 token 的概率各是多少？温度从 1 调到 0.5，最大的那个概率变大还是变小？

    <details markdown="1"><summary>答案</summary>

    约 0.545、0.31、0.15：其余 token 的概率置 0，留下的三个除以它们的和 0.448。变大（文中的例子从 0.244 到 0.548）：logits 除以 0.5 相当于把分数之间的差距放大一倍，概率向高分的 token 集中。见[第三章第 4 节](#4-采样从分布里抽一个-token)。
    </details>

[^q0]: **训练**：目标是输入右移一位，causal mask 保证位置 $$i$$ 只用前文，teacher forcing 把真实文本当作每个位置的输入，于是 $$T$$ 个位置互不依赖、一次前向同时得到 $$T$$ 个交叉熵；反向沿原路给每个参数梯度，为此要保存与 $$B \times T$$ 成正比的激活值。**推理**：causal 结构下旧 token 的 K、V 不随新 token 改变，prefill 算一次存进 KV cache，decode 每步只算新 token 的 Q、K、V 并追加——省的是每步重算整段的计算（256 + 256 实测约 4 倍），花的是每层每 token 一份 K、V 的显存（Llama-3-8B 128 KiB / token）。详见[第二章](#二训练线从语料到一次参数更新)、[第三章第 5 节](#5-kv-cache为什么旧-token-不用重算)。
