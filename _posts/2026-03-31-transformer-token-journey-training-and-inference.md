---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（02）：一个 token 的旅程——训练侧与推理侧"
subtitle: "The Dynamic View: What Happens to a Token During Training and During Inference"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
updated: 2026-12-02
---

> **本篇在系列中的位置。** 《Transformer 原理与实现》系列的第二篇。[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)给了静态结构，本篇讲 token 怎么流过它：训练侧的 teacher forcing 与反向，推理侧的 prefill、decode 与 KV cache；[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)把这两条动态线对应到 nanoGPT 的代码。完整地图见[总纲](/transformer-and-llm-structure-implementation-and-evolution.html)。

[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)把 Transformer 的每个方框打开看了一遍，但那是一张**静止**的图。同一台机器在两种场合下的运转方式很不一样：**训练**时一句话的几千个 token 一起进去、几千个 loss 一起出来、梯度沿原路返回、几十亿参数各挪一小步；**推理**时先把用户的问题一次算完，然后一个字一个字往外吐，每吐一个字只算一个 token。不搞清这两条动态线，就解释不了几件天天碰到的事：为什么训练一次前向能同时算 $$T$$ 个位置的预测、为什么推理"第一个字慢、后面快"、KV cache 到底缓存了什么、为什么训练长上下文时"激活值"比参数本身还占显存。

这一篇用一个 2 层、8 维、16 个词的玩具 GPT 把两条线走通，每一步打印形状和数字；再用 512 个 token 的模型实测 KV cache 带来的 8 倍加速。《Transformer 长什么样》画的是静态结构，这一篇画的是动态线；[《手搓 GPT（上）》](/nanogpt-model-py-line-by-line.html)把两篇的图变成 nanoGPT 的代码。

本篇要回答的核心问题是：

> **训练时一句话的 $$T$$ 个 token 进入模型，为什么一次前向就能得到 $$T$$ 个训练信号？推理时为什么前面的 token 不用重算——KV cache 里存的是什么、省了什么、花了什么？[^q0]**

## 一、总览：同一台机器的两种运转方式

同一份参数有两种用法：训练时它在一个循环里被反复改写，推理时它被冻结、只读。下图左边是训练的一步，右边是一次推理请求：

![同一个模型的两条动态线。左：训练是一个循环——取一个 batch，前向得到 [B, T, V] 的 logits 并沿路保存激活值，B × T 个交叉熵平均成 loss，反向给每个参数一份 .grad，AdamW 更新参数，再取下一个 batch。右：推理时参数冻结——prompt 先做一次 prefill 并把每层的 K、V 写进 cache，然后在「只取最后位置的分布采样一个 token」与「只喂这 1 个 token 做 decode、读写 KV cache」之间循环，直到 EOS](/img/in-post/transformer-02-two-dynamic-lines.svg)

左半边，训练的一步：

- **batch**：从语料里取 $$B$$ 段，每段 $$T + 1$$ 个连续 token。输入是这一段的前 $$T$$ 个，目标是后 $$T$$ 个，两者错开一位，中间 $$T - 1$$ 个重叠，所以一共是 $$T + 1$$ 个而不是 $$2T$$ 个。每步换一批（第二章）。
- **logits**：一次前向的输出，形状 $$[B, T, V]$$，每个位置一行词表分数；$$T$$ 个位置同时各预测自己的下一个 token（第二章）。
- **激活值**：前向每一站的中间结果。反向要用，所以由 Autograd 的计算图持有到反向结束；大小与 $$B \times T$$ 成正比（第三章）。
- **loss**：$$B \times T$$ 个交叉熵的平均，一个标量，也是反向的起点（第三章）。
- **`.grad`**：`loss.backward()` 给每个参数算出的梯度，与参数同形状，挂在参数自己的 `.grad` 属性上（第三章）。
- **AdamW 更新**：优化器读 `.grad`、更新自己为每个参数保存的两份动量（m、v），再原地改写参数；`zero_grad` 之后回到取 batch（第四章）。

右半边，一次推理请求：

- **prefill**：prompt 的 $$T$$ 个 token 做一次前向，与训练的前向相同，但只用最后一个位置的分布；同时把每层的 K、V 写进 cache（第五章）。
- **采样**：从最后位置的词表分布里抽出一个 token，接到序列末尾（第五章）。
- **decode**：只喂刚抽出的 1 个 token 做前向，得到下一个分布；与采样交替循环，直到 EOS 或长度上限（第五章）。
- **KV cache**：每层、每个已处理 token 的 K 和 V。prefill 写入，decode 每步读全部、追加 1 个 token 的份；请求结束才释放（第六章）。

两条线上一共有六种中间量与状态，产生的时机、存放的位置和存活的时间各不相同，显存账和「什么能丢、什么不能丢」都由这三项决定：

| 中间量 / 状态 | 什么时候产生 | 存在哪里 | 活多久 | 哪一侧有 | 大小跟什么成正比 |
|---|---|---|---|---|---|
| 参数 | 构造模型时创建并初始化，或从 checkpoint 载入 | 模型各层的 `nn.Parameter`（玩具模型里如 `wte.weight`、`blocks.0.attn.c_attn.weight`），在模型所在设备的内存里，用 GPU 时就是显存 | 整个训练 / 服务进程；训练时每步被原地改写，推理时只读 | 训练、推理 | 参数量，与 $$B$$、$$T$$ 无关（玩具模型 1,952 个数；Llama-3-8B bf16 16 GB） |
| 激活值 | 前向每一站算出输出时 | Autograd 计算图的节点引用着它们，不挂在模型的属性上 | 到本步 `loss.backward()` 走完为止 | 训练（推理在 `torch.no_grad()` 下不建计算图，中间结果用完即弃） | $$B \times T$$；朴素实现的 attention 权重表是 $$T^2$$ |
| logits | `lm_head` 输出时 | 前向返回的一个 $$[B, T, V]$$ 张量 | 训练：到本步反向结束<br/>推理：取出最后位置采样后丢弃 | 训练、推理 | $$B \times T \times V$$ |
| 梯度 | `loss.backward()` 时 | 每个参数的 `.grad` 属性，与参数同形状、同设备 | 到 `optimizer.zero_grad()` 为止，下一步重新算 | 训练 | 参数量 |
| 优化器状态（m、v） | 第一次 `optimizer.step()` 时为每个参数创建 | 优化器对象的 `state` 字典：每个参数两个同形状张量 `exp_avg`、`exp_avg_sq` | 整个训练过程，每步更新；续训要用，所以随 checkpoint 保存 | 训练 | 2 × 参数量 |
| KV cache | prefill 写入 $$T$$ 个 token 的份，decode 每步追加 1 个 | 每层一对张量，形状 $$[B, h, \text{已有 token 数}, d_h]$$；配套脚本里是每层一个含 `k`、`v` 两个键的字典，推理引擎里是专门管理的显存块 | 一次请求的生成过程；请求结束释放 | 推理 | 层数 × 已有 token 数（Llama-3-8B 128 KiB / token） |

Table: 两条动态线上的六种中间量与状态：何时产生、存在哪里、活多久

| | 训练（一步） | 推理（一次请求） |
|---|---|---|
| 输入 | $$B$$ 句话、每句 $$T$$ 个 token，全部已知 | 一个 prompt（$$T$$ 个 token），之后每次 1 个新 token |
| 前向次数 | 1 次 | 1 次 prefill + 每个生成的 token 1 次 decode |
| 一次前向算多少位置 | $$T$$ 个位置全算、全有用 | prefill 算 $$T$$ 个只用最后一个；decode 只算 1 个 |
| 有没有反向 | 有：loss → 梯度 → 更新参数 | 无：参数冻结 |
| 显存大头 | 参数 + 梯度 + 优化器状态 + **激活值** | 参数 + **KV cache** |
| 需要存的中间量 | 每层的输入、Q/K/V、attention 权重、FFN 中间量（为反向） | 每层每个 token 的 K、V（为下一步） |

Table: 训练与推理：同一个模型，两条不同的动态线

两条线共用[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)的全部结构，区别只在"进什么、算几次、留什么"。下面先走训练线（第二至四章），再走推理线（第五、六章），最后把训练的前向、prefill、decode 三种走法放回那张结构图上，逐个方框对照（第七章）。

本文的章节安排：

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 训练侧：从语料到一次前向 | 语料的准备：语料 → 一个整数数组<br/>取 batch：整数数组 → 一个 batch（一段切几个 token，从哪里切，$$B$$ 和 $$T$$ 取多大）<br/>前向：batch → logits<br/>teacher forcing：logits → $$T$$ 个 loss<br/>上下文长度：训练的 $$T$$ → 推理能用的长度 |
| 三 | loss 与反向 | 交叉熵<br/>反向沿哪条路走：梯度怎样按注意力权重回传<br/>为反向保存的激活值有多大：Llama-3-8B 的一笔粗账 |
| 四 | 更新 | AdamW 走一步；一步的完整清单 |
| 五 | 推理侧：prefill 与 decode | 逐 token 生成<br/>生成的前两步：送进什么、抽出什么<br/>为什么第一个 token 慢：读权重与计算的粗账<br/>采样 |
| 六 | KV cache | 为什么旧 token 不用重算：追加一个 token 的手算<br/>decode 一步在 attention 里读写了什么<br/>实测有 / 无 cache 一致且快 8 倍<br/>代价 |
| 七 | 同一张结构图的三种走法 | 训练的前向、prefill、decode 在每个方框上的形状和做法<br/>mask、dropout、瓶颈的对照表 |
| 八 | 本文小结 |  |
| 九 | 自测 | 九道题 |

Table: 本文的章节安排

玩具模型：$$V = 16$$ 个词、$$d = 8$$、2 层、每层 2 个头、上下文上限 8。结构与 nanoGPT 完全一致（`wte` / `wpe` / `Block` / `ln_f` / `lm_head`），只多了一个可选的 KV cache——配套脚本 `token_journey.py` 就是本文全部数字的来源。下文所有形状、loss、梯度和计时都是这个玩具模型的实际输出，不是运行 nanoGPT 得到的；nanoGPT 的 GPT-2 small 换成 $$V = 50257$$、$$d = 768$$、12 层、上下文 1024，每一站的形状规律完全相同，只是数字变大。

## 二、训练侧：从语料到一次前向

训练的一步，在前向之前还有两件事：语料编码成 token 编号，再从里面切出一个 batch。本章按数据流动的顺序走：

| 节 | 数据走到哪 | 回答的问题 |
|---|---|---|
| 1 | 语料 → 一个整数数组 | 训练读的是什么 |
| 2 | 整数数组 → 一个 batch | 2.1 一段切几个 token<br/>2.2 从哪里切<br/>2.3 $$B$$ 和 $$T$$ 取多大 |
| 3 | batch → logits | 每一站的形状 |
| 4 | logits → $$T$$ 个 loss | 一次前向为什么有 $$T$$ 个训练信号<br/>每个位置的概率和 loss 怎么算 |
| 5 | 训练的 $$T$$ → 推理能用的长度 | $$T$$ 小于上下文长度上限时会怎样 |

Table: 第二章的顺序：从语料到一次前向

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

- **$$T$$**：上限是模型的上下文长度，预训练通常取满（[本章第 5 节](#5-上下文长度训练的-t--推理能用的长度)）。$$T$$ 越大，一段里前文长的样本越多；attention 的算量按 $$T^2$$ 增长。
- **$$B$$**：一步处理 $$B \times T$$ 个位置，loss 和梯度是这些位置的平均。$$B$$ 越大，梯度里的随机波动越小，一步占的显存和时间也越多（[本文「为反向保存的东西：激活值」一节](#3-为反向保存的东西激活值)：激活值的占用正比于 $$B \times T$$）。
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
  wpe 查表                                 (5, 8)         ← 5 个位置各一个向量，广播加到每句上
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
- 正确答案的概率越接近 1，loss 越接近 0。为什么用负对数见[第三章第 1 节](#1-交叉熵)。

**训练怎样改变这个概率。** 概率由参数算出，训练改的是参数：反向算出每个参数的梯度（[第三章](#三loss-与反向)），优化器按梯度把参数改一点（[第四章](#四更新adamw-走一步)）。下一次前向，同样的输入算出的 16 个分数就不一样了，概率也跟着变。配套脚本在同一个 batch 上连续更新 100 步，每步之后重新前向一次：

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
2. **目标用真实的下一个 token，而不是模型自己刚预测的那个**。如果位置 3 的输入要等位置 2 预测出来才知道，就串行了；直接把真实文本喂进去，5 个位置互不依赖，可以并行算。这个做法叫 **teacher forcing**（老师强制喂正确答案）。

于是一段 $$T$$ 个 token 的输入提供 $$T$$ 个训练样本，成本只是一次前向。这 $$T$$ 个样本的前文长度各不相同，依次是 1、2、……、$$T$$ 个 token，就是本节开头那张表的「看到」那一列。这是 decoder-only 训练效率高的根本原因（《Transformer 长什么样》的「为什么 mask：只能看左边」一节提过这一点）。代价是训练时模型从没见过"自己刚犯的错"，推理时错一个字后面就可能越错越远（exposure bias），后训练系列的 RL 部分处理这个问题。

### 5. 上下文长度：训练的 T → 推理能用的长度

模型的上下文长度是写在配置里的一个上限，nanoGPT 叫 `block_size`。训练时每段的输入长度 $$T$$ 不能超过它，推理时 prompt 加上已生成的 token 也不能超过它：

| 对比项 | 本文的玩具模型 | nanoGPT 训练 GPT-2 small |
|---|---|---|
| 上下文长度上限 | 8，`wpe` 有 8 行 | 1024，`wpe` 有 1024 行 |
| 训练时每段的输入长度 $$T$$ | 本文取 5 | 1024，`get_batch` 每段都切满 |
| 一段提供的训练样本的前文长度 | 1～5 | 1～1024 |
| 推理时能处理的序列长度 | 1～8 | 1～1024 |

Table: 训练时每段的长度 T 与模型的上下文长度上限

推理时的序列长度受两个限制：

1. **不能超过上下文长度上限**。这是硬限制：GPT-2 的位置表 `wpe` 只有 `block_size` 行，超过就查不到。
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

- 梯度说的是「这个数变一点，loss 变多少」。第 5～7 行没有进入这次前向的计算，改它们不影响 loss，所以梯度是 0（反向见[第三章](#三loss-与反向)）。
- 每一步都取 $$T = 5$$，这三行每一步的梯度都是 0。优化器不会把它们往有用的方向改，它们一直是随机初始化的值，权重衰减只会把它们按比例缩小。
- 推理时序列长到 6 个 token，第 6 个 token 的位置编号是 5，加到它的词向量上的是 `wpe` 的第 5 行，一个没训练过的随机向量。程序不报错，但这个位置的输出没有保证；它后面的 token 做 attention 时会读到它，也跟着受影响。
- 反过来，比 $$T$$ 短的长度都有保证：一段长 $$T$$ 的训练数据包含前文长度 1～$$T$$ 的全部情形（[本章第 4 节](#4-teacher-forcinglogits--t-个-loss)），所以推理时 prompt 不必凑满上下文长度。
- 模型标称的上下文长度（GPT-2 的 1024、Llama-3-8B 的 8K）既是结构上的上限，也是训练覆盖到的最大长度。

**为什么没训练过的长度没有保证。** 参数是训练一步一步改出来的，每一步改的依据只有这一步的 loss，loss 又只由训练时出现过的输入算出。没出现过的输入，没有任何一步为它改过参数，模型在它上面算出什么，都没有被纠正过。超过训练长度时有两种这样的输入：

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
- **真实的 LLM 上，第 2 种情况通常不行。** 自然语言里要学的规律比「看前一个位置」复杂得多。论文《Extending Context Window of Large Language Models via Positional Interpolation》（Chen 等，2023）报告：用 RoPE、训练长度 2048 的 LLaMA 直接用在更长的窗口上，困惑度大幅上升，要经过微调才能用更长的窗口。

## 三、loss 与反向

### 1. 交叉熵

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

> [!WARNING] 一个真实的坑：切片得到的 targets 不能用 view
> 这里 `targets` 是 `idx[:, 1:]` 切出来的，在内存里不连续，用 `.view(-1)` 会报错，要用 `.reshape(-1)`。[《PyTorch 深度实践（02）：Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲的 stride 问题在训练代码里长这样。

### 2. 反向沿哪条路

`loss.backward()` 从这个标量出发，沿前向的每一步反着走一遍（《[深度学习基础（03）：反向传播——手推一个两层网络](/backpropagation-by-hand.html)》的链式法则、[《PyTorch 深度实践（03）：自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)的 Autograd）：lm_head → `ln_f` → block1 的 FFN → block1 的 attention → block0 …… → `wpe`、`wte`。每个参数拿到一份和自己同形状的梯度：

```text title='backward 后每个参数拿到同形状的梯度'
  wte.weight                   参数 (16, 8)      梯度范数 1.0940
  wpe.weight                   参数 (8, 8)       梯度范数 0.6659
  blocks.0.ln_1.weight         参数 (8,)         梯度范数 0.0009
  blocks.0.attn.c_attn.weight  参数 (24, 8)      梯度范数 0.0493
  ……共 28 个参数张量、1,952 个数，每个都有 .grad
```

反向过 attention 时，梯度会**沿着注意力权重流回被关注的 token**：位置 4 的 loss 会通过 attention 权重影响 token 0 的表示——这就是"远处的 token 也能得到训练信号"的机制，RNN 做不到这一点（《[深度学习基础（10）：RNN——从 LSTM 到 attention 的诞生](/rnn-lstm-and-the-birth-of-attention.html)》）。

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

### 3. 为反向保存的东西：激活值

链式法则要用到前向的中间结果——算 $$W_1$$ 的梯度要有 FFN 的输入、算 $$V$$ 投影的梯度要有 attention 权重。所以前向时这些中间量不能丢，要一直留到反向用完。它们统称**激活值**（activations），每层要留：LayerNorm 的输入、Q / K / V、attention 权重 $$[B, h, T, T]$$、FFN 的 $$4d$$ 维中间量、各处的残差流……

关键性质：激活值的大小与 $$B \times T$$ **成正比**，而参数与它无关。玩具模型看不出来，换成 Llama-3-8B、$$B = 1$$、$$T = 8192$$、bf16（每个数 2 字节）粗算一遍。它的形状：32 层，$$d = 4096$$，32 个 query 头，K、V 各 1024 维（GQA，8 个 KV 头 × 128），FFN 中间层 14336 维、三个矩阵（gate、up、down）。只数反向一定要用到的大块，不数 LayerNorm 的均值方差、mask 这些小东西：

| 每层要留的东西 | 每个 token 多少个数 | 每层（8192 个 token） | 32 层 |
|---|---:|---:|---:|
| 两个 LayerNorm 各自的输入与输出 | $$4 \times 4096 = 16{,}384$$ | 0.25 GiB | 8 GiB |
| Q、K、V | $$4096 + 1024 + 1024 = 6{,}144$$ | 0.09 GiB | 3 GiB |
| attention 输出（$$W_O$$ 的输入） | 4,096 | 0.06 GiB | 2 GiB |
| FFN：gate、up 的输出，SiLU 的输出，相乘的结果 | $$4 \times 14336 = 57{,}344$$ | 0.88 GiB | 28 GiB |
| 小计（随 $$T$$ 线性增长） | 83,968 | 1.28 GiB | **41 GiB** |
| attention 权重 $$P$$：$$[h, T, T]$$ | $$32 \times 8192 = 262{,}144$$ | 4 GiB | **128 GiB** |

Table: Llama-3-8B、B = 1、T = 8192 训练时每层为反向保存的激活值（bf16 粗算）

参数只有 16 GB，而光是线性增长的那部分就有 41 GiB；朴素实现还要再存每层一张 $$[h, T, T]$$ 的权重表，每层 4 GiB（$$32 \times 8192^2 \times 2$$ 字节），32 层 128 GiB，而且随 $$T^2$$ 增长。FlashAttention 不存这张表，反向时重算，于是只剩那 41 GiB 左右（另加最后一层 $$[T, V]$$ 的 logits：$$8192 \times 128256$$ 个数，fp32 时 3.9 GiB）。推理时同一条 8K 的请求，KV cache 只要 1 GiB（第六章第 3 节）。

这就是为什么训练长上下文比推理长上下文难得多、为什么有"激活值重算"（activation checkpointing：前向只留每层的输入，反向时把这一层再算一遍，用时间换显存）这类技术。[《大规模训练工程（01）：训练任务的状态解剖——显存账与 MFU》](/training-state-anatomy-memory-and-mfu.html)把参数、梯度、优化器状态、激活值四块放在一起算，[《大规模训练工程（07）：千卡配置实战——并行搭配、micro-batch、激活重计算与 MFU 调优》](/thousand-gpu-configuration-and-mfu-tuning.html)讲怎么在重算与显存之间取舍。

![前向与反向的配合：第一行是前向，从 wte + wpe 经 block0、block1、ln_f、lm_head 走到 loss；第二行是每一站在前向时存下的激活值（token 编号和位置编号、LayerNorm 的输入、Q/K/V、attention 权重、FFN 中间量、ln_f 的输出、logits 和目标）；第三行是反向，从交叉熵的反向出发，依次经过 lm_head、ln_f、block1、block0，最后到查表的反向，每一站读本站存下的激活值、收到右边一站传来的梯度，算出本站参数的 .grad，再把梯度传给左边一站](/img/in-post/transformer-02-forward-backward-activations.svg)

**说明**：

- 反向是一站一站往回走的：loss → `lm_head` → `ln_f` → block1 → block0 → `wte` / `wpe`。loss 不直接连到任何一站的 `.grad`，最左边的 `wte`、`wpe` 要等梯度穿过前面所有站才拿到自己的 `.grad`。
- 每一站做两件事：用右边传来的梯度和本站存下的激活值，算出本站参数的 `.grad`；再算出对本站输入的梯度，传给左边一站。
- 一站的反向算完，这一站存下的激活值就可以释放。
- loss 这一站没有参数，它只把反向的起点（loss 对自己的导数 1）变成对 logits 的梯度。
- 玩具模型和 nanoGPT 的 `lm_head` 与 `wte` 共用一个权重矩阵，图里这两站的 `.grad` 是同一个张量：`lm_head` 的反向先加进一份，查表的反向再加进一份。

## 四、更新：AdamW 走一步

有了每个参数的 `.grad`，优化器把参数沿梯度反方向挪一小步（《[深度学习基础（06）：优化器——从 SGD 到 AdamW 与学习率调度](/optimizers-from-sgd-to-adamw.html)》的 AdamW：不是直接减梯度，而是维护每个参数的一阶、二阶动量再决定步长）。同一个 batch 更新前后：

```text title='AdamW 走一步：同一 batch 更新前后的 loss'
  更新前 2.7805 → 更新后 2.6832（同一 batch；真实训练每步换一个新 batch）
```

一步就下降了 0.1——但这是在**同一个 batch** 上量的，只说明更新方向对；真正的进步要看新 batch 上的 loss（《[LLM 时代的经典机器学习（01）：什么是学习——划分、泛化、过拟合与偏差-方差](/what-is-learning-splits-generalization-and-bias-variance.html)》：训练集 vs 验证集）。

到这里训练的一步走完了，也就是[《算法工程师的工具箱（03）：PyTorch 使用层（上）——五个对象与二十行训练循环》](/pytorch-in-use-five-objects-and-a-training-loop.html)那二十行的每一行在模型内部对应的事：

1. 取一个 batch：$$T + 1$$ 个连续 token → 输入 $$x$$ 与目标 $$y$$（右移一位）；
2. 前向：$$[B, T] \to [B, T, d] \to \cdots \to [B, T, V]$$，沿路保存激活值；
3. loss：$$B \times T$$ 个交叉熵取平均；
4. 反向：沿原路算出每个参数的 `.grad`，用完释放激活值；
5. 更新：AdamW 用 `.grad` 与动量改参数；`zero_grad`；
6. 换下一个 batch，回到 1。几十万步之后就是一个语言模型（[《手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型》的「实跑：0.8M 参数、2000 步、7 分钟」一章](/nanogpt-train-py-and-training-a-model-that-writes.html#十实跑08m-参数2000-步7-分钟)实训一个）。

## 五、推理侧：prefill 与 decode

### 1. 生成是一个循环

推理时参数冻结，模型只做前向，而且是**一个 token 一个 token**地生成：给 prompt，算出下一个 token 的分布，从中抽一个，接到 prompt 后面，再算、再抽……直到抽到结束符（EOS）或达到长度上限。用玩具模型走 5 步（贪心：每步取概率最大的）：

```text title='玩具模型贪心生成 5 步：prefill 与 decode 的形状'
  prefill：输入 (1, 3)，每层 cache 里 K 的形状 (1, 2, 3, 4)  [B, h, 已有 token 数, d_h]
  decode 第 1 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 4, 4)，新 token 14
  decode 第 2 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 5, 4)，新 token 0
  decode 第 3 步：输入形状 (1, 1)，cache 里 K 变成 (1, 2, 6, 4)，新 token 0
  ……
  生成: [3, 7, 1, 14, 0, 0, 0, 0]
```

（未训练的模型生成的是无意义的 token，这里只看形状；[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)训完的模型会续写出像莎士比亚的句子。）

配套脚本 `token_journey_decode_step.py` 把这次生成的前两步展开，打印每一步最后一个位置的分布里概率最高的三个 token：

| 步骤 | 送进模型的 token | 得到几行 logits | 概率最高的三个 token | 抽出 |
|---|---|---|---|---|
| prefill | 3、7、1，位置 0～2 | 3 行，只用最后 1 行 | 14：0.0701<br/>10：0.0687<br/>7：0.0650 | 14 |
| decode 第 1 步 | 14，位置 3 | 1 行 | 0：0.0698<br/>14：0.0697<br/>7：0.0676 | 0 |

Table: 玩具模型生成的前两步：送进什么、抽出什么

**说明**：

- prefill 算出 3 行 logits，前 2 行没有用到。它们预测的是第 1、2 个位置上的 token，而这两个 token 就在 prompt 里，是已知的。
- decode 第 1 步送进模型的只有刚抽出的 14，前面的 3、7、1 不再送。14 通过 cache 里的 K、V 读到它们的信息（第六章）。
- 模型没有训练过，16 个 token 的概率都在 $$1/16 = 0.0625$$ 附近，抽出哪个没有意义，这里看的是流程。

这个循环天然分成两个阶段：

- **prefill**（预填充）：prompt 的 $$T$$ 个 token 一次前向——和训练的前向**一模一样**，$$T$$ 个位置同时算，但只有最后一个位置的分布有用（它预测第一个新 token）。这一步是矩阵乘法为主的"计算密集"阶段，决定了用户等第一个字的时间（TTFT，time to first token）。
- **decode**（解码）：之后每一步只喂**1 个**新 token（形状 $$[1, 1]$$），得到 1 个分布，抽 1 个 token。这一步计算量很小、但要把全部参数从显存读一遍，是"访存密集"阶段，决定了后面每个字之间的间隔（TPOT / ITL）。

"计算密集"和"访存密集"可以用 GPT-2 small 在一张 A100 上粗算出来。A100 的 bf16 峰值是 312 TFLOP/s，显存带宽约 2.0 TB/s；GPT-2 small 有 1.24 亿参数，bf16 下 249 MB。一个 token 过一遍模型约 $$2N = 249$$ MFLOPs（每个参数一次乘法一次加法，attention 打分那部分在短上下文时很小，先不计）：

| 一次前向 | 计算量 | 从显存读的权重 | 只算的时间 | 只读的时间 |
|---|---:|---:|---:|---:|
| decode，$$B = 1$$，1 个 token | 249 MFLOPs | 249 MB | 0.0008 ms | 0.12 ms |
| prefill，1024 个 token | 255 GFLOPs | 249 MB | 0.82 ms | 0.12 ms |

Table: GPT-2 small 在 A100 上一次前向的计算与读权重时间（理想峰值粗算，不含 KV cache 与激活的读写）

decode 一步里读权重的时间是计算时间的 150 倍：GPU 的算力几乎都在等数据。prefill 读一遍权重、算 1024 个 token，计算时间反过来比读的时间长。两者读的权重一样多，差别全在"读一次算几个 token"。所以 decode 想提高利用率，办法是把很多请求拼成一个 batch，读一次权重同时算 $$B$$ 个 token。[《现代 LLM 结构（02）：前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)用 Roofline 模型把这笔账算完整。

"第一个字慢、后面快"就是 prefill 与 decode 的区别在用户体验上的样子：

![一次请求的时间线（示意，不按比例）：先是一大段 prefill，把 T 个 prompt token 一次前向算完，结束时吐出第一个 token mat，这一段就是 TTFT；之后是一串很短的 decode，每段只算 1 个 token、吐出 because、it、was、tired……，相邻两个字的间隔就是 TPOT，每步都要把全部权重从显存读一遍](/img/in-post/transformer-02-prefill-decode-timeline.svg)

### 2. 从分布里抽一个 token

每步得到的是词表上的一个分布，怎么变成一个 token？最简单是取概率最大的（贪心），但那样会重复、呆板；实际用**采样**：按概率随机抽，再用温度调节分布的尖锐程度、用 top-k / top-p 砍掉长尾（《[算法工程师的数学（05）：从最大似然到交叉熵——第一个要会推的 loss](/from-maximum-likelihood-to-cross-entropy.html)》讲温度，[《高效推理与压缩（01）：解码策略、采样与约束生成》](/decoding-strategies-sampling-and-constrained-generation.html)讲采样策略）。nanoGPT 的 `generate` 就是"温度 + top-k + 按概率抽"三行，[《手搓 GPT（上）》的「generate：温度、top-k、采样」一章](/nanogpt-model-py-line-by-line.html#八generate温度top-k采样)在那几行旁边用 5 个 logits 把温度和 top-k 手算一遍。采样意味着同一个 prompt 每次生成不同——这是特性不是 bug，评测时要固定它。

## 六、KV cache：为什么旧 token 不用重算

### 1. 朴素做法在浪费什么

最朴素的 decode：每生成一个 token，把**整段序列**（prompt + 已生成的）重新前向一遍，取最后一个位置。生成第 100 个 token 时要算 $$T + 100$$ 个位置，其中 $$T + 99$$ 个上一步刚算过。总计算量随生成长度平方增长。nanoGPT 的 `generate` 就是这种写法：循环里每步执行 `logits, _ = self(idx_cond)`，把当前整段序列送进模型，没有 KV cache。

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

于是：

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

下图是 decode 第 1 步在第 0 层第 0 个头里读写的东西。prompt 是第五章的 `[3, 7, 1]`，新 token 是 14：

![decode 第 1 步在 attention 里读写了什么（第 0 层第 0 个头）：cache 里已有 prefill 写入的 3 行 K、3 行 V；新 token 14 只算自己的 q、k、v，k、v 追加成第 4 行，q 与 4 行 K 打分得到 4 个权重，权重乘 V 的 4 行相加得到这个头的输出](/img/in-post/transformer-02-decode-step-attention.svg)

**说明**：

- 进来时 cache 里的 K、V 各有 3 行，是 prefill 写入的。这一步没有重算它们，也没有把 3、7、1 再送进模型。
- `c_attn` 只算了 token 14 这 1 行，得到 q、k、v 各 4 维（$$d_h = d / h = 8 / 2 = 4$$）。k、v 追加到 cache 末尾，K 从 $$[1, 2, 3, 4]$$ 变成 $$[1, 2, 4, 4]$$。
- 打分表只有 1 行 4 格：q 分别与 4 行 K 点积。训练时 $$T = 5$$，打分表是 $$5 \times 5$$，每一行是一个位置的预测；decode 只有最后一个位置要预测，所以只剩一行。
- 这一行的 4 格对应位置 0～3，都在新 token 的左边或者是它自己，没有要遮掉的格子。脚本数出的被 mask 遮掉的格子数：训练 $$T = 5$$ 时每个头 10 个，prefill 3 个，decode 0 个。
- 4 个权重是 0.250、0.250、0.251、0.249，接近平均，因为模型没有训练过。
- q 用完就丢，后面没有哪一步会再以 token 14 为 query。

### 2. 实测：一致，且快 8 倍

有 cache 和没 cache 必须给出**完全相同**的结果，否则就是实现错了：

```text title='有无 cache 的生成结果完全一致'
  无 cache 生成: [3, 7, 1, 14, 0, 0, 0, 0]
  有 cache 生成: [3, 7, 1, 14, 0, 0, 0, 0]
  两者一致: True
```

把模型放大到 $$d = 64$$、4 层、prompt 256 个 token、生成 256 个（CPU）：

```text title='d=64、4 层、256+256 token：有 cache 快 7.9 倍'
  无 cache（每步重算整段，长度 256→512）: 0.74 s
  有 cache（每步只算 1 个 token）       : 0.09 s   快 7.9 倍
  代价：cache 里存着 4 层 × K、V × 512 token × 64 维 × 4 B = 1024 KiB
```

加速比大致等于"平均序列长度"（这里 384）除以"每步实际算的 token 数"（1）再打个折——生成越长、prompt 越长，省得越多。真实服务里 decode 阶段的每一步几乎全靠 cache。

### 3. 代价：显存

省下的是计算，花掉的是显存：每层、每个 token 都要存一份 K 和一份 V。Llama-3-8B：32 层 × 2（K、V）× 8 个 KV 头 × 128 维 × 2 字节（bf16）= **128 KiB / token**；一个 8K 上下文的请求 1 GiB，一张 80 GB 的卡除掉 16 GB 权重只能同时服务几十个这样的请求。这就是为什么[《现代 LLM 结构（04）：Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)整篇在讲怎么把 K、V 做小（GQA 把 KV 头从 32 减到 8 已经省了 4 倍；MLA 再压），也是 Infra vLLM 系列的核心矛盾（PagedAttention 就是给 KV cache 做的内存管理）。

> [!NOTE] Java 经验参照：KV cache 是 memoization，不是可淘汰的缓存
> KV cache 的做法与 memoization 相同：结果只由输入决定，算一次存下来，以空间换时间。它与 Caffeine、Redis 这类缓存的差别在于条目不能随意淘汰——之后每一步 decode 都要读**全部**历史 token 的 K、V，缺一个 token 的份，新 token 的输出就是错的。显存不够时只能把整条请求的 cache 释放掉，之后从 prompt 重新 prefill。

## 七、同一张结构图的三种走法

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

| | 训练 | 推理 prefill | 推理 decode |
|---|---|---|---|
| 一次前向的输入形状 | $$[B, T]$$，$$T$$ 几千 | $$[B, T]$$，$$T$$ = prompt 长度 | $$[B, 1]$$ |
| causal mask | $$T \times T$$ 下三角 | 同左 | 新 token 看全部历史，天然满足，不需要 mask 矩阵 |
| dropout | 开（`model.train()`） | 关（`model.eval()`） | 关 |
| 有用的输出位置 | 全部 $$T$$ 个 | 只有最后 1 个 | 那 1 个 |
| 保存的中间量 | 激活值（为反向，用完释放） | 每层的 K、V（存进 cache） | 追加 K、V |
| 反向 / 更新 | 有 | 无 | 无 |
| 瓶颈 | 计算 + 激活值显存 | 计算（TTFT） | 访存：每步读全部权重 + cache（TPOT） |
| 采样 | 无：目标是真实 token | 从最后位置的分布抽 1 个 | 同左 |

Table: 训练、prefill、decode 三种运转方式的差别

一个常见的误解是"推理就是训练的前向"。对 prefill 大致成立；decode 完全是另一种形态——$$[B, 1]$$ 的输入、没有 mask 矩阵、靠 cache 而不是靠重算、瓶颈在访存而不在计算。推理引擎（vLLM、TensorRT-LLM）的大部分工程都在优化 decode 这一形态。

## 八、本文小结

- **训练侧**：$$T + 1$$ 个连续 token → 输入与右移一位的目标 → 一次前向得到 $$[B, T, V]$$ 的 logits → $$B \times T$$ 个交叉熵取平均 → 反向沿原路给每个参数一份梯度 → AdamW 挪一步。
- 一次前向能同时得到 $$T$$ 个训练信号，靠两件事：**causal mask** 让每个位置的预测只用前文（与推理一致），**teacher forcing** 让目标用真实文本而不等模型自己预测（位置间可并行）。
- 反向要用前向的中间量，所以**激活值**必须保存到反向结束；它与 $$B \times T$$ 成正比，长上下文训练时比参数还大（Llama-3-8B、$$T = 8192$$：线性部分约 41 GiB，朴素实现的 attention 权重表再加 128 GiB，参数 16 GB）。
- **推理侧**：prefill 一次算完 prompt（同训练前向，只取最后位置），之后每步 decode 只算 1 个 token；"第一个字慢、后面快"就是这两个阶段。decode 一步读全部权重只算 1 个 token（GPT-2 small 在 A100 上读 0.12 ms、算 0.0008 ms），所以是访存密集。
- **KV cache**：causal 结构下旧 token 的 K、V 不随新 token 改变，算一次存下来；实测有 / 无 cache 输出完全一致、生成 256 个 token 快 7.9 倍；代价是每层每 token 一份 K、V（Llama-3-8B 128 KiB / token）。
- 训练、prefill、decode 是三种不同的运转形态，走的是同一张结构图、同一份参数。逐个方框看，差别集中在两处：位置 embedding 取第几行，attention 里 K、V 从哪里来、存到哪里去。此外还有 dropout、保存什么、瓶颈在哪的不同。

配套脚本 `token_journey.py`（[ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)）实现了带 KV cache 的极小 GPT，打印本文全部形状、逐位置 loss、梯度、一步更新、有 / 无 cache 的一致性与计时；`token_journey_decode_step.py` 复用同一个模型，打印 prefill 与 decode 第 1 步在 attention 里的形状、权重和抽出的 token；`tools/gen_token_journey_svg.py` 生成本文的六张图。

## 九、自测

1. 一句 $$T = 2048$$ 的训练样本，一次前向为模型提供了多少个"预测下一个 token"的训练信号？靠什么保证这些信号没有偷看答案？

   <details markdown="1"><summary>答案</summary>

   2048 个（每个位置一个；最后一个位置预测第 2049 个 token，所以取 $$T + 1$$ 个 token）。靠 causal mask：位置 $$i$$ 的输出只依赖 token $$0..i$$。见[第二章第 4 节](#4-teacher-forcinglogits--t-个-loss)。
   </details>

2. 随机初始化的 GPT-2（词表 50257）训练开始时 loss 大约是多少？为什么？

   <details markdown="1"><summary>答案</summary>

   约 $$\ln 50257 = 10.8$$。随机模型在每个位置对词表均匀乱猜，正确答案的概率约 $$1/V$$，交叉熵 $$= -\ln(1/V) = \ln V$$。玩具模型 $$V = 16$$ 时是 2.78，见[第二章第 3 节](#3-前向batch--logits)。
   </details>

3. 训练 Llama-3-8B、$$T = 8192$$ 时，为什么显存里"激活值"比 16 GB 的参数还大？推理同样的上下文为什么没有这个问题？

   <details markdown="1"><summary>答案</summary>

   反向传播要用前向的中间量（每层的输入、Q/K/V、attention 权重、FFN 中间量），它们必须保存到反向结束，大小与 $$B \times T$$ 成正比。推理没有反向，中间量用完即弃，只需要留每层的 K、V（KV cache）。见[第三章第 3 节](#3-为反向保存的东西激活值)、[第六章第 3 节](#3-代价显存)。
   </details>

4. KV cache 为什么只存 K 和 V、不存 Q？

   <details markdown="1"><summary>答案</summary>

   Q 只在"做预测的那个位置"用一次：新 token 的 Q 去看所有 K。旧 token 的 Q 在它自己那一步用完就没用了——之后没有人再以它为 query。而旧 token 的 K、V 每一步都被新 token 看，所以要存。见[第六章第 1 节](#1-朴素做法在浪费什么)。
   </details>

5. 一个请求 prompt 500 个 token、生成 500 个 token。无 KV cache 时 decode 阶段总共前向了多少个 token 位置？有 cache 时呢？

   <details markdown="1"><summary>答案</summary>

   无 cache：第 $$k$$ 步算 $$500 + k$$ 个位置，$$\sum_{k=1}^{500}(500 + k) \approx 375{,}000$$ 个。有 cache：每步 1 个，共 500 个（prefill 另算 500 个）。差 750 倍——实测的 7.9 倍小于此，因为每步还要读 cache、且小矩阵乘的效率低；生成越长差距越大。见[第六章第 2 节](#2-实测一致且快-8-倍)。
   </details>

6. decode 每步的输入形状是 $$[B, 1]$$，为什么说它是"访存密集"而 prefill 是"计算密集"？

   <details markdown="1"><summary>答案</summary>

   每步不管算几个 token，全部参数都要从显存读一遍；prefill 一次读参数算 $$T$$ 个 token，平均每个 token 摊到的读取量小、计算多；decode 一次读参数只算 1 个 token，读的时间远大于算的时间：GPT-2 small 在 A100 上 decode 一步读 249 MB 要 0.12 ms，算 249 MFLOPs 只要 0.0008 ms。见[第五章第 1 节](#1-生成是一个循环)、[第七章](#七同一张结构图的三种走法)。
   </details>

7. 训练 Llama-3-8B（32 层、32 个 query 头）、$$B = 1$$、$$T = 8192$$、bf16，朴素实现每层要为反向保存的 attention 权重表多大？$$T$$ 翻倍到 16384 呢？

   <details markdown="1"><summary>答案</summary>

   每层 $$32 \times 8192 \times 8192 \times 2$$ 字节 $$= 4$$ GiB，32 层 128 GiB；$$T$$ 翻倍时表随 $$T^2$$ 变成 4 倍，每层 16 GiB。线性增长的那部分（约 41 GiB）只翻倍。FlashAttention 不保存这张表，反向时重算。见[第三章第 3 节](#3-为反向保存的东西激活值)。
   </details>

8. 一个双向 attention 的 encoder（不加 causal mask）能不能像 GPT 那样用 KV cache 逐 token 处理输入？

   <details markdown="1"><summary>答案</summary>

   不能。没有 mask 时每个旧 token 都会看新来的 token，追加一个 token 后旧 token 这一层的输出全变（玩具例子里 t0 从 $$(0.92, 0.43, 0.57, 0.08)$$ 变成 $$(0.82, 0.38, 0.62, 0.18)$$），下一层的 K、V 随之全变，缓存失效。见[第六章第 1 节](#1-朴素做法在浪费什么)。
   </details>

9. 玩具模型的 prompt 有 3 个 token，prefill 之后做 decode 第 1 步。这一步位置 embedding 取 `wpe` 的第几行？第 0 层 attention 的打分表是什么形状？

   <details markdown="1"><summary>答案</summary>

   取第 3 行：新 token 是整段序列的第 4 个，前面已有 3 个 token 在 cache 里。打分表是 $$[1, 2, 1, 4]$$：1 个请求、2 个头、Q 只有新 token 这 1 行、K 有 cache 里的 3 行加新追加的 1 行。见[第七章](#七同一张结构图的三种走法)、[第六章第 1 节](#1-朴素做法在浪费什么)。
   </details>

## 下一篇

到这里，两篇的图都画完了：[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)画的是静态结构（每个方框是什么、形状怎么变），这一篇画的是动态线（训练的「teacher forcing → T 个 loss → 反向 → 更新」，推理的「prefill → decode → KV cache」）。[《手搓 GPT（上）：nanoGPT model.py 逐行解析》](/nanogpt-model-py-line-by-line.html)把它们变成代码：330 行、6 个类，每一行对应到这两篇的哪个方框、哪一步。

[^q0]: **训练**：目标是输入右移一位，causal mask 保证位置 $$i$$ 只用前文，teacher forcing 用真实 token 当目标，于是 $$T$$ 个位置互不依赖、一次前向同时得到 $$T$$ 个交叉熵；反向沿原路给每个参数梯度，为此要保存与 $$B \times T$$ 成正比的激活值。**推理**：causal 结构下旧 token 的 K、V 不随新 token 改变，prefill 算一次存进 KV cache，decode 每步只算新 token 的 Q、K、V 并追加——省的是每步重算整段的计算（实测 7.9 倍），花的是每层每 token 一份 K、V 的显存（Llama-3-8B 128 KiB / token）。详见[第二](#二训练侧从语料到一次前向)、[三](#三loss-与反向)、[六章](#六kv-cache为什么旧-token-不用重算)。
