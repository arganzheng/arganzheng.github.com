---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（04）：手搓 GPT（上）——nanoGPT model.py 逐行解析"
subtitle: "Building GPT by Hand, Part 1: Every Line of nanoGPT's model.py"
tags: [Transformer, LLM, AI, AI-Infra, PyTorch]
catalog: true
date: 2026-03-29
updated: 2026-12-30
---

> **本篇在系列中的位置。** 《Transformer 原理与实现》系列里，[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)的结构图，与[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)、[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)的训练线和推理线，在这里落成 nanoGPT `model.py` 的 330 行；[《手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型》](/nanogpt-train-py-and-training-a-model-that-writes.html)写训练循环并真正训一个模型。完整地图见[总纲](/transformer-and-llm-structure-implementation-and-evolution.html)。

《Transformer 长什么样》把 GPT-2 拆成六种部件，用一个每个 token 只有 4 个数的玩具模型把 The cat sat 从编号算到了概率。这一篇读它的代码：Andrej Karpathy 的 [nanoGPT](https://github.com/karpathy/nanoGPT)。它的 `model.py` 只有一个文件、330 行、6 个类，完整定义了 GPT-2，能加载 OpenAI 的原版权重，并给出和 HuggingFace 一样的输出。

> [!NOTE] nanoGPT 已经不再更新，为什么还读它
> 作者 2025 年 11 月在 [README](https://github.com/karpathy/nanoGPT) 里写明，它已经很旧，由新项目 [nanochat](https://github.com/karpathy/nanochat) 接替。本文仍然读它，理由有三条：
>
> - **结构就是《Transformer 长什么样》里的 GPT-2**，每个类都能对回那张图。nanochat 换掉了其中一多半部件。
> - **能装入 OpenAI 的原版权重**，写得对不对，和 HuggingFace 的输出一比就知道。
> - **一个文件、330 行**，可以从头读到尾。
>
> nanochat 改了哪些部件，见[《手搓 GPT（下）》的「nanochat 改了什么」一节](/nanogpt-train-py-and-training-a-model-that-writes.html#2-nanogpt-的后继者-nanochat-改了什么)。

本文先用这个文件建一个小模型，跑一次前向，看清它能做什么；再逐段读代码。每段代码解释三件事：

1. 它对应结构图的哪个部分（《Transformer 长什么样》）；
2. 它在训练 / 推理的哪一步执行（《一个 token 的旅程》上、下两篇）；
3. 为什么这么写：为什么 Q、K、V 合成一个矩阵、为什么 mask 叫 `bias`、为什么 `c_proj` 的初始化要除 $$\sqrt{2L}$$、为什么推理时只算最后一个位置的 lm_head。

正文里指向代码的链接会高亮对应的行。读完之后你应该能不看原文默写出这个文件的骨架，并且能在《手搓 GPT（下）》里用它训出一个会续写莎士比亚的模型。

本篇要回答的核心问题是：

> **一个能加载 GPT-2 权重、能训练、能生成的 Transformer，最少需要写哪些东西？nanoGPT 的每一行分别在实现结构图里的哪个方框、训练与推理的哪一步？[^q0]**

## 一、总览：330 行的地图

### 1. 手搓一个 GPT 分两篇：先定义模型，再训练它

从零做出一个会续写的 GPT，要写两样东西：一个**模型**，给它编号，它算出下一个 token 的分数；一个**训练脚本**，反复拿文本来考它，把参数从随机数改成有用的数。nanoGPT 正好把它们放在两个文件里，本主题也按文件分两篇：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：手搓 GPT 两篇的主线：上篇写出模型并验证它写对了，下篇用训练脚本把它从乱码训到会续写
flowchart TB
    subgraph P1["上篇（本文）：model.py，参数给定时怎样算"]
        direction TB
        A1["<b>一层的结构</b><br/>• LayerNorm、CausalSelfAttention、MLP<br/>• Block 把它们拼成一层"]
        A2["<b>整个模型</b><br/>• 两张 embedding 表 + 多层 Block + lm_head<br/>• forward：算 loss 或下一个 token 的分数<br/>• generate：反复前向，逐个生成"]
        A3["<b>验证写对了</b><br/>• 装入 GPT-2 的权重<br/>• 与 HuggingFace 的输出对拍"]
        A1 -->|"一层有了，堆成模型"| A2
        A2 -->|"结构对不对，用现成权重检验"| A3
    end
    subgraph P2["下篇：train.py，参数怎样改到有用"]
        direction TB
        B1["<b>数据</b><br/>• 文本 → 编号<br/>• 每步随机切一批窗口"]
        B2["<b>训练循环</b><br/>• 前向 → backward → step → zero_grad<br/>• 学习率、梯度累积、裁剪、checkpoint"]
        B3["<b>结果</b><br/>• 从乱码到能写出剧本的格式<br/>• 层数改成 2、8 各训练一次"]
        B1 -->|"有了输入和目标"| B2
        B2 -->|"训练 2000 步"| B3
    end
    A3 -->|"模型写对了，但自己建的模型参数还是随机数"| B1
    A2 -->|"训练调用 forward，续写调用 generate"| B2
    classDef a fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef b fill:#fde7c8,stroke:#c98a00,color:#222
    class A1,A2,A3 a
    class B1,B2,B3 b
```

| 篇 | 读哪个文件 | 回答什么问题 | 读完能做什么 |
|---|---|---|---|
| 上（本文） | `model.py`，330 行 | 一个 GPT 最少要写哪些代码，每一行对应结构图的哪个方框 | 写出模型，装入 GPT-2 的权重，得到和 HuggingFace 一样的前五名 |
| [下](/nanogpt-train-py-and-training-a-model-that-writes.html) | `train.py`，336 行，加上 `prepare.py`、`sample.py` | 从一个文本文件到会续写的模型，中间每一步的代码在哪 | 在笔记本上训练一个 0.80M 参数的模型，让它写莎士比亚风格的台词 |

Table: 手搓 GPT 两篇的分工

### 2. 本篇的主线

本文从小到大读。第二章先把模型跑起来；第三章的超参数决定后面每个张量的尺寸；第四到六章读组成一层的几个类；第七到九章读 `GPT` 类的主线，建模型、前向、生成；第十、十一章是主线之外的几件事，装入现成的权重、配置优化器、估算算力利用率，再回头清点模型里有哪些对象；第十二章把这些名字对到别的模型代码上。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先跑起来，再从超参数、一层、整个模型读到生成，最后是装权重、优化器和名字对照
flowchart TB
    C2["<b>先跑起来（第二章）</b><br/>• 建一个 332 个参数的 GPT<br/>• 一次前向：形状、loss、生成<br/>• 训练 300 步，写出一句话"]
    C3["<b>GPTConfig（第三章）</b><br/>• 七个超参数<br/>• vocab_size 为什么是 50304"]
    subgraph LAYER["组成一层的类（第四至六章）"]
        direction TB
        C4["<b>LayerNorm（第四章）</b><br/>• 可选 bias 的 LayerNorm<br/>• F.layer_norm 里的三行计算"]
        C5["<b>CausalSelfAttention（第五章）</b><br/>• 三个投影合成一个矩阵<br/>• 拆头：view + transpose<br/>• Flash 与手写两条路径<br/>• 形状一路与三处 Dropout"]
        C6["<b>MLP 与 Block（第六章）</b><br/>• MLP：d → 4d → GELU → d<br/>• Block：pre-norm + 两次残差"]
        C4 -- "归一化之后，送进 attention" --> C5
        C5 -- "还差 FFN，再拼成一层" --> C6
    end
    subgraph MODEL["GPT 类的主线（第七至九章）"]
        direction TB
        C7["<b>GPT.__init__（第七章）</b><br/>• 拼结构<br/>• 权重共享<br/>• 两种初始化"]
        C8["<b>forward（第八章）</b><br/>• 训练分支：全部位置算交叉熵<br/>• 推理分支：只算最后一个位置"]
        C9["<b>generate（第九章）</b><br/>• 温度、top-k、采样<br/>• 为什么没有 KV cache"]
        C7 -- "模型建好，跑一次前向" --> C8
        C8 -- "反复前向，逐个生成 token" --> C9
    end
    subgraph EXTRA["装权重与训练要用的方法（第十、十一章）"]
        direction TB
        C10["<b>from_pretrained（第十章）</b><br/>• 装入玩具模型的权重<br/>• 按键名拷 HuggingFace 权重<br/>• 四个矩阵要转置<br/>• 与 HuggingFace 对拍，再生成"]
        C11["<b>configure_optimizers 与 estimate_mfu（第十一章）</b><br/>• 谁做 weight decay<br/>• MFU：用了硬件几成算力<br/>• 五种对象：存在哪、进不进 checkpoint"]
        C10 -- "没有现成的，就自己训" --> C11
    end
    C12["<b>名字对照（第十二章）</b><br/>• 参数名里的缩写<br/>• nanoGPT、HuggingFace GPT-2、Llama<br/>• Llama 改了哪五处"]
    C2 -- "建模型时填的几个数从哪来" --> C3
    C3 -- "尺寸定了，从最小的类读起" --> C4
    C6 -- "一层有了，堆成整个模型" --> C7
    C9 -- "但权重还是随机的" --> C10
    C11 -- "读别的模型代码时对上名字" --> C12
    classDef run fill:#f3e5f5,stroke:#7b1fa2,color:#222
    classDef layer fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef model fill:#fde7c8,stroke:#c98a00,color:#222
    classDef method fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef names fill:#f4f4f4,stroke:#888,color:#222
    class C2,C3 run
    class C4,C5,C6 layer
    class C7,C8,C9 model
    class C10,C11 method
    class C12 names
```

**说明**：

- **先跑起来**：332 个参数的模型，前向、生成、训练都能做，后面读到的每个类都能在它身上打印形状（[第二章](#二先跑起来建一个小模型做一次前向)）。
- **`GPTConfig`**：七个数决定后面所有张量的尺寸（[第三章](#三gptconfig七个超参数)）。
- **组成一层的类**：归一化、attention、FFN，再由 `Block` 拼成一层，合起来 86 行（[第四](#四layernorm为什么自己写)、[五](#五causalselfattention48-行装下一整个-attention-子层)、[六章](#六mlp-与-block)）。
- **`GPT` 类的主线**：`__init__` 搭出结构并给参数填初值，`forward` 算一次，`generate` 反复调用 `forward`（[第七](#七gpt__init__拼结构共享权重两种初始化)、[八](#八forward训练分支与推理分支)、[九章](#九generate温度top-k采样)）。
- **装权重与训练要用的方法**：`from_pretrained` 换上训练好的参数，`configure_optimizers` 为自己训练做准备（[第十](#十from_pretrained把-openai-的权重搬进来)、[十一章](#十一configure_optimizers-与-estimate_mfu)）。
- **名字对照**：同一个部件在 HuggingFace 的 GPT-2 和 Llama 代码里叫什么（[第十二章](#十二名字对照nanogpthuggingface-gpt-2llama)）。

形状里的 $$B$$ 是一批几句话，$$T$$ 是每句几个 token，$$d$$ 是每个 token 的向量长度，$$V$$ 是词表大小：

| 章 | 读什么 | 行数 | 参数的形状 | 输出的形状 | 对应《Transformer 长什么样》 |
|---|---|---:|---|---|---|
| [二](#二先跑起来建一个小模型做一次前向) | 建一个小模型，做一次前向 | | | | [「The cat sat：从编号算到概率」](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-the-cat-sat从编号算到概率) |
| [三](#三gptconfig七个超参数) | `GPTConfig`：七个超参数 | 9 | 没有参数 | | 全篇的 $$V$$、$$d$$、层数、头数 |
| [四](#四layernorm为什么自己写) | `LayerNorm`：每个 token 自己归一化 | 10 | 两个长度为 $$d$$ 的向量 | $$[B, T, d]$$ | [「LayerNorm 做什么」](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-layernorm-做什么) |
| [五](#五causalselfattention48-行装下一整个-attention-子层) | `CausalSelfAttention`：从左边的 token 取信息 | 48 | $$d \times 3d$$ 与 $$d \times d$$ | $$[B, T, d]$$ | [「Attention 子层」](/transformer-architecture-from-a-sentence-to-the-next-token.html#三attention-子层让-token-互相看) |
| [六](#六mlp-与-block) | `MLP`：FFN 子层 | 15 | $$d \times 4d$$ 与 $$4d \times d$$ | $$[B, T, d]$$ | [「FFN 子层」](/transformer-architecture-from-a-sentence-to-the-next-token.html#五ffn-子层让每个-token-自己想一想) |
| ^^ | `Block`：把两个子层拼成一层 | 13 | 上面三个类的参数 | $$[B, T, d]$$ | [「一个 block」](/transformer-architecture-from-a-sentence-to-the-next-token.html#1-一个-block) |
| [七](#七gpt__init__拼结构共享权重两种初始化) | `GPT.__init__`：拼成整个模型 | 29 | token 表 $$V \times d$$<br/>位置表 $$1024 \times d$$<br/>lm_head 与 token 表共用 | | [「token embedding」](/transformer-architecture-from-a-sentence-to-the-next-token.html#二token-embedding把编号变成向量)、[「位置 embedding」](/transformer-architecture-from-a-sentence-to-the-next-token.html#四位置-embedding告诉模型这是第几个-token)、[「lm_head」](/transformer-architecture-from-a-sentence-to-the-next-token.html#七lm_head把向量变成词表上的分数) |
| [八](#八forward训练分支与推理分支) | `GPT.forward`：一次前向 | 24 | | 训练 $$[B, T, V]$$ 与 loss<br/>推理 $$[B, 1, V]$$ | [「每一行分数预测的是哪个 token」](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-每一行分数预测的是哪个-token) |
| [九](#九generate温度top-k采样) | `GPT.generate`：逐个生成 | 26 | | $$[B, T + \text{新 token 数}]$$ | |
| [十](#十from_pretrained把-openai-的权重搬进来) | `GPT.from_pretrained`、`crop_block_size` | 66 | | 装好权重的模型 | [「GPT-2 small 的 1.24 亿参数」](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-gpt-2-small-的-124-亿参数) |
| [十一](#十一configure_optimizers-与-estimate_mfu) | `GPT.configure_optimizers`、`estimate_mfu` | 40 | | 优化器；一个比值 | |
| [十二](#十二名字对照nanogpthuggingface-gpt-2llama) | 名字对照 | | | | [「六种部件」](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-六种部件) |
| [十三](#十三本文小结)、[十四](#十四自测) | 小结与自测 | | | | |

Table: 本文的章节安排：每章读哪段代码，参数和输出是什么形状，对应《Transformer 长什么样》的哪一节

行数从 `class`、`def` 或它们上面的装饰器那一行数起，含注释和空行。`LayerNorm`、`CausalSelfAttention`、`MLP`、`Block` 四个类合起来 86 行，Transformer 一层的结构就这么多。`GPT` 一个类有 213 行，因为它除了拼结构，还带着生成、装权重、配置优化器、估算算力利用率。

## 二、先跑起来：建一个小模型，做一次前向

### 1. 下载 `model.py`，跑四段代码

本文用的是 nanoGPT 提交 `93a43d9a`（2024-12-09）。只需要 `model.py` 这一个文件和 PyTorch，CPU 就够：

```bash title='下载固定版本的 model.py'
pip install torch
COMMIT=93a43d9a5c22450bbf06e78da2cb6eeef084b717
curl -O https://raw.githubusercontent.com/karpathy/nanoGPT/$COMMIT/model.py
```

在同一个目录下新建 `demo.py`。词表沿用《Transformer 长什么样》的 12 个词，The cat sat 的编号是 `[10, 1, 9]`：

```python title='demo.py：建模型，训练时的前向，推理时的前向，生成'
import torch
from model import GPT, GPTConfig

torch.manual_seed(0)
vocab = ["a", "cat", "dog", "fish", "is", "mat",
         "on", "ran", "rug", "sat", "The", "under"]

# !ref demo-build +1
config = GPTConfig(block_size=8, vocab_size=12, n_layer=1, n_head=2, n_embd=4)
model = GPT(config)
for name, p in model.named_parameters():
    print(f"{name:36s}{list(p.shape)}")
print("参数量", sum(p.numel() for p in model.parameters()))

x = torch.tensor([[10, 1, 9]])          # 输入：The cat sat
y = torch.tensor([[1, 9, 6]])           # 目标：cat sat on

# !ref demo-train
logits, loss = model(x, y)
print("训练", list(logits.shape), f"loss = {loss.item():.4f}")

# !ref demo-infer
logits, loss = model(x)
print("推理", list(logits.shape), "loss =", loss)

# !ref demo-gen
out = model.generate(x, max_new_tokens=3)
print(" ".join(vocab[i] for i in out[0]))
```

```text title='demo.py 的输出（PyTorch 2.2.2，CPU，约 2 秒）'
number of parameters: 0.00M
transformer.wte.weight              [12, 4]
transformer.wpe.weight              [8, 4]
transformer.h.0.ln_1.weight         [4]
transformer.h.0.ln_1.bias           [4]
transformer.h.0.attn.c_attn.weight  [12, 4]
transformer.h.0.attn.c_attn.bias    [12]
transformer.h.0.attn.c_proj.weight  [4, 4]
transformer.h.0.attn.c_proj.bias    [4]
transformer.h.0.ln_2.weight         [4]
transformer.h.0.ln_2.bias           [4]
transformer.h.0.mlp.c_fc.weight     [16, 4]
transformer.h.0.mlp.c_fc.bias       [16]
transformer.h.0.mlp.c_proj.weight   [4, 16]
transformer.h.0.mlp.c_proj.bias     [4]
transformer.ln_f.weight             [4]
transformer.ln_f.bias               [4]
参数量 332
训练 [1, 3, 12] loss = 2.4480
推理 [1, 1, 12] loss = None
The cat sat a on The
```

**说明**：

- **[建模型](#demo-build)**：填 5 个数，得到一个完整的 GPT。1 个 block、2 个头、每个 token 4 个数，一共 332 个参数。第一行的 `0.00M` 是 `GPT.__init__` 自己打印的，单位是百万，这个模型太小，显示成 0。
- **[训练时的前向](#demo-train)**：`model(x, y)` 会调用 `GPT.forward`。传了目标 `y`，就返回 3 个位置各自的 12 个分数，形状是 `[1, 3, 12]`，以及一个 loss。权重是随机的，12 个词的概率差不多，loss 应该在 $$\ln 12 = 2.48$$ 附近，实际是 2.45。
- **[推理时的前向](#demo-infer)**：不传目标，只返回最后一个位置的 12 个分数，loss 是 `None`。
- **[生成](#demo-gen)**：接着 The cat sat 往下写 3 个词，得到 a on The。没有训练过，写出来的是随机的词。

### 2. 参数列表里的名字

上面打印的 16 行就是这个模型的全部参数。名字是从外到内的一层层属性，`transformer.h.0.attn.c_attn.weight` 读作「主干 → 第 0 个 block → attention 子层 → `c_attn` 这个线性层 → 它的权重矩阵」。后面读代码会一直遇到这些名字，先认一遍：

| 名字 | 是哪个部件 | 玩具模型里的形状 | 打印出来的形状 |
|---|---|---|---|
| `transformer.wte` | token embedding 表（word token embedding） | $$V \times d$$ = 12 × 4 | `[12, 4]` |
| `transformer.wpe` | 位置 embedding 表（word position embedding） | 8 个位置，8 × 4 | `[8, 4]` |
| `transformer.h.0` | 第 0 个 block，`h` 是全部 block 的列表 | | |
| `ln_1`、`ln_2` | 这个 block 的两个 LayerNorm，分别在 attention 和 FFN 之前 | $$\gamma$$（`weight`）、$$\beta$$（`bias`）各 4 个数 | `[4]` |
| `attn.c_attn` | $$W_Q$$、$$W_K$$、$$W_V$$ 拼成的一个矩阵 | 4 × 12 | `[12, 4]` |
| `attn.c_proj` | $$W_O$$，把各头的结果混合起来 | 4 × 4 | `[4, 4]` |
| `mlp.c_fc` | FFN 的第一个矩阵 $$W_1$$，放大到 4 倍 | 4 × 16 | `[16, 4]` |
| `mlp.c_proj` | FFN 的第二个矩阵 $$W_2$$，压回原来的宽度 | 16 × 4 | `[4, 16]` |
| `transformer.ln_f` | 全部 block 之后的最后一次 LayerNorm | $$\gamma$$、$$\beta$$ 各 4 个数 | `[4]` |

Table: 参数列表里的名字，以及它们是《Transformer 长什么样》里的哪个部件

**说明**：

- **线性层打印出来的形状是反的。** 公式写 $$xW$$，$$W$$ 是「输入维度 × 输出维度」；PyTorch 的 `nn.Linear` 把权重存成 `[输出维度, 输入维度]`。`c_attn` 是 4 → 12 的线性层，打印出来是 `[12, 4]`。第十章装入别人的权重时要处理这件事。
- **列表里没有 `lm_head`。** 它和 `wte` 是同一个张量，只列一次（[第七章](#2-权重共享)）。
- **`c_proj` 有两个**，attention 子层和 FFN 子层各一个，都是子层的最后一个矩阵，结果直接加回残差流。每个缩写的全称在[第十二章](#1-nanogpt-参数名里的缩写)。

### 3. 训练 300 步，让它写出一句话

`demo.py` 再接几行，用同一句话 The cat sat on a mat 训练：

```python title='接在 demo.py 后面：用一句话训练 300 步，再生成'
text = torch.tensor([[10, 1, 9, 6, 0, 5]])      # The cat sat on a mat
x = text[:, :-1]                                # 前 5 个 token
y = text[:, 1:]                                 # 右移一位：每个位置的下一个 token

# !ref demo-opt +1
optimizer = model.configure_optimizers(weight_decay=0.0, learning_rate=0.01,
                                       betas=(0.9, 0.95), device_type="cpu")
for step in range(301):
    logits, loss = model(x, y)
    if step % 100 == 0:
        print(step, f"{loss.item():.4f}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

out = model.generate(torch.tensor([[10]]), max_new_tokens=5, top_k=1)   # 只给 The
print(" ".join(vocab[i] for i in out[0]))
```

```text title='多出来的输出（PyTorch 2.2.2，CPU，几秒）'
num decayed parameter tensors: 6, with 272 parameters
num non-decayed parameter tensors: 10, with 60 parameters
using fused AdamW: False
0 2.4594
100 0.0618
200 0.0021
300 0.0001
The cat sat on a mat
```

loss 从 2.46 降到 0.0001，只给一个 The，它就能把整句话写出来。这个模型只见过一句话，所以是背下来的。`model.py` 能做的事，这里用到了建模型、前向、算 loss、生成和[配置优化器](#demo-opt)，没用到的是装入现成的权重和估算算力利用率。换成 1.1 MB 的莎士比亚和一个完整的训练脚本，就是[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)的内容。

从下一章开始读 `model.py`，看这些结果是怎么算出来的。

## 三、`GPTConfig`：七个超参数

```python title='GPTConfig：七个超参数'
@dataclass
class GPTConfig:
    block_size: int = 1024
    # !ref cfg-vocab
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
```

`@dataclass` 让 Python 按这几行声明自动生成构造函数（[《算法工程师的工具箱（01）：Python 使用层》](/python-in-use-for-algorithm-engineers.html)），所以能写 `GPTConfig(n_layer=1, n_head=2)`，没填的用默认值。它只存数，不含参数。后面每个类的 `__init__` 都接收这个 `config`，从里面取自己要的尺寸：

| 字段 | 含义 | 默认值 | 第二章的玩具模型 |
|---|---|---:|---:|
| `block_size` | 上下文上限，也就是位置表的行数 | 1024 | 8 |
| `vocab_size` | 词表大小 $$V$$ | 50304 | 12 |
| `n_layer` | 有几个 block，即 $$L$$ | 12 | 1 |
| `n_head` | 每个 attention 子层几个头 | 12 | 2 |
| `n_embd` | 每个 token 的向量长度 $$d$$ | 768 | 4 |
| `dropout` | 训练时随机置 0 的比例（[第五章第 6 节](#6-dropout三处默认关闭)） | 0.0 | 0.0 |
| `bias` | 线性层和 LayerNorm 带不带偏置 | True | True |

Table: GPTConfig 的七个超参数

默认值就是 GPT-2 small 的结构，有两处不同：[`vocab_size`](#cfg-vocab) 填的是 50304，GPT-2 真实的词表是 50257；`dropout` 填的是 0.0，GPT-2 训练时用的是 0.1。`block_size` 之所以是上限，是因为位置表有几行，就只认几个位置（[《Transformer 长什么样》的「两种给位置的方法」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-两种给位置的方法)）。

> [!NOTE] 50304 是怎么来的
> 50304 是 50257 向上取到 64 的倍数。GPU 做矩阵乘时按固定大小的小块处理，尺寸是 64 的倍数就能整块整块地算，lm_head 那个 $$768 \times V$$ 的矩阵乘法因此更快。多出来的 47 个编号永远不会出现在数据里，模型会学会给它们几乎为 0 的概率。从零训练时用 50304；`from_pretrained` 加载 GPT-2 权重时强制回 50257（[第十章](#2-from_pretrained)）。

## 四、`LayerNorm`：为什么自己写

```python title='model.py 开头：导入与自定义 LayerNorm'
import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    # !ref ln-init +3
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    # !ref ln-fwd +1
    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)
```

### 1. 一个 PyTorch 模块怎么写

这是文件里最小的类，先用它认一下写法，后面几个类都是同一个样子：

- **`nn.Module`** 是所有层的基类。`__init__` 里建参数和子模块，`forward` 里写怎么算；写 `layer(x)` 就会执行 `layer.forward(x)`。
- **`nn.Parameter`** 是要训练的张量。赋给 `self` 的属性之后，模块会把它登记下来，`named_parameters()` 才列得出它，优化器才更新它（[《nn.Module——登记、遍历与调用》](/pytorch-nn-module-registration-traversal-and-call.html)）。

### 2. 为什么不用 PyTorch 自带的

PyTorch 有现成的 `nn.LayerNorm`。nanoGPT 自己写 10 行，只为了一件事：[`bias` 可以是 `None`](#ln-init)。`GPTConfig.bias=False` 时整个模型（Linear 和 LayerNorm）都不带偏置，参数少一点、快一点，效果不差，Llama 就是这么做的。写这段代码时 `nn.LayerNorm` 还不支持 `bias=False`，PyTorch 2.1 起支持了。

### 3. `F.layer_norm` 算了什么

这个类只保存两组参数 `weight`、`bias`，[`forward`](#ln-fwd) 把输入和参数交给 PyTorch 的函数 `F.layer_norm`，计算在那个函数里完成。它做的就是[《Transformer 长什么样》的「LayerNorm 做什么」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-layernorm-做什么)讲过的四件事：减均值、除标准差、乘 $$\gamma$$、加 $$\beta$$。调用时传了五个参数：

| 参数 | 传入的值 | 含义 |
|---|---|---|
| `input` | `[B, T, d]` 的张量 | 要归一化的数据 |
| `normalized_shape` | `self.weight.shape`，即 `(ndim,)` | 在最后一维的 `ndim` 个数上求均值和方差 |
| `weight` | `self.weight`，初始为全 1 | $$\gamma$$，归一化之后逐元素相乘 |
| `bias` | `self.bias`，初始为全 0，可以是 `None` | $$\beta$$，最后加上；`None` 就不加 |
| `eps` | `1e-5` | $$\epsilon$$，加在方差上防止除零 |

Table: forward 传给 F.layer_norm 的五个参数

归一化是**每个 token 自己**做的：输入 `[B, T, d]`，沿 `d` 那一维算均值和方差，`B × T` 个 token 各算各的。

写成 PyTorch 是三行。用《Transformer 长什么样》手算过的 $$x = (2, 4, 4, 6)$$ 和它对照：

```python title="F.layer_norm 做的计算：手写三行与它对照"
import torch
from torch.nn import functional as F

x = torch.tensor([2., 4., 4., 6.])
weight = torch.ones(4)
bias = torch.zeros(4)

# !ref lnh-mean
mean = x.mean(-1, keepdim=True)
# !ref lnh-var
var = x.var(-1, keepdim=True, unbiased=False)
# !ref lnh-y
y = (x - mean) / torch.sqrt(var + 1e-5) * weight + bias

print(y)
print(F.layer_norm(x, weight.shape, weight, bias, 1e-5))
```

```text title="输出（PyTorch 2.2.2，CPU）：两行相同"
tensor([-1.4142,  0.0000,  0.0000,  1.4142])
tensor([-1.4142,  0.0000,  0.0000,  1.4142])
```

**说明**：

- [`mean`](#lnh-mean)：沿最后一维求均值，这里是 4。
- [`var`](#lnh-var)：沿最后一维求方差，这里是 2。`unbiased=False` 表示除以 $$d$$，不是 $$d - 1$$。
- [`y`](#lnh-y)：减均值、除以标准差、乘 `weight`、加 `bias`，得到 $$(-1.41, 0, 0, 1.41)$$，和 `F.layer_norm` 的结果一致。

## 五、`CausalSelfAttention`：48 行装下一整个 Attention 子层

```python title='CausalSelfAttention 全文'
class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        # !ref attn-cattn
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        # !ref attn-cproj
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        # !ref attn-flashflag
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            # !ref attn-mask +1
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # !ref attn-split
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        # !ref attn-view +2
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            # !ref attn-flash
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            # !ref attn-manual +4
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        # !ref attn-merge
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        # !ref attn-out
        y = self.resid_dropout(self.c_proj(y))
        return y
```

`__init__` 建了两个带参数的线性层：[`c_attn`](#attn-cattn) 算出 Q、K、V，[`c_proj`](#attn-cproj)（proj 是 projection，投影）是[「多头：12 个头各看各的」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#6-多头12-个头各看各的)的 $$W_O$$，把各头的结果混合一次。两个 `Dropout` 没有参数，第 6 节讲。`forward` 就是[「六步手算」](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-六步手算d--4t--3)，下面一段一段看。

### 1. 三个投影合成一个矩阵

[《Transformer 长什么样》的「Q、K、V：三个投影」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-qkv三个投影)里 $$W_Q, W_K, W_V$$ 是三个 $$d \times d$$ 矩阵。这里[只有一个 `c_attn`](#attn-cattn)，形状 $$d \to 3d$$（GPT-2 small：$$768 \to 2304$$）。数学上完全等价：把三个矩阵**横着拼**成一个宽矩阵，$$x$$ 乘一次得到 $$[B, T, 3d]$$，再[沿最后一维切成三段](#attn-split)就是 $$Q, K, V$$。

合并是为了快：GPU 上一次大的矩阵乘，比三次小的少启动两次计算，也少读两遍 $$x$$（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）。

### 2. 拆头：`view` + `transpose`

[三行 `view(...).transpose(1, 2)`](#attn-view) 把每个 token 的 $$d$$ 个数分给 $$nh$$ 个头，每头 $$hs = d / nh$$ 个数：

1. **`view`**：`[B, T, d]` → `[B, T, nh, hs]`，把每行的 $$d$$ 个数按顺序切成 $$nh$$ 段。内存里的数不动，只是换一种读法。
2. **`transpose(1, 2)`**：→ `[B, nh, T, hs]`，把「头」换到 batch 后面。

用六步手算的数字走一遍。$$x$$ 的三行是 The、cat、sat，$$W_Q$$、$$W_K$$、$$W_V$$ 也用那里的值，切成 2 个头：

![c_attn 一次算出 q、k、v，再拆成两个头：[3, 4] 的输入乘 W_Q、W_K、W_V 横着拼成的 [4, 12] 矩阵得到 [3, 12]，沿最后一维切成三个 [3, 4]，每个再按列分成两个头，各是 [3, 2]；sat 一行全程橙色](/img/in-post/nanogpt-model-py-line-by-line-c-attn-split-heads.svg)

跟着橙色的 sat 走一遍：

1. **乘一次矩阵**：(1, 1, 0, 0) 乘那个 4 × 12 的矩阵，等于把矩阵的前两行相加，得到 12 个数。
2. **切成三段**：前 4 个 (1, 1, 0, 0) 是 q，中间 4 个 (1, 1, 1, 1) 是 k，后 4 个 (1, 1, 0, 0) 是 v，和分别乘三个矩阵的结果相同。
3. **拆成两个头**：q 的前两个数 (1, 1) 归头 0，后两个数 (0, 0) 归头 1。「多头」一节两头手算的表里，sat 的 query 就是这两组数。

**为什么要把头换到第 1 维。** 接下来的 `q @ k.transpose(-2, -1)` 是**批量矩阵乘**：最后两维做矩阵乘，前面的维度都是批（[《算法工程师的数学（01）》「五、训练代码里的形状操作」](/vectors-matrices-shapes-and-flops.html)）。于是 `B × nh` 个头就成了 `B × nh` 个独立的 $$[T, hs] \times [hs, T]$$，一次调用全算完。

### 3. 两条路径：Flash 与手写

[`self.flash`](#attn-flashflag) 检查 PyTorch 有没有 `scaled_dot_product_attention`（2.0 起有）。有就走 Flash 路径，没有就走手写路径，两条路径算的是同一件事。

#### 3.1 Flash 路径：一行

[这一行](#attn-flash)里，`is_causal=True` 让它自己加下三角 mask，打分、softmax、加权求和都在这一个函数里完成。在 GPU 上它会用 FlashAttention 一类的实现，把这几步按小块连着算，算完一块就把结果加进输出，**不会造出那张完整的 $$[B, nh, T, T]$$ 分数表**，这一步的显存从 $$O(T^2)$$ 降到 $$O(T)$$。

#### 3.2 手写路径：五行

[这五行](#attn-manual)正是[「六步手算」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-六步手算d--4t--3)的第 ②–⑥ 步：

| 行 | 六步手算的步骤 | 说明 |
|---|---|---|
| `att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))` | ② 打分 ③ 缩放 | $$QK^T / \sqrt{d_h}$$；注意除的是**每头维度** $$hs = 64$$，不是 $$d$$ |
| `att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))` | ④ mask | 下三角外填 $$-\infty$$；`[:T, :T]` 是因为 mask 按最大长度 `block_size` 预先建好，实际序列可能更短 |
| `att = F.softmax(att, dim=-1)` | ⑤ softmax | 沿最后一维（key 那一维）归一化，每行和为 1 |
| `att = self.attn_dropout(att)` | — | 训练时随机丢一些权重，第 6 节讲；`eval()` 下不做 |
| `y = att @ v` | ⑥ 加权求和 | `[B, nh, T, T] × [B, nh, T, hs] → [B, nh, T, hs]` |

Table: 手写 attention 的五行与六步手算的对应

第二行里的 [`self.bias`](#attn-mask) 是那张 mask，不是偏置。`torch.tril(torch.ones(T, T))` 就是六步手算图里那个下三角的 0/1 矩阵，`view(1, 1, T, T)` 加两个维度是为了能广播到 `[B, nh, T, T]`。

> [!NOTE] mask 为什么叫 bias，又为什么用 register_buffer
> - **名字**：为了和 OpenAI / HuggingFace 的权重文件一致，它们把 mask 存成了 `attn.bias`。
> - **`register_buffer`**：buffer 是跟着模型走、但不训练的张量。它随模型 `.to(device)`，也会存进 `state_dict`（模型的「名字 → 张量」字典，存盘和加载都用它），但没有梯度，不进优化器（[《nn.Module——登记、遍历与调用》](/pytorch-nn-module-registration-traversal-and-call.html)）。
> - **PyTorch 2.0 及以后没有它**：只在 `self.flash` 为假时才注册，所以第二章打印的参数和 `state_dict` 里都没有 `attn.bias`。

### 4. 拼回去

[`y.transpose(1, 2).contiguous().view(B, T, C)`](#attn-merge) 是拆头的逆操作：`[B, nh, T, hs]` → `transpose` 回 `[B, T, nh, hs]` → `view` 成 `[B, T, d]`。中间必须 `contiguous()`。用 2 个头、2 个 token、每头 2 维的 8 个数看为什么：

```python title='transpose 之后直接 view 会报错，先 contiguous() 就可以'
import torch

y = torch.arange(8).view(1, 2, 2, 2)      # [B, nh, T, hs]：头 0 是 0–3，头 1 是 4–7
t = y.transpose(1, 2)                     # [B, T, nh, hs]
try:
    t.view(1, 2, 4)
except RuntimeError as e:
    print(e)
print(t.contiguous().view(1, 2, 4))
```

```text title='输出（PyTorch 2.2.2，CPU）'
view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
tensor([[[0, 1, 4, 5],
         [2, 3, 6, 7]]])
```

**说明**：

- **`transpose` 不搬数据**，只改读的顺序，内存里仍是 0 到 7 顺着排。token 0 要的 0、1 和 4、5 中间隔着 token 1 的 2、3。
- **`view` 只能换一组步长去读原来的数据**，转置之后没有哪一组步长能读出要的形状，所以报错。`contiguous()` 按新的顺序真正拷贝一份，之后就能 `view`（[《PyTorch 深度实践》的《Tensor 与内存布局》第六章「view、contiguous 与 reshape」](/pytorch-tensor-and-memory-layout.html#六viewcontiguous-与-reshape什么时候必须拷贝)）。

同样的 8 个数画出来，蓝色是 token 0，橙色是 token 1：

![transpose 之后内存为什么不连续：两个头、两个 token 共 8 个数，transpose 之后读的顺序变了，内存仍是 0 到 7，token 0 要的 0 1 4 5 不相邻；contiguous 拷贝成 0 1 4 5 2 3 6 7，view 才能读成每个 token 一行](/img/in-post/transformer-03-transpose-contiguous.svg)

然后[过 `c_proj`（$$W_O$$）再 dropout](#attn-out)，输出 `[B, T, d]`，和输入同形状，可以加回残差流。

### 5. 形状一路

把 GPT-2 small（`n_embd = 768`、`n_head = 12`、每头 64 维）代进去，`forward` 里每一行之后的形状：

| 代码 | 输出形状 | 这一步做了什么 |
|---|---|---|
| `x` | `[B, T, 768]` | 残差流经过 `ln_1` |
| `self.c_attn(x)` | `[B, T, 2304]` | 一次矩阵乘算出 Q、K、V |
| `.split(768, dim=2)` | 3 个 `[B, T, 768]` | 切成 `q`、`k`、`v` |
| `.view(B, T, 12, 64)` | `[B, T, 12, 64]` | 每个 token 的 768 维读成 12 段 × 64 |
| `.transpose(1, 2)` | `[B, 12, T, 64]` | 头换到第 1 维，成为批的一部分 |
| `q @ k.transpose(-2, -1)` | `[B, 12, T, T]` | 每个头一张分数表 |
| `F.softmax(att, dim=-1)` | `[B, 12, T, T]` | 每行和为 1 |
| `att @ v` | `[B, 12, T, 64]` | 每个头各自加权求和 |
| `y.transpose(1, 2)` | `[B, T, 12, 64]` | 头换回去（此时内存不连续） |
| `.contiguous().view(B, T, C)` | `[B, T, 768]` | 12 个头的结果拼回一行 |
| `self.c_proj(y)` | `[B, T, 768]` | $$W_O$$ 混合各头 |

Table: CausalSelfAttention.forward 每一行之后的形状（GPT-2 small）

形状只在中间一段变成四维：进来是 `[B, T, 768]`，出去还是 `[B, T, 768]`。$$T = 1024$$ 时那张 `[B, 12, T, T]` 的分数表每个序列有 1260 万个数，手写路径要把它真的造出来，Flash 路径不造。

### 6. Dropout：三处，默认关闭

#### 6.1 Dropout 做什么

`__init__` 里 `# regularization` 下面的两行建了两个 `nn.Dropout`。Dropout 是一种正则化手段：训练时把输入里的每个数以概率 $$p$$ 置成 0，没被置 0 的乘以 $$1 / (1 - p)$$；`eval()` 模式下输入原样通过。

```python title="nn.Dropout 在训练模式和 eval 模式下的输出"
import torch
import torch.nn as nn

torch.manual_seed(0)
drop = nn.Dropout(0.5)
x = torch.ones(8)

drop.train()
print(drop(x))

drop.eval()
print(drop(x))
```

```text title="输出（PyTorch 2.2.2，CPU）"
tensor([2., 0., 0., 2., 2., 0., 0., 2.])
tensor([1., 1., 1., 1., 1., 1., 1., 1.])
```

**说明**：

- 训练模式下 8 个数里有 4 个被置 0，剩下的 4 个从 1 变成 2（乘 $$1 / (1 - 0.5)$$），总和仍是 8。放大是为了让输出的平均大小和不做 dropout 时一样，`eval()` 时就不用再调整。
- 每次前向置 0 的位置都重新随机抽。模型不能依赖某几个固定的数，过拟合因此减轻（[《深度学习基础（07）：正则化与泛化——为什么参数比样本多却不过拟合》](/regularization-and-generalization.html)）。
- `eval()` 模式下输出和输入相同，所以推理时 dropout 不起作用。

#### 6.2 `model.py` 里的三处

dropout 一共出现在三处，用的是同一个概率 `config.dropout`：

| 位置 | 代码 | 被随机置 0 的是什么 |
|---|---|---|
| embedding 之后 | `GPT` 里的 `transformer.drop` | token 向量加位置向量得到的 `[B, T, d]` |
| attention 的权重 | 手写路径的 `attn_dropout`<br/>Flash 路径的 `dropout_p` 参数 | softmax 之后的权重表 `[B, nh, T, T]` |
| 子层输出加回残差流之前 | attention 子层的 `resid_dropout`<br/>`MLP` 的 `dropout` | `c_proj` 的输出 `[B, T, d]` |

Table: model.py 里 dropout 出现的三处

#### 6.3 什么时候用

看语料会被反复训练多少遍：

- **预训练不用**。语料很大，每段数据只见到一两遍，不容易过拟合。`GPTConfig.dropout` 默认 0.0，这时三处都原样返回输入。Llama 系列预训练也不用。
- **语料小、反复训练很多遍时用**。`config/train_shakespeare_char.py` 的语料只有约 100 万个字符，用的是 0.2；`train.py` 的注释建议微调时用 0.1 以上。
- GPT-2 原版在这三处用的都是 0.1。

## 六、`MLP` 与 `Block`

一层里还差 FFN 子层，再加一个把两个子层拼起来的类。

### 1. `MLP`：FFN 子层

```python title='MLP 全文'
class MLP(nn.Module):

    # !ref mlp-init +5
    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    # !ref mlp-fwd +5
    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x
```

[三个部件](#mlp-init)就是[《Transformer 长什么样》的「FFN 子层」一章](/transformer-architecture-from-a-sentence-to-the-next-token.html#五ffn-子层让每个-token-自己想一想)的公式，[`forward`](#mlp-fwd) 按顺序过一遍：

| 代码 | 公式里的 | 形状（GPT-2 small） | 做什么 |
|---|---|---|---|
| `self.c_fc(x)` | $$W_1$$ | 768 → 3072 | 拿 token 的向量去对 3072 个 key |
| `self.gelu(x)` | GELU | 不变 | 只留下对上的 |
| `self.c_proj(x)` | $$W_2$$ | 3072 → 768 | 把对应的 value 加起来，作为输出 |

Table: MLP.forward 的三步

- `c_fc` 的 fc 是 fully connected（全连接）。模型训练时学到的知识主要存在这两个矩阵里（[「知识主要存在 FFN 里」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-知识主要存在-ffn-里)）。
- **token 之间不交流**：`nn.Linear` 作用于最后一维，前面的 `[B, T]` 都是批，每个 token 各自过一遍。

### 2. `Block`：两个子层拼成一层

```python title='Block 全文'
class Block(nn.Module):

    # !ref block-init +5
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    # !ref block-fwd +3
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
```

[`__init__`](#block-init) 建好四个部件，[`forward` 两行](#block-fwd)就是[「一个 block」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#1-一个-block)那张数据流图：

- **第一行** `x + attn(ln_1(x))`：先归一化、过 attention，再加回原来的 `x`。
- **第二行** `x + mlp(ln_2(x))`：对 FFN 再做一遍。
- **LayerNorm 在子层之前（pre-norm），残差加的是归一化之前的 `x`**：所以残差流在 block 里不经过任何归一化，梯度有一条直通路（[「pre-norm 与 post-norm」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-pre-norm-与-post-norm)）。

输入和输出都是 `[B, T, d]`，所以下一步可以把任意多个 `Block` 串起来。

## 七、`GPT.__init__`：拼结构、共享权重、两种初始化

```python title='GPT.__init__ 全文：ModuleDict、权重共享、初始化'
class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # !ref gpt-dict +6
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        # !ref gpt-head
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        # !ref gpt-tie
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        # !ref gpt-init
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        # !ref gpt-scaled +2
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    # !ref numparams +10
    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    # !ref initweights +6
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

### 1. 拼结构

`model.py` 的六个类是一层套一层的持有关系：`GPT` 持有两张 embedding 表、一串 `Block` 和输出层，每个 `Block` 持有两个 `LayerNorm`、一个 `CausalSelfAttention`、一个 `MLP`，`GPTConfig` 把超参数传给每个构造函数：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：nanoGPT model.py 六个类的组合关系与 GPT 的方法
flowchart TB
    CFG["<b>GPTConfig（第三章）</b><br/>• block_size<br/>• vocab_size<br/>• n_layer<br/>• n_head<br/>• n_embd<br/>• dropout<br/>• bias"]
    CFG -. "传给每个构造函数" .-> G["<b>GPT（第七章）</b><br/>• forward：训练 / 推理两个分支（第八章）<br/>• generate：自回归采样（第九章）<br/>• from_pretrained：装入 GPT-2 权重（第十章）<br/>• configure_optimizers、estimate_mfu（第十一章）"]
    G --> EMB["<b>transformer.wte / wpe</b><br/>两张 Embedding 表：vocab × d、block_size × d"]
    G --> H["<b>transformer.h</b><br/>ModuleList：n_layer × Block"]
    G --> TAIL["<b>transformer.ln_f → lm_head</b><br/>Linear(d, vocab)，weight 与 wte 共享"]
    H --> B["<b>Block（第六章）</b><br/>pre-norm + 两次残差相加"]
    B --> A1["<b>ln_1 → attn: CausalSelfAttention（第四、五章）</b><br/>• c_attn (d → 3d)<br/>• c_proj (d → d)"]
    B --> A2["<b>ln_2 → mlp: MLP（第四、六章）</b><br/>• c_fc (d → 4d)<br/>• GELU<br/>• c_proj (4d → d)"]
```

[`nn.ModuleDict`](#gpt-dict) 按[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html#1-整个模型长什么样)整体结构图从下到上的顺序装着这些部件：

- **`wte`、`wpe`**：token 表 $$V \times d$$ 与位置表 $$\text{block\_size} \times d$$，两个 `nn.Embedding`。`forward` 开头各查一次，相加后进入第一个 `Block`。
- **`drop`**：两个向量相加之后的 dropout。
- **`h`**：$$n_{\text{layer}}$$ 个 `Block`，结构相同、参数各自一份。装在 `nn.ModuleList` 里而不是普通 list 里，这样 PyTorch 才找得到里面的参数（[《nn.Module——登记、遍历与调用》](/pytorch-nn-module-registration-traversal-and-call.html)）。
- **`ln_f`**：全部 block 之后的最后一次 LayerNorm（f 是 final）。
- **[`lm_head`](#gpt-head)**：$$d \to V$$ 的线性层，不带 bias，把最后的向量变成词表上的分数。它不在 `transformer` 里，因为 `transformer` 是主干，`lm_head` 是接在主干上的 head。

用 `ModuleDict` 而不是直接 `self.wte = ...`，只为了让参数名长成 `transformer.wte.weight`，和 HuggingFace 的一致，`from_pretrained` 才能按名字把权重搬过来。

### 2. 权重共享

[`self.transformer.wte.weight = self.lm_head.weight`](#gpt-tie)：把 embedding 表的 `weight` **指向** lm_head 的 `weight`，之后两者是同一个 `Parameter` 对象，一处更新两处生效。

**为什么可以共享**：查表是「编号 → 向量」，lm_head 是「向量 → 每个编号的分数」，同一张表做两件事（[「与 embedding 表共享权重」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-与-embedding-表共享权重)）。下面是《Transformer 长什么样》那张 12 个词的表：

![两个名字共用一张权重表：内存里只有一张 12 × 4 的表，wte 用编号取出 cat 那一行，lm_head 拿 sat 位置最后的向量和 12 行各做一次点积，on 得 3.25 最高](/img/in-post/transformer-03-tied-weight.svg)

在第二章的玩具模型上检查：

```python title='wte 与 lm_head 是同一个对象'
print(model.transformer.wte.weight is model.lm_head.weight)
print(len(list(model.named_parameters())), len(model.state_dict()))
```

```text title='输出'
True
16 17
```

**说明**：

- `named_parameters()` 对同一个对象只列一次，所以是 16 个，没有 `lm_head.weight`。参数量只数一次，优化器也只更新它一次。
- `state_dict()` 里 `transformer.wte.weight` 与 `lm_head.weight` 两个键都在，所以是 17 个，这两个键指向同一块存储。
- **省多少**：GPT-2 small 省下 $$V \times d = 3860$$ 万参数；不共享的话，参数会比现在多 31%。
- **形状对得上**：`nn.Embedding(V, d).weight` 是 `[V, d]`，`nn.Linear(d, V).weight` 存成 `[输出, 输入]`，也是 `[V, d]`，可以直接赋值，不用转置。

> [!NOTE] Java 经验参照：两个字段引用同一个对象
> 这一行相当于 Java 里把两个字段指向同一个数组对象：没有拷贝，通过任何一个字段写入，另一个字段读到的都是新值。不同之处在于 PyTorch 按名字导出状态，`state_dict` 里会出现两个键，它们指向同一块存储；加载权重时两个键各写一次，写进的是同一份参数。

### 3. 两种初始化

参数在训练之前要先填上随机数。填得多大，分两步定。

#### 3.1 所有权重：标准差 0.02

[`self.apply(self._init_weights)`](#gpt-init) 对每个子模块调一次 [`_init_weights`](#initweights)：所有 `Linear` 与 `Embedding` 的权重从 $$\mathcal{N}(0, 0.02^2)$$ 采样，bias 置 0。0.02 是 GPT-2 用的数（$$1/\sqrt{d}$$ 量级，[《深度学习基础（05）：训练为什么不稳定——初始化、归一化与残差》](/initialization-normalization-and-residual.html)讲初始化的方差怎么定）。

权重小 → lm_head 给每个词的分数都不大 → 各个词的概率差不多 → loss 约等于 $$\ln V$$，第二章的 2.45 就是这么来的。初始化太大，分数会很极端，一开始的 loss 就会高很多。

#### 3.2 写回残差流的权重：再缩小一次

然后[对所有 `c_proj.weight` 再来一次](#gpt-scaled)，标准差改成 $$0.02 / \sqrt{2L}$$。`c_proj` 是每个子层**写回残差流**的那个矩阵（attention 的 $$W_O$$ 与 FFN 的 $$W_2$$），$$L$$ 层有 $$2L$$ 个子层往残差流里加东西：

1. **不缩放时**：独立的随机量相加，方差相加。每份写回的量方差都是 $$\sigma^2$$，$$2L$$ 份加完方差是 $$2L\sigma^2$$，标准差是一份的 $$\sqrt{2L}$$ 倍。层越多，残差流越大。
2. **缩放之后**：每份的标准差除以 $$\sqrt{2L}$$，方差变成 $$\sigma^2 / 2L$$，$$2L$$ 份加起来回到 $$\sigma^2$$，和层数无关。
3. **代入 GPT-2 small**：$$L = 12$$，$$2L = 24$$，`c_proj` 的标准差是 $$0.02 / \sqrt{24} = 0.0041$$。不缩放的话，24 份加完的标准差是一份的 $$\sqrt{24} \approx 4.9$$ 倍。

拿宽度 768、层数不同的三个模型，随机初始化之后不训练，直接量残差流经过每一层之后的标准差：

![初始化缩放前后的残差流大小：c_proj 不缩放时，6、12、24 层的模型走到最后，残差流标准差是 1.05、1.51、2.18；除以根号 2L 之后是 0.30、0.29、0.30](/img/in-post/transformer-03-residual-std.svg)

残差流在两种做法里都会逐层变大，差别在终点：不缩放，层越多终点越高；缩放之后，6、12、24 层都停在 0.3 附近。12 层时两者是 1.51 与 0.29，相差约 5 倍，和上面的 4.9 对得上。这样换个层数，刚开始训练时残差流的大小也不变（[「残差流」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#1-残差流)）。做法来自 GPT-2 论文。

> [!NOTE] GPT-2 small 为什么打印 123.65M，不是 124.44M
> [`get_num_params`](#numparams) 默认扣掉 `wpe` 的参数，所以 `vocab_size = 50257` 的 GPT-2 small 打印 123.65M；加回来是 124.44M，与[「GPT-2 small 的 1.24 亿参数」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-gpt-2-small-的-124-亿参数)的表一致。`wte` 没有扣，因为它兼任 lm_head。

## 八、`forward`：训练分支与推理分支

```python title='GPT.forward 全文：训练分支与推理分支'
    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        # !ref fwd-assert
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        # !ref fwd-pos
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        # !ref fwd-emb +5
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            # !ref fwd-loss +1
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            # !ref fwd-last
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss
```

第二章的 `model(x, y)` 和 `model(x)` 执行的都是这 24 行。参数 `idx` 是一批 token 编号，`targets` 是每个位置的正确答案。它把[《一个 token 的旅程（上）》](/transformer-token-journey-training.html)的训练线和[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)的推理线写在了一起，前半段共用，最后按有没有 `targets` 分开。

### 1. 每一步的形状

| 代码 | 玩具模型输入 The cat sat | GPT-2 small（$$B$$ 句、每句 $$T$$ 个 token） | 这一步做了什么 |
|---|---|---|---|
| `idx` | `[1, 3]` | `[B, T]` | token 编号 |
| `wte(idx)` | `[1, 3, 4]` | `[B, T, 768]` | 按编号查表 |
| `wpe(pos)` | `[3, 4]` | `[T, 768]` | 按位置查表 |
| `drop(tok_emb + pos_emb)` | `[1, 3, 4]` | `[B, T, 768]` | 相加，残差流的起点 |
| 每个 `block(x)` | `[1, 3, 4]` | `[B, T, 768]` | 加上 attention 和 FFN 的输出 |
| `ln_f(x)` | `[1, 3, 4]` | `[B, T, 768]` | 最后一次 LayerNorm |
| 训练：`lm_head(x)` | `[1, 3, 12]` | `[B, T, 50257]` | 每个位置给每个词打分 |
| 训练：`F.cross_entropy(...)` | 一个数 | 一个数 | 全部位置 loss 的平均 |
| 推理：`lm_head(x[:, [-1], :])` | `[1, 1, 12]` | `[B, 1, 50257]` | 只给最后一个位置打分 |

Table: GPT.forward 每一步之后的形状

### 2. 两个分支共用的部分

[这 6 行](#fwd-emb)把编号变成最后的向量：查 token 表、查位置表、相加、过全部 block、最后一次 LayerNorm。

- [`pos = arange(t)`](#fwd-pos) 是 `[0, 1, ..., t-1]`。`wpe(pos)` 是 `[t, d]`，比 `tok_emb` 少一维，相加时**广播**到每句话（[《算法工程师的数学（01）》的「广播」一节](/vectors-matrices-shapes-and-flops.html#3-广播)）。
- [`assert t <= block_size`](#fwd-assert)：位置表只有 `block_size` 行，更长的序列没有位置向量可查。

接下来是 lm_head，两个分支在这里分开。同一个输入 The cat sat，用《Transformer 长什么样》的玩具权重（怎样装进来见[第十章](#1-先装玩具模型的权重)），各算哪几行：

![训练和推理各算哪几行分数：训练时 The、cat、sat 三个位置都算 12 个分数，正确答案 cat、sat、on 的 loss 是 0.58、0.78、0.75，平均 0.70；推理时只算 sat 那一行](/img/in-post/transformer-03-lm-head-rows.svg)

### 3. 训练分支：全部位置算分数，再算 loss

传了 `targets` 就走[这 2 行](#fwd-loss)：对**全部** $$t$$ 个位置算 lm_head 得 `[b, t, V]`，拍平成 `[b·t, V]`，与 `[b·t]` 的目标算交叉熵，得到所有位置 loss 的平均（[《一个 token 的旅程（上）》的「交叉熵」一节](/transformer-token-journey-training.html#1-交叉熵)）。

> [!NOTE] 两个写代码时会碰到的细节
> - `ignore_index=-1`：目标里标成 $$-1$$ 的位置不算 loss。补齐长短不一的句子时用得上，nanoGPT 自己没用到。
> - `targets.view(-1)` 要求张量在内存里连续（[第五章第 4 节](#4-拼回去)）。传 `idx[:, 1:]` 这样的切片，一批有两句以上时会报同一个错，加 `.contiguous()` 就行。`train.py` 的 `get_batch` 用 `torch.stack` 造出的 `y` 本来就是连续的。

### 4. 推理分支：只算最后一个位置

没传 `targets` 就走[这 1 行](#fwd-last)：只对**最后一个位置** `x[:, [-1], :]` 算 lm_head。

- **为什么够用**：生成下一个 token，只需要最后一个位置的分布（[《一个 token 的旅程（下）》](/transformer-token-journey-inference.html)）。
- **省了多少**：lm_head 是 $$768 \times 50257$$ 的大矩阵，对 1024 个位置全算一遍要 $$2 \times 1024 \times 768 \times 50257 \approx 79$$ GFLOPs，只算一个位置省掉 99.9%。
- **为什么写 `[-1]` 而不是 `-1`**：保留时间维，得到 `[b, 1, d]` 而不是 `[b, d]`，两个分支返回的都是三维。

## 九、`generate`：温度、top-k、采样

```python title='GPT.generate 全文：温度、top-k、采样'
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            # !ref gen-crop
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            # !ref gen-fwd
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            # !ref gen-temp
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            # !ref gen-topk +2
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            # !ref gen-sample
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            # !ref gen-cat
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
```

### 1. 循环里的六步

一次前向只给出下一个 token 的分数，要写出一段话就得反复做：前向、选一个、接到末尾、再前向（[《一个 token 的旅程（下）》的「生成是一个循环」一章](/transformer-token-journey-inference.html#二生成是一个循环)）。循环体里是 9 行有效代码，分六步：

| 步骤 | 做什么 |
|---|---|
| ① [裁窗口](#gen-crop) | 序列超过 `block_size` 就只保留最后 `block_size` 个，位置表只有那么多行 |
| ② [前向](#gen-fwd) | 整个窗口过一遍模型 |
| ③ [除以温度](#gen-temp) | 取最后一个位置的分数，除以 `temperature` |
| ④ [top-k](#gen-topk) | 比第 $$k$$ 大还小的分数改成 $$-\infty$$，这些词不会被抽到 |
| ⑤ [抽样](#gen-sample) | softmax 变成概率，`multinomial` 按概率抽一个（[《算法工程师的数学（04）：概率入门》](/probability-basics-language-model-as-conditional-distribution.html)的类别分布采样） |
| ⑥ [接上](#gen-cat) | 接到序列末尾，下一轮继续 |

Table: generate 循环体的六步

{% include anim.html name="nanogpt-model-py-line-by-line-generate-loop-steps" title="generate 自回归循环的逐步演示（缩小为 block_size = 4、prompt 3 个 token、生成 3 个）：裁窗口、整段重算、只取最后位置采样、接到末尾" %}

`@torch.no_grad()` 让整个循环不建计算图，因为推理没有反向。

**没有 KV cache**：第 ② 步每一轮都重新前向整段序列，用的是[《一个 token 的旅程（下）》的「朴素做法在浪费什么」一节](/transformer-token-journey-inference.html#1-朴素做法在浪费什么)说的朴素做法。换来的是代码简单；代价是生成 $$n$$ 个 token 要前向的位置总数随 $$n^2$$ 增长；序列长到 `block_size` 之后窗口不再变长，每个新 token 固定重算 `block_size` 个位置。

### 2. 温度与 top-k 手算

第 ③～⑤ 步是同一行分数上的几次改写。取 5 个词，`temperature = 0.5`、`top_k = 2`，左边是代码，右边是这一行执行之后的数：

![温度与 top-k 手算：分数 (2, 1, 0.5, 0, −1) 除以 0.5 得 (4, 2, 1, 0, −2)，第 2 大是 2，更小的三个改成负无穷，softmax 得 (0.88, 0.12, 0, 0, 0)，按概率抽一个](/img/in-post/transformer-03-generate-temperature-topk.svg)

`torch.topk` 返回前 2 大的值 (4, 2)，代码里的 `v[:, [-1]]` 是其中最小的那个，也就是门槛 2。换几组设置，用的还是这 5 个分数：

| 设置 | 5 个词的概率 | 最可能的词的概率 |
|---|---|---:|
| $$\tau = 1$$ | (0.56, 0.21, 0.13, 0.08, 0.03) | 0.56 |
| $$\tau = 0.5$$ | (0.83, 0.11, 0.04, 0.02, 0.00) | 0.83 |
| $$\tau = 2$$ | (0.37, 0.23, 0.18, 0.14, 0.08) | 0.37 |
| $$\tau = 1$$，top-k = 2 | (0.73, 0.27, 0, 0, 0) | 0.73 |
| $$\tau = 0.5$$，top-k = 2（上图） | (0.88, 0.12, 0, 0, 0) | 0.88 |

Table: 温度与 top-k 对同一组 logits 的影响

**说明**：

- **温度 $$\tau$$**：小于 1，分数之间的差距放大，概率向最大的那个集中，写出来更保守；大于 1，差距缩小，更随机；趋近 0 就是贪心，总选分数最高的（[《算法工程师的数学（05）：从最大似然到交叉熵》](/from-maximum-likelihood-to-cross-entropy.html)画过温度对分布的影响）。
- **top-k = 2**：避免抽到排名靠后、概率很低的词。第 3～5 个词的概率变成 0，softmax 只在剩下两个之间分配：$$e^2 / (e^2 + e^1) = 0.73$$。

## 十、`from_pretrained`：把 OpenAI 的权重搬进来

第二章的模型只会背一句话。要让它写出通顺的文字，要么自己训练，要么装入别人训好的权重。装权重就是按名字把一个个张量拷进模型，先用玩具模型看清楚这件事，再读 `from_pretrained`。

### 1. 先装玩具模型的权重

[《Transformer 长什么样》的「The cat sat：从编号算到概率」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-the-cat-sat从编号算到概率)手写了一个玩具 GPT，算出 The cat sat 后面最可能是 on，概率 0.47。把那里的矩阵装进 nanoGPT，如果结构一致，应该得到同样的数：

```python title='把《Transformer 长什么样》的玩具权重装进 nanoGPT'
import torch
import torch.nn.functional as F
from model import GPT, GPTConfig

M = lambda *rows: torch.tensor(rows, dtype=torch.float)
vocab = ["a", "cat", "dog", "fish", "is", "mat",
         "on", "ran", "rug", "sat", "The", "under"]
wte = M([1,0,1,0], [0,1,0,2], [0,1,0,1], [0,1,1,1], [0,0,1,1], [2,0,1,1],
        [2,0,1,2], [1,1,0,1], [1,0,1,1], [1,1,0,0], [1,0,2,0], [1,0,0,1])
wpe = M([1,0,0,0], [0,1,0,0], [1,1,0,0], [0,0,1,0])
W_Q = M([1,0,0,0], [0,1,0,0], [1,0,1,0], [0,1,0,1])
W_K = M([1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1])
W_V = torch.eye(4)
W_O = M([1,0,0,1], [0,1,0,0], [0,0,1,0], [0,0,0,1])
W_1 = M([1,-1,1,-1,1,-1,1,0], [-1,1,1,-1,-1,1,0,0],
        [1,-1,-1,1,-1,1,0,0], [-1,1,-1,1,1,-1,0,1])
W_2 = M([-1,1,-1,1], [1,1,0,-1], [0,-1,0,1], [0,0,0,1],
        [0,1,0,0], [0,-1,0,0], [0,0,1,0], [-1,0,0,0])

model = GPT(GPTConfig(block_size=4, vocab_size=12, n_layer=1, n_head=1, n_embd=4))
sd = model.state_dict()
with torch.no_grad():
    for k in sd:
        if k.endswith(".bias"):
            sd[k].zero_()                                   # 手算时没有偏置，全部置 0
    sd["transformer.wte.weight"].copy_(wte)                 # lm_head 共用这张表，不用再拷
    sd["transformer.wpe.weight"].copy_(wpe)
    # !ref toy-ln +1
    sd["transformer.h.0.ln_1.weight"].fill_(0.5)            # 第一次 LayerNorm：γ = β = 0.5
    sd["transformer.h.0.ln_1.bias"].fill_(0.5)
    # !ref toy-cattn +1
    c_attn = torch.cat([W_Q, W_K, W_V], dim=1)              # 三个 [4, 4] 横着拼成 [4, 12]
    sd["transformer.h.0.attn.c_attn.weight"].copy_(c_attn.t())
    sd["transformer.h.0.attn.c_proj.weight"].copy_(W_O.t())
    # !ref toy-ffn +1
    sd["transformer.h.0.mlp.c_fc.weight"].copy_(F.pad(W_1, (0, 8)).t())
    sd["transformer.h.0.mlp.c_proj.weight"].copy_(F.pad(W_2, (0, 0, 0, 8)).t())

logits, _ = model(torch.tensor([[10, 1, 9]]))               # The cat sat
p = F.softmax(logits[0, -1], dim=-1)
print(", ".join(f"{vocab[i]} {p[i]:.2f}" for i in p.topk(3).indices))
```

```text title='输出（PyTorch 2.2.2，CPU）：和手写的玩具 GPT 相同'
number of parameters: 0.00M
on 0.47, mat 0.15, under 0.12
```

**说明**：

- **`state_dict()` 是「名字 → 张量」的字典**，里面的张量与模型的参数共用存储。往 `sd[k]` 里原地写（`copy_`、`fill_`），改的就是 `model` 本身。
- **[Q、K、V 三个矩阵先拼再转置](#toy-cattn)**：横着拼成 `[4, 12]`，再 `.t()` 成 `[12, 4]`，因为 `nn.Linear` 存的是 `[输出, 输入]`。四个线性层都要转置；embedding 表和 [LayerNorm](#toy-ln) 不用。
- **[FFN 补了 8 个全 0 的单元](#toy-ffn)**：玩具模型的中间层是 8 维，nanoGPT 固定放大 4 倍，是 16 维。全 0 的单元不影响输出。

### 2. `from_pretrained`

```python title='crop_block_size 与 from_pretrained 全文'
    # !ref crop +9
    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        # !ref fp-table +5
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        # !ref fp-force +2
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        # !ref fp-strip
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        # !ref fp-transposed
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        # !ref fp-copy +10
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model
```

`from_pretrained` 对 GPT-2 做的是同一件事，只是张量来自 HuggingFace 的 `GPT2LMHeadModel`：

1. [四个尺寸的表](#fp-table)：GPT-2 small / medium / large / xl 只差三个数，层数、头数、宽度（见下面的表）。`vocab_size`、`block_size`、`bias` 被[强制](#fp-force)成 GPT-2 的值，词表是 50257，不是训练用的 50304。
2. [剔掉 `attn.bias`](#fp-strip)：HuggingFace 模型的 `state_dict` 里可能有那个 mask buffer（还有一个 `attn.masked_bias`），nanoGPT 这边走手写路径时也有。它不是权重，比对键的个数前两边都先删掉。走 Flash 路径时 nanoGPT 的 `state_dict` 里本来就没有这个键，这一行什么也不删。
3. [四个要转置的矩阵](#fp-transposed)：GPT-2 原版的线性层叫 `Conv1D`，权重存成 `[输入, 输出]`；PyTorch 的 `Linear` 是 `[输出, 输入]`。所以 `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj` 四个矩阵要 `.t()` 后再拷，LayerNorm、embedding 不用。和玩具模型里转置的是同样四个。
4. [逐键拷贝](#fp-copy)：先 `assert` 形状对得上，再 `copy_` 进当前模型的参数（`with torch.no_grad()` 避免被 Autograd 记录）。

| 模型 | 层数 | 头数 | 宽度 $$d$$ | 参数量 |
|---|---:|---:|---:|---:|
| `gpt2`（small） | 12 | 12 | 768 | 124.4M |
| `gpt2-medium` | 24 | 16 | 1024 | 354.8M |
| `gpt2-large` | 36 | 20 | 1280 | 774.0M |
| `gpt2-xl` | 48 | 25 | 1600 | 1557.6M |

Table: GPT-2 的四个尺寸（参数量含位置表）

> [!NOTE] Java 经验参照：state_dict 是名字到数组的有序 Map
> `state_dict` 可以当成一个 `LinkedHashMap<String, float[]>`：键是属性路径，值是数组的引用而不是副本。`from_pretrained` 做的事就是遍历 HF 那个 Map 的键，在自己的 Map 里按同名键取出数组，再把数值逐个写进去；`sd[k].copy_(...)` 对应 `System.arraycopy`，而不是 `map.put` 换掉引用，后者不会改到模型。

### 3. 和 HuggingFace 对拍

装进真实的权重，就能**验证前面所有代码是对的**：结构与 GPT-2 有任何出入，输出就会对不上。给两边输入同一句话 The cat sat on the mat because it was，比较最后一个位置的 logits：

| 比较项 | nanoGPT 原样 | FFN 的激活函数换成 `nn.GELU(approximate="tanh")` |
|---|---|---|
| logits 的最大差 | $$1.4 \times 10^{-2}$$ | $$6.1 \times 10^{-5}$$ |
| 最大差 ÷ logits 的最大绝对值（155） | $$9 \times 10^{-5}$$ | $$4 \times 10^{-7}$$ |
| 分数最高的 token | 相同 | 相同 |

Table: nanoGPT 与 HuggingFace GPT-2 的 logits 对拍

**说明**：

- nanoGPT 给出的前五名是 `so`、`too`、`a`、`hungry`、`the`。
- **两边原来差的主要是 GELU 的算法。** GPT-2 训练时用的是 GELU 的 tanh 近似公式，HuggingFace 照着实现（配置里的 `gelu_new`）；nanoGPT 写的 `nn.GELU()` 是精确公式。换成同一个公式，差就缩小到原来的约 1/200。
- **剩下的 $$4 \times 10^{-7}$$ 是浮点误差**：fp32 只有约 7 位有效数字，两边做加法和乘法的先后次序不完全相同。
- 两个公式差得很小，不影响排第一的 token，所以直接用 nanoGPT 加载 GPT-2 权重没有问题。要逐位对照结果时，才需要换。

### 4. 用 GPT-2 的权重生成一段文字

第九章的 `generate` 换上真实的权重，就能写出通顺的英文。同一个 prompt 用三种设置各生成 12 个 token：

```python title='真实 GPT-2 权重，三种温度 / top-k（需要 transformers，首次运行会下载约 500 MB 权重）'
import torch
from transformers import GPT2TokenizerFast
from model import GPT

tok = GPT2TokenizerFast.from_pretrained("gpt2")
gpt2 = GPT.from_pretrained("gpt2").eval()
prompt = tok("The meaning of life is", return_tensors="pt")["input_ids"]

torch.manual_seed(1)
for kw in [dict(temperature=1e-4),
           dict(temperature=1.0, top_k=50),
           dict(temperature=1.5, top_k=50)]:
    out = gpt2.generate(prompt, max_new_tokens=12, **kw)
    print(repr(tok.decode(out[0])))
```

```text title='真实 GPT-2 权重下的生成结果，依次是温度 1e-4、温度 1.0 + top-k 50、温度 1.5 + top-k 50'
'The meaning of life is not the same as the meaning of death.\n\nThe'
'The meaning of life is as much in the beginning as it is in the end,'
'The meaning of life is far different of late times: A person who is going through'
```

温度 $$10^{-4}$$ 基本就是贪心。温度越高，选到的词越出人意料，和[第九章第 2 节](#2-温度与-top-k-手算)手算的规律一致。

### 5. `crop_block_size`：把位置表切短

GPT-2 的上下文是 1024。想用更短的上下文微调，就调用 [`crop_block_size`](#crop)，把 `wpe` 表切到前 `block_size` 行，有 mask 的话也切小。位置表就是一张普通的表，后面的行不要，前面的行照用。

## 十一、`configure_optimizers` 与 `estimate_mfu`

```python title='configure_optimizers 与 estimate_mfu 全文'
    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        # !ref opt-groups +5
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        # !ref opt-fused +3
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        # !ref mfu-flops +2
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        # !ref mfu-ratio +3
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu
```

### 1. 谁做 weight decay

weight decay（权重衰减）是每次更新时把参数往 0 拉一点，让权重别长得太大（[《算法工程师的工具箱（03）：PyTorch 使用层（上）》](/pytorch-in-use-five-objects-and-a-training-loop.html)）。nanoGPT 不是对所有参数一视同仁，而是[按维度分两组](#opt-groups)：

| 组 | 有哪些参数 | 玩具模型里 | 为什么 |
|---|---|---:|---|
| 二维，做 decay | `wte`、`wpe`、`c_attn`、`c_fc`、两个 `c_proj` | 6 个张量，272 个数 | 矩阵里的数越大，输出越大，压小是正则化 |
| 一维，不做 | 所有 `bias`<br/>LayerNorm 的 $$\gamma$$、$$\beta$$ | 10 个张量，60 个数 | $$\gamma$$ 压向 0 会破坏归一化之后的尺度，偏置压小没有意义 |

Table: configure_optimizers 按维度分的两组参数

第二章训练时打印的 `6, with 272 parameters` 和 `10, with 60 parameters` 就是这两组，加起来正好 332。

> [!NOTE] 代码里的 fused 是什么
> [这几行](#opt-fused)检查能不能用 fused AdamW。PyTorch 2.0 起的 `AdamW(fused=True)` 把几十个参数张量的更新合成一次 GPU 计算，省掉逐个张量启动的开销（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）。这里只在 CUDA 上启用；用不用它，更新的结果是一样的。

### 2. MFU：用了硬件几成算力

MFU（model FLOPs utilization，模型算力利用率）= 实际达到的 FLOP/s ÷ 硬件峰值，FLOP 是一次浮点加法或乘法。先算每个 token 要多少次计算，再和一次迭代的耗时对比。

#### 2.1 每个 token 要算多少

[每 token 的 FLOPs](#mfu-flops) 是 $$6N + 12 L H Q T$$，$$N$$ 是参数量，$$L$$ 是层数，$$H$$ 是头数，$$Q$$ 是每头的维度，$$T$$ 是上下文长度：

- $$6N$$：每个参数在前向做一次乘加（$$2N$$，[《算法工程师的数学（01）：向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html)的「一个 token 过整个模型 ≈ $$2N$$」），反向约两倍（$$4N$$），合计 $$6N$$；
- $$12 L H Q T$$：attention 里 $$QK^T$$ 与 $$PV$$ 两个矩阵乘**与参数无关**、与上下文长度 $$T$$ 成正比（同一篇「六、一层 Transformer 有哪些矩阵」表末那一行）：每层每头前向 $$2 \times 2 \times Q \times T$$ FLOPs，乘 3（含反向）、乘 $$L H$$。

代入 GPT-2 small 算一遍（`get_num_params()` 给的 $$N = 123.65$$M，$$L = H = 12$$、$$Q = 64$$、$$T = 1024$$）：

| 项 | 算式 | 每 token FLOPs |
|---|---|---:|
| 与参数有关 | $$6N = 6 \times 123.65\text{M}$$ | 742M |
| attention 打分与加权 | $$12 \times 12 \times 12 \times 64 \times 1024$$ | 113M |
| 合计 | | 855M |

Table: GPT-2 small 每个 token 一次前向加反向的 FLOPs

#### 2.2 和 A100 的峰值比

乘上每次迭代处理的 token 数，除以一次迭代的时间，再[除以 A100 的 312 TFLOP/s](#mfu-ratio)，就是 MFU。`train.py` 的默认配置每次迭代处理 491,520 个 token：

1. 一次迭代的计算量是 $$855\text{M} \times 491{,}520 \approx 4.2 \times 10^{14}$$ FLOPs。
2. 全放在一张 A100 上、跑满 312 TFLOP/s，要 1.35 秒。
3. 假如实测一次迭代 3.4 秒，MFU 就是 $$1.35 / 3.4 \approx 40\%$$。

其余的时间花在读写显存、启动计算、等数据这些事上，这些时间里算力单元是闲着的，所以 MFU 到不了 100%。[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)的训练日志里每行都会打印它。

### 3. 回头清点：模型里的五种对象

`model.py` 的代码到这里读完了。前面陆续出现过五种对象：参数、共享的权重、causal mask、超参数、一次前向的中间结果。它们都挂在同一个 `GPT` 实例上或由它产生，去向却不同。下图用第二章的玩具模型（$$d = 4$$、$$V = 12$$、`block_size = 8`）各举一个例子：

![五种对象在内存里的样子和去向。参数：c_attn.weight 是 12 × 4 的数组，c_attn.bias 是 12 个数，两个都进 state_dict 和优化器，前者做 weight decay，后者不做。共享权重：transformer.wte.weight 和 lm_head.weight 两个名字指向同一块 12 × 4 的数组，state_dict 里有两个键，优化器里只有一份。causal mask：attn.bias 是 8 × 8 的下三角，只在 PyTorch 2.0 之前创建，进 state_dict、不进优化器。self.config 是七个数，前向的中间结果是 x、logits、loss，两者都不进](/img/in-post/nanogpt-model-py-line-by-line-five-objects.svg)

**说明**：

- **`state_dict` 装的是「离开它模型就没法恢复」的张量**：参数和登记过的 buffer。`self.config` 是普通的 Python 属性，不在里面，所以存 checkpoint 时要另外存一份。
- **优化器只管有梯度、要更新的张量**，所以 mask 不在里面。
- **共享的权重只更新一次**：`named_parameters()` 遇到同一个对象只报一次，两个名字在优化器里是同一份。

每一种什么时候创建、什么时候消失：

| 对象 | 什么时候创建 | 保存在哪里 | 进 `state_dict` 吗 | 进优化器吗 |
|---|---|---|---|---|
| 参数（`nn.Parameter`）：各 `Linear` / `Embedding` 的 `weight`、`bias`，`LayerNorm` 的 `weight`、`bias` | 构造模型时，各子模块的 `__init__` 里；随后被 `_init_weights` 重新填值 | 所属模块的参数登记表；设备随 `model.to(device)` | 进，键是属性路径，如 `lm_head.weight` | 进；`configure_optimizers` 按维度分成做 / 不做 weight decay 两组 |
| 共享权重：`transformer.wte.weight` 与 `lm_head.weight` | `GPT.__init__` 里一句赋值之后，两个属性指向同一个 `Parameter` | 一块存储，在两个模块的登记表里各登记一次 | 两个键都在，指向同一块存储 | 只进一次：`named_parameters()` 对同一个对象去重，只留 `wte` 那个名字 |
| causal mask（名叫 `bias` 的 buffer） | 仅当 PyTorch 没有 `scaled_dot_product_attention`（2.0 之前）时，由 `CausalSelfAttention.__init__` 调 `register_buffer` 创建；走 Flash 路径时不存在，mask 由 `is_causal=True` 在 kernel 内部处理 | 每个 `attn` 模块的 buffer 登记表；设备随 `model.to(device)` | 进，键以 `.attn.bias` 结尾；`from_pretrained` 比对键名前先剔掉 | 不进，没有梯度 |
| 超参数 `self.config` | 调用方构造 `GPTConfig`，`GPT.__init__` 存下引用 | `GPT` 实例上的普通 Python 属性 | 不进；保存 checkpoint 时要另存一份 | 不进 |
| 一次前向的中间结果：`tok_emb`、各层的 `x`、`logits`、`loss` | 每次调用 `forward` 时 | `forward` 的局部变量；训练时还被计算图引用到 `backward()` 结束，`generate` 在 `no_grad` 下每步用完即丢 | 不进 | 不进 |

Table: model.py 里五种运行时对象的创建时机、存放位置与去向

## 十二、名字对照：nanoGPT、HuggingFace GPT-2、Llama

### 1. nanoGPT 参数名里的缩写

前面各章遇到的名字，都沿用 GPT-2 原始代码的命名。这里把每一段的全称列在一起，方便查：

| 名字 | 全称 | 指什么 |
|---|---|---|
| `transformer` | | nanoGPT 里装着 embedding 表、12 个 block 和 `ln_f` 的容器 |
| `wte` | word token embedding | token embedding 表 |
| `wpe` | word position embedding | 位置 embedding 表 |
| `h`、`h.{i}` | hidden layers | 12 个 block 组成的列表，`h.{i}` 是第 `i` 个 block |
| `attn` | attention | block 里的 attention 子层 |
| `mlp` | multi-layer perceptron，多层感知机 | block 里的 FFN 子层 |
| `ln_1`、`ln_2`、`ln_f` | layer norm 1、2、final | attention 子层之前、FFN 子层之前、12 个 block 之后的 LayerNorm |
| `c_attn` | attn 是 attention；`c_` 见表下提示 | $$W_Q, W_K, W_V$$ 拼成的一个 768 × 2304 的线性层 |
| `c_fc` | fc 是 fully connected，全连接 | FFN 的第一个线性层，768 → 3072 |
| `c_proj` | proj 是 projection，投影 | 子层的最后一个线性层，把结果变回 768 维再加回残差流。attention 子层和 FFN 子层各有一个，靠前面的 `attn.`、`mlp.` 区分 |
| `lm_head` | language model head，语言模型头 | 把最后的向量变成词表上分数的那一层（[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html#七lm_head把向量变成词表上的分数)解释为什么叫 head） |
| `.weight`、`.bias` | | 一个线性层或 LayerNorm 的权重和偏置，各是一个张量 |

Table: nanoGPT 参数名里各段的全称与含义

> [!NOTE] c_ 前缀和 proj 的来历
> - **`c_`** 来自 GPT-2 的原始 TensorFlow 代码：那份代码里的线性层是用一个叫 `conv1d` 的函数写的（卷积核宽度为 1 的一维卷积，计算上等于全连接层），层的名字都以 `c_` 开头。nanoGPT 用的是 `nn.Linear`，名字保留下来，是为了能直接加载 OpenAI 发布的 GPT-2 权重。
> - **proj** 是 projection（投影），这里指「乘一个矩阵，把向量变到另一组坐标里」。[原论文](https://arxiv.org/abs/1706.03762)把 $$W_Q, W_K, W_V, W_O$$ 都叫 projection。GPT-2 的代码只把每个子层的最后一个线性层叫 `c_proj`，它的输出直接加回残差流。

### 2. 同一结构在三套代码里的名字

读别的模型代码时，先把名字对上：

| 结构 | nanoGPT | HF `modeling_gpt2.py` | HF `modeling_llama.py` |
|---|---|---|---|
| token embedding | `transformer.wte` | `transformer.wte` | `model.embed_tokens` |
| 位置 | `transformer.wpe`（表） | `transformer.wpe` | 无表；`rotary_emb`（RoPE） |
| block 列表 | `transformer.h` | `transformer.h` | `model.layers` |
| 子层前的归一化 | `ln_1` / `ln_2`（LayerNorm） | `ln_1` / `ln_2` | `input_layernorm` / `post_attention_layernorm`（RMSNorm） |
| Q / K / V 投影 | `attn.c_attn`（一个 $$d \to 3d$$） | `attn.c_attn` | `self_attn.q_proj` / `k_proj` / `v_proj`（三个；K、V 更窄） |
| 输出投影 $$W_O$$ | `attn.c_proj` | `attn.c_proj` | `self_attn.o_proj` |
| FFN | `mlp.c_fc` → GELU → `mlp.c_proj` | 同左 | `mlp.gate_proj`、`up_proj` → SiLU 门控 → `down_proj` |
| 最后归一化 | `transformer.ln_f` | `transformer.ln_f` | `model.norm` |
| 输出层 | `lm_head`（与 wte 共享） | `lm_head`（共享） | `lm_head`（不共享） |

Table: 同一结构在 nanoGPT、HuggingFace GPT-2 与 Llama 里的名字

最后一列就是 Llama 相对 GPT-2 的改动，**只有五处**：

1. LayerNorm → **RMSNorm**：不减均值，只除以均方根，没有偏移 $$\beta$$。
2. 位置表 → **RoPE**：不加位置向量，打分前把 Q、K 按位置旋转一个角度（[「两种给位置的方法」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-两种给位置的方法)）。
3. 两个矩阵的 FFN → **SwiGLU，三个矩阵**：激活函数换成 SiLU，多一个 `gate_proj`，它的输出过 SiLU 之后与 `up_proj` 的输出逐元素相乘（[《深度学习基础（04）：激活函数——从 sigmoid 到 SwiGLU》](/activation-functions-from-sigmoid-to-swiglu.html)）。
4. K、V 投影变窄 → **GQA**（grouped-query attention）：几个头的 Q 共用一组 K、V，推理时要缓存的 K、V 因此变小。
5. **去掉所有 bias**，lm_head 也不再与 embedding 共享。

其余的，残差流、pre-norm、causal mask、softmax、多头拆合、$$1/\sqrt{d_h}$$，都没有变。读懂了这 330 行，再看 `modeling_llama.py`，就只剩这五个局部改动。

> [!NOTE] 和「七个权重矩阵」怎么对应
> [《算法工程师的数学（01）》的「七个权重矩阵」一节](/vectors-matrices-shapes-and-flops.html#1-七个权重矩阵)只数一层 block 里带参数的矩阵：attention 四个，MLP 三个（按 Llama 的写法）。和 nanoGPT 的模块对起来是这样：
>
> | 部件 | 对应七个权重矩阵里的哪几个 | GPT-2 small 里的实际矩阵（nanoGPT 命名） | 两个模型的差别 |
> |---|---|---|---|
> | token embedding | 不在七个里 | `wte`：50257 × 768 | 查表不是矩阵乘，那一节的 FLOPs 账里不算它 |
> | 位置 embedding | 不在七个里 | `wpe`：1024 × 768 | Llama 用 RoPE，没有这张表 |
> | attention 子层 | $$W_Q, W_K, W_V, W_O$$ 四个 | `c_attn`：768 × 2304（$$W_Q, W_K, W_V$$ 三个拼成一个）<br/>`c_proj`：768 × 768 | GPT-2 的 K、V 与 Q 同宽；Llama-3 用 GQA，$$W_K, W_V$$ 只有 4096 × 1024 |
> | FFN 子层 | $$W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$$ 三个 | `c_fc`：768 × 3072<br/>`c_proj`：3072 × 768 | `c_fc` 对应 $$W_{\text{up}}$$（放大）<br/>`c_proj` 对应 $$W_{\text{down}}$$（压回）<br/>GELU 对应 SiLU，都是没有参数的激活函数<br/>$$W_{\text{gate}}$$ 在 GPT-2 里没有对应的矩阵 |
> | 残差连接 + LayerNorm | 不在七个里 | `ln_1`、`ln_2` 各 768 + 768 个数 | 残差没有参数；LayerNorm 只有缩放与偏置两个向量，不是矩阵 |
> | lm_head | 不在七个里 | 与 `wte` 共享 | Llama 不共享，单独一个 4096 × 128256 |
>
> Table: 模型的六种部件与「七个权重矩阵」的对应：七个矩阵都在 attention 与 FFN 里

## 十三、本文小结

- nanoGPT `model.py` 330 行、6 个类；结构本身（`LayerNorm` + `CausalSelfAttention` + `MLP` + `Block`）不到 90 行，`GPT` 类的大部分是生成、装权重、优化器和 MFU。
- **能做什么**：填几个超参数就能建出一个 GPT；传目标得到 loss，不传得到下一个 token 的分数；332 个参数的玩具模型训 300 步就能背下一句话。
- **`GPTConfig`** 的七个数决定全部尺寸；`vocab_size` 从 50257 填到 50304，是为了凑成 64 的倍数。
- **attention 的实现细节**：
  - Q、K、V 合成一个 $$d \to 3d$$ 的 `c_attn` 一次算完再 `split`；
  - `view` + `transpose` 把头换到第 1 维以便批量矩阵乘，拼回去要 `contiguous()`；
  - 有 `scaled_dot_product_attention` 就走一行，否则手写五行（打分与缩放、mask、softmax、dropout、加权）；
  - mask 叫 `bias` 是为了和权重文件的键名一致。
- **`GPT.__init__`** 用 `ModuleDict` 让键名与 HF 一致；`wte.weight = lm_head.weight` 共享权重，省 3860 万参数；所有权重 $$\mathcal N(0, 0.02^2)$$，写回残差流的 `c_proj` 再除 $$\sqrt{2L}$$，残差流走到最后的大小就不随层数变。
- **`forward`** 传 `targets` 时对全部位置算 lm_head 与交叉熵（训练），不传时只算最后一个位置（推理，省 99.9% 的 lm_head 计算）。
- **`generate`**：裁到 `block_size` → 前向 → 除温度 → top-k 砍长尾 → 按概率抽 → 接上；每步重算整段，**没有 KV cache**。
- **`from_pretrained`** 按名字逐键拷贝 HF 权重，四个来自 `Conv1D` 的矩阵要转置；装入手算用的玩具权重得到同样的 0.47，装入 GPT-2 权重，与 HuggingFace 的 logits 相对差 $$9 \times 10^{-5}$$，主要来自 GELU 的精确公式与近似公式之差，换成同一个公式后降到 $$4 \times 10^{-7}$$。
- **`configure_optimizers`** 只对二维参数做 weight decay；**`estimate_mfu`** 用 $$6N + 12LHQT$$ 算每 token FLOPs。
- **五种对象去向不同**：参数、共享权重、mask 进 `state_dict`；只有前两种进优化器；`self.config` 要另外存；前向的中间结果用完就丢。
- Llama 相对 GPT-2 只改了五处：RMSNorm、RoPE、SwiGLU、GQA、去 bias。

配套：`nanogpt_model.py`（原样收录的 `model.py`）、`nanogpt_walkthrough.py`（打印极小配置的参数与每一步形状、GPT-2 small 的参数量、与 HuggingFace 的对拍、`generate` 的三种设置）与 `expected/nanogpt_walkthrough.txt`（[ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)）。

模型有了，还差数据、训练循环和一次实际的训练。[《手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型》](/nanogpt-train-py-and-training-a-model-that-writes.html)把 336 行的训练脚本也逐块过一遍，并用莎士比亚剧本训 2000 步，看它从乱码到能写出像样的台词；再把层数改成 2 和 8 各跑一次，看结构改动对 loss 和速度的影响。

## 十四、自测

1. `c_attn` 的输出形状是 `[B, T, 3d]`，`split(self.n_embd, dim=2)` 之后 `q`、`k`、`v` 各是什么形状？如果改用三个独立的 `nn.Linear(d, d)`，数学结果会变吗？

   <details markdown="1"><summary>答案</summary>

   各是 `[B, T, d]`。不会变——一个 $$d \times 3d$$ 的矩阵横着切成三个 $$d \times d$$ 就是 $$W_Q, W_K, W_V$$；合并只是为了一次大的矩阵乘更快。见[第五章第 1 节](#1-三个投影合成一个矩阵)。
   </details>

2. 为什么 `y.transpose(1, 2).view(B, T, C)` 会报错，中间必须加 `.contiguous()`？

   <details markdown="1"><summary>答案</summary>

   `transpose` 只交换 stride、不搬数据，之后的张量在内存里不连续；`view` 要求能用一组 stride 描述目标形状，这里做不到。`contiguous()` 按逻辑顺序拷贝一份连续的。[《PyTorch 深度实践》的《Tensor 与内存布局》第六章「view、contiguous 与 reshape」](/pytorch-tensor-and-memory-layout.html#六viewcontiguous-与-reshape什么时候必须拷贝)有同样的例子。见[第五章第 4 节](#4-拼回去)。
   </details>

3. `_init_weights` 已经把所有 Linear 初始化为 $$\mathcal N(0, 0.02^2)$$，为什么还要对 `c_proj.weight` 单独用 $$0.02/\sqrt{2L}$$？

   <details markdown="1"><summary>答案</summary>

   `c_proj` 是每个子层写回残差流的矩阵；$$L$$ 层共 $$2L$$ 个子层往残差流里加东西，若每份方差相同，残差流最后的方差随 $$2L$$ 线性增长；每份标准差除以 $$\sqrt{2L}$$ 后，最后的方差和层数无关。实测 6、12、24 层都停在 0.3 附近。见[第七章第 3 节](#32-写回残差流的权重再缩小一次)。
   </details>

4. 推理时 `forward` 为什么只对 `x[:, [-1], :]` 算 lm_head？省了多少？

   <details markdown="1"><summary>答案</summary>

   生成下一个 token 只需要最后一个位置的分布；lm_head 是 $$d \times V$$ 的大矩阵，$$T = 1024$$ 时全算是 79 GFLOPs，只算一个位置是 1/1024。见[第八章第 4 节](#4-推理分支只算最后一个位置)。
   </details>

5. `from_pretrained` 里哪四个权重要转置？为什么 LayerNorm 和 embedding 不用？

   <details markdown="1"><summary>答案</summary>

   `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj`——GPT-2 原版的 `Conv1D` 存成 `[输入, 输出]`，PyTorch 的 `Linear` 是 `[输出, 输入]`。LayerNorm 是一维向量、embedding 两边都是 `[V, d]`，形状一致直接拷。见[第十章](#十from_pretrained把-openai-的权重搬进来)。
   </details>

6. nanoGPT 的 `generate` 生成 500 个 token 时，第 500 步前向了多少个位置（假设总长没有超过 `block_size`）？加上 KV cache 后是多少？

   <details markdown="1"><summary>答案</summary>

   prompt 长度 + 499 个——每步重算整段（[《一个 token 的旅程（下）》的「朴素做法在浪费什么」一节](/transformer-token-journey-inference.html#1-朴素做法在浪费什么)）；有 cache 只算 1 个。nanoGPT 省掉 cache 换取代码简单。见[第九章第 1 节](#1-循环里的六步)。
   </details>

7. 两个词的 logits 是 $$(1, 0)$$。温度 1 与温度 0.5 时，第一个词被抽中的概率各是多少？

   <details markdown="1"><summary>答案</summary>

   温度 1：$$e^1 / (e^1 + e^0) = 2.72 / 3.72 = 0.73$$。温度 0.5：logits 变成 $$(2, 0)$$，$$e^2 / (e^2 + 1) = 7.39 / 8.39 = 0.88$$。温度越低，差距越被放大。见[第九章第 2 节](#2-温度与-top-k-手算)。
   </details>

8. 把 GPT-2 small 加深到 $$L = 24$$ 层，`c_proj.weight` 初始化的标准差是多少？不做这一步缩放，残差流上 $$2L$$ 份写回加完，标准差是一份的几倍？

   <details markdown="1"><summary>答案</summary>

   $$0.02 / \sqrt{48} \approx 0.0029$$。不缩放时 48 份独立量相加，方差是 48 倍，标准差是 $$\sqrt{48} \approx 6.9$$ 倍。见[第七章第 3 节](#3-两种初始化)。
   </details>

9. 建一个 `GPTConfig(block_size=16, vocab_size=100, n_layer=2, n_head=4, n_embd=8)` 的模型。`transformer.h.1.attn.c_attn.weight` 打印出来是什么形状？还没训练时 loss 大约是多少？

   <details markdown="1"><summary>答案</summary>

   `[24, 8]`：`c_attn` 是 8 → 24 的线性层，PyTorch 存成 `[输出, 输入]`。loss 约为 $$\ln 100 = 4.61$$，因为 100 个词的概率差不多。见[第二章](#二先跑起来建一个小模型做一次前向)。
   </details>

[^q0]: 一层的结构只要四个类、86 行：`LayerNorm`（可选 bias）、`CausalSelfAttention`（`c_attn` 一次算出 Q/K/V → `view`/`transpose` 拆头 → 打分、缩放、mask、softmax、加权 → 拼回 → `c_proj`）、`MLP`（$$d \to 4d \to$$ GELU $$\to d$$）、`Block`（pre-norm + 两次残差）。`GPT` 把 `wte`、`wpe`、$$L$$ 个 `Block`、`ln_f`、`lm_head` 拼起来，共享 `wte` 与 `lm_head` 的权重；`forward` 的训练分支对全部位置算交叉熵，推理分支只算最后一个位置；`generate` 反复前向，按温度、top-k 采样。其余三件在主线之外：`from_pretrained`（按键名拷 HF 权重、四个矩阵转置）、`configure_optimizers`（二维参数才 decay）、`estimate_mfu`（$$6N + 12LHQT$$）。每段代码对应结构图的哪个方框，见[第一章的表](#一总览330-行的地图)；详见[第五](#五causalselfattention48-行装下一整个-attention-子层)、[七](#七gpt__init__拼结构共享权重两种初始化)、[八章](#八forward训练分支与推理分支)。
