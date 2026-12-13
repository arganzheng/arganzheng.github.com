---
layout: post
series: transformer-and-llm
title: "Transformer 原理与实现（03）：手搓 GPT（上）——nanoGPT model.py 逐行解析"
subtitle: "Building GPT by Hand, Part 1: Every Line of nanoGPT's model.py"
tags: [Transformer, LLM, AI, AI-Infra, PyTorch]
catalog: true
date: 2026-03-29
updated: 2026-12-02
---

> **本篇在系列中的位置。** 《Transformer 原理与实现》系列里，[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)的结构图与[《一个 token 的旅程》](/transformer-token-journey-training-and-inference.html)的两条动态线，在这里落成 nanoGPT `model.py` 的 330 行；[《手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型》](/nanogpt-train-py-and-training-a-model-that-writes.html)写训练循环并真正训一个模型，文末的 GPT-2 / Llama 对照表是[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)的起点。完整地图见[总纲](/transformer-and-llm-structure-implementation-and-evolution.html)。

《Transformer 长什么样》画了 Transformer 的静态结构，《一个 token 的旅程》画了 token 流过它的两条动态线。图看懂了，能不能**写出来**？这一篇的答案是 Andrej Karpathy 的 [nanoGPT](https://github.com/karpathy/nanoGPT)：`model.py` 一个文件、330 行、6 个类，完整定义了 GPT-2，能加载 OpenAI 的原版权重并给出和 HuggingFace 一样的输出。它是目前最好的"从图到代码"的范本——没有多余的抽象，每一行都对应那两篇里的某个方框或某一步。

本篇把这 330 行**逐行**过一遍，每段代码解释三件事：

1. 它对应结构图的哪个部分（《Transformer 长什么样》）；
2. 它在训练 / 推理的哪一步执行（《一个 token 的旅程》）；
3. 为什么这么写：为什么 Q、K、V 合成一个矩阵、为什么 mask 叫 `bias`、为什么 `c_proj` 的初始化要除 $$\sqrt{2L}$$、为什么推理时只算最后一个位置的 lm_head。

文中代码块行号旁的蓝色数字可以点，正文里的引用会高亮对应的行。读完之后你应该能不看原文默写出这个文件的骨架，并且能在《手搓 GPT（下）》里用它训出一个会续写莎士比亚的模型。

本篇要回答的核心问题是：

> **一个能加载 GPT-2 权重、能训练、能生成的 Transformer，最少需要写哪些东西？nanoGPT 的每一行分别在实现结构图里的哪个方框、训练与推理的哪一步？[^q0]**

## 一、总览：330 行的地图

本文按 `model.py` 里类的先后顺序读，也就是从小到大：先读组成一层的几个小类（`LayerNorm`、`CausalSelfAttention`、`MLP` 与 `Block`，第二到四章），再读超参数 `GPTConfig` 和把各层拼成整个模型的 `GPT.__init__`（第五、六章），然后逐个读 `GPT` 的方法：`forward`、`generate`、`from_pretrained`、`configure_optimizers` 与 `estimate_mfu`（第七到十章）。第十一章把这些名字对到 HuggingFace GPT-2 和 Llama 上，读别的模型代码时用得上。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先读组成一层的小类，再读拼起整个模型的 GPT，然后是 GPT 的各个方法，最后对名字
flowchart TB
    subgraph LAYER["组成一层的小类（第二至四章）"]
        direction TB
        C2["<b>LayerNorm（第二章）</b><br/>• 可选 bias 的 LayerNorm<br/>• PyTorch 自带的不支持 bias=False"]
        C3["<b>CausalSelfAttention（第三章）</b><br/>• 三个投影合成一个矩阵<br/>• 拆头：view + transpose<br/>• Flash 与手写两条路径<br/>• 形状一路与三处 Dropout"]
        C4["<b>MLP 与 Block（第四章）</b><br/>• MLP：d → 4d → GELU → d<br/>• Block：pre-norm + 两次残差"]
        C2 -- "Attention 子层前面的归一化" --> C3
        C3 -- "另一个子层，再拼成一层" --> C4
    end
    subgraph MODEL["拼成整个模型（第五、六章）"]
        direction TB
        C5["<b>GPTConfig（第五章）</b><br/>• 七个超参数<br/>• vocab_size 为什么是 50304"]
        C6["<b>GPT.__init__（第六章）</b><br/>• 拼结构<br/>• 权重共享<br/>• 两种初始化"]
        C5 -- "按配置拼成整个模型" --> C6
    end
    subgraph METHOD["GPT 的方法（第七至十章）"]
        direction TB
        C7["<b>forward（第七章）</b><br/>• 训练分支：全部位置算交叉熵<br/>• 推理分支：只算最后一个位置"]
        C8["<b>generate（第八章）</b><br/>• 温度、top-k、采样<br/>• 为什么没有 KV cache"]
        C9["<b>from_pretrained（第九章）</b><br/>• 按键名拷 HuggingFace 权重<br/>• 四个矩阵要转置"]
        C10["<b>configure_optimizers 与 estimate_mfu（第十章）</b><br/>• 谁做 weight decay<br/>• MFU：用了硬件几成算力"]
        C7 -- "反复前向，逐个生成 token" --> C8
        C8 -- "不从头训，装入 GPT-2 的权重" --> C9
        C9 -- "训练要用的两个方法" --> C10
    end
    C11["<b>名字对照（第十一章）</b><br/>• nanoGPT 与 HuggingFace GPT-2<br/>• Llama 改了哪五处"]
    C4 -- "各层的尺寸从哪来" --> C5
    C6 -- "模型建好，跑一次前向" --> C7
    C10 -- "读别的模型代码时对上名字" --> C11
    classDef layer fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef model fill:#fde7c8,stroke:#c98a00,color:#222
    classDef method fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef names fill:#f4f4f4,stroke:#888,color:#222
    class C2,C3,C4 layer
    class C5,C6 model
    class C7,C8,C9,C10 method
    class C11 names
```

**说明**：

- **`LayerNorm`**：nanoGPT 要支持 `bias=False`，PyTorch 2.1 之前自带的 `nn.LayerNorm` 不支持，所以自己写了 10 行（[第二章](#二layernorm为什么自己写)）。
- **`CausalSelfAttention`**：48 行装下整个 Attention 子层：`c_attn` 一次算出 Q、K、V，`view` + `transpose` 拆成多头，走 Flash 或手写的打分、mask、softmax、加权，再拼回、过 `c_proj`（[第三章](#三causalselfattention48-行装下一整个-attention-子层)）。
- **`MLP` 与 `Block`**：`MLP` 把宽度放大到 4 倍、过 GELU、再压回；`Block` 的 `forward` 只有两行 pre-norm 加残差（[第四章](#四mlp-与-block)）。
- **`GPTConfig`**：七个超参数的 `dataclass`；`vocab_size` 从 50257 填到 50304，是为了凑成 64 的倍数（[第五章](#五gptconfig为什么-vocab_size-是-50304)）。
- **`GPT.__init__`**：建两张 embedding 表、`n_layer` 个 `Block` 和输出层，让 `lm_head` 与 `wte` 共享权重，再做两种初始化（[第六章](#六gpt__init__拼结构共享权重两种初始化)）。
- **`forward`**：训练时对全部位置算交叉熵，推理时只算最后一个位置的 logits（[第七章](#七forward训练分支与推理分支)）。
- **`generate`**：每步把序列送进 `forward`，用温度和 top-k 调整分布后采样一个 token；nanoGPT 不缓存 K、V，每步重算整段（[第八章](#八generate温度top-k采样)）。
- **`from_pretrained`**：按 `state_dict` 键名把 HuggingFace 的 GPT-2 权重拷进来，其中四个矩阵要转置（[第九章](#九from_pretrained把-openai-的权重搬进来)）。
- **`configure_optimizers` 与 `estimate_mfu`**：二维参数才做 weight decay；MFU 按每 token 的 FLOPs 估算用了硬件峰值算力的几成（[第十章](#十configure_optimizers-与-estimate_mfu)）。
- **名字对照**：nanoGPT、HuggingFace GPT-2、Llama 三套代码里同一结构叫什么，以及 Llama 改了哪五处（[第十一章](#十一名字对照nanogpthuggingface-gpt-2llama)）。

`model.py` 的六个类是一层套一层的持有关系：`GPT` 持有两张 embedding 表、一串 `Block` 和输出层，每个 `Block` 持有两个 `LayerNorm`、一个 `CausalSelfAttention`、一个 `MLP`，`GPTConfig` 把超参数传给每个构造函数。下图按「谁持有谁」把它们连起来，并标出每个类、`GPT` 的每个方法在哪一章展开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：nanoGPT model.py 六个类的组合关系与 GPT 的方法
flowchart TB
    CFG["<b>GPTConfig（第五章）</b><br/>• block_size<br/>• vocab_size<br/>• n_layer<br/>• n_head<br/>• n_embd<br/>• dropout<br/>• bias"]
    CFG -. "传给每个构造函数" .-> G["<b>GPT（第六章）</b><br/>• forward：训练 / 推理两个分支（第七章）<br/>• generate：自回归采样（第八章）<br/>• from_pretrained：装入 GPT-2 权重（第九章）<br/>• configure_optimizers、estimate_mfu（第十章）"]
    G --> EMB["<b>transformer.wte / wpe（第六章）</b><br/>两张 Embedding 表：vocab × d、block_size × d"]
    G --> H["<b>transformer.h（第六章）</b><br/>ModuleList：n_layer × Block"]
    G --> TAIL["<b>transformer.ln_f → lm_head（第六章）</b><br/>Linear(d, vocab)，weight 与 wte 共享"]
    H --> B["<b>Block（第四章）</b><br/>pre-norm + 两次残差相加"]
    B --> A1["<b>ln_1 → attn: CausalSelfAttention（第二、三章）</b><br/>• c_attn (d → 3d)<br/>• c_proj (d → d)"]
    B --> A2["<b>ln_2 → mlp: MLP（第二、四章）</b><br/>• c_fc (d → 4d)<br/>• GELU<br/>• c_proj (4d → d)"]
```

- **GPTConfig**：七个超参数的 `dataclass`，构造模型前由调用方填好；`GPT` 把它存在 `self.config`，并原样传给每个 `Block`、`CausalSelfAttention`、`MLP` 的构造函数（[第五章](#五gptconfig为什么-vocab_size-是-50304)）。
- **GPT**：最外层的 `nn.Module`。`__init__` 建好下面三组子模块、共享权重、做两种初始化（[第六章](#六gpt__init__拼结构共享权重两种初始化)）；方法各占一章：`forward`（[第七章](#七forward训练分支与推理分支)）、`generate`（[第八章](#八generate温度top-k采样)）、`from_pretrained` 与 `crop_block_size`（[第九章](#九from_pretrained把-openai-的权重搬进来)）、`configure_optimizers` 与 `estimate_mfu`（[第十章](#十configure_optimizers-与-estimate_mfu)）。
- **transformer.wte / wpe**：token 表与位置表，两个 `nn.Embedding`，`GPT.__init__` 里创建，放在名叫 `transformer` 的 `nn.ModuleDict` 里；`forward` 开头各查一次，相加后进入第一个 `Block`。
- **transformer.h**：装着 `n_layer` 个 `Block` 的 `nn.ModuleList`，`forward` 里用一个 `for` 依次穿过；每个 `Block` 结构相同、参数各自一份。
- **transformer.ln_f → lm_head**：最后一次 `LayerNorm` 加一个 $$d \to V$$ 的 `nn.Linear`；`lm_head.weight` 与 `wte.weight` 是同一个 `Parameter`。
- **Block**：一层。持有 `ln_1`、`attn`、`ln_2`、`mlp` 四个子模块，`forward` 只有两行残差相加（[第四章](#四mlp-与-block)）。
- **ln_1 → attn**：自己写的 `LayerNorm`（[第二章](#二layernorm为什么自己写)）后接 `CausalSelfAttention`（[第三章](#三causalselfattention48-行装下一整个-attention-子层)），后者只有两个带参数的 `nn.Linear`：`c_attn` 一次算出 Q、K、V，`c_proj` 是 $$W_O$$。
- **ln_2 → mlp**：另一个 `LayerNorm` 后接 `MLP`：`c_fc` 放大到 $$4d$$、GELU、`c_proj` 压回 $$d$$。

图里的属性名（`transformer.wte`、`h`、`ln_1`、`c_attn`、`c_proj`、`c_fc`）与 HuggingFace `GPT2LMHeadModel` 的 `state_dict` 键名一一对应，所以 `from_pretrained` 能按名字把权重搬过来。读别的模型的 `modeling_*.py` 时，先找这几个名字的对应物（[第十一章](#十一名字对照nanogpthuggingface-gpt-2llama)的表）。

这些类在运行时留下的东西有五样，后面各章反复用到。它们何时创建、存在哪里、会不会被保存和训练，各不相同：

| 对象 | 什么时候创建 | 保存在哪里 | 进 `state_dict` 吗 | 进优化器吗 |
|---|---|---|---|---|
| 参数（`nn.Parameter`）：各 `Linear` / `Embedding` 的 `weight`、`bias`，`LayerNorm` 的 `weight`、`bias` | 构造模型时，各子模块的 `__init__` 里；随后被 `_init_weights` 重新填值 | 所属模块的参数登记表；设备随 `model.to(device)` | 进，键是属性路径，如 `lm_head.weight` | 进；`configure_optimizers` 按维度分成做 / 不做 weight decay 两组 |
| 共享权重：`transformer.wte.weight` 与 `lm_head.weight` | `GPT.__init__` 里一句赋值之后，两个属性指向同一个 `Parameter` | 一块存储，在两个模块的登记表里各登记一次 | 两个键都在，指向同一块存储 | 只进一次：`named_parameters()` 对同一个对象去重，只留 `wte` 那个名字 |
| causal mask（名叫 `bias` 的 buffer） | 仅当 PyTorch 没有 `scaled_dot_product_attention`（2.0 之前）时，由 `CausalSelfAttention.__init__` 调 `register_buffer` 创建；走 Flash 路径时不存在，mask 由 `is_causal=True` 在 kernel 内部处理 | 每个 `attn` 模块的 buffer 登记表；设备随 `model.to(device)` | 进，键以 `.attn.bias` 结尾；`from_pretrained` 比对键名前先剔掉 | 不进，没有梯度 |
| 超参数 `self.config` | 调用方构造 `GPTConfig`，`GPT.__init__` 存下引用 | `GPT` 实例上的普通 Python 属性 | 不进；保存 checkpoint 时要另存一份 | 不进 |
| 一次前向的中间结果：`tok_emb`、各层的 `x`、`logits`、`loss` | 每次调用 `forward` 时 | `forward` 的局部变量；训练时还被计算图引用到 `backward()` 结束，`generate` 在 `no_grad` 下每步用完即丢 | 不进 | 不进 |

Table: model.py 里五样运行时对象的创建时机、存放位置与去向

### 1. 六个类

| 类 | 行数 | 对应《Transformer 长什么样》的哪一章 | 做什么 |
|---|---:|---|---|
| `LayerNorm` | 10 | [「LayerNorm 做什么」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-layernorm-做什么) | 可选 bias 的 LayerNorm（PyTorch 自带的不支持 `bias=False`） |
| `CausalSelfAttention` | 48 | [「Attention 子层」一章](/transformer-architecture-from-a-sentence-to-the-next-token.html#六attention-子层让-token-互相看) | Q / K / V 投影、多头、causal mask、softmax、加权求和、W_O |
| `MLP` | 15 | [「FFN 子层」一章](/transformer-architecture-from-a-sentence-to-the-next-token.html#七ffn-子层让每个-token-自己想一想) | $$d \to 4d \to$$ GELU $$\to d$$ |
| `Block` | 13 | [「一个 block」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#1-一个-block) | pre-norm + 两个残差 |
| `GPTConfig` | 9 | 全篇的超参数 | `block_size`、`vocab_size`、`n_layer`、`n_head`、`n_embd`、`dropout`、`bias` |
| `GPT` | 213 | [「token embedding」](/transformer-architecture-from-a-sentence-to-the-next-token.html#四token-embedding把编号变成向量)、[「位置 embedding」](/transformer-architecture-from-a-sentence-to-the-next-token.html#五位置-embedding告诉模型这是第几个-token)、[「lm_head」](/transformer-architecture-from-a-sentence-to-the-next-token.html#九lm_head把向量变成词表上的分数)三章；两条动态线见[《一个 token 的旅程》](/transformer-token-journey-training-and-inference.html) | embedding、堆 block、lm_head、权重共享、初始化；`forward`、`generate`、`from_pretrained`、`configure_optimizers`、`estimate_mfu` |

Table: nanoGPT model.py 的六个类与它们对应的结构

行数从 `class` 那一行（`GPTConfig` 从 `@dataclass`）数到类的最后一行，含类内的注释和空行。`GPT` 一个类占了三分之二，因为它除了拼结构，还带着四件"周边"：加载 HF 权重、配置优化器、估算算力利用率、生成。前四个类合起来不到 90 行——**Transformer 的结构本身就这么多**。

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | `LayerNorm`：为什么自己写 |
| 三 | `CausalSelfAttention`：48 行，《Transformer 长什么样》里 Attention 子层的六步各在哪一行；每一行之后的形状 |
| 四 | `MLP` 与 `Block` |
| 五 | `GPTConfig`：为什么 vocab_size 是 50304 |
| 六 | `GPT.__init__`：拼结构、权重共享、两种初始化 |
| 七 | `forward`：训练分支与推理分支 |
| 八 | `generate`：温度、top-k、采样（5 个 logits 的手算）；nanoGPT 为什么没有 KV cache |
| 九 | `from_pretrained`：把 OpenAI 的权重搬进来 |
| 十 | `configure_optimizers` 与 `estimate_mfu`：GPT-2 small 每 token 855M FLOPs |
| 十一 | 与 HuggingFace GPT-2 / Llama 的名字对照；Llama 改了哪五处 |
| 十二 | 本文小结 |
| 十三 | 自测 |

Table: 本文的章节安排

配套：`nanogpt_model.py`（原样 vendored 的 model.py，nanoGPT 提交 `93a43d9a`，2024-12-09）与 `nanogpt_walkthrough.py`（打印极小配置的全部参数、一次前向的形状、GPT-2 small 的参数量、与 HuggingFace 的 logits 对拍、`generate` 的三种设置）。

## 二、`LayerNorm`：为什么自己写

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

[《Transformer 长什么样》的「LayerNorm 做什么」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-layernorm-做什么)讲过它的计算：减均值、除标准差、乘 $$\gamma$$（这里叫 `weight`，初始化为全 1）、加 $$\beta$$（`bias`，全 0）。PyTorch 自带 `nn.LayerNorm`，为什么要自己写 10 行？因为 [`bias` 可以是 `None`](#ln-init)：`GPTConfig.bias=False` 时整个模型（Linear 和 LayerNorm）都不带偏置——Llama 之后的模型都这么做，参数少一点、快一点、效果不差（[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)讲 bias 为什么消失）；nanoGPT 写这段代码时 `nn.LayerNorm` 还不支持 `bias=False`（PyTorch 2.1 起支持了）。

[`forward`](#ln-fwd) 直接调 `F.layer_norm`：对最后一维（`self.weight.shape` = `(ndim,)`）归一化，$$\epsilon = 10^{-5}$$ 防止除零。注意归一化是**每个 token 自己**做——输入 `[B, T, d]`，沿 `d` 那一维算均值和方差，`B × T` 个 token 各算各的。

这个类自己不做归一化的计算。它只保存两组参数 `weight`、`bias`，[`forward`](#ln-fwd) 把输入和参数交给 PyTorch 的函数 `F.layer_norm`，计算在那个函数里完成（PyTorch 内部用 C++ 实现）。调用时传了五个参数：

| 参数 | 传入的值 | 含义 |
|---|---|---|
| `input` | `[B, T, d]` 的张量 | 要归一化的数据 |
| `normalized_shape` | `self.weight.shape`，即 `(ndim,)` | 在最后一维的 `ndim` 个数上求均值和方差 |
| `weight` | `self.weight` | $$\gamma$$，归一化之后逐元素相乘 |
| `bias` | `self.bias`，可以是 `None` | $$\beta$$，最后加上；`None` 就不加 |
| `eps` | `1e-5` | $$\epsilon$$，加在方差上防止除零 |

Table: forward 传给 F.layer_norm 的五个参数

`F.layer_norm` 里面做的计算，用 PyTorch 写出来是三行。下面用《Transformer 长什么样》手算过的 $$x = (2, 4, 4, 6)$$ 对照：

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

## 三、`CausalSelfAttention`：48 行装下一整个 Attention 子层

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

### 1. 三个投影合成一个矩阵

[《Transformer 长什么样》的「Q、K、V：三个投影」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-qkv三个投影)里 $$W_Q, W_K, W_V$$ 是三个 $$d \times d$$ 矩阵。这里[只有一个 `c_attn`](#attn-cattn)，形状 $$d \to 3d$$（GPT-2 small：$$768 \to 2304$$）。数学上完全等价——把三个矩阵**横着拼**成一个宽矩阵，$$x$$ 乘一次得到 $$[B, T, 3d]$$，再[沿最后一维切成三段](#attn-split)就是 $$Q, K, V$$。为什么合并：一次大 GEMM 比三次小 GEMM 快（少两次 kernel launch、少两次读 $$x$$），[《PyTorch 深度实践（09）：性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讲为什么。名字 `c_attn`（c = Conv1D）沿用 OpenAI 原版代码，为了和 HF 权重对上。

[`c_proj`](#attn-cproj) 是[「多头：12 个头各看各的」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#6-多头12-个头各看各的)的 $$W_O$$：多头拼接后再混合一次。

### 2. 拆头：`view` + `transpose`

[三行 `view(...).transpose(1, 2)`](#attn-view) 就是《Transformer 长什么样》「多头」一节那张"多头形状变化"图：`[B, T, d]` → `view` 成 `[B, T, nh, hs]`（把每行的 $$d$$ 个数按顺序切成 $$nh$$ 段，不动数据）→ `transpose(1, 2)` 成 `[B, nh, T, hs]`（把"头"换到 batch 后面）。为什么要把头换到第 1 维：接下来的 `q @ k.transpose(-2, -1)` 是**批量矩阵乘**（《[算法工程师的数学（01）：向量、矩阵与形状——一个 token 过一层要算多少](/vectors-matrices-shapes-and-flops.html)》「五、训练代码里的形状操作」：最后两维做矩阵乘，前面的维度是批），`B × nh` 个头就成了 `B × nh` 个独立的 $$[T, hs] \times [hs, T]$$，一次调用全算完。`transpose` 只改 stride 不搬数据（[《PyTorch 深度实践（02）：Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)）——这是下面 `contiguous()` 出现的原因。

用一个 token 看 `view` 做了什么。设 $$d = 4$$、`n_head = 2`，某个 token 的 query 是 $$(q_0, q_1, q_2, q_3)$$；`view(B, T, 2, 2)` 把这 4 个数读成两行 $$(q_0, q_1)$$ 与 $$(q_2, q_3)$$，前两维归头 0、后两维归头 1。内存里的 4 个数一个没动，只是换了一种读法。「多头」一节两头手算里"头 0 拿第 1–2 列、头 1 拿第 3–4 列"，在代码里就是这一行 `view`。

### 3. 两条路径：Flash 与手写

[`self.flash`](#attn-flashflag) 检查 PyTorch 有没有 `scaled_dot_product_attention`（2.0 起有）。有就走[一行](#attn-flash)：`is_causal=True` 让它自己加下三角 mask，内部用 FlashAttention 一类的融合 kernel，**不会真的造出那张 $$[B, nh, T, T]$$ 的分数表**（[《GPU Kernel 工程（08）：Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html)讲它怎么做到），显存从 $$O(T^2)$$ 降到 $$O(T)$$。

没有就走[手写的五行](#attn-manual)——这五行正是[《Transformer 长什么样》的「六步手算」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-六步手算d--4t--3)的第 ②–⑥ 步：

| 行 | 六步手算的步骤 | 说明 |
|---|---|---|
| `att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))` | ② 打分 ③ 缩放 | $$QK^T / \sqrt{d_h}$$；注意除的是**每头维度** $$hs = 64$$，不是 $$d$$ |
| `att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))` | ④ mask | 下三角外填 $$-\infty$$；`[:T, :T]` 是因为 mask 按最大长度 `block_size` 预先建好，实际序列可能更短 |
| `att = F.softmax(att, dim=-1)` | ⑤ softmax | 沿最后一维（key 那一维）归一化，每行和为 1 |
| `att = self.attn_dropout(att)` | — | 训练时随机丢一些权重（正则化，《[深度学习基础（07）：正则化与泛化——为什么参数比样本多却不过拟合](/regularization-and-generalization.html)》）；`eval()` 下不做 |
| `y = att @ v` | ⑥ 加权求和 | `[B, nh, T, T] × [B, nh, T, hs] → [B, nh, T, hs]` |

Table: 手写 attention 的五行与六步手算的对应

那个 mask 为什么[叫 `bias`](#attn-mask)？又是为了和 OpenAI / HF 的 checkpoint 键名一致（它们把 mask 存成了一个叫 `attn.bias` 的 buffer）。`register_buffer` 让它随模型 `.to(device)`、进 `state_dict`（`from_pretrained` 里要专门把它剔掉），但不是参数、没有梯度、不进优化器。这个 buffer 只在 `self.flash` 为假时才注册：PyTorch 2.0 及以后走 Flash 路径，模型里没有 `attn.bias`，`state_dict` 里也没有这个键——[《PyTorch 深度实践（04）：nn.Module——登记、遍历与调用》](/pytorch-nn-module-registration-traversal-and-call.html)讲 buffer 与 parameter 的区别。`torch.tril(torch.ones(T, T))` 就是六步手算图里那个下三角的 0/1 矩阵，`view(1, 1, T, T)` 加两个维度是为了能广播到 `[B, nh, T, T]`。

### 4. 拼回去

[`y.transpose(1, 2).contiguous().view(B, T, C)`](#attn-merge) 是拆头的逆操作：`[B, nh, T, hs]` → `transpose` 回 `[B, T, nh, hs]` → `view` 成 `[B, T, d]`。中间必须 `contiguous()`：`transpose` 之后的张量在内存里不连续，`view` 会报错（[《PyTorch 深度实践》的《Tensor 与内存布局》第五章「Transpose、Permute 与 View」](/pytorch-tensor-and-memory-layout.html#五transposepermute-与-view)里的那个例子，这里是它在真实代码里的样子）；`contiguous()` 做一次真实拷贝把顺序理顺。然后[过 `c_proj`（$$W_O$$）再 dropout](#attn-out)，输出 `[B, T, d]`——和输入同形状，可以加回残差流。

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

`model.py` 里 dropout 一共出现在三处，用的是同一个概率 `config.dropout`：

| 位置 | 代码 | 被随机置 0 的是什么 |
|---|---|---|
| embedding 之后 | `GPT` 里的 `transformer.drop` | token 向量加位置向量得到的 `[B, T, d]` |
| attention 的权重 | 手写路径的 `attn_dropout`<br/>Flash 路径的 `dropout_p` 参数 | softmax 之后的权重表 `[B, nh, T, T]` |
| 子层输出加回残差流之前 | attention 子层的 `resid_dropout`<br/>`MLP` 的 `dropout` | `c_proj` 的输出 `[B, T, d]` |

Table: model.py 里 dropout 出现的三处

Dropout 不是必须的：

- `GPTConfig.dropout` 的默认值是 0.0。$$p = 0$$ 时 `nn.Dropout` 原样返回输入，上面三处都不起作用。
- `train.py` 里这个配置项的注释是 `for pretraining 0 is good, for finetuning try 0.1+`。预训练的语料很大，每段数据只见到一两遍，不容易过拟合；语料小、同一批数据反复训练很多遍时才需要它。`config/train_shakespeare_char.py` 训练的语料只有约 100 万个字符，用的是 0.2。
- GPT-2 原版在这三处用的都是 0.1。Llama 系列预训练不用 dropout，Hugging Face 的 `LlamaConfig` 里 `attention_dropout` 默认是 0.0。

## 四、`MLP` 与 `Block`

```python title='MLP 与 Block 全文'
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

[`MLP`](#mlp-init) 是[《Transformer 长什么样》的「FFN 子层」一章](/transformer-architecture-from-a-sentence-to-the-next-token.html#七ffn-子层让每个-token-自己想一想)的公式原样：`c_fc` 放大到 $$4d$$（$$768 \to 3072$$），GELU，`c_proj` 压回 $$d$$。[`forward`](#mlp-fwd) 四行按顺序执行，每个 token 各自过——`nn.Linear` 作用于最后一维，前面的 `[B, T]` 都是"批"，所以 token 之间天然不交流。

[`Block`](#block-init) 把四个部件装在一起，[`forward` 两行](#block-fwd)就是[「一个 block」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#1-一个-block)那张数据流图：`x + attn(ln_1(x))`——先归一化、过 attention、加回原来的 `x`（残差）；再对 FFN 做一遍。LayerNorm 在子层**之前**（pre-norm），残差加的是**归一化之前**的 `x`——这两点决定了残差流不经过任何归一化，梯度有一条直通路（[「pre-norm 与 post-norm」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#3-pre-norm-与-post-norm)）。

## 五、`GPTConfig`：为什么 vocab_size 是 50304

```python title='GPTConfig：vocab_size 填到 50304'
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

七个超参数（[《算法工程师的工具箱（01）：Python 使用层》](/python-in-use-for-algorithm-engineers.html)讲过的 `dataclass` 配置）。默认值就是 GPT-2 small，只有一处不同：[`vocab_size = 50304`](#cfg-vocab) 而不是真实的 50257。50304 是 50257 向上取到 64 的倍数——lm_head 那个 $$768 \times V$$ 的矩阵乘法在 $$V$$ 是 64 的倍数时 GPU 跑得明显更快（Tensor Core 按 8 / 16 / 64 对齐，[《GPU Kernel 工程（06）：Tensor Core、CUTLASS 与 CuTe》](/tensor-cores-cutlass-and-cute.html)）；多出来的 47 个词永远不会出现在数据里，模型学会给它们几乎为 0 的概率。从零训练时用 50304；`from_pretrained` 加载 GPT-2 权重时强制回 50257（第九章）。

`block_size` 是上下文上限（位置表的行数，[《Transformer 长什么样》的「两种给位置的方法」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-两种给位置的方法)）；`bias=False` 是 Llama 式的选择，作者注释说"稍好一点、快一点"。

## 六、`GPT.__init__`：拼结构、共享权重、两种初始化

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

[`nn.ModuleDict`](#gpt-dict) 装着[《Transformer 长什么样》](/transformer-architecture-from-a-sentence-to-the-next-token.html)整体结构图从下到上的部件：`wte`（token 表 $$V \times d$$）、`wpe`（位置表 $$\text{block\_size} \times d$$）、`drop`（embedding 后的 dropout）、`h`（$$n_{\text{layer}}$$ 个 `Block` 的 `ModuleList`，[《PyTorch 深度实践（04）：nn.Module——登记、遍历与调用》](/pytorch-nn-module-registration-traversal-and-call.html)讲为什么不能用普通 list）、`ln_f`（最后一次 LayerNorm）。用 `ModuleDict` 而不是直接 `self.wte = ...`，只为了让 `state_dict` 的键长成 `transformer.wte.weight`——与 HF 一致。

[`lm_head`](#gpt-head) 是 $$d \to V$$ 的线性层，不带 bias。

### 2. 权重共享

[`self.transformer.wte.weight = self.lm_head.weight`](#gpt-tie)：把 embedding 表的 `weight` **指向** lm_head 的 `weight`——之后两者是同一个 `Parameter` 对象，一处更新两处生效。`named_parameters()` 对同一个对象只列一次（`nanogpt_walkthrough.py` 第 1 步打印的参数列表里没有 `lm_head.weight`，就是这个原因），所以参数量只数一次、优化器也只更新它一次；`state_dict` 里 `transformer.wte.weight` 与 `lm_head.weight` 两个键都在，指向同一块存储。[「与 embedding 表共享权重」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-与-embedding-表共享权重)讲了为什么可以共享：查表是"编号 → 向量"，lm_head 是"向量 → 每个编号的分数"，同一张表做两件事。省下 $$V \times d = 3860$$ 万参数——GPT-2 small 的 31%。

> [!NOTE] Java 经验参照：两个字段引用同一个对象
> 这一行相当于 Java 里把两个字段指向同一个数组对象：没有拷贝，通过任何一个字段写入，另一个字段读到的都是新值。不同之处在于 PyTorch 按名字导出状态，`state_dict` 里会出现两个键，它们指向同一块存储；加载权重时两个键各写一次，写进的是同一份参数。

一个细节：形状对得上吗？`nn.Embedding(V, d).weight` 是 `[V, d]`，`nn.Linear(d, V).weight` 也是 `[V, d]`（PyTorch 的 Linear 权重存成 `[out, in]`），所以可以直接赋值，不用转置。

### 3. 两种初始化

[`self.apply(self._init_weights)`](#gpt-init) 对每个子模块调一次 [`_init_weights`](#initweights)：所有 `Linear` 与 `Embedding` 的权重从 $$\mathcal{N}(0, 0.02^2)$$ 采样，bias 置 0。0.02 是 GPT-2 论文的数（$$1/\sqrt{d}$$ 量级，《[深度学习基础（05）：训练为什么不稳定——初始化、归一化与残差](/initialization-normalization-and-residual.html)》讲初始化的方差怎么定）。[《一个 token 的旅程》的「前向：batch → logits」一节](/transformer-token-journey-training-and-inference.html#3-前向batch--logits)里那个"随机初始化 loss ≈ $$\ln V$$"就靠它——初始化太大 logits 就会很极端。

然后[对所有 `c_proj.weight` 再来一次](#gpt-scaled)，标准差改成 $$0.02 / \sqrt{2L}$$。为什么？`c_proj` 是每个子层**写回残差流**的那个矩阵（attention 的 $$W_O$$ 与 FFN 的第二个矩阵）。$$L$$ 层有 $$2L$$ 个子层往残差流里加东西。独立的随机量相加，方差相加：如果每份写回的量方差都是 $$\sigma^2$$，$$2L$$ 份加完方差是 $$2L\sigma^2$$，标准差放大 $$\sqrt{2L}$$ 倍。把写回矩阵的标准差除以 $$\sqrt{2L}$$，每份方差变成 $$\sigma^2 / 2L$$，$$2L$$ 份加起来回到 $$\sigma^2$$，与只加一份时相同。GPT-2 small 的 $$L = 12$$，$$2L = 24$$，`c_proj` 的标准差是 $$0.02 / \sqrt{24} = 0.0041$$；不缩放的话，24 份加完残差流的标准差会是一份的 $$\sqrt{24} \approx 4.9$$ 倍。这是 GPT-2 论文里的一句话，nanoGPT 忠实实现了它；[「残差流」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#1-残差流)说残差流上"每次修正量都比主干小得多"，这就是保证它的手段。

[`get_num_params`](#numparams) 默认扣掉 `wpe` 的参数（作者认为位置表不算"模型"），所以 GPT-2 small 打印 123.65M；加回来是 124.44M，与[「GPT-2 small 的 1.24 亿参数」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-gpt-2-small-的-124-亿参数)的表一致。`wte` 没有扣，因为它兼任 lm_head。

## 七、`forward`：训练分支与推理分支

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

这 24 行（含注释与空行）就是[《一个 token 的旅程》](/transformer-token-journey-training-and-inference.html)的两条动态线合在一起。

**共同部分**（[6 行](#fwd-emb)）：`wte(idx)` 查表得 `[b, t, d]`；[`pos = arange(t)`](#fwd-pos) 是 `[0, 1, ..., t-1]`，`wpe(pos)` 得 `[t, d]`，与 `tok_emb` 相加时**广播**到每句话（《[算法工程师的数学（01）：向量、矩阵与形状——一个 token 过一层要算多少](/vectors-matrices-shapes-and-flops.html)》的[「广播」一节](/vectors-matrices-shapes-and-flops.html#3-广播)）；dropout；依次过每个 block；`ln_f`。[`assert t <= block_size`](#fwd-assert) 是位置表只有 `block_size` 行的直接后果。

**训练分支**（传了 `targets`，[2 行](#fwd-loss)）：对**全部** $$t$$ 个位置算 lm_head 得 `[b, t, V]`，拍平成 `[b·t, V]` 与 `[b·t]` 的目标算交叉熵——[「交叉熵」一节](/transformer-token-journey-training-and-inference.html#51-交叉熵)那一行。`ignore_index=-1`：目标里标成 $$-1$$ 的位置不算 loss（padding 用，nanoGPT 自己没用到）。注意这里用的是 `targets.view(-1)`：`view` 要求张量连续，`train.py` 的 `get_batch` 用 `torch.stack` 造出的 `y` 是连续的所以没问题；如果你自己传 `idx[:, 1:]` 这样的切片进来，会报 "view size is not compatible"（`nanogpt_walkthrough.py` 里特意 `.contiguous()` 了一下），这是[《PyTorch 深度实践（02）：Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲的连续性问题的又一次现身。

**推理分支**（没传 `targets`，[1 行](#fwd-last)）：只对**最后一个位置** `x[:, [-1], :]` 算 lm_head。[「推理线：从 prompt 到逐个 token」一章](/transformer-token-journey-training-and-inference.html#三推理线从-prompt-到逐个-token)说过 prefill 时 $$t$$ 个位置只有最后一个的分布有用；lm_head 是 $$768 \times 50257$$ 的大矩阵，对 1024 个位置全算一遍要 $$2 \times 1024 \times 768 \times 50257 \approx 79$$ GFLOPs，只算一个位置省掉 99.9%。用 `[-1]` 而不是 `-1` 是为了保留时间维（`[b, 1, d]` 而不是 `[b, d]`），让返回值的形状在两个分支下一致（都是三维）。

## 八、`generate`：温度、top-k、采样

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

[《一个 token 的旅程》的「生成是一个循环」一节](/transformer-token-journey-training-and-inference.html#1-生成是一个循环)，在这里是循环体里的 9 行有效代码（`generate` 在文件里排在最后，`estimate_mfu` 之后；它紧接着 `forward` 的推理分支用，所以提到这里讲）：

1. [`idx_cond`](#gen-crop)：序列超过 `block_size` 就只保留最后 `block_size` 个——位置表只有那么多行，再长模型也看不了（GPT-2 的硬上限）。
2. [`self(idx_cond)`](#gen-fwd)：整段前向。**注意这里每一步都重新前向整段序列**——nanoGPT 没有 KV cache，用的是[「朴素做法在浪费什么」一节](/transformer-token-journey-training-and-inference.html#51-朴素做法在浪费什么)说的"朴素做法"。对一个教学仓库这是正确的取舍（少 30 行、少一类 bug）；代价是生成 $$n$$ 个 token 的计算量随 $$n^2$$ 增长。《一个 token 的旅程》的 `token_journey.py` 给同样结构加了 cache，两者输出逐 token 一致。
3. [`/ temperature`](#gen-temp)：只取最后一个位置的 logits（第七章的推理分支其实已经只返回了这一个位置），除以温度——温度 < 1 让分布更尖（更保守），> 1 更平（更随机），趋近 0 就是贪心（《[算法工程师的数学（05）：从最大似然到交叉熵——第一个要会推的 loss](/from-maximum-likelihood-to-cross-entropy.html)》画过温度对分布的影响）。
4. [top-k](#gen-topk)：`torch.topk` 取前 $$k$$ 大的 logits，比第 $$k$$ 大还小的全部设成 $$-\infty$$（softmax 后为 0）——把长尾里那些概率 0.001 的词砍掉，避免采到明显的胡话。
5. [`multinomial`](#gen-sample)：按概率抽一个（《[算法工程师的数学（04）：概率入门——语言模型是一个条件分布](/probability-basics-language-model-as-conditional-distribution.html)》的类别分布采样）。
6. [`cat`](#gen-cat)：接到序列末尾，下一轮继续。

{% include anim.html name="nanogpt-model-py-line-by-line-generate-loop-steps" title="generate 自回归循环的逐步演示（缩小为 block_size = 4、prompt 3 个 token、生成 3 个）：裁窗口、整段重算、只取最后位置采样、接到末尾" %}

用 5 个词的 logits $$(2.0, 1.0, 0.5, 0.0, -1.0)$$ 把温度和 top-k 手算一遍。除以温度 $$\tau$$ 再 softmax，第一个词的概率是 $$e^{2/\tau} / \sum_j e^{z_j/\tau}$$：

| 设置 | 5 个词的概率 | 最可能的词的概率 |
|---|---|---:|
| $$\tau = 1$$ | (0.56, 0.21, 0.13, 0.08, 0.03) | 0.56 |
| $$\tau = 0.5$$ | (0.83, 0.11, 0.04, 0.02, 0.00) | 0.83 |
| $$\tau = 2$$ | (0.38, 0.23, 0.18, 0.14, 0.08) | 0.38 |
| $$\tau = 1$$，top-k = 2 | (0.73, 0.27, 0, 0, 0) | 0.73 |

Table: 温度与 top-k 对同一组 logits 的影响

$$\tau = 0.5$$ 等于把 logits 之间的差距放大一倍（$$2.0 - 1.0 = 1$$ 变成 $$4 - 2 = 2$$），概率向最大的那个集中；$$\tau = 2$$ 把差距缩小一半，分布变平。top-k = 2 时，[那一行](#gen-topk)把第 3–5 个 logit 设成 $$-\infty$$，softmax 只在剩下两个之间分配：$$e^2 / (e^2 + e^1) = 0.73$$。`v[:, [-1]]` 是 top-k 里最小的那个值（这里是 1.0），比它小的全部被砍掉。

`@torch.no_grad()` 让整个循环不建计算图（推理没有反向）。`nanogpt_walkthrough.py` 第 5 步用真实 GPT-2 权重跑了三组：

```text title='真实 GPT-2 权重下三组温度 / top-k 的生成结果'
温度 1e-4（≈贪心）    → 'The meaning of life is not the same as the meaning of death.\n\nThe'
温度 1.0 + top_k 50   → 'The meaning of life is as much in the beginning as it is in the end,'
温度 1.5 + top_k 50   → 'The meaning of life is far different of late times: A person who is going through'
```

同一个 prompt，温度越高越"放飞"。

## 九、`from_pretrained`：把 OpenAI 的权重搬进来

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

这一段的意义是**验证前面所有代码是对的**：如果结构与 GPT-2 有任何出入，OpenAI 训好的权重装进来就会输出胡话。

1. [四个尺寸的表](#fp-table)：GPT-2 small / medium / large / xl 只差三个数——层数、头数、宽度；`vocab_size`、`block_size`、`bias` 被[强制](#fp-force)成 checkpoint 的值（50257，不是训练用的 50304）。这张表就是[《Transformer 长什么样》的「GPT-2 small 的 1.24 亿参数」一节](/transformer-architecture-from-a-sentence-to-the-next-token.html#2-gpt-2-small-的-124-亿参数)那个参数量公式的四次代入。
2. [剔掉 `attn.bias`](#fp-strip)：HF 模型的 `state_dict` 里有那个 mask buffer（还有一个 `attn.masked_bias`），nanoGPT 这边走手写路径时也有；它不是权重，比对键的个数前两边都先删掉。走 Flash 路径时 nanoGPT 的 `state_dict` 里本来就没有这个键，这一行什么也不删。
3. [四个要转置的矩阵](#fp-transposed)：OpenAI 原版用 TensorFlow 的 `Conv1D`，权重存成 `[in, out]`；PyTorch `Linear` 是 `[out, in]`。所以 `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj` 四个矩阵要 `.t()` 后再拷；LayerNorm、embedding 不用。
4. [逐键拷贝](#fp-copy)：先 `assert` 形状对得上，再 `copy_` 进当前模型的参数（`with torch.no_grad()` 避免被 Autograd 记录）。`sd = model.state_dict()` 里的张量与模型参数共用存储，所以往 `sd[k]` 里原地写，改的就是 `model` 本身。

> [!NOTE] Java 经验参照：state_dict 是名字到数组的有序 Map
> `state_dict` 可以当成一个 `LinkedHashMap<String, float[]>`：键是属性路径，值是数组的引用而不是副本。`from_pretrained` 做的事就是遍历 HF 那个 Map 的键，在自己的 Map 里按同名键取出数组，再把数值逐个写进去；`sd[k].copy_(...)` 对应 `System.arraycopy`，而不是 `map.put` 换掉引用，后者不会改到模型。

`nanogpt_walkthrough.py` 第 4 步的对拍：对同一句话，nanoGPT 与 HF 的最后一个位置 logits 相对差 $$9 \times 10^{-5}$$，argmax 相同，下一个 token 的前五名 `so / too / a / hungry / the`。这个数字是"写的结构和 OpenAI 的一模一样"的证明。

[`crop_block_size`](#crop) 是配套的"手术"：加载的 GPT-2 上下文是 1024，如果想用更短的上下文微调，把 `wpe` 表切到前 `block_size` 行、mask 也切小——位置表就是一张普通的表，可以切。

## 十、`configure_optimizers` 与 `estimate_mfu`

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

[《算法工程师的工具箱（03）：PyTorch 使用层（上）》](/pytorch-in-use-five-objects-and-a-training-loop.html)说 `weight_decay=0.1` 是"参数别太大"的惩罚。nanoGPT 不是对所有参数一视同仁：[按维度分两组](#opt-groups)——二维以上的（所有矩阵：`c_attn`、`c_proj`、`c_fc`、`wte`、`wpe`）做 decay，一维的（所有 bias、LayerNorm 的 $$\gamma$$、$$\beta$$）不做。理由：decay 是在压"权重的大小"，对矩阵这是正则化；对 LayerNorm 的缩放参数，压向 0 会直接破坏归一化后的尺度，对 bias 也没意义。这是训练 Transformer 的通行做法（HF 的 Trainer 也这么分）。

[fused AdamW](#opt-fused)：PyTorch 2.0 起 `AdamW(fused=True)` 把几十个参数张量的更新合成一个 kernel，避免那一篇说的"100 个参数张量 × 10 个算子 = 1000 次 launch"（[《PyTorch 深度实践（09）：性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）；只在 CUDA 上可用，所以先检查。

### 2. MFU：用了硬件几成算力

MFU（model FLOPs utilization）= 实际达到的 FLOP/s ÷ 硬件峰值。[每 token 的 FLOPs](#mfu-flops) 是 $$6N + 12 L H Q T$$：

- $$6N$$：每个参数在前向做一次乘加（$$2N$$，《[算法工程师的数学（01）：向量、矩阵与形状——一个 token 过一层要算多少](/vectors-matrices-shapes-and-flops.html)》的"一个 token 过整个模型 ≈ $$2N$$"），反向约两倍（$$4N$$），合计 $$6N$$——[《现代 LLM 结构（02）：前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)会把它按 GEMM 逐个算出来；
- $$12 L H Q T$$：attention 里 $$QK^T$$ 与 $$PV$$ 两个矩阵乘**与参数无关**、与上下文长度 $$T$$ 成正比（《[算法工程师的数学（01）：向量、矩阵与形状——一个 token 过一层要算多少](/vectors-matrices-shapes-and-flops.html)》「六、一层 Transformer 有哪些矩阵」表末那一行）：每层每头 $$2 \times 2 \times Q \times T$$ FLOPs 前向，乘 3（含反向）、乘 $$L H$$。

乘上每次迭代处理的 token 数，除以一次迭代的时间，再[除以 A100 的 312 TFLOPS](#mfu-ratio)。GPT-2 small 在 A100 上训到 MFU 约 40% 左右算正常；这个数字是[《手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型》](/nanogpt-train-py-and-training-a-model-that-writes.html)训练时的重要仪表。[《大规模训练工程（01）：训练任务的状态解剖——显存账与 MFU》](/training-state-anatomy-memory-and-mfu.html)讲为什么到不了 100%。

代入 GPT-2 small 算一遍（`get_num_params()` 给的 $$N = 123.65$$M，$$L = H = 12$$、$$Q = 64$$、$$T = 1024$$）：

| 项 | 算式 | 每 token FLOPs |
|---|---|---:|
| 与参数有关 | $$6N = 6 \times 123.65\text{M}$$ | 742M |
| attention 打分与加权 | $$12 \times 12 \times 12 \times 64 \times 1024$$ | 113M |
| 合计 | | 855M |

Table: GPT-2 small 每个 token 一次前向加反向的 FLOPs

《手搓 GPT（下）》里 `train.py` 的默认配置每次迭代处理 491,520 个 token，一次迭代就是 $$855\text{M} \times 491{,}520 \approx 4.2 \times 10^{14}$$ FLOPs。这些计算全放在一张 A100 上、跑满 312 TFLOP/s 也要 1.35 秒；如果实测一次迭代 3.4 秒，MFU 就是 $$1.35 / 3.4 \approx 40\%$$。

## 十一、名字对照：nanoGPT、HuggingFace GPT-2、Llama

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

最后一列已经把 Llama 相对 GPT-2 的改动全列出来了——**只有五处**：

1. LayerNorm → **RMSNorm**（不减均值，省一次运算）；
2. 位置表 → **RoPE**（[《现代 LLM 结构（03）：位置编码与外推》](/positional-encoding-and-long-context.html)）；
3. GELU 两矩阵 FFN → **SwiGLU 三矩阵**（gate / up / down，[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)讲 14336 怎么来的）；
4. K、V 投影变窄 → **GQA**（多个 Q 头共用一组 K、V，[《现代 LLM 结构（04）：Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)）；
5. **去掉所有 bias**，lm_head 不再与 embedding 共享。

其余——残差流、pre-norm、causal mask、softmax、多头拆合、$$1/\sqrt{d_h}$$——一行没变。所以本篇的 330 行读懂了，`modeling_llama.py` 就只剩五个局部改动要看，这正是[《现代 LLM 结构（01）：从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)的内容。

## 十二、本文小结

- nanoGPT `model.py` 330 行、6 个类；结构本身（`LayerNorm` + `CausalSelfAttention` + `MLP` + `Block`）不到 90 行，`GPT` 类的大部分是周边：加载权重、优化器、MFU、生成。
- **attention 的实现细节**：Q、K、V 合成一个 $$d \to 3d$$ 的 `c_attn` 一次算完再 `split`；`view` + `transpose` 把头换到第 1 维以便批量矩阵乘；有 `scaled_dot_product_attention` 就走融合 kernel，否则手写五行（打分、缩放、mask、softmax、加权）；拼回去要 `contiguous()`；mask 叫 `bias` 是为了和 checkpoint 键名一致。
- **`GPT.__init__`** 用 `ModuleDict` 让键名与 HF 一致；`wte.weight = lm_head.weight` 共享权重省 31% 参数；所有权重 $$\mathcal N(0, 0.02^2)$$，写回残差流的 `c_proj` 再除 $$\sqrt{2L}$$ 让 $$2L$$ 次相加后方差不涨。
- **`forward`** 传 `targets` 时对全部位置算 lm_head 与交叉熵（训练），不传时只算最后一个位置（推理，省 99.9% 的 lm_head 计算）。
- **`generate`**：裁到 `block_size` → 前向 → 除温度 → top-k 砍长尾 → 按概率抽 → 接上；每步重算整段，**没有 KV cache**（教学取舍）。
- **`from_pretrained`** 按名字逐键拷贝 HF 权重，四个来自 `Conv1D` 的矩阵要转置；对拍相对差 $$9 \times 10^{-5}$$——结构正确的证明。
- **`configure_optimizers`** 只对二维以上参数做 weight decay；**`estimate_mfu`** 用 $$6N + 12LHQT$$ 算每 token FLOPs。
- Llama 相对 GPT-2 只改了五处：RMSNorm、RoPE、SwiGLU、GQA、去 bias。

配套：`nanogpt_model.py`、`nanogpt_walkthrough.py` 与 `expected/nanogpt_walkthrough.txt`（[ai-learning-labs/transformer-and-llm](https://github.com/arganzheng/ai-learning-labs/tree/main/transformer-and-llm)）。

模型有了，还差数据、训练循环和一次实际的训练。[《手搓 GPT（下）：nanoGPT train.py 与训一个会续写的模型》](/nanogpt-train-py-and-training-a-model-that-writes.html)把 336 行的训练脚本也逐块过一遍，然后在一台 MacBook 上用莎士比亚全集训 2000 步（7 分钟），看它从乱码到能写出像样的台词；再把层数改成 2 和 8 各跑一次——"改结构"的第一次体验。

## 十三、自测

1. `c_attn` 的输出形状是 `[B, T, 3d]`，`split(self.n_embd, dim=2)` 之后 `q`、`k`、`v` 各是什么形状？如果改用三个独立的 `nn.Linear(d, d)`，数学结果会变吗？

   <details markdown="1"><summary>答案</summary>

   各是 `[B, T, d]`。不会变——一个 $$d \times 3d$$ 的矩阵横着切成三个 $$d \times d$$ 就是 $$W_Q, W_K, W_V$$；合并只是为了一次 GEMM 更快。见[第三章第 1 节](#1-三个投影合成一个矩阵)。
   </details>

2. 为什么 `y.transpose(1, 2).view(B, T, C)` 会报错，中间必须加 `.contiguous()`？

   <details markdown="1"><summary>答案</summary>

   `transpose` 只交换 stride、不搬数据，之后的张量在内存里不连续；`view` 要求能用一组 stride 描述目标形状，不连续时做不到。`contiguous()` 按逻辑顺序拷贝一份连续的。[《PyTorch 深度实践》的《Tensor 与内存布局》第五章「Transpose、Permute 与 View」](/pytorch-tensor-and-memory-layout.html#五transposepermute-与-view)的例子，见[第三章第 4 节](#4-拼回去)。
   </details>

3. `_init_weights` 已经把所有 Linear 初始化为 $$\mathcal N(0, 0.02^2)$$，为什么还要对 `c_proj.weight` 单独用 $$0.02/\sqrt{2L}$$？

   <details markdown="1"><summary>答案</summary>

   `c_proj` 是每个子层写回残差流的矩阵；$$L$$ 层共 $$2L$$ 个子层往残差流里加东西，若每份方差相同，残差流方差随 $$2L$$ 线性增长；每份标准差除以 $$\sqrt{2L}$$ 后总方差不涨。见[第六章第 3 节](#3-两种初始化)。
   </details>

4. 推理时 `forward` 为什么只对 `x[:, [-1], :]` 算 lm_head？省了多少？

   <details markdown="1"><summary>答案</summary>

   生成下一个 token 只需要最后一个位置的分布；lm_head 是 $$d \times V$$ 的大矩阵，$$T = 1024$$ 时全算是 79 GFLOPs，只算一个位置是 1/1024。见[第七章](#七forward训练分支与推理分支)。
   </details>

5. `from_pretrained` 里哪四个权重要转置？为什么 LayerNorm 和 embedding 不用？

   <details markdown="1"><summary>答案</summary>

   `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj`——OpenAI 用 `Conv1D` 存成 `[in, out]`，PyTorch `Linear` 是 `[out, in]`。LayerNorm 是一维向量、embedding 两边都是 `[V, d]`，形状一致直接拷。见[第九章](#九from_pretrained把-openai-的权重搬进来)。
   </details>

6. nanoGPT 的 `generate` 生成 500 个 token 时，第 500 步前向了多少个位置？加上 KV cache 后是多少？

   <details markdown="1"><summary>答案</summary>

   prompt 长度 + 499 个——每步重算整段（[《一个 token 的旅程》的「朴素做法在浪费什么」一节](/transformer-token-journey-training-and-inference.html#51-朴素做法在浪费什么)）；有 cache 只算 1 个。nanoGPT 有意省掉 cache 换取代码简单。见[第八章](#八generate温度top-k采样)。
   </details>

7. 两个词的 logits 是 $$(1, 0)$$。温度 1 与温度 0.5 时，第一个词被抽中的概率各是多少？

   <details markdown="1"><summary>答案</summary>

   温度 1：$$e^1 / (e^1 + e^0) = 2.72 / 3.72 = 0.73$$。温度 0.5：logits 变成 $$(2, 0)$$，$$e^2 / (e^2 + 1) = 7.39 / 8.39 = 0.88$$。温度越低，差距越被放大。见[第八章](#八generate温度top-k采样)。
   </details>

8. 把 GPT-2 small 加深到 $$L = 24$$ 层，`c_proj.weight` 初始化的标准差是多少？不做这一步缩放，残差流上 $$2L$$ 份写回加完，标准差是一份的几倍？

   <details markdown="1"><summary>答案</summary>

   $$0.02 / \sqrt{48} \approx 0.0029$$。不缩放时 48 份独立量相加，方差是 48 倍，标准差是 $$\sqrt{48} \approx 6.9$$ 倍。见[第六章第 3 节](#3-两种初始化)。
   </details>

[^q0]: 最少四个类、不到 90 行：`LayerNorm`（可选 bias）、`CausalSelfAttention`（`c_attn` 一次算出 Q/K/V → `view`/`transpose` 拆头 → 打分、缩放、mask、softmax、加权 → 拼回 → `c_proj`）、`MLP`（$$d \to 4d \to$$ GELU $$\to d$$）、`Block`（pre-norm + 两次残差）；`GPT` 把 `wte`、`wpe`、$$L$$ 个 `Block`、`ln_f`、`lm_head` 拼起来，共享 `wte` 与 `lm_head` 的权重，`forward` 的训练分支对全部位置算交叉熵、推理分支只算最后一个位置。其余是周边：`generate`（温度 / top-k / 采样）、`from_pretrained`（按键名拷 HF 权重、四个矩阵转置）、`configure_optimizers`（二维参数才 decay）、`estimate_mfu`（$$6N + 12LHQT$$）。详见[第三](#三causalselfattention48-行装下一整个-attention-子层)、[六](#六gpt__init__拼结构共享权重两种初始化)、[七章](#七forward训练分支与推理分支)。
