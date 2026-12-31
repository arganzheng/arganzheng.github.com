---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（04）：冻结模块放在哪——文本编码器、VAE 与冻结的 ViT"
subtitle: "Where Frozen Modules Live: Text Encoders, VAEs and Frozen ViTs"
date: 2026-08-11
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文引用 torchtitan v0.5.0、Megatron-Bridge v0.8.0（Megatron Core 0.21.0）、diffusers v0.44.0 与 PyTorch v2.16.0。Megatron-Bridge 的独立仓库在 2026-12-21 转为只读，v0.8.0 是最后一个版本，后续开发并入 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)。带着它的 Megatron-LM 正式版还没有发布，FLUX 与 Wan 的代码也还没搬过去，所以本文仍用 v0.8.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

LLM 训练里，模型的每一个参数都在训练：混合精度加 Adam，每个参数在卡上要 16 到 18 字节，每个 token 过一个参数要 6 次浮点运算（前向 2 次、反向 4 次），[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的整本显存账都建在这个前提上。多模态与生成模型的训练打破了它：模型里有一大块参数**只做前向、从不更新**。

- 文生图的 FLUX.1-dev：训练的是 11.9B 的 [DiT](# "tip: Diffusion Transformer，用 Transformer 做去噪网络的扩散模型主干。")，[T5-XXL](# "tip: Google 的 T5 v1.1 XXL，这里只用它的编码器部分（24 层、宽 4096），把 prompt 编码成 512 × 4096 的序列。") 文本编码器（4.76B）、[CLIP](# "tip: OpenAI 的 CLIP ViT-L/14，这里只用它的文本编码器（12 层、宽 768），输出一个 768 维的池化向量。") 文本编码器（0.12B）和 [VAE](# "tip: Variational Autoencoder，变分自编码器：训练时用编码器把图像压成 latent，生成时用解码器还原。")（0.08B）都冻结，它们每步只负责把文本和图像变成 DiT 的输入；
- [VLM](# "tip: Vision-Language Model，视觉语言模型：视觉编码器 + 投影层 + LLM。") 的 Qwen3-VL-8B：第一阶段冻结视觉编码器（0.41B）和语言模型（8.19B），只训连接两者的 merger（0.16B），冻结的部分反而占了 98%；
- LoRA 微调：FLUX.1-dev 的 11.9B 主干整个冻结，只训插在每一层里的小矩阵（r = 16 时约 0.45 亿参数）。

贯穿全篇的例子是 torchtitan v0.5.0 的 `flux_dev` 默认配置：8 张 H100 用 [FSDP](# "tip: Fully Sharded Data Parallel，完全分片数据并行：参数、梯度、优化器状态都按卡切开，用到某层时再 all-gather 收齐。")（分片度 8）训 FLUX.1-dev，图像 256²，每卡每步 32 个样本，T5 文本 512 个 token，全量激活重算。第七章换成 Megatron-Bridge v0.8.0 的 Qwen3-VL-8B 预训练配方，看冻结发生在模型内部时的情形。本文的核心问题是：

> **8 张 H100 用 FSDP 训 FLUX，冻结的 T5-XXL 放在哪最合算，各种放法占多少显存、每步多花多少时间？[^q0] 冻结的模块在训练模块之前、之后，或者像 LoRA 那样与训练参数交错，反向各走多远？[^q1]**

> **冻结的模块不进优化器、不产生梯度，账上只剩三项：权重占的显存、每步前向的时间、分片或 offload 时搬运权重的字节。几种放法就是在这三项、网络与存储之间挪；冻结的位置决定的则是另一件事——反向要不要穿过它。**

## 一、总览

冻结模块有两类：

- **在模型外面**，只给它产生输入：T5、CLIP、VAE 编码器。它们不进反向，要定的是**放在哪**；
- **在模型里面**：Qwen3-VL 冻结的 [ViT](# "tip: Vision Transformer，把图像切成 patch 当 token 的 Transformer 视觉编码器。") 与语言模型、LoRA 的主干。它们跟着模型一起切分，要看的是**反向走多远**。

第二、三章讲两类共有的：账上剩什么，`requires_grad` 一个开关在源码里改了什么。第四到六章讲外面的，第七章讲里面的，第八章讲两类都要定的精度。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：从冻结模块的账，到外面的放在哪、里面的反向走多远
flowchart TB
    C2["<b>冻结模块的账（第二章）</b><br/>• 只剩权重 2 字节和前向，没有梯度与优化器状态<br/>• 三种位置：在训练模块之前、之后、与训练参数交错（LoRA）<br/>• 位置决定反向要不要穿过它"]
    C3["<b>冻结在源码里改了什么（第三章）</b><br/>• requires_grad 决定建不建图、存不存激活<br/>• Megatron 的梯度 buffer、优化器、冻结线性层都读它<br/>• 漏关一个不报错：torchtitan 的 VAE 多存约 15 GiB"]
    subgraph OUT["模型外面的冻结模块：放在哪（第四至六章）"]
        direction TB
        C4["<b>五种放法（第四章）</b><br/>• 每卡一份、FSDP 分片、CPU offload<br/>• 单独的编码集群、预先算好<br/>• 搬运藏得住的条件：每卡每步 token 数 T > η·峰值 / 带宽"]
        C5["<b>一步的峰值在哪，怎样选（第五章）</b><br/>• 两个高点：VAE 编码时、DiT 反向开始时<br/>• 编码器到几十 GiB 之后，每卡一份就不能选了"]
        C6["<b>torchtitan 的选择（第六章）</b><br/>• T5 按 block 分片，CLIP 不分片<br/>• 根不重新分片，offload 开关连着 DiT"]
        C4 -- "各省多少，放回整张卡里看" --> C5
        C5 -- "一个框架怎样取舍" --> C6
    end
    C7["<b>模型里面的冻结模块：反向走多远（第七章）</b><br/>• Qwen3-VL 第一阶段：ViT 不进反向，语言模型要穿过<br/>• 省参数侧，不省激活侧：TP、PP 的通信照旧<br/>• LoRA：每层都要穿过；配合重算时，梯度可能静默消失"]
    C8["<b>冻结模块的精度（第八章）</b><br/>• 编码误差是固定的偏移，训多少步都平均不掉<br/>• 训练与推理的编码要一致"]
    C9["<b>三个框架的对照（第九章）</b><br/>• torchtitan、Megatron-Bridge、diffusers"]
    C2 -- "谁来告诉框架它是冻结的" --> C3
    C3 -- "外面的：不进反向" --> OUT
    OUT -- "里面的：跟着模型切分" --> C7
    C7 -- "两类都要定精度" --> C8
    C8 -- "各框架怎样做" --> C9
    classDef both fill:#e8f5e9,stroke:#2e7d32;
    classDef outside fill:#fff3e0,stroke:#b45309;
    classDef inside fill:#e3f2fd,stroke:#1565c0;
    classDef cmp fill:#f5f5f5,stroke:#616161;
    class C2,C3,C8 both;
    class C4,C5,C6 outside;
    class C7 inside;
    class C9 cmp;
```

五种放法的账先放在这里（T5-XXL，每卡数字，按公式估算，推导在第四章）：

| 放法 | T5 常驻显存 | 每步搬运 | 每步编码时间 | 代价落在哪 |
|---|---:|---|---:|---|
| 每卡一份 | 8.87 GiB | 无 | 0.39 s | 显存 |
| FSDP 分片（torchtitan 默认） | 1.35 GiB | NVLink all-gather 8.1 GB，藏在计算后面 | 0.39 s | 通信，几乎免费 |
| FSDP + CPU offload | 0.25 GiB | 另加 PCIe H2D 1.2 GB | 0.39 s | 主机内存 1.2 GB / 卡 |
| 单独的编码集群 | 0 | 每步从网络收 129 MiB 编码结果 | 0（在别的卡上算） | 另一组卡：约 1 张供 7.6 张训练卡 |
| 预先算好 | 0 | 每步从存储多读 129 MiB | 0 | 存储与数据增强 |

Table: T5-XXL 五种放法的每卡账（torchtitan flux_dev 默认配置）

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 冻结模块的账 | LLM 训练里每个参数都在训练<br/>冻结参数的三种位置<br/>torchtitan 训 FLUX 的一步 |
| 三 | 冻结在源码里改了什么 | `requires_grad` 与 autograd<br/>Megatron 的三处<br/>Qwen3-VL 的 `freeze()`<br/>torchtitan 的 VAE 漏关梯度 |
| 四 | 五种放法 | 每卡一份<br/>FSDP 分片与藏得住的条件<br/>CPU offload<br/>单独的编码集群<br/>预先算好 |
| 五 | 峰值与选择 | 一步的两个高点<br/>编码器变大以后<br/>怎样选 |
| 六 | torchtitan 怎样放编码器 | 按 block 分片 T5<br/>CLIP 不分片的账<br/>根不重新分片<br/>offload 开关连着 DiT<br/>怎样验证 |
| 七 | 反向走多远 | Qwen3-VL 第一阶段<br/>四种冻结组合<br/>省不掉的通信<br/>LoRA，以及它与重算的坑 |
| 八 | 冻结模块的精度 | 三个框架的编码精度<br/>编码误差不会被平均掉<br/>精度的代价随放法变 |
| 九 | 三个框架的对照 | 放法、开关、精度、LoRA |
| 十 | 本文小结 |  |
| 十一 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、冻结模块的账：只剩权重与前向

### 1. LLM 训练里每个参数都在训练

LLM 训练的账只需要最小集（推导在[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)）：

- **显存**：bf16 权重 2 字节，梯度 2 或 4 字节，fp32 主参数 4 字节，Adam 的两个矩 8 字节，合计 16 或 18 字节 / 参数；FSDP 或分布式优化器把后几项分到各卡；
- **算量**：每个 token 过一个参数，前向 2 FLOP，反向 4 FLOP（对输入的梯度 dgrad 与对权重的梯度 wgrad 各 2），合计 6；
- **激活**：前向为反向保存的中间结果，随 token 数线性增长，用激活重算换时间。

这三项对模型里每个参数都成立，所以 LLM 训练里没有「放法」这个问题：所有参数都按同一种方式切分。

### 2. 冻结参数的账看位置：之前、之后、交错

冻结的参数没有梯度、没有主参数、不进优化器，账上只剩 bf16 权重。它要不要进反向，看它和训练的参数谁在前：

| 参数 | 每参数显存 | 每 token FLOPs | 为反向保存激活 | 例子 |
|---|---:|---:|---|---|
| 训练的参数 | 16–18 字节 | 6（前向 2 + dgrad 2 + wgrad 2） | 是 | FLUX 的 DiT、Qwen3-VL 的 merger |
| 冻结，在训练模块**之前** | 2 字节 | 2（只有前向） | 否 | T5、CLIP、VAE 编码器、Qwen3-VL 第一阶段的 ViT |
| 冻结，在训练模块**之后** | 2 字节 | 4（前向 + dgrad） | 是，冻结线性层的输入可以不存 | Qwen3-VL 第一阶段的语言模型 |
| 冻结，与训练参数**交错** | 2 字节 | 4（前向 + dgrad） | 是，输入也要存 | LoRA 的主干 |

Table: 训练参数与三种位置的冻结参数的每参数账

**说明**：

1. **在之前的冻结模块，只付前向。**它的输出是训练模块的输入，梯度传到训练模块的第一层就停了，没有任何东西需要它的梯度。第四到六章的文本编码器与 VAE 就是这种。
2. **在之后的冻结模块，要付前向与 dgrad。**loss 在它后面，训练模块的梯度必须穿过它才能传回来；它省下的只是 wgrad 与优化器状态。
3. **交错的主干也要付 dgrad。**LoRA 在每一层插两个训练的小矩阵，梯度要一直传到第一层的那两个，中间冻结的权重一层也绕不过去。
4. **冻结模块的 2 字节没有被任何并行方式自动分掉。**[DDP](# "tip: Distributed Data Parallel，数据并行：每卡一份完整模型，反向后对梯度做 all-reduce。") 下每卡一份，FSDP 只分被 `fully_shard` 包过的模块；冻结的编码器要不要分、怎样分，是训练代码自己决定的事。

### 3. torchtitan 训 FLUX 的一步：三个编码器各占多少

torchtitan 的 FLUX 训练把 T5、CLIP、VAE 都放在训练卡上，每一步先编码、再加噪、再训练（源码见[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)与[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)）。每步现算换来的是数据管线最简单：数据加载只解码、裁剪、分词，随机裁剪与 [CFG](# "tip: Classifier-Free Guidance，无分类器引导：训练时以一定概率把文本条件换成空文本，让模型同时学会有条件与无条件的预测。") 置空每轮都重新抽。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torchtitan 训 FLUX.1-dev 的一步：三个冻结编码器每步现算，DiT 前向、反向与优化器更新（每卡数字）
flowchart TB
    D["<b>数据加载（CPU）</b><br/>• 解码、缩放、随机裁剪成 256²<br/>• T5 与 CLIP 各以 0.447 的概率换成空文本"]
    E1["<b>CLIP 文本编码器</b><br/>• 0.12B，每卡一份<br/>• 0.4 TFLOPs，约 1 ms"]
    E2["<b>T5-XXL 编码器</b><br/>• 4.76B，按 block 用 FSDP 分片<br/>• 155 TFLOPs，约 0.39 s"]
    E3["<b>VAE 编码器</b><br/>• 34M，每卡一份<br/>• 8.7 TFLOPs，约 0.04 s"]
    N["<b>加噪与打包（no_grad）</b><br/>• latents = (1 − σ)·x + σ·noise<br/>• 目标 noise − x"]
    T["<b>DiT 前向与反向</b><br/>• 11.9B，FSDP 分片，全量重算<br/>• 1321 TFLOPs，约 3.34 s"]
    O["<b>优化器更新</b><br/>只更新 DiT 的参数"]
    D -- "token" --> E1
    D -- "token" --> E2
    D -- "像素" --> E3
    E1 -- "池化向量 [32, 768]" --> T
    E2 -- "序列 [32, 512, 4096]" --> T
    E3 -- "latent [32, 16, 32, 32]" --> N
    N --> T
    T --> O
    classDef frozen fill:#eceff1,stroke:#607d8b
    classDef train fill:#e8f5e9,stroke:#2e7d32
    class E1,E2,E3 frozen
    class T,O train
```

每卡每步的账（H100 bf16 dense 峰值 989 TFLOPS，主干与文本编码器的 [MFU](# "tip: Model FLOPs Utilization，模型 FLOPs 利用率：实际有效 FLOPs ÷ 峰值 FLOPs。") 按 0.4、VAE 按 0.2 估算，与[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)同口径）：

| 模块 | 参数 | bf16 权重 | 每样本前向 | 每卡每步（32 样本） | 时间 |
|---|---:|---:|---:|---:|---:|
| T5-XXL 编码器 | 4.76B | 8.87 GiB | 4.84 TFLOPs | 155 TFLOPs | 0.39 s |
| CLIP-L 文本编码器 | 0.12B | 0.23 GiB | 0.01 TFLOPs | 0.4 TFLOPs | 约 1 ms |
| VAE（编码器 34M + 解码器） | 0.08B | 0.16 GiB | 0.27 TFLOPs | 8.7 TFLOPs | 0.04 s |
| DiT（训练，全量重算 = 4 次前向） | 11.9B | — | 10.3 TFLOPs | 1321 TFLOPs | 3.34 s |

Table: torchtitan flux_dev 一步里三个冻结模块与 DiT 的账（每卡，按公式估算）

**说明**：

1. **256² 时文本比图像贵。**一张 256² 的图只有 256 个图像 token，T5 却要编码 512 个 token。默认配置开了全量激活重算，主干按 4 次前向计，冻结编码约占一步时间的 12%（0.44 s ÷ 3.78 s）。换到 1024²，图像 token 涨到 4096，编码的算力不到 5%。
2. **T5 是三个冻结模块里唯一值得讨论放法的。**它的权重是另外两个合计的 23 倍，算量是 17 倍；第四到六章的「放法」基本是在说 T5。
3. **CFG 置空让 44.7% 的 T5 编码算的都是同一个空字符串。**空文本的编码每次都一样，可以缓存一份直接拼进 batch，省下近一半的 T5 前向；torchtitan 没有这样做，但这是现算方案里最便宜的一项优化。

### 4. 小结

1. **冻结参数每个只占 2 字节，没有梯度与优化器状态**；在训练模块之前只付前向，在之后或与训练参数交错时还要付 dgrad。
2. **torchtitan 的 FLUX 训练每步现算三个冻结模块**，三者在 256² 时约占一步时间的 12%，T5 占其中九成；它的权重 8.87 GiB，是唯一值得讨论放法的。

## 三、冻结在源码里改了什么

> **冻结一个模块，在源码里改了哪几处？[^q2]**

### 1. requires_grad 是唯一的开关

PyTorch 里冻结就是把参数的 `requires_grad` 设成 `False`。autograd 按两条规则处理：

1. **一个算子的输入里没有任何张量需要梯度，就不建图**：输出没有 `grad_fn`，算子也不为反向保存任何东西；
2. **建了图，也只保存会用到的输入**：生成的反向代码按 `should_compute_output` 判断，比如矩阵乘 $$Y = XW$$ 里，$$X$$ 只在算 $$W$$ 的梯度（wgrad）时用到，$$W$$ 不需要梯度时就不保存 $$X$$。

```python title="tools/autograd/gen_variable_type.py：guard_for 的注释（PyTorch v2.16.0，节选）"
# We don't want to save tensors if we know that they will never be used
# when computing the derivative, so we add guards to those statements
def guard_for(arg: SavedAttribute) -> str | None:
```

用一个三层的小例子看两条规则：

![冻结在训练模块之前与之后：各层建不建图、存什么、反向算什么](/img/in-post/frozen-encoders-placement-and-precompute-requires-grad.svg)

写成代码：

```python title="冻结在训练模块之前与之后（示意）"
W1 = torch.randn(4, 4)                        # 冻结，在训练的 W2 之前
W2 = torch.randn(4, 4, requires_grad=True)    # 训练
W3 = torch.randn(4, 4)                        # 冻结，在 W2 之后
x = torch.randn(2, 4)
# !ref before
h = torch.relu(x @ W1)
# !ref train
y = h @ W2
# !ref after
z = torch.relu(y @ W3)    # 建图（y 要梯度）；为算 y 的梯度，保存 W3 与 relu 的输出，不保存 y
z.sum().backward()        # 梯度从 z 穿过 W3 到 W2，停在 h
```

**说明**：

- [第 5 行](#before)是第四到六章的文本编码器：输入与参数都不要梯度，不建图（`h.grad_fn` 为 `None`），什么都不存，反向不会到这里；
- [第 6 行](#train)是训练模块：照常建图，为算 `W2` 的梯度保存 `h`；
- [第 7 行](#after)是第七章的冻结语言模型：要建图、要保存算 dgrad 用到的东西（`W3` 与非线性层的输入或输出），省下的只是算 wgrad 用的输入 `y`。

### 2. Megatron 有三处读 `requires_grad`

PyTorch 的规则只管 autograd。Megatron-Core 另有三处各自再读一遍，决定给哪些参数分配状态：

| 谁读 | 什么时候读 | 参数冻结时 |
|---|---|---|
| DDP（`DistributedDataParallel.__init__`） | 构造时 | 不分配梯度 buffer，每参数省 2 或 4 字节；不参加梯度 reduce |
| 优化器（`_get_param_groups`） | 构造时 | 不进参数组，每参数省 12 字节（fp32 主参数与 Adam 两个矩） |
| 线性层（`ColumnParallelLinear` 等） | 每次前向 | 换成 `LinearWithFrozenWeight`，不存输入、不算 wgrad |

Table: Megatron-Core 里读 requires_grad 的三处

前两处都是同一个判断，在收集参数时跳过：

```python title="megatron/core/distributed/distributed_data_parallel.py：DistributedDataParallel.__init__（Megatron Core 0.21.0，节选）"
# Collect all trainable parameters.
param_to_name = {}
self.params_with_grad = []
all_params = []
for name, param in self.module.named_parameters():
    # !ref ddp-skip +1
    if not param.requires_grad:
        continue
    self.params_with_grad.append(param)
    param.grad_added_to_main_grad = False
    param_to_name[param] = name
    all_params.append(param)
```

```python title="megatron/core/optimizer/__init__.py：_get_param_groups（Megatron Core 0.21.0，节选）"
for model_chunk in model_chunks:
    for name, param in model_chunk.named_parameters():
        # !ref opt-skip +1
        if not param.requires_grad:
            continue
```

第三处换掉整个算子：

```python title="megatron/core/tensor_parallel/layers.py：ColumnParallelLinear._forward_impl 与 LinearWithFrozenWeight（Megatron Core 0.21.0，节选）"
def _forward_impl(self, input, weight, *args, **kwargs):
    # !ref frozen-dispatch +1
    if not weight.requires_grad:
        return linear_with_frozen_weight(input, weight, *args, **kwargs)
    else:
        return linear_with_grad_accumulation_and_async_allreduce(
            input, weight, *args, **kwargs
        )

class LinearWithFrozenWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, allreduce_dgrad, tp_group, output_dtype):
        # !ref frozen-save
        ctx.save_for_backward(weight)
        ctx.allreduce_dgrad = allreduce_dgrad
        ctx.tp_group = tp_group
        ctx.input_dtype = input.dtype
        return _linear_forward(input, weight, bias, output_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (weight,) = ctx.saved_tensors
        grad_output = grad_output.to(ctx.input_dtype)
        # 省略：输入超过两维时先合并前面的维度再乘
        # !ref frozen-dgrad
        grad_input = grad_output.matmul(weight)
        # !ref frozen-ar +1
        if ctx.allreduce_dgrad:
            torch.distributed.all_reduce(grad_input, group=ctx.tp_group)
        return grad_input, None, None, None, None, None
```

**说明**：

1. **DDP 的梯度 buffer 只装可训练参数**（[DDP 的跳过](#ddp-skip)）。`_ParamAndGradBuffer` 按这里收集的参数分配连续的梯度内存（`grad_reduce_in_fp32=True` 时每参数 4 字节），梯度累加 hook 也只挂在这些参数上；冻结参数没有 `main_grad`，反向结束后的梯度 reduce 也不包括它们。
2. **优化器参数组只收可训练参数**（[优化器的跳过](#opt-skip)）。分布式优化器的 fp32 主参数与 Adam 两个矩只为参数组里的参数分配，每参数 12 字节，按 DP 分片。
3. **冻结的线性层换一个 autograd Function**（[分派](#frozen-dispatch)）：`LinearWithFrozenWeight` 只保存权重（[只存权重](#frozen-save)），反向只算 dgrad（[只算 dgrad](#frozen-dgrad)），省掉的正是上一节规则 2 说的 wgrad 与它要用的输入；但张量并行下 dgrad 的 all-reduce 照做（[照样 all-reduce](#frozen-ar)）。
4. **冻结要在包 DDP 之前。**DDP 与优化器在构造时就把 buffer 和参数组定下了，训练到一半把某个模块的 `requires_grad` 改回 `True`，它既不会有梯度 buffer，也不会被优化器更新。换阶段（比如从只训 merger 到全量训练）要从 checkpoint 重新构建模型、DDP 与优化器。

Qwen3-VL 语言模型的 Transformer 层用的是 Transformer Engine 的线性层（层规格 `get_gpt_layer_with_transformer_engine_spec`），冻结权重怎样处理在 Transformer Engine 里，不在本文钉的版本范围内；`lm_head`（`output_layer`）是上面这个 Megatron 的 `ColumnParallelLinear`。所以第七章记账时，语言模型的激活按与全量训练相同计，是一个上限。

### 3. Qwen3-VL 的 freeze()

Megatron-Bridge 的 Qwen3-VL 把三个冻结开关放在模型的 provider 上，`provide()` 建好模型后立刻调用 `freeze`，之后 `provide_distributed_model` 才包 DDP，顺序正好满足上一节第 4 条：

```python title="src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py：Qwen3VLModel.freeze（v0.8.0，节选）"
modules = []
if freeze_language_model and self.language_model is not None:
    modules.append(self.language_model)
if freeze_vision_model and self.vision_model is not None:
    modules.append(self.vision_model)
if freeze_vision_projection and self.vision_model is not None:
    modules.append(self.vision_model.decoder.deepstack_merger_list)
    modules.append(self.vision_model.merger)

for module in modules:
    for param in module.parameters():
        param.requires_grad = False

# !ref unfreeze-merger +5
if freeze_vision_model and not freeze_vision_projection:
    if self.vision_model is not None:
        for param in self.vision_model.decoder.deepstack_merger_list.parameters():
            param.requires_grad = True
        for param in self.vision_model.merger.parameters():
            param.requires_grad = True
```

**说明**：

- merger 与 deepstack merger 在代码结构上是 `vision_model` 的子模块，冻结 `vision_model` 会把它们一起冻结；[第 14 到 19 行](#unfreeze-merger)在「冻结视觉、不冻结投影」时把它们设回 `True`；
- 「投影」不只是一个 merger：Qwen3-VL 还有 3 个 deepstack merger，把 ViT 第 8、16、24 块的输出也投影到语言模型的宽度。4 个合计 1.6 亿参数（每个 4608 → 4608 → 4096 的两层 MLP，约 4010 万）；
- 预训练配方 `qwen3_vl_8b_pretrain_4gpu_h100_bf16_mock_config` 设 `freeze_language_model=True`、`freeze_vision_model=True`、`freeze_vision_projection=False`（[TP](# "tip: tensor parallelism，张量并行：把一层的权重矩阵按行或列切到几张卡上，每层前向、反向各有集合通信。") 4，4 卡）；[SFT](# "tip: Supervised Fine-Tuning，有监督微调。") 配方三个都是 `False`。30B-A3B 的 [MoE](# "tip: Mixture of Experts，混合专家：每个 token 只激活部分 FFN 专家。") provider 默认就是第一阶段的这组值。

### 4. 漏关一个开关：torchtitan 的 VAE 编码

回到 torchtitan 训 FLUX。T5 与 CLIP 在 `FluxEmbedder` 里显式冻结：

```python title="torchtitan/models/flux/hf_embedder.py：FluxEmbedder.__init__（v0.5.0，节选）"
self.hf_module = self.hf_module.eval().requires_grad_(False)
```

VAE 由 `load_ae` 加载，只做了 `load_state_dict(..., assign=True)` 与 `.to(dtype)`，没有 `requires_grad_(False)`；`preprocess_data` 又不在 `torch.no_grad()` 里。按上面的规则 1，VAE 的参数需要梯度，`autoencoder.encode(images)` 会建图，并为反向保存每个卷积、GroupNorm 与 swish 的输入。

这张图永远用不上：latent 进 DiT 之前经过的加噪在 `no_grad` 里，loss 与它不连通。它只挂在 `preprocess_inputs` 的局部变量 `image_encodings` 上，函数一返回就整个释放。所以多存的激活是一个**瞬时尖峰**：

![一步里显存随时间的变化：VAE 没关梯度时多出的尖峰](/img/in-post/frozen-encoders-placement-and-precompute-vae-spike.svg)

编码那一刻，VAE 保存的激活约 15.5 GiB，而 DiT 的激活还是 0；等 DiT 反向开始、自己的激活涨到约 10.4 GiB 时，VAE 那份早已释放。

**15.5 GiB 是怎样算的**：按 FLUX VAE 编码器的结构（通道 128 / 256 / 512 / 512，每级 2 个残差块）逐层累加 autograd 要保存的张量，同一块存储只算一次，256² 时每个样本约 497 MiB（bf16），32 个样本约 15.5 GiB。上游修复 PR 的作者在 CPU 上用 `saved_tensors_hooks` 数过，每张图约 560 MiB，32 张 17.5 GiB，量级一致。

**对整步峰值的影响没有 15 GiB 那么大**。编码那一刻 DiT 只有参数与 Adam 状态，没有激活，两个高点一高一低：33.9 对 30.8 GiB（每一项的来历见第五章）。给 VAE 关掉梯度，峰值降约 3 GiB。这两个数都是估算，本文没有在 GPU 上实测。修法是两行之一：

```python title="修法（示意）：给 VAE 关掉梯度，或把编码放进 no_grad"
self.autoencoder.requires_grad_(False)          # 在 FluxTrainer.__init__ 里 load_ae 之后

with torch.no_grad():                            # 或者在 FluxModel.preprocess_inputs 里
    input_dict = preprocess_data(...)
```

上游已经在主干上给 `load_ae` 加了 `requires_grad_(False)`（[pytorch/torchtitan#6759](https://github.com/pytorch/torchtitan/pull/6759)），v0.5.0 里还没有。

这个例子说明的是：**冻结在 PyTorch 里不是模块的属性，而是每个参数的一个布尔值**，漏关一个不报错、不影响 loss，只多占显存；多占的显存会不会抬高峰值，还要看它在哪个时刻。检查办法是在编码之后看输出的 `requires_grad`：冻结编码器的输出应该是 `False`。

### 5. 小结

1. **冻结 = `requires_grad=False`**：autograd 据此决定建不建图、保存什么；Megatron 的 DDP 与优化器据此决定分配梯度 buffer 与主参数、Adam 状态，冻结的线性层换成只算 dgrad 的 `LinearWithFrozenWeight`。
2. **DDP 与优化器在构造时就定下来**，所以冻结必须在包 DDP 之前，换阶段要重建；Megatron-Bridge 在 `provide()` 里冻结，顺序正确。
3. **Qwen3-VL「只训投影」训的是 merger 加 3 个 deepstack merger，共 1.6 亿参数**。
4. **漏关一个参数不报错**：torchtitan 的 VAE 没有关梯度，按结构估算每卡在编码那一刻多占约 15 GiB，整步峰值因此高约 3 GiB。

## 四、模型外面的冻结模块：五种放法

这一章只看 T5-XXL，问一个问题：它的 8.87 GiB 权重和每步 155 TFLOPs 的前向，放在哪最省。前三种放法的编码器在训练卡上，后两种不在：

![T5-XXL 五种放法：权重住在哪，每步搬什么](/img/in-post/frozen-encoders-placement-and-precompute-where-weights-live.svg)

### 1. 每卡一份

- **做法**：8 张卡各放一份完整的 bf16 权重，每步各自编码自己那 32 个样本。
- **解决什么**：没有通信，实现最简单。时间是 0.39 s 的前向。
- **不解决什么**：每卡 8.87 GiB，整个训练期间常驻。

8.87 GiB 换算成别的东西：在全量重算下，DiT 每个 256² 样本的激活约 0.33 GiB（57 层的输入 8.0 GiB 加一层重算时的工作集 2.4 GiB，除以 32）。分片能省下其中的 7.5 GiB，每卡可以多放二十多个样本。**每卡一份的代价全在显存上，而显存在训练里换的是 batch。**

### 2. FSDP 分片

- **做法**：把 T5 的每个 block 用 FSDP 分到 8 卡，每卡只存 1/8；算到某个 block 时先 all-gather 收齐它的完整参数，算完立刻释放。
- **解决什么**：常驻显存从 8.87 GiB 降到 1.35 GiB。
- **不解决什么**：每步每卡多收 8.1 GB 权重。这笔通信藏不藏得住，要看每步有多少 token。

#### 2.1 一次前向搬什么

冻结模块没有反向，所以一收一放只有前向这一次。用 Python 循环写出来：

```python title="FSDP 下冻结编码器的一次前向（示意：省略了 CUDA stream 的实现）"
def frozen_forward(blocks, shards, x):
    for i, block in enumerate(blocks):
        # !ref gather
        full = all_gather(shards[i])          # 收齐第 i 块：每卡收到 7/8 的字节
        x = block(x, full)                    # 用完整参数算这一块
        # !ref free
        del full                              # 立刻释放，只留自己的 1/8
    return x
```

[第 3 行](#gather)每块每卡要收的字节是这一块 bf16 参数的 7/8，[第 5 行](#free)释放之后显存里只剩分片。GPU 上算第 i 块时，第 i+1 块的 all-gather 已经在另一条 stream 上开始了：CPU 下发 kernel 比 GPU 执行快，不等第 i 块算完就走到第 i+1 块。

> [!NOTE]
> 这是 FSDP2 的默认重叠，前提是 T5 的前向里没有让 CPU 停下来等 GPU 的操作。显式预取要调用 `set_modules_to_forward_prefetch`，torchtitan 只给 DiT 这类训练的模型设了，没有给 T5 设。

#### 2.2 藏得住的条件

只要**每块的计算时间比 all-gather 长**，通信就藏在计算后面。这个条件可以写成一个数：

$$
\frac{\text{每块计算时间}}{\text{每块搬运时间}}
= \frac{2 P_\text{blk} T / (\eta \cdot \text{峰值})}{2 P_\text{blk} / \text{带宽}}
= \frac{T \cdot \text{带宽}}{\eta \cdot \text{峰值}}
$$

$$P_\text{blk}$$ 是一块的参数量，$$T$$ 是**每卡每步过这个模块的 token 数**，$$\eta$$ 是 MFU。参数量在分子分母里约掉了：一个以线性层为主的模块，每搬 1 字节参数能做多少计算，只取决于这一步有多少 token 用到它。所以搬运藏得住的条件是：

$$
T > T^* = \frac{\eta \cdot \text{峰值}}{\text{带宽}}
$$

按 $$\eta = 0.4$$、H100 峰值 989 TFLOPS：

| 搬运走哪条路 | 有效带宽（单向） | $$T^*$$ |
|---|---:|---:|
| NVLink all-gather（FSDP 分片） | 300 GB/s | 1,319 |
| PCIe Gen5 ×16 H2D（CPU offload） | 50 GB/s | 7,912 |

Table: 搬运藏在计算后面所需的每卡每步 token 数（按公式估算）

公式按整块参数算搬运字节。实际每卡只收 7/8，真正的门槛还要低八分之一，所以按它判断偏保守。

#### 2.3 代入 T5

每卡每步 32 个样本 × 512 个 token，$$T = 16{,}384$$，是 [NVLink](# "tip: NVIDIA 的卡间高速互联；H100 SXM 每卡 NVLink 带宽 900 GB/s（双向合计）。") 门槛的 12 倍：

- **每块搬运**：1.93 亿参数，bf16 386 MB，每卡收 7/8 即 338 MB，300 GB/s 下 1.1 ms；
- **每块计算**：155 TFLOPs ÷ 24 块 ÷（0.4 × 989 TFLOPS）= 16 ms；
- **一步合计**：收 8.1 GB，只有第一块的 1.1 ms 露在外面，时间几乎不变；
- **常驻显存**：分片 4.76B ÷ 8 × 2 字节 = 1.11 GiB，加上根模块 0.25 GiB（第六章讲它为什么不分片），共 1.35 GiB。前向时临时多出正在算和提前收的两块，约 0.7 GiB；这时 DiT 的激活还没有产生，不抬高这一步的峰值。

#### 2.4 换成 1024²、每卡 4 个样本

$$T = 4 \times 512 = 2{,}048$$，仍高于 NVLink 的 1,319：每块计算 2.0 ms、搬运 1.1 ms，FSDP 分片照样藏得住。换成更慢的 PCIe 就不一样了：

![逐块搬运藏不藏得住：T5 默认配置与 1024² 整份 offload](/img/in-post/frozen-encoders-placement-and-precompute-block-timeline.svg)

图的下半就是下一种放法。

### 3. CPU offload

- **做法**：权重放在主机内存里，用到时经 [PCIe](# "tip: 主机与 GPU 之间的总线；H100 SXM 是 PCIe Gen5 ×16，理论 64 GB/s（单向）。") 搬上卡。冻结的权重从不更新，所以是**单向**的：用完直接释放，不必像训练参数那样把梯度或新权重搬回主机。
- **解决什么**：显存里几乎不留 T5。
- **不解决什么**：要占主机内存；PCIe 比 NVLink 慢 6 倍，batch 小时搬运会露出来。

有两种做法：

**1、整份 offload。**每张卡在主机里各有一份完整的 T5，编码时逐块搬上来，推理引擎的模型级 offload（[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)）属于这一种。

- 每卡每步 [H2D](# "tip: host-to-device，主机内存到显存的拷贝。") 9.5 GB。默认配置的 $$T = 16{,}384$$ 高于 PCIe 门槛 7,912，每块搬 7.7 ms、算 16 ms，理论上藏得住；
- 不逐块预取、整份搬完再算的话，每步多 0.19 s；
- 8 张卡同时从主机内存拷 76 GB，主机内存带宽和 PCIe 交换芯片是共享的，单卡 50 GB/s 在 8 卡并发时达不到；
- 主机内存每卡一份 pinned 9.5 GB，8 卡 76 GB。

**2、FSDP 分片 + offload。**每卡的 1/8 分片放在主机内存（pinned），用到某块时先把自己那 1/8 经 PCIe 搬上来，再在卡间 all-gather。这是 PyTorch `CPUOffloadPolicy` 的做法（文档原文：sharded parameters are copied host-to-device before all-gather）。

- 每卡每步 PCIe 只搬 1.2 GB，NVLink 照旧 8.1 GB，两段都藏得住；
- 整机主机内存只占 9.5 GB。

换成 1024²、每卡 4 个样本，两种做法就分出了高下：

| 做法 | 每块搬运 | 每块计算 | 每步多花 |
|---|---:|---:|---:|
| 整份 offload | 7.7 ms | 2.0 ms | 约 0.14 s，是 DiT 一步（约 3.0 s）的 5% |
| FSDP 分片 + offload | PCIe 1.0 ms，NVLink 1.1 ms | 2.0 ms | 几乎为零 |

Table: 1024²、每卡 4 个样本时两种 offload 的代价（按公式估算）

**先分片再 offload，PCIe 上的字节少 8 倍，门槛也从 7,912 降到约 1,000。**

### 4. 单独的编码集群

- **做法**：编码器放到另一组 GPU 上，和训练是两个任务。编码的一边不停地读原始样本、算 latent 与文本嵌入；训练的一边从网络取，本地留几个 batch 的缓冲。
- **解决什么**：训练卡上没有编码器，也没有编码那一刻的高点。样本仍是边训边编，随机裁剪和 CFG 置空每轮照样重抽，也不用存下整个数据集的编码。
- **不解决什么**：编码的算力一点没省，只是换到别的卡上付；两个任务要配速，断点续训也要两边对得上。

配多少张编码卡，看两边的速率。本例一步编码 0.44 s、训练 3.34 s：

$$
\frac{3.34}{0.44} \approx 7.6
$$

约 1 张编码卡供 7.6 张训练卡。每张训练卡每步要收 32 个样本的编码，129 MiB，合每秒 39 MiB，对数据中心的网络不算什么。编码慢了训练就空等，缓冲只能抹平抖动，补不了速率。

> [!NOTE]
> **总的 GPU 时间没有变。**每 8 张训练卡一步省下 8 × 0.44 s，编码卡上正好多花这么多。它换来的是训练卡的显存，以及两边各用各的卡型和并行方式。

两份视频模型的训练报告都这样做，理由不同：

| 报告 | 为什么拆 | 怎样做 |
|---|---|---|
| [ContentV](https://arxiv.org/abs/2506.05343)（8B，256 张 NPU，7.2 节） | T5-XXL 与 VAE 占显存；离线算好又太占存储 | 推理集群不停地产出 latent 与文本嵌入，训练集群从网络取；每个 rank 用一个进程管本地缓冲，各 rank 按训练步数对齐 |
| [Aquarius](https://arxiv.org/abs/2505.10584)（13.4B，数千张卡） | 冻结的编码器与 DiT 抢显存；并行方式互相牵制 | 编码与 DiT 训练拆成两个任务，各配各的卡 |

Table: 两份训练报告把编码拆出去的理由与做法

Aquarius 说的牵制，举个例子：编码适合纯数据并行，8 张卡 8 个副本，一次产出 8 个样本；DiT 用 8 张卡切一个副本，一次只吃 1 个。两者在同一组卡上时，DiT 只能把梯度累积步数定成 8 ÷ 1 = 8，否则编码好的样本用不完。拆开之后，累积几步可以自己定。

三个框架都没有现成的编码集群。最接近的是 diffusers 的 FLUX.2 [dev] 脚本：`--remote_text_encoder` 不在本地加载文本编码器，向 Hugging Face 的接口请求嵌入，只管文本、不管 VAE，用在小数据集的微调上。

### 5. 预先算好

- **做法**：离线把整个数据集过一遍 T5、CLIP 与 VAE，把输出存下来，训练时直接读。
- **解决什么**：卡上没有编码器、没有编码的计算，一步少 0.44 s（T5 0.39 s、VAE 0.04 s），编码那一刻的高点也没有了。它是五种里唯一能省编码算力的：训多少轮都只编码一次。
- **不解决什么**：账转到了三个地方（存储与 I/O 的详细账在[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)）：

1. **存储**：每样本 T5 嵌入 $$512 \times 4096$$ 个 bf16 = 4 MiB，latent 32 KiB，CLIP 池化向量 1.5 KiB；每卡每步多读 129 MiB，一步 3.34 s 时每卡 39 MiB/s。torchtitan 调 T5 时不传 `attention_mask`，填充位也会注意到有效 token，512 个位置的输出都随样本变，不能只存有效长度；
2. **每轮都变的数据增强做不了**：随机裁剪在预处理时就固定了；VAE 的 `DiagonalGaussian` 每次编码都重新采样，预先算好要么只存均值、要么存均值与方差（latent 翻倍）训练时再采样；CFG 置空要另存一份空文本的嵌入；
3. **验证还要编码器**：torchtitan 的 validator 复用训练时的 T5、CLIP 与 VAE，预先算好之后，验证集的 prompt 也得预先编码，VAE 解码器仍要上卡。

### 6. 小结

1. **藏得住的条件是每卡每步的 token 数 $$T > \eta \cdot \text{峰值} / \text{带宽}$$**：NVLink 上约 1,300，PCIe 上约 7,900。T5 在默认配置下 $$T = 16{,}384$$，分片与 offload 的搬运都几乎免费。
2. **FSDP 分片是性价比最高的一步**：每卡从 8.87 GiB 降到 1.35 GiB，时间不变；offload 再省 1.1 GiB，要先分片再 offload。
3. **编码集群与预先算好都让训练卡上没有编码器**：前者不省算力、保住数据增强；后者省算力，代价是存储与固定下来的增强。

## 五、一步的峰值在哪，怎样选

上一章只看了 T5 自己。放法值不值，要放回整张卡：省下的显存如果不在峰值那一刻，就换不来更大的 batch。

### 1. 两个时刻：VAE 编码时与 DiT 反向开始时

一步里显存有两个高点。先把两个时刻各有什么列出来（torchtitan 训 FLUX.1-dev，每卡 32 个 256² 样本）：

| 组成 | 算式 | VAE 编码时 | DiT 反向开始时 |
|---|---|---:|---:|
| DiT 参数与 Adam | 11.9B × 12 字节 ÷ 8 | 16.6 GiB | 16.6 GiB |
| T5 权重 | 看放法 | 0.25–8.87 GiB | 0.25–8.87 GiB |
| CLIP 与 VAE 权重 | 0.23 + 0.16 | 0.4 GiB | 0.4 GiB |
| VAE 编码 | 关了梯度只有工作集；默认配置没关 | 约 3 GiB；默认 15.5 GiB | 0 |
| DiT 激活 | 57 层输入 8.0 + 一层重算工作集 2.4 | 0 | 10.4 GiB |
| FSDP 临时收齐的 DiT 层与梯度 | 按结构估 | 0 | 约 2 GiB |

Table: 一步的两个高点各由什么组成（每卡，按公式估算）

把 T5 的几种放法代进去：

![T5-XXL 五种放法下，一张 H100 在 VAE 编码时与 DiT 反向开始时的显存（torchtitan 训 FLUX.1-dev，按公式估算）](/img/in-post/frozen-encoders-placement-and-precompute-per-gpu-memory.svg)

| 放法 | 峰值：VAE 关了梯度 | 峰值：v0.5.0 默认配置（VAE 没关） | 一步的时间 |
|---|---:|---:|---:|
| 每卡一份 | 38.3 GiB | 41.4 GiB | 3.78 s |
| FSDP 分片 | 30.8 GiB | 33.9 GiB | 3.78 s |
| FSDP + offload | 29.7 GiB | 32.8 GiB | 3.78 s |
| 编码集群、预先算好 | 29.0 GiB | 29.0 GiB | 3.34 s |

Table: T5-XXL 五种放法下一步的峰值与时间（每卡，按公式估算）

**说明**：

1. **正常情况下峰值在 DiT 反向开始时。**默认配置因为 VAE 没关梯度（第三章第 4 节），峰值移到了编码那一刻，每种放法都高约 3 GiB。
2. **唯一的大台阶是分片**：每卡一份比 FSDP 分片多 7.5 GiB。分片再加 offload 只省 1.1 GiB；编码器彻底离开训练卡，再省约 0.65 GiB（T5 的根与 CLIP、VAE）。
3. **编码器离开训练卡，主要省的是时间**：编码的 0.44 s 整个拿掉，一步从约 3.78 s 降到约 3.34 s，快 12%。

> [!NOTE]
> 梯度没有算进这两个时刻：每步开头清成 `None`，反向时才逐层产生。全部到齐要再加 5.5 GiB，那时激活已经放完，合计约 24 GiB，不是峰值。

### 2. 编码器变大以后

T5-XXL 的 9 GiB 在 80 GB 的卡上还能每卡一份。新的文生图模型把更大的模型当文本编码器：

| 模型 | 文本编码器 | 参数 | bf16 权重 | 每卡一份占 80 GB 的 |
|---|---|---:|---:|---:|
| FLUX.1-dev | T5-XXL 编码器 | 4.76B | 8.9 GiB | 11% |
| Wan2.1 | umT5-XXL 编码器 | 5.7B | 10.6 GiB | 13% |
| Qwen-Image | Qwen2.5-VL-7B | 8.3B | 15.4 GiB | 19% |
| FLUX.2 [dev] | Mistral Small 3（`Mistral3ForConditionalGeneration`） | 约 24B | 约 45 GiB | 56% |

Table: 几个文生图 / 文生视频模型的文本编码器（参数按 config 结构计算；FLUX.2 [dev] 按模型卡）

**说明**：

- 编码器到了几十 GiB，每卡一份就不再是选项，只剩 FSDP 分片、offload、编码集群与预先算好。diffusers 的 FLUX.2 脚本因此给了三个开关：`--fsdp_text_encoder`、`--offload`、`--remote_text_encoder`；
- LLM 当编码器时，每样本的文本 token 数与 T5 同一量级，$$T$$ 不变，所以上一章的结论照样成立：**FSDP 分片的通信藏得住，变大的只是每卡那 1/8**；
- umT5 的词表有 25.6 万，embedding 就有 1.05B 参数，第六章会看到它在 torchtitan 的写法下每卡常驻 2 GiB。

### 3. 怎样选

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：冻结编码器放法的选择：先看增强与编码器是否固定，再看显存，最后看有没有另外的卡
flowchart TB
    Q1{"增强与编码器都固定，<br/>存储付得起？"}
    Q2{"训练卡的显存<br/>还有富余？"}
    Q3{"分片之后<br/>显存还紧？"}
    Q4{"有另外一组卡，<br/>愿意多管一个任务？"}
    P["<b>预先算好</b><br/>• 卡上为零，只编码一次<br/>• 存储与 I/O 见《数据管线》"]
    R["<b>每卡一份</b><br/>• 无通信，实现最简单"]
    F["<b>FSDP 分片</b><br/>• T > 1,300 时通信藏得住"]
    O["<b>FSDP 分片 + offload</b><br/>• PCIe 每卡只搬 1/8<br/>• 主机内存每卡 1.2 GB"]
    E["<b>单独的编码集群</b><br/>• 训练卡上为零，增强照旧<br/>• 编码卡数按两边速率配"]
    Q1 -- "是" --> P
    Q1 -- "否" --> Q2
    Q2 -- "是" --> R
    Q2 -- "否" --> Q3
    Q3 -- "否" --> F
    Q3 -- "是" --> Q4
    Q4 -- "是" --> E
    Q4 -- "否" --> O
```

「显存还有富余」指省下来也换不到更大的 batch。整份 offload 不在图里：能分片的多卡训练里，它不如先分片再 offload；只有一张卡、没法分片时才用它，这时要看 $$T$$ 过不过 7,900。

### 4. 小结

1. **一步的显存有两个高点**：VAE 编码时与 DiT 反向开始时。正常情况下后者更高（FSDP 分片时 30.8 GiB）；默认配置的 VAE 没关梯度，前者变成 33.9 GiB。
2. **FSDP 分片省 7.5 GiB，之后每一步只省 1 GiB 左右**；要再往下，图的是时间或者编码器太大。
3. **编码器到几十 GiB 时，每卡一份就不能选了**；T5 量级先用 FSDP 分片。

## 六、torchtitan 怎样放编码器：T5 分片、CLIP 不分片

> **torchtitan 为什么只分片 T5、不分片 CLIP？[^q3]**

### 1. 源码：按 block 分片 T5

```python title="torchtitan/models/flux/trainer.py：FluxTrainer._parallelize_encoders（v0.5.0，节选）"
def _parallelize_encoders(
    self,
    *,
    t5_model,
    clip_model,
    parallelism_context,
    precision,
    cpu_offload,
    symm_mem_scope,
):
    # !ref mp +3
    mp_policy = MixedPrecisionPolicy(
        param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
        reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
    )
    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
    fsdp_config: dict[str, Any] = {"mesh": dp_mesh, "mp_policy": mp_policy}
    ...
    # !ref offload +1
    if cpu_offload:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()

    hf_module = t5_model.hf_module
    ...
    # !ref blocks +1
    for block in hf_module.encoder.block:
        fully_shard(block, **fsdp_config)
    # !ref root
    fully_shard(hf_module, **fsdp_config)
    ...
    # !ref ret
    return t5_model, clip_model
```

**说明**：

- [混合精度](#mp)：编码器用和 DiT 同一个策略，all-gather 走 bf16；
- [offload](#offload)：不是编码器自己的开关，调用时传进来的是 DiT 也在用的那个配置项，第 4 节再说；
- [按 block 分片](#blocks)：24 个 `T5Block` 各自 `fully_shard`，每块是一个 `FSDPParamGroup`，一次 all-gather 收一块；
- [根](#root)：最后把整个 `T5EncoderModel` 也包一层，它成为根，管理剩下不属于任何 block 的参数：`shared`（词表 embedding，32128 × 4096 = 1.3 亿参数）与 `final_layer_norm`；
- [CLIP 原样返回](#ret)，不分片。T5 与 CLIP 在 `FluxEmbedder.__init__` 里已经 `eval().requires_grad_(False)`，这里只管放法。

调用它的是 `FluxTrainer.__init__`：先把 T5 整份 `.to(device, dtype)` 搬上卡，再交给 `_parallelize_encoders` 分片。所以初始化时每卡短暂地有一份完整的 T5（8.87 GiB），分片之后才降到 1/8。

### 2. CLIP 不分片的账

分不分片，看两件事：搬运藏不藏得住，省下多少显存。第四章的公式说前者只取决于每卡每步的 token 数 $$T$$，两件事都可以直接算：

| | T5-XXL 编码器 | CLIP-L 文本编码器 |
|---|---:|---:|
| 每样本 token | 512 | 77 |
| 每卡每步 $$T$$（32 样本） | 16,384 | 2,464 |
| 每块参数 | 1.93 亿 | 0.07 亿 |
| 每块 all-gather（7/8，bf16） | 338 MB，1.1 ms | 12 MB，0.04 ms |
| 每块计算（η = 0.4） | 16 ms | 0.09 ms |
| 分片省下的显存（每卡） | 7.5 GiB | 0.2 GiB |

Table: T5 与 CLIP 分片的账（每卡，按公式估算）

**说明**：

1. **CLIP 的计算与通信比是 T5 的 1/6.6。**$$T = 2{,}464$$ 仍高于 NVLink 门槛 1,319，按带宽算也藏得住，但每块的计算只有 0.09 ms，12 MB 的 all-gather 已经小到受集合通信的启动延迟支配，跑不满带宽。
2. **分片省下的只有 0.2 GiB**，不到一张 80 GB 卡的 0.3%，却要多 12 次集合通信。真正让 CLIP 不值得分片的是这一项：省得太少。
3. **同一个判断用到 VAE 上**：VAE 编码器只有 34M 参数（0.06 GiB），torchtitan 同样每卡一份。

### 3. 分片之后每卡留着什么：根不重新分片

FSDP2 对根模块有一个特殊规则：`reshard_after_forward` 不指定时，非根模块前向后重新分片，**根模块不重新分片**，理由是训练时反向一开始就要用到根的参数，分了马上又要收：

```python title="torch/distributed/fsdp/_fully_shard/_fsdp_state.py：FSDPState._lazy_init（v2.16.0，节选）"
# For the root, do not reshard after forward since for training,
# the parameters would be freed and all-gathered immediately
if self._auto_reshard_after_forward:
    for fsdp_param_group in self._fsdp_param_groups:
        fsdp_param_group.post_forward_mesh_info = None
```

```python title="torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py：FSDPParamGroup（v2.16.0，节选）"
@property
def _reshard_after_forward(self) -> bool:
    return self.post_forward_mesh_info is not None
```

这个规则是为训练写的，冻结的 T5 没有反向：根在第一次前向时收齐，之后**永远不再分片**。每卡的 T5 于是由三部分组成：

![T5-XXL 按 block 用 FSDP2 分到 8 卡后，rank 0 上参数在一次前向里的三个状态](/img/in-post/frozen-encoders-placement-and-precompute-t5-fsdp-states.svg)

**说明**：

1. **前向之前**：25 个 `FSDPParamGroup` 各只有 1/8 分片在本卡，合计 1.11 GiB。
2. **算 `block[5]` 时**：`block[5]` 收齐、`block[6]` 正在提前收，`block[0]` 到 `block[4]` 已经重新分片，根已经收齐；本卡 2.07 GiB。
3. **前向之后**：block 都回到 1/8，根保持收齐，本卡 1.35 GiB，并一直保持到训练结束。

对 T5 来说这只多出 0.25 GiB。换成词表 25.6 万的 umT5，根的 embedding 有 1.05B 参数，每卡就常驻 2 GiB。想让冻结编码器的根也重新分片，对它显式传 `reshard_after_forward=True` 即可：显式指定时 `_auto_reshard_after_forward` 为假，上面那段不会执行。

### 4. CPU offload 开关连着 DiT

传给 [`cpu_offload`](#offload) 的是配置项 `parallelism.fsdp_enable_cpu_offloading`，它同时也是 DiT 的开关。打开它，DiT 的参数、梯度与 Adam 状态全部搬到主机内存，优化器在 CPU 上跑（`CPUOffloadPolicy` 的文档：the optimizer step runs on CPU with CPU optimizer states）。想只 offload T5，得改 `FluxTrainer.__init__`，调用 `_parallelize_encoders` 时单独传 `cpu_offload=True`，下一节的第 3 条就这样改。

### 5. 在 8 张 H100 上验证这几笔账

前面的数字都是按公式估的。有 8 张 H100 时，可以在 torchtitan 上逐条量：

1. **基线**：`MODULE=torchtitan_recipes.models.flux CONFIG=flux_dev NGPU=8 ./run_train.sh`，记录日志里 `memory:` 一项（指标名 `memory/max_reserved(GiB)`）与每步时间；
2. **每卡一份**：在 `_parallelize_encoders` 里跳过 T5 的两处 `fully_shard`，记录同样两项，与基线的差应接近 7.5 GiB；
3. **只 offload T5**：在 `FluxTrainer.__init__` 调用 `_parallelize_encoders` 时传 `cpu_offload=True`，DiT 的配置不动；再把每卡样本数从 32 降到 4，即 `num_tokens_per_microbatch_per_dp_rank` 从 24576 改成 3072（每个样本 768 个 token），看 PCIe 时间什么时候露出来；
4. **VAE 的梯度**：在 `load_ae` 之后加 `self.autoencoder.requires_grad_(False)`，看显存峰值降多少。按第五章的估算只降约 3 GiB；想看到那 15 GiB，要在 `preprocess_data` 前后各读一次 `torch.cuda.max_memory_allocated()`，读之前先重置峰值；
5. **预先算好**：按[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)把 T5 嵌入写成分片，训练时跳过 `preprocess_data` 里的 T5 调用，看每步时间少多少。

用 `torch.profiler` 看 T5 前向那一段的 [NCCL](# "tip: NVIDIA Collective Communications Library，GPU 集合通信库。") all-gather 是否和计算重叠，是验证第四章门槛公式最直接的办法。

### 6. 小结

1. **torchtitan 把 T5 按 block 分片、CLIP 与 VAE 每卡一份**：T5 分片省 7.5 GiB 且通信藏得住；CLIP 分片只省 0.2 GiB、计算与通信比是 T5 的 1/6.6。
2. **FSDP2 的根不重新分片**，冻结模块没有反向，根的参数收齐后一直常驻：T5 多 0.25 GiB，umT5 多 2 GiB；显式传 `reshard_after_forward=True` 可以避免。
3. **torchtitan 的 offload 开关是全局的**，只 offload 编码器要改代码。

## 七、模型里面的冻结模块：反向走多远

### 1. Qwen3-VL 的三段与 deepstack

Qwen3-VL-8B 由三段组成：ViT（27 块，宽 1152，0.41B）把图像切成 16 × 16 的 patch 编码；merger 把相邻 2 × 2 个 patch 拼成一个 4608 维向量，投影到 4096 维，换入语言模型输入里图像 token 的位置；语言模型（36 层，宽 4096，8.19B）在混合序列上做预测。deepstack 是额外的三条支路：ViT 第 8、16、24 块的输出各经一个 deepstack merger 投影，**加到语言模型第 0、1、2 层的输出上**：

```python title="src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/transformer_block.py：deepstack 特征的注入（v0.8.0，节选）"
if self.pre_process and deepstack_visual_embeds is not None:
    if l_no in range(len(deepstack_visual_embeds)):
        hidden_states = self._deepstack_process(
            hidden_states,
            visual_pos_masks,
            deepstack_visual_embeds[l_no],
        )

def _deepstack_process(self, hidden_states, visual_pos_masks, visual_embeds):
    hidden_states = hidden_states.transpose(0, 1).contiguous()
    local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
    hidden_states[visual_pos_masks, :] = local_this
    hidden_states = hidden_states.transpose(0, 1).contiguous()
    return hidden_states
```

所以「投影」在模型里出现在两个位置：语言模型的输入处（merger）与第 0 到 2 层之后（deepstack merger）。两处都在语言模型的**最底部**，梯度要从 loss 一路穿过语言模型才能到达。

### 2. 第一阶段的反向范围

`Qwen3VLModel.forward` 直接调用 `vision_model`，没有 `no_grad`；冻结的 ViT 不建图是第三章规则 1 的结果：它的参数与输入（像素 patch）都不需要梯度。merger 的参数需要梯度，从 merger 开始建图；merger 的输出写进 `combined_embeddings`，语言模型的输入于是需要梯度，冻结的 36 层也都建图。

![Qwen3-VL-8B 第一阶段的反向范围与三类参数在源码里的去向](/img/in-post/frozen-encoders-placement-and-precompute-qwen3vl-stage1.svg)

**说明**：

1. **ViT 在训练模块之前**：只做前向，不建图、不存激活，反向不进入。27 块的激活在前向里用完即释放。
2. **merger 在中间**：照常训练。它的输入来自 ViT、不需要梯度，所以反向只算它自己的 wgrad，不算 dgrad。
3. **语言模型在训练模块之后**：反向要从 loss 穿过全部 36 层和 `lm_head`，才能把梯度送到第 0 到 2 层（deepstack）与输入（merger）；每层只算 dgrad，不算 wgrad。
4. **三类参数里只有 merger 进 DDP 梯度 buffer 与优化器**，每参数 18 字节；ViT 与语言模型每参数 2 字节。全模型的参数与优化器状态从全量训练的 147 GiB（8.77B × 18 字节，按 fp32 梯度；[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)按 bf16 梯度记 16 字节，是 131 GiB）降到 18.7 GiB。

### 3. 四种冻结组合的算量与激活

[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)给一条 4096 token、装三张 1024² 图的样本记过账：在之前的冻结模块按 1 倍前向，在之后的线性层按 2 倍、attention 按 3 倍，训练的按 3 倍。四种组合的结果：

| 组合 | 训练的模块 | 每样本算量 | 相对全量 | ViT 的激活 | 语言模型的激活 |
|---|---|---:|---:|---|---|
| A. 第一阶段 | merger | 158 TFLOPs | 62% | 不存 | 存 |
| B. 冻结 ViT | merger + 语言模型 | 220 TFLOPs | 87% | 不存 | 存 |
| C. 全量 | 全部 | 253 TFLOPs | 100% | 存 | 存 |
| D. 冻结语言模型 | ViT + merger | 191 TFLOPs | 76% | 存 | 存 |

Table: Qwen3-VL-8B 四种冻结组合的每样本算量与激活（按公式估算）

**说明**：

1. **冻结在之前省两份，冻结在之后省一份**：B 冻结的 ViT 省掉整个反向（dgrad 与 wgrad，2 × 16.4 = 33 TFLOPs）；D 冻结的语言模型只省线性层的 wgrad（62 TFLOPs），dgrad 与 attention 的反向一点不少。A 两样都省，所以只训 1.8% 的参数，算量还有 62%。
2. **激活跟着反向走**：语言模型在四种组合里都要存激活（冻结时能少存一些，按第三章的说明以全量训练为上限计）。A 与 B 里 ViT 的激活不存。三张 1024² 图共 12,288 个 ViT token，这笔显存在 VLM 里不可忽视，分辨率翻倍时 token 涨 4 倍。

### 4. 冻结在之后省不掉的通信

第一阶段的配方用 TP 4。语言模型冻结之后，反向里每层的张量并行通信照样发生：`LinearWithFrozenWeight` 的反向在 `allreduce_dgrad` 时对 dgrad 做 all-reduce（第三章的代码），和全量训练一样多。省掉的只有 DDP 的梯度 reduce：只剩 merger 的 1.6 亿参数，是全量的 1.8%（8B 的配方是 4 卡 TP 4、数据并行度为 1，扩到多个副本时才有这一项）。流水线并行（PP）同理：反向时各段之间传的是激活的梯度，与参数是否冻结无关。

**冻结在之后的模块，省的是「参数侧」的一切（wgrad、梯度 buffer、梯度 reduce、优化器），省不掉「激活侧」的一切（前向、dgrad、激活保存、TP / PP 通信）。**

### 5. LoRA：冻结与训练交错

[LoRA](/lora-for-sft-from-low-rank-hypothesis-to-serving.html) 把主干整个冻结，在选中的线性层旁边各加两个小矩阵，只训这两个。diffusers 的 FLUX、FLUX.2 训练脚本多数是这种，Megatron-Bridge 的 Qwen3-VL-8B 也有一份 1 卡的 LoRA 配方。

![LoRA 的一层：冻结的 W 与训练的 A、B 在反向里各算什么](/img/in-post/frozen-encoders-placement-and-precompute-lora-layer.svg)

拿 FLUX.1-dev 算一遍（diffusers 的 LoRA 脚本默认挂的那些层，r = 16；256²、全量重算）：

| | 全量训练 | LoRA |
|---|---:|---:|
| 训练的参数 | 11.9B | 0.45 亿 |
| 权重、梯度与优化器状态 | 177 GiB | 22.2 + 0.7 = 22.9 GiB |
| 主干每样本算量 | 41.3 TFLOPs（4 倍前向） | 31.4 TFLOPs，全量的 76% |
| 为反向存的激活 | 57 层的输入 | 57 层的输入，一样多 |

Table: FLUX.1-dev 全量训练与 LoRA 的账（单份模型，每训练参数 16 字节，按公式估算）

**说明**：

1. **显存省得最多，算量省得不多。**177 GiB 要 FSDP 分到几张卡，22.9 GiB 一张 80 GB 的卡就放得下。算量只少了线性层的 wgrad：前向、重算、dgrad 都还在。
2. **激活一点不省。**第一阶段冻结的语言模型可以不存线性层的输入，LoRA 不行：$$A$$ 的 wgrad 正好要用它。
3. **「省参数侧、不省激活侧」在这里同样成立**，主干用 TP 切分时，dgrad 的 all-reduce 一次不少。

### 6. LoRA 加激活重算：梯度可能静默消失

激活重算把一段前向包起来，只存这一段的输入，反向走到这里时再算一遍。autograd 看不到段里面，只看这一段的**输入**要不要梯度。主干全冻结时就出了问题：

1. 第 0 层的输入是 embedding 的输出，embedding 冻结，所以输入不要梯度；
2. autograd 按第三章的规则 1，认为这一段不用建图。段里面明明有训练的 $$A$$、$$B$$，它看不到；
3. 第 0 段的输出于是也不要梯度，第 1 段的输入跟着不要梯度，一路传到 loss；
4. loss 不需要梯度，Megatron-Core 的 `backward_step` 直接跳过反向（这个判断本来是给没有图像的批次留的），不报错。所有 LoRA 的梯度都没有算。

用 PyTorch 写 3 层就能看到：

```python title="冻结主干 + 重算（示意，torch.utils.checkpoint 的 use_reentrant=True）"
class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Linear(4, 4).requires_grad_(False)   # 冻结的主干
        self.A = torch.nn.Parameter(torch.randn(4, 2))          # 训练
        self.B = torch.nn.Parameter(torch.randn(2, 4))          # 训练

    def forward(self, x):
        return x + torch.tanh(self.w(x) + x @ self.A @ self.B)

h = x                                  # 不要梯度
for layer in layers:
    h = checkpoint(layer, h, use_reentrant=True)
print(h.requires_grad)                 # False：PyTorch 只打一条 warning
```

把第一行改成 `h = x.detach().requires_grad_(True)`，三层的 $$A$$ 就都有梯度了。Megatron-Bridge 打的补丁正是这一句，挂在 `TransformerBlock` 的前向上：

```python title="src/megatron/bridge/peft/recompute.py：maybe_enable_recompute_inputs_grad（v0.8.0，节选）"
if (
    torch.is_tensor(hidden_states)
    and not hidden_states.requires_grad
    and hidden_states.is_floating_point()
    and (block_requires_input_grad is None or block_requires_input_grad(_block))
):
    hidden_states = hidden_states.detach().requires_grad_(True)
return _original_forward(hidden_states, *args, **kwargs)
```

**说明**：

- 它没有解冻任何参数，只是让 autograd 愿意走进这一段。多付的是 embedding 输出那一份用不上的梯度；
- 流水线并行大于 1 时，除第一段外输入来自别的卡，本来就要梯度，碰不到这个问题。所以同一份配置，单段调试时梯度是 0，多段时有一部分正常；
- PyTorch 的 `use_reentrant=False` 不受影响，它按段里面真正用到的参数建图；
- **检查办法**：训练第一步看梯度范数。它恰好是 0，先查这里。

### 7. 小结

1. **冻结在训练模块之前，不建图、不存激活、反向不进入**；Qwen3-VL 第一阶段的 ViT 就是这种。
2. **冻结在之后，反向必须穿过**，只省 wgrad 与参数侧的状态；第一阶段算量 158 TFLOPs，是全量 253 TFLOPs 的 62%。
3. **TP 与 PP 的通信属于激活侧**，冻结省不掉；DDP 的梯度 reduce 只剩 merger 的 1.8%。
4. **LoRA 的主干每层都要穿过**：参数侧从 177 GiB 降到约 23 GiB，算量还有四分之三，激活不省。配合重算时要让第一段的输入需要梯度，否则梯度静默消失。

## 八、冻结模块的精度

> **冻结模块用什么精度编码，推理用的 bf16 或 FP8 权重能不能直接拿来？[^q4]**

### 1. 三个框架用什么精度编码

| 实现 | 冻结编码器的精度 | 备注 |
|---|---|---|
| torchtitan flux | 分片数据并行开启时 bf16，否则 fp32 | `self._dtype` 跟着 `dp_shard_enabled` 变；T5 不传 `attention_mask` |
| Megatron-Bridge FLUX 预处理脚本 | fp32（T5、CLIP、VAE） | 注释：避免与 Apex fused layer norm 的 dtype 不匹配；T5 传 `attention_mask` |
| Megatron-Bridge Wan 预处理脚本 | CUDA 上 fp16（umT5、VAE） | 文本嵌入截到有效长度、补零到 226 |
| diffusers 训练脚本 | `weight_dtype`：按 `--mixed_precision` 取 fp16 或 bf16 | 注释：这些权重只用于推理，不需要全精度 |

Table: 冻结编码器的精度在三个框架里的取值

torchtitan 的取法写在 `FluxTrainer.__init__` 里：

```python title="torchtitan/models/flux/trainer.py：FluxTrainer.__init__ 里的编码器 dtype（v0.5.0，节选）"
self._dtype = (
    TORCH_DTYPE_MAP[config.precision.param_dtype]
    if self.engine.parallelism_context.dp_shard_enabled
    else torch.float32
)
```

**同一份配置，单卡调试时编码器跑 fp32，8 卡 FSDP 时跑 bf16**，两种情况下 DiT 看到的条件不完全相同。

### 2. 编码误差是固定的偏移，不会被平均掉

训练里大部分低精度误差可以当噪声：梯度的舍入有正有负，上千步里互相抵消。冻结编码器的误差不一样：同一句 prompt，编码器每次输出同一个有误差的向量：

![编码误差每轮相同，平均不掉；舍入误差有正有负，会互相抵消](/img/in-post/frozen-encoders-placement-and-precompute-bias-vs-rounding.svg)

DiT 学到的是「这个有误差的向量对应这张图」。所以：

1. **训练时用什么编码，推理时就要用什么编码。**DiT 在训练里适应了编码器的数值；推理时换精度、换实现，条件就偏了。
2. **编码器的调用方式也算在内。**diffusers 的 `FluxPipeline` 调 T5 时不传 `attention_mask`，torchtitan 也不传；Megatron-Bridge 的 FLUX 预处理脚本传了。两种调用下填充位的输出不同，有效位置的输出也不同（不传 mask 时有效 token 也会注意到填充位）。用预处理脚本的嵌入训练、用 `FluxPipeline` 推理，两边的条件不是同一个函数算的。
3. **推理用的 FP8 权重能拿来训练，前提是推理也一直用它。**推理部署可能把文本编码器量化到 FP8 省显存（量化的做法见[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)）；拿 FP8 的 T5 现算训练嵌入，DiT 就是对着 FP8 的条件训练的，之后发布的模型若用 bf16 的 T5 推理，反而是换了编码。

### 3. 精度的代价随放法变

| 放法 | 编码器从 bf16 换成 fp32 的代价 | 换成 FP8 的收益 |
|---|---|---|
| 每卡一份 | 每卡多 8.87 GiB，前向变慢 | 每卡省 4.4 GiB |
| FSDP 分片 | 每卡多 1.1 GiB，all-gather 字节翻倍 | 每卡省 0.55 GiB |
| 编码集群 | 编码卡上多 8.87 GiB，训练卡不变 | 只省编码卡的显存 |
| 预先算好 | 只多花一次离线计算 | 几乎没有 |

Table: T5-XXL 编码精度在不同放法下的代价与收益（每卡，按公式估算）

**说明**：

- **现算时精度是每步付的**：每卡一份时 fp32 的 T5 要 17.7 GiB，所以 torchtitan 在 FSDP 下统一降到 bf16；
- **分片之后 FP8 不值得**：每卡只省 0.55 GiB，却引入了训练与推理编码不一致的风险；
- **预先算好时精度几乎免费**：离线只算一遍，Megatron-Bridge 的 FLUX 预处理脚本直接用 fp32。要注意的只是让推理用同一种编码。

### 4. 小结

1. **冻结编码器的误差是系统性的**，DiT 会把它学进去；训练与推理的编码精度与调用方式（如 `attention_mask`）要一致。
2. **torchtitan 的编码器精度随并行方式变**（FSDP 时 bf16，否则 fp32）；Megatron-Bridge 的 FLUX 预处理用 fp32、Wan 预处理用 fp16；diffusers 用训练的混合精度。
3. **精度的代价随放法变**：现算时每步付显存，分片后 FP8 只省 0.55 GiB，预先算好时用高精度几乎免费。

## 九、三个框架的对照

| 机制 | torchtitan v0.5.0（flux） | Megatron-Bridge v0.8.0 | diffusers v0.44.0（训练脚本） |
|---|---|---|---|
| 文本编码器放法 | 训练卡上每步现算；T5 按 block FSDP 分片，CLIP 每卡一份（`FluxTrainer._parallelize_encoders`） | FLUX、Wan 离线预先算好（`examples/models/flux/prepare_energon_dataset_flux.py`、`examples/models/wan/prepare_dataset/`），训练时 Energon 读 | 训练卡上每卡一份；只有一个实例 prompt 时编码一次后删掉编码器（`train_dreambooth_lora_flux.py`）<br/>FLUX.2 脚本可以用 FSDP 分片（`--fsdp_text_encoder`） |
| VAE 编码 | 每步现算，每卡一份 | 离线预先算好（latent 取均值或采样一次） | 现算，或 `--cache_latents` 缓存 `latent_dist`、每步重新采样 |
| CPU offload | `parallelism.fsdp_enable_cpu_offloading`（DiT 一起 offload） | — | 由 accelerate / DeepSpeed 配置；FLUX.2 脚本的 `--offload` 只管 VAE 与文本编码器 |
| 编码放到别处 | — | — | FLUX.2 [dev] 脚本的 `--remote_text_encoder`，只管文本 |
| 冻结开关 | `FluxEmbedder` 里 `requires_grad_(False)`；VAE 没有（主干已修） | provider 上 `freeze_language_model` / `freeze_vision_model` / `freeze_vision_projection`，`provide()` 里在包 DDP 之前生效 | 各模块 `requires_grad_(False)` |
| 冻结参数的状态 | 不进优化器 | 不进 `_ParamAndGradBuffer`、不进参数组；冻结线性层用 `LinearWithFrozenWeight` | 不进优化器 |
| LoRA | 有通用的 `LoRATransform`（冻结其余配置、换成带 A、B 的线性层），FLUX 配方没有用它 | `cfg.peft`：先冻结全部参数，再插入 A、B，都在包 DDP 之前；重算时补输入的梯度 | 多数 DreamBooth 脚本；主干 `requires_grad_(False)` 后 `add_adapter` |
| 编码精度 | FSDP 时 bf16，否则 fp32 | FLUX 预处理 fp32，Wan 预处理 fp16 | `weight_dtype`（fp16 / bf16） |

Table: 冻结模块的放法、开关与精度在三个框架里的实现对照

三家的分法与各自的任务有关：torchtitan 是一份读得懂的预训练参考，编码每步现算；Megatron-Bridge 面向视频与大模型，编码全部放到训练之外；diffusers 多数是小数据集微调，编码一次就把编码器删掉。

## 十、本文小结

1. **冻结参数每个只占 2 字节、没有梯度与优化器状态**；在训练模块之前只付前向、不存激活，在之后或交错时还要付 dgrad 与激活。
2. **冻结 = `requires_grad=False`，它在构造时决定 DDP 梯度 buffer 与优化器参数组**；Megatron 的冻结线性层只存权重、只算 dgrad。漏关一个参数不报错：torchtitan 的 VAE 按结构估算每卡在编码时多占约 15 GiB，整步峰值高约 3 GiB。
3. **外面的冻结模块有五种放法**：每卡一份付显存，FSDP 分片付 NVLink 通信，offload 付 PCIe 与主机内存，编码集群付另一组卡，预先算好付存储与数据增强。**搬运藏得住的条件是每卡每步 token 数 $$T > \eta \cdot \text{峰值} / \text{带宽}$$**，NVLink 约 1,300，PCIe 约 7,900。
4. **先 FSDP 分片**：T5 从每卡 8.87 GiB 降到 1.35 GiB，时间不变。编码器离开训练卡，一步快 12%；其中只有预先算好省编码的算力。
5. **torchtitan 只分片 T5**：CLIP 分片只省 0.2 GiB，计算与通信比是 T5 的 1/6.6。FSDP2 的根在冻结模块上永不重新分片，T5 多 0.25 GiB、umT5 多 2 GiB。
6. **里面的冻结模块省参数侧、不省激活侧**：Qwen3-VL 第一阶段只训 1.6 亿参数，算量仍是全量的 62%，TP 通信一点不少；LoRA 的主干每层都要穿过，配合重算时要留意梯度是不是 0。
7. **冻结编码器的误差是固定的偏移**：训练与推理的编码精度与调用方式要一致；现算时精度每步付显存，预先算好时几乎免费。

**配套代码**：第四到七章的账在 [ai-learning-labs](https://github.com/arganzheng/ai-learning-labs) 的 `multimodal-training-infra/frozen_placement_ledger.py`，只用 Python 标准库。加 `--batch 4` 就是 1024²、每卡 4 个样本时 T5 的情形，看整份 offload 的编码时间怎样从 0.05 s 涨到 0.19 s；改三个硬件常数，看 $$T$$ 的门槛怎样移动。

## 十一、自测

1. torchtitan `flux_dev` 默认配置（8 卡 FSDP，每卡 32 个 256² 样本，T5 512 token）下，T5-XXL 每卡一份与 FSDP 分片各占每卡多少显存？分片后每步每卡经 NVLink 收多少字节，能不能藏在计算后面？

   <details markdown="1">
   <summary>答案</summary>
   T5 编码器 4.76B 参数，bf16 每卡一份 8.87 GiB；FSDP 8 分片 1.11 GiB，加上不重新分片的根 embedding 0.25 GiB，常驻 1.35 GiB。每步每卡收 24 块 × 7/8 × 386 MB = 8.1 GB；每块 all-gather 1.1 ms（300 GB/s），每块计算 16 ms，藏得住。判据：$$T = 16{,}384 > 1{,}319$$。详见[第四章](#四模型外面的冻结模块五种放法)。
   </details>

2. 把上题改成 1024²、每卡 4 个样本，整份 CPU offload（每卡一份放主机内存，逐块预取）每步多花多少时间？FSDP 分片 + offload 呢？

   <details markdown="1">
   <summary>答案</summary>
   $$T = 4 \times 512 = 2{,}048$$，低于 PCIe 门槛 7,912。每块计算 $$4 \times 4.84 / 24$$ TFLOPs ÷ 396 TFLOPS ≈ 2.0 ms；整份 offload 每块搬 386 MB，50 GB/s 下 7.7 ms，T5 那一段从 0.05 s 变成约 0.19 s，多出约 0.14 s（第一块 7.7 ms 加上其余 23 块各露出 5.7 ms）。FSDP 分片 + offload 每块 PCIe 只搬 1/8（48 MB，1.0 ms），NVLink 收 338 MB（1.1 ms），都短于 2.0 ms，藏得住。详见[第四章](#四模型外面的冻结模块五种放法)。
   </details>

3. torchtitan 为什么不分片 CLIP 文本编码器？用每卡每步 token 数与省下的显存回答。

   <details markdown="1">
   <summary>答案</summary>
   CLIP 每样本 77 token，$$T = 2{,}464$$，计算与通信比是 T5（16,384）的 1/6.6；每块计算只有 0.09 ms，12 MB 的 all-gather 受启动延迟支配。分片只省 0.2 GiB（0.12B × 2 字节 × 7/8），不到 80 GB 的 0.3%。详见[第六章](#六torchtitan-怎样放编码器t5-分片clip-不分片)。
   </details>

4. 用 FSDP2 分片一个冻结的编码器时，为什么根模块的参数会一直以收齐的状态留在卡上？怎样避免？

   <details markdown="1">
   <summary>答案</summary>
   `reshard_after_forward` 不指定时，FSDP2 对根设 `post_forward_mesh_info = None`，前向后不重新分片，预期反向马上要用；冻结模块没有反向，根就一直收齐。显式给 `fully_shard` 传 `reshard_after_forward=True` 即可。T5 的根是 1.3 亿参数的 embedding，0.25 GiB；umT5 是 1.05B，2 GiB。详见[第六章](#六torchtitan-怎样放编码器t5-分片clip-不分片)。
   </details>

5. Megatron 训练中途把一个冻结模块的 `requires_grad` 改回 `True`，它会被更新吗？为什么？

   <details markdown="1">
   <summary>答案</summary>
   不会。Megatron 的 DDP 在 `__init__` 里只为 `requires_grad` 的参数分配 `_ParamAndGradBuffer`、挂梯度累加 hook，`_get_param_groups` 只把它们放进优化器参数组；这些都在构造时定下。中途改回 `True`，它没有梯度 buffer 也不在参数组里。换阶段要从 checkpoint 重新构建模型、DDP 与优化器。详见[第三章](#三冻结在源码里改了什么)。
   </details>

6. Qwen3-VL-8B 一条 4096 token、三张 1024² 图的样本，ViT 前向 16.4 TFLOPs、4 个 merger 前向 0.99 TFLOPs、语言模型前向 67 TFLOPs（线性层 62.0、attention 4.95）。冻结 ViT 训其余（B）与冻结语言模型训其余（D）各多少 TFLOPs？哪一种保存的激活更多？

   <details markdown="1">
   <summary>答案</summary>
   B：ViT 只前向 16.4，merger 3 × 0.99 = 3.0，语言模型前向加反向 3 × 67 = 200.8，合计 220；D：ViT 前向加反向 3 × 16.4 = 49.2，merger 3.0，语言模型线性层前向加 dgrad 2 × 62.0 = 124、attention 3 × 4.95 = 14.8，合计 191。D 保存的激活更多：ViT 与语言模型都要为反向保存激活；B 只有语言模型保存（ViT 在训练模块之前，不建图）。详见[第七章](#七模型里面的冻结模块反向走多远)。
   </details>

7. 用 Megatron-Bridge 的 FLUX 预处理脚本离线算 T5 嵌入训练，再用 diffusers 的 `FluxPipeline` 推理，编码一致吗？至少指出两处差别。

   <details markdown="1">
   <summary>答案</summary>
   不一致。预处理脚本用 fp32 的 T5 并传 `attention_mask`；`FluxPipeline` 用模型加载的 dtype（通常 bf16），调 T5 时不传 `attention_mask`。不传 mask 时有效 token 也会注意到填充位，所以连有效位置的输出都不同。冻结编码器的误差每次都一样，DiT 学到的是训练时那种编码。详见[第八章](#八冻结模块的精度)。
   </details>

8. 同一个 FLUX 训练，编码每步 0.44 s、DiT 每步 3.34 s，有 64 张训练卡。改成单独的编码集群要几张编码卡？总的 GPU 时间省了吗？什么情况下应该改成预先算好？

   <details markdown="1">
   <summary>答案</summary>
   64 × 0.44 ÷ 3.34 ≈ 8.4，至少 9 张。总的 GPU 时间没省：编码的算力从训练卡挪到了编码卡，还因为取整略多一点。省下的是训练卡的显存，以及两边互相牵制的并行方式。数据要训很多轮、随机裁剪等增强可以固定、存储又付得起时，改成预先算好，编码只付一次。详见[第四章](#四模型外面的冻结模块五种放法)。
   </details>

9. 单卡给一个冻结的 DiT 训 LoRA，开了激活重算，第一步的梯度范数是 0。最可能的原因是什么，怎样改？为什么同样的配置改成两段流水线并行后，梯度又不是 0 了？

   <details markdown="1">
   <summary>答案</summary>
   主干全冻结，进第一段重算的 hidden states 不需要梯度，autograd 就不为这一段建图，段里的 A、B 得不到梯度，后面各段连锁如此。让第一段的输入 `requires_grad_(True)`，或用 `use_reentrant=False` 的重算。两段流水线并行时，第二段的输入是从别的卡收来的，框架把它设成需要梯度，所以第二段里的 LoRA 有梯度；第一段的仍然没有。详见[第七章](#七模型里面的冻结模块反向走多远)。
   </details>

[^q0]: 每卡数字（T5-XXL 编码器 4.76B，bf16 8.87 GiB；每卡每步 32 × 512 = 16,384 个 token，前向 155 TFLOPs，MFU 0.4 时 0.39 s），按公式估算。每卡一份：常驻 8.87 GiB，无通信，0.39 s，整步峰值约 38 GiB。FSDP 分片：分片 1.11 GiB 加不重新分片的根 0.25 GiB，常驻 1.35 GiB；每步经 NVLink 收 8.1 GB，每块搬 1.1 ms、算 16 ms，藏在计算后面，时间仍约 0.39 s，整步峰值约 31 GiB。CPU offload：FSDP 分片加 offload 时卡上只剩根 0.25 GiB，每卡每步再经 PCIe 搬 1.2 GB，也藏得住；整份 offload 每卡每步搬 9.5 GB，不逐块预取时多 0.19 s，8 卡并发受主机内存带宽限制。单独的编码集群：训练卡上为零，整步峰值约 29 GiB，一步从约 3.78 s 降到 3.34 s，每步从网络收 129 MiB，约 1 张编码卡供 7.6 张训练卡，总的 GPU 时间不省。预先算好：训练卡上同样为零、同样快 12%，而且只编码一次，代价是每样本 4 MiB 的存储、固定下来的数据增强与验证时仍要的编码器。藏得住的条件是每卡每步 token 数 $$T > \eta \cdot \text{峰值} / \text{带宽}$$：NVLink 约 1,300，PCIe 约 7,900。所以先 FSDP 分片；增强可以固定时预先算好，编码器太大、增强又要保留时用编码集群。峰值按 VAE 已关梯度计，torchtitan v0.5.0 默认没关，前三种各高约 3 GiB。详见[第四章](#四模型外面的冻结模块五种放法)与[第五章](#五一步的峰值在哪怎样选)。

[^q1]: 在训练模块之前（Qwen3-VL 第一阶段的 ViT、FLUX 的文本编码器）：参数与输入都不需要梯度，autograd 不建图、不存激活，反向不进入，只付前向。在训练模块之后（第一阶段的语言模型）：输入来自可训练的 merger，要建图、要存激活，反向必须穿过全部 36 层与 `lm_head` 才能把梯度送到 merger 与第 0 到 2 层的 deepstack merger，每层只算 dgrad、不算 wgrad；TP 的 dgrad all-reduce 照做。所以第一阶段只训 1.6 亿参数，每样本算量 16.4（ViT 前向）+ 3.0（merger）+ 138.8（语言模型前向、线性层 dgrad 与 attention 反向）≈ 158 TFLOPs，仍是全量 253 TFLOPs 的 62%；参数与优化器状态从 147 GiB 降到 18.7 GiB。与训练参数交错（LoRA）：梯度要传到第一层的 A、B，冻结的主干每层都要算 dgrad，而且 A 的 wgrad 要用线性层的输入，激活一点不省；FLUX.1-dev 的参数侧从 177 GiB 降到约 23 GiB，算量还有全量的 76%。详见[第七章](#七模型里面的冻结模块反向走多远)。

[^q2]: 只改一个布尔值 `requires_grad=False`，其余都由它推出：autograd 在算子的输入都不需要梯度时不建图，建图时按 `should_compute_output` 只保存会用到的输入；Megatron 的 DDP 构造时只为可训练参数分配 `_ParamAndGradBuffer`（fp32 梯度 4 字节 / 参数）并挂梯度 hook，`_get_param_groups` 只把它们放进优化器参数组（fp32 主参数与 Adam 12 字节 / 参数）；`ColumnParallelLinear` / `RowParallelLinear` 遇到冻结权重改用 `LinearWithFrozenWeight`，只保存权重、反向只算 dgrad。这些在构造时决定，所以冻结要在包 DDP 之前（Megatron-Bridge 在 `provide()` 里调 `freeze`），换阶段要重建。Qwen3-VL 的 `freeze` 在冻结视觉而不冻结投影时，把 merger 与 3 个 deepstack merger（共 1.6 亿参数）设回可训练。漏关一个参数不报错：torchtitan 的 VAE 没有 `requires_grad_(False)`，编码又不在 `no_grad` 里，按结构估算每卡在编码那一刻多占约 15 GiB；这时 DiT 还没有激活，整步峰值只高约 3 GiB。详见[第三章](#三冻结在源码里改了什么)。

[^q3]: CLIP 的计算与通信比低，分片省下的又太少。计算与通信比就是每卡每步过模块的 token 数：CLIP 每样本 77 token，$$T = 2{,}464$$，是 T5（16,384）的 1/6.6；每块计算 0.09 ms，12 MB 的 all-gather 受启动延迟支配。更关键的是分片只省 0.2 GiB，不到 80 GB 的 0.3%，而 T5 分片省 7.5 GiB。VAE 编码器 34M 参数，同理每卡一份。详见[第六章](#六torchtitan-怎样放编码器t5-分片clip-不分片)。

[^q4]: 能用，但训练与推理必须一致。冻结编码器的误差不是噪声：同一句 prompt 每次得到同一个有误差的向量，DiT 会把它学进去；所以推理时换精度、换调用方式（如是否传 `attention_mask`），条件就偏了。拿推理用的 FP8 权重现算训练嵌入，推理也得一直用 FP8。代价随放法变：每卡一份时 FP8 省 4.4 GiB、fp32 多 8.87 GiB；FSDP 分片后 FP8 只省 0.55 GiB，不值得；预先算好时精度只付一次离线计算，Megatron-Bridge 的 FLUX 预处理直接用 fp32。torchtitan 的编码器在 FSDP 时用 bf16、否则 fp32，同一配置单卡与多卡的编码精度不同。详见[第八章](#八冻结模块的精度)。
