---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（04）：冻结模块放在哪——文本编码器、VAE 与冻结的 ViT"
subtitle: "Where Frozen Modules Live: Text Encoders, VAEs and Frozen ViTs"
date: 2026-08-27
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：torchtitan 从 v0.3.0 更新到 v0.5.0，Megatron-Bridge 从 v0.7.1 更新到 v0.8.0，Megatron-LM f95792a 更新到 Megatron Core 0.21.0，PyTorch 从 v2.14.0 更新到 v2.16.0，diffusers 从 v0.40.0 更新到 v0.44.0。结论变了一处：VAE 没关梯度时多存的激活只在编码那一刻占显存，不再和 DiT 的激活同时存在，显存账全部重算（第三章第 5 节、第五章第 4 节）。

LLM 训练里，模型的每一个参数都在训练：混合精度加 Adam，每个参数在卡上要 16 到 18 字节，每个 token 过一个参数要 6 次浮点运算（前向 2 次、反向 4 次），[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)的整本显存账都建在这个前提上。多模态与生成模型的训练打破了它：模型里有一大块参数**只做前向、从不更新**。

- 文生图的 FLUX.1-dev：训练的是 11.9B 的 [DiT](# "tip: Diffusion Transformer，用 Transformer 做去噪网络的扩散模型主干。")，[T5-XXL](# "tip: Google 的 T5 v1.1 XXL，这里只用它的编码器部分（24 层、宽 4096），把 prompt 编码成 512 × 4096 的序列。") 文本编码器（4.76B）、[CLIP](# "tip: OpenAI 的 CLIP ViT-L/14，这里只用它的文本编码器（12 层、宽 768），输出一个 768 维的池化向量。") 文本编码器（0.12B）和 [VAE](# "tip: Variational Autoencoder，变分自编码器：训练时用编码器把图像压成 latent，生成时用解码器还原。")（0.08B）都冻结，它们每步只负责把文本和图像变成 DiT 的输入；
- [VLM](# "tip: Vision-Language Model，视觉语言模型：视觉编码器 + 投影层 + LLM。") 的 Qwen3-VL-8B：第一阶段冻结视觉编码器（0.41B）和语言模型（8.19B），只训连接两者的 merger（0.16B），冻结的部分反而占了 98%。

贯穿全篇的例子是 torchtitan v0.5.0 的 `flux_dev` 默认配置：8 张 H100 用 [FSDP](# "tip: Fully Sharded Data Parallel，完全分片数据并行：参数、梯度、优化器状态都按卡切开，用到某层时再 all-gather 收齐。")（分片度 8）训 FLUX.1-dev，图像 256²，每卡每步 32 个样本，T5 文本 512 个 token，全量激活重算。第六章换成 Megatron-Bridge v0.8.0 的 Qwen3-VL-8B 预训练配方，看冻结发生在训练模块内部时的情形。本文的核心问题是：

> **8 张 H100 用 FSDP 训 FLUX，T5-XXL 每卡放一份、FSDP 分片、CPU offload、预先算好，四种放法各占多少显存、每步多花多少时间？[^q0] torchtitan 为什么只分片 T5、不分片 CLIP？[^q1] 冻结一个模块，在源码里改了哪几处？[^q2] 冻结的模块在训练模块之前与之后，反向各走多远、各存不存激活？[^q3] 冻结模块用什么精度编码，推理用的 bf16 或 FP8 权重能不能直接拿来？[^q4]**

> **冻结的模块不进优化器、不产生梯度，账上只剩三项：权重占的显存、每步前向的时间、分片或 offload 时搬运权重的字节。四种放法就是在这三项与存储之间挪；冻结的位置决定的则是另一件事——反向要不要穿过它。**

## 一、总览

本文按**冻结模块在哪里**来组织。冻结模块有两种：一种在训练的模型**外面**，只给它产生输入（T5、CLIP、VAE 编码器），问题是把它放在哪、怎样分片；另一种在训练的模型**里面**，梯度要不要穿过它取决于它在训练模块的前面还是后面（Qwen3-VL 冻结的 [ViT](# "tip: Vision Transformer，把图像切成 patch 当 token 的 Transformer 视觉编码器。") 与语言模型）。第二章先算冻结模块比 LLM 训练多出来的账；第三、四章处理外面的冻结模块：四种放法的账，以及 torchtitan 的取舍；第五、六章处理里面的冻结模块：冻结在源码里改了什么，反向走多远；第七章是两种都要面对的精度问题；第八章把三个框架对照一遍。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从冻结模块的账，到外面的冻结模块怎样放、里面的冻结模块反向走多远
flowchart TB
    C2["<b>冻结模块的账（第二章）</b><br/>• 每参数 2 字节、每 token 2 FLOP，没有梯度与优化器状态<br/>• torchtitan 每步现算 T5、CLIP、VAE 编码"]
    subgraph OUT["外面的冻结模块（第三、四章）"]
        direction TB
        C3["<b>四种放法的账（第三章）</b><br/>• 每卡一份、FSDP 分片、CPU offload、预先算好<br/>• 搬运藏得住的条件：每卡每步 token 数 T > η·峰值 / 带宽"]
        C4["<b>torchtitan 的选择（第四章）</b><br/>• T5 按 block 分片，CLIP 不分片<br/>• 根不重新分片、offload 开关连着 DiT"]
        C3 -- "一个框架怎样取舍" --> C4
    end
    subgraph IN["里面的冻结模块（第五、六章）"]
        direction TB
        C5["<b>冻结在源码里改了什么（第五章）</b><br/>• requires_grad 决定建不建图、存不存激活<br/>• Megatron 的梯度 buffer、优化器参数组、冻结线性层"]
        C6["<b>反向走多远（第六章）</b><br/>• Qwen3-VL 第一阶段只训 merger<br/>• 冻结在之前不进反向，在之后要穿过"]
        C5 -- "冻结之后梯度怎样流" --> C6
    end
    C7["<b>冻结模块的精度（第七章）</b><br/>• 编码误差是条件的偏移<br/>• 训练与推理的编码要一致"]
    C8["<b>实现对照与练习（第八章）</b><br/>• torchtitan、Megatron-Bridge、diffusers<br/>• 四种放法的账本脚本"]
    C2 -- "外面的冻结模块：放在哪" --> C3
    C4 -- "里面的冻结模块：怎样冻结" --> C5
    C6 -- "两种冻结模块都要定精度" --> C7
    C7 -- "三个框架各放在哪" --> C8
    classDef ledger fill:#eceff1,stroke:#607d8b;
    classDef outside fill:#fff3e0,stroke:#b45309;
    classDef inside fill:#e3f2fd,stroke:#1565c0;
    classDef both fill:#e8f5e9,stroke:#2e7d32;
    classDef cmp fill:#f5f5f5,stroke:#616161;
    class C2 ledger;
    class C3,C4 outside;
    class C5,C6 inside;
    class C7 both;
    class C8 cmp;
```

**说明**：

- **冻结模块的账**：冻结参数与训练参数放在同一本账上：每参数字节数、每 token 的 FLOPs，以及 torchtitan 一步里三个冻结模块各占多少（[第二章](#二冻结模块的账只剩权重与前向)）。
- **四种放法的账**：外面的冻结模块每卡一份、FSDP 分片、CPU offload、预先算好，各自的显存、通信与时间（[第三章](#三四种放法的账)）。
- **torchtitan 的选择**：为什么只分片 T5、CLIP 不分片（[第四章](#四torchtitan-怎样放编码器t5-分片clip-不分片)）。
- **冻结在源码里改了什么**：里面的冻结模块，`requires_grad` 一个开关在 autograd、DDP、优化器里各改了什么（[第五章](#五冻结在源码里改了什么)）。
- **反向走多远**：冻结在 merger 之前与之后的反向范围（[第六章](#六冻结在训练模块之前与之后反向走多远)）。
- **冻结模块的精度**：两种冻结模块都要定编码用什么精度，训练与推理要一致（[第七章](#七冻结模块的精度)）。
- **实现对照与练习**：三个框架的对照与四种放法的账本脚本（[第八章](#八实现对照与练习)）。

四种放法的账先放在这里（T5-XXL，每卡数字，按公式估算，推导在第三章）：

| 放法 | T5 常驻显存 | 每步搬运 | 每步编码时间 | 代价落在哪 |
|---|---:|---|---:|---|
| 每卡一份 | 8.87 GiB | 无 | 0.39 s | 显存 |
| FSDP 分片（torchtitan 默认） | 1.35 GiB | NVLink all-gather 8.1 GB，藏在计算后面 | 0.39 s | 通信，几乎免费 |
| FSDP + CPU offload | 0.25 GiB | 另加 PCIe H2D 1.2 GB | 0.39 s | 主机内存 1.2 GB / 卡 |
| 预先算好 | 0 | 每步多读 129 MiB | 0 | 存储与数据增强 |

Table: T5-XXL 四种放法的每卡账（torchtitan flux_dev 默认配置）

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 冻结模块的账 | LLM 训练里每个参数都在训练<br/>冻结参数只剩权重和前向<br/>torchtitan 训 FLUX 的一步 |
| 三 | 四种放法的账 | 每卡一份<br/>FSDP 分片与藏得住的条件<br/>CPU offload<br/>预先算好<br/>两个时刻的显存与时间<br/>编码器变大以后 |
| 四 | torchtitan 怎样放编码器 | 按 block 分片 T5<br/>CLIP 不分片的账<br/>根不重新分片<br/>offload 开关连着 DiT |
| 五 | 冻结在源码里改了什么 | `requires_grad` 与 autograd<br/>Megatron 的梯度 buffer、优化器参数组、冻结线性层<br/>Qwen3-VL 的 `freeze()`<br/>torchtitan 的 VAE 编码 |
| 六 | 反向走多远 | Qwen3-VL 的三段与 deepstack<br/>第一阶段的反向范围<br/>四种冻结组合的算量与显存<br/>省不掉的通信 |
| 七 | 冻结模块的精度 | 三个框架的编码精度<br/>编码误差不会被平均掉<br/>精度的代价随放法变 |
| 八 | 实现对照与练习 | 实现对照表<br/>账本脚本<br/>实践建议 |
| 九 | 本文小结 |  |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、冻结模块的账：只剩权重与前向

### 1. LLM 训练里每个参数都在训练

LLM 训练的账只需要最小集（推导在[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)）：

- **显存**：bf16 权重 2 字节，梯度 2 或 4 字节，fp32 主参数 4 字节，Adam 的两个矩 8 字节，合计 16 或 18 字节 / 参数；FSDP 或分布式优化器把后几项分到各卡；
- **算量**：每个 token 过一个参数，前向 2 FLOP，反向 4 FLOP（对输入的梯度 dX 与对权重的梯度 dW 各 2），合计 6；
- **激活**：前向为反向保存的中间结果，随 token 数线性增长，用激活重算换时间。

这三项对模型里每个参数都成立，所以 LLM 训练里没有「放法」这个问题：所有参数都按同一种方式切分。

### 2. 冻结参数只剩权重和前向

冻结的参数没有梯度、没有主参数、不进优化器，账上只剩 bf16 权重。它要不要进反向，看它在训练模块的哪一边：

| 参数 | 每参数显存 | 每 token FLOPs | 为反向保存激活 | 例子 |
|---|---:|---:|---|---|
| 训练的参数 | 16–18 字节 | 6（前向 2 + dX 2 + dW 2） | 是 | FLUX 的 DiT、Qwen3-VL 的 merger |
| 冻结，在训练模块**之前** | 2 字节 | 2（只有前向） | 否 | T5、CLIP、VAE 编码器、Qwen3-VL 第一阶段的 ViT |
| 冻结，在训练模块**之后** | 2 字节 | 4（前向 + dX） | 是，冻结线性层的输入可以不存 | Qwen3-VL 第一阶段的语言模型 |

Table: 训练参数与两种冻结参数的每参数账

**说明**：

1. **在之前的冻结模块，只付前向。**它的输出是训练模块的输入，梯度传到训练模块的第一层就停了，没有任何东西需要它的梯度。这正是第三、四章讨论的文本编码器与 VAE。
2. **在之后的冻结模块，要付前向与 dX。**loss 在它后面，训练模块的梯度必须穿过它才能传回来；它省下的只是 dW 与优化器状态。第六章的 Qwen3-VL 第一阶段就是这种。
3. **冻结模块的 2 字节没有被任何并行方式自动分掉。**[DDP](# "tip: Distributed Data Parallel，数据并行：每卡一份完整模型，反向后对梯度做 all-reduce。") 下每卡一份，FSDP 只分被 `fully_shard` 包过的模块；冻结的编码器要不要分、怎样分，是训练代码自己决定的事。

### 3. torchtitan 训 FLUX 的一步：编码器每步现算

torchtitan 的 FLUX 训练把 T5、CLIP、VAE 都放在训练卡上，每一步先编码、再训练。编码与加噪都在 `FluxModel.preprocess_inputs` 里：

```python title="torchtitan/models/flux/model.py：FluxModel.preprocess_inputs（v0.5.0，节选）"
input_dict["image"] = input_dict.pop("labels")
# !ref encode +7
input_dict = preprocess_data(
    device=input_dict["image"].device,
    dtype=dtype,
    autoencoder=autoencoder,
    clip_encoder=clip_encoder,
    t5_encoder=t5_encoder,
    batch=input_dict,
)

image_encodings = input_dict["img_encodings"]
...
# !ref nograd +4
with torch.no_grad(), torch.device(image_encodings.device):
    noise = torch.randn_like(image_encodings)
    timesteps = torch.rand((batch_size,))
    sigmas = timesteps.view(-1, 1, 1, 1)
    latents = (1 - sigmas) * image_encodings + sigmas * noise
```

`preprocess_data` 依次调三个冻结模块：

```python title="torchtitan/models/flux/utils.py：preprocess_data（v0.5.0，节选）"
clip_tokens = batch["clip"].squeeze(1).to(device=device, dtype=torch.int)
t5_tokens = batch["t5"].squeeze(1).to(device=device, dtype=torch.int)

clip_text_encodings = clip_encoder(clip_tokens)
t5_text_encodings = t5_encoder(t5_tokens)

if autoencoder is not None:
    images = batch["image"].to(device=device, dtype=dtype)
    img_encodings = autoencoder.encode(images)
    batch["img_encodings"] = img_encodings.to(device=device, dtype=dtype)
```

**说明**：

- [编码](#encode)每步把一个 batch 的 token 与像素交给三个冻结模块，输出是 CLIP 的池化向量 $$[32, 768]$$、T5 的序列 $$[32, 512, 4096]$$ 与 VAE latent $$[32, 16, 32, 32]$$；
- [加噪](#nograd)在 `torch.no_grad()` 里，但上面的编码不在：编码器是否建图，全靠各自参数的 `requires_grad`，第五章会看到这里漏了一个；
- 编码器每步现算的代价是第三章要算的账；它换来的是数据管线最简单：数据加载只解码、裁剪、分词，随机裁剪与 [CFG](# "tip: Classifier-Free Guidance，无分类器引导：训练时以一定概率把文本条件换成空文本，让模型同时学会有条件与无条件的预测。") 置空每轮都重新抽。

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
2. **T5 是三个冻结模块里唯一值得讨论放法的。**它的权重是另外两个合计的 23 倍，算量是 17 倍；后面三章的「放法」基本是在说 T5。
3. **CFG 置空让 44.7% 的 T5 编码算的都是同一个空字符串。**空文本的编码每次都一样，可以缓存一份直接拼进 batch，省下近一半的 T5 前向；torchtitan 没有这样做，但这是现算方案里最便宜的一项优化。

### 4. 小结

1. **冻结参数每个只占 2 字节，没有梯度与优化器状态**；在训练模块之前只付前向，在之后还要付 dX。
2. **torchtitan 的 FLUX 训练每步现算三个冻结模块**，三者在 256² 时约占一步时间的 12%（T5 占其中九成）、权重 8.87 GiB，是唯一值得讨论放法的冻结模块。

## 三、四种放法的账

这一章只看 T5-XXL，问一个问题：它的 8.87 GiB 权重和每步 155 TFLOPs 的前向，放在哪最省。

### 1. 每卡一份

最直接的放法：8 张卡各放一份完整的 bf16 权重，每步各自编码自己那 32 个样本。

- **显存**：每卡 8.87 GiB，整个训练期间常驻；
- **通信**：无；
- **时间**：0.39 s 的前向，和其他放法一样。

8.87 GiB 换算成别的东西：在全量重算下，DiT 每个 256² 样本的激活约 0.33 GiB（57 层的输入 8.0 GiB 加一层重算时的工作集 2.4 GiB，除以 32），省下这 8.87 GiB 中的 7.5 GiB，每卡能多放二十多个样本；VAE 没关梯度时，一步的峰值在编码那一刻（本章第 5 节），每样本约 0.49 GiB，能多放约 15 个。**每卡一份的代价全在显存上，而显存在训练里换的是 batch。**

### 2. FSDP 分片：通信藏不藏得住看每步的 token 数

把 T5 的每个 block 用 FSDP 分到 8 卡，每卡只存 1/8；前向算到某个 block 时，先 all-gather 收齐这个 block 的完整参数，算完立刻释放。冻结模块没有反向，所以这一来一回只有前向这一次。用 Python 循环写出来：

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

[第 3 行](#gather)每块每卡要收的字节是这一块 bf16 参数的 7/8，[第 5 行](#free)释放之后显存里只剩分片。GPU 上算第 i 块时，第 i+1 块的 all-gather 已经在另一条 stream 上开始了：CPU 下发 kernel 比 GPU 执行快，不等第 i 块算完就走到第 i+1 块。这是 FSDP2 的默认重叠，前提是 T5 的前向里没有让 CPU 停下来等 GPU 的操作；显式预取要调用 `set_modules_to_forward_prefetch`，torchtitan 只给 DiT 这类训练的模型设了，没有给 T5 设。所以只要**每块的计算时间比 all-gather 长**，通信就藏在计算后面。这个条件可以写成一个数：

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

**算一下 T5**：每卡每步 32 个样本 × 512 个 token，$$T = 16{,}384$$，是 [NVLink](# "tip: NVIDIA 的卡间高速互联；H100 SXM 每卡 NVLink 带宽 900 GB/s（双向合计）。") 门槛的 12 倍。每块参数 1.93 亿、bf16 386 MB，每卡收 7/8 即 338 MB，在 300 GB/s 上 1.1 ms；每块的计算 155 TFLOPs ÷ 24 块 ÷（0.4 × 989 TFLOPS）= 16 ms。一步合计收 8.1 GB，只有第一块的 1.1 ms 露在外面。

- **显存**：分片 4.76B ÷ 8 × 2 字节 = 1.11 GiB，加上第四章要讲的根模块 0.25 GiB，常驻 1.35 GiB；前向时临时多出正在算和提前收的两块，约 0.7 GiB，但这时 VAE 还没有开始编码，DiT 的激活也还没有产生，不抬高这一步的峰值；
- **通信**：每步每卡经 NVLink 收 8.1 GB；
- **时间**：几乎不变。

假设把分辨率换成 1024²、每卡 4 个样本：$$T = 4 \times 512 = 2{,}048$$，仍高于 NVLink 的 1,319，每块计算 2.0 ms、搬运 1.1 ms，FSDP 分片照样藏得住。

### 3. CPU offload：冻结权重只搬上来、不搬回去

把权重放在主机内存里，用到时经 [PCIe](# "tip: 主机与 GPU 之间的总线；H100 SXM 是 PCIe Gen5 ×16，理论 64 GB/s（单向）。") 搬上卡。冻结的权重从不更新，所以 offload 是**单向**的：用完直接释放显存，不必像训练参数那样把梯度或新权重搬回主机。分两种做法：

**1、整份 offload。**每张卡在主机里各有一份完整的 T5，编码时逐块搬上来，推理引擎的模型级 offload（[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)）属于这一种。每卡每步 [H2D](# "tip: host-to-device，主机内存到显存的拷贝。") 9.5 GB；$$T = 16{,}384$$ 高于 PCIe 门槛 7,912，逐块预取时每块搬运 7.7 ms、计算 16 ms，理论上藏得住。但 8 张卡同时从主机内存拷 76 GB，主机内存带宽和 PCIe 交换芯片是共享的，单卡 50 GB/s 在 8 卡并发时达不到；而且不逐块预取、整份搬完再算的话，每步多 0.19 s。主机内存每卡一份 pinned 9.5 GB，8 卡 76 GB。

**2、FSDP 分片 + offload。**每卡的 1/8 分片放在主机内存（pinned），用到某块时先把自己那 1/8 经 PCIe 搬上来，再在卡间 all-gather，这是 PyTorch `CPUOffloadPolicy` 的做法（文档原文：sharded parameters are copied host-to-device before all-gather）。每卡每步 PCIe 只搬 1.2 GB，NVLink 照旧 8.1 GB，两段都藏得住；整机主机内存只占 9.5 GB。

假设还是 1024²、每卡 4 个样本：$$T = 2{,}048$$ 低于 PCIe 门槛，整份 offload 每块搬运 7.7 ms、计算只有 2.0 ms，T5 那一段从 0.05 s 变成约 0.19 s，多出 0.14 s，是 DiT 一步（约 3.0 s）的 5%；FSDP 分片 + offload 每块只搬 1/8 即 1.0 ms，仍藏得住。**offload 的代价也看 $$T$$，只是门槛比 NVLink 高 6 倍；先分片再 offload，PCIe 上的字节就少了 8 倍。**

### 4. 预先算好：卡上为零，账转给存储

第四种放法是不放：离线把整个数据集过一遍 T5、CLIP 与 VAE，把输出存下来，训练时直接读。卡上没有编码器、没有编码的计算，一步少 0.44 s（T5 0.39 s、VAE 0.04 s），编码那一刻的显存尖峰也没有了。账转到了三个地方（存储与 I/O 的详细账在[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)）：

1. **存储**：每样本 T5 嵌入 $$512 \times 4096$$ 个 bf16 = 4 MiB，latent 32 KiB，CLIP 池化向量 1.5 KiB；每卡每步多读 129 MiB，一步 3.34 s 时每卡 39 MiB/s。torchtitan 调 T5 时不传 `attention_mask`，填充位也会注意到有效 token，512 个位置的输出都随样本变，不能只存有效长度；
2. **每轮都变的数据增强做不了**：随机裁剪在预处理时就固定了；VAE 的 `DiagonalGaussian` 每次编码都重新采样，预先算好要么只存均值、要么存均值与方差（latent 翻倍）训练时再采样；CFG 置空要另存一份空文本的嵌入；
3. **验证还要编码器**：torchtitan 的 validator 复用训练时的 T5、CLIP 与 VAE，预先算好之后，验证集的 prompt 也得预先编码，VAE 解码器仍要上卡。

### 5. 四种放法在两个时刻的显存与时间

一步里显存有两个高点：VAE 编码刚结束时，和 DiT 反向刚开始时。把 T5 的四种放法放回一张卡的完整显存里，两个时刻各画一条：

![T5-XXL 四种放法下，一张 H100 在 VAE 编码时与 DiT 反向开始时的显存（torchtitan 训 FLUX.1-dev，按公式估算）](/img/in-post/frozen-encoders-placement-and-precompute-per-gpu-memory.svg)

| 放法 | VAE 编码时 | DiT 反向开始时 | 一步的峰值 |
|---|---:|---:|---:|
| 每卡一份 | 41.4 GiB | 38.3 GiB | 41.4 GiB |
| FSDP 分片 | 33.9 GiB | 30.8 GiB | 33.9 GiB |
| FSDP + offload | 32.8 GiB | 29.7 GiB | 32.8 GiB |
| 预先算好 | 无编码 | 29.0 GiB | 29.0 GiB |

Table: T5-XXL 四种放法在两个时刻的每卡显存（按公式估算）

**说明**：

1. **两个时刻共有的是 DiT 的参数与 Adam 状态**：按 FSDP 分到 8 卡后每卡 16.6 GiB（11.9B × 12 字节 ÷ 8）。梯度此时还没有：每步开头清成 `None`，反向时才逐层产生，全部到齐要再加 5.5 GiB，那时激活已经放完，合计约 24 GiB，不是峰值。
2. **VAE 编码时多出 15.5 GiB**：VAE 没有关梯度，autograd 为 32 张图保存了每一层的中间结果（第五章第 4 节）。编码结果交出之后，这部分就释放了。
3. **DiT 反向开始时多出 12.4 GiB**：全量重算下的激活约 10.4 GiB，FSDP 临时收齐的 DiT 层与梯度约 2 GiB。
4. **默认配置的峰值在编码那一刻**（33.9 对 30.8 GiB）。给 VAE 关掉梯度之后，编码那一刻降到约 21 GiB，峰值回到反向的 30.8 GiB：释放的是 15 GiB，整步峰值只降约 3 GiB。
5. **T5 的放法在两个时刻省的一样多**：每卡一份比 FSDP 分片多 7.5 GiB，是唯一的大台阶；分片再加 offload 又省 1.1 GiB；预先算好在反向时再省 0.65 GiB（T5 的根与 CLIP、VAE），还去掉了编码那个高点，峰值比 FSDP + offload 低 3.8 GiB。
6. **时间上前三种一样**，都是 0.39 s 的 T5 前向加上藏起来的搬运；只有预先算好把编码的 0.44 s 整个拿掉，一步从约 3.78 s 降到约 3.34 s，快 12%。

### 6. 编码器变大以后

T5-XXL 的 9 GiB 在 80 GB 的卡上还能每卡一份。新的文生图模型把更大的模型当文本编码器：

| 模型 | 文本编码器 | 参数 | bf16 权重 | 每卡一份占 80 GB 的 |
|---|---|---:|---:|---:|
| FLUX.1-dev | T5-XXL 编码器 | 4.76B | 8.9 GiB | 11% |
| Wan2.1 | umT5-XXL 编码器 | 5.7B | 10.6 GiB | 13% |
| Qwen-Image | Qwen2.5-VL-7B | 8.3B | 15.4 GiB | 19% |
| FLUX.2 [dev] | Mistral Small 3（`Mistral3ForConditionalGeneration`） | 约 24B | 约 45 GiB | 56% |

Table: 几个文生图 / 文生视频模型的文本编码器（参数按 config 结构计算；FLUX.2 [dev] 按模型卡）

**说明**：

- 编码器到了几十 GiB，每卡一份就不再是选项，只剩 FSDP 分片、offload 与预先算好；
- LLM 当编码器时，每样本的文本 token 数与 T5 同一量级，$$T$$ 不变，所以第 2 节的结论照样成立：**FSDP 分片的通信藏得住，变大的只是每卡那 1/8**；
- umT5 的词表有 25.6 万，embedding 就有 1.05B 参数，第四章会看到它在 torchtitan 的写法下每卡常驻 2 GiB。

### 7. 小结

1. **藏得住的条件是每卡每步的 token 数 $$T > \eta \cdot \text{峰值} / \text{带宽}$$**：NVLink 上约 1,300，PCIe 上约 7,900。T5 在默认配置下 $$T = 16{,}384$$，分片与 offload 的搬运都几乎免费。
2. **一步的显存有两个高点**：VAE 编码时与 DiT 反向开始时。默认配置下前者更高（33.9 对 30.8 GiB），因为 VAE 没有关梯度。
3. **FSDP 分片是性价比最高的一步**：每卡从 8.87 GiB 降到 1.35 GiB，时间不变；offload 再省 1.1 GiB，代价是主机内存与 batch 变小时暴露的 PCIe 时间。
4. **预先算好是唯一省时间的放法**，256² 时省一步的 12%，代价是存储、固定下来的数据增强与验证时还要的编码器。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：冻结编码器放法的选择：先看数据增强与编码器是否固定，再看显存与每卡每步的 token 数 T
flowchart TB
    Q1{"增强与编码器都固定？"}
    Q2{"省下的显存换不来更大的 batch？"}
    Q3{"分片后显存还紧？"}
    Q4{"T > 7,900？"}
    P["<b>预先算好</b><br/>• 卡上为零，省掉编码时间<br/>• 存储与 I/O 见《数据管线》"]
    R["<b>每卡一份</b><br/>无通信"]
    F["<b>FSDP 分片</b><br/>T > 1,300 时通信藏得住"]
    O["<b>FSDP 分片 + offload</b><br/>• PCIe 每卡只搬 1/8<br/>• 主机内存每卡 1.2 GB"]
    Q1 -- "是，且存储付得起" --> P
    Q1 -- "否" --> Q2
    Q2 -- "是" --> R
    Q2 -- "否" --> Q3
    Q3 -- "否" --> F
    Q3 -- "是" --> Q4
    Q4 -- "是" --> O
    Q4 -- "否" --> F
```

## 四、torchtitan 怎样放编码器：T5 分片、CLIP 不分片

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

分不分片，看两件事：搬运藏不藏得住，省下多少显存。第三章的公式说前者只取决于每卡每步的 token 数 $$T$$，两件事都可以直接算：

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

传给 [`cpu_offload`](#offload) 的是配置项 `parallelism.fsdp_enable_cpu_offloading`，它同时也是 DiT 的开关。打开它，DiT 的参数、梯度与 Adam 状态全部搬到主机内存，优化器在 CPU 上跑（`CPUOffloadPolicy` 的文档：the optimizer step runs on CPU with CPU optimizer states）。想只 offload T5，得改 `FluxTrainer.__init__`，调用 `_parallelize_encoders` 时单独传 `cpu_offload=True`，第八章的练习给出改法。

### 5. 小结

1. **torchtitan 把 T5 按 block 分片、CLIP 与 VAE 每卡一份**：T5 分片省 7.5 GiB 且通信藏得住；CLIP 分片只省 0.2 GiB、计算与通信比是 T5 的 1/6.6。
2. **FSDP2 的根不重新分片**，冻结模块没有反向，根的参数收齐后一直常驻：T5 多 0.25 GiB，umT5 多 2 GiB；显式传 `reshard_after_forward=True` 可以避免。
3. **torchtitan 的 offload 开关是全局的**，只 offload 编码器要改代码。

## 五、冻结在源码里改了什么

前两章的冻结模块在训练模型外面。这一章看「冻结」这个动作本身：一个参数被冻结之后，autograd、DDP 与优化器各自怎样知道它不用管。

### 1. requires_grad 是唯一的开关

PyTorch 里冻结就是把参数的 `requires_grad` 设成 `False`。autograd 按两条规则处理：

1. **一个算子的输入里没有任何张量需要梯度，就不建图**：输出没有 `grad_fn`，算子也不为反向保存任何东西；
2. **建了图，也只保存会用到的输入**：生成的反向代码按 `should_compute_output` 判断，比如矩阵乘 $$Y = XW$$ 里，$$X$$ 只在算 $$dW$$ 时用到，$$W$$ 不需要梯度时就不保存 $$X$$。

```python title="tools/autograd/gen_variable_type.py：guard_for 的注释（PyTorch v2.16.0，节选）"
# We don't want to save tensors if we know that they will never be used
# when computing the derivative, so we add guards to those statements
def guard_for(arg: SavedAttribute) -> str | None:
```

用一个三层的小例子看两条规则：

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
z = torch.relu(y @ W3)    # 建图（y 要梯度）；为算 dy 保存 W3 与 relu 的输出，不保存 y
z.sum().backward()        # 梯度从 z 穿过 W3 到 W2，停在 h
```

**说明**：

- [第 5 行](#before)是第三、四章的文本编码器：输入与参数都不要梯度，不建图（`h.grad_fn` 为 `None`），什么都不存，反向不会到这里；
- [第 6 行](#train)是训练模块：照常建图，为算 dW2 保存 `h`；
- [第 7 行](#after)是第六章的冻结语言模型：在训练模块之后，要建图、要保存 dX 用到的东西（`W3` 与非线性层的输入或输出），省下的只是 dW 用的输入 `y`。

### 2. Megatron：梯度 buffer、优化器参数组与冻结的线性层

PyTorch 的规则只管 autograd。Megatron-Core 的 DDP 与优化器在构造时各自再读一遍 `requires_grad`，决定给哪些参数分配状态：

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
3. **冻结的线性层换一个 autograd Function**（[分派](#frozen-dispatch)）：`LinearWithFrozenWeight` 只保存权重（[只存权重](#frozen-save)），反向只算 dX（[只算 dX](#frozen-dgrad)），省掉的正是上一节规则 2 说的 dW 与它要用的输入；但张量并行下 dX 的 all-reduce 照做（[照样 all-reduce](#frozen-ar)）。
4. **这三处都在构造或前向时读 `requires_grad`**。DDP 与优化器在包装时就把 buffer 和参数组定下了，训练到一半把某个模块的 `requires_grad` 改回 `True`，它既不会有梯度 buffer，也不会被优化器更新。换阶段（比如从只训 merger 到全量训练）要从 checkpoint 重新构建模型、DDP 与优化器。

Qwen3-VL 语言模型的 Transformer 层用的是 Transformer Engine 的线性层（层规格 `get_gpt_layer_with_transformer_engine_spec`），冻结权重怎样处理在 Transformer Engine 里，不在本文钉的版本范围内；`lm_head`（`output_layer`）是上面这个 Megatron 的 `ColumnParallelLinear`。所以下一章记账时，语言模型的激活按与全量训练相同计，是一个上限。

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

回到第二章的 torchtitan。T5 与 CLIP 在 `FluxEmbedder` 里显式冻结：

```python title="torchtitan/models/flux/hf_embedder.py：FluxEmbedder.__init__（v0.5.0，节选）"
self.hf_module = self.hf_module.eval().requires_grad_(False)
```

VAE 由 `load_ae` 加载，只做了 `load_state_dict(..., assign=True)` 与 `.to(dtype)`，没有 `requires_grad_(False)`；`preprocess_data` 又不在 `torch.no_grad()` 里。按上面的规则 1，VAE 的参数需要梯度，`autoencoder.encode(images)` 会建图，并为反向保存每个卷积、GroupNorm 与 swish 的输入。

这张图永远用不上：latent 进 DiT 之前经过的加噪在 `no_grad` 里，loss 与它不连通。它只挂在 `preprocess_inputs` 的局部变量 `image_encodings` 上，函数一返回就整个释放。所以多存的激活是一个**瞬时尖峰**：

| 时刻 | VAE 保存的激活 | DiT 的激活 |
|---|---:|---:|
| VAE 编码刚结束 | 约 15.5 GiB | 0 |
| `preprocess_inputs` 返回之后 | 0 | 0 |
| DiT 反向开始 | 0 | 约 10.4 GiB |

Table: 一步里 VAE 与 DiT 的激活各在什么时候占显存（每卡 32 个 256² 样本，按结构估算）

**15.5 GiB 是怎样算的**：按 FLUX VAE 编码器的结构（通道 128 / 256 / 512 / 512，每级 2 个残差块）逐层累加 autograd 要保存的张量，同一块存储只算一次，256² 时每个样本约 497 MiB（bf16），32 个样本约 15.5 GiB。上游修复 PR 的作者在 CPU 上用 `saved_tensors_hooks` 数过，每张图约 560 MiB，32 张 17.5 GiB，量级一致。

**对整步峰值的影响没有 15 GiB 那么大**。编码那一刻 DiT 只有参数与 Adam 状态，没有激活，两个高点一高一低：33.9 对 30.8 GiB（第三章第 5 节）。给 VAE 关掉梯度，峰值降约 3 GiB。这两个数都是估算，本文没有在 GPU 上实测。修法是两行之一：

```python title="修法（示意）：给 VAE 关掉梯度，或把编码放进 no_grad"
self.autoencoder.requires_grad_(False)          # 在 FluxTrainer.__init__ 里 load_ae 之后

with torch.no_grad():                            # 或者在 FluxModel.preprocess_inputs 里
    input_dict = preprocess_data(...)
```

上游已经在主干上给 `load_ae` 加了 `requires_grad_(False)`（[pytorch/torchtitan#6759](https://github.com/pytorch/torchtitan/pull/6759)），v0.5.0 里还没有。

这个例子说明的是：**冻结在 PyTorch 里不是模块的属性，而是每个参数的一个布尔值**，漏关一个不报错、不影响 loss，只多占显存；多占的显存会不会抬高峰值，还要看它在哪个时刻。检查办法是在编码之后看输出的 `requires_grad`：冻结编码器的输出应该是 `False`。

### 5. 小结

1. **冻结 = `requires_grad=False`**：autograd 据此决定建不建图、保存什么；Megatron 的 DDP 与优化器据此决定分配梯度 buffer 与主参数、Adam 状态，冻结的线性层换成只算 dX 的 `LinearWithFrozenWeight`。
2. **这些决定在构造时做出**，所以冻结必须在包 DDP 之前，换阶段要重建；Megatron-Bridge 在 `provide()` 里冻结，顺序正确。
3. **Qwen3-VL「只训投影」训的是 merger 加 3 个 deepstack merger，共 1.6 亿参数**。
4. **漏关一个参数不报错**：torchtitan 的 VAE 没有关梯度，按结构估算每卡在编码那一刻多占约 15 GiB，整步峰值因此高约 3 GiB。

## 六、冻结在训练模块之前与之后：反向走多远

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

`Qwen3VLModel.forward` 直接调用 `vision_model`，没有 `no_grad`；冻结的 ViT 不建图是第五章规则 1 的结果：它的参数与输入（像素 patch）都不需要梯度。merger 的参数需要梯度，从 merger 开始建图；merger 的输出写进 `combined_embeddings`，语言模型的输入于是需要梯度，冻结的 36 层也都建图。

![Qwen3-VL-8B 第一阶段的反向范围与三类参数在源码里的去向](/img/in-post/frozen-encoders-placement-and-precompute-qwen3vl-stage1.svg)

**说明**：

1. **ViT 在训练模块之前**：只做前向，不建图、不存激活，反向不进入。27 块的激活在前向里用完即释放。
2. **merger 在中间**：照常训练。它的输入来自 ViT、不需要梯度，所以反向只算它自己的 dW，不算 dX。
3. **语言模型在训练模块之后**：反向要从 loss 穿过全部 36 层和 `lm_head`，才能把梯度送到第 0 到 2 层（deepstack）与输入（merger）；每层只算 dX，不算 dW。
4. **三类参数里只有 merger 进 DDP 梯度 buffer 与优化器**，每参数 18 字节；ViT 与语言模型每参数 2 字节。全模型的参数与优化器状态从全量训练的 147 GiB（8.77B × 18 字节，按 fp32 梯度；[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)按 bf16 梯度记 16 字节，是 131 GiB）降到 18.7 GiB。

### 3. 四种冻结组合的算量与显存

一条 4096 token、装三张 1024² 图的样本，沿用[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的算例与记账方式：ViT 前向三张图 16.4 TFLOPs（不含 merger），4 个 merger 前向 0.99 TFLOPs，语言模型前向 67 TFLOPs（线性层 62.0、attention 4.95）。冻结的语言模型在 merger 之后，线性层只算 dX（2 倍前向），attention 没有权重，反向照旧（3 倍）。四种冻结组合的每样本算量：

| 组合 | 训练的模块 | ViT | merger | 语言模型 | 合计 | 相对全量 |
|---|---|---:|---:|---:|---:|---:|
| A. 第一阶段 | merger | 1 倍：16.4 | 3 倍：3.0 | 线性 2 倍、attention 3 倍：138.8 | 158 TFLOPs | 62% |
| B. 冻结 ViT | merger + 语言模型 | 1 倍：16.4 | 3 倍：3.0 | 3 倍：200.8 | 220 TFLOPs | 87% |
| C. 全量 | 全部 | 3 倍：49.2 | 3 倍：3.0 | 3 倍：200.8 | 253 TFLOPs | 100% |
| D. 冻结语言模型 | ViT + merger | 3 倍：49.2 | 3 倍：3.0 | 线性 2 倍、attention 3 倍：138.8 | 191 TFLOPs | 75% |

Table: Qwen3-VL-8B 四种冻结组合的每样本算量（按公式估算，与《负载画像》同口径）

**说明**：

1. **A 只训 0.16B 参数，算量却有全量的 62%**：语言模型的前向与 dX 一样不少，省下的只有语言模型线性层的 dW（62 TFLOPs）与 ViT 的反向（33 TFLOPs）。merger 的输入来自冻结的 ViT，其实不需要 dX，按 3 倍记偏高约 1 TFLOPs，不影响结论。
2. **冻结在之前省两份，冻结在之后省一份**：B 冻结的 ViT 在训练模块之前，省掉它整个反向（dX 与 dW，2 × 16.4 = 33 TFLOPs）；D 冻结的语言模型在训练模块之后，只省线性层的 dW（62 TFLOPs），dX 与 attention 的反向一点不少。
3. **激活跟着反向走**：A 与 D 里语言模型的激活要保存到反向，按上一章的说明以全量训练为上限计；A 与 B 里 ViT 的激活不保存。三张 1024² 图共 12,288 个 ViT token，ViT 不存激活省下的显存在 VLM 里不可忽视，分辨率翻倍时 token 涨 4 倍。

### 4. 冻结在之后省不掉的通信

第一阶段的配方用 TP 4。语言模型冻结之后，反向里每层的张量并行通信照样发生：`LinearWithFrozenWeight` 的反向在 `allreduce_dgrad` 时对 dX 做 all-reduce（第五章的代码），和全量训练一样多。省掉的只有 DDP 的梯度 reduce：只剩 merger 的 1.6 亿参数，是全量的 1.8%（8B 的配方是 4 卡 TP 4、数据并行度为 1，扩到多个副本时才有这一项）。流水线并行（PP）同理：反向时各段之间传的是激活的梯度，与参数是否冻结无关。

**冻结在之后的模块，省的是「参数侧」的一切（dW、梯度 buffer、梯度 reduce、优化器），省不掉「激活侧」的一切（前向、dX、激活保存、TP / PP 通信）。**

### 5. 小结

1. **冻结在训练模块之前，不建图、不存激活、反向不进入**；Qwen3-VL 第一阶段的 ViT 就是这种。
2. **冻结在之后，反向必须穿过**，只省 dW 与参数侧的状态；第一阶段算量 158 TFLOPs，是全量 253 TFLOPs 的 62%。
3. **TP 与 PP 的通信属于激活侧**，冻结省不掉；DDP 的梯度 reduce 只剩 merger 的 1.8%。

## 七、冻结模块的精度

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

### 2. 编码误差是条件的偏移，不会被平均掉

训练里大部分低精度误差可以当噪声：梯度的舍入在上千步里平均掉，激活的舍入被反向修正。冻结编码器的误差不一样：同一句 prompt，编码器每次输出同一个有误差的向量，DiT 学到的是「这个有误差的向量对应这张图」。所以：

1. **训练时用什么编码，推理时就要用什么编码。**DiT 在训练里适应了编码器的数值；推理时换精度、换实现，条件就偏了。
2. **编码器的调用方式也算在内。**diffusers 的 `FluxPipeline` 调 T5 时不传 `attention_mask`，torchtitan 也不传；Megatron-Bridge 的 FLUX 预处理脚本传了。两种调用下填充位的输出不同，有效位置的输出也不同（不传 mask 时有效 token 也会注意到填充位）。用预处理脚本的嵌入训练、用 `FluxPipeline` 推理，两边的条件不是同一个函数算的。
3. **推理用的 FP8 权重能拿来训练，前提是推理也一直用它。**推理部署可能把文本编码器量化到 FP8 省显存（量化的做法见[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)）；拿 FP8 的 T5 现算训练嵌入，DiT 就是对着 FP8 的条件训练的，之后发布的模型若用 bf16 的 T5 推理，反而是换了编码。

### 3. 精度的代价随放法变

| 放法 | 编码器从 bf16 换成 fp32 的代价 | 换成 FP8 的收益 |
|---|---|---|
| 每卡一份 | 每卡多 8.87 GiB，前向变慢 | 每卡省 4.4 GiB |
| FSDP 分片 | 每卡多 1.1 GiB，all-gather 字节翻倍 | 每卡省 0.55 GiB |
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

## 八、实现对照与练习

### 1. 实现对照

| 机制 | torchtitan v0.5.0（flux） | Megatron-Bridge v0.8.0 | diffusers v0.44.0（训练脚本） |
|---|---|---|---|
| 文本编码器放法 | 训练卡上每步现算；T5 按 block FSDP 分片，CLIP 每卡一份（`FluxTrainer._parallelize_encoders`） | FLUX、Wan 离线预先算好（`examples/models/flux/prepare_energon_dataset_flux.py`、`examples/models/wan/prepare_dataset/`），训练时 Energon 读 | 训练卡上每卡一份；只有一个实例 prompt 时编码一次后删掉编码器（`train_dreambooth_lora_flux.py`） |
| VAE 编码 | 每步现算，每卡一份 | 离线预先算好（latent 取均值或采样一次） | 现算，或 `--cache_latents` 缓存 `latent_dist`、每步重新采样 |
| CPU offload | `parallelism.fsdp_enable_cpu_offloading`（DiT 一起 offload） | — | 由 accelerate / DeepSpeed 配置 |
| 冻结开关 | `FluxEmbedder` 里 `requires_grad_(False)`；VAE 没有（主干已修） | provider 上 `freeze_language_model` / `freeze_vision_model` / `freeze_vision_projection`，`provide()` 里在包 DDP 之前生效 | 各模块 `requires_grad_(False)` |
| 冻结参数的状态 | 不进优化器 | 不进 `_ParamAndGradBuffer`、不进参数组；冻结线性层用 `LinearWithFrozenWeight` | 不进优化器 |
| 编码精度 | FSDP 时 bf16，否则 fp32 | FLUX 预处理 fp32，Wan 预处理 fp16 | `weight_dtype`（fp16 / bf16） |

Table: 冻结模块的放法、开关与精度在三个框架里的实现对照

### 2. 练习：四种放法的账本脚本

第三章的数字都可以用下面的脚本重算，纯 Python，在任何机器上都能跑。改 `gpus`、`batch`、`tokens` 和三个硬件常数，就能看到 $$T$$ 跨过门槛前后各种放法的变化。

```python title="frozen_placement_ledger.py：冻结编码器几种放法的每卡账（按公式估算）"
GiB = 2**30
PEAK, ETA = 989e12, 0.4          # H100 bf16 dense 峰值、MFU
NVLINK, PCIE = 300e9, 50e9       # 有效带宽，单向，字节/秒


def step_time(compute, n_blocks, bytes_per_block, bw):
    """逐块搬、与上一块的计算重叠：第一块的搬运露在外面，之后每块只露出比计算慢的部分。"""
    if bytes_per_block == 0:
        return compute
    move = bytes_per_block / bw
    blk = compute / n_blocks
    return compute + move + (n_blocks - 1) * max(0.0, move - blk)


def ledger(name, p_blk, p_root, n_blocks, flops_per_sample, gpus, batch, tokens):
    w_blk, w_root = 2 * p_blk, 2 * p_root            # bf16 字节
    w = w_blk + w_root
    compute = batch * flops_per_sample / (PEAK * ETA)
    gather = (gpus - 1) / gpus * w_blk                # 每步每卡经 NVLink 收到的字节
    shard = w / gpus                                  # 每卡自己那一片
    rows = [
        ("每卡一份", w, 0, 0, compute),
        ("FSDP 分片", shard + w_root, gather, 0,
         step_time(compute, n_blocks, gather / n_blocks, NVLINK)),
        ("FSDP + offload", w_root, gather, shard,
         step_time(compute, n_blocks, shard / n_blocks, PCIE)
         + gather / n_blocks / NVLINK),
        ("整份 offload", 0, 0, w,
         step_time(compute, n_blocks, w / n_blocks, PCIE)),
        ("预先算好", 0, 0, 0, 0.0),
    ]
    print(f"{name}：{(p_blk + p_root) / 1e9:.3f}B 参数，"
          f"每卡每步 T = {batch * tokens} token，"
          f"编码 {batch * flops_per_sample / 1e12:.1f} TFLOPs")
    print(f"  收支平衡 T* = η·峰值 / 带宽：NVLink {PEAK * ETA / NVLINK:.0f}，"
          f"PCIe {PEAK * ETA / PCIE:.0f}")
    for k, mem, nv, pc, t in rows:
        print(f"  {k:<14} 常驻 {mem / GiB:5.2f} GiB  NVLink {nv / 1e9:5.2f} GB"
              f"  PCIe {pc / 1e9:5.2f} GB  编码 {t:.3f} s")


L, d, ff = 24, 4096, 10240                            # T5-XXL 编码器
t5_blk = L * (4 * d * d + 3 * d * ff)
t5_flops = 2 * t5_blk * 512 + 4 * L * 512**2 * d
ledger("T5-XXL", t5_blk, 32128 * d, L, t5_flops, gpus=8, batch=32, tokens=512)

clip_blk = 12 * 12 * 768 * 768                        # CLIP-L 文本编码器
clip_flops = 2 * clip_blk * 77 + 4 * 12 * 77**2 * 768
ledger("CLIP-L", clip_blk, 49408 * 768, 12, clip_flops, gpus=8, batch=32, tokens=77)
```

**说明**：

- 「FSDP 分片」的常驻显存把根的 embedding 算成收齐的（第四章第 3 节）；
- `step_time` 假设下一块的搬运总能和这一块的计算重叠（CPU 下发领先于 GPU），主机侧不成为瓶颈；整份 offload 在 8 卡并发时实际会更慢；
- 把 `batch` 改成 4、T5 的 FLOPs 不变，就是第三章 1024² 的情形。

### 3. 实践建议

有 8 张 H100 的读者，可以在 torchtitan 上量出这张账：

1. **基线**：`MODULE=torchtitan_recipes.models.flux CONFIG=flux_dev NGPU=8 ./run_train.sh`，记录日志里 `memory:` 一项（指标名 `memory/max_reserved(GiB)`）与每步时间；
2. **每卡一份**：在 `_parallelize_encoders` 里跳过 T5 的两处 `fully_shard`，记录同样两项，与基线的差应接近 7.5 GiB；
3. **只 offload T5**：在 `FluxTrainer.__init__` 调用 `_parallelize_encoders` 时传 `cpu_offload=True`，DiT 的配置不动；再把每卡样本数从 32 降到 4，即 `num_tokens_per_microbatch_per_dp_rank` 从 24576 改成 3072（每个样本 768 个 token），看 PCIe 时间什么时候露出来；
4. **VAE 的梯度**：在 `load_ae` 之后加 `self.autoencoder.requires_grad_(False)`，看显存峰值降多少。按第三章的估算只降约 3 GiB；想看到那 15 GiB，要在 `preprocess_data` 前后各读一次 `torch.cuda.max_memory_allocated()`，读之前先重置峰值；
5. **预先算好**：按[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)把 T5 嵌入写成分片，训练时跳过 `preprocess_data` 里的 T5 调用，看每步时间少多少。

用 `torch.profiler` 看 T5 前向那一段的 [NCCL](# "tip: NVIDIA Collective Communications Library，GPU 集合通信库。") all-gather 是否和计算重叠，是验证第三章门槛公式最直接的办法。

## 九、本文小结

1. **冻结参数每个只占 2 字节、没有梯度与优化器状态**；在训练模块之前只付前向、不存激活，在之后还要付 dX 与激活。
2. **外面的冻结模块有四种放法**：每卡一份付显存，FSDP 分片付 NVLink 通信，offload 付 PCIe 与主机内存，预先算好付存储与数据增强。**搬运藏得住的条件是每卡每步 token 数 $$T > \eta \cdot \text{峰值} / \text{带宽}$$**，NVLink 约 1,300，PCIe 约 7,900。
3. **torchtitan 训 FLUX：T5 每卡一份 8.87 GiB，FSDP 分片后 1.35 GiB 且时间不变**，整步峰值约 34 GiB；预先算好省掉一步 12% 的时间。
4. **torchtitan 只分片 T5**：CLIP 分片只省 0.2 GiB，计算与通信比是 T5 的 1/6.6。FSDP2 的根在冻结模块上永不重新分片，T5 多 0.25 GiB、umT5 多 2 GiB。
5. **冻结 = `requires_grad=False`，它在构造时决定 DDP 梯度 buffer 与优化器参数组**；Megatron 的冻结线性层只存权重、只算 dX。漏关一个参数不报错：torchtitan 的 VAE 按结构估算每卡在编码时多占约 15 GiB，整步峰值高约 3 GiB。
6. **冻结在之后的模块省参数侧、不省激活侧**：Qwen3-VL 第一阶段只训 1.6 亿参数，算量仍是全量的 62%，TP 通信一点不少。
7. **冻结编码器的误差是条件的系统偏移**：训练与推理的编码精度与调用方式要一致；现算时精度每步付显存，预先算好时几乎免费。

## 十、自测

1. torchtitan `flux_dev` 默认配置（8 卡 FSDP，每卡 32 个 256² 样本，T5 512 token）下，T5-XXL 每卡一份与 FSDP 分片各占每卡多少显存？分片后每步每卡经 NVLink 收多少字节，能不能藏在计算后面？

   <details markdown="1">
   <summary>答案</summary>
   T5 编码器 4.76B 参数，bf16 每卡一份 8.87 GiB；FSDP 8 分片 1.11 GiB，加上不重新分片的根 embedding 0.25 GiB，常驻 1.35 GiB。每步每卡收 24 块 × 7/8 × 386 MB = 8.1 GB；每块 all-gather 1.1 ms（300 GB/s），每块计算 16 ms，藏得住。判据：$$T = 16{,}384 > 1{,}319$$。详见[第三章](#三四种放法的账)。
   </details>

2. 把上题改成 1024²、每卡 4 个样本，整份 CPU offload（每卡一份放主机内存，逐块预取）每步多花多少时间？FSDP 分片 + offload 呢？

   <details markdown="1">
   <summary>答案</summary>
   $$T = 4 \times 512 = 2{,}048$$，低于 PCIe 门槛 7,912。每块计算 $$4 \times 4.84 / 24$$ TFLOPs ÷ 396 TFLOPS ≈ 2.0 ms；整份 offload 每块搬 386 MB，50 GB/s 下 7.7 ms，T5 那一段从 0.05 s 变成约 0.19 s，多出约 0.14 s（第一块 7.7 ms 加上其余 23 块各露出 5.7 ms）。FSDP 分片 + offload 每块 PCIe 只搬 1/8（48 MB，1.0 ms），NVLink 收 338 MB（1.1 ms），都短于 2.0 ms，藏得住。详见[第三章](#三四种放法的账)。
   </details>

3. torchtitan 为什么不分片 CLIP 文本编码器？用每卡每步 token 数与省下的显存回答。

   <details markdown="1">
   <summary>答案</summary>
   CLIP 每样本 77 token，$$T = 2{,}464$$，计算与通信比是 T5（16,384）的 1/6.6；每块计算只有 0.09 ms，12 MB 的 all-gather 受启动延迟支配。分片只省 0.2 GiB（0.12B × 2 字节 × 7/8），不到 80 GB 的 0.3%。详见[第四章](#四torchtitan-怎样放编码器t5-分片clip-不分片)。
   </details>

4. 用 FSDP2 分片一个冻结的编码器时，为什么根模块的参数会一直以收齐的状态留在卡上？怎样避免？

   <details markdown="1">
   <summary>答案</summary>
   `reshard_after_forward` 不指定时，FSDP2 对根设 `post_forward_mesh_info = None`，前向后不重新分片，预期反向马上要用；冻结模块没有反向，根就一直收齐。显式给 `fully_shard` 传 `reshard_after_forward=True` 即可。T5 的根是 1.3 亿参数的 embedding，0.25 GiB；umT5 是 1.05B，2 GiB。详见[第四章](#四torchtitan-怎样放编码器t5-分片clip-不分片)。
   </details>

5. Megatron 训练中途把一个冻结模块的 `requires_grad` 改回 `True`，它会被更新吗？为什么？

   <details markdown="1">
   <summary>答案</summary>
   不会。Megatron 的 DDP 在 `__init__` 里只为 `requires_grad` 的参数分配 `_ParamAndGradBuffer`、挂梯度累加 hook，`_get_param_groups` 只把它们放进优化器参数组；这些都在构造时定下。中途改回 `True`，它没有梯度 buffer 也不在参数组里。换阶段要从 checkpoint 重新构建模型、DDP 与优化器。详见[第五章](#五冻结在源码里改了什么)。
   </details>

6. Qwen3-VL-8B 一条 4096 token、三张 1024² 图的样本，ViT 前向 16.4 TFLOPs、4 个 merger 前向 0.99 TFLOPs、语言模型前向 67 TFLOPs（线性层 62.0、attention 4.95）。冻结 ViT 训其余（B）与冻结语言模型训其余（D）各多少 TFLOPs？哪一种保存的激活更多？

   <details markdown="1">
   <summary>答案</summary>
   B：ViT 只前向 16.4，merger 3 × 0.99 = 3.0，语言模型前向加反向 3 × 67 = 200.8，合计 220；D：ViT 前向加反向 3 × 16.4 = 49.2，merger 3.0，语言模型线性层前向加 dX 2 × 62.0 = 124、attention 3 × 4.95 = 14.8，合计 191。D 保存的激活更多：ViT 与语言模型都要为反向保存激活；B 只有语言模型保存（ViT 在训练模块之前，不建图）。详见[第六章](#六冻结在训练模块之前与之后反向走多远)。
   </details>

7. 用 Megatron-Bridge 的 FLUX 预处理脚本离线算 T5 嵌入训练，再用 diffusers 的 `FluxPipeline` 推理，编码一致吗？至少指出两处差别。

   <details markdown="1">
   <summary>答案</summary>
   不一致。预处理脚本用 fp32 的 T5 并传 `attention_mask`；`FluxPipeline` 用模型加载的 dtype（通常 bf16），调 T5 时不传 `attention_mask`。不传 mask 时有效 token 也会注意到填充位，所以连有效位置的输出都不同。冻结编码器的误差是系统性的，DiT 学到的是训练时那种编码。详见[第七章](#七冻结模块的精度)。
   </details>

[^q0]: 每卡数字（T5-XXL 编码器 4.76B，bf16 8.87 GiB；每卡每步 32 × 512 = 16,384 个 token，前向 155 TFLOPs，MFU 0.4 时 0.39 s），按公式估算。每卡一份：常驻 8.87 GiB，无通信，0.39 s，整步峰值约 41 GiB。FSDP 分片：分片 1.11 GiB 加不重新分片的根 0.25 GiB，常驻 1.35 GiB；每步经 NVLink 收 8.1 GB，每块搬 1.1 ms、算 16 ms，藏在计算后面，时间仍约 0.39 s，整步峰值约 34 GiB。CPU offload：FSDP 分片加 offload 时卡上只剩根 0.25 GiB，每卡每步再经 PCIe 搬 1.2 GB，也藏得住；整份 offload 每卡每步搬 9.5 GB，不逐块预取时多 0.19 s，8 卡并发受主机内存带宽限制。预先算好：卡上为零，整步峰值约 29 GiB，省掉编码的 0.44 s（一步约 3.78 s 中的 12%），代价是每样本 4 MiB 的存储、固定下来的数据增强与验证时仍要的编码器。藏得住的条件是每卡每步 token 数 $$T > \eta \cdot \text{峰值} / \text{带宽}$$：NVLink 约 1,300，PCIe 约 7,900。详见[第三章](#三四种放法的账)。

[^q1]: CLIP 的计算与通信比低，分片省下的又太少。计算与通信比就是每卡每步过模块的 token 数：CLIP 每样本 77 token，$$T = 2{,}464$$，是 T5（16,384）的 1/6.6；每块计算 0.09 ms，12 MB 的 all-gather 受启动延迟支配。更关键的是分片只省 0.2 GiB，不到 80 GB 的 0.3%，而 T5 分片省 7.5 GiB。VAE 编码器 34M 参数，同理每卡一份。详见[第四章](#四torchtitan-怎样放编码器t5-分片clip-不分片)。

[^q2]: 只改一个布尔值 `requires_grad=False`，其余都由它推出：autograd 在算子的输入都不需要梯度时不建图，建图时按 `should_compute_output` 只保存会用到的输入；Megatron 的 DDP 构造时只为可训练参数分配 `_ParamAndGradBuffer`（fp32 梯度 4 字节 / 参数）并挂梯度 hook，`_get_param_groups` 只把它们放进优化器参数组（fp32 主参数与 Adam 12 字节 / 参数）；`ColumnParallelLinear` / `RowParallelLinear` 遇到冻结权重改用 `LinearWithFrozenWeight`，只保存权重、反向只算 dX。这些在构造时决定，所以冻结要在包 DDP 之前（Megatron-Bridge 在 `provide()` 里调 `freeze`），换阶段要重建。Qwen3-VL 的 `freeze` 在冻结视觉而不冻结投影时，把 merger 与 3 个 deepstack merger（共 1.6 亿参数）设回可训练。漏关一个参数不报错：torchtitan 的 VAE 没有 `requires_grad_(False)`，编码又不在 `no_grad` 里，按结构估算每卡在编码那一刻多占约 15 GiB；这时 DiT 还没有激活，整步峰值只高约 3 GiB。详见[第五章](#五冻结在源码里改了什么)。

[^q3]: 在训练模块之前（Qwen3-VL 第一阶段的 ViT、FLUX 的文本编码器）：参数与输入都不需要梯度，autograd 不建图、不存激活，反向不进入，只付前向。在训练模块之后（第一阶段的语言模型）：输入来自可训练的 merger，要建图、要存激活，反向必须穿过全部 36 层与 `lm_head` 才能把梯度送到 merger 与第 0 到 2 层的 deepstack merger，每层只算 dX、不算 dW；TP 的 dX all-reduce 照做。所以第一阶段只训 1.6 亿参数，每样本算量 16.4（ViT 前向）+ 3.0（merger）+ 138.8（语言模型前向、线性层 dX 与 attention 反向）≈ 158 TFLOPs，仍是全量 253 TFLOPs 的 62%；参数与优化器状态从 147 GiB 降到 18.7 GiB。详见[第六章](#六冻结在训练模块之前与之后反向走多远)。

[^q4]: 能用，但训练与推理必须一致。冻结编码器的误差不是噪声：同一句 prompt 每次得到同一个有误差的向量，DiT 会把它学进去；所以推理时换精度、换调用方式（如是否传 `attention_mask`），条件就偏了。拿推理用的 FP8 权重现算训练嵌入，推理也得一直用 FP8。代价随放法变：每卡一份时 FP8 省 4.4 GiB、fp32 多 8.87 GiB；FSDP 分片后 FP8 只省 0.55 GiB，不值得；预先算好时精度只付一次离线计算，Megatron-Bridge 的 FLUX 预处理直接用 fp32。torchtitan 的编码器在 FSDP 时用 bf16、否则 fp32，同一配置单卡与多卡的编码精度不同。详见[第七章](#七冻结模块的精度)。
