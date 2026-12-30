---
layout: post
title: 多模态与生成模型的训练基础设施：从一个 batch 到一次训练（总纲）
subtitle: "Training Infrastructure for Multimodal and Generative Models: From One Batch to One Run"
date: 2026-08-23
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---


## 内容简介

> **更新 @2026-12-29**：全系列升到 torchtitan v0.5.0、Megatron-Bridge v0.8.0（Megatron Core 0.21.0）、diffusers v0.44.0、PyTorch v2.16.0。变化主要在 torchtitan：有了内置的 EMA；FLUX 改用通用的训练步；验证与 checkpoint 要自己写进配方。

《多模态与生成模型的训练基础设施：从一个 batch 到一次训练》是一组共九篇正文的系列文章，面向已经理解 LLM 大规模训练（并行策略、FSDP、激活重算、分布式 checkpoint、MFU）的工程师，系统讲解**两类非纯文本模型的训练**在系统上与 LLM 训练有什么不同：

- **理解类**：视觉语言模型（VLM），结构是「视觉编码器 + 投影层 + LLM」，例如 Qwen-VL、InternVL、LLaVA 一类；
- **生成类**：图像与视频的扩散 / flow 模型，结构是「文本编码器 + VAE + DiT」，例如 FLUX、SD3、Wan 一类。

它只讲这两类训练**特有**的东西。并行策略、优化器、分布式 checkpoint、容错这些与 LLM 训练相同的部分，以[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)为准，本系列需要时只复述最小集。具体讲八件事：

1. 一步训练里，编码器、主干、VAE 各占多少算力、显存与时间，和 LLM 训练怎样对照；
2. 图像与视频怎样解码、预处理，VAE latent 与文本嵌入要不要预先算好存起来；
3. 样本的分辨率、时长、图像数各不相同时，怎样分桶、打包，并让各卡负载均衡；
4. 不训练的模块（文本编码器、VAE、冻结的 ViT）放在哪、怎样分片、要不要 offload；
5. 编码器与 LLM 算量不均、视频一条十万 token 时，模型怎样切到多卡；
6. 扩散的训练目标（时间步采样、CFG 置空、EMA）各给系统带来什么代价；
7. 训练中途怎样评测一个生成模型，又不拖慢训练；
8. Megatron-Bridge、torchtitan、diffusers 三个框架各把这些机制放在哪里。

它回答的问题是：

> **训练一个 8B LLM 的一条 4096-token 序列约 201 TFLOPs，训练 FLUX 的一张 1024² 图约 223 TFLOPs，同一个量级；训练 Wan 的一段 5 秒 720p 视频约 19.6 PFLOPs，是前者的一百倍。前两者算量相近，为什么系统上大不一样？VLM 的第一阶段只训约 1.6 亿参数的 merger，为什么算量还有全量训练的六成？这类训练的基础设施该怎样搭？[^q0]**

答案的起点是一个结构性的差别：LLM 训练的输入是**一串整数**，一条 4096-token 的序列只有 16 KiB，各样本长度相同、算量相同，整个模型都在训练；多模态与生成模型训练的输入是**像素**，一张图几百 KiB、一段视频解码后上百 MiB，各样本的分辨率、时长、图像数都不同，模型里还有一大块**只做前向、不训练**的编码器。这一个差别带来三处分歧：

1. **瓶颈常常在数据，而不在 GPU**：每个样本要先解码、缩放、过冻结的编码器，这些活在 LLM 训练里不存在；
2. **样本不等长，负载就不均**：同一个 batch 里有纯文本样本，也有带三四张高分辨率图的样本；视频一条就是十万 token；
3. **模型是异构的**：冻结的部分只做前向、不占优化器状态，训练的部分算量又随样本变，按层均匀切的并行方式不再好用。

系列的组织原则是**先算清一步训练的账，再沿着一个样本从磁盘到梯度的路径，看每一段做了什么交换**：[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)把一步训练拆成数据、冻结编码、主干前向反向三段并算出各自的账，后面每篇处理其中一段。

系列以主流的开源模型为贯穿例子，主框架是 NVIDIA 的 **Megatron-Bridge**（基于 Megatron-Core，提供从 Hugging Face 权重转换到训练配方的一整套，Qwen-VL、FLUX、Wan 都有现成配方）：

- **VLM**：**Qwen3-VL**（8B 稠密版与 30B-A3B MoE 版），对应 Megatron-Bridge 的 `recipes/qwen_vl`：视觉编码器 + merger + Qwen3 语言模型，配方里有分阶段冻结的开关与 TP / PP / CP / EP 的组合；
- **文生图 DiT**：**FLUX.1-dev**，对应 **torchtitan** 的 `models/flux`（T5-XXL + CLIP 文本编码器、VAE、12B DiT，编码器每步现算）与 Megatron-Bridge 的 `recipes/flux`；
- **视频 DiT**：**Wan2.1-14B**，对应 Megatron-Bridge 的 `recipes/wan`：离线把 VAE latent 与文本嵌入算好写成 WebDataset，训练时用 Energon 读、按序列打包，开上下文并行。

**diffusers** 的训练脚本是第三个参照：它提供 EMA、latent 缓存、logit-normal 时间步采样这些微调与 LoRA 常用的工具。

## 缩写

{% include glossary-table.html series="multimodal-training-infra" %}

## 为什么写这个系列？

### 它是推理那一半的对称

扩散推理系列讲的是「另一半推理」：生成模型的推理从 memory-bound 换成 compute-bound，vLLM 的那一套大半用不上。训练这一侧也有一个对称的问题：**一个能把 LLM 训练跑到 40% MFU 的团队，接手一个文生图或 VLM 的训练任务，哪些经验还成立、哪些要换？**

答案和推理那边不同：训练侧不是「几乎每个答案都相反」。并行策略、混合精度、FSDP、激活重算、分布式 checkpoint、容错，这些都原样适用，单个样本的算量也和 LLM 同一个量级。变的是这一圈东西：

| 环节 | LLM 训练 | 多模态 / 生成模型训练 |
|---|---|---|
| 一个样本的原始数据 | 4096 个 token，16 KiB | 一张图几百 KiB；一段 5 秒 720p 视频解码后约 214 MiB |
| 预处理 | 离线分词一次，训练时只读 | 每次读都要解码、缩放、裁剪；或者离线算好 latent 与文本嵌入再读 |
| 样本长度 | 打包成定长序列，各样本算量相同 | 分辨率、时长、图像数都在变；VLM 一条样本的图像 token 从 0（纯文本）到几千不等 |
| 模型里不训练的部分 | 没有 | 文本编码器、VAE（以及分阶段训练时冻结的 ViT 或 LLM），只做前向，却要占显存 |
| 模型结构 | 同构的 decoder 层，按层均匀切 | 编码器 + 投影 + 主干，算量不均、随样本变 |
| 训练目标的附加项 | 没有 | 时间步采样、CFG 置空、EMA 权重 |
| 训练中评测 | 算一下验证集困惑度，几秒 | 生成几十张图再算指标，一次要几分钟到几十分钟 |

Table: LLM 训练与多模态 / 生成模型训练在系统上的差别

> [!NOTE] Java 经验参照：物化视图
>
> 预先把 VAE latent 和文本嵌入算好存起来，像数据库里的物化视图：查询（训练的每一步）不再从原表（原始图像、原始文本）现算，直接读算好的结果，换来的是读时省算力。对得上的还有它的代价：物化视图要存储，原表或视图定义一变就要刷新——换一个 VAE、换一个文本编码器、改一次裁剪方式，整份缓存作废。
>
> 对不上的地方在大小。数据库的物化视图通常比原表小（它是聚合），这里反过来：torchtitan 默认的 256² 训练里，一张图的 latent 只有 32 KiB，配的 T5 文本嵌入却是 4 MiB，比原图还大。所以「要不要预先算」先是一个存储问题，然后才是算力问题——[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)会算这笔账。

### 为什么属于主线

图像、视频生成和 VLM 已经是与 LLM 并列的一类训练负载。主流训练框架都在为它们加支持：Megatron-Bridge 把 Qwen-VL、FLUX、Wan 的训练配方与多模态数据加载器 Energon 放在一起，torchtitan 有 `models/flux`。只读过 LLM 训练的人会以为「训练系统」就是并行策略加优化器；本系列补上的是训练主线的另一半：数据重、形状不齐、模型异构的那一类。

### 现有材料的断层

- **算法侧的材料**（算法地图[《多模态》](/multimodal-from-vision-encoders-to-diffusion.html)系列）讲 VLM 的结构与对齐训练、扩散的数学与训练配方，系统成本只算到「一张图多少 FLOPs」；
- **大规模训练的材料**（本地图的[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)）以 LLM 为对象，数据管线一篇讲的是文本的离线分词与打包；
- **框架文档**告诉你每个开关是什么（`--freeze-ViT`、`--packing-seq-length`、`prompt_dropout_prob`、`--cache_latents`），不告诉你给定模型与数据该怎样选、各自的代价是多少；
- **论文与技术报告**（各家视频模型、VLM 的报告）各讲一套自己的数据管线和并行配置，口径各不相同，无法直接比较。

本系列想填补的是从「能用 diffusers 训一个 LoRA」「能跑通 Megatron-Bridge 的 Qwen3-VL 配方」到「能为一个多模态或生成模型的训练任务定数据管线、定并行方式、解释每一步的时间花在哪」之间的那段路。


## 适合哪些读者？

### 负责多模态或生成模型训练的系统工程师

你的团队在训一个 VLM 或一个文生图、文生视频模型，GPU 利用率上不去，或者训练速度忽快忽慢，而你不知道是数据加载、编码器、负载不均还是并行配置的问题。本系列是为这个阶段准备的。

### 读完大规模训练系列、想知道「另一半训练」长什么样的 Infra 工程师

你理解 LLM 训练的每个机制，想知道当输入从 token 变成像素、模型里多出冻结的编码器之后，哪些机制原样成立、哪些要加东西。[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)、[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)、[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)是最直接的对照。

### 做多模态或生成模型、想知道系统在限制什么的算法工程师

你在定训练配方：分辨率分几档、视频训几帧、VLM 的图像切几块、哪个阶段冻结哪个模块、要不要 EMA、多久采样验证一次。每一项在系统上各花多少，[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)、[《变长样本》](/variable-length-samples-bucketing-and-packing.html)、[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)给出系统侧的答案；模型与配方本身在算法地图的[《多模态》](/multimodal-from-vision-encoders-to-diffusion.html)系列。


## 系列的整体主线

九篇沿着**一个样本从磁盘到梯度的路径**推进：先算账，再依次处理数据、形状、冻结模块、并行，然后是扩散特有的训练目标与评测，最后是框架对照与落地。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本系列主线：沿着一个样本从磁盘到梯度的路径
flowchart TB
    N01["<b>01《负载画像》</b><br/>• 一步训练 = 数据 + 冻结编码 + 主干前向反向<br/>• 图像样本与 LLM 样本算量同级，视频高两个量级"]
    N02["<b>02《数据管线》</b><br/>• 解码、缩放、裁剪放在哪<br/>• latent 与文本嵌入要不要预先算好"]
    N03["<b>03《变长样本》</b><br/>• 分辨率与时长分桶<br/>• VLM 的序列打包与负载均衡"]
    N04["<b>04《冻结模块放在哪》</b><br/>• 文本编码器、VAE、冻结的 ViT<br/>• 分片、offload，还是预先算好"]
    N05["<b>05《异构模型怎样切》</b><br/>• 编码器与 LLM 算量不均<br/>• 视频十万 token 的上下文并行"]
    N06["<b>06《扩散训练目标对系统的影响》</b><br/>• 时间步采样、CFG 置空<br/>• EMA 的显存与 checkpoint"]
    N07["<b>07《评测与训练中的采样》</b><br/>• FID、CLIP score、VBench 的算力账<br/>• 采样验证怎样不拖慢训练"]
    N08["<b>08《三个框架的对照》</b><br/>• Megatron-Bridge、torchtitan、diffusers<br/>• 同一套机制各放在哪"]
    N09["<b>09《配置推导与排障》</b><br/>• 从模型与数据推出配置<br/>• 数据瓶颈、显存、负载不均的定位"]
    N01 -- "账上第一段：数据" --> N02
    N02 -- "读进来的样本形状不齐" --> N03
    N01 -- "账上第二段：冻结编码" --> N04
    N03 -- "形状定了，再看模型怎样切" --> N05
    N04 -- "冻结部分放好了，再切训练的部分" --> N05
    N01 -- "账上第三段里，扩散特有的附加项" --> N06
    N06 -- "EMA 权重拿来生成、评测" --> N07
    N05 -- "机制在框架里的位置" --> N08
    N07 -- "机制在框架里的位置" --> N08
    N08 -- "落成配置与运维" --> N09
```

**说明**：

1. **账分三段，前两段是 LLM 训练里没有的。**[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)把一步训练拆成数据（解码与预处理）、冻结编码（只前向）、主干的前向与反向三段。第三段的算法和 LLM 训练一样，前两段是新的：[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)处理第一段，[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)处理第二段。
2. **形状不齐是第三段里最大的变化。**同一个 batch 里的样本算量差几倍，等长打包的做法要改成分桶与按算量打包（[《变长样本》](/variable-length-samples-bucketing-and-packing.html)），并行方式也要随之调整（[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)）。
3. **扩散多出三样东西，各有系统代价。**时间步采样决定 loss 的方差，CFG 置空决定置空时喂给模型的是什么（空文本的嵌入还是全零张量），预先算好时要不要多存一份，EMA 多一份权重的显存与 checkpoint（[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)）；而生成模型的评测本身就是一次推理任务（[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)）。

九篇与它们各自覆盖的内容：

1. [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)：一步训练的三段账：数据、冻结编码、主干（单样本 FLOPs · 显存 · 每样本字节数 · 与 LLM 训练的对照）
2. [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)：解码与预处理放在哪，latent 与文本嵌入要不要预先算好（WebDataset 与 Energon · CPU 与 GPU 解码 · 缓存的存储账 · 断点续训的数据状态）
3. [《变长样本》](/variable-length-samples-bucketing-and-packing.html)：分桶、打包与负载均衡（宽高比与时长分桶 · VLM 的序列打包与文档边界 · 变长 attention · 按算量而不是按 token 数均衡）
4. [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)：文本编码器、VAE、冻结 ViT 的放法（FSDP 分片还是复制 · offload · 预先算好 · 冻结在投影层之后与之前的区别）
5. [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)：VLM 与视频 DiT 的并行（编码器放在流水线第一段的不均 · MoE VLM 的专家并行 · DiT 的 FSDP 加上下文并行）
6. [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：时间步、CFG 置空与 EMA（均匀与 logit-normal 采样 · 置空用空文本嵌入还是全零 · EMA 的显存、更新开销与 checkpoint）
7. [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)：生成模型的评测是一次推理（FID / CLIP score / VBench 的算力账 · 训练中采样验证的频率与放法）
8. [《三个框架的对照》](/multimodal-training-frameworks-compared.html)：同一套机制在 Megatron-Bridge、torchtitan、diffusers 里各放在哪
9. [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)：从模型与数据推出配置；数据瓶颈、显存、负载不均的定位

三条交织的线索：

- 账本线：FLOPs · 字节 · 秒——每篇都把新机制记回[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的那张账；
- 形态线：图像 · 视频 · VLM——同一个机制在 256 个 token 的图像、十万 token 的视频、图文交错的 VLM 样本上各是什么样；
- 框架线：Megatron-Bridge · torchtitan · diffusers——每篇末尾一张对照表，[《三个框架的对照》](/multimodal-training-frameworks-compared.html)完整走一遍。


## 一步训练跑起来时，卡上住着什么、各活多久

上面那张图是时间上的结构，这一节是空间上的：torchtitan 在 8 张 H100 上用 FSDP 训 FLUX.1-dev（默认配置：256² 图、每卡 32 个样本、T5 文本 512 个 token、全量激活重算），一步训练正在跑，每张卡上与它周边有哪些东西、各活多久。

| 对象 | 谁持有 | 活多久 | 和 LLM 训练比 |
|---|---|---|---|
| 1. DiT 的参数、梯度与 Adam 状态（11.9B × 16 字节，FSDP 分到 8 卡，每卡约 22 GiB） | 训练的模型 | 整次训练 | 相同 |
| 2. 一层 DiT 的完整 bf16 参数（FSDP 前向时临时收齐） | FSDP | 一层的前向或反向 | 相同 |
| 3. T5-XXL 的参数（4.7B，按 block 用 FSDP 分片，只做前向） | 冻结的编码器 | 整次训练 | **新的**：占显存、要通信，却没有梯度和优化器状态 |
| 4. CLIP 文本编码器与 VAE 的参数（不分片，每卡一份） | 冻结的编码器 | 整次训练 | **新的** |
| 5. 一个 batch 的原始图像（CPU 上解码、缩放、随机裁剪成 256²） | 数据加载进程 | 一步 | 文本训练只读整数 |
| 6. 文本嵌入（每样本 512 × 4096）与图像 latent（每样本 32 × 32 × 16） | 训练步里的临时张量 | 一步 | **新的**：每步现算一次 |
| 7. 加噪后的 latent、时间步、目标 `noise - latent` | 训练步 | 一步 | **新的**：扩散的训练目标 |
| 8. 激活（全量重算时只存每层输入） | autograd | 一次前向到反向 | 相同 |
| 9. 验证集的采样状态（打开验证时每 1000 步一次，50 步去噪、CFG 5；`flux_dev` 配方默认不打开） | validator | 一次验证 | **新的**：一次验证本身就是一个推理任务 |
| 10. EMA 权重（torchtitan 的 `optim.ema`，默认关；diffusers 的 `EMAModel`；Megatron-Bridge 没有。每参数 4 字节） | 训练脚本 | 整次训练 | **新的**：多一份权重，也要存进 checkpoint |
| 11. 数据加载器的状态（读到哪个分片的哪个样本） | 数据加载器 | 整次训练，写进 checkpoint | 相同，但视频数据的分片更大、恢复更慢 |

Table: torchtitan 用 FSDP 在 8 张 H100 上训 FLUX.1-dev 时，一张卡上与它周边的十一样东西

**结论**：

1. **第 3、4、6 行是 LLM 训练里没有的。**冻结的编码器常驻显存、每步都做一次前向，但不产生梯度。把第 6 行预先算好存到磁盘，第 3、4 行就可以从卡上拿走，代价是存储和数据管线的改动——这是[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)的主题。
2. **第 6 行里文本比图像大。**256² 的图只有 256 个图像 token，文本却有 512 个 token；预先算好的话，一条文本嵌入 4 MiB，一张图的 latent 32 KiB。
3. **第 9、10 行都和「拿模型来生成」有关**，是扩散训练特有的周期性开销。


## 章节结构与分章导读

### 1. 负载画像：一步训练的三段账

[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)建立全系列的记账框架，只回答一个问题：**一个训练样本从磁盘到梯度，数据、冻结编码、主干三段各花多少算力、显存与时间？**

这一篇会讨论：

- 三段的划分：数据（读取、解码、缩放、裁剪）、冻结编码（文本编码器、VAE 编码器、冻结的 ViT，只做前向）、主干（训练的部分，前向加反向约是前向的 3 倍）；
- 扩散训练一个样本只走**一次**去噪网络：随机取一个时间步加噪、预测一次、算 loss。推理要走几十步，训练只走一步，所以训练一个图像样本的算量和推理生成一张图是同一量级，而不是几十倍；
- 单样本算量：8B LLM 的 4096-token 序列约 201 TFLOPs；FLUX 1024² 图一次 DiT 前向约 74 TFLOPs，训练约 223 TFLOPs，文本编码与 VAE 编码的算力不到 5%（256² 时文本 token 多于图像 token，按 torchtitan 配方的全量激活重算，编码约占一步时间的 12%）；Wan 14B 的 720p 81 帧视频一次前向约 6.5 PFLOPs，训练约 19.6 PFLOPs，H100 上 MFU 0.4 时一个样本的主干约 49.5 秒，加上 3D VAE 编码约 51 秒；
- VLM 的账：Qwen3-VL-8B 的视觉编码器约 0.41B，一张 1024² 的图切成 4096 个 16×16 的 patch，前向约 5.8 TFLOPs，2×2 合并后以 1024 个 token 进语言模型（按 Hugging Face 处理器的默认像素上限；Megatron-Bridge 的数据编码器默认上限更低，1024² 会被缩到 992²、961 个 token）；语言模型在 4096 个 token 上前向约 67 TFLOPs；一条装三张图的样本，全量训练时视觉部分约占两成，纯文本样本则为零；
- 冻结在哪里决定反向走多远：冻结的模块在训练的模块**之前**，反向到训练的模块就停；在**之后**，梯度还要穿过它传回来；
- 每样本字节数：LLM 序列 16 KiB；1024² 图几百 KiB；5 秒 720p 视频解码后约 214 MiB；
- 与 LLM 训练的对照表。

核心问题是：

> **FLUX.1-dev 训一张 1024² 的图，DiT 的前向反向、T5 与 VAE 的编码各多少 FLOPs？换成 Wan 的 5 秒 720p 视频，哪一项变了几个量级？VLM 第一阶段冻结 ViT 与 LLM、只训投影层，算量为什么还有全量训练的六成？[^q1]**

实践：`multimodal_training_ledger.py`——输入模型规格、分辨率 / 帧数 / 图像数、硬件与 MFU，输出三段的 FLOPs、显存、每样本字节数与 LLM 对照。

### 2. 数据管线：解码、预处理与预先算好的 latent

[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)讨论账上的第一段：**一个样本从对象存储到 GPU，解码与预处理放在哪，哪些可以离线做完？**

这一篇会覆盖：

- 数据格式：WebDataset 的 tar 分片（torchtitan 的 `cc12m-wds`）与 Megatron-Bridge 用的 Energon，按分片顺序读、分片内打乱；
- 两种做法的对照：torchtitan 训练时每步现算编码；Megatron-Bridge 的 Wan 配方先用 `prepare_dataset_wan.py` 离线算好 VAE latent 与 UMT5 文本嵌入，训练时只读；
- 图像的解码、缩放与裁剪放在 CPU 的数据加载进程里（torchtitan 的 `_process_cc12m_image`：低于目标分辨率的图直接丢掉，短边缩放后随机裁成方块）；视频的解码放 CPU 还是 GPU（NVDEC），一段 81 帧 720p 解码后约 214 MiB；
- 一步需要多少个数据加载进程：用每样本的解码时间、每步的样本数与每步的 GPU 时间算出来；数据跟不上时，GPU 利用率表现为周期性掉底；
- 预先算好：VAE latent 与文本嵌入离线算一遍存起来，训练时只读。省掉的是冻结编码的算力与显存，多出来的是存储与 I/O：1024² 的 latent 每样本 0.5 MiB，T5 文本嵌入每样本 4 MiB，一亿个样本的文本嵌入约 381 TiB；随机裁剪、翻转这类每轮都变的增强在预先算好之后就做不了了；数据只过一轮时，预先算好并不省算力，只是把编码挪到训练之前；
- 断点续训：数据加载器的状态（读到哪个分片的哪个样本）要存进 checkpoint：torchtitan 存 Grain 迭代器的状态，Megatron-Bridge 用 `dataset.dataloader_save` 把 Energon 的状态存到 checkpoint 目录下。

核心问题是：

> **torchtitan 默认 256² 训练 FLUX 时，把 VAE latent 与 T5 文本嵌入预先算好存起来，每样本的存储从多少变成多少？省下的是算力还是显存？哪些数据增强会因此做不了？[^q2]**

实践建议：在一张卡上分别测「每步现算编码」与「读预先算好的 latent」两种管线的每步时间与数据加载进程的 CPU 占用。

### 3. 变长样本：分桶、打包与负载均衡

[《变长样本》](/variable-length-samples-bucketing-and-packing.html)讨论样本形状不齐的问题：**同一个 batch 里的样本算量差几倍时，怎样组 batch、怎样让每张卡的活一样多？**

这一篇会覆盖：

- 图像与视频按宽高比、分辨率、时长分桶：同一个桶里的样本形状相同，可以直接拼成一个张量；桶分得越细，每个桶凑满一个 batch 越慢；
- torchtitan 的 flux 不分桶：所有图都裁成同一个方块，代价是丢掉了图像的原始构图；
- 序列打包：Megatron-Bridge 的 Qwen3-VL 与 Wan 配方都把多个样本拼进一条定长序列（Wan 的 `packing_buffer_size=200`），文档边界靠变长 attention 的累计长度数组隔开；
- Qwen3-VL 按原始分辨率出 token：一张 1024² 的图 1024 个 token，分辨率翻倍 token 数翻四倍；一个样本的图像 token 从 0（纯文本）到几千不等。按 token 数打包，视觉编码器的活却按 patch 数算（合并前是 token 数的 4 倍），两者不成比例；
- 按算量而不是按 token 数均衡各卡的负载，以及 torchtitan 现成的 `LocalBalancer`、`GlobalBalancer`。

核心问题是：

> **一个 VLM 的 batch 里一半是纯文本样本、一半是带三张 1024² 图的样本，按 token 数打成等长序列之后，各卡的视觉编码器算量差多少？怎样打包才能让各卡一样忙？[^q3]**

实践建议：用一份图文混合的样本长度分布，比较按 token 数打包与按算量打包时各卡的算量方差。

### 4. 冻结模块放在哪

[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)讨论账上的第二段：**不训练的模块只做前向，却要占显存、要通信，怎样放最省？**

这一篇会覆盖：

- torchtitan 的 `FluxTrainer._parallelize_encoders`：T5-XXL 按 block 用 FSDP 分片，CLIP 文本编码器不分片（它只有约 0.12B 参数，分片每卡只省 0.2 GiB）；
- 三种放法的账：每卡一份（显存最多、无通信）、FSDP 分片（显存少、每步多一次 all-gather）、CPU offload（显存最少、每步搬一次权重）；
- 第四种放法是不放：预先算好（接[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)的存储账）；
- 分阶段训练时冻结的位置：Megatron-Bridge 的 Qwen3-VL 预训练配方 `freeze_language_model=True`、`freeze_vision_model=True`、`freeze_vision_projection=False`，只训 merger；视觉编码器在 merger 之前，反向不进视觉编码器；语言模型在 merger 之后，反向仍要穿过整个语言模型，只是不算参数梯度；
- 冻结模块的精度：推理用的 bf16 或 FP8 权重能不能直接拿来做训练时的编码。

核心问题是：

> **8 张 H100 用 FSDP 训 FLUX，T5-XXL 每卡放一份、FSDP 分片、CPU offload、预先算好，四种放法各占多少显存、每步多花多少时间？torchtitan 为什么只分片 T5、不分片 CLIP？[^q4]**

实践建议：在 torchtitan 的 flux 上切换编码器的放法，记录每卡显存峰值与每步时间。

### 5. 异构模型怎样切

[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)讨论第三段的并行：**模型由算量不均的几部分组成、样本又长又不齐时，怎样切到多卡？**

这一篇会覆盖：

- VLM 用流水线并行时，视觉编码器放在第一段，第一段的算量随样本里的图像数变，整条流水线等它；几种出路：编码器单独一组卡（Megatron-Bridge 的 `DistTrainConfig` 与 MegatronMIMO）、第一段少分几层给编码器让出余量（Qwen3.5-VL 配方切成 16 / 24 层）、只用数据并行与张量并行；
- MoE 的 VLM：Megatron-Bridge 的 Qwen3-VL-30B-A3B 配方用 8 卡 TP 4 × PP 2 × EP 4，235B-A22B 用 256 卡 TP 4 × PP 16 × CP 2 × EP 8；语言模型的专家并行与视觉编码器的放法怎样叠加；
- 文生图 DiT：12B 用 FSDP 就够，256² 的 256 个图像 token 太短，上下文并行没有必要；
- 视频 DiT：一条样本 75,600 个 token，激活随 token 数线性增长，用上下文并行把一条序列切到多卡；Megatron-Bridge 的 Wan 14B 配方开 CP 4，1.3B 的预训练配方开 CP 8（文生视频配方 `seq_length = 43008` 时 CP 4），torchtitan 的 flux 也支持 CP；
- 与 LLM 长上下文训练的对照：同样是切序列，视频的 attention 是双向的，不需要因果掩码下的负载均衡。

核心问题是：

> **VLM 用 4 段流水线训练，视觉编码器放在第一段，一个 batch 里每个样本的图像数从 0 到 3 不等，流水线的空闲比例怎样变化？是图像数的波动还是第一段平均变重造成的？视频 DiT 的一条 75,600-token 样本，为什么要切序列而不是加流水线段？[^q5]**

实践建议：用《负载画像》的账本算出各段算量，画出流水线各段的时间线。

### 6. 扩散训练目标对系统的影响

[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)讨论扩散训练多出来的三样东西：**时间步采样、CFG 置空、EMA，各给系统带来什么代价？**

这一篇会覆盖：

- 时间步采样：torchtitan 均匀采样（`torch.rand`），diffusers 提供 logit-normal 等加权方式（`compute_density_for_timestep_sampling`）；采样方式改变各步 loss 的方差，进而影响该用多大的 batch；
- CFG 置空：训练时按一定概率把文本换成空文本（torchtitan 的 `prompt_dropout_prob=0.447`），推理时才能做 CFG；系统上的影响是置空时喂给模型的东西要准备好：真正的空文本嵌入，还是像 Megatron-Bridge 的 FLUX 适配器那样用全零张量（它与空文本的嵌入不同）；预先算好时空文本嵌入要单独存一份。Megatron-Bridge v0.8.0 的 FLUX 训练步默认不置空，Wan 不做置空；
- EMA：diffusers 的 `EMAModel`（默认衰减 0.9999）多一份 fp32 权重，每步多一次逐参数更新；放卡上还是 CPU、要不要分片、要不要存进 checkpoint；torchtitan 的 `optim.ema`（默认关）与 FSDP 同样分片；
- 随机量在并行下的分配：Megatron-Bridge 默认各数据并行 rank 同一步抽到相同的时间步与噪声，Wan 打包在一起的几段视频共用一个时间步；扩 DP、开打包时 loss 的方差会变；
- 混合精度下 flow matching loss 的数值问题（三个框架送进模型的时间步都是 bf16）。

核心问题是：

> **给 12B 的 DiT 加 EMA，8 卡 FSDP 下每卡多占多少显存、每步多花多少时间？EMA 权重该放卡上、放 CPU，还是只在保存 checkpoint 时算？[^q6]**

实践建议：在 diffusers 的训练脚本里打开与关闭 `--use_ema`，比较显存与每步时间。

### 7. 评测与训练中的采样

[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)讨论生成模型的评测：**评测一个生成模型就是跑一次推理，怎样在训练中做而不拖慢训练？**

这一篇会覆盖：

- torchtitan 的 validator（`flux_dev` 不带，要自己写进配方）：按本文的配方每 1000 步一次，12 个 batch 算验证 loss，并对其中 `save_img_count` 张图做 50 步去噪、CFG 5 的生成；一次验证的算力相当于多少步训练；
- Megatron-Bridge 的 FLUX、Wan 训练中只算验证 loss，不生成图，生成靠读 checkpoint 的推理脚本；
- 指标的算力账：FID 要几千到几万张图；CLIP score、GenEval 一类按提示词打分；视频的 VBench 每个维度都要生成一批视频；
- 放法：在训练的卡上同步做（训练停下等）、异步做（存 checkpoint 交给另一组卡）、只算便宜的代理指标；
- 用 EMA 权重还是训练权重去生成。

核心问题是：

> **torchtitan 打开验证后每 1000 步做一次，一次验证相当于多少步训练的算力？要算一次 FID 的话，在训练的卡上做要停多久，交给另一组卡做要多少卡？[^q7]**

实践建议：把 torchtitan 的验证改成异步：保存 checkpoint 后由另一个进程加载并生成，比较训练的每步时间。

### 8. 三个框架的对照

[《三个框架的对照》](/multimodal-training-frameworks-compared.html)用一个训练步的路径把三个框架各走一遍：数据从哪进来、冻结的编码器在哪算、模型怎样并行、loss 在哪算、EMA 与验证在哪。

- torchtitan 的 `models/flux`：`FluxTrainer` 继承通用训练器，只多建三个冻结编码器；编码在 `FluxModel.preprocess_inputs` 里每步现算，并行有 FSDP / HSDP / CP；
- Megatron-Bridge 的 `recipes/qwen_vl`、`recipes/wan`、`recipes/flux` 与 `diffusion/`：Hugging Face 权重转换、Energon 数据加载、打包、冻结开关、TP / PP / CP / EP；
- diffusers 的训练脚本：`accelerate` 驱动，`EMAModel`、`--cache_latents`、时间步加权，适合微调与 LoRA，不适合大规模预训练。

核心问题是：

> **同一个「训一个带冻结编码器的模型」的需求，三个框架各把编码器放在哪、数据管线在哪、并行能做到几维？各自适合什么规模的任务？[^q8]**

### 9. 配置推导与排障

最后一篇把前八篇变成决策与运维：给定模型、数据和 GPU，推出配置；跑起来后吞吐上不去、显存爆了、负载不均，各先查什么。

这一篇会覆盖：

- 配置推导顺序：模型与分辨率 → 单样本账 → 编码器放法（预先算好还是现算）→ 数据加载进程数 → 分桶与打包 → 并行方式 → 验证、EMA 与随机种子；两个案例各推一遍：Qwen3-VL-8B 在 8 张 H100 上 SFT，Wan2.1-14B 在 32 张 H100 上预训练；
- 常见问题：GPU 利用率周期性掉底（数据加载）、各卡步时间差别大（负载不均）、显存随某些样本突增（高分辨率或多图的样本）、恢复训练后 loss 跳变（数据状态没恢复）、EMA 与验证让步时间周期性变长；
- 可观测：每步的数据等待时间、各卡的样本形状分布、冻结编码的耗时、验证的耗时。

核心问题是：

> **一个 VLM 训练任务的 GPU 利用率在 40% 到 90% 之间来回跳，怎样区分是数据加载跟不上、还是各卡负载不均？上线前该采集哪些信号？[^q9]**

### 10. 系列总结与通关自测

最后一篇不讲新内容：把九篇正文压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测——十道判断与计算、五道跨篇综合、若干道面试题，答案各自折叠。读完正文再做。


## 贯穿全系列的实践线

[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)给出全系列的账本脚本 `multimodal_training_ledger.py`，后面各篇把新机制用公式与表格记回这张账。各篇末尾的实践建议是给有卡读者的动手方向，正文不贴运行输出。

| 篇 | 动手做什么 | 要量出来的东西 |
|---|---|---|
| [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html) | 账本脚本 | 三段 FLOPs · 显存 · 每样本字节数 · LLM 对照 |
| [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) | 现算与预先算好两种管线 | 每步时间 · 数据加载进程的 CPU 占用 · 存储量 |
| [《变长样本》](/variable-length-samples-bucketing-and-packing.html) | 两种打包方式 | 各卡算量的方差 |
| [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html) | 切换编码器放法 | 每卡显存峰值 · 每步时间 |
| [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html) | 流水线各段时间线 | 气泡比例 |
| [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html) | 开关 EMA | 显存 · 每步时间 |
| [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html) | 同步与异步验证 | 训练每步时间 · 验证耗时 |
| [《三个框架的对照》](/multimodal-training-frameworks-compared.html) | 同一个训练步的时间线 | profiler 对函数 |
| [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html) | 故障注入 | 三类问题的定位 |

Table: 贯穿全系列的实践线

源码阅读线（[《三个框架的对照》](/multimodal-training-frameworks-compared.html)的主体，其余各篇末尾的对照表指向这里）：

| 项目 | 阅读路径 |
|---|---|
| torchtitan v0.5.0 | `torchtitan/models/flux/`：`model.py`（`preprocess_inputs`）、`trainer.py`（冻结编码器与分片）、`data.py`（数据）、`sharding.py`（FSDP / CP）、`validator.py`（采样验证） |
| Megatron-Bridge v0.8.0 | `src/megatron/bridge/recipes/{qwen_vl,flux,wan}/` · `src/megatron/bridge/models/qwen_vl/` · `src/megatron/bridge/diffusion/`（模型、Energon 数据、打包）· `examples/models/wan/prepare_dataset/` |
| diffusers v0.44.0 | `src/diffusers/training_utils.py`（`EMAModel`、时间步加权）· `examples/text_to_image/` · `examples/advanced_diffusion_training/`（`--cache_latents`） |

Table: 三个项目的源码阅读线


## 前置要求与说明

### 前置要求

- 理解 LLM 训练的基本机制：数据并行、FSDP、张量并行与流水线并行、激活重算、混合精度、MFU（[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)前几篇的内容；本系列每处对照都会先复述所需的最小集）；
- 知道 Transformer 一层的 FLOPs 从哪来（$$2PN$$ 与 $$4LN^2d$$，[《现代 LLM 结构（02）：前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)）；
- 知道 VLM 与扩散模型的结构：视觉编码器 + 投影 + LLM；文本编码器 + VAE + DiT，训练时加噪、预测噪声或速度（算法地图[《多模态》](/multimodal-from-vision-encoders-to-diffusion.html)系列的内容；本系列的[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)会复述所需的最小集，不涉及数学）；
- 读过扩散推理系列的[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)更好：本系列的单样本算量直接沿用它的公式。

不要求：

- 训练过多模态或生成模型；
- 用过 Megatron-Bridge、torchtitan 或 diffusers 的训练脚本；
- 了解扩散模型的数学推导。

### 框架与版本基线

- **torchtitan v0.5.0**（2026-12-22）的 `models/flux`：FLUX 的预训练配方、编码器分片、CP、采样验证；
- **Megatron-Bridge v0.8.0**（2026-12-17，搭配 Megatron Core 0.21.0）：Qwen3-VL、FLUX、Wan 的训练配方，Energon 数据加载与序列打包，分阶段冻结；
- **diffusers v0.44.0**（2026-12-29）：`EMAModel`、时间步加权、`--cache_latents` 一类训练工具；
- **PyTorch v2.16.0**：训练类系列统一用这一版；推理类系列用 v2.14.0，因为 vLLM v0.35.0 依赖的是那一版；
- 硬件以 **H100 SXM**（80 GB HBM3，BF16 dense 约 989 TFLOPS，3.35 TB/s）为默认分析对象；模型以 **FLUX.1-dev**（12B）为图像算例，**Qwen3-VL-8B** 为 VLM 算例（MoE 讨论用 30B-A3B），**Wan2.1-14B** 为视频算例；单样本 FLOPs 按公式估算，不是实测。

正文以**机制**为主：账、数据管线、分桶与打包、冻结模块的放法、并行方式。源码引用到文件与关键函数。


## 章节目录

1. [负载画像：一步训练的三段账——数据、冻结编码与主干](/multimodal-training-workload-anatomy-and-cost-ledger.html)
2. [数据管线：解码、预处理与预先算好的 latent](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)
3. [变长样本：分桶、打包与负载均衡](/variable-length-samples-bucketing-and-packing.html)
4. [冻结模块放在哪：文本编码器、VAE 与冻结的 ViT](/frozen-encoders-placement-and-precompute.html)
5. [异构模型怎样切：VLM 与视频 DiT 的并行](/heterogeneous-model-parallelism-vlm-and-video-dit.html)
6. [扩散训练目标对系统的影响：时间步、CFG 置空与 EMA](/diffusion-training-objective-system-costs.html)
7. [评测与训练中的采样：生成模型的评测是一次推理](/generative-model-evaluation-and-in-training-sampling.html)
8. [三个框架的对照：Megatron-Bridge、torchtitan 与 diffusers](/multimodal-training-frameworks-compared.html)
9. [配置推导与排障：从模型与数据到一份配置](/multimodal-training-configuration-and-troubleshooting.html)
10. 系列总结与通关自测


## 最终目标

读完这套系列之后，面对一个多模态或生成模型的训练任务——无论是从零搭一条训练管线、给现有训练提速，还是接手一个 GPU 利用率莫名其妙偏低的任务——读者应该能够回答：

| 接手一个训练任务时要回答的问题 | 去哪一篇 | 那一篇给的是什么 |
|---|---|---|
| 一个样本要多少 FLOPs、多少字节？时间花在数据、编码还是主干？ | [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html) | 三段账与 LLM 对照 |
| 解码放哪？latent 与文本嵌入要不要预先算好？ | [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) | 现算与预先算好的存储、算力、显存账 |
| 样本形状不齐，怎样组 batch、怎样均衡各卡？ | [《变长样本》](/variable-length-samples-bucketing-and-packing.html) | 分桶与打包的方式，按算量均衡 |
| 冻结的编码器怎样放最省？ | [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html) | 四种放法的显存与时间 |
| 编码器与主干算量不均、视频序列太长，怎样切？ | [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html) | 流水线、专家并行与上下文并行的选法 |
| 时间步、CFG 置空、EMA 各花多少？ | [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html) | 三样东西的系统代价 |
| 训练中怎样评测而不拖慢训练？ | [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html) | 评测的算力账与三种放法 |
| 三个框架各把这些放在哪？该选哪个？ | [《三个框架的对照》](/multimodal-training-frameworks-compared.html) | 一个训练步在三个框架里的路径 |
| 配置怎么推？利用率低从哪查？ | [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html) | 配置推导顺序与常见问题的定位 |

Table: 九个问题与它们各自的那一篇

最终目标是三种能力：

1. **算账能力**：给定模型、分辨率、帧数、图像数与硬件，算出数据、冻结编码、主干三段的 FLOPs、字节与时间，判断瓶颈在哪一段；
2. **设计能力**：为一个训练任务定数据管线（现算还是预先算好）、分桶与打包方式、冻结模块的放法与并行方式，并说出每个选择在账上的依据；
3. **排障能力**：从 GPU 利用率、各卡步时间、数据等待时间这几个信号区分数据瓶颈、负载不均与显存问题。

这是 AI-Infra 引擎层里训练这条主线的**另一半**：并行、优化器、checkpoint 都和 LLM 训练一样，变的是数据、形状和模型里不训练的那一部分。

[^q0]: 算量相近，系统却不同，原因在算量之外的三处。第一，**数据重**：LLM 的一条序列是 16 KiB 的整数，图像样本几百 KiB、要解码缩放，视频样本解码后约 214 MiB，数据管线常常比 GPU 慢；第二，**形状不齐**：样本的分辨率、时长、图像数各不相同，等长打包与按层均匀切分都要改；第三，**模型异构**：冻结的编码器只做前向、不占优化器状态，却占显存、要通信。VLM 第一阶段只训投影层仍有六成算量，是因为投影层在 LLM 之前：ViT 在投影层之前，反向不进 ViT；LLM 在投影层之后，反向必须穿过整个 LLM 才能把梯度传到投影层，只是不算 LLM 的参数梯度。所以这类训练的基础设施要在 LLM 训练的那一套之上，加一条更重的数据管线、一套处理变长样本的分桶与打包、一套安放冻结模块的方式，以及扩散特有的 EMA 与采样验证。详见[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)。
[^q1]: 1024² 经 VAE 8 倍压缩、再按 2×2 打成 patch，是 4096 个图像 token，加上 512 个文本 token 共 4608 个。FLUX 一次 DiT 前向约 74 TFLOPs（与扩散推理系列[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)同一个算法），训练是前向加反向，约 3 倍即 223 TFLOPs；T5-XXL 编码 512 个 token 约 5 TFLOPs，VAE 编码与它同一量级，两者合计不到训练算量的 5%；torchtitan 默认的 256² 下图像 token 只有 256 个、文本仍是 512 个，按配方的全量激活重算（主干 4 倍前向），冻结编码约占一步时间的 12%。和 8B LLM 一条 4096-token 序列的约 201 TFLOPs 同一个量级。换成 Wan2.1-14B 的 720p 81 帧：75,600 个 token，一次前向约 6.5 PFLOPs，其中 attention 约 72%，训练约 19.6 PFLOPs，是图像样本的约 90 倍，H100 上 MFU 0.4 时一个样本的主干约 49.5 秒，加上 3D VAE 编码约 51 秒。VLM 以 Qwen3-VL-8B 为例：一条 4096-token 的样本装三张 1024² 的图，视觉编码器前向约 3 × 5.8 ≈ 17 TFLOPs，语言模型前向约 67 TFLOPs。第一阶段冻结视觉编码器与语言模型、只训 merger：视觉编码器只做前向；反向要穿过整个语言模型计算激活梯度（约等于一次前向），但不进视觉编码器，合计约 158 TFLOPs（attention 的反向按前向的 2 倍、merger 按 3 倍计）；全量训练约 3 ×（17 + 67）≈ 253 TFLOPs，前者约为后者的六成（62%）。训练的 merger 含 3 个 deepstack merger，约 1.6 亿参数。以上按公式估算。
[^q2]: torchtitan 默认的 256² 训练里，一张图的 VAE latent 是 32 × 32 × 16 个 bf16，即 32 KiB；T5 文本嵌入是 512 × 4096 个 bf16，即 4 MiB，比 latent 大 128 倍，也比原始 JPEG 大。预先算好之后，每样本要读的字节从一张 JPEG 加一段文本变成约 4 MiB，存储主要花在文本嵌入上。省下多少算力要看编码在一步里占几成，以及数据被用几次：默认 256² 时按配方的全量激活重算，编码约占一步时间的 12%（每卡 0.44 s / 3.78 s），1024² 时编码的算力不到 5%；数据只过一轮时（torchtitan 的 `flux_dev` 配方约 0.7 轮），预先把全集算一遍反而多花算力，只有数据被反复读时才省。稳定省下的是显存（T5-XXL 约 9 GiB 权重可以从卡上拿走）与每步的编码时间。代价是每轮都变的数据增强做不了：随机裁剪、翻转在 latent 上不等价于在像素上做；CFG 置空要单独存一份空文本的嵌入；换 VAE 或文本编码器，缓存全部作废。详见[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)。
[^q3]: 按 token 数打包时，一条 4096-token 的序列可以装一个带三张 1024² 图的样本（3,072 个图像 token 加文本），也可以装 8 个 512-token 的纯文本对话；语言模型线性层的算量两者相同，attention 随各段长度的平方和变化，一个长样本比 8 个短样本多（因果 attention，训练时多约 13 TFLOPs）；视觉编码器的算量却一个约 17 TFLOPs（前向）、一个为零，前向加反向多出约 52 TFLOPs，约为语言模型那部分（约 200 TFLOPs）的四分之一。两包的训练算量约 253 对 188 TFLOPs，差 1.35 倍。8 卡每卡 4 包、两类各半时，按 token 数分配可能让一张卡分到 4 个图像包，它比按算量分配多花约 15% 的时间，所有卡都要在梯度 all-reduce 处等它。打包要按算量而不是按 token 数：装包仍按 token 数（它决定显存），再按每包估算的算量（token 数、各段长度的平方和、各图的 patch 数）用 LPT（Longest Processing Time first，最长任务优先）把包分给各卡，或在装包时把算量也当约束。详见[《变长样本》](/variable-length-samples-bucketing-and-packing.html)。
[^q4]: T5-XXL 约 4.7B 参数，bf16 约 9 GiB。每卡放一份：每卡 9 GiB，无通信；FSDP 分到 8 卡：每卡常驻约 1.35 GiB（分片 1.11 GiB 加不重新分片的根 0.25 GiB），每步前向时要把各 block 的参数 all-gather 一遍；CPU offload：整份 offload 时卡上几乎不占，每步要把约 9 GiB 权重经 PCIe 搬上来；torchtitan 是先 FSDP 分片再 offload，每卡每步只搬自己那一份，约 1.2 GB；预先算好：卡上为零，代价转到存储（见[^q2]）。torchtitan 按 block 分片 T5、不分片 CLIP：CLIP 文本编码器只有约 1.2 亿参数，分片每卡只省 0.2 GiB，却每步多出 12 次集合通信。详见[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)。
[^q5]: 视觉编码器放在第一段时，第一段的算量 = 它分到的语言模型层 + 这个 micro-batch 里所有图像的编码。按 1F1B 模拟，空闲比例的大头来自第一段**平均**变重：带图时约三成，而且加 micro-batch 也摊不掉（m = 32 时纯文本约 10%、带图约 30%）；图像数从 0 到 3 的波动只再多出 1–3 个百分点。所以出路是减轻第一段：视觉编码器单独一组卡（Megatron-Bridge 的 `DistTrainConfig` 与 MegatronMIMO），或第一段少分几层（Qwen3.5-VL 配方切成 16 / 24 层），或者不用流水线并行。视频 DiT 的一条 75,600-token 样本问题在单个样本太大：流水线并行切的是层，每段仍要处理整条序列的激活；上下文并行切的是序列，每张卡只处理一段 token 的激活，attention 时交换 K / V，所以 Megatron-Bridge 的 Wan 14B 配方开 CP 4。视频的 attention 是双向的，不需要因果掩码下的负载均衡。详见[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)。
[^q6]: EMA 多存一份 fp32 权重：11.9B × 4 字节约 44 GiB，FSDP 分到 8 卡时每卡约 5.5 GiB，不分片则每卡 44 GiB；每步对每个参数做一次 $$\theta_\text{ema} \leftarrow d\,\theta_\text{ema} + (1-d)\,\theta$$，是一次逐元素运算，按 H100 带宽算，分片时每卡用 lerp 写法约 5 ms，diffusers 的 foreach 写法读写字节多一倍、约 11 ms，相对一步训练仍小。放 CPU 只省前向反向期间的显存：diffusers 的 `--offload_ema` 把影子放在主机的 pinned 内存里，每步把整份影子经 PCIe 搬上卡、更新完再搬回主机，更新那一刻卡上仍要放下整个影子，不分片时每步往返约 1.9 s。只在保存 checkpoint 时算不行：EMA 是逐步累积的，$$j$$ 步以前的权重以 $$(1-d)\,d^{j}$$ 的系数留在影子里，保存时手上只有当前这一步的权重，补不出来；能省的只有更新频率，每 $$k$$ 步更新一次、衰减相应改成 $$d^k$$，更新与搬运的开销降到 $$1/k$$。checkpoint 要多存这一份。Megatron-Bridge 没有 EMA；torchtitan 的 `optim.ema`（默认关）直接对分片参数更新，天然分片；diffusers 的 `EMAModel` 用构造时传入的参数各 `clone()` 一份，用 FSDP 分片后的参数构造就自动分片，`text_to_image` 脚本从完整模型构造，才是每卡一份完整副本。详见[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)。
[^q7]: torchtitan 的 `flux_dev` 配方不带验证，要自己写进配方；按每 1000 步一次配置，每次 12 个 batch：先对验证样本算一遍 loss，再对其中 `save_img_count` 张图（取 50）做 50 步去噪、开 CFG（每步两次前向）的生成。一张图的生成约是一次训练前向的 100 倍，时间九成多花在生成上；按 50 张算，一次验证每卡约 192 秒，相当于约 51 步训练，每 1000 步多花约 5%；如果每个验证样本都生成图，则约 363 步、多花约 36%。FID 要几千到几万张图：256² 的 FID-10K 约 7.3 GPU·时，在训练卡上同步做要停下很久；交给另一组卡异步做，每 1000 步一次约要 7 张 H100，每 5000 步一次约 1.4 张，训练只付出保存 checkpoint 的时间。Megatron-Bridge 的 FLUX、Wan 训练中只算验证 loss，不生成图。详见[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)。
[^q8]: Megatron-Bridge 用 Energon 读数据，Wan 配方离线算好 VAE latent 与文本嵌入、训练时按序列打包，Qwen3-VL 配方用冻结开关做分阶段训练，并行维度最全（TP / PP / CP / EP），从 Hugging Face 权重转换到大规模预训练都有现成配方，适合大规模 VLM 与视频模型；torchtitan 的 flux 把编码器放在训练卡上、每步现算（T5 用 FSDP 分片），数据管线是 WebDataset 加 CPU 预处理，并行有 FSDP / HSDP / CP，代码短、纯 PyTorch，适合读懂机制与中等规模的文生图训练；diffusers 的训练脚本由 accelerate 驱动，提供 EMA、latent 缓存与时间步加权（EMA 在 SDXL 等脚本里，FLUX 脚本没有），并行以数据并行与 DeepSpeed / FSDP 为主，适合微调与 LoRA。EMA 在 torchtitan 里也有，默认关，验证时不会换上 EMA 权重；Megatron-Bridge 没有 EMA，训练中只算验证 loss、不生成图；torchtitan 的采样验证要自己写进配方。详见[《三个框架的对照》](/multimodal-training-frameworks-compared.html)。
[^q9]: 看两个信号（注意卡在 NCCL 等对端时 GPU 利用率仍显示 100%，所以利用率周期性掉底先指向数据这类主机侧问题）。一是每步的数据等待时间：数据加载跟不上时，所有卡同时在等数据，利用率一起掉；二是各卡的步时间与样本形状分布：负载不均时，各卡的计算时间不同，快的卡在集合通信处等慢的卡，利用率掉的时候各卡不同步，而且与那一步分到的图像数或分辨率相关。看各卡不均要看 `forward-compute` 计时的最小与最大值，`forward-backward` 被计时器的屏障拉平、看不出差别。上线前要采：每步数据等待时间、各卡每步的样本形状（分辨率、图像数、token 数）、冻结编码的耗时、各卡计算时间、验证与 EMA 的耗时、显存峰值。详见[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)。
