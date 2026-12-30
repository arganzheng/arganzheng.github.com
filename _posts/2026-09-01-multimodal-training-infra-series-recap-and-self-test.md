---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（10）：系列总结与通关自测"
subtitle: "Multimodal and Generative Model Training: Series Recap and Final Self-Test"
date: 2026-09-01 20:00:00
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：全系列升到 torchtitan v0.5.0、Megatron-Bridge v0.8.0、diffusers v0.44.0。结论变了四处：torchtitan 有了内置的 EMA（默认关）；它用一个后台线程取数据；它的验证要自己写进配方；VAE 漏关梯度多出的约 15 GiB 只在编码那一刻，整步峰值高约 3 GiB。

九篇正文回答的是一个问题：**一个能把 [LLM](# "tip: Large Language Model，大语言模型。") 训练跑好的团队，接手一个 [VLM](# "tip: Vision-Language Model，视觉语言模型：视觉编码器 + 投影层 + LLM。") 或文生图、文生视频模型的训练，哪些经验还成立、哪些要换**。[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)把一步训练拆成数据、冻结编码、主干三段并记账，[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)处理第一段：解码放哪、编码要不要预先算好，[《变长样本》](/variable-length-samples-bucketing-and-packing.html)处理形状不齐：裁剪、分桶、打包与按算量均衡，[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)处理第二段：不训练的编码器怎样放、冻结在前与在后的区别，[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)把算量不均的模型与十万 token 的视频切到多卡，[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)算时间步、[CFG](# "tip: Classifier-Free Guidance，无分类器引导：推理每步多算一次无条件的前向，按强度把两个预测合成；训练时要按概率把文本条件置空。") 置空与 [EMA](# "tip: Exponential Moving Average，指数滑动平均：训练权重之外再维护一份影子权重，评测与发布用它。") 的系统代价，[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)把生成模型的评测当作一次推理来放，[《三个框架的对照》](/multimodal-training-frameworks-compared.html)走一遍 Megatron-Bridge、torchtitan 与 diffusers，[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)变成配置推导与排障。九篇合起来，是[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)那条训练主线的另一半。

本文不讲新内容，做三件事：把九篇压成一张表与九段回顾，把贯穿全系列的几条线拎出来，然后给一套三段式的通关自测——判断与计算、跨篇综合、面试题。各篇末尾的自测检验的是「这一篇读懂了没有」，这里检验的是「九篇能不能连起来用」。

> **读完这九篇，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

整个系列放在一张图上，箭头是**推导或前置上的依赖**（箭头尾端的结论被箭头头端当作前提），不是阅读顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：多模态与生成模型训练全景：一步训练的三段账，每篇处理账上的哪一段
flowchart TB
    F1["<b>01 负载画像</b><br/>• 一步 = 数据 + 冻结编码 + 主干<br/>• 图像、VLM 与 LLM 同级<br/>• 视频高两个量级"]
    F2["<b>02 数据管线</b><br/>• 解码放 CPU、GPU 还是离线<br/>• 预先算好：换存储与随机性"]
    F3["<b>03 变长样本</b><br/>• 裁剪、分桶、打包<br/>• 按算量而不是 token 数均衡"]
    F4["<b>04 冻结模块放在哪</b><br/>• 每卡一份、分片、offload、预先算好<br/>• 冻结在前与冻结在后"]
    F5["<b>05 异构模型怎样切</b><br/>• VLM：流水线第一段变重<br/>• 视频 DiT：切序列而不是切层"]
    F6["<b>06 扩散训练目标</b><br/>• 时间步、CFG 置空、EMA<br/>• 不改 FLOP 账，改方差与字节"]
    F7["<b>07 评测与训练中的采样</b><br/>• 一次验证约 51 步训练<br/>• 同步、异步、代理指标"]
    F8["<b>08 三个框架的对照</b><br/>• 同一行加噪公式，分歧在这一行之外"]
    F9["<b>09 配置推导与排障</b><br/>• 七步推导<br/>• 按 rank 与样本形状排障"]
    F1 -- "第一段：数据" --> F2
    F2 -- "读进来的形状不齐" --> F3
    F1 -- "第二段：冻结编码" --> F4
    F2 -. "预先算好是第四种放法" .-> F4
    F3 & F4 --> F5
    F1 -- "第三段里扩散的附加项" --> F6
    F6 -- "EMA 权重拿来生成" --> F7
    F5 & F7 --> F8
    F8 --> F9
```

## 一、总览：系列回答的问题与主线

全系列的主张是：**多模态与生成模型训练的单样本算量和 LLM 同一个量级（图像、VLM）或高两个量级（视频），差别在算量之外**——数据要解码，冻结的编码器要前向、占显存，样本的形状各不相同，模型由算量不均的几部分组成。所以先算清一步训练的三段账，再看每个机制改的是账上哪一项。[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)给出的账是：

$$
\text{FLOPs}_\text{部件} = k_\text{lin} \cdot 2 P_\text{tok} N + k_\text{attn} \cdot 4 L N^2 d, \qquad t_\text{sample} = \sum_\text{部件} \frac{\text{FLOPs}_\text{部件}}{\text{峰值} \cdot \eta}, \qquad \text{显存} = 16\, P_\text{训练} + 2\, P_\text{冻结} + \text{激活}
$$

$$(k_\text{lin}, k_\text{attn})$$ 由冻结的位置决定（训练 (3, 3)、冻结在后 (2, 3)、冻结在前 (1, 1)），是《负载画像》与《冻结模块放在哪》；$$N$$ 在样本之间不一样大，是《变长样本》与《异构模型怎样切》；$$2\, P_\text{冻结}$$ 放在卡上、分片、offload 还是挪到存储，是《冻结模块放在哪》与《数据管线》；数据段的供给速率是《数据管线》；EMA 的字节、独立时间步的个数是《扩散训练目标对系统的影响》；验证折合几步训练是《评测与训练中的采样》；把这些排成推导顺序是《配置推导与排障》。

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 公式 |
|---|---|---|---|
| [第一篇：负载画像](/multimodal-training-workload-anatomy-and-cost-ledger.html) | FLUX.1-dev 一张 1024² 图，[DiT](# "tip: Diffusion Transformer，用 Transformer 做去噪网络的扩散模型主干。") 与 T5、[VAE](# "tip: Variational Autoencoder，变分自编码器：训练时用编码器把图像压成 latent。") 编码各多少 FLOPs？换成 Wan 的 5 秒 720p，哪一项变了几个量级？VLM 第一阶段只训投影层，算量为什么还有六成？ | 一步 = 数据 + 冻结编码 + 主干，LLM 只有第三段<br/>视频涨的是 attention 项<br/>算量看梯度要穿过多少层，不看多少参数在更新 | FLUX 1024²：$$N$$ = 4608、前向 74.4 T、训练 223 T、编码算力占 4.2%（256² 按配方全量重算占一步时间 12%）<br/>LLM 4096 token 201 T<br/>Wan：75,600 token、attention 72%、19.6 P、主干 49.5 s、含 VAE 编码约 51 s<br/>Qwen3-VL 三张图：全量 253 T、第一阶段 158 T（62%）<br/>$$k$$：(3, 3)、(2, 3)、(1, 1) |
| [第二篇：数据管线](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) | torchtitan 256² 训 FLUX 时把 latent 与 T5 嵌入预先算好，每样本存储从多少变成多少？省下的是算力还是显存？哪些增强做不了？ | 处理放得越靠前，训练越省、存储越贵、能每轮重新随机的越少<br/>预先算好总省显存与编码时间，算力只在数据用一次以上时才省 | 105 KiB → 4.03 MiB（39 倍），T5 嵌入是 latent 的 128 倍<br/>cc12m 1.07 → 42 TiB，读带宽 45 倍<br/>81 帧 720p 解码 213.6 MiB，预先算好每样本 11 MiB<br/>$$W \ge B \cdot t_\text{cpu} / t_\text{step}$$<br/>0.7 轮时预先算好多花约 12 GPU·h |
| [第三篇：变长样本](/variable-length-samples-bucketing-and-packing.html) | 一半纯文本、一半带三张 1024² 图，按 token 数打成等长序列后各卡视觉编码器算量差多少？怎样打包才能各卡一样忙？ | token 数决定显存，算量还看 patch 数与各段长度<br/>装包按 token 数，分包按算量 | 1920×1080：256 / 4,080 / 2,040 token<br/>1024² 图 1,024 token、视觉编码器前向 5.8 T<br/>11 个桶 token 数差不到 1.2%<br/>图像包 253.0 T 对文本包 187.8 T（1.35 倍），视频 1.8 倍；8 卡最坏多花 15%<br/>`cu_seqlens_padded` 补齐到 $$2 \cdot \text{CP}$$ |
| [第四篇：冻结模块放在哪](/frozen-encoders-placement-and-precompute.html) | 8 卡 [FSDP](# "tip: Fully Sharded Data Parallel，完全分片数据并行：参数、梯度、优化器状态按卡切开，用到某层时再 all-gather 收齐。") 训 FLUX，T5-XXL 四种放法各占多少显存、每步多花多少时间？为什么只分片 T5、不分片 CLIP？ | 冻结参数只剩权重、前向与搬运三项<br/>token 数够时分片与 offload 藏得住，只有预先算好省时间<br/>冻结在后省参数侧，不省激活侧 | T5 4.76B：每卡一份 8.87 GiB、分片常驻 1.35 GiB、分片加 offload 0.25 GiB<br/>藏得住：$$T > \eta \cdot \text{峰值} / \text{带宽}$$，NVLink 约 1,300、PCIe 约 7,900<br/>预先算好省 0.44 s / 3.78 s（12%）<br/>CLIP 分片只省 0.2 GiB<br/>VAE 漏关梯度：编码时多约 15 GiB，整步峰值高约 3 GiB |
| [第五篇：异构模型怎样切](/heterogeneous-model-parallelism-vlm-and-video-dit.html) | 4 段流水线、视觉编码器在第一段、图像数 0 到 3，空闲怎样变？是波动还是平均变重？视频为什么切序列而不加流水线段？ | LLM 切法默认三件事：每层一样重、每个 micro-batch 一样重、一个样本放得进一张卡<br/>VLM 打破前两件，修均值；视频打破第三件，切序列 | 第一段 130 ms + 每张图 44 ms<br/>$$m$$ = 32：纯文本 10.4%、带图 29.7%；方差只值一两个点<br/>重切 6 / 11 / 11 / 8：6.53 → 5.27 s<br/>Wan：[PP](# "tip: Pipeline Parallel，流水线并行：按层把模型切成几段，micro-batch 依次流过。") 4 空闲 75%，[CP](# "tip: Context Parallel，上下文并行：把一条序列按 token 切到几张卡，attention 时交换 K / V。") 4 算是搬的 14 倍<br/>30B-A3B 的视觉编码器是语言模型的 54% |
| [第六篇：扩散训练目标](/diffusion-training-objective-system-costs.html) | 12B DiT 加 EMA，8 卡 FSDP 每卡多占多少、每步多花多少？EMA 放卡上、放 CPU 还是只在保存时算？ | 三样附加项都不改 FLOP 账<br/>时间步改 loss 方差，要数独立 $$\sigma$$ 的个数<br/>EMA 按字节记 | 独立 $$\sigma$$：torchtitan 256 个，Megatron-Bridge 默认不随 [DP](# "tip: Data Parallel，数据并行。") 增长，Wan 一包 1 个<br/>置空 0.447、两路都空 20%<br/>EMA 44.3 GiB，分片每卡 5.54 GiB、5.3 / 10.7 ms<br/>checkpoint 133 → 177 GiB<br/>bf16 时间步在 [0.5, 1) 只有 128 个值 |
| [第七篇：评测与训练中的采样](/generative-model-evaluation-and-in-training-sampling.html) | 每 1000 步一次验证相当于多少步训练？一次 [FID](# "tip: Fréchet Inception Distance：比较生成图与真实图在 Inception-v3 特征上的分布距离，越小越好。") 在训练卡上要停多久，交给另一组卡要几张？ | 生成模型的评测是一次推理，算力 99.9% 以上在生成<br/>同步、异步、代理指标三种放法 | 一次验证 192 s ≈ 51 步、每 1000 步多 5%<br/>生成时 all-gather 69 ms 长于计算 52 ms<br/>FID-10K 7.3 GPU·h、停 55 分钟；异步每 1000 步 7 张卡<br/>EMA 有效窗口 $$(10 + s) / 9$$ 步 |
| [第八篇：三个框架的对照](/multimodal-training-frameworks-compared.html) | 三个框架各把编码器、数据管线放在哪，并行能做到几维？各适合什么规模？ | 训练目标是同一行公式，分歧在这一行之外<br/>选型看一个模型能不能整个放进一张卡做前向反向 | torchtitan：FSDP / [HSDP](# "tip: Hybrid Sharded Data Parallel：节点内 FSDP 分片、节点间复制。") / CP，编码现算<br/>Megatron-Bridge：[TP](# "tip: Tensor Parallel，张量并行：把一层的权重矩阵切到多卡。") / [SP](# "tip: Sequence Parallel，序列并行：配合 TP 把 LayerNorm、dropout 的激活按序列切开。") / PP / CP / [EP](# "tip: Expert Parallel，专家并行：MoE 的专家分到不同的卡上。")，扩散模型编码离线，无 EMA<br/>diffusers：只有数据并行一维；DDP 全量微调 FLUX 每卡 177 GiB<br/>q、k、v 按 query group 交错 |
| [第九篇：配置推导与排障](/multimodal-training-configuration-and-troubleshooting.html) | GPU 利用率在 40% 到 90% 之间跳，是数据跟不上还是负载不均？上线前采哪些信号？ | 七步推导，并行排第六：显存按最重的 micro-batch 算<br/>数据、负载不均、慢卡按 rank 与样本形状区分 | Qwen3-VL-8B [SFT](# "tip: Supervised Fine-Tuning，监督微调。")：TP 2 × DP 4、[mbs](# "tip: micro-batch size，每个 micro-batch 的样本数。") 2、一图一文配对、每卡 59 GiB、一步 1.46 s<br/>Wan 32 卡：TP 2 × CP 4 × DP 4、打包容量 75,600、11 层重算快 18%、一步约 54 s<br/>看 `forward-compute` / `backward-compute` 的 min 与 max |

Table: 九篇的核心问题、结论与必记数字

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿全系列的六条线：一张账、冻结的位置、token 数不等于算量、现算还是预先算好、多出来的随机量与状态、生成就是推理<br/>外加一张概念关系图与概念表 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 7 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 第一篇：负载画像——一步训练的三段账

**核心问题**：FLUX.1-dev 训一张 1024² 的图，DiT 的前向反向、T5 与 VAE 的编码各多少 FLOPs？换成 Wan 的 5 秒 720p 视频，哪一项变了几个量级？VLM 第一阶段冻结 [ViT](# "tip: Vision Transformer，把图像切成 patch 当 token 的视觉编码器。") 与 LLM、只训投影层，算量为什么还有全量训练的六成？

**结论**：一步训练分三段：数据（CPU 上读取、解码、缩放、裁剪）、冻结编码（文本编码器、VAE 编码器、冻结的 ViT，只做前向）、主干（训练的部分，前向加反向）；LLM 训练只有第三段。扩散训练的一个样本只走**一次**去噪网络：flow matching 的 $$x_t$$ 在任意时间步都能由干净 latent 和噪声直接算出，每个样本随机取一个时间步、前向一次、反向一次，所以训练一个 FLUX 1024² 样本是推理一次 28 步生成的 1/9，Wan 是 1/33。FLUX.1-dev 1024² 是 4,096 个图像 token 加 512 个文本 token，DiT 前向 $$59.5 + 14.9 = 74.4$$ T，训练 223 T；T5 4.84 T、VAE 编码 4.88 T、CLIP 0.01 T，合计 9.7 T，占 4.2%，与 8B LLM 一条 4096-token 序列的 201 T 同一个量级。Wan2.1-14B 720p 81 帧是 75,600 个 token，前向 6.52 P，其中 attention 4.68 P（72%），训练 19.6 P：变了两个量级的是 attention 项（14.9 T → 4.68 P，约 315 倍），线性项只涨 30 倍。Qwen3-VL-8B 一条带三张 1024² 图的 4096-token 样本，全量训练 $$3 \times (17.4 + 67.0) = 253$$ T；第一阶段只训 merger 与 3 个 deepstack merger（约 1.6 亿参数，1.8%），视觉编码器冻结在前、只做前向（16.4 T），语言模型冻结在后、梯度要穿过全部 36 层才到 merger（线性层 dX 共 2 倍、attention 3 倍，138.8 T），合计约 158 T，是全量的 62%。

**必记**：

- $$N = \frac{H}{16} \cdot \frac{W}{16} + N_\text{txt}$$（FLUX：VAE 8 倍、2×2 打 patch）；Wan 720p 81 帧 $$45 \times 80 \times 21 = 75{,}600$$。
- 前向 $$2 P_\text{tok} N + 4 L N^2 d$$（因果 attention 第二项减半）；训练的部件 3 倍，冻结在后 (2, 3)，冻结在前 (1, 1)、不存激活。
- 256² 时 $$N = 768$$，主干训练 31.0 T，torchtitan 配方开全量激活重算后 41.3 T；冻结编码 5.1 T，约占一步时间的 12%（每卡 0.44 s / 3.78 s）：文本编码只看文本长度，不随分辨率降。
- 每样本字节：LLM 16 KiB、FLUX 1024² 解码裁剪后 12 MiB（fp32）、Wan 81 帧解码后 214 MiB、Qwen3-VL 三张图的 `pixel_values` 72 MiB。
- 显存：训练参数 16 字节、冻结参数 2 字节；Wan 一个样本激活不重算 415 GiB、全量重算 39 GiB。
- [MFU](# "tip: Model FLOPs Utilization，模型 FLOPs 利用率：实际有效 FLOPs ÷ 峰值 FLOPs。") 0.4 时每样本：LLM 0.51 s、FLUX 1024² 0.60 s、Qwen3-VL 全量 0.64 s（第一阶段 0.40 s）、Wan 约 51 s（主干 49.5 s 加 3D VAE 编码约 1.9 s）；FLUX 256² 按默认配方（全量重算）每卡每秒要供给 8.5 个样本。
- 放大器：2048² 每样本是 1024² 的 5.6 倍；121 帧是 17 帧的 18 倍；图像数不进 DiT 的 token 数，进 VLM 的。

**常见误解**：「扩散训练和推理一样，每个样本要走几十步」——训练每个样本只取一个时间步，FLUX 是推理的 1/9、Wan 是 1/33，时间步只改输入数值、不改算量。另一个：「冻结了 98% 的参数，算力就省了九成多」——算量看梯度要穿过多少层，第一阶段只训 1.8% 的参数，算量仍有 62%。

### 2. 第二篇：数据管线——解码、预处理与预先算好的 latent

**核心问题**：torchtitan 默认 256² 训练 FLUX 时，把 VAE latent 与 T5 文本嵌入预先算好存起来，每样本的存储从多少变成多少？省下的是算力还是显存？哪些数据增强会因此做不了？

**结论**：LLM 的预处理全在离线做完，训练时按下标读整数；多模态的数据管线要决定解码、缩放、编码各放在离线、CPU 还是 GPU 上。样本存成 WebDataset 的 tar 分片，顺序读快、不能随机访问；Energon 给每个 tar 建 `.tar.idx` 字节偏移索引补上随机访问。图像在 CPU 上预处理：torchtitan 丢掉短边小于 256 的图，短边缩到 256 后随机裁成方块，交出 768 KiB 的 float32。视频 81 帧 720p 解码后 213.6 MiB，在线解码时 worker 的内存与 CPU 核数是上限，不够时用 [NVDEC](# "tip: NVIDIA GPU 上的硬件视频解码单元。")（H100 有 7 个）；冻结编码器又不要每轮重新随机时，解码与编码都放到离线。预先算好之后，256² 的样本从约 105 KiB（JPEG 加 caption）变成约 4.03 MiB：T5 嵌入 $$512 \times 4096$$ bf16 是 4 MiB，是 32 KiB latent 的 128 倍；cc12m 全集从 1.07 TiB 变成 42 TiB，读带宽涨约 45 倍。视频相反，latent 占大头，每样本 11 MiB，比解码后的像素小 19 倍。总是省下的是显存（T5-XXL 约 9 GiB 离开训练卡）与每步的编码时间；**算力只在数据被用一次以上时才省**，`flux_dev` 配方只训 0.7 轮，预先算好全集反而多花约 12 GPU·h。做不了的是每轮重新随机的东西：随机裁剪与翻转被固定在编码那一次，VAE 后验的采样被固定；时间步与噪声在训练步里抽，不受影响。CFG 置空存一份空文本的嵌入、加载时按概率替换，与现算逐位相同；全零张量不是空文本的嵌入。

**必记**：

- 每样本四种样子：105 KiB（存储）→ 773 KiB（worker 交出）→ 4.03 MiB（卡上算出 / 预先算好）。
- 1024² 时 latent 512 KiB，每样本 4.50 MiB，文本嵌入是 latent 的 8 倍；视频 latent 9.23 MiB 加 umT5 嵌入 1.77 MiB，共 11 MiB。
- 数据加载进程 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$；不够时 GPU 利用率每 $$W$$ 步掉一次底；预取缓冲只盖住开头。
- torchtitan 用训练进程里的一个后台线程取数据，预取 2 个 micro-batch，没有 worker 数可调；Megatron-Bridge 的 Wan 每 rank 16 个 worker，TP、CP 组里每个 rank 各读一遍。
- 断点续训：LLM 存一个整数；torchtitan 按 DP rank 存 Grain 迭代器的状态，恢复后裁剪与 CFG 置空能复现，时间步与噪声不能；Energon 存每个 worker 的 slice 顺序、位置与缓冲区里的样本键，写在 `energon/iter_N/`。改了 DP 大小，两者都拒绝恢复；Energon 可以先用 `energon checkpoint redist` 离线重分。

**常见误解**：「预先算好就省算力」——数据只过一轮时现算与预先算好的编码算力相同，0.7 轮时预先算好反而多编码那 0.3 轮没用上的样本。另一个：「预先算好能把图像数据压小」——256² 时每样本是原始数据的 39 倍，大头是文本嵌入。

### 3. 第三篇：变长样本——分桶、打包与负载均衡

**核心问题**：一个 VLM 的 batch 里一半是纯文本样本、一半是带三张 1024² 图的样本，按 token 数打成等长序列之后，各卡的视觉编码器算量差多少？怎样打包才能让各卡一样忙？

**结论**：形状不齐有三个来源：图像的 token 数随面积，视频再乘时长，VLM 再乘图像数并按原始分辨率出 token。同一张 1920×1080 的照片，torchtitan 的 FLUX 裁成 256²、256 个 token，diffusers 分桶缩成 768×1360、4,080 个，Qwen3-VL 的处理器缩成 1088×1920、2,040 个。处理办法有三种：统一裁成方块（torchtitan，张量规整、各卡等量，丢掉构图、宽高比与小图）；分桶（diffusers 的 11 个等像素预算的宽高比桶，token 数差不到 1.2%，各卡近似等量，桶越细缓冲越大、冷门桶越难凑满）；打包（Megatron-Bridge 的 Qwen3-VL 与 Wan，Energon 在每个 worker 里攒 `packing_buffer_size` 个样本 [FFD](# "tip: First Fit Decreasing：按长度降序，逐个放进第一个放得下的箱子。") 装箱，一箱拼成一条 [THD](# "tip: 把一包里各样本的 token 首尾相接排成一维（token、head、dim）的布局。") 序列，`cu_seqlens` 隔开样本）。打包之后，**token 数相同不等于算量相同**：一条 4096-token 序列装一个三图样本时，视觉编码器要处理 12,288 个 patch，前向 17.4 T、训练 52 T，装 8 个 512-token 对话时为零；按该篇的计算两包训练算量 253.0 对 187.8 T，差 1.35 倍，视频包差 1.8 倍。8 卡每卡 4 包时按 token 数分配，最慢的卡比按算量分配多花 15%。装包仍按 token 数（它决定显存），分包按每包估算的算量（token 数、各段长度的平方和、各图的 patch 数）用 [LPT](# "tip: Longest Processing Time first：按算量从大到小，逐个分给当前最轻的卡。") 分给各卡，或在装包时把算量也当约束；Megatron-Bridge v0.8.0 的 Energon 打包只看 token 数、不跨卡；torchtitan 有两个现成的均衡器（`LocalBalancer`、`GlobalBalancer`），默认关，默认的算量不含视觉 patch。

**必记**：

- Qwen3-VL-8B 一张 1024² 图 4,096 个 patch、合并后 1,024 个 token、前向 5.8 T；2048² 是 4,096 个 token、48.2 T；Megatron-Bridge 的默认 `max_pixels=1003520` 把 1024² 缩到 992²、961 个 token。
- Wan 从 480p 单帧到 720p 81 帧，token 数差 48 倍、算量差 163 倍。
- 分桶的缓冲 ≈ 桶数 × 每卡 batch：图像 11 个桶、每卡 32 张约 350 个样本；视频 36 个桶缓冲 36 段解码后的视频，约 7.5 GiB。
- 样本边界：`cu_seqlens` 与 `cu_seqlens_padded`（开 CP 时每段补齐到 $$2 \cdot \text{CP}$$），`position_ids` 每段从 0 数，每段最后一个 label 是 -100；视觉编码器按帧另有一套；Wan 的 cross-attention 里 Q 与 K / V 用两套边界。变长 attention 的算量是 $$\sum_i s_i^2$$。
- Wan 打包后 latent 的 batch 维是 1，一包只采一个时间步；loss 按 token 平均，480p 81 帧视频与 6 张图同包时视频占 78%。

**常见误解**：「token 数相同，算量就相同」——图像包多出视觉编码器与一个长样本的 attention，差 1.35 倍。另一个：「打包后每个样本各自采一个时间步」——一包共用一个 $$\sigma$$，每步独立的时间步样本数从样本数降到包数。

### 4. 第四篇：冻结模块放在哪——文本编码器、VAE 与冻结的 ViT

**核心问题**：8 张 H100 用 FSDP 训 FLUX，T5-XXL 每卡放一份、FSDP 分片、CPU offload、预先算好，四种放法各占多少显存、每步多花多少时间？torchtitan 为什么只分片 T5、不分片 CLIP？

**结论**：冻结的参数不进优化器、不产生梯度，每个只占 2 字节，账上只剩三项：权重的显存、每步前向的时间、分片或 offload 时搬运权重的字节。torchtitan `flux_dev` 默认配置（8 卡 FSDP、每卡 32 个 256² 样本、T5 512 token、一步约 3.78 s）下：T5 编码器 4.76B，每卡一份 8.87 GiB、无通信；FSDP 分片 1.11 GiB 加不重新分片的根 0.25 GiB，常驻 1.35 GiB，每步经 NVLink 收 8.1 GB，每块搬 1.1 ms、算 16 ms，藏在计算后面，时间不变；分片再 offload，卡上只剩根 0.25 GiB，每步再经 PCIe 搬 1.2 GB，也藏得住；预先算好，卡上为零，省掉编码的 0.44 s（一步的 12%），代价转给存储。藏得住的条件是每卡每步过模块的 token 数 $$T > \eta \cdot \text{峰值} / \text{带宽}$$：NVLink 约 1,300，PCIe 约 7,900；T5 的 $$T = 16{,}384$$。CLIP 每样本 77 个 token，$$T = 2{,}464$$，计算与通信比是 T5 的 1/6.6；更关键的是它只有 0.12B 参数，分片只省 0.2 GiB，不到 80 GB 的 0.3%。冻结在源码里只改一个布尔值 `requires_grad=False`，其余都在构造时由它推出：autograd 不建图、Megatron 的 DDP 不分配梯度 buffer、优化器参数组不收它、冻结的线性层只存权重只算 dX；所以换阶段要重建。冻结在训练模块之后（Qwen3-VL 第一阶段的语言模型）省参数侧、不省激活侧：前向、dX、激活保存与 TP 通信一样不少，参数与优化器状态从 147 GiB 降到 18.7 GiB，算量仍是 62%。

**必记**：

- FSDP2 对根模块默认不在前向后重新分片，冻结模块没有反向，根就一直收齐：T5 多 0.25 GiB，umT5 多 2 GiB；显式传 `reshard_after_forward=True`。
- 漏关一个参数不报错：torchtitan 的 VAE 没有 `requires_grad_(False)`、编码又不在 `no_grad` 里，按结构估算每卡在编码那一刻多存约 15 GiB 激活，进 DiT 之前释放，整步峰值高约 3 GiB。
- 1024²、每卡 4 个样本时 $$T = 2{,}048$$，低于 PCIe 门槛：整份 offload 每步多约 0.14 s，分片加 offload 仍藏得住。
- 精度：冻结编码器的误差是条件的系统偏移，训练与推理的编码精度、调用方式（是否传 `attention_mask`）要一致；每卡一份时 FP8 省 4.4 GiB，分片后只省 0.55 GiB；预先算好时精度只付一次离线计算。torchtitan 的编码器开 FSDP 时 bf16、否则 fp32。
- 四种冻结组合（Qwen3-VL 三张图）：只训 merger 158 T（62%），冻结 ViT 训其余 220 T，冻结语言模型训其余 191 T（约 76%）。

**常见误解**：「把冻结的编码器分片或 offload 一定拖慢每步」——每卡每步 token 数过门槛时搬运藏在计算后面，T5 分片后时间不变，只有预先算好省时间。另一个：「只训 0.16B 参数，算量就小」——冻结在后的语言模型照样前向、算 dX、存激活、做 TP 通信。

### 5. 第五篇：异构模型怎样切——VLM 与视频 DiT 的并行

**核心问题**：VLM 用 4 段流水线训练，视觉编码器放在第一段，一个 batch 里每个样本的图像数从 0 到 3 不等，流水线的空闲比例怎样变化？是图像数的波动还是第一段平均变重造成的？视频 DiT 的一条 75,600-token 样本，为什么要切序列而不是加流水线段？

**结论**：LLM 的切法默认了三件事：每层一样重、每个 micro-batch 一样重、一个样本放得进一张卡。VLM 打破前两件，视频 DiT 打破第三件，图像 DiT 一条都没打破。Megatron-Bridge 的 Qwen3-VL 把视觉编码器整个建在流水线第一段、只按 TP 切；Qwen3-VL-8B 按 10 / 10 / 10 / 6 切，第一段每个 micro-batch 130 ms 加每张图 44 ms（按公式估算，MFU 0.4）。8 个 micro-batch 纯文本时一步 1.41 s、空闲 27.8%；图像数依次 3、0、2、1、0、3、1、2 时一步 1.82 s、空闲 36.8%，算量只多 13%，时间多 29%。$$m = 32$$ 时纯文本降到 10.4%，带图停在 29.7%：稳态下流水线按最慢一段的节拍走，第一段平均 196 ms，其余 130、130、117 ms，每拍都空等，约 27%，与 $$m$$ 无关。**大头是图像数的均值**，同样 12 张图平均分只比随机分快 1% 到 3%。出路有三种：少给第一段几层（重切 6 / 11 / 11 / 8，一步 6.53 → 5.27 s；Qwen3.5-VL 35B-A3B 配方用 16 / 24），修均值不修方差，第一段至少留 deepstack 要的 3 层；视觉编码器单独一组卡（`DistTrainConfig`，一步 4.64 s，视觉卡配不好就闲，不支持 CP 与 Energon 打包）；不用流水线，把不均交给数据并行与按算量打包。视频 DiT 的问题在单个样本太大：Wan 14B 一个 720p 样本一层激活 10.4 GiB，配方一步 1 个样本，PP 4 只有一个 micro-batch，空闲 75%，128 卡、每个数据并行组 8 个样本时仍有 27%；CP 4 没有气泡，每步算 3.66 TFLOPs、搬 194 MB 的 K/V，算是搬的 14 倍，TP 2 × CP 4 每卡 51.5 GiB，TP 2 × 数据并行 4 是 66.2 GiB，且激活没有切开。

**必记**：

- 只训 merger 时视觉编码器没有反向，每张图从 44 ms 降到 14.7 ms，但第一段仍是瓶颈：$$m = 32$$ 时一步多 21%（全量训练多 44%）。
- [MoE](# "tip: Mixture of Experts，混合专家：每层有多个 FFN 专家，每个 token 只经过路由选中的几个。")：视觉编码器稠密、只在第一段、只按 TP 切；专家按 EP 摊在每一段，默认 ETP = 1、EP 组与 TP（× CP）组重叠。30B-A3B 是 8 卡 TP 4 × PP 2 × EP 4，每卡每层 32 个专家；三张图的视觉编码器前向是语言模型的 54%（8B 是 26%）。
- 235B-A22B 是 256 卡 TP 4 × PP 16 × CP 2 × EP 8；94 层要靠 embedding / loss 计入切分（96 = 16 × 6）才能分成 16 段；CP 2 下默认每个 CP rank 编码全部图像，第一段是中间段的 1.48 倍，开 `vision_dp_when_cp` 后 1.27 倍。
- 双向 attention 顺序切就均衡（因果是 1 : 3 : 5 : 7）；打包后要按文档切，顺序切最慢的卡是平均的 1.27 倍。CP 藏得住的条件 $$n \cdot d_q / d_{kv} > \eta \cdot \text{峰值} / \text{带宽}$$。
- 图像 DiT：FLUX 12B 用 FSDP 就够；256² 一个样本 768 个 token，CP 2 时搬 K/V 比算 attention 慢 3 倍。
- 视频 CP 与 LLM 长上下文 CP 同一个量级：Qwen3-8B 的 128K 序列与 Wan 720p 前向都在 7 P 上下、attention 都占 72%；不同在掩码、K/V 宽度（Wan 是 MHA，同样 token 数多搬 4 倍字节）、cross-attention 的文本也被切开，以及视频从第一步起就要 CP。

**常见误解**：「加大 micro-batch 数就能摊掉图像带来的气泡」——那是填充与排空的气泡，第一段平均变重带来的空闲不随 $$m$$ 变小。另一个：「视频 CP 也要像 LLM 那样头尾配对做负载均衡」——双向 attention 顺序切天然相等，PyTorch 的环形 attention 对双向打开负载均衡直接报错；要处理的是打包后的文档边界。

### 6. 第六篇：扩散训练目标对系统的影响——时间步、CFG 置空与 EMA

**核心问题**：给 12B 的 DiT 加 EMA，8 卡 FSDP 下每卡多占多少显存、每步多花多少时间？EMA 权重该放卡上、放 CPU，还是只在保存 checkpoint 时算？

**结论**：扩散训练多出的三样东西都不改 FLOP 账：时间步采样改的是 loss 的方差，CFG 置空改的是数据管线要准备什么，EMA 的代价按字节记。时间步：torchtitan 均匀、diffusers 默认均匀并提供 logit-normal 与 mode、Megatron-Bridge 用 logit-normal 加 shift 与混入均匀；logit-normal(0, 1) 把两端 10% 区间的样本从各 10% 降到各 1.4%。平均扩散独有的那部分方差靠的是一步里**独立的 $$\sigma$$ 个数**：torchtitan `flux_dev` 每样本一个、各 DP rank 种子不同，256 个（打开 CP 时同一样本的各 CP rank 也会抽到不同的值，要改）；Megatron-Bridge 每个 micro-batch 一个，`data_parallel_random_init` 默认关、各 DP rank 种子相同，扩 DP 时独立个数不增长；Wan 一包只有一个。loss 加权按 Kish 有效样本数 $$(\sum w)^2 / \sum w^2$$ 折算：`cosmap` 与 $$1 + s\,\sigma$$ 损失 4%–7%，`sigma_sqrt` 在 1000 档离散 $$\sigma$$ 上把 256 个样本变成 0.64 个。CFG 置空：torchtitan 在数据处理里让 T5、CLIP 各以 0.447 的概率换成空字符串（两路都空 20%），空文本照样过编码器；Megatron-Bridge 的 FLUX 默认不置空、打开时整批换成全零张量；Wan 不置空、推理用负向提示词。EMA 是一份 fp32 影子：11.9B × 4 字节 = 44.3 GiB，用 FSDP 分片后的参数构造时同样分片，每卡 5.54 GiB；每步一次逐元素更新，`_foreach_lerp_`（每参数 12 字节）5.3 ms、diffusers 的 foreach 写法（24 字节）10.7 ms，不到一步 3.78 s 的 0.4%。从完整模型构造（diffusers 脚本的做法）时每卡 44.3 GiB，加上默认配置约 36.4 GiB 的峰值超过 80 GB。应当放卡上并与 FSDP 同样分片；放 CPU 只省前向反向期间的显存，完整副本每步 PCIe 往返约 1.9 s；可以每 $$k$$ 步更新一次、衰减取 $$d^k$$；只在保存 checkpoint 时算做不到——EMA 是整条轨迹的加权和。

**必记**：

- 每步多出的随机量：每样本一个时间步、一份与 latent 同形状的噪声、每个文本编码器一次是否置空的硬币；同一个样本被 TP、CP 切到的卡必须抽到同样的值，不同 DP rank 应不同。
- Megatron-Bridge 的 FLUX 扩到 8 卡（TP 2、DP 4）、全局 batch 16、micro-batch 1：一步只有 4 个独立 $$\sigma$$。
- EMA 让 checkpoint 从 133 GiB 变成 177 GiB；恢复要带 `optimization_step`，否则衰减从 0 重新爬升。diffusers 默认 `decay=0.9999`，实际衰减 $$\min((1 + s)/(10 + s), 0.9999)$$。
- 混合精度：时间步在三个框架里都以 bf16 进模型，$$[0.5, 1)$$ 只有 128 个可表示的值，与加噪用的 fp32 $$\sigma$$ 最多差 0.002；0–1000 的整数时间步转 bf16 只剩 507 个值；loss 一律升到 fp32 求和。
- Wan2.1-14B（14.3B）加 EMA：完整 53.3 GiB，分片每卡 6.66 GiB。

**常见误解**：「全局 batch 有多大，一步就有多少个独立时间步」——Megatron-Bridge 默认各 DP rank 抽到同样的 $$\sigma$$ 与噪声，Wan 一包只有一个。另一个：「`decay=0.9999` 就是平均最近 1 万步」——默认调度 $$(1+s)/(10+s)$$ 在 30,000 步时衰减才 0.99970、窗口约 3,334 步，上限从头到尾没起作用。

### 7. 第七篇：评测与训练中的采样——生成模型的评测是一次推理

**核心问题**：torchtitan 打开验证后每 1000 步做一次，一次验证相当于多少步训练的算力？要算一次 FID 的话，在训练的卡上做要停多久，交给另一组卡做要多少卡？

**结论**：LLM 与 VLM 的验证是一次前向的 loss，几秒；扩散模型的验证 loss 随时间步变、要固定时间步才可比，而且只检查单步预测，测不到 50 步采样路径、CFG 与 VAE 解码的问题，看生成质量就要真的生成——一张图 50 步 × CFG 2 = 100 次前向。torchtitan 的 `flux_dev` 不带 validator，要自己写进配方；按每 1000 步一次配置，它与训练同步执行：每卡 12 个 batch、384 个样本按固定的 8 个时间步轮转算验证 loss，约 15 s；前 50 个样本（`save_img_count=50`）各生成一张 256² 图，每次前向只有 1536 个 token，FSDP 收齐 20.8 GB 参数要 69 ms、比计算的 52 ms 长，一张 3.53 s，50 张 176 s。合计约 192 s，相当于 51 步训练，每 1000 步多 5%，九成多在生成；按算量只值约 39 步，差的是 all-gather。`save_img_count=-1` 时约 363 步、多 36%；只算 loss 时 4 步、0.4%。FID 至少要 1 万张图：256²、50 步 CFG 一张 1.04 P，批量生成约 2.64 s，FID-10K 7.3 GPU·h，在 8 张训练卡上同步做要停约 55 分钟（约 870 步）；交给另一组卡异步做，评测卡数 = 生成量 × 每张时间 / 间隔的墙钟时间，每 1000 步一次要 7 张 H100，每 5000 步一次要 1.4 张，训练只付出存 checkpoint 的时间。Megatron-Bridge 的 FLUX、Wan 每 2000 步、Qwen3-VL 每 500 步只算 32 个迭代的验证 loss，不生成图。

**必记**：

- 生成时藏住 all-gather 的门槛约 2,130 个 token：一次生成 2 个以上 prompt（3072 个 token）。
- 指标本身的特征提取可以忽略（Inception 每张 11 GFLOPs，生成一张 256² 图 1033 T）：1024² 的 FID-30K 约 157 GPU·h，GenEval 1.6–3.2 GPU·h，Wan 720p 的 VBench 约 2,166 GPU·h。
- FID 要估 2048 维特征的协方差，少于 2049 张时不满秩；不同样本数的 FID 不能比。
- 三种放法：同步（不加资源，训练停）、异步（多一组卡，结果晚一个间隔）、代理指标（固定时间步的验证 loss、固定 seed 的小图集，每次十几秒，不能代替正式指标）；常见组合是代理指标加异步正式指标。
- 监控用训练权重，正式指标、选 checkpoint 与发布用 EMA 权重；EMA 有效窗口 $$(10 + s) / 9$$ 步，约 9 万步后固定为 1 万步。在训练卡上换 EMA 验证要 `store` / `restore` 经 PCIe 搬 96 GB、约 2 s。

**常见误解**：「扩散模型像 LLM 一样看验证 loss 就够」——它测不到采样路径、CFG、VAE 解码与多样性。另一个：「一次验证生成了 400 张图，可以顺手算 FID」——样本少于 2049 张时协方差不满秩，400 张算出来的 FID 不能用。

### 8. 第八篇：三个框架的对照——Megatron-Bridge、torchtitan 与 diffusers

**核心问题**：同一个「训一个带冻结编码器的模型」的需求，三个框架各把编码器放在哪、数据管线在哪、并行能做到几维？各自适合什么规模的任务？

**结论**：三个框架的训练目标是同一行公式：$$x_t = (1-\sigma)\,x_0 + \sigma\,\varepsilon$$，目标 $$\varepsilon - x_0$$，MSE；分歧全在这一行之外。torchtitan 的训练步是通用的 `TrainingEngine`，FLUX 只实现 `FluxModel.preprocess_inputs`（编码、加噪、CP 切分）；T5、CLIP、VAE 每步在训练卡上现算（T5 按 block 用 FSDP 分片）；数据是 HF datasets 流式读 WebDataset、CPU 上解码裁剪；并行有 FSDP、HSDP、CP；采样验证与 EMA 都有，默认都关。Megatron-Bridge 的配方是返回 `ConfigContainer` 的函数，provider 把模型结构与并行度放在同一个 dataclass 里，step 函数只管前向与 loss，反向与 micro-batch 归 Megatron-Core 的 `forward_backward_func`；FLUX 与 Wan 的编码离线算好、训练进程不加载编码器，Wan 用 Energon 在线打包，Qwen3-VL 用 `freeze_*` 开关；并行有数据并行（分布式优化器）、TP、SP、PP、CP、EP，可以全部组合；只算验证 loss，没有 EMA，FLUX 默认不做 CFG 置空。diffusers 是一个脚本加 accelerate：编码器在训练卡上，冻结编码器的放法都是命令行开关（`--cache_latents`、`--offload` 一类）；`EMAModel` 在 SDXL 等脚本里，FLUX 脚本没有；主进程采样验证；并行只有数据并行一维（DDP、DeepSpeed ZeRO、FSDP）。权重进出：diffusers 训练的就是 Hugging Face 的类；torchtitan 拆开融合的 `qkv` 与 `linear1`、对调最后一层 adaLN 的 shift 与 scale；Megatron 按 query group 交错 q、k、v，让 TP 等分时每个 rank 拿到完整的组。选型看一个模型能不能整个放进一张卡做前向反向：能，用 diffusers（微调、LoRA）或 torchtitan（FSDP 放得下的预训练）；不能，用 Megatron-Bridge（大规模 VLM、MoE、视频 DiT）。

**必记**：

- 一个训练步比 LLM 多四个环节：冻结编码、采时间步加噪、EMA、采样验证。
- $$\sigma$$ 的分布：torchtitan 均匀；Megatron-Bridge 的 FLUX 是 logit-normal(0, 1)、每个 micro-batch 以 10% 的概率整批改均匀，Wan 是标准差 1.5、`flow_shift` 2.5、20%；diffusers 由 `--weighting_scheme` 选，默认均匀。
- Megatron-Bridge 的 FLUX 在 8 卡上 TP 2 × DP 4、global batch 16：每个 DP rank 4 个 micro-batch，每卡训练状态 38.8 GiB。
- diffusers 全量微调 FLUX.1-dev：transformer 是 fp32，DDP 每卡 177 GiB 放不下，ZeRO-2 约 61 GiB，ZeRO-3 / FSDP 约 22 GiB。
- Qwen3-VL-8B 一层 `linear_qkv` 是 $$[6144, 4096]$$：8 个 query group × (4 个 q 头 + k + v) × 128；TP 4 每个 rank 1536 行，正好两个完整的组。FSDP 只是存储、前向前收齐，所以 torchtitan 不需要对齐。

**常见误解**：「三个框架的训练目标不一样」——加噪、目标、loss 是同一行，不同的是 $$\sigma$$ 的分布与这行代码归框架还是归用户脚本。另一个：「FSDP 分片也要对齐 q、k、v 的边界」——要对齐的只是 TP 的切口。

### 9. 第九篇：配置推导与排障——从模型与数据到一份配置

**核心问题**：一个 VLM 训练任务的 GPU 利用率在 40% 到 90% 之间来回跳，怎样区分是数据加载跟不上、还是各卡负载不均？上线前该采集哪些信号？

**结论**：配置推导七步：① 模型与分辨率 → ② 单样本账 → ③ 编码器放法 → ④ 数据加载进程数 → ⑤ 分桶与打包 → ⑥ 并行方式 → ⑦ 验证、EMA 与随机种子。并行排在第六，因为显存要按最重的 micro-batch 算，而它由前五步决定。Qwen3-VL-8B 在 8 张 H100 上全量 SFT：像素上限定为 1024²（不定时一张手机照片 11,844 个 token、视觉编码器前向 322 T）；没有冻结模块；worker 2 个；各 rank 随机抽样时步时间多 30%，两个图文样本进同一个 micro-batch 时 78 GiB、超过 72 GiB 的预算，随机 OOM；一图一文配对同时解决两件事；TP 2 × DP 4、mbs 2，每卡约 59 GiB，一步约 1.46 s。Wan2.1-14B 在 32 张 H100 上预训练：编码离线（在线时一个副本编码 8 遍，浪费 23%）；worker 从 16 降到 2，每节点主机内存从 462 GiB 降到 58 GiB；打包容量从 1024 改成 75,600（720p 每段视频 75,600 个 token，比 1024 长时每包恒为一个样本），并按形状分阶段（视频包是图像包的 3.2 倍）；TP 2 × CP 4 × DP 4，优化器状态分薄后改成 11 层重算，快 18%，每卡约 72 GiB，一步约 54 s；打开 `data_parallel_random_init`。排障：一步 = 等数据 + 前向反向 + 等最慢的 rank + 梯度同步 + 优化器；GPU 利用率（有 kernel 在跑的时间比例）掉底先指向主机侧，因为等最慢的 rank 时 NCCL kernel 在自旋、利用率仍是 100%。所有 rank 同时等数据、周期等于 worker 数 → 数据；最慢的 rank 每步不同、计算时间跟着图像数走 → 负载不均；总是同一个 rank、与形状无关 → 慢卡。

**必记**：

- Megatron-Bridge 的 `forward-backward` 被 `all-grads-sync` 开头的屏障拉平，看不出不均；要看 `timing_log_level=2` 的 `forward-compute`、`backward-compute` 的 min 与 max。
- 上线前要采：每 rank 每步的数据等待、前向反向、样本形状（图像数、patch 数、token 数、包里各段长度）、显存峰值与 `num_alloc_retries`；验证、checkpoint、GC、EMA 各自的耗时；独立 $$\sigma$$ 的个数、每包样本数、恢复时数据状态是否加载、冻结编码器输出的 `requires_grad`、覆盖后的最终配置。样本形状一列两个框架都没有。
- 告警：数据等待超过步时间的 5%；`forward-compute` 的 max / min 超过 1.2 且与形状无关；显存峰值超过 90%；数据状态加载失败；恢复后头 10 步 grad norm 超过中断前均值的 3 倍；独立 $$\sigma$$ 个数小于样本数。
- 恢复后 loss 先低一截、几百步后回升、grad norm 正常 → 数据状态没恢复、从头读了；优化器状态没恢复是 loss 上跳加 grad norm 尖峰。
- 源码里的问题多数不报错：VAE 建反向图、各 DP rank 同一个时间步、一包一个时间步、打包容量比样本短、Wan 配方的 `mixed_precision` 把 fp32 梯度归约覆盖成 bf16；会报错的集中在流水线切分（94 层 / PP 16、deepstack 要求第一段至少 3 层）、恢复时改了 DP 大小与打包的约束。

**常见误解**：「`forward-backward` 的 min 与 max 几乎相等，说明各卡均衡」——屏障把等待也算了进去。另一个：「GPU 利用率一直 100%，就不是负载不均」——快的卡在 NCCL 上自旋时利用率照样是 100%，掉的是 Tensor Core 活跃度与 MFU。

## 三、贯穿全系列的几条线

### 1. 一张账，八次记账

[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的三段账（数据、冻结编码、主干）与三本账（FLOP、字节、秒）是全系列的坐标系，之后每一篇把一个机制写成账上的一项：

- [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)给数据段一个供给条件 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$，并把冻结编码挪到存储上记：每样本 4.03 MiB、全集 42 TiB；
- [《变长样本》](/variable-length-samples-bucketing-and-packing.html)把一包的算量写成线性项、各段长度的平方和 $$\sum_i s_i^2$$ 与各图 patch 数三项之和；
- [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)把冻结参数记成 2 字节，再给分片与 offload 一个藏得住的门槛 $$T > \eta \cdot \text{峰值} / \text{带宽}$$；
- [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)把各段的算量换成流水线的节拍：一步由最慢的一段决定，第一段 = 分到的语言模型层 + 这个 micro-batch 的全部图像；
- [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)不加 FLOPs，加字节（EMA 每参数 4 字节，更新 12 到 32 字节）与方差（独立 $$\sigma$$ 的个数、Kish 有效样本数）；
- [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)把一次验证折成训练步数：51 步、每 1000 步多 5%；
- [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)把这张账写成推导顺序，排障时拿实测对账：编码那一刻比账高的显存（VAE 漏关梯度的 15 GiB）、比样本数少的独立 $$\sigma$$，都只有对着账才看得出。

这条线让不同篇的数字能放在一起比：冻结编码的算力在 FLUX 1024² 上只占 4.2%，在 Wan 上占 1.9%；在 256² 上按配方的全量激活重算约占一步时间的 12%——所以「编码要不要预先算好」在 256² 的图像上是时间问题，在视频上是存储与随机性问题。

### 2. 冻结的位置：参数侧与激活侧

冻结一个模块省下的是**参数侧**：梯度 4 字节、fp32 主参数与 Adam 12 字节、wgrad 的那一份计算。省不省得了**激活侧**（前向、dX、为反向保存的激活、TP 通信）要看它在训练模块的前面还是后面。

- [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)给出倍数：冻结在前 1 倍前向、不存激活，冻结在后线性层 2 倍、attention 3 倍；所以 Qwen3-VL 第一阶段只训 1.8% 的参数，算量是 62%。
- [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)给出源码：唯一的开关是 `requires_grad=False`，autograd 的建图、DDP 的梯度 buffer、优化器参数组都在构造时由它推出，所以换阶段要重建；漏关一个参数（torchtitan 的 VAE）不报错，只多花显存。
- [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)看它在流水线上的后果：只训 merger 时视觉编码器没了反向，每张图从 44 ms 降到 14.7 ms，第一段仍是瓶颈。
- [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)的 SFT 案例没有冻结模块，第三步直接跳过；冻结编码器输出的 `requires_grad` 是上线前要对账的一项。

### 3. token 数不等于算量

LLM 训练里「token 数相同就是算量相同」；这一句在多模态训练里不成立，是第三段里最大的变化。

- [《变长样本》](/variable-length-samples-bucketing-and-packing.html)：token 数相同的两包，图像包多出视觉编码器（52 T）与长样本的 attention（13 T），差 1.35 倍；所以装包按 token 数、分包按算量。torchtitan 的 `GlobalBalancer` 就是跨卡按算量搬 micro-batch，用在 VLM 上要自己把视觉 patch 算进去。
- [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)：同一件事落在流水线上，第一段的算量随 micro-batch 里的图像数变，平均变重让空闲停在三成；落在 CP 上，打包后顺序切让最慢的卡是平均的 1.27 倍。
- [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：打包还改了随机量——一包一个时间步，loss 按 token 加权，长样本占大头。
- [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)：显存按最重的 micro-batch 算（两个图文样本同批 78 GiB），排障按样本形状区分负载不均与慢卡；样本形状是两个框架都没有、事后又补不上的信号。

### 4. 现算还是预先算好

[《多模态与生成模型的训练基础设施》](/multimodal-and-generative-model-training-infrastructure.html)把预先算好比作数据库的物化视图：读时省算力，代价是存储与「原表一变就要刷新」。九篇里它出现了五次，每次算的是不同的账：

- [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)：存储账（图像上文本嵌入是 latent 的 128 倍，视频上 latent 占大头）、算力账（只在数据用一次以上时省）、随机性账（裁剪、翻转、VAE 采样被固定）；
- [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)：它是第四种放法，卡上为零，也是唯一省每步时间的放法（0.44 s / 3.78 s）；
- [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：CFG 置空要单独存一份空文本的嵌入，全零张量不等价；
- [《三个框架的对照》](/multimodal-training-frameworks-compared.html)：Megatron-Bridge 的 FLUX 与 Wan 都离线，torchtitan 都现算，diffusers 两种都有；
- [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)：Wan 在线编码时一个副本的 8 张卡各编码一遍，浪费 23%，离线是唯一合理的选择。

[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)补了一个容易漏的代价：预先算好之后，验证时生成图仍然要编码器。

### 5. 多出来的随机量与状态

LLM 训练的一步由 batch 决定，状态是权重、优化器与一个数据位置整数。扩散与多模态训练多出几样随机量和状态，每一样都要决定在哪抽、存不存、恢复时怎样接上：

- 数据位置：[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)里 torchtitan 按 DP rank 存迭代器状态、Energon 存位置加缓冲区里的样本键，两者都不能直接改 DP 大小后恢复（Energon 有离线重分命令）；[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)里数据状态缺失只打日志、从头读，表现是恢复后 loss 先低一截再回升。
- 时间步与噪声：[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)要求同一样本在 TP、CP 上相同、在 DP 上不同；Megatron-Bridge 默认反过来，各 DP rank 相同，[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)的 Wan 32 卡因此只有 8 组独立的 $$(\sigma, \epsilon)$$，打开 `data_parallel_random_init` 才是 32 组。
- CFG 置空的硬币：现算时在数据加载进程里抛，预先算好时仍在加载时抛、替换成那一份空文本嵌入。
- EMA 的步数：恢复时丢了 `optimization_step`，衰减从 0 重新爬升，影子被当前权重覆盖。

### 6. 生成就是推理

扩散模型训练有两样东西要「拿模型来生成」，它们是这类训练特有的周期性开销：

- [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)的 EMA 多一份 fp32 权重，存在的目的就是拿来生成与发布；
- [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)把评测当成一次推理任务来放：一张图 100 次前向，FSDP 下小 batch 生成被 all-gather 卡住，正式指标的算力 99.9% 以上在生成；监控用训练权重，正式指标用 EMA 权重；
- [《三个框架的对照》](/multimodal-training-frameworks-compared.html)显示三个框架在这里分歧最大：torchtitan 的 EMA 与生成验证都有、默认都关，Megatron-Bridge 两样都没有、只算验证 loss，diffusers 的 EMA 在 SDXL 等脚本里；
- [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)把生成放到异步代理评测（Wan 约 0.8 张卡），并把「步时间周期性变长」的排查列为验证、checkpoint、GC 与 EMA 四项。

推理那一半的账——一次生成多少 FLOPs、单请求为什么 compute-bound——在[《多模态与生成模型推理》](/diffusion-model-inference-infrastructure.html)系列；本系列只算它在训练里占多少时间、该放在哪。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：多模态与生成模型训练各概念的关系：输入是像素、模型里有冻结模块、样本形状不齐、扩散多出三样东西
flowchart TB
    SHAPE["<b>形状不齐（03）</b><br/>• token 数不等于算量"]
    FROZEN["<b>有冻结模块（01 / 04）</b><br/>• 只前向，参数 2 字节"]
    PIX["<b>输入是像素（01）</b><br/>• 视频解码后 214 MiB"]
    DIFF["<b>扩散多出三样（06）</b><br/>• 时间步、置空、EMA"]
    DATA["<b>数据段供给（02）</b><br/>• W ≥ B·t_cpu / t_step"]
    POS["<b>冻结在前或在后（04）</b><br/>• 不一定省激活侧"]
    BAL["<b>按算量分包（03）</b>"]
    CP["<b>视频切序列（05）</b>"]
    PRE["<b>预先算好（02 / 04）</b><br/>• 换存储与随机性"]
    PP["<b>VLM 第一段变重（05）</b>"]
    NULL["<b>空文本嵌入（02 / 06）</b>"]
    EVAL["<b>生成即推理（07）</b>"]
    SIGMA["<b>独立 σ 的个数（06）</b><br/>• 打包与 DP 种子都会减少它"]
    SHAPE --> BAL
    SHAPE --> CP
    SHAPE --> PP
    FROZEN --> POS --> PP
    PIX --> DATA --> PRE --> NULL
    DIFF -.-> NULL
    DIFF --> EVAL
    DIFF --> SIGMA

    classDef root fill:#eef6ff,stroke:#5b8fd6,color:#222
    class PIX,SHAPE,FROZEN,DIFF root
```

| 概念 | 出现的篇 | 关系 |
|---|---|---|
| 三段账与 $$(k_\text{lin}, k_\text{attn})$$ | 一至九 | 一建账<br/>二至七各记一项<br/>九写成推导顺序、拿实测对账 |
| 冻结的位置 | 一、四、五、九 | 一给倍数<br/>四给源码开关与四种组合<br/>五看第一段<br/>九对账 `requires_grad` |
| token 数与算量 | 三、五、六、九 | 三给一包的算量与 1.35 倍<br/>五给第一段与 CP 的不均<br/>六给一包一个时间步<br/>九按最重的 micro-batch 算显存 |
| 预先算好 | 二、四、六、八、九 | 二算存储、算力与随机性<br/>四是第四种放法<br/>六存空文本嵌入<br/>八看谁离线<br/>九 Wan 离线 |
| 上下文并行 | 三、五、八、九 | 三补齐到 $$2 \cdot \text{CP}$$<br/>五按文档切、藏得住的条件<br/>八只有 Megatron-Bridge 与 torchtitan 有<br/>九 Wan TP 2 × CP 4 |
| 独立的时间步 | 三、六、九 | 三一包一个<br/>六 DP 种子与 Kish 有效样本数<br/>九打开 `data_parallel_random_init` |
| 数据状态 | 二、九 | 二两种状态、改 DP 大小要离线重分<br/>九恢复后 loss 跳变 |
| EMA | 六、七、八、九 | 六算字节与放法<br/>七用 EMA 权重做正式指标<br/>八torchtitan（默认关）与 diffusers 有<br/>九周期性耗时 |
| 采样验证 | 七、八、九 | 七算 51 步与 FID 的卡数<br/>八三个框架各做到哪<br/>九异步代理评测 |

Table: 贯穿全系列的概念及其关系

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| 图像样本与 LLM 样本算量同级，所以训练系统也一样 | 差别在算量之外 | 数据要解码，冻结编码器要前向、占显存，样本形状不齐，模型异构 | [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html) |
| 扩散训练每个样本要走几十步 | 加噪后的 $$x_t$$ 在任意时间步都能直接算出 | 每个样本随机一个时间步、一次前向一次反向；FLUX 是推理的 1/9、Wan 1/33 | [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html) |
| 冻结了绝大多数参数，算力就省了绝大多数 | 冻结在后的模块梯度仍要穿过 | 只训 1.8% 参数，算量 62%；冻结在后省参数侧、不省激活侧 | [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)、[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html) |
| 预先算好 latent 与文本嵌入总能省算力 | 每个样本无论何时算都只编码一次 | 只在数据用一次以上时省；0.7 轮时多花约 12 GPU·h；稳定省的是显存与每步编码时间 | [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) |
| 预先算好的存储主要是 latent | 256² 时 T5 嵌入 4 MiB、latent 32 KiB | 图像上几乎全是文本嵌入（128 倍）；视频上 latent 占大头 | [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) |
| CFG 置空用全零张量就等于空文本 | 空文本的 T5 嵌入不是零 | 存一份对 `""` 的嵌入、加载时按概率替换，与现算逐位相同 | [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)、[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html) |
| token 数相同的两包算量相同 | 视觉 patch 与各段长度的平方和不同 | VLM 图像包是文本包的 1.35 倍，视频 1.8 倍；按算量分包 | [《变长样本》](/variable-length-samples-bucketing-and-packing.html) |
| 分片或 offload 冻结编码器一定拖慢每步 | 每卡每步 token 数过门槛时搬运藏得住 | T5 分片后时间不变；只有预先算好省时间 | [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html) |
| 漏关 `requires_grad` 会报错 | autograd 只是照常建图 | torchtitan 的 VAE 编码时每卡多存约 15 GiB 激活，只有对账才看得出 | [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)、[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html) |
| 加大 micro-batch 数能摊掉 VLM 带图的气泡 | 那是第一段平均变重，不是填充与排空 | $$m$$ = 32 时带图仍 29.7%；减轻第一段或让视觉编码器离开流水线 | [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html) |
| 视频样本太长就加流水线段 | 流水线切层，每段仍处理整条序列，且一步样本少 | PP 4 一个样本空闲 75%；CP 4 没有气泡，算是搬的 14 倍 | [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html) |
| 视频 CP 要像 LLM 那样头尾配对 | 双向 attention 顺序切天然均衡 | 不需要因果负载均衡；打包后要按文档切 | [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html) |
| 全局 batch 有多大就有多少独立时间步 | 默认各 DP rank 种子相同，打包一包一个 | 按独立 $$\sigma$$ 个数与 Kish 有效样本数定 batch | [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html) |
| EMA 可以只在保存 checkpoint 时算 | EMA 是整条轨迹的加权和 | 放卡上与 FSDP 同样分片（每卡 5.54 GiB、约 5 ms），或每 $$k$$ 步更新一次 | [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html) |
| 扩散模型看验证 loss 就知道生成好不好 | 单步预测测不到采样路径、CFG、VAE 解码 | 要真的生成；一张图 100 次前向，一次验证约 51 步训练 | [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html) |
| 三个框架都有 EMA 与生成验证 | Megatron-Bridge 两样都没有，torchtitan 默认都关 | Megatron-Bridge 只算验证 loss；torchtitan 要自己写进配方，验证用的仍是训练权重；diffusers 的 FLUX 脚本没有 EMA | [《三个框架的对照》](/multimodal-training-frameworks-compared.html) |
| `forward-backward` 各卡一样，说明负载均衡 | 屏障把等待算进了它 | 看 `forward-compute` / `backward-compute` 的 min 与 max | [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html) |
| 恢复后 loss 变低说明训练更好了 | 数据状态没恢复，从头读了见过的样本 | 查 `energon/` 状态目录与恢复后第一批样本的键 | [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. FLUX.1-dev 1024²：VAE 压 8 倍、2×2 打 patch，文本 512 个 token；DiT 57 层、$$d = 3072$$、$$P_\text{tok} = 6.45$$B。$$N$$ 是多少？一次前向的线性项、attention 项与训练算量各多少？T5、VAE、CLIP 编码合计 9.7 T，占总量几成？换成 torchtitan 默认的 256²（配方开全量激活重算），编码为什么升到一步时间的 12%？

   <details markdown="1"><summary>答案</summary>

   $$N = 64 \times 64 + 512 = 4608$$。线性 $$2 \times 6.45\text{B} \times 4608 = 59.5$$ T，attention $$4 \times 57 \times 4608^2 \times 3072 = 14.9$$ T，前向 74.4 T，训练 3 倍 223 T。编码 $$9.7 / (223 + 9.7) = 4.2\%$$。256² 时 $$N = 768$$，主干训练只剩 31.0 T，全量重算再加一次前向是 41.3 T（104 ms）；T5 仍是 512 个 token、4.84 T（12 ms），VAE 编码约 1.4 ms，编码约占一个样本 118 ms 的 12%：主干的算量跟着图像 token 数降，文本编码只看文本长度。

   </details>

2. 判断：「Wan2.1-14B 720p 81 帧一个样本的训练算量（19.6 P）约是 FLUX 1024²（223 T）的 88 倍，主要因为 token 数涨了 16 倍、线性项跟着涨。」

   <details markdown="1"><summary>答案</summary>

   错。75,600 / 4,608 ≈ 16 倍的 token 让线性项只涨约 30 倍；attention 项随 $$N^2$$ 涨了约 315 倍（14.9 T → 4.68 P），占前向 6.52 P 的 72%。所以视频是 attention 负载，激活也随 token 数线性涨到不重算 415 GiB，一个样本放不进一张卡。

   </details>

3. Qwen3-VL-8B 一条 4096 token、三张 1024² 图的样本：ViT 前向 16.4 T，4 个 merger 前向 0.99 T，语言模型前向 67 T（线性层 62.0、attention 4.95）。第一阶段只训 merger 的训练算量是多少？是全量的几成？为什么不是「冻结在后只省 wgrad，所以约为全量的三分之二」那么简单？

   <details markdown="1"><summary>答案</summary>

   ViT 冻结在前，1 倍 16.4；merger 训练，3 倍 3.0；语言模型冻结在后，线性层 2 倍 124.0、attention 3 倍 14.8，合计约 158 T。全量 $$3 \times (17.4 + 67.0) = 253$$ T，第一阶段是 62%。语言模型那部分确实是约三分之二（138.8 / 201），但 ViT 冻结在前只剩 1 倍（省三分之二），两部分合起来是 62%；attention 的反向全是 dX，一点不省。

   </details>

4. torchtitan 默认 256² 训 FLUX，把 latent、T5 嵌入与 CLIP 池化向量预先算好。每样本存多少，是原始的 JPEG 加 caption（约 105 KiB）的几倍？换成 1024² 呢？Wan 720p 81 帧预先算好每样本多少？判断：「`flux_dev` 配方训 0.7 轮，预先算好能省下编码的算力。」

   <details markdown="1"><summary>答案</summary>

   256²：T5 $$512 \times 4096 \times 2$$ 字节 = 4 MiB，latent $$16 \times 32 \times 32 \times 2$$ = 32 KiB，CLIP 1.5 KiB，约 4.03 MiB，是原始的 39 倍，文本嵌入是 latent 的 128 倍。1024²：latent 512 KiB，约 4.50 MiB，文本嵌入是 latent 的 8 倍。Wan：latent 9.23 MiB 加 umT5 嵌入 1.77 MiB，约 11 MiB，比解码后的 213.6 MiB 小 19 倍。判断错：不到一轮时每个样本无论现算还是预先算都只编码一次，预先算全集还多编码了没用上的 0.3 轮，约多 12 GPU·h；省下的是 T5 的约 9 GiB 显存与每步约 0.44 s。

   </details>

5. Megatron-Bridge 的 Wan 配方每 rank 16 个数据加载进程；TP 2 × CP 4 的一个副本里 8 个 rank 各读一遍。每个 worker 的 shuffle 与打包缓冲约 3.6 GiB，一个 8 卡节点的主机内存要多少？每 rank 每个 micro-batch 读 1 个样本、$$t_\text{step}$$ 8.24 s、每样本 CPU 时间按 0.1 s 算，需要几个 worker？

   <details markdown="1"><summary>答案</summary>

   $$16 \times 8 \times 3.6 \approx 462$$ GiB。$$W \ge B \cdot t_\text{cpu} / t_\text{step} = 1 \times 0.1 / 8.24 \approx 0.01$$，一个就够；降到 2 个是 $$2 \times 8 \times 3.6 \approx 58$$ GiB，读速率仍是需求的上百倍，省下约 400 GiB。数据已经离线编码，worker 只读 11 MiB、打 patch、补齐文本，16 个不是为速率开的。

   </details>

6. 一条 4096-token 序列装一个三张 1024² 图的样本，另一条装 8 个 512-token 的纯文本对话。视觉编码器各处理多少个 patch，训练算量各多少？按[《变长样本》](/variable-length-samples-bucketing-and-packing.html)的计算两包合计各多少？8 卡每卡 4 包、两类各半时，最坏的按 token 数分配比按算量分配慢多少？

   <details markdown="1"><summary>答案</summary>

   三图样本 $$3 \times 64^2 = 12{,}288$$ 个 patch，ViT 加 merger 前向 17.4 T、训练约 52 T；文本包为零。两包合计 253.0 对 187.8 T，差 1.35 倍（另外 13 T 的差额来自一个长样本与 8 个短样本的因果 attention）。按算量分配每卡 2 个图像包加 2 个文本包，$$2 \times 253.0 + 2 \times 187.8 = 882$$ T；最坏一张卡分到 4 个图像包 1012 T，多 15%，所有卡在梯度 all-reduce 处等它。

   </details>

7. torchtitan `flux_dev`（8 卡 FSDP、每卡 32 个 256² 样本、T5 512 token）。T5-XXL（4.76B）每卡一份、FSDP 分片各占每卡多少显存？分片后能不能藏在计算后面？换成 1024²、每卡 4 个样本，整份 CPU offload 还藏得住吗？（NVLink 单向有效 300 GB/s、PCIe 50 GB/s、MFU 0.4）

   <details markdown="1"><summary>答案</summary>

   每卡一份 $$4.76\text{B} \times 2$$ 字节 = 8.87 GiB；分片 8.87 / 8 = 1.11 GiB，加不重新分片的根 embedding 0.25 GiB，常驻 1.35 GiB。门槛 $$T^* = 0.4 \times 989 / 300 \approx 1{,}319$$；$$T = 32 \times 512 = 16{,}384$$，是门槛的 12 倍，藏得住（每块搬 1.1 ms、算 16 ms）。1024² 每卡 4 个样本时 $$T = 2{,}048$$，仍过 NVLink 门槛，但低于 PCIe 门槛 7,912：整份 offload 每块搬 7.7 ms、算 2.0 ms，每步多约 0.14 s；分片加 offload 每块只搬 1/8，仍藏得住。

   </details>

8. Qwen3-VL-8B 4 段流水线、按 10 / 10 / 10 / 6 切、全量训练。第一段每个 micro-batch 130 ms 加每张图 44 ms，第二到第四段 130、130、117 ms。平均每个 micro-batch 1.5 张图时，稳态空闲约多少？判断：「把 micro-batch 数从 8 加到 32，就能像纯文本那样把空闲压到 10% 左右。」

   <details markdown="1"><summary>答案</summary>

   第一段平均 $$130 + 1.5 \times 44 = 196$$ ms，流水线按它的节拍走，空闲约 $$1 - \frac{196 + 130 + 130 + 117}{4 \times 196} = 27\%$$。判断错：纯文本的空闲是填充与排空 $$\frac{p-1}{m+p-1}$$，随 $$m$$ 从 27.8% 降到 10.4%；带图的空闲来自第一段平均变重，与 $$m$$ 无关，$$m = 32$$ 时仍是 29.7%。修法是少给第一段几层（6 / 11 / 11 / 8 时一步 6.53 → 5.27 s）或让视觉编码器离开流水线。

   </details>

9. 给 FLUX 的 11.9B DiT 加 EMA，8 卡 FSDP。影子多大？与 FSDP 同样分片时每卡多少？`_foreach_lerp_` 每参数读写 12 字节、diffusers 的 foreach 写法 24 字节，按 HBM 3.35 TB/s 每步各多少？每卡完整副本为什么不行？

   <details markdown="1"><summary>答案</summary>

   $$11.9\text{B} \times 4$$ 字节 = 47.6 GB = 44.3 GiB；分片每卡 5.54 GiB。每卡 1.49B 参数：$$1.49\text{B} \times 12 / 3.35\ \text{TB/s} \approx 5.3$$ ms，24 字节约 10.7 ms，不到一步 3.78 s 的 0.4%。完整副本每卡 44.3 GiB，加上默认配置约 36.4 GiB 的峰值，超过 H100 的 79.6 GiB。

   </details>

10. 给 torchtitan 的 `flux_dev` 配方加上验证：每卡 384 个样本算验证 loss 约 15 s，前 50 个样本各生成一张图、每张 3.53 s；一步训练 3.78 s。一次验证相当于多少步训练？再要每 1000 步异步算一次 256² 的 FID-10K（批量生成每张 2.64 s），评测要几张 H100？

    <details markdown="1"><summary>答案</summary>

    $$15 + 50 \times 3.53 \approx 192$$ s，$$192 / 3.78 \approx 51$$ 步，每 1000 步多 5%，九成多在生成。FID-10K 共 $$10{,}000 \times 2.64 = 26{,}400$$ GPU·秒，1000 步的墙钟是 3,780 s，$$26{,}400 / 3{,}780 \approx 7$$ 张；每 5000 步一次约 1.4 张。在 8 张训练卡上同步做则要停约 55 分钟，约 870 步。

    </details>

### B. 跨篇综合（5 题）

1. 把 torchtitan `flux_dev`（256²、8 卡）改成读预先算好的 latent 与文本嵌入。存储、显存、每步时间、算力、数据增强、CFG 置空、验证、断点续训各怎样变？标出各来自哪篇。

   <details markdown="1"><summary>答案</summary>

   [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)：每样本 105 KiB → 4.03 MiB，cc12m 1.07 → 42 TiB，读带宽涨约 45 倍；0.7 轮时算力不省反多约 12 GPU·h；随机裁剪、翻转、VAE 采样被固定，要么存分布、要么每样本存几份 latent。[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)：T5、CLIP、VAE 离开训练卡（T5 每卡一份时 8.87 GiB，分片时 1.35 GiB），省掉编码的 0.44 s（一步 3.78 s 的 12%）；但验证生成图时 prompt 仍要编码器。[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：CFG 置空存一份空文本嵌入（约 4 MiB），数据加载进程里每个编码器以 0.447 的概率替换，与现算逐位相同；不能用全零张量。断点续训（《数据管线》）：数据状态仍按 DP rank 存，读的从 JPEG 换成嵌入分片。[《三个框架的对照》](/multimodal-training-frameworks-compared.html)：这就是 Megatron-Bridge 的 FLUX 与 Wan 的做法。

   </details>

2. 一个 Qwen3-VL-8B 的全量 SFT（8 张 H100，一半纯文本、一半三图样本），步时间忽快忽慢、偶尔 OOM。从诊断到修好，用各篇的什么？

   <details markdown="1"><summary>答案</summary>

   [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)：三图样本训练 253 T，纯文本 512 token 只是零头。[《变长样本》](/variable-length-samples-bucketing-and-packing.html)：token 数不等于算量，同样 4096 token 图像包是文本包的 1.35 倍。[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)：看 `forward-compute` 的 min 与 max 和各 rank 的样本形状，最慢的 rank 每步不同、跟着图像数走 → 负载不均（随机抽样时步时间多 30%）；OOM 随机出现是因为两个图文样本进同一个 micro-batch 时 78 GiB、超过 72 GiB 的预算。修法：一图一文配对，最重的 micro-batch 59 GiB，TP 2 × DP 4、mbs 2，一步约 1.46 s；像素上限定为 1024²，否则一张手机照片 11,844 个 token。[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)：不用流水线并行，否则视觉编码器所在的第一段平均变重、空闲停在三成。

   </details>

3. Wan2.1-14B 从配方的 8 卡（TP 2 × CP 4、[GBS](# "tip: global batch size，全局 batch 大小。") 1）扩到 32 卡预训练，720p 81 帧为主。逐项说要改什么、为什么，出处是哪篇。

   <details markdown="1"><summary>答案</summary>

   [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)与[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)：编码保持离线（每样本 11 MiB），在线时一个副本 8 张卡各编码一遍，浪费 23%（[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)）。《配置推导与排障》：worker 16 → 2，每节点主机内存 462 → 58 GiB；打包容量从 1024 改成 75,600（8 的倍数，CP 4 按文档切成 $$2 \cdot \text{CP}$$ 块），否则每包恒为一个样本，并按形状分阶段（视频包是图像包的 3.2 倍）。[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)：副本内仍是 TP 2 × CP 4，加 DP 4；不用 PP（一步样本少，空闲 27% 到 75%）。[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：一包一个时间步、各 DP rank 种子相同，GBS 32 只有 8 组独立的 $$(\sigma, \epsilon)$$，打开 `data_parallel_random_init` 后 32 组。《配置推导与排障》：DP 4 分薄了优化器状态，全量重算改成 11 层重算，快 18%，每卡约 72 GiB，一步约 54 s。[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)：训练中只算验证 loss，生成放异步代理评测（约 0.8 张卡）。

   </details>

4. 给一个 torchtitan 的 FLUX 训练加上 EMA 与正式的 FID 评测。显存、每步时间、checkpoint、恢复、评测各要考虑什么？三个框架里谁现成有？

   <details markdown="1"><summary>答案</summary>

   [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：用 FSDP 分片后的参数构造 `EMAModel`，影子同样分片，每卡 5.54 GiB、每步约 5 ms；从完整模型构造则每卡 44.3 GiB，放不下；checkpoint 133 → 177 GiB，恢复要带 `optimization_step`；不能只在保存时算。[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)：监控用训练权重的代理指标，正式 FID 用 EMA 权重，异步从 checkpoint 加载 EMA，免掉 `store` / `restore` 的 96 GB PCIe 搬运；FID-10K 每 1000 步要 7 张 H100，或每 5000 步 1.4 张。[《三个框架的对照》](/multimodal-training-frameworks-compared.html)：torchtitan 有 `optim.ema` 与生成验证（默认都关，验证不会换上 EMA 权重）；diffusers 有 `EMAModel`（FLUX 脚本里没有）；Megatron-Bridge 两样都没有，只算验证 loss。[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)：验证、checkpoint、EMA 的耗时都要单独计时，否则表现为步时间周期性变长。

   </details>

5. 「冻结一个模块能省多少」在[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)、[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)、[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)里各给出什么答案？把它们合成 Qwen3-VL-8B 第一阶段的一份完整的账。

   <details markdown="1"><summary>答案</summary>

   《负载画像》给算量：冻结在前 1 倍、冻结在后线性层 2 倍 attention 3 倍，合计 158 T，是全量 253 T 的 62%，MFU 0.4 时每样本 0.40 s（全量 0.64 s）。《冻结模块放在哪》给显存与源码：参数与优化器状态 147 → 18.7 GiB；ViT 在前不建图、不存激活，语言模型在后要建图、存激活、做 TP 的 dX all-reduce；`freeze()` 在冻结视觉不冻结投影时把 merger 与 3 个 deepstack merger（1.6 亿参数）设回可训练，要在包 DDP 之前调。《异构模型怎样切》给流水线：视觉编码器没了反向，每张图从 44 ms 降到 14.7 ms，$$m = 32$$ 时图像让一步多 21%（全量 44%），第一段仍是瓶颈。合起来：省下的主要是显存与参数侧的计算，激活侧、通信与流水线结构都还在。

   </details>

### C. 面试题（7 题）

1. 你的团队能把 LLM 训练跑到 40% MFU。现在接手一个 VLM 和一个文生视频模型的训练，哪些经验还成立、哪些要换？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 原样成立：并行策略、混合精度、FSDP、激活重算、分布式 checkpoint、容错；单样本算量也同级（FLUX 1024² 223 T 对 LLM 201 T），视频高两个量级（19.6 P）；(2) 多了数据段：每个样本要解码缩放，一段 720p 视频解码后 214 MiB，worker 数按 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$ 与主机内存算，或者离线编码；(3) 多了冻结编码段：只前向、每参数 2 字节，四种放法，冻结在后不省激活侧；(4) token 数不等于算量：分桶、打包、按算量分包；(5) 模型异构：VLM 的视觉编码器让流水线第一段变重，视频一个样本放不进一张卡要 CP；(6) 扩散多出时间步、CFG 置空、EMA 与生成验证，不改 FLOPs，改方差、数据管线与字节；(7) 排障要按 rank 与样本形状看。
   **追问方向**：VLM 第一阶段只训 merger 为什么还有 62% 的算量；为什么 GPU 利用率 100% 也可能在等；预先算好什么时候不省算力。
   **好答案与一般答案的区别**：一般答案说「数据更重、模型更大」；好答案先给出三段账与同量级的算量，再逐项说出每段多了什么、各自的数字与对应的系统改动。

   </details>

2. Qwen3-VL 第一阶段冻结视觉编码器和语言模型、只训 merger。算量、显存、通信、流水线上各省了多少？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 可训练参数 1.6 亿、1.8%；(2) 算量 158 T，是全量 253 T 的 62%：ViT 冻结在前只剩 1 倍前向、不建图，语言模型冻结在后线性层 2 倍、attention 3 倍；(3) 显存：参数与优化器状态 147 → 18.7 GiB，但语言模型的激活照存；(4) 通信：TP 的 dX all-reduce 照做，梯度同步只剩 merger；(5) 流水线：视觉编码器每张图 44 → 14.7 ms，第一段仍是瓶颈，图像让一步多 21%；(6) 源码：`requires_grad=False` 在构造时决定梯度 buffer 与优化器参数组，换阶段要重建。
   **追问方向**：反过来冻结语言模型只训 ViT 与 merger 是多少（191 T，约 76%）；deepstack 为什么让第一段至少 3 层；冻结 ViT 训其余是多少（220 T）。
   **好答案与一般答案的区别**：一般答案说「只训 1.8% 的参数，很省」；好答案区分参数侧与激活侧，说出冻结在前与在后的倍数，并给出 62% 这个数是怎样合成的。

   </details>

3. 一个 VLM 训练任务的 GPU 利用率在 40% 到 90% 之间来回跳。你怎么定位？上线前该采哪些信号？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先分清利用率：`nvidia-smi` / DCGM 的 GPU 利用率是有 kernel 在跑的时间比例，等数据时真的掉、各 rank 同时掉；等最慢的 rank 时 NCCL kernel 在自旋、仍是 100%；所以来回跳先指向主机侧（数据、CPU、GC）；(2) 数据：每步数据等待（`batch-generator`、`data_loading`）各 rank 同时变大、周期等于 worker 数 → 加 worker 并算内存；(3) 负载不均：`forward-compute` / `backward-compute` 的 min 与 max（不是被屏障拉平的 `forward-backward`），最慢的 rank 每步不同、跟着图像数走 → 一图一文配对或按算量分包（随机分配时步时间多 30%）；(4) 慢卡：总是同一个 rank、与形状无关；(5) 信号：每 rank 每步的数据等待、前向反向、样本形状、显存峰值，周期性活的耗时，独立 $$\sigma$$ 个数、每包样本数、恢复时的数据状态、冻结输出的 `requires_grad` 与最终配置；(6) 告警：数据等待超过 5%、max / min 超过 1.2 且与形状无关、显存超过 90%。
   **追问方向**：为什么样本形状这一列必须事先采；恢复后 loss 先低后升是什么；流水线第一段总是最慢说明什么。
   **好答案与一般答案的区别**：一般答案说「看 profiler」；好答案先指出 GPU 利用率在等通信时不掉，再用按 rank 的两个信号与样本形状把数据、负载不均、慢卡三者分开。

   </details>

4. 文生图训练要不要把 VAE latent 和文本嵌入预先算好？给出判据。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 总是省的：训练卡上编码器的显存（T5-XXL 约 9 GiB）与每步的编码时间（256² 时 0.44 s / 3.78 s）；(2) 算力只在数据被用一次以上时省，0.7 轮时反而多花约 12 GPU·h；(3) 存储：图像上大头是文本嵌入（256² 时 4 MiB，是 latent 的 128 倍，cc12m 全集 42 TiB、读带宽涨 45 倍），视频上 latent 占大头、比解码像素小 19 倍；(4) 随机性：裁剪、翻转、VAE 采样被固定，可以存分布、每样本存几份 latent 或在 latent 上近似增强；时间步与噪声不受影响；(5) CFG 置空存一份空文本嵌入、加载时替换，不能用全零；(6) 换 VAE、换文本编码器或改裁剪，缓存全部作废；验证生成时仍要编码器。
   **追问方向**：分片或 offload 编码器能不能代替预先算好（藏得住的门槛）；视频为什么几乎总是离线（Wan 在线时一个副本编码 8 遍）；训练与推理编码精度不一致的后果。
   **好答案与一般答案的区别**：一般答案说「省算力」；好答案分开显存、时间、算力、存储、随机性五本账，说出算力只在多轮时才省、图像上存储被文本嵌入主导。

   </details>

5. 训练一个视频 DiT，一条样本 75,600 个 token。并行怎么定？和 LLM 的长上下文训练有什么相同、什么不同？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 一个样本放不进一张卡：激活不重算 415 GiB、全量重算 39 GiB，加训练状态；(2) 切序列不切层：PP 切的是层、每段仍处理整条序列，一步样本少，PP 4 空闲 27% 到 75%；CP 4 没有气泡，每步算 3.66 TFLOPs、搬 194 MB，算是搬的 14 倍；(3) Wan 14B 配方 TP 2 放权重、CP 4 放序列（每卡 51.5 GiB；换成 TP 2 × 数据并行 4 是 66.2 GiB，激活没有切开，一步 1 个样本也分不到 4 组）；(4) 双向 attention 顺序切就均衡，不要头尾配对；打包后按文档切，每个样本补齐到 $$2 \cdot \text{CP}$$；文本 token 也被切开，cross-attention 多走一遍环；(5) 与 LLM 128K 相同的是机制与量级（前向约 7 P、attention 72%）；不同在掩码、K/V 宽度（MHA 多搬 4 倍字节）、视频从第一步就要 CP；(6) 图像 DiT 不需要：256² 一个样本 768 个 token，CP 2 时搬比算慢 3 倍，FSDP 就够。
   **追问方向**：CP 通信藏得住的条件；打包后一包一个时间步对 loss 方差的影响；为什么扩到 32 卡要打开 `data_parallel_random_init`。
   **好答案与一般答案的区别**：一般答案说「序列长所以用序列并行」；好答案用气泡与通信两个数说明 CP 胜过 PP，并说清双向与因果在负载均衡上的差别。

   </details>

6. 给一个 12B 的 DiT 训练设计 EMA 与训练中评测。放在哪、多久一次、花多少？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) EMA 影子 fp32 44.3 GiB，与 FSDP 同样分片每卡 5.54 GiB、每步 5–11 ms，放卡上；放 CPU 时完整副本每步 PCIe 往返约 1.9 s；可每 $$k$$ 步更新一次、衰减取 $$d^k$$；只在保存时算做不到；(2) checkpoint 多三分之一（133 → 177 GiB），恢复带 `optimization_step`；(3) 默认衰减调度下有效窗口 $$(10 + s)/9$$ 步，前几万步 0.9999 的上限不起作用；(4) 评测是推理：一张图 100 次前向，同步验证每 1000 步多 5%（只生成 50 张时），每个样本都生成则多 36%；(5) 正式指标异步做，FID-10K 7.3 GPU·h，每 1000 步 7 张 H100、每 5000 步 1.4 张；训练卡上只算代理指标（固定时间步的验证 loss、固定 seed 的小图集）；(6) 监控用训练权重，正式指标与发布用 EMA 权重，异步评测直接从 checkpoint 加载 EMA。
   **追问方向**：FSDP 下小 batch 生成为什么被 all-gather 卡住（69 ms 对 52 ms）；为什么不能用 400 张图算 FID；Megatron-Bridge 训练中为什么不生成。
   **好答案与一般答案的区别**：一般答案说「开 EMA、定期跑 FID」；好答案给出 EMA 的字节与时间、评测的卡数公式，并把监控与正式指标分开放。

   </details>

7. Megatron-Bridge、torchtitan、diffusers 该怎么选？它们的取向来自什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 训练目标同一行公式，分歧在编码放哪、并行几维、一步的代码归谁；(2) torchtitan：训练步通用，FLUX 只实现 `preprocess_inputs`，编码每步在训练卡上现算（T5 FSDP 分片），FSDP / HSDP / CP，采样验证与 EMA 都有（默认关），适合 FSDP 放得下的文生图预训练与读懂机制（12B DiT FSDP 8 每卡约 22 GiB）；(3) Megatron-Bridge：配方 → `ConfigContainer`、provider、step 函数，反向归 Megatron-Core，扩散模型编码离线、Energon 打包、冻结开关，TP / SP / PP / CP / EP 全组合，适合大规模 VLM、MoE（235B 256 卡）、视频 DiT（Wan 14B TP 2 × CP 4），代价是上手成本、无 EMA、FLUX 默认不置空；(4) diffusers：一个脚本加 accelerate，冻结编码器的省显存开关最全，有 EMA（SDXL 等脚本）与主进程采样验证，只有数据并行一维，全量微调 12B 要 ZeRO-2 以上（DDP 177 GiB）；(5) 判据：一个模型能不能整个放进一张卡做前向反向；(6) 权重进出：Megatron 按 query group 交错 q、k、v，导出只含 DiT。
   **追问方向**：Megatron 为什么要交错 q、k、v 而 FSDP 不需要；Wan 为什么另外两个框架做不了；在 Megatron-Bridge 里训 FLUX 时反向是谁调的。
   **好答案与一般答案的区别**：一般答案比功能表；好答案说出三种出发点（通用训练器、Megatron-Core 的多维切分、用户脚本）怎样决定结构与代价，并给出按规模选的判据。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出九篇各讲什么<br/>知道三段账、冻结在前与在后、分桶与打包、`cu_seqlens`、CP、EMA、FID 这些名词<br/>知道「扩散训练每个样本只走一次去噪网络」 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一个模型 × 分辨率 × 帧数 × 图像数 × GPU，能算出三段的 FLOPs、显存与时间，判断瓶颈在哪一段<br/>能按[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)的七步推出一份配置 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释每个反直觉结论为什么成立（只训 1.8% 参数却有 62% 算量、预先算好不一定省算力、加 micro-batch 摊不掉 VLM 的气泡、全局 batch 不等于独立时间步数、GPU 利用率 100% 也在等）<br/>能在三个框架里定位每个机制 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的「必记」，再回该篇正文。

## 六、下一步

九篇算的是 VLM 与扩散 / flow 模型**训练**里和 LLM 训练不同的那一层：数据段、冻结编码段、形状不齐与异构的切分、扩散多出的三样东西与生成评测。以下方向与它紧邻，但不在范围内：

- **LLM 训练的通用机制**：并行策略、优化器状态、激活重算、分布式 checkpoint、容错与可观测。它们在[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)；本系列每处对照只复述最小集，[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)在它的配置顺序与监控指标之上加了多模态的几步。
- **VLM 与扩散模型的结构、数学与训练配方**：视觉编码器与 connector、对齐训练的阶段、DDPM 与 flow matching、DiT 与文生图配方。它们在算法地图的[《多模态》](/multimodal-from-vision-encoders-to-diffusion.html)系列，例如[《VLM 的训练：数据、阶段与评测》](/vlm-training-recipe-data-stages-and-evaluation.html)与[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)；本系列只用「冻结哪个模块、一个样本多少 token、训练取一个时间步」这些结论。
- **推理与 serving**：一次生成的三段账、单请求 compute-bound、跨步缓存、序列并行推理、扩散服务的调度。它们在[《多模态与生成模型推理》](/diffusion-model-inference-infrastructure.html)系列；本系列的[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)只算生成在训练里占多少时间、该放在哪。
- **数据工程本身**：抓取、去重、过滤、caption 重写、数据配比。文本的部分在[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)；图像与视频数据的清洗与标注本站没有单独的系列，本系列从「样本已经在 WebDataset 分片里」开始。
- **存储系统**：对象存储、并行文件系统、checkpoint 的写入带宽。它们在[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)；本系列只算预先算好的缓存有多大、每步要读多少字节。
- **kernel 与通信的实现**：变长 FlashAttention、环形 attention、all-gather 与 all-to-all 的算法。它们分别在[《GPU Kernel 工程》](/gpu-kernel-engineering.html)与[《通信与互联》](/communication-and-interconnect-for-ai-infra.html)；本系列只用它们的接口、带宽与藏得住的条件。
- **扩散模型的后训练与 RL**：Diffusion-DPO、奖励微调、Flow-GRPO 一类的系统，rollout 是生成、训练是本系列的这一套。rollout 与训练怎样共享一组 GPU 在[《RL 后训练基础设施》](/rl-post-training-infrastructure.html)。
- 本系列在整张地图上的位置（计算栈的「引擎」，与[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)同层，是训练主线的另一半）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《多模态与生成模型的训练基础设施：从一个 batch 到一次训练》](/multimodal-and-generative-model-training-infrastructure.html)。

[^q0]: 九个：一个样本要多少 FLOPs、多少字节，时间花在数据、编码还是主干（三段账、$$(k_\text{lin}, k_\text{attn})$$、与 LLM 的对照）；解码放哪，latent 与文本嵌入要不要预先算好（$$W \ge B \cdot t_\text{cpu} / t_\text{step}$$、存储账、算力只在多轮时省、随机性与空文本嵌入、数据状态）；样本形状不齐怎样组 batch、怎样均衡（裁剪、分桶、打包、`cu_seqlens`、按算量分包）；冻结的编码器怎样放最省（四种放法、藏得住的门槛、冻结在前与在后）；编码器与主干算量不均、视频太长怎样切（第一段变重修均值、MoE 的 EP、视频切序列）；时间步、CFG 置空、EMA 各花多少（独立 $$\sigma$$ 个数、置空的替代物、EMA 的字节）；训练中怎样评测而不拖慢训练（一次验证折几步、FID 的卡数、三种放法）；三个框架各把这些放在哪、该选哪个；配置怎么推、利用率低从哪查（七步、按 rank 与样本形状区分）。详见[第二章](#二逐篇回顾)。
[^q1]: FLUX 1024²：$$N$$ = 4608、前向 74.4 T、训练 223 T、冻结编码算力占 4.2%（256² 按配方全量重算占一步时间 12%）；LLM 4096 token 201 T；Wan 720p 81 帧：75,600 token、attention 72%、训练 19.6 P、MFU 0.4 时主干 49.5 s、含 VAE 编码约 51 s；Qwen3-VL 三张 1024² 图：全量 253 T、第一阶段 158 T（62%）、可训练参数 1.8%；倍数 (3, 3)、(2, 3)、(1, 1)；256² 每样本 105 KiB → 4.03 MiB、文本嵌入是 latent 的 128 倍、0.7 轮时预先算好多花约 12 GPU·h；81 帧 720p 解码 213.6 MiB；token 数相同的两包差 1.35 倍（视频 1.8 倍）；T5 每卡 8.87 GiB、分片常驻 1.35 GiB，门槛 NVLink 约 1,300、PCIe 约 7,900 个 token；预先算好省 0.44 s / 3.78 s；第一段 130 ms + 每张图 44 ms，$$m$$ = 32 时带图空闲 29.7%；Wan PP 4 空闲 75%、CP 4 算是搬的 14 倍；EMA 44.3 GiB、分片每卡 5.54 GiB、约 5 ms；置空 0.447、两路都空 20%；一次验证约 51 步、每 1000 步多 5%；FID-10K 7.3 GPU·h，异步每 1000 步 7 张卡；Qwen3-VL-8B SFT TP 2 × DP 4、59 GiB、1.46 s；Wan 32 卡 TP 2 × CP 4 × DP 4、约 54 s。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章的三段自测：A 组 10 题判断与计算（至少 8 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 7 道面试题（每题说出一半以上要点）；D 组的表给出「读过 / 掌握 / 能教人」三级的表现。详见[第五章](#五通关自测)。
