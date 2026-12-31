---
layout: post
title: 多模态：从视觉编码器到扩散模型（总纲）
subtitle: "Multimodal Models: From Vision Encoders to Diffusion"
tags: [AI, LLM, Multimodal, Diffusion]
catalog: true
updated: 2026-11-11
date: 2026-04-26 22:00:00
---


## 内容简介

《多模态：从视觉编码器到扩散模型》是一组共九篇正文加一篇总结的系列文章，对应[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)的第 L7 层。它面向已经理解《Transformer 原理与实现》与《现代 LLM 结构》、做过后训练（《后训练》系列）的读者，回答两个问题：**图片、视频、语音怎么进入一个语言模型[^q0]**，以及**图像与视频的生成为什么是另一套数学[^q1]**。

"多模态"下面有两条几乎独立的线。**理解线**把其他模态编码成 token 送进 LLM：一个视觉编码器（ViT）把图片变成几百个向量，一个 connector 把它们对齐到 LLM 的输入空间，LLM 像处理文本一样处理它们——这条线是 LLM 的扩展，用的是 L4、L5 的全部方法，新增的是编码器、connector 与对齐训练。**生成线**从噪声出发逐步去噪得到图片：扩散模型有自己的目标函数（去噪 / score matching / flow matching）、自己的结构（U-Net → DiT）、自己的采样过程（几十步迭代）与成本结构（无 KV cache、compute-bound）——这条线与 LLM 共享 Transformer 与 scaling 的经验，但数学是新的。两条线在 2025 年开始交汇：自回归图像生成用 LLM 的方式生成图像 token；统一模型让一个 Transformer 既理解又生成。

| 篇 | 主题 | 线 | 回答的问题 |
|---|---|---|---|
| 一 | VLM 的结构（上）——视觉编码器：CLIP、SigLIP 与自监督 ViT | 理解 | 一张图变成的几百个向量里有什么？对比学习为什么能学出"语义" |
| 二 | VLM 的结构（下）——connector、注入方式与分辨率策略 | 理解 | 图片 token 怎么进入 LLM？三类 connector 与两种注入各自的取舍；分辨率怎么处理 |
| 三 | VLM 的训练：数据、阶段与评测 | 理解 | 先训什么后训什么、每阶段冻结谁<br/>数据从哪来<br/>多模态幻觉从哪来 |
| 四 | 语音（上）——从波形到 token：mel 谱、Whisper 与神经 codec | 理解 → 生成 | 一秒声音在模型眼里是什么？声音怎么变成离散 token（RVQ） |
| 五 | 语音（下）——语音理解、语音生成与全双工 | 理解 → 生成 | 怎么听、怎么说<br/>LLM 直接说为什么伤文本能力<br/>全双工的时延 |
| 六 | 扩散模型（上）——DDPM：加噪、去噪与「预测噪声」 | 生成 | 去噪为什么等于学会生成？变分下界怎么变成一行 MSE；DDIM 为什么能跳步 |
| 七 | 扩散模型（下）——score matching、flow matching 与 CFG | 生成 | 三种视角为什么是同一件事<br/>轨迹为什么弯、怎么拉直<br/>guidance 在做什么 |
| 八 | Latent diffusion、DiT 与文生图配方 | 生成 | 为什么在 latent 空间做<br/>U-Net 到 DiT<br/>SD / FLUX 的配方<br/>采样加速<br/>视频 |
| 九 | 自回归图像生成与统一模型 | 交汇 | 图像怎么 token 化<br/>AR 生成 vs 扩散<br/>理解与生成能不能用一个模型 |

Table: 系列九篇的主题、所属线与回答的问题

每一篇都按"小白能看懂"的标准写：每个机制先给一个能在纸上算的小例子、一张图、再给公式，核心代码贴在文中并附真实输出——CLIP 的对比学习、VLM 的 connector、mel 谱、RVQ、DDPM 的加噪去噪、flow matching、CFG、latent diffusion、VQ 与自回归生成，全部在 CPU 上用几十行代码的 toy 跑通过一遍（配套代码见"实践线"）。

**PDF、Word、Excel、PPT 算哪种模态？** 都不算。它们是容器格式，里面装的是文本、表格和图片，模型看到的是解析之后的内容。接入方式有两种：

1. **先解析成文本，再交给纯文本 LLM**：数字原生的文件用规则抽取（PDF 的文字层、docx 的段落、xlsx 的单元格）或[布局模型](# "tip: 检测页面上的标题、正文、表格、图片区域及阅读顺序的模型，输出结构化的 Markdown / HTML")转成 Markdown 和 HTML 表格；Excel 这类结构化数据也常转成 CSV，或者让模型写代码去读。这条路不经过视觉编码器，也不属于本系列。
2. **把每一页渲染成图片，交给 VLM**：扫描件、手写、公式、图表混排的页面，抽取文本会丢掉信息，就把页面当作一张图，走本系列理解线的视觉编码器与 connector。难点在分辨率：一页 A4 缩到 336 像素宽，每个字只剩 3 像素，所以文档任务（DocVQA、OCRBench）最依赖[《VLM 的结构（下）》](/vlm-architecture-connectors-injection-and-dynamic-resolution.html)讲的动态分辨率；Qwen2.5-VL 这类模型还把"页面 → 结构化文本"作为训练任务之一（[《VLM 的训练》](/vlm-training-recipe-data-stages-and-evaluation.html)的数据配比）。

产品里的"上传 PDF"通常两条路同时走：抽出每页的文字，同时附上这一页的图片（Claude、GPT 的 PDF 输入都是这样处理的）。解析的工程细节（三种解析方式怎么选、表格与阅读顺序的静默失败、分块）属于应用侧的检索问题，见[《AI 应用工程师学习地图》](/ai-application-engineer-learning-roadmap.html)的 L3「检索与知识接入」。

读完这个系列，读者应该能够：读懂一个 VLM 的技术报告（编码器选什么、connector 怎么设计、分辨率策略、训练阶段、数据配比、评测），并判断它的每个选择在成本与效果上的取舍；读懂一个文生图模型的技术报告（噪声调度、预测目标、结构、guidance、采样步数），并理解它与 LLM 在训练与推理上的根本不同；知道两条线在哪里交汇、统一模型当前的三种路线各是什么。


## 缩写

{% include glossary-table.html series="multimodal" %}

## 为什么写这个系列？

### 多模态已经是默认配置

2025 年发布的主要模型几乎都是多模态的：GPT-4o、Gemini 2.5、Claude 的视觉能力、Qwen2.5-VL / Qwen2.5-Omni、Llama 3.2 Vision、Gemma 3、InternVL 3、Kimi-VL。"纯文本 LLM"正在变成一个历史阶段。一个算法工程师如果只懂文本，读不懂当前一半的技术报告。

### 理解线是 Transformer 与后训练的直接延伸，但有自己的坑

VLM 的 LLM 部分与文本模型完全一样，后训练方法（SFT、DPO、RL）也一样。新的东西集中在三处：编码器与 connector 的设计（一张图占多少 token、信息保留多少）、分辨率的处理（固定 vs 动态、tile vs 原生）、训练阶段的安排（先对齐 connector 还是一起训）。这三处决定了 VLM 的成本与上限，且每一处的选择在各家的报告里差别很大——LLaVA 的一个 MLP 与 BLIP-2 的 Q-Former（早期 Qwen-VL 用的是单层 cross-attention resampler，同一类）相差几倍的 token 数；InternVL 的 tile 与 Qwen2-VL 的原生分辨率是两种哲学。系列的前三篇把这些选择放在同一把尺子上。

多模态还引入了文本模型没有的失效模式：**多模态幻觉**——描述图片里不存在的物体，是语言先验压过视觉证据的结果——以及视觉编码器的"盲点"（CLIP 类编码器对计数、空间关系、文字的弱点）。理解它们的来源才能在数据与训练上对症。

### 生成线的数学是新的

扩散模型不是 LLM 的变体。它的目标函数从变分下界或 score matching 推出，采样是解一个微分方程，结构从 U-Net 演化到 DiT，guidance 是一个对条件分布的重加权。这些在前面的系列里没有出现过。但它与 LLM 共享很多经验——Transformer 的 scaling、数据质量的决定性、蒸馏加速采样——理解了这一部分，就能读懂从 Stable Diffusion 到 FLUX、从 Sora 到 Wan 的整条线。

### 两条线在交汇

自回归图像生成（把图像 token 化后用 LLM 的方式生成）与统一模型（一个 Transformer 既理解图片又生成图片）是 2024–2025 年的活跃方向：Chameleon、Emu3、Janus、Transfusion、BAGEL、以及 GPT-4o 的原生图像生成。它们要回答的问题是"理解与生成能不能共享同一套表示"，而这个问题的答案决定了多模态模型的下一个形态。系列最后一篇[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)把两条线合起来讨论。

### 现有材料的断层

VLM 的材料多是各家的技术报告（各说各的选择，没有横向比较）；扩散模型的材料要么是数学推导（Song、Lilian Weng 的博客）要么是使用教程（diffusers 的文档），中间缺"为什么这样设计、每个选择值多少"的层次。这个系列按算法地图的一贯写法——推导 → 算账 → 公开配方对照——填这一层。


## 适合哪些读者？

### 读完《现代 LLM 结构》《后训练》，准备做多模态的算法学习者

主要读者。按顺序读；理解线（一到五）与生成线（六到八）可以只走一条，[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)需要两条都读过。

### 已经在做 VLM、但对编码器与训练阶段的选择缺乏系统认识的工程师

第一到三篇是为你写的：编码器的对照、connector 与分辨率的取舍、训练阶段与数据的公开配方比较、评测与幻觉。

### 做文生图 / 视频生成的工程师

第六到八篇：从 DDPM 到 flow matching 的推导链、CFG 的含义、DiT 与 latent 空间、SD3 / FLUX 的配方、采样加速、视频的时空 patch。[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)的自回归生成作为对照。

### Infra 工程师

[现代 LLM 结构的《多模态：vision encoder 的算量与 image token 的 KV 代价》](/multimodal-vision-encoder-cost-and-image-token-kv.html)已经算过多模态的成本；本系列的[《VLM 的结构（下）》](/vlm-architecture-connectors-injection-and-dynamic-resolution.html)讲这些成本背后的设计动机，[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)讲扩散模型完全不同的成本结构（无自回归 KV、compute-bound、多步）——它决定了扩散模型的服务系统与 LLM 的服务系统为什么长得不一样。


## 系列的整体主线

系列的主线是**两条线、一个交汇点**：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：多模态系列的主线：理解线把模态送进 LLM，生成线从噪声到图片，两条线在统一模型交汇
flowchart TB
    subgraph U["理解线：把模态送进 LLM"]
        direction TB
        subgraph VLM["VLM 的结构"]
            direction TB
            ENC["<b>一 · VLM 的结构（上）</b><br/>• 视觉编码器：ViT、CLIP / SigLIP、DINOv2<br/>• 一张图 → 几百个向量"]
            ARCH["<b>二 · VLM 的结构（下）</b><br/>• connector<br/>• 注入方式<br/>• 分辨率策略<br/>• 视频"]
        end
        TRAIN["<b>三 · VLM 训练</b><br/>• 阶段<br/>• 数据<br/>• 评测<br/>• 幻觉"]
        AUDIO["<b>四 · 语音（上）</b><br/>• mel 谱<br/>• Whisper<br/>• codec<br/>• RVQ"]
        AUDIO2["<b>五 · 语音（下）</b><br/>• 语音理解<br/>• TTS<br/>• 全模态<br/>• 全双工"]
        ENC --> ARCH --> TRAIN --> AUDIO --> AUDIO2
    end
    subgraph G["生成线：从噪声到图片"]
        direction TB
        DIFF["<b>六 · 扩散（上）</b><br/>• DDPM<br/>• ELBO → MSE<br/>• DDIM"]
        DIFF2["<b>七 · 扩散（下）</b><br/>• score<br/>• flow matching<br/>• CFG"]
        LDM["<b>八 · Latent diffusion 与 DiT</b><br/>• VAE<br/>• DiT<br/>• 文生图配方<br/>• 采样加速<br/>• 视频"]
        DIFF --> DIFF2 --> LDM
    end
    UNI["<b>九 · 自回归生成与统一模型</b><br/>• VQ<br/>• AR 图像生成<br/>• 理解 + 生成的三种路线"]
    AUDIO2 --> UNI
    LDM --> UNI

    classDef und fill:#e8f4ff,stroke:#2e6da4,stroke-width:2px,color:#222
    classDef gen fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    classDef uni fill:#eaf7ea,stroke:#1e8449,stroke-width:2px,color:#222
    class ENC,ARCH,TRAIN,AUDIO,AUDIO2 und
    class DIFF,DIFF2,LDM gen
    class UNI uni
    style VLM fill:#f5faff,stroke:#2e6da4,stroke-dasharray:4 3
```

贯穿九篇的三条线索：

- **推导线**：InfoNCE 与对比学习为什么学出语义（[《VLM 的结构（上）》](/vision-encoders-clip-siglip-and-self-supervised-vit.html)）；connector 的信息瓶颈（[《VLM 的结构（下）》](/vlm-architecture-connectors-injection-and-dynamic-resolution.html)）；codec 的 RVQ（[《语音（上）》](/speech-and-omni-models-audio-encoders-codecs-and-duplex.html)）；ELBO → 去噪目标（[《扩散模型（上）》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)）；score matching 与 flow matching 的统一、CFG 的贝叶斯推导（[《扩散模型（下）》](/score-matching-flow-matching-and-classifier-free-guidance.html)）；VQ-VAE 的离散瓶颈（[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)）。
- **成本线**：编码器的 FLOPs 与 token 数（回指 [《现代 LLM 结构》的多模态成本篇](/multimodal-vision-encoder-cost-and-image-token-kv.html)）；训练阶段各自的算力；语音 token 与全双工的持续成本（[《语音（下）》](/speech-understanding-generation-and-full-duplex.html)）；扩散模型每张图的 FLOPs 与 LLM 的对比（[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)）；AR 图像生成的 token 数与 KV。
- **配方线**：LLaVA → Qwen2.5-VL → InternVL 3 的演化；Whisper → Qwen2.5-Omni；SD 1.x → SDXL → SD3 → FLUX；Chameleon → Janus → BAGEL。每一处设计选择在公开报告里的对照。


## 章节结构与分章导读

### 1. VLM 的结构（上）——视觉编码器：CLIP、SigLIP 与自监督 ViT

VLM 的第一步是把图片变成向量序列，做这件事的几乎总是一个预训练好的 ViT。它是怎么训出来的，决定了它"看到"什么。

**核心内容**：ViT 回顾（回指 《[深度学习基础（08）：CNN——从 LeNet 到 ResNet，再到 ViT](/cnn-from-lenet-to-resnet-and-vit.html)》与 [《现代 LLM 结构》的多模态成本篇](/multimodal-vision-encoder-cost-and-image-token-kv.html)）；对比学习——InfoNCE 的推导、它为什么等价于估计互信息的下界、为什么需要大 batch（负样本数）、温度的作用；CLIP 的 4 亿图文对与训练算力账；SigLIP 用 sigmoid 损失把每对的判定解耦、为什么它对 batch 大小不敏感且更省；自监督（DINOv2）学到的与对比学习不同的东西（局部、几何、密集特征），以及为什么 VLM 里 CLIP 类编码器仍是主流但开始混用；编码器的"盲点"——计数、空间关系、文字、细粒度差别——它们的来源（对比学习的目标只要求区分图文对，不要求精细结构）；分辨率与 patch 大小对 token 数与信息量的影响；编码器选型对照（CLIP ViT-L/14、SigLIP-SO400M、InternViT-6B、DINOv2）。

**要回答的问题**：为什么几乎所有 VLM 都用 CLIP / SigLIP 而不用 ImageNet 分类预训练的 ViT？[^q2]编码器看不到什么？[^q3]

### 2. VLM 的结构（下）——connector、注入方式与分辨率策略

编码器输出的几百个向量怎么进入 LLM。[《现代 LLM 结构》的多模态成本篇](/multimodal-vision-encoder-cost-and-image-token-kv.html) 算了每种选择的 token 数与 FLOPs；这一篇讲**为什么这样选、效果差在哪**。

**核心内容**：三类 connector——MLP projector（LLaVA：信息全保留、token 数 = patch 数）、pixel-shuffle / 2×2 merge（Qwen2-VL、InternVL：空间压缩 4 倍、信息略损）、Q-Former / Perceiver resampler（BLIP-2、Flamingo、早期 Qwen-VL：固定 token 数、信息瓶颈）——各自的参数量、压缩率与信息损失，以及为什么 2024 年后主流从 Q-Former 回到 MLP + 空间压缩；decoder-only 注入（图片 token 进序列）vs cross-attention 注入（Flamingo、Llama 3.2 Vision：LLM 层间插 cross-attention 层，图片特征不进序列）的取舍——前者简单、复用一切、图片 token 占上下文；后者不占上下文、LLM 文本能力不受影响、但要新增参数与训练；分辨率的三种做法——固定（224 / 336）、AnyRes tile（LLaVA-NeXT、InternVL：切成若干 tile 各编码再拼）、原生动态（Qwen2-VL：ViT 接受任意分辨率，2D RoPE，token 数随图片大小变）——各自的 token 预算与对 OCR / 细节任务的影响；视频——帧采样率、时间维的合并（Qwen2-VL 的 2 帧合并）、M-RoPE 的三维位置、token 预算的分配；多图与交错。

**要回答的问题**：LLaVA 的一个 MLP 与 BLIP-2 的 Q-Former 相差什么？[^q4]为什么 Qwen2-VL 要让 ViT 接受原生分辨率？[^q5]

### 3. VLM 的训练：数据、阶段与评测

VLM 的训练不是一步到位的：先让 connector 学会对齐、再让 LLM 学会看图、再用指令数据教它回答问题、最后对齐偏好。每一阶段冻结谁、用什么数据、多少数据，各家不同。

**核心内容**：训练阶段的标准形态（connector 预对齐 → 多模态预训练 / 继续预训练 → 多模态 SFT → 偏好对齐 / RL）与各阶段的冻结策略、数据量级、lr；数据的类型——caption（LAION、CC12M、合成 recaption）、交错图文（MMC4、OBELICS）、OCR 与文档（PDF、图表、网页截图）、grounding（框、点）、视频字幕、指令数据（LLaVA-Instruct 的 GPT-4 合成、ShareGPT4V）——各自教会模型什么；对照 LLaVA-1.5 / LLaVA-NeXT / Qwen2.5-VL / InternVL 2.5 / Molmo / Llama 3.2 Vision / Idefics 的公开配方（阶段数、每阶段数据量、冻结策略、分辨率）；文本能力的保持——多模态训练会不会伤 LLM 的文本能力、怎么用文本数据混合防止；评测——MMMU、MMBench、MMStar、DocVQA、ChartQA、TextVQA、MathVista、Video-MME 各测什么；多模态幻觉——来源（语言先验、编码器盲点、训练数据里的共现偏差）、度量（POPE、HallusionBench）与缓解（数据、RLHF-V 一类的偏好对齐、解码侧的对比）。

**要回答的问题**：为什么先冻结 LLM 只训 connector？[^q6]多模态幻觉从哪来、怎么减少？[^q7]

### 4. 语音（上）——从波形到 token：mel 谱、Whisper 与神经 codec

声音进入 LLM 有两条路：连续的音频特征（像图片一样经编码器与 connector）或离散的语音 token（像文本一样）。这一篇讲表示：声音在计算机里是什么、怎么变成模型能读的形式、怎么变成离散 token。

**核心内容**：波形（16 kHz 一秒 16000 个数）；分帧、FFT、mel 滤波器——用 40 行 NumPy 从一段合成语音算出 log-mel 谱并画出来；Whisper 的 encoder-decoder（回指 [《现代 LLM 结构》的多模态成本篇](/multimodal-vision-encoder-cost-and-image-token-kv.html) 的 1500 个位置）；CTC 与 attention 解码的对比；自监督（HuBERT、w2v-BERT）与语义 token；神经 codec——SoundStream / EnCodec 的结构、向量量化就是 K-Means、残差向量量化（RVQ）的推导与一个 2 维手算例子、2000 个向量上 8 级 RVQ 每级误差约减半的实验、训练 RVQ 的四个技巧、语义 token 与声学 token 的分层。

**要回答的问题**：一秒钟的声音在模型眼里是什么？[^q8]语音为什么比图片更需要离散 token，RVQ 怎么用几个小码本表示高保真音频？[^q9]

### 5. 语音（下）——语音理解、语音生成与全双工

有了两种表示，这一篇讲怎么用：听、说、边听边说。

**核心内容**：语音理解——音频编码器 + connector + LLM（Qwen2-Audio，VLM 的翻版）与离散 token 路线，音频的 token 预算；语音生成——TTS 的三条路（VALL-E 的 AR 第一码本 + NAR 其余，直接来自 RVQ 的层次；语义→声学两级；F5-TTS 的流匹配）；LLM 直接说与**模态竞争**（Moshi 的内心独白、Qwen2.5-Omni 的 Thinker-Talker，一张三种做法的结构图）；全模态（TMRoPE 对齐音视频时间轴）；全双工——半双工与全双工的时间线对比图、Moshi 的多流与 RQ-Transformer、时延的四段账；评测与成本。

**要回答的问题**：让 LLM 直接生成语音 token 会伤它的文本能力，怎么办？[^q10]全双工的时延由什么决定？[^q11]

### 6. 扩散模型（上）——DDPM：加噪、去噪与「预测噪声」

生成线的数学核心，从最容易从零看懂的 DDPM 视角开始。全篇用一个二维的 toy（两个月牙形的点云）把每一步跑出来看。

**核心内容**：前向加噪的一步定义、两步合并的推导（两个数验算）与闭式解 $$x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$；toy 上 $$t = 0 \ldots 999$$ 的点云与"1000 步 vs 一步"的数值验算；反向过程——为什么真实的反向算不出、给定 $$x_0$$ 的算得出，后验均值代一组数字（每步只挪 0.6%）；变分下界是什么、逐项读、两个高斯的 KL、化简成噪声预测、$$L_{simple}$$；训练算法四行代码与 toy 的损失曲线（按 $$t$$ 分桶看哪里学到了数据）；采样公式与代码，toy 上从噪声到两个月牙的六帧；三种预测目标；DDIM——非马尔可夫前向、确定性更新、跳步（toy 上 1000 / 50 / 20 / 10 / 5 步）。

**要回答的问题**："扩散模型学的是去噪"——去掉噪声为什么等于学会了生成？[^q12]训练目标从一个复杂的变分下界怎么变成了一行 MSE？[^q13]DDIM 为什么能 1000 步跳到 50 步？[^q14]

### 7. 扩散模型（下）——score matching、flow matching 与 classifier-free guidance

另外两种看同一件事的方式，以及所有文生图模型都依赖的两个技术。

**核心内容**：分数——把上篇训好的模型画成箭头图；Tweedie 公式（toy 验算）；去噪分数匹配等价于噪声预测；SDE 与概率流 ODE；flow matching——直线路径、速度场、toy 上从零训一个；与 DDPM 的换算；轨迹为什么弯（随机配对，toy 直线度 0.49）、reflow 怎么拉直（1.00，一步采样）；1 / 2 / 5 / 20 步下 DDIM vs flow matching vs reflow 的对比图；噪声调度（linear、cosine、零终端 SNR、logit-normal、分辨率平移）；classifier-free guidance——条件 dropout、从贝叶斯到 $$\tilde\epsilon = \epsilon_\emptyset + w(\epsilon_c - \epsilon_\emptyset)$$、toy 上 $$w = 0 / 1 / 2 / 4 / 8$$ 的样本图、它在采样什么分布、副作用与修正。

**要回答的问题**：DDPM、score matching、flow matching 为什么是同一件事？[^q15]CFG 的 $$w = 7.5$$ 在数学上意味着什么？[^q16]

### 8. Latent diffusion、DiT 与文生图配方

从数学到一个能用的文生图模型：在哪个空间做扩散、用什么网络、文本怎么注入、怎么采样快。

**核心内容**：像素空间扩散的成本与 latent diffusion 的解法（一张账：像素 vs latent 的数的个数与 DiT 序列长度）；用 PCA 当"VAE"、在 16 维 latent 里跑上篇的 DDPM、生成手写数字（toy）；VAE 把 $$1024^2 \times 3$$ 压到 $$128^2 \times 4$$（或 16 通道），扩散在 latent 上做，4 通道 48 倍、16 通道 12 倍的压缩；VAE 的训练（重建 + KL + 感知 + 对抗）与它的瓶颈（细节、文字）；U-Net（SD 1.x / SDXL）→ DiT（Peebles & Xie 2023：把 latent patch 化送进 Transformer，adaLN 注入时间步与条件）→ MMDiT（SD3：文本与图像 token 在同一个 Transformer 里双流交互）；文本编码器的选择（CLIP 文本塔、T5-XXL、LLM）与它对 prompt 理解的影响；配方对照——SD 1.5 / SDXL / SD3 / FLUX.1 / Imagen / DALL-E 3 的参数量、latent 通道数、预测目标、调度、文本编码器、训练数据与 recaption；扩散模型的成本结构——一张 $$1024^2$$ 图 = 一个 4096 token 的序列前向 × 步数、无 KV cache、compute-bound——与 LLM 的对比，以及它对服务系统的含义；采样加速——步数蒸馏（progressive distillation）、一致性模型（consistency models / LCM）、对抗蒸馏（SDXL-Turbo / ADD）、rectified flow 的直线优势——从 50 步到 1–4 步；视频生成——时空 patch（Sora 的"patch 是视频的 token"）、3D VAE、DiT 的时空 attention、Wan / HunyuanVideo / CogVideoX 的配方；扩散的后训练一瞥（DPO for diffusion、奖励微调）。

**要回答的问题**：为什么在 latent 空间做？[^q17]DiT 相比 U-Net 赢在哪？[^q18]一张图的生成成本与一次 LLM 推理怎么比？[^q19]

### 9. 自回归图像生成与统一模型

两条线的交汇。图片能不能像文本一样被 token 化、然后自回归地生成？理解与生成能不能用一个模型？[^q20]

**核心内容**：用 K-Means 码本把手写数字变成 16 个 token、再用一个计数版的 next-token 模型生成数字（toy）；VQ-VAE / VQGAN——把图片编码成离散 token 网格的推导（最近邻码本、commitment loss、STE 传梯度）、码本坍缩与对策（EMA 更新、码本重置、FSQ / LFQ 的无码本量化）、重建质量与 token 数的权衡；AR 图像生成——Parti、LlamaGen 用 LLM 结构逐 token 生成图像 token 的效果与成本（一张 $$256^2$$ 图 256–1024 个 token，与扩散的对比），栅格顺序的问题；VAR（next-scale prediction）——从粗到细逐尺度生成，把顺序问题变成尺度问题，效果与速度都超过栅格 AR；MaskGIT 一类的并行解码；统一模型的三条路线——纯 token（Chameleon、Emu3：一个词表同时有文本与图像 token，一个 Transformer 全做）、双编码器（Janus：理解用 SigLIP 特征、生成用 VQ token，共享 LLM）、AR + 扩散混合（Transfusion、BAGEL：文本用 AR、图像用扩散 loss，同一个 Transformer）——各自的取舍、公开结果与 GPT-4o 原生图像生成的启示；两条线的成本对照；系列总结。

**要回答的问题**：AR 生成图像与扩散各赢在哪？[^q21]理解与生成的表示能不能共享？[^q22]

### 10. 系列总结与通关自测

最后一篇不讲新内容：把九篇正文压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测——十道判断与计算、五道跨篇综合、若干道面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是九篇能不能连起来用；读完正文再做。

## 贯穿全系列的实践线

每篇正文都有一组**能在 CPU 上几秒到一分钟跑完的 toy 实验**，文中的核心代码、数字与图全部由它们产生，放在 [`ai-learning-labs/multimodal/`](https://github.com/arganzheng/ai-learning-labs/tree/main/multimodal)（NumPy / scikit-learn / PyTorch CPU，不下载任何模型）：

| 篇 | 脚本 | 跑通什么 |
|---|---|---|
| 一 | `01_vision_encoders_and_contrastive.py` | 8×8 图切 16 个 patch<br/>3×3 相似度矩阵手算 InfoNCE<br/>30 行 PyTorch 训一个 toy CLIP<br/>温度<br/>sigmoid 损失 |
| 二 | `02_connectors_and_resolution.py` | MLP / 2×2 merge / 池化 / resampler 四种 connector 的形状与信息损失；三种分辨率策略的 token 数 |
| 三 | `03_vlm_training_toys.py` | 冻结 LLM vs 一起训 vs 两阶段（文本能力保住了没）；共现偏差 → 幻觉的两特征模型 |
| 四 | `04_audio_mel_and_rvq.py` | 波形 → log-mel 谱（手写 STFT 与 mel 滤波器）；VQ 与 8 级 RVQ |
| 五 | `05_duplex_timeline.py` | 半双工 vs 全双工的时间线示意图 |
| 六 | `06_ddpm_toy.py` | 二维两个月牙上从零训 DDPM：加噪、闭式验算、训练、1000 步采样、DDIM 跳步 |
| 七 | `07_flow_score_cfg_toy.py` | 分数场箭头图<br/>flow matching 与 reflow<br/>1 / 2 / 5 / 20 步对比<br/>CFG 扫 $$w$$ |
| 八 | `08_latent_diffusion_toy.py` | PCA 当 VAE，在 16 维 latent 里跑 DDPM 生成手写数字 |
| 九 | `09_vq_tokenizer_and_ar_toy.py` | K-Means 码本把数字变成 16 个 token<br/>FSQ<br/>计数版 next-token 模型生成数字 |

Table: 各篇的 toy 实验脚本与跑通什么

真实模型上的复现（需要一张 24 GB 的 GPU）在每篇的"动手（建议）"一节：用现成工具（`transformers`、`open_clip`、`diffusers`、`lmms-eval`、`encodec`）复现该篇核心现象的骨架与该看的指标，不引用未跑过的数字。

## 前置要求与说明

### 前置要求

- 《[深度学习基础（08）：CNN——从 LeNet 到 ResNet，再到 ViT](/cnn-from-lenet-to-resnet-and-vit.html)》：ViT 的结构与 patch embedding。
- [《现代 LLM 结构》](/llm-architecture-evolution-roadmap-from-gpt2.html)的三篇：
  - [《从 GPT-2 到 Llama》](/gpt2-to-llama-five-changes-and-parameter-count.html)：Transformer 结构；
  - [《Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)：KV cache；
  - [《多模态：vision encoder 的算量与 image token 的 KV 代价》](/multimodal-vision-encoder-cost-and-image-token-kv.html)：多模态成本。
- [《后训练：从 SFT 到可验证奖励》](/post-training-from-sft-to-verifiable-rewards.html)的[《SFT》](/sft-data-chat-template-loss-mask-and-peft.html)、[《偏好数据与奖励模型》](/preference-data-and-reward-models.html)与[《离线 RL》](/offline-rl-dpo-and-its-family.html)（DPO）——本系列[《VLM 的训练》](/vlm-training-recipe-data-stages-and-evaluation.html)的多模态对齐直接用它们。
- [《LLM 时代的经典机器学习》](/classical-machine-learning-in-the-llm-era.html)的三样：
  - [《聚类》](/unsupervised-learning-kmeans-pca-and-embedding-clusters.html)的 K-Means：本系列[《语音（上）》](/speech-and-omni-models-audio-encoders-codecs-and-duplex.html)与[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)的码本就是它；
  - [《降维》](/dimensionality-reduction-pca-svd-tsne-and-umap.html)的 PCA：[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)的 toy VAE；
  - [《逻辑回归与奖励模型》](/linear-and-logistic-regression-the-skeleton-of-reward-models.html)的逻辑回归与 softmax：[《VLM 的结构（上）》](/vision-encoders-clip-siglip-and-self-supervised-vit.html)的对比损失。
- 概率的基本概念（高斯分布、条件概率、期望）：[《扩散模型（上）》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)与[《扩散模型（下）》](/score-matching-flow-matching-and-classifier-free-guidance.html)会在用到的地方原地解释，[《算法工程师的数学》](/math-for-ai-algorithm-engineers.html)是更系统的补充。

### 版本与基线

- 理解线的对照模型：LLaVA-1.5 / NeXT、Qwen2-VL / Qwen2.5-VL、InternVL 2.5 / 3、Llama 3.2 Vision、Molmo、Gemma 3、Kimi-VL 的技术报告。
- 语音：Whisper、EnCodec、VALL-E、Qwen2-Audio、Qwen2.5-Omni、Moshi 的论文与报告。
- 生成线：DDPM、DDIM、Score SDE、Flow Matching / Rectified Flow、DiT、SD 1.x / SDXL / SD3、FLUX.1、Imagen、Sora 技术报告、Wan 2.1、HunyuanVideo、CogVideoX。
- 交汇：VQGAN、MaskGIT、Parti、LlamaGen、VAR、Chameleon、Emu3、Janus / Janus-Pro、Transfusion、BAGEL。
- 工具版本变化快，"动手"节只给接口形状。


## 章节目录

1. [VLM 的结构（上）——视觉编码器：CLIP、SigLIP 与自监督 ViT](/vision-encoders-clip-siglip-and-self-supervised-vit.html)
2. [VLM 的结构（下）——connector、注入方式与分辨率策略](/vlm-architecture-connectors-injection-and-dynamic-resolution.html)
3. [VLM 的训练：数据、阶段与评测](/vlm-training-recipe-data-stages-and-evaluation.html)
4. [语音（上）——从波形到 token：mel 谱、Whisper 与神经 codec](/speech-and-omni-models-audio-encoders-codecs-and-duplex.html)
5. [语音（下）——语音理解、语音生成与全双工](/speech-understanding-generation-and-full-duplex.html)
6. [扩散模型（上）——DDPM：加噪、去噪与「预测噪声」](/diffusion-models-ddpm-score-matching-and-flow-matching.html)
7. [扩散模型（下）——score matching、flow matching 与 classifier-free guidance](/score-matching-flow-matching-and-classifier-free-guidance.html)
8. [Latent diffusion、DiT 与文生图配方](/latent-diffusion-dit-and-text-to-image-recipes.html)
9. [自回归图像生成与统一模型](/autoregressive-image-generation-and-unified-models.html)
10. [系列总结与通关自测](/multimodal-series-recap-and-self-test.html)


## 最终目标

读完这个系列，面对一个多模态的需求，读者应该能够回答：

| 追问 | 答案来自 |
|---|---|
| 编码器选 CLIP、SigLIP 还是 InternViT？它看不到什么？ | [《VLM 的结构（上）》](/vision-encoders-clip-siglip-and-self-supervised-vit.html) |
| 一张图占多少 token 是合适的？用 MLP 还是压缩？固定分辨率还是动态？ | [《VLM 的结构（下）》](/vlm-architecture-connectors-injection-and-dynamic-resolution.html) · [《现代 LLM 结构》的多模态成本篇](/multimodal-vision-encoder-cost-and-image-token-kv.html) |
| 训练分几个阶段、每阶段冻结谁、用什么数据？怎么防止文本能力退化？ | [《VLM 的训练》](/vlm-training-recipe-data-stages-and-evaluation.html) |
| 模型描述了图里没有的东西，问题在数据、编码器还是解码？ | [《VLM 的训练》](/vlm-training-recipe-data-stages-and-evaluation.html) |
| 语音要不要离散化？codec 的比特率与码本层数怎么选？ | [《语音（上）》](/speech-and-omni-models-audio-encoders-codecs-and-duplex.html) |
| 语音助手要不要让 LLM 直接说？全双工的时延瓶颈在哪？ | [《语音（下）》](/speech-understanding-generation-and-full-duplex.html) |
| 这个扩散模型的调度、预测目标、采样步数是什么意思？ | [《扩散模型（上）》](/diffusion-models-ddpm-score-matching-and-flow-matching.html) |
| 它用的是 $$\epsilon$$ 预测还是 flow matching？guidance 该设多少？ | [《扩散模型（下）》](/score-matching-flow-matching-and-classifier-free-guidance.html) |
| 生成一张图的成本与一次 LLM 推理怎么比？步数怎么从 50 降到 4？ | [《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html) |
| 要一个既能看图又能画图的模型，选纯 token、双编码器还是 AR + 扩散？ | [《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html) |

Table: 读完多模态系列后应能回答的追问

多模态的模型每年都在换结构。不变的是两条线的数学、"一张图值多少 token"这个账、以及"模型看到了什么、没看到什么"这个问题。

[^q0]: 都先编码成向量序列，再对齐到 LLM 的输入空间。图片：ViT 切 patch（$$336^2$$ 的图、patch 14 得 576 个），connector 映射到 LLM 维度后拼进序列，或经 cross-attention 层读取。视频：按帧采样，token 数 = 帧数 × 每帧 token。语音：波形算成 log-mel 谱，过 Whisper 一类的编码器与投影进 LLM（Qwen2-Audio 一分钟 1500 个 token），也可以先量化成离散 token。详见[《VLM 的结构（上）》](/vision-encoders-clip-siglip-and-self-supervised-vit.html)、[《VLM 的结构（下）》](/vlm-architecture-connectors-injection-and-dynamic-resolution.html)、[《语音（上）》](/speech-and-omni-models-audio-encoders-codecs-and-duplex.html)、[《语音（下）》](/speech-understanding-generation-and-full-duplex.html)。
[^q1]: 语言模型的目标是下一个 token 的交叉熵，逐 token 串行采样；扩散模型的目标是在随机抽取的噪声水平上预测噪声（MSE）或速度，采样是从纯噪声解反向 SDE / 概率流 ODE，几十步、每步整张图并行。视频只是把 patch 换成时空 patch。成本形态因此不同：扩散是 compute-bound、没有自回归 KV cache。这不是生成图像的唯一办法，离散 token + 自回归是另一条路。详见[《扩散模型（上）》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)、[《扩散模型（下）》](/score-matching-flow-matching-and-classifier-free-guidance.html)、[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)、[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)。
[^q2]: 三个原因：对比学习的图像特征已与文本对齐，connector 只需一个小映射（LLaVA-1.5 用两层 MLP）；4 亿到 100 亿图文对覆盖 1000 类（或 21K 类）标签之外的文字、图表、截图；图文对从网上抓取，不需要人工标类别。详见[《VLM 的结构（上）》](/vision-encoders-clip-siglip-and-self-supervised-vit.html)。
[^q3]: 五类盲点：计数（4 以上接近随机）、空间关系（50–60%，接近随机）、属性绑定（Winoground 接近随机）、小字（$$224^2$$ 下几乎读不出）、细粒度差别与否定。原因是对比目标只要求把配对的图文与同一个 batch 里的其他对区分开，用不到的信息没有动力保留；小字还受分辨率限制。详见[《VLM 的结构（上）》](/vision-encoders-clip-siglip-and-self-supervised-vit.html)。
[^q4]: 差在信息瓶颈。MLP 对每个 patch 独立映射，576 个 patch 出 576 个 token，保留空间结构；Q-Former 用 32 个可学习的 query 读全部 patch，读出的内容随图变，但预算固定为 32 个 token，装不下细节、丢掉空间对应，还要先用 129M 图文对单独训练。LLaVA-1.5 用 MLP 在 12 个 benchmark 上超过了 BLIP-2 与 InstructBLIP。详见[《VLM 的结构（下）》](/vlm-architecture-connectors-injection-and-dynamic-resolution.html)。
[^q5]: 为了解决 tile 的三个问题：跨 tile 的物体与文字行被切断；pad 与拉伸造成失真或浪费；小图也要占满一个 tile 的 token。原生分辨率让全图在同一个 ViT 的 attention 里，token 数约为缩放后像素数除以 $$28^2$$（受上下限约束），DocVQA 达 94.5。代价是位置编码要换成 2D RoPE、ViT 的 attention 是 $$O(N^2)$$，Qwen2.5-VL 改用窗口 attention 缓解。详见[《VLM 的结构（下）》](/vlm-architecture-connectors-injection-and-dynamic-resolution.html)。
[^q6]: 随机初始化的 connector 输出的是噪声，LLM 若同时训练，会学会忽略视觉 token，文本能力也被噪声梯度损伤：缩小实验里同一学习率一起训，文本准确率从 0.978 掉到 0.870，冻结则不变。冻结后 connector 在固定的目标空间里学映射，几十万条 caption 就够（LLaVA-1.5 用 558K）。两阶段是稳妥的默认，不是必需：connector 的学习率合适时单阶段效果相当（Prismatic）。详见[《VLM 的训练》](/vlm-training-recipe-data-stages-and-evaluation.html)。
[^q7]: 来自三处：数据（物体共现统计、合成指令数据自带的幻觉）、编码器（没保留的信息由语言先验补上）、解码（文本惯性，长描述后半段的幻觉率是前半段的两倍以上）。对应的办法：清洗数据、加负样本、用人写描述；提高分辨率、解冻编码器、多编码器拼接；片段级修正的 DPO、对比解码，以及混入 grounding 数据。POPE 共现子集的准确率可从约 85% 提到 88–90%，不能完全消除。详见[《VLM 的训练》](/vlm-training-recipe-data-stages-and-evaluation.html)。
[^q8]: 16 kHz 下一秒是 16000 个数，按 25 ms 窗、10 ms 步分帧，每帧 FFT、合并成 80 个 mel 频带、取对数，得到约 100 个 80 维向量（log-mel 谱）；Whisper encoder 再把它变成每 20 ms 一个特征，即每秒 50 个。详见[《语音（上）》](/speech-and-omni-models-audio-encoders-codecs-and-duplex.html)。
[^q9]: 语音更需要离散 token，是因为它要生成：VLM 一般只做理解，连续特征就够；语音模型还要说话，让 LLM 输出短的离散序列、再由 codec 还原波形，能直接复用 LLM 的训练与推理栈（flow matching 生成连续 mel 谱也可行，离散不是唯一办法）。RVQ 逐级量化上一级的残差，重建是各级码字之和：8 个 1024 项的码本有 $$1024^8 = 2^{80}$$ 种组合，每级只需比较 1024 次；toy 实验里每多一级误差约减半。详见[《语音（上）》](/speech-and-omni-models-audio-encoders-codecs-and-duplex.html)。
[^q10]: 这是模态竞争：语音 token 序列长、语言内容稀疏，同一组参数一起学会压低文本能力。解法是把说与想分开：Moshi 的内心独白先出文本 token 再出语音 token；Qwen2.5-Omni 的 Thinker 只出文本，由较小的 Talker 根据 Thinker 的隐状态与文本流式生成语音 token；或者外接 TTS，代价是时延叠加、语气不可控。详见[《语音（下）》](/speech-understanding-generation-and-full-duplex.html)。
[^q11]: 四段相加：分帧（Mimi 一帧 80 ms）、首 token（7B 一步约 40 ms）、codec 解码（流式几 ms）、语义决策（判断该不该说，取决于模型能力，不是计算量；全双工每帧都在判断，没有额外等待）。Moshi 理论 160 ms、实测约 200 ms；半双工串联 VAD、ASR、LLM、TTS，是 1–3 秒。详见[《语音（下）》](/speech-understanding-generation-and-full-duplex.html)。
[^q12]: 因为能在每个噪声水平猜出噪声的网络，知道从任意带噪点看数据在哪个方向：预测的噪声 $$\epsilon_\theta$$ 与反向一步的均值 $$\mu_\theta$$ 线性对应。从纯噪声出发逐步走 1000 步，就落到数据分布上；toy 上 2000 个生成点到最近真实点的平均距离 0.021，与真实点间距 0.014 同量级。详见[《扩散模型（上）》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)。
[^q13]: 变分下界拆开后，中间各项都是两个高斯的 KL；方差固定，只剩均值之差的平方。用 $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$ 把均值改用噪声表示，得到 $$\lVert \epsilon - \epsilon_\theta \rVert^2$$ 乘一个只与 $$t$$ 有关的权重；去掉权重就是 $$L_{\text{simple}}$$。详见[《扩散模型（上）》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)。
[^q14]: 训练目标只依赖每个 $$t$$ 的边缘分布 $$q(x_t \mid x_0)$$，不依赖前向链是马尔可夫的，所以同一个网络可以配一族边缘分布相同的过程。取其中 $$\eta = 0$$ 的确定性更新（一个 ODE 的离散化），就能在时间步的子序列上大步走，不用重训；toy 上 1000 步 DDPM 的距离是 0.022，50 步 DDIM 是 0.026、5 步是 0.097。详见[《扩散模型（上）》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)。
[^q15]: 在高斯路径 $$x_t = a_t x_0 + b_t \epsilon$$ 且噪声与数据独立配对的前提下，三者学的都是每个噪声水平的分数 $$s = \nabla_x \log p_t(x)$$，只是参数化不同：DDPM 的 $$\epsilon = -\sigma_t s$$；直线路径上 flow matching 的 $$v = \epsilon - x_0$$，与 $$\epsilon$$、$$s$$ 由 $$x_t$$ 线性换算。训练损失只差一个与 $$t$$ 有关的权重，采样都可以写成解概率流 ODE（或对应的反向 SDE）。详见[《扩散模型（下）》](/score-matching-flow-matching-and-classifier-free-guidance.html)。
[^q16]: 每个噪声层上，用的是 $$p_t(x)\, p_t(c \mid x)^{7.5}$$（归一化后）的分数，条件似然被升到 7.5 次幂：条件下比无条件下可能 2 倍的区域被放大 $$2^{7.5} \approx 180$$ 倍。一致性上升、多样性下降，过大会过饱和。它只逐层成立，终点分布不是干净分布的这个幂：一维高斯取 $$w = 2$$ 的反例里，终点方差是 $$1/4$$ 而不是 $$4/7$$。详见[《扩散模型（下）》](/score-matching-flow-matching-and-classifier-free-guidance.html)。
[^q17]: 像素空间的扩散把大部分算力花在人眼几乎不分辨的高频细节上。VAE 用一次确定性的解码重建细节，扩散只在小 48 倍（f8、4 通道）的 latent 上学语义与结构，用约 1/10 的训练算力达到像素扩散的 FID。代价是 VAE 重建不出的小文字、精细纹理、手指，扩散也生成不出；SD3 用 16 通道（12 倍压缩）放宽。详见[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)。
[^q18]: 赢在 scaling：FID 随前向 GFLOPs 平滑下降，同样的 GFLOPs 无论分给深度、宽度还是更小的 patch，FID 都接近；U-Net 没有这样简单的规律，难以系统地放大。DiT-XL/2（675M、119 GFLOPs）在 ImageNet $$256^2$$ 上 FID 2.27。另外，MMDiT 让文本与图像 token 进同一个 self-attention，交互比 cross-attention 更深。详见[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)。
[^q19]: FLOPs 多得多，时间相近或更短。SD 1.5 一张 $$512^2$$ 图（50 步、CFG）80 TFLOPs、A100 上 2–3 秒；FLUX.1-dev 一张 $$1024^2$$ 图（28 步）2.8 PFLOPs、H100 上 10–15 秒；7B LLM 生成 1000 个 token 是 14 TFLOPs、batch 1 时 20–30 秒。FLUX 是 LLM 的 200 倍 FLOPs，因为扩散每步并行算几千个 token（compute-bound，MFU 可到 50% 以上），LLM 每步算 1 个（memory-bound，MFU 约 1%）。详见[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)。
[^q20]: 都能。图片：VQ 类 tokenizer 把 $$256^2$$ 的图（$$f = 16$$）变成 256 个 token，按语言模型的 next-token 方式生成，LlamaGen 在 ImageNet $$256^2$$ 上 FID 2.18，好于 DiT-XL/2 的 2.27。一个模型：有纯 token（Chameleon、Emu3）、双编码器（Janus）、AR + 扩散混合（Transfusion、BAGEL）三条路线，各有取舍，其中混合路线的生成质量最好。详见[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)。
[^q21]: AR 赢在与 LLM 共享结构、训练基础设施与 scaling 经验，以及文本、图、视频都是 token 的统一；扩散赢在文生图质量（连续空间没有 VQ 的信息瓶颈）、效率（20–50 步并行，而栅格 AR 一张 $$1024^2$$ 图要 4096 步串行）与可控编辑的生态。VAR 用 10 步、MaskGIT 用 8–12 步补上步数；ImageNet $$256^2$$ 上的 FID，VAR 1.73、MAR 1.55 好于 DiT-XL/2 的 2.27，REPA 等改进后的扩散到 1.35，两边大致平手；文生图上 AR 仍落后一档。详见[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)。
[^q22]: 能部分共享。完全共用 VQ token（Chameleon），理解变弱；完全分开（Janus：理解用 SigLIP、生成用 VQ），两侧都好但没有共享的视觉空间；共享 attention、分开 FFN（BAGEL）得到了互相促进与编辑能力的涌现。tokenizer 层面正在走向一套语义化的表示（UniTok、TokenFlow），最终答案可能要更大规模才显现。详见[《自回归图像生成与统一模型》](/autoregressive-image-generation-and-unified-models.html)。
