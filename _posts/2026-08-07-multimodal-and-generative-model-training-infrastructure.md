---
layout: post
title: 多模态与生成模型的训练基础设施：从一个 batch 到一次训练（总纲）
subtitle: "Training Infrastructure for Multimodal and Generative Models: From One Batch to One Run"
date: 2026-08-07 22:00:00
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本系列按学习地图的阅读顺序排到这个日期，文中引用的软件版本发布于本文日期之后，见[版本与硬件基线](#版本与硬件基线)。

## 内容简介

LLM 训练的输入是一串整数，每条序列一样长，整个模型都在训练。换成图片和视频，三件事同时变了：**样本要先解码，样本有大有小，模型里有一大块只算前向、不训练**。本系列讲这三处变化对训练系统的影响，对象是两类模型：

- **理解类**：视觉语言模型（VLM），结构是「视觉编码器 + 投影层 + LLM」，例如 Qwen3-VL；
- **生成类**：图像与视频的扩散模型，结构是「文本编码器 + VAE + DiT」，例如 FLUX、Wan。

并行策略、优化器、分布式 checkpoint、容错和 LLM 训练相同，以[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)为准，本系列用到时只复述最少的一段。全系列十篇正文加一篇总结，要回答的问题是：

> **训练一张 1024² 的图，算量和训练一条 4096 token 的文本差不多，为什么系统上大不一样？换成 5 秒视频，算量是一百倍，一张卡连一个样本都放不下，怎么办？VLM 第一阶段只训 1.8% 的参数，为什么算量还有六成？[^q0]**

读完之后，读者应该能做到三件事：

1. **算账**：给一个模型、一种分辨率和一批数据，算出数据、冻结编码、主干三段各花多少算力、显存和时间；
2. **做设计**：定数据管线、打包方式、冻结模块的放法和并行方式，说出每个选择在账上的依据；
3. **排障**：吞吐忽高忽低、显存突然爆了、恢复后 loss 跳了，知道先看哪个数。

## 缩写

{% include glossary-table.html series="multimodal-training-infra" %}

## 为什么写这个系列？

### LLM 训练的经验，大半能用，缺的是一圈新东西

推理那边，从 LLM 换到扩散模型，几乎每个答案都变了。训练这边不是：并行、混合精度、FSDP、激活重算、checkpoint 都照旧，单个样本的算量也在同一个量级。变的是主干外面的一圈：

| 环节 | LLM 训练 | 多模态 / 生成模型训练 |
|---|---|---|
| 一个样本的原始数据 | 4096 个 token，16 KiB | 一张图几百 KiB；一段 5 秒 720p 视频解码后约 214 MiB |
| 预处理 | 离线分词一次，训练时只读 | 每次都要解码、缩放、裁剪；或者离线算好 latent 与文本嵌入再读 |
| 样本长度 | 打包成定长序列，算量相同 | 分辨率、时长、图像数都在变；VLM 一条样本的图像 token 从 0 到几千 |
| 不训练的部分 | 没有 | 文本编码器、VAE，以及分阶段训练时冻结的 ViT 或 LLM：只做前向，却占显存 |
| 模型结构 | 每层一样重，按层均匀切 | 编码器 + 投影 + 主干，轻重不一，还随样本变 |
| 训练目标 | 下一个 token | 多出时间步采样、CFG 置空、EMA 权重 |
| 训练中评测 | 验证集 loss，几秒 | 要真的生成图再打分，几分钟到几十分钟 |
| 训好之后 | 量化、部署 | 几十步生成太贵，常常再训一个 4 步的 |

Table: LLM 训练与多模态 / 生成模型训练的系统差别

> [!NOTE] Java 经验参照：物化视图
>
> 预先把 VAE latent 和文本嵌入算好存起来，像数据库里的物化视图：查询（训练的每一步）不再从原表（原始图像、原始文本）现算，直接读算好的结果，换来的是读时省算力。对得上的还有它的代价：物化视图要存储，原表或视图定义一变就要刷新——换一个 VAE、换一个文本编码器、改一次裁剪方式，整份缓存作废。
>
> 对不上的地方在大小。数据库的物化视图通常比原表小（它是聚合），这里反过来：torchtitan 默认的 256² 训练里，一张图的 latent 只有 32 KiB，配的 T5 文本嵌入却是 4 MiB，比原图还大。所以「要不要预先算」先是一个存储问题，然后才是算力问题——[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)会算这笔账。

### 资料很多，难的是放到一起

框架文档告诉你每个开关是什么（`freeze_vision_model`、`packing_buffer_size`、`--cache_latents`），技术报告各讲自己的一套配置。实际动手时遇到的是它们之间的关系：

- 把文本嵌入预先算好，能省 9 GiB 显存；256² 的图却要多存 39 倍的数据，数据只过一轮时，算力还多花；
- 按 token 数把样本打成一样长，显存齐了，算量却差 1.35 倍；
- 冻结 98% 的参数，显存省了大半，算量只省四成；
- EMA 和训练权重一样分片，每步只多几毫秒；放到 CPU 上，每步要多搬将近两秒。

本系列把每个办法都记到同一张账上：它改的是哪一项，代价转移到了哪里。

## 适合哪些读者？

- **负责 VLM 或生成模型训练的系统工程师**：GPU 利用率上不去，步时间忽快忽慢，不知道是数据、负载不均还是并行配置的问题；
- **熟悉 LLM 训练的工程师**：想知道输入从 token 变成像素、模型里多出冻结的编码器之后，哪些要加东西；
- **做多模态或生成模型的算法工程师**：想知道分辨率分几档、视频训几帧、哪个阶段冻结哪个模块、多久评测一次，各让系统多花多少。模型与配方本身在算法地图的[《多模态》](/multimodal-from-vision-encoders-to-diffusion.html)系列。

## 系列的整体主线

一步训练可以拆成三段：**数据、冻结编码、主干**。LLM 训练只有第三段。全系列先给这三段记账，再一段一段处理；主干训好以后要拿它来生成，于是有评测和蒸馏；最后落到框架和配置。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：全系列主线：先算三段账，再依次处理数据、冻结编码、主干，然后是拿模型来生成，最后落地
flowchart TB
    P01["<b>01 负载画像</b><br/>• 一步 = 数据 + 冻结编码 + 主干<br/>• 图像、VLM 算量和 LLM 同级<br/>• 视频高两个量级"]
    subgraph S1["第一段：数据，读进来、组成 batch（02–03）"]
        direction LR
        P02["<b>02 数据管线</b><br/>• 解码放在哪<br/>• 编码要不要预先算好"]
        P03["<b>03 变长样本</b><br/>• 裁剪、分桶、打包<br/>• 按算量让各卡一样忙"]
        P02 -- "读进来的样本有大有小" --> P03
    end
    subgraph S2["第二段：冻结编码，只算前向的部分（04）"]
        P04["<b>04 冻结模块放在哪</b><br/>• 五种放法，各付什么代价<br/>• 反向要不要穿过它"]
    end
    subgraph S3["第三段：主干，切到多卡、多出的训练目标（05–06）"]
        direction LR
        P05["<b>05 异构模型怎样切</b><br/>• VLM：视觉编码器拖慢流水线<br/>• 视频：一个样本切到多张卡"]
        P06["<b>06 扩散训练目标</b><br/>• 时间步、CFG 置空、EMA<br/>• 不加算量，加方差和字节"]
        P05 -- "扩散模型还多出三样" --> P06
    end
    subgraph S4["训好之后：拿它来生成（07–08）"]
        direction LR
        P07["<b>07 评测与采样</b><br/>• 一次评测就是一次推理<br/>• 停下来做，还是交给别的卡"]
        P08["<b>08 步数蒸馏的训练</b><br/>• 三个网络同时在卡上<br/>• 学生更新一次 = 普通 7–11 步"]
        P07 -- "几十步生成太贵，再训一个 4 步的" --> P08
    end
    subgraph S5["落地：选框架，定配置（09–10）"]
        direction LR
        P09["<b>09 三个框架的对照</b><br/>• 同一个训练步走三遍<br/>• 一张卡放不放得下定选型"]
        P10["<b>10 配置与排障</b><br/>• 七步推出一份配置<br/>• 按 rank、按样本形状查问题"]
        P09 -- "框架定了，参数怎样定" --> P10
    end
    P01 -- "三段逐个处理" --> S1
    S1 -- "样本齐了，先过编码器" --> S2
    S2 -- "再进主干" --> S3
    S3 -- "EMA 权重拿来生成" --> S4
    S4 -- "这些机制在框架里放在哪" --> S5
    classDef a fill:#f5f5f5,stroke:#616161
    classDef b fill:#eff9f4,stroke:#4b9477
    classDef c fill:#fff8e1,stroke:#f9a825
    classDef d fill:#eef5ff,stroke:#5880b4
    classDef e fill:#ffe9d6,stroke:#b45309
    classDef f fill:#f3e5f5,stroke:#7b1fa2
    class P01 a
    class P02,P03 b
    class P04 c
    class P05,P06 d
    class P07,P08 e
    class P09,P10 f
```

### 两条阅读路径

VLM 和生成模型共用前四篇，后面各走各的：

| 你在训什么 | 建议的顺序 |
|---|---|
| **VLM** | 01 → 02 → 03 → 04 → 05 的前半（视觉编码器与流水线）→ 09 → 10 的案例一 |
| **图像、视频生成** | 01 → 02 → 03 → 04 → 05 的后半（FSDP 与切序列）→ 06 → 07 → 08 → 09 → 10 的案例二 |

Table: 两类模型各自的阅读路径

## 一步训练跑起来时，卡上住着什么

主线图讲的是先后，这一节看空间。例子是 torchtitan 在 8 张 H100 上用 FSDP 训 FLUX.1-dev：256² 的图，每卡 32 个样本，文本 512 个 token，全量激活重算。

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

**说明**：

- **第 3、4、6 行是 LLM 训练里没有的。**编码器一直住在卡上，每步都算一次前向，却不产生梯度。把第 6 行预先算好存到磁盘，第 3、4 行就可以离开训练卡；
- **第 6 行里文本比图像大。**256² 的图只有 256 个 token，文本有 512 个；存到磁盘时，文本嵌入 4 MiB，图的 latent 只有 32 KiB；
- **第 9、10 行都是为了拿模型来生成**，是扩散训练特有的开销。

## 四个例子，一张账

全系列用四个例子，都按 H100、MFU 0.4 估算：

| | LLM：Qwen3-8B，4096 token | VLM：Qwen3-VL-8B，三张 1024² 图 | 图像：FLUX.1-dev，1024² | 视频：Wan2.1-14B，720p、81 帧 |
|---|---|---|---|---|
| 主干的 token 数 | 4,096 | 4,096 | 4,608 | 75,600 |
| 训练一个样本的算量 | 201 T | 253 T | 233 T（编码占 4.2%） | 19.9 P（编码占 1.9%） |
| 时间（单卡） | 0.51 秒 | 0.64 秒 | 0.60 秒 | 51 秒 |
| 解码后一个样本多大 | 16 KiB | 72 MiB | 12 MiB | 214 MiB |
| 难在哪 | — | 有的样本带图、有的不带 | 编码器占显存、占时间 | 一个样本放不进一张卡 |

Table: 贯穿全系列的四个例子（按公式估算，不是实测）

每一篇改账上的一项：

| 篇 | 改哪一项 | 典型的幅度 |
|---|---|---|
| 02 数据管线 | 编码从每步现算变成读盘 | 每步省 12% 时间；256² 时存储涨 39 倍 |
| 03 变长样本 | 最忙的那张卡多忙 | 按 token 数分最坏慢 15% |
| 04 冻结模块放在哪 | 冻结参数占的显存 | T5 每卡 8.87 GiB 变成 1.35 GiB |
| 05 异构模型怎样切 | 流水线空闲；一个样本占几张卡 | VLM 空闲从三成降下来；视频 8 张卡算一个样本 |
| 06 扩散训练目标 | loss 的方差；EMA 多一份权重 | EMA 每卡 5.54 GiB，每步约 5 毫秒 |
| 07 评测与采样 | 训练停下来多久 | 每 1000 步停 192 秒，多 5% |
| 08 步数蒸馏的训练 | 前向次数、网络个数 | 一次学生更新 27–44 次前向；每卡多 23 GiB |

Table: 每一篇改账上的哪一项

## 章节结构与分章导读

### 先算账

**01 [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)**

> **训一张 1024² 的图，DiT 与编码器各算多少？换成 5 秒 720p 视频，哪一项涨得最多？VLM 第一阶段只训投影层，算量为什么还有六成？[^q1]**

先把一个训练步走一遍，看清三段各有哪些环节；再记三本账：算多少、放不放得下、要几秒。最关键的一条是：冻结的模块放在训练的模块前面还是后面，决定反向要不要穿过它。配套脚本可以算任意模型、分辨率、帧数和图像数。

### 第一段：数据

**02 [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)**

> **把 latent 与文本嵌入预先算好，每个样本的存储从多少变成多少？省下的是算力还是显存？哪些数据增强会因此做不了？[^q2]**

样本怎样存，解码放在 CPU 还是 GPU，加载进程要几个。然后算「预先算好」的三笔账：存储、算力、随机性，给出图像、视频、图文三类样本各自的选法。最后讲断点续训时怎样接着读。

**03 [《变长样本》](/variable-length-samples-bucketing-and-packing.html)**

> **一半样本纯文本，一半带三张图，按 token 数打成一样长之后，各卡差多少？怎样才能一样忙？[^q3]**

同一张照片在三个框架里会变成 256、4,080 或 2,040 个 token。裁剪、分桶、打包三种办法各丢掉什么，打包之后样本之间怎样隔开，以及按算量分给各卡的三种方案。

### 第二段：冻结编码

**04 [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)**

> **T5 有五种放法，各占多少显存、每步多花多少时间？torchtitan 为什么只把 T5 分片，不分 CLIP？[^q4]**

每卡一份、FSDP 分片、CPU offload、单独的编码集群、预先算好，各付一种代价。后半讲冻结在模型里面的情形：只训投影层、LoRA，哪些能省，哪些省不掉。

### 第三段：主干

**05 [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)**

> **VLM 用流水线训练时，视觉编码器放在第一段，空闲为什么停在三成？视频的一个样本为什么要切序列，而不是多加几段流水线？[^q5]**

LLM 的切法默认每层一样重、每批一样重、一个样本放得进一张卡。VLM 打破前两条，视频打破第三条。前半讲让视觉编码器离开第一段的四种方案，后半讲双向 attention 下怎样把一条序列切到多张卡。

**06 [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)**

> **给 12B 的 DiT 加 EMA，每卡多占多少，每步多花多久？放卡上、放 CPU，还是只在保存时算？[^q6]**

扩散训练多出三样东西：每个样本随机一个时间步，按概率把文本换成空的，再维护一份平均过的权重。三样都不加算量，但分别影响 batch 该多大、数据要多准备什么、显存和 checkpoint。

### 训好之后

**07 [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)**

> **每 1000 步验证一次，相当于多少步训练？要算一次 FID，在训练的卡上停多久，交给别的卡要几张？[^q7]**

验证 loss 看不出生成的图好不好，要真的生成。一张图要 100 次前向，所以评测怎样安排，就是一个推理任务怎样安排：停下训练来做、交给另一组卡、或者只算便宜的代理指标。

**08 [《步数蒸馏的训练》](/few-step-distillation-training-three-networks.html)**

> **蒸馏一个 4 步的学生，一次更新要走几次前向？多卡上多放两个网络，显存够不够？[^q8]**

训好的模型要几十步才能生成一张，常见的办法是再训一个 4 步的。它同时用三个网络：教师、学生和一个专门描述「学生现在画成什么样」的 fake。这一篇算清它们的前向次数和显存，以及多卡上容易卡死的地方。

### 落地

**09 [《三个框架的对照》](/multimodal-training-frameworks-compared.html)**

> **同一个训练步，三个框架各把编码器放在哪，并行能做到几维？各适合多大的任务？[^q9]**

同一个 FLUX 训练步在 Megatron-Bridge、torchtitan、diffusers 里各走一遍，再看 Hugging Face 的权重怎样进出，最后给出选型，以及 NeMo AutoModel、VeOmni 这两个同类框架。

**10 [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)**

> **GPU 利用率在 40% 到 90% 之间跳，怎样分清是数据跟不上，还是各卡忙闲不均？一份配置按什么顺序推出来？[^q10]**

七步推出一份配置，用两个案例各走一遍：Qwen3-VL-8B 在 8 张卡上 SFT，Wan2.1-14B 在 32 张卡上预训练。然后是五类症状先看什么，和一张按现象查的源码问题表。

**11 [《系列总结与通关自测》](/multimodal-training-infra-series-recap-and-self-test.html)**

不讲新内容。把十篇压成一张表，串起几条贯穿的线，再用计算题、综合题和面试题检查能不能连起来用。

## 动手与源码阅读

配套脚本在 [`ai-learning-labs`](https://github.com/arganzheng/ai-learning-labs) 的 `multimodal-training-infra/`，大多只用 Python 标准库，笔记本就能跑。有卡的话，再做最后一列：

| 篇 | 不用卡就能跑 | 有卡时量什么 |
|---|---|---|
| 01 | `multimodal_training_ledger.py`：三段的算量、显存、时间 | 一步的时间线，对到三段 |
| 02 | `measure_tcpu.py`：一个样本要多少 CPU 时间 | 现算与预先算好，两种管线的每步时间 |
| 03 | `pack_balance.py`：三种分法各慢多少 | 各卡计算时间的最大与最小 |
| 04 | `frozen_placement_ledger.py`：各种放法的显存与搬运 | 切换编码器放法，看显存峰值 |
| 05 | `vlm_pipeline_sim.py`：流水线的空闲 | 各段的时间线 |
| 06 | `diffusion_objective_ledger.py`：时间步分布、EMA 的账 | 开关 EMA，看显存与每步时间 |
| 07 | `eval_ledger.py`：评测折合几步训练、几张卡 | 同步与异步验证，训练停多久 |
| 08 | `distillation_ledger.py`：前向次数、三个网络的显存 | 两种更新各要多久 |
| 09 | — | 用 profiler 把同一步对到函数 |
| 10 | `config_ledger.py`、`triage_sim.py`：两个案例的账、三类故障的判别 | 人为制造三种故障，看能不能十分钟内定位 |

Table: 各篇的动手内容

读源码从这些目录开始：

| 项目 | 从哪里开始 |
|---|---|
| torchtitan | `torchtitan/models/flux/`：`model.py`（`preprocess_inputs`）、`trainer.py`（冻结编码器与分片）、`data.py`、`sharding.py`、`validator.py` |
| Megatron-Bridge | `src/megatron/bridge/` 下的 `recipes/{qwen_vl,flux,wan}/`、`models/qwen_vl/`、`diffusion/`；离线编码在 `examples/` 的 Wan 目录 |
| diffusers | `src/diffusers/training_utils.py`（EMA、时间步加权）、`examples/text_to_image/`、`examples/dreambooth/` |
| FastGen、FastVideo | 步数蒸馏的两份实现，入口见[《步数蒸馏的训练》](/few-step-distillation-training-three-networks.html) |

Table: 源码阅读的起点

## 前置要求与说明

### 前置要求

需要：

- **LLM 训练的基本机制**：数据并行、FSDP、张量并行、流水线并行、激活重算、混合精度、MFU，见[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)的前几篇；
- **Transformer 一层要算多少**：见[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)；
- **VLM 与扩散模型大致长什么样**：见算法地图的[《多模态》](/multimodal-from-vision-encoders-to-diffusion.html)系列。先读过推理系列的[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)更好，本系列沿用它的公式。

不需要：

- 训练过多模态或生成模型；
- 用过 Megatron-Bridge、torchtitan 或 diffusers 的训练脚本；
- 扩散模型的数学推导。

### 版本与硬件基线

全系列统一用这一组版本：

| 项目 | 版本 | 用在哪 |
|---|---|---|
| Megatron-Bridge | v0.8.0（2026-12-17，搭配 Megatron Core 0.21.0） | VLM、视频的多维并行，Energon 与打包 |
| torchtitan | v0.5.0（2026-12-22） | FLUX 预训练，编码器分片、验证、EMA |
| diffusers | v0.44.0（2026-12-29） | 微调脚本，EMA、latent 缓存 |
| FastGen、FastVideo | v0.2.0、v0.2.5 | 步数蒸馏 |
| PyTorch | v2.16.0 | 全系列 |

Table: 版本基线

- **为什么主要是前三家**：它们正好占住三种做法，Megatron 的多维切分、PyTorch 原生的切分、一个脚本。Megatron-Bridge 的独立仓库已转为只读，后续开发并入 Megatron-LM，但那边还没有带着它的正式版，FLUX 与 Wan 也还没搬过去。本系列用独立仓库的最后一个版本 v0.8.0，它的配方覆盖 FLUX、Wan 和 Qwen3-VL 235B，讲「多维切分怎样接到多模态模型上」仍是最完整的一份。新开项目可以看 NeMo AutoModel 与 VeOmni，训 VLM 还可以关注 Megatron-LM，见[《三个框架的对照》](/multimodal-training-frameworks-compared.html)；
- **硬件**：默认 H100 SXM，80 GB，BF16 峰值 989 TFLOPS；
- **数字的来源**：按公式估算，不是实测。用来判断量级和比例，不要当成承诺；
- **视频的例子用 Wan2.1-14B**，因为 Megatron-Bridge 的配方是它。Wan2.2-A14B 换成两个专家，每一步只用其中一个，单步的账相同，权重多一份。

## 最终目标

读完以后，遇到下面这些问题，应该能说出答案的方向，并知道回哪一篇查：

| 问题 | 去哪一篇 |
|---|---|
| 一个样本要算多少、占多少，时间花在哪一段？ | [01 负载画像](/multimodal-training-workload-anatomy-and-cost-ledger.html) |
| 解码放哪？latent 与文本嵌入要不要预先算好？ | [02 数据管线](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) |
| 样本有大有小，怎样组 batch，怎样让各卡一样忙？ | [03 变长样本](/variable-length-samples-bucketing-and-packing.html) |
| 冻结的编码器怎样放最省？ | [04 冻结模块放在哪](/frozen-encoders-placement-and-precompute.html) |
| 视觉编码器拖慢流水线、视频一个样本放不下，怎样切？ | [05 异构模型怎样切](/heterogeneous-model-parallelism-vlm-and-video-dit.html) |
| 时间步、CFG 置空、EMA 各花多少？ | [06 扩散训练目标](/diffusion-training-objective-system-costs.html) |
| 训练中怎样评测，又不拖慢训练？ | [07 评测与采样](/generative-model-evaluation-and-in-training-sampling.html) |
| 想要一个 4 步的模型，要多少卡、多久？ | [08 步数蒸馏的训练](/few-step-distillation-training-three-networks.html) |
| 选哪个框架？ | [09 三个框架的对照](/multimodal-training-frameworks-compared.html) |
| 配置怎么推？利用率低从哪查？ | [10 配置与排障](/multimodal-training-configuration-and-troubleshooting.html) |

Table: 十个问题和它们所在的篇

本系列和[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)合起来，是训练这条主线的两半：一半讲怎样把一个大模型切到很多卡，一半讲数据更重、样本不齐、模型里有一块不训练时，还要补什么。

[^q0]: 差别在算量之外的三处。第一，数据重：文本是 16 KiB 的整数，图像要解码缩放，视频解码后 214 MiB，数据常常比 GPU 慢。第二，样本有大有小：分辨率、时长、图像数都不同，打成一样长也不等于一样重。第三，模型里有不训练的编码器：只算前向，却占显存、要通信。视频一个样本不重算要 415 GiB 激活，只能把一条序列切到多张卡一起算。VLM 第一阶段训的投影层夹在视觉编码器和 LLM 之间，梯度要穿过整个 LLM 才能传到它，所以 LLM 的反向省不掉多少。
[^q1]: FLUX 1024² 的 DiT 前向 74.4 T，训练 223 T；T5 与 VAE 合计 9.7 T，占 4.2%。Wan 的 720p 81 帧有 75,600 个 token，训练 19.6 P，attention 那一项涨了约 315 倍。VLM 第一阶段 158 T，是全量 253 T 的 62%：视觉编码器在前，只算前向；LLM 在后，反向要穿过去。详见[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)。
[^q2]: 256² 时每个样本从约 105 KiB 变成 4.03 MiB，几乎全是文本嵌入，全集从 1.07 TiB 变成 42 TiB。稳定省下的是 T5 的约 9 GiB 显存和每步 0.44 秒；算力只在数据用一遍以上时才省。随机裁剪、翻转、VAE 采样会被固定下来。详见[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)。
[^q3]: 带图的一包 253 T，纯文本的一包 188 T，差 1.35 倍，差在视觉编码器和长样本的 attention。8 张卡每卡 4 包，最坏的分法慢 15%。装包仍按 token 数，因为它决定显存；分包按算量，或者只把图像重新分给各卡。详见[《变长样本》](/variable-length-samples-bucketing-and-packing.html)。
[^q4]: 每卡一份 8.87 GiB；FSDP 分片 1.35 GiB，时间不变；分片再放 CPU 只剩 0.25 GiB；单独的编码集群和预先算好，训练卡上都是零，每步快 12%，前者要另一组卡，后者要存储。CLIP 只有 0.12B 参数，分片每卡只省 0.2 GiB，不值得。详见[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)。
[^q5]: 流水线按最慢的一段走。每批带图时，第一段平均比别的段重一半，其余各段每拍都在等，加大 micro-batch 数也摊不掉。视频是单个样本太大：流水线切的是层，每段仍要装下整条序列，一步样本又少，空闲 27% 到 75%；切序列则每张卡只装一段，没有这种空闲。详见[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)。
[^q6]: 影子 44.3 GiB，和训练权重一样分片时每卡 5.54 GiB，每步约 5 到 11 毫秒，所以放卡上。整份放 CPU，每步来回搬约 1.9 秒。只在保存时算做不到，因为它是整条训练轨迹的加权平均。详见[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)。
[^q7]: 每卡生成 50 张图时，一次 192 秒，约 51 步训练，每 1000 步多 5%。FID-10K 要 7.3 GPU 时：8 张训练卡要停约 55 分钟；异步做，每 1000 步一次要 7 张卡，每 5000 步一次 1.4 张。详见[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)。
[^q8]: 更新 fake 相当于 5 次前向，更新学生 7 次；学生更新一次之间 fake 要更新好几次，合计 27 到 44 次，是普通训练一步的 7 到 11 倍。Wan2.1-14B 480p 在 8 张卡上，每卡从 43.6 涨到 66.9 GiB，80 GB 的卡放得下；再开 GAN 判别器就要 16 张。详见[《步数蒸馏的训练》](/few-step-distillation-training-three-networks.html)。
[^q9]: torchtitan 每步在训练卡上现算编码，并行有 FSDP、HSDP、CP，适合一张卡放得下前向反向的预训练。Megatron-Bridge 的扩散配方离线算好编码，TP、PP、CP、EP 可以组合，适合大的 VLM 和视频。diffusers 是一个脚本，只有数据并行，适合微调。详见[《三个框架的对照》](/multimodal-training-frameworks-compared.html)。
[^q10]: 等数据时各卡同时停，GPU 利用率真的掉；等最慢的卡时通信 kernel 在空转，利用率仍是 100%，掉的是真正在算的比例。所以利用率来回跳先查数据；再看各卡的计算时间，跟着图像数走就是负载不均，总是同一张卡就是慢卡。配置的顺序是：样本上限、单样本账、编码器放法、加载进程数、打包、并行、验证与随机种子。详见[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)。
