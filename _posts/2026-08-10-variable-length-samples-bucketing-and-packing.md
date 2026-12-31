---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（03）：变长样本——分桶、打包与负载均衡"
subtitle: "Variable-Length Samples: Bucketing, Packing and Load Balancing"
date: 2026-08-10
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文引用 torchtitan v0.5.0、Megatron-Bridge v0.8.0（锁定 Energon 7.4.1）与 diffusers v0.44.0，「只重分图像」一节引用 LoongForge v0.2.3。Megatron-Bridge 的独立仓库在 2026-12-21 转为只读，v0.8.0 是最后一个版本，后续开发并入 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)。带着它的 Megatron-LM 正式版还没有发布，FLUX 与 Wan 的代码也还没搬过去，所以本文仍用 v0.8.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

LLM 训练里，样本的形状不是问题：预训练把文档流切成一段段 4096 个 token，SFT 把长短不一的对话装进 4096 个位置的箱子，每条序列的 token 数相同，算量也相同，8 张卡各拿一条，同时算完、同时做梯度 all-reduce。

多模态与生成模型的训练样本没有这个性质。本文用两个例子贯穿：

1. **一张 1920×1080 的照片。**torchtitan 训练 FLUX 时把它裁成 256² 的方块，变成 256 个图像 token；diffusers 的分桶把它缩成 768×1360，变成 4080 个；Qwen3-VL 的处理器按原始分辨率处理，变成 2040 个。同一张图，三种做法差 16 倍；
2. **一个 Qwen3-VL-8B 的 batch。**8 张卡做数据并行，序列长度 4096，一半样本是 512 个 token 的纯文本对话，一半是「三张 1024² 的图加一段文字」，凑满约 4096 个 token。按 token 数打包，每条序列都是 4096 个 token，但带图的那条要多跑约 17 TFLOPs 的视觉编码器前向。

本文的核心问题是：

> **一个 VLM 的 batch 里一半是纯文本样本、一半是带三张 1024² 图的样本，按 token 数打成等长序列之后，各卡的视觉编码器算量差多少？怎样打包才能让各卡一样忙？[^q0] 同一张 1920×1080 的图，torchtitan 的 FLUX、diffusers 的分桶、Qwen3-VL 的处理器各把它变成多少个 token，不分桶的代价是什么？[^q1] 几条样本打进一条序列之后，attention 怎样不跨过样本边界？[^q2]**

> **LLM 训练里「token 数相同就是算量相同」；多模态训练里这句话不成立。token 数决定一条序列占多少显存，算量还取决于这些 token 怎么来的：经过了多少个视觉 patch、落在多长的一段 attention 里。打包按 token 数装，各卡的负载要按算量分。**

## 一、总览

本文先看形状不齐从哪来，再讲组 batch 的三种办法。它们对形状的要求一步步放宽：统一裁剪要求所有样本一个形状，分桶只要求一个 batch 里形状相同，打包则完全不要求，把不同形状的样本首尾相接拼进一条序列。打包之后要补两件事：attention 不能跨过样本边界，各卡的活要按算量而不是按 token 数分。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：从样本形状不齐到各卡一样忙
flowchart TB
    C2["<b>形状不齐从哪来（第二章）</b><br/>• 图像 256 到 4,096 个 token，视频到 75,600 个<br/>• VLM：图像数乘原始分辨率，0 到上万<br/>• 同一张照片，三个框架得到 256、4,080、2,040 个"]
    subgraph G1["组 batch 的三种办法：对形状的要求一步步放宽（第三至五章）"]
        direction TB
        C3["<b>统一裁成方块（第三章）</b><br/>• 全局一个形状：torchtitan 的 FLUX<br/>• 各卡等量，丢掉构图与宽高比"]
        C4["<b>分桶（第四章）</b><br/>• 一个 batch 内一个形状：diffusers 的 11 个桶<br/>• 桶越细，冷门桶越难凑满"]
        C5["<b>序列打包（第五章）</b><br/>• 不要求形状：FFD 按 token 数装箱<br/>• Qwen3-VL：攒箱时像素张量占内存<br/>• Wan：一包共用一个时间步"]
        C3 -- "想留住构图" --> C4
        C4 -- "形状多到没有两个相同" --> C5
    end
    C6["<b>样本边界与变长 attention（第六章）</b><br/>• cu_seqlens：attention 只在自己那一段里算<br/>• 视觉塔按图一套，Wan 的 cross-attention 另一套"]
    subgraph G2["token 数相同，算量不同（第七、八章）"]
        direction TB
        C7["<b>差多少，谁在等谁（第七章）</b><br/>• 一包的算量：token 数、各段平方和、各图 patch<br/>• 图像包是文本包的 1.35 倍，视频包差 1.8 倍<br/>• 8 卡例子：最慢的卡让一步多花 15%"]
        C8["<b>让各卡一样忙（第八章）</b><br/>• 先看在哪里同步：每个微批，还是一步末尾<br/>• 整包按算量分：LPT、torchtitan 的两个均衡器<br/>• 只重分图像：视觉编码前搬走，算完送回"]
        C7 -- "不均从哪来，就在哪里补" --> C8
    end
    C9["<b>三个框架的对照（第九章）</b><br/>• 各做到哪一步，缺的由谁补"]
    C2 -- "最省事的办法：全裁成一样" --> G1
    G1 -- "拼在一起的样本要隔开" --> C6
    C6 -- "隔开之后，每段长短不同" --> G2
    G2 -- "各框架做到哪一步" --> C9
    classDef src fill:#fff3e0,stroke:#b45309;
    classDef ways fill:#e3f2fd,stroke:#1565c0;
    classDef after fill:#e8f5e9,stroke:#2e7d32;
    classDef cmp fill:#f5f5f5,stroke:#616161;
    class C2 src;
    class C3,C4,C5 ways;
    class C6,C7,C8 after;
    class C9 cmp;
```

**说明**：

- **形状不齐从哪来**：三类样本的 token 数与单样本算量，同样是一个样本，算量能差上百倍（[第二章](#二形状不齐从哪来三类样本的-token-数与算量)）。
- **统一裁成方块**：把所有样本裁到同一个形状，代价是构图与宽高比（[第三章](#三统一裁成方块torchtitan-flux-的做法与代价)）。
- **分桶**：只要求桶内形状一致，桶越细越难凑满（[第四章](#四分桶按宽高比分辨率时长分组)）。
- **序列打包**：不要求形状一致，把不同形状的样本拼进一条序列（[第五章](#五序列打包把不同形状拼进一条序列)）。
- **样本边界与变长 attention**：拼完之后，attention 不能跨过样本边界（[第六章](#六样本边界与变长-attention)）。
- **差多少，谁在等谁**：token 数相同的包，算量差多少，一步要多花多久（[第七章](#七token-数相同算量差多少)）。
- **让各卡一样忙**：按算量均衡的三种方案与现成实现（[第八章](#八让各卡一样忙按算量均衡)）。
- **三个框架的对照**：torchtitan、Megatron-Bridge、diffusers 各做到哪一步（[第九章](#九三个框架的对照)）。

和 LLM 训练相比，这一段变了什么：

| 环节 | LLM 训练 | 多模态 / 生成模型训练 |
|---|---|---|
| 一个样本的 token 数 | 由文本长度决定，打包后每条序列等长 | 由分辨率、时长、图像数决定：图像 256 到 4096，视频 1,560 到 75,600，VLM 一条样本的图像 token 从 0 到上万 |
| 组 batch | 打包成定长序列 | 统一裁剪、分桶，或打包 |
| 序列里的边界 | 文档边界，一套累计长度数组（`cu_seqlens`） | 语言模型一套、视觉编码器按图一套；DiT 的 self-attention 与 cross-attention 各一套 |
| 一条序列的算量 | 只看 token 数（attention 看各段长度） | 还要加上视觉编码器的 patch 数与各图的 attention |
| 各卡均衡 | 每卡同样多的序列就够 | 每卡同样多的 token 不够，要按算量分 |

Table: 变长样本这一段，LLM 训练与多模态训练的差别

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 形状不齐从哪来 | 图像：分辨率与宽高比<br/>视频：分辨率与时长<br/>VLM：图像数与原始分辨率<br/>同一张照片的三种结局 |
| 三 | 统一裁成方块 | `_process_cc12m_image`<br/>裁掉了什么<br/>换来了什么 |
| 四 | 分桶 | 等像素预算的桶<br/>样本进桶与组 batch<br/>桶与各卡负载<br/>桶分得越细凑得越慢 |
| 五 | 序列打包 | LLM 里的打包<br/>Energon 在线打包的四步<br/>FFD 装箱<br/>Qwen3-VL 的打包<br/>Wan 的打包<br/>打包省了什么、多了什么 |
| 六 | 样本边界与变长 attention | `cu_seqlens` 与 THD 布局<br/>拼包的代码<br/>变长 attention 省下的算量<br/>视觉塔的另一套边界<br/>DiT 的两套边界 |
| 七 | token 数相同，算量差多少 | 一包的算量<br/>视频的同一问题<br/>8 卡上差多少 |
| 八 | 让各卡一样忙 | 在哪里同步<br/>现有实现按什么均衡<br/>方案一：整包按算量重分<br/>torchtitan 的两个均衡器<br/>方案二：装包时把算量当约束<br/>方案三：只重分图像<br/>几种分法的比较 |
| 九 | 三个框架的对照 | |
| 十 | 本文小结 | |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、形状不齐从哪来：三类样本的 token 数与算量

LLM 的一个样本有多长，看文本有多长；多模态样本有多长，看像素有多少。本章把三类样本的 token 数和单样本算量算出来，数字都按[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的公式估算。

### 1. 图像：分辨率与宽高比

FLUX 的 VAE 把边长压缩 8 倍，DiT 再按 2×2 打 patch，所以一张 $$H \times W$$ 的图是

$$
N_\text{img} = \frac{H}{16} \cdot \frac{W}{16}
$$

个图像 token。256² 是 256 个，512² 是 1024 个，1024² 是 4096 个。token 数随面积增长，attention 那一项再随 token 数平方增长：1024² 的一次 DiT 前向约 74 TFLOPs，其中 attention 约两成。

分辨率之外还有宽高比。一个按 1024² 训练的配方，遇到 1920×1080 的照片，要么裁成方块，要么换一个「面积差不多、形状是 16:9」的目标尺寸。后者就是分桶（第四章）。

### 2. 视频：分辨率与时长

Wan2.1 的 VAE 空间压缩 8 倍、时间压缩 4 倍（81 帧 → 21 个 latent 帧），DiT 的 patch 是 1×2×2，所以 token 数是

$$
N = \left(1 + \frac{F - 1}{4}\right) \cdot \frac{H}{16} \cdot \frac{W}{16}
$$

Wan2.1-14B 一次前向的算量（文本 512 个 token，按公式估算）：

| 样本 | latent 形状（帧 × 高 × 宽） | token 数 | 一次前向 | attention 占比 |
|---|---|---:|---:|---:|
| 480p 单帧（480×832） | 1 × 30 × 52 | 1,560 | 0.040 PFLOPs | 5% |
| 720p 单帧（720×1280） | 1 × 45 × 80 | 3,600 | 0.098 PFLOPs | 11% |
| 480p 41 帧 | 11 × 30 × 52 | 17,160 | 0.66 PFLOPs | 37% |
| 480p 81 帧 | 21 × 30 × 52 | 32,760 | 1.68 PFLOPs | 52% |
| 720p 41 帧 | 11 × 45 × 80 | 39,600 | 2.25 PFLOPs | 57% |
| 720p 81 帧 | 21 × 45 × 80 | 75,600 | 6.52 PFLOPs | 72% |

Table: Wan2.1-14B 不同分辨率与时长的样本：token 数与一次前向的算量

**说明**：

- 图像与视频混合训练时，同一个数据集里最小的样本和最大的样本差 48 倍的 token、163 倍的算量；
- token 数翻倍，算量不止翻倍：480p 81 帧的 token 数是 41 帧的 1.9 倍，算量是 2.5 倍，因为 attention 那一项是平方。**token 数不是算量的好代理，视频尤其如此。**

### 3. VLM：图像数与原始分辨率

Qwen3-VL 的视觉编码器按图像的原始分辨率切 patch：patch 边长 16，切完后每 2×2 个 patch 合并成一个送进语言模型的 token。处理器先把图缩放到长宽都是 32 的倍数、总像素落在一个区间里，规则可以写成：

```python title="Qwen3-VL 处理器的缩放规则（按 Hugging Face 处理器 smart_resize 手写的简化版，省略了宽高比上限检查）"
def smart_resize(h, w, factor=32, min_px=65536, max_px=16777216):
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_px:                      # 太大：按面积比例缩小
        beta = (h * w / max_px) ** 0.5
        hb = floor(h / beta / factor) * factor
        wb = floor(w / beta / factor) * factor
    elif hb * wb < min_px:                    # 太小：按面积比例放大
        beta = (min_px / (h * w)) ** 0.5
        hb = ceil(h * beta / factor) * factor
        wb = ceil(w * beta / factor) * factor
    return hb, wb                             # token 数 = (hb/32) * (wb/32)
```

拿一张 1024² 的图、上限 1,003,520 像素（Megatron-Bridge 的默认值）走一遍：

1. 1024 已经是 32 的倍数，`hb = wb = 1024`，面积 1,048,576 超过上限，走「太大」的分支；
2. $$\beta = \sqrt{1024^2 / 1003520} = 1.022$$；
3. $$1024 / 1.022 / 32 = 31.3$$，向下取整得 31，边长 $$31 \times 32 = 992$$；
4. token 数 $$31 \times 31 = 961$$，patch 数是它的 4 倍，3,844。

`min_px` 与 `max_px` 取 Qwen3-VL-8B 的 `preprocessor_config.json` 里的默认值（256² 到 4096²），一张图因此是 64 到 16,384 个 token。视觉编码器在**合并前**的 patch 上计算，patch 数是 token 数的 4 倍；它的 27 层在每张图内部做全注意力，attention 一项随一张图的 patch 数平方增长。按公式估算：

| 图像 | patch 数 | 进语言模型的 token 数 | 视觉编码器前向 | 其中 attention |
|---|---:|---:|---:|---:|
| 512² | 1,024 | 256 | 1.06 TFLOPs | 0.13 TFLOPs |
| 1024² | 4,096 | 1,024 | 5.80 TFLOPs | 2.09 TFLOPs |
| 1920×1080（缩放到 1088×1920） | 8,160 | 2,040 | 15.7 TFLOPs | 8.3 TFLOPs |
| 2048² | 16,384 | 4,096 | 48.2 TFLOPs | 33.4 TFLOPs |

Table: Qwen3-VL-8B 视觉编码器的 patch 数、token 数与前向算量（含 merger）

**分辨率翻倍，token 数翻四倍，视觉编码器的算量翻八倍多（1024² → 2048²：5.8 → 48.2 TFLOPs）。**

Megatron-Bridge 的 Energon 数据路径会收紧这个区间：`QwenVLTaskEncoder` 默认 `min_pixels=200704`、`max_pixels=1003520`，1024² 和 2048² 都缩到上面算出的 992²，961 个 token。配方里改这两个值，就是在改每张图的 token 上限，也就是在改一个样本的最大算量。

一条 VLM 样本可以有 0 到 10 张图（`max_num_images=10`），视觉 token 合计不超过 16,384（`max_visual_tokens=16384`），超了就整条跳过。所以同一个数据集里，一条 512 token 的纯文本对话和一条带三张 1024² 图的样本并存：前者全量训练约 23.5 TFLOPs，后者约 253 TFLOPs（第七章算），**差近 11 倍**。

### 4. 同一张照片的三种结局

把开头那张 1920×1080 的照片放进三个框架：

![同一张 1920×1080 照片在 torchtitan 统一裁剪、diffusers 分桶、Qwen3-VL 原始分辨率三种做法下的尺寸与 token 数](/img/in-post/variable-length-samples-bucketing-and-packing-three-paths.svg)

**说明**：

- **统一裁剪**（torchtitan 的 FLUX，第三章）：短边缩到 256，长边随机裁一段，只留下宽度的 56%，256 个 token。batch 里所有样本形状相同；
- **分桶**（diffusers 的训练脚本，第四章）：找到 16:9 的桶 768×1360，缩放后只裁掉几个像素，4080 个 token。同一个 batch 里形状相同，不同 batch 之间形状不同；
- **原始分辨率**（Qwen3-VL，第五章打包）：缩放到 1088×1920，2040 个 token。没有两个样本形状必然相同，只能把它们拼进一条序列。

还有第四种做法：每个 micro-batch 只放一个样本，形状不同也不需要拼。Megatron-Bridge 的 FLUX 配方就是这样（`micro_batch_size = 1`，数据准备脚本默认保持宽高比、缩到 1024 以内），代价是一次矩阵乘只处理一个样本的 token，小图喂不满 GPU；而且各卡分到的样本大小不同，负载不均的问题原样留着。

| 做法 | 对形状的要求 | 谁在用 | 解决了什么 | 没解决什么 |
|---|---|---|---|---|
| 统一裁剪 | 全局一个形状 | torchtitan FLUX（256²） | 直接拼张量<br/>各卡等量 | 丢构图<br/>只见过方图 |
| 分桶 | 一个 batch 内一个形状 | diffusers 的 DreamBooth / LoRA 脚本 | 保留构图<br/>同档内各卡近似等量 | 桶多了凑不满<br/>多分辨率档之间不等量 |
| 每个 micro-batch 一个样本 | 无 | Megatron-Bridge FLUX 配方 | 不用拼 | 小样本喂不满 GPU<br/>各卡不等量 |
| 打包 | 无 | Megatron-Bridge 的 Qwen3-VL 与 Wan 配方 | 没有 padding<br/>形状任意 | 要变长 attention<br/>token 等量不等于算量等量 |

Table: 处理形状不齐的四种做法

### 5. 小结

1. 图像样本的 token 数随面积、视频再乘时长、VLM 再乘图像数；算量里的 attention 项随 token 数平方增长，视觉编码器的 attention 随每张图的 patch 数平方增长。
2. 同一个数据集里，样本之间差几倍到上百倍的算量。**组 batch 的办法决定了这些差异是被裁掉、被分组，还是被拼进同一条序列。**

## 三、统一裁成方块：torchtitan FLUX 的做法与代价

### 1. `_process_cc12m_image`

torchtitan 的 FLUX 训练读 CC12M 的 WebDataset 分片，每个样本在 CPU 上的数据加载器里经过 `_process_cc12m_image`。[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第三章逐行讲过这个函数，与形状有关的是三步：

1. 宽或高小于 `output_size`（默认 256）的图返回 `None`，整个样本跳过；
2. 短边缩放到 256，长边按比例缩放（`math.ceil`）；
3. 在长边方向用 `rng.integers` 随机取一个起点，裁出 256²。同一张图每个 epoch 裁到的位置不同，相当于随机裁剪的数据增强。

之后每个样本都是 `[3, 256, 256]` 的 float32 张量，组 batch 时直接 `torch.stack` 成 `[B, 3, 256, 256]`。

### 2. 裁掉了什么

**1、构图。**1920×1080 的照片缩成 455×256（`ceil` 后 456），只留 256 列，44% 的宽度被裁掉；9:16 的竖图同理丢掉 44% 的高度。描述里写着「左边一个人、右边一条狗」的图，裁完可能只剩狗，文本与图像对不上，模型学到的是噪声。

**2、宽高比。**模型训练时只见过方图，推理时要生成 16:9 的图，位置编码要外推到没见过的宽度，构图也没学过。FLUX.1-dev 本身支持多宽高比，是因为它的预训练用了多宽高比数据；用 torchtitan 的默认配置从头训，得到的是一个只会画方图的模型。

**3、低分辨率样本。**短边小于 256 的图整条丢掉；配方改成 1024² 训练时，短边小于 1024 的图都丢，丢多少取决于数据集的分辨率分布。

### 3. 换来了什么

**1、拼张量只要一行 `torch.stack`**，不需要 padding。DiT 的输入是规整的 `[B, 256, 3072]`，attention 本可以走定长路径；torchtitan 为了与其他模型共用接口，仍走变长 attention，把每个样本当作一段。各段等长，算量与定长路径相同。

**2、各卡等量。**每张卡的每个样本都是 256 个图像 token 加 512 个文本 token，8 张卡同时算完，梯度同步时没有谁等谁。

**3、数据加载简单。**裁剪在 CPU 上做，每个样本的解码与缩放时间差不多，按[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)的方法算出的数据加载进程数也比较稳。

torchtitan 的 FLUX 是一个讲清机制的参考实现，256² 方块训练的目标是让账简单；拿它做正式预训练，第一件要改的就是这里。

### 4. 小结

统一裁剪用构图、宽高比与一部分数据，换来规整的张量和各卡等量的负载。它适合定分辨率的微调和教学用的配方，不适合要支持多宽高比的预训练。

## 四、分桶：按宽高比、分辨率、时长分组

> **桶分得越细，每个桶的形状越贴近原图，为什么训练反而可能变慢？[^q3]**

分桶放宽了统一裁剪的要求：不要求所有样本形状相同，只要求**同一个 batch 里**形状相同。每个桶是一个目标尺寸，样本进离它最近的桶，缩放后只裁掉很少的边，然后从同一个桶里取样本组 batch。

### 1. 等像素预算的桶

diffusers v0.44.0 的 `training_utils.py` 给出了一组桶的生成规则：

```python title="src/diffusers/training_utils.py：generate_aspect_ratio_buckets（v0.44.0，节选）"
_DEFAULT_BUCKET_ASPECT_RATIOS = [  # (宽, 高)
    (1, 1), (4, 5), (5, 4), (2, 3), (3, 2), (3, 4),
    (4, 3), (9, 16), (16, 9), (1, 2), (2, 1),
]

def generate_aspect_ratio_buckets(resolution, divisibility=16, base_resolutions=None):
    # !ref budget
    target_pixels = resolution * resolution
    ...
    for rw, rh in aspect_ratios:
        aspect = rw / rh
        h = (target_pixels / aspect) ** 0.5
        w = h * aspect
        # !ref round +1
        h = max(divisibility, round(h / divisibility) * divisibility)
        w = max(divisibility, round(w / divisibility) * divisibility)
        if (h, w) not in seen:
            seen.add((h, w))
            buckets.append((h, w))
    return buckets
```

**说明**：

- 每个桶的[像素预算都是 `resolution²`](#budget)，只是形状不同；
- 边长[取 16 的倍数](#round)：FLUX 的 VAE 压 8 倍、DiT 再打 2×2 的 patch，16 的倍数保证 latent 能整除切成 patch。

`resolution=1024` 时生成 11 个桶：

| 宽高比（宽:高） | 桶（高 × 宽） | 像素 | FLUX 图像 token 数 |
|---|---|---:|---:|
| 1:1 | 1024 × 1024 | 1,048,576 | 4,096 |
| 4:5 / 5:4 | 1152 × 912 / 912 × 1152 | 1,050,624 | 4,104 |
| 3:4 / 4:3 | 1184 × 880 / 880 × 1184 | 1,041,920 | 4,070 |
| 2:3 / 3:2 | 1248 × 832 / 832 × 1248 | 1,038,336 | 4,056 |
| 9:16 / 16:9 | 1360 × 768 / 768 × 1360 | 1,044,480 | 4,080 |
| 1:2 / 2:1 | 1456 × 720 / 720 × 1456 | 1,048,320 | 4,095 |

Table: diffusers 在 resolution = 1024 时生成的 11 个宽高比桶

**11 个桶的 token 数都在 4,056 到 4,104 之间，相差不到 1.2%。**这是等像素预算的直接结果，第 3 节会用到。

### 2. 样本进桶与组 batch

样本进哪个桶由 `find_nearest_bucket` 决定，度量是 $$\lvert h \cdot w_b - w \cdot h_b \rvert$$，即比较宽高比（交叉相乘避免除法）。1920×1080 的照片：16:9 的桶 768×1360 的度量是 $$\lvert 1080 \times 1360 - 1920 \times 768 \rvert = 5{,}760$$，最小，进这个桶。缩放到覆盖 768×1360（1365×768），再裁掉宽度方向的 5 列。

组 batch 的是训练脚本里的 `BucketBatchSampler`：

```python title="examples/dreambooth/train_dreambooth_lora_flux_kontext.py：BucketBatchSampler（v0.44.0，节选）"
class BucketBatchSampler(BatchSampler):
    def __init__(self, dataset, batch_size, drop_last=False):
        # !ref group +3
        self.bucket_indices = [[] for _ in range(len(self.dataset.buckets))]
        for idx, (_, bucket_idx) in enumerate(self.dataset.pixel_values):
            self.bucket_indices[bucket_idx].append(idx)
        self.batches = []
        for indices_in_bucket in self.bucket_indices:
            random.shuffle(indices_in_bucket)
            for i in range(0, len(indices_in_bucket), self.batch_size):
                batch = indices_in_bucket[i : i + self.batch_size]
                # !ref drop +1
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                self.batches.append(batch)

    def __iter__(self):
        # !ref order
        random.shuffle(self.batches)
        for batch in self.batches:
            yield batch
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：BucketBatchSampler 组 batch 的过程：样本按桶分组，桶内打乱切 batch，再打乱 batch 的顺序
flowchart TB
    S["<b>数据集里的每个样本</b><br/>• 原图的高、宽<br/>• find_nearest_bucket：比较 h × w_b 与 w × h_b，取最接近的桶"]
    G["<b>按桶分组</b><br/>bucket_indices：每个桶一个样本下标列表"]
    B["<b>桶内打乱，切成 batch</b><br/>• 每 batch_size 个一组<br/>• drop_last 时丢掉每个桶不满一个 batch 的尾巴"]
    O["<b>打乱所有 batch 的顺序</b><br/>相邻两步来自不同的桶，不会连续几百步都是方图"]
    T["<b>训练一步</b><br/>一个 batch 的张量形状相同，直接 torch.stack"]
    S -- "桶号" --> G
    G -- "每个桶各自" --> B
    B -- "汇总成一个列表" --> O
    O -- "依次取出" --> T
```

用 12 个样本、3 个桶、batch 大小 2 走一遍：

![12 个样本怎样分桶、组成 batch](/img/in-post/variable-length-samples-bucketing-and-packing-buckets.svg)

**说明**：

- [按桶分组](#group)之后，每个桶各自打乱、切成 batch，一个 batch 的样本来自同一个桶，所以形状相同；
- [`drop_last` 打开时](#drop)，每个桶最后不满一个 batch 的样本这个 epoch 不用；
- [batch 的顺序最后再打乱一次](#order)，所以训练看到的桶序列是随机的，不会连续几百步都是方图。

这是 DreamBooth 一类小数据集的写法：数据集在内存里，开训前就把所有样本分好桶。流式读 WebDataset 时做不到「先看完全部样本」，要在数据加载进程里给每个桶各开一个缓冲区，哪个桶先凑满一个 batch 就先吐哪个。

### 3. 桶与各卡负载

数据并行时，各卡各自从 sampler 拿 batch，同一步里 0 号卡可能拿到 16:9 的桶，1 号卡拿到 1:1 的桶。**因为 11 个桶的 token 数相差不到 1.2%，各卡这一步的算量也只差这么多。**等像素预算的桶同时解决了两件事：保留构图，以及不同形状之间的负载均衡。

这个性质只在同一个分辨率档内成立。换成下面两种分桶，桶之间的 token 数就不再相近：

1. **多分辨率档**：预训练常从 256² 开始，再加 512²、1024²。256² 的桶 256 个 token，1024² 的桶 4096 个，差 16 倍；
2. **视频的时长档**：480p 的 41 帧与 81 帧，token 数差 1.9 倍，算量差 2.5 倍（第二章的表）。

这时要让**同一步里所有卡取同一档**（宽高比可以不同，分辨率与时长要相同），或者让每张卡的 batch 大小与档位成反比（低分辨率档每卡 16 张，高分辨率档每卡 1 张），使每步每卡的 token 数接近。后一种是常见做法，但 token 数接近不等于算量接近：视频的 attention 是平方项，按 token 数配平的两档，算量仍差约 27%（480p 41 帧 × 2 条：34,320 个 token、1.32 PFLOPs；480p 81 帧 × 1 条：32,760 个 token、1.68 PFLOPs）。

### 4. 桶分得越细凑得越慢

每个桶要攒够一个 batch 才能吐出来。流式读取时，数据加载进程要为每个桶各留一个缓冲区：

$$
\text{缓冲的样本数} \approx K \times B
$$

其中 $$K$$ 是桶数，$$B$$ 是每卡的 batch 大小。11 个桶、每卡 32 张，最多要缓冲约 350 个解码好的样本。图像样本缩放后几 MiB，还撑得住；视频按「3 个分辨率 × 4 个时长 × 3 个宽高比」分成 36 个桶，每卡每桶 1 条，就要缓冲 36 条解码后的视频，一段 81 帧 720p 解码后约 214 MiB（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)的数），合计约 7.5 GiB，每个数据加载进程一份。

桶越细还有两个代价：

1. **冷门桶凑不满。**1:2 的竖图可能只占 1%，按 batch 32 算，平均要读 3,200 个样本才凑满一个 1:2 的 batch；这期间它的样本一直占着内存。打开 `drop_last` 时，每个桶每个 epoch 最多丢 $$B-1$$ 个样本；
2. **相邻步的形状来回变**：编译过的模型（`torch.compile`、CUDA graph）对每个形状各编一次，桶数就是要编译、要缓存的图的个数。

**分桶是在「贴近原图」和「凑满一个 batch 的等待」之间取舍**：桶太少，裁掉的边多；桶太多，缓冲区大、冷门桶凑不满。当样本形状多到没有哪两个相同时（Qwen3-VL 的原始分辨率），桶就分不下去了，只能换成打包。

### 5. 小结

1. 分桶只要求一个 batch 内形状相同；diffusers 的桶是等像素预算的 11 个宽高比，token 数相差不到 1.2%，所以各卡拿到不同的桶也近似等量。
2. 多分辨率档、多时长档之间 token 数相差十几倍，要让同一步各卡同档，或按档调整 batch 大小；后者配平了 token 数，视频的算量仍差近三成。
3. 桶数乘以 batch 大小是缓冲区的大小，视频分桶时它是数据加载进程的内存瓶颈。

## 五、序列打包：把不同形状拼进一条序列

> **Wan 把多条视频打成一包，一包里的样本是不是各自采一个时间步？[^q4]**

### 1. LLM 里的打包

LLM 训练已经有两种打包（[《大规模训练工程》的《训练数据管线》](/training-data-pipeline-sample-to-token.html#四打包与-mask)第四章讲过）：

- 预训练把文档流切成定长段，样本天然跨文档，用 EOD token 与 `--reset-attention-mask` 决定 attention 能不能跨文档；
- SFT 把对话装箱：长度 6、13、5 的三条对话首尾相接，成为一条 24 个 token 的序列，再用累计长度数组 `cu_seqlens = [0, 6, 19, 24]` 记下每条从哪到哪。构造 `PackedSeqParams(qkv_format="thd")` 交给 Transformer Engine 的变长 attention，它只在每一段里面算（`thd` 是这种布局的名字，第六章讲）。

多模态训练沿用的是第二种：**样本是一个整体，不能切断**（切断一张图的 token 没有意义，切断一条视频就破坏了它的时空结构），所以要装箱而不是切段。和 SFT 相比多了三件事：

1. 一个样本的长度要先跑一遍处理器才知道（图像 token 数由缩放结果决定）；
2. 装进同一包的样本，除了 token 序列，还要带上各自的图像张量或 latent；
3. 包里的边界除了给语言模型的 attention 用，还要给视觉编码器、给 cross-attention 用（第六章）。

### 2. Energon 在线打包的四步

Megatron-Bridge 的多模态数据都用 Megatron Energon 加载（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)讲读取），打包也做在 Energon 里：任务编码器（task encoder）实现四个钩子，Energon 在每个数据加载进程里调用它们。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Energon 在线打包的四步：逐样本编码、攒满缓冲区、装箱、把一箱拼成一条 THD 序列
flowchart TB
    E["<b>encode_sample</b><br/>• Qwen3-VL：跑处理器，得到展开图像 token 后的确切长度<br/>• Wan：读预先算好的 latent，patchify，算 seq_len_q"]
    BUF["<b>候选缓冲区</b><br/>每个数据加载进程攒 packing_buffer_size 个编码好的样本"]
    SEL["<b>select_samples_to_pack</b><br/>first_fit_decreasing：按长度装进容量为 seq_length 的箱子"]
    PK["<b>pack_selected_samples</b><br/>• 一箱样本合成一个对象<br/>• 记下各样本的键（restore key），断点续训时按键重读"]
    BAT["<b>batch</b><br/>• 一箱 = 一条 THD 序列，物理 micro_batch_size = 1<br/>• 拼 token、拼图像张量，算 cu_seqlens"]
    STEP["<b>训练步</b><br/>构造 PackedSeqParams，交给 attention"]
    E -- "一个个样本" --> BUF
    BUF -- "满了" --> SEL
    SEL -- "若干箱" --> PK
    PK -- "每箱" --> BAT
    BAT -- "一个 micro-batch" --> STEP
```

**说明**：

- `packing_buffer_size` 是**每个数据加载进程**的候选样本数，不是字节数，也不是包的长度；缓冲区越大，装箱的选择越多、箱子越满，占的内存也越多；
- 装箱只在一个数据加载进程的缓冲区里做，**不跨进程、不跨卡**：各卡的包是各卡自己装的，第七章的负载均衡问题由此而来；
- 一箱就是一个 micro-batch，`micro_batch_size` 必须是 1；`global_batch_size` 数的是箱子，不是原始样本，所以**一步训练里的样本数随装箱结果变化**，loss 要按 token 平均（`calculate_per_token_loss=True`），否则包里样本多的那一步被低估。

### 3. FFD 装箱

装箱用的是与 LLM 离线 SFT 打包共用的 `first_fit_decreasing`：

```python title="src/megatron/bridge/data/packing/algorithms.py：first_fit 与 first_fit_decreasing（Megatron-Bridge v0.8.0，节选）"
def first_fit(seqlens, pack_size, *, item_lengths=None):
    lengths = seqlens if item_lengths is None else item_lengths
    tree = _SegmentTree(len(seqlens))   # 每个箱子的剩余容量，求区间最大值
    res, remaining = [], []
    for item, length in zip(seqlens, lengths):
        # !ref query
        first_bin = tree.query_first_fit(length)
        if first_bin == -1 or first_bin >= len(res):
            new_idx = len(res)
            res.append([item])
            # !ref newbin
            remaining.append(pack_size - length)
            tree.update(new_idx, remaining[new_idx])
        else:
            res[first_bin].append(item)
            remaining[first_bin] -= length
            tree.update(first_bin, remaining[first_bin])
    return res

def first_fit_decreasing(seqlens, pack_size, *, item_lengths=None):
    # !ref sort +1
    order = sorted(range(len(seqlens)), key=lambda i: item_lengths[i], reverse=True)
    sorted_items = [seqlens[i] for i in order]
    sorted_lengths = [item_lengths[i] for i in order]
    return first_fit(sorted_items, pack_size, item_lengths=sorted_lengths)
```

**说明**：

- FFD（First-Fit Decreasing，降序首次适应）[先按长度从长到短排](#sort)，再逐个放进**第一个**放得下的箱子；
- [「第一个放得下的箱子」](#query)用一棵线段树查：树上每个节点存子区间里箱子剩余容量的最大值，从根往左找第一个剩余容量够的叶子，每次 $$O(\log n)$$，整个装箱 $$O(n \log n)$$；
- 一个都放不下时[开新箱子](#newbin)，剩余容量是 `pack_size - length`，**样本比箱子还长时这个值是负的**：超长样本自成一箱，不截断。Wan 的任务编码器靠这一点让 75,600 个 token 的 720p 视频也能过（它自己占一包）；Qwen3-VL 的任务编码器则在 `encode_sample` 里检查，对齐后长度超过 `seq_length` 直接抛 `ValueError`。

用开头的 VLM 例子装一次。一个数据加载进程的缓冲区里有 8 个样本（`packing_buffer_size=8`，`seq_length=4096`）：

![一个缓冲区的 8 个 Qwen3-VL 样本经 FFD 装成 3 箱：各箱的 token 数与视觉 patch 数](/img/in-post/variable-length-samples-bucketing-and-packing-ffd-bins.svg)

**说明**：

- 8 个样本装成 3 箱，箱子的占用率合计 $$11{,}214 / (3 \times 4096) = 91\%$$；不打包而是每个样本 pad 到 4096，是 8 条序列、占用率 34%；
- **前两箱的 token 数几乎一样（4,072 与 4,080），视觉 patch 数却是 12,288 与 8,192**，第三箱 3,062 个 token、4,096 个 patch。装箱只看 token 数，第七章会把这一列换成算量。

{% include anim.html name="variable-length-samples-bucketing-and-packing-ffd-tree-steps" title="同一缓冲区的 8 个样本经 first_fit_decreasing 装箱的逐步演示：降序排好后逐个用线段树查第一个放得下的箱子（文中原数字，seq_length = 4096）" %}

### 4. Qwen3-VL 的打包

`QwenVLTaskEncoder.encode_sample` 在打开 Energon 打包时，在数据加载进程里就把处理器完整跑一遍：

```python title="src/megatron/bridge/models/qwen_vl/data/energon.py：QwenVLTaskEncoder.encode_sample 的打包分支（Megatron-Bridge v0.8.0，节选）"
if self.enable_energon_packing:
    # !ref prep +6
    prepared_sequence = prepare_qwen_vl_sequence(
        example,
        self.image_processor,
        min_pixels=self.min_pixels,
        max_pixels=self.max_pixels,
        require_assistant_matches=True,
    )
    if self.max_visual_tokens is not None:
        ...  # 视觉 token 合计超过 max_visual_tokens：raise SkipSample()
    # !ref align
    packing_length = _aligned_sequence_length(
        prepared_sequence, self.in_batch_packing_pad_to_multiple_of
    )
    if packing_length > self.seq_length:
        raise ValueError(...)
```

**说明**：

- [`prepare_qwen_vl_sequence`](#prep) 套用对话模板、缩放图像、切 patch，返回一个 `QwenVLPreparedSequence`：`row` 里是展开图像占位符之后的 `input_ids`、`labels`、`loss_mask`、`position_ids`，`visual_values` 里是 `pixel_values` 与 `image_grid_thw`。**样本的长度要到这一步才知道**，所以装箱只能在线做，在处理器之后；
- 装箱用的长度是[对齐后的长度](#align)：开上下文并行（CP，context parallelism）或序列并行时，每个样本要 pad 到某个倍数，Megatron-Bridge 的规则是 $$\operatorname{lcm}(2 \cdot CP,\ CP \cdot TP)$$（后一项只在开序列并行时有）；
- 代价在内存：编码好的样本带着 `pixel_values` 留在缓冲区里，直到它所在的箱子被吐出去。一张 1024² 的图是 4,096 个 patch × 1,536 维（3 通道 × 2 帧 × 16 × 16）的 float32，24 MiB；三张图的样本 72 MiB。Megatron-Bridge 的教程建议 `packing_buffer_size` 从 16 开始试，并盯住数据加载进程的常驻内存（RSS），原因就在这里。

### 5. Wan 的打包

#### 5.1 一个样本里装什么

Wan 的数据是离线算好的：每个样本是一个 VAE latent（`.pth`）、一段 UMT5 文本嵌入（`.pickle`）和一段元数据（`.json`）。`WanTaskEncoder.encode_sample` 不做解码，只做三件事：

1. 把 latent 按 1×2×2 patchify 成 `[seq_len_q, 64]`；
2. 把文本嵌入 pad 到 512 个 token；
3. 开 CP 时把两者都 pad 到 $$2 \cdot CP$$ 的倍数（源码注释：Transformer Engine 的上下文并行要求每卡的序列长度能被 2 整除）。

#### 5.2 怎样装箱

装箱在公共基类 `DiffusionTaskEncoderWithSequencePacking` 里：

```python title="src/megatron/bridge/diffusion/data/common/diffusion_task_encoder_with_sp.py：装箱与拼包（Megatron-Bridge v0.8.0，节选）"
def select_samples_to_pack(self, samples):
    # !ref ffd +1
    results = first_fit_decreasing(samples, self.seq_length,
                                   item_lengths=[packing_length(s) for s in samples])
    # !ref shuf
    random.shuffle(results)
    return results

def pack_selected_samples(self, samples):
    def cat(attr):
        return torch.cat([getattr(sample, attr) for sample in samples], dim=0)
    return DiffusionSample(
        ...,
        # !ref cat +5
        video=cat("video"),
        context_embeddings=cat("context_embeddings"),
        loss_mask=cat("loss_mask"),
        seq_len_q=cat("seq_len_q"),
        seq_len_kv=cat("seq_len_kv"),
        ...,
    )
```

**说明**：

- [装箱的长度](#ffd)是每个样本对齐后的视频 token 数（`DiffusionSample.__radd__` 返回 `seq_len_q_padded`），文本 token 不计入；
- [装完打乱箱子的顺序](#shuf)：FFD 把长样本排在前面，不打乱的话一个缓冲区吐出的包会从大到小排；
- [拼包就是沿 token 维 `torch.cat`](#cat)，`seq_len_q`、`seq_len_kv` 也拼成每个样本一项的向量，训练步用它们算两套 `cu_seqlens`（第六章第 5 节）。

Wan 的配方默认 `packing_buffer_size=200`，而且**不能关**：`WanDatasetConfig` 在它为 `None` 时直接抛错，`WanTaskEncoder.batch` 只取 `samples[0]`。这 200 个候选样本放在每个数据加载进程的主机内存里，连同 100 个样本的 shuffle 缓冲，按 720p 的样本估一个进程最多约 3.7 GiB（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第四章的账）。`seq_length` 在 14B 与 1.3B 的预训练配方里是 1024（配合模拟数据），1.3B 的文生视频配方是 43,008：一条 480p 81 帧的视频（32,760 个 token）放进去还剩 10,248 个位置，可以再装 6 张 480p 的图（各 1,560）。这就是基类注释里说的「图像与视频混合训练」：图和视频在同一个包里，一起过一次 DiT。

#### 5.3 一包共用一个时间步

流匹配的训练步按 `latents.shape[0]` 采时间步，打包后的 latent 是 `[1, seq_len, 64]`，batch 维是 1，所以整包只采一个 $$\sigma$$（图里的数值是示意）：

![一包共用一个时间步：不打包时 7 个样本各抽一个噪声强度，打包后只抽一个](/img/in-post/variable-length-samples-bucketing-and-packing-one-timestep.svg)

**说明**：

1. **7 个样本加噪到同一个程度**。每步独立的时间步样本数从「样本数」降到「包数」，loss 的方差随之变大（时间步采样与方差的关系在[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)）。
2. **长样本的权重按 token 数放大**。loss 最后对所有 token 取平均，一条 32,760 个 token 的视频在这一包的 loss 里占 78%，6 张图合计 22%。

### 6. 打包省了什么、多了什么

Megatron-Bridge 的教程给了两个比例来衡量打包质量：

$$
\text{bin fill} = \frac{\sum \text{对齐后的各段长度}}{\text{包数} \times \text{seq\_length}}, \qquad
\text{executed-token efficiency} = \frac{\sum \text{真实长度}}{\sum \text{对齐后的长度}}
$$

前者衡量箱子装得多满，后者衡量为了 CP / 序列并行对齐多算了多少。第 3 节的例子 bin fill 是 91%；CP = 1 时不需要对齐，后者是 100%。

| 方面 | 打包之前（pad 到最长） | 打包之后 |
|---|---|---|
| 浪费的位置 | 每条样本 pad 到 batch 里最长的一条 | 只有箱子末尾的空位与对齐的 padding |
| attention | 定长，带 padding 掩码 | 变长，按 `cu_seqlens` 分段（第六章） |
| micro_batch_size | 任意 | 物理上必须是 1 |
| 一步的样本数 | 固定 | 随装箱结果变化 |
| loss 归约 | 按样本或按 token | 必须按 token（`calculate_per_token_loss=True`） |
| 流水线并行 | 支持 | Energon 打包不支持（v0.8.0） |
| 断点续训 | 记住读到哪个样本 | 还要记住缓冲区与已选的箱子；数据集、处理器、并行拓扑、`seq_length`、`packing_buffer_size` 都不能变，否则箱子的成员会变 |

Table: Energon 在线打包的收益与约束（Megatron-Bridge v0.8.0）

### 7. 小结

1. 多模态打包是装箱不是切段：样本是整体，长度要在处理器之后才知道，所以在数据加载进程里在线装。
2. Energon 的四步：`encode_sample` → 攒满 `packing_buffer_size` 个候选 → FFD 装箱 → 一箱拼成一条 THD 序列。装箱只在一个进程的缓冲区里做，不跨卡。
3. Qwen3-VL 的代价是缓冲区里的 `pixel_values`（一张 1024² 图 24 MiB）；Wan 的代价是一包共用一个时间步、loss 按 token 加权。

## 六、样本边界与变长 attention

几条样本首尾相接放进一条序列后，attention 不能让第二条样本看到第一条：它们是不相关的对话、不相关的视频。LLM 训练里这件事由 `cu_seqlens` 和变长 attention 完成，多模态训练沿用同一套，只是一包要带好几套边界。

### 1. `cu_seqlens` 与 THD 布局

THD 是 Transformer Engine 对打包序列的布局名：T（token）、H（head）、D（head 维度），没有 batch 维，一包的所有 token 排成一维。哪里是样本边界，由一个累计长度数组 `cu_seqlens` 说明。用一个缩小的例子看一包 Qwen3-VL 序列的全部字段：容量 32，CP = 2（每段对齐到 4 的倍数），装 A、B、C 三个样本，B 带两张大小不同的图：

![一条打包后的 Qwen3-VL THD 序列：token 布局、cu_seqlens 与对齐后的 cu_seqlens_padded、position_ids、labels，以及视觉编码器按图划分的另一套 cu_seqlens](/img/in-post/variable-length-samples-bucketing-and-packing-thd-layout.svg)

**说明**：

- `cu_seqlens = [0, 6, 19, 24]` 记的是**真实**长度的前缀和：A 6 个 token、B 13 个、C 5 个；`cu_seqlens_padded = [0, 8, 24, 32]` 记的是对齐到 4 的倍数之后的前缀和，token 在内存里按后者摆放，两者之差就是每段末尾的 padding；
- `position_ids` 每个样本从 0 重新数，padding 位置接着往后数，不回到 0；
- `labels` 是下一个 token，每个样本的最后一个位置和所有 padding 都是 -100（不算 loss），所以 A 的最后一个 token 不会去预测 B 的第一个 token；
- B 的两张图在视觉编码器里是另一条序列：图 1 是 4×4 = 16 个 patch，图 2 是 2×4 = 8 个，`cu_seqlens = [0, 16, 24]`。merger 把每 2×2 个 patch 合成一个 token，16 和 8 个 patch 变成 4 和 2 个 token，填回 B 里的图像占位符。

### 2. 拼包的代码

上图的前四行由 `build_mcore_thd_sequence_batch_from_rows` 生成，Qwen3-VL 的 Energon 打包、集合时（collate-time）打包和 GPT 的 SFT 打包都调它：

```python title="src/megatron/bridge/data/packing/in_batch.py：build_mcore_thd_sequence_batch_from_rows（Megatron-Bridge v0.8.0，节选）"
unpadded_lengths = [row[token_key].numel() for row in normalized_rows]
# !ref align
padded_lengths = [_ceil_to_multiple(n, pad_to_multiple_of) for n in unpadded_lengths]
cu_seqlens = [0]
cu_seqlens_padded = [0]
for length, padded_length in zip(unpadded_lengths, padded_lengths):
    cu_seqlens.append(cu_seqlens[-1] + length)
    cu_seqlens_padded.append(cu_seqlens_padded[-1] + padded_length)

offset = 0
for row, length, padded_length in zip(normalized_rows, unpadded_lengths, padded_lengths):
    # !ref copy +1
    packed[token_key][0, offset : offset + length] = row[token_key]
    packed["position_ids"][0, offset : offset + length] = row["position_ids"]
    pad_length = padded_length - length
    if pad_length > 0:
        # !ref padpos +4
        start_position = row["position_ids"][-1] + 1
        packed["position_ids"][0, offset + length : offset + padded_length] = torch.arange(
            start_position, start_position + pad_length, dtype=row["position_ids"].dtype
        )
    offset += padded_length

packed["cu_seqlens_q"] = torch.tensor(cu_seqlens, dtype=torch.int32)
if padded_lengths != unpadded_lengths:
    packed["cu_seqlens_q_padded"] = torch.tensor(cu_seqlens_padded, dtype=torch.int32)
# !ref maxlen
packed["max_seqlen_q"] = torch.tensor(max(padded_lengths), dtype=torch.int32)
```

**说明**：

- [每段的物理长度](#align)向上取整到 `pad_to_multiple_of`，两套前缀和同时算；
- 每个样本[从 `offset` 开始复制](#copy)，`offset` 按物理长度前进，所以样本在内存里的起点是 `cu_seqlens_padded`；
- [padding 的位置编号](#padpos)接着该样本的最后一个位置往后数；
- [`max_seqlen_q`](#maxlen) 是最长一段的物理长度，变长 attention kernel 用它决定分块方式与临时空间大小。

{% include anim.html name="variable-length-samples-bucketing-and-packing-thd-build-steps" title="build_mcore_thd_sequence_batch_from_rows 拼包循环的逐步演示（缩小为容量 32、CP = 2，与上图同一包）" %}

训练步把这些字段装进 Megatron-Core 的 `PackedSeqParams`（`qkv_format="thd"`、`cu_seqlens_q`、`cu_seqlens_kv`、两者的 `_padded` 版本、`max_seqlen_q`、`max_seqlen_kv` 等），交给 Transformer Engine 的 attention 与 RoPE kernel。

### 3. 变长 attention 省下的算量

变长 attention 的语义可以写成一个循环（真实 kernel 不这么写，它一次启动处理所有段）：

```python title="按 cu_seqlens 分段的因果 attention（语义示意，单头，省略缩放与 padding 处理）"
def varlen_attention(q, k, v, cu_seqlens):      # q, k, v: [T, D]
    out = torch.empty_like(q)
    for i in range(len(cu_seqlens) - 1):          # 每个样本一段
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        scores = q[s:e] @ k[s:e].T                # 只在段内算 QK^T
        mask = torch.ones(e - s, e - s).tril().bool()
        scores = scores.masked_fill(~mask, float("-inf"))
        out[s:e] = scores.softmax(-1) @ v[s:e]
    return out
```

同样 16 个 token，一个长样本和四个短样本要算的格数：

![同样 16 个 token，一段与四段的因果 attention 各算多少格](/img/in-post/variable-length-samples-bucketing-and-packing-causal-segments.svg)

因为 QKᵀ 只在段内算，attention 的算量是 $$\sum_i s_i^2$$ 而不是 $$T^2$$。Qwen3-8B 的语言模型（36 层、隐维度 4096），一包 4096 个 token（因果 attention 只算下三角，按 $$2 L d \sum_i s_i^2$$ 计，与[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)同口径；线性层含输出层）：

| 包的组成 | $$\sum_i s_i^2$$ | attention 前向 | 线性层前向 | 合计前向 |
|---|---:|---:|---:|---:|
| 1 个 4096-token 样本 | 16,777,216 | 4.95 TFLOPs | 62.0 TFLOPs | 67.0 TFLOPs |
| 8 个 512-token 样本 | 2,097,152 | 0.62 TFLOPs | 62.0 TFLOPs | 62.6 TFLOPs |

Table: Qwen3-8B 一包 4096 个 token 的语言模型前向算量：一个长样本与 8 个短样本

**token 数相同的两包，语言模型的算量就差 7%。**这是 LLM 训练里也有的差别，只是 LLM 的 SFT 很少在意；到第七章它会和视觉编码器的差别叠在一起。Megatron-Bridge 的 FLOPs 统计（`accumulate_flops_metadata`）已经按 `cu_seqlens` 算 $$\sum_i s_i^2$$，所以日志里的 MFU 是对的；装箱时却没有用这个数。

### 4. 视觉塔的另一套边界

Qwen3-VL 的视觉编码器把一个 micro-batch 里所有图的 patch 拼成一条 THD 序列，边界按图（视频按帧）划分：

```python title="src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/vision_model.py：build_packed_seq_params（Megatron-Bridge v0.8.0）"
def build_packed_seq_params(self, grid_thw):
    # NOTE: each frame is a sequence (rather than each grid)
    # !ref frame
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    cu_seqlens = seqlens.cumsum(dim=0)
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0).int()
    max_seqlen_q = seqlens.max()
    return PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        qkv_format="thd",
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_q,
    )
```

`grid_thw` 每行是一张图（或一段视频）的时间、高、宽方向的 patch 数。[每帧的 patch 数](#frame)是 $$h \times w$$，按帧数 $$t$$ 重复，再取前缀和。上一节那张图里 B 的两张图 `grid_thw = [[1, 4, 4], [1, 2, 4]]`，得到 `[0, 16, 24]`。

所以视觉编码器的 attention 算量是 $$\sum_j P_j^2$$（$$P_j$$ 是第 $$j$$ 张图或第 $$j$$ 帧的 patch 数），与语言模型那一套 `cu_seqlens` 无关。**一包里的语言模型 token 数受 `seq_length` 约束，视觉编码器的 patch 数不受任何约束**：第五章那个 FFD 例子里，第一箱 12,288 个 patch，第三箱 4,096 个。

### 5. DiT 的两套边界：self-attention 与 cross-attention

Wan 的 DiT 每层有两种 attention：视频 token 之间的 self-attention，视频 token 对文本 token 的 cross-attention。打包后两者的边界不同：

```python title="src/megatron/bridge/diffusion/models/wan/wan_step.py：wan_data_step 的两套边界（Megatron-Bridge v0.8.0，节选）"
# 四个前缀和的算法相同：各样本长度 cumsum，前面补一个 0。例如视频 token：
cu_seqlens = batch["seq_len_q"].cumsum(dim=0).to(torch.int32)
cu_seqlens = torch.cat((zero, cu_seqlens))
...  # cu_seqlens_kv 用文本长度 seq_len_kv；两个 _padded 用对齐后的长度

batch["packed_seq_params"] = {
    # !ref self +6
    "self_attention": PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        qkv_format=qkv_format,
    ),
    # !ref cross +6
    "cross_attention": PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv=cu_seqlens_kv,
        cu_seqlens_kv_padded=cu_seqlens_kv_padded,
        qkv_format=qkv_format,
    ),
}
```

![Wan 一包两个样本时 self-attention 与 cross-attention 的分段：Q 按视频 token 的 cu_seqlens，K 在 self-attention 里同样按视频，在 cross-attention 里按文本 token 的 cu_seqlens](/img/in-post/variable-length-samples-bucketing-and-packing-wan-masks.svg)

**说明**：

- [self-attention](#self) 的 Q 与 K 用同一套视频 `cu_seqlens`，分段是方阵块对角；DiT 的 attention 是双向的，块内不做因果掩码；
- [cross-attention](#cross) 的 Q 用视频的 `cu_seqlens`，K / V 用文本的 `cu_seqlens_kv`：样本 A 的视频 token 只看 A 的文本，块是长方形；
- 没有对齐 padding 时，`cu_seqlens_padded` 直接用 `cu_seqlens` 同一个张量。Transformer Engine 看两个参数是不是同一个张量来判断有没有 padding；
- 每个样本的文本都 pad 到 512 个 token，pad 出来的零向量也在 `seq_len_kv` 里，cross-attention 会看到它们，这与 Wan 原始实现的行为一致。

### 6. 小结

1. 一条包的所有 token 排成一维（THD），`cu_seqlens` 记真实长度的前缀和，`cu_seqlens_padded` 记对齐后的；`position_ids` 每段从 0 数，每段最后一个 label 是 -100。
2. 变长 attention 只在段内算，语言模型的 attention 算量是 $$\sum_i s_i^2$$：同样 4096 个 token，一个长样本比 8 个短样本多 7% 的前向算量。
3. Qwen3-VL 的视觉编码器有按图（按帧）划分的另一套 `cu_seqlens`，它的 patch 数不受 `seq_length` 约束；Wan 的 cross-attention 的 Q 与 K 用两套不同的 `cu_seqlens`。

## 七、token 数相同，算量差多少

### 1. 一包的算量

回到开头的 Qwen3-VL-8B 例子。全量训练（视觉编码器、merger、语言模型都训）时，一包的训练算量约为前向的 3 倍：

$$
C_\text{pack} = 3 \Big[\underbrace{2 P_\text{LLM} T + 2 L d \sum_i s_i^2}_{\text{语言模型}} + \underbrace{\sum_j V(P_j)}_{\text{视觉编码器}}\Big]
$$

- $$P_\text{LLM}$$ 是语言模型的非嵌入参数量加输出层（6.95B + 0.62B = 7.57B），$$T$$ 是一包的 token 数，$$L = 36$$、$$d = 4096$$；
- $$s_i$$ 是包里第 $$i$$ 个样本的长度，因果 attention 只算下三角，所以系数是 2 而不是 4；
- $$V(P_j)$$ 是视觉编码器处理一张 $$P_j$$ 个 patch 的图的前向算量，线性部分随 $$P_j$$、attention 部分随 $$P_j^2$$ 增长（第二章的表：$$V(4096) = 5.8$$ TFLOPs）。

两种包代入：

| 包 | 样本 | $$T$$ | $$\sum_i s_i^2$$ | patch 数 | 语言模型前向 | 视觉编码器前向 | 训练合计 |
|---|---|---:|---:|---:|---:|---:|---:|
| 图像包 | 1 个：3 张 1024² + 文字 | 4,096 | $$4096^2$$ | 12,288 | 67.0 T | 17.4 T | 253.0 T |
| 文本包 | 8 个 512-token 对话 | 4,096 | $$8 \times 512^2$$ | 0 | 62.6 T | 0 | 187.8 T |

Table: Qwen3-VL-8B 一包 4096 个 token、全量训练时两种包的算量（按公式估算，单位 FLOPs）

**token 数相同，图像包的算量是文本包的 1.35 倍。**多出的 65 TFLOPs 里，52 TFLOPs 是视觉编码器的前向加反向，13 TFLOPs 是语言模型 attention 的差（一个长样本对 8 个短样本）。

只冻结视觉编码器时（merger 与语言模型照常训练），视觉编码器只做前向、不做反向，图像包多出的视觉部分从 52 降到约 19 TFLOPs（ViT 前向 16.4，merger 仍按 3 倍算 3.0）；语言模型的部分不变。冻结不消除不均，只改变它的大小。

### 2. 视频的同一问题

Wan 的打包也只看 token 数。43,008 容量的包里：

| 包 | token 数 | 一次前向（Wan2.1-14B） |
|---|---:|---:|
| 1 条 480p 81 帧 + 6 张 480p 图 | 42,120 | 1.92 PFLOPs |
| 27 张 480p 图 | 42,120 | 1.08 PFLOPs |

Table: Wan 两个 token 数相同的包的算量（按公式估算）

**token 数完全相同，算量差 1.8 倍**，原因是视频那一段的 $$s^2$$。视频训练一步要几秒到几十秒，这个差别在 8 卡、64 卡上同样表现为快卡等慢卡。

### 3. 8 卡上差多少

设 8 张卡做数据并行，每步每卡做 4 个 micro-batch（梯度累积），一步共 32 包，其中 16 个图像包、16 个文本包。每张卡算完自己的 4 包后，在梯度 all-reduce 处等最慢的那张卡。

![8 张卡每步 4 包时的计算时间：按 token 数分配时各卡分到的图像包数不同，最慢的卡决定步时间；按算量分配时各卡都分到 2 个图像包、2 个文本包](/img/in-post/variable-length-samples-bucketing-and-packing-rank-timeline.svg)

**说明**：

- 上半是一种按 token 数分配的结果（示意）：每张卡都是 4 包、16,384 个 token，图像包数从 1 到 4 不等，各卡算量 816 到 1,012 TFLOPs；H100 上按 MFU 0.4 算，最慢的卡 2.56 s，最快的 2.06 s；
- 下半按算量分配：每张卡 2 个图像包、2 个文本包，都是 882 TFLOPs、2.23 s；
- 两种分配的总算量相同，步时间由最慢的卡决定：前者 2.56 s，后者 2.23 s，**按 token 数分配多花 15% 的时间**，相当于各卡平均有约 13% 的时间在空等。15% 对应图里这一种分法；把 32 包随机分给 8 张卡，平均多花约 10%（第八章末尾的比较）。

每卡只做 1 个 micro-batch 时更极端：只要 8 包里有一个图像包，步时间就是 253.0 TFLOPs 的时间，文本包的卡空等 26%。

### 4. 小结

1. 一包的算量 = 语言模型的线性项（随 token 数）+ 语言模型的 attention（随 $$\sum_i s_i^2$$）+ 视觉编码器（随各图 patch 数与其平方）。token 数相同的包，算量可以差 1.35 倍（VLM）到 1.8 倍（视频）。
2. 8 卡每卡 4 包时，按 token 数分配比按算量分配多花的步时间，随机分平均约 10%，有一张卡分到 4 个图像包时 15%。

## 八、让各卡一样忙：按算量均衡

> **一条带三张图的样本占满整包，包不能拆，怎样让别的卡分担它的视觉编码？[^q5]**

### 1. 先看在哪里同步

各卡在同步点互相等。同步点在哪，决定了要均衡的是什么。同样 2 张卡、每卡 4 个微批，格子里的数是算量：

![同样 8 个微批，每个微批同步与一步末尾同步各要多久](/img/in-post/variable-length-samples-bucketing-and-packing-sync-points.svg)

| 同步点 | 谁是这样 | 要均衡什么 | 只调换本卡内的先后有用吗 |
|---|---|---|---|
| 每个微批一次 | torchtitan 的 FSDP（默认）：每个微批的反向都做梯度归约 | 各卡**第 k 个微批**的算量 | 有用 |
| 一步末尾一次 | 梯度累积、最后才 all-reduce，上一章的 8 卡例子 | 每张卡**一步的总算量** | 没用，总量不变 |

Table: 两种同步点各要均衡什么

流水线并行是第三种情况：一个微批依次经过各个 stage，各微批轻重不同会在流水线里形成气泡，见[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)。

### 2. Megatron-Bridge 的打包按什么均衡

| 实现 | 在哪装包 | 装包看什么 | 跨卡吗 |
|---|---|---|---|
| Energon 在线打包（Qwen3-VL、Wan） | 每个数据加载进程的缓冲区 | 对齐后的 token 数 | 不跨：各卡装各卡的 |
| 集合时打包（`enable_in_batch_packing`） | 一个 micro-batch 内 | token 数 | 不跨 |
| 全局 batch 打包（`enable_global_batch_packing`，Megatron-Core 的 `dp_balanced`） | 每步训练开始时 | token 数（每包不超过 `max_seqlen_per_dp_cp_rank × CP`） | 跨：先 all-gather 各卡样本长度 |

Table: Megatron-Bridge v0.8.0 的打包路径与它们的均衡依据

**说明**：

- 只有全局 batch 打包能跨卡均衡，但它在 v0.8.0 里只接 GPT 的 SFT 数据集，不接 Energon；它的 `DpBalancedScheduler` 按原顺序把样本装到 token 上限、再让包数是 DP 大小的倍数，均衡的是**每包 token 数**。离线打包好的行也能送进来：`enable_offline_packing` 与它同时打开时，每行先拆回原来的样本，再在全局 batch 里重新装；
- FLOPs 统计已经知道算量：`qwen3_vl_step` 把 `cu_seqlens` 与 `image_grid_thw` 交给 `accumulate_flops_metadata`，算出 $$\sum_i s_i^2$$ 和 patch 的一次和与平方和（`vision_patch_stats_from_grid_thw`），但这些数只用于日志里的 MFU，不回到装包。

### 3. 方案一：整包按算量重分给各卡

- **做法**：每张卡照旧在本地按 token 数装包（显存由 token 数决定，箱子容量不能放宽）。每步开始时 all-gather 各卡各包的估算算量 $$C_\text{pack}$$，再用 LPT（Longest Processing Time first，最长任务优先）分：按算量从大到小排，每次给当前总算量最小、包数还没满的卡。
- **解决什么**：一步末尾同步时的跨卡不均。
- **不解决什么**：单卡内各微批之间的不均；占满整包的长样本也拆不开。
- **代价**：每步一次小的 all-gather，还要在卡之间搬包。图像包带着 72 MiB 的 `pixel_values`，搬它比搬 token 贵得多。更好的做法是在数据加载侧按全局视图决定哪张卡读哪些样本，而不是装完再搬。

LPT 的核心只有几行：

```python title="按算量把包分给各卡（LPT）"
def lpt(costs, ranks, per_rank):
    loads, counts = [0.0] * ranks, [0] * ranks
    for c in sorted(costs, reverse=True):              # 从重到轻
        r = min((r for r in range(ranks) if counts[r] < per_rank), key=lambda r: loads[r])
        loads[r] += c                                  # 给当前总算量最小、包数没满的卡
        counts[r] += 1
    return loads
```

拿两张卡、每卡 2 包，算量 253、253、188、188 走一遍：253 给卡 0，253 给卡 1，188 给卡 0（两卡一样重，取编号小的），最后一个 188 给卡 1。两张卡都是 441。

**$$C_\text{pack}$$ 就是上一章的公式**，输入是每个样本的 token 数和 `image_grid_thw`，在 `encode_sample` 之后都已知：

```python title="估算一包的训练算量（Qwen3-VL-8B，全量训练）"
def vit_fwd(patches):                                  # 一张图的视觉编码器前向，含 4 个 merger
    linear = 2 * 411.1e6 * patches
    attn = 4 * 27 * patches * patches * 1152
    merger = 4 * 2 * (4608 * 4608 + 4608 * 4096) * (patches // 4)
    return linear + attn + merger

def pack_cost(pack):
    tokens = sum(s["tokens"] for s in pack)
    sq = sum(s["tokens"] ** 2 for s in pack)
    llm = 2 * 7.57e9 * tokens + 2 * 36 * 4096 * sq     # 因果 attention 只算下三角
    vit = sum(vit_fwd(p) for s in pack for p in s["patches"])
    return 3 * (llm + vit)
```

### 4. torchtitan 的两个均衡器：窗口内重排与跨卡搬

torchtitan v0.5.0 有现成的均衡器，针对的是**每个微批同步一次**的情况。它不改装包，改的是**哪一步训哪一包**：每张卡攒够一个窗口（默认 8 个微批），估出每个微批的算量，再决定次序。

- `LocalBalancer`：每张卡把自己窗口里的微批从重到轻排。各卡同时开窗，于是第 $$k$$ 步大家都在跑各自第 $$k$$ 重的那个。没有通信；
- `GlobalBalancer`：先 all-gather 各卡各微批的算量，把整个窗口的微批放在一起从重到轻排，每 $$N$$ 个（$$N$$ 是 DP 大小）归同一步，再把要换卡的微批点对点发过去。

2 张卡、窗口 4 个微批，格子里的数是算量（取自 torchtitan 源码注释的例子）：

![同样 8 个微批在三种次序下的步时间：按装包次序 23，LocalBalancer 20，GlobalBalancer 16](/img/in-post/variable-length-samples-bucketing-and-packing-balancers.svg)

**说明**：

1. **按装包次序**：第 2 步 rank 0 跑 8、rank 1 跑 1，rank 1 空等 7。四步合计 $$9 + 2 + 8 + 4 = 23$$。
2. **`LocalBalancer`**：rank 0 排成 9、8、2、1，rank 1 排成 4、3、2、1，合计 20。9 和 8 都在 rank 0 手里，重排消不掉这两步的等待。
3. **`GlobalBalancer`**：8 搬到 rank 1、3 搬到 rank 0，第 0 步变成 9 对 8，合计 16。总算量 30 由两张卡平分是 15，已经接近下限。

用之前要知道三件事：

- **默认关**：在数据加载器配置里写 `balancer=GlobalBalancer.Config()` 才生效；
- **默认的算量不含视觉 patch**：`cost_fn` 默认取各段长度的平方和 $$\sum_i s_i^2$$。VLM 要换成自己的函数，把第 1 节公式里的 $$V(P_j)$$ 加进去；
- **搬的是整个微批**：图像张量也一起走 gloo。它在取数据的后台线程里做，与训练重叠；窗口越大，占的主机内存越多。

如果一步末尾才同步，要看的是每张卡的总算量：`LocalBalancer` 只换先后，总量还是 20 对 10，帮不上；`GlobalBalancer` 在这个例子里恰好搬成 15 对 15，但它配平的是每个微批，不保证总量相等，这时用方案一的 LPT。

一条占满整包的长样本，两个均衡器都拆不开。

### 5. 方案二：装包时把算量也当约束

- **做法**：每个数据加载进程装包时，除了 token 数不超过 `seq_length`，再让每包的算量接近一个目标值（例如缓冲区里样本算量的均值乘以每包的平均样本数），装箱时交替放入高算量与低算量的样本。
- **解决什么**：各包之间算量的差别，不需要通信。
- **不解决什么**：开头那个三图样本自己就有 4,072 个 token，占满一包，它所在的包只能是高算量的。各卡之间也只是统计上均衡。

### 6. 方案三：只重分图像，语言模型的包不动

前两个方案搬的都是整包。图像包比文本包多出的 65 TFLOPs 里，52 TFLOPs 来自视觉编码器，而视觉编码器**按图**工作：图与图之间没有 attention，谁来算结果都一样。所以可以只把图分给别的卡：

![只重分图像：像素搬到别的卡编码，特征再送回来](/img/in-post/variable-length-samples-bucketing-and-packing-image-redistribution.svg)

每个微批做三步：

1. **收集与分配**：各卡交换每张图的 patch 数，按图的算量做 LPT，决定哪张图去哪张卡；
2. **搬过去、编码**：用 all-to-all 把 `pixel_values` 和 `image_grid_thw` 发到新卡，各卡跑自己分到的图；
3. **送回来**：再一次 all-to-all，把特征（包括 deepstack 的 3 路）发回原来的卡，填进原来的包。反向时梯度沿原路返回，所以全量训练也能用。

- **解决什么**：视觉编码器的不均。同一条样本的三张图可以分给三张卡，这是前两个方案做不到的。
- **不解决什么**：语言模型 attention 的差别（每个图像包还多 13 TFLOPs）；单张特别大的图也不能再拆。
- **代价**：每个微批来回搬。一张 1024² 图的 `pixel_values` 按 float32 是 24 MiB，送回的特征是 32 MiB（4 份，bf16）；而且搬运要各卡一起进入通信，等于每个微批多了同步点。

用它的例子：

- [Seed1.5-VL 技术报告](https://arxiv.org/abs/2505.07062)（5.1.2 节）：把图按 FLOPs 从大到小排，逐张给当前总算量最小的 GPU；为了少搬，只在 128 到 256 张 GPU 的组内均衡；
- [LoongForge](https://github.com/baidu-baige/LoongForge) v0.2.3：开源实现，用 `--use-vit-dp-balance` 打开，默认关。一张图的算量按 patch 数的平方估；不均衡低于 20%、或者单张图的算量超过各卡平均值时，就跳过不搬。

### 7. 几种分法各多花多少

用上一章的 16 个图像包加 16 个文本包、8 张卡，再加一份长短和图像大小都随机的混合样本，按公式算一步的时间：

| 样本与初始分法 | 不均衡 | 只重分图像 | 整包按算量分（LPT） |
|---|---:|---:|---:|
| 上一章图里的分法 | 多 14.8% | 多 4.9% | 0 |
| 同样 32 包随机分，2,000 步平均 | 多 9.9% | 多 6.9% | 0 |
| 混合样本，200 步平均 | 多 6.0% | 多 3.3% | 0 |

Table: 一步比「整包按算量分」多花的时间（按公式估算，不含搬包、搬图像的通信时间）

**说明**：

1. **LPT 是比较的基准，不是零代价**。它要跨卡搬整包，混合样本里它自己也还有 3.2% 的空等，因为包不能再拆。
2. **只重分图像还差的几个百分点来自两处**：语言模型的那 13 TFLOPs 搬不走；每个微批都要一起搬图像，各卡在每个微批都等一次最慢的，不能像一步末尾同步那样先后抵消。
3. **混合样本本来就没那么不均**：图有大有小，短文本能填进图像包的空位，各包算量不像 253.0 对 187.8 那样两极分化。这里每张卡先用 FFD 装箱、再打乱箱子取 4 个；FFD 按长度降序装，不打乱的话前几箱几乎都带图，看不出差别。
4. **随机分时它的收益变小**：随机分本来就没有那么不均，而每个微批多出的同步点还在。
5. **每个微批都同步时，它更值得**。每步每卡 1 个微批、8 包里 4 个图像包：不均衡时比各卡平均算量多 14.8%，只重分图像后降到 6.9%；这时整包无论怎么分都有卡拿到图像包，LPT 帮不上。

怎样选：

| 情况 | 用什么 |
|---|---|
| 一步末尾同步，数据加载侧能看到全局 | 方案一：整包按算量分 |
| 每个微批同步，每卡一步有多个包 | torchtitan 的 `GlobalBalancer`，算量函数加上视觉部分 |
| 每个微批同步，图文样本常常占满整包 | 方案三：只重分图像 |
| 不想跨卡通信 | 方案二，或把 `max_pixels` 调小，先缩小差别 |

Table: 按同步点与样本特点选均衡办法

### 8. 小结

1. 先看同步点：每个微批同步时均衡各卡第 $$k$$ 个微批，一步末尾同步时均衡每张卡的总算量。
2. Megatron-Bridge v0.8.0 的打包都按 token 数，Energon 打包不跨卡；FLOPs 统计已经有算量的全部输入。
3. 整包按算量分（LPT）最均衡，要跨卡搬包；装包时把算量当约束不用通信，只能统计均衡；只重分图像能拆开占满整包的多图样本，语言模型的差别留着。
4. torchtitan 有两个现成的均衡器：`LocalBalancer` 只重排本卡窗口、不通信；`GlobalBalancer` 跨卡排好再搬微批。默认都关，默认的算量不含视觉 patch。

## 九、三个框架的对照

| 环节 | torchtitan v0.5.0（FLUX） | Megatron-Bridge v0.8.0 | diffusers v0.44.0 |
|---|---|---|---|
| 形状处理 | 统一裁成 256² 方块，短边不足的丢掉 | Qwen3-VL：原始分辨率（`min_pixels` 到 `max_pixels`）<br/>Wan：离线缩放，保持宽高比<br/>FLUX：保持宽高比，`micro_batch_size = 1` | 宽高比分桶（`generate_aspect_ratio_buckets`、`BucketBatchSampler`），部分 DreamBooth / LoRA 脚本 |
| 打包 | 无 | Energon 在线打包（Qwen3-VL、Wan），FFD；Wan 必须打包 | 无 |
| 样本边界 | 每个样本一段，各段等长 | THD + `PackedSeqParams`；视觉塔按帧一套；Wan 的 self / cross 两套 | 无需 |
| 各卡均衡 | 天然等量；打包的 token 模型可开 `LocalBalancer` / `GlobalBalancer`，按算量均衡 | 按 token 数装包，不跨卡；Megatron-Core 的 `dp_balanced` 按 token 跨卡，但不接 Energon | 同一分辨率档内近似等量 |
| 主要代价 | 构图与数据 | 缓冲区内存、一包一个时间步、算量不均 | 冷门桶凑不满，数据集要能先过一遍 |

Table: 变长样本在三个框架里的处理

三个框架都没有「只重分图像」。需要它时，参考 LoongForge v0.2.3 的 `vit_balance.py`，它只包住视觉编码器的一次调用，不改模型结构。

## 十、本文小结

1. **形状不齐的来源**：图像随面积，视频再乘时长，VLM 再乘图像数并按原始分辨率出 token。Qwen3-VL 一张 1024² 图 1,024 个 token、视觉编码器前向 5.8 TFLOPs，2048² 是 4,096 个 token、48.2 TFLOPs；Wan2.1-14B 从 480p 单帧到 720p 81 帧，token 数差 48 倍、算量差 163 倍。
2. **统一裁剪**（torchtitan FLUX）：短边缩到 256、长边随机裁，换来规整张量与各卡等量，丢掉构图、宽高比和小图。
3. **分桶**（diffusers）：11 个等像素预算的宽高比桶，token 数相差不到 1.2%，所以各卡拿到不同的桶也近似等量；跨分辨率档、跨时长档时不再等量。桶数乘以 batch 大小是缓冲区大小，视频分桶时它是内存瓶颈。
4. **打包**（Megatron-Bridge 的 Qwen3-VL 与 Wan）：Energon 在每个数据加载进程里攒 `packing_buffer_size` 个样本，FFD 装箱，一箱拼成一条 THD 序列，`micro_batch_size = 1`、loss 按 token 平均。Wan 一包只采一个时间步。
5. **样本边界**：`cu_seqlens` 与 `cu_seqlens_padded` 两套前缀和，`position_ids` 每段从 0 数，每段最后一个 label 是 -100；视觉编码器按帧另有一套；Wan 的 cross-attention 的 Q、K 用两套不同的边界。变长 attention 的算量是 $$\sum_i s_i^2$$。
6. **token 数相同不等于算量相同**：token 数相同的两包，VLM 差 1.35 倍、视频差 1.8 倍；8 卡每卡 4 包时，按 token 数分配平均多花约 10% 的步时间，一张卡分到 4 个图像包时 15%。Megatron-Bridge 的打包都按 token 数。
7. **按算量均衡有三种方案**：整包用 LPT 重分给各卡，装包时把算量当约束，只在视觉编码前重分图像。选哪种先看同步点在每个微批还是一步末尾。torchtitan 的 `GlobalBalancer` 与 LoongForge 的 `--use-vit-dp-balance` 是现成的实现。

**配套代码**：几种分法的比较在 [ai-learning-labs](https://github.com/arganzheng/ai-learning-labs) 的 `multimodal-training-infra/pack_balance.py`，只用 Python 标准库，几秒跑完。可以把纯文本的比例从 0.5 改成 0.9 或 0.1，或把视觉部分的 3 倍改成 1 倍（冻结视觉编码器），看多花的时间怎样变。

## 十一、自测

1. Qwen3-VL-8B 按 Hugging Face 处理器的默认上限，一张 1024² 的图进语言模型是多少个 token？视觉编码器要处理多少个 patch？换成 Megatron-Bridge 的 `QwenVLTaskEncoder` 默认设置呢？

   <details markdown="1"><summary>答案</summary>
   默认上限下：1024 是 32 的倍数，不缩放，$$(1024/16)^2 = 4096$$ 个 patch，2×2 合并后 1,024 个 token。Megatron-Bridge 默认 `max_pixels=1003520` 小于 $$1024^2$$，按面积比例缩到 992²，$$(992/32)^2 = 961$$ 个 token、3,844 个 patch。
   </details>

2. diffusers 在 `resolution=1024` 时生成的 11 个桶，FLUX 的图像 token 数在什么范围？为什么数据并行时各卡拿到不同的桶也不会明显负载不均？

   <details markdown="1"><summary>答案</summary>
   4,056 到 4,104。每个桶的像素预算都是 $$1024^2$$，只是宽高比不同，边长取 16 的倍数造成不到 1.2% 的差别；FLUX 的 token 数是像素数除以 256，所以各桶 token 数、进而算量几乎相同。
   </details>

3. 一个 Energon 数据加载进程的缓冲区里有 8 个样本，长度分别是 4072、2100、1500、1300、900、512、480、350，`seq_length=4096`。FFD 装成几箱？各箱装了哪些？

   <details markdown="1"><summary>答案</summary>
   3 箱。降序后逐个放进第一个放得下的箱子：4072 独占第 1 箱（剩 24）；2100、1500 进第 2 箱（剩 496）；1300、900、512 进第 3 箱（剩 1,384）；480 放不进第 1 箱、放得进第 2 箱（剩 16）；350 进第 3 箱（剩 1,034）。结果：[4072]、[2100, 1500, 480]、[1300, 900, 512, 350]。
   </details>

4. 一包里有三个样本，真实长度 6、13、5，CP = 2。写出 `cu_seqlens` 与 `cu_seqlens_padded`；第二个样本的 `position_ids` 在 padding 处是多少？

   <details markdown="1"><summary>答案</summary>
   CP = 2 时每段对齐到 $$2 \times 2 = 4$$ 的倍数：6 → 8，13 → 16，5 → 8。`cu_seqlens = [0, 6, 19, 24]`，`cu_seqlens_padded = [0, 8, 24, 32]`。第二个样本真实位置是 0 到 12，padding 的 3 个位置接着数：13、14、15。
   </details>

5. Wan 的配方把一条 480p 81 帧的视频和 6 张 480p 的图打进一个 43,008 容量的包。这一步里有几个独立的时间步？loss 里视频占多大权重？

   <details markdown="1"><summary>答案</summary>
   1 个。打包后 latent 的 batch 维是 1，流匹配按 `latents.shape[0]` 采时间步，整包共用一个 $$\sigma$$。loss 对所有 token 取平均，视频 32,760 个 token、6 张图共 9,360 个，视频占 $$32760 / 42120 \approx 78\%$$。
   </details>

6. Qwen3-VL-8B 全量训练，一个「三张 1024² 图加文字、共 4,096 个 token」的包与一个「8 个 512-token 对话」的包，训练算量各约多少？差额由哪两部分组成？

   <details markdown="1"><summary>答案</summary>
   约 253.0 与 187.8 TFLOPs，前者是后者的 1.35 倍。差额约 65 TFLOPs：视觉编码器的前向加反向约 $$3 \times 17.4 = 52$$ TFLOPs；语言模型 attention 的差约 13 TFLOPs（$$4096^2$$ 对 $$8 \times 512^2$$，因果 attention 前向差 4.3 TFLOPs，乘 3）。线性层部分两者相同。
   </details>

7. 3 张卡，只有卡 0 的包带图（3 张 1024²），每个微批同步一次。只重分图像之后，这个微批的训练算量由多少降到多少（不计通信）？

   <details markdown="1"><summary>答案</summary>
   原来等卡 0 算完 253.0 TFLOPs。重分后每张卡编码一张图，$$3 \times 5.8 = 17.4$$ TFLOPs；语言模型仍是卡 0 最重，$$3 \times 67.0 = 201$$ TFLOPs。合计约 218 TFLOPs，少了约 14%。详见[第八章](#八让各卡一样忙按算量均衡)。
   </details>

[^q0]: 按 token 数打包时，一条 4096-token 的序列可以装一个带三张 1024² 图的样本（3,072 个图像 token 加文字），也可以装 8 个 512-token 的纯文本对话。前者的视觉编码器要处理 12,288 个 patch，前向约 17.4 TFLOPs、全量训练约 52 TFLOPs，后者为零；语言模型的线性层两者相同，attention 因为前者是一个长样本（$$\sum_i s_i^2 = 4096^2$$）、后者是 8 个短样本（$$8 \times 512^2$$），前者还多约 13 TFLOPs。合计训练算量约 253.0 对 187.8 TFLOPs，差 1.35 倍。8 卡每卡 4 包、图像包与文本包各半时，按 token 数分配可能让一张卡分到 4 个图像包、另一张 1 个，最慢的卡比按算量分配多花 15% 的时间，所有卡在梯度 all-reduce 处等它。让各卡一样忙要按算量而不是 token 数：装包仍按 token 数（它决定显存），再按每包估算的算量（token 数、各段长度的平方和、各图的 patch 数）用 LPT 把包分给各卡，或在装包时把算量也当约束，或只在视觉编码前把图像重分给各卡、算完再送回特征。Megatron-Bridge v0.8.0 的 Energon 打包只看 token 数、不跨卡；torchtitan 的 `GlobalBalancer` 能跨卡按算量均衡，但默认的算量只算 attention、不含视觉 patch。详见[第七章](#七token-数相同算量差多少)、[第八章](#八让各卡一样忙按算量均衡)。

[^q1]: torchtitan 的 FLUX 把短边缩到 256、长边随机裁出 256²，256 个 token；diffusers 的分桶（`resolution=1024`）把它放进 16:9 的桶 768×1360，4,080 个 token；Qwen3-VL 的处理器按默认上限把它缩到 1088×1920，2,040 个 token（Megatron-Bridge 的默认 `max_pixels` 下是 736×1312、943 个）。不分桶、统一裁方块的代价有三项：1920×1080 的图只剩 56% 的宽度，构图与文本描述可能对不上；模型只见过方图，生成其他宽高比要外推；短边不足 256 的图整条丢掉。换来的是规整的张量与各卡完全等量的负载。详见[第二章](#二形状不齐从哪来三类样本的-token-数与算量)与[第三章](#三统一裁成方块torchtitan-flux-的做法与代价)。

[^q2]: 打包后一包的 token 排成一维（THD 布局），用累计长度数组 `cu_seqlens` 标出每个样本的起止，Transformer Engine 的变长 attention 只在每一段内部计算 QKᵀ，所以样本之间互相看不到，attention 算量也从 $$T^2$$ 降到 $$\sum_i s_i^2$$。开上下文并行时每段还要对齐到 $$2 \cdot CP$$ 的倍数，另有一套 `cu_seqlens_padded` 说明物理位置。同时 `position_ids` 每段从 0 重新数，每段最后一个位置的 label 是 -100，下一个样本的开头不会被当成上一个样本的预测目标。Qwen3-VL 的视觉编码器按帧另有一套 `cu_seqlens`；Wan 的 cross-attention 里 Q 用视频 token 的 `cu_seqlens`、K / V 用文本 token 的，各样本的视频只看自己的文本。详见[第六章](#六样本边界与变长-attention)。

[^q3]: 每个桶要攒够一个 batch 才能用，流式读取时数据加载进程要给每个桶留缓冲区，缓冲的样本数约为桶数乘以每卡 batch 大小。图像 11 个桶、每卡 32 张，约 350 个样本；视频按 3 个分辨率 × 4 个时长 × 3 个宽高比分 36 个桶时，要缓冲 36 条解码后的视频，81 帧 720p 的一段解码后约 214 MiB，合计约 7.5 GiB。冷门桶（只占 1% 的 1:2 竖图）平均要读 3,200 个样本才凑满一个 batch，`drop_last` 时每个桶每个 epoch 最多丢 batch 大小减 1 个样本；编译过的模型对每个形状各编一次。桶越细，等待、内存与编译开销越大。详见[第四章](#四分桶按宽高比分辨率时长分组)。

[^q4]: 不是。Megatron-Bridge 的流匹配训练步按 `latents.shape[0]` 采时间步，Wan 打包后 latent 是 `[1, seq_len, 64]`，所以一包只采一个 $$\sigma$$，包里的视频与图像加噪到同一程度。每步独立的时间步样本数从样本数降到包数，loss 的方差变大；loss 又对所有 token 取平均，长样本按 token 数占更大权重（一条 480p 81 帧视频和 6 张 480p 图同包时，视频占 78%）。详见[第五章](#五序列打包把不同形状拼进一条序列)。

[^q5]: 只重分图像。视觉编码器按图工作，图与图之间没有 attention，所以可以在视觉编码前用 all-to-all 把三张图发给三张卡各编码一张，算完再把特征发回原来的卡，语言模型的包不动。正文的 8 卡例子里，一步多花的时间从 14.8% 降到 4.9%（按公式估算，不含通信）；剩下的来自语言模型 attention 的差别和每个微批多出的同步点。Seed1.5-VL 训练时这样做，LoongForge v0.2.3 有开源实现。详见[第八章](#八让各卡一样忙按算量均衡)。
