---
layout: slides
title: "多模态与生成模型的训练基础设施：从一个 batch 到一次训练"
subtitle: "系列精华 · 十篇正文每篇一页：一步训练的三段账，每个机制改的是账上哪一项"
permalink: /slides/multimodal-training-infra.html
series: multimodal-training-infra
date: 2026-08-17 23:30:00 +0800
author: arganzheng
description: "《多模态与生成模型的训练基础设施》系列的分享用幻灯片：一步训练的三段账（数据、冻结编码、主干），FLUX 一张 1024² 图 223 TFLOPs 与 LLM 一条序列同级、Wan 一段视频 19.6 PFLOPs；预先算好 latent 与文本嵌入的存储、算力与随机性账；分桶、打包与按算量分包；冻结模块的五种放法；VLM 流水线第一段变重与视频的上下文并行；时间步、CFG 置空与 EMA 的系统代价；一次验证折合 51 步训练；步数蒸馏的三个网络；Megatron-Bridge / torchtitan / diffusers 对照；七步配置推导与排障。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> 单样本算量和 LLM 同一量级（图像、VLM）或高两个量级（视频），**差别在算量之外**。

| 环节 | LLM 训练 | 多模态 / 生成模型训练 |
|---|---|---|
| 一个样本 | 4096 token，16 KiB | 一张图几百 KiB；5 秒 720p 视频解码后约 214 MiB |
| 预处理 | 离线分词一次 | 每次读都解码、缩放、裁剪；或离线算好 latent |
| 样本形状 | 定长，各样本算量相同 | 分辨率、时长、图像数都在变 |
| 不训练的部分 | 没有 | 文本编码器、VAE、冻结的 ViT / LLM |
| 训练目标附加项 | 没有 | 时间步采样、CFG 置空、EMA |
| 训练中评测 | 验证困惑度，几秒 | 生成几十张图，几分钟到几十分钟 |

<aside class="notes" markdown="1">
总纲：/multimodal-and-generative-model-training-infrastructure.html。
一个能把 LLM 训练跑到 40% MFU 的团队，接手文生图或 VLM 训练，哪些经验还成立、哪些要换？并行策略、混合精度、FSDP、激活重算、分布式 checkpoint、容错原样适用。
三处分歧：数据重（瓶颈常在数据）、形状不齐（负载不均）、模型异构（冻结部分只前向、不占优化器状态，却占显存、要通信）。
例子：Qwen3-VL-8B（MoE 讨论用 30B-A3B）、FLUX.1-dev、Wan2.1-14B；框架 Megatron-Bridge v0.8.0、torchtitan v0.5.0、diffusers v0.44.0；硬件 H100 SXM。单样本 FLOPs 按公式估算，不是实测。
</aside>

---

## 那张账：每篇改的是哪一项

$$\text{FLOPs}_\text{部件} = k_\text{lin} \cdot 2 P_\text{tok} N + k_\text{attn} \cdot 4 L N^2 d$$

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 210}}}%%
flowchart LR
    F1["01 负载画像<br/>三段账"]
    subgraph S1["第一段：数据"]
        F2["02 数据管线"] --> F3["03 变长样本"]
    end
    subgraph S2["第二段：冻结编码"]
        F4["04 冻结模块放在哪"]
    end
    subgraph S3["第三段：主干"]
        F5["05 异构模型怎样切"] --> F6["06 扩散训练目标"]
    end
    subgraph S4["拿它来生成"]
        F7["07 评测与采样"] --> F8["08 步数蒸馏训练"]
    end
    subgraph S5["落地"]
        F9["09 三个框架"] --> F10["10 配置与排障"]
    end
    F1 --> S1 --> S2 --> S3 --> S4 --> S5
```

<aside class="notes" markdown="1">
显存 = $$16\, P_\text{训练} + 2\, P_\text{冻结} + \text{激活}$$。
$$(k_\text{lin}, k_\text{attn})$$ 由冻结的位置决定：训练 (3, 3)、冻结在后 (2, 3)、冻结在前 (1, 1)。
$$N$$ 在样本之间不一样大：03、05；$$2\,P_\text{冻结}$$ 放卡上、分片、offload 还是挪到存储：04、02；数据段的供给速率：02；EMA 的字节、独立时间步的个数：06；验证折合几步训练：07；一次更新几次前向、几个网络：08；把这些排成推导顺序：10。
两条阅读路径：VLM 走 01–04、05 前半、09、10 案例一；生成走 01–04、05 后半、06–09、10 案例二。
</aside>

---

## 一步训练时，卡上住着什么

| torchtitan 8 卡 FSDP 训 FLUX（256²） | 活多久 | 和 LLM 训练比 |
|---|---|---|
| T5-XXL 参数（4.7B，按 block FSDP 分片，只前向） | 整次训练 | **新的** |
| CLIP 与 VAE 参数（每卡一份） | 整次训练 | **新的** |
| 文本嵌入 512 × 4096、latent 32 × 32 × 16 | 一步 | **新的**：每步现算 |
| 加噪 latent、时间步、目标 `noise - latent` | 一步 | **新的** |
| 验证的采样状态（50 步去噪、CFG 5） | 一次验证 | **新的** |
| EMA 权重（torchtitan 默认关，Megatron-Bridge 没有） | 整次训练 | **新的** |

**冻结编码器、每步现算的嵌入、验证与 EMA 是 LLM 训练里没有的**

<aside class="notes" markdown="1">
总纲第「一步训练跑起来时」节的十一行表，这里只留六行新的。相同的几行：DiT 参数 + 梯度 + Adam（11.9B × 16 字节，FSDP 每卡约 22 GiB）、FSDP 临时收齐的一层、激活、数据加载器状态（视频分片更大、恢复更慢）。
256² 只有 256 个图像 token，文本却有 512 个：预先算好时一条文本嵌入 4 MiB，一张图的 latent 32 KiB。
验证与 EMA 都和「拿模型来生成」有关，是扩散训练特有的周期性开销。
</aside>

---

## 01 · 负载画像：一步训练的三段账

**一步 = 数据 + 冻结编码 + 主干；视频涨的是 attention 项**

| 每样本，H100 MFU 0.4 | token | 训练 FLOPs | 时间 |
|---|---:|---:|---:|
| 8B LLM 一条序列 | 4,096 | 201 T | 0.51 s |
| FLUX 1024² | 4,608 | 223 T（编码 4.2%） | 0.60 s |
| Qwen3-VL-8B 三张 1024² 图 | 4,096 | 253 T | 0.64 s |
| Wan 720p 81 帧 | **75,600** | **19.6 P**（attention 72%） | **约 51 s** |

<aside class="notes" markdown="1">
原文 /multimodal-training-workload-anatomy-and-cost-ledger.html。
FLUX 1024²：DiT 前向 59.5 + 14.9 = 74.4 T，训练 223 T；T5 4.84 T、VAE 编码 4.88 T、CLIP 0.01 T，合计 9.7 T，占 4.2%。256² 时按配方的全量激活重算，冻结编码约占一步时间的 12%（每卡 0.44 s / 3.78 s）。
Wan：前向 6.52 P，attention 4.68 P；变了两个量级的是 attention 项（14.9 T → 4.68 P，约 315 倍），线性项只涨 30 倍。主干 49.5 s 加 3D VAE 编码约 1.9 s。
每样本字节：LLM 16 KiB、FLUX 1024² 解码裁剪后 12 MiB、Wan 81 帧 214 MiB、Qwen3-VL 三张图 72 MiB。Wan 一个样本激活不重算 415 GiB、全量重算 39 GiB。
</aside>

<!-- v -->

### 训练一个样本只走一次去噪网络

![FLUX 与 Wan 推理一次生成和训练一个样本的算量，按同一比例画](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-train-vs-infer.svg){: style="max-height: 420px"}

**每样本只取一个时间步：FLUX 是推理的 1/9，Wan 是 1/33**

<aside class="notes" markdown="1">
flow matching 的 $$x_t$$ 在任意时间步都能由干净 latent 和噪声直接算出，每个样本随机取一个时间步、前向一次、反向一次。时间步只改输入数值，不改算量。
</aside>

<!-- v -->

### 冻结的位置决定反向走多远

![Qwen3-VL-8B 第一阶段只训 merger 时，各部件在一步里按几倍前向记账、反向走到哪里](/img/in-post/multimodal-training-workload-anatomy-and-cost-ledger-freeze-reach.svg){: style="max-height: 420px"}

**只训 1.8% 的参数，算量仍是全量的 62%**

<aside class="notes" markdown="1">
第一阶段只训 merger 与 3 个 deepstack merger（约 1.6 亿参数）。视觉编码器冻结在前、只做前向（16.4 T）；语言模型冻结在后，梯度要穿过全部 36 层才到 merger（138.8 T）；合计约 158 T，全量 3 × (17.4 + 67.0) = 253 T。
</aside>

<!-- v -->

### 常见误区

- 「扩散训练和推理一样，每个样本走几十步」——只取一个时间步，FLUX 是推理的 1/9
- 「冻结了 98% 的参数，算力就省了九成多」——算量看梯度穿过多少层：62%

---

## 02 · 数据管线：解码、预处理与预先算好

**处理放得越靠前，训练越省、存储越贵、能重新随机的越少**

| 每样本 | 原始 / 现算 | 预先算好 |
|---|---|---|
| 256² 图像（torchtitan） | 105 KiB | **4.03 MiB**（39 倍） |
| 其中 T5 嵌入 vs latent | | 4 MiB vs 32 KiB（128 倍） |
| cc12m 全集 | 1.07 TiB | 42 TiB，读带宽约 45 倍 |
| Wan 81 帧 720p | 解码后 213.6 MiB | 11 MiB |

<aside class="notes" markdown="1">
原文 /multimodal-training-data-pipeline-decoding-and-latent-caching.html。
结论原文：预先算好**总省显存**（T5-XXL 约 9 GiB 离开训练卡）与每步的编码时间；**算力只在数据被用一次以上时才省**：`flux_dev` 配方只训 0.7 轮，预先算好全集反而多花约 12 GPU·h。
做不了的是每轮重新随机的东西：随机裁剪、翻转、VAE 后验采样被固定在编码那一次；时间步与噪声在训练步里抽，不受影响。CFG 置空存一份空文本的嵌入、加载时按概率替换，与现算逐位相同。
1024² 时 latent 512 KiB，每样本 4.50 MiB，文本嵌入是 latent 的 8 倍；视频 latent 9.23 MiB 加 umT5 嵌入 1.77 MiB。
</aside>

<!-- v -->

### 一个样本在两种管线里的样子

![一个样本在两种管线里的字段与大小](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-sample-fields.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
105 KiB（存储）→ 773 KiB（worker 交出 float32）→ 4.03 MiB（卡上算出 / 预先算好）。
</aside>

<!-- v -->

### 数据加载进程不够：GPU 周期性掉底

![数据加载进程不够时 GPU 周期性等待的时间线](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-loader-timeline.svg){: style="max-height: 400px"}

$$W \ge B \cdot t_\text{cpu} / t_\text{step}$$：不够时每 $$W$$ 步掉一次底，预取缓冲只盖住开头

<aside class="notes" markdown="1">
torchtitan 用一个后台线程取数据，预取 2 个 micro-batch；Megatron-Bridge 的 Wan 每 rank 16 个 worker，TP、CP 组里每个 rank 各读一遍。
断点续训：LLM 存一个整数；torchtitan 按 DP rank 存 Grain 迭代器的状态；Energon 存每个 worker 的 slice 顺序、位置与缓冲区里的样本键（`energon/iter_N/`）。改了 DP 大小两者都拒绝恢复，Energon 可先离线重分。
</aside>

<!-- v -->

### Energon 断点续训：存位置与样本键，不存样本

![一个 Energon worker 读样本、存 checkpoint 与恢复的终态](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-energon-resume-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /multimodal-training-data-pipeline-decoding-and-latent-caching.html 八、3，原文里这张图可以逐步播放。
缩小为 1 个 worker、2 个活动 slice、shuffle 缓冲 3 个；真实是训练时每个 worker 同时打开 16 个 slice（`parallel_shard_iters` 默认值），Wan 配方 shuffle 缓冲 100、打包缓冲 200。
打乱三层：slice 顺序随机、活动 slice 之间按大小加权随机交错读、shuffle 缓冲。
checkpoint 存待开的 slice 列表、每个活动 slice 的 `SliceState`（index、current）、RNG，缓冲里只存样本键；恢复时 `worker_start()` 按键经 `.tar.idx` 重读，`encode_sample` 按调用序号重设种子，结果与不中断时相同。
</aside>

<!-- v -->

### 常见误区

- 「预先算好就省算力」——只过一轮时编码算力相同，0.7 轮时多花约 12 GPU·h
- 「预先算好能把图像数据压小」——256² 时是原始数据的 39 倍，大头是文本嵌入

---

## 03 · 变长样本：分桶、打包与按算量均衡

**token 数决定显存，算量还看 patch 数：装包按 token、分包按算量**

![8 张卡每步 4 包时的计算时间：按 token 数分配与按算量分配](/img/in-post/variable-length-samples-bucketing-and-packing-rank-timeline.svg){: style="max-height: 420px"}

图像包 253.0 T 对文本包 187.8 T（1.35 倍）；按 token 分配最慢的卡多花 15%

<aside class="notes" markdown="1">
原文 /variable-length-samples-bucketing-and-packing.html。
token 数相同的两包：VLM 图像包是文本包的 1.35 倍，视频包 1.8 倍。
一条 4096-token 序列装一个三图样本：视觉编码器 12,288 个 patch，前向 17.4 T、训练 52 T，外加长样本的 attention 约 13 T；装 8 个 512-token 对话时视觉为零。
分包：按每包估算的算量（token 数、各段长度的平方和 $$\sum_i s_i^2$$、各图的 patch 数）用 LPT 分给各卡，或在装包时把算量也当约束。Megatron-Bridge v0.8.0 的 Energon 打包只看 token 数、不跨卡。
</aside>

<!-- v -->

### 同一张照片，三种做法

![同一张 1920×1080 照片在 torchtitan 统一裁剪、diffusers 分桶、Qwen3-VL 原始分辨率三种做法下的尺寸与 token 数](/img/in-post/variable-length-samples-bucketing-and-packing-three-paths.svg){: style="max-height: 470px"}

**1920×1080：裁剪 256、分桶 4,080、原始分辨率 2,040 个 token**

<aside class="notes" markdown="1">
统一裁成方块（torchtitan）：张量规整、各卡等量，丢掉构图、宽高比与小图。分桶（diffusers 11 个等像素预算的宽高比桶，token 数差不到 1.2%）：桶越细缓冲越大，缓冲 ≈ 桶数 × 每卡 batch。打包（Megatron-Bridge 的 Qwen3-VL 与 Wan）：Energon 在每个 worker 里攒 `packing_buffer_size` 个样本 FFD 装箱。
Wan 从 480p 单帧到 720p 81 帧，token 数差 48 倍、算量差 163 倍。
</aside>

<!-- v -->

### FFD 装箱：线段树查第一个放得下的箱子

![8 个样本经 first_fit_decreasing 装成 3 箱：每放一个样本后的线段树与查询路径](/img/in-post/variable-length-samples-bucketing-and-packing-ffd-tree-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /variable-length-samples-bucketing-and-packing.html 五.3，原文里这张图可以逐步播放。8 个样本降序排成 B 4072、E 2100、G 1500、C 1300、D 900、A 512、F 480、H 350；_SegmentTree(8) 的叶子是各箱剩余容量，未开的箱读作 0，内部节点取 max，查询先左后右。B、E、C 在根上就不够，各开新箱；G、F 进第 2 箱，D、A、H 进第 3 箱。结果 4,072、4,080、3,062，占用率 91%。
</aside>

<!-- v -->

### 打包后的样本边界

![一条打包后的 Qwen3-VL THD 序列：token 布局、cu_seqlens 与对齐后的 cu_seqlens_padded、position_ids、labels](/img/in-post/variable-length-samples-bucketing-and-packing-thd-layout.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
`cu_seqlens_padded` 开 CP 时每段补齐到 $$2 \cdot \text{CP}$$；`position_ids` 每段从 0 数，每段最后一个 label 是 -100；视觉编码器按图另有一套。
Wan 打包后 latent 的 batch 维是 1，一包只采一个时间步；loss 按 token 平均，480p 81 帧视频与 6 张图同包时视频占 78%。
</aside>

<!-- v -->

### 拼包的循环：对齐、前缀和、按 offset 复制

![build_mcore_thd_sequence_batch_from_rows 把 A、B、C 拼成一条 THD 序列](/img/in-post/variable-length-samples-bucketing-and-packing-thd-build-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /variable-length-samples-bucketing-and-packing.html 六.2，原文里这张图可以逐步播放。容量 32、CP = 2（对齐到 4）：A 6 → 8、B 13 → 16、C 5 → 8；cu_seqlens = [0, 6, 19, 24]，cu_seqlens_padded = [0, 8, 24, 32]。每个样本从 offset 复制，padding 的 position_ids 接着数，offset 按对齐后长度前进；max_seqlen_q = 16。
</aside>

<!-- v -->

### 常见误区

- 「token 数相同，算量就相同」——图像包多出视觉编码器与长样本 attention，差 1.35 倍
- 「打包后每个样本各自采一个时间步」——一包共用一个 $$\sigma$$

---

## 04 · 冻结模块放在哪：五种放法

**冻结参数只剩权重、前向与搬运三项；编码器离开训练卡才省时间**

| T5-XXL 4.76B，8 卡 FSDP | 每卡显存 | 每步时间 |
|---|---:|---|
| 每卡一份 | 8.87 GiB | 不变（无通信） |
| FSDP 分片 | 常驻 1.35 GiB | 不变：NVLink 收 8.1 GB，藏在计算后 |
| 分片 + offload | 0.25 GiB | 不变：PCIe 再搬 1.2 GB |
| 单独的编码集群 | **0** | 省 0.44 s / 3.78 s（12%），另付一组卡 |
| 预先算好 | **0** | 同样省 12%，另付存储；编码的算力也省 |

<aside class="notes" markdown="1">
原文 /frozen-encoders-placement-and-precompute.html。
冻结的参数不进优化器、不产生梯度，每个只占 2 字节。藏得住的条件：每卡每步过模块的 token 数 $$T > \eta \cdot \text{峰值} / \text{带宽}$$，NVLink 约 1,300、PCIe 约 7,900；T5 的 $$T = 16{,}384$$。
CLIP：每样本 77 个 token，$$T = 2{,}464$$；只有 0.12B 参数，分片只省 0.2 GiB——torchtitan 只分片 T5、不分片 CLIP。
FSDP2 对根模块默认不在前向后重新分片，冻结模块没有反向，根就一直收齐：T5 多 0.25 GiB，umT5 多 2 GiB。
</aside>

<!-- v -->

### 一张卡的显存组成

![T5-XXL 几种放法下一张 H100 的显存组成（torchtitan 训 FLUX.1-dev，按公式估算）](/img/in-post/frozen-encoders-placement-and-precompute-per-gpu-memory.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
1024²、每卡 4 个样本时 $$T = 2{,}048$$，低于 PCIe 门槛：整份 offload 每步多约 0.14 s，分片加 offload 仍藏得住。
</aside>

<!-- v -->

### 冻结在后：省参数侧，不省激活侧

![Qwen3-VL-8B 第一阶段的反向范围与三类参数在源码里的去向](/img/in-post/frozen-encoders-placement-and-precompute-qwen3vl-stage1.svg){: style="max-height: 420px"}

**参数与优化器状态 147 → 18.7 GiB，算量仍是 62%**

<aside class="notes" markdown="1">
冻结在源码里只改一个布尔值 `requires_grad=False`：autograd 不建图、Megatron 的 DDP 不分配梯度 buffer、优化器参数组不收它，都在构造时推出，所以换阶段要重建。
漏关一个参数不报错：torchtitan 的 VAE 编码不在 `no_grad` 里，编码那一刻每卡多存约 15 GiB 激活，整步峰值高约 3 GiB。
四种冻结组合（三张图）：只训 merger 158 T（62%），冻结 ViT 220 T，冻结语言模型约 191 T（76%）。
</aside>

<!-- v -->

### 常见误区

- 「冻结的编码器分片或 offload 一定拖慢每步」——过门槛时藏得住，T5 分片后时间不变
- 「只训 0.16B 参数，算量就小」——冻结在后的 LLM 照样前向、算 dgrad、存激活

---

## 05 · 异构模型怎样切：VLM 与视频 DiT

**VLM 第一段平均变重，修均值；视频一个样本太大，切序列**

![Qwen3-VL-8B 四段流水线的 1F1B 时间线：纯文本、带图不改切分、带图重新切分](/img/in-post/heterogeneous-model-parallelism-vlm-and-video-dit-pp-timeline.svg){: style="max-height: 420px"}

第一段 130 ms + 每张图 44 ms；$$m$$ = 32 时空闲：纯文本 10.4%、带图 29.7%

<aside class="notes" markdown="1">
原文 /heterogeneous-model-parallelism-vlm-and-video-dit.html。
LLM 的切法默认三件事：每层一样重、每个 micro-batch 一样重、一个样本放得进一张卡。VLM 打破前两件，视频 DiT 打破第三件，图像 DiT 一条都没打破。
稳态下流水线按最慢一段的节拍走：第一段平均 196 ms，其余 130、130、117 ms，约 27% 空等，与 $$m$$ 无关。大头是图像数的均值，同样 12 张图平均分只比随机分快 1% 到 3%。
四种方案：重切 6 / 11 / 11 / 8（一步 6.53 → 5.27 s；第一段至少留 deepstack 要的 3 层）；视觉编码器单独一组卡（`DistTrainConfig`，一步 4.64 s）；把图像摊到所有卡（Seed1.5-VL 的做法，要自己实现）；不用流水线。
</aside>

<!-- v -->

### 带图、不改切分：后三段每拍等第一段

![带图、不改切分时 4 段 1F1B 时间线：灰格是空等](/img/in-post/heterogeneous-model-parallelism-vlm-and-video-dit-pp-1f1b-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /heterogeneous-model-parallelism-vlm-and-video-dit.html 三.4，原文里这张图可以逐步播放。10 / 10 / 10 / 6 切分，8 个 micro-batch 图像数 3、0、2、1、0、3、1、2：第一段每个 micro-batch 前向加反向 130 到 262 ms，其余三段 130、130、117 ms。每个前向都要先过第一段，后三段在前向之前空等（F4 时 88、88、101 ms），一步 1,817 ms，纯文本 1,406 ms。第一段只空等 247 ms（纯文本 364），后三段 774、774、882 ms；空闲 36.8%，m = 32 时仍有 29.7%（纯文本 10.4%）。
</aside>

<!-- v -->

### 视频：切序列，不加流水线段

| Wan 14B 720p，一步 1 个样本 | 结果 |
|---|---|
| 一层激活 | 10.4 GiB |
| PP 4 | 只有一个 micro-batch，空闲 75% |
| TP 2 × 数据并行 4 | 每卡 66.2 GiB；一步 1 个样本分不到 4 组 |
| TP 2 × CP 4 | 每卡 51.5 GiB；每步算 3.66 TFLOPs、搬 194 MB，算是搬的 14 倍 |

**CP 没有气泡；双向 attention 顺序切天然均衡**

<aside class="notes" markdown="1">
因果 attention 顺序切是 1 : 3 : 5 : 7；双向顺序切就相等。打包后要按文档切，顺序切最慢的卡是平均的 1.27 倍。
视频 CP 与 LLM 长上下文 CP 同一个量级：Qwen3-8B 128K 序列与 Wan 720p 前向都在 7 P 上下、attention 都占 72%；Wan 是 MHA，同样 token 数多搬 4 倍字节。
图像 DiT：FLUX 12B 用 FSDP 就够；256² 一个样本 768 个 token，CP 2 时搬 K/V 比算 attention 慢 3 倍。
</aside>

<!-- v -->

### 打包序列在 CP 4 下的两种切法

![打包序列在 CP 4 下的两种切法：顺序切时最后一张卡几乎只有图像，按文档切时每张卡持有每个样本的四分之一](/img/in-post/heterogeneous-model-parallelism-vlm-and-video-dit-cp-split.svg){: style="max-height: 520px"}

<!-- v -->

### MoE 的 VLM：视觉编码器与专家各在哪张卡

![30B-A3B 在 8 张卡上：视觉编码器只在第一段，专家摊在每一段](/img/in-post/heterogeneous-model-parallelism-vlm-and-video-dit-moe-placement.svg){: style="max-height: 440px"}

<!-- v -->

### MoE 的 VLM

- 30B-A3B：8 卡 TP 4 × PP 2 × EP 4，每卡每层 32 个专家
- 视觉编码器稠密、只在第一段、只按 TP 切；三张图时是语言模型前向的 54%（8B 是 26%）
- 235B-A22B：256 卡 TP 4 × PP 16 × CP 2 × EP 8
- CP 2 下默认每个 CP rank 编码全部图像：第一段是中间段的 1.48 倍，开 `vision_dp_when_cp` 后 1.27 倍

<!-- v -->

### 常见误区

- 「加大 micro-batch 数就能摊掉图像带来的气泡」——第一段平均变重，不随 $$m$$ 变小
- 「视频 CP 也要头尾配对做负载均衡」——双向 attention 顺序切天然相等

---

## 06 · 扩散训练目标：时间步、CFG 置空、EMA

**三样附加项都不改 FLOP 账：改方差、改数据、按字节记**

| 附加项 | 系统上改什么 | 数 |
|---|---|---|
| 时间步 | 一步里独立 $$\sigma$$ 的个数 | torchtitan 256 个<br/>Megatron-Bridge 默认不随 DP 增长<br/>Wan 一包 1 个 |
| CFG 置空 | 置空时喂什么 | 概率 0.447、两路都空 20%<br/>全零张量 ≠ 空文本嵌入 |
| EMA | 一份 fp32 影子 | 44.3 GiB，分片每卡 5.54 GiB、5.3 ms<br/>checkpoint 133 → 177 GiB |

<aside class="notes" markdown="1">
原文 /diffusion-training-objective-system-costs.html。
时间步：torchtitan 均匀；diffusers 默认均匀、提供 logit-normal 与 mode；Megatron-Bridge 用 logit-normal 加 shift 与混入均匀。loss 加权按 Kish 有效样本数 $$(\sum w)^2 / \sum w^2$$ 折算。
CFG 置空：torchtitan 在数据处理里让 T5、CLIP 各以 0.447 换成空字符串；Megatron-Bridge 的 FLUX 默认不置空、打开时换成全零张量；Wan 不置空。
EMA：`_foreach_lerp_` 5.3 ms、diffusers 的 foreach 写法 10.7 ms，不到一步 3.78 s 的 0.4%。从完整模型构造时每卡 44.3 GiB，加默认配置约 33.9 GiB 的峰值是 78.2 GiB，几乎占满一张卡。放 CPU 时完整副本每步 PCIe 往返约 1.9 s。可以每 $$k$$ 步更新一次、衰减取 $$d^k$$。
</aside>

<!-- v -->

### EMA 与 FSDP 同样分片

![EMA 在 FSDP 分片下每卡持有的状态：分片的影子与完整的影子](/img/in-post/diffusion-training-objective-system-costs-ema-fsdp.svg){: style="max-height: 420px"}

**用分片后的参数构造，影子自动分片：每卡 5.54 GiB**

<aside class="notes" markdown="1">
只在保存 checkpoint 时算做不到：EMA 是整条轨迹的加权和。恢复要带 `optimization_step`，否则衰减从 0 重新爬升。Wan2.1-14B 加 EMA：完整 53.3 GiB，分片每卡 6.66 GiB。
</aside>

<!-- v -->

### 各 rank 抽到的 σ

![各 DP rank 与 micro-batch 抽到的 σ：torchtitan、Megatron-Bridge 默认种子、Wan 打包（示意）](/img/in-post/diffusion-training-objective-system-costs-rng-draws.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
同一个样本被 TP、CP 切到的卡必须抽到同样的值，不同 DP rank 应不同；Megatron-Bridge 默认反过来（`data_parallel_random_init` 关）。FLUX 8 卡 TP 2、DP 4、global batch 16、micro-batch 1：一步只有 4 个独立 $$\sigma$$。
混合精度：时间步在三个框架里都以 bf16 进模型，$$[0.5, 1)$$ 只有 128 个可表示的值。
</aside>

<!-- v -->

### 常见误区

- 「全局 batch 有多大，就有多少独立时间步」——默认各 DP rank 相同，Wan 一包一个
- 「`decay=0.9999` 就是平均最近 1 万步」——30,000 步时窗口约 3,334 步
- 「EMA 可以只在保存 checkpoint 时算」——它是整条轨迹的加权和

---

## 07 · 评测与训练中的采样

**生成模型的评测是一次推理：一次验证约 51 步训练**

| torchtitan `flux_dev` 加上 validator，每 1000 步 | 时间 | 折合训练 |
|---|---:|---|
| 验证 loss（每卡 384 个样本） | 约 15 s | |
| 生成 50 张 256²（50 步 × CFG） | 176 s | |
| 合计 | **192 s** | **51 步，+5%** |
| `save_img_count=-1` | | 363 步，+36% |
| FID-10K | 7.3 GPU·h | 停约 55 分钟；异步每 1000 步 7 张卡 |

<aside class="notes" markdown="1">
原文 /generative-model-evaluation-and-in-training-sampling.html。
验证 loss 只检查单步预测，测不到 50 步采样路径、CFG 与 VAE 解码；看生成质量就要真的生成——一张图 50 步 × CFG 2 = 100 次前向。
生成时每次前向只有 1536 个 token，FSDP 收齐 20.8 GB 参数要 69 ms、比计算的 52 ms 长；按算量只值约 39 步，差的是 all-gather。藏住 all-gather 的门槛约 2,130 个 token：一次生成 2 个以上 prompt。
`flux_dev` 不带 validator，要自己写进配方。Megatron-Bridge 的 FLUX、Wan 每 2000 步、Qwen3-VL 每 500 步只算 32 个迭代的验证 loss，不生成图。
</aside>

<!-- v -->

### 一次验证：逐个 prompt 生成，整个 batch 算 loss

![FluxValidator.validate 一次验证的终态（缩小为 3 个 batch × 4 个样本、save_img_count = 6）](/img/in-post/generative-model-evaluation-and-in-training-sampling-validator-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /generative-model-evaluation-and-in-training-sampling.html 第三章第 2 节，原文里这张图可以逐步播放。缩小为 1 个 rank、3 个 batch × 4 个样本、save_img_count = 6（正文的配方是 12 个 batch × 32 个样本、50 张、8 个 rank）。每次验证重建加载器，itertools.cycle 从 t0 = 0.0625 重新轮转 8 个分层时间步 (k + 0.5) / 8；4 个样本一 batch 时轮转跨 batch（t0–t3、t4–t7、t0–t3），真实 32 是 8 的倍数，每个 batch 排列相同。每个 prompt 先查计数，> 0 才生成一张、计数减 1：batch 0 生成 4 张（6 → 2），batch 1 生成 2 张后在 prompt 6 处 break，batch 2 一张不生成；每张图写一个带序号的文件，六张都在。break 只跳出生成，三个 batch 都算验证 loss；加载器交出 batch 3 后 num_steps = 3 才退出；loss 与元素数跨 rank 求和后相除。源码 torchtitan v0.5.0 models/flux/validator.py。
</aside>

<!-- v -->

### 三种放法

![三种放法的时间线：同步、异步与只算代理指标](/img/in-post/generative-model-evaluation-and-in-training-sampling-sync-async-timeline.svg){: style="max-height: 420px"}

**常见组合：代理指标加异步的正式指标**

<aside class="notes" markdown="1">
同步：不加资源，训练停。异步：评测卡数 = 生成量 × 每张时间 / 间隔的墙钟时间，每 1000 步一次 7 张 H100，每 5000 步一次 1.4 张，训练只付出存 checkpoint 的时间。代理指标：固定时间步的验证 loss、固定 seed 的小图集，每次十几秒，不能代替正式指标。
监控用训练权重，正式指标、选 checkpoint 与发布用 EMA 权重。
</aside>

<!-- v -->

### 指标的算力账

- 特征提取可以忽略：Inception 每张 11 GFLOPs，生成一张 256² 图 1033 T
- 1024² 的 FID-30K 约 157 GPU·h；GenEval 1.6–3.2 GPU·h
- Wan 720p 的 VBench 约 2,166 GPU·h
- FID 估 2048 维协方差：少于 2049 张不满秩；不同样本数的 FID 不能比

<!-- v -->

### 用 EMA 权重验证：store、copy_to、restore

![用 EMA 权重验证时 GPU 与 CPU 上的三份权重（终态，缩小为 3 个标量参数）](/img/in-post/generative-model-evaluation-and-in-training-sampling-ema-swap-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /generative-model-evaluation-and-in-training-sampling.html 第七章第 2 节，原文里这张图可以逐步播放。3 个标量参数：θ = 0.60、−0.20、1.30，影子按 d = 0.9 更新后 0.51、−0.11、1.21。store 把 θ detach().cpu().clone() 到主机内存；copy_to 把影子拷进 unet 参数的同一块显存；log_validation 用 EMA 权重生成；restore 拷回 θ，temp_stored_params 置 None 释放。11.9B 参数 fp32 每份 48 GB，store 加 restore 经 PCIe 2 × 48 GB，按 50 GB/s 约 2 s，验证时多占 48 GB 主机内存。--offload_ema 时影子在主机内存：训练每步 step 前后各搬一次，copy_to 再多一次 48 GB 上行。源码 diffusers v0.44.0 training_utils.py、examples/text_to_image/train_text_to_image.py。
</aside>

<!-- v -->

### 常见误区

- 「扩散模型像 LLM 一样看验证 loss 就够」——测不到采样路径、CFG、VAE 解码
- 「一次验证生成了几百张图，顺手算 FID」——少于 2049 张时协方差不满秩

---

## 08 · 步数蒸馏的训练：三个网络一起训

**学生的梯度 = 教师与 fake 两个回答的差**

![更新 fake 与更新学生，各走几次前向](/img/in-post/few-step-distillation-training-three-networks-two-updates.svg){: style="max-height: 405px"}

更新 fake 5 次前向，更新学生 7 次；学生更新一次合计 27–44 次，是普通训练一步的 7–11 倍

<aside class="notes" markdown="1">
原文 /few-step-distillation-training-three-networks.html。例子是 Wan2.1-14B 480p 81 帧，32,760 个 token，一次前向 1.68 P、4.24 s。
教师说真视频是什么样，fake 说学生现在的视频是什么样。学生一变，fake 就要重新跟，所以更新得更勤：FastGen 4 次 fake 配 1 次学生，FastVideo 5 次配 1 次。
普通训练一步是 4 次前向（开全量重算）。
</aside>

<!-- v -->

### 每卡显存：多出来的主要是 fake

![普通训练、DMD、再加 GAN 判别器时每卡的显存](/img/in-post/few-step-distillation-training-three-networks-memory.svg){: style="max-height: 440px"}

**8 卡 FSDP：43.6 → 66.9 GiB；再开 GAN 是 79.4 GiB，要 16 张卡**

<aside class="notes" markdown="1">
checkpoint 要存学生与 fake 两套，343 GB 对普通训练的 172 GB。Wan2.2 双专家是六个网络，每卡 116.9 GiB，要 CPU offload。
多卡上容易卡死的地方：每个 rank 随机挑的步不同，前向次数不同，FSDP 的 all-gather 就对不上，要补齐到相同次数。
</aside>

<!-- v -->

### 常见误区

- 「有教师就够了」——只有教师的拉力，学生的输出会挤到一点
- 「看学生的 loss 判断好坏」——它没有绝对含义，要直接生成来看；学生只要 4 次前向，可以常做
- 「只存学生就能恢复」——fake 记着学生此刻的分布，两套都要存

---

## 09 · 三个框架：同一个训练步的三种放法

**训练目标是同一行公式，分歧全在这一行之外**

| | torchtitan | Megatron-Bridge | diffusers |
|---|---|---|---|
| 编码器 | 训练卡上每步现算 | FLUX / Wan 离线算好 | 训练卡上，命令行开关 |
| 并行 | FSDP / HSDP / CP | DP / TP / SP / PP / CP / EP | 只有数据并行一维 |
| EMA | `optim.ema`，默认关 | 无 | `EMAModel`（FLUX 脚本没有） |
| 验证 | 采样验证，默认关 | 只算验证 loss | 主进程采样 |
| 适合 | FSDP 放得下的预训练 | 大规模 VLM、MoE、视频 DiT | 微调、LoRA |

<aside class="notes" markdown="1">
原文 /multimodal-training-frameworks-compared.html。
同一行公式：$$x_t = (1-\sigma)\,x_0 + \sigma\,\varepsilon$$，目标 $$\varepsilon - x_0$$，MSE。不同的是 $$\sigma$$ 的分布与这行代码归框架还是归用户脚本。
选型看一个模型能不能整个放进一张卡做前向反向：能，用 diffusers 或 torchtitan；不能，用 Megatron-Bridge，或 NeMo AutoModel、VeOmni（同样能多维切分，直接用 Hugging Face 的模型）。Megatron-Bridge 的独立仓库已转为只读，v0.8.0 是最后一个版本，后续开发并入 Megatron-LM；那边还没有带着它的正式版，也还没有 FLUX 与 Wan。
一个训练步比 LLM 多四个环节：冻结编码、采时间步加噪、EMA、采样验证。
</aside>

<!-- v -->

### 同一个样本，在三个框架里走到哪

![一张 256² 的图和一句话，在三个框架里走到哪](/img/in-post/multimodal-training-frameworks-compared-same-sample.svg){: style="max-height: 420px"}

**进 DiT 的东西一样，差别是冻结编码在哪里做**

<!-- v -->

### 同一个 FLUX 训练任务的配置对象

![同一个 FLUX.1-dev 训练任务在三个框架里的配置对象](/img/in-post/multimodal-training-frameworks-compared-config-objects.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
torchtitan：训练步是通用的 `TrainingEngine`，FLUX 只实现 `preprocess_inputs`（编码、加噪、CP 切分）。Megatron-Bridge：配方是返回 `ConfigContainer` 的函数，provider 把模型结构与并行度放在同一个 dataclass 里，反向与 micro-batch 归 Megatron-Core 的 `forward_backward_func`。diffusers：一个脚本加 accelerate。
</aside>

<!-- v -->

### Megatron 为什么交错 q、k、v

![q、k、v 直接相接再切，没有一张卡能单独算；按组交错后每张卡都齐](/img/in-post/multimodal-training-frameworks-compared-qkv-cut.svg){: style="max-height: 400px"}

<!-- v -->

### 要点

- diffusers 全量微调 FLUX.1-dev：DDP 每卡 177 GiB 放不下，ZeRO-2 约 61 GiB，ZeRO-3 / FSDP 约 22 GiB
- Megatron-Bridge 的 FLUX 8 卡 TP 2 × DP 4：每卡训练状态 38.8 GiB
- Megatron 按 query group 交错 q、k、v，让 TP 等分时每个 rank 拿到完整的组
- FSDP 只是存储、前向前收齐，torchtitan 不需要对齐

<!-- v -->

### 常见误区

- 「三个框架的训练目标不一样」——同一行；不同的是 $$\sigma$$ 的分布
- 「FSDP 分片也要对齐 q、k、v 的边界」——要对齐的只是 TP 的切口

---

## 10 · 配置推导与排障：七步推导

**七步推导，并行排第六：显存按最重的 micro-batch 算**

| | Qwen3-VL-8B SFT，8 卡 | Wan2.1-14B 预训练，32 卡 |
|---|---|---|
| 编码器 | 无冻结模块 | 离线（在线浪费 23%） |
| worker | 2 | 16 → 2（主机内存 462 → 58 GiB） |
| 组批 / 打包 | 一图一文配对 | 容量 1024 → 75,600 |
| 并行 | TP 2 × DP 4、mbs 2 | TP 2 × CP 4 × DP 4，40 层只重算 13 层 |
| 每卡 / 一步 | 59 GiB / 1.46 s | 约 69 GiB / 约 55 s |

<aside class="notes" markdown="1">
原文 /multimodal-training-configuration-and-troubleshooting.html。
七步：① 模型与分辨率 → ② 单样本账 → ③ 编码器放法 → ④ 数据加载进程数 → ⑤ 分桶与打包 → ⑥ 并行方式 → ⑦ 验证、EMA 与随机种子。
Qwen3-VL：像素上限定为 1024²（不定时一张手机照片 11,844 个 token、视觉编码器前向 322 T）；各 rank 随机抽样时步时间多 30%；两个图文样本进同一个 micro-batch 时 78 GiB、超过 72 GiB 的预算，随机 OOM；一图一文配对同时解决两件事。
Wan：在线编码时一个副本编码 8 遍；打包容量比 75,600 短时每包恒为一个样本；按形状分阶段（视频包是图像包的 3.2 倍）；只重算 13 层，快 17%；打开 `data_parallel_random_init`。
</aside>

<!-- v -->

### 一图一文配对：一步从 1.98 秒到 1.40 秒

![一图一文配对前后，四个 rank 一步里分到的样本与计算时间](/img/in-post/multimodal-training-configuration-and-troubleshooting-pairing.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
随机分配平均多花 30%，图里是其中一步（6、4、3、3 个图文样本）。红色的两图同批每卡要 78.0 GiB，超过 72 的预算；配对后最重是一图一文，59.0 GiB。
</aside>

<!-- v -->

### 每卡显存：按最重的 micro-batch 算

![两个案例各种方案的每卡显存与 72 GiB 预算](/img/in-post/multimodal-training-configuration-and-troubleshooting-memory-bars.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
Wan 从 8 卡扩到 32 卡，优化器状态分薄，全部重算时空着 35 GiB。要省出 12.8 GiB、每层省 1.21，至少重算 11 层；留余量取 13 层。
</aside>

<!-- v -->

### 三类故障在 rank × step 上的样子

![三类故障在 rank × step 的忙碌比例上的样子（模拟数据，示意）](/img/in-post/multimodal-training-configuration-and-troubleshooting-signal-grid.svg){: style="max-height: 420px"}

**所有 rank 同时等 → 数据；最慢 rank 随图像数 → 不均；总是同一个 → 慢卡**

<aside class="notes" markdown="1">
一步 = 等数据 + 前向反向 + 等最慢的 rank + 梯度同步 + 优化器。GPU 利用率掉底先指向主机侧：等最慢的 rank 时 NCCL kernel 在自旋、利用率仍是 100%。
</aside>

<!-- v -->

### 看哪个计时器

![一步训练在各 rank 上的时间分段与计时器：Qwen3-VL-8B 的两个 rank 与 Wan2.1-14B 的一个副本](/img/in-post/multimodal-training-configuration-and-troubleshooting-step-timers.svg){: style="max-height: 420px"}

**`forward-backward` 被屏障拉平；看 `forward-compute` 的 min 与 max**

<aside class="notes" markdown="1">
要 `timing_log_level=2`。告警：数据等待超过步时间的 5%；`forward-compute` 的 max / min 超过 1.2 且与形状无关；显存峰值超过 90%；数据状态加载失败；恢复后头 10 步 grad norm 超过中断前均值的 3 倍；独立 $$\sigma$$ 个数小于样本数。
恢复后 loss 先低一截、几百步后回升、grad norm 正常 → 数据状态没恢复；优化器状态没恢复是 loss 上跳加 grad norm 尖峰。
</aside>

<!-- v -->

### 计时器逐个启停：等待落在 `forward-backward` 里

![一步训练里计时器在两个 rank 上逐个启停：rank 3 在 all-grads-sync 开头的屏障上等 rank 0，forward-backward 两边都是 2.014 s](/img/in-post/multimodal-training-configuration-and-troubleshooting-step-timers-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /multimodal-training-configuration-and-troubleshooting.html 五.1，原文里这张图可以逐步播放。rank 0 四个 micro-batch 是图图、图图、图文、图文（0.638 s × 2 + 0.347 s × 2 = 1.97 s），rank 3 是图文 × 3 + 文文（1.10 s）。rank 3 在 `all-grads-sync` 开头的屏障（`barrier_with_L1_time` 默认为真）上等 0.873 s，这段算进 `forward-backward`、不算进 `all-grads-sync`；之后一起做 44 ms reduce-scatter，`forward-backward` 两边都停在 2.014 s；`optimizer` 32 ms 里含 22 ms 的 `params-all-gather`，一步结束在 2.05 s。日志 minmax：`forward-backward` (2014.00, 2014.00)，`forward-compute` (365.67, 656.67)。
</aside>

<!-- v -->

### 常见误区

- 「`forward-backward` 的 min 与 max 几乎相等，说明均衡」——屏障把等待也算了进去
- 「GPU 利用率一直 100%，就不是负载不均」——快卡在 NCCL 上自旋照样 100%

---

## 贯穿全系列的六条线

| 线 | 一句话 |
|---|---|
| 一张账，九次记账 | 每篇把一个机制写成三段账上的一项 |
| 冻结的位置 | 总省参数侧；激活侧看在前还是在后 |
| token 数不等于算量 | 分包差 1.35 倍；第一段变重；CP 顺序切 1.27 倍 |
| 现算还是预先算好 | 存储、算力、随机性三本账；验证时仍要编码器 |
| 多出来的随机量与状态 | 数据位置、$$\sigma$$ 与噪声、置空硬币、EMA 步数 |
| 生成就是推理 | EMA、采样验证、步数蒸馏：都为了拿模型来生成 |

<aside class="notes" markdown="1">
冻结编码的算力在 FLUX 1024² 上占 4.2%，在 Wan 上占 1.9%；256² 按配方的全量重算约占一步时间的 12%——「编码要不要预先算好」在 256² 图像上是时间问题，在视频上是存储与随机性问题。
Wan 32 卡默认只有 8 组独立的 $$(\sigma, \epsilon)$$，打开 `data_parallel_random_init` 才是 32 组。
</aside>

---

## 四个根：像素、冻结模块、形状不齐、扩散三样

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
flowchart TB
    PIX["输入是像素（01）"] --> DATA["数据段供给（02）"] --> PRE["预先算好（02 / 04）"] --> NULL["空文本嵌入（02 / 06）"]
    FROZEN["有冻结模块（01 / 04）"] --> POS["冻结在前或在后（04）"] --> PP["VLM 第一段变重（05）"]
    SHAPE["形状不齐（03）"] --> BAL["按算量分包（03）"]
    SHAPE --> CP["视频切序列（05）"]
    SHAPE --> PP
    DIFF["扩散多出三样（06）"] -.-> NULL
    DIFF --> EVAL["生成即推理（07）"]
    DIFF --> SIGMA["独立 σ 的个数（06）"]
    EVAL --> DIST["步数蒸馏（08）"]
    classDef root fill:#eef6ff,stroke:#5b8fd6
    class PIX,SHAPE,FROZEN,DIFF root
```

---

## 常见误区（一）

- 「图像与 LLM 样本算量同级，训练系统也一样」——差别在算量之外
- 「扩散训练每个样本走几十步」——一个时间步，FLUX 是推理的 1/9
- 「冻结绝大多数参数，算力就省绝大多数」——只训 1.8%，算量 62%
- 「预先算好总能省算力」——只在数据用一次以上时省
- 「预先算好的存储主要是 latent」——256² 时文本嵌入是 latent 的 128 倍
- 「CFG 置空用全零张量就等于空文本」——空文本的嵌入不是零
{: .fragments}

---

## 常见误区（二）

- 「token 数相同的两包算量相同」——图像包 1.35 倍，视频 1.8 倍
- 「分片或 offload 冻结编码器一定拖慢每步」——过门槛时藏得住
- 「加大 micro-batch 数能摊掉 VLM 的气泡」——带图仍 29.7%
- 「视频太长就加流水线段」——PP 4 空闲 75%，CP 4 没有气泡
- 「全局 batch 多大就有多少独立时间步」——数独立 $$\sigma$$
- 「三个框架都有 EMA 与生成验证」——Megatron-Bridge 两样都没有，torchtitan 默认都关
{: .fragments}

---

## 十个出口

| 篇 | 一个数 / 一个公式 |
|---|---|
| 01 | FLUX 223 T、LLM 201 T、Wan 19.6 P；第一阶段 62% |
| 02 | 105 KiB → 4.03 MiB；$$W \ge B \cdot t_\text{cpu} / t_\text{step}$$ |
| 03 | 1.35 倍（视频 1.8 倍）；最慢的卡多 15% |
| 04 | 8.87 → 1.35 GiB；门槛 NVLink 1,300 / PCIe 7,900 |
| 05 | 130 ms + 44 ms / 图；29.7%；Wan CP 4 算是搬的 14 倍 |
| 06 | 0.447；EMA 每卡 5.54 GiB；133 → 177 GiB |
| 07 | 192 s ≈ 51 步；FID-10K 7.3 GPU·h |
| 08 | fake 5 次、学生 7 次前向；每卡 66.9 GiB |
| 09 | 同一行公式；DDP 微调 FLUX 每卡 177 GiB |
| 10 | 七步；59 GiB / 1.46 s；69 GiB / 约 55 s |

---

## 下一步

- **通用训练机制**：《大规模训练工程》——并行、优化器状态、激活重算、checkpoint、容错
- **算法侧**：《多模态》系列——VLM 的训练阶段、flow matching、DiT 与文生图配方
- **推理那一半**：《多模态与生成模型推理》——一次生成的账、单请求 compute-bound
- **往下**：《GPU Kernel 工程》（变长 FlashAttention）、《通信与互联》（all-gather、环形 attention）
- **往旁**：《RL 后训练基础设施》——扩散模型的后训练，rollout 是生成
- 原文总纲：`/multimodal-and-generative-model-training-infrastructure.html`；通关自测在系列总结
