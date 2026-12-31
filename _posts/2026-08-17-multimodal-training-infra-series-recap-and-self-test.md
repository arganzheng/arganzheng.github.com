---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（11）：系列总结与通关自测"
subtitle: "Multimodal and Generative Model Training: Series Recap and Final Self-Test"
date: 2026-08-17 20:00:00
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期。文中引用的 torchtitan v0.5.0、Megatron-Bridge v0.8.0、diffusers v0.44.0 发布于本文日期之后；Megatron-Bridge 的独立仓库在 2026-12-21 转为只读，v0.8.0 是最后一个版本，后续开发并入 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)。带着它的 Megatron-LM 正式版还没有发布，FLUX 与 Wan 的代码也还没搬过去，所以本文仍用 v0.8.0。

十篇正文回答的是一个问题：**一个能把 LLM 训练跑好的团队，接手 VLM 或者图像、视频生成模型的训练，哪些经验还成立，哪些要换**。本文不讲新内容，只做三件事：

1. 每篇压成一段结论、几个数字和一个常见误解；
2. 把散在各篇里的线索串起来；
3. 给一套自测。各篇末尾的自测检验这一篇读懂了没有，这里检验十篇能不能连起来用。

> **读完这十篇，应该能回答哪些问题？[^q0] 哪些数字要能脱口而出？[^q1] 怎样判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

下图和[总纲的主线图](/multimodal-and-generative-model-training-infrastructure.html#系列的整体主线)是同样的几段，方框里换成了每篇的结论：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：全系列的主线，每个方框是那一篇的结论
flowchart TB
    P01["<b>01 负载画像</b><br/>• 算量看梯度穿过多少层<br/>• 更新的参数少，算量不一定少<br/>• 视频涨的是 attention"]
    subgraph S1["第一段：数据（02–03）"]
        direction LR
        P02["<b>02 数据管线</b><br/>• 预先算好总省显存<br/>• 数据用一遍以上才省算力"]
        P03["<b>03 变长样本</b><br/>• 装包看 token 数，它定显存<br/>• 分包看算量，它定谁最慢"]
        P02 --> P03
    end
    subgraph S2["第二段：冻结编码（04）"]
        P04["<b>04 冻结模块放在哪</b><br/>• 先分片，时间不变、显存省大半<br/>• 冻结在后，省参数侧，不省激活侧"]
    end
    subgraph S3["第三段：主干（05–06）"]
        direction LR
        P05["<b>05 异构模型怎样切</b><br/>• VLM：别让第一段一直偏重<br/>• 视频：切序列，不加流水线段"]
        P06["<b>06 扩散训练目标</b><br/>• 数独立时间步，不数样本<br/>• EMA 放卡上，跟着权重分片"]
        P05 --> P06
    end
    subgraph S4["训好之后：拿它来生成（07–08）"]
        direction LR
        P07["<b>07 评测与采样</b><br/>• 一次验证约 51 步训练<br/>• 正式指标交给另一组卡"]
        P08["<b>08 步数蒸馏的训练</b><br/>• fake 要跟得上学生<br/>• 每卡多 23 GiB，8 卡放得下"]
        P07 --> P08
    end
    subgraph S5["落地（09–10）"]
        direction LR
        P09["<b>09 三个框架的对照</b><br/>• 加噪公式同一行<br/>• 一张卡放不下才要多维切分"]
        P10["<b>10 配置与排障</b><br/>• 按最重的一批算显存<br/>• 按 rank 和样本形状查问题"]
        P09 --> P10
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

所有数字都从三条公式出发：

$$
\text{FLOPs}_\text{部件} = k_\text{lin} \cdot 2 P_\text{tok} N + k_\text{attn} \cdot 4 L N^2 d, \qquad t_\text{sample} = \sum_\text{部件} \frac{\text{FLOPs}_\text{部件}}{\text{峰值} \cdot \eta}, \qquad \text{显存} = 16\, P_\text{训练} + 2\, P_\text{冻结} + \text{激活}
$$

$$(k_\text{lin}, k_\text{attn})$$ 由冻结的位置决定：训练的部件 (3, 3)，冻结在训练模块后面 (2, 3)，冻结在前面 (1, 1)。

| 篇 | 回答的问题 | 要记住的数 |
|---|---|---|
| 01 负载画像 | 一个样本要算多少、占多少、要几秒 | FLUX 1024² 训练 223 T，LLM 4096 token 201 T<br/>Wan 720p 81 帧 19.6 P，attention 72% |
| 02 数据管线 | 编码要不要预先算好 | 256² 每样本 105 KiB → 4.03 MiB<br/>每步省 12% 时间 |
| 03 变长样本 | 样本有大有小，怎样一样忙 | token 数相同，算量差 1.35 倍，视频 1.8 倍<br/>最坏慢 15% |
| 04 冻结模块放在哪 | 不训练的编码器怎样放 | T5 每卡 8.87 → 1.35 GiB<br/>只训 1.8% 参数，算量 62% |
| 05 异构模型怎样切 | 轻重不一、一个样本太大，怎样切 | 带图时空闲停在 29.7%<br/>Wan CP 4：算是搬的 14 倍 |
| 06 扩散训练目标 | 时间步、置空、EMA 各花多少 | EMA 44.3 GiB，分片每卡 5.54 GiB、约 5 ms |
| 07 评测与采样 | 训练中怎样评测 | 一次验证 192 秒 ≈ 51 步<br/>FID-10K 7.3 GPU 时 |
| 08 步数蒸馏的训练 | 三个网络怎样一起训 | 学生更新一次 27–44 次前向<br/>每卡 43.6 → 66.9 GiB |
| 09 三个框架的对照 | 选哪个框架 | DDP 微调 FLUX 每卡 177 GiB，放不下 |
| 10 配置与排障 | 配置怎么推，问题怎么查 | VLM 8 卡：59 GiB、1.46 秒一步<br/>Wan 32 卡：69 GiB、约 55 秒一步 |

Table: 十篇的问题与要记住的数

## 二、逐篇回顾

没有特别说明时，数字按 H100、MFU 0.4 估算，不是实测。

### 1. 第一篇：负载画像

一步训练分三段：CPU 上的数据处理、只算前向的冻结编码、要训练的主干。LLM 训练只有第三段。扩散训练的一个样本只随机取一个时间步，前向一次、反向一次，不走完整的去噪过程。算量由梯度穿过多少层决定，和更新多少参数关系不大。

- **图像**：FLUX 1024² 是 4,608 个 token，前向 74.4 T，训练 223 T；编码只占 4.2%。
- **视频**：Wan 720p 81 帧是 75,600 个 token，训练 19.6 P，连编码一起约 51 秒。
- **VLM**：三张图的样本全量训练 253 T；只训投影层 158 T，是 62%。

**常见误解**：「扩散训练和推理一样，每个样本要走几十步」。训练一个 FLUX 样本只有推理一次的 1/9，Wan 是 1/33。

### 2. 第二篇：数据管线

LLM 的预处理全在离线做完；多模态要决定解码、缩放、编码各放在离线、CPU 还是 GPU 上。放得越靠前，训练越省，存储越贵，每轮还能重新随机的东西越少。三类样本的选法不同：视频预先算，图文样本现算，图像看数据要训几遍、显存够不够。

- **图像的存储几乎全是文本嵌入**：256² 时 T5 嵌入 4 MiB，是 latent 的 128 倍；cc12m 全集从 1.07 涨到 42 TiB。
- **视频相反**：81 帧 720p 解码后 213.6 MiB，预先算好只有 11 MiB。
- **加载进程数**：$$W \ge B \cdot t_\text{cpu} / t_\text{step}$$。不够时，GPU 每 $$W$$ 步空等一次。

**常见误解**：「预先算好就省算力」。数据只训 0.7 轮时，把全集算一遍反而多花约 12 GPU 时。稳定省下的是显存和每步的编码时间。

### 3. 第三篇：变长样本

图像大小不同，视频再乘时长，VLM 再乘图像数，所以样本天生不齐。统一裁成方块最省事，丢掉构图和小图；分桶让同一批形状相同；打包把多个样本拼成一条长序列。打包之后显存齐了，算量还不齐，要再按算量分给各卡。

- **同一张 1920×1080 的照片**：torchtitan 裁成 256 个 token，diffusers 分桶后 4,080 个，Qwen3-VL 按原始分辨率 2,040 个。
- **两包都是 4,096 个 token**：带图的 253 T，纯文本的 188 T。
- **三种分法**：整包按算量分给各卡；装包时把算量也当约束；只把图像重新分给各卡。

**常见误解**：「打包之后每个样本各取一个时间步」。Megatron-Bridge 的 Wan 一包共用一个。

### 4. 第四篇：冻结模块放在哪

冻结的参数每个只占 2 字节，没有梯度和优化器状态。放在模型外面的编码器有五种放法：每卡一份、FSDP 分片、CPU offload、单独的编码集群、预先算好。冻结在模型里面时，看它在训练模块的前面还是后面：在前面，反向不用进去；在后面，梯度要穿过它。

- **T5 的显存**：每卡一份 8.87 GiB，分片 1.35 GiB，分片再 offload 0.25 GiB，时间都不变。
- **搬运藏不藏得住**，看每卡每步过多少 token：NVLink 约 1,300 个，PCIe 约 7,900 个。
- **编码器离开训练卡**，一步快 12%；其中只有预先算好才连编码的算力也省掉。

**常见误解**：「漏关一个 `requires_grad` 会报错」。torchtitan 的 VAE 就漏了，编码那一刻每卡多存约 15 GiB，整步峰值高约 3 GiB，不报错。

### 5. 第五篇：异构模型怎样切

LLM 的切法默认三件事：每层一样重，每个 micro-batch 一样重，一个样本放得进一张卡。VLM 打破前两件：视觉编码器全在流水线第一段，带图时后面几段都在等它。视频打破第三件：只能把一条序列切给几张卡一起算。

- **VLM 的空闲**：第一段 130 ms，每张图再加 44 ms；32 个 micro-batch 时，纯文本空闲 10.4%，带图 29.7%。
- **四种方案**：少给第一段几层，视觉编码器单独一组卡，把图像摊到所有卡，不用流水线。
- **视频**：流水线切 4 段，一步一个样本时空闲 75%；切序列没有这种空闲，每步算的时间是搬数据的 14 倍。

**常见误解**：「多给几个 micro-batch 就能把空闲摊薄」。能摊薄的是开头和结尾的等待；第一段平均偏重，每一拍都要等，摊不掉。

### 6. 第六篇：扩散训练目标对系统的影响

扩散训练多出三样东西，都不加算量。时间步随机取，让 loss 抖得更厉害，要靠一步里有足够多**独立的**时间步来平均。CFG 置空要求数据里准备一份空文本的嵌入。EMA 多一份 fp32 权重，和训练权重一样分片就几乎不花时间。

- **独立的时间步**：torchtitan 一步 256 个；Megatron-Bridge 默认各数据并行 rank 抽到同样的值，扩卡不增加；Wan 一包一个。
- **EMA**：整份 44.3 GiB，分片每卡 5.54 GiB，每步约 5 到 11 ms；checkpoint 从 133 涨到 177 GiB。
- **放 CPU**：整份每步来回搬约 1.9 秒。

**常见误解**：「EMA 可以只在保存 checkpoint 时算」。它是整条训练轨迹的加权平均，保存时手上只有当前这一步的权重。

### 7. 第七篇：评测与训练中的采样

LLM 的验证 loss 几秒就算完，扩散模型的验证 loss 却看不出生成质量，要真的生成。一张图要 100 次前向，所以评测怎样安排，就是一个推理任务怎样安排。常见的组合是：训练卡上只算便宜的代理指标，checkpoint 交给另一组卡算正式指标。

- **同步验证**：每卡生成 50 张图，一次 192 秒，约 51 步训练，每 1000 步多 5%。
- **FID-10K**：7.3 GPU 时。8 张训练卡要停约 55 分钟；异步每 1000 步一次要 7 张卡。
- **小批量生成被通信卡住**：一次前向算 52 ms，收齐权重 69 ms。

**常见误解**：「验证时生成了 400 张图，顺手算个 FID」。FID 要估 2048 维的协方差，少于 2049 张不能用。

### 8. 第八篇：步数蒸馏的训练

几十步生成太贵，常见的办法是再训一个 4 步的学生。学生没有标准答案可对，要靠两个网络的差来告诉它往哪走：教师说真视频是什么样，fake 说学生现在的视频是什么样。学生一变，fake 就要跟着重新学，所以它更新得更勤。

- **算力**：更新 fake 相当于 5 次前向，更新学生 7 次；学生更新一次合计 27 到 44 次，是普通训练一步的 7 到 11 倍。
- **显存**：Wan2.1-14B 480p、8 卡分片，每卡从 43.6 到 66.9 GiB；再开 GAN 判别器要 16 张卡。
- **checkpoint**：学生和 fake 两套都要存，343 GB，普通训练是 172 GB。

**常见误解**：「有教师就够了，fake 可以省」。只有教师的拉力，学生的输出会挤到一点，不同的噪声画出差不多的视频。

### 9. 第九篇：三个框架的对照

三个框架的加噪和 loss 是同一行公式，差别在这一行之外：编码在哪里做，能切几维，一步的代码归框架还是归用户。选型先看一个模型能不能整个放进一张卡做前向反向：能，就用 diffusers 或 torchtitan；不能，就要多维切分。

- **torchtitan**：编码每步现算，FSDP、HSDP、CP；**Megatron-Bridge**：扩散的编码离线，TP、PP、CP、EP 可以组合；**diffusers**：一个脚本，只有数据并行。
- **全量微调 FLUX**：DDP 每卡 177 GiB 放不下，ZeRO-2 约 61 GiB，FSDP 约 22 GiB。
- **同类框架**：NeMo AutoModel、VeOmni 直接用 Hugging Face 的模型，也能多维切分。

**常见误解**：「FSDP 分片也要对齐 q、k、v 的边界」。FSDP 只是分开存，用之前会收齐；要对齐的是张量并行的切口。

### 10. 第十篇：配置推导与排障

配置分七步推，并行方式排在第六步，因为显存要按最重的那个 micro-batch 算，而它由前五步决定。排障要按 rank、按样本形状看：所有卡同时等，是数据；最慢的卡每步不同、跟着图像数走，是负载不均；总是同一张卡，是慢卡。

- **Qwen3-VL-8B，8 卡 SFT**：图像限到 1024²，一图一文配对，TP 2 × DP 4，每卡 59 GiB，一步 1.46 秒。不配对时步时间多 30%，两个带图的样本撞在一起要 78 GiB。
- **Wan2.1-14B，32 卡预训练**：编码离线，打包容量从 1024 改成 75,600，TP 2 × CP 4 × DP 4，40 层只重算 13 层，每卡约 69 GiB，一步约 55 秒。
- **看哪个计时器**：`forward-compute`、`backward-compute` 的最小与最大。

**常见误解**：「GPU 利用率一直 100%，就不是负载不均」。快的卡在等通信时，kernel 照样占着 GPU。

## 三、贯穿全系列的几条线

### 1. 一张账，九次记账

[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的三段账（数据、冻结编码、主干）与三本账（FLOP、字节、秒）是全系列的坐标系，之后每一篇把一个机制写成账上的一项：

- [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)给数据段一个供给条件 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$，并把冻结编码挪到存储上记：每样本 4.03 MiB、全集 42 TiB；
- [《变长样本》](/variable-length-samples-bucketing-and-packing.html)把一包的算量写成线性项、各段长度的平方和 $$\sum_i s_i^2$$ 与各图 patch 数三项之和；
- [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)把冻结参数记成 2 字节，再给分片与 offload 一个藏得住的门槛 $$T > \eta \cdot \text{峰值} / \text{带宽}$$；
- [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)把各段的算量换成流水线的节拍：一步由最慢的一段决定，第一段 = 分到的语言模型层 + 这个 micro-batch 的全部图像；
- [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)不加 FLOPs，加字节（EMA 每参数 4 字节，更新 12 到 32 字节）与方差（独立 $$\sigma$$ 的个数、Kish 有效样本数）；
- [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)把一次验证折成训练步数：51 步、每 1000 步多 5%；
- [《步数蒸馏的训练》](/few-step-distillation-training-three-networks.html)把一次学生更新折成前向次数：27 到 44 次，普通训练一步是 4 次；
- [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)把这张账写成推导顺序，排障时拿实测对账：编码那一刻比账高的显存（VAE 漏关梯度的 15 GiB）、比样本数少的独立 $$\sigma$$，都只有对着账才看得出。

这条线让不同篇的数字能放在一起比：冻结编码的算力在 FLUX 1024² 上只占 4.2%，在 Wan 上占 1.9%；在 256² 上按配方的全量激活重算约占一步时间的 12%——所以「编码要不要预先算好」在 256² 的图像上是时间问题，在视频上是存储与随机性问题。

### 2. 冻结的位置：参数侧与激活侧

冻结一个模块省下的是**参数侧**：梯度 4 字节、fp32 主参数与 Adam 12 字节、wgrad 的那一份计算。省不省得了**激活侧**（前向、dgrad、为反向保存的激活、TP 通信）要看它在训练模块的前面还是后面。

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

[《多模态与生成模型的训练基础设施》](/multimodal-and-generative-model-training-infrastructure.html)把预先算好比作数据库的物化视图：读时省算力，代价是存储与「原表一变就要刷新」。十篇里它出现了五次，每次算的是不同的账：

- [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)：存储账（图像上文本嵌入是 latent 的 128 倍，视频上 latent 占大头）、算力账（只在数据用一次以上时省）、随机性账（裁剪、翻转、VAE 采样被固定）；
- [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)：它是五种放法里的一种，训练卡上为零，每步省 0.44 s（一步 3.78 s）；单独的编码集群同样省这段时间，但只有预先算好连编码的算力也能省；
- [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：CFG 置空要单独存一份空文本的嵌入，全零张量不等价；
- [《三个框架的对照》](/multimodal-training-frameworks-compared.html)：Megatron-Bridge 的 FLUX 与 Wan 都离线，torchtitan 都现算，diffusers 两种都有；
- [《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)：Wan 在线编码时一个副本的 8 张卡各编码一遍，浪费 23%，离线是唯一合理的选择。

[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)补了一个容易漏的代价：预先算好之后，验证时生成图仍然要编码器。

### 5. 多出来的随机量与状态

LLM 训练的一步由 batch 决定，状态是权重、优化器与一个数据位置整数。扩散与多模态训练多出几样随机量和状态，每一样都要决定在哪抽、存不存、恢复时怎样接上：

- 数据位置：[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)里 torchtitan 按 DP rank 存迭代器状态、Energon 存位置加缓冲区里的样本键，两者都不能直接改 DP 大小后恢复（Energon 有离线重分命令）；[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)里数据状态缺失只打日志、从头读，表现是恢复后 loss 先低一截再回升。
- 时间步与噪声：[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)要求同一样本在 TP、CP 上相同、在 DP 上不同；Megatron-Bridge 默认反过来，各 DP rank 相同，[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)的 Wan 32 卡因此只有 8 组独立的 $$(\sigma, \epsilon)$$，打开 `data_parallel_random_init` 才是 32 组。
- CFG 置空的硬币：现算时在数据加载进程里抛，预先算好时仍在加载时抛、替换成那一份空文本嵌入。
- 步数蒸馏的 fake：它记着学生此刻的分布，恢复时要和学生一起加载，不能从教师的权重重来（[《步数蒸馏的训练》](/few-step-distillation-training-three-networks.html)）。
- EMA 的步数：恢复时丢了 `optimization_step`，衰减从 0 重新爬升，影子被当前权重覆盖。

### 6. 生成就是推理

扩散模型训练有三样东西要「拿模型来生成」，它们是这类训练特有的周期性开销：

- [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)的 EMA 多一份 fp32 权重，存在的目的就是拿来生成与发布；
- [《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)把评测当成一次推理任务来放：一张图 100 次前向，FSDP 下小 batch 生成被 all-gather 卡住，正式指标的算力 99.9% 以上在生成；监控用训练权重，正式指标用 EMA 权重；
- [《步数蒸馏的训练》](/few-step-distillation-training-three-networks.html)的学生在训练时就要自己先生成几步，拿自己的输出当输入，否则训练和推理对不上；好处是学生只要 4 次前向，评测便宜到可以在训练卡上经常做；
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
    DIST["<b>步数蒸馏（08）</b><br/>• 三个网络，学生先自己生成"]
    SHAPE --> BAL
    SHAPE --> CP
    SHAPE --> PP
    FROZEN --> POS --> PP
    PIX --> DATA --> PRE --> NULL
    DIFF -.-> NULL
    DIFF --> EVAL
    DIFF --> SIGMA
    EVAL --> DIST

    classDef root fill:#eef6ff,stroke:#5b8fd6,color:#222
    class PIX,SHAPE,FROZEN,DIFF root
```

| 概念 | 在哪几篇 | 各讲什么 |
|---|---|---|
| 三段账与 $$(k_\text{lin}, k_\text{attn})$$ | 01–10 | 01 建账<br/>02–08 各记一项<br/>10 写成推导顺序，拿实测对账 |
| 冻结的位置 | 01、04、05、10 | 01 给倍数<br/>04 给源码开关与四种组合<br/>05 看流水线第一段<br/>10 对账 `requires_grad` |
| token 数与算量 | 03、05、06、10 | 03 一包差 1.35 倍<br/>05 第一段与 CP 的不均<br/>06 一包一个时间步<br/>10 按最重的 micro-batch 算显存 |
| 预先算好 | 02、04、06、09、10 | 02 算存储、算力与随机性<br/>04 是五种放法之一<br/>06 存空文本嵌入<br/>09 看哪家离线<br/>10 Wan 离线 |
| 上下文并行 | 03、05、09、10 | 03 补齐到 $$2 \cdot \text{CP}$$<br/>05 按文档切、藏得住的条件<br/>09 哪家支持<br/>10 Wan TP 2 × CP 4 |
| 独立的时间步 | 03、06、10 | 03 一包一个<br/>06 种子与有效样本数<br/>10 打开 `data_parallel_random_init` |
| 数据状态 | 02、10 | 02 两种状态，改 DP 大小要离线重分<br/>10 恢复后 loss 跳变 |
| EMA | 06、07、09、10 | 06 算字节与放法<br/>07 正式指标用它<br/>09 哪家有<br/>10 周期性耗时 |
| 采样验证 | 07、08、09、10 | 07 折合 51 步<br/>08 学生便宜，可以常做<br/>09 各做到哪<br/>10 异步代理评测 |
| 一次更新几次前向 | 01、08 | 01 训练是 3 次，全量重算 4 次<br/>08 fake 5 次、学生 7 次 |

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
| 蒸馏少步模型只要教师和学生两个网络 | 学生的梯度是教师与 fake 两个回答的差 | 还要一个 fake，更新得比学生勤；每卡多约 23 GiB | [《步数蒸馏的训练》](/few-step-distillation-training-three-networks.html) |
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

   ViT 冻结在前，1 倍 16.4；merger 训练，3 倍 3.0；语言模型冻结在后，线性层 2 倍 124.0、attention 3 倍 14.8，合计约 158 T。全量 $$3 \times (17.4 + 67.0) = 253$$ T，第一阶段是 62%。语言模型那部分确实是约三分之二（138.8 / 201），但 ViT 冻结在前只剩 1 倍（省三分之二），两部分合起来是 62%；attention 的反向全是 dgrad，一点不省。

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

   $$11.9\text{B} \times 4$$ 字节 = 47.6 GB = 44.3 GiB；分片每卡 5.54 GiB。每卡 1.49B 参数：$$1.49\text{B} \times 12 / 3.35\ \text{TB/s} \approx 5.3$$ ms，24 字节约 10.7 ms，不到一步 3.78 s 的 0.4%。完整副本每卡 44.3 GiB，加上默认配置约 33.9 GiB 的峰值是 78.2 GiB，几乎占满 H100 的 79.6 GiB，再有碎片和通信缓冲就放不下。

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

   [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)与[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)：编码保持离线（每样本 11 MiB），在线时一个副本 8 张卡各编码一遍，浪费 23%（[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)）。《配置推导与排障》：worker 16 → 2，每节点主机内存 462 → 58 GiB；打包容量从 1024 改成 75,600（8 的倍数，CP 4 按文档切成 $$2 \cdot \text{CP}$$ 块），否则每包恒为一个样本，并按形状分阶段（视频包是图像包的 3.2 倍）。[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)：副本内仍是 TP 2 × CP 4，加 DP 4；不用 PP（一步样本少，空闲 27% 到 75%）。[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：一包一个时间步、各 DP rank 种子相同，GBS 32 只有 8 组独立的 $$(\sigma, \epsilon)$$，打开 `data_parallel_random_init` 后 32 组。《配置推导与排障》：DP 4 分薄了优化器状态，40 层全部重算改成只重算 13 层，快 17%，每卡约 69 GiB，一步约 55 s。[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)：训练中只算验证 loss，生成放异步代理评测（约 0.8 张卡）。

   </details>

4. 给一个 torchtitan 的 FLUX 训练加上 EMA 与正式的 FID 评测。显存、每步时间、checkpoint、恢复、评测各要考虑什么？三个框架里谁现成有？

   <details markdown="1"><summary>答案</summary>

   [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)：用 FSDP 分片后的参数构造 `EMAModel`，影子同样分片，每卡 5.54 GiB、每步约 5 ms；从完整模型构造则每卡 44.3 GiB，放不下；checkpoint 133 → 177 GiB，恢复要带 `optimization_step`；不能只在保存时算。[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)：监控用训练权重的代理指标，正式 FID 用 EMA 权重，异步从 checkpoint 加载 EMA，免掉 `store` / `restore` 的 96 GB PCIe 搬运；FID-10K 每 1000 步要 7 张 H100，或每 5000 步 1.4 张。[《三个框架的对照》](/multimodal-training-frameworks-compared.html)：torchtitan 有 `optim.ema` 与生成验证（默认都关，验证不会换上 EMA 权重）；diffusers 有 `EMAModel`（FLUX 脚本里没有）；Megatron-Bridge 两样都没有，只算验证 loss。[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)：验证、checkpoint、EMA 的耗时都要单独计时，否则表现为步时间周期性变长。

   </details>

5. 「冻结一个模块能省多少」在[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)、[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)、[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)里各给出什么答案？把它们合成 Qwen3-VL-8B 第一阶段的一份完整的账。

   <details markdown="1"><summary>答案</summary>

   《负载画像》给算量：冻结在前 1 倍、冻结在后线性层 2 倍 attention 3 倍，合计 158 T，是全量 253 T 的 62%，MFU 0.4 时每样本 0.40 s（全量 0.64 s）。《冻结模块放在哪》给显存与源码：参数与优化器状态 147 → 18.7 GiB；ViT 在前不建图、不存激活，语言模型在后要建图、存激活、做 TP 的 dgrad all-reduce；`freeze()` 在冻结视觉不冻结投影时把 merger 与 3 个 deepstack merger（1.6 亿参数）设回可训练，要在包 DDP 之前调。《异构模型怎样切》给流水线：视觉编码器没了反向，每张图从 44 ms 降到 14.7 ms，$$m = 32$$ 时图像让一步多 21%（全量 44%），第一段仍是瓶颈。合起来：省下的主要是显存与参数侧的计算，激活侧、通信与流水线结构都还在。

   </details>

### C. 面试题（8 题）

1. 你的团队能把 LLM 训练跑到 40% MFU。现在接手一个 VLM 和一个文生视频模型的训练，哪些经验还成立、哪些要换？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 原样成立：并行策略、混合精度、FSDP、激活重算、分布式 checkpoint、容错；单样本算量也同级（FLUX 1024² 223 T 对 LLM 201 T），视频高两个量级（19.6 P）；(2) 多了数据段：每个样本要解码缩放，一段 720p 视频解码后 214 MiB，worker 数按 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$ 与主机内存算，或者离线编码；(3) 多了冻结编码段：只前向、每参数 2 字节，五种放法，冻结在后不省激活侧；(4) token 数不等于算量：分桶、打包、按算量分包；(5) 模型异构：VLM 的视觉编码器让流水线第一段变重，视频一个样本放不进一张卡要 CP；(6) 扩散多出时间步、CFG 置空、EMA 与生成验证，不改 FLOPs，改方差、数据管线与字节；(7) 排障要按 rank 与样本形状看。
   **追问方向**：VLM 第一阶段只训 merger 为什么还有 62% 的算量；为什么 GPU 利用率 100% 也可能在等；预先算好什么时候不省算力。
   **好答案与一般答案的区别**：一般答案说「数据更重、模型更大」；好答案先给出三段账与同量级的算量，再逐项说出每段多了什么、各自的数字与对应的系统改动。

   </details>

2. Qwen3-VL 第一阶段冻结视觉编码器和语言模型、只训 merger。算量、显存、通信、流水线上各省了多少？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 可训练参数 1.6 亿、1.8%；(2) 算量 158 T，是全量 253 T 的 62%：ViT 冻结在前只剩 1 倍前向、不建图，语言模型冻结在后线性层 2 倍、attention 3 倍；(3) 显存：参数与优化器状态 147 → 18.7 GiB，但语言模型的激活照存；(4) 通信：TP 的 dgrad all-reduce 照做，梯度同步只剩 merger；(5) 流水线：视觉编码器每张图 44 → 14.7 ms，第一段仍是瓶颈，图像让一步多 21%；(6) 源码：`requires_grad=False` 在构造时决定梯度 buffer 与优化器参数组，换阶段要重建。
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

8. 给你一个训好的视频 DiT（14B），要蒸馏成 4 步。要准备什么，多少卡，怎样知道训坏了？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 三个网络：教师冻结，学生和 fake 都要训，fake 描述学生现在的输出；(2) 算力：更新 fake 5 次前向、学生 7 次，学生更新一次合计 27–44 次，是普通训练一步的 7–11 倍；(3) 显存：480p、8 卡分片时每卡 66.9 GiB，比普通训练多 23.3 GiB，主要是 fake 的权重与优化器状态；开 GAN 要 16 张卡，Wan2.2 六个网络要 CPU offload；(4) 多卡：随机挑的步不同，各 rank 的前向次数要补齐，否则卡在 all-gather；(5) checkpoint 存学生与 fake 两套；(6) 步数表训练和推理要一致，跟着权重一起发布；(7) loss 看不出好坏，要常生成：画面越来越像是教师的拉力没被抵消，亮度来回摆是 fake 跟不上。
   **追问方向**：为什么不直接让学生去拟合教师的输出；学生的输入为什么要用它自己生成的，而不是真视频加噪；少步之后推理那边哪些优化失效。
   **好答案与一般答案的区别**：一般答案说「用教师教学生」；好答案说清梯度是两个网络的差，再给出前向次数和每卡显存。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十篇各讲什么<br/>知道三段账、冻结在前与在后、分桶与打包、`cu_seqlens`、CP、EMA、FID 这些名词<br/>知道「扩散训练每个样本只走一次去噪网络」 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一个模型 × 分辨率 × 帧数 × 图像数 × GPU，能算出三段的 FLOPs、显存与时间，判断瓶颈在哪一段<br/>能按[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)的七步推出一份配置 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释每个反直觉结论为什么成立（只训 1.8% 参数却有 62% 算量、预先算好不一定省算力、加 micro-batch 摊不掉 VLM 的气泡、全局 batch 不等于独立时间步数、GPU 利用率 100% 也在等）<br/>能在三个框架里定位每个机制 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应的那一篇，再回该篇正文。

## 六、下一步

十篇算的是 VLM 与扩散模型**训练**里和 LLM 训练不同的那一层：数据段、冻结编码段、形状不齐与异构的切分、扩散多出的三样东西、生成评测与步数蒸馏。以下方向与它紧邻，但不在范围内：

- **LLM 训练的通用机制**：并行策略、优化器状态、激活重算、分布式 checkpoint、容错与可观测。它们在[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)；本系列每处对照只复述最小集，[《配置推导与排障》](/multimodal-training-configuration-and-troubleshooting.html)在它的配置顺序与监控指标之上加了多模态的几步。
- **VLM 与扩散模型的结构、数学与训练配方**：视觉编码器与 connector、对齐训练的阶段、DDPM 与 flow matching、DiT 与文生图配方。它们在算法地图的[《多模态》](/multimodal-from-vision-encoders-to-diffusion.html)系列，例如[《VLM 的训练：数据、阶段与评测》](/vlm-training-recipe-data-stages-and-evaluation.html)与[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)；本系列只用「冻结哪个模块、一个样本多少 token、训练取一个时间步」这些结论。
- **推理与 serving**：一次生成的三段账、单请求 compute-bound、跨步缓存、序列并行推理、扩散服务的调度。它们在[《多模态与生成模型推理》](/diffusion-model-inference-infrastructure.html)系列；本系列的[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)只算生成在训练里占多少时间、该放在哪。
- **数据工程本身**：抓取、去重、过滤、caption 重写、数据配比。文本的部分在[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)；图像与视频数据的清洗与标注本站没有单独的系列，本系列从「样本已经在 WebDataset 分片里」开始。
- **存储系统**：对象存储、并行文件系统、checkpoint 的写入带宽。它们在[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)；本系列只算预先算好的缓存有多大、每步要读多少字节。
- **kernel 与通信的实现**：变长 FlashAttention、环形 attention、all-gather 与 all-to-all 的算法。它们分别在[《GPU Kernel 工程》](/gpu-kernel-engineering.html)与[《通信与互联》](/communication-and-interconnect-for-ai-infra.html)；本系列只用它们的接口、带宽与藏得住的条件。
- **扩散模型的后训练与 RL**：Diffusion-DPO、奖励微调、Flow-GRPO 一类的系统，rollout 是生成、训练是本系列的这一套。rollout 与训练怎样共享一组 GPU 在[《RL 后训练基础设施》](/rl-post-training-infrastructure.html)。
- 本系列在整张地图上的位置（计算栈的「引擎」，与[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)同层，是训练主线的另一半）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《多模态与生成模型的训练基础设施：从一个 batch 到一次训练》](/multimodal-and-generative-model-training-infrastructure.html)。

[^q0]: 十个：一个样本要算多少、占多少、要几秒；latent 与文本嵌入要不要预先算好；样本有大有小，怎样让各卡一样忙；冻结的编码器怎样放；视觉编码器拖慢流水线、视频一个样本放不下，怎样切；时间步、CFG 置空、EMA 各花多少；训练中怎样评测而不拖慢训练；蒸馏一个少步模型要多少算力和显存；选哪个框架；配置怎么推、问题从哪查。详见[第一章](#一总览系列回答的问题与主线)的表与[第二章](#二逐篇回顾)。
[^q1]: 算量：FLUX 1024² 训练 223 T，LLM 4096 token 201 T，Qwen3-VL 三张图 253 T，只训投影层 158 T（62%），Wan 720p 81 帧 19.6 P。数据：256² 每样本 105 KiB → 4.03 MiB。分包：token 数相同，算量差 1.35 倍。冻结：T5 每卡 8.87 → 1.35 GiB，门槛 NVLink 约 1,300、PCIe 约 7,900 个 token。切分：带图空闲 29.7%；Wan CP 4 算是搬的 14 倍。EMA 每卡 5.54 GiB、约 5 ms。一次验证约 51 步；FID-10K 7.3 GPU 时。蒸馏：fake 5 次、学生 7 次前向，每卡 66.9 GiB。两份配置：VLM 8 卡 59 GiB、1.46 秒；Wan 32 卡 69 GiB、约 55 秒。详见[第一章](#一总览系列回答的问题与主线)、[第二章](#二逐篇回顾)。
[^q2]: 用第五章的自测：A 组 10 题计算至少对 8 题，B 组 5 题综合至少对 4 题，C 组 8 道面试题每题说出一半以上要点；D 组的表给出「读过」「掌握」「能教人」三级各自的表现。详见[第五章](#五通关自测)。
