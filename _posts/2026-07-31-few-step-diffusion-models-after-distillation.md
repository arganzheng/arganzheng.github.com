---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（05）：少步模型——步数蒸馏之后，哪些优化还有用"
subtitle: "Few-Step Models: Which Optimizations Survive Step Distillation"
tags: [Diffusion, DiT, Distillation, Few-Step, Inference, FLUX, StreamDiffusion, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-31
---

> **更新 @2026-12-30**：本文引用的是 diffusers v0.44.0（2026-12-29 发布）、SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)在 28 步里挑出能跳的步，快 2 倍左右就到头了。这一篇换一条路：**让模型本身只需要 4 步**。FLUX.1-schnell 和 FLUX.1-dev 的结构、参数量都一样，只是多做了一次训练，叫步数蒸馏，一张图就从 28 次前向变成 4 次。

蒸馏是算法团队的工作，本文不讲怎样训练。这里关心的是推理系统：步数少了 7 倍之后，时间花在哪里变了，前面几篇的优化有的作废、有的照旧，还有的结论反了过来。

本篇要回答的核心问题是：

> **FLUX.1-dev 换成 FLUX.1-schnell，在一张 H100 上快多少，时间花到哪里去了？[^q0] 编译、量化、缓存、多卡这些优化，哪些还有用？[^q1] 「合批不提高吞吐」这条结论，在少步模型上还成立吗？[^q2]**

## 一、总览

本篇先弄清楚步数为什么能降下来，再重算一遍账。账变了，就逐项复核前面的优化。复核完会剩下三个要重新决定的问题：请求要不要合批，多张卡怎么用，能不能做到实时。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先看步数为什么能降，再重算账、逐项复核旧优化，然后重新决定合批、多卡和实时交互，最后看引擎里怎样部署
flowchart TB
    C2["<b>步数怎样从几十变成几步（第二章）</b><br/>• 直接减步会走偏，图变模糊<br/>• 蒸馏：让网络学会直接猜终点<br/>• CFG 也一起去掉"]
    C3["<b>账怎样变（第三章）</b><br/>• FLUX 1/7，Wan2.2 1/20<br/>• 文本编码器和 VAE 占到一到三成"]
    C4["<b>旧优化还剩哪些（第四章）</b><br/>• 失效：靠相邻步相似的、靠 CFG 的<br/>• 不变：只管一次前向的<br/>• CUDA graph：多数情况没有收益"]
    subgraph GN["要重新决定的三件事（第五到七章）"]
        direction TB
        C5["<b>要不要合批（第五章）</b><br/>• 看图多大，不看步数多少<br/>• 512² 快 2 倍，1024² 只快 3%"]
        C6["<b>多张卡怎么用（第六章）</b><br/>• 一张卡已经够快：每张卡各跑各的<br/>• 高分辨率、视频再切开"]
        C7["<b>能不能实时（第七章）</b><br/>• Stream Batch：几帧错开步数拼一批<br/>• 吞吐提高，单帧延迟变长"]
        C5 -->|"单卡填满了，再看多卡"| C6
        C6 -->|"把延迟推到每帧几十毫秒"| C7
    end
    C8["<b>怎样部署（第八章）</b><br/>• 合并好的权重，或者 LoRA<br/>• 步数、CFG 必须按发布者的设置"]
    C2 -->|"步数少了 7 倍，时间都去哪了"| C3
    C3 -->|"瓶颈挪了位置，逐项复核"| C4
    C4 -->|"剩下的优化之外，三个旧结论要重看"| C5
    C7 -->|"落到引擎参数"| C8
    classDef gn fill:#e3f2fd,stroke:#1565c0;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class C5,C6,C7 gn;
    class C2,C3,C4,C8 other;
```

**说明**：

- **步数怎样降**：去噪的路线是弯的，步子一大就走偏；蒸馏教网络直接跳到终点（[第二章](#二步数怎样从几十变成几步)）。
- **账怎样变**：核心问题第一问的答案在这里（[第三章](#三账怎样变)）。
- **旧优化还剩哪些**：核心问题第二问的答案在这里（[第四章](#四旧优化还剩哪些)）。
- **要不要合批**：决定因素是单个请求的计算有没有填满 GPU；核心问题第三问的答案在这里（[第五章](#五要不要合批)）。
- **多张卡怎么用**：从「把一个请求切开」变成「一张卡一个请求」（[第六章](#六多张卡怎么用)）。
- **能不能实时**：StreamDiffusion 的几个做法（[第七章](#七能不能实时streamdiffusion)）。
- **怎样部署**：蒸馏模型不能随便改步数（[第八章](#八怎样部署一个少步模型)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 步数怎样从几十变成几步 | 直接减步为什么不行<br/>蒸馏学的是什么<br/>少步的采样循环<br/>去掉 CFG，常见的少步模型 |
| 三 | 账怎样变 | FLUX 与 Wan2.2 的新账<br/>文本编码器和 VAE 怎样压 |
| 四 | 旧优化还剩哪些 | 逐项对照表<br/>8 步模型的缓存<br/>CUDA graph 的实测 |
| 五 | 要不要合批 | 512² 与 1024² 的实测 |
| 六 | 多张卡怎么用 | 切开一个请求，还是各跑各的 |
| 七 | 能不能实时 | Stream Batch、R-CFG、相似帧过滤、预计算 |
| 八 | 怎样部署一个少步模型 | 权重与 LoRA<br/>步数是合同<br/>四个引擎的支持 |
| 九 | 本文小结 | 规则、数字、落地顺序 |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、步数怎样从几十变成几步

### 1. 直接减步会走偏

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html#2-去噪的一步怎样算)讲过去噪的一步：网络看当前位置，给出方向，沿直线走一小段。如果每次给的方向都指向终点，一步就能走到。实际上它指不准：起点几乎全是噪声，什么图都有可能，网络只能给出**所有可能的图的平均方向**。

拿最小的例子算一遍。假设干净数据只有两种，+1 和 −1。从一个噪声值出发，用不同的步数走：

![去噪路线是弯的，步数太少会走偏](/img/in-post/few-step-diffusion-models-after-distillation-path.svg)

**说明**：

- **绿线是真实路线**，先往下、再拐弯向上，最后到 1。
- **28 步贴着曲线走**，4 个起点都落在 +1 或 −1 上。
- **1 步沿着起点的方向走到底**，永远得到 0，也就是 +1 和 −1 的平均。放到图像上，就是所有可能的图叠在一起，一片模糊。
- **4 步大多走对了**，但从 0.1 出发时停在 0.80，还差一截。真实图像的路线复杂得多，FLUX.1-dev 直接用 4 步，出来的图是糊的。

更好的采样器（DPM-Solver++、UniPC 一类）用前几步的方向估计弯曲程度，能把 50 步降到 15–25 步，不用重新训练。再往下减，就要改模型了。

### 2. 蒸馏：让网络直接猜终点

**步数蒸馏**用一个多步的模型（教师）教出一个少步的模型（学生）。教师从 0.3 出发，走 28 小步到 1.00；学生要学会从 0.3 直接给出 1.00。教师多步走出来的结果，被压进学生的一次前向里。

所以学生的一步和教师的一步计算量完全相同，走的距离不同。原理见算法地图的[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)，这里只列几类做法，后面读模型卡会遇到这些名字：

| 做法 | 学生学什么 | 代表 |
|---|---|---|
| 渐进蒸馏 | 一步走完教师的两步，一轮一轮减半 | Progressive Distillation |
| 一致性模型 | 路线上任何一点，都给出同一个终点 | LCM、sCM（SANA-Sprint） |
| 对抗蒸馏 | 输出让判别器分不出真假 | SDXL-Turbo（ADD）、SD3-Turbo 与 FLUX.1-schnell（LADD） |
| 分布匹配 | 输出的整体分布和教师一致，不要求逐张相同 | DMD2，FastWan、FastH3 都用它 |
| flow map | 从任意时刻直接跳到任意更晚的时刻 | FLUX.3 Klein |

Table: 步数蒸馏的几类做法

代价有三条，选型时要知道：

- **要重新训练**，系统团队只能选用，做不了主；
- **质量以教师为上限，常常略差**。SD3-Turbo 的论文写明，4 步保住了画质，牺牲的是对 prompt 的遵循；SGLang 的文档也提醒，FastH3 在剧烈运动和细节上不如原模型；
- **步数固定**。训练时用哪几个噪声点，推理时就得用哪几个，多走几步不会更好（[第八章](#八怎样部署一个少步模型)）。

### 3. 少步的采样循环

少步模型的采样循环有两种。FLUX.1-schnell 仍然是普通的 Euler 步，σ 依次取 1.0、0.75、0.5、0.25，走到 0。用 DMD 训练的模型多一个动作：**每步先猜出终点，再混入新的噪声，退回到半路**。

![DMD 少步模型的采样循环](/img/in-post/few-step-diffusion-models-after-distillation-renoise.svg)

跟着第一个数看：第 1 步从 0.80 猜终点是 0.35；混入新噪声 −0.40，得到 $$0.243 \times 0.35 + 0.757 \times (-0.40) = -0.22$$，作为第 2 步的输入；第 2 步重新猜，得到 0.46；第 3 步得到 0.50，就是结果。每一次都是重新猜一遍，越猜越准。

SGLang 里对应的循环，只留主干：

```python title="DmdDenoisingStage.forward（SGLang v1.0.1，节选）"
for i, t in enumerate(timesteps):            # FastWan 是 [1000, 757, 522]
    pred_noise = current_model(hidden_states=latent_model_input, timestep=t_expand, ...)
    pred_video = pred_noise_to_pred_video(pred_noise, noise_latents, t, ...)   # 猜终点
    if i < len(timesteps) - 1:
        noise = torch.randn(video_raw_latent_shape, generator=batch.generator[0], ...)
        latents = scheduler.add_noise(pred_video, noise, timesteps[i + 1])     # 退回半路
    else:
        latents = pred_video                  # 最后一步的终点就是结果
```

**说明**：循环里没有第二次前向，因为没有 CFG；每步都要抽一次随机数，所以同一个 seed 要想复现，抽随机数的次数、顺序和形状都不能变。

### 4. CFG 也一起去掉

少步模型几乎都同时做了 guidance 蒸馏：把 CFG 的效果学进一次前向，每步从两次前向变成一次。FLUX.1-dev 早已如此，所以它变成 schnell 只省步数。Wan2.2 原本开着 CFG，变成少步时两项一起省。

三种改步数的方式放在一起看：

| 方式 | 改什么 | 步数 | 每步前向 | 要不要训练 |
|---|---|---|---|---|
| 更好的采样器 | 怎样利用前几步的方向 | 50 → 15–25 | 不变 | 不要 |
| guidance 蒸馏 | 把 CFG 学进网络 | 不变 | 2 → 1 | 要 |
| 步数蒸馏 | 一步跳更远 | 28–50 → 1–8 | 通常 2 → 1 | 要 |

Table: 减少前向次数的三种方式

### 5. 常见的少步模型

| 模型 | 步数 | 形式 | 原模型 |
|---|---:|---|---|
| FLUX.1-schnell | 1–4 | 完整权重 | FLUX.1 系列 |
| FLUX.2 [klein] 4B / 9B | 4 | 完整权重 | FLUX.2 系列 |
| Z-Image-Turbo | 8 | 完整权重 | Z-Image |
| Krea-2-Turbo | 8 | 完整权重 | Krea-2-Raw，约 50 步 + CFG |
| Qwen-Image 2.1 Turbo | 8 | 完整权重 | Qwen-Image 2.1，40 步 |
| FLUX.3 Klein | 16 | 完整权重 | FLUX.3 Klein Base，50 步 + CFG |
| Wan2.2-Lightning / Distill-Loras（T2V、I2V） | 4 | 两个 LoRA，高、低噪声专家各一个 | Wan2.2-A14B，40 步 + CFG |
| FastWan 2.1 / 2.2 | 3 | 完整权重 | Wan2.1-1.3B、Wan2.2-5B |
| FastH3 | 8 | 完整权重，同时改成稀疏 attention | MiniMax-H3，50 步 |

Table: 2026 年底常见的少步图像与视频模型

8 步是图像模型里最常见的选择，4 步更快，质量让步也更多。

## 三、账怎样变

### 1. FLUX：28 步变 4 步

一次前向的 FLOPs 不变，步数除以 7：

| | dev，28 步 | schnell，4 步 | 比例 |
|---|---:|---:|---:|
| DiT 的 FLOPs | 2.08 P | 0.30 P | 1/7 |
| DiT 的时间 | 4.68 s | 0.67 s | 1/7 |
| 文本编码器 + VAE | 0.12 s | 0.12 s | 不变 |
| 合计 | 4.80 s | 0.79 s | 1/6 |
| 一张卡每秒出图 | 0.21 | 1.26 | 6 倍 |

Table: FLUX.1-dev 与 schnell 的账（1024²，单张 H100，MFU 0.45）

DiT 快了 7 倍，总时间只快 6 倍，因为另外两段一点没省。步数越少、DiT 越小，它们占得越多：

![四个模型三段时间的占比](/img/in-post/few-step-diffusion-models-after-distillation-time-share.svg)

FLUX.2 [klein] 4B 上，DiT 只占 72%。就算 DiT 不花时间，最多也只能再快 3.6 倍。

### 2. Wan2.2：40 步变 4 步

Wan2.2-A14B 每步两次前向，40 步是 80 次。换上 4 步的 LoRA，关掉 CFG，只剩 4 次：

$$
40 \times 2 = 80 \;\to\; 4 \times 1 = 4, \qquad 520\ \text{P} \to 26\ \text{P} = \frac{1}{20}
$$

Wan2.2-Lightning 模型卡写的「20 倍加速」就是这个比值。按[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的口径（MFU 0.45，每次前向约 14.6 s）估算：

| | 40 步 + CFG | 4 步 |
|---|---:|---:|
| DiT | 19.5 min | 58 s |
| VAE 解码 | 7 s | 7 s |
| VAE 占比 | 0.6% | 11% |

Table: Wan2.2-A14B 720P 81 帧的估算（单张 H100）

显存没有变：两份专家权重都还在用，53.2 GiB 一点不少。蒸馏省的是时间，放不下的问题照旧。

找得到实测的是 MiniMax-H3（5 秒、1344×768、带音频，4 张 GB300）：原模型 50 步，端到端 33.1 s；FastH3 只要 8 步，端到端 5.2 s，其中去噪 3.84 s，解码 0.56 s 占一成。步数比是 6.25，端到端快了 6.4 倍，稀疏 attention 省下的部分抵消了固定开销。

### 3. 文本编码器和 VAE 怎样压

DiT 不再是唯一的大头，另外两段的优化才开始值得做。以 schnell 和 dev 对比，同样把 VAE 加速一倍（102 → 51 ms）：

- dev：4.80 → 4.75 s，快 1%；
- schnell：0.79 → 0.74 s，快 6%；
- FLUX.2 [klein] 4B：0.43 → 0.38 s，快 13%。

常用的办法：

- **VAE 融合与低精度**：把 GroupNorm 和激活合成一个 kernel，不改结果；改用 bf16 更快，但会改变输出，见[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)。
- **轻量解码器**：用一个小网络模仿 VAE 的解码器，快得多，会丢细节，适合预览。TAESD 管图像，TAEHV 管视频。SGLang 用 `--light-decoder-path` 加载，请求里写 `"vae_decoder": "light"` 才会用，默认还是完整的 VAE。
- **缓存 prompt embedding**：同一个 prompt 换 seed 重复生成时，文本编码器只跑一次。SGLang 默认就开着，上限 512 MiB。

> [!NOTE] Java 经验参照：换算法胜过调参数
>
> 把一个 $$O(n^2)$$ 的算法换成 $$O(n \log n)$$，收益常常超过 JVM 参数、连接池、缓存加起来的总和。步数蒸馏就是这个级别的改动：7 倍，抵得上前几篇的优化叠在一起。
>
> 不同的是，**换完之后，以前的调优会作废一部分**。Java 里换个排序算法，不会让连接池的配置失效；这里却会，因为有些优化利用的正是「步数很多」这件事，下一章逐项看。

## 四、旧优化还剩哪些

### 1. 逐项复核

判断方法只有一个问题：**这项优化靠的是什么前提，蒸馏之后前提还在不在**。

| 优化 | 靠什么 | 在 4 步模型上 |
|---|---|---|
| 跨步缓存（TeaCache 一类） | 相邻两步很像 | **失效**，4 步全在预热期 |
| PipeFusion、DistriFusion | 相邻两步很像，可以用上一步的特征 | **失效**，xDiT 测 schnell 时就没有用它 |
| CFG 并行、CFG gating | 每步有两次前向 | **消失**，只剩一次前向 |
| attention 后端 | 只管一次前向 | 照旧 |
| `torch.compile` | 只管一次前向，形状固定 | 照旧；首次编译的几十秒摊到更短的请求上，更要提前预热 |
| FP8、INT4 量化 | 只管一次前向 | 照旧，但误差没有后续步来修正，质量要重新评测 |
| 稀疏 attention | token 之间有冗余 | **看种类**：免训练的方法要留出前几步全算，4 步里留不出来；和蒸馏一起训练的可以，如 FastH3 |
| 序列并行 | 只管一次前向 | 照旧，用不用要重新算（[第六章](#六多张卡怎么用)） |
| VAE 并行、VAE 分块 | 只管 VAE | 照旧，收益变大 |
| 逐段 offload | 三段不必同时在卡上 | 能用，但**代价变得很显眼** |

Table: 前几篇的优化在少步模型上的取舍

**失效的几项都在利用同一件事**：几十步里有很多步是余量。蒸馏已经把余量拿走了。剩下的几项只关心一次前向怎样算得快，不受影响。

offload 单独说一句。FLUX 三段权重 31.5 GiB，每次生成都搬上卡一遍，至少 1.35 s。原来 4.8 s 的生成加上它，慢不到三成；schnell 只算 0.79 s，搬运的时间反而是计算的 1.7 倍。所以少步模型最好让权重常驻：卡小就用 INT4 压缩，尽量不用 offload。

### 2. 8 步模型的缓存还剩一点

4 步的模型没有可跳的步。8 步的模型还有一点，SGLang 测了 Krea-2 的两个版本（H200，1024²，默认参数的 Cache-DiT，只算去噪）：

| 模型 | 步数 | 不开缓存 | 开缓存 | 加速 |
|---|---:|---:|---:|---:|
| Krea-2-Raw | 50 + CFG | 18.0 s | 6.3 s | 2.9× |
| Krea-2-Turbo | 8 | 1.27 s | 0.92 s | 1.4× |

Table: 同一个模型，50 步与 8 步的缓存收益

8 步里前 4 步是预热，固定全算，能省的只有后面几步。省下 0.35 s，相当于跳过 2 步多，等于拿掉了四分之一的去噪，质量要单独评测。

### 3. CUDA graph：看 GPU 有没有在等 CPU

一种常见的说法是，少步模型每步短、下发开销占比大，所以必须用 CUDA graph。实测并不支持。

CUDA graph 省的是 CPU 逐个下发 kernel 的时间。CPU 和 GPU 是并行工作的，下发慢不慢要看谁等谁：

![CPU 下发与 GPU 执行的先后](/img/in-post/few-step-diffusion-models-after-distillation-launch.svg)

**决定因素是单个 kernel 跑多久，不是一共有几步**。schnell 每步仍是 167 ms 的大计算，GPU 一直忙着，下发得再快也没用。SGLang 在 FLUX.3 上的对比（1024²，batch 1）：

| 卡 | 模型与精度 | 逐个下发 | CUDA graph | 变化 |
|---|---|---:|---:|---|
| GB300 | 16 步，NVFP4 | 0.563 s | 0.436 s | **快 23%** |
| GB300 | 50 步 + CFG，BF16 | 3.103 s | 3.130 s | 没有收益 |
| H200 | 50 步 + CFG，BF16 | 6.845 s | 6.916 s | 没有收益 |
| RTX 5090 | 16 步，NVFP4 | 1.676 s | 1.678 s | 没有收益 |

Table: FLUX.3 文生图开关 CUDA graph 的延迟

只有第一行有收益：卡最快、精度最低，kernel 短到 GPU 开始等 CPU。同样是 16 步，换成慢一些的 5090，收益就没了。它还要多占约 1 GiB 显存，每种分辨率要录一遍。vLLM-Omni 在 Z-Image-Turbo 上也测过：prompt 长度各不相同时，每个请求都要重录，反而从 4.43 s 变成 5.18 s（Intel Arc Pro B70，8 步）。

所以先看利用率：去噪时 GPU 有明显的空闲，再去试 CUDA graph。

## 五、要不要合批

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的结论是：一个 FLUX 1024² 的请求已经填满 GPU，合批不提高吞吐。它的前提是**填满**。图小了，这个前提就不成立。

![小图合批有收益，大图几乎没有](/img/in-post/few-step-diffusion-models-after-distillation-batch.svg)

（数据来自 SGLang v1.0.1 的 FLUX.3 文档，GB300，两个请求。）

**说明**：

- **512² 的图**：图像 token 从 4096 降到 1024。两个请求拼在一起，和一个请求花的时间一样，吞吐正好翻倍。说明只跑一个请求时，GPU 有一半没用上。
- **1024² 的图**：拼在一起只快 3%，每个请求的延迟却从 3.1 s 变成 6.1 s，不划算。
- **和步数没有直接关系**。两行的步数不同，但每一步能不能填满 GPU，由 token 数、模型宽度和卡的速度决定。

所以要合批的是**小图、小模型、快卡**。少步模型常被拿来做这类实时小图，两件事才总是一起出现。FLUX.1-schnell 跑 1024²，每步的计算和 dev 一样大，合批照样没有意义。引擎怎样把请求攒成一批，见[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)。

## 六、多张卡怎么用

dev 用 4 张卡做序列并行，是为了把 4 秒多降到 2 秒以内。schnell 单卡已经 0.8 s，再切开意义就小了。同样 8 张卡，有两种用法：

- **切开一个请求**（序列并行）：延迟变短，但有通信开销，8 张卡达不到 8 倍；
- **一张卡一个请求**（数据并行）：延迟不变，吞吐正好 8 倍。

几组实测：

| 模型 | 配置 | 结果 | 每张卡的效率 |
|---|---|---|---:|
| Krea-2-Turbo，1024²，8 步（H200） | 2 卡，序列并行或张量并行 | 去噪快 1.7 倍 | 85% |
| ^^ | 4 卡，两种各 2 | 去噪快 2.8 倍 | 70% |
| FLUX.1-schnell，2048²，4 步（A100） | 8 卡 Ulysses + 编译 | 约 10 s → 2.4 s | 约 52% |
| FLUX.1-schnell，1024²，4 步（A100） | 8 卡 Ulysses + 编译 | 0.82 s | — |

Table: 少步模型用多卡切一个请求的实测（SGLang 文档、xDiT 归档文档）

2048² 那一行的 10 s 是没有编译的单卡，效率是高估的。即便如此，8 张卡各跑各的，每秒能出 0.8 张；合起来跑一张，每秒 0.42 张。

**默认用数据并行**，两种情况例外：单卡延迟超过了要求（2048² 的图、视频），或者单卡放不下。视频少步模型仍然要切：上一章 FastH3 的 5.2 s 就是 4 张卡一起算出来的。每种切法的通信账见[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)。

## 七、能不能实时：StreamDiffusion

画板上边画边出图、摄像头画面实时换风格，要求每帧几十毫秒。这时模型只有 1–4 步，图是 512²，每一步只要几毫秒，流水线的写法就成了瓶颈。[StreamDiffusion](https://arxiv.org/abs/2312.12491)（2023）是这类系统的原型，四个做法后来被普遍采用。

### 1. Stream Batch：几帧错开步数，拼成一批

画面一帧接一帧地来，每帧要走 4 步。老办法是一帧走完再走下一帧。前面说过，512² 的小图填不满 GPU，应该合批。可是下一帧还没来，拿什么拼？**拿正处在不同步数的几帧来拼**：

![Stream Batch 的 batch 组成](/img/in-post/few-step-diffusion-models-after-distillation-stream-batch.svg)

跟着帧 1 看：它在第 1 次前向里走步 1，第 4 次前向里走完步 4，每次前向都和另外几帧同车。装满之后，每次前向送走一帧，再上来一帧。

论文给出的平均每帧耗时（RTX 4090，512²，用 TensorRT 加速）：

| 去噪步数 | 每帧平均耗时 | 换算成每秒帧数 |
|---:|---:|---:|
| 1 | 10.65 ms | 94 |
| 2 | 16.74 ms | 60 |
| 4 | 26.93 ms | 37 |
| 10 | 62.00 ms | 16 |

Table: StreamDiffusion 不同步数的耗时（论文 Table 1）

**说明**：

- **吞吐提高了，但不是 4 倍**。一次装 4 帧要 26.93 ms，一次装 1 帧要 10.65 ms，batch 变大，时间还是会涨。按串行 4 次估算是 42.6 ms，Stream Batch 快约 1.6 倍。
- **单帧的延迟变长了**。帧 1 要跟着走 4 次前向，$$4 \times 26.93 = 108$$ ms 才出来，串行只要 42.6 ms。它用延迟换吞吐，帧率上去了，画面会滞后几帧。

它看起来很像 LLM 的连续批处理：同一批里，各成员处在不同的阶段。目的不同：LLM 合批是为了分摊读权重的时间，这里是为了填满没用满的算力。

### 2. 另外三个做法

- **R-CFG，省掉无条件分支**。需要 CFG 时，每帧要多算一次。R-CFG 只在第一步算一次无条件分支，后面都复用；更省的版本一次都不算，拿输入图反推一个代替。5 步时，每帧从 64.64 ms 分别降到 36.04 和 31.47 ms。它和[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)里的 CFG gating 是同一个想法。
- **相似帧过滤**。摄像头没动，画面就没变，没必要重新生成。比较这一帧和上一帧的相似度，越像，跳过的概率越大。静态场景下，RTX 4090 的平均功耗从 239 W 降到 120 W。
- **提前算好**。prompt 的 embedding、每步的噪声、采样器的系数都预先算好放在显存里，解码换成轻量的 TAESD。

StreamDiffusion 处理的是一帧一帧独立的图，帧与帧之间没有关系，所以画面会闪。要让前后连贯，就得让新画面看到前面的画面。这是[《自回归视频》](/autoregressive-video-generation-kv-cache-and-sessions.html)的做法。

## 八、怎样部署一个少步模型

### 1. 两种发布形式

**完整权重**：和普通模型一样加载。多数引擎已经按模型内置了步数和 CFG：

```bash
sglang serve --model-path Tongyi-MAI/Z-Image-Turbo      # 默认不开 CFG
```

Z-Image-Turbo 的默认值写的是 `num_inference_steps=9`，实际只跑 8 次前向：最后一步的 σ 已经是 0，不用再算。看步数时要分清是「步」还是「前向次数」。

**LoRA**：在原模型上叠加一个小权重文件。Wan2.2 有两个专家，所以要两个文件，顺序不能反：

```bash
vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers --omni \
  --lora-backend distill \
  --lora-path /path/to/high_noise.safetensors /path/to/low_noise.safetensors
```

`--lora-backend distill` 会在启动时把 LoRA 合进权重，之后没有额外开销，请求里也不用再写 LoRA。SGLang 用 `/v1/set_lora` 分别指定 `transformer` 和 `transformer_2`。

用 LoRA 时，**步数和 CFG 要自己改**：引擎仍按原模型的默认值走 40 步、开 CFG，只是叠了一个 LoRA。这样既不快，图也会坏。

### 2. 步数是合同

多步模型的步数是旋钮，少步模型的步数是训练时就定好的。各引擎对此越来越严：

- FastH3 只接受 8 步，SGLang 收到别的数直接报错；
- FLUX.3 Klein 不接受大于 1 的 `guidance_scale` 和负向 prompt；
- vLLM-Omni 会核对 MiniMax-H3 的 Turbo LoRA 和请求的步数，不一致就拒绝。

因此要检查请求里用户自己传的 `num_inference_steps` 和 `guidance_scale`。从多步模型换过来时，旧客户端往往还写着 50 步。

### 3. 四个引擎的支持

| | SGLang v1.0.1 | vLLM-Omni v0.34.0 | xDiT 0.8.0 | diffusers v0.44.0 |
|---|---|---|---|---|
| 少步图像 | FLUX.2 [klein]、FLUX.3 Klein、Z-Image-Turbo、Krea-2-Turbo、Qwen-Image 2.1 Turbo | FLUX.1-schnell、FLUX.2 [klein]、Z-Image-Turbo | FLUX.1-schnell、FLUX.2 [klein]、SANA-Sprint | 多数模型都能跑，步数自己传 |
| 少步视频 | FastWan、TurboWan、FastH3、Turbo LoRA | FastVideo 的 DMD 权重、Wan 蒸馏 LoRA、FastH3 | — | 加载 LoRA |
| 合并 LoRA | `--lora-merge-mode` | `--lora-backend distill` | — | `fuse_lora()` |
| 轻量解码器 | `--light-decoder-path`，按请求选 | — | — | `AutoencoderTiny` |
| 合批 | `--batching-max-size`，默认 1 | step 级调度器 | — | 自己拼 |

Table: 少步模型在四个引擎里的支持

## 九、本文小结

| 项 | 规则 | 数字 |
|---|---|---|
| 为什么能少步 | 去噪路线是弯的，直接减步会走偏；蒸馏教网络直接猜终点 | 28 步 → 4–8 步 |
| 省多少 | 步数比 × CFG 的 2 倍 | FLUX 1/7，Wan2.2 1/20 |
| 瓶颈挪到哪 | 文本编码器和 VAE | dev 3%，schnell 16%，klein 28% |
| 显存 | 不变 | Wan2.2 两个专家仍是 53.2 GiB |
| 失效 | 靠相邻步相似的、靠 CFG 的 | 4 步模型缓存零收益，8 步 1.4 倍 |
| 照旧 | 只管一次前向的：后端、编译、量化、序列并行，以及一起训练的稀疏 | — |
| offload | 代价变大，权重尽量常驻 | 搬一遍 1.35 s，schnell 只算 0.79 s |
| CUDA graph | GPU 在等 CPU 时才用 | FLUX.3：GB300 + NVFP4 快 23%，其他没有收益 |
| 合批 | 看图多大，不看步数 | 512² 2 倍，1024² 1.03 倍 |
| 多卡 | 默认一张卡一个请求 | 切开一个请求，4 卡效率 70% |
| 实时 | Stream Batch 用延迟换吞吐 | 4 步 26.93 ms 一帧，单帧约 108 ms |

Table: 少步模型的规则与数字小结

**落地顺序**：

1. 先问业务能不能接受少步模型的质量，用自己的 prompt 和原模型盲评，重点看复杂 prompt、文字和剧烈运动；
2. 按模型卡设好步数和 CFG，检查客户端有没有传旧参数；
3. 关掉跨步缓存、CFG 并行和 PipeFusion，权重改成常驻；
4. 重新测一遍三段的时间，VAE 超过一成就去优化 VAE；
5. 小图试合批，大图用多副本；
6. 去噪时 GPU 有空闲，再试 CUDA graph。

少步解决了次数，视频还有另一半问题：一次前向里 75,600 个 token。单卡算得再快，4 步也要一分钟。下一步是把一次前向分给几张卡，见[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)。

## 十、自测

1. FLUX.1-schnell 的步数是 dev 的 1/7，为什么总时间只快 6 倍？

   <details markdown="1">
   <summary>答案</summary>
   只有 DiT 段按步数缩短：4.68 → 0.67 s。文本编码器和 VAE 各只跑一次，合计 0.12 s 不变。所以总时间是 4.80 → 0.79 s，约 6 倍。详见[第三章](#三账怎样变)。
   </details>

2. 干净数据只有 +1 和 −1，为什么一步去噪总是得到 0？

   <details markdown="1">
   <summary>答案</summary>
   起点是纯噪声，两种结果的可能性相同，网络给出的方向指向它们的平均值 0，沿这个方向一步走到底就停在 0。多走几步，每走一段重新判断，才会逐渐偏向其中一个。蒸馏就是让网络直接学会多步之后的结果。详见[第二章](#二步数怎样从几十变成几步)。
   </details>

3. 给 schnell 开 TeaCache（阈值 0.4），和把 VAE 加速一倍，各能快多少？

   <details markdown="1">
   <summary>答案</summary>
   TeaCache 几乎没有收益：4 步里首末两步固定全算，中间的步变化也大。VAE 加速一倍省 51 ms，0.79 → 0.74 s，快 6%；同样的改动在 dev 上只有 1%。详见[第三章](#三账怎样变)、[第四章](#四旧优化还剩哪些)。
   </details>

4. 有人说「少步模型一定要开 CUDA graph」。你会先看什么？

   <details markdown="1">
   <summary>答案</summary>
   看去噪期间 GPU 有没有空闲。CUDA graph 只省 CPU 下发 kernel 的时间，单个 kernel 跑得久时，CPU 早已排好队，省了也不会更快。FLUX.3 的实测里，只有 GB300 加 NVFP4 快了 23%，同样 16 步的 5090 没有变化。详见[第四章](#四旧优化还剩哪些)。
   </details>

5. 《负载画像》说合批不提高吞吐，StreamDiffusion 却靠合批提速。矛盾吗？

   <details markdown="1">
   <summary>答案</summary>
   不矛盾，前提不同。FLUX 1024² 一个请求就填满了 GPU；512² 的小模型填不满，合批用上了空闲的算力。FLUX.3 的实测也是这样：512² 两个请求拼一批快 2 倍，1024² 只快 3%。详见[第五章](#五要不要合批)、[第七章](#七能不能实时streamdiffusion)。
   </details>

6. Stream Batch 用 4 步模型，每次前向 27 ms。一帧从进来到出去要多久？

   <details markdown="1">
   <summary>答案</summary>
   约 108 ms。每帧要跟着走 4 次前向，$$4 \times 27$$。帧率是每 27 ms 一帧（37 fps），但画面滞后约 108 ms。详见[第七章](#七能不能实时streamdiffusion)。
   </details>

7. 给 Wan2.2-T2V-A14B 加载了 4 步的蒸馏 LoRA，速度没变，画面反而变差。可能错在哪里？

   <details markdown="1">
   <summary>答案</summary>
   步数和 CFG 没有改，仍按原模型的 40 步加 CFG 在跑。应当设成 4 步、`guidance_scale = 1`。还要检查两个 LoRA 是否对应正确的专家：高噪声的给 `transformer`，低噪声的给 `transformer_2`。详见[第八章](#八怎样部署一个少步模型)。
   </details>

[^q0]: 单张 H100、1024²：4.80 s 变成 0.79 s，约 6 倍；每秒出图从 0.21 张到 1.26 张。DiT 从 4.68 s 降到 0.67 s，正好 1/7；文本编码器和 VAE 的 0.12 s 没有变，占比从 3% 升到 16%。详见[第三章](#三账怎样变)。

[^q1]: 只管一次前向的都有用：attention 后端、编译、量化、序列并行；稀疏 attention 要和蒸馏一起训练。靠「相邻步相似」的失效：跨步缓存、PipeFusion；靠 CFG 的消失：CFG 并行、CFG gating。offload 的代价变大，搬一遍权重比算一张图还久。CUDA graph 要看 GPU 是否在等 CPU，多数情况没有收益。详见[第四章](#四旧优化还剩哪些)。

[^q2]: 大图仍然成立，小图不成立，和步数没有直接关系。FLUX.3 在 GB300 上，两个 1024² 的请求拼一批只快 3%，两个 512² 的请求快 2 倍，因为小图一个请求填不满 GPU。详见[第五章](#五要不要合批)。
