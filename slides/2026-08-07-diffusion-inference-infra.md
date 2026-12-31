---
layout: slides
title: "多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成"
subtitle: "系列精华 · 十二篇正文每篇一页：先放得下，再算得快；图片作为输入，和图片作为输出"
permalink: /slides/diffusion-inference-infra.html
series: diffusion-inference-infra
date: 2026-08-07 23:30:00 +0800
author: arganzheng
description: "《多模态与生成模型的推理基础设施》系列的分享用幻灯片：一张图让 LLM 服务多花多少；画一张图、做一段视频要算多少；单卡、跨步缓存、少步模型、多卡并行、稀疏 attention、自回归视频各改账上的哪一项；排队与准入、全模态服务、三个引擎的选择、配置评测与排障。"
theme: white
transition: slide
---

## 图片的两种位置，两套推理系统

| | 作为输入：看图回答 | 作为输出：画图、做视频 |
|---|---|---|
| 结构 | 视觉编码器 + LLM | 文本编码器 + DiT + VAE |
| 瓶颈 | 逐个生成时卡在读显存 | 卡在算力 |
| 步与步之间 | KV cache，越来越长 | 几乎不留 |
| 合批 | 吞吐大涨 | 大图几乎不涨 |
| 要跑多久 | 不知道 | 请求一到就能算 |

**看图：LLM 的经验都有效，账变大。画图：大半要重来**

<aside class="notes" markdown="1">
总纲：/diffusion-model-inference-infrastructure.html。
三个让人意外的数：12 张图的提问，首 token 前是纯文本的 20 倍；画一张 1024² 图的计算量是 7B 模型写 1000 个 token 的 150 倍，时间却差不多；5 秒 720p 视频单卡 17 分钟。
</aside>

---

## 主线：先放得下，再算得快

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
flowchart LR
    subgraph S1["一、先算账"]
        direction TB
        P01["01 理解类负载"] --> P02["02 负载画像"]
    end
    subgraph S2["二、一张卡上变快"]
        direction TB
        P03["03 单卡执行"] --> P04["04 跨步冗余"] --> P05["05 少步模型"]
    end
    subgraph S3["三、一次前向太大"]
        direction TB
        P06["06 多卡并行"] --> P07["07 稀疏 attention"] --> P08["08 自回归视频"]
    end
    subgraph S4["四、组织成服务"]
        direction TB
        P09["09 serving 形态"] --> P10["10 全模态服务"]
    end
    subgraph S5["五、上线"]
        direction TB
        P11["11 三个引擎"] --> P12["12 配置与排障"]
    end
    S1 --> S2 --> S3 --> S4 --> S5
```

<aside class="notes" markdown="1">
第二段三篇的代价依次变大：03 大多不改公式，04 画面变一点，05 换一个模型。第三段主要为视频准备：一次前向有 75,600 个 token，4 步也要一分钟。
</aside>

---

## 一个公式，每篇改一项

$$t = t_{\text{编码}} + T \cdot g \cdot \dfrac{2P_{tok}N + 4LN^2d}{\text{峰值}\times\text{MFU}\times\text{卡数}\times\text{效率}} + t_{\text{解码}}$$

| 篇 | 改哪一项 | 幅度 |
|---|---|---|
| 03 单卡 | MFU、峰值 | 编译 1.56×，FP8 再快三到四成 |
| 04 跨步缓存 | 真正算的步数 | 图像 1.75×，视频 2–3× |
| 05 少步 | $$T$$ 和 $$g$$ | FLUX 1/7，Wan2.2 1/20 |
| 06 多卡 | 卡数 × 效率 | 4 卡 2.63×，视频 8 卡 6.7× |
| 07 稀疏 | attention 项 | 只算三成，整段 1.55× |

<aside class="notes" markdown="1">
g 是 CFG：1 或 2。N 是 token 数，P_tok 是一个 token 经过的参数量。各篇的加速不能直接相乘：每项只作用在一部分时间上，有的还互斥。
</aside>

---

## 01 · 理解类负载：一张图多花多少

**贵的不是编码，是编码以后的 token**

| Qwen3-VL-8B，H100 | 输入 token | 编码 | prefill | KV |
|---|---:|---:|---:|---:|
| 纯文本 | 1,000 | — | 32 ms | 141 MiB |
| 1 张 1024² 图 | 1,224 | 13 ms | 39 ms | 172 MiB |
| 12 张 1024² 图 | 12,488 | 156 ms | 493 ms | 1,756 MiB |
| 1 分钟视频 | 11,960 | 106 ms | 468 ms | 1,682 MiB |

<aside class="notes" markdown="1">
原文 /vlm-inference-what-an-image-costs-in-llm-serving.html。按公式推算，MFU 0.45。
一张图：编码相当于 417 个文本 token，自己再占 1,024 个。50 GiB 的 KV 能同时放 243 个纯文本请求，12 张图的只有 28 个。最有效的办法是限制分辨率和张数。
</aside>

<!-- v -->

### 12 张图分两步：用到哪几张，编码哪几张

![12 张图的请求分两步调度与执行](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-chunked-encoder-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第四章，图可以逐步播放。每步最多 8192 个 token。第 1 步编码第 1–8 张，404 ms；第 2 步编码第 9–12 张，245 ms。同一批里正在输出的请求也要等这么久。
</aside>

<!-- v -->

### 四层缓存，都按图片内容的哈希查找

![一张图在 vLLM 里的四层缓存](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-cache-layers.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
越靠后省得越多，也越难命中。前缀缓存省编码、prefill 和 144 MiB 的 KV，要求图之前的 token 全部相同：固定内容和图放前面，问题放后面。
</aside>

<!-- v -->

### 编码器单独部署：图多才值得

![12 张图在同卡部署与 E + PD 部署下的时间线](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-epd-timeline.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
首 token 649 → 572 ms。4 个编码实例 39 ms 编完，传 384 MiB 又花约 40 ms。单张小图一次传输就抵消了。换成 Qwen3.5-9B，要传的只有四分之一。
</aside>

---

## 02 · 负载画像：画一张图要算多少

**一个请求就能占满算力**

| | FLUX.1-dev 1024² 28 步 | Wan2.2 5 秒 720p 40 步 |
|---|---|---|
| token 数 | 4,608 | **75,600** |
| 一次前向 | 74.3 T | 6.5 P |
| attention 占比 | 20% | **72%** |
| 去噪总计算量 | 2.1 P | 520 P |
| 三段权重 | 31.5 GiB | 64.4 GiB |
| H100 单卡 | 4.8 s | 17 分钟（官方实测） |

<aside class="notes" markdown="1">
原文 /diffusion-inference-workload-anatomy-and-cost-ledger.html。4.8 秒按 MFU 0.45 算。
每步把全部 token 重算一遍：每读 1 字节权重做约 3,100 次运算，H100 的分界是 295，LLM 逐个生成约为 1。
</aside>

<!-- v -->

### 去噪：6 个数怎样从噪声变成干净的 latent

![去噪循环里 6 个数从纯噪声变成干净 latent](/img/in-post/diffusion-inference-workload-anatomy-and-cost-ledger-denoise-steps.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
一步 = 一次前向，加采样器的一次乘加。用 CFG 的模型一步要两次前向。
</aside>

<!-- v -->

### 三段不必同时在卡上

![三段都常驻与逐段放置两种做法的显存对比](/img/in-post/diffusion-inference-workload-anatomy-and-cost-ledger-memory-timeline.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
FLUX 三段 31.5 GiB，轮流上卡峰值 22.5 GiB。Wan 的 VAE 不分块解码要 107 GiB，最容易溢出。
</aside>

<!-- v -->

### 和 LLM 站在分界线的两边

![H100 roofline 上的 LLM decode、FLUX 与 Wan](/img/in-post/diffusion-inference-workload-anatomy-and-cost-ledger-roofline.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
左边卡在读显存，右边卡在算力。所以合批不涨吞吐，量化变快靠计算单元，多卡只为延迟。
</aside>

---

## 03 · 单卡执行：先放下，再算满

**编译是不改公式的手段里收益最大的一项**

| FLUX 28 步 | 时间 | 说明 |
|---|---:|---|
| H100 不优化 | 6.71 s | MFU 0.31 |
| + 编译 | **4.30 s** | MFU 0.49 |
| + FA3 | 约 3.9 s | 图像上 attention 只占两成 |
| + FP8 | 约 2.8 s | 估算 |
| 4090，bf16 加 offload | ≥ 19.7 s | 三段轮流上卡 |
| 4090，INT4 | **6.1 s** | DiT 22.2 → 6.1 GiB |

<aside class="notes" markdown="1">
原文 /single-gpu-diffusion-execution-attention-compile-quantization-offload.html。INT4 在 H100 上不提速：没有 INT4 计算单元，只省显存。视频的顺序相反，先换 attention 后端，再量化线性层。
</aside>

<!-- v -->

### 逐层预取：看一层算得久还是搬得久

![逐层预取的两条 stream：FLUX 与 Wan](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-prefetch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第二章，图可以逐步播放。Wan 一层算 730 ms、搬 29 ms，几乎免费；FLUX 在 H100 上一层算 2.7 ms、搬 16 ms，慢 6 倍。
</aside>

<!-- v -->

### FA3 为什么快：取数、相乘、softmax 重叠

![FA2 的串行执行与 FA3 的重叠执行](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-fa3-overlap.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
FA3 是 FA2 的 1.5–2 倍，只用于 Hopper。图像端到端省一成，视频省三成。
</aside>

<!-- v -->

### Wan 的 VAE：一次解一个 latent 帧

![Wan 3D VAE 按 latent 帧分块解码](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-vae-time-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第三章，图可以逐步播放。峰值从 107 GiB 降到约 5.3 GiB。
</aside>

---

## 04 · 跨步冗余：中段的步可以不算

**加速比 ≈ 总步数 ÷ 真正算的步数**

![TeaCache 阈值 0.4 在 28 步里的累积量与决策](/img/in-post/timestep-redundancy-caching-and-step-skipping-accumulate.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /timestep-redundancy-caching-and-step-skipping.html。28 步算 16 步，1.75 倍；视频 2–3 倍。缓存的是残差，不是输出。首尾几步固定全算。少于 10 步不开。
</aside>

<!-- v -->

### 为什么能跳：中段相邻两步几乎一样

![FLUX.1 28 步相邻两步的残差幅度比](/img/in-post/timestep-redundancy-caching-and-step-skipping-change-rate.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
开头 1.21，中段约 1.0，结尾 0.89。开头定构图，结尾补细节。
</aside>

<!-- v -->

### 快和像，各方法不一样

![FLUX.1-dev 50 步各方法的耗时与 PSNR](/img/in-post/timestep-redundancy-caching-and-step-skipping-latency-psnr.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
约 2 倍加速：TeaCache 20 dB，SeaCache 27 dB。多半是细节不同的另一张图，总体画质变化不大。文字和细纹理先坏。
</aside>

<!-- v -->

### 一起用时要注意

- **CFG、双专家**：每路、每个专家各一份状态，混用会偏色
- **多卡**：跳不跳要一起决定，否则卡死
- **少步模型**：不开，一步都省不下来

---

## 05 · 少步模型：28 步变成 4 步

**收益最大的一项，代价是换了一个模型**

![四个模型三段时间的占比](/img/in-post/few-step-diffusion-models-after-distillation-time-share.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /few-step-diffusion-models-after-distillation.html。FLUX 4.80 → 0.79 秒：去噪是 1/7，编码和解码的 0.12 秒不变，占比从 3% 升到 16%。Wan2.2 从 80 次前向变成 4 次。
</aside>

<!-- v -->

### 蒸馏：让网络直接猜终点

![去噪路线是弯的，步数太少会走偏](/img/in-post/few-step-diffusion-models-after-distillation-path.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
直接减步会走偏。蒸馏以后 CFG 也一起去掉。
</aside>

<!-- v -->

### 旧优化还剩哪些

| 照旧 | 失效 |
|---|---|
| attention 后端、编译、量化 | 跨步缓存 |
| 序列并行 | PipeFusion |
| 和蒸馏一起训练的稀疏 | CFG 并行、CFG gating |
| | 免训练的稀疏 |

**只问一句：它是不是靠相邻步相似，或者靠 CFG？**

<!-- v -->

### 合批看图多大，不看步数

![小图合批有收益，大图几乎没有](/img/in-post/few-step-diffusion-models-after-distillation-batch.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
FLUX.3 在 GB300 上：512² 两个一批快 2 倍，1024² 只快 3%。小图一个请求填不满 GPU。
</aside>

---

## 06 · 多卡并行：只为延迟，不为省钱

**有 CFG 先切 CFG，剩下的卡切 token**

![切一个请求换延迟，各跑各的换吞吐](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-purpose.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html。FLUX 4 卡 1.63 秒，2.63 倍，每张图从 4.30 卡秒变成 6.52。Wan2.2 官方 8 卡 6.7 倍。
</aside>

<!-- v -->

### Ulysses：换成按 head 分，算完再换回来

![Ulysses 两次 all-to-all 的终态](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-ulysses-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第四章，图可以逐步播放。每层每卡传 4(p−1)/p² × Nd 个数。token 越多，通信占比越小：图像约 10%，视频约 2%。
</aside>

<!-- v -->

### PipeFusion：借上一步的 K、V 填满流水线

![PipeFusion 流水线与 K/V 槽位的终态](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-pipefusion-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第六章，图可以逐步播放。每步只传 28 MB，适合慢互联、多步的图像模型。只有 xDiT 支持，少步模型不能用。
</aside>

<!-- v -->

### 同一个 14B 视频模型，九种切法

![九种切法的时间与显存](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-layouts.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
SGLang 在 GB200 上的实测。4 卡：CFG 2 × 序列并行 2 快 3.51 倍，只用 Ulysses 4 是 3.13 倍，张量并行 4 是 2.62 倍。
</aside>

---

## 07 · 视频的稀疏 attention：让一次前向少算

**难处不在挑哪些不算，在让 GPU 真的跳过**

| | 数字 |
|---|---|
| attention 成为大头 | token 数超过约 $$6d$$ |
| 分数矩阵 | 一层 425 GiB，存不下 |
| 只算三成 | 每步快 2.03× |
| 前 30% 的步全算 | 整段 1.55× |
| 同样 90% 稀疏 | 0.86× 到 10.45×，看 kernel |

<aside class="notes" markdown="1">
原文 /video-diffusion-long-sequence-attention-and-sparsity.html。没动的 28% 线性层决定上限。免训练的方法前几步要全算，PSNR 从 16.5 到 25.8 dB。
</aside>

<!-- v -->

### 重排：让要算的格子聚到一起

![斜线掩码经置换变成对角块](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-layout-permute-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第六章，图可以逐步播放。只能整块跳：原顺序 16 块都有要算的格子，一块也跳不掉；重排后只剩 4 块。
</aside>

<!-- v -->

### 固定规则：按 tile 滑动的窗口

![按 token 滑与按 tile 滑的窗口](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-sta-tiles.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
按 tile 滑，窗口正好落在整块上。只看形状，时间可以预先知道。
</aside>

<!-- v -->

### 训练出来的：先粗算，再细算

![VSA 的粗算与细算](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-vsa-coarse-fine.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
少步模型只能用和蒸馏一起训练的稀疏，例如 FastH3 的 VSA。
</aside>

---

## 08 · 自回归视频：一段一段生成，边算边放

**有了历史，KV cache 和会话就回来了**

![双向与自回归的首帧时间](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-first-frame.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /autoregressive-video-generation-kv-cache-and-sessions.html。首帧 103 秒 → 0.69 秒，5 秒视频的计算量是双向模型的 3.5%。
</aside>

<!-- v -->

### 段内互相看，段间只看前面

![双向、块因果与逐 token 因果的可见范围](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-mask.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
已经生成的段不再变，K、V 可以存下来。
</aside>

<!-- v -->

### 滚动窗口：满了就丢最老的一段

![rolling KV cache：窗口 3 段、生成 5 段的终态](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-rolling-kv-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第五章，图可以逐步播放。每个 token 184 KB，一段 0.86 GB，21 帧的窗口 6 GB，之后不再增长。
</aside>

<!-- v -->

### 一张 H100 只带一个会话

![一张卡能服务几个实时会话](/img/in-post/autoregressive-video-generation-kv-cache-and-sessions-sessions.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
显存放得下 10 份 KV，但生成一段要 0.706 秒，播放只有 0.75 秒。会话必须粘在一张卡上。
</aside>

---

## 09 · serving 形态：时长事先能算

**卡数 = 每秒请求数 × 每张图的卡秒**

| 每秒 100 张 FLUX 1024² | 每张 | 满负荷要几张卡 |
|---|---:|---:|
| 不优化 | 6.71 s | 671 |
| 编译 | 4.30 s | 430 |
| + FA3、FP8 | 约 2.8 s | 约 280 |
| schnell，4 步 | 0.79 s | **79** |
| 4 卡切一张图 | 1.63 s | **652** |

<aside class="notes" markdown="1">
原文 /diffusion-serving-shapes-batching-disaggregation-and-cost.html。4 卡更快，每张图却占 6.52 卡秒。实际要多留 10%–20%。池子越大排队越短：都跑到 90%，1 张卡 p99 排队 81 秒，64 张卡 1 秒。
</aside>

<!-- v -->

### 短的先做

![先来先做与短的先做](/img/in-post/diffusion-serving-shapes-batching-disaggregation-and-cost-fifo-sjf.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
平均等待 239 → 12.5 秒。要加老化，否则长请求一直轮不到。
</aside>

<!-- v -->

### 会超时就不收

![三种准入做法的结果](/img/in-post/diffusion-serving-shapes-batching-disaggregation-and-cost-slo-admission.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
流量多 25%：来者不拒 214 个按时；会超时就拒绝 1384 个；先减步数再拒绝 1545 个。共 1549 个。
</aside>

<!-- v -->

### 按步合批：中途可以进出

![按步边界收人与放人、队头挡住后面兼容的请求](/img/in-post/diffusion-serving-shapes-batching-disaggregation-and-cost-step-batch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第四章，图可以逐步播放。形状、CFG、quality、LoRA 都相同才能合。大图合批没有收益，小图少步才值得。
</aside>

<!-- v -->

### 三段分离：省显存，分别扩缩

![三段同卡与分开的显存](/img/in-post/diffusion-serving-shapes-batching-disaggregation-and-cost-stage-memory.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
单个请求不会变快。去噪和解码的配比从 150 : 1 到 1 : 1，看步数和卡数。
</aside>

---

## 10 · 全模态服务：一个请求经过几个模型

**做一块交一块，第一声从 6.46 秒到 0.52 秒**

![整段交接与分块交接的时间线](/img/in-post/omni-modality-serving-stages-and-streaming-chunk-timeline.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /omni-modality-serving-stages-and-streaming.html。Qwen3-Omni 三段：想、说、出声。总时间只少 6%。三类计算方式要三种调度：逐个 token、一步步去噪、一次算完。
</aside>

<!-- v -->

### 第一块攒几帧才不断

![第一块要攒几帧才不断](/img/in-post/omni-modality-serving-stages-and-streaming-first-chunk.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
第一块能播的时间，不短于第二块的生成时间。每帧 16 ms 要 5 帧，33 ms 要 11 帧；也可以逐块加大。
</aside>

<!-- v -->

### 按最慢的一段配卡

![GLM-Image 两段的三种配卡](/img/in-post/omni-modality-serving-stages-and-streaming-glm-placement.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
一张卡先后跑 59 卡秒，各配一张 68，推理段合批、按 1:9 配 38。拆开本身不省，能合批才省。
</aside>

<!-- v -->

### 被打断：历史里只留用户听到的

![打断以后历史里留下的部分](/img/in-post/omni-modality-serving-stages-and-streaming-barge-in.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
三段都停、清空缓冲、报告播放位置、截断历史。播到 1850 ms，留 4 个 token。
</aside>

---

## 11 · 三个引擎：同一个请求走三条路

**先查目标模型支持什么，再看场景，最后压测**

| | SGLang Diffusion | vLLM-Omni | xDiT |
|---|---|---|---|
| 怎样看扩散 | 放进 LLM 服务的结构 | 多段流水线里的一段 | 只做并行 |
| 谁排队 | rank 0 的 `Scheduler` | `DiffusionEngine` | 没有 |
| 模型代码 | 重写 | 重写 | 用 diffusers 的 |
| 适合 | 对外服务、实时视频、Mac | 多段模型、语音 | 离线多卡 |

<aside class="notes" markdown="1">
原文 /diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html。SGLang v1.0.1、vLLM-Omni v0.34.0、xDiT 0.8.0。例子：vLLM-Omni 的 FLUX.1-dev 没有序列并行，要 4 卡降延迟就排除了。
</aside>

<!-- v -->

### 同一个请求的七步

![同一个请求在三个引擎里的七步](/img/in-post/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit-side-by-side.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
SGLang 的调度器在 rank 0 的 worker 里；vLLM-Omni 的在 worker 之外；xDiT 每张卡跑同一份程序。
</aside>

<!-- v -->

### xDiT 只换 attention 的 processor

![xDiT 只把 attention 的 processor 换掉](/img/in-post/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit-processor-swap.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
不用写权重映射，所以跟新模型最快；也因此没有融合 kernel 这类优化。
</aside>

---

## 12 · 配置：从代价最小的开始

**算账 → 单卡 → 降精度 → 少算 → 加卡 → 少步**

![FLUX.1-dev 一张图的去噪时间，从不优化到缓存和少步模型](/img/in-post/diffusion-inference-configuration-evaluation-and-troubleshooting-waterfall.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /diffusion-inference-configuration-evaluation-and-troubleshooting.html。每秒 100 张、p99 3 秒：单卡约 1.9 秒，211 张卡。Wan2.2 两分钟内返回：8 卡全部优化约 480 卡秒，单卡 4 步约 65 卡秒，先评测 4 步的画质。
</aside>

<!-- v -->

### 画质：像不像，和好不好，分开测

![各种改动的 PSNR](/img/in-post/diffusion-inference-configuration-evaluation-and-troubleshooting-psnr-line.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
不该改变画面的改动，和原图比；本来就会改变画面的，看总体指标、最差的 10% 和人工盲评。只改舍入也能低到 18.8 dB；INT4 只有 21 dB，画质基本没掉。
</aside>

<!-- v -->

### 利用率 100%，不等于算力用满

![eager 与编译后的 GPU 时间轴](/img/in-post/diffusion-inference-configuration-evaluation-and-troubleshooting-util-vs-mfu.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
GPU-Util 只说明一直有 kernel 在跑。不优化 MFU 0.31，编译后 0.49，利用率都接近 100%。
</aside>

<!-- v -->

### 出了问题先查什么

| 现象 | 第一步 | 第二步 |
|---|---|---|
| p99 变长，p50 不变 | 慢的是不是没预热过的形状 | 排队时间 |
| 图片出伪影 | 同一个 seed，关掉缓存 | 换回 bf16 |
| 显存溢出 | 是不是在 VAE 解码 | 有没有特别大的请求 |

**一次只关一项；运行时的状态要提前采**

---

## 贯穿线：两个根，两个转折

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 210}}}%%
flowchart TB
    CB["瓶颈在算力（02）"] --> NB["大图合批没用（09）"]
    CB --> QP["量化靠计算单元（03）"]
    CB --> SP["多卡切 token（06）"]
    SIM["相邻两步很像（04）"] --> CACHE["跨步缓存（04）"]
    SIM --> PF["PipeFusion（06）"]
    FEW["少步模型（05）"] -. "失效" .-> CACHE
    FEW -. "失效" .-> PF
    FEW --> AR["自回归视频（08）"]
    AR -. "时长不再可预知" .-> NB
    classDef root fill:#eef6ff,stroke:#5b8fd6
    classDef turn fill:#fff0f0,stroke:#c0504d
    class CB,SIM root
    class FEW,AR turn
```

<!-- v -->

### 每样东西活多久

| 活多久 | 典型对象 |
|---|---|
| 一次前向 | Q、K、V，中间激活 |
| 相邻几步 | 缓存的残差、PipeFusion 的旧 K、V |
| 整次生成 | latent、文本 embedding、固定掩码 |
| 整个会话 | **自回归视频的 K、V，6 GB** |
| 常驻 | 权重、编译结果、LoRA |

**跨请求又属于某个用户的大块状态，只有会话的 K、V**

<aside class="notes" markdown="1">
编译结果、稀疏掩码、估算的时长都由形状决定，所以要把分辨率限制在几种之内。步与步之间能复用的分两种：文本 embedding 这类本来就不变，复用没有误差；残差和旧 K、V 是用旧值冒充新值，会改变画面。
</aside>

---

## 常见误区（一）

- 「VLM 慢是因为编码器重」：大头是图片 token 的 prefill
- 「FLOPs 按参数量算」：FLUX 11.9B，一个 token 只经过 6.45B
- 「权重减半，时间减半」：瓶颈不在读显存
- 「INT4 在 H100 上也快」：它没有 INT4 计算单元
- 「缓存无损，少步模型也能开」：画面会变；4 步零收益
- 「加速比可以相乘」：每项只作用在一部分时间上
{: .fragments}

---

## 常见误区（二）

- 「attention 稀疏到三成，就快三倍」：整段 1.55 倍
- 「多卡切请求能省卡」：每张图更贵
- 「并发上去吞吐不涨是 bug」：大图就是这样
- 「扩散没有 KV cache」：自回归视频有
- 「同一个 seed 一定同一张图」：同一套配置才行
- 「PSNR 低于 30 dB 不能上线」：它只量像不像
{: .fragments}

---

## 下一步

- **算法侧**：《多模态》里讲扩散的三篇，DDPM、flow matching、DiT
- **往下**：《GPU Kernel 工程》讲 FlashAttention；《通信与互联》讲 all-to-all
- **往旁**：《大模型推理系统揭秘》，推理主线的另一半
- 总纲：`/diffusion-model-inference-infrastructure.html`
- 自测在《系列总结与通关自测》
