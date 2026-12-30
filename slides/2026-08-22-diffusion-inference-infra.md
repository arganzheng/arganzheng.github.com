---
layout: slides
title: "多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成"
subtitle: "系列精华 · 十篇正文每篇一页：理解类补一本账，生成类每一类优化都记回《负载画像》的那张账"
permalink: /slides/diffusion-inference-infra.html
series: diffusion-inference-infra
date: 2026-08-22 23:30:00 +0800
author: arganzheng
description: "《多模态与生成模型的推理基础设施》系列的分享用幻灯片：VLM 一张图的编码、prefill 与 KV 账，编码缓存与 E / P / D；一次 DiT 前向算术强度 3,100 对 LLM decode 的 1、单卡的无损与有损优化、TeaCache 一族的跨步缓存、视频长序列 attention 的稀疏化、序列并行 / CFG 并行 / PipeFusion 为什么不是 TP、少步与自回归、serving 的卡数公式、SGLang Diffusion / vLLM-Omni / xDiT 对照、配置与排障。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> 先算清一次请求的**三本账（FLOPs、字节、秒）**，再看每一类机制在账上的哪一项做交换。

**图片作为输入（VLM）**：LLM serving 全部成立，多一个只跑一次的编码段。**图片作为输出（扩散）**：一切从一个数字出发：**一次 DiT 前向的算术强度是 3,100 FLOP/字节，LLM decode 约为 1**——

| 于是 | 与 LLM serving 相反 |
|---|---|
| 单请求就在算力屋顶上 | 优化的是 FLOPs 与 MFU，不是字节 |
| 多卡是为了切短一个请求的墙钟 | 不是为了装下权重 |
| 调度面对的是时长完全可预测的批任务 | 不是不可预测的流 |

<aside class="notes" markdown="1">
总纲：/diffusion-model-inference-infrastructure.html。
01 理解类：编码器约占首 token 前计算的 1/4，贵在 image token 的 prefill 与 KV。
02 三段：编码 / DiT × 步数 / VAE。
</aside>

---

## 那张账：生成类九篇各改公式的哪一项

$$t = t_{txt} + g \cdot T_{eff} \cdot \dfrac{2P_{tok}N + 4LN^2d \cdot s^{-1}}{\text{峰值}\cdot\eta\cdot p\cdot e(p)} + t_{VAE}$$，卡数 = QPS × GPU·秒

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 210}}}%%
flowchart TB
    F0["01 理解类：编码段"] --> F1
    F1["02 负载画像"]
    F1 --> F2["03 单卡：提 MFU"]
    F2 --> F3["04 跨步冗余"]
    F1 --> F4["05 视频：稀疏化"]
    F4 --> F5["06 多卡：切短墙钟"]
    F1 --> F6["07 少步：步数变参数"]
    F3 & F5 & F6 --> F7["08 serving 形态"]
    F7 --> F8["09 引擎对照"] --> F9["10 评测排障"]
```

---

## 每样东西活多久：只有四档

| 档 | 典型对象 | 跨步 | 跨请求 |
|---|---|---|---|
| 一次前向 | 一层的激活、Q / K / V | ✗ | ✗ |
| 一步 / 相邻几步 | 缓存残差、stale K / V、在线 profiling | ✓ 有损 | ✗ |
| 整次生成 | latent、文本 embedding、静态掩码、请求参数 | ✓ | ✗ |
| 跨请求常驻 | 权重、编译产物、LoRA、**自回归会话的 K / V** | ✓ | ✓ |

**真正跨步复用的只有三样：文本 embedding 免费无损，缓存残差与 stale K / V 是机制造出来的，都要拿画质换**

<aside class="notes" markdown="1">
生成类九篇各有一张「谁持有、活多久」的表，并起来十七行，寿命只有这四档。跨请求那一档里，真正属于某个用户的只有一行——自回归视频会话的 K / V（满窗口 6 GB），这就是 07 成为生成类转折点的原因：那一行一加进来，会话、滑动窗口、流式输出、硬粘性路由一起回来了。

另外一条只有合起来才看得见的：「由形状决定」的有三行——静态稀疏掩码、编译产物、时长估算。它们共同支撑一条服务侧硬规则，**请求的形状必须收敛到一组预定义值**；否则重编译风暴、掩码重建开销、时长估不准三类看似不相干的故障会同时出现，根子是同一个。

最后，把「DiT 权重」和「latent」两行并排看：每步完整读一遍 22.2 GiB 权重，只为更新 0.5 MiB 的 latent——算术强度 3,100、batch 无益、多卡切 token 不切权重，都是这个比值的推论。
</aside>

---

## 01 · 理解类负载：一张图在 LLM serving 里多花了什么

**一张图贵在 LLM 里的 prefill 与 KV，编码器只占四分之一**

| Qwen2.5-VL-7B，H100 | 输入 token | 编码 | prefill | KV |
|---|---:|---:|---:|---:|
| 纯文本 1000 token | 1,000 | — | 30 ms | 55 MiB |
| 1 张 1024² 图 | 1,569 | 17 ms | 47 ms | 86 MiB |
| 8 张 1024² 图 | 11,152 | 138 ms | 383 ms | 610 MiB |
| 1 分钟视频 | 15,560 | 182 ms | 565 ms | 851 MiB |

<aside class="notes" markdown="1">
原文 /vlm-inference-what-an-image-costs-in-llm-serving.html。MFU 0.45，按公式推算。
一张 1024² 图：5476 个 patch → 1369 个 image token；编码 7.7 TFLOPs ≈ 590 个文本 token 的 prefill。
48 GiB 的 KV 池：纯文本约 600 个请求，8 图请求约 77 个。机制细节在 vLLM 系列《请求形态的扩展：multi-LoRA 与多模态》。
</aside>

<!-- v -->

### 8 张图在 chunked prefill 下的两步：先编码再 prefill

![8 张 1024² 图的请求在 chunked prefill 下两步的调度与执行](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-chunked-encoder-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /vlm-inference-what-an-image-costs-in-llm-serving.html 四.2，原文里这张图可以逐步播放。11,152 个 token（200 文本 + 8 × 1369），max_num_batched_tokens 8192。第 1 步窗口 [0, 8192)：get_mm_features_in_window 挑出第 1–6 张，第 6 张占 7045–8413，跨窗口也整张编码，共 8214 个 embed；encoder 预算 = max(max_num_batched_tokens, 单个图片或视频的最大 token 数) = 114,688（只收图片时 16,384），若只有 8192，第 6 张放不下。Worker 先编码 104 ms 再 prefill 271 ms；步后第 1–5 张进 freeable。第 2 步窗口 [8192, 11152)：第 6 张命中 cache 跳过，只编码第 7、8 张（2738 个），35 ms + 113 ms。源码 vLLM v0.27.1 `_try_schedule_encoder_inputs`、`EncoderCacheManager`。
</aside>

<!-- v -->

### 四层缓存，键都是 mm_hash

![一张图在 vLLM 里的四层缓存](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-cache-layers.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
processor cache 省预处理；encoder cache 省 17 ms 编码，只活到 prefill 完；多模态 prefix cache 省编码 + prefill + 75 MiB KV，要求前缀与图的位置都相同；EC connector 跨实例。
</aside>

<!-- v -->

### 编码阶段单独部署：E + PD

![8 张图的请求在同卡部署与 E + PD 部署下的时间线](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-epd-timeline.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
4 个编码实例并行编码，首 token 521 → 427 ms；同批 decode 不再等编码。E 与 P 之间传 encoder 输出（9.4 MiB / 图），P 与 D 之间传 KV（75 MiB / 图）。单张小图不值得：只省 3 ms。
</aside>

---

## 02 · 负载画像：一次生成在 GPU 上发生什么

**算力全在 DiT：图像是 GEMM 负载，视频是 attention 负载**

| | FLUX.1-dev 1024² 28 步 | Wan 5 秒 720p |
|---|---|---|
| token N | 4096 + 512 | **75,600** |
| 每步 FLOPs | 74.3 T | 6.5 P（attention 4.7 P） |
| 总 FLOPs | 2.1 P | 650 P |
| H100 时间（η 0.45） | 4.8 s | **24 min** |
| 算术强度 | 3,100（拐点 295） | |

<aside class="notes" markdown="1">
原文 /diffusion-inference-workload-anatomy-and-cost-ledger.html。与 LLM 比：150× FLOPs、0.8× 时间。
结论原文：三段里**算力全在 DiT**，一次前向就是 compute-bound；**图像模型是 GEMM 负载，视频模型是 attention 负载**。
</aside>

<!-- v -->


### 常见误区

- 「一次前向的 FLOPs 按参数量算」——双流块每 token 只走一条流：用 $$P_{tok}$$ 6.45B 而非 11.9B，用 P 高估 85%
- 「扩散推理与 LLM 一样有 KV cache」——每步 K/V 由本步带噪输入算出、用完即弃；只有 cross-attn 的文本 K/V 可缓存

---

## 03 · 单卡执行：无损先有损后

**编译是最大的无损收益；量化收益来自峰值不来自字节**

| FLUX 28 步 | 时间 | η |
|---|---|---|
| eager | 6.71 s | 0.31 |
| + `torch.compile` | **4.30 s（1.56×）** | 0.49 |
| + FP8 | ÷ 1.3–1.5 | |
| SVDQuant INT4 | 22 → 6.5 GiB<br/>4090 上 3×<br/>**Hopper 无 INT4 Tensor Core，只省显存** | |

<aside class="notes" markdown="1">
原文 /single-gpu-diffusion-execution-attention-compile-quantization-offload.html。
结论原文：**编译是最大的无损收益**；**量化的收益来自 Tensor Core 峰值而不来自字节**（FP8 GEMM 2× → 端到端 1.3–1.5×）；逐层 offload 的判据是每层计算 / 搬运之比。
</aside>

<!-- v -->

### 逐层预取：两条 stream 谁在等

![逐层预取的两条 stream：FLUX 与 Wan（4 层、预取深度 1）](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-prefetch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /single-gpu-diffusion-execution-attention-compile-quantization-offload.html 二.1，原文里这张图可以逐步播放。SGLang v0.5.19 layerwise_offload：每层 pre_hook 先 wait_event 等本层权重，再发下一层的拷贝；拷贝 stream 先 wait_stream 计算 stream，所以卡上最多两层；最后一层预取下一步的第 0 层。FLUX 搬 16 ms、算 2.7 ms：4 层 64 ms，计算 stream 83% 在等，真实 57 × 16 ms ≈ 0.91 s / 步。Wan 搬 27 ms、算 730 ms：4 层 2920 ms，拷贝 stream 96% 空闲，真实 40 × 730 ms ≈ 29.2 s / 步。
</aside>

<!-- v -->

### Wan VAE：一次解一个 latent 帧

![Wan 3D VAE 按 latent 帧分块解码：3 个 latent 帧解出 9 帧](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-vae-time-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /single-gpu-diffusion-execution-attention-compile-quantization-offload.html 三.2，原文里这张图可以逐步播放。diffusers v0.40.0 AutoencoderKLWan._decode：clear_cache 后逐个 latent 帧喂解码器，每个因果卷积缓存最后 CACHE_T = 2 帧。第 0 块两级 upsample3d 都走 "Rep"、不做 time_conv，只出 1 帧；之后每块两级 × 2 出 4 帧。3 → 1 + 4 + 4 = 9 帧，真实 21 → 81 帧；峰值从 107 GiB 降到一块 4 帧约 5.3 GiB 加缓存。FLUX 的空间 tiling：tile 取 sample_size = 1024，1024² 不切。
</aside>

<!-- v -->


### 要点

- 可见性门限：PSNR > 35 dB 不可见、30–35 细看可见
- 逐层 offload：Wan 免费（每层算 0.7 s vs 搬 27 ms）、FLUX 在 H100 上慢 6×（2.7 ms vs 16 ms）

<!-- v -->


### 常见误区

- 「权重量化减半，每步时间减半」——单请求在算力屋顶上，字节不是瓶颈

---

## 04 · 跨步冗余：TeaCache 一族

**缓存 = 自适应少步采样，上限约 2×，与蒸馏互斥**

| FLUX 28 步，阈值 | 加速 | 质量 |
|---|---|---|
| 0.25 | 1.5× | |
| **0.4** | **1.8×**（约 16 全算、12 复用） | 约 30 dB |
| 0.6 | 2.0× | |
| 视频（150 步基线） | 到 4.4× | |

<aside class="notes" markdown="1">
原文 /timestep-redundancy-caching-and-step-skipping.html。
结论原文：便宜信号 → 阈值 → 复用缓存残差，首末步要保护；**本质是自适应的少步采样，上限约 2×，与步数蒸馏互斥**——在 schnell 的 4 步上一步都省不下来。
</aside>

<!-- v -->

### TeaCache 每次前向：δ → 多项式 → 累积量 → 全算或复用

![TeaCache 单卡 9 次前向的 δ、多项式值、累积量、决策与缓存残差，以及序列并行 2 卡的决策同步](/img/in-post/timestep-redundancy-caching-and-step-skipping-teacache-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /timestep-redundancy-caching-and-step-skipping.html 四.1，原文里这张图可以逐步播放。FLUX 系数、τ = 0.4：cnt = 0 强制全算；cnt = 1–8 的 δ 为 0.32、0.22、0.12、0.07、0.05、0.05、0.06、0.09，累积 0.695、0.275、0.499、0.185、0.366、0.546、0.181、0.380，cnt = 1、3、6 全算并清零，9 次前向全算 4 次。调制输入每次都更新，残差只在全算时更新。序列并行 2 卡：rank 0 累积 0.405 要全算、rank 1 累积 0.355 要复用，all_reduce MAX 得 1，两卡都全算，rank 1 清零累积量（vLLM-Omni v0.28.0）。
</aside>

<!-- v -->


### 要点

- $$T \to T_{full} + T_{hit}\,\epsilon$$，speedup ≈ $$T / T_{full}$$
- CFG 两份状态；SP 下决策要全局一致

<!-- v -->


### 常见误区

- 「跨步缓存是无损的、蒸馏模型也能开」——4 步模型每步都在转折点，零命中或图坏

---

## 05 · 视频：N 到十万后 attention 压过线性项

**Wan 一步 attention 72%——分数矩阵 425 GiB 不可物化**

$$
\text{speedup} = \frac{1}{(1-a)+a/s}\qquad a=0.72,\ s=3.5 \to 2.06\times
$$

| 量 | 数 |
|---|---|
| 17 → 129 帧 | 每步 FLOPs 21× |
| 叠加全部优化 | 24 min → **40 s** |

<aside class="notes" markdown="1">
原文 /video-diffusion-long-sequence-attention-and-sparsity.html。
结论原文：交叉点 $$N \approx 6d$$；Wan 一步 attention 4.7 P / 6.5 P = **72%**；分数矩阵 425 GiB **不可物化**——稀疏必须落到 FlashAttention 的 128 块粒度；收益受 **Amdahl** 约束。
</aside>

<!-- v -->

### 置换：斜线掩码变成对角块

![temporal head 的斜线掩码经 (h, w, t) 置换变成对角块](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-layout-permute-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /video-diffusion-long-sequence-attention-and-sparsity.html 七.2 layout 变换，原文里这张图可以逐步播放。12 个 token（3 帧 × 4 个位置）、块大小 3：原顺序下 36 个非零散在全部 16 个块里，一块都跳不掉；按 (h, w, t) 置换成 0 4 8 1 5 9 2 6 10 3 7 11 后填满对角线上 4 个块，kernel 只算 4 块、跳 12 块，输出按 argsort 逆置换回原顺序。
</aside>

<!-- v -->


### 常见误区

- 「attention 稀疏 80% 端到端快 5×」——28% 的线性项不动
- 「稀疏就是把小分数置零」——不能物化，要整块跳、模式与 layout 对齐

---

## 06 · 多卡并行：为什么不是张量并行

**多卡为延迟、吞吐永远 DP 最优**

| FLUX，p = 4，每步通信 | 量 |
|---|---|
| TP $$4\frac{p-1}{p}Nd$$ | 3.2 GB，关键路径 |
| Ulysses $$4\frac{p-1}{p^2}Nd$$ | **1.2 GB** |
| CFG 并行 | 0.5 MB |
| PipeFusion | 28 MB |

<aside class="notes" markdown="1">
原文 /multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html。
结论原文：扩散多卡**为延迟**（切一个请求），**吞吐永远是 DP 最优**；Ulysses 通信是 TP 的 $$1/p$$，PipeFusion 与层数无关；NVLink 用 USP、弱互联加 PipeFusion。
</aside>

<!-- v -->

### Ulysses：Q、K、V 打包一次换 head，attention 后换回

![Ulysses 两次 all-to-all 的终态](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-ulysses-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html 四.1，原文里这张图可以逐步播放。缩小为 4 卡、8 个 token、4 个 head：每卡先持 2 个 token 的 4 个 head；SGLang v0.5.19 `_usp_input_all_to_all_qkv` 把 Q、K、V 按目的卡打包，一次 all-to-all 后 GPU j 持 token 0–7 的 head j，做完整 attention；`_usp_output_all_to_all` 再一次换回。每层两次集合通信，字节数相当于 Q、K、V、O 各一次。真实 FLUX 1024²：N = 4608、24 个 head、4 卡，每卡每个张量 5.3 MB，每层约 21 MB；xDiT 与 vLLM-Omni 分三次发 Q、K、V。
</aside>

<!-- v -->

### PipeFusion：patch 流水线与 K/V 槽位

![PipeFusion 流水线与 K/V 槽位的终态](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-pipefusion-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html 六.3，原文里这张图可以逐步播放。p = 4 个 stage、M = 4 个 patch（FLUX 4096 个图像 token 每片 1024）。xDiT 07572e7：warmup_steps = 1，第 0 步整段同步，槽位全是第 0 步；之后每个 stage 只改写当前 patch 的槽位，前面的是本步、后面的是上一步。S4 每算完一个 patch 就 scheduler step 并回传 S1，时刻 5 S1 用回传的 P1 开始第 2 步，流水线不再空；单步气泡 3/7 ≈ 43% 只在开头出现一次。文本 token 的 K/V 不进缓存。
</aside>

<!-- v -->


### 要点

- 4×H100 1.63 s（2.63×）；Wan 8 卡一步 29 → 4 s；CFG × SP × PP 乘积 = 卡数

<!-- v -->


### 常见误区

- 「用 SP 切请求能减少服务的卡数」——SP 只减延迟；效率不到线性，GPU·秒上涨；只要吞吐就 DP

---

## 07 · 少步与自回归：把步数变成系统参数

**蒸馏后相邻步相似失效，因果化让视频向 LLM serving 收敛**

| | dev 28 步 | schnell 4 步 |
|---|---|---|
| DiT FLOPs | 2.08 P | **0.30 P（1/7）** |
| 每张 | 4.8 s | 0.80 s、1.25 张/s |
| 另两段占比 | 2.6% | 15.6% |

<aside class="notes" markdown="1">
原文 /few-step-and-autoregressive-video-generation-systems.html。
结论原文：蒸馏拿走了「几十步里大半是保守余量」——**依赖相邻步相似的优化全部失效**（缓存、PipeFusion、CFG 并行），CUDA graph 变必需，VAE 占比升到 15%；**因果化让视频生成向 LLM serving 收敛**——KV cache 回来了。
</aside>

<!-- v -->

### rolling KV cache：第 1 步写入与驱逐，clean 一遍覆盖

![rolling KV cache：窗口 3 个 chunk、生成 5 个 chunk 的终态](/img/in-post/few-step-and-autoregressive-video-generation-systems-rolling-kv-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /few-step-and-autoregressive-video-generation-systems.html 六.3，原文里这张图可以逐步播放。缩小为窗口 3 个 chunk、生成 5 个；一个 chunk 3 个 latent 帧 = 4,680 token、0.86 GB。新 chunk 第 1 步去噪时把带噪 K / V 写进缓存，窗口满了先整体左移、驱逐最老的 chunk（没有 sink）；第 2–4 步和 t = 0 的 clean 一遍原地覆盖同一个槽位。N_kv 4,680 → 9,360 → 14,040，之后不再增长；真实窗口 21 帧 = 7 个 chunk，停在 32,760、6.0 GB。源码 SGLang v0.5.19 `causal_attention_cache.py` `update_and_get_attention_kv`。
</aside>

<!-- v -->


### 要点

- 自回归视频 KV 每 token $$2dL \times 2$$ 字节：Wan 1.3B 184 KB、chunk 0.86 GB、窗口 21 帧 6 GB
- SD-Turbo 在 4090 上约 90 fps

---

## 08 · serving 形态：卡数 = QPS × GPU·秒

**时长请求时即确定——分池、SJF、SLO 准入、事前定价**

| 100 QPS 的 FLUX 1024² | 张 H100 | 每张成本 |
|---|---|---|
| eager | 670 | \$0.0047 |
| + compile + FA3 | 390 | |
| + FP8 | 290 | |
| + TeaCache | 170 | |
| schnell | **80** | **\$0.0006** |

<aside class="notes" markdown="1">
原文 /diffusion-serving-shapes-batching-disaggregation-and-cost.html。
结论原文：**batch 不参与、SP 只减延迟**；时长收到请求时即确定 → 分池、SJF、SLO 准入、**事前定价**；视频必须异步 job。
</aside>

<!-- v -->

### step 级批：步边界进出，队头不兼容就停

![StepScheduler 按步边界收人与放人、队头 C 挡住兼容的 D](/img/in-post/diffusion-serving-shapes-batching-disaggregation-and-cost-step-batch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /diffusion-serving-shapes-batching-disaggregation-and-cost.html 三.3，原文里这张图可以逐步播放。vLLM-Omni v0.28.0 `StepScheduler`，`--step-execution` 且 max_num_seqs 调到 3（默认 1，一次只跑一个请求）。A 1024² 4 步、B 1024² 2 步：兼容键 `StepBatchSamplingParamsKey` 不含步数，第 2 轮同批，B 第 3 轮、A 第 4 轮各自离开。第 3 轮 C（768²）与 D（1024²）到达，队头 C 键不同，`_can_schedule_waiting` 返回 False、循环 break，D 被挡；第 5 轮 C 单独进 running，键换成 768²，D 又被挡；D 第 7 轮才进、第 8 轮走完，比第 3 轮就加入晚 4 轮，期间 running 最多 2 个请求，3 个槽从没用满。
</aside>

<!-- v -->


### 要点

- 抢占状态只有 latent 0.5 MB；Wan 5 秒 8 卡 40 s = 320 GPU·秒 ≈ \$0.22；LoRA 前 k ≤ 4 步不挂

<!-- v -->


### 常见误区

- 「吞吐不随并发增长是引擎的 bug」——compute-bound 下 batch 2 ≈ 2× 时间，正常；加实例或换少步模型

---

## 09 · 三个引擎：同一张图的请求各走过什么

**SGLang 塞进 serving 结构、vLLM-Omni 做成 stage、xDiT 只做并行**

| | SGLang Diffusion | vLLM-Omni | xDiT |
|---|---|---|---|
| 进程模型 | HTTP 进程 + 每卡一个 worker | API 进程 + 各 stage | torchrun SPMD |
| pipeline 抽象 | `ComposedPipelineBase`（四 stage） | `DiffusionEngine` | `xFuserPipelineBaseWrapper` |
| 调度 | 同构静态批 | 同构批，step 模式可步边界进出 | 无 |
| 并行 | USP、CFG | 同 | USP、CFG、PipeFusion |

<aside class="notes" markdown="1">
原文 /diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html。
结论原文：**SGLang** 把扩散塞进 LLM serving 的结构；**vLLM-Omni** 把扩散做成全模态流水线的一个 stage；**xDiT** 只做并行、包装 diffusers；三者共用 diffusers 底座与 vLLM 式并行组。
</aside>

---

## 10 · 配置、评测与排障：八步推导

**无损先于有损、切卡先于换模型、卡数由 GPU·秒决定**

| 症状 | 先查 |
|---|---|
| p99 抬升 | 重编译（shape 变了） |
| 半夜 OOM | `vae.decode`（分辨率长尾） |
| 伪影 | 有损项：缓存阈值、量化、稀疏——对基线图 PSNR / SSIM / LPIPS |
| 告警 | 每步 +20%、缓存命中率 ±30%、抽检 −3 dB |

<aside class="notes" markdown="1">
原文 /diffusion-inference-configuration-evaluation-and-troubleshooting.html。
结论原文：算账 → 无损单卡 → 有损 I → 有损 II → 多卡 → 少步 → serving → 面板；**无损先于有损、切卡先于换模型、卡数由 GPU·秒决定**；评「开不开某项优化」不能用 FID。
</aside>

<!-- v -->


### 要点

- 门限 PSNR > 35 / 30 dB；同一部署内确定、跨部署不保证

<!-- v -->


### 常见误区

- 「评优化用 FID」——FID 对单图细节不敏感、需几千张；用 PSNR / SSIM / LPIPS + 偏好模型 + 人工 A/B

---

## 两个根、一个破坏者

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
flowchart TB
    CB["单请求 compute-bound"] --> NB["batch 不提吞吐"]
    CB --> QP["量化收益 = Tensor Core 峰值"]
    CB --> SP["多卡为延迟：SP/CFG"]
    SIM["相邻步输出相似"] --> CACHE["跨步缓存（04）"]
    SIM --> PF["stale K/V（06）"]
    SIM --> TOL["容忍近似（03 / 05）"]
    FEW["少步蒸馏"] -. "失效" .-> CACHE
    FEW -. "失效" .-> PF
    FEW --> AR["因果 chunk（07）"]
    AR -. "前提失效" .-> NB
    classDef root fill:#eef6ff,stroke:#5b8fd6
    classDef bad fill:#fff0f0,stroke:#c0504d
    class CB,SIM root
    class FEW bad
```

---

## 常见误区（一）

- 「FLOPs 按参数量算」——用 $$P_{tok}$$，否则高估 85%
- 「扩散推理也有 KV cache」——用完即弃；只有文本 K/V 可缓存
- 「权重量化减半时间减半」——字节不是瓶颈
- 「逐层 offload 是免费的」——看每层计算 / 搬运
- 「SVDQuant 在 H100 上也提速」——Hopper 无 INT4
- 「跨步缓存无损、蒸馏模型也能开」——上限 2×、schnell 零命中
{: .fragments}

---

## 常见误区（二）

- 「稀疏 80% 端到端 5×」——Amdahl 2.06×
- 「多卡默认 TP」——Ulysses 通信是 TP 的 $$1/p$$
- 「SP 能减少卡数」——只减延迟
- 「少步模型照搬前几篇优化」——缓存、PipeFusion、CFG 并行失效
- 「吞吐不随并发增长是 bug」——compute-bound 的正常现象
- 「评优化用 FID」——PSNR / SSIM / LPIPS
{: .fragments}

---

## 十个出口

| 篇 | 一个数 / 一个公式 |
|---|---|
| 01 | 一张图 ≈ 590 个 prefill token；KV 是 encoder 输出 8 倍 |
| 02 | 强度 3,100 vs 1<br/>FLUX 74.3 T / 步、4.8 s<br/>Wan 24 min |
| 03 | compile 1.56×<br/>FP8 1.3–1.5×<br/>PSNR > 35 dB |
| 04 | 阈值 0.4 → 1.8×、30 dB；上限 2× |
| 05 | N ≈ 6d<br/>Amdahl 2.06× / 3.57×<br/>24 min → 40 s |
| 06 | TP 3.2 GB vs Ulysses 1.2 GB；乘积 = 卡数 |
| 07 | 1/7 FLOPs；KV 184 KB / token |
| 08 | 100 QPS：670 → 80 张；\$0.0047 → \$0.0006 |
| 09 | 三种进程模型、共用 diffusers |
| 10 | 八步推导；p99 看重编译、OOM 看 VAE |

---

## 下一步

- **算法侧**：《多模态》讲扩散的那三篇——DDPM、flow matching、DiT 本身
- **往下**：《GPU Kernel 工程》的《Attention Kernel》——FlashAttention 的 block 粒度；《通信与互联》——Ulysses 的 all-to-all
- **往旁**：《大模型推理系统揭秘》——对照：有 KV、memory-bound、不可预测的流；VLM 的引擎机制在它的《请求形态的扩展》
- 原文总纲：`/diffusion-model-inference-infrastructure.html`；通关自测在系列总结
