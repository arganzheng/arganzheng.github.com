---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（03）：单卡执行——attention 后端、编译、FP8 / INT4 与 offload"
subtitle: "Single-GPU Execution: Attention Backends, Compilation, FP8 / INT4 and Offloading"
tags: [Diffusion, DiT, Inference, torch.compile, FlashAttention, Quantization, SVDQuant, AI, AI-Infra]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 SGLang v0.5.19（2026-09-03）发布于本文日期之后。

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)算出 FLUX.1-dev 一步 74 TFLOPs、eager 下 MFU 只有 0.31。这一篇讨论**不改变这 74 TFLOPs**（或改变得可控）的全部单卡手段：让同样的 FLOPs 跑得更快（换 attention 后端、编译、量化到 FP8 / INT4 用更快的 Tensor Core），以及让 31.5 GiB 的权重装进 24 GB 的卡（三段的 offload、逐层 offload、VAE 分块）。它们在账上改的是 $$\eta$$ 与字节，不是 FLOPs 的公式。

单卡优化的顺序是先**装下**（offload、VAE 分块），再**无损地算快**（attention 后端、编译、融合 kernel——输出与基线 bit-exact 或只有浮点漂移），最后做**有损**的（FP8、INT4、8-bit attention——输出可见地变了，需要质量预算）。前两段并不全是 bit-exact：VAE 分块在 tile 重叠区做线性混合，SGLang 也把一部分融合 fast path 标为近似。三个引擎的文档都把 flag 分成无损、有损两栏，本文也按这个顺序。

本篇要回答的核心问题是：

> **一张 24 GB 的 RTX 4090 上，12B 的 FLUX.1-dev 放不放得下？[^q0] 放下之后 28 步几秒？把 FA3、compile、FP8、SVDQuant 依次加上，每步降到多少？[^q1] 哪一步开始图片可见地变了？[^q2]**

## 一、总览

本篇按"先装下、再无损地算快、最后有损"排章。第二、三章回答 24 GB 放不放得下：offload 让三段权重不必同时在卡上，VAE 分块把解码的峰值切小。第四到六章在不改模型的前提下提高 $$\eta$$：换 attention 后端、编译与 CUDA graph、融合 kernel。第七章是有损的一组：FP8、8-bit attention、INT4，每一项都要对基线图量质量。第八章把它们按这个顺序叠成 FLUX 与 Wan 两张表。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先装下（offload、VAE 分块），再无损算快（attention 后端、编译、融合 kernel），最后有损（量化与 8-bit attention），叠成收益表
flowchart TB
    subgraph FIT["装下（第二、三章）"]
        direction TB
        C2["<b>三段的 offload（第二章）</b><br/>• 模型级、顺序级、分组预取<br/>• 逐层预取的判据：每层计算 / 搬运"]
        C3["<b>VAE：峰值与分块（第三章）</b><br/>• 解码峰值在像素分辨率的 fp32 特征图<br/>• tiling、slicing、视频按帧分块<br/>• 重叠区线性混合，非 bit-exact"]
        C2 -->|"权重搬得走，解码峰值搬不走"| C3
    end
    subgraph FAST["无损地算快（第四至六章）"]
        direction TB
        C4["<b>attention 后端（第四章）</b><br/>• FA2 / FA3 / SDPA 在 N = 4608 上的差别<br/>• 图像上 attention 只占 20%"]
        C5["<b>编译与 CUDA graph（第五章）</b><br/>• eager 一半时间在小算子与 launch<br/>• torch.compile 1.56×，breakable CUDA graph"]
        C6["<b>融合 kernel（第六章）</b><br/>• adaLN、QK-norm + RoPE、packed QKV<br/>• 默认 bit-exact，--quality high 档为近似"]
        C4 -->|"GEMM 与 attention 之外的小算子"| C5
        C5 -->|"编译融合不到的 DiT 特有模式"| C6
    end
    C7["<b>量化与 8-bit attention（第七章）</b><br/>• FP8 线性层、SageAttention INT8 Q·K<br/>• SVDQuant W4A4，Hopper 上无 INT4<br/>• 对同 seed 基线图量 PSNR / SSIM / LPIPS"]
    C8["<b>叠加顺序与收益表（第八章）</b><br/>• FLUX、Wan 两张逐项叠加的表<br/>• 四个引擎的实现对照"]
    C3 -->|"装下之后，同样的 FLOPs 跑得更快"| C4
    C6 -->|"无损的做完，换更快的 Tensor Core"| C7
    C7 -->|"按顺序叠起来"| C8
    classDef fit fill:#e3f2fd,stroke:#1565c0;
    classDef fast fill:#e8f5e9,stroke:#2e7d32;
    classDef lossy fill:#fdecea,stroke:#c62828;
    classDef sum fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 fit;
    class C4,C5,C6 fast;
    class C7 lossy;
    class C8 sum;
```

**说明**：

- **三段的 offload**：文本编码器、DiT、VAE 三段不必同时在卡上；逐层 offload 在视频上几乎免费、在 H100 上跑图像让每步慢 6 倍（[第二章](#二三段的-offload装下)）。
- **VAE：峰值与分块**：VAE 的解码峰值是激活，搬不走，只能用 tiling 切小；重叠区线性混合，结果与整图解码不完全相同（[第三章](#三vae峰值与分块)）。
- **attention 后端**：FA3 比 FA2 快 1.5–2×，但图像上 attention 只占 20%，端到端只有 5–10%（[第四章](#四attention-后端fa2--fa3--sdpa)）。
- **编译与 CUDA graph**：扩散形状固定、每步相同，是编译的理想负载，这是最大的一项无损收益（[第五章](#五编译与-cuda-graph)）。
- **融合 kernel**：编译之外的那一半；SGLang 默认档 bit-exact，`--quality high` 档改了累加顺序，是近似（[第六章](#六融合-kernel引擎的fast-path)）。
- **量化与 8-bit attention**：收益来自更快的 Tensor Core 而不是更少的字节；8-bit attention 与 FP8 同属"几乎不可见"的一档，INT4 可见但小（[第七章](#七量化与-8-bit-attention换更快的-tensor-core)）。
- **叠加顺序与收益表**：按"装下 → 无损 → 有损"逐项打开，FLUX 与 Wan 的排序相反（[第八章](#八叠加顺序与收益表)）。

### 1. 4090 上放 12B：六种手段各改账上的哪一项

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：六种手段各改账上的哪一项：attention 后端、编译与融合改 η，量化改峰值与权重字节，offload 改权重字节，VAE tiling 改解码峰值
flowchart LR
    subgraph OPT["六种手段"]
        direction TB
        A["<b>attention 后端</b><br/>FA2 → FA3 / SageAttention"]
        C["<b>torch.compile / CUDA graph</b><br/>• 小算子融合<br/>• launch 摊平"]
        F["<b>融合 kernel</b><br/>• adaLN<br/>• QK-norm+RoPE<br/>• GELU epilogue"]
        Q["<b>量化 FP8 / INT4</b><br/>用 2× / 4× 吞吐的 Tensor Core"]
        O["<b>offload</b><br/>• 三段轮流在卡上<br/>• 逐层预取"]
        T["VAE tiling / slicing"]
    end
    subgraph LEDGER["改账上的哪一项
$$t_\text{step} = g \cdot \text{FLOPs}_\text{fwd} / (\text{峰值} \cdot \eta)$$
显存 = 权重 + 激活 + VAE 峰值"]
        direction TB
        ETA["$$\eta$$（MFU）"]
        PEAK["峰值（Tensor Core 类型）"]
        W["权重字节"]
        VAEM["VAE 解码峰值"]
    end
    A --> ETA
    C --> ETA
    F --> ETA
    Q --> PEAK
    Q --> W
    O --> W
    T --> VAEM

    classDef lossless fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef lossy fill:#fff0f0,stroke:#c0504d,color:#222
    classDef approx fill:#fff7e0,stroke:#c98a00,color:#222
    class A,C,O lossless
    class F,T approx
    class Q lossy
```

按这个顺序逐项叠加的时间、显存与画质见[第八章](#八叠加顺序与收益表)第 2 节。

### 2. 占显存的九样东西，哪些搬得走

单卡优化听起来是六种手段，落到显存上只有一个问题：**在某个时刻，哪些东西必须在卡上**。把一次 FLUX 1024² 生成里占显存的东西列出来，第 1 节那张图的每条边都能对上这张表里的一行。

| 对象 | 字节（FLUX 1024²） | 什么时候必须在卡上 | 不在卡上时放哪、搬一次多久 |
|---|---|---|---|
| 1. 文本编码器权重（T5-XXL + CLIP） | 9.0 GiB | 文本编码的那 22 ms | CPU 内存；PCIe 4.0 ×16 约 25 GB/s，搬一次约 0.4 s |
| 2. DiT 权重（bf16） | 22.2 GiB | 每一步的全部 57 层 | 模型级 offload：每次生成搬一次约 0.9 s；逐层：**每步**搬一遍，+0.9 s |
| 3. DiT 权重（SVDQuant INT4） | 6.5 GiB | 同上 | 不用搬，常驻 |
| 4. 残差流与一层的激活 | 270 MiB | 一次前向期间 | 搬不了 |
| 5. latent 与文本 embedding | 0.5 MiB + 4 MiB | 全程 | 搬不了，也不值得 |
| 6. VAE 解码器权重（fp32） | 320 MiB | 解码的那 102 ms | CPU 内存；搬一次约 13 ms |
| 7. VAE 的全分辨率特征图（fp32） | 2.0 GiB | 解码期间 | 搬不了；tiling 的 tile 就是 1024²，1024² 本身不切；2048²（8 GiB）切 9 块、峰值封顶在一个 tile 的 2.0 GiB，代价是重叠区重算 |
| 8. 编译产物与 CUDA graph | 几十 MiB（BCG 每卡 +5 GB 捕获显存） | 捕获之后常驻 | 换不出去；换一个分辨率直接作废 |
| 9. 缓存的 prompt embedding | 每条 4 MiB | 从不 | 常驻 CPU 内存，一千条 4 GiB |

Table: 一次 FLUX 1024² 生成里占显存的九样东西，哪些搬得走

**说明**：

1. **搬得走的只有三行权重（第 1、2、6 行）。**激活、latent、编译产物都搬不了，所以 offload 的上限是算得出来的：三段合计 31.5 GiB 最多压到 DiT 段的 22.5 GiB（模型级），再往下就只能逐层——而逐层付的不是显存，是第 2 行每步重搬一遍。
2. **24 GB 的卡上跑 12B 有三条路**：
   - 模型级 offload：文本编码器与 VAE 用完就搬走，第 2 行常驻，DiT 段 22.5 GiB，放得下但只剩约 1.5 GB，分辨率一高就溢出；
   - 逐层 offload：第 2 行每步搬一遍，显存最省，每步至少要 PCIe 搬 22 GiB 的 0.9 s；
   - 把第 2 行换成第 3 行：6.5 GiB 常驻，代价是一份质量预算。
3. **第 7 行是唯一一个"不搬也能变小"的**：tiling 改的是算法，代价记在接缝和重算上，不记在 PCIe 上。到了视频它不是可选项——107 GiB 没有任何一张卡装得下。
4. **第 8 行是全表唯一会被请求内容作废的东西。**换一个分辨率就要重编译、重捕获，于是"按分辨率分桶"不只是调度上的公平问题，而是保住第 8 行的前提——这条线一直通到[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)的分池。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 三段的 offload | 三段不必同时在卡<br/>模型级 / 顺序 / 分组 offload<br/>DiT 逐层预取与它的两面：两条 stream 的时间线<br/>文本编码器放哪 |
| 三 | VAE | 解码峰值的来源<br/>tiling / slicing<br/>视频 3D VAE 的时间分块<br/>fp32 还是 bf16 |
| 四 | attention 后端 | FA2 / FA3 / SDPA / xformers 在 $$N = 4608$$ 上的差别 |
| 五 | 编译与 CUDA graph | eager 的时间去哪了<br/>`torch.compile` 的收益与代价<br/>动态分辨率<br/>breakable CUDA graph |
| 六 | 融合 kernel | adaLN、QK-norm + RoPE、GELU epilogue、packed QKV——引擎的"fast path" |
| 七 | 量化与 8-bit attention | FP8 W8A8<br/>SageAttention 的 8-bit Q·K 为什么扩散能容忍<br/>SVDQuant / Nunchaku 的 W4A4<br/>NVFP4<br/>为什么图像对 W4 更敏感、怎么评：PSNR / SSIM / LPIPS 的读法 |
| 八 | 叠加顺序与收益表 | 先装下、再无损算快、最后有损<br/>FLUX 与 Wan 的两张表<br/>三个引擎的对照 |
| 九 | 本文小结 |  |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、三段的 offload：装下

### 1. 三种粒度

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的字节账：FLUX 三段权重 31.5 GiB，但 DiT 段只需 22.5 GiB。offload 的全部内容就是**让不在用的部分不占显存**，粒度从粗到细有三种：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：offload 的三种粒度：模型级三段轮流上卡，顺序级逐层搬入搬出，分组级在另一条 stream 上预取下一组
flowchart TB
    subgraph M["模型级：pipeline.enable_model_cpu_offload()"]
        direction LR
        M1["<b>文本编码器 → GPU</b><br/>算完 → CPU"] --> M2["<b>DiT → GPU</b><br/>28 步 → CPU"] --> M3["<b>VAE → GPU</b><br/>解码"]
    end
    subgraph S["顺序级：enable_sequential_cpu_offload()"]
        direction LR
        S1["<b>每个子模块</b><br/>用时搬入、用完搬出（逐层 / 逐块）"]
    end
    subgraph G["分组级：enable_group_offload() / --dit-layerwise-offload"]
        direction LR
        G1["<b>按 block 分组</b><br/>• 下一组在另一条 stream 上预取、与当前组的计算重叠<br/>• 显存 = 两组<br/>• 搬运隐藏在计算后面（如果计算够长）"]
    end
    M -. "显存 = max(三段) = DiT 22.5 GiB；每次生成搬 31 GiB" .-> S
    S -. "显存 = 一层；每步搬 22 GiB 权重，PCIe 25 GB/s → 每步 +0.9 s" .-> G
```

| 粒度 | 显存 | 每次生成的 H2D 字节 | 时间代价 | 适用 |
|---|---|---|---|---|
| **模型级**（三段轮流） | max(三段) ≈ DiT 权重 + 激活 | 一次 31.5 GiB（每段搬一次） | 约 1.3 s / 次生成（PCIe 4.0 ×16 约 25 GB/s） | 卡装得下 DiT、装不下三段：24 GB 跑 FLUX 的第一选择 |
| **顺序级**（逐层） | 一层（几百 MiB） | **每步** 22 GiB → 28 步 620 GiB | 每步 +0.9 s：28 步 +25 s | 卡连 DiT 都装不下（16 GB 以下）、不在乎慢 |
| **分组预取**（逐层 + 重叠） | 两组 | 同顺序级 | 若每层计算时间 ≥ 搬运时间则接近免费；否则 H2D 成为瓶颈 | 视频模型（每层计算 0.7 s ≫ 搬运 17 ms）；图像模型上常常变慢 |

Table: offload 的三种粒度

> [!NOTE] Java 经验参照：释放内存是免费的
>
> JVM 里"把不用的东西放掉"几乎不用想：作用域结束、引用断开，后台 GC 自己回收，你付出的只是一点 CPU。显存不是这样——offload 里的"放掉"是一次真实的搬运，而且**要用的时候还得搬回来**。FLUX 的 DiT 权重 22.2 GiB 过 PCIe 4.0 ×16 是 0.9 秒，是 H100 上这一步计算（154 ms）的六倍。
>
> 于是判断标准也换了。Java 里判断的是"占不占得住堆"，这里判断的是"每步付不付得起运费"：同一个逐层 offload 开关，在 Wan 这种一层算 0.73 s 的视频模型上几乎免费（搬运 27 ms 完全藏在计算后面），在 FLUX 这种 H100 上一层只算 2.7 ms 的图像模型上让每步慢六倍。更没有对应物的是：GC 不会因为你多开一个线程就变慢，而这里的搬运和计算抢的是同一条 PCIe——所以 SGLang 对视频模型默认开它、对图像模型建议关掉它。

分组预取的收益完全取决于**每层的计算时间与搬运时间之比**。Wan 14B 一层权重 0.67 GB、搬运 27 ms（25 GB/s），而一层的计算在 720p 81 帧上是 29 s / 40 = 0.73 s——搬运只占 4%，可以完全藏在计算后面；SGLang 的文档给出 Wan A14B 显存从 40 GB 降到约 11 GB、速度几乎不变，并且对 Wan / MOVA 一类视频模型**默认开启**。FLUX 一层权重 0.39 GB、搬运 16 ms，而 1024² 上 H100 一层计算只有 154 / 57 = 2.7 ms——搬运是计算的 6 倍，逐层 offload 会让每步慢到 H2D 的速度（≈ 22 GiB / 25 GB/s ≈ 0.9 s）。所以同一个 flag 在视频模型上"免费"、在图像模型上"慢 6 倍"，SGLang 的性能指南明确建议图像模型关掉它（`--dit-layerwise-offload false`），并给出 `--dit-offload-prefetch-size` 调预取深度。

这个比值也取决于卡。4090 的 bf16 峰值是 165 TFLOPS，$$\eta = 0.45$$ 时 FLUX 一步要 1.0 s、一层约 17.6 ms，与搬运的 16 ms 差不多——在 4090 上逐层预取几乎不额外花时间。「慢 6 倍」说的是 H100，而 H100 有 80 GB 显存，本来就不需要对 FLUX 做逐层 offload。

**两条 stream 的交替**：预取深度 1（卡上同时只有"正在算的一层"与"正在搬的下一层"），FLUX 1024² 一步的开头：

| 时刻（ms） | 拷贝 stream（H2D） | 计算 stream | 计算 stream 在干什么 |
|---|---|---|---|
| 0–16 | 搬第 1 层（0.39 GB） | — | 等第 1 层 |
| 16–32 | 搬第 2 层 | 16–18.7 算第 1 层 | 18.7–32 等第 2 层 |
| 32–48 | 搬第 3 层 | 32–34.7 算第 2 层 | 34.7–48 等第 3 层 |
| … | … | … | … |
| 912–914.7 | — | 算第 57 层 | |

Table: FLUX 逐层预取的两条 stream（预取深度 1）

每层的耗时是 $$\max(t_\text{算}, t_\text{搬})$$，一步 $$\approx L \cdot \max(t_\text{算}, t_\text{搬})$$：FLUX 是 $$57 \times \max(2.7, 16) \approx 0.91$$ s，计算 stream 83% 的时间在等；Wan 是 $$40 \times \max(730, 27) \approx 29.2$$ s，拷贝 stream 96% 的时间空闲，搬运完全藏住。加大预取深度只能多藏一层的搬运延迟，改变不了这个 max——H2D 带宽本身不够时，预取多少层都是 0.9 s。

{% include anim.html name="single-gpu-diffusion-execution-attention-compile-quantization-offload-prefetch-steps" title="逐层预取的两条 stream：FLUX 与 Wan 的逐步演示（缩小为 4 层、预取深度 1）" %}

### 2. 文本编码器放哪

文本编码器是三段里最适合搬走的：只跑一次、几十毫秒、输出只有 $$512 \times 4096 \times 2$$ 字节 = 4 MiB。四种放法：

- **CPU offload**（`--text-encoder-cpu-offload`）：用时搬到 GPU（T5-XXL 9 GiB，0.4 s），算完搬回。SGLang 对显存 < 30 GB 的卡自动开启；
- **留在 CPU 上算**：T5-XXL 512 token 在 CPU 上几秒，比搬运还慢，一般不做；
- **独立服务 / 独立卡**：文本编码器作为一个 stage 单独部署，输出 embedding 传给 DiT 的卡——[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)的三段分离；vLLM-Omni 的 stage-based 部署与 SGLang 的 disaggregation 都支持；
- **不加载**：SD3 允许推理时不加载 T5（只用两个 CLIP），省 9 GiB，代价是文字渲染与复杂 prompt 变差（算法地图 《[多模态（08）：Latent diffusion、DiT 与文生图配方](/latent-diffusion-dit-and-text-to-image-recipes.html)》的消融）。

**prompt embedding 缓存**。同一个 prompt 被反复请求（同 prompt 多 seed、批量出图）时，文本编码器的输出可以按 prompt 缓存——vLLM-Omni 的 `PromptEmbedCache`（`diffusion/cache/prompt_embed_cache.py`：包住 pipeline 的 `encode_prompt`，按可哈希的调用参数做 LRU）；每条 4 MiB，缓存一千条 4 GiB。diffusers 的 `text_kv_cache` hook（`hooks/text_kv_cache.py`）是另一回事：在一次生成之内把每个 block 的文本 K / V 投影算一次、跨步复用，目前只接了 NucleusMoE-Image 的 block。这是扩散推理里唯一像"前缀缓存"的东西。

### 3. 24 GB 卡上的 FLUX

把上面的合起来，一张 4090 跑 FLUX.1-dev bf16 的路径：文本编码器 CPU offload（或算完释放）→ DiT 常驻 22.2 GiB + 激活 0.3 GiB = 22.5 GiB（24 GB 卡剩 1.5 GB 给 CUDA context 与碎片，**很紧**，2048² 就溢）→ VAE 在 DiT 释放后加载、整图解码（1024² 不触发 tiling）。每次生成多搬 31 GiB 权重、约 1.3 s，28 步在 4090（165 TFLOPS）上按 $$\eta = 0.45$$ 是 28 s，加起来 30 s 量级。要快，就得进第七章：INT4 之后 DiT 6.5 GiB 常驻、三段全部放得下、不再搬运。

## 三、VAE：峰值与分块

offload 只能搬权重；VAE 解码的峰值是激活，搬不走，只能切小。

### 1. 峰值的来源

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)：FLUX 1024² 的 VAE 解码激活 2 GiB、Wan 720p 81 帧 107 GiB。解码器的最后几级在像素分辨率上以 128 通道 fp32 工作，一份特征图 = 像素数 × 128 × 4 字节。VAE 默认 **fp32**（bf16 下重建有色带与色偏——VAE 的激活范围大、对精度敏感，SGLang 的 `--vae-precision bf16` 明确标为有损）。

### 2. tiling 与 slicing

- **Tiling**（`vae.enable_tiling()`）：把 latent 切成重叠的空间 tile 逐个解码，重叠区域线性混合掩盖接缝，所以结果与整图解码不是 bit-exact，接缝处可能看得出。tile 边长取自 VAE config 的 `sample_size`：FLUX 是 1024，即 $$128 \times 128$$ latent → $$1024 \times 1024$$ 像素，步距 0.75 个 tile（96 latent）；latent 边长超过 128 才切（`z.shape[-1] > self.tile_latent_min_size`），所以 FLUX 1024² 开了 tiling 也是整图解码，峰值仍是 2 GiB。2048² 的 latent 256，起点 0、96、192，切 $$3 \times 3 = 9$$ 块，峰值从整图的 8 GiB 降为一个 tile 的 2 GiB，时间略增（重叠部分重算）；
- **Slicing**（`enable_slicing()`）：batch 里的多张图逐张解码——只对 batch > 1 有用；
- **视频的时间分块**：3D VAE 的因果卷积让解码器可以按 latent 帧的 chunk 顺序解码（Wan 的 VAE 内建：每次解一个 latent 帧，每个因果卷积缓存最后 2 帧的特征作为因果上下文），峰值从 107 GiB 降到一个 latent 帧解出的 4 帧（按同样的估法约 5.3 GiB，另加各卷积缓存的 2 帧）；空间上再 tiling。HunyuanVideo 的 VAE 同样有 `enable_tiling` 的时空版本；接缝（尤其时间上的闪烁）是[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)的故障之一；
- **多卡**：xDiT 的 Parallel VAE 与 vLLM-Omni 的 `--vae-patch-parallel-size`——[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)。

{% include anim.html name="single-gpu-diffusion-execution-attention-compile-quantization-offload-vae-time-steps" title="Wan 3D VAE 按 latent 帧分块解码的逐步演示（缩小为 3 个 latent 帧 → 9 帧）" %}

### 3. VAE 的时间

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)按 MFU 0.05 估 1024² 解码 100 ms、Wan 7 s。它是 memory-bound 的卷积链，融合（GroupNorm + SiLU，第六章）、bf16（有损）、channels-last 布局各能省一些；在少步模型上（FLUX-schnell 4 步 DiT 0.6 s）它占到 15%，成为第二个优化对象——[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)。

## 四、attention 后端：FA2 / FA3 / SDPA

DiT 的 attention 是标准的双向 self-attention（无因果 mask），$$N = 4608$$、$$h = 24$$、$$d_h = 128$$。所有引擎默认走 FlashAttention 一族，差别在版本：

| 后端 | 实现 | H100 上 FLUX 一层 attention 的效率 | 备注 |
|---|---|---|---|
| PyTorch SDPA（`native`） | 按硬件分派到 FA2 / cuDNN / math | 与 FA2 相当 | diffusers 默认 |
| FlashAttention-2（`flash`） | 分块、不物化分数矩阵 | 峰值的 35–45%（Hopper 上 FA2 用不到 <span class="inline-tip" data-tip="warpgroup MMA：Hopper 上以 4 个 warp 为单位的异步 MMA 指令">wgmma</span>） | Ampere 的最优 |
| **FlashAttention-3**（`_flash_3_hub` / SGLang `fa`） | Hopper 专用：warp 特化、<span class="inline-tip" data-tip="Tensor Memory Accelerator，Hopper 起的异步张量搬运单元">TMA</span>、FP8 | 峰值的 60–75%，比 FA2 快 1.5–2× | Hopper 的最优；attention 占 20% → 端到端 5–10% |
| xformers | 旧 | 不再推荐 | |
| **SageAttention**（`sage`） | Q·K 量化到 INT8 / FP8，PV 保留 FP16 / FP8 累加 | 比 FA2 快 2–3×（Ampere / Ada 上收益最大） | **有损**，见第七章第 3 节；SageAttention 3 用 Blackwell 的 FP4 |

Table: FLUX attention 各后端的效率

图像模型 attention 只占 20%，换后端的端到端收益有限（FA2 → FA3 约 5–10%）；到视频的 72–87% 时它成了主项（[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)）。

## 五、编译与 CUDA graph

### 1. eager 的时间去哪了

FLUX 一层的算子：adaLN 调制（从条件向量算出 scale / shift / gate，6 个 $$[1, d]$$ 向量）、LayerNorm、调制乘加、QKV 投影（GEMM）、QK RMSNorm（Root Mean Square Layer Normalization，只按均方根缩放、不减均值的归一化）、RoPE、attention、输出投影（GEMM）、gate 乘、残差加、LayerNorm、调制、MLP 上投影（GEMM）、GELU、MLP 下投影（GEMM）、gate 乘、残差加——**四个 GEMM 加一个 attention，周围十几个逐元素 / 归一化算子**。eager 下每个算子一次 kernel launch（5–10 μs 的 CPU 开销）、各自读写一遍 $$[4608, 3072]$$ 的 bf16 张量（27 MiB，8 μs @ 3.35 TB/s）。57 层 × 15 个算子 = 855 次 launch，每步 5–10 ms 的纯开销，加上这些算子本身 memory-bound 的读写：这就是 eager 的 MFU 停在 0.31 而 GEMM 本身能到 0.7 的原因。

### 2. `torch.compile`

`torch.compile`（Inductor 后端）把逐元素算子融合进相邻的 GEMM 或彼此融合（一层的十几个小算子变成三四个融合 kernel），消掉多数 launch 与中间张量的读写；`mode="max-autotune"` 再为每个 GEMM 形状挑最优的 Triton / cuBLAS 配置。xDiT 实测 FLUX 单卡 6.71 → 4.30 s（1.56×），4 卡 USP 下更大（2.6×，因为每卡的 GEMM 更小、开销占比更高）。

扩散是编译的理想负载，理由都在[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的账上：

| 性质 | 对编译的意义 |
|---|---|
| 形状固定：$$N$$、$$d$$ 在一次生成里不变 | 一次编译、28 步复用；无 LLM decode 那种每步 $$N$$ 变化的重编译 |
| 每步相同：同一个图 28 次 | 编译成本被 28 步摊平；服务里被所有请求摊平 |
| 无数据依赖的控制流 | 整个 DiT 前向可以捕获成一张图 |

Table: 扩散负载对编译友好的性质

> [!NOTE] Java 经验参照：JIT 会自己把热路径编译掉
>
> "跑够多次就会被编译优化"是 JVM 给的直觉，扩散在这个直觉下是最理想的负载：一次生成同一张图跑 28 遍，形状一个字节都不变。xDiT 实测的 1.56× 就是这么来的。
>
> 三处不一样。**编译是阻塞的**：`torch.compile` 第一次前向要 1–3 分钟，期间什么都跑不了；JVM 的 JIT 在后台编译，解释器照常执行，用户感觉不到。**形状是编译的一部分**：传一个 768×1344 进来就是一次全新的编译，而 JVM 不会因为你传了不同长度的数组而重新编译方法——这就是"重编译风暴"这种故障只在这边存在的原因，也是服务必须预先声明一组分辨率（`--warmup-resolutions`）的原因。**结果会变**：融合改了浮点运算顺序，输出与 eager 不是 bit-exact（同类手段的实测量级是 SSIM 0.984 / PSNR 39.7 dB）；JIT 编译前后的 Java 方法返回值是一样的，这里要先接受"编译会让图片差一点点"，再去判断差多少。

代价：

- **编译时间**：FLUX 第一次前向 1–3 分钟（`max-autotune` 更久）。服务启动时要 warmup（SGLang 的 `--warmup-mode request`）；
- **动态分辨率 = 重编译**：用户请求 1024² 与 768×1344 是两个形状，各编译一次；分辨率组合多时是"重编译风暴"（[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)的故障之一）。对策：只允许一组预定义分辨率（SGLang 的 `--warmup-resolutions 1024x1024 768x1344` 启动时预编译）、或 `dynamic=True` 用符号形状（Inductor 对 GEMM 的调优会变弱）；
- **数值漂移**：融合改变了浮点运算顺序，输出与 eager 不 bit-exact，但 A/B 时要知道这不是 bug。同类"只改执行方式、不改模型"的手段的量级可以参考 SGLang 对 breakable CUDA graph（下一节）的实测：Qwen-Image 固定 seed 对 eager SSIM 0.984 / PSNR 39.7 dB，肉眼不可见；编译本身的漂移要按同样方法对基线图测。

### 3. CUDA graph 与 breakable CUDA graph

编译消掉的是**算子内**的开销；CUDA graph 消掉的是**算子间**的 CPU launch 开销——把一步的全部 kernel 录成一张图、一次提交。LLM decode 依赖它（每步只有几毫秒的计算、launch 开销占比大）；扩散的一步有一两百毫秒计算，launch 开销占比小，收益不如编译。但对**小模型 / 高分辨率下的多卡**（每卡计算变短）与**少步蒸馏模型**它又重要起来。

CUDA graph 的问题是全图必须静态：attention 的某些后端、集合通信（多卡）、依赖 prompt 长度的部分不能录进去。SGLang 的 **breakable CUDA graph**（`--enable-breakable-cuda-graph`）把 DiT 前向按固定分辨率分段捕获、attention 与集合通信留在 eager，两者交替执行；文档给出 Qwen-Image 1024² 在 2×H200 TP2 上每步 124.7 → 83.1 ms（1.5×，Qwen-Image 60 层小算子多、launch 占比高），代价是每张卡多 5 GB 捕获显存、每个服务分辨率都要预先捕获，且与 `torch.compile`、Cache-DiT 互斥。同一份文档写明，在这个配置上区域 `torch.compile` 没有改善稳态延迟，所以编译与 CUDA graph 谁的收益大要按模型和卡数实测。

## 六、融合 kernel：引擎的"fast path"

第五章的编译能融合"标准"的逐元素算子，但 DiT 特有的模式常常需要手写 kernel 才到极致。三个引擎都在积累这类 fast path：

| 模式 | 做什么 | 为什么值得手写 | 在哪 |
|---|---|---|---|
| **adaLN 调制融合** | LayerNorm + scale + shift（+ gate）一个 kernel | 每层两次，读写 $$[N, d]$$ 三遍变一遍 | SGLang `runtime/layers/fused_scale_shift_gate.py`（MiniMax-H3 另把各 block 的 TP AdaLN 投影合成一次 all-gather）；vLLM-Omni `diffusion/layers/adalayernorm.py` 的 CUDA 路径仍是原生实现 |
| **QK-norm + RoPE** | Q / K 的 RMSNorm 与旋转位置编码一个 kernel | 每层一次，$$[N, h, d_h]$$ 的两遍读写变一遍 | SGLang（FLUX / LTX-2 的 fused QK norm）；vLLM-Omni `diffusion/layers/fused_qk_norm_rope.py`（MiniMax-H3） |
| **packed QKV** | 三个投影合成一个 $$[d, 3d]$$ 的 GEMM | GEMM 越大效率越高；也方便量化与 all-to-all | 三者都有；SGLang 注：NVFP4 路径下看到分开的 `to_q/k/v` 说明量化没生效 |
| **GELU / gate epilogue** | 激活函数进 GEMM 的 epilogue（cuBLASLt） | 省一遍 $$[N, 4d]$$ 的读写 | SGLang `--quality high` 的 Wan FFN 路径 |
| **GroupNorm + SiLU**（VAE） | 解码器残差块里的归一化 + 激活 | VAE 是 memory-bound，省读写就是省时间 | SGLang 的 VAE fast path |

Table: DiT 特有的融合 kernel 模式

这些各自 1–5% 的收益，叠起来是 eager → 最优之间"编译之外的那一半"。SGLang 把有些 fast path 标为**近似**（`--quality high`：bit-exact 的 `lossless` 是默认），因为融合改变了累加顺序或用了低精度中间值——它们的 SSIM 门限是图像 0.95 / 28 dB、视频 0.92 / 24 dB。

## 七、量化与 8-bit attention：换更快的 Tensor Core

### 1. 收益的来源

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的 roofline：FLUX 单请求在算力屋顶上。量化在这里的收益**不是**"读的字节少了"（LLM decode 的逻辑），而是：

| 精度 | H100 Tensor Core 峰值 | 相对 bf16 | 权重字节 |
|---|---|---|---|
| BF16 | 989 T | 1× | 22.2 GiB |
| FP8（E4M3） | 1979 T | 2× | 11.1 GiB |
| INT8 | 1979 T | 2× | 11.1 GiB |
| INT4（Ada / Ampere 有；Hopper 无） | 4090：660 T vs bf16 165 T | 4× | 5.6 GiB |
| NVFP4（Blackwell） | B200：~9 P | 4× | 5.6 GiB |

Table: H100 各精度的 Tensor Core 峰值与权重字节

FP8 只对**线性层的 GEMM**（占 FLUX 每步的 80%）生效，attention 另有自己的 FP8 路径（FA3 FP8、SageAttention）。理论上限 GEMM 部分 2× → 端到端 1.6×；实践中量化 / 反量化的 scale 计算、部分层保留 bf16（首末层、adaLN）把它压到 **1.3–1.5×**（SGLang 与 vLLM-Omni 对 FP8 checkpoint 给出的数字都在这个范围）。

### 2. FP8：W8A8 与在线量化

- **权重**：按通道或按 block 的 scale，离线量化一次（NVIDIA ModelOpt 产出的 FP8 checkpoint，SGLang 用 `--transformer-path` 加载；diffusers 通过 `torchao` / `PipelineQuantizationConfig`）；
- **激活**：动态的 per-tensor 或 per-token scale，每个 GEMM 前算一次（在线量化）；
- **哪些层不量化**：输入投影、输出投影、adaLN 的 MLP 通常留 bf16——它们小、对精度敏感；
- **质量**：FP8 对 FLUX 一类的 DiT 几乎无损（PSNR > 35 dB），是三个引擎都推荐的"第一个有损选项"。FP8 的 NaN 是最常见的故障：激活里的离群值让 per-tensor scale 饱和——[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)。

### 3. SageAttention：为什么扩散能容忍 8-bit 的 Q·K

SageAttention 把 $$Q$$、$$K$$ 按 block 平滑后量化到 INT8，用 INT8 Tensor Core 算 $$QK^\top$$（Ada / Hopper 上 INT8 吞吐是 bf16 的 2×），softmax 后的 $$P$$ 与 $$V$$ 用 FP16 / FP8 累加。它的误差在 LLM 上会累积到 logits、改变采样的 token；在扩散上却几乎不可见——两个原因：

1. **每一步的误差被后续步的去噪吸收**：扩散的每步是在预测"当前 latent 里的噪声"，一步的小误差相当于多加了一点噪声，下一步会把它当作噪声去掉。这是扩散模型对近似计算（低精度 attention、跨步缓存、稀疏 attention）普遍鲁棒的根源，也是[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)与[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)的前提；
2. **输出是像素而不是离散 token**：LLM 的一个 logit 错位就换了一个词，图像的一个像素值偏 1/255 不可见。

代价仍然存在：SageAttention 在细节纹理、文字渲染上有可测的 PSNR 下降（对基线图 30–35 dB），所以三个引擎都把它列在"有损"栏，SGLang 除了全局的 `--attention-backend sage_attn`，还允许按请求覆盖（采样参数 `--attention-backend-override sage_attn`，在 breakable CUDA graph、`torch.compile` 下会被拒绝），不必全局开。

### 4. SVDQuant / Nunchaku：W4A4

4-bit 是另一个量级的问题：权重与激活都到 4 bit 时，两边的离群值都装不下 16 个量化级。LLM 的做法（SmoothQuant：把激活的离群值"搬"到权重上）不够——搬过去之后权重的离群值又量化不了。**SVDQuant**（Li 等 2024，ICLR 2025）的做法是**多加一条低秩分支吸收离群值**：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：SVDQuant：激活平滑后权重做 SVD，前 32 个奇异值走 16-bit 低秩分支吸收离群值，剩余走 INT4 Tensor Core
flowchart LR
    X["激活 X（有离群值）"] --> SM["<b>平滑</b><br/>$$\hat X = X / s$$<br/>• 离群值搬到权重"]
    SM --> SPLIT
    subgraph W["权重 $$\hat W = W \cdot s$$（离群值集中）"]
        direction TB
        SVD["<b>SVD</b><br/>$$\hat W = L_1 L_2 + R$$<br/>• 前 r=32 个奇异值 → $$L_1 L_2$$（16-bit）<br/>• 剩余 R → INT4"]
    end
    SPLIT["$$\hat X$$"] --> LR["<b>低秩分支</b><br/>$$\hat X L_1 L_2$$<br/>16-bit，秩 32，FLOPs 可忽略"]
    SPLIT --> Q4["<b>低比特分支</b><br/>$$Q(\hat X) \cdot Q(R)$$<br/>• INT4 Tensor Core"]
    LR --> ADD["+"]
    Q4 --> ADD
    ADD --> Y["输出"]

    classDef hi fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef lo fill:#fff7e0,stroke:#c98a00,color:#222
    class LR hi
    class Q4 lo
```

低秩分支的 FLOPs 是 $$2 N d r \times 2$$，$$r = 32$$ 时约是主 GEMM 的 2%；但它多读写一遍激活——**Nunchaku** 推理引擎把低秩分支的 kernel 融进 INT4 GEMM 的 kernel（共享输入的读取、把低秩输出直接加进累加器），才把这 2% 的 FLOPs 变成 2% 的时间而不是 20%。结果：FLUX.1-dev 显存 3.6× 缩减（22 → 6.5 GiB），16 GB 的笔记本 4090 上比 NF4 W4A16（只量化权重、算时反量化成 bf16）快 3×，比"bf16 + CPU offload"快 8.7×；LoRA 可以直接挂在低秩分支旁而不必重新量化。Blackwell 上有 NVFP4 版本。**Hopper 没有 INT4 Tensor Core**，所以 SVDQuant 在 H100 上没有加速（SGLang 文档：只支持 SM8x（Ampere / Ada）与 SM12x，不支持 Hopper SM90）——这是 4-bit 量化在消费卡上比在数据中心卡上更有价值的硬件原因。

### 5. 图像为什么对 W4 更敏感、怎么评

LLM 的 W4（GPTQ（逐层用二阶信息补偿误差的训练后权重量化方法） / AWQ（Activation-aware Weight Quantization，按激活大小保护关键权重的低比特量化方法））几乎无损，扩散的 W4 却要 SVDQuant 这样的方法才可用——因为扩散的输出是连续值、误差在 28 步里累积成可见的纹理 / 颜色偏移，且 DiT 的激活离群值比 LLM 更极端（adaLN 调制放大了某些通道）。评测也不同：

| LLM 量化评测 | 扩散量化评测 |
|---|---|
| 困惑度、下游任务准确率 | 对**同 seed 基线图**的 PSNR / SSIM / LPIPS（同一张图变了多少） |
| — | FID / ImageReward / HPSv2 在一个 prompt 集上（整体质量有没有掉） |
| — | 目测：文字渲染、手指、细纹理是最先坏的 |

Table: LLM 量化评测与扩散量化评测的差别

三个对基线图的度量：

1. **PSNR**（peak signal-to-noise ratio，峰值信噪比）：两张图逐像素差的均方误差 MSE，换成 $$\text{PSNR} = 10 \log_{10} \frac{255^2}{\text{MSE}}$$ dB。它只看像素值差多少，不看差在哪里。
2. **SSIM**（structural similarity）：在每个小窗口里比较两张图的局部均值、方差与协方差，取值 0–1，1 是完全相同；对整体亮度平移不如 PSNR 敏感，对结构（边缘、纹理）的破坏更敏感。
3. **LPIPS**（learned perceptual image patch similarity）：把两张图送进一个预训练 CNN，比较各层特征的距离，0 是完全相同；它最接近"人看着像不像"。

PSNR 的 dB 数换算回 0–255 的灰度级最直观：$$\text{RMS 偏差} = 255 / 10^{\text{PSNR}/20}$$。

| PSNR | 每个像素平均偏差（0–255 灰度级） | 典型来源 |
|---:|---:|---|
| 40 dB | 2.6 | `torch.compile` 的浮点漂移 |
| 35 dB | 4.5 | FP8 线性层 |
| 30 dB | 8.1 | SVDQuant INT4、TeaCache 0.4 |
| 28 dB | 10.2 | 明显可见的门槛 |

Table: PSNR 与每像素平均偏差的换算

偏差 2–3 个灰度级肉眼分不出，8 个灰度级集中在文字边缘与细纹理上时就能看见——这就是下面三档阈值的来由。注意它是**平均**：30 dB 可能是全图均匀偏 8 级，也可能是大部分像素不变、一个手指整个画错，所以 PSNR 之外还要看 LPIPS 与目测。

[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)展开。经验阈值：PSNR > 35 dB 不可见，30–35 dB 细看可见，< 28 dB 明显。FP8 通常 > 35，SVDQuant INT4 在 30 上下，NF4 W4A16 更低。

## 八、叠加顺序与收益表

### 1. 顺序

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：单卡优化的顺序：bf16 基线 → 无损装下 → 无损算快 → 几乎不可见的有损 → 可见但可接受的有损 → 多卡或换模型
flowchart TB
    S0["<b>bf16 eager 基线</b><br/>记录：每步 ms · 峰值显存 · 一组固定 seed 的输出图"] --> S1["<b>无损：装下</b><br/>• 模型级 offload<br/>• VAE tiling（重叠区混合，非 bit-exact）<br/>• 视频：逐层 offload"]
    S1 --> S2["<b>无损：算快</b><br/>• FA3<br/>• torch.compile（或 breakable CUDA graph）<br/>• 融合 kernel（默认 bit-exact 档）<br/>• warmup 预定义分辨率"]
    S2 --> S3["<b>有损 I：几乎不可见</b><br/>• FP8 线性层<br/>• SageAttention<br/>• 门限：PSNR > 35 dB"]
    S3 --> S4["<b>有损 II：可见但可接受</b><br/>• SVDQuant INT4（消费卡）<br/>• 跨步缓存（《跨步冗余》）<br/>• 稀疏 attention（《视频：长序列 attention》）<br/>• 门限：按产品定，PSNR 30 dB 上下"]
    S4 --> S5["还不够 → 多卡（《多卡并行》）或换模型（《少步与自回归》）"]

    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef warn fill:#fff7e0,stroke:#c98a00,color:#222
    classDef bad fill:#fff0f0,stroke:#c0504d,color:#222
    class S1,S2 ok
    class S3 warn
    class S4 bad
```

每一步都对着基线的固定 seed 图测 PSNR / SSIM，无损的应当在 40 dB 上下（编译的浮点漂移）或 bit-exact。

### 2. FLUX.1-dev 1024² 28 步

从 eager 基线出发逐项叠加，H100 与 4090 两列；H100 的 eager / compile 是 xDiT 实测，其余按各方法公开的加速比合成，标为估。4090 的前两行按同样的 $$\eta$$（0.31、0.49）与 165 TFLOPS 折算，28 步一列含每次生成 1.3 s 的模型级搬运：

| 配置 | H100 每步 | H100 28 步 | 4090 每步 | 4090 28 步 | DiT 段显存 | 输出（对基线 PSNR） | 来源 |
|---|---|---|---|---|---|---|---|
| bf16 eager，FA2 | 240 ms | 6.71 s | 约 1.45 s（DiT 常驻，另两段 offload） | ~42 s | 22.5 GiB | 基线 | xDiT 实测 |
| + `torch.compile` | 154 ms | 4.30 s | ~0.92 s | ~27 s | 22.5 GiB | 浮点漂移：≈ 40 dB、SSIM 0.98 级（参考值） | xDiT 实测 |
| + FA3（Hopper） | ~140 ms | ~3.9 s | — | — | 同 | 无损：只有浮点漂移 | 估（attention 20% × 1.7） |
| + FP8 W8A8 线性层 | ~105 ms | ~2.9 s | — | — | 11.3 GiB | 有损，轻微：~36 dB | 估（GEMM 部分 1.4×） |
| SVDQuant INT4（W4A4）+ compile | Hopper 无收益 | — | ~0.45 s | ~12 s | 6.5 GiB | 有损，可见但小：~30 dB | Nunchaku（4090 上比 W4A16 快 3×） |
| + SageAttention INT8 | ~95 ms | ~2.7 s | 再快 5–10% | ~11 s | 同 | 有损，轻微：~32 dB | 估 |

Table: FLUX.1-dev 1024² 28 步各配置的时间与显存

表里"输出"一列的 PSNR / SSIM 都是对同 seed 基线图的距离，第七章第 5 节解释这几个数怎么读。

**结论**：

- **编译是最大的一项无损收益**（1.56×）：扩散是形状固定、步数固定、每步相同的负载，几乎是 `torch.compile` 的理想用例；eager 下 GEMM 之外的几十个小算子占了近一半时间。
- **量化的收益来自 Tensor Core 峰值，不来自字节**：FLUX 单请求已经 compute-bound，权重从 22 GiB 变 11 GiB 本身不提速；提速的是 FP8 Tensor Core 的 2× 吞吐。这与 LLM decode 里"权重减半 → 时间减半"的逻辑相反。
- **24 GB 卡上的问题首先是装下**：不量化时靠模型级 offload 让 DiT 段独占显存，22.5 GiB 勉强放得下，28 步约 27–42 s；再省显存就用逐层 offload，4090 上搬运与计算差不多长。量化到 INT4 之后 6.5 GiB 常驻，才谈得上快。

### 3. Wan2.1-14B 720p 81 帧 50 步（单卡，实际几乎不这样跑）

| 配置 | 每步 | 50 步 | 显存 | 说明 |
|---|---|---|---|---|
| bf16 eager | ~40 s | ~35 min | 27 + 14 GiB | attention 72%，FA2 效率低 |
| + 逐层 offload | 同 | 同 | **11 GiB + 14 GiB 激活** | 免费：每层 0.7 s 计算 ≫ 27 ms 搬运 |
| + FA3 | ~26 s | ~22 min | 同 | attention 部分 1.7× |
| + compile | ~23 s | ~19 min | 同 | 线性部分 28% 里的小算子 |
| + FP8 | ~20 s | ~17 min | 同 | 只对 28% 的线性项 |
| + SageAttention | ~13 s | ~11 min | 同 | attention 部分再 2× |

Table: Wan2.1-14B 720p 单卡各配置的时间与显存

视频模型的单卡优化里 **attention 后端是主项、量化是次项**——与图像相反。再往下就是[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)的稀疏 attention 与[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)的多卡。

### 4. 实现对照

| 机制 | diffusers v0.40 | SGLang Diffusion v0.5.19 | vLLM-Omni v0.28 | xDiT |
|---|---|---|---|---|
| 模型级 offload | `pipe.enable_model_cpu_offload()` | `--text-encoder-cpu-offload` / `--vae-cpu-offload` / `--dit-cpu-offload`；`runtime/managers/memory_managers/component_residency.py` | `--enable-cpu-offload`；`diffusion/offloader/sequential_backend.py` | `--enable_model_cpu_offload` / `--enable_sequential_cpu_offload`（调 diffusers 的同名方法） |
| 逐层预取 | `model.enable_group_offload(use_stream=True)`（`hooks/group_offloading.py`） | `--dit-layerwise-offload`、`--dit-offload-prefetch-size`；`runtime/managers/memory_managers/layerwise_offload.py` | `--enable-layerwise-offload`；`offloader/layerwise_backend.py`、`distributed_layerwise_backend.py` | `--enable_group_cpu_offload`（diffusers 的 group offloading） |
| attention 后端 | `model.set_attention_backend("flash" / "_flash_3_hub" / "sage")`（`models/attention_dispatch.py`） | `--attention-backend fa / torch_sdpa / sage_attn / sage_attn_3 / …`；`runtime/layers/attention/selector.py` | `diffusion/attention/selector.py`、`attention/backends/` | `--attention_backend`；`xfuser/core/distributed/attention_backend.py` |
| 编译 | `torch.compile(pipe.transformer)` | `--enable-torch-compile`；`--warmup-resolutions` | 默认开启（`diffusion/compile.py::regionally_compile` 逐 block 编译，`--enforce-eager` 关闭） | `--use_torch_compile`（自定义 Inductor pass 在 `xfuser/compile/`） |
| CUDA graph | — | `--enable-breakable-cuda-graph`（`runtime/breakable_cuda_graph/`） | 无通用的 DiT CUDA graph；个别 pipeline（DreamZero）对编码器用 `torch.compile` 的 `reduce-overhead` 模式 | — |
| FP8 | `torchao` / `PipelineQuantizationConfig` | ModelOpt checkpoint：`--transformer-path` | `quantization_config` 设 `fp8`（在线动态 FP8，`--diffusion-quantization-config`；入口 `vllm_omni/quantization/factory.py`）；`diffusion/quantization/hsdp_fp8.py` 是它与 FSDP 的兼容层 | `--use_fp8_gemms`（`core/utils/runner_utils.py::quantize_linear_layers_to_fp8`、`model_executor/layers/fp8_linear.py`） |
| INT4 / NVFP4 | `NunchakuLiteQuantizationConfig`（`quantizers/nunchaku/`） | `--enable-svdquant --transformer-weights-path`；`runtime/pipelines/flux_2_nvfp4.py` | ModelOpt NVFP4（`modelopt_fp4`）、SVDQuant NVFP4（`quantization/svdquant_config.py`） | `--use_fp4_gemms`（`quantize_linear_layers_to_fp4` / `_to_nvfp4`，部分模型） |
| VAE 分块 | `vae.enable_tiling()` / `enable_slicing()` | `--vae-config.use-tiling` / `use-temporal-tiling` 等；`runtime/pipelines_core/stages/` | `distributed/vae_patch_parallel.py`、`--vae-use-tiling` | Parallel VAE（[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)） |
| 融合 fast path | — | `runtime/layers/fused_scale_shift_gate.py`、`--quality high` | `diffusion/layers/fused_qk_norm_rope.py` 等 | — |

Table: 单卡优化机制在四个引擎里的实现对照

### 5. 实践建议

一张 24 GB 以上的卡、diffusers、FLUX.1-dev、20 个固定 prompt 与 seed：按第 1 小节的顺序逐项打开，每一项记录每步耗时（用 `torch.cuda.Event` 夹住 transformer 的 forward，排除第一次编译）、峰值显存（`torch.cuda.max_memory_allocated`）、对基线图的 PSNR / SSIM / LPIPS。该看的：compile 的 1.5×、FA3 的 5–10%、FP8 的 1.3–1.4×、SVDQuant 在 4090 上的 3×；PSNR 从 > 40（compile）到 ~36（FP8）到 ~30（INT4）；文字与手指最先变。把这条"加速比—质量"曲线画出来，它是[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)配置推导的输入。

## 九、本文小结

| 项 | 规则 | 数字（FLUX.1-dev 1024²） |
|---|---|---|
| 无损先、有损后 | 装下 → 算快 → FP8 / Sage → INT4 / 缓存 / 稀疏 | 每步对固定 seed 基线测 PSNR |
| offload | 三段不必同时在卡；逐层预取的收益 = 每层计算 / 搬运 | 模型级 +1.3 s / 次；逐层：Wan 免费（0.7 s vs 27 ms）、FLUX 在 H100 上慢 6×（2.7 ms vs 16 ms），4090 上基本持平 |
| 文本编码器 | 只跑一次、4 MiB 输出：offload / 独立 stage / embedding 缓存 | T5-XXL 9 GiB |
| VAE | fp32、像素分辨率特征图；tiling / 时间分块（重叠区混合，非 bit-exact） | 1024² 2 GiB（不切）；2048² 8 GiB → 一个 tile 2 GiB；Wan 107 GiB → 按 latent 帧约 5.3 GiB |
| attention 后端 | FA3 比 FA2 快 1.5–2×<br/>图像占 20% → 端到端 5–10%<br/>视频是主项 | |
| 编译 | 形状固定 + 每步相同 = 理想负载；eager 一半时间在小算子 | 6.71 → 4.30 s（1.56×）；漂移 SSIM 0.98 级（参考 BCG 实测） |
| CUDA graph | 消 launch 开销<br/>扩散一步计算长、收益通常小于编译，launch 占比高的模型例外<br/>小模型 / 多卡 / 少步时重要 | Qwen-Image BCG 125 → 83 ms |
| 融合 kernel | adaLN、QK-norm + RoPE、packed QKV、GELU epilogue<br/>SGLang 默认 bit-exact，`--quality high` 为近似 | 各 1–5%，合起来是编译之外的那一半 |
| 量化 | 收益来自 Tensor Core 峰值，不来自字节 | FP8 GEMM 2× → 端到端 1.3–1.5×；Hopper 无 INT4 |
| SageAttention | INT8 Q·K，误差被后续去噪步吸收；仍是有损 | 对基线 30–35 dB |
| SVDQuant | 低秩分支吸收离群值 + Nunchaku 融合 kernel | FLUX 22 → 6.5 GiB；4090 上 3× vs W4A16 |
| 评测 | 对基线图的 PSNR / SSIM / LPIPS，不是困惑度 | > 35 不可见，30–35 细看可见 |

Table: 单卡扩散执行的规则与数字小结

单卡把 $$\eta$$ 从 0.31 推到 0.5 以上之后，下一个大项是账上的 $$T$$：28 步里有多少步的网络输出与上一步几乎相同、可以不算？[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)讨论跨步冗余——TeaCache、First-Block Cache、Cache-DiT 一族的缓存与跳步，它们把"$$T$$"换成"$$T_\text{full} + T_\text{hit} \cdot \epsilon$$"。

## 十、自测

1. 逐层 offload（`--dit-layerwise-offload`）在 Wan 14B 视频上"几乎免费"，在 FLUX 图像上让每步慢好几倍。用[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的数字解释：判据是什么？两个模型各是多少？

   <details markdown="1">
   <summary>答案</summary>
   判据：每层的计算时间 vs 该层权重的 H2D 搬运时间（PCIe 约 25 GB/s）。Wan 一层 0.67 GB → 27 ms，计算 29 s / 40 层 = 0.73 s，搬运 4%，可全部藏在计算后面。FLUX 一层 0.39 GB → 16 ms，H100 上计算 154 ms / 57 = 2.7 ms，搬运是计算的 6 倍，每步退化为搬 22 GiB 的 0.9 s；4090 上一层要算约 17.6 ms，搬运与计算差不多长。详见[第二章](#二三段的-offload装下)。
   </details>

2. FLUX 权重从 bf16 22 GiB 量化到 FP8 11 GiB，为什么每步时间不是减半、而只快 1.3–1.5×？在什么负载下"权重减半 → 时间减半"才成立？

   <details markdown="1">
   <summary>答案</summary>
   FLUX 单请求是 compute-bound（算术强度 3,100 ≫ 拐点 295），时间由 FLOPs / 峰值决定，读权重的字节数不是瓶颈；FP8 的收益来自 Tensor Core 峰值 2×，只作用于线性层（80%），且部分层留 bf16、有 scale 开销 → 1.3–1.5×。"权重减半 → 时间减半"只在 memory-bound 时成立：LLM decode batch 1。详见[第七章](#七量化与-8-bit-attention换更快的-tensor-core)。
   </details>

3. SVDQuant 在 RTX 4090 上让 FLUX 快 3×，在 H100 上却没有加速。为什么？它的低秩分支为什么必须与 INT4 kernel 融合？

   <details markdown="1">
   <summary>答案</summary>
   Hopper 没有 INT4 Tensor Core（有 FP8 / INT8），W4A4 在 H100 上只能反量化后用 bf16 / FP8 算，省显存不省时间；Ada / Ampere / Blackwell 有 INT4（或 NVFP4）Tensor Core，吞吐 4×。低秩分支 $$X L_1 L_2$$（秩 32）FLOPs 约 2%，但单独跑要多读写一遍激活 $$[N, d]$$——在 memory-bound 的小 kernel 上这是 20% 的时间；Nunchaku 把它融进 INT4 GEMM（共享输入读取、直接加进累加器）才让它只占 2%。详见[第七章](#七量化与-8-bit-attention换更快的-tensor-core)。
   </details>

4. 一个 FLUX 服务允许用户任选分辨率，开了 `torch.compile` 之后 p99 延迟反而恶化。最可能的原因是什么？两种对策？

   <details markdown="1">
   <summary>答案</summary>
   每个新的 $$(H, W)$$ 组合都是新形状，触发重编译（FLUX 一次 1–3 分钟），分辨率组合多时不断重编译。对策：只允许一组预定义分辨率并在启动时预编译（`--warmup-resolutions`）；或 `dynamic=True` 用符号形状（GEMM 调优变弱）。[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)称之为"重编译风暴"。详见[第五章](#五编译与-cuda-graph)。
   </details>

5. SageAttention 把 Q·K 量化到 INT8，LLM 上会改变生成的 token，扩散上却几乎不可见。两个原因？它仍然被列为"有损"，最先坏的是什么？

   <details markdown="1">
   <summary>答案</summary>
   （1）每步的误差相当于多加了一点噪声，被后续去噪步吸收；（2）输出是连续像素而不是离散 token，小偏差不可见。仍有可测的 PSNR 下降（30–35 dB），细纹理与文字渲染最先变，所以按请求可选而非全局默认。详见[第七章](#七量化与-8-bit-attention换更快的-tensor-core)。
   </details>

6. 一项优化让对基线图的 PSNR 从"bit-exact"降到 32 dB。每个像素平均偏了几个灰度级？只看 PSNR 能不能判断它可以上线？

   <details markdown="1">
   <summary>答案</summary>
   $$255 / 10^{32/20} = 255 / 39.8 \approx 6.4$$ 个灰度级（0–255）。不能只看 PSNR：它是全图平均，均匀的轻微偏移与"一处细节画错、其余不变"可以给出同一个数；要同时看 LPIPS（感知距离）并目测文字、手指、细纹理，上线前再做人工 A/B。详见[第七章](#七量化与-8-bit-attention换更快的-tensor-core)。
   </details>

[^q0]: bf16 放不下三段合计的 31.5 GiB，但 DiT 段只要 22.2 GiB 权重 + 0.3 GiB 激活：文本编码器 CPU offload（算完搬走）、VAE 最后再加载解码，24 GB 能放下（余 1.5 GB，2048² 会溢）。每次生成多搬 31 GiB 权重约 1.3 s。量化到 SVDQuant INT4 后 DiT 6.5 GiB，三段全部常驻。详见[第二章](#二三段的-offload装下)、[第三章](#三vae峰值与分块)、[第七章](#七量化与-8-bit-attention换更快的-tensor-core)。

[^q1]: H100：eager 240 ms → compile 154 ms（xDiT 实测 6.71 → 4.30 s）→ FA3 约 140 → FP8 约 105 → SageAttention 约 95 ms（后三项按各方法公开加速比合成）。4090：bf16 + 模型级 offload，eager 约 42 s、compile 约 27 s；SVDQuant INT4 + compile 约 12 s（Nunchaku：比 W4A16 快 3×）。详见[第八章](#八叠加顺序与收益表)。

[^q2]: offload 不改结果，FA3 只有浮点漂移；VAE tiling 在重叠区线性混合，与整图解码不完全相同，接缝处可能看得出；compile 有浮点漂移（参考同类手段 SGLang BCG 的实测：SSIM 0.984 / PSNR 39.7 dB），不可见；FP8 线性层约 36 dB，细看不可见；SageAttention 30–35 dB、SVDQuant INT4 约 30 dB，细纹理与文字渲染开始可见。判定标准是对同 seed 基线图的 PSNR / SSIM / LPIPS，不是 LLM 的困惑度。详见[第三章](#三vae峰值与分块)、[第七章](#七量化与-8-bit-attention换更快的-tensor-core)、[第八章](#八叠加顺序与收益表)。
