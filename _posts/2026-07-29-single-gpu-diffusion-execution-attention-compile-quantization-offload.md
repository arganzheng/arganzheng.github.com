---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（03）：单卡执行——attention 后端、编译、FP8 / INT4 与 offload"
subtitle: "Single-GPU Execution: Attention Backends, Compilation, FP8 / INT4 and Offloading"
tags: [Diffusion, DiT, Inference, torch.compile, FlashAttention, Quantization, SVDQuant, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-29
---

> **更新 @2026-12-30**：本文引用的是 diffusers v0.44.0（2026-12-29 发布）、SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）、xDiT 0.8.0（2026-11-13 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)算出，FLUX.1-dev 生成一张 1024² 的图，三段权重 31.5 GiB，一步 74 TFLOPs，而 eager 下只用上了 H100 峰值的 31%。这一篇不改模型、不减步数、只用一张卡，回答两件事：

1. **放得下吗**：31.5 GiB 的权重怎样放进 24 GB 的卡；
2. **算得快吗**：同样的 74 TFLOPs，怎样少花时间。

手段分三类：搬走暂时不用的权重（offload、VAE 分块）；让同样的计算跑得更满（attention 后端、编译、融合 kernel）；换成更低的精度，用更快的计算单元（FP8、INT8、INT4）。前两类不改计算公式，第三类改了数值，图会变，要量一量变了多少。

本篇要回答的核心问题是：

> **一张 24 GB 的 RTX 4090 上，12B 的 FLUX.1-dev 放不放得下？[^q0] 放下之后 28 步几秒，编译、FA3、INT8、INT4 各能降到多少？[^q1] 图片从哪一步开始和原来不一样，不一样是不是就等于变差？[^q2]**

## 一、总览

本篇按「先装下，再算满，最后换精度」排章。装不下就没有后面的事，所以 offload 和 VAE 分块在前。算满的手段不改数学公式，先做完再碰精度。换精度之前插一章讲怎样判断图变了，因为量化的每个选择都要靠它做决定。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先装下（offload、VAE 分块），再把算力用满（attention 后端、编译与融合），学会判断图变了多少，再换低精度，最后按顺序叠成收益表
flowchart TB
    subgraph FIT["放得下吗（第二、三章）"]
        direction TB
        C2["<b>三段的 offload（第二章）</b><br/>• 三段不必同时在卡上，粒度有三种<br/>• 逐层搬划不划算，看每层算多久、搬多久<br/>• 24 GB 卡上的三条路"]
        C3["<b>VAE：解码峰值怎样切小（第三章）</b><br/>• 峰值是激活，搬不走，只能切块<br/>• 图像切空间，视频切时间"]
        C2 -->|"权重搬得走，解码的激活搬不走"| C3
    end
    subgraph FAST["同样的计算，跑得更满（第四、五章）"]
        direction TB
        C4["<b>attention 后端（第四章）</b><br/>• FA3 为什么比 FA2 快<br/>• 图像上省一成，视频上省三成"]
        C5["<b>消掉小算子的开销（第五章）</b><br/>• eager 的时间花在哪<br/>• torch.compile、融合 kernel、CUDA graph"]
        C4 -->|"大算子快了，剩下十几个小算子"| C5
    end
    C6["<b>图变了多少，怎样判断（第六章）</b><br/>• PSNR / SSIM / LPIPS 量的是像不像<br/>• 舍入误差也会让图走上另一条路<br/>• 变没变差要看另一组指标"]
    C7["<b>量化：换更快的计算单元（第七章）</b><br/>• 收益来自峰值算力，不来自字节<br/>• INT8 / FP8、SVDQuant 的 INT4、8-bit attention"]
    C8["<b>叠加顺序与收益表（第八章）</b><br/>• FLUX、Wan 各一张表<br/>• 四个引擎的开关对照"]
    C3 -->|"放下了，再问快不快"| C4
    C5 -->|"再往下要改数值，先学会量差别"| C6
    C6 -->|"有了尺子，再降精度"| C7
    C7 -->|"按顺序叠起来"| C8
    classDef fit fill:#e3f2fd,stroke:#1565c0;
    classDef fast fill:#e8f5e9,stroke:#2e7d32;
    classDef lossy fill:#fdecea,stroke:#c62828;
    classDef sum fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 fit;
    class C4,C5 fast;
    class C7 lossy;
    class C6,C8 sum;
```

**说明**：

- **三段的 offload**：文本编码器、DiT、VAE 轮流上卡，峰值从 31.5 GiB 降到 22.5 GiB；核心问题第一问的答案在这里（[第二章](#二三段的-offload装下)）。
- **VAE 分块**：解码峰值是激活，不能搬，只能切成小块算；重叠区要混合，结果与整图解码不完全相同（[第三章](#三vae解码峰值怎样切小)）。
- **attention 后端**：FA3 让取数、矩阵乘、softmax 重叠起来，比 FA2 快 1.5–2 倍（[第四章](#四attention-后端fa2-到-fa3)）。
- **消掉小算子的开销**：编译让 H100 上的 FLUX 从 6.7 s 降到 4.3–4.5 s，是不改公式的手段里最大的一项（[第五章](#五消掉小算子的开销编译融合-kernelcuda-graph)）。
- **图变了多少**：固定 seed 比 PSNR，量的是和原图像不像，不是好不好；核心问题第三问的答案在这里（[第六章](#六图变了多少怎样判断)）。
- **量化**：4090 上 INT8 快 2.3 倍，INT4 快 3 倍；H100 没有 INT4 计算单元，W4A4 在它上面不加速（[第七章](#七量化换更快的计算单元)）。
- **叠加顺序与收益表**：把每一项的时间、显存、画质放在一张表里（[第八章](#八叠加顺序与收益表)）。

### 1. 六种手段各改账上的哪一项

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的两个式子是本篇的坐标：每步时间 = FLOPs ÷（峰值 × MFU），显存 = 权重 + 激活 + VAE 峰值。六种手段各改其中一项。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：六种手段各改账上的哪一项：attention 后端、编译与融合改 η，量化改峰值与权重字节，offload 改权重字节，VAE tiling 改解码峰值
flowchart LR
    subgraph OPT["六种手段"]
        direction TB
        A["<b>attention 后端</b><br/>FA2 → FA3"]
        C["<b>torch.compile / CUDA graph</b><br/>• 小算子融合<br/>• 一次提交一批 kernel"]
        F["<b>融合 kernel</b><br/>• adaLN<br/>• QK-norm + RoPE<br/>• GELU 并进 GEMM"]
        Q["<b>量化 FP8 / INT8 / INT4</b><br/>用峰值更高的计算单元"]
        O["<b>offload</b><br/>• 三段轮流在卡上<br/>• 逐层预取"]
        T["VAE tiling / slicing"]
    end
    subgraph LEDGER["改账上的哪一项
$$t_\text{step} = g \cdot \text{FLOPs}_\text{fwd} / (\text{峰值} \cdot \eta)$$
显存 = 权重 + 激活 + VAE 峰值"]
        direction TB
        ETA["$$\eta$$（MFU）"]
        PEAK["峰值（计算单元的精度）"]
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

    classDef same fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef lossy fill:#fff0f0,stroke:#c0504d,color:#222
    classDef approx fill:#fff7e0,stroke:#c98a00,color:#222
    class O same
    class A,C,F,T approx
    class Q lossy
```

颜色表示对输出的影响：绿色完全不改结果，黄色只在舍入或接缝处有差别，红色改了数值精度。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 三段的 offload | 三种粒度的显存与搬运量<br/>搬一次的下限与实测<br/>逐层预取：每层计算 / 搬运<br/>文本编码器放哪<br/>24 GB 卡上的三条路 |
| 三 | VAE | 峰值从哪来<br/>空间 tiling 与重叠区混合<br/>视频按时间分块<br/>解码要多久、用什么精度 |
| 四 | attention 后端 | FA2 为什么只用到 35%<br/>FA3 的三处重叠<br/>有哪些后端、各省多少 |
| 五 | 消掉小算子的开销 | eager 的 240 ms 花在哪<br/>`torch.compile` 与区域编译<br/>手写的融合 kernel<br/>CUDA graph |
| 六 | 图变了多少，怎样判断 | PSNR、SSIM、LPIPS<br/>舍入误差为什么会让图分叉<br/>像不像与好不好 |
| 七 | 量化 | 各精度的峰值<br/>INT8 / FP8<br/>INT4 与 SVDQuant<br/>8-bit attention |
| 八 | 叠加顺序与收益表 | 顺序<br/>FLUX 与 Wan 的两张表<br/>四个引擎的对照 |
| 九 | 本文小结 | 规则、数字、落地顺序 |
| 十 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、三段的 offload：装下

### 1. 三种粒度

offload 就是**让暂时不用的权重待在主机内存里**。按一次搬多少分三种：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：offload 的三种粒度：模型级三段轮流上卡，顺序级逐个子模块搬入搬出，分组级在另一条 stream 上预取下一组
flowchart TB
    subgraph M["模型级：pipe.enable_model_cpu_offload()"]
        direction LR
        M1["<b>文本编码器 → GPU</b><br/>算完搬回 CPU"] --> M2["<b>DiT → GPU</b><br/>28 步算完搬回 CPU"] --> M3["<b>VAE → GPU</b><br/>解码"]
    end
    subgraph S["顺序级：pipe.enable_sequential_cpu_offload()"]
        direction LR
        S1["<b>每个子模块</b><br/>用时搬入、用完搬出"]
    end
    subgraph G["分组预取：enable_group_offload(use_stream=True) / --dit-layerwise-offload"]
        direction LR
        G1["<b>按 block 分组</b><br/>• 算第 i 组时，另一条 stream 搬第 i + 1 组<br/>• 卡上只有两组"]
    end
    M -. "DiT 也放不下时，改成逐层搬" .-> S
    S -. "搬的时候不要干等，边算边搬" .-> G
```

![三种 offload 粒度下卡上的显存占用](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-offload-memory.svg)

| 粒度 | 显存 | 要搬多少 | 适用 |
|---|---|---|---|
| **模型级** | 最大的一段：DiT 22.2 + 激活 0.3 = 22.5 GiB | 每次生成把三段各搬一遍，31.5 GiB | 装得下 DiT、装不下三段 |
| **顺序级** | 一个子模块，不到 1 GiB | **每步** 22.2 GiB，28 步 622 GiB | 连 DiT 都装不下，又不在乎慢 |
| **分组预取** | 两组，约 1.5 GiB | 同顺序级 | 每层算得比搬得久：视频模型 |

Table: offload 的三种粒度

### 2. 搬一次要多久：下限与实测

PCIe 4.0 ×16 单向实际约 25 GB/s。按这个带宽，搬一遍的**下限**是：

| 搬什么 | 字节 | 时间下限 |
|---|---:|---:|
| 文本编码器（T5-XXL + CLIP） | 9.0 GiB = 9.7 GB | 0.39 s |
| DiT | 22.2 GiB = 23.8 GB | 0.95 s |
| VAE 解码器 | 320 MiB | 13 ms |
| 三段合计 | 31.5 GiB = 33.8 GB | 1.35 s |

Table: FLUX.1-dev 各段从主机内存搬到显存的时间下限

实测会比下限慢很多。PyTorch 官方博客在一张 H100 上测 FLUX.1-dev 28 步：不 offload 6.7 s，打开 `enable_model_cpu_offload()` 后 **21.5 s**，多出近 15 s，是下限的十倍以上。下限要成立有两个条件，默认用法往往一个都不满足：

- **主机内存要固定（pinned）**。普通内存随时可能被操作系统换走，GPU 不能直接读，驱动要先拷到一块固定的中转区，带宽只有几分之一。而且这种拷贝是同步的，不能和计算重叠。
- **用完不要再搬回去**。模型级 offload 用完一段会把它从显存拷回主机内存。权重是只读的，主机上留一份，用完直接丢弃显存里那份就行，这一半搬运可以省掉。

SGLang 默认 `--pin-cpu-memory`，用固定内存。自己写 offload 时也要先查这两条，再去调预取深度。

> [!NOTE] Java 经验参照：释放内存是免费的
>
> JVM 里「把不用的东西放掉」几乎不用想：引用断开，后台 GC 自己回收，付出的只是一点 CPU。显存不是这样：放掉之后**要用时还得搬回来**，FLUX 的 DiT 每搬一次至少 0.95 秒，是 H100 上算一步（154 ms）的六倍。
>
> 判断标准也换了。Java 里问「占不占得住堆」，这里问「付不付得起运费」：同一个逐层 offload 开关，在 Wan 上几乎免费，在 H100 的 FLUX 上让每步慢六倍。

### 3. 逐层预取什么时候免费

分组预取用两条 stream：一条搬第 $$i + 1$$ 层，一条同时算第 $$i$$ 层。两件事并行，每层的耗时是两者中较长的那个：

$$
t_\text{层} = \max(t_\text{算}, t_\text{搬})
$$

算得比搬得久，搬运就完全藏在计算后面。所以只要比较这两个数：

| 模型与卡 | 每层权重 | 搬一层 | 算一层 | 每步 | 结论 |
|---|---:|---:|---:|---:|---|
| Wan2.2-A14B 720p 81 帧，H100 | 0.71 GB | 29 ms | 29.2 s ÷ 40 = 730 ms | 29.2 s，不变 | 几乎免费 |
| FLUX 1024²，RTX 4090 | 0.42 GB | 17 ms | 657 ms ÷ 57 = 11.5 ms | 0.66 → 0.95 s | 慢 45% |
| FLUX 1024²，H100 | 0.42 GB | 17 ms | 154 ms ÷ 57 = 2.7 ms | 0.15 → 0.95 s | 慢 6 倍 |

Table: 逐层预取是否划算，取决于每层算多久、搬多久

**说明**：

- **同一个模型，卡越快越不划算**。H100 上慢 6 倍，但 H100 有 80 GB 显存，本来就用不着对 FLUX 做逐层 offload；真正需要它的 4090，只慢 45%。
- **每层权重是平均值**。FLUX 的双流 block 约 0.68 GB，单流约 0.28 GB。
- **CFG 不影响结论**：Wan 一层的 730 ms 已经是两次前向，权重只搬一次。
- 4090 的 657 ms 是 SVDQuant 论文的实测，H100 的 154 ms 来自 xDiT 的实测（28 步 4.30 s）。

下面把 H100 上的两个模型各缩成 4 层，逐步看两条 stream 怎样交替：

{% include anim.html name="single-gpu-diffusion-execution-attention-compile-quantization-offload-prefetch-steps" title="逐层预取的两条 stream：FLUX 与 Wan 的逐步演示（缩小为 4 层、预取深度 1）" %}

**预取深度**能多藏开头那一层的延迟，改变不了上面的 max：带宽不够时，提前搬几层都一样。SGLang 用 `--dit-offload-prefetch-size` 调它。这个值不是越大越好，提前搬进来的层要占显存，会挤掉激活的空间，要在目标配置上试两三个值。

SGLang 把 Wan、MOVA 这类视频模型的逐层 offload 放在 `--performance-mode memory` 里；对图像模型，它的调优指南建议显存够就关掉（`--dit-layerwise-offload false`）。

### 4. 文本编码器放哪

文本编码器最适合搬走：只跑一次、几十毫秒，输出只有 $$512 \times 4096 \times 2$$ 字节 = 4 MiB。有四种放法：

- **offload**（`--text-encoder-cpu-offload`）：用时搬上卡，算完释放。SGLang 对显存小于 30 GB 的卡自动打开。
- **在 CPU 上算**：T5-XXL 的 512 个 token 在 CPU 上要几秒，比搬上卡还慢，一般不做。
- **独立部署**：文本编码器单独占一个 stage 或一张卡，把 embedding 传给 DiT，见[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)。
- **不加载**：SD3 允许去掉 T5、只用两个 CLIP，省 9 GiB，代价是文字渲染和复杂 prompt 变差，见[《多模态（08）：Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)的消融。

**相同的 prompt 不用重算。** 同一个 prompt 换 seed 反复出图时，编码结果可以按 prompt 缓存，每条 4 MiB，一千条 4 GiB，放在主机内存就行。这是扩散推理里最像「前缀缓存」的东西：

- SGLang v1.0.1 默认打开 conditioning cache，每个 rank 最多 512 MiB、按 LRU 淘汰，除了文本 embedding 还缓存输入图的编码结果；`--disable-conditioning-cache` 关掉。
- vLLM-Omni 是 `PromptEmbedCache`，包住 pipeline 的 `encode_prompt`，按调用参数做 LRU。
- diffusers 的 `text_kv_cache` hook 是另一回事：在一次生成之内，把每个 block 的文本 K / V 投影只算一次、跨步复用，目前只接了 NucleusMoE-Image。

### 5. 24 GB 卡上的三条路

FLUX.1-dev 的 bf16 权重放进 24 GB 的卡，有三条路：

| 路线 | 卡上常驻 | 每步额外时间 | 代价 |
|---|---|---|---|
| 模型级 offload | DiT 22.2 + 激活 0.3 = 22.5 GiB | 无 | 每次生成多搬 31.5 GiB；只剩约 1.5 GiB，分辨率一高就溢出 |
| 逐层预取 | 约 1.5 GiB | 4090 上多约 45% | 主机内存要放得下全部权重并固定住 |
| 量化到 INT4 | DiT 6.1 GiB，三段都能常驻 | 反而快 3 倍 | 图会变（第六、七章） |

Table: 24 GB 卡跑 FLUX.1-dev 的三条路

所以第一问的答案是**放得下**，最省事的是第一条：

```python title="24 GB 卡上跑 bf16 的 FLUX.1-dev（diffusers v0.44.0）"
import torch
from diffusers import FluxPipeline

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()   # 三段轮流上卡；不要再调用 pipe.to("cuda")
image = pipe(prompt, height=1024, width=1024, num_inference_steps=28).images[0]
print(torch.cuda.max_memory_allocated() / 1024**3, "GiB")
```

显存再小一点，把 `enable_model_cpu_offload()` 那一行换成逐层预取。文本编码器和 VAE 直接留在卡上，两者合计 9.3 GiB：

```python title="把 DiT 换成逐层预取"
pipe.transformer.enable_group_offload(
    onload_device=torch.device("cuda"),
    offload_device=torch.device("cpu"),
    offload_type="block_level",
    num_blocks_per_group=1,   # use_stream 要求为 1
    use_stream=True,          # 另开一条 stream 预取下一个 block
)
pipe.text_encoder.to("cuda")
pipe.text_encoder_2.to("cuda")
pipe.vae.to("cuda")
```

### 6. 哪些东西搬不走

把一次 FLUX 1024² 生成里占显存的东西都列出来，能搬的只有权重：

| 对象 | 字节 | 什么时候必须在卡上 | 能不能搬走 |
|---|---|---|---|
| 文本编码器权重 | 9.0 GiB | 编码的 22 ms | 能 |
| DiT 权重（bf16） | 22.2 GiB | 每一步 | 能，逐层搬要每步付一次运费 |
| VAE 解码器权重（fp32） | 320 MiB | 解码的 102 ms | 能 |
| 残差流与一层的激活 | 270 MiB | 一次前向期间 | 不能 |
| latent 与文本 embedding | 0.5 MiB + 4 MiB | 全程 | 不值得 |
| VAE 的全分辨率特征图（fp32） | 2.0 GiB | 解码期间 | 不能，但可以切块（第三章） |
| 编译产物与 CUDA graph | 编译产物几十 MiB，CUDA graph 可达几 GiB | 捕获之后常驻 | 不能；换一个分辨率就作废（第五章） |

Table: 一次 FLUX 1024² 生成里占显存的东西，哪些搬得走

最后一行是全表唯一会因请求内容而作废的东西。因此服务要按分辨率分桶，不只是为了公平，也是为了让编译产物一直能用，这条线通到[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)的分池。

## 三、VAE：解码峰值怎样切小

### 1. 峰值从哪来

VAE 解码器一路把 latent 放大到像素分辨率。最后几层在全分辨率上工作，一份特征图是「像素数 × 128 通道 × 4 字节」：FLUX 1024² 是 512 MiB，几份同时存活，峰值约 2 GiB；2048² 是 8 GiB；Wan 720p 81 帧是 107 GiB，没有一张卡放得下。

这些是激活，算的时候必须在卡上，offload 帮不了忙。能做的只有**一次少算一点**。

### 2. 图像：切成重叠的 tile

`pipe.vae.enable_tiling()` 把 latent 切成小方块，逐块解码，再拼起来。FLUX 的 VAE 配置里 `sample_size = 1024`，所以一个 tile 是 $$128 \times 128$$ 的 latent，对应 $$1024 \times 1024$$ 像素；步距是 0.75 个 tile，即 96。

![2048² 的 latent 切成重叠的 tile 与重叠区的线性混合](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-vae-tiling.svg)

**说明**：

- **1024² 不会被切**。只有 latent 边长超过 128 才切，所以 1024² 打开了 tiling 也是整图解码，峰值仍是 2 GiB。
- **2048² 切 9 块**，起点是 0、96、192。峰值从 8 GiB 降到一个 tile 的 2 GiB，代价是重叠部分解码了两遍。
- **结果与整图解码不同**。重叠区做线性混合，掩盖接缝；边界附近的像素少看了一部分邻居，数值会差一点。

batch 里有多张图时，`enable_slicing()` 让它们逐张解码；batch 为 1 时没有作用。

### 3. 视频：按时间一帧一帧解

视频的峰值大在帧数上。Wan 的 VAE 用**因果卷积**：每一帧只依赖自己和前面的帧，不看后面。因此可以按 latent 帧顺序解码，每个卷积层只保留最近 2 帧的特征，供下一帧使用。

{% include anim.html name="single-gpu-diffusion-execution-attention-compile-quantization-offload-vae-time-steps" title="Wan 3D VAE 按 latent 帧分块解码的逐步演示（缩小为 3 个 latent 帧 → 9 帧）" %}

一个 latent 帧解出 4 帧像素，按同样的估法约 5.3 GiB，再加各层缓存的 2 帧。diffusers 的 `AutoencoderKLWan` 默认就这样解码，不需要打开开关；因果卷积本来就看不到后面的帧，所以这样切没有接缝。

HunyuanVideo 的 VAE 不是逐帧缓存，用的是时空两个方向的 tiling，时间接缝处可能出现闪烁，见[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)。多张卡时还可以每张卡解一块，见[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)。

### 4. 解码要多久、用什么精度

- **时间**：1024² 约 0.1 s，Wan 约 7 s，都是一次性的。它在 28 步的 FLUX 里只占 2%，在 4 步的模型里占比升到一成以上，见[《少步模型》](/few-step-diffusion-models-after-distillation.html)。
- **精度**：默认 fp32。FLUX、SD 一类 VAE 的激活范围大，换成半精度可能出色带、偏色，SGLang 把 `--vae-precision bf16` 列为改变质量的选项。
- **怎样更快**：解码器是一长串卷积，瓶颈在读写显存。把 GroupNorm 和 SiLU 融成一个 kernel、把内存布局换成 channels-last，都能省读写，做法与第五章相同。

## 四、attention 后端：FA2 到 FA3

### 1. FA2 在 H100 上为什么只用到 35%

DiT 的 attention 是标准的双向 self-attention，FLUX 里 $$N = 4608$$、24 个头、每头 128 维。它的核心是两次矩阵乘 $$QK^\top$$ 和 $$PV$$，中间夹一次 softmax。矩阵乘由 Tensor Core 算，很快；取数和 softmax 由普通单元算，慢。

FlashAttention-2 让同一组线程轮流做这三件事。Tensor Core 越快，等待的比例就越高。FlashAttention-3 的论文测得，FA2 在 H100 上只有峰值的 **35%**，而优化好的矩阵乘能到 80–90%。

### 2. FA3 做了什么

FA3 把三件事重叠起来，用到了 Hopper 的两样新硬件：异步搬数据的 <span class="inline-tip" data-tip="Tensor Memory Accelerator，Hopper 起的异步张量搬运单元">TMA</span>，和发出后不用等结果的矩阵乘指令 <span class="inline-tip" data-tip="warpgroup MMA，以 4 个 warp 为单位的异步矩阵乘指令">wgmma</span>。

![FA2 的串行执行与 FA3 的重叠执行](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-fa3-overlap.svg)

1. **取数和计算分工**：一组线程只负责用 TMA 取数，另外的线程只负责算，取数不再打断计算。
2. **两组计算线程错开**：一组算 softmax 时，另一组占着 Tensor Core。
3. **组内也重叠**：发出下一块的矩阵乘之后，不等它完成，接着算上一块的 softmax。

论文的消融（FP16、非因果、每头 128 维、序列长 8448）：去掉第 1 项是 570 TFLOPS，去掉第 3 项是 582，都打开是 661。综合起来，FA3 比 FA2 快 **1.5–2 倍**，最高到峰值的 75%。它的数值误差与 FA2 相同，但累加顺序不同，输出不是逐位一致。

kernel 层面的实现见[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html)。

### 3. 能省多少：图像一成，视频三成

用上面的利用率估算 H100 上每步的 attention 时间：

| 模型 | attention FLOPs / 步 | FA2（35%） | FA3（按快 1.5–2 倍） | 每步 | 省下的比例 |
|---|---:|---:|---:|---:|---:|
| FLUX.1-dev 1024² | 14.9 T | 43 ms | 21–29 ms | 154 ms（编译后） | 约 9–14% |
| Wan2.2-A14B 720p | 9.4 P | 27 s | 14–18 s | 39 s（FA2，估） | 约 23–35% |

Table: 换 FA3 对每步时间的影响（估算）

图像模型的 attention 占比小，换后端只省一成左右；视频模型上它是主项，值得先换。再往下就要减少 attention 本身的计算量，见[《视频的稀疏 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)。

### 4. 有哪些后端可选

| 后端 | 特点 | 什么时候用 |
|---|---|---|
| PyTorch SDPA（`native`） | 由 PyTorch 在 FlashAttention、cuDNN 等实现里挑 | diffusers 默认，不用装任何东西 |
| FlashAttention-2 | 一组线程串行做三件事 | Ampere、Ada |
| **FlashAttention-3** | 三件事重叠 | Hopper |
| cuDNN / FlashAttention-4 | 面向 Blackwell | SGLang 在 B200 / B300 上优先用 cuDNN，不支持的形状退回 FA4 |
| **SageAttention** | Q、K 量化到 8 bit | 改了数值，见第七章 |

Table: DiT 常用的 attention 后端

```python title="给 DiT 换 attention 后端（diffusers v0.44.0）"
pipe.transformer.set_attention_backend("_flash_3_hub")   # 从 Hub 下载编译好的 FA3
```

SGLang 用 `--attention-backend fa`，它会按显卡选 FA2、FA3 或 FA4。

## 五、消掉小算子的开销：编译、融合 kernel、CUDA graph

### 1. eager 的 240 ms 花在哪

FLUX 的一个单流 block 里，真正的大计算是几次矩阵乘和一次 attention。它们周围是一圈小算子：LayerNorm、乘 scale、加 shift、QK-norm、RoPE、GELU、拼接、乘 gate、残差相加，一层十几个。

在 eager 模式下，每个小算子都是一次独立的 kernel：CPU 发起一次（5–10 μs），从显存读一遍 $$[4608, 3072]$$ 的张量（28 MB），再写一遍。H100 上编译前后一步是 240 ms 和 154 ms，按项估算：

| 项 | 估算依据 | eager | 编译后 |
|---|---|---:|---:|
| 矩阵乘 | 59.4 T，按峰值的 85% | 71 ms | 71 ms |
| attention | 14.9 T，FA2 按 35% | 43 ms | 43 ms |
| 发起 kernel | 约 855 次 × 5–10 μs | 4–9 ms | 少几倍 |
| 小算子的读写 | 约 855 次 × 读写各 28 MB ÷ 3.35 TB/s | 约 14 ms | 少几倍 |
| 其余 | 实测减去上面各项 | 约 105 ms | 约 35 ms |

Table: H100 上 FLUX 一步的时间拆分（估算，合计为 xDiT 实测）

「其余」没有公开的逐项数据，能确定的是它大多随编译消失：小算子实际达不到满带宽，矩阵乘的实现没有针对形状挑选，kernel 之间还有空隙。所以**时间不能只归给 CPU 发起 kernel 的开销**，那一项本身不到 10 ms。

### 2. 融合：三遍读写变一遍

以 adaLN 调制为例，它要算 $$\text{norm}(x) \times (1 + \text{scale}) + \text{shift}$$。写成 PyTorch 是一行，eager 下是三个 kernel：

![adaLN 调制融合前后的执行与中间结果](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-fused-adaln.svg)

融合的意思是把三步写进同一个 kernel：读一次 $$x$$，在寄存器里连着算完，写一次结果。公式没变，少了两次发起、两遍读和两遍写。

### 3. `torch.compile`：让编译器自动融合

`torch.compile` 把一次前向捕获成计算图，自动把相邻的小算子融成一个 kernel，一层的十几个小算子变成三四个。

- **收益**：FLUX.1-dev 28 步在 H100 上，xDiT 实测 6.71 → 4.30 s（1.56 倍），PyTorch 博客实测 6.7 → 4.5 s（1.5 倍）。
- **代价**：第一次前向要先编译，整个 DiT 一起编译要 67.4 s。

扩散模型很适合编译：形状在 28 步里不变，每步跑同一张图，前向里没有依赖数据的分支，编译一次可以反复用。

**区域编译**把首次编译时间降了下来。57 层里只有两种 block，编译一次就能给所有同类层用：

```python title="区域编译（diffusers v0.44.0）"
pipe.transformer.compile_repeated_blocks(fullgraph=True)
```

同一篇博客里，冷启动从 67.4 s 降到 9.6 s，运行速度几乎不变；有编译缓存时只要 2.4 s。vLLM-Omni 默认就用区域编译，`--enforce-eager` 关闭。

**换分辨率会重新编译。** 编译结果是针对形状的，1024² 和 768×1344 是两个形状。用户能任意指定分辨率时，就会不停地触发编译。两种对策：

- 只开放一组分辨率，启动时全部预热，SGLang 是 `--warmup-resolutions 1024x1024 768x1344`；
- `dynamic=True`，用符号代替具体形状，一份编译结果适配多种大小，但针对形状的优化会变弱。

> [!NOTE] Java 经验参照：JIT 会自己把热路径编译掉
>
> 「跑够多次就会被编译优化」是 JVM 给的直觉，扩散在这个直觉下是最理想的负载：同一张图跑 28 遍，形状一个字节都不变。有三处不一样：
>
> 1. **编译是阻塞的**。JVM 在后台编译，解释器照常执行；`torch.compile` 第一次前向要等编译做完。
> 2. **形状是编译结果的一部分**。JVM 不会因为数组长度变了就重新编译方法，这里会。
> 3. **结果会变**。JIT 编译前后的方法返回值相同；融合改了浮点运算的舍入位置，图会和 eager 有差别（第六章）。

### 4. 手写的融合 kernel

编译器认得通用的逐元素算子，DiT 特有的几种组合还是手写更好。SGLang、vLLM-Omni 都在积累这类 kernel：

| 组合 | 做什么 | 省在哪 |
|---|---|---|
| **adaLN 调制** | LayerNorm + scale + shift（+ gate） | 每层两次，三遍读写变一遍 |
| **QK-norm + RoPE** | Q、K 的归一化与旋转位置编码 | 每层一次，两遍读写变一遍 |
| **合并 QKV** | 三个投影合成一次大的矩阵乘 | 矩阵越大效率越高 |
| **GELU 并进矩阵乘** | 矩阵乘写结果之前顺手算激活函数 | 省一遍 $$[N, 4d]$$ 的读写 |
| **GroupNorm + SiLU** | VAE 解码器的残差块 | VAE 的瓶颈就是读写 |

Table: DiT 和 VAE 里值得手写的融合

手写 kernel 和 `torch.compile` 省的是同一块开销，不能把两边的收益相加。flux-fast 就观察到，开了编译之后，合并 QKV 不再有可测的加速。

融合会不会改结果，取决于舍入的位置变没变。SGLang v1.0.1 按这一点把请求分成三档，由 `--quality` 选择：

| 档位 | 包含什么 | 与参考实现的关系 |
|---|---|---|
| `exact` | 只用逐位一致的融合 | 同一环境下逐位相同 |
| `lossless`（默认） | 再加上只改变舍入位置的融合 | 公式和精度不变，输出不逐位相同 |
| `high` | 再加上降低精度、跨步复用等近似手段 | 计算内容变了，要做质量评测 |

Table: SGLang v1.0.1 的三档 quality

`lossless` 是默认值，它的意思是「每个算子的误差不比原来大」，**不是逐位相同**。要逐位复现，得显式选 `exact`。

### 5. CUDA graph：一次提交一整批 kernel

编译减少了 kernel 的个数，剩下的每个仍要 CPU 单独发起。CUDA graph 把一串 kernel 录下来，以后一次提交。

LLM decode 很依赖它，因为每步只有几毫秒，发起的开销占比高。FLUX 一步有一百多毫秒，GPU 一直在忙，CPU 早就把后面的 kernel 排好了，省不出多少。所以它的收益要看**一步有多短**：

| 负载 | 不用 | 用 CUDA graph | 变化 |
|---|---:|---:|---:|
| FLUX.3 蒸馏版 NVFP4，GB300，整张图 | 0.563 s | 0.436 s | 省 22.5% |
| JoyEcho（音视频），整段请求 | 2.366 s | 1.058 s | 快 2.2 倍 |
| LongCat-Image 50 步，H200，每步 | 177.0 ms | 173.1 ms | 省 2% |

Table: SGLang 文档给出的 CUDA graph 收益

录制有个限制：图里的一切必须固定，形状不能变，集合通信和部分 attention 也录不进去。SGLang 的 **breakable CUDA graph** 把前向切成几段，能录的录下来，录不了的留在 eager，两者交替执行。使用时要知道：

- 与 `torch.compile`、Cache-DiT 互斥；
- 每个分辨率要预先录制，没录过的请求退回 eager；
- 录制结果要占显存，每卡几 GiB；
- v1.0.1 有一份验证过的模型名单，FLUX.1-dev、Qwen-Image、Z-Image 都在里面；名单外的模型只给警告，不会自动关闭，要自己核对输出。

SGLang 的调优指南也说得很明确：步数多、已经被大算子占满的模型（它列了 FLUX.1-dev、Qwen-Image、Wan2.1），先看 profile 再决定要不要开。

## 六、图变了多少，怎样判断

### 1. 三个和原图比的度量

换了执行方式或精度之后，固定同一个 prompt 和 seed，和原来那张图比：

1. **PSNR**（peak signal-to-noise ratio，峰值信噪比）：逐像素求差，取均方误差 MSE，再换算成 $$10 \log_{10} \frac{255^2}{\text{MSE}}$$，单位 dB。只看差多少，不看差在哪。
2. **SSIM**（structural similarity，结构相似度）：在每个小窗口里比较局部的均值、方差和协方差，1 表示完全相同。对边缘、纹理的改变更敏感。
3. **LPIPS**（learned perceptual image patch similarity，学习感知相似度）：把两张图送进一个预训练网络，比较各层特征的距离，0 表示完全相同。

PSNR 可以换算成平均每个像素差几个灰度级，$$255 / 10^{\text{PSNR}/20}$$：

| PSNR | 平均偏差（0–255 灰度级） |
|---:|---:|
| 40 dB | 2.6 |
| 34.5 dB | 4.8 |
| 28 dB | 10.2 |
| 21 dB | 22.7 |

Table: PSNR 与每像素平均偏差的换算

它是全图平均：28 dB 可能是整张图均匀偏了 10 级，也可能是大部分没变、一只手画成了另一个姿势。所以还要看 LPIPS，并且亲眼看图。

### 2. 舍入误差也会让图走上另一条路

直觉上，只改了舍入位置，图应该几乎一样。实际不是。每一步的输出是下一步的输入，微小的差别会在几十步里放大。SGLang 文档里有几组实测：

| 改了什么 | PSNR |
|---|---:|
| FLUX.1-dev，`exact` 与 `lossless`（只有舍入位置不同） | 34.5 dB |
| FLUX.1-dev，同一档位，1 张卡与 2 张卡 | 32.5 dB |
| ERNIE-Image 50 步，一个看似无害的 norm 融合 | 18.8 dB |

Table: 只有舍入差别时的 PSNR（SGLang v1.0.1 文档）

第二行最能说明问题：代码、权重、精度都没变，只是多用了一张卡，图就差了 32.5 dB。这时两张图没有谁对谁错，都是模型正常的输出。

可以这么理解：扩散生成像从山顶放一个球，微小的推力就可能让它滚进旁边另一条沟。两条沟都通向合理的图，只是细节不同。

### 3. 像不像，和好不好，是两件事

因此判断一项优化能不能用，要看两组指标：

| 问题 | 指标 | 怎样测 |
|---|---|---|
| 和原图像不像 | PSNR / SSIM / LPIPS | 固定 seed，一对一比较 |
| 整体变没变差 | FID、ImageReward、HPSv2、人工盲评 | 一批 prompt 各出一批图，比较总体分数 |

Table: 两组指标回答两个问题

[SVDQuant 论文](https://arxiv.org/abs/2411.05007)把 FLUX.1-dev（50 步，MJHQ 数据集）量化后的两组指标都给了：

| 精度 | PSNR ↑ | LPIPS ↓ | FID ↓ | ImageReward ↑ |
|---|---:|---:|---:|---:|
| bf16（原图） | — | — | 20.3 | 0.953 |
| SVDQuant INT8（W8A8） | 27.0 | 0.089 | 20.4 | 0.948 |
| SVDQuant INT4（W4A4） | 21.0 | 0.223 | 19.9 | 0.935 |
| NF4（W4A16，只量化权重） | 19.5 | 0.272 | 20.6 | 0.910 |

Table: FLUX.1-dev 各量化精度的两组指标

INT4 的 PSNR 只有 21 dB，每个像素平均差 23 级，图明显不是同一张。可它的 FID 与原模型持平，ImageReward 只低 2%：**图变了，质量基本没掉**。

所以：

- **PSNR 高**，可以放心说没变；
- **PSNR 低**，不能直接说变差，要再看总体指标和人工评测；
- **PSNR 低到个位数或十几，或者图里出现噪点、色块**，多半是实现错了，先查 bug。

SGLang 对不逐位相同的改动，默认门限是图像 SSIM 0.95 / PSNR 28 dB、视频 0.92 / 24 dB。这是代码回归测试用的线：超过它说明改动影响大，需要专门评测，不等于肉眼看不出。用哪些 prompt、怎样组织评测，见[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)。

## 七、量化：换更快的计算单元

### 1. 收益来自峰值算力，不来自字节

LLM decode 量化之后变快，是因为要读的权重少了一半。FLUX 不一样：单个请求就已经把算力占满（[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的 roofline），权重读得快一点没有用。它变快，是因为低精度的矩阵乘用的是**峰值更高的计算单元**：

| 精度 | H100 SXM | RTX 4090 | FLUX 权重 |
|---|---:|---:|---:|
| BF16 | 989 T | 165 T | 22.2 GiB |
| FP8 | 1979 T（2×） | 330 T（2×），累加器用 FP16 时 661 T | 11.1 GiB |
| INT8 | 1979 T（2×） | 661 T（4×） | 11.1 GiB |
| INT4 | 没有 | 1321 T（8×） | 5.6 GiB，加上低秩分支 6.1 GiB |

Table: 两种卡上各精度的 Tensor Core 峰值（稠密，不计稀疏加速；4090 的数字来自 NVIDIA Ada 白皮书）

**说明**：

- **同一种精度，换一张卡收益就不同**。4090 上 INT8 是 bf16 的 4 倍，H100 上只有 2 倍。
- **H100 没有 INT4 单元**。W4A4 放到 H100 上，要先还原成更高的精度再算，省显存，不省时间。Nunchaku、diffusers 的 Nunchaku Lite、SGLang 都写明不支持 Hopper。
- **Blackwell 用 NVFP4**：4 位浮点，峰值是同卡 bf16 的 4 倍，每 16 个数共用一个 scale。
- **只量化权重不加速**。NF4 这类 W4A16 方法，算的时候要把权重还原成 bf16，用的仍是 bf16 单元。PyTorch 博客在 H100 上测得，FLUX 换 NF4 后从 6.7 s 变成 7.3 s，慢了一点，但显存从 33 GB 降到 15 GB。

峰值翻几倍，端到端不会快几倍：attention、小算子、没量化的层都还是原来的速度。

### 2. INT8 和 FP8：第一个该试的精度

量化一个线性层分三步：给激活算一个 scale，缩放后存成 8 位；用 8 位矩阵乘；乘回两个 scale。scale 由这一组数里绝对值最大的那个决定，所以**离群值**很关键：

![同一组激活值量化到 INT8 与 INT4 的结果](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-quant-outlier.svg)

8 位有 127 个正整数可用，被一个 12 撑大之后，0.9、0.7、0.5 还分得开；4 位只有 7 个，它们就只剩 0 和 1.71。这就是 8 位容易、4 位难的原因。

落到实现上有三个选择：

- **权重**：每个输出通道一个 scale，提前算好，存进 checkpoint 或加载时转换。
- **激活**：运行时算（动态），或提前用一批样本标定（静态）。动态的更稳，每层多一次求最大值。
- **哪些层保留 bf16**：输入投影、输出投影、adaLN 里生成 scale / shift 的线性层。它们计算量小、对误差敏感。

实测在 4090 上，INT8 让 FLUX 的一步从 657 ms 降到 **282 ms**，2.3 倍；图与原图的 PSNR 是 27.0 dB，FID 和 ImageReward 基本不变。

```python title="FLUX.1-dev 的动态 FP8（diffusers v0.44.0 + torchao）"
import torch
from diffusers import DiffusionPipeline, PipelineQuantizationConfig, TorchAoConfig
from torchao.quantization import Float8DynamicActivationFloat8WeightConfig

quant = PipelineQuantizationConfig(
    quant_mapping={"transformer": TorchAoConfig(Float8DynamicActivationFloat8WeightConfig())}
)
pipe = DiffusionPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev", quantization_config=quant, dtype=torch.bfloat16
).to("cuda")
pipe.transformer.compile_repeated_blocks(fullgraph=True)
```

FP8 最常见的故障是出黑图或 NaN：激活里有超出标定范围的离群值，见[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)。

### 3. INT4：SVDQuant 怎样处理离群值

4 位的难点在离群值，而且权重和激活两边都有。LLM 常用的办法是 SmoothQuant：激活的某一列除以 10，权重对应的一行乘以 10，乘积不变，激活的离群值就没了。但离群值只是搬了家，权重那一行变大了 10 倍，权重也只有 4 位，还是装不下。

**SVDQuant**（Li 等，ICLR 2025）多走一步：变大的权重里，离群的部分结构很简单，用一个很小的低秩矩阵就能表示。把它单独拿出来用 16 位算，剩下的部分没有离群值，再用 INT4 算。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：SVDQuant：激活平滑后权重做 SVD，前 32 个奇异值走 16-bit 低秩分支吸收离群值，剩余走 INT4 Tensor Core
flowchart LR
    X["激活 X（有离群值）"] --> SM["<b>平滑</b><br/>$$\hat X = X / s$$<br/>• 离群值搬到权重"]
    SM --> SPLIT
    subgraph W["权重 $$\hat W = W \cdot s$$（离群值集中）"]
        direction TB
        SVD["<b>SVD</b><br/>$$\hat W = L_1 L_2 + R$$<br/>• 前 r = 32 个奇异值 → $$L_1 L_2$$（16 bit）<br/>• 剩余 R → INT4"]
    end
    SPLIT["$$\hat X$$"] --> LR["<b>低秩分支</b><br/>$$\hat X L_1 L_2$$<br/>• 16 bit、秩 32"]
    SPLIT --> Q4["<b>低比特分支</b><br/>$$Q(\hat X) \cdot Q(R)$$<br/>• INT4 Tensor Core"]
    LR --> ADD["+"]
    Q4 --> ADD
    ADD --> Y["输出"]

    classDef hi fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef lo fill:#fff7e0,stroke:#c98a00,color:#222
    class LR hi
    class Q4 lo
```

沿用上一张图的 4 个激活值，配一个 4×4 的权重，三种做法各算一遍：

![SVDQuant 的平滑、低秩分解与量化误差](/img/in-post/single-gpu-diffusion-execution-attention-compile-quantization-offload-svdquant-values.svg)

**说明**：

- **① 直接量化**：scale 是 $$12 / 7 = 1.71$$，激活变成 (1.71, 0, 12, 0)，输出误差 1.55。
- **② 平滑**：激活的最大值降到 1.2，scale 变成 0.17，激活基本保住了。但权重第 3 行变成 5、−8、3、6，scale 被撑到 1.14，其余三行大多被舍成 0 或 ±1.14。误差降到 0.84。
- **③ 再抽掉低秩部分**：第 3 行几乎全被秩 1 的部分拿走，剩余 R 的最大绝对值从 8.0 降到 0.70，scale 只有 0.10。误差降到 0.10。

例子里秩 1 就够，实际 $$d = 3072$$ 的权重取秩 32。

**低秩分支的开销在读写，不在计算。** 它的 FLOPs 约是主计算的 $$2r / d = 64 / 3072 \approx 2\%$$，但要把整份激活多读一遍、多写一遍。论文测得，单独跑这条分支会多花 4 位分支约 50% 的时间。配套引擎 **Nunchaku** 把它的前一半并进量化激活的 kernel（两者读同一份输入），后一半并进 INT4 矩阵乘的 kernel（两者写同一份输出），开销降到 5–10%。这与第五章的融合是同一个道理。

桌面版 4090 上 FLUX 一步的实测：

| 做法 | 每步 | 相对 bf16 |
|---|---:|---:|
| bf16 | 657 ms | 1× |
| INT8 | 282 ms | 2.3× |
| 直接 INT4 | 212 ms | 3.1× |
| SVDQuant，低秩分支单独跑 | 250 ms | 2.6× |
| SVDQuant + Nunchaku | 218 ms | 3.0× |

Table: RTX 4090 上 FLUX 一步的时间（SVDQuant 论文 Table 4）

DiT 权重从 22.2 降到 6.1 GiB。16 GB 的笔记本 4090 上收益更大，因为原模型要靠逐层搬运，量化后整个放得下，论文测得总共快 10.1 倍。LoRA 也可以直接挂在低秩分支旁边，不必重新量化。

### 4. 图像为什么比 LLM 更怕 4 bit

LLM 的 W4（<span class="inline-tip" data-tip="逐层用二阶信息补偿误差的训练后权重量化方法">GPTQ</span>、<span class="inline-tip" data-tip="Activation-aware Weight Quantization，按激活大小保护关键权重的低比特量化方法">AWQ</span>）通常几乎无损，扩散的 W4A4 却要 SVDQuant 这样的方法。原因有三个：

- **激活也要量化**。LLM 的瓶颈在读权重，只压权重就有收益，激活留在 16 位；扩散要用上 INT4 单元，两边都必须是 4 位。
- **adaLN 让离群值更难处理**。每步的 scale 由时间步决定，运行时才知道，那些提前把权重旋转一下、让离群值摊开的方法用不上。
- **误差会沿步数传递**。输出是连续的像素，前一步的偏差进入下一步，几十步后变成看得见的细节变化。

评测也因此不同：LLM 看困惑度和下游任务准确率，扩散看第六章的两组指标，再加上目测。文字、手指、细纹理最先出问题。

### 5. SageAttention：把 attention 的矩阵乘也换成 8 bit

前面量化的是线性层。**SageAttention** 量化的是 attention 里的 $$QK^\top$$：Q、K 用 INT8，softmax 后的 $$P$$ 与 V 相乘用 FP8 或 FP16。第二代的论文测得，它在 H100 和 4090 上分别是 FA2 的 2.6 倍和 2.9 倍，与 FP8 版的 FA3 速度相当而误差更小。它对视频价值最大：HunyuanVideo 在 L20 上从 2221 s 降到 1486 s，CogVideoX 1.5-5B 在 4090 上从 1040 s 降到 577 s。

Q、K 能降到 8 位，靠的是两点：

1. **K 先减去均值**。DiT 的 K 往往每个通道都有一个很大的公共偏移，减掉它之后数值范围小得多。它也不影响结果：同一行的所有分数都减去同一个数，softmax 不变。
2. **softmax 之后只剩相对大小**。分数的小误差只让各个权重略微增减，相加之后大多抵消。

质量上，论文用总体指标评测：FLUX（schnell）的 FID 从 10.960 变成 10.927，HunyuanVideo、CogVideoX 的各项分数也基本不变。和其他改动一样，它会让固定 seed 的图走上另一条路，所以三个引擎都把它列在改变输出的一栏，默认不开。SGLang 可以全局打开（`--attention-backend sage_attn`），也可以按请求覆盖（`--attention-backend-override sage_attn`）；后者在 CUDA graph 和 `torch.compile` 下会被拒绝。

> [!NOTE] 扩散能容忍近似计算，和舍入误差会放大，矛盾吗
>
> 两句话说的是两件事。近似之后，每一步都仍然朝「像一张合理的图」的方向走，前面的偏差被当成噪声处理，所以**质量**保得住；但走到的是哪一张合理的图，会因为微小差别而不同，所以**与原图的相似度**保不住。[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)和[《视频的稀疏 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)的近似方法，前提也是这一点。

## 八、叠加顺序与收益表

### 1. 顺序

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：单卡优化的顺序：bf16 基线 → 装下 → 不改公式地算快 → 8 bit → 4 bit 与其他近似 → 多卡或换模型
flowchart TB
    S0["<b>bf16 eager 基线</b><br/>• 记录每步时间与峰值显存<br/>• 固定一组 prompt 和 seed，存下输出图"] --> S1["<b>装下</b><br/>• 模型级 offload<br/>• 视频：逐层预取<br/>• 高分辨率：VAE tiling"]
    S1 --> S2["<b>不改公式，算得更满</b><br/>• FA3（Hopper）<br/>• 区域编译，或 CUDA graph<br/>• 预热要服务的分辨率"]
    S2 --> S3["<b>8 bit</b><br/>• FP8 / INT8 线性层<br/>• 视频：SageAttention<br/>• 开始要看总体质量指标"]
    S3 --> S4["<b>4 bit 与其他近似</b><br/>• SVDQuant（Ampere、Ada、Blackwell）<br/>• 跨步缓存（《跨步冗余》）<br/>• 稀疏 attention（《视频的稀疏 attention》）"]
    S4 --> S5["还不够 → 多卡（《多卡并行》）或换少步模型（《少步模型》）"]

    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef warn fill:#fff7e0,stroke:#c98a00,color:#222
    classDef bad fill:#fff0f0,stroke:#c0504d,color:#222
    class S1,S2 ok
    class S3 warn
    class S4 bad
```

24 GB 的卡可以跳着走：INT4 同时解决装下和算快，直接从基线到 SVDQuant 也合理，只要评测过质量。

### 2. FLUX.1-dev 1024² 28 步

| 配置 | 28 步 | 每步 | DiT 段显存 | 和原图的差别 | 来源 |
|---|---:|---:|---:|---|---|
| **H100** bf16 eager | 6.7 s | 240 ms | 22.5 GiB | 基线 | xDiT、PyTorch 博客实测 |
| + 模型级 offload | 21.5 s | — | 同上，另两段不常驻 | 无 | PyTorch 博客实测 |
| + `torch.compile` | 4.3–4.5 s | 154 ms | 22.5 GiB | 舍入 | 两处实测 |
| + FA3 | 约 3.9 s | 约 140 ms | 同上 | 舍入 | 估算（第四章） |
| + FP8 线性层 | 约 2.7–2.9 s | 约 100 ms | 11.4 GiB | 数值变了 | 估算；flux-fast 在 H100 上全部叠加约 2.5 倍 |
| **RTX 4090** bf16，DiT 常驻 | 18.4 s | 657 ms | 22.5 GiB | 基线 | 每步为 SVDQuant 论文实测 |
| + 模型级 offload | 至少 19.7 s | — | 同上，另两段不常驻 | 无 | 加上搬运下限 1.35 s |
| INT8 | 7.9 s | 282 ms | 11.4 GiB | PSNR 27.0 dB | 论文实测 |
| SVDQuant INT4 + Nunchaku | 6.1 s | 218 ms | 6.4 GiB | PSNR 21.0 dB，总体指标基本不变 | 论文实测 |

Table: FLUX.1-dev 1024² 28 步各配置的时间与显存（4090 的 28 步 = 每步 × 28，不含另外两段；PSNR 为 SVDQuant 论文 50 步、MJHQ 的结果）

**结论**：

- **编译是不改公式的手段里收益最大的一项**，约 1.5 倍，一行代码。
- **4090 上量化的收益比 H100 大**：INT8 有 4 倍峰值，INT4 有 8 倍，而 H100 只有 2 倍的 8 bit。
- **24 GB 卡先解决装下**：bf16 靠模型级 offload 能跑，约 20 s 起；量化到 INT4 后三段都能常驻，降到 6 s 左右。

### 3. Wan2.2-A14B 720p 81 帧 40 步

官方在单张 H100 / H800 上实测 1041.5 s、峰值显存 59.8 GB，用的是 FA3，平均每步 26 s。以它为锚点，按第四、七章的加速比推算其他配置：

| 配置 | 每步 | 40 步 | 说明 |
|---|---:|---:|---|
| FA2 | 约 39 s | 约 26 min | attention 部分按 35% 利用率反推 |
| **FA3** | **26 s** | **17.4 min** | 官方实测 |
| + FP8 线性层 | 约 24 s | 约 16 min | 线性部分只占 28% 的 FLOPs |
| + 用 SageAttention 代替 FA3 | 约 20 s | 约 13 min | attention 部分按 FA2 的 2.6 倍算 |

Table: Wan2.2-A14B 720p 单张 H100 各配置的时间（除官方实测外均为估算）

显存另算：两个专家的权重共 53.2 GiB，逐层预取后只占约 1.4 GiB，剩下的主要是激活，两次 CFG 前向先后跑是 7.2 GiB，拼成一个 batch 是 14.4 GiB。

**视频模型先换 attention 后端，再量化线性层，与图像的顺序相反**，因为 72% 的计算在 attention 上。单卡做到头也要十几分钟，要更快就得减少 attention 的计算量，或者上多卡。

### 4. 四个引擎的开关

| 机制 | diffusers v0.44.0 | SGLang v1.0.1 | vLLM-Omni v0.34.0 | xDiT 0.8.0 |
|---|---|---|---|---|
| 模型级 offload | `pipe.enable_model_cpu_offload()` | `--component-residency dit=component-offload`，或 `--text-encoder-cpu-offload` 等 | `--enable-cpu-offload` | `--enable_model_cpu_offload` |
| 逐层预取 | `transformer.enable_group_offload(use_stream=True)` | `--dit-layerwise-offload`、`--dit-offload-prefetch-size` | `--enable-layerwise-offload` | `--enable_group_cpu_offload` |
| attention 后端 | `transformer.set_attention_backend(…)` | `--attention-backend` | `diffusion/attention/selector.py` | `--attention_backend` |
| 编译 | `compile_repeated_blocks()` | `--enable-torch-compile`、`--warmup-resolutions` | 默认区域编译，`--enforce-eager` 关闭 | `--use_torch_compile` |
| CUDA graph | — | `--enable-breakable-cuda-graph` | — | — |
| 8 bit | torchao、ModelOpt 等 | FP8、INT8 checkpoint，或加载时量化 | 加载时 FP8 / INT8：`--diffusion-quantization-config` | `--use_fp8_gemms` |
| 4 bit | Nunchaku Lite（`quantizers/nunchaku/`） | `--enable-svdquant`、NVFP4 checkpoint | SVDQuant、ModelOpt NVFP4 | `--use_fp4_gemms` |
| VAE 分块 | `vae.enable_tiling()` | `--vae-tiling` | `--vae-use-tiling`、`--vae-patch-parallel-size` | Parallel VAE（[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)） |
| 融合 kernel | — | 默认开，`--quality` 分三档 | `layers/fused_qk_norm_rope.py` 等 | — |
| prompt 编码缓存 | — | conditioning cache，默认开 | `PromptEmbedCache` | — |

Table: 单卡优化机制在四个引擎里的开关

## 九、本文小结

| 项 | 规则 | 数字 |
|---|---|---|
| offload | 三段不必同时在卡上；搬运要用固定内存，权重不用搬回 | FLUX 31.5 → 22.5 GiB；下限 1.35 s，默认用法实测多近 15 s |
| 逐层预取 | 每层耗时 = max(算, 搬) | Wan 730 ms 对 29 ms，免费；FLUX 在 4090 慢 45%，在 H100 慢 6 倍 |
| VAE | 峰值是激活，只能切块 | 2048²：8 → 2 GiB；Wan：107 → 约 5.3 GiB |
| attention 后端 | 让取数、矩阵乘、softmax 重叠 | FA3 是 FA2 的 1.5–2 倍；图像端到端省一成，视频省三成 |
| 编译 | 把小算子融成少数几个 kernel | H100：6.7 → 4.3–4.5 s；冷启动 67.4 s，区域编译 9.6 s |
| CUDA graph | 一次提交一批 kernel，一步越短越有用 | FLUX.3 蒸馏版省 22.5%，50 步的 LongCat-Image 只省 2% |
| 判断图变没变 | PSNR 量像不像，FID、ImageReward 量好不好 | 只有舍入差别也会降到 32–35 dB |
| 量化 | 收益来自更快的计算单元 | 4090：657 → 282（INT8）→ 218 ms（INT4）；Hopper 没有 INT4 |
| SVDQuant | 平滑 + 低秩分支吸收离群值 | 22.2 → 6.1 GiB，PSNR 21.0，FID 持平 |

Table: 单卡扩散执行的规则与数字小结

**落地顺序**：

1. 固定 20 个左右的 prompt 和 seed，用 bf16 eager 出一组基线图，记下每步时间（用 `torch.cuda.Event` 夹住 transformer 的前向）和 `torch.cuda.max_memory_allocated()`。
2. 放不下就先开 offload，确认主机内存是固定的。
3. 开区域编译，Hopper 上换 FA3；去掉第一次编译的时间再计时。
4. 时间仍不够再上 8 bit；消费卡可以直接试 SVDQuant。
5. 从第 3 步起，每开一项都和基线图比一次 PSNR、LPIPS，并看文字和手指；动了精度，再加一轮总体指标或人工盲评。

单卡把 MFU 从 0.31 推到 0.5 左右之后，下一个大项是步数：28 步里，有多少步的网络输出和上一步几乎相同，可以不算？这是[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)的问题。

## 十、自测

1. 逐层预取在 Wan2.2-A14B 上几乎免费，在 H100 的 FLUX 上让每步慢 6 倍，在 4090 的 FLUX 上只慢 45%。判据是什么？三种情况各是多少？

   <details markdown="1">
   <summary>答案</summary>
   每层耗时 = max(计算, 搬运)。Wan：算 730 ms，搬 29 ms，搬运藏在计算后面。FLUX 搬一层都是 17 ms：H100 上算一层 2.7 ms，每步变成搬 22.2 GiB 的 0.95 s，是 154 ms 的 6 倍；4090 上算一层 11.5 ms，每步从 0.66 变成 0.95 s。详见[第二章](#二三段的-offload装下)。
   </details>

2. 搬完 FLUX 三段权重的下限是 1.35 s，打开 `enable_model_cpu_offload()` 却实测多了近 15 s。先查哪两件事？

   <details markdown="1">
   <summary>答案</summary>
   （1）主机内存是不是固定的：没有固定的内存要经过中转，带宽低，而且拷贝是同步的；（2）用完有没有把权重又拷回主机：权重只读，主机留一份就不用拷回。详见[第二章](#二三段的-offload装下)。
   </details>

3. 给 1024² 的 FLUX 打开 VAE tiling，峰值显存没有变化，为什么？2048² 呢？

   <details markdown="1">
   <summary>答案</summary>
   一个 tile 就是 128×128 的 latent，对应 1024² 像素；latent 边长超过 128 才切，所以 1024² 仍是整图解码，峰值 2 GiB。2048² 的 latent 是 256，按步距 96 切成 3×3 块，峰值从 8 GiB 降到一个 tile 的 2 GiB。详见[第三章](#三vae解码峰值怎样切小)。
   </details>

4. 一个 FLUX 服务允许用户任选分辨率，开了 `torch.compile` 之后 p99 延迟反而变差。最可能的原因是什么？两种对策？

   <details markdown="1">
   <summary>答案</summary>
   每个新的宽高组合都会触发一次编译，整个 DiT 一起编译要一分钟左右。对策：只开放一组分辨率并在启动时预热；或用 `dynamic=True`，代价是针对形状的优化变弱。改用区域编译能把每次编译缩短到 10 s 左右，但不能消除它。详见[第五章](#五消掉小算子的开销编译融合-kernelcuda-graph)。
   </details>

5. FLUX 的权重从 22.2 GiB 变成 INT8 的 11.1 GiB，变快是因为读的字节少了吗？为什么同样是 INT8，4090 上的收益比 H100 大？

   <details markdown="1">
   <summary>答案</summary>
   不是。FLUX 单个请求的算术强度约 3,100，远高于拐点 295，瓶颈是算力。变快是因为 INT8 单元的峰值更高：4090 上是 661 对 165，4 倍；H100 上是 1979 对 989，2 倍。读的字节少就会变快，只在瓶颈是显存带宽时成立，例如 batch 1 的 LLM decode。详见[第七章](#七量化换更快的计算单元)。
   </details>

6. SVDQuant 的 W4A4 在 4090 上让 FLUX 快 3 倍，在 H100 上为什么没有加速？低秩分支的计算量只有 2%，为什么必须并进别的 kernel？

   <details markdown="1">
   <summary>答案</summary>
   Hopper 没有 INT4 计算单元。低秩分支算得少，但要把整份激活多读一遍、多写一遍，单独跑会多花 4 位分支约 50% 的时间；并进量化激活和 INT4 矩阵乘的 kernel 之后，读写共用，开销降到 5–10%。详见[第七章](#七量化换更快的计算单元)。
   </details>

7. 同样的代码和权重，FLUX.1-dev 从 1 张卡换到 2 张卡，固定 seed 的图 PSNR 只有 32.5 dB。这是 bug 吗？

   <details markdown="1">
   <summary>答案</summary>
   不一定是。换了切分方式，浮点数的累加顺序变了，舍入误差在 28 步里放大，图就走上另一条路，两张图都是正常输出。要判断有没有问题，看一批图的 FID、ImageReward 有没有下降，图里有没有噪点、色块。详见[第六章](#六图变了多少怎样判断)。
   </details>

8. 一项优化让 PSNR 降到 21 dB。每个像素平均偏了多少？能不能因此判定它不能上线？

   <details markdown="1">
   <summary>答案</summary>
   $$255 / 10^{21/20} \approx 22.7$$ 个灰度级，图明显不是同一张。但不能据此说质量变差：SVDQuant INT4 在 FLUX.1-dev 上正是 21.0 dB，FID 19.9 对 20.3，ImageReward 0.935 对 0.953。要看总体指标和人工盲评；如果产品要求同一个 seed 必须复现原图，那它就不能用。详见[第六章](#六图变了多少怎样判断)。
   </details>

[^q0]: 放得下。bf16 三段合计 31.5 GiB，超过 24 GB，但不必同时在卡上：用模型级 offload 轮流上卡，峰值是 DiT 段的 22.5 GiB，剩约 1.5 GiB，分辨率一高会溢出。显存更紧就逐层预取，卡上只留约 1.5 GiB，4090 上每步慢约 45%。量化到 INT4 后 DiT 只有 6.1 GiB，三段都能常驻。详见[第二章](#二三段的-offload装下)。

[^q1]: RTX 4090：bf16 每步 657 ms，28 步 18.4 s，加上模型级 offload 的搬运至少 19.7 s；INT8 每步 282 ms，7.9 s；SVDQuant INT4 每步 218 ms，6.1 s（均为论文实测的每步时间乘 28）。H100：bf16 6.7 s，编译后 4.3–4.5 s（实测），再加 FA3 约 3.9 s，再加 FP8 约 2.7–2.9 s（估算）。FA3 只用于 Hopper。详见[第八章](#八叠加顺序与收益表)。

[^q2]: 只有 offload 不改结果。从换 attention 后端、编译开始，图就会和原来不同：只有舍入差别时，SGLang 实测 FLUX.1-dev 是 34.5 dB，单换卡数也有 32.5 dB。INT8 是 27.0 dB，SVDQuant INT4 是 21.0 dB。但不一样不等于变差：INT4 的 FID 是 19.9，原模型 20.3，ImageReward 0.935 对 0.953。像不像看 PSNR / SSIM / LPIPS，好不好看 FID、ImageReward 和人工盲评。详见[第六章](#六图变了多少怎样判断)、[第七章](#七量化换更快的计算单元)。
