---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（01）：理解类负载——一张图在 LLM serving 里多花了什么"
subtitle: "Understanding Workloads: What an Image Adds to LLM Serving"
tags: [Multimodal, VLM, Inference, vLLM, SGLang, AI, AI-Infra]
catalog: true
date: 2026-08-13
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 SGLang v0.5.19（2026-09-03）、vLLM-Omni v0.28.0（2026-08-31）发布于本文日期之后。

多模态推理有两类负载。**生成类**是图像与视频的扩散模型，本系列从[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)开始的九篇讲它。**理解类**是视觉语言模型——VLM（Vision-Language Model，视觉语言模型），例如 Qwen2.5-VL、Qwen3-VL：一个视觉编码器把图片变成一串向量，接在文本 token 中间送进一个普通的 LLM，回答仍然是一个 token 一个 token 地生成。

理解类负载跑在 vLLM、SGLang 这类 LLM serving 引擎里，KV cache、连续批处理、chunked prefill、PD 分离（prefill 与 decode 分到两组实例上）都照样成立。引擎为图片多做的事——占位符展开、encoder 预算、`EncoderCacheManager`、多模态 prefix cache 的哈希——在[《大模型推理系统揭秘》的《请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html)（下文简称 vLLM 12）里已经按源码讲过；编码器本身的算量与 image token 的字节数在[《现代 LLM 结构》的《多模态：vision encoder 的算量与 image token 的 KV 代价》](/multimodal-vision-encoder-cost-and-image-token-kv.html)里推导过。本篇不重讲这些机制，只回答一个 serving 侧的问题：**同样一个 7B 的 LLM 服务，请求里带上图片、多张图片、一段视频之后，账上多出了哪几项，每一项有多大，引擎用什么办法把它们减下来。**

本篇要回答的核心问题是：

> **Qwen2.5-VL-7B 在一张 H100 上回答一个带一张 1024² 图片的问题：编码这张图要多少 FLOPs、几毫秒，相当于多少个文本 token 的 prefill？[^q0] 换成 8 张图或一段 1 分钟的视频，首 token 前要算多久、KV 涨到多少？[^q1] 编码结果能缓存在哪几层、各省掉哪一段？什么时候值得把编码器单独部署？[^q2]**

## 一、总览

### 1. 本篇主线：从一张图的账到编码器单独部署

本篇按「账 → 放大 → 减账」组织：先列出一张图带进 serving 的对象，算清编码器的算量；再看多图与视频怎样把 prefill 和 KV 放大；然后是两种减账的办法——缓存编码结果、把编码器单独部署；最后把理解类负载放回本系列，与生成类对照。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先算一张图的账，再看放大，最后看两种减账办法
flowchart TB
    subgraph LEDGER["一张图的账（第二、三章）"]
        direction TB
        C2["<b>一张图进来之后多出来的对象（第二章）</b><br/>• processor 输出、encoder 输出、占位 token、KV<br/>• 各在哪个进程、活多久"]
        C3["<b>编码器的算量账（第三章）</b><br/>• 1024² 图：Qwen2.5-VL 7.7 TFLOPs、17 ms<br/>• 相当于 590 个文本 token 的 prefill"]
        C2 -- "对象里只有编码器是新算量" --> C3
    end
    subgraph AMP["放大：prefill 与 KV（第四、五章）"]
        direction TB
        C4["<b>多图与视频让 prefill 膨胀（第四章）</b><br/>• 8 张图 11K token、首 token 前约 520 ms<br/>• 1 分钟视频 15.6K token"]
        C5["<b>图像 token 进 KV cache 的显存账（第五章）</b><br/>• 每张 1024² 图 75 MiB KV，是 encoder 输出的 8 倍<br/>• 活到请求结束"]
    end
    subgraph CUT["两种减账办法（第六、七章）"]
        direction TB
        C6["<b>编码结果缓存（第六章）</b><br/>• 四层，键都是 mm_hash<br/>• 越往下省得越多、命中越难"]
        C7["<b>编码阶段单独部署（第七章）</b><br/>• E / P / D 三池<br/>• 多图并行编码，decode 不再被编码阻塞"]
    end
    C8["<b>与生成类负载对照（第八章）</b><br/>• 编码器像扩散的文本编码段<br/>• 后面九篇的哪些结论对 VLM 成立"]
    C9["<b>实现对照（第九章）</b><br/>vLLM、SGLang、vLLM-Omni 各把这些放在哪"]
    C3 -- "一张图乘以张数、帧数" --> C4
    C2 -- "对象里 KV 活得最久" --> C5
    C4 -- "图越多，越值得不重算" --> C6
    C4 -- "图越多，编码越值得挪走" --> C7
    C5 -- "KV 能复用的条件" --> C6
    C6 -- "减账之后，放回本系列对照" --> C8
    C7 -- "减账之后，放回本系列对照" --> C8
    C8 -- "机制在引擎里的位置" --> C9
    classDef ledger fill:#e3f2fd,stroke:#1565c0;
    classDef amp fill:#fff3e0,stroke:#b45309;
    classDef cut fill:#e8f5e9,stroke:#2e7d32;
    classDef cmp fill:#f5f5f5,stroke:#616161;
    class C2,C3 ledger;
    class C4,C5 amp;
    class C6,C7 cut;
    class C8,C9 cmp;
```

**说明**：

1. [第二章](#二一张图进来之后多出来的对象)列出一张图在 serving 里产生的四样东西，后面每章处理其中一样。
2. [第三章](#三编码器的算量账一张图等于多少-prefill-token)只算编码器：它是理解类负载里唯一在纯文本 LLM 之外新增的算量。
3. [第四章](#四多图与视频让-prefill-膨胀)把一张图乘上张数与帧数，看 prefill 怎样膨胀、首 token 延迟怎样变长。
4. [第五章](#五图像-token-进-kv-cache-的显存账)算 KV：它不是新机制，但图片让每个请求的 KV 大了一个量级。
5. [第六章](#六编码结果缓存四层各省一段)是第一种减账的办法：不重算，把编码结果缓存起来。
6. [第七章](#七编码阶段单独部署e--p--d)是第二种减账的办法：换个地方算，把编码阶段单独部署。
7. [第八章](#八与生成类负载的对照)把理解类放回本系列：它和后面九篇讲的扩散有哪些相同、哪些相反。
8. [第九章](#九实现对照)给出三个引擎里的位置。

### 2. 一次请求的账

全篇用同一组假设：模型 Qwen2.5-VL-7B-Instruct（bf16），一张 H100 SXM（BF16 dense 峰值 989 TFLOPS），MFU（Model FLOPs Utilization，模型算力利用率）取本系列默认的 0.45，请求里另有 200 个文本 token。每一行都由第三、四章的公式算出，不是实测：

| 请求 | 输入 token 数 | 编码器 | LLM prefill | 首 token 前的计算 | 编码器占比 | KV |
|---|---:|---:|---:|---:|---:|---:|
| 纯文本 1000 token | 1,000 | — | 30 ms | 30 ms | 0% | 55 MiB |
| 1 张 1024² 图 | 1,569 | 17 ms | 47 ms | 64 ms | 27% | 86 MiB |
| 8 张 1024² 图 | 11,152 | 138 ms | 383 ms | 522 ms | 27% | 610 MiB |
| 1 分钟视频（2 fps 抽帧，448²） | 15,560 | 182 ms | 565 ms | 747 ms | 24% | 851 MiB |

Table: Qwen2.5-VL-7B 在 H100 上四种请求的账（MFU 0.45，按公式推算）

**结论**：

- **编码器约占首 token 前计算的四分之一**，这个比例对一张图、八张图、一段视频都差不多，因为编码器的 FLOPs 与 image token 数大致成正比。这是按 ViT 与 LLM 的 MFU 相同（0.45）算的；ViT 的 MFU 若只有 0.3 或 0.2，它的时间占比是 36% 或 45%。剩下四分之三是 LLM 对 image token 的 prefill——一张图真正贵的地方在 LLM 里。
- **图片把一个请求的 prefill 和 KV 放大了一个量级**：8 张图的请求，首 token 前的计算是 1000 token 纯文本请求的 17 倍，KV 是 11 倍。
- **三项都是 compute-bound 的大块计算**，夹在 memory-bound 的 decode 中间：这是第六、七章两种办法要对付的东西。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一张图进来之后多出来的对象 | processor 输出、encoder 输出、占位 token、KV<br/>它们在哪个进程、多大、活多久 |
| 三 | 编码器的算量账 | ViT 的 FLOPs 公式<br/>Qwen2.5-VL 与 Qwen3-VL 的对照<br/>window attention 与 full attention<br/>一张图等于多少 prefill token |
| 四 | 多图与视频让 prefill 膨胀 | 张数与帧数怎样乘进 token 数<br/>chunked prefill 下 8 张图分两步算<br/>视频的帧组与剪枝<br/>能调的旋钮 |
| 五 | 图像 token 进 KV cache 的显存账 | 每 token 的 KV 与 encoder 输出<br/>一个 KV 池能放多少个带图请求 |
| 六 | 编码结果缓存 | processor cache、encoder cache、多模态 prefix cache、EC connector<br/>各缓存什么、命中条件、省掉哪一段 |
| 七 | 编码阶段单独部署 | 为什么要分：编码阻塞 decode、多图串行编码<br/>vLLM 的 EC connector 与 SGLang 的 encoder-only<br/>什么时候不值得分 |
| 八 | 与生成类负载的对照 | 理解类与扩散的账对照<br/>后面九篇的结论哪些对 VLM 成立 |
| 九 | 实现对照 | vLLM、SGLang、vLLM-Omni |
| 十 | 本文小结 | |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、一张图进来之后多出来的对象

一个带图请求在 vLLM 里走过三个进程：API server 做输入处理（调用 Hugging Face 的 processor，下文简称 HF processor），EngineCore 里的调度器记账，Worker 在 GPU 上先跑视觉编码器、再跑 LLM。路径本身见 vLLM 12 的[「输入处理流水线」](/request-shapes-multi-lora-and-multimodal.html#1-输入处理流水线hf-processor-的复用与缓存)与[「多模态 token 与占位符如何进入 prompt」](/request-shapes-multi-lora-and-multimodal.html#2-多模态-token-与占位符如何进入-prompt)两节。这里把路径上每一段的大小与耗时标出来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 430}}}%%
%% 图：一张 1024² 图在 Qwen2.5-VL-7B 服务里的路径与每段的账
flowchart TB
    subgraph API["API server 进程（CPU）"]
        direction TB
        IMG["<b>原始图片</b><br/>1024×1024 JPEG，几百 KiB"]
        PROC["<b>HF processor</b><br/>• smart_resize 到 1036×1036（28 的倍数）<br/>• 切成 74×74 = 5476 个 14×14 patch<br/>• pixel_values 5476×1176，fp32 约 25 MiB"]
        PH["<b>占位符展开</b><br/>prompt 里一个 image_pad 换成 1369 个"]
        IMG --> PROC --> PH
    end
    subgraph WK["Worker 进程（GPU）"]
        direction TB
        VIT["<b>视觉编码器（ViT）</b><br/>• 32 层，d = 1280，0.68B 参数<br/>• 7.7 TFLOPs，约 17 ms"]
        MRG["<b>2×2 合并 + MLP</b><br/>5476 个 patch 向量 → 1369 个 3584 维 embedding，9.4 MiB"]
        LLM["<b>LLM prefill</b><br/>• 1369 个 image token 与文本一起过 28 层<br/>• 18.2 TFLOPs，约 41 ms"]
        KV["<b>KV cache</b><br/>1369 × 56 KiB = 75 MiB，活到请求结束"]
        VIT --> MRG --> LLM --> KV
    end
    PH -- "经 EngineCore 调度" --> VIT
```

这条路径上，图片先后变成四样东西。按「谁产生、在哪、多大、活多久」排成一张表：

| 对象 | 谁产生 | 在哪 | 1024² 图的大小 | 活多久 |
|---|---|---|---:|---|
| 1. `pixel_values` 与 `image_grid_thw` | HF processor | API server 的 CPU 内存，经 IPC 送到 Worker | 5476×1176 fp32，约 25 MiB | 送到 Worker、编码完即弃；processor cache 可以留一份 |
| 2. encoder 输出（image embedding） | ViT + 合并 MLP | Worker 的 `encoder_cache` 字典，GPU 显存 | 1369×3584 bf16，9.4 MiB | 到这张图的占位区间 prefill 完，通常一两步 |
| 3. 占位 token | 占位符展开 | 请求的 `prompt_token_ids` | 1369 个 token id | 整个请求 |
| 4. image token 的 KV | LLM prefill | KV cache 的块 | 1369 × 56 KiB = 75 MiB | 整个请求；开 prefix cache 时还可能留给后续请求 |

Table: 一张 1024² 图在 Qwen2.5-VL-7B 服务里产生的四样对象

**说明**：

1. **只有第 2 行是纯文本 LLM 没有的算量。**第 1 行是 CPU 上的预处理，第 3、4 行在 LLM 看来就是 1369 个普通 token。所以第三章只算编码器。
2. **第 2 行小而短命，第 4 行大而长寿。**encoder 输出只活到 prefill 完，KV 要活过整个 decode；两者差 8 倍（第五章）。
3. **四样东西都按图片内容的哈希（`mm_hash`）登记。**这是第六章所有缓存的键：同一张图第二次出现时，四样东西各自都有机会不重算。

## 三、编码器的算量账：一张图等于多少 prefill token

### 1. ViT 一次前向的 FLOPs

视觉编码器是一个 ViT（Vision Transformer）：把图片切成 $$14 \times 14$$ 像素的 patch，每个 patch 是一个 token，过 $$L_v$$ 层 Transformer。它的账和[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)里 DiT 的账同一个形式：

$$
\text{FLOPs}_\text{ViT} = \underbrace{2 P_v \, n_p}_{\text{线性项}} + \underbrace{\sum_{\text{层}} 4\, n_\text{att}\, n_p\, d_v}_{\text{attention 项}} + 2 P_\text{merge}\, n_\text{img}
$$

- $$n_p$$：patch 数，Qwen2.5-VL 对 1024² 图先把边长凑成 28 的倍数（1036），$$n_p = 74^2 = 5476$$；
- $$P_v$$：ViT 各层的线性层参数，$$d_v = 1280$$、32 层、[SwiGLU](# "tip: 带门控的 FFN：两个升维矩阵的输出一个过 SiLU 后与另一个逐元素相乘，再过降维矩阵，所以一层 FFN 有三个矩阵") 的 FFN 宽 3420，一层 $$4 d_v^2 + 3 d_v \cdot 3420 = 19.7$$M，共 630M；
- $$n_\text{att}$$：一个 patch 在这一层看多少个 patch。全注意力层是 $$n_p$$，window attention 层只看自己 $$8 \times 8$$ patch（112 像素）的窗口，是 64；
- $$n_\text{img}$$：合并后的 image token 数，$$2 \times 2$$ 个 patch 合成一个，$$n_\text{img} = n_p / 4 = 1369$$；$$P_\text{merge}$$ 是合并 MLP（$$5120 \to 5120 \to 3584$$，45M）。

用 Python 循环写一遍，和公式一一对应：

```python title="Qwen2.5-VL-7B 编码一张 1024² 图的 FLOPs（按公式手算）"
d, layers, ffn = 1280, 32, 3420
n_p = 74 * 74                                  # 1036² 图，14 px patch
per_layer = 4 * d * d + 3 * d * ffn           # QKV + 输出投影 + SwiGLU 三个矩阵
linear = 2 * per_layer * layers * n_p          # 6.90 T
full = 4 * n_p * n_p * d * 4                   # 第 7、15、23、31 层是全注意力：0.61 T
window = 4 * n_p * 64 * d * 28                 # 其余 28 层每个 patch 只看 64 个（近似）：0.05 T
merge = 2 * (5120 * 5120 + 5120 * 3584) * (n_p // 4)   # 0.12 T
print((linear + full + window + merge) / 1e12)  # ≈ 7.7
```

| 项 | Qwen2.5-VL-7B，1024² | 占比 |
|---|---:|---:|
| 线性项 $$2P_v n_p$$ | 6.90 T | 90% |
| attention：4 个全注意力层 | 0.61 T | 8% |
| attention：28 个 window 层 | 0.05 T | 1% |
| 合并 MLP 与 patch embedding | 0.14 T | 2% |
| 合计 | **7.70 T** | |

Table: Qwen2.5-VL-7B 编码一张 1024² 图的 FLOPs 拆分

按 989 TFLOPS × 0.45 算，**一张 1024² 图编码约 17 ms**。ViT 的隐维度只有 1280、window attention 的序列又短，实际 MFU 往往低于 LLM 的大 GEMM，所以这里的 17 ms 是下限。推导的每一步（patchify、参数量、为什么 Qwen2.5-VL 改用 window attention）在[《多模态：vision encoder 的算量与 image token 的 KV 代价》的「ViT 的参数量与 FLOPs」一节](/multimodal-vision-encoder-cost-and-image-token-kv.html#2-vit-的参数量与-flops)，那里按峰值算力给的是 7.6 ms。

### 2. 换算成 prefill token

LLM 侧（Qwen2.5-7B）一个 token 的 prefill 经过 28 层、每层 $$3584 \times (3584 \times 2 + 512 \times 2) + 3 \times 3584 \times 18944 = 233$$M 个参数，共 6.53B，即每个 token 13.05 GFLOPs（短序列时 attention 项可以忽略）。于是：

$$
\frac{7.70\ \text{T}}{13.05\ \text{G / token}} \approx 590\ \text{token}
$$

**编码一张 1024² 图的算量，等于 prefill 590 个文本 token。**但这张图在 LLM 里还要再占 1369 个 token 的 prefill，所以一张图在首 token 之前的总算量约等于 $$590 + 1369 \approx 1960$$ 个文本 token。编码器只是其中较小的那部分。

### 3. 分辨率与模型：window attention 为什么要紧

换分辨率、换成 Qwen3-VL-8B，账的形状会变。Qwen3-VL 的视觉编码器是 16 像素的 patch、27 层、$$d_v = 1152$$，**每一层都是全注意力**，另外还有 3 个 deepstack 合并 MLP 把中间层的特征也送进 LLM：

| 模型 | 输入 | patch 数 | image token | 编码 FLOPs | 其中 attention | 编码时间 | 相当于 prefill token |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-VL-7B | 448² | 1,024 | 256 | 1.35 T | 2% | 3.0 ms | 103 |
| Qwen2.5-VL-7B | 1024² | 5,476 | 1,369 | 7.70 T | 9% | 17 ms | 590 |
| Qwen2.5-VL-7B | 2048² | 21,316 | 5,329 | 36.9 T | 26% | 83 ms | 2,827 |
| Qwen3-VL-8B | 448² | 784 | 196 | 0.79 T | 10% | 1.8 ms | 57 |
| Qwen3-VL-8B | 1024² | 4,096 | 1,024 | 5.80 T | 36% | 13 ms | 417 |
| Qwen3-VL-8B | 2048² | 16,384 | 4,096 | 48.2 T | 69% | 108 ms | 3,473 |

Table: 两个模型在三种分辨率下的编码账（H100，MFU 0.45，按公式推算）

**说明**：

1. **Qwen3-VL 的 patch 大一圈，同一张图 token 少。**1024² 图在 Qwen3-VL 里是 1024 个 image token，比 Qwen2.5-VL 的 1369 少 25%，LLM 侧的 prefill 与 KV 都跟着少。
2. **全注意力让编码器在高分辨率下变成 attention 负载。**Qwen3-VL 编码 2048² 图时 attention 占 69%，编码时间反而超过 Qwen2.5-VL。这和[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)里视频 DiT 的情况同理：序列长度到了几千以上，$$n_p^2$$ 那一项追上线性项。Qwen2.5-VL 把 32 层里的 28 层改成 window attention，就是为了让编码器的算量随像素线性增长。
3. **一张图的「价格」由分辨率决定，不由图片内容决定。**同样是 2048² 的截图，image token 数约是 1024² 的四倍，编码的算量涨得更多：Qwen2.5-VL 4.8 倍，Qwen3-VL 8.3 倍（全注意力层随 patch 数的平方涨）。所以服务端限制分辨率（第四章）是最直接的降本手段。

## 四、多图与视频让 prefill 膨胀

### 1. 张数与帧数怎样乘进 token 数

多张图的 token 数直接相加。视频是一串帧：Qwen2.5-VL 的 patch embedding 是一个时间维为 2 的三维卷积，**相邻两帧合成一个帧组**，一个帧组的 token 数和一张同分辨率的图一样。所以：

$$
n_\text{video} = \frac{F}{2} \cdot \frac{H}{28} \cdot \frac{W}{28}
$$

1 分钟的视频按每秒 2 帧抽帧是 120 帧、60 个帧组；每帧缩到 448² 时一个帧组 256 个 token，合计 15,360 个。编码器对帧组的处理也是逐个的：全注意力层只在一个帧组内部做（vLLM 里 `cu_seqlens` 按帧组切），所以**视频的编码算量随帧数线性增长**，不会像视频 DiT 那样随帧数平方增长。

### 2. 8 张图的请求在 chunked prefill 下怎样走

把第一章表里 8 张 1024² 图的请求放进 vLLM：`vllm serve` 在 H100 上的 `max_num_batched_tokens` 默认是 8192，11,152 个 token 要分两步 prefill。vLLM 的调度器只为与本步 token 窗口重叠的图安排编码，而且一张图必须整张编码（vLLM 12 的[「encoder 的独立执行与预算」](/request-shapes-multi-lora-and-multimodal.html#3-encoder-的独立执行与预算)）。每步的 encoder 预算是 `max(max_num_batched_tokens, 单个图片或视频的最大 token 数)`，Qwen2.5-VL 默认 114,688，所以跨窗口的第 6 张也放得下：

| 步 | 本步 token 窗口 | 本步编码的图 | 编码 | prefill | 这一步多长 |
|---|---|---|---:|---:|---:|
| 1 | 0 – 8191 | 第 1–6 张（第 6 张跨过窗口末尾，也整张编码） | 104 ms | 271 ms | 374 ms |
| 2 | 8192 – 11151 | 第 7、8 张 | 35 ms | 113 ms | 147 ms |

Table: 8 张 1024² 图的请求在 chunked prefill 下的两步（Qwen2.5-VL-7B，H100，MFU 0.45）

{% include anim.html name="vlm-inference-what-an-image-costs-in-llm-serving-chunked-encoder-steps" title="8 张 1024² 图的请求在 chunked prefill 下两步的调度与执行：挑图、encoder 预算与 cache 槽位、先编码再 prefill 的逐步演示（真实数字）" %}

**说明**：

1. **首 token 前约 520 ms，编码占 139 ms。**编码不能和本步的 prefill 并行：Worker 的 `execute_model` 先跑 `_execute_mm_encoder()`，再跑 LLM 前向。
2. **同一批里正在 decode 的其他请求也要等这 374 ms。**chunked prefill 把大请求切成几步，是为了让每一步不要太长、decode 的请求不要卡太久；图片让每一步又多了一段编码。第七章把编码挪走，主要就是为了这一点。
3. **prefill 里的 attention 占比随 token 数上升。**1 张图时 attention 只占 prefill 的 2%，8 张图 15%，1 分钟视频 19%；序列再长下去，LLM 的 prefill 也会像视频 DiT 那样变成 attention 负载。

### 3. 能调的旋钮

账上的每一项都随 image token 数线性或超线性增长，所以服务端最有效的控制是限制 token 数本身：

| 旋钮 | 在 vLLM 里 | 改的是账上哪一项 |
|---|---|---|
| 每张图的像素上限 | `--mm-processor-kwargs '{"max_pixels": …}'` | 每张图的 token 数：1024² 降到 448² 是 1369 → 256 |
| 每个请求的图片 / 视频数 | `--limit-mm-per-prompt '{"image": 4, "video": 1}'` | 张数；超过上限的请求直接拒绝 |
| 视频抽帧 | 请求或 processor 的帧率、帧数参数 | 帧组数 |
| 视频 token 剪枝 | `--video-pruning-rate`（EVS，Efficient Video Sampling：按帧间相似度丢 token） | 进 LLM 的 token 数；编码器的算量不变 |

Table: 控制 image token 数的旋钮

最后一行要注意：剪枝发生在编码**之后**，省的是 LLM 的 prefill 与 KV，编码器照样要算全部帧。机制见 vLLM 12 的[「视频与音频的处理」](/request-shapes-multi-lora-and-multimodal.html#6-视频与音频的处理)。

## 五、图像 token 进 KV cache 的显存账

### 1. 每个 token 的 KV 与 encoder 输出

image token 进了 LLM 就和文本 token 一样写 KV。Qwen2.5-VL-7B 的 LLM 是 28 层、4 个 KV 头、每头 128 维（GQA，Grouped-Query Attention，分组查询注意力：28 个 query 头共用 4 组 K、V），每个 token 的 KV 是 $$2 \times 28 \times 4 \times 128 \times 2 = 57{,}344$$ 字节，即 56 KiB。encoder 输出每个 token 是一个 3584 维的 bf16 向量，7 KiB：

| 模型 | 每 token KV | 每 token encoder 输出 | KV / encoder 输出 | 一张 1024² 图的 KV | 一张 1024² 图的 encoder 输出 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-7B | 56 KiB | 7 KiB | 8× | 75 MiB | 9.4 MiB |
| Qwen3-VL-8B | 144 KiB | 32 KiB | 4.5× | 144 MiB | 32 MiB |

Table: 一张 1024² 图的 KV 与 encoder 输出

**说明**：

1. **KV 是 encoder 输出的几倍，而且活得久得多。**比值等于 $$2 L \cdot n_{kv} d_\text{head} / d_\text{model}$$：K、V 两份，乘层数，乘 KV 头的总维度与模型维度之比。Qwen2.5-VL 是 8，vLLM 12 里 Llama-3-70B 规格的例子是 20（[「一张图的显存：encoder 输出与 KV」](/request-shapes-multi-lora-and-multimodal.html#5-一张图的显存encoder-输出与-kv)）。
2. **Qwen3-VL 的 encoder 输出是 4 份。**它的 deepstack 把视觉编码器第 8、16、24 层的特征也送进 LLM 的前几层，所以每个 image token 的 encoder 输出是 $$4096 \times (1 + 3)$$ 维。这会影响第七章：编码器单独部署时，每个 image token 要传的字节是 Qwen2.5-VL 的 4.6 倍。

### 2. 一个 KV 池能放多少个带图请求

一张 H100 80 GB 跑 Qwen2.5-VL-7B，`gpu_memory_utilization` 0.9，减去约 15.4 GiB 权重和 profile 出来的激活（含编码器的峰值），KV 池按 48 GiB 估，可以放约 90 万个 token。假设每个请求生成 500 个 token：

| 请求 | 每请求 token 数（输入 + 输出） | 每请求 KV | 48 GiB 能同时放 |
|---|---:|---:|---:|
| 纯文本 1000 token | 1,500 | 82 MiB | 约 600 个 |
| 1 张 1024² 图 | 2,069 | 113 MiB | 约 430 个 |
| 8 张 1024² 图 | 11,652 | 637 MiB | 约 77 个 |
| 1 分钟视频 | 16,060 | 878 MiB | 约 56 个 |

Table: 48 GiB 的 KV 池在四种请求下能同时放下的请求数（Qwen2.5-VL-7B）

多图与视频请求让并发数掉了一个量级。LLM serving 的吞吐靠 decode 时 batch 大来摊薄读权重的开销（[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的「与 LLM 推理的对照」一章），并发掉下来，吞吐也跟着掉。这是理解类负载与纯文本最大的差别，也是两个缓存要保护的东西：**一张图的 KV 如果能被后续请求复用，省掉的不只是 41 ms 的 prefill，还有 75 MiB 的重复 KV。**

## 六、编码结果缓存：四层，各省一段

同一张图在服务里反复出现很常见：多轮对话每一轮都带着第一轮的图，同一份文档的截图被很多人问，Agent 反复截同一个页面。vLLM 为它准备了四层缓存，键都是图片内容的哈希；第四层 EC connector（EC 是 encoder cache 的缩写）把 encoder 输出放到实例之外：

| 层 | 缓存什么 | 在哪 | 容量 | 命中条件 | 命中后省掉什么 |
|---|---|---|---|---|---|
| processor cache | `pixel_values` 等处理后的张量 | API server 与 EngineCore 各一份镜像的 LRU（或共享内存） | `mm_processor_cache_gb`，默认 4 GiB | 同一张图（按原始像素哈希） | HF processor 的 CPU 时间与 25 MiB 的 IPC |
| encoder cache | encoder 输出 | Worker 显存的 `encoder_cache` 字典；`EncoderCacheManager` 记账 | 单位是 embedding 数，等于 `max(max_num_batched_tokens, 单个图片或视频的最大 token 数)`，Qwen2.5-VL 默认 114,688（一段 14 帧视频的上限；只收图片时是单图上限 16,384），约 83 张 1024² 图 | 同一张图，且还没被驱逐 | 17 ms 的编码 |
| 多模态 prefix cache | image token 的 KV 块 | KV cache 的块，块哈希里多了 `(mm_hash, 块内偏移)` | KV 池本身 | 图之前的 token 完全相同，图相同，图在块内的位置相同 | 编码 + 41 ms 的 prefill + 75 MiB 重复的 KV |
| EC connector | encoder 输出 | 共享存储（`ECExampleConnector`）或 CPU 共享内存（`ECCPUConnector`） | `ec_cpu_bytes` 等配置 | 同一张图，任何一个接到同一存储的实例算过 | 17 ms 的编码；跨实例 |

Table: vLLM 里一张图的四层缓存

![一张图在 vLLM 里的四层缓存：键都是 mm_hash，各存在哪个进程、存什么](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-cache-layers.svg)

**说明**：

1. **四层的键是同一个 `mm_hash`，值越往下越贵。**processor cache 存像素张量，encoder cache 和 EC connector 存 encoder 输出，prefix cache 存 KV。命中越靠下的层，省掉的计算越多。图里假设这张图从 prompt 的第 12 个 token 开始，KV 块哈希的 extra key 是图的哈希加「图的起点相对块起点的偏移」，所以块 0 是 12、块 1 是 −4。
2. **encoder cache 很小、活得很短。**它的容量按 embedding 个数算，默认约 83 张 1024² 图（784 MiB）；一张图的占位区间 prefill 完，它就进入可驱逐队列（vLLM 12 的[「`EncoderCacheManager`」一节](/request-shapes-multi-lora-and-multimodal.html#4-encodercachemanagerencoder-输出的分配与释放)）。跨请求的命中要靠两个请求离得足够近。
3. **prefix cache 的命中条件最严。**同一张图，前面的系统提示词或对话历史变了一个 token，后面的块哈希就全不一样；图换了位置也不命中（vLLM 12 的[「prefix cache 隔离」一章](/request-shapes-multi-lora-and-multimodal.html#四prefix-cache-隔离块哈希要多加什么键)）。多轮对话是它最理想的场景：历史原样渲染，图一直在同一个位置。
4. **EC connector 把 encoder cache 从「一个实例、几步」扩到「多个实例、按存储容量」。**`ECCPUConnector` 用 CPU 内存里的 mmap 区域，一个 `ec_both` 角色的实例会把自己算过的 encoder 输出卸到这里、下次直接读回，不必等第七章的三池部署也能用。

SGLang 的做法相同而层数少：`MultiModalStaticCache` 是一个服务级的 embedding LRU（容量由环境变量 `SGLANG_VLM_CACHE_SIZE_MB` 定，默认 100 MiB），按一个请求里全部图片的组合哈希查找；prefix cache 用 RadixAttention 的前缀树：每张图的占位 token 被换成由图片哈希算出的 pad 值，前缀树因此能区分不同的图。

## 七、编码阶段单独部署：E / P / D

### 1. 为什么要分

第四章的 8 张图请求有两处浪费：

1. **8 张图在一张卡上串行编码**，共 139 ms，而它们之间没有任何依赖；
2. **编码夹在 prefill 和 decode 之间**，同一批里 decode 的请求每一步都要多等这段编码。

把编码器放到单独的实例上——编码（Encode）、prefill、decode 三池，简称 E / P / D，或者只分出编码、prefill 与 decode 仍在一起的 E + PD——两处都能改。下图按第四章的数字画出 8 张图请求在两种部署下的时间线：

![8 张 1024² 图的请求在同卡部署与 E + PD 部署下的时间线](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-epd-timeline.svg)

**说明**：

1. **同卡部署**：两步共 521 ms，其中 139 ms 是编码；同批 decode 请求的两次 token 间隔是 374 ms 和 147 ms。
2. **E + PD 部署**（4 个编码实例，每个编码 2 张图）：编码并行，35 ms 完成；encoder 输出共 75 MiB，按 10 GB/s 传约 8 ms；PD 实例只做 prefill，两步 271 ms 和 113 ms。首 token 提前约 95 ms，同批 decode 的 token 间隔也各少了编码那一段。
3. **代价**：多了一跳网络或存储、一个代理、一组只跑编码器的卡。编码器只有 0.68B 参数，一张卡放得下很多份，适合用比 LLM 更小、更便宜的卡。

### 2. vLLM 怎样把一张图送到编码实例

vLLM 的编码分离由两部分组成：一个把请求拆开的代理，和在实例之间搬 encoder 输出的 EC connector（`vllm/distributed/ec_transfer/`）。一次 E + PD 请求的顺序：

```mermaid
%%{init: {"sequence": {"mirrorActors": false}}}%%
%% 图：vLLM 的 E + PD 部署里，一个带 2 张图的请求的消息顺序
sequenceDiagram
    participant C as 客户端
    participant X as 代理
    participant E1 as 编码实例 E1
    participant E2 as 编码实例 E2
    participant S as EC 存储
    participant PD as PD 实例
    C->>X: 请求，带 2 张图
    X->>E1: 只含图 1，max_tokens = 1
    X->>E2: 只含图 2，max_tokens = 1
    E1->>S: save_caches（图 1）
    E2->>S: save_caches（图 2）
    E1-->>X: 完成
    E2-->>X: 完成
    X->>PD: 原始请求
    PD->>S: has_cache_item 为真，读回
    PD-->>C: 流式输出 token
```

**说明**：

1. **代理按图拆请求。**代理是示例脚本 `disagg_epd_proxy.py`，编码实例的 `ec_role` 是 `ec_producer`，PD 实例是 `ec_consumer`，EC 存储按 `mm_hash` 分目录。代理把请求里的每个多模态项单独发给一个编码实例（轮询），`max_tokens` 设成 1，等全部完成后再把原始请求发给 P 或 PD 实例。图越多，并行度越高。
2. **编码实例是一个只跑编码器的 vLLM。**`--mm-encoder-only` 让它不初始化语言模型；示例脚本还要求 `--enforce-eager` 与关掉 prefix cache。
3. **PD 实例在调度时先问 connector。**调度器的 `_try_schedule_encoder_inputs()` 发现远端已有这张图的 encoder 输出，就不安排本地编码，改由 Worker 在执行前把它读进 `encoder_cache`。之后的流程与第四章完全相同。
4. **v0.27.1 自带两个 connector**：`ECExampleConnector` 把 encoder 输出存成 safetensors 文件，是参考实现；`ECCPUConnector` 用 CPU 共享内存。再接上[《PD 分离》](/prefill-decode-disaggregation.html)的 KV connector，就是完整的 E / P / D。

SGLang v0.5.19 用另一组开关做同一件事：`--encoder-only` 启动只跑编码器的服务，`--language-only` 启动只加载 LLM 的服务，`--encoder-urls` 指向编码服务，`--encoder-transfer-backend` 选择传输方式（`zmq_to_scheduler`、`zmq_to_tokenizer` 或 `mooncake`）。它还有一个 vLLM 没有的开关 `--enable-adaptive-dispatch-to-encoder`：**多图请求发给编码服务，单图请求留在本地编码**。

### 3. 什么时候值得分

SGLang 那个开关的判断标准，也就是编码分离的判断标准：省下的时间要大于多出来的一跳。

| 情形 | 编码耗时 | 分离后省下 | 多出来的 | 值不值 |
|---|---:|---|---|---|
| 1 张 448² 缩略图 | 3 ms | 3 ms | 一次 HTTP 往返 + 传 1.8 MiB | 不值 |
| 1 张 1024² 图 | 17 ms | 17 ms，以及同批 decode 的等待 | 一次往返 + 传 9.4 MiB | 看 decode 的 token 间隔 SLO |
| 8 张 1024² 图 | 139 ms | 约 100 ms 的首 token，以及同批 decode 的等待 | 一次往返 + 传 75 MiB | 值 |
| 1 分钟视频 | 182 ms | 可以按帧组切给多个编码实例 | 传 105 MiB | 值 |
| 纯文本请求占绝大多数 | 0 | 编码卡上不放 LLM，LLM 卡上不为编码器留激活显存 | 一组编码卡 | 值，按流量独立扩缩 |

Table: 编码分离的收益与代价

和[《PD 分离》](/prefill-decode-disaggregation.html)比，编码分离要传的东西小得多：一张 1024² 图的 encoder 输出 9.4 MiB，它的 KV 是 75 MiB。**E 与 P 之间传的是 encoder 输出，P 与 D 之间传的是 KV，前者小 8 倍**（Qwen3-VL 因为 deepstack 只小 4.5 倍）。

## 八、与生成类负载的对照

本系列后面九篇讲扩散。把理解类负载放在同一张表上：

| | 理解类（Qwen2.5-VL-7B，1 张 1024² 图） | 生成类（FLUX.1-dev，1024²，28 步） |
|---|---|---|
| 结构 | 视觉编码器 → LLM | 文本编码器 → DiT × 步数 → VAE |
| 编码段 | ViT 一次前向，7.7 TFLOPs，17 ms | T5 + CLIP 一次前向，4.9 TFLOPs，22 ms |
| 主体 | LLM：prefill 一次（compute-bound）+ 几百步 decode（memory-bound） | DiT：28 步，每步一次完整前向（compute-bound） |
| 跨步状态 | KV cache，随输出变长 | 没有 |
| 请求时长 | 不可预测（不知道输出多长） | 收到请求就确定 |
| batch 对吞吐 | decode 阶段近似线性提升 | 几乎无提升 |
| 框架 | vLLM、SGLang 的 LLM 主路径 | SGLang Diffusion、vLLM-Omni、xDiT |
| 分离 | E / P / D：编码、prefill、decode 三池 | 三段分离：文本编码、DiT、VAE |

Table: 理解类与生成类负载的对照

**说明**：

1. **两类负载都以一个「只跑一次的编码器」开头**，而且两边的编码器在算量上都是小头：ViT 占首 token 前计算的四分之一，扩散的文本编码器占一次生成的不到 1%。所以两边把编码器单独部署，理由都不是它算得多，而是它的形态与主体不同——E / P / D 与[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)的三段分离是同一个想法。
2. **主体的形态相反。**理解类的主体是 LLM，前面那张 vLLM 系列的机制表全部成立；生成类的主体是 DiT，从[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)开始的九篇讲的就是这套机制为什么大半用不上。
3. **视频在两边都是最重的负载，重的原因不同。**理解类视频的编码按帧组线性增长，重在 LLM 的 prefill 与 KV（第四、五章）；生成类视频重在 DiT 每一步的 attention，随帧数平方增长（[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)）。
4. **两类负载在同一个模型里汇合的地方**：Qwen-Omni 一类全模态模型把理解（thinker）与语音生成（talker）串成一条流水线，这正是 vLLM-Omni 的 stage 设计要解决的问题（[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)）。

## 九、实现对照

| 机制 | vLLM v0.27.1 | SGLang v0.5.19 | vLLM-Omni v0.28.0 |
|---|---|---|---|
| 编码器执行与预算 | `GPUModelRunner._execute_mm_encoder()`；`MultiModalBudget`、`compute_mm_encoder_budget()` | 模型前向开头由 `general_mm_embed_routine()` 调 `get_image_feature()`；`--mm-enable-dp-encoder` 让每张卡持有完整编码器、按图分卡 | AR stage 的 `OmniARScheduler` 继承 vLLM 的调度器，编码器路径沿用 vLLM |
| 编码器的多卡切法 | `--mm-encoder-tp-mode weights` 或 `data` | `--mm-enable-dp-encoder` | 同 vLLM |
| processor cache | `vllm/multimodal/cache.py`，`mm_processor_cache_gb` | 预处理在 tokenizer manager 进程 | 同 vLLM |
| encoder cache | `EncoderCacheManager`（`vllm/v1/core/encoder_cache_manager.py`） | `MultiModalStaticCache`（`srt/mem_cache/multimodal_cache.py`） | 同 vLLM |
| 多模态 prefix cache | `_gen_mm_extra_hash_keys()` | RadixAttention 前缀树；占位 token 换成由图片哈希算出的 pad 值（`pad_input_ids()`） | 同 vLLM |
| 编码分离 | `ECTransferConfig`、`vllm/distributed/ec_transfer/`（`ECExampleConnector`、`ECCPUConnector`）、`--mm-encoder-only`、示例代理 `disagg_epd_proxy.py` | `--encoder-only`、`--language-only`、`--encoder-urls`、`--encoder-transfer-backend`、`--enable-adaptive-dispatch-to-encoder`（`srt/disaggregation/encoder/`） | AR 调度器处理 `ec_connector` 的输出，复用 vLLM 的 connector |
| 视频 token 剪枝 | `--video-pruning-rate`（EVS） | — | 同 vLLM |

Table: 理解类多模态推理的机制在三个引擎里的位置

## 十、本文小结

| 项 | 规则 | 数字（Qwen2.5-VL-7B，H100，MFU 0.45） |
|---|---|---|
| 一张图的对象 | processor 输出（CPU）→ encoder 输出（GPU，几步）→ 占位 token → KV（整个请求） | 25 MiB → 9.4 MiB → 1369 个 → 75 MiB |
| 编码器算量 | $$2P_v n_p$$ + 各层 attention + 合并 MLP | 1024² 图 7.7 T、17 ms，相当于 590 个 prefill token |
| 编码器占比 | 约占首 token 前计算的四分之一 | 1 图 27%、8 图 27%、视频 24%（ViT 与 LLM 的 MFU 相同时） |
| 分辨率 | token 数随像素线性；全注意力编码器的 attention 随像素平方 | Qwen3-VL 2048² 编码 attention 占 69% |
| 视频 | $$n = \frac{F}{2}\cdot\frac{H}{28}\cdot\frac{W}{28}$$；编码按帧组线性 | 1 分钟 2 fps 448²：15,360 token |
| 多图 | chunked prefill 下每步只编码与窗口重叠的图，整张编码 | 8 图分两步：374 ms + 147 ms |
| KV | $$2 L n_{kv} d_\text{head} \times 2$$ 字节 / token，是 encoder 输出的 8 倍 | 每图 75 MiB；8 图请求让并发从约 600 掉到约 77 |
| 缓存 | processor cache → encoder cache → prefix cache → EC connector，键都是 `mm_hash` | prefix cache 命中省 58 ms 与 75 MiB |
| 编码分离 | 多图并行编码、decode 不再等编码；传 encoder 输出 | 8 图首 token 约 521 → 427 ms；传 75 MiB 而不是 610 MiB |

Table: 理解类多模态推理的规则与数字小结

- 理解类负载就是一个 LLM serving 负载，多了一个 compute-bound 的编码段。编码器本身不贵，贵的是它产出的 image token 在 LLM 里的 prefill 与 KV。
- 多图与视频把单个请求的 prefill 与 KV 放大一个量级，并发跟着掉一个量级；最有效的控制是限制每张图的像素和每个请求的图片数。
- 缓存与分离是两种减账办法：缓存让同一张图不重算，分离让编码换个地方、并行地算。分离的判据是省下的编码时间大于多出来的一跳。
- 与后面九篇的扩散对照：两边都以一个只跑一次的编码器开头，两边的分离都按「形态不同」切；主体一个是 memory-bound 的 decode，一个是 compute-bound 的去噪。

## 十一、自测

1. Qwen2.5-VL-7B 编码一张 1024² 的图约 7.7 TFLOPs，LLM 侧每个 token 的 prefill 是 13.05 GFLOPs。这张图在首 token 之前的总算量相当于多少个文本 token 的 prefill？

   <details markdown="1">
   <summary>答案</summary>
   编码器 $$7.7\text{T} / 13.05\text{G} \approx 590$$ 个；这张图在 LLM 里还占 1369 个 image token 的 prefill，合计约 1960 个文本 token。编码器只占约 30%（不计文本 token 时）。详见[第三章](#三编码器的算量账一张图等于多少-prefill-token)。
   </details>

2. 同一张 2048² 的图，为什么 Qwen3-VL-8B 的编码时间（约 108 ms）比 Qwen2.5-VL-7B（约 83 ms）长，尽管它的 patch 更大、视觉编码器参数更少？

   <details markdown="1">
   <summary>答案</summary>
   Qwen3-VL 的 27 层都是全注意力，attention 项随 patch 数平方增长：16,384 个 patch 时 attention 是 33.4 T，占编码的 69%。Qwen2.5-VL 32 层里只有 4 层全注意力，其余 28 层是 64 个 patch 的 window attention，attention 项只占 26%。详见[第三章第 3 节](#3-分辨率与模型window-attention-为什么要紧)。
   </details>

3. 一段 1 分钟的视频，按每秒 2 帧抽帧、每帧缩到 448²，在 Qwen2.5-VL 里是多少个 token？把抽帧率加倍，编码器的算量变成几倍，LLM prefill 的 attention 项变成几倍？

   <details markdown="1">
   <summary>答案</summary>
   120 帧 → 60 个帧组 × 256 = 15,360 个 token。抽帧率加倍：帧组数加倍，编码器的全注意力只在帧组内部，算量约 2 倍；LLM 的 token 数约 2 倍，prefill 的 attention 项随 $$N^2$$ 约 4 倍。详见[第四章](#四多图与视频让-prefill-膨胀)。
   </details>

4. 开了 `--video-pruning-rate 0.5` 之后，视频请求的编码时间、prefill 时间和 KV 各变成多少？

   <details markdown="1">
   <summary>答案</summary>
   编码时间不变：剪枝在编码之后，按帧间相似度丢掉一半 encoder 输出。进 LLM 的 token 约减半，prefill 的线性项约减半、attention 项约降到四分之一，KV 约减半。详见[第四章第 3 节](#3-能调的旋钮)。
   </details>

5. 多轮对话里用户在第一轮发了一张 1024² 的图，之后九轮都在问这张图。哪一层缓存能让后续九轮既不编码、也不重新 prefill 这张图？它的命中条件是什么，什么情况下会失效？

   <details markdown="1">
   <summary>答案</summary>
   多模态 prefix cache：image token 的 KV 块哈希里带 `(mm_hash, 块内偏移)`，前缀相同、图相同、位置相同就命中，省掉编码、prefill 与 75 MiB 的重复 KV。失效的情形：对话模板在重新渲染历史时改了图之前的任何一个 token（例如去掉推理内容的模板）；系统提示词变了；KV 块被驱逐。详见[第六章](#六编码结果缓存四层各省一段)。
   </details>

6. E + PD 部署里，编码实例向 PD 实例传一张 1024² 图的数据，Qwen2.5-VL-7B 和 Qwen3-VL-8B 各传多少？如果改成在 PD 之间传这张图的 KV，各是多少？

   <details markdown="1">
   <summary>答案</summary>
   encoder 输出：Qwen2.5-VL 1369 × 7 KiB = 9.4 MiB；Qwen3-VL 因为 deepstack 是 1024 × 32 KiB = 32 MiB。KV：Qwen2.5-VL 1369 × 56 KiB = 75 MiB；Qwen3-VL 1024 × 144 KiB = 144 MiB。E 与 P 之间传的比 P 与 D 之间小 8 倍和 4.5 倍。详见[第五章](#五图像-token-进-kv-cache-的显存账)、[第七章](#七编码阶段单独部署e--p--d)。
   </details>

[^q0]: 约 7.7 TFLOPs：ViT 32 层、$$d_v = 1280$$，对 1036² 图的 5476 个 patch，线性项 6.90 T，4 个全注意力层 0.61 T，28 个 window 层 0.05 T，合并 MLP 与 patch embedding 0.14 T。H100、MFU 0.45 下约 17 ms（按峰值算是 7.6 ms，ViT 的实际 MFU 往往更低，17 ms 是下限）。LLM 侧每个 token 的 prefill 是 13.05 GFLOPs，所以编码一张图相当于 590 个文本 token 的 prefill；这张图在 LLM 里还要占 1369 个 token 的 prefill，合计约 1960 个。详见[第三章](#三编码器的算量账一张图等于多少-prefill-token)。
[^q1]: 8 张 1024² 图（另有 200 个文本 token）是 11,152 个 token：编码 138 ms，prefill 383 ms，首 token 前约 522 ms，KV 610 MiB；在 `max_num_batched_tokens` 8192 下分两步，374 ms 与 147 ms。1 分钟视频按 2 fps、448² 是 60 个帧组、15,360 个 image token：编码 182 ms，prefill 565 ms，首 token 前约 747 ms，KV 851 MiB。对比 1000 token 的纯文本请求：30 ms、55 MiB。编码器在三种请求里都约占首 token 前计算的四分之一；48 GiB 的 KV 池能同时放的请求数从约 600 掉到 77 和 56。详见[第四章](#四多图与视频让-prefill-膨胀)、[第五章](#五图像-token-进-kv-cache-的显存账)。
[^q2]: 四层，键都是 `mm_hash`：processor cache（CPU，默认 4 GiB）省预处理与 IPC；encoder cache（Worker 显存，默认 114,688 个 embedding）省 17 ms 的编码，但只活到 prefill 完；多模态 prefix cache 省编码、prefill 与重复的 KV，要求图之前的前缀完全相同、图的位置相同；EC connector 把 encoder 输出存到共享存储或 CPU 共享内存，跨实例省编码。编码器单独部署（E + PD 或 E / P / D）在多图、视频、纯文本请求占多数时值得：8 张图在 4 个编码实例上并行编码，首 token 约从 521 ms 降到 427 ms，同批 decode 不再等编码；单张小图只省 3 ms，不抵一次网络往返。详见[第六章](#六编码结果缓存四层各省一段)、[第七章](#七编码阶段单独部署e--p--d)。
