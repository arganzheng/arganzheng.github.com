---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（01）：理解类负载——一张图在 LLM serving 里多花了什么"
subtitle: "Understanding Workloads: What an Image Adds to LLM Serving"
tags: [Multimodal, VLM, Inference, vLLM, SGLang, AI, AI-Infra]
catalog: true
date: 2026-07-27
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）、SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

多模态推理有两类负载。**理解类**是看图回答：视觉语言模型（vision-language model，VLM）先用一个视觉编码器把图片变成一串向量，接在文本 token 中间，送进一个普通的 LLM，回答仍然一个 token 一个 token 地生成。**生成类**是画图、做视频，用的是扩散模型，从下一篇[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)开始讲。

理解类跑在 vLLM、SGLang 这些 LLM 引擎里，KV cache、连续批处理、PD 分离都照样有效。引擎怎样接收一张图，在[《请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html)里按源码讲过；编码器的公式在[《多模态：vision encoder 的算量与 image token 的 KV 代价》](/multimodal-vision-encoder-cost-and-image-token-kv.html)里推导过。这一篇只算账：**同一个 LLM 服务，请求里带上图片和视频，时间和显存各多出多少，怎样减下来。**

> **Qwen3-VL-8B 在一张 H100 上看一张 1024² 的图：编码要几毫秒，相当于多少个文本 token？[^q0] 换成 12 张图，或者 1 分钟的视频，第一个 token 要等多久，KV 占多少？[^q1] 编码结果能缓存在哪几层，什么时候值得把编码器单独部署？[^q2]**

## 一、总览

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 470}}}%%
%% 图：本篇主线：先算一张图的账，再看多图和视频怎样放大，然后是两种减账的办法，最后换一种模型结构再检查一遍
flowchart TB
    subgraph LEDGER["一张图多花多少"]
        direction TB
        C2["<b>一张图变成四样东西（第二章）</b><br/>• 像素张量、编码器输出、占位 token、KV<br/>• 只有编码是新增的计算"]
        C3["<b>编码器与 prefill 各算多少（第三章）</b><br/>• 1024² 图：编码 13 ms，相当于 417 个文本 token<br/>• 它自己还要占 1024 个 token 的 prefill"]
        C2 -- "新增的那一项有多大" --> C3
    end
    subgraph AMP["图一多，账就放大"]
        direction TB
        C4["<b>多图与视频（第四章）</b><br/>• 12 张图：12,488 个 token，首 token 前 649 ms<br/>• 1 分钟视频：11,960 个 token"]
        C5["<b>KV 的显存（第五章）</b><br/>• 一张图 144 MiB，活到请求结束<br/>• 能同时服务的请求少一个量级"]
    end
    subgraph CUT["怎样减"]
        direction TB
        C6["<b>缓存（第六章）</b><br/>• 四层，都按图片内容的哈希查找<br/>• 越靠后省得越多，也越难命中"]
        C7["<b>编码器单独部署（第七章）</b><br/>• 几张图并行编码<br/>• decode 不再等编码"]
    end
    C8["<b>混合注意力模型上还成不成立（第八章）</b><br/>• Qwen3.5：编码器不变，KV 只剩两成多<br/>• 前缀缓存更难命中"]
    C9["<b>引擎支持，与生成类的对照（第九、十章）</b>"]
    C3 -- "乘以张数、帧数" --> C4
    C3 -- "token 进了 LLM 就要存 KV" --> C5
    C4 -- "同一张图反复出现" --> C6
    C5 -- "KV 能不能共用" --> C6
    C4 -- "一个请求里图很多" --> C7
    C6 --> C8
    C7 --> C8
    C8 --> C9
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

- **一张图变成四样东西**：每样在哪个进程、多大、活多久（[第二章](#二一张图变成四样东西)）。
- **编码器与 prefill**：两个公式，算出一张图等于多少文本 token；核心问题第一问的答案在这里（[第三章](#三编码器与-prefill-各算多少)）。
- **多图与视频**：token 数直接相加，时间比 token 涨得更快；第二问的前一半在这里（[第四章](#四多图与视频)）。
- **KV 的显存**：图越多，并发越低；第二问的后一半在这里（[第五章](#五kv-的显存)）。
- **缓存**：四层各省哪一段（[第六章](#六编码结果的四层缓存)）。
- **编码器单独部署**：什么时候值得；第三问的答案在第六、七两章（[第七章](#七编码器单独部署)）。
- **混合注意力模型**：2026 年的 Qwen 换了 LLM 的结构，哪些结论要改（[第八章](#八混合注意力模型上还成不成立)）。

### 1. 四种请求的总账

全篇用同一组假设：Qwen3-VL-8B，bf16，一张 H100（bf16 峰值 989 TFLOPS），算力用上 45%（MFU 0.45），每个带图的请求另有 200 个文本 token。时间由第三章的公式算出，**不是实测**：

| 请求 | 输入 token | 编码 | prefill | 首 token 前 | KV |
|---|---:|---:|---:|---:|---:|
| 纯文本 | 1,000 | — | 32 ms | 32 ms | 141 MiB |
| 1 张 1024² 图 | 1,224 | 13 ms | 39 ms | 52 ms | 172 MiB |
| 12 张 1024² 图 | 12,488 | 156 ms | 493 ms | 649 ms | 1,756 MiB |
| 1 分钟视频，每秒 2 帧，448² | 11,960 | 106 ms | 468 ms | 574 ms | 1,682 MiB |

Table: Qwen3-VL-8B 在 H100 上四种请求的账（按公式推算）

**结论**：

- **贵的不是编码，是编码以后的 token。**编码约占首 token 前计算量的四分之一，其余是 LLM 处理图片 token。
- **12 张图的请求比普通文本请求重一个量级**：首 token 前的时间是 20 倍，KV 是 12 倍。
- 编码器的 kernel 小，实际的 MFU 往往低于 LLM。如果只有 0.3 或 0.2，12 张图的编码时间占比就从 24% 变成 32% 或 42%。上线前要实测这一项。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一张图变成四样东西 | 路径<br/>大小、位置、寿命 |
| 三 | 编码器与 prefill 各算多少 | 全注意力与窗口<br/>两个公式<br/>分辨率与模型 |
| 四 | 多图与视频 | 12 张图分两步<br/>视频的帧组<br/>怎样限制 token |
| 五 | KV 的显存 | 每个 token 多少<br/>能放多少个请求 |
| 六 | 编码结果的四层缓存 | 存什么、在哪、怎样命中 |
| 七 | 编码器单独部署 | 时间线<br/>vLLM 与 SGLang 的做法<br/>什么时候值得 |
| 八 | 混合注意力模型上还成不成立 | Qwen3.5 的编码、KV、缓存 |
| 九 | 三个引擎的支持 | 参数与源码位置 |
| 十 | 和生成类放在一起看 | 相同与相反 |
| 十一 | 本文小结 | 规则、数字、落地顺序 |
| 十二 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、一张图变成四样东西

在 vLLM 里，一个带图的请求走过三个进程：API server 处理图片，EngineCore 调度，Worker 在 GPU 上先跑编码器，再跑 LLM。每一步的细节见[《请求形态的扩展》的「输入处理流水线」](/request-shapes-multi-lora-and-multimodal.html#1-输入处理流水线hf-processor-的复用与缓存)，这里标出每一段的大小：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 430}}}%%
%% 图：一张 1024² 图在 Qwen3-VL-8B 服务里的路径与每段的账
flowchart TB
    subgraph API["API server 进程（CPU）"]
        direction TB
        IMG["<b>原始图片</b><br/>1024×1024 JPEG，几百 KiB"]
        PROC["<b>HF processor</b><br/>• 边长凑成 32 的倍数，这里不变<br/>• 切成 64×64 = 4096 个 patch，每个 16×16 像素<br/>• pixel_values：4096×1536，fp32，24 MiB"]
        PH["<b>展开占位符</b><br/>prompt 里的一个 image_pad 换成 1024 个"]
        IMG --> PROC --> PH
    end
    subgraph WK["Worker 进程（GPU）"]
        direction TB
        VIT["<b>视觉编码器（ViT）</b><br/>• 27 层，d = 1152<br/>• 5.8 TFLOPs，约 13 ms"]
        MRG["<b>2×2 合并</b><br/>4096 个 patch → 1024 个 token，32 MiB"]
        LLM["<b>LLM prefill</b><br/>• 1024 个图片 token 和文本一起过 36 层<br/>• 约 14 TFLOPs，33 ms"]
        KV["<b>KV cache</b><br/>1024 × 144 KiB = 144 MiB"]
        VIT --> MRG --> LLM --> KV
    end
    PH -- "经 EngineCore 调度" --> VIT
```

图片先后变成四样东西：

| 对象 | 谁产生 | 在哪 | 1024² 图的大小 | 活多久 |
|---|---|---|---:|---|
| 1. 像素张量 `pixel_values` | HF processor | API server 的内存，再传给 Worker | 24 MiB | 编码完就丢；processor cache 可以留一份 |
| 2. 编码器输出 | 视觉编码器 | Worker 的显存 | 32 MiB | 这张图 prefill 完，通常一两步 |
| 3. 占位 token | 展开占位符 | 请求的 token 列表 | 1,024 个 | 整个请求 |
| 4. 图片 token 的 KV | LLM prefill | KV cache | 144 MiB | 整个请求；前缀缓存里可能更久 |

Table: 一张 1024² 图在 Qwen3-VL-8B 服务里产生的四样东西

**说明**：

1. **只有第 2 行是新增的 GPU 计算**。对 LLM 来说，第 3、4 行就是 1024 个普通 token。
2. **第 2 行小而短命，第 4 行大而长寿**。所以图片占显存，主要占在 KV 上。
3. **编码器输出有 32 MiB，是因为每个 token 有 4 份向量**。Qwen3-VL 除了最后一层的结果，还把编码器第 8、16、24 层的特征也取出来，加到 LLM 前几层的输入上，这个做法叫 **deepstack**。每份 4096 维、bf16 是 8 KiB，4 份 32 KiB。

## 三、编码器与 prefill 各算多少

### 1. 一个 patch 要看多少个 patch

视觉编码器是一个 ViT（vision transformer）：图片切成小块，每块叫一个 **patch**，相当于一个 token，过几十层 Transformer。它没有因果掩码，每个 patch 可以看所有 patch。

patch 数随像素增长，attention 随 patch 数的平方增长。所以有些模型让 patch 只看附近的一小块，叫**窗口注意力**：

![全注意力与窗口注意力：一个 patch 要看多少个 patch](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-window.svg)

Qwen2.5-VL 用窗口，只留 4 层看全图。Qwen3-VL 每一层都看全图，用更大的 patch（16 像素，原来 14）来减少 patch 数。

### 2. 编码器的公式

$$
\text{FLOPs}_\text{编码} = \underbrace{2 P_v\, n_p}_{\text{线性层}} + \underbrace{4\, n_p\, n_\text{看}\, d_v \, L_v}_{\text{attention}} + \underbrace{2 P_\text{合并}\, n_\text{token}}_{\text{合并}}
$$

- $$n_p$$：patch 数，1024² 图是 $$64 \times 64 = 4096$$；
- $$n_\text{看}$$：一个 patch 看多少个 patch。全注意力就是 $$n_p$$，窗口是 64；
- $$P_v$$：编码器线性层的参数。一层是 $$4 d_v^2 + 2 d_v \times 4304 = 15.2$$M，27 层 411M；
- $$P_\text{合并}$$：2×2 个 patch 拼成 4608 维，过两层线性层变成 4096 维。连同 deepstack 的 3 份，一共 4 个这样的模块。

代入 1024² 的图：

```python title="Qwen3-VL-8B 编码一张 1024² 图的 FLOPs（按公式手算）"
d, layers, ffn = 1152, 27, 4304
n_p = 64 * 64                                   # 1024 / 16 = 64
linear = 2 * (4 * d * d + 2 * d * ffn) * layers * n_p          # 3.37 T
attn = 4 * n_p * n_p * d * layers                              # 2.09 T，每层都是全注意力
merge = 4 * 2 * (4608 * 4608 + 4608 * 4096) * (n_p // 4)       # 0.33 T，1 个合并模块 + 3 个 deepstack
print((linear + attn + merge) / 1e12)                          # ≈ 5.8（patch embedding 约 0.01 T）
```

$$5.8\ \text{T} \div (989\ \text{T} \times 0.45) \approx 13\ \text{ms}$$。

### 3. LLM prefill 的公式

$$
\text{FLOPs}_\text{prefill} = \underbrace{2 P\, N}_{\text{线性层}} + \underbrace{2\, L\, N^2\, d}_{\text{attention}}
$$

attention 的系数是 2，不是 4：LLM 有因果掩码，每个 token 只看前面的，平均只算一半。

Qwen3-VL-8B 的 LLM 部分和 Qwen3-8B 同一规格：36 层，$$d = 4096$$，线性层共 6.95B 参数，所以每个 token 的线性项是 $$2 \times 6.95\text{B} = 13.9$$ G。两种长度代进去：

| 输入 | 线性项 | attention 项 | 合计 | 时间 | attention 占比 |
|---|---:|---:|---:|---:|---:|
| 1,224 个 token（1 张图） | 17.0 T | 0.4 T | 17.4 T | 39 ms | 3% |
| 12,488 个 token（12 张图） | 173 T | 46 T | 219 T | 493 ms | 21% |

Table: 两种输入长度的 prefill

短的时候 attention 可以忽略。到一万多个 token，它占两成，所以 12 张图的 prefill 不是 1 张图的 10.2 倍，而是 12.6 倍。

### 4. 一张图等于多少个文本 token

$$
\frac{5.8\ \text{T}}{13.9\ \text{G / token}} \approx 417
$$

编码一张 1024² 的图，相当于 prefill 417 个文本 token。这张图自己还占 1024 个 token。所以一张图在第一个 token 之前，**一共相当于 1,441 个文本 token**，编码占其中三成。

### 5. 换分辨率、换模型

| 模型 | 输入 | patch | 图片 token | 编码 | 其中 attention | 时间 | 相当于文本 token |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-VL-8B**<br/>全注意力 | 448² | 784 | 196 | 0.79 T | 10% | 1.8 ms | 57 |
| ^^ | 1024² | 4,096 | 1,024 | 5.80 T | 36% | 13 ms | 417 |
| ^^ | 2048² | 16,384 | 4,096 | 48.2 T | 69% | 108 ms | 3,473 |
| **Qwen2.5-VL-7B**<br/>多数层用窗口 | 448² | 1,024 | 256 | 1.35 T | 2% | 3.0 ms | 103 |
| ^^ | 1024² | 5,476 | 1,369 | 7.70 T | 9% | 17 ms | 590 |
| ^^ | 2048² | 21,316 | 5,329 | 36.9 T | 26% | 83 ms | 2,827 |

Table: 两个模型在三种分辨率下的编码（H100，MFU 0.45，按公式推算）

**说明**：

1. **图小的时候，Qwen3-VL 更便宜**：patch 大，token 少 25%。
2. **图大的时候反过来**：2048² 时它的编码更慢，因为 attention 占到 69%。token 数是 1024² 的 4 倍，编码的算量是 8.3 倍；用窗口的 Qwen2.5-VL 是 4.8 倍。
3. **价格由分辨率决定，和图片内容无关**。一张白纸和一张密密麻麻的报表，尺寸一样，花费就一样。

## 四、多图与视频

### 1. 12 张图的请求怎样走

vLLM 每一步最多处理 `max_num_batched_tokens` 个 token，在 H100 上启动服务默认是 8192。12,488 个 token 要分两步。编码也跟着分：**这一步的 token 用到哪几张图，就编码哪几张，而且一张图必须整张编码**：

| 步 | 处理的 token | 编码哪些图 | 编码 | prefill | 这一步 |
|---|---|---|---:|---:|---:|
| 1 | 0 – 8191 | 第 1–8 张。第 8 张跨过边界，也整张编码 | 104 ms | 300 ms | 404 ms |
| 2 | 8192 – 12487 | 第 9–12 张。第 8 张的结果还在，不重算 | 52 ms | 193 ms | 245 ms |

Table: 12 张 1024² 图的请求分两步处理（Qwen3-VL-8B，H100，MFU 0.45）

每一步能编码多少，还受两个数限制：编码预算和 encoder cache 的容量。默认都取「8192 和单张图最大 token 数中较大的」，Qwen3-VL 单张图最多 16,384 个 token，所以都是 16,384：

{% include anim.html name="vlm-inference-what-an-image-costs-in-llm-serving-chunked-encoder-steps" title="12 张 1024² 图的请求在 chunked prefill 下两步的调度与执行：挑图、encoder 预算与 cache 槽位、先编码再 prefill 的逐步演示（真实数字）" %}

**说明**：

1. **编码和 prefill 不能重叠**。Worker 先跑完这一步的全部编码，再跑 LLM。
2. **正在输出的其他请求也要等**。它们和这个请求在同一批里，第 1 步 404 毫秒内出不了新 token。分步 prefill 本来是为了让每一步短一些，图片又把它拉长了。第七章把编码搬走，主要就是为了这一点。

### 2. 视频：两帧合成一组

![1 分钟视频怎样变成 11,760 个 token](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-video-groups.svg)

$$
n_\text{视频} = \frac{\text{帧数}}{2} \times \frac{H}{32} \times \frac{W}{32} = 60 \times 14 \times 14 = 11{,}760
$$

Qwen3-VL 还会在每组前面加一段文字时间戳，每组多几个 token，上面没有算。

编码器一组一组地算，组与组之间互相看不见，所以**帧数翻倍，编码只翻倍**。到了 LLM 里，所有 token 连成一串，attention 随长度平方增长。因此理解类视频重在 LLM，不在编码器。

### 3. 怎样把 token 数压下来

前面每一项都随图片 token 数增长，最直接的办法是限制它：

| 办法 | vLLM 的参数 | 效果 |
|---|---|---|
| 限制每张图的像素 | `--mm-processor-kwargs`，设 `size` 的 `longest_edge` | 1024² 缩到 448²：1024 → 196 个 token |
| 限制每个请求几张图、几段视频 | `--limit-mm-per-prompt '{"image": 4, "video": 1}'` | 超过就拒绝 |
| 少取几帧 | 请求里的帧率、帧数 | 帧组减少 |
| 剪掉重复的视频 token | `--video-pruning-rate`，算法用 `--video-pruning-method` 选：`evs`、`vidcom2` | 只减少 LLM 那一侧 |

Table: 压低图片 token 数的办法

最后一行要注意：剪枝在编码**之后**，编码的时间一点不省，省的是 prefill 和 KV。两种算法见[《请求形态的扩展》的「视频与音频的处理」](/request-shapes-multi-lora-and-multimodal.html#6-视频与音频的处理)。

缩小图片会丢细节。看截图、读文档，字太小就认不出来，要用自己的数据测过再定。

## 五、KV 的显存

### 1. 一张图 144 MiB

图片 token 进了 LLM，和文本 token 一样要存 KV。每个 token：

$$
2 \times 36\ \text{层} \times 8\ \text{个 KV 头} \times 128\ \text{维} \times 2\ \text{字节} = 144\ \text{KiB}
$$

| 模型 | 每个 token 的 KV | 每个 token 的编码器输出 | 一张 1024² 图的 KV | 编码器输出 |
|---|---:|---:|---:|---:|
| Qwen3-VL-8B | 144 KiB | 32 KiB，4 份向量 | 144 MiB | 32 MiB |
| Qwen2.5-VL-7B | 56 KiB | 7 KiB | 75 MiB | 9.4 MiB |

Table: 一张 1024² 图的 KV 与编码器输出

两者差几倍，由层数和 KV 头数决定：Qwen3-VL-8B 是 4.5 倍，Qwen2.5-VL-7B 是 8 倍，[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html#5-一张图的显存encoder-输出与-kv)里 70B 的例子是 20 倍。模型越大，KV 越是大头。

### 2. 能同时服务多少个请求

先算能给 KV 多少显存。H100 有 79.6 GiB，`gpu_memory_utilization` 取 0.9：

$$
71.6 - \underbrace{16.3}_{\text{权重}} - \underbrace{0.5}_{\text{encoder cache}} - \underbrace{\text{约 } 4}_{\text{激活，估算}} \approx 50\ \text{GiB}
$$

encoder cache 是启动时按上限预留的：$$16{,}384 \times 32\ \text{KiB} = 512$$ MiB。

假设每个请求输出 500 个 token：

| 请求 | 输入 + 输出 | KV | 50 GiB 能同时放 |
|---|---:|---:|---:|
| 纯文本 | 1,500 | 211 MiB | 243 个 |
| 1 张 1024² 图 | 1,724 | 242 MiB | 211 个 |
| 12 张 1024² 图 | 12,988 | 1,826 MiB | 28 个 |
| 1 分钟视频 | 12,460 | 1,752 MiB | 29 个 |

Table: 50 GiB 的 KV 能同时放下多少个请求（Qwen3-VL-8B）

LLM 的吞吐靠大批量 decode。读一遍权重的时间，200 个请求分摊和 28 个请求分摊，差别很大。所以**多图、视频请求拖累的不只是自己，还有整个服务的吞吐**。如果后面的请求能共用同一张图的 KV，省下的就是这 144 MiB，不只是几十毫秒。

## 六、编码结果的四层缓存

同一张图常常反复出现：多轮对话每轮都带着第一轮的图，很多人问同一份文档，Agent 反复看同一个页面。vLLM 有四层缓存，都用图片内容算出的哈希 `mm_hash` 来查找：

| 缓存 | 存什么 | 在哪 | 容量 | 怎样才命中 | 省掉什么 |
|---|---|---|---|---|---|
| processor cache | 像素张量 | API server 的内存 | `--mm-processor-cache-gb`，默认 4 GiB | 同一张图 | CPU 预处理，24 MiB 的传输 |
| encoder cache | 编码器输出 | Worker 的显存 | 默认 16,384 个 token，即 16 张 1024² 图 | 同一张图，还没被挤掉 | 13 ms 编码 |
| 前缀缓存 | 图片 token 的 KV | KV cache | 整个 KV 池 | 图相同，**而且图之前的 token 全部相同** | 编码、33 ms prefill、144 MiB 重复的 KV |
| EC connector | 编码器输出 | 实例之外：CPU 内存、共享存储、Mooncake | 自己配置 | 同一张图，任何一个实例编码过 | 13 ms 编码 |

Table: vLLM 里一张图的四层缓存（EC 是 encoder cache 的缩写）

![一张图在 vLLM 里的四层缓存：键都是 mm_hash，各存在哪个进程、存什么](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-cache-layers.svg)

**前缀缓存的键为什么还要带一个数？**KV 按 16 个 token 一块存，块里的占位 token 编号都一样，看不出是哪张图的哪一段。所以键里加上「图的哈希，图的起点减去块的起点」。图里这张图从第 12 个 token 开始：

- 块 0 从 0 开始，$$12 - 0 = 12$$；
- 块 1 从 16 开始，$$12 - 16 = -4$$，表示这一块从图的第 4 个 token 开始。

图换了位置，这个数就变，KV 也就不能复用。

**说明**：

1. **encoder cache 很小**。它主要是为了让跨两步的图不用重算（上一章的第 8 张）。想跨请求命中，两个请求要离得很近。
2. **前缀缓存省得最多，条件也最严**。系统提示词里有当前时间，或者图放在问题后面，都会让它失效。**把固定的内容和图放前面，变化的问题放后面**。
3. **多轮对话最适合前缀缓存**：历史不变，图一直在同一个位置。
4. **SGLang 的做法类似，层数少一些**：编码器输出存在 `MultiModalStaticCache`，容量由 `SGLANG_VLM_CACHE_SIZE_MB` 设，普通服务默认 100 MiB，独立的编码服务默认 4096 MiB。v1.0.1 在 H100 这类大显存的卡上跑 Qwen3-VL 时会默认**关掉它**，因为多数流量里每张图只用一次。图片重复多，要自己打开。前缀缓存用 RadixAttention，占位 token 换成由图片哈希算出的值，不同的图就不会混。

## 七、编码器单独部署

### 1. 为什么要分

第四章那个 12 张图的请求有两处浪费：

- **12 张图在一张卡上排队编码**，共 156 毫秒，而它们互不相关；
- **编码插在中间**，正在输出的其他请求每一步都要多等。

把编码器放到单独的实例上，两处都能改善。编码、prefill、decode 分别记作 E、P、D。只分出编码叫 E + PD，三段都分开叫 E / P / D：

![12 张 1024² 图的请求在同卡部署与 E + PD 部署下的时间线](/img/in-post/vlm-inference-what-an-image-costs-in-llm-serving-epd-timeline.svg)

**说明**：

1. **首 token 从 649 毫秒降到 572 毫秒**。4 个编码实例各算 3 张，39 毫秒就编完；但传 384 MiB 又花了约 40 毫秒，抵掉一部分。
2. **正在输出的请求等得更短**：404 → 300 毫秒，245 → 193 毫秒。
3. **代价**：多一跳传输，多一个代理，多一组卡。编码器只有 0.6B 参数左右，可以用比 LLM 小、便宜的卡。

### 2. 一个请求怎样走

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
    E1->>S: 存图 1 的编码结果
    E2->>S: 存图 2 的编码结果
    E1-->>X: 完成
    E2-->>X: 完成
    X->>PD: 原始请求
    PD->>S: 按 mm_hash 查到，读回
    PD-->>C: 流式输出 token
```

vLLM 的做法：

1. **代理按图拆请求**。示例脚本 `disagg_epd_proxy.py` 把每张图发给一个编码实例，都完成以后，再把原始请求发给 PD 实例。
2. **编码实例只加载编码器**：`--mm-encoder-only`。
3. **PD 实例先查再算**：调度时发现外部已经有这张图的结果，就不安排编码，直接读进 encoder cache，后面和第四章一样。
4. **角色和传输方式**写在 `--ec-transfer-config` 里：编码实例是 `ec_producer`，PD 实例是 `ec_consumer`，两样都做是 `ec_both`。v0.35.0 自带四种 connector：

| connector | 存在哪 | 用途 |
|---|---|---|
| `ECExampleConnector` | 共享目录里的文件 | 参考实现 |
| `ECCPUConnector` | 本机 CPU 内存 | 单机，也可以只当更大的 encoder cache 用 |
| `ECMooncakeConnector` | 经 Mooncake 走网络 | 多机 |
| `ECTieringConnector` | CPU 内存加更慢的一层 | 图多、重复率高 |

Table: vLLM v0.35.0 的四种 EC connector

上面是 E + PD。再用 KV connector 把 prefill 和 decode 分开，就是完整的 E / P / D。

SGLang 用另一组开关：`--encoder-only` 起编码服务，`--language-only` 起 LLM 服务，`--encoder-urls` 填编码服务的地址，`--encoder-transfer-backend` 选传输方式，默认 `auto`。它还有 `--enable-adaptive-dispatch-to-encoder`：**多图的请求送出去编码，单图的留在本地**。

### 3. 什么时候值得分

看省下的编码时间，抵不抵得上多出来的一跳：

| 情形 | 编码 | 要传 | 值不值 |
|---|---:|---:|---|
| 1 张 448² 缩略图 | 1.8 ms | 6 MiB | 不值 |
| 1 张 1024² 图 | 13 ms | 32 MiB，约 3 ms | 首 token 差不多；很在意 decode 是否平稳时才值 |
| 12 张 1024² 图 | 156 ms | 384 MiB，约 40 ms | 值 |
| 1 分钟视频 | 106 ms | 368 MiB，约 39 ms | 只有一段视频时，一个实例编完再传，首 token 反而可能更慢；好处是 decode 不用等 |
| 图片很少，绝大多数是文本 | — | — | 通常不用分：编码器只占约 1 GiB 权重，留在 LLM 的卡上；单独开的卡大部分时间闲着。等图片多到编码拖慢了 decode 再分 |

Table: 编码器单独部署的收益与代价（传输按 10 GB/s）

和[《PD 分离》](/prefill-decode-disaggregation.html)相比，E 到 P 传的是编码器输出，P 到 D 传的是 KV。同一张图，前者 32 MiB，后者 144 MiB。

## 八、混合注意力模型上还成不成立

Qwen3-VL 的 LLM 每一层都是标准的 attention。2026 年的 Qwen3.5 和 Qwen3.8 改了结构：**每 4 层里只有 1 层是标准 attention，另外 3 层是线性注意力**。线性注意力不存每个 token 的 K 和 V，只存一份固定大小的状态，每来一个 token 就更新一次，像 RNN。这些模型本身就能看图，不再单独出 VL 版。

| 每张 1024² 图 | Qwen3-VL-8B | Qwen3.5-9B |
|---|---|---|
| 视觉编码器 | 27 层，d = 1152，patch 16 | **同样的结构** |
| 图片 token | 1,024 | 1,024 |
| 编码器输出 | 每 token 4 份，32 MiB | 没有 deepstack，1 份，**8 MiB** |
| 存 KV 的层 | 36 层 | 32 层里的 **8 层** |
| 每个 token 的 KV | 144 KiB | $$2 \times 8 \times 4 \times 256 \times 2 = $$ **32 KiB** |
| 图片的 KV | 144 MiB | **32 MiB** |
| 固定的状态 | 没有 | 每个请求约 24 MiB，和长度无关 |

Table: 同一张图在两种结构上的账（按两个模型的 config.json 计算；状态按 bf16）

哪些结论要改：

- **编码的账不变**。第三章的编码器数字几乎可以照搬，只少了 deepstack 的合并模块，5.80 → 5.55 T。
- **KV 小了 4 倍多**，多图和视频对并发的影响小得多。12 张图的请求，KV 从 1,756 MiB 变成约 390 MiB，加 24 MiB 状态。
- **编码器单独部署更划算**：要传的只有四分之一，12 张图 96 MiB，约 10 毫秒。
- **前缀缓存更难命中**。KV 按块存，可以从任意一块接着算；线性注意力的状态是把前面所有 token 揉在一起的结果，只能从存过状态的位置接着算。vLLM 默认只在几个关键位置存状态，例如几个请求共同前缀的分叉处；把 `prefix_cache_retention_interval` 设成正数，就再每隔这么多 token 多存一份。存得密，占显存；存得疏，命中后要多补算一段。

## 九、三个引擎的支持

| 机制 | vLLM v0.35.0 | SGLang v1.0.1 | vLLM-Omni v0.34.0 |
|---|---|---|---|
| 执行编码 | Worker 每步先编码再跑 LLM；预算由 `compute_mm_encoder_budget()` 算 | 模型前向开头，`general_mm_embed_routine()` | 自回归 stage 的 `OmniARScheduler` 继承 vLLM 的调度器 |
| 编码器用多卡 | `--mm-encoder-tp-mode`：`weights` 切权重，`data` 按图分卡 | `--mm-enable-dp-encoder`，按图分卡 | 同 vLLM |
| processor cache | `vllm/multimodal/cache.py` | 有，在 tokenizer 进程，`--mm-preprocess-cache-size-mb` | 同 vLLM |
| encoder cache | `EncoderCacheManager` | `MultiModalStaticCache` | 同 vLLM |
| 前缀缓存区分图片 | `_gen_mm_extra_hash_keys()` 给块加键 | 占位 token 换成由图片哈希算出的值 | 同 vLLM |
| 编码器单独部署 | `--ec-transfer-config`、`--mm-encoder-only`，代理是示例脚本 | `--encoder-only`、`--language-only`、`--encoder-urls` | 调度器里接了 EC connector |
| 视频 token 剪枝 | `evs`、`vidcom2` | EVS，按模型支持 | 同 vLLM |

Table: 理解类多模态的机制在三个引擎里的位置

## 十、和生成类放在一起看

本系列后面都讲生成类。先放一张对照表，扩散模型的几个词下一篇会解释，这里只看两边的形状：

| | 理解类：Qwen3-VL-8B 看一张 1024² 图 | 生成类：FLUX.1-dev 画一张 1024² 图 |
|---|---|---|
| 流程 | 视觉编码器 → LLM | 文本编码器 → DiT 反复去噪 → VAE 解码 |
| 编码 | 一次前向，13 ms | 一次前向，约 22 ms |
| 主体 | prefill 一次，再 decode 几百步 | 28 步，每步都是一次完整的前向 |
| 瓶颈 | decode 卡在读显存 | 卡在算力 |
| 步与步之间留什么 | KV，越来越长 | 几乎不留 |
| 要跑多久 | 不知道输出多长 | 请求一到就能算出来 |
| 合批 | decode 吞吐大涨 | 大图几乎不涨 |
| 怎样拆开部署 | 编码、prefill、decode | 文本编码、去噪、解码 |
| 引擎 | vLLM、SGLang | SGLang Diffusion、vLLM-Omni、xDiT |

Table: 理解类与生成类负载的对照

- **相同**：两边都先跑一个只跑一次的编码器，算得都不多。把它单独部署，不是因为它贵，而是因为它和主体的脾气不同。
- **相反**：理解类的主体是 LLM，LLM 那一套机制全部有效；生成类的主体每步都把整张图重算一遍，那一套大半用不上，要重新想办法。
- **视频在两边都最重，原因不同**：理解类视频的编码随帧数线性增长，重在 LLM 的 prefill 和 KV；生成类视频重在每一步的 attention，它随帧数的平方增长。
- **两类会在一个模型里碰头**：先看图、再说话或画图的全模态模型，把几种引擎串在一起，见[《全模态服务》](/omni-modality-serving-stages-and-streaming.html)。

## 十一、本文小结

| 项 | 规则 | 数字（Qwen3-VL-8B，H100，MFU 0.45） |
|---|---|---|
| 四样东西 | 像素张量 → 编码器输出 → 占位 token → KV | 24 MiB → 32 MiB → 1,024 个 → 144 MiB |
| 编码 | 线性层随 patch 数涨，全注意力随平方涨 | 1024² 图 5.8 T，13 ms，相当于 417 个文本 token |
| 一张图 | 编码 + 自己的 token | 相当于 1,441 个文本 token |
| 分辨率 | 边长翻倍，token 4 倍，编码更多 | 2048² 的编码是 1024² 的 8.3 倍 |
| 多图 | 分步处理，用到哪张编码哪张 | 12 张图：404 + 245 ms |
| 视频 | 两帧一组，编码按组线性增长 | 1 分钟：11,760 个 token |
| KV | 图片 token 和文本一样存 | 12 张图 1.7 GiB；并发从 243 降到 28 |
| 缓存 | 四层，前缀缓存省得最多、最难命中 | 省 46 ms 和 144 MiB |
| 编码器单独部署 | 图多才值得；要算上传输 | 12 张图：649 → 572 ms，传 384 MiB |
| 混合注意力 | 编码不变，KV 变小，前缀缓存更难 | Qwen3.5-9B：每 token 144 → 32 KiB |

Table: 理解类多模态推理小结

**落地顺序**：

1. 统计真实流量：每个请求几张图、多大、重复率多高；
2. 限制分辨率和张数，用自己的数据确认答案质量没有下降；
3. 按上面的公式算首 token 时间和并发，再实测编码器的时间，校正 MFU；
4. 调整 prompt 的顺序：固定内容和图在前，问题在后，让前缀缓存命中；
5. 图片重复多，加大 processor cache，再考虑 EC connector；
6. 多图请求多，或者 decode 的卡顿不能接受，再把编码器单独部署。

下一篇换到生成类：同样是 12B 左右的模型，画一张图为什么要 2,000 多 TFLOPs，LLM 的经验为什么大半用不上：[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)。

## 十二、自测

1. Qwen3-VL-8B 编码一张 1024² 的图是 5.8 TFLOPs，LLM 每个 token 的 prefill 是 13.9 GFLOPs。这张图在第一个 token 之前，一共相当于多少个文本 token？

   <details markdown="1">
   <summary>答案</summary>
   编码相当于 5.8 T ÷ 13.9 G ≈ 417 个。图自己还占 1,024 个 token。合计约 1,441 个，编码占三成。详见[第三章](#4-一张图等于多少个文本-token)。
   </details>

2. 同一张 2048² 的图，Qwen3-VL-8B 的 patch 更大、更少，编码时间（108 ms）却比 Qwen2.5-VL-7B（83 ms）长。为什么？

   <details markdown="1">
   <summary>答案</summary>
   Qwen3-VL 每一层都让 patch 看全图，attention 随 patch 数平方增长。16,384 个 patch 时，attention 占编码的 69%。Qwen2.5-VL 的 32 层里有 28 层只看 64 个 patch 的窗口，attention 只占 26%。图小的时候平方项还没起来，Qwen3-VL 反而便宜。详见[第三章](#5-换分辨率换模型)。
   </details>

3. 一段 1 分钟的视频，每秒取 2 帧，每帧 448²。取帧的频率加倍，编码变成几倍？LLM 的 attention 变成几倍？

   <details markdown="1">
   <summary>答案</summary>
   120 帧变 240 帧，帧组从 60 变成 120。编码按组算，2 倍。LLM 里的 token 约 2 倍，attention 随长度平方增长，约 4 倍；线性项 2 倍。详见[第四章](#2-视频两帧合成一组)。
   </details>

4. 打开 `--video-pruning-rate 0.5`，编码时间、prefill 时间、KV 各变成多少？

   <details markdown="1">
   <summary>答案</summary>
   编码时间不变，因为剪枝在编码之后。进 LLM 的视频 token 约少一半：prefill 的线性项减半，attention 项约剩四分之一，KV 减半。详见[第四章](#3-怎样把-token-数压下来)。
   </details>

5. 用户第一轮发了一张图，后面九轮都在问它。哪一层缓存能让后九轮既不编码也不重新 prefill？什么情况会失效？

   <details markdown="1">
   <summary>答案</summary>
   前缀缓存。它存的是图片 token 的 KV，命中就跳过编码和 prefill。条件是图相同，图之前的 token 全部相同，位置也相同。会失效的情况：系统提示词里有变化的内容，例如当前时间；对话模板重新渲染历史时改了前面的 token；KV 块被挤掉。详见[第六章](#六编码结果的四层缓存)。
   </details>

6. 12 张图的请求，编码从 156 ms 变成并行的 39 ms，首 token 却只提前了 77 ms，为什么？换成 Qwen3.5-9B 会怎样？

   <details markdown="1">
   <summary>答案</summary>
   编码省了 117 ms，但要把 384 MiB 的编码器输出传给 PD 实例，按 10 GB/s 约 40 ms。Qwen3-VL 每个图片 token 有 4 份向量，所以特别大。Qwen3.5-9B 没有 deepstack，只要传 96 MiB，约 10 ms，能省约 107 ms。详见[第七章](#1-为什么要分)、[第八章](#八混合注意力模型上还成不成立)。
   </details>

7. 同样 50 GiB 的 KV，为什么 12 张图的请求换成 Qwen3.5-9B 能多放好几倍？前缀缓存又为什么更难用？

   <details markdown="1">
   <summary>答案</summary>
   Qwen3.5-9B 的 32 层里只有 8 层存 KV，每个 token 32 KiB，是 Qwen3-VL-8B 的 22%；其余 24 层用固定大小的状态，约 24 MiB，和长度无关。但状态把前面的 token 都揉在一起，不能像 KV 那样从任意一块接着算，只能从存过状态的位置开始，命中的机会变少，或者命中后要多补算一段。详见[第八章](#八混合注意力模型上还成不成立)。
   </details>

[^q0]: 约 5.8 TFLOPs，按 MFU 0.45 是 13 ms，相当于 prefill 417 个文本 token。编码器的实际 MFU 往往更低，13 ms 是偏乐观的估计。这张图自己还要占 1,024 个 token 的 prefill，所以一共相当于 1,441 个文本 token。详见[第三章](#三编码器与-prefill-各算多少)。

[^q1]: 12 张 1024² 图加 200 个文本 token，共 12,488 个：编码 156 ms，prefill 493 ms，共 649 ms，分两步；KV 1,756 MiB。1 分钟视频按每秒 2 帧、448² 是 11,960 个 token：编码 106 ms，prefill 468 ms，共 574 ms；KV 1,682 MiB。50 GiB 的 KV 能同时放的请求，从纯文本的 243 个降到 28、29 个。都是按公式推算。详见[第四章](#四多图与视频)、[第五章](#五kv-的显存)。

[^q2]: 四层，都按图片内容的哈希查找。processor cache 省 CPU 预处理；encoder cache 省 13 ms 编码，但很小；前缀缓存连 prefill 和 KV 一起省，要求图之前的内容完全相同；EC connector 把编码结果放到实例之外，几个实例共用。一个请求里图很多，或者不能接受 decode 被编码卡住时，值得把编码器单独部署：12 张图由 4 个实例并行编码，首 token 从 649 ms 降到 572 ms。单张小图不值得，一次传输就抵消了。详见[第六章](#六编码结果的四层缓存)、[第七章](#七编码器单独部署)。
