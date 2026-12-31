---
layout: post
title: 多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成（总纲）
subtitle: "Inference Infrastructure for Multimodal and Generative Models: From Encoding an Image to Generating a Video"
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Inference, SGLang, vLLM, xDiT, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-26 22:00:00
---

> **更新 @2026-12-30**：本系列按学习地图的阅读顺序排到这个日期，文中引用的软件版本发布于本文日期之后，见[版本与硬件基线](#版本与硬件基线)。

## 内容简介

图片和视频在模型里有两种位置。**作为输入**，模型看图回答问题；**作为输出**，模型画图、做视频。两种位置对推理系统的要求差得很远：

- **理解类**：视觉语言模型（VLM），结构是「视觉编码器 + LLM」，例如 Qwen3-VL。它跑在 vLLM、SGLang 这些 LLM 引擎里，原有的机制照样有效，只是账变大了；
- **生成类**：图像和视频的扩散模型，结构是「文本编码器 + DiT + VAE」，例如 FLUX、Wan。它的瓶颈在算力，LLM 那一套大半用不上，要另想办法。

本系列共十二篇正文加一篇总结，理解类一篇，生成类十一篇。它要回答的问题是：

> **带 12 张图的一次提问，第一个字之前的时间是纯文本提问的 20 倍；画一张 1024² 的图，计算量是一个 7B 模型写 1000 个 token 的 150 倍，时间却差不多；做 5 秒视频，单卡要 17 分钟。这三件事为什么会这样？推理系统各该怎样设计？[^q0]**

读完之后，读者应该能做到三件事：

1. **算账**：给一个模型、一个分辨率和一张卡，算出放不放得下、要几秒、瓶颈在哪；
2. **做选择**：编译、量化、缓存、加卡、换少步模型，各能快多少、画质付出什么、哪些不能一起用；
3. **上线**：选引擎、算卡数、设计排队，出了伪影或显存溢出知道先查哪里。

## 缩写

{% include glossary-table.html series="diffusion-inference-infra" %}

## 为什么写这个系列？

### LLM 的经验，一半能用，一半用不上

一个能把 LLM 服务调好的团队，接手 VLM 服务或者文生图服务，哪些经验还成立？

| 环节 | 纯文本 LLM | 理解类 | 生成类 |
|---|---|---|---|
| 主体计算 | prefill 一次，decode 几百步 | 同左，前面多一次图片编码 | 去噪几步到几十步，每步把整张图重算一遍 |
| 瓶颈 | decode 卡在读显存 | 同左 | 卡在算力 |
| 步与步之间留什么 | KV cache | KV cache，图片让它大一个量级 | 几乎不留 |
| 合批 | 吞吐大涨 | 同左 | 大图几乎不涨 |
| 要跑多久 | 不知道输出多长 | 同左 | 请求一到就能算出来 |
| 多卡为了什么 | 装下权重 | 同左 | 让一个请求更快 |
| 怎样拆开部署 | prefill、decode | 编码、prefill、decode | 文本编码、去噪、解码 |
| 引擎 | vLLM、SGLang | 同左 | SGLang Diffusion、vLLM-Omni、xDiT |

Table: 三种负载的系统差别

理解类只在几格里多一点东西，用一篇算清。生成类几乎每一格都不同，所以需要一个系列。

> [!NOTE] Java 经验参照：攒批提吞吐
>
> 后端里「攒批」几乎总是对的：JDBC 的 `executeBatch`、Kafka producer 的 `linger.ms`，吞吐都能涨几倍。计算没有变少，变少的是**每次调用的固定开销**：网络往返、加锁、系统调用。
>
> 画一张大图没有这样的固定开销可摊，GPU 已经在满负荷做乘法，两张图就是两份时间。LLM 的 decode 攒批有用，恰恰因为它每步要读一遍全部权重，一批请求可以共用这次读取。小图、少步的时候 GPU 填不满，攒批又会有用，见[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)。

### 资料很多，难的是放到一起

论文各讲一个办法能快几倍，引擎文档各讲一个开关。实际部署时遇到的是它们之间的关系：

- 跨步缓存能快近一倍，换成 4 步模型却一点用都没有；
- 用 4 张卡画一张图，延迟从 4.30 秒降到 1.63 秒，但每张图占用的卡秒多了一半，更贵；
- 视频把 attention 稀疏到只算三成，自己快 3.4 倍，整段只快 1.55 倍；
- VAE 解码只占 0.2% 的计算，却是显存最容易溢出的地方。

本系列把每个办法都记到同一张账上：它改的是哪一项，代价转移到了哪里，换成少步模型或者视频以后还成不成立。

## 适合哪些读者？

- **负责 VLM 服务的工程师**：带图请求的首 token 慢，并发上不去，不确定该限分辨率、开缓存，还是把编码器拆出去。只读[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)就够；
- **负责图像、视频生成服务的工程师**：服务能跑，但是慢、贵，不知道哪些优化会改变画面、叠加起来能到多少；
- **熟悉 LLM 推理的工程师**：想知道瓶颈从读显存换成算力以后，哪些结论要改；
- **做生成模型的算法工程师**：想知道步数、CFG、分辨率、帧数这些选择，各让推理多花多少；
- **想读 SGLang Diffusion、vLLM-Omni、xDiT 源码的开发者**：需要一张从概念到代码的地图。

## 系列的整体主线

任何一个生成任务都要先后回答两个问题：**先放得下，再算得快**。放不下，先想办法让它放下；放下以后，按代价从小到大让它变快：先在一张卡上想办法，再改每次前向的大小，最后才是组织成服务。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：全系列主线：五段、十二篇，先算账，再一张卡上变快，再对付太大的一次前向，然后组织成服务、上线
flowchart TB
    subgraph S1["一、先算账：图片让推理多花了什么（01–02）"]
        direction LR
        P01["<b>01 理解类负载</b><br/>• 图片是输入：LLM 前面多一次编码<br/>• 贵在图片 token 的 prefill 和 KV"]
        P02["<b>02 负载画像</b><br/>• 图片是输出：去噪一步算多少<br/>• 放得下吗，要几秒"]
        P01 -- "图片从输入变成输出" --> P02
    end
    subgraph S2["二、一张卡上怎样变快：每步更快，步数更少（03–05）"]
        direction LR
        P03["<b>03 单卡执行</b><br/>• 三段轮流上卡，先放下<br/>• 编译、量化，每一步更快"]
        P04["<b>04 跨步冗余</b><br/>• 相邻两步很像，有的步不算"]
        P05["<b>05 少步模型</b><br/>• 28 步直接变成 4 步<br/>• 靠步数多的优化失效"]
        P03 -- "每步快了，步数还多" --> P04
        P04 -- "跳步有上限，换模型" --> P05
    end
    subgraph S3["三、一次前向太大怎么办：分开算、少算、分段算（06–08）"]
        direction LR
        P06["<b>06 多卡并行</b><br/>• 一次前向分给几张卡<br/>• 换来延迟，每张图更贵"]
        P07["<b>07 视频的稀疏 attention</b><br/>• 视频七成时间在 attention<br/>• 挑重要的算"]
        P08["<b>08 自回归视频</b><br/>• 一段一段生成，边算边放<br/>• KV cache 和会话回来了"]
        P06 -- "总量没变，能不能少算" --> P07
        P07 -- "仍要等整段算完" --> P08
    end
    subgraph S4["四、组织成服务：一群请求，几个模型（09–10）"]
        direction LR
        P09["<b>09 serving 形态</b><br/>• 要几张卡，谁先算<br/>• 时长事先知道，能拒绝"]
        P10["<b>10 全模态服务</b><br/>• 一个请求经过几个模型<br/>• 边产边传，随时打断"]
        P09 -- "服务里不止一个模型" --> P10
    end
    subgraph S5["五、选引擎，定配置，上线（11–12）"]
        direction LR
        P11["<b>11 三个引擎的对照</b><br/>• 同一个请求走三条路<br/>• 先查模型支持，再看场景"]
        P12["<b>12 配置、评测与排障</b><br/>• 按什么顺序定配置<br/>• 画质怎样测，坏了先查哪"]
        P11 -- "引擎定了，参数怎样定" --> P12
    end
    S1 -- "账算清了，从最便宜的办法开始" --> S2
    S2 -- "视频 4 步也要一分钟" --> S3
    S3 -- "单个请求讲完，来的是一群请求" --> S4
    S4 -- "由哪个引擎来做" --> S5
    classDef a fill:#f5f5f5,stroke:#616161
    classDef b fill:#eff9f4,stroke:#4b9477
    classDef c fill:#eef5ff,stroke:#5880b4
    classDef d fill:#fff8e1,stroke:#f9a825
    classDef e fill:#f3e5f5,stroke:#7b1fa2
    class P01,P02 a
    class P03,P04,P05 b
    class P06,P07,P08 c
    class P09,P10 d
    class P11,P12 e
```

**说明**：

- **第一段**：01 用读者熟悉的 LLM 服务做台阶，看图片进来以后多了什么；02 换成生成，建立后面每一篇都要用的账；
- **第二段**：三篇的代价依次变大。03 大多不改模型的公式，04 会让画面变一点，05 要换一个模型；
- **第三段**：图像到第二段基本够用。视频一次前向有 75,600 个 token，单靠一张卡、少几步还不够，这一段就是为它准备的，06 对大图也有用；
- **第四段**：前面都在让一个请求更快，这一段看一群请求怎样排队，一个请求怎样穿过几个模型；
- **第五段**：把机制落到具体的引擎和配置上。

### 后一篇会改变前一篇的结论

各篇的办法不能简单相乘。有三处会让前面的结论失效，读的时候要带着：

| 到了这里 | 什么变了 | 前面哪些不再成立 |
|---|---|---|
| [05 少步模型](/few-step-diffusion-models-after-distillation.html) | 相邻两步不再相似，也不再做 CFG | 04 的缓存、06 的 PipeFusion 和 CFG 并行 |
| [07 视频的稀疏 attention](/video-diffusion-long-sequence-attention-and-sparsity.html) | attention 从两成变成七成 | 03 里各种优化的排序：图像先看编译，视频先看 attention |
| [08 自回归视频](/autoregressive-video-generation-kv-cache-and-sessions.html) | 有了「历史」，时长由用户决定 | 02 的「没有 KV cache」「请求一到就知道要多久」 |

Table: 会让前面结论失效的三处

## 一个公式，两个例子

生成类的十一篇共用一个公式。一次生成的时间是：

$$
t = \underbrace{t_\text{文本编码}}_{\text{一次}} + \underbrace{T}_{\text{步数}} \times \underbrace{g}_{\text{CFG：1 或 2}} \times \frac{\overbrace{2 P_\text{tok} N}^{\text{线性层}} + \overbrace{4 L N^2 d}^{\text{attention}}}{\text{峰值算力} \times \text{MFU} \times \text{卡数} \times \text{并行效率}} + \underbrace{t_\text{VAE 解码}}_{\text{一次}}
$$

$$N$$ 是 token 数，$$P_\text{tok}$$ 是一个 token 经过的参数量，$$L$$ 是层数，$$d$$ 是隐藏维度，MFU 是实际用上的算力占峰值的比例。每一篇改其中一项：

| 篇 | 改哪一项 | 典型的幅度 |
|---|---|---|
| 03 单卡执行 | MFU；量化改峰值算力 | 编译 1.56 倍；FP8 再快三到四成 |
| 04 跨步冗余 | 真正计算的步数 | 图像 1.75 倍，视频 2–3 倍 |
| 05 少步模型 | $$T$$ 和 $$g$$ | FLUX 1/7，Wan2.2 1/20 |
| 06 多卡并行 | 卡数 × 并行效率 | FLUX 4 卡 2.63 倍，Wan2.2 8 卡 6.7 倍 |
| 07 稀疏 attention | attention 那一项 | 只算三成，整段 1.55 倍 |
| 08 自回归视频 | $$N^2$$ 变成按段增长 | 首帧 103 秒变成 0.69 秒 |

Table: 每一篇改公式里的哪一项

贯穿全系列的是两个例子，都在 H100 上：

| | 图像：FLUX.1-dev，1024²，28 步 | 视频：Wan2.2-A14B，720p、81 帧，40 步带 CFG |
|---|---|---|
| token 数 | 4,608 | 75,600 |
| attention 占计算 | 20% | 72% |
| 去噪的总计算量 | 2.1 PFLOPs | 520 PFLOPs |
| 三段权重合计 | 31.5 GiB | 64.4 GiB |
| VAE 解码不分块的峰值 | 2 GiB | 107 GiB |
| 不优化 | 6.71 秒 | — |
| 换后端、编译之后 | 约 3.9 秒 | 1041.5 秒（官方，单卡） |
| 单卡再加低精度和缓存 | 约 1.9 秒 | 约 400 秒 |
| 换 4 步模型 | 0.79 秒 | 约 65 秒 |

Table: 两个贯穿全系列的例子（6.71 秒和 1041.5 秒是公开实测，其余时间是推算）

理解类的例子是 Qwen3-VL-8B，全模态的例子是 Qwen3-Omni，分别在 01 和 10 里介绍。

## 章节结构与分章导读

### 第一段：先算账

**01 [《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)**

> **一张图相当于多少个文本 token？多图和视频让首 token 等多久，KV 占多少？什么时候值得把编码器单独部署？[^q1]**

系列里唯一讲理解类的一篇。算清编码、prefill、KV 各多出多少，再看四层缓存和编码器单独部署各省哪一段，最后换成混合注意力模型检查一遍。引擎的源码细节在[《请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html)。

**02 [《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)**

> **画一张 1024² 的图，要算多少、占多少显存、花几秒？换成 5 秒视频，哪一项涨得最多？[^q2]**

从噪声怎样一步步变成图讲起，然后记三本账：要算多少，放不放得下，要几秒。后面每一篇都回到这三本账上。配套脚本 `diffusion_ledger.py` 可以算任意模型和分辨率。

### 第二段：一张卡上怎样变快

**03 [《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)**

> **24 GB 的 4090 放得下 FLUX 吗？编译、FA3、FP8、INT4 依次加上，各快多少，哪一步开始图不一样了？[^q3]**

先讲放得下：三段轮流上卡，解码切块。再讲算得快：换 attention 后端、编译、量化。中间一章讲怎样判断图变了没有、变差了没有，后面几篇都要用。

**04 [《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)**

> **28 步里有多少步可以不算？图会变多少？为什么 4 步模型一步都省不下来？[^q4]**

以 TeaCache 为例，把「看信号、累积、到阈值就全算」走一遍，再看其他方法换了哪一环。最后讲和 CFG、双专家、多卡一起用时要注意什么。

**05 [《少步模型》](/few-step-diffusion-models-after-distillation.html)**

> **28 步变成 4 步，为什么只快 6 倍不是 7 倍？前面的优化还剩哪些？要不要合批？[^q5]**

蒸馏怎样让网络直接猜终点，时间账怎样变，再把前面的优化逐项复核一遍。最后讲实时画面的 StreamDiffusion。

### 第三段：一次前向太大怎么办

**06 [《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)**

> **4 张卡怎样切一次生成？每种切法要传多少？慢网络、跨机器、少步模型时怎样选？[^q6]**

CFG、token、权重、层，四种切法各讲一遍，再看权重分片和并行 VAE，最后用九种切法的实测对照。

**07 [《视频的稀疏 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)**

> **视频的 attention 为什么占七成？只算三成，整段能快几倍？少步模型还能用吗？[^q7]**

哪些 token 可以不看，GPU 怎样才能真的跳过它们，没动的那部分怎样限制了总的收益。

**08 [《自回归视频》](/autoregressive-video-generation-kv-cache-and-sessions.html)**

> **怎样让视频边算边放？KV cache 要多大，一直生成下去怎么办？一张卡能带几个人？[^q8]**

把整段一起去噪改成一段一段生成，KV cache、滚动窗口、会话粘性这些 LLM 的机制重新出现。

### 第四段：组织成服务

**09 [《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)**

> **每秒 100 张图要多少张卡？合批有没有用？怎样保证不超时？视频为什么要做成异步任务？[^q9]**

从「时长事先能算」这一点推出一整套做法：算卡数、短的先做、会超时就不收、三段分离、提前扩容。

**10 [《全模态服务》](/omni-modality-serving-stages-and-streaming.html)**

> **语音对话要经过三个模型，怎样半秒内出声又不断？各段配几张卡？被打断时历史里留什么？[^q10]**

三类计算方式怎样拆成 stage，stage 之间传什么，怎样边产边传，怎样按最慢的一段配卡。

### 第五段：选引擎，上线

**11 [《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)**

> **同一个请求在 SGLang、vLLM-Omni、xDiT 里各走哪条路？新模型出来，哪一家跟得快？怎样选？[^q11]**

一个 FLUX 请求在三家各走一遍，看进程、排队、模型代码放在哪，再给出选型的步骤。

**12 [《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)**

> **p99 变长、图片出伪影、半夜显存溢出，各先查什么？配置按什么顺序定？[^q12]**

三个算例把前面的机制串成一次完整的推导；性能和画质怎样测才不会误判；十三种故障和要提前采的数据。

**13 [《系列总结与通关自测》](/diffusion-inference-infra-series-recap-and-self-test.html)**

不讲新内容。把十二篇压成一张表，串起几条贯穿的线索，再用计算题、综合题和面试题检查能不能连起来用。

## 动手与源码阅读

配套脚本只有一个：[`ai-learning-labs`](https://github.com/arganzheng/ai-learning-labs) 的 `diffusion-inference-infra/diffusion_ledger.py`，输入模型、分辨率、步数和硬件，输出三段的计算量、显存和时间。其余要量的东西都得在真实的 GPU 上跑，各篇末尾的「落地顺序」给了步骤。有卡的话，建议按这个顺序做：

| 篇 | 动手做什么 | 要量出什么 |
|---|---|---|
| 01 | 同一个 VLM 服务，发纯文本、1 张图、12 张图、1 段视频 | 首 token 时间<br/>其他请求的 token 间隔 |
| 02 | 用账本脚本算自己的模型 | 三段的计算量、显存、时间 |
| 03 | 固定 prompt 和 seed，依次打开编译、FA3、低精度 | 每步时间、显存峰值<br/>和基线图的 PSNR |
| 04 | 扫缓存阈值 | 跳了哪些步、快多少、哪里先坏 |
| 05 | 同一批 prompt 比较 dev 和 schnell | 三段时间的占比 |
| 06 | 2、4、8 张卡，换几种切法 | 每步时间、通信占比、卡秒 |
| 07 | 账本脚本扫帧数；在小模型上试一种稀疏 | attention 占比<br/>前几步全算与否的差别 |
| 08 | 跑一个 Self-Forcing 类的模型 | 每段时间、KV 占用 |
| 09 | 并发 1 到 16 压测图像接口 | 吞吐、p50、p99 |
| 10 | 跑通 Qwen3-Omni 的部署文件 | 第一声的时间、每段的耗时 |
| 11 | 同一个请求在两个引擎里各跑一次 | 每步时间线对到函数 |
| 12 | 搭一个面板，人为制造三种故障 | 能不能十分钟内定位 |

Table: 各篇的动手内容

读源码从这些目录开始，三个扩散引擎更细的入口在[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html#4-读源码从哪里进)：

| 项目 | 从哪里开始 |
|---|---|
| vLLM（理解类） | `vllm/multimodal/`、`vllm/v1/core/encoder_cache_manager.py`、`vllm/distributed/ec_transfer/` |
| SGLang（理解类） | `python/sglang/srt/` 下的 `managers/mm_utils.py`、`mem_cache/multimodal_cache.py`、`disaggregation/encoder/` |
| diffusers | `src/diffusers/` 下的 `pipelines/`、`models/transformers/`、`hooks/` |
| SGLang Diffusion | `python/sglang/multimodal_gen/runtime/` |
| vLLM-Omni | `vllm_omni/diffusion/`；多段编排在 `vllm_omni/engine/` |
| xDiT | `xfuser/` 下的 `core/`、`model_executor/` |

Table: 源码阅读的起点

## 前置要求与说明

### 前置要求

需要：

- **LLM 推理的基本机制**：prefill 和 decode、KV cache、连续批处理。[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)的[《Scheduler》](/scheduler-batch-and-fairness.html)、[《KV Cache》](/kv-cache-memory-core.html)、[《Multi-GPU》](/multi-gpu-scaling-strategies.html)三篇就够；
- **Transformer 一层要算多少**：见[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)；
- **用 diffusers 跑过一次文生图**，能读 Python 代码。

不需要：

- 扩散模型的数学。[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)会讲清要用到的几个词。想了解来由，看[《扩散模型（上）——DDPM》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)、[《扩散模型（下）》](/score-matching-flow-matching-and-classifier-free-guidance.html)和[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)；
- 用过 SGLang Diffusion、vLLM-Omni 或 xDiT；
- CUDA 编程。

### 版本与硬件基线

全系列统一用这一组版本：

| 项目 | 版本 | 用在哪 |
|---|---|---|
| vLLM | v0.35.0（2026-12-07） | 理解类的主线 |
| SGLang | v1.0.1（2026-12-18） | 理解类的对照；SGLang Diffusion |
| vLLM-Omni | v0.34.0（2026-11-21） | 扩散、全模态 |
| diffusers | v0.44.0（2026-12-29） | 三个引擎共同的底座 |
| xDiT | 0.8.0（2026-11-13） | 并行方法 |

Table: 版本基线

- **硬件**：默认 H100 SXM，80 GB，bf16 峰值 989 TFLOPS；单卡的例子另用 RTX 4090，24 GB，165 TFLOPS；
- **数字的来源**：时间分三种，公开实测、按公式推算、在实测上再推算，文中逐处写明。没有专门跑实验去复现。换了版本和机器会不同，用来判断量级和比例，不要当成承诺；
- **为什么没有只选一个引擎**：LLM 推理有 vLLM 这样的事实标准，扩散推理还没有。所以正文以机制为主，引擎的参数放在各篇靠后的对照表里，完整的对照在 11。

## 最终目标

读完以后，遇到下面这些问题，应该能说出答案的方向，并知道回哪一篇查：

| 问题 | 去哪一篇 |
|---|---|
| 带图请求的首 token 为什么慢，该限分辨率还是拆编码器？ | [01 理解类负载](/vlm-inference-what-an-image-costs-in-llm-serving.html) |
| 这个模型在这张卡上放不放得下，要几秒？ | [02 负载画像](/diffusion-inference-workload-anatomy-and-cost-ledger.html) |
| 单卡还能快多少，哪些优化会改变画面？ | [03 单卡执行](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) |
| 缓存阈值开到多大？ | [04 跨步冗余](/timestep-redundancy-caching-and-step-skipping.html) |
| 要不要换成 4 步模型，换了要改哪些配置？ | [05 少步模型](/few-step-diffusion-models-after-distillation.html) |
| 加卡怎样切，加到几张不划算？ | [06 多卡并行](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html) |
| 视频的 attention 值不值得稀疏？ | [07 视频的稀疏 attention](/video-diffusion-long-sequence-attention-and-sparsity.html) |
| 怎样做实时、可交互的视频？ | [08 自回归视频](/autoregressive-video-generation-kv-cache-and-sessions.html) |
| 要多少张卡，怎样排队，每张图多少钱？ | [09 serving 形态](/diffusion-serving-shapes-batching-disaggregation-and-cost.html) |
| 语音、画图、理解混在一个服务里怎样部署？ | [10 全模态服务](/omni-modality-serving-stages-and-streaming.html) |
| 选哪个引擎？ | [11 三个引擎的对照](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html) |
| 出了伪影、变慢、显存溢出，先查什么？ | [12 配置、评测与排障](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) |

Table: 十二个问题和它们所在的篇

本系列和[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)合起来，是推理这条主线的两半：一半瓶颈在读显存，一半瓶颈在算力。

[^q0]: 理解类和纯文本用的是同一套系统，多出来的是图片：12 张 1024² 图变成 12,288 个 token，先编码再 prefill，所以首 token 前要 649 毫秒，纯文本 1000 个 token 是 32 毫秒。系统要补的是限制图片大小、缓存编码结果，必要时把编码器单独部署。生成类是另一种负载：LLM 每写一个 token 都要把权重读一遍，时间花在读显存上；扩散模型每步把整张图的几千个 token 一起算，时间花在计算上，GPU 的算力用得满，所以算量多 150 倍，时间却差不多。视频的 token 是图像的 16 倍，attention 按平方涨，又是 40 步、每步两次前向，单卡就要 17 分钟。因此生成类的系统围绕「少算」和「算得满」来设计：编译、量化、跳步、换少步模型、多卡切一个请求；时长事先能算，调度就用排队和准入，而不是连续批处理。
[^q1]: 以 Qwen3-VL-8B 为例，编码一张 1024² 图约 13 ms，相当于 417 个文本 token，图自己还占 1,024 个。12 张图首 token 前 649 ms，KV 1.7 GiB；1 分钟视频 574 ms，1.6 GiB。请求里图多，或者不能接受正在输出的请求被编码卡住时，才值得单独部署。详见[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)。
[^q2]: FLUX.1-dev 每步 74.3 TFLOPs，28 步 2.08 PFLOPs；三段权重 31.5 GiB；H100 按 MFU 0.45 是 4.8 秒，其中去噪占 97%。换成 Wan2.2 的 5 秒 720p，token 从 4,608 变成 75,600，attention 涨约 316 倍，占比从 20% 到 72%。详见[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)。
[^q3]: 放得下：三段轮流上卡，峰值 22.5 GiB；量化到 INT4 后 DiT 只有 6.1 GiB，可以全部常驻。H100 上编译让 6.71 秒变成 4.30 秒，加 FA3 约 3.9 秒，加 FP8 约 2.8 秒；4090 上 INT4 是 6.1 秒。从换后端、编译开始，图就会有舍入差别，但不等于变差；真正要评画质的是降精度。详见[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)。
[^q4]: TeaCache 阈值 0.4 时约 12 步可以复用，快 1.75 倍。约 2 倍加速时 PSNR 在 20 dB 左右，已经是细节不同的另一张图，总体画质通常变化不大，文字和细纹理先坏。4 步模型每一步变化都大，前几步又固定要全算，所以一步都省不下来。详见[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)。
[^q5]: 去噪正好是 1/7，但文本编码和 VAE 的 0.12 秒不变，4.80 秒变成 0.79 秒。只管一次前向的优化都还有用；跨步缓存、PipeFusion、CFG 并行失效。合批看图多大：1024² 只快 3%，512² 快 2 倍。详见[《少步模型》](/few-step-diffusion-models-after-distillation.html)。
[^q6]: 有 CFG 就先 CFG 并行 2，再序列并行 2，同类视频模型实测快 3.51 倍。Ulysses 每层每卡传 $$4\frac{p-1}{p^2}Nd$$ 个数，视频上通信只占约 2%。慢网络先试 CFG 并行和 2 卡张量并行；跨机器用 Ring 或多副本；少步模型只剩序列并行、张量并行和多副本。详见[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)。
[^q7]: attention 随 token 数的平方涨，超过约 $$6d$$ 个 token 就成为大头，Wan 720p 有 75,600 个。只算三成，每步快 2.03 倍，前 30% 的步还要全算，整段 1.55 倍。少步模型只能用和蒸馏一起训练出来的稀疏。详见[《视频的稀疏 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)。
[^q8]: 一次生成一小段，前面的段当前文。Self-Forcing 480p 的窗口是 6 GB，满了就丢最老的一段，显存和每段时间都不再涨。首帧 0.69 秒。生成一段要 0.706 秒，播放 0.75 秒，所以一张 H100 只能带一个人。详见[《自回归视频》](/autoregressive-video-generation-kv-cache-and-sessions.html)。
[^q9]: 卡数 = 每秒请求数 × 每张图的卡秒：不优化 671 张，编译 430，再加 FA3 和 FP8 约 280，换 4 步模型 79。大图合批没用。不超时靠准入，预计会超时的就拒绝或减步数。视频几分钟才完成，连接挂不住，所以做成异步任务。详见[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)。
[^q10]: 做一块交一块，第一声从 6.46 秒降到 0.52 秒；第一块能播的时间不短于第二块的生成时间，就不会断。配卡看最慢的一段，让能合批的一段合批。被打断时只留用户听到的部分。详见[《全模态服务》](/omni-modality-serving-stages-and-streaming.html)。
[^q11]: SGLang 沿用 LLM 服务的结构，HTTP 进程加每卡一个 worker；vLLM-Omni 由 API 进程里的总管编排，扩散是其中一段；xDiT 没有服务层，`torchrun` 每卡跑同一份程序。xDiT 继承 diffusers 的模型，跟得最快。选型先查目标模型支持哪些功能，再看场景，最后自己压测。详见[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)。
[^q12]: p99 变长先看慢请求是不是没预热过的形状，再看排队；伪影先关缓存重跑，再换回 bf16；显存溢出先看是不是在 VAE 解码。配置先算账，再做单卡上不改公式的优化，然后一项项加会改画面的，还不够才加卡或换少步模型。详见[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)。
