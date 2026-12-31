---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（13）：系列总结与通关自测"
subtitle: "Multimodal and Generative Model Inference: Series Recap and Final Self-Test"
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Inference, SGLang, vLLM, xDiT, AI, AI-Infra]
catalog: true
date: 2026-08-07 20:00:00
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文引用的是 SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

十二篇正文回答了两个问题：**图片作为输入时，LLM 服务多花了什么；图片和视频作为输出时，推理系统为什么要另做一套，该怎样做**。本文不讲新内容，只做三件事：

1. 每篇压成一段结论、几个数字和一个常见误解；
2. 把散在各篇里的线索串起来；
3. 给一套自测。各篇末尾的自测检验这一篇读懂了没有，这里检验十二篇能不能连起来用。

> **读完这十二篇，应该能回答哪些问题？[^q0] 哪些数字要能脱口而出？[^q1] 怎样判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

下图和[总纲的主线图](/diffusion-model-inference-infrastructure.html#系列的整体主线)是同样的五段，方框里换成了每篇的结论：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：全系列的五段主线，每个方框是那一篇的结论
flowchart TB
    subgraph S1["一、先算账：图片让推理多花了什么（01–02）"]
        direction LR
        P01["<b>01 理解类负载</b><br/>• 编码只占四分之一<br/>• 贵在图片 token 的 prefill 和 KV"]
        P02["<b>02 负载画像</b><br/>• 一个请求就能占满算力<br/>• 图像算线性层，视频算 attention"]
        P01 --> P02
    end
    subgraph S2["二、一张卡上怎样变快：每步更快，步数更少（03–05）"]
        direction LR
        P03["<b>03 单卡执行</b><br/>• 三段轮流上卡就放得下<br/>• 编译收益最大，不改公式"]
        P04["<b>04 跨步冗余</b><br/>• 中段的步可以不算<br/>• 图像 1.75 倍，视频 2–3 倍"]
        P05["<b>05 少步模型</b><br/>• 收益最大，FLUX 快 6 倍<br/>• 代价是换了一个模型"]
        P03 --> P04 --> P05
    end
    subgraph S3["三、一次前向太大怎么办：分开算、少算、分段算（06–08）"]
        direction LR
        P06["<b>06 多卡并行</b><br/>• 切 token，不切权重<br/>• 延迟降了，每张图更贵"]
        P07["<b>07 视频的稀疏 attention</b><br/>• 只能整块跳<br/>• 没动的部分决定上限"]
        P08["<b>08 自回归视频</b><br/>• 首帧从 103 秒到 0.69 秒<br/>• 有了历史，KV cache 就回来了"]
        P06 --> P07 --> P08
    end
    subgraph S4["四、组织成服务：一群请求，几个模型（09–10）"]
        direction LR
        P09["<b>09 serving 形态</b><br/>• 卡数 = 请求数 × 卡秒<br/>• 会超时的，一开始就不收"]
        P10["<b>10 全模态服务</b><br/>• 做一块交一块，出声快 12 倍<br/>• 按最慢的一段配卡"]
        P09 --> P10
    end
    subgraph S5["五、选引擎，定配置，上线（11–12）"]
        direction LR
        P11["<b>11 三个引擎的对照</b><br/>• 先查模型支持，再看场景<br/>• 性能自己压测"]
        P12["<b>12 配置、评测与排障</b><br/>• 不改画面的先做<br/>• 像不像，和好不好，分开测"]
        P11 --> P12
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

全系列可以归成一句话：**先放得下，再算得快；瓶颈在算力，所以办法只有两类，少算，或者把 GPU 用满。**

### 1. 十二篇各回答什么

| 篇 | 回答的问题 | 一句话结论 |
|---|---|---|
| [01 理解类负载](/vlm-inference-what-an-image-costs-in-llm-serving.html) | 一张图让 LLM 服务多花多少？ | 多一次编码，再加上千个图片 token；贵的是后者 |
| [02 负载画像](/diffusion-inference-workload-anatomy-and-cost-ledger.html) | 画一张图要算多少、放不放得下、要几秒？ | 计算几乎全在去噪；一个请求就把算力占满 |
| [03 单卡执行](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) | 24 GB 放得下吗，单卡还能快多少？ | 三段轮流上卡；先编译，再降精度 |
| [04 跨步冗余](/timestep-redundancy-caching-and-step-skipping.html) | 哪些步可以不算？ | 中段相邻两步几乎一样，复用残差；少步模型不能用 |
| [05 少步模型](/few-step-diffusion-models-after-distillation.html) | 28 步变 4 步，系统怎样变？ | 靠步数多、靠 CFG 的优化失效，文本编码和 VAE 变显眼 |
| [06 多卡并行](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html) | 一次生成怎样分给几张卡？ | 有 CFG 先切 CFG，再切 token；只为延迟，不为省钱 |
| [07 视频的稀疏 attention](/video-diffusion-long-sequence-attention-and-sparsity.html) | 视频的 attention 能不能少算？ | 能，但只能整块跳，前几步还要全算；整段约 1.5 倍 |
| [08 自回归视频](/autoregressive-video-generation-kv-cache-and-sessions.html) | 怎样边算边放？ | 一段一段生成，用 KV cache 记住前面；服务从任务变成会话 |
| [09 serving 形态](/diffusion-serving-shapes-batching-disaggregation-and-cost.html) | 要几张卡，怎样不超时？ | 时长事先能算，所以能算卡数、能排序、能拒绝 |
| [10 全模态服务](/omni-modality-serving-stages-and-streaming.html) | 一个请求经过几个模型，怎样部署？ | 按计算方式分段，边产边传，按最慢的一段配卡 |
| [11 三个引擎的对照](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html) | 选哪个引擎？ | 先查模型支持表，再看场景，最后压测 |
| [12 配置、评测与排障](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) | 配置怎样定，坏了先查什么？ | 八步推导；两类改动用两套画质标准 |

Table: 十二篇各回答的问题与结论

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：每篇一段结论、三条必记、一个常见误解 |
| 三 | 贯穿全系列的五条线索，和一张按寿命排的对象总表 |
| 四 | 常见误区：跨篇的、会影响决策的 |
| 五 | 通关自测：判断与计算 10 题、跨篇综合 5 题、面试题 8 题、掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

没有特别说明时，数字来自两个例子，都在 H100 上：FLUX.1-dev 1024² 28 步，Wan2.2-A14B 720p 81 帧 40 步。

**第一段：先算账（01–02）**

### 1. 第一篇：理解类负载

VLM 是在 LLM 前面多了一次图片编码。编码只跑一次，大约占首 token 前计算的四分之一；其余是图片 token 在 LLM 里的 prefill，它们的 KV 还要一直占到请求结束。减账有两种办法：缓存编码结果和 KV，或者把编码器放到别的卡上并行算。

- **一张 1024² 图**：Qwen3-VL-8B 编码 13 ms，相当于 417 个文本 token，自己再占 1,024 个。
- **12 张图**：首 token 前 649 ms，KV 1.7 GiB，一张卡能同时放的请求从 243 个降到 28 个。
- **编码器单独部署**：12 张图的首 token 从 649 降到 572 ms；单张小图不值得，一次传输就抵消了。

**常见误解**：「VLM 慢是因为视觉编码器重」。大头是图片 token 的 prefill，所以最有效的办法是限制分辨率和张数。

### 2. 第二篇：负载画像

一次生成分三段：文本编码一次，去噪几十步，VAE 解码一次。每一步都把整张图的全部 token 重算一遍，计算多、读权重少，一个请求就能占满算力。所以合批不涨吞吐，量化不是因为少读字节而变快，多卡也不是为了装下权重。

- **每步的计算**：$$2 P_\text{tok} N + 4 L N^2 d$$。FLUX 74.3 T，attention 占 20%；Wan 一次前向 6.5 P，占 72%。
- **显存**：FLUX 三段权重 31.5 GiB；Wan 64.4 GiB，不分块解码要 107 GiB。
- **和 LLM 比**：计算量是 7B 模型写 1000 个 token 的 150 倍，时间是 0.8 倍。

**常见误解**：「FLOPs 按参数量算」。FLUX 有 11.9B 参数，一个 token 只经过其中 6.45B。20B 的 Qwen-Image 和 12B 的 FLUX，一次前向几乎一样多。

**第二段：一张卡上怎样变快（03–05）**

### 3. 第三篇：单卡执行

先放得下：三段不必同时在卡上，解码可以切块。再算得快：换 attention 后端，把小算子编译到一起，再把线性层换到更快的低精度计算单元。只有 offload 完全不改结果，其余都会让图有些不同，但不等于变差。

- **FLUX，H100**：6.71 → 编译 4.30 → FA3 约 3.9 → FP8 约 2.8 秒。
- **FLUX，4090**：bf16 加 offload 至少 19.7 秒，INT4 是 6.1 秒，DiT 权重从 22.2 降到 6.1 GiB。
- **逐层 offload 看一层算多久、搬多久**：Wan 730 ms 对 29 ms，免费；FLUX 在 H100 上慢 6 倍。

**常见误解**：「权重减半，时间就减半」。瓶颈不在读显存。INT4 在 4090 上快 3 倍，是因为它有 INT4 计算单元；H100 没有，只省显存。

### 4. 第四篇：跨步冗余

去噪的中段，相邻两步的结果几乎一样，可以用上一次的残差代替这一步的计算。各种方法的骨架相同：用一个便宜的信号估计变化，累积到阈值就重新算一次。差别只在用什么信号。

- **能快多少**：总步数 ÷ 真正算的步数。FLUX 28 步算 16 步，1.75 倍；视频 2–3 倍。
- **图变多少**：约 2 倍加速时，TeaCache 20 dB，SeaCache 27 dB。多半是细节不同的另一张图。
- **一起用时**：CFG 的两路、Wan2.2 的两个专家各要一份状态；多卡要一起决定跳不跳。

**常见误解**：「缓存是无损的」。它相当于自动挑步数。文字和细纹理先坏，要看最差的 10%，不能只看平均。

### 5. 第五篇：少步模型

蒸馏教网络直接猜终点，28 步变成 4 步，CFG 也一起去掉。这是最大的一项加速，代价是换了一个模型，画质要重新评测。只管一次前向的优化照旧；靠相邻步相似、靠 CFG 的都失效。

- **FLUX**：4.80 秒变成 0.79 秒。去噪是 1/7，文本编码和 VAE 不变，占比从 3% 升到 16%。
- **Wan2.2**：80 次前向变成 4 次，是 1/20；单卡约 65 秒。
- **合批看图多大，不看步数**：512² 快 2 倍，1024² 只快 3%。

**常见误解**：「少步模型一定要开 CUDA graph」。只有 GPU 在等 CPU 时才有用，先看时间线。

**第三段：一次前向太大怎么办（06–08）**

### 6. 第六篇：多卡并行

只要吞吐，就一张卡跑一个请求。要延迟，才把一个请求切开。有 CFG 先把两次前向放到两组卡，每步只传一次；再把 token 分给几张卡，只有 attention 前后要交换数据。切权重传得最多，主要用来省显存。

- **FLUX**：4 卡 1.63 秒，2.63 倍；Ulysses 每步每卡传 1.2 GB。
- **Wan2.2**：8 卡 155 秒，6.7 倍。token 越多，通信占比越小：图像约 10%，视频约 2%。
- **代价看卡秒**：FLUX 单卡 4.30，4 卡 6.52。

**常见误解**：「多卡切请求能少买几张卡」。正好相反，每张图更贵，总卡数会涨。

### 7. 第七篇：视频的稀疏 attention

token 数超过约 $$6d$$，attention 就成为大头。稀疏的难处不在挑哪些不算，而在让 GPU 真的跳过：只能整块跳，所以要重排 token，还要有专门的 kernel。

- **Wan 720p 81 帧**：75,600 个 token。帧数从 17 到 129，每步 21 倍。
- **端到端**：attention 只算三成，每步快 2.03 倍；前 30% 的步全算，整段 1.55 倍。
- **kernel 决定一切**：同样 90% 稀疏，有的反而变慢（0.86 倍），有的快 10 倍。

**常见误解**：「先算出分数，再把小的置零」。一层的分数矩阵要 425 GiB，根本存不下，更谈不上省时间。

### 8. 第八篇：自回归视频

普通的视频模型，每一帧都要看后面的帧，必须整段算完。改成一段一段生成，前面的段算完就不再变，它的 K、V 可以存下来。于是 KV cache、滚动窗口、会话粘性、说不准的时长，这些 LLM 的特点都回来了。

- **首帧**：103 秒变成 0.69 秒；5 秒视频的总计算量是双向模型的 3.5%。
- **KV cache**：Self-Forcing 每个 token 184 KB，一段 0.86 GB，窗口 6 GB。
- **一张 H100 带一个会话**：生成一段要 0.706 秒，播放 0.75 秒。

**常见误解**：「画面越来越差，把窗口加大就好」。原因是模型把自己有误差的输出当前文，要靠训练时就这样跑来缓解。

**第四段：组织成服务（09–10）**

### 9. 第九篇：serving 形态

请求一到就知道要跑多久，整个服务层都建立在这一点上：能算卡数，能让短的先做，能把注定超时的请求拒绝掉，能提前扩容。

- **卡数 = 每秒请求数 × 每张图的卡秒**：每秒 100 张，不优化 671 张，编译 430 张，再加 FA3 和 FP8 约 280 张，schnell 79 张；4 卡切一张图要 652 张。
- **池子越大，排队越短**：都跑到 90%，1 张卡的 p99 排队 81 秒，64 张卡 1 秒。
- **准入**：流量多 25% 时，按时完成的请求从 214 个变成 1384 个；先减步数再拒绝，1545 个。

**常见误解**：「并发上去吞吐不涨，是引擎有问题」。大图就是这样，加副本或换少步模型，不要调大 batch。

### 10. 第十篇：全模态服务

一个请求可能经过几个模型，按计算方式分三类：逐个 token 生成的、一步步去噪的、一次算完的。三类要用不同的调度，所以各自成一段。前一段做出一块，就交给后一段。

- **语音对话**：Qwen3-Omni 的第一声从 6.46 秒到 0.52 秒，总时间只少 6%。
- **不断的条件**：第一块能播的时间，不短于第二块的生成时间。
- **配卡看最慢的一段**：GLM-Image 一张卡先后跑是 59 卡秒，各配一张反而是 68，让推理段合批、按 1:9 配是 38。

**常见误解**：「拆开部署就更省」。各配一张卡时，快的那张大部分时间在等。省是因为拆开以后能合批、能分别加卡。

**第五段：选引擎，定配置，上线（11–12）**

### 11. 第十一篇：三个引擎的对照

SGLang Diffusion 把扩散放进 LLM 服务的结构，每张卡一个 worker，rank 0 排队。vLLM-Omni 把扩散当作多段流水线里的一段，由 API 进程里的总管编排。xDiT 只做并行，没有服务层。前两家都把模型重写了一遍，换来单卡性能；xDiT 直接用 diffusers 的模型，跟得最快。

- **先查支持表**：同一个功能，不是每个模型都能用。例如 vLLM-Omni v0.34.0 的 FLUX.1-dev 没有序列并行。
- **场景**：对外服务选 SGLang 或 vLLM-Omni；多段模型和语音选 vLLM-Omni；实时视频选 SGLang；离线多卡选 xDiT。
- **NVIDIA 以外的硬件**：Mac 选 SGLang；AMD、Intel、昇腾两个服务引擎都有平台层，按目标模型查。

**常见误解**：「三个里挑最快的」。它们不是同一类东西，先看缺不缺你要的功能。

### 12. 第十二篇：配置、评测与排障

配置按代价从小到大推：算账 → 单卡 → 降精度 → 少算 → 加卡 → 少步 → 服务 → 监控。画质分两类测：不该改变画面的改动，和原图比；本来就会改变画面的，看总体指标、最差的一批和人工盲评。

- **每秒 100 张、p99 3 秒**：单卡做到约 1.9 秒，要 211 张卡。
- **Wan2.2，2 分钟内返回**：8 卡全部优化约 480 卡秒，单卡 4 步约 65 卡秒。先评测 4 步的画质。
- **只改舍入，PSNR 也能低到 18.8–34.5 dB**；INT4 只有 21 dB，画质基本没掉。

**常见误解**：「GPU 利用率 100%，说明跑满了」。它只说明一直有 kernel 在跑。不优化时利用率也接近 100%，算力只用了 31%。

## 三、贯穿全系列的几条线

### 1. 瓶颈在算力

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的一个数，是所有「和 LLM 相反」的根：每读 1 字节权重，FLUX 做约 3,100 次运算，LLM 逐个生成时只做 1 次左右，H100 的分界是 295。

| 在哪一篇 | 推出什么 |
|---|---|
| 03 单卡执行 | 量化变快靠的是计算单元，不是少读字节 |
| 06 多卡并行 | 切 token，不切权重；只要吞吐就一卡一个请求 |
| 09 serving 形态 | 大图合批没用；优化一秒，就少一秒的卡 |
| 12 配置、评测与排障 | 判断忙不忙要看 MFU，不能看 GPU 利用率 |

Table: 从「瓶颈在算力」推出的结论

它有两个边界。图小的时候，一个请求填不满 GPU，合批又有用了（[《少步模型》](/few-step-diffusion-models-after-distillation.html)）。放不下的时候，切权重又成了首选。

### 2. 相邻两步很像

| 在哪一篇 | 怎样用它 |
|---|---|
| 04 跨步冗余 | 直接用上一次的残差，这一步不算 |
| 06 多卡并行 | PipeFusion 用上一步的 K、V，流水线不用等 |
| 07 视频的稀疏 attention | SVG2 用上一步的簇中心 |
| 05 少步模型 | **不再成立**：4 步里每一步都变化很大 |

Table: 利用相邻步相似的地方，和它失效的地方

换成少步模型时，只要问一句：这项优化是不是靠相邻步相似，或者靠 CFG？是，就关掉。

### 3. attention 占几成

图像 20%，视频 72%，把两边的优化顺序分开了：

| | 图像（FLUX） | 视频（Wan） |
|---|---|---|
| 单卡先做什么 | 编译，再量化线性层 | 换 attention 后端，再用 SageAttention |
| 稀疏 attention | 不值得 | 值得，先看有没有一起训练好的版本 |
| 多卡的效率 | 4 卡 66% | 8 卡 84% |
| 多卡是不是必须 | 不是 | 多步模型几乎是 |
| 显存的麻烦 | 权重 | VAE 解码和激活 |

Table: 图像与视频的优化顺序

### 4. 时长事先能算，和每张图多少卡秒

服务层的两个工具都来自账本：

- **时长**：形状、步数、CFG 定了，时间就定了。[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)用它排序、准入、扩容。所以能让时长保持可预测的做法更受欢迎：MagCache 跳哪几步是事先定的，Radial、STA 的稀疏度只看形状。到了自回归视频和语音对话，时长由用户决定，这个工具就失效了，改成按同时在线的人数配卡。
- **卡秒**：几张卡乘几秒。它把「更快」和「更便宜」分开。编译、量化、缓存、少步，两样都改善；多卡切一个请求，更快但更贵；三段分离，单个请求不变快，靠各段合适的配比省钱。

### 5. 画面变了，不等于变差

LLM 量化以后看困惑度，一个数就够。扩散要分两件事：**像不像原图**，用 PSNR、SSIM、LPIPS；**好不好**，用总体指标、最差的一批和人工盲评。

[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)解释了原因：几十步一环扣一环，开头一点舍入差别，也会让图走上另一条路。所以换卡数、升级版本，图都会变，这不是故障。[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)由此定了两套标准。用一条 PSNR 线去卡所有优化，会把好的拦下来，也会把坏的放过去。

### 6. 两个根，和它们的关系

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：全系列的两个根和它们推出的做法：瓶颈在算力、相邻步相似；少步模型和自回归视频各让一部分结论失效
flowchart TB
    CB["<b>瓶颈在算力（02）</b><br/>• 一个请求就占满"] --> NB["<b>大图合批没用（09）</b><br/>• 卡数 = 请求数 × 卡秒"]
    CB --> QP["<b>量化靠更快的计算单元（03）</b>"]
    CB --> SP["<b>多卡切 token（06）</b><br/>• 只为延迟"]
    SIM["<b>相邻两步很像（04）</b><br/>• 步数多时才成立"] --> CACHE["<b>跨步缓存（04）</b>"]
    SIM --> PF["<b>PipeFusion（06）</b>"]
    FEW["<b>少步模型（05）</b><br/>• 步数少，也没有 CFG"] -. "失效" .-> CACHE
    FEW -. "失效" .-> PF
    FEW -- "快到能边算边放" --> AR["<b>自回归视频（08）</b><br/>• 有了历史和会话"]
    AR -. "时长不再能事先算" .-> NB
    classDef root fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef turn fill:#fff0f0,stroke:#c0504d,color:#222
    class CB,SIM root
    class FEW,AR turn
```

### 7. 生成类的对象总表：各活多久

各篇都有一张「谁拿着、活多久」的表。合在一起，按寿命从短到长排：

| 对象 | 大小 | 谁拿着 | 活多久 | 在哪篇 |
|---|---|---|---|---|
| Q、K、V 和 MLP 的中间结果 | 峰值 FLUX 270 MiB，Wan 7–14 GiB | 这一次前向 | **一次前向** | 02 |
| attention 的分数矩阵 | Wan 一层 425 GiB | **不存在**，kernel 边算边丢 | — | 02、07 |
| 稀疏 attention 挑出的块 | 每个 head 几百个编号 | attention 后端 | 一次 attention 到一步 | 07 |
| PipeFusion 借用的旧 K、V | 每张卡只存自己那几层 | 流水线的每一段 | **一步** | 06 |
| 跨步缓存的残差和累积量 | FLUX 27 MiB，每路 CFG 一份 | 模型外面的 hook | **到下一次全算** | 04 |
| latent | 0.5 MiB | 去噪循环 | **整次生成**，每步更新 | 02 |
| 文本 embedding | 约 4 MiB | 去噪循环，也可以跨请求缓存 | 整次生成 | 02、09 |
| cross-attention 的文本 K、V | Wan 约 400 MiB | attention 层 | 整次生成；FLUX 一类没有 | 02 |
| 固定规则的稀疏掩码 | 350 KB | attention 后端 | 整次生成，同形状可以复用 | 07 |
| 请求参数、估算的时长 | 几个数 | 调度器 | 整个请求 | 09 |
| 自回归视频的 K、V | 6 GB | 会话 | **整个会话** | 08 |
| 三段的权重 | FLUX 31.5 GiB；Wan 64.4 GiB | worker | **常驻**，可以轮流上卡 | 02、03 |
| 编译结果、CUDA graph | — | worker，按形状 | 常驻，换形状要重来 | 03 |
| LoRA、ControlNet 的权重 | — | 加载器 | 直到被换出 | 09 |
| 基线图和当时的配置 | — | 对象存储 | 长期 | 12 |

Table: 生成类的十五样对象，按寿命排

**结论**：

1. **跨请求、又属于某个用户的大块状态，只有自回归视频的 K、V**。别的要么一次生成就丢，要么属于实例。所以普通的生成请求发给哪张卡都行，会话却必须粘住一张卡。
2. **步与步之间能复用的分两种**。文本 embedding、文本 K、V、固定掩码本来就不变，复用不影响结果；缓存的残差、旧的 K、V 是用旧值冒充新值，会改变画面。
3. **编译结果、稀疏掩码、估算的时长都由形状决定**。所以要把分辨率限制在几种之内，否则会同时遇到重新编译、掩码重建和时长估不准。
4. **每一步读一遍 22.2 GiB 的权重，只为更新 0.5 MiB 的 latent**，中间做 74 T 次运算。瓶颈在算力，就在这一行里。

> [!NOTE] Java 经验参照：纯函数就能缓存
>
> 去噪的一步像一个纯函数：同样的 latent、时间步和 prompt，得到同样的结果，不留状态。按 Java 的经验，纯函数最该缓存，`computeIfAbsent` 包一层就行。
>
> 这里却没有用，因为**键从不重复**：每一步的 latent 都是上一步刚算出来的新值。能用的只有把「键相等」放宽成「键足够接近」，这就是跨步缓存。`equals()` 命中是正确的，「差不多」命中是有误差的，所以它带着一个阈值，要用画质去换。

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| 视频 token 剪枝能省编码时间 | 剪枝在编码之后 | 省的是 prefill 和 KV | [01](/vlm-inference-what-an-image-costs-in-llm-serving.html) |
| 编码器单独部署总是更快 | 多一次传输 | 一个请求里图多，或者不能让 decode 等时才值得 | [01](/vlm-inference-what-an-image-costs-in-llm-serving.html) |
| VAE 只占 0.2% 的计算，不用管 | 它要存全分辨率的特征图 | 显存最容易在这里溢出；少步模型上时间占比也会到一到三成 | [02](/diffusion-inference-workload-anatomy-and-cost-ledger.html)、[05](/few-step-diffusion-models-after-distillation.html) |
| INT4 比 FP8 更快，都该用 INT4 | H100 没有 INT4 计算单元 | 4090 用 INT4，H100 用 FP8 | [03](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) |
| 逐层 offload 免费 | 要看一层算得久还是搬得久 | 视频免费，图像在 H100 上慢 6 倍 | [03](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) |
| 各篇的加速比可以相乘 | 每项只作用在一部分时间上，有的还互斥 | 回到公式里逐项算；SageAttention 和稀疏后端只能选一个 | [07](/video-diffusion-long-sequence-attention-and-sparsity.html)、[12](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) |
| 多卡默认用张量并行 | 每层都要传，传得最多 | 先 CFG，再切 token；显存不够或 2 卡跑图像时再试 | [06](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html) |
| 4 卡切一张图，成本不变 | 效率只有 66% | 卡秒从 4.30 涨到 6.52 | [06](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)、[09](/diffusion-serving-shapes-batching-disaggregation-and-cost.html) |
| 少步模型照搬原来的配置 | 缓存、CFG 并行、PipeFusion 都失效 | 关掉它们，权重常驻，重新测三段 | [05](/few-step-diffusion-models-after-distillation.html) |
| 扩散模型没有 KV cache | 自回归视频有 | 整段一起去噪的没有，一段一段生成的有 | [08](/autoregressive-video-generation-kv-cache-and-sessions.html) |
| 同一个 seed 一定得到同一张图 | 舍入差别会被放大 | 同一套配置才行；换卡数、版本、合批都会变 | [12](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) |
| PSNR 低于 30 dB 就不能上线 | 它只量像不像 | 本来就会改变画面的优化，看总体指标和盲评 | [03](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)、[12](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) |
| 用 FID 判断该不该开某项优化 | 它看的是一大批图的分布，看不出单张图的细节 | 能发现整体跑偏、多样性下降；细节靠最差的一批和盲评 | [12](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. Qwen3-VL-8B 一次请求带 6 张 2048² 的图和 200 个文本 token。一张图 4,096 个 token、编码 108 ms；prefill 每个 token 13.9 GFLOPs，attention 另加 $$2LN^2d$$（36 层，$$d = 4096$$）；H100 按 MFU 0.45。首 token 前要多久？KV 多大（每 token 144 KiB）？

   <details markdown="1">
   <summary>答案</summary>
   $$N = 6 \times 4096 + 200 = 24{,}776$$。编码 $$6 \times 108 = 648$$ ms。prefill 线性项 344 T，attention 项 $$2 \times 36 \times 24776^2 \times 4096 = 181$$ T，共 525 T，除以 445 T/s 约 1.18 s。合计约 1.83 秒，KV 约 3.4 GiB。先把图缩小：缩到 1024²，token 变成四分之一。
   </details>

2. Qwen-Image 1024²：$$N = 4608$$，$$d = 3072$$，60 层，$$P_\text{tok} = 6.8$$B，50 步带 CFG。一次前向多少 FLOPs，去噪一共多少？是 FLUX 的几倍？

   <details markdown="1">
   <summary>答案</summary>
   线性项 $$2 \times 6.8\text{B} \times 4608 = 62.7$$ T，attention $$4 \times 60 \times 4608^2 \times 3072 = 15.7$$ T，一次前向 78.3 T，和 FLUX 的 74.3 T 差不多。50 步、每步两次，共 7.8 P，是 FLUX 2.08 P 的 3.8 倍。差别全在步数和 CFG，不在参数量。
   </details>

3. Wan 14B 生成 480×832、81 帧，$$N = 32{,}760$$，$$d = 5120$$。attention 约占几成？用分界点 $$6d$$ 验证。

   <details markdown="1">
   <summary>答案</summary>
   占比 $$N / (N + 6d) = 32760 / (32760 + 30720) = 52\%$$，刚过分界点，所以线性层和 attention 几乎一样多。720p 的 token 是它的 2.3 倍，占比升到 72%。
   </details>

4. HunyuanVideo 129 帧，attention 占 87% 的时间。稀疏后 attention 自己快 3.5 倍，每步快几倍？免训练的方法还要让前 30% 的步全算，整段快几倍？

   <details markdown="1">
   <summary>答案</summary>
   每步 $$1 / (0.13 + 0.87 / 3.5) = 2.64$$ 倍。前 30% 不变，整段 $$1 / (0.3 + 0.7 / 2.64) = 1.77$$ 倍。attention 占比越高，稀疏越值得；同样条件下 Wan 只有 1.55 倍左右。
   </details>

5. 一个 40 层的视频模型跑 40 步，TeaCache 复用 24 步，FBCache 也复用 24 步。各快几倍？

   <details markdown="1">
   <summary>答案</summary>
   TeaCache 复用的步几乎不花时间：$$40 / 16 = 2.5$$ 倍。FBCache 每次要先算第一个 block，占 1/40：$$40 / (16 + 24 / 40) = 2.41$$ 倍。只看去噪这一段，没有算文本编码和解码。
   </details>

6. Wan 720p 用 8 卡 Ulysses，一次前向每张卡传多少？一份 $$N \times d$$ 的 bf16 张量是 774 MB，40 层。按 300 GB/s 要多久？8 卡时一次前向约 1.9 秒，通信占几成？换成张量并行呢？

   <details markdown="1">
   <summary>答案</summary>
   Ulysses 每层 $$4 \times \frac{7}{64} \times 774 = 339$$ MB，40 层 13.5 GB，约 45 ms，占 2% 多一点。张量并行每层 $$4 \times \frac{7}{8} \times 774 = 2.7$$ GB，40 层 108 GB，约 0.36 秒，是 Ulysses 的 8 倍。
   </details>

7. Qwen-Image 的 DiT 是 38 GiB、60 层，在 H100 上每步约 350 ms（两路 CFG 拼成一批）。开逐层 offload，PCIe 按 25 GB/s，每步变成多久？

   <details markdown="1">
   <summary>答案</summary>
   一层 0.63 GiB，搬 27 ms；一层只算 5.9 ms。搬得比算得慢，每步由搬运决定：$$60 \times 27 \approx 1.6$$ 秒，慢 4 倍多。显存不够时，优先让三段轮流上卡，或者降精度。
   </details>

8. 用 14B 的底座做自回归视频：$$d = 5120$$，40 层，720p 一个 latent 帧 3,600 个 token，每段 3 帧，窗口 21 帧。每个 token 的 KV 多大？窗口多大？80 GB 的卡放得下吗？

   <details markdown="1">
   <summary>答案</summary>
   每个 token $$4 d L = 4 \times 5120 \times 40 = 819$$ KB。窗口 75,600 个 token，62 GB。加上 28 GB 的权重就超过 80 GB，放不下。办法：旧的段压成 INT4，降到约 29 GB；或者缩小窗口、降分辨率、分到几张卡。
   </details>

9. 视频服务平均每 5 秒来一个 Wan2.2 720p 请求，负载率按 70%。单卡 4 步每段约 65 秒，8 卡全部优化每段约 60 秒。各要多少张 H100？每段多少钱（每小时 \$2.5）？

   <details markdown="1">
   <summary>答案</summary>
   每秒 0.2 个。4 步：$$0.2 \times 65 = 13$$ 张，除以 0.7 约 19 张，每段 \$0.05。8 卡：每段 480 卡秒，$$0.2 \times 480 = 96$$ 张，除以 0.7 是 137 张，也就是 18 台，每段 \$0.33。差 7 倍，所以先评测 4 步的画质。
   </details>

10. 一张 4090 用模型级 offload 跑 FLUX，DiT 段占 22.5 GiB。出 1536² 的图，VAE 不分块解码的峰值多少？如果解码时 DiT 还在卡上，会怎样？

    <details markdown="1">
    <summary>答案</summary>
    峰值随像素线性增长：$$2.0 \times (1536 / 1024)^2 = 4.5$$ GiB。卡上只剩约 1.5 GiB，一定溢出。先把 DiT 搬走再解码；或者切成 512² 的小块，每块约 0.5 GiB；或者用 INT4，DiT 权重只有 6.1 GiB，三段都放得下。
    </details>

### B. 跨篇综合（5 题）

1. Wan2.2 720p 从单卡 1041 秒做到约 60 秒，每一步各改了账上的哪一项？还有哪条路更便宜？

   <details markdown="1">
   <summary>答案</summary>
   FP8 只加快线性层，1041 → 约 960 秒；SageAttention 换掉 FA3，加快 attention，→ 约 800 秒（03）；跨步缓存省一半的步，→ 约 400 秒（04）；8 卡按 6.7 倍，→ 约 60 秒（06），但要 480 卡秒。另一条路是 4 步模型：单卡约 65 秒，只要 65 卡秒（05），便宜 7 倍，前提是画质通过评测（12）。稀疏 attention 不能再叠上去，因为引擎一次只能选一个 attention 后端（07）。
   </details>

2. 一张 4090 要把 FLUX 从放不下做到一秒左右一张，按什么顺序？

   <details markdown="1">
   <summary>答案</summary>
   02 算出三段 31.5 GiB，放不下。03：模型级 offload 能跑，至少 19.7 秒；INT4 让三段都常驻，6.1 秒，一步解决装下和算快。04：加缓存，约 4 秒。05：换 schnell 加 INT4，约 0.9 秒，这时要关掉缓存，文本编码和 VAE 的占比也变大了。12：每一步都存图、做盲评；PSNR 只有 21 dB 不是拒绝它的理由。
   </details>

3. Qwen-Image 50 步带 CFG，在 8 张卡上同时用 CFG 并行、Ulysses 和跨步缓存。哪些地方会互相影响？

   <details markdown="1">
   <summary>答案</summary>
   切法：CFG 并行只能分两组，剩下的给 Ulysses 4（06）。缓存在两路 CFG 上各要一份状态，混用会偏色（04）。同一组里 4 张卡必须一起决定跳不跳，否则有的卡在等通信，会卡死（04、06）。另外还要看卡秒：8 卡切一张图更快，也更贵，只要吞吐就用副本（09）。
   </details>

4. 把 FLUX.1-dev 的服务换成 schnell，要改哪些配置？

   <details markdown="1">
   <summary>答案</summary>
   步数设成 4，检查客户端有没有还传 28（05）。关掉跨步缓存；FLUX.1-dev 本来就没有 CFG 并行（04、05）。权重改成常驻，搬一遍 1.35 秒比算一张图还久（03）。重测三段：文本编码和 VAE 占到 16%，下一步该优化 VAE（05）。每秒 100 张，满负荷从约 280 张卡降到 79 张（09）。重新做画质评测，重建基线图（12）。
   </details>

5. 普通视频服务和实时视频服务，在请求、状态、调度、扩容上各差在哪？

   <details markdown="1">
   <summary>答案</summary>
   普通视频是异步任务：请求一到就知道要多久，可以排序、拒绝；状态只有很小的 latent，发给哪张卡都行；按每秒请求数 × 卡秒算卡数（09）。实时视频是会话：时长由用户决定；6 GB 的 KV 在卡上，必须粘住同一张卡；按同时在线人数算卡数，一张 H100 一个（08）。它的调度单位是一段，用户的操作从下一段生效，要等 0.7–1.4 秒。
   </details>

### C. 面试题（8 题）

1. 为什么 LLM 推理的那一套，在扩散模型上大半用不上？

   <details markdown="1">
   <summary>答案</summary>

   **答案要点**：

   - 根源是瓶颈不同：LLM 逐个生成时每步读一遍权重，只算一个 token；扩散每步把几千个 token 一起算，算力先到顶。
   - KV cache：每步的输入全变了，没有可以复用的历史。
   - 连续批处理：大图一个请求就占满 GPU，合批不涨吞吐。
   - 投机解码：没有一个接一个的 token 可以猜；对应的做法是跨步缓存和少步蒸馏。
   - 张量并行：权重放得下，多卡是为了延迟，所以切 token。
   - PD 分离：换成文本编码、去噪、解码三段。

   **追问方向**：什么情况下它们又回来了？自回归视频有 KV cache 和会话；小图合批有用。

   **好答案与一般答案的区别**：一般答案逐项说「不适用」；好答案从瓶颈一个原因推出全部，并说出例外。

   </details>

2. 一个 FLUX 1024² 的服务，用了 200 张 H100，要把成本减半，画质不能明显变差。怎样做？

   <details markdown="1">
   <summary>答案</summary>

   **答案要点**：

   - 卡数由每张图的卡秒决定，所以目标是卡秒减半；多卡切一张图只会更贵。
   - 先查现状：编译、FA3 开了没有，MFU 是多少，有没有没预热的形状。从不优化开始，光这两项就能从 6.71 到约 3.9 秒。
   - 再加 FP8，约 2.8 秒；加缓存，约 1.9 秒。每加一项都做盲评，看最差的 10%。
   - 如果已经做完，剩下最大的一项是换少步模型，0.79 秒，但它是另一个模型。
   - 按形状分池，合并小池子，减少为排队留的余量。

   **追问方向**：为什么不能用 PSNR 30 dB 做门槛？4 卡并行能不能省卡？

   **好答案与一般答案的区别**：好答案先算卡秒，按「不改画面 → 会改画面 → 换模型」排序，每一步都有时间和评测方法。

   </details>

3. 视频生成为什么常常要多卡？怎样切？

   <details markdown="1">
   <summary>答案</summary>

   **答案要点**：

   - 720p 81 帧有 75,600 个 token，一次前向 6.5 P，40 步带 CFG 单卡要 17 分钟。
   - 先用 CFG 并行分两组，每步只传一次；组内用 Ulysses 切 token。官方 8 卡 6.7 倍。
   - 视频比图像更适合切：通信随 token 数线性增长，attention 随平方增长。
   - 跨机器用 Ring，机内用 Ulysses；放不下权重再加 FSDP 或张量并行；解码用并行 VAE。
   - 多卡更快也更贵。4 步模型单卡约一分钟，能接受画质就不必多卡。

   **追问方向**：稀疏 attention 为什么不能和 Ring 一起用？普通以太网上怎么办？

   **好答案与一般答案的区别**：好答案给出通信占比为什么小，并主动提到卡秒和少步模型。

   </details>

4. 讲讲跨步缓存：原理、上限、画质、什么时候不能开。

   <details markdown="1">
   <summary>答案</summary>

   **答案要点**：

   - 中段相邻两步几乎一样，首尾变化大；缓存的是残差，不是输出。
   - 便宜的信号估计变化，累积到阈值就重新算；首尾几步固定全算。
   - 加速比 = 总步数 ÷ 全算的步数，图像 1.75 倍左右，视频 2–3 倍。
   - 多半变成细节不同的另一张图，文字和细纹理先坏；扫阈值，看最差的一批。
   - 少于 10 步不开；CFG、双专家各要一份状态；多卡要一起决定。

   **追问方向**：调度器想事先知道时长，该选哪种？和直接减步有什么区别？

   **好答案与一般答案的区别**：好答案能说清它相当于自动挑步数，由此推出上限和它与少步模型互斥。

   </details>

5. 量化在扩散和 LLM 上，变快的原因有什么不同？4 bit 为什么在 4090 上更有价值？

   <details markdown="1">
   <summary>答案</summary>

   **答案要点**：

   - LLM 逐个生成时卡在读权重，字节减半，时间接近减半；扩散卡在计算，靠的是低精度计算单元更快。
   - H100 的 FP8 峰值是 bf16 的 2 倍，没有 INT4 单元；4090 的 INT8、INT4 分别是 4 倍、8 倍。实测 657 → 282 → 218 ms 一步。
   - 4090 只有 24 GB，INT4 还顺便解决了放不下的问题。
   - 图像对 4 bit 更敏感，SVDQuant 用平滑和一条低秩分支接住离群值。
   - 评测看 FID、ImageReward 和盲评；PSNR 21 dB 不代表变差。

   **追问方向**：视频上先量化线性层还是先换 attention？低秩分支为什么要并进同一个 kernel？

   **好答案与一般答案的区别**：好答案从瓶颈讲起，把硬件有没有对应的计算单元放进答案。

   </details>

6. SGLang Diffusion、vLLM-Omni、xDiT 怎样选？

   <details markdown="1">
   <summary>答案</summary>

   **答案要点**：

   - 先查目标模型在当前版本支持哪些功能，这一步常常就排除了一家。
   - 对外服务：SGLang 或 vLLM-Omni；xDiT 没有服务层。
   - 几个模型串起来、语音对话：vLLM-Omni。实时视频：SGLang。离线多卡、研究并行：xDiT。
   - 新模型刚出来：先用 diffusers，或两个引擎的 diffusers 回退。
   - Mac 选 SGLang；其他非 NVIDIA 硬件按模型查。
   - 剩下的用同一组参数压测；差不多就选已经在用的那一家。

   **追问方向**：重写模型换来了什么？xDiT 为什么跟得快？

   **好答案与一般答案的区别**：一般答案比功能多少；好答案说出三家各从哪里出发，并把「查支持表」放在第一步。

   </details>

7. 线上 p99 变长、图片出伪影、半夜显存溢出，各先查什么？要提前采哪些数据？

   <details markdown="1">
   <summary>答案</summary>

   **答案要点**：

   - p99 变长、p50 不变：把最慢的 1% 按分辨率分组，多半是没预热的形状触发了重新编译；再看排队；再按实例和卡比较。
   - 伪影：同一个 prompt 和 seed，先关缓存，再换回 bf16，一次只关一项。
   - 显存溢出：看是不是在 VAE 解码；是就分块，或先把 DiT 搬走；不是就找特别大的请求。
   - 事后补不回来的：每步和三段的时间、跳了哪几步、排队、每卡峰值显存、各卡的时间差、当时配置的基线图。
   - 画质要单独抽检，性能面板看不出来。

   **追问方向**：GPU 利用率一直 100%，能说明什么？

   **好答案与一般答案的区别**：好答案给出第一个动作和它能排除什么，而不是列一串可能的原因。

   </details>

8. 一个 VLM 服务，用户开始上传十几页的截图，首 token 变慢，其他人的输出也一顿一顿，并发上不去。怎样分析，怎样改？

   <details markdown="1">
   <summary>答案</summary>

   **答案要点**：

   - 先算账：12 张 1024² 图是 12,488 个 token，首 token 前 649 ms，KV 1.7 GiB，一张卡只放得下 28 个这样的请求。
   - 卡顿来自同一步里的编码和大块 prefill，第一步就要 404 ms。
   - 先限制分辨率和张数，编码、prefill、KV 一起降；用自己的数据确认还认得出小字。
   - 同一份文档反复问：把图放在变化的内容前面，让前缀缓存命中。
   - 还不够，再把编码器单独部署，或者做 PD 分离。
   - 换混合注意力的模型，每个 token 的 KV 能小 4 倍多，但前缀缓存更难命中。

   **追问方向**：编码器传给 LLM 的数据有多大？单张图的请求要不要也送出去？

   **好答案与一般答案的区别**：好答案先指出大头是图片 token，按「减 token → 复用 → 拆开」排序。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十二篇各讲什么<br/>知道瓶颈在算力、跨步缓存、Ulysses、稀疏 attention、自回归视频这些词的意思 |
| 掌握 | A 组不翻书能算对 8 题以上，B 组能说出每一步用了哪一篇<br/>拿到一个模型、分辨率和一张卡，能算出放不放得下、要几秒、下一步先做什么<br/>能按八步推出一份配置，并说出每一步怎样评测 |
| 能教人 | C 组每题能讲出全部要点，接得住追问<br/>能解释每个反直觉的结论：计算多 150 倍时间却差不多，权重减半时间不减半，加卡反而更贵，图变了却没有变差<br/>能说出每条结论在什么情况下不成立 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题，B 组至少 4 题，C 组每题能说出一半以上的要点。没过的，回到第二章对应的那一段，再回正文。

## 六、下一步

本系列讲的是引擎层里的推理：模型已经训练好，怎样让它看图、画图、做视频时又快又省。下面这些紧挨着它，没有展开：

- **扩散模型的数学、结构和配方**：本系列只用到「一步是一次前向、CFG 是两次、步数可以蒸馏」。来由在[《扩散模型（上）——DDPM》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)、[《扩散模型（下）》](/score-matching-flow-matching-and-classifier-free-guidance.html)和[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)；
- **LLM 推理系统**：调度、KV cache、PD 分离，在[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)。理解类负载、自回归视频和全模态服务都建立在它上面；
- **一次前向的算量怎样推导**：在[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)和[《多模态：vision encoder 的算量与 image token 的 KV 代价》](/multimodal-vision-encoder-cost-and-image-token-kv.html)；
- **kernel 怎样写**：FlashAttention、融合、低精度的内部，在[《GPU Kernel 工程》](/gpu-kernel-engineering.html)；
- **通信怎样实现**：all-to-all、环形传递的算法和调优，在[《通信与互联》](/communication-and-interconnect-for-ai-infra.html)；
- **多模态模型怎样训练**：数据、并行、冻结的编码器、蒸馏的训练过程，是下一个系列的内容；
- **本系列在整张地图上的位置**（L3，引擎层，推理主线的另一半）：见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成》](/diffusion-model-inference-infrastructure.html)。

[^q0]: 十二个：图片让 LLM 服务多花多少；一次生成算多少、放不放得下、要几秒；单卡还能快多少；哪些步可以不算；换少步模型要改什么；加卡怎样切、贵不贵；视频的 attention 能不能少算；怎样边算边放；要几张卡、怎样不超时；几个模型怎样串成一个服务；选哪个引擎；配置怎样定、坏了先查什么。详见[第一章](#一总览系列回答的问题与主线)的表和[第二章](#二逐篇回顾)。
[^q1]: 理解类：1024² 图编码 13 ms，相当于 417 个文本 token，自己占 1,024 个。FLUX：每步 74.3 T，attention 占 20%，三段 31.5 GiB；6.71 → 4.30 → 约 3.9 → 约 2.8 → 约 1.9 秒，schnell 0.79 秒；4 卡 1.63 秒、6.52 卡秒。Wan2.2 720p：75,600 个 token，attention 占 72%，单卡 1041 秒，8 卡 155 秒，4 步约 65 秒，VAE 不分块 107 GiB。缓存：图像 1.75 倍，视频 2–3 倍。自回归视频：窗口 6 GB，一张卡一个会话。服务：每秒 100 张 FLUX，430 张卡到 79 张。详见[第二章](#二逐篇回顾)。
[^q2]: 用第五章自测：A 组至少对 8 题，B 组至少 4 题，C 组每题说出一半以上要点。能说出每条结论在什么情况下不成立，就到了能教人的程度。详见[第五章](#五通关自测)。
