---
layout: post
title: 多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成（总纲）
subtitle: "Inference Infrastructure for Multimodal and Generative Models: From Encoding an Image to Generating a Video"
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Inference, SGLang, vLLM, xDiT, AI, AI-Infra]
catalog: true
updated: 2026-12-11
---


## 内容简介

> **更新 @2026-12-11**：本系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 diffusers v0.40.0（2026-08-20）、SGLang v0.5.19（2026-09-03）、vLLM-Omni v0.28.0（2026-08-31）、xDiT 07572e7（2026-09-02）发布于本文日期之后。

《多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成》是一组共十篇正文的系列文章，面向已经理解 LLM 推理引擎（vLLM 一类：请求、调度、KV cache、批处理、多卡）的工程师，系统讲解**两类非纯文本模型的推理**在系统上与 LLM serving 有什么不同：

- **理解类**：视觉语言模型（VLM，Vision-Language Model），结构是「视觉编码器 + LLM」，例如 Qwen2.5-VL、Qwen3-VL。它跑在 vLLM、SGLang 这类 LLM serving 引擎里，大部分机制在[《大模型推理系统揭秘》的《请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html)里已经按源码讲过；本系列用一篇做总结与补充，算清它比纯文本多出来的账。
- **生成类**：图像与视频的扩散模型，结构是「文本编码器 + DiT + VAE」，例如 Stable Diffusion 3、FLUX、Qwen-Image、Wan、HunyuanVideo。它的推理是怎样一种负载、围绕它建立起来的一套与 LLM serving 几乎不重叠的基础设施，是本系列的主体，占九篇。

具体讲九件事：

1. 理解类请求里一张图、多张图、一段视频，编码器花多少算力、让 prefill 与 KV 涨多少，编码结果怎样缓存、编码阶段什么时候单独部署；
2. 一次生成的三段（文本编码、几十步去噪、VAE 解码）各花多少算力、显存与时间；
3. 单卡上 attention 后端、编译、量化、offload 各能换回多少；
4. 相邻去噪步之间的冗余怎样被缓存与跳步利用；
5. 视频的十万级 token 序列让 attention 占到算力的大半之后，稀疏化怎样做；
6. 多卡为什么用序列并行、CFG 并行与 patch 级流水线而不是张量并行；
7. 步数蒸馏与自回归视频把"几十步"变成"四步"或"一段流"之后，前面的优化哪些失效、哪些回归（KV cache 又出现了）；
8. 一个生成服务的请求形态、批处理、三段分离、LoRA 与异步任务 API 该怎样设计；
9. SGLang Diffusion、vLLM-Omni、xDiT 三个引擎各把这些机制放在哪里。

它回答的问题是：

> **一个 7B 的 VLM 回答一个带 8 张图的问题，首 token 前的计算是同一个模型回答 1000 token 纯文本的 17 倍，KV 是 11 倍；一个 12B 的图像模型生成一张 1024² 的图要 2 PFLOPs，是一个 7B LLM 回答一千 token 的 150 倍，时间却差不多；一个 14B 的视频模型生成 5 秒 720p 要 650 PFLOPs，单卡二十几分钟。这两类负载的推理系统各该长什么样？为什么 vLLM 的那一套——KV cache、连续批处理、PD 分离——对前者全部成立，在后者身上却大半用不上？[^q0]**

答案的起点是一个结构性的差别：LLM 的生成是**一次前向产出一个 token、串行几百次、每次读一遍全部权重**——memory-bound，所有的系统设计（KV cache、批处理、投机解码、PD 分离）都在对付"每步读权重"这件事。

理解类负载没有改变这一点：它只是在 LLM 前面加了一个**只跑一次、compute-bound 的编码段**，让 prefill 与 KV 变大，主体仍是 memory-bound 的 decode。所以 vLLM 的机制全部成立，要加的是编码器的预算、编码结果的缓存，以及把编码段单独部署的选项。

生成类负载改变了它。扩散模型的生成是**一次前向处理整张 latent 的几千到十几万个 token、重复几十步、每步同样读一遍权重**——单请求就是 compute-bound，算术强度是 LLM decode 的几千倍，batch 对吞吐几乎无益，没有跨步的缓存（除了文本编码器的输出），请求的时长在收到它的那一刻就完全确定。这一个差别决定了两套系统在三个层面上的分歧：

1. **优化的对象**：瓶颈在算力而不是带宽，所以优化的是 FLOPs（少算：跨步缓存、稀疏 attention、步数蒸馏）与 MFU（算得快：编译、量化、FA3），而不是字节；
2. **多卡的目的**：为了把一个请求的延迟切短，而不是为了把权重装下，所以用序列并行而不是张量并行；
3. **调度的对象**：面对的是可预测的批任务而不是不可预测的流，所以是队列与 SLO 而不是连续批处理。

系列的组织原则来自这本账：**先算清一次请求的账（FLOPs、字节、秒），再看每一类机制在账上的哪一项做交换**。理解类只有一本账要补：[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)算编码段、prefill 与 KV 的增量，以及缓存与分离各减掉哪一项。生成类的五类机制各在账上做一种交换：

1. 单卡优化换 MFU；
2. 跨步缓存与稀疏 attention 换 FLOPs 的系数；
3. 多卡并行用通信换墙钟；
4. 步数蒸馏直接改步数这个乘数；
5. serving 层在这些之上决定请求怎样排队、哪一段放在哪张卡。

生成类的九篇每一篇都把新引入的机制记回[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的账。

系列**不设单一的源码阅读对象**。理解类跑在 LLM serving 引擎的主路径上，以 vLLM v0.27.1 为准、SGLang 作对照。生成类与《大模型推理系统揭秘》以 vLLM 为主线、《RL 后训练基础设施》以 verl 为主线不同，扩散推理的三个主要引擎——**SGLang Diffusion**（SGLang 在 2025 年 11 月并入的图像 / 视频生成框架，继承 SGLang 的 scheduler 与 kernel 栈）、**vLLM-Omni**（vLLM 面向全模态与非自回归模型的扩展，以 stage 分离的流水线为特点）、**xDiT**（并行方法的源头：USP、PipeFusion、CFG 并行、Parallel VAE 都从这里出来）——各自代表一种取向，没有哪一个像 vLLM 之于 LLM serving 那样成为事实标准；而 **diffusers** 是三者共同的底座（模型定义、调度器、缓存 hook 的接口）。所以正文以机制为主，每篇末尾用一张表对照同一个机制在三个引擎里的位置；[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)专门用一个请求的路径把三个引擎完整走一遍，看它们在哪一段做了不同的选择、为什么。


## 缩写

{% include glossary-table.html series="diffusion-inference-infra" %}

## 为什么写这个系列？

### 多模态推理有两类负载，系统答案一半相同、一半相反

一个能把 LLM serving 调到很好的团队，接手一个 VLM 服务或一个文生图服务，哪些经验还成立？两类负载的答案不一样：

| 环节 | 纯文本 LLM | 理解类（VLM） | 生成类（扩散） |
|---|---|---|---|
| 一个请求的输入 | 几百到几千个 token | 文本 + 图片 / 视频；一张 1024² 图是 1369 个 image token | 一段 prompt + 分辨率、步数、seed |
| 主体计算 | prefill 一次 + decode 几百步，decode memory-bound | 同左，前面多一个只跑一次的视觉编码器（compute-bound） | DiT 几十步，每步对整张 latent 一次完整前向，compute-bound |
| 跨步状态 | KV cache | KV cache，图片让它大一个量级 | 没有 |
| batch 对吞吐 | decode 阶段近似线性提升 | 同左 | 几乎无提升 |
| 请求时长 | 不可预测 | 不可预测 | 收到请求就确定 |
| 分离 | PD 分离 | E / P / D：编码、prefill、decode 三池 | 三段分离：文本编码、DiT、VAE |
| 引擎 | vLLM、SGLang | vLLM、SGLang 的 LLM 主路径 | SGLang Diffusion、vLLM-Omni、xDiT |

Table: 纯文本 LLM、理解类与生成类三种负载的系统差别

理解类与纯文本 LLM 只差一列里的几格，所以它的机制大半属于[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)，本系列用[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)一篇算清多出来的账；生成类几乎每一格都相反，需要另一套分析方法，占本系列九篇。两类负载在两处对称：都以一个只跑一次的编码器开头，都把形态不同的几段拆开部署。

### 生成类是一类真实存在、正在变大的 AI-Infra 负载

2024 年以前，图像生成的推理是"一张 A10 跑 SD 1.5、几秒一张"的规模，服务形态是 Web UI 加一个队列，不需要基础设施。2024 年之后两件事同时发生：模型从 1B 的 U-Net 变成 12B–20B 的 DiT（FLUX、Qwen-Image），一张 1024² 的图的算力涨了两个量级；视频生成从实验变成产品（Sora、Kling、Veo、Wan、HunyuanVideo），单请求的算力比图像再高两个量级、单卡几十分钟。到 2025 年底，SGLang 与 vLLM 两个 LLM serving 的主流项目都把扩散模型纳入了自己的框架，这是最清楚的信号：图像与视频生成已经是与 LLM 并列的一类 serving 负载，需要同样等级的基础设施。

### vLLM 系列建立的方法在生成类身上大半用不上

这是把生成类单列一个系列而不是附在 vLLM 系列后面的理由。《大模型推理系统揭秘》十八篇建立的分析方法——请求的 prefill / decode 两阶段、KV cache 的字节数与分页、连续批处理、投机解码、PD 分离——每一项的前提都是"decode 是 memory-bound 的串行过程"。扩散模型没有 decode：每一步是一次对整个序列的完整前向，几千个 token 一起过一遍权重，MFU 在 batch 1 就能到 50% 以上。于是：

- **KV cache**：没有：每步的输入是整张 latent，没有跨步可复用的中间状态（文本编码器输出除外）
- **prefill/decode**：没有：每步的形态相同，都是"prefill"
- **连续批处理**：收益小：compute-bound 下 batch 2 几乎就是 2 倍时间；视频 batch = 1
- **投机解码**：没有：没有串行的 token 链可以猜
- **PD 分离**：不适用；但有另一种分离——文本编码器 / DiT / VAE 三段各自的资源需求不同
- **张量并行**：通信 ∝ token 数 × 层数，序列长时不划算；且权重单卡放得下——多卡是为了延迟
- **请求时长**：完全可预测：分辨率 × 步数 × CFG 在收到请求时就决定了秒数


> [!NOTE] Java 经验参照：攒批提吞吐
>
> 后端工程里「攒批」几乎总是对的：JDBC 的 `addBatch` / `executeBatch`、把 N 次 RPC 合并成一次、Kafka producer 的 `linger.ms`——吞吐都能涨几倍。涨的原因不是计算变少了，而是**每次调用的固定开销被摊薄**：一次网络往返、一次加锁、一次系统调用、一次解析。
>
> 这条经验在扩散推理上不成立，而且不成立得很彻底：batch 2 的耗时就是 batch 1 的两倍，吞吐一点没涨。因为一次 DiT 前向里没有可摊薄的固定开销——GPU 已经在算力屋顶上（算术强度 3,100 对 H100 的拐点 295），再来一张图就是实打实多一份算力。LLM 的 decode 之所以攒批有用，恰恰是因为它**不**在屋顶上：每步读一遍权重的开销可以被一批请求共享，那才是被摊薄的「固定开销」。所以同一个 serving 框架里，LLM 那一半靠连续批处理拿吞吐，扩散这一半只能靠减少 FLOPs 和提高 MFU——[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)会给出 batch 唯一还有收益的那个角落（小模型、少步、小分辨率下 GEMM 没喂饱）。

同时它有一套 LLM serving 没有的东西：相邻步之间的**时间冗余**（TeaCache 一族）、几十步的**步数**本身作为可蒸馏的乘数、把 latent 切成 patch 的**空间并行**、以及视频里让 attention 占到七成算力的**十万级序列**。这些需要另一套分析方法，本系列的生成类九篇就是这套方法。

### 为什么属于主线

SGLang 与 vLLM 两个 LLM serving 主项目都把扩散 / 全模态并入了自己的框架，图像与视频生成已经是与 LLM 并列的一类 serving 负载；VLM 则已经是 LLM 服务里最常见的请求形态之一。只读过 LLM 推理系统的人会以为 KV cache、连续批处理、张量并行就是"推理系统"；本系列是推理主线的另一半：图片进来之后 LLM serving 多了什么，以及图片作为输出时推理系统变成什么样。它也是当前少有的一类"系统尚未定型"的 Infra 方向：三个引擎都在快速迭代，机制层却已经稳定（并行方法、缓存方法、量化方法在 2024–2025 年基本收敛），正是适合写机制、少写实现的时候。

### 现有材料的断层

- **理解类的材料**（[《大模型推理系统揭秘》的《请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html)、[《现代 LLM 结构》的《多模态：vision encoder 的算量与 image token 的 KV 代价》](/multimodal-vision-encoder-cost-and-image-token-kv.html)）分别讲引擎里的机制与一张图的成本，没有把编码段放进一个服务的账：多图与视频让首 token 延迟涨多少、缓存命中省多少、编码阶段什么时候值得单独部署；
- **论文**（xDiT / PipeFusion、DistriFusion、TeaCache、SVDQuant、Sparse VideoGen、Radial Attention、CausVid、Self-Forcing）各讲一个机制与它的加速比，不讲这些机制怎样叠加、在一张账上各占多少、什么时候互斥；
- **框架文档**告诉你每个 flag 是什么（`--ulysses-degree`、`--enable-cfg-parallel`、`--enable-teacache`），不告诉你给定模型、分辨率与 GPU 该选哪个、为什么；
- **算法侧的材料**（算法地图《多模态》系列里讲扩散的三篇——[《扩散模型（上）：DDPM》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)、[《扩散模型（下）：score matching、flow matching 与 classifier-free guidance》](/score-matching-flow-matching-and-classifier-free-guidance.html)、[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)）讲扩散的数学、模型结构与训练配方，成本只算到"一张图多少 FLOPs"；
- **一线经验**散在三个引擎的 benchmark 页、issue 与博客里，用的模型、分辨率、GPU 各不相同，无法直接比较。

本系列想填补的是从"能用 vLLM 起一个 VLM 服务""能用 diffusers 跑出一张图"到"能解释一个带图请求的首 token 为什么慢、能为一个生成服务选引擎、定并行度、开哪些加速、解释它的每张图为什么花这么多秒、这么多钱"之间的那段路。


## 适合哪些读者？

### 负责 VLM 服务的工程师

你的服务用 Qwen2.5-VL 或 Qwen3-VL 回答带图的问题，带图请求的首 token 延迟比纯文本高一个量级，并发上不去，同一张图被反复编码，而你不确定该限分辨率、开哪层缓存，还是把编码器拆出去。[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)给出每一项的数字，机制细节链到[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)。

### 负责图像 / 视频生成服务的系统工程师

你的团队用 FLUX、Qwen-Image 或 Wan 对外提供生成服务，能跑，但一张 1024² 的图要十几秒、一段 5 秒视频要十几分钟、GPU 账单比同等流量的 LLM 服务高一个量级，而你不知道哪些优化是无损的、哪些会改变图片、叠加起来能到多少。本系列是为这个阶段准备的。

### 读完 vLLM 系列、想知道"另一半 serving"长什么样的 Infra 工程师

你理解 vLLM 的每个机制，想知道当负载从 memory-bound 变成 compute-bound 时，这些机制哪些还成立、哪些要换成什么。本系列的[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)、[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)、[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)是最直接的对照。

### 做生成模型、想知道系统在限制什么的算法工程师

你在选模型结构与蒸馏方案，需要知道每个选择对推理成本的影响：text token 进不进联合 attention、latent 通道数与 patch 大小、要不要 CFG、蒸馏到几步、视频的帧数与分辨率——每一项在系统上各花多少。[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)、[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)、[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)、[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)是这些问题的系统侧答案；模型本身（扩散的数学、DiT 与 MMDiT、文生图配方、步数蒸馏的方法）在算法地图[《多模态：从视觉编码器到扩散模型》](/multimodal-from-vision-encoders-to-diffusion.html)讲扩散的三篇：[《扩散模型（上）：DDPM》](/diffusion-models-ddpm-score-matching-and-flow-matching.html)、[《扩散模型（下）：score matching、flow matching 与 classifier-free guidance》](/score-matching-flow-matching-and-classifier-free-guidance.html)、[《Latent diffusion、DiT 与文生图配方》](/latent-diffusion-dit-and-text-to-image-recipes.html)。

### 想读懂 SGLang Diffusion / vLLM-Omni / xDiT 源码的开发者

[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)按一个请求的路径把三个引擎各走一遍，每个机制给出文件与类名；读完后你应该能在任何一个里定位并行组的建立、attention 后端的选择、缓存 hook、调度器与 API 层，并知道三者的分歧点在哪。


## 系列的整体主线

十篇先理解、后生成。[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)在前：它的主体就是读者已经熟悉的 LLM serving，只多一个编码段，是从 vLLM 系列走到扩散的一级台阶；它也先引出两类负载共有的结构——只跑一次的编码器、按形态拆开的几段。生成类的九篇按"先算账、再优化单卡、再利用两种冗余、再多卡、再改步数、最后是服务与引擎"的顺序推进。这个顺序不是按主题排的，而是按**一个公式里的因子**排的：[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)把一次生成的墙钟写成一个乘积，后面每一篇改其中一项。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600}}}%%
%% 图：从两类负载到十篇：理解类补一本账，生成类每一篇改墙钟公式里的一项
flowchart TB
    VLM["<b>理解类：一张图在 LLM serving 里多花了什么（《理解类负载》）</b><br/>• 编码器只跑一次，约占首 token 前计算的四分之一<br/>• 减账：编码缓存四层、编码阶段单独部署（E / P / D）"]
    VLM -- "主体从 decode 换成去噪" --> ACC
    ACC["<b>一次生成的墙钟（《负载画像》）</b><br/>步数 × CFG 分支 × 每步 FLOPs ÷（峰值算力 × MFU）<br/>每步 FLOPs = 线性项 $$2P_\text{tok}N$$ + attention 项 $$4LN^2d$$<br/>• 算术强度 3,100 FLOP/字节 vs H100 的拐点 295：单请求就在算力屋顶上<br/>• 没有 KV cache、没有 decode，时长在收到请求的那一刻就确定"]
    ACC --> G1
    subgraph G1["四类机制，各改公式里的一项"]
        direction TB
        M1["<b>改分母：MFU（《单卡执行》）</b><br/>• FA3 / SageAttention<br/>• torch.compile 与 CUDA graph<br/>• FP8 / SVDQuant INT4<br/>• FLUX 单卡 6.71 → 4.30 s（MFU 0.31 → 0.49）"]
        M2["<b>改步数的有效值（《跨步冗余》）</b><br/>• 相邻步的输出很像 → 过阈值才全算<br/>• 28 步里复用 12 步，1.75×"]
        M3["<b>改 attention 项的系数（《视频：长序列 attention》）</b><br/>• $$N$$ 从 4.6K 到 75.6K，attention 从两成涨到七成<br/>• 稀疏掉 80%，端到端最多 2.2×（Amdahl）"]
        M4["<b>把一次生成切到多卡（《多卡并行》）</b><br/>• 序列并行、CFG 并行、PipeFusion——不是张量并行<br/>• FLUX 4×H100 编译后 1.63 s（2.63×）"]
        M1 ~~~ M2 ~~~ M3 ~~~ M4
    end
    G1 --> STEP["<b>最外层那个乘数被算法侧改掉（《少步与自回归》）</b><br/>28 步 → 4 步，FLOPs 直接除以 7<br/>• 跨步冗余失效：4 步之间没有相似性<br/>• PipeFusion / CFG 并行失效：没有 stale 可用、也没有 CFG 了<br/>• 自回归视频换回会话与 KV cache"]
    STEP --> SRV["<b>serving 在剩下的组合上排队（《serving 形态》）</b><br/>• 时长可预测 → 最短作业优先、按分辨率与步数分池<br/>• batch 几乎不提吞吐<br/>• 三段的资源需求不同 → 三段分离"]
    SRV --> ENG["<b>三个引擎各把这些放在哪（《三个引擎的对照》）</b><br/>SGLang Diffusion 塞进 LLM serving 的结构，vLLM-Omni 做 stage 流水线，xDiT 只做并行"]
    ENG --> OPS["<b>落成决策与运维（《配置、评测与排障》）</b><br/>• 配置推导顺序<br/>• 对基线图的 PSNR / LPIPS<br/>• 确定性<br/>• 四类故障的排查路径"]
```

**说明**（这四件事在正文里分散在各篇）：

1. **理解类与生成类在开头和结尾对称。**两边都以一个只跑一次的编码器开头（视觉编码器、文本编码器），都把形态不同的几段拆开部署（E / P / D、三段分离）；中间的主体相反——前者是 memory-bound 的 decode，vLLM 的机制全部成立，后者是 compute-bound 的去噪，下面的九篇换了一套机制。
2. **四类机制各改一项，所以它们大体能叠加——但叠加不是相乘。**每一项都受自己那部分占比的限制：attention 稀疏掉 80%，端到端最多 2.2×，因为线性项还在；缓存命中一半只换 1.75×，因为首末步必须全算。要预估叠加后的总收益，得回到公式里看每项各占多少，而不是把各篇的加速比乘起来。
3. **只有最外层那个乘数会让别的机制失效。**[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)不是"又一种加速"：它改的是前面几篇成立的前提——跨步冗余、PipeFusion、CFG 并行都建立在"步数多、相邻步像、有两个分支"上，这三件事在 4 步模型上同时不成立。
4. **五类交换里四类在 DiT 段，但 OOM 最常发生在 VAE 段。**VAE 解码的 FLOPs 只占三段的 0.2%，显存峰值却可以是 DiT 段的十倍（720p 81 帧不分块 107 GiB）。账上最不起眼的一段，是运维上最先炸的一段——[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)会回到这里。

十篇与它们各自覆盖的内容：

1. [《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html) —— 一张图在 LLM serving 里多花了什么（编码器的算量账 · 多图与视频让 prefill 膨胀 · 图像 token 的 KV · 编码结果缓存 · 编码阶段单独部署）
2. [《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html) —— 一次生成的三段：FLOPs、显存、时间账（token 数公式 · 线性项与 attention 项 · 为什么单请求就 compute-bound · 与 LLM 的对照 · 四个放大器）
3. [《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) —— 换 MFU：attention 后端、编译、量化、offload（FA3 / SageAttention · torch.compile 与 CUDA graph · FP8 / SVDQuant INT4 · 三段的 offload · VAE 分块）
4. [《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html) —— 换 FLOPs 的系数：缓存与跳步（相邻步为什么相似 · TeaCache / FBCache / Cache-DiT 一族 · 命中率 → 加速比 · 与 CFG / SP / 少步的交互）
5. [《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)：视频 —— attention 占七成之后：长序列的账与稀疏化（3D VAE 与时空 patch · 十万 token 的 4·L·N²·d · Sparse VideoGen / Radial / STA · Amdahl）
6. [《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html) —— 用通信换墙钟：为什么不是张量并行（Ulysses / Ring / USP · CFG 并行 · PipeFusion 与 DistriFusion · Parallel VAE · NVLink vs PCIe）
7. [《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html) —— 改步数这个乘数：蒸馏之后与流式之后（4 步 / 1 步的账 · 哪些优化失效 · StreamDiffusion · CausVid / Self-Forcing 与 KV cache 的回归）
8. [《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html) —— 请求、批、三段分离、附件、异步任务与成本（batch 为什么几乎不提吞吐 · 时长可预测的调度 · 文本编码器 / DiT / VAE 分离 · LoRA / ControlNet · /v1/videos）
9. [《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)：三个引擎的对照导读 —— 同一张图的请求在 SGLang Diffusion、vLLM-Omni、xDiT 里各走过什么（进程模型 · pipeline 抽象 · 并行组 · attention 后端 · 缓存 hook · 调度器 · API 层 · 分歧点）
10. [《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) —— 从一张卡的推导到一条伪影的排查 配置推导顺序 · 性能与质量的评测方法 · 确定性 · 常见故障

三条交织的线索：

- 账本线：FLOPs · 字节 · 秒 —— 每篇都把新引入的机制记进[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的那张账
- 形态线：图像 · 视频 · 实时 —— 同一个机制在 4K token、100K token、4 步流式三种形态下各是什么样；理解类的单图、多图、视频是同一条线在 LLM 一侧的样子
- 框架线：SGLang Diffusion · vLLM-Omni · xDiT（diffusers 底座）—— 每篇末尾一张对照表，[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)完整走一遍


## 一次生成跑起来时，卡上住着什么、各活多久

上面那张图是时间上的结构，这一节是空间上的：一次 FLUX 1024² 的生成正在跑，这张卡上与它周边到底有哪些东西，各由谁持有、活多久、下一步还在不在。理解类请求的同类表在[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)第二章。生成类的机制都是在改这张表里的某一行——[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)造出第 7 行，[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)造出第 8 行，[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)把第 12 行带回来。

| 对象 | 谁持有 | 在三段的哪一段 | 活多久 | 跨步之间还在不在 |
|---|---|---|---|---|
| 1. 文本编码器权重（T5-XXL + CLIP，9.0 GiB） | pipeline 或独立的文本编码 stage | 文本编码 | 算完就可以让出显存 | 整次生成只用一次 |
| 2. 文本 embedding（512 × 4096，约 4 MiB） | 去噪循环持有的条件张量 | 文本编码 → DiT | 整次生成 | **在**：全系列唯一不用造就有的跨步复用 |
| 3. cross-attention 模型的文本 K / V（Wan 40 层共 400 MiB） | attention 层的预算缓存 | DiT | 整次生成 | 在；但 MMDiT（FLUX / SD3）的文本流每步都变，这一行对它不存在 |
| 4. DiT 权重（FLUX 11.9 B bf16，22.2 GiB） | worker 进程 | DiT | 常驻；layerwise offload 下只有两层在卡上 | 在，而且每步完整读一遍 |
| 5. latent $$x_t$$（4096 × 64，0.5 MiB） | 去噪循环 | DiT | 整次生成，每步就地更新 | 在，但每步都变 |
| 6. 一步的激活（FLUX 270 MiB、Wan 14.4 GiB） | 一次前向的临时张量 | DiT | 一次前向 | 不在：K / V 用完即弃——这就是"没有 KV cache" |
| 7. 跨步缓存的残差与 L1 累积量（TeaCache 一族） | 挂在模型外的 hook | DiT | 相邻若干步 | 在 |
| 8. stale K / V 与 patch 缓冲（PipeFusion、DistriFusion） | 每个流水线段 | DiT（多卡） | 一步 | 在，但差一步 |
| 9. 稀疏 attention 的 head 分类与掩码（SVG 在线 profiling、Radial 静态掩码） | attention 后端 | DiT | 一次生成；静态掩码是常量 | 在 |
| 10. VAE 解码器权重（0.3 GiB）与全分辨率特征图（1024² 图 2.0 GiB，720p 81 帧不分块 107 GiB） | VAE stage | VAE 解码 | 解码期间 | 一次生成只用一次 |
| 11. LoRA 增量 | 权重加载器 | DiT | 按请求切换，或合并进权重常驻 | 在 |
| 12. 自回归视频里已生成 chunk 的 K / V | 会话对象 | DiT | **整个会话，跨请求** | 在 |
| 13. 请求参数（size / steps / cfg / seed） | 调度器里的请求对象 | 全程 | 整个请求 | 在；而且它在收到的那一刻就定下了这次要几秒 |

Table: 一次 FLUX 1024² 生成跑起来时，卡上与它周边的十三样东西

**结论**（四条，只有合起来才看得见）：

1. **「活多久」只有四档**：一次前向（第 6 行）、相邻几步（第 7、8 行）、整次生成（第 2、3、5、9、10、13 行）、跨请求常驻（第 1、4、11、12 行）。LLM 推理里体量最大的那一档——跨请求的 KV cache——在这张表里只出现在第 12 行，而那一行是[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)里的自回归视频。
2. **真正跨步复用的只有三行，其中两行是机制造出来的**：文本 embedding 是模型自带的，缓存残差是[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)造的，stale K / V 是[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)造的。所以"扩散没有 KV cache"更准确的说法是：**没有天然可复用的中间状态，想要就得自己造，而造出来的都是有损的近似**——这也解释了为什么这两项都带着一个质量预算，而 KV cache 不带。

> [!NOTE] Java 经验参照：纯函数就能缓存
>
> LLM 的 decode 像一个有状态的 `Iterator`：每次 `next()` 都依赖此前累积下来的状态，KV cache 就是那个状态被显式搬到显存里的样子。扩散的一步相反，像一个纯函数 `f(x_t, t, cond) -> x_{t-1}`：同一个输入永远给同一个输出，不留任何痕迹。按 Java 的经验，纯函数是最该缓存的东西——`ConcurrentHashMap.computeIfAbsent` 或 Caffeine 包一层就完事。
>
> 这里偏偏缓存不了，原因在键上：每步的 $$x_t$$ 都是上一步刚算出来的新值，**键从不重复**，命中率恒为零。可用的只剩一种缓存：把「键相等」放宽成「键足够接近」——相邻两步的输入差小于阈值就复用上一步的输出。这正是[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)的全部内容，也是和 Java 的缓存最不一样的地方：`equals()` 命中是**正确**的，近似命中是**有损**的，命中率成了一个可以调的旋钮，代价直接记在图片质量上。

3. **显存峰值和 FLOPs 不在同一行上**：决定峰值的是第 4 行的权重和第 10 行的特征图，而第 10 行的 FLOPs 只占三段的 0.2%。
4. **每步真正在动的只有第 5 行**，0.5 MiB。一步里的工作是把 22.2 GiB 权重作用在这 0.5 MiB 上，算术强度 3,100 已经顶在算力屋顶上——再塞一张 latent 进来只是把时间加一倍。这就是"batch 对吞吐几乎无益"的另一种说法。


## 章节结构与分章导读

### 1. 理解类负载：一张图在 LLM serving 里多花了什么

[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)是全系列唯一讲理解类的一篇，只做总结与补充：引擎里的机制（占位符展开、encoder 预算、`EncoderCacheManager`、多模态 prefix cache）以[《大模型推理系统揭秘》的《请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html)为准，这一篇给的是每一项在一个服务里值多少：**同一个 7B 的 LLM 服务，请求带上图片、多张图片、一段视频之后，账上多出了哪几项、各有多大？**

这一篇会讨论：

- 一张图进来之后多出来的四样对象：processor 输出（CPU，25 MiB）、encoder 输出（GPU，9.4 MiB，活到 prefill 完）、1369 个占位 token、KV（75 MiB，活到请求结束）；
- 编码器的算量账：Qwen2.5-VL-7B 编码一张 1024² 图 7.7 TFLOPs、H100 上约 17 ms，相当于 590 个文本 token 的 prefill；Qwen3-VL 每层都是全注意力，2048² 时编码器的 attention 占 69%——window attention 为什么要紧；
- 多图与视频让 prefill 膨胀：8 张图 11K token，首 token 前约 520 ms，chunked prefill 下分两步；视频按帧组线性增长；编码器约占首 token 前计算的四分之一；
- 图像 token 进 KV cache 的显存账：KV 是 encoder 输出的 8 倍（Qwen3-VL 4.5 倍），8 张图的请求让一张卡的并发从约 600 掉到约 77；
- 编码结果缓存的四层：processor cache、encoder cache、多模态 prefix cache、EC connector，各省掉哪一段；
- 编码阶段单独部署（E / P / D）：多图并行编码、decode 不再等编码；vLLM 的 EC connector 与 SGLang 的 encoder-only，以及什么时候不值得分。

核心问题是：

> **Qwen2.5-VL-7B 编码一张 1024² 的图相当于多少个文本 token 的 prefill？8 张图、一段 1 分钟的视频让首 token 前的计算与 KV 涨到多少？编码结果能缓存在哪几层，什么时候值得把编码器单独部署？[^q1]**

实践建议：在一张卡上用 vLLM 起 Qwen2.5-VL-7B，分别发纯文本、1 张图、8 张图、1 段视频的请求，记录首 token 延迟与同批 decode 的 token 间隔；再用示例代理起一个 E + PD 部署，对比同样的四组数字。

### 2. 负载画像：一次生成在 GPU 上发生什么

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)建立全系列的记账框架。它不讨论任何优化，只回答一个问题：**一张图 / 一段视频从 prompt 到像素，三段各做多少 FLOP、占多少显存、在什么 MFU 下花多少秒？**

这一篇会讨论：

- 三段流水线：文本编码器（T5-XXL / CLIP / LLM，一次前向、几百 token、几十毫秒）→ 去噪网络（DiT，对整张 latent 一次完整前向 × 步数 × CFG 分支）→ VAE 解码（卷积，一次、算力小但显存峰值大）；
- 一步里实际算了什么：diffusers 的去噪循环里一步 = 一次 transformer 前向（CFG 再一次）+ 采样器一行 `x + dt · v`；FLUX.1-dev 的 `guidance_scale` 是送进网络的一个数、不是第二次前向；一个 DiT block 里每个 token 经过 $$12d^2$$ 个参数（双流块走自己那条流，单流块两种 token 共用）；
- token 数公式：$$N = \frac{H}{f\,p} \cdot \frac{W}{f\,p} \cdot \frac{F}{f_t\,p_t}$$，FLUX 的 1024² 是 4096 个图像 token 加 512 个进联合 attention 的文本 token；Wan 的 720p 81 帧是 75,600 个；
- 每步 FLOPs = 线性项 $$2 P_\text{tok} N$$ + attention 项 $$4 L N^2 d$$（$$P_\text{tok}$$ 是一个 token 真正经过的参数量，FLUX 的 6.45B 而不是 11.9B）：FLUX 上 attention 占 20%，Wan 上占 72%——**图像模型是 GEMM 负载，视频模型是 attention 负载**；
- 显存：权重（FLUX 12B bf16 22 GiB + T5 9 GiB）+ 激活（FlashAttention 下随 $$N$$ 线性，几百 MiB 到十几 GiB）+ VAE 解码的峰值（720p 81 帧不分块要上百 GiB）——**没有 KV cache**；
- roofline：一次 DiT 前向的算术强度是几千到几十万 FLOP/字节，H100 的拐点是 295——单请求就在算力屋顶上，与 LLM decode 的每 token 读一遍权重（强度 ≈ 1）相反；
- 时间模型：每步 = FLOPs / (峰值 × MFU)，FLUX 28 步在 H100 上 eager 6.7 s、编译后 4.3 s（xDiT 实测，MFU 0.31 / 0.49），Wan 14B 50 步单卡二十几分钟；
- 与 LLM 的对照表：FLOPs 高 2–5 个量级、时间相近或更长、瓶颈在算力、batch 无益；
- 四个放大器：分辨率（$$N \propto$$ 像素，attention $$\propto N^2$$）、帧数、步数、CFG。

核心问题是：

> **FLUX.1-dev 生成一张 1024² 的图、28 步，在一张 H100 上：每步多少 FLOPs、attention 占几成、MFU 多少时是几秒、三段各占多少？换成 Wan2.1-14B 的 5 秒 720p，哪一项变了几个量级？[^q2]**

实践：`diffusion_ledger.py`——输入模型规格、分辨率 / 帧数、步数、CFG、硬件与 MFU，输出三段的 FLOPs、显存、时间与 LLM 对照。它是全系列唯一的配套脚本，后面每一篇在它的账上加一项交换。

### 3. 单卡执行：attention 后端、编译、FP8 / INT4 与 offload

[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)讨论不改变模型输出（或改变得可控）的单卡优化：**同一次前向，怎样让 MFU 从 40% 到 75%、显存从 32 GiB 到 12 GiB。**

这一篇会覆盖：

- 三段的显存不必同时在卡上：文本编码器算完就可以让出显存（CPU offload / 顺序加载），VAE 只在最后用；DiT 的 layerwise offload（只有两层在卡上、H2D 与计算重叠——视频模型上几乎免费，图像模型上会慢）；一张 24 GB 的 4090 跑 12B FLUX 的路径；
- attention 后端：FlashAttention-2 / 3、SDPA、xformers；**SageAttention** 把 Q·K 量化到 INT8 / FP8——为什么扩散模型能容忍 8-bit attention（误差被后续步的去噪吸收）而 LLM 的 decode 不行；
- `torch.compile` 与 CUDA graph：扩散是最适合编译的负载——形状固定、步数固定、每步相同；xDiT 实测 FLUX 单卡 6.71 → 4.30 s；代价是编译时间、动态分辨率下的重编译，以及 SGLang 的 breakable CUDA graph（固定分辨率的 DiT 段捕获、attention 与集合通信留在 eager）；
- 量化：Hopper 上 FP8 W8A8 的线性层 1.3–1.6×（ModelOpt / 在线 FP8）；**SVDQuant** 的 W4A4——低秩分支吸收权重与激活的离群值、Nunchaku 把低秩 kernel 融进 4-bit kernel、FLUX 显存 3.6× 缩减、4090 上 3× 加速；Blackwell 的 NVFP4；图像对 W4 比 LLM 更敏感，评测用 PSNR / LPIPS 而不是困惑度；
- VAE：解码器在全分辨率上的 fp32 特征图是显存峰值的来源，tiled / sliced 解码、视频 3D VAE 的时间分块与接缝；
- 融合：adaLN 的 scale / shift / gate、QK-norm + RoPE、GELU epilogue——SGLang 与 vLLM-Omni 各自的 fast path；
- 叠加顺序与收益表：bf16 eager → FA3 → compile → FP8 → INT4，每一步在 FLUX 1024² 上换回多少。

核心问题是：

> **一张 24 GB 的 RTX 4090 上，12B 的 FLUX.1-dev 放不放得下？放下之后 28 步几秒？把 FA3、compile、FP8、SVDQuant 依次加上，每步降到多少，哪一步开始图片可见地变了？[^q3]**

实践建议：用 diffusers 在一张卡上对同一个 prompt 与 seed 依次打开每项优化，记录每步耗时、峰值显存与对基线图的 PSNR / LPIPS，画出"加速比—质量"曲线。

### 4. 跨步冗余：TeaCache、First-Block Cache 一族的缓存与跳步

[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)进入扩散特有的第一类冗余：**相邻两个去噪步的网络输出很相似，能不能有的步不算？**

这一篇会覆盖：

- 为什么相似：采样是沿一条平滑的概率流 ODE 轨迹走，相邻步的输入 $$x_t$$ 与输出差别小；差别随 $$t$$ 不均匀——开头几步（决定构图）与结尾几步（决定细节）变化大、中间平缓；
- 谱系：DeepCache（U-Net 时代，复用跳连的高层特征）→ FORA / Δ-DiT（均匀间隔跳步）→ **TeaCache**（用时间步 embedding 调制后的输入的相对 L1 差预测输出差，多项式重标、累积、过阈值才全算）→ **First-Block Cache**（算第一个 block、看它的残差变了多少，没变就复用整个上一步的输出）→ **Cache-DiT** 的 DBCache（前 $$F_n$$ 个 block 全算、后面的按残差差决定）与 TaylorSeer（用泰勒展开外推而不是复用）→ MagCache（幅度比）→ AdaCache（逐层）；
- 命中率 → 加速比：$$\text{speedup} = T / (T_\text{full} + T_\text{hit} \cdot \epsilon)$$，FLUX 28 步阈值 0.4 命中约一半、端到端 1.5–2×；视频上到 4.4×（TeaCache 在 Open-Sora-Plan）；
- 质量代价与评测：VBench 掉 0.07%、对原图的 PSNR 30 dB 上下；伪影的形态（闪烁、细节丢失）与阈值扫描曲线；
- 交互：与 CFG（条件 / 无条件分支各自的缓存状态）、与序列并行（各卡的跳步决策必须一致——用同一个标量）、与 layerwise offload（跳过的层不用搬）、与**少步蒸馏互斥**（4 步之间没有冗余可利用）；首末步要保护；
- 实现：都不改单个模型的代码，在模型外面包一层——diffusers 的 `CacheMixin` / `HookRegistry`，vLLM-Omni 以 hook 挂上的 TeaCache / MagCache / StepCache / Cache-DiT 后端（`cache/selector.py`），SGLang 的 `runtime/cache/`（TeaCache 混入 DiT 基类 `CachableDiT`）与 Cache-DiT 集成，xDiT 的 `model_executor/cache/`（把 block 列表换成带缓存的包装模块）。

核心问题是：

> **FLUX 28 步，TeaCache 阈值取 0.4：命中多少步、端到端加速多少、对原图的 PSNR 掉到多少？同样的方法为什么在 FLUX.1-schnell 的 4 步上一步都省不下来？[^q4]**

实践建议：固定 prompt / seed / 分辨率，扫阈值 0.1–0.8，记录命中步的位置分布、总时间与 PSNR / LPIPS，观察命中集中在哪一段步、伪影从哪个阈值开始可见。

### 5. 视频：长序列 attention 的账与稀疏化

[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)讨论把"图像"换成"视频"后账的质变：**当 $$N$$ 从 4K 到 100K，$$4 L N^2 d$$ 超过 $$2 P N$$，负载从 GEMM 变成 attention，怎么办？**

这一篇会覆盖：

- 视频 token 账：3D VAE 时间 4× 空间 8×、patch 1×2×2，Wan 720p 81 帧 75,600 token、HunyuanVideo 129 帧 119K；attention 占比 38%（17 帧）→ 72%（81 帧）→ 80%（129 帧）；单卡 50 步二十几分钟；
- 全 3D attention vs 时空分解：为什么 2024 年后主流回到全 attention（时间一致性），代价就是这个 $$N^2$$；
- 稀疏化：**Sparse VideoGen**（在线 profiling 把 head 分成 spatial / temporal 两类、各用一种稀疏掩码，2.3×）→ SVG2（语义置换 + 动态 kernel）→ **Radial Attention**（静态 $$O(n \log n)$$ 掩码：注意力随时空距离能量衰减，窗口随时间距离减半；1.9×，配 LoRA 微调可把长度扩到 4×）→ **Sliding Tile Attention**（FastVideo，按 tile 滑窗）；与 block-sparse FlashAttention kernel 的关系——稀疏只有落到 kernel 的 block 粒度上才换回时间；
- 8-bit attention（SageAttention）在视频上的收益比图像大——因为 attention 占比大；
- 训练无关（SVG、STA）与需微调（Radial 的 LoRA）的分界；长度外推；
- 显存：激活随 $$N$$ 线性到十几 GiB、3D VAE 解码的峰值上百 GiB 必须分块；
- 叠加表：Wan 14B 720p 81 帧 50 步，在"稀疏 attention + 跨步缓存 + 多卡"各自与叠加下的时间（Amdahl：attention 稀疏 80% 时端到端最多 2.2×）。

核心问题是：

> **Wan2.1-14B 生成 5 秒 720p，一步的 attention 是多少 PFLOPs、占几成？把 attention 稀疏掉 80%，端到端加速多少？帧数加到 4 倍，账上哪一项变了 16 倍？**

实践建议：用 `diffusion_ledger.py --model wan --sweep` 看帧数与分辨率对 attention 占比的影响；有卡的话在 Wan 1.3B 上对比 dense / SageAttention / STA 的每步时间与 VBench 分项。

### 6. 多卡并行：序列并行、CFG 并行与 PipeFusion——为什么不是张量并行

[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)讨论多卡：**权重单卡放得下、单请求已经 compute-bound，多卡的目标是把一个请求的墙钟切短——该切什么？**

这一篇会覆盖：

- 为什么不是 TP：TP 每层两次 all-reduce、通信量 $$\propto N \cdot d$$，序列长时通信超过计算；且它解决的是"权重放不下"，扩散模型多数放得下；
- 三类并行：**图间**——data parallel（多请求）与 **CFG 并行**（条件 / 无条件两个分支放两组卡，恒为 2，通信只有每步末的一次小张量交换）；**图内**——序列并行：Ulysses（all-to-all 切 head）、Ring（P2P 切序列、与 FlashAttention 融合）、**USP**（两者组合，节点内 Ulysses、跨节点 Ring）；**层间**——**PipeFusion**（把 latent 切成 $$M$$ 个 patch、网络切成 $$N$$ 段流水线，还没算到的 patch 用上一步的 stale activation 做 KV 让流水线不等——利用的正是[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)的时间冗余；通信量最小，适合 PCIe / 以太网）与 DistriFusion（patch 并行 + 异步 all-gather 的 stale activation）；
- Parallel VAE：把解码器的输入 latent 切 patch 分卡、卷积边界用 halo 交换——解决 VAE 解码的显存峰值；
- 通信量公式与硬件：NVLink 节点内 USP 最优（xDiT：FLUX 4×H100 compile 后 1.63 s，2.6×）；PCIe / 以太网上 PipeFusion（两台 8×L40 用 ulysses 4 × pipefusion 4）；
- 混合并行的乘积 = GPU 数；CFG 2 × USP 4 vs USP 8 该怎么比（vLLM-Omni 的 8 卡候选矩阵）；
- 视频里 SP 是必需：不是为了快，是 14 GiB 的激活与十几分钟的单卡时间；
- 与训练侧的对照：Wan 的训练同样用 FSDP + SP，序列并行是 DiT 训练与推理共用的并行。

核心问题是：

> **8 张 H100 生成一张 FLUX 1024²，CFG 2 × Ulysses 4 与 TP 8 各通信多少字节、几秒？两台以太网互联的 8×L40 该选什么组合，为什么 PipeFusion 在这里赢？[^q5]**

实践建议：用 xDiT 或 SGLang Diffusion 在 2 / 4 / 8 卡上扫 Ulysses / Ring / CFG 并行的组合，对每种记录每步时间与 NCCL 时间占比，与通信量公式对账。

### 7. 少步与自回归：把步数变成系统参数

[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)讨论账上最大的那个乘数——步数——被算法侧改掉之后系统的变化：**当 28 步变成 4 步、当"一次生成整段视频"变成"一段一段流式生成"，前面五篇的哪些结论失效、哪些回归？**

这一篇会覆盖：

- 步数蒸馏与 guidance 蒸馏的系统含义（不推导方法，方法在算法地图 《[多模态（08）：Latent diffusion、DiT 与文生图配方](/latent-diffusion-dit-and-text-to-image-recipes.html)》）：FLUX.1-schnell 4 步无 CFG = dev 的 1/7 FLOPs，单卡 1 s；SD3-Turbo、LCM、DMD2 的 1–4 步；
- 失效的：跨步缓存（4 步之间没有冗余，首末步还要全算）、PipeFusion（依赖 stale activation 的相似性）、CFG 并行（没有 CFG 了）；仍有效的：attention 后端、编译、量化、序列并行；
- 形态变了：单卡亚秒 → 多卡的意义从延迟变为吞吐 → batch 开始有意义（小模型、少步下 GEMM 不饱和）→ 调度像 LLM 的 prefill 池；
- 实时交互：StreamDiffusion 的 stream batch——把处于不同去噪步的连续帧拼成一个 batch 一次前向；
- **自回归视频**：CausVid（把双向 DiT 改成因果、DMD 蒸馏到 4 步、按 chunk 生成、单卡 9.4 fps）→ **Self-Forcing**（训练时按推理方式 rollout、rolling KV cache、单张 4090 实时流式）→ Causal Forcing；
- **KV cache 的回归**：因果视频模型对已生成的 chunk 做 KV cache，每 chunk 的 KV 字节数、滑动窗口的长度、长视频的误差累积；服务形态从批任务变为**会话**——vLLM 系列的前缀缓存、会话状态、流式输出在这里重新出现；SGLang 的 `realtime/` 与 `layers/kvcache/`、vLLM-Omni 的 `diffusion_kv/` 与实验性的 `experimental/ar_diffusion/`（会话、按 chunk 流式输出）；
- 世界模型 / 交互式生成（LingBot World、Cosmos 一类）作为这条线的延伸。

核心问题是：

> **FLUX.1-schnell 4 步 vs dev 28 步：每张 FLOPs、单卡 QPS、哪些优化还有用？自回归视频模型每个 chunk 的 KV cache 多大、滑动窗口留几帧、为什么一个"没有 KV cache"的负载又需要 KV cache 了？[^q6]**

实践建议：对比 schnell 与 dev 在单卡上开 / 关 TeaCache 与 compile 的每张图时间；用 Self-Forcing 的开源实现看一次 chunk 生成的 KV 占用与逐 chunk 延迟。

### 8. serving 形态：请求、批、三段分离、附件、异步任务与成本

[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)把生成类前六篇的机制放进一个服务：**一个对外的生成 API 该怎样接请求、排队、分卡、算钱？**

这一篇会覆盖：

- 请求形态：T2I、I2I / 编辑（多一次 VAE 编码与参考图条件）、T2V、I2V、加 ControlNet / IP-Adapter / LoRA 的附件；参数 size / steps / cfg / seed **决定时长**——收到请求就知道它要几秒；
- 与 LLM serving 的对照表：无 KV、无 decode、时长确定、静态 batch 可行、抢占只在步边界有意义；
- 批处理的反直觉：compute-bound 下 batch 2 ≈ 2× 时间，吞吐几乎不变（视频永远 batch 1）；只有小模型 / 少步 / 小分辨率下 GEMM 不饱和时 batch 有收益；SGLang 的动态批处理（合并形状与参数兼容的请求）与 vLLM-Omni 的 step 级调度器；
- 调度：时长可预测 → 最短作业优先、按分辨率 / 步数分池、SLO 排队；抢占的价值与代价；
- **三段分离**：文本编码器（小、一次、可以 CPU 或独立）、DiT（主体）、VAE 解码（显存峰值、可以独立 stage 或 Parallel VAE）——vLLM-Omni 的 stage-based 部署与 OmniConnector、SGLang 的 disaggregation；SwiftDiffusion 把 ControlNet 做成独立服务、LoRA 用 bounded async loading（前 $$k$$ 步不加 LoRA、边算边加载）；
- 多 LoRA 服务：merge 与 unmerged 的代价、按请求切换、Nunchaku 的 4-bit + LoRA；模型级联（DiffServe：先小模型、判别器不过关再上大模型）；
- 异步任务 API：`/v1/images/generations` 同步返回 vs `/v1/videos` 创建 job + 轮询 + 对象存储，进度与中间预览；
- 成本：每张图 GPU·秒 → 价格（FLUX 1024² 在 H100 上 4–6 s，按 \$2.5 / 小时约半美分；视频几分钟）；扩缩容（队列长度、冷启动 = 加载几十 GiB 权重）；对 serving 平台的要求。

核心问题是：

> **一个 100 QPS 的 FLUX 1024² 服务需要多少张 H100？batch 有没有用？p99 怎样保证？为什么视频服务必须做成异步 job？**

实践建议：用 SGLang Diffusion 或 vLLM-Omni 起一个服务，用不同并发打 `/v1/images/generations`，记录吞吐与 p50 / p99 随并发的曲线，验证"batch 不提吞吐"。

### 9. 三个引擎的对照导读

[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)进入源码：**同一张 FLUX 图的请求，在 SGLang Diffusion、vLLM-Omni、xDiT 里各经过哪些进程、哪些类、哪些函数？**

这一篇会覆盖：

- 进程模型：xDiT 是 torchrun 起的 SPMD 进程、每个进程跑同一段 pipeline；SGLang Diffusion 是 HTTP server + scheduler + GPU worker（继承 SGLang 的结构）；vLLM-Omni 是 stage 进程（orchestrator / API 与 worker 可以分卡、分机）；
- pipeline 抽象：diffusers 的 pipeline 类是底座；SGLang 的原生 pipeline（`runtime/pipelines/`，stage 组合）与 diffusers 回退（默认 `--backend auto` 找不到原生实现时）；vLLM-Omni 的 `diffusion/models/` 适配器与 diffusers loader；xDiT 的 `xFuserPipelineBaseWrapper` 包装 diffusers pipeline；
- 并行组的建立：三者的 `parallel_state` 与 `GroupCoordinator`（都从 vLLM / Megatron 的写法演化而来）；USP 在 attention 层的接入点；CFG 并行在哪一层切；
- attention 后端的选择器；缓存 hook 的挂载点；量化与 LoRA 的加载路径；
- 调度器与 API：SGLang 的 scheduler 与动态批处理、vLLM-Omni 的 `StepScheduler` / `RequestScheduler` 与 OpenAI 兼容层、xDiT 只有 `entrypoints/launch.py` 的 FastAPI + Ray 示例；
- 分歧点：SGLang 把扩散塞进 LLM serving 的结构里（scheduler、kernel、warmup、CUDA graph 都复用）；vLLM-Omni 为全模态模型（LLM + DiT + TTS 串起来）设计 stage 流水线，扩散是其中一种 stage；xDiT 只做并行、不做 serving，是另两者并行方法的来源。

核心问题是：

> **一个 `/v1/images/generations` 请求从进 HTTP 到返回 base64，在三个引擎里各经过哪些函数？它们在进程模型、pipeline 抽象、并行组、调度上各做了什么不同的选择，为什么？[^q7]**

实践建议：在三个引擎里各跑一次同样的 FLUX 请求，打开 profiler，把每步的时间线对到本篇讲的函数上；对比三者在同一硬件、同一并行度下的每步时间。

### 10. 配置、评测与排障

生成类的最后一篇把前面八篇变成决策与运维：给定模型、分辨率、步数、GPU 与 SLO，推出配置；跑起来后怎样评测、坏了怎么查。

这一篇会覆盖：

- 配置推导顺序：模型 / 分辨率 / 步数 → 单卡够不够（显存与延迟 SLO）→ 单卡优化叠加（无损优先）→ 跨步缓存（有损、看质量预算）→ 并行度（延迟不够再切）→ batch / 实例数 / 分池；
- 性能评测方法：warmup 与编译排除在外、步级计时、三段分开、按分辨率 bucket；imgs/s/GPU 与延迟分开报；ABBA 交替测量；
- **加速的质量评测**：FID 不够用（对单图无意义、对模式坍缩不敏感）；对基线图的 PSNR / SSIM / LPIPS；ImageReward / HPSv2 / GenEval；视频用 VBench 与时间一致性；人工 A/B；阈值扫描曲线；
- 确定性：seed、确定性算子、并行度是否改变结果（SP 的 reduce 顺序）、编译 / CUDA graph 的漂移（SSIM 0.98 而非 bit-exact）；
- 常见故障：VAE 解码 OOM、FP8 的 NaN 与色偏、缓存阈值的伪影与闪烁、动态分辨率的重编译风暴、SP 度数不整除 token 数、LoRA 未生效或 scale 错、T5 长 prompt 截断、3D VAE 时间分块的接缝；每类的信号与排查路径；
- 可观测：每步耗时、缓存命中率、队列深度、GPU 利用率高不等于有效（eager 的小 kernel 也能把利用率打满）；

核心问题是：

> **一个 FLUX 服务上线后 p99 抬升 / 图片出现伪影 / 半夜 OOM，各先查什么？上线前该采集哪些信号才能十分钟内定位？[^q8]**

实践建议：为练手服务搭一个面板（每步耗时、三段时间、缓存命中率、队列、显存峰值），人为制造三类故障（换一个更激进的缓存阈值、发一批非常规分辨率、关掉 VAE tiling）并用面板定位。

### 11. 系列总结与通关自测

最后一篇不讲新内容：把十篇正文压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测——十道判断与计算、五道跨篇综合、若干道面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是十篇能不能连起来用；读完正文再做。

## 贯穿全系列的实践线

系列只有生成类的[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)有配套脚本：`ai-learning-labs` 的 `diffusion-inference-infra/diffusion_ledger.py`，一张能对任意模型、形状、步数、硬件给出三段 FLOPs / 显存 / 时间的账。后面各篇把新引入的机制用公式与表格记回这张账，不再单独给脚本——它们要验证的东西（每步毫秒、缓存命中率、通信时间、图片质量）都要在真实 GPU 上量，纸面模型给出的是量之前该期待的数字。各篇末尾的"实践建议"是给有卡读者的动手方向。

| 篇 | 动手做什么 | 要量出来的东西 |
|---|---|---|
| [《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html) | 四种请求与 E + PD 对比 | 纯文本 / 1 图 / 8 图 / 视频的首 token 延迟 · 同批 decode 的 token 间隔 · KV 占用 |
| [《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html) | 账本脚本（全系列唯一的配套脚本） | token 数 · 每步 FLOPs 拆分 · 三段显存与时间 · LLM 对照 |
| [《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) | 单卡叠加实验 | FA3 / compile / FP8 / INT4 逐项打开 · 每步 ms · 峰值显存 · PSNR / LPIPS |
| [《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html) | 阈值扫描 | TeaCache 阈值 0.1–0.8 · 命中位置 · 时间 · 质量曲线 |
| [《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html) | 帧数与稀疏对比 | ledger 的 --sweep · Wan 1.3B 上 dense / Sage / STA |
| [《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html) | 并行组合扫描 | 2 / 4 / 8 卡 Ulysses / Ring / CFG · 每步 ms · NCCL 占比 |
| [《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html) | 少步与流式 | schnell vs dev · Self-Forcing 的 chunk KV 与延迟 |
| [《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html) | 并发曲线 | 并发 1–16 打 /v1/images/generations · 吞吐与 p99 |
| [《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html) | 三引擎同一请求的时间线 | profiler 对函数 |
| [《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) | 面板与故障注入 | 三类故障定位 · 配置推导记录 |

Table: 贯穿全系列的实践线

源码阅读线（[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)的主体，其余各篇末尾的对照表指向这里）：

| 项目 | 阅读路径 |
|---|---|
| vLLM v0.27.1（理解类） | vllm/multimodal/ · v1/core/encoder_cache_manager.py · v1/worker/gpu_model_runner.py（_execute_mm_encoder）· distributed/ec_transfer/ · model_executor/models/{qwen2_5_vl,qwen3_vl}.py |
| diffusers v0.40.0 | src/diffusers/pipelines/ · models/transformers/ · hooks/（CacheMixin、group offload） |
| SGLang v0.5.19（理解类） | python/sglang/srt/：managers/mm_utils.py · mem_cache/multimodal_cache.py · disaggregation/encoder/ |
| SGLang v0.5.19（生成类） | python/sglang/multimodal_gen/：runtime/{pipelines,pipelines_core,distributed,layers/attention,cache,managers,entrypoints,realtime} |
| vLLM-Omni v0.28.0 | vllm_omni/diffusion/：{diffusion_engine.py,sched,worker,distributed,attention,cache,offloader,diffusion_kv,lora} |
| xDiT（2026-09-02 主线） | xfuser/：core/{distributed,long_ctx_attention,cache_manager} · model_executor/{pipelines,layers,cache} · parallel.py |

Table: 源码阅读线


## 前置要求与说明

### 前置要求

- 理解 LLM 推理引擎的基本机制：prefill 与 decode 的形态差别、KV cache 的字节数、连续批处理、TP 部署、roofline 与 MFU（[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)的[《Scheduler》](/scheduler-batch-and-fairness.html)、[《KV Cache》](/kv-cache-memory-core.html)与[《Multi-GPU》](/multi-gpu-scaling-strategies.html)等篇的内容；本系列每处对照都会先复述所需的最小集）；读[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)之前最好读过它的[《请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html)；
- 知道 Transformer 一层的 FLOPs 从哪来（$$2 P N$$ 与 $$4 N^2 d$$，[《现代 LLM 结构（02）：前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)）；
- 知道扩散模型在做什么：从噪声 latent 出发、网络预测噪声或速度、几十步去噪、VAE 解码、CFG 是两次前向（算法地图 《[多模态（06）：扩散模型（上）：DDPM——加噪、去噪与「预测噪声」](/diffusion-models-ddpm-score-matching-and-flow-matching.html)》、《[多模态（08）：Latent diffusion、DiT 与文生图配方](/latent-diffusion-dit-and-text-to-image-recipes.html)》的内容；本系列的[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)会用一节复述所需的最小集，不涉及数学）；
- 会用 diffusers 跑一个文生图 pipeline、读 Python 源码、用 profiler 看时间线；
- 一张 24 GB 以上的 GPU 用于实践；多卡与视频的内容以计算外推与公开数据为主。

不要求：

- 用过 SGLang Diffusion、vLLM-Omni 或 xDiT；
- 了解扩散模型的数学推导；
- 了解 CUDA 编程或 NCCL 内部。

### 框架与版本基线

- **vLLM v0.27.1**（2026-08-11）：理解类的引擎机制（encoder 预算与缓存、多模态 prefix cache、EC connector 与编码分离）；
- **diffusers v0.40.0**（2026-08-20）：模型定义、pipeline、调度器与 hook 接口的底座；
- **SGLang v0.5.19**（2026-09-03）的 `sglang.srt`（理解类：多模态 embedding 缓存、encoder-only / language-only 的编码分离）与 `sglang.multimodal_gen`（SGLang Diffusion）：原生 pipeline、USP / CFG 并行、Cache-DiT / TeaCache、动态批处理、breakable CUDA graph、disaggregation、realtime 会话；
- **vLLM-Omni v0.28.0**（2026-08-31）的 `vllm_omni.diffusion`：stage 分离的部署、TP / USP / Ring / CFG 并行、HSDP、VAE patch 并行、TeaCache / MagCache / Cache-DiT 后端、diffusion KV；
- **xDiT**（`xfuser`，无版本 tag，以 2026-09-02 的主线 commit `07572e7` 为准）：USP、PipeFusion、CFG 并行、Parallel VAE 的参考实现；
- 论文以其 arXiv 版本为准：xDiT / PipeFusion / USP、DistriFusion、TeaCache、SVDQuant、Sparse VideoGen 1 / 2、Radial Attention、CausVid、Self-Forcing、StreamDiffusion、SwiftDiffusion、DiffServe；
- 硬件以 **H100 SXM**（80 GB HBM3，BF16 dense 约 989 TFLOPS，3.35 TB/s）为默认分析对象，**RTX 4090**（24 GB，165 TFLOPS）作单卡 / 实时算例；理解类以 **Qwen2.5-VL-7B-Instruct**、**Qwen3-VL-8B-Instruct** 为算例；生成类以 **FLUX.1-dev**（12B）、**SD3-medium**（2B）、**Qwen-Image**（20B）为图像算例，**Wan2.1-14B**、**HunyuanVideo**（13B）为视频算例；给出的实测数字均注明来源（xDiT 与 SGLang Diffusion 的 benchmark 页、各论文），会因版本与集群而异。

三个引擎都在快速迭代，正文以**机制**为主：账、并行方法、缓存方法、量化方法、分离方式——这些在三个引擎里的写法已经趋同，比任何一个的 flag 稳定。源码引用只到目录与关键类 / 函数，不引用行号。


## 章节目录

1. [理解类负载：一张图在 LLM serving 里多花了什么——编码器的账、编码缓存与 E / P / D](/vlm-inference-what-an-image-costs-in-llm-serving.html)
2. [负载画像：一次生成在 GPU 上发生什么——三段流水线的 FLOPs、显存与时间账](/diffusion-inference-workload-anatomy-and-cost-ledger.html)
3. [单卡执行：attention 后端、编译、FP8 / INT4 与 offload](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)
4. [跨步冗余：TeaCache、First-Block Cache 一族的缓存与跳步](/timestep-redundancy-caching-and-step-skipping.html)
5. [视频：长序列 attention 的账与稀疏化](/video-diffusion-long-sequence-attention-and-sparsity.html)
6. [多卡并行：序列并行、CFG 并行与 PipeFusion——为什么不是张量并行](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)
7. [少步与自回归：把步数变成系统参数——蒸馏后哪些优化失效、KV cache 的回归、实时流式](/few-step-and-autoregressive-video-generation-systems.html)
8. [serving 形态：请求形态、批处理、三段分离、LoRA / ControlNet、异步任务 API 与成本](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)
9. [三个引擎的对照导读：同一张图的请求在 SGLang Diffusion、vLLM-Omni 与 xDiT 里各走过什么](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)
10. [配置、评测与排障：从一张卡的推导到一条伪影的排查](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)
11. [系列总结与通关自测](/diffusion-inference-infra-series-recap-and-self-test.html)


## 最终目标

读完这套系列之后，面对任何一个带图片的推理任务——无论是一个 VLM 服务的首 token 太慢、要上线一个新的生成模型、给现有服务降本、还是接手一个慢得莫名其妙的部署——读者应该能够回答：

| 接手一个生成服务时要回答的问题 | 去哪一篇 | 那一篇给的是什么 |
|---|---|---|
| 一个带图请求比纯文本多花多少？该限分辨率、开哪层缓存，还是把编码器拆出去？ | [《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html) | 编码器、prefill 与 KV 的增量，四层缓存各省什么，编码分离的判据 |
| 这次生成要多少 FLOPs、多少显存、几秒？瓶颈在算力还是别处？ | [《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html) | 一次生成的 FLOPs / 字节 / 秒三本账，以及四个放大器 |
| 单卡还能快多少？哪些优化不改图、哪些会改？ | [《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) | 哪些优化不改图、每一项各换回多少 |
| 几十步里有多少步可以不算？代价是什么？ | [《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html) | 命中率到加速比的换算，以及阈值的质量代价 |
| 视频为什么是 attention 负载？稀疏化能换回多少？ | [《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html) | attention 占比、稀疏化的 Amdahl 上限 |
| 该切序列、切 CFG 还是切流水线？NVLink 和以太网上答案为什么不同？ | [《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html) | 三类并行的通信量公式与硬件判据 |
| 蒸馏到 4 步之后系统怎么变？自回归视频为什么又要 KV cache？ | [《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html) | 少步后哪些优化失效、KV cache 为什么回来 |
| 服务该怎样排队、分卡、算钱？视频为什么是异步 job？ | [《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html) | 排队与分池、三段分离、每张图的成本 |
| 三个引擎各把这些放在哪？该选哪个？ | [《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html) | 三个引擎的分歧点与选型依据 |
| 配置怎么推？质量怎么测？坏了从哪查？ | [《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html) | 配置推导顺序、质量评测与四类故障的排查路径 |

Table: 十个问题与它们各自的那一篇

最终目标是三种能力：

1. **算账能力**：给定一个 VLM 请求的图片数与分辨率，算出编码、prefill 与 KV 的增量；给定生成模型、形状、步数、硬件，算出三段的 FLOPs / 显存 / 时间，判断瓶颈，并预估每一类优化能换回多少；
2. **选型与配置能力**：决定一个 VLM 服务要不要限分辨率、开哪层缓存、拆不拆编码器；为一个生成服务选引擎、定并行度、决定开哪些加速与它们的质量预算，并解释每个选择在账上的依据；
3. **运维能力**：为一个持续对外的生成服务设计评测、确定性、监控与告警方案，在图片质量、延迟与成本三方都可能出问题的前提下把每张图的成本维持在可解释的水平。

这是 AI-Infra 引擎层里推理这条主线的**另一半**：同样是"把一个模型的前向跑得快、稳、省"。图片作为输入时，LLM serving 的答案都还成立，只是账变大了、多了一段可以拆出去的编码；图片作为输出时，负载从 memory-bound 换成了 compute-bound，几乎每一个答案都换了。

[^q0]: 理解类该长成一个**多了编码段的 LLM serving 系统**：VLM 只是在 LLM 前面加了一个只跑一次、compute-bound 的视觉编码器，主体仍是 memory-bound 的 decode，所以 KV cache、连续批处理、PD 分离全部成立；要补的是编码器的预算、编码结果的缓存与编码阶段的单独部署，以及图片让 prefill 与 KV 大一个量级之后的并发账。生成类该长成一个**compute-bound 批任务**的系统：LLM 的生成是一次前向出一个 token、串行几百次、每次读一遍权重（memory-bound），所以 KV cache、连续批处理、投机解码、PD 分离都在对付「每步读权重」；扩散的生成是一次前向处理整张 latent 的几千到十几万个 token、重复几十步、每步同样读一遍权重——单请求算术强度就是 LLM decode 的几千倍，batch 对吞吐几乎无益，没有跨步缓存可用（除文本编码器输出），请求时长在收到的那一刻就完全确定。于是瓶颈在算力而不是带宽，优化的是 FLOPs（跨步缓存、稀疏 attention、步数蒸馏）与 MFU（编译、量化、FA3）而不是字节；多卡是为了把一个请求的延迟切短而不是装下权重，所以用序列并行而不是张量并行；调度面对的是可预测的批任务，所以是队列与 SLO 而不是连续批处理。
[^q1]: 编码一张 1024² 图约 7.7 TFLOPs（ViT 32 层、5476 个 patch，28 层 window attention、4 层全注意力），相当于 590 个文本 token 的 prefill，H100 上约 17 ms；这张图在 LLM 里还要占 1369 个 token 的 prefill（约 41 ms）与 75 MiB 的 KV。8 张图（11,152 个 token）首 token 前约 520 ms、KV 610 MiB；1 分钟视频按 2 fps、448² 是 15,360 个 image token，首 token 前约 750 ms、KV 851 MiB；编码器在三种请求里都约占首 token 前计算的四分之一。缓存有四层，键都是 `mm_hash`：processor cache 省预处理，encoder cache 省编码但只活到 prefill 完，多模态 prefix cache 省编码、prefill 与重复的 KV（要求前缀与图的位置都相同），EC connector 跨实例省编码。多图、视频、纯文本占多数时值得把编码器单独部署（8 张图在 4 个编码实例上并行编码，首 token 约 521 → 427 ms，同批 decode 不再等编码）；单张小图只省 3 ms，不抵一次网络往返。详见[《理解类负载》](/vlm-inference-what-an-image-costs-in-llm-serving.html)。
[^q2]: 1024² 经 VAE 8× 压缩再 2×2 patch，是 4096 个 image token 加 512 个文本 token，共 4608 个。每步 FLOPs 是线性项 $$2 P_\text{tok} N$$ 加 attention 项 $$4 L N^2 d$$：$$P_\text{tok}$$ 是一个 token 真正经过的参数量，FLUX 是 6.45B 而不是全部 11.9B（用全部参数算会高估 85%），线性项约 59 TFLOPs；attention 项（57 层、$$d = 3072$$）约 15 TFLOPs；一次前向合计约 74 TFLOPs。FLUX.1-dev 经过 guidance 蒸馏，不跑 CFG 的两个分支，28 步合计约 2.1 PFLOPs；H100 按 MFU 0.45 算每步约 167 ms、28 步约 4.7 秒。三段：文本编码一次前向约 22 ms；去噪占约 97% 的时间；VAE 解码的 FLOPs 只占 0.2%，但全分辨率 fp32 特征图让它最容易成为显存峰值。换成 Wan2.1-14B 的 5 秒 720p：81 帧经 3D VAE 得到 21 个 latent 帧、每帧 3600 个 token，共 75,600 个 token，是一张 1024² 图的 18 倍，attention 项涨约 340 倍、成为主导（约 650 PFLOPs，单卡约 24 分钟）——这就是[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)稀疏 attention 的由来。`diffusion_ledger.py` 把这些算成表。
[^q3]: bf16 下三段合计 31.5 GiB，24 GB 放不下；但三段不必同时在卡上：DiT 段只要 22.2 GiB 权重加 0.3 GiB 激活，文本编码器算完搬回 CPU、VAE 最后再加载并 tiling，就放得下（余约 1.5 GB，2048² 会溢），代价是每次生成多搬约 31 GiB 权重、约 1.3 秒。量化到 SVDQuant INT4 后 DiT 只有 6.5 GiB，三段可以全部常驻。加速的顺序是无损在前、有损在后：attention 后端与 `torch.compile` 不改图片，其中编译是最大的一项无损收益；FP8 的收益来自 Tensor Core 峰值而不是字节，只对线性层生效，是 1.3–1.5× 而不是 2×；SVDQuant 的 INT4 在 4090 上约 3×。FP8 与 INT4 是有损手段，要对着固定 seed 的基线图逐项测 PSNR 再决定开到哪一步；各步的每步耗时与画质曲线见[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)。
[^q4]: TeaCache 仓库对 FLUX 的推荐档位是阈值 0.25 / 0.4 / 0.6，对应约 1.5 / 1.8 / 2.0×。阈值 0.4 时 28 步里约 16 步全算、12 步复用，加速比 $$28 / 16 \approx 1.75\times$$，compile 后的基线 4.30 s 降到约 2.4 s。命中集中在第 5–22 步的中段，首末步强制全算：开头决定构图、结尾补细节，相邻步的输出差 20–40%，中段只差 5–10%。画质损失随阈值上升，PSNR 曲线见[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)。FLUX.1-schnell 的 4 步一步都省不下来：步数蒸馏之后每一步都在轨迹的转折点，相邻步相对差 50% 以上，任何阈值都不命中——跨步缓存吃的是「步数多、相邻步像」这个冗余，少步模型没有这个冗余。
[^q5]: 先纠正题目里的组合：FLUX.1-dev 不跑 CFG，「CFG 2」用不上，8 卡实际是 Ulysses 8（或 Ulysses 4 + DP 2）；有 CFG 的模型（如 Qwen-Image）才是 CFG 2 × Ulysses 4，两组之间每步只交换约 0.5 MB 的预测。通信量：**TP 8** 每层两次 all-reduce，每卡约 98 MB / 层，57 层共 5.6 GB / 步，NVLink 上约 19 ms，且在关键路径上；**Ulysses 8** 每层四次 all-to-all，每卡约 12 MB / 层，共 0.7 GB / 步，约 2–3 ms。端到端：xDiT 实测 Ulysses 4 为 1.63 s（4 卡 2.63×），8 卡约 1.0–1.2 s。TP 切的是权重，对放得下、已经 compute-bound 的负载没有好处，只在装不下时才是首选。两台以太网互联的机器上，Ring 跨以太网每步要传约 1.6 GB、约 0.5 s，不可行；**PipeFusion** 对还没算到的 patch 用上一步的 stale K / V 让流水线不等，通信量与层数无关，每步约 28 MB、约 10 ms，所以它赢。详见[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)。
[^q6]: schnell 4 步、不跑 CFG：DiT 段 $$4 \times 74.3$$ T ≈ 0.30 PFLOPs，是 dev（28 步，约 2.1 PFLOPs）的 1/7，另加文本编码器 4.9 T 与 VAE 5 T。H100、MFU 0.45 下约 0.80 s 一张，单卡约 1.25 张 / 秒，dev 是 0.21 张 / 秒。还有用的优化：attention 后端、`torch.compile` 与 CUDA graph（更重要了）、FP8 / INT4、序列并行（意义变为高分辨率与吞吐）、Parallel VAE；失效的：跨步缓存（4 步没有冗余）、PipeFusion / DistriFusion（stale K / V 误差大）、CFG 并行与 CFG gating（没有 CFG）。文本编码器加 VAE 的占比从 2.6% 升到 15.6%，batch 与 DP 开始有意义。自回归视频模型（CausVid、Self-Forcing 一类）把双向 DiT 改成因果、按 chunk 生成：已生成 chunk 的 K / V 不再变化，缓存它就省掉重算，所以一个「没有 KV cache」的负载又需要 KV cache；随之回来的还有滑动窗口、分页驻留、流式输出、会话状态与不可预测的时长。每个 chunk 的 KV 大小与窗口留几帧的算法见[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)。
[^q7]: 三个引擎的路径：**diffusers**（单进程）HTTP 层自己写 → `FluxPipeline.__call__` 顺序执行文本编码 → 去噪循环 → VAE → 编码 base64，无调度、并行靠 `device_map` 或 xDiT 外挂；**xDiT**：入口 → 一个 launcher 起 $$n$$ 个进程、每个进程持有并行组（CFG / Ulysses / Ring / PipeFusion 的组合由 `xFuserArgs` 决定）→ 包装过的 pipeline 在每层 attention 处插入 all-to-all / P2P → rank 0 收集结果返回；**SGLang Diffusion / vLLM-omni 一类**：HTTP server（FastAPI）→ 请求进队列 → scheduler 按 SLO 与资源选请求、三段（编码、去噪、VAE）可放到不同进程 / 卡上异步衔接 → worker 进程持有 TP / SP 组与编译好的模型执行去噪 → 结果经 ZMQ / 共享内存回到 server。选择的差异源于定位：diffusers 是模型库（正确与可读优先）、xDiT 是并行推理库（把一个请求切到多卡、延迟优先）、SGLang / vLLM 系是服务引擎（进程隔离、队列、三段分离与吞吐优先）。[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)对同一硬件、同一并行度逐个 profile。
[^q8]: **p99 抬升**先查排队（队列长度、到达分布是否变了、有没有非常规分辨率 / 步数的请求把一张卡占了几十秒）→ 再查每步耗时是否变化（编译缓存失效、缓存命中率下降、显存碎片触发 offload）→ 最后查三段中哪一段变长（文本编码器 offload、VAE 解码的 tiling）。**图片伪影**先查缓存阈值与跳步设置（TeaCache 阈值被调激进、少步模型误开缓存）→ 量化 / 精度路径是否变化 → 分辨率是否超出模型训练范围 → 调度器与 seed 是否按请求正确传递。**半夜 OOM**先查非常规分辨率 / 帧数的请求（显存随 $$N$$ 与 $$N^2$$ 涨）→ VAE tiling 是否被关 → 并发与批大小 → 显存碎片与泄漏（长时间运行后的分配器高水位）。上线前要采的信号：每请求的分辨率 / 步数 / 帧数、队列长度与等待时间、每步耗时、三段各自的耗时、缓存命中率、显存峰值与分配器统计、GPU 利用率与 MFU、每张图的质量抽检（PSNR 对参考 / 伪影分类器）——有这面板，三类故障都能十分钟内定位。[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)建议人为制造这三类故障练习。
