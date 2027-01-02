---
layout: post
title: 高效推理与压缩（算法侧）：解码、投机、量化与 KV（总纲）
subtitle: "Efficient Inference and Model Compression: The Algorithm Side"
tags: [AI, LLM, Inference, Quantization]
catalog: true
updated: 2027-01-02
date: 2026-04-20 22:00:00
---


## 内容简介

《高效推理与压缩（算法侧）》是一组共六篇的系列文章，对应[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)的第 L6 层。它面向已经理解 Transformer 的成本结构（[《现代 LLM 结构》](/llm-architecture-evolution-roadmap-from-gpt2.html)）、并且做过或准备做后训练（[《后训练》](/post-training-from-sft-to-verifiable-rewards.html)）的读者，回答的是一个部署前必然遇到的问题：**不改硬件、不改推理引擎，怎么让同一个模型更快、更小、更便宜——以及每种办法让模型的输出改变了多少[^q0]**。

"推理优化"这个词下面混着两类完全不同的东西。一类改变**模型或解码过程**：量化把权重从 16 bit 变成 4 bit，投机解码让一次前向产出多个 token，KV 驱逐丢掉一部分缓存，剪枝删掉一部分参数。另一类改变**调度与内存管理**：PagedAttention、continuous batching、chunked prefill、PD 分离。前一类是算法工程师的工作——每一种都要回答"输出分布变了没有、变了多少、在哪类输入上变得最多"；后一类是推理引擎的工作，模型不知道它们的存在，输出分布也不因它们改变。这个系列只讲前一类；后一类在 Infra 地图的[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)系列里。

系列按"改什么"分四条线：**改解码过程**（decoding strategy、constrained decoding、speculative decoding）、**改权重表示**（PTQ（post-training quantization，训练后量化）、QAT（quantization-aware training，量化感知训练）与低比特）、**改 KV**（KV quantization、eviction（驱逐）与 sparse attention）、**改结构**（pruning（剪枝）、layer pruning 与小模型配方）。每条线用同一把尺子衡量：分布是否改变、收益的区间在哪里、代价是什么。

| 篇 | 主题 | 改什么 | 分布是否改变 |
|---|---|---|---|
| 一 | 解码策略、采样与约束生成 | 从分布里怎么取 | 有意地改变——采样参数就是在改分布 |
| 二 | 投机解码：草稿、接受率与树 | 一次前向产出几个 token | 不变（拒绝采样保证） |
| 三 | 训练后量化：误差模型、GPTQ、AWQ 与旋转 | 权重（与激活）的表示 | 变，量化误差；可控 |
| 四 | 量化感知训练、低比特与量化模型的评测 | 训练时就按低比特学 | 变，但训练把误差学回去一部分 |
| 五 | KV cache 压缩：量化、驱逐与稀疏 attention | 缓存的表示与数量 | 量化：小变；驱逐与稀疏：可能大变 |
| 六 | 剪枝、深度缩放与小模型配方 | 参数的数量与结构 | 变，需要再训练恢复 |

Table: 系列六篇各改成本公式的哪一项

读完这个系列，面对一个训好的模型与一个部署预算，读者应该能够回答：用哪种量化、量化到几位、精度损失在哪类任务上出现；投机解码在这个负载上有没有收益、草稿从哪来；KV 要不要压、压哪一部分；以及一个 70B 模型怎么变成一个能用的 8B——各自的代价是什么、怎么评测它们。


## 缩写

{% include glossary-table.html series="efficient-inference" %}

## 为什么写这个系列？

### 部署是算法工作的最后一步，而且越来越贵

训练一个模型是一次性的成本，推理是持续的成本。《预训练》的[《Scaling law》](/scaling-laws-and-compute-optimal-training.html)算过：当服务的 token 数达到训练 token 数的量级时，推理成本超过训练成本；一个被广泛使用的模型，一生中推理的 FLOPs 是训练的几倍到几十倍。这使得"让同一个模型的推理便宜一半"与"训一个便宜一半的模型"有同等的价值，而前者不需要重新训练。

同时，模型部署的地方在变多：数据中心的 H100，笔记本上的 GPU，手机上的 NPU。同一个模型要以不同的精度、不同的大小出现在不同的地方——Llama 3.2 的 1B / 3B 有官方的 QLoRA 与 QAT 版本；Gemma 3 发布了 QAT 的 INT4 检查点；Qwen 的每一代都有 GPTQ / AWQ / GGUF 的官方量化。压缩不再是部署工程师的事后处理，而是模型发布的一部分，需要算法工程师在训练阶段就设计。

### 每种方法都改变了模型，只是程度不同

**除了投机解码，所有的推理优化都改变了模型的输出**。量化到 4 bit 的模型在困惑度上只差 0.1，但在长上下文检索、多步推理、低资源语言上的退化可能是几个点到十几个点；KV 驱逐在摘要任务上无损，在"大海捞针"上直接失败；层裁剪去掉 25% 的层困惑度只升一点，下游任务掉一半。这些退化是**分布不均匀**的——它们集中在某些能力上——而常用的评测（困惑度、MMLU）恰好对它们不敏感。

所以这个系列的每一篇都有一节讲"怎么评"。一个压缩方法在论文里报告的"精度损失 < 1%"，要问：在哪个指标上、哪类任务上、什么协议下。这是 《[后训练（08）：评测：benchmark、LLM-as-judge、Arena 与污染](/evaluating-llms-benchmarks-judges-and-contamination.html)》评测方法论在这一层的直接应用。

### 算法侧与系统侧的分界需要说清楚

一个常见的误分类是把 PagedAttention、continuous batching 归入"推理算法"。它们不是——它们是内存管理与调度，对模型透明。反过来，量化 kernel（Marlin、Machete）、投机解码在引擎里的实现（vLLM 的 `vllm/v1/spec_decode`）、KV 量化的存储格式，是系统工作，但它们**实现**的是本系列讲的算法。分界线是：**算法决定"算什么"，系统决定"怎么算得快"**。算法工程师需要知道系统侧的约束——比如 W4A16 的收益只在 memory-bound 区间兑现（[本系列《训练后量化：误差模型、GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)第二章，依据是[《现代 LLM 结构》的《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)的 Roofline）、投机解码在大 batch 下反而变慢——因为这些约束决定了算法的适用范围；但不需要写 kernel。

### 现有材料的断层

量化、投机解码、KV 压缩、剪枝各有几十篇论文和几个流行的工具，但很少被放在一起讲清楚彼此的关系：量化与投机解码可以叠加，但转折 batch 变小；KV 量化与 KV 驱逐解决的是同一个内存问题的不同侧面；剪枝之后必须蒸馏，而蒸馏是《后训练》讲的方法。工具的文档（AutoGPTQ、llama.cpp、bitsandbytes）讲怎么用，不讲为什么这样做、什么时候不该用。这个系列试图补上"为什么"与"什么时候"。


## 适合哪些读者？

### 读完《现代 LLM 结构》《后训练》，准备把模型部署出去的算法学习者

这是主要读者。你知道模型的 FLOPs 与字节怎么算，做过 SFT 或 DPO，现在要把一个 7B 或 70B 的模型放到有限的 GPU 上服务，或者放到端侧。你需要知道每种压缩方法在数学上做了什么、在哪类输入上会出问题、怎么在自己的评测集上验证。系列按顺序读。

### 已经在用量化工具、但对原理与选型生疏的工程师

你用过 GPTQ 或 AWQ，知道 GGUF 的 Q4_K_M，但不清楚 GPTQ 的 Hessian 在补偿什么、AWQ 的 α 为什么是 0.5 附近、为什么有的模型量化后在某类任务上崩了。[《训练后量化》](/post-training-quantization-gptq-awq-and-rotation.html)与[《量化感知训练、低比特与量化模型的评测》](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html)是为你写的：从量化误差的统计模型出发推导每种方法，最后一章讲怎么评一个量化模型。

### 做推理模型、被解码长度与成本困扰的工程师

推理模型的输出是几千到几万 token，解码成本主导一切。[《投机解码》](/speculative-decoding-drafters-acceptance-and-trees.html)讲长输出上的投机收益，[《KV cache 压缩》](/kv-cache-compression-quantization-eviction-and-sparse-attention.html)讲 KV 在长序列上的压缩，[《解码策略、采样与约束生成》](/decoding-strategies-sampling-and-constrained-generation.html)讲采样参数对推理模型评测的影响，这三篇直接相关。

### Infra 工程师，想知道引擎里那些算法从哪来

你在 vLLM 系列里见过 `speculative_config`、`quantization="awq"`、`kv_cache_dtype="fp8"`，想知道背后的算法怎么选、为什么有效。这个系列是那些开关的算法侧说明；反过来，《现代 LLM 结构》的[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)与[《投机解码》](/speculative-decoding-draft-verify-and-payoff.html)，以及 vLLM 系列的[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)（低精度推理一章）和[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)（投机解码），是本系列的系统侧对应。


## 系列的整体主线

系列的主线是一个问题：**推理的成本由什么决定，每种方法改变了其中哪一项，代价是什么。** 一次 decode 步的时间由权重字节、KV 字节、算力三项决定（《现代 LLM 结构》的[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)与《现代 LLM 结构》的[《MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html)）；产出一个 token 的成本还要乘上"每次前向产出几个 token"的倒数。四条线各改其中一项：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 215}}}%%
%% 图：系列的整体主线：每 token 的成本由权重字节、KV 字节、算力与每次前向产出的 token 数决定，四条线各改其中一项
flowchart TB
    COST["<b>每 token 的成本</b><br/>= (权重字节 + KV 字节) / 带宽 ÷ 每次前向产出的 token 数<br/>+ 算力项"]
    DEC["<b>改解码过程（一、二）</b><br/>• 采样与约束：改分布，不改成本<br/>• 投机解码：每次前向产出多个 token"]
    WQ["<b>改权重表示（三、四）</b><br/>• PTQ / QAT：权重字节 ÷ 4<br/>• W8A8 / FP8：算力项也变"]
    KV["<b>改 KV（五）</b><br/>• KV 量化：KV 字节 ÷ 2–4<br/>• 驱逐 / 稀疏：KV 数量 ÷ k"]
    ST["<b>改结构（六）</b><br/>• 剪枝 / 层裁剪：参数数量 ÷ k<br/>• 小模型配方：从头或蒸馏"]
    EVAL["<b>评测（每篇末）</b><br/>• 分布变了多少<br/>• 在哪类输入上<br/>• 困惑度掩盖了什么"]
    COST --> DEC
    COST --> WQ
    COST --> KV
    COST --> ST
    DEC --> EVAL
    WQ --> EVAL
    KV --> EVAL
    ST --> EVAL

    classDef line fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    classDef ev fill:#e8f4ff,stroke:#2e6da4,stroke-width:2px,color:#222
    class DEC,WQ,KV,ST line
    class EVAL ev
```

四条线可以叠加，但叠加的收益不是相乘：量化后的模型做投机解码，验证前向更早进入 compute-bound；KV 量化与 KV 驱逐都在减少 KV 字节，第二个的边际收益取决于第一个做了多少；剪枝后的模型再量化，两种误差叠加。[《系列总结与通关自测》](/efficient-inference-series-recap-and-self-test.html)第三章按"分布改变多少、改成本公式的哪一项、收益止于哪个区间"把六篇连起来对照。

**贯穿六篇的三条线索**：

- **推导线**：拒绝采样的分布等式（[《投机解码》](/speculative-decoding-drafters-acceptance-and-trees.html)，从 [《现代 LLM 结构》的投机解码篇](/speculative-decoding-draft-verify-and-payoff.html) 的证明出发讲怎么提高接受率）、量化误差的统计模型与 OBS 的拉格朗日推导（[《训练后量化》](/post-training-quantization-gptq-awq-and-rotation.html)）、STE 的梯度与 NF4 的分位推导（[《量化感知训练、低比特与量化模型的评测》](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html)）、KV 离群值的通道结构（[《KV cache 压缩》](/kv-cache-compression-quantization-eviction-and-sparse-attention.html)）、OBS 在剪枝上的形式（[《剪枝、深度缩放与小模型配方》](/pruning-depth-scaling-and-small-model-recipes.html)）——每种方法的目标函数都能写出来。
- **成本线**：每种方法改了成本公式的哪一项、收益区间在哪（回到 Roofline）、量化的元数据占多少字节、草稿模型训练要多少算力、剪枝 + 蒸馏比从头训省多少 token。
- **评测线**：每种方法的退化集中在哪类任务、用什么评测能看到、公开报告里的"无损"在什么协议下成立。


## 章节结构与分章导读

### 1. 解码策略、采样与约束生成

这一篇讲的是"从模型给出的分布里怎么取一个 token"——它不改变成本，但决定了模型表现出来的行为，也决定了评测的数字。

**为什么放在第一篇**：后面每一篇都要评测"输出分布变了多少"，而采样参数本身就是在改分布；不先把它说清楚，量化前后的比较就混进了采样的随机性。

**核心内容**：greedy 与 beam search 的搜索账，为什么 beam 在开放生成上失效（长度偏差、重复）；temperature 对分布熵的影响的推导；top-k、top-p、min-p 各自裁掉分布的哪一部分，为什么 min-p 在高温度下更稳；重复惩罚的三种形式（presence、frequency、repetition）的数学与副作用；约束解码（结构化输出）的原理——把语法编译成状态机，每步把不合法的 token 掩掉，outlines / xgrammar 的两种编译策略与它们的预处理成本；采样参数对评测的影响：pass@k 与 temperature 的关系、推理模型为什么在 greedy 下变差、RL 训练时的采样温度与推理时的一致性。

**要回答的问题**：同一个模型，temperature 从 0.6 调到 1.0，pass@1 与 pass@64 各怎么变？为什么？[^q1]

### 2. 投机解码：草稿、接受率与树

《现代 LLM 结构》的[《投机解码》](/speculative-decoding-draft-verify-and-payoff.html)已经证明了拒绝采样保证分布不变、推出了期望接受长度与 Roofline 决定的收益区间。这一篇从那里继续：**怎么把接受率提上去、怎么把草稿成本压下去、树状草稿怎么验证**。

**核心内容**：接受率就是 $$1 - \text{TV}(p, q)$$，因此提高接受率就是让草稿分布接近目标分布——草稿模型的训练目标应该是蒸馏（《[后训练（07）：蒸馏：logits 级、序列级与 on-policy](/knowledge-distillation-for-llms.html)》），而且是 on-policy 的；Medusa 的多头结构、训练方式（自蒸馏）与各头接受率递减的原因；EAGLE 从 token 级到特征级起草的动机、它的训练目标（特征回归 + token 损失）、EAGLE-2 的动态草稿树与 EAGLE-3 的多层特征融合与训练时测试；树状草稿的验证——tree attention 的 mask、多条路径的接受规则、期望接受长度在树上的形式；MTP 头作为草稿（DeepSeek-V3）与作为训练目标（[《现代 LLM 结构》的 MTP 篇](/multi-token-prediction-mtp.html)）的两种身份；一次 forward 猜完一段的 DFlash，以及补上位置依赖、按负载决定验证几个的 DSpark；n-gram / prompt lookup 在有复制的任务上的免费收益；温度对接受率的影响；何时投机反而变慢——大 batch、短输出、草稿与目标不匹配；草稿模型的评测：接受长度、每 token 延迟、与目标的一致性检验。

**要回答的问题**：为什么 EAGLE 的接受率高于 Medusa 而草稿成本差不多？[^q2]一个 70B 模型该用什么草稿？[^q3]DFlash 看不到自己刚猜的 token，为什么还能比 EAGLE-3 快？[^q4]

### 3. 训练后量化：误差模型、GPTQ、AWQ 与旋转

《现代 LLM 结构》的[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)给出了 decode 的 Roofline。这一篇先用它算量化省多少、什么时候省得到（W4A16 的收益区间、交叉点 B ≈ ridge/4、W8A8 与 W4A16 的位置），再往下挖：**量化误差从哪来、为什么 RTN 到 4 bit 就不够、每种方法在最小化什么、离群值怎么处理**。

**核心内容**：量化误差的统计模型——均匀量化的噪声方差 $$\Delta^2/12$$、裁剪与舍入的权衡、最优裁剪阈值；误差怎么通过层传播、为什么某些层敏感；RTN 在 4 bit 失败的原因——权重的重尾分布与 group 内的动态范围；OBS 的拉格朗日推导与 GPTQ 的列顺序、act-order、group size 的选择及元数据字节账；AWQ 的 α 搜索与它为什么等价于保护显著通道；SmoothQuant 的 α 与激活离群的模型规模依赖；旋转方法（QuaRot、SpinQuant）——用 Hadamard 旋转把离群值摊平、为什么旋转不改变输出、它让 W4A4 成为可能；浮点格式的低比特：FP8、MXFP4 / NVFP4 的微缩放块与它们和整数格式的精度对比；校准集的选择与过拟合；per-tensor / per-channel / per-group 的精度—开销权衡。

**要回答的问题**：一个 4-bit 量化模型比 16-bit 慢在哪、快在哪？[^q5]为什么同样是 4 bit，有的模型几乎无损、有的崩掉？[^q6]

### 4. 量化感知训练、低比特与量化模型的评测

PTQ 到 4 bit 是当前的舒适区；再往下（3 bit、2 bit、三值）或者要激活也量化到 4 bit，就需要训练参与。这一篇讲**训练怎么把量化误差学回去**，以及**怎么评一个量化模型**。

**核心内容**：STE（straight-through estimator）的梯度推导与它为什么"能用"；LSQ 让 scale 可学习的梯度；QAT 的成本——全量 QAT 一遍相当于一次继续预训练、只 QAT 最后阶段的折中；QLoRA 的 NF4——为什么按正态分位数放格点、双重量化的字节账、它与 LoRA 的组合；Llama 3.2 与 Gemma 3 的 QAT 配方；BitNet b1.58 的三值权重——它的训练怎么稳定、推理时的乘法变成加法、它是否兑现了承诺；量化 + 蒸馏（教师是全精度的自己，《[后训练（07）：蒸馏：logits 级、序列级与 on-policy](/knowledge-distillation-for-llms.html)》）；评测——困惑度为什么掩盖任务退化、量化对长上下文与多步推理的不均匀影响、低资源语言与代码上的敏感性、KL 到全精度模型作为直接度量、Llama 3 / Qwen 2.5 系列公开的量化报告怎么读。

**要回答的问题**：困惑度只升 0.1 的 4-bit 模型，在什么任务上会掉 5 个点？[^q7]怎么在部署前发现？[^q8]

### 5. KV cache 压缩：量化、驱逐与稀疏 attention

长上下文与长输出让 KV cache 成为推理内存的主体（《现代 LLM 结构》的[《Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)的账）。结构级的办法——GQA、MLA——在训练时就定了；这一篇讲**训好之后**还能对 KV 做什么。

**核心内容**：KV 的数值结构——key 的离群值集中在固定通道、value 没有——所以 KIVI 对 key 按通道、对 value 按 token 量化；KV 量化到 2 bit 的误差怎么影响 attention 分数（softmax 前的误差被放大）；驱逐——StreamingLLM 的 attention sink 现象与解释（[《现代 LLM 结构》的长上下文篇](/long-context-cost-and-structural-remedies.html)已介绍现象，这里讲为什么第一个 token 会成为 sink）、H2O 的累计注意力打分、SnapKV 用 prompt 尾部的注意力选 KV、PyramidKV 按层分配预算；驱逐在"大海捞针"上的失败与原因；token 合并；跨层共享 KV（CLA、YOCO）；训练时就稀疏的 attention——NSA 与 MoBA 的块选择、它们怎么让选择可微、与推理时的一致性；prompt 压缩（LLMLingua 一类）作为另一条路。

**要回答的问题**：128K 上下文的 KV 从 40 GiB 压到 10 GiB，哪种办法在哪类任务上安全？[^q9]

### 6. 剪枝、深度缩放与小模型配方

最后一条线改的是参数的数量。这一篇讲**删掉一部分参数之后模型还剩多少、怎么恢复**，以及它与"直接训一个小模型"的对比。

**核心内容**：非结构化剪枝——幅度剪枝、Wanda（权重 × 激活）、SparseGPT（OBS 在剪枝上的形式，与 GPTQ 同一套数学）；2:4 结构化稀疏在硬件上兑现的条件；结构化剪枝——层裁剪（ShortGPT 的 Block Influence、为什么中后层最"多余"）、宽度剪枝（Sheared LLaMA 的可学习 mask）、MoE 的专家剪枝；剪枝后的恢复——为什么必须蒸馏、Minitron 的"剪枝 + 蒸馏"流水线与它的算力账（94B token 对 15B 从头训的 8T 省 85 倍，论文口径至多 40 倍）；小模型配方对照——Llama 3.2 1B / 3B、Qwen2.5-0.5B、Gemma 3 1B、SmolLM、MobileLLM 各自怎么得到、深而窄还是浅而宽。

**要回答的问题**：剪掉 25% 的层，困惑度只升 0.3，为什么下游任务掉一半？[^q10]蒸馏能恢复多少？[^q11]

### 7. 系列总结与通关自测

最后一篇不讲新内容：把六篇正文压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测——十道判断与计算、五道跨篇综合、若干道面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是六篇能不能连起来用；读完正文再做。

## 贯穿全系列的实践线

这个系列**没有配套实验**（与后训练系列二到八篇同一约定）。每篇有一节"动手（建议）"，给出用现成工具（`transformers`、`auto-gptq` / `autoawq` / `llm-compressor`、`vllm`、`lm-eval`）复现该篇核心现象的骨架、该看的指标与该比较的对照组，但不引用任何未跑过的数字。文中的数字全部来自推导或公开的技术报告与论文。

建议的动手顺序（一张 24 GB 的 GPU 上、以 Qwen2.5-7B 或 Llama-3.1-8B 为对象）：

| 篇 | 动手 | 看什么 |
|---|---|---|
| 一 | 同一模型在 GSM8K 上扫 temperature × top-p，各采样 n 次 | pass@1 与 pass@n 随温度的曲线；greedy 与采样的差 |
| 二 | vLLM 开 n-gram、EAGLE-3 与 DFlash 三种草稿，分别在改写任务与自由生成上测 | 接受长度、每 token 延迟随 batch 的变化 |
| 三 | 同一模型做 RTN / GPTQ / AWQ 的 INT4，group 128 与 32 | 困惑度、MMLU、一个长上下文任务；哪个先掉 |
| 四 | 计算量化模型对全精度模型的逐 token KL；比较困惑度差与 KL | KL 对任务退化的预测力 |
| 五 | vLLM 开 `kv_cache_dtype=fp8`；再试 H2O / SnapKV 的开源实现 | 大海捞针任务上的准确率随 KV 预算的曲线 |
| 六 | 用 Block Influence 裁掉 8 层，测困惑度与 5 个 benchmark；用 《[后训练（01）：SFT：指令数据、chat template、loss mask 与参数高效微调](/sft-data-chat-template-loss-mask-and-peft.html)》的 SFT 脚本蒸馏恢复 | 困惑度与任务退化的不一致；恢复曲线 |

Table: 系列建议的动手顺序


## 前置要求与说明

### 前置要求

- [《现代 LLM 结构》](/llm-architecture-evolution-roadmap-from-gpt2.html)的三篇：[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)的 Roofline，[《Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)的 KV cache 账，[《投机解码》](/speculative-decoding-draft-verify-and-payoff.html)的分布等式与收益区间。本系列在这三篇的结论上继续，不重复它们的推导；量化"省多少、什么时候省得到"的 Roofline 账在本系列的[《训练后量化》](/post-training-quantization-gptq-awq-and-rotation.html)里自己算。
- 《[后训练（07）：蒸馏：logits 级、序列级与 on-policy](/knowledge-distillation-for-llms.html)》（蒸馏）与[《后训练（08）：评测：benchmark、LLM-as-judge、Arena 与污染》](/evaluating-llms-benchmarks-judges-and-contamination.html)：本系列的恢复手段与评测方法论都来自那里。
- [《算法工程师的数学》](/math-for-ai-algorithm-engineers.html)的信息论部分：总变差距离与 KL 分别是本系列[《投机解码》](/speculative-decoding-drafters-acceptance-and-trees.html)与[《量化感知训练、低比特与量化模型的评测》](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html)的核心度量。

### 版本与基线

- 模型基线：Llama-3.1-8B / 70B、Qwen2.5-7B、DeepSeek-V3 的公开数字；小模型对照用 Llama 3.2、Qwen2.5-0.5B、Gemma 3、SmolLM 的技术报告。
- 硬件基线：H100 SXM（3.35 TB/s、989 TFLOPS BF16），与现代 LLM 结构系列一致。
- 方法的引用以论文与技术报告为准；工具（`llm-compressor`、`auto-gptq`、`autoawq`、`vllm`、`lm-eval`）的版本变化快，"动手"节只给接口形状，不锚定版本。


## 章节目录

1. [解码策略、采样与约束生成](/decoding-strategies-sampling-and-constrained-generation.html)
2. [投机解码：草稿、接受率与树](/speculative-decoding-drafters-acceptance-and-trees.html)
3. [训练后量化：误差模型、GPTQ、AWQ 与旋转](/post-training-quantization-gptq-awq-and-rotation.html)
4. [量化感知训练、低比特与量化模型的评测](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html)
5. [KV cache 压缩：量化、驱逐与稀疏 attention](/kv-cache-compression-quantization-eviction-and-sparse-attention.html)
6. [剪枝、深度缩放与小模型配方](/pruning-depth-scaling-and-small-model-recipes.html)
7. [系列总结与通关自测](/efficient-inference-series-recap-and-self-test.html)


## 最终目标

读完这个系列，面对一个训好的模型与一个部署约束，读者应该能够回答：

| 追问 | 答案来自 |
|---|---|
| 这个负载（batch、输出长度、上下文长度）的瓶颈是权重字节、KV 字节还是算力？哪条线的收益最大？ | 总纲 · 现代 LLM 结构系列 |
| 采样参数怎么定？评测时用 greedy 还是采样？温度改了 pass@k 怎么变？ | [《解码策略、采样与约束生成》](/decoding-strategies-sampling-and-constrained-generation.html) |
| 投机解码在这个负载上有收益吗？草稿用什么？接受率预期多少？ | [《投机解码》](/speculative-decoding-drafters-acceptance-and-trees.html) |
| 量化到几位、用哪种方法、group 多大？为什么这个模型量化后崩了？ | [《训练后量化》](/post-training-quantization-gptq-awq-and-rotation.html) |
| 需要 QAT 吗？怎么在部署前发现量化的任务退化？ | [《量化感知训练、低比特与量化模型的评测》](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html) |
| 128K 上下文的 KV 怎么压？哪种办法在这类任务上安全？ | [《KV cache 压缩》](/kv-cache-compression-quantization-eviction-and-sparse-attention.html) |
| 一个 70B 怎么变成一个能用的 8B？剪枝 + 蒸馏还是从头训？ | [《剪枝、深度缩放与小模型配方》](/pruning-depth-scaling-and-small-model-recipes.html) |
| 这些方法叠加时收益怎么算？代价怎么叠加？ | [《剪枝、深度缩放与小模型配方》](/pruning-depth-scaling-and-small-model-recipes.html#八剪枝与量化的叠加)第八章 |

Table: 读完高效推理系列后应能回答的追问

推理优化的方法每年都在换名字。不变的是那条成本公式、"分布变了多少"这个问题、以及在自己的评测集上验证的纪律。

[^q0]: 四条线各改每 token 成本的一项。**改解码过程**：投机解码让一次前向产出多个 token，拒绝采样保证输出分布不变；采样参数和约束解码有意改变分布，不降低前向成本。**改权重表示**：INT4 把权重字节降到约四分之一，W8A8 / FP8 把字节减半、GEMM 算力上限翻倍；分布有可控的变化，4-bit 的逐 token KL 均值通常在 0.01–0.05 nat。**改 KV**：FP8 把 KV 字节减半，KL 增量在 0.001 nat 量级；驱逐的变化取决于任务，摘要上丢 80% 几乎无损，needle 上丢 20% 就可能失败。**改结构**：剪枝直接减少参数，输出变化大，要靠蒸馏恢复，恢复后推理类任务的差距最大。详见[《系列总结与通关自测》](/efficient-inference-series-recap-and-self-test.html)。
[^q1]: 题目有难有易时，pass@1 通常下降，pass@64 通常上升。升温让分布变平：会做的题单次正确率下降，难题的单次正确率 $$q$$ 可能上升；$$\text{pass@}k = 1-(1-q)^k$$ 主要由难题决定，易题早已接近 1。两道题的正确率从 $$T=0.6$$ 的 $$(0.99, 0.001)$$ 变到 $$T=1.0$$ 的 $$(0.94, 0.016)$$ 时，平均 pass@1 从 0.496 降到 0.478，平均 pass@64 从 0.53 升到 0.82。对单道题两个指标同向变化，跨题平均才会反向。详见[《解码策略、采样与约束生成》](/decoding-strategies-sampling-and-constrained-generation.html)。
[^q2]: EAGLE 的每个草稿 token 都以前面的草稿为条件，预测的是条件分布，输入又有目标模型的特征和已采样的 token；Medusa 各头互相独立，只看最后层隐状态，预测的是边缘分布，与目标分布的重叠更小。两者都是目标模型上的极小模块，对 70B 的单步成本 $$c$$ 分别约 0.02–0.03 和 0.02；论文报告的接受长度是 3.8–4.5 对 2.5–3。详见[《投机解码》](/speculative-decoding-drafters-acceptance-and-trees.html)。
[^q3]: 按负载选。复制多的任务（RAG、编辑、摘要）先试 n-gram，零训练，2–3 倍；模型自带草稿就直接用，MTP 头在 $$\gamma=1$$ 时约 1.8 倍，DSpark、DFlash 一次猜完一段，通常更快；没有自带的，找配套的 DFlash、DSpark 或 EAGLE-3，找不到再自己训；batch 1–4 时对话约 2–3 倍，数学与代码约 3–5 倍；没有训练资源时用同系列 8B，$$c \approx 0.11$$，1.5–2 倍；高吞吐、大 batch 的服务先缩短验证长度，仍不划算再关掉投机。详见[《投机解码》](/speculative-decoding-drafters-acceptance-and-trees.html)。
[^q4]: 起草只跑一次 forward，耗时不随个数增长：Qwen3-8B 上猜 15 个，DFlash 1.75 ms，EAGLE-3 要 5.63 ms。省下的时间允许草稿做到 5 层，第 1 个位置猜得更准。看不到刚猜的 token 确实有代价，越靠后越容易被拒，DSpark 用一个很小的 Markov head 补上相邻依赖。详见[《投机解码》](/speculative-decoding-drafters-acceptance-and-trees.html#七一次起草dflash-与-dspark)。
[^q5]: 以 W4A16 为例。**慢**在 prefill 和大 batch：GEMM 仍按 BF16 算，FLOPs 不变，还多了反量化；8K prefill 通常持平或略慢，decode 的 batch 到约 295 以后相对 BF16 不再有收益。**快**在小 batch 的 decode：权重字节约为四分之一，Llama-3-8B 在 H100 上的单步下界从 4.8 ms 降到 1.2–1.3 ms，实际加速 2.5–3.5 倍；batch 超过约 79 后收益开始衰减。详见[《训练后量化》](/post-training-quantization-gptq-awq-and-rotation.html)。
[^q6]: 取决于权重和激活的分布形状。舍入误差方差是 $$\Delta^2/12$$，group 内一个 $$15\sigma$$ 的权重会把 INT4 步长撑到约 $$2.1\sigma$$，其余权重的误差约 $$0.62\sigma$$，与自身同量级；激活大的通道和敏感层还会放大权重误差。分布接近高斯、或用 GPTQ / AWQ 控制住误差的模型，W4A16 的困惑度损失通常在 0.1–0.3。激活也到 4 bit 时，固定通道的离群值会让 RTN 崩掉，要先用旋转摊平：QuaRot 在 Llama-2 70B 的 W4A4KV4 上困惑度是 3.32 → 3.73，RTN 的 W4A4 是几百。详见[《训练后量化》](/post-training-quantization-gptq-awq-and-rotation.html)。
[^q7]: 多步推理和长上下文检索。4-bit 模型在 GSM8K、MATH 上通常掉 2–6 个点，32K 以上的 needle 可能掉 10 个点以上，R1-Distill 在 AIME 上掉 5–10 个点；低资源语言的退化通常是英文的 2–3 倍，IFEval 常掉 2–4 个点。困惑度对所有 token 取平均，任务分数由少数关键 token 决定，所以困惑度的小幅上升反映不出这些损失。详见[《量化感知训练、低比特与量化模型的评测》](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html)。
[^q8]: 在目标负载的文本上算量化模型对全精度模型的逐 token KL，看均值和 P99：4-bit 的均值通常在 0.01–0.05 nat，超过 0.1 时任务退化明显。再跑覆盖多步推理、长上下文、代码、多语言、指令遵循的任务，不能只看困惑度和 MMLU。前后用同一引擎、同一采样参数和同一抽取方式，每题采样 $$n \ge 4$$ 次取均值或做配对检验，因为 1–2 个点的差异在单次采样的噪声内。详见[《量化感知训练、低比特与量化模型的评测》](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html)。
[^q9]: 以 Llama-3.1-70B 为例，128K 的 BF16 KV 是 40 GiB。**FP8** 降到 20 GiB，几乎所有任务安全。**KIVI 式 INT4** 计入元数据是 12.5 GiB（3.2 倍），还到不了 10 GiB；32K 以内的多数任务退化在 1 个点内，64K 以上的精确检索要实测。**SnapKV 留 25%** 按载荷是 10 GiB，再叠加 FP8 约 5 GiB，只适合问题已知、文档在前的 QA 和摘要。多轮 Agent、多跳、推理长链不要驱逐；流式且只依赖近期的任务可以用 StreamingLLM，KV 为常数大小。详见[《KV cache 压缩》](/kv-cache-compression-quantization-eviction-and-sparse-attention.html)。
[^q10]: 中后层是残差流上的小修正，输入输出的余弦相似度为 0.85–0.95，删掉后多数 token 的预测变化不大，所以平均出来的困惑度只小幅上升。下游任务依赖少数关键位置的多步组合，GSM8K 的 100–300 个 token 里一步错就全错，每步的小误差沿链级联，分数可从 50 掉到 10 以下；写在深层的格式与指令遵循能力也被破坏。MMLU 是多选题，删 25% 的层几乎不变，看不出这种损失。详见[《剪枝、深度缩放与小模型配方》](/pruning-depth-scaling-and-small-model-recipes.html)。
[^q11]: 能恢复大部分，不能全部恢复。几十 B token 的 logits 蒸馏可以把困惑度恢复到接近原模型；Minitron 15B → 8B 用 94B token，MMLU 与从头训的同规模模型相当或更好，比同样 token 的继续预训练高 3–4 个点。恢复后仍低于原模型，推理类任务恢复最慢、差距最大，指令遵循要靠重新做 SFT / DPO。详见[《剪枝、深度缩放与小模型配方》](/pruning-depth-scaling-and-small-model-recipes.html)。
