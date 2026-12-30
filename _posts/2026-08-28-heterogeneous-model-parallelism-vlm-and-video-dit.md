---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（05）：异构模型怎样切——VLM 与视频 DiT 的并行"
subtitle: "Parallelizing Heterogeneous Models: VLMs and Video DiTs"
date: 2026-08-28
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：Megatron-Bridge 从 v0.7.1 更新到 v0.8.0，Megatron-LM f95792a 更新到 Megatron Core 0.21.0，torchtitan 从 v0.3.0 更新到 v0.5.0，PyTorch 从 v2.14.0 更新到 v2.16.0。视觉编码器单独一组卡多了 MegatronMIMO 这条路（第四章）；torchtitan 的 FLUX 在 CP 下改为模型自己 all-gather K/V（第七章）。

LLM 训练的并行方式都建在一个整齐的模型上：Qwen3-8B 是 36 个一模一样的 Transformer 层，每个 micro-batch 是一条 4096 个 token 的序列，前向加反向约 201 TFLOPs，换哪条序列都一样。[流水线并行](# "tip: Pipeline Parallelism，PP：把模型按层切成几段放到不同的卡上，micro-batch 依次流过各段。")按层数均分，[上下文并行](# "tip: Context Parallelism，CP：把一条序列按 token 切到几张卡上，attention 时在卡间交换 K / V。")只在序列长到放不下时才开。[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)里的每一条结论都默认了这种整齐。

多模态与生成模型的训练没有这种整齐：

- [VLM](# "tip: Vision-Language Model，视觉语言模型：视觉编码器 + 投影层 + LLM。") 的 Qwen3-VL-8B 是 0.41B 的 [ViT](# "tip: Vision Transformer，把图像切成 patch 当 token 的 Transformer 视觉编码器。") 接 8.19B 的语言模型。ViT 只在模型的最前面，算量随样本里的图像数变：一条 4096 个 token 的样本装三张 1024² 的图，ViT 前向 17.4 TFLOPs；纯文本样本为零；
- 视频 [DiT](# "tip: Diffusion Transformer，用 Transformer 做去噪网络的扩散模型主干。") 的 Wan2.1-14B 结构整齐，但一段 720p 81 帧的视频是 75,600 个 token，训练一个样本约 19.6 PFLOPs，不重算时激活 415 GiB，一个样本就放不进一张卡（[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的账）。

本文的例子：前半篇是 Megatron-Bridge v0.8.0 的 Qwen3-VL 配方（8B 稠密，30B-A3B 与 235B-A22B 两个 [MoE](# "tip: Mixture of Experts，混合专家：每层有很多个 FFN 专家，每个 token 只经过路由选中的几个。")），用 4 段流水线训 Qwen3-VL-8B，每个 micro-batch 是一条 4096 个 token、带 0 到 3 张 1024² 图的样本；后半篇是 Megatron-Bridge 的 Wan 配方与 torchtitan v0.5.0 的 FLUX。硬件按 H100 SXM（bf16 稠密峰值 989 TFLOPS），[MFU](# "tip: Model FLOPs Utilization，模型 FLOPs 利用率：实际有效 FLOPs ÷ 峰值 FLOPs。") 取 0.4。本文的核心问题是：

> **VLM 用 4 段流水线训练，视觉编码器放在第一段，一个 batch 里每个样本的图像数从 0 到 3 不等，流水线的气泡怎样变化？[^q0] 让视觉编码器离开关键路径有哪几种做法，各付出什么？[^q1] MoE 的 VLM 用专家并行时，专家与视觉编码器各放在哪张卡上？[^q2] 视频 DiT 的一条 75,600-token 样本，为什么要切序列而不是加流水线段？[^q3]**

> **LLM 的切法默认了三件事：每层一样重、每个 micro-batch 一样重、一个样本放得进一张卡。VLM 的视觉编码器打破前两件，它只在第一段，又随图像数变；视频 DiT 打破第三件，一个样本就要切到几张卡上。前者的出路是让第一段变轻或让视觉编码器离开流水线，后者的出路是切序列而不是切层。**

## 一、总览

本文按**LLM 切法的三个前提各被谁打破**来组织。第二章先把这三个前提列出来；第三到五章是 VLM：视觉编码器为什么在第一段、第一段变重让流水线等多久（第三章），三种让它离开关键路径的做法（第四章），MoE 再叠上专家并行之后每张卡上放着什么（第五章）；第六、七章是 DiT：图像 DiT 用 [FSDP](# "tip: Fully Sharded Data Parallel，完全分片数据并行：参数、梯度、优化器状态都按卡切开，用到某层时再 all-gather 收齐。") 就够、视频 DiT 为什么切序列（第六章），切序列之后双向 attention 怎样分负载（第七章）；第八章把视频的切序列和 LLM 的长上下文放在一起对照，第九章是三个框架的实现与练习。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：LLM 切法的三个前提，VLM 打破前两个，视频 DiT 打破第三个
flowchart TB
    C2["<b>LLM 的切法默认了三件事（第二章）</b><br/>• 每层一样重、每个 micro-batch 一样重<br/>• 一个样本放得进一张卡"]
    subgraph VLM["VLM：打破前两个前提（第三至五章）"]
        direction TB
        C3["<b>VLM 的流水线（第三章）</b><br/>• 视觉编码器只建在第一段<br/>• 第一段随图像数变重，整条流水线等它"]
        C4["<b>让视觉编码器离开关键路径（第四章）</b><br/>• 少给第一段几层<br/>• 视觉编码器单独一组卡<br/>• 不用流水线并行"]
        C5["<b>MoE 的 VLM（第五章）</b><br/>• 30B-A3B 与 235B-A22B 两个配方<br/>• 专家按 EP 摊开，视觉编码器只按 TP 切"]
        C3 -- "第一段成了瓶颈，怎样卸掉" --> C4
        C4 -- "再叠上专家并行" --> C5
    end
    subgraph DIT["DiT：打破第三个前提（第六、七章）"]
        direction TB
        C6["<b>DiT 的切法（第六章）</b><br/>• 图像 DiT 用 FSDP 就够<br/>• 视频一个样本 75,600 token，切序列而不是切层"]
        C7["<b>双向 attention 下的上下文并行（第七章）</b><br/>• 不需要因果的头尾配对<br/>• 打包后按文档切，文本条件也被切开"]
        C6 -- "切序列之后每卡持有什么" --> C7
    end
    C8["<b>与 LLM 长上下文的对照（第八章）</b><br/>• 同样切序列、同样 attention 占七成<br/>• 掩码、K/V 宽度、负载均衡不同"]
    C9["<b>实现对照与练习（第九章）</b><br/>• Megatron-Bridge、torchtitan、diffusers<br/>• 流水线时间线模拟脚本"]
    C2 -- "前两件被视觉编码器打破" --> C3
    C2 -- "第三件被一段视频打破" --> C6
    C7 -- "同样是切序列" --> C8
    C5 -- "机制在框架里的位置" --> C9
    C8 -- "机制在框架里的位置" --> C9
    classDef base fill:#eceff1,stroke:#607d8b;
    classDef vlm fill:#e3f2fd,stroke:#1565c0;
    classDef dit fill:#fff3e0,stroke:#b45309;
    classDef both fill:#e8f5e9,stroke:#2e7d32;
    classDef cmp fill:#f5f5f5,stroke:#616161;
    class C2 base;
    class C3,C4,C5 vlm;
    class C6,C7 dit;
    class C8 both;
    class C9 cmp;
```

**说明**：

- **LLM 的切法默认了三件事**：用 LLM 训练的最小集列出五个并行维度和它们默认的三个前提，再看三类多模态负载各打破哪一个（[第二章](#二llm-的切法默认了三件事)）。
- **VLM 的流水线**：源码里视觉编码器只建在流水线第一段，第一段的时间随图像数变（[第三章](#三vlm-的流水线视觉编码器在第一段)）。
- **让视觉编码器离开关键路径**：三种卸掉第一段负担的做法（[第四章](#四让视觉编码器离开关键路径)）。
- **MoE 的 VLM**：MoE 配方里专家与视觉编码器各放在哪张卡（[第五章](#五moe-的-vlm专家并行与视觉编码器)）。
- **DiT 的切法**：FLUX 用 FSDP、Wan 用上下文并行的账（[第六章](#六dit图像用-fsdp视频切序列)）。
- **双向 attention 下的上下文并行**：切序列之后每卡持有什么、负载怎样分（[第七章](#七双向-attention-下的上下文并行)）。
- **与 LLM 长上下文的对照**：同样切序列，掩码、K/V 宽度、负载均衡不同（[第八章](#八与-llm-长上下文训练的对照)）。
- **实现对照与练习**：三个框架的实现位置与流水线时间线模拟脚本（[第九章](#九实现对照与练习)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | LLM 的切法默认了三件事 | 五个并行维度的最小集<br/>三个前提<br/>三类负载各打破哪一个 |
| 三 | VLM 的流水线 | 视觉编码器只建在第一段<br/>第一段每个 micro-batch 多花多少<br/>1F1B 时间线<br/>第一段的激活显存<br/>只训 merger 时 |
| 四 | 让视觉编码器离开关键路径 | 少给第一段几层<br/>视觉编码器单独一组卡<br/>不用流水线并行<br/>三种方案的账 |
| 五 | MoE 的 VLM | 两个预训练配方<br/>专家与视觉编码器各在哪张卡<br/>MoE 让视觉编码器相对变重<br/>235B 的 16 段流水线与 CP 2 |
| 六 | DiT 的切法 | FLUX 用 FSDP 就够<br/>Wan 一个样本 75,600 个 token<br/>加流水线段还是切序列 |
| 七 | 双向 attention 下的上下文并行 | 每卡持有什么<br/>因果与双向的负载<br/>打包后按文档切<br/>文本条件也被切开<br/>通信藏得住的条件 |
| 八 | 与 LLM 长上下文训练的对照 | 对照表 |
| 九 | 实现对照与练习 | 实现对照表<br/>流水线时间线模拟脚本<br/>实践建议 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、LLM 的切法默认了三件事

### 1. 五个并行维度的最小集

LLM 训练的五个并行维度，每个切的是什么、通信什么（推导在[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)）：

| 维度 | 切什么 | 每步通信 | 代价 |
|---|---|---|---|
| DP / FSDP（数据并行） | 样本；FSDP 再切参数、梯度、优化器状态 | 梯度 all-reduce；FSDP 每层 all-gather 参数、reduce-scatter 梯度 | FSDP 的通信量是 DP 的 1.5 倍 |
| TP（张量并行） | 每层的权重矩阵 | 每层 2 次前向 + 2 次反向 all-reduce | 只适合 NVLink 域内 |
| PP（流水线并行） | 层 | 段之间传一个 micro-batch 的激活与梯度 | 气泡：开头填充、结尾排空 |
| CP（上下文并行） | 一条序列的 token | attention 时交换 K / V | 序列要够长，通信才藏得住 |
| EP（专家并行） | MoE 的专家 | 每层 dispatch、combine 两次 all-to-all | 路由不均时等最忙的专家 |

Table: LLM 训练的五个并行维度

[TP](# "tip: Tensor Parallelism，张量并行：把一层的权重矩阵按行或列切到几张卡上。") 通常配 [SP](# "tip: Sequence Parallelism，序列并行：在 TP 组内把 LayerNorm、dropout 这些逐 token 的算子也按序列切开，激活再降 TP 倍。")；[EP](# "tip: Expert Parallelism，专家并行：把 MoE 层的不同专家放到不同的卡上，token 经 all-to-all 送到所在的卡。") 只在 MoE 模型里出现。流水线的气泡在[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#五流水线并行)里推过：$$p$$ 段、$$m$$ 个 micro-batch、每段每个 micro-batch 用时相同时，[1F1B](# "tip: one-forward-one-backward：流水线进入稳态后每段交替做一次前向、一次反向，在途的 micro-batch 不超过段数。") 调度的空闲占总时间的 $$\frac{p-1}{m+p-1}$$，$$m$$ 越大越小。

### 2. 三个前提

这张表的每一行结论，都默认了下面三件事：

1. **每层一样重**：36 个层的参数量、算量都相同，流水线按层数均分就是按算量均分。唯一的例外是最后一层后面的 `lm_head`，它的前向 5.1 TFLOPs 约等于 3 层，Megatron 用 `account_for_loss_in_pipeline_split` 少给最后一段一层；
2. **每个 micro-batch 一样重**：4096 个 token 的序列，前向都是 67.0 TFLOPs；气泡公式里「每段每个 micro-batch 用时相同」就是这一条；
3. **一个样本放得进一张卡**：一条 4096-token 序列不重算时激活约 20.4 GiB，TP 切开、再加上重算之后，单卡放得下，所以 CP 只在 32K、128K 这样的长上下文训练时才开。

### 3. 三类负载各打破哪一个

| 负载 | 每层一样重 | 每个 micro-batch 一样重 | 一个样本放得进一张卡 |
|---|---|---|---|
| VLM（Qwen3-VL-8B） | **否**：ViT 27 层（每层 1152 宽）在语言模型前面，每个图像 token 对应 4 个 patch | **否**：ViT 前向随图像数从 0 到 17.4 TFLOPs | 是：4096 个 token 的样本 |
| 图像 DiT（FLUX.1-dev） | 近似是：57 个块（19 个双流、38 个单流），参数量不同，每 token 的算量相近 | 分辨率分桶后是 | 是：1024² 一个样本 4,608 个 token |
| 视频 DiT（Wan2.1-14B） | 是：40 层 | 打包后近似是 | **否**：一个样本 75,600 个 token，不重算激活 415 GiB |

Table: 三类负载对 LLM 切法三个前提的符合情况

**说明**：

1. **VLM 的不整齐在模型里**：ViT 只在模型最前面，流水线切开以后它落在哪一段，哪一段就多出一块随样本变的算量。这是第三到五章的主题。
2. **图像 DiT 没有打破任何一条**：12B 的 FLUX 训练和 LLM 训练一样切；它要处理的是数据与冻结编码器，已经在前几篇讲过。第六章第 1 节算一下为什么连 CP 都不用。
3. **视频 DiT 的不整齐在样本**：模型是整齐的，但一个样本的 token 数是 LLM 样本的 18 倍、attention 占前向七成。这是第六、七章的主题。

### 4. 小结

1. **LLM 的五个并行维度默认了每层一样重、每个 micro-batch 一样重、一个样本放得进一张卡。**
2. **VLM 打破前两条，视频 DiT 打破第三条**；图像 DiT 一条都没打破，切法照搬 LLM。

## 三、VLM 的流水线：视觉编码器在第一段

### 1. 视觉编码器只建在第一段

Megatron-Bridge 给每个流水线段建一份模型时，只告诉它两件事：自己是不是第一段（`pre_process`）、是不是最后一段（`post_process`）：

```python title="src/megatron/bridge/models/model_provider.py：_create_model 按流水线段建模型（Megatron-Bridge v0.8.0，节选：不开虚拟流水线的分支）"
pre_process = is_pp_first_stage(pp_group)
post_process = is_pp_last_stage(pp_group)
model = model_provider.provide(
    pre_process=pre_process,
    post_process=post_process,
)
```

Qwen3-VL 的模型类拿 `pre_process` 决定建不建视觉编码器：

```python title="src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py：Qwen3VLModel.__init__（Megatron-Bridge v0.8.0，节选）"
# !ref build +1
if self.pre_process and self.add_encoder:
    ...
    megatron_vision_transformer_config = get_vision_model_config(
        vision_transformer_config, megatron_config=settings
    )
    # !ref nopp +1
    megatron_vision_transformer_config.pipeline_model_parallel_size = 1
    self.vision_model = Qwen3VLVisionModel(...)
if self.add_decoder:
    self.language_model = Qwen3VLGPTModel(..., pre_process=self.pre_process, ...)
    # !ref deepstack +5
    if pre_process:
        deepstack_indexes = getattr(
            vision_transformer_config, "deepstack_visual_indexes", []
        )
        assert len(deepstack_indexes) <= len(self.language_model.decoder.layers), (
            "the deepstack_visual_embeds should on the first pp-stage of language model",
        )
```

**说明**：

1. [只有第一段建视觉编码器](#build)：`add_encoder` 默认为真，所以视觉编码器只在 `pre_process` 为真的那一段，即流水线第一段（开了[虚拟流水线](# "tip: Virtual Pipeline Parallelism，VPP：每张卡上再切成几个不相邻的小段，交错调度以缩小气泡。")时是第一段的第一个虚拟段）。类的 docstring 原话是 "the encoder will live on only a subset of the pipeline stages (specifically, only the first stage)"。
2. [视觉编码器自己不再切段](#nopp)：它的配置被强制成流水线 1 段；`get_vision_model_config` 里它的 TP 取语言模型的 TP，SP 关、CP 为 1、不是 MoE。所以 27 层 ViT 整个在第一段，只按 TP 切。
3. [第一段至少要有 3 层语言模型](#deepstack)：Qwen3-VL 的 deepstack 把 ViT 第 8、16、24 层的特征经 3 个 deepstack merger 加到语言模型第 0、1、2 层的输出上，所以这 3 层必须和视觉编码器在同一段。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：Qwen3-VL-8B 切成 4 段流水线时各段建了什么、一个 micro-batch 怎样流过
flowchart TB
    IN["<b>一个 micro-batch</b><br/>• input_ids [1, 4096]<br/>• pixel_values：每张 1024² 图 4096 个 patch"]
    V["<b>第一段：Qwen3VLVisionModel</b><br/>• 27 层 ViT，只按 TP 切<br/>• merger 与 3 个 deepstack merger"]
    E["<b>第一段：embedding 与拼接</b><br/>• input_ids → 词向量<br/>• 图像位置填入视觉 token"]
    L0["<b>第一段：语言模型第 0–9 层</b><br/>第 0–2 层加上 deepstack 特征"]
    L1["<b>第二、三段：语言模型第 10–29 层</b><br/>每段 10 层"]
    L3["<b>最后一段：语言模型第 30–35 层</b><br/>• 6 层<br/>• lm_head 与 loss"]
    IN -- "pixel_values" --> V
    V -- "视觉 token 与 deepstack" --> E
    IN -- "input_ids" --> E
    E --> L0
    L0 -- "激活 [4096, 1, 4096]" --> L1
    L1 -- "激活 [4096, 1, 4096]" --> L3
    classDef s0 fill:#fff3e0,stroke:#b45309
    class V,E,L0 s0
```

**说明**：

- 橙色的三个框都在第一段；段与段之间传的激活形状固定为 $$[4096, 1, 4096]$$（序列 × batch × 宽度），和样本里有几张图无关：图像 token 在第一段就已经替换进序列了；
- 随图像数变的只有第一段里视觉编码器那一块，后面三段每个 micro-batch 的活都一样；
- 第二、三段各 10 层、最后一段 6 层加 `lm_head`，是纯文本时让四段一样重的切法（下一节算）。

### 2. 第一段每个 micro-batch 多花多少

按 H100、MFU 0.4 把 FLOPs 换成时间（全量训练，反向按前向的 2 倍；数字来自[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)第四章）：

| 部件 | 前向 FLOPs | 前向 | 反向 | 合计 |
|---|---:|---:|---:|---:|
| 语言模型一层（4096 token） | 1.72 T | 4.3 ms | 8.7 ms | 13.0 ms |
| `lm_head` | 5.1 T | 12.9 ms | 25.8 ms | 38.7 ms |
| 视觉编码器，一张 1024² 图 | 5.8 T | 14.7 ms | 29.3 ms | 44.0 ms |

Table: Qwen3-VL-8B 各部件处理一个 micro-batch 的时间（H100，MFU 0.4，按公式估算）

纯文本时，四段按 10 / 10 / 10 / 6 切：前三段每个 micro-batch 130 ms，最后一段 6 层加 `lm_head` 117 ms。加上图像后，只有第一段变：

| 这个 micro-batch 的图像数 | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 第一段的前向 + 反向 | 130 ms | 174 ms | 218 ms | 262 ms |
| 相对第二段 | 1.00 | 1.34 | 1.68 | 2.01 |

Table: 第一段每个 micro-batch 的时间随图像数的变化（10 / 10 / 10 / 6 切分）

**一个装三张图的 micro-batch，第一段要花第二段的两倍时间。**这里的视觉编码器只有 0.41B 参数，可它处理的是 12,288 个 patch，是语言模型那 4096 个 token 的 3 倍。

### 3. 1F1B 时间线：第一段成了瓶颈

把 8 个 micro-batch（图像数依次为 3、0、2、1、0、3、1、2，共 12 张图）按 Megatron 的 1F1B 调度排到 4 段上：第 $$s$$ 段先做 $$p - s - 1$$ 个前向，之后一前一后交替，最后补完反向（`forward_backward_pipelining_without_interleaving` 的 `num_warmup_microbatches`）。每个前向等上一段同一个 micro-batch 的前向，每个反向等下一段同一个 micro-batch 的反向：

![Qwen3-VL-8B 四段流水线的 1F1B 时间线：纯文本、带图不改切分、带图重新切分（H100，MFU 0.4，按公式估算）](/img/in-post/heterogeneous-model-parallelism-vlm-and-video-dit-pp-timeline.svg)

**说明**：

1. **纯文本时只有填充与排空的气泡**：一步 1.41 s，空闲占 27.8%，与公式 $$\frac{p-1}{m+p-1} = \frac{3}{11} = 27.3\%$$ 几乎相同；
2. **加上图像、切法不变**：第一段每个 micro-batch 从 130 ms 变成 130 到 262 ms，后面三段在每个前向之前等它，一步变成 1.82 s。总算量只多了 13%（12 张图共 528 ms），时间多了 29%；
3. **重新切成 6 / 11 / 11 / 8**：第一段少 4 层，平均下来四段又一样重，一步 1.64 s（第四章方案一）。

带图、不改切分时，每个前向都要先过第一段：第一段那个 micro-batch 带几张图，下一拍后三段就空等多久，空等从第一段沿流水线一段段往下传。

{% include anim.html name="heterogeneous-model-parallelism-vlm-and-video-dit-pp-1f1b-steps" title="带图、不改切分时 4 段 1F1B 时间线的逐步演示（Qwen3-VL-8B，m = 8，图像数 3、0、2、1、0、3、1、2）" %}

**说明**：

- 第一段自己只空等 247 ms，比纯文本的 364 ms 还少；多出来的空等全落在后三段：774、774、882 ms，纯文本是 364、364、364、471 ms；
- 填充与排空之外，稳态里后三段每一拍都在等第一段（88、44、73、59 ms 这些灰格），这一块随 $$m$$ 增加而增加，所以空闲比例摊不下去。

用第九章的脚本把同样的情形放大到 $$m = 32$$：

| 情形 | 切分 | 一步（m = 8） | 空闲（m = 8） | 一步（m = 32） | 空闲（m = 32） |
|---|---|---:|---:|---:|---:|
| 纯文本 | 10/10/10/6 | 1,406 ms | 27.8% | 4,533 ms | 10.4% |
| 图像数 3,0,2,1,0,3,1,2 | 10/10/10/6 | 1,817 ms | 36.8% | 6,527 ms | 29.7% |
| 同样 12 张图，每个 micro-batch 1 或 2 张 | 10/10/10/6 | 1,758 ms | 34.7% | 6,468 ms | 29.0% |
| 图像数 3,0,2,1,0,3,1,2 | 6/11/11/8 | 1,644 ms | 30.2% | 5,270 ms | 12.9% |

Table: 4 段 1F1B 流水线的步时间与空闲比例（$$m$$ 个 micro-batch 循环用同一组图像数，按公式估算）

空闲比例 = 1 − 各段忙的时间之和 ÷（段数 × 步时间）。

**说明**：

1. **图像带来的气泡不随 $$m$$ 变小。**纯文本的空闲从 27.8% 降到 10.4%，那是填充与排空摊薄了；带图不改切法时停在 30% 左右。原因是进入稳态后，流水线每处理一个 micro-batch 的节拍由最慢的一段决定：第一段平均每个 micro-batch 196 ms（130 + 1.5 × 44），其余三段 130、130、117 ms，它们每一拍都要空等。这部分空闲约为 $$1 - \frac{196 + 130 + 130 + 117}{4 \times 196} = 27\%$$，与 $$m$$ 无关。
2. **大头是图像数的均值，不是方差。**同样 12 张图，平均分（每个 1 或 2 张）比随机分（0 到 3 张）只快 3%（$$m = 8$$）到 1%（$$m = 32$$）。均值让第一段整体变重，这能靠重新切分修掉；方差让某几个 micro-batch 突然变慢，静态的切分修不掉，但在这几组数字里它只多出一两个百分点。
3. **重新切分把空闲从 29.7% 拉回 12.9%**（$$m = 32$$），剩下的是填充与排空（$$\frac{3}{35} = 8.6\%$$）加上方差的那一两个点。

### 4. 第一段的激活显存

1F1B 下第 $$s$$ 段同时在途的 micro-batch 最多 $$p - s$$ 个，第一段最多：4 个 micro-batch 的激活都要留到各自的反向。视觉编码器的激活也一起留着。按 Megatron 的每层每 token $$(18 + 4f/d) \cdot d$$ 字节（FlashAttention、不切分、不重算，与[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)同口径）：

- 一张 1024² 图过 27 层 ViT：$$(18 + 4 \times 4304 / 1152) \times 1152 \times 27 \times 4096$$ 字节 = 3.9 GiB；
- 语言模型一层 4096 个 token：0.47 GiB，第一段 10 层 4.7 GiB。

| 第一段在途 4 个 micro-batch | 语言模型 10 层 | 视觉编码器 | 合计 |
|---|---:|---:|---:|
| 纯文本 | 18.8 GiB | 0 | 18.8 GiB |
| 平均每个 1.5 张图 | 18.8 GiB | 23.5 GiB | 42.3 GiB |
| 4 个都是 3 张图 | 18.8 GiB | 46.9 GiB | 65.7 GiB |

Table: 第一段在途激活随图像数的变化（Qwen3-VL-8B，不切分、不重算，按公式估算）

**视觉编码器在第一段多出的激活比语言模型那 10 层还多**，而且随样本变：显存要按最坏的情形留。TP 4 能把这些数大致除以 4，但第一段与第四段（在途只有 1 个）的差别不变。下一章的 Qwen3.5-VL 配方注释说的正是这件事。

### 5. 只训 merger 时

Megatron-Bridge 的 Qwen3-VL 预训练配方是第一阶段：冻结 ViT 与语言模型，只训 merger（[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)）。这时视觉编码器只做前向、不做反向，也不为反向存激活；语言模型的反向只算对输入的梯度。

| 情形（10/10/10/6，$$m = 32$$） | 全量训练 | 只训 merger |
|---|---:|---:|
| 纯文本 | 4,533 ms | 3,141 ms |
| 图像数 3,0,2,1,0,3,1,2 | 6,527 ms（+44%） | 3,801 ms（+21%） |

Table: 两种训练方式下图像让一步变慢多少（按公式估算）

视觉编码器少了反向，第一段多出的时间从每张图 44 ms 降到 14.7 ms，变慢的幅度减半；但第一段仍是瓶颈，空闲从 10.6% 变成 21.5%。

### 6. 小结

1. **Megatron-Bridge 的 Qwen3-VL 把视觉编码器整个建在流水线第一段**，它自己不切段、只按语言模型的 TP 切；deepstack 要求第一段至少有语言模型的前 3 层。
2. **第一段随图像数变重，流水线按最慢一段的节拍走**：Qwen3-VL-8B 4 段、每个 micro-batch 0 到 3 张图时，全量训练一步慢 29% 到 44%，图像带来的空闲停在 30% 左右，加大 $$m$$ 摊不掉。
3. **均值是大头，方差是零头**：重新切分修掉均值，剩下的方差在这几组数字里只值一两个百分点。
4. **第一段的在途激活也随图像数涨**：4 个在途 micro-batch 平均多 23.5 GiB，最坏多 47 GiB（不切分）。

## 四、让视觉编码器离开关键路径

第一段变重是因为视觉编码器在关键路径上：每个 micro-batch 的前向都要先过它，后面三段才能开始。三种做法：让第一段的其他活变少，把视觉编码器挪到别的卡上，或者不用流水线。

### 1. 方案一：少给第一段几层

语言模型的层不必均分。Megatron-Core 的 `num_layers_in_first_pipeline_stage` / `num_layers_in_last_pipeline_stage` 指定首末两段的层数，其余平分。Megatron-Bridge 的 Qwen3.5-VL 35B-A3B 配方（40 层，16 张 H100，流水线 2 段）就是这样做的：

```python title="src/megatron/bridge/recipes/qwen_vl/h100/qwen35_vl.py：35B-A3B 的流水线切分（Megatron-Bridge v0.8.0，节选）"
def _apply_qwen35_vl_35b_a3b_16gpu_h100_execution_config(cfg):
    cfg.model.pipeline_model_parallel_size = 2
    ...
    # Hybrid counts the attention/GDN and MLP positions separately for each HF block.
    # !ref half +1
    cfg.model.num_layers_in_first_pipeline_stage = 34
    cfg.model.num_layers_in_last_pipeline_stage = 46
    ...

def qwen35_vl_35b_a3b_pretrain_config():
    ...
    _apply_qwen35_vl_35b_a3b_16gpu_h100_execution_config(cfg)
    # The first pipeline stage also owns the vision encoder. Move one language
    # layer to the loss stage to retain activation headroom for variable-shape
    # DataComp images without checkpointing the complete MoE forward.
    cfg.model.num_layers_in_first_pipeline_stage = 32
    cfg.model.num_layers_in_last_pipeline_stage = 48
```

**说明**：

- [数字除以 2 就是层数](#half)：Qwen3.5 的语言模型混用两种 attention，Megatron-Core 用混合架构来建，把每层的 attention 与 MLP 各记一个位置，40 层记成 80 个；
- 合成数据的执行配置是 34 / 46，即 17 / 23 层：第一段少 3 层，抵视觉编码器的算量；
- 换成图像尺寸不固定的真实数据（DataComp）后是 32 / 48，即 16 / 24 层，再挪一层到最后一段。注释给的理由是第一段要给可变形状图像的激活留余量，也就是第三章第 4 节那张表；
- 同一个配方还关掉了视觉编码器的 CUDA graph（`vision_cuda_graph_impl = "none"`），因为图像形状每步在变。

它解决的是**均值**：Qwen3-VL-8B 的例子重切成 6 / 11 / 11 / 8 后，$$m = 32$$ 时一步从 6.53 s 降到 5.27 s。它不解决的有三样：

1. **方差**：切分是训练开始前定死的，只能对着平均图像数切；数据的图像分布变了（换一个数据集、换分辨率上限），要重切；
2. **第一段能让出的层数有下限**：deepstack 要求至少 3 层，开 `account_for_embedding_in_pipeline_split` 时 embedding 还要占一层的位置；视觉编码器的活超过几层语言模型时，让无可让（第五章的 235B 就是这样）；
3. **在途激活**：第一段让出层数换来的是算量平衡，它在途的 micro-batch 仍是 4 个，视觉编码器那部分激活不变。

### 2. 方案二：视觉编码器单独一组卡

Megatron-Bridge v0.8.0 的 Qwen3-VL provider 带一个 `DistTrainConfig`：把一部分卡专门跑视觉编码器，其余的卡跑语言模型，视觉编码器的输出经点对点通信送给语言模型的第一段：

```python title="src/megatron/bridge/models/qwen_vl/qwen3_vl_provider.py：DistTrainConfig（Megatron-Bridge v0.8.0）"
@dataclass
class DistTrainConfig:
    use_dist_train: bool = False
    vision_to_llm_dp_ratio: Optional[int] = None
    vision_world_size: Optional[int] = None
    language_world_size: Optional[int] = None
    vision_tensor_model_parallel_size: Optional[int] = None
    vision_pipeline_model_parallel_size: Optional[int] = None
    vision_context_parallel_size: Optional[int] = None
    ...
```

`_create_dist_train_pgs` 把 rank 0 到 `vision_world_size - 1` 划成视觉组、其余划成语言组，各建一套 TP / PP / DP 进程组，再用 `MultiModulePipelineCommunicator` 按拓扑 `vision_module → language_module` 连起来；训练循环用的是普通的非交错 1F1B。视觉组的 rank 在前向里只做一件事：

```python title="src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py：Qwen3VLModel.forward 的 DistTrain 分支（Megatron-Bridge v0.8.0，节选）"
if self.use_dist_train:
    if self.vision_model is not None:              # 视觉组的 rank
        # !ref chunk +5
        vision_data, vision_grid_thw = get_dist_train_vision_dp_data(
            vision_data,
            vision_grid_thw,
            num_chunks=self.vision_to_llm_dp_ratio,
            dp_rank=self.pg_collection.dp.rank(),
        )
        vision_embeds, deepstack_feature_lists = self.vision_model(
            hidden_states=vision_data,
            grid_thw=vision_grid_thw,
        )
        # !ref pack +3
        output_vision_module = pack_dist_train_vision_module_output(
            vision_embeds,
            deepstack_feature_lists,
        )
        return output_vision_module
    else:                                          # 语言组第一段：直接用收到的
        vision_embeds = self.vision_embeds
        deepstack_feature_lists = self.deepstack_feature_lists
```

**说明**：

- [`vision_to_llm_dp_ratio`](#chunk) 是视觉组的数据并行度与语言组的比：一个语言模型副本的 micro-batch 里的图像，用 `torch.chunk` 按图像个数分给几个视觉 rank 去编码；
- [视觉编码器的输出](#pack)是最终的视觉 token 加 3 份 deepstack 特征，拼成一个 $$[1, n, h]$$ 的张量发出去；语言组第一段收到后照常拼进序列；
- 视觉组自己可以有一套 TP / PP / CP，和语言组无关。

功能测试 `test_pretrain_dist_train.py` 的布局是 8 张卡：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：DistTrain 功能测试的 8 卡布局：视觉组 4 卡、语言组 4 卡（流水线 2 段 × 数据并行 2）
flowchart TB
    V0["<b>rank 0：视觉组</b><br/>ViT 完整一份"]
    V1["<b>rank 1：视觉组</b><br/>ViT 完整一份"]
    V2["<b>rank 2：视觉组</b><br/>ViT 完整一份"]
    V3["<b>rank 3：视觉组</b><br/>ViT 完整一份"]
    A0["<b>rank 4：副本 0 第一段</b><br/>embedding 与前半层"]
    B0["<b>rank 5：副本 1 第一段</b><br/>embedding 与前半层"]
    A1["<b>rank 6：副本 0 第二段</b><br/>后半层、lm_head"]
    B1["<b>rank 7：副本 1 第二段</b><br/>后半层、lm_head"]
    V0 -- "一半图像" --> A0
    V1 -- "另一半" --> A0
    V2 -- "一半图像" --> B0
    V3 -- "另一半" --> B0
    A0 -- "激活" --> A1
    B0 -- "激活" --> B1
    classDef vis fill:#fff3e0,stroke:#b45309
    class V0,V1,V2,V3 vis
```

**说明**：语言组按 Megatron 默认的 rank 顺序（数据并行在前、流水线在后）编号；视觉 rank 与语言副本的配对由 `MultiModulePipelineCommunicator` 决定，图中按顺序画。`vision_to_llm_dp_ratio = 2`，视觉组的数据并行度 4 是语言组的 2 倍，所以每个语言副本的图像由两张视觉卡分着编码。视觉组在这里就是一个排在语言模型前面的流水线段，只是这一段可以有自己的卡数。

用第三章的例子算：视觉编码器单独占一张卡、排在 4 段语言模型前面（共 5 张卡），切法回到纯文本的 10 / 10 / 10 / 6。$$m = 32$$ 时一步 4.64 s，只比纯文本的 4.53 s 多一点，第一段不再是瓶颈。代价是这张视觉卡：它一步只忙 2.11 s（32 个 micro-batch × 平均 1.5 张 × 44 ms），空闲 55%。所以视觉组的大小要按图像的算量配，`vision_to_llm_dp_ratio` 就是用来调这个比例的。

它的限制写在源码里：DistTrain 断言 CP 为 1（"currently, dist train does not support context parallelism for encoder"），配置检查里不支持 Energon 的在线打包（[《变长样本》](/variable-length-samples-bucketing-and-packing.html)讲的那种）。

**同一个思路的另一条路：MegatronMIMO。**`DistTrainConfig` 只管 Qwen3-VL 的视觉与语言两组。Megatron-Bridge 还有一套更通用的 MegatronMIMO：每个模块各写一份并行配置，占一段连续的 rank，框架负责在模块之间传激活和梯度。v0.8.0 里 Qwen3-VL 的稠密与 MoE 模型都能这样训。官方文档给 30B-A3B 的布局是 5 张卡：

| 模块 | TP | PP | CP | DP | EP | 起始 rank | 占的 rank |
|---|---:|---:|---:|---:|---:|---:|---|
| `language` | 1 | 1 | 1 | 4 | 4 | 0 | 0–3 |
| `images` | 1 | 1 | 1 | 1 | — | 4 | 4 |

Table: MegatronMIMO 训 Qwen3-VL-30B-A3B 的一种布局（取自 v0.8.0 的示例文档）

**说明**：

- 一个模块占的卡数是 TP × PP × CP × DP；EP 是在语言模型的这些卡里再分组，不另外占卡，所以语言模型是 4 张；
- 各模块的 rank 区间要首尾相接、铺满全部卡；两个模块的 DP 要能整除，这里是 4 和 1；视觉编码器必须是稠密的；
- 第一段的第一个分块必须包含全部 deepstack 层（Qwen3-VL 是前 3 层），和第三章讲的约束一样；
- 文档写明它仍在开发中：Energon 数据集与打包序列还列在待支持里，训练效果的对照只在 Qwen3.5-VL 27B 上做过。选它之前先查自己的模型在不在支持列表里。


### 3. 方案三：不用流水线并行

没有流水线，就没有「第一段」。Megatron-Bridge 的几个 Qwen3-VL 配方本来就是这样：

| 配方 | 卡数 | 并行 | 冻结 |
|---|---:|---|---|
| 8B 预训练 | 4 | TP 4 | 语言模型与 ViT 冻结，训 merger |
| 8B SFT | 2 | TP 2 | 全量 |
| 30B-A3B SFT | 8 | EP 8 | 全量 |
| 235B-A22B SFT | 32 | TP 4、EP 32 | 全量 |

Table: Megatron-Bridge v0.8.0 不用流水线并行的 Qwen3-VL 配方（`recipes/qwen_vl/h100/qwen3_vl.py`）

每张卡上都有完整的视觉编码器（或它的 TP 分片），每个 micro-batch 的图像在本卡编码。不均从「流水线里第一段比别的段重」变成「数据并行里有的卡分到的图像多」，后者是[《变长样本》](/variable-length-samples-bucketing-and-packing.html#七按算量而不是按-token-数均衡各卡)按算量打包要解决的问题：各卡只在梯度同步处等一次，而不是每个 micro-batch 都等。代价是模型要靠 TP、EP、FSDP 或分布式优化器放进每组卡，流水线省下的显存要别处出。

### 4. 三种方案的账

以第三章的 Qwen3-VL-8B 全量训练、$$m = 32$$、图像数 3,0,2,1,0,3,1,2 循环为例：

| 方案 | 卡数 | 一步 | 每卡每秒处理的 micro-batch | 修掉均值 | 修掉方差 | 额外代价 |
|---|---:|---:|---:|---|---|---|
| 不改（10/10/10/6） | 4 | 6.53 s | 1.23 | 否 | 否 | — |
| 方案一：6/11/11/8 | 4 | 5.27 s | 1.52 | 是 | 否 | 数据分布变了要重切；第一段在途激活不变 |
| 方案二：视觉编码器单独一张卡 | 5 | 4.64 s | 1.38 | 是 | 是：图像数只改变视觉卡的忙闲，随机分与平均分只差 1% | 视觉卡空闲 55%；不支持 CP 与 Energon 打包 |
| 方案三：不用流水线 | 按显存定 | — | — | 不适用 | 不适用 | 模型要靠 TP / EP / FSDP 放下；不均转到数据并行各卡之间 |

Table: 三种让视觉编码器离开关键路径的方案（Qwen3-VL-8B，按公式估算）

**说明**：

1. **在这个例子里方案一最划算**：每卡吞吐 1.52，比方案二的 1.38 高，因为方案二多出的那张卡有一半时间闲着；
2. **方案二在视觉编码器重的时候划算**：视觉编码器的活接近或超过一段语言模型时，方案一让不出那么多层，方案二的视觉卡也不再闲；视觉组还可以用比语言组更大的数据并行度，一份视觉编码器的权重只有 0.41B，复制多份很便宜；
3. **方案三把问题从每个 micro-batch 一次变成每步一次**，前提是模型不靠流水线也放得下。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：VLM 视觉编码器放法的选择：先看要不要流水线，再看视觉编码器与一段语言模型谁重
flowchart TB
    Q1{"不用流水线，模型放得下吗？"}
    Q2{"视觉编码器每个 micro-batch 的活<br/>小于一段语言模型？"}
    P3["<b>方案三：不用流水线</b><br/>• 每卡编码自己的图像<br/>• 不均交给按算量打包"]
    P1["<b>方案一：少给第一段几层</b><br/>• 按平均图像数切<br/>• 第一段至少留 3 层"]
    P2["<b>方案二：视觉编码器单独一组卡</b><br/>• 按图像算量配卡数<br/>• 不能同时开 CP"]
    Q1 -- "放得下" --> P3
    Q1 -- "放不下" --> Q2
    Q2 -- "是" --> P1
    Q2 -- "否" --> P2
```

### 5. 小结

1. **方案一（少给第一段几层）修掉均值**，Qwen3.5-VL 35B-A3B 的配方用 16 / 24 切 40 层，注释写明是为视觉编码器与可变形状图像让出算量和激活。
2. **方案二（DistTrain）把视觉编码器变成单独的一组卡**，第一段回到纯语言模型；视觉组的卡数要按图像算量配，否则闲着。
3. **方案三（不用流水线）把每个 micro-batch 的不均变成每步一次的跨卡不均**，交给按算量打包处理。

## 五、MoE 的 VLM：专家并行与视觉编码器

### 1. 两个预训练配方

Megatron-Bridge v0.8.0 的两个 MoE 预训练配方（都冻结语言模型与 ViT、只训 merger，序列 4096）：

| 配方 | 卡数 | TP | PP | CP | EP | 数据并行 | 语言模型 |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen3_vl_30b_a3b_pretrain_8gpu_h100_bf16_mock_config` | 8 | 4 | 2 | 1 | 4 | 1 | 48 层，宽 2048，128 个专家选 8 |
| `qwen3_vl_235b_a22b_pretrain_256gpu_h100_bf16_mock_config` | 256 | 4 | 16 | 2 | 8 | 2 | 94 层，宽 4096，128 个专家选 8 |

Table: Qwen3-VL 两个 MoE 预训练配方的并行度（`recipes/qwen_vl/h100/qwen3_vl.py`；模型结构来自 Hugging Face 的 config.json）

两个模型的视觉编码器与 8B 的相同：27 层、宽 1152 的 ViT 加 4 个 merger，只是 merger 的输出宽度跟着语言模型变（30B 是 2048）。

专家的切法还有一个配方里没写的维度：专家内部的张量并行度 [ETP](# "tip: Expert Tensor Parallelism，专家张量并行：一个专家自己的权重再按 TP 的方式切开。")。Megatron-Core 不设时让它等于 TP，Megatron-Bridge 改了这个默认：

```python title="src/megatron/bridge/models/transformer_config.py：_set_moe_expert_tensor_parallel_default（Megatron-Bridge v0.8.0）"
def _set_moe_expert_tensor_parallel_default(config: MCoreTransformerConfig) -> None:
    if config.expert_tensor_parallel_size is None and config.expert_model_parallel_size > 1:
        config.expert_tensor_parallel_size = 1
```

所以两个配方的专家都不再切开：一个专家的三个矩阵完整地在一张卡上。Megatron-Core 为专家另建一套进程网格，要求 ETP × EP × PP 整除总卡数：30B 是 1 × 4 × 2 = 8，235B 是 1 × 8 × 16 = 128，剩下的 2 是专家的数据并行度。

### 2. 视觉编码器与专家各在哪张卡

![Qwen3-VL-30B-A3B（8 卡）与 235B-A22B 第一段（16 卡）每张卡上放着什么](/img/in-post/heterogeneous-model-parallelism-vlm-and-video-dit-moe-placement.svg)

**说明**：

1. **视觉编码器只按 TP 切，不参与 EP**：它是稠密的，`get_vision_model_config` 里 `num_moe_experts = None`、`expert_model_parallel_size = 1`。30B 的第一段 4 张卡各持有 ViT 的 1/4；235B 的第一段 16 张卡里，每个 TP 组（4 张）持有一份完整的 ViT，CP 与数据并行方向上各复制一份，共 4 份。
2. **专家沿同一组卡摊开**：30B 的第一段 4 张卡同时是一个 TP 组和一个 EP 组，每张卡持有 24 层 × 32 个专家；235B 的 EP 组是 TP 4 × CP 2 的 8 张卡，每张卡 16 个专家。这是 Megatron-Core 让 EP 组与 TP / CP 组重叠的做法：开了 SP 与 CP 之后，这 8 张卡持有的 token 互不相同，正好把各自的 token 经 all-to-all 发给专家。
3. **第二段及以后只有语言模型**：视觉编码器的权重与计算都只在第一段，专家在每一段都有。

### 3. MoE 让视觉编码器相对变重

MoE 的语言模型参数多，每个 token 经过的参数（激活参数）却少；视觉编码器是稠密的，一张图的算量不变：

| 模型 | 语言模型激活参数 | 语言模型前向（4096 token） | 三张 1024² 图的 ViT 前向 | ViT ÷ 语言模型 |
|---|---:|---:|---:|---:|
| Qwen3-VL-8B | 8.2B（稠密） | 67.0 T | 17.4 T | 26% |
| Qwen3-VL-30B-A3B | 3.35B | 31.5 T | 17.2 T | 54% |
| Qwen3-VL-235B-A22B | 22.2B | 202.5 T | 17.4 T | 9% |

Table: 视觉编码器相对语言模型的算量（激活参数按 config 结构计算，含 lm_head；按公式估算）

**30B-A3B 的视觉编码器相对最重**：语言模型每个 token 只过 3.35B 参数，三张图的 ViT 前向就到了它的一半多。按配方的第一阶段训练（视觉编码器只前向；语言模型前向加只算输入梯度的反向）算每段的活：

| 这个 micro-batch 的图像数 | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 第一段：24 层 + 视觉编码器 | 32.3 T | 38.0 T | 43.8 T | 49.5 T |
| 第二段：24 层 + `lm_head` | 37.4 T | 37.4 T | 37.4 T | 37.4 T |

Table: Qwen3-VL-30B-A3B 第一阶段每段每个 micro-batch 的算量（24 / 24 切分，按公式估算）

**说明**：

- 48 层平分成 24 / 24，`lm_head` 的 5.1 TFLOPs（前向加输入梯度）在第二段，正好抵掉一张图的视觉编码器；
- 图像数为 1 时两段几乎一样重；为 3 时第一段重 32%；
- 平均 1.5 张时第一段 40.8 T、第二段 37.4 T，第一段重 9%：这个配方没有调切分，按第四章方案一可以把第一段的 1 层挪给第二段。

### 4. 235B：16 段流水线与 CP 2 下的第一段

235B 的配方有两处要看源码才知道的事。

**1、94 层不能平分成 16 段。**配方只设了 `pipeline_model_parallel_size = 16`，没有给首末两段指定层数，也没有开 embedding / loss 计入切分。Megatron-Core 0.21.0 的 `get_num_layers_to_build` 在这种情况下要求层数整除段数：

```python title="megatron/core/transformer/transformer_block.py：get_num_layers_to_build 的均分分支（Megatron Core 0.21.0，节选）"
num_layers = config.num_layers
if config.account_for_embedding_in_pipeline_split:
    num_layers += 1
if config.account_for_loss_in_pipeline_split:
    num_layers += 1
assert (
    num_layers % config.pipeline_model_parallel_size == 0
), f"{num_layers=} should be divisible by {config.pipeline_model_parallel_size=}"
```

94 ÷ 16 不是整数。同样是 TP 4 × PP 16 × CP 2 × EP 8 的纯文本 Qwen3-235B-A22B 配方（`recipes/qwen/h100/qwen3_moe.py`）设了这两个开关：

```python title="src/megatron/bridge/recipes/qwen/h100/qwen3_moe.py：235B-A22B 的流水线切分（Megatron-Bridge v0.8.0，节选）"
cfg.model.pipeline_model_parallel_size = 16
...
# Pipeline split accounting
cfg.model.account_for_embedding_in_pipeline_split = True
cfg.model.account_for_loss_in_pipeline_split = True
```

94 + 2 = 96 = 16 × 6：第一段 5 层加 embedding，最后一段 5 层加 `lm_head`，中间每段 6 层。按源码读，VLM 配方要补上这两行（或指定首末段层数）才能建出模型；下面按补上之后的 5 / 6 × 14 / 5 切分算。这个问题已报给上游（[NVIDIA-NeMo/Megatron-Bridge#7330](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/7330)），同样的原因也让 H100 的 PP 8 性能配方切不开。

**2、CP 2 时每个 CP rank 都编码全部图像。**`vision_dp_when_cp` 默认为假，这时视觉编码器不按 CP 切：同一个 micro-batch 的两个 CP rank 各自对全部图像跑一遍视觉编码器，拼好整条序列的词向量，再各取自己那一半 token。打开它，图像按个数分给 CP rank，各自编码后 all-gather：

```python title="src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py：Qwen3VLModel.forward 里 CP 下的视觉编码（Megatron-Bridge v0.8.0，节选）"
if cp_size > 1 and self.config.vision_dp_when_cp:
    # !ref split +6
    vision_data, vision_grid_thw, cp_img_num, images_padded = qwen3vl_cp_split(
        cp_size, vision_data, vision_grid_thw,
    )
    vision_data, vision_grid_thw, seqlen_on_cp_ranks = get_vision_cp_data(
        vision_data, vision_grid_thw, self.square_merge_size,
        cp_img_num, images_padded, cp_rank, cp_size,
    )
vision_embeds, deepstack_feature_lists = self.vision_model(
    hidden_states=vision_data, grid_thw=vision_grid_thw,
)
if cp_size > 1 and self.config.vision_dp_when_cp:
    # !ref gather +3
    ensure_requires_grad_for_cp_collective((vision_embeds, *deepstack_feature_lists))
    vision_embeds = AllGatherVisionEmbeddings.apply(
        vision_embeds, seqlen_on_cp_ranks, self.pg_collection.cp,
    )
```

**说明**：

- [分图像](#split)按个数分：`img_num // cp_size`，余数给前几个 rank；3 张图在 CP 2 下分成 2 + 1；
- [编码后 all-gather](#gather)，反向时 `AllGatherVisionEmbeddings.backward` 做一次 all-reduce 再取回自己那段的梯度；`ensure_requires_grad_for_cp_collective` 让没有图像或视觉编码器冻结的 rank 也参与这次集合通信，否则别的 rank 会卡死在那里。

按第一阶段训练、平均每个 micro-batch 1.5 张图，每个 CP rank 上的活（语言模型的层按 CP 2 各算一半 token）：

| 段 | 内容 | `vision_dp_when_cp = False` | `vision_dp_when_cp = True` |
|---|---|---:|---:|
| 第一段 | 5 层 + 视觉编码器 | 19.9 T | 17.0 T（较忙的 rank） |
| 中间段 | 6 层 | 13.4 T | 13.4 T |
| 最后一段 | 5 层 + `lm_head` | 16.3 T | 16.3 T |

Table: Qwen3-VL-235B-A22B 第一阶段每个 CP rank 每个 micro-batch 的算量（按公式估算）

**CP 把语言模型的活减半，却没有把视觉编码器的活减半**：默认设置下第一段是中间段的 1.48 倍。打开 `vision_dp_when_cp` 后，图像按整张分，图像数为 3、0、2、1 时较忙的 rank 分到 2、0、1、1 张，平均 1 张而不是 0.75 张，第一段降到 1.27 倍，仍是最慢的段，只比带 `lm_head` 的最后一段多 4%。第一段只剩 5 层，按方案一再让也只能让到 3 层，所以 235B 这种段数多、每段薄的配置，视觉编码器要么按 CP 分摊，要么单独一组卡。

### 5. 小结

1. **视觉编码器是稠密的**，只按语言模型的 TP 切、只在第一段；**专家按 EP 摊在每一段的同一组卡上**，Megatron-Bridge 默认 ETP = 1，EP 组与 TP × CP 组重叠。
2. **MoE 让视觉编码器相对变重**：30B-A3B 的语言模型每 token 只过 3.35B 参数，三张图的 ViT 前向是它的 54%。
3. **235B 配方的 94 层要靠 embedding / loss 计入切分才能分成 16 段**；CP 2 下默认每个 CP rank 都编码全部图像，第一段是中间段的 1.48 倍，开 `vision_dp_when_cp` 降到 1.27 倍。

## 六、DiT：图像用 FSDP，视频切序列

### 1. FLUX：12B 用 FSDP 就够

FLUX.1-dev 是 19 个双流块加 38 个单流块，两种块参数量不同、每 token 的算量相近；样本按分辨率分桶后形状一致，LLM 的三个前提基本成立。torchtitan 默认用 FSDP 8 训它（[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)的例子），Megatron-Bridge 的 FLUX 配方用 TP 2、CP 1。

上下文并行在这里没必要，也不划算：

- **没必要**：torchtitan 默认的 256² 一个样本 768 个 token（256 个图像 token 加 512 个文本 token），不重算时激活 4.3 GiB；1024² 是 4,608 个 token，全量重算后 2.0 GiB（[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)第六章）。一个样本放得进一张卡；
- **不划算**：CP 2 时每张卡 384 个 token。环形交换的每一步，算的是本卡的 Q 对一块 K/V 的 attention：$$4 \times 384^2 \times 3072$$ = 1.8 GFLOPs，约 5 µs；搬的是一块 K/V：$$384 \times 2 \times 3072 \times 2$$ 字节 = 4.7 MB，在 300 GB/s 的 NVLink 上约 16 µs。搬比算慢 3 倍，通信藏不住（第七章第 5 节给出一般的条件）。

### 2. Wan：一个样本 75,600 个 token

Wan2.1-14B 的 720p 81 帧视频，VAE 压成 21 × 90 × 160 的 latent，按 1 × 2 × 2 切 patch 后是 75,600 个 token（[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)第四章）：

| 项 | 数值 |
|---|---:|
| 一次前向 | 6.52 PFLOPs，attention 占 72% |
| 训练一个样本（前向 × 3） | 19.6 PFLOPs |
| 8 张 H100、MFU 0.4 时一个样本 | 6.2 s（不计重算；全量重算 8.2 s） |
| 训练状态（14.3B × 16 字节） | 213 GiB |
| 激活：不重算 / 全量重算 | 415 GiB / 39 GiB |
| 一层的激活（75,600 token） | 10.4 GiB |

Table: Wan2.1-14B 一个 720p 81 帧样本的账（按公式估算）

**一层的激活就有 10.4 GiB**：全量重算只留每层的输入，可反向重算某一层时，这一层的激活要整个展开。

### 3. 加流水线段还是切序列

Megatron-Bridge 的 Wan 14B 配方是 8 张卡 TP 2 × CP 4、开 SP、全量重算，`global_batch_size = 1`；1.3B 的预训练配方（`wan_1_3b_pretrain_8gpu_h100_bf16_config`）是 CP 8、不重算，1.3B 的文生视频配方（`seq_length = 43008`）是 CP 4。把 14B 的几种 8 卡切法放在一起（训练状态按分布式优化器算：bf16 参数 2 字节、bf16 梯度 2 字节（配方设了 `grad_reduce_in_fp32=False`），优化器状态 12 字节分到数据并行 × CP 上；激活按全量重算）：

| 8 卡切法 | 每卡训练状态 | 每卡激活 | 每卡合计 | 气泡 |
|---|---:|---:|---:|---|
| TP 2 × CP 4（配方） | 46.6 GiB | 4.9 GiB | 51.5 GiB | 无 |
| TP 2 × 数据并行 4 | 46.6 GiB | 19.6 GiB | 66.2 GiB | 无，但一步要 4 个样本 |
| TP 2 × PP 4 | 26.6 GiB | 8.8 GiB | 35.4 GiB | 一步 1 个样本时 75% |
| TP 1 × CP 8 | 73.2 GiB | 4.9 GiB | 78.1 GiB | 无 |

Table: Wan2.1-14B 一个 720p 81 帧样本在 8 张 H100 上的几种切法（全量重算，按公式估算）

**说明**：

1. **换成数据并行，放得下但用不上**：每卡 66.2 GiB，H100 的 79.6 GiB 放得下；可配方一步只有 1 个样本，4 个数据并行组分不到 4 个样本。就算一步凑够 4 个，激活也没有被切开：14.4 GiB 是 40 层的输入、5.2 GiB 是正在重算的那一层，按 72 GiB 的预算只剩约 6 GiB，至多能关掉一层的重算（一层约 5 GiB）。CP 4 把激活再除以 4，每卡 51.5 GiB，省下的显存可以少重算一些层。
2. **TP 2 是为了权重，CP 4 是为了序列**：TP 1 × CP 8 的激活与配方相同，但每卡要放 14.3B 参数的 bf16 权重与梯度，训练状态 73.2 GiB，合计 78.1 GiB，几乎占满整张卡。
3. **流水线放得下，但气泡太大**：PP 4 每卡只放 10 层，显存最省；可配方一步只有 1 个样本，流水线里只有一个 micro-batch，任何时刻只有一段在干活，75% 的时间在等。Megatron-Bridge 公布的 H100 实测配置是 128 卡、全局 batch 128、TP 2 × CP 4，每个数据并行组一步 8 个样本；换成 PP 4，$$m = 8$$ 时空闲仍有 $$\frac{3}{11} = 27\%$$。
4. **CP 的通信藏得住**：CP 4 时每卡 18,900 个 token（TP 2 再把 40 个头分成两半）。环形交换的每一步，本卡算一块 attention $$4 \times 18900^2 \times 2560$$ = 3.66 TFLOPs，约 9.2 ms；传一块 K/V $$18900 \times 2 \times 2560 \times 2$$ 字节 = 194 MB，在 NVLink 上约 0.65 ms，**算的时间是搬的 14 倍**。

**流水线切的是层，每一段仍要处理整条序列；上下文并行切的是序列，每张卡只处理一段 token。**视频样本少而大，一步里凑不出足够的 micro-batch 填满流水线，而 attention 占七成、序列又长，正好是 CP 通信藏得住的情形。

1.3B 的预训练配方说明了 CP 的另一个用法：模型小（30 层，宽 1536），训练状态不是问题，配方干脆不开重算，用 CP 8 摊激活。480p 81 帧（32,760 个 token）不重算的激活约 58 GiB，CP 8 后每卡 7.3 GiB。**CP 在这里替代的是激活重算**，省下重算那一次前向（约四分之一的算量）。

Megatron-Bridge 公布的 Wan 2.1 14B 实测（`examples/models/wan/performance-summary.md`，NeMo 25.09 容器）：DGX-H100 128 卡、全局 batch 128、序列 37,440、TP 2 / SP / CP 4，每卡 325.77 TFLOP/s，即 MFU 约 0.33。

### 4. 小结

1. **图像 DiT 用 FSDP 就够**：256² 一个样本 768 个 token，CP 2 时搬 K/V 比算 attention 慢 3 倍。
2. **视频 DiT 一个样本 75,600 个 token、一层激活 10.4 GiB**：Wan 14B 的配方用 TP 2 放权重、CP 4 切序列，每卡 51.5 GiB。
3. **不加流水线段是因为样本少**：一步 1 个样本时 4 段流水线空闲 75%，8 个样本时仍有 27%；CP 没有气泡，每步算的时间是搬 K/V 的 14 倍。

## 七、双向 attention 下的上下文并行

> **视频 DiT 的 attention 是双向的，上下文并行还要不要像 LLM 那样做负载均衡？打包了多个样本的序列又怎样切？[^q4]**

### 1. 一条序列切到 4 张卡后每卡持有什么

CP 的机制在[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#四上下文并行)里讲过：每张卡固定持有 $$N / \text{CP}$$ 个 token 的 Q、K、V，K/V 块沿环传 $$\text{CP} - 1$$ 步，每收到一块就用 online softmax 合并一次。Wan 14B 配方的一张卡（TP 2 × CP 4）持有：

- 层与层之间：75,600 ÷ 4 ÷ 2 = 9,450 个 token 的隐状态（SP 在 TP 组内再切一半）；
- attention 里：18,900 个 token 的 Q、K、V，20 个头（40 个头按 TP 分两半）；
- 环形交换的每一步：自己的 Q 加上来自另一张卡的 18,900 个 token 的 K、V，一块 194 MB。

[TE](# "tip: Transformer Engine，NVIDIA 的 Transformer 算子库；Megatron 的 CP attention 在它的 DotProductAttention 里实现。") 的 CP 有几种通信方式，由 `cp_comm_type` 选：`p2p`（环形点对点，可与计算重叠）、`all_gather`（一次收齐全部 K/V，不能重叠）、`a2a`（DeepSpeed-Ulysses 式的按头 all-to-all）、`a2a+p2p`（节点内 all-to-all、节点间环形）。Wan 的配方没有设，Megatron-Core 传给 TE 的默认是 `p2p`。

### 2. 因果与双向：要不要负载均衡

LLM 的因果掩码让 token 只看自己之前的 token。顺序切成 4 块时，第一张卡的 Q 只看自己那块 K/V，最后一张卡的 Q 要看全部 4 块，算量是 1 : 3 : 5 : 7（以半块为单位），最慢的卡是平均的 1.75 倍。LLM 的 CP 因此把序列切成 $$2 \cdot \text{CP}$$ 块，第 $$i$$ 张卡拿第 $$i$$ 块与第 $$2 \cdot \text{CP} - 1 - i$$ 块，头尾配对后各卡相等。

双向 attention 里每个 Q 都看全部 K/V，**顺序切的每张卡都要算自己的 Q 对整条序列，天然相等**，不需要头尾配对。PyTorch 的环形 attention 把这件事写在每一步的分支里：

```python title="torch/distributed/tensor/experimental/_context_parallel/_attention.py：_is_causal_behavior（PyTorch v2.16.0）"
def _is_causal_behavior(
    rank: int, world_size: int, i: int, is_causal: bool
) -> _CausalBehavior:
    # !ref noncausal +1
    if not is_causal:
        return _CausalBehavior.NOT_IS_CAUSAL

    if i == 0:
        return _CausalBehavior.IS_CAUSAL

    source_rank = (rank - i) % world_size
    # !ref skip +4
    if source_rank < rank or _cp_options.enable_load_balance:
        return _CausalBehavior.NOT_IS_CAUSAL
    else:
        return _CausalBehavior.SKIP
```

**说明**：

- 第 $$i$$ 步用的是来自第 $$(\text{rank} - i) \bmod \text{CP}$$ 张卡的 K/V；
- [双向时](#noncausal)每一步都整块算，每张卡做 CP 次同样大小的 attention；
- [因果且不做负载均衡时](#skip)，来自后面卡的 K/V 整块跳过：第 0 张卡只算 1 次，最后一张卡算 CP 次。`_templated_ring_attention` 开头还有一处检查：双向 attention 打开负载均衡，直接报错 ``Load balancing requires `is_causal=True`.``

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：PyTorch 环形 attention 每一步怎样决定算不算这一块 K/V
flowchart TB
    S["<b>第 i 步</b><br/>• 收到来自 (rank − i) mod CP 的 K/V<br/>• 同时把手上的 K/V 发给下一张卡"]
    Q1{"is_causal？"}
    Q2{"i = 0？"}
    Q3{"来源在前，或开了均衡？"}
    DIAG["<b>按因果掩码算</b><br/>IS_CAUSAL：本卡自己那块"]
    FULL["<b>整块算</b><br/>NOT_IS_CAUSAL"]
    SKIP["<b>跳过</b><br/>SKIP：来自后面的卡"]
    M["<b>online softmax 合并</b><br/>sdpa_merger.step"]
    S --> Q1
    Q1 -- "否：视频 DiT、FLUX" --> FULL
    Q1 -- "是：LLM" --> Q2
    Q2 -- "否" --> Q3
    Q2 -- "是" --> DIAG
    Q3 -- "是" --> FULL
    Q3 -- "否" --> SKIP
    FULL --> M
    DIAG --> M
```

torchtitan 的 FLUX 训练正是按双向处理的。切分在 `FluxModel.preprocess_inputs` 里，加噪之后、进模型之前：

```python title="torchtitan/models/flux/model.py：FluxModel.preprocess_inputs 里的 CP 切分（torchtitan v0.5.0，节选）"
if parallelism_context.cp_enabled:
    cp_inputs = {
        "img": latents,
        "img_ids": latent_pos_enc,
        "txt": t5_encodings,
        "txt_ids": text_pos_enc,
        "target": target,
    }
    ...
    cp_inputs = context_parallel.shard_tensors(
        cp_inputs,
        input_shardings=input_sharding,
        # !ref perm
        permutation=permutation,
    )
```

attention 里不走环，而是先把 K/V 沿序列收齐，再算本卡的 Q：

```python title="torchtitan/models/flux/layers.py：_prepare_flux_attention_inputs（torchtitan v0.5.0，节选）"
cp_group = spmd_mesh_group(CP)
if cp_group is not None:
    k_BLHK, v_BLHV = (
        # !ref gather +6
        spmd.redistribute(
            x_BLHD,
            cp_group,
            src=spmd.S(1),
            dst=spmd.R,
            backward_options={"op_dtype": x_BLHD.dtype},
        )
        for x_BLHD in (k_BLHK, v_BLHV)
    )
return _pack_attention_inputs(q_BLHK, k_BLHK, v_BLHV)
```

**说明**：

- [`permutation`](#perm) 是负载均衡用的重排。FLUX 只允许 `None`，即按原顺序切成 CP 块，图像 latent 与 T5 文本嵌入各自沿序列切开；CP 大于 1 时配了 `context_parallel_load_balancer`，构造配置时就报错；
- [收齐 K/V](#gather)：从「按序列维切开」（`S(1)`）变成「每卡一份」（`R`）。每张卡用自己那 1/CP 的 Q 对整条序列的 K/V 算一次 attention。总字节数和环形一样，但要等收齐了才能算，不能和计算重叠。

### 3. 打包之后按文档切

[《变长样本》](/variable-length-samples-bucketing-and-packing.html)讲过，Wan 的数据必须打包：一包里可以是一段视频加几张图，各样本只在自己内部做 attention（`cu_seqlens` 划出边界）。这时「双向就天然均衡」不再成立。设 1.3B 的文生视频配方一包 42,120 个 token：一段 480p 81 帧的视频（32,760）加 6 张 480p 的图（各 1,560），CP 4。

![打包序列在 CP 4 下的两种切法：顺序切时最后一张卡几乎只有图像，按文档切时每张卡持有每个样本的四分之一](/img/in-post/heterogeneous-model-parallelism-vlm-and-video-dit-cp-split.svg)

**说明**：

1. **顺序切**：每卡 10,530 个 token。前三张卡全是视频 token，每个 Q 要看 32,760 个 K；第四张卡只有 1,170 个视频 token，其余 9,360 个是图像 token，每个只看 1,560 个 K。attention 的算量（Q 数 × 所看 K 数）是 345、345、345、53（单位百万），最慢的卡是平均的 1.27 倍。
2. **按文档切**：每个样本自己切成 4 份（Megatron 实际切成 8 份、头尾配对），每张卡拿每个样本的 1/4，算量都是 272。
3. **按文档切要求每个样本的长度能被 $$2 \cdot \text{CP}$$ 整除**，这就是 `WanTaskEncoder` 在 CP > 1 时把每个样本补齐到 $$2 \cdot \text{CP}$$ 倍数的原因。

Megatron-Bridge 的 Wan 走的就是按文档切：`thd_split_inputs_cp` 用 `cu_seqlens_q_padded` 调 Megatron-Core 的 `get_batch_on_this_cp_rank`，有 `cu_seqlens` 时进入按文档切的分支：

```python title="megatron/core/utils.py：_get_batch_on_this_cp_rank_per_document_balancing（Megatron Core 0.21.0，节选）"
cu_seqlens_for_te = (
    batch["cu_seqlens_padded"]
    if batch["cu_seqlens_padded"] is not None
    else batch["cu_seqlens"]
)[0]
...
index = tex.thd_get_partitioned_indices(
    cu_seqlens_for_te, sequence_tensor.size(1), cp_size, cp_rank
)
```

TE 的 `thd_get_partitioned_indices` 对每个文档各自做头尾配对。对双向 attention 来说，头尾配对这一步多余但无害：每张卡拿到的仍是每个文档的 1/CP。真正起作用的是「每个文档各切一份」。

### 4. 文本条件也被切开

Wan 每层还有一个 cross-attention：视频 token 做 Q，文本嵌入（umT5，补齐到 512 个 token）做 K/V。Megatron-Bridge 在 CP 下把文本也切开：

```python title="src/megatron/bridge/diffusion/models/wan/flow_matching/flow_matching_pipeline_wan.py：prepare_inputs 的 CP 切分（Megatron-Bridge v0.8.0，节选）"
if parallel_state.get_context_parallel_world_size() > 1:
    noisy_latents = thd_split_inputs_cp(
        noisy_latents,
        packed_seq_params["self_attention"].cu_seqlens_q_padded,
        parallel_state.get_context_parallel_group(),
    )
    # TODO (pmannan): Disable CP for CrossAttention as KV context is small.
    # We don't need to split context embeddings across context parallelism
    # if we disable context parallelism for cross-attention
    context_embeddings = thd_split_inputs_cp(
        context_embeddings,
        packed_seq_params["cross_attention"].cu_seqlens_kv_padded,
        parallel_state.get_context_parallel_group(),
    )
```

**说明**：

- 文本嵌入切成 4 份，每卡 128 个 token；cross-attention 也要走一遍环，每步传一块 $$128 \times 2 \times 2560 \times 2$$ 字节 = 1.3 MB 的 K/V，对应 $$4 \times 18900 \times 128 \times 2560$$ = 25 GFLOPs 的计算；
- 量都很小，但每层多出 CP − 1 次点对点通信，每次的固定启动开销与 1.3 MB 的传输时间同一量级；注释里的 TODO 就是想让 cross-attention 不走 CP：每卡放完整的 512 个 token 的文本 K/V 只要 5 MB；
- loss 端同样按 `cu_seqlens_q_padded` 切 target 与 loss_mask，每卡只算自己那些 token 的 loss。

### 5. 通信藏得住的条件

环形交换的每一步，本卡用 $$n$$ 个 token 的 Q 对 $$n$$ 个 token 的 K/V 算一块 attention，同时搬下一块 K/V：

$$
\frac{\text{一步的计算}}{\text{一步的搬运}} = \frac{4 n^2 d_q}{2 \cdot n \cdot d_{kv} \cdot 2} = n \cdot \frac{d_q}{d_{kv}} \ \ \text{FLOP / 字节}
$$

$$n = N / \text{CP}$$ 是每卡的 token 数，$$d_q$$、$$d_{kv}$$ 是 Q 与 K（或 V）的宽度（TP 切头时分子分母同除）。它和[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)里 FSDP 分片冻结编码器的条件同一个形式：比值要大于 $$\eta \cdot \text{峰值} / \text{带宽}$$，H100、MFU 0.4 时 NVLink（300 GB/s 单向）上是 1,319，跨节点的 [IB](# "tip: InfiniBand，节点间网络；NDR 400 Gb/s 一端约 50 GB/s（单向）。")（50 GB/s 单向）上是 7,912。

| 负载 | 每卡 token 数 $$n$$ | $$d_q / d_{kv}$$ | 比值 | NVLink 上 | 跨节点 IB 上 |
|---|---:|---:|---:|---|---|
| FLUX 256²，CP 2 | 384 | 1（MHA） | 384 | 藏不住 | 藏不住 |
| FLUX 1024²，CP 2 | 2,304 | 1 | 2,304 | 藏得住 | 藏不住 |
| Wan 14B 720p，CP 4 | 18,900 | 1 | 18,900 | 藏得住 | 藏得住 |
| Wan 14B 720p，CP 8 | 9,450 | 1 | 9,450 | 藏得住 | 藏得住 |
| Qwen3-8B 128K，CP 8 | 16,384 | 4（[GQA](# "tip: Grouped-Query Attention，分组查询注意力：几个 Q 头共用一组 K/V 头，K/V 只有 Q 的几分之一宽。")） | 65,536 | 藏得住 | 藏得住 |

Table: 环形 CP 每步计算与搬运之比（H100、MFU 0.4，按公式估算）

**视频 DiT 的 CP 可以跨节点**：Wan 14B 的 720p 样本 CP 开到 9（$$75600 / 9 = 8400 > 7912$$）在 IB 上仍藏得住。Wan 是 [MHA](# "tip: Multi-Head Attention，每个 Q 头都有自己的 K/V 头，K/V 与 Q 一样宽。")，K/V 与 Q 一样宽，同样的 token 数下比 GQA 的 LLM 多搬 4 倍的字节。

### 6. 小结

1. **双向 attention 顺序切就均衡**：每个 Q 都看全部 K/V，不需要因果掩码下的头尾配对；PyTorch 对双向 attention 打开负载均衡直接报错，torchtitan 的 FLUX 只允许顺序切。
2. **打包后要按文档切**：一包视频加图像顺序切时最慢的卡是平均的 1.27 倍；Megatron 的 THD 路径对每个文档各自切分，要求每个样本补齐到 $$2 \cdot \text{CP}$$ 的倍数。
3. **Wan 的文本条件也被切开**，cross-attention 每层多走一遍环，量小但次数多。
4. **藏得住的条件是 $$n \cdot d_q / d_{kv} > \eta \cdot \text{峰值} / \text{带宽}$$**：Wan 720p 每卡 18,900 个 token，NVLink 与 IB 上都藏得住；FLUX 256² 只有 384。

## 八、与 LLM 长上下文训练的对照

> **同样是把一条长序列切到多卡，视频 DiT 与 LLM 的长上下文训练有什么相同、有什么不同？[^q5]**

Qwen3-8B 的一条 128K 序列与 Wan2.1-14B 的一段 720p 视频，前向分别是 7.05 PFLOPs 与 6.52 PFLOPs，attention 都占 72%，是同一个量级的负载：

| 项 | LLM 长上下文：Qwen3-8B，131,072 token | 视频 DiT：Wan2.1-14B，720p 81 帧 |
|---|---|---|
| 一次前向 | 7.05 PFLOPs，attention 72% | 6.52 PFLOPs，attention 72% |
| 掩码 | 因果 | 双向（`AttnMaskType.padding`） |
| CP 怎样分 token | 必须头尾配对，否则最慢的卡是平均的 1.75 倍（CP 4） | 单个样本顺序切就均衡；打包后按文档切 |
| K/V 宽度 | GQA：8 个 K/V 头，$$d_{kv} = d_q / 4$$ | MHA：40 个 K/V 头，$$d_{kv} = d_q$$ |
| 每步计算 ÷ 搬运 | $$4n$$ | $$n$$ |
| 序列里还有什么 | 只有自己 | cross-attention 的 512 个文本 token，也被 CP 切开 |
| 长样本占多少 | 长上下文阶段才有，通常只是训练的一小段 | 每个视频样本都长，从头到尾都要 CP |
| 一个样本的 loss | 每个 token 一项 | 每个 token 一项，整包共用一个时间步 |
| 数据 | 一个 token 4 字节 | 预先算好的 latent 9.2 MiB 加文本嵌入（盘上约 1.77 MiB，内存中补到 512 个 token 是 4 MiB） |

Table: LLM 长上下文训练与视频 DiT 训练的上下文并行对照

**说明**：

1. **相同的是机制**：两者都用环形或按头 all-to-all 交换 K/V，都用 online softmax 合并，梯度都在数据并行 × CP 上归约（Megatron 的 `dp_cp_group`）。LLM 长上下文训练学到的 CP 配置方法（[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)的[「什么时候要 CP」](/thousand-gpu-configuration-deriving-parallelism.html#5-什么时候要-cp)）直接可用。
2. **不同的是分配**：因果掩码要头尾配对，双向不要；但视频打包后要按文档切，这一点 LLM 的打包训练同样需要（Megatron 用的是同一个按文档切的函数）。
3. **视频的 K/V 更宽**：MHA 让每步搬的字节是同样 token 数的 GQA 模型的 4 倍，CP 能开多大由它定。
4. **视频的 CP 是常态**：LLM 只在最后的长上下文阶段开 CP，视频 DiT 从第一步就开；所以 CP 的通信效率在视频训练里直接决定 MFU。推理侧的同一个问题见扩散推理系列的[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)：视频生成推理同样以序列并行为主。

## 九、实现对照与练习

### 1. 实现对照

| 机制 | Megatron-Bridge v0.8.0 | torchtitan v0.5.0（flux） | diffusers v0.44.0（训练脚本） |
|---|---|---|---|
| VLM 的视觉编码器放在哪 | Qwen3-VL：流水线第一段（`pre_process`），只按 TP 切；`DistTrainConfig` 或 MegatronMIMO 可放到单独一组卡 | flux 不涉及 | 无 VLM |
| 流水线切分 | `num_layers_in_first/last_pipeline_stage`、`account_for_embedding/loss_in_pipeline_split` | flux 不用流水线 | 不支持 |
| 专家并行 | EP，默认 ETP = 1；视觉编码器不参与 | 无 | 无 |
| CP 下的视觉编码器 | 默认每个 CP rank 编码全部图像；`vision_dp_when_cp` 按图像个数分 | 无 | 无 |
| DiT 的切法 | FLUX：TP 2；Wan：TP 2 × CP 4（14B）、CP 8（1.3B 预训练）、CP 4（1.3B 文生视频） | FSDP / HSDP，可加 CP | accelerate 的 DDP / FSDP / DeepSpeed |
| CP 的实现 | TE 的 DotProductAttention，`cp_comm_type` 默认 p2p | 模型自己沿序列 all-gather K/V（`_prepare_flux_attention_inputs`） | `ContextParallelConfig` 只用于推理 |
| CP 的 token 分配 | 打包序列按文档头尾配对（`thd_get_partitioned_indices`） | `permutation=None`，顺序切 | — |

Table: 异构模型的切法在三个框架里的实现对照

torchtitan 一列只看 FLUX。它另有多模态的 Qwen3.5，视觉编码器同样放在流水线第一段，但没有附带训练配方。

### 2. 练习：流水线时间线模拟

第三、四章的步时间与空闲比例都来自下面这个脚本：纯 Python，按 Megatron 的 1F1B 顺序给每段排前向与反向，每个前向等上一段、每个反向等下一段，不计段间通信。改 `IMGS`、切分和 `ETA`，看第一段什么时候成为瓶颈。

```python title="vlm_pipeline_sim.py：Qwen3-VL-8B 四段流水线的 1F1B 模拟（按公式估算）"
PEAK, ETA = 989e12, 0.4                       # H100 bf16 稠密峰值、MFU
TF = 1e12
# Qwen3-8B 一层、4096 个 token 的前向：线性层、因果 attention
LIN, ATT = 56.9 / 36 * TF, 4.95 / 36 * TF
HEAD = 5.1 * TF                               # lm_head 前向
VIT = 5.8 * TF                                # 一张 1024² 图的视觉编码器前向


def ms(flops):
    return flops / (PEAK * ETA) * 1e3


def durations(split, imgs, frozen=False, vit_own_stage=False):
    """每段每个 micro-batch 的前向 / 反向毫秒数。frozen=True：只训 merger。"""
    stages = (["vit"] if vit_own_stage else []) + list(range(len(split)))
    dur = {}
    for s, st in enumerate(stages):
        for i, n in enumerate(imgs):
            if st == "vit":
                f, b = n * VIT, (0 if frozen else 2 * n * VIT)
            else:
                last = st == len(split) - 1
                f = split[st] * (LIN + ATT) + (HEAD if last else 0)
                # 冻结在 merger 之后：线性层只算 dX，attention 反向约 2 倍前向
                if frozen:
                    b = split[st] * (LIN + 2 * ATT) + (HEAD if last else 0)
                else:
                    b = 2 * f
                if st == 0 and not vit_own_stage:
                    f += n * VIT
                    b += 0 if frozen else 2 * n * VIT
            dur["F", s, i], dur["B", s, i] = ms(f), ms(b)
    return len(stages), dur


def order_1f1b(p, m, s):
    """Megatron 的 1F1B：先做 p - s - 1 个前向，再一前一后，最后补完反向。"""
    w = min(p - s - 1, m)
    order = [("F", i) for i in range(w)]
    for i in range(m - w):
        order += [("F", w + i), ("B", i)]
    return order + [("B", i) for i in range(m - w, m)]


def simulate(split, imgs, **kw):
    p, dur = durations(split, imgs, **kw)
    m = len(imgs)
    orders = [order_1f1b(p, m, s) for s in range(p)]
    end, free, ptr = {}, [0.0] * p, [0] * p
    while any(ptr[s] < len(orders[s]) for s in range(p)):
        for s in range(p):
            if ptr[s] == len(orders[s]):
                continue
            k, i = orders[s][ptr[s]]
            if k == "F":                      # 前向等上一段的同一个 micro-batch
                dep = end.get(("F", s - 1, i)) if s > 0 else 0.0
            else:                             # 反向等下一段的同一个 micro-batch
                dep = end.get(("B", s + 1, i)) if s < p - 1 else end[("F", s, i)]
            if dep is None:
                continue
            end[k, s, i] = free[s] = max(free[s], dep) + dur[k, s, i]
            ptr[s] += 1
    step = max(free)
    busy = sum(dur.values())
    return step, 1 - busy / (p * step)


IMGS = [3, 0, 2, 1, 0, 3, 1, 2]               # 8 个 micro-batch，共 12 张图
CASES = [
    ("纯文本，10/10/10/6", (10, 10, 10, 6), [0] * 8, {}),
    ("图像数 3,0,2,1,0,3,1,2，切法不变", (10, 10, 10, 6), IMGS, {}),
    ("同样 12 张图、每个 1 或 2 张，切法不变", (10, 10, 10, 6), [1, 2] * 4, {}),
    ("图像数 3,0,2,1,0,3,1,2，重切 6/11/11/8", (6, 11, 11, 8), IMGS, {}),
    ("视觉编码器单独一段（5 张卡）", (10, 10, 10, 6), IMGS, {"vit_own_stage": True}),
]
for frozen in (False, True):
    print("只训 merger" if frozen else "全量训练")
    for name, split, imgs, kw in CASES:
        for rep in (1, 4):                    # m = 8 与 m = 32
            step, bubble = simulate(split, imgs * rep, frozen=frozen, **kw)
            print(f"  {name}  m={8 * rep}  步时间 {step:.0f} ms  气泡 {bubble:.1%}")
```

**说明**：

- 不计段间的点对点通信：每个 micro-batch 段间传一个 $$4096 \times 4096$$ 的 bf16 激活（32 MiB），NVLink 上约 0.1 ms，比每段几十毫秒的计算小两个量级；
- 视觉编码器单独一段时假设它只占一张卡，用来看视觉卡的空闲；DistTrain 实际可以给视觉组更多或更少的卡；
- 把 `VIT` 换成 30B-A3B 的 5.72 T、把语言模型的数换成第五章的表，就能算 MoE 配方的情形。

### 3. 实践建议

有卡的读者可以在 Megatron-Bridge 上量出第三、四章的账：

1. **基线**：用 `qwen3_vl_8b_sft_2gpu_h100_bf16_config` 改成 PP 4（`pipeline_model_parallel_size=4`、`pipeline_dtype=torch.bfloat16`），模拟数据每个样本固定 1 张图，用 Nsight Systems 看各段的前向、反向时间与空等；
2. **图像数变化**：把模拟数据改成每个样本 0 到 3 张图，看第一段的时间与步时间，和本文的表对照；
3. **重新切分**：设 `num_layers_in_first_pipeline_stage=6`、`num_layers_in_last_pipeline_stage=8`，看空闲是否回到纯文本附近；
4. **视频 CP**：用 Wan 1.3B 的文生视频配方（CP 4），把 `cp_comm_type` 在 `p2p` 与 `a2a` 之间切换，看 attention 段的通信是否被计算盖住。

## 十、本文小结

1. **LLM 的切法默认了每层一样重、每个 micro-batch 一样重、一个样本放得进一张卡**；VLM 打破前两条，视频 DiT 打破第三条，图像 DiT 一条都没打破。
2. **Megatron-Bridge 的 Qwen3-VL 把视觉编码器整个建在流水线第一段**，只按 TP 切；第一段随图像数变重，流水线按它的节拍走：Qwen3-VL-8B 4 段、每个 micro-batch 0 到 3 张图时，全量训练一步慢 44%，空闲停在 30% 左右，加大 micro-batch 数摊不掉。**大头是图像数的均值，方差只值一两个百分点。**
3. **三种出路**：少给第一段几层（修均值，Qwen3.5-VL 35B-A3B 配方的 16 / 24）、视觉编码器单独一组卡（DistTrain，按图像算量配卡数）、不用流水线（不均转到数据并行各卡之间，交给按算量打包）。
4. **MoE 的 VLM：视觉编码器只按 TP 切、只在第一段，专家按 EP 摊在每一段**（默认 ETP = 1，EP 组与 TP × CP 组重叠）。MoE 让视觉编码器相对变重，30B-A3B 三张图的 ViT 前向是语言模型的 54%；235B 的 94 层要靠 embedding / loss 计入切分才能分成 16 段，CP 2 下要开 `vision_dp_when_cp` 才不重复编码。
5. **图像 DiT 用 FSDP 就够；视频 DiT 切序列而不是切层**：Wan 14B 一个 720p 样本一层激活 10.4 GiB，一步样本少，流水线空闲 27% 到 75%；CP 4 没有气泡，每步算的时间是搬 K/V 的 14 倍。
6. **双向 attention 顺序切就均衡，打包后要按文档切**；CP 通信藏得住的条件是 $$n \cdot d_q / d_{kv} > \eta \cdot \text{峰值} / \text{带宽}$$。
7. **视频 CP 与 LLM 长上下文 CP 是同一个机制、同一量级的负载**（前向 7 PFLOPs 上下，attention 七成）；不同在掩码、K/V 宽度，以及视频从第一步起就要 CP。

## 十一、自测

1. Qwen3-VL-8B 切成 4 段流水线、全量训练，按 10 / 10 / 10 / 6 切分。一个装 3 张 1024² 图的 micro-batch，第一段的前向加反向是多少毫秒？是第二段的几倍？（H100，MFU 0.4）

   <details markdown="1">
   <summary>答案</summary>
   语言模型一层前向 1.72 TFLOPs，10 层前向加反向 $$3 \times 17.2 = 51.6$$ TFLOPs，即 130 ms；每张图的视觉编码器前向 5.8 TFLOPs、加反向共 17.4 TFLOPs，即 44 ms，3 张 132 ms。第一段 262 ms，第二段 130 ms，约 2 倍。详见[第三章](#三vlm-的流水线视觉编码器在第一段)。
   </details>

2. 第 1 题的流水线里，micro-batch 数从 8 加到 32，纯文本时空闲从 27.8% 降到 10.4%，带图（平均每个 1.5 张）不改切法时却停在 30% 左右。为什么？

   <details markdown="1">
   <summary>答案</summary>
   纯文本的空闲是填充与排空，$$\frac{p-1}{m+p-1}$$ 随 $$m$$ 变小。带图时第一段平均每个 micro-batch 196 ms，其余三段 130、130、117 ms，稳态下流水线每处理一个 micro-batch 的节拍是 196 ms，其余各段每拍都空等，这部分空闲约 $$1 - \frac{196 + 130 + 130 + 117}{4 \times 196} = 27\%$$，与 $$m$$ 无关。详见[第三章](#三vlm-的流水线视觉编码器在第一段)。
   </details>

3. Megatron-Bridge 的 Qwen3-VL 能不能把第一段的语言模型层数减到 2？为什么？

   <details markdown="1">
   <summary>答案</summary>
   不能。deepstack 把 ViT 第 8、16、24 层的特征加到语言模型第 0、1、2 层上，`Qwen3VLModel.__init__` 在第一段断言 deepstack 的个数（3）不超过本段的语言模型层数。所以第一段至少 3 层。详见[第三章](#三vlm-的流水线视觉编码器在第一段)。
   </details>

4. Qwen3-VL-30B-A3B 的预训练配方是 8 卡 TP 4 × PP 2 × EP 4。第一段的 4 张卡上，视觉编码器与专家各怎样放？一张卡持有多少个专家？

   <details markdown="1">
   <summary>答案</summary>
   视觉编码器只在第一段，按 TP 4 切，每张卡 1/4；它是稠密的，不参与 EP。Megatron-Bridge 在 EP > 1 时默认 ETP = 1，专家不再切开，第一段的 4 张卡同时是 TP 组与 EP 组，128 个专家分 4 份，每张卡每层 32 个，24 层。详见[第五章](#五moe-的-vlm专家并行与视觉编码器)。
   </details>

5. Qwen3-VL-235B-A22B 的预训练配方开 CP 2，`vision_dp_when_cp` 保持默认。同一个 micro-batch 的两个 CP rank 各编码多少张图？打开它之后呢？

   <details markdown="1">
   <summary>答案</summary>
   默认（假）时两个 CP rank 都编码这个 micro-batch 的全部图像，再各取自己那一半 token 的词向量，视觉编码器的活没有被 CP 分摊。打开后图像按个数分：`img_num // cp_size`，余数给前面的 rank，3 张图分成 2 + 1，编码后 all-gather。按第一阶段训练、平均 1.5 张图，第一段从中间段的 1.48 倍降到 1.27 倍（按较忙的 rank 算）。详见[第五章](#五moe-的-vlm专家并行与视觉编码器)。
   </details>

6. Wan2.1-14B 训练一个 720p 81 帧样本，8 张 H100、TP 2。为什么用 CP 4 而不是 PP 4？用气泡和通信各给一个数。

   <details markdown="1">
   <summary>答案</summary>
   配方一步只有 1 个样本，PP 4 的流水线里只有一个 micro-batch，空闲 $$\frac{3}{4} = 75\%$$；即使 128 卡、全局 batch 128，每个数据并行组也只有 8 个样本，空闲 $$\frac{3}{11} = 27\%$$。CP 4 没有气泡，环形交换每步算 3.66 TFLOPs（约 9.2 ms），搬 194 MB 的 K/V（NVLink 上约 0.65 ms），算的时间是搬的 14 倍。详见[第六章](#六dit图像用-fsdp视频切序列)。
   </details>

7. 一包 42,120 个 token：一段 32,760-token 的视频加 6 张 1,560-token 的图，双向 attention，CP 4。顺序切与按文档切，各卡 attention 的算量之比是多少？Megatron 用哪一种？

   <details markdown="1">
   <summary>答案</summary>
   顺序切每卡 10,530 个 token：前三张卡全是视频 token，各 $$10530 \times 32760 = 345$$ 百万；第四张卡 1,170 个视频 token 加 9,360 个图像 token，$$1170 \times 32760 + 9360 \times 1560 = 53$$ 百万。最慢的卡是平均的 1.27 倍。按文档切每张卡拿每个样本的 1/4，都是 272 百万。Megatron 的 THD 路径（`_get_batch_on_this_cp_rank_per_document_balancing`，TE 的 `thd_get_partitioned_indices`）按文档切，所以每个样本要补齐到 $$2 \cdot \text{CP}$$ 的倍数。详见[第七章](#七双向-attention-下的上下文并行)。
   </details>

[^q0]: 按公式估算（Qwen3-VL-8B 全量训练，H100、MFU 0.4，每个 micro-batch 4096 个 token）：Megatron-Bridge 把视觉编码器整个建在第一段，它只按 TP 切，第一段的前向加反向是 130 ms 加每张图 44 ms，3 张图时是第二段的 2 倍。纯文本按 10 / 10 / 10 / 6 切时，8 个 micro-batch 一步 1.41 s、空闲 27.8%；图像数依次 3、0、2、1、0、3、1、2 时一步 1.82 s、空闲 36.8%，算量只多 13%，时间多 29%。原因是稳态下流水线按最慢一段的节拍走：第一段平均每个 micro-batch 196 ms，其余各段 130 ms 上下，每拍都空等，这部分空闲约 27%，不随 micro-batch 数变小（$$m = 32$$ 时纯文本 10.4%、带图 29.7%）。大头是图像数的均值；同样 12 张图平均分只比随机分快 1% 到 3%。第一段的在途激活也随图像数涨，4 个在途 micro-batch 平均多 23.5 GiB（不切分）。详见[第三章](#三vlm-的流水线视觉编码器在第一段)。

[^q1]: 三种。方案一，少给第一段几层：用 `num_layers_in_first/last_pipeline_stage` 按平均图像数重新切（Qwen3-VL-8B 重切成 6 / 11 / 11 / 8，$$m = 32$$ 时一步从 6.53 s 降到 5.27 s；Qwen3.5-VL 35B-A3B 配方用 16 / 24 层），修掉均值，修不掉方差，第一段至少留 deepstack 要的 3 层，在途激活不变。方案二，视觉编码器单独一组卡：Megatron-Bridge 的 `DistTrainConfig`（或更通用的 MegatronMIMO），视觉组经点对点把视觉 token 与 deepstack 特征送给语言组，`vision_to_llm_dp_ratio` 调两组的数据并行比；第一段回到纯语言模型（例子里一步 4.64 s，接近纯文本），代价是视觉卡按图像算量配不好就闲着（1 张视觉卡配 4 段时闲 55%），且 `DistTrainConfig` 不支持视觉编码器开 CP 与 Energon 打包。方案三，不用流水线：每卡编码自己的图像，不均变成数据并行各卡之间每步一次，交给按算量打包，前提是模型靠 TP / EP / FSDP 放得下。例子里方案一每卡吞吐最高。详见[第四章](#四让视觉编码器离开关键路径)。

[^q2]: 视觉编码器是稠密的，只在流水线第一段，只按语言模型的 TP 切（`num_moe_experts = None`、EP 1），在 CP 与数据并行方向上复制。专家在每一段都有，按 EP 摊开；Megatron-Bridge 在 EP > 1 时默认 ETP = 1，专家不切开，EP 组与 TP（× CP）组是同一批卡。30B-A3B（TP 4 × PP 2 × EP 4，8 卡）：第一段 4 张卡各持有 ViT 的 1/4 与每层 32 个专家；235B-A22B（TP 4 × PP 16 × CP 2 × EP 8，256 卡）：EP 组是 TP 4 × CP 2 的 8 张卡，每卡每层 16 个专家。MoE 让视觉编码器相对变重：30B-A3B 三张图的 ViT 前向是语言模型前向的 54%（8B 是 26%）。235B 的 94 层按源码读要靠 embedding / loss 计入切分（96 = 16 × 6）才能分成 16 段；CP 2 下默认每个 CP rank 编码全部图像，第一段是中间段的 1.48 倍，开 `vision_dp_when_cp` 后 1.27 倍。详见[第五章](#五moe-的-vlm专家并行与视觉编码器)。

[^q3]: 流水线切的是层，每段仍要处理整条 75,600-token 序列，而视频样本少：Megatron-Bridge 的 Wan 14B 配方一步 1 个样本，4 段流水线只有一个 micro-batch，空闲 75%；128 卡、全局 batch 128 时每个数据并行组 8 个样本，空闲仍有 27%。上下文并行切的是序列，每张卡只持有 18,900 个 token（CP 4），没有气泡；attention 时交换 K / V，每步算 3.66 TFLOPs、搬 194 MB，算的时间是搬的 14 倍，通信藏得住。显存上，TP 2 × CP 4 每卡 51.5 GiB；换成 TP 2 × 数据并行 4 是 66.2 GiB，激活没有切开，而且一步 1 个样本分不到 4 组；TP 1 × CP 8 是 78.1 GiB，几乎占满；TP 2 放权重、CP 4 放序列。图像 DiT 不需要：FLUX 256² 一个样本 768 个 token，CP 2 时搬 K/V 比算 attention 慢 3 倍。详见[第六章](#六dit图像用-fsdp视频切序列)。

[^q4]: 单个样本不需要：双向 attention 里每个 Q 都看全部 K/V，顺序切的各卡算量相等；因果掩码下顺序切是 1 : 3 : 5 : 7，才需要头尾配对。PyTorch 的环形 attention 对双向 attention 打开负载均衡直接报错，torchtitan 的 FLUX 只允许顺序切。打包了多个样本的序列要按文档切：一包 32,760-token 视频加 6 张 1,560-token 图在 CP 4 下顺序切，最慢的卡是平均的 1.27 倍；Megatron 的 THD 路径对每个文档各自切分（TE 的 `thd_get_partitioned_indices` 还做了头尾配对，对双向 attention 多余但无害），所以 Wan 的每个样本要补齐到 $$2 \cdot \text{CP}$$ 的倍数。Megatron-Bridge 还把 Wan 的 512 个文本 token 也按 CP 切开，cross-attention 每层多走一遍环。详见[第七章](#七双向-attention-下的上下文并行)。

[^q5]: 相同的是机制与量级：Qwen3-8B 的一条 128K 序列与 Wan 的一段 720p 视频前向都在 7 PFLOPs 上下、attention 都占 72%；都用环形或按头 all-to-all 交换 K/V、online softmax 合并、梯度在数据并行 × CP 上归约。不同有四处：一是掩码，LLM 因果要头尾配对，视频双向不要，但打包后要按文档切；二是 K/V 宽度，Wan 是 MHA，每步计算与搬运之比是 $$n$$，Qwen3-8B 是 GQA，比值 $$4n$$，同样 token 数下视频多搬 4 倍字节；三是视频还有 512 个文本 token 的 cross-attention 也被切开；四是 LLM 只在长上下文阶段开 CP，视频从第一步就开，CP 的通信效率直接决定 MFU。详见[第八章](#八与-llm-长上下文训练的对照)。
