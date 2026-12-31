---
layout: post
series: efficient-inference
title: "高效推理与压缩（05）：KV cache 压缩：量化、驱逐与稀疏 attention"
subtitle: "KV Cache Compression: Quantization, Eviction and Sparse Attention"
tags: [AI, LLM, Inference, KV Cache, Long Context]
catalog: true
updated: 2026-12-29
date: 2026-04-25
---

《现代 LLM 结构》的[《Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)算过 KV cache 的账：Llama-3.1-70B 在 128K 上下文下每个请求的 KV 是 40 GiB，约为 141 GB 权重体积的三成，也超过 80 GB 显存的一半。decode 每步都要读取上下文里的 KV；batch 到 4 时，KV 读取量已接近权重读取。长上下文和并发会让 KV 成为 decode 的主要流量。GQA 将 KV head 数降到八分之一；MLA 每层每 token 只存 576 个数。这些是训练时确定的结构，训好之后不能改。

这一篇讲**训好之后**还能对 KV 做什么。三条路：**量化**（每个元素的字节从 2 降到 1 或 0.5 甚至 0.25）、**驱逐**（丢掉一部分 token 的 KV，只留"重要"的）、**稀疏 attention**（每步只读一部分 KV——如果模型训练时就这样，推理时可以精确地这样做）。三条路对输出分布的影响从小到大：量化是可控的噪声；驱逐是有损的、任务依赖的近似；训练时就稀疏的 attention 在推理时是精确的（但需要重新训练）。

KV 压缩是本系列里"退化最不均匀"的一类方法：摘要任务上驱逐 80% 的 KV 几乎无损，"大海捞针"上驱逐 20% 就可能失败。理解每种方法**丢掉的是什么信息**，是判断它在哪类任务上安全的唯一办法。

本篇要回答的核心问题是：

> **128K 上下文的 KV 从 40 GiB 压到 10 GiB，哪种办法在哪类任务上安全？[^q0]**

## 一、总览：三条路与它们丢掉的东西

本篇按「每种方法丢掉什么」组织：第二章先讲 KV 的数值结构，它决定误差怎么进入 attention；第三到五章是训好之后能做的三类压缩，量化丢精度，驱逐与合并丢掉或抹平一部分 token 的 KV，prompt 压缩不碰 KV、在 prefill 之前删字；第六章是训练时就定下的结构，稀疏 attention 与跨层共享在推理时不丢东西，但要重训；第七章算各方法的字节账与运行时开销；第八章把丢掉什么和省多少合起来，按负载形态给出决策表，回答核心问题；第九章是动手。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：KV 的数值结构 → 训好之后的三类压缩各丢掉什么 → 训练时结构 → 字节账 → 按负载的决策表 → 动手
flowchart TB
    C2["<b>KV 的数值结构（第二章）</b><br/>• key 有固定通道离群，value 没有<br/>• key 误差被 softmax 放大，value 误差被平均<br/>• 长序列上误差累积"]
    M["<b>训好之后的三类压缩（第三到五章）</b><br/>• KV 量化（第三章）<br/>◦ FP8 / INT8 几乎无损，字节减半<br/>◦ KIVI：key per-channel、value per-token<br/>• 驱逐与合并（第四章）<br/>◦ sink + 窗口、H2O、SnapKV、PyramidKV<br/>◦ 问题未知时在 needle 上失败<br/>◦ token 合并：相似 KV 平均成一个<br/>• prompt 压缩（第五章）<br/>◦ LLMLingua 系列：小模型打分，按预算删输入 token<br/>◦ 与 KV 量化相乘；破坏前缀缓存"]
    C6["<b>训练时结构（第六章）</b><br/>• NSA 三分支、MoBA 块路由<br/>• CLA、YOCO：多层共用一份 KV<br/>• 推理时精确，但要重训"]
    subgraph SUM["收束（第七、八章）"]
        direction TB
        C7["<b>成本（第七章）</b><br/>• 70B 128K：40 → FP8 20 → INT4 12.5 GiB<br/>• dequant 与打分的运行时开销<br/>• 与权重量化、投机解码叠加"]
        C8["<b>按负载选方法：决策表（第八章）</b><br/>• 八种负载形态<br/>• 各自推荐什么、压多少、不要做什么<br/>• 128K 的 KV 从 40 GiB 压到 10 GiB 的安全顺序"]
        C7 -->|"省多少加上丢什么，按负载选"| C8
    end
    C9["<b>动手（第九章）</b><br/>• needle 准确率随 KV 预算的曲线"]
    C2 -->|"误差怎么进 attention，决定各方法丢掉的是什么"| M
    M -->|"事后压缩总要丢东西：有训练能力就改结构"| C6
    C6 -->|"各方法省多少字节、花多少时间"| C7
    C8 -->|"在自己的任务上测出曲线"| C9
    classDef base fill:#e3f2fd,stroke:#1565c0;
    classDef meth fill:#e8f5e9,stroke:#2e7d32;
    classDef train fill:#fffde7,stroke:#9e9d24;
    classDef sum fill:#fff3e0,stroke:#ef6c00;
    classDef lab fill:#f3e5f5,stroke:#6a1b9a;
    class C2 base;
    class M meth;
    class C6 train;
    class C7,C8 sum;
    class C9 lab;
```

**说明**：

- **KV 的数值结构**：key 继承 hidden state 的通道离群，value 没有；两者的误差进入 attention 的方式不同，所以量化粒度要分开选（[第二章](#二kv-的数值结构)）。
- **KV 量化**：FP8 / INT8 字节减半几乎无损；KIVI 让 key 按通道、value 按 token 分组，4 bit 是舒适区，2 bit 靠粒度选择才不崩（[第三章](#三kv-量化)）。
- **驱逐与合并**：attention sink 必须保留；H2O、SnapKV、PyramidKV 按注意力打分留 token，问题未知时会丢掉以后要用的 token；token 合并把相似 KV 平均成一个，不丢但抹平差别（[第四章](#四驱逐与合并)）。
- **prompt 压缩**：LLMLingua、LongLLMLingua、LLMLingua-2 用小模型给输入 token 打分、按预算删字，KV 与 prefill 随输入同比例变少，能与 KV 量化相乘；看问题的压缩每个问题要重压，破坏前缀缓存（[第五章](#五prompt-压缩不碰-kv减少输入-token)）。
- **训练时结构**：NSA、MoBA 在训练时就只看部分 KV 块，CLA、YOCO 让多层共用一份 KV；推理时执行的就是训练时的计算，没有近似（[第六章](#六训练时结构稀疏-attention-与跨层共享)）。
- **成本**：Llama-3.1-70B 每 token 320 KiB 的字节账，dequant、打分的运行时开销，以及与权重量化、投机解码的叠加（[第七章](#七成本)）。
- **按负载选方法**：八种负载形态各自的推荐、预期压缩与不要做的事（[第八章](#八按负载选方法决策表)）。
- **动手**：在 RULER 与 LongBench 上测准确率随 KV 预算的曲线（[第九章](#九动手建议)）。

### 1. KV 压缩方法对照

| 方法 | 压缩什么 | 压缩比 | 丢掉什么 | 安全的任务 | 危险的任务 |
|---|---|---|---|---|---|
| KV 量化（INT8 / FP8） | 每元素字节 2 → 1 | 2× | 几乎不丢 | 全部 | — |
| KV 量化（INT4 / INT2，KIVI 一类） | 每元素字节 2 → 0.5 / 0.25 | 4–8× | 数值精度；长序列上累积 | 多数；短到中等上下文 | 超长上下文的精确检索 |
| 驱逐（StreamingLLM） | 只留 sink + 最近窗口 | 任意 | 窗口外的全部信息 | 流式对话、只依赖近期 | 任何需要回看的任务 |
| 驱逐（H2O / SnapKV / PyramidKV） | 按注意力得分留 top-k | 2–5× | 当前"不重要"但以后可能重要的 token | 摘要、QA（问题已知） | 多跳、needle、问题尚未到达 |
| token 合并 | 相似 KV 合成一个 | 2–3× | 细粒度差别 | 冗余多的输入 | 精确检索 |
| 跨层共享（CLA / YOCO） | 多层共用一份 KV | 2–L× | 各层独立的表示（需训练） | 训练时决定 | — |
| 训练时稀疏（NSA / MoBA） | 每步只读部分块 | 5–10× 的读取 | 不丢（精确等于训练时的模型） | 全部（模型就是这样训的） | 需要重新训练 |
| prompt 压缩（LLMLingua 系列） | 输入 token 数 | 2–20× | 输入的一部分文字 | 冗余大的输入；问题已知的多文档 QA | 推理步骤、代码与条文；依赖前缀缓存的多轮 |

Table: KV cache 压缩方法对照

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | KV 的数值结构 | key 的通道离群与 value 的均匀<br/>massive activations 与 sink 的关系<br/>误差怎么进入 attention |
| 三 | KV 量化 | FP8 / INT8 的免费午餐<br/>KIVI 的非对称粒度推导<br/>2 bit 的极限<br/>与 PagedAttention 的配合 |
| 四 | 驱逐与合并 | attention sink 的成因<br/>StreamingLLM<br/>H2O 的累计注意力<br/>SnapKV 的观察窗<br/>PyramidKV 的层分配<br/>驱逐在 needle 上失败的原因<br/>token 合并 |
| 五 | prompt 压缩 | LLMLingua 的困惑度打分与预算控制器<br/>LongLLMLingua 按问题打分、按文档排名分预算<br/>LLMLingua-2 的 token 分类<br/>压缩比与任务退化的公开数字<br/>适用与不适用的负载<br/>与 KV 量化叠加的账 |
| 六 | 训练时结构 | 稀疏 attention 的三种模式<br/>NSA 的三分支与可微选择<br/>MoBA 的块路由<br/>CLA / YOCO 的跨层共享<br/>为什么它们是精确的 |
| 七 | 成本 | 字节账<br/>量化 / 驱逐的运行时开销<br/>与投机解码、量化权重的叠加 |
| 八 | 按负载选方法 | 八种负载形态的决策表<br/>128K 的 KV 从 40 GiB 压到 10 GiB：哪种办法在哪安全 |
| 九 | 动手（建议） | needle 准确率随 KV 预算的曲线 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、KV 的数值结构

### 1. key 与 value 的分布不同

**例子**：一组合成张量。K 的第 3 个通道在所有 token 上都放大 12 倍；V 没有固定的离群通道，只让不同 token 的整体幅度变化。图里用同一套 signed INT4 量化器比较 per-channel 和 per-token 的重建误差。它是构造出来的例子，不是模型测量。

![合成 K 与 V 的通道热图，以及 signed INT4 按通道或按 token 分组时的 RMSE 对比](/img/in-post/kv-cache-compression-kivi-granularity.svg)

这组样本里，K 的普通通道按 channel 分组时 RMSE 是 0.092，按 token 分组是 0.538；V 则是 per-token 的 0.087，低于 per-channel 的 0.141。K 的 RMSE 只统计非离群通道，V 统计全部元素。

KV 量化的第一个事实（Liu 等 2024 KIVI 的分析；Hooper 等 2024 KVQuant 独立发现）：**key 有固定通道的离群值，value 没有**。

key 是 $$W_K$$ 作用在 hidden state 上的结果（再经过 RoPE）。hidden state 有通道级离群（[《量化感知训练、低比特与量化模型的评测》](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html)讲的 LayerNorm γ 放大的维度），$$W_K$$ 是线性的，这些离群传到 key 的某些通道上——对所有 token 都在同样的通道，幅度是其他通道的几十倍。RoPE 是逐对维度的旋转，不改变每对维度的范数，所以离群保留在原来的维度对上（只是在对内旋转）。

value 是 $$W_V$$ 作用在同一个 hidden state 上，理论上也会继承离群——但实证上 value 的分布在通道间接近均匀，没有系统性离群通道。一个解释是训练动力学：value 直接乘 attention 权重后求和进入输出，离群的 value 通道会主导输出、被后面的层"惩罚"；而 key 只参与点积打分，离群通道在点积里被 query 的对应通道"选择"（query 的这些通道小或大决定关注与否），是 attention 实现"关注特定位置"的机制之一。

### 2. 误差怎么进入 attention

**例子**：两个位置，原来的 logits 都是 0，attention 各占 0.5。若量化误差让其中一个 logit 增加 0.5，概率就变成约 0.622 和 0.378。key 误差先改写权重分配，value 误差则改写加权和里的内容。

key 的误差 $$\delta k$$ 进入 logits：$$q^\top (k + \delta k) = q^\top k + q^\top \delta k$$。softmax 对 logits 的误差是**指数级**敏感的——logits 差 1 对应概率比差 $$e$$。如果 $$q^\top \delta k$$ 在不同位置上的量级是 0.5，那么 attention 分布被明显扰动；且 query 在离群通道上的值大（那是它选择位置的方式），离群通道的 key 误差被 query 放大。这就是 key 量化比 value 量化难的原因。

value 的误差 $$\delta v$$ 进入输出：$$\sum_i a_i (v_i + \delta v_i) = \sum_i a_i v_i + \sum_i a_i \delta v_i$$。误差被 attention 权重加权平均——$$a_i$$ 之和为 1，如果 $$\delta v_i$$ 独立同分布，平均后的误差方差是单个的 $$\sum a_i^2 \le 1$$ 倍，通常远小于 1（attention 分散在多个位置时）。**value 的量化误差被 attention 的平均抑制**，key 的被 softmax 放大。

### 3. 长序列上的累积

decode 时每个新 token 的输出依赖对所有历史 KV 的 attention。历史 KV 的量化误差是固定的（写入时决定），不随时间累积；但**生成的 token 本身**依赖这些误差，下一个 token 的 KV 是在略偏的隐状态上算的，再被量化——误差通过生成的文本间接累积。在几千 token 的生成里这通常不显著，在几万 token 的推理链（推理模型）里可能显著。这是推理模型对 KV 量化更敏感的机制之一。

## 三、KV 量化

### 1. FP8 / INT8：免费的 2 倍

KV 到 8 bit——FP8 E4M3 per-tensor 或 per-head 静态 scale，或 INT8 per-token 动态——对几乎所有模型与任务无损（KL 增量在 0.001 nat 量级）。原因是 8 bit 的 255 个级别足够精细，即使 key 有 20 倍的离群，其他通道仍有十几个级别。vLLM 的 `kv_cache_dtype="fp8"` 就是这个，attention kernel 在读 KV 时 dequant。它的收益是 KV 字节减半、decode 的 KV 读取流量减半——长上下文下直接体现为 decode 速度。用现代 LLM 结构系列的数字：Llama-3-8B 每 token 的 KV 从 128 KiB 变 64 KiB，128K 上下文从 16 GiB 变 8 GiB；70B 从 320 KiB 变 160 KiB；DeepSeek-V3 的 MLA 从 68.6 KiB 变 34.3 KiB。它的分量要和权重一起看：上下文 8K、batch 64 时，Llama-3-8B 每步 decode 要读 $$128\ \text{KiB} \times 8192 \times 64 = 64$$ GiB 的 KV，是 BF16 权重 16 GB 的四倍——这个区间里 **KV 量化对 decode 时间的影响大于权重量化**：权重 INT4 省 12 GB，KV FP8 省 32 GiB。**这是多数部署该最先开的选项**，前提是 kernel / 后端支持、scale 校准过。

### 2. KIVI：非对称的量化粒度

到 4 bit 与 2 bit，粒度要匹配第二章的结构：

- **key：per-channel**。离群在固定通道，所以每个通道一个 scale——沿 token 维度分组（每 $$G$$ 个 token 一组，对每个通道在这 $$G$$ 个 token 上取范围）。这样离群通道有自己的大 scale，不影响其他通道。
- **value：per-token**。value 没有通道离群，每个 token 一个 scale（沿通道维度取范围）——这也是最自然的粒度，因为 value 是按 token 写入、按 token 被读的。

KIVI 论文（Liu 等 2024）的消融：Llama-2-13B 的 2 bit KV，key per-token + value per-token 崩掉（困惑度几十），key per-channel + value per-token 困惑度只升 0.1 左右——粒度的选择是决定性的。

per-channel 的 key 量化有一个实现上的问题：per-channel 的 scale 要在**一组 token 都到齐后**才能算（沿 token 维度取范围），而 decode 是一个 token 一个 token 地来。KIVI 的做法是把新来的 key 先放在全精度"残差"缓冲里，攒满 $$R$$ 个（$$R = 32$$ 或 128，是 $$G$$ 的整数倍）再整块量化、清空缓冲；value 也留最近 $$R$$ 个全精度，每来一个新 token 就把最老的一个按 token 量化。attention 时对量化部分与残差部分分别计算再合并。这个残差窗口还有一个副作用：最近的 token 保持全精度（value 始终是最近 $$R$$ 个，key 是最近 1 到 $$R$$ 个，缓冲刚清空时只有新 token 自己），正是 attention 最集中的位置——精度损失最小。

{% include anim.html name="kv-cache-compression-quantization-eviction-and-sparse-attention-kivi-steps" title="KIVI 两条全精度缓冲的逐步演示（缩小为 R = 4、G = 4、2 bit、head_dim = 4，prompt 6 个 token、decode 到 t8）：K 攒满 R 个整块按通道量化并清空，V 每步把最老的一个按 token 量化" %}

### 3. 2 bit 的极限

INT2 只有 4 个级别，即使 per-channel，key 的量化误差也很大。KIVI 的 2 bit 靠残差窗口与 group（$$G = 32$$）勉强工作；KVQuant 加了两个技术——**pre-RoPE 量化**（在 RoPE 之前量化 key，因为 RoPE 的旋转让离群通道的值在 token 间变化、per-channel 的范围变大；量化 pre-RoPE 的 key 再在读取时施加 RoPE，需要 kernel 配合）与**非均匀格点**（按 key 分布的分位数放格点，类似 NF4）——把 3 bit 做到接近无损、2 bit 困惑度 +0.1–0.3。再往下没有实用的方法。

实践的位置：**4 bit KV 是舒适区**（FP8 的 2 倍再乘 2 倍 = 4 倍载荷压缩，计入元数据实际 3.2 倍），2 bit 是研究前沿。

### 4. 与 PagedAttention 的配合

量化 KV 在系统侧要与分页存储配合：每个 block（vLLM 默认 64 个 token）存量化值加 scale（per-token 的 value scale 每 token 一个；per-channel 的 key scale 每 group 一个——group 大小要与 block 对齐）。attention kernel 在读 block 时 dequant。FlashInfer 与 vLLM 的 FP8 KV 路径已经成熟；INT4 KV 的 kernel 支持在 2025 年逐步进入主流引擎。

## 四、驱逐与合并

### 1. attention sink 的成因

《现代 LLM 结构》的[《长上下文的成本与结构手段》](/long-context-cost-and-structural-remedies.html)介绍了现象：LLM 对序列的**第一个 token** 分配了不成比例的注意力（常常 30–50%），无论它的内容是什么。StreamingLLM（Xiao 等 2023）发现只要保留这几个 sink token 的 KV 加一个最近窗口，模型就能在无限长的流上生成而不崩；丢掉 sink 则立即崩掉。

成因（Xiao 等的解释，后续 Sun 等 2024 的 massive activations 分析补充）：softmax 强制 attention 权重之和为 1，但很多 head 在很多位置**不需要关注任何东西**（当前 token 的信息足够，或这个 head 负责的模式没出现）。模型需要一个"垃圾桶"位置吸收多余的注意力——第一个 token 是最方便的选择，因为它对所有位置都可见（因果掩码下唯一对全序列可见的位置）。模型学会在第一个 token 的隐状态上产生 massive activation（[《量化感知训练、低比特与量化模型的评测》](/quantization-aware-training-low-bit-and-evaluating-quantized-models.html)讲的数千量级的值），让它的 key 与所有 query 的点积都大——成为 sink。sink 的 value 通常接近零向量，所以关注它等于"不加东西"。

由这个成因可以解释：

- 驱逐 sink 会崩，是因为 softmax 的多余质量没地方去，被分到不该关注的位置。
- sink 不一定只在第一个 token：分隔符、换行也常成为次级 sink。
- 训练侧的推论：在 softmax 里加一个可学习的"零位置"（off-by-one softmax，或 gpt-oss 使用的每 head 一个可学习的 sink 标量），模型就不需要用真实 token 当垃圾桶，量化与驱逐都更容易。

### 2. StreamingLLM：只留 sink 与窗口

保留前 4 个 token 加最近 $$W$$ 个 token（$$W = 2K$$–$$4K$$）。KV 是常数大小，可以无限生成。但**窗口外的信息全部丢失**——它是流式场景（长对话的实时生成、只依赖近期上下文）的解法，不是长上下文理解的解法。任何需要回看 $$W$$ 之前内容的任务都失败。

### 3. H2O：累计注意力的 top-k

H2O（Zhang 等 2023）的观察：attention 权重在 token 上高度集中——少数"heavy hitter"token 获得了绝大部分注意力，且这些 token 在生成过程中相对稳定。策略：为每个 token 维护它**累计**获得的注意力（所有后续 query 对它的 attention 权重之和），KV 预算满时驱逐累计最低的；同时保留最近窗口（最近的 token 累计少但可能马上重要）。预算 20% 时在摘要、QA 上接近无损。

它的问题：（1）累计注意力偏向**早出现**的 token（累计时间长），对新出现但重要的 token 不公平；（2）需要 attention 权重——FlashAttention 不输出它们（那正是 FlashAttention 省内存的方式），要么用另一个 kernel、要么近似；（3）**贪心不可逆**——驱逐的 KV 找不回来，如果后面的问题需要它，就失败了。

{% include anim.html name="kv-cache-compression-quantization-eviction-and-sparse-attention-h2o-steps" title="H2O 累计分数与驱逐的逐步演示（缩小为单个 head、hh_size = 2、recent_size = 2）：prefill 一次驱逐掉 needle，decode 每步累加、驱逐，问题来时 needle 已不在" %}

### 4. SnapKV：用 prompt 尾部选

SnapKV（Li 等 2024）针对**长 prompt、短生成**的场景（文档 QA、摘要）：prompt 的最后一段（"观察窗"，最后 16–64 个 token，通常是问题本身）对 prompt 的 attention 模式已经揭示了哪些位置重要——对每个 head，用观察窗的 query 对全部 prompt 的 attention 得分投票，保留 top-k（加一个池化让选中的位置有一定连续性），在 prefill 结束时一次性压缩。生成时不再驱逐。

{% include anim.html name="kv-cache-compression-quantization-eviction-and-sparse-attention-snapkv-steps" title="SnapKV 一次性压缩的逐步演示（缩小为下文 needle 例子的 10 个 token、预算 6、观察窗 3 个、池化核 5）：观察窗 attention 按列求和、平均池化、topk、gather 再接上窗口" %}

它比 H2O 好在：选择发生在 prefill 后，用的是**已知的问题**——对"问题在文档后面"的形态是精确的针对。预算 25% 时 LongBench 几乎无损，needle 在 128K 上仍能通过（论文报告）。它不能处理的：多轮对话（第二个问题不在第一次的观察窗里）、生成很长的任务（生成过程中的新需求没被考虑）。

### 5. PyramidKV：按层分配

PyramidKV（Cai 等 2024）的观察：不同层的 attention 模式不同——浅层的 attention 分散（几乎均匀地看全部上下文），深层的集中（聚焦在少数 token 上）。所以浅层需要更多 KV、深层需要更少。给每层不同的预算（金字塔形：浅层多深层少），总预算相同时比均匀分配好。这是一个正交的改进，可以叠在 SnapKV 或 H2O 上。

### 6. 驱逐在 needle 上失败的原因

**例子**：10 个 token、缓存预算为 6。H2O 在最近 3 个之外按累计注意力选 3 个；StreamingLLM 留 sink 和最近 5 个（缩小示意：只留 1 个 sink，正文是 4 个）；SnapKV 把问题窗口的 attention 做核 5 的平均池化后选较早的 3 个，再留最近 3 个。表里的分数是为说明选留过程而设的，不是论文或 benchmark 结果；H2O 一列是 10 个 query 各自一行 attention（每行和为 1）按列相加，合计 10。

| Token | 内容 | H2O 累计 attention | 问题窗口 attention |
|---:|---|---:|---:|
| 1 | sink | 3.5 | 0.01 |
| 2 | 背景 | 2.7 | 0.02 |
| 3 | 普通 token | 0.4 | 0.03 |
| 4 | needle | 0.1 | 0.60 |
| 5 | 实体 | 2.0 | 0.04 |
| 6 | 普通 token | 0.1 | 0.05 |
| 7 | 段落标题 | 0.6 | 0.06 |
| 8 | 文档尾部 | 0.3 | 0.07 |
| 9 | 问题前缀 | 0.2 | 0.08 |
| 10 | 问题 | 0.1 | 0.04 |

Table: 10 个 token 的驱逐示例：累计 attention 与问题窗口 attention 分数

![10 个 token 的驱逐示例：H2O 按累计分数选留，SnapKV 按问题 attention 选留；只有 SnapKV 保留低历史分数的 needle](/img/in-post/kv-cache-compression-eviction-scores.svg)

H2O 留下 $$\{1,2,5,8,9,10\}$$，StreamingLLM 留下 sink 1 和最近的 6–10，SnapKV 池化后较早 token 里分数最高的是 5、6、4（0.156、0.150、0.148，needle 的 0.60 摊给了邻居），留下这 3 个，再加最近的 8–10。needle 是 token 4，只有 SnapKV 把它留住。

![三种 KV 驱逐策略在 24 个 token 上各保留哪些：StreamingLLM 留 sink 与窗口，H2O 留累计注意力高的与窗口，SnapKV 按问题选；只有 SnapKV 留下了针](/img/in-post/kv-cache-compression-eviction-policies.svg)

"大海捞针"（在长文档某处埋一句话，文档后面问它）是驱逐方法的试金石。失败的机制：needle 在被读到时是"不重要"的——它与周围文本无关、没有 query 关注它——所以按注意力打分它被驱逐了；等到问题来了，它已经不在了。SnapKV 用问题选 KV 能过（问题在观察窗里），H2O 过不了（问题来之前 needle 的累计注意力低）。多跳任务更难：第一跳的答案决定第二跳要找什么，任何在问题之前做的选择都不知道第二跳。

**一般原则**：基于注意力的驱逐假设"过去不重要的将来也不重要"，这个假设在信息密度高、问题未知的任务上不成立。它安全的条件是：问题已知（SnapKV）、或任务只依赖近期（StreamingLLM）、或输入冗余大（摘要——丢掉重复的段落无所谓）。

### 7. token 合并：把相似的 KV 平均，而不是丢掉

与驱逐（丢掉）不同，合并把相似的 KV **平均**成一个（加权，按注意力或按相似度），保留部分信息。对 value 合并是直接的（平均）；对 key 合并会改变点积结构（两个 key 的平均与 query 的点积不等于两个点积的 softmax 加权），有近似误差。压缩 2–3 倍时比驱逐同等比例更稳，但实现复杂（要找相似对——聚类），收益上限低。实践中不如量化 + 驱逐的组合常见。它和驱逐一样在推理时按某种「重要 / 相似」的判断减少 token 数，丢的是细粒度差别而不是整个 token，所以上面的失败原则对它同样适用，只是程度轻一些。

## 五、prompt 压缩：不碰 KV，减少输入 token

第三、四章都在 prefill 之后对已经算好的 KV 动手。prompt 压缩在 prefill 之前删字：用一个小模型给输入的每个 token 打分，删掉低分的，再把剩下的交给大模型。输入少了多少，prefill 的计算、KV 的字节、按 token 计费的 API 费用就同比例少多少，所以它与第三章的 KV 量化相互独立、可以相乘。它的风险与第四章的驱逐同源：删掉的是 token 本身，删错了找不回来。下面按微软的三项工作走：LLMLingua 定下「小模型打分 + 预算分配」的框架，LongLLMLingua 让打分看问题，LLMLingua-2 把删字学成一个分类器。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：prompt 压缩的流水线：预算分配 → 整段取舍 → 逐 token 打分删字 → 交给大模型 prefill
flowchart TB
    IN["<b>原始 prompt</b><br/>• 指令、few-shot 示例或检索到的文档、问题"]
    BC["<b>预算控制器</b><br/>• 指令保留 85%、问题保留 90%<br/>• 剩下的预算分给示例 / 文档"]
    CG["<b>粗粒度：整段取舍</b><br/>• LLMLingua：示例按困惑度排序取舍<br/>• LongLLMLingua：文档按与问题的相关度排序取舍"]
    FG["<b>细粒度：逐 token 打分删字</b><br/>• LLMLingua：小模型的自信息，100 token 一段迭代<br/>• LongLLMLingua：对比困惑度，相关文档多留<br/>• LLMLingua-2：双向编码器给出保留概率"]
    OUT["<b>压缩后的 prompt</b><br/>• 交给大模型 prefill，KV 按压缩后的长度分配"]
    IN --> BC
    BC -->|"示例 / 文档的预算"| CG
    CG -->|"留下的段落各分到一个保留比例"| FG
    FG --> OUT
```

记号：保留比例 $$\tau$$ = 压缩后 token 数 / 原 token 数，压缩比 = $$1 / \tau$$。LLMLingua-2 不分段、不分预算，只走最后一步。

### 1. LLMLingua：小模型的困惑度打分与预算控制器

LLMLingua（[Jiang 等 2023](https://arxiv.org/abs/2310.05736)）的判据是**信息量**：用一个小语言模型算每个 token 的自信息 $$-\log p(x_i \mid x_{<i})$$。小模型能猜到的 token（功能词、套话、重复的格式）信息量低，删掉后大模型多半也能补回来；猜不到的（数字、专名、新出现的概念）留下。围绕这个分数有三个部件：

1. **预算控制器**。prompt 分成指令、示例（few-shot demonstrations）、问题三部分，总保留比例为 $$\tau$$。指令与问题先按固定比例保留（论文取 $$\tau_{ins} = 0.85$$、$$\tau_{que} = 0.9$$），剩下的预算给示例：$$\tau_{dems} = (\tau L - \tau_{ins} L_{ins} - \tau_{que} L_{que}) / L_{dems}$$，$$L$$ 是各部分的 token 数。示例先整段取舍：按困惑度从高到低依次加入，直到超过 $$k \cdot \tau_{dems} L_{dems}$$（$$k = 2$$），即留下约两倍预算的示例给下一步细删。
2. **迭代的 token 级压缩**。把留下的文本切成 100 token 一段，逐段算条件困惑度，条件是**已经压缩过的前文**，不是原文；每段保留自信息高于阈值 $$\gamma_j$$ 的 token，$$\gamma_j$$ 由这一段分到的预算定。逐段迭代的原因：删掉前面的 token 会改变后面 token 的条件概率，按原文算出的分数放到压缩后的文本上就不准了。
3. **分布对齐**。打分的小模型与目标大模型的分布不同，论文用指令微调过的小模型打分：主实验用 Alpaca-7B；换成在 Alpaca 数据上微调过的 GPT2-small，GSM8K 5 倍压缩下 EM 从 79.08 降到 77.02。

论文的目标模型是 GPT-3.5-Turbo-0301。GSM8K 上原 prompt（带推理过程的 few-shot 示例，2,366 token）EM 78.85；压到 5 倍是 79.08，14 倍 77.41，20 倍（117 token）77.33。BBH 上原 prompt 70.07，3 倍 70.11，5 倍 61.60，7 倍 56.85。端到端延迟（V100-32G，GSM8K）从 8.6 s 降到 2 倍压缩 4.9 s、5 倍 2.3 s、10 倍 1.3 s，其中压缩本身花 0.8 / 0.3 / 0.2 s。

### 2. LongLLMLingua：按问题打分，给相关文档更多预算

LLMLingua 的分数不知道问题是什么。多文档 QA 里，一篇与问题无关、但事实密集的文档自信息很高，会被留下；与问题相关的文档反而可能被删字删坏。LongLLMLingua（[Jiang 等 2023](https://arxiv.org/abs/2310.06839)）把问题放进打分的每一步：

1. **文档级粗筛**：对每篇文档，计算以它为条件时「问题 + 一句限定语（We can get the answer to this question in the given documents.）」的平均对数似然，似然越高越相关；只留排名靠前的 $$K'$$ 篇。
2. **token 级对比困惑度**：$$s_i = \mathrm{ppl}(x_i \mid x_{<i}) - \mathrm{ppl}(x_i \mid x^{que}, x_{<i})$$，加上问题之后变得更好预测的 token 与问题相关，保留；论文指出它等价于条件点互信息。迭代分段同 LLMLingua，段长 200 token。
3. **按排名动态分配保留比例**：第 $$k$$ 篇文档按排名 $$I(r_k)$$（从 0 起）得到 $$\tau_k = \min(\max((1 - 2I(r_k)/K') \cdot \delta\tau + \tau_{doc}, 0), 1)$$，$$\delta\tau = 0.3$$：排名越靠前保留越多。
4. **文档重排**：留下的文档按重要性挪到前面，对付长上下文里「中间的内容最容易被忽略」（lost in the middle）的位置偏差。
5. **子序列恢复**：删字可能改变实体的拼写，生成后把回答里的片段映射回原 prompt 里对应的原文。

下图用四篇文档的示意数字走一遍前三步：

![LongLLMLingua 的两级预算：上表是指令、四篇文档与问题的原 token 数、相关度排名、保留比例与保留 token 数，D2 在粗筛中整篇删掉，合计 860 到 292；下表是文档 D3 前 10 个 token 的对比困惑度，保留最高的 6 个（示意）](/img/in-post/kv-cache-compression-prompt-budget.svg)

**说明**：

- 上表是预算的数据结构：每一段一行，记原长、排名、$$\tau$$ 与保留数。D2 在粗筛里整篇删掉；留下的三篇按排名 0、1、2 得到 0.6、0.4、0.2，相关度最高的 D3 留 120 token，最低的 D4 只留 40。
- 下表是 D3 段内的 token 数组：每个位置一个分数，按 $$\tau = 0.6$$ 保留分数最高的 6 个。删掉的是「据报道」「于」和标点，年份、实体、谓词都在。
- 同一个 prompt 换一个问题，两张表都要重算：排名变、分数变，压缩结果也变。

论文的目标模型是 GPT-3.5-Turbo-0613，压缩用的小模型是 LLaMA-2-7B-Chat。NaturalQuestions 20 篇文档的多文档 QA 上，答案所在文档的位置不同，原 prompt 的准确率差很多；压 4 倍之后，位置的影响基本消失：

| 答案所在文档的位置 | 第 1 篇 | 第 5 篇 | 第 10 篇 | 第 15 篇 | 第 20 篇 |
|---|---:|---:|---:|---:|---:|
| 原 prompt | 75.7 | 57.3 | 54.1 | 55.4 | 63.1 |
| LongLLMLingua，4 倍压缩 | 75.0 | 71.8 | 71.2 | 71.2 | 74.7 |

Table: NaturalQuestions 20 篇文档多文档 QA 的准确率（GPT-3.5-Turbo-0613；数字取自 LongLLMLingua 论文）

LongBench 上限 2,000 token（约 6 倍压缩）时平均分 48.3，原 prompt 44.0。端到端延迟在 NaturalQuestions 上 2 倍压缩快 1.4 倍、4 倍快 2.0 倍。代价是计算量约为 LLMLingua 的两倍，且每个问题都要重新压缩一次。

### 3. LLMLingua-2：把删字学成 token 分类

前两者的分数来自因果语言模型的困惑度，有两个先天问题：因果模型只看左侧上下文，判断一个词能不能删却要看两侧；困惑度也不是「这个词删掉后答案还对不对」的直接度量。LLMLingua-2（[Pan 等 2024](https://arxiv.org/abs/2403.12968)）换成监督学习：

1. **蒸馏标注**：让 GPT-4 按「只能删词、不能改词、不能重排」等规则压缩 MeetingBank 会议记录，每次最多 512 token 一块（整篇一次压会压过头）；把压缩结果对齐回原文，得到每个词「保留 / 删除」的标签。共 5,169 条，平均 3,635 token 压到 1,415（约 2.57 倍）。
2. **token 分类器**：XLM-RoBERTa-large（355M 参数，双向编码器）加一层线性分类，输出每个 token 的保留概率 $$p_{preserve}$$；小版本用 mBERT（110M）。
3. **压缩**：目标压缩比 $$1/\tau$$ 时，按 $$p_{preserve}$$ 取前 $$\tau N$$ 个词，按原顺序拼回。不看问题，同一段文本压一次就能给所有问题复用。

MeetingBank QA 上原 prompt EM 87.75，LLMLingua-2 压 3.1 倍为 86.92，LLMLingua 压 2.5 倍只有 67.52。分布外的长文本上，不看问题的代价出现了：LongBench 限 2,000 token（约 5 倍）时平均 39.1，原 prompt 44.0，看问题的 LongLLMLingua 48.0；ZeroSCROLLS 上 33.4 对原 prompt 的 34.7。它的优势在压缩本身便宜：V100 上压缩一次 0.4–0.5 s（LLMLingua 1.5–2.9 s），峰值显存 2.1 GB（LLMLingua 16.6 GB）；MeetingBank 上端到端延迟从 14.9 s 降到 2 倍压缩 9.4 s、3 倍 7.5 s、5 倍 5.2 s。

### 4. 三种打分与预算分配的对照

| | LLMLingua | LongLLMLingua | LLMLingua-2 |
|---|---|---|---|
| 打分模型 | 因果语言模型（Alpaca-7B） | 因果语言模型（LLaMA-2-7B-Chat） | 双向编码器（XLM-RoBERTa-large，355M） |
| token 分数 | 自信息 $$-\log p(x_i \mid x_{<i})$$ | 对比困惑度：看问题前后之差 | 分类器的保留概率 |
| 整段取舍 | 示例按困惑度排序 | 文档按与问题的相关度排序 | 无 |
| 预算分配 | 指令 0.85、问题 0.9，余下给示例<br/>示例留约两倍预算再细删 | 在 LLMLingua 之上按文档排名线性调整，$$\delta\tau = 0.3$$ | 全局取前 $$\tau N$$ 个词 |
| 看不看问题 | 不看 | 看：换问题就要重压 | 不看：压一次可复用 |

Table: LLMLingua 系列的打分与预算分配

### 5. 压缩比与任务退化：公开数字

| 方法 | 任务（指标） | 压缩比 | 原 prompt | 压缩后 |
|---|---|---:|---:|---:|
| LLMLingua | GSM8K（EM） | 5× / 20× | 78.85 | 79.08 / 77.33 |
| LLMLingua | BBH（EM） | 3× / 7× | 70.07 | 70.11 / 56.85 |
| LongLLMLingua | NaturalQuestions 20 篇，答案在第 10 篇（准确率） | 4× | 54.1 | 71.2 |
| LongLLMLingua | LongBench 平均 | 约 6× | 44.0 | 48.3 |
| LLMLingua-2 | MeetingBank QA（EM） | 3.1× | 87.75 | 86.92 |
| LLMLingua-2 | LongBench 平均 | 约 5× | 44.0 | 39.1 |
| LLMLingua-2 | ZeroSCROLLS 平均 | 约 5× | 34.7 | 33.4 |

Table: prompt 压缩的压缩比与任务退化（目标模型均为 GPT-3.5-Turbo；数字取自三篇论文各自的主结果表）

**说明**：

- **退化的形状取决于删掉的是不是冗余**：GSM8K 的推理示例彼此重复，20 倍只掉 1.5 个点；BBH 的示例是逐步的解题过程，7 倍掉 13 个点。
- **看问题的压缩在多文档 QA 上比原 prompt 还好**：删掉无关文档、把相关的挪到前面，缓解了位置偏差——答案在第 10 篇时从 54.1 到 71.2。
- **不看问题时退化回来**：LLMLingua-2 在 LongBench 上 5 倍掉 4.9 个点，看问题的 LongLLMLingua 6 倍反而高 4.3。这与第四章 H2O 和 SnapKV 的差别是同一件事：不知道问题时，打分只能按通用信息量猜。
- 这些数字是作者在 2023–2024 年用 GPT-3.5-Turbo 测的；换目标模型、换任务要自己重测。

### 6. 适用与不适用的负载

**适用**：

- **问题已知的多文档 RAG**：检索回来的文档多数与问题无关，LongLLMLingua 按问题整篇删、再按排名分预算。
- **few-shot 示例多**：示例之间重复大，GSM8K 压 20 倍只掉 1.5 个点。
- **会议记录、客服对话、日志这类口语或模板文本**：LLMLingua-2 的训练数据就是会议记录，压一次可以给多个问题复用。
- **按 token 计费的 API**：压缩直接省钱，LongLLMLingua 报告 LongBench 上每千条样本的 API 费用降 90.5%。

**不适用**：

- **每个 token 都有约束的输入**：代码、法律条文、公式、数字表格。三篇论文都没有在这类输入上评测；按机制推断，一个自信息很低的 `not`、括号或单位被删，意思就变了。
- **示例是推理步骤**：BBH 压 7 倍掉 13 个点。
- **依赖前缀缓存的负载**：多轮对话、Agent、共享长 system prompt 的服务靠复用相同前缀的 KV 省 prefill。压缩改写了前缀；看问题的 LongLLMLingua 每个问题都重压一次，前缀缓存全部失效。这类负载上缓存命中省掉的 prefill 往往比压缩多。
- **问题未知**（Agent 的长历史、多跳）：只能用不看问题的压缩，失败方式与第四章的驱逐相同。
- **输出要逐字引用原文**：删字后实体可能变形；LongLLMLingua 的子序列恢复只修回答里能对上原文的片段。

### 7. 与 KV 量化叠加的账

prompt 压缩减少 token 数，KV 量化减少每个 token 的字节，两者相乘。用第七章的 Llama-3.1-70B 字节账，128K 的 prompt 压 4 倍到 32K：

| 配置 | prompt token | BF16 KV | FP8 KV | INT4 KIVI KV |
|---|---:|---:|---:|---:|
| 不压缩 | 128K | 40 GiB | 20 GiB | 12.5 GiB + 40 MiB |
| prompt 压缩 4× | 32K | 10 GiB | 5 GiB | 3.125 GiB + 40 MiB |

Table: Llama-3.1-70B 上 prompt 压缩与 KV 量化叠加后的 KV 大小（INT4 每 token 80 KiB 载荷 + 20 KiB scale/zero，另加 40 MiB 的残差窗）

prefill 的账同样按 token 数缩：线性层部分约 $$2 \times 70\text{B} \times 131{,}072 \approx 1.8 \times 10^{16}$$ FLOPs，压到 32K 后约 $$4.6 \times 10^{15}$$；attention 的平方项缩 16 倍。压缩本身也要算：LLMLingua-2 的 355M 编码器过一遍 128K 约 $$2 \times 355\text{M} \times 131{,}072 \approx 9.3 \times 10^{13}$$，是 70B prefill 线性部分的 0.5%；LongLLMLingua 用 7B 模型，至少 $$2 \times 7\text{B} \times 131{,}072 \approx 1.8 \times 10^{15}$$，约 10%，且换一个问题就要再算一次。

**说明**：

- **省的倍数相乘**：4 倍 × INT4 的 3.2 倍 ≈ 12.8 倍，40 GiB → 3.1 GiB，与第七章字节账里「INT4 + SnapKV 25%」的 3.1 GiB 相当——两者都是按问题丢 token，一个在输入端，一个在 KV 上。
- **误差不同源**：prompt 压缩丢的是信息，退化看上一节的任务；KV 量化加的是数值噪声（第三章），per-token 的量化误差与上下文长短无关。可以叠加，但退化要在叠加后的配置上测。
- **只压输入，不压输出**：生成出来的 token 照样写 KV。推理模型的长输出上，prompt 压缩省不到这部分，KV 量化仍然要开。
- **不与驱逐叠加**：prompt 压缩和 SnapKV 都是按重要性丢 token，叠在一起等于删两次，失败条件相同，收益却要按两次删除的乘积冒险。

## 六、训练时结构：稀疏 attention 与跨层共享

第三到五章都是在一个训好的模型上事后动手，总要丢掉一些东西。另一条路是在训练时就把 KV 效率做进结构：每步只看一部分 KV（稀疏 attention，第 1–3 节），或者多层共用一份 KV（跨层共享，第 4 节）。推理时执行的就是训练时的计算，没有近似误差（第 5 节）。

### 1. 三种稀疏模式

推理时的 KV 驱逐是**事后**的近似；让模型在训练时就只看一部分 KV，推理时精确地做同样的事。稀疏 attention 的模式（《现代 LLM 结构》的[《长上下文的成本与结构手段》](/long-context-cost-and-structural-remedies.html)列过形态）：

- **固定模式**：滑窗（每个 query 看最近 $$w$$ 个）、全局 token（少数位置全部可见）、扩张（隔 $$k$$ 个看一个）、块对角。Longformer / BigBird 时代的做法；现代模型里滑窗与全局层交错（Gemma 2/3、gpt-oss）是它的活形态。
- **内容路由**：每个 query 按内容选择看哪些 KV 块——需要一个便宜的"选块"机制。这是 NSA 与 MoBA 的路线。
- **压缩 + 选择**：先把 KV 压缩成粗粒度的摘要（每块一个向量），query 对摘要做 attention 决定关注哪些块，再对选中的块做细粒度 attention。

图里用 16 个 token 画出三种可见范围。block top-k 的路由结果是合成示意；正文里的 NSA 使用 32-token 压缩块、top-16 选择块和 512-token 滑窗，MoBA 使用 512-token 块并选 top-3。

![同一段因果序列的 dense、sliding-window 与 block top-k attention mask；block 路由是合成示意](/img/in-post/kv-cache-compression-sparse-attention-patterns.svg)

### 2. NSA：三分支与可微的选择

Native Sparse Attention（Yuan 等 2025，DeepSeek）在每个 query 位置上并行三条分支，输出加权求和（权重由一个门控 MLP 给出）：

1. **压缩分支**：把 KV 按块（32 个 token）压缩——每块经过一个小 MLP（带块内位置编码）变成一个 K 与一个 V——query 对所有压缩块做 attention。这给了粗粒度的全局视野，成本是 $$1/32$$。
2. **选择分支**：用压缩分支的 attention 得分（query 对每个压缩块的权重）作为块重要性，选 top-$$n$$ 个块（$$n = 16$$），对这些块内的**原始** KV 做细粒度 attention。得分在 GQA 组内的 head 之间共享（让同组 head 选同样的块，kernel 才能高效）。
3. **滑窗分支**：最近 512 个 token 的原始 KV，保证局部信息不丢。

**可微性**：top-$$n$$ 的选择本身不可微，但选择依赖的得分来自压缩分支（可微），且被选中的块内 attention 是可微的——梯度通过压缩分支流到"哪些块重要"的表示上。三个分支的门控让模型学会在不同情境下依赖不同分支。NSA 报告 27B 模型（MoE）在 64K 序列上训练，与全 attention 的困惑度与下游任务相当或略好，64K 下 decode 的 KV 读取减少约 11 倍、前向与反向的 attention 速度提升 6–9 倍。

### 3. MoBA：块路由

Mixture of Block Attention（Lu 等 2025，Moonshot）把 MoE 的路由思路用在 KV 块上：KV 按块（512 个 token）分组，每块的 key 取均值作为块的代表；query 与所有块代表做点积，选 top-$$k$$ 个块（$$k = 3$$），对选中块的全部 KV 做标准 attention（加上当前块必选，且保持因果）。没有压缩分支与门控，更简单；块的选择用的是 key 均值的点积，不需要额外参数。它的一个设计点是**可以与全 attention 切换**——训练时前期用全 attention、后期或部分层切到 MoBA，或者反过来，让同一个模型在两种模式间迁移。Kimi 的长上下文模型用了它。

### 4. 跨层共享：CLA 与 YOCO

如果多层共用一份 KV，KV 总量除以共享的层数。Cross-Layer Attention（Brandon 等 2024）让相邻两层共享 K、V（第二层不算自己的 K、V，直接用第一层的），KV 减半，困惑度损失很小（在 GQA 之上再叠加）。YOCO（Sun 等 2024）更激进：模型分成两半，前一半用高效 attention（滑窗或线性）产生一份全局 KV，后一半的所有层**只用这一份** KV 做 cross-attention——KV 从 $$L$$ 层变成 1 层，prefill 也可以提前退出（后一半不需要为 prompt 算 KV）。

以 4 层为例，三种做法各层的 K、V 从哪来：

| 层 | 标准（每层自己的 KV） | CLA（每 2 层共享） | YOCO（后一半共用一份） |
|---|---|---|---|
| 1 | 算并缓存自己的 K、V | 算并缓存 K、V | 高效 attention，只缓存窗口内的 KV |
| 2 | 算并缓存自己的 K、V | 不算，用第 1 层的 | 高效 attention，产出一份全局 KV 并缓存 |
| 3 | 算并缓存自己的 K、V | 算并缓存 K、V | cross-attention 读第 2 层产出的那份 |
| 4 | 算并缓存自己的 K、V | 不算，用第 3 层的 | cross-attention 读同一份 |
| 全长 KV 的份数 | 4 | 2 | 1 |

Table: 4 层模型在三种做法下各层的 K、V 来源

和 NSA / MoBA 一样，跨层共享是**训练时的结构决定**：第 2 层的 query 是在「只能看到第 1 层的 K、V」的前提下训出来的，训好的普通模型不能事后把两层的 KV 合并成一份。2025 年的新模型越来越多地把 KV 效率设计进结构（MLA、滑窗与全局交错、跨层共享），让推理时的压缩需求变小。

### 5. 为什么训练时的结构是精确的

NSA / MoBA 训练时就按这个模式计算 attention，模型学到的一切都建立在"只看这些块"的前提上；推理时执行同样的计算，得到的就是模型的输出，没有近似。CLA / YOCO 同理：共用的那份 KV 就是训练时各层读的那份。与驱逐的区别是本质的：驱逐是在一个假设"看到全部"的模型上强行遮掉一部分；稀疏 attention 是一个从来就只看一部分的模型。

代价（两类结构都一样）：（1）需要重新训练（或至少继续预训练几百 B token）；（2）需要专门的 kernel（块选择 + gather + attention，NSA 论文自己写了 Triton kernel）；（3）它是训练时的结构决定，属于《现代 LLM 结构》讨论的"结构选择"，对已经训好的模型无用——所以在本篇的位置是"如果驱逐不安全而你有训练能力，这是正确的方向"。

## 七、成本

### 1. 字节账

算一下 Llama-3.1-70B 的 KV 字节。它有 80 层、64 个 attention head、8 个 KV head，hidden size 是 8192，所以每个 head 的维度是 128；这些数和 [Hugging Face 的 `config.json`](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct/blob/main/config.json) 一致，[Meta 的 torchtune 配置](https://github.com/meta-pytorch/torchtune/blob/main/torchtune/models/llama3_1/_model_builders.py)也列出了同一组结构参数。BF16 下，GQA 每 token 存 320 KiB，32K token 占 10 GiB，128K 占 40 GiB。FP8 把它减半；KIVI INT4 加上 scale/zero 后约 12.5 GiB，再另留 40 MiB 的 BF16 residual window。

图里 MHA 的 64 个 KV head 是反事实对照，不是 Llama-3.1-70B 的配置。

![Llama-3.1-70B GQA 的 KV cache 在 32K 与 128K 下的占用；MHA 是同尺寸、64 个 KV head 的对照计算](/img/in-post/kv-cache-compression-memory-budget.svg)

| 配置 | 每 token | 32K | 128K | 备注 |
|---|---|---:|---:|---|
| Llama-3.1-70B GQA，BF16 | 320 KiB | 10 GiB | 40 GiB | 基线 |
| GQA，FP8 | 160 KiB + scale（per-head 静态，忽略） | 5 GiB | 20 GiB | 每个元素 1 byte |
| GQA，INT4 KIVI（$$G = 32$$，$$R = 128$$） | 80 KiB 载荷 + 20 KiB scale/zero | 3.125 GiB + 40 MiB residual | 12.5 GiB + 40 MiB residual | 元数据占载荷的 25% |
| GQA，INT2 KIVI（$$G = 32$$） | 40 KiB 载荷 + 20 KiB scale/zero | 1.875 GiB + 40 MiB residual | 7.5 GiB + 40 MiB residual | 元数据占载荷的一半 |
| GQA，INT4 + SnapKV 25% | 约 25 KiB + residual | 约 0.78 GiB + 40 MiB | 约 3.1 GiB + 40 MiB | 仅适合问题已知的 QA |
| 同尺寸 MHA，BF16（对照） | 2.5 MiB | 80 GiB | 320 GiB | 假设 64 个 KV head |
| DeepSeek-V3 MLA，BF16 | 每层 1.125 KiB；61 层共 68.6 KiB | 2.14 GiB | 8.58 GiB | 结构级；不同模型 |

Table: KV cache 的每 token 与长上下文字节账

BF16/FP8/INT4 KIVI 的数字按 Llama-3.1-70B 的 GQA 配置计算；MLA 一行使用 DeepSeek-V3 的独立配置，不能据此比较模型质量。MHA 行只把 KV head 数改为 64，用来显示 GQA 的缓存差异。INT4 的 scale/zero 已计入，residual window 另列；分页与 allocator 的额外空间没有计入。

每 token 的基础账只数两份张量：K 和 V。若每层有 $$H_{kv}$$ 个 KV head、每个 head 维度为 $$D$$，每个数占 $$b$$ 字节，就得到 $$2 \times L \times H_{kv} \times D \times b$$。代入 Llama-3.1-70B 的 BF16 配置就是 $$2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$$ 字节，即 320 KiB。MHA 把 8 个 KV head 换成 64 个，每 token 变成 2.5 MiB。

MLA 不直接存每个 attention head 展开的 K 和 V。DeepSeek-V3 配置里，KV latent rank 是 512，RoPE key 维度是 64；每层每 token 缓存 576 个 BF16 数，61 层合计 68.6 KiB，128K 时约 8.58 GiB。[DeepSeek-V3 `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)给出了这几个维度。

![Full K/V 与 MLA latent cache 的每层、每 token 存储结构和容量](/img/in-post/kv-cache-compression-mla-latent-cache.svg)

### 2. 运行时开销

FP8 KV 的 dequant 在 attention kernel 内，开销几个百分点，被 KV 读取减半的收益远远盖过。INT4 KV 的 dequant 更重（unpack + scale + zero），且残差窗口的全精度部分要单独算再合并——KIVI 的实现在长上下文下 decode 快 2–3 倍（KV 读取减少主导），短上下文下持平或略慢。驱逐的开销在打分（需要 attention 权重或近似）与 KV 的物理移动（PagedAttention 下是 block 的释放，便宜）；SnapKV 只在 prefill 结束做一次，几乎免费。

### 3. 与其他方法的叠加

KV 量化与权重量化叠加时，decode 的权重与 KV 两项流量都会减少。上下文变长后，KV 读取逐渐接近权重读取。以 Llama-3-70B 为例，每 token 的 KV 是 320 KiB；与 141 GB 权重打平约需 43 万 token。batch 增大后，每一步要读多个请求的 KV，交叉点会前移。KV 量化也会减少投机解码验证 $$N_{tree}$$ 个 token 时的 KV 读取量。驱逐与投机解码叠加要注意：树的多条路径需要一致的 KV 视图。

## 八、按负载选方法：决策表

### 1. 八种负载形态的决策表

「预期压缩」一列用第七章的字节账，「不要做」一列来自第四章驱逐的失败原则。

| 负载形态 | 推荐 | 预期压缩 | 不要做 |
|---|---|---|---|
| 通用对话，上下文 < 32K | FP8 KV | 2× | 驱逐（收益小、风险不值） |
| 长文档 QA / 摘要（问题附在 prompt 末尾） | INT4 KV（或 FP8）；或 FP8 + SnapKV 25% | 3–8× | H2O（不知道问题） |
| 多文档 RAG（问题已知、每次检索的文档不同），按 token 计费或 prefill 是瓶颈 | LongLLMLingua 压 2–4× + FP8 KV | 4–8× | 再叠驱逐；压缩共享前缀（破坏前缀缓存）；代码与条文 |
| 多轮 Agent、长历史、问题未知 | INT4 KV（保守则 FP8） | 2–3× | 任何驱逐 |
| 流式生成、只依赖近期 | StreamingLLM（sink + 窗口） | 常数 | — |
| 推理模型、长输出 | FP8 KV<br/>INT4 谨慎（生成误差累积）<br/>不驱逐 | 2–4× | 驱逐（推理链的每一步都可能被回看） |
| 超长（> 128K）、精确检索 | FP8 KV；INT4 要测 needle | 2× 稳妥 | 2 bit、驱逐 |
| 有训练能力、长上下文是核心 | 训练时稀疏（NSA / MoBA）或结构（MLA、滑窗交错、CLA） | 5–10× 读取 | — |

Table: KV 压缩的负载决策表

### 2. KV 从 40 GiB 压到 10 GiB：哪种办法在哪安全

Llama-3.1-70B 的 128K 上下文，BF16 KV 是 40 GiB（[第七章](#七成本)的字节账）；压到 10 GiB 是 4 倍。安全性由高到低：

1. **FP8 / INT8 KV**（2 倍，到 20 GiB）几乎在所有任务上安全，是第一步，没有理由不做。
2. **INT4 KV（KIVI 式，key per-channel、value per-token）**：载荷是 BF16 的四分之一，加上 scale / zero 元数据实际约 3.2 倍（12.5 GiB）；它和 FP8 是同一份 KV 的两种精度，二选一，不能叠加。在 32K 以内的多数任务上退化在 1 个点以内；超过 64K 的精确检索任务要测。
3. 如果任务是**问题已知、附在同一个 prompt 末尾**的长文档 QA / 摘要（SnapKV 的场景），驱逐到 25% 通常安全——用 prompt 尾部（问题）的注意力选 KV。
4. 如果任务是**多跳、needle，或问题要在文档读完之后才到来**（还不在当前 prompt 里，比如 Agent 的长对话历史），驱逐不安全——任何基于"当前注意力"的重要性打分都不知道未来的问题要什么。这时只有量化，或者换一个训练时就稀疏的模型。

所以对通用负载：直接 BF16 → INT4（KIVI 式）拿到约 3 倍（元数据后），或保守些只做 FP8 拿 2 倍，不能把两者叠成"再压 2 倍"；不驱逐。对已知形态的 QA 负载：FP8 + SnapKV 驱逐拿到 4 倍以上。

## 九、动手（建议）

一张 24 GB 的卡，Llama-3.1-8B-Instruct（128K 上下文，GQA 8 头，每 token KV 128 KiB）：

- **KV 量化**：vLLM 的 `kv_cache_dtype` ∈ {auto, fp8}；INT4 用 KIVI 的开源实现或 HF `transformers` 的 `cache_implementation="quantized"`（HQQ / quanto 后端，4 bit 与 2 bit）。
- **驱逐**：SnapKV 与 H2O 的开源实现（或 `kvpress` 库，它统一了多种驱逐方法的接口），预算 ∈ {100%, 50%, 25%, 10%}。
- **任务**：RULER 的 needle 单针 / 多针 / 多跳子集，在 8K / 32K / 64K；LongBench 的摘要与 QA 子集；GSM8K（短上下文对照，看量化是否伤推理）。
- **指标**：准确率随 KV 预算的曲线（每种方法一条）；对 BF16 KV 的逐 token KL（量化方法）；decode 吞吐在 64K 上下文下的变化。

该看的：FP8 是否在所有任务上与 BF16 重合；INT4 在 64K needle 上是否开始掉；SnapKV 25% 在单针上是否仍通过、在多跳上是否掉；H2O 在 needle 上何时失败；2 bit 的 KL 与 4 bit 差多少。不引用任何未跑过的数字。

## 十、本文小结

| 项 | 规则 / 公式 | 备注 |
|---|---|---|
| 结构 | key 有固定通道离群（继承 hidden state），value 没有 | key 误差被 softmax 指数放大；value 误差被 attention 平均抑制 |
| 8 bit | FP8 / INT8 KV 几乎无损，字节减半 | 多数部署先开（看后端支持与 scale 校准） |
| KIVI | key per-channel（沿 token 分组 G = 32）+ value per-token；残差窗口 R 保持全精度 | 2 bit 靠粒度选择从崩掉到 +0.1；4 bit 是舒适区 |
| KVQuant | pre-RoPE 量化 + 非均匀格点 | 3 bit 接近无损 |
| sink | softmax 的多余质量需要垃圾桶<br/>第一个 token 全序列可见<br/>massive activation 让它的 key 与所有 query 点积大 | 驱逐 sink 即崩；可学习 sink 标量是训练侧解法 |
| StreamingLLM | sink + 最近窗口，常数 KV | 只依赖近期的流式场景 |
| H2O | 累计注意力 top-k + 窗口 | 偏向早 token<br/>需 attention 权重<br/>needle 失败 |
| SnapKV | prefill 后用观察窗（问题）选 top-k | 问题已知的 QA 25% 近无损；多轮 / 长生成不适用 |
| 失败原则 | "过去不重要 = 将来不重要"在问题未知、信息密度高时不成立 | 多跳、needle、Agent 历史不要驱逐 |
| prompt 压缩 | LLMLingua：小模型自信息 + 预算控制器（指令 0.85、问题 0.9）<br/>LongLLMLingua：对比困惑度 + 按文档排名分预算（$$\delta\tau = 0.3$$）<br/>LLMLingua-2：双向编码器分类，取前 $$\tau N$$ 个词 | GSM8K 20× 掉 1.5、BBH 7× 掉 13<br/>NQ 答案在第 10 篇 4× 从 54.1 到 71.2<br/>与 KV 量化相乘；破坏前缀缓存 |
| 训练时稀疏 | NSA 三分支（压缩 / 选择 / 滑窗，门控）；MoBA 块路由（key 均值点积 top-k） | 精确（模型就这样训的）<br/>需重训与 kernel<br/>64K 下 KV 读取 ÷ 11 |
| 跨层共享 | CLA 每 2 层共用一份 KV；YOCO 后一半所有层共用一份 | 训练时决定；KV 份数 ÷ 2 或 ÷ L |
| 账 | 70B 128K：40 GiB → FP8 20 → INT4 12.5（元数据 25%）→ +SnapKV 3.1 | INT4 KV 实际 3.2×；MLA 结构级 8.58 GiB |

Table: KV 压缩的规则与公式小结

## 十一、自测

1. key 与 value 的数值结构差在哪？这决定了各自该怎么量化？

   <details markdown="1"><summary>答案</summary>

   key 有固定通道的离群值（继承 hidden state 的通道级离群），value 没有；key 的误差被 softmax 指数放大、value 的误差被 attention 权重平均抑制。所以 key 沿通道分组（per-channel）、value 沿 token 分组（per-token）——KIVI 的做法。

   </details>

2. 为什么驱逐第一个 token（sink）会让模型崩掉？

   <details markdown="1"><summary>答案</summary>

   softmax 必须把多余的注意力质量放到某个地方，第一个 token 全序列可见、且 massive activation 让它的 key 与所有 query 点积都大，成了“垃圾桶”；驱逐它后多余质量被迫分给内容 token，attention 分布全乱。StreamingLLM 永远保留 sink。

   </details>

3. H2O 与 SnapKV 各按什么选留哪些 KV？各在什么任务上失败？

   <details markdown="1"><summary>答案</summary>

   H2O 按累计注意力 top-k + 最近窗口，偏向早期 token（累计时间长），needle 类任务失败；SnapKV 在 prefill 后用观察窗（问题）的 attention 选 top-k，问题已知的 QA 上留 25% 近无损，但多轮或长生成里问题会变、选错。

   </details>

4. 128K 上下文、70B 模型的 KV 40 GiB：FP8 KV、KIVI 2 bit、SnapKV 留 25% 各压到多少？哪个最安全？

   <details markdown="1"><summary>答案</summary>

   FP8 20 GiB（多数任务几乎无损，但要看 kernel / 后端是否支持、scale 怎么校准，不是"任何部署都该开"）；2 bit 约 7.5 GiB（40 KiB 载荷 + G = 32 下同样 20 KiB 的 scale/zero，元数据占一半，再加残差窗；靠分组粒度才从崩掉到 +0.1）；25% 驱逐 10 GiB（只在问题已知的 QA 上安全）。安全性：8 bit > 4 bit > 驱逐。

   </details>

5. 训练时稀疏 attention（NSA、MoBA）与推理时驱逐（H2O）在原理上差在哪？

   <details markdown="1"><summary>答案</summary>

   训练时稀疏让模型学会“该看哪些块”并在训练中适应，稀疏模式是模型的一部分；推理时驱逐是在一个全 attention 模型上事后删 KV，模型没学过缺失，靠启发式猜哪些不重要——前者可以稠密训练同质量，后者总有失效场景。

   </details>

6. Llama-3.1-70B 上一个 128K 的多文档 QA prompt，先用 LongLLMLingua 压 4 倍，再开 INT4 KIVI（$$G = 32$$、$$R = 128$$），KV 是多少？这个组合在什么负载上不该用？

   <details markdown="1"><summary>答案</summary>

   压到 32K token，INT4 每 token 80 KiB 载荷 + 20 KiB scale/zero，$$32	ext{K} 	imes 100\ 	ext{KiB} = 3.125$$ GiB，再加 40 MiB 残差窗；相对 BF16 的 40 GiB 约 12.8 倍。不该用在：依赖前缀缓存的多轮对话 / Agent（看问题的压缩每个问题重压，前缀缓存失效）、问题未知的任务、代码与条文这类每个 token 都有约束的输入；也不要再叠驱逐（第五章）。

   </details>

[^q0]: 第一步永远是 FP8 KV（2 倍，全任务安全，[第三章](#三kv-量化)）；第二步看任务形态。**问题未知、需要回看**的任务（多轮 Agent、多跳、推理模型的长链、超长精确检索）只能靠量化再往下——INT4 KV（KIVI 式的 key per-channel / value per-token）在 32K 以内的多数任务上退化在 1 个点内，64K 以上的精确检索要测；不要驱逐，因为任何基于当前注意力的重要性打分都不知道未来的问题要什么，needle 在被读到时就是「不重要」的（[第四章](#四驱逐与合并)）。**问题已知、文档在前**的 QA / 摘要可以用 SnapKV 在 prefill 后按问题选 25% 的 KV，通常无损，与 FP8 叠加拿到 8 倍。流式只依赖近期的场景用 StreamingLLM。问题已知的多文档 RAG 还可以在输入端用 LongLLMLingua 把 prompt 压 2–4 倍（NaturalQuestions 上 4 倍压缩准确率反而更高），与 FP8 / INT4 KV 相乘；它改写前缀，不适合依赖前缀缓存的多轮负载（[第五章](#五prompt-压缩不碰-kv减少输入-token)）。如果长上下文是核心需求且有训练能力，正确的方向不是推理时压缩而是训练时的结构：稀疏 attention（NSA / MoBA）、MLA、滑窗交错、跨层共享（CLA / YOCO）——它们是精确的，且把 KV 读取或存储减少一个量级（[第六章](#六训练时结构稀疏-attention-与跨层共享)）。按负载形态的完整决策表与 40 GiB → 10 GiB 的安全顺序见[第八章](#八按负载选方法决策表)。
