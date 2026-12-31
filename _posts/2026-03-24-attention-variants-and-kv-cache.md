---
layout: post
series: modern-llm-architecture
title: "现代 LLM 结构（04）：Attention 变体与 KV cache"
subtitle: "Attention Variants and the KV Cache: Deriving MHA, GQA, MQA and MLA"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-03-24
---

> **更新 @2026-12-08**：新增第五章「沿序列方向压缩：DeepSeek-V4 的 CSA 与 HCA」，第七章的 KV 量化一节补上模型自带的低精度 KV。新增内容依据 DeepSeek-V4（2026 年 4 月）与 DeepSeek-V4.1-Flash（2026 年 9 月）的技术报告、官方配置与推理代码，其余内容仍以发文时的版本为准。

> **本篇在系列中的位置。** 现代 LLM 结构系列的第四篇。[《从 GPT-2 到 Llama——五处改动与参数量》的「MHA → GQA」一节](/gpt2-to-llama-five-changes-and-parameter-count.html#4-mha--gqa本篇只取-kv-投影宽度)讲了 GQA 为什么让 K/V 投影变窄，[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)给了算术强度与 KV 读取的账，[《位置编码与外推》](/positional-encoding-and-long-context.html)讲了 RoPE；本篇把 MHA → GQA → MQA → MLA 当作一条结构演进讲全，并同时算它们的成本：KV cache 的字节数、并发上限与 kernel 形态。完整地图见[总纲](/llm-architecture-evolution-roadmap-from-gpt2.html)。

《前向的算量与访存量》讲了 KV cache（把每个 token 的 key、value 存下来复用的缓存）为什么**有**：causal 结构下旧 token 的 K、V 不随新 token 改变，算一次存下来，decode 每步只算一个 token。这一篇讲它为什么要**省**：Llama-3-8B 每个 token 的 KV 是 128 KiB，一个 8K 请求 1 GiB，一张 80 GB 的卡除掉权重只能同时服务几十个这样的请求——而如果它还用 GPT-2 那种每个 Q 头各有一组 K/V 的 MHA，会是 512 KiB。attention 是 Transformer 里唯一成本随上下文增长的部分（[《前向的算量与访存量》的「attention 的上下文项」一节](/transformer-flops-bytes-and-roofline.html#4-attention-的上下文项每层每-token-4ds)把它拆成"权重项"与"上下文项"），也是过去几年结构改动最集中的地方。

MHA（Multi-Head Attention，多头注意力）、MQA（Multi-Query Attention，多查询注意力）、GQA（Grouped-Query Attention，分组查询注意力）、MLA（Multi-head Latent Attention，多头潜变量注意力）四种结构，做的是同一件事的不同取舍：

> **减少每个 token 的 KV cache 字节数，同时尽量不损失质量。**

顺着这条线，本篇要回答总纲里提出的问题：

> **DeepSeek-V3 有 128 个 attention head、61 层，KV cache 却比 32 头 32 层的 Llama-3-8B 小。这是怎么做到的？[^q0] 代价是什么？[^q1]**

## 一、总览：四种 attention、一把尺子

本文按「缓存里存什么」组织：先说明 decode 为什么要缓存 K、V，以及这份缓存每 token 多大（第二章）；然后按压缩的方向看各种结构：MQA 与 GQA 减少 KV head（第三章），MLA 把每个 token 的 K、V 压成一个 latent（第四章），DeepSeek-V4 再沿序列方向把几个 token 合成一条（第五章）。结构之外，prefill 的 $$s \times s$$ 中间结果由 FlashAttention 处理（第六章），推理引擎还能从分页、共享和量化三处省（第七章）；第八章把这些写进 `llm_cost.py`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从 KV cache 的大小，到减 head、压宽度、压条数三种结构，再到 prefill 与引擎一侧
flowchart TB
    C2["<b>为什么需要 KV cache（第二章）</b><br/>• decode 时 attention 的形态<br/>• 不缓存的代价<br/>• 大小公式，decode 的第二项流量"]
    subgraph ARCH["模型结构：按压缩方向（第三至五章）"]
        direction TB
        C3["<b>MQA 与 GQA（第三章）</b><br/>• 直接减少 KV head<br/>• 对 decode 算术强度的影响<br/>• 与张量并行的边界"]
        C4["<b>MLA（第四章）</b><br/>• K、V 压成一个 latent<br/>• RoPE 与低秩压缩不兼容<br/>• 矩阵吸收，与 GQA 同尺对比"]
        C5["<b>沿序列方向压缩（第五章）</b><br/>• DeepSeek-V4 的 CSA 与 HCA<br/>• 4 个或 128 个 token 合成一条<br/>• DeepSeek-V4.1-Flash：每 token 890 字节"]
        C3 -->|"再压每个 token 的宽度"| C4
        C4 -->|"宽度之外再压条数"| C5
    end
    subgraph SYS["结构之外：prefill 与推理引擎（第六、七章）"]
        direction TB
        C6["<b>中间结果与 FlashAttention（第六章）</b><br/>• prefill 的 4 GiB 中间结果<br/>• FlashAttention 的 IO 复杂度<br/>• 因果掩码与 sliding window"]
        C7["<b>KV cache 的工程变量（第七章）</b><br/>• 分页：碎片率<br/>• prefix 共享<br/>• 量化：字节数减半"]
        C6 -->|"模型结构之外，引擎一侧还能省什么"| C7
    end
    C8["<b>实践（第八章）</b><br/>• llm_cost.py 加上 KV cache<br/>• 每 token 字节、decode 强度、最大并发"]
    C2 -->|"每 token 字节数里先减 head 数"| C3
    C5 -->|"decode 读缓存之外，prefill 的中间结果放哪"| C6
    C7 -->|"写进脚本算一遍"| C8
    classDef why fill:#fff3e0,stroke:#b45309;
    classDef arch fill:#e3f2fd,stroke:#1565c0;
    classDef sys fill:#e8f5e9,stroke:#2e7d32;
    classDef prac fill:#f5f5f5,stroke:#616161;
    class C2 why;
    class C3,C4,C5 arch;
    class C6,C7 sys;
    class C8 prac;
```

**说明**：

- **为什么需要 KV cache**：causal 结构下前面 token 的 K、V 不会变，缓存下来就不用每步重算；代价是每 token $$2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot \text{bytes/elem}$$ 的显存，以及 decode 每步整份读一遍（[第二章](#二为什么需要-kv-cache)）。
- **MQA 与 GQA**：几个 query head 共用一组 K、V，缓存按组数缩小，decode attention 的算术强度按组大小升高（[第三章](#三mqa-与-gqa直接减少-kv-head)）。
- **MLA**：缓存一个 512 维 latent 加 64 维 RoPE key；RoPE 要单独解耦出来，矩阵吸收让 decode 直接在 latent 上算（[第四章](#四mla把-kv-压成一个-latent)）。
- **沿序列方向压缩**：前两种压的是每条的宽度，DeepSeek-V4 压的是条数，CSA 层 4 个 token 一条、HCA 层 128 个 token 一条（[第五章](#五沿序列方向压缩deepseek-v4-的-csa-与-hca)）。
- **中间结果与 FlashAttention**：prefill 时 $$s \times s$$ 的分数矩阵不落 HBM，分块在片上算完（[第六章](#六attention-的中间结果与-flashattention-的-io-复杂度)）。
- **KV cache 的工程变量**：不改模型，改的是能用上的显存比例、多条请求之间的复用和每个元素的字节数（[第七章](#七kv-cache-的工程变量)）。
- **实践**：给 `llm_cost.py` 加上 `kv_bytes_per_token`、`decode_attn_intensity`、`max_concurrency` 三个函数（[第八章](#八实践给-llm_costpy-加上-kv-cache)）。

decode（逐 token 生成）的每一步，每一层都做同一组动作：新 token 算出自己的 query 和一行要缓存的内容，把这一行追加进 KV cache，再用 query 把整份 cache 读一遍。四种结构改的只是「这一行里存什么」。下图画的是一层、一步里的数据流，并标出每个环节在哪一章展开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：decode 一步里 KV cache 的数据流，以及四种 attention 结构各自改了缓存行里存什么
flowchart TB
    X["<b>新 token 在这一层的输入</b><br/>decode 每步只有这一行（第二章）"]
    X --> Q["<b>query：每个 query head 一份</b><br/>本步用完即丢，不进 cache"]
    X --> ROW["<b>这个 token 的缓存行</b><br/>只算一次，之后不再修改（第二章）"]
    ROW -- "追加一行" --> C["<b>KV cache：每层、每条序列一份</b><br/>已生成多少 token 就有多少行，每行大小由结构决定（BF16，全部层合计）<br/>• MHA：每个 head 各一组 K、V，Llama-3-8B 的形状下 512 KiB / token<br/>• GQA：8 组 K、V，128 KiB / token（第三章）<br/>• MQA：1 组 K、V，16 KiB / token（第三章）<br/>• MLA：512 维 latent + 64 维 RoPE key，DeepSeek-V3 为 68.6 KiB / token（第四章）"]
    Q --> ATT
    C -- "每步整份读一遍" --> ATT["<b>打分与加权求和</b><br/>• 每读 1 个缓存元素服务几个 query head，算术强度就是几 FLOP/byte：GQA 为 4 或 8（第三章）<br/>• MLA 用矩阵吸收直接在 latent 上算，128 个 head 共用一行，约 242 FLOP/byte（第四章）"]
    ATT --> O["<b>这一层的 attention 输出</b><br/>交给 FFN 与下一层"]
    PRE["<b>prefill：整段 prompt 同时在场</b><br/>序列长 × 序列长的 score 矩阵不落 HBM，由 FlashAttention 分块算（第六章）"] -.-> ATT
    ENG["<b>推理引擎一侧的三个变量（第七章）</b><br/>• 分页：碎片率<br/>• prefix 共享：复用倍数<br/>• 量化：每个元素几字节"] -.-> C
```

- **新 token 的输入**：decode 每步每层只处理一个 token，形状 $$[B, d]$$；前面所有 token 的输入不再出现，它们留下的只有 cache 里的行（[第二章](#二为什么需要-kv-cache)）。
- **query**：$$n_h$$ 个 head 各一份，只在本步打分时用一次，不缓存。
- **缓存行**：MHA / GQA / MQA 存的是这个 token 的 $$k$$、$$v$$；MLA 存的是 latent $$c^{KV}$$ 和解耦的 RoPE key $$k^R$$。causal 结构保证它算出后不随后面的 token 变化（[「不缓存的代价」一节](#2-不缓存的代价)）。
- **KV cache**：显存的主要消耗者，也是 decode 每一步都要整份读的 HBM 流量。每 token 字节数是 $$2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot \text{bytes/elem}$$，四种结构改的是 $$n_{kv} \cdot d_{head}$$ 这一项（[「KV cache 的大小公式」一节](#3-kv-cache-的大小公式)、[第三章](#三mqa-与-gqa直接减少-kv-head)、[第四章](#四mla把-kv-压成一个-latent)）。
- **打分与加权求和**：$$QK^\top$$ 与 $$PV$$ 两次乘法。它的算术强度与 batch 无关，只由「一个缓存元素被几个 query head 共用」决定（[「GQA 对 decode attention 算术强度的影响」一节](#3-gqa-对-decode-attention-算术强度的影响)）；MLA 要靠矩阵吸收才能不升维直接算（[「矩阵吸收」一节](#5-矩阵吸收)）。
- **prefill**：$$s$$ 个 token 一起算，问题从「读 cache」换成「$$s \times s$$ 的中间矩阵放哪」（[第六章](#六attention-的中间结果与-flashattention-的-io-复杂度)）。
- **推理引擎一侧的三个变量**：不改模型结构，改的是公式里的 bytes/elem、能用上的显存比例和多条请求之间的复用（[第七章](#七kv-cache-的工程变量)）。

图里出现的几样东西容易混：哪些进 cache、哪些只活一步、每 token 占多少字节。下表按 BF16（每元素 2 字节）列出：

| 对象 | 何时产生 | 存在哪里 | 活多久 | 每 token 字节数（BF16） |
|---|---|---|---|---|
| query $$q_t$$ | 每步、每层，由当前 token 现算 | 激活显存，kernel 里读进片上 | 本步本层用完即丢 | 不进 KV cache |
| K、V 行（MHA / GQA / MQA） | 这个 token 第一次经过这一层时：prompt 里的在 prefill，生成的在它作为输入的那一步 | HBM 上的 KV cache | 到这条序列结束（或被驱逐）为止，期间只读不改 | 每层 $$2 \cdot n_{kv} \cdot d_{head} \cdot 2$$<br/>Llama-3-8B：每层 4,096 B，32 层共 128 KiB |
| latent $$c^{KV}_t$$（MLA） | 同上 | HBM 上的 KV cache | 同上 | 每层 $$512 \times 2 = 1{,}024$$ B<br/>DeepSeek-V3 61 层共 61.0 KiB |
| 解耦的 RoPE key $$k^R_t$$（MLA） | 同上，写入前已按该 token 的位置旋转好 | HBM 上的 KV cache，与 $$c^{KV}_t$$ 同一行 | 同上 | 每层 $$64 \times 2 = 128$$ B<br/>61 层共 7.6 KiB |
| 升维后的 $$k^C$$、$$v^C$$（MLA） | 只在 prefill 的非吸收路径里临时算出 | 激活显存 | 这一层算完即丢 | 不进 KV cache（若缓存它们，是 3.81 MiB） |
| attention 分数（score） | decode：每步每层 $$n_h \times t$$ 个<br/>prefill：每层 $$n_h \times s \times s$$ 个 | decode：片上<br/>prefill：FlashAttention 下只在 SRAM 里按块存在 | 算完即丢 | 不进 KV cache<br/>若在 HBM 上物化：8K、32 头每层 4 GiB |

Table: 本文几个中间量的产生时机、存放位置、寿命与每 token 字节数

### 1. 模型与硬件基线

本篇沿用全系列的三个模型：Llama-3-8B（$$d = 4096$$，32 层，32 头 / 8 个 KV 头，$$d_{head} = 128$$）、Llama-3-70B（$$d = 8192$$，80 层，64 头 / 8 个 KV 头）、DeepSeek-V3（$$d = 7168$$，61 层，128 头，MLA）。硬件以 H100 SXM 为默认：80 GB HBM3（High Bandwidth Memory，显存），3.35 TB/s，BF16 dense 989 TFLOPS，[ridge point](# "tip: Roofline 模型里算力上限与带宽上限的交点，等于峰值 FLOP/s 除以带宽；算术强度低于它的计算受访存限制，高于它的受算力限制") 约 295 FLOP/byte。所有数字都是理论下界或估算，不是实测。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 为什么需要 KV cache | attention 在 decode 时的形态、不缓存的代价、大小公式、KV cache 是 decode 的第二项流量 |
| 三 | MQA 与 GQA | 直接减少 KV head：共享方式、对 decode 算术强度的影响、与张量并行的边界 |
| 四 | MLA | 把 K、V 压成一个 latent：完整结构、参数与缓存量、与 RoPE 的冲突、矩阵吸收、与 GQA 同尺对比 |
| 五 | 沿序列方向压缩 | DeepSeek-V4：K 与 V 共用一份、4 个或 128 个 token 合成一条、层的排布、与 GQA / MLA 同尺对比；DeepSeek-V4.1-Flash 的 890 字节 |
| 六 | 中间结果与 FlashAttention | 4 GiB 的 logits 矩阵、IO 复杂度、因果掩码与 sliding window |
| 七 | KV cache 的工程变量 | 分页碎片率、prefix 共享、KV 量化、三个因子怎么叠加 |
| 八 | 实践 | 给 `llm_cost.py` 加上 KV cache |
| 九 | 本文小结 |  |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、为什么需要 KV cache

### 1. attention 公式与 decode 的形态

对一层里的一个 head，attention 是：

$$
\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_{head}}}\right) V
$$

其中 $$Q, K, V$$ 分别由输入 $$X \in \mathbb{R}^{s \times d}$$ 经 $$W_Q, W_K, W_V$$ 投影得到。$$K$$ 和 $$V$$ 的每一行只依赖对应位置那个 token 的输入，与后面的 token 无关——这个性质是 KV cache 存在的全部前提。

[《前向的算量与访存量》的「decode 权重 GEMM 的算术强度」一节](/transformer-flops-bytes-and-roofline.html#4-decode-权重-gemm-的算术强度--b)的结论是：decode 阶段每一步只处理一个新 token，权重 GEMM 的形状是 $$[B, d] \times [d, n]$$，算术强度约等于 batch 大小 $$B$$ FLOP/byte（BF16 权重每读 2 字节做 $$2B$$ FLOPs），而 H100 的 ridge point 是 $$989 / 3.35 \approx 295$$ FLOP/byte。$$B = 1$$ 时距 ridge 两个数量级，decode 是彻底的 memory-bound：Llama-3-8B 的 16.06 GB BF16 权重从 HBM 读一遍至少 4.8 ms，单请求上限约 208 token/s。

这一篇要加的是 decode 时的第二项 HBM 流量：KV cache。

### 2. 不缓存的代价

自回归生成第 $$t$$ 个 token 时，它的 query 要与前面全部 $$t$$ 个位置的 key 做点积，再对 $$t$$ 个 value 加权求和。这 $$t$$ 个位置的 $$K$$、$$V$$ 在生成第 $$t-1$$ 个 token 时已经算过一遍，而且**数值完全不变**（causal 模型里，前面的 token 看不到后面的 token）。

先用 3 个 token 手算。下图「不缓存」一栏每步把前缀整段重算，「缓存 K、V」一栏只算新 token 那一行、把结果追加进 cache（数的是一层里的投影行数和 score 个数）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：生成 3 个 token 时，不缓存与缓存 K、V 每步各算什么
flowchart TB
    subgraph YES["缓存 K、V：每步只算新 token 一行"]
        direction TB
        Y1["<b>第 1 步：输入 x1</b><br/>• 算 q1、k1、v1：1 行<br/>• cache 变成 #91;k1 v1#93;<br/>• score：q1·k1，1 个"]
        Y2["<b>第 2 步：输入 x2</b><br/>• 算 q2、k2、v2：1 行<br/>• cache 追加成 #91;k1 v1#93;#91;k2 v2#93;<br/>• score：q2 对 k1、k2，2 个"]
        Y3["<b>第 3 步：输入 x3</b><br/>• 算 q3、k3、v3：1 行<br/>• cache 追加成 3 行<br/>• score：q3 对 k1、k2、k3，3 个"]
        YS["<b>合计</b><br/>投影 1 + 1 + 1 = 3 行，score 1 + 2 + 3 = 6 个，读 cache 1 + 2 + 3 = 6 行"]
        Y1 --> Y2 --> Y3 --> YS
    end
    subgraph NO["不缓存：每步把前缀全部重算"]
        direction TB
        N1["<b>第 1 步：输入 x1</b><br/>• 算 q、k、v：1 行<br/>• score：1 × 1 = 1 个"]
        N2["<b>第 2 步：输入 x1 x2</b><br/>• 算 q、k、v：2 行，k1、v1 与上一步完全相同<br/>• score：2 × 2 = 4 个"]
        N3["<b>第 3 步：输入 x1 x2 x3</b><br/>• 算 q、k、v：3 行，k1 v1 k2 v2 又算一遍<br/>• score：3 × 3 = 9 个"]
        NS["<b>合计</b><br/>投影 1 + 2 + 3 = 6 行，score 1 + 4 + 9 = 14 个"]
        N1 --> N2 --> N3 --> NS
    end
```

3 个 token 时差别是 6 行对 3 行、14 个对 6 个；$$s$$ 个 token 时不缓存的投影是 $$s(s+1)/2$$ 行、score 是 $$s(s+1)(2s+1)/6$$ 个，缓存后是 $$s$$ 行与 $$s(s+1)/2$$ 个。缓存没省掉的是读取：cache 每步只追加一行，但每步都要被整份读一遍：

| 步 | 本步新算 | KV cache（每层，只追加、不修改） | 读取 | score 行 |
|---|---|---|---|---|
| t=1 | `q1 k1 v1` | `[k1 v1]` | 1 行 | `q1·k1` |
| t=2 | `q2 k2 v2` | `[k1 v1][k2 v2]` | 2 行 | `q2·[k1 k2]` |
| t=3 | `q3 k3 v3` | `[k1 v1][k2 v2][k3 v3]` | 3 行 | `q3·[k1 k2 k3]` |
| t=4 | `q4 k4 v4` | `[k1 v1][k2 v2][k3 v3][k4 v4]` | 4 行 | `q4·[k1 … k4]` |
| ⋮ |  | 算过一次就不再变化（causal） | O(t) |  |

Table: decode 前几步的 KV cache 追加与读取

不缓存的话，t=4 这一步要把 x1..x4 全部重算：q、k、v 各 4 行，score 4×4，单步 O(t²)。

如果不缓存，生成第 $$t$$ 个 token 时就得把前 $$t$$ 个 token 重新做一次完整前向：

- 权重项：$$t$$ 个 token × 每 token $$2N$$ FLOPs，Llama-3-8B 是 $$15.0 \text{ GFLOPs} \times t$$；
- attention 项：$$QK^\top$$ 与 $$PV$$ 各 $$2 \cdot n_h \cdot d_{head} \cdot t^2$$，即每层 $$4 d t^2$$，随 $$t$$ 平方增长。

也就是说不缓存时**每一步都是一次 $$t$$ 个 token 的 prefill**（一次处理整段前缀的前向），单步 $$O(t^2)$$，生成 $$s$$ 个 token 累计 $$O(s^3)$$。缓存之后，每一步只算当前 token 的投影（权重项 $$2N$$ FLOPs），attention 项退化为 $$4 d t$$ 每层——单步 $$O(t)$$，累计 $$O(s^2)$$。

以 Llama-3-8B 在 $$t = 4096$$ 处生成一个 token 为例。不缓存：权重项 $$15.0 \times 4096 \approx 61$$ TFLOP，attention 项 $$0.524 \text{ M} \times 4096^2 \approx 8.8$$ TFLOP，合计约 70 TFLOP，H100 上按 60% [MFU](# "tip: Model FLOPs Utilization，实际跑出的模型 FLOP/s 占硬件峰值 FLOP/s 的比例") 约 0.12 秒——**一个 token**。缓存：权重项 15 GFLOPs，attention 项 $$0.524 \text{ M} \times 4096 \approx 2.1$$ GFLOPs，合计 17 GFLOPs，且瓶颈在读权重与读 KV 的几毫秒上。**算量**差了四个数量级（70 T 对 17 G）；**时间**差得少一些——0.12 s 对约 5 ms，二十几倍——因为缓存之后那一步是 memory-bound，时间不再由 FLOPs 决定。所以"要不要 KV cache"从来不是一个选项，问题只是它要占多少显存、怎么让它占得更少。

代价是显存：$$K$$、$$V$$ 每层每 token 都要留在 HBM 里，并且每一步都要被读一遍。

> [!NOTE] Java 经验参照：只追加的前缀结果缓存
> 处理一条只追加的日志时，把「前 $$t-1$$ 条已经算出的中间结果」留在一个 `ArrayList` 里，第 $$t$$ 条到来只算它自己那一项再 `add` 进去——KV cache 就是这种增量计算。对得上的地方：旧项算出后不可变，所以不需要任何失效逻辑，也可以被多个读者安全共享（第七章的 prefix 共享靠的就是这一点）。对不上的地方有两处：一是普通缓存命中后只读一项，KV cache 每一步要把全部 $$t$$ 行读一遍，它省的是计算，不省读取；二是它不能像 `LinkedHashMap` 的 LRU 那样淘汰中间项——每一行都参与每一步的 softmax，丢掉任何一行，输出就变了。所以它随序列长度线性增长，只能整条序列一起释放。

### 3. KV cache 的大小公式

每 token 的 KV cache 字节数：

$$
\text{bytes/token} = 2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot \text{bytes/elem}
$$

**说明**：

- 2：K 与 V 两份；
- $$L$$：层数，每层各有一份 cache；
- $$n_{kv}$$：KV head 数（MHA 下等于 $$n_h$$）；
- $$d_{head}$$：每个 head 的维度；
- bytes/elem：每个元素的字节数，BF16 是 2。

代入三个模型（BF16，2 字节）：

- Llama-3-8B 若为 MHA（$$n_{kv} = 32$$）：$$2 \times 32 \times 32 \times 128 \times 2 = 524288$$ B = **512 KiB**；
- Llama-3-8B 实际是 GQA（$$n_{kv} = 8$$）：$$2 \times 32 \times 8 \times 128 \times 2 = 131072$$ B = **128 KiB**；
- Llama-3-70B（$$L = 80$$，$$n_{kv} = 8$$）：$$2 \times 80 \times 8 \times 128 \times 2 = 327680$$ B = **320 KiB**。

乘上上下文长度就是一条序列的 KV cache。128K（131072）上下文：

- Llama-3-8B：$$128 \text{ KiB} \times 131072 = 16 \text{ GiB}$$；
- Llama-3-70B：$$320 \text{ KiB} \times 131072 = 40 \text{ GiB}$$。

一条 128K 的序列，就要吃掉 8B 模型权重（16 GB）同等的显存。

反过来看容量：一张 80 GB 的 H100 放下 Llama-3-8B 的 16.06 GB 权重后剩约 64 GB，全部给 KV cache：

$$
\frac{64 \text{ GiB}}{128 \text{ KiB}} = \frac{2^{36}}{2^{17}} = 2^{19} = 524288
$$

约 52 万个 token。这个数字可以理解为"64 条 8K 序列"或"4 条 128K 序列"（不考虑激活和碎片）。推理系统里 KV cache 是显存的主要消耗者，不是权重。

### 4. KV cache 是 decode 的第二项流量

decode 每一步，每条序列都要把自己全部历史的 K、V 读一遍。上下文 8K、batch 64 的 Llama-3-8B：

$$
128 \text{ KiB} \times 8192 \times 64 = 64 \text{ GiB}
$$

每步读 64 GiB 的 KV，是权重 16 GB 的 4 倍。3.35 TB/s 下仅 KV 读取就要约 20 ms，此时权重读取的 4.8 ms 已经不是主项。这就是为什么 batch 放大以后 decode 的瓶颈从"读权重"转到"读 KV"，也是为什么 KV cache 的每 token 字节数直接决定了一台机器能服务多少并发、每步能跑多快。

后面所有变体，都是围着这个公式里的 $$n_{kv} \cdot d_{head}$$ 这一项做减法。

## 三、MQA 与 GQA：直接减少 KV head

### 1. MQA：所有 query head 共享一组 K、V

Multi-Query Attention（Shazeer 2019）最直接：保留 $$n_h$$ 个 query head，但 K 和 V 各只投影一份，所有 head 共用。$$n_{kv} = 1$$，KV cache 缩小 $$n_h$$ 倍——Llama-3-8B 若用 MQA，每 token 只需 $$2 \times 32 \times 1 \times 128 \times 2 = 16$$ KiB。

参数量也随之减少：$$W_K$$、$$W_V$$ 从 $$d \times n_h d_{head}$$ 变为 $$d \times d_{head}$$，Llama-3-8B 一层里 K、V 投影从 2 × 16.78M 缩到 2 × 0.52M。但代价是质量：所有 head 只能看同一组 key/value，表达能力有损，PaLM 与 Falcon 等模型采用过它，后来的开源模型基本都退了一步用 GQA。

### 2. GQA：分组共享

Grouped-Query Attention（Ainslie 等 2023）取中间值：把 $$n_h$$ 个 query head 分成 $$n_{kv}$$ 组，每组 $$g = n_h / n_{kv}$$ 个 query head 共享一组 K、V。

- Llama-3-8B：$$n_h = 32$$，$$n_{kv} = 8$$，$$g = 4$$；
- Llama-3-70B：$$n_h = 64$$，$$n_{kv} = 8$$，$$g = 8$$。

$$g = 1$$ 是 MHA，$$g = n_h$$ 是 MQA。四种结构的差别，就是 query head 到 KV head 的映射方式不同（以 $$n_h = 8$$ 为例；MLA 放在第四章展开，这里先看它在这张图里的位置）：

![MHA / GQA / MQA / MLA 的 query 到 KV head 映射](/img/in-post/attention-variants-q-to-kv-mapping.svg)

Llama-3-8B 的 128 KiB/token、70B 的 320 KiB/token，就是 GQA 下的数字。参数量上 Llama-3-8B 每层 $$W_K$$、$$W_V$$ 各 $$4096 \times 8 \times 128 = 4.19$$M，与 $$W_Q$$、$$W_O$$ 的 16.78M 相比只剩四分之一——[《从 GPT-2 到 Llama——五处改动与参数量》的「attention 的四个矩阵」一节](/gpt2-to-llama-five-changes-and-parameter-count.html#2-attention-的四个矩阵)算出的每层 attention 41.94M，已经包含了这一节省。

在代码上，GQA 相对 [《Transformer 原理与实现》逐行读的 nanoGPT `model.py`](/nanogpt-model-py-line-by-line.html) 里的 `CausalSelfAttention` 只改三处：K、V 的投影变窄，拆头时 K、V 的头数用 $$n_{kv}$$，打分前把每组 K、V **复制** $$g$$ 份对齐到 $$n_h$$ 个 query head（`repeat_interleave`；用 SDPA（scaled dot-product attention，PyTorch 的融合 attention 函数） 时传 `enable_gqa=True` 可以省掉这次复制）：

```python title="GQAttention：相对 nanoGPT 只改三处"
class GQAttention(nn.Module):
    def __init__(self, d, n_head, n_kv, block_size):
        super().__init__()
        self.n_head, self.n_kv, self.d_h = n_head, n_kv, d // n_head
        # !ref gqa-proj +2
        self.q_proj = nn.Linear(d, n_head * self.d_h, bias=False)        # 与 MHA 相同
        self.k_proj = nn.Linear(d, n_kv * self.d_h, bias=False)          # 变窄：n_kv 个头
        self.v_proj = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.d_h).transpose(1, 2)   # [B, n_h,  T, d_h]
        # !ref gqa-view +1
        k = self.k_proj(x).view(B, T, self.n_kv, self.d_h).transpose(1, 2)     # [B, n_kv, T, d_h]  ← 缓存的是这个
        v = self.v_proj(x).view(B, T, self.n_kv, self.d_h).transpose(1, 2)
        # !ref gqa-repeat +2
        g = self.n_head // self.n_kv
        k = k.repeat_interleave(g, dim=1)                                      # [B, n_h, T, d_h]：每组复制 g 份
        v = v.repeat_interleave(g, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))
```

[投影变窄](#gqa-proj)省的是参数与 KV cache 的字节（[缓存的是 `repeat_interleave` 之前的 `k`、`v`](#gqa-view)，$$n_{kv}$$ 个头）；[复制](#gqa-repeat)只发生在寄存器 / SRAM 里，不落显存——这是"每读一个 KV 元素服务 $$g$$ 个 query head"在代码上的样子，下一节把它算成算术强度。MQA 就是 `n_kv = 1`；MLA 的改动大得多，第四章单独讲。

Ainslie 等 2023 的另一个贡献是**从已有 MHA checkpoint 转换**：把同一组内 $$g$$ 个 head 的 $$W_K$$（以及 $$W_V$$）做均值池化，

$$
W_K^{(\text{group } j)} = \frac{1}{g} \sum_{h \in \text{group } j} W_K^{(h)}
$$

得到一组 K、V 投影，然后用原预训练算量的一小部分（论文用 5%）继续训练（uptraining）恢复质量。这意味着 GQA 不必从头训，也说明 K、V 投影在不同 head 之间的冗余度确实很高——否则均值池化不会是一个好的初始化。

### 3. GQA 对 decode attention 算术强度的影响

GQA 除了省显存，还**提高 decode 时 attention 对 KV cache 的算术强度**。

decode 时，一条序列一个 query token 对上下文长度 $$s$$ 做 attention。看 KV cache 中的**一个元素**——比如某个位置 $$j$$、某个 KV head、某一维 $$i$$ 上的 key 值 $$k_{j,i}$$——它被读入片上之后被哪些计算使用：

- 在 $$QK^\top$$ 里，与每一个共享它的 query head $$h$$ 的 $$q_{h,i}$$ 做一次乘加：2 FLOPs；
- 对应的 value 元素 $$v_{j,i}$$ 在 $$PV$$ 里，与每一个共享它的 head 的权重 $$p_{h,j}$$ 做一次乘加：2 FLOPs。

每个 KV 元素 BF16 占 2 字节，服务 $$g$$ 个 query head，每个 head 消耗它 2 FLOPs：

$$
\text{Intensity} = \frac{2 g \text{ FLOPs}}{2 \text{ bytes}} = g \text{ FLOP/byte}
$$

MHA 下 $$g = 1$$，约 1 FLOP/byte；Llama-3-8B 的 GQA 提到 4，70B 提到 8。注意 batch 对这个数字**没有帮助**——每条序列有自己的 KV cache，多一条序列就多读一份。所以 decode 时 attention 部分的算术强度只由结构决定，与 batch 无关；它比权重 GEMM 的 $$B$$ FLOP/byte 还要低（batch 64 时权重强度 64，KV 强度仍是 4），是 decode 里最"访存"的一段。

GQA 的 $$g$$ 把这个数字从 1 提到 4 或 8，距 ridge point 295 仍差得远，但 KV 读取的**总字节数**同时缩小了 $$g$$ 倍，两者叠加，decode 的 KV 部分时间直接缩小 $$g$$ 倍。这是 GQA 的第二个收益。

这个推导的结论是：**每读一个 KV 元素，服务多少个 query head，算术强度就是多少**。MLA 会把这个数字推到 128。

### 4. GQA 与张量并行的边界

$$n_{kv}$$ 还决定 tensor parallel（TP，张量并行，把一层的权重按 head / 列切到多张卡上）的切分粒度。attention 按 head 切分时，每张卡拿到 $$n_h / \text{TP}$$ 个 query head 和 $$n_{kv} / \text{TP}$$ 个 KV head。Llama-3-70B 的 8 个 KV 头意味着 TP = 8 时每卡恰好一个 KV 头、8 个 query head，KV cache 也恰好按卡均分——每卡每 token $$320 / 8 = 40$$ KiB。

TP 一旦超过 $$n_{kv}$$（比如 70B 用 TP = 16），KV 头就不够分了，只能**复制**：两张卡持有同一个 KV 头的副本，各算 4 个 query head：

![Llama-3-70B 在 TP=8 与 TP=16 下的 KV head 分配](/img/in-post/attention-variants-tp-kv-heads.svg)

此时每卡的 KV cache 不再随 TP 缩小，总的 KV 显存变成 $$\text{TP} / n_{kv}$$ 倍。这是为什么 8 个 KV 头的模型在 8 卡以上的 TP 收益递减，也是 Megatron 与 vLLM 里 `num_kv_heads` 与 TP 度之间要满足整除或复制关系的原因。MLA 只有一个（latent）KV 头，任何 TP 度下都必须整份复制。DeepSeek-V3 技术报告的部署方案里，attention 部分只用 TP4，其余并发靠 DP（data parallel，数据并行，每卡处理不同的请求），给出的理由是小的 TP 度能限制 TP 通信的开销。

## 四、MLA：把 K、V 压成一个 latent

### 1. 低秩压缩的想法

GQA 的思路是"少几组 K、V"，每组仍是完整的 $$d_{head}$$ 维、K 与 V 各一份。Multi-head Latent Attention（DeepSeek-AI 2024，DeepSeek-V2 提出、V3 沿用）换了一个方向：**不缓存 K 和 V 本身，缓存一个能重建出 K 和 V 的低维向量**。

回顾 $$K = X W_K$$、$$V = X W_V$$：每个 token 的 $$k$$、$$v$$ 都是同一个 $$d$$ 维输入 $$h$$ 的线性变换。如果先把 $$h$$ 压到一个 $$d_c$$ 维的 $$c$$，再由 $$c$$ 线性升维得到全部 head 的 $$k$$ 和 $$v$$，那么只要 $$d_c \ll 2 n_h d_{head}$$，缓存 $$c$$ 就比缓存 $$k$$、$$v$$ 省得多。这在数学上等价于给 $$[W_K, W_V]$$ 施加了秩不超过 $$d_c$$ 的约束。

DeepSeek-V3 取 $$d_c = 512$$，而 128 个 head 的完整 K、V 是 $$2 \times 128 \times 128 = 32768$$ 维。压缩比 64 倍——如果没有后面要讲的 RoPE 问题。

### 2. 完整结构

记输入为 $$h_t \in \mathbb{R}^{7168}$$，DeepSeek-V3 的 MLA 每层由以下几组投影构成（下标 D 表示 down、U 表示 up、R 表示 RoPE）：

**KV 侧**：

$$
c^{KV}_t = W_{DKV} h_t \in \mathbb{R}^{512}, \qquad k^R_t = \text{RoPE}(W_{KR} h_t) \in \mathbb{R}^{64}
$$

$$
k^C_t = W_{UK} c^{KV}_t \in \mathbb{R}^{128 \times 128}, \qquad v^C_t = W_{UV} c^{KV}_t \in \mathbb{R}^{128 \times 128}
$$

实现上 $$W_{DKV}$$ 与 $$W_{KR}$$ 合成一个 $$7168 \times 576$$ 的矩阵一次算出，前 512 维经 RMSNorm 后作为 $$c^{KV}_t$$，后 64 维施加 RoPE 后作为 $$k^R_t$$。注意 $$k^R_t$$ **只有一份，所有 128 个 head 共享**——这是它能被塞进 KV cache 的原因。

**Query 侧**也做低秩（目的是省训练时的激活显存，不影响 KV cache）：

$$
c^Q_t = W_{DQ} h_t \in \mathbb{R}^{1536}, \qquad q^C_t = W_{UQ} c^Q_t \in \mathbb{R}^{128 \times 128}, \qquad q^R_t = \text{RoPE}(W_{QR} c^Q_t) \in \mathbb{R}^{128 \times 64}
$$

实现上 $$W_{UQ}$$ 与 $$W_{QR}$$ 合成 $$1536 \times 24576$$（$$24576 = 128 \times 192$$）。query 的 RoPE 部分每个 head 各有一份。

**拼接与 attention**：第 $$h$$ 个 head 的 query 与 key 都是 192 维：

$$
q_{t,h} = [q^C_{t,h};\ q^R_{t,h}] \in \mathbb{R}^{192}, \qquad k_{j,h} = [k^C_{j,h};\ k^R_j] \in \mathbb{R}^{192}
$$

$$
o_{t,h} = \sum_{j \le t} \text{softmax}_j\left(\frac{q_{t,h}^\top k_{j,h}}{\sqrt{192}}\right) v^C_{j,h}, \qquad u_t = W_O [o_{t,1}; \dots; o_{t,128}]
$$

$$W_O$$ 是 $$16384 \times 7168$$（$$16384 = 128 \times 128$$，value 的 head dim 是 128）。这就是总纲基线里 $$d_{head} = 192$$（q/k：128 nope + 64 rope）、v 为 128 的来源。

把上面几组投影连起来，一个 token 在一层 MLA 里的数据流如下——注意只有虚线框里的两个量进 KV cache，升维后的 $$k^C$$、$$v^C$$ 和 query 侧的一切都是即算即用：

```mermaid
%% 图：MLA 一层的数据流：只有 c^KV 与 k^R 进 KV cache，升维后的 k^C、v^C 与 query 侧即算即用
flowchart TB
    H["$$h_t$$ (7168)"]
    subgraph qside["Query 侧（不进 cache）"]
        direction TB
        DQ["$$W_{DQ}$$: 7168 → 1536"]
        CQ["$$c^Q_t$$ (1536)"]
        UQ["$$W_{UQ} + W_{QR}$$: 1536 → 128 × 192"]
        QC["$$q^C_t$$: 128 head × 128"]
        QR["<b>$$q^R_t$$: 128 head × 64</b><br/>每 head 各自 RoPE"]
        QC ~~~ QR
    end
    subgraph kvside["KV 侧"]
        direction TB
        DKV["$$W_{DKV} + W_{KR}$$: 7168 → 576"]
        CKV["<b>$$c^{KV}_t$$ (512)</b><br/>RMSNorm"]
        KR["<b>$$k^R_t$$ (64)</b><br/>RoPE，128 个 head 共享"]
        UKV["$$W_{UK}$$ / $$W_{UV}$$: 512 → 128 × 128 各一份"]
        KVC["$$k^C_t$$ / $$v^C_t$$: 128 head × 128 各一份"]
    end
    CAT["<b>$$q_{t,h} = [q^C ; q^R]$$ (192)</b><br/>$$k_{j,h} = [k^C ; k^R]$$ (192)"]
    ATT["<b>$$\text{softmax}(q \cdot k / \sqrt{192}) \cdot v^C$$</b><br/>128 个 head，各得 128 维"]
    WO["$$W_O$$: 16384 → 7168"]
    U["$$u_t$$ (7168)"]

    H --> DQ --> CQ --> UQ
    UQ --> QC
    UQ --> QR
    H --> DKV
    DKV --> CKV
    DKV --> KR
    CKV --> UKV --> KVC
    QC --> CAT
    QR --> CAT
    KVC -->|"$$k^C$$"| CAT
    KR --> CAT
    CAT --> ATT
    KVC -->|"$$v^C$$"| ATT
    ATT --> WO --> U

    classDef cache fill:#fde68a,stroke:#b45309,stroke-width:2px,stroke-dasharray:5 3;
    classDef weight fill:#e0e7ff,stroke:#4338ca;
    class CKV,KR cache;
    class DQ,UQ,DKV,UKV,WO weight;
```

黄色虚线框是 cache 里的全部内容：每 token 每层 512 + 64 = 576 个数。

这些量在 DeepSeek-V3 的 `config.json` 里对应的字段是：

```json title="MLA 各量在 DeepSeek-V3 config.json 里的字段"
{
  "hidden_size": 7168,
  "num_hidden_layers": 61,
  "num_attention_heads": 128,
  "num_key_value_heads": 128,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "v_head_dim": 128
}
```

注意 `num_key_value_heads` 写的是 128——它描述的是升维之后 $$k^C$$、$$v^C$$ 的 head 数，**不能**拿去套 GQA 的 KV cache 公式，否则会算出 3.81 MiB/token 而不是 68.6 KiB。判断一个模型是不是 MLA，看的是 `kv_lora_rank` 字段是否存在；缓存量由 `kv_lora_rank + qk_rope_head_dim` 决定，与 `num_key_value_heads` 无关。这是本篇实践脚本里 `attn_type="mla"` 分支存在的理由。

### 3. 参数量与缓存量

参数按基线核一遍（每层）：$$W_{DQ}$$ $$7168 \times 1536 = 11.0$$M，$$W_{UQ}$$ $$1536 \times 24576 = 37.7$$M，$$W_{DKV}$$（含 $$W_{KR}$$）$$7168 \times 576 = 4.13$$M，$$W_{UK}$$ $$512 \times 16384 = 8.39$$M，$$W_{UV}$$ $$512 \times 16384 = 8.39$$M，$$W_O$$ $$16384 \times 7168 = 117.4$$M，合计约 187M，61 层约 11.4B。作为对比，如果 DeepSeek-V3 用 $$d = 7168$$、128 头、$$d_{head} = 128$$ 的标准 MHA，$$W_Q$$、$$W_K$$、$$W_V$$、$$W_O$$ 各 $$7168 \times 16384 = 117.4$$M，每层 470M——MLA 的 attention 参数反而少了 60%。

缓存量：每 token 每层只缓存 $$c^{KV}_t$$（512 个数）和 $$k^R_t$$（64 个数），共 **576 个数**，BF16 下 1152 字节。61 层：

$$
61 \times 576 \times 2 = 70272 \text{ B} \approx 68.6 \text{ KiB}
$$

如果它用 MHA（按 $$d_{head} = 128$$ 计）：

$$
2 \times 61 \times 128 \times 128 \times 2 = 3997696 \text{ B} \approx 3.81 \text{ MiB}
$$

压缩比 $$3997696 / 70272 \approx 57$$ 倍。128K 上下文：$$70272 \times 131072 \approx 9.21 \times 10^9$$ B ≈ **8.6 GiB**——比 Llama-3-8B 的 16 GiB 还小一半。

于是核心问题的前半已经有了答案：DeepSeek-V3 的 128 个 head 在 KV cache 里根本不存在，缓存的是 128 个 head 共享的一个 576 维向量；$$n_{kv} \cdot d_{head}$$ 这一项在公式里变成了 $$d_c + d_h^R$$。层数 61 比 32 多，但 $$576 \times 61 = 35136$$ 仍小于 Llama-3-8B 的 $$2 \times 8 \times 128 \times 32 = 65536$$。

### 4. 为什么 RoPE 与低秩压缩不兼容

上面那个 64 维的 $$k^R$$ 看起来是个补丁——为什么不直接把 RoPE 加在 $$k^C$$ 上，让 $$d_c = 512$$ 就够？

RoPE 对位置 $$m$$ 的向量施加一个只依赖 $$m$$ 的旋转矩阵 $$R_m$$（推导见[《位置编码与外推》的「相对性的完整形式」一节](/positional-encoding-and-long-context.html#2-相对性的完整形式)），它的关键性质是 $$R_m^\top R_n = R_{n-m}$$：点积只依赖相对位置。如果把 RoPE 直接加在压缩路径上，位置 $$t$$ 的 query 与位置 $$j$$ 的 key 的点积是：

$$
(R_t W_{UQ} c^Q_t)^\top (R_j W_{UK} c^{KV}_j) = (c^Q_t)^\top W_{UQ}^\top R_{j-t} W_{UK}\, c^{KV}_j
$$

$$R_{j-t}$$ 夹在 $$W_{UQ}^\top$$ 与 $$W_{UK}$$ 之间，且随 $$j - t$$ 变化。下一节要做的"矩阵吸收"依赖把 $$W_{UQ}^\top W_{UK}$$ 预先乘成一个矩阵，与位置无关；中间插一个随位置变化的 $$R_{j-t}$$，这个乘积就无法预计算——要么对每个相对位置存一个矩阵（不可能），要么老老实实把 $$c^{KV}_j$$ 升维成 $$k^C_j$$ 再旋转（那就等于放弃了压缩：升维后的 K 是 $$128 \times 128$$，每个 cached token 都要做一次 $$512 \times 16384$$ 的乘法）。

所以 MLA 把 RoPE **解耦**出来：压缩路径 $$c^{KV}$$ 不施加旋转（上面证明的是"对升维后的每个 head 做标准 RoPE"会挡住吸收，不是 latent 空间里不能有别的位置方案；$$c^{KV}$$ 本身当然还带着上层残差流里的位置信息），位置信息由一个独立的、直接从 $$h_t$$ 算出的 64 维 $$k^R_t$$ 承载；它是已经旋转好的，缓存的就是旋转后的值，所有 head 共用。代价是每 token 每层多缓存 64 个数（576 而不是 512，多 12.5%），换来压缩路径可以做矩阵吸收。

### 5. 矩阵吸收

decode 时如果按第 2 节的公式字面执行，每一步要把上下文中每个位置的 $$c^{KV}_j$$ 用 $$W_{UK}$$、$$W_{UV}$$ 升维成 128 个 head 的 $$k^C_j$$、$$v^C_j$$——每个 cached token 每层 $$2 \times 512 \times 32768 \approx 33.5$$M FLOPs，$$s = 128$$K 时每层 4.4 TFLOP，比整个模型的权重 GEMM 还贵。显然不能这么做。

**Query 侧的吸收**。看 $$q^C$$ 与 $$k^C$$ 的点积（第 $$h$$ 个 head，$$W_{UK,h}$$ 是 $$W_{UK}$$ 中对应第 $$h$$ 个 head 的 $$128 \times 512$$ 子块）：

$$
(q^C_{t,h})^\top k^C_{j,h} = (q^C_{t,h})^\top W_{UK,h}\, c^{KV}_j = \left(W_{UK,h}^\top q^C_{t,h}\right)^\top c^{KV}_j
$$

把 $$W_{UK,h}^\top$$ 移到 query 一侧：先算 $$\tilde q_{t,h} = W_{UK,h}^\top q^C_{t,h} \in \mathbb{R}^{512}$$，这是**每步只做一次**的小计算（128 个 head 各一个 $$512 \times 128$$ 的矩阵向量乘），然后 $$\tilde q_{t,h}$$ 直接与 cache 里的 $$c^{KV}_j$$ 做 512 维点积。更进一步，$$W_{UK,h}^\top W_{UQ,h}$$ 可以离线乘成一个 $$512 \times 1536$$ 的矩阵，query 从 $$c^Q_t$$ 一步得到 $$\tilde q_{t,h}$$——这就是"把 $$W_{UK}$$ 吸进 $$W_{UQ}$$"。两种做法代数上等价，成本不同：**运行时重结合**（每步先 $$W_{UQ}$$ 再 $$W_{UK}^\top$$）不改权重字节；**离线预合并**把 128 个 $$[128, 1536]$$ 与 $$[128, 512]$$ 换成 128 个 $$[512, 1536]$$，常驻权重从约 $$128 \times 128 \times (1536 + 512) = 33.6$$M 涨到 $$128 \times 512 \times 1536 = 100.7$$M，每步多读这些字节。vLLM 的实现取运行时重结合（decode 时先把 q 乘上 $$W_{UK}$$，再与 latent 做点积），只把"在 latent 上做 attention"这一点吸收进去。

再把 RoPE 部分拼上，完整的 score 是：

$$
\text{score}_{t,j,h} = \frac{\tilde q_{t,h}^\top c^{KV}_j + (q^R_{t,h})^\top k^R_j}{\sqrt{192}} = \frac{[\tilde q_{t,h};\ q^R_{t,h}]^\top [c^{KV}_j;\ k^R_j]}{\sqrt{192}}
$$

一个 576 维的点积，右侧恰好就是 cache 里的那 576 个数。注意缩放因子仍是原始 head dim 的 $$\sqrt{192}$$，不是 $$\sqrt{576}$$——吸收只是重排了乘法顺序，数值应与原式相同。

**输出侧的吸收**。第 $$h$$ 个 head 的输出：

$$
o_{t,h} = \sum_j p_{t,j,h}\, v^C_{j,h} = \sum_j p_{t,j,h}\, W_{UV,h}\, c^{KV}_j = W_{UV,h} \left(\sum_j p_{t,j,h}\, c^{KV}_j\right)
$$

先在 512 维的 latent 上做加权和 $$\tilde o_{t,h} = \sum_j p_{t,j,h} c^{KV}_j$$，再乘 $$W_{UV,h}$$；而 $$W_O$$ 紧跟其后，$$u_t = \sum_h W_{O,h} W_{UV,h} \tilde o_{t,h}$$，其中 $$W_{O,h} W_{UV,h}$$ 是 $$7168 \times 512$$，可以离线乘好——这就是"把 $$W_{UV}$$ 吸进 $$W_O$$"。同样要算一笔账：原来的 $$W_O$$（$$7168 \times 16384$$）加 $$W_{UV}$$（$$128 \times 512 \times 128$$）共约 125.8M 参数，合并后 128 个 $$[7168, 512]$$ 是 469.8M——大了 3.7 倍。所以"吸收"在工程上通常指**先在 latent 上做加权和、再依次乘 $$W_{UV,h}$$ 与 $$W_O$$**（重结合次序），而不是真的把权重乘成一个大矩阵。

吸收之后，attention 核心（softmax 前后两次矩阵乘）看到的形状是：

- 128 个 query head，每个 query 576 维；
- **一个** KV head，key 576 维（512 nope + 64 rope），value 512 维（就是 key 的前 512 维——K 与 V 共享同一份存储）；
- 每个 head 的输出 512 维。

这在 kernel 层面就是一个 **head dim 为 576/512、128 个 query head 共享一个 KV head 的 MQA**。vLLM、SGLang 中的 MLA decode 路径以及 DeepSeek 开源的 FlashMLA，都是按这个形状写的。

把"字面执行"与"吸收后"两条路径并排放在一起，可以看清吸收到底挪动了什么——同一份 cache，升维矩阵从 cache 一侧（每个 cached token 都要乘）挪到了 query / 输出一侧（每步只乘一次）：

```mermaid
%% 图：矩阵吸收前后的两条路径：升维矩阵从 cache 一侧挪到 query / 输出一侧，每步只乘一次
flowchart TB
    subgraph naive["非吸收路径（字面公式，prefill 用）"]
        direction TB
        N0["cache: $$c^{KV}_j$$ (512), $$k^R_j$$ (64)"]
        N1["<b>$$W_{UK}$$, $$W_{UV}$$ 升维</b><br/>每个 cached token 2 × 512 × 32768 FLOPs"]
        N2["$$k^C_j$$, $$v^C_j$$: 128 head × 128"]
        N3["<b>标准 attention</b><br/>q·k 192 维，p·v 128 维"]
        N4["$$o_{t,h}$$ (128) × 128 head"]
        N5["$$W_O$$: 16384 → 7168"]
        N0 --> N1 --> N2 --> N3 --> N4 --> N5
    end
    subgraph absorb["吸收路径（decode 用）"]
        direction TB
        A0["$$q^C_{t,h}$$ (128)"]
        A1["<b>$$W_{UK,h}^T$$（可离线并入 $$W_{UQ}$$）</b><br/>每步 128 次 128 × 512 矩阵向量乘"]
        A2["$$\tilde q_{t,h}$$ (512) 拼 $$q^R_{t,h}$$ (64) → 576"]
        A3["<b>cache: $$[c^{KV}_j ; k^R_j]$$ (576)</b><br/>直接点积，不升维"]
        A4["<b>$$p_{t,j,h} \to \sum_j p \cdot c^{KV}_j$$</b><br/>$$\tilde o_{t,h}$$ (512)"]
        A5["$$W_{O,h} \cdot W_{UV,h}$$（离线合并 7168 × 512）"]
        A0 --> A1 --> A2 --> A3 --> A4 --> A5
    end
    OUT["$$u_t$$ (7168)：两条路径数值相同"]
    N5 --> OUT
    A5 --> OUT

    classDef cache fill:#fde68a,stroke:#b45309,stroke-width:2px;
    classDef moved fill:#dcfce7,stroke:#15803d;
    classDef heavy fill:#fee2e2,stroke:#b91c1c;
    class N0,A3 cache;
    class N1 heavy;
    class A1,A5 moved;
```

红色是被消掉的"每个 cached token 都要做"的升维，绿色是它被挪到的新位置——只与当前 query 有关、每步一次。

换成次数看得更清楚。假设 cache 里有 1000 个历史 token，字面执行要升维 1000 次，吸收后只在 query 上乘一次：

![MLA 的字面执行与吸收：升维矩阵乘在历史 token 上，还是乘在新 token 的 query 上](/img/in-post/kv-cache-memory-core-mla-absorb.svg)

### 6. 吸收后的算量与访存：decode 划算，prefill 不一定

套用[「GQA 对 decode attention 算术强度的影响」一节](#3-gqa-对-decode-attention-算术强度的影响)的推导：每读一个 KV 元素服务 128 个 query head，$$g = 128$$。更精确地算每个 cached token 每层：

- 读取：576 个 BF16，1152 字节；
- FLOPs：128 个 head，每个 head 做 576 维点积（QK）与 512 维加权和（PV），各 2 FLOPs 每维：$$128 \times 2 \times (576 + 512) = 278528$$；
- 算术强度：$$278528 / 1152 \approx 242$$ FLOP/byte。

这已经接近 H100 的 ridge point 295。对比 Llama-3-8B 的 GQA：每 cached token 每层读 $$2 \times 8 \times 128 \times 2 = 4096$$ 字节，做 $$32 \times 2 \times 256 = 16384$$ FLOPs，强度 4。MLA 的 decode attention 从"极度访存受限"变成了"接近平衡"，这是 KV cache 缩小 57 倍之外的第二个收益——每一步的 KV 读取时间也随之缩小。128K 上下文时 DeepSeek-V3 每层每步读 $$576 \times 2 \times 131072 \approx 151$$ MB，61 层 8.6 GiB，3.35 TB/s 下约 2.7 ms；对应的 attention FLOPs 约 $$278528 \times 61 \times 131072 \approx 2.2$$ TFLOP，989 TFLOPS 下约 2.3 ms（假设全放一张卡上，仅为量级说明）。两项已经是同一个量级，无论哪个是瓶颈都不会比另一个差太多。

但**算量确实变大了**。未吸收时每个 head 的点积长度是 192（QK）+ 128（PV）= 320；吸收后是 576 + 512 = 1088，约 3.4 倍。decode 时这不要紧：attention 本来就在等 HBM，多做的 FLOPs 是"免费"的，而且省掉的是每 cached token 33.5M FLOPs 的升维。

prefill 就不同了。prefill 时全部 $$s$$ 个 token 同时在场：

- 升维 $$W_{UK}$$、$$W_{UV}$$ 是一次普通的权重 GEMM：$$[s, 512] \times [512, 32768]$$，$$s = 8192$$ 时 $$2 \times 8192 \times 512 \times 32768 \approx 275$$ GFLOPs 每层，算术强度高，跑在接近峰值；
- 升维后按 192/128 的 head dim 做标准（causal、FlashAttention 式）attention：$$s = 8192$$ 时每层 $$128 \times 2 \times 320 \times 8192^2 / 2 \approx 2.75$$ TFLOP，61 层约 168 TFLOP；
- 如果也走吸收路径：$$128 \times 2 \times 1088 \times 8192^2 / 2 \approx 9.35$$ TFLOP 每层，61 层约 570 TFLOP。

prefill 是 compute-bound，多 400 TFLOP 就是多 0.4 秒以上（按 989 TFLOPS 峰值）。$$s^2$$ 项随上下文平方增长，越长的 prefill 吸收路径亏得越多；而升维 GEMM 只随 $$s$$ 线性增长，且只做一次。所以 vLLM 与 FlashMLA 在 prefill（以及长 chunked prefill）阶段走**非吸收路径**：读 $$c^{KV}$$、升维、做普通 attention；只在 decode 走吸收路径。同一个模型、同一份 cache，两个阶段用两套数学上等价的算法——这是 MLA 带给推理引擎的额外复杂度。

### 7. 与 GQA 放在同一把尺子上

如果 DeepSeek-V3 不用 MLA，而用一个"激进的 GQA"，能不能达到同样的 KV cache？每层 576 个数、$$d_{head} = 128$$，相当于 $$n_{kv} = 576 / 256 = 2.25$$ 个 KV 头——取 2 个 KV 头，128 个 query head 每 64 个共享一组 K、V，每层 512 个数，比 MLA 还少一点。缓存量上 GQA 完全做得到。

差别在表达能力。GQA 的 2 个 KV 头意味着上下文里每个 token 只提供 2 个 128 维的 key 和 2 个 128 维的 value，128 个 query head 只能从这 2 组里选；MLA 的 128 个 head 各有自己的 $$W_{UK,h}$$、$$W_{UV,h}$$，从同一个 512 维 latent 里各取一个不同的 128 维投影——每个 head 看到的 key、value 都不同，只是它们共同被约束在一个 512 维子空间里。前者是"少几个头"，后者是"头很多但共享一个低秩底座"。DeepSeek-V2 论文的消融是两张表：dense 7B 模型上，MHA 明显好于 8 组的 GQA 和 MQA；MoE 模型上，MLA 在多数基准上好于 MHA，而 KV cache 只有 MHA 的 14%（小模型）和 4%（大模型），折合 2.25 组的 GQA。论文没有直接比较同等 KV 预算下的 MLA 与 GQA。MLA 这个结果的代价，就是下一节要列的那几条。

另一个角度是把 GQA 看成 MLA 的特例：GQA 相当于 $$W_{UK}$$、$$W_{UV}$$ 是固定的 0/1 选择矩阵（每个 query head 直接选中它所属组的 K、V），$$d_c = 2 n_{kv} d_{head}$$，且没有 RoPE 解耦的需要（因为"升维"是恒等的，RoPE 可以直接加在缓存的 K 上）。MLA 把这两个选择矩阵变成可学习的稠密矩阵，换来更小的 $$d_c$$，也换来了 RoPE 不兼容的问题。

### 8. 回答核心问题

**怎么做到的**：DeepSeek-V3 每层 128 个 head 的 K、V 不进 cache，进 cache 的是它们共同的 512 维低秩 latent 加一个 64 维、所有 head 共享的解耦 RoPE key，每 token 每层 576 个数；61 层 BF16 共 68.6 KiB，比 Llama-3-8B GQA 的 128 KiB 小 46%，比自己用 MHA 的 3.81 MiB 小 57 倍。decode 时通过矩阵吸收直接在 latent 上做 attention，等价于 128 个 query head 共享一个 576/512 维 KV head 的 MQA，算术强度约 242 FLOP/byte。

**代价是什么**：

1. **算量**：吸收后每个 head 的点积从 320 维变 1088 维，attention 核心 FLOPs 约 3.4 倍；decode 里被访存掩盖，prefill 里掩盖不了，因此要维护吸收/非吸收两条路径；
2. **结构约束**：K、V 被限制在秩 512 的子空间里，RoPE 只能加在额外的 64 维上，与标准 RoPE 模型的位置编码行为不完全相同；DeepSeek 报告 MLA 在他们的训练设置下质量不低于 MHA，但这是一个特定规模、特定超参下的结论，不是低秩约束"免费"的证明；
3. **工程复杂度**：
   - head dim 576 不是标准 FlashAttention 的常规尺寸，需要专用 kernel（FlashMLA、FlashInfer 的 MLA 后端）；
   - prefill 与 decode 的 cache 布局要能同时服务两条路径；
   - KV 量化时 nope 与 rope 两段的数值范围不同，通常要分开处理；
4. **不能从 MHA checkpoint 直接转换**：GQA 可以从 MHA 均值池化 uptrain 得到，MLA 的投影结构不同，需要从头训（或专门的转换方法）。

## 五、沿序列方向压缩：DeepSeek-V4 的 CSA 与 HCA

> **MLA 已经把每条 KV 压到 576 个数，还能从哪里省？[^q2]**

GQA 和 MLA 压的都是每条 KV 的宽度，条数没变：每个 token、每一层都留一条。DeepSeek-V4（2026 年 4 月 24 日发布，[技术报告](https://arxiv.org/html/2606.19348v1)）改的是条数：若干个 token 合成一条。它不再使用 MLA，attention 换成 CSA（Compressed Sparse Attention）和 HCA（Heavily Compressed Attention）两种结构逐层交错，目标是 1M 上下文。

![同样 8 个 token，GQA、MLA 与 DeepSeek-V4 的 CSA 层、HCA 层在一层缓存里各存什么](/img/in-post/attention-variants-width-vs-count.svg)

**说明**：

- 前两行每个 token 一格，区别只在格子里有几个数：GQA 是 2048 个，MLA 是 576 个。
- 后两行格子变少了：CSA 层 4 个 token 共用一格，8 个 token 只有 2 格；HCA 层 128 个 token 才有一格。
- 两个方向可以相乘：V4 的一格是 512 个数，比 MLA 的 576 还略窄，条数又只有 1/4 或 1/128。

### 1. 每条存什么：K 与 V 共用一份 512 维向量

- **一个 KV 头**：`num_key_value_heads` 是 1，`head_dim` 是 512；Q 头 Pro 有 128 个、Flash 有 64 个。
- **K 与 V 是同一条向量**：$$C = H \cdot W^{KV}$$，既当 key 也当 value。MLA 的 latent 还要升维成各头的 K、V，这里不升维，直接用。MLA 做完[矩阵吸收](#5-矩阵吸收)之后，value 用的已经是 key 的前 512 维；V4 把这一点变成了结构本身。
- **位置**：只在最后 64 维加 RoPE。同一条向量又是 value，所以输出还要再处理一步，见下面的说明。
- **存储精度**：加 RoPE 的 64 维用 BF16，其余 448 维用 FP8，一条 $$448 + 64 \times 2 = 576$$ 字节。

**说明：K 和 V 共用之后，RoPE 要多做一步。** 通常 RoPE 只转 key，value 不带位置。现在同一条向量又当 value，位置 $$j$$ 的 token 的 value 带着旋转 $$R_j$$，位置 $$t$$ 的 query 加权求和后得到的是 $$\sum_j a_j R_j c_j$$，里面是绝对位置 $$j$$。V4 对输出的这 64 维再乘一次 $$R_t^{-1}$$：

$$
R_t^{-1} \sum_j a_j R_j c_j = \sum_j a_j R_{j - t}\, c_j
$$

结果只依赖相对距离 $$j - t$$。这里 $$a_j$$ 是 attention 权重，$$c_j$$ 是没加旋转的向量，用到了[旋转可以相减](/positional-encoding-and-long-context.html)这一性质。

### 2. 两种压缩：4 个 token 合一条，128 个 token 合一条

| 对比项 | CSA | HCA |
|---|---|---|
| 压缩率 | $$m = 4$$ | $$m' = 128$$ |
| 一条来自哪些 token | 本组 4 个加上一组的 4 个，共 8 个；相邻两条重叠 4 个 | 本组 128 个，不重叠 |
| 合并方式 | 每个 token 另算一个权重向量 $$Z$$，加上组内位置的可学习偏置 $$B$$，在组内做 softmax，再逐维加权求和 | 同左 |
| 压缩之后怎么算 | 用 [DSA](/long-context-cost-and-structural-remedies.html#5-dsa索引器打分每个-query-只算-top-k-个-token) 选 top-k 条：Pro 1024、Flash 512 | 全部都算 |
| 1M 上下文时的条数 | 262,144 条，主 attention 只算选中的 | 8,192 条 |

Table: DeepSeek-V4 的两种压缩 attention

**4 个 token 合成一条的手算例子。** 把向量缩成 2 维、一组 4 个 token。每个 token 有一条 KV 向量 $$C$$，另有一条同样维度的权重 logit（$$Z + B$$）；每一维在 4 个 token 之间各自做 softmax：

| token | KV 向量 $$C$$ | 权重 logit $$Z + B$$ | softmax 后的权重 $$S$$ |
|---|---|---|---|
| 0 | (1, 0) | (0, 0) | (0.096, 0.175) |
| 1 | (0, 2) | (0, 1) | (0.096, 0.475) |
| 2 | (4, 4) | (2, 0) | (0.711, 0.175) |
| 3 | (2, −2) | (0, 0) | (0.096, 0.175) |

Table: 4 个 token 的 KV 向量、权重 logit 与 softmax 后的权重（手算例子）

压缩后的一条是按列加权求和：

- 第 0 维：$$0.096 \times 1 + 0.096 \times 0 + 0.711 \times 4 + 0.096 \times 2 = 3.134$$
- 第 1 维：$$0.175 \times 0 + 0.475 \times 2 + 0.175 \times 4 + 0.175 \times (-2) = 1.300$$

**说明**：

- 第 0 维里 token 2 的权重是 0.711，压缩结果的第 0 维主要来自 token 2；第 1 维里权重最大的是 token 1。每一维可以留不同 token 的信息。
- 直接取平均会得到 (1.75, 1.0)，四个 token 一视同仁。权重是由 token 自己的隐状态算出来的（$$Z = H \cdot W^Z$$），模型可以学会让信息多的 token 权重大。
- 偏置 $$B$$ 只与 token 在组内的位置有关（第 0 到第 3 个），让模型可以偏向组内的某个位置。

HCA 的合并写成循环：

```python title="HCA 的压缩：每 128 个 token 的 KV 合成一条"
# C[j]、Z[j]：第 j 个 token 的 KV 向量与权重向量，都是 512 维
# B[r]：组内第 r 个位置的偏置，512 维
for i in range(n // 128):                        # 第 i 条压缩后的 KV
    logits = [Z[128 * i + r] + B[r] for r in range(128)]
    S = softmax(logits, axis=0)                  # 128 个 token 之间归一化，512 维各自归一
    C_comp[i] = sum(S[r] * C[128 * i + r] for r in range(128))
```

CSA 的合并多一步重叠：每个 token 算两条向量（论文记作 a 组和 b 组），一条压缩条目由本组 4 个 token 的 a 组向量和上一组 4 个 token 的 b 组向量一起做 softmax、加权求和。

![CSA 的重叠压缩：条目 1 由第 1 组 4 个 token 的 a 组向量和第 0 组 4 个 token 的 b 组向量合成](/img/in-post/attention-variants-v4-csa-overlap.svg)

**说明**：

- 每条压缩条目看到 8 个 token，但条目总数仍是每 4 个 token 一条，所以序列长度压到 1/4。
- 重叠让一个 token 的信息进入相邻的两条，组与组的边界不会把一句话硬切开。
- 第 0 条没有上一组，那一半按空处理。
- 压缩条目也加 RoPE，位置取本组第一个 token：CSA 条目 $$i$$ 用位置 $$4i$$，HCA 条目 $$i$$ 用位置 $$128i$$。

512 个 token 的上下文在三种条目里各占多少条：

![DeepSeek-V4 的三种缓存条目：512 个 token 在 CSA 层是 128 条，在 HCA 层是 4 条，每层另留最近 128 个 token 的未压缩 KV](/img/in-post/attention-variants-v4-compressed-kv-entries.svg)

### 3. 层的排布与每层的滑窗分支

- **V4-Pro（61 层）**：前 2 层是 HCA，之后 CSA 与 HCA 逐层交替，共 30 层 CSA、31 层 HCA。
- **V4-Flash（43 层）**：前 2 层只有滑窗，之后同样交替，共 21 层 CSA、20 层 HCA。
- 排布写在 `config.json` 的 `compress_ratios` 里，每层一个数：4 是 CSA，128 是 HCA，0 是只有滑窗。

![DeepSeek-V4 各层用哪种 attention：V4-Pro 61 层与 V4-Flash 43 层的排布](/img/in-post/attention-variants-v4-layer-stacks.svg)

每一层在压缩条目之外，还留着最近 128 个 token 的未压缩 KV（`sliding_window: 128`），和压缩条目一起参加 attention。原因有两个：

1. 为了保持因果性，query 只能看已经压好的组；自己所在的组要等组里最后一个 token 到达才合成，在那之前组里的其他 token 不在压缩条目里；
2. 最近的 token 通常最相关，不应该被压缩。

decode 时每来一个 token，一层按固定顺序更新：先写进滑窗的环形槽，再交给压缩器，凑满一组就合成一条，最后做 attention。所以组里最后一个 token 到达的那一步，这一组就合成好，它自己当步就能读到。下面动画的 code 行取自 DeepSeek-V4-Flash 官方推理代码 `inference/model.py`（Hugging Face 仓库 commit 60d8d707）。

{% include anim.html name="attention-variants-and-kv-cache-v4-decode-steps" title="decode 时滑窗环形槽、CSA 与 HCA 压缩器逐 token 更新的逐步演示（缩小为滑窗 8、HCA 每 8 个 token 一条）" %}

以位置 1000 的 token 为例，它在两种层里各能看到什么：

![位置 1000 的 token 在 CSA 层与 HCA 层能看到的条目](/img/in-post/attention-variants-v4-query-view.svg)

**说明**：

- **CSA 层**：位置 0–999 压成 $$\lfloor (1000 + 1) / 4 \rfloor = 250$$ 条，索引器从中选 top-k 条参加主 attention。
- **HCA 层**：$$\lfloor (1000 + 1) / 128 \rfloor = 7$$ 条，覆盖位置 0–895，全部参加。896–1000 这 105 个 token 还没凑满一组。
- **滑窗**：两种层都另有位置 873–1000 的逐 token KV（含自己），正好盖住 HCA 层还没压的那一段。
- 位置 $$t$$ 能读的压缩条目是 $$\lfloor (t + 1) / m \rfloor$$ 条，$$m$$ 是压缩率；$$t + 1$$ 是因为组尾 token 当步合成的那一条也算在内。

还没凑满一组的尾部 token 也要先留着，凑满再压。报告把滑窗和尾部一起当作每个请求固定大小的状态来管理，不走分页。

### 4. 与 GQA、MLA 放在同一把尺子上

上下文足够长时，每个 token 摊到的 KV：

- CSA 层：$$576 / 4 = 144$$ B，另有索引器用的 128 维索引键（也是每 4 个 token 一条），用 4 位浮点存，一条 68 B，摊到每 token 17 B；
- HCA 层：$$576 / 128 = 4.5$$ B；
- V4-Pro：$$30 \times (144 + 17) + 31 \times 4.5 = 4969.5$$ B，约 4.85 KiB；
- V4-Flash：$$21 \times (144 + 17) + 20 \times 4.5 = 3471$$ B，约 3.39 KiB。

| 模型 | 结构 | 每 token 的 KV | 128K 上下文 | 1M 上下文 |
|---|---|---:|---:|---:|
| Llama-3-8B | GQA | 128 KiB | 16 GiB | — |
| DeepSeek-V3 | MLA | 68.6 KiB | 8.6 GiB | 68.6 GiB |
| DeepSeek-V3.2 | MLA + DSA | 76.3 KiB | 9.5 GiB | 76.3 GiB |
| DeepSeek-V4-Pro | CSA + HCA | 4.85 KiB | 0.61 GiB | 4.85 GiB |
| DeepSeek-V4-Flash | CSA + HCA | 3.39 KiB | 0.42 GiB | 3.39 GiB |

Table: 五个模型每 token 的 KV 与长上下文下的 KV cache（理论值）

![六个模型每 token 的 KV（对数坐标），从 Llama-3-8B 的 128 KiB 到 DeepSeek-V4.1-Flash 的 890 字节](/img/in-post/attention-variants-kv-per-token-bars.svg)

**说明**：

- V3、V3.2 的 1M 一列是按公式外推，它们的最大位置是 163,840；V3、V3.2 按 BF16 计，V3.2 的索引键按 FP8 计。
- 相对 V3 的每层 1,152 B，省在三处：宽度与精度减半到 576 B；CSA 层再除以 4；HCA 层再除以 128。合起来 Pro 约是 V3 的 1/14，Flash 约 1/20。
- 固定项不在表里：每层 128 条未压缩的滑窗 KV，Pro 是 $$61 \times 128 \times 576$$ B，约 4.5 MB 每请求，与上下文长度无关。
- 索引键是 4 位浮点：V4 的报告说索引器的 QK 路径「以 FP4 缓存、读取和相乘」，V4.1 的论文也写明 V4 的索引键是 FP4。128 维按 MXFP4 存是 $$128 \times 4 / 8 + 4 = 68$$ B（每 32 维一个 1 字节的缩放因子，格式见[《浮点格式、数值稳定性与混合精度》的「从 FP8 到 4 位浮点」一节](/floating-point-formats-and-mixed-precision.html#4-从-fp8-到-4-位浮点e2m1mxfp4-与-nvfp4)）。
- 交叉核对：DeepSeek-V4.1-Flash 的论文说自己的 890 B 约是 V4-Flash 的 1/4，对应 V4-Flash 约 3.5 KiB，与上面算出的 3.39 KiB 相差约 3%。
- V4 报告自己给的比例是：1M 上下文下 Pro 的 KV 是 V3.2 的 10%，Flash 是 7%。按上表（V3.2 用 BF16）算是 6.4% 和 4.4%；报告没有写明它的 V3.2 基线用什么精度存 KV。

每生成一个 token，一层要处理的条数也跟着变：

| 层的类型 | 索引器扫的条数 | 主 attention 算的条数 | 1M 上下文（Pro） |
|---|---|---|---|
| full attention | — | $$s$$ | 1,048,576 |
| DSA（V3.2） | $$s$$ | $$\min(s, 2048)$$ | 扫 1,048,576，算 2,048 |
| CSA | $$s / 4$$ | $$\min(s/4, k) + 128$$ | 扫 262,144，算 1,152 |
| HCA | — | $$s / 128 + 128$$ | 8,320 |

Table: 一层生成一个 token 要处理的 KV 条数

代价：

- **远处的原文不再逐 token 保留。** CSA 的一条是 8 个 token 的加权和，HCA 的一条是 128 个 token 的加权和；逐 token 的 KV 只在最近 128 个 token 内有。
- **效果**：报告在 MRCR 检索任务上的结论是 128K 以内稳定、超过 128K 后可见下降（[《长上下文的成本与结构手段》的「本文的思路」一节](/long-context-cost-and-structural-remedies.html#1-本文的思路)）。
- **缓存不再是统一形状。** CSA 条目、HCA 条目、滑窗状态三者大小和更新规则都不同，[下面第七章](#七kv-cache-的工程变量)的分页假设「每层每 token 一条」不成立。报告的做法是让一个缓存块覆盖 128 个原始 token（4 与 128 的最小公倍数），里面放 32 条 CSA 条目和 1 条 HCA 条目。
- **prefix 缓存**：压缩条目可以直接复用；滑窗状态要么另存、要么在命中后重算最近的若干 token。

### 5. DeepSeek-V4.1-Flash：全局 KV 每 token 890 字节

DeepSeek-V4.1-Flash（2026 年 9 月，[论文](https://arxiv.org/abs/2609.19969)）在 V4 的基础上又改了三处，每处对应一笔成本：

| 改动 | 做法 | 动了哪一笔 |
|---|---|---|
| 因果 encoder-decoder | 40 层分成下 20 层 encoder、上 20 层 decoder。decoder 各层的全局 KV 不由本层算，而是从 encoder 最后一层的输出投影得到 | prompt 里的 token 大多只过 encoder：prefill 每 token 激活 8B 参数，decode 是 16B；prefill 算量约减半 |
| 只用 CSA2，去掉 HCA | 全局 KV 在多层之间共用，top-k 的选择结果也在层间复用 | 存全局 KV 的层数变少，索引器的算量变少 |
| 全局 KV 用 4 位浮点存 | 512 维向量每维 4 位，每 16 维配一个 FP8 的缩放因子；训练时就按这个精度做量化感知 | 一条 $$512 / 2 + 512 / 16 = 288$$ B |

Table: DeepSeek-V4.1-Flash 相对 V4 的三处改动与各自影响的成本

![DeepSeek-V4.1-Flash 的因果 encoder-decoder：prompt 里的 token 与正在生成的 token 各走哪些层](/img/in-post/attention-variants-v41-encoder-decoder.svg)

**说明**：

- **普通的 decoder-only 模型**里，prompt 的每个 token 都要走完全部层，因为每一层的 KV 要由这一层自己算出来。
- **V4.1 的 decoder 层不自己算全局 KV**：第 $$l$$ 层的全局 KV 是 encoder 最后一层输出 $$H_{20}$$ 乘一个投影矩阵，$$C_l = H_{20} W^{KV}_l$$。prompt 的 token 走完 encoder 的 20 层，再做 20 次投影，就把所有层的全局 KV 备齐了。
- **decoder 层的计算只留给需要输出的 token**：正在生成的 token 走全部 40 层。每层的滑窗仍要本层的隐状态，所以 prompt 最后 128 个 token 也要过 decoder。
- prompt 长度为 $$N$$、层数为 $$L$$ 时，prefill 的工作量从 $$N \times L$$ 变成约 $$N \times L / 2$$。这也是「prefill 激活 8B、decode 激活 16B」的来源：激活参数量随走过的层数减半。

论文给出的结果是全局 KV 每 token 890 字节，约为 V4-Flash 的 1/4；按这个数，1M 上下文是 $$890 \times 1{,}048{,}576$$ B，约 0.87 GiB。每层 128 个 token 的滑窗 KV 另算，不随上下文增长。「上半部分的层直接用下半部分算出的 KV」这个做法来自 YOCO（Sun 等 2024），论文注明了这一点。

## 六、attention 的中间结果与 FlashAttention 的 IO 复杂度

前三章讲的是 KV cache——decode 的问题。prefill 阶段 attention 还有另一个显存问题：$$S = QK^\top$$ 这个 $$s \times s$$ 的中间矩阵。

### 1. 4 GiB 的中间结果

按公式字面实现，每层每个 head 都要物化一个 $$s \times s$$ 的 score 矩阵，再做 softmax，再乘 $$V$$。$$s = 8192$$、32 个 head、BF16：

$$
32 \times 8192 \times 8192 \times 2 \text{ B} = 4 \text{ GiB}
$$

每层 4 GiB，$$s = 128$$K 时每层 1 TiB。这显然不能存，也不能读写：4 GiB 写出再读回是 8 GiB 的 HBM 流量，而这一层真正有用的输出只有 $$s \times d \times 2 = 64$$ MiB。attention 的 HBM 流量是 $$O(s^2)$$，而它的 FLOPs 是 $$O(s^2 d)$$——算术强度只有 $$O(d)$$，对 $$d_{head} = 128$$ 来说不到 ridge point 的一半，何况还有 softmax 那一趟额外读写。

### 2. FlashAttention 的 IO 复杂度

FlashAttention（Dao 等 2022）的做法是不物化 $$S$$：把 $$K$$、$$V$$ 切成大小为 $$B_c$$ 行的块，$$Q$$ 切成 $$B_r$$ 行的块，一个 $$Q$$ 块对一个 $$K$$、$$V$$ 块的 $$B_r \times B_c$$ 局部 score 在 SRAM 里算完就丢，用 online softmax 维护每行的运行最大值与归一化因子，逐块累积输出 $$O$$。这里只推导它的 HBM 流量，不讲 kernel。

设 SRAM 容量为 $$M$$ 个元素。块的大小受 SRAM 限制：一个 $$K$$ 块加一个 $$V$$ 块要放得下，$$B_c \cdot d = \Theta(M)$$，即 $$B_c = \Theta(M / d)$$。外层循环遍历 $$K$$、$$V$$ 块，共 $$s / B_c = \Theta(s d / M)$$ 次；每次外层迭代读入一个 $$K$$、$$V$$ 块（累计只读一遍 $$K$$、$$V$$，$$O(sd)$$），然后内层遍历全部 $$Q$$ 块，读入 $$Q$$ 块与对应的 $$O$$ 块、更新后写回 $$O$$——每次外层迭代把 $$Q$$ 和 $$O$$ 整体过一遍，$$O(sd)$$。合计：

$$
\text{HBM accesses} = O(sd) + O\!\left(\frac{sd}{M}\right) \cdot O(sd) = O\!\left(\frac{s^2 d^2}{M}\right)
$$

对比标准实现的 $$O(sd + s^2)$$。$$d = 128$$，H100 每个 SM 的 shared memory 约 228 KB，按 BF16 算 $$M \approx 10^5$$ 个元素，$$d^2 / M \approx 0.16$$——流量比物化 $$S$$ 少一个数量级左右，且不再需要 $$O(s^2)$$ 的中间显存。FLOPs 不变（还是 $$4 s^2 d$$ 每 head，外加 online softmax 的少量重缩放），变的只是访存，算术强度从 $$O(d)$$ 提到 $$O(M / d)$$，在 $$M / d \approx 800$$ 的量级上超过了 ridge point，attention 从 memory-bound 变成 compute-bound。这个"块大小由 SRAM 决定、流量与 $$1/M$$ 成正比"的结论，是后面所有 attention kernel（FlashAttention-2/3、FlashInfer、FlashMLA）共享的出发点。

这个推导也解释了为什么 MLA 吸收后 576 的 head dim 需要专门的 kernel：$$B_c = \Theta(M / d)$$，$$d$$ 从 128 变成 576，同样的 SRAM 只能放下不到四分之一的 K、V 行，块变小、外层循环次数变多、$$Q$$ 和 $$O$$ 被重读的次数增加；而流量公式里的 $$d^2$$ 项直接放大 20 倍。FlashMLA 的应对是利用 K 与 V 共享存储（V 是 K 的前 512 维），只装载一份 576 维的数据，再在寄存器与 shared memory 之间重新分配空间——这些属于 kernel 实现，本篇不展开，但它们要解决的问题就是这个公式里的 $$d$$。

对 decode 这个公式退化成另一个形态：$$s_q = 1$$，$$Q$$ 只有一行，外层循环 $$sd / M$$ 次每次重读 $$Q$$ 和 $$O$$ 的代价可以忽略，流量就是 $$O(sd)$$——读一遍 KV cache，即第二章的结论。此时问题不在流量而在**并行度**：一条序列一个 query 只能启动一个线程块，填不满 132 个 SM。FlashDecoding 一类实现把 KV 沿序列维切成若干段并行计算局部 softmax，最后再合并归一化因子——本质是把 online softmax 的"分块可合并"性质用在了另一个维度上。这就是为什么 decode 的 attention kernel 与 prefill 的不是同一个。

### 3. 因果掩码与 sliding window

因果掩码让位置 $$t$$ 只 attend 到 $$j \le t$$。物化实现只是把上三角填 $$-\infty$$，FLOPs 一分不少；分块实现则可以直接**跳过**全在上三角的块，attention 的 FLOPs 与流量近似减半：

$$
\sum_{t=1}^{s} t \approx \frac{s^2}{2}
$$

两种 mask 在 score 矩阵上的形状，以及分块实现能跳过哪些块：

![因果掩码与 sliding window 在 score 矩阵上的形状](/img/in-post/attention-variants-causal-sliding-window.svg)

- 因果：上三角 3 块整块跳过、对角 3 块半算、下三角 3 块全算，合计约 $$s^2/2$$；
- sliding window：每行最多 $$w$$ 个要算，$$O(s \cdot w)$$，cache 只需保留最近 $$w$$ 个 token。

[《前向的算量与访存量》的「prefill」一节](/transformer-flops-bytes-and-roofline.html#3-prefill8k-约-024027-s128k-约-11-s)的 prefill 数字用到了这一点：Llama-3-8B 8K prefill 不利用掩码约 158 TFLOP，利用后约 140 TFLOP；128K 时 attention 项按 $$s^2/2$$ 计约 4.5 PFLOP，若不利用则是 9 PFLOP，比权重项的 2 PFLOP 多得多。128K 以上的 prefill，causal skip 不是优化，是必需。

上图的滑窗掩码把每行的可见位置限制到最近 $$w$$ 个；要真正减少 FLOPs，kernel 必须跳过窗口外的块，而不只是填负无穷。窗口截断的质量代价、缓存驱逐、全局 / 局部交错和 attention sink 统一放在[《长上下文的成本与结构手段》的「缩短成本的结构手段」一章](/long-context-cost-and-structural-remedies.html#三缩短成本的结构手段)。

## 七、KV cache 的工程变量

公式 $$\text{bytes/token} = 2 L n_{kv} d_{head} \cdot \text{bytes/elem}$$ 给的是每 token 的下界。推理引擎实际占用与之的差别来自三件事。

### 1. 分页：碎片率

早期实现按每条序列的最大长度预分配连续 KV 显存，一条 8K 上限、实际只用 500 token 的请求浪费 94%。PagedAttention（Kwon 等 2023，vLLM）把每条序列的 KV 切成固定大小的 block（vLLM 从 v0.34.0 起默认 64 个 token，下图为了好画取 16），按需分配，逻辑块到物理块的映射表由 kernel 在读 KV 时查。

下图是两条请求的块表。A、B 的前 32 个 token 是同一段 system prompt，各自的块表前两项指向同一批物理块（下一节的 prefix 共享），后面的块各用各的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：分页后的 KV cache：两条序列的块表指向物理块池，相同前缀共用同一批块
flowchart LR
    A0["<b>序列 A 的块表 #91;0#93;</b><br/>token 0–15"]
    A1["<b>序列 A 的块表 #91;1#93;</b><br/>token 16–31"]
    A2["<b>序列 A 的块表 #91;2#93;</b><br/>token 32–47"]
    B0["<b>序列 B 的块表 #91;0#93;</b><br/>token 0–15"]
    B1["<b>序列 B 的块表 #91;1#93;</b><br/>token 16–31"]
    B2["<b>序列 B 的块表 #91;2#93;</b><br/>token 32–36"]
    P7["<b>物理块 7</b><br/>system prompt 前 16 个 token 的 KV，引用计数 2"]
    P3["<b>物理块 3</b><br/>system prompt 后 16 个 token 的 KV，引用计数 2"]
    P9["<b>物理块 9</b><br/>A 自己的 16 个 token，已写满"]
    P4["<b>物理块 4</b><br/>B 自己的 5 个 token，未写满"]
    A0 --> P7
    B0 --> P7
    A1 --> P3
    B1 --> P3
    A2 --> P9
    B2 --> P4
```

分页对上面公式的影响只有一项：**内部碎片率**。每条序列只有最后一个 block 不满，平均浪费半个 block；Llama-3-8B、block 64 时约 $$32 \times 128 \text{ KiB} = 4$$ MiB 每序列，相对于一条 8K 序列 1 GiB 的 KV 是 0.4%，可以忽略。每 token 的字节数不变，变的是"能用上的比例"从几成提到接近 100%，第二章算的"约 52 万 token"这个容量才真的能被填满。

### 2. prefix 共享

同一个 system prompt、同一段 few-shot 示例、同一份文档被多条请求共用时，它们的 KV 在数值上完全相同（causal 模型的 KV 只依赖前缀）。分页之后，共享只是让多条序列的映射表指向同一批物理块，加引用计数即可。$$n$$ 条请求共享 $$p$$ 个 token 的前缀，省下 $$(n - 1) \cdot p \cdot \text{bytes/token}$$ 的显存和对应的 prefill 算量。例：16 条请求共用 4,096 token 的工具描述、各自再有 512 token，不共享要存 $$16 \times 4608 = 73728$$ 个 token 的 KV，共享后是 $$4096 + 16 \times 512 = 12288$$ 个，少 6 倍；按 Llama-3-8B 的 128 KiB/token 是 9 GiB 对 1.5 GiB。对 Agent 类负载（几千 token 的工具描述 + 短 query），命中率通常很高，这是 KV cache 容量的一个乘数，而不是加数。

### 3. 量化：字节数减半

KV cache 公式还留有一个与结构正交的变量 `bytes/elem`：从 BF16 的 2 字节降到 FP8 / INT8 的 1 字节，数据部分减半，另加 scale 等元数据。这里只把它当容量因子；K / V 按什么粒度量化、误差多大、kernel 怎样配合，属于推理侧的压缩方法，本系列不展开。

2026 年的模型把这个变量从部署时的选择变成了结构的一部分：DeepSeek-V4 训练和发布时 KV 就是 FP8（RoPE 的 64 维保留 BF16），DeepSeek-V4.1-Flash 进一步用 4 位浮点存全局 KV，并在训练时做量化感知（[第五章](#五沿序列方向压缩deepseek-v4-的-csa-与-hca)）。

### 4. 三个因子怎么叠加

把这一章与前面合起来，一台机器"能放多少 token 的 KV"由下面几个乘子决定：

$$
\text{tokens} = \frac{\text{显存预算}}{2 L n_{kv} d_{head} \cdot \text{bytes/elem}} \times \frac{1}{1 + \text{碎片率}} \times \text{prefix 复用倍数}
$$

| 因子 | 改公式里的哪一项 | 什么时候定 | 量级（本文的例子） |
|---|---|---|---|
| 结构：GQA 的 $$n_{kv}$$、MLA 的 $$d_c + d_h^R$$ | 每层每 token 的元素个数 | 训练前 | Llama-3-8B：8,192 → 2,048，4 倍<br/>DeepSeek-V3：32,768 → 576，57 倍 |
| 结构：沿序列压缩的 $$m$$ | 每层每 token 的条数 | 训练前 | DeepSeek-V4：CSA 层 1/4 条，HCA 层 1/128 条 |
| 量化 | bytes/elem | 部署时；DeepSeek-V4 起也可以在训练前定 | BF16 → FP8：2 → 1，2 倍 |
| 分页 | 碎片率 | 推理引擎实现 | 按 8K 上限预分配、实际 500 token：浪费 94%<br/>分页后：每序列平均浪费半个 block（8 个 token） |
| prefix 共享 | 复用倍数 | 由负载决定 | 16 条请求共用 4,096 token 前缀、各自 512 token：6 倍 |

Table: 决定 KV 容量的因子：各改公式里的哪一项、何时确定、量级

这些乘子彼此独立，可以同时用：一个 MLA + FP8 KV + 分页 + prefix 缓存的服务栈，相对 MHA + BF16 + 预分配的朴素实现，KV 容量的差距可以有两到三个数量级。其中只有结构必须在训练前决定，其余三个都是推理侧的选择——这也是为什么 KV cache 是推理系统里优化空间最大的一块。

## 八、实践：给 llm_cost.py 加上 KV cache

本篇在贯穿脚本里新增 `attn_type` 字段（`"mha" | "gqa" | "mqa" | "mla"`）、MLA 用到的 `kv_lora_rank`（$$d_c$$）与 `qk_rope_head_dim`（$$d_h^R$$）字段，以及 `n_params`（总参数量，取 [《从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html) 与 [《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html) 的结果，用来估权重显存）。新增三个函数：`kv_bytes_per_token`、`decode_attn_intensity`、`max_concurrency`。

```python title="llm_cost.py：kv_bytes_per_token、decode_attn_intensity、max_concurrency"
from dataclasses import dataclass

@dataclass
class ModelConfig:
    name: str
    hidden: int
    layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab: int
    tie_embeddings: bool = False
    attn_type: str = "gqa"        # "mha" | "gqa" | "mqa" | "mla"
    kv_lora_rank: int = 0         # MLA: d_c
    qk_rope_head_dim: int = 0     # MLA: d_h^R
    n_params: float = 0.0         # 总参数量（含 embedding / lm_head）

LLAMA3_8B = ModelConfig("Llama-3-8B", 4096, 32, 32, 8, 128, 14336, 128256,
                        attn_type="gqa", n_params=8.03e9)
LLAMA3_70B = ModelConfig("Llama-3-70B", 8192, 80, 64, 8, 128, 28672, 128256,
                         attn_type="gqa", n_params=70.55e9)
DEEPSEEK_V3 = ModelConfig("DeepSeek-V3", 7168, 61, 128, 128, 128, 18432, 129280,
                          attn_type="mla", kv_lora_rank=512, qk_rope_head_dim=64,
                          n_params=671e9)

@dataclass
class GPU:
    name: str
    hbm_bytes: float
    bandwidth: float   # bytes/s
    bf16_flops: float  # FLOP/s

H100 = GPU("H100 SXM", 80e9, 3.35e12, 989e12)
A100 = GPU("A100 80GB", 80e9, 2.0e12, 312e12)

KIB, MIB, GIB = 1024, 1024 ** 2, 1024 ** 3


def kv_elems_per_token_per_layer(cfg: ModelConfig) -> int:
    """每层每 token 需要缓存的元素个数（与 dtype 无关）。"""
    if cfg.attn_type == "mha":
        return 2 * cfg.n_heads * cfg.head_dim
    if cfg.attn_type == "gqa":
        return 2 * cfg.n_kv_heads * cfg.head_dim
    if cfg.attn_type == "mqa":
        return 2 * 1 * cfg.head_dim
    if cfg.attn_type == "mla":
        # 只缓存 c_KV（d_c 维）与解耦的 RoPE key k^R（d_h^R 维），所有 head 共享
        return cfg.kv_lora_rank + cfg.qk_rope_head_dim
    raise ValueError(cfg.attn_type)


def kv_bytes_per_token(cfg: ModelConfig, dtype_bytes: int = 2) -> int:
    return cfg.layers * kv_elems_per_token_per_layer(cfg) * dtype_bytes


def kv_bytes(cfg: ModelConfig, ctx: int, dtype_bytes: int = 2) -> int:
    return kv_bytes_per_token(cfg, dtype_bytes) * ctx


def decode_attn_intensity(cfg: ModelConfig, dtype_bytes: int = 2) -> float:
    """decode 时 attention 对 KV cache 的算术强度（FLOP/byte）。
    每个 cached token：每个 query head 对 K 做一次点积、对 V 做一次加权和，每维 2 FLOPs。"""
    if cfg.attn_type == "mla":
        k_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim   # 吸收后 K 维 576
        v_dim = cfg.kv_lora_rank                          # 吸收后 V 维 512
        flops = cfg.n_heads * 2 * (k_dim + v_dim)
    else:
        flops = cfg.n_heads * 2 * (cfg.head_dim + cfg.head_dim)
    return flops / (kv_elems_per_token_per_layer(cfg) * dtype_bytes)


def weight_bytes(cfg: ModelConfig, weight_dtype_bytes: int = 2) -> float:
    return cfg.n_params * weight_dtype_bytes


def max_concurrency(cfg: ModelConfig, gpu: GPU, ctx: int, dtype_bytes: int = 2,
                    n_gpus: int = 1, weight_dtype_bytes: int = 2,
                    reserve_frac: float = 0.0) -> int:
    """给定显存预算，能同时驻留多少条上下文为 ctx 的序列。
    只算权重 + KV cache，忽略激活、碎片与框架开销；多卡按权重与 KV 均匀切分估算。"""
    budget = gpu.hbm_bytes * n_gpus * (1 - reserve_frac) - weight_bytes(cfg, weight_dtype_bytes)
    if budget <= 0:
        return 0
    return int(budget // kv_bytes(cfg, ctx, dtype_bytes))


if __name__ == "__main__":
    print(f"{'model':<14}{'attn':<6}{'KV B/token':>12}{'KiB/token':>11}"
          f"{'128K ctx':>11}{'FLOP/byte':>11}")
    for cfg in (LLAMA3_8B, LLAMA3_70B, DEEPSEEK_V3):
        b = kv_bytes_per_token(cfg)
        print(f"{cfg.name:<14}{cfg.attn_type:<6}{b:>12}{b / KIB:>11.1f}"
              f"{kv_bytes(cfg, 131072) / GIB:>9.1f} G{decode_attn_intensity(cfg):>11.0f}")

    mha8b = ModelConfig(**{**LLAMA3_8B.__dict__, "attn_type": "mha"})
    mhav3 = ModelConfig(**{**DEEPSEEK_V3.__dict__, "attn_type": "mha"})
    print(f"\nLlama-3-8B as MHA : {kv_bytes_per_token(mha8b) / KIB:.0f} KiB/token")
    print(f"DeepSeek-V3 as MHA: {kv_bytes_per_token(mhav3) / MIB:.2f} MiB/token, "
          f"ratio = {kv_bytes_per_token(mhav3) / kv_bytes_per_token(DEEPSEEK_V3):.1f}x")

    print("\nmax concurrency on H100 (weights + KV only, BF16 KV):")
    plans = [(LLAMA3_8B, 1, 2), (LLAMA3_70B, 8, 2), (DEEPSEEK_V3, 16, 1)]
    ctxs = [4096, 8192, 32768, 131072]
    print(f"{'model':<14}{'GPUs':>5}{'weights':>9}" + "".join(f"{c // 1024:>7}K" for c in ctxs))
    for cfg, n, wb in plans:
        row = f"{cfg.name:<14}{n:>5}{weight_bytes(cfg, wb) / 1e9:>7.0f}GB"
        for c in ctxs:
            row += f"{max_concurrency(cfg, H100, c, 2, n, wb):>8}"
        print(row)

    print("\nsame, with FP8 KV cache:")
    for cfg, n, wb in plans:
        row = f"{cfg.name:<14}{n:>5}{weight_bytes(cfg, wb) / 1e9:>7.0f}GB"
        for c in ctxs:
            row += f"{max_concurrency(cfg, H100, c, 1, n, wb):>8}"
        print(row)
```

运行输出：

```text title="三个模型的 KV cache 与算术强度输出"
model         attn    KV B/token  KiB/token   128K ctx  FLOP/byte
Llama-3-8B    gqa         131072      128.0     16.0 G          4
Llama-3-70B   gqa         327680      320.0     40.0 G          8
DeepSeek-V3   mla          70272       68.6      8.6 G        242

Llama-3-8B as MHA : 512 KiB/token
DeepSeek-V3 as MHA: 3.81 MiB/token, ratio = 56.9x

max concurrency on H100 (weights + KV only, BF16 KV):
model          GPUs  weights      4K      8K     32K    128K
Llama-3-8B        1     16GB     119      59      14       3
Llama-3-70B       8    141GB     371     185      46      11
DeepSeek-V3      16    671GB    2115    1057     264      66

same, with FP8 KV cache:
Llama-3-8B        1     16GB     238     119      29       7
Llama-3-70B       8    141GB     743     371      92      23
DeepSeek-V3      16    671GB    4231    2115     528     132
```

**说明**：

- 并发数是**只算权重与 KV cache 的上界**。实际引擎还要留激活（prefill 一个 chunk 的中间张量）、CUDA graph、框架自身的显存，可以用 `reserve_frac` 模拟。vLLM 用 `gpu_memory_utilization` 控制留多少；v0.35.0 里不设它时，CUDA 与 ROCm 上按实测占用把剩下的显存都给 KV cache，其他情况取 0.92，即留 8%；
- Llama-3-8B 在一张 H100 上 128K 上下文只能放 3 条序列，这就是"长上下文 = 低并发"的定量版本；8K 上下文 59 条对应第二章"64 条 8K 序列"的估算（差别来自 16.06 GB 权重与 64 GiB 预算的取整）；
- DeepSeek-V3 的 FP8 权重 671 GB 放不进 8 张 H100（640 GB），表里用了 16 卡；即便如此每卡分到的 KV 预算只有约 38 GB，但因为每 token 只有 68.6 KiB，128K 上下文仍能放 66 条——这就是 MLA 对服务成本的意义。注意这一行假设 KV 在 16 卡间**完美分片**、权重均匀切分，是容量上界；真实部署（DeepSeek-V3 技术报告 3.4 节：attention TP4 × DP、专家 EP（expert parallel，专家并行）、冗余专家）里每卡的权重与 KV 预算都不同，并发要按实际布局重算，见[《MoE 的路由、激活参数量与通信形态》的「大规模 EP 的动机」一节](/moe-compute-and-communication.html#4-大规模-ep-的动机)；
- FP8 KV 让每一格翻倍，且不改变模型结构，是所有优化中性价比最高的一项——前提是质量可接受。

[《长上下文的成本与结构手段》的「实践」一章](/long-context-cost-and-structural-remedies.html#六实践llm_costpy-上下文长度扫描)给 `kv_bytes` 加上上下文长度扫描，看 KV、prefill 与中间量各随 $$s$$ 怎么涨。

## 九、本文小结

本篇从 KV cache 公式出发推了四种 attention 结构：

- KV cache 存在的理由是 causal 模型的 K、V 一旦算出就不再变化；不缓存则每步都是一次 $$O(t^2)$$ 的 prefill。缓存的代价是 $$2 L n_{kv} d_{head} \cdot \text{bytes/elem}$$ 每 token 的显存，以及 decode 每步把它全读一遍的 HBM 流量；
- MQA 与 GQA 直接减少 $$n_{kv}$$：GQA 的 $$g = n_h / n_{kv}$$ 同时缩小 KV 字节数 $$g$$ 倍、提高 decode attention 算术强度到 $$g$$ FLOP/byte；可以从 MHA checkpoint 均值池化后 uptrain 得到；
- MLA 把 K、V 压成 512 维 latent 加 64 维解耦 RoPE key，每 token 每层 576 个数；RoPE 必须解耦是因为位置相关的旋转矩阵不能被吸进与位置无关的升维矩阵；矩阵吸收后 decode 等价于 128 头共享一个 576/512 维 KV 头的 MQA，强度约 242 FLOP/byte，但 attention 核心 FLOPs 约 3.4 倍，所以 prefill 走非吸收路径；
- DeepSeek-V4 改的是条数而不是宽度：K 与 V 共用一条 512 维向量（576 字节），CSA 层每 4 个 token 留一条并用 DSA 选 top-k，HCA 层每 128 个 token 留一条，每层另留最近 128 个 token 的未压缩 KV；V4-Pro 每 token 约 4.85 KiB，是 DeepSeek-V3 的 1/14。DeepSeek-V4.1-Flash 再加因果 encoder-decoder、跨层共用和 4 位浮点，全局 KV 每 token 890 字节；
- 标准 attention 物化的 $$S$$ 在 8K、32 头时每层 4 GiB；FlashAttention 分块后 HBM 流量为 $$O(s^2 d^2 / M)$$；因果掩码让 prefill attention 减半，sliding window 让它线性；
- 分页只影响碎片率，prefix 共享是容量的乘数，FP8/INT8 KV 让字节数减半。

本篇算出的数字：

|  | Llama-3-8B | Llama-3-70B | DeepSeek-V3 |
|---|---|---|---|
| attention 结构 | GQA (g=4) | GQA (g=8) | MLA |
| n_h / n_kv | 32 / 8 | 64 / 8 | 128 / latent |
| 每层每 token 缓存元素数 | 2×8×128=2048 | 2048 | 512+64=576 |
| KV bytes/token (BF16) | 128 KiB | 320 KiB | 68.6 KiB |
| 若为 MHA | 512 KiB | 2.5 MiB | 3.81 MiB |
| 压缩比（vs MHA） | 4× | 8× | 57× |
| KV @ 128K 上下文 (BF16) | 16 GiB | 40 GiB | 8.6 GiB |
| KV @ 128K 上下文 (FP8) | 8 GiB | 20 GiB | 4.3 GiB |
| decode attention 强度 | 4 FLOP/byte | 8 FLOP/byte | 242 FLOP/byte |
| 8K×batch 64 每步 KV 读取 | 64 GiB | 160 GiB | 34 GiB |
| H100 放下权重后 KV 容量 | ~52 万 token | —（需多卡） | —（需多卡） |
| 最大并发 @8K（BF16 KV） | 59 (1×H100) | 185 (8×H100) | 1057 (16×H100) |
| 最大并发 @128K（BF16 KV） | 3 (1×H100) | 11 (8×H100) | 66 (16×H100) |

Table: 本篇算出的数字：三个模型的 KV cache 与并发容量

MLA 的 K、V 之所以能压成 576 个数，前提是 RoPE 被单独拿了出来——RoPE 本身的频率、波长与外推代价在[《位置编码与外推》](/positional-encoding-and-long-context.html)。本篇的 KV cache 公式里只有一个变量随请求变化：上下文长度 $$s$$。[《长上下文的成本与结构手段》](/long-context-cost-and-structural-remedies.html)沿着 $$s$$ 往上走：KV、prefill 与中间量各涨成什么函数，sliding window、全局/局部交错、attention sink 与稀疏 attention 又把它们改成了什么。

配套代码：[`transformer-and-llm/llm_cost_03_attention_kv.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/transformer-and-llm/llm_cost_03_attention_kv.py)。

## 十、自测

1. Llama-3-70B：$$L = 80$$、$$n_{kv} = 8$$、$$d_{head} = 128$$、BF16。每 token 的 KV cache 多少？一条 32K 上下文的请求多少？

   <details markdown="1"><summary>答案</summary>

   $$2 \times 80 \times 8 \times 128 \times 2 = 320$$ KiB；32K 时 $$320 \times 32768 = 10$$ GiB。

   </details>

2. 如果 Llama-3-8B 不用 GQA 而用 MHA（$$n_{kv} = 32$$），KV cache 每 token 多少？decode 时 attention 读 KV 的算术强度是多少？

   <details markdown="1"><summary>答案</summary>

   512 KiB，4 倍；强度从 $$g = 4$$ 掉到 1 FLOP/字节——每读一个 K/V 元素只用一次。

   </details>

3. 为什么 causal 模型可以缓存 K、V，而不用缓存 Q？不缓存的话每步的复杂度是多少？

   <details markdown="1"><summary>答案</summary>

   因果掩码下前面 token 的 K、V 不依赖后面的 token，算出来就不再变；Q 只有当前 token 的那一行、用一次就丢。不缓存则每步重算全部前缀，是一次 $$O(t^2)$$ 的 prefill，总生成 $$O(T^3)$$。

   </details>

4. MLA 里为什么 RoPE 要单独拆成 64 维、而不能直接对压缩后的 latent 做旋转？

   <details markdown="1"><summary>答案</summary>

   吸收技巧要把 $$W_{UK}$$ 吸进 $$W_Q$$，需要 $$q^T (W_{UK} c)$$ 里的矩阵与位置无关；RoPE 的旋转矩阵 $$R_m$$ 依赖位置，夹在中间就吸不进去。所以另开 64 维带 RoPE 的 key，与 512 维不带位置的 latent 拼接。

   </details>

5. 标准 attention 在 8K 序列、32 头下物化的 $$S = QK^T$$ 每层多大（BF16）？FlashAttention 靠什么不物化它？

   <details markdown="1"><summary>答案</summary>

   $$32 \times 8192^2 \times 2 = 4$$ GiB；分块计算加 online softmax（减最大值的重缩放），每块的 $$S$$ 只存在于 SRAM，HBM 流量降到 $$O(s^2 d^2 / M)$$。

   </details>

6. DeepSeek-V4-Pro 有 30 层 CSA（4 个 token 一条）和 31 层 HCA（128 个 token 一条），一条 576 字节，CSA 层每条另配 68 字节的索引键（128 维、4 位浮点）。每 token 的 KV 约多少？1M 上下文多少？是 DeepSeek-V3 的几分之一？

   <details markdown="1"><summary>答案</summary>

   CSA 层每 token $$(576 + 68) / 4 = 161$$ B，HCA 层 $$576 / 128 = 4.5$$ B，合计 $$30 \times 161 + 31 \times 4.5 = 4969.5$$ B，约 4.85 KiB；1M 上下文约 4.85 GiB。DeepSeek-V3 是 68.6 KiB，约 14 倍。见[第五章第 4 节](#4-与-gqamla-放在同一把尺子上)。

   </details>

[^q0]: KV cache 每 token 的字节数是 $$2 L n_{kv} d_{head} \times$$ bytes/elem，与 head 总数 $$n_h$$ 无关。Llama-3-8B 是 $$2 \times 32 \times 8 \times 128 \times 2 = 128$$ KiB；DeepSeek-V3 的 MLA 不存 K、V，而是存一个 512 维的压缩 latent 加 64 维解耦 RoPE key，每 token 每层 576 个数、61 层、BF16 两字节，约 68.6 KiB（FP8 存 KV 则 34.3 KiB）——128 个头在 decode 时共享同一个 latent。GQA 是另一条路：把 $$n_{kv}$$ 从 32 降到 8，KV 缩 4 倍。详见[第三章](#三mqa-与-gqa直接减少-kv-head)、[第四章](#四mla把-kv-压成一个-latent)。
[^q1]: MLA 的 K、V 要从 latent 升维恢复，算量比 GQA 大：把升维矩阵吸收进 $$W_Q$$、$$W_O$$ 后 decode 等价于 128 头共享一个 576/512 维 KV 头的 MQA，attention 核心 FLOPs 是同一 MLA 非吸收路径的约 3.4 倍（320 → 1088 每 token 每 cached token），所以 prefill 走非吸收路径、decode 走吸收路径；RoPE 必须解耦成单独的 64 维，因为位置相关的旋转不能被吸进与位置无关的矩阵。用算力换字节，在 memory-bound 的 decode 上划得来。详见[第四章](#四mla把-kv-压成一个-latent)。
[^q2]: 从条数上省。GQA、MLA 压的是每条 KV 的宽度，每个 token 每层仍有一条；DeepSeek-V4 让若干个 token 合成一条：CSA 层每 4 个 token 一条、再用索引器选 top-k，HCA 层每 128 个 token 一条，K 与 V 共用同一条 512 维向量（576 字节），每层另留最近 128 个 token 的未压缩 KV。V4-Pro 每 token 约 4.85 KiB，是 DeepSeek-V3 的 1/14；代价是远处的原文只剩加权和，报告的检索评测在 128K 之后可见下降。详见[第五章](#五沿序列方向压缩deepseek-v4-的-csa-与-hca)。
