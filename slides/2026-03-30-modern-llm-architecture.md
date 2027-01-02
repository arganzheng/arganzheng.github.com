---
layout: slides
title: "现代 LLM 结构：从 GPT-2 到今天的演进"
subtitle: "系列精华 · 十篇正文，按 ↓ 看结构改动与成本"
permalink: /slides/modern-llm-architecture.html
series: modern-llm-architecture
date: 2026-03-30 23:30:00 +0800
updated: 2026-12-08
author: arganzheng
description: "《现代 LLM 结构：从 GPT-2 到今天的演进》系列的分享用幻灯片：结构演进路线图、五处改动与参数量、Roofline、位置编码、KV cache、长上下文、MoE、MTP、投机解码、多模态与浮点格式。"
theme: white
transition: slide
---

## 总览 · 从 GPT-2 到今天的 LLM

> 从熟悉的 Transformer 主干出发，读配置、数参数，再用算量、访存和 Roofline 理解现代 LLM 的结构改动与代价。

- 前置：[Transformer 原理与实现：从论文到手搓 GPT-2](/transformer-and-llm-structure-implementation-and-evolution.html)
- 正文：十篇，从 GPT-2 与 Llama 的结构差异到浮点格式与混合精度
- 共同实践线：`llm_cost.py`，把模型配置和硬件参数换算成成本表
- 2025–2026 年的改动各以首个引入它的模型为例，放在所属的那一篇

<!-- v -->

### 2026 年的六处结构改动

| 改动 | 首个引入的模型 | 动了哪一笔成本 |
|---|---|---|
| 沿序列方向压缩 KV | DeepSeek-V4：CSA / HCA | KV / token 68.6 → 4.85 KiB |
| 混合架构成默认，留下的层换成稀疏 | Qwen3.5；GLM-5.3-Flash | 少数层的 KV 随上下文增长 |
| 4 位浮点 | gpt-oss；Nemotron 3 Super | 每个数约 0.53 字节 |
| 哈希路由、LatentMoE | DeepSeek-V4；Nemotron 3 Super | 专家权重与分发字节变窄 |
| 4 条残差流、n-gram 查表 | DeepSeek-V4；V4.1-Flash | 层间激活 4d；196B 参数只占存储 |
| 因果 encoder-decoder | DeepSeek-V4.1-Flash | prefill 激活 8B、decode 16B |

<aside class="notes" markdown="1">
各行分别在 04、05、10、06、01、04 展开。长上下文除了位置与成本，还有第三件事：装得下之后效果还剩多少。DeepSeek-V4 标称 1M，报告里 MRCR 检索任务 128K 以内稳定、之后下降。
</aside>

---

## 01 · 从 GPT-2 到 Llama：五处改动与参数量

**五处槽位改动逐项数出 Llama-3-8B 的 8,030,261,248 参数**

$$
N = L\big[d(2d + 2d_{kv}) + 3d \cdot d_{ff} + 2d\big] + 2Vd + d
$$

| Llama-3-8B | 每层 | × 32 层 | 占比 |
|---|---|---|---|
| attention（Q、O 各 d²，K、V 各 d·d_kv） | 41.94M | 1.34B | 17% |
| SwiGLU 三矩阵 3 × 4096 × 14336 | 176.16M | 5.64B | **70%** |
| embedding + lm_head（不共享）| — | 2 × 525.3M | 13% |

<aside class="notes" markdown="1">
原文 /gpt2-to-llama-five-changes-and-parameter-count.html；完整路线图见 /llm-architecture-evolution-roadmap-from-gpt2.html。
结论原文：沿着 GPT-2 的槽位比较现代模型，配置中的五处关键改动解释了 Llama 的结构选择；逐项计数得到 Llama-3-8B 的 **8,030,261,248** 个参数。
表里的占比是对总参数；只看层内，FFN 占 80.8%（70B 是 82.4%）。词表占比 8B 13%、70B 3%，tied 的 Qwen2.5-0.5B 约 28%。Norm 每 token 约 12 KFLOPs，比一层 GEMM 的 436 MFLOPs 少四个多数量级（约 3.5 万倍）。DeepSeek-V3 所有层约 669B、总 671B。
</aside>


<!-- v -->

### GPT-2 与 Llama：五处改动落在哪

| 部件 | GPT-2 small | Llama-3-8B |
|---|---|---|
| ② 位置 | 输入处加 `wpe` 表 | 每层 attention 里旋转 Q、K（RoPE） |
| ① 归一化 | LayerNorm（γ、β） | RMSNorm（只有 γ） |
| ④ K、V | MHA，12 个头各一份 | GQA，32 个 Q 头共用 8 组 |
| ③ FFN | 两个矩阵，GELU | SwiGLU 三个矩阵 |
| ⑤ bias | 有 | 全部去掉 |

<aside class="notes" markdown="1">
原文 /gpt2-to-llama-five-changes-and-parameter-count.html 第二章开头的结构对照图。骨架相同（pre-norm，归一化 → attention → 残差 → 归一化 → FFN → 残差）；最容易混的是位置：GPT-2 在输入处加位置向量，Llama 的输入不带位置，Q、K 投影出来之后才按位置旋转，所以推理引擎里 `rotary_emb` 排在 `qkv_proj` 之后。
</aside>

<!-- v -->

### 2026 年多出的两个槽位

**残差流从 1 条变 4 条；按 n-gram 查表的参数。两者都不改一层自己的形状**

| 槽位 | 代表模型 | 动了哪一笔 |
|---|---|---|
| 4 条残差流（mHC） | DeepSeek-V4（2026-04） | 层间激活从 d 变 4d；参数与 KV 基本不变 |
| n-gram 查表（Engram） | DeepSeek-V4.1-Flash（2026-09） | 存储 +196B；每 token 只读 48 行 |

<aside class="notes" markdown="1">
原文 /gpt2-to-llama-five-changes-and-parameter-count.html 第三章第 4 节。mHC：X_{l+1} = B X_l + C F(A X_l)，B 的行和、列和都是 1。Engram：最近 2 / 3 / 4 个 token 的编号哈希成行号，8 个哈希头，每头约 1,600 万行 × 256 维；要读哪些行只由 token 编号决定，可以放主机内存预取。
</aside>

---

## 02 · 前向的算量与访存量：一条 Roofline

**decode 算术强度 ≈ B 远小于 ridge 295——就是 memory-bound**

![Llama-3-8B 各算子在 H100 Roofline 上的位置：decode 的权重 GEMM 在斜线段、prefill 在平台段、KV 读取强度恒为 g = 4](/img/in-post/transformer-flops-bytes-and-roofline-roofline.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /transformer-flops-bytes-and-roofline.html。T ≥ max(FLOPs / P_peak, Bytes / BW)；ridge H100 295、A100 156、FP8 590。算力增长快于带宽，同一模型同一 batch 在新一代 GPU 上更容易 memory-bound。
结论原文：每参数每 token 2 FLOPs；decode 每步把参与 GEMM 的约 15 GB 权重读一遍（驻留 16.06 GB）、**算术强度在数值上就等于 B**，ridge 是 989 / 3.35 ≈ **295**——这就是「decode 是 memory-bound」的全部含义。
</aside>

<!-- v -->

### 时间下界：访存时间与算力时间取大

![三种工作负载的访存时间与算力时间：较大者是时间下界](/img/in-post/transformer-flops-bytes-and-roofline-time-lower-bound.svg){: style="max-height: 400px"}

**decode 由访存定（B = 1：4.5 ms 对 0.015 ms），prefill 由算力定（8K：142 ms）**

<aside class="notes" markdown="1">
原文 /transformer-flops-bytes-and-roofline.html 的「时间下界」一章。对数时间轴上每种负载两个点：decode B = 1 访存 4.5 ms、算力 0.015 ms；decode B = 64、8K 上下文访存 25.3 ms、算力 1.25 ms；prefill 8K 访存约 6–9 ms、算力 142 ms。
</aside>

<!-- v -->

### 数字：8B 在一张 H100 上

| 量 | 数 |
|---|---|
| 每 token 权重 FLOPs | 2 × 7.5B = 15.0 G；attention 8K 4.3 G、128K 68.7 G |
| decode B = 1 | 读 15.0 GB / 3.35 TB/s = **4.5 ms**、约 220 token/s（按驻留的 16.06 GB 粗算 4.8 ms / 208）；算力时间 0.015 ms |
| 要 compute-bound | B ≈ 295，但 8K 下这些请求的 KV 要 295 GiB，剩 64 GB 放不下 |
| KV 读取强度 | 常数 g = 4，不随 B 摊薄；总强度趋于 18 → **单卡任何可行 batch 都 memory-bound** |
| 真正的约束 | B × s ≤ 52 万 token（按 64 GiB 粗算；每 token 128 KiB） |
| prefill 8K | 因果三角约 140 TFLOP；峰值 0.14–0.16 s 是物理下限，60% MFU 约 0.24–0.27 s |

<!-- v -->

### 训练一步里的激活显存：全部保存、FlashAttention、全量重算

![三种激活保存策略在训练一步里的显存涨落（缩小为 4 层）](/img/in-post/transformer-flops-bytes-and-roofline-activation-memory-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /transformer-flops-bytes-and-roofline.html 八.2，原文里这张图可以逐步播放。Llama-3-8B 形状、8K、micro-batch 1，缩小为 4 层：全部保存每层 11.06 GiB（34sbh 1.06 + 5as²b 10），峰值 44.25 GiB 在前向结束；FlashAttention 每层 1.06 GiB，峰值 4.25 GiB；全量重算每层只存 64 MiB 输入，反向第 4 层重做前向时峰值 3 × 64 MiB + 11.06 GiB = 11.25 GiB，4 次重算合计多一次前向 2N（6N → 8N）。真实 32 层：354 / 34 / 约 2 GiB（加一层后峰值 13 GiB）。
</aside>

<!-- v -->


### 要点

- 训练 6ND（激活重算 8ND）；激活 $$sbh(34 + 5as/h)$$，8K 时每层 11 GiB 其中 10 GiB 是 s² 项，32 层 354 GiB，超过四张 H100

<!-- v -->


### 常见误区

- 对 decode，「模型多大」的度量是字节不是 FLOPs：INT4（量化专题）FLOPs 不变，下界降到约 1.2 ms

---

## 03 · 位置编码与外推：RoPE 的波长

**不是装不下，是没见过——8K 训练时 14 对低频没转完一圈**

![PI、NTK-aware、YaRN 三种方法对 64 个维度对的缩放比：PI 水平线 4，NTK-aware 从 1 平滑升到 4，YaRN 高频不动、低频插值、中间过渡](/img/in-post/positional-encoding-and-long-context-rope-scaling.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /positional-encoding-and-long-context.html。λ_i = 2π · base^(2i/d_head)：base 10000、d_head 128 时从 6.28 到 5.4 万；base 500000 把最低频拉到 256 万，让 128K 可区分，但「见过」仍靠长序列训练（此时 i = 40 的波长约 2.3 万，8K 训练里只转过 0.36 圈）。RoPE 每层算量约 15 KFLOPs，可忽略。
结论原文：RoPE 把 $$d_{head}$$ 维向量看成 64 对复数，每对以自己的波长旋转；8K 训练时 **14 对低频维度没转完一圈**——推到 32K 出现从未见过的相位。**不是装不下，是没见过。**
</aside>


<!-- v -->

### 不加位置编码的层：Llama 4 的 NoPE 交错

**RoPE 层只在 8,192 token 的块内看，相对距离有上限；每 4 层 1 层不加位置编码、看全局**

| 层的类型 | 位置编码 | 看多远 | 占比 |
|---|---|---|---|
| RoPE 层 | RoPE | 所在的 8,192 token 块内 | 每 4 层里 3 层 |
| NoPE 层 | 不加 | 全部上下文 | 每 4 层里 1 层 |

<aside class="notes" markdown="1">
原文 /positional-encoding-and-long-context.html 第五章第 7 节。128K 时 attention 要算的条数约为全 RoPE 的 30%。之后：Kimi Linear、Solar Open 2 的 attention 层完全不加位置编码，顺序由线性 attention 层的递归状态提供。
</aside>

---

## 04 · Attention 变体与 KV cache：MHA、GQA、MQA、MLA

**KV 公式里没有 $$n_h$$——V3 128 头的 cache 比 8B 32 头还小**

| 模型 | 结构 | KV / token | 128K 上下文 | decode attention 强度 |
|---|---|---|---|---|
| 8B 若用 MHA | 32 KV 头 | 512 KiB | 64 GiB | 1 |
| Llama-3-8B | GQA，8 KV 头（g = 4） | **128 KiB** | 16 GiB | 4 |
| Llama-3-70B | GQA，8 KV 头（g = 8） | 320 KiB | 40 GiB | 8 |
| DeepSeek-V3 | MLA，512 + 64 维 latent | **68.6 KiB** | 8.6 GiB | **242** |
| V3 若用 MHA | 128 头 × 128 | 3.81 MiB | 477 GiB | 1 |

<aside class="notes" markdown="1">
原文 /attention-variants-and-kv-cache.html。判断 MLA 看 `kv_lora_rank`；`num_key_value_heads`: 128 不能套 GQA 公式。容量四乘子：结构定元素个数、量化定 bytes/elem、分页定碎片率、prefix 共享定复用倍数。
结论原文：KV cache 每 token = $$2\,L\,n_{kv}\,d_{head} \cdot$$ bytes/elem，公式里**没有 $$n_h$$**——V3 128 头 61 层的 KV（68.6 KiB）比 8B 32 头（128 KiB）还小。
</aside>

<!-- v -->

### 沿序列方向压缩：DeepSeek-V4 改的是条数

**K 与 V 共用一条 576 B 的向量，4 个或 128 个 token 才留一条；远处原文只剩加权和**

| 模型 | 结构 | KV / token | 1M 上下文 |
|---|---|---|---|
| DeepSeek-V3 | MLA，每 token 每层一条 | 68.6 KiB | 68.6 GiB（外推） |
| DeepSeek-V4-Pro | CSA 4 取 1 + HCA 128 取 1 | **4.85 KiB** | 4.85 GiB |
| DeepSeek-V4-Flash | 同上 | 3.39 KiB | 3.39 GiB |
| DeepSeek-V4.1-Flash | 再加 encoder-decoder、FP4 KV | 890 B（全局 KV） | 0.87 GiB |

<aside class="notes" markdown="1">
原文 /attention-variants-and-kv-cache.html 第五章。V4-Pro：30 层 CSA × (144 + 17) B + 31 层 HCA × 4.5 B = 4969.5 B；索引键是 4 位浮点。890 B 是 V4.1 论文给的数。一条 = 448 维 FP8 + 64 维 BF16（RoPE 维）= 576 B；每层另留最近 128 个 token 的未压缩 KV；报告的检索评测在 128K 后下降。
</aside>

<!-- v -->

### decode 一步：先写滑窗环形槽，再攒组合成压缩条目

![decode 时滑窗环形槽、CSA 与 HCA 压缩器逐 token 更新（缩小为滑窗 8、HCA 每 8 个一条）](/img/in-post/attention-variants-and-kv-cache-v4-decode-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /attention-variants-and-kv-cache.html 五.3，原文里这张图可以逐步播放。缩小示意：滑窗 8（真实 128）、CSA 每 4 个一条、HCA 每 8 个一条（真实 128）；prefill 0–7 后 decode 8–15。pos 写进滑窗槽 pos % 8，CSA 记在 kv_state 槽 4 + pos % 4；pos 11 时 (11 + 1) % 4 = 0，位置 4–7 的前半维与 8–11 的后半维拼成 8 行 softmax 合成条目 2，RoPE 用位置 8，再把本组挪到上一组；pos 15 合成 CSA 条目 3 与 HCA 条目 1。真实规模下位置 1000：CSA 250 条可选、HCA 7 条、滑窗 873–1000。源码 DeepSeek-V4-Flash inference/model.py（HF commit 60d8d707）。
</aside>

<!-- v -->

### MLA：进 cache 的两项

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "rankSpacing": 28, "nodeSpacing": 16}}}%%
flowchart TB
    H["hₜ（7168）"] --> DKV["W_DKV + W_KR<br/>7168 → 576"]
    DKV --> CKV["cᵏⱽₜ（512）<br/>进 cache"]
    DKV --> KR["kᴿₜ（64）+ RoPE<br/>128 head 共享，进 cache"]
    CKV --> UKV["W_UK / W_UV<br/>512 → 128 头 × 128"]
    UKV --> ATT["attention<br/>q · [kᶜ; kᴿ] / √192"]
    KR --> ATT
    H --> Q["W_DQ → W_UQ + W_QR<br/>qᶜ + qᴿ"] --> ATT
    ATT --> WO["W_O"]
    classDef cache fill:#fde68a,stroke:#b45309,stroke-width:2px,stroke-dasharray:5 3
    class CKV,KR cache
```

<!-- v -->


### 要点

- decode 吸收 $$W_{UK}$$/$$W_{UV}$$：等价 128 头共享 576 维 KV 头的 MQA，强度 242；FLOPs 3.4 倍，prefill 走非吸收

<!-- v -->

### 物化的 $$S = QK^\top$$ 有多大，FlashAttention 省了什么

- 8K 上下文、32 头：每层 $$s \times s$$ 的 logits **4 GiB**（BF16），写出 HBM 再读回
- FlashAttention：分块 + online softmax，从不物化 S，HBM 流量降到 $$O(s^2 d^2 / M)$$；算量不变
- 8B 单卡放下权重后剩约 64 GB：8K 最大并发 **59**、128K 只有 **3**，KV 定并发
- MLA 不是免费的：多算 3.4 倍 attention FLOPs、维护两条等价路径、专用 kernel、不能从 MHA checkpoint 直接转换

---

## 05 · 长上下文的成本与结构手段

**KV 线性定并发，prefill 的 attention 二次定 TTFT**

| | Llama-3-8B | Llama-3-70B |
|---|---|---|
| attention = 权重 FLOPs 的交叉点 | 约 28.6K | 约 53.8K |
| 128K 时 attention / 权重 FLOPs | 68.7 G / 15.0 G = **4.6 倍** | 344 G / 141 G |
| 128K prefill（60% MFU） | 6.5 PFLOP，约 **11 s** | 41 PFLOP，约 69 s |
| 128K 一条请求的 KV | 16 GiB | 40 GiB |

<aside class="notes" markdown="1">
原文 /long-context-cost-and-structural-remedies.html。结构手段分三类：降复杂度（稀疏 / 线性）、省 KV（MLA / GQA / 量化）、外推（位置编码改造）。
</aside>

<!-- v -->

### attention 项何时超过权重项

![每 token 算量随上下文长度的变化：权重项与 attention 项的交叉点](/img/in-post/long-context-cost-attention-vs-weights-crossover.svg){: style="max-height: 400px"}

**权重项是水平线，attention 项随 s 线性涨：8B 在约 28.6K 相交，70B 在约 53.8K**

<aside class="notes" markdown="1">
原文 /long-context-cost-and-structural-remedies.html 的「每 token 的 attention 算量与权重算量的交叉点」一节。8B：权重 15.0 GFLOPs，attention 128K 时 68.7；70B：权重 141，attention 128K 时 344。H100 放下 8B 权重后剩约 64 GB（59.5 GiB），8K 可放 59 个请求、128K 放 3 个。
</aside>

<!-- v -->

### 要点

- 滑窗使 KV / 单步 attention 为 $$O(W)$$，整段 prefill 为 $$O(sW)$$（Mistral $$W=4096$$）但丢信息；sink + 滑窗保留开头 4 个 token
- 交错局部 / 全局把系数变 $$1/k$$；MLA 减系数不减阶——两者正交可叠加
- 对 Infra：KV 定并发、二次项定 TTFT、chunked prefill 防一条 128K 请求独占 GPU 11 s

<!-- v -->

### StreamingLLM：每步按 cache 内序号重新旋转 K

![StreamingLLM：W = 6、sink 4 个，连续生成 t10003、t10004 的终态](/img/in-post/long-context-cost-and-structural-remedies-streamingllm-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /long-context-cost-and-structural-remedies.html 第三章第 3 节，原文里这张图可以逐步播放。W = 6、sink 4 个。cache 存未旋转的 K；每个 token：新 K 拼到末尾成 11 行，整份 K 按 arange(11) 重新乘 RoPE，query 用位置 10，算完保留前 4 行 + 后 6 行（切片拼接，不是环形覆盖）。t9998 的 RoPE 位置从 5 变成 4；sink 与新 token 的距离 10003 → 10，窗口内距离不变（t9997 仍是 6）。源码 mit-han-lab/streaming-llm 2e504260：modify_llama.py L91、L96、L102–103，kv_cache.py L40–64。
</aside>

<!-- v -->

### DSA：索引器打分，每个 query 只算 top-k 个 token

**KV 不减反增 11%，省的是算量（1/13）和访存（1/8）；索引器仍随 s 线性增长**

| 一层、生成一个 token（128K） | MLA（V3） | DSA（V3.2） |
|---|---|---|
| 每 token 的 KV（61 层） | 68.6 KiB | 76.3 KiB |
| FLOPs | 36.5 G | 2.72 G |
| 每步读的字节 | 151 MB | 19.1 MB |

<aside class="notes" markdown="1">
原文 /long-context-cost-and-structural-remedies.html 第三章第 5 节。DeepSeek-V3.2，2025 年 9 月实验版、12 月论文。索引器 64 头 × 128 维扫全部历史 token，主 attention 只算 top-2048；1M 时索引器成为大头。后续：V4 先压缩再选；GLM-5.2 每 4 层共用一个索引器。
</aside>

---

## Attention 的替代路线：固定状态与混合架构

- Full attention 为每个 token 保存 K/V，状态随序列长度 $$T$$ 线性增长；线性 attention 可把历史压进 $$d_k \times d_v$$ 的递归状态，SSM 则用 selective recurrence 更新状态
- Jamba、MiniMax-01、Qwen3-Next、Kimi Linear 在 full attention 与线性 / SSM 层之间做不同折中；Qwen3.5（2026-02）起全系默认 3 : 1；2026 年下半年留下的 attention 层换成稀疏 attention；MiniMax-M2 官方说明选择 full attention
- Qwen3-Next 配置：48 层中每 4 层 1 层 full attention，即 12 层 full + 36 层线性；BF16 矩阵状态估算 36 MiB
- 128K：混合结构约 3.04 GiB（KV + 矩阵状态），全 48 层 attention 对照为 12 GiB；1M 外推分别约 24.04 GiB / 96 GiB，配置最大位置为 262,144
- 来源：[Qwen3-Next 配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json)、[Jamba](https://arxiv.org/html/2403.19887)、[MiniMax-M1](https://arxiv.org/html/2506.13585)、[MiniMax-M2 说明](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model)、[Kimi Linear](https://arxiv.org/html/2510.26692)

<!-- v -->

### 线性 attention 的三种算法：递归、并行、分块

![线性注意力的递归、并行、分块三种形式](/img/in-post/long-context-cost-linear-attention-three-forms.svg){: style="max-height: 400px"}

**decode 用递归，prefill 用分块：128K、块长 64 时串行 2,048 步，不是 131,072 步。**

<aside class="notes" markdown="1">
原文：[/long-context-cost-and-structural-remedies.html#4-同一个算式的三种算法递归并行分块](/long-context-cost-and-structural-remedies.html#4-同一个算式的三种算法递归并行分块)。同一组 4 个 token（k、q 二维，v 标量）：递归形式 4 步串行，状态 (0,0) → (7,4)，输出 2、5、4、11；并行形式是下三角矩阵 tril(QKᵀ) 乘 V，一次矩阵乘但中间量 T × T，等于去掉 softmax 的 full attention；分块形式块内算小三角，块 2 对块 1 的依赖只读块 1 末的状态 (2,3)。每 token 算量：递归 O(d_k d_v)，分块 O(C(d_k + d_v) + d_k d_v)，都与序列长度无关。delta rule 的分块在块内多算一个 KKᵀ 下三角、多解一次 C × C 的三角方程组。Qwen3-Next 的 prefill 二次项只剩 12 层 full attention，系数是全层 attention 对照的 1/4。
</aside>

<!-- v -->

### 递归与分块：同一组 4 个 token 逐步算

![线性 attention：递归形式与分块形式（C = 2）的终态](/img/in-post/long-context-cost-and-structural-remedies-linear-recurrent-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /long-context-cost-and-structural-remedies.html 第四章第 3 节，原文里这张图可以逐步播放。递归：S 依次 (2,0)、(2,3)、(3,4)、(7,4)，输出 2、5、4、11。分块 C = 2：块 1 块内三角 [[1,0],[1,1]] 乘 (2,3) 得 (2,5)，S₂ = K₁ᵀV₁ = (2,3)；块 2 块间项 Q₂S₂ = (3,5)，块内项 (1,6)，输出 (4,11)，状态 (2,3) + (5,1) = (7,4)。code 行取自 flash-linear-attention v0.4.2 fla/ops/linear_attn/naive.py。
</aside>

---

## 06 · MoE：三个「参数量」分开算

**总参数定显存、激活定算力、读到的专家定带宽——稀疏没省访存**

![DeepSeek-V3 的总参数量、每步读取量与激活参数量（同一比例尺），与 Llama-3-70B 对比](/img/in-post/moe-compute-and-communication-three-numbers-bars.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /moe-compute-and-communication.html。Mixtral 8x7B：8 × 14336 取 top-2，总 46.7B、激活 12.9B，B = 8 就几乎读全部。V3 每专家 44.04M，58 个 MoE 层 + 1 共享专家。
结论原文：**总参数定显存**（671B，FP8 也放不进 8 卡 640 GB）、**激活参数定 FLOPs**（37B，是 70B 的一半）、**每步实际读取的参数定 decode 带宽**——中等 batch 下几乎读全部专家，稀疏省了算量没省访存。
图：同一比例尺的横条，每条左端约 17B 是每步必读的非路由专家部分。每步读取 B = 1 时 37.6B、B = 8 时 164B（激活的 4.4 倍）、B = 32 时 434B（11.6 倍）、B = 128 时 660B；Llama-3-70B 三个数都是 70.55B。434B 对 dense 70B：按参数 6.2 倍，按字节（FP8 434 GB 对 BF16 141 GB）3 倍。
</aside>


<!-- v -->

### DeepSeek-V3 之后的 MoE

**骨架不变：专家更多，超大模型的激活比例降到 2% 上下**

| 模型 | 路由专家 | 每 token 激活 | 激活比例 |
|---|---|---|---|
| DeepSeek-V3（2024-12） | 256 | 8 | 3.1% |
| Kimi K2（2025-07） | 384 | 8 | 2.1% |
| DeepSeek-V4-Pro（2026-04） | 384 | 6 | 1.6% |
| Kimi K3（2026-07） | 896 | 16 | 1.8% |
| GLM-5.4（2026-12） | 256 | 8 | 3.1% |

<aside class="notes" markdown="1">
原文 /moe-compute-and-communication.html 第八章。V4 前 3 层按 token 编号哈希选专家（V3 这 3 层是 dense FFN）。LatentMoE：隐状态先降到 ℓ 维，分发字节与专家权重都是原来的 ℓ/d；Kimi K3 从 7168 降到 3584，激活专家数翻倍到 16，按 V3 的精度算通信量仍是 168 KiB。另有打分函数从 sigmoid 换成 sqrt(softplus)。哈希路由在 V4.1-Flash 里没有沿用。GLM-5.4、Qwen4-35B-A3B 沿用 256 选 8，激活比例仍是 3.1%。
</aside>

<!-- v -->

### 分位数均衡：一次算出偏置

![分位数均衡：由 8 个 token 的分数一次算出 4 个专家的偏置](/img/in-post/moe-compute-and-communication-quantile-balancing.svg){: style="max-height: 440px"}

**由分数直接算出偏置，不再用固定步长试探**

<aside class="notes" markdown="1">
原文 /moe-compute-and-communication.html 第八章第 5 节。Kimi K3 每层 896 个专家，V3 的固定步长 γ 不好取：小了慢，大了来回摆。做法：每个 token 第 k+1 名的分数是门槛；每个专家取「分数 − 门槛」里第 q+1 大的，取负就是偏置，q = Tk/E。图里 q = 2：E0 第 3 大的差值 0.22，偏置 −0.22；负载从 4、3、1、0 变成 2、2、2、2。同一批数据用 γ = 0.01 的固定步长要更新 19 次。真实训练用直方图加一次 all-reduce 估计分位数。DeepSeek-V4.1-Flash 仍用固定步长，给文本和图像各备一套偏置。
</aside>

<!-- v -->

### 数字：读到的专家随 batch 涨

| DeepSeek-V3，256 专家取 top-8 | B = 1 | B = 8 | B = 32 | B = 128 |
|---|---|---|---|---|
| 期望激活专家数 $$E[1 - (1 - k/E)^B]$$ | 8 | 57.4 | **163** | 252 |
| 每步读取的参数（FP8，1 B/参数） | 37.6 GB | 164 GB | **434 GB** | 660 GB |
| 对比 dense 70B（BF16） | 141 GB | 141 GB | 141 GB | 141 GB |

<!-- v -->

### MoE 层：router 打分、top-k 选择，只算选中的

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
flowchart LR
    TOK["token x（d 维）"] --> RT["router Wᵣ x<br/>E 个分数 → top-k（k = 8）"]
    RT -->|"g₁"| E1["FFN₁ 选中"]
    RT -.->|"g₂ = 0"| E2["FFN₂ 不计算"]
    RT -->|"g_E"| EE["… FFN_E 选中"]
    TOK --> SH["共享专家<br/>不经 router"]
    E1 & EE & SH --> SUM["y = Σ gᵢ · FFNᵢ(x) + FFN_shared(x)<br/>算 k + 1 个，持有 E + 1 个"]
    classDef active fill:#dff0d8,stroke:#3c763d
    classDef idle fill:#f5f5f5,stroke:#aaa,color:#888
    classDef sh fill:#fcf8e3,stroke:#8a6d3b
    class E1,EE active
    class E2 idle
    class SH sh
```

<!-- v -->

### TP 切矩阵，EP 分专家

![TP-4 与 EP-4 两种切法下每张卡持有的专家权重](/img/in-post/moe-compute-and-communication-tp-vs-ep-layout.svg){: style="max-height: 400px"}

**TP 下每张卡仍要读全部专家的切片；EP 下每张卡只读自己的专家**

<aside class="notes" markdown="1">
原文 /moe-compute-and-communication.html 的「EP 与 TP 的对比」一节。4 个专家、4 张卡：TP-4 把每个专家的矩阵沿 f 维切成 4 条，每卡持有全部 4 个专家各 1/4 宽的切片；EP-4 矩阵不切，每个 rank 持有 1 个完整专家。对 V3，TP-8 把 2048 宽的专家切成 256 列，GEMM 太瘦。
</aside>

<!-- v -->

### dispatch 与 combine：EP4 例子

![EP4 下一个 MoE 层的 dispatch 与 combine：流量矩阵、各专家行数与加权求和](/img/in-post/moe-compute-and-communication-dispatch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /moe-compute-and-communication.html 五.1，原文里这张图可以逐步播放。EP4、8 个专家、k = 2、8 个 token：dispatch 流量矩阵按行 1/1/1/1、1/1/1/1、2/1/1/0、1/0/1/2，每卡发出 4 份（28 KiB），收到 5、3、4、4 份；各专家行数 e0..e7 = 3、2、2、1、2、2、1、3。combine 沿转置矩阵发回，每份 BF16 14 KiB（dispatch FP8 7 KiB），rank0 发出 70 KiB。t0 的加权和用示意值 g = 0.6、0.4。
</aside>

<!-- v -->

### 节点受限路由：DeepSeek-V3 Gate 怎么选

![DeepSeek-V3 Gate 的节点受限路由：加偏置、每组前 2 个相加选组、组外置 −inf、top-k、用原始分数算权重](/img/in-post/moe-compute-and-communication-node-limited-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /moe-compute-and-communication.html 五.3，原文里这张图可以逐步播放。缩小为 16 个专家分 4 组、选 2 组、top-4（真实 256 专家、8 组选 4 组、top-8）。s + b 后每组取前 2 个相加：1.39、1.49、1.28、1.11，选组 1、组 0；组 2 有最高分 0.88 仍落选。top-4 按 s + b 是 e0、e6、e5、e1（e2 因偏置落到第 5），权重用原始 s：0.81、0.70、0.74、0.50 除以 2.75，再乘 route_scale 2.5 得 0.736、0.636、0.673、0.455。源码限制的是组，训练时一组 = 一个节点，才等于最多 4 个节点。
</aside>

<!-- v -->

### 部署为什么难：EP 与 all-to-all

- 出路是专家并行（EP32 每卡约 37 GB、EP320 每卡 19.6 GB，简化模型），代价：
  - 每层**两次 all-to-all**：每 token 每层 168 KiB（= 8 × 7168 × 3 字节：dispatch FP8 56 KiB + combine BF16 112 KiB），是 TP-8 all-reduce 的 6.9 倍；4096 token 的 prompt 58 层共 38 GiB
  - 每专家 GEMM 只有 $$Tk/E$$ 行，强度比 dense 低 E/k = 32 倍，过 ridge 需一层里约 9600 个 token
  - 最慢的卡决定全层时间 → 节点受限路由（每 token 最多 4 个节点）、aux-loss-free 均衡、冗余专家
- TP-8 不行：把 2048 宽的专家切成 256 列太瘦，且不减少每卡读的专家数

---

## 07 · MTP：改训练目标而不改主干

**额外预测 D 个 token，信号是 1 + D 倍；推理时丢弃或当投机 draft**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
flowchart LR
    T["主干 Transformer<br/>hᵢ"] --> H0["lm_head → 预测 tᵢ₊₁<br/>L_main"]
    T --> C["RMSNorm(hᵢ) ‖ RMSNorm(emb(tᵢ₊₁))<br/>投影 2d → d"]
    E["真实 tᵢ₊₁"] --> C
    C --> BLK["一个 Transformer block"] --> H1["共享 lm_head → 预测 tᵢ₊₂<br/>λ · L_MTP"]
    classDef mtp fill:#e0e7ff,stroke:#4338ca
    class C,BLK,H1 mtp
```

<aside class="notes" markdown="1">
原文 /multi-token-prediction-mtp.html。自有参数：2 个 RMSNorm + 2d→d 投影 + 1 个 block，约 11.5B，占 671B 的 1.7%；λ 0.3 → 0.1。
结论原文：每个位置额外预测 $$t_{i+2}$$（D 是额外预测的 token 数，这里 D = 1），信号是 1 + D 倍，主干被逼编码更远的未来；模块**顺序**喂真实 $$t_{i+1}$$ 保持因果链（teacher forcing 的延伸）；推理时**丢弃**或当投机 draft。
</aside>

<!-- v -->

### 多花了什么、多得了什么

| | DeepSeek-V3（D = 1） | nanoGPT 0.8M 实验 |
|---|---|---|
| 额外参数 | 一个 block + 2d²，< 2% | +29% |
| 每步耗时 | — | +38% |
| 主任务 | 大规模上有收益（13B 以上明显） | 1.9375 对 1.9364，**不变** |
| MTP 头 | 当投机 draft：接受率 85–90%、TPS 约 1.8 倍 | t+2 命中 45%（知道 t+1 且多一层） |

<!-- v -->


### 要点

- 顺序模块 vs 并行头是两条路线：并行头跳过中间 token 会干扰主干

<!-- v -->


### 常见误区

- 「MTP 头 loss 更低所以更强」——条件不同；「小模型没收益所以无效」——规模依赖

---

## 08 · 投机解码：草稿、验证与收益条件

**一次前向验证 γ 个草稿——分布严格等于目标模型**

| 量 | 8B 上的数字 | 边界 |
|---|---|---|
| 期望产出 | $$(1-\alpha^{\gamma+1})/(1-\alpha)$$：α=0.8、γ=4 → 3.36 token | γ 越大增量越小，草稿成本线性涨 |
| 加速比 | $$\mathbb{E}[\text{tokens}]/(\gamma c + 1)$$：c=0.1 → 2.4×，c=0.02 → 3.1× | 前提是验证 γ+1 个与验证 1 个同样贵 |
| 转折 batch | ridge/(γ+1) ≈ 60：B=64 时 T(5B) = 4.86 ms，刚过转折；60% MFU 下 B=64 掉到 1.6、B=128 低于 1 | 完全 compute-bound 时 3.36/5.4 ≈ 0.62 |
| 草稿来源 | 独立小模型、Medusa、EAGLE、n-gram、MTP 模块（α≈0.85–0.9，1.8×）、DFlash / DSpark（一次猜完一段） | 改 α 与 c，改不了收益区间 |

Table: 投机解码的正确性、收益与边界

<aside class="notes" markdown="1">
原文 /speculative-decoding-draft-verify-and-payoff.html。单步：q(x)·min(1, p/q) = min(p, q)，拒绝后从 norm(max(0, p − q)) 重采样，两项相加恰好 p(x)。KV 回退要精确到位置：被拒绝位置本身的 KV 也要丢。
结论原文：先猜 γ 个 token、再用一次前向验证，接受 / 拒绝重采样让输出分布**严格等于**目标模型；验证 γ+1 个 token 只在 memory-bound 区间几乎免费。
DFlash 一次前向填满一排空位，起草时间不随个数增长。2026 年起草稿模块随检查点发布：DeepSeek 的 DSpark 在 DFlash 主干上加一个小头，V4 检查点里是 3 个 block，一次前向出 5 个草稿位置，再按当前负载动态决定验证几个。
</aside>

<!-- v -->

### 一轮里逐个判定：拒绝后从残差分布重采样

![γ = 4 一轮：x₁ = B、x₂ = C 接受，x₃ = A 被拒，从残差 (0, 0.5, 0.5) 抽出 B，KV 保留到位置 101](/img/in-post/speculative-decoding-draft-verify-and-payoff-reject-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /speculative-decoding-draft-verify-and-payoff.html 三.2「算法与分布等式」，原文里这张图可以逐步播放。p = (0.5, 0.3, 0.2)、q = (0.7, 0.2, 0.1)，每个位置用同一组。x₁ = B：p/q = 1.5，接受；x₂ = C：p/q = 2，接受；x₃ = A：p/q = 0.714，u = 0.9 > 0.714，拒绝。残差 (0, 0.1, 0.1)，Z = 0.2 = 1 − β，归一化 (0, 0.5, 0.5)，抽出 B。x₄ 与 bonus 不再判定，KV 保留到 101，102、103 丢弃，本轮产出 3 个。vLLM v0.15.0 的接受条件是 target_prob / draft_prob >= uniform_prob。
</aside>

---

## 09 · 多模态：一张图等于多少 token

**图贵在 KV 不占 encoder——1024² = 1369 token 活到请求结束**

![patchify（p = 14）→ 2×2 merge → 进入 decoder 序列：5476 个 patch 变成 1369 个 image token](/img/in-post/multimodal-vision-encoder-cost-patch-merge.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
原文 /multimodal-vision-encoder-cost-and-image-token-kv.html。n_img = ⌈H/28⌉⌈W/28⌉：336² → 144、1024² → 1369、1920×1080 → 2691。
结论原文：图片贵的**不是 encoder**（一次性、compute-bound、12 ms），是它变成的 token 在 decoder 里占的 **KV**——与同长文本同价、活到请求结束；1024² 在 Qwen2-VL 里 = 1369 个 token，一段无法被 tokenizer 压短的 system prompt。
2025 年之后 image token 直接进序列成为默认（Llama 4、Qwen3.5、DeepSeek-V4.1-Flash）；1,024 个 image token 在 V4.1 的压缩 KV 下约 0.87 MiB，对 Llama-3-70B 规格的 320 MiB。
</aside>

<!-- v -->

### 21 MiB 与 428 MiB 为什么同时成立

![一张图在一次请求里的时间线：image token 的 embedding 与 KV 各活多久](/img/in-post/multimodal-vision-encoder-cost-and-image-token-kv-lifetime.svg){: style="max-height: 400px"}

**encoder 输出 21 MiB 活到 prefill 结束；KV 428 MiB 活到请求结束**

<aside class="notes" markdown="1">
原文 /multimodal-vision-encoder-cost-and-image-token-kv.html 的「三个数量级的对比」一节（70B 规格 decoder，1024² 一张图）。三个阶段：encoder 12 ms、decoder prefill 192 ms（190 TFLOP，H100 峰值）、decode 几秒到几十秒。条的高度与字节数成正比，时间轴未按比例。这句话是对驻留显存与并发容量说的；对首 token 延迟，encoder 的十几毫秒与 image token 的 prefill 都要算。
</aside>

<!-- v -->

### 三段各一笔账（70B 规格，1024² 一张图）

| 段 | 账 | 数 |
|---|---|---|
| vision encoder（0.63B ViT，5476 patch） | $$2N_{vit}n_p + 4L_{vit}n_p^2 d_{vit}$$ | 11.8 TFLOP，attention 二次项占 42%（CLIP ViT-L/14-336 只占 9%）；一次性 |
| connector | 决定 token 数 | MLP 不压缩 576 · 2×2 merge 1369 · resampler 定长；同一张图 576–6404 差 11 倍 |
| decoder | prefill + KV | 190 TFLOP（H100 峰值约 192 ms）；**KV 428 MiB**，是 encoder 输出 21 MiB 的 **20 倍** |

<!-- v -->


### 要点

- 比值 $$2Ln_{kv}d_{head}/d_{model}$$：70B 20、8B 16、Qwen2-VL-7B 8（1369 token 的 KV 75 MiB）
- cross-attention 注入（Llama 3.2 Vision）用 1.75B 参数换序列长度，图片 KV 800 → 200 MiB
- 一分钟 720p 1 fps 视频 35,880 token；按像素预算，不按张数

---

## 09 · 输出侧：图像与语音生成的成本

- 离散自回归图像：Chameleon / Emu3 把图像变成 token；[Emu3 论文](https://arxiv.org/html/2409.18869v1)的 512×512 图像为 **4096 个 token 步**
- Diffusion 路线：[Transfusion](https://arxiv.org/html/2408.11039)报告 **16 个图像 patch**，但 patch 数不是去噪迭代数；不能从它推导固定采样步数
- 解耦路径：[Janus](https://arxiv.org/html/2410.13848)为视觉理解与生成使用不同的视觉编码路径；语言建模骨干共享
- 语音输出：[Qwen2.5-Omni](https://arxiv.org/html/2503.20215v1)的 Thinker-Talker 生成语音 token，再经流式音频解码；论文没有给出通用 tokens/s 或 forward-passes/s
- 成本分别按 AR token 步、diffusion 迭代或实测实时率核算；没有一手来源支持时不填固定数字
- 结构来源：[Chameleon](https://arxiv.org/html/2405.09818)、[Emu3](https://arxiv.org/html/2409.18869v1)、[Transfusion](https://arxiv.org/html/2408.11039)、[Janus](https://arxiv.org/html/2410.13848)、[Qwen2.5-Omni](https://arxiv.org/html/2503.20215v1)

<aside class="notes" markdown="1">
本页无对应系列文章，来源为文中链接的各论文（Chameleon、Emu3、Transfusion、Janus、Qwen2.5-Omni）。
</aside>

---

## 10 · 浮点格式：指数位定范围，尾数位定精度

**计算 BF16、master weights 要 FP32——更新量低于 BF16 舍入**

![六种浮点格式的位域：FP32 1/8/23、TF32 1/8/10、BF16 1/8/7、FP16 1/5/10、E4M3 1/4/3、E5M2 1/5/2](/img/in-post/floating-point-six-formats-bit-layout.svg){: style="max-height: 330px"}

<aside class="notes" markdown="1">
原文 /floating-point-formats-and-mixed-precision.html。FP16 最大 65504、e^x 在 x > 11.09 溢出（BF16 / FP32 阈值 88.7）；E4M3 最大 448 无 inf。
结论原文：前向反向要**范围**、权重更新要**精度**——所以 BF16 计算 + **FP32 master weights**；$$\Delta w / w \sim 10^{-4}$$ 低于 BF16 的单位舍入 $$2^{-8} = 0.004$$，1.0 + 0.001 会被舍回 1.0。
</aside>


<!-- v -->

### 4 位浮点：E2M1、MXFP4 与 NVFP4

**E2M1 只有 0、0.5、1、1.5、2、3、4、6 八个非负值，必须配分块缩放；省的是字节，不是 FLOPs**

| 格式 | 一块多少个数 | 缩放因子 | 每参数位数 |
|---|---|---|---|
| MXFP4 | 32 | 8 位，2 的幂 | 4.25 |
| NVFP4 | 16 | 8 位 E4M3 + 每张量 FP32 | 4.5 |

<aside class="notes" markdown="1">
原文 /floating-point-formats-and-mixed-precision.html 第七章第 4 节。gpt-oss（2025-08）按 MXFP4 发布 MoE 权重；Nemotron 3 Super（2026-03）用 NVFP4 预训练；DeepSeek-V4（2026-04）对专家权重做量化感知训练：FP32 master → FP4 → 无损转 FP8 参与计算。
</aside>

<!-- v -->

### 各格式能表示的范围，与训练里梯度的分布

![各浮点格式可表示正数的范围（对数轴），浅色为次正规区，橙色带为训练中激活梯度的典型分布——FP16 的下界切进了这条带](/img/in-post/floating-point-formats-and-mixed-precision-ranges.svg){: style="max-height: 340px"}

<!-- v -->

### FP8 GEMM 的分段提升：每 128 个 k 乘 scale 加进 FP32

![FP8 GEMM 的分段提升：4 个 k 块，每块 4 条 WGMMA 在 accum 里累出部分和，第一条覆盖 accum；每块之后乘 s_a·s_b 加进 final_accum，最后舍成 BF16](/img/in-post/floating-point-formats-and-mixed-precision-fp8-promote-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /floating-point-formats-and-mixed-precision.html 五.2，原文里这张图可以逐步播放。缩小为 K = 512、4 个 k 块（每块 128 = 4 条 WGMMA × k 32）；部分和 40.5、−12.25、88、7.75，scale 0.01、0.02、0.005、0.04，final_accum 0.405 → 0.16 → 0.6 → 0.91，舍成 BF16 0.91015625。accum 与 final_accum 都是寄存器；每块第一条 WGMMA（scale_d = 0）覆盖 accum，不单独清零。真实 k = 4096 提升 32 次。DeepGEMM v2.1.1 sm90_fp8_gemm_1d2d.cuh。
</aside>

<!-- v -->

### 动态 loss scaling：连续正常翻倍，遇 inf 跳步减半

![动态 loss scaling：S 从 2^16 开始，连续 3 步正常翻倍到 2^17，遇 inf 跳过更新并减半回 2^16，再 3 步又翻倍](/img/in-post/floating-point-formats-and-mixed-precision-loss-scale-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /floating-point-formats-and-mixed-precision.html 六.3，原文里这张图可以逐步播放。growth_interval 缩小为 3（真实 2000）。2⁻²⁸ 的梯度直接存 FP16 是 0，乘 S = 2¹⁶ 后是 2⁻¹²。第 3 步 S 翻倍到 2¹⁷；第 4 步最大梯度 0.75 × 2¹⁷ = 98304 > 65504 成 inf，跳过更新，S 减半回 2¹⁶，n 清零；第 7 步再翻倍。每步一次 .item() 的 GPU→CPU 同步，FSDP 下另加 found_inf 的 all-reduce。PyTorch v2.10.0。
</aside>

<!-- v -->


### 要点

- 训练状态 **16 B / 参数**（bf16 权重 2 + 梯度 2 + fp32 主权重 4 + Adam m、v 8）：8B 128.5 GB、70B 1128.9 GB、671B 10.7 TB
- FP8 的常见分工：E4M3 存权重与激活、E5M2 存梯度（V3 全部用 E4M3）；V3 每 128 项提升到 FP32 累加，与 1 × 128 / 128 × 128 的分块 scale 对齐

<!-- v -->

### 数值丢失的四个位置，以及什么才是 bug

| 位置 | 例子 | 对策 |
|---|---|---|
| 大数吃小数 | 1.0 + 0.001 in BF16 | FP32 master weights |
| 长求和 | k = 4096 的点积在 BF16 中累加：噪声估计 u√k = 25%，高斯输入实测 7.2% | FP32 累加器 |
| 指数溢出 | softmax 的 e^x，x > 11 在 FP16 溢出 | 减最大值 |
| 相消 | 方差 = E[x²] − E[x]² | Welford |

<!-- v -->


### 要点

- 两个 kernel 的差异在 ε 到 ε√k 之间是噪声（BF16 GEMM 相对 FP32 参考 10⁻³–10⁻²）；大几个数量级或有系统性符号才是 bug
- 单位舍入 $$u = 2^{-(M+1)}$$（BF16 是 2⁻⁸），machine epsilon $$\varepsilon = 2^{-M}$$（BF16 是 2⁻⁷）
- QK-norm 把 attention logit 上界压到 $$\sqrt{d_{head}}\,g_q g_k \approx 11.3\,g_q g_k$$

---

## 现代 LLM 结构系列共用的成本模型

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
flowchart TB
    S["结构超参<br/>（01、06）"] --> N["参数量 N"]
    S --> K["KV / token（04）"]
    D["数值格式（10）"] --> W["权重字节"]
    N --> W
    D --> K
    N --> F["FLOPs / token（02、05）"]
    R["运行点 B、s（02–09）"] --> F
    R --> H["每步字节"]
    K --> H
    W --> H
    F --> I["算术强度 I = FLOPs / 字节"]
    H --> I
    I --> T["对比 ridge → 时间下界"]
```

<!-- v -->

### 四条贯穿线

| 线 | 落点 |
|---|---|
| 一条 Roofline | $$I_{weight} = B$$、$$I_{KV} = g$$；MLA 把 g 抬到 242；MoE 专家强度 Tk/E；投机转折 ridge/(γ+1)（量化专题的 W4A16 在 ridge/4） |
| KV 与上下文 | 128 KiB/token 打开成四个乘子，V4 再压条数到 4.85 KiB；B × s ≤ 显存 / KV；长上下文贵在 HBM 字节数不在调度 |
| 「参数量」拆成几个数 | N → N_gemm 7.5B → 总 / 激活 / 每步读取 → bytes/param 推理 2、训练 16（4.25 bit 与可训练 0.52% 在两个专题） |
| 字节里存了什么 | E4M3 / E5M2 分工、128 分块 scale、FP8 KV、FP8 dispatch；数值决定结构细节 |

---

## 常见误区（一）

- 「参数主要在 attention 里」——FFN 占一层 2/3，Llama 约 80%，知识主要在 FFN
- 「causal mask 给了位置信息」——mask 只说谁在左边，不说左边第几个
- 「推理就是训练的前向」——decode 是 [B, 1]、无 mask 矩阵、靠 KV cache、瓶颈在访存
- 「FFN 中间维度就是 4d」——Llama 是三矩阵 SwiGLU，14336 = 2/3 · 4d × 1.3 对齐
- 「每 token FLOPs = 2 × 全部参数」——embedding 是查表，8B 是 2 × 7.5B
- 「head 越多 KV 越大」——公式里只有 $$n_{kv}$$；V3 128 头 68.6 KiB
{: .fragments}

---

## 常见误区（二）

- 「batch 开到 300 把 H100 用满」——295 个 8K 请求的 KV 要 295 GiB；KV 读取强度是常数 g
- 「改 base 到 500000 就能免费用 128K」——只让长距离可区分，没见过的相位仍要训，二次项不减
- 「MoE 激活 37B 就像 dense 37B 部署」——显存按 671B，中等 batch 每步读 434 GB
- 「BF16 精度低应该用 FP16」——深度学习选范围不选精度
- 「投机解码总是加速」——只在 B ≲ ridge/(γ+1) ≈ 60；大 batch 下验证进入 compute-bound，加速比低于 1
- 「多模态贵在 vision encoder」——encoder 12 ms 用完即弃；贵的是 image token 的 KV，20 倍且活到请求结束
{: .fragments}

---

## 十篇的出口公式

| 篇 | 一个公式 / 一个数 |
|---|---|
| 01 | $$N = L[d(2d + 2d_{kv}) + 3d\,d_{ff} + 2d] + 2Vd + d$$；8,030,261,248 |
| 02 | ridge = 989 / 3.35 ≈ 295；$$I_{weight} = B$$、$$I_{KV} = g$$；训练 $$6ND$$ |
| 03 | $$\lambda_i = 2\pi\cdot\text{base}^{2i/d_{head}}$$；位置外推不等于长文理解 |
| 04 | KV/token = $$2Ln_{kv}d_{head}\cdot$$bytes；MLA 68.6 KiB、强度 242；V4-Pro 4.85 KiB |
| 05 | 交叉点 8B 28.6K；128K prefill 约 11 s，KV 16 GiB；DSA 一层 36.5 G → 2.72 G |
| 06 | $$E[1-(1-k/E)^B]$$：B = 32 → 163 个专家、434 GB |
| 07 | $$\mathcal L_{main} + \lambda\bar{\mathcal L}_{MTP}$$；接受率 85–90%、1.8 倍 |
| 08 | $$(1-\alpha^{\gamma+1})/(1-\alpha)$$ = 3.36；转折 ridge/(γ+1) ≈ 60 |
| 09 | $$n_{img} = \lceil H/28\rceil\lceil W/28\rceil$$；KV / encoder 输出 = 20 |
| 10 | BF16 单位舍入 2⁻⁸；16 B / 参数；累加噪声 u√k；MXFP4 平均 4.25 位 |

---

## 下一步

- **往前**：《深度学习基础》——反向传播、初始化 / 归一化 / 残差、优化器、RNN 到 attention 的来历
- **往后（算法）**：《预训练》——tokenizer、scaling law、数据工程、训练配方
- **往后（算法）**：《高效推理与压缩》——《训练后量化》用本系列的 Roofline 给量化划收益区间，《投机解码：草稿、接受率与树》讲草稿怎么训；《LoRA 专题》——参数高效微调的四本账
- **往后（Infra）**：《大模型推理系统揭秘》——把《前向的算量与访存量》的 Roofline 变成 vLLM 的调度；《大规模训练工程》——把 16 B / 参数切到多卡
- 系列总纲：`/llm-architecture-evolution-roadmap-from-gpt2.html`；通关自测在系列总结

<aside class="notes" markdown="1">
系列总结 /transformer-and-llm-series-recap-and-self-test.html：A 判断与计算 11 题、B 跨篇综合 5 题、C 面试题 8 题。
</aside>
