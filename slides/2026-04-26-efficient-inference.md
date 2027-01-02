---
layout: slides
title: "高效推理与压缩（算法侧）：解码、投机、量化与 KV"
subtitle: "系列精华 · 六篇正文每篇一页，按 ↓ 看误差模型、区间与退化在哪"
permalink: /slides/efficient-inference.html
series: efficient-inference
date: 2026-04-26 23:30:00 +0800
author: arganzheng
description: "《高效推理与压缩（算法侧）》系列的分享用幻灯片：采样与 pass@k、投机解码的接受率与树、训练后量化的误差模型（GPTQ / AWQ / 旋转）、QAT 与量化模型评测、KV cache 的量化 / 驱逐 / 稀疏 attention、剪枝与小模型配方——每种方法改了成本公式的哪一项、收益止于哪个区间、退化集中在哪。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> 每种推理优化都改了**成本公式的一项**；除投机解码之外每一种都**改变了输出分布**；而退化是**不均匀**的——集中在困惑度看不到的地方。

$$
\text{一步成本} = \frac{\text{权重} + \text{KV}}{\text{带宽} \times \text{每步 token}} + \text{算力}
$$

| 改哪一项 | 篇 |
|---|---|
| 改解码过程（分母） | 01 采样与约束 · 02 投机解码 |
| 改权重字节 | 03 训练后量化 · 04 QAT 与评测 |
| 改 KV 字节 | 05 量化、驱逐、稀疏 attention |
| 改参数数量 | 06 剪枝、深度缩放、小模型 |

<aside class="notes" markdown="1">
总纲：/efficient-inference-and-compression-for-llms.html。六篇用同一把尺子：分布是否改变、收益的区间在哪、代价是什么、退化集中在哪类任务上。
</aside>

---

## 六篇的全景

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
flowchart TB
    C["一步 decode 成本<br/>=（权重 + KV + 算力）÷ 产出 token 数"]
    C --> D1["改解码<br/>01 采样与约束"] --> D2["02 投机解码"]
    C --> W3["改权重<br/>03 训练后量化"] --> W4["04 QAT 与低比特评测"]
    C --> K5["改 KV<br/>05 量化、驱逐、稀疏"]
    C --> P6["改结构<br/>06 剪枝、缩放"]
    W4 & P6 -. "恢复靠蒸馏" .-> X["评测：退化在困惑度看不到处"]
    D2 & K5 -.-> X
```

---

## 01 · 解码策略：采样参数本身就在改分布

**pass@1 与 pass@k 的最优温度不同，各自单独调**

![同一个排好序的分布上，top-k、top-p、min-p 三种截断各砍在哪里](/img/in-post/decoding-strategies-top-k-top-p-min-p.svg){: style="max-height: 300px"}

<aside class="notes" markdown="1">
原文 /decoding-strategies-sampling-and-constrained-generation.html。R1 / Qwen3 模型卡：T = 0.6、top-p 0.95、无重复惩罚。greedy 路径未被训练，长输出下重复退化被放大。
结论原文：pass@1 奖励稳定走最可能的路（最优低温），pass@k 奖励至少一次走到（最优中高温）——**两者各自单独调温度**；温度只改比值不置零，**截断才把尾部置零**；推理模型不用 greedy。
02 投机解码是唯一不改变输出分布的方法。
</aside>

<!-- v -->

### 数字

| 量 | 数 |
|---|---|
| 熵对温度的导数 | $$dH/dT = \text{Var}(z)/T^3$$ |
| 128K 词表尾部总质量 | 可达 **10%**；T = 0.7 也许只降到 0.02——低温没有去掉尾部 |
| pass@1 最优温度 | ≈ 0.2；pass@100 最优 ≈ 0.8 |
| pass@k 无偏估计 | $$1 - \binom{n-c}{k}/\binom{n}{k}$$ |
| 高温下 | min-p 比 top-p 稳 |

<!-- v -->


### 要点

- 选择题用约束解码还是自由回答再抽取，可以差好几个点——采样参数是评测协议里最大的一项

<!-- v -->


### 常见误区

- 不先固定采样，后面任何「量化前后差多少」都混进了采样噪声

<!-- v -->

### beam search 每步：取 2B、留 B 条、重排 KV cache

![beam search 每步：累计分进池、topk 取 2B、留 B 条、按 beam_idx 重排 KV cache](/img/in-post/decoding-strategies-sampling-and-constrained-generation-beam-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /decoding-strategies-sampling-and-constrained-generation.html 二.2，原文里这张图可以逐步播放。B = 2，running_beam_scores 初始 [0, −1e9]。第 1 步留 A −0.69、B −1.05，beam_idx = [0, 0]；第 2 步 B1 −1.21 反超 A1 −1.49，beam_idx = [1, 0]，两行 KV 交换；第 3 步留 B1a −1.32、A1b −2.00，beam_idx = [0, 1]。每步先取 2B = 4 个，留余量给选中 EOS 的候选。
</aside>

<!-- v -->

### 约束解码：预编译「状态 × 词表」索引

![预编译索引：逐字节走 DFA、只登记 token 边界上的状态，生成时查一行得到 mask](/img/in-post/decoding-strategies-sampling-and-constrained-generation-index-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /decoding-strategies-sampling-and-constrained-generation.html 五.2，原文里这张图可以逐步播放。正则 {"status":"(ok|error)"}，词表 8 个 token。DFA 20 个状态，表只有 6 行：token ":" 一次走 3 个字节，经过 q9、q10 到 q11，中间状态不登记；ok、error 都到 J。生成时在 q11 查一行，mask 只留 ok、error，softmax 后 0.690、0.310。
</aside>

---

## 02 · 投机解码：接受率 = 1 − TV，训草稿就是蒸馏

**草稿 γ 步、目标一次前向验证 γ+1 个；拒绝采样严格等于目标分布**

![投机解码的时间线：草稿自回归 γ 步，目标模型一次前向验证 γ+1 个位置](/img/in-post/speculative-decoding-drafters-acceptance-and-trees-overview-timeline.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /speculative-decoding-drafters-acceptance-and-trees.html。Pinsker：TV ≤ √(KL/2)——训草稿用前向 KL 蒸馏的依据；DistillSpec 把加速比再提高 10–45%。
</aside>

<!-- v -->

### 数字

| 量 | 数 |
|---|---|
| 期望产出 | $$\mathbb E[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$，speedup $$= \mathbb E/(\gamma c + 1)$$，c ≈ 0.02–0.05；一次起草的分母是 $$c_{\text{block}} + 1$$ |
| 平均接受长度 | Medusa 2.5–3 → EAGLE 3.8–4.5 → EAGLE-3 5–6.5 |
| MTP 头（与主模型联合训练） | 接受率 85–90%、约 1.8× |
| 树的约束 | $$B \cdot N_{tree} \lesssim \text{ridge}$$：batch 8 × 64 节点 = 512 已过 H100 的 295 |

<!-- v -->

### 树上验证：兄弟累加 p 与 coin 比，拒绝的格子在残差里清零

![树状草稿的逐层验证：兄弟累加目标概率与 coin 比较，拒绝格子清零后从残差补一个 token](/img/in-post/speculative-decoding-drafters-acceptance-and-trees-tree-verify-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /speculative-decoding-drafters-acceptance-and-trees.html 四.3，原文里这张图可以逐步播放。SGLang v1.0.1 `tree_speculative_sampling_target_only`：draft_probs 初始全 0，候选当作确定性 top-k，同层兄弟按 next_sibling 依次累加目标概率和父节点的 coin 比。根下 A 累计 0.30 < 0.62 拒，B 累计 0.75 ≥ 0.62 接受；B 下 B1 0.80 ≥ 0.35 接受；B1 下 B1a 0.20 < 0.70 拒且无兄弟，accept_token_num = 2。B1 那一行 relu(p − draft_probs) 剩 C 0.55、D 0.25，和 0.80；新 coin 0.40 × 0.80 = 0.32，补出 C。
</aside>

<!-- v -->

### EAGLE-2 建树：逐步展开前沿，全局取 top-(N − 1)

![EAGLE-2 动态草稿树：逐步展开前沿、按路径概率乘积打分，全局取 top-8 后按下标排序建树](/img/in-post/speculative-decoding-drafters-acceptance-and-trees-eagle2-tree-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /speculative-decoding-drafters-acceptance-and-trees.html 五.3，原文里这张图可以逐步播放。topk = 2、3 步、num_draft_tokens = 9：第 1 步 A 0.50、B 0.40；第 2 步 A1 0.30、A2 0.14、B1 0.32、B2 0.04，前沿 B1、A1；第 3 步 B1a 0.16、B1b 0.064、A1a 0.15、A1b 0.12。10 个分数取 top-8，B1b、B2 落选；没展开的 A2 凭 0.14 入选。按下标排序得 A、B、A1、A2、B1、B1a、A1a、A1b。源码 SGLang v1.0.1 spec_utils.py `select_top_k_tokens`、eagle_utils.py `organize_draft_results`。
</aside>

<!-- v -->

### 一次起草：DFlash 的时间不随个数增长

**猜 15 个：EAGLE-3 要 5.63 ms，DFlash 只要 1.75 ms**

![EAGLE-3 与 DFlash 的起草耗时](/img/in-post/speculative-decoding-drafters-acceptance-and-trees-draft-latency.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /speculative-decoding-drafters-acceptance-and-trees.html 七.1。数据来自 Long 等 2026 年 10 月的对照研究（arXiv 2610.24993 表 7），SGLang，单个请求，greedy。只跑一次，草稿就可以做到 5 层，第 1 个位置猜得更准。统一数据重训后，GSM8K 上四种草稿的加速比差距从 4.60 缩到 1.53。
</aside>

<!-- v -->

### DFlash 的结构：一个已知 token 加一排空位

![DFlash 起草一次的结构](/img/in-post/speculative-decoding-drafters-acceptance-and-trees-dflash-structure.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /speculative-decoding-drafters-acceptance-and-trees.html 七.2。target 取 5 层 hidden state，合成一份上文特征，送进草稿每一层的 K、V；EAGLE-3 只给输入端。block 内互相看得到中间结果，看不到对方选了哪个 token。
</aside>

<!-- v -->

### 代价：几个位置同时选，会拼出 of problem

![并行起草拼出不通顺的组合](/img/in-post/speculative-decoding-drafters-acceptance-and-trees-parallel-collision.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /speculative-decoding-drafters-acceptance-and-trees.html 七.4。聊天任务的条件接受率，第 1 → 第 7 个位置：EAGLE-3 0.53 → 0.74，DFlash 0.72 → 0.63。草稿直接取概率最大的词时不会拼错，vLLM v0.35.0 默认就是这样。
</aside>

<!-- v -->

### DSpark：加一行偏置补上相邻依赖

![Markov head 怎样修正第二个词](/img/in-post/speculative-decoding-drafters-acceptance-and-trees-markov-head.svg){: style="max-height: 400px"}

- confidence head 估计每个位置被接受的概率，请求多时少验证

<aside class="notes" markdown="1">
原文 /speculative-decoding-drafters-acceptance-and-trees.html 七.5。平均接受长度比 DFlash 高 16–18%、比 EAGLE-3 高 27–31%（DSpark 论文）。DeepSeek-V4-Flash 线上：总吞吐相当时，每个用户的生成速度比 γ = 1 的 MTP 快 60–85%。
</aside>

<!-- v -->


### 常见误区

- 「草稿的 argmax 一致率就是接受率」——接受率是两个分布的重叠，argmax 相同形状不同 TV 可以很大
- typical acceptance 放松验证后，它就掉进后面几篇「改变分布」的范畴

---

## 03 · 训练后量化：崩掉几乎总是分布形状

**4-bit 快在 decode 慢在 prefill；崩掉来自固定通道离群**

![INT4 均匀量化：一行权重吸附到 15 个格点；范围 α 取 max 时格点被离群值撑开，取小则离群值被裁剪](/img/in-post/post-training-quantization-uniform-grid-and-clipping.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /post-training-quantization-gptq-awq-and-rotation.html。70B 权重 141 → 39.8 GB。高吞吐用 W8A8 / FP8（字节 ÷ 2、算力 × 2、近无损）或 W4A4（需旋转）。
结论原文：4-bit **快在 memory-bound 的 decode、慢在 prefill 与大 batch**；崩掉来自权重重尾与激活的固定通道离群——GPTQ 补偿、AWQ 保护、SmoothQuant 迁移、旋转摊平。
</aside>

<!-- v -->

### 误差模型与四种方法

| 量 | 数 |
|---|---|
| 舍入误差方差 | $$\Delta^2/12$$：每少 1 bit ×4，INT8 → INT4 约 ×256（精确 ×329） |
| 一个 15σ 权重 | 让 INT4 的 Δ = 2σ——group 内一个离群值毁掉一组 |
| g128 | 有效 4.156 bit，元数据 4% |
| 输出误差 | $$\text{tr}(EHE^\top)$$，$$H = \mathbb E[XX^\top]$$：误差落在激活大的通道被放大 |

<!-- v -->

### 四种方法

| 方法 | 做什么 |
|---|---|
| GPTQ | 用 $$H^{-1}$$ 把误差补偿到未量化的列 |
| AWQ | 保护激活幅度最大的约 1% 通道 |
| SmoothQuant | $$\text{diag}(s)$$ 把激活的离群迁到权重 |
| 旋转（QuaRot） | Hadamard 把 1000 摊成约 19；70B W4A4KV4 困惑度 3.32 → 3.73 |

<!-- v -->

### GPTQ 的块内补偿与 lazy batch

![GPTQ 逐列量化、块内补偿与块结束一次更新块外列（3 个输入通道、block = 2）](/img/in-post/post-training-quantization-gptq-awq-and-rotation-gptq-lazy-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /post-training-quantization-gptq-awq-and-rotation.html 第五章第 3 节，原文里这张图可以逐步播放。X 三个通道 × 三个样本，w = [0.6, 0.6, 0.6]，格点间隔 0.5，block = 2，略去阻尼。Hinv 是 H⁻¹ 的上三角 Cholesky 因子。第 1 列 d = 5.0498、err = 0.0198，块内把第 2 列改成 0.502；第 2 列 d = 0.7001、err = 0.0028；块结束 w_err = −0.38，第 3 列一次抬到 0.98、量化为 1.0。最终 [0.5, 0.5, 1.0]，校准误差平方和 0.0004；RTN [0.5, 0.5, 0.5] 是 0.1154。源码 llm-compressor 0.10.0.2 gptq_quantize.py 第 160–254 行。
</aside>

<!-- v -->

### 随机符号 Hadamard：三级蝶形

![随机符号 Hadamard：乘符号、三级蝶形、乘 1/√8（d = 8）](/img/in-post/post-training-quantization-gptq-awq-and-rotation-hadamard-fwht-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /post-training-quantization-gptq-awq-and-rotation.html 第八章第 2 节，原文里这张图可以逐步播放。x = [1, 1, 16, 1, 1, 1, 1, 1]，符号 [+, −, +, +, −, +, −, −]，三级蝶形（stride 1、2、4）后 [15, 15, −15, −15, 19, 19, −19, −11]，乘 1/√8 后最大 6.72，INT4 步长 2.29 → 0.96；不翻符号时第一个输出 23/√8 = 8.13。范数 16.217 不变。d = 4096、一个通道 1000 其余为 1 时，随机符号后最大约 19，Δ 缩小约 50 倍。源码 fast-hadamard-transform v1.1.0.post2 fast_hadamard_transform_common.h 第 86–105 行。
</aside>

---

## 04 · QAT 与评测：困惑度是平均，任务看关键 token

**PPL +0.36 的代价：GSM8K 掉 3–6、needle 掉 10+**

![STE：前向走 round 的台阶，反向当作 y = x；fp32 主权重被更新，跨过格点时量化值才跳一格](/img/in-post/quantization-aware-training-straight-through-estimator.svg){: style="max-height: 320px"}

<aside class="notes" markdown="1">
原文 /quantization-aware-training-low-bit-and-evaluating-quantized-models.html。ŵ = w + sg(Q(w) − w)。Gemma 3 QAT 5000 步；NF4 双重量化 4.127 bit。
结论原文：困惑度 +0.36 的 W4 模型 GSM8K 掉 3–6、needle 掉 10 以上——**先掉的是多步推理、长上下文、多语言与指令细节**；逐 token KL 是直接度量；末段 QAT 以全精度的自己为教师，把困惑度的退化压掉一半以上（Gemma 3）。
</aside>

<!-- v -->

### STE：主权重攒够梯度才翻格，然后在边界两侧振荡

![STE 下 fp32 主权重累积梯度、跨过格点边界才翻转、再在边界两侧振荡；下半是被裁剪的权重在裁剪 STE 与恒等 STE 下的对照](/img/in-post/quantization-aware-training-low-bit-and-evaluating-quantized-models-ste-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /quantization-aware-training-low-bit-and-evaluating-quantized-models.html 二.3，原文里这张图可以逐步播放。Δ = 0.5、t = 0.8、lr = 0.1：w 从 0.665 起每步加 0.03，0.695、0.725 时 ŵ 仍是 0.5（梯度 −0.3 记在 fp32 主权重里）；0.755 跨过 0.75，ŵ 翻到 1.0，g = +0.2；之后 w 在 0.735–0.775 之间循环，ŵ 在 0.5 与 1.0 之间振荡。下半：w = 1.80、t = 1.0，码字 4 超出 3，PyTorch 的裁剪 STE mask = 0，w 不动；恒等 STE 每步减 0.05 到 1.45，ŵ 仍是 1.5。PyTorch 先舍入再判范围，w = 1.70（round(3.4) = 3）时 mask 已是 1。
</aside>

<!-- v -->

### LSQ：五个权重合成 scale 的梯度，Δ 走三轮

![LSQ 的 scale 梯度：五个权重的贡献合成 ∂L/∂Δ，Δ 连走三轮，第三轮两个码字跳格、loss 上升](/img/in-post/quantization-aware-training-low-bit-and-evaluating-quantized-models-lsq-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /quantization-aware-training-low-bit-and-evaluating-quantized-models.html 三.1 与三.2，原文里这张图可以逐步播放。3 bit，Δ = 0.5：贡献 −0.080、+0.040、+0.060、+0.176，被裁剪的 +1.80 贡献 +0.300；Σ = 0.496，乘 1/√15 得 0.1281，lr 0.1 把 Δ 更新到 0.4872。第二轮码字不变，L 0.1450 → 0.1398，Σ = 0.3963，Δ → 0.4770。第三轮 −1.20 的码字 −2 → −3、+0.72 的 1 → 2，L 升到 0.2366：scale 的梯度看不到码字跳格。
</aside>

<!-- v -->

### 部署前怎么发现

| Llama-3-8B W4 | 变化 |
|---|---|
| 困惑度 | +0.36 |
| MMLU | −1–2 |
| GSM8K | **−3–6** |
| needle | **−10 以上** |
| 逐 token KL 均值 | 0.01–0.05 nat；超 0.1 明显——看 **P99** 不看均值 |

<!-- v -->


### 要点

- 机制：容易的 token 0.9 → 0.88 贡献 0.02，关键的 token 0.4 → 0.3 或被翻转
- 敏感层：首尾层、out_proj / down_proj、lm_head、MoE 路由；校准集分布（英文网页上校准在中文与代码上损失更大）

<!-- v -->


### 常见误区

- 「QAT 要从头训」——末段 QAT 用最后 5–10% token 或 SFT 阶段

---

## 05 · KV cache 压缩：key 与 value 不一样

**key 有通道离群、value 没有——key per-channel、value per-token**

![三种 KV 驱逐策略在 24 个 token 上各保留哪些：StreamingLLM 留 sink 与窗口，H2O 留累计注意力高的与窗口，SnapKV 按问题选](/img/in-post/kv-cache-compression-eviction-policies.svg){: style="max-height: 320px"}

<aside class="notes" markdown="1">
原文 /kv-cache-compression-quantization-eviction-and-sparse-attention.html。attention sink：massive activation 落在第一个 token 上，它的 key 与所有 query 点积都大，吃 30–50% 注意力，驱逐它就崩。
结论原文：**key 有固定通道离群、value 没有**——key per-channel、value per-token，2 bit 下选错崩掉；FP8 KV 永远是第一步；驱逐假设「过去不重要 = 将来不重要」，在问题未知、信息密度高的任务上不成立。
</aside>

<!-- v -->

### KIVI：K 攒满再量化，V 逐个滑动

![KIVI：R = 4、G = 4、2 bit，prompt 6 个 token、decode 到 t8 时 K、V 两条缓冲的终态](/img/in-post/kv-cache-compression-quantization-eviction-and-sparse-attention-kivi-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /kv-cache-compression-quantization-eviction-and-sparse-attention.html 三.2，原文里这张图可以逐步播放。R = 4、G = 4、2 bit。prefill 6 个 token：K 量化 t1–t4、缓冲 t5–t6；V 量化 t1–t2、缓冲 t3–t6。t7：K 缓冲 3 个不量化，V 量化 t3。t8：K 缓冲凑满 4 个，先算 attention 再整块按通道量化并清空；离群通道 [3.0, 2.4, 3.3, 2.8] scale 0.3、码 2、0、3、1，2.8 还原成 2.7；V 量化 t4。V 始终留最近 4 个全精度，K 缓冲清空后只剩新 token。
</aside>

<!-- v -->

### H2O：needle 在 prefill 结束就被丢

![H2O：单个 head、cache 4 行（hh 2 + 近窗 2），prefill 5 个 token 后 decode t6–t8 的终态](/img/in-post/kv-cache-compression-quantization-eviction-and-sparse-attention-h2o-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /kv-cache-compression-quantization-eviction-and-sparse-attention.html 四.3，原文里这张图可以逐步播放。单 head，hh_size = 2、recent_size = 2。prefill 5 行 attention 按列求和：t1–t5 = 3.25、1.05、0.20、0.30、0.20；近窗 t4、t5 保留，t1–t3 取 top-2，needle t3 一次就被丢。decode t6：3.65、1.20、0.40、0.35、0.20，丢 t4；decode t7：4.05、1.30、0.60、0.35、0.10，丢 t5（比近窗里的 t6 还高）。t8 问题来时 needle 已不在，驱逐不可逆。
</aside>

<!-- v -->

### SnapKV：观察窗投票、池化、topk

![SnapKV：10 个 token、预算 6、观察窗 t8–t10、池化核 5 的一次性压缩终态](/img/in-post/kv-cache-compression-quantization-eviction-and-sparse-attention-snapkv-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /kv-cache-compression-quantization-eviction-and-sparse-attention.html 四.4，原文里这张图可以逐步播放。观察窗 t8–t10 的 3 个 query 对前缀 t1–t7 的 attention 按列求和：0.01、0.02、0.03、0.60、0.04、0.05、0.06。avg_pool1d(5, padding 2) 后 0.012、0.132、0.140、0.148、0.156、0.150、0.030：needle 的高分摊给邻居。topk(3) 按降序是 t5、t6、t4（下标不排序），gather 后接上窗口：cache = t5、t6、t4、t8、t9、t10。不池化时会选 t4、t7、t6。
</aside>

<!-- v -->

### 70B、128K 的一条账

| 步 | KV 大小 |
|---|---|
| BF16，每 token 320 KiB | **40 GiB** |
| FP8（KL 0.001 nat） | 20 GiB |
| INT4（元数据 25%，实际 3.2×） | 12.5 GiB |
| + SnapKV 保留 25% | **3.1 GiB** |

<!-- v -->


### 要点

- KIVI 2 bit：key per-token 崩掉、per-channel +0.1
- 约 40K 上下文时 KV 读取超过权重读取——此后 KV 量化的边际收益大于权重量化
- 驱逐只在问题已知（SnapKV）、只依赖近期（StreamingLLM）或输入冗余大时安全；needle 是试金石
- prompt 压缩在 prefill 前删字：LongLLMLingua 按问题分预算，NQ 答案在第 10 篇时 4× 压缩 54.1 → 71.2；与 KV 量化相乘（128K → 32K，INT4 3.1 GiB），但改写前缀、前缀缓存失效

<!-- v -->


### 常见误区

- 训练时结构（NSA / MoBA 稀疏、CLA / YOCO 跨层共享）回到「不变」：模型从来就只看那些块、只读那一份 KV；NSA 64K 下 KV 读取 ÷ 11

---

## 06 · 剪枝与深度缩放：赢的是 token 效率不是精度上限

**删 25% 层 PPL +0.3、GSM8K 50→10——剪枝必须蒸馏恢复**

![剪枝的三种粒度：非结构化零散分布、2:4 半结构化、结构化整列删除；越规整硬件越容易兑现](/img/in-post/pruning-granularity-unstructured-2-4-structured.svg){: style="max-height: 280px"}

<aside class="notes" markdown="1">
原文 /pruning-depth-scaling-and-small-model-recipes.html。中后层余弦相似度 0.85–0.95；悬崖 70B 约 40%、13B 约 30%。
结论原文：中后层是残差流上的小修正——删掉对平均预测影响小、对**关键位置的多步组合与后训练能力**破坏大（删 25% 层 PPL +0.3、GSM8K 50 → 10 以下）；**剪枝必须蒸馏恢复**。
</aside>

<!-- v -->

### 重要性、硬件兑现与小模型配方

| 量 | 数 |
|---|---|
| OBS / SparseGPT 重要性 | $$w_q^2 / [H^{-1}]_{qq}$$——与 GPTQ 同一个拉格朗日推导 |
| Wanda | $$\lvert w_{ij}\rvert \cdot \lVert X_j\rVert$$——与 AWQ 同一个一阶观察 |
| 非结构化 50% | Tensor Core 不识别零，**不变快** |
| 2:4 | GEMM 1.3–1.8×，只在 compute-bound 有效；decode 字节只到 5/8（INT8；BF16 9/16） |
| Minitron 15B → 8B | 94B token 蒸馏 vs 从头 8T，省 **85×**（论文口径至多 40×）；比继续预训练高 3–4 MMLU 点 |

<!-- v -->

### SparseGPT 的 2:4：组开头选 mask，逐列补偿

![SparseGPT 的 2:4 剪枝：组开头按 w²/d² 选 mask，逐列剪枝并把误差补到后面的列](/img/in-post/pruning-depth-scaling-and-small-model-recipes-sparsegpt-24-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pruning-depth-scaling-and-small-model-recipes.html 二.2 SparseGPT，原文里这张图可以逐步播放。w = [0.20, 0.35, 0.80, 1.00]，分数 w²/d² = [16, 0.653, 3.84, 8]，剪列 2、3；列 2 的 err = 0.8083 把列 3、4 改成 0.6833、1.2333，列 3 的 err = 1.6738 把列 4 改成 1.575。校准误差 SparseGPT 1.7275、Wanda 3.05、2:4 幅度剪枝 16.49。
</aside>

<!-- v -->


### 要点

- 承担 sink 功能的 head 与 retrieval head：校准集激活范数看不出、却不能剪
- 剪枝后再量化：两种误差相乘不相加——剪后模型对同样 W4 的困惑度增量大 1.5–2 倍
- Llama 3.2：剪枝做初始化，再用 9T token 蒸馏——压缩成了模型发布的一部分

---

## 五条贯穿线

| 线 | 落点 |
|---|---|
| **分布变了多少** | 有意改（采样）→ 不变（投机）→ 可控噪声（量化，Δ²/12、逐 token KL）→ 任务依赖（驱逐）→ 改变最大（剪枝）；度量从 TV 到 KL 到任务曲线 |
| **成本公式的哪一项** | 投机改分母（≲ ridge）；W4A16 改权重字节（止于 memory-bound）；KV 量化在 40K 后边际更大；2:4 只在 compute-bound；叠加时消耗同一段余量 |
| **离群值与同一套二阶数学** | $$\text{tr}(EHE^\top)$$：GPTQ = SparseGPT、AWQ = Wanda；通道级离群（LayerNorm γ，6.7B 起相变）与 massive activations（sink） |
| **困惑度 vs 关键 token** | 每个「无损」都要问在哪个指标、哪类任务、什么协议下 |
| **蒸馏，教师 = 自己** | 训草稿、QAT、剪枝恢复；部署需求提前到训练：MTP 头、厂商 QAT 版、NSA / MLA、剪枝做初始化 |

---

## 常见误区

- 「评测用 greedy 最公平」——推理模型在 T = 1 下训练，greedy 路径未被训练
- 「低温已经把尾部去掉了」——温度只改比值不置零；128K 词表尾部 10%
- 「树越大加速越多」——$$B \cdot N_{tree} \lesssim$$ ridge，batch 8 × 64 已过
- 「INT4 的误差只是 INT8 的两倍」——方差约 ×256；一个 15σ 权重让 Δ = 2σ
- 「W4A16 让高吞吐服务也快 4 倍」——GEMM 仍是 BF16，dequant 是额外算力
- 「困惑度 +0.1 就是无损」——GSM8K −3–6、needle −10 以上；看 KL 的 P99
- 「key 与 value 用同一种粒度」——key per-channel、value per-token
- 「注意力低的 KV 可以安全驱逐」——needle 在被读到时就是「不重要」的
- 「50% 非结构化稀疏快一倍」——只有 2:4 被硬件兑现
- 「删层后 MMLU 不掉就是无损」——GSM8K 50 → 10；多选只要「大致对」
{: .fragments}

---

## 六个出口

| 篇 | 一个公式 / 一个数 |
|---|---|
| 01 | pass@1 最优 T ≈ 0.2、pass@100 ≈ 0.8；模型卡 T = 0.6 / top-p 0.95 |
| 02 | $$\alpha = 1 - \text{TV}$$；$$\mathbb E = (1-\alpha^{\gamma+1})/(1-\alpha)$$；$$B \cdot N_{tree} \lesssim$$ ridge |
| 03 | $$\Delta^2/12$$；$$\text{tr}(EHE^\top)$$；Hadamard 1000 → 约 19 |
| 04 | STE $$\hat w = w + \text{sg}(Q(w) - w)$$；PPL +0.36 ↔ needle −10 |
| 05 | 70B 128K：40 → 20 → 12.5 → 3.1 GiB；sink 吃 30–50% |
| 06 | $$w_q^2/[H^{-1}]_{qq}$$；2:4 1.3–1.8×；Minitron 省 85× |

---

## 下一步

- **往前**：《现代 LLM 结构》的《前向的算量与访存量》《投机解码》——Roofline 与投机解码的第一次出现；量化见独立专题
- **往后（Infra）**：《vLLM 源码》——这些方法在引擎里的落点：采样器、投机 worker、量化 kernel、分页 KV
- **往后（算法）**：《后训练》的《蒸馏》——方法本身
- 原文总纲：`/efficient-inference-and-compression-for-llms.html`；通关自测 22 题在系列总结
