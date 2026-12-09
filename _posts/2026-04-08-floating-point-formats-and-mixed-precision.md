---
layout: post
series: modern-llm-architecture
title: "现代 LLM 结构（10）：浮点格式、数值稳定性与混合精度"
subtitle: "Floating-Point Formats, Numerical Stability and Mixed Precision"
tags: [Transformer, LLM, AI, AI-Infra]
catalog: true
updated: 2026-12-08
date: 2026-04-08 10:00:00
---

> **更新 @2026-12-08**：第七章新增「从 FP8 到 4 位浮点：E2M1、MXFP4 与 NVFP4」一节，格式表补 E2M1。新增内容依据 OCP Microscaling 规范、gpt-oss 模型卡（2025 年 8 月）、NVFP4 预训练论文（2025 年 9 月）与 DeepSeek-V4 技术报告（2026 年 4 月），其余内容仍以发文时的版本为准。

> **本篇在系列中的位置。** 现代 LLM 结构系列的最后一篇。前面所有的字节数都默认每个数 2 字节，本篇讲这 2 字节里存了什么、换成 FP16 / FP8 会在哪里出数值问题、混合精度训练为什么能工作。它是两条线的交接处：训练状态的字节数接到[《预训练》](/pretraining-from-tokenizer-to-training-recipe.html)与[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)；把权重、激活与 KV 压到更少的位（量化）从算法地图《高效推理与压缩》的[《训练后量化：误差模型、GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)讲起。完整地图见[总纲](/llm-architecture-evolution-roadmap-from-gpt2.html)。

《Transformer 原理与实现》的[《手搓 GPT（下）》](/nanogpt-train-py-and-training-a-model-that-writes.html)里的 `train.py` 有两行一直没解释：`torch.amp.autocast(dtype=bfloat16)` 与 `GradScaler(enabled=(dtype == "float16"))`——为什么训练要用两种精度、为什么 fp16 需要一个放大器而 bf16 不需要。前面几篇又算了大量的字节数：Llama-3-8B 的权重 16.06 GB、KV cache 每 token 128 KiB、decode 一步至少搬 16 GB，全都默认"每个数占 2 字节"，也就是 BF16。这一篇把镜头再推近一层，从"每个数占几个字节"进入"这几个字节里到底存了什么"，回答一个在训练和推理系统里都绕不开的问题：

> **BF16 的相对精度只有 FP16 的 1/8，为什么它反而成了训练的默认格式？[^q0] 把它同时用在权重更新上会出什么问题？[^q1]**

## 一、总览：从"占几个字节"到"字节里存了什么"

混合精度训练的一步里，同一个参数先后以几种格式出现：FP32 的 master 权重转成低精度副本去做前向，GEMM 在 FP32 累加器里求和，激活和梯度以低精度保存，优化器又回到 FP32 更新 master。下图沿这一步的数据流标出每个量的格式、每个参数占几个字节、数值在哪一步丢，以及各自在哪一章展开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：混合精度训练一步里每个量的格式、字节数与数值丢失的位置
flowchart TB
    FMT["<b>浮点格式（第二、三章）</b><br/>• 指数位决定范围<br/>• 尾数位决定精度"]
    M["<b>master 权重 · FP32（第六章）</b><br/>4 B / 参数，更新只作用于它"]
    C["<b>权重副本 · BF16 / FP16 / FP8（第六、七章）</b><br/>2 B 或 1 B / 参数，转换时舍入一次"]
    G["<b>GEMM：低精度输入，FP32 累加器（第五章）</b><br/>在 BF16 里累加会大数吃小数"]
    A["<b>激活 · BF16（第四章）</b><br/>残差相加、norm 的均方、softmax 上转 FP32 算"]
    L["<b>loss · FP32（第六章）</b><br/>FP16 训练在这里乘放大系数 S"]
    GR["<b>梯度 · BF16 / FP16 / FP8 E5M2（第三、六章）</b><br/>FP16 里太小的下溢成 0，放大过头溢出成 inf"]
    O["<b>优化器状态 m、v · FP32（第六章）</b><br/>各 4 B / 参数"]
    U["<b>更新 w ← w + Δw · FP32（第六章）</b><br/>放在 BF16 里做：1.0 + 0.001 = 1.0"]
    I["<b>推理（第八章）</b><br/>只剩权重副本、激活和 KV cache"]
    FMT -. "决定每一格能存什么" .-> C
    M -- "转成低精度" --> C
    C --> G
    G --> A
    A --> L
    L -- "反向" --> GR
    A -. "保存到反向用" .-> GR
    GR --> O
    O --> U
    U --> M
    C -.-> I
    classDef fp32 fill:#d6eaf8,stroke:#2e6da4;
    classDef low fill:#fdebd0,stroke:#b9770e;
    class M,L,O,U fp32;
    class C,A,GR low;
```

蓝色是 FP32，橙色是低精度。

- **浮点格式**：16 位里指数多给 3 位（BF16）还是尾数多给 3 位（FP16），决定一个格式是范围宽还是精度高；FP8 的 E4M3 / E5M2 是同一个取舍压到 8 位（[第二章](#二浮点数的一般形式)、[第三章](#三指数位与尾数位的取舍为什么深度学习选范围)）。
- **master 权重**：权重的权威副本，FP32，4 B / 参数。优化器只改它，checkpoint 存的也是它（[第六章](#六混合精度训练)）。
- **权重副本**：前向、反向的 GEMM 读的是它。FP32 → BF16 按最近偶数舍入，相对误差不超过 $$2^{-8}$$；FP8 训练时是 1 B 的 E4M3，还要配 scale（[第七章](#七fp8-训练)）。
- **GEMM 与累加器**：输入是低精度，乘积在 Tensor Core 内部的 FP32 累加器里求和，结果再舍回低精度。累加器留在 BF16 的话，4096 个 1.0 相加得 256（[第五章](#五累加精度为什么-tensor-core-用-fp32-累加器)）。
- **激活**：BF16，每元素 2 B，混合精度省下的显存就在这里。残差相加、RMSNorm 的均方、softmax 的指数这几处先上转 FP32 再算（[第四章](#四数值在哪些地方丢失)）。
- **loss**：FP32 标量。FP16 训练把它乘上 $$S$$ 再反向，让梯度整体移进 FP16 的窗口；BF16 训练没有这一步（[第六章「FP16 的 loss scaling」一节](#3-fp16-的-loss-scaling)）。
- **梯度**：格式跟前向一致（BF16 / FP16），FP8 训练里，此前的混合方案用范围型的 E5M2，DeepSeek-V3 全部用 E4M3。激活梯度的典型分布是 $$[2^{-40}, 2^0]$$，FP16 最小只到 $$2^{-24}$$（[第三章](#三指数位与尾数位的取舍为什么深度学习选范围)）。
- **优化器状态 m、v**：Adam 的两个滑动平均，FP32，各 4 B / 参数，从第一步活到训练结束（[第六章「训练状态的字节数」一节](#5-训练状态的字节数)）。
- **更新**：$$\Delta w / w$$ 在 $$10^{-4}$$ 到 $$10^{-3}$$，低于 BF16 的单位舍入 $$2^{-8}$$，所以这一步必须在 FP32 的 master 上做（[第六章「为什么 master weights 不能省」一节](#2-为什么-master-weights-不能省一个具体数字)）。
- **推理**：没有 master、梯度和优化器状态。数值问题换成 attention logit 的量级、RMSNorm 的 $$\epsilon$$、两个 kernel 之间的差异和加法顺序（[第八章](#八推理中的数值)）。

图里的量大小差几个数量级，存在的时间也不同。下表按「训练状态每参数 16 B」那笔账的口径列出来，Llama-3-8B 的参数量取 8.03B：

| 量 | 格式 | 大小 | 何时产生、活多久 | 训练时 | 推理时 |
|---|---|---|---|---|---|
| master 权重 | FP32 | 4 B / 参数（Llama-3-8B：32.12 GB） | 初始化时创建，每步被优化器改写，写进 checkpoint | 有 | 没有 |
| 权重副本 | BF16（FP8 训练：E4M3，1 B） | 2 B / 参数（16.06 GB） | 训练：由 master 转出，master 更新后重转；推理：加载后一直在 | 有 | 有，推理时它就是权重 |
| 激活 | BF16 | 2 B / 元素，随 batch × 序列长 × 层数增长 | 前向产生；训练时留到反向用完，推理时下一层算完即释放 | 有 | 有 |
| GEMM 累加器 | FP32 | 不占显存，在 Tensor Core 内部 | 一个输出元素的累加期间 | 有 | 有 |
| 梯度 | BF16（FP16 / E5M2） | 2 B / 参数（16.06 GB） | 反向产生，优化器用完后清零 | 有 | 没有 |
| Adam 的 m、v | FP32 | 各 4 B / 参数（共 64.24 GB） | 第一步创建，活到训练结束，写进 checkpoint | 有 | 没有 |
| loss 放大系数 S | FP32 标量 | 一个数 | `GradScaler` 持有，每步可能减半或翻倍 | 仅 FP16 训练 | 没有 |
| KV cache | BF16 | Llama-3-8B：128 KiB / token | prefill / decode 时逐 token 追加，请求结束后释放 | 没有 | 有 |

Table: 一步训练与一次推理里各个量的格式、大小与存活时间

训练时每参数的 16 B 是表里按参数计的四行之和：master 4 + 副本 2 + 梯度 2 + m、v 各 4，$$4 + 2 + 2 + 4 \times 2 = 16$$；推理时每参数只剩 2 B，另加随请求变化的激活与 KV cache。

### 1. 本文的写法与约定

这个问题的答案不需要任何"经验"，只需要把浮点数的定义写出来、把几个真实的量级代进去。本篇的写法和前几篇一样：公式 → 代入真实数字 → 得到结论 → 这个结论对系统意味着什么。第二到八章的数字是从格式定义推出来的理论值，不是任何硬件的实测；第九章的四段代码各附一份在 CPU 上运行的输出。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 浮点数的一般形式 | 三段位与四类编码<br/>九种格式的位布局<br/>一个直观的比较 |
| 三 | 指数位与尾数位的取舍 | 固定 16 位的两种分法<br/>训练中的数跨多少个数量级<br/>为什么深度学习选范围 |
| 四 | 数值在哪些地方丢失 | 大数吃小数<br/>长求和的误差积累<br/>softmax 的指数溢出<br/>方差计算中的相消 |
| 五 | 累加精度 | k = 4096 的点积在 BF16 中累加会怎样（4096 个 1.0 的手算）<br/>FP8 Tensor Core 的累加精度 |
| 六 | 混合精度训练 | 三要素<br/>master weights 为什么不能省<br/>loss scaling<br/>BF16 为什么不需要<br/>训练状态的字节数 |
| 七 | FP8 训练 | E4M3 与 E5M2 的分工<br/>per-tensor 与 delayed scaling<br/>DeepSeek-V3 的分块量化<br/>4 位浮点：E2M1、MXFP4 与 NVFP4 |
| 八 | 推理中的数值 | attention logit 的增长与 QK-norm<br/>RMSNorm 的 ε<br/>两个 kernel 的数值差异<br/>随机性与可复现 |
| 九 | 实践 | 逐位构造各格式<br/>模拟 BF16 权重更新被吃掉<br/>GEMM 误差随 k 的增长<br/>`llm_cost.py` 的 dtype 表 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、浮点数的一般形式

### 1. 三段位与四类编码

任何 IEEE 754 风格的浮点格式都由三段位组成：1 位符号 $$s$$、$$E$$ 位指数 $$e$$、$$M$$ 位尾数 $$m$$。一个正规数（normal）的值是

$$
x = (-1)^s \cdot 1.m \cdot 2^{\,e - \text{bias}}, \qquad \text{bias} = 2^{E-1} - 1
$$

"$$1.m$$"里的 1 是隐含位，不占存储，所以 $$M$$ 位尾数实际提供 $$M+1$$ 位有效数字。指数字段的全 0 和全 1 被保留下来编码三类特殊值：

- 指数全 0、尾数非 0：次正规数（subnormal），$$x = (-1)^s \cdot 0.m \cdot 2^{1-\text{bias}}$$，没有隐含 1，用来填补最小正规数与 0 之间的空隙，但有效位数随数值减小而减少；
- 指数全 0、尾数全 0：$$\pm 0$$；
- 指数全 1、尾数全 0：$$\pm\infty$$；
- 指数全 1、尾数非 0：NaN。

由这三段位可以直接推出每种格式的四个关键量：

$$
\begin{aligned}
x_{\max} &= (2 - 2^{-M}) \cdot 2^{2^{E-1}-1} \\
x_{\min}^{\text{normal}} &= 2^{\,2 - 2^{E-1}} \\
x_{\min}^{\text{subnormal}} &= 2^{\,2 - 2^{E-1} - M} \\
\varepsilon &= 2^{-M}
\end{aligned}
$$

$$\varepsilon$$ 是机器精度：1 与比 1 大的下一个可表示数之间的距离。舍入到最近时，任何实数被表示后的相对误差不超过单位舍入 $$u = \varepsilon / 2$$。这两个数决定"精度"，$$E$$ 决定"范围"，两者在固定的总位数里此消彼长。

### 2. 九种格式的位布局

六种浮点格式的位域之间有"包含"关系：BF16 的位域就是 FP32 的高 16 位，TF32 是 FP32 在乘法器入口只保留高 10 位尾数，E5M2 的位域是 FP16 的高 8 位，只有 E4M3 是独立设计的指数结构。位域包含不等于"转换就是把低位扔掉"：转换按最近舍入，见表后 BF16 一条。

![六种浮点格式的位域：FP32 1/8/23、TF32 1/8/10（乘法器入口截尾数，内存仍 4 B）、BF16 1/8/7 = FP32 的高 16 位、FP16 1/5/10、E5M2 1/5/2 = FP16 的高 8 位、E4M3 1/4/3 独立设计](/img/in-post/floating-point-six-formats-bit-layout.svg)

把 $$E$$ 和 $$M$$ 代进上面的公式：

| 格式 | 符号/指数/尾数 | bias | 最大值 | 最小正规数 | 最小次正规数 | ε=2^-M | 有效十进制位 |
|---|---|---|---|---|---|---|---|
| FP32 | 1 / 8 / 23 | 127 | 3.40e38 | 1.18e-38 | 1.40e-45 | 1.19e-7 | ~7 |
| TF32 | 1 / 8 / 10 | 127 | 3.40e38 | 1.18e-38 | 1.15e-41 | 9.77e-4 | ~3 |
| FP16 | 1 / 5 / 10 | 15 | 65504 | 6.10e-5 | 5.96e-8 | 9.77e-4 | ~3 |
| BF16 | 1 / 8 / 7 | 127 | 3.39e38 | 1.18e-38 | 9.18e-41 | 7.81e-3 | ~2 |
| E4M3 | 1 / 4 / 3 | 7 | 448 | 1.56e-2 | 1.95e-3 | 0.125 | ~1 |
| E5M2 | 1 / 5 / 2 | 15 | 57344 | 6.10e-5 | 1.53e-5 | 0.25 | <1 |
| E2M1 | 1 / 2 / 1 | 1 | 6 | 1 | 0.5 | 0.5 | <1 |
| INT8 | 整数 | — | 127（-128） | 1（步长） | — | — | — |
| INT4 | 整数 | — | 7（-8） | 1（步长） | — | — | — |

Table: 常见浮点与整数格式的位分配、范围与精度

**说明**：

- **FP16** 的最大值 $$(2 - 2^{-10}) \cdot 2^{15} = 65504$$，最小正规数 $$2^{-14} \approx 6.1 \times 10^{-5}$$，最小次正规数 $$2^{-24} \approx 6 \times 10^{-8}$$。它的范围只有约 12 个十进制数量级。
- **BF16** 的位域是 FP32 的高 16 位：指数位与 FP32 完全相同，所以范围一样是 $$\sim 3.4 \times 10^{38}$$，最小正规数一样是 $$2^{-126}$$；代价是尾数只剩 7 位，$$\varepsilon = 2^{-7} \approx 0.0078$$，单位舍入 $$u = 2^{-8} \approx 0.0039$$。FP32 → BF16 的转换是**按低 16 位做最近偶数舍入**（`torch` 与硬件都如此），不是直接扔掉：1.005 的低 16 位超过一半，转 BF16 得 1.0078125，截断则得 1.0——两者都在一个 ulp 内，但方向不同，累加起来偏差不一样。硬件上这一步几乎免费。[ulp](# "tip: unit in the last place，最后一位的单位：一个数所在区间里相邻两个可表示数的间距")指的就是这个间距。
- **TF32** 不是一种内存格式。它是 Ampere 起 Tensor Core 接受 FP32 输入时在**乘法器入口**做的截断：把 23 位尾数截成 10 位（与 FP16 同精度），指数保留 8 位（与 FP32 同范围），乘积再用 FP32 累加。张量在显存里仍然是 32 位、4 字节，`torch.float32` 的 dtype 不变；开关是 `torch.backends.cuda.matmul.allow_tf32` 或 `torch.set_float32_matmul_precision("high")`。这意味着"FP32 [GEMM](# "tip: general matrix multiply，通用矩阵乘，C = A × B；线性层、attention 的投影都是它")"在默认开启 TF32 的框架里，输入精度其实只有 $$2^{-10}$$。
- **E4M3** 是 FP8 的"精度型"变体，但它偏离了 IEEE 惯例：指数全 1 不再保留给 inf，$$S.1111.110$$ 是合法的最大数 $$1.75 \times 2^{8} = 448$$，只有 $$S.1111.111$$ 一个编码（两个符号）留给 NaN。没有 inf 意味着溢出会被饱和（saturate）成 448 或直接变 NaN，取决于转换指令的模式。PyTorch 中的 dtype 名 `float8_e4m3fn` 里的 "fn" 就是 finite + NaN-only 的意思。
- **E5M2** 是 FP8 的"范围型"变体，与 FP16 共享指数结构（bias 15），可以看作 FP16 砍掉 8 位尾数，保留 IEEE 的 inf/NaN 约定：最大值 $$1.75 \times 2^{15} = 57344$$，最小正规数与 FP16 同为 $$6.1 \times 10^{-5}$$。它只有 3 位有效数字（含隐含位），$$\varepsilon = 0.25$$。
- **INT8 / INT4** 不是浮点，没有指数，所有可表示数等距分布。它们必须搭配一个（通常是 FP16/FP32 的）缩放因子 scale 才能表示实数，这个 scale 的粒度问题在[第七章](#七fp8-训练)和算法地图《高效推理与压缩》的[《训练后量化：误差模型、GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)里展开。

### 3. 一个直观的比较

浮点数在每个二进制数量级 $$[2^k, 2^{k+1})$$ 内均匀放 $$2^M$$ 个点，所以相邻可表示数的间距是 $$2^{k-M}$$，随数值大小成比例变化——这是"相对精度恒定"的来源。BF16 每个数量级放 128 个点，FP16 放 1024 个，E4M3 放 8 个，E5M2 放 4 个。而 INT8 在整个 $$[-128, 127]$$ 上只放 256 个等距点，对靠近 0 的小数没有任何额外照顾。

把它们画在同一根对数轴上：FP16 覆盖 $$[6 \times 10^{-8}, 6.5 \times 10^4]$$，BF16 覆盖 $$[9 \times 10^{-41}, 3.4 \times 10^{38}]$$，E4M3 覆盖 $$[2 \times 10^{-3}, 448]$$，E5M2 覆盖 $$[1.5 \times 10^{-5}, 5.7 \times 10^4]$$。

![各浮点格式可表示正数的范围（对数轴），浅色为次正规区，橙色带为训练中激活梯度的典型分布](/img/in-post/floating-point-formats-and-mixed-precision-ranges.svg)

图里的橙色带是[第三章](#三指数位与尾数位的取舍为什么深度学习选范围)要引用的激活梯度典型分布 $$[2^{-40}, 2^0]$$：它整段落在 BF16/FP32 的窗口中央，却有一大截伸出 FP16 的左端（次正规区甚至更低），而 E4M3 的整个窗口比这条带还窄。下面几节要回答的就是：一个 LLM 的权重、激活、梯度、优化器状态分别落在这根轴的哪一段，以及每一段需要多少个点。

## 三、指数位与尾数位的取舍：为什么深度学习选范围

### 1. 固定 16 位的两种分法

FP16 和 BF16 都是 16 位，差别只是把 3 位从尾数挪到了指数：

| | FP16 | BF16 |
|---|---:|---:|
| 指数位 / 尾数位 | 5 / 10 | 8 / 7 |
| 有效位数（含隐含位） | 11 | 8 |
| 单位舍入 $$u$$ | $$2^{-11} \approx 4.9 \times 10^{-4}$$ | $$2^{-8} \approx 3.9 \times 10^{-3}$$ |
| 正规数的指数范围 | $$[-14, 15]$$，30 个二进制数量级 | $$[-126, 127]$$，254 个 |
| 最小正规数 | $$6.10 \times 10^{-5}$$ | $$1.18 \times 10^{-38}$$ |
| 最大值 | 65504 | $$3.39 \times 10^{38}$$ |

Table: 固定 16 位的两种分法：FP16 与 BF16

- 精度：有效位差 3 位，相对精度差 $$2^3 = 8$$ 倍。这就是开头问题里"BF16 的相对精度只有 FP16 的 1/8"的来源。
- 范围：FP16 的次正规数再往下多 10 个二进制数量级，到 $$2^{-24}$$ 为止。两者范围差 $$2^{224}$$ 倍——这个数字本身没有意义，有意义的是训练里的数落不落在窗口里。

### 2. 训练中的数跨多少个数量级

一次训练迭代中至少有四类张量：权重、激活、激活梯度、权重梯度。Micikevicius 等 2017 在提出混合精度训练时给出了一个典型网络的激活梯度直方图：大部分值分布在 $$2^{-40}$$ 到 $$2^{0}$$ 之间，其中相当一部分低于 FP16 的最小正规数 $$2^{-14}$$，甚至低于最小次正规数 $$2^{-24}$$。这不是特例：反向传播中梯度是链式乘积，经过几十层之后量级漂移几个十进制数量级是常态；而在同一个张量内部，不同通道的梯度差三四个数量级也是常态。

与此相对，深度学习对**相对精度**的需求非常低。权重初始化本身就是随机的，训练过程中每步更新带来的相对变化在 $$10^{-3}$$ 量级；SGD（stochastic gradient descent，随机梯度下降） 本身是一个带噪声的优化过程，前向和反向计算中引入 $$0.4\%$$（$$2^{-8}$$）的相对舍入噪声，只是在已有的 mini-batch 噪声上再叠一层小得多的噪声。大量的经验（Kalamkar 等 2019 对 BF16 训练的系统研究）表明，前向与反向的矩阵乘用 8 位有效数字，模型的收敛曲线与 FP32 基本重合。

| 量 | 典型量级 | 在 FP16 的窗口里吗 | 对格式的要求 |
|---|---|---|---|
| 权重 | 0.02 到 $$O(1)$$ | 在 | 都不高 |
| 激活 | norm 之后 RMS 约为 1 | 在 | 都不高 |
| 激活梯度 | $$2^{-40}$$ 到 $$2^{0}$$（Micikevicius 等 2017） | 相当一部分低于 $$2^{-14}$$，一部分低于 $$2^{-24}$$ | 范围 |
| 权重更新 $$\Delta w / w$$ | $$10^{-4}$$ 到 $$10^{-3}$$ | 在 | 精度：要比 $$10^{-4}$$ 小得多的单位舍入 |

Table: 一步训练里四类量的量级与它们对格式的要求

前三行是前向与反向，最后一行是权重更新。

所以取舍很清楚：训练需要范围，不太需要精度。3 位尾数换 3 位指数，让梯度不需要任何缩放就能直接落进可表示区间，同时 BF16 与 FP32 的转换只是对低 16 位做一次舍入。这就是核心问题前半部分的答案：**BF16 不是"精度更差却被选中"，而是它把精度花在了训练不需要的地方省下来，换成了训练需要的范围**。

### 3. 答案的另一半

但"前向反向不需要精度"不等于"训练的每一步都不需要精度"。有一个环节对精度极其敏感，就是权重更新 $$w \leftarrow w + \Delta w$$。[第六章「为什么 master weights 不能省」一节](#2-为什么-master-weights-不能省一个具体数字)会给出具体数字：$$\Delta w / w$$ 的量级低于 BF16 的单位舍入，直接在 BF16 中做这一步，更新会被舍回原值。这是核心问题后半部分的答案，也是"FP32 master weights"存在的全部理由。

## 四、数值在哪些地方丢失

### 1. 大数吃小数

浮点加法要先把两个数对齐到同一个指数，再加尾数。当两个数相差超过 $$2^{M+1}$$ 倍时，小的那个在对齐后会完全移出尾数窗口。FP16 中：

$$
10^4 + 1 \;\to\; 10^4
$$

因为 $$10^4$$ 落在 $$[2^{13}, 2^{14})$$，这个区间内 FP16 相邻可表示数的间距是 $$2^{13-10} = 8$$，加 1 不足半个间距，舍回 10000。把对齐过程逐位写出来，"移出尾数窗口"是字面意义的：

![FP16 下 10^4 + 1 的逐位对齐：10^4 = 1.0011100010 × 2^13，1 右移 13 位后唯一的有效位落在 10 位尾数窗口外，窗口外 = 1/8 ulp < 1/2 ulp，舍入后仍是 10^4](/img/in-post/floating-point-formats-and-mixed-precision-fp16-align.svg)

同一个例子在 BF16 中更糟：间距是 $$2^{13-7} = 64$$，10000 本身就不可表示（会被存成 9984 或 10048），加 1 到加 31 都没有任何效果。

这个现象在 LLM 里的直接体现就是残差流：$$h_{l+1} = h_l + f(h_l)$$，几十层累加后 $$h_l$$ 的量级可能是 $$f(h_l)$$ 的几十上百倍，如果残差流本身存成 BF16，后面层的贡献会被系统性地吃掉低位。这是很多训练框架把残差流的加法在 FP32 中完成的原因。

### 2. 长求和的误差积累

对 $$n$$ 个数依次相加，每次加法引入至多 $$u$$ 的相对误差。最坏情况下误差以线性累积：

$$
\left| \text{fl}\Big(\sum_{i=1}^{n} x_i\Big) - \sum_{i=1}^{n} x_i \right| \le (n-1)\, u \sum_{i=1}^{n} |x_i| + O(u^2)
$$

即朴素求和的误差界是 $$O(n u)$$。如果舍入误差是独立随机的，实际误差按随机游走增长，量级是 $$O(\sqrt{n}\, u)$$。两个改进方向：

- **pairwise（树形）求和**：把数组两两配对相加，再对结果两两配对，递归深度 $$\log_2 n$$，每个元素只经过 $$\log_2 n$$ 次加法，误差界是 $$O(u \log n)$$；
- **Kahan 补偿求和**：用一个额外变量记录每次加法丢掉的低位，下一次加回去，误差界是 $$O(u)$$，与 $$n$$ 无关，代价是每个元素 4 次浮点运算。

GPU 上的归约天然接近 pairwise：一个 block 内的 reduce 是 warp shuffle 树，block 之间再做一层树；一个 $$n = 4096$$ 的求和在硬件上的实际累加深度大约是 $$\log_2 4096 = 12$$ 而不是 4096。这是为什么同样用 FP32 累加，GPU 上的 `sum()` 结果往往比 CPU 上的顺序循环更接近真值，也是为什么两者的结果不会逐位相同。

### 3. softmax 的指数溢出

attention 的 softmax 是 $$\text{softmax}(x)_i = e^{x_i} / \sum_j e^{x_j}$$。$$e^x$$ 在 FP16 中溢出的条件是

$$
e^{x} > 65504 \iff x > \ln 65504 \approx 11.09
$$

11.09 是一个非常小的阈值：attention logit 是 $$q \cdot k / \sqrt{d_{head}}$$，训练后期超过 11 是家常便饭（[第八章「attention logit 的增长与 QK-norm」一节](#1-attention-logit-的增长与-qk-norm)讨论 logit 增长）。BF16 和 FP32 的阈值是 $$\ln(3.4 \times 10^{38}) \approx 88.7$$，宽松得多但也不是不可能。标准解法是利用 softmax 的平移不变性，先减去最大值：

$$
\text{softmax}(x)_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \qquad m = \max_j x_j
$$

减完之后指数的自变量全部 $$\le 0$$，分子在 $$(0, 1]$$ 内不会溢出；分母至少有一项是 1，不会下溢成 0。

FlashAttention 一类 kernel 使用的 online softmax（Milakov 与 Gimelshein 2018）把这个技巧变成了可以分块累加的形式：处理到第 $$t$$ 块时维护当前最大值 $$m_t$$ 与分母 $$\ell_t$$，遇到新块的最大值 $$m'$$ 时更新

$$
m_{t+1} = \max(m_t, m'), \qquad \ell_{t+1} = \ell_t \cdot e^{m_t - m_{t+1}} + \sum_{j \in \text{block}} e^{x_j - m_{t+1}}
$$

这个重缩放（rescale）常被当作"为了分块而付出的代价"来讲，但它首先是数值动机：如果不随时相对于当前最大值重缩放，分块内的 $$e^{x_j}$$ 就没有溢出保护。[《Attention 变体与 KV cache》的「FlashAttention 的 IO 复杂度」一节](/attention-variants-and-kv-cache.html#2-flashattention-的-io-复杂度)讨论过它的访存收益，这里补上它的数值前提。

### 4. 方差计算中的相消

方差有两个数学上等价的公式：

$$
\text{Var}(x) = \mathbb{E}[x^2] - (\mathbb{E}[x])^2 = \mathbb{E}\big[(x - \mathbb{E}[x])^2\big]
$$

前者只需要一遍扫描，但在浮点中是灾难性相消的教科书案例：如果 $$x \approx 1000 \pm 1$$，则 $$\mathbb{E}[x^2] \approx 10^6$$，方差约 1，需要从两个 $$10^6$$ 量级的数相减得到一个 $$10^0$$ 量级的结果，损失 6 位有效数字——FP32 只有 7 位，结果基本是噪声；BF16 只有 2–3 位，结果直接是负数或 0。Welford 1962 的在线算法维护运行均值 $$\mu_t$$ 与偏差平方和 $$M_t$$：

$$
\mu_t = \mu_{t-1} + \frac{x_t - \mu_{t-1}}{t}, \qquad M_t = M_{t-1} + (x_t - \mu_{t-1})(x_t - \mu_t)
$$

每一步只做小量级的差，没有相消。LayerNorm 的 CUDA 实现（包括 apex 与 PyTorch 自带的）都用 Welford 或它的分块并行版本。

RMSNorm 是 Llama、DeepSeek、Qwen 一类模型的选择，它只算均方 $$\frac{1}{d}\sum x_i^2$$ 不减均值，没有相消问题，但仍然是一个 $$d = 4096$$ 到 $$8192$$ 项的求和，且后面要接 $$1/\sqrt{\cdot + \epsilon}$$。如果用 BF16 累加，按上一小节的估算，$$\sqrt{4096} \cdot 2^{-8} \approx 0.25$$ 的相对噪声会直接乘进整层输出。所以几乎所有实现都把 BF16 输入上转 FP32 计算均方与倒数平方根，再把归一化后的结果转回 BF16——这是一个访存量不变、计算量微不足道、但对数值至关重要的选择。

## 五、累加精度：为什么 Tensor Core 用 FP32 累加器

### 1. k = 4096 的点积在 BF16 中累加会怎样

一个 GEMM 输出元素是长度 $$k$$ 的点积 $$\sum_{i=1}^{k} a_i b_i$$。Llama-3-8B 的 $$W_Q$$ 输入维度 $$k = d = 4096$$，FFN 的 down 投影 $$k = d_{ff} = 14336$$。假设各项 $$a_i b_i$$ 量级相近为 $$p$$，考虑部分和的增长：

- 各项符号随机时，部分和量级增长到 $$\sqrt{k} \cdot p = 64p$$；
- 各项符号相同时（比如 ReLU/SwiGLU 后的激活乘正权重列），部分和增长到 $$k \cdot p = 4096 p$$。

在后一种情况下，累加到最后时，部分和比新加进来的项大 $$2^{12}$$ 倍。按[第四章「大数吃小数」一节](#1-大数吃小数)的分析，新项在对齐后要右移 12 位；BF16 的有效位只有 8 位，右移 12 位后一位都不剩，新项的贡献被完全舍掉。

实际上等不到最后。取最简单的同号情形：$$a_i b_i$$ 全是 1.0，把 4096 个 1.0 依次加进一个 BF16 的累加器。BF16 有 8 位有效数字，部分和落在 $$[2^e, 2^{e+1})$$ 时相邻可表示数的间距是 $$2^{e-7}$$：

| 已经加了几项 | 部分和 | 这一段的间距 | 再加一个 1.0 |
|---:|---:|---:|---|
| 1 到 127 | 1 到 127 | 不超过 0.5 | 精确 |
| 128 到 255 | 128 到 255 | 1 | 精确，正好走一格 |
| 256 | 256 | 2 | 257 在 256 与 258 的正中间，按偶数舍入回到 256 |
| 257 到 4096 | 256 | 2 | 每次都舍回 256 |

Table: 把 4096 个 1.0 依次加进 BF16 累加器：部分和到 256 就不再增长

第 257 项起的 3840 个 1.0 全部被吃掉，结果是 256，真值 4096 的 1/16。规律是：有效位数为 $$p$$ 的格式里逐项累加同样大小的数，部分和到该数的 $$2^p$$ 倍就停住。

| 累加器的格式 | 有效位数 $$p$$ | 部分和停在 | 4096 个 1.0 的和 |
|---|---:|---:|---:|
| BF16 | 8 | $$2^{8} = 256$$ | 256 |
| FP16 | 11 | $$2^{11} = 2048$$ | 2048 |
| FP32 | 24 | $$2^{24} = 16{,}777{,}216$$ | 4096（精确） |

Table: 三种累加器对 4096 个 1.0 求和的结果

> [!NOTE] Java 经验参照：用 float 累加，与换成 double 累加器
> Java 的 `float` 就是 FP32，同一件事在 24 位有效数字上照样发生，只是来得晚：`float sum = 0; for (int i = 0; i < 10_000_000; i++) sum += 0.1f;` 得到 1087937.0，而不是 1000000。部分和越过 524288（$$2^{19}$$）以后间距是 0.0625，加进来的 0.1 只能记成 0.125。把 `sum` 声明成 `double`、元素仍然是 `float`，结果是 1000000.0149，剩下的 0.0149 是 `0.1f` 自己的表示误差乘了一千万次。Tensor Core 做的是同一个改动：输入留在低精度，只把累加器换成高精度。对不上的是成本：Java 里换成 `double` 要多 4 字节的变量；GEMM 的累加器在 Tensor Core 内部，不占显存，结果写回时仍舍成 BF16。

即便是随机符号的情形，$$2^6 = 64$$ 倍的量级差也让每个新项只剩 2 位有效数字。用 $$O(\sqrt{k} u)$$ 估算总相对误差：$$64 \times 2^{-8} = 0.25$$。**一个 BF16 累加的 4096 维点积，随机符号时相对误差的估计上限是 25%（[第九章](#3-gemm-误差随-k-的增长)对高斯输入实测 7.2%），同号时像上面的例子一样直接差出倍数，不可用。** 在 FP32 中累加，同样的估算给出 $$64 \times 2^{-24} \approx 4 \times 10^{-6}$$，远低于 BF16 输入本身的表示误差，可以忽略。

这就是为什么"BF16 GEMM"从来不是真正全程 BF16：BF16 输入的 Tensor Core GEMM 在 FP32 累加器里求和（FP16 输入另有 FP16 累加一档，通常也选 FP32），最后由 epilogue 把 FP32 结果舍成 BF16 写回。输入精度 8 位、累加精度 24 位，是这个组合让 BF16 GEMM 的输出误差停留在输入表示误差的量级（约 $$2^{-8}$$），而不随 $$k$$ 增长。[第八章「两个 kernel 的数值差异应该有多大」一节](#3-两个-kernel-的数值差异应该有多大)判断 kernel 差异时会用到这个结论。

### 2. FP8 Tensor Core 的累加精度

Hopper 的 FP8 Tensor Core（`wgmma` 指令）名义上也可以用 FP32 累加，但 DeepSeek-V3 的技术报告（DeepSeek-AI 2024）指出，在 H800 上 FP8 GEMM 的累加实际上只保留约 14 位有效精度，而不是完整的 24 位。这个差别在 BF16 GEMM 里无关紧要，在 FP8 GEMM 里却很致命：把上面的估算重做一遍，$$k = 4096$$、随机符号，$$64 \times 2^{-14} \approx 0.4\%$$，已经与 BF16 输出的表示误差同量级；如果是同号累加，或者 $$k = 14336$$、甚至 MoE 的 $$k = 7168$$ 再乘专家数，误差就会超过 FP8 输入本身带来的误差，成为主导项。报告的原话是，对 $$k = 4096$$ 的随机数据，这个截断会带来接近 2% 的相对误差。

DeepSeek-V3 的解法是**分段提升（promotion）**：Tensor Core 每累加 $$N_C = 128$$ 个 $$k$$ 方向的元素（对 FP8 `wgmma` 的 $$k = 32$$ 来说就是每 4 条 WGMMA 指令），就把累加器里的部分和搬到 CUDA core 的 FP32 寄存器上加进最终结果，然后清零 Tensor Core 累加器重新开始。这样 14 位精度的累加深度被限制在 128 项以内（$$\sqrt{128} \times 2^{-14} \approx 7 \times 10^{-4}$$），跨段的累加在真正的 FP32 中完成。128 这个数字同时也是它分块量化的块大小（[第七章](#3-deepseek-v3分块-scale-与累加周期配合)），两者对齐后，每一段的反量化 scale 乘法也可以在搬到 CUDA core 的同时完成。代价是 Tensor Core 与 CUDA core 之间的数据搬运和 CUDA core 的额外 FMA（fused multiply-add，融合乘加指令），报告称通过与 WGMMA 的重叠把这部分开销控制在可接受范围。

## 六、混合精度训练

### 1. 三要素

Micikevicius 等 2017 提出的混合精度训练包含三个部件，后来所有 FP16/BF16 训练（Megatron、DeepSpeed、PyTorch AMP（automatic mixed precision，部分算子用低精度跑））都是这三件事的变体：

1. **FP32 master weights**：权重的权威副本用 FP32 保存，每步更新作用于它；前向反向使用的是它的低精度副本；
2. **低精度前向与反向**：GEMM 输入用 FP16/BF16，累加用 FP32（上一节），激活以低精度保存，梯度以低精度计算；
3. **loss scaling**：只对 FP16 需要，把 loss 乘一个大常数再反向传播，让梯度整体平移到 FP16 的可表示范围内，更新前再除回去。

第 2 点节省的是激活的显存与 GEMM 的时间——这是混合精度的全部收益来源。第 1 点和第 3 点都是为了让第 2 点不破坏收敛而付出的代价。把一步迭代中每个张量的精度标出来，就能看到低精度只出现在环路的中段，权重的"权威副本"与更新始终留在 FP32：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：混合精度一步迭代的精度标注：低精度只出现在环路中段，master weights 与更新始终留在 FP32
flowchart TB
    master["FP32 master weights w"]
    cast["<b>cast 为 BF16/FP16 副本</b><br/>(FP32 → BF16 对低 16 位舍入)"]
    fwd["<b>前向 GEMM</b><br/>输入 BF16, Tensor Core 累加 FP32, 输出 BF16"]
    loss["loss (FP32 标量)"]
    scale["× S  仅 FP16 需要 loss scaling"]
    bwd["<b>反向 GEMM</b><br/>激活梯度、权重梯度均为 BF16"]
    grad["低精度梯度 g·S"]
    unscale["<b>转 FP32, ÷ S</b><br/>检查 inf/NaN, 有则跳过本步"]
    opt["<b>Adam 更新 (全 FP32)</b><br/>m, v 更新, w ← w + Δw"]
    master --> cast --> fwd --> loss --> scale --> bwd --> grad --> unscale --> opt --> master
    fwd -.->|"保存的激活 (BF16)"| bwd
    classDef fp32 fill:#d6eaf8,stroke:#2e6da4;
    classDef low fill:#fdebd0,stroke:#b9770e;
    classDef fp16only fill:#f5f5f5,stroke:#999,stroke-dasharray:4 3;
    class master,loss,unscale,opt fp32;
    class cast,fwd,bwd,grad low;
    class scale fp16only;
```

蓝色节点全程 FP32，橙色节点是低精度；虚线框的 loss scaling 只在 FP16 路径上存在，BF16 训练直接把它拆掉（[「BF16 为什么不需要」一节](#4-bf16-为什么不需要)）。

### 2. 为什么 master weights 不能省：一个具体数字

Adam 的更新量是 $$\Delta w = -\eta \cdot \hat m / (\sqrt{\hat v} + \epsilon)$$。经过偏置修正后 $$\hat m / \sqrt{\hat v}$$ 的量级接近 1（它本质上是梯度的符号加上一点幅度信息），所以 $$\lvert \Delta w\rvert \approx \eta$$。LLM 预训练的峰值学习率典型值是 $$10^{-4}$$ 到 $$3 \times 10^{-4}$$（Llama 3 的 8B 用 $$3 \times 10^{-4}$$，405B 用 $$8 \times 10^{-5}$$），衰减阶段更小；权重本身的量级是初始化标准差 $$\sigma \approx 0.02$$ 到 $$O(1)$$（norm 的 gain）。因此单步更新的**相对**量级 $$\lvert \Delta w / w\rvert$$ 大致在 $$10^{-4}$$ 到 $$10^{-3}$$。

BF16 的单位舍入是 $$u = 2^{-8} \approx 0.0039$$：任何相对变化小于 $$u$$ 的更新，在舍入到最近时都会被舍回原值。取 $$w = 1.0$$、$$\Delta w = 0.001$$：

$$
\text{fl}_{\text{BF16}}(1.0 + 0.001) = 1.0
$$

因为 BF16 在 $$[1, 2)$$ 内相邻可表示数的间距是 $$2^{-7} = 0.0078125$$，1.001 距 1.0 比距 1.0078 近得多，被舍回 1.0。**这一步更新彻底消失，不是变小，是变成零。** 而且会连续消失：只要每步 $$\Delta w$$ 都不到 0.0039，一万步之后 $$w$$ 仍然是 1.0，尽管 FP32 中它早已走到 11.0。对比 FP16：间距是 $$2^{-10} \approx 0.000977$$，$$1.001$$ 会被舍成 $$1.000977$$，虽然有 2.3% 的误差但更新保留了下来。这就是核心问题后半部分的答案：**BF16 用在权重更新上，会让 $$\eta \lesssim 4 \times 10^{-3}$$ 的所有更新在 $$O(1)$$ 量级的权重上归零；对 $$0.02$$ 量级的权重，阈值相应降到 $$8 \times 10^{-5}$$，训练后期的小学习率同样会撞上。** FP32 master weights 的单位舍入是 $$2^{-24} \approx 6 \times 10^{-8}$$，比任何合理的 $$\Delta w / w$$ 小四个数量级以上，更新可以精确积累。

替代方案：**随机舍入（stochastic rounding）**以 $$\Delta w / \text{spacing}$$ 的概率向上舍、否则向下舍，让舍入结果的期望等于真值，从而在多步平均意义上保留小更新（Gupta 等 2015）。它可以让纯 BF16 权重的训练大体收敛，但方差更大，主流框架没有采用，FP32 master 仍是默认。

### 3. FP16 的 loss scaling

FP16 的最小正规数是 $$2^{-14} \approx 6.1 \times 10^{-5}$$，最小次正规数 $$2^{-24} \approx 6 \times 10^{-8}$$。[第三章](#三指数位与尾数位的取舍为什么深度学习选范围)提到的梯度直方图里，大量激活梯度落在 $$2^{-24}$$ 以下——它们在 FP16 中变成 0，反向传播经过这些位置的信息直接断掉。另一边，FP16 的上界 65504 又离前向激活的典型量级不远。梯度的分布与 FP16 的窗口错位：梯度太小，窗口太高。

loss scaling 的做法是把 loss 乘 $$S$$（如 $$2^{16}$$）再反向，链式法则让所有梯度线性放大 $$S$$ 倍，整体平移进窗口；在更新权重之前把梯度除以 $$S$$（在 FP32 中进行，因为 master weights 是 FP32）。$$S$$ 太小则下溢没有解决，太大则梯度溢出成 inf。**动态 loss scaling** 自动调节：每步检查梯度里有没有 inf/NaN，有则跳过本步更新并把 $$S$$ 减半；连续 $$N$$ 步（PyTorch `GradScaler` 默认 2000）没有溢出则把 $$S$$ 加倍。它让 $$S$$ 始终逼近"刚好不溢出"的最大值，把 FP16 的 30 个二进制数量级尽量对准梯度的分布。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：动态 loss scaling 的流程：有 inf / NaN 则跳步并减半 S，连续正常 growth_interval 步则翻倍
flowchart TB
    bwd["反向结束, 得到 FP16 梯度 g·S"]
    chk{"g·S 中有 inf / NaN ?"}
    skip["<b>跳过本步更新</b><br/>• S ← S / 2<br/>• 连续正常步数 n ← 0"]
    upd["<b>g ← (g·S) / S, 在 FP32 中</b><br/>• 正常更新 master weights<br/>• n ← n + 1"]
    grow{"n ≥ growth_interval<br/>(默认 2000) ?"}
    dbl["<b>S ← S × 2</b><br/>n ← 0"]
    keep["S 不变"]
    nxt["下一步迭代"]
    bwd --> chk
    chk -->|"是"| skip --> nxt
    chk -->|"否"| upd --> grow
    grow -->|"是"| dbl --> nxt
    grow -->|"否"| keep --> nxt
    classDef bad fill:#fadbd8,stroke:#c0392b;
    classDef good fill:#d5f5e3,stroke:#1e8449;
    class skip bad;
    class upd,dbl good;
```

$$S$$ 的轨迹因此是锯齿形：每 2000 步翻一倍地试探上限，撞到 inf 就立刻减半并丢掉这一步。代价是每步一次全局的 inf 检查（一次 all-reduce 级别的同步）和偶尔的跳步。

### 4. BF16 为什么不需要

BF16 的最小正规数与 FP32 相同，都是 $$2^{-126} \approx 1.2 \times 10^{-38}$$；最大值 $$3.39 \times 10^{38}$$，也几乎与 FP32 的 $$3.40 \times 10^{38}$$ 相同。梯度的分布无论怎样漂移，实际训练中都落在这个窗口里，没有需要平移的理由，loss scaling 整套机制（缩放、检查、跳步、同步）全部省掉。严格说两个边界并不完全一样：BF16 尾数短，非正规数只覆盖到约 $$9 \times 10^{-41}$$（FP32 到 $$1.4 \times 10^{-45}$$），所以 `torch.tensor(1e-42).bfloat16()` 是 0；FP32 的最大值 $$3.4028 \times 10^{38}$$ 转 BF16 会舍成 inf。它们只是离训练中会出现的数值远得没有实际意义。这也是 A100 之后 BF16 迅速取代 FP16 的原因：它不是精度更好，而是少了一个需要调参、会引入跳步和同步的子系统。

### 5. 训练状态的字节数

混合精度 + Adam 下每个参数需要保存的东西：

| 项 | 字节 / 参数 |
|---|---|
| BF16 权重副本（前向反向用） | 2 B |
| BF16 梯度 | 2 B |
| FP32 master weights | 4 B |
| FP32 Adam 一阶矩 m | 4 B |
| FP32 Adam 二阶矩 v | 4 B |
| **合计** | **16 B / 参数** |

Table: 混合精度 + Adam 下每参数的字节数

注意纯 FP32 训练（权重 4 + 梯度 4 + m 4 + v 4）也是 16 字节：混合精度**没有**减少训练状态的显存，它减少的是激活显存和 GEMM 时间。乘上三个模型的参数量：

$$
\begin{aligned}
\text{Llama-3-8B:}\quad & 8.03 \times 10^9 \times 16 = 128.5\ \text{GB} \\
\text{Llama-3-70B:}\quad & 70.554 \times 10^9 \times 16 = 1128.9\ \text{GB} \approx 1.13\ \text{TB} \\
\text{DeepSeek-V3:}\quad & 671 \times 10^9 \times 16 = 10736\ \text{GB} \approx 10.7\ \text{TB}
\end{aligned}
$$

这三个数字还没有算任何激活。一张 H100 是 80 GB：8B 模型的训练状态就已经超过一张卡，70B 至少需要 15 张卡只放状态，671B 需要 135 张。这就是 ZeRO（Rajbhandari 等 2020）与 FSDP 存在的理由——把这 16 字节中的优化器状态（8 字节）、梯度（2 字节）、权重（2+4 字节）分片到数据并行组的各个 rank 上。怎么切、切完通信量多少，不在本篇范围；本篇只负责算出"不切就放不下"。

顺带算一个变体：DeepSeek-V3 报告 3.3.3 节把 Adam 的 $$m$$、$$v$$ 改为 BF16（各 2 B），但 master weights **与用于 batch 累积的梯度都保留 FP32**（各 4 B）；GEMM 输入用的 FP8 权重副本按 1 B 记，合计 $$1 + 4 + 4 + 2 + 2 = 13$$ 字节/参数，671B 约 8.7 TB。这种"优化器状态降精度"之所以可行，是因为 $$m$$、$$v$$ 只是梯度的滑动平均，对它们做 $$2^{-8}$$ 的相对舍入不会像对权重那样累积——它们每一步都被新梯度以 $$1 - \beta$$ 的权重覆盖一部分。

## 七、FP8 训练

### 1. E4M3 与 E5M2 的分工

FP8 有两个变体，恰好对应训练里两类性质不同的张量：

- **权重与激活**：分布相对集中（经过 norm 之后激活的 RMS 约为 1，权重约为 $$\sigma$$），动态范围不大，但直接决定前向输出的质量。用精度型的 **E4M3**：4 位有效数字（含隐含位），范围 $$[2^{-9}, 448]$$，配合 per-tensor 或分块 scale 把张量的最大值对齐到 448 附近。
- **梯度**：量级跨度大（[第三章](#三指数位与尾数位的取舍为什么深度学习选范围)），而对精度的要求更低——梯度本身就是噪声估计。用范围型的 **E5M2**：指数结构与 FP16 相同，含次正规数的范围是 $$[2^{-16}, 57344]$$，只有 3 位有效数字。

前向 GEMM 的两个输入都是 E4M3；反向计算权重梯度 $$\nabla W = X^\top \nabla Y$$ 与激活梯度 $$\nabla X = \nabla Y W^\top$$ 时，一个输入是 E4M3 的激活或权重，另一个是 E5M2 的输出梯度。Hopper 的 FP8 Tensor Core 支持两种格式的任意组合作为两个输入。这是 NVIDIA 等此前工作的混合方案；DeepSeek-V3 的技术报告写明它所有张量都用 E4M3。

### 2. per-tensor scaling 与 delayed scaling

E4M3 的范围只有 5 个十进制数量级，任何真实张量都要先乘一个 scale 才能放进去。最简单的是 **per-tensor scaling**：整个张量共享一个 $$s = 448 / \text{amax}(x)$$，量化 $$\tilde x = \text{fl}_{\text{E4M3}}(s \cdot x)$$，GEMM 之后再把两个输入的 scale 乘回去。问题是 amax 需要先扫一遍张量才能得到，这意味着每个 GEMM 之前多一次全张量的读取，而 FP8 训练的收益恰恰在于省访存。

Transformer Engine 使用 **delayed scaling**：不用当前张量的 amax，而是用这个张量在过去若干步（默认记录最近 1024 步的历史）的 amax 的最大值或最近值来确定本步的 scale，本步的 amax 在 GEMM 的 epilogue 里顺便算出来，更新历史供下一步用。这样量化与 GEMM 可以融合在一个 kernel 里，代价是当激活分布突变时，scale 落后一步，可能溢出（E4M3 无 inf，溢出饱和成 448 或变 NaN）。

```mermaid
%% 图：per-tensor scaling 与 delayed scaling：前者读两遍 x，后者用历史 amax 把量化与 GEMM 融合成一遍
flowchart TB
    subgraph pt["per-tensor scaling: 即时 amax"]
        direction TB
        p1["第 1 遍读 x: 求 amax_t"]
        p2["$$s_t = 448 / \text{amax}_t$$"]
        p3["第 2 遍读 x: 量化为 E4M3"]
        p4["FP8 GEMM"]
        p1 --> p2 --> p3 --> p4
    end
    subgraph ds["delayed scaling: 历史 amax"]
        direction TB
        h["<b>amax 历史窗口</b><br/>(最近 1024 步)"]
        s2["$$s_t$$ = 448 / max(历史)<br/>不读 x 即可得到"]
        q2["<b>唯一一遍读 x:</b><br/>量化 + FP8 GEMM 融合"]
        e2["epilogue 顺便算出 amax_t"]
        h --> s2 --> q2 --> e2
        e2 -->|"写入历史, 供第 t+1 步用"| h
    end
    classDef extra fill:#fadbd8,stroke:#c0392b;
    classDef fused fill:#d5f5e3,stroke:#1e8449;
    class p1 extra;
    class q2 fused;
```

左边多出的那一遍读取（红色）正是 FP8 想省掉的访存；右边用一个环路把 amax 的计算挪到上一步的 epilogue 里（绿色节点只读一遍 $$x$$），换来的是 $$s_t$$ 总是基于 $$t-1$$ 及更早的统计。

### 3. DeepSeek-V3：分块 scale 与累加周期配合

DeepSeek-V3 对激活使用 $$1 \times 128$$、对权重使用 $$128 \times 128$$ 的 scale 粒度，并每 128 个归约元素把部分和提升到 FP32。这里关注的是[第五章](#五累加精度为什么-tensor-core-用-fp32-累加器)解释的**累加误差控制**：块内有限精度的部分和不能一直累加下去，必须及时转入 FP32。

“为何缩小 scale 的作用范围、如何隔离离群值、沿 k 变化的 scale 为何要在累加中途乘回”属于量化问题，完整推导和对齐表在算法地图《高效推理与压缩》的[《训练后量化：误差模型、GPTQ、AWQ 与旋转》的「激活量化与离群值」一章](/post-training-quantization-gptq-awq-and-rotation.html#七激活量化与离群值)。分块量化同样可以服务训练，并非量化只发生在训练完成之后。

### 4. 从 FP8 到 4 位浮点：E2M1、MXFP4 与 NVFP4

FP8 把每个数从 2 字节降到 1 字节。2025 年起，权重又往下走了一步，到 4 位。4 位浮点的元素格式是 **E2M1**：1 位符号、2 位指数、1 位尾数，一共 16 个编码。

**E2M1 能表示哪些数。** 把[第二章的公式](#1-三段位与四类编码)代进去（bias 是 1，没有 inf 和 NaN）：

| 指数位 | 尾数位 0 | 尾数位 1 | 说明 |
|---|---:|---:|---|
| 00 | 0 | 0.5 | 次正规数 |
| 01 | 1 | 1.5 | $$2^0 \times 1.0$$、$$2^0 \times 1.5$$ |
| 10 | 2 | 3 | $$2^1 \times 1.0$$、$$2^1 \times 1.5$$ |
| 11 | 4 | 6 | $$2^2 \times 1.0$$、$$2^2 \times 1.5$$ |

Table: E2M1 的 8 个非负值（加上符号位共 15 个不同的数）

![E2M1 在数轴上能表示的 8 个非负值：0、0.5、1、1.5、2、3、4、6](/img/in-post/floating-point-e2m1-number-line.svg)

**说明**：

- 最大只到 6，最小的非零值是 0.5，相邻两个数的间隔从 0.5 到 2 不等。单独用它存不了任何实际的权重。
- 所以 4 位格式一定带**分块缩放**：把张量切成小块，每块配一个缩放因子 $$s$$，块里的数存成 $$x / s$$ 最接近的 E2M1 值。

**两种分块方式。**

| 格式 | 元素 | 一块多少个数 | 缩放因子 | 每个数平均占多少位 |
|---|---|---:|---|---:|
| MXFP4 | E2M1 | 32 | 8 位，只能是 2 的幂（E8M0） | $$4 + 8/32 = 4.25$$ |
| NVFP4 | E2M1 | 16 | 8 位的 E4M3，可以带小数；另加每张量一个 FP32 缩放 | $$4 + 8/16 = 4.5$$ |

Table: MXFP4 与 NVFP4 的分块方式

MXFP4 出自 OCP 的 Microscaling 规范（2023 年），NVFP4 是 NVIDIA 的变体。块更小、缩放因子带小数，块内最大的数就能更贴近 6，量化误差更小，代价是多 0.25 位。

**一块 4 个数的手算例子。** 为了能手算把块缩成 4 个数，权重是 0.031、−0.012、0.046、0.005。按 MXFP4 的规则，缩放因子取 2 的幂，并让块内最大的数除完不超过 6：$$s = 2^{-7} = 0.0078125$$。

| 原值 $$x$$ | $$x / s$$ | 最接近的 E2M1 值 | 存回去的值 | 相对误差 |
|---:|---:|---:|---:|---:|
| 0.031 | 3.97 | 4 | 0.03125 | +0.8% |
| −0.012 | −1.54 | −1.5 | −0.01172 | −2.3% |
| 0.046 | 5.89 | 6 | 0.04688 | +1.9% |
| 0.005 | 0.64 | 0.5 | 0.00391 | −21.9% |

Table: 一块 4 个权重按 MXFP4 量化的结果（手算例子）

**说明**：

- 大的数误差只有百分之一二，最小的 0.005 误差到了 22%：块里只有一个缩放因子，它是照着最大的数定的。
- 一块 4 个数占 $$4 \times 4 + 8 = 24$$ 位；真实的 MXFP4 一块 32 个数，占 $$32 \times 4 + 8 = 136$$ 位。
- 块内如果混进一个特别大的离群值，其余的数会全被压到 0 或 0.5。这是 4 位格式训练时要专门处理的问题。

**谁在用，用在哪一步。**

| 模型（时间） | 4 位格式用在哪里 | 怎么让模型适应 |
|---|---|---|
| gpt-oss（2025 年 8 月） | MoE 权重按 MXFP4 发布，attention、embedding 等保留高精度 | 训练结束后带着量化再训一段 |
| Nemotron 3 Super（2026 年 3 月） | 预训练阶段就用 NVFP4：权重、激活、梯度 | 方法见 NVFP4 预训练论文：随机 Hadamard 变换压离群值、随机舍入、少数层保留高精度 |
| DeepSeek-V4（2026 年 4 月） | 专家权重，以及 CSA 索引器的 QK 路径 | 后训练阶段做量化感知训练 |

Table: 三个模型把 4 位浮点用在哪里

[gpt-oss 的模型卡](https://arxiv.org/html/2508.10925)给的理由是：MoE 权重占总参数的 90% 以上，把它们量化到每参数 4.25 位，120B 的模型可以放进一张 80 GB 的卡。NVFP4 预训练的方法出自 [NVIDIA 的论文](https://arxiv.org/html/2509.25149)，在一个 12B 模型、10T token 上验证。

**DeepSeek-V4 的量化感知训练怎么走。** [第六章](#六混合精度训练)讲过，低精度训练要保留一份 FP32 的 master weights。V4 的做法是在这个框架里多插一步：

```mermaid
%% 图：DeepSeek-V4 专家权重的 FP4 量化感知训练：一步里权重经过的三种精度
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
flowchart TB
    M["<b>FP32 master weights</b><br/>• 优化器维护<br/>• 每步的更新加在这里"]
    Q["<b>量化到 FP4</b><br/>• 每 32 个数一块，一个缩放因子<br/>• 每个数舍到最近的 E2M1 值"]
    D["<b>转成 FP8 参与计算</b><br/>• FP4 到 FP8 的转换没有误差<br/>• 前向、反向都用这一份<br/>• 沿用已有的 FP8 训练框架"]
    G["梯度"]
    M --> Q --> D --> G
    G -. "直接加回 master weights" .-> M
```

**说明**：

- **前向看到的是量化后的权重**，所以模型在训练中就适应了 4 位精度；**更新加在 FP32 上**，所以小的更新不会被吃掉（[第六章第 2 节](#2-为什么-master-weights-不能省一个具体数字)）。
- **FP4 转 FP8 为什么没有误差**：E4M3 比 E2M1 多 2 位指数、多 2 位尾数。一个 E2M1 的数乘上它那一块的 2 的幂缩放之后，只要同一个 FP8 块（$$128 \times 128$$）里各个小块的缩放因子相差不太大，结果仍能被 E4M3 精确表示。报告说现有权重满足这个条件。
- **梯度绕过了量化这一步**：舍入函数的导数几乎处处是 0，没法反传，所以把对 FP8 权重求出的梯度直接当成对 master weights 的梯度。这个做法叫 straight-through estimator。
- 推理和强化学习的采样阶段没有反向，直接用真正的 FP4 权重。

**动了哪一笔成本。**

- **权重字节数**：每参数 4.25 位，是 BF16 的 27%、FP8 的 53%。显存里放的权重按这个比例变小。
- **decode 每步的访存**：小 batch 的 decode 受带宽限制，每步要把权重读一遍（[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)），读的字节数同比例下降。
- **算力没有变快**：V4 的报告写明，现有硬件上 FP4 × FP8 的峰值算力与 FP8 × FP8 相同。4 位省的是字节，不是 FLOPs。
- **训练状态没有变小**：master weights 仍是 FP32，[第六章第 5 节](#5-训练状态的字节数)的每参数 16 字节不变。

## 八、推理中的数值

### 1. attention logit 的增长与 QK-norm

attention logit 是 $$q_i \cdot k_j / \sqrt{d_{head}}$$。训练过程中 $$W_Q$$、$$W_K$$ 的范数会持续增长，logit 的量级随之上升；Dehghani 等 2023 在训练 22B 参数的 ViT 时观察到 logit 增长到几百导致 attention 变成近乎 one-hot、训练发散，Wortsman 等 2023 在语言模型上系统研究了同一现象（称为 attention logit growth）。对 FP16 推理来说这是直接的溢出风险（阈值 11.09）；对 BF16 来说范围没问题，但 softmax 之后 $$e^{-100}$$ 量级的概率在 BF16 中不是问题、在 E4M3 中就是 0。

**QK-norm** 的做法是在计算 logit 之前对 $$q$$ 与 $$k$$ 各做一次 RMSNorm（每个头独立，通常带可学习 gain），于是 $$\Vert q\Vert  = \Vert k\Vert  = \sqrt{d_{head}} \cdot g$$，logit 的上界变成

$$
\frac{|q \cdot k|}{\sqrt{d_{head}}} \le \frac{\|q\| \|k\|}{\sqrt{d_{head}}} = \sqrt{d_{head}} \cdot g_q g_k
$$

$$d_{head} = 128$$ 时上界是 $$11.3 \cdot g_q g_k$$。两点要说清：其一，这是 gain 为标量时的等式；gain 是逐维向量 $$\gamma$$ 时 $$\lVert q \rVert \le \sqrt{d_{head}} \cdot \max_i \lvert \gamma_i \rvert$$，上界要用最大分量算，而 $$\gamma$$ 在训练中会增长——QK-norm 把 logit 从"随 $$W$$ 范数无限增长"变成"随 gain 增长"，是把增长收进一个可控、可裁剪的参数里，不是把 logit 钉死。其二，11.3 与 FP16 的 11.09 几乎重合是巧合，何况 11.09 只对手写的 $$\exp(x)$$ 有意义——稳定 softmax 先减最大值，指数的自变量全部 $$\le 0$$，不会因 logit 大而溢出；真正受 logit 量级影响的是 softmax 的尖锐度与低精度下的小概率归零。Gemma 3、Qwen3 一类模型采用了 QK-norm；对推理引擎来说它意味着 attention kernel 前多两个逐头的 norm（访存量与 RoPE 同级），以及 KV cache 中存的是 norm 之后的 $$k$$。

### 2. RMSNorm 的 ε

RMSNorm 的输出是 $$x / \sqrt{\frac{1}{d}\sum x_i^2 + \epsilon} \cdot \gamma$$。Llama 3 用 $$\epsilon = 10^{-5}$$，DeepSeek-V3 与 Qwen2.5 用 $$10^{-6}$$。它的意义分两种情形：

- 正常输入：均方在 $$O(1)$$，$$\epsilon$$ 的相对贡献是 $$10^{-5}$$ 或 $$10^{-6}$$，低于 BF16 甚至 FP16 的单位舍入，输出上完全看不出区别；
- 近零输入：均方趋近 0 时，输出被 $$1/\sqrt{\epsilon}$$ 限制，$$\epsilon = 10^{-5}$$ 允许最大放大 316 倍，$$10^{-6}$$ 允许 1000 倍。$$\epsilon$$ 决定了一行接近零的激活最多被放大多少——这是它对数值稳定性的全部作用。

一个实现层面的推论：$$\epsilon$$ 必须在 FP32 中加。$$\text{fl}_{\text{BF16}}(1 + 10^{-5}) = 1$$，在 BF16 里加 $$\epsilon$$ 等于没加，只在均方本身接近 0 时才有效果（那时 $$\epsilon$$ 与均方同量级，加法不丢位）。另一个推论：如果一个推理 kernel 硬编码了 $$10^{-6}$$ 而模型 checkpoint 是 $$10^{-5}$$，输出会有一个**系统性**（所有 token 同方向）的微小偏差——这类差异不是浮点噪声，是 bug，下一小节讨论如何区分。

### 3. 两个 kernel 的数值差异应该有多大

同一个 GEMM 用 cuBLAS、CUTLASS、Triton 或不同的 tile 配置算出来，逐位结果通常不同。判断差异是否正常的方法是：**用 FP32（最好 FP64）算一个参考值，分别度量两个实现相对参考值的误差，再和格式决定的理论量级比较。**

对 BF16 输入、FP32 累加、BF16 输出的 GEMM，误差来自三处：

- 输入 $$a$$、$$b$$ 各自舍入到 BF16：每个乘积 $$a_i b_i$$ 带约 $$2u = 2^{-7}$$ 的相对误差，各项独立，求和后绝对误差约 $$2u \cdot \sqrt{\sum (a_i b_i)^2} \approx 2u \sqrt{k}\, p$$；
- FP32 累加：$$\sqrt{k} \cdot 2^{-24}$$，可忽略；
- 输出舍到 BF16：$$u$$。

相对于输出本身的量级（随机符号时约 $$\sqrt{k}\, p$$），第一项给出约 $$2u \approx 0.8\%$$ 的相对误差，与 $$k$$ 基本无关；如果各项同号，输出量级是 $$k p$$，相对误差反而随 $$k$$ 缩小到 $$2u / \sqrt{k}$$。所以**BF16 GEMM 相对 FP32 参考的逐元素相对误差在 $$10^{-3}$$ 到 $$10^{-2}$$ 之间是正常的**；用 Frobenius 范数度量的整体相对误差 $$\Vert C - C_{\text{ref}}\Vert _F / \Vert C_{\text{ref}}\Vert _F$$ 通常在 $$10^{-3}$$ 量级。如果某个 kernel 在低精度中累加（没有 FP32 累加器，或 split-K 的部分和以 BF16 交换），误差会变成 $$u \sqrt{k}$$ 随 $$k$$ 增长：$$k = 4096$$ 时 25%，一眼可辨。

判断规则因此可以写成三条：

1. 两个实现相对参考值的误差都在 $$\varepsilon_{\text{fmt}} \cdot O(1)$$ 到 $$\varepsilon_{\text{fmt}} \cdot \sqrt{k}$$ 之间：正常噪声，逐位不同是预期行为。这个区间假设了随机符号、无严重抵消；若点积的各项大量正负抵消（真值比 $$\sum \lvert a_i b_i \rvert$$ 小很多），相对误差会被条件数放大到远超 $$\varepsilon\sqrt{k}$$，那也不是 bug——要连同输入的抵消程度一起看，而不是套一条阈值放行或判错；
2. 误差比理论量级大几个数量级：某处在低精度累加、丢了 scale、或数据类型转换出错；
3. 误差不大但**有系统性符号**（所有元素同方向偏、或与输入某个特征相关）：不是舍入，是算法差异——$$\epsilon$$ 不同、RoPE 频率计算精度不同、softmax 的 scale 位置不同一类。舍入噪声是零均值的，系统性偏差不是。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两个 kernel 的结果不一致时，判断是舍入噪声还是 bug 的顺序
flowchart TB
    S["<b>参考值与相对误差</b><br/>• 对同一输入用 FP64 算参考值<br/>• 分别求两个实现的相对误差 e"]
    Q1{"e 比格式的 ε<br/>大几个数量级 ?"}
    B1["<b>bug</b><br/>• 低精度累加<br/>• 丢了 scale<br/>• 类型转换出错"]
    Q2{"误差有系统性符号 ?<br/>全体同向，或与某个输入特征相关"}
    B2["<b>算法差异</b><br/>• RMSNorm 的 ϵ 不同<br/>• RoPE 频率的计算精度<br/>• softmax 的 scale 位置"]
    Q3{"e 在 ε 到 ε·√k 之间 ?"}
    OK["<b>正常噪声</b><br/>逐位不同是预期行为"]
    Q4{"点积各项大量正负抵消 ?<br/>各项绝对值之和远大于和的绝对值"}
    OK2["<b>条件数放大的噪声</b><br/>连同抵消程度一起报告"]
    B3["<b>查 kernel</b><br/>放宽的倍数解释不了"]
    S --> Q1
    Q1 -->|"是"| B1
    Q1 -->|"否"| Q2
    Q2 -->|"是"| B2
    Q2 -->|"否"| Q3
    Q3 -->|"是"| OK
    Q3 -->|"否，略超"| Q4
    Q4 -->|"是"| OK2
    Q4 -->|"否"| B3
    classDef bad fill:#fadbd8,stroke:#c0392b;
    classDef good fill:#d5f5e3,stroke:#1e8449;
    class B1,B2,B3 bad;
    class OK,OK2 good;
```

`torch.testing.assert_close` 的默认容差正是按这个思路为各 dtype 设定的：

| dtype | rtol | atol |
|---|---:|---:|
| float64 | 1e-7 | 1e-7 |
| float32 | 1.3e-6 | 1e-5 |
| float16 | 1e-3 | 1e-5 |
| bfloat16 | 1.6e-2 | 1e-5 |

Table: torch.testing.assert_close 对各 dtype 的默认容差

`rtol` 大致是格式 $$\varepsilon$$ 的一个小倍数（BF16 的 $$1.6 \times 10^{-2} \approx 2\varepsilon$$，允许输入和输出各舍一次），`atol` 处理靠近 0 的元素（此时相对误差没有意义）。对比一个自定义 kernel 与参考实现时，默认容差是合理的起点；需要放宽时，放宽的倍数应该能用上面的 $$\sqrt{k}$$ 或 $$\log k$$ 解释，解释不了就应该怀疑 kernel。

### 4. 随机性与可复现

浮点加法不满足结合律：$$(a + b) + c \ne a + (b + c)$$。任何让加法顺序不确定的机制都会让同一输入产生不同输出：

- **atomicAdd**：多个线程把值加到同一地址，先后顺序由硬件调度决定。PyTorch 里 `index_add_`、`scatter_add_`、`index_put_(accumulate=True)`、embedding 的 backward（多个 token 映射到同一词表行时梯度用 atomicAdd 累加）、`bincount` 一类都默认使用它；
- **cuBLAS split-K**：当 $$m$$、$$n$$ 小而 $$k$$ 大时（decode 阶段的 GEMM 正是这个形状），cuBLAS 把 $$k$$ 切成若干段并行计算再归约，归约顺序可能依赖 workspace 的分配情况；
- 多 GPU 的 all-reduce 的归约树、以及不同 batch size 下选中不同的 kernel。

> [!NOTE] Java 经验参照：并行流对浮点数求和
> `DoubleStream.sum()` 的 Javadoc 写明：浮点数的和既取决于输入，也取决于相加的顺序，而这个方法的相加顺序有意不作规定。同一个 `double[]`，`Arrays.stream(a).sum()` 与 `Arrays.stream(a).parallel().sum()` 可以差在最后一两位：并行流把数组切成几段各自求和再合并，切法随线程池变化。GPU 上的 atomicAdd 与 split-K 是同一回事；JDK 的实现还用了[第四章](#四数值在哪些地方丢失)讲的 Kahan 补偿求和来压误差。对不上的是量级：`double` 的单位舍入是 $$2^{-53} \approx 1.1 \times 10^{-16}$$，顺序带来的差异在第 15、16 位有效数字；BF16 的单位舍入是 $$2^{-8}$$，同样的顺序差异出现在第 3 位，足以翻转一个 token。

`torch.use_deterministic_algorithms(True)` 强制所有算子使用确定性实现：有确定性版本的算子（如 embedding backward 换成先排序再分段归约）切换过去，没有的直接抛异常。cuBLAS 需要额外设置环境变量 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 或 `:16:8`，让它对每个 stream 使用固定大小的 workspace，从而每次选中相同的算法与归约顺序。代价是明显的：排序版 scatter 比 atomicAdd 慢数倍，固定 workspace 排除了某些更快的 split-K 配置。对训练来说，确定性通常只在调试时开启；对推理来说，同一请求在不同 batch 里落到不同 kernel 上本来就会产生 $$10^{-3}$$ 量级的差异，这是[「两个 kernel 的数值差异应该有多大」一节](#3-两个-kernel-的数值差异应该有多大)讨论的正常噪声，采样温度大于 0 时它完全被采样随机性掩盖，贪心解码时它偶尔会翻转一个 top-1/top-2 概率接近的 token——这是"同一 prompt 两次 greedy 结果不同"的通常原因。

## 九、实践

### 1. 逐位构造各格式并验证 max / min / ε

下面的代码直接用位模式构造每种格式的边界值，把[第二章](#2-九种格式的位布局)的表跑出来。FP32/FP16 用 NumPy，BF16/FP8 用 PyTorch 的位级 `view`。

```python title="逐位构造各浮点格式并验证 max / min / ε"
import struct
import numpy as np
import torch

def fp32_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]

def fp16_from_bits(bits: int) -> float:
    return float(np.frombuffer(struct.pack("<H", bits), dtype=np.float16)[0])

def torch_from_bits(bits: int, storage, dtype) -> torch.Tensor:
    return torch.tensor([bits], dtype=storage).view(dtype)

# FP32: 1/8/23
print("FP32 max        ", fp32_from_bits(0x7F7FFFFF))   # 3.4028235e38
print("FP32 min normal ", fp32_from_bits(0x00800000))   # 1.1754944e-38
print("FP32 min subnorm", fp32_from_bits(0x00000001))   # 1.4e-45

# FP16: 1/5/10
print("FP16 max        ", fp16_from_bits(0x7BFF))       # 65504.0
print("FP16 min normal ", fp16_from_bits(0x0400))       # 6.104e-05
print("FP16 min subnorm", fp16_from_bits(0x0001))       # 5.96e-08
print("FP16 inf        ", fp16_from_bits(0x7C00))       # inf

# BF16: 1/8/7  (int16 位模式, 0x7F7F 为正数, 可直接用)
print("BF16 max        ", torch_from_bits(0x7F7F, torch.int16, torch.bfloat16).item())  # 3.3895e38
print("BF16 min normal ", torch_from_bits(0x0080, torch.int16, torch.bfloat16).item())  # 1.1755e-38
print("BF16 min subnorm", torch_from_bits(0x0001, torch.int16, torch.bfloat16).item())  # 9.18e-41

# FP8 E4M3 (fn): 1/4/3, 无 inf, 0x7F 为 NaN
e4m3 = torch.float8_e4m3fn
print("E4M3 max        ", torch_from_bits(0x7E, torch.uint8, e4m3).float().item())  # 448.0
print("E4M3 0x7F       ", torch_from_bits(0x7F, torch.uint8, e4m3).float().item())  # nan
print("E4M3 min normal ", torch_from_bits(0x08, torch.uint8, e4m3).float().item())  # 0.015625
print("E4M3 min subnorm", torch_from_bits(0x01, torch.uint8, e4m3).float().item())  # 0.001953125

# FP8 E5M2: 1/5/2, 有 inf
e5m2 = torch.float8_e5m2
print("E5M2 max        ", torch_from_bits(0x7B, torch.uint8, e5m2).float().item())  # 57344.0
print("E5M2 0x7C       ", torch_from_bits(0x7C, torch.uint8, e5m2).float().item())  # inf
print("E5M2 min normal ", torch_from_bits(0x04, torch.uint8, e5m2).float().item())  # 6.104e-05
print("E5M2 min subnorm", torch_from_bits(0x01, torch.uint8, e5m2).float().item())  # 1.526e-05

# 机器精度: torch.finfo 与 2^-M 对照
for dt, M in [(torch.float32, 23), (torch.float16, 10), (torch.bfloat16, 7), (e4m3, 3), (e5m2, 2)]:
    print(f"{str(dt):22s} eps={torch.finfo(dt).eps:.3e}  2^-M={2.0**-M:.3e}  "
          f"max={torch.finfo(dt).max:.3e}  tiny={torch.finfo(dt).tiny:.3e}")

# TF32 只是输入截断: 张量仍是 4 字节
x = torch.randn(1024, 1024)
print("float32 element_size:", x.element_size())  # 4, 打开 allow_tf32 后也不变
```

在 CPU 上运行的输出：

```text title="逐位构造各浮点格式的输出"
FP32 max         3.4028234663852886e+38
FP32 min normal  1.1754943508222875e-38
FP32 min subnorm 1.401298464324817e-45
FP16 max         65504.0
FP16 min normal  6.103515625e-05
FP16 min subnorm 5.960464477539063e-08
FP16 inf         inf
BF16 max         3.3895313892515355e+38
BF16 min normal  1.1754943508222875e-38
BF16 min subnorm 9.183549615799121e-41
E4M3 max         448.0
E4M3 0x7F        nan
E4M3 min normal  0.015625
E4M3 min subnorm 0.001953125
E5M2 max         57344.0
E5M2 0x7C        inf
E5M2 min normal  6.103515625e-05
E5M2 min subnorm 1.52587890625e-05
torch.float32          eps=1.192e-07  2^-M=1.192e-07  max=3.403e+38  tiny=1.175e-38
torch.float16          eps=9.766e-04  2^-M=9.766e-04  max=6.550e+04  tiny=6.104e-05
torch.bfloat16         eps=7.812e-03  2^-M=7.812e-03  max=3.390e+38  tiny=1.175e-38
torch.float8_e4m3fn    eps=1.250e-01  2^-M=1.250e-01  max=4.480e+02  tiny=1.562e-02
torch.float8_e5m2      eps=2.500e-01  2^-M=2.500e-01  max=5.734e+04  tiny=6.104e-05
float32 element_size: 4
```

`torch.finfo(torch.float8_e4m3fn).max` 给出 448，`torch.finfo(torch.float8_e5m2).max` 给出 57344，与逐位构造的结果一致，也与第二章的表逐项相同。

### 2. 模拟 BF16 权重更新被吃掉

```python title="模拟 BF16 权重更新被吃掉"
import torch

w32 = torch.tensor(1.0, dtype=torch.float32)
w16 = torch.tensor(1.0, dtype=torch.bfloat16)
wh  = torch.tensor(1.0, dtype=torch.float16)
lr_step = 1e-3   # 单步 |Δw|, 相对 w=1.0 为 1e-3, 低于 BF16 的 u=2^-8

for step in range(1000):
    w32 = w32 + lr_step
    w16 = w16 + torch.tensor(lr_step, dtype=torch.bfloat16)
    wh  = wh  + torch.tensor(lr_step, dtype=torch.float16)

print("FP32 :", w32.item())   # 约 2.0 (1.0 + 1000 × 0.001, 含微小舍入)
print("FP16 :", wh.item())    # 约 1.98, 每步被舍成 0.000977, 有损但更新保留
print("BF16 :", w16.item())   # 1.0, 一千步更新全部被吃掉

# BF16 在 1.0 附近的间距
one = torch.tensor(1.0, dtype=torch.bfloat16)
print("BF16 spacing at 1.0:", (torch.tensor(1.0 + 2**-7, dtype=torch.bfloat16) - one).item())  # 0.0078125
print("fl_bf16(1.0 + 0.001) =", torch.tensor(1.001, dtype=torch.bfloat16).item())              # 1.0
print("fl_bf16(1.0 + 0.004) =", torch.tensor(1.004, dtype=torch.bfloat16).item())              # 1.0078125 (超过半间距, 进位)

# 正确做法: FP32 master + BF16 副本
master = torch.tensor(1.0, dtype=torch.float32)
for step in range(1000):
    master = master + lr_step
    w_bf16_copy = master.to(torch.bfloat16)   # 前向用这份
print("master:", master.item(), " bf16 copy:", w_bf16_copy.item())  # 2.0, 2.0
```

在 CPU 上运行的输出：

```text title="模拟 BF16 权重更新被吃掉的输出"
FP32 : 2.000046730041504
FP16 : 1.9765625
BF16 : 1.0
BF16 spacing at 1.0: 0.0078125
fl_bf16(1.0 + 0.001) = 1.0
fl_bf16(1.0 + 0.004) = 1.0078125
master: 2.000046730041504  bf16 copy: 2.0
```

FP32 走到 2.00005（多出的 0.00005 是 0.001 在 FP32 里的表示误差累加一千次），FP16 走到 1.9766（每步的 0.001 被舍成 $$2^{-10} = 0.000977$$），BF16 停在 1.0。这就是[第六章「为什么 master weights 不能省」一节](#2-为什么-master-weights-不能省一个具体数字)的数字例子在代码里的样子。

### 3. GEMM 误差随 k 的增长

下面的代码在 CPU 上可跑：对同一对随机矩阵，用 FP64 做参考，比较 (a) FP32 GEMM、(b) BF16 输入 + FP32 累加（PyTorch 的 CPU BF16 matmul 内部以 FP32 累加）、(c) 手工模拟的 BF16 输入 + BF16 累加，度量 Frobenius 相对误差随 $$k$$ 的变化。FP8 版本需要 Hopper 及以上的 GPU 与 `torch._scaled_mm`，附在最后，按需启用。

```python title="GEMM 误差随 k 的增长"
import torch

torch.manual_seed(0)

def rel_err(c, ref):
    return ((c.double() - ref).norm() / ref.norm()).item()

def bf16_accumulate_matmul(a16, b16):
    """模拟没有 FP32 累加器的 BF16 GEMM: 每加一项都舍回 BF16 (慢, 仅演示)."""
    m, k = a16.shape
    n = b16.shape[1]
    acc = torch.zeros(m, n, dtype=torch.bfloat16)
    for i in range(k):
        acc = acc + (a16[:, i:i+1] * b16[i:i+1, :])   # 逐项加, 结果留在 BF16
    return acc

m = n = 64
print(f"{'k':>6} {'fp32':>10} {'bf16/fp32acc':>14} {'bf16/bf16acc':>14} {'u*sqrt(k)':>10}")
for k in [64, 256, 1024, 4096, 16384]:
    a = torch.randn(m, k, dtype=torch.float64)
    b = torch.randn(k, n, dtype=torch.float64)
    ref = a @ b
    e32 = rel_err(a.float() @ b.float(), ref)
    e16 = rel_err(a.bfloat16() @ b.bfloat16(), ref)
    eacc = rel_err(bf16_accumulate_matmul(a.bfloat16(), b.bfloat16()), ref) if k <= 4096 else float("nan")
    print(f"{k:>6} {e32:>10.2e} {e16:>14.2e} {eacc:>14.2e} {2**-8 * k**0.5:>10.2e}")

# FP8 (需要 Hopper / Ada 及以上, torch >= 2.1 且 CUDA 可用)
if torch.cuda.is_available() and hasattr(torch, "_scaled_mm"):
    dev = "cuda"
    for k in [256, 1024, 4096]:
        a = torch.randn(m, k, dtype=torch.float64, device=dev)
        b = torch.randn(k, n, dtype=torch.float64, device=dev)
        ref = a @ b
        sa = 448.0 / a.abs().max()
        sb = 448.0 / b.abs().max()
        a8 = (a * sa).to(torch.float8_e4m3fn)
        b8 = (b * sb).to(torch.float8_e4m3fn)
        # _scaled_mm 要求 b 为列主序 (k×n 转置后 contiguous), scale 为 FP32 标量张量
        c = torch._scaled_mm(a8, b8.t().contiguous().t(),
                             scale_a=(1 / sa).float().reshape(()),
                             scale_b=(1 / sb).float().reshape(()),
                             out_dtype=torch.float32)
        print(f"FP8 E4M3 per-tensor, k={k}: rel_err={rel_err(c, ref):.2e}")
```

在 CPU 上运行的输出（没有 GPU，FP8 那一段未执行；`bf16/bf16acc` 在 $$k = 16384$$ 时跳过，记为 nan）：

```text title="GEMM 误差随 k 增长的输出"
     k       fp32   bf16/fp32acc   bf16/bf16acc  u*sqrt(k)
    64   1.47e-07       2.97e-03       1.03e-02   3.12e-02
   256   2.89e-07       2.83e-03       1.89e-02   6.25e-02
  1024   5.76e-07       2.91e-03       3.67e-02   1.25e-01
  4096   1.13e-06       2.80e-03       7.17e-02   2.50e-01
 16384   2.35e-06       2.91e-03            nan   5.00e-01
```

**说明**：

- `fp32` 列：$$10^{-7}$$ 到 $$10^{-6}$$，$$k$$ 每乘 4 误差约乘 2，即按 $$\sqrt{k}$$ 增长，但始终比 BF16 的输入误差小三个数量级。在 GPU 上跑且 TF32 开启时，这一列会跳到 $$10^{-3}$$ 量级；
- `bf16/fp32acc` 列（BF16 输入 + FP32 累加）：五行都在 $$2.8 \times 10^{-3}$$ 到 $$3.0 \times 10^{-3}$$ 之间，**不随 $$k$$ 增长**，由两个输入各舍入一次决定；
- `bf16/bf16acc` 列（BF16 累加）：$$k$$ 每乘 4 误差约乘 2，从 1.0% 涨到 7.2%，与 `u*sqrt(k)` 列同步增长，数值约为它的 0.3 倍。$$k = 4096$$ 时比 FP32 累加的那一列大 26 倍；
- FP8 E4M3 没有运行输出。按 $$\varepsilon = 0.125$$、$$u = 0.0625$$ 估计，高斯随机输入配 per-tensor scale 的误差在 $$10^{-2}$$ 量级；带离群值的真实激活会明显变差——有 Hopper 及以上的 GPU 时，可以把 `a` 的某一列乘 100 再跑一次看变化。

拿到一个新 kernel 的误差数字之后，把它放到这张表里对应的列上，就知道它是正常噪声还是 bug。

### 4. llm_cost.py：dtype 字节表与训练状态

本篇给贯穿脚本加两样东西：`DTYPE_BYTES` 表和 `training_state_bytes()`。为保持可独立运行，这里附上[《从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html)里 `param_count()` 的 dense 版本；[《MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html)的 MoE 版本对 dense 模型给出相同结果，DeepSeek-V3 用 `param_override` 直接填入 671B。

```python title="llm_cost.py：DTYPE_BYTES 与 training_state_bytes"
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
    param_override: int = 0      # MoE/MLA 模型直接给总参数量 (《MoE》一篇的 param_count 可算出)

LLAMA3_8B  = ModelConfig("Llama-3-8B",  4096, 32, 32, 8, 128, 14336, 128256)
LLAMA3_70B = ModelConfig("Llama-3-70B", 8192, 80, 64, 8, 128, 28672, 128256)
DEEPSEEK_V3 = ModelConfig("DeepSeek-V3", 7168, 61, 128, 128, 192, 18432, 129280,
                          param_override=671_000_000_000)

def param_count(cfg: ModelConfig) -> dict:
    """《从 GPT-2 到 Llama》一篇的 dense 参数量（重给以便独立运行）；MoE 模型用 param_override 直接给总量。"""
    d, dh = cfg.hidden, cfg.head_dim
    attn = d * cfg.n_heads * dh * 2 + d * cfg.n_kv_heads * dh * 2     # W_Q, W_O, W_K, W_V
    ffn = 3 * d * cfg.d_ff
    per_layer = attn + ffn + 2 * d
    embed = cfg.vocab * d
    lm_head = 0 if cfg.tie_embeddings else cfg.vocab * d
    total = cfg.param_override or (per_layer * cfg.layers + embed + lm_head + d)
    return {"per_layer": per_layer, "embedding": embed, "lm_head": lm_head, "total": total}

# ---- 本篇新增 ----
DTYPE_BYTES = {
    "fp32": 4, "tf32": 4,          # TF32 在内存中仍是 32 位
    "fp16": 2, "bf16": 2,
    "fp8_e4m3": 1, "fp8_e5m2": 1,
    "int8": 1, "int4": 0.5,        # int4 不含 scale/zero-point 开销 (见高效推理系列的量化篇)
}

def training_state_bytes(cfg: ModelConfig, optimizer: str = "adam", mixed: bool = True,
                         weight_dtype: str = "bf16", grad_dtype: str = "bf16",
                         optim_dtype: str = "fp32") -> dict:
    """每参数训练状态字节数与总量. mixed=True: 低精度权重副本 + 低精度梯度 + FP32 master;
    mixed=False: 全 FP32 (权重即 master, 无副本)."""
    n = param_count(cfg)["total"]
    if mixed:
        per = {"weight_copy": DTYPE_BYTES[weight_dtype],
               "grad": DTYPE_BYTES[grad_dtype],
               "master": DTYPE_BYTES["fp32"]}
    else:
        per = {"weight": DTYPE_BYTES["fp32"], "grad": DTYPE_BYTES["fp32"]}
    n_moments = {"sgd": 0, "momentum": 1, "adam": 2, "adamw": 2}[optimizer]
    for i in range(n_moments):
        per[f"moment{i+1}"] = DTYPE_BYTES[optim_dtype]
    per_param = sum(per.values())
    return {"params": n, "per_param_bytes": per_param, "breakdown": per,
            "total_bytes": n * per_param}

if __name__ == "__main__":
    for cfg in (LLAMA3_8B, LLAMA3_70B, DEEPSEEK_V3):
        r = training_state_bytes(cfg)
        print(f"{cfg.name:12s} params={r['params']/1e9:7.2f}B  "
              f"{r['per_param_bytes']:>2} B/param  state={r['total_bytes']/1e9:9.1f} GB  "
              f"H100(80GB) >= {r['total_bytes']/80e9:6.1f} 张")
    # DeepSeek-V3 报告 3.3.3 的变体: FP8 权重副本, FP32 梯度(用于 batch 累积), FP32 master, BF16 m/v
    r = training_state_bytes(DEEPSEEK_V3, weight_dtype="fp8_e4m3", grad_dtype="fp32", optim_dtype="bf16")
    print(f"{'V3-fp8-recipe':12s} {r['per_param_bytes']} B/param  state={r['total_bytes']/1e12:.2f} TB  {r['breakdown']}")
    # 全 FP32 对照: 同样 16 B/param
    r = training_state_bytes(LLAMA3_8B, mixed=False)
    print(f"{'8B-fp32':12s} {r['per_param_bytes']} B/param  state={r['total_bytes']/1e9:.1f} GB")
```

输出：

```text title="训练状态字节数的输出"
Llama-3-8B   params=   8.03B  16 B/param  state=    128.5 GB  H100(80GB) >=    1.6 张
Llama-3-70B  params=  70.55B  16 B/param  state=   1128.9 GB  H100(80GB) >=   14.1 张
DeepSeek-V3  params= 671.00B  16 B/param  state=  10736.0 GB  H100(80GB) >=  134.2 张
V3-fp8-recipe 13 B/param  state=8.72 TB  {'weight_copy': 1, 'grad': 4, 'master': 4, 'moment1': 2, 'moment2': 2}
8B-fp32      16 B/param  state=128.5 GB
```

"张数"是把训练状态平均分摊后每张 H100 的 80 GB 至少要放多少，未计激活与通信 buffer，是纯下界。

## 十、本文小结

这一篇把前面默认的"2 字节"打开来看，主线是一条：**指数位决定范围、尾数位决定精度，深度学习的前向反向需要范围而不需要精度，权重更新需要精度而不需要范围**。由此推出的每一个结论：

- BF16 用 3 位尾数换 3 位指数，范围与 FP32 相同，前向反向不需要 loss scaling，代价是相对精度 $$2^{-8}$$；这是它取代 FP16 的原因；
- 权重更新 $$\Delta w / w \sim 10^{-4}$$ 到 $$10^{-3}$$ 低于 $$2^{-8}$$，在 BF16 中做更新会被舍回原值（$$1.0 + 0.001 \to 1.0$$），所以需要 FP32 master weights；
- 点积累加必须在比输入高得多的精度里进行：BF16 累加 $$k = 4096$$ 的噪声估计到 25%（实测 7.2%，同号时 4096 个 1.0 只加到 256），FP32 累加可忽略；FP8 Tensor Core 约 14 位的累加精度迫使 DeepSeek-V3 每 128 项提升到 CUDA core 的 FP32；
- 数值丢失有四种典型位置：大数吃小数（残差流）、长求和（归约用树形）、指数溢出（softmax 减最大值、online softmax 的重缩放）、相消（方差用 Welford、RMSNorm 用 FP32 算均方）；
- FP8 训练的常见分工是 E4M3 存权重/激活、E5M2 存梯度（DeepSeek-V3 全部用 E4M3），scale 的粒度决定一个离群值能拖累多少邻居，分块 128 与累加提升周期 128 是同一个设计；
- 两个 kernel 的差异在 $$\varepsilon$$ 到 $$\varepsilon\sqrt{k}$$ 之间是噪声，大几个数量级或有系统性符号是 bug；非确定性来自 atomicAdd 与 split-K，确定性模式有明确的性能代价。
- 4 位浮点的元素格式 E2M1 只有 0、0.5、1、1.5、2、3、4、6 八个非负值，必须配分块缩放：MXFP4 每 32 个数一个 2 的幂缩放（每参数 4.25 位），NVFP4 每 16 个数一个 E4M3 缩放（4.5 位）。gpt-oss 用它发布 MoE 权重，Nemotron 3 Super 用它预训练，DeepSeek-V4 对专家权重做量化感知训练；省的是权重字节与 decode 的访存，算力和训练状态都不变。

| 格式 | 位布局 | 最大值 | 最小正规 | ε=2^-M | 单位舍入 u | 备注 |
|---|---|---|---|---|---|---|
| FP32 | 1/8/23 | 3.40e38 | 1.18e-38 | 1.19e-7 | 6.0e-8 | |
| TF32 | 1/8/10 | 3.40e38 | 1.18e-38 | 9.77e-4 | 4.9e-4 | 仅 Tensor Core 输入，内存仍 4 B |
| FP16 | 1/5/10 | 65504 | 6.10e-5 | 9.77e-4 | 4.9e-4 | e^x 溢出于 x > 11.09 |
| BF16 | 1/8/7 | 3.39e38 | 1.18e-38 | 7.81e-3 | 3.9e-3 | fl(1.0 + 0.001) = 1.0 |
| E4M3 | 1/4/3 | 448 | 1.56e-2 | 0.125 | 0.0625 | 无 inf，一个 NaN 编码 |
| E5M2 | 1/5/2 | 57344 | 6.10e-5 | 0.25 | 0.125 | 有 inf/NaN |
| E2M1 | 1/2/1 | 6 | 1 | 0.5 | 0.25 | 4 位，无 inf / NaN，必须配分块 scale（MXFP4、NVFP4） |
| INT8 / INT4 | 整数 | 127 / 7 | 步长 1 | — | — | 需外部 scale |

Table: 本篇数字汇总：各浮点格式的位布局与精度

| | Llama-3-8B | Llama-3-70B | DeepSeek-V3 |
|---|---:|---:|---:|
| 参数量 | 8.03B | 70.55B | 671B |
| BF16 权重 | 16.06 GB | 141 GB | 1342 GB（FP8：671 GB） |
| 训练状态（16 B/参数） | 128.5 GB | 1128.9 GB | 10736 GB |
| = BF16 权重副本 2 | 16.06 GB | 141.1 GB | 1342 GB |
| + BF16 梯度 2 | 16.06 GB | 141.1 GB | 1342 GB |
| + FP32 master 4 | 32.12 GB | 282.2 GB | 2684 GB |
| + FP32 Adam m 4 | 32.12 GB | 282.2 GB | 2684 GB |
| + FP32 Adam v 4 | 32.12 GB | 282.2 GB | 2684 GB |
| 仅放状态需 H100（80 GB） | >= 2 张 | >= 15 张 | >= 135 张 |
| V3 报告配方（13 B/参数） | — | — | 8.72 TB |

Table: 本篇数字汇总：三个模型的权重与训练状态

累加精度与模型无关：

- BF16 累加 $$k = 4096$$ 的相对噪声：估计 $$2^{-8} \times \sqrt{4096} = 0.25$$，高斯输入实测 $$7.2 \times 10^{-2}$$；4096 个 1.0 同号相加得 256。不可用；
- FP32 累加 $$k = 4096$$ 的相对噪声：估计 $$2^{-24} \times 64 \approx 4 \times 10^{-6}$$，可忽略。

正文到此结束。往下有两条路：把权重、激活与 KV 压到比 BF16 更少的位——scale 的粒度、校准、GPTQ（逐层用二阶信息补偿误差的训练后权重量化方法） / AWQ 与 FP8 推理量化——从算法地图《高效推理与压缩》的[《训练后量化：误差模型、GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)讲起；本篇的训练状态字节数接到[《预训练：从 tokenizer 到训练配方》](/pretraining-from-tokenizer-to-training-recipe.html)与[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。[《系列总结与通关自测》](/transformer-and-llm-series-recap-and-self-test.html)把十篇压成一张「问题 → 结论 → 必记数字」的表。

配套代码：第九章的四段实验分别是 [`fp_formats.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/transformer-and-llm/fp_formats.py)、[`bf16_update_swallowed.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/transformer-and-llm/bf16_update_swallowed.py)、[`gemm_error_vs_k.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/transformer-and-llm/gemm_error_vs_k.py) 与 [`llm_cost_06_dtype_state.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/transformer-and-llm/llm_cost_06_dtype_state.py)。

## 十一、自测

1. FP32、BF16、FP16、FP8-E4M3 各有几位指数、几位尾数？机器精度 $$\varepsilon = 2^{-M}$$ 与单位舍入 $$u = \varepsilon / 2$$ 各约多少？

   <details markdown="1"><summary>答案</summary>

   | 格式 | 指数 / 尾数 | $$\varepsilon$$ | $$u$$ |
   |---|---|---:|---:|
   | FP32 | 8 / 23 | $$2^{-23} \approx 1.2 \times 10^{-7}$$ | $$2^{-24} \approx 6 \times 10^{-8}$$ |
   | BF16 | 8 / 7 | $$2^{-7} \approx 0.0078$$ | $$2^{-8} \approx 0.0039$$ |
   | FP16 | 5 / 10 | $$2^{-10} \approx 9.8 \times 10^{-4}$$ | $$2^{-11} \approx 4.9 \times 10^{-4}$$ |
   | E4M3 | 4 / 3 | $$2^{-3} = 0.125$$ | $$2^{-4} = 0.0625$$ |

   </details>

2. FP16 训练为什么需要 loss scaling？BF16 为什么不需要？

   <details markdown="1"><summary>答案</summary>

   FP16 最小正规数约 $$6 \times 10^{-5}$$、最小次正规数约 $$6 \times 10^{-8}$$，更小的梯度下溢成 0；乘一个大 scale 抬上去、更新前再除回来。BF16 指数位与 FP32 相同，范围到 $$10^{-38}$$，不会下溢。

   </details>

3. 学习率 $$10^{-4}$$、参数 $$w = 1.0$$、梯度 1.0，一步更新后 BF16 里的 $$w$$ 是多少？FP32 呢？

   <details markdown="1"><summary>答案</summary>

   BF16：$$1.0 - 0.0001$$ 在 1.0 附近的相邻可表示数是 $$1 - 2^{-8} = 0.996$$，0.9999 舍回 1.0，参数不变；FP32：0.9999，正确。

   </details>

4. 一个 $$k = 4096$$ 的点积，BF16 累加与 FP32 累加的相对误差各约多少量级？为什么 Tensor Core 内部用 FP32 累加？

   <details markdown="1"><summary>答案</summary>

   舍入误差随累加项数增长约 $$u\sqrt{k}$$ 到 $$u k$$：BF16 是 $$0.0039 \times 64 = 25\%$$ 量级，FP32 是 $$2^{-24} \times 64 \approx 4 \times 10^{-6}$$。所以输入可以低精度、累加器必须高精度。

   </details>

5. 两个 kernel 算同一个 GEMM，结果相对差 $$10^{-3}$$（BF16 输入、$$k = 4096$$）——是 bug 还是噪声？差 $$10^{-1}$$ 呢？

   <details markdown="1"><summary>答案</summary>

   先查条件：BF16 的单位舍入 $$u = 2^{-8} \approx 0.004$$（$$\varepsilon = 2u$$），随机符号、无抵消的 $$k = 4096$$ 点积逐元素相对误差量级是 $$u$$ 到 $$u\sqrt{k} \approx 0.25$$。$$10^{-3}$$ 比 $$u$$ 还小，是两个输入各舍入一次的正常噪声，逐位不同是预期行为。$$10^{-1}$$ 也落在这个范围内，**可能**是求和顺序不同——但 10% 已经大到不能凭"在范围内"放行：要把输入固定、对同一参考算抵消程度（$$\sum\lvert a_i b_i \rvert / \lvert \sum a_i b_i \rvert$$）、看误差是否随 $$k$$ 按 $$\sqrt{k}$$ 增长、是否有系统性符号。随机舍入的期望为零；系统性同向偏差是算法差异（$$\epsilon$$、scale 位置）不是舍入，大几个数量级是低精度累加或丢 scale。

   </details>

6. E2M1 能表示的最大值和最小非零值各是多少？MXFP4 每个参数平均占多少位？一块权重里最大的数是 0.046、缩放因子取 $$2^{-7}$$，0.005 会被存成多少？

   <details markdown="1"><summary>答案</summary>

   最大 6，最小非零值 0.5。MXFP4 每 32 个数共用一个 8 位缩放因子，平均 $$4 + 8/32 = 4.25$$ 位。$$0.005 / 2^{-7} = 0.64$$，最接近的 E2M1 值是 0.5，存回去是 $$0.5 \times 2^{-7} = 0.0039$$，误差 22%。见[第七章第 4 节](#4-从-fp8-到-4-位浮点e2m1mxfp4-与-nvfp4)。

   </details>

[^q0]: BF16 用 3 位尾数换来与 FP32 相同的 8 位指数：动态范围几乎一样（非正规数区间更窄、最大值略小，但离训练会遇到的数值很远），前向、反向的激活与梯度实际不会溢出或下溢，不需要 FP16 那套 loss scaling 与溢出检查；而训练对相对精度 $$2^{-8}$$ 的噪声不敏感——梯度本来就是随机的。深度学习选范围不选精度。详见[第三章](#三指数位与尾数位的取舍为什么深度学习选范围)、[第六章「BF16 为什么不需要」一节](#4-bf16-为什么不需要)。
[^q1]: 更新会被舍掉。每步的 $$\Delta w / w$$ 在 $$10^{-4}$$ 到 $$10^{-3}$$ 量级，低于 BF16 的相对精度 $$2^{-8} \approx 0.004$$，$$w + \Delta w$$ 会被舍回 $$w$$（$$1.0 + 0.001 \to 1.0$$），参数根本不动，训练停滞；所以必须保留 FP32 master weights，在 FP32 上做更新再转回 BF16 副本参与计算——这就是显存账里每参数 4 字节主权重的来源。同一个道理管着累加：点积必须在比输入高得多的精度里累加，FP8 Tensor Core 约 14 位的累加精度迫使 DeepSeek-V3 每 128 项提升到 FP32。详见[第五章](#五累加精度为什么-tensor-core-用-fp32-累加器)、[第六章](#六混合精度训练)。
