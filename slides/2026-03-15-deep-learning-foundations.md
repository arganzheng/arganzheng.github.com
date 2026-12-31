---
layout: slides
title: "深度学习基础：从反向传播到残差"
subtitle: "系列精华 · 十篇正文逐篇看图，另有总结与通关自测"
permalink: /slides/deep-learning-foundations.html
series: deep-learning-foundations
date: 2026-03-15 23:30:00 +0800
author: arganzheng
description: "深度学习基础系列分享：模型演进、损失、反向传播、激活、稳定训练、优化器、泛化、CNN、Embedding 与 RNN。每篇以一张图和一个可核对的数字结论为主。"
theme: white
transition: slide
---

## 深度学习基础

### 从公式到数字，再到模型结构

**十篇正文 · 一条连乘链 · 每个结论都能回到原文核对**

<aside class="notes" markdown="1">
系列总纲：[/deep-learning-foundations.html](/deep-learning-foundations.html)。先用一张训练步骤图把整个系列串起来，再逐篇看关键图与数字。
</aside>

---

## 这个系列回答一个问题

> 深网络训练中的现象，能否推到公式、代入数字，再用小实验复现？

- 前向方差逐层相乘，反向梯度是 Jacobian 的连乘；因子偏离 1，就会随深度放大或消失。
- 01–10：模型演进 → 损失与梯度 → 稳定训练 → 泛化 → CNN、Embedding 与 RNN。
- 正文 10 篇；第 11 篇是总结与自测。

<aside class="notes" markdown="1">
系列总纲：[/deep-learning-foundations.html](/deep-learning-foundations.html)。关键联系：ResNet 的退化与 RNN 的 BPTT 衰减都是连乘问题；残差连接与 LSTM 遗忘门都提供直通路径。
</aside>

---

## 全景：一条连乘链，十篇正文

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 190}}}%%
flowchart LR
    A["01 演进史"] --> B["02 损失"] --> C["03 反向传播"] --> D["04 激活"] --> E["05 初始化"] --> F["06 优化器"] --> G["07 正则化"]
    E --> H["08–10（下图）"]
```

<!-- v -->

### 全景（下）

```mermaid
flowchart LR
    E["05 初始化"] --> H["08 CNN"] --> I["09 Embedding"] --> J["10 RNN"]
```

<aside class="notes" markdown="1">
每篇正文链接：01 [/evolution-of-deep-models-from-perceptron-to-transformer.html](/evolution-of-deep-models-from-perceptron-to-transformer.html)；02 [/loss-functions-from-mse-to-dpo.html](/loss-functions-from-mse-to-dpo.html)；03 [/backpropagation-by-hand.html](/backpropagation-by-hand.html)；04 [/activation-functions-from-sigmoid-to-swiglu.html](/activation-functions-from-sigmoid-to-swiglu.html)；05 [/initialization-normalization-and-residual.html](/initialization-normalization-and-residual.html)；06 [/optimizers-from-sgd-to-adamw.html](/optimizers-from-sgd-to-adamw.html)；07 [/regularization-and-generalization.html](/regularization-and-generalization.html)；08 [/cnn-from-lenet-to-resnet-and-vit.html](/cnn-from-lenet-to-resnet-and-vit.html)；09 [/embedding-and-representation-learning.html](/embedding-and-representation-learning.html)；10 [/rnn-lstm-and-the-birth-of-attention.html](/rnn-lstm-and-the-birth-of-attention.html)。
各篇一句话：01 能表示 ≠ 能学会；02 把任务写成可求导标量；03 逐算子计算 VJP；04 非线性与梯度通路；05 稳定深层连乘；06 步长与更新；07 优化器怎样挑解；08 局部性与共享；09 离散 ID 到向量；10 BPTT 衰减与 attention。
</aside>

---

## 01 · 深度模型演进史：能表示，不等于能学会

**H=4 的 MLP 在 20 个种子上全部解出 XOR；H=2 只有 13/20。**

![感知机、ADALINE 与 MLP 的 XOR 表示能力和训练结果](/img/in-post/dl-evo-perceptron-xor.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/evolution-of-deep-models-from-perceptron-to-transformer.html](/evolution-of-deep-models-from-perceptron-to-transformer.html)。XOR 暴露单一线性边界的限制；隐藏层解决表达能力，初始化与优化决定能否找到解。
</aside>

<!-- v -->

### 感知机规则在 OR 上逐点更新

![感知机规则在 OR 上的 9 次更新与分隔线](/img/in-post/evolution-of-deep-models-from-perceptron-to-transformer-perceptron-or-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /evolution-of-deep-models-from-perceptron-to-transformer.html 四，原文里这张图可以逐步播放。±1 标签，y·(w·x+b) ≤ 0 时 w += y·x、b += y，学习率 1，从 0 开始，按 (0,0)、(0,1)、(1,0)、(1,1) 逐点。9 次更新后的 (w₁, w₂, b)：(0,0,−1) → (0,1,0) → (1,1,1) → (1,1,0) → (1,1,−1) → (1,2,0) → (1,2,−1) → (2,2,0) → (2,2,−1)；其中 7 次是分数恰为 0 的点。第 6 轮四点全部判对，终线 2x₁ + 2x₂ − 1 = 0。
</aside>

<!-- v -->

### 从阈值单元到 Transformer

![从 McCulloch–Pitts 到 Transformer、GPT-3 与 ChatGPT 的深度模型时间线](/img/in-post/dl-evolution-timeline.svg){: style="max-height: 430px"}

**结构分支并行演进，不是所有深度学习都通向同一终点。**

<aside class="notes" markdown="1">
原文：[/evolution-of-deep-models-from-perceptron-to-transformer.html](/evolution-of-deep-models-from-perceptron-to-transformer.html)。时间线尾部：2018 年 BERT 取 encoder、GPT 取 decoder 做预训练；GPT-2（15 亿）、GPT-3（1750 亿）靠放大，scaling law 给出参数与数据的配比；指令微调与 RLHF（InstructGPT：SFT → 奖励模型 → PPO）把只会续写的模型变成助手，2022 年的 ChatGPT 用的是同一套方法。
</aside>

---

## 02 · 损失函数：把任务写成可求导的数

**五种任务同一条推导：假设分布→最大似然→负对数（DPO 例：-log 0.532=0.630）**

![回归、分类、语言模型、对比学习与偏好学习的目标、loss 和梯度](/img/in-post/dl-loss-overview.svg){: style="max-height: 410px"}

<aside class="notes" markdown="1">
原文：[/loss-functions-from-mse-to-dpo.html](/loss-functions-from-mse-to-dpo.html)。选择损失时先确定任务对应的概率假设，再检查对 logits 的梯度；均匀输出时初始 next-token CE 为 ln V。
</aside>

<!-- v -->

### 语言模型：下一个 token 的交叉熵

![语言模型 next-token 目标、交叉熵与对 logit 的梯度](/img/in-post/dl-loss-lm-tokens.svg){: style="max-height: 420px"}

**V=50,257 的均匀 logits 实测 CE=10.826，恰好等于 ln V=10.825**

<aside class="notes" markdown="1">
原文：[/loss-functions-from-mse-to-dpo.html](/loss-functions-from-mse-to-dpo.html)。GPT-2 的 V=50,257，实测均匀 logits CE=10.826，ln V=10.825。
</aside>

<!-- v -->

### 噪声图：概率也只能分给 0～9

![同一张噪声图喂给三个网络，10 个概率几乎全部分给 3 和 8](/img/in-post/dl-loss-noise-image-probs.svg){: style="max-height: 400px"}

**softmax 没有「都不是」这一格；1000 张噪声图，最大概率平均约 0.7**

<aside class="notes" markdown="1">
原文：[/loss-functions-from-mse-to-dpo.html](/loss-functions-from-mse-to-dpo.html) 九.4。784-256-10 MLP，10 个 epoch，三个种子：噪声图最大概率平均 0.72 / 0.71 / 0.69，超过 0.9 的占 14.4% / 9.5% / 10.1%；测试集平均约 0.96。交叉熵只在数字图上训练，从没要求看不懂时输出均匀概率。
</aside>

---

## 03 · 反向传播：逐算子计算 VJP

**参数量为 N、训练 D 个 token，前向约 2ND、反向约 4ND，总计约 6ND FLOPs。**

![前向沿计算图得到 loss，反向逐算子传回梯度](/img/in-post/backprop-overview.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/backpropagation-by-hand.html](/backpropagation-by-hand.html)。线性层的反向使用本层输入计算 dW，并计算输入梯度；实现只需 VJP，不构造完整 Jacobian。
</aside>

<!-- v -->

### 一个神经元在找一种图案

![一个神经元找横条：正权重放在该亮的地方，负权重放在该暗的地方，偏置 −4 是门槛，四个输入里只有横条通过](/img/in-post/backprop-neuron-finds-pattern.svg){: style="max-height: 420px"}

**权重是图案，偏置是门槛**

<!-- v -->

### 迷你网络：逐层手算每个梯度

![2→2→2 的迷你 MLP 逐节点前向、逐节点反向：前向值、主链梯度、两层参数梯度与中心差分核对](/img/in-post/backpropagation-by-hand-mini-net-steps.svg){: style="max-height: 460px"}

**手算的 dW、dX、db 与中心差分核对，最大相对误差 4.157e-10**

<aside class="notes" markdown="1">
原文：[/backpropagation-by-hand.html](/backpropagation-by-hand.html) 五.1，原文里这张图可以逐步播放。x = (0.6, −1.2)，h = (0.34, −0.66)，a = (0.34, 0)，z = (0.288, −0.27)，p = (0.63599, 0.36401)，loss = 0.452573；gz = (−0.36401, 0.36401)，ga = gz·W2ᵀ = (−0.436812, 0.145604)，ReLU mask (1, 0) 把 gh 截成 (−0.436812, 0)，dW1 第二列、dW2 第二行全为 0。第一层 batch 128 的完整 Jacobian 约 3.3×10⁹ 个 fp32 元素、13 GB；输入梯度为 392 KiB，W1 为 784 KiB。
</aside>

<!-- v -->

### 每个输出各提要求，相加再往前传

![两个输出对 a1 的要求一致，合计 −0.4368；对 a2 的要求相反，抵消后剩 +0.1456](/img/in-post/backprop-outputs-requests.svg){: style="max-height: 340px"}

**写成矩阵就是 $$G_A=G_ZW_2^T$$；梯度为负表示想让它升高**

<!-- v -->

### 13 GB 的 Jacobian：只算 VJP

![batch Linear 的 Jacobian 按样本分块对角；batch 128 的完整 Jacobian 13 GB，VJP 只需输入梯度 392 KiB](/img/in-post/backprop-no-full-jacobian.svg){: style="max-height: 390px"}

**完整 Jacobian 13 GB（3.3×10⁹ 个 fp32），VJP 只需 392 KiB**

<!-- v -->

### 激活保存与 checkpointing

![保存前向激活与 checkpoint 重算之间的显存和计算取舍](/img/in-post/backprop-checkpointing.svg){: style="max-height: 390px"}

**checkpointing 用额外前向计算换更少的保存激活。**

<aside class="notes" markdown="1">
原文：[/backpropagation-by-hand.html](/backpropagation-by-hand.html)。训练约 6ND FLOPs，重算约 8ND；激活占用随 batch、序列、层数和宽度增长。
</aside>

---

## 04 · 激活函数：非线性也决定梯度能否通过

**10 层 MLP 反向一次：sigmoid 首层梯度只有末层的 2.87×10⁻⁶，tanh 与 ReLU 基本不衰减。**

![sigmoid、tanh 与 ReLU 的梯度传播对比](/img/in-post/activation-vanishing.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/activation-functions-from-sigmoid-to-swiglu.html](/activation-functions-from-sigmoid-to-swiglu.html)。图与标题是同一个实验：10 层、宽 64、batch 256 的 MLP，sigmoid / tanh 用 Xavier 初始化、ReLU 用 Kaiming 初始化，反向一次后逐层看 Linear 权重梯度范数；sigmoid 第 1 层 5.53e-07、第 10 层 0.193。这条衰减在训练里的后果见原文第十章的 20 层案例（宽 256、250 更新步）：sigmoid 测试准确率 10.64%，停在随机水平，tanh 为 90.48%。激活的选择也影响 FFN 的门控结构。
</aside>

<!-- v -->

### ReLU 的局部导数

![ReLU 导数与反向梯度的逐元素关系](/img/in-post/activation-backward-fprime.svg){: style="max-height: 420px"}

**反向传播把上游梯度乘以局部导数；ReLU 正半轴导数为 1。**

<aside class="notes" markdown="1">
原文：[/activation-functions-from-sigmoid-to-swiglu.html](/activation-functions-from-sigmoid-to-swiglu.html)。
</aside>

---

## 05 · 初始化、归一化与残差：稳定深层连乘

**残差流标准差：无归一化第 64 块 6e9、Pre-Norm 8.1、GPT-2 缩放 1.46**

![不同深度下残差流方差的增长，以及归一化与缩放的影响](/img/in-post/dl-init-residual-var.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/initialization-normalization-and-residual.html](/initialization-normalization-and-residual.html)。64 层网络的失败形态来自因子连乘：每层 0.5 时方差为 0.5^64；每层 Jacobian 谱范数 0.9，128 层后梯度至多 1.4×10⁻⁶。Pre-Norm、RMSNorm、残差与初始化标准差 0.02 各有作用。
</aside>

<!-- v -->

### 残差给梯度一条恒等通路

![前向方差链与反向 Jacobian 链上的初始化、归一化和残差](/img/in-post/dl-init-norm-residual-paths.svg){: style="max-height: 400px"}

**残差把 Jacobian 从 J 改为 I+J；归一化单独不能修复反向连乘。**

<aside class="notes" markdown="1">
原文：[/initialization-normalization-and-residual.html](/initialization-normalization-and-residual.html)。无归一化时残差流每层方差翻倍；Pre-Norm 下线性增长。
</aside>

---

## 06 · 优化器：第一步为什么需要 warmup

**同一个 g=0.5 的第一步：SGD -0.05、Adam -0.10、AdamW -0.11**

![同一个梯度 g = 0.5 下四种优化器的第一步：SGD 与 Momentum −0.05，Adam −0.10，AdamW 多一条 wd 支路共 −0.11](/img/in-post/dl-opt-one-step.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文：[/optimizers-from-sgd-to-adamw.html](/optimizers-from-sgd-to-adamw.html)。偏差修正后 Adam 第一步近似 η·sign(g)，每个参数接近满步长；warmup 给二阶矩 v 时间学习梯度尺度。
</aside>

<!-- v -->

### 同一个参数走四步：m 累积、g 变号与 wd 支路

![同一个标量参数四步更新：SGD、Momentum、Adam、AdamW 的中间量与 θ 轨迹](/img/in-post/optimizers-from-sgd-to-adamw-four-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /optimizers-from-sgd-to-adamw.html 一.1，原文里这张图可以逐步播放。θ₀ = 1、η = 0.1、g = 0.5, 0.5, −0.1, 0.4：SGD 的 θ 0.95 → 0.90 → 0.91 → 0.87；Momentum 的 m 0.5 → 0.95 → 0.755 → 1.0795，θ 停在 0.6715；Adam 每步 dθ −0.1、−0.1、−0.0676、−0.0767，第 3 步 g 变号时 m 没有反向；AdamW 多一条用旧 θ 的 wd 支路（−0.01、−0.0089、−0.0078、−0.0071），θ 0.89 → 0.7811 → 0.7057 → 0.6219。
</aside>

<!-- v -->

### warmup 改变最初的 loss 轨迹

![峰值学习率 0.01 下有无 warmup 的 loss 对比](/img/in-post/dl-case-03-warmup.svg){: style="max-height: 410px"}

**warmup 将第一次更新的风险从 loss 4.59 降到 1.26。**

<aside class="notes" markdown="1">
原文：[/optimizers-from-sgd-to-adamw.html](/optimizers-from-sgd-to-adamw.html)。Adam 状态为 8 字节/参数；Llama-3-8B 对应 64 GB。
</aside>

---

## 07 · 正则化与泛化：过参数化不等于必然过拟合

**weight decay 将测试 loss 的上升从 0.55 压到 0.42；测试 loss 上升而准确率不变，是过度自信。**

![weight decay 如何改变参数范数与泛化](/img/in-post/dl-reg-weight-decay.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/regularization-and-generalization.html](/regularization-and-generalization.html)。正则化提供显式先验；过参数化区间还存在优化器选择的隐式正则化。
</aside>

<!-- v -->

### Double descent：插值阈值处的测试峰值

![模型宽度增加时训练与测试误差的 double descent](/img/in-post/dl-case-04-double-descent.svg){: style="max-height: 400px"}

**宽度 8–16 处测试 loss 从 2.07 冲到 5.48；参数是样本 407 倍时泛化最好。**

<aside class="notes" markdown="1">
原文：[/regularization-and-generalization.html](/regularization-and-generalization.html)。不要只看参数量；同时看训练/验证 gap、held-out 拐点与记忆探针。
</aside>

---

## 08 · CNN：局部连接与参数共享

**6×6 输入上的 3×3 卷积，对应 16×36 矩阵：144 个非零元素、只有 9 个自由参数。下图缩小到 4×4 输入（4×16 矩阵）。**

![3×3 核在 4×4 输入上滑过 4 个位置，展开成 4×16 稀疏矩阵](/img/in-post/cnn-from-lenet-to-resnet-and-vit-conv-matrix-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/cnn-from-lenet-to-resnet-and-vit.html](/cnn-from-lenet-to-resnet-and-vit.html)。卷积是带局部性和参数共享约束的线性层；深度扩大感受野，残差与归一化让深层网络可训练。二.2 的这张图原文里可以逐步播放：4×4 输入 1–16、3×3 核 1–9，窗口每到一个位置，核的 9 个权重填进 M 的一行（各行是第 0 行右移 0 / 1 / 4 / 5 列），9 个乘积相加得 348 / 393 / 528 / 573；M 共 64 个元素、36 个非零、9 个不同值。
</aside>

<!-- v -->

### 深度扩大感受野

![卷积层数与感受野的关系](/img/in-post/cnn-receptive-field.svg){: style="max-height: 400px"}

**3×3 卷积每增加一层，stride=1 时感受野边长增加 2。**

<aside class="notes" markdown="1">
原文：[/cnn-from-lenet-to-resnet-and-vit.html](/cnn-from-lenet-to-resnet-and-vit.html)。ViT 将图像切成 patch，再投影为 token。
</aside>

<!-- v -->

### 对照：MLP 第一层学到的图案

![两层 MLP 第一层 8 个神经元的权重：训练前是噪声，训练后中间出现正负条纹](/img/in-post/cnn-mlp-first-layer-weights.svg){: style="max-height: 400px"}

**MLP 的图案钉死在一个位置，每个 785 个参数；5×5 卷积核在整张图上共享，只要 26 个**

<aside class="notes" markdown="1">
原文：[/cnn-from-lenet-to-resnet-and-vit.html](/cnn-from-lenet-to-resnet-and-vit.html) 七.0。取训练后范数最大的 8 个神经元，上下两行颜色范围不同（±0.036 与 ±0.23）。四周仍是噪声：训练集里 67 个像素始终为 0，对应权重的梯度也始终为 0。
</aside>

---

## 09 · Embedding：one-hot 乘法等价于查表

**GPT-2 small 的输入 embedding 为 50,257×768，共 38,597,376 个参数，约占模型 31.0%。**

![one-hot 向量乘 embedding 矩阵等价于按 token ID 查一行](/img/in-post/emb-onehot-lookup.svg){: style="max-height: 390px"}

<aside class="notes" markdown="1">
原文：[/embedding-and-representation-learning.html](/embedding-and-representation-learning.html)。查表实现不必构造 one-hot；反向只更新被访问的行。Word2Vec 以上下文预测学习静态词向量，Transformer 表示则随上下文变化。
</aside>

<!-- v -->

### 负采样一步 SGD：只动被查到的行

![负采样一步 SGD：中心词查输入表一行，正样本和 2 个负样本查输出表三行，更新后只有这 4 行改变](/img/in-post/embedding-and-representation-learning-negsample-sgd-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /embedding-and-representation-learning.html 五.1，原文里这张图可以逐步播放。缩小示意 d = 2、k = 2、lr = 0.2：vc = (0.5, 0.5)，猫、球、狗的点积 0.4、0.6、0，σ = 0.599、0.646、0.500，误差 e = σ − label = −0.401、0.646、0.500；g_out[w] = e · vc，g_in = Σ e · vout[w] = (−0.083, 0.536)，梯度全部用更新前的行算完再更新。一步后 σ 变为 0.605、0.614、0.482，两张表其余 8 行不动。文中 d = 8、k = 5 的例子一步只从 0.502 到 0.507。
</aside>

<!-- v -->

### 表示由什么信号学到

![从计数、预测、重建、对比、自蒸馏与监督信号得到 Embedding](/img/in-post/dl-emb-supervision-signals.svg){: style="max-height: 400px"}

**Embedding 同时回答嵌入什么、用什么训练信号，以及是否依赖上下文。**

<aside class="notes" markdown="1">
原文：[/embedding-and-representation-learning.html](/embedding-and-representation-learning.html)。
</aside>

---

## 10 · RNN：BPTT 衰减催生 attention

**谱半径 0.9 的 16 维矩阵：20 步剩 4.56e-3；谱半径 1.5 时 30 步涨到 17.4**

![RNN 反向传播中梯度随时间步衰减](/img/in-post/rnn-bptt-decay.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/rnn-lstm-and-the-birth-of-attention.html](/rnn-lstm-and-the-birth-of-attention.html)。LSTM 的细胞状态提供时间上的残差通路；Bahdanau attention 让每个解码步直接访问编码器全部状态。
</aside>

<!-- v -->

### LSTM：沿细胞状态保留梯度

![LSTM 细胞中的输入门、遗忘门与输出门](/img/in-post/rnn-lstm-cell.svg){: style="max-height: 400px"}

**遗忘门偏置初始化为 1 后，20 步和 40 步任务从学不会变为 500 步内学会。**

<aside class="notes" markdown="1">
原文：[/rnn-lstm-and-the-birth-of-attention.html](/rnn-lstm-and-the-birth-of-attention.html)。attention 绕过固定向量瓶颈；Transformer 再去掉循环，换取并行。
</aside>

<!-- v -->

### BPTT 连乘 vs 细胞状态连乘

![标量 RNN（w = 0.9）最后 5 步的反向因子与累乘，对比 LSTM 的 c 路径每步只乘 f = 0.9](/img/in-post/rnn-lstm-and-the-birth-of-attention-bptt-vs-cell-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rnn-lstm-and-the-birth-of-attention.html 四.2，原文里这张图可以逐步播放。标量 RNN h_t = tanh(w·h_{t−1} + x_t)、w = 0.9、T = 30，只画最后 5 步：反向因子 w(1 − h_t²) 依次是 0.697、0.298、0.367、0.889、0.453，∂h₃₀/∂h₂₅ 累乘到 0.0307（30 步是 2.70e−14）；LSTM 的 c 路径每步只乘 f = 0.9，5 步剩 0.590（30 步 0.0424）。图里只画 ∂c_t/∂c_{t−1} 的 diag(f_t) 项。
</aside>

<!-- v -->

### Bahdanau attention 逐行填出对齐矩阵

![倒序任务 T = 8 的对齐矩阵：每个解码步用 s_{k−1} 打分、softmax、加权求和成 c_k，8 行连成错开一格的反对角线](/img/in-post/rnn-lstm-and-the-birth-of-attention-bahdanau-align-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rnn-lstm-and-the-birth-of-attention.html 六.2，原文里这张图可以逐步播放。训好的 GRU + Bahdanau attention（整句正确率 91.3%）的一个样本：第 1 步 0.89 在 h₈，第 2 步仍在 h₈（0.92），之后第 k 步看 h_{10−k}（0.98、0.90、0.95、0.86、0.98、0.81）。打分 e 脚本没有输出，图里只画 softmax 后的 α。
</aside>

---

## 贯穿十篇的线索

![一次训练的完整步骤：前向、损失、反向、更新与验证](/img/in-post/dl-recap-training-step.svg){: style="max-height: 420px"}

**每个模块都要同时检查公式、形状、数值与训练信号。**

<aside class="notes" markdown="1">
系列总结：[/deep-learning-foundations-series-recap-and-self-test.html](/deep-learning-foundations-series-recap-and-self-test.html)。梯度连乘贯穿激活、初始化、归一化、残差与 RNN；损失定义训练目标，优化器控制更新，正则化影响泛化。
</aside>

---

## 常见误区

- 反向传播要显式构造 Jacobian——只算 VJP。
- 初始化正确就能保证深网络稳定——它只管训练起点。
- Adam + L₂ 等于 AdamW——前者的衰减会被自适应尺度改变。
- 参数比样本多就一定过拟合——过参数化区间还要看优化器挑出的解。
- Embedding 是 one-hot 的另一个名字——它是按 ID 查得的可学习向量。
- RNN 记不住远处是因为状态太小——关键瓶颈是训练信号传不到。
{: .fragments}

<aside class="notes" markdown="1">
细节与自测答案见系列总结：[/deep-learning-foundations-series-recap-and-self-test.html](/deep-learning-foundations-series-recap-and-self-test.html)。
</aside>

---

## 下一步

- **原文**：总纲 [/deep-learning-foundations.html](/deep-learning-foundations.html) · 总结与通关自测 [/deep-learning-foundations-series-recap-and-self-test.html](/deep-learning-foundations-series-recap-and-self-test.html)
- **配套代码**：[ai-learning-labs/deep-learning-foundations](https://github.com/arganzheng/ai-learning-labs/tree/main/deep-learning-foundations)
- **往后读**：[Transformer 原理与实现](/transformer-and-llm-structure-implementation-and-evolution.html) · [现代 LLM 结构](/llm-architecture-evolution-roadmap-from-gpt2.html)

<aside class="notes" markdown="1">
十篇正文按 01–10 排序；第 11 篇系列总结与通关自测：[/deep-learning-foundations-series-recap-and-self-test.html](/deep-learning-foundations-series-recap-and-self-test.html)。
</aside>
