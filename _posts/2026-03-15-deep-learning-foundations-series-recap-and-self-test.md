---
layout: post
series: deep-learning-foundations
title: "深度学习基础（11）：系列总结与通关自测"
subtitle: "Deep Learning Foundations: Series Recap and Final Self-Test"
tags: [AI, Deep Learning, LLM]
catalog: true
date: 2026-03-15 20:00:00
updated: 2026-12-29
---

十篇正文回答了一个问题：**一个几十层甚至上百层的网络，为什么能训、什么时候不能训、训不动的时候该看哪个数字**。[《深度模型演进史》](/evolution-of-deep-models-from-perceptron-to-transformer.html)用三起两落的时间线串起阈值单元、感知机、反向传播、CNN、Embedding、RNN、attention 与 Transformer，也用 XOR 区分“能表示”与“能学会”；[《损失函数》](/loss-functions-from-mse-to-dpo.html)把「好」写成一个可求导的数，第三至第七篇是训练动力学——反向传播写出梯度，激活函数改变梯度，初始化 / 归一化 / 残差稳定深层，优化器定步长，正则化讨论泛化；后三篇分别讲视觉、表示与序列结构。十篇合起来，是 Transformer 组件的来历，也是读预训练技术报告中训练配方的公式出处。

回看这段历史，可以记住三件事：

1. 单个线性边界无法表达 XOR；
2. 多层网络的表达能力要靠反向传播、初始化、数据与算力才能变成可训练系统；
3. 卷积、词向量、循环与 attention 是交叉发展的分支，并非一条必然的进步直线。

演进史的复习题：

1. 感知机与 ADALINE 的更新分别看什么误差？
2. 万能逼近定理为什么不能保证训练成功？
3. AlexNet 的 top-5 结果与 Transformer 的 BLEU / 训练成本分别说明了什么？

本文不讲新内容，做三件事：

1. 把十篇压成一张表与十段回顾；
2. 把贯穿系列的几条线拎出来；
3. 给一套通关自测——判断与计算、跨篇综合、面试题，以及激活函数与 Embedding 的加试。

各篇末尾的自测检验的是"这一篇读懂了没有"，这里检验的是"十篇能不能连起来用"。

> **读完这十篇，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是"读过"还是"掌握"了？[^q2]**

下图的箭头是**推导或前置上的依赖**（箭头尾端的结论被箭头头端当作前提），不是阅读顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：深度学习基础全景：写出梯度、看激活、稳定训练、定步长、看泛化，再走过卷积、表示与循环
flowchart TB
    H["<b>01 深度模型演进史</b><br/>感知机 → Transformer"] --> D0["<b>02 损失函数</b><br/>• 「好」写成可求导的标量<br/>• $$G_Z = (P - Y)/m$$ 是反向起点"]
    D0 --> D1["<b>03 反向传播</b><br/>写出那串 Jacobian 的乘积"]
    D1 --> D2["<b>04 激活函数</b><br/>非线性改变梯度与 FFN"]
    D2 --> D3["<b>05 初始化 / 归一化 / 残差</b><br/>稳定深层训练"]
    D3 --> D4["<b>06 优化器</b><br/>稳定梯度后怎样定步长"]
    D4 --> D5["<b>07 正则化与泛化</b><br/>挑出的解为什么泛化"]
    D3 --> D6["<b>08 CNN</b><br/>• 局部性<br/>• 参数共享<br/>• 残差"]
    D6 --> D7["<b>09 Embedding</b><br/>离散 token → 可学习向量"]
    D7 --> D8["<b>10 RNN</b><br/>• BPTT 衰减<br/>• attention 的前史"]
    D8 -. "seq2seq 瓶颈 → attention 诞生" .-> T["→ L4 Transformer"]
    D6 -. "patch → token（ViT）" .-> T

```

再把十篇对到一次训练迭代的流水线上——数据进来，模型前向，loss 出一个标量，反向沿计算图传梯度，优化器更新权重，回到模型开始下一步。每一篇负责这条链上的一段：

![一次训练迭代的流水线：数据 → 模型（04 激活嵌在每层、05 初始化/归一化/残差保恒等通路；08/09/10 是可替换结构）→ 02 损失函数 → 03 反向传播 → 06 优化器，更新 θ 回到模型；07 正则化挂在 loss 与优化器上](/img/in-post/dl-recap-training-step.svg)

## 一、总览：系列回答的问题与主线

系列的主张是：**深网络训练里的每个现象都能推到公式、代到数字、用几十行代码复现，然后在 LLM 里认出它的形态**。主线是一条连乘链：前向的方差每层乘一个因子、反向的梯度是一串 Jacobian 的乘积，因子偏离 1 就指数放大或消失——[《反向传播》](/backpropagation-by-hand.html)写出这串乘积，[《激活函数》](/activation-functions-from-sigmoid-to-swiglu.html)展示激活导数如何改变它，[《训练为什么不稳定》](/initialization-normalization-and-residual.html)用初始化 / 归一化 / 残差稳定深层，[《优化器》](/optimizers-from-sgd-to-adamw.html)定步长，[《正则化与泛化》](/regularization-and-generalization.html)讨论泛化；[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)与[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)在卷积与循环两条线上再看同一条链，[《Embedding 与表示学习》](/embedding-and-representation-learning.html)补上离散 token 如何变成上下文表示。十篇用配套脚本与 NumPy 小框架，实验可在笔记本 CPU 上复现。

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 公式 |
|---|---|---|---|
| [《深度模型演进史》：深度模型演进史](/evolution-of-deep-models-from-perceptron-to-transformer.html) | 深度模型如何从感知机走到 Transformer？ | 结构偏置逐步解决线性表达、梯度传播、视觉与序列建模问题<br/>能表示不等于能学会 | XOR：ADALINE 最小二乘 MSE 0.25<br/>MLP H=2 有 13/20 seeds 达到 100%，H=4 为 20/20 |
| [《损失函数》：损失函数](/loss-functions-from-mse-to-dpo.html) | 「好」怎样写成一个可求导的数？分类为什么不用 MSE？ | 训练只能优化一个可求导标量；loss = 概率假设取负对数<br/>MSE 对 logit 的梯度多乘一个 $$\sigma'$$，饱和区被杀死<br/>focal 按 $$(1-p_t)^\gamma$$ 降权简单样本<br/>label smoothing 给 logit 差有限最优点 | 初始 loss $$\approx \ln C$$（10 类 2.30，GPT-2 10.82）<br/>$$z=-6$$ 时 MSE 梯度是 CE 的 $$1/405$$<br/>focal 把 0.2% 少数类召回 7.4% → 21.6%<br/>CE 94.50% 对 MSE 91.40% |
| [《反向传播》：反向传播](/backpropagation-by-hand.html) | 不用框架能不能手推并手写两层网络的反向传播？为什么训练 FLOPs 是 $$6ND$$、激活为什么要存？ | 反向传播 = 沿计算图反向拓扑序对每个算子算一次 VJP，从不构造 Jacobian<br/>梯度与被求导的量同形<br/>每个 Linear 反向做两个 GEMM，所以反向 = 2 × 前向<br/>$$\partial L / \partial W = X^T G$$ 需要本层输入，所以激活要存 | $$\partial L/\partial W = X^T G$$、$$\partial L/\partial X = G W^T$$、$$(P - Y)/m$$<br/>$$6ND$$，激活重算 $$8ND$$<br/>实测比值 2.00<br/>激活 552 KiB 对权重 795 KiB，batch × 32 → 17.3 MiB<br/>梯度检查 float64、相对误差 $$< 10^{-6}$$ |
| [《激活函数》：激活函数](/activation-functions-from-sigmoid-to-swiglu.html) | 为什么网络需要非线性？sigmoid、ReLU、GELU 与 SwiGLU 的梯度和代价有什么不同？ | sigmoid 饱和使深层梯度连乘衰减<br/>ReLU 正半轴梯度为 1<br/>GELU / SiLU 平滑门控，SwiGLU 把门控用于 FFN | $$\sigma'(x)\le0.25$$，$$0.25^{10}\approx9.54\times10^{-7}$$<br/>20 层 MLP 三 seed 准确率：sigmoid 10.64%，tanh 90.48%，SiLU 92.88% |
| [《训练为什么不稳定》：初始化、归一化与残差](/initialization-normalization-and-residual.html) | 64 层 MLP 不加技巧为什么训不动？三样东西各修哪一段？ | 深网络的稳定性是连乘问题<br/>初始化只管 $$t = 0$$，归一化切断前向的连乘但修不了反向，残差把 Jacobian 变成 $$I + J$$ 给梯度一条恒等通路<br/>三样必须同用，Pre-Norm 是当前摆法 | $$\text{Var}(y) = n_{in}\sigma_w^2 \text{Var}(x)$$，Kaiming $$2/n_{in}$$<br/>$$2^{-32}$$、$$0.9^{128} \approx 1.4 \times 10^{-6}$$<br/>残差流无归一化每层翻倍（$$2^{64}$$）、Pre-Norm 线性<br/>GPT-2 缩放 $$1/\sqrt{2L}$$<br/>Pre-Norm 梯度 0.12–0.15 对 Post-Norm 0.51–1.96<br/>0.02 |
| [《优化器》：优化器](/optimizers-from-sgd-to-adamw.html) | Adam 的两个矩各做什么？AdamW 与 $$L_2$$ 为什么不一样？warmup 为什么不能省？batch 变大学习率怎么变？ | Adam 让每个参数步长 $$\approx \eta$$、与梯度大小无关，因此第一步是满步长 $$\eta \cdot \text{sign}(g)$$、必须 warmup<br/>$$L_2$$ 被 $$1/\sqrt{v}$$ 缩放而 AdamW 不被<br/>线性 scaling 在临界 batch 内成立<br/>裁剪限制步长上界 | Momentum 有效学习率 $$\times 1/(1-\beta)$$<br/>$$\beta_2 = 0.95$$ 记 20 步<br/>8 字节 / 参数，Llama-3-8B 64 GB，16 字节里的 12<br/>$$\lVert W_1 \rVert$$ 22.6 → 2.3、95.6% → 86.2%<br/>warmup：4.59 对 1.26<br/>scaling 到 512 成立、2048 发散<br/>裁剪 1.0 |
| [《正则化与泛化》：正则化与泛化](/regularization-and-generalization.html) | 参数是样本几百倍的网络为什么不过拟合？什么数据规模、多少 epoch 后会？怎么提前看到？ | 先算参数 / 数据比定区间<br/>过参数化时优化器挑最小范数、平坦、先学简单的解——隐式正则化<br/>double descent 越过插值阈值再变好<br/>预训练在数据主导区间里不用 dropout、一个 epoch<br/>SFT 与奖励模型把模型放回过参数化区间 | $$N/D$$：预训练 0.0005、SFT 1600、RM 160、实验 407<br/>宽度 8 测试 loss 5.48、2048 最好 14.5%<br/>wd 把 0.55 压到 0.42，dropout 0.62<br/>重复 4 epoch 以内几乎无损<br/>2 万字符第 16 epoch 拐点、记忆率 10%，20 万第 8 epoch，200 万未到 |
| [《CNN》：CNN](/cnn-from-lenet-to-resnet-and-vit.html) | 卷积的局部连接与权重共享解决什么？ResNet 如何让网络加深，ViT 又为何能去掉卷积？ | 卷积把局部性和平移等变性写进结构<br/>残差让深度增加后仍可训练<br/>数据足够时，ViT 可以从 patch token 学习空间关系 | plain-56 loss 0.72，残差网络 0.13<br/>LeNet-5 61,706 参数、0.82% 错误率<br/>224×224 图像切成 196 个 patch token |
| [《Embedding 与表示学习》：Embedding 与表示学习](/embedding-and-representation-learning.html) | 离散 token 怎样变成可学习向量？Word2Vec 如何组织几何结构，为什么还需要上下文表示？ | embedding 是按 token id 查表<br/>预测目标与上下文会塑造向量邻域，但静态词向量不随上下文变化 | GPT-2 small 输入表 38,597,376 参数、约占 31.0%<br/>text8 全量 17,005,207 词、词表 71,290，100 维 skip-gram |
| [《RNN》：RNN](/rnn-lstm-and-the-birth-of-attention.html) | RNN 为什么记不住 20 步外的东西？遗忘门与残差什么关系？attention 为解决什么被发明、为什么取代了 RNN？ | BPTT 是同一个 $$W$$ 的连乘，训练信号传不到远处<br/>LSTM 的 $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$$ 是时间上的残差，遗忘门偏置要初始化为 1<br/>attention 为绕过 seq2seq 的固定向量瓶颈而生，然后人们发现循环可以不要 | $$J_k = \text{diag}(1 - h_k^2) W$$<br/>20 步外千分之四、60 步外 $$10^{-10}$$<br/>RNN 10 步失败<br/>$$0.5^{20} \approx 10^{-6}$$、$$\sigma(1) = 0.73$$<br/>倒序 16 token 整句 0% → 76%<br/>attention 算力 4.5 倍<br/>$$O(T^2 d)$$ 对 $$O(T d^2)$$ |

Table: 十篇的核心问题、结论与必记公式

十篇各有一个案例和几张原论文的结构图，合起来是一条能亲手复现的历史线：

| 篇 | 案例 | 记住的一个数 | 原论文图 |
|---|---|---|---|
| 一 | XOR：感知机、ADALINE 与两层 MLP | AND 第 6 轮零误分<br/>XOR 最少 3 次误分，权重状态自第 2 轮起周期 1（输出 `(2, 1)`）<br/>H=4 20/20 | 时间线与 XOR 决策边界 / 训练曲线 |
| 二 | MNIST 四个实验：MSE vs CE、focal vs CE、label smoothing 校准、噪声图上的概率 | CE 94.50% 对 MSE 91.40%<br/>少数类召回 7.4% → 21.6%<br/>ECE 0.96% → 13.00%<br/>噪声图最大概率平均约 0.7 | — |
| 三 | MNIST，120 行 NumPy 从零 | 15 个 epoch 97.6%，错 239 张 | — |
| 四 | 20 层 MLP 六种激活函数，三 seed | sigmoid 10.64%，SiLU 92.88%<br/>多数结果区间重叠 | 六种激活函数与导数曲线 |
| 五 | 64 层 MLP 的七种接法 | 只有 Pre-Norm 在 lr 0.05 / 0.005 下都能训 | Xiong 2020 Post-LN vs Pre-LN |
| 六 | 四种优化器 × 五个学习率<br/>64 层网络 warmup | 最优 lr 差 300 倍、成绩差不到半个点<br/>1e-2 无 warmup 冲到 4.59 | Kingma & Ba 2014 Algorithm 1 |
| 七 | 1,000 张图的过拟合<br/>宽度扫描 | 测试 loss 0.40 → 0.55 而准确率不动<br/>double descent 尖峰在宽度 8–16 | Srivastava 2014 dropout<br/>Nakkiran 2019 |
| 八 | 复现 LeNet-5 | 61,706 个参数、5 个 epoch、0.82% | LeNet-5、AlexNet、VGG 表、ResNet 残差块 / bottleneck、ViT |
| 九 | 完整 text8 上的 skip-gram negative sampling | 17,005,207 词、71,290 词表、subsampling 后 5,597,324 词<br/>100 维、3 epochs、CPU 310 秒 | Word2Vec / negative sampling |
| 十 | 字符级 LSTM 写莎士比亚 | 与 nanoGPT 用同样多的数据，val 1.71 vs 1.92，LSTM 更好 | Graves 2013 展开 RNN / LSTM 细胞<br/>Sutskever 2014<br/>Bahdanau 2015 结构与对齐 |

Table: 十个案例与原论文图一览

案例之外，各篇还有一组几十行的数字小玩具（`case_*_toys.py`，输出固定可复现），本篇用到的实测数如下：

| 篇 | 玩具 | 一个关键数 |
|---|---|---|
| 二 | `case_02_loss_toys.py` lm-init / dpo | 均匀初始化实测 CE 10.826 ≈ ln 50257 = 10.825；DPO 一对样本 loss 0.6303 |
| 五 | `case_05_init_toys.py` layer-var / residual-var | Kaiming 单层 Var 实测 2.004 vs 公式 2.003；64 块残差流无归一化 std 6.0×10⁹（公式 2³²） |
| 六 | `case_06_optimizer_toys.py` one-step / warmup | Adam 第一步 Δθ = −0.100 = −η·sign(g)；同配置无 warmup 第 5 步 loss 5.73 |
| 七 | `case_07_reg_toys.py` wd-poly / dropout | λ=1e-3 测试 MSE 0.0401 vs λ=0 的 7.3×10⁴；inverted dropout 大样本输出均值 0.997 ≈ 1 |
| 八 | `case_08_cnn_toys.py` conv-as-matrix / receptive-field | 卷积展开矩阵与 conv2d 差 0（4×16、36 非零、9 自由参数）；3 层 3×3 感受野公式=实测=7 |
| 九 | `case_09_emb_toys.py` onehot-lookup | 查表与 one-hot 乘差 0；序列 [2,0,2] 的 W.grad 只有第 0、2 行非零，第 2 行恰 2 倍 |
| 十 | `case_10_rnn_toys.py` bptt-decay / lstm-gate | 标量 w=0.5 时 30 步梯度剩 8.5×10⁻¹⁹<br/>矩阵版谱半径 1.5 时 ‖J‖ 反而涨到 17.4<br/>0.99³⁰=0.740 |

Table: 各篇小玩具与关键实测数（labs `deep-learning-foundations/`）

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 一 | 演进史总览与 XOR 案例 |
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿十篇的五条线：连乘与恒等通路、尺度与有效学习率、噪声与区间、诊断曲线、Transformer 部件的来历 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 12 题、B 跨篇综合 5 题、C 面试题 7 题、D 掌握判据、E 激活函数与 Embedding 加试、F 模型演进史加试 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 0. 第一篇：深度模型演进史——从感知机到 Transformer

**核心问题**：深度模型怎样从只能算逻辑的阈值单元走到 Transformer？三起两落各由什么触发？「能表示」与「能学会」差在哪？

**结论**：单个线性阈值单元只能画一条直线——XOR 的四个点要求相互矛盾的不等式，感知机在 AND 上第 6 轮零误分、在 XOR 上却怎么也学不会（最少 3 次误分、权重周期打转）。加一层隐藏层把四个输入折进 $$(h_1,h_2)$$ 空间就成线性可分——这解决了「表示」；「学会」还要反向传播（1986）、可用的初始化与激活、数据与算力。1958 年感知机用电机调电位器，2012 年 AlexNet 用两块 GTX 580 训 60M 参数拿到 top-5 15.3%（第二名 26.2%），2017 年 Transformer 去掉了循环与卷积只用 attention，WMT14 英德 28.4 BLEU、8 块 P100 训 3.5 天——每一步兴起都是结构、算法、数据与算力同时到位。

**必记**：

- XOR：感知机 100 轮不收敛；手工 OR+NAND 隐藏层把 $$(0,1)$$、$$(1,0)$$ 映到同一隐藏点 $$(1,1)$$，直线 $$h_1+h_2=1.5$$ 分开；[《深度模型演进史》](/evolution-of-deep-models-from-perceptron-to-transformer.html)的 XOR 案例里 H=2 的 MLP 只有 13/20 个种子学到 100%、H=4 全部 20/20——能表示 ≠ 能学会。
- 深网络难训的直接证据跨篇看：sigmoid 下 10 层 MLP 首层梯度范数只有末层的 $$2.87\times10^{-6}$$（[《激活函数》](/activation-functions-from-sigmoid-to-swiglu.html)实测）；这解释了第二次寒冬与 2006 年逐层预训练。
- 里程碑数字：LeNet-5 61,706 参数（[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)复现 0.82%）、AlexNet 60M / 15.3%、ResNet 152 层 top-5 3.57%、Transformer 28.4 BLEU。

**常见误解**：「Minsky 一本书杀死了连接主义」——寒冬是能力边界、硬件数据条件与资助决策共同作用；「Transformer 是历史主线唯一终点」——CNN、Embedding、RNN 是并行分支，attention 最后把序列这条线换掉。

### 1. 第二篇：损失函数——怎样把「好」写成一个可求导的数

**核心问题**：训练任务怎样变成一个可求导的标量？不同任务为什么选不同的 loss？loss 曲线不对时往哪看？

**结论**：梯度下降只认一个标量；损失函数是把任务翻译成这个数的一步，依据几乎都是「假设生成分布 → 最大似然 → 取负对数」——MSE 是高斯噪声、CE 是类别分布、Huber 在两段之间折中。分类不用 MSE 的原因在梯度而不是直觉：MSE 对 logit 的梯度多乘一个 $$\sigma'(z)$$，$$z=-6$$ 时只剩 CE 的 $$1/405$$，饱和区被杀死。不均衡给 loss 加权（weighted CE）或给难度加权（focal 的 $$(1-p_t)^\gamma$$）；过度自信把 one-hot 换成平滑目标，logit 差的最优点变有限（$$g^*=\ln 81$$）。语言模型是每步 $$V$$ 分类的 CE，初始 loss $$\approx \ln V$$（GPT-2 10.82），logits 漂移用 z-loss；对比学习是 batch 内 softmax 的 InfoNCE；偏好学习是 Bradley–Terry 形式的 DPO——赢的样本概率升、输的降，$$\beta$$ 拉住参考模型。

**必记**：

- 初始 loss $$\approx \ln C$$：10 类 2.30、Llama-3 的 $$V$$ 128256 给 11.8——远离这个数就是初始化错或标签泄漏。
- CE 对 logit 的梯度是 $$p-y$$；MSE 多乘 $$\sigma'$$——同一个网络一个 epoch：CE 94.50% 对 MSE 91.40%，前 50 步梯度范数 1.66 对 0.53。
- focal $$\gamma=2$$ 把 $$p_t=0.9$$ 相对 $$p_t=0.5$$ 的权重压到 0.04；类 9 砍到 0.2% 时 CE 召回 7.4%、focal 21.6%。
- label smoothing 把置信度压低：one-hot ECE 0.96%、平均置信度 93.6% → 平滑 ECE 13.00%、81.4%——对本来校准的模型是另一种偏差。
- z-loss 的 $$\lambda \log^2 Z$$ 惩罚 logsumexp 过大；InfoNCE 的分母是 batch 内全部负例；DPO 在 $$\log(\pi_\theta/\pi_{ref})$$ 差上做 logistic 回归。

### 2. 第三篇：反向传播——手推一个两层网络

**核心问题**：不用框架，能不能手推并手写一个两层网络（Linear → ReLU → Linear → softmax → 交叉熵）的反向传播，用有限差分验证到 $$10^{-6}$$ 以内？能不能由此说出为什么训练 FLOPs 是 $$6ND$$、为什么激活要存？

**结论**：反向传播的精确含义是"按计算图的反向拓扑序，对每个算子算一次 VJP $$J^T v$$"——从不构造 Jacobian，因为本文第一层的 Jacobian 拉直后有 13 GB，而 VJP 的结果只有输入那么大。Linear 层的三条公式 $$\partial L/\partial W = X^T G$$、$$\partial L/\partial X = G W^T$$、$$\partial L/\partial b = \sum_i G_{i,:}$$ 不必背：**梯度与被求导的量同形**，加上"只能用手头的量做矩阵乘"，形状就唯一确定了公式。逐元素算子的反向是上游梯度乘导数；softmax 与交叉熵合并求导得 $$(P - Y)/m$$，分开算数值更差。前向一个 Linear 做一次 GEMM（$$2mkn$$），反向做两次（$$X^T G$$ 与 $$G W^T$$），所以反向 = 2 × 前向；每个参数前向 $$2N$$ / token、反向 $$4N$$，训练 $$6ND$$，Llama-3-8B 训 15T 是 $$7.2 \times 10^{23}$$。$$\partial L/\partial W$$ 需要本层的输入 $$X$$，它是前向的中间结果，所以激活必须留到反向——激活显存与 batch × 序列长度 × 层数 × 宽度成正比、与参数量无关；gradient checkpointing 只存每块的输入、反向时重算，多一次前向（$$6N \to 8N$$，约 33%），FlashAttention 是它的算子级版本。

**必记**：

- 三条形状公式与 $$(P - Y)/m$$；反向 3–5 重复若干次就是任意深度的 MLP，Transformer 的 FFN 就是一个两层 MLP。
- 实测：前向 52.0 MFLOPs、反向 104.1 MFLOPs、比值 2.00；$$6ND$$ 与激活重算的 $$8ND$$——"MFU 按 $$6ND$$、HFU 按 $$8ND$$"的区别在此。
- 激活 552 KiB 对权重 795 KiB（batch 128）；batch 4096 时激活 17.3 MiB，权重不变。
- 梯度检查：float64、中心差分（误差 $$O(\epsilon^2)$$）、相对误差；$$< 10^{-6}$$ 通过，$$> 10^{-2}$$ 一定有错；fp32 下 $$\epsilon = 10^{-6}$$ 的舍入误差约 0.1，毫无意义。实测最大相对误差 $$1.1 \times 10^{-7}$$，与 autograd 差 $$10^{-8}$$。
- 训练前两个 sanity check：初始 loss 接近 $$\ln C$$（10 类 2.30，LLM $$\ln V \approx 11.8$$）；能过拟合一个 16 样本的小 batch。
- Autograd 四件事：录带、每个算子的 backward、saved tensors（反向后释放，所以不能反向两次）、`.grad` 累加（所以要 `zero_grad()`，梯度累积正是利用它）。

**常见误解**："激活显存与参数量成正比"——不是，它与 batch、序列长度、层数、宽度成正比，与参数量无关，长上下文训练的激活会远超权重。另一个："梯度检查在 float32 上做也行"——fp32 机器精度 $$10^{-7}$$，有限差分的舍入误差在 $$10^{-1}$$ 到 $$10^{-3}$$ 量级，分不清对错。

### 3. 第四篇：激活函数——从 sigmoid 到 SwiGLU

**核心问题**：为什么深度网络不能只堆 Linear？不同激活函数怎样影响梯度、表示与计算成本？

**结论**：激活提供非线性，也把导数带进反向传播。sigmoid 的最大导数只有 0.25，深层连乘后梯度可降到约 $$10^{-10}$$；tanh 在零附近斜率接近 1 且以零为中心；ReLU 正半轴梯度为 1，但预激活长期为负的单元会死亡。GELU / SiLU 是平滑门控，SwiGLU 则把门控扩展到 FFN。激活计算本身便宜，但大张量上的逐元素算子常受内存流量限制，融合能减少读写与 kernel launch。

**必记**：

- $$\sigma'(x)\le0.25$$，所以 $$0.25^{10}=9.54\times10^{-7}$$；20 层 MLP 的 sigmoid 首层梯度约 $$3.94\times10^{-10}$$，测试准确率接近机会水平。
- 三 seed 平均准确率：sigmoid 10.64% [10.28, 11.35]；tanh 90.48% [89.84, 91.20]；ReLU 91.88% [91.16, 92.49]；LeakyReLU 92.02% [91.89, 92.15]；GELU 92.22% [91.87, 92.48]；SiLU 92.88% [92.63, 93.02]。除 sigmoid 外，多数组间范围重叠，不能据此断言普遍赢家。
- sigmoid、tanh、ReLU、LeakyReLU、GELU、SiLU 的函数与导数曲线分别绘制；案例固定 Kaiming 初始化与优化器，避免把差异归因于不同配方。

**常见误解**："ReLU 梯度要么消失要么爆炸"——正半轴导数恒为 1，梯度能通过；风险是单元对所有输入都落在负半轴，梯度永远为零。"SwiGLU 只是换个激活函数"——它有 gate / up / down 三个矩阵，隐藏宽度通常缩到约三分之二以维持参数预算。

### 4. 第五篇：训练为什么不稳定——初始化、归一化与残差

**核心问题**：一个 64 层的 MLP 不加任何技巧为什么训不动？初始化、归一化、残差三样东西各修了哪一段，缺了哪一样会怎样？

**结论**：$$L$$ 层网络的前向是 $$L$$ 个因子的连乘、反向是 $$L$$ 个 Jacobian 的乘积，任何一个因子系统性地偏离 1 就指数放大或消失。一层 $$y = Wx$$ 让方差乘 $$n_{in}\sigma_w^2$$，ReLU 再砍一半，所以 Kaiming 是 $$2/n_{in}$$；用错成 $$1/n_{in}$$，64 层后标准差是 $$2^{-32}$$，loss 停在 $$\ln 10$$ 一步不动。但**初始化只能修初始时刻**：训练开始后 $$W$$ 会变，随机矩阵乘积的分布会越来越宽——Kaiming 的 64 层 plain 网络前向正常、梯度范数却在层间从 1.7 波动到 13，学习率 0.05 第 4 步 NaN。归一化在每层把前向方差拉回 1、切断前向的连乘，并带来尺度不变性（$$\text{Norm}(cx) = \text{Norm}(x)$$，前面那个权重的梯度与其范数成反比），但它修不了反向——64 层无残差加 LN 仍几乎训不动（37%）。残差把每层的 Jacobian 变成 $$I + J$$，乘积展开后有一项恒等，梯度到每一层都有一条不经过任何 Jacobian 的直达通路，各层梯度范数均匀得像同一层。代价是残差流方差只增不减：无归一化时每层翻倍（$$2^{64}$$，第 2 步 NaN），Pre-Norm 下线性增长，GPT-2 再把残差分支初始化乘 $$1/\sqrt{2L}$$ 压平；缩放只修初始时刻，**残差与归一化必须同用**。Pre-Norm 保住恒等通路、各层梯度同量级、能用大学习率；Post-Norm 顶层梯度是底层的 4 倍，需要 warmup、深了难训。七种配置里只有 prenorm 在两个学习率下都正常。

**必记**：

- $$\text{Var}(y_i) = n_{in}\sigma_w^2\sigma_x^2$$；Xavier $$1/n_{in}$$（折中 $$2/(n_{in} + n_{out})$$），Kaiming $$2/n_{in}$$；反向要 $$1/n_{out}$$，只要比例不系统性偏向一边，另一方向只是常数因子。
- $$\sqrt{2/n_{in}}$$：256 → 0.088，768 → 0.051，4096 → 0.022，8192 → 0.0156；LLM 的 0.02 是不随宽度变的常数，靠归一化兜底，代价是最优学习率随宽度漂移（$$\mu$$P 要解决的）。
- BatchNorm 沿 batch、LayerNorm 沿特征（$$2d$$ 参数）、RMSNorm 不减均值（$$d$$ 参数）；序列模型不用 BN 的三个原因：统计量随 batch 变、padding 与变长、推理时用滑动平均导致训练推理不一致。
- 残差流：无归一化 $$2^{64}$$（实测第 64 块标准差 $$6.0 \times 10^9$$）；Pre-Norm 第 1 块到第 64 块标准差 1.66 → 8.11（线性方差增长），加 GPT-2 缩放后 1.29 → 1.46；GPT-2 small 缩放 $$1/\sqrt{24} = 0.20$$，Llama-3-70B $$1/\sqrt{160} = 0.079$$。
- Pre-Norm 梯度范数 0.12–0.15，Post-Norm 0.51–1.96；lr 0.05 时 Pre-Norm 91.6%、Post-Norm 8.8%。Pre-Norm 需要 final norm。
- 规模化补丁各针对一个失稳来源：QK-norm（attention logits 增长）、z-loss $$10^{-4}(\log Z)^2$$（lm_head logits 漂移）、$$\mu$$P（学习率随宽度漂移）、$$\beta_2$$ 0.999 → 0.95；诊断看三条曲线：各层激活 RMS、各层梯度范数、$$\lVert \Delta W \rVert / \lVert W \rVert$$（约 $$10^{-3}$$）。

**常见误解**："加了 LayerNorm 就能训深网络"——LN 只修前向，反向仍是 64 个 Jacobian 的乘积，实测无残差的 ln 配置 300 步只到 37%。另一个："残差加了缩放就不需要归一化"——res-nonorm-scaled 初始统计完全正常，但 lr 0.05 与 0.005 都发散，要降到 0.001（比 prenorm 小 50 倍）才能训。

### 5. 第六篇：优化器——从 SGD 到 AdamW 与学习率调度

**核心问题**：Adam 的两个矩各在做什么？为什么 AdamW 与在 loss 里加 $$L_2$$ 不一样？warmup 为什么在 Adam 下几乎不能省？batch 变大时学习率该怎么变、变到哪里为止？

**结论**：从 SGD 出发每加一个部件就问"改变了更新量的哪个性质、代价是什么"。mini-batch 梯度无偏、方差 $$\propto 1/B$$，由此得线性 scaling 规则（$$B$$ 乘 $$k$$、$$\eta$$ 乘 $$k$$），只在"$$k$$ 步内梯度基本不变"时成立——实测 $$B$$ 到 512 成立、2048 发散，存在一个随训练增大的临界 batch，这是预训练 batch ramp 的依据；Adam 下近似 $$\sqrt{B}$$。Momentum 是梯度的指数移动平均，有效学习率放大 $$1/(1 - \beta)$$（学习率扫描里 SGD 最优 1.0 对应 Momentum 0.1）。Adam 用 $$\hat m / \sqrt{\hat v}$$ 让每个参数的步长 $$\approx \eta$$、与梯度大小无关，一个学习率适用于尺度差几个量级的所有参数；偏差修正后第一步恰好是 $$\eta \cdot \text{sign}(g)$$——满步长——此时 $$v$$ 还没学到真实尺度，这是 warmup 必须的根本原因（$$\eta = 10^{-2}$$ 无 warmup 时 loss 冲到 4.59、高于随机的 2.30，有则 1.26）。$$L_2$$ 的 $$\lambda\theta$$ 混进 $$g$$ 后被 $$1/\sqrt{v}$$ 缩放，梯度小的参数被过度衰减，同一个 $$\lambda = 0.1$$ 把 $$\lVert W_1 \rVert$$ 从 22.6 打到 2.3、准确率掉到 86.2%；AdamW 把衰减放在矩之外，均匀作用——"weight decay 0.1"只在 AdamW 语义下有意义，且在 LLM 里它的作用是设定参数范数的平衡点、进而控制有效学习率，而不是防过拟合。裁剪到全局范数 1.0 只在异常时介入，SGD 下一个坏 batch 让 loss 从 0.19 跳到 1.18、400 步不恢复，裁剪后无感。

**必记**：

- $$\text{Cov}(g_B) \approx \Sigma / B$$，噪声尺度 $$\eta / \sqrt{B}$$；线性 scaling 实测 32 / 128 / 512 都约 96.1%，2048 第 33 步 NaN。
- 第一步更新量 / $$\eta$$：有偏差修正 1.00；无修正 $$(1 - \beta_1)/\sqrt{1 - \beta_2}$$，$$\beta_2 = 0.999$$ 时 3.16、0.95 时 0.45。
- 记忆窗 $$1/(1 - \beta)$$：$$\beta_1 = 0.9$$ 记 10 步，$$\beta_2 = 0.999$$ 记 1000 步、0.95 记 20 步——spike 时 $$v$$ 20 步内跟上。
- 状态：Momentum 4 字节、Adam 8 字节 / 参数；混合精度 16 字节里 12 字节是优化器的；Llama-3-8B 的 $$m$$、$$v$$ 64 GB，三项 96 GB，70B 847 GB；8-bit Adam 2 字节、Adafactor $$\approx 0$$、Lion 4 字节。
- 累计衰减 $$\exp(-\lambda \sum_t \eta_t)$$：938 步 $$\eta\lambda = 10^{-4}$$ 只衰减到 0.91；LLM 里 $$\lambda \sum \eta_t$$ 是几十，实际是梯度推、衰减拉的平衡。norm 增益与 bias 不加 wd。
- 调度：cosine 衰减到峰值的 10%、必须预知 $$T$$；WSD 恒定段可随时延长；衰减阶段才是 loss 大幅下降的阶段。峰值 $$\eta$$：预训练小模型 $$6 \times 10^{-4}$$ 到 $$10^{-3}$$，Llama-3-8B $$3 \times 10^{-4}$$、70B $$1.5 \times 10^{-4}$$，SFT $$10^{-5}$$ 级，RL $$10^{-6}$$ 级；一层输出变化 $$\approx \eta\sqrt{n_{in}}$$，$$\mu$$P 让隐层 $$\eta \propto 1/n_{in}$$。

**常见误解**："weight decay 是正则化，LLM 用它防过拟合"——LLM 预训练根本不在会过拟合的区间里（[《正则化与泛化》](/regularization-and-generalization.html)），wd 在这里是控制参数范数与有效学习率的旋钮。另一个："Adam 已经归一化了步长，裁剪没用"——异常梯度进入 $$m$$ 要 10 步、进入 $$v$$ 要 20 步才衰减掉，实测 Adam 不裁剪时损伤小但可见。

### 6. 第七篇：正则化与泛化——为什么参数比样本多却不过拟合

**核心问题**：一个参数量是样本量几百倍的网络为什么不过拟合？同一个网络在什么数据规模、多少个 epoch 之后会开始过拟合？怎么提前看到？

**结论**：先算**参数 / 数据比**。Llama-3-8B 预训练是 0.0005——每个参数只分到约两千个 token，模型背不下数据，训练 loss 与验证 loss 几乎重合，容量是瓶颈而不是过拟合；本文实验（407）、SFT（1600）、奖励模型（160）在另一个区间，参数是数据的几百到上千倍，能背下数据。过参数化区间里深网络仍能泛化，是因为经典理论错在把参数量当容量：能拟合训练集的解有无数个，优化器挑的是最小范数、平坦（SGD 噪声让它在尖锐极小值待不住）、"先学简单的"那一个——隐式正则化；网络能背下随机标签（Zhang 等 2017），所以容量不是它泛化好的原因。Double descent：4000 样本、20% 标签噪声下宽度从 2 扫到 2048，测试 loss 在插值阈值（宽度 8，5.48）尖峰后一路下降，参数是样本 407 倍的网络最好——不要停在阈值附近，加数据可能把一个模型推回尖峰。显式正则化各是一种先验：weight decay 是高斯先验（把 300 epoch 的测试 loss 从 0.55 压到 0.42，改变终点）；dropout 是集成 / 乘性噪声（拖慢过拟合、不改变终点，300 epoch 后反而最差 0.62）；早停利用"先学简单的"，最便宜；label smoothing 改善校准但压低置信度。预训练不用 dropout、只训一个 epoch，因为在数据主导区间里任何减少有效容量的正则化都在浪费算力；数据受限时重复到 4 个 epoch 以内几乎无损，之后收益迅速递减（Muennighoff 等 2023）。过拟合在 SFT 与奖励模型上回来：字符级小语言模型 2 万字符时第 16 个 epoch 起 held-out loss 回升、训练 loss 继续降、逐字记忆率升到 10%；20 万字符拐点推到第 8 个 epoch；200 万字符 10 个 epoch 未到拐点。

**必记**：

- $$N/D$$ 表：预训练 0.0005、Chinchilla 0.05、RM 160、实验 407、SFT 1600；比值大于 1 就要准备早停与验证集，大于 100 就要预期几个 epoch 内过拟合。
- Double descent：宽度 8 测试 loss 5.48 / 错误率 43.4%，宽度 2048 为 0.95 / 14.5%；从宽度 16 起训练错误率就是 0。
- 四种配置 300 epoch 的测试 loss：无正则化 0.548、wd 0.5 为 0.422、dropout 0.5 为 0.617、两者 0.421；准确率都在 89% 上下——差别全在 loss，是过度自信。
- Dropout：训练时置零、剩下乘 $$1/(1 - p)$$，推理什么都不做；$$n$$ 个神经元 $$2^n$$ 个子网络的集成。
- 小语言模型三行：20K / 5.8 参数每字符 / 第 16 epoch / 10%；200K / 0.58 / 第 8 epoch / $$\le 1\%$$；2M / 0.06 / 未到拐点 / 0%。SFT 控制在 2–3 个 epoch，RM 1 个 epoch 后验证准确率不再涨。
- 诊断五条：训练 / 验证 gap、held-out 拐点、测试 loss 涨而准确率不变（过度自信）、记忆探针（前缀续写与原文逐字比对）、训练前算 $$N/D$$。

**常见误解**："参数比样本多就会过拟合"——参数量不是容量的度量，实验里参数是样本 407 倍的网络泛化最好。另一个："预训练不用 dropout 是因为模型太大"——是因为数据远多于模型能背下的量、每个 token 只见一次，在欠拟合区间里正则化只会浪费算力；GPT-2 还用 dropout 0.1，GPT-3 之后几乎全部去掉。

### 7. 第八篇：CNN——从 LeNet 到 ResNet，再到 ViT

**核心问题**：一个 3×3 卷积核相当于多大的全连接矩阵？ResNet 的残差与 Transformer 的残差是同一个东西吗？ViT 为什么可以不用卷积？

**结论**：卷积是一个被强约束的线性层。把输入拉直，卷积就是矩阵乘 $$y = Mx$$：$$3 \times 3$$ 核作用在 $$6 \times 6$$ 图上是一个 $$16 \times 36$$ 矩阵，576 个元素里 144 个非零、且只有 9 个不同的值——**局部性**让矩阵稀疏，**参数共享**让各行是同一个核的平移。参数量 $$C_{out} C_{in} k_h k_w$$ 与图像大小无关，FLOPs 是参数量乘输出位置数；ResNet-50 25.6M 参数、8.2 GFLOPs（文献里的 4.1 数的是 MACs），每个参数平均用 320 次，一个 $$56 \times 56 \times 64$$ 的卷积层等价全连接矩阵有 $$4 \times 10^{10}$$ 个元素——两条约束把参数压了六个量级，这是 2012–2016 年 CNN 能训、MLP 不能的算术原因。深度是为了感受野：stride 1 的 $$3 \times 3$$ 每层扩大 2，RF $$= 1 + 2L$$，看到整张 224 图要 112 层；stride 与池化把增量乘上去，"空间减半、通道翻倍"是默认节奏。深了就遇到[《训练为什么不稳定》](/initialization-normalization-and-residual.html)的全部问题：VGG 止于 19 层，BN 修前向、残差修反向，ResNet 到 152 层。实测复现退化问题：plain 网络 20 → 56 层训练 loss 从 0.13 恶化到 0.72（优化失败，不是过拟合），残差网络 0.09 与 0.13；有 BN 的深 plain 网络梯度**向输入方向爆炸**——第 1 块是第 56 块的 2849 倍——BN 修了前向、把反向的问题换了个方向，残差把比值压到 3。ResNet 留下四样：残差、归一化到处用、pre-activation（Pre-Norm 的前身）、堆同样的块。数据够多时卷积的先验成为负担：ViT 在 ImageNet-1k 上不如 ResNet、在 JFT-300M 上反超；它把图切成 $$(H/p)(W/p)$$ 个 patch 线性投影成 token 送进标准 encoder，二维结构只靠位置编码——而 patch embedding 本身就是 kernel = stride = $$p$$ 的卷积（实测差 $$1.2 \times 10^{-6}$$）。

**必记**：

- $$16 \times 36$$、144 非零、9 自由参数；ResNet-50 第二阶段 $$3 \times 3$$、$$64 \to 64$$ 卷积 36,864 参数，等价矩阵 $$200704^2 \approx 4 \times 10^{10}$$，160 GB。
- FLOPs $$= 2 H_{out} W_{out} C_{out} C_{in} k_h k_w$$；ResNet-50：conv 23.45M、fc 2.05M、bn 0.05M，8.18 GFLOPs = 4.09 GMACs。
- RF $$= 1 + 2L$$：5 层 11、10 层 21、20 层 41；ResNet-50 总下采样 32 倍到 $$7 \times 7$$。
- 里程碑：LeNet-5 60K、AlexNet 60M（58M 在最后三个全连接层）、VGG-16 138M、GoogLeNet 6.8M、ResNet-50 25.6M / 152 层 60M；bottleneck 三层 69K 对两个 $$3 \times 3$$ 的 1.18M，少 17 倍；$$1 \times 1$$ 卷积 = 逐位置线性层 = Transformer FFN 同类算子。
- plain / residual 56 层：梯度比 2849 对 2.9，3 epoch 训练 loss 0.724 对 0.129，测试 70.9% 对 96.1%。
- token 数 $$= (H/p)(W/p)$$：ViT-B/16 224 → 196，/14 → 256，CLIP-336/14 → 576，1024²/14 → 5476；patch embedding $$3 \times 16 \times 16 \times 768 + 768 = 590{,}592$$。

**常见误解**："深网络训练 loss 变差是过拟合"——plain-56 比 plain-20 训练误差更高，是优化失败（退化问题），过拟合是训练好、测试差。另一个："深网络的梯度问题都是消失"——有 BN 的深 plain 网络梯度向输入方向爆炸，越靠输入越大，与无归一化时的消失方向相反。

### 8. 第九篇：Embedding 与表示学习——从查表到句向量

**核心问题**：整数 token id 如何成为模型可用的向量？Word2Vec 如何从上下文中学出邻域，静态表示又缺少什么？

**结论**：one-hot 向量乘 embedding 矩阵等价于按 id 查一行，反向只更新被查到的行。Word2Vec 的 skip-gram 与 CBOW 用上下文预测目标，negative sampling 避免每一步计算整个词表的 softmax。预测目标塑造静态向量的几何结构，但同一个词在所有句子里共享同一行；现代 Transformer 的表示会随上下文更新。

**必记**：

- GPT-2 small 的输入 embedding 表为 $$50{,}257\times768=38{,}597{,}376$$ 个参数，约占模型参数的 31.0%；输入与输出词表矩阵是否共享取决于具体模型。
- 完整 text8 共 17,005,207 词；`min_count=5` 后词表 71,290，频率抽样后保留 5,597,324 词；100 维 skip-gram、动态窗口 1–5、5 个负样本，3 epochs 共 6,153 步，CPU 310.0 秒。
- computer 的五个近邻包括 computers、machines、computing、hardware、software；`king - man + woman` 排除输入词后得到 montferrat、widowed、matilda、daughter、eschiva，没有得到 `queen`。这是这一语料与训练设置下的结果，不代表普遍语义规律；二维 PCA 不保留全部高维距离关系。

**常见误解**："Embedding 就是 one-hot 的压缩编码"——它是由训练目标更新的参数表，几何关系取决于上下文目标。"词向量里的 king − man + woman 必然等于 queen"——类比是训练语料、词频、训练目标与超参数共同造成的经验规律，不是代数恒等式。

### 9. 第十篇：RNN——从 LSTM 到 attention 的诞生

**核心问题**：RNN 为什么记不住 20 步之外的东西？LSTM 的遗忘门与残差连接是什么关系？attention 最初是为了解决什么问题被发明的，它又为什么最终取代了发明它的 RNN？

**结论**：RNN 用一个固定维度的状态与一组共享参数处理变长序列，沿时间展开是深度为 $$T$$、**每层权重相同**的网络——[《训练为什么不稳定》](/initialization-normalization-and-residual.html)的 Jacobian 连乘以最纯粹的形式出现，没有"不同层的偏差互相抵消"的运气。BPTT 的梯度是 $$T - t$$ 个 $$\text{diag}(1 - h_k^2) W$$ 的乘积：标准初始化下 20 步外衰减到千分之四、60 步外 $$10^{-10}$$，即使 $$W$$ 最大奇异值接近 3，tanh 的导数也把它拉回来。"记不住"的含义不是状态装不下，是训练信号传不到——记忆任务里 vanilla RNN 在 10 步就失败。梯度裁剪最初就是 Pascanu 等 2013 为 RNN 的爆炸发明的。LSTM 的细胞状态更新 $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$$ 是加法式的，Jacobian $$\partial c_t / \partial c_{t-1} = \text{diag}(f_t) + \dots$$，只要 $$f_t \approx 1$$ 就是一条接近恒等的通路——与 ResNet 的 $$I + J$$ 同构，1997 年就有（"constant error carousel"）。恒等通路要在初始时刻打开：$$b_f = 0$$ 时 $$f_t \approx 0.5$$，20 步后 $$10^{-6}$$，LSTM 默认初始化也止于 10 步；$$b_f = 1$$ 时 $$\sigma(1) = 0.73$$，20 步与 40 步的任务在 500 步内学会——与 ResNet 靠结构、GPT-2 靠小初始化是同一个教训。seq2seq 把整句压进一个固定向量，倒序任务 16 个 token 整句准确率 0%；Bahdanau 让 decoder 每步对 encoder 全部隐状态算权重、加权求和，同一任务到 76%，对齐矩阵自己学出反对角线。换一套记号，$$s_{k-1}$$ 是 query、$$h_j^{enc}$$ 既是 key 也是 value，就是 $$\text{softmax}(QK^T/\sqrt{d_k})V$$；Transformer 换了打分函数与用法（self-attention），然后发现循环可以整个去掉。RNN 的两个致命缺点：串行（每步一个小矩阵乘向量填不满硬件，同一颗 CPU 上 attention 达到的算力是它的 4.5 倍）与 $$O(n)$$ 的路径长度；Transformer 用 $$O(n^2)$$ 的算量与 KV cache 换掉了两者。

**必记**：

- $$h_t = \tanh(W h_{t-1} + U x_t + b)$$；$$J_k = \text{diag}(1 - h_k^2) W$$；$$c = 1.0$$ 时距离 20 为 $$4.0 \times 10^{-3}$$、59 为 $$1.0 \times 10^{-10}$$；$$c = 0.5$$ 时距离 59 为 $$3.2 \times 10^{-28}$$。
- 记忆任务：RNN $$T = 5$$ 100%、$$T = 10$$ 17.7%（6000 步后仍 10%）；LSTM 默认初始化 $$T = 10$$ 100%、$$T = 20$$ 随机；$$b_f = 1$$ 后 20 与 40 步在第 500 步就 100%，80 步 6000 步内未学会。
- LSTM 四组权重各 $$d \times 2d$$，参数是 vanilla RNN 的 4 倍，GRU 3 倍；$$0.5^{20} \approx 10^{-6}$$，$$\sigma(1) = 0.73$$ 时 20 步后剩 0.2%。
- 倒序任务：固定向量 $$T = 8 / 16 / 32$$ 整句 40.4% / 0% / 0%；attention 91.3% / 76.4% / 47.0%。
- 耗时：$$T = 4096$$、$$d = 256$$ 时 RNN 1.07 GFLOPs 用 14.6 ms（73 GFLOPS），attention 17.2 GFLOPs 用 52.4 ms（330 GFLOPS）；attention $$O(T^2 d)$$、RNN $$O(T d^2)$$，$$T > d$$ 后 attention 更贵。
- SSM / 线性 attention / RWKV 在找回 RNN 的 $$O(1)$$ / token 推理成本与固定状态，权衡的是"固定状态装不下长历史"。

**常见误解**："RNN 记不住远处是因为隐状态维度不够"——是训练信号传不到：64 维向量理论上装得下 16 个 20 类 token 的 69 bit，但梯度在 20 步外已是千分之四，网络学不出这种编码。另一个："attention 是 Transformer 的发明"——它 2014 年为 RNN 翻译模型的瓶颈而生，Transformer 只换了打分函数与用法。

## 三、贯穿全系列的几条线

### 1. 连乘与恒等通路

这是系列的主线。[《反向传播》](/backpropagation-by-hand.html)写出反向传播的形式——$$\nabla_{x_i} L = J_i^T \nabla_{x_{i+1}} L$$ 逐层套用，梯度就是一串 Jacobian 转置的乘积。[《激活函数》](/activation-functions-from-sigmoid-to-swiglu.html)把激活导数放进这个乘积：sigmoid 的导数上限 0.25，连续十层的上界已约 $$10^{-6}$$。[《训练为什么不稳定》](/initialization-normalization-and-residual.html)再问乘积范数会怎样：各因子谱范数相乘，0.9 的 128 次方是 $$1.4 \times 10^{-6}$$，1.1 的 128 次方是 $$2 \times 10^5$$；初始化只能把 $$t = 0$$ 时每个因子的期望调到 1，归一化管前向不管反向，残差把因子从 $$J$$ 换成 $$I + J$$，展开后多出一条不经过任何 Jacobian 的恒等通路——这是唯一在训练全程持续起作用的修法。

[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)在卷积这条线上看它的历史形态：退化问题（56 层 plain 比 20 层训练误差更高）是这串连乘在 2015 年的样子，残差把"学恒等"变成"学零"；有 BN 的深 plain 网络梯度向输入方向**爆炸**（2849 倍）而不是消失——归一化改变了连乘的方向，没有消灭它。[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)在循环这条线上看它最纯粹的形态：BPTT 是同一个 $$W$$ 乘 $$T - t$$ 次，20 步外千分之四；LSTM 的 $$c_t = f_t \odot c_{t-1} + \dots$$ 是时间上的 $$I + J$$，比 ResNet 早 18 年。[《Embedding 与表示学习》](/embedding-and-representation-learning.html)从表示的角度补上另一块：Embedding 把离散 id 映射到可学习几何，静态向量则不随上下文变化。

三篇各给出同一条附加条件：**恒等通路要在初始时刻就是打开的**。ResNet 靠 $$x + f(x)$$ 的结构保证；GPT-2 靠残差分支乘 $$1/\sqrt{2L}$$ 让每块初始时接近恒等；LSTM 靠 $$b_f = 1$$ 让 $$f_t$$ 从 0.5 抬到 0.73——忘了这一条，20 步的任务从"500 步学会"变回"学不会"。

### 2. 尺度：方差、步长与有效学习率

[《训练为什么不稳定》](/initialization-normalization-and-residual.html)建立"尺度"这个变量：初始化决定前向方差（$$n_{in}\sigma_w^2$$），归一化把它固定住并带来尺度不变性——归一化层之前那个权重乘 2，输出不变，于是该权重的梯度与它的范数成反比，等价于一个随范数自动调节的有效学习率。同一章还留下一个悬念：LLM 的初始化标准差 0.02 不随宽度变，对 $$d = 4096$$ 恰好接近 Kaiming、对 768 偏小、8192 偏大，能用是因为归一化兜底，代价是最优学习率随宽度漂移。

[《优化器》](/optimizers-from-sgd-to-adamw.html)接住这个悬念。Adam 让每个参数每步移动 $$\approx \eta$$，一层输出的变化量 $$\approx \eta\sqrt{n_{in}}$$，宽度翻 4 倍输出变化翻 2 倍——所以模型越宽学习率越小（Llama-3-8B $$3 \times 10^{-4}$$、70B $$1.5 \times 10^{-4}$$），$$\mu$$P 把它做成隐层 $$\eta \propto 1/n_{in}$$ 的规则；"0.02 不随宽度变"与"学习率要随宽度变"是同一个问题的两面。同一篇把 weight decay 也接到尺度上：AdamW 的累计衰减 $$\exp(-\lambda\sum\eta_t)$$ 在 LLM 里是 $$e^{-\text{几十}}$$，实际发生的是 Adam 随机游走把范数往外推（$$\sqrt{t}$$ 增长）、衰减往里拉的平衡，对有归一化跟随的权重，这个平衡范数就是有效学习率——所以 norm 的增益与 bias 不加 wd。

[《正则化与泛化》](/regularization-and-generalization.html)从另一头看同一个量：weight decay 作为高斯先验（$$\lambda = 1/\sigma^2$$）是经典的正则化含义，在 1000 样本的小实验里它确实把测试 loss 的上升从 0.55 压到 0.42；但在预训练的数据主导区间里过拟合不是风险，它保留下来的原因回到[《优化器》](/optimizers-from-sgd-to-adamw.html)——控制范数与有效学习率。一个超参数、两种语义，哪一种成立取决于你在哪个区间。

### 3. 噪声、参数 / 数据比与区间

[《优化器》](/optimizers-from-sgd-to-adamw.html)给出 SGD 噪声的尺度 $$\eta/\sqrt{B}$$：它限制学习率的上限（线性 scaling 到 512 成立、2048 发散）、决定临界 batch、也是学习率衰减阶段 loss 大幅下降的原因——学习率一降噪声就小。[《正则化与泛化》](/regularization-and-generalization.html)把同一个噪声变成正则化：噪声让参数在尖锐极小值待不住、在平坦极小值停下，这解释了大 batch 训出来的模型泛化略差、也解释了衰减为什么要留到最后（早期大噪声在挑盆地）。

[《正则化与泛化》](/regularization-and-generalization.html)再引入一个训练前就能算的数：参数 / 数据比。它把十篇里所有"要不要正则化"的问题分成两个区间——预训练 0.0005、每个 token 只见一次，欠拟合，dropout 只是浪费算力，多 epoch 到 4 以内几乎无损；SFT 1600、RM 160，能背下数据，2–3 个 epoch 后验证 loss 回升、记忆探针能测出逐字复现。[《反向传播》](/backpropagation-by-hand.html)的 $$6ND$$ 与[《优化器》](/optimizers-from-sgd-to-adamw.html)的状态账在这里有了另一个用途：$$N$$ 与 $$D$$ 是同一对变量，训练 FLOPs、优化器显存、过拟合风险都由它们决定。

[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)把"先验 vs 数据量"再推一层。[《正则化与泛化》](/regularization-and-generalization.html)说显式正则化是把模型拉向某种简单解的先验，卷积的局部性与参数共享则是**只允许**满足先验的解——最强的正则化，把等价全连接矩阵的参数压六个量级。先验的价值与数据量反相关：ViT 在 130 万张图上不如 ResNet、在 3 亿张上反超，是同一条规律的干净实验。[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)里循环的时间参数共享与卷积的空间参数共享同类，而 attention 用"由内容决定的可学习路由"取代了固定结构——先验越少，需要的数据越多，这条线一直延伸到 Transformer。

### 4. 诊断：看哪条曲线、动哪个开关

系列的第二个目标是诊断能力，每篇留下几条曲线与几个开关，合起来是一张排查表。[《反向传播》](/backpropagation-by-hand.html)是训练前的检查：梯度检查相对误差 $$< 10^{-6}$$、初始 loss 接近 $$\ln C$$、能否过拟合一个 16 样本的小 batch。[《激活函数》](/activation-functions-from-sigmoid-to-swiglu.html)记录各层梯度：sigmoid 首层约 $$10^{-10}$$、末层约 1，训练停在机会水平；也统计 ReLU 恒为零的死亡单元。[《训练为什么不稳定》](/initialization-normalization-and-residual.html)再看结构层面的曲线：各层激活 RMS 随深度指数衰减或增长、各层梯度范数的层间差异，以及 $$\lVert \Delta W \rVert / \lVert W \rVert$$ 是否约 $$10^{-3}$$。

[《优化器》](/optimizers-from-sgd-to-adamw.html)是优化层面：梯度范数曲线是第二重要的曲线，持续上升是 spike 前兆、周期性尖峰是数据里的周期异常、裁剪一直在介入说明 $$c$$ 太小或 $$\eta$$ 太大；loss 在前 100 步冲高到高于随机是 warmup 缺失；loss 在衰减开始处下折是正常的。[《正则化与泛化》](/regularization-and-generalization.html)是泛化层面：训练 / 验证 gap、held-out 拐点、测试 loss 涨而准确率不变（过度自信）、记忆探针、训练前的 $$N/D$$。[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)补了一条反直觉的：训练 loss 随深度变差是优化失败不是过拟合；[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)补了一条：记忆任务失败不是状态装不下，是梯度传不到。

总纲末尾那张表——loss 不降看[《反向传播》](/backpropagation-by-hand.html)、[《训练为什么不稳定》](/initialization-normalization-and-residual.html)与[《优化器》](/optimizers-from-sgd-to-adamw.html)，NaN 看[《训练为什么不稳定》](/initialization-normalization-and-residual.html)，Pre-Norm 与 0.02 看[《训练为什么不稳定》](/initialization-normalization-and-residual.html)，SFT 背答案看[《正则化与泛化》](/regularization-and-generalization.html)——就是这条线的索引。

### 5. Transformer 部件的来历

十篇每一篇都在最后指出它在 LLM 里的形态，合起来 Transformer 的每个部件都有了出处。[《反向传播》](/backpropagation-by-hand.html)：训练 FLOPs $$6ND$$ 与激活重算 $$8ND$$，FlashAttention 是激活重算的算子级版本。[《激活函数》](/activation-functions-from-sigmoid-to-swiglu.html)：sigmoid、ReLU、GELU、SiLU 与 SwiGLU 的梯度和门控，解释 GPT-2 的 `gelu_new` 与现代 FFN 的激活选择。[《训练为什么不稳定》](/initialization-normalization-and-residual.html)：Pre-Norm、RMSNorm、残差、final norm、0.02、残差分支 $$1/\sqrt{2L}$$、QK-norm、z-loss、$$\mu$$P。[《优化器》](/optimizers-from-sgd-to-adamw.html)：AdamW $$\beta = (0.9, 0.95)$$、wd 0.1、裁剪 1.0、warmup、cosine 到 10% 或 WSD、峰值学习率随宽度减小、每参数 8 字节状态是 ZeRO / FSDP 切分的对象。[《正则化与泛化》](/regularization-and-generalization.html)：预训练不用 dropout、只训一个 epoch、重复到 4 个 epoch 以内、SFT 2–3 个 epoch。[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)：残差、归一化到处用、pre-activation → Pre-Norm、堆同样的块、$$1 \times 1$$ 卷积 → 逐位置 FFN、patch embedding、一张图 196 / 576 / 5476 个 token。[《Embedding 与表示学习》](/embedding-and-representation-learning.html)：GPT-2 small 的 token embedding 表有 38.6M 参数、约占 31.0%；静态词向量的查表方式与上下文表示的差别。[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)：attention 本身、query / key / value 的对应、self-attention 去掉循环、$$O(n^2)$$ 与 KV cache、梯度裁剪的起源。

读到这里，[《现代 LLM 结构》](/llm-architecture-evolution-roadmap-from-gpt2.html)系列不再问"为什么这样设计"，而是问"这样设计每一步花多少钱"。

| 概念 | 出现的篇 | 关系 |
|---|---|---|
| 激活导数与梯度 | 三、四、五、十 | 一给出链式法则<br/>二比较 sigmoid 的 0.25 上限、ReLU 与门控<br/>三用 Kaiming 修前向尺度<br/>八展示 tanh 在时间上的连乘 |
| Jacobian 连乘 | 三、四、五、八、十 | 一写出形式<br/>二观察激活导数<br/>三分析范数并给出修法<br/>六是退化问题与 BN 下的反向爆炸<br/>八是同一个 $$W$$ 连乘的 BPTT |
| 残差 / 恒等通路 $$I + J$$ | 五、八、十 | 三推导<br/>六是 ResNet 与 pre-activation<br/>八是 LSTM 遗忘门<br/>三篇共同的条件：初始时刻要打开 |
| 归一化 | 五、八 | 三给公式、尺度不变性、BN 为什么不适合序列<br/>六是 BN 修前向、把反向问题换了方向 |
| 尺度与有效学习率 | 五、六、七 | 三：0.02 与尺度不变性<br/>四：步长 $$\approx \eta$$、$$\mu$$P、wd 平衡点<br/>五：wd 作为先验的另一种语义 |
| 噪声 $$\eta/\sqrt{B}$$ | 六、七 | 四：限制学习率、临界 batch、衰减阶段下折<br/>五：平坦极小值、大 batch 泛化略差 |
| 参数 / 数据比、epoch | 三、六、七 | 一：$$6ND$$<br/>四：状态 8 字节 × $$N$$<br/>五：区间、一个 epoch、4 epoch、SFT 2–3 epoch |
| 先验与数据量 | 七、八、十 | 五：正则化 = 先验<br/>六：卷积约束 = 最强先验，ViT 反超<br/>八：attention = 可学习路由 |
| Embedding 表示 | 一、九 | 一引入 token embedding 查表<br/>七比较静态向量、上下文表示与 GPT-2 参数占比 31.0% |
| 梯度裁剪 | 五、六、十 | 三列为补丁<br/>四给公式与实测<br/>八说它为 RNN 爆炸而生 |
| 激活与显存 | 三、四、六 | 一：激活与参数无关、重算 33%<br/>二：逐元素激活读写带宽受限<br/>四：16 字节 / 参数里 12 是优化器的 |

Table: 贯穿十篇的推导、数字与 LLM 线索

下图是概念之间真实的依赖关系（不是阅读顺序）：连乘导致消失 / 爆炸，三种修法各接一环，残差又带出新的约束。

```mermaid
%% 图：Transformer 部件的来历：连乘导致消失 / 爆炸，三种修法各接一环，残差又带出新的约束
flowchart TB
    CHAIN["梯度 = Jacobian 连乘（第三、四、五篇）"] --> VAN["因子偏离 1 → 指数消失 / 爆炸（第三、四、五、八、十篇）"]
    VAN --> INIT["初始化：t = 0 时因子期望为 1"]
    VAN --> NORM["归一化：前向方差拉回 1"]
    VAN --> RES["残差：I + J 的恒等通路"]
    RES --> GROW["残差流方差增长 → 需归一化 + $$1/\sqrt{2L}$$"]
    RES --> LSTM["LSTM 遗忘门 = 时间上的残差，$$b_f = 1$$（《RNN》）"]
    RES --> PRE["Pre-Norm / ResNet-v2 pre-activation（第五、八篇）"]
    NORM --> SCALE["尺度不变性 → 有效学习率由范数决定"]
    SCALE --> WD["AdamW weight decay = 范数平衡点（第六、七篇）"]
    ADAM["Adam 步长 ≈ $$\eta$$、与梯度无关（《优化器》）"] --> WARM["warmup、$$\beta_2 = 0.95$$、$$\eta$$ 随宽度 $$\propto 1/n_{in}$$"]
```

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| 反向传播要算出每层的 Jacobian | 一个 20 万参数网络的一层 Jacobian 就有 13 GB | 只算 VJP $$J^T v$$，对 Linear 就是两个 GEMM | [《反向传播》](/backpropagation-by-hand.html) |
| 激活显存与参数量成正比 | 每层保存的是该层输入 $$[m, \text{宽度}]$$ | 与 batch × 序列长 × 层数 × 宽度成正比，与参数量无关<br/>重算用 33% 算力换掉 | [《反向传播》](/backpropagation-by-hand.html) |
| 初始化对了深网络就能训 | 初始化只管 $$t = 0$$<br/>训练后因子偏离、随机乘积分布变宽 | Kaiming 的 64 层 plain 网络梯度范数在层间 1.7 到 13，lr 0.05 第 4 步 NaN | [《训练为什么不稳定》](/initialization-normalization-and-residual.html) |
| 加了 LayerNorm 就不需要残差 | 归一化切断前向连乘，反向仍是 64 个 Jacobian 的乘积 | 无残差加 LN 300 步 37%<br/>残差把梯度范数拉到各层均匀 | [《训练为什么不稳定》](/initialization-normalization-and-residual.html) |
| Post-Norm 效果好，LLM 应该用它 | 顶层梯度是底层 4 倍，需要 warmup、深了难训 | LLM 用 Pre-Norm 加 final norm<br/>lr 0.05 时 91.6% 对 8.8% | [《训练为什么不稳定》](/initialization-normalization-and-residual.html) |
| Adam + $$L_2$$ 就是 AdamW | $$\lambda\theta$$ 混进 $$g$$ 被 $$1/\sqrt{v}$$ 缩放，梯度小的参数被过度衰减 | 同一 $$\lambda = 0.1$$：$$\lVert W_1 \rVert$$ 2.33 对 23.59，准确率 86.2% 对 95.6% | [《优化器》](/optimizers-from-sgd-to-adamw.html) |
| warmup 是经验做法，小心点就能省 | 偏差修正后第一步是 $$\eta \cdot \text{sign}(g)$$ 满步长，$$v$$ 还没学到尺度 | $$\eta = 10^{-2}$$ 无 warmup loss 冲到 4.59（高于随机），有则 1.26 | [《优化器》](/optimizers-from-sgd-to-adamw.html) |
| batch 翻倍学习率翻倍永远成立 | 只在"$$k$$ 步内梯度基本不变"时成立，超过临界 batch 发散 | 实测 512 成立、2048 NaN<br/>Adam 下近似 $$\sqrt{B}$$ | [《优化器》](/optimizers-from-sgd-to-adamw.html) |
| 参数比样本多就会过拟合 | 参数量不是容量的度量，优化器挑平坦、低范数的解 | 参数是样本 407 倍的网络测试 loss 最好<br/>不要停在插值阈值 | [《正则化与泛化》](/regularization-and-generalization.html) |
| 加 dropout 总没坏处 | 减少有效容量、拖慢收敛，不改变过拟合的终点 | 300 epoch 后 dropout 0.5 反而最差（0.62）<br/>预训练不用 | [《正则化与泛化》](/regularization-and-generalization.html) |
| 验证准确率没掉就没过拟合 | 过拟合最常见的形态是测试 loss 涨而准确率不变 | 那是过度自信，校准变差<br/>看 loss 拐点与记忆探针 | [《正则化与泛化》](/regularization-and-generalization.html) |
| ResNet-50 是 4.1 GFLOPs | 4.1 数的是乘加次数（MACs） | 按一次乘加 = 2 FLOPs 是 8.2 GFLOPs<br/>25.6M 参数每个用 160 次（320 FLOPs / 参数） | [《CNN》](/cnn-from-lenet-to-resnet-and-vit.html) |
| ViT 完全不用卷积 | patch embedding 就是 kernel = stride = $$p$$ 的卷积 | 实测两种写法差 $$10^{-6}$$、参数同为 590,592<br/>卷积退到第一层 | [《CNN》](/cnn-from-lenet-to-resnet-and-vit.html) |
| RNN 记不住远处是隐状态太小 | 是训练信号传不到：20 步外梯度千分之四 | 64 维装得下 69 bit，但网络学不出编码<br/>LSTM 靠恒等通路把 10 步推到几十步 | [《RNN》](/rnn-lstm-and-the-birth-of-attention.html) |
| 激活函数只是为了增加网络深度 | 没有非线性时，任意多层 Linear 都可合成一层<br/>导数也会改变梯度连乘 | sigmoid 的导数上限是 0.25<br/>门控激活则改变 FFN 的计算结构 | [《激活函数》](/activation-functions-from-sigmoid-to-swiglu.html) |
| Embedding 只是 token id 的固定查表 | 表的行是可训练参数，梯度更新被访问的行<br/>静态词向量不随上下文变化 | 区分词表查表、Word2Vec 的训练目标与 Transformer 的上下文表示 | [《Embedding 与表示学习》](/embedding-and-representation-learning.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（12 题）

1. 一个 Linear 层输入 $$X \in \mathbb{R}^{64 \times 512}$$、权重 $$W \in \mathbb{R}^{512 \times 2048}$$。前向多少 FLOPs？反向多少？一步训练合计是前向的几倍？

   <details markdown="1"><summary>答案</summary>

   前向 $$2mkn = 2 \times 64 \times 512 \times 2048 = 134.2$$ MFLOPs；反向两个 GEMM（$$X^T G$$ 与 $$G W^T$$）各 134.2 M，合计 268.4 M；一步训练 402.7 M，是前向的 3 倍——这就是 $$6N = 2N + 4N$$。

   </details>

2. 一个 70B 模型训 15T token，训练 FLOPs 多少？开了 gradient checkpointing 呢？

   <details markdown="1"><summary>答案</summary>

   $$6ND = 6 \times 7 \times 10^{10} \times 1.5 \times 10^{13} = 6.3 \times 10^{24}$$（前向 $$2.1 \times 10^{24}$$、反向 $$4.2 \times 10^{24}$$）；重算多一次前向，$$8ND = 8.4 \times 10^{24}$$，多 33%。与 Llama-3-8B 的 $$7.2 \times 10^{23}$$ 比约 9 倍。

   </details>

3. 一个宽度 $$n_{in} = 1024$$ 的 ReLU 网络，Kaiming 初始化的标准差是多少？若错用 $$1/n_{in}$$，32 层后信号的标准差衰减到多少？LLM 的 0.02 对这个宽度偏大还是偏小？

   <details markdown="1"><summary>答案</summary>

   $$\sqrt{2/1024} = 0.044$$；错用 $$1/n_{in}$$ 每层标准差乘 0.707，32 层后 $$2^{-16} \approx 1.5 \times 10^{-5}$$（64 层是 $$2^{-32}$$）；0.02 比 0.044 偏小——与[《训练为什么不稳定》](/initialization-normalization-and-residual.html)表里 768 → 0.051 同一方向，靠归一化兜底。

   </details>

4. Llama-3-8B 有 32 层。按 GPT-2 的做法，残差分支最后那个投影矩阵的初始化要再乘多少？这个因子想让哪个量与深度无关？

   <details markdown="1"><summary>答案</summary>

   残差块数 $$2L = 64$$，因子 $$1/\sqrt{64} = 0.125$$（GPT-2 small 0.20、Llama-3-70B 0.079）。它让残差流在最后一层的方差 $$2L\sigma_f^2 / (2L) = \sigma_f^2$$ 与深度无关；但缩放只修初始时刻，仍要配归一化。

   </details>

5. Adam 不做偏差修正，$$\beta_1 = 0.9$$、$$\beta_2 = 0.99$$，第一步的更新量是 $$\eta$$ 的多少倍？与 $$\beta_2 = 0.999$$、$$0.95$$ 比呢？

   <details markdown="1"><summary>答案</summary>

   $$(1 - \beta_1)/\sqrt{1 - \beta_2} = 0.1 / 0.1 = 1.00$$——恰好与有偏差修正时相同；$$\beta_2 = 0.999$$ 是 3.16（超过满步长），0.95 是 0.45。无论哪个值，第一步的更新都与梯度大小无关，只由 $$\eta$$ 决定——warmup 的理由。

   </details>

6. AdamW，$$\lambda = 0.1$$、学习率固定 $$10^{-3}$$，5000 步后仅由 weight decay 造成的累计衰减因子是多少？换成 Adam + $$L_2$$、同一 $$\lambda$$，对一个梯度 $$\sqrt{v} \approx 10^{-3}$$、量级 0.09 的参数会怎样？

   <details markdown="1"><summary>答案</summary>

   $$\exp(-\lambda\sum\eta_t) = \exp(-0.1 \times 10^{-3} \times 5000) = e^{-0.5} \approx 0.61$$（[《优化器》](/optimizers-from-sgd-to-adamw.html) 938 步是 0.91）。Adam + $$L_2$$：$$\lambda\theta \approx 9 \times 10^{-3}$$ 比梯度大一个量级，归一化后更新 $$\approx \eta \cdot \text{sign}(\theta)$$，每步向零走 $$10^{-3}$$，约 90 步就把 0.09 量级的元素打到零。

   </details>

7. [《优化器》](/optimizers-from-sgd-to-adamw.html)的线性 scaling 实验以 $$B = 32$$、$$\eta = 0.05$$ 为基准。$$B = 256$$ 时 SGD 学习率取多少、预计成立吗？$$B = 4096$$ 呢？换 Adam，$$B = 256$$ 的学习率该乘多少？

   <details markdown="1"><summary>答案</summary>

   SGD：$$\eta = 0.05 \times 256/32 = 0.4$$，在 512（$$\eta = 0.8$$）成立的范围内，预计成立；$$B = 4096$$ 要 $$\eta = 6.4$$，2048（$$\eta = 3.2$$）已在第 33 步 NaN，必定发散。Adam 近似 $$\sqrt{B}$$：乘 $$\sqrt{8} \approx 2.8$$ 而不是 8。

   </details>

8. 用 20 万条偏好对（约 1 亿 token）训一个 8B 奖励模型，参数 / 数据比多少？在哪个区间？训 5 个 epoch 会怎样？

   <details markdown="1"><summary>答案</summary>

   $$8 \times 10^9 / 10^8 = 80$$——[《正则化与泛化》](/regularization-and-generalization.html) 10 万对是 160，翻倍数据减半；仍在过参数化区间（大于 1 要准备早停，接近 100 要预期几个 epoch 内过拟合）。经验是 1 个 epoch 后验证准确率不再涨、2 个后开始降，5 个 epoch 会记住长度、格式等表面特征，被 RL 放大成 reward hacking。

   </details>

9. 一个原生分辨率 ViT，patch 14，处理一张 $$448 \times 448$$ 的图是多少 token？若 $$d = 1024$$，patch embedding 有多少参数？

   <details markdown="1"><summary>答案</summary>

   $$(448/14)^2 = 32^2 = 1024$$ 个 token（是 224/14 的 256 的 4 倍，比 CLIP-336 的 576 多近一倍）；patch embedding 是 kernel = stride = 14 的卷积：$$3 \times 14 \times 14 \times 1024 + 1024 = 603{,}136$$。

   </details>

10. LSTM 遗忘门偏置初始化为 2，$$f_t$$ 初始约多少？细胞状态穿过 20 步后保留多少？与 $$b_f = 0$$、$$b_f = 1$$ 比。

    <details markdown="1"><summary>答案</summary>

    $$\sigma(2) \approx 0.88$$，$$0.88^{20} \approx 8\%$$；$$b_f = 0$$ 时 $$0.5^{20} \approx 10^{-6}$$（通路关着），$$b_f = 1$$ 时 $$0.73^{20} \approx 0.2\%$$——[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)里这已经足以让训练启动，20 与 40 步的任务 500 步学会。偏置越大通路越开，代价是遗忘更慢。

    </details>

11. 一个 200K 词表的语言模型，第一步 loss 大约是多少？如果第一屏显示 4.0 说明什么？分类任务换用 sigmoid + MSE，$$y=1$$、$$z=-6$$ 时对 logit 的梯度比 CE 小多少倍？

    <details markdown="1"><summary>答案</summary>

    $$\ln 200000 \approx 12.21$$；4.0 远低于它，说明标签泄漏、加载了已有权重或 loss 算错。MSE 的梯度多乘一个 $$\sigma'(z)\approx0.0025$$，是 CE 的 $$1/405$$——饱和区基本不学。

    </details>

12. focal $$\gamma=2$$ 时，$$p_t=0.9$$ 的样本相对 $$p_t=0.5$$ 的样本，loss 权重被压到多少？这对类不均衡意味着什么？

    <details markdown="1"><summary>答案</summary>

    $$(0.1/0.5)^2 = 0.04$$——简单样本几乎不再贡献梯度；本篇实验里类 9 占 0.2% 时 CE 召回 7.4%、focal 21.6%。

    </details>

### B. 跨篇综合（5 题）

1. [《训练为什么不稳定》](/initialization-normalization-and-residual.html)的 64 层 Pre-Norm 网络在 SGD 下 lr 0.05 与 0.005 都正常；[《优化器》](/optimizers-from-sgd-to-adamw.html)把它换成 Adam、峰值 $$10^{-2}$$、无 warmup，前 100 步 loss 冲到 4.59。结构没变，为什么会这样？用哪一个训练前的检查能一眼看出"被打到比随机还差"？

   <details markdown="1"><summary>答案</summary>

   [《训练为什么不稳定》](/initialization-normalization-and-residual.html)：Pre-Norm 让各层梯度范数均匀（0.12–0.15），SGD 的步长与梯度成正比，小梯度自然小步。[《优化器》](/optimizers-from-sgd-to-adamw.html)：Adam 的步长与梯度无关，偏差修正后第一步每个参数都走满 $$\eta \cdot \text{sign}(g)$$，$$v$$ 还没学到尺度，所有参数同时以最大步长乱跳，把[《训练为什么不稳定》](/initialization-normalization-and-residual.html)建立的平衡打破；100 步 warmup 把峰值压到 1.26。[《反向传播》](/backpropagation-by-hand.html)：初始 loss 应接近 $$\ln 10 = 2.30$$，4.59 高于随机猜测说明网络被打坏了再爬回来。

   </details>

2. Llama-3-8B 的训练配置：初始化标准差 0.02、RMSNorm + Pre-Norm、AdamW $$\beta_2 = 0.95$$、weight decay 0.1、裁剪 1.0、无 dropout、15T token 一个 epoch。逐项说出它来自哪一篇、为什么是这个值。

   <details markdown="1"><summary>答案</summary>

   [《训练为什么不稳定》](/initialization-normalization-and-residual.html)：0.02 对 $$d = 4096$$ 接近 Kaiming 的 0.022，能作为常数是因为归一化兜底；RMSNorm 去掉均值与 $$\beta$$ 效果不变、参数省一半；Pre-Norm 保住恒等通路、能用大学习率，配 final norm。[《优化器》](/optimizers-from-sgd-to-adamw.html)：$$\beta_2 = 0.95$$ 让 $$v$$ 20 步内跟上尺度变化，防 spike 被放大；wd 0.1 只在 AdamW 语义下有意义，作用是范数平衡点与有效学习率；裁剪 1.0 只在异常时介入，可以一直开着。[《正则化与泛化》](/regularization-and-generalization.html)：$$N/D = 0.0005$$，欠拟合区间，dropout 浪费算力，每个 token 只见一次不存在"背下来"。

   </details>

3. [《训练为什么不稳定》](/initialization-normalization-and-residual.html)里无归一化的深网络梯度随深度**消失**，[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)里有 BN 的 56 层 plain 网络梯度向输入方向**爆炸**（2849 倍），[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)里 RNN 的梯度随距离**衰减**（20 步千分之四）。三种失败是同一个机制吗？各自的修法为什么殊途同归？

   <details markdown="1"><summary>答案</summary>

   同一个机制——Jacobian 连乘，因子偏离 1 就指数变化，方向由因子决定。[《训练为什么不稳定》](/initialization-normalization-and-residual.html)：无归一化时因子由 $$W$$ 与激活决定，Kaiming 只修 $$t = 0$$；[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)：BN 把前向方差归一，反向穿过每个 BN 被输入方差放大，Yang 等 2019 证明深 plain 网络里必然爆炸——归一化换了连乘的方向；[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)：同一个 $$W$$ 乘 $$T - t$$ 次，tanh 导数再压一层，没有不同层互相抵消的运气。修法都是给乘积加一项恒等：ResNet 的 $$x + f(x)$$（梯度比压到 3）、LSTM 的 $$f_t \odot c_{t-1}$$（$$b_f = 1$$ 打开通路）、Transformer 的 Pre-Norm 残差。

   </details>

4. 一张 80 GB 的卡装不下 Llama-3-8B 的全参训练。用[《反向传播》](/backpropagation-by-hand.html)与[《优化器》](/optimizers-from-sgd-to-adamw.html)把账算出来，并说出两个开关各省什么、各花什么。

   <details markdown="1"><summary>答案</summary>

   [《优化器》](/optimizers-from-sgd-to-adamw.html)：混合精度 + AdamW 每参数 16 字节（bf16 权重 2、梯度 2、fp32 主权重 4、$$m$$ 4、$$v$$ 4），$$8 \times 10^9 \times 16 = 128$$ GB，其中 12 字节 96 GB 是优化器的——单卡还没算激活就已超出。[《反向传播》](/backpropagation-by-hand.html)：激活与 batch × 序列长 × 层数 × 宽度成正比、与参数量无关，长序列下会远超权重。开关一（[《优化器》](/optimizers-from-sgd-to-adamw.html)）：8-bit Adam 把 $$m$$、$$v$$ 从 8 字节压到 2，省 48 GB，或用 ZeRO / FSDP 把优化器状态切到多卡；开关二（[《反向传播》](/backpropagation-by-hand.html)）：gradient checkpointing 只存每块输入，激活从"所有中间量"降到"每块一个输入"，代价是多一次前向、$$6N \to 8N$$，约 33% 算力。

   </details>

5. 有人用 SFT 训一个 8B 模型：1 万条指令、5 个 epoch、学习率 $$3 \times 10^{-4}$$。用[《优化器》](/optimizers-from-sgd-to-adamw.html)与[《正则化与泛化》](/regularization-and-generalization.html)预测会发生什么，给出该看的两条曲线和该改的三个数。

   <details markdown="1"><summary>答案</summary>

   [《正则化与泛化》](/regularization-and-generalization.html)：$$N/D = 8 \times 10^9 / 5 \times 10^6 = 1600$$，过参数化区间；训练 loss 平滑下降、验证 loss 在第 2–3 个 epoch 后回升，模型对训练集的问题逐字复述、对改写的问题失去泛化——同[《正则化与泛化》](/regularization-and-generalization.html) 2 万字符那行（第 16 epoch 拐点、记忆率 10%）。[《优化器》](/optimizers-from-sgd-to-adamw.html)：$$3 \times 10^{-4}$$ 是预训练量级，SFT 应是 $$10^{-5}$$ 到 $$2 \times 10^{-5}$$，大一个量级会把预训练学到的表示冲掉。看：held-out loss 的拐点、记忆探针（训练集 prompt 续写与原答案逐字比对）。改：epoch 降到 2–3、学习率降到 $$10^{-5}$$ 级、按拐点早停（或加数据把 $$N/D$$ 压下来）。

   </details>

### C. 面试题（7 题）

1. 为什么训练 FLOPs 是 $$6ND$$ 而不是 $$2ND$$？激活为什么要存？这两件事对训练系统意味着什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 前向每个参数一次乘加 $$2N$$ / token；反向每个 Linear 做两个 GEMM——对输入的 $$G W^T$$、对权重的 $$X^T G$$——$$4N$$，合计 $$6N$$，实测比值 2.00；(2) $$\partial L/\partial W = X^T G$$ 需要本层输入，它是前向中间结果，所以要留到反向；(3) 激活显存与 batch × 序列长 × 层数 × 宽度成正比、与参数量无关，长上下文下远超权重；(4) 激活重算只存每块输入、反向时重算，$$6N \to 8N$$（MFU 与 HFU 的区别），FlashAttention 是算子级的同一件事；(5) $$2N$$ 忽略了 attention 里与序列长度成正比的 $$QK^T$$、$$PV$$。
   **追问方向**：梯度检查为什么必须 float64；autograd 的 saved tensors 什么时候释放、为什么不能反向两次；MFU 按哪个算。
   **好答案与一般答案的区别**：一般答案背"反向是前向两倍"；好答案指出两倍来自两个 GEMM、说出哪个 GEMM 需要哪个激活，并把 $$8ND$$ 与显存的取舍连起来。

   </details>

2. 为什么现在的 LLM 几乎全用 Pre-Norm + RMSNorm + 残差？初始化为什么可以是一个不随宽度变的 0.02？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 深网络的问题是连乘：前向方差、反向 Jacobian，$$0.9^{128} \approx 10^{-6}$$；(2) 残差把 Jacobian 变成 $$I + J$$，给梯度恒等通路，实测各层梯度范数 0.12–0.15 均匀；(3) 残差流方差只增不减，无归一化每层翻倍（$$2^{64}$$），Pre-Norm 让它线性增长，$$1/\sqrt{2L}$$ 再压平，所以残差与归一化必须同用，加 final norm；(4) Pre-Norm 保住恒等通路、能用大学习率，Post-Norm 顶层梯度是底层 4 倍、需要 warmup、深了难训；(5) RMSNorm 去掉均值与 $$\beta$$，归一化的作用来自固定尺度不来自中心化；(6) 0.02 对 $$d = 4096$$ 接近 Kaiming 0.022，能作常数是因为每个子层前都有归一化——尺度不变性让前向对权重尺度不敏感——代价是最优学习率随宽度漂移，$$\mu$$P 修它。
   **追问方向**：BatchNorm 为什么不适合序列模型；QK-norm 与 z-loss 各防什么；ResNet-v2 的 pre-activation 与 Pre-Norm 的关系。
   **好答案与一般答案的区别**：一般答案说"残差防梯度消失、Pre-Norm 更稳"；好答案说出三样东西各修连乘的哪一环、缺一样会怎样，并解释 0.02 与归一化的依赖关系。

   </details>

3. Adam 为什么需要 warmup？AdamW 与 $$L_2$$ 到底差在哪？LLM 里 weight decay 0.1 在做什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) Adam 的更新量 $$\hat m/\sqrt{\hat v}$$ 量级约 1，每参数步长 $$\approx \eta$$、与梯度无关；(2) 偏差修正后第一步恰好 $$\eta \cdot \text{sign}(g)$$——满步长——$$v$$ 还没学到尺度，所有参数同时乱跳，实测 $$\eta = 10^{-2}$$ 无 warmup 冲到 4.59、有则 1.26；(3) $$L_2$$ 的 $$\lambda\theta$$ 混进 $$g$$ 被 $$1/\sqrt{v}$$ 缩放，梯度小的参数被过度衰减，实测 $$\lVert W_1 \rVert$$ 22.6 → 2.3、准确率 95.6% → 86.2%；AdamW 把衰减放矩之外，SGD 下两者等价、Adam 下不等价；(4) LLM 里 $$\lambda\sum\eta_t$$ 是几十，只有衰减权重早归零，实际是梯度推、衰减拉的范数平衡，对有归一化跟随的权重平衡范数就是有效学习率——所以 norm 增益与 bias 不加 wd；(5) $$\beta_2 = 0.95$$ 让 $$v$$ 20 步跟上，防 spike 放大。
   **追问方向**：cosine 与 WSD 的取舍、衰减到 10% 而不是 0；裁剪 1.0 对 Adam 还有没有用；优化器状态 8 字节从哪来。
   **好答案与一般答案的区别**：一般答案说"warmup 让训练更稳、AdamW 是解耦的 weight decay"；好答案算出第一步的更新量、给出同一个 $$\lambda$$ 下两个世界的数字，并说出 wd 在 LLM 里是有效学习率的旋钮而非正则化。

   </details>

4. 参数比样本多几百倍的网络为什么不过拟合？那 SFT 为什么会？怎么判断一个模型是在学还是在背？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先算参数 / 数据比：预训练 0.0005 是数据主导区间，SFT 1600、RM 160 是过参数化区间；(2) 过参数化区间里能拟合训练集的解无数个，优化器挑最小范数、平坦（噪声 $$\eta/\sqrt{B}$$）、先学简单的解——隐式正则化；容量不是度量，网络能背下随机标签；(3) double descent：插值阈值处尖峰（宽度 8 测试 loss 5.48），越过后一路变好（2048 最好）；(4) 同一区间里训得够久、数据有噪声，测试 loss 仍会缓慢回升——SFT 几千条数据、2–3 epoch 后验证 loss 回升、逐字复述；小 LM 实验 2 万字符第 16 epoch 拐点、记忆率 10%，数据每多 10 倍拐点推后几个 epoch；(5) 判断：held-out 拐点、训练 / 验证 gap、测试 loss 涨而准确率不变是过度自信、记忆探针（前缀续写逐字比对）。
   **追问方向**：weight decay 与 dropout 各改变过拟合的终点还是速度；重复数据几个 epoch 内无损（4）；奖励模型的过拟合怎么变成 reward hacking。
   **好答案与一般答案的区别**：一般答案说"深网络有隐式正则化"；好答案先算 $$N/D$$ 定区间，再用实验数字说出同一个网络在什么条件下从不过拟合变成过拟合。

   </details>

5. 一个 $$3 \times 3$$ 卷积核相当于多大的全连接矩阵？ViT 为什么可以不用卷积、一张图等于多少 token？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 卷积 = 全连接 + 局部性（稀疏）+ 参数共享（各行是同一核的平移）：$$6 \times 6$$ 图上 $$16 \times 36$$ 矩阵、144 非零、9 自由参数；ResNet-50 一层 36,864 参数对等价矩阵 $$4 \times 10^{10}$$ 元素，压六个量级；(2) 参数量与图像大小无关，FLOPs 与之成正比，ResNet-50 25.6M / 8.2 GFLOPs（4.1 是 MACs）、每参数用 320 次；(3) 约束就是先验，数据少时是资产、多时是负债——ViT 在 ImageNet-1k 不如 ResNet、JFT-300M 反超；(4) ViT 把图切成 $$(H/p)(W/p)$$ 个 patch 线性投影成 token 送进标准 encoder，二维结构只靠位置编码，任意两 patch 路径长度 1；(5) patch embedding 就是 kernel = stride = $$p$$ 的卷积（实测差 $$10^{-6}$$），224/16 → 196、CLIP-336/14 → 576、1024²/14 → 5476，attention 算量随 token 数平方增长——多模态成本从这里起算。
   **追问方向**：感受野 $$1 + 2L$$ 与"深"的动机；bottleneck 为什么省 17 倍、$$1 \times 1$$ 卷积与 FFN 的关系；ConvNeXt 说明了什么。
   **好答案与一般答案的区别**：一般答案说"卷积参数共享、ViT 用 patch"；好答案给出矩阵的具体形状与自由参数数、把先验与数据量的关系说成一条规律，并能算出一张图的 token 数。

   </details>

6. RNN 为什么被 Transformer 取代？attention 最初解决的是什么问题？代价是什么、SSM 在找回什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) RNN 展开是深度 $$T$$、每层同一个 $$W$$ 的网络，BPTT 是 $$\text{diag}(1 - h^2)W$$ 的连乘，20 步外千分之四，记忆任务 10 步失败——不是装不下，是训练信号传不到；(2) LSTM 的 $$c_t = f_t \odot c_{t-1} + \dots$$ 是时间上的残差，$$b_f = 1$$ 打开通路，把可用长度推到几十步，但路径仍 $$O(T)$$、仍串行；(3) seq2seq 把整句压进固定向量，倒序 16 token 整句 0%；Bahdanau 让 decoder 每步对 encoder 全部状态加权求和，到 76%，就是 $$\text{softmax}(QK^T)V$$ 的原型；(4) 两个致命缺点：串行（同一 CPU 上 attention 达到的算力是 RNN 的 4.5 倍，GPU 上差距更大）与 $$O(n)$$ 路径长度；self-attention 路径长度 1、序列维完全并行；(5) 代价 $$O(T^2 d)$$ 算量与 $$O(T)$$ KV cache，$$T > d$$ 后比 RNN 贵；SSM / 线性 attention / RWKV 找回 $$O(1)$$ / token 推理与固定状态，权衡回到"固定状态装不下长历史"。
   **追问方向**：遗忘门偏置为什么初始化为 1；Bahdanau 的加性打分与缩放点积的区别；梯度裁剪的起源。
   **好答案与一般答案的区别**：一般答案说"RNN 不能并行、有长依赖问题"；好答案用梯度衰减的数字区分"装不下"与"传不到"，把 LSTM 门与残差等同起来，并说清 attention 是先为 RNN 发明、后取代 RNN。

   </details>

7. 训练一个新模型，loss 不降 / 爆成 NaN / 中途 spike，你的排查顺序是什么？每一步看哪个数字、动哪个开关？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 训练前（[《反向传播》](/backpropagation-by-hand.html)）：梯度检查相对误差 $$< 10^{-6}$$；初始 loss 接近 $$\ln C$$，远大说明初始化太大、远小说明泄漏或 loss 算错；能否过拟合 16 个样本——不能说明梯度没传到；(2) loss 停在 $$\ln C$$ 不动或头几步就 NaN（[《训练为什么不稳定》](/initialization-normalization-and-residual.html)）：看各层激活 RMS——随深度指数衰减是初始化太小或漏了 ReLU 的因子 2，指数增长是残差没有归一化；看各层梯度范数——随深度衰减几个量级是没有残差，顶层远大于底层是 Post-Norm 缺 warmup；(3) 前几百步冲高（[《优化器》](/optimizers-from-sgd-to-adamw.html)）：Adam 第一步满步长，加 warmup；$$\lVert \Delta W \rVert / \lVert W \rVert$$ 远大于 $$10^{-3}$$ 是学习率太大；(4) 中途 spike（[《损失函数》](/loss-functions-from-mse-to-dpo.html)与[《反向传播》](/backpropagation-by-hand.html)）：梯度范数曲线持续上升是前兆，周期性尖峰是数据里周期出现的异常样本；裁剪 1.0、$$\beta_2 = 0.95$$、QK-norm、z-loss 各对一个来源；裁剪一直在介入说明 $$c$$ 太小或 $$\eta$$ 太大；(5) loss 在衰减开始处下折是正常的；(6) 训练 loss 随深度变差是优化失败不是过拟合（[《CNN》](/cnn-from-lenet-to-resnet-and-vit.html)）。
   **追问方向**：怎么区分数据问题与数值问题；bf16 溢出的表现；Post-Norm 加 100 步 warmup 能否追上 Pre-Norm。
   **好答案与一般答案的区别**：一般答案说"降学习率、加裁剪、检查数据"；好答案按训练前 → 结构 → 优化 → 中途的顺序，每一步给出一条曲线的健康形状与病态形状，并把开关对到具体的失稳来源。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十篇各讲什么<br/>知道 $$6ND$$、Kaiming、Pre-Norm、AdamW、double descent、感受野、BPTT 这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>E 组每篇至少答对 1 题<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一份技术报告的训练配置能逐项说出每个数字来自哪个推导、改了会怎样 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释十篇里每个反直觉结论（加 LN 仍训不动、$$L_2$$ 训坏网络、参数越多泛化越好、BN 下梯度向输入爆炸、RNN 不是装不下）为什么成立，并能在 NumPy 基座上复现它 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点、E 组每篇至少答对 1 题。没过的部分回到对应文章的"必记"，再回正文与实验。

### E. 激活函数与 Embedding 加试（4 题）

1. sigmoid 的导数最大是多少？若 10 层都处在最陡处，梯度连乘的上界约是多少？这能否直接等同于整网梯度？

   <details markdown="1"><summary>答案</summary>

   $$\sigma'(x)\le0.25$$，十层连乘上界 $$0.25^{10}\approx9.54\times10^{-7}$$。这只是把每层导数都取最大值的简化上界；真实梯度还包含权重矩阵与输入位置，不能直接当作整网梯度。

   </details>

2. ReLU 的正半轴为什么比 sigmoid 更容易让梯度通过？“死亡 ReLU”又是怎样发生的？

   <details markdown="1"><summary>答案</summary>

   ReLU 在正半轴的导数恒为 1，不会像饱和的 sigmoid 那样逐层压小梯度。若一个单元对所有训练输入都得到负预激活，输出和导数都为 0；参数更新收不到梯度，单元会持续输出 0。过大的更新步长可能把单元推入这个区域。

   </details>

3. GPT-2 small 的 token embedding 表有多少参数，占模型约多少？查表操作反向会更新哪些行？

   <details markdown="1"><summary>答案</summary>

   $$50{,}257\times768=38{,}597{,}376$$ 个参数，约占模型参数的 31.0%。一次查表只对命中的 token 行产生梯度；输入、输出矩阵是否共享由模型实现决定。

   </details>

4. Word2Vec 的静态词向量与 Transformer 的上下文表示有何不同？为什么一次 text8 类比实验没得到 `queen` 不能否定向量类比？

   <details markdown="1"><summary>答案</summary>

   Word2Vec 为每个词保存一组固定向量，Transformer 的 token 表示还依赖当前上下文。类比结果取决于语料、词频、训练步数与目标；本案例使用完整 text8 训练 3 epochs，排除原词后返回 montferrat 等词而非 `queen`，是特定实验结果而非普遍规律。

   </details>

### F 组：模型演进史自测

1. 感知机为何不能表示 XOR？

   <details markdown="1"><summary>答案</summary>

   四个角点要求相互矛盾的线性阈值不等式，无法由单一超平面分开。

   </details>

2. ADALINE 与感知机的更新有何不同？

   <details markdown="1"><summary>答案</summary>

   感知机只在分类错误时按标签差更新；ADALINE 对阈值前的线性输出计算平方误差并做梯度下降。

   </details>

3. 通用逼近定理是否保证训练能找到合适网络？

   <details markdown="1"><summary>答案</summary>

   否。它只说明存在表示，不保证所需宽度、优化可训练性或泛化。

   </details>

## 六、下一步

十篇讲的是"训练一个深网络时会发生什么"。几个方向紧邻但不在范围内，以及它们在哪个系列里：

- **Transformer 本身**：attention 的变体、位置编码、MoE、参数量与 FLOPs 的完整推导，在[《现代 LLM 结构：从 GPT-2 到今天的演进》](/llm-architecture-evolution-roadmap-from-gpt2.html)。本系列的[《RNN》](/rnn-lstm-and-the-birth-of-attention.html)止于"attention 为什么被发明、为什么取代 RNN"，那个系列从这里接手，不再问"为什么这样设计"，而是问"这样设计每一步花多少钱"。
- **预训练配方**：学习率、batch、warmup 的具体数值怎么随规模定，scaling law，数据配比。属于《预训练》系列，本系列只讲每个开关的原理与诊断。
- **框架内部**：Autograd 引擎、Dispatcher、分布式通信、混合精度的实现，属于 Infra 地图的[《PyTorch 深度实践：从 Tensor 到深度学习运行时》](/deep-dive-into-pytorch.html)。本系列只到"框架在做什么"。
- **数值格式**：bf16 / fp8 的位布局、混合精度为什么能工作，在《现代 LLM 结构》的《浮点格式、数值稳定性与混合精度》。
- **泛化理论**：VC 维、Rademacher 复杂度、PAC-Bayes。本系列只讲现象与实践中的正则化手段，不做理论。
- **具体的 CNN / RNN 应用**：目标检测、分割、语音识别的网络设计。本系列只讲两条结构史留给 Transformer 的遗产。
- **本系列的前置**：读时觉得吃力就回去补——[L0 数学](/math-for-ai-algorithm-engineers.html)的链式法则、Jacobian、期望与方差、谱范数；[L1 工具](/tooling-for-ai-algorithm-engineers.html)的 NumPy 形状与训练循环；[L2 经典机器学习](/classical-machine-learning-in-the-llm-era.html)的过拟合、偏差 - 方差与正则化。
- **地图定位**：本系列在[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)上是 L3，L4 之前的最后一层基础。

回到总纲：[《深度学习基础：从反向传播到残差》](/deep-learning-foundations.html)。

[^q0]: 八个问题：怎样手推两层网络反向传播并说出 $$6ND$$ 与激活为什么要存；sigmoid、ReLU 与门控激活怎样改变梯度；初始化 / 归一化 / 残差各修连乘哪一环；Adam 的矩、warmup 与 batch scaling；参数比样本多时何时泛化、何时过拟合；卷积为何能用更少参数表达局部结构；token id 怎样成为静态或上下文表示；RNN 为什么记不住、attention 如何从 seq2seq 瓶颈中诞生。详见[第二章](#二逐篇回顾)。
[^q1]: $$\partial L/\partial W = X^T G$$、$$6ND$$、$$8ND$$；sigmoid 导数上限 0.25、$$0.25^{10}\approx9.54\times10^{-7}$$、三 seed 的 20 层激活对照；GPT-2 small embedding 表 38,597,376 个参数、约占 31.0%，完整 text8 词表 71,290、向量维度 100；$$\text{Var}(y) = n_{in}\sigma_w^2\text{Var}(x)$$、Kaiming $$2/n_{in}$$、$$2^{-32}$$、$$0.9^{128} \approx 10^{-6}$$；残差 $$I + J$$、$$1/\sqrt{2L}$$；Adam 第一步 $$\eta \cdot \text{sign}(g)$$、$$\beta_2 = 0.95$$ 记 20 步、8 字节 / 参数；$$N/D$$ 0.0005 对 1600；ResNet-50 25.6M / 8.2 GFLOPs；BPTT 20 步千分之四、$$b_f = 1$$、倒序 0% → 76%。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章的三段自测：A 组 12 题判断与计算（至少 8 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 7 道面试题（每题说出一半以上要点）；E 组用 4 题检查激活函数与 Embedding（每篇至少 1 题）；D 组的表给出"读过 / 掌握 / 能教人"三级的表现。详见[第五章](#五通关自测)。
