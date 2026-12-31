---
layout: post
series: large-scale-training
title: "大规模训练工程（12）：训练稳定性——loss 跳了，怎样归因和处置"
subtitle: "Training Stability: Attributing a Loss Spike and Deciding What to Do About It"
tags: [Megatron, DeepSpeed, torchtitan, Distributed Training, Training Stability, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-06-22
---

> **更新 @2026-12-30**：版本为 Megatron Core 0.21.0、torchtitan v0.5.0、DeepSpeed 0.20.4、PyTorch 2.16.0。与本篇有关的变化：torchtitan 有了输出层 z-loss 与 QK-norm 的配置；Megatron 可以把被重跑机制两次拒绝的迭代号自动加进跳过列表。

任务好好地跑着，没有报错，没有掉卡。第 137,000 步，loss 从 2.1 跳到 4.8。它也许几十步后自己回来，也许几千步才爬回来，也许再也不回来。

这样的跳升叫 **loss spike**。PaLM 论文（Chowdhery et al. 2022）报告，540B 模型训练途中遇到大约 20 次。硬件故障有错误码可查，loss spike 只有一条曲线，而学习率偏高、bf16 精度不够、注意力 logit 过大、一段乱码数据，画出来的 loss 都差不多。要把它们分开，得靠事前就记下来的另外几条曲线。

本篇要回答的核心问题是：

> **第 137,000 步 loss 从 2.1 跳到 4.8，是数据、学习率，还是数值精度？[^q0] 要回答它，哪些信号必须在事前就记下来？[^q1] 裁剪、跳过、回退、改配置，各在什么时候用？[^q2] 回退多远，跳过多少？[^q3]**

spike 的机理在[《预训练：配方与训练稳定性》](/pretraining-recipe-and-training-stability.html#五稳定性)里讲过，本篇每种只用一两句带过，篇幅留给工程：记什么、怎么认、怎么处置。

## 一、总览

处置一次 spike 有固定的顺序：先看曲线，认出形状，找到成因，再选动作。

### 1. 本篇的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先记信号，再按形态与成因归因，然后选处置，最后注入一个坏 batch 走一遍
flowchart TB
    C2["<b>看曲线：每一步该记哪些信号（第二章）</b><br/>• loss 的平均与最大<br/>• 裁剪之前的全局 grad norm<br/>• param norm 与 max attention logit"]
    C3["<b>三种形态，五种成因（第三章）</b><br/>• 瞬时、可恢复、发散<br/>• 学习率、bf16、logit 增长、坏数据、优化器状态"]
    C4["<b>归因：从曲线分辨是哪一种（第四章）</b><br/>• 每种成因的指纹在哪条曲线上<br/>• 决策树，走一遍第 137,000 步<br/>• 用重跑确认"]
    C5["<b>处置：裁剪、跳过、回退、改配置（第五章）</b><br/>• 每种处置改的是哪一样东西<br/>• 回退多远、跳过多少的账"]
    C6["<b>对应演练：注入一个坏 batch（第六章）</b><br/>• 每步信号写成 JSONL<br/>• 注入、认出、回退加跳过"]
    C2 -->|"有了信号才能对照"| C3
    C3 -->|"形态和成因各留下什么痕迹"| C4
    C4 -->|"成因决定动作"| C5
    C5 -->|"把整条流程练一遍"| C6
    classDef see fill:#e8f2ff,stroke:#3d6fb4;
    classDef fix fill:#e8f5e9,stroke:#2e7d32;
    classDef ver fill:#fff7e0,stroke:#c8a038;
    class C2,C3,C4 see;
    class C5 fix;
    class C6 ver;
```

**说明**：

- **看曲线**：归因只能用事前记下的数，漏记的事后补不回来（[第二章](#二看曲线每一步该记哪些信号)）。
- **形态与成因**：形态决定急不急，成因决定做什么（[第三章](#三三种形态五种成因)）。
- **归因**：五种成因的差别不在 loss 上，在另外三条曲线上（[第四章](#四归因从曲线分辨是哪一种)）。
- **处置**：四种动作各改一样东西，代价也差很多（[第五章](#五处置裁剪跳过回退改配置)）。
- **演练**：第一次用回退加跳过，不该是在凌晨三点（[第六章](#六对应演练注入一个坏-batch)）。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 本篇的主线 |
| 二 | 看曲线：每一步该记哪些信号 | 信号取自一步里的哪一刻<br/>loss 的平均与最大<br/>grad norm 怎样跨卡算<br/>param norm 与 max attention logit<br/>完整清单与三个框架的开关 |
| 三 | 三种形态，五种成因 | 瞬时 · 可恢复 · 发散<br/>学习率 · bf16 精度 · logit 增长 · 坏数据 · 优化器状态 |
| 四 | 归因：从曲线分辨是哪一种 | 五种指纹<br/>决策树<br/>走一遍第 137,000 步<br/>用重跑确认 |
| 五 | 处置：裁剪、跳过、回退、改配置 | 四种处置各改什么<br/>裁剪 · 跳过一步更新 · 回退加跳过 · 改配置<br/>回退的账与值班卡片 |
| 六 | 对应演练：注入一个坏 batch | 信号记录器<br/>注入与预期 |
| 七 | 本文小结 | 要点<br/>源码位置<br/>配套代码 |
| 八 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、看曲线：每一步该记哪些信号

### 1. 信号取自一步里的哪一刻

一个 step 依次做五件事：前向算 loss，反向算梯度，跨卡把梯度范数合起来，裁剪，Adam 更新参数。每个信号都有固定的取数时刻，取早取晚都会变成另一个数。

![一个 step 的五段与各自记下的信号：前向记 loss 平均 2.17、loss 最大 11.2、max attention logit 38；反向记梯度里零的个数；跨卡归约后记裁剪之前的 grad norm 40；裁剪系数 1/40 可以由 grad norm 算出；Adam 更新后记 param norm、学习率、consumed samples](/img/in-post/training-stability-loss-spikes-signals-in-step.svg)

图中的数是一个 spike 步的例子（假设），后面几节都用它。最容易取错的是 grad norm：要记**裁剪之前**的。阈值是 1.0 时，裁剪之后的范数在每个大梯度步上都等于 1.0，40 和 4000 看起来一样。

### 2. loss：平均和最大都要记

训练日志里的 loss 是所有数据并行（DP）rank 的平均。平均会把单个 rank 的异常摊薄。

**例子**：128 个 DP rank，第 136,999 步 rank 17 拿到一段乱码，本地 loss 是 11.2，其余 127 个都是 2.1（数字是假设）。

![第 136,996 到 137,001 步的五个信号。loss 全局平均依次是 2.10、2.11、2.10、2.17、4.80、4.71；各 rank 最大依次是 2.2、2.2、2.2、11.2、5.0、4.9；裁剪前 grad norm 依次是 0.30、0.31、0.30、40、12、9.1；param norm 与 max attention logit 平稳。第 136,999 步只有 rank 17 的本地 loss 是 11.2，平均是 2.17](/img/in-post/training-stability-loss-spikes-window-137000.svg)

**说明**：

- **平均 loss 晚了一步**。第 136,999 步它只从 2.10 变成 2.17。这一步的更新把参数带偏，第 137,000 步所有 rank 才一起跳到 4.8。
- **最大 loss 在出事的那一步就跳**，而且指向具体的 rank。
- 所以从平均曲线看，会去查第 137,000 步的数据，查错了一步。

torchtitan 默认同时记 `global_avg_loss` 与 `global_max_loss`；Megatron 与 DeepSpeed 只记平均，最大值要自己加一次 MAX 归约。

### 3. grad norm：怎样跨卡算出一个数

grad norm 是全模型所有梯度的 L2 范数，衡量这一步的梯度有多大。梯度被 TP、PP、DP 切在几百张卡上，每张卡只看得见自己那一片。范数不能相加，平方和可以：

$$
\lVert g \rVert_2 = \sqrt{\sum_{\text{分片 } i} \lVert g_i \rVert_2^2}
$$

每张卡算本地平方和，跨卡求和，再开方。难点在求和时**每个分片恰好算一次**：有的参数在几张卡上有副本，有的只在一张卡上。

**例子**：TP = 2。矩阵 W 切成两片，梯度范数是 3 和 12；LayerNorm 的权重 γ 两张卡各存一份，梯度范数 4。裁剪阈值 1.0。

| 量 | 每个分片算一次 | γ 的副本多算了一次 |
|---|---:|---:|
| W 的两片 | $$3^2 + 12^2 = 153$$ | 153 |
| γ | $$4^2 = 16$$ | 16 + 16 = 32 |
| 平方和 | 169 | 185 |
| 全局范数 | 13 | 13.60 |
| 裁剪系数（1.0 ÷ 范数） | 0.0769 | 0.0735 |

Table: 一份副本多算一次，裁剪系数变小 4.4%

多算一次，这一步所有参数的梯度都多缩小 4.4%。没有报错，没有 NaN，训练只是比应有的慢一点。自己写多维并行时，这是很容易漏的一处。

{% include anim.html name="training-stability-loss-spikes-grad-norm-steps" title="TP = 2 时全局梯度范数的合成与裁剪系数，以及漏掉副本过滤时的逐步演示（缩小为两个参数）" %}

框架要做的就是两件事：滤掉副本，选对归约的进程组。Megatron 的过滤在 `_filter_grads_for_norm()`：首尾 PP stage 共享的 embedding 只算一次，TP 组内复制的参数只在 TP rank 0 算。归约组取决于梯度放在哪：

| 优化器 | 每个 rank 手里的梯度 | 在哪个组上求和 |
|---|---|---|
| 普通 DDP | DP 归约完的完整梯度 | 模型并行组（TP × PP） |
| 分布式优化器 | 只有自己那一分片 | 全部 rank |

Table: Megatron 的归约组由梯度的放法决定

> [!NOTE] torchtitan 与 DeepSpeed 怎样算全局范数
>
> **torchtitan** 的 `clip_grad_norm_()`（`torchtitan/distributed/utils.py`）把参数按所在的 mesh 分组，每组调 PyTorch 的 `get_total_norm()`。梯度是 DTensor，返回值的 placement 是 `_NormPartial`，`full_tensor()` 按范数的规则归约，FSDP 与 TP 两维一次做完。PP 不在 DTensor 的 mesh 里，再单独 all-reduce 一次平方和。
>
> **DeepSpeed** 的 ZeRO-1/2 在 `scaled_global_norm()` 里对每个参数组归约平方和，再合并各组，结果用 `engine.get_global_grad_norm()` 读。它内部的范数带着 loss scale，存出来的值已经除过。

### 4. param norm 与 max attention logit：两条事前会变的曲线

loss 和 grad norm 在出事的那一步才跳。另外两条曲线变得早：

- **param norm**，全部参数的 L2 范数。正常时缓慢上升，而且越升越慢。增速忽然变快，说明每步走得太大，先查学习率。
- **max attention logit**，全模型各层注意力里最大的 $$q \cdot k / \sqrt{d}$$。它持续上升、越过 100 左右，softmax 就接近 one-hot，离发散不远了。它是五种成因里唯一能提前几百步看到的信号。

两条都要手动打开：Megatron 是 `--log-params-norm` 和 `--log-max-attention-logit`，torchtitan 和 DeepSpeed 要自己加。

### 5. 完整清单

「正常形态」指稠密 Transformer 预训练过了 warmup 之后的典型样子，数值是经验范围：

| 信号 | 正常形态 | 异常形态与含义 |
|---|---|---|
| loss（全局平均） | 平滑下降，步间抖动 1–2% 以内 | 单步跳 10% 以上：spike<br/>持续上升：发散<br/>台阶：换了数据阶段，或学习率到了拐点 |
| loss（各 rank 最大） | 与平均差 5% 以内 | 某个 rank 远高于平均：它的 batch 有问题 |
| grad norm（裁剪前） | 缓慢降到 0.1–1，抖动 30% 以内 | 跳到 3 倍以上：spike 起点<br/>缓慢上升：学习率偏高或 logit 增长<br/>先低后跳：优化器状态 |
| param norm | 缓升，越来越慢 | 增速变快：步子太大<br/>折点：参数已被带偏 |
| max attention logit | 缓升后走平，50–100 以下 | 单调升过 100：logit 增长 |
| 梯度里零的个数 | 稳定 | 突增：梯度下溢，或一部分参数收不到梯度 |
| learning rate | 按调度曲线走 | 恢复后与调度不符：调度器状态没存进 checkpoint |
| loss scale（仅 fp16） | 阶梯状，偶尔回退 | 持续下降：inf 越来越多 |
| 跳过的步数 | 长期为 0 | 连续增加：数值链某一环断了 |
| consumed samples | 线性增长 | 恢复后不连续：数据位置没对上 |
| 数据等待占比 | 1% 以下 | 上升：[数据管线跟不上](/training-data-pipeline-sample-to-token.html#七吞吐与读放大) |

Table: 每步都该记录的信号

记录时守住四条：

- **每步都记**。每步几十个浮点数，存储可以忽略；每 100 步记一次，spike 前后的形状就没了。
- **记原始值**。裁剪前的 grad norm，除掉 loss scale 之后的梯度，按 token 加权的 loss。
- **每行带 step 和 consumed samples**，随 checkpoint 留档。有了后者才能反查那一步用了哪些样本。
- **能按 rank、按层查**。最大值要记下是谁贡献的；grad norm 能按 PP stage 分组记最好，直接看出哪一段网络先变大。

> [!NOTE] 三个框架的信号从哪里出来
>
> **Megatron**：汇合点是 `training.py` 的 `training_log()`，写 TensorBoard 的键是 `lm loss`、`grad-norm`、`params-norm`、`num-zeros`、`max_attention_logit`、`loss-scale`、`learning-rate`、`skipped-train-samples`。grad norm 默认就有，param norm 与 logit 要开关，因为各多一次计算。
>
> **torchtitan**：汇合点是 `MetricsProcessor.log_async()`（`torchtitan/observability/metrics.py`），异步拷回 CPU，不让 GPU 停下来等。默认每 10 步记一次，要逐步记就把 `log_freq` 设成 1。它没有 param norm、零的个数和注意力 logit。
>
> **DeepSpeed**：`steps_per_print` 时打印 step、skipped、lr；`monitor` 子系统把 loss、lr、loss scale 写进 TensorBoard 或 W&B。种类最少，通常要在自己的训练循环里补。

## 三、三种形态，五种成因

### 1. 三种形态

先看 loss 跳了之后往哪走，它决定要不要马上动手：

| 形态 | loss 怎么走 | 伴随信号 | 急不急 |
|---|---|---|---|
| 瞬时 | 一步或几步跳高，几十步内回到原趋势 | grad norm 同步跳一下 | 不急，多数不用处理 |
| 可恢复 | 跳高后花几百到几千步爬回，可能留下台阶 | grad norm 先跳，后面持续偏高；param norm 有折点 | 要处理，爬回的那段算力就是损失 |
| 发散 | 跳高后不回头，升到接近 $$\ln V$$ 或 NaN | grad norm 爆炸；attention logit 极大 | 马上停，只能回退 |

Table: loss spike 的三种形态

$$V$$ 是词表大小，$$\ln V$$ 是均匀瞎猜的 loss。词表 12.8 万时约 11.8。

### 2. 学习率偏高

每步更新得太大，参数越过了损失面的谷。机理与 warmup 的作用见[《预训练：配方与训练稳定性》的 warmup 一节](/pretraining-recipe-and-training-stability.html#6-warmup)。工程上有三处高发：

- **warmup 太短**：spike 出在最初几百到几千步。
- **峰值对这个规模偏高**：spike 反复出现，回退加跳过之后在附近又来一次。
- **调度拐点**：中途加大 batch，或 WSD 调度（先预热、再平稳、最后衰减）进入衰减段。spike 落在拐点后几十步内，先查调度。

**留下的痕迹**：param norm 的增速在 spike 之前就变快，grad norm 提前几十步缓慢上升。

### 3. bf16 精度不够

bf16 只有 8 位有效尾数。两个数相差 256 倍以上，小的那个加上去就没了。

**例子**：向 1.0 累加一万次 0.001（`10_stab_toys.py bf16`）。

```text title="在 bf16 里累加与在 fp32 里累加（CPU 实跑）"
真值         1.0 + 10000×0.001 = 11.0000
bf16 累加器  逐次加           = 1.0000
fp32 累加器  逐次加           = 11.0008
fp32 加完再转 bf16            = 11.0000
```

bf16 的累加器一次都没加进去。训练里有四处会遇到同样的事：

| 哪里 | 在 bf16 里会怎样 | 框架的默认 |
|---|---|---|
| 主参数 | 更新量约 $$10^{-4}$$，参数在 0.01 到 1 之间，多数更新写不进去 | 三家都存 fp32 主参数 |
| 梯度累积与归约 | 后加的小梯度被前面的和吞掉 | Megatron 在 bf16 训练下自动用 fp32 梯度<br/>torchtitan 的 `reduce_dtype` 默认 fp32 |
| 注意力 softmax | logit 差大时输出恰好是 0 或 1 | Megatron `attention_softmax_in_fp32` 默认开<br/>融合注意力内部用 fp32 |
| logits 进交叉熵 | log-softmax 精度不够 | Megatron 与 torchtitan 都先转 fp32 |

Table: bf16 会出问题的四处

默认都是安全的。出事多半是有人为了省显存或带宽关掉了其中一处，例如给 Megatron 加了 `--grad-reduce-in-bf16`。

**留下的痕迹**：没有前兆，grad norm 单步跳、立刻回落，梯度里零的个数在那一步异常。

> [!NOTE] Java 经验参照：累加器要比被累加的数宽
>
> 在 Java 里把一大堆小 `float` 累加进一个 `float`，和越来越大，后面加的数被整个舍掉，所以求和一向用 `double`，最后再转回 `float`。梯度累积放在 fp32 里是同一件事。
>
> 差别在量级：`float` 有 24 位有效尾数，和要大到加数的一千六百多万倍才会吞掉它；bf16 只要 256 倍。

### 4. 注意力 logit 增长

训练越久，$$W_q$$ 和 $$W_k$$ 的范数越大，$$q \cdot k$$ 跟着变大，softmax 趋向 one-hot，梯度要么消失，要么在 bf16 里失去分辨率。机理见[《预训练：配方与训练稳定性》](/pretraining-recipe-and-training-stability.html#2-三个机制)。

这个过程在一层注意力上就能看到。下面是同一个小任务跑两次，一次在 $$q$$、$$k$$ 上加 LayerNorm（QK-LayerNorm），一次不加：800 步，Adam，学习率故意取 0.02，不加 weight decay（`10_stab_toys.py logit`）。

![一层注意力训练 800 步。不带 QK-LayerNorm 时最大 logit 从 5.65 一路升到 724，Wq 与 Wk 的范数积从 23 升到 745；带 QK-LayerNorm 时范数积照样从 23 升到 295，最大 logit 却停在 1 上下](/img/in-post/training-stability-loss-spikes-logit-qkln.svg)

| step | 不带：最大 logit | 不带：范数积 | 带：最大 logit | 带：范数积 |
|---:|---:|---:|---:|---:|
| 0 | 5.65 | 22.89 | 6.95 | 22.96 |
| 50 | 29.79 | 97.92 | 3.07 | 116.47 |
| 200 | 177.52 | 266.88 | 0.94 | 168.76 |
| 400 | 272.17 | 392.36 | 0.42 | 211.18 |
| 799 | 723.84 | 745.13 | 1.12 | 294.82 |

Table: 两次训练的最大 logit 与权重范数积（CPU 实跑）

权重范数两边都在涨。带 QK-LayerNorm 的那次，logit 不再跟着涨。这个小任务只说明机理，学习率是故意放大的，真实模型走到 100 要慢得多。

**留下的痕迹**：max attention logit 单调上升，越过 100 之后 loss 才反应。

### 5. 坏数据

这里的「坏」指分布异常到一个 batch 就能产生巨大的梯度。常见的两类，表现相反：

| 数据 | loss | 能不能靠最大 loss 发现 |
|---|---|---|
| 编码错误的乱码、当成文本切开的二进制 | 接近或超过 $$\ln V$$ | 能 |
| 几千个重复 token、网页导航栏、日志时间戳 | 很低，太好猜 | 不能，要看 grad norm |

Table: 两类坏数据的 loss 表现相反

OLMo 2 的技术报告（Team OLMo 2024）把重复 n-gram 列为 spike 的一个来源，在数据侧过滤。过滤怎么做见[《预训练数据管线》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)。

**留下的痕迹**：没有前兆；按原顺序从同一个 checkpoint 重跑，在同一步再现；跳过那个 batch 就消失。

### 6. 优化器状态跟不上

PaLM 有一个观察：把 spike 前后的那几批数据拿到另一个更早的 checkpoint 上训，不会 spike。论文的结论是，spike 来自**特定数据与当时模型状态的组合**，不能单怪数据。

是哪一部分状态，论文没有说。一种常见的解释落在 Adam 的二阶矩 $$v$$ 上：它是梯度平方的滑动平均，$$\beta_2 = 0.999$$ 时大约要 1000 步才能跟上变化。如果梯度先小了一段时间，$$v$$ 被压低，随后来一批正常大小的梯度，更新量 $$m / \sqrt{v}$$ 就会放大。

**留下的痕迹**：spike 之前，grad norm 有一段低于平时的平台。

## 四、归因：从曲线分辨是哪一种

### 1. 五种指纹

五种成因的 loss 都是一跳。差别在另外三列：

![五种成因在四条曲线上的形状（示意）。学习率：param norm 增速先变快，grad norm 先缓升再跳。bf16 精度：grad norm 单步跳、立刻回。logit 增长：max attention logit 提前很久就单调上升，越过 100。坏数据：没有前兆，grad norm 单步跳。优化器状态：grad norm 先有一段低平台再跳，param norm 有折点](/img/in-post/training-stability-loss-spikes-five-fingerprints.svg)

bf16 与坏数据在这四条曲线上几乎一样，要再看两样东西：

| 成因 | 事前征兆 | spike 那一步 | 按原样重跑 |
|---|---|---|---|
| 学习率 | param norm 增速变快，grad norm 缓升 | grad norm 跳，loss 慢慢回 | 在附近再现，跳过也没用 |
| bf16 精度 | 无 | grad norm 单步跳，**零的个数异常** | 用 fp32 算那个 batch 就正常 |
| logit 增长 | max attention logit 单调升过 100 | grad norm 爆，个别层 NaN | 很快再现 |
| 坏数据 | 无 | grad norm 跳，**某个 rank 的最大 loss 高** | 同一步再现，跳过后消失 |
| 优化器状态 | grad norm 有一段低平台 | 正常大小的梯度被放大 | 换一段数据就消失 |

Table: 五种成因的指纹

指纹是经验规律，不是判据。真实的 spike 可能同时有两种成因，所以认出形状之后还要用重跑确认（本章第 4 节）。

### 2. 决策树

值班时按顺序问。先问最独特、最早能看到的信号：

```mermaid
%% 图：loss spike 归因的决策树：先看是否发散，再依次看 logit、param norm、单 rank 的最大 loss、低平台、零的个数
flowchart TB
    S["<b>loss 单步跳升</b><br/>grad norm 同步跳到 3 倍以上"] --> Q0{"loss 已 NaN<br/>或持续上升?"}
    Q0 -->|是| DIV["<b>发散</b><br/>先停下、回退，再往下归因"]
    Q0 -->|否| Q1{"之前 max attention logit<br/>单调升过 100?"}
    DIV --> Q1
    Q1 -->|是| C3["<b>logit 增长</b><br/>• 加 QK-LayerNorm 或 qk_clip<br/>• 回退到开始上升之前"]
    Q1 -->|否| Q2{"之前 param norm<br/>增速变快?"}
    Q2 -->|是| C1["<b>学习率</b><br/>• 降学习率，查调度拐点<br/>• 回退到异常开始之前"]
    Q2 -->|否| Q3{"某个 rank 的 loss<br/>远高于平均?"}
    Q3 -->|是| C4["<b>坏数据</b><br/>• 反查那个 rank 的样本<br/>• 回退加跳过，补过滤规则"]
    Q3 -->|否| Q4{"之前 grad norm<br/>有一段低平台?"}
    Q4 -->|是| C5["<b>优化器状态</b><br/>• 回退约 100 步<br/>• 跳过 200–500 个 batch"]
    Q4 -->|否| Q5{"零的个数<br/>在那一步异常?"}
    Q5 -->|是| C2["<b>bf16 精度</b><br/>• 核对四处精度开关<br/>• 单次的不用处理"]
    Q5 -->|否| W["<b>先观察 100 步</b><br/>多数瞬时 spike 会自己回落"]
    classDef cause fill:#fde9d9,stroke:#c0504d;
    classDef wait fill:#e2efda,stroke:#548235;
    classDef ask fill:#fff2cc,stroke:#bf9000;
    class C1,C2,C3,C4,C5,DIV cause;
    class W wait;
    class Q0,Q1,Q2,Q3,Q4,Q5 ask;
```

### 3. 走一遍第 137,000 步

用第二章第 2 节那张窗口图，按决策树往下走：

1. **发散了吗？** loss 停在 4.8 左右，第 137,001 步是 4.71，没有继续上升。不是。
2. **logit 升过 100 吗？** 一直在 38 上下。排除 logit 增长。
3. **param norm 增速变了吗？** 每步涨 0.01，没变。排除学习率。
4. **有没有哪个 rank 特别高？** 第 136,999 步最大 loss 11.2，来自 rank 17，接近 $$\ln V$$。嫌疑落在 rank 17 那一步的 batch。

接着反查这批样本。每步用 $$B$$ 个样本，第 136,999 步用的是第 $$136{,}998 \times B$$ 到 $$136{,}999 \times B - 1$$ 号，rank 17 拿其中属于自己的那一片。样本号怎样变成具体的文档，见[《训练数据管线》](/training-data-pipeline-sample-to-token.html#二从样本号到文档)。假设查到的是一段被当成文本切开的二进制文件，成因就清楚了。

这一次平均 loss 最高 4.8，单 rank 最高 11.2。Megatron 自带的 spike 检查（`check_for_spiky_loss`）抓不到它：门槛是最初 100 步最大 loss 的 10 倍，从头训练时约 118。能抓到的是「grad norm 超过近期中位数 3 倍」和「最大 loss 远高于平均」这两条自己加的规则。

### 4. 用重跑确认

曲线给出嫌疑，重跑给出结论。从 spike 之前的 checkpoint 出发，每次只改一样：

| 只改这一样 | 结果 | 说明 |
|---|---|---|
| 什么都不改 | spike 不再出现 | 不是数据也不是配置，查硬件：[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html#五算错的卡重跑一遍分清三种原因) |
| 什么都不改 | 在同一步再现 | 确定性的原因，继续往下试 |
| 出事的 batch 用 fp32 算 | loss 正常 | bf16 精度 |
| 跳过出事的 batch | 不再出现 | 这个 batch，或它与当时状态的组合 |
| 换一个更早的 checkpoint，喂同一个 batch | 不出现 | 数据单独不够，是与当时状态的组合 |
| 跳过之后在附近又出现 | — | 不是这批数据，回到学习率与 logit |

Table: 从同一个 checkpoint 重跑，每次改一样

重跑**不能换 seed**。seed 决定打乱顺序，换了以后同一个位置是另一批样本，比较就没有意义了。

重跑也不便宜，整个千卡任务都要陪着。先做「什么都不改」和「跳过」这两次，通常就够决定怎么处置。

## 五、处置：裁剪、跳过、回退、改配置

### 1. 四种处置各改什么

| 处置 | 改的是什么 | 什么时候起作用 | 代价 |
|---|---|---|---|
| 裁剪 | 这一步梯度的长度 | 每一步，自动 | 一次跨卡归约，可忽略 |
| 跳过一步更新 | 这一步更不更新参数和优化器状态 | 每一步，自动 | 丢掉那一步的数据 |
| 回退加跳过 | 参数、优化器状态、数据位置 | 出事之后，人来决定 | 回退段的算力 |
| 改配置 | 学习率、精度、模型结构 | 对准成因，重训一段 | 回退段的算力，可能要改架构 |

Table: 四种处置

前两种防单步，后两种治已经发生的。瞬时 spike 靠前两种就够；学习率、logit 增长要改配置；坏数据和优化器状态用回退加跳过。

### 2. 裁剪：限制单步，但优化器状态还是被改了

裁剪的规则只有一行：全局范数超过阈值 $$c$$，就把**所有**梯度乘同一个系数，方向不变，长度缩到 $$c$$。

$$
g \leftarrow g \cdot \min\left(1,\ \frac{c}{\lVert g \rVert_2}\right)
$$

阈值默认都是 1.0：Megatron 的 `--clip-grad`，torchtitan 的 `Optim.Config.max_norm`。

Adam 本来就会把更新量除以 $$\sqrt{v}$$，为什么还要裁剪？看一个参数。它平时的梯度是 0.1，某一步来了一个 10。$$\beta_1 = 0.9$$，$$\beta_2 = 0.999$$，「步长 / lr」就是 $$m / \sqrt{v}$$：

![单个参数在一次大梯度之后的 m、√v 和步长。不裁剪：步长在大梯度那步变成学习率的 3.29 倍，后 5 步仍有 2.07 倍，后 50 步降到 0.32 倍，100 步后还是 0.32 倍。裁剪到 0.3：步长最多 1.20 倍，后 10 步 1.07 倍。跳过这次更新：m、√v 不变，下一步步长仍是 1 倍](/img/in-post/training-stability-loss-spikes-adam-one-param.svg)

**说明**：

- **不裁剪，先冲过头，再走不动**。大梯度进了 $$m$$，前十来步步长是平时的 1.3 到 3.3 倍；它也进了 $$v$$，而 $$v$$ 忘得慢，之后上百步步长只有平时的三分之一。
- **裁剪**把这个 10 缩成 0.3（设全局系数是 0.03），步长最多 1.2 倍，$$\sqrt{v}$$ 几乎不变。
- **跳过更新**，$$m$$、$$v$$、参数都不动，下一步和没发生过一样。

裁剪管的是大小，管不了方向。一个乱码 batch 的梯度方向是错的，裁剪之后仍然朝错的方向走了一步。第 137,000 步就是这样：裁剪开着，loss 还是跳了。

### 3. 跳过一步更新：grad norm 异常就不更新

既然 grad norm 在更新**之前**就知道了，可以当场决定这一步不更新：

```python title="grad norm 超过近期中位数 10 倍，就不更新"
grad_norm = clip_grad_norm_(model.parameters(), max_norm=1.0)   # 返回裁剪前的全局范数
if len(recent) == 50 and grad_norm > 10 * median(recent):
    skipped += 1                       # 参数、m、v 都不动
else:
    optimizer.step()
    recent.append(grad_norm)           # recent 是长度 50 的队列；异常值不进来
optimizer.zero_grad()
```

各 rank 不会判得不一样：全局范数是归约出来的，所有 rank 拿到同一个数。

三种做法放在同一个小模型上比：2 层 $$d = 64$$、词表 128，Adam 学习率 1e-3，第 150–155 步把 batch 换成均匀随机的 token。

![同一段坏 batch 下三种做法的 loss，对数轴。第 150 到 155 步三条线都跳到 10 左右。之后不裁剪的那条回升到 0.3，约第 285 步才回到 0.01 以下；裁剪到 1.0 的回升到 0.06，约第 221 步回到 0.01 以下；跳过异常步更新的在第 156 步就回到 0.005，没有余波](/img/in-post/training-stability-loss-spikes-clip-vs-skip.svg)

| step | 不裁剪 | 裁剪到 1.0 | 裁剪到 1.0，并跳过异常步 |
|---:|---:|---:|---:|
| 149（之前） | 0.006 | 0.005 | 0.005 |
| 150（坏 batch） | 11.777 | 11.894 | 11.894 |
| 156（刚结束） | 0.060 | 0.015 | 0.005 |
| 160 | 0.255 | 0.039 | 0.005 |
| 180 | 0.163 | 0.040 | 0.004 |
| 200 | 0.045 | 0.016 | 0.003 |

Table: 三种做法的 loss（CPU 实跑，seed 0；seed 1 结论相同）

**说明**：

- **裁剪把余波压到大约六分之一**，但没有消掉。
- **跳过更新没有余波**。规则恰好跳过第 150–155 这六步，一步不多。
- **坏 batch 期间，三条线的 loss 一样高**。loss 是前向算出来的，不更新参数也改变不了这批数据的 loss。
- 三种做法最后都自己回来了。这个小例子能比较余波的大小，**不能说明大模型不处理就回不来**，也不能说明 10 倍这个门槛适合别的模型。

使用时有两条限制：

- **要设连续跳过的上限**。成因是学习率或 logit 增长时，之后每一步的 grad norm 都大，规则会一直跳，任务看起来在跑，其实停在原地。连续跳过几步就该告警。
- **三个框架都没有内建**。Megatron 和 DeepSpeed 的自动跳步只针对 fp16 溢出；torchtitan 在 loss 或 grad norm 不是有限数时，在更新之前直接停下。要这条规则就自己加，torchtitan 可以从 `Optim` 继承。

### 4. 回退加跳过

参数已经被带偏，就回到 spike 之前，换一段数据再走。PaLM 的做法是：从 spike 前约 100 步的 checkpoint 重启，跳过 200–500 个 batch，覆盖 spike 前后的那段数据。它拆成三步：

1. **回退**：加载 spike 之前的 checkpoint。参数、Adam 状态、学习率调度、随机数状态一起回去，见[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#二存什么)。
2. **跳过**：把数据位置往前拨，出事的那些 batch 不训练。
3. **继续**：其他一律不改。

只回退、不跳过行不行？还是上一节的小模型，回退到第 140 步：

![注入坏 batch 后三种处置的 loss 与 grad norm。不处理：第 150 到 155 步 loss 约 12，之后余波到第 220 步左右。只回退到第 140 步：第 150 步再次跳到约 12。回退到第 140 步并跳过第 150 到 155 步：曲线直接接上，没有 spike](/img/in-post/training-stability-loss-spikes-spike-rollback.svg)

| step | 不处理 | 只回退 | 回退并跳过 150–155 |
|---:|---:|---:|---:|
| 149 | 0.005 | 与左列相同 | 0.005 |
| 150 | 11.894 | 11.879 | 不训练 |
| 155 | 10.239 | 9.656 | 不训练 |
| 160 | 0.039 | 0.097 | 0.005 |
| 200 | 0.016 | 0.012 | 0.003 |

Table: 三种处置的 loss（CPU 实跑，seed 0）

只回退，会在同一步再撞一次。这正是上一章重跑确认里「坏数据」的样子。

**Megatron 怎样跳过。** `--iterations-to-skip` 给一串迭代号（从 1 数）。主循环走到这一步时调 `dummy_train_step()`，只从数据迭代器取一个 global batch 丢掉，不做前向反向；`iteration`、`consumed_train_samples`、`skipped_train_samples` 照常往前走。所以后面每一步用的数据，和没跳过时完全一样。

> [!NOTE] 跳过的步里，学习率调度器没有走
>
> `opt_param_scheduler.step()` 在 `train_step()` 里面，跳过的步不经过它。调度器按样本数计步，跳过 n 步后，学习率就比数据位置晚 n 步。
>
> 下一次从 checkpoint 加载时，它会按 `consumed_train_samples` 重新对齐。跳几步可以忽略；在 warmup 或衰减段一次跳几百步，学习率会先滞后、重启后再跳一下，心里要有数。

**跳过列表可以自动生成**，由四环接成：

- **检测**：`check_for_spiky_loss` 或 `--check-for-large-grads` 发现某一步超过历史最大值的 10 倍。
- **重跑**：按[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html#五算错的卡重跑一遍分清三种原因)的机制再算一遍，区分硬件错误与可复现的结果。
- **记录**：把被拒绝的迭代号写进 `--result-rejected-tracker-filename` 指定的文件。
- **下次启动**：同一个 rank 上记过两次的迭代号自动并进跳过列表；同一个任务里多个 rank 都报了同一步，就不跳。

它只管跳过，不管回退。选哪个 checkpoint 仍由人决定。

torchtitan 和 DeepSpeed 没有跳过开关。torchtitan 可以在加载 checkpoint 之后，让数据迭代器空转 n 步。

**做得到这件事，有三个前提**：checkpoint 够密，数据顺序能精确重放（[《训练数据管线》](/training-data-pipeline-sample-to-token.html#六怎样精确恢复)），能确定异常从哪一步开始。第三条最容易忽略：优化器状态的低平台可能在几百步前就开始了，这时 100 步不够。

### 5. 回退多远，跳过多少

回退的代价是算力，跳过的代价是数据：

![第 136,999 步遇到坏 batch，值班的人在第 137,050 步动手，回退到第 136,900 步的 checkpoint，中间 150 步的算力作废。回退之后，第 136,901 到 136,998 步用同样的数据再训一遍，第 136,999 步只取数据不训练，然后接着训后面的数据](/img/in-post/training-stability-loss-spikes-rollback-cost.svg)

设 checkpoint 每 $$\tau$$ 步一次，至少回退 $$k$$ 步，发现得晚了 $$w$$ 步。能用的最近一个 checkpoint 在 spike 之前 $$k$$ 到 $$k + \tau$$ 步，一次处置作废的步数是

$$
w + k \ \text{到}\ w + k + \tau
$$

取 $$\tau = 100$$、$$k = 100$$、$$w = 50$$，是 150 到 250 步，平均 200。100 万步的任务遇到 20 次，合计 0.4%。处置本身便宜。

贵的是 $$\tau$$ 太大。按容错算出的最优间隔往往比 100 步长（[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#三多久存一次)）。以每步 5 秒、存一次的开销 30 秒为例：

| 规模 | 平均故障间隔 | 容错最优间隔 | 折成步数 |
|---|---:|---:|---:|
| 16,000 卡 | 约 3 小时 | 约 13 分钟 | 约 160 步 |
| 1,024 卡 | 约 49 小时 | 约 54 分钟 | 约 650 步 |

Table: 容错最优的 checkpoint 间隔

1024 卡按这个间隔存，回退一次平均要丢四五百步。训练还不稳的阶段，把间隔临时调到 100–200 步更划算；异步保存让多存几次的代价很小。

跳过多少，看归因有多确定：

- **查到了具体的 batch**，只跳它那几步。
- **没查到，或者怀疑优化器状态**，用 PaLM 的 200–500。这是经验值，论文没有推导。跳过的样本这一遍不会再见到，几百步对上百万步的训练可以忽略。

### 6. 改配置

成因是学习率、精度或 logit 增长时，跳过没有用，走到下一段还会来。对着成因改：

| 手段 | 对准的成因 | 代价 | Megatron Core 0.21.0 | torchtitan v0.5.0 |
|---|---|---|---|---|
| 降学习率、加长 warmup | 学习率 | 收敛变慢 | `--lr`、`--lr-warmup-iters` | `LRSchedulersContainer`：`warmup_steps` 默认 200 |
| QK-LayerNorm | logit 增长 | 每层多两个小 kernel；**要从头训** | `--qk-layernorm`、`--qk-l2-norm` | 注意力配置的 `qk_norm` |
| qk_clip | logit 增长 | 每步查一次最大 logit；中途可加 | `qk_clip_threshold` 默认 100 | 无 |
| z-loss | 输出 logit 整体漂移 | 可忽略 | 只有 MoE 路由的 `moe_z_loss_coeff` | `z_loss_weight`，默认不加 |
| weight decay 例外 | norm、bias、embedding 被压得过小 | 无，要给参数分组 | 一维参数与 bias 默认不衰减；embedding 默认**有** | 按参数名正则分组，各设 `weight_decay` |
| 精度开关改回 fp32 | bf16 | 每参数多 2–12 字节 | `--accumulate-allreduce-grads-in-fp32` 等 | `PrecisionConfig.reduce_dtype` |

Table: 六种配置手段对准的成因、代价与开关

这几种手段的原理见[《预训练：配方与训练稳定性》](/pretraining-recipe-and-training-stability.html#3-六个开关)。工程上补三点：

- **QK-LayerNorm 要在开训前决定**。它改变了模型结构，训到一半加进去，前面学到的权重就不对了。中途发现 logit 增长，用 `qk_clip`：最大 logit 超过阈值时，按比例缩小 $$W_q$$、$$W_k$$。
- **改了学习率，要确认它真的生效**。调度器状态在 checkpoint 里，恢复时可能用旧的盖掉新的。Megatron 的 `--override-opt-param-scheduler` 让命令行参数优先。恢复后第一件事是看日志里的 learning rate。
- **一次只改一样**。同时降学习率又跳数据，spike 没了也不知道是谁的功劳。

精度这一项，照着下面的清单核对：

- 主参数、Adam 的两个矩：fp32。
- 梯度累积与跨卡归约：fp32。
- 注意力 softmax、logits 进交叉熵、norm 里求方差：fp32。
- FP8 只用在矩阵乘法的输入上，首尾层保持 bf16（[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html#五处置二融合fp8编译cuda-graph)）。

> [!NOTE] fp16 还要管 loss scale
>
> fp16 的指数只有 5 位，小梯度会下溢成零，所以先把 loss 乘一个大数再反向，更新前除回来。Megatron 的 `DynamicGradScaler` 从 2 的 32 次方开始，遇到 inf 就缩小并**跳过这一步**，连续正常若干步再放大；DeepSpeed 同理。scale 要存进 checkpoint。
>
> bf16 的指数和 fp32 一样宽，不需要这一套。scale 持续下降、跳步连续增加，都是发散的前兆。

### 7. 值班卡片

1. **定形态**。loss 单步跳 10% 以上，并且 grad norm 跳到 3 倍以上，按 spike 处理。已经 NaN 或持续上升，直接到第 4 步。
2. **等 100 步**。多数瞬时 spike 会自己回落。
3. **归因**。按第四章的决策树看 max attention logit、param norm、最大 loss、grad norm 的低平台。
   - 学习率或 logit 增长：改配置，回退到异常开始之前。
   - 坏数据或优化器状态：到第 4 步。
4. **回退加跳过**。选 spike 前约 100 步的 checkpoint，跳过出事的 batch。其他参数一律不变。
5. **验证**。恢复后前 100 步的 loss 与原曲线接得上；原来的位置不再跳；样本序列只在跳过处有差别。
6. **留档**。步号、成因、回退点、跳过范围、反查到的样本。坏数据的特征加进过滤规则。

## 六、对应演练：注入一个坏 batch

这一章在 8 卡的真实任务上，把第二到五章走一遍。

### 1. 记录信号

记录器只依赖 PyTorch，每个 rank 一个文件，每步一行 JSON：

```python title="signals/logger.py（核心部分）"
class SignalLogger:
    def __init__(self, path, model, rank=0):
        self.f = open(path, "a", buffering=1)          # 行缓冲：进程被杀也不丢已写的行
        self.model, self.rank = model, rank

    @torch.no_grad()
    def log(self, step, *, loss, grad_norm, lr, consumed_samples, **extra):
        params = [p for p in self.model.parameters()]
        rec = {
            "t": time.time(), "step": step, "rank": self.rank,
            "loss": loss,                              # 本 rank 的 loss，画图时再取平均和最大
            "grad_norm": grad_norm,                    # clip_grad_norm_ 的返回值：裁剪之前
            "param_norm": torch.nn.utils.get_total_norm([p.detach() for p in params], 2.0).item(),
            "num_zeros_in_grad": sum((p.grad.numel() - torch.count_nonzero(p.grad)).item()
                                     for p in params if p.grad is not None),
            "lr": lr, "consumed_samples": consumed_samples, **extra,
        }
        self.f.write(json.dumps(rec) + "\n")
```

它要在 `zero_grad()` 之前调用。参数被 TP、FSDP 切开时，这里算出的 `param_norm` 和零的个数只是本 rank 那一片，要按第二章第 3 节的办法归约。完整版还带一个注意力模块的 hook，记最大 logit。

画图脚本 `signals/plot.py` 画四条曲线，并用一条规则标出候选：grad norm 超过前 50 步中位数的 3 倍。

> [!NOTE] 在 torchtitan 里接到哪里
>
> 裁剪和更新都在 `Optim._update()` 里。数零要在裁剪之后、更新之前，继承 `GradientClipper`、替换 `Optim.Config.gradient_clipper` 就行，不用改框架源码。
>
> 其余的值在 `MetricsProcessor.log_async()` 里都有，继承它抄一份。这时它们还是 GPU 上的张量，`.item()` 会让 CPU 等 GPU；在意这点开销，就先异步拷贝，下一步再写。

### 2. 注入，认出来，处置

| 步骤 | 做什么 | 应该看到 |
|---|---|---|
| 1 | 第 T 步把某个 rank 的 batch 换成均匀随机的 token | grad norm 在第 T 步跳，最大 loss 指向那个 rank，接近或超过 $$\ln V$$ |
| 2 | 对照：换成 8192 个相同的 token | 最大 loss **不跳**，只能看 grad norm |
| 3 | 从 T 之前的 checkpoint 重启，什么都不改 | 第 T 步再现 |
| 4 | 再重启，加 `--iterations-to-skip T` | 第 T 步没有训练，spike 消失 |
| 5 | 比较第 3、4 次的样本序列 | 正好少一个 global batch，其余相同 |

Table: 演练的五步与预期（按源码与前面的 toy 推出，没有在 8 卡上实跑）

第 1、3 步里，如果跳得不明显，说明模型还太小或训得太短，先多训一会儿再注入。第 5 步用的 `replay_check.py` 见[《训练数据管线》](/training-data-pipeline-sample-to-token.html#八对应演练杀掉再恢复样本序列要一样)。

## 七、本文小结

### 1. 要点回顾

- **先有信号，才有归因**。每步记 loss 的平均与最大、裁剪前的 grad norm、param norm、max attention logit、consumed samples。
- **平均 loss 会晚一步，也会把单个 rank 的异常摊薄**。128 个 rank 里一个是 11.2，平均只从 2.10 到 2.17。
- **全局 grad norm** 是平方和跨卡相加再开方，每个分片恰好算一次。多算一份副本，训练悄悄变慢，不报错。
- **三种形态**：瞬时的等一等，可恢复的要处理，发散的马上停。
- **五种成因**的差别在 loss 之外：学习率看 param norm 增速，logit 增长看最大 logit，坏数据看最大 loss 在哪个 rank，优化器状态看低平台，bf16 看零的个数。
- **曲线给嫌疑，重跑给结论**。每次只改一样，不能换 seed。
- **裁剪**限制大小，不管方向，优化器状态仍然被改；**跳过一步更新**没有余波，但要设连续跳过的上限。
- **回退加跳过**一次约 150–250 步，20 次合计 0.4%。真正的前提是 checkpoint 够密、数据能精确重放。
- **学习率、精度、logit 增长要改配置**，跳过治不了。QK-LayerNorm 得在开训前决定。

### 2. 本篇涉及的源码位置

| 路径 | 关键符号 |
|---|---|
| **Megatron Core 0.21.0** | |
| `megatron/core/optimizer/clip_grads.py` | `get_grad_norm_fp32`、`clip_grad_by_total_norm_fp32`、`count_zeros_fp32` |
| `megatron/core/optimizer/optimizer.py` | `_filter_grads_for_norm`、`get_grad_stats_parallel_group`、`MixedPrecisionOptimizer.step` |
| `megatron/core/optimizer/qk_clip.py` | `clip_qk`：记录最大 logit，或按阈值缩放 |
| `megatron/core/optimizer/__init__.py` | `get_standard_config_overrides`：weight decay 的例外 |
| `megatron/core/optimizer/grad_scaler.py` | `DynamicGradScaler` |
| `megatron/core/optimizer_param_scheduler.py` | `OptimizerParamScheduler` |
| `megatron/core/rerun_state_machine.py` | `is_unexpectedly_large`、`get_skipped_iterations_from_tracker_file` |
| `megatron/training/training.py` | `train`（跳过分支）、`dummy_train_step`、`training_log` |
| `megatron/training/losses.py` | `_checked_loss`：NaN、inf、spiky loss 检查 |
| **torchtitan v0.5.0** | |
| `torchtitan/distributed/utils.py` | `clip_grad_norm_`、`dist_max_tensor` |
| `torchtitan/components/optim/optim.py` | `Optim._update`：裁剪、有限性检查、更新 |
| `torchtitan/components/loss.py` | `CrossEntropyLoss`：`z_loss_weight` |
| `torchtitan/observability/metrics.py` | `MetricsProcessor.log_async` |
| **DeepSpeed 0.20.4** | |
| `deepspeed/runtime/zero/stage_1_and_2.py` | `scaled_global_norm`、`unscale_and_clip_grads`、`has_overflow` |
| **PyTorch 2.16.0** | |
| `torch/nn/utils/clip_grad.py` | `get_total_norm`、`clip_grads_with_norm_` |

Table: 本篇涉及的源码位置

### 3. 配套代码

[`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training) 里的 `10_stab_toys.py`（`bf16`、`logit`、`spike` 三个子命令）与 `10_clip_skip.py`（裁剪与跳过更新的对照）都能在 CPU 上跑。

回退加跳过要求数据位置能精确恢复，还能往前拨。一个样本号怎样变成一批 token，重启之后怎样接上，见[《训练数据管线》](/training-data-pipeline-sample-to-token.html)。

## 八、自测

1. 平均 loss 在第 T+1 步跳升，坏 batch 却在第 T 步。为什么？哪个信号在第 T 步就能看到？

   <details markdown="1"><summary>答案</summary>

   第 T 步只有一个 rank 的 loss 高，平均之后几乎看不出来；这一步的更新把参数带偏，第 T+1 步所有 rank 一起变差，平均才跳。第 T 步就能看到的是裁剪前的 grad norm 和各 rank 的最大 loss。

   </details>

2. loss 单步从 2.1 跳到 4.8，下一步回到 2.1。最可能是哪两种成因？怎么区分？

   <details markdown="1"><summary>答案</summary>

   坏 batch 或 bf16 数值问题，两者都没有前兆。先看最大 loss 是否指向某个 rank、零的个数是否异常。再从 spike 前的 checkpoint 按原数据顺序重跑，到那个 batch 时用 fp32 算：仍然异常是坏数据，恢复正常是数值问题。不能换 seed，换了就是另一批样本。

   </details>

3. 自己写的 TP 训练，loss 曲线正常但比参考实现收敛慢一点，日志里的 grad norm 略高。先查什么？

   <details markdown="1"><summary>答案</summary>

   查全局范数有没有重复计数。TP 组内复制的参数（LayerNorm、bias）和首尾 stage 共享的 embedding 应当只算一次。多算会让范数偏大、裁剪系数偏小，每步都多缩一点，没有任何报错。

   </details>

4. 裁剪已经开着，坏 batch 为什么还会留下余波？跳过更新为什么没有？

   <details markdown="1"><summary>答案</summary>

   裁剪只限制长度。错误方向的梯度仍然更新了参数，也进了 Adam 的 m 和 v，之后很多步还受影响。跳过更新时，参数、m、v 都不动，下一步和没遇到过一样。代价是这批数据白算，而且成因若是学习率，会一步接一步地跳下去，所以要设上限。

   </details>

5. max attention logit 从 40 单调升到 120，loss 还正常。要不要动？能不能现在加 QK-LayerNorm？

   <details markdown="1"><summary>答案</summary>

   要动，这是发散的前兆。QK-LayerNorm 改变模型结构，训到一半加进去，已学到的权重就不匹配了。中途用 `qk_clip` 按阈值缩小投影权重，必要时回退到 logit 开始上升之前；QK-LayerNorm 留给下一次开训。

   </details>

6. Megatron 的 `--iterations-to-skip` 跳过一步时，哪些计数往前走，哪些不走？

   <details markdown="1"><summary>答案</summary>

   `iteration`、`consumed_train_samples`、`skipped_train_samples` 都前进一个 batch，所以后面每步用的数据不变。前向、反向、优化器更新不做，学习率调度器也不走，因此学习率会滞后，到下次从 checkpoint 加载时才按 `consumed_train_samples` 对齐。

   </details>

[^q0]: 看 loss 之外的曲线。spike 之前 param norm 增速变快是学习率；max attention logit 单调升过 100 是 logit 增长；某个 rank 的最大 loss 远高于平均是坏数据；grad norm 先有一段低平台是优化器状态；都没有、但梯度里零的个数异常是 bf16 精度。本文的例子里，第 136,999 步 rank 17 的 loss 是 11.2，其余信号平稳，是坏数据。最后用重跑确认。详见[第四章](#四归因从曲线分辨是哪一种)。
[^q1]: 每步记：loss 的平均与各 rank 最大、裁剪前的 grad norm、param norm、max attention logit、梯度里零的个数、学习率、consumed samples；fp16 再加 loss scale 与跳步数。记原始值，不抽样，随 checkpoint 留档，能查到是哪个 rank。详见[第二章](#二看曲线每一步该记哪些信号)。
[^q2]: 裁剪一直开着，限制单步的大小；跳过一步更新由 grad norm 触发，挡住单个坏 batch；坏数据或优化器状态已经造成影响，用回退加跳过；学习率、精度、logit 增长要改配置，跳过没有用。详见[第五章](#五处置裁剪跳过回退改配置)。
[^q3]: PaLM 的经验是回退约 100 步，跳过 200–500 个 batch。查到了具体的坏 batch，只跳那几步；异常开始得更早，就回退得更远。每 100 步存一次 checkpoint 时，一次处置作废约 150–250 步。详见[第五章第 5 节](#5-回退多远跳过多少)。
