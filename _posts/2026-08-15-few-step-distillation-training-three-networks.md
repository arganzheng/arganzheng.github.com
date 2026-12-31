---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（08）：步数蒸馏训练——三个网络同时在卡上"
subtitle: "Training a Few-Step Student: Three Networks on the Same GPUs"
date: 2026-08-15
tags: [Multimodal, Diffusion, DiT, Video Generation, Distillation, Training, FSDP, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文引用 FastGen v0.2.0 与 FastVideo v0.2.5。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

一个训好的扩散模型生成一段视频要走 50 步，每步开 [CFG](# "tip: Classifier-Free Guidance，无分类器引导：每步再跑一次空文本的前向，按强度合成两个预测") 前向两次，合计 100 次前向。上线前常常再训一轮，教出一个只走 2–4 步、不用 CFG 的学生，生成时的前向从 100 次降到 4 次。学生怎样部署见[《少步扩散模型》](/few-step-diffusion-models-after-distillation.html)，本文讲这一轮训练本身。

它和前面几篇的训练有一处根本的不同。前面不管冻结了几个编码器，要训的主干只有一个；这里卡上有**三个一样大的主干**：冻结的教师、要训的学生，还有一个同样要训、训完就扔的 fake 网络。一次更新要让它们各跑几次，两个要训的网络更新的节奏还不一样。

贯穿全篇的例子是 Wan2.1-14B，480p、81 帧，每卡一段视频，方法是 [DMD2](# "tip: Improved Distribution Matching Distillation（Yin 等，2024）：让少步学生的输出分布去匹配教师的分布")。本文的核心问题是：

> **蒸馏一个 14B 的视频模型，学生更新一次的算力相当于普通训练的几步？[^q0] 三个 14B 的网络，8 张 80 GB 的卡放得下吗？[^q1]**

> **步数蒸馏的训练代价来自两处：学生更新一次，要先让 fake 更新四五次；每次更新里，只有一个网络做反向，其余网络陪着做前向。算力是普通训练一步的 7–11 倍，常驻显存约是两倍。**

## 一、总览

本文的主线是**先弄清为什么要三个网络，再依次算它们的算力账、显存账，最后看怎样跑稳**。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：从三个网络的分工到算力、显存、分布式执行与配置
flowchart TB
    C2["<b>为什么要三个网络（第二章）</b><br/>• 教师说真视频长什么样，fake 说学生的视频长什么样<br/>• 两者之差就是学生的梯度<br/>• fake 跟不上学生，学生就会来回摆"]
    subgraph COST["两本账"]
        direction TB
        C3["<b>算力：一次更新走几次前向（第三章）</b><br/>• 更新 fake 5F，更新学生 7F，普通一步 4F<br/>• 学生更新一次合计 27–44F，是普通一步的 7–11 倍"]
        C4["<b>显存：三个网络怎样放（第四章）</b><br/>• 8 卡每卡 66.9 GiB，放得下<br/>• 加 GAN 要 16 卡，Wan2.2 双专家要 offload"]
        C3 -- "同样的三个网络，再看占多少显存" --> C4
    end
    C5["<b>分布式执行（第五章）</b><br/>• 每个 rank 的前向次数必须相同，否则死锁<br/>• 两个优化器、两份状态都要存"]
    C6["<b>数据、配置与框架（第六章）</b><br/>• 可以只用文本，不读视频<br/>• 步数表要和推理一致<br/>• FastGen 与 FastVideo 的同名参数含义不同"]
    C2 -- "三个网络各跑几次" --> COST
    COST -- "放得下、算得动，再看多卡怎样不出错" --> C5
    C5 -- "落到一份配置" --> C6
    classDef why fill:#eceff1,stroke:#607d8b;
    classDef cost fill:#e3f2fd,stroke:#1565c0;
    classDef run fill:#fff3e0,stroke:#b45309;
    class C2 why;
    class C3,C4 cost;
    class C5,C6 run;
```

前面几篇的三个主框架里，Megatron-Bridge v0.8.0 与 torchtitan v0.5.0 都没有步数蒸馏，diffusers v0.44.0 只有 [LCM](# "tip: Latent Consistency Model：一致性蒸馏，让轨迹上相邻两点的预测给出同一个终点") 的示例脚本。所以本文换用两个专门的实现：NVIDIA 的 **FastGen** v0.2.0 与 hao-ai-lab 的 **FastVideo** v0.2.5，两家都有 Wan 14B 的 DMD2 配置。

| 量 | 取值 |
|---|---|
| 模型 | Wan2.1-T2V-14B，14.3B 参数，40 个 block，隐维度 5120 |
| 一段视频 | 480 × 832、81 帧 → latent 21 × 60 × 104 → 32,760 个 token |
| 一次前向（记作 F） | 1.68 P FLOPs，attention 占 53%；一张 H100 约 4.24 s |
| 普通训练一步 | 前向 1F + 重算 1F + 反向 2F = 4F，约 17 s |
| 并行 | [FSDP](# "tip: Fully Sharded Data Parallel，完全分片数据并行：参数、梯度、优化器状态都按卡切开，用到某层时再 all-gather 收齐。")，每卡一段视频，全量重算 |

Table: 本篇的算例

硬件与 MFU（Model FLOPs Utilization，模型算力利用率）沿用[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)：H100 SXM BF16 稠密峰值 989 TFLOPS，MFU 取 0.4。Wan2.1 是单个主干，适合算账；Wan2.2-A14B 有两个专家，差别放在第四章。全篇数字按公式估算，不是实测。

## 二、为什么要三个网络

> **教师已经知道真视频长什么样，为什么还要一个 fake 网络？为什么 fake 要比学生更新得勤？[^q2]**

### 1. 学生没有标准答案可以对

普通的扩散训练有现成的答案：拿一段真视频，加噪，让网络猜回去，用 MSE 比对。

步数蒸馏没有。学生从一团噪声直接给出一段视频，这团噪声「应该」对应哪段视频，数据集里查不到。有两条路：

- **让教师先算出答案**。教师从同一团噪声走 50 步，得到的视频当作答案。这要先生成一整套「噪声 → 视频」的配对。DMD 的第一版就需要它；DMD2 的论文估算，给 SDXL 准备 1,200 万对要约 700 个 A100 天，是它全部训练算力的 4 倍多。
- **不逐段比对，只要求整体像**。学生生成的一大批视频，放在一起看，分布和教师的一样就行。DMD2 走这条路，配对数据就不用了。

「整体像不像」也得变成梯度。做法是给学生的视频重新加一点噪，然后问两个网络同一个问题：**这段加了噪的视频，原来是什么样？**

- **教师**见过真视频，它的回答偏向真视频的样子；
- **fake** 只见过学生生成的视频，它的回答偏向学生的样子。

两个回答的差，就指出了学生该往哪边改。

| 网络 | 训不训 | 学的是什么 | 训完之后 |
|---|---|---|---|
| 教师（real score） | 冻结 | 真视频的分布 | 不再需要 |
| 学生（generator） | 训 | 几步走完全程 | **上线的就是它** |
| fake（fake score、critic） | 训 | 学生当前输出的分布 | 扔掉 |

Table: DMD2 的三个网络

三个网络结构相同，开始时都从教师的权重加载。

### 2. 梯度是两个回答的差

跟着第一个数看。学生给出 3，教师认为该是 1，fake 认为是 2.5。差是 2.5 − 1 = 1.5，除以学生与教师的平均差距 1.5，得到梯度 1，于是目标是 3 − 1 = 2。

![学生的梯度怎样算出来：两个数的例子](/img/in-post/few-step-distillation-training-three-networks-gradient-example.svg)

FastGen 里就是这几行：

```python title="fastgen/methods/common_loss.py：variational_score_distillation_loss（v0.2.0，节选）"
with torch.no_grad():
    diff_abs_mean = (gen_x0 - teacher_x0).abs().mean(dim=dims, keepdim=True)
    normalization = 1 / (diff_abs_mean + 1e-6)
    vsd_grad = (fake_score_x0 - teacher_x0) * normalization
    pseudo_target = gen_data - vsd_grad

loss = 0.5 * mse_loss(gen_data, pseudo_target, loss_scale)
```

**说明**：

- 教师和 fake 都在 `no_grad` 里算，梯度只从 `gen_data` 流进学生。所以它们**只做前向，不留激活**；
- 除以平均差距，是为了让不同噪声档位上的梯度大小相近；
- fake 与教师回答一致时，梯度是 0：学生的分布已经和教师的一样，不用再改。

### 3. 只用教师会怎样，fake 跟不上又会怎样

一个只有一个数的「视频」就能看出差别。教师的分布是平均 0、标准差 1；学生开始时平均 2、标准差 0.5，每次更新学生走一小步。

![fake 跟不跟得上，学生就稳不稳：一维小例子](/img/in-post/few-step-distillation-training-three-networks-fake-lag.svg)

- **只用教师**：每个样本都被拉向最可能的那一点。平均值对了，散布却缩到 0。换成视频，就是不同的噪声生成几乎一样的画面。减去 fake 的回答，才有一股力把挤在一起的样本推开。
- **fake 与学生一比一更新**：学生已经走远，fake 还停在学生原来的位置，推的方向是旧的。平均值从 2 冲过头到 −1.23，再摆回来。
- **fake 更新五次，学生更新一次**：fake 一直贴着学生，平稳走到教师的分布。

DMD2 的论文看到的正是第二种情形：去掉配对数据、又不让 fake 多更新，生成图的亮度来回波动，停不下来；改成 5 比 1 就稳了。这条规则叫 **[TTUR](# "tip: Two Time-scale Update Rule：两个互相依赖的网络用不同的更新频率训练")**，它也是下一章算力账的主要来源。

### 4. 可选的第四个部件：GAN 判别器

DMD2 还可以再加一个判别器，直接拿真视频来比：判别器学着分辨真视频与学生的视频，学生学着骗过它。教师本身也不完美，这一项让学生有机会超过教师。

判别器不是第四个大网络，只是几层小卷积，接在一个现成大网络的中间特征上。论文把它接在 fake 上；FastGen 接在**教师**上，14B 的配置取第 21、30、39 个 block（从 0 数）的输出。接在哪里会影响显存，见第四章。

> [!NOTE]
> **别的蒸馏方法，卡上放什么**
>
> | 方法 | 卡上的大网络 | 要训几个 |
> |---|---|---|
> | 一致性蒸馏（LCM 一类） | 教师、学生，常再加一份学生的 EMA | 1 |
> | 对抗蒸馏（LADD） | 教师（只取特征）、学生，加一个小判别器 | 1 |
> | 分布匹配（DMD2） | 教师、学生、fake，可再加小判别器 | **2** |
> | Self-Forcing | 与 DMD2 相同，学生换成自回归模型 | 2 |
>
> 表：几类步数蒸馏训练时的网络
>
> DMD2 是其中最重的一种，把它的账算清楚，其余的都是减法。

### 5. 小结

- 教师回答「真视频会是什么样」，fake 回答「学生的视频会是什么样」，两者之差是学生的梯度。
- fake 必须跟得上学生，所以它更新得更勤，通常是五比一左右。
- 三个网络一样大，其中两个要训。

## 三、一次更新走几次前向

> **更新 fake 与更新学生各要几次前向、反向？FastGen 与 FastVideo 的配置都写 5，一轮的算力为什么不同？[^q3]**

### 1. 两种更新的数据流

![两种更新各经过哪些网络](/img/in-post/few-step-distillation-training-three-networks-two-updates.svg)

**更新 fake 是 5F**：

1. 学生生成一段视频，不求梯度：1F；
2. 把它当成真数据，加噪，让 fake 猜回去。这就是普通训练的一步：前向 1F、重算 1F、反向 2F，共 4F。

**更新学生是 7F**：

1. 学生生成一段视频，这次要留激活：1F；
2. 加噪后送进 fake：1F；
3. 送进教师，带文本一次、空文本一次，按 CFG 合成：2F；
4. 反向穿过学生：重算 1F + 反向 2F = 3F。

第 3 步的 CFG 是学生将来不用开 CFG 的原因：**引导强度在训练时已经算进教师的回答里，学生直接学到了引导后的结果**。FastGen 的 Wan 配置取 5.0。

> [!NOTE]
> **FLUX.1-dev 当教师可以省 1F。**它把引导强度当成一个输入，前向一次就是引导后的结果，不用再跑空文本。FastGen 的 FLUX 配置因此不设 CFG，更新学生是 6F。

### 2. 同一个 5，两种一轮

两个框架都有一个「隔多久更新一次学生」的参数，默认都是 5：FastGen 叫 `student_update_freq`，FastVideo 叫 `generator_update_interval`。

![配置同样写 5，两个框架的一轮不一样](/img/in-post/few-step-distillation-training-three-networks-schedule.svg)

FastGen 每次迭代二选一。第 1–4 次更新 fake，第 5 次更新学生，fake 与学生是 **4 : 1**：

```python title="fastgen/methods/distribution_matching/dmd2.py：single_train_step（v0.2.0，节选）"
self._setup_grad_requirements(iteration)      # 只给这次要更新的网络开 requires_grad
inputs = self._training_inputs(data, iteration)

update_step = (
    self._student_update_step
    if iteration % self.config.student_update_freq == 0
    else self._auxiliary_update_step
)
return update_step(inputs, data)
```

FastVideo 每次迭代都更新 fake，第 5 次先更新学生、再更新 fake，是 **5 : 1**，与 DMD2 原仓库一致。它的主干是：

```python title="fastvideo/training/distillation_pipeline.py：train_one_step（v0.2.5，简化）"
if self.current_trainstep % self.generator_update_interval == 0:
    generator_pred_video = self._generator_forward(batch_gen)
    dmd_loss = self._dmd_forward(generator_pred_video, batch_gen)
    dmd_loss.backward()
    self.optimizer.step()
    self.optimizer.zero_grad(set_to_none=True)    # 学生的梯度先还掉

batch_fake, fake_score_loss = self.faker_score_forward(batch_fake)
fake_score_loss.backward()
self.fake_score_optimizer.step()
```

把一份配置从一个框架搬到另一个框架，想保持 5 : 1，FastGen 要写 6。训练步数的含义也不同，但学生更新的次数都是总迭代数除以 5：FastGen 的 14B 配置跑 6,000 次迭代，学生只更新了 1,200 次。

### 3. 学生的输入从哪来

推理时，4 步学生的第 1 步从纯噪声出发，第 2 步的输入是它自己第 1 步的输出加噪。训练时也得给它喂各步的输入，有三种办法。

**做法一：真视频加噪。**从数据集取一段视频的 latent，按学生的步数表随机挑一档加噪。

- 解决什么：不用多跑前向，更新 fake 是 5F、更新学生是 7F，就是前面算的数；
- 不解决什么：推理时第 2 步见到的是学生自己的输出，不是真视频。训练和推理的输入不一致。

**做法二：反向模拟。**从纯噪声出发，让学生自己先走几步，走到随机挑中的那一档再训练。FastVideo 开 `--simulate_generator_forward` 就是这样。

- 解决什么：训练的输入和推理的一样；而且**不再需要视频，只要文本**；
- 不解决什么：每次多跑几次前向。FastVideo 的 3 步学生固定多跑 2 次（为什么固定，见第五章），更新 fake 变成 7F，更新学生变成 9F。

**做法三：接着上次的轨迹。**这次迭代训练第 1 步，顺手把第 1 步的输出加噪存下来；下次迭代直接从它开始训练第 2 步。FastGen 把 `backward_simulation` 设成 `"staggered"` 就是这样。

- 解决什么：输入和推理一样，又不多跑前向；
- 不解决什么：存下来的状态是几次迭代之前的学生算的，稍微有点旧。另外步数和更新间隔要搭配好。

第二个限制用一张表就能看清。每格是这次迭代训练第几步，绿色是更新学生的迭代：

![接着上次的轨迹走，学生更新落在第几步](/img/in-post/few-step-distillation-training-three-networks-carry.svg)

- 学生 4 步、每 5 次更新一次：rank 0 更新时依次落在第 0、1、2、3 步，每一步都练得到；
- 学生 5 步、每 5 次更新一次：rank 0 每次更新都落在第 4 步。只有靠不同 rank 错开，才能把 5 步都覆盖到。

所以 FastGen 会检查：更新时能碰到的步号，每个 rank 只有「步数 / 最大公约数」种，卡数必须是这个**最大公约数**的整数倍，否则直接报错。5 步学生配 8 张卡，8 除不尽 5，就启动不了；把更新间隔改成 4 或 6 即可。

### 4. 一轮合计

| 配置 | 更新 fake | 更新学生 | 一轮（学生更新一次） | 相当于普通训练 |
|---|---|---|---|---|
| FastGen，不开 GAN | 5F × 4 | 7F | 27F，114 s | 6.8 步 |
| FastGen，开 GAN | 7F × 4 | 9.5F | 37.5F，159 s | 9.4 步 |
| FastVideo，真视频加噪 | 5F × 5 | 7F | 32F，136 s | 8 步 |
| FastVideo，3 步反向模拟 | 7F × 5 | 9F | 44F，186 s | 11 步 |

Table: 学生更新一次的算力（480p 81 帧，每卡一段视频）

开 GAN 多出来的部分：更新 fake 时，判别器要看真、假两段视频在教师里的特征，多 2F；更新学生时，梯度要**穿过冻结的教师**回到学生，教师要重算一遍并求输入的梯度，多约 2.5F。冻结的网络只要在梯度的路上，就不再便宜，这一点和[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)里讲的一致。

单次更新贵 7–11 倍，总量却不大，因为学生只需要更新一千来次。按上表，FastGen 的 14B 配置（开 GAN）1,200 轮约 53 小时。

> [!NOTE]
> **与公开的训练时间对一下。**FastVideo 的文档给出一次 14B 蒸馏：61 帧 448 × 832，64 张 H200，每 4 张卡用序列并行合训一段视频，梯度累积 4 次，3,000 步约 52 小时，折合每步 62 秒。按本文的公式，用 MFU 0.4、不计它的稀疏 attention，每步约 16 秒。公开数字是估算的将近 4 倍。文档没有拆分时间，差在哪里无从判断。本文的秒数宜当下限用，**各种配置之间的倍数更可靠**。

### 5. 小结

- 更新 fake 5F，更新学生 7F，普通训练一步 4F。
- 学生更新一次合计 27–44F，大头是 fake 的四五次更新。
- 反向模拟让训练不再需要视频，代价是多几次前向；接着上次的轨迹可以省掉它们。

## 四、显存：三个网络怎样放

> **DMD 比普通训练多占哪几块显存？为什么加一个很小的判别器，8 张卡就放不下了？[^q4]**

### 1. 逐项相加

按[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)的办法，把一张卡上的东西一项项列出来。FSDP 分到 8 张卡，权重用 fp32 存、bf16 算：

| 项 | 每参数字节 | 整份 | 每卡（8 卡） | 说明 |
|---|---|---|---|---|
| 教师 | 2 | 28.6 GB | 3.3 GiB | 冻结，只存 bf16 |
| 学生的权重与 Adam 状态 | 12 | 171.6 GB | 20.0 GiB | fp32 权重 4 + 两份状态 8 |
| fake 的权重与 Adam 状态 | 12 | 171.6 GB | 20.0 GiB | 与学生一样 |
| 梯度 | 4 | 57.2 GB | 6.7 GiB | **同一时刻只有一个网络有** |
| 激活 | — | — | 17.0 GiB | 40 个 block 的输入 12.5 + 展开一个 block 4.5 |
| 合计 | | | **66.9 GiB** | 80 GB 的卡是 74.5 GiB |

Table: DMD 训练的每卡显存（8 卡 FSDP，480p 81 帧，全量重算）

比普通训练的 43.6 GiB 多 23.3 GiB，几乎全是 fake 的权重与优化器状态。**真正占地方的不是冻结的教师，而是那个训完就扔的 fake。**

有两项没有翻倍：

- **梯度**：两个网络轮流更新。前面 FastVideo 的代码里，学生更新完立刻 `zero_grad(set_to_none=True)`，把梯度的显存还掉，再去算 fake 的；
- **激活**：不管更新谁，都只有一个网络要反向，其余的在 `no_grad` 里跑，算完就放掉。

逐项相加略偏高：反向是从后往前走的，梯度一层层长出来的同时，激活也在一层层放掉。

![每卡显存：DMD 比普通训练多了什么](/img/in-post/few-step-distillation-training-three-networks-memory.svg)

### 2. 判别器很小，它要的激活不小

加上 GAN，每卡要 79.4 GiB，8 张 80 GB 的卡放不下。判别器自己只有几层卷积，多出来的 12.5 GiB 在教师身上。

更新学生时，GAN 的 loss 接在教师的中间特征上，梯度要从那里穿过教师，才能回到学生。于是教师的前向不能再放在 `no_grad` 里，它的 40 个 block 的输入也得留着：

```text
不开 GAN：噪声 → 学生（留激活）→ 加噪 → 教师（no_grad）→ 差值当梯度
开 GAN  ：噪声 → 学生（留激活）→ 加噪 → 教师（留激活）→ 判别器 → loss
```

办法是换更多的卡。分到 16 张卡，常驻的部分减半，合计 54.5 GiB。激活不随 FSDP 的卡数变，要减它得用[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)讲的 context parallel，把一段视频的 token 分给几张卡。FastVideo 的 14B 脚本就是这样：64 张卡，每 4 张合训一段视频，权重每 8 张分一份。

### 3. Wan2.2：三个网络变六个

Wan2.2-A14B 有两个 14B 的专家，一个管高噪声段，一个管低噪声段。教师、学生、fake 各有两个专家，一共六个 14B 的网络。8 张卡每卡要 116.9 GiB。

FastGen 给它的配置多了一行 `fsdp_cpu_offload = True`：权重、梯度、优化器状态平时都放在 CPU 内存里，用到哪个 block 再搬上来。

- **搬运不慢**：每张卡一次前向搬自己那 1/8，约 3.6 GB，按 PCIe 50 GB/s 是 0.07 秒，而前向要算 4.24 秒；
- **代价在内存**：每卡约 100 GiB 的常驻部分都压到主机上，8 张卡要约 800 GiB；优化器那一步也改在 CPU 上算。

### 4. 几个还能省的地方

| 做法 | 解决什么 | 不解决什么 |
|---|---|---|
| 教师存 bf16 | 教师从 4 字节降到 2 字节，8 卡每卡省 3.3 GiB | 学生与 fake 仍要 fp32 权重 |
| 文本预先编码 | umT5 不用上卡，不分片时每卡省 10.6 GiB | 文本集要固定 |
| 学生用 LoRA，教师共用底座 | 教师不占显存；学生只有 LoRA 的优化器状态 | fake 仍是完整的一份 |
| fake 用小一号的模型 | 直接减掉最大的一块 | 要另找一个预训练好的小模型；它描述学生的能力变弱 |

Table: 减少显存的几种做法

**说明**：

- 教师的精度要看框架怎样加载。FastGen 的冻结网络按计算精度存，是 bf16；FastVideo 的三个网络走同一个加载函数，精度都取自 `--dit_precision`，14B 脚本写的是 `fp32`，教师也就按 fp32 存；
- FastGen 的 LoRA 学生让教师直接用学生的底座，算教师时临时关掉 LoRA，本身不占一份权重。但 v0.2.0 里它**不能和 FSDP 一起用**，启动时会报错，所以 14B 用不上；
- FastVideo 用 `--real_score_model_path` 与 `--fake_score_model_path` 分别指定教师和 fake，教师可以比学生大。

> [!WARNING]
> **EMA 也要算进去。**给学生留一份 fp32 的 [EMA](# "tip: Exponential Moving Average，指数移动平均：另存一份参数，每步向训练权重靠近一点")，8 卡时每卡再加 6.7 GiB，不开 GAN 的 66.9 变成 73.6 GiB，80 GB 的卡就满了。

### 5. 小结

- 8 卡每卡 66.9 GiB，比普通训练多一份 fake（20.0 GiB）和一份冻结的教师（3.3 GiB）。
- 梯度和激活不翻倍，因为每次只有一个网络做反向。
- 开 GAN 后梯度要穿过教师，教师也得留激活，多 12.5 GiB。

## 五、多卡上怎样不出错

> **为什么每个 rank 随机挑的步不同，会让 FSDP 卡死？恢复训练时要存哪些东西？[^q5]**

### 1. 每个 rank 的前向次数必须相同

FSDP 的每个 block 在前向之前都要 all-gather，所有 rank 一起参加，把分片的权重拼成整份。少一个 rank 参加，其余的就一直等。

普通训练每步都是一次前向，天然对齐。反向模拟不是：每个 rank 随机挑一档，挑到第 0 步的不用先跑，挑到第 2 步的要先让学生跑两次。

```text
rank 0 挑到第 0 步：                         学生（训练）
rank 1 挑到第 2 步：学生（先跑）→ 学生（先跑）→ 学生（训练）
                    ↑ rank 1 在这里等 rank 0 一起 all-gather
```

两个框架都用多跑来补齐，跑出来用不上的结果就丢掉：

- FastVideo 不管挑到第几步，都把前面的 K − 1 步全跑完，再取出要的那一份。所以第三章按固定多 2 次算；
- FastGen 的 `"default"` 模式先问一遍所有 rank，取其中最大的次数，大家都跑这么多次。源码注释写的就是 `Keep FSDP collectives aligned by walking the same prefix on every rank`。

Wan2.2 的两个专家有同样的问题。这张卡的样本落在高噪声段，那张卡的落在低噪声段，该调用的专家不同。FastGen 让每个 rank 都按同样的顺序调用两个专家，没有样本的专家就喂一个空 batch，只为了凑齐 all-gather。

### 2. 只做前向的网络，用完要收回权重

FSDP2 对每个 block 是用完就把拼好的权重还掉，但最外层的那一组（不属于任何 block 的参数）前向之后会留着，等反向时再用，反向结束才还。

普通训练里没有问题。蒸馏时，教师和更新 fake 时的学生都没有反向，这一组就一直留在卡上。FastGen 因此在每次迭代结束时，把所有网络统一收一遍：

```python title="fastgen/trainer.py：Trainer.run（v0.2.0，节选）"
# Not every root forwarded during a training step participates in backward. In
# particular, auxiliary updates may run a frozen student under no_grad. Establish
# sharded callback inputs once at this phase boundary.
model.reshard_fsdp_modules()
```

自己写这类循环时，还要确认**每个 block 都单独包成一组 FSDP**。整个网络只包一组的话，留在卡上的就是完整的 26.6 GiB。

### 3. checkpoint 要存两套状态

恢复训练时，学生和 fake 的权重、优化器、学习率计划都要在。14.3B 参数各 12 字节，两套合计 343 GB，是普通训练 172 GB 的两倍。教师是冻结的，每次从原始权重加载，不用存。

**只存学生是不够的。**fake 描述的是学生此刻的分布。恢复时如果从教师的权重重新加载 fake，它就和已经走远的学生脱节了，等于回到第二章「fake 跟不上」的情形，要先空训一段 fake 才能接着更新学生。

接着上次轨迹的中间状态则不用存。FastGen 明确不存它，恢复后从新的噪声开始，按迭代号算出该从第几步接上。

### 4. 小结

- 各 rank 的前向次数、调用专家的顺序都要相同，框架用多跑或空 batch 来补齐。
- 只做前向的 FSDP 网络，要手动收回最外层的权重。
- checkpoint 存学生与 fake 两套，教师不存。

## 六、数据、步数表与框架

> **做一次步数蒸馏需要准备什么数据？步数表为什么要和推理一致？怎样看训练有没有走偏？[^q6]**

### 1. 准备哪些数据

| 配置 | 视频 latent | 文本嵌入 |
|---|---|---|
| 真视频加噪 | 要 | 要 |
| 反向模拟，不开 GAN | **不要** | 要 |
| 反向模拟，开 GAN | 要（给判别器当真样本） | 要 |

Table: 三种配置要准备的数据

只用文本时，[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)里最重的解码、编码、存 latent 都省了。一条文本嵌入 512 × 4096 个 bf16，约 4 MB，还可以按需现算。数据供给在这里不再是瓶颈，GPU 上的 27–44F 才是。

「真视频」也常常是教师自己生成的：FastVideo 公开的 Wan-Syn 数据集是 60 万段合成视频的 latent，FastGen 的 Wan 1.3B 结果用的是 Wan2.1-14B 生成的视频。

### 2. 步数表是训练与推理的合同

学生只在训练时见过的几档噪声上可靠。FastVideo 的 14B 脚本写 `--dmd_denoising_steps '1000,757,522'`，推理就得走这三档；[《少步扩散模型》](/few-step-diffusion-models-after-distillation.html)里 SGLang 部署 FastWan 时，用的正是这三个数。

发布学生时，这几样要跟权重一起给出去：

- 步数表，以及它是时间步平移之前还是之后的数。FastVideo 有一个 `--warp_denoising_step` 开关：默认关，表里的数直接当时间步用；打开就先按平移换算一遍。推理端弄反，每一档的噪声都会对不上；
- 每步之间怎样走：重新加噪（`sde`），还是沿着轨迹走（`ode`）。FastGen 用 `student_sample_type` 选，14B 配置用的是 `ode`；
- 不开 CFG。

> [!WARNING]
> **CFG 强度的两种写法。**FastVideo 的 `real_score_guidance_scale` 按 `x_cond + w · (x_cond − x_uncond)` 算，比常用的写法小 1：默认的 3.5 等于常说的 4.5。从论文或别的框架搬数字时要减 1。

### 3. 学生换成自回归模型

要边生成边播放的视频模型，学生是自回归的：一次生成几帧，后面的帧看着前面的帧（推理侧见[《自回归视频》](/autoregressive-video-generation-kv-cache-and-sessions.html)）。训练它的 Self-Forcing 方法沿用 DMD2 的三个网络，只换掉「学生生成一段视频」这一步。

以 21 帧 latent、每块 3 帧、4 步学生为例：

1. 一共 7 块，逐块生成，每块随机挑一步停下来，平均走 2.5 步；
2. 每块生成完，再跑一次前向，把它写进 KV cache，最后一块不用写，共 6 次；
3. 合计 7 × 2.5 + 6 = 23.5 次单块前向，处理的 token 相当于整段视频的 3.4 次前向；
4. 只有每块停下来的那一步留激活，合起来仍是一整段视频，和第四章的 12.5 GiB 一样多。

**说明**：

- 教师和 fake 仍然是一次看完整段视频的双向模型，它们的账不变；
- 逐块生成把学生的 1 次前向变成约 3.4 次，每轮五次更新都要多付一遍；
- 各块停在第几步，要由一个 rank 抽好再广播出去，理由就是第五章的前向次数对齐。

### 4. 怎样看训练有没有走偏

学生的 loss 看不出好坏。它的梯度除以过平均差距，数值大小没有绝对的含义；fake 的 loss 是对着一直在变的学生算的，也不会单调下降。

能看的是生成的视频，而这件事现在很便宜：学生一段视频只要 4 次前向，是教师 100 次的 1/25。[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)里嫌贵的「训练卡上同步生成」，在这里可以经常做。FastVideo 的 1.3B 配置每 50 步就用 4 步采样验证一次。

| 看到的现象 | 可能的原因 | 先试什么 |
|---|---|---|
| 不同噪声生成的画面越来越像 | 教师的拉力没有被 fake 抵消 | 查 fake 有没有在更新、学习率是不是太小 |
| 亮度、颜色在几十步之内来回摆 | fake 跟不上学生 | 加大更新间隔，或调低学生的学习率 |
| 第 1 步的结果好，走完 4 步反而差 | 训练时的输入与推理不一致 | 真视频加噪换成反向模拟；核对步数表 |
| 启动后卡在 all-gather | 各 rank 的前向次数不同 | 查随机挑步的地方有没有补齐 |

Table: 步数蒸馏的常见现象

### 5. FastGen 与 FastVideo 怎么选

| | FastGen v0.2.0 | FastVideo v0.2.5 |
|---|---|---|
| 方法 | DMD2、LADD、f-distill、CausVid、Self-Forcing，以及一致性、MeanFlow 等 | DMD2、Self-Forcing、因果一致性蒸馏、PDD 等 |
| 主要模型 | EDM、SDXL、FLUX、Qwen-Image、Wan、LTX-2 | Wan、Kandinsky 5、MiniMax-H3 等视频模型 |
| fake 与学生的更新比（默认） | 4 : 1 | 5 : 1 |
| 并行 | DDP、FSDP2（可设分片组大小） | FSDP2 + 序列并行 |
| GAN | 有，默认开 | 上面这条 DMD2 管线没有 |
| 稀疏 attention | — | 可以边蒸馏边训稀疏 attention（VSA） |
| 适合 | 比较不同的蒸馏方法；图像模型 | 长视频、一段视频要多卡合训；训完直接用它部署 |

Table: 两个蒸馏框架的对照

> [!NOTE]
> **FastVideo 有新旧两套训练代码，显存不一样。**本文引用的 `fastvideo/training/` 是旧的那套，14B 的脚本用它；新的 `fastvideo/train/` 改成 YAML 配置，把模型和方法拆开。两套的更新比相同，顺序不同：
>
> - 旧的更新完学生、还掉梯度，再算 fake；
> - 新的在更新学生的那次迭代里，先把学生和 fake 的前向都做完，再依次反向，最后两个优化器一起走一步。两份激活同时留着（按第四章的算例多 12.5 GiB），两份梯度也同时在。
>
> 换到新代码时，第四章「梯度和激活不翻倍」这一条就不成立了，要重新算一遍。

### 6. 小结

- 反向模拟加不开 GAN，就只需要文本。
- 步数表、步间走法、不开 CFG，三样跟着权重一起发布。
- loss 看不出好坏，要经常用学生生成几段视频来看。

## 七、本文小结

1. **三个网络各有分工**：教师说真视频什么样，fake 说学生的视频什么样，差值是学生的梯度。只用教师，学生的输出会挤到一点；fake 跟不上，学生会来回摆。
2. **算力**：更新 fake 5F，更新学生 7F，普通一步 4F。学生更新一次合计 27–44F，是普通训练的 7–11 步。
3. **同一个 5 有两种含义**：FastGen 是 4 : 1，FastVideo 是 5 : 1。
4. **显存**：8 卡每卡 66.9 GiB，比普通训练多 23.3 GiB，主要是 fake 的权重与优化器状态。开 GAN 要 16 卡，Wan2.2 的六个网络要 CPU offload。
5. **多卡执行**：各 rank 的前向次数要补齐；只做前向的网络要手动收回权重；checkpoint 存学生与 fake 两套。
6. **发布**：步数表是训练与推理的合同，要跟着权重一起给。

**配套代码**：在 [ai-learning-labs](https://github.com/arganzheng/ai-learning-labs) 的 `multimodal-training-infra/` 里。`distillation_ledger.py` 重算本文的全部数字，只用 Python 标准库。可以试这几处改动：

1. 把 `N` 换成 720p 81 帧的 75,600 个 token：每卡激活变成多少？8 张卡还放得下吗？
2. 把 `toy` 的 `rho` 从 0.1 改成 0.5（fake 学得更快）：一比一更新还摆不摆？
3. 把 `carry` 的步数改成 2、间隔改成 4：rank 0 更新学生时，有没有哪一步永远轮不到？

## 八、自测

1. DMD2 里教师是冻结的，为什么还要再训一个 fake？

   <details markdown="1">
   <summary>答案</summary>
   教师只会把每个样本拉向真视频最可能的样子，单独用它，学生的输出会挤到一起，散布缩到 0。fake 描述学生当前的分布，减去它的回答，挤在一起的样本才会被推开；两个回答一致时梯度为 0，学生的分布就和教师的一样了。详见[第二章](#二为什么要三个网络)。
   </details>

2. 更新一次学生，哪些网络做前向、哪些做反向？一共几 F？

   <details markdown="1">
   <summary>答案</summary>
   学生前向 1F，fake 前向 1F，教师前向 2F（带文本、空文本各一次），再反向穿过学生（重算 1F + 反向 2F），共 7F。不开 GAN 时，教师和 fake 都在 `no_grad` 里。详见[第三章](#三一次更新走几次前向)。
   </details>

3. 一份 FastVideo 的配置写 `generator_update_interval=5`，搬到 FastGen 想保持同样的更新比，`student_update_freq` 写多少？一轮多少 F（不开 GAN、真视频加噪）？

   <details markdown="1">
   <summary>答案</summary>
   写 6。FastGen 的 N 是 N − 1 次 fake 加 1 次学生，6 才是 5 : 1。一轮 5 × 5F + 7F = 32F。详见[第三章](#2-同一个-5两种一轮)。
   </details>

4. 用 FastGen 的 `"staggered"` 模式训一个 5 步学生，8 张卡，`student_update_freq=5`，会怎样？

   <details markdown="1">
   <summary>答案</summary>
   启动时报错。步数 5 与间隔 5 的最大公约数是 5，每个 rank 更新时永远落在同一步，要靠 rank 错开来覆盖 5 步，卡数须是 5 的倍数，8 不是。把间隔改成 4 或 6，最大公约数是 1，任意卡数都行。详见[第三章](#3-学生的输入从哪来)。
   </details>

5. DMD 有两个要训的网络，为什么梯度的显存没有翻倍？

   <details markdown="1">
   <summary>答案</summary>
   两个网络轮流更新，一个更新完就把梯度清成 `None`，显存还掉，再算另一个的。翻倍的是权重与 Adam 状态，它们一直要在。详见[第四章](#四显存三个网络怎样放)。
   </details>

6. 判别器只有几层卷积，为什么开 GAN 后每卡多 12.5 GiB？

   <details markdown="1">
   <summary>答案</summary>
   GAN 的 loss 接在教师的中间特征上，梯度要穿过教师才能回到学生，教师的前向就不能放在 `no_grad` 里，40 个 block 的输入都要留着：32,760 × 5,120 × 2 字节 × 40 ≈ 12.5 GiB。详见[第四章](#2-判别器很小它要的激活不小)。
   </details>

7. 训练中断，恢复时只有学生的 checkpoint，fake 从教师重新加载，会出什么问题？

   <details markdown="1">
   <summary>答案</summary>
   fake 要描述学生此刻的分布，从教师重新加载就和学生脱节，给出的梯度方向是错的，学生会摆动。应当把 fake 的权重和优化器一起存；已经丢了，就先只更新 fake，等它跟上再更新学生。详见[第五章](#3-checkpoint-要存两套状态)。
   </details>

[^q0]: 记一次前向为 F（Wan2.1-14B、480p 81 帧时 1.68 P FLOPs，一张 H100 按 MFU 0.4 约 4.24 s），普通训练一步带全量重算是 4F。更新一次 fake 要学生生成一段视频（1F）加 fake 的一步训练（4F）= 5F；更新一次学生要学生 1F、fake 1F、教师带 CFG 2F、反向穿过学生 3F = 7F。学生每更新一次，fake 要更新四五次：FastGen 一轮 4 × 5F + 7F = 27F，FastVideo 5 × 5F + 7F = 32F，加上 3 步反向模拟是 44F，相当于普通训练的 7–11 步。总量不大，因为学生只更新一千来次。以上按公式估算。详见[第三章](#三一次更新走几次前向)。
[^q1]: 不开 GAN 放得下。FSDP 分到 8 张卡，每卡：教师 bf16 3.3 GiB，学生与 fake 的 fp32 权重加 Adam 状态各 20.0 GiB，梯度 6.7 GiB（两个网络轮流更新，同一时刻只有一份），激活 17.0 GiB（全量重算，只有一个网络留激活），合计 66.9 GiB，卡是 74.5 GiB。前提是文本预先编码、不留 EMA；加一份 fp32 EMA 就到 73.6 GiB。开 GAN 后教师也要留激活，79.4 GiB，要换 16 张卡（54.5 GiB）。Wan2.2 有两个专家，三个网络变六个，116.9 GiB，FastGen 的配置用 CPU offload。详见[第四章](#四显存三个网络怎样放)。
[^q2]: 学生从噪声直接给出视频，没有标准答案可以对，只能要求整体分布和教师一样。教师的回答指向真视频最可能的样子，单独用它，所有样本都挤向一点，多样性没了；fake 只见过学生的视频，它的回答描述学生现在的样子，两者之差才是「该往哪边改」，相等时梯度为 0。fake 描述的是一直在变的学生，更新慢了，给的方向就是旧的，学生会冲过头再摆回来。所以 DMD2 让 fake 更新五次、学生更新一次。详见[第二章](#二为什么要三个网络)。
[^q3]: 更新 fake：学生不求梯度地前向 1F，fake 前向 1F、重算 1F、反向 2F，共 5F，教师不参加。更新学生：学生前向 1F，fake 前向 1F，教师前向 2F，反向穿过学生 3F，共 7F。FastGen 的 `student_update_freq=5` 是每次迭代二选一，4 次 fake、1 次学生，一轮 27F；FastVideo 的 `generator_update_interval=5` 是每次迭代都更新 fake，第 5 次再加学生，5 次 fake、1 次学生，一轮 32F。用反向模拟时，学生每次生成前要先自己走几步，3 步学生每次更新多 2F，一轮 44F。详见[第三章](#三一次更新走几次前向)。
[^q4]: 多两块：fake 的 fp32 权重与 Adam 状态（8 卡每卡 20.0 GiB）和冻结的教师（bf16，3.3 GiB）。梯度与激活不翻倍，因为每次只有一个网络做反向。判别器本身很小，但它的 loss 接在教师的中间特征上，梯度要穿过教师回到学生，教师的前向就要留下 40 个 block 的输入，多 12.5 GiB，每卡从 66.9 变成 79.4 GiB，超过 74.5。加到 16 张卡，常驻部分减半，是 54.5 GiB。详见[第四章](#2-判别器很小它要的激活不小)。
[^q5]: FSDP 的每个 block 在前向之前要所有 rank 一起 all-gather。反向模拟时，各 rank 随机挑的步不同，要先跑的前向次数就不同，跑得多的 rank 会等一个永远不来的 all-gather。FastVideo 固定把前面 K − 1 步都跑完；FastGen 取各 rank 的最大次数，大家跑一样多；Wan2.2 的两个专家则每个 rank 都按同样顺序调用，没有样本就喂空 batch。恢复训练要存学生与 fake 两套权重、优化器和学习率计划，共约 343 GB；教师不用存，接着上次轨迹的中间状态也不用存。详见[第五章](#五多卡上怎样不出错)。
[^q6]: 文本嵌入总是要的；视频 latent 只在「真视频加噪」或开 GAN 时才要，反向模拟加不开 GAN 只需要文本。学生只在训练时见过的几档噪声上可靠，推理必须走同一张步数表（FastVideo 的 14B 是 1000、757、522），步间走法和不开 CFG 也要一致。loss 看不出好坏：学生的梯度做过归一化，fake 的 loss 对着一直在变的目标算；要经常用学生生成几段视频来看，一段只要 4 次前向。画面越来越像、亮度来回摆，都先查 fake 有没有跟上。详见[第六章](#六数据步数表与框架)。
