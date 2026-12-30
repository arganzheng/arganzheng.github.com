---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（04）：跨步冗余——TeaCache、First-Block Cache 一族的缓存与跳步"
subtitle: "Temporal Redundancy Across Denoising Steps: TeaCache, First-Block Cache and Friends"
tags: [Diffusion, DiT, Inference, TeaCache, Cache-DiT, AI, AI-Infra]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 SGLang v0.5.19（2026-09-03）发布于本文日期之后。

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的账里有一个乘数 $$T$$——28 步、50 步——每一步都是对整张 latent 的一次完整前向。[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)把每步的 $$\eta$$ 推高；这一篇问的是：**这 28 步真的都要算吗？** 扩散采样沿一条平滑的轨迹走，相邻两步网络的输出常常只差百分之几；如果能在算之前就知道"这一步的输出和上一步差不多"，就可以直接拿上一步的结果，把一步的 74 TFLOPs 变成几乎为零。这是扩散推理特有的第一类冗余——**时间冗余**（temporal redundancy，这里的"时间"指去噪步而不是视频帧），LLM decode 里没有对应物：每个新 token 都是新的，没有"和上一步差不多"可言。

从 2023 年的 DeepCache 到 2025 年的 Cache-DiT，这一族方法的结构完全相同：**一个便宜的信号预测这一步的输出变化有多大，一个阈值决定算还是复用，一份缓存保存上一次全算的结果**。它们的差别在信号是什么、缓存的是哪一层、复用是原样还是外推。本文把这一族放在同一张账上看：命中率怎样变成加速比、质量代价怎样度量、它与 CFG / 序列并行 / 少步蒸馏各怎样交互。

本篇要回答的核心问题是：

> **FLUX 28 步，TeaCache 阈值取 0.4：命中多少步、端到端加速多少？[^q0] 对原图的 PSNR 掉到多少、哪些地方先坏？[^q1] 同样的方法为什么在 FLUX.1-schnell 的 4 步上一步都省不下来？[^q2]**

## 一、总览

本篇先讲冗余从哪来（第二章）；再看利用它的这一族方法：谱系（第三章），以及它们决定算还是复用的三种信号（第四章）；然后算这个决定的收益与代价：命中率怎样变成加速比（第五章），质量掉多少（第六章）；最后是它与 CFG、序列并行、offload、少步蒸馏的交互（第七章），和四个实现共同的 hook 结构（第八章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从相邻步为什么相似出发，看方法与信号，再算收益与代价，最后是与其他优化的交互和 hook 实现
flowchart TB
    C2["<b>为什么相邻步相似（第二章）</b><br/>• 采样轨迹是平滑的<br/>• 中段变化小，首末变化大<br/>• 视频更相似"]
    subgraph GM["方法（第三、四章）"]
        direction TB
        C3["<b>谱系（第三章）</b><br/>• DeepCache → TeaCache → FBCache → Cache-DiT<br/>• 信号、缓存、复用方式的四个演化方向"]
        C4["<b>三种信号（第四章）</b><br/>• TeaCache：调制后的输入<br/>• FBCache / DBCache：先算一点<br/>• MagCache：离线校准"]
        C3 -->|"各家的差别先在信号上"| C4
    end
    subgraph GC["收益与代价（第五、六章）"]
        direction TB
        C5["<b>命中率 → 加速比（第五章）</b><br/>• 账：$$T \to T_\text{full} + T_\text{hit}\,\epsilon$$<br/>• 阈值扫描曲线，上限约 2×"]
        C6["<b>质量代价（第六章）</b><br/>• 对基线图的 PSNR / LPIPS<br/>• 伪影的形态，阈值怎么定"]
        C5 -->|"省下的步换来多少误差"| C6
    end
    C7["<b>交互（第七章）</b><br/>• CFG 两份状态，序列并行决策一致<br/>• 与 layerwise offload、少步蒸馏"]
    C8["<b>实现：全是 hook（第八章）</b><br/>• hook 的结构与状态管理<br/>• 四个实现的对照"]
    C2 -->|"怎样在算之前知道这一步差不多"| C3
    C4 -->|"信号过阈值的步数决定收益"| C5
    C6 -->|"放进有 CFG、多卡、offload 的真实配置"| C7
    C7 -->|"状态放在哪一层"| C8
    classDef gm fill:#e3f2fd,stroke:#1565c0;
    classDef gc fill:#e8f5e9,stroke:#2e7d32;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class C3,C4 gm;
    class C5,C6 gc;
    class C2,C7,C8 other;
```

**说明**：

- **为什么相邻步相似**：rectified flow 把轨迹训练得尽量直，相邻步输出的相对差在中段只有 5–10%（[第二章](#二为什么相邻步相似)）。
- **谱系**：从 2023 年的 DeepCache 到 2025 年的 Cache-DiT，结构相同：一个便宜的信号、一个阈值、一份缓存（[第三章](#三谱系)）。
- **三种信号**：信号的成本分别是零、一个 block、零，差别在准不准、要不要离线校准（[第四章](#四三种信号)）。
- **命中率 → 加速比**：加速比约等于 $$T / T_\text{full}$$，首末几步必须全算，所以上限在 2× 左右；核心问题第一问的答案在这里（[第五章](#五命中率--加速比)）。
- **质量代价**：细节与文字先坏，阈值按模型 × 分辨率 × 步数扫曲线来定；核心问题第二问的答案在这里（[第六章](#六质量代价)）。
- **交互**：缓存状态出错的两种方式都在这里：CFG 两支共用一份、多卡各自判断；与少步蒸馏互斥是核心问题第三问的答案（[第七章](#七交互)）。
- **实现**：不改模型代码，在 transformer 的 forward 外面包一层（[第八章](#八实现全是-hook)）。

### 1. 哪一步可以不算：一个决策、一份缓存

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：跨步缓存的一个决策、一份缓存：算一个便宜的信号，过阈值或强制全算的步全算并更新残差，否则复用缓存残差
flowchart TB
    IN["第 t 步输入 $$x_t, t, c$$"] --> SIG["<b>信号：算一个便宜的量</b><br/>• TeaCache：调制后输入的相对 L1 差<br/>• FBCache：第 1 个 block 的残差相对差<br/>• MagCache：残差幅度比（离线校准）"]
    SIG --> ACC["<b>累积（FBCache 不累积）</b><br/>TeaCache 另按多项式重标"]
    ACC --> DEC{"TeaCache：累积差 ≥ 阈值
FBCache / MagCache：> 阈值
或强制全算的步？"}
    DEC -- "是：全算" --> FULL["<b>全算</b><br/>• 跑完 57 个 block<br/>• 输出 = 输入 + 残差<br/>• <b>更新缓存：残差</b>"]
    DEC -- "否：复用" --> HIT["<b>复用</b><br/>• 输出 = 输入 + <b>缓存的残差</b>（TaylorSeer：+ 一阶外推）<br/>• 成本 ≈ 0（FBCache：1 个 block）"]
    FULL --> OUT["$$\epsilon$$ / v 预测 → 采样器 → $$x_{t-1}$$"]
    HIT --> OUT

    classDef sig fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef full fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    classDef hit fill:#eefaf0,stroke:#4d9a5c,color:#222
    class SIG,ACC sig
    class FULL full
    class HIT hit
```

FLUX.1-dev 1024² 28 步，H100（[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) compile 后基线 154 ms / 步）：

| 方法 | 参数 | 全算步数 | 命中步数 | 每命中步成本 | 端到端 | 加速 | 对基线 PSNR |
|---|---|---|---|---|---|---|---|
| 无 | — | 28 | 0 | — | 4.30 s | 1× | — |
| TeaCache | 阈值 0.25 | ~19 | ~9 | ~0 | ~2.9 s | ~1.5× | ~33 dB |
| ^^ | 阈值 **0.4** | **~16** | **~12** | ~0 | **~2.4 s** | **~1.8×** | **~30 dB** |
| ^^ | 阈值 0.6 | ~14 | ~14 | ~0 | ~2.15 s | ~2.0× | ~27 dB |
| FBCache | 阈值 0.08 | ~17 | ~11 | 1/57 步 | ~2.65 s | ~1.6× | ~31 dB |
| Cache-DiT DBCache | $$F_n = 1, B_n = 0$$，阈值 0.24 | ~16 | ~12 | 1/57 步 | ~2.45 s | ~1.75× | ~30 dB |
| Cache-DiT + TaylorSeer | 同上 + 一阶外推 | ~14 | ~14 | 1/57 步 + 外推 | ~2.2 s | ~2.0× | ~30 dB |

Table: FLUX 各跨步缓存方法的加速与质量

（加速比与阈值来自 TeaCache 仓库对 FLUX 的推荐档位——0.25 / 0.4 / 0.6 对应约 1.5 / 1.8 / 2.0×——与 diffusers / vLLM-Omni 文档给出的 1.5–2× 区间；PSNR 是这一族在 FLUX 上的典型值，具体数字随 prompt 与 seed 变。）

**结论**：

- **这一族的收益上限是 2× 左右**，因为：首末几步必须全算（构图与细节的决定期，变化大）；连续跳太多步误差累积；加速比 $$= T / T_\text{full}$$，从 28 步跳到 14 步就是 2×，再往下质量掉得快。视频模型上可以更高（TeaCache 在 Open-Sora-Plan 的 150 步基线上 4.4×，该档 PSNR 只有 21 dB），因为视频的步与步更相似、步数更多（50–100）。
- **它是有损的、可调的、与"步数"这个乘数直接相关**：它实际上是一种自适应的"少步采样"——在变化小的区段自动减少步数。所以它与步数蒸馏（[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)）**互斥**：4 步模型的每一步都在变化大的区段，没有步可跳。
- **实现全是 hook**：不改模型代码，在 transformer 的 forward 外面包一层，拦截输入、算信号、决定走哪条路。三个引擎与 diffusers 的实现都是这个形态，差别只在 hook 挂在哪一层、状态怎么管。

### 2. 缓存里到底存着什么、有几份

上面那张图里的"缓存"是一个方框，实际落地时它是一组状态，而**它有几份**是这一族方法出错的集中地。把 FLUX 1024² 上一次生成里这层 hook 持有的东西列全：

| 状态 | 字节（FLUX） | 有几份 | 谁写 | 活多久 | 它错了会怎样 |
|---|---|---|---|---|---|
| 1. 缓存的残差 | $$[4608, 3072]$$ bf16，27 MiB | CFG 下两份（条件、无条件各一）；多卡时每卡存自己那片 token | 全算的那一步 | 到下一次全算 | 两支混用 → 画面饱和或发灰 |
| 2. 上一次的信号值 | 一个标量 | 每分支一个 | 每一步（命中步也要算） | 一步 | 信号失真 → 命中判断错 |
| 3. 累积的相对差 | 一个标量 | 每分支一个 | 每一步 | 到下一次全算时清零 | 忘了清零 → 之后要么再不命中、要么一直命中 |
| 4. 多项式重标系数 | 4–5 个常数 | 全局一份，按模型离线标定 | 不在运行时写 | 跨请求、跨生成的常量 | 换模型不换系数 → 阈值 0.4 不再是原来那个 0.4 |
| 5. 步计数与首末步标志 | 两个 int | 每分支一个 | 每步 | 整次生成 | 首末步被跳 → 构图或细节坏 |
| 6. 第一个 block 的残差（FBCache） | 27 MiB | 同第 1 行 | 全算的那一步（diffusers；复用的步只拿它比较） | 到下一次全算 | 决策依据失真 |
| 7. 一阶导数估计（TaylorSeer） | 27 MiB | 同第 1 行 | 全算的那一步 | 到下一次全算 | 连跳多步时外推发散 |
| 8. 每张卡的跳步决策（多卡） | 一个 bool | **每卡一份** | 每步 | 一步 | 各卡不一致 → 集合通信错配，输出错或直接 hang |

Table: 一次生成里跨步缓存持有的八样状态

**说明**：

1. **整个机制的常驻状态只有 27–54 MiB 加几个标量**，对着 22.2 GiB 的权重可以忽略不计。跨步缓存是全系列唯一一个"几乎不花显存就换 1.8×"的手段——这也是四个实现都把它做成一层 hook、而不是改模型的原因（[第八章](#八实现全是-hook)）。
2. **"有几份"这一列是出 bug 的地方。**CFG 两份、多卡每卡一份，[第七章](#七交互)那两节讲的正是这一列的两种错法：两支共用一份残差（发灰），各卡自己判断（hang）。
3. **第 4 行是整表唯一跨请求、甚至跨模型的状态。**它是离线对着某个模型拟合出来的常数，所以"阈值 0.4 换约 1.8×"只在配套系数下成立；换个模型照抄阈值，加速比和质量都不会是表上的数。
4. **第 8 行的一致性靠每步一次几字节的 all-reduce 保证**，这就是"跨步缓存与序列并行能共存"的全部代价。相比之下第 1 行的残差**不需要**跨卡同步：每张卡缓存自己那片 token 的残差就够了。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 为什么相邻步相似 | 轨迹的平滑性<br/>变化率随 $$t$$ 的分布<br/>哪些步不能跳 |
| 三 | 谱系 | DeepCache → FORA / Δ-DiT → TeaCache → FBCache → Cache-DiT（DBCache + TaylorSeer）→ MagCache → AdaCache；信号、缓存、复用方式的对照 |
| 四 | 三种信号 | 输入差（TeaCache）<br/>首块残差差（FBCache）<br/>离线校准的幅度比（MagCache）<br/>多项式重标与累积：手算一遍决策、阈值怎样限定最多连跳几步 |
| 五 | 命中率 → 加速比 | 账：$$T_\text{full} + T_\text{hit}\,\epsilon$$<br/>阈值扫描曲线的形状<br/>上限 |
| 六 | 质量代价 | 度量<br/>伪影的形态<br/>首末步保护<br/>阈值怎么定 |
| 七 | 交互 | CFG 的两份状态<br/>序列并行下的一致决策<br/>与 layerwise offload<br/>与少步蒸馏互斥<br/>与 CFG gating 的关系 |
| 八 | 实现 | hook 的结构<br/>状态管理<br/>四个实现的对照 |
| 九 | 本文小结 |  |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、为什么相邻步相似

### 1. 轨迹是平滑的

扩散采样（无论 DDPM 的随机版还是 DDIM / flow matching 的确定性版）在做的事是沿一条从噪声到数据的轨迹**数值积分**：每步网络给出当前位置的"方向"（$$\epsilon$$ 或速度 $$v$$），采样器沿它走一小段。轨迹越平滑，相邻两步的方向越接近。rectified flow（SD3 / FLUX / Wan 用的训练目标）把轨迹训练得尽量直——它们的相邻步输出比 DDPM 时代的 U-Net 更相似，跨步缓存的收益也更大。

FLUX 28 步里，相邻步网络输出（残差）的相对 L1 差 $$\frac{\lVert r_t - r_{t-1} \rVert_1}{\lVert r_{t-1} \rVert_1}$$ 在中段常在 5–10%，开头几步与结尾几步到 20–40%。

### 2. 变化率随 $$t$$ 不均匀

![FLUX 28 步的相对变化率（示意）](/img/in-post/timestep-redundancy-change-rate.svg)

- **开头**（高噪声）：网络在决定"画什么、放哪"，每一步都大幅改变 latent 的低频结构——跳一步就换了构图；
- **中段**：结构定了，网络在逐步细化，相邻步的输出高度相关——这是缓存的收益区；
- **结尾**（低噪声）：在补高频细节，变化又变大——跳步的代价是纹理与文字的模糊。

《负载画像》的[「一步里到底算了什么」](/diffusion-inference-workload-anatomy-and-cost-ledger.html#3-一步里到底算了什么diffusers-的去噪循环)一节给出的 FLUX.1-dev 1024² 28 步 $$\sigma$$ 序列是同一件事的另一面：时间偏移让第 0 步只走 $$\lvert \text{dt} \rvert = 0.012$$、第 14 步 0.027、最后一步 0.105。开头几步虽然步长小，但网络在从纯噪声里定构图，输出方向本身变化大；最后几步步长是开头的 9 倍，每一步对 latent 的改动都大。中段两者都温和，相邻两步的输出最像。

所以这一族方法都要**保护首末步**（强制全算哪几步各引擎不同，见[第四章](#四三种信号)），并且自适应方法（TeaCache、FBCache）的命中天然集中在中段——它们比均匀跳步（每两步跳一步）在同样命中数下质量更好，这是 TeaCache 论文的核心论点。

### 3. 视频更相似

视频模型的步与步更相似（TeaCache 在视频模型上到 2–4.4×，图像上 1.5–2×），原因是视频的 latent 里大部分 token 是"背景"——跨帧几乎不变、跨步也几乎不变；而且视频模型常用 50–100 步，中段更长。这也是 TeaCache 最初是为视频提出的原因。

## 三、谱系

| 方法 | 年 | 缓存什么 | 信号 | 跳过什么 | 复用方式 | 训练 |
|---|---|---|---|---|---|---|
| **DeepCache** | 2023 | U-Net 跳连上的高层特征 | 均匀间隔（每 $$N$$ 步全算一次） | 深层 block | 原样复用 | 无 |
| **FORA / Δ-DiT** | 2024 | DiT 的 attention / MLP 输出 | 均匀间隔 | 中间 block | 原样 | 无 |
| **TeaCache** | 2024.11 | 整个 transformer 的残差（输出 − 输入） | **调制后输入**的相对 L1 差，多项式重标、累积 | 整个 transformer | 原样 | 无（需离线拟合多项式系数，每模型一组） |
| **First-Block Cache** | 2025 | 从第 2 个 block 到最后的残差 | **第 1 个 block 的残差**相对差 | 第 2–57 block | 原样 | 无 |
| **Cache-DiT DBCache** | 2025 | 前 $$F_n$$ 个 block 之后的残差 | 前 $$F_n$$ 个 block 的残差差 | 第 $$F_n$$+1 到 $$L - B_n$$ 个 block（$$B_n$$ 个尾块仍算） | 原样 | 无 |
| **TaylorSeer** | 2025 | 残差及其对 $$t$$ 的差分（一阶 / 二阶） | 同 DBCache 或固定间隔 | 同 | **泰勒外推**：$$r_t \approx r_{t_0} + (t - t_0) \dot r_{t_0}$$ | 无 |
| **MagCache** | 2025 | 残差 | 残差**幅度比**随 $$t$$ 的曲线（离线校准一次，与 prompt 无关） | 整个 | 原样 | 无（离线校准） |
| **AdaCache** | 2024 | 残差 | 相邻两次计算的残差变化率 | 整个 DiT 一起（论文称逐层独立决定会让生成不稳定） | 原样 | 无 |
| **PAB**（Pyramid Attention Broadcast） | 2024 | attention 输出（按空间 / 时间 / 交叉三类） | 固定的广播间隔（三类不同） | attention 子层 | 原样 | 无 |

Table: 跨步缓存方法的谱系

四个演化方向：

1. **信号从"固定间隔"到"自适应"**：均匀跳步在开头结尾也跳，质量差；TeaCache 之后都用一个与输出变化相关的信号决定。
2. **信号从"要算一部分才知道"到"算之前就知道"**：FBCache 要算完第一个 block 才能决定（成本 1/57 步）；TeaCache 只看输入与时间步 embedding（成本 ≈ 0）；MagCache 干脆离线校准好曲线（成本 0、与 prompt 无关，但不自适应）。
3. **复用从"原样"到"外推"**：原样复用把 $$r_t$$ 当成 $$r_{t_0}$$，误差 $$\propto (t - t_0)$$；TaylorSeer 用有限差分估计 $$\dot r$$ 做一阶外推，误差 $$\propto (t - t_0)^2$$，同样阈值下可以跳更多步——代价是多存一份差分、多一次逐元素运算。
4. **粒度从"整个网络"到"部分 block"**：FBCache / DBCache 保留头 $$F_n$$ 个（作为信号）与尾 $$B_n$$ 个 block 全算，中间跳过——尾块全算能修正一部分复用误差，用 $$B_n / L$$ 的成本换质量。

## 四、三种信号

### 1. TeaCache：调制后的输入

TeaCache（Liu 等 2024，"Timestep Embedding Tells"）的观察：网络**输出**的跨步差不能事先知道，但网络**输入**的跨步差可以——而两者强相关。直接用 $$x_t$$ 的差不够准（$$x_t$$ 的变化在高噪声与低噪声区含义不同），TeaCache 用**经时间步 embedding 调制后的输入**：第一个 block 的 adaLN 把 $$x_t$$ 归一化后乘上从 $$t$$ 算出的 scale、加 shift——这一步把"这一时刻网络实际看到的东西"算出来了，它的跨步相对 L1 差与输出的差几乎线性相关。再用一个**四次多项式**把输入差映射到估计的输出差（系数按模型离线拟合，FLUX 的一组是 $$[498.7, -283.8, 55.9, -3.82, 0.264]$$，vLLM-Omni 与 xDiT 都内置了这一组；diffusers v0.40 没有 TeaCache 实现），跨跳过的步**累积**，累积值达到阈值才全算并清零。

$$
\delta_t = \frac{\lVert \text{mod}(x_t, t) - \text{mod}(x_{t+1}, t+1) \rVert_1}{\lVert \text{mod}(x_{t+1}, t+1) \rVert_1}, \qquad
\text{acc} \mathrel{+}= \text{poly}(\delta_t), \qquad
\text{全算} \iff \text{acc} \ge \tau \ \text{或强制全算的步}
$$

强制全算哪几步各引擎不同：vLLM-Omni 只有第一步，xDiT 是首末步，SGLang 的 Wan 是 `start_skipping` / `end_skipping` 区间之外的步。

阈值 $$\tau$$ 是用户唯一要调的量：FLUX 推荐 0.25 / 0.4 / 0.6 对应约 1.5 / 1.8 / 2.0×，HunyuanVideo 0.1 / 0.15 对应 1.6 / 2.1×——不同模型的尺度不同，因为多项式是按模型拟合的。

**手算一遍决策。** 第 0 步（首次前向，`cnt == 0`）没有上一次的调制输入可比，不算 $$\delta$$、强制全算；设第 1–8 步测得的输入相对差 $$\delta$$ 如下（$$\delta$$ 是示意值，多项式是上面 FLUX 的那组系数），阈值 $$\tau = 0.4$$，规则是"累积后 $$\ge \tau$$ 就全算并清零，否则复用"：

| 步 | $$\delta_t$$（示意） | $$\text{poly}(\delta_t)$$ | 累积 acc | 决策 |
|---:|---:|---:|---:|---|
| 1 | 0.32 | 0.695 | 0.695 | 全算，清零 |
| 2 | 0.22 | 0.275 | 0.275 | 复用 |
| 3 | 0.12 | 0.224 | 0.499 | 全算，清零 |
| 4 | 0.07 | 0.185 | 0.185 | 复用 |
| 5 | 0.05 | 0.180 | 0.366 | 复用 |
| 6 | 0.05 | 0.180 | 0.546 | 全算，清零 |
| 7 | 0.06 | 0.181 | 0.181 | 复用 |
| 8 | 0.09 | 0.199 | 0.380 | 复用 |

Table: TeaCache 阈值 0.4 下的逐步决策（δ 为示意值）

验算一个：$$\text{poly}(0.05) = 498.7 \times 0.05^4 - 283.8 \times 0.05^3 + 55.9 \times 0.05^2 - 3.82 \times 0.05 + 0.264 = 0.0031 - 0.0355 + 0.1398 - 0.191 + 0.264 = 0.180$$。

这组系数有一个直接后果：$$\text{poly}(\delta)$$ 在 $$\delta \in [0, 0.2]$$ 上的最小值约 0.18（在 $$\delta \approx 0.05$$ 处），也就是**每复用一步，累积量至少涨 0.18**。所以阈值直接限定了最多连跳几步：$$\tau = 0.25$$ 时 $$0.18 \times 2 > 0.25$$，最多连跳 1 步，加速比的天花板是 2×；$$\tau = 0.4$$ 时最多连跳 2 步，天花板 3×；$$\tau = 0.6$$ 时最多 3 步，天花板 4×。实测的 1.5 / 1.8 / 2.0× 都低于天花板，因为首末段的 $$\delta$$ 大（上表第 1 步的 0.32 一步就超过阈值），只有中段能跳满。

{% include anim.html name="timestep-redundancy-caching-and-step-skipping-teacache-steps" title="TeaCache 每次前向的状态与决策的逐步演示（缩小为单卡 9 次前向 + 序列并行 2 卡，δ 为示意值）" %}

### 2. FBCache / DBCache：先算一点

First-Block Cache 的信号更直接：**算完第一个 block，看它的残差与上一次全算时的第一块残差差多少**：

$$
\text{diff} = \frac{\text{mean}\lvert r^{(1)}_t - r^{(1)}_{\text{cached}} \rvert}{\text{mean}\lvert r^{(1)}_{\text{cached}} \rvert}, \qquad \text{全算} \iff \text{diff} > \tau
$$

diffusers `FirstBlockCacheConfig` 的默认阈值 0.05（保守），社区常用 0.08–0.12（1.6–2×）。它不需要每模型拟合系数（第一块的残差已经是"网络怎么看这一步"的直接度量），代价是每步至少算一个 block（1/57 ≈ 2%）。Cache-DiT 的 DBCache 把"1 个头块"推广成 $$F_n$$ 个头块加 $$B_n$$ 个尾块（SGLang 的服务默认 `SGLANG_CACHE_DIT_FN=1`、`SGLANG_CACHE_DIT_BN=0`、`SGLANG_CACHE_DIT_RDT=0.24`；xDiT 的 `DBCachePreset` 默认 8 个头块、阈值 0.08——注意它的 diff 定义与 FBCache 不同，尺度不可直接比），并可叠加 TaylorSeer 外推。

### 3. MagCache：离线校准

MagCache 观察到残差的**幅度比** $$\lVert r_t \rVert / \lVert r_{t-1} \rVert$$ 随 $$t$$ 的曲线在不同 prompt 之间几乎相同——它是模型与采样调度的性质，不是输入的性质。所以可以离线用一个样本把曲线校准一次，推理时按曲线与累积误差预算决定跳哪些步，完全不需要在线算信号。它的优点是零开销、决策可预知（服务侧可以提前知道这个请求会全算几步——[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)的调度用得上）；缺点是不自适应，对离分布的 prompt 可能跳错。

### 4. 对照

| | 信号成本 | 需要离线拟合 | 自适应 | 决策可预知 |
|---|---|---|---|---|
| TeaCache | ≈ 0（一次归一化 + L1） | 多项式系数（每模型） | 是 | 否 |
| FBCache / DBCache | $$F_n / L$$ 步 | 无 | 是 | 否 |
| MagCache | 0 | 幅度曲线（每模型 × 调度） | 否 | **是** |
| 均匀跳步 | 0 | 无 | 否 | 是 |

Table: 几种缓存决策信号的对照

## 五、命中率 → 加速比

### 1. 账

把[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的 $$\text{FLOPs}_\text{DiT} = g T \,\text{FLOPs}_\text{fwd}$$ 改成：

$$
\text{FLOPs}_\text{DiT} = g \left( T_\text{full} + T_\text{hit} \cdot \epsilon \right) \text{FLOPs}_\text{fwd}, \qquad T_\text{full} + T_\text{hit} = T
$$

$$\epsilon$$ 是命中步的相对成本：

- TeaCache / MagCache：约 0（一次逐元素加法）；
- FBCache：$$1/L$$；
- DBCache：$$(F_n + B_n)/L$$；
- TaylorSeer：在所用信号的成本上再加一次逐元素外推。

加速比：

$$
\text{speedup} = \frac{T}{T_\text{full} + T_\text{hit}\,\epsilon} \approx \frac{T}{T_\text{full}} \quad (\epsilon \to 0)
$$

FLUX 28 步命中 12 步：$$28 / 16 = 1.75\times$$；命中 14 步：2×。**要 3× 就要跳掉三分之二的步**——28 步里只全算 9 步，其中首末各 2–3 步是强制的，中段只剩 4–5 个全算点撑起 20 多步，质量通常撑不住。视频的 50 步里跳 35 步（3.3×）却常常可以，因为中段长且相似。

### 2. 阈值扫描曲线的形状

![阈值扫描：加速比与 PSNR 曲线的形状（示意）](/img/in-post/timestep-redundancy-threshold-sweep.svg)

图里只有 0.25 / 0.4 / 0.6 三个实心点是上面表里的档位，虚线是示意趋势。FLUX 实用的工作点在 0.3–0.4（图中灰带），0.4 时约 1.8×、30 dB。这条曲线要**按模型、按分辨率、按步数**各测一次——同一个 $$\tau$$ 在 50 步下命中更多、在 20 步下命中更少。

### 3. 它与"少步采样"的关系

跨步缓存本质上是**自适应的少步采样**：命中的步没有得到新的网络评估，等价于用更大的步长走过这一段。所以：

- 它与高阶采样器（DPM-Solver++ 已经把 50 步压到 20 步）**部分重叠**——采样器已经把"可跳的中段"压掉了一部分，20 步上的缓存收益低于 50 步上的；
- 它与步数蒸馏（[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)）**互斥**：4 步模型的每步都在轨迹的转折点上，相邻步的输出差 50% 以上，任何阈值都不会命中——TeaCache 在 FLUX.1-schnell 上要么不跳（无加速）、要么跳了就坏；
- 它的 2× 上限，本质上是"28 步的模型里有大约 14 步是采样器的保守余量"。

## 六、质量代价

### 1. 度量

与[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)的量化相同：对**同 seed 基线图**的 PSNR / SSIM / LPIPS 度量"变了多少"，ImageReward / GenEval / VBench 度量"整体好不好"。这一族的典型数字：TeaCache 阈值 0.4 在 FLUX 上 PSNR 约 30 dB、LPIPS 约 0.1；VBench 在视频上掉 0.07%（TeaCache 论文，Open-Sora-Plan 150 步、4.4× 时；同一档对基线视频的 PSNR 是 21.0 dB、LPIPS 0.21，画面与基线已经明显不同）。**FID 在这里几乎无用**：跳步改变的是单张图的细节与颜色，不是分布。

### 2. 伪影的形态

| 伪影 | 原因 | 对策 |
|---|---|---|
| 细纹理模糊、文字笔画粘连 | 结尾步被跳过，高频细节没补完 | 保护末尾更多步（`B_n` 尾块全算；末 3 步强制） |
| 颜色 / 亮度整体偏移 | 中段连续跳太多步，残差外推的偏差累积 | 降低阈值；TaylorSeer 外推代替原样复用 |
| 构图与基线不同 | 开头步被跳过（阈值太高、或首步保护不够） | 首 2–3 步强制全算 |
| 视频闪烁 | 相邻帧的跳步决策不同（逐帧独立缓存时） | 整段视频用同一决策（视频模型天然如此：整个 latent 一起决策） |
| CFG 下颜色饱和 | 条件 / 无条件分支的缓存状态混用 | 两份独立状态（第七章） |

Table: 跨步缓存伪影的形态、原因与对策

### 3. 阈值怎么定

服务侧的做法：对每个模型 × 分辨率 × 步数，离线用一个几十条 prompt 的固定集扫阈值，记录（加速比，PSNR 分布的 p10，人工 A/B 通过率），选质量预算内的最大阈值，作为该配置的默认；允许用户按请求关闭（SGLang 的 `--enable-cache-dit` 与 `--cache-dit-params` 是采样参数、可按请求传）。[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)给出完整流程。

> [!NOTE] Java 经验参照：降级开关
>
> 阈值这个旋钮看起来很像服务里的降级开关：压力一大就少做点事，个性化推荐换成热榜，实时统计换成缓存值。
>
> 差别在于**用户看不看得出来**。降级时用户拿到的是一个功能缺了一块的页面，前端通常还会提示"当前为简化版"；这里用户拿到的是一张完整的图，只是手指多了一根、文字糊了一点，没有任何信号说明这张图省掉了 12 步。所以质量预算不能照降级开关那样"先上线、看监控再调"：它必须在上线前用固定 seed 的基线图把 PSNR / LPIPS 曲线扫出来、把阈值定死。线上能观察到的只有命中率，而命中率变高恰恰是质量变差的前兆，不是好消息。

## 七、交互

### 1. CFG：两份状态

CFG 每步两次前向（或 batch 2），条件分支与无条件分支的残差不同、变化率也不同。缓存状态必须**分两份**：条件用条件的缓存与累积量，无条件用无条件的。混用会让一支复用另一支的残差，图片饱和或发灰。各实现都按分支分开存（diffusers 的 `StateManager` 按 pipeline 里 `cache_context("cond")` / `cache_context("uncond")` 设的上下文键切换状态；vLLM-Omni 的 TeaCache hook 明确"CFG-aware state management"；SGLang 的 `TeaCacheMixin` 对 Wan / HunyuanVideo / Z-Image 为负分支另存一份残差与累积量）。跳步决策两支各自做——通常两支会在相近的步命中，但不保证。

### 2. 序列并行：决策必须一致

多卡序列并行（[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)）时每张卡只持有 $$N / \text{sp}$$ 个 token，各卡算出的信号（L1 差）不同。如果各卡各自决策，一张卡全算、另一张卡复用，attention 的 all-to-all 就会把不一致的中间状态拼在一起——结果错、或直接 hang（一张卡在等对方参与集合通信，对方走了复用路径没有发起）。所以决策必须**全局一致**：用 all-reduce 把信号平均后再比阈值，或把各卡的决策 all-reduce 取 MAX（任一卡要全算就都全算），或只让 rank 0 决策再广播。TeaCache 手算决策的逐步演示最后三步画的就是取 MAX 的同步。这是 hook 实现里最容易漏的一处，[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)的故障之一。


> [!NOTE] Java 经验参照：各实例自己判断
>
> 无状态服务的多个实例各自按本地指标做决策——本地限流、本地熔断、本地采样——是后端的常规做法：实例之间不用商量，最多统计上略有出入。
>
> 这里不行，而且不行得很硬。序列并行下每张卡只持有 $$N / \text{sp}$$ 个 token，各自算出的 L1 差本来就略有不同；一旦一张卡决定全算、另一张决定复用，attention 的 all-to-all 就少了一个参与者——不是"统计上略有出入"，是输出错乱或者直接 hang 在集合通信上。另一半也不一样：Java 里消除这种分歧通常要引入协调者或分布式锁，代价不小；这里每步 all-reduce 一个标量（几个字节）就够了，因为分歧只来自浮点误差，不是真实的状态差异。所以这是一处"必须做、但几乎免费"的同步，做了同步的实现差别只在取平均还是取最大。

### 3. layerwise offload：跳过的层不用搬

[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)的逐层预取与缓存天然配合：命中步跳过的 block 不需要搬权重上卡，H2D 也省了。SGLang 文档特别指出这一点，并注明"跳过之后的第一层可能要同步加载"（预取流没预到）。

### 4. 与 CFG gating

SGLang 的 **CFG gating**（`--cfg-gate-step 0.5`）是另一种利用冗余的方式：后半程不再算无条件分支，复用最后一次的"条件 − 无条件"残差。它跳的是 CFG 的那一半，与跳步正交、可叠加：CFG 模型 50 步，后 25 步 gating 省 25 次前向（25%），再叠 TeaCache 跳 20 步——但两者的误差会叠加，质量预算要一起算。

### 5. 与少步蒸馏互斥

4 步模型无冗余，所以服务侧的规则是**蒸馏模型不开缓存**。引擎不会替你做这个判断：SGLang 的 Cache-DiT 文档只说少于 8 步时自动关掉 SCM（步级掩码），DBCache 照常生效——这条规则要服务侧自己定。

## 八、实现：全是 hook

### 1. 结构

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：跨步缓存 hook 的结构：pre-forward 算信号并决策，全算则保存残差，复用则输出 = 输入 + 缓存残差，状态在请求边界 reset（xDiT 除外）
flowchart TB
    subgraph HOOK["transformer.forward 的外层 hook"]
        direction TB
        PRE["<b>pre-forward</b><br/>• 取输入 / 时间步 embedding<br/>• 算信号<br/>• 累积<br/>• 查状态"] --> DEC{"全算？"}
        DEC -- "是" --> RUN["<b>调用原 forward</b><br/>（所有 block）"] --> SAVE["<b>更新状态</b><br/>• 保存残差 = 输出 − 输入<br/>• 重置累积"]
        DEC -- "否" --> REUSE["<b>复用</b><br/>输出 = 输入 + 缓存残差（+ 外推）"]
    end
    STATE["<b>状态</b><br/>• 缓存残差（每 CFG 分支一份）<br/>• 上次信号值<br/>• 累积量<br/>• 步计数（首末步保护）"] <--> PRE
    STATE <--> SAVE
    RESET["<b>请求边界：reset</b><br/>• SGLang、vLLM-Omni：请求开始<br/>• diffusers：pipeline 结束<br/>• xDiT：没有按请求的 reset"] --> STATE

    classDef st fill:#eef6ff,stroke:#5b8fd6,color:#222
    class STATE,RESET st
```

FBCache 的 hook 挂在**第一个 block**（算完它才决策）与**尾块**（保存"第 2 块到末尾"的残差）上，中间的 block 各挂一个"若复用则跳过"的 hook；TeaCache 挂在整个 transformer 的 forward 上；DBCache 挂在第 $$F_n$$ 与第 $$L - B_n$$ 个 block 上。状态按请求生命周期管理——**忘了 reset 是最常见的 bug**：上一个请求的缓存残差被下一个请求的第一步复用。

![First Block Cache 的 StateManager、两份状态与 hook 的读写字段（diffusers）](/img/in-post/timestep-redundancy-state-manager.svg)

**说明**：

- 三类 hook 引用同一个 `StateManager`；`get_state()` 按 `_current_context` 取状态，键第一次出现时才新建一份。管线用 `cache_context("cond")` / `cache_context("uncond")` 切换。
- 两个上下文各自决策：图里同一步 cond 复用、uncond 全算，只有全算的一侧改写三个张量字段。
- 复用的步不更新 `head_block_residual`，所以 diff 总是和上一次全算步比，不是和上一步比。
- 只有块 0 的 hook 是 `_is_stateful`，上下文切换与 reset 都经它作用到这个共享的 `StateManager`。

### 2. 实现对照

| | diffusers v0.40 | SGLang Diffusion v0.5.19 | vLLM-Omni v0.28 | xDiT |
|---|---|---|---|---|
| 接口 | `model.enable_cache(FirstBlockCacheConfig(threshold=0.05))`；`TaylorSeerCacheConfig`、`MagCacheConfig`、`FasterCacheConfig`、`PyramidAttentionBroadcastConfig` | 原生：按请求 `--enable-cache-dit` + `--cache-dit-params`（`SGLANG_CACHE_DIT_*` 为服务默认）<br/>`--enable-teacache`<br/>diffusers 后端：`--cache-dit-config` | `--cache-backend tea_cache / mag_cache / cache_dit / step_cache` + `--cache-config`（JSON，如 `{"rel_l1_thresh": 0.2}`） | `--cache_method teacache / fbcache / dbcache` + `--cache_config`（`--use_teacache` / `--use_fbcache` 已废弃） |
| 位置 | `hooks/first_block_cache.py`（`FBCHeadBlockHook` / `FBCBlockHook`）、`taylorseer_cache.py`、`mag_cache.py`、`_helpers.py`（`TransformerBlockRegistry`） | `runtime/cache/teacache.py`（`TeaCacheMixin`）、`cache_dit_integration.py`、`spectrum.py` | `diffusion/cache/base.py`（`CacheBackend`、`CachedTransformer`）、`teacache/`（`hook.py`、`extractors.py`、`coefficient_estimator.py`）、`magcache/`、`cachedit/`、`stepcache/` | `xfuser/model_executor/cache/utils.py`（`TeaCachedTransformerBlocks`、`FBCachedTransformerBlocks`）、`adapters/`（`flux.py`、`flux2.py`、`cache_dit.py`）、`presets.py`（`DBCachePreset`） |
| 状态管理 | `StateManager`，按 CFG 上下文切换 | `TeaCacheMixin` 的成员状态，第 0 步 `reset_teacache_state()`；每步的 `TeaCacheContext` 带 `is_cfg_negative` | `teacache/state.py`，CFG-aware | `CacheState` / `CacheContext` |
| 与 SP 的一致性 | hook 内无跨卡同步 | Cache-DiT 的残差差在 SP / TP 组内 all-reduce 取平均（`cache_dit_integration.py`） | MiniMax-H3 的 extractor（`synchronize_cache_decision`）在 SP 组内 all-reduce 取 MAX 同步决策（任一卡要全算就都全算，本地选了复用的卡把累积量清零）；其余 extractor 不同步 | `CachedTransformerBlocks.l1_distance` 把分子（差的绝对值均值）与分母（绝对值均值）分别 all-reduce 取平均再相除，用全局的相对差比阈值 |
| 系数 | `MagCacheConfig` 需 `mag_ratios`（`mag_cache.py` 附 `FLUX_MAG_RATIOS`）；无 TeaCache | 各模型 sampling params 里的 `TeaCacheParams`（`configs/sample/wan.py`、`hunyuan.py`、`zimage.py`） | `teacache/config.py` 的 `_MODEL_COEFFICIENTS`（FLUX、Qwen-Image、Z-Image…）+ 离线拟合工具 `TeaCacheCoefficientEstimator` | `CacheContext` 内置 FLUX 系数 |
| 互斥 | — | 开 breakable CUDA graph 时 Cache-DiT 被关闭；TeaCache 与 Spectrum 互斥 | — | — |

Table: 跨步缓存在四个引擎里的实现对照

四个实现的形态相同，说明这一族已经稳定：**hook + 状态 + 阈值**。Cache-DiT 作为独立库（vipshop/cache-dit）被 SGLang、vLLM-Omni 与 xDiT（`--cache_method dbcache`）同时集成，正在成为这一族的事实标准接口。

### 3. 实践建议

一张卡、diffusers、FLUX.1-dev、20 个固定 prompt 与 seed、compile 后基线：`enable_cache(FirstBlockCacheConfig(threshold=τ))` 扫 τ ∈ {0.03, 0.05, 0.08, 0.12, 0.2}，每个 τ 记录：全算步的位置（在 hook 里打印 `should_compute`）、总时间、对基线的 PSNR / LPIPS 分布、目测文字与手指。该看的：命中集中在第 5–22 步；加速比对 τ 先快后饱和在 2× 附近；PSNR 在 τ ≈ 0.1 之后陡降；末尾步的命中比开头步的更伤细节。然后换 FLUX.1-schnell 4 步跑同一组 τ——应该看到零命中或全坏。

## 九、本文小结

| 项 | 规则 | 数字（FLUX 28 步） |
|---|---|---|
| 冗余的来源 | 采样沿平滑轨迹，相邻步输出相似；中段最相似，首末变化大 | 中段相对差 5–10%，首末 20–40% |
| 结构 | 便宜信号 → 阈值 → 复用缓存残差；首末步要保护 | 全是 hook |
| 信号 | TeaCache：调制后输入的 L1 差 + 多项式<br/>FBCache：首块残差差<br/>MagCache：离线幅度曲线 | 成本 ≈ 0 / 1 个 block / 0 |
| 账 | $$T \to T_\text{full} + T_\text{hit}\,\epsilon$$；speedup $$\approx T / T_\text{full}$$ | 命中 12 步 1.75×<br/>上限约 2×<br/>视频可到 4× |
| 阈值 | 按模型 × 分辨率 × 步数扫曲线，取质量预算内最大 | FLUX TeaCache 0.25 / 0.4 / 0.6 → 1.5 / 1.8 / 2.0× |
| 质量 | 对基线图 PSNR / LPIPS<br/>FID 无用<br/>细节与文字先坏 | 0.4 → 约 30 dB |
| CFG | 两份状态 | 混用 → 饱和 / 发灰 |
| 序列并行 | 决策全局一致（all-reduce 信号、决策取 MAX 或 rank 0 广播） | 否则结果错或 hang |
| 少步 | 互斥：4 步无冗余 | schnell 上零收益 |
| 外推 | TaylorSeer 一阶外推让同阈值跳更多步 | 误差 $$\propto (\Delta t)^2$$ |

Table: 跨步缓存的规则与数字小结

图像上 attention 只占 20%，缓存跳的是整步。到视频，$$N$$ 到十万、attention 占七成以上，冗余的另一种形态出现了：不是步与步之间，而是**token 与 token 之间**——大部分 token 对彼此的注意力接近零。[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)讨论视频的长序列 attention 账与稀疏化。

## 十、自测

1. FLUX 28 步，TeaCache 命中 12 步、FBCache 命中 12 步。两者的端到端加速比各是多少？差别来自哪里？

   <details markdown="1">
   <summary>答案</summary>
   TeaCache 命中步成本 ≈ 0：$$28 / 16 = 1.75\times$$。FBCache 每命中步仍算第 1 个 block（$$1/57$$）：$$28 / (16 + 12/57) = 1.73\times$$。差别是 FBCache 的信号需要先算一个 block，而 TeaCache 只看调制后的输入；换来的是 FBCache 不需要每模型拟合多项式系数。详见[第五章](#五命中率--加速比)。
   </details>

2. 为什么这一族方法在图像上的加速上限是 2× 左右，而在视频上可以到 4×？

   <details markdown="1">
   <summary>答案</summary>
   加速比 ≈ $$T / T_\text{full}$$，首末几步必须全算（构图与细节的决定期），28 步里全算 14 步就是 2×，再少中段撑不住。视频的步与步更相似（大部分 token 是跨帧跨步不变的背景）、步数更多（50–100，中段更长），可以跳掉三分之二以上（TeaCache 在 Open-Sora-Plan 的 150 步基线上 4.4×）。详见[第二章](#二为什么相邻步相似)、[第五章](#五命中率--加速比)。
   </details>

3. 一个 CFG 模型开了 TeaCache 后图片整体饱和、发灰，关掉就正常。最可能的实现错误是什么？

   <details markdown="1">
   <summary>答案</summary>
   条件分支与无条件分支共用了一份缓存状态（残差 / 累积量），一支复用了另一支的残差，CFG 合成 $$\epsilon_\emptyset + w(\epsilon_c - \epsilon_\emptyset)$$ 时差值被放大。正确做法是按 CFG 上下文各存一份状态、各自决策。详见[第七章](#七交互)。
   </details>

4. 4 卡序列并行下开 FBCache，偶发 NCCL 超时 hang。为什么？怎么修？

   <details markdown="1">
   <summary>答案</summary>
   每张卡只持有 $$N/4$$ 个 token，各自算出的首块残差差不同；若各卡独立比阈值，可能一张卡决定全算（进入后续 block 的 attention all-to-all）、另一张决定复用（不进入），集合通信一方缺席 → hang，或都进入但状态不一致 → 结果错。修法：把信号 all-reduce 平均后统一比阈值，或 rank 0 决策后广播布尔值。详见[第七章](#七交互)。
   </details>

5. MagCache 相比 TeaCache 有一个对服务调度有用的性质，是什么？代价是什么？

   <details markdown="1">
   <summary>答案</summary>
   MagCache 的跳步决策来自离线校准的幅度曲线，与 prompt 无关，所以**在请求开始前就知道它会全算哪些步、总共几步**——请求时长可精确预知，调度器可以据此排队（[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)）。代价是不自适应：对离分布的 prompt 可能在该算的步跳了。TeaCache / FBCache 的决策依赖在线信号，时长只能估。详见[第四章](#四三种信号)。
   </details>

6. TeaCache 的 FLUX 多项式在 $$\delta \in [0, 0.2]$$ 上的最小值约 0.18。阈值取 0.4 时最多能连续复用几步？28 步里加速比的天花板是多少，为什么实测只有约 1.8×？

   <details markdown="1">
   <summary>答案</summary>
   每复用一步累积量至少加 0.18：两步后 0.36 < 0.4 仍复用，第三步 0.54 ≥ 0.4 必须全算，所以最多连跳 2 步、每 3 步至少全算 1 步，天花板 3×。实测低于它，因为首末段输入变化大（$$\delta$$ 0.2 以上时一步的多项式值就接近或超过阈值），只有中段能连跳满 2 步，再加上首末步强制全算。详见[第四章](#四三种信号)。
   </details>

[^q0]: TeaCache 仓库对 FLUX 的推荐档位：阈值 0.25 / 0.4 / 0.6 对应约 1.5 / 1.8 / 2.0×。0.4 时 28 步里约 16 步全算、12 步复用（命中集中在第 5–22 步的中段，首末步强制全算），加速比 $$28 / 16 \approx 1.75\times$$，compile 后基线 4.30 s → 约 2.4 s。命中步的成本 ≈ 0（一次逐元素加法）。详见[第五章](#五命中率--加速比)。

[^q1]: 对同 seed 基线图的 PSNR 约 30 dB、LPIPS 约 0.1（阈值 0.25 约 33 dB、0.6 约 27 dB）。先坏的是高频细节：细纹理模糊、文字笔画粘连（结尾步被跳过），其次是整体颜色 / 亮度偏移（中段连续跳步的累积偏差）；构图一般不变（首步强制全算）。FID 对这类单图细节变化不敏感，不能用。详见[第六章](#六质量代价)。

[^q2]: 跨步缓存本质是自适应的少步采样：命中的步等价于用更大的步长走过轨迹的平缓段。FLUX.1-schnell 已经被蒸馏到 4 步，每一步都在轨迹的转折点上，相邻步输出的相对差 50% 以上，任何阈值下信号都超过阈值——不跳则零收益，强行跳则图坏。同理它与高阶采样器部分重叠（20 步上的收益低于 50 步上的）。详见[第五章](#五命中率--加速比)、[第七章](#七交互)。
