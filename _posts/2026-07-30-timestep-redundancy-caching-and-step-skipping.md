---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（04）：跨步冗余——TeaCache、First-Block Cache 一族的缓存与跳步"
subtitle: "Temporal Redundancy Across Denoising Steps: TeaCache, First-Block Cache and Friends"
tags: [Diffusion, DiT, Inference, TeaCache, SeaCache, Cache-DiT, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-30
---

> **更新 @2026-12-30**：本文引用的是 diffusers v0.44.0（2026-12-29 发布）、SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）、xDiT 0.8.0（2026-11-13 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)让每一步算得更快，步数一步没少：FLUX.1-dev 还是 28 步，每步 74 TFLOPs。这一篇动的是步数这个乘数：**相邻两步算出来的东西很像，能不能少算几步？**

办法是缓存。算完一步，把结果存下来；到了下一步，先用一个很便宜的信号猜「这一步会不会和上次差不多」，差不多就直接用存下来的结果。被复用的一步几乎不花时间，28 步里能省掉一半。

它和 LLM 的 KV cache 名字像，性质不同：KV cache 存的是精确结果，不改变输出；这里存的是近似结果，图会变。所以除了问快多少，还要问变了多少。

本篇要回答的核心问题是：

> **FLUX.1-dev 28 步，TeaCache 阈值取 0.4：有多少步可以复用，快多少？[^q0] 图和原来差多少，哪些地方先坏？[^q1] 换成 4 步的 FLUX.1-schnell，为什么几乎省不下来？[^q2]**

## 一、总览

本篇先弄清楚相邻两步哪里像、该缓存什么，再把最有代表性的 TeaCache 从头走一遍。其余方法都是在它的基础上换一个部件，走通一个再看别的就容易了。之后算收益和代价，最后放进有 CFG、多卡、offload 的真实配置里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先看相邻步哪里像、该缓存什么，走通 TeaCache，再看其他方法换了哪个部件，然后算收益与代价，最后放进真实配置和引擎实现
flowchart TB
    C2["<b>为什么能复用（第二章）</b><br/>• 中段的步变化小，首尾变化大<br/>• 缓存残差，不缓存输出"]
    subgraph GM["怎样决定这一步算不算（第三、四章）"]
        direction TB
        C3["<b>TeaCache 走一遍（第三章）</b><br/>• 信号：第一层调制后的输入变了多少<br/>• 换算、累积、和阈值比<br/>• 阈值决定最多连跳几步"]
        C4["<b>换一个部件（第四章）</b><br/>• 换信号：FBCache / DBCache、MagCache、SeaCache<br/>• 换复用方式：原样用，还是外推<br/>• 十种方法一张表"]
        C3 -->|"信号不够准，或者要逐模型拟合"| C4
    end
    subgraph GC["值不值得（第五、六章）"]
        direction TB
        C5["<b>能快多少（第五章）</b><br/>• 加速比 ≈ 总步数 ÷ 全算的步数<br/>• 比直接减步更接近原图<br/>• 视频能省多少，少步模型为什么省不下"]
        C6["<b>图变了多少（第六章）</b><br/>• 2 倍加速时 PSNR 约 20–27 dB<br/>• 哪些地方先坏，阈值怎样定"]
        C5 -->|"省下的步换来多大的变化"| C6
    end
    C7["<b>放进真实配置（第七章）</b><br/>• CFG 与双专家：每一路一份状态<br/>• 多卡：决策必须一致<br/>• offload、CFG gating、编译"]
    C8["<b>引擎里怎样实现（第八章）</b><br/>• 套在模型外面的 hook 与状态<br/>• 四个引擎的开关"]
    C2 -->|"存什么清楚了，再问什么时候用"| C3
    C4 -->|"决策有了，算算账"| C5
    C6 -->|"单卡单路没问题，配置一复杂就容易出错"| C7
    C7 -->|"状态放在哪、谁来清"| C8
    classDef gm fill:#e3f2fd,stroke:#1565c0;
    classDef gc fill:#e8f5e9,stroke:#2e7d32;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class C3,C4 gm;
    class C5,C6 gc;
    class C2,C7,C8 other;
```

**说明**：

- **为什么能复用**：FLUX 中段相邻两步的残差，幅度大多只差 3% 以内（[第二章](#二相邻两步哪里像该缓存什么)）。
- **TeaCache**：看输入变了多少，猜输出变了多少，猜测值累积到阈值就重新算一次（[第三章](#三teacache把决策走一遍)）。
- **换一个部件**：FBCache 先算一层再判断；MagCache 事先标定好；SeaCache 先滤掉噪声再比较（[第四章](#四其他方法换信号或换复用方式)）。
- **能快多少**：FLUX 约 2 倍，视频相近；核心问题第一问和第三问的答案在这里（[第五章](#五能快多少)）。
- **图变了多少**：2 倍加速时，与原图的 PSNR 在 20 dB 上下，已经是另一张图；核心问题第二问的答案在这里（[第六章](#六图变了多少)）。
- **真实配置**：CFG 两路共用状态会偏色，多卡各自判断会卡死（[第七章](#七放进真实配置)）。
- **实现**：都是套在模型外面的一层 hook，不改模型代码（[第八章](#八引擎里怎样实现)）。

### 1. 一步的流程：一个判断，一份缓存

这一族方法的骨架相同，差别只在「信号」和「复用」两个框里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：跨步缓存的一个判断、一份缓存：算一个便宜的信号，变化大或强制全算的步全算并更新残差，否则复用缓存的残差
flowchart TB
    IN["第 i 步的输入 $$x_i$$、时间步、文本"] --> SIG["<b>信号：猜这一步变了多少</b><br/>• TeaCache：调制后的输入<br/>• FBCache：第 1 个 block 的残差<br/>• MagCache：事先标定的幅度比<br/>• SeaCache：滤掉噪声后的输入"]
    SIG --> DEC{"累积的变化到阈值了吗
或者是强制全算的步？"}
    DEC -- "是：全算" --> FULL["<b>全算</b><br/>• 跑完 57 个 block<br/>• 残差 = 输出 − 输入，<b>存下来</b><br/>• 累积量清零"]
    DEC -- "否：复用" --> HIT["<b>复用</b><br/>• 输出 = 输入 + <b>存着的残差</b><br/>• 或者用几次的残差外推"]
    FULL --> OUT["速度预测 → 采样器走一步 → $$x_{i+1}$$"]
    HIT --> OUT

    classDef sig fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef full fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    classDef hit fill:#eefaf0,stroke:#4d9a5c,color:#222
    class SIG sig
    class FULL full
    class HIT hit
```

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 相邻两步哪里像，该缓存什么 | 28 步的变化曲线<br/>缓存残差而不是输出 |
| 三 | TeaCache：把决策走一遍 | 调制后的输入<br/>多项式换算<br/>累积与阈值<br/>最多连跳几步 |
| 四 | 其他方法 | FBCache / DBCache<br/>MagCache<br/>SeaCache<br/>外推：TaylorSeer 一类<br/>十种方法的谱系 |
| 五 | 能快多少 | 加速比的账<br/>FLUX 与视频的实测<br/>和直接减步比<br/>少步模型 |
| 六 | 图变了多少 | 像不像、好不好<br/>伪影的样子<br/>阈值怎样定 |
| 七 | 放进真实配置 | CFG 与双专家<br/>多卡<br/>offload、编译、CFG gating |
| 八 | 引擎里怎样实现 | 有哪些状态<br/>hook 与 StateManager<br/>四个引擎的开关 |
| 九 | 本文小结 | 规则、数字、落地顺序 |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、相邻两步哪里像，该缓存什么

### 1. 中段变化小，首尾变化大

去噪是沿一条从噪声到图片的路线往前走。每一步，网络看当前位置，给出前进的方向；采样器沿这个方向走一小段。路线越平滑，相邻两步的方向越接近。FLUX、Wan 这类 flow matching 模型的训练目标是让路线尽量直，所以相邻两步特别像。

像到什么程度，可以看实际标定的数据。diffusers 内置了 FLUX.1 在 28 步下的一组数：每一步的残差（下一节解释），幅度是上一步的多少倍。

![FLUX.1 28 步相邻两步的残差幅度比](/img/in-post/timestep-redundancy-caching-and-step-skipping-change-rate.svg)

**说明**：

- **开头几步变化大**。此时画面几乎全是噪声，网络在决定画什么、放在哪，每一步的结果都不一样。跳掉一步，构图就可能变。
- **中段很平**。布局已定，网络在逐步细化，相邻两步几乎重复。能省的步都在这里。
- **结尾又变大**。这时补的是纹理、文字笔画这类细节，跳步会让它们变糊。

首尾变化大，还可以从步长上理解。[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html#4-diffusers-的去噪循环)里 FLUX 28 步的步长，第 0 步只有 0.012，第 14 步 0.027，最后一步 0.105。结尾一步迈得最大，用错方向的代价也最大。

所以缓存方法都要保护首尾，也都比「每隔一步跳一步」这种均匀跳法好：同样省一半的步，把省的步集中在中段，损失更小。

### 2. 缓存残差，不缓存输出

DiT 的每个 block 都是「输入加上一点修正」。把 57 个 block 的修正加在一起，就是**残差**：

$$
r_i = \text{output}_i - \text{input}_i
$$

缓存的是它，不是输出。原因是输入 $$x_i$$ 每一步都会变（采样器刚刚往前走了一步），输出跟着变；网络加上去的修正量变得慢。复用时，用**新的输入**加**旧的残差**：

![缓存残差与缓存输出的误差对比](/img/in-post/timestep-redundancy-caching-and-step-skipping-residual-reuse.svg)

例子里，复用残差的平均误差是 0.03；如果直接拿上一步的输出来用，误差是 0.38，等于这一步没有往前走。

残差的大小和一层的激活相同。FLUX 1024² 是 $$[4608, 3072]$$ 的 bf16 张量，27 MiB，和 22.2 GiB 的权重相比可以忽略。

## 三、TeaCache：把决策走一遍

TeaCache（Liu 等，2024）是目前引用最多的方法，各个引擎都有实现。它要解决的矛盾是：**想知道输出变了多少，就得先算输出；可一旦算了，就没有东西可省了。** 所以只能从输入去猜。

### 1. 信号：第一层调制后的输入

直接比较两步的 $$x_i$$ 不准。同样大小的变化，在噪声很大的早期和噪声很小的后期，意义不同，而 $$x_i$$ 自己不知道现在是哪一步。

TeaCache 比较的是**经过第一个 block 的 adaLN 调制之后**的输入：

$$
m_i = \text{norm}(x_i) \cdot (1 + \text{scale}(t_i)) + \text{shift}(t_i)
$$

scale 和 shift 由时间步算出，所以 $$m_i$$ 同时带上了「内容变了多少」和「时间步走了多少」。算它只要一次归一化和一次乘加，不到一个 block 的零头。再求相邻两步的相对差：

$$
\delta_i = \frac{\text{mean}\,\lvert m_i - m_{i-1} \rvert}{\text{mean}\,\lvert m_{i-1} \rvert}
$$

拿两个数算一遍：

| | norm(x) | scale | shift | m |
|---|---|---:|---:|---|
| 第 i − 1 步 | (1.0, −1.0) | 0.5 | 0.20 | (1.70, −1.30) |
| 第 i 步 | (0.9, −1.0) | 0.4 | 0.25 | (1.51, −1.15) |

Table: 两个数的调制与相对差（示意）

$$\delta = \frac{(0.19 + 0.15)/2}{(1.70 + 1.30)/2} = \frac{0.17}{1.5} = 0.11$$。

### 2. 换算：用多项式把输入差变成输出差

输入变了 11%，输出不一定也变 11%。TeaCache 事先跑一批 prompt，把每一步的输入差和真实的输出差都记下来，拟合一条四次曲线。推理时把 $$\delta$$ 代进去，得到输出变化的估计值 $$\text{poly}(\delta)$$。

![TeaCache 给 FLUX 拟合的四次多项式](/img/in-post/timestep-redundancy-caching-and-step-skipping-poly-curve.svg)

FLUX 的系数是 $$[498.7, -283.8, 55.9, -3.82, 0.264]$$，从最高次排到常数项。代入一个值：

$$
\text{poly}(0.05) = 0.0031 - 0.0355 + 0.1398 - 0.191 + 0.264 = 0.180
$$

使用这条曲线时要注意：

- **每个模型要单独拟合**。vLLM-Omni 的源码注释记录了一次教训：Z-Image 一度借用 Qwen-Image 的系数，估计出的变化只有实际的三分之一，跳得过多，后来重新拟合才改对。FLUX.2 目前也还是借用的系数，标着「未标定」。
- **超出拟合范围就不可信**。FLUX 的曲线在 $$\delta = 0$$ 时等于 0.26，不代表输入没变时输出会变 26%，只是曲线的端点没有数据约束。

### 3. 累积：到阈值就重新算一次

单看一步的变化不够，因为连着复用几步，误差会越积越多。TeaCache 把每步的估计值累加起来：

$$
\text{acc} \mathrel{+}= \text{poly}(\delta_i), \qquad \text{acc} \ge \tau \Rightarrow \text{全算，并把 acc 清零}
$$

阈值 $$\tau$$ 是用户唯一要调的量。取 $$\tau = 0.4$$ 走 9 步：第 0 步没有上一步可比，必须全算；之后每步按上式决定。

| 步 | $$\delta$$（示意） | $$\text{poly}(\delta)$$ | 累积 acc | 决定 |
|---:|---:|---:|---:|---|
| 1 | 0.32 | 0.695 | 0.695 | 全算，清零 |
| 2 | 0.22 | 0.275 | 0.275 | 复用 |
| 3 | 0.12 | 0.224 | 0.499 | 全算，清零 |
| 4 | 0.07 | 0.185 | 0.185 | 复用 |
| 5 | 0.05 | 0.180 | 0.366 | 复用 |
| 6 | 0.05 | 0.180 | 0.546 | 全算，清零 |
| 7 | 0.06 | 0.181 | 0.181 | 复用 |
| 8 | 0.09 | 0.199 | 0.380 | 复用 |

Table: TeaCache 阈值 0.4 下的逐步决定（δ 为示意值）

下面的动画逐步展示这 9 次前向里各个状态怎样变，最后三步是两张卡的情形，留到第七章讲：

{% include anim.html name="timestep-redundancy-caching-and-step-skipping-teacache-steps" title="TeaCache 每次前向的状态与决策的逐步演示（缩小为单卡 9 次前向 + 序列并行 2 卡，δ 为示意值）" %}

首步必须全算，这一点各引擎相同。末步是否强制，各家不同：vLLM-Omni 只强制第一步；xDiT 强制首末两步；SGLang 由模型配置给出可跳的区间，Wan2.1-T2V-14B 是第 1 步到倒数第 2 步。

### 4. 阈值决定了最多连跳几步

看上面的曲线：在常见范围内，$$\text{poly}(\delta)$$ 最低约 0.18。也就是**每复用一步，累积量至少涨 0.18**。阈值因此直接限定了连跳的步数：

| 阈值 | 最多连跳 | 加速比的天花板 | TeaCache 仓库给出的实际加速 |
|---:|---|---:|---:|
| 0.25 | 1 步（0.18 × 2 > 0.25） | 2× | 1.5× |
| 0.4 | 2 步（0.18 × 3 > 0.4） | 3× | 1.8× |
| 0.6 | 3 步（0.18 × 4 > 0.6） | 4× | 2.0× |

Table: TeaCache 在 FLUX 上的阈值、连跳步数与加速比

实际达不到天花板，因为只有中段能连跳满。把 28 步画出来就能看到：

![TeaCache 阈值 0.4 在 28 步里的累积量与决策](/img/in-post/timestep-redundancy-caching-and-step-skipping-accumulate.svg)

开头几步 $$\delta$$ 大，一步就过阈值，每步都得算；中段每算一步复用两步；结尾又变成隔一步算一步。合计全算 16 步，复用 12 步。

> [!NOTE] 三个容易混的「变化」
>
> - **输入差 $$\delta$$**：相邻两步的 $$m$$ 差多少，每步算一次，FLUX 上多在 0.05–0.3。
> - **估计的输出差 $$\text{poly}(\delta)$$**：由 $$\delta$$ 换算，FLUX 上多在 0.18–0.5。
> - **累积量 acc**：从上次全算起，把估计值加起来，它才和阈值比。
>
> FBCache、SeaCache 的阈值比的是别的量，所以**不同方法的阈值不能互相参照**：TeaCache 的 0.4 和 FBCache 的 0.05 没有可比性。

## 四、其他方法：换信号，或换复用方式

TeaCache 有两个不足：每个模型要拟合一组系数；输入差和输出差的对应关系并不总是准。后来的方法各换掉一个部件。

### 1. FBCache 与 DBCache：先算一点再判断

First-Block Cache 不猜了，**先把第 1 个 block 真的算出来**，看它的残差和上次全算时相比变了多少：

$$
\text{diff} = \frac{\text{mean}\,\lvert r^{(1)}_i - r^{(1)}_\text{上次全算} \rvert}{\text{mean}\,\lvert r^{(1)}_\text{上次全算} \rvert}, \qquad \text{diff} > \tau \Rightarrow \text{全算}
$$

它不需要拟合系数，因为第 1 个 block 的残差就是网络自己对这一步的反应。它也不用累积，因为比较的对象一直是上次全算的那一步。代价是每步至少算一个 block。

DBCache（Cache-DiT 库的核心方法）把它推广成两个参数：前 $$F_n$$ 个 block 用来判断，后 $$B_n$$ 个 block 在复用时也照常算，修正一部分误差。

![各方法在复用步里仍要计算的 block](/img/in-post/timestep-redundancy-caching-and-step-skipping-block-ranges.svg)

常用的默认值：diffusers 的 `FirstBlockCacheConfig` 阈值 0.05；SGLang 和 vLLM-Omni 的 Cache-DiT 用 F1B0、阈值 0.24，前 4 步固定全算，最多连续复用 3 步；xDiT 的预设用 $$F_n = 8$$、阈值 0.08，前 8 步固定全算。

### 2. MagCache：事先标定，运行时不算信号

第二章那张图里的幅度比，换一个 prompt 几乎不变：它由模型和步数安排决定，与画什么无关。MagCache 就用这一点，**跑一次、记下这条曲线，以后照着曲线决定**。

判断的方法是，把从上次全算起的幅度比连乘起来，看它离 1 有多远，再把这个距离逐步累加，作为误差的估计。超过预算，或者连续复用的步数到了上限，就重新算。用 diffusers 的默认参数（误差预算 0.06、最多连续复用 3 步、前 20% 固定全算）走一遍 FLUX：

![MagCache 默认参数在 FLUX 28 步上的决策](/img/in-post/timestep-redundancy-caching-and-step-skipping-magcache-walk.svg)

全算 14 步，正好省一半。这个结果是拿内置的 28 个数算出来的，没有跑模型。这也是 MagCache 独有的好处：**请求还没开始，就知道它要全算几步、大约多久**，服务的调度器可以据此安排，见[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)。

代价是不看内容。换模型、换采样器、换步数，都要重新标定或插值；遇到特别的 prompt，它也不会多算一步。标定本身便宜，论文用一个样本就够。

### 3. SeaCache：先滤掉噪声，再比较

TeaCache 比较的输入里，既有画面内容，也有噪声。早期噪声占了绝大部分，两步之间的差主要是噪声在变，不能反映内容变了多少。

去噪有一个规律：**先出现低频的轮廓和色块，再出现高频的边缘和纹理**。某一步里，哪些频率已经是内容、哪些还是噪声，可以由噪声比例 $$\sigma$$ 算出来。SeaCache（CVPR 2026）据此给每个频率一个权重：

$$
G(f) = \frac{(1 - \sigma)\, S(f)}{(1 - \sigma)^2 S(f) + \sigma^2}, \qquad S(f) = f^{-2}
$$

$$S(f)$$ 是自然图像的频谱规律：频率越高，能量越小。分母里 $$\sigma^2$$ 是噪声的能量。内容远强于噪声的频率，权重大；被噪声淹没的频率，权重接近 0。再除以平均值，让各步可以互相比较。

![SeaCache 在三个噪声水平下的滤波权重](/img/in-post/timestep-redundancy-caching-and-step-skipping-sea-filter.svg)

用法是：对输入做傅里叶变换，乘上权重，再变换回来，然后照 TeaCache 的办法求相对差、累积、比阈值。它不需要拟合多项式，公式里只有当前的 $$\sigma$$。

两个引擎已经接入：diffusers v0.44.0 的 `SeaCacheConfig`、vLLM-Omni v0.34.0 的 `--cache-backend sea_cache`，都以 Cosmos 3 视频模型为主要支持对象。vLLM-Omni 在 Cosmos 3 上把它列为首选的缓存方法。

### 4. 外推：不原样用，按趋势往前推

前面几种方法复用时，都把旧残差原样拿来。如果残差正在稳定地增大，原样用就总是偏小。**TaylorSeer** 存最近两次全算的残差，算出每步变化多少，再沿这个趋势往前推：

$$
r_i \approx r_a + (i - a) \cdot \frac{r_a - r_b}{a - b}
$$

$$a$$、$$b$$ 是最近两次全算的步。

![原样复用与一阶外推的误差对比](/img/in-post/timestep-redundancy-caching-and-step-skipping-extrapolate.svg)

例子里，外推把第 13 步的误差从 0.05 降到 0.015。但推得越远越不准，因为真实的曲线会拐弯。阶数越高，这个问题越严重。vLLM-Omni 的 MiniMax-H3 文档记录了一次实测：二阶外推、最多连续 6 步时，人物身上出现半透明的暗斑，关掉外推就正常；限制到连续 4 步没有出问题。

同一思路的变体有两个：

- **DMD calibrator**（Cache-DiT）：用指数函数而不是多项式去拟合趋势，文档称它在 flow matching 模型上更稳。这里的 DMD 是动态模态分解（Dynamic Mode Decomposition），不是[《少步模型》](/few-step-diffusion-models-after-distillation.html)里的分布匹配蒸馏。
- **Spectrum**（SGLang）：用切比雪夫多项式拟合特征随步数的变化，预测被跳过的步。

外推与信号是两个独立的选择。DBCache 决定跳不跳，TaylorSeer 决定跳了之后用什么值，可以一起用。

### 5. 十种方法的谱系

| 方法 | 年 | 缓存什么 | 怎样决定 | 复用方式 | 要不要标定 |
|---|---|---|---|---|---|
| **DeepCache** | 2023 | U-Net 的高层特征 | 固定间隔 | 原样 | 不要 |
| **FORA / Δ-DiT** | 2024 | attention、MLP 的输出，或中间 block | 固定间隔 | 原样 | 不要 |
| **PAB** | 2024 | 三类 attention 的输出 | 每类一个固定间隔 | 原样 | 要调间隔 |
| **AdaCache** | 2024 | 残差 | 残差的变化率 | 原样 | 不要 |
| **TeaCache** | 2024 | 整个 transformer 的残差 | 调制后的输入，多项式换算 | 原样 | 每模型一组系数 |
| **FBCache** | 2025 | 第 2 个 block 之后的残差 | 第 1 个 block 的残差 | 原样 | 不要 |
| **DBCache** | 2025 | 中间一段的残差 | 前 $$F_n$$ 个 block 的残差 | 原样或外推 | 不要 |
| **TaylorSeer** | 2025 | 残差和它的差分 | 固定间隔，或配合 DBCache | 外推 | 不要 |
| **MagCache** | 2025 | 残差 | 标定好的幅度比 | 原样 | 每模型 × 采样设置一条曲线 |
| **SeaCache** | 2026 | 残差 | 滤掉噪声后的输入 | 原样或外推 | 不要 |

Table: 跨步缓存方法的谱系

沿着时间看，有三个变化：

- **从固定间隔到看信号**。固定间隔在开头结尾也照跳，质量差。
- **从要标定到不要标定**。逐模型拟合系数很麻烦，也容易借错。
- **从原样复用到外推**。误差小一些，但连续步数要设上限。

选用时可以这样判断：

| 情况 | 先试 |
|---|---|
| 模型在 Cache-DiT 的支持名单里（FLUX、Qwen-Image、Wan、HunyuanVideo 等） | DBCache，F1B0，只调阈值 |
| 服务要提前知道每个请求多久 | MagCache |
| Cosmos 3 一类视频模型 | SeaCache |
| 引擎已有这个模型的系数 | TeaCache |

Table: 按情况选缓存方法

## 五、能快多少

### 1. 加速比的账

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的账是：DiT 的计算量 = 步数 × 每步的前向次数 × 一次前向的 FLOPs。缓存把步数拆成两部分：

$$
T \;\to\; T_\text{全算} + T_\text{复用} \cdot \epsilon, \qquad \text{加速比} = \frac{T}{T_\text{全算} + T_\text{复用} \cdot \epsilon}
$$

$$\epsilon$$ 是复用一步的相对成本：TeaCache、MagCache、SeaCache 约 0；FBCache 是 1/57；DBCache 是 $$(F_n + B_n)/57$$。

FLUX 28 步，全算 16 步、复用 12 步：

- TeaCache：$$28 / 16 = 1.75\times$$；
- FBCache：$$28 / (16 + 12/57) = 1.73\times$$；
- DBCache F8B8：$$28 / (16 + 12 \times 16/57) = 1.45\times$$。头尾多算几个 block 换质量，要付出这部分时间。

以[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)里 H100 编译后的 4.30 s 为基线，1.75 倍就是约 2.5 s。

### 2. FLUX 上的实测

下面这组数来自同一篇论文、同一张 L20，200 个 prompt，可以直接比较：

![FLUX.1-dev 50 步各方法的耗时与 PSNR](/img/in-post/timestep-redundancy-caching-and-step-skipping-latency-psnr.svg)

（数据来自 [EpaCache 论文](https://arxiv.org/abs/2608.29264) Table 1，PSNR 以 50 步全算的图为参照。）

28 步的数据来自 [MagCache 论文](https://arxiv.org/abs/2506.09045)，基线 14.26 s：

| 方法 | 耗时 | 加速 | PSNR ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| TeaCache，保守档 | 7.11 s | 2.0× | 20.1 | 0.27 |
| TeaCache，激进档 | 5.65 s | 2.5× | 18.2 | 0.35 |
| MagCache，保守档 | 5.53 s | 2.6× | 24.5 | 0.20 |
| MagCache，激进档 | 5.05 s | 2.8× | 21.4 | 0.26 |

Table: FLUX.1-dev 1024² 28 步的缓存实测（MagCache 论文 Table 1）

**说明**：

- **2 倍左右是常用的工作点**，3 倍以上 PSNR 掉得很快。
- **信号准，比多跳几步更重要**。同样省一半以上的时间，SeaCache 的 27.2 dB 比 TeaCache 的 20.8 dB 高出一大截，因为它把全算的步花在了真正变化大的地方。
- **不同来源的加速比差别很大**。xDiT 归档的测试里，单张 H20 编译后 5.02 s，TeaCache 降到 3.92 s（1.28×），FBCache 降到 2.09 s（2.4×），阈值没有注明。所以引用一个加速比时，要连阈值、步数一起看。

### 3. 和直接减步相比

复用一步，等于没有得到新的方向，沿用旧方向走过这一段，效果像是迈了一大步。那么何不直接把 50 步改成 25 步？

看上图灰色的两个点：直接减到 25 步，22.1 s，PSNR 17.7 dB；TeaCache 用 23.0 s 得到 20.8 dB，SeaCache 用 18.3 s 得到 27.2 dB。差别有两处：

- **减步是均匀地减**，首尾也一起变稀；缓存只在变化小的地方省。
- **缓存仍然按 50 个小步推进**。每一步的输入是新的，只有修正量是旧的。

不过两者省的是同一种余量。好的采样器已经把 50 步压到 20 多步，剩下能让缓存省的也就少了：vLLM-Omni 在 Z-Image-Turbo 上，同一个阈值，50 步能快 1.5 倍，25 步只快 1.1 倍。

### 4. 视频能省多少

| 模型与设置 | 方法 | 加速 | PSNR | 来源 |
|---|---|---:|---:|---|
| HunyuanVideo，480p、65 帧、50 步，A100 182.6 s | SeaCache δ = 0.19 | 2.0× | 32.4 | SeaCache 论文 |
| ^^ | TeaCache δ = 0.12 | 1.9× | 23.4 | ^^ |
| ^^ | SeaCache δ = 0.35 | 3.1× | 26.5 | ^^ |
| Wan2.1-1.3B，480p、50 步，A100 176.3 s | SeaCache δ = 0.2 | 2.1× | 26.6 | ^^ |
| ^^ | TeaCache δ = 0.09 | 2.0× | 20.8 | ^^ |
| Open-Sora-Plan，65 帧、**150 步** | TeaCache | 4.4× | 21.0 | TeaCache 论文 |

Table: 视频模型上的缓存实测

视频模型同样是 2–3 倍。最后一行的 4.4 倍经常被引用，但它的基线是 150 步，余量本来就大，不能推到 40 步的 Wan。

**本系列的例子 Wan2.2-A14B** 有两点不同：它只有 40 步，而且由两个专家接力（前 13 步高噪声，后 27 步低噪声），换专家之后要重新积累缓存（第七章）。按省一半估算，17.4 分钟能降到 9 分钟上下。没有找到公开的 A14B 实测，以自己测的为准。

### 5. 少步模型几乎省不下来

FLUX.1-schnell 只有 4 步，原因可以一条条数出来：

1. **固定全算的步已经占满**。Cache-DiT 在 SGLang、vLLM-Omni 里默认前 4 步固定全算，4 步的模型一步也轮不到复用。TeaCache 即使只保护首末两步，也只剩中间 2 步。
2. **每步变化太大**。步数少，每步就要迈得远。vLLM-Omni 记录的 Z-Image-Turbo，开头每步的变化就超过 20%，而它还是在 25–50 步下测的。
3. **蒸馏已经把余量用掉了**。蒸馏的目标就是让每一步都不可省略，见[《少步模型》](/few-step-diffusion-models-after-distillation.html)。

把阈值调到很高，确实能强行跳过一步，但 4 步跳 1 步等于少做四分之一的去噪，图通常明显变差。

**介于中间的 8–16 步模型可以试**，但要重新扫阈值，并且接受更小的收益。

引擎一般不会替你挡住这种误用。SGLang 只在分步掩码（SCM）上有步数限制，少于 8 步时只支持 4 步和 6 步，其他步数直接报错；DBCache 本身照常生效。所以「少步模型不开缓存」要写进服务自己的规则。

## 六、图变了多少

### 1. 像不像，和好不好

[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html#六图变了多少怎样判断)区分过两组指标：PSNR、SSIM、LPIPS 量的是和原图像不像；FID、ImageReward、VBench 量的是整体好不好。缓存的情况也是这样：

- **像不像**：FLUX 上 2 倍加速，TeaCache 约 20 dB，SeaCache 约 27 dB。20 dB 相当于每个像素平均差 25 个灰度级，构图可能还在，细节已经是另一张图。
- **好不好**：TeaCache 论文在 Open-Sora-Plan 上，PSNR 只有 21.0 dB，VBench 总分从 80.39 变成 80.32，几乎没掉。

所以缓存适合「只要一张好图」的场景。要求输出与某个基准一致的场景，例如回归测试、同一 seed 反复微调，就不能开。

总分没掉，不代表每张图都没问题。平均值会掩盖少数坏掉的图，要另外看最差的那一批。

### 2. 哪些地方先坏

| 现象 | 原因 | 对策 |
|---|---|---|
| 细纹理模糊、文字笔画粘连 | 结尾的步被跳过，细节没补完 | 末尾多保护几步；DBCache 加几个尾块 |
| 颜色、亮度整体偏移 | 中段连续跳太多，误差朝一个方向累积 | 降低阈值，限制连续复用的步数 |
| 出现暗斑、重影 | 外推推得太远 | 降低阶数，或关掉外推 |
| 构图与原图不同 | 开头的步被跳过 | 前几步固定全算 |
| 画面饱和或发灰 | CFG 两路混用了同一份缓存 | 每一路一份状态（第七章） |

Table: 跨步缓存的伪影、原因与对策

视频还要看时间上是否连贯。整段视频共用一个决策，所以各帧不会一帧算、一帧不算；但误差仍可能让物体的运动变慢、变少，单看截图发现不了，要播放起来看。

### 3. 阈值怎样定

阈值跟着「模型 × 分辨率 × 步数 × 采样器」走，换一项就要重测。做法是：

1. 固定几十个 prompt 和 seed，先存一组不开缓存的输出；
2. 扫 5 个左右的阈值，记录每个请求全算了几步、耗时、PSNR / LPIPS、总体指标；
3. 不看平均值，看最差的 10%，再找人盲评；
4. 选能通过盲评的最大阈值作为默认值，同时允许按请求关闭。

完整的评测流程见[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)。

> [!NOTE] Java 经验参照：降级开关
>
> 阈值看起来很像服务里的降级开关：压力一大就少做点事，个性化推荐换成热榜。
>
> 差别在于**用户看不看得出来**。降级时页面缺了一块，前端通常还会提示；这里用户拿到一张完整的图，只是手指多了一根、文字糊了一点，没有任何信号说明少算了 12 步。所以它不能「先上线、看监控再调」，必须在上线前把阈值测好。线上能看到的只有复用率，而复用率突然变高，往往是质量变差的前兆。

## 七、放进真实配置

单卡、单路、单请求时，一份缓存就够了。配置一复杂，问题都出在同一处：**缓存有几份，谁和谁必须一致**。

### 1. CFG：每一路一份状态

开了 CFG，每步要算两次前向：带 prompt 的一路和不带 prompt 的一路。两路的残差不同，变化也不同，所以残差、累积量、上一步的信号都要**各存一份**。

混用会怎样？CFG 的合成是

$$
v = v_\emptyset + w \,(v_c - v_\emptyset)
$$

如果其中一路误用了另一路的残差，$$v_c - v_\emptyset$$ 就错了，再乘上 $$w = 5$$ 左右，画面会饱和或发灰。

两路各自决定要不要全算，不需要同步，因为它们是两次独立的前向。

各引擎怎样区分两路：diffusers 在 pipeline 里用 `cache_context("cond")` 和 `cache_context("uncond")` 标明；vLLM-Omni 由 pipeline 在调用前标上 `cfg_branch`；SGLang 的 TeaCache 为负分支另存一套变量。把两路拼成一个 batch 一起算时，共用一个决策，也就只有一份状态。

### 2. Wan2.2 的双专家：换人就要清空

Wan2.2-A14B 在第 13 步换成低噪声专家。两个专家是两份不同的权重，**高噪声专家的残差不能给低噪声专家用**。所以每个专家都要有自己的状态，低噪声专家上场的第一步必须全算。

xDiT 给两个专家分别配置：高噪声专家前 4 步固定全算，低噪声专家前 2 步固定全算。SGLang 的 Cache-DiT 用 `cache_dit_params` 里的 `secondary` 字段单独设置第二个专家。

SGLang v1.0.1 的 TeaCache 还没有标定 Wan2.2 的系数，打开开关不会报错，也**不会加速**。先看日志确认真的跳了步，再谈收益。

### 3. 序列并行：所有卡的决定必须相同

序列并行把 token 分给几张卡，每张卡只看到自己那一份，算出的 $$\delta$$ 就各不相同。如果各判各的，一张卡决定全算，进入 attention 等着和别人交换数据；另一张卡决定复用，直接跳过。前者永远等不到，于是**卡死**。

所以判断之前要先通气，有两种办法：

| 办法 | 怎样做 | 谁在用 |
|---|---|---|
| 平均信号 | 分子、分母各在组内求平均，再相除、比阈值 | vLLM-Omni TeaCache、xDiT、SGLang 的 Cache-DiT |
| 统一决定 | 各判各的，再取 MAX：有一张卡要全算，就都全算 | vLLM-Omni SeaCache、diffusers SeaCache |

Table: 多卡下统一决策的两种办法

第三章动画的最后三步画的就是第一种。两种办法都只传几个字节，几乎没有代价。残差本身不用同步，每张卡存自己那份 token 的就行。

diffusers 的 FBCache、MagCache 没有做这一步。用它们配合序列并行时，要自己加同步，或改用 Cache-DiT。

> [!NOTE] Java 经验参照：各实例自己判断
>
> 无状态服务的多个实例各自按本地指标限流、熔断，是后端的常规做法，最多统计上略有出入。
>
> 这里不行。几张卡在合作算同一个请求，少一个参与者，集合通信就无法完成，结果不是略有误差，而是整组卡死。好在分歧只来自各卡看到的 token 不同，每步同步一两个标量就能消除，用不着协调者或分布式锁。

### 4. PipeFusion 与流水线并行

流水线并行时，一次前向分散在几张卡上，每张卡只有一段 block，「整个 transformer 的残差」不在任何一张卡上。所以普通的缓存与它互斥：vLLM-Omni 的 Cosmos 3 在启动时就拒绝同时打开，xDiT 要改用专门的 `--cache_method pipefusion`。两种并行的原理见[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)。

### 5. offload、编译与 CUDA graph

- **逐层 offload 可以叠加，还能多省一份**。复用的步不用算那些 block，也就不用把它们的权重搬上卡。预取线程不知道下一步会不会跳，所以复用之后的第一层可能要现搬，慢一点。
- **`torch.compile` 可以叠加**，但判断写成 Python 的 if，会把计算图截断。所以常见做法是只编译单个 block（区域编译），把判断留在外面。
- **breakable CUDA graph 与 Cache-DiT 互斥**。录好的图每次都从头放到尾，没有办法中途跳过。步多的模型选缓存，步少的模型选 CUDA graph，正好互补。

### 6. CFG gating：另一种冗余

CFG 的两路之差 $$v_c - v_\emptyset$$ 决定画面朝 prompt 靠多紧。到了后半程，这个差变化不大，可以不再算无条件那一路，直接沿用最后一次的差。

SGLang 的采样参数 `cfg_gate_step` 控制从哪里开始：0.5 表示后一半的步不算无条件分支，1.0（默认）表示不启用。以 Wan2.2 的 40 步为例，原本 80 次前向，后 20 步各省一次，省 25%。

它和跨步缓存省的不是同一部分，原理上可以叠加，误差也会叠加，要放在一起评测。启用 CFG 并行时它不生效，因为无条件分支已经在另一张卡上并行算了，省掉也不会更快。

## 八、引擎里怎样实现

### 1. 有哪些状态

把前面讲过的状态列在一起。出错时，多半是「有几份」或「何时清」弄错了：

| 状态 | 大小（FLUX 1024²） | 有几份 | 什么时候更新 | 弄错的后果 |
|---|---|---|---|---|
| 缓存的残差 | 27 MiB | 每路 CFG、每个专家一份；多卡时每卡存自己那片 | 全算的步 | 两路混用：饱和或发灰 |
| 上一步的信号 | TeaCache、SeaCache 存一份输入；FBCache 存第 1 个 block 的残差，27 MiB | 同上 | TeaCache 每步；FBCache 全算的步 | 比较的对象不对，判断失准 |
| 累积量 | 一个数 | 同上 | 每步累加，全算时清零 | 忘了清零：再也不复用 |
| 步数计数 | 一个数 | 同上 | 每步 | 首尾没保护到，构图或细节坏 |
| 前几次的残差（外推用） | 每多一阶多 27 MiB | 同上 | 全算的步 | 外推发散 |
| 多项式系数或幅度曲线 | 5 个或 28 个数 | 每个模型一组，所有请求共用 | 离线标定，运行时不变 | 借用别的模型的：多跳或少跳 |

Table: 跨步缓存要维护的状态

前五行都属于**单个请求**。上一个请求的残差如果留给了下一个请求，第一步就会加上一张不相干的图的残差。所以请求开始或结束时必须清空，这是最常见的一类 bug。

### 2. 套在模型外面的 hook

四个引擎的做法相同：不改模型代码，在 forward 外面包一层。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：跨步缓存 hook 的结构：进入前取出状态、算信号并决定，全算则保存残差，复用则输出 = 输入 + 缓存残差，请求边界清空状态
flowchart TB
    subgraph HOOK["包在 transformer.forward 外面的 hook"]
        direction TB
        PRE["<b>进入前</b><br/>• 按 CFG 分支取出状态<br/>• 算信号，多卡时先同步<br/>• 累积，和阈值比"] --> DEC{"全算？"}
        DEC -- "是" --> RUN["<b>调用原来的 forward</b><br/>跑所有 block"] --> SAVE["<b>更新状态</b><br/>• 残差 = 输出 − 输入<br/>• 累积量清零"]
        DEC -- "否" --> REUSE["<b>复用</b><br/>输出 = 输入 + 缓存残差（或外推值）"]
    end
    STATE["<b>状态，每路 CFG 一份</b><br/>• 残差、上一步的信号<br/>• 累积量、步数计数"] <--> PRE
    SAVE --> STATE
    STATE --> REUSE
    RESET["<b>请求边界清空</b><br/>• SGLang、vLLM-Omni、xDiT：请求开始时<br/>• diffusers：pipeline 结束时"] --> STATE

    classDef st fill:#eef6ff,stroke:#5b8fd6,color:#222
    class STATE,RESET st
```

hook 挂在哪里，取决于信号在哪里。TeaCache 的信号在进 block 之前就有，挂在整个 transformer 上；FBCache 要先算第 1 个 block，就在每个 block 上各挂一个：第 1 个负责判断，中间的负责「要跳就直接返回」，最后一个负责保存残差。这些 hook 共用一份状态，diffusers 用 `StateManager` 管理：

![First Block Cache 的 StateManager、两份状态与 hook 的读写字段（diffusers v0.44.0）](/img/in-post/timestep-redundancy-state-manager.svg)

**说明**：

- **按名字取状态**。`cache_context("cond")` 设定当前的名字，`get_state()` 按名字找，第一次出现时新建一份。
- **两路各自决定**。图里同一步，cond 复用、uncond 全算，只有全算的一侧改写三个张量。
- **比较对象是上次全算的步**。复用的步不更新 `head_block_residual`，所以误差不会在不知不觉中越走越远。

### 3. 用起来是什么样

```python title="FBCache：只有一个阈值（diffusers v0.44.0）"
import torch
from diffusers import FluxPipeline, FirstBlockCacheConfig

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev", dtype=torch.bfloat16
).to("cuda")
pipe.transformer.enable_cache(FirstBlockCacheConfig(threshold=0.05))
image = pipe(prompt, num_inference_steps=28).images[0]
pipe.transformer.disable_cache()   # 关掉，回到逐步全算
```

```python title="MagCache：用内置的 FLUX 幅度比（diffusers v0.44.0）"
from diffusers import MagCacheConfig
from diffusers.hooks.mag_cache import FLUX_MAG_RATIOS

pipe.transformer.enable_cache(
    MagCacheConfig(mag_ratios=FLUX_MAG_RATIOS, num_inference_steps=28)
    # 默认 threshold=0.06, max_skip_steps=3
)
```

服务端可以按请求开关。SGLang 接受下面的请求参数，设置不同的请求不会合到同一个 batch 里：

```python title="按请求打开 Cache-DiT（SGLang v1.0.1，OpenAI 兼容接口）"
client.images.generate(
    model="Qwen/Qwen-Image",
    prompt=prompt,
    extra_body={
        "enable_cache_dit": True,
        "cache_dit_params": {"residual_diff_threshold": 0.12},
    },
)
```

### 4. 四个引擎的开关

| | diffusers v0.44.0 | SGLang v1.0.1 | vLLM-Omni v0.34.0 | xDiT 0.8.0 |
|---|---|---|---|---|
| 怎样打开 | `transformer.enable_cache(…Config(…))` | `--enable-cache-dit`、`--enable-teacache`、`--enable-spectrum` | `--cache-backend` + `--cache-config`（JSON） | `--cache_method` + `--cache_config` |
| TeaCache | — | 只有 Wan2.1 生效；FLUX、Qwen-Image 未接，Wan2.2 未标定 | 有，内置十几个模型的系数 | 有，FLUX.1 |
| FBCache / DBCache | `FirstBlockCacheConfig` | Cache-DiT | Cache-DiT | `fbcache`、`dbcache` |
| MagCache | `MagCacheConfig`，可自己标定 | — | `mag_cache` | — |
| SeaCache | `SeaCacheConfig`，主要支持 Cosmos 3 | — | `sea_cache`，主要支持 Cosmos 3 | — |
| 外推 | `TaylorSeerCacheConfig` | TaylorSeer、DMD、Spectrum | TaylorSeer | TaylorSeer，默认开 |
| 只缓存 attention | `PyramidAttentionBroadcastConfig`、`FasterCacheConfig` | — | — | — |
| 按请求开关 | 自己调用 `enable_cache` / `disable_cache` | 可以 | 服务级；MiniMax-H3 可以按请求 | 命令行一次一个配置 |

Table: 跨步缓存在四个引擎里的开关

[Cache-DiT](https://github.com/vipshop/cache-dit) 是独立的库，SGLang、vLLM-Omni、xDiT 都集成了它。对已支持的模型，它通常是第一选择：不用标定，三个引擎的参数名也一致。

## 九、本文小结

| 项 | 规则 | 数字 |
|---|---|---|
| 冗余在哪 | 中段相邻步几乎重复，首尾要保护 | FLUX 残差幅度比：开头 1.21，中段 ≈ 1.0，结尾 0.89 |
| 缓存什么 | 残差 = 输出 − 输入 | FLUX 27 MiB |
| 骨架 | 便宜的信号 → 累积 → 到阈值就全算 | TeaCache 每复用一步至少涨 0.18，阈值 0.4 最多连跳 2 步 |
| 选信号 | 输入（TeaCache）、首块（FBCache）、标定曲线（MagCache）、滤噪后的输入（SeaCache） | 阈值尺度各不相同，不能互相参照 |
| 外推 | 误差更小，但连续步数要设上限 | 二阶外推连续 6 步出过暗斑，4 步正常 |
| 能快多少 | 加速比 ≈ 总步数 ÷ 全算步数 | FLUX 28 步全算 16 步：1.75 倍；视频 2–3 倍 |
| 图变多少 | 多半是另一张图，总体质量基本不变 | 约 2 倍加速：TeaCache 20 dB，SeaCache 27 dB |
| 少步模型 | 不开 | 默认前 4 步固定全算，4 步模型一步都省不了 |
| CFG、双专家 | 每路、每个专家一份状态 | 混用：饱和或发灰 |
| 多卡 | 判断前先同步 | 不同步：集合通信卡死 |

Table: 跨步缓存的规则与数字小结

**落地顺序**：

1. 先做完[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)里不改公式的优化，存好一组固定 prompt、固定 seed 的输出；
2. 看步数：少于 10 步不开；20 步以上再往下做；
3. 打开引擎现成的 Cache-DiT，用默认参数跑一遍，在日志里确认真的跳了步；
4. 扫阈值，看最差的 10%，重点看文字、手指和结尾的细节；视频要播放起来看；
5. 开了 CFG、多卡、双专家的，各测一遍，确认没有偏色、没有卡死；
6. 按请求留一个关闭的开关。

缓存省的是 28 步里的重复劳动，上限是 2–3 倍。想要快十倍，就得让模型本身只需要几步，这要靠蒸馏，见[《少步模型》](/few-step-diffusion-models-after-distillation.html)。

## 十、自测

1. FLUX 28 步，TeaCache 和 FBCache 都复用 12 步，加速比各是多少？差别来自哪里？

   <details markdown="1">
   <summary>答案</summary>
   TeaCache 复用一步几乎不花时间：$$28 / 16 = 1.75\times$$。FBCache 在复用的步里仍要算第 1 个 block：$$28 / (16 + 12/57) = 1.73\times$$。这点代价换来的是不用给每个模型拟合系数。详见[第五章](#五能快多少)。
   </details>

2. 为什么缓存残差，而不缓存输出？

   <details markdown="1">
   <summary>答案</summary>
   采样器每步都会更新输入，输出跟着变；网络加上去的修正量（残差）变得慢。用新输入加旧残差，误差只来自残差的变化；直接用旧输出，等于这一步没有往前走。详见[第二章](#二相邻两步哪里像该缓存什么)。
   </details>

3. TeaCache 阈值 0.4 时最多连续复用几步？加速比的天花板是多少，为什么实际只有约 1.8 倍？

   <details markdown="1">
   <summary>答案</summary>
   FLUX 的多项式最低约 0.18，每复用一步累积量至少加 0.18：两步后 0.36，仍小于 0.4；第三步到 0.54，必须全算。所以最多连跳 2 步，每 3 步至少算 1 步，天花板 3 倍。实际低于它，因为开头和结尾变化大，一步就接近或超过阈值，只有中段能连跳满。详见[第三章](#三teacache把决策走一遍)。
   </details>

4. 一个 CFG 模型开了缓存后画面饱和、发灰，关掉就正常。最可能错在哪里？

   <details markdown="1">
   <summary>答案</summary>
   两路 CFG 共用了一份状态，一路用了另一路的残差，$$v_c - v_\emptyset$$ 出错，又被引导系数放大。应当按 CFG 分支各存一份。详见[第七章](#七放进真实配置)。
   </details>

5. 4 张卡序列并行，开了 FBCache 后偶尔卡死。为什么？怎样修？

   <details markdown="1">
   <summary>答案</summary>
   每张卡只有四分之一的 token，算出的 diff 不同。接近阈值时，有的卡决定全算，进入 attention 等着交换数据；有的卡决定复用，不参加，前者就一直等下去。修法是先在组内对分子、分母求平均再判断，或把各卡的决定取 MAX。详见[第七章](#七放进真实配置)。
   </details>

6. 服务的调度器想提前知道每个请求要多久，选哪种缓存？代价是什么？

   <details markdown="1">
   <summary>答案</summary>
   MagCache。它的决策只取决于标定好的曲线和参数，与 prompt 无关，请求开始前就能算出全算几步，例如 FLUX 28 步默认是 14 步。代价是不看内容，换模型、采样器、步数都要重新标定。详见[第四章](#四其他方法换信号或换复用方式)。
   </details>

7. 把 FLUX 从 50 步减到 25 步，和用缓存跳过一半的步，耗时差不多，图有什么不同？

   <details markdown="1">
   <summary>答案</summary>
   直接减步在首尾也同样变稀，25 步与原图的 PSNR 是 17.7 dB。缓存把省下的步集中在变化小的中段，而且仍按 50 个小步推进，每步的输入都是新的：TeaCache 是 20.8 dB，SeaCache 用更短的时间达到 27.2 dB。详见[第五章](#五能快多少)。
   </details>

[^q0]: 约 12 步可以复用，全算 16 步，$$28 / 16 = 1.75\times$$，与 TeaCache 仓库给出的 1.8 倍一致。H100 上编译后 4.30 s 的基线，降到约 2.5 s。复用的步集中在中段，因为那里相邻两步几乎重复。详见[第三章](#三teacache把决策走一遍)、[第五章](#五能快多少)。

[^q1]: 没有找到阈值 0.4 的公开数据；28 步、2 倍加速这一档，MagCache 论文测得 TeaCache 的 PSNR 是 20.1 dB、LPIPS 0.27。这已经是细节不同的另一张图，但总体质量指标通常变化不大。最先坏的是细纹理和文字笔画（结尾的步被跳过），其次是整体颜色偏移（中段连续跳太多）。详见[第六章](#六图变了多少)。

[^q2]: 三个原因：首尾和预热的步必须全算，Cache-DiT 默认前 4 步固定全算，4 步的模型一步也轮不到复用；步数少，每步变化就大，信号容易过阈值；蒸馏已经把可省的余量用掉了。强行跳过，图会明显变差。详见[第五章](#五能快多少)。
