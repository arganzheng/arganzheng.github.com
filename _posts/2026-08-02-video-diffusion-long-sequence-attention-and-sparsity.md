---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（07）：视频的稀疏 attention——让一次前向少算一些"
subtitle: "Sparse Attention for Video Diffusion: Which Tokens Can Be Skipped, and What It Saves"
tags: [Diffusion, Video Generation, DiT, Attention, Sparse Attention, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-08-02
---

> **更新 @2026-12-30**：本文引用的是 diffusers v0.44.0（2026-12-29 发布）、SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）、xDiT 0.8.0（2026-11-13 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)用 8 张 H100 把 Wan2.2 从 1041.5 秒降到 155.1 秒，但总的计算量一点没少，只是分给了更多的卡。这一篇讲怎样让计算量本身变少。

视频模型七成的计算在 attention 上：几万个 token，每个都要和其他所有 token 算一次分数。可是训练好的模型里，大部分分数接近零，尤其是隔得很远的帧、离得很远的位置。**稀疏 attention** 就是不去算这些分数。难处有两个：不算之前，怎么知道哪些可以不算？挑出来之后，GPU 怎样才能真的跳过它们？

本篇要回答的核心问题是：

> **Wan2.2 生成 5 秒 720p，一次前向里 attention 占几成？视频加长到 4 倍，它涨多少？[^q0] attention 只算 30%，整段视频能快几倍，为什么远不到 3 倍？[^q1] 换成 4 步、8 步的少步模型，还能用哪种稀疏？[^q2]**

## 一、总览

本篇先算账：视频有多少 token，attention 为什么成了大头，显存又卡在哪里。然后看哪些 token 可以不看，各种方法怎样挑。挑好了，还要让 GPU 能整块跳过。最后算端到端能快多少，以及它和少步、多卡、更长的视频怎样配合。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先算出 attention 是大头，再挑出可以不看的 token，让 kernel 整块跳过，最后算端到端的收益
flowchart TB
    subgraph GL["视频的账（第二到四章）"]
        direction TB
        C2["<b>视频有多少 token（第二章）</b><br/>• 3D VAE 把时间压 4 倍<br/>• 5 秒 720p：75,600 个 token"]
        C3["<b>attention 什么时候成为大头（第三章）</b><br/>• 分界点约 6d 个 token<br/>• 帧数 4 倍，attention 16 倍"]
        C4["<b>显存（第四章）</b><br/>• 分数矩阵存不下，一层 425 GiB<br/>• 激活和 VAE 随帧数上涨"]
        C2 -->|"token 数进了平方项"| C3
        C3 -->|"平方项在显存上更早撞墙"| C4
    end
    subgraph GS["让 attention 少算（第五、六章）"]
        direction TB
        C5["<b>哪些 token 可以不看（第五章）</b><br/>• 分数集中在同一帧、同一位置、近处的帧<br/>• 每次现场挑：SVG、SVG2、SpargeAttention<br/>• 固定规则：Radial、STA<br/>• 训练出来：VSA、VDN"]
        C6["<b>怎样让 GPU 真的跳过（第六章）</b><br/>• kernel 只能整块跳<br/>• 重排 token，让要算的聚成方块<br/>• 稀疏度都是 90%，速度从 0.86 倍到 10 倍"]
        C5 -->|"挑出来的格子要能整块跳"| C6
    end
    C7["<b>端到端能快多少（第七章）</b><br/>• 剩下的线性层决定上限<br/>• 前几步要全算，少步模型只能靠训练<br/>• 和 8 bit、多卡叠加；更长的视频"]
    C8["<b>四个引擎里的支持（第八章）</b><br/>• 后端名与参数<br/>• 和 Ring、编译的冲突"]
    C4 -->|"全 3D attention 换不掉，只能少算"| C5
    C6 -->|"kernel 快了，整段视频快多少"| C7
    C7 -->|"落到参数"| C8
    classDef gl fill:#e3f2fd,stroke:#1565c0;
    classDef gs fill:#e8f5e9,stroke:#2e7d32;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class C2,C3,C4 gl;
    class C5,C6 gs;
    class C7,C8 other;
```

**说明**：

- **token 数**：由分辨率和帧数直接算出来（[第二章](#二视频有多少-token)）。
- **attention 成为大头**：图像占两成，视频占七成；核心问题第一问的答案在这里（[第三章](#三attention-什么时候成为大头)）。
- **显存**：没有 FlashAttention，视频模型根本跑不起来（[第四章](#四显存先撞上哪堵墙)）。
- **哪些 token 可以不看**：现场挑、固定规则、训练得到，三类方法（[第五章](#五哪些-token-可以不看)）。
- **让 GPU 真的跳过**：稀疏模式和 token 的排列顺序要一起设计（[第六章](#六怎样让-gpu-真的跳过)）。
- **端到端**：核心问题第二问和第三问的答案在这里（[第七章](#七端到端能快多少)）。
- **引擎**：稀疏后端大多要在启动时选定（[第八章](#八四个引擎里的支持)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 视频有多少 token | 3D VAE<br/>切块<br/>六个视频配置 |
| 三 | attention 什么时候成为大头 | 分界点的推导<br/>帧数与分辨率 |
| 四 | 显存先撞上哪堵墙 | 分数矩阵、激活、VAE 解码 |
| 五 | 哪些 token 可以不看 | 为什么不把时间和空间拆开<br/>三种结构<br/>七种方法<br/>运行时多出来的状态 |
| 六 | 怎样让 GPU 真的跳过 | 整块跳过<br/>重排的例子<br/>索引表<br/>kernel 实测 |
| 七 | 端到端能快多少 | 加速上限<br/>前几步全算<br/>少步模型<br/>叠加<br/>更长的视频 |
| 八 | 四个引擎里的支持 | 后端与参数、互斥关系 |
| 九 | 本文小结 | 规则、数字、落地顺序 |
| 十 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、视频有多少 token

### 1. 3D VAE：每 4 帧压成一帧

图像的 VAE 只压空间，长宽各 8 倍。视频的 3D VAE 还压时间，每 4 帧合成 1 个 latent 帧。第一帧例外，它单独成一个：

![9 帧视频变成 3 个 latent 帧](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-causal-vae.svg)

所以 $$F$$ 帧视频有 $$\frac{F-1}{4} + 1$$ 个 latent 帧，81 帧是 21 个。

第一帧单独处理，是因为这里用的是**因果卷积**：算某一帧时只看它和它前面的帧。这带来两个好处：

- 一张图可以当成只有一帧的视频，图像和视频能放在一起训练；
- 解码时可以按时间一段一段地来，不用等整段视频。[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)的时间分块、[《自回归视频》](/autoregressive-video-generation-kv-cache-and-sessions.html)的边算边放都靠它。

压缩率按位置算是 $$4 \times 8 \times 8 = 256$$ 倍。按数值个数算要打折：像素有 3 个通道，latent 有 16 个，所以是 $$256 \times 3 / 16 = 48$$ 倍。

### 2. 切块：一个 token 管多大一块视频

DiT 再把 latent 每 $$2 \times 2$$ 个位置合成一个 token，时间上不合并。于是一个 token 对应原视频里 4 帧 × 16 × 16 像素的一小块：

$$
N = \underbrace{\frac{H}{16} \cdot \frac{W}{16}}_{\text{一帧的 token}} \cdot \underbrace{\left(\frac{F-1}{4} + 1\right)}_{\text{latent 帧}}
$$

代入 720×1280、81 帧：$$45 \times 80 = 3600$$，再乘 21，得到 75,600。一张 1024² 的图是 4096 个，所以 **5 秒 720p 的视频相当于 18.5 张图的 token**，attention 则是 $$18.5^2 \approx 340$$ 倍。

### 3. 六个视频配置

| 模型 | 输出 | latent | $$N$$ | 文本怎样接入 | 一次前向的 FLOPs |
|---|---|---|---:|---|---|
| Wan2.1-1.3B | 480×832×81 | 60×104×21 | 32,760 | cross-attention | 0.08 P + 0.20 P（attention 占 71%） |
| Wan2.1 / 2.2-14B | 480×832×81 | 60×104×21 | 32,760 | cross-attention | 0.79 P + 0.88 P（53%） |
| **Wan2.2-A14B** | **720×1280×81** | **90×160×21** | **75,600** | cross-attention | **1.8 P + 4.7 P（72%）** |
| CogVideoX-5B | 480×720×49 | 60×90×13 | 17,776 | 拼进序列，226 个 | — |
| HunyuanVideo-13B | 720×1280×129 | 90×160×33 | 119,056 | 拼进序列，256 个 | 1.6 P + 10.5 P（87%） |
| MiniMax-H3 | 768×1344×345，带音频 | 48×84×102 | 约 104,000 | 拼进序列 | — |

Table: 六个视频配置的 token 数与一次前向的计算量（FLOPs 一列是线性项 + attention；有 CFG 的模型每步跑两次前向；MiniMax-H3 的时间压缩方式不同，不套上面的公式）

Wan2.2-A14B 有两个 14B 的专家，前 13 步用高噪声专家，后 27 步用低噪声专家。每次前向只用一个，所以单次的账和 Wan2.1-14B 一样。文本不论怎样接入，几百个 token 相对几万个都可以忽略。

## 三、attention 什么时候成为大头

### 1. 分界点：大约 6d 个 token

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)把一次前向的计算分成两项：线性层 $$2 P_\text{tok} N$$，attention $$4 L N^2 d$$。其中 $$P_\text{tok}$$ 是每个 token 经过的参数量，$$L$$ 是层数，$$d$$ 是隐藏维度。两项相除：

$$
\frac{\text{attention}}{\text{线性}} = \frac{4 L N^2 d}{2 P_\text{tok} N} = \frac{2 N d}{P_\text{tok}/L} \approx \frac{2 N d}{12 d^2} = \frac{N}{6d}
$$

$$P_\text{tok}/L$$ 是一层的参数量，标准的 Transformer 层约 $$12d^2$$。Wan 多一个 cross-attention，但 FFN 比 $$4d$$ 小，合起来约 $$11.4d^2$$，差别不大。

把 Wan2.2 的数字代进去（$$P_\text{tok} = 12\text{B}$$，$$L = 40$$，$$d = 5120$$）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Wan2.2 720p 81 帧一步的计算量：75,600 个 token 分别进线性项和 attention，attention 占 72%
flowchart TB
    V["视频 720 × 1280 × 81 帧"] --> LAT["latent 90 × 160 × 21"]
    LAT --> TOK["N = 45 × 80 × 21 = 75,600 个 token"]
    TOK --> LIN["<b>线性项 $$2 P_\text{tok} N$$</b><br/>• 2 × 12B × 75,600<br/>• 1.8 PFLOPs（28%）"]
    TOK --> ATT["<b>attention $$4 L N^2 d$$</b><br/>• 4 × 40 × 75,600² × 5120<br/>• 4.7 PFLOPs（72%）"]
    LIN --> STEP["<b>一步：6.5 PFLOPs × CFG 两次</b><br/>• 13 PFLOPs，H100 估算 29 s<br/>• 40 步 19.5 分钟"]
    ATT --> STEP
    classDef tok fill:#e3f2fd,stroke:#1565c0;
    classDef att fill:#ffcdd2,stroke:#c62828;
    classDef lin fill:#fff3e0,stroke:#ef6c00;
    class TOK tok
    class ATT att
    class LIN lin
```

所以 **token 数超过 $$6d$$，attention 就成了大头**：

| 模型 | $$d$$ | 分界点 $$6d$$ | 实际 $$N$$ | attention 占比 |
|---|---:|---:|---:|---:|
| SD3-medium | 1536 | 9K | 4.4K | 32% |
| FLUX.1-dev | 3072 | 18K | 4.6K | 20% |
| Wan 14B，480p | 5120 | 31K | 33K | 53% |
| Wan 14B，720p | 5120 | 31K | 76K | 72% |
| HunyuanVideo，720p | 3072 | 18K | 119K | 87% |

Table: 五个模型的分界点与 attention 占比

$$d$$ 越大，分界点越远。同样的 token 数，隐藏维度大、层数少的模型线性层更重，稀疏 attention 对它的帮助也更小。

### 2. 帧数和分辨率

Wan 720p，只改帧数：

| 帧数 | latent 帧 | $$N$$ | 线性项 | attention | 占比 | 每步（估算） | 40 步 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 5 | 18,000 | 0.43 P | 0.27 P | 38% | 3.1 s | 2.1 min |
| 49 | 13 | 46,800 | 1.1 P | 1.8 P | 62% | 13.1 s | 8.7 min |
| **81** | **21** | **75,600** | **1.8 P** | **4.7 P** | **72%** | **29 s** | **19.5 min** |
| 129 | 33 | 118,800 | 2.9 P | 11.6 P | 80% | 65 s | 43 min |
| 161 | 41 | 147,600 | 3.5 P | 17.8 P | 83% | 96 s | 64 min |

Table: Wan 14B 720p 不同帧数的计算量（单张 H100，利用率按 0.45 估算，每步两次前向；81 帧官方实测是每步 26 s）

从 17 帧到 129 帧，latent 帧是 6.6 倍：线性项 6.6 倍，attention 44 倍，每步 21 倍。

分辨率涨得更快：长宽各翻倍，token 4 倍，attention 16 倍。1080p、81 帧有 168,840 个 token，attention 占 85%，40 步约 82 分钟。

> [!NOTE] Java 经验参照：嵌套循环里的查询
>
> attention 像一个 $$O(n^2)$$ 的接口：数据少时没人在意，数据一多就垮。
>
> 有两处不同。一是后端的 N+1 查询可以改写成一次 `IN` 查询，阶数降下来；这里的平方来自模型结构，系统侧只能少算一部分。二是用户看不见：把视频从 5 秒改成 20 秒，直觉是贵 4 倍，实际 attention 贵 16 倍，加上线性项，每步贵 12.6 倍。所以计费和限流要看分辨率 × 帧数 × 步数，不能看请求数，见[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)。

## 四、显存先撞上哪堵墙

### 1. 分数矩阵：根本存不下

attention 的分数矩阵是每个 head 一个 $$N \times N$$。Wan 有 40 个 head，bf16 每个数 2 字节：

$$
40 \times 75600^2 \times 2 \text{ 字节} = 425 \text{ GiB}
$$

这只是一层，已经超过五张 H100。所以视频模型只能用 FlashAttention 一类的算法：切成小块，边算边累加，从不存下整个矩阵。**在视频上它是能不能跑的前提，不只是快慢**。

这也限制了稀疏的做法：「先把分数全算出来，再把小的去掉」行不通，必须在算之前就决定跳过哪些。

### 2. 激活：随帧数线性上涨

不存分数矩阵之后，一层的激活峰值大约是 10 份 $$[N, d]$$ 的张量。[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)逐项列过：残差、归一化后的副本、Q、K、V、输出、FFN 的中间结果等。

- 81 帧：$$10 \times 75600 \times 5120 \times 2$$ 字节 = 7.2 GiB，CFG 两份拼成一个 batch 是 14.4 GiB；
- 129 帧：22.7 GiB。

加上一个专家的权重 26.6 GiB，81 帧是 41 GiB，80 GB 的卡还放得下；两个专家同时放是 53.2 GiB，就很紧了。

### 3. VAE 解码：最高的一个峰

3D VAE 解码如果不分块，Wan 720p 81 帧要 107 GiB，HunyuanVideo 129 帧要 227 GiB，比 DiT 高得多。必须按时间和空间分块，或者切到多张卡上（[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html)）。

它也占时间：单卡约 7 s。DiT 要跑十几分钟时不显眼，等 DiT 被多卡和少步压到几十秒以内，它就占到一成以上。

## 五、哪些 token 可以不看

### 1. 为什么不把时间和空间拆开

最直接的省法是把一次大的 attention 拆成两次小的：先在每一帧内部算，再在每个位置上跨帧算。2024 年上半年以前的视频模型多是这样做的（Make-A-Video、AnimateDiff、早期的 Open-Sora）。Wan 720p 上比一比：

- 全 3D attention：$$75600^2 = 5.7 \times 10^9$$ 对；
- 拆开：$$3600^2 \times 21 + 3600 \times 21^2 = 2.7 \times 10^8$$ 对，少 21 倍。

可是之后的主流模型（HunyuanVideo、Wan、CogVideoX）都回到了全 3D attention，因为拆开的质量差：物体跨帧变形、闪烁，大幅运动学不好。原因可以从连接关系看出来。一个球从第 1 帧的左边滚到第 2 帧的右边，既换了帧又换了位置。拆开之后，这两个 token 没有直接的联系，只能靠两层接力传递。

稀疏 attention 走的是中间路线：**原则上谁都可以看谁，但只算分数大的那部分**。

### 2. 分数集中在哪里

训练好的模型，分数不是均匀分布的：

![视频 DiT 稠密 attention 的三种结构](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-dense-attention-structures.svg)

- **有的 head 主要看同一帧**，负责一帧之内的内容（spatial head）；
- **有的 head 主要看各帧的同一位置**，负责前后连贯（temporal head）；
- **总体上，帧隔得越远，分数越低**。

下面的方法都在利用这三种结构，区别在于什么时候、由谁来决定哪些可以不算：

| 类别 | 方法 | 怎样决定 |
|---|---|---|
| 每次现场挑 | SVG、SVG2、SpargeAttention | 看当前这一步的 Q、K |
| 固定规则 | Radial、STA | 由形状决定，和内容无关 |
| 训练出来 | VSA、VDN | 模型就是带着稀疏结构训练的 |

Table: 稀疏 attention 的三类方法

LLM 的长上下文也有同样的三类做法，可以对照[《KV cache 压缩：量化、驱逐与稀疏 attention》](/kv-cache-compression-quantization-eviction-and-sparse-attention.html)。区别是视频有三个维度，「近」要按时间、高、宽一起算。

### 3. 每次现场挑：SVG

**SVG**（Sparse VideoGen，2025.02）准备两种掩码：只看附近几帧，或者只看各帧的同一片位置。每个 head 选一种。

选哪种不能事先写死，因为同一个 head 换一个 prompt 就可能换角色。SVG 的办法是抽查：随机抽 1% 的 query，全算一次，两种掩码也各算一次，哪个的结果更接近全算就用哪个。

![SVG 在线选择掩码的数值例子](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-svg-profiling.svg)

抽查 1% 的开销约是全算的 3%。论文里抽 1% 的质量和抽 100% 几乎一样（PSNR 31.1 对 31.3 dB）。

### 4. 每次现场挑：SVG2 与 SpargeAttention

SVG 按位置分组，但位置相近的 token 内容未必相近。**SVG2**（2025.05）改为按内容分组：

![SVG2 的语义聚类与重排](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-svg2-cluster.svg)

1. 用 k-means 把 Q 和 K 各自分成几百个簇，同一簇的内容相近；
2. 用簇中心相乘，估计两个簇之间的分数有多大；
3. 从大到小取，直到累计够 90% 左右，剩下的不算；
4. 把同一簇的 token 排到一起，算完再排回去。

k-means 本身很慢，从头迭代要花掉 attention 一半甚至差不多的时间。SVG2 利用了相邻两步很像这一点：上一步的簇中心留着，下一步从它开始，迭代两三次就够。论文测得这一项快了 76 倍。

**SpargeAttention**（2025.02）更简单，不重排：

1. 按顺序把相邻的 token 切成块，每块求一个平均值；
2. 用平均值粗算一遍块与块的分数，每个 query 块只留分数高的那些 key 块；
3. 如果一块里的 token 彼此差别太大，平均值代表不了它们，这一块就照常全算。

它把留下的块用 SageAttention 的 8 bit kernel 来算，稀疏和量化一次拿到。因为不依赖视频的结构，图像和其他模型也能用。

### 5. 固定规则：Radial Attention

现场挑有开销，而且每一步算多少事先不知道。**Radial Attention**（2025.06）只用一条规则：两帧的距离每翻一倍，每个 token 能看的空间宽度减半。

![Radial Attention 的掩码](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-radial-mask.svg)

设一帧 $$s$$ 个 token，两帧相距 $$\Delta$$，$$r = \lfloor \log_2 \max(\Delta, 1) \rfloor$$，则位置 $$k$$ 能看到位置 $$l$$ 的条件是：

$$
|k - l| + 1 \le \frac{s}{2^r}
$$

图里 $$s = 4$$。相距 1 帧，$$r = 0$$，宽度 4，整帧都看；相距 3 帧，$$r = 1$$，宽度 2，左右各一个；相距 6 帧，$$r = 2$$，宽度 1，只看同一位置。

这条规则让计算量从 $$O(N^2)$$ 降到 $$O(N \log N)$$：距离翻倍，帧数翻倍，宽度减半，正好抵消，所以每个「距离段」的计算量差不多，而段数只有 $$\log_2$$ 帧数那么多。视频越长，省得越多。第一帧额外保留给所有 token 看，因为它的分数一直很高。

### 6. 固定规则：STA

**STA**（Sliding Tile Attention，2025.02）用滑动窗口：每个 token 只看自己周围的一个三维小盒子。关键在滑动的单位：

![按 token 滑与按 tile 滑的窗口](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-sta-tiles.svg)

GPU 一次处理一整块 query（[第六章](#六怎样让-gpu-真的跳过)）。按 token 滑，同一块里每个 query 的窗口都错开一点，边缘的块就成了半满的：有的要算，有的不要算。按 tile 滑，同一个 tile 的 query 看同样的范围，每一块要么全算，要么全跳。

窗口开多大，每个 head 不同。STA 离线用十几个 prompt 逐个试，给每一步、每一层、每个 head 选一个，写进配置文件。论文发现这个选择基本不随 prompt 变化，所以可以只搜一次。

### 7. 训练出来：VSA

前面几种方法都是给训练好的模型打补丁：模型是看着全部 token 训练的，推理时却只让它看一部分。**VSA**（Video Sparse Attention，2025.05）让模型从训练时就这样看：

![VSA 的粗算与细算](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-vsa-coarse-fine.svg)

一块是 $$4 \times 4 \times 4 = 64$$ 个相邻的 token。Wan 720p 的 latent 是 $$21 \times 45 \times 80$$，切出 $$6 \times 12 \times 20 = 1440$$ 块。粗算的分数表只有 $$1440^2 \approx 207$$ 万个数，可以直接存下来排序。稀疏度 80% 时，每块从 1440 块里留 288 块。

它和 SpargeAttention 的挑法很像，区别在第 5 步：**粗算的结果也加进输出**，被跳过的块不是完全丢掉，而是留下一个概括。加多少由一个「门」控制，门的权重是训练出来的。

微调已有的模型时，门从 0 开始，稀疏度也从 0 慢慢往上加，让模型逐步适应。

### 8. 训练出来：窗口加线性 attention

还有另一种组合。**VDN-H3** 在 MiniMax-H3 上，近处的帧照常算 softmax，远处的帧交给**线性 attention**：

![VDN-H3 的窗口加线性 attention](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-vdn-window-linear.svg)

线性 attention 把看过的内容压成一份固定大小的摘要，每来一帧更新一次，计算量和帧数成正比。它单独用时质量不够，和窗口搭配就能补上远处的信息。345 帧的视频有 102 个 latent 帧，每帧用 softmax 看的只有 15 帧加首末两帧，约 17%。

线性分支的权重是新训练的，所以只能用发布方给的 checkpoint。

### 9. 放在一起比

| 方法 | 需要训练吗 | 挑选的开销 | 论文报告的端到端加速 | 质量（对全算） |
|---|---|---|---|---|
| SVG | 不需要 | 抽查 1%，约 3% | HunyuanVideo 1.92×，加 FP8 是 2.33× | PSNR 29.5 dB |
| SVG2 | 不需要 | k-means，靠上一步的结果加速 | HunyuanVideo 2.30×，Wan2.1 1.60× | 30.5 / 25.8 dB |
| SpargeAttention | 不需要 | 粗算一遍块平均值 | HunyuanVideo 1.53×，Wan2.1 1.44×（SVG2 论文复测） | 27.9 / 20.5 dB |
| Radial | 原长度不需要，加长要 LoRA | 没有 | HunyuanVideo 1.88×，Wan2.1 1.77× | 27.3 / 23.9 dB |
| STA | 不需要；高稀疏度要微调 | 没有，离线搜一次 | HunyuanVideo 1.89×（对 FA3），微调后 3.53× | 28.8 dB；微调后 VBench 几乎不变 |
| VSA | **需要** | 粗算，约占 attention 的 14% | Wan2.1-14B 1274 → 576 s，2.2× | 人工评测和全算持平 |

Table: 六种稀疏 attention 的对照（都在 H100 上；SVG、SVG2、SpargeAttention、Radial、STA 的前几步都全算；除标明的之外基线是各论文自己的，不能横向精确比较）

**说明**：

- **不训练，端到端就在 1.5–2.3 倍之间**。再高就要训练。
- **PSNR 只说明和全算的视频像不像，不说明好不好看**。两段都很好的视频，PSNR 也可以只有 20 dB。训练过的方法没有「原视频」可比，只能用总体评分或人来评。
- **固定规则的好处在服务上**：每一步的计算量事先就知道，可以准确估时间；挑法只看形状，不同请求可以共用。代价是大幅运动时，相关的内容可能恰好落在窗口外面。

### 10. 运行时多出来的状态

各种方法在显存里多放了什么，决定它们在服务里好不好用。以 Wan 720p 81 帧为例（$$N = 75{,}600$$，40 层，$$d = 5120$$）：

| 多出来的状态 | 多大 | 什么时候算 | 用多久 | 换个 prompt 还能用吗 |
|---|---|---|---|---|
| 掩码（Radial、STA） | 591 × 591 块，350 KB | 请求开始时按形状算一次 | 整次生成 | **能**，只和形状有关 |
| 每个 head 的窗口大小（STA） | 一个配置文件 | 离线搜索 | 一直 | **能** |
| 每个 head 选哪种掩码（SVG） | 几百字节 | 每一步抽查 | 一步 | 不能 |
| 簇的归属和重排顺序（SVG2） | 每个 head 每份 300 KB | 每一步重新分簇 | 一步 | 不能 |
| 簇中心（SVG2） | 每层几百到上千个向量 | 第一次迭代 50 次，之后每步 2 次 | 整次生成 | 不能 |
| 选中的块（VSA、SpargeAttention） | 每个 head 每块几百个编号 | 每次 attention 现算 | 一次 attention | 不能 |
| 重排后的 Q、K、V | 每份 738 MiB | 每层一次 | 一次 attention | 不能 |
| 门、线性分支、LoRA 权重 | 几十 MiB 到几 GB | 训练 | 一直 | **能** |

Table: 稀疏 attention 在运行时多出来的状态（SVG2 的迭代次数是 SGLang v1.0.1 的默认值）

只有重排后的 Q、K、V 稍大，但用完就放。三份读一遍写一遍约 4.6 GB，H100 上一两毫秒，而一层稠密 attention 要一两百毫秒。

「能」的那几行可以按分辨率和帧数提前算好，不同请求共用，和[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)里的编译产物一样管理：限定几种形状，提前预热。

## 六、怎样让 GPU 真的跳过

### 1. 只能整块跳

FlashAttention 把 Q 和 K / V 各切成 128 个 token 左右的块，逐块做矩阵乘。一块里哪怕只有一个格子要算，整块也得算完。所以**稀疏度要按块数，不能按格子数**。

> [!NOTE] Java 经验参照：`if (skip) continue;`
>
> 循环里跳过 75% 的迭代，时间就省下大约 75%，这在 JVM 上基本成立。
>
> 这里不成立。GPU 一次算一整块，格子散得越开，能跳过的块越少，最坏的情况是格子少了 75%，时间一点没省。所以挑哪些格子，和这些格子在内存里怎样排列，必须一起考虑。最接近的 Java 经验是按 cache line 对齐数据结构。

### 2. 重排：让要算的格子聚到一起

「看同一帧」的掩码天然是方块，因为同一帧的 token 编号连续。「看同一位置」就不行：同一位置在相邻两帧里的编号，相隔一整帧。解决办法是换一种排法：先排完一个位置的所有帧，再排下一个位置。算完再换回来，结果和不重排完全一样。

**例子**：3 帧，每帧 4 个位置，共 12 个 token，块的大小取 3。每个 token 只看同一位置的 3 个 token，要算 36 格，占 144 格的 25%。

| 空间位置 | 按帧排的编号（帧 0 / 1 / 2） | 落在哪几块 | 按位置排的编号 | 落在哪几块 |
|---|---|---|---|---|
| 位置 0 | 0 / 4 / 8 | 0、1、2 | 0 / 1 / 2 | 0 |
| 位置 1 | 1 / 5 / 9 | 0、1、3 | 3 / 4 / 5 | 1 |
| 位置 2 | 2 / 6 / 10 | 0、2、3 | 6 / 7 / 8 | 2 |
| 位置 3 | 3 / 7 / 11 | 1、2、3 | 9 / 10 / 11 | 3 |

Table: 12 个 token 在两种排法下的编号与所在的块

分数矩阵切成 $$4 \times 4 = 16$$ 块。按帧排，36 个格子散在全部 16 块里，一块也跳不掉。按位置排，它们正好填满对角线上的 4 块，其余 12 块全部跳过。

{% include anim.html name="video-diffusion-long-sequence-attention-and-sparsity-layout-permute-steps" title="看同一位置的掩码经过重排变成对角块、kernel 只算 4 块再排回原顺序的逐步演示（12 个 token、块大小 3）" %}

**真实尺寸没有这么极端**。例子里一帧只有 4 个 token，和块差不多大；Wan 720p 一帧 3600 个，比块大得多。按 128 一块逐块数一遍（每个 token 只看同一位置）：

| 排法 | 要算的块 | 块里有用的部分 |
|---|---:|---|
| 按帧排 | 6.6% | 只有一条斜线 |
| 按位置排 | 0.5% | 大部分 |

Table: Wan 720p 81 帧上，只看同一位置时要算多少块

原来的顺序也能跳过九成多，重排之后再少 13 倍。SVG 实际让每个 token 看一片位置，不是一个点，差距会小一些：论文在 HunyuanVideo 上测得，保留 10% 时，重排后的 kernel 比不重排快 1.7 倍。

其他方法也都有各自的排法：SVG2 按簇排，STA 和 VSA 按三维的 tile 排。STA 里一个 tile 正好对应 kernel 的一块。

### 3. 索引表：告诉 kernel 读哪几块

kernel 不看掩码，它要的是一张表：每个 query 块对应哪几个 key 块。整个循环只比稠密的多一层查表：

```python
for q in range(num_q_blocks):
    m, out = -inf, 0                      # 边算边累加的 softmax 状态
    for k in table[q]:                    # 稠密版是 range(num_k_blocks)
        score = Q[q] @ K[k].T             # 一个 64×64 或 128×128 的小矩阵乘
        m, out = online_softmax(m, out, score, V[k])
    O[q] = out
```

表很小：Wan 720p 分成 591 块，就算存成 591 × 591 的布尔掩码也只有 350 KB。固定规则的方法每种形状算一次，现场挑的方法每次重算。

### 4. 稀疏度一样，速度差十倍

STA 论文把几种做法放在一起测过，稀疏度都在 90% 上下（HunyuanVideo 的形状，115,200 个 token，H100）：

| 做法 | 实现 | 稀疏度 | 一次 attention | 加速 |
|---|---|---:|---:|---:|
| 稠密 FA3 | ThunderKittens | 0% | 265 ms | 1.00× |
| CLEAR（圆形窗口） | FlexAttention | 90.5% | 307 ms | **0.86×** |
| NATTEN（按 token 滑） | FlexAttention | 89.7% | 314 ms | **0.85×** |
| NATTEN，按 tile 排列 | FlexAttention | 89.7% | 208 ms | 1.27× |
| STA | FlexAttention | 91.0% | 36 ms | 7.30× |
| STA | 专门写的 kernel | 91.0% | 25 ms | **10.45×** |
| STA，窗口更大 | 专门写的 kernel | 58.3% | 112 ms | 2.37× |

Table: 稀疏 attention 的 kernel 实测（STA 论文表 2）

前两行少算了九成，却比全算还慢：半满的块太多，还要逐格判断。换成整块跳过，速度才和稀疏度对得上。**看一个稀疏方法，先看它有没有对应的 kernel**。

## 七、端到端能快多少

### 1. 没动的部分决定上限

稀疏只作用在 attention 上，线性层、归一化照旧。设 attention 占时间的比例是 $$a$$，它自己快了 $$s$$ 倍，整体加速是：

$$
\frac{1}{(1-a) + a/s}
$$

| attention 占比 $$a$$ | attention 快 2 倍 | 只算 30%（3.4 倍） | 5 倍 | 10 倍 | 上限 |
|---|---:|---:|---:|---:|---:|
| 87%（HunyuanVideo 129 帧） | 1.77× | 2.59× | 3.29× | 4.61× | 7.7× |
| **72%（Wan 720p 81 帧）** | 1.56× | **2.03×** | 2.36× | 2.84× | 3.6× |
| 20%（FLUX.1-dev） | 1.11× | 1.16× | 1.19× | 1.22× | 1.25× |

Table: attention 变快之后的整体加速

**拿实测对一下**：SVG2 在 Wan2.1-14B 上只保留 29.5% 的 attention，前 30% 的步全算。

1. 稀疏的那些步，attention 快 $$1/0.295 = 3.39$$ 倍，每步快 2.03 倍；
2. 30% 的步没有加速，整体是 $$1 / (0.3 + 0.7 / 2.03) = 1.55$$ 倍；
3. 论文实测 1.60 倍，基本吻合。

有一个容易忽略的地方：$$a$$ 是**时间**占比，不是 FLOPs 占比。attention 后端越快，它占的时间越少。Wan2.2 换成 FA3 之后，按[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)的估算，attention 只占 54% 左右的时间，稀疏的收益也跟着变小。所以论文的倍数要先看基线用的是 FA2 还是 FA3。

### 2. 前几步要全算

上面几篇论文有一个共同的设定：前 25%–30% 的步不用稀疏。去掉它会怎样，SVG2 论文测过：

![免训练的稀疏方法前几步要全算](/img/in-post/video-diffusion-long-sequence-attention-and-sparsity-dense-first-steps.svg)

全程稀疏更快，但视频和原来的差得很远。前几步决定整体布局，这时候的误差后面补不回来；后面的步只是补细节。这和[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)里缓存不能跳前几步是同一个道理。

Wan2.2 有一个现成的分界：**高噪声专家的 13 步全算，低噪声专家的 27 步稀疏**，正好是前三分之一。按上面的公式，整体加速在 1.35 到 1.52 倍之间（$$a$$ 分别取 54% 和 72%），17.4 分钟变成 11–13 分钟。这是推算，A14B 没有找到公开的实测。

### 3. 少步模型：只剩训练这条路

4 步、8 步的模型没有「后面补细节的步」，每一步都要紧。免训练的方法如果留出前几步全算，就剩不下几步可以稀疏；不留，质量就垮。所以少步模型用的稀疏都是**和步数蒸馏一起训练的**，从第一步就稀疏：

| 模型 | 稀疏方式 | 配置 | 全算 | 稀疏 | 加速 |
|---|---|---|---:|---:|---:|
| FastH3，8 步 | VSA，跳过 80% | 4×H200，整个请求 | 12.6 s | 10.0 s | 1.26× |
| VDN-H3，8 步，345 帧 | 窗口 + 线性 | 2×H200，每步 | 15.4 s | 8.2 s | 1.88× |
| ^^ | ^^ | 8×H200，每步 | 4.4 s | 2.9 s | 1.52× |

Table: 少步视频模型上稀疏 attention 的实测（FastH3 来自 SGLang v1.0.1 cookbook；VDN-H3 来自 vLLM-Omni v0.34.0 文档，约 10.4 万个 token）

**说明**：

- **短视频收益小**：FastH3 只快 1.26 倍。token 少，文本编码、VAE 解码又占了不少。
- **卡越多，收益越小**：8 张卡时，每张卡上的 attention 本来就短了，通信和固定开销占得更多。
- **步数蒸馏拿走了大头**。MiniMax-H3 从 50 步到 8 步，计算量是六分之一；稀疏在这之上再快两三成到一倍。

VSA 论文还报告过 Wan-1.3B 蒸馏加稀疏一共快 50.9 倍。

### 4. 和其他手段叠起来

- **8 bit attention**：可以叠。稀疏决定算哪些块，[SageAttention](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) 决定每块怎么算。SpargeAttention 就是两者的结合，SGLang 的 `subblock_sparse_attn` 也有 `compute_mode=sage_fp8`。
- **量化线性层**：可以叠，两者各管一项。稀疏之后线性层占的比例变大，量化反而更值得做。
- **跨步缓存**：可以叠，但两种误差会加在一起，要一起测质量。
- **多卡**：Ulysses 可以叠，每张卡拿到几个 head 的完整序列，照样能挑块。**Ring 不行**：K / V 轮流传过来，每张卡一次只看得到一段，没法在全部块里排名次。
- **`torch.compile`、CUDA graph**：SGLang 的 `video_sparse_attn_h3` 和 `hybrid_window_attn_h3` 都不接受。

以 Wan2.2-A14B、720p、81 帧为例：

| 配置 | 去噪时间 | 倍数从哪来 |
|---|---:|---|
| 单张 H100，FA3，40 步 | 1041.5 s | 官方实测，含编码和解码 |
| + 稀疏（保留 30%，后 27 步） | 约 680–770 s | 估算，本章第 2 节 |
| + 换成 SageAttention，不稀疏 | 约 800 s | 估算，[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html) |
| + 跨步缓存，不稀疏 | 约 540 s | 估算，按省一半，[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html) |
| 8 张 H100，40 步 | 155.1 s | 官方实测，[《多卡并行》](/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion.html) |
| 8 张 H100 + 稀疏 | 约 100–115 s | 估算；通信不会变少，实际会差一些 |
| 单卡，4 步、无 CFG | 约 58 s | 估算，[《少步模型》](/few-step-diffusion-models-after-distillation.html) |
| 8 张 H100，4 步、无 CFG | 约 9 s | 估算，按多卡 6.7 倍 |

Table: Wan2.2-A14B 720p 81 帧各种手段的效果

**单独看，稀疏不是最大的一项**。少步能省到二十分之一，多卡能快 6 倍多，稀疏通常在两倍以内。它的价值在于和这两项都不冲突，而且视频越长越值钱。

### 5. 视频越长越值钱

加长视频有两个困难：attention 按平方涨；模型只在 5 秒的视频上训练过，直接生成 20 秒，画面会重复、变差。Radial 用同一套办法解决两个问题：稀疏掩码让训练和推理都变便宜，再用 LoRA 在长视频上微调一次。

| 模型 | 长度 | 全算 | Radial | 加速 | 微调时间（8 张 H100） |
|---|---|---:|---:|---:|---|
| Wan2.1-14B 720p | 161 帧，2 倍 | 5735 s | 2847 s | 2.0× | 28 → 14.5 小时 |
| HunyuanVideo | 253 帧，2 倍 | 797 s | 339 s | 2.4× | 45 → 16.2 小时 |
| HunyuanVideo | 509 帧，4 倍 | 2895 s | 781 s | 3.7× | 93.6 → 21.4 小时 |

Table: Radial Attention 用在更长的视频上（Wan 是单卡，HunyuanVideo 是 8 卡推理；全算一栏也经过 LoRA 微调）

长度每翻一倍，稀疏的优势就更大一些。但算完整段才能看到第一帧，这一点没有变。

## 八、四个引擎里的支持

### 1. 后端与参数

| | diffusers v0.44.0 | SGLang v1.0.1 | vLLM-Omni v0.34.0 | xDiT 0.8.0 |
|---|---|---|---|---|
| 稠密与 8 bit | `set_attention_backend("_flash_3_hub")`、`"sage"` | `--attention-backend fa / sage_attn / sage_attn_3` | `FLASH_ATTN`、SageAttention 等 | `flash_3`、`flash_4`、`sage` |
| 免训练，现场挑 | — | `sparge_attn`（`topk` 默认 0.5）、`sparse_video_gen_2_attn`、`subblock_sparse_attn`、`cube_sparse_attn` | `SPARGE_ATTN`（Intel XPU）、`RAINFUSION_ATTN`（昇腾） | AITER 的 Sparge 系列、`flex_block_sparge` |
| 免训练，固定规则 | `flex` 后端接受自定义掩码 | `sliding_tile_attn` | — | SSTA |
| 训练得到 | — | `video_sparse_attn`、`video_sparse_attn_h3`、`hybrid_window_attn_h3` | `FASTVIDEO_VSA`、`VDNH3_ATTN` | `aiter_vsa`、`flex_vsa_h3`、`triton_vsa_h3` |
| 前几步全算 | 自己在循环里切换 | 各后端自己的参数，如 `skip_first_steps` | attention schedule：按步数或噪声大小切换 | — |
| 按请求切换 | — | 只有稠密后端可以 | 可以选启动时配好的方案 | — |
| 能不能和 Ring 同用 | — | 不能，用 Ulysses | 不能，用 Ulysses | 不能 |

Table: 稀疏 attention 在四个引擎里的支持

**说明**：

- **SGLang 的 STA 只认三种形状**：$$30 \times 48 \times 80$$、$$36 \times 48 \times 48$$、$$18 \times 48 \times 80$$，写死在 `sliding_tile_attn.py` 里。Wan 720p 的 $$21 \times 45 \times 80$$ 用不了，而且必须自己提供搜好的掩码文件。
- **SVG2 的默认值和论文不同**：SGLang 用 300 个 query 簇、1000 个 key 簇，前 20% 的步和前 3% 的层全算；论文用 100、500 和 30%。
- **选对组件**：`--component-attention-backends transformer=…` 只改 DiT，不影响文本编码器。Wan 这类有 cross-attention 的模型，SGLang 会自动让 cross-attention 退回稠密。
- **选对 checkpoint**：VSA 用在没训练过的模型上，门是 0，就只剩「丢掉大部分块」；VDN 的权重配稠密后端会直接报错。

### 2. 两个例子

免训练，在 MiniMax-H3 上跳过 75%，前 10 次前向全算：

```bash
sglang serve \
  --model-path MiniMaxAI/MiniMax-H3 --model-variant fl2va \
  --num-gpus 8 --ulysses-degree 8 \
  --attention-backend subblock_sparse_attn \
  --component-attention-backends text_encoder=fa \
  --attention-backend-config '{"sparsity": 0.75, "skip_first_steps": 10}'
```

训练得到，FastH3 自带稀疏策略，不用设稀疏度：

```bash
sglang serve \
  --model-path FastVideo/FastVideo-FastH3-8-Step-V2 \
  --num-gpus 4 \
  --component-attention-backends transformer=video_sparse_attn_h3
```

vLLM-Omni 的 attention schedule 支持 Wan2.2，把第 13 步之后换成另一套后端。下面是它的写法，这里两套都用稠密后端，只演示怎样切换；真要用稀疏，换成当前硬件支持的后端：

```bash
--diffusion-attention-schedule '{
  "profiles": {"early": {"default": "TORCH_SDPA"}, "late": {"default": "FLASH_ATTN"}},
  "default": [{"start": 0, "end": 13, "profile": "early"},
              {"start": 13, "end": null, "profile": "late"}]
}'
```

## 九、本文小结

| 项 | 规则 | 数字 |
|---|---|---|
| token 数 | $$\frac{H}{16} \cdot \frac{W}{16} \cdot (\frac{F-1}{4}+1)$$ | Wan 720p 81 帧 75,600 |
| attention 成为大头 | token 数超过约 $$6d$$ | Wan 72%，HunyuanVideo 87%，FLUX 20% |
| 帧数、边长翻倍 | attention 4 倍、16 倍 | 17 → 129 帧，每步 21 倍 |
| 显存 | 分数矩阵不能存；VAE 必须分块 | 425 GiB / 层；107 GiB |
| 现场挑 | 适应内容，每步有开销 | SVG 抽查 1%；SVG2 用上一步的簇中心 |
| 固定规则 | 只看形状，计算量可预知 | Radial 是 $$O(N \log N)$$ |
| 训练得到 | 稀疏度可以更高，少步模型只能用它 | VSA 跳过 80%–90% |
| kernel | 只能整块跳，排列顺序要配合 | 同样 90% 稀疏，0.86× 到 10.45× |
| 端到端 | $$1/((1-a) + a/s)$$，$$a$$ 是时间占比 | 保留 30%：Wan 2.03×，前 30% 步全算后 1.55× |
| 前几步 | 免训练的方法要全算 | PSNR 16.5 → 25.8 dB |
| 多卡 | 用 Ulysses，不能用 Ring | VDN-H3 2 卡 1.88×，8 卡 1.52× |
| 更长的视频 | 收益随长度变大，要微调 | 4 倍长度 3.7× |

Table: 视频稀疏 attention 的规则与数字小结

**落地顺序**：

1. 用公式算出 token 数和 attention 占比（[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的账本脚本可以直接扫帧数）；占比不到一半，先不考虑稀疏；
2. 换上当前 GPU 最快的稠密后端，量出 attention 占多少**时间**；
3. 模型有官方的少步加稀疏版本（FastH3、VDN-H3 一类），直接用它，这一步的收益最大；
4. 没有，就加卡，用 Ulysses 和 CFG 并行；
5. 还不够，再试免训练的稀疏：前 30% 的步全算，从保留 50% 开始往下调；
6. 每调一档，同时看时间、对原视频的 PSNR 和总体评分；一定要播放起来看，重点挑快速运动、镜头移动的片段；
7. 固定几种分辨率和帧数，提前预热。

到这里，一段视频仍然要整段算完才能看到第一帧，时长也必须事先定好。换一种生成顺序，就能边算边放：[《自回归视频》](/autoregressive-video-generation-kv-cache-and-sessions.html)。

## 十、自测

1. 49 帧 480×832 的视频，Wan 14B 有多少 token？attention 是不是大头？

   <details markdown="1">
   <summary>答案</summary>
   $$\frac{480}{16} \times \frac{832}{16} \times (\frac{48}{4} + 1) = 30 \times 52 \times 13 = 20{,}280$$。分界点是 $$6 \times 5120 \approx 31\text{K}$$，没有到，attention 占 $$20.3 / (20.3 + 31) \approx 40\%$$，线性层仍是大头。详见[第二章](#二视频有多少-token)、[第三章](#三attention-什么时候成为大头)。
   </details>

2. Wan（$$d = 5120$$，40 层，12B）和 HunyuanVideo（$$d = 3072$$，60 层，6.8B）都算 75,600 个 token，谁的 attention 占比高？

   <details markdown="1">
   <summary>答案</summary>
   Wan：attention 4.7 P，线性 1.8 P，占 72%。HunyuanVideo：$$4 \times 60 \times 75600^2 \times 3072 = 4.2$$ P，线性 $$2 \times 6.8\text{B} \times 75600 = 1.0$$ P，占 80%。比值约是 $$N/6d$$，$$d$$ 越小占比越高。详见[第三章](#三attention-什么时候成为大头)。
   </details>

3. 视频 DiT 为什么「没有 FlashAttention 就不能推理」，而不只是「慢」？

   <details markdown="1">
   <summary>答案</summary>
   普通做法要存下每个 head 的 $$N \times N$$ 分数矩阵，Wan 720p 一层就是 425 GiB，超过五张 H100。FlashAttention 分块算、边算边累加，不存这个矩阵。同样的原因，「先全算再去掉小的」也不能用来做稀疏。详见[第四章](#四显存先撞上哪堵墙)。
   </details>

4. 12 个 token、块大小 3 的例子里，要算的格子只有 25%，为什么按原来的顺序一点没变快？Wan 720p 也这样吗？

   <details markdown="1">
   <summary>答案</summary>
   kernel 只能整块跳。例子里同一位置的 token 相隔 4 个编号，和块的大小差不多，格子散到了全部 16 块里。重排后聚成对角线上 4 块，跳过 75%。Wan 一帧 3600 个 token，比块大得多，不重排也只碰到 6.6% 的块，重排后是 0.5%。详见[第六章](#六怎样让-gpu-真的跳过)。
   </details>

5. 两个方法都声称稀疏 90%，一个用 FlexAttention 配圆形窗口，一个按 tile 滑、有专门的 kernel。速度会差多少？

   <details markdown="1">
   <summary>答案</summary>
   STA 论文的实测是 0.86 倍对 10.45 倍，前者比全算还慢。圆形窗口的边缘全是半满的块，要整块算，还要逐格判断。详见[第六章](#六怎样让-gpu-真的跳过)。
   </details>

6. 一个新方法让 Wan 720p 的 attention 快 8 倍，质量也没问题。端到端最多快多少？

   <details markdown="1">
   <summary>答案</summary>
   按 72% 算，$$1/(0.28 + 0.72/8) = 2.7$$ 倍；attention 时间变成 0 也只有 3.6 倍。如果前 30% 的步要全算，是 $$1/(0.3 + 0.7/2.7) = 1.8$$ 倍。基线已经用了 FA3 的话，attention 的时间占比更低，还要再打折。详见[第七章](#七端到端能快多少)。
   </details>

7. 做视频生成服务，Radial、STA 这类固定规则比 SVG 多一个什么好处？什么视频上可能更差？

   <details markdown="1">
   <summary>答案</summary>
   挑法只看形状，每步算多少事先就知道，能准确估时间，掩码也可以提前算好、不同请求共用。快速运动或镜头大幅移动时可能更差：相关的内容离得远，落在窗口外面；SVG 会现场给这些 head 换掩码。详见[第五章](#五哪些-token-可以不看)。
   </details>

8. 两台机器用 Ring 并行跑一个视频模型，想再打开 `sparge_attn`，为什么不行？

   <details markdown="1">
   <summary>答案</summary>
   Ring 让 K / V 一段一段地传过来，每张卡一次只有一段，没法在全部块里挑出分数最高的。Ulysses 可以：每张卡拿到几个 head 的完整序列。跨机器只能用 Ring 时，就保持稠密。详见[第七章](#七端到端能快多少)、[第八章](#八四个引擎里的支持)。
   </details>

[^q0]: 81 帧是 $$45 \times 80 \times 21 = 75{,}600$$ 个 token，attention 4.7 PFLOPs，线性层 1.8 PFLOPs，attention 占 72%。latent 帧变成 4 倍，attention 变成 16 倍，线性层 4 倍，一次前向合计 12.6 倍。详见[第三章](#三attention-什么时候成为大头)。

[^q1]: attention 只算 30%，它自己快 3.4 倍，但剩下 28% 的线性层没有变，每步只快 2.03 倍。免训练的方法还要让前 30% 的步全算，整段是 1.55 倍，SVG2 在 Wan2.1 上实测 1.60 倍。基线已经用了 FA3 时，attention 的时间占比更低，收益更小。详见[第七章](#七端到端能快多少)。

[^q2]: 只能用和蒸馏一起训练出来的稀疏，例如 FastH3 的 VSA、VDN-H3 的窗口加线性。免训练的方法要留出前几步全算，4 步、8 步里留不出来。实测 FastH3 快 1.26 倍，VDN-H3 在 2 张 H200 上每步快 1.88 倍。详见[第七章](#七端到端能快多少)。
