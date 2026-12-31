---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（06）：多卡并行——把一次生成切到几张卡上"
subtitle: "Multi-GPU Diffusion Inference: CFG, Sequence, Tensor and Pipeline Parallelism"
tags: [Diffusion, DiT, Inference, Sequence Parallelism, xDiT, PipeFusion, NCCL, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-08-01
---

> **更新 @2026-12-30**：本文引用的是 diffusers v0.44.0（2026-12-29 发布）、SGLang v1.0.1（2026-12-22 发布）、vLLM-Omni v0.34.0（2026-11-21 发布）、xDiT 0.8.0（2026-11-13 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

单卡能做的都做完了，Wan2.2 生成 5 秒 720p 视频，官方在一张 H100 上仍要 1041.5 秒。同一张表里，8 张 H100 是 155.1 秒，快了 6.7 倍。这一篇讲这 6.7 倍怎样来的：**一次生成可以沿哪些方向切开，切开之后卡和卡之间要传什么**。

LLM 上最常用的是张量并行，把每层的权重切开。扩散模型多了几个可以切的方向：CFG 的两次前向、几万个图像 token、几十个去噪步。切法多了，选择也难了，而且同一个模型换一种互联，结论就可能反过来。

本篇要回答的核心问题是：

> **Wan2.2 这样的视频模型，4 张卡怎样切最快，能快几倍？[^q0] 序列并行每层要传多少数据，为什么视频比图像更划算？[^q1] 换成 PCIe 的卡、跨机器、或者 4 步的少步模型，哪些切法就不能用了？[^q2]**

## 一、总览

本篇先确定目的：要延迟还是要吞吐。要延迟，就从最省事的 CFG 并行开始，再讲适用面最广的序列并行，然后是另外两种：切权重的张量并行、切层的流水线。DiT 切完，还剩权重和 VAE。最后把几种切法组合起来，用实测挑一种。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先定目的，再看四种切开一次前向的办法，补上权重与 VAE，最后组合并用实测选择
flowchart TB
    C2["<b>要延迟还是要吞吐（第二章）</b><br/>• 吞吐：一张卡一个请求，不用切<br/>• 延迟、放不下：才切一个请求<br/>• 4 张卡为什么只快 2.6 倍"]
    subgraph GK["四种切法（第三到六章）"]
        direction TB
        C3["<b>切 CFG（第三章）</b><br/>• 两次前向放两张卡<br/>• 每步传一次，实测 1.8–1.9 倍"]
        C4["<b>切 token：序列并行（第四章）</b><br/>• attention 要看全部 token，怎样交换<br/>• Ulysses、Ring、K/V gather<br/>• token 越多越划算"]
        C5["<b>切权重：张量并行（第五章）</b><br/>• 传得最多，显存最省<br/>• 小图、2 张卡时可能更快"]
        C6["<b>切层：流水线（第六章）</b><br/>• PipeFusion 借用上一步的 K / V<br/>• 传得最少，步数少了就不能用"]
        C3 -->|"最多 2 张卡，再多要切前向本身"| C4
        C4 -->|"每张卡都放完整权重，放不下时"| C5
        C5 -->|"互联太慢，每层都传受不了"| C6
    end
    C7["<b>权重与 VAE（第七章）</b><br/>• FSDP：权重分片，用时再收<br/>• VAE 按行切，边界向邻居借<br/>• 文本编码器"]
    C8["<b>组合与选择（第八章）</b><br/>• 九种切法的时间与显存实测<br/>• 按互联选，按步数选<br/>• 四个引擎的参数"]
    C2 -->|"要延迟，怎样切"| GK
    GK -->|"DiT 之外还有两段"| C7
    C7 -->|"各项相乘等于卡数"| C8
    classDef gk fill:#e3f2fd,stroke:#1565c0;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class C3,C4,C5,C6 gk;
    class C2,C7,C8 other;
```

**说明**：

- **目的**：只要吞吐就不要切请求，各跑各的最划算（[第二章](#二要延迟还是要吞吐)）。
- **CFG 并行**：有 CFG 的模型先用它，几乎没有通信（[第三章](#三cfg-并行两次前向放两张卡)）。
- **序列并行**：视频的主力；核心问题第二问的答案在这里（[第四章](#四序列并行每张卡拿一部分-token)）。
- **张量并行**：字节账上最差，但有两种情况应该选它（[第五章](#五张量并行每张卡拿一部分权重)）。
- **流水线**：慢互联上的选择，只有少数模型支持（[第六章](#六流水线每张卡拿一部分层)）。
- **权重与 VAE**：DiT 切好了，VAE 可能还是放不下（[第七章](#七权重和-vae-怎样切)）。
- **组合与选择**：核心问题第一问和第三问的答案在这里（[第八章](#八组合与选择)）。

### 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 要延迟还是要吞吐 | 切与不切的比较<br/>4 张卡只快 2.6 倍的原因 |
| 三 | CFG 并行 | 每步传什么<br/>8 卡的编组 |
| 四 | 序列并行 | 哪些计算不用通信<br/>Ulysses、Ring、K/V gather<br/>字节账<br/>二维组合与跨机器<br/>每张卡上有什么 |
| 五 | 张量并行 | 每层传什么<br/>什么时候选它 |
| 六 | 流水线 | 普通流水线为什么有空闲<br/>PipeFusion 与 DistriFusion |
| 七 | 权重和 VAE | FSDP、并行 VAE、文本编码器 |
| 八 | 组合与选择 | 实测、互联、少步与自回归、四个引擎 |
| 九 | 本文小结 | 规则、数字、落地顺序 |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、要延迟还是要吞吐

### 1. 切一个请求，或者各跑各的

4 张卡有两种用法。下面用 xDiT 在 4 张 H100 上的实测来比（FLUX.1-dev，28 步，开编译）：

![切一个请求换延迟，各跑各的换吞吐](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-purpose.svg)

**只要吞吐，就不要切请求**。各跑各的，4 张卡就是 4 倍；合起来跑一张，只有 2.6 倍。各跑各的叫**数据并行**（data parallel），多起几个服务副本就是。

切一个请求只有两个理由：

- **延迟不够**。Wan2.2 单卡 17 分钟，没有用户愿意等。
- **一张卡放不下**。Wan2.2 两份专家权重 53.2 GiB，激活 14.4 GiB，还要给 VAE 留地方，80 GB 的卡很紧张。

LLM 用多卡主要是因为放不下，扩散模型主要是为了延迟，视频模型两个理由都占。

### 2. 4 张卡为什么只快 2.6 倍

单卡每步 154 ms，除以 4 应当是 38 ms，实测 58 ms。多出来的 20 ms 花在哪里：

| 项 | 每步 | 来源 |
|---|---:|---|
| 理想值 | 38 ms | 154 ÷ 4 |
| 卡间通信 | 约 4 ms | 每步 1.2 GB，按 300 GB/s 估算 |
| 其余 | 约 16 ms | 用实测减出来的，没有单独测过 |
| 实测 | 58 ms | 1.63 s ÷ 28 |

Table: FLUX.1-dev 四卡 Ulysses 的每步时间

通信只占小头。其余 16 ms 有两个可能的来源：每张卡的矩阵小了，GPU 填不满；归一化、kernel 下发这些固定开销不会因为多了卡而减少。

第二点有一个旁证：不开编译时，同样 4 张卡是 6.71 → 4.24 s，只快 1.6 倍；开编译后才到 2.6 倍。**多卡之前先把单卡的固定开销压下去**，否则卡越多，浪费越大。

> [!NOTE] Java 经验参照：加机器就能线性变快
>
> 无状态服务加一倍实例，吞吐基本翻倍。扩散服务的数据并行也是这样。
>
> 切一个请求更像 `parallelStream()`：集合太小时，拆分与合并的开销会吃掉收益。区别是 `parallelStream()` 只拆合一次，这里**每一层都要交换一次**，FLUX 有 57 层。所以「延迟不够就加卡」有上限，到了某个卡数，再加卡只是让每张图更贵。

## 三、CFG 并行：两次前向放两张卡

### 1. 每步只传一次

有 CFG 的模型，每步要跑两次前向：一次带 prompt，一次不带。两次用同一份权重、同一个 latent，中间互不相干，只在最后合成一次。把它们放到两张卡上，几乎没有代价：

![CFG 并行的时间线](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-cfg.svg)

要传的只有模型的输出。Wan 720p 是 75,600 个 token，每个 64 个数，bf16 共 9.7 MB，每步一次。FLUX 形状的图像是 0.5 MB。这点数据走普通以太网也来得及。

实测接近两倍：

| 模型 | 一张卡 | 两张卡 CFG 并行 | 加速 |
|---|---:|---:|---:|
| Wan-Animate-2 14B，40 步（GB200） | 993 s | 513 s | 1.94× |
| LTX-2.5，30 步，只算去噪 | 15.1 s | 8.5 s | 1.77× |

Table: CFG 并行的实测（SGLang v1.0.1 cookbook）

它还有一个好处：每张卡做的仍是一次完整的前向，只要文本编码器和 VAE 也不切，输出可以和单卡**逐位相同**（SGLang 文档里叫 CFG parity）。其他切法都会改变浮点运算的顺序，输出和单卡略有差异。SGLang 在 FLUX.1-dev 上量过，1 张卡和 2 张卡的图之间 PSNR 是 32.5 dB，肉眼难以分辨，但做回归对比时要用同一种切法。

### 2. 和其他切法相乘

CFG 只有两个分支，所以这一维最多是 2（个别编辑模型有三路 CFG，可以到 3）。更多的卡要靠切前向本身，两者可以相乘。8 张卡通常这样编组：

```mermaid
%% 图：8 卡 CFG 2 × Ulysses 4 的编组：两个 CFG 组各 4 卡，组内每层 attention 前后各交换一次，组间每步只交换一次预测
flowchart TB
    subgraph G0["CFG 组 0：条件分支（prompt）；组内每层交换两次"]
        direction LR
        R0["<b>GPU 0</b><br/>图像 token 0–1023"] ~~~ R1["<b>GPU 1</b><br/>图像 token 1024–2047"] ~~~ R2["<b>GPU 2</b><br/>图像 token 2048–3071"] ~~~ R3["<b>GPU 3</b><br/>图像 token 3072–4095"]
    end
    subgraph G1["CFG 组 1：无条件分支（空 prompt）；组内每层交换两次"]
        direction LR
        R4["<b>GPU 4</b><br/>图像 token 0–1023"] ~~~ R5["<b>GPU 5</b><br/>图像 token 1024–2047"] ~~~ R6["<b>GPU 6</b><br/>图像 token 2048–3071"] ~~~ R7["<b>GPU 7</b><br/>图像 token 3072–4095"]
    end
    G0 <-- "每步末一次：GPU i 与 GPU i+4 交换自己那 1024 个 token 的预测，各自按 $$\epsilon_\emptyset + w(\epsilon_c - \epsilon_\emptyset)$$ 合成" --> G1
```

图里借用 FLUX 的 4096 个图像 token 来数。组内 4 张卡每层都要交换，要放在同一台机器里；两组之间每步只交换一次，放在两台机器上也可以。

**没有 CFG 的模型用不上它**：FLUX.1-dev、HunyuanVideo 做过 guidance 蒸馏，少步模型几乎都去掉了 CFG。

## 四、序列并行：每张卡拿一部分 token

### 1. 一层里只有 attention 要通信

一层 DiT 里大部分计算是逐 token 的：QKV 投影、MLP、归一化，每个 token 各算各的。把 token 平分给几张卡，这些计算不需要通信，前提是**每张卡都有完整的权重**。

只有 attention 例外，每个 token 都要看全部 token 的 K 和 V。所以序列并行要解决的就是一个问题：**attention 这一步，怎样让每张卡看到别人的 K / V**。有三种办法：

![三种交换方式里每张卡算哪一块](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-three-exchanges.svg)

### 2. Ulysses：改成按 head 分

attention 有很多个 head，head 之间互不相干。Ulysses 就在 attention 之前做一次 **all-to-all**：从「每张卡有一部分 token 的全部 head」，换成「每张卡有全部 token 的一部分 head」。换完之后，每张卡手里是几个完整的 head，直接调用现成的 attention kernel 就行。算完再换回来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Ulysses 的换 head：all-to-all 前按 token 切算线性层，all-to-all 后按 head 切做完整 attention，算完再换回
flowchart TB
    subgraph BEFORE["all-to-all 前：按 token 切（线性层在这个布局上算，无通信）"]
        direction LR
        B0["<b>卡 0</b><br/>• token 0–N/4<br/>• head 0–23"]
        B1["<b>卡 1</b><br/>• token N/4–N/2<br/>• head 0–23"]
        B2["<b>卡 2</b><br/>• token N/2–3N/4<br/>• head 0–23"]
        B3["<b>卡 3</b><br/>• token 3N/4–N<br/>• head 0–23"]
    end
    BEFORE -- "all-to-all（Q、K、V 打包成一次发）：每份每卡收发 (p−1)/p · N·d/p" --> AFTER
    subgraph AFTER["attention 时：按 head 切（每卡对自己的 head 做完整 FlashAttention，无通信）"]
        direction LR
        A0["<b>卡 0</b><br/>• token 0–N<br/>• head 0–5"]
        A1["<b>卡 1</b><br/>• token 0–N<br/>• head 6–11"]
        A2["<b>卡 2</b><br/>• token 0–N<br/>• head 12–17"]
        A3["<b>卡 3</b><br/>• token 0–N<br/>• head 18–23"]
    end
    AFTER -- "all-to-all（O 一次）" --> BACK["回到按 token 切：输出投影 · MLP · 下一层"]

    classDef tok fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef head fill:#fff7e0,stroke:#c98a00,color:#222
    class B0,B1,B2,B3,BACK tok
    class A0,A1,A2,A3 head
```

{% include anim.html name="multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-ulysses-steps" title="Ulysses 两次 all-to-all 的逐步演示（缩小为 4 卡、8 个 token、4 个 head）：Q、K、V 打包一次换成按 head 切，attention 后输出再换回" %}

一次交换要搬多少？数格子就知道：

![Ulysses 一次交换搬多少](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-ulysses-count.svg)

每张卡有 $$1/p$$ 的数据，其中 $$(p-1)/p$$ 要送走。Q、K、V 和输出 O 各换一次，所以每层每张卡传

$$
4 \times \frac{p-1}{p} \times \frac{N d}{p}\ \text{个数}
$$

代入 FLUX、4 张卡：$$[4608, 3072]$$ 的 bf16 张量是 28.3 MB，每层 $$4 \times \frac{3}{4} \times \frac{28.3}{4} = 21$$ MB，57 层共 1.2 GB。

**限制**：head 数要能被卡数整除。FLUX 有 24 个 head，可以切 2、3、4、6、8 份；Z-Image-Turbo 有 30 个，切 4 份就不行，要用 vLLM-Omni 的 `--ulysses-mode advanced_uaa` 这类放宽整除限制的实现。token 数也要能整除，不够的由引擎补齐，补的部分白算。

### 3. Ring：K / V 轮流传

Ring 不换 head。每张卡只算自己那几行 Q，K / V 一块一块地沿着环传过来：第 1 轮用自己的，第 2 轮用邻居传来的，$$p$$ 轮之后就看过全部了。

它有两个好处：**传下一块的时候可以算这一块**，通信能藏在计算后面；每张卡只和邻居说话，慢一些的网络也受得了。代价是 attention 被拆成 $$p$$ 小块，kernel 效率低一些。

softmax 的分母要看过全部 K 才知道，怎么能分块算？做法是边算边记住三个量：目前的最大分数、分母的部分和、加权和，每来一块就合并一次，结果和一次算完相同。数值例子和环的逐步动画见[《并行策略》](/parallelism-strategies-which-state-to-shard.html)的 Ring Attention 一节。那里的例子带因果 mask，DiT 是双向的，每张卡都要看完全部 $$p$$ 块，负载天然均衡。

### 4. K/V gather：一次收齐

第三种最直接：把全部 K 和 V 一次收过来，然后算自己那几行 Q。SGLang 里就这几行：

```python title="UlyssesAttention._forward_with_kv_gather（SGLang v1.0.1，节选）"
k = sequence_model_parallel_all_gather(k, dim=1)   # 收齐全部 token 的 K
v = sequence_model_parallel_all_gather(v, dim=1)   # 收齐全部 token 的 V
output = self.attn_impl.forward(q, k, v, ctx_attn_metadata)   # q 仍是自己那一份
```

算完不用换回来，因为输出本来就是自己那几行。它也不要求 head 数整除。代价是要传完才能开始算，每张卡还要放下全部 K / V。

### 5. 三种办法传多少

| | 每层每卡传多少 | $$p = 2$$ | $$p = 4$$ | $$p = 8$$ | 能不能边传边算 | 限制 |
|---|---|---:|---:|---:|---|---|
| Ulysses | $$4\frac{p-1}{p^2} N d$$ | 1.00 | 0.75 | 0.44 | 部分可以 | head 数要整除 |
| Ring | $$2\frac{p-1}{p} N d$$ | 1.00 | 1.50 | 1.75 | **可以** | attention kernel 要支持 |
| K/V gather | $$2\frac{p-1}{p} N d$$ | 1.00 | 1.50 | 1.75 | 不可以 | 不能用于因果 attention |

Table: 三种交换方式的通信量（数字以一个 $$[N, d]$$ 张量为 1）

**说明**：

- **2 张卡时三种一样多**。SGLang v1.0.1 默认用 K/V gather，它在这个区间实测更快；超过 2 张卡默认用 Ulysses。
- **卡越多，Ulysses 越省**。每张卡的份额变小了，要换的也就少了。
- **传得多不等于慢**。Ring 传得多，但藏在计算后面。

xDiT 在 4 张 H100 上比过前两种（FLUX.1-dev，28 步，开编译）：

| 配置 | 1 卡 | Ulysses 2 | Ring 2 | Ulysses 4 | Ulysses 2 × Ring 2 | Ring 4 |
|---|---:|---:|---:|---:|---:|---:|
| 时间 | 4.30 s | 2.68 s | 2.60 s | **1.63 s** | 1.80 s | 1.98 s |
| 加速 | — | 1.60× | 1.65× | **2.64×** | 2.39× | 2.17× |

Table: 4 张 H100 上的序列并行实测（xDiT 归档文档）

### 6. 视频为什么更划算

通信量和 $$N$$ 成正比，attention 的计算和 $$N^2$$ 成正比。**token 越多，计算涨得越快，通信占比就越小**：

| 4 张卡，Ulysses | FLUX 1024² | Wan2.2 720p 81 帧 |
|---|---:|---:|
| token 数 | 4,608 | 75,600 |
| 每次前向，每卡计算 | 42 ms | 3.65 s |
| 每次前向，每卡通信 | 1.2 GB，约 4 ms | 23 GB，约 77 ms |
| 通信 ÷ 计算 | 10% | 2% |

Table: 图像与视频的通信占比（计算按 MFU 0.45，通信按 300 GB/s 估算）

实测也是如此：图像 4 张卡 2.6 倍；Wan2.2 官方 8 张卡 6.7 倍，每张卡的效率是 84%。

### 7. 二维组合，跨机器

一台机器通常 8 张卡。再往上要跨机器，网络慢得多，all-to-all 受不了。办法是**机器内用 Ulysses，跨机器用 Ring**，xDiT 把这种组合叫 USP：

![Ulysses 与 Ring 的二维组合](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-usp.svg)

SGLang 在两台 8×H200 上测了 MiniMax-H3，机器间是 InfiniBand：

| 任务 | 1 台，Ulysses 8 | 2 台，Ulysses 8 × Ring 2 | 加速 |
|---|---:|---:|---:|
| 文生视频，每步 | 0.749 s | 0.477 s | 1.57× |
| 视频生视频，每步（序列更长） | 2.572 s | 1.494 s | 1.72× |

Table: 跨机器序列并行的实测

又一次看到，序列越长越划算。跨机器还没有普及：SGLang 的文档说明，完整验证过的只有 MiniMax-H3 这一个配置。排卡的顺序也要对，如果 Ulysses 的一组卡被排到了两台机器上，结果仍然正确，只是悄悄变慢。

### 8. 让交换再便宜一点

两个工程上的办法，都在 SGLang v1.0.1 里：

- **分组流水**：把 head 分成几组，第 1 组在算的时候，第 2 组的 Q / K / V 在路上。结果不变，单机自动开启。2 张 H200 出 FLUX.3 的 2048² 图，24.00 → 22.87 s；1024² 序列太短，它会自动不开。
- **压成 FP8 再传**：字节减半，输出会变，要在请求里写 `ulysses_comm_quantization="fp8"`。适合慢互联：Wan2.1 480p 的一层 attention，PCIe 上 52 → 40 ms，用 TCP 模拟以太网时 238 → 137 ms。NVLink 上反而更慢。

### 9. 每张卡上有什么

切完之后，哪些东西每张卡都有一份，哪些必须一致？以 4 张卡 Ulysses 跑 FLUX 为例：

| 对象 | 每张卡有多少 | 不一致会怎样 |
|---|---|---|
| DiT 权重 | **完整一份**，22.2 GiB | — |
| 图像 token | 1/4 | — |
| 文本 token | 1/4，或者每张卡一份 | — |
| 调制用的条件向量 | 完整一份 | 四块画面风格不同 |
| 位置编码 | 自己那些 token 的**绝对**位置 | 空间错位 |
| 初始噪声 | **同一张**噪声的 1/4 | 四条互不相干的横条 |
| 跨步缓存 | 各存各的残差，跳不跳要**一起决定** | 有的卡跳、有的不跳，通信等不到人就卡死 |
| 最终的 latent | 收齐之后解码 | — |

Table: 4 卡 Ulysses 下每张卡上的东西

**说明**：

- **序列并行省时间，不省权重**。4 张卡是 4 份完整的权重。激活按 token 分，会变成 1/4。
- **出错有两种样子**。少了一个参与者，集合通信会一直等，程序卡死；位置、噪声、条件向量不一致，程序不报错，只是出坏图。第二种难查得多，见[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)。

## 五、张量并行：每张卡拿一部分权重

### 1. 每层传什么

做法和 LLM 一样：attention 按 head 切投影矩阵，MLP 切中间的宽度，每张卡算出一部分结果，再用 all-reduce 加起来。每层两次 all-reduce，每次都是整个 $$[N, d]$$ 的张量。

一次 all-reduce，每张卡要传 $$2\frac{p-1}{p}$$ 倍的张量。4 张卡、FLUX 是 42 MB。FLUX 的 19 个双流块每块两次，38 个单流块把 attention 和 MLP 的输出拼在一起过同一个矩阵，每块只要一次，共 76 次，3.2 GB。

| 每次前向每卡传输 | FLUX，4 卡 | Wan2.2 720p，8 卡 |
|---|---:|---:|
| Ulysses | 1.2 GB | 13.5 GB |
| Ring、K/V gather | 2.4 GB | 54 GB |
| 张量并行 | 3.2 GB | 108 GB |

Table: 张量并行与序列并行的通信量

张量并行传得最多，而且加完才能继续，没法和计算重叠。卡越多差距越大。

### 2. 什么时候选它

只看字节，永远不该用它。实测里有两种情况它更好。

**第一，要省显存**。它是唯一把权重和计算一起切开的办法。Wan-Animate-2 两张卡，张量并行每张 36.6 GiB，Ulysses 58.1 GiB。

**第二，小图、2 张卡**。序列只有几千个 token 时，通信本来就只有几毫秒，胜负由别的因素决定：

| 模型 | 卡 | 单卡 | 张量并行 2 | Ulysses 2 |
|---|---|---:|---:|---:|
| FLUX.3 Klein Base，1024² | H200，NVLink | 6.85 s | **4.27 s** | 4.68 s |
| Krea-2-Turbo，1024² | H200，NVLink | — | 1.7× | 1.7× |
| Ideogram 4.6 Turbo，1024² | RTX 5090，PCIe | 5.24 s | **3.74 s** | 9.38 s |
| Ideogram 4.6 Turbo，2048² | RTX 5090，PCIe | 28.76 s | **19.57 s** | 77.58 s |

Table: 两张卡上的张量并行与 Ulysses 实测（SGLang v1.0.1 cookbook）

最后两行最意外：两张 5090 用 Ulysses，**比一张卡还慢**。按字节算，它传的比张量并行少一半，这个结果用上面的公式解释不了。文档的说明有两条：消费卡之间没有 NVLink，all-to-all 开销很大；Ulysses 要每张卡放完整权重，文本编码器只好 offload。**公式用来缩小范围，最后要在自己的机器上量**。

超过 2 张卡，张量并行很少再占优。

## 六、流水线：每张卡拿一部分层

### 1. 普通流水线：省显存，不省时间

把 DiT 的层分成几段，每张卡一段，算完传给下一张卡。每次前向只在段与段之间传一次 $$[N, d]$$，FLUX 是 28 MB。

问题是**同一时刻只有一张卡在干活**：第 2 段要等第 1 段算完。有 CFG 时稍好，第 1 段算完有 prompt 的那次，可以接着算没有 prompt 的那次，两张卡 4 份活用 3 份时间做完，理论上快 1.33 倍。

SGLang v1.0.1 的 `--pp-size`（目前支持 Wan2.1、Wan2.2）和 vLLM-Omni 的 `--pipeline-parallel-size` 就是这种。vLLM-Omni 的文档写得很明白：它用来省显存，不是用来降延迟的。

### 2. PipeFusion：用上一步的 K / V 填满流水线

要让几张卡同时忙，就得把一次前向拆成几份接连送进去。把图切成 4 个 patch 可以吗？难点还是 attention：算 patch 1 时要看 patch 2、3、4 的 K / V，而它们还没算。

PipeFusion 的办法来自[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)：相邻两步很像，**还没算到的 patch，就用它上一步的 K / V**。

![PipeFusion 的时间线](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-pipefusion-timeline.svg)

![PipeFusion 的 K / V 槽位：本步与上一步](/img/in-post/multi-gpu-diffusion-pipefusion-kv-slots.svg)

**说明**：

- 例子是 FLUX 1024²，4096 个图像 token 切成 4 个 patch，每个 1024。文本 token 的 K / V 不放进这个缓存。
- 算到某个 patch 时，先把它的新 K / V 写进自己的槽位，再用整段 K / V 做 attention。排在它前面的槽位是本步的，后面的是上一步的。
- P1 看到的 K / V 有 3/4 是旧的，P4 看到的全是新的。
- 每张卡只存自己那几层的 K / V。4 张卡跑 FLUX，每张 0.8 GB。

{% include anim.html name="multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-pipefusion-steps" title="PipeFusion 流水线与各 stage K / V 槽位的逐步演示（p = 4、M = 4）：warmup 整段同步一步，之后 patch 逐时刻流过 stage、每个 stage 只改写当前 patch 的槽位，下一步的 P1 只等 S4 回传" %}

第一步没有「上一步」可用，要老老实实整段算一遍（xDiT 的 `--warmup_steps`，默认 1）。

它传得极少，每步 28 MB，和层数无关。同样 4 张卡，Ulysses 要传 43 倍。所以它适合慢互联。假设两台机器用 25 Gbps 的以太网相连，每秒约 3 GB：跨机器用 PipeFusion，每步传 10 ms；用 Ring，每层都要传，每步 1.6 GB，约 0.5 s，比计算本身还久。

> [!NOTE] Java 经验参照：读到稍旧的缓存值
>
> 用上一步的 K / V，很像从本地缓存读到一个还没刷新的值：允许旧一点，换掉一次远程调用。
>
> 区别在后果。缓存里的旧值是暂时的，下次读就对了；这里的旧值会**算进结果**，误差一直留在图里。能不能用，看的不是旧了多久，而是这一步和上一步有多像。所以它在 28 步的模型上可行，在 4 步的模型上不行。

### 3. DistriFusion：同样的想法，不切层

DistriFusion 更早提出「用上一步的值」。它不切层：每张卡负责一块画面，跑完整的网络；本步新算的 K / V 在后台发给别人，下一步才用。

代价在显存：每张卡都要存**全部层、全部 token** 的旧 K / V。FLUX 是 3.2 GB，Wan 720p 是 62 GB，视频上用不了。PipeFusion 每张卡只存自己那几层，权重也跟着切开，这是它的改进。

### 4. 现在还用不用

用得不多。四个引擎里只有 xDiT 实现了 PipeFusion，0.8.0 的支持表里也只有 FLUX.1-dev、FLUX.2 和 SD3.5，**没有视频模型**。它的实测来自两台 8×L40（FLUX.1-dev）：

| 分辨率 | 16 张卡的最佳组合 | 比 8 张卡快 |
|---|---|---:|
| 1024² | Ulysses 4 × PipeFusion 4 | 1.16× |
| 2048² | — | 没有变快 |
| 4096² | Ulysses 2 × Ring 2 × PipeFusion 4 | 1.9× |

Table: 跨机器的 PipeFusion 实测（xDiT 归档文档）

卡翻一倍只快 16%，不如多跑一个副本。值得考虑它的场景很窄：没有 NVLink 的机器，跑超高分辨率的单张图，步数在 20 步以上。

## 七、权重和 VAE 怎样切

### 1. FSDP：权重分片，用时再收

序列并行要求每张卡都有完整的权重。Wan2.2 两份专家 53.2 GiB，加上激活就很紧张。FSDP 把权重也分片放：每张卡只存 $$1/p$$，算到某一层之前，从各张卡把这一层收齐，算完就扔。

它不减少计算，每次前向要多传一遍权重：FLUX 4 张卡约 18 GB，Wan 8 张卡约 25 GB。提前收下一层，可以藏掉一部分时间。Wan 官方的 8 卡 155.1 秒，用的就是 FSDP 加 Ulysses 8。

和张量并行比一比。MiniMax-H3 在 4 张 H100 上：

| 切法 | 时间 | 每卡显存峰值 |
|---|---:|---:|
| 张量并行 2 × Ulysses 2 | 13.25 s | 66.0 GB |
| FSDP + Ulysses 4 | 13.36 s | 57.0 GB |
| 张量并行 4 | 13.86 s | 49.8 GB |

Table: 三种省权重的办法（SGLang v1.0.1 cookbook）

时间只差 5%，显存差 25%。FSDP 不占卡数的名额，能和 Ulysses 叠在同样几张卡上。SGLang 用 `--use-fsdp-inference`，vLLM-Omni 用 `--use-hsdp`（和张量并行、流水线互斥）。

### 2. 并行 VAE：边界向邻居借一行

VAE 解码的显存峰值很高：Wan 720p 81 帧不分块要 107 GiB。xDiT 在 80 GB 的 A100 上发现，FLUX 超过 2048² 时 DiT 能跑，VAE 先爆了。

DiT 用的几张卡，解码时正好闲着。把 latent 按高度切成几条，每张卡解码一条。卷积要看上下几行，边界处就**向邻居借一行**（halo）：

![并行 VAE 的边界行](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-halo.svg)

每层卷积借一次，传得很少，峰值降到约 $$1/p$$。另一种做法是让每张卡解码几个有重叠的方块，再混合接缝；它不用每层借行，但重叠的部分要重复算。两者的区别见[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)的分块解码一节。

实测：LTX-2.5 在两张 5090 上按高度切，解码 2.2 → 1.1 s。少步模型里 VAE 占比高，这一项的收益更明显。

### 3. 文本编码器

编码 prompt 时，DiT 的卡都闲着。SGLang 的 `--encoder-parallel` 可以把编码器也切到这几张卡上，但**只有大的编码器才划算**：H100 上 T5（宽 4096）变快，Qwen3（宽 2560）反而慢 35%，CLIP-L 慢 50%。默认的 `auto` 就按这个规则决定，不用手动设。

## 八、组合与选择

### 1. 九种切法的实测

各维的份数相乘，等于卡数：

$$
p_\text{副本} \times p_\text{CFG} \times p_\text{Ulysses} \times p_\text{Ring} \times p_\text{TP} \times p_\text{流水线} = \text{卡数}
$$

FSDP、并行 VAE、编码器并行复用同样的卡，不乘进去。

SGLang 在同一个 14B 视频模型上把主要组合都测了一遍：

![同一个 14B 视频模型，九种切法的时间与显存](/img/in-post/multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-layouts.svg)

（960×528、237 帧，分 7 段生成；SGLang 0.5.22，开了文本编码器 offload。）

**说明**：

- **CFG 并行永远先用**。2 张卡里它最快，4 张卡里最快的组合也有它。
- **剩下的卡给序列并行**，4 张卡 3.51 倍。
- **显存不够，把 Ulysses 换成张量并行**：慢 12%，每张卡从 58 降到 38 GiB。
- **越往下越省显存、越慢**，没有一种两头都占。

这也是 SGLang 的默认选择：4 张卡、有 CFG，自动用 CFG 2 × 序列并行 2。

加卡还要看花的总时间。MAGI-2 用 2、4、8 张卡分别是 689、348、253 秒，折合 1378、1393、2028 卡秒。从 4 张加到 8 张，快了 1.37 倍，每段视频的成本贵了 46%。两个 4 卡的副本，总产量比一个 8 卡的副本高。

### 2. 按互联选

| 切法 | 多久传一次 | NVLink | 机器内 PCIe | 跨机器 |
|---|---|---|---|---|
| 数据并行 | 不传 | ✓ | ✓ | ✓ |
| CFG 并行 | 每步一次，0.5–10 MB | ✓ | ✓ | ✓ |
| 流水线、PipeFusion | 每段边界一次 | 不需要 | ✓ | ✓ |
| Ring | 每层，边传边算 | ✓ | 可以试 | InfiniBand 上可行 |
| Ulysses、K/V gather | 每层，要等 | ✓ | 要实测，可能变慢 | ✗ |
| 张量并行 | 每层两次，要等 | ✓，2 张卡为宜 | 2 张卡可以 | ✗ |

Table: 各种切法对互联的要求

PCIe 上还要看卡插在哪里。xDiT 在 8 张 L40 的机器上跑 FLUX.1-schnell 1024²，4 张卡 1.41 s，**8 张卡反而更慢**，因为数据要跨过两颗 CPU 之间的 QPI。换成 2048²，计算多了，8 张卡才重新领先，3.67 s。

几类模型在 NVLink 单机上的起点：

| 模型 | 先试 | 再比 |
|---|---|---|
| 没有 CFG 的图像模型（FLUX.1-dev、FLUX.3 Klein） | 2 张卡：张量并行 2 与序列并行 2 各量一次；4 张卡：Ulysses 4 | 张量并行 2 × Ulysses 2 |
| 有 CFG 的图像模型（Qwen-Image、SD3.5） | CFG 2 × Ulysses 2–4 | 显存紧时 CFG 2 × 张量并行 2 |
| 有 CFG 的视频模型（Wan2.2） | CFG 2 × Ulysses 4，开并行 VAE | FSDP + Ulysses 8 |
| 没有 CFG 的视频模型（HunyuanVideo、少步视频） | Ulysses 4 或 8 | 显存紧时叠 FSDP |

Table: 不同模型的起步配置

### 3. 少步模型和自回归视频上还成不成立

| 切法 | 几十步的模型 | 4–8 步的模型 | 自回归视频 |
|---|---|---|---|
| CFG 并行 | ✓ | ✗ 没有 CFG 了 | ✗ 没有 CFG 了 |
| 序列并行 | ✓ | ✓ 图像要先算算值不值 | ✓ 每次前向 token 少，通信占比变大；不能用 K/V gather |
| 张量并行 | ✓ | ✓ | ✓ |
| PipeFusion | ✓ | ✗ 相邻两步不像 | ✗ |
| 并行 VAE | ✓ | ✓ 收益更大 | ✓ |
| 数据并行 | ✓ | ✓ 图像的默认选择 | ✓ 同一个会话只能去同一个副本 |

Table: 各种切法在三类模型上还成不成立

少了 CFG 并行，序列并行就成了少步视频模型的主力。蒸馏版的 Wan-Animate-2，2 张卡用 Ulysses 快 1.73 倍，4 张卡 2.69 倍，不如多步版的 3.51 倍。少步图像模型的取舍见[《少步模型》](/few-step-diffusion-models-after-distillation.html)。

### 4. 四个引擎的参数

| | SGLang v1.0.1 | vLLM-Omni v0.34.0 | xDiT 0.8.0 | diffusers v0.44.0 |
|---|---|---|---|---|
| CFG 并行 | `--enable-cfg-parallel` | `--cfg-parallel-size` | `--use_cfg_parallel` | — |
| Ulysses / Ring | `--ulysses-degree` / `--ring-degree` | `--usp` / `--ring` | `--ulysses_degree` / `--ring_degree` | `ContextParallelConfig` |
| K/V gather | `--kv-gather-degree` | `--allgather-degree` | — | — |
| 张量并行 | `--tp-size` | `--tensor-parallel-size` | 多数模型不支持 | `TensorParallelConfig` |
| 流水线 | `--pp-size`，只有 Wan | `--pipeline-parallel-size` | PipeFusion | — |
| 权重分片 | `--use-fsdp-inference` | `--use-hsdp` | `--fully_shard_degree` | — |
| 并行 VAE | 多卡时自动 | `--vae-patch-parallel-size` | `--use_parallel_vae` | — |
| 副本 | `--dp-size` | 部署配置 | `--data_parallel_degree` | — |

Table: 多卡切法在四个引擎里的参数

SGLang 里 8 张卡跑 Wan2.2：

```bash
sglang serve --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --num-gpus 8 --enable-cfg-parallel --ulysses-degree 4
```

不写这些参数时，引擎会自己选一种。升级版本后默认值可能会变，**生产环境最好写死**：换一种切法，同一个 seed 的输出也会略有不同。

## 九、本文小结

| 项 | 规则 | 数字 |
|---|---|---|
| 要吞吐 | 一张卡一个请求 | 4 卡 4 倍，切请求只有 2.6 倍 |
| CFG 并行 | 有 CFG 就先用，每步传一次 | 2 卡 1.94×；Wan 每步 10 MB |
| Ulysses | 换成按 head 分；单机主力 | FLUX 4 卡 1.2 GB / 步；Wan 8 卡 6.7× |
| Ring | K / V 轮流传，边传边算；跨机器用 | 两台 8×H200 比一台快 1.57–1.72× |
| K/V gather | 一次收齐；2 卡时和 Ulysses 一样多 | SGLang 2 卡的默认 |
| token 越多越划算 | 通信 ∝ $$N$$，attention ∝ $$N^2$$ | 通信占比：图像 10%，视频 2% |
| 张量并行 | 传得最多，最省显存；小图 2 卡可能最快 | FLUX.3 2 卡 4.27 s，Ulysses 4.68 s |
| PipeFusion | 借上一步的 K / V；慢互联、多步、图像 | 每步 28 MB；只有 xDiT 支持 |
| FSDP | 权重分片，不占卡数名额 | 每次前向多传一遍权重 |
| 并行 VAE | 边界借一行 | 峰值约 $$1/p$$ |
| 加卡的代价 | 看卡秒 | MAGI-2 4 → 8 卡：快 1.37×，贵 46% |

Table: 多卡并行的规则与数字小结

**落地顺序**：

1. 先在单卡上把编译和 attention 后端调好，量出基线；
2. 单卡延迟满足要求，就停在这里，加副本；
3. 不满足，且模型有 CFG：先上 CFG 并行；
4. 还不够：剩下的卡给序列并行，同时量一次张量并行（图像、2 张卡、PCIe 尤其要量）；
5. 显存不够：依次试 FSDP、张量并行；VAE 爆了开并行 VAE；
6. 每换一种切法，记录每步时间、通信占比（`torch.profiler` 里的 NCCL 时间）和每卡显存峰值，和本文的公式对一遍，差得远就查拓扑；
7. 每加一次卡都算一遍卡秒，贵得不值就退回去；
8. 选定之后把参数写死，用同一种切法做质量回归。

8 张卡把 Wan2.2 降到 155 秒，离实时还很远。序列并行只是把 $$N^2$$ 分给几张卡，总量没有变。下一步是让 attention 本身少算一些：[《视频的稀疏 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)。

## 十、自测

1. 批量出图，只关心每小时多少张，8 张卡怎么用？

   <details markdown="1">
   <summary>答案</summary>
   8 个副本，每张卡各跑各的，吞吐是 8 倍。切一个请求到不了线性，4 张 H100 跑 FLUX.1-dev 只有 2.6 倍。只有延迟不够或者放不下时才切。详见[第二章](#二要延迟还是要吞吐)。
   </details>

2. CFG 并行为什么几乎不需要通信？FLUX.1-dev 为什么用不上？

   <details markdown="1">
   <summary>答案</summary>
   两次前向互不相干，只在每步末尾合成一次，传的是模型输出，Wan 720p 约 10 MB。FLUX.1-dev 做过 guidance 蒸馏，每步只有一次前向，没有第二份可以分出去。详见[第三章](#三cfg-并行两次前向放两张卡)。
   </details>

3. 8 个 token、4 个 head、4 张卡，Ulysses 一次交换里每张卡要送出多少？为什么卡越多每张卡传得越少？

   <details markdown="1">
   <summary>答案</summary>
   每张卡有 2 × 4 = 8 格，留下 2 格，送出 6 格。每张卡的份额是 $$1/p$$，送走其中的 $$(p-1)/p$$，相乘是 $$(p-1)/p^2$$，随 $$p$$ 增大而减小。Ring 和 K/V gather 每张卡都要看到全部 K / V，不会减少。详见[第四章](#四序列并行每张卡拿一部分-token)。
   </details>

4. 4 张卡用 Ulysses 跑 FLUX，每张卡的权重是多少？要省权重该用什么？

   <details markdown="1">
   <summary>答案</summary>
   每张卡仍是完整的 22.2 GiB，序列并行只分 token。要省权重，用 FSDP（和 Ulysses 叠在同样的卡上，多传一遍权重）、张量并行（通信多）或流水线（卡会空等）。详见[第四章](#四序列并行每张卡拿一部分-token)、[第七章](#七权重和-vae-怎样切)。
   </details>

5. 两张 RTX 5090，跑一个 1024² 的图像模型，Ulysses 比单卡还慢。先换什么试试？

   <details markdown="1">
   <summary>答案</summary>
   换张量并行。消费卡之间走 PCIe，all-to-all 很慢；张量并行还把权重分成两半，文本编码器不用再 offload。SGLang 测 Ideogram 4.6 Turbo：单卡 5.24 s，张量并行 3.74 s，Ulysses 9.38 s。如果模型有 CFG，先试 CFG 并行。详见[第五章](#五张量并行每张卡拿一部分权重)。
   </details>

6. PipeFusion 里，算 patch 1 时用到的 K / V 有多少是旧的？为什么 4 步的模型不能用？

   <details markdown="1">
   <summary>答案</summary>
   切成 4 个 patch 时，3/4 是上一步的。前提是相邻两步很像，4 步模型每一步都跨一大段，旧的 K / V 和新的差很多；而且第一步必须整段算，4 步里就占掉一步。详见[第六章](#六流水线每张卡拿一部分层)。
   </details>

7. 单机 8 卡用 Ulysses 8，想扩到两台机器，把 `--ulysses-degree` 改成 16 行不行？

   <details markdown="1">
   <summary>答案</summary>
   不行。all-to-all 会跨到慢得多的机器间网络上，head 数也未必能被 16 整除。应当保持机器内 Ulysses 8，跨机器用 Ring 2，并确认这个模型的跨机器 Ring 验证过。如果只是要吞吐，两台各跑一个副本更简单。详见[第四章](#四序列并行每张卡拿一部分-token)、[第八章](#八组合与选择)。
   </details>

[^q0]: CFG 并行 2 × 序列并行 2。SGLang 在 GB200 上测同类的 Wan-Animate-2 14B，单卡 993 s，这样切是 283 s，快 3.51 倍；只用 Ulysses 4 是 3.13 倍，张量并行 4 是 2.62 倍。显存不够时把序列并行换成张量并行，慢 12%，每张卡省 21 GiB。详见[第八章](#八组合与选择)。

[^q1]: Ulysses 每层每张卡传 $$4\frac{p-1}{p^2}Nd$$ 个数。4 张卡时，FLUX 每步 1.2 GB，Wan2.2 720p 每次前向 23 GB。通信和 token 数成正比，attention 的计算和 token 数的平方成正比，所以 token 越多通信占比越小：FLUX 约 10%，Wan 约 2%。Wan2.2 官方 8 张 H100 快 6.7 倍。详见[第四章](#四序列并行每张卡拿一部分-token)。

[^q2]: PCIe：Ulysses 可能比单卡还慢，先试 CFG 并行和张量并行 2。跨机器：Ulysses 和张量并行不能跨，用 Ring、CFG 并行或者多副本。少步模型：CFG 并行没有了，PipeFusion 的前提也不成立，剩下序列并行、张量并行和多副本。详见[第八章](#八组合与选择)。
