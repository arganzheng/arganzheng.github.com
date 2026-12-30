---
layout: post
series: diffusion-inference-infra
title: "多模态与生成模型推理（06）：多卡并行——序列并行、CFG 并行与 PipeFusion，为什么不是张量并行"
subtitle: "Multi-GPU Diffusion Inference: Sequence Parallelism, CFG Parallelism and PipeFusion"
tags: [Diffusion, DiT, Inference, Sequence Parallelism, xDiT, PipeFusion, NCCL, AI, AI-Infra]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 SGLang v0.5.19（2026-09-03）发布于本文日期之后。

LLM serving 用多卡有两个理由：权重放不下（70B 的 140 GB 要切到几张卡上）、每步读权重的时间要切短（memory-bound，TP 让每张卡只读 1/p）。扩散推理的多卡理由不同：FLUX 的 22 GiB 一张卡放得下；单请求已经 compute-bound，多卡的目标是**把一个请求的 FLOPs 分到 p 张卡上、让墙钟缩短 p 倍**——而视频再加一个：14 GiB 的激活与几分钟的单卡时间让单卡本身不可接受。目标不同，切法就不同。

切一个 DiT 前向有四种刀法：

1. 切**序列**（每张卡持有 $$N/p$$ 个 token，attention 时交换 K / V 或交换 head——Ulysses、Ring、USP）；
2. 切 **CFG 分支**（条件与无条件各一组卡，每步末交换一次预测）；
3. 切**层 + patch**（每张卡持有几层、latent 切成 patch 流过各层——PipeFusion，利用[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)的时间冗余让流水线不等）；
4. 切**权重**（LLM 的张量并行，或 FSDP 式的分片 + all-gather）。

它们的通信量差几十倍，适合的互联从 NVLink 到以太网；混合并行把它们的乘积配成 GPU 数。xDiT 是这些方法的源头与参考实现，SGLang Diffusion 与 vLLM-Omni 都实现了其中的 USP 与 CFG 并行。

本篇要回答的核心问题是：

> **8 张 H100 生成一张 FLUX 1024²，Ulysses 8 与 TP 8 各通信多少字节、几秒？[^q0] 两台以太网互联的 8×L40 该选什么组合，为什么 PipeFusion 在这里赢？[^q1] 为什么视频模型上序列并行是必需而不是可选？[^q2]**

## 一、总览

本篇先说扩散用多卡的目的与 LLM 不同（第二章）；然后逐个讲四种刀法：从 LLM 最熟悉的张量并行讲起，说明它为什么在这里不划算（第三章），再是序列并行（第四章）、CFG 并行（第五章）和利用时间冗余的 PipeFusion（第六章）；第七章是 DiT 前向之外的两项：VAE 解码怎样切、权重分片作为显存策略；第八章把这些并行乘起来配成卡数、按互联选型；第九章是实现对照与实践建议。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从多卡的目的出发，讲四种刀法，再补上 VAE 与权重分片，最后混合并行选型与实现对照
flowchart TB
    C2["<b>多卡的目的（第二章）</b><br/>• 切一个请求为延迟，吞吐永远是 DP 最优<br/>• scaling 为什么不到线性"]
    GK["<b>四种刀法（第三到六章）</b><br/>• 张量并行（第三章）<br/>◦ 每层两次 all-reduce<br/>◦ 切权重是唯一优势<br/>• 序列并行（第四章）<br/>◦ Ulysses 换 head，Ring 传 K / V<br/>◦ USP：两者的组合<br/>• CFG 并行与 data parallel（第五章）<br/>◦ 两个分支两组卡，每步交换一次预测<br/>◦ 8 卡 CFG 2 × Ulysses 4 的编组<br/>• PipeFusion 与 DistriFusion（第六章）<br/>◦ 用上一步的 K / V 代替本步通信<br/>◦ patch 级流水线"]
    C7["<b>Parallel VAE 与 FSDP（第七章）</b><br/>• VAE 解码沿高度切条带<br/>• 权重分片作为显存策略"]
    C8["<b>混合并行与选型（第八章）</b><br/>• 各并行度的乘积 = 卡数<br/>• NVLink、PCIe、跨节点各用什么<br/>• 视频上 SP 是必需"]
    C9["<b>实现对照与实践（第九章）</b><br/>• 三个引擎的并行组<br/>• 实践建议"]
    C2 -->|"先看 LLM 的做法为什么不划算"| GK
    GK -->|"DiT 之外：VAE 峰值与权重"| C7
    C7 -->|"几种切法乘起来配成卡数"| C8
    C8 -->|"各引擎里怎么配"| C9
    classDef gk fill:#e3f2fd,stroke:#1565c0;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class GK gk;
    class C2,C7,C8,C9 other;
```

**说明**：

- **多卡的目的**：扩散单请求已经 compute-bound，多卡是把一个请求的 FLOPs 分开以缩短墙钟，4 卡只有 2.63×（[第二章](#二多卡的目的)）。
- **张量并行**：在 DiT 上的切法与 LLM 相同，但同样卡数下通信最多、且在关键路径上（[第三章](#三张量并行)）。
- **序列并行**：Ulysses 的通信是 TP 的 $$1/p$$，Ring 可以与计算重叠、跨节点友好（[第四章](#四序列并行)）。
- **CFG 并行与 data parallel**：恒为 2 的免费并行，每步只交换 0.5 MB（[第五章](#五cfg-并行与-data-parallel)）。
- **PipeFusion 与 DistriFusion**：PipeFusion 的通信与层数无关，以太网互联时它赢；核心问题第二问的答案在这里（[第六章](#六pipefusion-与-distrifusion)）。
- **Parallel VAE 与 FSDP**：DiT 能跑、VAE 解码 OOM 时切 VAE；卡装不下权重时分片（[第七章](#七parallel-vae-与-fsdp)）。
- **混合并行与选型**：NVLink 上用 USP 加 CFG，PCIe / 以太网上加 PipeFusion；视频上 SP 是必需，是核心问题第三问的答案（[第八章](#八混合并行与选型)）。
- **实现对照与实践**：三个引擎的并行组写法几乎相同，都从 vLLM / Megatron 演化来（[第九章](#九实现对照与实践)）。

### 1. 8 张卡怎么切：四种并行各通信多少

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 250}}}%%
%% 图：四种刀法：切序列（Ulysses / Ring / USP）、切 CFG、切层加 patch（PipeFusion）、切权重（TP）
flowchart TB
    subgraph SP["切序列：Ulysses / Ring / USP"]
        direction LR
        S1["卡 0：token 0–N/4"] ~~~ S2["卡 1：N/4–N/2"] ~~~ S3["卡 2"] ~~~ S4["卡 3"]
        SPN["<b>计算与交换</b><br/>• 线性层各算自己的 token<br/>• attention 时交换：Ulysses 换 head（all-to-all），Ring 传 K/V（P2P 环）"]
    end
    subgraph CFG["切 CFG：CFG 并行"]
        direction LR
        C1["卡组 A：条件分支"] ~~~ C2["卡组 B：无条件分支"]
        CFGN["<b>每步末交换一次预测 $$\epsilon$$</b><br/>[N_img, c·p²]：0.5 MB"]
    end
    subgraph PF["切层 + patch：PipeFusion"]
        direction LR
        P1["卡 0：层 1–14"] --> P2["卡 1：层 15–28"] --> P3["卡 2：层 29–42"] --> P4["卡 3：层 43–57"]
        PFN["<b>patch 流水</b><br/>• latent 切 M 个 patch 依次流过<br/>• attention 的 K/V：还没算到的 patch 用上一步的（stale）"]
    end
    subgraph TP["切权重：张量并行 / FSDP"]
        direction LR
        T1["每卡持 1/4 权重"]
        TPN["<b>每层的通信</b><br/>• TP：每层两次 all-reduce [N, d]<br/>• FSDP：每层 all-gather 权重"]
    end

    SP ~~~ CFG ~~~ PF ~~~ TP
    classDef good fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef mid fill:#fff7e0,stroke:#c98a00,color:#222
    classDef bad fill:#fff0f0,stroke:#c0504d,color:#222
    class SPN,CFGN good
    class PFN mid
    class TPN bad
```

**每步每卡的通信量**（FLUX.1-dev 1024²：$$N = 4608$$、$$d = 3072$$、$$L = 57$$，一个 $$[N, d]$$ bf16 张量 28 MB；$$p = 4$$；Wan2.1-14B 720p 81 帧：$$N = 75{,}600$$、$$d = 5120$$、$$L = 40$$，一个张量 774 MB；$$p = 8$$）：

| 刀法 | 每层通信 | FLUX 每步（$$p=4$$） | Wan 每次前向（$$p=8$$） | 能否与计算重叠 | 权重 | 适合的互联 |
|---|---|---|---|---|---|---|
| **张量并行** | 2 次 all-reduce：$$4\frac{p-1}{p} N d$$（FLUX 单流块只有 1 次） | 3.2 GB | 108 GB | 难（在关键路径上） | 切 $$1/p$$ | NVLink |
| **Ulysses** | Q、K、V、O 各一份 all-to-all：$$4\frac{p-1}{p^2} N d$$ | 1.2 GB | 13.5 GB | 部分 | 复制 | NVLink（all-to-all 对拓扑敏感） |
| **Ring** | K / V 绕环：$$2\frac{p-1}{p} N d$$ | 2.4 GB | 54 GB | **是**（与分块 attention 重叠） | 复制 | NVLink / 跨节点 |
| **CFG 并行** | 每步一次：$$N_\text{img} c p^2$$ | 0.5 MB | 10 MB（每步） | — | 复制 | 任何 |
| **PipeFusion** | 每步每 stage：$$N d$$（分 M 片） | 28 MB | 0.8 GB | **是**（流水线） | 切 $$1/p$$（按层） | **PCIe / 以太网** |
| **DistriFusion** | 每层 async all-gather：$$2\frac{p-1}{p} N d$$ | 2.4 GB | 54 GB | 是（用 stale 值） | 复制 | NVLink / PCIe |
| **FSDP 推理** | 每层 all-gather 权重：$$2P/L \cdot \frac{p-1}{p}$$ | 18 GB（全部权重） | 25 GB | 可预取 | 切 $$1/p$$ | NVLink |

Table: 四种刀法的每步每卡通信量

xDiT 实测（FLUX.1-dev 28 步，`torch.compile`）：

| 配置 | 1×H100 | Ulysses-2 | Ring-2 | Ulysses-2 × Ring-2 | Ulysses-4 | Ring-4 |
|---|---|---|---|---|---|---|
| 时间 | 4.30 s | 2.68 s | 2.60 s | 1.80 s | **1.63 s** | 1.98 s |
| 加速 | 1× | 1.60× | 1.65× | 2.39× | **2.63×** | 2.17× |

Table: xDiT 实测 FLUX.1-dev 各并行配置的时间

**结论**：

- **Ulysses 的通信是 TP 的 $$1/p$$（每层两次 all-reduce 时），Ring 是 TP 的一半，PipeFusion 与层数无关**。FLUX 有 38 个单流块每层只做一次 all-reduce，所以 $$p = 4$$ 时 TP 是 Ulysses 的约 2.7 倍而不是 4 倍。TP 也能用（SGLang 与 vLLM-Omni 都支持、Qwen-Image 在 H200 上验证过 TP 2），但在同样的卡数下它的通信最多、且在关键路径上；它唯一的优势是切权重——当卡装不下模型时（24 GB 卡跑 20B）才是首选。
- **NVLink 上用 USP，PCIe / 以太网上用 PipeFusion**：4 卡 H100 Ulysses 2.63×；两台以太网互联的 8×L40 上 Ulysses 的 1.2 GB / 步要 100 ms 以上（超过每卡的计算），PipeFusion 的 28 MB 可忽略，xDiT 用 Ulysses 4 × PipeFusion 4 让 16 卡比 8 卡再快 1.16 倍。
- **扩散多卡的 scaling 不到线性**：4 卡 2.63×（66% 效率），因为每卡的 GEMM 变小（$$N/p$$ 行）、通信不能全部重叠、attention 的 all-to-all 有固定开销。这是与 LLM decode 的 TP（几乎线性，因为它切的是带宽）的又一个差别。

### 2. 切完之后，每张卡上各持有什么

通信量只是账的一半；另一半是**切完之后每张卡手里有什么、哪些东西必须和别人一致**。以 4 卡 Ulysses 跑 FLUX 1024²（$$N = 4608$$）为例：

| 对象 | 每卡持有 | 要不要跨卡一致 | 在哪一刻对齐 | 不一致会怎样 |
|---|---|---|---|---|
| 1. DiT 权重 | **完整一份**（4 卡共 4 × 22.2 GiB） | 同一份 checkpoint | 加载时 | — |
| 2. latent 与残差流的 token | $$N / 4 = 1152$$ 个 | 不需要，各卡各一片 | — | — |
| 3. attention 里的 Q / K / V | all-to-all 之后变成"全部 $$N$$ 个 token 的 1/4 个 head" | 形状必须严丝合缝 | 每层 attention 前后各一次 all-to-all | 少一个参与者就 hang |
| 4. 文本 token（512 个） | 复制到每卡，或与图像 token 一起切 | 复制时天然一致 | — | 切法不整除要 padding |
| 5. adaLN 的条件向量 | 完整复制 | 必须一致 | 各卡用同一个输入算，自然一致 | 画面撕裂 |
| 6. 位置编码 | 各卡按自己 token 的**绝对**位置算 | — | 切分时必须带上位置索引 | 空间错位 |
| 7. 初始噪声 | 同一张噪声被切开的 1/4 | 必须来自同一张 | 生成的那一刻 | 各卡各自采样 → 四条互不相干的横条 |
| 8. 跨步缓存的残差与跳步决策 | 残差各存各的分片；决策必须全局一致 | 决策必须一致 | 每步一次 all-reduce | hang，或静默地出错图 |
| 9. 稀疏 attention 的掩码 | 各卡按自己那片生成 | 由形状决定，自然一致 | — | — |
| 10. 最终 latent | rank 0 收齐后解码 | — | 结尾一次 gather | — |

Table: 4 卡 Ulysses 下每张卡持有的十样东西

**说明**：

1. **真正"每卡 1/p"的只有第 2、3、7 行——token 和它的噪声。**权重、条件向量、文本都是完整复制的，所以序列并行省的是**时间**不是显存：4 卡跑 FLUX 要 4 × 22.2 GiB，不是 22.2 GiB。这是它和张量并行、FSDP 最容易混的一点，也是[第三章](#三张量并行)说 TP"唯一的优势是切权重"的意思。
2. **"不一致会怎样"有两种结果，要分开看**：第 3、8 行是**挂**（少一个参与者，集合通信等不到），第 5、6、7 行是**静默地错**（不报任何错，出一张坏图）。后一类难查得多，[《配置、评测与排障》](/diffusion-inference-configuration-evaluation-and-troubleshooting.html)把它们列进了故障表。
3. **"在哪一刻对齐"这一列就是全部的集合通信点**：每层 attention 前后的 all-to-all、每步一次 all-reduce、结尾一次 gather。任何让某张卡走上不同分支的逻辑——跳步、在线决定的稀疏模式、早停——都要先问一句：它会不会让这张卡少参加一次集合通信。
4. **换成 PipeFusion，这张表整个翻过来**：第 1 行变成每卡只持 $$L/p$$ 层的权重，第 2 行变成 patch 依次流过本 stage、每卡在自己那几层上见过全部 token，并且多出一行"上一步的 stale K / V"（FLUX 4 stage 0.8 GB）。通信量从 1.2 GB 掉到 28 MB，代价全记在新多出来的那一行上。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 多卡的目的 | 延迟 vs 显存 vs 吞吐<br/>扩散与 LLM 的差别<br/>scaling 为什么不到线性：4 卡 Ulysses 的时间拆账 |
| 三 | 张量并行 | 它在 DiT 上怎么切、通信量、何时仍是首选 |
| 四 | 序列并行 | Ulysses（换 head）<br/>Ring（传 K/V）与在线 softmax 的手算<br/>USP（组合）<br/>通信量与拓扑<br/>SP 下的线性层与 adaLN |
| 五 | CFG 并行与 data parallel | 恒为 2 的免费并行<br/>8 卡 CFG 2 × Ulysses 4 的编组<br/>与 SP 的组合 |
| 六 | PipeFusion 与 DistriFusion | 时间冗余换通信<br/>patch 流水线<br/>stale K/V 的显存<br/>DistriFusion 的异步 all-gather |
| 七 | Parallel VAE 与 FSDP | 107 GiB 的解码峰值怎么切；权重分片作为显存策略 |
| 八 | 混合并行与选型 | 乘积 = 卡数<br/>NVLink / PCIe / 跨节点的选型<br/>视频的必需 |
| 九 | 实现对照与实践 | 三个引擎的并行组；实践建议 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、多卡的目的

> [!NOTE] Java 经验参照：加机器就能线性变快
>
> 无状态服务加一倍实例，吞吐基本翻倍——实例之间不说话，扩容近似线性。这条经验在这里只对一半：**用多卡跑多个请求**（data parallel）确实接近线性，**用多卡跑同一个请求**只有 4 卡 2.63×。
>
> 差别在于切的是什么。水平扩容切的是请求，请求之间零通信；序列并行切的是一个请求内部的张量，切完每层都要通信（attention 前后各一次 all-to-all）。最接近的 Java 经验是 `parallelStream()` 在小集合上反而更慢——fork/join 的拆分与合并吃掉了收益。不同之处在于：那里的开销是一次性的拆分合并，这里是**每层付一次**，FLUX 有 57 层；而且每卡的 GEMM 也变小了（只剩 $$N/p$$ 行），GPU 本身的效率跟着下降。所以扩散服务里"延迟不够就加卡"是有上限的，到了某个卡数之后只能换"多实例跑多请求"，这正是[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)要定的那条线。

### 1. 三种目的、两种负载

| 目的 | LLM serving | 扩散 |
|---|---|---|
| **装下** | 主要理由：70B 权重 + KV 要几张卡 | 图像模型不需要（12–20B 放得下 80 GB）；视频的激活（14–23 GiB）+ 权重接近 80 GB 时需要 |
| **切短一个请求的延迟** | TP 让每步读 $$1/p$$ 的权重，接近线性 | **主要理由**：把 FLOPs 分到 p 张卡，但 GEMM 变小、通信不重叠 → 60–80% 效率 |
| **提吞吐** | batch 摊权重读取，DP 复制实例 | DP 复制实例（每张卡一个请求）——吞吐上永远比切一个请求更高 |

Table: 多卡的三种目的在 LLM 与扩散上的差别

从最后一行看，**如果只要吞吐，扩散不应该切请求**——四张卡各跑一个请求的吞吐（4 张 / 4.30 s）永远高于四张卡切一个请求（1 张 / 1.63 s = 2.63 张 / 4.30 s）。切请求是为了**延迟**：一张图 4.3 s 太慢、一段视频 24 分钟不可接受。服务的选型（[《serving 形态》](/diffusion-serving-shapes-batching-disaggregation-and-cost.html)）就是在延迟 SLO 与吞吐成本之间选 p。

### 2. scaling 为什么不到线性

理想的 4 卡是 $$4.30 / 4 = 1.08$$ s，实测 1.63 s，多出 0.55 s，摊到 28 步是每步约 20 ms。通信只占其中一小块——Ulysses 每步每卡收发 1.2 GB，按 NVLink 上 all-to-all 有效约 300 GB/s 估是每步 4 ms、28 步 0.11 s；剩下约 0.44 s（每步 16 ms）来自下面另外两处：

| 项 | 每步 | 28 步 |
|---|---:|---:|
| 理想：单卡 154 ms ÷ 4 | 38 ms | 1.08 s |
| Ulysses 通信（1.2 GB ÷ 约 300 GB/s，估） | 约 4 ms | 约 0.11 s |
| GEMM 变小 + 固定开销（差额） | 约 16 ms | 约 0.44 s |
| 实测（xDiT，4×H100，compile） | 58 ms | 1.63 s |

Table: FLUX 4 卡 Ulysses 的时间拆账

四卡 2.63× 的损失来自三处：

1. **GEMM 变小**：每卡的线性层处理 $$N/p = 1152$$ 行，$$[1152, 3072] \times [3072, 12288]$$ 的 GEMM 效率低于 $$[4608, \cdot]$$ 的——tile 填不满、wave 数少；
2. **通信不完全重叠**：Ulysses 的 all-to-all 在 attention 前后，是同步点；Ring 能重叠但每步的环有启动开销；
3. **固定开销**：kernel launch、归一化、采样器的时间不随 p 减少。`torch.compile` 在多卡上的收益（2.6× vs 单卡 1.56×）正是因为它压掉了这部分——每卡计算变短之后固定开销的占比变大。

视频上效率更高（每卡的 attention 块仍然很大、计算时间长），SGLang 的性能文档把 Ulysses 的扩展写作 "near-linear"，并建议 Wan2.2 先测纯 Ulysses。

## 三、张量并行

### 1. 在 DiT 上怎么切

与 LLM 完全相同：attention 的 QKV 投影按 head 列切、输出投影行切、一次 all-reduce；MLP 的上投影列切、下投影行切、一次 all-reduce。每层两次 all-reduce，每次的张量 $$[N, d]$$。adaLN 的调制向量每卡复制（它只处理一个条件向量）。DiT 的双流块（MMDiT）两条流各自切。

### 2. 通信量

ring all-reduce 每卡收发 $$2\frac{p-1}{p}$$ 倍张量大小，每层两次：$$4\frac{p-1}{p} N d \times 2$$ 字节。FLUX $$p = 4$$：一次 all-reduce 每卡 $$2 \times 0.75 \times 28 \text{ MB} = 42$$ MB。19 个双流块各两次；38 个单流块把 attention 与 MLP 的输出拼起来过同一个 `proj_out`，各一次。一共 $$19 \times 2 + 38 = 76$$ 次，约 3.2 GB / 步；NVLink（H100 每卡 900 GB/s 双向，all-reduce 有效约 300 GB/s）约 11 ms——对比 4 卡每步计算约 40 ms，通信占两成且在关键路径上。Wan $$p = 8$$：$$4 \times 0.875 \times 774 = 2.7$$ GB / 层，40 层每次前向 108 GB，约 0.36 s——对比每次前向计算 1.8 s（CFG 一步两次前向，共 3.6 s），约 20%。

### 3. 何时仍是首选

- **卡装不下模型**：24 GB 卡跑 Qwen-Image 20B（38 GiB bf16），TP 2 把权重切成 19 GiB 各一份。SP 复制权重帮不上，FSDP 推理（第七章）是另一选项；
- **图像模型 + NVLink + 小 p**：$$N$$ 只有 4608 时 TP 2 的通信不到 10 ms，实现最成熟（SGLang 的 Qwen-Image 推荐配置之一就是 `--tp-size 2`，配 custom all-reduce）。

其余情况序列并行更好。TP 的通信是 Ulysses 的 $$p$$ 倍（FLUX 因为单流块少一次 all-reduce，是 $$\tfrac{2}{3}p$$ 倍）、Ring 的 2 倍，在 $$p = 8$$ 与长序列上无法接受。

## 四、序列并行

### 1. Ulysses：换 head

DeepSpeed-Ulysses（Jacobs 等 2023）的思路：线性层不需要通信——每卡持有 $$N/p$$ 个 token，QKV 投影、MLP 各算自己的 token（权重复制）。只有 attention 需要看全部 token。Ulysses 在 attention 前做一次 **all-to-all**：把"每卡 $$N/p$$ 个 token 的全部 $$h$$ 个 head"重排成"每卡全部 $$N$$ 个 token 的 $$h/p$$ 个 head"——每卡对自己的 $$h/p$$ 个 head 做完整的 attention（不需要任何通信、直接调 FlashAttention），attention 后再一次 all-to-all 换回来。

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

每层要交换 Q、K、V、O 四个张量，每个每卡收发 $$\frac{p-1}{p} \cdot \frac{N d}{p}$$——总量 $$4\frac{p-1}{p^2} N d$$，是 TP 的 $$1/p$$。SGLang 把 Q、K、V 按目的卡打包、一次 all-to-all 发出（`_usp_input_all_to_all_qkv`，不满足打包条件时才退回三次），每层两次集合通信，字节数不变；xDiT（`use_pack_qkv` 默认关）与 vLLM-Omni 分三次发 Q、K、V。限制：**$$p$$ 必须整除 head 数**（FLUX 24 个 head → $$p \le 24$$ 且整除；Wan 40 个 → 1 / 2 / 4 / 5 / 8）；all-to-all 是 NCCL 里对拓扑最敏感的集合操作，跨节点性能差。

{% include anim.html name="multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-ulysses-steps" title="Ulysses 两次 all-to-all 的逐步演示（缩小为 4 卡、8 个 token、4 个 head）：Q、K、V 打包一次换成按 head 切，attention 后输出再换回" %}

### 2. Ring：传 K / V

Ring Attention（Liu 等 2023）不换 head，换 K / V：每卡持有自己 $$N/p$$ 个 token 的 Q、K、V，对自己的 Q 做 attention 时需要全部 token 的 K / V——把 K / V 块沿环传：第 $$i$$ 轮用第 $$(r + i) \bmod p$$ 卡的 K / V 块算一部分分数、在线 softmax 累加，同时把这块 K / V 传给下一卡。$$p$$ 轮之后每卡的 Q 看过了全部 K / V。通信是 P2P、总量 $$2\frac{p-1}{p} N d$$（每卡收到全部 K / V），**与计算重叠**（传下一块时算这一块）；不要求整除 head 数；P2P 跨节点友好。缺点：每轮的 attention 块变小（$$N/p \times N/p$$），kernel 效率降；$$p$$ 大时环的轮数多、每轮的固定开销累积——xDiT 的表里 Ring-4（1.98 s）慢于 Ulysses-4（1.63 s）。

Ring 能分块算的前提是**在线 softmax**：softmax 的分母要对全部 key 求和，但可以一块一块地累加，每来一块就用新的最大值把旧的部分和重标一次。手算一个 query、4 个 key 分在两张卡上（标量 value 便于验算）：

| 量 | 卡 0 的 K / V 块 | 卡 1 的 K / V 块 |
|---|---|---|
| 分数 $$s = q \cdot k$$ | 2、1 | 3、0 |
| value | 10、20 | 30、40 |

Table: 一个 query 对两块 K / V 的分数与 value

1. 第 1 轮用本卡的块：最大值 $$m = 2$$，分母 $$\ell = e^{0} + e^{-1} = 1.368$$，未归一化输出 $$o = 1 \times 10 + 0.368 \times 20 = 17.36$$。
2. 第 2 轮收到卡 1 的块：新最大值 3，旧的部分乘 $$e^{2-3} = 0.368$$ 重标：$$\ell = 1.368 \times 0.368 + (e^{0} + e^{-3}) = 1.553$$，$$o = 17.36 \times 0.368 + (1 \times 30 + 0.050 \times 40) = 38.38$$。
3. 输出 $$o / \ell = 38.38 / 1.553 = 24.71$$，与一次性对 4 个分数做 softmax 的 $$\frac{7.39 \times 10 + 2.72 \times 20 + 20.09 \times 30 + 1 \times 40}{31.19} = 24.71$$ 相同。

每卡只需在本地保存 $$m$$、$$\ell$$、$$o$$ 三个量，K / V 块用完即可丢弃并传给下一卡——这就是 Ring 不必在任何一张卡上凑齐全部 $$N$$ 个 token 的 K / V、通信又能与计算重叠的原因。FlashAttention 在一张卡内部按块循环用的是同一套递推。

### 3. USP：两者的组合

USP（Fang & Zhao 2024，xDiT 的"Unified Sequence Parallelism"）把两者做成二维：$$p = p_\text{ulysses} \times p_\text{ring}$$，节点内用 Ulysses（NVLink 上 all-to-all 快）、跨节点用 Ring（P2P 跨 IB（InfiniBand，高带宽低延迟的 RDMA 网络）/ 以太网）。它也解除了 Ulysses 的 head 整除限制（Ulysses 度只需整除 head 数，Ring 度任意）。xDiT 的表里 Ulysses-2 × Ring-2（1.80 s）介于 Ulysses-4 与 Ring-4 之间——单节点 NVLink 上纯 Ulysses 最优，USP 的价值在跨节点：SGLang 的跨节点 SP 文档明确"节点内 Ulysses、跨节点 Ring"。

### 4. SP 下的其他部件

- **线性层、MLP、归一化**：各卡算自己的 token，无通信；
- **adaLN 调制**：条件向量每卡复制，无通信；
- **RoPE / 位置编码**：每卡按自己 token 的绝对位置算——切分时必须带上位置索引；
- **文本 token**（MMDiT）：xDiT 把文本 token 复制到每卡（`joint_strategy`），SGLang v0.5.19 默认把文本 token 与图像 token 一起切（`should_shard_text`，切不匀时才退回复制的 "replicated prefix"）——两种都可以，复制更简单但 attention 里每卡多算一份；
- **cross-attention 的文本 K / V**（Wan）：每卡复制，跨步缓存；
- **文本编码器**：SGLang 的 fold（`--encoder-parallel fold`）把编码器权重按 TP 切到副本里的各张 DiT 卡上，文本编码也并行了；vLLM-Omni 的 `--text-encoder-tp-size` 与 xDiT 的 `--text_encoder_tp_degree` 是同一思路；
- **跨步缓存的决策**（[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)）：必须全局一致——all-reduce 信号后统一比阈值；
- **VAE**：默认 rank 0 单卡解码（其他卡空等），或 Parallel VAE（第七章）。

## 五、CFG 并行与 data parallel

### 1. CFG 并行

CFG 模型（SD3、Qwen-Image、Wan）每步两次前向，输入不同（条件 / 无条件）、网络相同、**中间完全独立**——只在步末合成 $$\hat\epsilon = \epsilon_\emptyset + w(\epsilon_c - \epsilon_\emptyset)$$ 时需要对方的输出。所以把两个分支放到两组卡上，每步只交换一次 $$[N_\text{img}, c p^2]$$ 的预测（FLUX 形状 $$4096 \times 64 \times 2$$ 字节 = 0.5 MB——文本 token 不产生预测，只有 4096 个图像 token 有；Wan $$75{,}600 \times 64 \times 2$$ 字节 = 9.7 MB）——**几乎零通信的 2 倍并行**。它恒为 2，与 SP 正交：8 卡 = CFG 2 × Ulysses 4，每个 CFG 组内 4 卡切序列。

8 张卡按 CFG 2 × Ulysses 4 编组时，每张卡有两个坐标：

```mermaid
%% 图：8 卡 CFG 2 × Ulysses 4 的编组：两个 CFG 组各 4 卡，组内每层 attention 前后各一次 all-to-all，组间每步只交换一次预测
flowchart TB
    subgraph G0["CFG 组 0：条件分支（prompt）；组内 Ulysses all-to-all，每层 attention 前后各一次"]
        direction LR
        R0["<b>GPU 0</b><br/>图像 token 0–1023"] ~~~ R1["<b>GPU 1</b><br/>图像 token 1024–2047"] ~~~ R2["<b>GPU 2</b><br/>图像 token 2048–3071"] ~~~ R3["<b>GPU 3</b><br/>图像 token 3072–4095"]
    end
    subgraph G1["CFG 组 1：无条件分支（空 prompt）；组内 Ulysses all-to-all，每层 attention 前后各一次"]
        direction LR
        R4["<b>GPU 4</b><br/>图像 token 0–1023"] ~~~ R5["<b>GPU 5</b><br/>图像 token 1024–2047"] ~~~ R6["<b>GPU 6</b><br/>图像 token 2048–3071"] ~~~ R7["<b>GPU 7</b><br/>图像 token 3072–4095"]
    end
    G0 <-- "每步末一次：GPU i 与 GPU i+4 交换自己那 1024 个 token 的预测，各自按 $$\epsilon_\emptyset + w(\epsilon_c - \epsilon_\emptyset)$$ 合成" --> G1
```

| GPU | CFG 组 | Ulysses 组内序号 | 持有的图像 token（512 个文本 token 另计：xDiT 每卡复制，SGLang 默认一起切） | attention 时持有的 head（FLUX 24 个） |
|---:|---:|---:|---|---|
| 0 | 0 | 0 | 0–1023 | 0–5 |
| 1 | 0 | 1 | 1024–2047 | 6–11 |
| 2 | 0 | 2 | 2048–3071 | 12–17 |
| 3 | 0 | 3 | 3072–4095 | 18–23 |
| 4–7 | 1 | 0–3 | 同 GPU 0–3 | 同 GPU 0–3 |

Table: CFG 2 × Ulysses 4 的 rank 编组

组内每层 attention 前后各一次 all-to-all，组间每步只交换一次：GPU $$i$$ 把自己那 1024 个图像 token 的预测（$$1024 \times 64 \times 2$$ 字节 = 131 KB）发给 GPU $$i+4$$，双方各自合成同一份结果、各自走采样器，下一步开始时两组手里的 latent 完全相同。所以两个 CFG 组可以放在两台机器上，组间只走以太网也无妨。（FLUX 没有 CFG，这里借它的形状演示；SD3 / Qwen-Image / Wan 才真正这样编组。）

SGLang 与 vLLM-Omni 都支持 CFG 并行与 SP 叠加，CFG 模型在多卡上应**先比较 CFG 2 × USP $$p/2$$ 与 USP $$p$$**——前者通信少一半（SP 组只有 $$p/2$$）、后者每卡的 GEMM 更大（一个 batch 2 的前向而不是两个 batch 1）；哪个赢取决于模型与 $$N$$，要实测。FLUX / HunyuanVideo 这类 guidance 蒸馏模型没有 CFG 分支，用不上。

### 2. data parallel

多个请求（或一个 prompt 的多张图）各占一组卡、互不通信。它是吞吐最优的并行（第二章）；xDiT 用 `--data_parallel_degree`，服务里就是多实例。

## 六、PipeFusion 与 DistriFusion

### 1. 用时间冗余换通信

[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)的观察：相邻步的激活高度相似。DistriFusion（Li 等 2024）与 PipeFusion（Wang 等 2024，xDiT）把它用到并行上：**attention 需要的"其他卡的 K / V"，用上一步的值代替**——上一步的 K / V 在这一步开始时已经在本地了，不必等本步的通信。误差与跨步缓存同源，同样在首步（没有上一步）全同步、之后用 stale 值。

> [!NOTE] Java 经验参照：读到稍旧的缓存值
>
> "用上一步的 K / V"听起来就是本地缓存读到了一个还没刷新的值：允许一点点旧，换掉一次远程调用。Java 里这么做很常见，前提也很熟悉——旧值只是**暂时**不一致，下一次读就对了。
>
> 这里不是。旧值会被**写进结果**：这一步的输出就是拿上一步的 K / V 算出来的，没有"下一次读就对了"，误差只会沿着去噪轨迹往后累积。所以判据也不一样：缓存用 TTL（旧多久），这里用的是"旧的那一步和这一步有多像"——同一个 $$\Delta t$$，在 50 步模型上两步几乎一样、在 4 步模型上是两个完全不同的位置。这就是为什么 PipeFusion 和 DistriFusion 到了[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)的 4 步模型上直接失效：不是旧得太久，是这一步和上一步本来就不像。

### 2. DistriFusion：patch 并行 + 异步 all-gather

latent 切成 $$p$$ 个空间 patch，每卡一个 patch、**复制全部权重**、跑全部层。每层 attention 前把本卡这一步的 K / V **异步** all-gather 出去（其他卡下一步才用），本步用上一步收到的其他卡的 K / V。通信量与 Ring 同（$$2\frac{p-1}{p} N d$$ / 层），但完全不在关键路径上。代价：每层每卡要存全部 $$N$$ 个 token 的 stale K / V（$$2 N d$$ 每层，FLUX 57 层 3.2 GB，Wan 40 层 62 GB——视频上不可行）。

### 3. PipeFusion：patch 级流水线

PipeFusion 把**层**切到 $$p$$ 个 stage（每卡持 $$L/p$$ 层，权重切 $$1/p$$），把 latent 切成 $$M$$ 个 patch；每步里 $$M$$ 个 patch 依次流过 $$p$$ 个 stage，像 TeraPipe 一样形成流水线——stage 1 算 patch 2 时 stage 2 在算 patch 1。attention 需要的"其他 patch 的 K / V"：排在当前 patch 之前的，本步已经算过，用本步的值；排在之后的用上一步的 stale 值（本 stage 存自己那些层的全部 patch 的 K / V：$$2 N d \cdot L/p$$，FLUX 4 stage 0.8 GB）。stage 间只传 patch 的激活边界：每步每 stage 发出 $$N d$$（分 $$M$$ 片），**与层数无关**——是 SP 的 $$1/L$$。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 280}}}%%
%% 图：PipeFusion 一个去噪步内的流水线：4 个 patch 依次流过 4 个 stage，气泡 (p−1)/(M+p−1)，跨步连续流水填掉大半
flowchart LR
    subgraph T["一个去噪步内的流水线（p = 4 stage，M = 4 patch）"]
        direction TB
        R1["时刻 1：S1(P1)"]
        R2["时刻 2：S1(P2) S2(P1)"]
        R3["时刻 3：S1(P3) S2(P2) S3(P1)"]
        R4["时刻 4：S1(P4) S2(P3) S3(P2) S4(P1)  ← 满载"]
        R5["时刻 5：S2(P4) S3(P3) S4(P2)"]
        R6["时刻 6：S3(P4) S4(P3)"]
        R7["时刻 7：S4(P4)"]
        R1 --> R2 --> R3 --> R4 --> R5 --> R6 --> R7
    end
    NOTE["<b>气泡</b><br/>• (p−1)/(M+p−1)；M = 4：43%<br/>• M 越大气泡越小，但 patch 越小 GEMM 效率越低<br/>• 跨步：下一步的 S1(P1) 可紧接本步的 S1(P4)——步间流水线把气泡填掉大半"]
    T ~~~ NOTE
    classDef full fill:#fff7e0,stroke:#c98a00,color:#222
    class R4 full
```

流水线的气泡 $$\frac{p-1}{M+p-1}$$ 在单步内不小，但扩散有几十步、步与步之间可以**连续流水**（下一步的第一个 patch 紧接着本步的最后一个 patch 进入 stage 1：它只等最后一个 stage 把本步的这个 patch 去噪完传回来，其余 patch 的 K / V 用 stale 值，不必等本步全部完成）——气泡只在整个生成的首尾出现一次。这是 PipeFusion 比 LLM 的流水线并行更好用的原因：LLM 的 decode 每步只有一个 token、流水线填不满；扩散每步有 $$M$$ 个 patch、几十步连续。

![PipeFusion 的 K / V 槽位：本步与上一步](/img/in-post/multi-gpu-diffusion-pipefusion-kv-slots.svg)

**说明**：

- 例子是 FLUX 1024²：4096 个图像 token 切成 4 个 patch，每段 1024；文本 token 的 K / V 不进这个缓存，按 xDiT 的 `CacheManager` 画（不叠加序列并行）。
- 每层先把当前 patch 的 K / V 写进自己的槽位，再把整段交给 attention：图像侧的 Q 只有一个 patch，K / V 是全部 4096 个图像 token。
- 排在当前 patch 之前的槽位是本步刚写的，排在之后的才是上一步的值；所以 P1 的 K / V 里有 3/4 是 stale，P4 的全是本步的。
- 四个 stage 各存各的层，同一时刻槽位的新旧不同：时刻 4，S1 已全部换成本步，S4 只换了 P1。

{% include anim.html name="multi-gpu-diffusion-parallelism-usp-cfg-pipefusion-pipefusion-steps" title="PipeFusion 流水线与各 stage K / V 槽位的逐步演示（p = 4、M = 4）：warmup 整段同步一步，之后 patch 逐时刻流过 stage、每个 stage 只改写当前 patch 的槽位，下一步的 P1 只等 S4 回传" %}

PipeFusion 的适用面：**弱互联**——PCIe、以太网、跨节点。xDiT 的两台 8×L40 实验：1024² 上 Ulysses 4 × PipeFusion 4 让 16 卡比 8 卡再快 1.16 倍（Ulysses 在节点内、PipeFusion 跨节点）；4096² 上 Ulysses 2 × Ring 2 × PipeFusion 4 快 1.9 倍。NVLink 上不用它（USP 更好，PipeFusion 有气泡与 stale 误差）。**少步模型不用它**（[《少步与自回归》](/few-step-and-autoregressive-video-generation-systems.html)：4 步之间无相似性，stale K / V 误差大；xDiT 对 FLUX-schnell 不用 PipeFusion）。

## 七、Parallel VAE 与 FSDP

### 1. Parallel VAE

[《负载画像》](/diffusion-inference-workload-anatomy-and-cost-ledger.html)的 VAE 解码峰值：1024² 2 GiB，2048² 8 GiB，Wan 81 帧 107 GiB。xDiT 的 FLUX 文档记录了 A100 80 GB 上 2048px 以上 VAE 直接 OOM（DiT 本身能跑）。Parallel VAE（DistVAE）把 latent 沿高度切成 $$p$$ 条带、每卡解码一条、卷积在边界需要邻居几个像素的 **halo**——每层交换边界几行；最后拼接。峰值降为 $$1/p$$，通信小（边界几行 × 通道数）。vLLM-Omni 的 `--vae-patch-parallel-size` 与 SGLang 的 parallel decode 是同一思路；tiling（[《单卡执行》](/single-gpu-diffusion-execution-attention-compile-quantization-offload.html)）是单卡的替代——串行解码各 tile，时间不减但峰值降。视频上两者常叠加：时间分块 + 空间并行。

### 2. FSDP / HSDP 推理：权重分片作为显存策略

权重切 $$1/p$$ 分片到各卡，每层前 all-gather 本层完整权重、算完释放——训练里的 FSDP 用在推理上。每步每卡要 gather 全部权重（FLUX 22 GB，NVLink 上约 50 ms，可用预取与计算重叠）。它不减少计算、只减显存，SGLang（`--use-fsdp-inference`）与 vLLM-Omni（`--use-hsdp`）都把它标为"显存策略"：多卡跑一个单卡放不下的模型（或让 SP 复制的权重不再是每卡一份）；SGLang 里它与 `--dit-layerwise-offload` 互斥（两者都在解决同一件事）。**SP + FSDP** 是视频模型在 8 × 40 GB 或 8 × 24 GB 卡上的组合：SP 切激活、FSDP 切权重。

## 八、混合并行与选型

### 1. 乘积 = 卡数

$$
p_\text{data} \times p_\text{cfg} \times p_\text{ulysses} \times p_\text{ring} \times p_\text{pipefusion} = \#\text{GPU}
$$

xDiT 的命令行就是这五个度数（另有 `--tensor_parallel_degree`，乘进同一个积）；SGLang 的是 `--num-gpus`、`--enable-cfg-parallel`、`--ulysses-degree`、`--ring-degree`（加 `--tp-size`）；vLLM-Omni 的是 `--usp`、`--ring`、`--tensor-parallel-size`、`--cfg-parallel-size`（加 `--use-hsdp` 与 `--vae-patch-parallel-size`）。约束：Ulysses 度整除 head 数；SP 度整除 $$N$$（否则 padding——SGLang 对 Wan 等视频管线默认开 `enable_sequence_shard`，按 token 而不是按帧切以减少 padding）。

### 2. 三种互联的选型

**单节点 NVLink（8×H100）**：

| 模型 | 推荐 | 备选 | 不推荐 |
|---|---|---|---|
| FLUX 1024²（无 CFG） | Ulysses 4（1.63 s）或 8；剩余卡做 DP | Ulysses 2 × Ring 2 | PipeFusion（有气泡）、TP 8 |
| Qwen-Image（CFG） | CFG 2 × Ulysses 2–4 vs Ulysses 4–8 实测 | TP 2（显存紧时） | — |
| Wan 14B 720p（CFG） | CFG 2 × Ulysses 4，VAE patch 并行 8 | Ulysses 8；加 Ring 若 all-to-all 慢 | TP |
| HunyuanVideo（无 CFG） | Ulysses 8 | Ulysses 4 × Ring 2 | — |

Table: 单节点 NVLink 的并行选型

**单节点 PCIe（8×L40 / A10）**：Ulysses 度 ≤ 2–4、其余给 PipeFusion；CFG 并行照常（通信为零）。

**跨节点**：节点内 Ulysses、跨节点 Ring（IB）或 PipeFusion（以太网）；CFG 并行的两组尽量放在两个节点上（跨节点只传 0.5 MB）。

### 3. 视频上 SP 是必需

Wan 720p 81 帧：单卡激活 14.4 GiB + 权重 26.6 GiB，129 帧 22.7 + 26.6 = 49 GiB，1080p 32 GiB 激活——80 GB 卡在 129 帧 / 1080p 上已放不下 VAE 与余量；单卡每步 29 s、50 步 24 分钟是任何服务都不能接受的延迟。SP 把激活切 $$1/p$$（每卡只持 $$N/p$$ 个 token 的 $$[N/p, d]$$ 张量）、时间切近 $$1/p$$——8 卡 USP 让 Wan 的一步从 29 s 到约 4 s、50 步 3–4 分钟，再加[《视频：长序列 attention》](/video-diffusion-long-sequence-attention-and-sparsity.html)的单卡六倍到 40 s。视频模型的**训练**同样是 FSDP + SP（Wan 的报告），序列并行是 DiT 训练与推理共用的并行——这与 LLM 里"训练用 3D 并行、推理用 TP"的分工不同。

## 九、实现对照与实践

### 1. 实现对照

| 机制 | SGLang Diffusion v0.5.19 | vLLM-Omni v0.28 | xDiT | diffusers v0.40 |
|---|---|---|---|---|
| 并行组 | `runtime/distributed/parallel_state.py`、`group_coordinator.py`、`parallel_groups.py` | `diffusion/distributed/parallel_state.py`、`group_coordinator.py`、`sp_plan.py` | `xfuser/core/distributed/parallel_state.py`、`group_coordinator.py`、`runtime_state.py` | `hooks/context_parallel.py`（实验性 <span class="inline-tip" data-tip="context parallelism，沿序列维切分长序列">CP</span>） |
| Ulysses / Ring | `--ulysses-degree` / `--ring-degree`；`runtime/layers/usp.py`、`runtime/distributed/sp_shard_utils.py` | `--usp` / `--ring`；`distributed/a2a_permute.py`、`sp_sharding.py`、`hooks/sequence_parallel.py` | `--ulysses_degree` / `--ring_degree`；`core/long_ctx_attention/{hybrid,ring}/` | `ContextParallelConfig(ulysses_degree, ring_degree)`；`hooks/context_parallel.py` |
| CFG 并行 | `--enable-cfg-parallel`；`distributed/cfg_parallel_utils.py`、`cfg_policy.py` | `--cfg-parallel-size`；`distributed/cfg_parallel.py` | `--use_cfg_parallel` | — |
| PipeFusion | — | `distributed/pipeline_parallel.py`（普通层间 PP：整块 latent 逐 stage 传，无 patch 流水、无 stale K / V） | `--pipefusion_parallel_degree --num_pipeline_patch`；`model_executor/pipelines/base_pipeline.py` | — |
| TP | `--tp-size`；custom all-reduce | `--tensor-parallel-size` | `--tensor_parallel_degree`（只覆盖少数模型，如 FLUX 的 FeedForward、StepVideo） | `hooks/tensor_parallel.py` |
| FSDP / HSDP | `--use-fsdp-inference`；`runtime/loader/fsdp_load.py` | `--use-hsdp`；`distributed/hsdp.py` | `--shard_dit`；`core/distributed/sharding.py`（`shard_dit`，PyTorch FSDP） | — |
| Parallel VAE | parallel decode（`--vae-config.use-parallel-decode`） | `--vae-patch-parallel-size`；`distributed/vae_patch_parallel.py`、`distributed/autoencoders/` | `--use_parallel_vae`（DistVAE） | — |
| 文本编码器并行 | `--encoder-parallel fold`（编码器权重按 TP 切到副本各卡） | `--text-encoder-tp-size` | `--text_encoder_tp_degree`；`--shard_t5_encoder`（FSDP 切 T5） | — |
| 进程模型 | scheduler + GPU worker 进程组 | `executor/multiproc_executor.py` | `torchrun` SPMD | — |

Table: 多卡并行机制在四个引擎里的实现对照

三个引擎的 `parallel_state` / `GroupCoordinator` 写法几乎相同——都从 vLLM / Megatron 演化来，[《三个引擎的对照》](/diffusion-engines-compared-sglang-diffusion-vllm-omni-xdit.html)对照。

### 2. 实践建议

2 / 4 / 8 张卡（NVLink 优先）、xDiT 或 SGLang Diffusion、FLUX.1-dev 与一个 CFG 模型（SD3-medium 或 Qwen-Image）：扫 Ulysses / Ring / USP / CFG 并行的全部合法组合，每种记录每步时间、`torch.profiler` 里 NCCL kernel 的时间占比、每卡峰值显存，与本文的通信量公式对账。该看的：Ulysses 在 NVLink 上最快、Ring 的 NCCL 时间与 attention 重叠；4 卡 60–70% 效率、compile 后更高；CFG 模型上 CFG 2 × USP 2 与 USP 4 谁赢；SP 度不整除 $$N$$ 时的 padding。有 PCIe 机器的话再试 PipeFusion，看它在弱互联上反超。

## 十、本文小结

| 项 | 规则 | 数字 |
|---|---|---|
| 目的 | 扩散多卡为延迟（切一个请求），吞吐永远是 DP 最优 | 4 卡切一个请求 2.63× vs 4 个请求 4× 吞吐 |
| TP | 每层 2 次 all-reduce $$[N, d]$$，通信 $$4\frac{p-1}{p} N d$$；切权重是唯一优势 | FLUX $$p$$=4：3.2 GB / 步（单流块每层 1 次） |
| Ulysses | all-to-all 换 head<br/>通信 TP 的 $$1/p$$<br/>$$p$$ 整除 head 数<br/>对拓扑敏感 | 1.2 GB / 步；4×H100 1.63 s（2.63×） |
| Ring | P2P 传 K / V<br/>可重叠<br/>跨节点友好<br/>块变小效率降 | 2.4 GB / 步；Ring-4 1.98 s |
| USP | 节点内 Ulysses × 跨节点 Ring | 解除整除限制 |
| CFG 并行 | 两分支两组卡，每步交换一次预测 | 0.5 MB / 步，恒为 2 |
| PipeFusion | 层切 stage、latent 切 patch、stale K/V 让流水线不等；通信与层数无关 | 28 MB / 步；以太网 16×L40 再快 1.16× |
| DistriFusion | patch 并行 + 异步 all-gather stale K/V | 每卡存全部层的 K/V：视频不可行 |
| Parallel VAE | latent 切条带 + halo | 峰值 $$1/p$$ |
| FSDP 推理 | 权重分片 + 每层 all-gather；显存策略 | FLUX 每步 gather 22 GB ≈ 50 ms |
| 选型 | NVLink：USP（+ CFG）<br/>PCIe / 以太网：+ PipeFusion<br/>装不下：TP / FSDP | 乘积 = 卡数 |
| 视频 | SP 必需：激活 14–32 GiB、单卡分钟级 | 8 卡 Wan 一步 29 → 4 s |

Table: 多卡扩散并行的规则与数字小结

前五篇都在 28 步、50 步的前提下做交换。《少步与自回归》改这个前提：步数蒸馏把 28 步变成 4 步、guidance 蒸馏去掉 CFG、自回归视频把"一次生成整段"变成"一段一段流式生成"——前面讲扩散的五篇的哪些结论失效（跨步缓存、PipeFusion、CFG 并行）、哪些回归（KV cache 出现了）、服务的形态怎样从批任务变成会话。

## 十一、自测

1. FLUX 1024² 在 4 卡上：TP 4 与 Ulysses 4 每步每卡的通信量各多少？用 NVLink 有效带宽 300 GB/s 估时间，与每卡约 40 ms 的计算比。

   <details markdown="1">
   <summary>答案</summary>
   $$[N, d]$$ 张量 $$4608 \times 3072 \times 2 = 28$$ MB。TP：每次 all-reduce 每卡 $$2 \times \frac{3}{4} \times 28 = 42$$ MB；19 个双流块各 2 次、38 个单流块各 1 次，共 76 次 → 3.2 GB → 11 ms（近 30% 的计算时间，且在关键路径）。Ulysses：Q、K、V、O 各一份 all-to-all（SGLang 把 Q、K、V 打包成一次发），每份每卡 $$\frac{3}{4} \times 28 / 4 = 5.3$$ MB → 21 MB / 层 → 1.2 GB → 4 ms（10%）。详见[第三章](#三张量并行)、[第四章](#四序列并行)。
   </details>

2. 两台 8×L40 用 25 Gbps 以太网（约 3 GB/s）互联，要用 16 卡生成一张 FLUX 1024²。跨节点用 Ring 与用 PipeFusion，每步跨节点的通信时间各约多少？

   <details markdown="1">
   <summary>答案</summary>
   跨节点度 2。Ring-2 跨节点：每层传对方一半的 K / V，$$2 \times \frac{1}{2} \times 28 = 28$$ MB / 层 × 57 = 1.6 GB → 0.5 s / 步，远超每步计算（约几十 ms）。PipeFusion-2：每步每 stage 传 $$N d$$ = 28 MB → 10 ms。所以跨以太网只有 PipeFusion 可行；xDiT 的 16×L40 配置正是 Ulysses 4（节点内）× PipeFusion 4。详见[第六章](#六pipefusion-与-distrifusion)、[第八章](#八混合并行与选型)。
   </details>

3. CFG 并行为什么几乎零通信？它对 FLUX.1-dev 与 HunyuanVideo 为什么用不上？

   <details markdown="1">
   <summary>答案</summary>
   条件与无条件分支的网络前向完全独立，只在步末合成 $$\hat\epsilon$$ 时需要对方的预测 $$[N_\text{img}, c p^2]$$（FLUX 形状 0.5 MB），每步一次。FLUX.1-dev 与 HunyuanVideo 是 guidance 蒸馏模型，每步只有一次前向（$$g = 1$$），没有第二个分支可切。详见[第五章](#五cfg-并行与-data-parallel)。
   </details>

4. PipeFusion 与 DistriFusion 都用到上一步的 K / V（stale；PipeFusion 只对还没算到的 patch 用）。为什么在 FLUX.1-schnell（4 步）上不能用？两者在显存上的差别是什么？

   <details markdown="1">
   <summary>答案</summary>
   stale K / V 的前提是相邻步激活相似（[《跨步冗余》](/timestep-redundancy-caching-and-step-skipping.html)里的时间冗余）；4 步模型相邻步差别大，stale 值误差大且没有足够的步数摊掉首步的全同步。显存：DistriFusion 每卡存全部层、全部 token 的 K / V（$$2 N d L$$，FLUX 3.2 GB、Wan 62 GB）；PipeFusion 每卡只存自己 $$L/p$$ 层的（FLUX 4 stage 0.8 GB），且权重也切 $$1/p$$。详见[第六章](#六pipefusion-与-distrifusion)。
   </details>

5. 一个只关心吞吐（每小时多少张图）、不关心单张延迟的批量出图任务，8 张 H100 该怎么配？为什么？

   <details markdown="1">
   <summary>答案</summary>
   data parallel 8：每卡独立跑一个请求。切一个请求的并行效率不到线性（4 卡 2.63×），DP 是 8×；单请求已 compute-bound、batch 也不提吞吐。只有当单卡放不下（视频激活 + 权重）或延迟 SLO 要求时才切请求。详见[第二章](#二多卡的目的)。
   </details>

6. Ring Attention 里一个 query 先看到本卡 K / V 块的分数 2、1，再收到另一块的分数 3、0（value 依次 10、20、30、40）。按在线 softmax 走完两轮，每卡要保存哪几个量？结果是多少？

   <details markdown="1">
   <summary>答案</summary>
   每个 query 保存当前最大值 $$m$$、分母 $$\ell$$、未归一化输出 $$o$$。第 1 轮 $$m = 2$$、$$\ell = 1 + e^{-1} = 1.368$$、$$o = 10 + 0.368 \times 20 = 17.36$$；第 2 轮最大值变 3，旧量乘 $$e^{-1}$$：$$\ell = 0.503 + 1 + e^{-3} = 1.553$$，$$o = 6.39 + 30 + 2.0 = 38.38$$；输出 $$38.38 / 1.553 = 24.71$$，与一次性 softmax 相同。块用完即可传走，不必凑齐全部 K / V。详见[第四章](#四序列并行)。
   </details>

[^q0]: TP 8 每次 all-reduce $$[4608, 3072]$$ 每卡 $$2 \times \frac{7}{8} \times 28 \text{ MB} = 49$$ MB，双流块 2 次、单流块 1 次，共 76 次、3.8 GB / 步，NVLink 约 13 ms，且在关键路径；Ulysses 8 每层 Q、K、V、O 各一份 all-to-all，每卡 $$4 \times \frac{7}{64} \times 28 = 12$$ MB / 层 → 0.7 GB / 步，约 2–3 ms。xDiT 实测 Ulysses 4 为 1.63 s（4 卡 2.63×），8 卡估计 1.0–1.2 s（效率继续下降：每卡 GEMM 只有 576 行）。FLUX 没有 CFG，用不上 CFG 并行；CFG 模型（如 Qwen-Image）8 卡可以用 CFG 2 × Ulysses 4，组间每步只交换 0.5 MB。详见[第三章](#三张量并行)、[第四章](#四序列并行)、[第五章](#五cfg-并行与-data-parallel)。

[^q1]: 节点内 Ulysses 4（L40 没有 NVLink，走 PCIe，all-to-all 尚可承受），跨节点 PipeFusion 4——xDiT 实测这样 16 卡比 8 卡再快 1.16×（1024²），4096² 上 Ulysses 2 × Ring 2 × PipeFusion 4 快 1.9×。PipeFusion 赢是因为它每步每 stage 只传 $$N d$$ = 28 MB（与层数无关），以太网按 25 Gbps（约 3 GB/s，假设值）算 10 ms；Ring 跨节点每层都要传 K / V，每步 1.6 GB → 0.5 s，超过计算本身。代价是流水线气泡与 stale K / V 的误差，所以 NVLink 上仍用 USP。详见[第六章](#六pipefusion-与-distrifusion)、[第八章](#八混合并行与选型)。

[^q2]: 两个理由都是硬约束：显存——Wan 720p 81 帧激活 14.4 GiB（CFG batch 2）+ 权重 26.6 GiB，129 帧 49 GiB，1080p 激活 32 GiB，80 GB 卡在长视频 / 高分辨率上放不下 VAE 与余量；时间——单卡每步 29 s、50 步 24 分钟。SP 把激活切 $$1/p$$、时间切近 $$1/p$$（视频上每卡 attention 块仍大，效率接近线性），8 卡一步约 4 s。图像模型两者都不成立（激活 270 MiB、单卡 4 s），多卡只是延迟优化的可选项。详见[第八章](#八混合并行与选型)。
