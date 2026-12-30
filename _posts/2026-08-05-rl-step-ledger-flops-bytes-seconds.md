---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（05）：负载画像——FLOP、字节、秒三本账"
subtitle: "Workload Profile of an RL Step: FLOPs, Bytes and Seconds"
tags: [RL, verl, vLLM, GRPO, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-08-05
---

> **更新 @2026-12-30**：训练侧的默认精度、offload 与同步按 verl v0.10.0、vLLM v0.35.0 核对，两者都发布于本文日期之后。

一个 8B 的策略模型做 GRPO：512 个 prompt、每个采 16 条回答、回答平均 8K token，用 64 张 H100。这一步要算 6.8×10¹⁸ FLOP，其中训练占一半，生成只占六分之一。可是按时间，一步 810 秒里生成占了四分之三，整步下来 64 张卡的算力只用到 13%。

本篇就算这几个数怎么来的。后面每个「怎样把一步放到卡上」的决定都要用到它们：

- **系统形态**：生成的 600 秒里训练器在做什么，训练的 135 秒里推理引擎在做什么？
- **显存切换**：同一张卡上，训练状态与 KV cache 怎么轮流占？
- **异步**：600 秒里有 196 秒是在等最长的几条回答，能不能不等？
- **Agent**：rollout 还要等几千个容器跑测试时，这张账再放大多少？

算这些数字不需要 GPU，需要的是一套一致的记账方法。[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)把一步 RL 拆成**三个形态不同的作业加两次同步**：生成是 serving 作业，打分是一次或几次前向（或一个外部服务），训练是常规的分布式训练步；两次同步是样本从推理引擎进训练器、新权重从训练器回推理引擎。每个作业有明确的 FLOP 公式、显存公式与时间模型，把它们与硬件的三个数字（峰值算力、HBM 容量、HBM 带宽）放在一起，就得到每段多少秒、整步的 GPU 利用率是多少。

本篇的核心问题：

> **一个 8B 策略模型，$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$，在 64 张 H100 上做 GRPO。一步生成多少 token、多少 KV、要分几波？[^q0] 三段各要多少 GPU·秒？[^q1] 在一组写明的假设下，GPU 平均利用率的上限是多少？[^q2]**

文中所有硬件峰值都是**标称值**（H100 SXM bf16 dense 989 TFLOPS、HBM3 3.35 TB/s、80 GB），字节数用十进制单位（1 GB = 10⁹ 字节），KV 按惯例用 KiB / GiB 注明；所有时间都是在明确写出的 MFU 或带宽利用率假设下的估算，不是实测；论文数字在首次出现处注明出处。

## 一、总览

本篇先记账，再放大。第二到四章按 FLOP、字节、秒的顺序算 8B 推理场景，后一本账用到前一本的结果；第五章看长思维链、Agent 和 MoE 分别把哪本账放大，公开配方落在哪里；第六章用一个脚本把公式串起来，改一个参数看账怎么变。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：三本账依次算出一步的工作量、显存与墙钟，再看放大器，最后用脚本复算
flowchart TB
    subgraph LEDGER["三本账（第二到四章）"]
        direction TB
        C2["<b>FLOP 账：12N 从哪来（第二章）</b><br/>• 生成 2 + 参考 2 + 旧策略 2 + 训练 6<br/>• 前缀缓存、旧策略要不要重算<br/>• 与 SFT、预训练的量级对比"]
        C3["<b>字节账：四份显存与放不下的 KV（第三章）</b><br/>• 训练状态、参考模型、推理权重、KV<br/>• 一个实例同时装得下 92 条序列<br/>• 共置与分离下的显存"]
        C4["<b>秒的账：为什么生成占四分之三（第四章）</b><br/>• 一个 decode 步：读多少、算多少、几毫秒<br/>• 吞吐段与长尾<br/>• 一步的墙钟、全步 MFU、三个杠杆"]
        C2 -->|"算多少有了，放不放得下"| C3
        C3 -->|"并发定了每步读多少"| C4
    end
    C5["<b>放大器（第五章）</b><br/>• 长思维链、Agent 环境、MoE<br/>• 公开配方落在哪里"]
    C6["<b>动手：rl_ledger.py（第六章）</b><br/>• decode 时间与长尾的代码<br/>• 改一个参数，看账怎么变"]
    C4 -->|"换模型、换任务，哪项先涨"| C5
    C5 -->|"公式合起来，自己算"| C6
    classDef ledger fill:#e3f2fd,stroke:#1565c0;
    classDef ext fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4 ledger;
    class C5,C6 ext;
```

**说明**：

- **FLOP 账**：生成、参考前向、旧策略前向各 $$2N$$/token，训练 $$6N$$/token，GRPO 合计约 $$12N$$ 乘一步的 token 数；训练占一半，生成只占六分之一（[第二章](#二flop-账12n-从哪来)）。
- **字节账**：训练状态、参考模型、推理权重副本和 KV 四份显存，KV 远超集群显存，所以 rollout 要分波、共置要切换（[第三章](#三字节账四份显存与放不下的-kv)）。
- **秒的账**：decode 受带宽限制，加上长尾，生成按时间占四分之三，全步 MFU 只有 13%（[第四章](#四秒的账为什么生成占四分之三)）。
- **放大器**：长思维链、Agent 环境、MoE 各自把哪本账放大多少，DeepSeekMath、R1 落在哪里（[第五章](#五放大器长思维链agent-与-moe)）。
- **动手**：`rl_ledger.py` 把前面的公式串起来，改一个参数就重算一遍（[第六章](#六动手rl_ledgerpy)）。

### 1. 三本账：FLOP、字节、秒

三个作业各有一本 FLOP 账和一本字节账，加起来再算一本时间账。MFU（Model FLOPs Utilization，模型算力利用率）是实际用到的 FLOP 占峰值的比例：

| 账 | 怎么算 | 它决定什么 |
|---|---|---|
| FLOP 的账 | 生成 $$2N$$/token<br/>参考与旧策略两个前向各 $$2N$$/token<br/>训练 $$6N$$/token（PPO 的价值模型再加 $$8N$$）<br/>GRPO 合计 ≈ $$12N \times$$ 一步的 token 数 | 算力这一侧的下界，也是全步 MFU 的分子 |
| 字节的账 | 训练状态 $$16N$$<br/>参考模型 $$4N$$（fp32）<br/>推理引擎的权重副本 $$2N$$<br/>KV cache = token 数 × 每 token KV<br/>再加激活 | 什么放得下、什么必须让路：加起来远超集群显存，所以 rollout 要分波、共置要切换 |
| 秒的账 | 生成 = decode 步数 × 每步读的字节 ÷ 带宽 + 长尾<br/>前向与训练 = FLOP ÷（卡数 × 峰值 × MFU）<br/>同步 = 字节 ÷ 链路带宽<br/>全步 MFU = 总 FLOP ÷（卡数 × 峰值 × 一步墙钟） | 三段的时间比例，也就是选形态与定配比的依据 |

Table: 三本账：FLOP、字节、秒各怎么算、各决定什么

FLOP 账在算法侧已经算过（[《后训练》的《在线 RL：PPO、GRPO 与 RLHF 三件套》](/online-rl-ppo-grpo-and-the-rlhf-trio.html)第六章），本篇复述并补上 prompt、前缀缓存与"旧策略要不要重算"三个细节。字节账与秒的账是本篇的主体；三段的时间比例，就是[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)选形态、定 GPU 配比的依据。

> [!NOTE] Java 经验参照：工作量和墙钟不成比例
>
> 「按 FLOPs 训练占一半、按时间生成占四分之三」这个反差，在 Java 里有对应的经验：一段代码的指令数和它的墙钟不成比例，因为一部分时间在等 I/O，用 CPU 采样的 profiler 会把它完全漏掉。差别在于浪费是不是真的浪费：JVM 里等 I/O 的线程会让出 CPU，别的请求照样跑，总吞吐几乎不受影响；这里生成期间那张卡的算力闲着，而且**没有第二个任务可以用它**——除非显式地把训练也放上来（共置）或把它交给另一批卡（分离）。后面几篇做的事，就是给这段闲着的算力找活干。

### 2. 记账符号

全系列使用同一套符号。$$N$$、$$B$$、$$G$$、$$P$$、$$\bar L$$、$$L_{max}$$ 在[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html#1-从一道题放大到一步)里已经给出，其余是本篇新增的：

| 符号 | 含义 |
|---|---|
| $$N$$、$$N_a$$ | 总参数量、每 token 激活参数量（dense 模型两者相等；MoE 只有 $$N_a$$ 进 FLOP 账） |
| $$B$$、$$G$$ | 一步的 prompt 数、每个 prompt 的回答数；序列数 $$S = B \cdot G$$ |
| $$P$$、$$\bar L$$、$$L_{max}$$ | prompt 平均长度、回答平均长度、回答最大长度（token） |
| $$T_{resp}$$、$$T_{all}$$ | 一步的回答 token 数 $$S \cdot \bar L$$、前向要过的全部 token 数 $$S \cdot (P + \bar L)$$ |
| $$k_{kv}$$ | 每 token 的 KV 字节数（Llama-3-8B：128 KiB；MLA：≈ 70 KB） |
| $$n$$、$$t$$ | GPU 总数、推理引擎一个实例占的卡数（TP 度） |
| $$c$$ | 一个推理实例同时在飞的序列数（并发） |
| $$F_{peak}$$、$$BW$$、$$M$$ | 单卡峰值 FLOPS、HBM 带宽、HBM 容量 |
| $$\eta_{train}$$、$$\eta_{pre}$$ | 训练与 prefill 形态前向的 MFU 假设（本篇 0.40、0.50） |
| $$\eta_{bw}$$ | decode 时 HBM 带宽的有效利用率假设（本篇 0.60） |

Table: 全系列的记账符号

四个场景的模型（KV 字节数按 bf16、$$2 \times$$ 层数 $$\times$$ KV 头数 $$\times$$ 头维 $$\times$$ 2 字节算；DeepSeek-V3 的 MLA 每层只缓存 $$d_c = 512$$ 加 $$d_h^R = 64$$，见[《现代 LLM 结构》的《Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html)）：

| 模型 | N | N_a | 层 | KV 头 × 头维 | k_kv | 推理侧权重 |
|---|---|---|---|---|---|---|
| Llama-3-8B | 8.0 B | 8.0 B | 32 | 8 × 128 | 128 KiB | bf16 |
| Qwen3-32B | 32.8 B | 32.8 B | 64 | 8 × 128 | 256 KiB | bf16 |
| DeepSeek-V3 | 671 B | 37 B | 61 | MLA 512 + 64 | ≈ 70 KB | FP8（官方部署格式） |

Table: 四个场景的模型：参数量、层数、KV 与推理侧权重格式

### 3. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | FLOP 账 | 12N 怎么来的，prompt、前缀缓存、旧策略重算各占多少 |
| 三 | 字节账 | 四份显存各多大，KV 为什么放不下，分几波 |
| 四 | 秒的账 | decode 的带宽模型、长尾、三段时间比例、全步 MFU |
| 五 | 放大器 | 长思维链、Agent 环境、MoE 各把哪本账放大；公开配方落在哪里 |
| 六 | 动手 | `rl_ledger.py`：公式怎样变成代码，改一个参数看账怎么变 |
| 七 | 小结 | 要点、公式速查 |
| 八 | 自测 | — |

Table: 本文的章节安排

## 二、FLOP 账：12N 从哪来

### 1. 每 token 的系数

一个参数量为 $$N_a$$（激活参数）的 Transformer，每个 token 的前向约 $$2N_a$$ FLOP：每个参数做一次乘法、一次加法。反向约 $$4N_a$$：每一层要算两次同样大小的矩阵乘，一次求对输入的梯度，一次求对权重的梯度。前向加反向是 $$6N_a$$（[《现代 LLM 结构》的《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)；注意力的 $$s^2$$ 项在这里忽略，8K 序列上它约占 5–10%）。生成一个 token 是一次前向，也是 $$2N_a$$。于是 GRPO 一步：

| 部分 | FLOP / token | 过多少 token | 说明 |
|---|---|---|---|
| 生成（decode） | $$2N_a$$ | $$T_{resp} = S \cdot \bar L$$ | 只有回答 token 是生成的 |
| prompt prefill | $$2N_a$$ | $$B \cdot P$$ | 前缀缓存下每个 prompt 只 prefill 一次；没有前缀缓存是 $$S \cdot P$$ |
| 参考前向 | $$2N_a$$ | $$T_{all} = S(P + \bar L)$$ | prompt 也要过前向（它是上下文），只是不进 loss |
| 旧策略前向 | $$2N_a$$ 或 0 | $$T_{all}$$ | 见第 4 节 |
| 奖励模型 | $$2N_{RM}$$ 或 0 | $$T_{all}$$ | 规则 / 验证器奖励为 0 |
| 策略训练 | $$6N_a$$ | $$T_{all}$$ | 反向要过全部位置的激活，prompt 位置的梯度为零但算力照付 |

Table: RL 一步每 token 的 FLOP 系数

把一条序列在这一步里被算的四次画在一起：

![一条序列在一步里的四次计算](/img/in-post/rl-step-ledger-flops-bytes-seconds-twelve-n.svg)

**说明**：

- 生成只有回答那一段：prompt 的 prefill 由同一题的 16 条回答共用一次，摊下来不到 0.1%。
- 两个前向和训练都要过 prompt：它是上下文，没有它算不出回答位置的概率。
- 三个蓝绿色的条加起来和橙色那一条差不多大，所以训练占一半。

合计（重算旧策略、规则奖励）：$$2N_a T_{resp} + 2N_a BP + (2 + 2 + 6) N_a T_{all} \approx 12 N_a T_{all}$$——当 $$\bar L \gg P$$ 时 $$T_{resp} \approx T_{all}$$。**训练占一半，参考与旧策略两个前向各六分之一，生成占六分之一。**用奖励模型打分时再加 $$2N_a$$，PPO 的价值模型再加 $$8N_a$$（前向 2、训练 6）。

### 2. 8B 推理场景的数字

$$B = 512$$、$$G = 16$$、$$P = 500$$、$$\bar L = 8192$$：$$S = 8192$$ 条序列，$$T_{resp} = 6.71 \times 10^7$$，$$T_{all} = 7.12 \times 10^7$$。

| 分项 | 算式 | FLOP | 占比 |
|---|---|---:|---:|
| 生成 | $$2 \times 8.03 \times 10^9 \times 6.71 \times 10^7$$ | 1.08 EFLOP | 15.9% |
| prompt prefill | $$2 \times 8.03 \times 10^9 \times 2.56 \times 10^5$$ | 4.1 PFLOP | 0.1% |
| 参考前向 | $$2 \times 8.03 \times 10^9 \times 7.12 \times 10^7$$ | 1.14 EFLOP | 16.8% |
| 旧策略前向 | 同上 | 1.14 EFLOP | 16.8% |
| 策略训练 | $$6 \times 8.03 \times 10^9 \times 7.12 \times 10^7$$ | 3.43 EFLOP | 50.5% |
| 合计 | 每 token $$11.9 N_a$$ | 6.80 EFLOP | 100% |

Table: 8B 推理场景的 FLOP 分项

64 张 H100 的峰值是 $$64 \times 989 \times 10^{12} = 6.33 \times 10^{16}$$ FLOP/s，这 6.8 EFLOP 全部按峰值算要 107 秒。第四章会算出实际的墙钟是它的 7 到 8 倍，差距主要来自生成。

### 3. 前缀缓存的账

没有前缀缓存时 $$G$$ 条回答各 prefill 一次 prompt，FLOP 是 $$2N_a SP$$；有前缀缓存只 prefill $$B$$ 次。$$G = 16$$、$$P = 500$$、$$\bar L = 8192$$ 时两者差 $$15 \times 2N_a BP \approx 6 \times 10^{16}$$，不到总量的 1%——**对单轮 RL 前缀缓存省的是 KV 显存，不是 FLOP**：同一 prompt 的 $$G$$ 条序列共享 prompt 部分的 KV（$$P \cdot k_{kv}$$ 每条），推理引擎的 prefix caching 让它自动发生。到 Agent 训练（几十轮、每轮追加）它才成为 FLOP 上的决定因素（第五章）。

### 4. 旧策略要不要重算

PPO 的重要性比需要 $$\log \pi_{old}$$——采样时策略的对数概率。推理引擎在生成时顺手就能算出它（采样本来就要算 logits），原则上不必再过一遍前向。但多数框架默认在训练器上**重算**（verl 里是 `rollout_correction.bypass_mode = false`，默认值），原因是**训推不一致**：两边的精度、attention kernel、求和顺序不同，同一个 token 算出的概率不完全相同，直接混用会让重要性比有系统偏差。重算的代价是 $$2N_a T_{all}$$——一步 FLOP 的六分之一，时间上约 4.5%（第四章：36 秒 / 810 秒）。[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)会讨论这个偏差有多大，以及用推理引擎的 $$\log \pi$$ 做修正而不重算的做法（TIS 一类）。

### 5. 与 SFT、预训练的量级对比

一步 6.8 EFLOP、几百到一千步，一次推理模型的 RL 训练约 $$10^{21}$$–$$10^{22}$$；DeepSeek-R1 级别（更大的模型、更长的回答、几千步）到 $$10^{22}$$–$$10^{23}$$。8B 模型在 15T token 上的预训练是 $$6 \times 8 \times 10^9 \times 1.5 \times 10^{13} = 7 \times 10^{23}$$。**RL 后训练的 FLOP 比预训练低约两个数量级、比 SFT 高一个数量级**，它贵在别处：需要一个推理引擎、几个模型同时在显存、每步之间有两道墙。

## 三、字节账：四份显存与放不下的 KV

### 1. 四份显存

| 项 | 字节 | 8B 推理场景（64 卡） | 每卡（均分） |
|---|---|---:|---:|
| ① 训练状态（fp32 参数 + fp32 梯度 + Adam 两个矩） | $$16N$$ | 128.5 GB | 2.0 GB |
| ② 参考模型（fp32，只前向） | $$4N$$ | 32.1 GB | 0.50 GB |
| ③ 推理引擎的权重副本 | $$2N$$（FP8 则 $$N$$） | 16.1 GB / 实例 | 16.1 GB（TP = 1） |
| ④ KV cache | $$T_{all} \times k_{kv}$$ | $$7.12 \times 10^7 \times 128$$ KiB = 9.33 TB | 146 GB——放不下 |
| 激活（训练时） | 按 micro-batch 的 token 数，可重计算；与预训练同一公式 | | |

Table: 一步里的四份显存

①的 16 字节来自[《大规模训练工程》的《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)。verl v0.10.0 的 FSDP 引擎默认 `model_dtype: fp32`，参数本身就是 fp32、没有另一份主参数，16 字节拆成参数 4 + 梯度 4 + Adam 两个矩 8；参考模型同样按 fp32 加载，所以是 $$4N$$。bf16 只用在 all-gather 之后的计算上。FSDP / ZeRO-3 把它均分到全部训练卡上，64 卡时每卡只有 2 GB。**训练状态在这个规模下不是问题**，问题是 ③ 和 ④。

③ 是推理引擎自己持有的一份权重，与训练器的分片是两份独立的拷贝（布局不同、可能精度不同），同步 ② 就是刷新它。TP = 1 时每张卡上完整一份 16 GB；32B 模型 TP = 2 每卡 33 GB；DeepSeek-V3 FP8 671 GB 分到 32 张卡每卡 21 GB。

④ 是大头。每 token 128 KiB 是 Llama-3-8B 的 GQA 配置（32 层 × 8 个 KV 头 × 128 维 × K 和 V × 2 字节 = 131072 字节）；一条 $$P + \bar L = 8.7\text{K}$$ 的序列 1.1 GiB；8192 条序列 9.3 TB——**是 64 张卡全部显存（5.1 TB）的近两倍**，还没算权重。任何形态下 rollout 都不可能一次装下全部序列。

### 2. 分波：一个实例装得下多少序列

连续批处理下，一条序列写完就立刻补进一条新的。所以任一时刻，在飞的序列有的刚开始、有的快写完，已生成的长度大致均匀地落在 0 到 $$\bar L$$ 之间，平均是 $$\bar L / 2$$，再加上 prompt，每条平均占 $$P + \bar L / 2$$ 个 token 的 KV。8B 推理场景分三步算：

1. **KV 能用多少显存**：80 GB 留 10% 给 CUDA context、NCCL 和碎片，剩 72 GB；减去权重副本 16.1 GB，是 55.9 GB。
2. **一条平均占多少**：$$(500 + 8192 / 2) \times 128 \text{ KiB} = 4596 \times 131072 = 0.602$$ GB。
3. **能装几条**：$$55.9 / 0.602 = 92.8$$，向下取整 92 条。

![一个实例的 KV 池里同时在飞的 92 条序列](/img/in-post/rl-step-ledger-flops-bytes-seconds-kv-pool-92.svg)

写成公式（$$t$$ 是一个实例占的卡数）：

$$c = \left\lfloor \frac{t \cdot M (1 - 10\%) - \text{权重副本}}{(P + \bar L/2) \cdot k_{kv}} \right\rfloor$$

64 个实例共 5888 条并发，8192 条序列分 **1.4 波**。32B（TP = 2）每实例 65 条、32 个实例，分 3.9 波；对话场景（$$\bar L = 1\text{K}$$）4096 条序列 16 卡一波装完。

「长度均匀分布」是简化：长回答占着槽位的时间更久，实际在飞序列的平均长度比 $$P + \bar L / 2$$ 大，并发比 92 少一些。

「波」不是字面上的批：连续批处理让它是流水的，但**总 decode 步数由 $$T_{resp} / (\text{实例数} \times c)$$ 决定**，这是第四章时间模型的输入。并发 $$c$$ 越大，每个 decode 步摊到每个 token 的权重读取越少；但 KV 读取按并发线性增长，KV 填满显存时两者之和是个常数（下一章）。

### 3. 共置形态下的显存冲突

把 ① ② ③ ④ 放在同一组卡上：训练时需要 ① + ② + 激活，生成时需要 ③ + ④。8B 场景每卡训练侧只要几 GB 加激活，推理侧要 16 GB 权重加 KV 池。**两者加起来其实放得下**，但 KV 池越大并发越高，所以想把整张卡都给它；32B 以上或 PPO（两套 $$16N$$）就真的放不下。

于是共置形态在每段之间**切换显存归属**：生成前把训练状态搬到主机内存、释放激活、把 KV 池建满；训练前反过来。单程搬的是每卡的 ① + ②：

| 场景 | 每卡 ① + ②（单程） | 出去再回来，按 25 GB/s |
|---|---:|---:|
| 8B，64 卡 | 2.5 GB | 0.2 秒 |
| 32B，64 卡 | 10.3 GB | 0.8 秒 |
| DeepSeek-V3 规格，256 卡（Megatron 训练侧，参考模型 bf16） | 47 GB | 3.8 秒 |

Table: 三种规模下一步的显存切换

与步时间相比都小。切换另有几项不在秒数里的代价（KV 池变小、prefix cache 失效等），[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)专门讨论。

> [!NOTE] 训练的激活要多少
>
> 一个 8K 序列的 micro-batch，FlashAttention 下每层约 $$34 \cdot s \cdot h$$ 字节（$$s$$ 是序列长度，$$h$$ 是隐层宽度），8B 的 32 层共 36 GB；开重计算后只留每层的输入，降到几 GB。

![8B、64 卡共置：同一张 H100 在生成段与训练段的显存](/img/in-post/rl-step-ledger-flops-bytes-seconds-gpu-memory-two-phases.svg)

**说明**：

1. 生成段整张卡是满的：保留 8 GB、推理权重 16.1 GB，剩下 55.9 GB 全部给 KV 池，一个实例并发约 92 条。
2. 训练段先丢掉推理权重和 KV 池，再放上 ① 2.0 GB、② 0.5 GB 和几 GB 激活，大半张卡空着。8B 场景要切换，是因为 KV 池要尽量大，训练状态本身并不大。
3. 切换时搬的只有 ① + ②，每卡 2.5 GB：生成前搬到主机内存，训练前搬回，PCIe 往返不到 1 秒。③、KV 池和激活不搬，只释放和重建：推理权重每步都要换新的，等同步 ② 重新写进来。
4. KV 池建满也只装得下 92 条：64 张卡共 5900 条并发，8192 条序列要分 1.4 波。

### 4. 分离形态下的显存

rollout 与训练在不同的卡上，各自的显存只放自己的东西：推理池全部给 ③ + ④，训练池全部给 ① + ② + 激活。代价有两项：两个池的大小要事先定（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）；同步 ② 要跨机器搬 $$4N$$ 字节（verl 的 FSDP 训练侧默认按 fp32 发，[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）。

## 四、秒的账：为什么生成占四分之三

### 1. 一个 decode 步要多久

decode 每一步给每条在飞的序列生成一个 token。它慢不慢，要看这一步读多少、算多少。

#### 1.1 读多少、算多少

仍用 8B、并发 92 条：

1. **读权重**：全部权重过一遍，16.1 GB。MoE 是被路由到的专家。
2. **读 KV**：每条序列的历史 KV 都要参与注意力，$$92 \times 0.602 = 55.4$$ GB。
3. **计算**：92 个 token，每个 $$2N_a$$，$$92 \times 2 \times 8.03 \times 10^9 = 1.5 \times 10^{12}$$ FLOP。

H100 的 HBM 带宽是 3.35 TB/s，实际能用到的按六成算（$$\eta_{bw} = 0.6$$），即 2.01 TB/s；峰值算力 989 TFLOPS：

![8B、并发 92 时的一个 decode 步](/img/in-post/rl-step-ledger-flops-bytes-seconds-one-decode-step.svg)

读要 35.6 毫秒，算只要 1.5 毫秒，差 24 倍。就算带宽用满，读也要 21 毫秒，仍差 14 倍。所以 decode 是纯 memory-bound 的：算力绝大部分时间在等数据，与推理服务里的结论相同（[《大模型推理系统揭秘》的《为什么 LLM Serving 比传统 DL 推理难？》](/why-llm-serving-is-hard.html)）。

#### 1.2 KV 池填满时，一步约 36 毫秒

一个 decode 步的时间只由读决定：

$$t_{step} = \frac{\text{权重副本} + c \cdot (P + \bar L/2) \cdot k_{kv}}{t \cdot BW \cdot \eta_{bw}}$$

第三章按「填满显存」定下并发 $$c$$，所以分子约等于全部可用显存 $$0.9 M$$。**一个 decode 步就是把整块 HBM 读一遍**：

$$t_{step} \approx \frac{0.9 \times 80 \text{ GB}}{3.35 \text{ TB/s} \times 0.6} \approx 36 \text{ 毫秒}$$

模型大小和序列长度都不在这个式子里。它们只影响这 36 毫秒里有多少条序列，也就是每卡每秒出多少 token。

#### 1.3 每卡吞吐与生成段的 MFU

每一步出 $$c$$ 个 token，每卡吞吐是 $$c / (t \cdot t_{step})$$：

| 场景 | 每实例并发 | 一步 | 每卡吞吐 | 吞吐段 MFU | 含长尾 |
|---|---:|---:|---:|---:|---:|
| 8B 对话（$$\bar L = 1\text{K}$$） | 256 | 21.5 ms | 11900 token/s | 19% | 9% |
| 8B 推理（$$\bar L = 8\text{K}$$） | 92 | 35.6 ms | 2600 token/s | 4% | 2.8% |
| 32B 推理（TP = 2） | 65 | 35.8 ms | 900 token/s | 6% | 4.5% |

Table: 三个场景下 decode 的每卡吞吐与 MFU

**说明**：

- 吞吐段 MFU = 每卡吞吐 × $$2N_a$$ ÷ 峰值。8B 推理是 $$2587 \times 1.606 \times 10^{10} / 989 \times 10^{12} = 4.2\%$$；最后一列把下一节的长尾也算进时间。
- 对话场景并发只有 256，是因为每个实例只分到 256 条序列，HBM 没有填满，一步也就只要 21.5 毫秒。
- [《后训练》的《在线 RL：PPO、GRPO 与 RLHF 三件套》](/online-rl-ppo-grpo-and-the-rlhf-trio.html)给的 10–25% 对应短回答、大并发的对话场景。长思维链下读 KV 占了带宽的大半，MFU 只有它的一半到四分之一。

### 2. 吞吐时间与长尾

生成的总时间由两部分组成：

1. **吞吐部分**：所有槽位都占满，一共要走 $$T_{resp} / (\text{实例数} \times c) = 6.71 \times 10^7 / (64 \times 92) = 11398$$ 步，每步 35.56 毫秒，合计 405.3 秒。
2. **长尾部分**：最长的那条回答要写到 $$L_{max} = 32768$$。最坏的情况是它最后才被补进来：其他槽位再走约 $$\bar L = 8192$$ 步就陆续写完、没有新回答可补了，它还要独自走 $$L_{max} - \bar L = 24576$$ 步。此时几乎没有 KV 要读，每步只读权重，7.99 毫秒，合计 $$24576 \times 7.99 \text{ ms} = 196.4$$ 秒。

**长尾占了生成时间的三分之一**，而这段时间里 64 张卡只在为几条序列服务。

{% include anim.html name="rl-step-ledger-flops-bytes-seconds-tail-steps" title="连续批处理下吞吐段与长尾段的逐步演示（缩小为 1 个实例、4 个并发槽、10 条回答）" %}

推理任务的回答长度分布极宽，简单题几百 token，难题几万。$$L_{max} / \bar L = 4$$ 是保守假设，实际训练里 $$L_{max}$$ 常设为 32K 而 $$\bar L$$ 只有几 K，比值到 8–10。只要训练必须等全部回答写完，就要付这段长尾；不等的做法见[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)与[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。

### 3. 前向与训练

参考、旧策略两个前向与训练是算力受限的常规负载，时间 = FLOP ÷（卡数 × 峰值 × MFU）。prefill 形态的前向 MFU 取 0.5（整条序列一次算、大 GEMM）；训练取 0.4（[《大规模训练工程》的《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html#六预期-mfu七项各留多少)的水平；RL 的训练 batch 是变长序列打包，MFU 比预训练略低）。8B 推理场景：参考 + 旧策略前向 $$2.28 \text{ EFLOP} / (6.33 \times 10^{16} \times 0.5) = 72$$ 秒；训练 $$3.43 \text{ EFLOP} / (6.33 \times 10^{16} \times 0.4) = 136$$ 秒。

### 4. 两次同步

**显存切换**（共置形态）：每卡的训练状态 + 参考权重经 PCIe（25 GB/s）出去再回来，8B 场景 $$2 \times 2.5 \text{ GB} / 25 \text{ GB/s} = 0.2$$ 秒。

**权重同步**：新权重广播到全部推理实例。verl 的 FSDP 训练侧按 fp32 原样发送，是 $$4N$$ 字节；DeepSeek-V3 规格走 Megatron，按 bf16 发 $$2N$$ 字节。一条 400 Gb/s 网卡的标称带宽是 50 GB/s，跨机广播实测的有效带宽只有 8.5 GB/s 左右：

| 场景 | 字节 | 按标称 50 GB/s | 按实测 8.5 GB/s |
|---|---:|---:|---:|
| 8B（fp32） | 32 GB | 0.6 秒 | 3.8 秒 |
| 32B（fp32） | 131 GB | 2.6 秒 | 15 秒 |
| DeepSeek-V3（bf16） | 1.34 TB | 27 秒 | 158 秒 |

Table: 一次跨机权重同步：标称带宽与实测有效带宽

下面的墙钟按标称带宽算，8B 换成 3.8 秒，810 秒的结论不变。DeepSeek-V3 就不能忽略了，怎样把它降到十秒以内见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。

### 5. 一步的墙钟与全步 MFU

把各段加起来（8B 推理场景，64 张 H100）：

| 阶段 | 时间 | 占比 |
|---|---|---|
| 生成（吞吐 405.3 s + 长尾 196.4 s） | 602 s | 74% |
| prompt prefill | 0.1 s | 0% |
| 参考 + 旧策略前向 | 72 s | 9% |
| 训练 | 136 s | 17% |
| 显存切换 | 0.2 s | 0% |
| 权重同步 | 0.6 s | 0% |
| 一步墙钟 | 810 s |  |

Table: 8B 推理场景（64 张 H100）一步的各段时间与占比

同一步画在时间轴上，上面一行是 64 张卡在做什么，下面一行是每张卡的显存里放着什么：

![共置同步的一步时间线（64 卡）](/img/in-post/rl-system-topologies-colocate-timeline.svg)

全步 MFU $$= 6.80 \times 10^{18} / (64 \times 989 \times 10^{12} \times 810) = 13\%$$。按时间加权也得到同一个数：生成段（含长尾）2.8%、两个前向 50%、训练 40%。

**在这组假设下，GPU 平均利用率的上限是 13%。**说它是上限，是因为没有算任何等待、数据搬运和 Python 开销；说「在这组假设下」，是因为它依赖三个取值：训练 MFU 0.4、前向 MFU 0.5、带宽利用率 $$\eta_{bw} = 0.6$$。影响最大的是最后一个：

| $$\eta_{bw}$$ | 生成 | 一步墙钟 | 生成占比 | 全步 MFU |
|---:|---:|---:|---:|---:|
| 0.5 | 722 s | 931 s | 78% | 11.5% |
| 0.6（本篇） | 602 s | 810 s | 74% | 13.3% |
| 0.7 | 516 s | 724 s | 71% | 14.8% |
| 0.8 | 451 s | 660 s | 68% | 16.3% |

Table: 带宽利用率取不同值时 8B 推理场景的一步

推理引擎做得更好时能到 0.7–0.8，MFU 会高几个点；「生成占大半、全步 MFU 十几个点」不变。

四个场景放在一起：

| 场景 | 卡数 | $$P$$ | $$\bar L$$ | $$L_{max}$$ | 每实例并发 | 一步墙钟 | 生成占比 | 全步 MFU | 每卡 token/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B 对话（$$G = 8$$） | 16 | 300 | 1024 | 4096 | 256 | 112 s | 42% | 29% | 11900 |
| 8B 推理（$$G = 16$$） | 64 | 500 | 8192 | 32768 | 92 | 810 s | 74% | 13% | 2600 |
| 32B 推理（$$G = 16$$，TP = 2） | 64 | 500 | 8192 | 32768 | 65 | 2409 s | 65% | 18% | 900 |
| DeepSeek-V3 推理（$$G = 16$$，32 卡一个实例） | 256 | 500 | 8192 | 32768 | 632 | 1002 s | 73% | 12% | 550 |

Table: 四个场景的墙钟与全步 MFU（$$B$$ 都是 512）

**说明**：

- **回答越长，生成占比越高，全步 MFU 越低。**HybridFlow（verl）与 OpenRLHF 的论文报告 rollout 占 60–80% 的墙钟，与这张账一致；它们的系统优化几乎全部落在生成一侧，也是这个原因。
- 32B 的占比比 8B 低：一张卡上的权重是 8B 的 2 倍，长尾也就是 2 倍（401 秒）；而前向与训练是 4 倍。
- DeepSeek-V3 一行的并发怎么来的，见[第五章第 3 节](#3-moe)。

### 6. 三个杠杆

从时间模型能直接读出三个能压缩生成时间的杠杆：

- **让训练器在生成时不闲着**：生成的 602 秒里训练器没有工作，见[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)；
- **砍掉长尾**：196 秒在等几条序列，见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)；
- **提高 decode 的带宽效率**：更大的并发（更多显存给 KV：FP8 权重、MLA、KV 量化）、更高的 $$\eta_{bw}$$（更好的 kernel）；这是推理引擎自己的事（[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)），本系列只用它的结果。

FLOP 一侧几乎没有杠杆：12N 里能省的只有旧策略重算的 2N。

## 五、放大器：长思维链、Agent 与 MoE

### 1. 长思维链

对照四个场景表的前两行：8B 对话（16 卡、$$\bar L = 1\text{K}$$）换成 8B 推理（64 卡、$$\bar L = 8\text{K}$$），回答长 8 倍、每题多采一倍、卡数多 4 倍：

| 量 | 8B 对话 | 8B 推理 | 变化 |
|---|---:|---:|---|
| 回答 token 数 | 4.19 M | 67.1 M | 16 倍：长度 8 倍 × 条数 2 倍 |
| 每实例并发 | 256 | 92 | 每条的 KV 更长，装得更少 |
| decode 步数 | 1024 | 11398 | 11 倍：$$16 \div 4 \times 256 / 92$$ |
| 每步时间 | 21.5 ms | 35.6 ms | KV 池从没填满到填满 |
| 吞吐部分 | 22 s | 405 s | 18 倍 |
| 长尾 | 25 s | 196 s | $$L_{max} - \bar L$$ 从 3K 步到 24.6K 步 |
| 全步 MFU | 29% | 13% | |

Table: 从对话到推理，8B 的账怎样变

**回答变长要付两次代价**：token 多了，而且每条的 KV 也长了，同一张卡装的条数变少。KV 池已经填满之后，$$\bar L$$ 再翻倍，步数要翻约 4 倍。所以卡加到 4 倍，生成仍从 47 秒涨到 602 秒。

### 2. Agent 环境

多轮工具调用的 RL（[《后训练》的《Agent 与工具调用的 RL》](/agentic-rl-tool-use-environments-and-trajectories.html)）改变的是账的**组成**：

- 一条轨迹几万 token，其中约八成来自环境（工具返回、文件内容、测试输出），只有两成是模型生成的；生成 FLOP 按两成算，但参考前向、旧策略前向、训练要过**全部** token。能拿来训练的只有模型生成的那两成，每个有效 token 摊到的前向与训练是单轮的约 $$1 / 0.2 = 5$$ 倍；
- 前缀缓存从"省显存"变成"省 FLOP"：几十轮里每轮把新增部分 prefill 进已有的 KV，累计 prefill 从 $$O(\text{轮数}^2)$$ 降到线性，没有它 prefill 会超过 decode；
- 长尾的来源从"回答长度的方差"变成"环境耗时的方差"：一次测试几十秒到几分钟、几十轮，一条轨迹的墙钟以十分钟计，而且工具执行到一半时不能像生成那样暂停、下次继续（沙箱状态要保持）；
- 账上多了一列：环境的 CPU·小时。500 个任务 × $$G = 8$$ × 20 轮 = 8 万次容器执行，每次几十秒——几百到上千 CPU·小时，与模型侧的二三十个 GPU·小时按价格算同量级、按墙钟算取决于沙箱并发数。

这些让异步从"优化"变成"必需"，[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)专门讨论 GPU 侧，环境侧的账在[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)。

### 3. MoE

DeepSeek-V3 规格（671B 总参数、37B 激活）改变的是 **FLOP 与字节的比例**：

- FLOP 按 $$N_a = 37\text{B}$$ 算，一步 31 EFLOP，只比 32B dense 多 13%；
- 权重字节按 $$N = 671\text{B}$$ 算：训练状态 10.7 TB（256 卡每卡 42 GB——训练侧的 FP8 与 EP 是必需，[《大规模训练工程》的《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)），推理副本 FP8 671 GB 要 32 张卡一个实例；
- decode 每步读的权重是被路由到的专家——并发几千条时几乎全部专家都被命中，等于读 671 GB / 32 卡 = 21 GB 每卡，与 dense 模型"读全部权重"相同；
- MLA 把 $$k_{kv}$$ 压到约 70 KB，全部序列的 KV 是 5 TB，约为 GQA 8B 模型的一半。但压缩后的 KV 没有头这一维可切，**在 TP 组的每张卡上各存一份**，能装多少条要另算（见下）；
- 权重同步 1.34 TB（bf16 训练侧）或 671 GB（量化后），跨机几十秒——[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的分片直写、增量同步与量化传输就是为这个量级设计的；

四个场景表里 DeepSeek-V3 一行的并发是这样算的。32 张卡一个实例，里面是 4 个 DP 副本，每个副本 TP = 8：

1. 每张卡留 10% 后有 72 GB，减去权重 21 GB，剩 51 GB 给 KV；
2. 一条平均 $$4596 \times 70272 \text{ 字节} = 0.323$$ GB，在它那个副本的 8 张卡上各存一份；
3. 每个 DP 副本装 158 条，一个实例 $$4 \times 158 = 632$$ 条，8 个实例 5056 条，8192 条序列分 1.6 波。

每卡吞吐是 $$632 / 32 / 35.8 \text{ ms} = 551$$ token/s，乘上 $$2N_a = 74$$ GFLOP，MFU 仍是 4%，与 8B 推理一样是个位数。MoE 的 decode 还有两项开销不在这个单卡带宽模型里：专家负载不均、专家之间的 all-to-all 通信，[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的可观测会讨论。

### 4. 公开配方落在哪里

两个从论文能读出参数的配方，代进账本：

| 配方 | 模型 | $$B$$ | $$G$$ | $$L_{max}$$ | 一步 token（量级） | 账上的特点 |
|---|---|---:|---:|---:|---|---|
| DeepSeekMath GRPO（Shao 等 2024） | 7B | 1024 | 64 | 1024 | 不超过 $$6.7 \times 10^7$$ | 回答是对话长度，但一步 6.5 万条序列，是本篇推理场景的 8 倍；分波由 $$G$$ 撑起 |
| DeepSeek-R1-Zero（DeepSeek-AI 2025） | 671B / 37B MoE | — | 16 | 32768 | $$10^8$$ | 长思维链 + MoE，就是本篇的第四个场景 |

Table: 公开 RL 配方的一步 token 账

另有两份公开资料说的是同一张账：Kimi k1.5（2025）给每步的生成设 token 上限，没写完的序列留到下一步接着写，为的就是长尾；HybridFlow（verl 的论文，Sheng 等 2024）在 7B–70B 上测得生成占一步的大半，并给出共置形态下切换与同步的开销。

R1 的论文还报告，回答长度在训练中从几百涨到上万 token。**同一个任务的账会在训练中变化一个数量级**：$$\bar L$$、KV、并发、长尾都跟着变，第一步合适的 GPU 配比，到第五百步可能已经让训练器空转一半。[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)讨论配比时会回到这一点；监控上要看的第一个量，就是回答长度的分布（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)）。

## 六、动手：`rl_ledger.py`

`rl_ledger.py` 是一个只用标准库的 Python 脚本：输入模型规格、$$B / G / P / \bar L / L_{max}$$、GPU 数与 TP 度、算法（GRPO / PPO）、是否用奖励模型、是否重算旧策略，输出三本账。FLOP 和字节两本账就是前面表格里的乘法，值得看的是生成时间这一段：

```python title="rl_ledger.py：并发、decode 步与长尾"
# ① 并发：可用显存 ÷ 每条序列的平均 KV
usable = hw.hbm_bytes * c.tp * (1 - c.overhead_frac) - per_gpu_rollout_w * c.tp
kv_copies = 1 if m.kv_split_by_tp else c.tp // c.dp          # MLA：TP 组的每张卡各存一份
kv_per_seq_avg = (c.P + c.L / 2) * m.kv_bytes_per_token * kv_copies
concurrent = max(1, int(usable // kv_per_seq_avg))
concurrent = min(concurrent, math.ceil(seqs / instances))    # 序列不够多时，并发由序列数决定

# ② 一个 decode 步：读权重 + 读在飞的 KV
step_bytes = per_gpu_rollout_w * c.tp + concurrent * kv_per_seq_avg
t_decode_step = step_bytes / (hw.hbm_bw * c.tp * c.bw_util_decode)

# ③ 吞吐部分：总 token 数 ÷ 总并发，乘每步时间
t_gen_throughput = resp_tokens / (instances * concurrent) * t_decode_step

# ④ 长尾：最长的那条多走 L_max - L 步，每步只读权重
t_tail = (c.L_max - c.L) * (per_gpu_rollout_w * c.tp) / (hw.hbm_bw * c.tp * c.bw_util_decode)
```

8B 推理场景的输出：

```text title="python rl_ledger.py --model 8b --profile reasoning 的输出"
== Llama-3-8B  GRPO  B=512 G=16 P=500 L=8192 L_max=32768  64xH100 SXM tp=1
  序列 8,192   回答 token  67.11 M   前向要过的 token  71.20 M
  -- FLOPs
     生成 2N               1.08 EFLOP    15.9%
     prompt prefill 2N   4.11 PFLOP     0.1%
     参考前向 2N             1.14 EFLOP    16.8%
     旧策略前向 2N            1.14 EFLOP    16.8%
     策略训练 6N             3.43 EFLOP    50.5%
     合计                  6.80 EFLOP   = 11.9 N 每 token
  -- 显存
     训练器权重  32.12 GB   训练状态(16/参数) 128.48 GB   -> 每卡：训练   2.01 GB + 参考 501.88 MB + 推理权重副本  16.06 GB
     KV cache 全部序列   9.33 TB（128 KiB/token）   集群显存   5.12 TB   -> 64 个实例 × 并发 92，分 1.4 波
  -- 时间（秒）
     生成（含长尾 196s）             601.7    74.2%
     prompt prefill             0.1     0.0%
     参考/旧策略/RM 前向              72.3     8.9%
     训练                       135.5    16.7%
     显存切换（共置）                   0.2     0.0%
     权重同步（标称带宽）                 0.6     0.1%
     按实测有效带宽 8.5 GB/s，权重同步是 3.8 秒（未计入墙钟）
     一步墙钟                     810.4   decode 步 35.6 ms，每卡 2587 token/s，decode MFU 2.8%
  -- 全步 MFU 13.3%   (  6.80 EFLOP / (64 GPU × 810 s × 989.00 TFLOPS))
```

脚本用来**换一个参数、看账怎么变**，排一个 RL 任务之前就该这样算一遍。以 8B 推理场景为基线，每行只改一个参数：

| 变体 | 一步 FLOP | KV 总量 / 波数 | 生成（秒） | 训练（秒） | 一步墙钟 | 生成占比 | 全步 MFU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 GRPO，64 卡 | 6.80 E | 9.3 TB / 1.4 | 602 | 136 | 810 | 74% | 13.3% |
| `--ppo`（加价值模型） | 11.37 E | 9.3 TB / 1.4 | 602 | 316 | 991 | 61% | 18.1% |
| `--no-recompute`（不重算旧策略） | 5.66 E | 9.3 TB / 1.4 | 602 | 136 | 774 | 78% | 11.5% |
| `--G 32`（每题 32 条） | 13.60 E | 18.7 TB / 2.8 | 1007 | 271 | 1424 | 71% | 15.1% |
| `--L 16384`（回答长一倍） | 13.27 E | 18.1 TB / 2.6 | 1662 | 263 | 2066 | 80% | 10.1% |
| `--gpus 128`（卡数翻倍） | 6.80 E | 9.3 TB / 1.0 | 419 | 68 | 524 | 80% | 10.3% |
| `--gpus 32`（卡数减半） | 6.80 E | 9.3 TB / 2.8 | 1007 | 271 | 1424 | 71% | 15.1% |

Table: rl_ledger.py 改一个参数看账怎么变

**说明**：

- **PPO 的 MFU 反而更高**（13.3% → 18.1%）：价值模型多出的 4.6 EFLOP 全落在训练段，训练是 compute-bound、MFU 0.4，把全步的平均拉上去了。但墙钟多 22%——MFU 高不等于快，它只说明多出来的活是容易把算力用满的活。反过来，`--no-recompute` 省下 1.1 EFLOP、墙钟少 4.5%，MFU 却降到 11.5%：去掉的是高 MFU 的前向。**比较两个配置要看墙钟，不能只看全步 MFU。**
- **G 翻倍与卡数减半是同一张账**（两行数字几乎相同）：都是每张卡要生成的 token 数翻倍，生成从 1.4 波变 2.8 波。差别在训练状态每卡 2 GB → 4 GB，8B 不构成问题，70B 就是另一回事。
- **回答长一倍比 G 翻倍贵得多**（2066 秒 vs 1424 秒，FLOP 却几乎一样）：token 数相同，但每条序列的 KV 翻倍，单实例并发从 92 掉到 49，每步出的 token 少一半。长尾反而从 196 秒降到 131 秒：$$L_{max}$$ 仍是 32K，$$L_{max} - \bar L$$ 变小了。所有参数里墙钟对回答长度最敏感，而它在训练中会自己涨。
- **卡数翻倍墙钟只降 35%**（810 → 524 秒）：吞吐部分随卡数线性缩短，长尾 196 秒一秒不少——它取决于最长那条序列的长度，不取决于卡数。128 卡时长尾占生成时间的 47%。**长尾是这张账里唯一不能靠加卡缩短的一项**，要靠[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的部分 rollout。
- MoE 场景用 `--model dsv3 --tp 32 --dp 4 --gpus 256`：FLOP 按激活参数算、字节按全部参数算，两本账脱钩。

这个模型简化了四处：

- **decode 只算带宽**：忽略了 kernel 启动、采样、调度这些 CPU 侧开销，也忽略了 TP 通信（[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)），实际会比估算慢。
- **长尾按最简单的一种算**：多走 $$L_{max} - \bar L$$ 步、每步只读权重。实际的长尾取决于长度分布的形状，[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)会用分布代替 $$L_{max}$$。
- **三个效率是假设**：训练 MFU 0.4、前向 0.5、带宽利用率 0.6，都写在 `RLConfig` 里可以改，影响有多大见[第四章第 5 节](#5-一步的墙钟与全步-mfu)的表。
- **MoE 的 decode 按「读全部专家」算**：只在并发大到几乎命中全部专家时成立。小并发下每步读的专家更少、更快，但专家之间的 all-to-all 又会加进来，本篇不建这个模型。

## 七、本文小结

- **FLOP 账**：生成 2 + 参考 2 + 旧策略 2 + 训练 6 = 每 token $$12N_a$$，一步 6.8 EFLOP，训练占一半。PPO 再加 $$8N_a$$，奖励模型再加 $$2N_a$$。前缀缓存对单轮 RL 省的是 KV；旧策略重算占 FLOP 的六分之一、时间的 4.5%。
- **字节账**：训练状态 $$16N$$ 均分到 64 卡只有 2 GB；KV 总量 9.3 TB，是全部显存的近两倍，一个实例只装得下 92 条，要分 1.4 波。
- **秒的账**：一个 decode 步读 71.5 GB 用 35.6 毫秒，计算只要 1.5 毫秒；生成 602 秒 = 吞吐 405 秒 + 长尾 196 秒，占一步 810 秒的 74%。
- **全步 MFU**：8B 推理 13%，对话 29%；带宽利用率在 0.5–0.8 之间变时是 11.5%–16.3%。
- **三个杠杆**：训练器在生成时不闲着、砍长尾、提高 decode 的带宽效率。FLOP 一侧几乎没有杠杆。
- **放大器**：长思维链让 token 变多、并发变少；Agent 环境让八成 token 来自环境，还多一列 CPU·小时；MoE 让 FLOP 与字节脱钩，MLA 的 KV 在 TP 组里不能切开。
- **账会变**：回答长度随训练变长，配比不能一次定死。

| 要算的量 | 公式 | 备注 |
|---|---|---|
| FLOP | $$F = 2N_a T_{resp} + 2N_a BP + (2 + 2_{[\text{重算}]} + 2_{[RM]}) N_a T_{all} + 6N_a T_{all}$$ | PPO 再加 $$8N_a T_{all}$$ |
| KV 总量 | $$T_{all} \times k_{kv}$$ | GQA 下 $$k_{kv} = 2 \times 层 \times \text{KV 头} \times 头维 \times 2$$ 字节 |
| 单实例并发 | $$c = \lfloor (0.9\,t M - \text{权重副本}) / ((P + \bar L/2)\,k_{kv}) \rfloor$$ | $$t$$ 是一个实例占的卡数；MLA 的 $$k_{kv}$$ 要乘 TP 度 |
| decode 一步 | $$t_{step} = (\text{权重副本} + c (P + \bar L/2) k_{kv}) / (t \cdot BW \cdot \eta_{bw})$$ | KV 填满时约等于 $$0.9 M / (BW\,\eta_{bw})$$ |
| 生成时间 | $$T_{resp} / (\text{实例数} \cdot c) \times t_{step} + (L_{max} - \bar L) \times \text{权重副本} / (t \cdot BW \cdot \eta_{bw})$$ | 第二项是长尾 |
| 前向与训练 | $$\text{FLOP} / (n \cdot F_{peak} \cdot \eta)$$ | $$\eta$$ 取 0.5 / 0.4 |
| 全步 MFU | $$F / (n \cdot F_{peak} \cdot \text{一步墙钟})$$ | 分母是全部卡乘全部时间 |

Table: 本篇公式速查

**落地顺序**：

1. 从日志里取回答长度的分布，得到 $$\bar L$$ 和 $$L_{max}$$；只看配置里的上限会高估。
2. 用脚本算一遍自己的模型和卡数，看生成占比和长尾占比。
3. 跑几步，比较实测的每卡 token/s 与估算，反推 $$\eta_{bw}$$，改回脚本里再算。
4. 生成占大半时，先加并发（KV 池），再考虑长尾，最后才考虑加卡。

**配套代码**：[`rl-post-training-infra/rl_ledger.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/rl-post-training-infra/rl_ledger.py)，不带参数运行会打印四个场景的完整输出，不需要 GPU。

## 八、自测

1. GRPO 一步每个 token 约 $$12N_a$$ FLOP，拆成哪几项？PPO 多出的 $$8N_a$$ 是什么？

   <details markdown="1"><summary>答案</summary>

   生成 $$2N_a$$（每个回答 token 一次前向）、旧策略 logprob 重算 $$2N_a$$、参考模型 $$2N_a$$、策略训练 $$6N_a$$；用奖励模型打分时再加 $$2N_a$$（规则奖励没有这一项）；PPO 再加价值模型的前向 $$2N_a$$ 与训练 $$6N_a$$。训练占一半，生成只占六分之一；但按时间，生成占四分之三。

   </details>

2. decode 一步约 36 ms “与模型和序列长度无关”是怎么来的？

   <details markdown="1"><summary>答案</summary>

   KV 池填满后每步读的字节 ≈ 权重副本 + 全部 KV ≈ 0.9 × 显存，$$t_{step} \approx 0.9M / (BW \cdot \eta_{bw})$$ = 0.9 × 80 GB / (3.35 TB/s × 0.6) ≈ 36 ms，由显存大小与带宽决定；模型小就能塞更多并发，每步时间不变、吞吐变高。

   </details>

3. 8B、$$G = 16$$、$$\bar L = 8$$K、prompt 2K，一张 H100 上 vLLM 单实例能并发多少条？

   <details markdown="1"><summary>答案</summary>

   KV 池 ≈ 0.9 × 80 − 16（权重）≈ 56 GB；每条平均占 $$(2\text{K} + 4\text{K}) \times 128$$ KiB = 768 MiB ≈ 805 MB；$$c \approx 69$$ 条。6700 万 token / 8K = 8192 条序列，64 卡 × 69 ≈ 4400 并发，约 1.9 波。

   </details>

4. 生成时间 602 秒里 196 秒是长尾，长尾是什么、由什么决定？为什么 64 → 128 卡，卡数翻倍而墙钟只降 35%？

   <details markdown="1"><summary>答案</summary>

   最长的那条回答最后才补进来，其他槽位写完后，它还要在几乎空的 GPU 上独自走 $$L_{max} - \bar L$$ 步，每步读一遍权重却只出一个 token。它由回答长度分布的尾部决定，与卡数无关：加卡只缩短吞吐部分（405.3 s），长尾 196 s 不动，所以收益递减。

   </details>

5. 同样的账换成对话场景（回答几百 token）与 Agent 场景（20 轮工具调用），三段的比例各怎么变？

   <details markdown="1"><summary>答案</summary>

   对话：decode 步数少、长尾短，生成占比降、全步 MFU 到 29%；Agent：八成 token 是环境返回的（不生成但要 prefill 与训练前向反向），长尾变成环境耗时，多一列 CPU·小时，等环境时 KV 若被挤掉，prefill 会从线性退回二次。

   </details>

6. DeepSeek-V3 每 token 的 KV 只有约 70 KB，比 8B 的 128 KiB 还小，为什么 32 张卡一个实例只装得下 632 条，而不是 5000 条？

   <details markdown="1"><summary>答案</summary>

   MLA 压缩后的 KV 没有头这一维可切，在 TP 组的每张卡上各存一份。32 卡是 4 个 DP 副本、每个 TP = 8，一条序列占 8 份 0.323 GB；每卡剩 51 GB，每个副本装 158 条，4 个副本共 632 条。把 32 张卡当成一个显存池来算，会高估 8 倍。

   </details>

[^q0]: 生成 $$B \times G \times \bar L = 512 \times 16 \times 8\text{K} = 6700$$ 万 token；KV 按 8B 的 GQA 每 token 128 KiB、每条序列 prompt + 回答约 8.7K token，全部序列的 KV 是 9.33 TB——64 张 H100 的全部显存只有 5.1 TB，所以 rollout 必须**分波**：单实例并发 = 55.9 GB ÷ 每条平均 0.602 GB = 92 条，64 个实例共 5888 条，8192 条序列分 1.4 波。详见[第三章](#三字节账四份显存与放不下的-kv)。
[^q1]: FLOP 账每 token 约 $$12N_a$$——生成 $$2N_a$$、旧策略重算与参考两个前向各 $$2N_a$$、训练 $$6N_a$$（用奖励模型再加 $$2N_a$$），一步 6.8 EFLOP（[第二章](#二flop-账12n-从哪来)）；但时间不按 FLOP 分：decode 每步要把整块 HBM 读一遍，约 36 ms，另有 196 秒的长尾。64 张卡上，**生成 602 秒（3.85 万 GPU·秒，74%）、训练 136 秒（8700，17%）、前向 72 秒（4600，9%）**（[第四章](#四秒的账为什么生成占四分之三)）。
[^q2]: 全步 MFU = $$\sum T_i \eta_i / \sum T_i$$，生成段的个位数拖累了全局：8B 推理场景约 **13%**，对话场景（回答短）29%。它依赖带宽利用率等三个假设，$$\eta_{bw}$$ 从 0.5 到 0.8 对应 11.5%–16.3%。后面每一篇解决的就是实际值与这个上限的差：生成时训练器不闲着（分离、异步）、砍长尾、提高 decode 的带宽效率。账是动态的：回答长度随训练变长，配比不能一次定死。详见[第四章](#四秒的账为什么生成占四分之三)、[第五章](#五放大器长思维链agent-与-moe)。
