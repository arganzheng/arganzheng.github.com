---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（01）：一步 RL 的结构——作业流与编程模型"
subtitle: "Anatomy of an RL Step: Job Flow and Programming Model"
tags: [RL, verl, vLLM, GRPO, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：源码引用以 verl v0.10.0 为准，对照的框架是 slime v0.4.0、AReaL v2.1.2、OpenRLHF v0.12.0、NeMo RL v0.8.0、TRL v1.21.0，都发布于本文日期之后。verl 从这一版起只有一个 trainer（`verl/trainer/ppo/v1/`），`trainer.use_v1` 不再起作用。

在线 RL 后训练（PPO、GRPO 及其一族）的一步要做三件事：用当前策略生成回答，给回答打分，用打过分的回答更新策略。放到系统里，这是**三个形态不同的作业加两次同步**——生成是 serving 作业、打分是一次或几次前向（或一个外部服务）、训练是常规的分布式训练步；两次同步是样本从推理引擎进训练器、新权重从训练器回推理引擎。本系列后面每一篇讨论的，都是这五样东西中的某一样，或者它们怎样放到同一组 GPU 上。

![一步 RL 的三个作业与两次同步：推理引擎、打分组件、训练器各自的组件和显存](/img/in-post/rl-step-anatomy-three-jobs.svg)

**说明**：

- 三张卡片是三个作业：白底框是逻辑组件，蓝底块是显存里的东西，右边是字节数（$$N$$ 是参数量）。
- 生成是推理引擎：显存里是一份 bf16 权重副本（$$2N$$）和尽可能大的 KV 池，受 HBM 带宽限制。
- 训练是训练器：显存里是 $$16N$$ 的训练状态和 $$4N$$ 的参考模型（损失或 reward 里用了 KL 项才有，verl 默认不用），受算力限制。字节数按 verl 的 FSDP 引擎默认的 fp32 算：参数、梯度各 $$4N$$，Adam 两个矩 $$8N$$；Megatron 训练侧的参数是 bf16。
- 同步 ①：token id 与采样时的 $$\log \pi_{old}$$（每个 token 的对数概率，[第一章第 2 节](#2-符号与三份-logprob)解释）来自推理引擎，reward 来自打分，最少约 0.5 GB，verl 实际存 3–5 GB。
- 同步 ②：训练器的 fp32 参数原样发出，推理引擎写入时转成 bf16，线上 $$4N$$ 字节。

这一篇分两部分。**作业流**与实现无关：三个作业与两次同步各在什么时候发生、谁等谁，一步里产生哪些东西、各活多久，三个作业对 GPU 的用法为什么互斥。**编程模型**是把作业流写成程序的方式：谁决定下一步做什么（控制面），张量走哪条路（数据面），以及主流框架怎样把两者一步步分开，以 verl 为主。每一段要多少 FLOP、字节和秒，在[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)里算。源码引用以 verl v0.10.0 为准。

本篇的核心问题：

> **一步 GRPO 里有哪几个作业、各在什么时候跑、谁等谁？[^q0] 一步里产生了哪些东西，谁产生、谁消费、活多久？[^q1] 生成和训练为什么不能简单地放在同一组卡上一起跑？[^q2] 这一步写成程序时，控制和数据各放在哪些进程里，主流框架为什么要把两者分开？[^q3]**

## 一、总览

本篇按**先定作业流、再写成程序**组织：第二章讲与实现无关的作业流，一步里有哪几个作业和同步、谁等谁、为什么三个作业抢同一组卡时互相排斥；第三章把这条作业流写成程序，看控制和数据各放在哪些进程里，以及框架怎样把两者一步步分开。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：作业流定下一步要做的事和谁等谁，编程模型决定这些事由哪些进程控制、数据走哪条路
flowchart TB
    C2["<b>作业流：三个作业与两次同步（第二章）</b><br/>• 生成、打分、训练与两次同步<br/>• 一步里产生的东西：谁产生、谁消费、活多久<br/>• 时间线与两道墙<br/>• 三个作业为什么互斥"]
    C3["<b>编程模型：控制面与数据面分离（第三章）</b><br/>• 多控制器：控制面与数据面合一<br/>• 单控制器：控制集中到 driver<br/>• 样本离开 driver，生成离开逐步驱动<br/>• 主流框架走到了哪一步"]
    C2 -- "把作业流写成程序：控制与数据各放在哪些进程" --> C3
```

**说明**：

- **作业流**：一步是生成、打分、训练三个作业加样本、权重两次同步；严格 on-policy 下有两道墙，三个作业的瓶颈、显存主体和并行配置都不同（[第二章](#二作业流三个作业与两次同步)）。
- **编程模型**：从多控制器到单控制器，再让样本离开 driver、让生成不再由 driver 逐步驱动，以 verl 为主对照其他框架（[第三章](#三编程模型从多控制器到控制面与数据面分离)）。

### 1. 作业流与编程模型怎么分

| 部分 | 讲什么 | 与实现的关系 |
|---|---|---|
| 作业流 | 一步里有哪几个作业、各做什么、按什么顺序跑、谁等谁，作业之间交接什么（两次同步） | 无关。由算法和硬件决定，换一个框架也是这三个作业、两次同步 |
| 编程模型 | 作业流写成程序时，控制（谁决定下一步）和数据（张量走哪条路）各放在哪些进程里 | 是框架的选择。本文按演进讲：多控制器 → 单控制器 → 控制面与数据面分离，以 verl 为主，对照 slime、AReaL、OpenRLHF、NeMo RL、TRL |

Table: 一步 RL 的两个部分：作业流与编程模型

verl 的论文（HybridFlow）把作业流这张图叫数据流（dataflow）：节点是一段模型计算，边是数据依赖。本系列叫它作业流，因为除了数据怎么流，还要讲三个作业按什么顺序跑、谁等谁。

### 2. 符号与三份 logprob

本系列的数字都按同一个场景算，叫 **8B 推理场景**：用 Llama-3-8B 做 GRPO，训练数学、代码这类长思维链的推理任务（「推理」指 reasoning，不是推理服务），64 张 H100。用到的符号：

| 符号 | 含义 | 8B 推理场景的取值 |
|---|---|---|
| $$N$$ | 策略模型的参数量 | 8.0 B |
| $$B$$ | 一步取多少个 prompt | 512 |
| $$G$$ | 每个 prompt 采几条回答。GRPO 在这 $$G$$ 条之间做组内归一化，所以也叫组大小 | 16 |
| $$S = B \cdot G$$ | 一步的回答（序列）条数 | 8192 |
| $$P$$ | prompt 的平均长度（token） | 500 |
| $$\bar L$$ | 回答的平均长度（token），横线表示平均 | 8K（8192） |
| $$\theta_t$$ | 第 $$t$$ 步的策略权重 | — |
| $$\mu$$ | 同一批样本更新几轮 | 1 |

Table: 本系列的基本符号与 8B 推理场景的取值

算 FLOP、显存和时间还要几个符号（每 token 的 KV 字节数、MFU 假设等），在[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)里补全。

**logprob** 是模型给一个 token 打的对数概率。生成每个位置时，模型先输出整张词表上的概率分布，采样器从中抽一个 token；这个 token 的概率取对数，就是它在这个位置上的 logprob。例如 prompt 是「1+1=」，模型给「2」的概率是 0.9，采样器抽到了「2」，这个位置的 logprob 就是 $$\log 0.9 \approx -0.105$$。一条 8K token 的回答有 8K 个 logprob，每个按 fp32 存 4 字节。

同一条回答换一份权重去算，每个位置的 logprob 就不一样。一步里用到三份权重：

| 记号 | 是哪份权重 | 谁算这一份 logprob | 用在哪 |
|---|---|---|---|
| $$\pi_\theta$$ | 正在训练的策略，每个 mini-batch 更新一次 | 训练器，在训练的前向里 | 损失 |
| $$\pi_{old}$$ | 生成这批回答时的策略，即 $$\theta_t$$ | 推理引擎采样时顺手记一份；训练器开训前用 $$\theta_t$$ 再算一份（重算） | 重要性比 $$\pi_\theta / \pi_{old} = \exp(\log \pi_\theta - \log \pi_{old})$$，PPO / GRPO 的 clip 作用在它上面 |
| $$\pi_{ref}$$ | 参考模型，通常是 RL 开始前的 SFT 模型，整个训练中不更新 | ref worker 的一次前向（用了 KL 项才有） | KL 项，防止策略离参考模型太远 |

Table: 一步里用到的三份权重与各自的 logprob

**说明**：

- 采样时记下的和训练器重算的都是 $$\log \pi_{old}$$，理论上相等。实际上推理引擎和训练器的 kernel、数值精度不同，两份会有偏差，所以多数框架默认重算一份（[《负载画像》第二章第 4 节](/rl-step-ledger-flops-bytes-seconds.html#4-旧策略要不要重算)）。
- 目标函数、重要性比与 KL 估计的推导见[《在线 RL》](/online-rl-ppo-grpo-and-the-rlhf-trio.html)。

### 3. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 作业流：三个作业与两次同步 | 一步里有哪几个作业、产生哪些东西；各在什么时候发生、谁等谁；为什么它们对 GPU 的用法互斥；两次同步搬什么 |
| 三 | 编程模型：从多控制器到控制面与数据面分离 | 多控制器放进 RL 有哪三处问题；单控制器怎样集中控制、留下哪两个代价；样本和生成怎样依次离开 driver；主流框架各走到了哪一步 |
| 四 | 小结 | 要点、源码位置、算法侧结论、下一篇 |
| 五 | 自测 | — |

Table: 本文的章节安排

## 二、作业流：三个作业与两次同步

### 1. 三个作业、两次同步

在线 RL 后训练（PPO、GRPO 及其一族）的一步是三个作业加两次同步。三个作业对 GPU 的用法相反：

1. **生成**：一个 token 一个 token 的 decode，每步读一遍权重与 KV、算得很少，**受 HBM 带宽限制**；
2. **训练**：整条序列的大矩阵乘，**受算力限制**；
3. **打分**：要么是 prefill 形态的前向（也受算力限制），要么根本不在 GPU 上。

它们对显存的要求也互斥：生成要尽可能大的 KV 池，训练要放下参数、梯度、优化器状态（每参数 16 字节）与激活。两次同步是两道墙：训练要等这一步的样本全部生成并打完分（严格 on-policy 下），下一步生成要等新权重到位。

预训练、SFT 和 DPO 都只有训练这一个作业：样本是现成的数据，不需要当场生成，也不需要在线打分。**在线 RL 是唯一把一个 serving 作业放进训练循环的负载**，本系列全部的系统问题都从这里来。

### 2. 一步里产生的东西：谁产生、谁消费、活多久

一步里产生了哪些东西、它们各活多久，决定了后面每个系统问题落在哪里。下面这张表按 8B 推理场景填数字：

| 对象 | 谁产生 | 谁消费 | 活多久 | 8B 推理场景下多大 |
|---|---|---|---|---|
| 一步的 prompt | 数据加载器 | 推理引擎 | 一步 | 512 条，几 MB |
| 回答 token | 推理引擎的采样器 | 打分、旧策略与参考前向、训练 | 一步 | 8192 条 × 8K = 6700 万个 token id，几百 MB |
| 在飞序列的 KV | 推理引擎的块管理器 | 下一个 decode 步 | 一条序列写完即释放 | 每条约 1.06 GiB（含 500 个 prompt token），全部 8192 条需 9.33 TB——**所以必须分波** |
| 采样时的 $$\log \pi_{old}$$ | 推理引擎（算 logits 时顺手得到） | 重要性比 | 一步 | 每 token 4 字节，约 270 MB |
| 重算的 $$\log \pi_{old}$$ | 训练器的一次前向 | 重要性比 | 一步 | 同上，但多花一次 $$2N$$ 的前向 |
| 参考模型的 $$\log \pi_{ref}$$ | ref worker 的一次前向 | KL 项 | 一步 | 同上 |
| reward 与 advantage | 奖励服务或验证器，再做组内归一 | 损失 | 一步 | 每条序列一个数，8192 个 float；verl 存成和回答等长的一列（[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)） |
| 梯度（fp32） | 训练器的反向 | 优化器更新 | 一步内，更新完即释放 | $$4N = 32$$ GB，按 DP 切后每卡 0.5 GB |
| 优化器状态（Adam 两个动量） | 训练器，第一步创建 | 每步的更新 | **整个作业** | $$8N = 64$$ GB，64 卡均分后每卡 1 GB |
| 新权重（同步 ②） | 训练器的优化器更新 | 推理引擎 | 一步，下一步被覆写 | 训练器里 fp32 $$4N = 32$$ GB，按 fp32 发出；推理引擎里 bf16 $$2N = 16$$ GB |

Table: 一步 RL 里产生的十样东西：谁产生、谁消费、活多久、8B 推理场景下多大

从表里读出的三点，后面各有一到两篇展开：

1. **同一批 token 上挂着三份 logprob**（采样时的、重算的、参考模型的），PPO 还要再加一份价值估计。RL 比 SFT 多出来的前向次数与显存，一多半就在这几行上——而这几份数之间的差值，正是[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)要盯的信号。
2. **唯一按 token 数线性增长、又放不下的是 KV**：9.33 TB 是 64 张 H100 总显存（5.12 TB）的 1.8 倍，还没算权重。所以「分几波」不是调优选项而是前提，[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)讨论的也正是这块显存归谁。
3. **两次同步的字节数差 6–60 倍，各有各的难处**：样本（最少约 0.5 GB，verl 连同位置、mask 等列实际存 3.3–5.0 GB）字节数小，要讲清的是它经过哪些进程、控制器上流过多少，在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)；新权重（按 fp32 发是 32 GB）字节数大得多，真正难的是两边切法不同，[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)用一整篇讲它。

### 3. 一步的时间线与两道墙

以 GRPO 为例（PPO 只多一个价值模型，第 5 节说），严格 on-policy 的一步按时间展开：

![GRPO 严格 on-policy 的一步](/img/in-post/rl-step-anatomy-grpo-step-timeline.svg)

**说明**：

- **t0**：推理引擎持有第 t 步的权重 $$\theta_t$$。先 prefill，B 个 prompt 各一次（前缀缓存：同一 prompt 的 G 条回答共享）；再 decode，S = B·G = 8192 条序列用连续批处理生成，64 张卡同时装得下约 5900 条，完成一条补一条，直到最后一条回答结束（长尾）。
- **t1**：样本（token id、推理引擎算的 $$\log \pi_{old}$$、结束原因）交给打分。规则 / 验证器在 CPU 上，几乎不占时间；代码沙箱几十秒到几分钟（[《Agentic rollout》](/agentic-rollout-multi-turn-tools-sandboxes-and-environment-services.html)）；奖励模型是一次 prefill 形态的前向（若有）。
- **t2**：样本 + reward 交给训练器（同步 ①）。参考模型前向算 $$\log \pi_{ref}$$（用了 KL 项才有）；旧策略前向重算 $$\log \pi_{old}$$（多数框架默认重算，原因见[《负载画像》第二章第 4 节](/rl-step-ledger-flops-bytes-seconds.html#4-旧策略要不要重算)）；组内归一化得优势 A，按 mini-batch 做 μ 轮前向 + 反向 + 优化器步。
- **t3**：$$\theta_{t+1}$$ 发回推理引擎（同步 ②）；共置形态下还要先把训练状态让出、KV 池建回来。然后是 t0'，下一步。

两道墙在 t2 和 t3，各对应一次同步：

- **墙 ①（t2，同步 ①）**：训练器从 t0 空到 t2。严格 on-policy 下，它要等这一步的样本全部生成（t0–t1，等的是最后一条回答）并打完分（t1–t2）才有东西可训。rollout 在本系列里只指生成，不含打分；墙 ① 等的是生成加打分。
- **墙 ②（t3，同步 ②）**：推理引擎从 t1 空到 t0'。它要等 $$\theta_{t+1}$$ 训完并同步回来，才能开始下一步的生成。

三种系统形态付的正是这两道墙的钱，各付在不同地方：

1. **共置**：两类作业放在同一组卡上轮流跑，代价是每步两次显存切换；
2. **分离**：两类作业放在不同的卡上，代价是墙的那一侧有一方空转；
3. **异步**：两道墙都拆掉，训练器不等整批、推理引擎不等新权重，代价是样本过期。这是[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的全部内容；每一段多长，在[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)里算。

### 4. 每段需要 GPU 的什么

| 段 | 谁在跑 | 计算形态 | 瓶颈 | 显存里要有什么 |
|---|---|---|---|---|
| prefill | 推理引擎 | 整条 prompt 一次前向 | 算力 | 推理权重副本 + 这批的 KV |
| decode | 推理引擎 | 每步每序列一个 token | **HBM 带宽** | 推理权重副本 + 尽可能大的 KV 池 |
| 打分 | CPU / 沙箱 / RM | — / 容器 / prefill 前向 | 环境延迟 / 算力 | RM 权重（若有） |
| 参考、旧策略前向 | 训练器 | 整条序列一次前向 | 算力 | 参考权重 4N（fp32）+ 激活（不留） |
| 训练 | 训练器 | 前向 + 反向 + 优化器 | 算力 | **16N 训练状态** + 激活 |
| 同步 ② | 两者 | 字节搬运 | 链路带宽 | 一个 bucket 的临时缓冲 |

Table: RL 一步各段需要 GPU 的什么

decode 是唯一受带宽限制的段，也是唯一按"序列数"而不是"token 数"扩展的段——这两点决定了它的时间模型与其他段完全不同（[《负载画像》第四章](/rl-step-ledger-flops-bytes-seconds.html#四秒的账为什么生成占四分之三)）。

### 5. PPO 与多轮更新多了什么

**PPO** 有一个与策略同规模的价值模型：rollout 后要对全部 token 做一次价值前向（$$2N$$），训练时它也要前向 + 反向（$$6N$$）；它的训练状态又是 $$16N$$ 字节。所以 PPO 一步的 FLOP 从约 $$12N$$ 涨到约 $$20N$$，显存里多一整套训练状态。GRPO 用组内平均代替价值网络，省掉的正是这一块——它是当前的默认，一半是算法原因，一半是这本账。

**μ 轮更新**：PPO / GRPO 允许对同一批样本做 $$\mu$$ 个 epoch 的更新（clip 就是为此存在的）。$$\mu > 1$$ 时训练的 FLOP 乘 $$\mu$$，其余不变；DeepSeek 一族的配方多用 $$\mu = 1$$，本篇按 1 算。

### 6. 三个作业为什么互斥

对照三个作业的特征，能看到它们为什么不能简单地"放在一起跑"：

| | 生成 | 前向（参考 / 旧策略 / RM） | 训练 |
|---|---|---|---|
| 系统形态 | serving：请求、批、KV 池 | 批处理 | 分布式训练步 |
| 扩展单位 | 序列（并发数） | token | token |
| 瓶颈 | HBM 带宽 | 算力 | 算力 |
| MFU | 个位数到 10% 出头 | 40–50% | 40% 上下 |
| 显存主体 | KV 池（越大越好） | 权重 + 一份激活 | 16N 状态 + 激活 |
| 并行配置 | TP（NVLink 内）、EP、DP 多实例 | 与训练相同 | TP / PP / DP / CP / EP |
| 权重 | 独立副本，可能 FP8 | 训练器的分片 | 训练器的分片 |
| 时间由什么决定 | 最长的序列 | token 总数 | token 总数 |
| 引擎 | vLLM / SGLang | FSDP / Megatron | FSDP / Megatron |

Table: 生成、前向与训练三个作业的特征对照

三行最关键：**瓶颈不同**（一个吃带宽一个吃算力——同一张卡同一时刻只能被一种用法用满）、**显存主体不同**（KV 池要尽量大 vs 16N 要放下——两者争同一块显存）、**并行配置不同**（推理引擎的 TP / EP 度按延迟与显存定，训练器的按 16N 与通信定——两边的权重分片布局不一样，所以同步 ② 不是简单的拷贝）。

### 7. 两次同步搬什么

**同步 ①**（样本进训练器）：每条序列的 token id（8K token × 4 字节 = 32 KB）、推理引擎的 $$\log \pi_{old}$$（若不重算，8K × 4 字节）、reward、长度与结束原因。8192 条序列共约 0.5 GB（verl 还存位置、mask 等列，实际 3.3–5.0 GB）——**搬运时间可以忽略**，但它是控制流的同步点：严格 on-policy 下训练器要等最后一条。这些字节经过哪些进程、控制器上流过多少，在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)里讲。

**同步 ②**（权重回推理引擎）：verl 的 FSDP 训练侧默认按 fp32 发，$$4N$$ 字节（Megatron 训练侧 bf16 是 $$2N$$；训练侧量化成 FP8 再发则 $$N$$），要从训练器的分片布局映射到推理引擎的分片布局、可能要量化、要在不打断生成的前提下加载。它的字节数不大，但机制复杂——[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)整篇讨论。

### 8. RL 与预训练、推理服务的分工

用架构视图说：预训练只有右半（训练器），推理服务只有左半（推理引擎），两条主线在[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)与[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)里各自讲完。RL 后训练是第一个**同时需要两半、并且两半之间有每步一次的数据与权重交换**的负载。本系列不重讲任何一半的内部，只讲它们之间的两条线：样本怎样过去（[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)）、权重怎样回来（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）——以及为了这两条线，两半各自要暴露什么接口（推理引擎的批量生成、让渡显存、加载权重；训练器的按并行配置跑一步、导出分片权重）。

## 三、编程模型：从多控制器到控制面与数据面分离

把作业流写成程序，要回答两件事：谁决定下一步做什么（控制面），张量走哪条路（数据面）。大规模 RL 框架这几年的演进，是把两者一步步分开：先把控制集中到一个 driver 进程，再把样本从 driver 上拿掉，最后让生成不再由 driver 一步一步驱动。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300, "rankSpacing": 40}}}%%
%% 图：编程模型的四个阶段：控制面与数据面逐步分离
flowchart TB
    S1["<b>① 多控制器</b><br/>• 控制：每个 rank 各跑一份作业流<br/>• 样本：rank 之间集合通信<br/>• 权重：同一进程里换布局<br/>• DeepSpeed-Chat、TRL"]
    S2["<b>② 单控制器</b><br/>• 控制：集中到 driver<br/>• 样本：随调用经过 driver<br/>• 权重：worker 组之间直连<br/>• OpenRLHF、NeMo RL（默认配置）"]
    S3["<b>③ 样本离开 driver</b><br/>• 调用里只传键或引用<br/>• 张量留在产生它的进程<br/>• verl、slime、AReaL"]
    S4["<b>④ 生成离开逐步驱动</b><br/>• 推理服务常驻，样本进缓冲<br/>• driver 只管版本与取样<br/>• verl 异步模式、AReaL、slime 全异步"]
    S1 -- "三处问题" --> S2
    S2 -- "代价一：数据经过 driver" --> S3
    S3 -- "代价二：每次调用是同步点" --> S4
```

**说明**：

- 每个框里写的是：控制在哪，样本、权重各走哪条路，以及处在这一阶段的代表框架。
- 箭头上写的是推动这一步的问题。①→② 的三处问题在第 1 节，②→③、③→④ 的两个代价在第 2 节。
- 权重从阶段 ② 起就不经过 driver：每步 $$4N$$ 字节（8B 模型按 fp32 32 GB），绕不过去。样本是后来才拿掉的，生成的逐步驱动拿掉得更晚。

### 1. 多控制器：控制面与数据面合一

预训练用的是**多控制器**（multi-controller，也叫 SPMD）写法：`torchrun` 在每张卡上起一个进程，每个进程跑同一份脚本，靠 rank 判断自己负责哪一片，进程之间用集合通信交换数据，没有哪个进程指挥别人：每个 rank 既是控制面也是数据面。把 RL 的一步照这个写法搬过来，就是 DeepSpeed-Chat（2023）的做法。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "nodeSpacing": 18}}}%%
%% 图：多控制器写一步 RL：每个 GPU 进程跑同一份脚本，四个模型和整条作业流都在里面
flowchart LR
    subgraph P0[GPU 0 进程（rank 0）]
        direction TB
        A0["<b>同一份脚本</b><br/>• 作业流：生成 → 前向 → 训练<br/>• actor：训练、生成两种布局<br/>• ref / critic / reward"]
    end
    subgraph P1[GPU 1 进程（rank 1）]
        direction TB
        A1["<b>同一份脚本</b><br/>• 作业流：生成 → 前向 → 训练<br/>• actor：训练、生成两种布局<br/>• ref / critic / reward"]
    end
    subgraph PN[GPU n 进程（rank n）]
        direction TB
        AN["<b>同一份脚本</b><br/>• 作业流：生成 → 前向 → 训练<br/>• actor：训练、生成两种布局<br/>• ref / critic / reward"]
    end
    A0 <-- 集合通信 --> A1
    A1 <-- 集合通信 --> AN
```

DeepSpeed-Chat 的第三阶段（`training/step3_rlhf_finetuning/main.py`）在每个 rank 上建一个 `DeepSpeedRLHFEngine`，actor、ref、critic、reward 四个模型都在里面。`DeepSpeedPPOTrainer.generate_experience` 先让 actor 生成，再让另外三个模型前向，然后同一批进程接着训练 actor 和 critic。生成和训练要的并行布局不同，它用 Hybrid Engine（`enable_hybrid_engine`）每步把 actor 从 ZeRO-3 的训练布局切到推理布局，生成完再切回来。

放到 RL 里，这种写法有三处吃力：

| 问题 | 多控制器下是什么样 |
|---|---|
| 资源绑死 | 所有角色在同一组进程里，用同样的卡。不能给生成单开一组卡，也不能按负载给生成和训练分不同的卡数 |
| 布局切换写进同一份代码 | 生成要推理的 TP 布局，训练要 ZeRO-3 / FSDP 或 TP × PP。两种布局之间搬权重的集合通信和算法写在同一份脚本里，换一个训练或推理后端就要重写 |
| 改流程要改每个 rank 的代码 | 加一个角色（critic、奖励模型、蒸馏 teacher）或换一种算法，改的是每个 rank 都跑的那份带 rank 判断的代码；样本也靠集合通信在 rank 之间收发 |

Table: 多控制器写一步 RL 的三处问题

多控制器并没有退出。TRL v1.21.0 的 `GRPOTrainer` 仍是这种写法：经 accelerate 每卡一个进程，默认 `vllm_mode="colocate"`，vLLM 就在训练进程里；`"server"` 模式下，rank 0 用 `gather_object` 收齐各 rank 的 prompt，请求独立的 vLLM server，再用 `broadcast_object_list` 把结果发回各 rank（`trl/generation/vllm_generation.py`）。单机几张卡、只训练 actor 一个模型时，这种写法没有中心进程，启动最简单。DeepSpeed-Chat 的 RLHF 代码在 2025 年 7 月以后没有加过功能。

### 2. 单控制器：控制面集中到 driver

HybridFlow（Sheng 等 2024，verl 的论文）把一步拆成两层：**作业流写在一个单控制器里**（single-controller，一个 driver 进程持有「先生成、再打分、再算优势、再更新」），**每个作业的分布式计算留在各自的 worker 组里**。组内仍是多控制器 SPMD，跑 FSDP / Megatron 或推理引擎。论文名里的 hybrid 指的就是这两种控制方式的组合：控制流集中，计算分布。上面三处问题各落到一层：

| 问题 | 在哪一层解决 |
|---|---|
| 资源绑死 | 资源池：每个 worker 组落在哪些卡上单独决定，共置是同一个池，分离是两个池 |
| 布局切换 | worker 组：每组用自己的并行布局，两组之间只在同步权重时换布局，见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 改流程 | 控制器：加角色、换算法只改 driver 里的作业流，worker 组不动 |

Table: 多控制器的三处问题在混合写法里由哪一层解决

单控制器是现在大规模 RL 框架的共同写法，各家在数据面上走到了哪一步见第 5 节。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200, "nodeSpacing": 16}}}%%
%% 图：HybridFlow 的三层：单控制器写算法流程，worker 组各自 SPMD，资源池决定共置与分离
flowchart TB
    subgraph C[单控制器（driver 进程）]
        direction LR
        S1[生成] --> S2[打分] --> S3[old / ref logprob] --> S4[优势] --> S5[更新] --> S6[同步权重]
    end
    subgraph WG[worker 组（各自 SPMD）]
        direction LR
        R["<b>rollout 组</b><br/>• vLLM / SGLang<br/>• TP × DP 实例"]
        A["<b>actor 组</b><br/>• FSDP / Megatron<br/>• TP × PP × DP"]
        F["<b>ref 组</b><br/>只前向"]
        M["<b>critic / RM 组</b><br/>若有"]
    end
    subgraph P[资源池（Ray placement group）]
        direction LR
        G1["<b>训练池</b><br/>共置时是全部 64 张卡"]
        G2["<b>rollout 池</b><br/>分离时才有"]
    end
    S1 -.派发.-> R
    S3 -.-> A
    S3 -.-> F
    S5 -.-> A
    S5 -.-> M
    S6 -.-> A
    S6 -.-> R
    A -.-> G1
    F -.-> G1
    M -.-> G1
    R -. 共置：与 actor 同一池 .-> G1
    R -. 分离：单独一池 .-> G2
```

**说明**：

- **控制器**只写算法：verl v0.10.0 的入口 `verl/trainer/main_ppo.py` 起一个 Ray actor `TaskRunnerV1` 当 driver，按 `trainer.v1.trainer_mode` 选出 `PPOTrainer` 的一个子类，主循环在 `PPOTrainer.fit()`。每一步的 `PPOTrainer.step()` 先用 `prepare_step()` 把一批 prompt 提交给推理服务，再调 `_step_once()`：`replay_buffer.sample → reward（没有独立奖励 worker 时）→ _balance_batch → old_log_prob → ref_log_prob → values → advantage → update_critic → update_actor`，ref、values、critic 三步视配置而有无，advantage 在 driver 上算，其余每一步是对某个 worker 组的一次调用。这十来行三种 trainer 模式**共享这一份**；权重同步 `update_weights` 在 `on_step_end` 钩子里，随模式不同。
- **worker 组**（`RayWorkerGroup`）是一组 Ray actor，每个 actor 是一个 GPU 进程；组内按 SPMD 跑 FSDP / Megatron 或推理引擎。控制器对组的一次调用被 `@register(dispatch_mode=...)` 装饰器展开：`ONE_TO_ALL` 把同一份参数广播给全组（比如"更新权重"），`make_nd_compute_dataproto_dispatch_fn(mesh_name="actor")` 按 actor 的 device mesh 把一个 batch 按数据并行切给各 rank 再收回来（比如"算这批的 logprob"，同一个 TP 组的 rank 拿同一份）；只在 rank 0 上执行另用 `execute_mode=Execute.RANK_ZERO` 声明。算法代码不知道组里有几张卡、什么并行。
- **资源池**（`RayResourcePool`，底下是 Ray placement group）决定 worker 组落在哪些 GPU 上。**共置**就是几个角色映射到同一个资源池——verl 里训练用的 actor、ref 和推理引擎的句柄都在同一个 `ActorRolloutRefWorker` 里，推理引擎自己跑在同一张卡的另一个进程；同一个池里还有价值模型时，`create_colocated_worker_cls` 再把它的 worker 合进同一组进程；**分离**就是给 rollout 单开一个池。三种形态的差别全部在这一层，[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)从这里接着讲。

> [!NOTE] Spark 经验参照：Driver / Executor 与单控制器 / worker 组
>
> 上面三层图的分工和 Spark 很像：Driver 持有作业流程，一组 Executor 进程干活，Executor 从 cluster manager 要来。下图两边的框放在相同位置，差别在执行进程里常驻什么、数据回不回控制进程。
>
> ```mermaid
> %%{init: {"flowchart": {"wrappingWidth": 220, "nodeSpacing": 18}}}%%
> %% 图：Spark 与 HybridFlow 的运行视图：都是一个控制进程加一组执行进程，差在执行进程里放着什么、数据回不回控制进程
> flowchart LR
>     subgraph SP["Spark"]
>         direction TB
>         SD["<b>Driver</b><br/>• main() + SparkContext<br/>• 作业 → stage → task"]
>         subgraph SG["Executor（cluster manager 分配：YARN / Kubernetes）"]
>             direction LR
>             SE1["<b>Executor 1</b><br/>• 几个 task 槽<br/>• 缓存的分区"]
>             SE2["<b>Executor 2</b><br/>• 几个 task 槽<br/>• 缓存的分区"]
>             SE1 <-- "shuffle" --> SE2
>         end
>         SD -- "task" --> SG
>         SG -. "只有 collect() 回到 Driver" .-> SD
>     end
>     subgraph VE["HybridFlow（verl）"]
>         direction TB
>         VD["<b>driver</b><br/>• _step_once 里的作业流<br/>• 每步一串组调用"]
>         subgraph VG["worker 组（资源池分配：Ray placement group）"]
>             direction LR
>             VA["<b>actor 组</b><br/>• rank 0…n，组内集合通信<br/>• 常驻权重、优化器状态"]
>             VR["<b>rollout 组</b><br/>• vLLM 实例<br/>• 常驻权重、KV cache"]
>             VA -- "权重" --> VR
>         end
>         VD -- "组调用" --> VG
>         VG -. "阶段 ②：每次调用的样本都回到 driver" .-> VD
>     end
>     SP ~~~ VE
> ```
>
> | 对应项 | Spark | HybridFlow（verl） |
> |---|---|---|
> | 控制进程 | Driver：`main()` 与 SparkContext，把作业切成 stage，再切成 task | driver：`_step_once` 里的作业流，每步发一串组调用 |
> | 执行进程 | Executor（JVM），有几个 task 槽，跑完一个 task 接下一个 | worker 组里的 Ray actor，一张 GPU 一个进程，整次训练常驻 |
> | 资源由谁分配 | cluster manager（Standalone / YARN / Kubernetes） | Ray placement group（`RayResourcePool`） |
> | 一次调度的单位 | task：一个分区上的一段计算，task 之间互不等待 | 一次组调用：组内每个 rank 一起执行，中间有集合通信 |
> | 大块数据走哪 | Executor 之间 shuffle，不经过 Driver；只有 `collect()` 把结果拉回 Driver | 权重在 worker 组之间直连；阶段 ② 的样本随每次调用进出 driver |
> | 执行进程里放着什么 | 缓存的分区，丢了可以按血缘（lineage）重算 | 模型权重、优化器状态、KV cache，几十 GB，丢了只能从 checkpoint 恢复 |
> | 失败了怎么办 | 单个 task 重试；Executor 丢了，它的 task 换到别的 Executor 上 | 一个 rank 挂了，其余 rank 卡在集合通信上，整组从 checkpoint 重启 |
>
> Table: Spark 与 HybridFlow 的对应项
>
> **说明**：
>
> 1. **相同的是分层**：控制集中在一个进程，执行分散在一组进程，资源向下一层要。加角色、换算法只改 driver 里的作业流，就像在 Spark 里改 `main()`，Executor 不用动。
> 2. **一次组调用对应的不是普通 stage**，而是 Spark 2.4 为分布式训练加的 [barrier 执行模式](# "tip: RDD.barrier()：一个 stage 的 task 全部同时启动，任何一个失败，整个 stage 重跑")：组内的 rank 必须同时在场，少一个整组等着。worker 组的每一次调用都是这种语义。
> 3. **Executor 可以随时加减，worker 组不行**：Spark 的动态分配按排队的 task 增减 Executor，因为 Executor 里的东西丢了能重算。worker 组的进程里常驻着权重和优化器状态，组的大小和并行布局是一起定下来的，改卡数等于重新切分片。
> 4. **数据面差在样本回不回控制进程**：阶段 ② 的单控制器，相当于每一步都对整批样本 `collect()` 一次再切回去，在 Spark 里这是要避免的写法。第 3 节的「样本离开 driver」就是往 Spark 的做法靠：driver 只拿键或引用，数据留在产生它的进程里。

**verl 的角色与组**：

| 角色 | 做什么 | 默认组 | 共置 / 分离 |
|---|---|---|---|
| ActorRolloutRef | actor 训练 + rollout 引擎 + ref | 同一个 hybrid worker | 共置：actor、ref 在 worker 进程里，推理引擎在同卡的另一个进程（`sync`、`colocate_async`） |
| Actor | 只训练 actor；有 ref 时 ref 是单独的 RefPolicy 角色 | 训练池 | separate_async 的默认：训练卡上不建推理副本 |
| Critic | 价值模型（PPO） | 独立 worker 组 | 与 actor 同池 |
| RewardModel | 奖励模型（若有） | 独立池或共置 | separate_async 下必须独立池 |
| Rollout（standalone） | 分离形态的推理实例 | 独立池，rollout.nnodes 指定 | 分离 / 异步 |

Table: verl 的角色与默认所在的组

`ActorRolloutRef` 是共置形态的具体形状：**一张卡上有两个进程**：hybrid worker 进程里是 FSDP 的 actor 和 ref 模型（外加一个指向推理引擎的句柄），另一个进程里是 vLLM 引擎，双方轮流占这张卡的显存，[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)讲这一块显存怎么换手。分离形态的生成交给独立池上的 standalone rollout 实例，通过 checkpoint engine 跨机接收权重，这是[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的内容。

**这一阶段的数据面**：控制集中之后，样本还跟着调用走。最直接的写法是每次调用把整批样本作为参数切给各 rank，返回值收回 driver 再拼起来。按 8B 推理场景估算，一步里约 14 GB 经过 driver。OpenRLHF v0.12.0 和 NeMo RL v0.8.0 的默认配置都是这样：前者把各组前向的结果 `ray.get` 回控制器，后者在控制器上切好数据再逐份 `ray.put`。NeMo RL 的设计文档写明，数据要么经过单控制器，要么走控制器建立的通信（NCCL 集合通信、多进程队列）。

这一阶段的写法有两个代价，后两步演进各拆掉一个：

| 代价 | 从哪来 | 由哪一步拆掉 |
|---|---|---|
| 数据经过 driver | 对 worker 组的一次调用，参数由 driver 切分后发给各 rank，返回值收回 driver 再拼起来。生成、old logprob、ref logprob、更新每调一次，样本就在 driver 上进出一遍 | 第 3 节：样本离开 driver |
| 每次调用是一个同步点 | driver 发出一次调用，要等全组返回才发下一次；生成要等最长的那条回答 | 第 4 节：生成离开逐步驱动 |

Table: 单控制器的两个代价，以及由哪一步拆掉

同步执行时，长尾让所有人等最长的回答，这是同步语义带来的，单控制器和多控制器都一样；单控制器的问题在于这个等待落在 driver 的每一次调用上。

NVIDIA 的两代框架正好跨过 ① 到 ②：NeMo-Aligner（v0.7.0）的 PPO 是一个 actor 作业，每个 rank 跑同一份 `train_gpt_ppo_actor.py`，critic 与奖励模型作为 PyTriton 服务供它调用；2025 年 5 月起它不再维护，README 推荐改用以 Ray 为调度骨架的 NeMo RL，后者的设计文档写作 "single-process head controller"。

### 3. 数据面分离之一：样本离开 driver

拆掉第一个代价的做法是：样本存在 driver 之外，调用里只传键或引用，用的一方自己去取。

| 框架 | 调用里传什么 | 张量在哪 | 何时做到 |
|---|---|---|---|
| verl | `KVBatchMeta`：键与标签 | TransferQueue 的存储单元，读写走 ZMQ | v0.8.0 引入带 TransferQueue 的 sync trainer，v0.9.0 设为默认，v0.10.0 起是唯一的 trainer |
| slime | `ObjectRef` | `RolloutManager` 按数据并行切好后 `ray.put` 进 Ray 对象存储；v0.4.0 可用 `--rollout-data-transport straw` 改放共享文件系统 | v0.3.0 已是这样 |
| AReaL | `RTensor`：分片的元数据 | 产生它的 worker 上，用时经 HTTP 取 | v0.5.0 改为单控制器，v0.5.1 加入 `RTensor` |

Table: 样本离开 driver 的三种做法

**说明**：

- verl v0.8.0 的发布说明把这一步写作 "decouple control flow and data flow in the single controller"。driver 不再替 worker 转手模型的输入；它仍读回、写回算优势和指标要用的列，一步约 8 GB，样本随调用走则约 14 GB（都是估算）。逐个调用的字节账在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html#三张量不随调用走transferqueue)。
- AReaL 的顺序是先集中控制、紧接着拿掉数据：v0.5.0 引入单控制器，下一个版本就加了 `RTensor`；v1.0.0 的发布说明写明从原来的 SPMD 架构转到单控制器。
- NeMo RL v0.8.0 也带了一条 TransferQueue 通路（`nemo_rl/data_plane/`），`data_plane.enabled` 默认 `false`；打开后同步训练换成 `grpo_train_sync`，样本张量不再经过 driver。
- 这一步之后，模型的输入不再经过 driver；driver 读回的结果列仍随批大小增长，所以 verl 的 driver 不是完全不碰张量，只是不再替 worker 转手。

### 4. 数据面分离之二：生成离开逐步驱动

样本离开 driver 之后，driver 仍然一步一步发调用：发出生成、等这一批全部生成完、再发下一次。拆掉第二个代价的做法是把推理引擎做成常驻服务：driver 提交 prompt 即返回，样本完成一条就进一条缓冲，训练从缓冲里按组取；异步形态下生成一直在跑，driver 只管版本号和取样。

| 框架 | 生成怎样离开逐步驱动 |
|---|---|
| verl | v0.5.0 引入 AgentLoop 与基于 server 的异步 rollout，v0.7.0 起 rollout 默认是 server 模式；`sync`、`colocate_async`、`separate_async` 三种模式共用一份 `PPOTrainer._step_once`，等待挪到 `ReplayBuffer.sample` |
| AReaL | 默认就是异步：`RolloutController` 不断派发任务，派发时按版本落后量放行 |
| OpenRLHF | `PPOTrainerAsync`：生成与训练是两个 Ray actor（`GenerateSamplesActor`、`TrainingActor`），经 Ray 的 `Queue` 交接 |
| NeMo RL | `async_grpo_train`：轨迹收集器把轨迹放进 replay buffer（`nemo_rl/algorithms/async_utils/`），`max_trajectory_age_steps` 限制能用多旧的轨迹。v0.8.0 另有 beta 的 Single Controller（`examples/run_grpo_single_controller.py`），rollout 与训练两个循环同时跑，经 TransferQueue 交接 |
| slime | 仍用 `train.py`，把 `--rollout-function-path` 换成 `slime.rollout.fully_async_rollout.generate_rollout_fully_async`：后台 worker 跨步保持固定数量的在飞生成，driver 每步的 `generate` 只从完成队列里取够 `rollout_batch_size` 组 |

Table: 生成离开逐步驱动的几种做法

**说明**：

- 同步 trainer 用 server 模式，长尾仍然要等，只是等待从 driver 的一次阻塞调用挪到了 `ReplayBuffer.sample`。三种模式在哪里等，见[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html#五从一次调用到常驻服务rollout-的-server-模式)；异步带来的样本过期和修正，见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。
- 到这一步，driver 接近网络里常说的控制面：只做决定和调度，数据在 worker 之间直接流动。差别在于它仍是命令式、按步推进的：SDN、Kubernetes 的控制面下发一次期望状态，数据面就自己一直跑；RL 的 driver 每一步都要发出训练和权重同步，driver 停了训练就停了。

### 5. 主流框架走到了哪一步

| 框架 | 控制 | 一步几次调用 | 样本 | 权重 | 生成 |
|---|---|---|---|---|---|
| TRL v1.21.0 | 每个 rank（多控制器） | — | 集合通信：rank 0 收齐再广播 | 同进程或发给 vLLM server | 每步由训练循环发起 |
| verl v0.10.0 | driver | 每段一次 | 只传键 | worker 组之间直连 | server 模式；两种异步模式 |
| slime v0.4.0 | driver | 三次：生成、训练、同步权重 | 只传 `ObjectRef` | worker 组之间直连 | 同步，或 `fully_async_rollout` |
| AReaL v2.1.2 | driver | 每段一次，经 HTTP `/call` | 只传 `RTensor` | worker 组之间直连 | 默认异步 |
| OpenRLHF v0.12.0 | 一个 Ray actor | 按段：生成、前向、训练、同步权重 | 经过控制器 | NCCL 发到 vLLM，同卡时走 CUDA IPC | 同步，或 `PPOTrainerAsync` |
| NeMo RL v0.8.0 | driver | 按段 | 默认经过控制器，可选 TransferQueue | worker 组之间直连 | 同步，或 `async_grpo_train` |

Table: 主流框架在控制面与数据面分离上走到了哪一步

**说明**：

- **作业流写在哪**：verl 是 `PPOTrainer._step_once`，slime 是 `train.py` 的主循环，AReaL 是 `areal/trainer/rl_trainer.py` 的 `PPOTrainer.train`，OpenRLHF 是 `openrlhf/trainer/ppo_trainer.py` 里加了 `@ray.remote` 的 `PPOTrainer`，NeMo RL 是 `nemo_rl/algorithms/grpo.py` 的 `grpo_train`。
- **调用切多细**：slime 一步的主要调用是 `generate`、`train`、`update_weights` 三次，ref / old logprob、优势、更新都在 Megatron actor 的 `train` 里，ref 靠在同一个模型上换权重来算。控制器因此最薄，代价是换算法要改 actor。verl、AReaL 每段一次调用，换算法改控制器，和第 2 节说的分层一致。AReaL 的 `TrainController` 只把切好的 batch 发给每个 DP 组的首 rank。
- **共同方向**：除了 TRL 这类单机写法，各家都已是单控制器；verl、slime、AReaL 已把样本从 driver 上拿掉，OpenRLHF 的样本还经过控制器，NeMo RL 默认也是；生成的逐步驱动，verl、AReaL、slime、OpenRLHF、NeMo RL 都提供了异步的拆法。
- 权重同步、异步与后端绑定上的实现差别，见[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html#十对照slime-与-areal-在哪里分道)的对照一章。

## 四、本文小结

### 1. 要点回顾

**作业流**（与实现无关）：

- 在线 RL 的一步是**三个形态不同的作业加两次同步**：生成（serving，带宽受限，按序列数扩展）、打分（前向或外部服务）、训练（算力受限，按 token 数扩展）；样本进训练器、权重回推理引擎。它是唯一把 serving 作业放进训练循环的负载。
- **两道墙**：墙 ① 在 t2，严格 on-policy 下训练器要等这一步的样本全部生成并打完分；墙 ② 在 t3，推理引擎要等新权重训完并同步回来。共置、分离、异步付的都是这两道墙的钱，只是付在不同的地方。
- **一步里产生的东西**：同一批 token 上挂着三份 logprob（采样时的、重算的、参考模型的）；唯一按 token 数线性增长、又放不下的是 KV；两次同步的字节数，样本是 0.5–5 GB，权重是 32 GB，样本难在经过哪些进程，权重难在两边切法不同。
- **三个作业不能简单放在一起跑**：瓶颈不同（带宽对算力）、显存主体不同（KV 池对 $$16N$$ 训练状态）、并行配置不同（所以同步 ② 不是简单的拷贝）。
- RL 后训练是第一个同时需要训练器和推理引擎、两者之间每步交换一次数据与权重的负载。本系列不重讲任何一半的内部，只讲两半之间的两条线，以及两半各自要暴露的接口。

**编程模型**：

- **演进主线**：控制面与数据面逐步分离，分四个阶段：多控制器（每个 rank 既是控制面也是数据面）→ 单控制器（控制集中到 driver，样本仍随调用经过 driver）→ 样本离开 driver（调用里只传键或引用）→ 生成离开逐步驱动（推理服务常驻，样本进缓冲）。权重从单控制器起就在 worker 组之间直连。
- **多控制器**：预训练的写法（DeepSpeed-Chat、TRL `GRPOTrainer`）放进 RL 有三处问题：资源绑死、布局切换写进同一份代码、改流程要改每个 rank 的代码。单机、只训 actor 时它仍最简单。
- **单控制器**（HybridFlow）：作业流写在 driver 里，每个作业的分布式计算在各自的 worker 组里，资源池决定落在哪些卡上。换算法只改控制器，换并行配置只改 worker 组，换形态只改资源池映射。留下两个代价：数据经过 driver，每次调用是一个同步点。
- **两步分离**：verl 用 TransferQueue 让调用里只传键，slime 传 `ObjectRef`，AReaL 传 `RTensor`；server 模式与异步模式让生成不再由 driver 逐步驱动。OpenRLHF 的样本还经过控制器，NeMo RL 默认也是。

### 2. verl 源码位置

| 内容 | 位置 |
|---|---|
| `@register`、分发与收集模式 | `verl/single_controller/base/decorator.py` |
| worker 组的句柄、组方法的绑定 | `verl/single_controller/base/worker_group.py` |
| 资源池、Ray 上的 worker 组、角色合并 | `verl/single_controller/ray/base.py`（`RayResourcePool`、`RayWorkerGroup`、`create_colocated_worker_cls`） |
| 入口与 driver | `verl/trainer/main_ppo.py` 的 `TaskRunnerV1` |
| 主循环 | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer.fit` |
| 一步的控制流 | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer._step_once` |

Table: 编程模型在 verl v0.10.0 里的位置

### 3. 本篇涉及的算法侧结论

本篇只用了[《后训练》](/post-training-from-sft-to-verifiable-rewards.html)的三个结论：GRPO 一步的采样结构（$$B$$、$$G$$、组内归一化）、需要参考模型与旧策略的对数概率、$$\mu = 1$$ 是常见配方。方法本身（目标函数、优势、clip、KL 估计）见那个系列的[《在线 RL》](/online-rl-ppo-grpo-and-the-rlhf-trio.html)、[《推理模型与可验证奖励》](/reasoning-models-and-verifiable-rewards.html)与[《Agent 与工具调用的 RL》](/agentic-rl-tool-use-environments-and-trajectories.html)。

### 4. 下一篇

两次同步里，样本这一次字节数小，却正好撞上单控制器的第一个代价：8192 条回答散在 64 个推理实例上，要交到训练器的各个 rank 手里，中间隔着一个控制器，还要经过两到三次前向，每次往样本上添一列：

> **8B 推理场景的一步里，8192 条回答、6700 万个 token 的样本，从 64 个推理实例到训练器的各个 rank，要经过哪些进程？控制器上流过多少字节？**

下一篇：[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。

**实践建议**：读 `verl/single_controller/` 下的 `base/decorator.py`、`base/worker_group.py`、`ray/base.py`，找出 `update_actor`、`compute_log_prob`、`update_weights` 各用的是哪种分发模式；再对照 `PPOTrainer._step_once`，看控制器一步里对 worker 组发了几次调用。

## 五、自测

1. 严格 on-policy 的一步里有哪两道墙？各在哪个时刻、谁在等什么？

   <details markdown="1"><summary>答案</summary>

   墙 ① 在 t2（同步 ①）：训练器从 t0 空到 t2，要等这一步的样本全部生成（等最后一条回答）并打完分。墙 ② 在 t3（同步 ②）：推理引擎从 t1 空到下一步的 t0，要等新权重训完并同步回来。

   </details>

2. 一步里同一批 token 上挂着哪几份 logprob？各由谁算出、用在哪？

   <details markdown="1"><summary>答案</summary>

   三份：推理引擎采样时顺手得到的 $$\log \pi_{old}$$；训练器重算的 $$\log \pi_{old}$$（多数框架默认重算，为的是训推不一致）；参考模型前向得到的 $$\log \pi_{ref}$$，用于 KL 项。前两份用于重要性比。PPO 还要再加一份价值估计。

   </details>

3. 生成和训练为什么不能简单地放在同一组卡上同时跑？说出三个原因。

   <details markdown="1"><summary>答案</summary>

   瓶颈不同：decode 吃 HBM 带宽，训练吃算力，同一张卡同一时刻只能被一种用法用满。显存主体不同：生成要尽量大的 KV 池，训练要放下 $$16N$$ 的训练状态和激活，两者争同一块显存。并行配置不同：推理引擎的 TP / EP 按延迟与显存定，训练器的按训练状态与通信定，两边权重的分片布局不一样。

   </details>

4. PPO 的一步比 GRPO 多了什么？GRPO 省掉的是哪一块？

   <details markdown="1"><summary>答案</summary>

   PPO 多一个与策略同规模的价值模型：rollout 后对全部 token 做一次价值前向，训练时它也要前向加反向，显存里多一整套 $$16N$$ 训练状态。GRPO 用组内平均代替价值网络，省掉的就是这一块。

   </details>

5. 两次同步各搬什么？为什么说它们「各有各的难处」？

   <details markdown="1"><summary>答案</summary>

   同步 ① 搬样本：token id、推理侧 logprob、reward、长度与结束原因，8B 推理场景最少约 0.5 GB、verl 实际存 3.3–5.0 GB，字节数小，难在它经过哪些进程、控制器上流过多少，而且严格 on-policy 下训练器要等最后一条。同步 ② 搬新权重：verl 的 FSDP 训练侧默认 fp32，$$4N$$ 字节（Megatron 训练侧 bf16 是 $$2N$$，量化成 FP8 再发是 $$N$$），要从训练器的分片布局映射到推理引擎的分片布局，可能还要量化。

   </details>

6. 单控制器的写法里，换一种 RL 算法（PPO 换成 GRPO）和换一种并行配置（训练器 TP 从 1 改成 2）各改哪一层？

   <details markdown="1"><summary>答案</summary>

   换算法只改控制器里的作业流（哪几步、什么顺序）；换并行配置只改对应 worker 组内部，控制器对组的调用不变。多控制器写法下两者都要改同一份带 rank 判断的 SPMD 代码。

   </details>

7. 共置和分离在编程模型的哪一层有区别？

   <details markdown="1"><summary>答案</summary>

   资源池这一层。共置是几个角色映射到同一个资源池（verl 里训练进程与推理引擎是同一张卡上的两个进程，轮流用显存）；分离是给 rollout 单开一个池。控制器里的算法流程、worker 组内部的分布式计算都不变。

   </details>

8. verl、slime、AReaL、OpenRLHF、NeMo RL 在控制面与数据面分离上各走到了哪一步？

   <details markdown="1"><summary>答案</summary>

   控制都已集中到一个进程（OpenRLHF 是一个 Ray actor，其余是 driver）。样本：verl 只传键（TransferQueue），slime 只传 `ObjectRef`，AReaL 只传 `RTensor`；OpenRLHF 的样本仍经过控制器，NeMo RL 默认也是，可选 TransferQueue。权重都在 worker 组之间直连。生成：verl（server 模式加两种异步模式）、AReaL（默认异步）、OpenRLHF（`PPOTrainerAsync`）、NeMo RL（`async_grpo_train`）、slime（`fully_async_rollout`）都能让生成离开逐步驱动。

   </details>

9. DeepSpeed-Chat 这样的多控制器写法放到 RL 里有哪三处问题？单控制器 + worker 组各在哪一层解决？

   <details markdown="1"><summary>答案</summary>

   资源绑死：所有角色在同一组进程、同样的卡上，不能给生成单开卡。由资源池解决，每个 worker 组落在哪些卡上单独决定。布局切换写进同一份代码：生成和训练的并行布局不同，搬权重的通信和算法混在一份脚本里。由 worker 组解决，每组用自己的布局，只在同步权重时换布局。改流程要改每个 rank 的代码：加角色、换算法都动那份带 rank 判断的 SPMD 代码。由控制器解决，只改 driver 里的作业流。

   </details>

[^q0]: 三个作业加两次同步，按时间是：t0 推理引擎持有 $$\theta_t$$，先 prefill 再 decode，直到最后一条回答结束；t1 样本交给打分（规则 / 验证器几乎不占时间，代码沙箱几十秒到几分钟，奖励模型是一次前向）；t2 样本与 reward 交给训练器（同步 ①），做参考前向、旧策略前向、优势和更新；t3 新权重发回推理引擎（同步 ②）。两道墙：t2 之前训练器无事可做，t3 之前推理引擎无事可做。详见[第二章第 3 节](#3-一步的时间线与两道墙)。
[^q1]: 十样东西。只活一步的：prompt、回答 token、推理侧与重算的 $$\log \pi_{old}$$、$$\log \pi_{ref}$$、reward 与 advantage、新权重；活得更短的：在飞序列的 KV（一条写完即释放）、梯度（更新完即释放）；活整个作业的只有优化器状态。8B 推理场景下回答 token 几百 MB、每份 logprob 约 270 MB、新权重按 fp32 发是 32 GB，全部序列的 KV 约 9.33 TB，64 张卡总共 5.12 TB，放不下，所以必须分波。详见[第二章第 2 节](#2-一步里产生的东西谁产生谁消费活多久)。
[^q2]: 三点不同。瓶颈：decode 受 HBM 带宽限制，训练受算力限制；显存主体：生成要尽量大的 KV 池，训练要放下 $$16N$$ 训练状态与激活；并行配置：推理引擎与训练器的分片布局不一样，所以同步 ② 不是简单的拷贝。共置、分离、异步是三种不同的应对。详见[第二章第 6 节](#6-三个作业为什么互斥)。
[^q3]: 按演进看分四个阶段。多控制器：每个 rank 跑同一份脚本，既是控制面也是数据面，放进 RL 有资源绑死、布局切换写进同一份代码、改流程要改每个 rank 的代码三处问题。单控制器（HybridFlow）：作业流集中到 driver，worker 组内部仍是 SPMD，资源池决定落卡；代价是数据经过 driver、每次调用是一个同步点。之后两步把数据面分出去：样本离开 driver（verl 的 TransferQueue、slime 的 `ObjectRef`、AReaL 的 `RTensor`），生成离开逐步驱动（server 模式与异步）。详见[第三章](#三编程模型从多控制器到控制面与数据面分离)。
