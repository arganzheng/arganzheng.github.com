---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（01）：一步 RL 的结构——作业流与编程模型"
subtitle: "Anatomy of an RL Step: Job Flow and Programming Model"
tags: [RL, verl, vLLM, GRPO, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-06
---

在线 RL 后训练（PPO、GRPO 及其一族）的一步要做三件事：用当前策略生成回答，给回答打分，用打过分的回答更新策略。放到系统里，这是**三个形态不同的作业加两次同步**——生成是 serving 作业、打分是一次或几次前向（或一个外部服务）、训练是常规的分布式训练步；两次同步是样本从推理引擎进训练器、新权重从训练器回推理引擎。本系列后面每一篇讨论的，都是这五样东西中的某一样，或者它们怎样放到同一组 GPU 上。

![一步 RL 的三个作业与两次同步：推理引擎、打分组件、训练器各自的组件和显存](/img/in-post/rl-step-anatomy-three-jobs.svg)

**说明**：

- 三张卡片是三个作业：白底框是逻辑组件，蓝底块是显存里的东西，右边是字节数（$$N$$ 是参数量）。
- 生成是推理引擎：显存里是一份权重副本（$$2N$$）和尽可能大的 KV 池，受 HBM 带宽限制。
- 训练是训练器：显存里是 $$16N$$ 的训练状态和 $$2N$$ 的参考模型，受算力限制。
- 同步 ①：token id 与采样时的 $$\log \pi_{old}$$（每个 token 的对数概率，[第一章第 2 节](#2-符号与三份-logprob)解释）来自推理引擎，reward 来自打分，合计几百 MB 到几 GB。
- 同步 ②：训练器的 bf16 参数覆写推理引擎的权重副本，$$2N$$ 字节。

这一篇分两部分。**作业流**与实现无关：三个作业与两次同步各在什么时候发生、谁等谁，一步里产生哪些东西、各活多久，三个作业对 GPU 的用法为什么互斥。**编程模型**是把作业流写成程序的方式，以 verl 为例：由谁指挥三个作业，每个作业的分布式计算在哪里跑、落在哪些卡上。每一段要多少 FLOP、字节和秒，在[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)里算。源码引用以 verl v0.9.0 为准。

本篇的核心问题：

> **一步 GRPO 里有哪几个作业、各在什么时候跑、谁等谁？[^q0] 一步里产生了哪些东西，谁产生、谁消费、活多久？[^q1] 生成和训练为什么不能简单地放在同一组卡上一起跑？[^q2] 这一步写成程序时由谁指挥三个作业，这样写有什么代价？[^q3]**

## 一、总览

### 1. 作业流与编程模型怎么分

| 部分 | 讲什么 | 与实现的关系 |
|---|---|---|
| 作业流 | 一步里有哪几个作业、各做什么、按什么顺序跑、谁等谁，作业之间交接什么（两次同步） | 无关。由算法和硬件决定，换一个框架也是这三个作业、两次同步 |
| 编程模型 | 作业流写成程序时，流程写在哪个进程里，每个作业的分布式计算在哪里跑、落在哪些卡上 | 是框架的选择。本文以 verl 为主讲单控制器 + worker 组（HybridFlow），再对照 slime、AReaL、OpenRLHF 的写法 |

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
| $$\pi_{ref}$$ | 参考模型，通常是 RL 开始前的 SFT 模型，整个训练中不更新 | ref worker 的一次前向 | KL 项，防止策略离参考模型太远 |

Table: 一步里用到的三份权重与各自的 logprob

**说明**：

- 采样时记下的和训练器重算的都是 $$\log \pi_{old}$$，理论上相等。实际上推理引擎和训练器的 kernel、数值精度不同，两份会有偏差，所以多数框架默认重算一份（[《负载画像》第二章第 4 节](/rl-step-ledger-flops-bytes-seconds.html#4-旧策略要不要重算)）。
- 目标函数、重要性比与 KL 估计的推导见[《在线 RL》](/online-rl-ppo-grpo-and-the-rlhf-trio.html)。

### 3. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 作业流：三个作业与两次同步 | 一步里有哪几个作业、产生哪些东西；各在什么时候发生、谁等谁；为什么它们对 GPU 的用法互斥；两次同步搬什么 |
| 三 | 编程模型：单控制器与 worker 组 | 多控制器（预训练的写法）放进 RL 有哪三处问题；单控制器 + worker 组怎样分层解决，代价是什么；slime、AReaL、OpenRLHF 在哪里写法不同 |
| 四 | 小结 | 要点、源码位置、算法侧结论、下一篇 |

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
| 回答 token | 推理引擎的采样器 | 打分、三个前向、训练 | 一步 | 8192 条 × 8K = 6700 万个 token id，几百 MB |
| 在飞序列的 KV | 推理引擎的块管理器 | 下一个 decode 步 | 一条序列写完即释放 | 每条约 1 GiB，全部 8192 条需 8 TiB——**所以必须分波** |
| 采样时的 $$\log \pi_{old}$$ | 推理引擎（算 logits 时顺手得到） | 重要性比 | 一步 | 每 token 4 字节，约 270 MB |
| 重算的 $$\log \pi_{old}$$ | 训练器的一次前向 | 重要性比 | 一步 | 同上，但多花一次 $$2N$$ 的前向 |
| 参考模型的 $$\log \pi_{ref}$$ | ref worker 的一次前向 | KL 项 | 一步 | 同上 |
| reward 与 advantage | 奖励服务或验证器，再做组内归一 | 损失 | 一步 | 每条序列一个数，8192 个 float |
| 梯度 | 训练器的反向 | 优化器更新 | 一步内，更新完即释放 | $$2N = 16$$ GB，按 DP 切后每卡 0.25 GB |
| 优化器状态（fp32 主参数 + Adam 两个动量） | 训练器，第一步创建 | 每步的更新 | **整个作业** | $$12N = 96$$ GB，64 卡均分后每卡 1.5 GB |
| 新权重（同步 ②） | 训练器的优化器更新 | 推理引擎 | 一步，下一步被覆写 | $$2N = 16$$ GB |

Table: 一步 RL 里产生的十样东西：谁产生、谁消费、活多久、8B 推理场景下多大

从表里读出的三点，后面各有一到两篇展开：

1. **同一批 token 上挂着三份 logprob**（采样时的、重算的、参考模型的），PPO 还要再加一份价值估计。RL 比 SFT 多出来的前向次数与显存，一多半就在这几行上——而这几份数之间的差值，正是[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)要盯的信号。
2. **唯一按 token 数线性增长、又放不下的是 KV**：8 TiB 对 64 张 H100 的 5 TB 总显存，差一个数量级还多。所以「分几波」不是调优选项而是前提，[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)讨论的也正是这块显存归谁。
3. **两次同步的字节数差一个数量级，各有各的难处**：样本（几百 MB）字节数小，要讲清的是它经过哪些进程、控制器上流过多少，在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)；新权重（16 GB）字节数大十倍，真正难的是两边切法不同，[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)用一整篇讲它。

### 3. 一步的时间线与两道墙

以 GRPO 为例（PPO 只多一个价值模型，第 5 节说），严格 on-policy 的一步按时间展开：

![GRPO 严格 on-policy 的一步](/img/in-post/rl-step-anatomy-grpo-step-timeline.svg)

**说明**：

- **t0**：推理引擎持有第 t 步的权重 $$\theta_t$$。先 prefill，B 个 prompt 各一次（前缀缓存：同一 prompt 的 G 条回答共享）；再 decode，S = B·G 条序列并发生成，连续批处理，完成一条补一条，直到最后一条回答结束（长尾）。
- **t1**：样本（token id、推理引擎算的 $$\log \pi_{old}$$、结束原因）交给打分。规则 / 验证器在 CPU 上，几乎不占时间；代码沙箱几十秒到几分钟（[《Agentic rollout》](/agentic-rollout-multi-turn-tools-sandboxes-and-environment-services.html)）；奖励模型是一次 prefill 形态的前向（若有）。
- **t2**：样本 + reward 交给训练器（同步 ①）。参考模型前向算 $$\log \pi_{ref}$$（KL 项）；旧策略前向重算 $$\log \pi_{old}$$（多数框架默认重算，原因见[《负载画像》第二章第 4 节](/rl-step-ledger-flops-bytes-seconds.html#4-旧策略要不要重算)）；组内归一化得优势 A，按 mini-batch 做 μ 轮前向 + 反向 + 优化器步。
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
| 参考、旧策略前向 | 训练器 | 整条序列一次前向 | 算力 | 参考权重 2N + 激活（不留） |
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

**同步 ①**（样本进训练器）：每条序列的 token id（8K token × 4 字节 = 32 KB）、推理引擎的 $$\log \pi_{old}$$（若不重算，8K × 4 字节）、reward、长度与结束原因。8192 条序列共几百 MB——**小到可以忽略**，但它是控制流的同步点：严格 on-policy 下训练器要等最后一条。这些字节经过哪些进程、控制器上流过多少，在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)里讲。

**同步 ②**（权重回推理引擎）：$$2N$$ 字节（FP8 推理则 $$N$$），要从训练器的分片布局映射到推理引擎的分片布局、可能要量化、要在不打断生成的前提下加载。它的字节数不大，但机制复杂——[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)整篇讨论。

### 8. RL 与预训练、推理服务的分工

用架构视图说：预训练只有右半（训练器），推理服务只有左半（推理引擎），两条主线在[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)与[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)里各自讲完。RL 后训练是第一个**同时需要两半、并且两半之间有每步一次的数据与权重交换**的负载。本系列不重讲任何一半的内部，只讲它们之间的两条线：样本怎样过去（[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)）、权重怎样回来（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）——以及为了这两条线，两半各自要暴露什么接口（推理引擎的批量生成、让渡显存、加载权重；训练器的按并行配置跑一步、导出分片权重）。

## 三、编程模型：单控制器与 worker 组

### 1. 多控制器：预训练的写法放进 RL

预训练用的是**多控制器**（multi-controller，也叫 SPMD）写法：`torchrun` 在每张卡上起一个进程，每个进程跑同一份脚本，靠 rank 判断自己负责哪一片，进程之间用集合通信交换数据，没有哪个进程指挥别人。把 RL 的一步照这个写法搬过来，就是 DeepSpeed-Chat（2023）的做法。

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

多控制器并没有退出。TRL v1.10.0 的 `GRPOTrainer` 仍是这种写法：经 accelerate 每卡一个进程，默认 `vllm_mode="colocate"`，vLLM 就在训练进程里；`"server"` 模式下，rank 0 用 `gather_object` 收齐各 rank 的 prompt，请求独立的 vLLM server，再用 `broadcast_object_list` 把结果发回各 rank（`trl/generation/vllm_generation.py`）。单机几张卡、只训练 actor 一个模型时，这种写法没有中心进程，启动最简单。DeepSpeed-Chat 的 RLHF 代码在 2025 年 7 月以后没有再更新。

### 2. 单控制器 + 组内多控制器：HybridFlow 的三层

HybridFlow（Sheng 等 2024，verl 的论文）把一步拆成两层：**作业流写在一个单控制器里**（single-controller，一个 driver 进程持有「先生成、再打分、再算优势、再更新」），**每个作业的分布式计算留在各自的 worker 组里**。组内仍是多控制器 SPMD，跑 FSDP / Megatron 或推理引擎。论文名里的 hybrid 指的就是这两种控制方式的组合：控制流集中，计算分布。上面三处问题各落到一层：

| 问题 | 在哪一层解决 |
|---|---|
| 资源绑死 | 资源池：每个 worker 组落在哪些卡上单独决定，共置是同一个池，分离是两个池 |
| 布局切换 | worker 组：每组用自己的并行布局，两组之间只在同步权重时换布局，见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 改流程 | 控制器：加角色、换算法只改 driver 里的作业流，worker 组不动 |

Table: 多控制器的三处问题在混合写法里由哪一层解决

专门做大规模 RL 后训练的框架基本都是这种写法：verl、OpenRLHF、NeMo RL（v0.7.0 的设计文档写作 "single-process head controller"）、slime、AReaL。它们之间的差别见第 5 节。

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

- **控制器**只写算法：`generate → reward → old_log_prob → ref_log_prob → advantage → update_actor → update_weights`，每一步是对某个 worker 组的一次调用。verl v0.9 的 v1 trainer 里就是 `PPOTrainer._step_once()` 这十来行，三种 trainer 模式**共享这一份**。
- **worker 组**（`RayWorkerGroup`）是一组 Ray actor，每个 actor 是一个 GPU 进程；组内按 SPMD 跑 FSDP / Megatron 或推理引擎。控制器对组的一次调用被 `@register(dispatch_mode=...)` 装饰器展开：`ONE_TO_ALL` 把同一份参数广播给全组（比如"更新权重"），`DP_COMPUTE` 把一个 batch 按数据并行切给各 rank 再收回来（比如"算这批的 logprob"），`RANK_ZERO` 只发给一个 rank。算法代码不知道组里有几张卡、什么并行。
- **资源池**（`RayResourcePool`，底下是 Ray placement group）决定 worker 组落在哪些 GPU 上。**共置**就是几个角色映射到同一个资源池——verl 用 `create_colocated_worker_cls` 把 actor、rollout、ref 合成一个 worker 类放进同一组进程；**分离**就是给 rollout 单开一个池。三种形态的差别全部在这一层，[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)从这里接着讲。

### 3. 角色与组的映射

verl 里的角色（`Role`）与它们默认落在哪个组：

| 角色 | 做什么 | 默认组 | 共置 / 分离 |
|---|---|---|---|
| ActorRolloutRef | actor 训练 + rollout 引擎 + ref | 同一个 hybrid worker | 共置：三者一组进程 |
| Critic | 价值模型（PPO） | 独立 worker 组 | 与 actor 同池 |
| RewardModel | 奖励模型（若有） | 独立池或共置 | separate_async 下必须独立池 |
| Rollout（standalone） | 分离形态的推理实例 | 独立池，rollout.nnodes 指定 | 分离 / 异步 |

Table: verl 的角色与默认所在的组

`ActorRolloutRef` 是共置形态的具体形状：**一个进程里既有 FSDP 的 actor、又有 vLLM 引擎、还有 ref 模型**，三者轮流占显存，[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)讲这一块显存怎么换手。分离形态多出的是独立池上的 standalone rollout 实例，通过 checkpoint engine 跨机接收权重，这是[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的内容。

### 4. 单控制器的两个代价

算法流程集中写在一个进程里，换来的是换算法、换形态互不干扰；付出的是控制器成了每次调用的必经之处。

| 代价 | 从哪来 | 在哪里处理 |
|---|---|---|
| 数据经过控制器 | 对 worker 组的一次调用，参数由控制器切分后发给各 rank，返回值收回控制器再拼起来。样本如果作为参数和返回值，生成、old logprob、ref logprob、更新每调一次就在控制器上进出一遍 | [《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)的 TransferQueue 与 ReplayBuffer：样本多大、存在哪、怎么取 |
| 每次调用是一个同步点 | 控制器发出一次调用，要等全组返回才发下一次 | [《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html#五从一次调用到常驻服务rollout-的-server-模式)的 server 模式 |

Table: 单控制器的两个代价，以及在哪里处理

### 5. 单控制器框架之间的差别：slime、AReaL、OpenRLHF

这三个框架写一步 RL 也是单控制器 + worker 组：一个进程握着作业流，训练和推理各是一组 GPU 进程，组内 SPMD。AReaL 还保留着多控制器的写法（经 `torchrun` 起进程，每张卡跑整份训练脚本），文档把它标为 legacy，推荐的是单控制器。四家的分歧在三处：控制器一步对 worker 组发几次调用，样本怎么到训练组，生成的逻辑在哪个进程里跑。

|  | verl v0.9.0 | slime v0.3.0 | AReaL v2.1.0 | OpenRLHF v0.11.0 |
|---|---|---|---|---|
| 作业流写在哪 | driver 进程 | driver 进程 | driver 进程 | 一个 Ray actor |
| 一步几次调用 | 每段一次 | 三次：生成、训练、同步权重 | 每段一次 | 按段：生成、前向、训练、同步权重 |
| 调用怎么分到组里 | `@register` 分发 | 对组里每个 actor 调同一方法 | 按 DP 切，经 HTTP `/call` | 先切，再 `ray.put` |
| 样本怎么到训练组 | TransferQueue，只传键 | `ray.put`，只传 `ObjectRef` | `RTensor`，用时经 HTTP 取 | 经过控制器 |
| 生成逻辑在哪跑 | agent loop worker | `RolloutManager` 的 rollout 函数 | rollout worker | 控制器里 |
| 进程由谁起 | Ray | Ray | 本机进程 / Ray / Slurm | Ray |

Table: 四个框架怎么写一步 RL

**说明**：

- **作业流的位置**：verl 是 `PPOTrainer._step_once`，slime 是 `train.py` 的主循环，AReaL 是 `areal/trainer/rl_trainer.py` 的 `PPOTrainer.train`，OpenRLHF 是 `openrlhf/trainer/ppo_trainer.py` 里加了 `@ray.remote` 的 `PPOTrainer`。
- **调用切多细**：slime 一步只有 `generate`、`train`、`update_weights` 三次调用，ref / old logprob、优势、更新都在 Megatron actor 的 `train` 里，ref 靠在同一个模型上换权重来算。控制器因此最薄，代价是换算法要改 actor。AReaL 每段一次：`prepare_batch`（生成 + 打分）、`compute_logp`、`compute_advantages`、`ppo_update`、`update_weights`，由 `TrainController` 只发给每个 DP 组的首 rank。verl 和 AReaL 换算法改控制器，和第 2 节说的分层一致。
- **样本怎么到训练组**对应[第 4 节](#4-单控制器的两个代价)的第一个代价。四家里只有 OpenRLHF 让样本经过控制器：各组前向的结果 `ray.get` 回控制器，组成 experience 后再切开发出；verl（v1）、slime、AReaL 都让样本留在产生它的进程里，控制器只拿引用（键、`ObjectRef`、`RTensor`），用的一方自己去取。
- **生成逻辑**：verl 的 agent loop worker 请求 vLLM / SGLang 推理服务；slime 的 rollout 函数可用 `--rollout-function-path` 换，请求 SGLang router；AReaL 在 rollout worker 上跑 `RolloutWorkflow.arun_episode`，`RolloutController` 派发时按版本落后量放行；OpenRLHF 由控制器里的 `SamplesGenerator` 请求 vLLM 引擎。
- 权重同步、异步与后端绑定上的分歧，见[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html#十对照slime-与-areal-在哪里分道)的对照一章。

## 四、本文小结

### 1. 要点回顾

**作业流**（与实现无关）：

- 在线 RL 的一步是**三个形态不同的作业加两次同步**：生成（serving，带宽受限，按序列数扩展）、打分（前向或外部服务）、训练（算力受限，按 token 数扩展）；样本进训练器、权重回推理引擎。它是唯一把 serving 作业放进训练循环的负载。
- **两道墙**：墙 ① 在 t2，严格 on-policy 下训练器要等这一步的样本全部生成并打完分；墙 ② 在 t3，推理引擎要等新权重训完并同步回来。共置、分离、异步付的都是这两道墙的钱，只是付在不同的地方。
- **一步里产生的东西**：同一批 token 上挂着三份 logprob（采样时的、重算的、参考模型的）；唯一按 token 数线性增长、又放不下的是 KV；两次同步的字节数差一个数量级，样本难在经过哪些进程，权重难在两边切法不同。
- **三个作业不能简单放在一起跑**：瓶颈不同（带宽对算力）、显存主体不同（KV 池对 $$16N$$ 训练状态）、并行配置不同（所以同步 ② 不是简单的拷贝）。
- RL 后训练是第一个同时需要训练器和推理引擎、两者之间每步交换一次数据与权重的负载。本系列不重讲任何一半的内部，只讲两半之间的两条线，以及两半各自要暴露的接口。

**编程模型**：

- **从多控制器到混合写法**：预训练的多控制器写法（每卡跑同一份脚本，DeepSpeed-Chat、TRL `GRPOTrainer`）放进 RL 有三处问题：资源绑死、布局切换写进同一份代码、改流程要改每个 rank 的代码。大规模 RL 框架改用单控制器管作业流、组内保留多控制器跑计算。
- **两层**：单控制器 + worker 组（HybridFlow）把一步分成两层：作业流写在一个 driver 进程里，每个作业的分布式计算在各自的 worker 组里，资源池决定 worker 组落在哪些卡上。换算法只改上层，换并行配置只改下层，换形态只改 worker 组到资源池的映射。
- **两个代价**：每次调用的参数和返回值经过控制器，每次调用是一个同步点。
- **其他框架**：slime、AReaL、OpenRLHF 也是单控制器 + worker 组。分歧在调用切多细（slime 一步三次调用，verl、AReaL 每段一次）、样本怎么到训练组（只有 OpenRLHF 让样本经过控制器，其余三家只传引用）、生成逻辑在哪个进程里跑。

### 2. verl 源码位置

| 内容 | 位置 |
|---|---|
| `@register`、分发与收集模式 | `verl/single_controller/base/decorator.py` |
| worker 组的句柄、组方法的绑定 | `verl/single_controller/base/worker_group.py` |
| 资源池、Ray 上的 worker 组、角色合并 | `verl/single_controller/ray/base.py`（`RayResourcePool`、`RayWorkerGroup`、`create_colocated_worker_cls`） |
| 一步的控制流 | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer._step_once` |

Table: 编程模型在 verl v0.9.0 里的位置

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

   同步 ① 搬样本：token id、推理侧 logprob、reward、长度与结束原因，8B 推理场景几百 MB，字节数小，难在它经过哪些进程、控制器上流过多少，而且严格 on-policy 下训练器要等最后一条。同步 ② 搬新权重：$$2N$$ 字节（FP8 推理则 $$N$$），要从训练器的分片布局映射到推理引擎的分片布局，可能还要量化。

   </details>

6. 单控制器的写法里，换一种 RL 算法（PPO 换成 GRPO）和换一种并行配置（训练器 TP 从 1 改成 2）各改哪一层？

   <details markdown="1"><summary>答案</summary>

   换算法只改控制器里的作业流（哪几步、什么顺序）；换并行配置只改对应 worker 组内部，控制器对组的调用不变。多控制器写法下两者都要改同一份带 rank 判断的 SPMD 代码。

   </details>

7. 共置和分离在编程模型的哪一层有区别？

   <details markdown="1"><summary>答案</summary>

   资源池这一层。共置是几个角色映射到同一个资源池（verl 用 `create_colocated_worker_cls` 把 actor、rollout、ref 合成一个 worker 类，放进同一组进程）；分离是给 rollout 单开一个池。控制器里的算法流程、worker 组内部的分布式计算都不变。

   </details>

8. slime、AReaL、OpenRLHF 的编程模型和 verl 一样吗？不同在哪？

   <details markdown="1"><summary>答案</summary>

   都是单控制器 + worker 组：一个进程握着作业流，训练和推理各是一组 GPU 进程。不同在三处：一步发几次调用（slime 只有 `generate`、`train`、`update_weights` 三次，verl、AReaL 每段一次）；样本怎么到训练组（OpenRLHF 经过控制器，verl v1、slime、AReaL 只传引用）；生成逻辑在哪跑（verl 在 agent loop worker，slime 在 `RolloutManager`，AReaL 在 rollout worker，OpenRLHF 在控制器里）。

   </details>

9. DeepSpeed-Chat 这样的多控制器写法放到 RL 里有哪三处问题？单控制器 + worker 组各在哪一层解决？

   <details markdown="1"><summary>答案</summary>

   资源绑死：所有角色在同一组进程、同样的卡上，不能给生成单开卡。由资源池解决，每个 worker 组落在哪些卡上单独决定。布局切换写进同一份代码：生成和训练的并行布局不同，搬权重的通信和算法混在一份脚本里。由 worker 组解决，每组用自己的布局，只在同步权重时换布局。改流程要改每个 rank 的代码：加角色、换算法都动那份带 rank 判断的 SPMD 代码。由控制器解决，只改 driver 里的作业流。

   </details>

[^q0]: 三个作业加两次同步，按时间是：t0 推理引擎持有 $$\theta_t$$，先 prefill 再 decode，直到最后一条回答结束；t1 样本交给打分（规则 / 验证器几乎不占时间，代码沙箱几十秒到几分钟，奖励模型是一次前向）；t2 样本与 reward 交给训练器（同步 ①），做参考前向、旧策略前向、优势和更新；t3 新权重发回推理引擎（同步 ②）。两道墙：t2 之前训练器无事可做，t3 之前推理引擎无事可做。详见[第二章第 3 节](#3-一步的时间线与两道墙)。
[^q1]: 十样东西。只活一步的：prompt、回答 token、推理侧与重算的 $$\log \pi_{old}$$、$$\log \pi_{ref}$$、reward 与 advantage、新权重；活得更短的：在飞序列的 KV（一条写完即释放）、梯度（更新完即释放）；活整个作业的只有优化器状态。8B 推理场景下回答 token 几百 MB、每份 logprob 约 270 MB、新权重 16 GB，全部序列的 KV 约 8 TiB，放不下，所以必须分波。详见[第二章第 2 节](#2-一步里产生的东西谁产生谁消费活多久)。
[^q2]: 三点不同。瓶颈：decode 受 HBM 带宽限制，训练受算力限制；显存主体：生成要尽量大的 KV 池，训练要放下 $$16N$$ 训练状态与激活；并行配置：推理引擎与训练器的分片布局不一样，所以同步 ② 不是简单的拷贝。共置、分离、异步是三种不同的应对。详见[第二章第 6 节](#6-三个作业为什么互斥)。
[^q3]: 单控制器加 worker 组（HybridFlow）。一个 driver 进程写算法流程，每一步是对某个 worker 组的一次调用；worker 组内部按 SPMD 跑分布式计算；资源池决定 worker 组落在哪些卡上，共置和分离的差别只在这一层。代价有两个：每次调用的参数和返回值经过控制器，每次调用是一个同步点。详见[第三章](#三编程模型单控制器与-worker-组)。
