---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（08）：异步与 off-policy——把同步的墙拆掉之后要补什么"
subtitle: "Asynchrony and Off-Policy: What You Owe After Tearing Down the Synchronization Wall"
tags: [RL, verl, AReaL, GRPO, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文以 verl v0.10.0（2026-12-02）为准。异步训练只剩内置的 `colocate_async` / `separate_async` 两种模式，meituan 的 `fully_async` 移到了 verl-recipe，仍跑在 v0.9.1 的旧 trainer 上；异步 checkpoint 会连样本缓冲一起存；指标里新增了逐 token 的 logprob 差。

<style>
.post-container .table-responsive .async-rl-table th,
.post-container .table-responsive .async-rl-table td { white-space: normal; overflow-wrap: anywhere; }
.post-container .table-tools-anchor:has(> .async-rl-table) > .table-tools {
  position: static; width: max-content; margin: 0 0 16px auto; opacity: 1;
}
</style>

[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的结论是异步把长尾吞掉、把一步的墙钟从 12 分钟压到 5 分钟。代价是"样本过期"，它其实是三处不同的偏离：进入训练的样本不再来自当前策略，而偏离的机制、量它要记的东西、修正它要多算的东西各不相同。

第一个是 **staleness**：训练用第 $$t$$ 步的权重更新，样本由第 $$t - k$$ 步的权重生成，重要性比 $$\pi_\theta / \pi_{old}$$ 偏离 1，PPO 的 clip 开始大量触发；更隐蔽的是，**过期程度与回答长度相关**——长回答生成得慢、更容易过期——所以"丢弃过期样本"这个看似中性的策略会系统性地丢掉长回答，改变训练数据的长度分布。第二个是**训推不一致**：推理引擎（vLLM，可能 FP8，FlashInfer 的 attention，TP 的 all-reduce 顺序）算出的 $$\log \pi$$ 与训练器（FSDP，bf16，FlashAttention）算出的**本来就不同**，哪怕权重逐位相同；这个差在 dense 模型上每 token $$10^{-3}$$ 量级，在 MoE 上因为路由的不连续可以大一个数量级，FP8 推理这类系统性的同向偏差沿 8K token 累乘，序列级比值会大到没法用——它是一种与异步无关、但在异步里被放大的 off-policy。第三个是**缓冲区的淘汰规则**：DAPO 过滤掉全对 / 全错的组、失败的 rollout 被丢、过期的被 drop——每一条规则都在改变进入训练的样本分布，而它们的效果与前两者纠缠在一起。

墙钟从 12 分钟降到 5 分钟之后 reward 曲线的斜率变缓，是换成异步后最常见的情形，而三处偏离在 reward 曲线上长得一样。要把它们分开，靠的不是事后分析而是**事前记录**：每条样本的生成版本与训练版本的差（staleness 分布）、推理侧与训练侧 $$\log \pi$$ 的逐 token 差（不一致的量）、每一类淘汰的计数与被淘汰样本的长度分布（缓冲的偏置）。拿这些信号排查的顺序在[《配置、可观测与排障》的「同步换成异步后 reward 变缓」一节](/rl-post-training-configuration-observability-and-troubleshooting.html#3-同步换成异步后-reward-变缓)；这一篇讲三处偏离各自的机制、要记的东西、修正与代价，然后落到 verl 的 `colocate_async` / `separate_async` 里它们实现在哪，末尾用 AReaL 的设计作对照——AReaL 只有异步一种形态，把这些问题当主线而不是补丁。

本篇的核心问题：

> **同步的墙拆掉之后，进入训练的样本在哪几处偏离了当前策略？[^q0] 为了量出并修正每一处，系统要多记什么、多算什么，各付多少代价？[^q1]**

版本：verl v0.10.0（`verl/trainer/ppo/v1/replay_buffer.py`、`trainer_separate_async.py`、`docs/algo/rollout_corr.md`、`docs/advance/v1_async_trainer.md`）、verl-recipe 的 `fully_async_policy`（提交 `fa64d1c`）、AReaL v2.1.2（论文 Fu 等 2025，arXiv 2505.24298）、slime v0.4.0。算法层面只讨论"系统要为修正提供什么"，不评价各修正对效果的优劣——那是[《后训练》](/post-training-from-sft-to-verifiable-rewards.html)系列的事。

## 一、总览

本篇按**三处偏离**组织：第二、三章讲时间上的偏离 staleness，以及让长回答跨版本续接的部分 rollout；第四章讲修正这些偏离要几份 logprob，它把第一处和第二处偏离连起来；第五章讲实现上的偏离（训推不一致），第六章讲筛选上的偏离（缓冲淘汰）。三处偏离之后，第七章看决定版本差的权重同步，第八章落到 verl 与 AReaL 的实现。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：三处偏离依次展开，中间是修正要的几份 logprob，最后是权重同步与两个框架的落点
flowchart TB
    subgraph TIME["偏离一：staleness（第二、三章）"]
        direction TB
        C2["<b>staleness（第二章）</b><br/>• 定义与分布<br/>• 与回答长度相关，drop 偏向短回答<br/>• 系统要为它记什么"]
        C3["<b>部分 rollout（第三章）</b><br/>• 一条回答跨版本续接<br/>• 代价：重 prefill、分段的 π_old、中断本身"]
        C2 -- "长回答跨过的同步最多：让它跨版本续接" --> C3
    end
    C4["<b>算法修正的系统要求（第四章）</b><br/>• PPO 比值在 off-policy 下<br/>• decoupled PPO<br/>• 重算还是不重算"]
    C5["<b>训推不一致（第五章）</b><br/>• 偏离二：实现上的 off-policy<br/>• 来源、同步形态下也在<br/>• TIS 与 MIS，MoE 的特殊处理"]
    C6["<b>样本缓冲（第六章）</b><br/>• 偏离三：筛选上的分布偏移<br/>• 淘汰矩阵、补发与预热<br/>• 顺序效应、变长 global batch"]
    C7["<b>异步下的权重同步（第七章）</b><br/>• 同步频率<br/>• 在飞请求<br/>• 实例间的版本混合"]
    C8["<b>verl 与 AReaL 的实现（第八章）</b><br/>• verl 的落点<br/>• AReaL：准入控制而不是消费淘汰<br/>• slime 等实现的位置"]
    C3 -- "π_old 分段了，损失要几份 logprob" --> C4
    C4 -- "不重算时，两份 logprob 的差直接进比值" --> C5
    C5 -- "第三处偏离：缓冲的规则在筛数据" --> C6
    C6 -- "三处偏离之外：决定版本差的权重同步" --> C7
    C7 -- "这些机制在框架里的落点" --> C8
    classDef time fill:#e3f2fd,stroke:#1565c0;
    classDef fix fill:#f5f5f5,stroke:#616161;
    classDef impl fill:#fff8e1,stroke:#f9a825;
    classDef filt fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 time;
    class C4,C7,C8 fix;
    class C5 impl;
    class C6 filt;
```

**说明**：

- **staleness**：样本由 $$k$$ 步前的权重生成，过期程度与回答长度相关，所以丢弃过期样本会系统性地丢长回答（[第二章](#二staleness)）。
- **部分 rollout**：长回答跨版本续接，同步不必等它写完，后写的段更新；整条的版本跨度不变。代价是续接时重 prefill 和分段的 $$\pi_{old}$$（[第三章](#三部分-rollout)）。
- **算法修正的系统要求**：重算、不重算、decoupled PPO 分别要两份或三份 logprob，各修正了哪处偏离（[第四章](#四算法修正的系统要求)）。
- **训推不一致**：推理引擎与训练器算的 $$\log \pi$$ 本来就不同，MoE 上大一个数量级；修正是 token 级的 TIS 或 MIS（[第五章](#五训推不一致)）。
- **样本缓冲**：drop / wait、DAPO 过滤、失败淘汰和完成顺序各自改变进入训练的样本分布（[第六章](#六样本缓冲)）。
- **异步下的权重同步**：同步频率是 staleness 与效率的旋钮，还要处理在飞请求和实例间的版本混合（[第七章](#七异步下的权重同步)）。
- **verl 与 AReaL 的实现**：verl 在消费端控制 staleness，AReaL 在准入端控制，示例配置里打开 decoupled loss（[第八章](#八verl-与-areal-的实现)）。

![异步形态下三处偏离出在哪：两份权重的版本差、两份 logprob、样本缓冲的淘汰](/img/in-post/async-rl-three-offpolicy-sources.svg)

**说明**：

- 底图是[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)的三个作业加两次同步；异步形态下同步 ① 多了样本缓冲。
- 偏离 1（时间）：推理引擎的权重副本是 $$\theta_{t-k}$$，训练器已经是 $$\theta_t$$。
- 偏离 2（实现）：推理引擎的 $$\log \pi_{rollout}$$ 与训练器重算的 $$\log \pi_{train}$$ 不同，同步形态下也存在。
- 偏离 3（筛选）：过期 drop、DAPO 过滤、失败组淘汰改变了进入训练的样本分布。

三处偏离各在哪一章展开：

- **staleness**：样本是几版之前的策略生成的？先看版本差的分布。部分 rollout（第三章）让一条回答跨版本续接：生成到一半换了权重，前半段和后半段由不同策略生成；它让同步不用等长回答写完，不是第三个独立来源。
- **训推不一致**：推理引擎的 logprob ≠ 训练器的 logprob，kernel、精度、采样实现都可能不同；同步形态下也存在。
- **缓冲淘汰**：DAPO、失败丢弃、过期 drop 改变了进入训练的样本分布。

reward 曲线本身分不出这三个原因。要靠各自的信号，再选重要性采样、裁剪、丢弃等处理。

### 1. 三处偏离：方向、大小与是否可控

在线 RL 假设训练的样本来自当前策略。异步系统里有三处偏离：

{: .async-rl-table}
| 来源 | 偏离的方向 | 大小 | 是否可控 |
|---|---|---|---|
| 时间（staleness） | π_old = π_{θ_{t−k}}，与 π_θ 差 k 步更新 | 随 k、学习率、步内更新次数增长 | 可控：k 上限、同步频率 |
| 实现（训推不一致） | π_rollout ≠ π_train，同一权重不同实现 | dense 每 token 1e-3 量级；MoE 1e-2 起 | 部分可控：精度、kernel、确定性 |
| 筛选（淘汰规则） | 训练分布 ≠ 生成分布 | 取决于过滤比例 | 可控：规则与阈值 |

Table: 异步系统里训练样本偏离当前策略的三处来源

第二个来源在同步形态下**也存在**——这是[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)说"多数框架默认重算旧策略 logprob"的原因；异步把它放大是因为异步系统更倾向于**不重算**（省下 2N 的前向、且 π_old 在部分 rollout 下本来就是分段的），直接用推理侧的 $$\log \pi$$ 当 $$\pi_{old}$$，于是不一致直接进了重要性比。

### 2. 三处偏离各自要记的信号与处理

{: .async-rl-table}
| 原因 | 机制 | 事前要记的信号 | 处理 |
|---|---|---|---|
| staleness | 样本由 k 步前的权重生成，ρ 偏离 1；drop 策略偏向短回答 | 每条样本 (生成版本, 训练版本)<br/>staleness 分布<br/>被 drop 样本的长度 vs 全体<br/>clip 触发比例 | staleness 上限（drop / wait）<br/>decoupled loss<br/>缩短生成 / 缓冲等待；同步频率另看第七章 |
| 训推不一致 | 推理引擎与训练器算的 log π 不同（kernel、精度、reduce 顺序、MoE 路由） | 逐 token $$\lvert\log \pi_{rollout} - \log \pi_{train}\rvert$$ 的均值 / 最大<br/>序列级比值分布<br/>MoE 的专家命中一致率 | 重算 old_log_prob<br/>TIS / MIS<br/>统一精度（FP16）<br/>确定性 |
| 缓冲淘汰 | DAPO 过滤、失败组、过期 drop、补发改变了进入训练的分布 | 每类淘汰的计数<br/>被淘汰组的 reward / 长度分布<br/>缓冲深度<br/>被训练样本的长度分布 vs 生成的 | 调阈值<br/>wait 代替 drop<br/>按 reward 分层监控 |

Table: off-policy 的三个原因、要记的信号与处理

三个原因在 reward 曲线上不可分，在这些信号上可分：

1. **staleness 涨、不一致不变、淘汰不变**——先查生成用时与缓冲等待，再查参数漂移；
2. **同一权重下的不一致涨**（尤其换了 FP8 或 MoE 之后）——注意这一项同步形态下也会有；
3. **淘汰计数涨、被训练样本变短**——是规则在筛数据，不是系统在过期。

这里别把样本落后的版本数与[第七章](#七异步下的权重同步)的同步频率 $$k$$ 混用：后者越大，同样用时跨越的版本数反而越少。**没有事前记录，这三者事后无法区分**，因为它们都表现为"重要性比偏离 1 + reward 斜率变缓"。按这些信号逐步排查的诊断表在[《配置、可观测与排障》的「同步换成异步后 reward 变缓」一节](/rl-post-training-configuration-observability-and-troubleshooting.html#3-同步换成异步后-reward-变缓)。

### 3. 一条样本身上要带着什么

下表是异步系统里每条样本（以及它周边）携带的东西，最后一列是**不记下来会怎样**。

| 对象 | 谁写的 | 活多久 | 不记下来的后果 |
|---|---|---|---|
| 回答的 token 序列 | 推理引擎的采样器 | 一步训练；留在缓冲里时更久 | — |
| 生成时的权重版本号 | 推理 server（权重同步成功时记下 `global_steps`） | 跟着样本走 | staleness 算不出来，三个原因的第一个就无法观测 |
| 训练时的权重版本号 | 控制器取 batch 时 | 一步 | 同上 |
| 采样时的逐 token $$\log \pi_{rollout}$$ | 推理引擎（算 logits 时顺手得到） | 跟着样本走 | 训推不一致无法度量；TIS / MIS 和 decoupled PPO 全部做不了 |
| 重算的 $$\log \pi_{old}$$（训练器算的那份） | 训练器的一次前向 | 一步 | 只能拿推理侧那份当 $$\pi_{old}$$，不一致直接进重要性比 |
| 分段的 $$\pi_{old}$$（部分 rollout 下前后段来自不同版本） | 推理引擎按段记 | 跟着样本走 | 一条跨版本的回答被当成单一策略生成的，重要性比算错且无从察觉 |
| 上一版权重的 CPU 快照 | `DetachActorWorker` 在每步第一个 mini-batch 时存下（`save_model_to_cpu(0)`），下一步开头覆盖 | 一步到整个作业 | decoupled PPO 的第三份 logprob 算不出来 |
| 一个 GRPO 组在缓冲里的状态（已完成几条、是否被淘汰） | replay buffer | 从入队到取出或淘汰 | 补发逻辑没有依据，组不完整就进训练 |
| 在飞但未完成的轨迹（含它的 KV） | 推理引擎的调度器 | 跨步存活，直到写完或被丢 | 部分 rollout 无从续接，只能重新 prefill |
| 三类淘汰的计数器（过期 / DAPO / 失败，超时归失败） | replay buffer 各自累加 | 整个作业 | 第三个原因无法观测：只看到 batch 变了，不知道是谁筛的 |

Table: 异步系统里一条样本身上要带着的十样东西：谁写的、活多久、不记下来的后果

**结论**：

1. **这张表的右半边几乎全是「事后补不上」**。版本号、采样时的 logprob、分段边界都只有在那一刻才存在，过了就没了——所以异步形态的可观测性不是运维阶段的事，是数据结构设计的一部分。
2. **三个 off-policy 来源各自对应表里的一组行**：版本号两行管 staleness，两份 logprob 管训推不一致，淘汰计数器管筛选。少记哪一组，对应的那个原因就从「可分」变成「不可分」。
3. **跨步存活的只有三行**：缓冲里的组、在飞未完成的轨迹、上一版权重的快照。前两行是 checkpoint 要多存的，快照每个同步周期重存一份、不用进 checkpoint（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的 RL 状态 checkpoint）。异步系统比同步系统难恢复，就难在前两行。

> [!NOTE] Java 经验参照：读到旧快照
>
> 训练用 $$k$$ 步前的权重生成的样本，形式上很像 MVCC 下读到一个旧快照：读不阻塞写，于是吞吐上去了。不成立的地方在于旧数据的性质。数据库里的旧快照是「正确但过时的事实」，想要新的就重读一次；这里的旧样本不是过时的事实，而是**另一个策略的行为**——它携带的梯度指向那个旧策略该走的方向。所以没有「重读」这个修法，只能在损失里乘一个重要性比把它折价，而折价这件事本身也有代价：比值太小等于这批样本白生成了。这是为什么 staleness 要有上限，而不是「反正能修正，过期多少都行」。

### 4. 本文的章节安排

{: .async-rl-table}
| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | staleness | 定义、分布、上限策略，drop 为什么偏向短回答 |
| 三 | 部分 rollout | 一条序列跨版本的代价：重 prefill 与分段的 π_old |
| 四 | 算法修正的系统要求 | PPO 比值在 off-policy 下的行为，decoupled PPO，要存什么 |
| 五 | 训推不一致 | 来源、量级、TIS / MIS，为什么 MoE 更糟 |
| 六 | 样本缓冲 | 淘汰矩阵、补发、顺序效应、变长 batch |
| 七 | 异步下的权重同步 | 频率、abort / resume、实例间的版本混合 |
| 八 | verl 与 AReaL 的实现 | 落点；准入控制 vs 消费淘汰的分歧 |
| 九 | 小结 | 要点、速查表、下一篇 |
| 十 | 自测 | — |

Table: 本文的章节安排

## 二、staleness

### 1. 定义

一条样本的 staleness $$s$$ = 训练它时的策略版本 − 生成它时的策略版本。同步形态 $$s \equiv 0$$；一步流水 $$s \equiv 1$$；流式异步下 $$s$$ 是一个**分布**：样本 $$i$$ 在版本 $$v_i$$ 下开始生成、用时 $$\tau_i$$ 完成、进缓冲、等 $$w_i$$ 被取出训练，期间权重同步了若干次。按固定同步间隔估算，$$s_i \approx \lfloor (\tau_i + w_i) / T_{int} \rfloor$$，$$T_{int}$$ 是相邻两次同步的间隔（约为 $$k$$ 个 mini-batch 的训练时间）。起点未必落在同步边界，实际版本差要用记录的版本号算。

三个框架对"上限"的定义不同：

{: .async-rl-table}
| 框架 | 配置 | 定义 | 默认 / 建议 |
|---|---|---|---|
| verl v1 | trainer.v1.sampler.max_off_policy_threshold | 一个组跨越的版本数上限（int，从 prompt 提交到取样） | 8；null = 不控制 |
| AReaL | rollout.max_head_offpolicyness | 样本被训练时允许落后的最大版本数，换算成放行的样本总数上限 | 0 = 同步；建议 2–8 |
| meituan fully_async | async_training.staleness_threshold | 过期样本占一次同步周期样本数的比例（float） | < 1；0 = 同步 |

Table: 三个框架对 staleness 上限的定义

verl 的是**按组**的版本跨度（从 prompt 提交到取样）、在消费时检查；AReaL 的是**准入**时检查（已放行的样本数到了上限，新请求就不让开始）；meituan 的是**按比例**（一个周期里最多生成 $$(1 + \text{threshold}) \times$$ 需要量的样本，多出来的是"预生成的过期样本"）。三者控制的是同一个量的不同侧面，第八章对照。

![权重版本时间线：训练器的 global_steps、三个推理实例的版本与长短回答的落后](/img/in-post/async-rl-weight-version-timeline.svg)

**说明**：

- 训练器每结束一步发起一次同步，推理实例记下的版本号就是那一步的 `global_steps`：第 3 步里权重从 v2 更新到 v3，这一步结束后实例才换成 v3。
- 长回答用时 600 s，跨过四次同步，四段分别由 v0–v3 生成，在 v4 时被取样：最旧的一段落后 4，最新的一段落后 1，verl 分别记成 `trajectory_staleness_worst` 与 `trajectory_staleness`。
- 这条长回答的 prompt 在 `global_steps = 1` 提交、在 5 取样，verl 拿去和 `max_off_policy_threshold` 比的跨度是 5 − 1 + 1 = 5，比最旧一段的落后多 1。
- 两条短回答同时提交、都只用 40 s：实例 1 已经换成 v2，落后 0；实例 3 还没轮到，用 v1 生成，落后 1。
- 落后 0 只出现在样本生成完、下一次同步之前就被取走的时候。

### 2. staleness 与长度相关

$$s_i$$ 里的 $$\tau_i$$ 是生成用时，与回答长度成正比。同步间隔 $$T_{int}$$ 固定时，**长回答的 staleness 系统性地更大**：

8B 推理场景，异步，$$T_{int} \approx 150\ \mathrm{s}$$（训练池 22 卡，8192 条的训练约 600 s，分 4 个 mini-batch，每个训完同步一次）。生成用时按每 token 约 18 ms 估算，相当于 KV 池只给到一半、并发较低时的速度；并发开满时每 token 约 36 ms，用时翻倍，32K 那一行的 staleness 从 4 变成 7。下表忽略缓冲等待，按上式估算：

{: .async-rl-table}
| 回答长度 | 生成用时（并发下） | 典型 staleness |
|---|---:|---:|
| 2K | ~40 s | 0 |
| 8K（均值） | ~150 s | 1 |
| 32K（$$L_{max}$$） | ~600 s | 4 |

Table: 回答长度与 staleness 的关系

于是 `max_off_policy_threshold = 2` 配 `drop` 策略的效果是：**32K 的回答几乎全部被丢**，训练看到的长度分布被截在 16K 左右。这不是随机丢样本，是按长度筛——对推理模型的训练（目标之一就是学会更长的思维链）是直接的偏置。verl 提供 `wait` 策略正是为此：在飞组的跨度一到阈值就阻塞取样、等它完成，组不丢，代价是训练器等（等的就是长尾——异步的收益又还回去一部分）。两种策略比的是同一个跨度（当前 `global_steps` − 组提交时的 `global_steps` + 1），比较符差一个等号：`drop` 淘汰完成的组用 `>`，`wait` 拦在飞的组用 `>=`，早一步拦住，组完成后取走时跨度正好等于阈值。

{% include anim.html name="async-rl-staleness-partial-rollout-and-off-policy-correction-drop-wait-steps" title="同一批三个组在 drop 与 wait 下按 global_steps 推进的逐步演示（缩小为只跟踪 global_steps = 1 提交的 2K / 8K / 32K 三个组，阈值 2）" %}

要减轻这个偏置，除了换成 `wait`，就是把阈值放宽（8 而不是 2，接受更大的 staleness、靠算法修正）。部分 rollout（第三章）帮不上这个忙：长回答跨版本续接以后，后写的段是新的，但 verl 的跨度从 prompt 提交时算起，续接几次都不变，该 drop 的照样 drop。

### 3. staleness 对训练的影响

公开的消融：

- **AReaL 论文**：不做算法修正时，staleness 从 0 增到 4–8，数学任务的最终准确率明显下降；加 decoupled PPO loss 后 staleness 到 4 基本无损、8 略降。系统侧 staleness 4–8 已经足够让 rollout 与训练完全重叠（论文报告同等卡数下相对同步系统最高 2.77 倍的训练加速，1.5B–14B 的数学任务）。
- **verl-recipe 的 `fully_async_policy` 文档**（7B、128 卡、DAPO）：`staleness_threshold` 0 / 0.1 / 0.3 / 0.5 四档的 400 步总时间 25.9 / 20.0 / 17.3 / 17.4 小时，AIME 准确率 0.26 / 0.30 / 0.29 / 0.31——0.3 与 0.5 时间几乎一样，作者注明"回答长度在训练中变化显著导致不稳定，需要进一步分析"。
- 一步流水（$$s \equiv 1$$）在多数报告里与同步无差别。

结论是 $$s \le 2$$–4 配合修正基本安全，再往上收益递减（时间上）而风险递增（效果上）。但这些都是数学任务上的结论，**换任务要重验**——Agent 任务的轨迹更长、reward 更稀疏，对 staleness 的容忍度不同。

### 4. 系统要为 staleness 记什么

- **每条轨迹**：生成开始时的策略版本 `v_start`；部分 rollout 下每一段的版本 `[v_1, v_2, …]`（verl 只记首末两段：`min_global_steps` / `max_global_steps`）；进缓冲时间；被训练时的版本。
- **每个 batch**：staleness 的均值 / 最大 / 直方图；被 drop 的组数与它们的长度分布；`wait` 阻塞的时间。
- **verl 里**：`ReplayBuffer` 在 prompt 的 tag 里存 `global_steps`；`sample()` 返回 `off_policy` 指标：
  - `training/off_policy/evicted_samples`
  - `training/off_policy/evicted_samples_staleness/{mean,max,min}`

这两项只统计**因过期被淘汰的组**，不是训练 batch 的 staleness 分布；训练 batch 的由 `PPOTrainer._compute_metrics` 记在 `training/off_policy/trajectory_staleness/{mean,max,min}`（`global_steps − 1 − max_global_steps`）；同一处还有 `trajectory_staleness_worst`（换成 `min_global_steps`）和 `trajectory_spans`（一条轨迹用了几个版本，1 就是没跨版本）。`ReplayBuffer._evict_terminal_groups` 按 `当前 global_steps − prompt global_steps + 1` 记跨度，比本文的纯版本差多 1；对阈值前先统一口径。

版本号的来源是[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)末尾的 `set_global_steps`——权重同步成功后推理实例记下版本，agent loop 把它写进每条轨迹的元数据。**版本号错一步，所有 staleness 统计都错一步**。

## 三、部分 rollout

### 1. 机制

Kimi k1.5 的报告（Kimi Team 2025）给出了机制：每一轮 rollout 给一个 token 预算，超预算的序列**暂停**、下一轮用新权重**继续**，一条长轨迹可能跨三四个版本才完成。AReaL 叫它 interruptible generation；verl 的实现是 `abort → update_weights → resume`：权重同步前中断所有在飞请求，保存已生成的 token，同步后作为新请求（prompt = 原 prompt + 已生成部分）重新提交。

它解决的是**同步要等长回答**：没有它，权重同步要么等最长的那条写完，要么把写了一半的回答扔掉。有了它，32K 的回答不再是"一个版本生成 600 秒"，而是"每 150 秒换一次权重，四段各 8K"，每一段都由当时最新的权重生成。整条的版本跨度并没有变小：最早那段仍然是 v0 写的，按 prompt 提交时的版本算，跨度还是 5，阈值 2 配 `drop` 时照样被丢。长尾从"等一条序列"变成"一条序列分四次算"，而且训练器随时有样本——这是 meituan 实验里从 1.6 倍到 2.35 倍那最后一档的来源。

把第二章的表和这里的续接画在同一根时间轴上（8B 推理场景，$$T_{int} \approx 150$$ s，忽略缓冲等待）：

![staleness 与回答长度：不做部分 rollout 与做部分 rollout](/img/in-post/async-rl-staleness-and-partial-rollout.svg)

上半部分是 drop 偏向短回答的原因：三条回答都在 v0 开始，越长的完成得越晚、跨过的同步越多，阈值 2 只拦住了 32K 那一条。下半部分的 32K 回答分四段写完，取样时跨度与上半部分一样，阈值 2 仍会拦住它；变的是同步不用等它，后三段用上了更新的权重。代价也在这里：一条回答的 token 分属 v0–v3 四个版本（第 3 节的分段 $$\pi_{old}$$），每次续接前的深色窄条是重 prefill（第 2 节）。

### 2. 代价一：重 prefill

续接时，已生成的前缀在推理引擎里的 KV 是**旧权重**算的，verl 在同步时把它们清掉。新请求要对"原 prompt + 已生成部分"重新 prefill：一条中断在 8K 处的序列，续接付 $$2N \times 8\text{K}$$ 的 prefill FLOP。一次同步中断的序列数 = 同步时刻的在飞序列数（8B 场景分离 42 : 22，每实例 92 条 × 42 实例 ≈ 3900 条，平均已生成 4K）→ 约 $$2 \times 8 \times 10^9 \times 1.6 \times 10^7 = 0.25$$ EFLOP，是一步 6.8 EFLOP 的 4%；训完 8192 条要同步 4 次，合计约 1 EFLOP、15%。prefill 是 compute-bound、MFU 高，一次十几秒——**单次不大，但每次同步都付**，同步越频繁付得越多。这是"同步频率不能无限调细"的第二个原因（第一个是同步本身的空转，见[《权重同步》第八章「一次同步多少秒」](/weight-sync-from-training-shards-to-inference-shards.html#八一次同步多少秒)）。

### 3. 代价二：分段的 π_old

一条序列的 token 来自不同版本的策略：前 8K 由 $$\theta_{t-3}$$ 采样、接着 8K 由 $$\theta_{t-2}$$……PPO 的 $$\log \pi_{old}$$ 要**逐 token 记录**（推理引擎采样时顺手算的 logprob，各段来自各自的版本），不能用任何一个版本的前向重算——重算得到的是"$$\theta_{t-3}$$ 在整条序列上的 logprob"，与实际的采样分布不符。所以部分 rollout 几乎强制了"用推理侧 logprob 当 $$\pi_{old}$$"（verl 的 `use_rollout_log_probs` / `bypass_mode`），也就把训推不一致（第五章）直接放进了重要性比。

存储开销：每 token 一个 fp32 的 logprob（4 字节）加一个版本号（1–2 字节），8K 序列 40 KB，一步几百 MB——可忽略。真正的开销在**语义**：优势函数、KL 项、长度归一化都要处理"一条序列里有几段不同 staleness"这件事。verl 的 `training/off_policy/trajectory_spans/{mean,max,min}` 记的就是被训练的轨迹跨了几个版本。

### 4. 代价三：中断本身

`abort` 是推理引擎侧的操作：调度器把在飞请求标记取消、释放它们的 KV 块、返回已生成的 token。vLLM 的 `pause_generation(mode="abort")` 与 SGLang 的 `abort_request` 都是毫秒级。被中断的请求要有人接住：verl 的 `FullyAsyncLLMServerClient.generate` 在一次生成内部循环，把已生成的 token 拼到 prompt 后面重提，agent loop 感觉不到中断。对多轮 Agent 轨迹（[《Agentic rollout》](/agentic-rollout-multi-turn-tools-sandboxes-and-environment-services.html)），模型正在生成的那一轮同样可以中断、续接；**工具执行到一半时不能中断**——推理引擎这时没有请求可以 abort，沙箱里的文件、数据库连接这些状态要保持到工具跑完，下一轮再用新权重生成。

## 四、算法修正的系统要求

### 1. PPO 比值在 off-policy 下

PPO 的目标里 $$\rho_t = \pi_\theta(a_t) / \pi_{old}(a_t)$$，clip 到 $$[1 - \epsilon, 1 + \epsilon]$$（$$\epsilon = 0.2$$）。同步形态下 $$\pi_{old} = \pi_\theta$$ 的起点，一步内 $$\mu$$ 轮更新让 $$\rho$$ 略偏离 1，clip 偶尔触发（比例几个百分点）。异步下 $$\pi_{old}$$ 是 $$s$$ 个版本之前的策略（$$s$$ 即第二章定义的 staleness），$$\rho$$ 的分布变宽、clip 触发比例跟着上升——**越界、而且越界方向与优势一致的 token 梯度为零**（下面第 2 点），等于有效 batch 变小、更新方向偏向"没怎么变的 token"。这是 staleness 让 reward 斜率变缓的直接机制。序列级的比值（8K 个 token 的乘积）在每个 token 都往同一方向偏时会到 $$e^{\pm 10}$$ 以外，不截断就不能拿来加权，所以修正多在 token 级；verl 也提供序列级的选项（`rollout_is=sequence`），靠截断阈值兜住。

**1、比值 $$\rho$$ 是什么。** 生成这个 token 时，旧策略给它的概率是 0.20；训练到现在，当前策略给同一个 token 的概率是 0.26，$$\rho = 0.26 / 0.20 = 1.3$$——这个 token 现在比采样时更容易被选中 30%。$$\rho$$ 离 1 越远，说明"采样用的策略"和"正在训练的策略"差得越多，这批样本越不能代表当前策略会写出什么。

**2、被 clip 的 token 为什么没有梯度。** 目标里每个 token 的项是 $$\min(\rho A,\ \text{clip}(\rho, 0.8, 1.2) A)$$，$$A$$ 是优势（这个 token 所在的回答比同组平均好多少）。四个 token：

| $$\rho$$ | $$A$$ | $$\rho A$$ | 裁剪后的 $$\rho$$ 乘 $$A$$ | 取 $$\min$$ | 有梯度吗 |
|---:|---:|---:|---:|---:|---|
| 0.9 | $$+1$$ | 0.9 | 0.9 | 0.9 | 有 |
| 1.3 | $$+1$$ | 1.3 | 1.2 | 1.2 | 没有 |
| 1.3 | $$-1$$ | $$-1.3$$ | $$-1.2$$ | $$-1.3$$ | 有 |
| 0.7 | $$-1$$ | $$-0.7$$ | $$-0.8$$ | $$-0.8$$ | 没有 |

Table: 四个 token 上 PPO 裁剪项的取值与是否有梯度

第二、四行取到的是裁剪后的值 1.2 与 $$-0.8$$。裁剪后的 $$\rho$$ 是一个固定的数，不再随参数变，所以这一项对参数求导是 0：这两个 token 被前向算过、占了显存，却不推动任何更新。四个 token 里只有两个在干活，这就是"有效 batch 变小"。同步形态下 $$\rho$$ 都挤在 1 附近，很少有 token 落到 $$[0.8, 1.2]$$ 外面；样本越陈旧，$$\rho$$ 散得越开，落到外面的越多。

**3、序列级的比值为什么不能直接用。** 假设当前策略给每个 token 的概率都只比旧策略高 0.125%（$$\rho_t = 1.00125$$，单看哪个 token 都几乎没变）。一条 8000 token 的回答，整条序列的比值是 8000 个 $$\rho_t$$ 相乘：$$1.00125^{8000} = e^{8000 \times 0.00125} = e^{10} \approx 22{,}000$$。每个 token 上千分之一的差别，乘出来是两万倍，拿它当权重，一条长样本就压过整个 batch。这是所有 token 同向偏的情形；如果每个 token 的差只是均值为 0 的随机噪声，大部分会互相抵消，8192 个 $$10^{-3}$$ 累起来只有约 $$10^{-3} \times \sqrt{8192} \approx 0.09$$，比值约 1.1。

### 2. decoupled PPO

AReaL 论文的做法：把"采样策略"（behavior，$$\pi_{behave}$$，生成时的版本）与"近端策略"（proximal，$$\pi_{prox}$$，训练器最近的一个固定快照）分开：

$$L = \mathbb{E}\left[\frac{\pi_{prox}(a)}{\pi_{behave}(a)} \cdot \min\left(\frac{\pi_\theta(a)}{\pi_{prox}(a)} A,\ \text{clip}\left(\frac{\pi_\theta(a)}{\pi_{prox}(a)}\right) A\right)\right]$$

**例子**：一个 token 是推理引擎用一个落后的版本生成的，当时的概率 $$\pi_{behave}(a) = 0.20$$；训练器这个同步周期开头存下的快照给它 $$\pi_{prox}(a) = 0.30$$；训练到当前这一步，$$\pi_\theta(a) = 0.33$$；优势 $$A = +1$$。

| 做法 | 比值 | 是否越过 $$[0.8, 1.2]$$ | 这个 token 的项 | 有梯度吗 |
|---|---|---|---|---|
| 普通 PPO，$$\pi_{old}$$ 取采样时的概率 | $$0.33 / 0.20 = 1.65$$ | 越过 | 裁成 $$1.2 \times 1 = 1.2$$ | 没有 |
| decoupled PPO | 权重 $$0.30 / 0.20 = 1.5$$<br/>信任域比值 $$0.33 / 0.30 = 1.1$$ | 1.1 没有越过 | $$1.5 \times 1.1 \times 1 = 1.65$$ | 有，且放大 1.5 倍 |

Table: 同一个陈旧 token 在普通 PPO 与 decoupled PPO 下的处理

普通 PPO 里，1.65 这个比值里混着两件事：样本陈旧（0.20 → 0.30，是别的更新造成的）和这一轮自己走的步子（0.30 → 0.33）。前者把比值顶出了区间，这个 token 就被裁掉了。decoupled PPO 把两件事拆开：陈旧的部分做成一个不求梯度的权重 1.5，裁剪只管这一轮自己走的那 10%，token 留在区间内、继续贡献梯度。

前一个比值是重要性权重（不求梯度），分子由训练器算、分母由推理引擎记，所以 staleness 与训推不一致都在里面一起修正；后一个是 PPO 的信任域，围着一个**稳定的** $$\pi_{prox}$$ 而不是围着各条样本各自的 $$\pi_{behave}$$。系统要为它提供三份 logprob：$$\log \pi_{behave}$$（推理侧记录）、$$\log \pi_{prox}$$（训练器用快照前向）、$$\log \pi_\theta$$（训练时前向）——比同步 PPO 多一份。

verl 的 `separate_async` trainer 实现了它，用的手段很直接（`trainer_separate_async.py` 的 `_compute_old_log_prob`）：一个同步周期有 $$k$$ 个 mini-batch，第一个 mini-batch 时把当前权重存到 CPU（`save_model_to_cpu(0)`）作为 $$\pi_{prox}$$；之后每个 mini-batch 先存当前权重、恢复快照 0、算 old_log_prob、再恢复当前、删掉刚存的那份——**第 0 个 mini-batch 存一次，之后每个 mini-batch 一次 D2H、两次 H2D**（$$k = 1$$ 时用不到快照，连第一次也不存）。快照只存参数分片、不含优化器状态（FSDP2 下每个 rank 拷 `named_parameters()` 的本地分片；actor 参数默认 fp32，32B 合计约 131 GB，8 卡时每卡约 16 GB），按 PCIe pinned 25 GB/s 单向，每卡一次拷贝约 0.66 s、一个 mini-batch 约 2 s；换来周期内所有 mini-batch 用同一个 $$\pi_{prox}$$。`DetachActorWorker` 是为这个 CPU 快照能力换的 worker 类。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的增量同步也在 CPU 上常驻一份分片快照；verl 里两者各存各的，增量同步的快照由 delta 引擎自己建，不读 `cpu_saved_models`。

{% include anim.html name="async-rl-staleness-partial-rollout-and-off-policy-correction-cpu-snapshot-steps" title="decoupled PPO 下 GPU 参数与 CPU 快照在一步里交替的逐步演示（缩小为 parameter_sync_step = 3，三个 mini-batch）" %}

![一条跨版本轨迹上每个 token 带的三份 logprob，与三种比值各用哪两列](/img/in-post/async-rl-per-token-logprob-columns.svg)

**说明**：

- 每行一个 token。`rollout_log_probs` 是推理引擎采样时记下的，三段各由 v0、v1、v2 算出；`old_log_probs` 是训练器用 v3 的快照对整条重算的；`log_prob` 是当前参数的前向，每次更新都变。
- 粗框那一行是上面例子里的 token，三列依次是 $$\ln 0.20$$、$$\ln 0.30$$、$$\ln 0.33$$；比值都是两列相减再取 $$\exp$$。
- decoupled PPO 用相邻的两对列：`old_log_probs` 与 `rollout_log_probs` 得权重 1.5，`log_prob` 与 `old_log_probs` 得比值 1.1；裁剪围着 `old_log_probs`，这一列整条出自同一份权重。
- 普通 PPO 把 `old_log_probs` 直接取成 `rollout_log_probs`（`bypass_mode=true`），比值 1.65 = 1.5 × 1.1 把两段并在一起，裁剪中心随 token 所在的段换版本。
- verl 不按 token 存版本，轨迹的标签里只有 `min_global_steps` 与 `max_global_steps`。

### 3. 重算还是不重算

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算过重算旧策略 logprob 是一步 FLOP 的六分之一、时间的 4.5%。异步下的三个选项：

{: .async-rl-table}
| 选项 | π_old 来自 | 多付的前向 | 修正了什么 | 没修正什么 |
|---|---|---|---|---|
| 重算（verl 默认，`bypass_mode = false`） | 训练器当前版本前向 | 2N | 训推不一致（π_old 与 π_θ 同一实现） | staleness（π_old 不是采样分布） |
| 不重算（bypass_mode / use_rollout_log_probs） | 推理引擎记录 | 0 | staleness（π_old 就是采样分布） | 训推不一致（直接进比值） |
| decoupled（3 份 logprob） | 推理侧 + 快照前向 | 2N + 快照往返 | 两者都修正 | 快照往返的时间 |

Table: 异步下 π_old 的三个选项

注意只重算、不乘权重，在部分 rollout 下是**错**的（第三章第 3 节）：要么不重算，再用第五章的方法处理不一致；要么重算并打开重要性权重。verl 的默认值恰好是前面说的那种错法：`bypass_mode: false` 会重算，`rollout_is: null` 又不乘权重，切到异步时这两项要自己设。verl 的 `rollout_correction.bypass_mode=true` 是"两份 logprob"模式、`false` 是"三份"模式；verl-recipe 的 `fully_async_policy` 文档里写明 `bypass_mode=False` + 部分 rollout 时的实现"近似 AReaL 的 decoupled PPO"。

## 五、训推不一致

### 1. 来源

同一份权重，推理引擎与训练器算出的 $$\log \pi$$ 不同：

{: .async-rl-table}
| 来源 | 机制 | 量级（每 token $$\lvert\Delta\log\pi\rvert$$） |
|---|---|---|
| 浮点累加顺序 | TP 的 all-reduce、GEMM 的 tile 顺序、bf16 累加 | 1e-4 – 1e-3 |
| attention kernel | FlashInfer vs FlashAttention vs Triton；chunked prefill | 1e-3 |
| 采样实现 | 温度、top-p 的截断在 logits 还是 logprob 上做；vLLM 返回的是采样前还是后的 logprob | 可到 1e-2（配置错时更大） |
| 权重精度 | 推理 FP8（块量化）vs 训练 bf16 | 1e-2 – 1e-1 |
| MoE 路由 | top-k 在 bf16 下的并列翻转 → 选中不同专家 → 该 token 的输出完全不同 | 单 token 可到 1 以上；序列里 1–5% 的 token |
| 序列打包 | 训练侧 packing 后的位置编码、mask 处理 | 实现 bug 级：正确时为 0 |

Table: 训推不一致的来源与逐 token logprob 差

前两项是 bf16 的固有噪声、无法消除、也基本无害（均值接近 0）。后三项是系统性偏差：FP8 让 $$\pi_{rollout}$$ 整体偏离；MoE 的路由翻转是**不连续**的——同一个 token 在两边可能走不同的专家，logprob 差不是小扰动而是"另一个分布的样本"。Liu、Li 等 2025 的分析（verl 的 rollout correction 文档引用的 "When Speed Kills Stability" 系列）把这归为"toxic tails"：极少数 token 的比值极端，主导了梯度。另一条线（Qi 等 2025，"Defeating the Training-Inference Mismatch via FP16"）指出 bf16 的 8 位尾数是主要来源，两侧都换 FP16 能把不一致降一个量级——代价是训练侧要处理 FP16 的溢出（loss scaling）。

### 2. 为什么它在同步形态下也在

[《负载画像》第二章](/rl-step-ledger-flops-bytes-seconds.html#4-旧策略要不要重算)的问题"旧策略要不要重算"就是这个：不重算，$$\rho = \pi_{train} / \pi_{rollout}$$ 在第一轮更新（$$\theta = \theta_{old}$$）时就不是 1，PPO 的 clip 在同步形态下也会因为不一致触发。重算把它藏起来了——$$\pi_{old}$$ 与 $$\pi_\theta$$ 同一实现，比值从 1 开始——但**采样分布仍然是推理引擎的**，训练在优化一个它没有真正采样过的分布，这是一种静默的 off-policy。同步形态下它小到可以忽略（dense、bf16）；FP8 推理、MoE、长序列三者叠加时不能。

### 3. 修正：TIS 与 MIS

把 $$w_t = \pi_{train}(a_t) / \pi_{rollout}(a_t)$$ 当作重要性权重乘进 loss，两种截断：

- **TIS**（truncated IS）：$$\min(w_t, C)$$，$$C \approx 2$$；过大的权重截掉，保留小的。verl 的 `rollout_correction.rollout_is=token`、`rollout_is_threshold=2.0`。写成 `"0.5_5.0"` 这样的区间则是 IcePop：区间外的权重置 0。
- **MIS / 拒绝采样**（masked IS，verl 叫 `rollout_rs`）：$$w_t$$ 超出区间的 token **直接屏蔽**（梯度为零），而不是截断权重。Liu、Li 等的分析主张拒绝优于截断：截断保留了一个方向错误的梯度，屏蔽把它去掉。verl 支持 token 级与序列级（`seq_mean_k1` 按整条序列比值的几何均值判断，`seq_mean_k3` 按一个 KL 估计判断）的拒绝。

verl 在 `bypass_mode=false` 下算 $$w_t$$ 用的两列，就是「一条跨版本轨迹上每个 token 带的三份 logprob」一图里 decoupled PPO 权重的那一对：`old_log_probs` 与 `rollout_log_probs`（`rollout_corr_helper.py` 的 `compute_rollout_correction_and_rejection_mask`）。

系统要求相同：推理侧**每 token 的 logprob 必须返回并存下**（vLLM 的 `logprobs` 参数；注意要的是采样 token 的 logprob、且是温度处理后的），训练侧每次前向算出 $$\log \pi_{train}$$ 后与它逐 token 比较。verl 的调试指标有两组，别混用（都在 `verl/utils/debug/metrics.py` 的 `calculate_debug_metrics`）：`training/rollout_logprobs_diff_{mean,max}` 是逐 token 的 $$\lvert\Delta\log\pi\rvert$$，上表的量级对的是它；`training/rollout_probs_diff_{mean,max,std}` 先对两份 logprob 取 `exp`，统计的是 $$\lvert\pi_{train} - \pi_{rollout}\rvert$$，范围在 0–1。另有 `training/rollout_logprobs_mismatch_count`，数两份 logprob 不完全相等的 token。**两种差都应在同步形态下记录基线**；异步时直接比较不同版本还会混入参数漂移，要判断实现不一致，得补一次同权重对照。

### 4. MoE 的特殊处理

> [!NOTE] Java 经验参照：同一份输入在两套实现上算出不同结果
>
> 同一个计算换一套实现、结果差最后几位——这件事在 Java 里也常见（不同 JDK 的 `Math.pow`、并行流求和的 reduce 顺序），通常的处理是比较时留一点容差。这里容差救不了场：那几位的差不是用来比较的，它直接进了重要性比 $$\exp(\log \pi_{train} - \log \pi_{rollout})$$，而一条几千 token 的序列是逐 token 相乘。dense 模型每 token 1e-3 的随机噪声大多互相抵消，8K token 累起来约 9%；FP8 或 MoE 路由带来的差有固定方向或单点很大，同向累乘就能差出几个数量级，单个 token 也可能越过 PPO 的裁剪区间。所以办法只有两条：要么重算（让两份 logprob 出自同一套实现），要么把这个差值本身当成一个要盯的指标。

路由翻转让"逐 token 的比值"失去意义——两边走了不同的专家，比值不是 $$\pi_\theta / \pi_{old}$$ 而是两个不同函数的比。缓解的方向有三：

1. **路由回放**（router replay）：推理时记录每个 token 选中的专家，训练时强制走同样的专家——verl 用 `rollout.enable_rollout_routing_replay` 打开推理侧的记录，默认关；
2. **推理侧确定性**：消掉并列翻转的随机部分（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)）；
3. **屏蔽**：MIS 把翻转的 token 去掉，代价是丢 1–5% 的 token。

这也是[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html) MoE 场景表里那行"MoE 的 decode 效率问题在别处"的另一半：MoE 在 RL 里的麻烦不只是 all-to-all，还有这层路由不一致。

## 六、样本缓冲

异步系统的中心是一个样本缓冲（replay buffer / message queue）：推理侧完成一条进一条，训练侧取满一个 batch 训一次。verl v1 的 `ReplayBuffer` 建在 TransferQueue 上，它的键、标签、组状态与 GRPO 的组约束，[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)讲过。这一章用到其中一条：缓冲以**组**为单位，一个组的完成时间由它最慢的那条决定——**组内的长尾**是异步吞不掉的（它比批的长尾小得多：$$G = 16$$ 条里最长的 vs 8192 条里最长的）。

### 1. 淘汰矩阵

进入训练前有四类筛：

{: .async-rl-table}
| 筛 | 条件 | sync 模式 | async 模式 | 偏置方向 |
|---|---|---|---|---|
| staleness（drop） | `finished` 组跨越的版本数 > max_off_policy_threshold | NO-OP | 淘汰 k、补发 k | 偏向短回答（第二章） |
| staleness（wait） | 在飞组（`pending` / `running`）跨越的版本数 ≥ max_off_policy_threshold | NO-OP | 阻塞取样直到完成 | 不因过期丢长回答，训练器等 |
| DAPO 过滤 | 组内配置的 reward 指标全同（全对 / 全错） | 可选：淘汰 k、补发 2k | 淘汰 k、补发 k | 偏向中等难度 prompt；训练后期全对率升 → 过滤比例升 → 生成负担升 |
| 失败组 | 至少一条 session 出错（引擎异常、超时） | 保留、缺的 padding（可选补发） | 淘汰 k、补发 k | 偏向"不出错"的样本：超时的多是长回答 / 慢环境 |

Table: 淘汰矩阵

每一类淘汰都改变分布，并且**比例会随训练变化**：DAPO 过滤在训练后期（模型变强、全对率升）淘汰得越来越多，能留下有效训练信号的生成样本比例下降、补发负担上升；补发跟得上时，训练 batch 不一定缩小。超时淘汰在回答变长后变多。verl 分别记录过期、DAPO、失败的淘汰计数（`{prefix}/off_policy/evicted_samples`、`{prefix}/filter_groups/evicted_samples`、`{prefix}/rollout_failure/evicted_samples`），另有 DAPO 的 `filtered_reward_counts`；`evicted_samples_staleness` 只覆盖过期淘汰组，训练 batch 的看 `trajectory_staleness`，`wait` 的阻塞时间要另记。[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html#3-同步换成异步后-reward-变缓)的诊断表靠这些信号。

一个组从完成到进训练 batch 要过的几道筛，按 verl v0.10.0 `ReplayBufferAsync._terminal_eviction_reasons` 与 `ReplayBuffer._evict_terminal_groups` 画（async 模式）。DAPO、失败、过期三个条件各自判定，命中任意一个就淘汰，没有先后：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：一个 GRPO 组在 verl ReplayBuffer 里的去向（async 模式）：三个淘汰条件各自判定、各记一类计数，取并集淘汰并补发
flowchart TB
    G["<b>生成侧</b><br/>• 每条轨迹写进 TransferQueue，标签 success<br/>• G 条都结束，prompt 键标 finished / failure"]
    T{"组内 G 条都到终态？"}
    C["<b>三个条件各自判定</b><br/>• DAPO：finished 组内 reward 全同<br/>• 失败：组的状态是 failure<br/>• 过期（drop）：finished 组跨越版本数 > 阈值"]
    U{"命中任意一条？"}
    EV["<b>淘汰</b><br/>• 按原因记 filter_groups / rollout_failure / off_policy 计数<br/>• refill_fn 按淘汰的组数补发，一组只补一次"]
    OK["<b>可取</b><br/>够 B 个组 → 一个训练 batch"]
    G --> T
    T -- "否：等最慢的那条" --> G
    T -- "是" --> C
    C --> U
    U -- "是" --> EV
    U -- "否（wait 策略下过期也不丢）" --> OK
    EV -. "补发的 prompt 重新生成" .-> G
```

wait 策略不在这里丢组，而是在取样时检查在飞的组：有组的版本跨度到了阈值，就先阻塞、等它完成。sync 模式下没有过期这一条，失败组默认保留、缺的位置 padding。图里每条进"淘汰"的边都会改变训练 batch 的分布，而且是单向的：DAPO 筛掉太难和太简单的 prompt，失败与 drop 筛掉更长、更慢的轨迹。

![样本缓冲的键、标签与值：淘汰补发前后](/img/in-post/async-rl-replay-buffer-keys.svg)

**说明**：

- 键有两种：`{uid}` 是 prompt 键（标签里 `is_prompt` 为真），它的 `status` 就是组的状态；`{uid}_{session_id}_{index}` 是轨迹键，`status` 只有 `success`。归组就是取轨迹键里第一个 `_` 之前的部分。
- 红色两组被淘汰：u1 的跨度是 `global_steps − 组的 global_steps + 1` = 9，超过阈值；u3 是 `failure`。淘汰把 prompt 键与全部轨迹键一起清掉，值也随之删除。
- `refill_fn` 的参数是全部被淘汰的组的个数，同一组命中多个条件只补一次；新 prompt 以 `pending`、当前 `global_steps` 登记。
- u4 的一条轨迹已经写入，但 u4 仍是 `running`，不可取。
- 图底部的 `KVBatchMeta` 只带键与标签；取走 u2 时它的 prompt 键被清掉，两条轨迹的值仍留在存储单元里。

### 2. 补发与预热

淘汰一个组就要补发一个 prompt 让生成侧补上，否则缓冲会空。verl 的 `refill_fn` 由训练器注入、按需从流式 dataloader 取 prompt（`data.gen_batch_size`，异步模式下固定为 1，补几个取几个） 提交给 agent loop。开训前先投 `num_warmup_batches` 个 batch 的 prompt（默认 1，可以写小数）让缓冲有存货——预热的量决定第一步的等待与初始 staleness：投得多，训练器第一步不用等，但这些样本都是版本 0 生成的、会被后面几步陆续用掉、staleness 逐步升到 warmup 的批数。

### 3. 顺序效应

meituan 的消融（`require_batches` 1 / 2 / 4，即训练器每次取 1 / 2 / 4 个 mini-batch）里，取得越少（越接近纯流式）**回答长度越长、训练越不稳定**，400 步时间反而更长。原因是流式取样按完成顺序——**先完成的是短回答**——训练器最先训到的一批系统性地短，优势的组内归一化在"短的一批"与"长的一批"之间交替，训练信号带上了长度的周期性。一次取多个 mini-batch 打乱顺序能缓解。这是缓冲区设计里的第三个偏置来源：不是淘汰，是**顺序**。

### 4. 变长 global batch

同步形态下一步的 batch 是固定的 $$B \times G$$ 条；异步下取满 $$B$$ 个终态组就走，但组的**token 数**差别很大（都是短回答的组 vs 都打满 $$L_{max}$$ 的组）。训练侧按 token 数打包 micro-batch（verl 的 `use_dynamic_bsz`、`ppo_max_token_len_per_gpu`），一个 mini-batch 的训练时间随 token 数波动——这让"同步间隔 $$T_{int}$$"本身也是波动的，反过来影响 staleness 的分布。`_balance_batch` 在 DP rank 之间按序列长度均衡，避免一个 rank 拿到全部长回答。

## 七、异步下的权重同步

### 1. 频率

[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)算过 rollout 池的空转比例 $$T_{sync} / (k T_{mb} + T_{sync})$$，$$T_{sync}$$ 是一次同步的耗时，$$T_{mb}$$ 是一个 mini-batch 的训练时间。异步下 $$k$$（`parameter_sync_step`）是 staleness 与效率的直接旋钮：

{: .async-rl-table}
| k | 同步间隔（32B，T_mb = 60 s） | 典型 staleness（8K 回答） | rollout 空转（同步 15 s） | rollout 空转（增量 6 s） |
|---|---|---|---|---|
| 1 | 60 s | 2–3 | 20% | 9% |
| 2 | 120 s | 1–2 | 11% | 5% |
| 4 | 240 s | 0–1 | 6% | 2% |

Table: 频率

注意方向：**$$k$$ 越大、同步越少、staleness 越小**——因为 staleness 按版本数计，同步少版本就少；但每个版本之间的参数变化更大（$$k$$ 个 mini-batch 的更新），"一步的 staleness"变得更重。两种计法都要看：版本数（verl 的阈值）与参数距离（没有现成指标，可以用 $$\pi_{prox}$$ 与 $$\pi_{behave}$$ 的 KL 近似）。

### 2. 在飞请求

同步时推理引擎的处理是部分 rollout 那一套：abort → 收权重 → resume。

**说明**：

- **abort 的粒度**：verl 是全部实例一起 abort（`abort_replicas()`），同步完一起 resume；也可以**滚动更新**——实例轮流 abort / 更新 / resume，同一时刻只有一部分实例停，代价是实例间版本不一致（见下）。
- **续接的重 prefill**：第三章算过，8B 场景每次同步约 0.25 EFLOP，一步 4 次合计约 15%。
- **负载均衡器的 sticky session**：多轮 Agent 的请求要回到同一个实例（前缀缓存在那里），abort 后重提可能被路由到别的实例，verl 的 `FullyAsyncLLMServerClient` 带重试、`separate_async` 打开 `hybrid_rollout.enable_switch` 后，训练卡上的 hybrid 推理实例每次加入 rollout 时，会把自己注册进负载均衡器并清掉 sticky 映射，让请求重新分到各实例。

### 3. 实例间的版本混合

滚动更新或部分实例更新失败时，同一时刻不同实例持有不同版本——样本的 staleness 不再只由时间决定，还由"落在哪个实例上"决定。verl 的 hybrid 切换（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）里 hybrid 实例激活时要先同步权重，就是为了不让它们带着旧版本加入。**每个实例的当前版本**应该是一个可观测量（`set_global_steps` 落在每个 server 上），[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的排障表里"权重同步漏了一部分"就是从这里看出来的。

第二章「权重版本时间线」一图里的两条短回答就是这种情形：同一时刻提交，落在已经换完权重的实例 1 上落后 0，落在还没轮到的实例 3 上落后 1。

## 八、verl 与 AReaL 的实现

### 1. verl 的落点

{: .async-rl-table}
| 机制 | 落点 | 配置 |
|---|---|---|
| staleness 上限 | ReplayBufferAsync._stale_terminal_keys（drop） | trainer.v1.sampler.max_off_policy_threshold（8） |
| ^^ | ReplayBufferAsync._has_enough_samples（wait 阻塞） | trainer.v1.sampler.max_off_policy_strategy（drop \| wait） |
| 部分 rollout | CheckpointEngineManager.update_weights：abort → … → resume；agent loop 续接 | colocate_async / separate_async 内置 |
| decoupled PPO | PPOTrainerSeparateAsync._compute_old_log_prob：save/restore_model_from_cpu | algorithm.rollout_correction.bypass_mode=false |
| 不重算 / 用推理侧 logprob | 同上 bypass 分支；actor.use_rollout_log_probs | bypass_mode=true |
| TIS / MIS | rollout_corr_helper.py 的 compute_rollout_correction_weights / compute_rollout_rejection_mask；core_algos 的 policy loss 乘上 rollout_is_weights | rollout_correction.rollout_is / rollout_is_threshold / rollout_rs |
| 不一致监控 | verl/utils/debug/metrics.py | training/rollout_logprobs_diff_\*、training/rollout_probs_diff_\* |
| 缓冲淘汰矩阵 | ReplayBuffer._evict_terminal_groups / _dapo_filtered_keys | algorithm.filter_groups.\*；sync_refill_failed_groups |
| 流式补发 | ReplayBuffer.refill_fn ← trainer._add_prompts_to_generate | data.gen_batch_size；num_warmup_batches |
| 同步频率 | PPOTrainerSeparateAsync.on_step_end：每个训练 step 末同步一次；一个 step 含 k 个 mini-batch | trainer.v1.separate_async.parameter_sync_step |
| 异步 checkpoint 恢复 | PPOTrainer._save_checkpoint / _load_checkpoint：连 TransferQueue 一起存取；_reissue_inflight_prompts：恢复时重发 pending / running 的 prompt，保留 finished | — |

Table: 异步机制在 verl 源码中的落点与配置

最后一行是异步系统特有的：checkpoint 里不只有训练状态，还有缓冲区（已完成的样本）与在飞的 prompt；恢复时已完成的保留、在飞的重发（用恢复后的权重重新生成）。[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的 RL 状态 checkpoint 回到这里。

### 2. AReaL：准入控制而不是消费淘汰

AReaL 只有异步一种形态（论文标题里的 "Large-Scale Asynchronous RL"），它的设计与 verl 有一个结构性分歧：**staleness 在哪里控制**。

- verl 在**消费端**控制：请求一律提交给推理实例，样本完成后进缓冲，训练器取样时检查跨越的版本数，超了就 drop 或 wait。生成侧不知道 staleness 这回事。
- AReaL 在**准入端**控制：rollout controller 数着已接收和在飞的样本，总数不能超过 `(max_head_offpolicyness + 当前版本 + 1) × 一个 batch 的样本数`（`areal/infra/staleness_manager.py`），到了上限新请求就等着，训练每推进一个版本放开一个 batch；配合 interruptible generation 让在飞的请求随版本推进续接。例：上限 2、batch 256、当前版本 5，总共只放行 8 × 256 = 2048 条，前 5 个版本训掉 1280 条，剩下最多 768 条在飞或排队，正好够训 3 步，最后一批被训到时版本是 7，落后不超过 2。缓冲里的样本 staleness 由此被**上界**住，不需要事后 drop——也就没有第二章的长度偏置。

两种做法的交换：准入控制让生成侧的并发随训练进度起伏（训练跟不上时，放行的样本数到了上限，新请求被卡住，推理实例可能空转），消费淘汰让生成侧满负荷但会浪费被 drop 的算力并引入偏置。AReaL 的另一半是 decoupled PPO：代码默认关，官方的 GRPO 示例配置都打开（`use_decoupled_loss: true` 要求 `recompute_logprob: true`，即三份 logprob）；verl 的 `bypass_mode` 默认 `false`，三份 logprob 都算，但 `rollout_is` 默认不设，那个重要性权重要自己打开才乘进损失。[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)对照两个框架时会回到这一点：**AReaL 把异步的正确性当作主线设计，verl 把它当作 v1 trainer 的一种模式**——前者在异步上更干净，后者在同步 / 共置 / 分离之间切换更自由。

![staleness 在样本通路的哪个位置拦：verl 在消费侧，AReaL 在生成侧](/img/in-post/async-rl-evict-vs-admission.svg)

**说明**：

- 两半是同一条通路：prompt 队列、推理实例、样本缓冲、训练器；红框是拦截点。
- verl：prompt 一律提交，过期的组照样生成完、进了缓冲，到 `ReplayBuffer.sample` 取样时才被淘汰，`refill_fn` 再按淘汰的组数补发新 prompt。浪费的是已经算完的回答，被丢的多是长回答。
- AReaL：rollout controller 在提交时看已放行的样本数，超过 `max_head_offpolicyness` 与当前训练版本算出的上限就不放行，训练推进一个版本再放开一个 batch。被拦的请求留在队列里，没有东西被丢；浪费的是推理实例空着的并发。
- 进了缓冲的样本，verl 一侧要到取样时才知道过没过期，AReaL 一侧的落后已有上界。

### 3. slime 与 meituan 实现的位置

slime 的异步是换一个 rollout 函数（`--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async`）：后台线程一直保持固定数量的在飞轨迹，被中断的组退回 Data Buffer 等新权重重做。它记 `staleness/{mean,max}`，但不设上限、不按版本淘汰，只能用 `--buffer-sort-by-staleness` 调取样顺序。meituan 的 `fully_async_policy` 现在在 verl-recipe 仓库，说明里写明旧启动脚本固定在 verl v0.9.1；它的 `staleness_threshold`（比例）与 `partial_rollout` 开关、`trigger_parameter_sync_step` 在 v1 里对应为 `max_off_policy_threshold`（版本数）、内置部分 rollout、`parameter_sync_step`。读那份文档的实验数字时对上参数名即可。

## 九、本文小结

### 1. 要点回顾

- 异步的代价"样本过期"是三个东西：**staleness**（时间上的 off-policy）、**训推不一致**（实现上的 off-policy，同步形态下也有）、**缓冲淘汰**（筛选上的分布偏移）。它们在 reward 曲线上不可分，在事前记录的信号上可分；按信号排查的诊断表在[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)。
- staleness 与回答长度正相关（长回答生成慢），所以 `drop` 策略系统性地丢长回答；`wait` 不丢长回答但训练器要等；部分 rollout 让同步不用等长回答写完、后写的段更新，但整条的跨度不变，治不了 drop 的偏置，代价是续接时对已生成前缀**重 prefill**（8B 场景一次同步是一步 FLOP 的 4%，4 次合计约 15%）与**分段的 π_old**（强制用推理侧 logprob）。
- 公开消融：$$s \le 2$$–4 配修正基本无损（AReaL、verl-recipe 的 fully_async），再往上时间收益递减；换任务要重验。
- 算法修正的系统要求是 logprob 的份数：重算（2 份，修不一致不修 staleness，部分 rollout 下不成立）、不重算（2 份，修 staleness 不修不一致）、decoupled PPO（3 份：behave / prox / θ，两者都修）；verl 的 decoupled 靠每个 mini-batch 把权重在 CPU 快照间切换实现。
- 训推不一致的来源按量级：浮点顺序与 kernel（$$10^{-3}$$，无害）、采样实现、FP8（$$10^{-2}$$ 起）、MoE 路由翻转（不连续，单 token 可到 1 以上）；修正是 token 级的 TIS（截断）或 MIS（屏蔽），MoE 另有路由回放；`rollout_logprobs_diff` 要在同步形态下就开着作基线。
- 缓冲的四类筛（drop / wait、DAPO、失败）各有偏置方向且比例随训练变化；补发与预热决定初始 staleness；流式的**完成顺序**（先短后长）本身是第三种偏置。
- 同步频率 $$k$$：越大同步越少、版本数意义的 staleness 越小、但每版本的参数变化越大；rollout 空转 $$T_{sync} / (k T_{mb} + T_{sync})$$（$$T_{sync}$$ 是一次同步的耗时）；实例间版本混合要把每实例版本做成可观测量。
- verl 在消费端控制 staleness（drop / wait），AReaL 在准入端控制（`max_head_offpolicyness` 阻塞新请求），示例配置里打开 decoupled loss——异步的正确性一个是模式、一个是主线。

### 2. 速查表

- **staleness**：s = 训练版本 − 生成版本 ≈ ⌊(生成用时 + 缓冲等待) / T_int⌋，T_int 是同步间隔；长回答 s 更大
- **上限**：verl max_off_policy_threshold（版本数，8，drop / wait）· AReaL max_head_offpolicyness（准入，2–8）· meituan staleness_threshold（比例，< 1）
- **部分 rollout**：重 prefill = 2N × Σ 已生成 token（8B 场景每次同步 ~4%，一步 4 次 ~15%）· 不改变整条的版本跨度· π_old 逐 token 记录、分段版本
- **decoupled PPO**：w = π_prox/π_behave（无梯度）× clip(π_θ/π_prox)；3 份 logprob；verl 用 CPU 快照切换实现
- **不一致**：$$\lvert\Delta\log\pi\rvert$$ dense bf16 1e-3 · FP8 1e-2 · MoE 路由翻转 ≫ · TIS: min(w, 2) · MIS: 越界屏蔽
- **缓冲**：以 GRPO 组为单位；淘汰 = drop / wait · DAPO · failure；补发 refill；预热 num_warmup_batches；先短后长的顺序效应
- **同步频率**：k = parameter_sync_step；rollout 空转 = T_sync / (k·T_mb + T_sync)，T_sync 是一次同步的耗时
- **必记信号**：生成版本、采样时的逐 token logprob、分段边界事后补不上，要随样本存；完整的指标清单与诊断表见[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)

### 3. 下一篇

本篇的长尾来自回答长度的方差；《Agentic rollout》的长尾来自**环境**。多轮 Agent 训练里一条轨迹是模型与工具交替几十轮，其中八成 token 是环境返回的，一轮工具调用几毫秒到几分钟，几千个沙箱容器同时在跑测试——rollout 不再是"推理引擎批量生成"，而是一个由 LLM 服务、工具网关、沙箱集群、reward 服务组成的分布式系统，异步在这里从优化变成必需，而沙箱执行到一半时又不能中断：

> **500 个代码任务 × $$G = 8$$ × 20 轮，每轮跑一次几十秒的测试。一步 rollout 要多少次容器执行、多少 CPU·小时、并发多少个沙箱才能在 30 分钟内完成？GPU 这一侧在这 30 分钟里做了什么？**

《Agentic rollout》——多轮、工具、沙箱与环境服务。

**实践建议**：在 8 卡上用 `colocate_async` 跑一个小模型的 GRPO，`max_off_policy_threshold` 取 1 / 2 / 4 / 8 各跑 50 步，每次记下 `training/rollout_logprobs_diff_mean`、`off_policy/evicted_samples_staleness/mean`、被 drop 的组数、被训练样本的平均长度与 reward 曲线；再把推理侧换成 FP8 重跑阈值 2 那一档，看 `rollout_logprobs_diff` 涨多少、reward 差多少——这两组数据放在一起，就是[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)里那张诊断表在你的配置下的基线。

## 十、自测

1. staleness 为什么与回答长度正相关？这让 `drop` 策略产生什么偏置？

   <details markdown="1"><summary>答案</summary>

   长回答生成时间长，期间权重更新了更多次，$$s$$ 更大；`drop` 丢掉 $$s$$ 超阈值的样本就系统性地丢长回答——训练分布偏短，模型学会写短。`wait` 不丢长回答但训练器要等；放宽阈值能少丢一些。部分 rollout 不解决这个偏置：跨度从 prompt 提交时算起，续接几次都不变。

   </details>

2. 部分 rollout 付出什么代价？为什么 $$\pi_{old}$$ 必须用推理侧的 logprob？

   <details markdown="1"><summary>答案</summary>

   续接时对已生成的前缀重 prefill（8B 场景每次同步约 0.25 EFLOP，一步 4 次合计约 15%）；一条回答的不同段由不同版本生成，训练侧重算的 $$\pi_{old}$$ 只能是一个版本——分段的 behave 策略只有推理侧逐 token 记录的 logprob 才对。

   </details>

3. decoupled PPO 需要哪三份 logprob？各来自哪？重要性权重怎么写？

   <details markdown="1"><summary>答案</summary>

   $$\pi_{behave}$$（生成时的版本，推理侧记录）、$$\pi_{prox}$$（这一步第一个 mini-batch 开始时的版本，verl 存成 CPU 快照，后面的 mini-batch 切回去算）、$$\pi_\theta$$（当前参数）；$$w = \pi_{prox} / \pi_{behave}$$（无梯度，staleness 与训推不一致都在这个比值里修正）× $$\text{clip}(\pi_\theta / \pi_{prox})$$（PPO 的信任域，只限制本轮自己走的步子）。

   </details>

4. 逐 token 的 logprob 差在 dense bf16、FP8、MoE 上各是什么量级？能直接用 `rollout_probs_diff` 读这些量级吗？

   <details markdown="1"><summary>答案</summary>

   文中给出的 logprob 差量级是 dense bf16 约 $$10^{-3}$$（浮点顺序）、FP8 $$10^{-2}$$ 起，MoE 路由翻转时单 token 可超过 1。后两类要重点检查 TIS（$$\min(w, 2)$$ 截断）、MIS（越界屏蔽）或路由回放。不能直接用 `rollout_probs_diff` 读这些量级：它统计的是概率差，范围在 0–1；要看的是 `rollout_logprobs_diff_{mean,max}`。

   </details>

5. 流式异步里“先短后长的完成顺序”为什么本身是一种偏置？补发与预热管什么？

   <details markdown="1"><summary>答案</summary>

   同一批 prompt 的短回答先完成先进缓冲、先被训练，长回答后到——每个 mini-batch 的长度分布不是总体分布，且长回答的 $$s$$ 更大；补发（refill）保持缓冲里 prompt 的覆盖，预热（`num_warmup_batches`）让初始 staleness 不为零就开始训。

   </details>

[^q0]: 三处。**时间（staleness）**：样本由 $$k$$ 步前的权重生成，$$\pi_{old} = \pi_{\theta_{t-k}}$$；$$s \approx \lfloor(\text{生成用时} + \text{缓冲等待}) / T_{int}\rfloor$$（$$T_{int}$$ 是同步间隔），与回答长度正相关，8B 推理场景 $$T_{int} \approx 150$$ s 时 2K / 8K / 32K 的回答典型 $$s$$ 是 0 / 1 / 4。**实现（训推不一致）**：同一份权重，推理引擎与训练器算出的 $$\log \pi$$ 不同，逐 token 差在 dense bf16 上约 $$10^{-3}$$、FP8 $$10^{-2}$$ 起、MoE 路由翻转时单 token 可到 1 以上；这一处同步形态下也有。**筛选（缓冲淘汰）**：过期 drop、DAPO 过滤、失败组淘汰让训练分布不等于生成分布，其中 drop 系统性地丢长回答；流式的完成顺序（先短后长）是另一种偏置。详见[第二章](#二staleness)、[第五章](#五训推不一致)、[第六章](#六样本缓冲)。
[^q1]: **多记**：每条样本的生成版本与训练版本、采样时的逐 token $$\log \pi_{rollout}$$、部分 rollout 下的版本范围（verl 记 `min_global_steps` / `max_global_steps`，不记逐段版本）、上一版权重的 CPU 快照、组在缓冲里的状态、在飞未完成的轨迹、三类淘汰计数（总览「一条样本身上要带着什么」那张表的十样东西）；版本号、采样时的 logprob、分段边界过了那一刻就补不上。存储上每 token 一个 fp32 logprob 加版本号，8K 序列 40 KB，一步几百 MB。**多算与代价**：部分 rollout 每次同步都要对被中断序列的前缀重 prefill，8B 推理场景每次约 0.25 EFLOP，一步同步 4 次合计约 15%；重算 old_log_prob 多付 $$2N$$ 的前向（一步 FLOP 的六分之一），修不一致、不修 staleness，部分 rollout 下不成立；不重算多付 0，修 staleness、不修不一致；decoupled PPO 要三份 logprob（behave / prox / θ），verl 的实现第 0 个 mini-batch 把参数分片存到 CPU、之后每个 mini-batch 一次 D2H 两次 H2D（32B、fp32 参数每卡约 16 GB，约 2 s），两处都修；TIS / MIS 用推理侧与训练侧两份 logprob 逐 token 相比，MIS 在 MoE 上要丢 1–5% 的 token；`wait` 不丢长回答，代价是训练器等。详见[第一章](#一总览)、[第三章](#三部分-rollout)、[第四章](#四算法修正的系统要求)、[第五章](#五训推不一致)。
