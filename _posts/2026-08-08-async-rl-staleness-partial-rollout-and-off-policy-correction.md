---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（08）：异步与 off-policy——把同步的墙拆掉之后要补什么"
subtitle: "Asynchrony and Off-Policy: What You Owe After Tearing Down the Synchronization Wall"
tags: [RL, verl, AReaL, GRPO, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文以 verl v0.10.0、AReaL v2.1.2、slime v0.4.0 为准，它们发布于本文日期之后；meituan 的 `fully_async` 在 verl-recipe（提交 `fa64d1c`），跑在 verl v0.9.1 上。

<style>
.post-container .table-responsive .async-rl-table th,
.post-container .table-responsive .async-rl-table td { white-space: normal; overflow-wrap: anywhere; }
.post-container .table-tools-anchor:has(> .async-rl-table) > .table-tools {
  position: static; width: max-content; margin: 0 0 16px auto; opacity: 1;
}
</style>

[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的结论是：异步让生成和训练同时跑，长尾不再挡路，一步的墙钟从 12 分钟降到 5 分钟。代价是训练用的样本不再来自当前策略。

换成异步后最常见的情形是：每步快了，reward 曲线却涨得慢了。原因有三个，在 reward 曲线上看起来一样：

- **样本过期**（staleness）：训练已经到第 $$t$$ 步，样本是第 $$t - k$$ 步的权重生成的。
- **训推不一致**：同一份权重，推理引擎和训练器算出的概率不相等。同步时也有，异步把它放大。
- **样本被筛过**：过期的、失败的、全对全错的组被丢掉，剩下的样本偏向短回答、中等难度。

要把三者分开，只能靠**事前记录**：样本是哪一版权重生成的、采样时的概率是多少，过了那一刻就补不上。本篇讲三处偏离各自从哪来、要记什么、怎样修正。

本篇的核心问题：

> **同步的墙拆掉之后，进入训练的样本在哪几处偏离了当前策略？[^q0] 为了量出并修正每一处，系统要多记什么、多算什么，各付多少代价？[^q1]**

算法层面只讨论系统要为修正提供什么，不评价各种修正的效果优劣，那是[《后训练》](/post-training-from-sft-to-verifiable-rewards.html)系列的事。

## 一、总览

本篇先回答旧样本为什么还能用，再逐个看三处偏离。前两处（过期、训推不一致）都体现为概率不同，用同一个权重修正；第三处是样本被筛掉，权重修不了，要靠淘汰规则。最后看框架里怎样实现。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先讲旧样本凭什么能用，再讲概率在哪两处变了、怎样一起修正，最后是被筛掉的样本与框架实现
flowchart TB
    C2["<b>旧样本为什么还能用：重要性采样（第二章）</b><br/>• 采 10 次手算：直接平均 1.4，加权后回到 2<br/>• 权重越散，结果越不稳"]
    subgraph G["样本的概率在哪两处偏离了当前策略（第三到五章）"]
        direction TB
        C3["<b>偏离一：staleness（第三章）</b><br/>• 长回答更容易过期<br/>• drop 与 wait<br/>• 同步频率 k"]
        C4["<b>部分 rollout（第四章）</b><br/>• 一条回答跨版本续接<br/>• 代价：重 prefill、分段的 π_old<br/>• 实例间的版本混合"]
        C5["<b>偏离二：训推不一致（第五章）</b><br/>• 同一份权重，两边算出的 logprob 不同<br/>• 同步形态下也在<br/>• MoE 的路由翻转"]
        C3 -->|"同步不想等长回答写完"| C4
        C4 -->|"版本相同，两边就一样吗"| C5
    end
    C6["<b>修正（第六章）</b><br/>• 同一张 5 个 token 的表走到底<br/>• 不重算、重算、decoupled、TIS、MIS<br/>• verl 默认是哪一种<br/>• 让两边逐位一致"]
    C7["<b>偏离三：样本缓冲（第七章）</b><br/>• 四类淘汰各偏向谁<br/>• 补发与预热、完成顺序"]
    C8["<b>框架里怎样实现（第八章）</b><br/>• 一条样本要带着什么<br/>• verl 在消费端拦，AReaL 在准入端拦<br/>• DeepSeek-V4.1 的共置异步"]
    C2 -->|"权重要乘多少，看偏离从哪来"| C3
    C5 -->|"两处偏离合成同一个权重"| C6
    C6 -->|"权重修不了的：样本被筛掉了"| C7
    C7 -->|"落到代码"| C8
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    classDef d fill:#f5f5f5,stroke:#616161;
    class C2,C6 a;
    class C3,C4,C5 b;
    class C7 c;
    class C8 d;
```

**说明**：

- **重要性采样**：给旧样本乘一个权重，就能当新策略的样本用；权重太散时不行（[第二章](#二旧样本为什么还能用重要性采样)）。
- **staleness**：样本落后几个版本，由生成用时和同步间隔决定，长回答落后得多（[第三章](#三偏离一staleness)）。
- **部分 rollout**：一条长回答中途换权重继续写，同步就不必等它；代价是重新 prefill，以及一条回答里有几种旧策略（[第四章](#四部分-rollout一条回答跨版本续接)）。
- **训推不一致**：kernel、精度、MoE 路由让两边的 logprob 不同（[第五章](#五偏离二训推不一致)）。
- **修正**：五种做法用同一组数各算一遍（[第六章](#六修正同一组-token-走完五种做法)）。
- **样本缓冲**：哪些样本被丢、谁先被训到，都会改变训练数据的分布（[第七章](#七偏离三样本缓冲)）。
- **实现**：verl、AReaL、slime、DeepSeek-V4.1 各在哪里控制（[第八章](#八框架里怎样实现)）。

### 1. 三处偏离在哪

![异步形态下三处偏离出在哪：两份权重的版本差、两份 logprob、样本缓冲的淘汰](/img/in-post/async-rl-three-offpolicy-sources.svg)

**说明**：

- 底图是[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)的三个作业加两次同步；异步形态下，同步 ① 中间多了样本缓冲。
- 偏离 1（时间）：推理引擎的权重副本是 $$\theta_{t-k}$$，训练器已经是 $$\theta_t$$。
- 偏离 2（实现）：推理引擎的 $$\log \pi_{rollout}$$ 与训练器重算的 $$\log \pi_{train}$$ 不同。
- 偏离 3（筛选）：过期丢弃、DAPO 过滤、失败组淘汰，改变了进入训练的样本分布。

### 2. 每一处要记什么、怎样处理

{: .async-rl-table}
| 偏离 | 机制 | 大小 | 事前要记的信号 | 处理 |
|---|---|---|---|---|
| staleness | 样本由 $$k$$ 步前的权重生成 | 随 $$k$$、学习率、步内更新次数增长 | 每条样本的生成版本和训练版本<br/>staleness 分布<br/>被 drop 样本的长度与全体的对比<br/>clip 触发比例 | staleness 上限（drop / wait）<br/>重要性权重<br/>同步频率<br/>缩短生成用时和缓冲等待 |
| 训推不一致 | 两边的 kernel、精度、求和顺序、MoE 路由不同 | dense 每 token 约 1e-3<br/>MoE 1e-2 起 | 逐 token 的 logprob 差：均值、最大<br/>序列级比值的分布<br/>MoE 专家的命中一致率 | 重算旧策略 logprob<br/>TIS / MIS<br/>统一精度（FP16）<br/>让两边逐位一致 |
| 缓冲淘汰 | DAPO 过滤、失败组、过期 drop、补发 | 取决于过滤比例 | 每类淘汰的计数<br/>被淘汰组的 reward、长度分布<br/>缓冲深度<br/>被训样本与生成样本的长度对比 | 调阈值<br/>wait 代替 drop<br/>按 reward 分层监控 |

Table: 三处偏离的机制、要记的信号与处理

三个原因在 reward 曲线上分不开，在这些信号上可以：

1. **staleness 涨，不一致和淘汰不变**：先查生成用时与缓冲等待，再查参数变得有多快；
2. **同一份权重下的不一致涨**，尤其是换了 FP8 或 MoE 之后：是实现的问题，同步形态下也会有；
3. **淘汰计数涨、被训的样本变短**：是规则在筛数据，不是系统在过期。

按这些信号逐步排查的顺序，在[《配置、可观测与排障》的「同步换成异步后 reward 变缓」一节](/rl-post-training-configuration-observability-and-troubleshooting.html#3-同步换成异步后-reward-变缓)。

### 3. 本文的章节安排

{: .async-rl-table}
| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 重要性采样 | 旧策略的样本凭什么能训新策略，什么时候不行 |
| 三 | staleness | 样本落后几个版本由什么决定，超了怎么办 |
| 四 | 部分 rollout | 一条回答怎样跨版本续写，代价是什么 |
| 五 | 训推不一致 | 同一份权重为什么两边算出的概率不同，差多少 |
| 六 | 修正 | 五种做法各修了什么，框架默认是哪一种 |
| 七 | 样本缓冲 | 哪些样本被丢掉，谁先被训到 |
| 八 | 框架里怎样实现 | 样本上要带什么，上限在哪里拦 |
| 九 | 小结 | 要点、速查表 |
| 十 | 自测 | — |

Table: 本文的章节安排

## 二、旧样本为什么还能用：重要性采样

训练要的是「当前策略写出的回答，平均能得多少分，怎样让它更高」。手上的回答却是旧策略写的。**重要性采样**（importance sampling）解决这个问题：给每个样本乘一个权重，就能用旧策略的样本估计新策略的平均值。

### 1. 采 10 次，手算一遍

某个位置只有两个选择，A 和 B。旧策略选它们的概率是 0.8 和 0.2，新策略各 0.5；选 A 得 1 分，选 B 得 3 分。新策略的平均分是 $$0.5 \times 1 + 0.5 \times 3 = 2$$。

现在只有旧策略采的 10 次，怎样得到 2？

![用旧策略的 10 次采样估计新策略的平均奖励](/img/in-post/async-rl-importance-sampling.svg)

**说明**：

- 旧策略很少选 B，10 次里只有 2 次。直接平均得 1.4，这是旧策略的平均分，不是新策略的。
- 新策略选 B 的概率是旧策略的 $$0.5 / 0.2 = 2.5$$ 倍，所以每个 B 当 2.5 个算；选 A 是 $$0.5 / 0.8 = 0.625$$ 倍，每个 A 只当 0.625 个算。
- 乘上权重再平均：$$(8 \times 0.625 + 2 \times 7.5) / 10 = 2$$，回到新策略的真值。

写成公式，权重就是同一个动作在两个策略下的概率之比：

$$w = \frac{\pi_{new}(a)}{\pi_{old}(a)}, \qquad \mathbb{E}_{a \sim \pi_{new}}[r(a)] = \mathbb{E}_{a \sim \pi_{old}}[w \cdot r(a)]$$

展开就能看出等号为什么成立：$$\sum_a \pi_{old}(a) \cdot \frac{\pi_{new}(a)}{\pi_{old}(a)} \cdot r(a)$$，旧策略的概率被约掉了。

放到语言模型里，动作就是采到的那个 token，$$r$$ 换成 PPO 目标里这个 token 的那一项。系统要做的是**把分母记下来**：采样那一刻，这个 token 的概率是多少。

### 2. 权重越散，结果越不稳

上面的例子里旧策略还算常选 B。换一个旧策略：A 0.99、B 0.01，采 100 次平均只有 1 个 B，它的权重是 $$0.5 / 0.01 = 50$$，99 个 A 的权重各约 0.505，加起来也是 50。结果的一半押在这一个样本上：碰巧采到 0 个 B 或者 2 个 B，估计就差很远。

**有效样本数**（effective sample size）把这件事量化，相当于「这批加权样本抵得上多少个不加权的样本」：

$$n_{eff} = \frac{(\sum w)^2}{\sum w^2}$$

| 旧策略 | 样本 | 有效样本数 |
|---|---:|---:|
| A 0.8、B 0.2 | 10 | $$10^2 / 15.6 = 6.4$$ |
| A 0.99、B 0.01 | 100 | $$100^2 / 2525 \approx 4$$ |

Table: 两种旧策略下的有效样本数

旧策略离得越远，权重越散，样本越不值钱。所以样本过期要有上限：过期太多，修正在理论上仍然成立，实际上已经没有几个样本在起作用。verl 把它记成指标 `rollout_is_eff_sample_size`。

### 3. 整条序列的权重会失控

一条回答有几千个 token，整条回答的概率是逐个 token 相乘，权重也一样。假设新策略给每个 token 的概率都只比旧策略高 0.125%，单看哪个 token 都几乎没变：

| token 数 | 整条的权重 $$1.00125^n$$ |
|---:|---:|
| 1 | 1.00125 |
| 100 | 1.13 |
| 1000 | 3.5 |
| 8000 | 约 22000 |

Table: 每个 token 同向差 0.125% 时整条序列的权重

8000 个 token 乘出来是两万多倍，一条样本就压过整个 batch。这是每个 token 都往同一个方向偏的情形，例如推理侧用了量化。如果差值是均值为 0 的随机噪声，大部分会互相抵消：8192 个大小约 $$10^{-3}$$ 的差累起来只有约 $$10^{-3} \times \sqrt{8192} \approx 0.09$$，权重约 1.1。

所以框架里的修正多在 token 级，各 token 乘自己的权重。这样少算了前面 token 的影响，有一点偏差，换来稳定。序列级的权重也有（verl 的 `rollout_is=sequence`），要靠截断兜住。

> [!NOTE] Java 经验参照：读到旧快照
>
> 用 $$k$$ 步前的权重生成的样本，形式上很像 MVCC 下读到一个旧快照：读不阻塞写，吞吐就上去了。不同的是旧数据的性质。数据库里的旧快照是「正确但过时的事实」，想要新的就重读一次；这里的旧样本是**另一个策略的行为**，没有「重读」这个修法，只能乘一个权重折价。折价本身也有代价：权重太散，这批样本就白生成了。

## 三、偏离一：staleness

### 1. 落后几个版本

一条样本的 **staleness** $$s$$ 是训练它时的策略版本减去生成它时的策略版本。同步形态下 $$s$$ 恒为 0，一步流水恒为 1，流式异步下每条样本不同，是一个分布。

它由两段时间决定：生成用时 $$\tau$$ 和在缓冲里等待的时间 $$w_{wait}$$。这段时间里权重每隔 $$T_{int}$$ 同步一次，每同步一次，这条样本就落后一个版本：

$$s \approx \left\lfloor \frac{\tau + w_{wait}}{T_{int}} \right\rfloor$$

这是估算，实际的版本差要用记录的版本号算。8B 推理场景、异步形态下 $$T_{int} \approx 150$$ s（训练池 22 卡训完 8192 条约 600 s，分 4 个 mini-batch，每个训完同步一次）：

![权重版本时间线：训练器的 global_steps、三个推理实例的版本与长短回答的落后](/img/in-post/async-rl-weight-version-timeline.svg)

**说明**：

- 训练器每结束一步发起一次同步，推理实例记下的版本号就是那一步的 `global_steps`：第 3 步里权重从 v2 更新到 v3，这一步结束后实例才换成 v3。
- 长回答用时 600 s，跨过四次同步，四段分别由 v0–v3 生成，在 v4 时被取样：最旧的一段落后 4，最新的一段落后 1。
- 两条短回答同时提交，都只用 40 s：实例 1 已经换成 v2，落后 0；实例 3 还没轮到，用 v1 生成，落后 1。
- 样本生成完、下一次同步之前就被取走，落后才是 0。

### 2. 长回答更容易过期

同步间隔固定时，生成越久，跨过的同步越多。生成用时又和回答长度成正比：

{: .async-rl-table}
| 回答长度 | 生成用时 | 典型 staleness |
|---|---:|---:|
| 2K | 约 40 s | 0 |
| 8K（均值） | 约 150 s | 1 |
| 32K（$$L_{max}$$） | 约 600 s | 4 |

Table: 回答长度与 staleness（8B，每 token 约 18 ms，不计缓冲等待）

18 ms 是 KV 池只给到一半、并发较低时的速度。并发开满时每 token 约 36 ms，用时翻倍，32K 那一行的 staleness 从 4 变成 7。

**过期和回答长度绑在一起**，这是后面几个问题的根源：按过期程度筛样本，等于按长度筛。

### 3. 超过上限怎么办：drop 与 wait

verl 按 GRPO 组检查跨度：当前 `global_steps` 减去这组 prompt 提交时的 `global_steps` 再加 1。超过 `max_off_policy_threshold`，有两种策略：

- **drop**：完成的组跨度**大于**阈值就丢掉，再补发新的 prompt。
- **wait**：还在生成的组跨度一**达到**阈值就停止取样，等它完成，不丢。

{% include anim.html name="async-rl-staleness-partial-rollout-and-off-policy-correction-drop-wait-steps" title="同一批三个组在 drop 与 wait 下按 global_steps 推进的逐步演示（缩小为只跟踪 global_steps = 1 提交的 2K / 8K / 32K 三个组，阈值 2）" %}

阈值设成 2、策略用 drop，**32K 的回答几乎全部被丢**，训练看到的长度被截在 16K 左右。这不是随机丢样本。推理模型的训练目标之一就是学会更长的思维链，这个偏置直接和目标相反。

wait 不丢长回答，但训练器要停下来等，等的就是长尾，异步的收益又还回去一部分。两种策略的比较符差一个等号：wait 早一步拦住，组完成后被取走时，跨度正好等于阈值。

除了换成 wait，还可以放宽阈值（8 而不是 2），接受更大的 staleness，靠第六章的权重修正。第四章的部分 rollout 帮不上这个忙：续接几次，跨度都从 prompt 提交时算起。

> [!NOTE] 三个框架对上限的定义不同
>
> | 框架 | 配置 | 定义 | 默认或建议 |
> |---|---|---|---|
> | verl v1 | `trainer.v1.sampler.max_off_policy_threshold` | 一个组跨越的版本数上限，取样时检查 | 8；null 表示不控制 |
> | AReaL | `rollout.max_head_offpolicyness` | 样本被训练时允许落后的版本数，换算成放行的样本总数，提交时检查 | 0 是同步；建议 2–8 |
> | meituan fully_async | `async_training.staleness_threshold` | 过期样本占一个同步周期样本数的比例，一个周期最多生成 (1 + 比例) 倍的样本 | 小于 1；0 是同步 |
>
> Table: 三个框架对 staleness 上限的定义

### 4. 同步频率 k：版本数与参数变化两本账

$$k$$（verl 的 `parameter_sync_step`）是每训几个 mini-batch 同步一次权重。它直接决定 $$T_{int}$$，也就决定样本落后几个版本：

![同步频率 k 与一条 8K 回答落后的版本数](/img/in-post/async-rl-sync-frequency.svg)

**说明**：$$k$$ 越大，同步越少，**同一条回答落后的版本数越少**。图里的回答恰好从一次同步之后开始；从两次同步的中间开始，会再多落后一个版本。

| k | 同步间隔 | 落后的版本数（8K 回答） | rollout 空转（一次同步 15 s） | rollout 空转（增量同步 6 s） |
|---:|---:|---:|---:|---:|
| 1 | 60 s | 2–3 | 20% | 9% |
| 2 | 120 s | 1–2 | 11% | 5% |
| 4 | 240 s | 0–1 | 6% | 2% |

Table: 同步频率的影响（32B，训一个 mini-batch 60 s）

空转比例是 $$T_{sync} / (k T_{mb} + T_{sync})$$，$$T_{sync}$$ 是一次同步的耗时，$$T_{mb}$$ 是训一个 mini-batch 的时间，推导在[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。

落后的版本数少，不等于偏离小：$$k = 4$$ 时每个版本之间隔着 4 个 mini-batch 的更新，一个版本的差距更大。两本账都要看：

- **版本数**：verl 的阈值按它算；
- **参数变了多少**：没有现成的指标，可以用重算的 logprob 与采样时记下的 logprob 之差近似。

### 5. 落后几个版本还能训：公开的消融

- **AReaL 论文**（Fu 等 2025，arXiv 2505.24298）：不做修正时，staleness 从 0 增到 4–8，数学任务的最终准确率明显下降；加上 decoupled PPO，到 4 基本无损，8 略降。系统侧落后 4–8 个版本，已经足够让生成和训练完全重叠。同等卡数下，训练相对同步系统最高快 2.77 倍（1.5B–14B 的数学任务）。
- **verl-recipe 的 `fully_async_policy` 文档**（7B，128 卡，DAPO）：

  | `staleness_threshold` | 0 | 0.1 | 0.3 | 0.5 |
  |---|---:|---:|---:|---:|
  | 400 步的总时间（小时） | 25.9 | 20.0 | 17.3 | 17.4 |
  | AIME 准确率 | 0.26 | 0.30 | 0.29 | 0.31 |

  Table: fully_async 四档过期比例的时间与准确率

  0.3 与 0.5 时间几乎一样，作者注明「回答长度在训练中变化显著导致不稳定，需要进一步分析」。
- **一步流水**（$$s$$ 恒为 1）在多数报告里与同步没有差别。

合起来看：落后 2–4 个版本、配合修正，基本安全；再往上，省的时间越来越少，风险越来越大。这些都是数学任务上的结论，**换任务要重验**。Agent 任务的轨迹更长、reward 更稀疏，能容忍的 staleness 不同。

### 6. 三种计法，对阈值前先统一

「落后几个版本」在 verl 里有三个数。以时间线图里那条 32K 的回答为例：

| 指标 | 怎样算 | 这条回答 |
|---|---|---:|
| `trajectory_staleness` | `global_steps − 1 − max_global_steps`，看最新的一段 | 1 |
| `trajectory_staleness_worst` | `global_steps − 1 − min_global_steps`，看最旧的一段 | 4 |
| 跨度（和阈值比的是它） | `global_steps − prompt 提交时的 global_steps + 1` | 5 − 1 + 1 = 5 |

Table: verl 里三种落后的计法

跨度比最旧一段的落后多 1。前两个指标的前缀是 `training/off_policy/`，按训练 batch 统计均值、最大、最小。同一处还有 `trajectory_spans`，是一条轨迹用了几个版本，1 表示没有跨版本。

> [!WARNING] evicted_samples_staleness 不是训练 batch 的分布
>
> `training/off_policy/evicted_samples_staleness/{mean,max,min}` 只统计**因过期被淘汰的组**。看训练用的样本过期多少，要看 `trajectory_staleness`。

要另外记的：每条样本进缓冲的时间，被 drop 的组的长度分布，wait 阻塞的时间。版本号从哪来：权重同步成功后，推理实例由 `set_global_steps` 记下版本（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)），写轨迹时把它带进元数据。**版本号错一步，所有 staleness 统计都错一步。**

## 四、部分 rollout：一条回答跨版本续接

### 1. 机制：中断、换权重、接着写

同步权重时，总有回答写到一半。要么等最长的那条写完，要么把写了一半的扔掉。**部分 rollout** 是第三种做法：记下已经写的 token，换上新权重，从断点接着写。Kimi k1.5 的报告给出了这个机制，每一轮给一个 token 预算，超预算的序列暂停，下一轮继续；AReaL 叫它 interruptible generation；verl 是 `abort → update_weights → resume`。

![staleness 与回答长度：不做部分 rollout 与做部分 rollout](/img/in-post/async-rl-staleness-and-partial-rollout.svg)

**说明**：

- 上半：三条回答都在 v0 开始，越长的完成得越晚，跨过的同步越多，阈值 2 只拦住 32K 那一条。
- 下半：同一条 32K 的回答分四段写完，每段用当时最新的权重。同步不用等它，后三段的策略更新。
- **整条的跨度没有变小**：最早那段仍是 v0 写的，阈值 2 配 drop 时照样被丢。
- 每次续接前的深色窄条是重新 prefill（第 2 节）；一条回答的 token 分属四个版本（第 3 节）。

训练器随时有样本可训，不再被一条长回答挡住。[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)里 meituan 的实验从 1.6 倍提到 2.35 倍，最后一档就来自这里。

断点续写在 verl 里是客户端的一个循环。跟着 32K 那条看第一次中断：

![一条 32K 回答在同步时被中断，续接的请求里有什么](/img/in-post/async-rl-resume-request.svg)

**说明**：

- ① → ②：同步前推理引擎中断所有在飞的请求，返回已经写的 8192 个 token，`stop_reason` 是 `abort`。
- ② → ③：把已写的 token 接在 prompt 后面，剩余额度减掉 8192，等 1 秒再提交。对推理引擎来说，这是一条 prompt 很长的新请求。
- 旧权重算的 KV 在同步时全部清空，新请求要对 8704 个 token 重新 prefill。
- 四段写完，token 和 logprob 各自首尾相接，返回一条完整的回答。上层的 agent loop 感觉不到中断。

代码是 `FullyAsyncLLMServerClient.generate`，去掉多模态、路由等分支后：

```python title="verl v0.10.0 续接循环的主干（llm_server.py，有删节）"
while True:
    output = await super().generate(
        # !ref resume-prompt
        prompt_ids=prompt_ids + final_output.token_ids,
        sampling_params=sampling_params, ...)
    final_output.token_ids.extend(output.token_ids)
    # !ref resume-logprob
    final_output.log_probs.extend(output.log_probs)
    global_steps = output.extra_fields.get("global_steps")
    # !ref resume-version +2
    if min_global_steps is None:
        min_global_steps = global_steps
    max_global_steps = global_steps
    # !ref resume-budget
    sampling_params[limit_key] = original_max_tokens - len(final_output.token_ids)
    if output.stop_reason not in ("aborted", "abort"):
        break
    await asyncio.sleep(1)
```

- [已写的 token 拼到 prompt 后面](#resume-prompt)，[剩余额度相应减少](#resume-budget)。
- [各段的 logprob 直接相接](#resume-logprob)，每段都是当时那版权重算的，不重算。
- [版本只记两端](#resume-version)：中间经过哪几版，轨迹上看不出来。

### 2. 代价一：重新 prefill

一条在 8K 处中断的序列，续接时要重新 prefill 8K 个 token，花 $$2N \times 8\text{K}$$ FLOP。8B 场景分离部署（42 张卡生成，22 张卡训练）：

- 在飞的序列：每实例 92 条 × 42 个实例 ≈ 3900 条，平均已写 4K，合计 $$1.6 \times 10^7$$ 个 token；
- 一次同步：$$2 \times 8 \times 10^9 \times 1.6 \times 10^7 \approx 0.25$$ EFLOP，是一步 6.8 EFLOP 的 4%；
- 训完 8192 条要同步 4 次：约 1 EFLOP，占 15%。

prefill 能把算力用满，一次十几秒。**单次不大，但每次同步都付**，同步越频繁付得越多。同步频率不能无限调高，这是一个原因；另一个是同步本身让 rollout 空转（[《权重同步》第八章「同步频率与空转」](/weight-sync-from-training-shards-to-inference-shards.html#3-同步频率与空转)）。

> [!NOTE] 另一种选择：KV 留着不清
>
> DeepSeek-V4.1-Flash 的技术报告（arXiv 2609.19969 第 5.2 节）把在飞样本的 KV 和专家路由按 token 逐个保存，换了权重后直接接着写，省掉重新 prefill。代价是续写的 token 一开始看到的是旧权重算出的 KV，既不是旧策略也不是新策略的分布。只要采样时的 logprob 照实记录，第六章的权重仍然有正确的分母。报告没有给出 KV 存在哪一级存储，也没有给出省下多少时间。

### 3. 代价二：一条回答里有几种旧策略

前 8K 个 token 由 v0 采样，接着 8K 由 v1 采样。重要性权重的分母要的是**采样那一刻的概率**，每一段都不同。所以：

- 只能用推理引擎采样时逐 token 记下的 logprob；
- 不能事后用某一版权重对整条重算一遍来代替：那是「v0 写整条」的概率，和实际怎么采的不符。

存储很小：每个 token 一个 fp32 的 logprob，4 字节，加一两字节的版本号，8K 的序列约 40 KB，一步几百 MB。麻烦在语义上：优势函数、KL 项、长度归一化，都要处理「一条序列里有几段不同的 staleness」。

### 4. 中断时，在飞的请求怎样处理

- **中断本身很快。**调度器把在飞的请求标成取消，释放 KV 块，返回已生成的 token。vLLM 的 `pause_generation(mode="abort")`、SGLang 的 `abort_request` 都是毫秒级。
- **一起中断，还是轮流中断。**verl 让全部实例一起 abort，同步完一起 resume。也可以滚动更新：实例轮流中断、更新、恢复，同一时刻只停一部分，代价是实例之间版本不一致（第 5 节）。
- **续接的请求回到哪个实例。**KV 已经清空，回到原实例也没有缓存可用。verl 打开 `hybrid_rollout.enable_switch` 后，训练卡上的推理实例每次加入生成时，会清掉「请求固定到某实例」的映射，让请求在所有实例上重新分配。
- **Agent 轨迹里正在跑工具的那一刻不能中断。**模型正在生成的一轮可以中断续接；工具执行到一半时，推理引擎里没有请求可以 abort，沙箱里的文件、数据库连接要保持到工具跑完，下一轮再用新权重生成（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)）。

### 5. 实例间的版本混合

滚动更新，或者某个实例更新失败，都会让不同实例持有不同版本。这时样本落后多少，不只看时间，还看它落在哪个实例上。[第三章的时间线图](#1-落后几个版本)里两条短回答就是这样：同一时刻提交，落在实例 1 上落后 0，落在实例 3 上落后 1。

所以**每个实例当前的版本**要能看到。[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的「权重同步漏了一部分」就靠它发现。verl 的混合切换里，训练卡上的推理实例加入前要先同步一次权重，也是为了不带着旧版本加入。

## 五、偏离二：训推不一致

### 1. 同一份权重，两边差在哪

就算版本完全相同，推理引擎和训练器算出的 logprob 也不相等：

![同一份权重在推理引擎和训练器里算出的 logprob](/img/in-post/async-rl-train-infer-mismatch.svg)

**说明**：上半是普通的数值误差，logits 差 0.01，logprob 差 0.0033，比值 1.0033。下半是 MoE 特有的，第 3 节讲。

差值从哪来，各有多大：

{: .async-rl-table}
| 来源 | 机制 | 每 token 的 logprob 差 |
|---|---|---|
| 浮点累加顺序 | TP 的 all-reduce、矩阵乘的切块顺序、bf16 累加 | 1e-4 – 1e-3 |
| attention kernel | FlashInfer、FlashAttention、Triton 各不相同；chunked prefill | 1e-3 |
| 采样实现 | 温度、top-p 的截断作用在 logits 还是 logprob 上；返回的是采样前还是采样后的 logprob | 可到 1e-2，配错时更大 |
| 权重精度 | 推理用 FP8（块量化），训练用 bf16 | 1e-2 – 1e-1 |
| MoE 路由 | 分数接近的两个专家在两边次序颠倒，走了不同的专家 | 单 token 可到 1 以上，占 1–5% 的 token |
| 序列打包 | 训练侧打包后的位置编码、mask | 正确时为 0，不为 0 就是 bug |

Table: 训推不一致的来源与逐 token 的 logprob 差

前两项是 bf16 的固有噪声，均值接近 0，大多互相抵消，基本无害。要当心的是有固定方向的（FP8）和单点很大的（MoE 路由）。

bf16 的 8 位尾数是主要来源之一。Qi 等 2025（"Defeating the Training-Inference Mismatch via FP16"）指出，两侧都换成 FP16 能把不一致降一个量级，代价是训练侧要做 loss scaling：FP16 能表示的数值范围小，梯度太小会变成 0，所以先把 loss 放大再反向，更新前再除回来。

> [!NOTE] Java 经验参照：同一份输入在两套实现上算出不同结果
>
> 换一套实现，结果差最后几位，Java 里也常见，例如不同 JDK 的 `Math.pow`、并行流求和的顺序。通常的处理是比较时留一点容差。这里容差救不了场：那几位的差不是用来比较的，它直接进了权重 $$\exp(\log \pi_{train} - \log \pi_{rollout})$$。随机的小差大多抵消，同方向的差沿几千个 token 累乘，能差出几个数量级。办法只有三条：让两份 logprob 出自同一套实现（重算），乘权重修正，或者让两边算得一模一样（第六章）。

### 2. 同步形态下也在

这一处与异步无关。同步形态下不重算旧策略 logprob，第一个 mini-batch 的比值就不是 1，clip 会无故触发。[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html#4-旧策略要不要重算)说多数框架默认重算，就是为了这个：两份 logprob 都由训练器算，比值从 1 开始。

重算把问题藏起来，没有消掉。**样本仍然是推理引擎的分布采出来的**，训练在优化一个它没有真正采样过的分布，这是一种看不见的 off-policy。dense 模型、bf16 时小到可以忽略；FP8 推理、MoE、长序列叠加时不行。

异步放大它，是因为部分 rollout 下只能用推理侧的 logprob 作分母（第四章第 3 节），不一致就直接进了权重。

### 3. MoE 的路由翻转

MoE 的每个 token 只走分数最高的几个专家。上图下半，两个专家的分数是 0.501 和 0.499，换一套 kernel，末位差一点，次序就颠倒了，这个 token 走了另一个专家。输出不是差一点，而是另一个函数的结果：概率 0.60 对 0.10。

这时「同一个策略的两次计算之比」这个说法已经不成立，两边算的是两个不同的函数。Liu、Li 等 2025 的分析（"When Speed Kills Stability" 系列）把它叫作 toxic tails：极少数 token 的比值极端，却主导了梯度。处理方法在第六章第 7 节。

MoE 在 RL 里的麻烦因此有两处：[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)讲的 all-to-all 通信，和这里的路由不一致。

### 4. 怎样量：两组指标别混用

{: .async-rl-table}
| 指标（前缀 `training/`） | 统计什么 | 范围 |
|---|---|---|
| `rollout_logprobs_diff_{mean,max}` | 逐 token 的 logprob 差的绝对值，上面表里的量级对的是它 | 没有上界 |
| `rollout_probs_diff_{mean,max,std}` | 先取 exp，再算概率差的绝对值 | 0–1 |
| `rollout_logprobs_mismatch_count` | 两份 logprob 不完全相等的 token 数 | — |

Table: verl 的训推不一致指标（verl/utils/debug/metrics.py）

**先在同步形态下记录基线。**异步时两份 logprob 来自不同版本的权重，差值里混进了参数的变化；要判断是不是实现不一致，得用同一份权重再对照一次。

采集它们的前提是推理侧返回每个采样 token 的 logprob，而且是温度处理之后的（vLLM 的 `logprobs` 参数，verl 的 `rollout.calculate_log_probs`）。

## 六、修正：同一组 token 走完五种做法

过期和训推不一致都让「采样时的概率」不等于「训练器现在认为的概率」，所以用同一个权重一起修。这一章用 5 个 token 把几种做法各算一遍。

### 1. 三份 logprob、一个权重、一个比值

异步下「旧策略」要分成两份：

- $$\pi_{behave}$$：真正采样时的策略，推理引擎当时记下的；
- $$\pi_{prox}$$：训练器在这个同步周期开头存下的快照，用它对整条回答重算一遍；
- $$\pi_\theta$$：正在训练的参数，每次更新都变。

同步形态下前两份是同一个版本，[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)里就只有一个 $$\pi_{old}$$。

![一条跨版本轨迹上 5 个 token 的三份 logprob、权重与比值](/img/in-post/async-rl-per-token-logprob-columns.svg)

跟着粗体的 token b 走：

- 采样时的概率 0.20，快照算是 0.30，当前参数算是 0.33。
- **权重** $$w$$ = 快照 / 采样时：$$\exp(-1.204 + 1.609) = 1.50$$。过期和训推不一致都在这里面。
- **信任域比值** $$\rho$$ = 当前 / 快照：$$\exp(-1.109 + 1.204) = 1.10$$。只有这一轮自己走的步子，PPO 的裁剪该管的是它。
- 两者相乘，就是当前 / 采样时：$$0.33 / 0.20 = 1.65$$。

其余四个 token 各代表一种情形：a 几乎没变；c 过期得厉害，权重 3.00；d 的概率下降；e 是路由翻转，权重只有 0.17。五个 token 的 $$\rho$$ 都在 $$[0.8, 1.2]$$ 里，**偏离全在 $$w$$ 里**。

### 2. 五种做法各算一遍

假设这条回答的优势是 +1，裁剪区间 $$[0.8, 1.2]$$，每个 token 对目标的贡献是：

{: .async-rl-table}
| 做法 | 公式（优势为 +1） | a | b | c | d | e |
|---|---|---:|---:|---:|---:|---:|
| 一、不重算：普通 PPO | $$\min(w\rho,\ \text{clip}(w\rho))$$ | 1.04 | **1.20 被裁** | **1.20 被裁** | 0.88 | 0.18 |
| 二、重算，不乘权重 | $$\min(\rho,\ \text{clip}(\rho))$$ | 1.04 | 1.10 | 1.07 | 0.97 | 1.10 |
| 三、decoupled PPO | $$w \cdot \min(\rho,\ \text{clip}(\rho))$$ | 1.04 | 1.65 | 3.20 | 0.88 | 0.18 |
| 四、加 TIS | $$\min(w, 2) \cdot \min(\rho,\ \text{clip}(\rho))$$ | 1.04 | 1.65 | 2.13 | 0.88 | 0.18 |
| 五、再加 MIS | $$w$$ 不在 $$[0.5, 2]$$ 就屏蔽 | 1.04 | 1.65 | 屏蔽 | 0.88 | 屏蔽 |

Table: 五种做法下 5 个 token 各自的贡献

**做法一，不重算：普通 PPO 直接用采样时的概率。**比值 $$w\rho$$ 的分母是对的，但裁剪区间以采样时的概率为中心。b 的比值 1.65 里有 1.50 是过期造成的，还没训就已经越界，**被裁的 token 没有梯度**，前向照样算、显存照样占。样本越旧，这样的 token 越多，有效 batch 越小，更新偏向「概率没怎么变」的 token。reward 涨得慢，直接的机制就是它。

**做法二，重算但不乘权重。**比值只剩 $$\rho$$，都在区间内，看起来最平稳。但它把五个 token 都当成快照自己采的：c 采少了、该当 3 个算，这里只算 1 个；e 该当 0.17 个，这里也算 1 个。这就是第二章里的「直接平均 1.4」，**过期没有被修正**。

**做法三，decoupled PPO。**过期的部分做成权重乘在外面，裁剪只管这一轮自己走的步子。b 留在区间内，按 1.5 倍继续贡献梯度。

**做法四、五**处理权重本身太极端的 token：c 的 3.00、e 的 0.17。

> [!NOTE] 哪些被裁的 token 没有梯度
>
> 不是所有越界的都没有。目标取的是 $$\rho A$$ 与裁剪后两者中较小的：
>
> | $$\rho$$ | $$A$$ | $$\rho A$$ | 裁剪后乘 $$A$$ | 取较小 | 有梯度吗 |
> |---:|---:|---:|---:|---:|---|
> | 0.9 | +1 | 0.9 | 0.9 | 0.9 | 有 |
> | 1.3 | +1 | 1.3 | 1.2 | 1.2 | 没有 |
> | 1.3 | −1 | −1.3 | −1.2 | −1.3 | 有 |
> | 0.7 | −1 | −0.7 | −0.8 | −0.8 | 没有 |
>
> Table: PPO 裁剪项的取值与是否有梯度
>
> 取到裁剪后的值时，它是一个固定的数，不随参数变，求导就是 0。概率已经朝着优势要的方向走够了，才会取到它（第二、四行）；走反了的，仍然有梯度把它拉回来（第三行）。表里 e 的比值 0.18 越界却没有被裁，也是这个道理。同步形态下比值都挤在 1 附近，只有几个百分点的 token 越界；样本越旧，比值散得越开。

### 3. decoupled PPO：权重与裁剪分开

AReaL 论文把做法三写成：

$$L = \mathbb{E}\left[\frac{\pi_{prox}(a)}{\pi_{behave}(a)} \cdot \min\left(\rho A,\ \text{clip}(\rho, 1 - \epsilon, 1 + \epsilon) A\right)\right], \qquad \rho = \frac{\pi_\theta(a)}{\pi_{prox}(a)}$$

- 前一个分式是重要性权重 $$w$$，**不求梯度**。分子由训练器算，分母由推理引擎记，所以过期和训推不一致都在里面一起修正。
- 后一项是普通的 PPO，但围着一个**稳定的** $$\pi_{prox}$$ 裁剪，整条回答用同一份权重，不随各段的采样版本变。
- 系统要多提供一份 logprob：$$\pi_{behave}$$（推理侧记录）、$$\pi_{prox}$$（快照前向）、$$\pi_\theta$$（训练时前向）。

### 4. TIS 与 MIS：权重太极端怎么办

权重越散，结果越不稳（第二章第 2 节）。两种办法：

- **TIS**（truncated importance sampling，截断）：$$\min(w, C)$$，$$C$$ 常取 2。c 的 3.00 截成 2.00；e 的 0.17 不动，它只管太大的。
- **MIS**（masked importance sampling，屏蔽，也叫拒绝采样）：$$w$$ 在区间外的 token 直接屏蔽，不参与梯度。区间取 $$[0.5, 2]$$ 时 c 和 e 都被屏蔽。Liu、Li 等的分析主张屏蔽优于截断：截断保留了一个不可信的梯度，屏蔽把它去掉。

系统上，两者用的都是第 1 节那同一对 logprob。verl 的配置：

{: .async-rl-table}
| 配置（`algorithm.rollout_correction.`） | 作用 |
|---|---|
| `rollout_is: token` | 每个 token 乘自己的权重；`sequence` 是整条回答乘同一个 |
| `rollout_is_threshold: 2.0` | TIS 的上限；写成 `"0.5_5.0"` 是 IcePop，区间外的权重置 0 |
| `rollout_rs: token_k1` | MIS，按 token 判断 |
| `rollout_rs: seq_mean_k1` | 按整条回答判断，用逐 token 比值的几何均值 |
| `rollout_rs: seq_mean_k3` | 按整条回答判断，用一个 KL 估计 |
| `rollout_rs_threshold` | 屏蔽区间，如 `"0.5_2.0"` |

Table: verl 里 TIS 与 MIS 的配置

`rollout_rs` 只负责屏蔽，不乘权重；做法五要两个一起开。

### 5. 怎样选，以及 verl 默认是哪一种

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：verl 的三个开关各落到哪一种做法
flowchart TB
    Q1{"bypass_mode？"}
    A1["<b>一、不重算</b><br/>• 比值直接用采样时的 logprob<br/>• 省一次前向"]
    Q2{"rollout_is 开了吗？"}
    A2["<b>二、重算，不乘权重</b><br/>• verl 的默认<br/>• 过期没有修正"]
    Q3{"rollout_rs 开了吗？"}
    A3["<b>三、四：decoupled PPO + TIS</b><br/>• 上限由 rollout_is_threshold 定"]
    A5["<b>五、再加 MIS</b><br/>• 屏蔽区间外的 token 或整条"]
    Q1 -->|"true"| A1
    Q1 -->|"false（默认）"| Q2
    Q2 -->|"null（默认）"| A2
    Q2 -->|"token / sequence"| Q3
    Q3 -->|"null"| A3
    Q3 -->|"token_k1 等"| A5
```

> [!WARNING] verl 的默认值没有修正过期
>
> 默认 `bypass_mode: false`、`rollout_is: null`，落在做法二：会重算，但不乘权重。同步形态下没有问题，两份旧策略是同一个版本；**切到异步时要自己把 `rollout_is` 打开**，或者设 `bypass_mode: true`。两种都不改，训练照常跑，不会报错。

{: .async-rl-table}
| 做法 | 旧策略 logprob 来自 | 重要性权重 | 多付的前向 | 过期 | 训推不一致 | 代价 |
|---|---|---|---|---|---|---|
| 不重算（`bypass_mode`） | 推理引擎记录 | 并在比值里 | 0 | 修了 | 进了比值，也算在内 | 占掉裁剪区间，旧样本大量失去梯度 |
| 重算，不乘权重 | 训练器快照 | **没开** | $$2N$$ | **没修** | 只是看不见了 | 样本越旧越错 |
| decoupled（`rollout_is`） | 两份都要 | 单独乘 | $$2N$$ + 快照往返 | 修了 | 修了 | 权重越散方差越大；截断后有偏差 |

Table: 旧策略 logprob 的三个选项

重算一次的 $$2N$$ 是一步 FLOP 的六分之一、时间的 4.5%（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)）。`verl-recipe` 的 `fully_async_policy` 文档写明，`bypass_mode=False` 加部分 rollout 时的实现「近似 AReaL 的 decoupled PPO」。

### 6. 快照怎样存：CPU 上的 π_prox

一个同步周期要训 $$k$$ 个 mini-batch，每训一个参数就变一次，而 $$\pi_{prox}$$ 要求整个周期都用开头那份权重算。verl 的 `separate_async` 把开头的权重存到 CPU，要用时换回来：

{% include anim.html name="async-rl-staleness-partial-rollout-and-off-policy-correction-cpu-snapshot-steps" title="decoupled PPO 下 GPU 参数与 CPU 快照在一步里交替的逐步演示（缩小为 parameter_sync_step = 3，三个 mini-batch）" %}

每一步搬多少：

- **第 0 个 mini-batch**：存一次快照（GPU → CPU），直接算；
- **之后每个 mini-batch**：存当前权重、换回快照、算旧策略 logprob、再换回当前权重，共一次 GPU → CPU、两次 CPU → GPU；
- $$k = 1$$ 时用不到快照，一次也不存。

快照只存参数分片，不含优化器状态。32B 按 fp32 约 131 GB，8 张卡每卡约 16 GB，按 PCIe 25 GB/s（单向，pinned）一次约 0.66 s，**一个 mini-batch 约 2 s**。

代码是 `trainer_separate_async.py` 的 `_compute_old_log_prob`，存取由 `DetachActorWorker` 的 `save_model_to_cpu` / `restore_model_from_cpu` 完成。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的增量同步也在 CPU 上留一份分片，两者各存各的，不共用。

### 7. MoE 的三种缓解

路由翻转的 token，两边算的是两个函数，乘权重意义不大。三种办法：

1. **路由回放**：推理时记下每个 token 选中的专家，训练时强制走同样的专家。verl 用 `rollout.enable_rollout_routing_replay=True` 打开推理侧的记录，训练侧把 `router_replay.mode` 设成 `R3`，两个都默认关。部分 rollout 时各段的路由也像 logprob 一样首尾相接，DeepSeek-V4.1 用的是同样的做法。
2. **推理侧确定性**：去掉分数并列时的随机部分（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)）。
3. **屏蔽**：MIS 把翻转的 token 去掉，代价是丢 1–5% 的 token。

### 8. 另一条路：让两边逐位一致

前面都是先接受不一致、再修正。另一条路是从源头消掉它：训练器和推理引擎用同一套 kernel、同样的顺序，让每个采样 token 的 logprob **逐位相等**。这样权重 $$w$$ 里只剩过期这一项，不再有极端值，也就不需要截断和屏蔽。

vLLM 2026-11 的博客[《Zero Mismatch, Simple Async RL》](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)给出了结果（以下数字都是博客自报）：

| 对比 | 结果 |
|---|---|
| 1.5B 数学任务的准确率 | 同步 48.91%；逐位一致、落后 2 / 8 个版本 48.80% / 48.53%；普通 kernel 加权重 45.32%，再加整条屏蔽 46.79% |
| 训练总时间（16 卡，12K 次更新，都逐位一致） | 异步 68.55 小时，同步 164.77 小时，快 2.4 倍 |
| 单步时间（OSWorld 任务） | 逐位一致 944 s，普通 kernel 884 s，慢 6.8% |
| 整条屏蔽丢掉多少 | 训练末段丢掉 24.48% 的序列；逐位一致不用丢 |

Table: 逐位一致的异步训练结果（vLLM 博客，2026-11）

难点在工程上：量化、稀疏 attention、投机解码都要对齐；命中前缀缓存和不命中要得到同样的数；线性代数库会按矩阵的行数换 kernel，多一行结果就变。

长时间的异步训练目前只做到 30B，DeepSeek-V4.1 和 Kimi K3.1 只验证了两边对得上，还没有长跑。大模型上仍以第 5 节的修正为主。

## 七、偏离三：样本缓冲

异步系统的中心是一个样本缓冲：推理侧完成一条写入一条，训练侧取满一个 batch 训一次。verl 的 `ReplayBuffer` 建在 TransferQueue 上，键、标签和组状态在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)讲过。这里要用到一条：缓冲以 GRPO **组**为单位，一个组要等它最慢的那条写完。组内的长尾异步也吞不掉，但比整批的长尾小得多：前者是 16 条里最长的，后者是 8192 条里最长的。

前面的权重修正的是「这个样本的概率变了」。这一章的问题是**样本根本没有进来**，权重修不了。

### 1. 四类淘汰，各偏向谁

{: .async-rl-table}
| 筛选 | 条件 | 同步模式 | 异步模式 | 偏向 |
|---|---|---|---|---|
| 过期，drop | 完成的组跨度 > 阈值 | 不检查 | 淘汰几个，补发几个 | 短回答 |
| 过期，wait | 在飞的组跨度 ≥ 阈值 | 不检查 | 停止取样，等它完成 | 不因过期丢长回答，但训练器要等 |
| DAPO 过滤 | 组内的 reward 全相同（全对或全错） | 可选：淘汰几个，补发两倍 | 淘汰几个，补发几个 | 中等难度的题 |
| 失败组 | 至少一条出错（引擎异常、超时） | 保留，缺的补 padding（可选补发） | 淘汰几个，补发几个 | 不出错的样本；超时的多是长回答、慢环境 |

Table: 四类筛选的条件与偏向

**淘汰的比例会随训练变化。**模型变强后，全对的组越来越多，DAPO 过滤淘汰得更多，补发的负担上升；回答变长后，超时淘汰得更多。

一个组从完成到进训练 batch，按 verl v0.10.0 的异步模式是这样走的：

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

三个条件没有先后，命中任意一个就淘汰。wait 不在这里丢组，而是在取样前检查在飞的组。对应的数据：

![样本缓冲的键、标签与值：淘汰补发前后](/img/in-post/async-rl-replay-buffer-keys.svg)

**说明**：

- 键有两种：`{uid}` 是 prompt 键（标签里 `is_prompt` 为真），它的 `status` 就是组的状态；`{uid}_{session_id}_{index}` 是轨迹键，`status` 只有 `success`。归组就是取轨迹键里第一个 `_` 之前的部分。
- 红色两组被淘汰：u1 的跨度是 `global_steps − 组的 global_steps + 1` = 9，超过阈值；u3 是 `failure`。淘汰把 prompt 键与全部轨迹键一起清掉，值也随之删除。
- `refill_fn` 的参数是被淘汰的组的总数，同一组命中多个条件只补一次；新 prompt 以 `pending`、当前 `global_steps` 登记。
- u4 的一条轨迹已经写入，但 u4 仍是 `running`，不可取。
- 图底部的 `KVBatchMeta` 只带键与标签；取走 u2 时它的 prompt 键被清掉，两条轨迹的值仍留在存储单元里。

三类淘汰各有计数，前缀分别是 `off_policy`、`filter_groups`、`rollout_failure`，后面都接 `/evicted_samples`；DAPO 另有 `filtered_reward_counts`。wait 阻塞了多久没有现成指标，要另记。

### 2. 补发与预热

淘汰一个组就要补发一个 prompt，否则缓冲会空。verl 的 `refill_fn` 由训练器注入，按需从流式 dataloader 取 prompt，提交给 agent loop；异步模式下 `data.gen_batch_size` 固定为 1，补几个取几个。

开训前先投 `num_warmup_batches` 个 batch 的 prompt（默认 1，可以写小数），让缓冲有存货。投得越多，训练器第一步等得越少，但这些样本都是版本 0 生成的，会在后面几步陆续用掉，staleness 逐步升到预热的批数。

### 3. 完成顺序也是一种偏置

没有任何样本被丢，分布也会偏：**先完成的是短回答**，训练器最先训到的一批系统性地短，后面的一批系统性地长，训练信号带上了长度的周期性。

meituan 的消融里，训练器每次取 1 / 2 / 4 个 mini-batch（`require_batches`）。取得越少、越接近纯流式，回答长度越长，训练越不稳定，400 步的总时间反而更长。一次多取几个 mini-batch 再打乱，能缓解。

> [!NOTE] batch 的 token 数不固定，同步间隔也跟着波动
>
> 同步形态下一步固定是 $$B \times G$$ 条；异步下取满 $$B$$ 个完成的组就走，都是短回答的组和都写满 $$L_{max}$$ 的组，token 数差很多。训练侧按 token 数打包 micro-batch（verl 的 `use_dynamic_bsz`、`ppo_max_token_len_per_gpu`），`_balance_batch` 再在 DP rank 之间按序列长度均衡，避免一个 rank 拿到全部长回答。一个 mini-batch 的训练时间因此随 token 数波动，$$T_{int}$$ 也跟着波动，反过来影响 staleness 的分布。

## 八、框架里怎样实现

### 1. 一条样本身上要带着什么

前面各章用到的信号，合起来是下面十样。最后一列是不记的后果：

{: .async-rl-table}
| 对象 | 谁写的 | 活多久 | 不记下来的后果 |
|---|---|---|---|
| 回答的 token 序列 | 推理引擎的采样器 | 一步训练；留在缓冲里时更久 | — |
| 生成时的权重版本号 | 推理实例（权重同步成功时记下 `global_steps`） | 跟着样本走 | staleness 算不出来 |
| 训练时的权重版本号 | 控制器取 batch 时 | 一步 | 同上 |
| 采样时的逐 token $$\log \pi_{behave}$$ | 推理引擎 | 跟着样本走 | 训推不一致无法度量；TIS、MIS、decoupled PPO 都做不了 |
| 重算的 $$\log \pi_{prox}$$ | 训练器的一次前向 | 一步 | 只能拿采样时的那份作裁剪中心 |
| 分段的版本范围 | 推理引擎按段记 | 跟着样本走 | 跨版本的回答被当成单一策略写的，出错也看不出来 |
| 快照：周期开头的权重 | `DetachActorWorker`，每步第一个 mini-batch 时存 | 一步，下一步开头覆盖 | $$\pi_{prox}$$ 算不出来 |
| 一个 GRPO 组在缓冲里的状态 | replay buffer | 从入队到取出或淘汰 | 补发没有依据，组不完整就进训练 |
| 在飞未完成的轨迹（含 KV） | 推理引擎的调度器 | 跨步存活，直到写完或被丢 | 部分 rollout 无从续接 |
| 三类淘汰的计数（过期、DAPO、失败；超时归失败） | replay buffer 各自累加 | 整个作业 | 只看到 batch 变了，不知道是谁筛的 |

Table: 异步系统里一条样本身上要带着的十样东西

- **大半事后补不上。**版本号、采样时的 logprob、分段边界只在那一刻存在。异步形态的可观测性是数据结构设计的一部分，不是运维阶段的事。
- **每处偏离对应一组行。**版本号管 staleness，两份 logprob 管训推不一致，淘汰计数管筛选。少记哪一组，那个原因就分不出来。
- **跨步存活的有三行**：缓冲里的组、在飞的轨迹、权重快照。前两行 checkpoint 要多存，快照每个周期重存一份、不用进 checkpoint。异步系统比同步系统难恢复，就难在前两行。

### 2. verl：在消费端拦

{: .async-rl-table}
| 机制 | 配置 | 代码在哪 |
|---|---|---|
| staleness 上限 | `trainer.v1.sampler.max_off_policy_threshold`（8）、`max_off_policy_strategy`（drop / wait） | `ReplayBufferAsync` 的 `_stale_terminal_keys`、`_has_enough_samples` |
| 部分 rollout | `colocate_async` / `separate_async` 内置 | `CheckpointEngineManager.update_weights`、`FullyAsyncLLMServerClient.generate` |
| 同步频率 | `trainer.v1.separate_async.parameter_sync_step` | `PPOTrainerSeparateAsync.on_step_end`：每步末同步一次，一步含 k 个 mini-batch |
| 不重算 | `algorithm.rollout_correction.bypass_mode=true`，或 `actor.use_rollout_log_probs` | `_compute_old_log_prob` 的 bypass 分支 |
| decoupled PPO | `bypass_mode=false`，再打开 `rollout_is` | `PPOTrainerSeparateAsync._compute_old_log_prob` |
| TIS / MIS | `rollout_is`、`rollout_is_threshold`、`rollout_rs` | `rollout_corr_helper.py`；`core_algos.py` 把权重乘进损失 |
| 淘汰 | `algorithm.filter_groups.*`、`sync_refill_failed_groups` | `ReplayBuffer` 的 `_evict_terminal_groups`、`_dapo_filtered_keys` |
| 补发与预热 | `data.gen_batch_size`、`num_warmup_batches` | `refill_fn`，由训练器的 `_add_prompts_to_generate` 提供 |
| 异步 checkpoint | — | `_save_checkpoint` / `_load_checkpoint`、`_reissue_inflight_prompts` |

Table: 异步机制在 verl v0.10.0 里的配置与位置

最后一行是异步特有的：checkpoint 连 TransferQueue 一起存。恢复时，已完成的样本保留，在飞的 prompt 用恢复后的权重重新生成。调用关系在[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)，恢复流程在[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)。

### 3. AReaL：在准入端拦

AReaL 只有异步一种形态。它和 verl 的分歧在于 **staleness 在哪里控制**：

![staleness 在样本通路的哪个位置拦：verl 在消费侧，AReaL 在生成侧](/img/in-post/async-rl-evict-vs-admission.svg)

**说明**：

- **verl**：prompt 一律提交，过期的组照样生成完、进了缓冲，到 `ReplayBuffer.sample` 取样时才被淘汰，再按淘汰的组数补发。浪费的是已经算完的回答，被丢的多是长回答。
- **AReaL**：提交时检查已放行的样本数，到了上限就不放行，训练每推进一个版本再放开一个 batch。没有东西被丢，浪费的是推理实例空着的并发。

上限的算法是 `(max_head_offpolicyness + 当前版本 + 1) × batch`（`areal/infra/staleness_manager.py`）。图里的数：

- 上限 2、batch 256、当前版本 5，一共只放行 $$(2 + 5 + 1) \times 256 = 2048$$ 条；
- 前 5 个版本训掉 $$5 \times 256 = 1280$$ 条，在飞和缓冲里最多剩 768 条；
- 768 条正好够训 3 步，最后一批被训到时版本是 7，落后不超过 2。

落后有了上界，就不用事后 drop，也没有第三章的长度偏置。代价是生成侧的并发随训练进度起伏，训练跟不上时推理实例会空转。

AReaL 另一半是 decoupled PPO。代码默认关，官方的 GRPO 示例配置都打开（`use_decoupled_loss: true`，同时要求 `recompute_logprob: true`）。**AReaL 把异步的正确性当作主线设计，verl 把它当作 v1 trainer 的一种模式**：前者在异步上更干净，后者在同步、共置、分离之间切换更自由。

### 4. slime 与 meituan 的 fully_async

- **slime**：换一个 rollout 函数就是异步（`--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async`）。后台线程一直保持固定数量的在飞轨迹，被中断的组退回 Data Buffer，等新权重重做。它记 `staleness/{mean,max}`，但不设上限、不按版本淘汰，只能用 `--buffer-sort-by-staleness` 调取样顺序。
- **meituan 的 `fully_async_policy`**：在 verl-recipe 仓库，启动脚本固定在 verl v0.9.1。它的实验数字常被引用，读的时候把参数名对上：

  | fully_async_policy | verl v1 |
  |---|---|
  | `staleness_threshold`（比例） | `max_off_policy_threshold`（版本数） |
  | `partial_rollout` 开关 | 内置，总是开 |
  | `trigger_parameter_sync_step` | `parameter_sync_step` |

  Table: fully_async_policy 与 verl v1 的参数对照

### 5. DeepSeek-V4.1：共置也能异步

异步常和分离放在一起讲：生成一组卡、训练一组卡。DeepSeek-V4.1-Flash 的技术报告（arXiv 2609.19969 第 5.2 节）走的是另一条：**生成和训练在同一批卡上分时运行，同时又是异步**。攒够一批样本，全部在飞的生成立刻停下，卡转去训练；训完接着写。这样不用事先决定两边各分多少卡。

**1、停和接都在 token 级。**生成可以停在任意一个 token 上，KV 和专家路由逐 token 保存，换了权重直接接着写，不重新 prefill（第四章第 2 节）。一条样本写完，它的状态就释放。

**2、限制在飞的样本数，按样本派发。**每个任务设一个在飞样本数的上限，生成阶段一直保持在这个数。什么时候补新的 prompt，报告比较了三种：

| 派发粒度 | 什么时候发新 prompt | 问题 |
|---|---|---|
| batch | 开头多发几批，之后每训一次补一整批 | 训练指标剧烈震荡 |
| prompt | 一个 GRPO 组全部写完，补一个 prompt | 被组内最长的一条卡住 |
| 样本（采用） | 新写完的样本数够一个组，就补一个 prompt，不管它们来自哪几个组 | — |

Table: DeepSeek-V4.1 比较的三种派发粒度

**3、控制过期和长度偏置。**过期太多的 token 不参与损失（loss mask）；每个数据集单独限制并发，必要时丢掉最先返回的短样本，抵消第七章第 3 节的完成顺序。

报告说几乎所有的 RL 和在线蒸馏任务都已改成异步，生成效率「大幅提高」，但没有给出加速倍数、过期的阈值和在飞上限的取值。

## 九、本文小结

- 旧样本能用，靠重要性采样：每个样本乘「新概率 / 旧概率」。权重越散，有效样本越少，所以过期要有上限；整条序列的权重会失控，修正多在 token 级。
- 异步的代价是三处偏离：**staleness**（时间）、**训推不一致**（实现，同步形态下也有）、**样本缓冲的筛选**。reward 曲线上分不开，事前记录的信号上分得开。
- staleness 与回答长度绑在一起。`drop` 系统性地丢长回答；`wait` 不丢，但训练器要等；落后 2–4 个版本配合修正基本无损，换任务要重验。
- 同步频率 $$k$$ 越大，落后的版本数越少，但每个版本的参数变化越大。
- 部分 rollout 让同步不等长回答，不改变整条的跨度。代价是重新 prefill（8B 场景一次同步占一步 FLOP 的 4%，4 次合计约 15%），以及只能用采样时逐 token 记的 logprob。
- 过期和训推不一致在同一个权重 $$w = \pi_{prox} / \pi_{behave}$$ 里一起修，裁剪围着快照 $$\pi_{prox}$$。**verl 默认会重算、但不乘权重，切到异步时要自己打开 `rollout_is`。**
- 训推不一致按来源分两类：bf16 噪声约 $$10^{-3}$$，基本无害；FP8 和 MoE 路由翻转要用 TIS、MIS、路由回放处理，或者让两边逐位一致。
- 缓冲的筛选和完成顺序也会改变分布，权重修不了，只能靠规则和监控。
- verl 在消费端控制 staleness，AReaL 在准入端控制；DeepSeek-V4.1 在共置的卡上做异步，KV 留着不清。

### 1. 速查表

| 主题 | 要点 |
|---|---|
| staleness | $$s \approx \lfloor (\text{生成用时} + \text{缓冲等待}) / T_{int} \rfloor$$；长回答更大 |
| 上限 | verl `max_off_policy_threshold`（版本数，8，drop / wait）<br/>AReaL `max_head_offpolicyness`（准入，2–8）<br/>meituan `staleness_threshold`（比例，小于 1） |
| 同步频率 | `parameter_sync_step`；rollout 空转 $$= T_{sync} / (k T_{mb} + T_{sync})$$，$$T_{sync}$$ 是一次同步的耗时 |
| 部分 rollout | 重 prefill $$= 2N \times$$ 在飞序列已生成的 token；logprob 逐 token 记录；跨度不变 |
| decoupled PPO | $$w = \pi_{prox} / \pi_{behave}$$（无梯度）乘裁剪后的 $$\rho = \pi_\theta / \pi_{prox}$$；三份 logprob；CPU 快照一个 mini-batch 约 2 s |
| 训推不一致 | dense bf16 约 1e-3；FP8 1e-2 起；MoE 路由翻转可到 1 以上 |
| TIS / MIS | $$\min(w, 2)$$ / 区间外屏蔽 |
| 缓冲 | 以 GRPO 组为单位；drop / wait、DAPO、失败；`refill_fn` 补发；`num_warmup_batches` 预热 |
| 必记信号 | 生成版本、采样时的逐 token logprob、分段边界，事后补不上 |

Table: 异步与 off-policy 速查

**落地顺序**：

1. 同步形态下先跑几十步，记下 `rollout_logprobs_diff_mean` 作基线。
2. 8 卡上用 `colocate_async` 跑一个小模型的 GRPO，打开 `rollout_is=token`，`max_off_policy_threshold` 取 1 / 2 / 4 / 8 各跑 50 步。
3. 每次记下 `rollout_logprobs_diff_mean`、`trajectory_staleness/mean`、被 drop 的组数、被训样本的平均长度和 reward 曲线。
4. 推理侧换成 FP8，重跑阈值 2 那一档，看 `rollout_logprobs_diff_mean` 涨多少、reward 差多少。

这两组数据就是你的配置下排障用的基线。

## 十、自测

1. 旧策略选 A、B 的概率是 0.8、0.2，新策略各 0.5，A、B 的奖励是 1、3。旧策略采 10 次得 8 个 A、2 个 B，怎样估计新策略的平均奖励？为什么说 100 个样本可能只抵 4 个？

   <details markdown="1"><summary>答案</summary>

   A 的权重 $$0.5 / 0.8 = 0.625$$，B 的权重 $$0.5 / 0.2 = 2.5$$，$$(8 \times 0.625 \times 1 + 2 \times 2.5 \times 3) / 10 = 2$$。旧策略是 0.99、0.01 时，100 次里约 1 个 B，权重 50，占了总权重的一半，有效样本数 $$(\sum w)^2 / \sum w^2 \approx 4$$。

   </details>

2. staleness 为什么与回答长度正相关？这让 `drop` 策略产生什么偏置？

   <details markdown="1"><summary>答案</summary>

   长回答生成时间长，期间权重更新了更多次，$$s$$ 更大；`drop` 丢掉跨度超阈值的样本，就系统性地丢长回答，训练分布偏短，模型学会写短。`wait` 不丢长回答但训练器要等；放宽阈值能少丢一些。部分 rollout 不解决这个偏置：跨度从 prompt 提交时算起，续接几次都不变。

   </details>

3. 部分 rollout 付出什么代价？为什么重要性权重的分母必须用推理侧的 logprob？

   <details markdown="1"><summary>答案</summary>

   续接时对已生成的前缀重新 prefill（8B 场景每次同步约 0.25 EFLOP，一步 4 次合计约 15%）。一条回答的不同段由不同版本生成，训练侧重算只能用一个版本；分段的采样策略，只有推理侧逐 token 记录的 logprob 才对。

   </details>

4. decoupled PPO 需要哪三份 logprob？各来自哪？一个 token 的三份概率是 0.20、0.30、0.33，权重和比值各是多少？普通 PPO 会怎样处理它（优势 +1）？

   <details markdown="1"><summary>答案</summary>

   $$\pi_{behave}$$ 推理侧采样时记录，$$\pi_{prox}$$ 是这个同步周期开头的权重（verl 存成 CPU 快照，后面的 mini-batch 换回去算），$$\pi_\theta$$ 是当前参数。$$w = 0.30 / 0.20 = 1.5$$，不求梯度，过期和训推不一致都在里面；$$\rho = 0.33 / 0.30 = 1.1$$，在裁剪区间内。普通 PPO 的比值是 $$0.33 / 0.20 = 1.65$$，超过 1.2，被裁掉，没有梯度。

   </details>

5. verl 的 `rollout_correction` 全用默认值，把同步换成 `separate_async`，过期被修正了吗？

   <details markdown="1"><summary>答案</summary>

   没有。默认 `bypass_mode: false` 会用快照重算，但 `rollout_is: null` 不乘权重，等于把旧策略的样本当成快照自己采的。要打开 `rollout_is`（token 或 sequence），或者设 `bypass_mode: true`。

   </details>

6. 逐 token 的 logprob 差在 dense bf16、FP8、MoE 上各是什么量级？能直接用 `rollout_probs_diff` 读这些量级吗？

   <details markdown="1"><summary>答案</summary>

   dense bf16 约 $$10^{-3}$$（浮点顺序），FP8 $$10^{-2}$$ 起，MoE 路由翻转时单 token 可超过 1。后两类要用 TIS（截到 2）、MIS（越界屏蔽）或路由回放处理。不能用 `rollout_probs_diff` 读：它统计的是概率差，范围在 0–1；要看 `rollout_logprobs_diff_{mean,max}`。

   </details>

7. 流式异步里「先短后长的完成顺序」为什么本身是一种偏置？补发与预热管什么？

   <details markdown="1"><summary>答案</summary>

   同一批 prompt 的短回答先完成、先进缓冲、先被训练，长回答后到，每个 mini-batch 的长度分布都不是总体分布，而且长回答的 $$s$$ 更大。补发让淘汰之后缓冲不空；预热（`num_warmup_batches`）让第一步就有样本可训，代价是这些样本都来自版本 0，会陆续过期。

   </details>

[^q0]: 三处。**时间（staleness）**：样本由 $$k$$ 步前的权重生成，$$s \approx \lfloor(\text{生成用时} + \text{缓冲等待}) / T_{int}\rfloor$$（$$T_{int}$$ 是同步间隔），与回答长度正相关，8B 推理场景 $$T_{int} \approx 150$$ s 时，2K / 8K / 32K 的回答典型 $$s$$ 是 0 / 1 / 4。**实现（训推不一致）**：同一份权重，推理引擎与训练器算出的 $$\log \pi$$ 不同，逐 token 差在 dense bf16 上约 $$10^{-3}$$、FP8 $$10^{-2}$$ 起、MoE 路由翻转时单 token 可到 1 以上；同步形态下也有。**筛选（样本缓冲）**：过期 drop、DAPO 过滤、失败组淘汰让训练分布不等于生成分布，其中 drop 系统性地丢长回答；流式的完成顺序（先短后长）是另一种偏置。详见[第三章](#三偏离一staleness)、[第五章](#五偏离二训推不一致)、[第七章](#七偏离三样本缓冲)。
[^q1]: **多记**：每条样本的生成版本与训练版本、采样时的逐 token logprob、部分 rollout 下的版本范围（verl 记 `min_global_steps` / `max_global_steps`，不记逐段版本）、周期开头权重的 CPU 快照、组在缓冲里的状态、在飞未完成的轨迹、三类淘汰计数；版本号、采样时的 logprob、分段边界过了那一刻就补不上。存储上 8K 序列约 40 KB，一步几百 MB。**多算与代价**：部分 rollout 每次同步都要对被中断序列的前缀重新 prefill，8B 场景每次约 0.25 EFLOP，一步同步 4 次合计约 15%；重算旧策略 logprob 多付 $$2N$$ 的前向（一步 FLOP 的六分之一），只重算、不乘权重没有修正过期；不重算多付 0，但过期占掉裁剪区间，旧样本失去梯度；decoupled PPO 要三份 logprob，权重 $$\pi_{prox} / \pi_{behave}$$ 把过期和训推不一致一起修，verl 的 CPU 快照每个 mini-batch 约 2 s（32B、8 卡）；TIS 截断、MIS 屏蔽极端权重，MIS 在 MoE 上要丢 1–5% 的 token；`wait` 不丢长回答，代价是训练器等。详见[第四章](#四部分-rollout一条回答跨版本续接)、[第六章](#六修正同一组-token-走完五种做法)、[第八章](#八框架里怎样实现)。
