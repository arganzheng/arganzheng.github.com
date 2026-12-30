---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（06）：系统形态——共置、分离与异步"
subtitle: "RL System Topologies: Colocated, Disaggregated and Asynchronous"
tags: [RL, verl, vLLM, Ray, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **更新 @2026-12-30**：配置与源码按 verl v0.10.0 核对。异步现在由 v1 trainer 自带的 `colocate_async` / `separate_async` 提供；早先独立的 `fully_async_policy`、`one_step_off_policy` 两套实现已移到 [verl-recipe](https://github.com/verl-project/verl-recipe/tree/fa64d1c166404985e7e35fe935db1260d7059555)，只能配 verl v0.9.1 使用。`separate_async` 默认不再在训练卡上放推理实例。

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算出 64 张 H100 做一步 8B 的 GRPO 要 810 秒：生成 602 秒（其中 196 秒在等最长的几条回答），前向与训练 208 秒。这个数有一个前提：64 张卡先全部做生成，再全部做训练，而且要等全部回答写完。两件事都可以换一种做法：

- **等不等最长的回答**：等，叫**同步**；凑够一批就训练、没写完的下次接着写，叫**异步**（async）。
- **分不分两个池**：训练和生成轮流用同一组卡，叫**共置**（colocate）；各占一组卡，叫**分离**（disaggregate）。

两个选择互相独立，四种组合都能排出来。本篇给每一种建时间模型，算出一步要几分钟、代价是什么，再看 verl 怎样用三个 trainer 模式实现它们。

三个作业由谁指挥，[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)讲过：单控制器写算法流程，多个 worker 组各自执行。各种形态的差别都在「worker 组怎样映射到 GPU」这一层，控制流不变。

本篇的核心问题：

> **同样 64 张卡、同样的 GRPO 配置，共置同步、分离（46 : 18）与异步各种排法下，一步的墙钟时间与 GPU 利用率各是多少？[^q0] 回答长度的方差从小变大时，哪种形态先撑不住？[^q1]**

本篇沿用《负载画像》的符号与 8B 推理场景（$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$、$$L_{max} = 32\text{K}$$、64 × H100）。所有时间都是模型估算，公开实验数字注明出处。

## 一、总览

本篇先建时间模型，再比较，最后落到实现。第二章从最简单的共置同步开始；第三章只改「分不分池」；第四章再改「等不等」，并把它分别放到一个池和两个池上；第五章把长尾放大，看哪种先撑不住；第六章讲两个池的配比为什么会变；第七、八章落到 verl 的配置和选择。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先给各种排法建时间模型，再看长尾与配比，落到 verl 的配置，最后给决策表
flowchart TB
    subgraph TOPO["各种排法的时间模型（第二到四章）"]
        direction TB
        C2["<b>共置：时分复用（第二章）</b><br/>• 810 秒里谁在等谁<br/>• 换来的与付出的"]
        C3["<b>分离：空分复用（第三章）</b><br/>• 同步分离为什么更慢<br/>• 两个池各要几张卡：46 : 18<br/>• 一步流水：两池重叠，样本晚一步"]
        C4["<b>异步：拆掉同步墙（第四章）</b><br/>• 放在同一组卡上：约 613 秒<br/>• 放在两个池上：618 秒<br/>• 异步的四档与代价"]
        C2 -->|"训练器闲着，分开放行不行"| C3
        C3 -->|"最长的回答还在拖"| C4
    end
    C5["<b>长尾敏感性（第五章）</b><br/>• 长尾占 10% 到 85%，墙钟怎么变<br/>• 与公开实验对照<br/>• 长尾从哪来，同步下怎样缩短"]
    C6["<b>配比为什么会变，怎样动态调（第六章）</b><br/>• 回答变长、过滤、课程<br/>• 训练池兼职 rollout"]
    C7["<b>verl 的三种 trainer 模式（第七章）</b><br/>• 换形态时哪些东西会变<br/>• 三种模式只差几个钩子"]
    C8["<b>决策表（第八章）</b><br/>• 给定模型、任务与卡数选哪种"]
    C4 -->|"收益全看长尾有多长"| C5
    C5 -->|"回答变长，配比也要变"| C6
    C6 -->|"在框架里怎样切换"| C7
    C7 -->|"选哪种"| C8
    classDef topo fill:#e3f2fd,stroke:#1565c0;
    classDef cmp fill:#fff8e1,stroke:#f9a825;
    classDef impl fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4 topo;
    class C5,C6 cmp;
    class C7,C8 impl;
```

**说明**：

- **共置**：所有角色在同一组卡上轮流用，每段都用满全部卡，代价是显存切换和长尾拖住全部卡（[第二章](#二共置时分复用)）。
- **分离**：两池轮流跑反而更慢，要让样本晚一步才能重叠；两个池各要几张卡，由两边时间相等解出来（[第三章](#三分离空分复用)）。
- **异步**：凑够一批就训练，长尾不再有人等；放在一个池或两个池上，时间差不多（[第四章](#四异步拆掉同步墙)）。
- **长尾敏感性**：回答长度的方差从小到大，各种形态的墙钟怎么变，公开实验的加速有多少能用长尾解释（[第五章](#五长尾敏感性哪种形态先撑不住)）。
- **配比**：回答长度随训练变长，配比要往 rollout 一侧挪（[第六章](#六配比为什么会变怎样动态调)）。
- **verl 的三种 trainer 模式**：`sync`、`colocate_async`、`separate_async` 共享同一份控制流和样本通路（[第七章](#七verl-的三种-trainer-模式)）。
- **决策表**：给定模型、任务与卡数，选哪种形态（[第八章](#八决策表)）。

### 1. 五种排法，一步各几分钟

![同样 64 张卡的五种排法：一步的墙钟与空着的卡](/img/in-post/rl-system-topologies-five-layouts.svg)

| 排法 | 卡怎么分 | 生成 | 前向 + 训练 | 一步墙钟 | 全步 MFU | 谁在等谁 |
|---|---|---:|---:|---:|---:|---|
| ① 共置同步 | 64 轮流 | 602 s | 208 s | 810 s | 13.3% | 全部卡等最长的几条回答 |
| ② 分离同步 | 46 : 18 | 760 s | 739 s | 1500 s | 7.2% | 两个池互相等，比共置更慢 |
| ③ 分离 + 一步流水 | 46 : 18 | 760 s | 739 s | 764 s | 14.1% | rollout 池仍等最长的回答；训练用上一步的样本 |
| ④ 共置异步 | 64 轮流 | 405 s | 208 s | 613 s | 17.5% | 没有人等最长的回答 |
| ⑤ 分离异步 | 42 : 22 | 618 s | 605 s | 618 s | 17.4% | 同上 |

Table: 五种排法在 8B 推理场景下的账（①②④⑤ 没有计入切换与权重同步，8B 上合计不到 5 秒；③ 计入 4 秒同步）

### 2. 两个独立的选择，各买到什么、付出什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：两个独立的选择：等不等最长的回答（上下），分不分两个池（左右）
flowchart TB
    subgraph S["同步：等全部回答写完"]
        direction LR
        A["<b>共置同步：810 s</b><br/>• 严格 on-policy，没有算法代价<br/>• 生成不完，训练器无事可做"]
        B["<b>分离同步：1500 s</b><br/>• 每一时刻都有一个池完全闲着<br/>• 改成一步流水是 764 s，样本晚一步<br/>• 长尾仍留在生成侧"]
        A -->|"分两个池"| B
    end
    subgraph Y["异步：凑够一批就训练"]
        direction LR
        C["<b>共置异步：约 613 s</b><br/>• 没写完的回答停下，训练后接着写<br/>• 每步仍要切换显存<br/>• 不用定配比，不用跨机同步"]
        D["<b>分离异步：618 s</b><br/>• 两池一直在跑<br/>• 两边各用合适的并行配置，可分开扩容<br/>• 要定配比，权重跨机同步"]
        C -->|"分两个池"| D
    end
    S -->|"不等：省掉 196 s 的长尾，样本会过期"| Y
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef good fill:#e8f5e9,stroke:#2e7d32;
    class A base;
    class B bad;
    class C,D good;
```

**说明**：

- **省时间靠的是「不等」**。从 810 到 613，省下的就是 196 秒长尾；只分池、仍然等，一秒也不省。verl 的公开对比也是这样：共置异步 1.55 倍、分离异步 1.62 倍，差别很小（[第五章](#3-与公开实验对照)）。
- **分池买到的是另外几样**：两侧各用各的并行配置和卡型，推理引擎不用每步让出显存，可以单独加某一边的卡。代价是要定配比、要跨机同步权重。
- **样本过期从重叠那一刻就开始了**。一步流水的样本固定晚一步；异步把它变成可调的上限，再用算法修正（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。

### 3. 共置、分离、异步的逐项对照

|  | 共置同步 | 分离 + 一步流水 | 共置异步 | 分离异步 |
|---|---|---|---|---|
| 复用方式 | 时分：同一组卡轮流 | 空分：两个池各做一件事 | 时分 | 空分 |
| 每阶段卡数 | 全部 | 各自的池 | 全部 | 各自的池 |
| 两段能否重叠 | 否 | 可以 | 否 | 可以 |
| 显存 | 训练状态与 KV 池轮流占 | 各占各的 | 轮流占 | 各占各的 |
| 权重同步 | 卡内（CUDA IPC） | 跨机（NCCL / RDMA） | 卡内 | 跨机，且在生成中换权重 |
| 长尾 | 拖住全部卡 | 拖住 rollout 池 | 没有人等 | 没有人等 |
| 样本新鲜度 | 严格 on-policy | 晚 1 步 | 晚几步，有上限 | 晚几步，有上限 |
| 新增机制 | 显存切换（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） | 配比、跨机同步（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)） | 切换，加上缓冲与续写（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)） | 配比、跨机同步、缓冲与续写 |

Table: 四种形态的逐项对照

换形态**不需要改算法代码**：变的是角色放在哪个池、权重走哪条链路，控制器里的流程是同一份（[第七章](#1-换形态时哪些东西会变)）。

### 4. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 共置 | 利用率怎么算，换来什么、付出什么 |
| 三 | 分离 | 空分复用为什么不省时间，两个池各要几张卡，一步流水省多少 |
| 四 | 异步 | 不等最长的回答，时间怎么算；放在一个池和两个池上各是什么样 |
| 五 | 长尾敏感性 | 长度方差从小到大，各种形态的墙钟怎么变，和公开实验对不对得上 |
| 六 | 配比 | 为什么会变，怎样动态调 |
| 七 | verl 的三种 trainer 模式 | `sync` / `colocate_async` / `separate_async` 差在哪 |
| 八 | 决策表 | 给定模型、任务与卡数，选哪种 |
| 九 | 小结 | 要点、公式速查 |
| 十 | 自测 | — |

Table: 本文的章节安排

## 二、共置：时分复用

### 1. 一步的时间线

64 张卡轮流做三件事：全部生成，全部算参考与旧策略前向，全部训练，然后把新权重交给推理引擎。这就是上面图里的 ①，按秒成比例、带显存占用的时间线见[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html#5-一步的墙钟与全步-mfu)。一步 810 秒，全步 MFU 13%。

### 2. 利用率模型

共置的全步 MFU 是各段 MFU 的时间加权：

$$U_{colocate} = \frac{\sum_i F_i}{n \cdot F_{peak} \cdot \sum_i T_i} = \frac{T_{gen} \eta_{gen} + T_{fwd} \eta_{fwd} + T_{train} \eta_{train}}{T_{gen} + T_{fwd} + T_{train} + T_{switch} + T_{sync}}$$

8B 推理场景：$$(602 \times 0.028 + 72 \times 0.5 + 136 \times 0.4) / 810 = 13\%$$。生成段的 2.8% 是把长尾也算进分母后的 decode MFU（吞吐部分单独看是 4%）。**共置的利用率被生成段拖低**，生成段又被长尾拖低。

### 3. 共置换来的

- **每个阶段用满全部卡**：训练用 64 张卡的算力，生成用 64 张卡的显存放 KV。没有配比问题。
- **权重同步在卡内**：训练器与推理引擎是同一张卡上的两个进程，新权重经 CUDA IPC 交给推理进程，不走网络（8B 按 fp32 发 32 GB，一步约 0.6 秒）。
- **严格 on-policy**：每一步用的样本都是当前权重生成的，算法上最干净，reward 曲线最容易解释。
- **实现最简单**：一组卡、一组 worker、控制器顺序调用；verl 的默认模式 `sync` 就是它。

### 4. 共置付出的

- **显存切换**：每步两次：生成前放下训练状态、建 KV 池，训练前反过来。8B 场景不到 1 秒，32B 以上几秒到十几秒；另有 KV 池变小、prefix cache 失效的代价，见[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)。
- **阶段无法重叠**：生成时训练器的算力闲着（按整个生成段平均，64 张卡的 989 TFLOPS 只用了 2.8%），训练时推理引擎的 KV 池不存在。
- **长尾拖住全部卡**：196 秒里 64 张卡都在为几条序列服务，这是共置同步最大的浪费。$$L_{max} / \bar L$$ 越大、回答长度分布越宽，浪费越大；Agent 训练里一条卡在十分钟测试上的轨迹能让 64 张卡等十分钟。
- **两类负载共用一套并行配置的卡**：推理引擎想要 TP = 1（8B 一卡一实例、并发最大），训练器在大模型上想要 TP × PP；共置下两者各自建自己的进程组，卡数必须一致，配置上互相牵制。

共置适合的是：模型不大（训练状态 + 推理权重 + KV 池在一张卡上放得下、切换便宜）、回答长度分布不太宽、需要严格 on-policy 或者追求实现简单。7B–32B 的推理模型 GRPO，多数团队从共置开始。

## 三、分离：空分复用

### 1. 同步分离为什么更慢

把 64 张卡切成 rollout 池 $$n_r$$ 张、训练池 $$n_t$$ 张：

$$T_{gen}(n_r) = 405.3 \times \frac{64}{n_r} + 196.4, \qquad T_{train}(n_t) = 207.8 \times \frac{64}{n_t}$$

- **吞吐部分按卡数反比**：每张卡的 decode 吞吐不变，卡少了，步数就多。
- **长尾不随卡数变**：最长的那条回答在一个实例上逐个 token 生成，别的卡帮不上忙。
- **前向与训练按算力反比**：207.8 秒是 64 张卡的时间（前向 72.3 + 训练 135.5）。

如果两池仍然一步一步地轮流，训练池等 rollout 池生成完，rollout 池再等训练池训练完，一步墙钟就是两者之**和**。取 46 : 18：

- 生成：$$405.3 \times 64 / 46 + 196.4 = 563.9 + 196.4 = 760.3$$ 秒
- 前向与训练：$$207.8 \times 64 / 18 = 738.8$$ 秒
- 合计约 1500 秒，比共置的 810 秒慢将近一倍，全步 MFU 7%。

换个配比也没用：同步分离自己的最优是 37 : 27，仍要 $$701 + 196 + 493 = 1390$$ 秒。原因是**任一时刻只有一个池在干活**，而共置的每个阶段全部卡都在干。

### 2. 两个池各要几张卡

分离要省时间，两个池就必须同时工作。同时工作时，一步的长度由慢的那一边决定，所以最好的配比是**让两边时间相等**：

$$405.3 \times \frac{64}{n_r} + 196.4 = 207.8 \times \frac{64}{64 - n_r}$$

解出 $$n_r = 46.4$$，两边都是 755 秒，取整成 46 : 18。如果没有长尾（下一章的异步），去掉 196.4 再解，是 $$n_r = 42.3$$，两边 613 秒，取 42 : 22。

![rollout 池取多少张卡，两边时间才相等](/img/in-post/rl-system-topologies-pool-ratio.svg)

没有长尾时两边都随卡数反比，式子可以化简成「卡数比等于时间比」：

$$\frac{n_r}{n_t} = \frac{T_{thr}}{T_{fwd} + T_{train}} = \frac{405.3}{207.8} \approx 2$$

有长尾时不能直接用这个比，要解上面的方程。换几个场景：

| 场景 | 全部卡做生成 | 全部卡做前向与训练 | 配比（rollout : 训练） |
|---|---:|---:|---|
| 8B 推理，64 卡 | 405 s（不含长尾） | 208 s | 约 2 : 1 |
| 32B 推理，64 卡 | 1155 s（不含长尾） | 849 s | 约 4 : 3 |
| 8B 对话，16 卡 | 22 s（不含长尾） | 63 s | 约 1 : 3，回答短时训练侧反而是大头 |

Table: 三个场景在异步形态下的配比

PPO 多一个价值模型，训练侧翻倍，配比往训练侧挪。

> [!NOTE] 不要按 FLOP 配
>
> 按 FLOP 算，训练是生成的 3 倍，会得出 1 : 3；按时间是 2 : 1，**方向相反**。decode 的 MFU 只有个位数，同样的 FLOP 在生成一侧要花多得多的时间。

### 3. 一步流水：两池重叠，样本晚一步

最简单的重叠是**一步流水**（one-step-off / one-step-overlap）：rollout 池生成第 $$t$$ 批的同时，训练池训练第 $$t-1$$ 批。

![一步流水：rollout 池与训练池](/img/in-post/rl-system-topologies-one-step-overlap.svg)

以 $$t = 3$$ 为例，图里这一格同时发生两件事：

1. rollout 池用 $$\theta_2$$ 生成第 3 批，760 秒；
2. 训练池用第 2 批把 $$\theta_2$$ 更新成 $$\theta_3$$，739 秒。第 2 批是上一格用 $$\theta_1$$ 生成的，比正在更新的 $$\theta_2$$ 旧一步。

两边都做完，把 $$\theta_3$$ 发给 rollout 池，约 4 秒（32 GB 按 fp32 跨机，图里放大了），进入下一格。所以一步墙钟是两者之**最大值**：

$$T_{step} = \max\big(T_{gen}(n_r),\ T_{train}(n_t)\big) + T_{sync} = \max(760, 739) + 4 \approx 764 \text{ 秒}$$

比共置同步快 6%，全步 MFU 14%。收益不大，因为**长尾还在**：rollout 池仍然要等最长的那条回答，只是训练池不再陪着等；而吞吐部分摊到 46 张卡上比 64 张慢。

代价是样本固定晚一步，多数报告里几乎无损。verl-recipe 的 [`one_step_off_policy`](https://github.com/verl-project/verl-recipe/tree/fa64d1c166404985e7e35fe935db1260d7059555/one_step_off_policy) 是它的实现，在 Qwen2.5-Math-7B、DAPO、2 × 16 张 H20 上报告总时间比共置快 23%（FSDP2）和 40%（Megatron）。这个 recipe 固定在 verl v0.9.1 上；verl v0.10.0 自带的模式里没有单独的一步流水，要分离就直接用下一章的分离异步。

### 4. 分离换来的与付出的

换来的：

- **两侧各用合适的并行配置与卡型**：rollout 池可以是 TP = 1 的多实例、用 FP8 权重、甚至用推理卡（H20、L40S）；训练池用 TP × PP、要 NVLink 与 IB。异构集群在这里有意义。
- **推理引擎常驻**：不再每步 sleep / wake，KV 池、CUDA graph、prefix cache 都留着；只需要接收新权重。
- **各自独立扩缩**：rollout 慢就加 rollout 卡，训练慢就加训练卡；共置加卡只能两边一起加。

付出的：

- **配比要事先定**：定错了一边就闲着，而且合适的配比随训练推进会变（[第六章](#六配比为什么会变怎样动态调)）。
- **权重同步跨机**：verl 的 FSDP 训练侧按 fp32 发，32 GB 从训练池广播到 46 张 rollout 卡，400 Gb/s IB 下约 4 秒；671B MoE 按默认的路要一分钟上下，怎样压到几秒见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。
- **两个池的显存都不能借给对方**：训练池的 18 张卡在训练时显存紧、生成时全空；rollout 池反过来。
- **样本至少晚一步**，只要两池重叠。

## 四、异步：拆掉同步墙

### 1. 不等最长的回答，时间怎么算

同步的墙是「等全部回答写完」。异步把它换成「凑够一批就训练」：写完的回答进样本缓冲，训练器从缓冲里取满一批就更新；还没写完的那几条不丢，换上新权重后接着写（**部分 rollout**），写完了归到后面的批次里。

同样几条回答，三种排法放在一起看。a–e 是短回答，f 要写 9 格，训练占满 4 个槽时要 1 格：

![同样几条回答在三种形态下怎样排](/img/in-post/rl-system-topologies-same-six-answers.svg)

**说明**：

- **共置同步**：第 5 格之后只剩 f 在写，3 个槽空了 6 到 8 格，第 11 格才开始训练。
- **共置异步**：空出来的槽补上新回答 g、h，第 5 格凑够 6 条就训练。f 停在第 3 格，训练后接着写剩下的 6 格。
- **分离异步**：rollout 池少一个槽，第 6 格凑够；训练池同时在训练前面的批次，两边都不停。

**长尾没有消失，f 照样要写 9 格**。变的是它写的时候，别的槽已经补上了新回答，没有人空等；它自己的 9 格算进吞吐部分。所以生成时间只剩 $$T_{thr}$$：

- 共置异步：$$T_{thr} + T_{fwd} + T_{train} = 405.3 + 207.8 = 613$$ 秒
- 分离异步：$$\max(405.3 \times 64 / 42,\ 207.8 \times 64 / 22) = \max(618, 605) = 618$$ 秒

比共置同步快 1.3 倍，省下的 190 多秒就是长尾。吞吐部分并没有变快，所以**异步的收益完全取决于长尾占多少**，第五章专门算。

### 2. 放在同一组卡上：`colocate_async`

卡还是全部轮流用，和共置同步只差一处：凑够 $$B$$ 个组就停下来训练，不等剩下的。

{% include anim.html name="rl-system-topologies-colocate-disaggregate-async-colocate-async-steps" title="colocate_async 头两步的逐步演示（缩小为 B = 2 个组、预热 1 批）：取够 B 个组就 abort 与 sleep，训练后续接" %}

一步里依次发生：

1. 训练器从缓冲里取够 $$B$$ 个组；
2. 没写完的请求中断（abort），已生成的 token 留着；推理引擎让出显存（sleep）；
3. 全部卡做前向与训练；
4. 新权重在卡内交给推理引擎，被中断的请求连同已生成的部分重新提交，接着写。

它适合卡数不多、模型放得下、长尾严重的场景：不用定配比，不用跨机同步，就拿到异步的大部分收益。代价是每步仍要切换显存，续写前要把已生成的部分重新 prefill 一遍。

> [!NOTE] 让两个引擎同时在一张卡上跑
>
> `colocate_async` 仍是轮流用卡，训练时生成要停。[CTRL](https://arxiv.org/abs/2611.27119)（2026 年 11 月）让训练进程和推理引擎同时留在每张卡上：用 CUDA MPS 让两边的 kernel 分享算力，优化器状态放在主机内存，权重分层经过一个小窗口上卡。论文报告在 8 张 H100 上比 verl 的 `colocate_async` 快 1.23 倍。它是研究原型，verl v0.10.0 的内置模式里没有。

### 3. 放在两个池上：`separate_async`

两个池各自一直在跑，三件事同时进行：

1. 推理引擎持续运行，完成一条序列就把它放进样本缓冲；
2. 训练器从缓冲里取满一个 mini-batch 就更新一次，每更新 $$k$$ 次向推理引擎同步一次权重（verl 的 `parameter_sync_step`）；
3. 同步时正在生成的序列中断一下，换上新权重接着写，完成后带着「它由哪几个版本的权重生成」的标签进缓冲。

![异步：流式生成与训练](/img/in-post/rl-system-topologies-async-streaming.svg)

配比按上一章的办法解，长尾那一项没有了：$$405.3 / n_r = 207.8 / n_t$$，得 42 : 22。

{% include anim.html name="rl-system-topologies-colocate-disaggregate-async-separate-async-steps" title="separate_async 一步里流式生成、按提交步取样与权重同步的逐步演示（缩小为 B = 4 个组、k = 2）" %}

和共置异步比，时间几乎一样，多出来的好处来自分离：推理引擎不用每步让出显存，两边可以各配各的、分开加卡。

### 4. 异步的四档

「异步」不是一个开关，可以一档一档加：

| 做法 | 样本过期 | 长尾处理 | 收益 | 代价 |
|---|---|---|---|---|
| 一步流水（整批） | 恰好 1 步 | rollout 池仍等整批 | 小 | 几乎无损 |
| 流式 + 缓冲（逐条） | 0–1 步 | 训练器不等最后一条，rollout 池仍在跑它 | 中 | 缓冲区、变长 batch |
| 流式 + 过期上限 $$s$$ | 0–$$s$$ 步 | 同上，且允许缓冲里有过期样本 | 大 | off-policy 修正 |
| 流式 + 部分 rollout | 一条序列跨版本 | 换权重时在飞序列不丢、继续生成 | 最大 | 一条序列由几个策略生成 |

Table: 异步的四档

`fully_async_policy` 把它们叫做 mode a–d，同一实验里从"流式"到"流式 + staleness 0.5 + 部分 rollout"，收益从 1.6 倍到 2.35 倍。verl v1 的两种异步模式直接落在最后一档：部分 rollout 是内置行为，没有开关，要控制的只有过期上限 $$s$$（`max_off_policy_threshold`）。注意它和 $$k$$ 是两件事：$$k$$ 是更新几次同步一次权重，$$s$$ 是一个样本最多能落后几个版本。每往下一档，系统多一个机制，算法多一个要修正的偏差（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。

### 5. 异步付出的

- **off-policy**：样本来自前几个版本的权重，部分 rollout 下一条序列的前后两段还来自不同版本，要靠过期上限和重要性采样修正控制。多数报告说落后 2–4 步以内几乎无损，但每换一个任务都要重新验证（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。
- **在生成中换权重**：推理引擎不再有空闲期，要先中断在飞请求，换完再续接，即 verl 的 `abort → update_weights → resume`。
- **checkpoint 要多存东西**：训练器不再有「一步」的自然边界，缓冲区与在飞请求的状态都要保存（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)）。
- **曲线要重新看**：横轴是「更新次数」还是「消耗的样本数」要说清楚；过期步数、缓冲深度、两侧的空闲比例是新增的必看指标。

## 五、长尾敏感性：哪种形态先撑不住

### 1. 把墙钟写成长尾的函数

把生成时间拆成吞吐部分 $$T_{thr}$$ 与长尾 $$T_{tail}$$，长尾占比 $$f = T_{tail} / (T_{thr} + T_{tail})$$，前向与训练合记 $$T_t$$（都是 64 张卡全用上时的时间）：

| 形态 | 一步墙钟（最优配比、忽略同步） |
|---|---|
| 共置同步 | $$T_{thr} + T_{tail} + T_t$$ |
| 分离 + 一步流水 | 解 $$n_r$$：$$T_{thr} \cdot 64 / n_r + T_{tail} = T_t \cdot 64 / (64 - n_r)$$，墙钟是两边相等的值 |
| 共置异步 | $$T_{thr} + T_t$$ |
| 分离异步 | $$T_{thr} + T_t$$ |

Table: 四种形态的一步墙钟

分离异步为什么也是 $$T_{thr} + T_t$$：

1. 两边时间相等：$$64\,T_{thr} / n_r = 64\,T_t / (64 - n_r)$$，解出 $$n_r = 64\,T_{thr} / (T_{thr} + T_t)$$；
2. 代回左边：$$64\,T_{thr} / n_r = T_{thr} + T_t$$。

代入数字，$$n_r = 64 \times 405.3 / 613.1 = 42.3$$，墙钟 613 秒。所以**异步 ≈ 共置同步 − 长尾**，放在一个池还是两个池上都一样。

### 2. 长尾从 10% 到 85%

固定吞吐部分 405.3 秒、前向与训练 207.8 秒，改变长尾：

| 长尾 | 占比 $$f$$ | 共置同步 | 分离 + 一步流水 | 异步（共置或分离） | 加速比（共置同步 ÷ 异步） | 对应的场景 |
|---:|---:|---:|---:|---:|---:|---|
| 45 s | 10% | 658 s | 644 s | 613 s | 1.07× | 对话 RL，$$L_{max} / \bar L \approx 2$$ |
| 196 s | 33% | 810 s | 755 s | 613 s | 1.32× | 《负载画像》的基线，$$L_{max} / \bar L = 4$$ |
| 406 s | 50% | 1019 s | 928 s | 613 s | 1.66× | 推理模型，$$L_{max} / \bar L \approx 8$$ |
| 950 s | 70% | 1563 s | 1425 s | 613 s | 2.55× | 重尾分布，或 Agent 环境的等待 |
| 2400 s | 85% | 3013 s | 2837 s | 613 s | 4.9× | Agent：几条轨迹卡在十分钟的测试上 |

Table: 不同长尾下共置、分离与异步的一步墙钟

196 s 那一行的 755 秒用的是精确的 46.4 : 17.6，没算同步；第三章的 764 秒按整数配比 46 : 18，并加上 4 秒同步。

**共置同步随长尾一秒加一秒，一步流水几乎一样，异步不受影响。**一步流水只是让训练池不陪着等，rollout 池还在等。所以方差变大时，共置同步先撑不住，一步流水紧跟着。

### 3. 与公开实验对照

**1、三种内置模式的对比。**verl v1 trainer 的文档用同样的 4 个节点、各跑 150 步（Qwen3.5-35B-A3B，Megatron 训练、vLLM TP4，`train_batch_size = 64`，DAPO-Math-17k，回答上限 32768，平均约 12.7K）：

| 模式 | 资源划分 | 150 步总时间 | 相对 `sync` | 合计 token/s |
|---|---|---:|---:|---:|
| `sync`（共置同步） | 4 节点共置 | 22.79 h | 1.00× | 12053 |
| `colocate_async`（共置异步） | 4 节点共置 | 14.72 h | 1.55× | 18852 |
| `separate_async`（分离异步） | 2 节点 hybrid（训练） + 2 节点 rollout | 14.10 h | 1.62× | 18829 |

Table: verl v0.10.0 三种内置 trainer 模式的公开对比

**说明**：

1. 两种异步的收益几乎一样大，与上面的模型一致：省时间靠「不等」，不靠分离。
2. 加速比不大，是因为平均回答就有 12.7K，$$L_{max} / \bar L$$ 只有 2.6，长尾没有那么长。
3. 文档把 `separate_async` 的训练节点写作 hybrid，没有说明测试时它们是否也兼做 rollout；如果兼做，1.62 倍里就有一部分来自它。

**2、卡数变多时会怎样。**看 verl-recipe 里 [`fully_async_policy`](https://github.com/verl-project/verl-recipe/tree/fa64d1c166404985e7e35fe935db1260d7059555/fully_async_policy)（美团搜索团队，固定在 verl v0.9.1）的一组实验，Qwen2.5-Math-7B、DAPO、回答上限 28K、H20：

| 卡数 | 共置同步<br/>步时间 | 其中生成 | 异步<br/>配比 | 异步<br/>步时间 | 400 步总时间<br/>共置 → 异步 | 提速 |
|---|---|---|---|---|---|---|
| 32 | 790 s | 357 s | 16 : 16 | 295 s | 3d17h → 1d9h | 2.66× |
| 64 | 365 s | 151 s | 32 : 32 | 189 s | 1d17h → 21h | 1.92× |
| 128 | 356 s | 178 s | 64 : 64 | 151 s | 1d16h → 17h | 2.35× |

Table: verl-recipe 的 `fully_async_policy` 公开实验：共置同步 vs 异步

**说明**：

1. **共置从 32 卡加到 128 卡，步时间只从 790 降到 356**——4 倍的卡换 2.2 倍的速度，卡数翻倍到 128 时几乎没有提升（365 → 356）。其中生成从 151 秒变成 178 秒，不再随卡数缩短：吞吐部分越摊越薄，剩下的主要是长尾。其余部分也只从 215 秒降到 178 秒。
2. 异步在 128 卡上生成占步时间的比例从 50% 降到 22%（33 秒的"生成"是训练器等缓冲的时间），瓶颈转到了训练侧——配比应该再往训练那边挪。
3. **提速不全来自长尾**。共置的步时间减去全部生成，三档还剩 433 / 214 / 178 秒，也就是说生成时间降到 0，提速最多是 1.82 / 1.71 / 2.0 倍，表里却是 2.66 / 1.92 / 2.35 倍。多出来的部分来自两处：共置那几行另有旧策略前向（108 / 70 / 54 秒），异步那几行没有列出这一项；生成与训练又是同时进行的。

那组实验的长尾本来就长，几个因素叠在一起：

1. DAPO 的动态过滤会丢掉全对 / 全错的组、重新生成，等于人为加长了长尾；
2. 28K 的上限让 $$L_{max} / \bar L$$ 到 8–10；
3. 卡多，吞吐部分被摊薄，长尾不变。

### 4. 长尾从哪来

$$f$$ 由三样东西决定，各对应[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html#五放大器长思维链agent-与-moe)里的一种放大器：

- **回答长度分布的形状**：推理模型的回答长度是重尾的（多数题几 K，难题打满 $$L_{max}$$），且**随训练推进变长**——R1 论文里从几百 token 涨到上万。同一任务的 $$f$$ 可以从 0.2 涨到 0.6。
- **$$G$$ 与 $$B$$**：一步的序列数越多，最长的那条越长（极值统计），$$f$$ 越大；同时吞吐部分也更长，$$f$$ 的变化取决于分布尾部。
- **环境**：Agent 训练里一条轨迹的墙钟由环境耗时决定（几十秒的测试 × 几十轮），方差比生成长度的方差大一个量级，$$f$$ 轻易到 0.8 以上，所以 Agent 训练几乎只能异步（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)）。

### 5. 仍然同步，也能缩短长尾

不想引入过期样本时，可以减少「一批里混着一条特别长的」这种情况。[RollPacker](https://arxiv.org/abs/2509.21009)（2025 年 9 月）的做法叫 tail batching：把容易写得很长的 prompt 集中到少数几个长轮次里，其余轮次只放长度相近的短回答，多数轮次就没有长尾了。样本仍由当前权重生成。论文在 Qwen2.5 系列、最多 128 张 H800 上报告，端到端训练时间比 verl 短 2.03–2.56 倍。verl v0.10.0 没有内置它；代价是每一步的样本难度不再均匀，要预先知道哪些题会写得长。

## 六、配比为什么会变，怎样动态调

### 1. 配比的两个输入都在变

[第三章](#2-两个池各要几张卡)解配比用的是 $$T_{thr}$$ 和 $$T_t$$，它们在训练过程中都会变：

- **回答变长**：$$\bar L$$ 翻倍，$$T_{resp}$$ 翻倍、每条 KV 翻倍、并发减半，生成的吞吐部分涨到约 4 倍；训练时间只随 token 数涨 2 倍。配比从 2 : 1 变成接近 4 : 1。R1 一类的训练里这**必然发生**。
- **DAPO 式过滤**：过滤掉的组要重新生成，生成侧的工作量随「全对率」上升而增加。
- **课程**：难题比例上升，回答更长、环境更慢。
- **训练侧的动态 batch**：按 token 打包的 micro-batch 让训练 MFU 在长回答下略升。

结果是：第一步最优的配比，到第 500 步可能让训练池空转一半，或者反过来。verl v1 里看 `timing_s/gen`：`separate_async` 下它就是训练器等样本的时间，持续偏高说明 rollout 池小了，接近 0 而缓冲里的样本越积越旧，说明训练池小了。

### 2. 动态调配比

静态配比只能靠重启换；生产系统要能在运行中调。三种做法：

- **弹性 rollout 实例**：rollout 池是一组独立的推理实例（server 模式），加一台机器就多几个实例注册进负载均衡器；训练侧固定。要求权重同步支持动态拓扑——NIXL / Mooncake 一类的点对点传输，包括 `sharded_nixl`（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)），比 NCCL 广播（要重建进程组）合适。
- **训练池的卡兼职 rollout**：训练池在等样本时显存与算力都闲着，让它们上一组 hybrid 推理实例帮着生成，缓冲够了再切回训练。verl v1 的 `separate_async` 内置了这个形状，默认关闭，用 `trainer.v1.separate_async.hybrid_rollout.enable_switch=True` 打开（实验特性）。打开后训练池上才会建 hybrid 推理实例，`HybridEngineMode` 在 `TRAINER` 与 `ROLLOUT` 之间切换：`switch_to_rollout()` 依次同步权重、resume 实例、加进负载均衡器，`switch_to_trainer()` 依次摘掉、abort、sleep，被中断的请求带着已生成的部分转到 standalone 实例继续。借不借由每步结束时的估算决定：缓冲里可取的组数不到目标（默认一个 batch 的 40%），并且借卡省下的等待大于实测的切换开销，才切过去。文档报告在 2 节点训练 + 1 节点 rollout 的 Qwen3.5-35B-A3B 上，100 步从 13.15 小时降到 11.79 小时（10.3%），平均 reward 几乎相同（0.7755 与 0.7762）。
- **反过来，rollout 池的卡兼职训练**：不常见，因为训练器的进程组与并行配置不能随意变卡数。

打开兼职开关后，分离形态里的训练池自己就是一个小的共置系统，[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)讲的显存切换在这里也会发生。

### 3. 配比之外的两个自由度

- **推理侧的并发与 TP**：$$n_r$$ 张卡可以是 $$n_r$$ 个 TP = 1 实例（并发最大、每卡吞吐最高，8B 可行），也可以是 $$n_r / 2$$ 个 TP = 2 实例（32B 必须）。TP 度提高一倍，权重副本每卡减半、KV 空间增加，但每个 decode 步都多了 TP 通信。《负载画像》的带宽模型没算这项，实际每卡吞吐会更低，低多少要实测。
- **训练侧的 mini-batch 数**：异步下训练器每取一个 mini-batch 更新一次、每 $$k$$ 次同步权重（verl 的 `parameter_sync_step`）。$$k$$ 大，同步少、训练 MFU 高，但 staleness 大；$$k$$ 小反之。它与配比一起决定训练侧的有效吞吐。

## 七、verl 的三种 trainer 模式

### 1. 换形态时，哪些东西会变

前面的时间模型换了五种排法，控制器里的算法流程一行没动。换形态就是换「哪个角色放在哪个资源池」：

![换形态就是换 worker 组到资源池的映射](/img/in-post/rl-system-topologies-groups-to-pools.svg)

把一个 RL 作业里的东西按「谁创建、活多久、谁能看见」列出来，看换形态时变不变：

| 对象 | 谁创建 | 活多久 | 谁能看见 | 换形态时变不变 |
|---|---|---|---|---|
| 算法数据流（`generate → reward → logprob → advantage → update → sync`） | 单控制器的 driver 进程 | 整个作业 | 只有 driver | **不变**：从提交、取样到 `update_actor`，三种 trainer 模式共享同一份 `step()` / `_step_once()`；`sync` 在各模式的 `on_step_end` 钩子里，走哪条链路随模式不同 |
| worker 组（`RayWorkerGroup`，一组 Ray actor） | driver 启动时创建 | 整个作业 | driver 能按组调用，组内 rank 彼此可见 | **不变**：组还是那几个组 |
| 分发 / 收集方式（`@register(dispatch_mode=…)`） | 代码里声明 | 方法级 | 只有单控制器这一层 | **不变**：算法不知道组里有几张卡 |
| 资源池（Ray placement group） | driver 按配置创建 | 整个作业 | Ray 调度器 | **会变**：共置是几个角色映射到同一个池，分离是给 rollout 单开一个池 |
| 训练状态与 KV 池在卡上的共存关系 | 各 worker 自己 | 整个作业 | 只有本进程 | **会变**：共置下两者轮流占同一张卡，分离下各占各的（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） |
| 权重同步走的链路 | checkpoint engine | 每步一次 | 两侧的 worker | **会变**：共置走卡内 CUDA IPC，分离与异步走跨机 NCCL / RDMA（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)） |
| 一步的样本 batch | 推理引擎产生，存进样本队列 | 一步；异步下可跨步滞留 | 调用里只传键与标签，worker 按键自取 | **会变**：同步形态下是「一次调用的返回值」，异步形态下是「从缓冲里取满一个 batch」（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)） |
| 「一步」这个边界本身 | 控制器 | 一步 | driver | **会变**：异步下训练器不再有自然的步边界，checkpoint 要多存缓冲与在飞请求 |

Table: 一个 RL 作业里的八样东西：谁创建、活多久、谁能看见、换形态时变不变

**说明**：

1. **前三行不变，后五行会变**。不变的是算法流程、组的划分、分发方式；会变的多数是「东西放在哪、走哪条链路」这类部署问题。所以 verl 能用一套代码覆盖三种模式。
2. **最后两行不只是部署问题**。异步之后 batch 从缓冲里取，样本的版本、长度、完成时间都是混的，「一步」没有了自然的边界。这会影响算法（要修正）和运维（checkpoint 要多存样本缓冲、在飞请求和它们的权重版本）。

> [!NOTE] Java 经验参照：一次组调用不是一批独立任务
>
> 「单控制器写流程、worker 组负责执行」这个分层，和在 Java 里把业务编排留在一个服务里、把并行计算交给 `ExecutorService` 是同一个思路：调用方不关心下面有几个线程。不成立的地方在于一次调用的语义：`invokeAll` 提交的任务彼此独立，少一个、慢一个只影响它自己；这里对一个 worker 组的一次调用会在组内退化成集合通信，**每个 rank 都必须参与**，少一个不是抛异常而是整组静默挂住。`@register(dispatch_mode=…)` 声明的是「这次调用要几份输入、每个 rank 该拿哪一份」，写错了不会报参数错误，会在第一次 all-gather 上 hang 住。

### 2. 一套控制流，三组钩子

verl v0.10.0 的 v1 trainer（`verl/trainer/ppo/v1/`，也是唯一的 trainer）把三种形态做成同一个 `PPOTrainer` 基类的三个子类，`trainer.v1.trainer_mode` 选择：

| 模式 | 形态 | rollout 实例在哪 | 权重同步 | 样本 |
|---|---|---|---|---|
| `sync` | 共置同步 | 与 actor 同一组进程 | naive（同卡 CUDA IPC） | 整批，严格 on-policy |
| `colocate_async` | 共置 + 流式 + 部分 rollout | 同上 | naive | 流式缓冲，staleness ≤ 阈值 |
| `separate_async` | 分离 + 流式 + 部分 rollout | 独立池（standalone）；开了 `enable_switch` 时训练池上另有 hybrid | nccl / nixl / sharded_nixl / mooncake / delta_sharded 等，不能是 naive | 同上 |

Table: verl v1 trainer 的三种 trainer_mode

三个子类共享 `fit()` 与 `_step_once()`（[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)里那十来行），差别只在几个**钩子**，也就是基类在固定时刻调用、由子类填内容的方法：

| 钩子（什么时候调用） | `sync` | `colocate_async` | `separate_async` |
|---|---|---|---|
| `on_train_begin`：开训前 | — | 预热：先提交几批 prompt | 预热 |
| `on_sample_end`：取够一批之后 | 推理引擎让出显存（sleep） | **先中断没写完的请求**，再 sleep | —（训练卡上默认没有推理引擎） |
| `on_step_end`：训练完 | 更新权重 | 更新权重，**再让中断的请求接着写** | 跨机更新 rollout 池的权重 |

Table: 三种模式在各个钩子里做什么

对应的代码：

```python title="verl 三种 trainer_mode 的钩子（节选，略去计时与 profiler）"
# trainer_sync.py —— 共置同步：取完样 sleep，训练完 update_weights
@register_trainer("sync")
class PPOTrainerSync(PPOTrainer):
    def on_step_end(self):
        # wake up all replicas to update weights
        self.checkpoint_manager.update_weights(self.global_steps)

    def on_sample_end(self):
        # sleep all replicas to discard weights and kv cache
        self.checkpoint_manager.sleep_replicas()

# trainer_colocate_async.py —— 共置异步：多了预热、abort 与 resume
@register_trainer("colocate_async")
class PPOTrainerColocateAsync(PPOTrainer):
    def on_train_begin(self):
        self._add_async_warmup_batches(self.config.trainer.v1.colocate_async.num_warmup_batches)

    def on_step_end(self):
        self.checkpoint_manager.update_weights(self.global_steps)
        # resume generation
        self.checkpoint_manager.resume_generation_replicas()

    def on_sample_end(self):
        # abort all unfinished requests and pause generation
        self.checkpoint_manager.abort_replicas()
        # sleep all replicas to discard weights and kv cache
        self.checkpoint_manager.sleep_replicas()

# trainer_separate_async.py —— 分离异步：另建一组 standalone 实例，跨机同步权重
@register_trainer("separate_async")
class PPOTrainerSeparateAsync(PPOTrainer):
    def on_step_end(self):
        ...
        self._pending_sync_metrics = dict(
            self.standalone_checkpoint_manager.update_weights(self.global_steps) or {}
        )
        ...

    def switch_to_rollout(self, *, already_registered: bool = False):
        """Install committed weights and make Hybrid replicas available for generation."""
        if not self._enable_hybrid_replicas:
            return
        ...

    def switch_to_trainer(self):
        """Stop routing to Hybrid, abort partial requests, and return its GPU memory to training."""
        if not self._enable_hybrid_replicas:
            return
        ...
```

`sync` 与 `colocate_async` 的差别是 `abort` / `resume` 两个调用、一个预热，加上换用支持续接的客户端 `FullyAsyncLLMServerClient`——**共置同步到共置异步只改这些**。

`separate_async` 多的是一个 standalone 实例组和一个跨机的 checkpoint engine。**训练池上默认没有任何推理引擎**：两个 `switch_*` 直接返回，训练卡不用为推理留显存，也不必为了让位去 offload 参数和优化器，代价是预热和验证只靠 standalone 池。它的 `__init__` 里有一条断言：`train_batch_size == parameter_sync_step × ppo_mini_batch_size`。异步下的「一步」是 $$k$$ 次 mini-batch 更新加一次权重同步。

三种模式共用一个 `ReplayBuffer`，底下是 TransferQueue。共置同步的「整批」，就是缓冲里恰好有 $$B$$ 个组、全部来自当前版本（[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)）。

### 3. 选形态要写的配置

| 类别 | 配置项 | 取值 / 含义 |
|---|---|---|
| 形态选择 | `trainer.v1.trainer_mode` | `sync` \| `colocate_async` \| `separate_async` |
| 资源 | `trainer.nnodes` × `trainer.n_gpus_per_node` | 训练池（共置下即全部） |
| ^^ | `actor_rollout_ref.rollout.nnodes` × `actor_rollout_ref.rollout.n_gpus_per_node` | standalone rollout 池（`separate_async`） |
| ^^ | `actor_rollout_ref.rollout.tensor_model_parallel_size` | 推理实例 TP |
| 异步节奏 | `trainer.v1.separate_async.parameter_sync_step` | $$k$$：几次 mini-batch 更新同步一次权重（默认 `4`） |
| ^^ | `trainer.v1.separate_async.hybrid_rollout.enable_switch` | 训练池空闲时兼职 rollout（默认 `false`） |
| 过期上限 | `trainer.v1.sampler.max_off_policy_threshold` | $$s$$：一个组从提交到取样最多跨几个版本（默认 `8`；`null` 表示不限制） |

Table: 选形态要写的配置

预热批数、过期后丢弃还是等待见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)，权重同步后端见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)，完整的配置清单见[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)。

> [!NOTE] 旧 trainer `fully_async_policy` 的参数名
>
> 第五章按卡数对比的实验来自 verl-recipe 的 `fully_async_policy`，它用的是 verl v0.9.1 的旧 trainer，参数名不同：`staleness_threshold`、`trigger_parameter_sync_step`、`use_dynamic_resource_scheduling` 分别对应这里的 `max_off_policy_threshold`、`parameter_sync_step`、`enable_switch`。新任务直接用 v1 的内置模式。

### 4. 用计时器对上一步的时间线

用 verl 的计时器名字（`timing_s/*`）把三种模式的一步对上：

![三种模式的一步时间线（timing_s/*）](/img/in-post/rl-system-topologies-trainer-mode-timers.svg)

段宽不按比例，只表示先后。计时器的包含关系：

1. 三种模式走的都是同一个 `PPOTrainer._step_once`，`old_log_prob`、`adv` 每种模式都有，`reward` 只在奖励模型与训练共用卡时出现，`ref` 只在算法用到参考模型时出现；区别只在 `gen` 和 `update_weights` 里包了什么。
2. `sync`：`on_sample_end()` 里 sleep，算在 `gen` 里；`update_weights` 走 naive 卡内同步，含 wake_up、显存切换。
3. `colocate_async`：abort + sleep 也在 `on_sample_end()` 里，同样算进 `gen`，不单独计时。rollout 与训练仍在同一组卡上轮流，但训练器取的是缓冲里已完成的组，不等长尾；被中断的序列在 `update_weights` 之后 resume，下一轮续接。
4. `separate_async`：`gen` 到 `update_actor` 跑 $$k$$ 次（`parameter_sync_step`，默认 4）才 `update_weights` 一次，权重跨机发给 standalone 池。`gen` 接近 0 说明训练器不用等样本。standalone 池一直在生成，只在同步权重时 abort → 接收 → resume。

## 八、决策表

| 场景 | 建议形态 | 理由 |
|---|---|---|
| 7B–32B dense，$$\bar L \le 8\text{K}$$，长尾占比低于 35%，≤ 64 卡 | 共置同步（`sync`） | 切换便宜、on-policy 干净、无配比问题；异步最多快 1.3 倍，不值得让样本过期 |
| 同上，但长尾占比高于 35%（$$L_{max} \ge 32\text{K}$$、DAPO 过滤） | 共置异步（`colocate_async`） | 改一个配置就省掉长尾，不改资源布局 |
| 32B–70B dense，≥ 128 卡，回答长度重尾 | 分离异步（`separate_async`） | 训练侧要 TP × PP、推理侧要 TP = 2–4 的多实例，两侧配置分开；卡多时共置的长尾浪费按卡数放大 |
| MoE（几百 B 总参数） | 分离异步 + `sharded_nixl` 或增量同步 | 训练侧与推理侧的 EP 度不同，共置几乎不可能；权重同步经 rank 0 是几十秒到几分钟，每个训练 rank 直接写能压到几秒（要求推理侧是 vLLM bf16） |
| Agent 训练（环境等待方差大） | 分离异步 + 部分 rollout | $$f > 0.7$$，共置不可用；环境的 CPU 集群是第三个池（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)） |
| PPO（有价值模型） | 共置或分离，配比往训练侧挪 | 训练侧 FLOP 翻倍，2 : 1 变 1 : 1 |
| 严格 on-policy 的算法研究、复现论文 | 共置同步 | 任何异步都改变样本分布，比较实验要先排除它 |
| 异构集群（训练卡 + 推理卡） | 分离 | 只有分离能让推理跑在没有 NVLink / IB 的卡上 |

Table: RL 系统形态的决策表

两条对每一行都适用：

- **从共置同步开始，加异步的每一档都要拿 reward 曲线对照**。形态是系统决定，但它改变样本分布；[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的 off-policy 指标是判断这一档能不能加的依据。
- **卡越多，越不该等长尾**。共置同步的长尾浪费是「全部卡 × 长尾时间」，随卡数线性增长。先换异步；两侧的并行配置合不到一起、或要分开扩容时，再分离。`fully_async_policy` 那组实验里共置 64 → 128 卡几乎没提速，而异步 64 → 128 从 189 降到 151 秒。

## 九、本文小结

- **两个独立的选择**：等不等最长的回答（同步 / 异步）决定省多少时间；分不分两个池（共置 / 分离）决定并行配置、扩容和要不要跨机同步。
- **8B 推理场景、64 张卡**：共置同步 810 秒，分离同步 1500 秒，一步流水 764 秒，共置异步 613 秒，分离异步 618 秒。
- **异步 ≈ 共置同步 − 长尾**。长尾占比从 10% 到 70%，加速从 1.07 倍到 2.5 倍；公开实验里 verl 内置模式是 1.55–1.62 倍，长尾更重的 DAPO 7B 是 1.92–2.66 倍，后者有一部分来自旧策略前向的口径和两侧重叠。
- **长尾变长时共置同步先撑不住**，一步流水紧跟着，异步不受影响。卡越多浪费越大：64 → 128 卡几乎不提速。
- **配比按两边时间相等解**，不按 FLOP。有长尾时要解方程（46 : 18），没有长尾时就是时间比（42 : 22）；回答变长，配比就要往 rollout 一侧挪。
- **verl 的三种模式**共享控制流与样本缓冲：`sync` 到 `colocate_async` 只多中断与续写，`separate_async` 多一个独立的 rollout 池和跨机同步。

| 项 | 公式 | 说明 |
|---|---|---|
| 共置同步 | $$T_{thr} + T_{tail} + T_t + T_{switch} + T_{sync}$$ | $$T_t = T_{fwd} + T_{train}$$ |
| 全步 MFU | $$\sum T_i \eta_i / \sum T_i$$ |  |
| 分离同步 | $$T_{gen}(n_r) + T_{train}(n_t)$$ | 比共置慢 |
| 分离 + 一步流水 | $$\max(T_{thr}\,n/n_r + T_{tail},\ T_t\,n/n_t) + T_{sync}$$ | 配比要解方程 |
| 异步 | $$T_{thr} + T_t$$ | 分离时取最优配比 $$n_r / n_t = T_{thr} / T_t$$ |
| 异步的加速比 | $$1 / (1 - f \cdot T_{gen} / (T_{gen} + T_t))$$ | $$f = T_{tail} / T_{gen}$$ |

Table: 各种形态的墙钟、MFU 与配比公式速查

**落地顺序**：

1. 用《负载画像》的 `rl_ledger.py` 算出你的任务在全部卡上的 $$T_{thr}$$、$$T_{tail}$$、$$T_t$$，代进上表，看异步能快多少。
2. 先用 `sync` 跑通，记下 reward 曲线作对照。
3. 在 8 卡上分别用 `sync` 与 `colocate_async` 各跑 20 步。`timing_s/gen` 的差就是你的长尾，reward 曲线的差就是样本过期的代价。
4. 两侧的并行配置合不到一起，或者要单独加一边的卡，再换 `separate_async`，按 $$T_{thr} / T_t$$ 定初始配比。
5. 训练中持续看 `timing_s/gen` 与缓冲里样本的版本，配比偏了就调。

## 十、自测

1. 为什么“同步分离比共置更差”？给出一个数字直觉。

   <details markdown="1"><summary>答案</summary>

   共置：生成用 64 卡、训练用 64 卡，两段串行，一步 810 s；同步分离 46 : 18：生成只用 46 卡（吞吐部分慢 64/46 ≈ 1.39×，生成 602 → 760 s）、前向与训练只用 18 卡（慢 64/18 ≈ 3.56×，208 → 739 s），仍然串行，一步 1500 s，任一时刻总有 18 或 46 张卡在等。换成同步分离的最优配比 37 : 27 也要 1390 s。

   </details>

2. 长尾占比 $$f = 50\%$$、$$T_{gen} = 600$$ s、$$T_{train} = 200$$ s：异步相对共置的加速约多少？

   <details markdown="1"><summary>答案</summary>

   异步收益 $$\approx 1 / (1 - f \cdot T_{gen} / (T_{gen} + T_{train})) = 1 / (1 - 0.5 \times 0.75) = 1.6\times$$，省掉的正是 300 s 的长尾。

   </details>

3. 异步形态的“最优配比”怎么定？为什么按时间不按 FLOP？

   <details markdown="1"><summary>答案</summary>

   $$n_r / n_t = T_{gen}^{(n)} / T_{train}^{(n)}$$（用满 $$n$$ 卡时两段的时间比，异步用 $$T_{thr}$$）；FLOP 上训练占一半、生成六分之一，时间上却是生成占四分之三：decode 的 MFU 只有个位数，按 FLOP 配会让 rollout 池严重不足。且回答变长时比例漂移，要动态调。

   </details>

4. HybridFlow 的“单控制器 + worker 组”怎么让三种形态共用一套代码？代价是什么？

   <details markdown="1"><summary>答案</summary>

   算法数据流写在一个 driver 上，worker 组（actor、rollout、ref、critic）到资源池的映射决定形态——同一池是共置、不同池是分离；异步再加上样本缓冲与权重版本。代价是数据经过控制器（verl v1 用 TransferQueue 只传元数据）与每次调用的同步点（server 模式 rollout 绕开）。单控制器与 worker 组的展开见[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)，TransferQueue 见[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。

   </details>

5. 回答长度方差从小变大，共置、一步流水、异步各怎么变？为什么卡越多共置越亏？

   <details markdown="1"><summary>答案</summary>

   共置墙钟随长尾线性增长（全部卡等最长的那条）；一步流水的 $$\max$$ 里生成项含 $$T_{tail}$$，几乎同样敏感；异步不敏感（长回答慢慢生成，训练器不等）。卡越多吞吐部分越短、长尾不变，长尾占比上升，64 → 128 卡几乎不提速。

   </details>

6. 共置异步没有分离，为什么也能到约 613 秒？它和分离异步各适合什么时候？

   <details markdown="1"><summary>答案</summary>

   省时间靠的是「凑够一批就训练，没写完的下次接着写」，与分不分池无关：共置异步是 405.3 + 207.8 = 613 s，分离异步是 618 s。卡不多、模型放得下时用共置异步，不用定配比、不用跨机同步；两侧要用不同的并行配置或卡型、或要单独加一边的卡时用分离异步。

   </details>

[^q0]: **共置同步**：64 张卡先全部生成、再全部训练，$$405 + 196 + 208 = 810$$ 秒，全步 MFU 13%（[第二章](#二共置时分复用)）。**分离同步**（46 : 18）：任一时刻只有一个池在干活，$$760 + 739 = 1500$$ 秒，7%；改成一步流水，两池重叠，$$\max(760, 739) + 4 = 764$$ 秒，14%，样本晚一步（[第三章](#三分离空分复用)）。**异步**：凑够一批就训练，没写完的换上新权重接着写，省掉 196 秒长尾；放在同一组卡上是 613 秒，放在两个池上（42 : 22）是 618 秒，都是 17% 出头（[第四章](#四异步拆掉同步墙)）。
[^q1]: **共置同步先撑不住**：长尾多一秒，它就多一秒；一步流水几乎一样，因为 rollout 池仍在等；异步不受影响。长尾占比从 10% 到 70%，异步的加速从 1.07 倍到 2.5 倍。卡越多，等长尾浪费的卡时越多，64 → 128 卡几乎不提速。详见[第五章](#五长尾敏感性哪种形态先撑不住)，怎样选见[第八章](#八决策表)。
