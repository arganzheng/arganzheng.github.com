---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（06）：系统形态——共置、分离与异步"
subtitle: "RL System Topologies: Colocated, Disaggregated and Asynchronous"
tags: [RL, verl, vLLM, Ray, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：配置与源码按 verl v0.10.0 核对。异步现在由 v1 trainer 自带的 `colocate_async` / `separate_async` 提供；早先独立的 `fully_async_policy`、`one_step_off_policy` 两套实现已移到 [verl-recipe](https://github.com/verl-project/verl-recipe/tree/fa64d1c166404985e7e35fe935db1260d7059555)，只能配 verl v0.9.1 使用。`separate_async` 默认不再在训练卡上放推理实例。

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算出的三段时间——生成 602 秒（其中长尾 196 秒）、前向 72 秒、训练 136 秒——是在"64 张卡先全部做生成、再全部做训练"的前提下算的。这只是三种可能之一。同样 64 张卡，也可以 46 张只做生成、18 张只做训练，两边同时跑；还可以更进一步，让训练不等生成、生成不等训练，各自按自己的节奏走。三种安排下，一步的墙钟分别是 **810 秒、约 760 秒、约 610 秒**，全步 MFU 分别是 **13%、14%、17%**——差别看起来不大，但那是因为《负载画像》的长尾假设（$$L_{max} / \bar L = 4$$）相当温和。把长尾放到推理模型训练里常见的程度，或者把 Agent 环境的等待加进来，第三种安排会比第一种快两到三倍。verl 的公开实验里，长尾不同的任务上测到的是 1.6 倍到 2.7 倍。

这三种安排就是 RL 后训练系统的三种**形态**：**共置**（colocate，所有角色在同一组卡上时分复用）、**分离**（disaggregate，rollout 与训练各占一个 GPU 池，空分复用）、**异步**（async，在分离之上拆掉每步的同步墙）。它们不是三个框架的三个默认值，而是在同一张账上做的三种交换：共置用切换换来"每个阶段都用满全部卡"，分离用固定配比换来"两类负载各用合适的配置、可以重叠"，异步用样本过期换来"没有任何一方在等"。这一篇的内容：

1. 把三种形态的时间模型建出来，看每一种把 GPU 用到几成、代价在哪、什么时候先撑不住；
2. 讨论 rollout : train 的 GPU 配比怎么定、为什么它在训练过程中会变；
3. 落到 verl 的三种 trainer 模式——`sync`、`colocate_async`、`separate_async`——看同一套控制流怎样只靠换配置切换形态。

三个作业由谁指挥，[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)讲过：单控制器写算法流程，多个 worker 组各自执行。三种形态的差别全部在"worker 组怎样映射到 GPU"这一层，控制流不变。

本篇的核心问题：

> **同样 64 张卡、同样的 GRPO 配置，共置、分离（46 : 18）与异步三种形态下，一步的墙钟时间与 GPU 利用率各是多少？[^q0] 回答长度的方差从小变大时，哪种形态先撑不住？[^q1]**

本篇沿用《负载画像》的符号与 8B 推理场景（$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$、$$L_{max} = 32\text{K}$$、64 × H100）。所有时间都是模型估算，公开实验数字注明出处。

## 一、总览

本篇按**先建三种形态的时间模型、再比较、再落到实现**组织：第二到四章依次讲共置、分离、异步，每一种是在前一种上做一个动作；第五章把长尾放大，看哪种形态先撑不住；第六章讲分离与异步都要定的 rollout : train 配比；第七章落到 verl 的三种 trainer 模式；第八章收成一张决策表。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：三种形态各算一遍时间，再看长尾敏感性与配比，落到 verl 的配置，最后给决策表
flowchart TB
    subgraph TOPO["三种形态的时间模型（第二到四章）"]
        direction TB
        C2["<b>共置：时分复用（第二章）</b><br/>• 时间线与利用率模型<br/>• 换来的与付出的"]
        C3["<b>分离：空分复用（第三章）</b><br/>• 同步分离为什么更差<br/>• 一步流水<br/>• 换来的与付出的"]
        C4["<b>异步：拆掉同步墙（第四章）</b><br/>• 流式生成与训练<br/>• 收益的来源，异步的四个刻度<br/>• 异步付出的"]
        C2 -- "把卡切成两池，各做一件事" --> C3
        C3 -- "连「一波」的边界也拆掉" --> C4
    end
    C5["<b>长尾敏感性（第五章）</b><br/>• 按长度方差参数化<br/>• 三种形态的墙钟怎么变<br/>• 长尾从哪来"]
    C6["<b>配比（第六章）</b><br/>• 静态解<br/>• 为什么会变，怎样动态调<br/>• 配比之外的两个自由度"]
    C7["<b>verl 的三种 trainer 模式（第七章）</b><br/>• 一套控制流、共享的样本通路<br/>• 配置项速查<br/>• 三种模式的一步时间线"]
    C8["<b>决策表（第八章）</b><br/>• 给定模型、任务与卡数选哪种"]
    C4 -- "长尾变长时，哪种先撑不住" --> C5
    C5 -- "分离与异步都要定两池的卡数" --> C6
    C6 -- "同一套控制流怎样只靠配置切换" --> C7
    C7 -- "收成选择依据" --> C8
    classDef topo fill:#e3f2fd,stroke:#1565c0;
    classDef cmp fill:#fff8e1,stroke:#f9a825;
    classDef impl fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4 topo;
    class C5,C6 cmp;
    class C7,C8 impl;
```

**说明**：

- **共置**：所有角色在同一组卡上轮流用，每段都用满全部卡，代价是显存切换和长尾拖住全部卡（[第二章](#二共置时分复用)）。
- **分离**：两池同步轮流跑反而更差，靠一步流水才重叠，重叠就引入一步 off-policy（[第三章](#三分离空分复用)）。
- **异步**：训练不等生成、生成不等训练，吃掉长尾，代价是样本过期要显式控制（[第四章](#四异步拆掉同步墙)）。
- **长尾敏感性**：回答长度的方差从小到大，三种形态的墙钟各怎么变，为什么公开实验的加速比本篇的估算大（[第五章](#五长尾敏感性哪种形态先撑不住)）。
- **配比**：rollout : train 由两边时间相等推出，回答长度随训练变长时要往 rollout 一侧挪（[第六章](#六配比怎么定为什么会变)）。
- **verl 的三种 trainer 模式**：`sync`、`colocate_async`、`separate_async` 共享同一份控制流和样本通路，只换资源池映射（[第七章](#七verl-的三种-trainer-模式)）。
- **决策表**：给定模型、任务与卡数，选哪种形态（[第八章](#八决策表)）。

### 1. 共置、分离、异步：一步各几分钟

| 形态 | GPU 划分 | 生成 | 前向 + 训练 | 一步墙钟 | 全步 MFU | 谁在等谁 |
|---|---|---|---|---|---|---|
| 共置（同步） | 64 轮流 | 602 s | 208 s | 810 s | 13% | 训练器等 rollout 的长尾；推理引擎等训练 |
| 分离（同步） | 46 : 18 | 760 s | 740 s | 1500 s | 7% | 两边都在等对方——比共置更差 |
| 分离 + 一步流水 | 46 : 18 | 760 s | 740 s | 764 s | 14% | 长尾仍在生成侧；训练用上一步的样本 |
| 异步（流式） | 42 : 22 | 618 s | 605 s | 618 s | 17% | 没有人等；样本平均过期 < 1 步 |

Table: 三种形态在 8B 推理场景下的账

### 2. 从 810 秒到 618 秒：三个动作，每个买到什么、付出什么

这四行不是四种并列的方案，而是**从共置出发连做三个动作**的结果。每个动作各买到一样东西，也各付出一样东西——而最贵的那个代价（off-policy）是在第二个动作就付了的，不是第三个：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：从 810 秒到 618 秒：三个动作各买到什么、各付出什么
flowchart TB
    A0["<b>起点：共置同步（810 s，MFU 13%）</b><br/>• 64 张卡先全做生成 602 s，再全做前向与训练 208 s<br/>• 严格 on-policy，没有任何算法代价<br/>• 两段之间一道墙：生成不完，训练器无事可做"] --> M1["动作一：把 64 张卡切成两池，各做一件事"]
    M1 --> A1["<b>分离同步（1500 s，MFU 7%）——反而更差</b><br/>• 生成池 46 张卡要 760 s，训练池 18 张卡要 740 s<br/>• 同步墙还在，所以两池依旧轮流工作<br/>• 每一时刻都有一个池完全闲着"]
    A1 --> M2["动作二：让训练用上一步生成的样本"]
    M2 --> A2["<b>分离 + 一步流水（764 s，MFU 14%）</b><br/>• 两池真正重叠，墙钟 = 较慢的那一池<br/>• 代价：样本过期一步——<b>重叠必然引入 off-policy</b><br/>• 长尾仍留在生成侧，一秒没少"]
    A2 --> M3["动作三：拆掉「一波」的边界"]
    M3 --> A3["<b>异步流式（618 s，MFU 17%）</b><br/>• 不等最后一条回答，序列跨权重版本继续生成<br/>• 196 s 的长尾被吃掉，吞吐部分摊在 42 张卡上<br/>• 代价：过期从 1 步变成 0.x–$$k$$ 步，必须显式控制"]
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef mid fill:#fff8e1,stroke:#f9a825;
    classDef good fill:#e8f5e9,stroke:#2e7d32;
    classDef act fill:#e3f2fd,stroke:#1565c0;
    class A0 base;
    class A1 bad;
    class A2 mid;
    class A3 good;
    class M1,M2,M3 act;
```

**说明**：

- **分离本身不省时间**。把 64 张卡切成两池、两边仍然一步一步同步地轮流跑，是最差的安排：每一时刻只有一个池在工作。分离的价值只在**重叠**，而重叠一定引入 off-policy，哪怕只有一步，详见[第三章](#三分离空分复用)。
- **off-policy 的账在动作二就记下了**。很多人把 off-policy 当成「异步的代价」，其实只要让两池重叠，样本就已经不是当前策略生成的了。异步做的是把过期量从固定的 1 步变成可调的 $$k$$ 步，并把它控制住（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。
- **按这个模型，共置到异步的收益几乎全部来自长尾**。生成的 602 秒里 405.3 秒是吞吐部分、196 秒是等最长的几条回答；异步把这 196 秒吃掉了（训练器不等最后一条，序列跨版本继续生成），吞吐部分则按卡数比例摊在 42 张卡上。长尾占比越高，收益越大：《负载画像》的假设下是 1.3 倍，verl v1 trainer 自己的对比（Qwen3.5-35B-A3B、32K 回答上限）是 **1.6 倍**，7B、28K 上限、128 卡的 DAPO 实验是 **2.35 倍**，为什么差这么多见[第五章](#五长尾敏感性哪种形态先撑不住)。
- **配比是从时间比推出来的，而时间比会变**。46 : 18 或 42 : 22 是让两边的时间相等；回答长度随训练涨一倍，生成时间涨一倍多而训练时间只涨一倍，配比就要往 rollout 一侧挪。生产系统里配比是运行时可调的量，[第六章](#六配比怎么定为什么会变)给公式。

### 3. 三种形态是同一张账上的三种交换

|  | 共置 colocate | 分离 disaggregate | 异步 async |
|---|---|---|---|
| 复用方式 | 时分：同一组卡轮流 | 空分：两个池各做一件事 | 空分 + 拆掉同步墙 |
| 每阶段卡数 | 全部 | 各自的池 | 各自的池 |
| 两段能否重叠 | 否 | 可以（一步流水） | 完全重叠 |
| 显存 | 训练状态与 KV 池轮流占 | 各占各的 | 各占各的 |
| 权重同步 | 卡内（CUDA IPC） | 跨机（NCCL / RDMA） | 跨机，且推理引擎在生成中换权重 |
| 长尾 | 拖住全部卡 | 拖住 rollout 池 | 被吞掉（部分 rollout / 流式） |
| 样本新鲜度 | 严格 on-policy | 过期 1 步 | 过期 0.x–k 步，可控 |
| 新增机制 | 显存切换（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） | 配比 · 跨机同步（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)） | staleness · 部分 rollout · 缓冲（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)） |

Table: 共置、分离、异步三种形态的逐项对照

共置独有的显存换手在[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)展开，异步独有的样本过期在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)展开，分离要的跨机同步[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)讲过；本篇只把三种形态的时间与利用率算清楚。

### 4. 换形态时，哪些东西会变

这一篇的另一半结论是：**换形态并不需要改算法代码**。下表把一个 RL 作业里的东西按「谁创建、活多久、谁能看见、换形态时变不变」列出来，最后一列全是「不变」的那几行，就是[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)那套编程模型的价值所在：

| 对象 | 谁创建 | 活多久 | 谁能看见 | 换形态时变不变 |
|---|---|---|---|---|
| 算法数据流（`generate → reward → logprob → advantage → update → sync`） | 单控制器的 driver 进程 | 整个作业 | 只有 driver | **不变**：从提交、取样到 `update_actor`，三种 trainer 模式共享同一份 `step()` / `_step_once()`；`sync` 在各模式的 `on_step_end` 钩子里，走哪条链路随模式不同 |
| worker 组（`RayWorkerGroup`，一组 Ray actor） | driver 启动时创建 | 整个作业 | driver 能按组调用，组内 rank 彼此可见 | **不变**：组还是那几个组 |
| 分发 / 收集方式（`@register(dispatch_mode=…)`） | 代码里声明 | 方法级 | 只有单控制器这一层 | **不变**：算法不知道组里有几张卡 |
| 资源池（Ray placement group） | driver 按配置创建 | 整个作业 | Ray 调度器 | **会变**——而且只有它会变：共置是几个角色映射到同一个池，分离是给 rollout 单开一个池 |
| 训练状态与 KV 池在卡上的共存关系 | 各 worker 自己 | 整个作业 | 只有本进程 | **会变**：共置下两者轮流占同一张卡，分离下各占各的（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） |
| 权重同步走的链路 | checkpoint engine | 每步一次 | 两侧的 worker | **会变**：共置走卡内 CUDA IPC，分离与异步走跨机 NCCL / RDMA（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)） |
| 一步的样本 batch | 推理引擎产生，存进样本队列 | 一步；异步下可跨步滞留 | 调用里只传键与标签，worker 按键自取 | **会变**：同步形态下是「一次调用的返回值」，异步形态下是「从缓冲里取满一个 batch」（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)） |
| 「一步」这个边界本身 | 控制器 | 一步 | driver | **会变**：异步下训练器不再有自然的步边界，checkpoint 要多存缓冲与在飞请求 |

Table: 一个 RL 作业里的八样东西：谁创建、活多久、谁能看见、换形态时变不变

**说明**：

1. **变的全在下半张表**，而且都是「东西放在哪、走哪条链路」这类部署问题；上半张表——算法流程、组的划分、分发方式——一行都不变。这就是单控制器编程模型要换来的东西，也是 verl 能用一套代码覆盖三种形态的原因。
2. **唯一的例外是最后一行**。异步拆掉的不只是等待，还有「一步」这个概念：batch 从缓冲里取，样本的版本、长度、完成时间都是混的。这件事没法藏在接口后面，所以它向上影响算法（要修正）、向下影响运维（checkpoint 要多存三样东西）。

> [!NOTE] Java 经验参照：一次组调用不是一批独立任务
>
> 「单控制器写流程、worker 组负责执行」这个分层，和在 Java 里把业务编排留在一个服务里、把并行计算交给 `ExecutorService` 是同一个思路：调用方不关心下面有几个线程。不成立的地方在于一次调用的语义：`invokeAll` 提交的任务彼此独立，少一个、慢一个只影响它自己；这里对一个 worker 组的一次调用会在组内退化成集合通信，**每个 rank 都必须参与**，少一个不是抛异常而是整组静默挂住。所以 `@register(dispatch_mode=…)` 不是负载均衡策略，而是在声明「这次调用要几份输入、每个 rank 该拿哪一份」——写错了不会报参数错误，会在第一次 all-gather 上 hang 住。

### 5. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 共置 | 时分复用的时间线、利用率、代价 |
| 三 | 分离 | 空分复用为什么不省时间，一步流水省多少 |
| 四 | 异步 | 拆掉同步墙后时间怎么算，代价是什么 |
| 五 | 长尾敏感性 | 长度方差从小到大，三种形态的墙钟怎么变 |
| 六 | 配比 | rollout : train 怎么定，为什么会变，怎样动态调 |
| 七 | verl 的三种 trainer 模式 | `sync` / `colocate_async` / `separate_async` 与三种形态的对应 |
| 八 | 决策表 | 给定模型、任务与卡数，选哪种 |
| 九 | 小结 | 要点、速查表、下一篇 |
| 十 | 自测 | — |

Table: 本文的章节安排

## 二、共置：时分复用

### 1. 时间线

64 张卡轮流做三件事，每一步：

![共置同步的一步时间线（64 卡）](/img/in-post/rl-system-topologies-colocate-timeline.svg)

横轴按秒成比例。切 0.2 秒、同步 0.6 秒太短，只画成两条竖线。

一步 810 秒，全步 MFU 13%——这是《负载画像》的数字，也是共置形态的账。

### 2. 利用率模型

共置的全步 MFU 是各段 MFU 的时间加权：

$$U_{colocate} = \frac{\sum_i F_i}{n \cdot F_{peak} \cdot \sum_i T_i} = \frac{T_{gen} \eta_{gen} + T_{fwd} \eta_{fwd} + T_{train} \eta_{train}}{T_{gen} + T_{fwd} + T_{train} + T_{switch} + T_{sync}}$$

8B 推理场景：$$(602 \times 0.028 + 72 \times 0.5 + 136 \times 0.4) / 810 = 13\%$$。生成段的 2.8% 是把长尾也算进分母后的 decode MFU（吞吐部分单独看是 4%）。**共置的利用率被生成段拖低**，而生成段又被长尾拖低——两级放大。

### 3. 共置换来的

- **每个阶段用满全部卡**：训练用 64 张卡的算力，生成用 64 张卡的显存放 KV。没有配比问题——不存在"一边闲着"。
- **权重同步在卡内**：训练器与推理引擎是同一张卡上的两个进程，新权重经 CUDA IPC 交给推理进程，不走网络（8B 按 fp32 发 32 GB，一步约 0.6 秒）。
- **严格 on-policy**：每一步用的样本都是当前权重生成的，算法上最干净，reward 曲线最容易解释。
- **实现最简单**：一组卡、一组 worker、控制器顺序调用；verl 的默认模式 `sync` 就是它。

### 4. 共置付出的

- **显存切换**：每步两次（生成前放下训练状态、建 KV 池；训练前反过来），8B 场景不到 1 秒，但带着 CUDA graph 重捕获、KV 池重分配、prefix cache 失效的隐性代价，32B 以上是几秒到十几秒——[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)。
- **阶段无法重叠**：生成时训练器的算力闲着（按整个生成段平均，64 张卡的 989 TFLOPS 只用了 2.8%），训练时推理引擎的 KV 池不存在。
- **长尾拖住全部卡**：196 秒里 64 张卡都在为几条序列服务，这是共置最大的浪费。$$L_{max} / \bar L$$ 越大、回答长度分布越宽，浪费越大；Agent 训练里一条卡在十分钟测试上的轨迹能让 64 张卡等十分钟。
- **两类负载共用一套并行配置的卡**：推理引擎想要 TP = 1（8B 一卡一实例、并发最大），训练器在大模型上想要 TP × PP；共置下两者各自建自己的进程组，卡数必须一致，配置上互相牵制。

共置适合的是：模型不大（训练状态 + 推理权重 + KV 池在一张卡上放得下、切换便宜）、回答长度分布不太宽、需要严格 on-policy 或者追求实现简单。7B–32B 的推理模型 GRPO，多数团队从共置开始。

## 三、分离：空分复用

### 1. 同步分离为什么更差

把 64 张卡切成 rollout 池 $$n_r$$ 张、训练池 $$n_t$$ 张。生成时间的吞吐部分按卡数反比（每张卡的 decode 吞吐不变、卡少了步数多），长尾不变（它取决于最长那条序列，不取决于卡数）；前向与训练按算力反比：

$$T_{gen}(n_r) = 405.3 \times \frac{64}{n_r} + 196, \qquad T_{train}(n_t) = (72 + 136) \times \frac{64}{n_t}$$

如果两池仍然一步一步同步地轮流——训练池等 rollout 池生成完、rollout 池等训练池训练完再同步权重——一步墙钟是两者之**和**：46 : 18 时 $$760 + 740 = 1500$$ 秒，比共置的 810 慢将近一倍，全步 MFU 7%。原因很简单：**任一时刻只有一个池在干活**，而共置至少每个阶段全部卡都在干。分离本身不省任何时间，它只是把"一段时间全部卡做 A、另一段全部卡做 B"变成"一段时间 46 张做 A、另一段 18 张做 B"。

### 2. 一步流水

分离的价值只在重叠。最简单的重叠是**一步流水**（one-step-off / one-step-overlap）：第 $$t$$ 步训练用第 $$t-1$$ 步生成的样本，同时 rollout 池用第 $$t-1$$ 步的权重生成第 $$t$$ 步的样本。两池同时工作，一步墙钟是两者之**最大值**：

$$T_{step} = \max\big(T_{gen}(n_r),\ T_{train}(n_t)\big) + T_{sync}$$

![一步流水：rollout 池与训练池](/img/in-post/rl-system-topologies-one-step-overlap.svg)

训练池 740 秒先做完，要等 rollout 池生成完 batch $$t$$（760 秒）才能同步 $$\theta_t$$。同步只有几秒（32 GB 按 fp32 跨机，约 4 秒），图里放大了。

46 : 18 时 $$\max(760, 740) + 4 \approx 764$$ 秒，比共置快 6%，全步 MFU 14%。收益不大，原因也清楚：**长尾还在**——rollout 池仍然要等最长的那条序列，只是这段时间训练池不再陪着等；而吞吐部分摊到 46 张卡上比 64 张慢。

一步流水的代价是样本过期恰好一步（用 $$\theta_{t-1}$$ 的样本更新 $$\theta_t$$），多数报告里几乎无损。verl-recipe 的 [`one_step_off_policy`](https://github.com/verl-project/verl-recipe/tree/fa64d1c166404985e7e35fe935db1260d7059555/one_step_off_policy) 是它的实现，在 Qwen2.5-Math-7B、DAPO、2 × 16 张 H20 上报告总时间比共置快 23%（FSDP2）和 40%（Megatron），收益取决于长尾占比。这个 recipe 固定在 verl v0.9.1 上；verl v0.10.0 自带的模式里没有单独的一步流水，要分离就直接用下一章的流式异步。

### 3. 分离换来的

- **两侧各用合适的并行配置与卡型**：rollout 池可以是 TP = 1 的多实例、用 FP8 权重、甚至用推理卡（H20、L40S）；训练池用 TP × PP、要 NVLink 与 IB。异构集群在这里有意义。
- **推理引擎常驻**：不再每步 sleep / wake，KV 池、CUDA graph、prefix cache 都留着；只需要接收新权重。
- **可以重叠**：一步流水或更深的异步。
- **各自独立扩缩**：rollout 慢就加 rollout 卡，训练慢就加训练卡——这是共置做不到的（共置加卡两边一起加）。

### 4. 分离付出的

- **配比要事先定**：$$n_r : n_t$$ 定错一边就闲着。46 : 18 是让两边时间相等的解，而"相等"随训练推进会变（第六章）。
- **权重同步跨机**：verl 的 FSDP 训练侧按 fp32 发，32 GB 从训练池广播到 46 张 rollout 卡，400 Gb/s IB 下约 4 秒；671B MoE 是分钟级——[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。
- **两个池的显存都不能借给对方**：训练池的 18 张卡在训练时显存紧、生成时全空；rollout 池反过来。
- **至少一步 off-policy**（若要重叠）。

## 四、异步：拆掉同步墙

### 1. 流式生成与训练

一步流水还有一道墙：训练池每步要等 rollout 池**整批**生成完。异步形态把批的概念在 rollout 侧拆掉，三件事同时在跑：

1. 推理引擎持续运行，完成一条序列就把它放进样本缓冲；
2. 训练器从缓冲里取满一个 mini-batch 就更新一次，每更新 $$k$$ 次向推理引擎同步一次权重；
3. 正在生成的序列不中断（或中断后用新权重继续——**部分 rollout**），完成后带着「它由哪几个版本的权重生成」的标签进缓冲。

![异步：流式生成与训练](/img/in-post/rl-system-topologies-async-streaming.svg)

生成时间里**长尾消失了**：没有人等最后一条序列——它完成后进缓冲，被下一个 batch 用掉。生成时间只剩吞吐部分：$$T_{gen}(n_r) = 405.3 \times 64 / n_r$$；训练时间不变。平衡点 $$405.3 / n_r = 208 / n_t$$，$$n_r + n_t = 64$$，解出 $$n_r \approx 42$$、$$n_t \approx 22$$，两边各约 613 秒；取整成 42 : 22 后生成侧 $$405.3 \times 64 / 42 = 618$$ 秒、训练侧 605 秒——一步（相当于 8192 条样本的更新）**618 秒**，全步 MFU 17%，比共置快 1.3 倍。

{% include anim.html name="rl-system-topologies-colocate-disaggregate-async-separate-async-steps" title="separate_async 一步里流式生成、按提交步取样与权重同步的逐步演示（缩小为 B = 4 个组、k = 2）" %}

### 2. 收益的来源

从共置的 810 到异步的 618，省下的 192 秒几乎等于长尾的 196 秒。**异步的全部收益就是把长尾吞掉**；吞吐部分并没有变快，只是摊在了更少的卡上。所以异步的收益取决于长尾占生成时间的比例——第五章专门算。《负载画像》的 $$L_{max} / \bar L = 4$$ 下长尾占三分之一，收益 1.3 倍；推理模型训练里常见的 $$L_{max} = 28\text{K}$$–$$32\text{K}$$、$$\bar L$$ 几 K、分布重尾，长尾占一半以上，收益到两倍以上。

verl v1 trainer 的文档给了三种内置模式的对比，用同样的 4 个节点、各跑 150 步（Qwen3.5-35B-A3B，Megatron 训练、vLLM TP4，`train_batch_size = 64`，DAPO-Math-17k，回答上限 32768，平均约 12.7K）：

| 模式 | 资源划分 | 150 步总时间 | 相对 `sync` | 合计 token/s |
|---|---|---:|---:|---:|
| `sync`（共置同步） | 4 节点共置 | 22.79 h | 1.00× | 12053 |
| `colocate_async`（共置异步） | 4 节点共置 | 14.72 h | 1.55× | 18852 |
| `separate_async`（分离异步） | 2 节点训练 + 2 节点 rollout | 14.10 h | 1.62× | 18829 |

Table: verl v0.10.0 三种内置 trainer 模式的公开对比

**说明**：

1. 两种异步的收益几乎一样大，而它们只有一点相同：训练器不等最长的几条回答。**收益来自吞掉长尾，不来自分离**，与上面的模型一致。
2. 分离多出来的价值在别处：两侧各用各的并行配置、推理引擎不用每步 sleep / wake、可以分开扩容。

卡数变多时会怎样，要看 verl-recipe 里 [`fully_async_policy`](https://github.com/verl-project/verl-recipe/tree/fa64d1c166404985e7e35fe935db1260d7059555/fully_async_policy)（美团搜索团队，固定在 verl v0.9.1）的一组实验，Qwen2.5-Math-7B、DAPO、回答上限 28K、H20：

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

### 3. 异步的四个刻度

"异步"不是一个开关，是一个刻度：

| 刻度 | 样本过期 | 长尾处理 | 收益 | 代价 |
|---|---|---|---|---|
| 一步流水（k = 1，整批） | 恰好 1 步 | rollout 池仍等整批 | 小 | 几乎无损 |
| 流式 + 缓冲（k = 1，逐条） | 0–1 步 | 训练器不等最后一条，rollout 池仍在跑它 | 中 | 缓冲区、变长 batch |
| 流式 + staleness 上限 k | 0–k 步 | 同上，且允许缓冲里有过期样本 | 大 | off-policy 修正 |
| 流式 + 部分 rollout | 一条序列跨版本 | 换权重时在飞序列不丢、继续生成 | 最大 | 一条序列由几个策略生成 |

Table: 异步的四个刻度

`fully_async_policy` 把它们叫做 mode a–d，同一实验里从"流式"到"流式 + staleness 0.5 + 部分 rollout"，收益从 1.6 倍到 2.35 倍。verl v1 的两种异步模式直接落在最后一档：部分 rollout 是内置行为，没有开关，要控制的只有 staleness 上限。每往下一档，系统多一个机制、算法多一个要修正的偏差——[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的内容。

### 4. 异步付出的

- **off-policy**：训练用的样本来自 $$k$$ 步前的权重，重要性比偏离 1；部分 rollout 下一条序列的前半段和后半段来自不同策略。这些要靠 staleness 上限、重要性采样修正、decoupled loss 来控制（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）；效果上多数报告"$$k \le 2$$–4 几乎无损"，但每换一个任务都要重新验证。
- **权重同步在生成中进行**：推理引擎不再有"空闲期"可以换权重，要么中断在飞请求（部分 rollout：保存已生成的 token，换权重后续接），要么让请求自然排空（等待，浪费）。verl 的 `abort → update_weights → resume` 三步就是前者。
- **训练器不再有"一步"的自然边界**：batch 是从缓冲里取的，样本来源的版本、长度、完成时间都是混合的；checkpoint 要保存缓冲区与在飞请求的状态（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)）。
- **可观测更难**：reward 曲线的横轴是"训练器更新次数"还是"消耗的样本数"要说清楚；staleness、缓冲深度、两侧的 idle 比例是新增的必看指标。

## 五、长尾敏感性：哪种形态先撑不住

### 1. 参数化

把生成时间拆成吞吐部分 $$T_{thr}$$ 与长尾 $$T_{tail}$$，记长尾占比 $$f = T_{tail} / (T_{thr} + T_{tail})$$，训练侧（前向 + 训练）时间 $$T_t$$。三种形态的一步墙钟（分离与异步都按最优配比、忽略同步时间）：

| 形态 | 一步墙钟 |
|---|---|
| 共置 | $$T_{thr} + T_{tail} + T_t$$ |
| 分离 + 一步流水 | 解 $$n_r$$：$$T_{thr} \cdot 64 / n_r + T_{tail} = T_t \cdot 64 / (64 - n_r)$$，墙钟 = 两边相等的值 |
| 异步（流式） | $$T_{thr} + T_t$$（两池各摊一部分，总卡数不变，长尾消失） |

Table: 三种形态的一步墙钟（最优配比、忽略同步）

异步的墙钟是 $$T_{thr} + T_t$$——**恰好等于"共置但没有长尾"**：两池分别做两件事、卡数按时间比分配，总卡时与 64 张卡轮流做一样。由此得到：**异步 ≈ 共置 − 长尾**，其余一切（配比、跨机同步、staleness）都是为了拿到这一项付的代价。

### 2. 数字

固定吞吐部分 405.3 秒、训练侧 208 秒，改变长尾：

| 长尾 $$T_{tail}$$ | $$f$$ | 共置 | 分离 + 一步流水 | 异步 | 异步 / 共置 | 对应的场景 |
|---:|---:|---:|---:|---:|---:|---|
| 45 s | 10% | 658 s | 644 s | 613 s | 1.07× | 对话 RL，$$L_{max} / \bar L \approx 2$$ |
| 196 s | 33% | 810 s | 755 s | 613 s | 1.32× | 《负载画像》的基线，$$L_{max} / \bar L = 4$$ |
| 406 s | 50% | 1019 s | 928 s | 613 s | 1.66× | 推理模型，$$L_{max} / \bar L \approx 8$$ |
| 950 s | 70% | 1563 s | 1425 s | 613 s | 2.55× | 重尾分布，或 Agent 环境的等待 |
| 2400 s | 85% | 3013 s | 2837 s | 613 s | 4.9× | Agent：几条轨迹卡在十分钟的测试上 |

Table: 不同长尾下共置、分离与异步的一步墙钟

196 s 那一行的 755 秒没算同步，配比取最优的 46.4 : 17.6；前面第三章的 764 秒按整数配比 46 : 18，并加上 4 秒同步。

**共置对长尾线性敏感、异步完全不敏感、一步流水几乎和共置一样敏感**——因为一步流水只是让训练池不陪着等，rollout 池还在等。这张表回答了本篇核心问题的后半句："回答长度的方差从小变大时，哪种形态先撑不住"——共置先，一步流水紧跟着，异步不受影响。

也能解释 2.35–2.66 倍里的一大部分。那组实验是"7B、28K 上限、DAPO"，几个加长长尾的因素叠在一起：

1. DAPO 的动态过滤会丢掉全对 / 全错的组、重新生成，等于人为加长了长尾；
2. 28K 的上限让 $$L_{max} / \bar L$$ 到 8–10；
3. 卡多，吞吐部分被摊薄，长尾不变。

剩下的部分不是长尾带来的：第四章按同一张表算过，生成时间全部去掉也只到 1.7–2.0 倍，其余来自旧策略前向的口径和生成、训练的重叠。v1 trainer 的对比里平均回答就有 12.7K，$$L_{max} / \bar L$$ 只有 2.6，收益也就小一些，是 1.55–1.62 倍。

### 3. 长尾从哪来

$$f$$ 由三样东西决定，各对应一种放大器（[《负载画像》第五章「放大器：长思维链、Agent 与 MoE」](/rl-step-ledger-flops-bytes-seconds.html#五放大器长思维链agent-与-moe)）：

- **回答长度分布的形状**：推理模型的回答长度是重尾的（多数题几 K，难题打满 $$L_{max}$$），且**随训练推进变长**——R1 论文里从几百 token 涨到上万。同一任务 $$f$$ 从 0.2 涨到 0.6 是正常的。
- **$$G$$ 与 $$B$$**：一步的序列数越多，最长的那条越长（极值统计），$$f$$ 越大；同时吞吐部分也更长，$$f$$ 的变化取决于分布尾部。
- **环境**：Agent 训练里一条轨迹的墙钟由环境耗时决定（几十秒的测试 × 几十轮），方差比生成长度的方差大一个量级，$$f$$ 轻易到 0.8 以上——所以 Agent 训练几乎只能异步（[《Agentic rollout》](/agentic-rollout-multi-turn-tools-sandboxes-and-environment-services.html)）。

## 六、配比：怎么定，为什么会变

### 1. 静态解

分离与异步的配比由两侧时间相等决定。两侧的时间都随卡数反比时，卡数比就等于时间比：

$$\frac{n_r}{n_t} = \frac{T_{gen}^{(64)}}{T_{train}^{(64)}} = \frac{\text{生成在全部卡上的时间}}{\text{前向 + 训练在全部卡上的时间}}$$

8B 推理场景异步：$$405.3 / 208 \approx 2$$，即 2 : 1（42 : 22）；一步流水的生成侧含长尾，长尾不随卡数缩短，不能直接用时间比，要解方程 $$405.3 \times 64 / n_r + 196.4 = 207.8 \times 64 / (64 - n_r)$$，得 $$n_r \approx 46.4$$，取 46 : 18。对话场景（$$\bar L = 1\text{K}$$，16 卡）生成 47 秒、前向 + 训练 63 秒，配比约 3 : 4——回答短时训练侧反而是大头；32B 推理场景生成 1556 秒、前向 + 训练 849 秒，接近 2 : 1；PPO 多一个价值模型，训练侧翻倍，配比往训练侧挪。

一个常见的误区是按 FLOP 配：FLOP 上训练是生成的 3 倍，会得出 1 : 3；按时间是 2 : 1，**方向相反**。配比一定按时间。

### 2. 为什么会变

配比的输入——$$T_{gen}$$ 与 $$T_{train}$$——在训练过程中变：

- **回答变长**：$$\bar L$$ 翻倍，$$T_{resp}$$ 翻倍、每条 KV 翻倍、并发减半，生成时间涨到 2–4 倍；训练时间只随 token 数涨 2 倍。配比从 2 : 1 变成 3 : 1 或 4 : 1。R1 一类的训练里这是**必然发生**的。
- **DAPO 式过滤**：过滤掉的组要重新生成，生成侧的有效工作量随"全对率"上升而增加。
- **课程**：难题比例上升，回答更长、环境更慢。
- **训练侧的动态 batch**：按 token 打包的 micro-batch 让训练 MFU 在长回答下略升。

结果是：第一步最优的配比，到第 500 步可能让训练池空转一半——或者反过来。verl v1 里看 `timing_s/gen`：`separate_async` 下它就是训练器等样本的时间，持续偏高说明 rollout 池小了，接近 0 而缓冲里的样本越积越旧，说明训练池小了。

### 3. 动态调配比

静态配比只能靠重启换；生产系统要能在运行中调。三种做法：

- **弹性 rollout 实例**：rollout 池是一组独立的推理实例（server 模式），加一台机器就多几个实例注册进负载均衡器；训练侧固定。要求权重同步支持动态拓扑——NIXL / Mooncake 一类的点对点传输，包括 `sharded_nixl`（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)），比 NCCL 广播（要重建进程组）合适。
- **训练池的卡兼职 rollout**：训练池在等样本时显存与算力都闲着，让它们上一组 hybrid 推理实例帮着生成，缓冲够了再切回训练。verl v1 的 `separate_async` 内置了这个形状，默认关闭，用 `trainer.v1.separate_async.hybrid_rollout.enable_switch=True` 打开（实验特性）。打开后训练池上才会建 hybrid 推理实例，`HybridEngineMode` 在 `TRAINER` 与 `ROLLOUT` 之间切换：`switch_to_rollout()` 是"同步权重 → resume 实例 → 加进负载均衡器"，`switch_to_trainer()` 是"摘掉 → abort → sleep"，被中断的请求带着已生成的部分转到 standalone 实例继续。借不借由每步结束时的估算决定：缓冲里可取的组数不到目标（默认一个 batch 的 40%），并且借卡省下的等待大于实测的切换开销，才切过去。文档报告在 2 节点训练 + 1 节点 rollout 的 Qwen3.5-35B-A3B 上，100 步从 13.15 小时降到 11.79 小时（10.3%），平均 reward 几乎相同（0.7755 与 0.7762）。
- **反过来：rollout 池的卡兼职训练**——不常见，因为训练器的进程组与并行配置不能随意变卡数。

训练池兼职的前提是**两种形态能在同一组卡上切换**——也就是说，打开这个开关后，分离形态里的训练池自己就是一个小的共置系统。[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)的显存切换在这里又出现了。

### 4. 配比之外的两个自由度

- **推理侧的并发与 TP**：$$n_r$$ 张卡可以是 $$n_r$$ 个 TP = 1 实例（并发最大、每卡吞吐最高，8B 可行），也可以是 $$n_r / 2$$ 个 TP = 2 实例（32B 必须）。TP 度提高一倍，权重副本每卡减半、KV 空间增加，但 TP 通信进入 decode 每步——《负载画像》的带宽模型里没算这项，实际会让每卡吞吐降 10–30%。
- **训练侧的 mini-batch 数**：异步下训练器每取一个 mini-batch 更新一次、每 $$k$$ 次同步权重（verl 的 `parameter_sync_step`）。$$k$$ 大，同步少、训练 MFU 高，但 staleness 大；$$k$$ 小反之。它与配比一起决定训练侧的有效吞吐。

## 七、verl 的三种 trainer 模式

### 1. 一套控制流

verl v0.10.0 的 v1 trainer（`verl/trainer/ppo/v1/`，也是唯一的 trainer）把三种形态做成同一个 `PPOTrainer` 基类的三个子类，`trainer.v1.trainer_mode` 选择：

| 模式 | 形态 | rollout 实例在哪 | 权重同步 | 样本 |
|---|---|---|---|---|
| `sync` | 共置同步 | 与 actor 同一组进程 | naive（同卡 CUDA IPC） | 整批，严格 on-policy |
| `colocate_async` | 共置 + 流式 + 部分 rollout | 同上 | naive | 流式缓冲，staleness ≤ 阈值 |
| `separate_async` | 分离 + 流式 + 部分 rollout | 独立池（standalone）；开了 `enable_switch` 时训练池上另有 hybrid | nccl / nixl / sharded_nixl / mooncake / delta_sharded 等，不能是 naive | 同上 |

Table: verl v1 trainer 的三种 trainer_mode

三个子类共享 `fit()` 与 `_step_once()`（[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)里那十来行），差别只在几个**钩子**：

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

`sync` 与 `colocate_async` 的差别是 `abort` / `resume` 两个调用、一个预热，加上换用支持续接的客户端 `FullyAsyncLLMServerClient`——**共置同步到共置异步，改动就这么小**。

`separate_async` 多的是一个 standalone 实例组和一个跨机的 checkpoint engine。**训练池上默认没有任何推理引擎**：两个 `switch_*` 直接返回，训练卡不用为推理留显存，也不必为了让位去 offload 参数和优化器，代价是预热和验证只靠 standalone 池。它的 `__init__` 里有一条断言：`train_batch_size == parameter_sync_step × ppo_mini_batch_size`——异步下"一步"被重新定义为"$$k$$ 次 mini-batch 更新 + 一次权重同步"。

### 2. 共享的样本通路

三种模式共用一个 `ReplayBuffer`（`verl/trainer/ppo/v1/replay_buffer.py`），底下是 TransferQueue。它的结构与取样见[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)；淘汰规则在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)里展开，其中过期这一条在 `sync` 模式下是 NO-OP。

也就是说，**样本通路不区分形态**——共置同步的"整批"只是"缓冲里恰好有 $$B$$ 个组、全部来自当前版本"的特例。这是 v1 统一 trainer 的核心设计：形态是资源池与钩子的事，控制流与样本通路一份。

### 3. 配置项速查

| 类别 | 配置项 | 取值 / 含义 |
|---|---|---|
| 形态选择 | `trainer.v1.trainer_mode` | `sync` \| `colocate_async` \| `separate_async` |
| 资源 | `trainer.nnodes` × `trainer.n_gpus_per_node` | 训练池（共置下即全部） |
| ^^ | `actor_rollout_ref.rollout.nnodes` × `actor_rollout_ref.rollout.n_gpus_per_node` | standalone rollout 池（separate_async） |
| ^^ | `actor_rollout_ref.rollout.tensor_model_parallel_size` | 推理实例 TP |
| 异步节奏 | `trainer.v1.separate_async.parameter_sync_step` | 几次 mini-batch 更新同步一次权重（默认 `4`） |
| ^^ | `trainer.v1.*.num_warmup_batches` | 开训前预热几个 batch 的生成（默认 `1`，可以是小数） |
| ^^ | `trainer.v1.separate_async.hybrid_rollout.enable_switch` | 训练池空闲时兼职 rollout（默认 `false`） |
| ^^ | `data.gen_batch_size` | 流式 dataloader 一次取几个 prompt；非 sync 模式下固定为 `1` |
| staleness | `trainer.v1.sampler.max_off_policy_threshold` | 一个组从 prompt 提交到取样最多跨几个版本（默认 `8`；`null` 表示不限制） |
| ^^ | `trainer.v1.sampler.max_off_policy_strategy` | `drop`（默认）\| `wait` |
| 权重同步 | `actor_rollout_ref.rollout.checkpoint_engine.backend` | `naive`（共置）\| `nccl` \| `nixl` \| `sharded_nixl` \| `mooncake` \| `delta_sharded` \| `vllm_*` |
| ^^ | `actor_rollout_ref.rollout.free_cache_engine` | 共置下是否 sleep / wake（默认 `true`） |

Table: verl v1 配置项速查

（第四章按卡数对比的实验来自 verl-recipe 的 `fully_async_policy`，它用的是 verl v0.9.1 的旧 trainer，参数名不同：`staleness_threshold`、`trigger_parameter_sync_step`、`use_dynamic_resource_scheduling` 分别对应这里的 `max_off_policy_threshold`、`parameter_sync_step`、`enable_switch`。新任务直接用 v1 的内置模式。）

### 4. 三种模式的一步时间线

用 verl 的计时器名字（`timing_s/*`）把三种模式的一步对上：

![三种模式的一步时间线（timing_s/*）](/img/in-post/rl-system-topologies-trainer-mode-timers.svg)

段宽不按比例，只表示先后。计时器的包含关系：

1. 三种模式走的都是同一个 `PPOTrainer._step_once`，`old_log_prob`、`adv` 每种模式都有，`reward` 只在奖励模型与训练共用卡时出现，`ref` 只在算法用到参考模型时出现；区别只在 `gen` 和 `update_weights` 里包了什么。
2. `sync`：`on_sample_end()` 里 sleep，算在 `gen` 里；`update_weights` 走 naive 卡内同步，含 wake_up、显存切换。
3. `colocate_async`：abort + sleep 也在 `on_sample_end()` 里，同样算进 `gen`，不单独计时。rollout 与训练仍在同一组卡上轮流，但训练器取的是缓冲里已完成的组，不等长尾；被中断的序列在 `update_weights` 之后 resume，下一轮续接。
4. `separate_async`：`gen` 到 `update_actor` 跑 $$k$$ 次（`parameter_sync_step`，默认 4）才 `update_weights` 一次，权重跨机发给 standalone 池。`gen` 接近 0 说明训练器不用等样本。standalone 池一直在生成，只在同步权重时 abort → 接收 → resume。

`colocate_async` 是一个容易被忽略的中间态：它**没有分离**，rollout 与训练还是在同一组卡上轮流，收益只来自"训练器不等长尾"——生成阶段的时长由缓冲取够 $$B$$ 个组决定，最长的几条序列被中断、下一步续接。它适合卡数不多、模型放得下、但长尾严重的场景：不用定配比、不用跨机同步，就拿到异步的大部分收益——第四章那组 4 节点的对比里它是 1.55 倍，分离异步是 1.62 倍。

{% include anim.html name="rl-system-topologies-colocate-disaggregate-async-colocate-async-steps" title="colocate_async 头两步的逐步演示（缩小为 B = 2 个组、预热 1 批）：取够 B 个组就 abort 与 sleep，训练后续接" %}

## 八、决策表

前面的模型收成的决策表：

| 场景 | 建议形态 | 理由 |
|---|---|---|
| 7B–32B dense，$$\bar L \le 8\text{K}$$，长尾占比 < 30%，≤ 64 卡 | 共置同步（`sync`） | 切换便宜、on-policy 干净、无配比问题；异步收益 < 1.3× 不值得引入 staleness |
| 同上但长尾占比 > 40%（$$L_{max} \ge 32\text{K}$$、DAPO 过滤） | 共置异步（`colocate_async`） | 改一个配置就拿到吞长尾的收益，不改资源布局 |
| 32B–70B dense，≥ 128 卡，回答长度重尾 | 分离异步（`separate_async`） | 训练侧要 TP × PP、推理侧要 TP = 2–4 的多实例，两侧配置分开；卡多时共置的长尾浪费按卡数放大 |
| MoE（几百 B 总参数） | 分离异步 + `sharded_nixl` 或增量同步 | 训练侧与推理侧的 EP 度不同，共置几乎不可能；权重同步经 rank 0 是几十秒到几分钟，每个训练 rank 直接写能压到几秒（要求推理侧是 vLLM bf16） |
| Agent 训练（环境等待方差大） | 分离异步 + 部分 rollout | $$f > 0.7$$，共置不可用；环境的 CPU 集群是第三个池（[《Agentic rollout》](/agentic-rollout-multi-turn-tools-sandboxes-and-environment-services.html)） |
| PPO（有价值模型） | 共置或分离，配比往训练侧挪 | 训练侧 FLOP 翻倍，2 : 1 变 1 : 1 |
| 严格 on-policy 的算法研究、复现论文 | 共置同步 | 任何异步都改变样本分布，比较实验要先排除它 |
| 异构集群（训练卡 + 推理卡） | 分离 | 只有分离能让推理跑在没有 NVLink / IB 的卡上 |

Table: RL 系统形态的决策表

两个跨行的原则：

- **从共置同步开始，加异步的每一档都要拿 reward 曲线对照**。形态是系统决定，但它改变样本分布；[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的 off-policy 指标是判断"这一档能不能加"的依据。
- **卡越多，越该分离**。共置的长尾浪费是"全部卡 × 长尾时间"，随卡数线性增长；分离的配比与同步开销基本不随卡数变。`fully_async_policy` 那组实验里共置 64 → 128 卡几乎没提速，而异步 64 → 128 从 189 降到 151 秒。

## 九、本文小结

### 1. 要点回顾

- RL 系统的三种形态是**同一张账上的三种交换**：共置用显存切换换"每阶段用满全部卡"，分离用固定配比换"两侧各用合适配置、可重叠"，异步用样本过期换"没有人等"。
- 三种形态共用[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)的**单控制器 + worker 组**，差别只在 worker 组到资源池的映射。
- **同步分离比共置更差**（两池轮流，任一时刻只有一个在干活）；分离的价值只在重叠，而重叠至少引入一步 off-policy。
- **异步 ≈ 共置 − 长尾**：拆掉同步墙的收益几乎全部来自长尾，吞吐部分并不变快。长尾占比 $$f$$ 从 10% 到 70%，异步 / 共置从 1.07× 到 2.5×；公开实验里，verl v1 内置模式在 Qwen3.5-35B-A3B 上是 1.55–1.62×，7B、28K 上限、DAPO 的重尾场景是 1.92–2.66×（其中一部分来自旧策略前向的口径和两侧重叠）。
- **共置对长尾线性敏感，一步流水几乎同样敏感，异步不敏感**——这是"哪种形态先撑不住"的答案。卡越多，共置的长尾浪费越大：64 → 128 卡几乎不提速。
- **配比按时间不按 FLOP**（方向相反），且随回答变长而漂移；生产系统看训练器等样本的时间（`timing_s/gen`）动态调，做法是弹性 rollout 实例或训练池兼职 rollout（`separate_async` 的 `enable_switch`，默认关闭）——打开后训练池自己就是一个小共置系统。
- verl v1 的 `sync` / `colocate_async` / `separate_async` 共享控制流与 replay buffer，差别在几个钩子：`sync` 到 `colocate_async` 只多 `abort` / `resume`；`separate_async` 多一个 standalone 实例组与跨机 checkpoint engine。

### 2. 公式速查

| 项 | 公式 | 说明 |
|---|---|---|
| 共置墙钟 | T_gen + T_fwd + T_train + T_switch + T_sync | T_gen = T_thr + T_tail |
| 共置全步 MFU | Σ(T_i · η_i) / Σ T_i |  |
| 分离（同步） | T_gen(n_r) + T_train(n_t) | 比共置差 |
| 分离 + 一步流水 | max(T_thr·n/n_r + T_tail, T_train·n/n_t) + T_sync |  |
| 异步（流式） | T_thr + T_train（最优配比下） | ≈ 共置 − 长尾 |
| 最优配比 | n_r / n_t = T_gen^(n) / T_train^(n) | 只对异步成立（T_gen 用 T_thr）；一步流水的长尾不随卡数变，要解 T_thr·n/n_r + T_tail = T_train·n/n_t |
| 长尾占比 | f = T_tail / (T_thr + T_tail) | 异步收益 ≈ 1 / (1 − f · T_gen/(T_gen + T_train)) |

Table: 三种形态的墙钟、MFU 与配比公式速查

### 3. 下一篇

三种形态里，共置，以及分离形态打开训练池兼职 rollout 时，要在同一张卡上让训练状态与 KV 池轮流占据显存。[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算过搬的字节数（8B 每卡 2.5 GB、32B 10 GB、DeepSeek-V3 规格 47 GB），但没有算它带的隐性代价：推理引擎的 KV 池要重新分配、CUDA graph 要不要重捕获、prefix cache 全部失效、训练器的 allocator 与推理引擎的 allocator 在同一块显存上交替留下的碎片。《共置》进入 vLLM 的 sleep mode 与 `CuMemAllocator`、FSDP 的 offload 路径，把一次切换的每个动作、每条链路、每一秒算出来：

> **一个 32B 模型在 8 卡共置。每步开始生成前要把 16 字节/参数的训练状态搬走、把 KV 池建起来，训练前再反过来。每个动作搬多少字节、走哪条链路、要几秒？步时间 5 分钟时这是 2% 还是 20%？**

《共置》——训练器与推理引擎在同一组 GPU 上共存。

**实践建议**：用《负载画像》的 `rl_ledger.py` 算出你的任务在全部卡上的 $$T_{thr}$$、$$T_{tail}$$、$$T_{train}$$，代进本篇第五章的三个公式，得到三种形态的墙钟与最优配比；再在 8 卡上分别用 `sync` 与 `colocate_async` 各跑 20 步，对比 `timing_s/gen` 与 reward 曲线——前者的差就是你的长尾，后者的差就是异步的代价。

## 十、自测

1. 为什么“同步分离比共置更差”？给出一个数字直觉。

   <details markdown="1"><summary>答案</summary>

   共置：生成用 64 卡、训练用 64 卡，两段串行，一步 810 s；同步分离 46 : 18：生成只用 46 卡（吞吐部分慢 64/46 ≈ 1.39×，602 → 760 s）、前向与训练只用 18 卡（慢 64/18 ≈ 3.56×，208 → 740 s），仍然串行，一步 1500 s——任一时刻 18 或 46 张卡在等。分离只有在两段重叠时才有意义。

   </details>

2. 长尾占比 $$f = 50\%$$、$$T_{gen} = 600$$ s、$$T_{train} = 200$$ s：异步相对共置的加速约多少？

   <details markdown="1"><summary>答案</summary>

   异步收益 $$\approx 1 / (1 - f \cdot T_{gen} / (T_{gen} + T_{train})) = 1 / (1 - 0.5 \times 0.75) = 1.6\times$$——省掉的正是 300 s 的长尾。

   </details>

3. 异步形态的“最优配比”怎么定？为什么按时间不按 FLOP？

   <details markdown="1"><summary>答案</summary>

   $$n_r / n_t = T_{gen}^{(n)} / T_{train}^{(n)}$$（用满 $$n$$ 卡时两段的时间比，异步用 $$T_{thr}$$）；FLOP 上训练占一半、生成六分之一，时间上却是生成占四分之三——decode 的 MFU 只有个位数，按 FLOP 配会让 rollout 池严重不足。且回答变长时比例漂移，要动态调。

   </details>

4. HybridFlow 的“单控制器 + worker 组”怎么让三种形态共用一套代码？代价是什么？

   <details markdown="1"><summary>答案</summary>

   算法数据流写在一个 driver 上，worker 组（actor、rollout、ref、critic）到资源池的映射决定形态——同一池是共置、不同池是分离、加缓冲与版本就是异步；代价是数据经过控制器（verl v1 用 TransferQueue 只传元数据）与每次调用的同步点（server 模式 rollout 绕开）。单控制器与 worker 组的展开见[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)，TransferQueue 见[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。

   </details>

5. 回答长度方差从小变大，共置、一步流水、异步各怎么变？为什么卡越多共置越亏？

   <details markdown="1"><summary>答案</summary>

   共置墙钟随长尾线性增长（全部卡等最长的那条）；一步流水的 $$\max$$ 里生成项含 $$T_{tail}$$，几乎同样敏感；异步不敏感（长回答慢慢生成，训练器不等）。卡越多吞吐部分越短、长尾不变，长尾占比上升——64 → 128 卡几乎不提速。

   </details>

[^q0]: **共置**（64 卡先全部生成、再全部训练，中间显存换手）：墙钟 $$T_{gen} + T_{fwd} + T_{train} + T_{switch} + T_{sync}$$，每阶段用满全部卡，但生成的长尾期间训练器闲着——8B 推理场景约 810 秒、全步 MFU 13%（[第二章](#二共置时分复用)）。**同步分离**（46 : 18 轮流）比共置更差——任一时刻只有一个池在干活，墙钟 $$760 + 740 = 1500$$ 秒、全步 MFU 7%；分离的价值只在**重叠**：一步流水让第 $$t$$ 步的生成与第 $$t-1$$ 步的训练并行，墙钟 $$\max(T_{thr} \cdot 64/46 + T_{tail},\ (T_{fwd} + T_{train}) \cdot 64/18) + T_{sync} = \max(760, 740) + 4 \approx 764$$ 秒、全步 MFU 14%，代价是至少一步 off-policy（[第三章](#三分离空分复用)）。**异步**（rollout 池不停生成、训练池样本够了就训、权重按版本更新）：最优配比下墙钟 $$\approx T_{thr} + T_{train}$$——异步 ≈ 共置 − 长尾，收益几乎全部来自长尾；长尾占比 $$f$$ 从 10% 到 70%，异步 / 共置从 1.07× 到 2.5×，公开实验里 verl v1 内置模式在 35B MoE 上是 1.55–1.62×，7B、28K 上限、DAPO 的重尾场景是 1.92–2.66×（[第四章](#四异步拆掉同步墙)）。
[^q1]: **共置先撑不住**：它对长尾线性敏感、一步流水几乎同样敏感、异步不敏感；且卡越多共置的长尾浪费越大（64 → 128 卡几乎不提速）。配比按时间不按 FLOP（方向相反）且随回答变长而漂移，生产系统按训练器等样本的时间动态调——弹性 rollout 实例或训练池兼职 rollout（verl `separate_async` 的 `enable_switch`）。详见[第五章](#五长尾敏感性哪种形态先撑不住)、[第六章](#六配比怎么定为什么会变)、[第八章](#八决策表)的决策表。
