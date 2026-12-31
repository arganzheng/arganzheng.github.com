---
layout: post
series: large-scale-training
title: "大规模训练工程（10）：容错与弹性（上）——训练停了，怎样最快恢复"
subtitle: "Fault Tolerance and Elasticity (I): Detect, Restart, Reload, Recompute"
tags: [PyTorch, Megatron, torchft, Fault Tolerance, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-06-21
---

> **更新 @2026-12-29**：源码换到 PyTorch 2.16.0、Megatron Core 0.21.0、NVRx 0.7.1、torchft 0.3.1、torchtitan v0.5.0。随版本改变的结论：NVRx 0.7.1 不再提供进程内重启，第五章讲作业内重启；NCCL 超时由各 rank 自己写 dump 后 `abort()`。

Llama 3 论文（Dubey et al. 2024）给了一组很少有团队公开的数字：405B 模型在 16K 张 H100 上预训练，54 天里有 **419 次意外中断**，平均 3.1 小时一次。同一节又说，他们的有效训练时间仍然超过 90%。

也就是说，在这个规模上故障不是异常，每天都要来七八次。能做的是让每一次的代价小一点。[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)讲了状态怎样存、多久存一次；本篇讲故障发生之后，**从「有一张卡坏了」到「训练重新跑到原来的位置」，每一秒去了哪里，先缩短哪一段**。

本篇的核心问题：

> **16K 张卡平均约 3 小时坏一次（1024 卡约两天一次）。每次故障从发现到恢复训练要多久？[^q0] 其中检测、重启、加载 checkpoint、重算各占多少？[^q1] 把有效训练时间从 85% 提到 95%，最该缩短的是哪一段？[^q2]**

本篇的时长（检测多少秒、重启多少分钟）是**量级估计**，用来演示公式的用法，不是哪台集群的实测；论文里的数字都注明出处。

## 一、总览

### 1. 一次故障的分叉

出了问题，先看训练有没有停。停了，走上面一条：检测、重启、加载、重算。没停但是慢了或者算错了，走下面一条：没有报错可等，只能主动去量、去比。

![一次故障的分叉：训练停了，经过检测、重启、加载、重算四段继续训练，有副本维时只停坏的一组；训练没停但慢了或算错了，要主动找出那张卡并换掉。本篇讲上半](/img/in-post/fault-tolerance-fast-recovery-overview.svg)

上下两篇按这个分叉来分：

- **本篇**：训练停了。四段时间加起来是一次故障的代价，逐段缩短。
- [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)：训练没停，找出慢的卡和算错的卡。

### 2. 本篇的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算一次故障丢多少时间，再按检测、重启、加载与重算的顺序逐段缩短，最后是不用全体重启的副本组弹性
flowchart TB
    C2["<b>一次故障丢多少训练时间（第二章）</b><br/>• 有效训练时间的公式<br/>• 16K 卡与 1024 卡各丢多少<br/>• hang 占比决定先缩短哪一段"]
    subgraph all["全体重启：四段逐段缩短"]
        direction TB
        C3["<b>检测（第三章）</b><br/>• 崩溃几秒就知道，卡住只能等超时<br/>• NCCL watchdog 615 s，section 超时 120 s"]
        C4["<b>torchrun 重启（第四章）</b><br/>• 每个节点一个 agent<br/>• rendezvous 重新集合<br/>• 2–5 分钟花在哪"]
        C5["<b>作业内重启（第五章）</b><br/>• 热备节点顶上坏节点<br/>• 省等待，不省进程重建"]
        C6["<b>重新加载与重算（第六章）</b><br/>• 从哪份读、读多久<br/>• 平均重算半个间隔"]
        C3 -->|"知道停了，怎样重新拉起"| C4
        C4 -->|"没有节点顶替，要等"| C5
        C5 -->|"进程起来了，状态从哪来"| C6
    end
    C7["<b>副本组弹性（第七章）</b><br/>• 只停坏的那一组<br/>• quorum、作废一步、从邻居拷参数"]
    C8["<b>三种恢复方式怎样选（第八章）</b><br/>• 同一次 hang，三条路各要多久<br/>• 三个框架各有什么"]
    C9["<b>演练（第九章）</b><br/>• 杀一个 rank<br/>• 杀一个副本组"]
    C2 -->|"哪一段最长，先缩短它"| C3
    C6 -->|"能不能不让全体停下"| C7
    C7 --> C8
    C8 -->|"选好之后，主动弄坏一次"| C9
    classDef acc fill:#e8f5e9,stroke:#2e7d32;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef ela fill:#f3e5f5,stroke:#6a1b9a;
    classDef ver fill:#fff3e0,stroke:#ef6c00;
    class C2 acc;
    class C3,C4,C5,C6 step;
    class C7,C8 ela;
    class C9 ver;
```

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一次故障丢多少训练时间 | 多久坏一次<br/>有效训练时间的公式<br/>四个场景<br/>先缩短哪一段 |
| 三 | 检测 | 崩溃与卡住<br/>NCCL watchdog<br/>section 超时 |
| 四 | torchrun 重启 | agent 的主循环<br/>rendezvous 的四个超时<br/>一次重启的时间账 |
| 五 | 作业内重启 | 省哪一段<br/>六步<br/>store 里的键怎样变 |
| 六 | 重新加载与重算 | 从哪份读<br/>加载多久<br/>重算多少 |
| 七 | 副本组弹性 | quorum<br/>一个 step 里的三次交互<br/>HSDP 的梯度 |
| 八 | 三种恢复方式怎样选 | 对照表、三框架 |
| 九 | 演练 | 杀一个 rank、杀一个副本组 |
| 十 | 小结 | 要点、源码位置、配套代码 |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、一次故障丢多少训练时间

### 1. 多久坏一次

Llama 3 论文第 3.3.4 节的统计：

| 项 | 数字 |
|---|---|
| 规模与时长 | 16384 张 H100，54 天 |
| 中断 | 466 次，其中 47 次计划内，419 次意外 |
| 原因 | 约 78% 是确认或疑似的硬件问题；GPU（含 HBM3）占 58.7% |
| 结果 | 有效训练时间 >90%；只有 3 次需要显著的人工介入 |

Table: Llama 3 405B 预训练的中断统计（Dubey et al. 2024，§3.3.4）

$$54 \times 24 / 419 = 3.09$$ h，乘 16384 张卡，单卡约 5 万小时，合 5.8 年。单看一张卡相当可靠，放在一起就是每三小时坏一次。集群的平均故障间隔 M 与卡数 N 成反比：

$$
M = \frac{M_{gpu}}{N}
$$

本篇和[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#三多久存一次)一样取 $$M_{gpu}$$ = 5 万小时：**16384 卡 M = 3.05 h（10986 s），1024 卡 M = 48.8 h**。

这里的「单卡故障」是记账单位：网卡、交换机、软件 bug 造成的中断都摊到了卡上。所以要用集群实际的中断频率反推，不要抄 GPU 的数据手册。

### 2. 有效训练时间的公式

先用一组好算的数。观察 10 小时训练：

- 坏了 4 次。
- checkpoint 每 10 分钟存一次，每次让训练停 30 秒。
- 一次故障要检测 4 分钟、重启 5 分钟、加载 1 分钟。

| 要算的量 | 取值 | 怎么来的 |
|---|---:|---|
| 总时间 | 600 min | 观察窗口 |
| 平均故障间隔 M | 150 min | 600 / 4 |
| 一次故障的损失 L | 15 min | 检测 4 + 重启 5 + 加载 1 + 平均重算 10 / 2 = 5 |
| 故障损失合计 | 60 min | 4 × 15 |
| 保存停顿合计 | 25.7 min | 有用时间 514.3 ÷ 10 = 51.4 次，每次 0.5 min |
| 有用的训练时间 | 514.3 min | 600 − 60 − 25.7 |
| 有效训练时间 G | 85.7% | 514.3 / 600 |

Table: 有效训练时间的一个纸笔算例（10 小时、4 次故障）

平均重算取半个间隔，因为故障落在两次保存之间的哪一刻都有可能。

写成一般形式。记检测、重启、加载的时间为 $$T_d$$、$$T_r$$、$$T_l$$，保存间隔为 τ，保存停顿为 δ：

- 故障损失占总时间的 $$L/M$$，其中 $$L = T_d + T_r + T_l + \tau/2$$。
- 剩下的时间里，每训练 τ 就要停 δ，摊进 $$1 + \delta/\tau$$。

$$
G = \frac{1 - \dfrac{T_d + T_r + T_l + \tau/2}{M}}{1 + \dfrac{\delta}{\tau}}
$$

代回上面的例子：$$(1 - 15/150) / (1 + 0.5/10) = 0.9 / 1.05 = 85.7\%$$。

公式忽略了二阶项，比如重启期间又坏一次。

### 3. 公式里的每个量由谁决定

| 量 | 由谁决定 | 量级（假设，非实测） |
|---|---|---|
| M | 硬件质量与卡数 | 16K 卡约 3 小时，1024 卡约 2 天 |
| T_d 检测 | 有人报错还是只能等超时 | 崩溃几秒<br/>hang 默认 10 分钟 |
| T_r 重启 | 有没有热备节点 | torchrun 重启 2–5 分钟<br/>作业内重启同为分钟级，不用等替换节点 |
| T_l 加载 | checkpoint 放在哪、多少 rank 一起读 | 几十秒到几分钟 |
| τ/2 重算 | 保存间隔 | 见下 |
| δ 保存停顿 | 同步还是异步、存储多快 | 几秒到几分钟 |

Table: 有效训练时间公式里的量由谁决定

τ 不用单独选。[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#三多久存一次)推导过，给定 δ 和 M，最优间隔是 $$\sqrt{2\delta M}$$。16K 卡上查那张表：

- δ = 300 s（慢存储上同步写）：τ = 43 min，保存加重算共占 23%。
- δ = 11 s（快存储上同步写）：τ = 8.2 min，共 4.5%。
- δ = 10 s（异步）：τ = 7.8 min，共 4.3%。

### 4. 检测时间要按 hang 的比例加权

故障分两种。进程崩溃、CUDA 报错，几秒内就有人知道；**hang 是某个 rank 卡住、谁也不报错，只有这种才要等满超时**。设 hang 占故障的比例为 $$h$$，平均检测时间是

$$
T_d = h \cdot T_{hang} + (1 - h) \times 5\ \text{s}
$$

$$T_{hang}$$ = 600 s 时：

| h | 0 | 20% | 50% | 100% |
|---|---:|---:|---:|---:|
| 平均 T_d | 5 s | 124 s | 302 s | 600 s |

Table: hang 占比与平均检测时间

$$h$$ 取多少，没有公开数据。Llama 3 把 1.7% 的中断归因为 NCCL watchdog 超时，但那是按根因分的类，别的硬件故障也可能先表现成 hang。所以本篇把它当变量，给出 0 到 100% 的结果。

### 5. 四个场景

| 场景 | 参数 | 1024 卡（M = 48.8 h） | 16K 卡（M = 3.05 h） |
|---|---|---|---|
| A 慢存储上同步保存 | δ = 300 s<br/>hang 等 600 s，T_r = 300 s，T_l = 120 s | 93.8%–94.1% | 75.6%、74.6%、70.8%<br/>最大项：重算 11.7% |
| A2 快存储上同步保存 | δ = 11 s，其余同 A | 98.3%–98.6% | 91.8%、90.8%、86.5%<br/>最大项同 B |
| B 异步保存 | δ = 10 s，其余同 A | 98.4%–98.7% | 92.0%、91.0%、86.7%<br/>最大项：h 低于一半是重启，高于一半是检测 |
| C 再缩短三段 | δ = 10 s<br/>hang 等 120 s，T_r = 180 s，T_l = 60 s | 98.7%–98.8% | 93.6%、93.4%、92.6%<br/>最大项：重算 2.1%，保存 2.0%，重启 1.6% |

Table: 四个场景的有效训练时间（16K 卡一列依次是 h = 0、20%、100%；时长都是假设值）

场景 C 的三个时长这样取：

- hang 等 120 s：NVRx 文档示例给一个训练 step 设的超时，见[第三章](#三检测怎样知道训练停了)。
- T_r = 180 s：不用等替换节点，拆法见[第五章](#五作业内重启热备节点顶上坏节点)。
- T_l = 60 s：checkpoint 放在本地盘。

验算场景 C、h = 100%：$$L = 120 + 180 + 60 + 469/2 = 594$$ s，$$G = (1 - 594/10986) / (1 + 10/469) = 92.6\%$$。

把 B 和 C 拆成五项：

![16K 卡上损失时间的五项构成，随 hang 占比变化](/img/in-post/fault-tolerance-fast-recovery-five-terms.svg)

**说明**：

- **1024 卡上几个场景差别不大**。两天才坏一次，每次丢 20 分钟只占 0.7%。所以千卡以下很少有人专门做容错。
- **A → B 提高约 16 个点，全部来自 δ**。改异步，或者把存储提到 500 GB/s（A2），效果几乎一样。
- **B 里最大的一项随 h 变**。两条线在 $$T_d = T_r = 300$$ s 处相交，$$h = (300 - 5) / (600 - 5) \approx 50\%$$。
- **B → C 提高 1.6 到 5.9 个点**。重启拿回 1.1 个点，加载 0.5 个点，与 h 无关；检测在 h = 20% 时拿回 0.9 个点，h = 100% 时 4.4 个点。

### 6. 从 85% 到 95%，先缩短哪一段

按顺序看三个条件：

1. **保存要停几分钟：先缩短 δ。** 它同时决定保存和重算两项，是唯一能一次拿回十几个点的量。同步写只要十来秒的，这一步已经做完了。
2. **δ 已经是十秒量级：看 hang 的比例 h。**
   - h 低于约一半，最大的是**重启**。能省的是等替换节点的时间，办法是在作业里预留热备节点。
   - h 高于约一半，最大的是**检测**。把 hang 的超时从 10 分钟改到 2 分钟。
3. **加载最后看**，它通常最小。

h 不用猜：翻自己集群最近几十次中断的日志，数有多少次是等到超时才发现的。改超时只是一个参数，占比不高也值得顺手做，只是别指望它拿回很多。

这几步走完，按本篇的假设是 92.6%–93.6%。再把 δ 从 10 s 降到 2 s，h = 0、20%、100% 时分别是 95.9%、95.7%、94.9%。还想更高，只能少坏几次，或者让一次故障不停下全体，那是[第七章](#七副本组弹性只停坏的那一组)的办法。

## 三、检测：怎样知道训练停了

### 1. 崩溃有人报错，卡住没人报错

| | 崩溃 | 卡住（hang） |
|---|---|---|
| 例子 | 进程收到信号退出<br/>CUDA 调用返回错误，`dmesg` 里有 Xid<br/>NCCL 报错、Python 异常 | 某个 rank 停在一个 kernel 里<br/>链路断了但没报错<br/>数据加载卡住、死锁 |
| 其他 rank 看到什么 | 很快连接断开 | 在下一次集合通信上安静地等 |
| 谁先发现 | 本节点的 agent 看到进程退出 | 只有计时器 |
| 检测时间 | 几秒 | 超时设多久就是多久 |

Table: 崩溃与卡住的差别

等待的一方分不清「对方慢」和「对方死了」，所以 hang 只能靠超时。能设超时的地方有三层，**最短的那个说了算**：

| 层 | 计的是什么 | 默认 |
|---|---|---|
| 通信层：NCCL watchdog | 一次集合通信从发起到完成 | 10 分钟 |
| 框架层：NVRx 监视进程 | 训练循环的一个区段，或两次心跳之间 | 不设就不生效 |
| 应用层：step 时间告警 | 一个 step | 自己写；通常只告警，不杀进程 |

Table: 三层超时各计什么

### 2. NCCL watchdog：把卡住变成崩溃

PyTorch 给每次集合通信记一个 `WorkNCCL`，每个进程组有一个 watchdog 线程看着这些记录。它的作用是**让卡住的进程自己退出**，这样 agent 就能看见：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：NCCL 超时的路径：watchdog 每秒检查，超时的 rank 自己写 Flight Recorder 文件，等 15 秒后 abort 进程
flowchart TB
    W["<b>① watchdog 每 1 s 醒一次</b><br/>• timeoutWatchdog() 逐个检查未完成的 WorkNCCL"]
    Q{"② 从发起到现在<br/>超过 timeout？"}
    D["<b>③ 本 rank 写 dump</b><br/>• runAbortHooks() 写 Flight Recorder 文件<br/>• 等 15 s，给写文件留时间"]
    K["<b>④ ::abort()</b><br/>• 进程收到 SIGABRT，退出码 −6<br/>• agent 看到 worker 失败，开始重启"]
    N["<b>不退出，直接返回</b><br/>• 错误处理模式不拆除<br/>• 或进程组开了 enable_reconfigure"]
    W --> Q
    Q -->|"没有"| W
    Q -->|"超时，或 NCCL 报错"| D
    Q -->|"超时，但属于例外"| N
    D --> K
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef wait fill:#fff8e1,stroke:#f9a825;
    class W step;
    class D wait;
    class K bad;
```

- **超时值**来自 `init_process_group(timeout=)`，默认 10 分钟。
- **dump 是每个 rank 各写各的**，内容是最近的集合通信记录，怎么读见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)。
- 所以一次 hang 的检测时间是**超时加 15 秒**，默认 615 秒。

| 变量 | 默认 | 作用 |
|---|---|---|
| TORCH_NCCL_ASYNC_ERROR_HANDLING | 代码默认 3<br/>torchrun 在没设时设成 1<br/>torchtitan 强制设 3 | 超时 / 错误的处理模式：<br/>0：不退出，训练会一直挂着<br/>1：先 abort communicator，再退出进程<br/>2：只 abort communicator<br/>3：跳过 abort communicator，直接退出进程 |
| TORCH_FR_DUMP_ON_TIMEOUT | 开 | 超时时写 Flight Recorder 文件 |
| TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC | 15000 | 写完 dump 到 `abort()` 之间等多久 |

Table: 与 NCCL 超时相关的三个环境变量

两个进程就能看到这个行为。进程组超时设 3 秒，rank 1 在 all-reduce 前睡 6 秒（CPU、gloo 实测）：

```text title="rank 0 等 3 秒后超时（CPU、gloo）"
rank 1: 睡 6s 模拟 hang（不进 all_reduce）
rank 0: 3.0s 后捕获 RuntimeError: [gloo/transport/uv/unbound_buffer.cc:65]
        Timed out waiting 3000ms for recv operation to complete
rank 1: 醒来，此时 rank 0 已超时
```

gloo 把超时抛成异常，NCCL 的 watchdog 则结束整个进程，计时的思路一样。

**把超时调短是最便宜的一步**，但它必须大于正常情况下最长的等待。同步保存、数据加载的卡顿，都会让其他 rank 在下一次集合通信上等。

### 3. section 超时：不同阶段用不同的超时

一个 step 5 秒，保存一次可能几分钟。只有一个超时值，就只能按最长的那个设。NVRx 的 `fault_tolerance` 模块把训练循环划成几个**区段**（section），各设各的超时：

```text title="NVRx 文档示例的固定超时"
--ft-rank-section-timeouts=setup:900,step:120,checkpointing:600
--ft-rank-out-of-section-timeout=180
```

也就是 step 卡住 2 分钟就杀，是 watchdog 默认值的五分之一。它由三方配合：

- **启动器 `ft_launcher`**：代替 `torchrun`。拉起训练进程之前，先给每个 rank 起一个监视进程。
- **训练进程**：进入和离开区段时，经本机 socket 告诉自己的监视进程（`start_section` / `end_section`）。
- **监视进程 `RankMonitorServer`**：计时。超时就对自己盯着的 rank 发 `SIGKILL`，剩下的交给 agent。训练进程重启时它不重启。

Megatron 用 `--enable-ft-package` 接上这套机制，`megatron/training/ft_integration.py` 划了四个区段：`setup`（第一次迭代之前）、`step`、`checkpointing`、`tensor_metrics`，其余时间归 `out-of-section`。

> [!NOTE] section 超时的四个坑
> - **默认没有任何超时生效**，不在命令行里给值就等于没开。
> - 前几个 iteration（`--ft-num-warmup-iters`，默认 5）不算进 `step` 区段，这几步里卡住不受 120 s 约束。
> - `--calc-ft-timeouts` 会按观测值更新超时，存进 checkpoint 目录的 `ft_state.json`，下次启动时读回来，**可能覆盖命令行里的值**。
> - 只设环境变量 `PET_FT_CFG_PATH` 指向 YAML 文件，会用默认值跑起来而且不报错，参数要走命令行。

### 4. 同一次 hang，两种超时各在什么时候动手

![一个 rank 卡住之后，NVRx 监视进程在 120 秒动手，NCCL watchdog 在 615 秒动手](/img/in-post/fault-tolerance-fast-recovery-hang-timeline.svg)

**说明**：

- 监视进程每 5 秒查一次，实际动手在 120 到 125 秒之间。
- 卡在 Python 里的那个 rank 手上没有未完成的集合通信，它的 watchdog 无从超时；是其余 rank 的 watchdog 先退出，agent 才跟着动手。section 超时盯的是进程本身，没有这个死角。
- 两种超时要排好先后：section 的 `step` 超时短，NCCL 的留作最后一道防线。

知道停了，下一步是把几千个进程重新拉起来。

## 四、重启：torchrun 重新拉起全部进程

### 1. 每个节点一个 agent，只通过共享 store 协调

`torchrun` 在每个节点上起一个 **agent**，由它拉起并看管本节点的训练进程（worker）。agent 之间不直接通信，只读写一个共享的 store。

一个 worker 挂了，**所有节点的 worker 都要重启**。NCCL communicator 是全局的，少一个成员，其他人的下一次集合通信都会失败。与其等它们各自超时，不如一起重来。

> [!NOTE] 从 torchrun 到 agent 的调用链
> `torch/distributed/run.py` 的 `main()` 把命令行变成 `LaunchConfig`（`launcher/api.py`），`launch_agent()` 创建 rendezvous handler 和 `LocalElasticAgent`（`elastic/agent/server/local_elastic_agent.py`），再调 `agent.run()`。

### 2. agent 的主循环

`SimpleElasticAgent._invoke_run()`（`elastic/agent/server/api.py`）：

```text title="SimpleElasticAgent._invoke_run 的主循环"
_initialize_workers(worker_group)           ← _rendezvous() 拿到 group_rank / world_size / store，_start_workers() 拉起进程
while True:
    sleep(monitor_interval)                 ← 默认 0.1 s
    result = _monitor_workers(worker_group) ← LocalElasticAgent 里检查每个子进程的存活与退出码
    SUCCEEDED   → _exit_barrier()，返回
    UNHEALTHY / FAILED
        remaining_restarts > 0 → remaining_restarts -= 1；_restart_workers()（= _stop_workers + _initialize_workers）
        否则                  → _stop_workers()，返回 FAILED
    HEALTHY
        rdzv_handler.num_nodes_waiting() > 0 → 有新节点在等着加入：_restart_workers()（成员变化不计入 restarts）
```

- **`--max-restarts` 默认是 0**：不加它，任何一个 worker 挂掉整个任务就结束。
- 每个 agent 各数各的剩余次数。
- 「有新节点在等」也会触发重启，这就是弹性的入口：回来的节点在 store 里排队，大家重启一次把它接进来。

重启后的训练脚本**不需要知道自己是被重启的**，只要保证「启动时有 checkpoint 就加载」。真要知道，读环境变量 `TORCHELASTIC_RESTART_COUNT`。

### 3. rendezvous：这一轮有哪些节点、各是几号

agent 重启 worker 之前，要先回答三个问题：这一轮有哪些节点，各自是几号，用哪个 store。这个过程叫 **rendezvous**。节点数由 `--nnodes=min:max` 给出范围，规则有三条：

1. 到齐 `max` 个，立即完成。
2. 到了 `min` 个还不到 `max`，再等 `last_call`（默认 30 秒），期间来的节点也接纳。
3. 一直不到 `min`，等 `join`（默认 600 秒）之后失败。

完成时把参与者排序，依次编号。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：rendezvous 的分支与四个超时：到 max 立即完成，到 min 后再等 last_call，join 超时则 FAILED
flowchart TB
    S["<b>节点启动 / 重启</b><br/>• _RendezvousJoinOp 写入参与者列表<br/>• 每 5 s _keep_alive 刷新心跳"] --> Q1{"参与者数 ≥ max_nodes？"}
    Q1 -->|"是"| DONE["<b>完成</b><br/>• complete = True，分配 group_rank / world_size / store<br/>• worker 运行中，_sanitize 剔除 15 s 无心跳的节点"]
    Q1 -->|"否"| Q2{"参与者数 ≥ min_nodes？"}
    Q2 -->|"是"| LC["<b>last_call 等待</b><br/>• 从达到 min 起等 last_call（默认 30 s）<br/>• 期间新节点可继续加入"]
    LC -->|"又有节点来"| Q1
    LC -->|"last_call 超时"| DONE
    Q2 -->|"否，未到 join 超时：sleep 后 sync() 再看"| Q1
    Q2 -->|"否，join 超时（默认 600 s）"| FAIL["<b>RendezvousTimeoutError</b><br/>agent 返回 FAILED"]
    DONE -->|"num_nodes_waiting > 0：有新节点在等"| RS["<b>agent _restart_workers()</b><br/>• 成员变化不计入 max_restarts<br/>• 参与者全部退出后 round += 1"] --> S
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef wait fill:#fff8e1,stroke:#f9a825;
    class DONE ok;
    class FAIL bad;
    class LC wait;
```

还有两个与心跳有关的时间：每个节点每 5 秒刷新一次自己的时间戳，15 秒没刷新就被剔除。四个超时用 `--rdzv-conf join_timeout=…,last_call_timeout=…` 改。

看一次节点掉线时 store 里的状态怎样变。例子取 `min` = 2、`max` = 4，三个节点 n0、n1、n2，黄格是与左边一列不同的字段：

![rendezvous 的状态在节点掉线前后的变化，与各 agent 的快照](/img/in-post/fault-tolerance-fast-recovery-rendezvous-state.svg)

- **② n2 掉线**：心跳过期，被移出。n0 的 worker 先失败，agent 先重启；这一轮仍是 `complete`，它只能进 `wait_list`。n1 看到有人在等，也重启。
- **③ 重新集合**：参与者清空之后 `round` 加 1，n0、n1 重新加入，达到 `min` 时才设 `deadline`，完成那一刻统一编号。
- **下半张图**：两个 agent 拿着同一版快照同时写回，后到的因为令牌过期而失败，丢掉本地改动，在新状态上重算。

> [!NOTE] store 放在哪
> - `--rdzv-backend=c10d`：用 PyTorch 自己的 `TCPStore`，放在一个节点上，不需要额外服务。那个节点挂了，整个 rendezvous 就不可用。
> - `--rdzv-backend=etcd-v2`：放在 etcd 里，store 本身高可用。
> - 默认值是 `static`：固定地址，不支持弹性。

> [!NOTE] Java 经验参照：rendezvous 与 ZooKeeper 式的成员管理
>
> rendezvous 和用 ZooKeeper / etcd 管一组进程的成员关系很像：成员写在一个共享存储里，各自定期续约，续约超时就被摘掉；成员变了，所有人拿到新一轮的配置，`round` 相当于版本号。不一样的有三处：
>
> - **不选主**：谁是 rank 0，是完成时按节点排序依次编号的结果，没有竞选。
> - **默认后端不是高可用的**：c10d 的 store 在一个节点上，那个节点挂了整个 rendezvous 就不可用。
> - **没有多数派约束**：防脑裂要靠别的机制，[第七章](#七副本组弹性只停坏的那一组)里 torchft 的 quorum 才有「报到的必须超过活着的一半」这一条。

### 4. 一次 torchrun 重启的时间账

| 阶段 | 量级 | 省它的办法 |
|---|---|---|
| agent 发现 worker 退出 | &lt; 1 s | `monitor_interval` 默认 0.1 s |
| 杀掉本节点其余 worker（SIGTERM → 等待 → SIGKILL） | 秒级 | — |
| rendezvous：写状态、等其他节点、last_call | 5–40 s | min == max<br/>c10d 后端<br/>调 `last_call_timeout` |
| 拉起新进程：Python 解释器、import torch 与框架 | 10–30 s | 镜像与依赖放本地盘 |
| CUDA context、加载 kernel、TE/Triton JIT | 10–60 s | 预编译 kernel 缓存 |
| `init_process_group` + 各并行组的 NCCL communicator（TP/PP/DP/CP/EP 每组一个，每个要 bootstrap 与拓扑探测） | 20 s–数分钟 | 减少进程组数量<br/>NCCL 的懒初始化让第一次通信才建 comm（把成本挪到 T_l 之后） |
| 数据集索引、tokenizer、数据加载器 worker 进程 | 10–60 s | 索引预先建好并缓存 |
| 坏节点要换掉时：等调度器补一个节点 | 取决于集群 | 作业里预留热备节点（第五章） |
| **合计（不含等节点）** | **2–5 分钟** | |

Table: 一次 torchrun 重启的时间账（数字是量级，非实测）

- **千卡下最不可控的是 communicator 初始化**：进程组越多、成员越多越慢，任何一个 rank 慢都拖住所有人。
- **`last_call` 的 30 秒容易忽略**：只要没到齐 `max` 就要等满。不打算弹性时，把 `min` 和 `max` 设成相等，到齐就走。

torchrun 有两件事不管：hang 只能等 NCCL 超时；坏节点没有人顶上，要么少一个节点继续，要么等调度器补。下一章的作业内重启补的就是这两件。

## 五、作业内重启：热备节点顶上坏节点

### 1. 作业内重启省哪一段，不省哪一段

一次训练作业是调度器分给它的一组节点。**作业内重启（in-job restart）** 指这组节点不还给调度器：NVRx 的 `ft_launcher` 终止全部 worker 进程，把坏节点排除，用作业里预先多要的热备节点（hot spare）顶上，再拉起新进程，从最近完成的 checkpoint 恢复。

它和上一章的 torchrun 重启一样**重建全部进程**。NVRx 的文档写明不保留失败 worker 的模型和优化器内存，也不保证固定的重启时延。省下的时间在别处：

| 一次故障里的一段 | torchrun 重启 | 作业内重启 | 省不省 |
|---|---|---|---|
| hang 的检测 | 等 NCCL watchdog，默认 10 分钟 | 第三章的 section 超时，可以设到 2 分钟 | 省 |
| 换掉坏节点 | 没有热备：少一个节点继续，或等调度器补一个 | 热备节点已经在作业里等着 | 省 |
| 等其他节点加入 | `min < max` 时 `last_call` 默认 30 秒 | `last_call` 默认 1 秒 | 省 |
| 拉起进程、import、CUDA context | 全部重做 | 全部重做 | 不省 |
| NCCL communicator 初始化 | 全部重做 | 全部重做 | 不省 |
| 读 checkpoint、重算 | 要 | 要 | 不省 |

Table: 作业内重启相对 torchrun 重启省下的时间

### 2. 参与的四个对象

- **`ft_launcher`**：每个节点一个，是 `torchrun` 的替代品。里面的 `LocalElasticAgent` 管本节点的 worker 进程，本章的每一步都由它发起。
- **`RankMonitorServer`**：每个 local rank 一个独立 CPU 进程，发现心跳或 section 超时就杀掉这个 rank（[第三章](#三检测怎样知道训练停了)）。它把 hang 变成 agent 能看见的进程退出。
- **rendezvous store**：一个 `TCPStore`，由 `--rdzv-endpoint` 指定的节点持有。各节点的 agent 不直接通信，只读写这里的键。
- **热备节点**：同样运行 `ft_launcher`，但没有训练进程，agent 停在 rendezvous 里等下一轮打开。

热备节点的数量由 `--nnodes=MIN:MAX` 定，它的含义和 torchrun 不同：**`MIN` 是参与训练的节点数，固定不变；`MAX − MIN` 是热备节点数**。world size 恒等于 `MIN × nproc_per_node`，并行度不用改，checkpoint 也不用重分片。

```bash title="作业内重启的启动命令（示意）：6 个训练节点加 2 个热备"
# 在 8 个节点上各执行一次；48 个 worker 参与训练
ft_launcher --nnodes=6:8 --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=$HOST:29500 --rdzv-id=$JOB_ID \
  --max-restarts=10 \
  --ft-rank-section-timeouts=setup:900,step:120,checkpointing:600 \
  --ft-rank-out-of-section-timeout=180 \
  --ft-checkpoint-iteration-file=$CKPT/latest_checkpointed_iteration.txt \
  pretrain_gpt.py --enable-ft-package --load $CKPT --save $CKPT ...
```

### 3. 一次作业内重启的六步

代码在 NVRx 的 `fault_tolerance/launcher.py` 和 `ft_rendezvous_barrier.py`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：作业内重启的六步：发现故障、判断还能不能重启、终止 worker 组、健康检查、rendezvous 选出 active 节点、拉起新进程读 checkpoint
flowchart TB
    T["<b>训练中</b><br/>• active 节点的 agent 每 0.3 s 看一次进程<br/>• 热备节点等下一轮打开"]
    A["<b>① 发现故障</b><br/>• 进程退出：agent 直接看到<br/>• hang：RankMonitorServer 超时，SIGKILL 该 rank"]
    B{"② 还能重启吗？"}
    STOP["<b>作业结束</b><br/>• 重启次数用完<br/>• 或连续 3 轮没有新 checkpoint"]
    C["<b>③ 打开下一轮，终止 worker 组</b><br/>• 写 round_done_N+1 = 0，其他节点跟着停<br/>• SIGTERM，15 s 后 SIGKILL<br/>• 等显存降到 512 MB 以下，最多 50 s"]
    D{"④ 本节点健康吗？"}
    BAD["<b>坏节点退出</b><br/>• 不加入这一轮<br/>• unhealthy_count 加 1"]
    E["<b>⑤ rendezvous</b><br/>• 健康节点与热备节点各占一个 slot<br/>• 按 infra rank 排序，前 MIN 个是 active"]
    S["<b>standby</b><br/>• 继续当热备，等再下一轮"]
    F["<b>⑥ 拉起新进程</b><br/>• 重建 CUDA context 与 communicator<br/>• 加载最近完成的 checkpoint"]
    T --> A
    A --> B
    B -->|"不能"| STOP
    B -->|"能"| C
    C --> D
    D -->|"不健康"| BAD
    D -->|"健康"| E
    E -->|"group rank < MIN"| F
    E -->|"group rank ≥ MIN"| S
    F --> T
    classDef run fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef wait fill:#fff8e1,stroke:#f9a825;
    class T,F run;
    class STOP,BAD bad;
    class A,C,E step;
    class S wait;
```

**说明**：

1. **发现故障**：agent 按 `--monitor-interval`（命令行默认 0.3 秒）检查子进程。监视进程每 5 秒检查一次超时，超时就对那个 rank 发 `SIGKILL`，agent 随后看到它退出。
2. **判断还能不能重启**：`--max-restarts` 默认是 0，必须显式给。设了 `--ft-checkpoint-iteration-file` 后，连续 `max_no_progress_cycles`（默认 3）轮没有产生新的 checkpoint 就停止作业，避免一个每次必现的错误把重启次数耗光。
3. **终止 worker 组**：最先发现故障的 agent 写 `round_done_{N+1} = 0`，这个键一出现就表示「第 N+1 轮打开」。其他 active 节点的 agent 在自己的循环里看到它，也终止本节点的 worker；它们没有坏，但**同样消耗一次重启次数**。
4. **健康检查**：`ensure_node_is_healthy()` 在加入之前检查 GPU 与网卡链路，按配置再检查存储。没过的节点抛 `UnhealthyNodeException`，它的 `ft_launcher` 以非零码退出。
5. **rendezvous**：store 所在节点等到有 `MIN` 个健康节点加入；上一轮的 active 节点还没到齐时，再等 `last_call`（1 秒）。然后排序、编号、关闭这一轮。
6. **拉起新进程**：`_start_workers()` 先把新的轮次号发给监视进程，再启动 worker。训练脚本照常走「有 checkpoint 就加载」这条逻辑。

`unhealthy_count` 在整个作业里只增不减。它超过 `MAX − MIN` 时，剩下的健康节点已经凑不够 `MIN` 个，rendezvous 永久关闭，作业结束。

> [!NOTE] 持有 store 的节点是单点
>
> 默认部署里，rendezvous store 在 `--rdzv-endpoint` 指定的那个节点上。坏的正好是它时，store 随 `ft_launcher` 进程一起消失，这一次作业内重启做不成，要靠调度器重新提交作业。NVRx 0.7.1 有一个把 store 放到作业外的控制面 `nvrx-control`，仍标注为实验功能。

### 4. 热备节点顶上坏节点：store 里的键怎样变

「第几轮、谁加入了、谁是几号」全部记在 store 的一组键里（前缀 `ft_rendezvous_barrier:{run_id}`）：

| 键 | 内容 | 谁写 |
|---|---|---|
| `round_done_N` | 不存在：第 N 轮没打开<br/>0：打开，可以加入<br/>1：已关闭，正在训练 | 0 由发现故障的 agent 写<br/>1 由 store 所在节点写 |
| `join_count_N` | 第 N 轮有几个节点加入，原子加一 | 每个加入的节点 |
| `slot_k` | 第 k 个加入者的地址、infra rank、写入时的轮次 | 第 k 个加入者 |
| `slot_k_rank` | 分给第 k 个加入者的 group rank | 先由加入者写 −1，再由 store 所在节点写结果 |
| `unhealthy_count` | 累计多少个节点没过健康检查 | 没过检查的节点 |

Table: 作业内重启的 rendezvous store 里的键

infra rank 是节点在作业里的固定编号，通常取自 SLURM 的进程编号或 `GROUP_RANK`，group rank 是它在这一轮里的编号。下图取 `--nnodes=2:3`、每节点 8 卡：n0 与 n1 训练，n2 热备，store 在 n0 上，n1 的 GPU 出错。

![一个节点被热备顶上：rendezvous store 里的键在三个时刻的值](/img/in-post/fault-tolerance-fast-recovery-injob-restart-store.svg)

**说明**：

- 黄格是与左边一列不同的键。`join_count` 每轮一个键，图里只画当前这一轮的。
- ② 里 n2 没有进程要停，先占到 `slot_1`；n0 停完 worker 才来，占 `slot_2`。n1 没过检查，不占 slot。
- `slot_3` 没人重写，还是第 0 轮的值。值里带着轮次号，读的人看到轮次不对就忽略。
- ③ 里 slot 的先后不决定编号：按 infra rank 排序，n0（0）是 group rank 0，n2（2）是 group rank 1。store 所在节点**先写完所有 `slot_k_rank`，最后才把 `round_done_1` 写成 1**，所以任何节点看到 1 时，自己的编号一定已经写好。
- world size 前后都是 16。n1 上的 rank 8–15 换到 n2 上，从 checkpoint 读回自己的分片。

同一个例子按时间排开：

```mermaid
%% 图：作业内重启的时序：n1 的 GPU 出错，n1 打开第 1 轮，n0 停掉 worker 后加入，热备 n2 拿到 group rank 1
sequenceDiagram
    participant B as n1 agent（坏节点）
    participant S as rendezvous store（在 n0 上）
    participant H as n0 agent（健康，持有 store）
    participant P as n2 agent（热备）
    Note over P: 停在 rendezvous，等 round_done_1 出现
    Note over B: worker 退出，重启次数减 1
    B->>S: round_done_1 = 0
    par n1 停 worker
        Note over B: 终止 worker，等显存回收
    and n0 停 worker
        S-->>H: 看到 round_done_1 = 0
        Note over H: 重启次数减 1，终止 worker，等显存回收
    and 热备加入
        S-->>P: 看到 round_done_1 = 0
        P->>S: 健康检查通过，占 slot_1
    end
    B->>S: GPU 检查没过：unhealthy_count + 1，进程退出
    H->>S: 健康检查通过，占 slot_2
    Note over H: 已有 2 个健康节点，n1 没回来，再等 last_call 1 s
    H->>S: 写 slot_1_rank = 1、slot_2_rank = 0
    H->>S: round_done_1 = 1
    S-->>P: group rank 1
    Note over H: 拉起 rank 0–7
    Note over P: 拉起 rank 8–15
    Note over H,P: 新进程建 communicator，读 checkpoint
```

如果坏的只是一个进程、节点本身健康，三个节点都会加入第 1 轮，排序结果和第 0 轮一样：n0、n1 继续训练，n2 仍是热备。

### 5. 与 torchrun 重启的差别

| 维度 | torchrun（第四章） | 作业内重启（`ft_launcher`） |
|---|---|---|
| hang 的检测 | 只有 NCCL watchdog | 每个 rank 一个监视进程，按 section 设超时 |
| 其他节点怎样得知 | 看到 `num_nodes_waiting()` > 0 | 看到 `round_done_{N+1}` 出现 |
| 其他节点跟着重启算不算次数 | 不算，成员变化不计入 `max_restarts` | 算，每个 agent 都减一次 |
| `--nnodes=min:max` | 训练节点数在 min 与 max 之间变，world size 跟着变 | 训练节点数固定为 min，多出来的是热备 |
| 够数之后还等多久 | `last_call` 30 秒 | `last_call` 1 秒，只为等上一轮的 active 节点 |
| 加入前的检查 | 无 | GPU、网卡链路，可选存储 |
| 终止旧进程之后 | 直接进 rendezvous | 先等显存降到 512 MB 以下 |
| 什么时候放弃 | 重启次数用完 | 重启次数用完，或连续 3 轮没有新 checkpoint |
| `TORCHELASTIC_RESTART_COUNT` | 本 agent 已用的重启次数 | 整个作业的轮次号 |

Table: torchrun 重启与作业内重启的差别

### 6. 作业内重启的 T_r 取多少

NVRx 没有公布重启时延，本篇也没有实测。第二章的场景 C 取 $$T_r = 180$$ 秒，这是一个**假设**，由场景 B 的 300 秒推出来：

| 组成 | torchrun 重启（场景 B） | 作业内重启（场景 C） |
|---|---:|---:|
| 停旧进程、拉起新进程、CUDA 与 communicator 初始化、数据集索引 | 180 s | 180 s |
| `last_call` 等待 | 30 s | 约 1 s，忽略 |
| 等一个替换节点 | 90 s | 0，热备已在作业里 |
| **合计 T_r** | **300 s** | **180 s** |

Table: 场景 B 与场景 C 的重启时间怎样拆（全部是假设，非实测）

这笔账也说明了它的边界：没有坏节点、只是一个进程崩掉时，两种重启的 $$T_r$$ 差不多，作业内重启的收益主要在检测那一段。它的代价是热备节点平时空着：6 个训练节点配 2 个热备，就有四分之一的节点不产出。

> [!NOTE] 进程内重启：想再省掉进程重建，现在没有可用的实现
>
> 上表的 180 秒里，解释器、import、CUDA context 和数据集索引在故障前后没有变化。**进程内重启（in-process restart）** 想省的就是它们：不退出进程，只 abort 通信、清掉 GPU 上的训练状态，在原进程里重新进入训练函数。难点在 abort：卡住的 communicator 要能可靠地解开，训练代码的全局状态也要能销毁重建。
>
> 承担这件事的 NVRx `inprocess` 模块不在 0.7.1 里。Megatron Core 0.21.0 还留着 `--inprocess-restart` 参数，但按 `training/inprocess_restart.py` 的代码，导入不到 `nvidia_resiliency_ext.inprocess` 时它只发一条 `In-process restart is not available` 警告，然后原样返回训练函数：**训练照常跑，实际没有任何保护**。用 0.7.1 时不要靠这个参数。

## 六、重新加载与重算

进程起来了，状态还是空的。接下来读 checkpoint，再把丢掉的那几步重算一遍。

### 1. 从哪一份读

| 情况 | 从哪读 |
|---|---|
| 进程崩了，节点还在 | 本地盘上的 checkpoint（开了本地 checkpoint 才有） |
| 坏了一个节点，热备顶上 | 替补节点从邻居拿副本，其余节点读本地盘 |
| 没有本地 checkpoint，或同时坏了一组互为副本的节点 | 并行文件系统上最近的一份 |
| 节点数变了 | 并行文件系统上的一份，按新的卡数重分片 |

Table: 不同情况下从哪一份 checkpoint 恢复

本地 checkpoint 和邻居副本怎样放、换卡数为什么能读，见[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#九存放保留校验)。注意 Megatron 的本地 checkpoint 不能换并行度。

### 2. 加载要多久

保存 5.7 TB 时，DP 副本之间重复的参数只写一次。**加载时默认不去重**：128 个 DP 副本各自去读同一份 bf16 参数。还是 405B、16384 卡：

| | 每卡 | 全部 16384 卡 |
|---|---:|---:|
| bf16 参数：TP × PP 切 128 份 | 6.33 GB | 103.7 TB |
| 优化器状态（含 fp32 主参数）：每卡唯一 | 0.297 GB | 4.9 TB |
| 合计 | 6.62 GB | 108.5 TB |

Table: 405B 加载时从存储读多少字节

要读的是保存量的 19 倍。按聚合带宽算：

- 2 TB/s：约 54 s
- 500 GB/s：约 3.6 min
- 100 GB/s：约 18 min

这是按字节数算的，没有计入文件系统的缓存。场景 A、B 里假设的 120 s，相当于约 0.9 TB/s。

**办法一：副本之间分着读。** Megatron 的 `--ckpt-fully-parallel-load`（默认关）让一个 DP 组里每个 rank 只读一部分，再经网络互相交换。从存储读的又回到 5.7 TB 左右，500 GB/s 只要 11 s，外加组内交换。

**办法二：读本地盘。** 每个节点 8 张卡，要读的是自己那几份，不和别人抢带宽。

### 3. 重算多少

重算的是最近一份**完整**的 checkpoint 之后的所有 step：

![重启之后哪些 step 要重算：同步保存时重算 5 步，异步保存时最近一份没写完，重算 12 步](/img/in-post/fault-tolerance-fast-recovery-rollback-cells.svg)

- 上半：故障平均落在间隔的正中，所以平均重算 τ/2。δ = 10 s 时 τ = 469 s，平均 3.9 分钟。
- 下半：异步保存时，最近一份可能还在后台写，没有提交标记，不能用，只能再往前退一份。

> [!NOTE] 异步保存时，平均重算比 τ/2 多一点
> 多出来的正好是后台写入时间。设写一份要 57 s、τ = 469 s：故障落在写入的这 57 s 里，就要多退一整个间隔，概率 57 / 469，平均多 57 s。加上原来的 234 s 是 291 s，G 约低 0.5 个点。本篇的公式和场景表没有计入这一项。

**重算这一段不用单独去缩短**：δ 小了，最优间隔就短，它跟着变小。

到这里，四段都有了各自的办法。但它们有一个共同的前提：一张卡坏了，16384 张卡都要停下来。

## 七、副本组弹性：只停坏的那一组

### 1. 把每个 DP 副本当作一个可以单独坏掉的单元

数据并行的每个副本都有一份完整的参数。少一个副本，剩下的照样能算出梯度，只是 batch 小了一点。torchft 就利用这一点：

![副本组弹性的三个时刻：三个副本都在；副本 1 掉线，其余两个继续；副本 1 回来，从邻居拷参数](/img/in-post/fault-tolerance-fast-recovery-replica-groups.svg)

- **副本组内部**（TP、PP、FSDP）仍是普通进程组，不容错，坏一张卡，整组退出。
- **副本组之间**的梯度 all-reduce 由 torchft 接管，谁不在就不等谁。
- 坏掉的组重新拉起之后，从活着的副本拷一份参数，再加入。

**其余副本不重启进程，也不读 checkpoint。**

用 Llama 3 的规模算一笔。TP 8 × PP 16 = 128 卡一个副本，共 128 个副本。假设坏掉的一组要 11 分钟才回来，这段时间只损失 1/128 的算力，折合全体停 5 秒。全体重启则是 16384 张卡一起停 11 分钟。

> [!NOTE] 用它的前提：并行度里要有一维是「复制」
> 复制指每个副本都有完整的参数，比如 DDP，或 HSDP 的副本维。Llama 3 论文的 DP 维用的是 FSDP，参数分片在各个 DP rank 上，少一个 rank 参数就不完整，没有可以单独退出的副本。要用 torchft，得改成 HSDP，留出一维复制。

### 2. quorum：这一步算谁

每一步开始前，活着的副本要对「这一步有谁」达成一致，这份名单叫 **quorum**。协调者是一个单独的进程 **Lighthouse**，每个副本组的 rank 0 代表全组向它发心跳、报到：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torchft 的三层角色：Lighthouse 算 quorum，每个副本组的 rank 0 是 ManagerServer，副本内部仍是普通 NCCL 进程组
flowchart TB
    LH["<b>Lighthouse（Rust，torchft_lighthouse）</b><br/>• LighthouseService：Quorum / Heartbeat<br/>• 每 100 ms 判断一次名单能不能定"]
    subgraph rg0["副本组 0 = 一个 DP 副本"]
        direction TB
        M0["<b>rank 0：ManagerServer</b><br/>副本代表，发心跳与 quorum 请求"]
        W0["<b>rank 1..k：ManagerClient</b><br/>副本内 TP / PP / FSDP：普通 ProcessGroupNCCL"]
        M0 --- W0
    end
    subgraph rg1["副本组 1 … N-1（结构相同）"]
        direction TB
        M1["rank 0：ManagerServer"]
        W1["<b>rank 1..k：ManagerClient</b><br/>普通 ProcessGroupNCCL"]
        M1 --- W1
    end
    LH <-->|"Heartbeat（超时 5 s）<br/>Quorum RPC"| M0
    LH <-->|"Heartbeat / Quorum"| M1
    rg0 <-.->|"副本间梯度 all-reduce<br/>torchft 可重配置进程组，随 quorum_id 重建<br/>heal 时经 HTTP / PG transport 拉参数"| rg1
    classDef svc fill:#fff8e1,stroke:#f9a825;
    classDef mgr fill:#e3f2fd,stroke:#1565c0;
    classDef wk fill:#f5f5f5,stroke:#616161;
    class LH svc;
    class M0,M1 mgr;
    class W0,W1 wk;
```

**例子**：4 个副本，上一步的名单是 {0, 1, 2, 3}，至少要 2 个副本才能成立（`min_replicas` = 2）。「活着」指 5 秒内有心跳，「报到」指请求进入下一步。

| 情形 | 活着 | 报到 | 结果 |
|---|---|---|---|
| 没人掉线 | 0、1、2、3 | 0、1、2、3 | 上一步的成员全到了，**立即成立** |
| 副本 3 刚死，心跳还没过期 | 0、1、2、3 | 0、1、2 | 3 还算活着，**先等它** |
| 5 秒后，3 的心跳过期 | 0、1、2 | 0、1、2 | 活着的都到了，**成立**，名单 {0, 1, 2} |
| 网络断成两半，这边只到了两个 | 0、1、2、3 | 0、1 | 没超过活着的一半，**不成立** |

Table: 4 个副本时 quorum 的四种情形

最后一种是防脑裂：两半如果各自成立，就会训出两个不同的模型。

规则写在 `src/lighthouse.rs` 的 `quorum_compute()`，按顺序判断，先命中先返回：

| 顺序 | 判断 | 结果 |
|---:|---|---|
| 1 | 上一轮的成员全都报到了 | 立即成立（fast quorum） |
| 2 | 报到的少于 `min_replicas` | 继续等 |
| 3 | 报到的不超过活着的一半 | 继续等 |
| 4 | 还有活着的没报到，且等了不到 `join_timeout_ms`（默认 60 s） | 继续等 |
| 5 | 以上都不拦 | 成立 |

Table: Lighthouse 判断 quorum 的顺序

- 没人掉线时每一步都走第 1 条，不等任何超时。
- 名单变了，`quorum_id` 才加一，各副本才重建副本间的进程组。

### 3. 一个 step 里的三次交互

训练循环通过 `torchft/manager.py` 的 `Manager` 使用这套机制，一个 step 里碰它三次：

```mermaid
%% 图：一个 step 里 Manager 与 Lighthouse 的三次交互：start_quorum 与前向重叠，quorum_id 变了就重建进程组，落后则 heal
sequenceDiagram
    participant T as 训练循环 / OptimizerWrapper
    participant M as Manager (Python)
    participant S as ManagerServer (副本 rank 0)
    participant L as Lighthouse
    participant P as 恢复源副本
    T->>M: zero_grad() → start_quorum()
    Note over M: _async_quorum() 提交到后台线程，立即返回
    par 前向与 quorum 重叠
        T->>T: forward 先跑
    and
        M->>S: _quorum(step, reconfigure_handle)
        S->>L: Quorum RPC（副本代表）
        L-->>S: Quorum(quorum_id, 成员列表)
        S-->>M: replica_rank / max_step / heal / recover_src / reconfigure_handles
        Note over M: quorum_id 变了 → pg.reconfigure() 重建副本间进程组
    end
    opt heal：本副本 step 落后于 max_step
        M->>P: recv_checkpoint()（HTTPTransport / PGTransport，recovery stream）
        P-->>M: state_dict → 存为 _pending_state_dict
    end
    T->>M: backward 中 comm hook → allreduce(grad)
    Note over M: 先等 quorum future，出错则 report_error() 并返回 _DummyWork
    M-->>T: 按 num_participants() 归一化的梯度
    T->>M: step() → should_commit()
    Note over M: 同步 recovery stream，healing 则 _apply_pending_state_dict()
    M->>S: should_commit(本 rank 这步是否成功)
    Note over S: 副本内任一 rank 失败 → 整个副本这步不提交
    S-->>M: True / False
    M-->>T: True 才 optimizer.step()，_step += 1
```

#### 3.1 start_quorum：和前向同时进行

`optimizer.zero_grad()` 里调用。它把请求交给后台线程，马上返回，前向先跑。名单变了，就用新名单重建**副本间**的进程组；自己的 step 落后，就从别人那里拉参数。

#### 3.2 allreduce：出错不抛异常

副本间的梯度归约。它先等名单定下来，再按名单里的副本数取平均。**有副本中途死掉，all-reduce 会失败，但异常只被记下来**，不抛给训练循环。

#### 3.3 should_commit：有错就作废这一步

`optimizer.step()` 之前调用。副本内任何一个 rank 报告有错，整个副本这一步就不更新参数，下一步用新的名单重来。

所以一次故障对活着的副本来说，代价是**作废一个 step，加上等新名单的时间**：

- 对端进程死了、连接断开：all-reduce 很快报错，再等 5 秒心跳过期。
- 对端卡住：要等副本间进程组的超时，torchtitan 推荐 60 秒，再加 5 秒。

把一次掉线到回归逐步走一遍：

{% include anim.html name="fault-tolerance-fast-recovery-quorum-heal-steps" title="副本 1 掉线到 heal 回归的逐步演示（缩小为 3 个副本、标量参数 w）" %}

配套代码的 `elastic` 用 3 个进程模拟同一件事。名单、按副本数平均、从邻居拷参数都是真的，协调用共享文件代替了 Lighthouse：

```text title="3 个副本，副本 1 在第 3、4 步掉线（CPU 模拟）"
step 0: quorum=[0, 1, 2]  rank0 w=-0.2000
step 1: quorum=[0, 1, 2]  rank0 w=-0.3800
step 2: quorum=[0, 1, 2]  rank0 w=-0.5420
step 3: quorum=[0, 2]     rank0 w=-0.6878   # 副本 1 掉线，DP 度 3→2
step 4: quorum=[0, 2]     rank0 w=-0.8190
rank 1: step 5 heal，从 rank 0 拉参数 w=-0.8190
step 5: quorum=[0, 1, 2]  rank0 w=-0.9371
收尾：三副本 w = ['-0.9371', '-0.9371', '-0.9371']  最大差 = 0.00e+00
```

> [!NOTE] Manager 里值得知道的四个参数
> - `min_replica_size`：至少几个副本才继续。
> - `timeout`（60 s）与 `quorum_timeout`（60 s）：后者要长于一个 step。
> - `world_size_mode`：默认 `DYNAMIC`，有几个用几个；`FIXED_WITH_SPARES` 固定活跃副本数，多出来的当备用，贡献零梯度。
> - `checkpoint_transport`：拷参数走 HTTP（默认）还是进程组。

### 4. 回来的副本从邻居拷参数

坏掉的组重新拉起后，它的 step 落后于别人，Lighthouse 的回应里会带上 `heal`。它从一个最新的副本拷模型、优化器状态和 step 计数，对应 rank 拷对应 rank 的分片，走的是节点间网络，不经过存储。源副本有多个时，组内不同的 rank 会从不同的副本拷，分摊带宽。

**周期性的 checkpoint 仍然要存**：全部副本同时坏，或者整个任务被抢占时，还是要靠它。存的时候要把 `Manager.state_dict()` 一起存进去，否则恢复后 step 计数对不上。

### 5. HSDP：梯度归约两次

副本组内部用 FSDP 时，一个参数的梯度要归约两次。取 4 个梯度值、两个副本组、每组两个 rank：

![HSDP 的梯度归约两次：先在副本组内 reduce-scatter，再在副本组之间对同一分片取平均](/img/in-post/fault-tolerance-fast-recovery-hsdp-grads.svg)

- **① 组内 reduce-scatter**：普通的 FSDP，坏一个 rank 整组退出。torchtitan 的 loss 已经除过 token 数，所以组内是相加，不再除以 rank 数。
- **② 副本间 all-reduce**：torchtitan 给 FSDP 装了一个 hook，在 ① 之后调用，走 torchft 可以重建的进程组（`experiments/torchft/manager.py` 的 `maybe_set_all_reduce_hook()`）。

两层进程组各有超时，**副本间的必须先超时**。否则副本间一卡，组内的 watchdog 先动手，把整个好的副本组也杀掉。torchtitan 的 README 推荐：

| 超时 | 推荐值 | 管什么 |
|---|---:|---|
| `fault_tolerance.process_group_timeout_ms` | 60 s | 副本间 all-reduce 卡住多久算出错，torchft 接住并作废这一步 |
| `comm.train_timeout_seconds` | 120 s | 副本内的 NCCL 进程组；到这一步就是 watchdog 终止进程 |
| `comm.init_timeout_seconds` | 180 s | 同上，用于初始化阶段 |
| `TORCHFT_TIMEOUT_SEC` | 180 s | 一次 Manager 操作的总时限 |
| `TORCHFT_QUORUM_TIMEOUT_SEC` | 3600 s | 等 quorum 的时限，要盖住补一个节点的时间 |

Table: torchtitan README 推荐的超时顺序（自上而下变长）

> [!NOTE] torchtitan 自带的 recipe 不是每步同步
> `llama3_torchft_replica_0()` 与 `_1()` 设了 `semi_sync_method="diloco"`、`sync_steps=10`：两个副本组每 10 步才同步一次，quorum 也只在同步那一步算。要得到上面讲的每步同步，得自己把 `semi_sync_method` 改成 `None`，[第九章](#九演练杀一个-rank杀一个副本组)的演练就是这样做的。

> [!NOTE] LocalSGD 与 DiLoCo：每 H 步才同步一次
> `torchft/local_sgd.py` 提供这两种做法：副本各自训练若干步，再平均参数（LocalSGD）或「伪梯度」（DiLoCo）。副本间每 H 步才需要一次 quorum 和一次通信，对故障和慢链路的容忍度更高。但它们和每步同步的 SGD 不是同一个优化过程，收敛要单独验证。

### 6. 代价与边界

- **batch 会变**：少一个副本，global batch 就小一份，训练配方要能容忍。不能容忍就用 `FIXED_WITH_SPARES`，代价是多养备用副本。
- **管不了副本内部**：TP、PP、FSDP 里坏一张卡，仍是整组重启，要靠前几章的办法。
- **NCCL 的 abort 不一定可靠**：torchft 因此提供了把 NCCL 放进子进程的版本（`ProcessGroupBabyNCCL`），卡死了就杀掉子进程重开。
- **还在实验阶段**：torchtitan 的集成放在 `experiments/` 下。升级时 Lighthouse 和所有副本要一起换版本。

## 八、三种恢复方式怎样选

### 1. 同一次 hang，三条路各要多久

![一次 hang 的三种恢复路径在同一条分钟轴上（时长是第二章的假设值）](/img/in-post/fault-tolerance-fast-recovery-restart-lanes.svg)

| 维度 | torchrun 重启 | 作业内重启（`ft_launcher`） | 副本组弹性（torchft） |
|---|---|---|---|
| 谁要停下 | 全部 worker | 全部 worker | 只有坏的那一组 |
| 重建什么 | 进程、CUDA、全部 communicator | 同左 | 其余组只重建副本间那一个 communicator |
| hang 的检测 | NCCL watchdog 615 s | section 超时，示例 120 s | 副本间超时 60 s + 心跳 5 s |
| 坏节点谁来顶 | 没有，等调度器或少一个继续 | 热备节点 | 不用顶，坏组修好再回来 |
| 状态从哪来 | checkpoint | checkpoint | 活着的副本 |
| world size | 在 `min:max` 之间变 | 不变 | 副本数变 |
| 对训练代码的要求 | 启动时有 checkpoint 就加载 | 同左；要 section 超时得接上报 | 要有副本维，副本间通信交给 `Manager` |
| 什么时候不行 | hang 太多，或没有替换节点 | 健康节点少于 `MIN`，或持有 store 的节点坏了 | 副本内部的故障 |

Table: 三种恢复方式的对照

- **1024 卡以下**：torchrun 重启加合理的 `timeout` 就够，G 已经在 98% 以上。
- **万卡、参数用 FSDP 或 TP / PP 切开**：作业内重启，留几个热备节点。
- **已经是 DDP 或 HSDP，又能容忍 batch 变化**：可以试副本组弹性。组内仍由前两种之一负责重启，两者可以叠加。

### 2. 三个框架各有什么

| 环节 | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| 启动 / 重启 | torchrun 或 `ft_launcher` | deepspeed launcher | torchrun |
| hang 的检测 | `--enable-ft-package` 接 section 超时 | NCCL watchdog | NCCL watchdog |
| 作业内重启 | 用 `ft_launcher` 启动，留热备节点 | 无 | 无 |
| 副本组弹性 | 无 | 无 | `experiments/torchft/` |

Table: 三框架在恢复上各有什么

## 九、演练：杀一个 rank，杀一个副本组

恢复路径平时用不到，第一次用往往就是出事的时候。两个演练都要 8 张卡，**这里没有实跑**，下面的日志是按源码的日志语句推出来的。

### 1. 杀一个 rank，看 torchrun 重启

```python title="chaos/kill_rank.py（节选）"
restart = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
def maybe_fail(s):
    if restart == 0 and rank == 3 and s == 25:     # 只在第一次运行时制造故障
        print(f"[rank {rank}] injecting crash at step {s}", flush=True)
        os._exit(1)                                # 不经 Python 清理，agent 看到退出码 1
train_steps(model, opt, start=step, n=60, ckpt_every=10, hook=maybe_fail)
```

```bash title="演练 1：torchrun --max-restarts=2 启动"
# 8 卡，允许重启 2 次；timeout 设短，做 hang 变体时不用等默认的 10 分钟
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=2 chaos/kill_rank.py --ckpt-dir /tmp/ckpt --timeout-s 60
```

应当看到：

1. rank 3 在第 25 步退出。
2. agent 马上发现，打印 `Worker group FAILED. 2/2 attempts left; will restart worker group`，终止其余 7 个进程。它们这时正停在 all-reduce 上，**等不到自己的超时**。
3. 8 个进程重新拉起，从第 20 步继续，重算 5 步。

从崩溃到第一条恢复日志之间的墙钟时间，就是检测、重启、加载三段之和。

再把 `os._exit(1)` 换成 `time.sleep(3600)`，变成 hang：

1. 没有进程退出，agent 一直认为 worker 健康。
2. 60 秒后（命令行里设的超时），其余 rank 的 watchdog 打印 `Operation timed out after … ms`，写 dump，再等 15 秒。
3. 进程以 SIGABRT 结束，agent 看到退出码 −6，这才开始重启。

检测时间从不到 1 秒变成 75 秒。

### 2. 杀一个副本组，看其余的组不停

自带的 recipe 每 10 步才同步一次，先写一个每步同步的：

```python title="chaos/ft_recipe.py：每步 quorum 的两个副本组"
# train-ledger/chaos/ft_recipe.py：在 torchtitan 0.5.0 自带的 recipe 上改三个字段
from torchtitan_recipes.torchft.llama3 import llama3_torchft_replica_0, llama3_torchft_replica_1

def _per_step(config):
    config.fault_tolerance.semi_sync_method = None          # 每步 quorum、每步副本间 all-reduce
    config.fault_tolerance.process_group_timeout_ms = 60000 # 副本间先超时
    config.comm.train_timeout_seconds = 120                 # 副本内的 watchdog 后超时
    return config

def replica_0(): return _per_step(llama3_torchft_replica_0())
def replica_1(): return _per_step(llama3_torchft_replica_1())
```

```bash title="chaos/torchft_demo.sh：两个副本组"
# train-ledger/chaos/torchft_demo.sh — 8 卡：两个副本组，各 4 卡（HSDP，副本内 FSDP=4），任一组可被杀掉再拉起
# 在 torchtitan 0.5.0 仓库根目录执行；PYTHONPATH 让 ft_recipe 能被导入
export PYTHONPATH=$TRAIN_LEDGER/chaos:$PYTHONPATH TORCHFT_LIGHTHOUSE=http://localhost:29510
# shell 0：Lighthouse（min_replicas=1：剩一个组也继续；join_timeout 10 s：掉线后最多等 10 s 成立新 quorum）
RUST_BACKTRACE=1 torchft_lighthouse --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000
# shell 1 / shell 2：两个 torchtitan 实例，副本号写在 recipe 里
NGPU=4 CUDA_VISIBLE_DEVICES=0,1,2,3 MODULE=ft_recipe CONFIG=replica_0 ./run_train.sh
NGPU=4 CUDA_VISIBLE_DEVICES=4,5,6,7 MODULE=ft_recipe CONFIG=replica_1 ./run_train.sh
# 演练：Ctrl-C 杀掉 shell 2；等 shell 1 的日志显示新 quorum 后再重新执行 shell 2 的命令
```

应当看到：

1. 两组启动后 Lighthouse 打印 `Valid quorum found [2/2 participants healthy]…`，两组各自打印 `reconfiguring for quorum_id=1`，之后每步是 `Fast quorum found!`；
2. 杀掉组 1：组 0 这一步的副本间 all-reduce 出错或等到 60 秒超时，这一步作废；
3. 组 1 的心跳过期（5 秒）之后，Lighthouse 给出只含组 0 的成员列表，组 0 打印 `reconfiguring for quorum_id=2`，`should_commit` 恢复为 True，DP 度变为 1，训练继续；
4. 组 1 重新拉起后报到，新 quorum 成立，它的日志出现 `healing required, fetching checkpoint metadata from ...` 与 `fetching checkpoint from recover_src_replica_rank=0`，随后 `applying pending state dict`，step 计数跳到与组 0 一致。

组 0 全程没有重启进程，组 1 回来时也没有从存储加载 checkpoint。

## 十、本文小结

### 1. 要点回顾

1. **故障次数和卡数成正比**：单卡 5 万小时，16K 卡 3 小时一次，1024 卡两天一次。1024 卡上几种方案差不到一个点（保存停顿几分钟时除外），容错主要是万卡的事。
2. **一次故障的代价是四段**：检测、重启、加载、平均重算半个间隔。16K 卡、保存停 10 s 时，崩溃约 11 分钟，hang 约 21 分钟。
3. **先缩短哪一段看条件**：保存要停几分钟，先缩短 δ；δ 到了十秒量级，hang 不到一半先缩短重启，超过一半先缩短检测。
4. **hang 只能靠超时**：NCCL watchdog 默认 615 秒，按区段设超时可以压到 2 分钟左右。
5. **作业内重启省的是等待**：不等 watchdog、不等调度器补节点；进程、CUDA、communicator 照样全部重建。
6. **要让其余的卡不停，得有副本维**：torchft 每步定一次名单，出错的一步作废，回来的副本从邻居拷参数。

### 2. 本篇涉及的源码位置

| 路径 | 内容 |
|---|---|
| PyTorch 2.16.0 `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.cpp`、`NCCLCommon.hpp` | watchdog、超时处理；默认超时与错误处理模式 |
| PyTorch 2.16.0 `torch/distributed/run.py`、`launcher/api.py` | torchrun 的命令行；`launch_agent()` |
| PyTorch 2.16.0 `torch/distributed/elastic/agent/server/api.py`、`local_elastic_agent.py` | agent 主循环 `_invoke_run()`；拉起与检查 worker |
| PyTorch 2.16.0 `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py` | rendezvous 的状态、规则与四个超时 |
| NVRx 0.7.1 `fault_tolerance/launcher.py`、`ft_rendezvous_barrier.py` | `ft_launcher`；作业内重启的 rendezvous |
| NVRx 0.7.1 `fault_tolerance/rank_monitor_server.py`、`config.py` | 监视进程；超时配置 |
| Megatron Core 0.21.0 `megatron/training/ft_integration.py`、`checkpointing.py` | 四个区段的划分；加载 |
| torchft 0.3.1 `src/lighthouse.rs`、`src/manager.rs` | `quorum_compute()`；副本组的代表 |
| torchft 0.3.1 `torchft/manager.py`、`process_group.py` | `start_quorum` / `allreduce` / `should_commit`；可重建的进程组 |
| torchtitan v0.5.0 `torchtitan/experiments/torchft/`、`torchtitan_recipes/torchft/llama3.py` | HSDP 的集成；两个副本组的 recipe |

Table: 本篇涉及的源码位置

### 3. 配套代码

[`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training) 里的 `09_ft_toys.py` 有本篇的三个小实验：`mtbf` 算故障间隔，`watchdog` 演示超时，`elastic` 模拟副本组的掉线与回归，都在 CPU 上跑。第九章的两个演练需要 8 张卡。

上面这些办法都有一个前提：训练停了，有人报错或者有超时到点。还有两种问题什么都不触发：一张卡慢了 20%，全体跟着慢 20%；一张卡算错了一个数，错误被平均进所有副本。

> **没有报错、没有超时，怎样知道是哪张卡慢了、哪张卡算错了？**

这是[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)的内容。

## 十一、自测

1. 单卡 MTBF 5 万小时，16K 卡集群平均多久坏一次？1024 卡呢？

   <details markdown="1"><summary>答案</summary>

   $$M = M_{gpu} / N$$：16384 卡 3.05 h，1024 卡 48.8 h。所以千卡上容错的收益小，万卡上非做不可。

   </details>

2. 16K 卡、$$M = 3.05$$ h，重启 300 s、加载 120 s，hang 要等 600 s、其余故障 5 s。保存停顿 $$\delta = 10$$ min 时最优 $$\tau$$ 多少、有效训练时间多少？$$\delta = 2$$ s 呢？哪一项最大？

   <details markdown="1"><summary>答案</summary>

   $$\delta = 10$$ min：$$\tau_{opt} = \sqrt{2 \times 10 \times 183} \approx 60$$ min，有效训练时间从 64%（全是 hang）到 68%（没有 hang），最大的是重算。$$\delta = 2$$ s：$$\tau_{opt} \approx 3.5$$ min，有效训练时间 89% 到 94%；hang 不到一半时最大的是重启，超过一半是检测。

   </details>

3. 崩溃和 hang 各怎么检测？为什么 hang 只能靠超时？

   <details markdown="1"><summary>答案</summary>

   崩溃有进程退出或报错，agent 几秒内就看到。hang 没有任何报错，其他 rank 停在集合通信上，分不清对方是慢还是死了，只能等到超时：NCCL watchdog 默认 10 分钟再加 15 秒写 dump，NVRx 的区段超时示例值是一个 step 2 分钟。

   </details>

4. 作业内重启比 torchrun 重启省下哪几段？哪些没省？

   <details markdown="1"><summary>答案</summary>

   省的是等待：hang 用区段超时发现，不等 watchdog；坏节点由作业里的热备顶上，不等调度器；`last_call` 从 30 秒变成 1 秒。没省的是重建：进程、import、CUDA context、NCCL communicator，以及读 checkpoint 和重算。

   </details>

5. 4 个副本，`min_replicas` = 2。副本 3 的进程刚死，其余三个已经报到，quorum 为什么不立即成立？如果只有两个报到、另外两个还有心跳呢？

   <details markdown="1"><summary>答案</summary>

   副本 3 的心跳还没过期（5 秒），它还算活着，Lighthouse 先等它；心跳过期后，活着的都到了，名单 {0, 1, 2} 成立。第二种情形报到的 2 个没有超过活着的 4 个的一半，不成立，这是为了防止网络断成两半时两边各训各的。

   </details>

[^q0]: 一次故障的代价 = 检测 + 重启 + 加载 + 平均重算半个间隔。16K 卡、保存停顿 10 s，按重启 5 分钟、加载 2 分钟的假设：崩溃从发生到追回进度约 **11 分钟**，hang 约 **21 分钟**。保存要停几分钟时，重算那段还要再长十几分钟。详见[第二章](#二一次故障丢多少训练时间)。
[^q1]: 检测：崩溃几秒，hang 默认 10 分钟。重启 2–5 分钟，花在拉起进程、CUDA、communicator 和数据集上。加载几十秒到几分钟，看存储带宽，以及 DP 副本是否分着读。重算平均 τ/2：保存停顿 10 s 时约 4 分钟，300 s 时约 21 分钟，是最长的一段。详见[第三章](#三检测怎样知道训练停了)、[第四章](#四重启torchrun-重新拉起全部进程)、[第六章](#六重新加载与重算)。
[^q2]: 看条件。保存要停几分钟，先缩短**保存停顿**：16K 卡从 71%–76% 到 87%–92%。保存停顿已经是十秒量级，看 hang 占故障的比例：不到约一半，先缩短**重启**（热备节点顶上坏节点）；超过一半，先缩短**检测**（超时从 10 分钟压到 2 分钟）。都做完是 92.6%–93.6%，保存停顿再降到 2 s，到 95% 上下。详见[第二章](#6-从-85-到-95先缩短哪一段)。
