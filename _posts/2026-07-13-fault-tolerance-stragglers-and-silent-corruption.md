---
layout: post
series: large-scale-training
title: "大规模训练工程（11）：容错与弹性（下）——训练没停，怎样找出慢的卡和算错的卡"
subtitle: "Fault Tolerance and Elasticity (II): Stragglers and Silent Data Corruption"
tags: [PyTorch, Megatron, torchtitan, Fault Tolerance, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-07-13 12:00:00
updated: 2026-12-30
---

> **更新 @2026-12-29**：源码换到 PyTorch 2.16.0、Megatron Core 0.21.0、NVRx 0.7.1、torchtitan v0.5.0。与本篇有关的变化：torchtitan 新增 `SDCReplayer`，按步数重放一次前向反向来查算错的卡。

[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)处理的故障有一个共同点：训练停了。进程崩了有退出码，卡住了有超时，总会有人知道。

还有两种问题什么都不触发，训练照常往前走：

- **慢的卡**：一张卡降频，慢了 20%。同步训练里每一步都要等最慢的那个，于是 16384 张卡一起慢 20%，看上去只是「step 时间变长了」。
- **算错的卡**：一张卡算错了一个数，不报错。错误的梯度经过归约进入所有副本，之后每一份 checkpoint 都带着它。Llama 3 论文的 419 次意外中断里，有 6 次（1.4%）是这样的。

本篇的核心问题：

> **一张卡慢了，所有 rank 的 step 时间都一样长，怎样知道是哪一张？[^q0] 看到慢，先怀疑硬件还是先怀疑数据？[^q1] loss 突然变成 NaN，怎样分清是这张卡偶尔算错、一直算错，还是数据真的有问题？[^q2]**

源码以 Megatron Core 0.21.0、NVRx 0.7.1、torchtitan v0.5.0、PyTorch 2.16.0 为准。第七章的两个演练在 CPU 上实跑过，输出是原样贴的。

## 一、总览

### 1. 一次故障的分叉

![一次故障的分叉：训练停了，经过检测、重启、加载、重算四段继续训练；训练没停但慢了或算错了，要主动量每个 rank 的计算时间、主动重跑比对，找到那张卡再换掉。本篇讲下半](/img/in-post/fault-tolerance-stragglers-and-silent-corruption-overview.svg)

上篇走的是上半：停了，怎样最快恢复。本篇走下半，两种问题的办法相同，都是**主动比较**：

- 慢的卡：同一步里，和别的 rank 比计算时间。
- 算错的卡：同一步、同一批数据，再算一遍，和自己比。

比出来之后，重启时排除那张卡，又回到上篇的流程。

### 2. 本篇的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先找慢的卡，再找算错的卡，最后把找到的卡换掉，并在开训前体检
flowchart TB
    subgraph slow["慢的卡：和别的 rank 比"]
        direction TB
        C2["<b>为什么 step 时间看不出来（第二章）</b><br/>• 快的 rank 都在等慢的<br/>• 要量的是计算时间<br/>• 计时的终点选在哪"]
        C3["<b>定位是谁、为什么慢（第三章）</b><br/>• 先看是不是每步换 rank<br/>• 两个检测器与它们的分数"]
        C2 -->|"量得到了，再判断原因"| C3
    end
    subgraph wrong["算错的卡：和自己再算一遍比"]
        direction TB
        C4["<b>一个错的数怎样进到所有副本（第四章）</b><br/>• 归约之后查不出是谁<br/>• 校验点放在归约之前"]
        C5["<b>重跑一遍，分清三种原因（第五章）</b><br/>• 原地重跑，再换卡重跑<br/>• 主动重放<br/>• 前提：确定性"]
        C4 -->|"拦下来了，是谁的错"| C5
    end
    C6["<b>换掉这张卡（第六章）</b><br/>• 归因到 rank 与节点<br/>• 开训前体检"]
    C7["<b>演练（第七章）</b><br/>• 拖慢一个 rank<br/>• 篡改一个梯度"]
    C3 -->|"慢不触发报错，错更隐蔽"| C4
    C5 -->|"找到了，让它不再参加"| C6
    C6 -->|"两套检测各试一次"| C7
    classDef sl fill:#fff3e0,stroke:#ef6c00;
    classDef wr fill:#fdecea,stroke:#c62828;
    classDef iso fill:#e3f2fd,stroke:#1565c0;
    classDef ver fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 sl;
    class C4,C5 wr;
    class C6 iso;
    class C7 ver;
```

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 慢的卡：为什么 step 时间看不出来 | 等待把所有 rank 拉齐<br/>计算时间才分得出<br/>三种量法 |
| 三 | 慢的卡：定位是谁、为什么慢 | 每步换不换 rank<br/>成因<br/>两个检测器<br/>分数怎样算 |
| 四 | 算错的卡：一个错的数怎样进到所有副本 | 归约前后各看得到什么<br/>检测手段 |
| 五 | 算错的卡：重跑一遍，分清三种原因 | 三种结论<br/>Megatron 的状态机<br/>torchtitan 的重放<br/>确定性 |
| 六 | 换掉这张卡 | 归因与隔离<br/>开训前体检 |
| 七 | 演练 | 拖慢一个 rank、篡改一个梯度 |
| 八 | 小结 | 要点、三框架、源码位置、配套代码 |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、慢的卡：为什么 step 时间看不出来

### 1. 快的 rank 都在等慢的

4 个 rank 做数据并行，给 rank 2 每步多加 50 ms 的活，量每个 rank 的 `backward()` 从开始到返回用了多久：

| rank | 0 | 1 | 2（慢） | 3 |
|---|---:|---:|---:|---:|
| 从 step 开头到 `backward()` 返回 | 99.5 ms | 97.9 ms | 99.9 ms | 97.9 ms |

Table: 4 个 rank 的整段时间（CPU、gloo 实测，第七章的演练）

四个数几乎一样，看不出谁慢。原因是梯度归约要所有人到齐：快的 rank 早就算完了，停在 all-reduce 里等 rank 2。**每个 rank 的 step 时间，量到的都是最慢那个 rank 的速度。**

只看一个快的 rank，还会得出错误的结论：它的大部分时间花在 all-reduce 里，看起来像「通信慢了」。

> [!NOTE] Java 经验参照：同步屏障上的慢线程
>
> 每一步的集合通信相当于一次 `CyclicBarrier.await()`：一轮多长由最慢的参与者决定。不一样的有两处：
>
> - **等的代价**：Java 线程在屏障上会让出 CPU；GPU 的集合通信是一个在设备上轮询的 kernel，等的时候整张卡被占着，做不了别的事。
> - **超时的后果**：`await(timeout)` 抛 `TimeoutException`，调用方可以重试；NCCL 超时之后 watchdog 直接终止进程。

### 2. 把计算和等待分开，慢的那个就出来了

同一次运行，把每个 rank 的时间在「最后一个梯度算完」的地方切开：

![4 个 rank 一个 step 的计算与等待时间：合计都在 98 到 100 ms，计算时间只有 rank 2 是 78.7 ms](/img/in-post/fault-tolerance-stragglers-and-silent-corruption-compute-vs-wait.svg)

判据只有一条：**慢的 rank 计算长、等待短；被拖的 rank 计算短、等待长。** 必须把所有 rank 的计算时间放在一起比，单看一个 rank 分不清「自己慢」和「在等别人」。

放到更多的 rank 上是同样的形状：

![一个 step 内各 rank 的时间线（rank 5 是慢的那个）](/img/in-post/fault-tolerance-stragglers-and-silent-corruption-straggler-timeline.svg)

### 3. 计时的终点选在哪

终点选错，量到的「计算」里就会混进等待。最容易犯的错是给整个 `backward()` 计时：DDP 在 `backward()` 返回之前，会对每个 bucket 的 all-reduce 调 `wait()`，等待已经算进去了，也就是上面第一张表。

能把两者分开的办法有三种：

| 办法 | 怎么量 | 局限 |
|---|---|---|
| 最后一个梯度算完的时刻 | 给每个参数挂梯度 hook，每次重记同一个 CUDA event，留下的就是反向算完的时刻 | TP / CP 的集合通信、PP 的收发、FSDP 的 all-gather 夹在计算中间，会把同组的 rank 拉齐，只能定位到组 |
| 前向、反向各自的计时器 | Megatron 的 `forward-compute`、`backward-compute`（`--timing-log-level 2`） | 同上；计时器会 `cuda.synchronize()`，适合抽样开 |
| 对 kernel 求和 | 用 profiler 或 CUPTI，只加计算 kernel，去掉 NCCL kernel | 开销最大；CPU 侧的慢表现为 kernel 之间的空隙，不在求和里 |

Table: 量每个 rank 计算时间的三种办法

第一种是上图用的办法，代码在[第七章](#七演练拖慢一个-rank篡改一个梯度)。

## 三、慢的卡：定位是谁、为什么慢

### 1. 先看是不是每步换 rank

量到计算时间之后，先不要急着换卡。连续看几十步，慢的是谁：

- **每步换人**：不是哪张卡的问题，是这一步谁分到的数据多。查 packing 和序列长度。
- **总是同一批 rank，而且正好是一个 PP stage 或一组专家**：是切分不均，查并行布局。
- **总是同一张卡或同一个节点**：这才轮到硬件和主机。

Lin 等人（OSDI 2025，*Understanding Stragglers in Large Model Training Using What-if Analysis*）分析了五个月里 3079 个预训练任务的 trace，把每个操作换成「没有慢卡时该有的时长」重放一遍，和实际对比：

- **很普遍**：42.5% 的任务因为它至少慢 10%，最严重的一批浪费 45% 的资源。
- **多数不是硬件坏了**：数据长短不一、stage 划分不均、CPU 侧的干扰（如 GC）是更常见的原因，一直慢的坏卡是少数。

所以顺序是**先排除数据和布局，再怀疑硬件**。一上来就隔离节点，换掉的多半是好节点，问题还在。

### 2. 各种原因长什么样

| 类别 | 原因 | 特征 |
|---|---|---|
| 负载 | 序列长度、packing 不均 | 每步换 rank |
| 负载 | PP 的 stage 不均、MoE 的专家负载不均 | 同一批 rank 一直慢，和切分对得上 |
| 主机 | 数据加载慢（worker 不够、NUMA 绑错） | step 边界处等待，只影响一个节点 |
| 主机 | Python GC、日志、监控程序抢 CPU | 时有时无，与 GPU 无关 |
| 硬件 | GPU 降频（温度、功耗封顶） | 该 rank 所有计算 kernel 一致变慢，频率低 |
| 硬件 | HBM 频繁纠错 | ECC 计数上升，常是坏卡的前兆 |
| 硬件 | PCIe 降速（x16 → x8） | 主机与 GPU 之间的拷贝慢 |
| 硬件 | 网络链路差（误码、重传） | 该节点所有跨机通信慢，网卡计数器上升 |

Table: 慢的原因与特征

数据侧的处理见[《训练数据管线》](/training-data-pipeline-sample-to-token.html)，stage 的划分见[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)。

### 3. 两个现成的检测器

| | Megatron `StragglerDetector` | NVRx `Detector` |
|---|---|---|
| 打开方式 | `--log-straggler` | 代码里用 `detection_section()` 包住，或 `wrap_callables()` 打桩 |
| 量什么 | 一段代码的 CUDA event 时长 | 每个 kernel 的执行时长（CUPTI），NCCL kernel 不算 |
| 默认包住哪里 | 取数据与模型**前向** | 自己选 |
| 输出 | 最快、最慢的几个 rank，附温度、功耗、频率 | 每个 rank 的两种分数 |
| 看不到什么 | 只在反向里变慢的卡；慢在哪个 kernel | kernel 之间的空隙，即 CPU 侧的慢；要看区段的分数 |
| 开销 | 小，适合常开 | 大，按间隔抽样 |

Table: 两个检测器各看到什么、看不到什么

Megatron 的那个把频率和耗时印在同一行，适合回答「有没有慢卡，是不是降频」。要知道慢在哪个 kernel，用 NVRx 的。

### 4. NVRx 的两种分数

先取每个 rank 执行时间的中位数，再算比值，分数越低越慢：

- **relative**：最快的 rank ÷ 本 rank。找出比别人慢的。
- **individual**：本 rank 历史最好 ÷ 本 rank 现在。找出比自己以前慢的。

把第二章那 4 个计算时间代进去，最快的是 16.2 ms。假设它们历史上最好都是 16 ms：

| rank | 现在 | relative | individual |
|---|---:|---:|---:|
| 0 | 16.2 ms | 16.2 / 16.2 = 1.00 | 0.99 |
| 1 | 16.5 ms | 16.2 / 16.5 = 0.98 | 0.97 |
| 2 | 78.7 ms | 16.2 / 78.7 = **0.21** | **0.20** |
| 3 | 17.0 ms | 16.2 / 17.0 = 0.95 | 0.94 |

Table: 4 个 rank 的两种分数（individual 的历史最好值是假设的 16 ms）

默认阈值 0.75，两种分数都只标出 rank 2。

两种分数在一种情况下不同：机房升温，所有卡一起从 16 ms 变成 24 ms。relative 都是 1，看不出来；individual 都是 16 / 24 = 0.67，全部报警。

## 四、算错的卡：一个错的数怎样进到所有副本

### 1. 不报错的错误

**SDC**（silent data corruption，静默数据错误）指硬件算出了错的结果，却没有任何报错。原因可能是某个运算单元老化、电压不稳，或者宇宙射线翻转了一位。HBM 有 ECC 保护，计算路径上的很多寄存器和缓存没有。

Llama 3 的 6 次是**被发现**的次数。没有校验就发现不了，发现不了的不在统计里。

### 2. 归约之后，查不出是谁

4 个 rank，同一个参数的 4 个梯度值。rank 2 有一个数本该是 1，算成了 4001：

![一个算错的梯度值经过归约进入所有副本：归约前 rank 2 的范数是 4001，归约后四个 rank 都是 1002](/img/in-post/fault-tolerance-stragglers-and-silent-corruption-bad-gradient-spreads.svg)

- **归约之前**：错误只在 rank 2 上，比一下各 rank 的范数就能看到。
- **归约之后**：正确的平均值是 2，现在四个 rank 都是 1002，彼此一样。错误已经进了所有副本，也看不出从哪来。

接着这个梯度会更新参数，之后每一份 checkpoint 都带着它。发现得晚，就只能退回污染之前的那一份，如果还留着的话。

所以**校验点必须放在梯度归约之前**。

错误大，loss 会跳一下；错误小，曲线上什么都看不出来。后一种更麻烦。

### 3. 有哪些检测手段

| 手段 | 怎么做 | 代价 | 抓得到什么 |
|---|---|---|---|
| 数值校验 | loss 或梯度里有 NaN、Inf、异常大的值就拒绝 | 几乎为 0 | 只有错得离谱的 |
| 可疑时重跑 | 数值校验报警后，把这一步再算一遍 | 只在可疑时多一步 | 能分清是谁的错，但要先有人报警 |
| 定期重放 | 不等报警，选定的步算两遍 | 被查的步时间翻倍 | 小的错误也能抓到，只限没有复现的 |
| 冗余计算 | 同一计算放在两张卡上 | 算力翻倍 | 全部，太贵 |
| 固定答案的体检 | 定期跑一组已知结果的计算 | 抽样 | 一直算错的卡 |
| 看 ECC、Xid | 纠错计数上升 | 0 | 只是前兆 |

Table: 静默错误的检测手段

Megatron 用前两种，torchtitan 提供第三种，都在下一章。

## 五、算错的卡：重跑一遍，分清三种原因

### 1. 重跑两轮，得出三种结论

第 k 步的 loss 是 NaN。可能是卡偶尔算错了一次，可能是这张卡一直算错，也可能算得没错、数据或学习率真的有问题。把这一步用**同样的数据、同样的随机数**再算：

![同一个 step 的 loss 重跑两轮，分出瞬时错误、持久坏卡、不是硬件三种原因](/img/in-post/fault-tolerance-stragglers-and-silent-corruption-rerun-three-verdicts.svg)

- **情形一**：同一张卡再算，得到 2.31。第一次是偶然的错。
- **情形二**：同一张卡再算还是 NaN，换一张卡得到 2.31。原来那张卡一直算错。
- **情形三**：换了卡还是 NaN。硬件没问题，查数据、学习率、精度，见[《训练稳定性》](/training-stability-loss-spikes.html)。

先原地、后换卡，是因为原地重跑只多花一步，换卡要存 checkpoint、退出、重启。

### 2. Megatron 的实现：把 train step 包成可以重来的循环

Megatron 的 `RerunStateMachine`（`megatron/core/rerun_state_machine.py`）做的就是上面这件事，默认开启。训练代码改三处：

```python title="RerunStateMachine 包住 train step 的三处改动"
rerun_state_machine = get_rerun_state_machine()
while rerun_state_machine.should_run_forward_backward(data_iterator):   # 首次 True；需要重跑时再 True
    optimizer.zero_grad()
    ... forward / backward ...                                            # 里面调 validate_result()
should_checkpoint, should_exit, exit_code = rerun_state_machine.should_checkpoint_and_exit()
if should_checkpoint: save_checkpoint(...)
if should_exit: sys.exit(exit_code)
optimizer.step()
```

- **`should_run_forward_backward()`**：第一次进来，保存随机数状态，开始记录取出的 batch。有任何一个 rank 要求重跑，就恢复随机数、把数据倒回去，再跑一遍。
- **`validate_result()`**：在前向和反向里调用。值可疑就要求重跑；重跑时在同一个位置比较两次的值。
- **`should_checkpoint_and_exit()`**：告诉训练循环要不要存 checkpoint、要不要退出。

校验点有两处：

| 位置 | 检查什么 | 可复现时怎么办 |
|---|---|---|
| 前向之后，loss（`training/losses.py`） | NaN、Inf | 换卡再跑（fatal） |
| ^^ | 超过历史最大值的 10 倍（`--check-for-spiky-loss`，默认关） | 记一笔，继续训练 |
| **梯度归约之前**，每个 bucket 的范数（`param_and_grad_buffer.py`） | NaN、Inf | 换卡再跑（fatal） |
| ^^ | 超过历史最大值的 10 倍（`--check-for-large-grads`，默认关） | 记一笔，继续训练 |

Table: Megatron 的校验点

两次的值相差多少算「相同」由 `tolerance` 决定：loss 要求完全一致，梯度范数允许差 0.1%，因为 FlashAttention 的反向不是确定性的。

### 3. 状态怎样走

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：RerunStateMachine 的状态转移：原地重跑比对一次，换卡重跑再比对一次，得出瞬时错误、持久错误或结果可疑
flowchart TB
    S0["NOT_RUNNING_YET"] --> S1["<b>INITIAL_RUN</b><br/>保存 RNG 状态，包装 data iterator"]
    S1 --> V{"validate_result：rejection_func 为 True？<br/>（NaN / Inf / spiky loss / large grad）"}
    V -->|"否"| OK["<b>正常</b><br/>• should_checkpoint_and_exit 返回 False<br/>• optimizer.step()"]
    V -->|"任一 rank 为是（_reduce_any）"| S2["<b>RERUNNING_IN_PLACE</b><br/>• 恢复 RNG<br/>• rewind iterator<br/>• 同一张卡重跑本 step"]
    S2 --> C1{"两次结果经 comparison_func<br/>在 tolerance 内一致？"}
    C1 -->|"不一致"| TR["<b>TRANSIENT_ERROR（瞬时错误）</b><br/>记录到 tracker 文件，fatal 则退出，否则继续"]
    C1 -->|"一致，非 fatal"| CT["<b>继续训练</b><br/>spiky loss / large grad：记录到 tracker 文件"]
    C1 -->|"一致，fatal（NaN / Inf）"| S3["<b>WILL_RERUN_FROM_CHECKPOINT</b><br/>• should_checkpoint_and_exit → 存 checkpoint 并退出<br/>• EXIT_CODE_RESUME_TO_DISAMBIGUATE"]
    S3 --> SCHED["外部调度器重启任务"]
    SCHED --> SAME{"落回同一张卡？"}
    SAME -->|"是"| AGAIN["<b>RERUNNING_AGAIN_FROM_CHECKPOINT</b><br/>再存盘退出"] --> SCHED
    SAME -->|"否"| S4["<b>RERUNNING_FROM_CHECKPOINT</b><br/>在另一张卡上重跑同一 step"]
    S4 --> C2{"与初次结果一致？"}
    C2 -->|"不一致"| PE["<b>PERSISTENT_ERROR</b><br/>原卡持久坏：记 suspicious_node / suspicious_device"]
    C2 -->|"一致"| CR["<b>CORRECT_RESULT</b><br/>不是硬件：数据或算法导致的真实 NaN / spike"]
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef st fill:#e3f2fd,stroke:#1565c0;
    class OK,CR ok;
    class TR,PE bad;
    class S1,S2,S3,S4,AGAIN st;
```

- 中间要「存盘退出、换卡重启」，所以状态和第一次的结果都存在 checkpoint 里，重启后接着比。换卡由外部调度器做。
- NaN、Inf 判为瞬时错误时也会退出，不存这一步的 checkpoint，从上一份恢复；换卡之后不论哪种结论，也都退出，等人处理。
- 每次事件记进 `--result-rejected-tracker-filename` 指定的文件。

> [!NOTE] 它抓不到的三种情况
> - **上一步算错、这一步才显出来**：它只能重跑当前这一步。
> - **错得不够大**：数值校验不报警，就不会触发重跑。
> - **启动后的第一个 iteration**：不校验。

> [!NOTE] 另两种模式与错误注入
> - `--rerun-mode disabled`：不重跑，NaN 直接抛异常。
> - `--rerun-mode report_determinism_stats`：每步都跑两遍，统计两次差多少。用来测这套配置正常的抖动有多大，再定 `tolerance`。
> - `--error-injection-rate 1000 --error-injection-type transient_error`：平均每 1000 次校验注入一次假错误，演练整条流程。

### 4. torchtitan 的实现：选定的步原样重放

等报警再重跑，会漏掉不报警的小错误。torchtitan 的 `SDCReplayer`（`torchtitan/observability/sdc_replayer.py`）不等报警，选定的步一律算两遍：

1. 记下随机数状态和模型的 buffer。
2. 跑一次前向反向，给 loss、每个梯度、每个 buffer 各算一个 hash。
3. 恢复第 1 步的状态，再跑一次，算同样一组 hash。
4. 有一项不同，就在**全部 rank** 上抛 `SDCReplayMismatch`，指出第一个不同的张量和 rank。这时还没有更新参数。

用之前要知道：

- **默认关闭**。打开后默认只查每次启动后的第一步，`num_steps=-1` 才是每步都查，时间约翻倍。
- **必须开 `debug.deterministic`**，否则正常的抖动也会被报成错误。
- **抓不到一直算错的卡**：每次都错得一样，两次 hash 就相同。这种要靠换卡重跑，或者开训前体检。

### 5. 重跑的前提：同样的输入再算一遍，结果要一样

比较两次结果有意义，前提是正常情况下两次本来就一样。分三层：

| 层 | 为什么会不一样 | 怎样固定 |
|---|---|---|
| kernel | 有些算子的实现本身不确定 | `torch.use_deterministic_algorithms(True)`，cuBLAS 设 `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| 通信 | 浮点加法和顺序有关，NCCL 的归约顺序随算法、channel 数变化 | 固定 `NCCL_ALGO`；Megatron 默认补成 `Ring`，不接受 `Tree` |
| 数据 | 数据顺序、随机数没恢复 | 从 checkpoint 精确恢复 |

Table: 三层不确定性与固定的办法

Megatron 的 `--deterministic-mode`、torchtitan 的 `debug.deterministic` 是前两层的总开关。代价是性能：融合交叉熵、TP 通信重叠都不能用，慢多少要自己测。

所以生产训练通常不开全局确定性，只保证**执行的代码路径确定、数据顺序确定，比较时留一点 `tolerance`**。`RerunStateMachine` 就是按这个假设设计的；逐位比 hash 的 `SDCReplayer` 则必须全开。

## 六、换掉这张卡：归因、隔离、开训前体检

### 1. 从故障日志到排除列表

一张卡出过问题，重启之后还在，很可能再出一次。上篇公式里的故障频率，有一部分就是同一张卡反复贡献的。隔离要做到两点：

- **每次故障能归因到 rank 和节点。** 日志带 rank 标记，Xid 对得上主机名，NCCL 报错里有对端信息，`RerunStateMachine` 记下可疑的节点和设备号。
- **重启时能排除它。** 调度器换节点；作业内重启时，没过健康检查的节点不加入；torchft 里，坏的副本组不加入 quorum。

一条实用的规则：同一节点 24 小时内造成两次原因不明的中断，就隔离送检。

归因是前提，按 rank 的日志与指标怎样留，见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)。调度器侧的节点驱逐不在本系列范围内。

### 2. 开训前体检：Megatron 的 gpu_sniff_test

坏卡最好在开训前就找出来。`megatron/training/gpu_sniff_test.py` 在每个 rank 上跑五个小测试，再跨 rank 比。矩阵乘报 TFLOP/s，四个通信测试报 busbw（折算到每条链路的带宽）：

| 测试 | 查的是 |
|---|---|
| 矩阵乘 | 算力，降频的卡 |
| 全局 all-reduce | 整个网络 |
| TP 组 reduce-scatter | 节点内链路 |
| EP 组 all-to-all | 专家并行用的链路 |
| DP 组两两收发 | 每条跨节点链路 |

Table: gpu_sniff_test 的五个测试

**与中位数的差超过阈值，就标为异常**。阈值取两者中较大的：各 rank 与中位数之差的中位数（MAD），或中位数的 10%。

例如 8 张卡的矩阵乘测出 700、702、698、705、701、699、703、560 TFLOP/s（示意数字）：中位数 700.5，MAD 约 2，10% 是 70，阈值取 70。最后一张差 140.5，标为异常；其余都在 5 以内。

用 10% 兜底，是因为好卡之间差得太小时，MAD 只有一两个单位，正常的波动也会被误报。

它可以单独运行，也可以用 `--gpu-sniff-test-interval N` 每 N 步跑一次，能抓到训练中途开始降频的卡。

### 3. 每次加入前体检：NVRx 的健康检查

`ft_launcher` 在每次 rendezvous 之前检查本节点，没过的不能加入：

- **默认查**：GPU 状态（ECC、Xid、温度、功耗，经 <span class="inline-tip" data-tip="NVIDIA Management Library，查询 GPU 状态与拓扑的管理库">NVML</span>），网卡链路状态。
- **按配置查**：存储能否访问，外部的节点检查服务。
- **训练中查**：`enable_nic_monitor`（默认关），周期看网卡掉线计数。

两者互补：健康检查看硬件自己报告的状态，体检看实际跑出来的速度。一张卡可能状态全绿，但就是慢。

## 七、演练：拖慢一个 rank，篡改一个梯度

两个演练没有 GPU 也能跑。下面的输出来自 CPU、gloo、4 个进程、PyTorch 2.2.2；代码里的 CUDA 分支没有实测。

### 1. 拖慢一个 rank，用计算时间找到它

关键是 `StepTimer`：每算完一个梯度就重记一次时刻，留下的是最后一个。

```python title="chaos/slow_rank.py：拖慢一个 rank（节选）"
class StepTimer:
    """每个 rank 量自己的计算时间：从 step 开头到最后一个梯度算完。"""
    def __init__(self, model):
        self.cuda = torch.cuda.is_available()
        self.t0, self.ready, self.back = (torch.cuda.Event(enable_timing=True) if self.cuda else [0.0] for _ in range(3))
        for p in model.parameters():
            p.register_hook(lambda g: self.mark(self.ready))    # 每算完一个梯度就重记一次，留下的是最后一个
    def mark(self, e):
        if self.cuda: e.record()
        else: e[0] = time.perf_counter()
    def ms(self, a, b):
        return a.elapsed_time(b) if self.cuda else (b[0] - a[0]) * 1e3

def timed_step(model, opt, batch, t):
    t.mark(t.t0); model(batch).pow(2).mean().backward(); t.mark(t.back)   # DDP：backward 返回前要等全部 all_reduce
    opt.step(); opt.zero_grad()
    if t.cuda: torch.cuda.synchronize()
    return t.ms(t.t0, t.ready), t.ms(t.ready, t.back)            # 计算；等通信
```

rank 2 的前向里每步多忙等 50 ms，跑 12 步取中位数：

```text title="slow_rank.py 的输出（CPU、gloo）"
rank 0: compute   16.2 ms  wait   83.3 ms  sum   99.5 ms
rank 1: compute   16.5 ms  wait   81.4 ms  sum   97.9 ms
rank 2: compute   78.7 ms  wait   21.2 ms  sum   99.9 ms  <-- straggler
rank 3: compute   17.0 ms  wait   80.9 ms  sum   97.9 ms
```

- `sum` 一列是 `backward()` 返回的时刻，四个 rank 都在 98–100 ms。
- `compute` 一列只有 rank 2 高出约 60 ms，它的 `wait` 也最短。

想模拟 GPU 降频，把忙等换成 `torch.cuda._sleep()`。

### 2. 篡改一个梯度，在归约之前拦下

第 30 次反向时，把 rank 2 的一个梯度元素放大 1e8 倍，只发生一次。先在本地算梯度，不归约；比较各 rank 的范数；有异常就用同一批数据在同一张卡上重算：

```python title="chaos/corrupt_grad.py：归约前比范数，可疑就重算（节选）"
def check_before_reduce(local, threshold=10.0):
    # 在梯度进入 all_reduce 之前比较每个 rank 的局部范数
    out = [torch.zeros_like(local) for _ in range(dist.get_world_size())]; dist.all_gather(out, local)
    norms = torch.stack(out); med = norms.median()
    return norms, med, (norms > threshold * med).nonzero().flatten().tolist()

for step in range(1, steps + 1):
    norms, med, bad = check_before_reduce(local_grads(model, opt, x))        # local_grads 用 no_sync()，不归约
    if bad:                                                                  # 全部 rank 看到同一份范数，决定一致
        again, _, still = check_before_reduce(local_grads(model, opt, x))    # 同一批数据、同一张卡
    for p in model.parameters():                                             # 重算后的梯度没问题才归约、更新
        dist.all_reduce(p.grad); p.grad /= dist.get_world_size()
    opt.step()
```

```text title="corrupt_grad.py 的输出（CPU、gloo）"
step 29: median local grad norm 1.98e-02
step 30: rank 2 grad norm 1.31e+03 vs median 1.99e-02 -> rejected; rerun on same device -> 1.99e-02 -> TRANSIENT
step 30: median local grad norm 1.99e-02
step 31: median local grad norm 2.01e-02
step 32: median local grad norm 2.03e-02
```

重算后范数回到 1.99e-02，和中位数一致，判为瞬时错误，这就是第五章的情形一。

**范数校验只抓得到大的错。** 被改的元素原来约 1.3e-5，放大 1e8 倍是 1.3e3。如果只放大 1e4 倍，它是 0.13，整个范数约为中位数的 6.6 倍，不到 10 倍的门槛，就放过去了。这样的小错误要靠第五章的定期重放。

### 3. 在真实任务里注入故障

Megatron 的 `megatron/core/fault_injector.py`（封装 NVRx 的 `inject_fault`）能在指定或随机的 rank 上，按固定延迟或平均间隔触发一种故障：

| 想演练 | 注入哪种 | 走哪条路 |
|---|---|---|
| 进程崩溃 | `SIGKILL`、`SEGFAULT`、`OS_ABORT` | 上篇：agent 几秒内发现 |
| CUDA 报错 | `GPU_ERROR` | 上篇：异常退出 |
| 卡住 | `LOCK_GIL`、`SIGSTOP` | 上篇：等超时 |
| 变慢 | `GPU_SLEEP` | 第三章：检测器 |
| 算错 | 用 `--error-injection-rate` | 第五章：重跑比对 |

Table: 想演练的故障与注入的方式

## 八、本文小结

### 1. 要点回顾

1. **step 时间量到的是最慢的 rank**，每个 rank 都一样。要比的是计算时间，终点选在最后一个梯度算完的时刻。
2. **先看是不是每步换 rank**：换，查数据；固定一批，查切分；固定一张卡，才查硬件。多数慢不是坏卡造成的。
3. **校验点放在梯度归约之前**：归约之后，错误进了所有副本，也看不出是谁。
4. **重跑两轮分三种原因**：原地重跑变了，是瞬时错误；换卡才变，是原来那张卡坏；都不变，不是硬件。
5. **小的错误不会触发数值校验**，要靠选定的步重放两遍；一直算错的卡，重放也看不出，要靠换卡或体检。
6. **找到之后要让它不再参加**：归因到节点，重启时排除，开训前和每次加入前体检。

### 2. 两篇合起来：坏、慢、错，各怎样处理

两篇共同的问题是：**成千上万张卡一起训练，总有卡会出问题。怎样让训练少停，又不悄悄变慢、悄悄算错？**

1. **先算账。** 故障次数和卡数成正比，16K 卡约 3 小时一次。一次故障的代价是检测、重启、加载、重算四段，先缩短最长的那一段（上篇[第二章](/fault-tolerance-fast-recovery.html#二一次故障丢多少训练时间)）。
2. **训练停了，要尽快知道。** 崩溃几秒就有退出码，卡住只能等超时，所以把超时按区段设短（上篇[第三章](/fault-tolerance-fast-recovery.html#三检测怎样知道训练停了)）。
3. **再尽快拉起来。** torchrun 重启全部进程；有热备节点时用作业内重启，省掉等待；然后加载 checkpoint，重算丢掉的几步（上篇[第四章](/fault-tolerance-fast-recovery.html#四重启torchrun-重新拉起全部进程)到[第六章](/fault-tolerance-fast-recovery.html#六重新加载与重算)）。
4. **不想让全体停下，就要有副本维**，只停坏的那一组（上篇[第七章](/fault-tolerance-fast-recovery.html#七副本组弹性只停坏的那一组)）。
5. **训练没停，就没有信号可等，只能主动比。** 找慢的卡，和别的 rank 比计算时间（[第二章](#二慢的卡为什么-step-时间看不出来)、[第三章](#三慢的卡定位是谁为什么慢)）；找算错的卡，在归约之前校验，再重跑一遍和自己比（[第四章](#四算错的卡一个错的数怎样进到所有副本)、[第五章](#五算错的卡重跑一遍分清三种原因)）。
6. **找到之后，两条路会合。** 把这张卡所在的节点排除，按上篇的流程重启；开训前和每次加入前先体检（[第六章](#六换掉这张卡归因隔离开训前体检)）。

所以出了问题先问一句：**训练停了没有？** 停了，沿上篇缩短恢复时间；没停，沿本篇找出那张卡。

### 3. 三个框架各有什么

| 环节 | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| 慢的卡 | `StragglerDetector`（`--log-straggler`） | 无 | 无，可接 NVRx 的 `Detector` |
| 算错的卡 | `RerunStateMachine` | 无 | `SDCReplayer`（默认关） |
| 故障注入 | `core/fault_injector.py` | 无 | 无 |
| 开训前体检 | `gpu_sniff_test.py` | 无 | 无 |

Table: 三框架在找慢卡、找错卡上各有什么

### 4. 本篇涉及的源码位置

| 路径 | 内容 |
|---|---|
| Megatron Core 0.21.0 `megatron/core/utils.py` | `StragglerDetector` |
| Megatron Core 0.21.0 `megatron/core/rerun_state_machine.py` | `RerunStateMachine`、错误注入 |
| Megatron Core 0.21.0 `megatron/core/distributed/param_and_grad_buffer.py`、`megatron/training/losses.py` | 两处校验点 |
| Megatron Core 0.21.0 `megatron/training/gpu_sniff_test.py`、`determinism.py` | 体检；确定性开关的检查 |
| Megatron Core 0.21.0 `megatron/core/fault_injector.py` | 故障注入 |
| NVRx 0.7.1 `attribution/straggler/straggler.py`、`reporting.py` | `Detector`；两种分数 |
| NVRx 0.7.1 `shared_utils/health_check.py` | GPU、网卡、存储检查 |
| torchtitan v0.5.0 `torchtitan/observability/sdc_replayer.py` | `SDCReplayer` |
| PyTorch 2.16.0 `torch/csrc/distributed/c10d/reducer.cpp` | DDP 在 `finalize_backward()` 里等归约 |

Table: 本篇涉及的源码位置

### 5. 配套代码

[`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training) 里 `09_ft_toys.py` 的 `straggler` 用 4 个 CPU 进程演示第二章的判据。

到这里，硬件的坏、慢、错都有了对应的办法。还剩下情形三：换了卡，结果还是一样。没有报错，没有慢卡，没有算错，loss 却跳了：

> **第 137,000 步 loss 从 2.1 跳到 4.8。是数据、学习率，还是数值精度？要回答这个问题，哪些信号必须事前就记下来？**

这是[《训练稳定性》](/training-stability-loss-spikes.html)的内容。

## 九、自测

1. 4 个 rank 的 `backward()` 都用了约 100 ms，能说明没有慢卡吗？

   <details markdown="1"><summary>答案</summary>

   不能。DDP 在 `backward()` 返回前要等全部梯度归约完，快的 rank 会等慢的，四个数必然接近。要把计算和等待分开，比较每个 rank 到最后一个梯度算完用了多久。

   </details>

2. 发现有 rank 慢，连续几十步看下来，慢的每步都不是同一个。该查什么？要不要隔离节点？

   <details markdown="1"><summary>答案</summary>

   查数据：每步谁分到的序列长、token 多，谁就慢，看 packing 和长度分布。不要隔离节点，换掉的是好节点。

   </details>

3. 所有 rank 一起从 16 ms 变成 24 ms，NVRx 的 relative 和 individual 分数各是多少？哪个会报警？

   <details markdown="1"><summary>答案</summary>

   relative 拿最快的 rank 比，都是 1，不报警。individual 拿自己的历史最好比，16 / 24 = 0.67，低于 0.75，报警。

   </details>

4. 为什么梯度校验要放在 all-reduce 之前？

   <details markdown="1"><summary>答案</summary>

   归约之前，错误只在一个 rank 上，比范数就能看出是谁，也还没有影响别人。归约之后，所有 rank 得到同一个错的平均值，彼此一致，既找不到来源，参数也会一起被更新错。

   </details>

5. loss 是 NaN，原地重跑还是 NaN，换一张卡重跑得到 2.31。是什么问题？`SDCReplayer` 能发现这种卡吗？

   <details markdown="1"><summary>答案</summary>

   原来那张卡持久坏，要换掉。`SDCReplayer` 发现不了：它在同一张卡上算两遍，每次都错得一样，hash 就相同。这种要靠换卡重跑，或者开训前体检。

   </details>

[^q0]: 比**计算时间**，不比 step 时间。step 时间和 `backward()` 时间都包含等待，所有 rank 被拉齐到最慢的那个。把终点选在最后一个梯度算完的时刻：慢的 rank 计算长、等待短，其余相反。实测 4 个 rank 的合计都在 98–100 ms，计算时间却是 16.2、16.5、78.7、17.0 ms。详见[第二章](#二慢的卡为什么-step-时间看不出来)。
[^q1]: 先怀疑**数据和切分**。连续看几十步：每步换 rank，是数据长短不一；总是同一个 PP stage 或同一组专家，是切分不均；总是同一张卡或同一个节点，才查降频、ECC、PCIe、网络和主机。对 3079 个任务的分析里，一直慢的坏卡是少数。详见[第三章](#三慢的卡定位是谁为什么慢)。
[^q2]: 用同样的数据和随机数**重跑两轮**。同一张卡再算，结果变了，是偶尔算错；没变，就换一张卡：变了，是原来那张卡一直算错；还是没变，硬件没问题，查数据、学习率、精度。Megatron 的 `RerunStateMachine` 自动做这件事，校验点在梯度归约之前。详见[第五章](#五算错的卡重跑一遍分清三种原因)。
