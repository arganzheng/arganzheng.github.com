---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（05）：Scheduler：GPU 这一轮到底给谁用？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-29
date: 2026-06-29
---

> **更新 @2026-12-26**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：文件路径、类名和函数名以 vLLM v0.35.0（tag `4cc0dd4`）为准。

[《vLLM 整体架构》](/vllm-architecture-overview.html)把 Scheduler 当成一个框：交给它一批请求，它说出这一步算谁、各算几个 token。这一篇打开这个框。

> **GPU 这一轮到底给谁用？[^q0] 每个请求这一轮应该推进多少？[^q1]**

KV 怎样切成 block、怎样共用和回收，在[《KV Cache》](/kv-cache-memory-core.html)里讲。这里只需要知道两件事：每个算过的 token 都要占一个位置存 KV；位置按 block 分配，默认一个 block 放 64 个 token。

## 一、总览：每一步只回答两个问题

### 1. 为什么不能用固定的 batch

传统深度学习推理以固定的 batch 为单位：一组请求一起进、执行一次、一起出。CNN、分类这类任务的输入输出长度基本固定，这样做没有问题。

LLM Serving 不一样：

- 不同请求的 prompt 长度不同；
- 每个请求最终生成多少 token，事先不知道；
- Prefill 和 Decode 的计算特征不同；
- 请求不断到达，也不断完成；
- KV Cache 随着生成过程变大；
- Speculative Decoding 还会让一个请求一步推进多个 token。

所以 batch 不能是一个固定的集合，要每一步重新决定。

### 2. 两种资源，两个问题

每一步开始前，Scheduler 手里有一批请求和两种有限的资源：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：Scheduler 的两类约束：计算资源与内存资源，两个都通过才能执行
flowchart TB
    S["<b>Scheduler</b><br/>取一个请求"]
    CR["<b>Compute Resource：Token Budget</b><br/>• 本步最多算多少 token<br/>• 上限 max_num_scheduled_tokens<br/>• 得出 num_new_tokens"]
    MR["<b>Memory Resource：KV Cache Blocks</b><br/>• 能否容纳这些 token<br/>• 由 allocate_slots() 去要 block"]
    OK["执行"]
    N1["这一步没有它的份"]
    N2["停止接纳，或者抢占"]
    S --> CR
    CR -->|"分到了 token"| MR
    CR -->|"预算用完"| N1
    MR -->|"足够"| OK
    MR -->|"不足"| N2
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class S card
    class CR compute
    class MR memory
    class OK request
    class N1,N2 waiting
```

**说明**：

- **算几个 token**：所有请求这一步分到的 token 加起来，不能超过预算。预算每步重置，用不完也不留到下一步。
- **block 够不够**：这些 token 的 KV 要有地方放。block 不会每步重置，请求活着就一直占着。
- **两个问题互相独立**。预算有剩、block 不够，是常见的情况。

写成式子。第 $$i$$ 个请求这一步推进 $$x_i$$ 个 token，它手里有 $$r_i$$ 个 token 还没算过，为此要新拿 $$b_i$$ 个 block：

$$
0 \le x_i \le r_i,\qquad \sum_i x_i \le \text{token budget},\qquad \sum_i b_i \le \text{空闲 block 数}
$$

用一句话说：**在计算资源和 KV Cache 两重约束下，每一步决定哪些请求执行，以及每个请求推进多少 token。**

### 3. 五个请求的例子

#### 3.1 请求和两个上限

把数字缩小到能用手算：

- **计算**：每步最多 7 个 token。
- **显存**：KV 池有 7 个 block，每个 block 放 4 个 token。

五个请求陆续到达，每个都在生成 4 个 token 后结束（Scheduler 事先并不知道）：

| 请求 | 到达 | prompt |
|---|---|---:|
| R1 | step 1 | 5 个 token |
| R2 | step 1 | 3 个 token |
| R3 | step 2 | 4 个 token |
| R4 | step 2 | 1 个 token |
| R0 | step 3 | 3 个 token |

Table: 贯穿本篇的五个请求

> [!NOTE] 为了能手算，这个例子关掉了什么
>
> async scheduling 关着，每一步的结果回来以后才排下一步；也没有 Prefix Cache 命中，每个 token 都要自己算。
>
> 关掉 async scheduling 只是为了手算，实际部署通常是开着的：vLLM v0.35.0 没有不兼容的选项时默认开启，SGLang 的同类机制 overlap scheduler 也默认开启。开着时怎样算「还差几个」，见[本章 3.4 节](#34-async-scheduling上一步的结果还没回来差几个)；主循环怎样变，见[第五章 5.3 节](#53-async-scheduling不等结果先排下一步)。

#### 3.2 从 step 1 到 step 7

一个请求要占几个 block，看它一共要存多少个 token 的 KV，除以 4 向上取整。R1 的 prompt 有 5 个 token，要 $$\lceil 5/4 \rceil = 2$$ 个 block。编号只是 block 的名字，不表示先后，所以 R1 拿到的可以是 3 和 1。

![五个请求走 7 步：每一步算了谁的 token、7 个 block 归谁、发生了什么](/img/in-post/scheduler-batch-and-fairness-five-steps.svg)

**说明**：

- **step 1**：R1 用掉 5 个，预算还剩 7 − 5 = 2 个。R2 的 prompt 有 3 个 token，就先算 2 个。这是 Chunked Prefill。
- **step 2**：R3、R4 到达，不等 R1、R2 结束就进来。这是 Continuous Batching。
- **step 3**：R0 在读 prompt，另外四个在生成，算在同一步里。这是 Mixed Batch。[《总纲》](/deep-dive-into-vllm.html)和[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)里那个「5 个请求、7 个 token」的例子，就是这一步。
- **step 4**：R2 前三步存了 2 + 1 + 1 = 4 个 token，block 4 正好写满。这一步要存第 5 个，得要一个新 block，而池子空了，R0 被赶出去。这是 Preemption。四个请求各算 1 个，预算还剩 3 个，用不上。
- **step 5**：R1 在 step 4 结束，还了 2 个 block，R0 可以回来了。它的 KV 已经丢掉，3 个 prompt token 和生成过的 1 个 token 要从头再算，一共 4 个。
- **step 6、7**：只剩 R0，每步算 1 个，直到生成第 4 个 token。

### 4. 本篇主线

第二到五章沿计算额度一层层推进：先让 batch 能动态变化，再让单个请求也能拆开，然后讲每步的额度怎么分，最后看三类需求怎么共用这份额度；第六章讲另一种资源，KV 不够时怎么办。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：第二到五章沿计算额度推进，第六章处理显存约束
flowchart TB
    subgraph CMP["计算额度：每一步推进多少 token（第二到五章）"]
        direction TB
        C2["<b>Continuous Batching（第二章）</b><br/>• 静态 batch 要等最慢的那个请求<br/>• 请求随时加入、随时离开"]
        C3["<b>Chunked Prefill（第三章）</b><br/>• 一条长 prompt 一步算不完<br/>• 按额度切块，分几步算完"]
        C4["<b>Token Budget（第四章）</b><br/>• 每步一个 token 额度，边分边减<br/>• running 先拿，waiting 用剩下的<br/>• schedule() 的两个循环与源码"]
        C5["<b>Mixed Batch（第五章）</b><br/>• prefill 一块、decode 一个、投机 1+K 个<br/>• SchedulerOutput 与 EngineCore 的三个线程"]
        C2 -->|"batch 能动了，单个请求也要能拆"| C3
        C3 -->|"拆多少，由每步的额度决定"| C4
        C4 -->|"三类需求都折算成「推进几个 token」"| C5
    end
    subgraph MEM["显存：KV Cache 不够时（第六章）"]
        C6["<b>Admission Control 与 Preemption（第六章）</b><br/>• waiting 分不到 block：停止接纳<br/>• running 分不到 block：抢占最晚到的，之后重算<br/>• 用 watermark 减少反复抢占"]
    end
    C4 -->|"额度够而 block 不够"| C6
    classDef budget fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef mem fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    class C2,C3,C4,C5 budget
    class C6 mem
```

**说明**：

- **Continuous Batching**（[第二章](#二continuous-batching为什么-batch-必须动态变化)）：batch 的成员每一步都可以变，已结束的请求立刻让位，新请求立刻补进来。
- **Chunked Prefill**（[第三章](#三chunked-prefill为什么一个-request-也不能一次吃完)）：动态的粒度再细到单个请求，一条长 prompt 拆成几块，免得它一步占满额度、卡住所有 decode。
- **Token Budget**（[第四章](#四token-budgetscheduler-每一轮到底怎么分配)）：本篇的中心。每步一个 token 额度，按 running 优先的顺序分完；这一章也把一次 `schedule()` 的完整流程和源码走一遍。
- **Mixed Batch**（[第五章](#五mixed-batch为什么-prefilldecode-与-speculative-可以共存)）：prefill、decode、投机解码在 Scheduler 眼里都只是「本步推进几个 token」，所以能放进同一个 batch；结果打包成 `SchedulerOutput` 交给执行层。
- **Admission Control 与 Preemption**（[第六章](#六admission-control-与-preemptionkv-cache-不够怎么办)）：额度管「算多少」，block 管「装不装得下」。block 不够时，还没进来的请求继续等；已经在跑的请求要用，就让最晚来的那个退出去。

### 5. 调度里的几个对象：谁创建、活在哪一侧、活多久、谁能看见

一次调度里的每一步背后都有一个具体对象。它们的寿命差别很大，有的跟实例一样长，有的只活一步；后面各章就只是在这些对象上加操作：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| `waiting` 队列与 `running` 列表 | Scheduler：请求到达时入 `waiting`，被接纳时移进 `running` | CPU 侧，EngineCore 进程里各一份 | 整个实例 | 只有 Scheduler | 第二、六章 |
| `Request`：`status` 状态机、`num_computed_tokens`、block hash | EngineCore 的输入线程收到请求时建 | CPU 侧 | 从入队到终态释放 | Scheduler 持有权威副本<br/>Worker 侧只有一份靠增量同步的镜像 | 第四、六章 |
| 这一步的 token 预算 | 每次 `schedule()` 开头置为上限，边分边减 | CPU 侧，`schedule()` 的一个局部变量 | **一步**，函数返回即消失 | 只有 `schedule()` 自己 | 第四章 |
| 请求分到的 KV block：block id 列表与引用计数 | `allocate_slots()` 从 BlockPool 里分 | block 对象在 CPU 侧，真正的 KV 张量在显存 | 请求活着期间；被抢占时整批归还 | Scheduler 看到 block 对象与引用计数<br/>Worker 只看到整数 block id | 第四、六章 |
| `deferred_waiting` 集合 | Scheduler 发现某个等待请求暂时不可调度时记进去 | CPU 侧 | 跨步保留，直到阻塞条件解除 | 只有 Scheduler | 第六章 |
| `SchedulerOutput` | 每次 `schedule()` 末尾打包 | CPU 侧，经共享内存广播 | **一步** | 这一步的全部 Worker | 第五章 |
| `finished_req_ids` | 请求到终态时加进去 | CPU 侧 | 攒到下一次 `schedule()` 随 `SchedulerOutput` 下发，然后清空 | Worker 用它清掉自己镜像里那一行 | 第五、六章 |

Table: 调度里的核心对象及其生命周期

**说明**：

1. **只有队列、`Request` 和 block 是跨步存在的**，预算与 `SchedulerOutput` 都只活一步，所以调度不是一次性的准入决定，而是每步重做一次。
2. **「谁能看见」这一列把对象分成两半**。引用计数、block hash、队列顺序这些判断依据全部留在 Scheduler 一侧，过了进程边界只剩整数，所以 Worker 既不知道前缀是否命中，也不知道某个请求是不是刚被抢占过。

### 6. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Continuous Batching | 为什么 batch 必须动态变化 |
| 三 | Chunked Prefill | 长 prompt 为什么也要分块，代价与 `long_prefill_token_threshold` |
| 四 | Token Budget | 每步给每个请求多少额度；`schedule()` 的完整例子与核心源码 |
| 五 | Mixed Batch | Prefill、Decode 与 Speculative 为什么可以共存；`SchedulerOutput`<br/>调度循环跑在哪里：EngineCoreProc 的三个线程与 `step()` |
| 六 | Admission Control 与 Preemption | KV Cache 不够时：接纳前的检查、watermark、抢占与重算<br/>`Request` 的状态机 |
| 七 | 本文小结 | 从「batch 调度」到「资源调度」 |
| 八 | 自测 | 用本篇的机制解释几个调度现象 |

Table: 本文的章节安排

## 二、Continuous Batching：为什么 Batch 必须动态变化？

### 1. Static Batching 的问题

传统推理系统通常采用 Static Batching：一批请求绑在一起，全部结束才换下一批。例如有三个请求：

- Request A：生成 12 tokens
- Request B：生成 6 tokens
- Request C：生成 4 tokens

![Static Batching 中 A、B、C 的完成时间，以及 B、C 结束后 D 仍在等待](/img/in-post/scheduler-static-continuous-batching.svg)

**说明**：

- **上半张是 Static Batching**。B、C 早就结束了，batch 仍要等 A 到 Step 12。它们空出来的 slot 没有人用，新请求 D 已经在排队，也进不来。
- **下半张是 Continuous Batching**。A 完成，下一步 D 就加入；C 完成就离开。batch 的成员每一步都可以不同。

### 2. Continuous Batching：每一步重新组 batch

LLM 的生成天然是迭代的：一步一个 token，一个请求要几百步，同一时刻各个请求走到了不同的地方。执行本来就是一步一步的，batch 就没有理由跨步不变。

**不再固定整个 batch 的生命周期，而是在每一步开始之前，重新决定哪些请求参与执行。** 这就是 Continuous Batching。它只管请求的进出，每个请求算几个 token 是后面两章的事。

把时间拉长，看 4 个 slot 上 12 步的占用：

![静态 Batch 的空转与 Continuous Batching 的逐步重组：4 个 slot、12 个 step](/img/in-post/why-llm-serving-is-hard-static-vs-continuous-batching.svg)

同样 48 格，Static Batching 只有 27 格在做事；Continuous Batching 一个请求结束，下一步就由别的请求补上，48 格全部用满。

| 特性         | Static Batching | Continuous Batching |
| ---------- | --------------- | ------------------- |
| Batch 生命周期 | 固定              | 每步动态调整              |
| 新请求加入      | 等 Batch 结束      | 每步都可以尝试加入           |
| 已完成请求      | 占位直到 Batch 结束   | 立即释放资源              |
| Padding    | 通常需要            | 不需要为了 Batch 对齐而等待   |
| GPU 利用率    | 请求完成后逐渐下降       | 可以持续填充              |
| 调度复杂度      | 较低              | 较高                  |

Table: Static Batching 与 Continuous Batching 的对比

## 三、Chunked Prefill：为什么一个 Request 也不能一次吃完？

Continuous Batching 解决的是请求之间怎样进出。还有一个问题：

> **如果某一个 Request 自己就非常大怎么办？[^q2]**

### 1. 一个长 prompt 会卡住所有人

一步要花多少时间，取决于这一步一共算多少 token。假设来了一个 32K token 的 prompt，一步算完，这一步就会特别长。同一批里正在 Decode 的 B、C、D 都要等它，用户看到的是输出突然停住。这叫 Head-of-Line Blocking，直接推高它们的 TPOT：

![长 Prefill 阻塞其他请求的 Decode](/img/in-post/scheduler-prefill-blocking.svg)

### 2. 把长 prompt 切成多个 chunk

![32K Prompt 拆成多个 Chunk](/img/in-post/scheduler-prompt-chunks.svg)

这样，A 不再独占 GPU，每步只算一块，B、C 每步都能推进 1 个 token：

![有无 Chunked Prefill 的对比](/img/in-post/scheduler-chunked-prefill-compare.svg)

代入真实的大小。Llama-3-70B 跑在 8 张 H100 上，每步预算 8192 个 token，64 个请求正在 Decode，这时来了一个 32768 token 的 prompt：

| | 不切 | 切 |
|---|---|---|
| 每步给长 prompt 算多少 | 32768 | 8192 − 64 = 8128 |
| 要几步 | 1 | 5（4 × 8128 + 256） |
| 每步多久 | 约 1.5 秒 | 约 0.38 秒 |
| 64 个 Decode 请求 | 停住 1.5 秒 | 每 0.38 秒出一个 token |

Table: 32K prompt 切与不切，对 Decode 请求的影响（每步时间按[《线上调优》](/tuning-from-symptoms-to-parameters.html#1-token-预算吞吐换卡顿)的估算：10 ms + 每个 token 0.045 ms）

- **切多大，由剩余预算决定**：先给 Decode 请求，剩下的都给它。
- **进度记在 `num_computed_tokens` 里**：算完第一块是 8128，下一步从第 8129 个 token 接着算。
- **没算完就不采样**：最后一块算完，才产生第一个新 token。

### 3. Chunked Prefill 的代价

它拿长请求的 TTFT，换其他请求的 TPOT：

| | 长 prompt 一次性执行 | 采用 Chunked Prefill |
|---|---|---|
| 这条长请求的 Prefill | 一步算完 | 拆成多个 chunk，分几步算完 |
| 它自己的 TTFT | 较低 | 上升（要等几步才出首 token） |
| 同一批的 Decode 请求 | 这一步被整个阻塞 | 每步都能继续推进 |
| 它们的 TPOT | 出现尖峰 | 更平稳 |

Table: 长 prompt 切与不切的两条后果

> [!NOTE] Java 经验参照：给一个长任务切时间片
>
> Chunked Prefill 的形状就是协作式的时间片轮转：一个长任务不许一次占满一步，切成几片、每步只跑一片，让短任务也能往前走。两处不一样。第一，切的不是时间而是 token 数——所以片的大小是可预测的（预算里分到多少就算多少），不像时间片那样要靠抢占计时器。第二，也是更重要的一点：**片之间的中间结果必须留在显存里**。时间片轮转里一个任务让出 CPU，占用的是它自己那点栈；这里一条长 prompt 让出这一步，已经算完的那几个 block 的 KV 要一直占着 KV 池等下一步，所以切得越细、这条请求压在显存上的时间越长，极端情况下还会把自己或别人挤到抢占。这是上表「TTFT 上升」之外第二笔代价。

### 4. `long_prefill_token_threshold`

默认情况下，一个 prompt 每步能拿多少，只看剩余预算。预算很大时，一条长 prompt 仍然会把它占满，后面的短请求一个 token 也分不到。`long_prefill_token_threshold` 给单个请求再加一道上限：

```python title='num_new_tokens 被阈值截断'
if 0 < long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = long_prefill_token_threshold
```

例如 prompt 有 2050 个 token，阈值设为 512，就拆成 512 + 512 + 512 + 512 + 2，至少走 5 步。

- **默认是 0，不启用**。
- **只有一个请求时不生效**。没有别人在等，限制它没有意义。
- **`long_prefill_token_threshold_adaptive`** 会把阈值抬到至少「预算 ÷ 请求数」，请求少的时候不至于切得太碎。

设多大合适，[《线上调优》](/tuning-from-symptoms-to-parameters.html)有一个算好的例子。

## 四、Token Budget：Scheduler 每一轮到底怎么分配？

> **Scheduler 每一轮到底有多少工作额度可以分配？又应该如何在不同 Request 之间分配？[^q3]**

### 1. Request 是调度对象，Token 是调度资源

「Scheduler 调度的不是请求，而是 token」这个说法不准确。Scheduler 先决定**调度哪些请求**，再决定**每个请求分多少 token**，后一个数就是 `num_new_tokens`。token 不会被当成独立的任务来排队，它只是分配计算资源的单位。

### 2. 每一步先确定 Token Budget

`schedule()` 的第一件事，是把预算设成上限 `max_num_scheduled_tokens`。它默认等于启动参数 `--max-num-batched-tokens`：

| 显卡 | 在线服务 | 离线推理 |
|---|---:|---:|
| H100、H200 等 | 8192 | 16384 |
| 显存 160 GB 以上的卡 | 16384 | 16384 |
| A100 等其他卡 | 2048 | 8192 |

Table: `max_num_batched_tokens` 的默认值（v0.35.0）

它是计算额度，不是请求数：这一步所有请求新算的 token 加起来，不能超过它。

### 3. 每个请求有多少 token 还没算

#### 3.1 两个计数：有多少个，算过多少个

Scheduler 用两个数描述一个请求：

- **`num_tokens_with_spec`**：到现在为止，这个请求**已经有**多少个 token。它等于 `len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)`，也就是 prompt、已生成的 token、待验证的 draft token 三者之和。
- **`num_computed_tokens`**：其中**已经算过**多少个，也就是 KV 已经写进 block 的个数。

两者之差，就是已经有了、但还没算过的 token，这一步要算的就是它们：

$$
\text{num\_new\_tokens} = \text{num\_tokens\_with\_spec} - \text{num\_computed\_tokens}
$$

#### 3.2 跟着 R1 看两个数怎样变化

R1 的 prompt 有 5 个 token，走 4 步：

![R1 的两个计数怎样逐步变化：每一步算哪几个 token，采样出哪一个](/img/in-post/scheduler-batch-and-fairness-r1-counters.svg)

**说明**：

- **step 1 算 5 个，采样出 g1**。g1 追加进 `output_token_ids`，`num_tokens_with_spec` 从 5 变成 6。
- **step 2 只算 g1**。前 5 个的 KV 已经在 block 里，不用再算。采样出 g2，后面两步也一样。
- **step 4 之后结束**。g4 是第 4 个新 token，`check_stop()` 发现该停了，它就不用再算。

**`num_tokens_with_spec` 不是最终长度。** 一个请求会生成多少 token，谁也不知道，Scheduler 也不需要知道。该不该停，每次采样之后才判断：生成了 EOS 或 stop token，或者长度到了 `max_tokens`。

#### 3.3 Prefill、Decode、投机解码，只是差值不同

请求处在什么阶段，只体现在两个数的差上：

| 请求在做什么 | `num_tokens_with_spec` | `num_computed_tokens` | 差 |
|---|---:|---:|---:|
| 刚到，prompt 2050 个 token | 2050 | 0 | 2050 |
| Chunked Prefill 走到一半 | 2050 | 1024 | 1026 |
| 普通 Decode | 101 | 100 | 1 |
| Speculative Decoding，带 4 个 draft token | 105 | 100 | 5 |

Table: 四种请求在 Scheduler 眼里只是差值不同

普通 Decode 差的那 1 个，就是上一步刚采样出来的 token。投机解码再加上 $$k$$ 个 draft token，差 $$1 + k$$ 个。

所以 `schedule()` 里没有 prefill 阶段，也没有 decode 阶段，源码开头的注释写得很直接：每一步都让 `num_computed_tokens` 去追 `num_tokens_with_spec`。Prefill 和 Decode 仍然是分析性能时很有用的概念，只是 Scheduler 不需要为它们准备两套算法。

#### 3.4 async scheduling：上一步的结果还没回来，差几个

async scheduling 默认开启：上一步还在 GPU 上时，就要排下一步。这时新 token 还没有回来，`num_tokens_with_spec` 没有加 1，直接相减会得到 0。

所以多一个数 `num_output_placeholders`，记着「已经调度、结果还没回来」的 token 有几个：

```python title='schedule() 里 num_new_tokens 的计算'
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```

拿一个 Decode 请求代进去：

| 时刻 | `num_tokens_with_spec` | `num_output_placeholders` | `num_computed_tokens` | 算出来 |
|---|---:|---:|---:|---|
| 排第 N 步 | 101 | 0 | 100 | 101 + 0 − 100 = 1 |
| 第 N 步排完，还在 GPU 上，排第 N+1 步 | 101 | 1 | 101 | 101 + 1 − 101 = 1 |
| 第 N 步的结果回来，排第 N+2 步 | 102 | 1 | 102 | 102 + 1 − 102 = 1 |

Table: async scheduling 下的三个数：结果没回来，照样算出 1 个

`num_computed_tokens` 在 `schedule()` 排完时就往前加，不等 GPU 算完。Scheduler 只要知道「有 1 个」就能排；这个 token 具体是几，由 Worker 自己接上，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#三异步调度gpu-算这一步时cpu-排好下一步)。同步调度时，`num_output_placeholders` 一直是 0。

### 4. 这一步给它几个

算出来的 `num_new_tokens` 还要经过几道截断：

$$
\text{num\_new\_tokens} \leftarrow \min(\text{num\_new\_tokens},\ \text{long\_prefill\_token\_threshold},\ \text{剩余预算},\ \text{模型长度允许的})
$$

| 上限 | 限制什么 |
|---|---|
| `long_prefill_token_threshold` | 单个请求一步最多拿多少。默认是 0，不启用，见[第三章第 4 节](#4-long_prefill_token_threshold) |
| 剩余预算 | 前面的请求拿走以后，还剩多少 |
| 模型长度允许的 | 不能算到 `max_model_len` 之外，还要给新采样的 token 留 1 个位置：`max_model_len − num_computed_tokens − 1`。例如上限 4096，已经算过 4092 个，带 4 个 draft token 时差 5 个，只能给 4096 − 4092 − 1 = 3 个 |

Table: num_new_tokens 的三道上限

分到之后从预算里扣掉，再看下一个请求：

```python title='schedule() 里预算的扣除'
token_budget -= num_new_tokens
```

截断的结果如果是 0，就跳过这个请求，继续看后面的，而不是停下来等它。例如 async scheduling 下，一个请求在途的那几步已经够它到长度上限，这一步就没有可算的，排在它后面的请求照样往前走。

### 5. 代入例子：step 3 的 7 个 token 怎样分完

![step 3：预算从 7 减到 0，空闲 block 从 2 减到 0，7 个 token 对应 7 个写入位置](/img/in-post/scheduler-batch-and-fairness-step3-ledger.svg)

**说明**：

- **先排 running**。R1 到 R4 都在生成，`num_new_tokens` 各是 1，用掉 4 个。
- **再排 waiting**。R0 刚到，prompt 的 3 个 token 都没算过，剩余预算正好 3 个。
- **每排一个，都要问一次 block**。R3 的 block 5 已经写满，要一个新的；R0 刚来，也要一个。R1、R2、R4 手里的 block 还有空位，不用要。
- 预算和 block 这一步同时用完。下一步 R2 的 block 4 也满了，麻烦就来了，见[第六章](#六admission-control-与-preemptionkv-cache-不够怎么办)。

### 6. 真实规模

预算换成 512，请求换成 A（长 prompt，还有 400 个没算）、B 和 C（Decode，各 1 个）、D（刚到，prompt 300）。做法完全一样，A、B、C 用掉 402，剩下的 110 给 D：

{% include anim.html name="scheduler-batch-and-fairness-budget-steps" title="schedule() 两个循环依次扣减 512 的 Token Budget 的逐步演示（A 400、B 1、C 1、D 110）" %}

再看 Llama-3-70B。8 张 H100，预算是默认的 8192，500 个请求正在生成，又来了 4 个 2050 token 的 prompt：

| 顺序 | 请求 | 分到 | 剩余预算 |
|---|---|---:|---:|
| running | 500 个 Decode，各 1 个 | 500 | 7692 |
| waiting | 前 3 个新请求，各 2050 个 | 6150 | 1542 |
| waiting | 第 4 个新请求 | 1542，下一步再算 508 | 0 |

Table: Llama-3-70B 上一步 8192 个 token 的分配

500 个正在生成的请求只用了预算的 6%。预算主要是给 prompt 用的。

### 7. Scheduler 的核心源码逻辑

#### 7.1 完整流程：先走 running，再走 waiting

一次 `schedule()` 就是两个循环：先走一遍 running，再走一遍 waiting。它们不是「Decode 循环」和「Prefill 循环」，而是「已经接纳的」和「还在等的」，两边做的事一样：算出 `num_new_tokens`，截到剩余预算，去要 block。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330, "nodeSpacing": 30, "rankSpacing": 34}}}%%
%% 图：一次 schedule() 的完整流程：从定预算到产出 SchedulerOutput，各步对应的章节
flowchart TB
    S["<b>定这一步的 token 预算（第四章）</b><br/>token_budget = max_num_scheduled_tokens"]
    subgraph RunLoop["1. 遍历 running（Decode、没算完的 Prefill）"]
        L{"还有 running，<br/>且预算 > 0？"}
        N["<b>算 num_new_tokens（第三、四章）</b><br/>= num_tokens_with_spec<br/>+ num_output_placeholders<br/>− num_computed_tokens<br/>• 再截到阈值、剩余预算、模型长度"]
        A["<b>allocate_slots() 要 block</b>"]
        P["<b>抢占一个 running（第六章）</b><br/>• FCFS 取队尾，PRIORITY 取最不优先的<br/>• 归还全部 block，num_computed_tokens = 0<br/>• 放回 waiting，FCFS 在队首"]
        U["<b>记入本步</b><br/>• token_budget −= num_new_tokens<br/>• 加入 scheduled_running_reqs"]
    end
    W0{"本步<br/>抢占过？"}
    subgraph WaitLoop["2. 遍历 waiting（新请求、被抢占的请求）"]
        W1{"名额未满、预算 > 0、<br/>队列不空？"}
        W2["<b>看队首请求（第三章）</b><br/>• 还不能调度的先跳过<br/>• 查 Prefix Cache，命中的不用算<br/>• 剩下的截到阈值和剩余预算"]
        W3["<b>allocate_slots() 要 block</b><br/>整条要放得下，并留出 watermark"]
        W4["<b>接纳</b><br/>• status = RUNNING，移入 running<br/>• token_budget −= num_new_tokens"]
    end
    OUT["<b>产出 SchedulerOutput（第五章）</b><br/>• 谁跑、跑几个 token、block 在哪<br/>• 新请求带全量，老请求只带增量"]
    UPD["<b>执行后更新，进入下一步</b><br/>• num_computed_tokens 往前走<br/>• 到终态的请求释放 KV"]
    S --> L
    L -->|"是"| N
    N -->|"为 0：跳过"| L
    N -->|"大于 0"| A
    A -->|"分到"| U
    U -->|"下一个"| L
    A -->|"分不到"| P
    P -->|"再试"| A
    P -->|"抢到的是它自己"| W0
    L -->|"否"| W0
    W0 -->|"否"| W1
    W0 -->|"是：不接纳新请求"| OUT
    W1 -->|"是"| W2 --> W3
    W3 -->|"分到"| W4 -->|"下一个"| W1
    W3 -->|"分不到：停止接纳"| OUT
    W1 -->|"否"| OUT
    OUT --> UPD
    UPD -.->|"重新定预算"| S
    classDef budget fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef mem fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef bad fill:#ffebee,stroke:#c62828,color:#5a1a1a
    classDef out fill:#ffffff,stroke:#a9b6c4,color:#243447
    class S,N,U,W2,W4 budget
    class A,W3 mem
    class P bad
    class OUT,UPD out
```

**说明**：

- **定预算**（本章[第 2 节](#2-每一步先确定-token-budget)）：预算是一个每步重置的局部变量，边分边减；它管「这一步算多少」，不管「能不能装下」。
- **先推进 running**（[第二章](#二continuous-batching为什么-batch-必须动态变化)）：已经接纳的请求先拿预算和 block，新来的只能用剩下的。这是 TPOT 平稳的前提，它们不会被后来的请求饿死。
- **分到 block 吗**（[第一章](#2-两种资源两个问题)）：这是最重要的一个分叉。预算和 KV 是两个独立的约束，预算有余而 block 不够是常态。
- **剩余预算分给 waiting**（[第三章](#三chunked-prefill为什么一个-request-也不能一次吃完)）：新请求先查 Prefix Cache，命中的 token 一个都不用算；剩下的按预算切块，一条长 prompt 因此分几步走完。
- **抢占**（[第六章](#六admission-control-与-preemptionkv-cache-不够怎么办)）：代价是丢掉已经算好的 KV、下次重算。所以本步一旦抢占过，就不再接纳新请求，否则刚腾出来的 block 马上又被占走。
- **产出 `SchedulerOutput`**（[第五章第 4 节](#4-scheduleroutput调度完成后发生什么)）：它是控制面交给数据面的唯一载荷，全是整数和列表。
- **执行后更新**（本章[第 3 节](#3-每个请求有多少-token-还没算)）：`num_computed_tokens` 决定下一步这个请求还要推进多少。

#### 7.2 源码主干

真实的函数有一千多行，要处理多模态、LoRA、外部 KV 等情况。去掉这些，主干是这样的：

```python title='vllm/v1/core/sched/scheduler.py：schedule() 的主干'
def schedule(self):
    token_budget = self.max_num_scheduled_tokens
    preempted_reqs = []

    # ① running：已经接纳的请求
    req_index = 0
    while req_index < len(self.running) and token_budget > 0:
        request = self.running[req_index]
        num_new_tokens = (                 # ② 还差几个
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens
        )
        if 0 < long_prefill_token_threshold < num_new_tokens:
            num_new_tokens = long_prefill_token_threshold
        num_new_tokens = min(num_new_tokens, token_budget)
        if num_new_tokens == 0:
            req_index += 1
            continue

        # ③ 分不到 block 就抢占，直到分到，或者抢到自己
        while True:
            new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens)
            if new_blocks is not None:
                break
            if self.policy == SchedulingPolicy.PRIORITY:
                victim = max(self.running, key=lambda r: (r.priority, r.arrival_time))
                self.running.remove(victim)
            else:
                victim = self.running.pop()
            self._preempt_request(victim)
            preempted_reqs.append(victim)
            if victim == request:
                break
        if new_blocks is None:
            break

        token_budget -= num_new_tokens
        req_index += 1

    # ④ waiting：只有本步没有抢占过才看
    if not preempted_reqs:
        while self.waiting and token_budget > 0:
            if len(self.running) >= self.max_num_active_reqs:
                break
            request = self.waiting.peek_request()
            computed_blocks, num_computed = self.kv_cache_manager.get_computed_blocks(request)
            num_new_tokens = min(request.num_tokens - num_computed, token_budget)
            new_blocks = self.kv_cache_manager.allocate_slots(
                request, num_new_tokens, num_computed, computed_blocks,
                full_sequence_must_fit=self.scheduler_reserve_full_isl,
                has_scheduled_reqs=bool(self.running),
            )
            if new_blocks is None:
                break                      # ⑤ 只停止接纳，不抢占别人
            self.waiting.pop_request()
            self.running.append(request)
            request.status = RequestStatus.RUNNING
            token_budget -= num_new_tokens

    return SchedulerOutput(...)
```

和上面的流程图对着看：

- **① 和 ④ 是两个循环**，条件里都有 `token_budget > 0`，预算用完就停。
- **② 是第 3 节的差值**，紧接着的几行是第 4 节的截断。waiting 里的新请求不用减：它的 `num_computed_tokens` 是 0，要算的是总数减去 Prefix Cache 命中的。
- **③ 和 ⑤ 都是 `allocate_slots()` 返回 `None`**，处理不同：running 抢占一个请求再试，waiting 直接退出循环。

> [!NOTE] PRIORITY 策略的两处不同
>
> 上面的代码没有写出来：被抢占的请求如果本步已经排过，分给它的 token 会退回预算；请求抢到了自己，会接着看后面的请求，不会就此结束。

#### 7.3 每次「要 block」，KVCacheManager 做了什么

流程图里只写了「要 block」。把 KVCacheManager 和 BlockPool 补上，一次 `schedule()` 是这样的，蓝色是 Scheduler 自己的步骤，橙色是对 KVCacheManager 的调用：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：一次 schedule() 里 Scheduler、KVCacheManager 与 BlockPool 的交互：先排 running、block 不够就抢占，再接纳 waiting
flowchart TB
    S["<b>Scheduler.schedule()</b><br/>token_budget = max_num_scheduled_tokens"]
    R["<b>取 running 队列下一个请求</b><br/>num_new_tokens 截到剩余预算"]
    A["<b>KVCacheManager.allocate_slots()</b><br/>BlockPool.get_new_blocks()：空闲 block 够吗？"]
    P["<b>Scheduler._preempt_request()</b><br/>• KVCacheManager.free() → BlockPool.free_blocks()<br/>• ref_cnt − 1，请求放回 waiting（FCFS 在队首）"]
    OK["<b>记入本步</b><br/>token_budget −= num_new_tokens"]
    W["<b>取 waiting 队首请求</b><br/>running 数未到 max_num_active_reqs"]
    G["<b>KVCacheManager.get_computed_blocks()</b><br/>查 BlockPool 的 hash → block 表，得到命中的 block"]
    A2["<b>KVCacheManager.allocate_slots()</b><br/>• 命中的 block touch：ref_cnt + 1<br/>• 其余 token 要新 block：够吗？"]
    OUT["<b>打包 SchedulerOutput</b><br/>交给 Executor"]

    S --> R
    R --> A
    A -->|够| OK
    A -->|不够| P
    P -->|重试| A
    OK -->|还有 running 请求且有预算| R
    OK -->|"running 排完，本步无抢占"| W
    OK -->|"running 排完，本步有抢占"| OUT
    W --> G
    G --> A2
    A2 -->|够，下一个 waiting 请求| W
    A2 -->|不够 / 预算用完| OUT

    classDef sched fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef kv fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class S,R,OK,W,OUT,P sched
    class A,G,A2 kv
```

**说明**：

- **先排 running**：每个请求要到 block，才能记入本步；空闲 block 不够，就让一个请求退出来，把 block 让给别人，再重试。
- **再排 waiting**：先查 Prefix Cache，命中的部分不再算，只给剩下的 token 要新 block。本步发生过抢占，就不接纳新请求。
- `BlockPool.*` 是这些调用最终落到的操作。block 的布局、hash 和驱逐见[《KV Cache》](/kv-cache-memory-core.html)。

### 8. 另一个上限：`max_num_seqs`

#### 8.1 预算和 `max_num_seqs`，哪个先到

预算限制「本步算多少 token」。计算这一侧还有第二个上限 `max_num_seqs`，限制**同时处于 running 的请求个数**：waiting 循环每次接纳新请求之前都会检查，达到就停。

两个上限卡住的是 batch 的不同维度，先碰到哪一个，取决于请求的形态。以 A100 的默认值为例，预算 2048，`max_num_seqs` 256：

| 场景 | running 请求构成 | 本步 token 数 | 先碰到哪个上限 | 后果 |
|---|---|---:|---|---|
| Prefill 为主 | 4 个新请求，prompt 各 1000 | 2048 | **Token Budget**：前两个各拿 1000，第三个只拿 48，第四个本步进不来 | running 只有 3 个，远未到 256；GPU 算力被打满 |
| Decode 为主 | 256 个请求都在 Decode，各 1 个 | 256 | **max_num_seqs**：第 257 个请求即使有 KV、预算还剩 1792 也进不来 | 预算只用了 12.5%，GPU 的算力用不满，时间花在读显存上 |
| 混合 | 200 个 Decode + 1 个 Prefill 1800 | 2000 | 都没碰到；再来一个 prompt 300 的请求只能拿 48 | 典型的 Mixed Batch，长 Prefill 被自然切成 chunk |

Table: Token Budget 与 max_num_seqs 哪个先生效

**Decode 为主的在线服务，决定 batch 大小的往往是 `max_num_seqs` 或 KV，不是预算**。每个 Decode 请求只消耗 1 个 token 的预算，却占掉一个名额，还长期占着 KV。

#### 8.2 调大 `max_num_seqs` 之前，先算 KV 装得下几个

名额放开了，KV 装不下，结果就是第六章要讲的抢占。拿 Llama-3-70B 算一下，8 张 H100，每卡留 50 GiB 给 KV，请求是 2050 个 token 的 prompt 加 300 个输出：

1. 每个 token 的 KV：80 层 × 8 个 KV head × 128 维 × 2（K 和 V）× 2 字节 = 320 KiB，分到 8 张卡，每卡 40 KiB。
2. 每个 block 放 64 个 token：64 × 40 KiB = 2.5 MiB。
3. 池子里的 block 数：50 GiB ÷ 2.5 MiB = 20,480 个。
4. 一个请求最后要占：⌈(2050 + 300) ÷ 64⌉ = 37 个。
5. 最多同时放：20,480 ÷ 37 ≈ 553 个请求。

H100 的默认名额是 1024，比 553 大，所以先碰到的是 KV。

> [!NOTE] 只想少放几个请求进来，用 max_num_active_seqs
>
> `max_num_seqs` 还决定 Model Runner 预留多大的缓冲区、编译哪些 CUDA Graph。`max_num_active_seqs` 只降低能进 running 的请求数，不改变这些。默认不设，两者相等。

## 五、Mixed Batch：为什么 Prefill、Decode 与 Speculative 可以共存？

### 1. Mixed Batch 并不是三种 Batch 拼起来

vLLM 没有定义一种叫 `MixedBatch` 的类型，也不会先各自组出 Prefill Batch、Decode Batch、Speculative Batch 再拼起来。它只有一份预算，每个请求按自己差多少去拿：

![Mixed Batch 是同一份预算下的统一分配](/img/in-post/scheduler-mixed-batch-one-budget.svg)

例如预算 512，四个请求各处在不同的状态：

| 请求 | 本步 token | 在做什么 | 含义 |
|---|---:|---|---|
| A | 256 | Prefill | 长 prompt 的一个 chunk |
| B | 1 | Decode | 生成下一个 token |
| C | 5 | Speculative Decode | 1 个正常的 token + 4 个 draft token |
| D | 250 | Prefill | 新请求开始 Prefill |
| **合计** | **512** | | |

Table: 一步 512 预算里 Prefill、Decode、Speculative 共存

### 2. Speculative Decoding 为什么可以自然融入

普通 Decode 一步推进 1 个 token，投机解码希望一步推进 $$1 + k$$ 个。对 Scheduler 来说两者走的是同一条计算链：读出 `num_tokens_with_spec` 和 `num_computed_tokens`，相减，再被预算截一次。差别只在前一个数上，多了 `spec_token_ids` 的长度。

所以不需要另写一套 Speculative Scheduler。这背后的设计是：**上层优化可以改变一个请求一步想推进多少 token，不需要改变 Scheduler 分配资源的方式。** draft token 从哪来、怎样验证、KV 怎样回滚，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#七投机解码一步产出多个-token)。

### 3. 到了 GPU 上，就是一条序列

只看上面的 A、B、C，三个请求一共 262 个 token：

![一步 Mixed Batch 的 token 构成](/img/in-post/scheduler-mixed-batch-tokens.svg)

A 的 256 个是一个 chunk，B 的 1 个是普通 Decode，C 的 5 个是 1 个正常 token 加 4 个 draft token。拼在一起就是一条 262 个 token 的序列，`query_start_loc = [0, 256, 257, 262]` 记着谁从哪开始。GPU 只对这条序列跑一次 forward；attention 靠 `query_start_loc` 和 `seq_lens` 知道每段属于谁、各自要看多长的上下文。

### 4. SchedulerOutput：调度完成后发生什么？

Scheduler 不会自己去跑模型。它把结果装进一个 `SchedulerOutput`，交给执行层。还是用 A、B、C 这 262 个 token 的例子：

![SchedulerOutput 装了什么，执行层拿它做什么](/img/in-post/scheduler-output-to-runner.svg)

**`SchedulerOutput` 是一份「这一步算什么」的清单**，没有张量，也没有 attention 相关的东西：

- `num_scheduled_tokens`：每个请求这一步推进多少，这里是 `{A: 256, B: 1, C: 5}`；
- `total_num_scheduled_tokens`：加起来一共多少，这里是 262；
- `scheduled_new_reqs` / `scheduled_cached_reqs`：第一次进来的请求，和被抢占后恢复的请求，带完整的 prompt token 和 block id；上一步就在跑的，只带这一步新分配的 `new_block_ids`；
- `scheduled_spec_decode_tokens`：哪些请求带了 draft token；
- `finished_req_ids`：哪些请求已经结束，可以清理。

**执行层拿到以后做三件事**：更新常驻的请求状态，拼出这一步的输入，准备好 attention 需要的信息。然后跑一次 forward、采样，新 token 回到 Scheduler，进入下一步。每一步怎样做，见[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。

### 5. 调度循环跑在哪里：EngineCoreProc 的三个线程与 `step()`

#### 5.1 三个线程：收、算、发

前面几节讲的是一次 `schedule()` 内部怎么分额度。它由谁触发、算完交给谁，要回到 Scheduler 所在的进程看。默认部署下 Scheduler 活在 `EngineCoreProc` 里（进程划分见[《vLLM 整体架构》](/vllm-architecture-overview.html#六进程视图模块跑在哪怎样通信)），这个进程常驻三个线程：

1. **输入线程** `process_input_sockets()`：从 ZMQ 收 API Server 发来的 `EngineCoreRequest`，用 msgspec 解码；新请求在这里就调 `preprocess_add_request()`，经 `Request.from_engine_core_request()` 构造出 Scheduler 用的 `Request`（block hash 也在这时算好），再放进 `input_queue`。解码和构造都不占主线程。
2. **主线程** `run_busy_loop()`：每圈先 `_process_input_queue()` 取空输入队列（没有活时阻塞在这里），把新请求交给 `Scheduler.add_request()`；再 `_process_engine_step()` 调一次 `step()`，把产出的 `EngineCoreOutputs` 放进 `output_queue`。
3. **输出线程** `process_output_sockets()`：从 `output_queue` 取出结果，序列化后经 ZMQ 发回 API Server。

三个线程和前后两个进程的关系是这样的：

![vLLM 默认多进程部署：API Server、EngineCoreProc 与 WorkerProc 的线程和 IPC](/img/in-post/vllm-request-lifecycle-process-view.svg)

> [!NOTE] 都是 Python 线程，拆开为什么有用
>
> Python 线程共用一把 GIL，同一时刻只有一个能执行 Python 代码。但 socket I/O 会释放 GIL，所以收发消息可以和 GPU 前向、主线程上的调度重叠；一部分序列化也能放在 GPU 跑前向的时候做。源码注释里写的就是这个理由。

#### 5.2 主线程一圈：`step()` 的六件事

主线程的栈底永远是 `run_busy_loop() → step()`。把这一段调用栈展开（默认 `MultiprocExecutor`）：

```text title="EngineCoreProc 里的调用栈"
EngineCoreProc                               vllm/v1/engine/core.py
├─ process_input_sockets() 输入线程          ◀─ ZMQ 收 EngineCoreRequest
│  └─ preprocess_add_request() → Request.from_engine_core_request()
├─ run_busy_loop() 主线程
│  ├─ _process_input_queue() → Scheduler.add_request()
│  └─ _process_engine_step() → step()
│     ├─ Scheduler.schedule()                core/sched/scheduler.py
│     │  ├─ KVCacheManager.get_computed_blocks()   core/kv_cache_manager.py
│     │  └─ KVCacheManager.allocate_slots()
│     ├─ MultiprocExecutor.execute_model()   executor/multiproc_executor.py
│     │  └─ collective_rpc() → rpc_broadcast_mq.enqueue()   共享内存广播 ↓
│     ├─ Scheduler.get_grammar_bitmask()     GPU 跑前向时，CPU 算 grammar bitmask
│     ├─ MultiprocExecutor.sample_tokens()   等 worker_response_mq ↑
│     ├─ _process_aborts_queue()             执行期间到的取消先处理
│     └─ Scheduler.update_from_output()      ◀─ ModelRunnerOutput
└─ process_output_sockets() 输出线程         → ZMQ 发 EngineCoreOutputs ↑
```

`step()` 里的顺序：

1. `schedule()` 产出 `SchedulerOutput`。
2. `execute_model(scheduler_output, non_block=True)` 把它广播给每个 Worker，拿到一个 future 就返回，不等前向结束。
3. 趁 GPU 在跑前向，`get_grammar_bitmask()` 在 CPU 上算这一步结构化输出的 bitmask。
4. 等第 2 步的 future，再用 `sample_tokens(grammar_output)` 把 bitmask 发下去、等采样结果；只有 `output_rank` 回传 `ModelRunnerOutput`。等 future 的时候，主线程会顺手处理新到的请求和取消，新请求先进 waiting，下一步就能排。
5. `_process_aborts_queue()` 先处理执行期间到达的取消请求。
6. `update_from_output()` 把采样出的 token 追加到各 `Request`、检查停止条件、释放结束请求的 block，并产出发回前端的 `EngineCoreOutputs`。

#### 5.3 async scheduling：不等结果，先排下一步

上面的 `step()` 是一步接一步的。开启 async scheduling 时（没有不兼容选项时默认开启），主线程换成调 `step_with_batch_queue()`。它多了一个队列 `batch_queue`，放「已经发出去、还没取结果」的步，最多放 `max_concurrent_batches` 个。它由 `async_scheduling_depth` 决定，默认是 2；PP 时再加上多出来的级数。

规则只有一条：**队列没满就先排新的一步，满了才等最早那一步的结果。** 从空队列开始走三圈：

| 第几圈 | 进来时队列里有 | 先排哪一步 | 然后 |
|---|---|---|---|
| 1 | 空 | step 1 | 只有 1 个，没满，直接返回 |
| 2 | step 1 | step 2 | 满了，等 step 1 的结果，`update_from_output()` |
| 3 | step 2 | step 3 | 满了，等 step 2 的结果，`update_from_output()` |

Table: batch_queue 里的步怎样进出（最多 2 步在途）

从第 2 圈起，GPU 还在跑第 N 步，Scheduler 已经排好了第 N+1 步。[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#三异步调度gpu-算这一步时cpu-排好下一步)那张同步与异步的对照图，下半部分靠的就是这个队列。

#### 5.4 结果回来以后，更新什么

`schedule()` 排完一步，就把「算过多少个」往前加了，不等 GPU 算完。所以排下一步不必等结果。那为什么还要把 `ModelRunnerOutput` 交回 Scheduler？因为有几件事，只有看到选出的 token 才知道：

| `update_from_output()` 做什么 | 有什么用 |
|---|---|
| 把新 token 追加到 `output_token_ids` | Scheduler 手里的请求状态要完整；block 写满时，也要用它算 hash，登记到 prefix cache |
| `check_stop()` 判断该不该停 | 停了的请求以后不再排 |
| 归还已结束请求的 block | 等着的请求才有地方放 KV |
| 投机解码：按猜错的个数，减小 `num_computed_tokens` | 猜错的 token 不算数，从对的地方接着算 |
| 结构化输出：`accept_tokens()` 让语法往前走 | 下一步的 bitmask 从新的位置算起。async scheduling 下，这一项真的要等：下一步可以先排、先跑 forward，采样要等上一步的 token 回来 |

Table: update_from_output() 更新什么，有什么用

长 prompt 切成多个 chunk 时，中间的 chunk 不选 token，所以不需要等结果：Scheduler 自己加过数，就能接着排下一个 chunk。

async scheduling 下，结果晚一步才到，要多做一次更正。例如第 N 步选出了 EOS，可第 N+1 步已经排好发出去了。Scheduler 收到第 N 步的结果，把请求标为结束；等第 N+1 步的结果回来，发现这个请求已经结束，就把多算的那个 token 丢掉。

不管哪种方式，Scheduler 都只碰整数。`execute_model()` 之后的事——`SchedulerOutput` 怎样在 Worker 里变成张量、`sample_tokens()` 在 Worker 那一侧等的是哪一个同步点——在[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。

## 六、Admission Control 与 Preemption：KV Cache 不够怎么办？

> **如果 KV Cache 已经没有足够空间了怎么办？[^q4]**

### 1. 同样是分不到 block，两种请求的处理不同

每个请求一边生成，一边要更多的 block。block 不够时怎么办，取决于是谁在要：

| | 还在 waiting 的请求 | 已经在 running 的请求 |
|---|---|---|
| 为什么要 block | 想进来，要放 prompt 的 KV | 正在生成，手里的 block 写满了 |
| 分不到怎么办 | 停止接纳，留在队里等下一步 | 抢占一个 running 请求，拿它的 block |
| 会影响别人吗 | 不会 | 会，被抢占的请求要重算 |
| 叫什么 | Admission Control | Preemption |

Table: waiting 与 running 分不到 block 时的不同处理

**waiting 里的请求永远不会触发抢占。** 新请求不值得让别人丢掉已经算好的 KV；正在生成的请求不同，它不拿到 block 就一步也走不了，而别人不退出，block 也不会自己空出来。

### 2. Admission Control：接纳前检查什么

#### 2.1 依次过哪几道检查

waiting 循环对每个请求依次检查：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：一个 waiting 请求从队首到 running 要过的检查：有的跳过它，有的停止本步的接纳
flowchart TB
    A{"名额未满，<br/>预算还有剩？"}
    B{"它现在能调度吗？<br/>（grammar、外部 KV、LoRA）"}
    C["<b>查 Prefix Cache</b><br/>命中的 token 不用算"]
    D{"剩下的整条都放得下，<br/>并留出 watermark？"}
    OK["<b>进入 running</b><br/>• 只按这一步要算的 token 分配 block<br/>• 从预算里扣掉"]
    STOP["<b>停止接纳</b><br/>本步不再看后面的请求"]
    SKIP["<b>跳过它</b><br/>本步末放回队里原来的位置"]
    A -->|"否"| STOP
    A -->|"是"| B
    B -->|"否"| SKIP -->|"看下一个"| A
    B -->|"是"| C --> D
    D -->|"否"| STOP
    D -->|"是"| OK -->|"看下一个"| A
    classDef budget fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef mem fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef wait fill:#fff5e6,stroke:#d79a45,color:#5a3a0e
    class A,B,OK budget
    class C,D mem
    class STOP,SKIP wait
```

**说明**：没通过检查有两种结果，差别在于原因出在谁身上。

- **跳过**：原因在这个请求自己，例如它的 grammar 还没编译完。后面的请求不受影响，接着看。
- **停止接纳**：名额、预算或 block 不够了，这些是大家共用的。这时不会越过它去找一个更小的请求，所以排在队首的长请求不会一直被后来的短请求插队。

#### 2.2 为什么要看整条放不放得下

有了 Chunked Prefill，一个请求第一步只需要第一个 chunk 的 block。只看第一个 chunk 会放进太多请求。例如 block 放 64 个 token，池子里还空 250 个 block，来了一个 32768 token 的 prompt：

- 第一个 chunk 是 8192 个 token，只要 128 个 block，看起来放得下；
- 整条要 512 个 block，算到一半必然卡住，然后开始抢占，前面算的都可能白费。

`scheduler_reserve_full_isl` 就是这个检查，默认打开：整条要 512 个，空闲只有 250 个，不接纳。它**只检查，不预留**，block 仍然是每步要多少分多少，所以接纳以后仍然可能被别人用掉，抢占不会因此消失。

**代入 R0**：step 3 时它整条有 3 个 token，要 $$\lceil 3/4 \rceil = 1$$ 个 block，池子里正好还有 1 个，于是被接纳。下一步 R2 就不够了。

### 3. Watermark：给 KV Cache 留一点余量

#### 3.1 接纳时多留几个 block

上面的情形叫反复抢占：接纳一个新请求，把 KV 用到几乎耗尽，下一步 running 里的请求要新 block，刚进来的立刻被赶出去；腾出的 block 又被下一个新请求占走。系统在「接纳 → 抢占 → 再接纳」之间来回，每一步都在重复计算。

办法是接纳时多留一点：

![KV Cache block 的 Watermark 分区](/img/in-post/scheduler-watermark.svg)

$$
\text{需要的空闲 block} = \text{这个请求要的} + \lfloor \text{watermark} \times \text{block 总数} \rfloor
$$

- **只对接纳起作用**。running 里的请求要 block 时可以用到最后一个。余量就是留给它们的。
- **running 是空的就不管它**。没有别人要用，留着没有意义。
- **默认是 0，不留**。

#### 3.2 代入例子：`watermark` 设成 0.15

池子一共 8 个 block（7 个能用的，加上不分给请求的 block 0），要留 $$\lfloor 0.15 \times 8 \rfloor = 1$$ 个：

![watermark 留 1 个 block：R0 到 step 5 才接纳，但不会被抢占](/img/in-post/scheduler-batch-and-fairness-watermark-example.svg)

**说明**：

- **step 3**：R0 要 1 个，再留 1 个，需要 2 个空闲 block。这时只有 1 个，不接纳。
- **step 4**：R2 是 running 里的请求，不受 watermark 限制，拿走最后 1 个。没有人被抢占。
- **step 5**：R1 已经结束，还了 2 个 block，正好够，R0 进来。
- R0 一共少算了 9 − 6 = 3 个 token，代价是首 token 从 step 3 推迟到 step 5。

真实规模下，Llama-3-70B 的 20,480 个 block 设 0.01，就是留 204 个，够 204 个正在生成的请求各再要一个。怎样选这个值，见[《线上调优》](/tuning-from-symptoms-to-parameters.html#4-抢占显存不够时算过的要重算)。

### 4. Preemption：running 里的请求缺 block

#### 4.1 过程：R2 缺一个 block，R0 退出来

R2 在 step 4 要一个新 block，池子已经空了。整个过程是这样的：

![step 4 抢占 R0 的四个时刻：池子满、R0 归还 block 2、R2 拿走、step 5 重算](/img/in-post/scheduler-batch-and-fairness-preempt-example.svg)

#### 4.2 抢谁

取决于调度策略 `policy`：

- **FCFS（默认）**：`self.running.pop()`，取 running 列表末尾、最晚加入的那个。它算过的通常最少，丢掉的代价小；已经跑了很久的请求也不会被反复抢占。
- **PRIORITY**：取 `(priority, arrival_time)` 最大的，也就是优先级最低、其中最晚到的。`priority` 由请求携带，数值越小越优先。

**真正缺 block 的是谁，和抢谁没有关系**。例子里缺的是 R2，退出的是 R0。如果队尾正好是缺 block 的请求自己，它就把自己赶出去。

#### 4.3 丢掉什么，留下什么

抢占的动作都在 `_preempt_request()` 里：

```python title='_preempt_request() 的主干'
def _preempt_request(self, request, ...):
    self._free_request_blocks(request)          # 归还全部 block
    self.encoder_cache_manager.free(request)    # 多模态请求的 encoder 输出也归还
    request.status = RequestStatus.PREEMPTED
    request.num_computed_tokens = 0             # 之后要重新计算
    request.spec_token_ids = []
    request.num_preemptions += 1
    self.waiting.prepend_request(request)       # FCFS 插到队首
```

抢占不会删掉请求：已经生成的 token 保留，也已经发给了用户；丢掉的只是 KV。恢复时把 prompt 和已生成的 token 一起重算，R0 就是 3 + 1 = 4 个。

#### 4.4 放回哪里

- **FCFS 插到队首**，不是队尾，这样能尽快恢复，不会长时间得不到处理。
- **PRIORITY 的队列是堆**，`prepend_request` 等同 `add_request`，按 `(priority, arrival_time)` 排到自己的位置，不保证在队首。

> [!NOTE] Java 经验参照：抢占是丢掉已经做完的工作
>
> 「抢占」这个词容易让人想到线程被调度器换下去——线程的现场被保存，下次接着跑，代价只是一次上下文切换。这里完全不同：被抢占的请求**没有现场可保存**，它已经算出来的 KV 全部归还，恢复时要从头再算一遍。更接近的类比是数据库里长事务被回滚后重做，或者乐观锁冲突后的重试：已完成的工作被丢弃，代价与已经做了多少成正比。两处差别还要补上——这里没有冲突检测，抢占的触发条件只是「显存不够」；而且默认的 FCFS 策略下，被丢的请求插到队头而不是队尾，所以它不会被反复饿死，但也意味着系统更容易在「抢占 → 立刻恢复 → 再抢占」之间震荡，这就是上一节 Watermark 要处理的问题。

### 5. 重算有多贵

#### 5.1 归还的 block 还可能命中

抢占一次就释放全部 KV，恢复时要把整条序列重新算一遍。但归还的 block 不会马上清空：写满过的 block 还留着 hash，在被别人拿走之前，仍然能被 Prefix Cache 命中。

![Prefix Cache 命中降低重算成本](/img/in-post/scheduler-prefix-hit-recompute.svg)

#### 5.2 抢占 D，只重算 14 个 token

小例子里 R0 只有 3 个 token，没有写满过 block，所以一个也命不中。下面换一组数字，把抢占、重新入队、命中和重算放在一起看：

- **池子**：一个 block 放 16 个 token，开始时空闲 5 个，watermark = 0，关闭 async scheduling。
- **A、B、C**：已经在 Decode。A 只占 1 个 block，step 3 生成最后一个 token。
- **D**：新到的请求，prompt 有 60 个 token，要 $$\lceil 60/16 \rceil = 4$$ 个 block。

图例：P(n) = Prefill n 个 token；D = Decode 1 个 token；× = 已被抢占，不在 running；– = 已完成。

| step | A | B | C | D | 空闲 block | 这一步发生了什么 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | D | D | D | P(60) | 5→1 | waiting 循环接纳 D，一次 Prefill 完<br>占 4 个（60 token 落在第 4 个 block 内） |
| 2 | D | D | D | D | 1→0 | B 生成的 token 跨入新 block，再占 1 个 |
| 3 | D | D | D | × | 0→4 | C 跨 block 时 allocate 失败 → 牺牲 running 队尾的 D（LIFO）<br>D 释放 4 个（0→4），C 拿 1 个（→3）<br>本步有抢占，waiting 队列不再接纳<br>A 完成，释放 1 个（→4） |
| 4 | – | D | D | P(14) | 4→0 | D 在 waiting 队首被重新接纳：<br>62 token 中前 48 命中 Prefix Cache<br>（3 个写满的 block 还在池里），只重算 14 个 |
| 5 | – | D | D | D | 0→0 | B、C、D 都在 Decode；空闲为 0，<br>下一个跨 block 的请求就会再次触发抢占 |

Table: A、B、C、D 四个请求的抢占与恢复逐步表

**说明**：

* step 3 中真正缺 block 的是 C，但牺牲者是 D——FCFS 下 `self.running.pop()` 取的是最晚进入 running 的请求，与谁触发了失败无关；
* step 3 抢占发生后，即使预算还剩很多、waiting 里还有别的新请求，第二个循环也不会执行（`if not preempted_reqs`）；
* step 4 中 D 重算多少，分三步算：
  1. 现在一共有 60 个 prompt token + step 1、2 生成的 2 个 = 62 个；
  2. 写满过的 block 有 ⌊61 ÷ 16⌋ = 3 个（step 2 结束时算过 61 个），它们的 hash 还在 BlockPool 里，命中 3 × 16 = 48 个（怎样命中见[《KV Cache》](/kv-cache-memory-core.html)）；
  3. 剩下 62 − 48 = 14 个要重算，`num_new_tokens = 14`；
* step 5 空闲 block 归零，说明 step 4 的接纳已经把 KV 用到了底。第 3 节的 watermark 就是为了在 step 4 拒绝这次接纳。

{% include anim.html name="scheduler-batch-and-fairness-preempt-steps" title="step 1–4 中抢占 D、倒序归还 block、前缀命中后只重算 14 个 token 的逐步演示（block = 16，只画 10 个 block）" %}

#### 5.3 step 3 前后，D 的状态变了哪些

![抢占 D 前后的三个请求容器与 Request D 的字段](/img/in-post/scheduler-preempt-queues.svg)

**说明**：

* 左右两栏是上表 step 3 抢占 D 之前和之后，图里另外放了两个请求：E 在 `waiting` 里排队；F 的状态是 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`，也在 `waiting` 里，同时记在 `deferred_waiting` 中；
* 三个容器都只存 `Request` 的引用，抢占就是把 D 的引用从 `running` 队尾搬到 `waiting` 下标 0；
* `num_tokens` 不变，已经生成的 2 个 token 还在；`num_computed_tokens` 归零，所以恢复时要推进的是 62 个 token；
* D 的 4 个 block 从 `req_to_blocks` 摘下、还给 `BlockPool`，前 3 个写满的 block 在被别人占用之前 hash 仍能查到，这就是 step 4 命中的 48 个 token。

#### 5.4 为什么选重算

处理被抢占的 KV，一般有三种办法：

| 策略 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| Recomputation | 释放 KV Cache，恢复时重新计算 | 不需要额外的 CPU 内存 | 浪费 GPU 计算 |
| Swapping | GPU KV → CPU，恢复时再传回 GPU | 保留已经计算的 KV | 消耗 CPU 内存和 PCIe 带宽 |
| Quantization + Offload | KV 量化后再换出 | 减少传输量 | 增加量化误差和实现复杂度 |

Table: 处理被抢占的 KV 的三种办法

vLLM 的 V1 引擎只用 Recomputation，抢占路径里没有 swap。把 KV 存到 CPU 或外部存储是另一条独立的机制，由 KV Connector 完成，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

### 6. Request 的状态机

#### 6.1 WAITING、RUNNING、PREEMPTED 之间怎样转换

一个请求在 Scheduler 眼里的生命周期，是一个很小的状态机（`vllm/v1/request.py` 的 `RequestStatus`）。PREEMPTED 不是一个独立的队列，它只是 waiting 队列里一种特殊的状态：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340, "nodeSpacing": 70, "rankSpacing": 70}}}%%
%% 图：Request 在 Scheduler 眼里的状态机：WAITING → RUNNING → PREEMPTED 回到 waiting，终态都排在 PREEMPTED 之后
flowchart TB
    NEW(("add_request()")) --> WAITING["<b>WAITING</b><br/>• 在 waiting 队列排队<br/>• KV 不够、预算耗尽、名额已满就继续等<br/>• num_computed_tokens = 0"]
    WAITING -->|"接纳：分到 block<br/>且未达 max_num_seqs"| RUNNING["<b>RUNNING</b><br/>• 在 running 列表<br/>• 每步拿 num_new_tokens"]
    WAITING -->|"暂时进不来"| WAITING
    RUNNING -->|"被抢占"| PREEMPTED["<b>PREEMPTED</b><br/>• _preempt_request() 归还全部 block<br/>• num_computed_tokens = 0<br/>• 放回 waiting，恢复时命中的不用算"]
    PREEMPTED -->|"重新接纳"| RUNNING
    RUNNING -->|"生成 EOS / stop token"| FS["FINISHED_STOPPED"]
    RUNNING -->|"长度到上限"| FL["FINISHED_LENGTH_CAPPED"]
    RUNNING -->|"被 abort"| FA["FINISHED_ABORTED"]
    WAITING -->|"排队中被 abort"| FA
    FS --> FREE(("释放 KV Cache"))
    FL --> FREE
    FA --> FREE
    classDef wait fill:#fdf1e0,stroke:#c9812a;
    classDef run fill:#e6f4ea,stroke:#3c8c4f;
    classDef pre fill:#fbe4e4,stroke:#b94a48;
    classDef fin fill:#ececec,stroke:#666;
    class WAITING wait;
    class RUNNING run;
    class PREEMPTED pre;
    class FS,FL,FA fin;
```

PREEMPTED 恢复时直接回到 RUNNING，`num_computed_tokens` 从 0（或 Prefix Cache 命中数）重新开始；排队时也可能被客户端取消，和 WAITING 一样变成 FINISHED_ABORTED（图上没有画）。已经开始跑的请求不一定能一口气跑完，所以 Scheduler 每步都要同时面对新请求和恢复的请求。

#### 6.2 六个终态和 `finish_reason`

`RequestStatus` 是一个 `IntEnum`，`is_finished()` 的判断就是 `status > PREEMPTED`，所有终态都排在 PREEMPTED 之后：

```python title="request.py：RequestStatus 状态机"
# vllm/v1/request.py
class RequestStatus(enum.IntEnum):
    WAITING = enum.auto()
    WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR = enum.auto()
    WAITING_FOR_REMOTE_KVS = enum.auto()
    WAITING_FOR_STREAMING_REQ = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    # Note: anything after PREEMPTED will be considered as a finished status.
    FINISHED_STOPPED = enum.auto()
    FINISHED_LENGTH_CAPPED = enum.auto()
    FINISHED_ABORTED = enum.auto()
    FINISHED_IGNORED = enum.auto()
    FINISHED_ERROR = enum.auto()
    FINISHED_REPETITION = enum.auto()
```

状态机图里只画了最常见的三个终态。六个终态各由谁设置、对应客户端看到的哪个 `finish_reason`（`_FINISHED_REASON_MAP`）：

| 终态 | 谁设置 | 触发条件 | `finish_reason` |
|---|---|---|---|
| `FINISHED_STOPPED` | `check_stop()`（`vllm/v1/core/sched/utils.py`），由 `update_from_output()` 调用 | 采样出 EOS 或 `stop_token_ids` 里的 token；pooling 模型一出结果就停 | stop |
| `FINISHED_LENGTH_CAPPED` | `check_stop()` | 输出数到 `max_tokens`，或总长到 `max_model_len` | length |
| `FINISHED_REPETITION` | `check_stop()` → `check_sequence_repetition()` | 请求开了 `repetition_detection`，输出尾部出现重复的 n-gram | repetition |
| `FINISHED_ERROR` | `update_from_output()` | grammar 拒绝了采样出的 token、grammar 编译失败，或远端 KV 加载失败且未配置重算 | error |
| `FINISHED_ABORTED` | `EngineCore.abort_requests()` → `Scheduler.finish_requests()` | 客户端断开或取消。stop **字符串**在 API Server 的 `OutputProcessor` 里检测，检测到后也是向 EngineCore 发 abort，客户端看到的仍是 stop | abort |
| `FINISHED_IGNORED` | —— | 枚举里保留，源码注释说指 prompt 超过模型长度上限的请求 | length |

Table: 六个终态的来源与 finish_reason

### 7. 等待中的三个子状态

#### 7.1 三个子状态各在等什么

WAITING 还有三个「仍在等待，但这一步不能调度」的子状态。waiting 循环每取到一个这样的请求，先调 `_handle_blocked_waiting_request()` 看阻塞解除了没有：解除了就当场恢复成 WAITING（或 PREEMPTED），在同一步里接着走接纳；没有就跳过，记进 `deferred_waiting`，本步末放回队里原来的位置，所以它不会因为被跳过而排到新请求后面。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：WAITING 的三个阻塞子状态：由 _handle_blocked_waiting_request() 检查是否解除
flowchart TB
    ADD(("Request 构造"))
    G["<b>WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR</b><br/>带结构化输出约束，grammar 还在后台编译"]
    W["<b>WAITING</b><br/>普通 waiting 队列"]
    P["<b>PREEMPTED</b><br/>waiting（FCFS 在队首）"]
    RK["<b>WAITING_FOR_REMOTE_KVS</b><br/>• 已为外部 KV 分好本地 block<br/>• 等 KV Connector 收完"]
    RUN["<b>RUNNING</b>"]
    S["<b>WAITING_FOR_STREAMING_REQ</b><br/>• 可续写的流式会话停下<br/>• 仍占一个 running 名额"]
    ERR["FINISHED_ERROR"]
    ADD -->|"带 structured output"| G
    ADD -->|"普通请求"| W
    G -->|"grammar 编译完成"| W
    G -->|"编译失败"| ERR
    W -->|"connector 报告异步加载（load_kv_async）"| RK
    P -->|"同上"| RK
    RK -->|"finished_recving 含该请求<br/>_update_waiting_for_remote_kv()"| W
    RK -->|"同上，且被抢占过"| P
    W -->|"准入成功"| RUN
    P -->|"准入成功"| RUN
    RUN -->|"停止条件满足，但请求是 resumable 会话"| S
    S -->|"新一段输入到达<br/>_update_request_as_session()"| W
    classDef wait fill:#fdf1e0,stroke:#c9812a;
    classDef block fill:#fff8e6,stroke:#c9a22a,stroke-dasharray:5 4;
    classDef run fill:#e6f4ea,stroke:#3c8c4f;
    classDef pre fill:#fbe4e4,stroke:#b94a48;
    classDef fin fill:#ececec,stroke:#666;
    class W wait;
    class G,RK,S block;
    class RUN run;
    class P pre;
    class ERR fin;
```

三个子状态对 batch 组成的影响各不相同：

1. **`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`** 只是把请求推迟到 grammar 编译完，编译失败的请求在 `update_from_output()` 里以 `FINISHED_ERROR` 结束。
2. **`WAITING_FOR_REMOTE_KVS`** 是 PD 分离里 Decode 实例的门槛：block 已经分配、`num_computed_tokens` 也已预先记上，但 KV 没到齐之前不能进模型计算。到齐后若整个 prompt 都命中，`_update_waiting_for_remote_kv()` 把 `num_computed_tokens` 退一格，让最后一个输入 token 重算一次以得到采样用的 logits。它的完整交接流程在[《PD 分离》第六章](/prefill-decode-disaggregation.html#4-状态d-怎样匹配分配目标块等待)。
3. **`WAITING_FOR_STREAMING_REQ`** 停下的会话不在 `running` 里，却仍占着 model runner 的一个请求 slot，所以 waiting 循环判断名额时用的是 `len(self.running) + self.num_waiting_for_streaming_input`，它们会挤占 `max_num_seqs`。

#### 7.2 等待的请求放在哪几个队列里

等待的请求也不都在一个队列里。v0.35.0 按「占没占 block」分开放：

| 容器 | 放什么请求 | 顺序 |
|---|---|---|
| `kv_holding_waiting` | 已经占着 block 的，例如在等外部 KV、流式会话停下的 | 最先看。它们占着 block 又不能推进，越早放行越好 |
| `waiting` | 其余的，包括新到的、被抢占的、等 grammar 的 | 第二 |
| `async_kv_waiting` | 可能要从外部加载 KV 的。只有限制了加载数量时才用 | 和 `waiting` 比队首，先到的先看 |
| `deferred_waiting` | 集合，记下暂时不能调度的请求。它们仍在上面某个队列里 | 用来统计，不参与排序 |

Table: 等待中的请求放在哪（v0.35.0）

### 8. 默认关闭的几个调度开关

v0.35.0 还有几个和接纳有关的参数，默认都不改变上面的行为：

| 参数 | 默认值 | 打开以后 |
|---|---|---|
| `cache_aware_admission_window` | 0 | 在队首的 N 个请求里，先接纳前缀已经在 KV Cache 里的，免得没命中的请求把有用的 block 挤掉。KV 用量超过 50% 才起作用 |
| `prefill_schedule_interval` | 1 | 每 N 步才做一次 prefill，中间几步只做 decode。decode 更平稳，长 prompt 要多等几倍的步数 |
| `max_num_inflight_kv_loads`<br/>`max_async_kv_loads_per_step` | 不限 | 限制同时从外部加载 KV 的请求数，免得它们占着 block 又不能算 |

Table: 默认关闭的调度参数（v0.35.0）

## 七、本文小结：Scheduler：从“Batch 调度”到“资源调度”

传统推理系统是一条直线：请求进来，凑成固定的 batch，执行一次，整批一起完成。vLLM 没有一个长期存在的「当前 batch」，它每一步都重新回答两个问题：算几个 token，block 够不够。

五个机制都是这两个问题的结果：

1. **Continuous Batching**：请求可以在每一步加入和退出。
2. **Chunked Prefill**：一个超长的请求也不能独占一步。切多大，由剩余预算决定。
3. **Token Budget**：每一步的 token 总数有上限。先给 running，再给 waiting。
4. **Mixed Batch**：Prefill、Decode 和 Speculative Decode 都只是「有几个 token 还没算」，所以能放进同一步。
5. **Admission Control 与 Preemption**：waiting 分不到 block 就继续等；running 分不到 block，就让最晚来的退出去，之后重算。

预算解决「算多少」，KV Cache 管理解决「装不装得下」。同一次 forward 里可以同时有长 prompt 的一块、普通 Decode、投机解码和刚接纳的新请求，不需要为每一种准备一个 Scheduler。

<details markdown="1">
<summary><b>📂 本章源码导航</b></summary>

| 想看什么 | 从哪开始 |
|---|---|
| **Scheduler 核心调度逻辑** | `vllm/v1/core/sched/scheduler.py` → `Scheduler.schedule()` |
| **async scheduling 的占位** | `vllm/v1/core/sched/async_scheduler.py` → `AsyncScheduler._update_after_schedule()` |
| **调度参数与默认值** | `vllm/config/scheduler.py` → `SchedulerConfig` |
| **Request 状态与生命周期** | `vllm/v1/request.py` → `RequestStatus`；终态判定 `vllm/v1/core/sched/utils.py` → `check_stop()`；阻塞子状态 `Scheduler._handle_blocked_waiting_request()` |
| **KV Cache 分配、watermark、整条检查** | `vllm/v1/core/kv_cache_manager.py` → `allocate_slots()` |
| **Prefix Cache** | `vllm/v1/core/kv_cache_manager.py`、`block_pool.py` |
| **Preemption** | `Scheduler._preempt_request()` |
| **Scheduler → Executor** | `vllm/v1/core/sched/output.py` → `SchedulerOutput` |
| **调度循环与线程** | `vllm/v1/engine/core.py` → `EngineCoreProc.run_busy_loop()`、`_process_input_queue()`、`_process_engine_step()`、`process_input_sockets()` / `process_output_sockets()`、`preprocess_add_request()`；`EngineCore.step()` / `step_with_batch_queue()`；并发批数 `vllm/config/vllm.py` → `VllmConfig.max_concurrent_batches` |
| **Scheduler → Worker 的投递** | `vllm/v1/executor/multiproc_executor.py` → `MultiprocExecutor.execute_model()` / `sample_tokens()` / `collective_rpc()` |
| **执行层拿到 `SchedulerOutput` 之后** | [《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量) |

Table: Scheduler 源码导航

</details>

## 八、自测

1. `max_num_batched_tokens = 8192`、`max_num_seqs = 256`：running 里有 200 个 decode 请求，waiting 里一个 6000 token 的新请求——这一步怎么调？

   <details markdown="1"><summary>答案</summary>

   200 个 decode 各 1 个 token 用掉 200；剩余 7992 给新请求做 chunked prefill 的第一段（6000 全部放得下）；下一步它再进 1 个 decode token。如果 budget 设成 4200，就只 prefill 前 4000，下一步再 2000。

   </details>

2. KV block 用尽时 vLLM 抢占谁、怎么抢？waiting 里的新请求分不到 block，会触发抢占吗？

   <details markdown="1"><summary>答案</summary>

   从 running 队列尾部（最晚来的）抢占，释放它全部 block、状态设为 PREEMPTED 并放回 waiting 队首（FCFS；PRIORITY 抢优先级最低的，按优先级插回），`num_computed_tokens` 清零；恢复时重算，写满过的 block 如果还没被别人拿走，能靠 Prefix Cache 省下一部分。waiting 里的请求分不到 block 不会触发抢占，只会停止本步的接纳；触发抢占的一定是 running 里的请求。

   </details>

3. 为什么说“调度单位是 token 不是 request”？这句话把哪四种技巧统一了？

   <details markdown="1"><summary>答案</summary>

   Scheduler 对每个请求只决定「这一步推进多少 token」，prefill 与 decode 只是取值不同（N 个 vs 1 个）；Continuous Batching（每步重组）、Chunked Prefill（prefill 分几步）、投机解码（decode 每步 1+K 个）、Mixed Batch（同一 batch 里两者共存）都是这个模型的不同取值。

   </details>

4. token budget 调大、调小各对 TTFT、TPOT、吞吐有什么影响？

   <details markdown="1"><summary>答案</summary>

   调大：新请求的 prefill 一次做完，TTFT 低、吞吐高，但同批 decode 请求这一步等更久，TPOT 抖；调小：TPOT 平稳，长 prompt 要多步才算完，TTFT 变长。它是延迟与吞吐之间的旋钮，按 SLO 定。

   </details>

5. FCFS 下一个 20K token 的请求会怎么影响后面的短请求？优先级调度解决了什么、没解决什么？

   <details markdown="1"><summary>答案</summary>

   它先到就先占 KV 与 budget，后面的短请求排队（TTFT 高）；优先级让高优先级请求排到 waiting 前面甚至抢占低优先级 running 请求，解决“谁先”，但不改变“长请求占 KV 久”这个事实——公平性最终受 KV 容量限制。

   </details>

6. 一个请求的状态机有哪几个主要状态？从 WAITING 到 RUNNING 要过哪些检查？哪三个等待子状态这一步一定不会被调度？

   <details markdown="1"><summary>答案</summary>

   WAITING → RUNNING → FINISHED_*；KV 不够时 RUNNING 被抢占成 PREEMPTED（放回 waiting，FCFS 在队首），重新准入后直接回 RUNNING。准入要 token budget 有剩余、running 数（含停下的流式会话）未到 `max_num_seqs`、`allocate_slots()` 整条放得下并留出 watermark、（有 LoRA 时）`max_loras` 未满，且本步没有发生过抢占。`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（grammar 没编译完）、`WAITING_FOR_REMOTE_KVS`（外部 KV 没收完）、`WAITING_FOR_STREAMING_REQ`（流式会话在等下一段输入）在 `_handle_blocked_waiting_request()` 确认解除阻塞之前一律跳过。

   </details>

7. 一个请求完成时 `Scheduler` 与 `KVCacheManager` 各做什么？block 立刻能被别的请求用吗？

   <details markdown="1"><summary>答案</summary>

   Scheduler 在 `update_from_output()` 里由 `check_stop()` 把状态设成终态，把请求移出 running、生成输出；`_free_request` 调 `KVCacheManager.free` 把请求的 block `ref_cnt -= 1`，为 0 的 block 进空闲队列**尾部**并保留 hash——能被新请求作为空闲 block 取用（取走时才驱逐 hash），也可能先被 prefix cache 命中复用；共享的 block 要等所有引用者完成。PD 分离下若 Connector 的 `request_finished()` 要求延迟释放，block 要等 `finished_sending` 才还。

   </details>

8. 默认多进程部署下，一个新请求从 ZMQ 到进入 `Scheduler` 的 waiting 队列，经过 EngineCoreProc 的哪个线程、哪几步？`step()` 发出前向后为什么不立刻等结果？

   <details markdown="1"><summary>答案</summary>

   输入线程 `process_input_sockets()` 收 ZMQ、msgspec 解码，`preprocess_add_request()` 用 `Request.from_engine_core_request()` 构造 `Request`（顺带算好 block hash）后放进 `input_queue`；主线程 `run_busy_loop()` 的 `_process_input_queue()` 取出它，交给 `Scheduler.add_request()`。`execute_model(..., non_block=True)` 只拿一个 future，GPU 跑前向的这段时间里主线程先算 `get_grammar_bitmask()`，再调 `sample_tokens()` 等结果；开 async scheduling 时 `step_with_batch_queue()` 更进一步，在第 N 步的结果回来之前就排第 N+1 步。

   </details>

[^q0]: Scheduler 没有「prefill 阶段」与「decode 阶段」，每一步从 running 和 waiting 里重新装一个 batch。先服务 running 队列，每个请求推进还没算过的 token，KV 不够就抢占最晚来的请求（FCFS）、释放它的 block；本步没有抢占过，再从 waiting 队列按 FCFS（或优先级）接纳新请求，直到 token budget（`max_num_batched_tokens`）、`max_num_seqs` 或 KV block 用尽。详见[第二章](#二continuous-batching为什么-batch-必须动态变化)、[第六章](#六admission-control-与-preemptionkv-cache-不够怎么办)。
[^q1]: 有多少 token 还没算就推进多少（`num_tokens_with_spec − num_computed_tokens`），再截到剩余预算。Decode 请求是 1 个，投机解码是 1 + K 个；读 prompt 的请求可以只推进一部分，一个长 prompt 被切成几步，每步与其他请求的 Decode 混在同一个 batch，不独占 GPU。token budget 是吞吐与延迟之间的旋钮：大 budget 吞吐高、TTFT 低但 TPOT 抖，小 budget 反之。详见[第三](#三chunked-prefill为什么一个-request-也不能一次吃完)至[五章](#五mixed-batch为什么-prefilldecode-与-speculative-可以共存)。
[^q2]: 靠 **Chunked Prefill**：一个 32K token 的 prompt 不在一步里全部算完（那会让所有 Decode 请求停一拍、TPOT 抖动），而是按剩余预算切成若干 chunk，每步推进一段，`num_computed_tokens` 逐步增加，直到追上 `num_tokens`。代价是这个请求的 TTFT 变长，换来的是其他请求的 TPOT 平稳。`long_prefill_token_threshold` 可以再给单个请求加一道上限。详见[第三章](#三chunked-prefill为什么一个-request-也不能一次吃完)。
[^q3]: 每步的额度是 **token budget**，默认等于 `max_num_batched_tokens`（H100 在线服务是 8192）：这一步所有请求新计算的 token 数之和 $$\sum \text{num\_new\_tokens}_i$$ 不能超过它，同时还受 `max_num_seqs` 与 KV block 的约束。先遍历 running，Decode 请求各要 1 个（投机解码时 $$k+1$$ 个），没算完 prompt 的请求要 $$\min(\text{还没算的}, \text{剩余预算})$$；再用剩余预算从 waiting 按顺序接新请求。详见[第四章](#四token-budgetscheduler-每一轮到底怎么分配)。
[^q4]: 看是谁缺。**waiting** 里的请求分不到 block，就停止接纳，继续排队；接纳前会检查整条序列放不放得下，还可以用 `watermark` 多留一点。**running** 里的请求分不到 block，就从 running 队尾（最晚到的，PRIORITY 下是优先级最低的）抢占：归还它的全部 block，`num_computed_tokens` 清零，放回 waiting（FCFS 在队首），之后**重新计算**，写满过的 block 如果还在，能靠 Prefix Cache 命中省下一部分。V1 引擎没有 swap。详见[第六章](#六admission-control-与-preemptionkv-cache-不够怎么办)。
