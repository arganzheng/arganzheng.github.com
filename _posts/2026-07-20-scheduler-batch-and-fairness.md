---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（05）：Scheduler：GPU 这一轮到底给谁用？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.27.1（2026-08-11）发布于本文日期之后。

> **NOTE** 本文基于 vLLM v0.27.1（tag `6e448d0`, 2026-08-11）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。

[《鸟瞰 vLLM》](/vllm-request-lifecycle-overview.html)的全景图把几个核心问题放在一张图里。先从调度开始：这一轮 GPU 给谁用，每个请求推进多少 token？KV Cache 会随生成 token 增长，Scheduler 按 block 申请空间；详细管理留到[《KV Cache》](/kv-cache-memory-core.html)。

> **GPU 这一轮到底给谁用？[^q0] 每个请求这一轮应该推进多少？[^q1]**

传统深度学习推理通常以固定 Batch 为基本调度单位：

```mermaid
%% 图：传统深度学习里的 Batch：一组请求进、一组结果出
flowchart TB
    subgraph B["一个 Batch"]
        direction LR
        R1["Request A"] ~~~ R2["Request B"] ~~~ R3["Request C"]
    end
    B --> EX["执行完整 Batch"] --> DONE["所有 Request 完成"]
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class R1,R2,R3 request
    class EX compute
    class DONE card
```

这种模式对于 CNN、分类模型等输入输出长度相对固定的任务比较合适。

但 LLM Serving 完全不同：

* 不同请求的 Prompt 长度不同；
* 每个请求最终生成多少 token 是未知的；
* Prefill 和 Decode 的计算特征不同；
* 请求会不断到达和完成；
* KV Cache 会随着生成过程动态增长；
* Speculative Decoding 甚至会让一次迭代推进多个 token。

因此，LLM Serving 的 Batch 不能再是一个固定不变的集合。

## 一、总览：调度要回答的五个问题

### 1. 本篇主线

调度要同时守两种资源：每一步能算多少 token（计算额度），以及 KV cache 还剩多少块（显存）。第二到五章沿计算额度一层层推进：先让 batch 能动态变化，再让单个请求也能拆开，然后讲每轮的额度怎么分，最后看三类需求怎么共用这份额度；第六章讲另一种资源，显存不够时准入与抢占怎么做。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：第二到五章沿计算额度推进，第六章处理显存约束
flowchart TB
    subgraph CMP["计算额度：每一轮推进多少 token（第二到五章）"]
        direction TB
        C2["<b>Continuous Batching（第二章）</b><br/>• 静态 batch 要等最慢的那个请求<br/>• 请求随时加入、随时离开"]
        C3["<b>Chunked Prefill（第三章）</b><br/>• 一条长 prompt 一轮吃不完<br/>• 按额度切块，分几轮走完"]
        C4["<b>Token Budget（第四章）</b><br/>• 每轮一个 token 额度，边分边减<br/>• running 先拿，waiting 用剩下的<br/>• schedule() 的两个循环与源码"]
        C5["<b>Mixed Batch（第五章）</b><br/>• prefill 一块、decode 一个、投机 1+K 个<br/>• SchedulerOutput 与 EngineCore 的三个线程"]
        C2 -->|"batch 能动了，单个请求也要能拆"| C3
        C3 -->|"拆多少，由每轮的额度决定"| C4
        C4 -->|"三类需求都折算成「推进几个 token」"| C5
    end
    subgraph MEM["显存：KV cache 不够时（第六章）"]
        C6["<b>Admission Control 与 Preemption（第六章）</b><br/>• 分不到块就停止接纳<br/>• 抢占最晚到的请求，重算或换出<br/>• LIFO 与 watermark"]
    end
    C4 -->|"额度够而 KV 块不够"| C6
    classDef budget fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef mem fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    class C2,C3,C4,C5 budget
    class C6 mem
```

**说明**：

- **Continuous Batching**（[第二章](#二continuous-batching为什么-batch-必须动态变化)）：batch 的成员每一步都可以变，已结束的请求立刻让位，新请求立刻补进来。
- **Chunked Prefill**（[第三章](#三chunked-prefill为什么一个-request-也不能一次吃完)）：动态的粒度再细到单个请求，一条长 prompt 拆成几块，免得它一轮占满额度、卡住所有 decode。
- **Token Budget**（[第四章](#四token-budgetscheduler-每一轮到底怎么分配)）：本篇的中心。每轮一个 token 额度，按 running 优先的顺序分完；这一章也把一轮 `schedule()` 的完整流程和源码走一遍。
- **Mixed Batch**（[第五章](#五mixed-batch为什么-prefilldecode-与-speculative-可以共存)）：prefill、decode、投机解码在调度器眼里都只是「本轮推进几个 token」，所以能放进同一个 batch；结果打包成 `SchedulerOutput` 交给执行层。
- **Admission Control 与 Preemption**（[第六章](#六admission-control-与-preemptionkv-cache-不够怎么办)）：额度管「算多少」，KV 块管「装不装得下」；块不够时停止接纳新请求，必要时抢占已经在跑的请求。

### 2. 调度里的几个对象：谁创建、活在哪一侧、活多久、谁能看见

一轮调度里的每一步背后都有一个具体对象（[第四章](#四token-budgetscheduler-每一轮到底怎么分配)开头的流程图）。它们的寿命差别很大——有的跟实例一样长，有的只活一轮；后面各章就只是在这些对象上加操作：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| `waiting` 队列与 `running` 列表 | 调度器：请求到达时入 `waiting`，被接纳时移进 `running` | CPU 侧，引擎进程里各一份 | 整个实例 | 只有调度器 | 第二、六章 |
| `Request`：`status` 状态机、`num_computed_tokens`、块哈希 | 调度器在请求进入时建 | CPU 侧 | 从入队到终态释放 | 调度器持有权威副本<br/>Worker 侧只有一份靠增量同步的镜像 | 第四、六章 |
| 这一轮的 token 预算 | 每轮 `schedule()` 开头置为上限，边分边减 | CPU 侧，`schedule()` 的一个局部变量 | **一轮**，函数返回即消失 | 只有 `schedule()` 自己 | 第四章 |
| 请求分到的 KV 块：块号列表与引用计数 | `allocate_slots()` 从块池里分 | 块对象在 CPU 侧，真正的 KV 张量在显存 | 请求活着期间；被抢占时整批归还 | 调度器看到块对象与引用计数<br/>Worker 只看到整数块号 | 第四、六章 |
| `skipped_waiting` 队列 | 调度器发现某个等待请求暂时不可调度时放进去 | CPU 侧 | 跨轮保留，直到阻塞条件解除 | 只有调度器 | 第六章 |
| `SchedulerOutput` | 每轮 `schedule()` 末尾打包 | CPU 侧，经共享内存广播 | **一轮** | 这一轮的全部 Worker | 第五章 |
| `finished_req_ids` | 请求到终态时加进去 | CPU 侧 | 攒到下一次 `schedule()` 随订单下发，然后清空 | Worker 用它清掉自己镜像里那一行 | 第五、六章 |

Table: 调度里的核心对象及其生命周期

**说明**：

1. **只有队列、`Request` 和块是跨轮存在的**，预算与订单都只活一轮，所以调度不是一次性的准入决定，而是每轮重做一次。
2. **「谁能看见」这一列把对象分成两半**——引用计数、块哈希、队列顺序这些判断依据全部留在调度器一侧，过了进程边界只剩整数，所以 Worker 既不知道前缀是否命中，也不知道某个请求是不是刚被抢占过。

### 3. 从五个问题到一句话定义

vLLM 的调度可以理解为逐渐回答五个问题：

| 序号 | 问题 | 对应机制 |
|---|---|---|
| 1 | 为什么 Batch 必须动态变化？ | Continuous Batching |
| 2 | 为什么一个长 Prompt 也不能一次执行完？ | Chunked Prefill |
| 3 | Scheduler 每一轮给每个 Request 多少计算额度？ | Token Budget |
| 4 | 为什么 Prefill / Decode / Speculative 可以同时存在？ | Mixed Batch |
| 5 | 如果 KV Cache 不够怎么办？ | Admission Control & Preemption |

Table: 从五个问题到 vLLM 调度的定义

最终可以把 Scheduler 理解为：

> **在计算资源和 KV Cache 资源的双重约束下，每一轮动态决定哪些 Request 执行，以及每个 Request 本轮推进多少 token。**

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Continuous Batching | Static Batching 的问题，Batch 为什么必须动态变化 |
| 三 | Chunked Prefill | 长 Prompt 为什么也要分块，代价与 `long_prefill_token_threshold` |
| 四 | Token Budget | Request 是调度对象、Token 是调度资源；`schedule()` 的完整例子与核心源码 |
| 五 | Mixed Batch | Prefill、Decode 与 Speculative 为什么可以共存；SchedulerOutput<br/>调度循环跑在哪里：EngineCoreProc 的三个线程与 `step()` |
| 六 | Admission Control 与 Preemption | KV Cache 不够时：准入、抢占、重算 vs 换出、LIFO 与 Watermark |
| 七 | 本文小结 | 从“Batch 调度”到“资源调度” |
| 八 | 自测 | 用本篇的机制解释几个调度现象 |

Table: 本文的章节安排

## 二、Continuous Batching：为什么 Batch 必须动态变化？

### 1. Static Batching 的问题

传统推理系统通常采用 Static Batching。

例如有三个请求：

- Request A：生成 12 tokens
- Request B：生成 6 tokens
- Request C：生成 4 tokens

如果采用固定 Batch：

![Static Batching 中 A、B、C 的完成时间，以及 B、C 结束后 D 仍在等待](/img/in-post/scheduler-static-continuous-batching.svg)

B、C 的 GPU 槽位空出来后，Batch 仍要等 A 到 Step 12 才结束。新请求 D 即使已经排队，也不能及时进入。

### 2. Continuous Batching

LLM 的生成过程天然是迭代式的：一轮一个 token，一个请求要几百轮，而同一时刻各个请求所处的轮次各不相同。既然执行本来就是一轮一轮的，批次就没有理由跨轮不变。因此，一个更合理的做法是：

> **不再固定整个 Batch 的生命周期，而是在每一轮迭代开始之前重新决定本轮有哪些 Request 参与执行。**

这就是 Continuous Batching。

![静态 Batch 的空转与 Continuous Batching 的逐步重组：4 个 slot、12 个 step](/img/in-post/why-llm-serving-is-hard-static-vs-continuous-batching.svg)

与 Static Batching 相比：

| 特性         | Static Batching | Continuous Batching |
| ---------- | --------------- | ------------------- |
| Batch 生命周期 | 固定              | 每轮动态调整              |
| 新请求加入      | 等 Batch 结束      | 每轮都可以尝试加入           |
| 已完成请求      | 占位直到 Batch 结束   | 立即释放资源              |
| Padding    | 通常需要            | 不需要为了 Batch 对齐而等待   |
| GPU 利用率    | 请求完成后逐渐下降       | 可以持续填充              |
| 调度复杂度      | 较低              | 较高                  |

Table: Static Batching 与 Continuous Batching 的对比

因此，Continuous Batching 的核心不是“把更多 Request 放进 Batch”，而是：

> **每一次迭代，都重新决定 GPU 这一轮应该服务哪些 Request。**

## 三、Chunked Prefill：为什么一个 Request 也不能一次吃完？

Continuous Batching 解决的是不同 Request 之间如何动态加入和退出。还有一个问题：

> **如果某一个 Request 自己就非常大怎么办？[^q2]**

例如一个 32K token 的 Prompt。

如果一次性完成 Prefill，那么第一轮里就只有 `[A: Prefill 32K]` 这一项工作，A 可能长时间占用 GPU。

此时其他已经处于 Decode 状态的请求：

- Request B → Decode
- Request C → Decode
- Request D → Decode

都可能被迫等待。

于是出现典型的 Head-of-Line Blocking：

![长 Prefill 阻塞其他请求的 Decode](/img/in-post/scheduler-prefill-blocking.svg)

这会直接影响 Decode 请求的 TPOT。

### 1. Chunked Prefill

因此，长 Prompt 也需要被拆成多个 Chunk：

![32K Prompt 拆成多个 Chunk](/img/in-post/scheduler-prompt-chunks.svg)

这样，A 不再一次性独占 GPU，而是和其他请求交替推进。

![有无 Chunked Prefill 的对比](/img/in-post/scheduler-chunked-prefill-compare.svg)

### 2. Chunked Prefill 的代价

Chunked Prefill 并不是免费优化，它是一次 **TTFT ↔ TPOT trade-off**。

同一条长 Prompt，切与不切的两条后果正好反向：

| | 长 Prompt 一次性执行 | 采用 Chunked Prefill |
|---|---|---|
| 这条长请求的 Prefill | 一轮算完 | 拆成多个 Chunk，分几轮算完 |
| 它自己的 TTFT | 较低 | 上升（要等几轮才出首 token） |
| 同一批的 Decode 请求 | 这一轮被整个阻塞 | 每轮都能继续推进 |
| 它们的 TPOT | 出现尖峰 | 更平稳 |

Table: 长 Prompt 切与不切的两条后果

> [!NOTE] Java 经验参照：给一个长任务切时间片
>
> Chunked Prefill 的形状就是协作式的时间片轮转：一个长任务不许一次占满一轮，切成几片、每轮只跑一片，让短任务也能往前走。两处不一样。第一，切的不是时间而是 token 数——所以片的大小是可预测的（预算里分到多少就算多少），不像时间片那样要靠抢占计时器。第二，也是更重要的一点：**片之间的中间结果必须留在显存里**。时间片轮转里一个任务让出 CPU，占用的是它自己那点栈；这里一条长 Prompt 让出这一轮，已经算完的那几块 KV 要一直占着 KV 池等下一轮，所以切得越细、这条请求压在显存上的时间越长，极端情况下还会把自己或别人挤到抢占。这是上表「TTFT 上升」之外第二笔代价。

因此，Chunked Prefill 不是简单的“把 Prompt 切小”：

> **Chunked Prefill 将一个巨大的 Prefill 工作量拆成多个可调度的 token 额度，使 Scheduler 可以在长 Prompt 与 Decode 请求之间重新分配 GPU 计算资源。**

### 3. `long_prefill_token_threshold`

在 vLLM 中，可以通过 `long_prefill_token_threshold` 限制一次 Prefill 可以推进的 token 数量。

概念上可以理解为：

```python title='num_new_tokens 被阈值截断'
num_new_tokens = min(
    num_new_tokens,
    long_prefill_token_threshold,
)
```

例如 Prompt 有 2050 个 token，`long_prefill_token_threshold = 512`，那么这个 Prefill 最多可以被拆成 512 + 512 + 512 + 512 + 2：

- Chunk 1 → 512
- Chunk 2 → 512
- Chunk 3 → 512
- Chunk 4 → 512
- Chunk 5 → 2

代价是这个请求需要更多轮才能完成 Prefill，TTFT 可能上升；收益则是其他 Decode 请求不容易被一个长 Prefill 长时间阻塞。

因此：

> **Chunked Prefill 实际上是在调度层把“长请求”变成多个可以跨 iteration 分配的工作单元。**

接下来要回答的问题是：

> **Scheduler 每一轮到底有多少工作额度可以分配？又应该如何在不同 Request 之间分配？[^q3]**

## 四、Token Budget：Scheduler 每一轮到底怎么分配？

Continuous Batching 让 Request 可以动态加入和退出，Chunked Prefill 让一个 Request 也可以被拆成多个部分逐步推进。于是 Scheduler 每一轮都面临一个具体的问题：

> **这一轮 GPU 最多处理多少 token？这些 token 应该分给哪些 Request？**

第二到六章讲的五个机制不是各自独立的，而是同一轮 `schedule()` 里先后要做的几件事：先定这一轮的计算额度，再按「已经在跑的优先、新来的用剩下的额度」分配，分配不到显存时才动抢占，最后把结果打成一份订单交给执行层。下图把它们放回一轮里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：一轮调度：从定预算到产出 SchedulerOutput，五个机制各在哪一步
flowchart TB
    S["<b>一轮开始：定这一轮的 token 预算（第四章）</b><br/>• 预算是这一步最多处理多少 token<br/>• 它是计算额度，不是请求数"] --> R["<b>先推进 running 里的请求（第二章）</b><br/>• decode 每个要 1 个 token<br/>• 投机解码要 1+K 个<br/>• 请求随时加入、随时离开"]
    R --> ALLOC{"要新块时<br/>KV 池还有吗？"}
    ALLOC -->|有| W["<b>剩余预算分给 waiting（第三章）</b><br/>• 先查前缀缓存，命中的不用算<br/>• 剩下的按预算切块<br/>• 分不到块就停止接纳"]
    ALLOC -->|没有| PRE["<b>抢占最晚到的那个（第六章）</b><br/>• KV 全部归还、已算 token 清零<br/>• 回到等待队列（FCFS 在队头）<br/>• 本轮抢占过就不接新请求"]
    PRE --> W
    W --> MIX["<b>三类需求统一表示（第五章）</b><br/>• prefill 一块、decode 一个、投机 1+K 个<br/>• 对调度器只是「本轮推进几个 token」"]
    MIX --> OUT["<b>产出 SchedulerOutput</b><br/>• 谁跑、跑几个 token、块号在哪<br/>• 新请求带全量，老请求只带增量"]
    OUT --> UPD["<b>执行后更新，进入下一轮</b><br/>• num_computed_tokens 往前走<br/>• 到终态的请求释放 KV"]
    UPD -.->|"下一轮重新定预算"| S
    classDef budget fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef mem fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef bad fill:#ffebee,stroke:#c62828,color:#5a1a1a
    classDef out fill:#ffffff,stroke:#a9b6c4,color:#243447
    class S,R,MIX budget
    class W mem
    class PRE bad
    class OUT,UPD out
```

**说明**：

- **定这一轮的 token 预算**（本章[第 2 节](#2-每一轮首先确定-token-budget)）：预算是一个每轮重置的局部额度，边分边减；它管「这一步算多少」，不管「能不能装下」。
- **先推进 running 里的请求**（[第二章](#二continuous-batching为什么-batch-必须动态变化)）：顺序是固定的——已经接纳的请求先拿额度，所以它们不会被后来的新请求饿死；这就是 Continuous Batching 的全部内容。
- **要新块时 KV 池还有吗**（本章[第 8 节](#8-token-budget-与-kv-cache-是两个不同维度的约束)）：这是本篇最重要的一个分叉——预算和 KV 是两个独立的约束，预算有余而块不够是常态。
- **剩余预算分给 waiting**（[第三章](#三chunked-prefill为什么一个-request-也不能一次吃完)）：新请求先查前缀缓存（命中的 token 一个都不用算），剩下的按预算切块，一条长 prompt 因此分几轮走完。
- **抢占最晚到的那个**（[第六章](#六admission-control-与-preemptionkv-cache-不够怎么办)）：抢占的代价是丢掉已经算好的 KV、下次重算，所以本轮一旦抢占过就不再接纳新请求——否则刚腾出来的块马上又被新请求占走。
- **三类需求统一表示**（[第五章](#五mixed-batch为什么-prefilldecode-与-speculative-可以共存)）：Mixed Batch 不是把三种 batch 拼起来，而是三类需求本来就都被折算成「本轮推进几个 token」这一个数。
- **产出 SchedulerOutput**（[第五章第 4 节](#4-scheduleroutput调度完成后发生什么)）：这是控制面交给数据面的唯一载荷，全是整数和列表。
- **执行后更新**（本章[第 3 节](#3-request-还需要推进多少)）：`num_computed_tokens` 是贯穿本篇的那个数——它决定下一轮这个请求还要推进多少。

### 1. Request 是调度对象，Token 是调度资源

「Scheduler 调度的不是 Request，而是 Token」这个说法不准确。准确的说法是：

> **Request 是 Scheduler 的调度对象，Token 是 Scheduler 分配计算资源的基本单位。**

```mermaid
%% 图：Scheduler 调度 Request、分配 Token
flowchart LR
    S["<b>Scheduler</b>"]
    subgraph RQ["本轮被调度的 Request"]
        direction TB
        R1["req-3"] ~~~ R2["req-8"] ~~~ R3["req-15"]
    end
    N["<b>num_new_tokens</b><br/>每个 Request 一个数"]
    S -->|"调度哪些 Request？"| RQ
    RQ -->|"每个分配多少 token？"| N
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class S compute
    class R1,R2,R3 request
    class N memory
```

所以，Scheduler 并不是把 token 当成独立任务进行调度，而是：

> **以 Request 为对象，以 token 为资源，决定每个 Request 本轮推进多少 token。**

### 2. 每一轮首先确定 Token Budget

Scheduler 首先需要确定：

> **本轮最多允许处理多少 token？**

在 vLLM V1 中，Scheduler 有一个配置项 `max_num_scheduled_tokens`，它定义的是：

> **一次 `schedule()` iteration 中，最多允许调度多少个 token。**

例如 `max_num_scheduled_tokens = 512`，那么本轮的 Token Budget 就是 512，意味着这一轮最多安排 512 个 token 的计算工作；所有 Request 在这一轮消耗的 token 额度之和不能超过这个预算：`Σ num_new_tokens_i ≤ 512`。

于是 Scheduler 的问题就可以抽象成：

- 给每一个 Request 分配 x_i 个 token
- 满足：
- 0 ≤ x_i ≤ request_remaining_i
- Σ x_i ≤ Token Budget

这就是 Scheduler 最核心的资源分配问题。

### 3. Request 还需要推进多少？

Scheduler 需要知道：

> **这个 Request 到底还差多少 token？**

这要用到 vLLM 中的两个量：

- num_tokens_with_spec
- num_computed_tokens

**`num_computed_tokens`**

表示这个 Request 当前已经完成计算的 token 数量。

例如：`Prompt = 2050 tokens`，而当前：`num_computed_tokens = 1024`，

这意味着前 1024 个 token 已经算完，它们的 KV 也已经写进块里；这一轮要推进的是第 1025 个 token 往后的部分。

**`num_tokens_with_spec`**

它表示当前 Request 这一轮希望推进到的目标 token 位置。

它的定义是 `len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)`（`vllm/v1/request.py` 的 `Request.num_tokens_with_spec`）。两种情况下它与 `num_computed_tokens` 的关系都是精确的等式：

1. **普通 Decode**：`num_tokens_with_spec = num_computed_tokens + 1`。上一轮采样出的 token 已经追加进 `output_token_ids`，但它的 KV 还没算，它正是这一轮的输入，所以差值恰好是 1。
2. **投机解码**：`spec_token_ids` 里还有 $$k$$ 个草稿 token 要一起验证，`num_tokens_with_spec = num_computed_tokens + 1 + k`。

v0.27.1 默认开启的异步调度（`AsyncScheduler`，pooling 模型等不兼容的配置除外）会让这个等式表面上变形。`_update_after_schedule` 在调度完成时就把 `num_computed_tokens` 加上本轮的 token 数，而采样结果要等 GPU 跑完才追加。为了不等上一轮结果就调度下一轮，`AsyncScheduler` 用 `num_output_placeholders` 记"已经调度、结果还没回来"的 token。上一轮还在 GPU 上时，`num_tokens_with_spec = num_computed_tokens`，`num_output_placeholders = 1`，加回占位数后仍然是同一个等式：`num_tokens_with_spec + num_output_placeholders = num_computed_tokens + 1`。

因此，Scheduler 可以计算 `remaining_tokens = num_tokens_with_spec + num_output_placeholders - num_computed_tokens`（同步调度时占位数恒为 0，下文的概念代码省略这一项），也就是：

> **这个 Request 当前还需要多少 token 的计算额度。**

### 4. `num_new_tokens`：本轮真正分配多少？

Scheduler 最终真正关心的是 `num_new_tokens`，即：

> **这个 Request 在本轮到底推进多少 token。**

概念上可以理解为：

```python title='num_new_tokens = min(remaining, budget, ...)'
remaining_tokens = (
    req.num_tokens_with_spec
    - req.num_computed_tokens
)

num_new_tokens = min(
    remaining_tokens,
    token_budget,
    other_constraints,
)
```

然后从预算里扣除：

```python title='从预算里扣除 num_new_tokens'
token_budget -= num_new_tokens
```

```mermaid
%% 图：Token Budget 在请求间分配的示意
flowchart TB
    TB["<b>Token Budget</b><br/>512"]
    A["<b>Req A</b><br/>400"]
    B["<b>Req B</b><br/>1"]
    C["<b>Req C</b><br/>1"]
    L["<b>剩余</b><br/>512 − 400 − 1 − 1 = 110"]
    TB --> A & B & C
    A & B & C --> L
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class TB compute
    class A,B,C request
    class L memory
```

### 5. 用一个完整例子看懂 `schedule()`

假设当前 `max_num_scheduled_tokens = 512`，也就是 Token Budget = 512。当前有三个正在运行的 Request：

- **Request A**
  - 长 Prompt Prefill
  - remaining = 400
- **Request B**
  - 普通 Decode
  - remaining = 1
- **Request C**
  - 普通 Decode
  - remaining = 1

Scheduler 可以分配：

- A → 400
- B → 1
- C → 1

三者共消耗 400 + 1 + 1 = 402，于是剩余 Token Budget = 512 − 402 = 110。

此时 waiting 队列中还有：

- **Request D**
  - Prompt = 300 tokens

Scheduler 不需要等待 A、B、C 全部完成。

只要还有预算，就可以继续接纳 D，D 拿到剩下的 110。最终：

| 请求 | 阶段 | token |
|---|---|---|
| Request A | Prefill | 400 tokens |
| Request B | Decode | 1 token |
| Request C | Decode | 1 token |
| Request D | Prefill | 110 tokens |
| Total |  | 512 tokens |

Table: 一轮 512 预算在 A、B、C、D 间的分配

这就是一个典型的 Mixed Batch。**此时 Scheduler 根本不需要创建三个不同的 Batch**，它只是在一个统一的 Token Budget 下分配：

- A → 400
- B → 1
- C → 1
- D → 110

{% include anim.html name="scheduler-batch-and-fairness-budget-steps" title="schedule() 两个循环依次扣减 512 的 Token Budget 的逐步演示（A 400、B 1、C 1、D 110）" %}

### 6. Decode 为什么也是同一个调度模型？

假设 Request B 的 `num_computed_tokens = 100`、`num_tokens_with_spec = 101`，那么 `remaining_tokens = 101 - 100 = 1`，B 本轮推进 1 个 token——这就是普通 Decode。

而一个长 Prompt，`num_computed_tokens = 1000`、`num_tokens_with_spec = 1500`，那么 `remaining_tokens = 1500 - 1000 = 500`——这就是 Prefill workload。

因此，从 Scheduler 的角度看：

- **Prefill**
  - remaining_tokens 很大
- **Decode**
  - remaining_tokens 通常为 1
- **Chunked Prefill**
  - remaining_tokens 很大
  - 但单轮只能推进一部分
- **Speculative Decode**
  - remaining_tokens 可能大于 1

所以：

> **从 Scheduler 的角度，Prefill、Decode 并不是两套完全独立的调度算法，而只是不同 Request 在当前 iteration 中具有不同的 token 推进需求。**

Prefill 和 Decode 依然是非常重要的性能分析概念，但它们并不意味着 Scheduler 内部必须存在两个完全独立的“Prefill Scheduler”和“Decode Scheduler”。

### 7. Scheduler 的核心源码逻辑

在 vLLM V1 中，关键逻辑位于 `vllm/v1/core/sched/scheduler.py`，其中 `Scheduler.schedule()` 可以概念化为：

```python title='Scheduler.schedule() 的概念化版本'
def schedule(self, throttle_prefills=False):
    token_budget = self.max_num_scheduled_tokens

    # 1. 先处理已经 Running 的 Request
    for req in self.running:

        target = req.num_tokens_with_spec

        num_new_tokens = (
            target - req.num_computed_tokens
        )

        num_new_tokens = min(
            num_new_tokens,
            token_budget,
        )

        # 长 Prefill 的额外限制
        if self.scheduler_config.long_prefill_token_threshold > 0:
            num_new_tokens = min(
                num_new_tokens,
                self.scheduler_config.long_prefill_token_threshold,
            )

        # 2. 尝试为这些 token 分配 KV Cache；分不到就抢占别人，直到分到或没人可抢
        while True:
            blocks = self.kv_cache_manager.allocate_slots(
                req, num_new_tokens, num_lookahead_tokens=...,
            )
            if blocks is not None:
                break
            # 选择牺牲者：FCFS 下是 running 队尾（最晚进入的）；
            # PRIORITY 下是 (priority, arrival_time) 最大者，即优先级最低、最晚到的
            if self.policy == SchedulingPolicy.PRIORITY:
                victim = max(self.running, key=lambda r: (r.priority, r.arrival_time))
                self.running.remove(victim)
            else:
                victim = self.running.pop()
            self._preempt_request(victim)
            if victim == req:
                break          # 抢到自己头上了，说明确实没资源，本轮到此为止

        if blocks is None:
            break

        # 3. 消耗本轮 Token Budget
        token_budget -= num_new_tokens

    # 4. 再尝试接纳 Waiting Request
    for req in self.waiting:

        computed_blocks, num_computed = (
            self.kv_cache_manager.get_computed_blocks(req)
        )

        num_new_tokens = (
            req.num_tokens
            - num_computed
        )

        num_new_tokens = min(
            num_new_tokens,
            token_budget,
        )

        blocks = self.kv_cache_manager.allocate_slots(
            req,
            num_new_tokens,
        )

        if blocks is None:
            break

        req.status = RequestStatus.RUNNING

        token_budget -= num_new_tokens

    return SchedulerOutput(...)
```

下图是上面两个循环的分支，包括 Token Budget 递减、KV Cache 分配失败时的抢占循环，以及 waiting 队列在什么条件下根本不会被看一眼（本轮发生过抢占、running 已达 `max_num_seqs`、预算已耗尽）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：Scheduler.schedule() 的两个循环：先遍历 running 递减 token budget、分配失败则抢占，再在条件允许时看 waiting 队列
flowchart TB
    S0["token_budget = max_num_scheduled_tokens"] --> R0
    subgraph RunLoop["1. 遍历 running 队列（Decode / 未完成的 Prefill）"]
        R0["取下一个 running 请求"] --> R1["num_new_tokens = min(remaining,<br/>token_budget, long_prefill_threshold)"]
        R1 --> R2["allocate_slots() 分配 KV block"]
        R2 -->|"成功"| R3["<b>记入本轮</b><br/>• token_budget -= num_new_tokens<br/>• 加入 scheduled_running_reqs"]
        R2 -->|"失败"| R4["<b>选牺牲者</b><br/>• FCFS 取 running 队尾<br/>• PRIORITY 取 (priority, arrival) 最大者"]
        R4 --> R5["<b>_preempt_request(victim)</b><br/>释放 KV，放回 waiting"]
        R5 --> R6{"victim 就是<br/>当前请求？"}
        R6 -->|"否"| R2
        R6 -->|"是：确实没资源"| W0
        R3 --> R7{"还有 running<br/>请求？"}
        R7 -->|"是"| R0
    end
    R7 -->|"否"| W0{"本轮有抢占？<br/>running 数已达 max_num_seqs？<br/>token_budget == 0？"}
    W0 -->|"任一成立"| OUT
    W0 -->|"都不成立"| W1
    subgraph WaitLoop["2. 遍历 waiting 队列（新请求 / 被抢占请求）"]
        W1["<b>peek 队头请求</b><br/>get_computed_blocks() 查 Prefix Cache"] --> W2["num_new_tokens = min(prompt - 已命中,<br/>token_budget, long_prefill_threshold)"]
        W2 --> W3["<b>allocate_slots() 分配 KV block</b><br/>需额外满足 watermark 余量"]
        W3 -->|"失败：KV 不够"| OUT
        W3 -->|"成功"| W4["<b>接纳这个请求</b><br/>• status = RUNNING<br/>• token_budget -= num_new_tokens<br/>• 移入 running"]
        W4 --> W5{"waiting 非空 且<br/>预算 > 0 且 未达 max_num_seqs？"}
        W5 -->|"是"| W1
    end
    W5 -->|"否"| OUT["生成 SchedulerOutput"]
    classDef budget fill:#e8f1fb,stroke:#3a6ea5;
    classDef kv fill:#fdf1e0,stroke:#c9812a;
    classDef pre fill:#fbe4e4,stroke:#b94a48;
    classDef done fill:#e6f4ea,stroke:#3c8c4f;
    class S0,R1,R3,W2,W4 budget;
    class R2,W3 kv;
    class R4,R5 pre;
    class OUT done;
```

这段代码里有两点关系到"公平性"：

1. **running 优先于 waiting**。已经在跑的 Decode 请求先拿预算和 KV，新请求只能吃剩下的——这是保证 TPOT 平稳的前提；
2. **本轮一旦发生抢占，waiting 队列直接跳过**（`if not preempted_reqs` 才进入第二个循环）。因为抢占说明 KV Cache 已经紧张，再接纳新请求只会立刻触发下一次抢占。

核心是下面两段，一段算 `num_new_tokens`：

```python title='schedule() 里 num_new_tokens 的计算'
num_new_tokens = (
    req.num_tokens_with_spec
    + req.num_output_placeholders
    - req.num_computed_tokens
)
```

一段从预算里扣除：

```python title='schedule() 里预算的扣除'
token_budget -= num_new_tokens
```

它们共同构成了 Scheduler 的核心逻辑：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：从 remaining_tokens 到 num_new_tokens 的判断链（running 队列的一轮循环）
flowchart TB
    L{"还有 running 请求，<br/>且 token_budget > 0？"}
    R["<b>remaining_tokens</b><br/>num_tokens_with_spec − num_computed_tokens<br/>• 这个请求还差多少 token 没算"]
    N["<b>num_new_tokens</b><br/>min(remaining, long_prefill 阈值, token_budget)<br/>• 本轮实际给它算多少"]
    Z{"num_new_tokens == 0？"}
    A{"allocate_slots()<br/>分到 KV 块？"}
    P["<b>抢占</b><br/>running 队尾的请求让出 KV 块"]
    U["<b>token_budget −= num_new_tokens</b><br/>记进 SchedulerOutput"]
    FIN["本轮结束"]
    L -->|"是"| R --> N --> Z
    L -->|"否"| FIN
    Z -->|"是：跳过这个请求"| L
    Z -->|"否"| A
    A -->|"否"| P
    P -->|"再试"| A
    P -->|"抢到的就是它自己"| FIN
    A -->|"是"| U
    U -->|"下一个 Request"| L
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class R,N card
    class L,Z,U compute
    class A memory
    class P waiting
    class FIN card
```

上面的两个 `for` 循环并不是“Decode 循环”和“Prefill 循环”。它们表示的是两个集合：正在跑的请求（running）和还在等的请求（waiting）。在这两个集合中，Scheduler 都是在做同一件事情：

> **计算 Request 当前需要推进多少 token，并在本轮剩余 Token Budget 和其他资源约束下决定实际推进多少。**

上面的代码省略了要 KV 块的过程。把它补上，一次 `schedule()` 是这样的，蓝色是 Scheduler 自己的步骤，橙色是对 KVCacheManager 的调用：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：一次 schedule() 里 Scheduler、KVCacheManager 与 BlockPool 的交互：先排 running、块不够就抢占，再接纳 waiting
flowchart TB
    S["<b>Scheduler.schedule()</b><br/>token_budget = max_num_scheduled_tokens"]
    R["<b>取 running 队列下一个请求</b><br/>num_new_tokens 截到剩余预算"]
    A["<b>KVCacheManager.allocate_slots()</b><br/>BlockPool.get_new_blocks()：空闲块够吗？"]
    P["<b>Scheduler._preempt_request()</b><br/>• KVCacheManager.free() → BlockPool.free_blocks()<br/>• ref_cnt − 1，请求放回 waiting（FCFS 在队首）"]
    OK["<b>记入本轮</b><br/>token_budget −= num_new_tokens"]
    W["<b>取 waiting 队首请求</b><br/>running 数未到 max_num_running_reqs"]
    G["<b>KVCacheManager.get_computed_blocks()</b><br/>查 BlockPool 的 hash → block 表，得到命中的块"]
    A2["<b>KVCacheManager.allocate_slots()</b><br/>• 命中块 touch：ref_cnt + 1<br/>• 其余 token 要新块：够吗？"]
    OUT["<b>打包 SchedulerOutput</b><br/>交给 Executor"]

    S --> R
    R --> A
    A -->|够| OK
    A -->|不够| P
    P -->|重试| A
    OK -->|还有 running 请求且有预算| R
    OK -->|"running 排完，本轮无抢占"| W
    OK -->|"running 排完，本轮有抢占"| OUT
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

- **先排 running**：每个请求要到块，才能记入本轮；空闲块不够，就让一个请求退出来，把块让给别人，再重试。
- **再排 waiting**：先查前缀缓存，命中的部分不再算，只给剩下的 token 要新块。本轮发生过抢占，就不接纳新请求。
- `BlockPool.*` 是这些调用最终落到的操作。块的布局、哈希和驱逐见[《KV Cache》](/kv-cache-memory-core.html)。

### 8. Token Budget 与 KV Cache 是两个不同维度的约束

Scheduler 同时受到两类资源约束：

```mermaid
%% 图：Scheduler 的两类约束：计算资源与内存资源
flowchart TB
    S["<b>Scheduler</b>"] --> CR["<b>Compute Resource</b><br/>Token Budget"] & MR["<b>Memory Resource</b><br/>KV Cache Blocks"]
    CR --> CA["本轮最多算多少 token"]
    MR --> MA["能否容纳这些 token"]
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class S,CA,MA card
    class CR compute
    class MR memory
```

Token Budget 回答：

> **这一轮最多执行多少计算？**

KV Cache 回答：

> **这些 token 对应的 KV Cache 是否有地方存？**

因此，即使 Token Budget = 512，也不代表一定可以执行 512 tokens。

例如：

```mermaid
%% 图：预算够但还要分到 KV Cache
flowchart TB
    B["Token Budget 足够"] --> AL["需要分配 KV Cache"] --> BL["KV Cache Block 不够"] --> C["无法继续接纳，需要抢占"]
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class B compute
    class AL card
    class BL memory
    class C waiting
```

这就是下一章 Admission Control 与 Preemption 要解决的问题。

整体调度流程如下：

```mermaid
%% 图：Token Budget 与 KV Cache 两层约束的全貌
flowchart TB
    subgraph CP["Compute"]
        direction LR
        TB["<b>Token Budget</b><br/>max_num_scheduled_tokens"] --> RD["Request token demand"] --> NT["<b>num_new_tokens</b>"]
    end
    subgraph MEM["Memory"]
        direction TB
        AS["<b>allocate_slots()</b>"] --> KV["KV Cache"]
        KV -->|"足够"| OK["执行"]
        KV -->|"不足"| NO["等待 / 抢占"]
    end
    CP -->|"通过计算约束后，检查内存是否可用"| MEM
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class TB,RD,NT compute
    class AS,KV memory
    class OK request
    class NO waiting
```

### 9. 另一个上限：`max_num_seqs`

Token Budget 限制的是"本轮算多少 token"，但 Scheduler 还有第二个计算侧上限：`SchedulerConfig.max_num_seqs`（`Scheduler.__init__` 里赋给 `self.max_num_running_reqs`）。它限制的是**同时处于 running 的请求个数**：waiting 循环每次接纳新请求之前，都会先检查 `len(self.running) >= self.max_num_running_reqs`，达到就直接 `break`。

两个上限卡住的是 Batch 的不同维度，哪一个先生效取决于 workload 形态：

| 场景 | 配置 | running 请求构成 | 本轮 token 数 | 先碰到哪个上限 | 后果 |
| --- | --- | --- | ---: | --- | --- |
| Prefill 为主 | budget=2048, max_num_seqs=256 | 4 个新请求，Prompt 各 1000 | 2048 | **Token Budget**：前两个各拿 1000，第三个只拿 48（chunk），第四个本轮进不来 | running 只有 3 个，远未到 256；GPU 算力被打满 |
| Decode 为主 | budget=2048, max_num_seqs=256 | 256 个请求都在 Decode，各 1 token | 256 | **max_num_seqs**：第 257 个 waiting 请求即使有 KV、预算还剩 1792 也进不来 | 预算只用了 12.5%，GPU 显著欠载（memory-bound） |
| 混合 | budget=2048, max_num_seqs=256 | 200 个 Decode + 1 个 Prefill 1800 | 2000 | 都没碰到；再来一个 Prompt 300 的请求只能拿 48 | 典型 Mixed Batch，长 Prefill 被自然切成 chunk |

Table: Token Budget 与 max_num_seqs 哪个先生效

从这张表可以看出，Decode 为主的在线服务往往是 `max_num_seqs` 而不是 Token Budget 在决定 Batch 大小——每个 Decode 请求只消耗 1 token 的预算，却占掉一个 running 名额，同时还长期占着 KV Cache。这也是为什么调大 `max_num_seqs` 通常要和 KV Cache 容量（`gpu_memory_utilization`、Block 数）一起考虑：名额放开了，但 KV 装不下，结果就是下一章要讲的抢占。

## 五、Mixed Batch：为什么 Prefill、Decode 与 Speculative 可以共存？

前面的 Token Budget 机制实际上已经自然产生了 Mixed Batch。

所谓 Mixed Batch，并不是 Scheduler 专门定义了一种新的 `MixedBatch` 类型，而是：

> **多个不同类型的 Request 在同一个 Token Budget 下同时获得 token 推进额度。**

### 1. 一轮 GPU 中可以同时有什么？

假设当前 Token Budget = 512，系统中有：

- **Request A**
  - 长 Prompt，还没有完成 Prefill
- **Request B**
  - 正常 Decode
- **Request C**
  - Speculative Decode
- **Request D**
  - 刚刚进入系统，需要 Prefill

Scheduler 可以得到类似这样的分配：

| Request   | 本轮 token | Workload           | 含义                    |
| --------- | -------: | ------------------ | --------------------- |
| A         |      256 | Prefill            | 长 Prompt 的一个 Chunk    |
| B         |        1 | Decode             | 生成下一个 token           |
| C         |        5 | Speculative Decode | 推进真实 token + 候选 token |
| D         |      250 | Prefill            | 新请求开始 Prefill         |
| **Total** |  **512** |                    |                       |

Table: 一轮 batch 里的请求构成示例

于是这一轮：

| 请求 | 阶段 | token |
|---|---|---|
| A | Prefill Chunk | 256 tokens |
| B | Decode | 1 token |
| C | Speculative | 5 tokens |
| D | Prefill | 250 tokens |
| Total |  | 512 tokens |

Table: 一轮 512 预算里 Prefill、Decode、Speculative 共存

这就是 Mixed Batch。

### 2. Mixed Batch 并不是三种 Batch 拼起来

不要理解成「先各自组出 Prefill Batch、Decode Batch、Speculative Batch，再把三者拼成一个 Mixed Batch」。更准确的理解是：

![Mixed Batch 是同一份预算下的统一分配](/img/in-post/scheduler-mixed-batch-one-budget.svg)

> **Scheduler 只有一套统一的 token 分配逻辑，而 Prefill、Decode、Speculative 只是不同 Request 在这一轮产生了不同的 token 推进需求。**

### 3. Speculative Decoding 为什么可以自然融入？

普通 Decode：

- 当前已经计算到 token N
- 下一轮：
- 推进 1 token

因此 `remaining ≈ 1`。

而 Speculative Decoding 可能希望一次推进多个 token：

- **当前**
  - N
- **Speculative**
  - N+1
  - N+2
  - N+3
  - N+4

因此 `remaining > 1`。

对于 Scheduler 来说，两者走的是同一条计算链：从 `Request` 读出 `num_tokens_with_spec` 与 `num_computed_tokens`，相减得到 remaining tokens，再被本轮预算截一次得到 `num_new_tokens`。普通 decode 与投机解码的差别只体现在第一个量上。

所以 Scheduler 不需要重新设计一套“Speculative Scheduler”，而是使用同一个 Token Budget 模型处理。

这背后的架构思想是：

> **上层优化可以改变一个 Request 一轮希望推进的 token 数量，但不需要改变 Scheduler 的基本资源分配抽象。**

因此，Speculative Decoding 与普通 Decode 可以在同一个 iteration 中共存。

### 4. SchedulerOutput：调度完成后发生什么？

Scheduler 算完这一轮给谁多少 token，并不会自己去跑模型。它把结果装进一个 `SchedulerOutput`，交给执行层（`GPUModelRunner`）。

`SchedulerOutput` 里主要是这几样东西：

- `num_scheduled_tokens`：每个 Request 这一轮推进多少 token，比如 `{A: 256, B: 1, C: 5}`；
- `total_num_scheduled_tokens`：加起来一共多少，这里是 262；
- `scheduled_new_reqs` / `scheduled_cached_reqs`：哪些 Request 是第一次进来的（带完整的 prompt token 和 block_ids），哪些上一轮就在跑（只带这一轮新分配的 `new_block_ids`）；
- `scheduled_spec_decode_tokens`：哪些 Request 带了投机解码的候选 token；
- `finished_req_ids`：哪些 Request 已经结束，可以清理。

注意里面没有 token 序列，也没有 attention 相关的东西。它只是一份"这一轮算什么"的清单。

![SchedulerOutput 装了什么，执行层拿它做什么](/img/in-post/scheduler-output-to-runner.svg)

执行层拿到这份清单后，在 `execute_model()` 里做三件事：

1. `_update_states()`：按清单更新 `InputBatch`。`InputBatch` 是执行层里常驻的一张表，一行一个 Request，记着它的 token、已经算到哪了（`num_computed_tokens`）、占了哪些 KV Cache 块（`block_table`）。新 Request 加一行，结束的删一行，老 Request 把新分配的块追加到自己的 `block_table` 后面。
2. `_prepare_inputs()`：按 `num_scheduled_tokens` 从表里把这一轮要算的 token 抠出来，拼成一条扁平的 `input_ids`；同时算好每个 token 的 `positions`、每个 Request 在这条序列里的起止位置（`query_start_loc`）、每个 Request 目前的总长度（`seq_lens`），以及每个 token 的 KV 该写到哪个 slot（`slot_mapping`）。
3. `_build_attention_metadata()`：把上面这些打包成 attention backend 需要的 metadata。

然后就是一次 forward、算 logits、采样。采样结果回到 Scheduler，更新每个 Request 的 `num_computed_tokens`，进入下一轮。

> **Scheduler 决定这一轮算什么，执行层把这个决定变成一次 GPU forward。**

还是用前面 A、B、C 的例子，看这 262 个 token 是怎么拼起来的：

![一轮 Mixed Batch 的 token 构成](/img/in-post/scheduler-mixed-batch-tokens.svg)

A 的 256 个是长 Prompt 的一个 chunk，B 的 1 个是普通 Decode，C 的 5 个是 1 个正常 token 加 4 个投机候选。拼在一起就是一条 262 个 token 的序列，`query_start_loc = [0, 256, 257, 262]` 记着谁从哪开始。对 GPU 来说没有"三种 Batch"，就是这一条序列跑一次 forward；attention 靠 `query_start_loc` 和 `seq_lens` 知道每段属于谁、各自要看多长的上下文。

### 5. 调度循环跑在哪里：EngineCoreProc 的三个线程与 `step()`

前面几节讲的是一轮 `schedule()` 内部怎么分额度。这一轮本身由谁触发、算完交给谁，要回到 Scheduler 所在的进程看。默认部署下 Scheduler 活在 `EngineCoreProc` 里（进程划分见[《鸟瞰 vLLM》](/vllm-request-lifecycle-overview.html#四进程视图模块跑在哪怎样通信)），这个进程常驻三个线程：

1. **输入线程** `process_input_sockets()`：从 ZMQ 收 API Server 发来的 `EngineCoreRequest`，用 msgspec 解码；新请求在这里就调 `preprocess_add_request()`，经 `Request.from_engine_core_request()` 构造出调度器用的 `Request`（块哈希也在这时算好），再放进 `input_queue`。解码和构造都不占主线程。
2. **主线程** `run_busy_loop()`：每圈先 `_process_input_queue()` 取空输入队列（没有活时阻塞在这里），把新请求交给 `Scheduler.add_request()`；再 `_process_engine_step()` 调一次 `step()`，把产出的 `EngineCoreOutputs` 放进 `output_queue`。
3. **输出线程** `process_output_sockets()`：从 `output_queue` 取出结果，序列化后经 ZMQ 发回 API Server。

三个线程和前后两个进程的关系是这样的：

![vLLM 默认多进程部署：API Server、EngineCoreProc 与 WorkerProc 的线程和 IPC](/img/in-post/vllm-request-lifecycle-process-view.svg)

源码注释说明了拆线程的理由：socket I/O 会释放 GIL，放在后台线程里，就能和 GPU 前向、以及主线程上的调度重叠。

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
│     ├─ Scheduler.get_grammar_bitmask()     GPU 跑前向时，CPU 算语法掩码
│     ├─ MultiprocExecutor.sample_tokens()   阻塞等 worker_response_mq ↑
│     └─ Scheduler.update_from_output()      ◀─ ModelRunnerOutput
└─ process_output_sockets() 输出线程         → ZMQ 发 EngineCoreOutputs ↑
```

`step()` 里的顺序：

1. `schedule()` 产出 `SchedulerOutput`。
2. `execute_model(scheduler_output, non_block=True)` 把它广播给每个 Worker，拿到一个 future 就返回，不等前向结束。
3. 趁 GPU 在跑前向，`get_grammar_bitmask()` 在 CPU 上算这一轮结构化输出的掩码。
4. `sample_tokens(grammar_output)` 把掩码发下去、等采样结果；只有 `output_rank` 回传 `ModelRunnerOutput`。
5. `update_from_output()` 把采样出的 token 追加到各 `Request`、检查停止条件、释放结束请求的块，并产出发回前端的 `EngineCoreOutputs`。

开启 async scheduling 时（v0.27.1 在没有不兼容选项时默认开启），`max_concurrent_batches` 为 2，`step` 换成 `step_with_batch_queue()`：发出一轮后只要队列没满，就直接返回去排下一轮，不等这一轮的结果；队列满了才阻塞取最早那一轮的结果，再 `update_from_output()`。于是 GPU 还在跑第 N 轮时，调度器已经在排第 N+1 轮——[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#提前排好下一步async-scheduling)那张同步与异步的对照图，下半部分靠的就是这个队列。

这一圈里调度器只碰整数：`execute_model()` 之后的事——`SchedulerOutput` 怎样在 Worker 里变成张量、`sample_tokens()` 在 Worker 那一侧等的是哪一个同步点——在[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。

## 六、Admission Control 与 Preemption：KV Cache 不够怎么办？

到这里，Scheduler 已经解决了计算资源怎么分。还有另外一个问题：

> **如果 KV Cache 已经没有足够空间了怎么办？[^q4]**

每推进一个 token，都可能需要增加对应的 KV Cache。

于是 Scheduler 同时受到：

- **计算约束**
  - Token Budget
- **内存约束**
  - KV Cache Blocks

### 1. Admission Control：不是所有 Request 都能立即进入 Running

假设 GPU 的 KV Cache 已经几乎被 Running Requests 占满，Free Blocks 所剩无几。

此时来了一个新的 Request：

- Request D
- Prompt = 4K tokens

即使 Token Budget 足够，也不代表 D 能立即运行。

因为它的 4K Prompt 需要新的 KV Cache 块，而 Free Blocks 不够。

因此 Scheduler 在接纳 Waiting Request 时，需要同时考虑 KV Cache 是否能够满足需求。

这就是 Admission Control：

> **先判断“GPU 有没有能力接纳这个 Request”，再决定是否让它进入 Running。**

### 2. KV Cache 不够：Preemption

如果当前 Running Requests 已经占满 KV Cache，而又有更高优先级的调度需求，Scheduler 就可能需要抢占某些 Request。

概念流程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：KV Cache 不够时：D 进不来，只能抢占 Running Request 腾出空间
flowchart TB
    A["Token Budget 足够（D 分得到 token）"] --> B["D 需要 KV Cache（Prompt 4K）"] --> C["Free Blocks 不足"] --> D["无法接纳 D，需要释放 KV Cache"] --> E["选择一个 Running Request"]
    E --> P["<b>Preemption：_preempt_request()</b><br/>1. 释放它的 KV Cache<br/>2. 状态变 PREEMPTED<br/>3. num_computed_tokens 清零（恢复时重算）<br/>4. 放回 waiting（FCFS 在队首）"]
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class A,P compute
    class B,D,E card
    class C waiting
```

vLLM V1 当前主要使用 **Recomputation** 思路：抢占一个请求时，把它的 KV Cache 全部释放、`num_computed_tokens` 清零、状态改成 PREEMPTED 并放回 waiting（默认的 FCFS 策略插到队头），等轮到它时从头重新计算（能命中前缀缓存的那部分不用真算，见本节后面）。

> [!NOTE] Java 经验参照：抢占是丢掉已经做完的工作
>
> 「抢占」这个词容易让人想到线程被调度器换下去——线程的现场被保存，下次接着跑，代价只是一次上下文切换。这里完全不同：被抢占的请求**没有现场可保存**，它已经算出来的 KV 全部归还，恢复时要从头再算一遍。更接近的类比是数据库里长事务被回滚后重做，或者乐观锁冲突后的重试：已完成的工作被丢弃，代价与已经做了多少成正比。两处差别还要补上——这里没有冲突检测，抢占的触发条件只是「显存不够」；而且默认的 FCFS 策略下，被丢的请求插到队头而不是队尾，所以它不会被反复饿死，但也意味着系统更容易在「抢占 → 立刻恢复 → 再抢占」之间震荡，这是本章最后要靠 Watermark 处理的问题。

也就是说：

> **抢占并不是把 Request 本身删除，而是释放它占用的 KV Cache，之后再重新计算。**

一个 Request 在 Scheduler 眼里的生命周期是一个很小的状态机（`vllm/v1/request.py` 的 `RequestStatus`）。注意 PREEMPTED 并不是一个独立的队列——它只是 waiting 队列里一种特殊的状态：被 `prepend_request` 放回去（FCFS 在队头，PRIORITY 按优先级插入），恢复时 `num_computed_tokens` 从 0（或 Prefix Cache 命中数）重新开始：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
%% 图：Request 在 Scheduler 眼里的状态机：WAITING → RUNNING → PREEMPTED 回到 waiting，终态都排在 PREEMPTED 之后
flowchart TB
    NEW(("add_request()")) --> WAITING["<b>WAITING</b><br/>• 在 waiting 队列排队<br/>• num_computed_tokens = 0"]
    WAITING -->|"waiting 循环：allocate_slots() 成功<br/>且未达 max_num_seqs"| RUNNING["<b>RUNNING</b><br/>• 在 running 列表<br/>• 每轮拿 num_new_tokens"]
    WAITING -->|"KV 不够 / 预算耗尽 / 名额已满"| WAITING
    RUNNING -->|"running 循环：allocate_slots() 失败<br/>被选为牺牲者 _preempt_request()"| PREEMPTED["<b>PREEMPTED</b><br/>• KV block 已释放<br/>• num_computed_tokens = 0<br/>• 放回 waiting"]
    PREEMPTED -->|"下一轮 waiting 循环重新接纳<br/>Prefix Cache 命中部分可跳过"| RUNNING
    RUNNING -->|"生成 EOS / stop token"| FS["FINISHED_STOPPED"]
    RUNNING -->|"达到 max_tokens 或 max_model_len"| FL["FINISHED_LENGTH_CAPPED"]
    RUNNING -->|"客户端取消 abort"| FA["FINISHED_ABORTED"]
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

PREEMPTED 只有一条出路：被 waiting 循环重新接纳、回到 RUNNING。被抢占的请求已经交出了 KV 块，所以系统不能假设“已经开始跑的请求一定能跑完”，Scheduler 每轮都要同时面对新请求和恢复请求。

`RequestStatus` 是一个 `IntEnum`，`is_finished()` 的判断就是 `status > PREEMPTED`——所有终态都排在 PREEMPTED 之后：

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

上图只画了最常见的三个终态。六个终态各由谁设置、对应客户端看到的哪个 `finish_reason`（`_FINISHED_REASON_MAP`）：

| 终态 | 谁设置 | 触发条件 | `finish_reason` |
|---|---|---|---|
| `FINISHED_STOPPED` | `check_stop()`（`vllm/v1/core/sched/utils.py`），由 `update_from_output()` 调用 | 采样出 EOS 或 `stop_token_ids` 里的 token；pooling 模型一出结果就停 | stop |
| `FINISHED_LENGTH_CAPPED` | `check_stop()` | 输出数到 `max_tokens`，或总长到 `max_model_len` | length |
| `FINISHED_REPETITION` | `check_stop()` → `check_sequence_repetition()` | 请求开了 `repetition_detection`，输出尾部出现重复的 n-gram | repetition |
| `FINISHED_ERROR` | `update_from_output()` | grammar 拒绝了采样出的 token、grammar 编译失败，或远端 KV 加载失败且未配置重算 | error |
| `FINISHED_ABORTED` | `EngineCore.abort_requests()` → `Scheduler.finish_requests()` | 客户端断开或取消。stop **字符串**在 API Server 的 `OutputProcessor` 里检测，检测到后也是向 EngineCore 发 abort，客户端看到的仍是 stop | abort |
| `FINISHED_IGNORED` | —— | 枚举里保留，源码注释说指 prompt 超过模型长度上限的请求 | length |

Table: 六个终态的来源与 finish_reason

另一头，WAITING 还有三个“仍在等待、但这一轮不能调度”的子状态。它们不进普通 waiting 队列，而是由 `_enqueue_waiting_request()` 放进 `skipped_waiting` 队列；waiting 循环每取到一个这样的请求，先调 `_try_promote_blocked_waiting_request()` 看能否解除阻塞，不能就挪到本轮的 `step_skipped_waiting` 跳过，能就当场恢复成 WAITING（或 PREEMPTED），在同一轮里接着走准入。FCFS 策略下 `_select_waiting_queue_for_scheduling()` 先看 `skipped_waiting`，所以被挡住的老请求一解除阻塞就排在新请求前面：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：WAITING 的三个阻塞子状态：放在 skipped_waiting 队列，由 _try_promote_blocked_waiting_request() 解除
flowchart TB
    ADD(("Request 构造"))
    G["<b>WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR</b><br/>带结构化输出约束，语法还在后台编译"]
    W["<b>WAITING</b><br/>普通 waiting 队列"]
    P["<b>PREEMPTED</b><br/>waiting（FCFS 在队头）"]
    RK["<b>WAITING_FOR_REMOTE_KVS</b><br/>• 已为外部 KV 分好本地块<br/>• 等 KV Connector 收完"]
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

1. **`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`** 只是把请求推迟到语法编译完，编译失败的请求在 `update_from_output()` 里以 `FINISHED_ERROR` 结束。
2. **`WAITING_FOR_REMOTE_KVS`** 是 PD 分离里 Decode 实例的门槛：块已经分配、`num_computed_tokens` 也已预先记上，但 KV 没到齐之前不能进模型计算。到齐后若整个 prompt 都命中，`_update_waiting_for_remote_kv()` 把 `num_computed_tokens` 退一格，让最后一个输入 token 重算一次以得到采样用的 logits。它的完整交接流程在[《PD 分离》第三章](/prefill-decode-disaggregation.html#三状态如何交接从请求契约到-kv-transfer)。
3. **`WAITING_FOR_STREAMING_REQ`** 停下的会话不在 `running` 里，却仍占着 model runner 的一个请求槽位，所以 waiting 循环判断名额时用的是 `len(self.running) + self.num_waiting_for_streaming_input`，它们会挤占 `max_num_seqs`。

### 3. Recomputation vs Swapping

从实现策略上，可以将抢占后的处理方式分为两类：

| 策略                     | 做法                      | 优点              | 缺点                 |
| ---------------------- | ----------------------- | --------------- | ------------------ |
| Recomputation          | 释放 KV Cache，恢复时重新计算     | 不需要额外 CPU KV 存储 | 浪费 GPU 计算          |
| Swapping               | GPU KV → CPU，恢复时再传回 GPU | 保留已经计算的 KV      | 消耗 CPU 内存和 PCIe 带宽 |
| Quantization + Offload | KV 量化后再换出               | 减少传输量           | 增加量化误差和实现复杂度       |

Table: Recomputation 与 Swapping 的对比

vLLM V1 当前主要采用 Recomputation。

其核心逻辑可以概念化为：

```python title='_preempt_request 的概念化逻辑'
def _preempt_request(request, ...):

    self._free_request_blocks(request)

    request.status = RequestStatus.PREEMPTED

    request.num_computed_tokens = 0

    request.num_preemptions += 1

    self.waiting.prepend_request(request)
```

其中最关键的是这一行：

```python title='抢占后 num_computed_tokens 归零'
request.num_computed_tokens = 0
```

这意味着：

> **从 Scheduler 的角度，这个 Request 后续需要重新计算。**

### 4. 为什么 Recomputation 不一定像想象中那么昂贵？

抢占一次就释放全部 KV Cache，恢复时要把整条 Prompt 重新 Prefill 一遍。理论上确实是白算了，但 Prefix Cache 会改变实际成本。

如果 Request 的大量前缀仍然命中 Prefix Cache：

![Prefix Cache 命中降低重算成本](/img/in-post/scheduler-prefix-hit-recompute.svg)

那么恢复时并不一定需要从头重新计算整个 Prompt。

因此：

> **Prefix Cache 可以显著降低 Recomputation 的实际代价。**

这也是为什么 KV Cache、Prefix Cache 和 Scheduler 并不是三个互相独立的模块，而是共同参与请求生命周期管理。

### 5. LIFO Preemption 与重新入队

在当前实现中，抢占选择和重新入队还涉及队列策略，其中一个重要原则是：

> **尽量避免已经运行很久的 Request 被反复抢占。**

当前实现的牺牲者选择取决于调度策略（`SchedulerConfig.policy`，默认 `"fcfs"`）：

- **FCFS**：`self.running.pop()`，即 running 列表末尾、最晚加入的那个请求——近似 LIFO；
- **PRIORITY**：`max(self.running, key=lambda r: (r.priority, r.arrival_time))`，即优先级数值最大（最不重要）、其中最晚到达的请求。`priority` 由请求携带，数值越小越优先。

被抢占的 Request 都由 `prepend_request` 放回 Waiting 队列：FCFS 插到队头，以便尽快恢复；PRIORITY 的队列是堆，`prepend_request` 等同 `add_request`，按 `(priority, arrival_time)` 排到自己的位置，不保证在队头。

FCFS 下，概念上：

- **Running**
  - A
  - B
  - C
  - D

如果 D 被抢占，它不是回到等待队列的尾部，而是插到**队头**。恢复时：

- **Waiting**
  - D → E → ...

这样可以避免被抢占的 Request 长时间得不到恢复。

下面用一个具体的 step 序列说明抢占、重新入队和 Recomputation 在时间上怎样交错（Block = 16 token，KV Cache 初始空闲 5 块，watermark = 0，关闭异步调度；A/B/C 已在 Decode，其中 A 只占 1 块、step 3 生成最后一个 token；D 是新到请求，Prompt = 60 token）：

图例：P(n) = Prefill n token；D = Decode 1 token；× = 已被抢占，不在 running；– = 已完成。

| step | A | B | C | D | 空闲块 | 这一轮发生了什么 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | D | D | D | P(60) | 5→1 | waiting 循环接纳 D，一次 Prefill 完<br>占 4 块（60 token 落在第 4 块内） |
| 2 | D | D | D | D | 1→0 | B 生成的 token 跨入新块，再占 1 块 |
| 3 | D | D | D | × | 0→4 | C 跨块时 allocate 失败 → 牺牲 running 队尾的 D（LIFO）<br>D 释放 4 块（0→4），C 拿 1 块（→3）<br>本轮有抢占，waiting 队列不再接纳<br>A 完成，释放 1 块（→4） |
| 4 | – | D | D | P(14) | 4→0 | D 在 waiting 队头被重新接纳：<br>62 token 中前 48 命中 Prefix Cache<br>（3 个整块还在池里），只重算 14 个 |
| 5 | – | D | D | D | 0→0 | B、C、D 都在 Decode；空闲为 0，<br>下一个跨块就会再次触发抢占 |

Table: A、B、C、D 四个请求的抢占与恢复逐步表

**说明**：

* step 3 中真正"缺块"的是 C，但牺牲者是 D——FCFS 下 `self.running.pop()` 取的是最晚进入 running 的请求，与谁触发了失败无关；
* step 3 抢占发生后，即使预算还剩很多、waiting 里还有别的新请求，第二个循环也不会执行（`if not preempted_reqs`）；
* step 4 中 D 需要重算的是 60 个 Prompt token 加上 step 1、2 已经生成的 2 个 token，共 62 个；其中 3 个整块（48 token）的 hash 仍在 Block Pool 里可以命中（Prefix Cache 的细节见[《KV Cache》](/kv-cache-memory-core.html)），所以 `num_new_tokens = 14` 而不是 62——这就是 §4 说的"Recomputation 不一定那么贵"；
* step 5 空闲块归零，说明 step 4 的接纳其实已经把系统推到了悬崖边，下一节的 Watermark 正是为了在 step 4 就拒绝这次接纳。

{% include anim.html name="scheduler-batch-and-fairness-preempt-steps" title="step 1–4 中抢占 D、倒序归还块、前缀命中后只重算 14 个 token 的逐步演示（block = 16，只画 10 个块）" %}

![抢占 D 前后的三个请求容器与 Request D 的字段](/img/in-post/scheduler-preempt-queues.svg)

**说明**：

* 左右两栏对应上表的 step 3，图里另外放了两个请求：E 在 `waiting` 里排队，F 是 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`，停在 `skipped_waiting`；
* 三个容器都只存 `Request` 的引用，抢占就是把 D 的引用从 `running` 队尾搬到 `waiting` 下标 0；
* `num_tokens` 不变，已经生成的 2 个 token 还在；`num_computed_tokens` 归零，所以恢复时要推进的是 62 个 token；
* D 的 4 个块从 `req_to_blocks` 摘下、还给 `BlockPool`，前 3 个满块在被别人占用之前哈希仍能查到，这就是 step 4 命中的 48 个 token。

### 6. Watermark：给 KV Cache 留一点安全余量

Scheduler 还需要避免一种非常糟糕的情况：接纳一个新请求把 KV Cache 用到几乎耗尽，下一轮 running 里的请求要新块时马上又不够，于是刚跑起来的请求立刻被抢占，抢占腾出的块又被下一个新请求占走——系统在「接纳」和「抢占」之间反复震荡，每一轮都在做重复计算。

因此可以预留一定比例的 KV Cache 作为安全余量。

这就是 Watermark 的基本思想：

![KV Cache 块的 Watermark 分区](/img/in-post/scheduler-watermark.svg)

概念上：

```python title='watermark_blocks 的计算'
watermark_blocks = int(
    watermark * num_blocks
)
```

在接纳新的 Waiting / Preempted Request 时：

```python title='接纳新请求时要求的块数含 Watermark'
required_blocks = (
    num_blocks_to_allocate
    + watermark_blocks
)
```

只有剩余 Block 足够时才接纳。

这样可以减少：

> **Admission → 立即 Preemption → 再 Admission**

这种资源震荡。

## 七、本文小结：Scheduler：从“Batch 调度”到“资源调度”

传统推理系统更像一条直线：请求进来、凑成固定 Batch、执行一次、整个 Batch 一起完成。而 vLLM 更接近：

```mermaid
%% 图：vLLM 的请求流：Waiting、Running、Preempted
flowchart TB
    IN["Incoming Requests"] --> WQ["Waiting Queue"] --> SCH["<b>Scheduler</b>"]
    SCH --> TBG["<b>Token Budget</b><br/>计算资源约束"] & KV["<b>KV Cache</b><br/>内存约束"]
    TBG & KV --> RES["本轮调度结果"] --> SO["<b>SchedulerOutput</b>"] --> MR["ModelRunner"] --> GPU["GPU"]
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class IN,RES,SO card
    class WQ waiting
    class SCH,TBG,GPU compute
    class KV memory
    class MR request
```

从一个 Request 的生命周期来看：

```mermaid
%% 图：一个 Request 的生命周期
flowchart TB
    AR["Request 到达"] --> W["Waiting"] --> AC["<b>Admission Control</b><br/>检查 KV Cache"]
    AC -->|"KV Cache 不足：回 Waiting"| W
    AC --> RUN["<b>Running</b>"] --> SCH["<b>Scheduler.schedule()</b><br/>1. 计算 remaining tokens<br/>2. 分配 Token Budget<br/>3. allocate_slots()<br/>4. 生成 SchedulerOutput"]
    SCH --> GPU["<b>GPU 执行</b><br/>• Prefill / Chunked Prefill<br/>• Decode / Speculative Decode"]
    GPU --> UPD["num_computed_tokens 更新"]
    UPD -->|"完成"| DONE["<b>完成</b><br/>释放 KV Cache"]
    UPD -->|"未完成：进入下一轮"| SCH
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class AR,UPD card
    class W waiting
    class AC,SCH compute
    class RUN request
    class GPU,DONE memory
```

因此，本章的结论是：

> **vLLM Scheduler 并不是简单地维护一个“当前 Batch”。它实际上是在每一个 iteration 中，结合 Token Budget、Request 状态和 KV Cache 可用空间，动态决定哪些 Request 可以执行，以及每个 Request 本轮可以推进多少 token。**

而 Continuous Batching、Chunked Prefill 和 Mixed Batch，实际上都可以从这个统一的资源调度模型中自然推导出来：一份预算同时分给 prefill 的一块、decode 的一个和投机解码的 1+K 个，三者在调度器眼里没有类型差别，只有「本轮推进几个 token」的差别。

> **LLM Serving 的 Scheduler，本质上不是在调度“Batch”，而是在动态调度一组具有不同计算需求和不同 KV Cache 状态的 Request，并通过 Token Budget 将有限的 GPU 计算能力分配给它们。**

这也是为什么同一轮 GPU forward 里可以同时有长 Prompt 的 Prefill、Chunked Prefill 的一块、普通 Decode、Speculative Decode 和刚被接纳的新请求五种东西，而不需要为每一种 workload 设计一套完全独立的 Scheduler。

**Take Away**:

1. **Continuous Batching**：Request 可以在每个 iteration 动态加入和退出。
2. **Chunked Prefill**：一个超长 Request 也不能无限制地独占一轮计算。
3. **Token Budget**：Scheduler 为每个 iteration 设置一个 token 数量上限，以控制本轮 GPU 的最大调度工作量；在此基础上，再结合 Request 的 token 推进需求和 KV Cache 可用空间，决定每个 Request 实际推进多少 token。
4. **Mixed Batch**：Prefill、Decode 和 Speculative Decode 可以在同一轮自然共存，因为它们最终都被统一表示成 token 推进需求。
5. **Admission Control + Preemption**：Token Budget 解决“算多少”，KV Cache 管理解决“能不能装下”。

<details markdown="1">
<summary><b>📂 本章源码导航</b></summary>

| 想看什么                     | 从哪开始                                                       |
| ------------------------ | ---------------------------------------------------------- |
| **Scheduler 核心调度逻辑**     | `vllm/v1/core/sched/scheduler.py` → `Scheduler.schedule()` |
| **Request 状态与生命周期** | `vllm/v1/request.py` → `RequestStatus`；终态判定 `vllm/v1/core/sched/utils.py` → `check_stop()`；阻塞子状态 `Scheduler._try_promote_blocked_waiting_request()` |
| **Token Budget**         | `Scheduler.schedule()` → `max_num_scheduled_tokens`        |
| **KV Cache 分配**          | `vllm/v1/core/kv_cache_manager.py` → `allocate_slots()`    |
| **Prefix Cache**         | `vllm/v1/core/kv_cache_manager.py` / `block_pool.py`       |
| **Preemption**           | `Scheduler._preempt_request()`                             |
| **Scheduler → Executor** | `SchedulerOutput`                                          |
| **调度循环与线程** | `vllm/v1/engine/core.py` → `EngineCoreProc.run_busy_loop()`、`_process_input_queue()`、`_process_engine_step()`、`process_input_sockets()` / `process_output_sockets()`、`preprocess_add_request()`；`EngineCore.step()` / `step_with_batch_queue()`；并发批数 `vllm/config/vllm.py` → `VllmConfig.max_concurrent_batches` |
| **Scheduler → Worker 的投递** | `vllm/v1/executor/multiproc_executor.py` → `MultiprocExecutor.execute_model()` / `sample_tokens()` / `collective_rpc()` |
| **执行层 InputBatch 构造** | `GPUModelRunner._update_states()` / `_prepare_inputs()`，见[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量) |

Table: Scheduler 源码导航

</details>

## 八、自测

1. `max_num_batched_tokens = 8192`、`max_num_seqs = 256`：running 里有 200 个 decode 请求，waiting 里一个 6000 token 的新请求——这一步怎么调？

   <details markdown="1"><summary>答案</summary>

   200 个 decode 各 1 个 token 用掉 200；剩余 7992 给新请求做 chunked prefill 的第一段（6000 全部放得下）；下一步它再进 1 个 decode token。若 budget 只剩 4000，则只 prefill 前 4000，下一步再 2000。

   </details>

2. KV 块用尽时 vLLM 抢占谁、怎么抢？为什么 V1 选重算不选 swap？

   <details markdown="1"><summary>答案</summary>

   从 running 队列尾部（最晚来的）抢占，释放它全部块、状态设为 PREEMPTED 并放回 waiting 队首（FCFS；PRIORITY 抢优先级最低的，按优先级插回），`num_computed_tokens` 清零；重算的代价在 prefix cache 存在时远低于理论最坏（前缀块大多还在缓存里），而 swap 到 CPU 要 PCIe 拷贝且管理复杂。

   </details>

3. 为什么说“调度单位是 token 不是 request”？这句话把哪四种技巧统一了？

   <details markdown="1"><summary>答案</summary>

   Scheduler 对每个请求只决定“这一轮推进多少 token”，prefill 与 decode 只是取值不同（N 个 vs 1 个）；Continuous Batching（每步重组）、Chunked Prefill（prefill 分几轮）、投机解码（decode 每轮 1+K 个）、混合批次（同一 batch 里两者共存）都是这个模型的不同取值。

   </details>

4. token budget 调大、调小各对 TTFT、TPOT、吞吐有什么影响？

   <details markdown="1"><summary>答案</summary>

   调大：新请求的 prefill 一次做完，TTFT 低、吞吐高，但同批 decode 请求这一步等更久，TPOT 抖；调小：TPOT 平稳，长 prompt 要多轮才算完，TTFT 变长。它是延迟与吞吐之间的旋钮，按 SLO 定。

   </details>

5. FCFS 下一个 20K token 的请求会怎么影响后面的短请求？优先级调度解决了什么、没解决什么？

   <details markdown="1"><summary>答案</summary>

   它先到就先占 KV 与 budget，后面的短请求排队（TTFT 高）；优先级让高优先级请求排到 waiting 前面甚至抢占低优先级 running 请求，解决“谁先”，但不改变“长请求占 KV 久”这个事实——公平性最终受 KV 容量限制。

   </details>

6. 一个请求的状态机有哪几个主要状态？从 WAITING 到 RUNNING 要过哪些检查？哪三个等待子状态这一轮一定不会被调度？

   <details markdown="1"><summary>答案</summary>

   WAITING → RUNNING → FINISHED_*；KV 不够时 RUNNING 被抢占成 PREEMPTED（放回 waiting，FCFS 在队头），重新准入后直接回 RUNNING。准入要 token budget 有剩余、running 数（含停下的流式会话）未到 `max_num_seqs`、`allocate_slots()` 分得到块、（有 LoRA 时）`max_loras` 未满，且本轮没有发生过抢占。`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（语法没编译完）、`WAITING_FOR_REMOTE_KVS`（外部 KV 没收完）、`WAITING_FOR_STREAMING_REQ`（流式会话在等下一段输入）放在 `skipped_waiting`，`_try_promote_blocked_waiting_request()` 解除阻塞之前一律跳过。

   </details>

7. 一个请求完成时 `Scheduler` 与 `KVCacheManager` 各做什么？块立刻能被别的请求用吗？

   <details markdown="1"><summary>答案</summary>

   Scheduler 在 `update_from_output()` 里由 `check_stop()` 把状态设成终态，把请求移出 running、生成输出；`_free_request` 调 `KVCacheManager.free` 把请求的块 `ref_cnt -= 1`，为 0 的块进空闲队列**尾部**并保留哈希——能被新请求作为空闲块取用（取走时才驱逐哈希），也可能先被 prefix cache 命中复用；共享块要等所有引用者完成。PD 分离下若 Connector 的 `request_finished()` 要求延迟释放，块要等 `finished_sending` 才还。

   </details>

8. 默认多进程部署下，一个新请求从 ZMQ 到进入 `Scheduler` 的 waiting 队列，经过 EngineCoreProc 的哪个线程、哪几步？`step()` 发出前向后为什么不立刻等结果？

   <details markdown="1"><summary>答案</summary>

   输入线程 `process_input_sockets()` 收 ZMQ、msgspec 解码，`preprocess_add_request()` 用 `Request.from_engine_core_request()` 构造 `Request`（顺带算好块哈希）后放进 `input_queue`；主线程 `run_busy_loop()` 的 `_process_input_queue()` 取出它，交给 `Scheduler.add_request()`。`execute_model(..., non_block=True)` 只拿一个 future，GPU 跑前向的这段时间里主线程先算 `get_grammar_bitmask()`，再调 `sample_tokens()` 等结果；开 async scheduling 时 `step_with_batch_queue()` 更进一步，在第 N 轮的结果回来之前就排第 N+1 轮。

   </details>

[^q0]: vLLM 的 Scheduler 没有「prefill 阶段」与「decode 阶段」，调度的单位是 token 不是 request。每一步先服务 running 队列（每个请求至少推进 1 个 token，KV 不够就按 LIFO 抢占最晚来的请求、释放它的块），再从 waiting 队列按 FCFS（或优先级）准入新请求，直到 token budget（`max_num_batched_tokens`）、`max_num_seqs` 或 KV 块用尽。与传统「固定 batch → 执行 → 完成」相比，这是「每步从 running + waiting 里重新装一个 token 级的 batch」。详见[第二章](#二continuous-batching为什么-batch-必须动态变化)、[第六章](#六admission-control-与-preemptionkv-cache-不够怎么办)。
[^q1]: decode 请求 1 个；新请求的 prefill 在 chunked prefill 下可以只推进 budget 剩余的部分——一个 8K 的 prompt 被切成几轮，每轮与其他请求的 decode 混在同一个 batch，长 prefill 不独占 GPU、decode 的 TPOT 稳定。token budget 是把吞吐与延迟连起来的旋钮——大 budget 吞吐高、TTFT 低但 TPOT 抖，小 budget 反之。详见[第三](#三chunked-prefill为什么一个-request-也不能一次吃完)至[五章](#五mixed-batch为什么-prefilldecode-与-speculative-可以共存)。
[^q2]: 靠 **chunked prefill**：一个 32K token 的 prompt 不在一轮里全部 prefill（那会独占整轮预算、让所有 decode 请求停一拍、TPOT 抖动），而是按本轮 token budget 的剩余量切成若干 chunk，每轮推进一段（`num_computed_tokens` 逐轮增加、直到追上 `num_tokens`），与其他请求的 decode 混在同一个 batch 里；代价是这个请求的 TTFT 变长，换来的是其他请求的 TPOT 平稳与 GPU 每轮都被喂满。
[^q3]: 每轮的额度是 **token budget** = `max_num_scheduled_tokens`（如 512）：这一轮所有请求新计算的 token 数之和 $$\sum \text{num\_new\_tokens}_i$$ 不能超过它，同时还受 `max_num_seqs` 与 KV cache 块是否分得出的约束。分配方式：先遍历 running 队列，decode 请求各要 1 个 token（投机解码时 $$k+1$$）、未完成 prefill 的请求要 $$\min(\text{还差的 token 数}, \text{剩余预算})$$；再用剩余预算从 waiting 队列按顺序接新请求（chunked prefill 让它们只拿到剩余的部分）；任何一个请求分不到 KV 块就触发抢占——所以调度的是 token 这种资源，请求只是资源的归属对象。
[^q4]: **抢占（preemption）**：当一个 running 请求下一步需要新的 KV 块而 BlockManager 分不出来时，Scheduler 从 running 队列**尾部**（最晚到的）开始把请求挤出去、释放它们的块，直到前面的请求能分到；被挤出的请求回到 waiting 队列（FCFS 在头部，PRIORITY 按优先级插入），用两种方式之一恢复——**重算**（丢掉 KV，之后重新 prefill，V1 的默认）或 **swap**（把 KV 块拷到 CPU 内存、之后再拷回）。所以 Scheduler 同时受计算约束（token budget）与显存约束（KV 块）：前者决定这一轮最多推进多少，后者决定哪些请求有资格被推进，两者任一不满足都不能把请求放进这一轮。
