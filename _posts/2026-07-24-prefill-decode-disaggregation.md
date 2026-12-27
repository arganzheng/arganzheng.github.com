---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（10）：PD 分离：从资源混部走向计算解耦
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-26
---

> **更新 @2026-12-26**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0（2026-12-07）发布于本文日期之后。

> **版本说明**：实现以 vLLM v0.35.0（tag `4cc0dd4`）为准，重点走读 **NIXL pull + 示例 Proxy** 这条交接路径。文中的耗时是按带宽和前几篇的估算公式算出来的，不是实测。

前面几篇讲了一个推理实例怎样通过 Scheduler、KV Cache Manager、Model Runner 和多卡执行器，把动态到来的请求组织成持续运行的 GPU 工作负载。

现在考虑一个常见冲突：一批用户正在逐 token 接收回答，另一个用户提交了一份长文档。前者希望每一步稳定推进，后者希望尽快处理完长 Prompt。两者都要用 GPU，却未必需要相同的 batch、并行策略和资源配比。

把 Prefill 和 Decode 放到不同实例，就不用再抢同一批卡，但会带来新的问题：**Prefill 产生的上下文状态怎么办？[^q0] Decode 何时才能接管？[^q1] 如果 Decode 已经满了，Prefill 还该继续接收请求吗？[^q2]**

这就是 Prefill/Decode Disaggregation，简称 **PD 分离**。它同时改变计算、状态和调度的边界。

## 一、总览：先看为什么拆，再回答三个设计问题

先讲为什么要拆分。决定拆开之后，要依次回答**三个设计问题**：计算如何拆、状态如何交接、系统如何协同。这三章只讲原理和算例，接着用一章看 vLLM 怎样逐个实现，最后判断什么时候值得分离。

### 1. 本篇的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：本篇主线：为什么要拆分 → 计算如何拆 → 状态如何交接 → 系统如何协同 → vLLM 怎样实现 → 何时值得分离
flowchart TB
    C2["<b>为什么要拆分（第二章）</b><br/>• Prefill 与 Decode 的资源画像<br/>• 共置的干扰与优势<br/>• Chunked Prefill 能解决什么、不能解决什么<br/>• 吞吐、Goodput 与延迟目标"]
    subgraph Q3["三个设计问题（第三到五章）"]
        direction TB
        C3["<b>计算如何拆（第三章）</b><br/>• 从共置到分离，架构和各对象的职责怎样变<br/>• P 算到哪里、D 从哪里接：首 token 由谁产生<br/>• 两侧各自的 batch、TP / PP、硬件与实例数"]
        C4["<b>状态如何交接（第四章）</b><br/>• 交接契约：传什么、何时可用、何时释放<br/>• Pull、Push 与经缓存池交接<br/>• KV 数据量、布局与异构 TP 映射<br/>• 拓扑、粒度与计算通信重叠"]
        C5["<b>系统如何协同（第五章）</b><br/>• 联合选择 P 与 D、KV Affinity<br/>• 容量配比、独立扩缩容与背压<br/>• 失败与状态恢复"]
        C3 -- "拆开之后，Decode 仍要用<br/>Prefill 算出的 KV" --> C4
        C4 -- "单个请求交接正确之后，<br/>看大量请求" --> C5
    end
    C6["<b>vLLM 怎样实现（第六章）</b><br/>• 计算<br/>◦ P、D 两组 vLLM 实例，用 kv_role 区分<br/>◦ 两侧各有自己的 Scheduler<br/>• 状态<br/>◦ Scheduler-side 与 Worker-side Connector<br/>◦ 源块租约与加载失败的处理<br/>◦ 一次 NIXL pull 的完整时序<br/>• 协同<br/>◦ 示例 Proxy、KVCacheEvent、kv_load_failure_policy<br/>◦ 路由、扩缩容与整体背压靠外部系统"]
    C7["<b>综合判断：何时值得分离（第七章）</b><br/>• 架构与生态组件怎样组合<br/>• 哪些因素决定分离的收益<br/>• 怎样与共置公平比较"]
    C2 -- "共置的干扰只能缓解，<br/>于是把两个阶段拆开" --> C3
    C5 -- "三个问题的原理讲完，<br/>逐个看代码怎样落实" --> C6
    C6 -- "收益与代价都清楚了，<br/>判断值不值" --> C7
    classDef why fill:#f5f5f5,stroke:#616161
    classDef comp fill:#fdf0e6,stroke:#c9793a
    classDef one fill:#eff9f4,stroke:#4b9477
    classDef many fill:#eef5ff,stroke:#5880b4
    classDef impl fill:#f5effa,stroke:#8763a8
    classDef judge fill:#fff8e1,stroke:#f9a825
    class C2 why
    class C3 comp
    class C4 one
    class C5 many
    class C6 impl
    class C7 judge
```

**说明**：

- **为什么要拆分**（[第二章](#二为什么要拆分共置的干扰去不掉)）：共置时 Prefill 与 Decode 争同一份资源，Chunked Prefill 只能缓解其中一种干扰。
- **计算如何拆**（[第三章](#三计算如何拆从一个实例到两组实例)）：从哪里切开、各个对象的职责怎样变、两侧能各自选什么配置。
- **状态如何交接**（[第四章](#四状态如何交接从请求契约到-kv-传输)）：这是**单请求尺度**。计算拆开了，上下文依赖切不断，一份 KV 要从 P 正确交到 D。
- **系统如何协同**（[第五章](#五系统如何协同从单请求正确到集群高效)）：这是**集群尺度**。大量请求同时流经两个池子，路由、容量配比、背压和故障恢复决定端到端是否高效。
- **vLLM 怎样实现**（[第六章](#六vllm-怎样实现计算状态协同)）：前两个问题 vLLM 都有完整实现，第三个只做了一部分，其余要靠外部系统。
- **综合判断**（[第七章](#七综合判断如何组合架构何时值得分离)）：在什么负载、网络和 SLO 下，分离的收益盖得过交接的代价。

两种尺度要一起看。只看单请求，容易把 PD 分离理解成一次 RDMA；只看集群，又容易停留在「独立扩缩容」「缓存感知调度」的口号。

### 2. 分离之后多出来的那条链

下文把做 Prefill 的实例叫 P，做 Decode 的实例叫 D，站在它们前面选实例、转发请求的服务叫 Proxy（也叫 Router）。

共置时一次请求只在一个实例里走完。分离之后，同一份 KV 要跨两个实例，还要有人决定谁配谁。第四、五章讲的机制都挂在这条新链上。它的末端有一条反馈边：交接排不开，会反过来卡住入口。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：分离之后多出来的那条链，以及它反过来卡住入口的那条边
flowchart TB
    R["<b>Proxy 联合选 P 与 D（第五章第 1、2 节）</b><br/>• 两端要一起选：P 看前缀命中，D 看剩余容量<br/>• 只按其中一端选，另一端会成为瓶颈"] --> P["<b>P 算完 prompt，并保留源块（第四章第 1 节）</b><br/>• 请求在 P 侧已经「做完」，响应已返回<br/>• 源块不能释放，要等 D 读完"]
    P --> T["<b>KV 从 P 搬到 D（第四章第 4、5 节）</b><br/>• 搬的量由层数、KV head、dtype 和前缀长度决定<br/>• 两端的块号互不相干，靠描述符按字节片段对应<br/>• 可以与计算重叠，但藏不掉完成通知"]
    T --> D["<b>D 先分配目标块，再接收、再接管生成（第四章第 1 节）</b><br/>• 块可寻址不等于可读<br/>• 收齐之前请求挂在等远端 KV 的状态上"]
    D --> F["<b>两侧各自释放（第四章第 1 节）</b><br/>• D 通知读完，P 才解除保留<br/>• 这段时间里同一份 KV 占着两边的显存"]
    F -.->|"交接排不开 → P 连接纳都做不到（第五章第 3、4 节）"| R
    classDef route fill:#eef5ff,stroke:#5880b4;
    classDef mem fill:#eff9f4,stroke:#4b9477;
    classDef net fill:#fff8e1,stroke:#f9a825;
    class R route;
    class P,D,F mem;
    class T net;
```

**说明**：

- **Proxy 联合选 P 与 D**（[第五章第 1](#1-请求路由为什么需要联合选择-p-与-d)、[2 节](#2-kv-affinity缓存收益与负载均衡的冲突)）：这是分离引入的第一个新决定。它不在 vLLM 里：vLLM 两侧各自只做本地调度，谁配谁由外部编排层决定。
- **P 算完 prompt，并保留源块**（[第四章第 1 节](#1-一次请求的交接契约传什么何时可用何时释放)）：P 侧的请求结束了，它的显存却还不能收。这是后面容量模型里「待交接 KV」那一项的来源。
- **KV 从 P 搬到 D**（[第四章第 4](#4-传输代价kv-数据量布局与异构-tp-映射)、[5 节](#5-传输优化拓扑粒度与计算通信重叠)）：搬多少是算得出来的，搬得多快取决于拓扑。两端的本地块号没有全局含义，所以必须有一份描述两端字节片段对应关系的元数据。
- **D 先分配目标块，再接收、再接管生成**（[第四章第 1 节](#1-一次请求的交接契约传什么何时可用何时释放)）：顺序是先分配再收。收齐之前，这个请求占着 D 的显存却不能算，这是容量模型里「接收预留」那一项。
- **两侧各自释放**（[第四章第 1 节](#1-一次请求的交接契约传什么何时可用何时释放)）：释放的触发点在对端。这是跨实例所有权，本地引用计数表达不了。
- **那条反馈边**（[第五章第 3](#3-容量配比p-的生产网络的搬运与-d-的消费)、[4 节](#4-独立扩缩容与背压为什么局部扩容可能加剧拥塞)）：P 产出的 KV 没人及时消费时，积压压在两侧显存里，P 很快连新请求都接不进来。所以除了保证单请求正确，还要有联合容量控制和背压。

### 3. 本文的章节安排

| 章 | 主题 | 要回答的问题 |
|---|---|---|
| 二 | 为什么要拆分 | 共置干扰来自哪里？<br/>为什么 Chunked Prefill 之外还需要分离？<br/>衡量收益看吞吐还是 Goodput？ |
| 三 | 计算如何拆 | 两个阶段的工作负载与延迟目标不同，却共用资源和配置<br/>从哪里切开？两侧怎样各自配置？拆开有什么代价？ |
| 四 | 状态如何交接 | 计算可以拆开，上下文依赖不能切断<br/>传什么、何时可用、何时释放？<br/>要传多少、传多久？布局不同怎么办？ |
| 五 | 系统如何协同 | 两个阶段分别高效，不代表端到端高效<br/>如何路由、分配容量、传播背压、处理失败？ |
| 六 | vLLM 怎样实现 | 三个问题各落在哪些代码和配置上？<br/>哪些要靠外部系统？ |
| 七 | 综合判断 | 架构与生态组件如何组合？<br/>在什么负载、网络和 SLO 下值得分离？ |
| 八 | 本文小结 | 三个问题的答案与容易混淆的概念 |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

算例和前几篇一致：**Llama-3-70B、BF16 KV，每个请求 2050 个 token 的 prompt，生成 300 个 token**；P 和 D 各用一台 8×H100，TP = 8，另有说明的除外。

## 二、为什么要拆分：共置的干扰去不掉

**PD 共置（colocation）**是指：同一请求的 Prefill 和 Decode 由同一个推理实例接续执行，使用该实例的模型权重、KV Cache 和调度体系。前面几篇讲的都是这种方式。

### 1. Prefill 与 Decode 的资源画像

对于常见的 decoder-only Transformer，Prefill 一次处理一段输入，多个 token 可以并行参与矩阵乘法；普通自回归 Decode 每轮为每条序列推进一个 token，直到满足停止条件。两者使用同一套模型，却有不同的算子形状和状态访问模式。

| 维度 | Prefill | Decode |
|---|---|---|
| 单次前向中的 token | 一段 Prompt 或其中一个 chunk | 通常每条序列一个 token；投机验证等路径例外 |
| 权重读取的摊销 | 多个输入 token 共用一次较大的矩阵运算，较易摊薄权重访问 | 主要依赖 batch 中的并发请求摊薄权重访问 |
| KV 行为 | 计算并写入输入 token 的 KV，使用需要的历史上下文 | 持续读取已有上下文并追加新 KV |
| 常见瓶颈 | 大 GEMM 的计算，长上下文 attention 也可能显著 | 权重 / KV 带宽、访存延迟、通信、launch 或 CPU 调度 |
| 主要延迟目标 | 尽快完成输入处理，改善 TTFT | 稳定推进每一步，控制 ITL / TPOT |
| 状态驻留 | 共置时通常会继续为后续 Decode 保留 | 状态随着生成增长，持续时间可能很长 |

Table: Prefill 与 Decode 的资源画像

「Prefill 是 compute-bound、Decode 是 memory-bound」可以作为起点，但不是架构定律。Prefill 的 batch 太小未必能用满算力；大 batch Decode 可以形成更高效的 GEMM；MoE 可能受 expert 通信与负载不均影响；滑窗、MLA、量化又会改变 KV 流量。不能据此固定地给 P 配「计算卡」、给 D 配「便宜卡」。

真正应该测的是：**在指定模型、上下文分布和延迟目标下，两阶段分别需要什么资源组合。**

### 2. 共置为什么产生干扰，又有什么优势

**2.1 两种干扰：执行时间与状态容量**

第一种在执行时间上。一个长 Prompt 进入混合 batch 后，这一步的执行时间会显著增加。Decode 请求只新增一个 token，也要等这一步完成，表现为 ITL 尖峰。反过来完全优先 Decode，Prefill 会长时间拿不到 token budget，表现为 TTFT 增加。

第二种在状态容量上。长生成请求持续占据 KV block，新请求即使有计算预算，也可能因分不到 block 无法接纳。**GPU 计算有空隙，不等于有足够的 KV 容量接入新请求。**

- 长 Prompt 进入混合 batch → 本步执行变长 → 已有请求的 ITL 上升
- 长生成持续占用 KV → 新请求难以分配 block → 排队变长，TTFT 上升

P/D 分离移除的是两种负载在同一 GPU 资源域内的直接竞争。D 内部的长短上下文干扰、通信拥塞、抢占、共享网络竞争仍然存在，尾延迟不会被彻底消除。

**2.2 共置的优势**

- **权重和容量共享**：同一副本服务两阶段，不必分别为 P、D 配置可执行副本；
- **阶段切换无需跨实例搬 KV**：没有额外握手、网络传输和目标端分配等待；
- **资源池化**：流量从输入密集转向输出密集时，同一批 GPU 可以直接改变工作比例，不必等扩缩容；
- **批处理有优化空间**：调度器可以把不同请求的 Prefill / Decode 组合起来，利用合适的算子形状；
- **故障域和部署较简单**：请求不需要跨两个服务执行状态交接。

分离后，两侧通常各持有完整模型的相应分片，且在交接窗口内源、目标 KV 同时存在。固定总 GPU 数下，给 P 的卡就不能同时作为 D 的独立容量。若一侧长期空闲，这种资源切分会损失共置的池化收益。

所以分离的理由是：**当共享带来的干扰与配置耦合，超过共享节省的资源和协调成本时，独立资源域才更划算。**

### 3. Chunked Prefill 能解决什么、不能解决什么

Chunked Prefill 把一个长 Prompt 分到多步里算，缩小每一步的 Prefill 工作量，让 Decode 有更频繁的执行机会。每步能算多少由 token budget、剩余输入和资源约束共同决定，`long_prefill_token_threshold` 可以再加一个上限（[《Scheduler》](/scheduler-batch-and-fairness.html)）。

chunk 大小的取舍：

- chunk 大：Prefill 更容易形成高效 GEMM，但一次执行对 Decode 的延迟影响更大；
- chunk 小：更容易限制每步干扰，却可能增加 Prefill 的步数与调度开销，损失矩阵运算效率。

三种做法放到同一条时间轴上，各自把干扰放在不同的位置（图中 d 为一步 Decode，c1～c4 为长 Prompt 的四个 chunk，步长只示意先后，不等长）：

![三种做法在同一时间轴上的干扰位置](/img/in-post/prefill-decode-disaggregation-interference-timeline.svg)

**说明**：

- **整段共置**：干扰集中成一次 ITL 尖峰。
- **Chunked Prefill**：把尖峰摊成每步一点，但长 Prompt 的首 token 要等多步。
- **PD 分离**：D 的时间线不再被 Prompt 打断，代价是新请求的 TTFT 多出交接与 D 就绪等待两段。
- 三条 TTFT 里哪一条最短，取决于 P 的排队、交接时间和 D 的拥塞程度，不能从图形上直接判定。

代入数字。64 个请求正在生成，每步约 10 ms；每多读一个 prompt token，这一步约多 45 µs（[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)）。这时来了一个 2050 token 的请求，不排队，三种做法各要多久：

![一个 2050 token 的 prompt 到来时，三种做法的每步时间与 TTFT](/img/in-post/prefill-decode-disaggregation-interference-numbers.svg)

**说明**：

- **整段共置**：这一步是 10 + 2050 × 0.045 ≈ 102 ms，正在生成的 64 个请求都卡 102 ms，是平时的 10 倍。
- **每步最多 512 个 token**：前四步各 10 + 512 × 0.045 ≈ 33 ms，最后剩 2 个 token。卡顿从 102 ms 降到 33 ms，但要连续卡四步，新请求的首 token 也从 102 ms 推迟到约 142 ms。
- **PD 分离**：D 上的 64 个请求始终是 10 ms 一步。新请求在 P 上算 92 ms，KV 传 13 ms（八个 rank 共用一张网卡，算法见[第四章第 5 节](#5-传输优化拓扑粒度与计算通信重叠)），再在 D 上算一步 10 ms，约 116 ms。

Chunked Prefill 解决的是**同一资源域内的时间切分**，硬件、并行度和 KV 容量仍然共享。即使调出一个不错的 chunk size，P 和 D 也不能在同一副本中各自使用不同的 TP / PP 配置。

两种方案可以一起用：PD 分离后的 P 实例仍可用 Chunked Prefill 管理长短 Prompt、控制单步规模。这时它优化的是 P 池内部，保护的是同一个 P 上的其他 Prompt。

### 4. 吞吐、Goodput 与延迟目标

vLLM 的文档 `docs/features/disagg_prefill.md` 强调分离可以分别调节 TTFT / ITL、控制尾部 ITL，并提醒：

> Disaggregated prefill DOES NOT improve throughput.

它的工程含义是：**不要把打开 PD 分离当成直接增加 token/s 的开关。** 分离没有减少模型计算，反而增加了传输与协调。整个系统的结果取决于配置、负载与评价口径，这句提醒也不能扩大成「任何 PD 系统在任何负载下都不可能提高吞吐」。

评价口径至少有三个：

1. **Raw throughput**：不考虑延迟是否达标，单位时间完成多少请求或 token；
2. **Goodput**：满足指定 SLO 的请求数除以观测时长；
3. **资源效率**：每张 GPU 或每单位成本获得多少 Goodput。

例如把本文的请求级 Goodput 写成：

$$
G = \frac{N_{\text{requests meeting all selected SLOs}}}{T_{\text{observation}}}
$$

一套配置可能总 token/s 较低，却在严格 TTFT 和 TPOT 门槛下完成更多有效请求；也可能只改善 ITL，却因额外排队而让 TTFT 失败。评价时必须同时报告吞吐、SLO 达标率与资源预算，而不是只选其中最漂亮的一项。

[DistServe（OSDI 2024）](https://arxiv.org/html/2401.09670v3)把两阶段资源分配、并行方式与带宽感知放置联合优化，研究的是 SLO 约束下的 per-GPU goodput。这说明容量规划属于 PD 原理本身，而不是可有可无的运维附录；论文的具体收益则不能直接当作当前 vLLM 配置的性能承诺。

## 三、计算如何拆：从一个实例到两组实例

### 1. 从共置到分离：架构发生了什么变化

共置的实例可以是一张卡，也可以通过 TP / PP 跨多卡甚至跨节点。所以「共置」不等于「单机」，「分离」也不一定跨节点。

```mermaid
%% 图：PD 共置：同一个 vLLM 实例的 Scheduler 统一安排 Prefill 与 Decode，KV 在本地
flowchart TB
    C[客户端] --> R[入口 / 副本路由]
    subgraph I[同一个 vLLM 实例，可跨多卡]
        E[API / AsyncLLM / EngineCore] --> S["<b>Scheduler</b><br/>统一安排 Prefill 与 Decode"]
        S --> K["<b>KVCacheManager / BlockPool</b><br/>本地逻辑块与引用管理"]
        S --> X[Executor / Worker / ModelRunner]
        X --> G[模型计算与本地 KV Cache 张量]
        K -.->|块分配元数据| X
    end
    R --> E
```

这里的「本地」指**实例负责的执行与存储资源**，不要求所有状态在同一个进程里。Scheduler 维护的 block 元数据与 Worker GPU 上的 KV 张量，本来就是不同层次的对象。

**PD 分离**将 Prefill 与 Decode 放到独立的实例或实例池里。两侧仍然是完整的推理运行时，但承担不同的主要工作：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
%% 图：PD 分离：外部 Proxy 选择 P、D 实例，两侧各有 Scheduler-side 与 Worker-side Connector，KV 从 P 流向 D
flowchart TB
    C[客户端] --> R["<b>外部 Proxy / Router</b><br/>• 选择 P、D<br/>• 编排交接与输出"]
    R --> PE
    R --> DE
    subgraph P[Prefill 实例 / 池]
        PE[API / EngineCore] --> PS["<b>P Scheduler</b><br/>安排 Prompt 计算"]
        PS --> PK["<b>P KVCacheManager</b><br/>分配、缓存、保留待交接块"]
        PS --> PW["<b>P Worker / ModelRunner</b><br/>生成 KV"]
        PS -.-> PC[Scheduler-side Connector]
        PC -.-> PX[Worker-side Connector]
        PW --> PG[P GPU KV Cache]
        PX --- PG
    end
    subgraph D[Decode 实例 / 池]
        DE[API / EngineCore] --> DS["<b>D Scheduler</b><br/>• 接纳<br/>• 等待 KV<br/>• 安排生成"]
        DS --> DK["<b>D KVCacheManager</b><br/>目标块预分配、复用与回收"]
        DS --> DW["<b>D Worker / ModelRunner</b><br/>读取 KV 并持续生成"]
        DS -.-> DC[Scheduler-side Connector]
        DC -.-> DX[Worker-side Connector]
        DW --> DG[D GPU KV Cache]
        DX --- DG
    end
    PX ==>|KV 数据：直接传输或经缓存层| DX
    PX <-.->|握手、完成通知等控制协议| DX
```

图中的粗线表示 KV 数据从 P 流向 D，**不表示一定由 P 发起传输**：Pull 由 D 发起读取，Push 由 P 发起写入。实例池、缓存池和外部路由策略也不一定部署成图中一一对应的进程。

与共置相比，各个对象的职责都有变化：

| 对象 | PD 共置 | PD 分离后的职责变化 |
|---|---|---|
| 外部入口与路由 | 为请求选择一个推理副本，通常在该副本完成生成 | 选择 P / D 组合，编排两阶段，关联请求身份、参数、超时和输出；还要考虑状态位置与交接成本 |
| EngineCore 与 Scheduler | 在同一个资源域里协调 Prefill、Decode、token budget、接纳和抢占 | 两侧独立调度<br/>P 主要安排 Prompt 计算，D 需要把远端 KV 的匹配、预分配、等待与就绪纳入调度<br/>两者不会自动合成一个全局 Scheduler |
| KVCacheManager / BlockPool | 管理本实例的块分配、前缀复用、引用与回收 | 两侧仍各管各的本地块；增加源块保留、目标块预留和远端到本地的映射，跨实例生命周期由 Connector 与上层协议协作 |
| Worker / ModelRunner | 在本实例 KV 上执行前向与采样 | 经 Connector 接入传输和完成反馈，在数据就绪后使用 KV；不能因为 Scheduler 已分配目标块就认为字节已经有效 |
| KV 张量与模型权重 | 同一模型副本完成两阶段，KV 不需在阶段切换时额外跨实例复制 | P、D 通常都要持有可执行模型的权重分片；交接期间 KV 可能同时占据两端空间，还可能需要中转与布局转换 |
| 容量与故障控制 | 主要围绕单实例容量、队列和副本扩展 | 联合观察 P、网络、D 三方能力，处理在途 KV、背压、传输失败和节点故障 |

Table: PD 共置与 PD 分离后各对象的职责变化

> **PD 分离不会自动把两个 KVCacheManager 变成一个分布式缓存管理器，也不会自动产生一个全局调度器。**

原来的本地管理器没有消失。新增的是跨实例交接契约，以及把本地状态变化连接起来的控制机制。共享 KV 索引、生产级路由和弹性控制可以由外围系统提供，它们同样决定 PD 系统能否有效运行。

### 2. P 算到哪里、D 从哪里接：首 token 由谁产生

设输入为 $$x_1,\ldots,x_N$$。P 完成 Prefill 后，最后位置的 logits 已可用于采样第一个输出 $$y_1$$。切分点因此有两种选法：

- **P 产出首 token**：P 采样并返回 $$y_1$$，再将 prompt KV 和接续信息交给 D；D 处理 $$y_1$$ 后生成 $$y_2$$。
- **D 产出首 token**：P 只向编排层交付 KV 等信息，D 自己产出客户端看到的 $$y_1$$。若没有传 logits 或最后隐藏状态，D 可重算末尾输入 $$x_N$$ 得到所需 logits。

以 2050 个 token 的 prompt 为例，两种选法各自算什么：

| 切分点 | P 算什么 | D 收到什么 | D 的第一步算什么 |
|---|---|---|---|
| P 产出首 token | $$x_1$$ 到 $$x_{2050}$$，采样得到 $$y_1$$ | 2050 个 token 的 KV 和 $$y_1$$ | 用 $$y_1$$ 算出 $$y_2$$ |
| D 产出首 token | $$x_1$$ 到 $$x_{2050}$$ | 2050 个 token 的 KV | 重算 $$x_{2050}$$ 这一个位置，采样得到 $$y_1$$ |

Table: 首 token 的两种切分点

第二种多算一个位置，换来的是交接更简单：客户端看到的 token 全部来自 D，不用在两个实例之间拼接采样状态和输出流。vLLM 示例 Proxy 走的就是第二种（[第六章第 1 节](#1-计算两组实例各管一个阶段)）。**D 重算的是最后一个输入 token 的前向，不是把 P 采样的输出 token 当作原输入追加进去。**

第一种让 P 先流式返回，KV 传输可能不再计入 TTFT，却会暴露为第一个与第二个输出之间的长间隔。提前返回一个 token，不等于完整的延迟问题已经解决。

### 3. 两侧各自怎样配置

拆开之后，P 和 D 可以分别配置：

| 自由度 | P 侧可能追求 | D 侧可能追求 | 新增约束 |
|---|---|---|---|
| Batch 与调度 | 较高输入吞吐、受控 TTFT、长短 Prompt 公平性 | 稳定 ITL、持续 batch、合适的并发 | 接纳速率与网络、D 容量必须匹配 |
| TP / PP | 满足 Prompt 计算时限的并行策略 | 满足逐 token 延迟和显存容量的策略 | KV 分片可能需要重组，不能只复制相同 block ID |
| 硬件与拓扑 | 符合该负载计算、HBM 与通信需求的设备 | 符合该负载带宽、容量与通信需求的设备 | 两侧布局兼容、传输路径和成本 |
| 实例数量 | 随输入需求变化扩缩 | 随生成需求与驻留量变化扩缩 | 不能让 P 的 KV 产出长期超过 D 的消费能力 |

Table: PD 分离获得的配置自由度与新增约束

例如 P 用 TP=8、D 用 TP=2，是一种值得评估的候选配置，不是默认最优解。P 可能缩短单次计算时间，也可能因通信增加而收益有限；D 的 TP 变小可能减少通信，也可能放不下权重与目标并发的 KV。

这种自由度要付显存。同样 8 张 H100，三种用法能放多少请求：

| 用法 | 每卡权重 | 能同时放的请求 |
|---|---:|---:|
| 共置，TP = 8 | 17.6 GB | 约 550 个 |
| 共置，DP = 2 × TP = 4 | 35.3 GB | 约 370 个 |
| 分离，P 用 4 张、D 用 4 张，各 TP = 4 | 35.3 GB | D 上约 185 个 |

Table: 8 张 H100 三种用法能同时放的请求（Llama-3-70B，每个请求 2350 token）

分离后权重要存两份，这一点和 DP = 2 相同（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）；而且生成阶段的 KV 只能放在 D 的 4 张卡上，又少了一半。P 那 4 张卡的 KV 池只装正在算和待交接的 prompt。卡少的时候，这笔代价往往盖过收益。

## 四、状态如何交接：从请求契约到 KV 传输

### 1. 一次请求的交接契约：传什么、何时可用、何时释放

**1.1 KV 是中间状态，但不是请求的全部状态**

对于标准自回归 attention，已计算前缀的 K/V 让后续 token 不必重新处理整个前缀。不过，D 仅收到一段字节，并不知道这段字节对应什么请求、哪些位置、哪一种布局。

一次可靠交接至少要定义：

| 契约 | 需要知道什么 | 不满足会发生什么 |
|---|---|---|
| 计算语义一致 | 模型与权重语义、token 序列、位置编码设置、相关 adapter / 多模态输入 | 字节可传输，但对应的上下文不正确 |
| 前缀范围明确 | 已计算到哪个位置，哪些 token 可复用，哪些还需计算 | 漏算、重复推进或使用不完整 KV |
| 存储表示可解释 | dtype、KV heads、层 / group、block 大小、布局及分片 | 数据写错位置或按错误格式读取 |
| 请求执行可接续 | 采样和停止参数、输出预算、必要的生成状态 | 输出行为与客户端请求不一致 |
| 生命周期安全 | 源块保留到什么时候，目标何时可读，谁确认回收 | 源块被覆盖、目标读取半成品或块泄漏 |

Table: 一次 KV 交接的契约

这些是**语义要求**，不是要求每个字段都随每次请求发送。模型配置可以在部署或握手时校验，内存描述符可以连接级缓存，请求只传本次 block 与 token 范围。但部署者不能把一个 compatibility hash 当成权重字节、adapter 和所有输入语义都一致的完整证明。

对于包含 Mamba 等状态空间层的混合模型，还要交接对应的内部状态，不能只套用普通 K/V 前缀数组的心智模型。本文的容量算例限定为标准 GQA；具体 Connector 是否支持某种状态组合，必须按版本与兼容性条件核实。

**1.2 本地 block ID 不具有全局含义**

P 的 block 17 和 D 的 block 17 只是各自池里的编号，不代表同一份内容。真正需要建立的是：

1. 请求的逻辑前缀范围
2. P 上的源 layer / group、rank、block 与字节片段
3. D 已分配的目标 layer / group、rank、block 与字节片段

所以 D 的典型流程是**先分配目标块、建立传输映射，再接收数据**。D 的 KVCacheManager 负责本地容量与引用，传输组件根据分配结果组织跨端映射与数据操作。

**1.3 四条必须保持的约束**

- **可寻址不等于可读**：目标 block 已经分配，不代表 KV 已经写完。
- **计算结束不等于可回收**：P 的 HTTP 响应已返回，D 可能仍在读源块。
- **网络提交不等于传输完成**：异步提交成功后，还要等完成与必要的设备同步。
- **块释放不等于远端引用失效已被处理**：取消、超时和重试必须与传输生命周期协调。

> [!NOTE] Java 经验参照：所有权在对端手里
>
> 第一、三条约束在单机并发里都有对应物：「可寻址不等于可读」就是发布了一个还没构造完的对象，要靠一次屏障（这里是设备同步加完成通知）才能让读方看到完整数据；「网络提交不等于传输完成」就是异步提交返回的只是「已受理」。真正没有对应物的是第二条——**源块什么时候能回收，由对端说了算**。JVM 里对象的生命周期由本进程的可达性决定，`try-with-resources` 和引用计数都只管本地；这里 P 已经返回了 HTTP 响应、本地没有任何引用指向这份 KV，却必须继续保留它，直到 D 发来「读完了」。所以这套机制里一定有两样东西：一个保留（租约），和一个完成通知；少了任何一个，表现就是源块被覆盖（D 读到脏数据）或者块泄漏（P 的显存慢慢被占满）。

把一次交接放到 P 实例、KV 传输、D 实例三条并行时间线上，这四条约束对应的就是各时间线上「状态已变、资源未变」的错位（以[第六章](#六vllm-怎样实现计算状态协同)走读的 NIXL pull 为例，时刻只表示先后，不表示等长）：

| 时刻 | P 实例（源块） | KV 传输 | D 实例（请求 / 目标块） |
|---|---|---|---|
| t0 | Prefill 计算，写入源块 | | （请求尚未到达） |
| t1 | 请求结束，响应返回参数<br>源块进入延迟释放（保留） | | Proxy 转发原请求与参数 |
| t2 | 保留中 | 握手，交换描述符 | 查外部匹配，分配目标块<br>→ `WAITING_FOR_REMOTE_KVS` |
| t3 | 保留中 | READ 提交 → 在途 | 等待：块可寻址、不可读 |
| t4 | 保留中 | 完成 + 设备同步 | `finished_recving`<br>→ 解除阻塞，重新调度 |
| t5 | 保留中 | 读取完成通知 → P | 末输入 token 前向，首 token |
| t6 | `finished_sending`<br>解除交接保留引用 | | 持续 Decode，KV 继续增长 |

Table: 一次交接的三条时间线：P、KV 传输、D

{% include anim.html name="prefill-decode-disaggregation-handoff-steps" title="一次 NIXL pull 交接中 P 源块、KV 传输与 D 目标块和请求状态的逐步演示（prompt 40 token，block_size 16，3 块）" %}

Decode 最早在 t5 开始；P 的源块到 t6 才释放：两侧同时占着这份 KV。P 在 t1 就已经「做完了」，源块却要一直保留到 t6；D 在 t2 就拿到了目标块，却要到 t4 才能读、t5 才能算。t2～t6 这段时间内，同一份 KV 同时占用 P 与 D 的显存，这就是后文容量模型里「待交接 KV」与「接收预留」两项的来源。

这几条约束解释了为什么普通的「调用 P，然后调用 D」还不够。RPC 编排连接的是服务调用，Connector 还要连接显存状态的有效期。

### 2. 交接里的几个对象：谁创建、活在哪一侧、活多久、谁能看见

共置时所有对象都在一个实例里，寿命由本地引用计数说了算。分离之后「哪一侧」和「谁说了算」都变了：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本文章节 |
|---|---|---|---|---|---|
| prompt 的 KV（源块） | P 侧 prefill 写入 | **P 实例的显存** | 从写完到 D 通知读完——**比 P 侧的请求活得久** | P 的块池持有；D 只按描述符读其中的字节片段 | 第四章第 1 节<br/>第六章第 6 节 |
| 目标块 | D 侧在请求到达时**先分配** | **D 实例的显存** | 请求的整个生命周期 | D 的块池；收齐之前「可寻址但不可读」 | 第四章第 1 节<br/>第六章第 4 节 |
| 交接元数据：逻辑前缀范围、两端的层 / group、rank、块与字节片段 | 两侧各产生一半，随请求参数经编排层带过去 | 两侧的 CPU 侧 | **一次交接** | 只有两侧的 Connector；本地的块管理器不认识它 | 第四章第 1 节<br/>第六章第 5 节 |
| 内存描述符与连接 | 握手时交换，可按连接缓存复用 | 两侧的 Worker 侧 | 比单个请求长：连接级 | 只有 Connector | 第六章第 5 节 |
| D 侧请求「等远端 KV」的阻塞状态 | D 的调度器分配完块后设置 | D 侧 CPU | 从分配到收齐 | 只有 D 的调度器；它会占着一个请求名额 | 第六章第 4 节 |
| 传输完成的两个通知 | Worker 侧完成传输并做完设备同步后产生 | 各自一侧 | **一步** | 本侧的 Connector：一个用来解除阻塞，一个用来释放源块 | 第六章第 5 节 |
| 请求到「哪个 P、哪个 D」的映射 | 编排层收到请求时选定 | **编排层进程** | 整个请求 | 只有编排层——两个实例都不知道对方是谁 | 第五章第 1 节 |

Table: 一次交接涉及的对象及其生命周期

**说明**：

1. **只有源块这一行的「活多久」由对端决定**，本地引用计数表达不了「等别人读完」，所以需要一个保留机制加一个完成通知；
2. **「活在哪一侧」这一列解释了容量模型里的两项额外开销**：源块在 P 侧多留一段，目标块在 D 侧提前占一段，两段重叠的时间里同一份 KV 占着两边的显存。

### 3. 交接方式：Pull、Push 与经缓存池交接

| 方式 | 基本流程 | 优点 | 主要成本与约束 |
|---|---|---|---|
| **Pull** | D 分配目标空间，获得 P 的位置描述，再发起读取 | 接收方控制接纳与目标地址，容易与本地容量管理衔接 | 源块需保留；读取前的请求编排和握手可能进入关键路径 |
| **Push** | D 提前准备目标地址并告知 P，P 在数据就绪后写入 | 有机会提前准备交接、减少等待；可结合具体实现做流水 | 目标预留、双方会合、取消与写入时序更复杂 |
| **经缓存层交接** | P 将 KV 放入可查找的缓存 / 存储，D 查找并加载 | 生产与消费解耦，便于跨请求、跨实例复用 | 索引、命中、驱逐与额外数据路径；缓存未必持久可靠 |

Table: Pull、Push 与经缓存池交接的对比

Pull / Push 首先描述**谁发起数据操作**，不等于谁先做 HTTP 请求，也不自动决定是否逐层流水。通过缓存层交接也不一定是整份数据写盘后再读，缓存可以位于 GPU、CPU 或远端内存。两端必须使用兼容的协议，一端 Pull、另一端 Push 是接不上的。

### 4. 传输代价：KV 数据量、布局与异构 TP 映射

**4.1 先算逻辑 KV，再算实际流量**

对各层 KV head 配置相同、K/V head 维度相同的标准 attention，每个 token 的逻辑 KV 字节数为：

$$
B_{\text{token}} = L \times 2 \times H_{kv} \times d_{head} \times b
$$

Llama-3-70B 使用 80 层、8 个 KV heads、128 维 head，BF16 每元素 2 字节：

$$
B_{\text{token}} = 80 \times 2 \times 8 \times 128 \times 2
=327{,}680\ \mathrm{B}=320\ \mathrm{KiB}
$$

2050 个输入 token 对应：

$$
S_{\text{logical}}=2050\times320\ \mathrm{KiB}\approx 641\ \mathrm{MiB}
$$

这是**全模型去除并行复制后的逻辑量**，不是每个 rank 都发送 641 MiB。按 KV heads 均匀切为 TP=8，每个 P rank 持有约 80 MiB。

实际网络量还要考虑：

- D 本地已有的前缀、block 对齐；
- 滑窗或其他状态裁剪；
- 并行复制、源 rank 去重；
- 量化 scale 与布局元数据、是否经过中转层。

不能简单地把「源 Prefix Cache 命中率」乘进网络节省：P 命中避免的是重新计算，D 若没有这些 KV，仍需要传输。

例如 2050 个 token 里，前 1984 个（31 个 64 格的 block）D 已经有了，协议又支持只传缺失的后缀，那么只剩 66 个 token，约 21 MiB。但若只有 P 命中了这 1984 个 token，D 仍为空，还是要传 641 MiB。

**4.2 TP=8 到 TP=2：并行自由度需要布局重组**

仍用 8 个 KV heads 的例子：

![TP=8 到 TP=2 的 KV head 重组](/img/in-post/prefill-decode-disaggregation-tp-head-remap.svg)

D 的目标块必须按它自己的 attention backend 所需布局写入。反向的 P TP=2、D TP=8，则是多个 D rank 各自读取某个 P rank 中不同的 head 片段。

两种情况可以少读几个源：

- **GQA 复制**：P 的 TP 大于 KV heads 数时，部分 rank 持有相同 KV head，读取时可去掉重复源；
- **MLA 复制**：MLA 的 latent cache 在 TP rank 间是复制的，选一个源读取即可，不用按普通 attention 的 head 切分去拼接。

TP 映射、block 大小、状态类型、布局转换必须共同满足兼容性约束，不是任意模型、任意 TP 比例、任意 backend 都能互传。**资源配置可以独立，并不意味着状态表示可以不兼容。**

### 5. 传输优化：拓扑、粒度与计算通信重叠

**5.1 带宽下界必须对应真实共享链路**

在没有排队、没有重叠的简化情形下：

$$
T_{\text{handoff}} \approx T_{\text{control}}+T_{\text{alloc}}
+T_{\text{layout}}+\frac{S_{\text{xfer}}}{B_{\text{effective}}}
+T_{\text{completion}}
$$

其中网络排队可计入控制 / 传输等待，实际测量时应单独拆出。这个式子不是保证所有项严格串行，而是提醒：**一次请求的交接不只有网卡搬字节。**

只看搬字节这一项，2050 个 token 的 KV 在两种网卡配置下：

![2050 token 的 KV 分在 8 张卡上，两种网卡配置下的传输时间下界](/img/in-post/prefill-decode-disaggregation-transfer-time.svg)

**说明**：

- **八个 rank 共用一条 400 Gb/s（单向，合 50 GB/s）链路**：641 MiB 全部从这一条走，$$641\times2^{20}\div(50\times10^9)\approx13.4$$ ms，比 D 的一步 decode（约 10 ms）还长。
- **八个 rank 各有独立的 400 Gb/s 通路**，接收端也有相应的聚合能力：每路只传 80 MiB，理想并行下约 1.7 ms。
- 八个 rank 共享一张 NIC 时，不能把 13.4 ms 再除以八。P TP=8、D TP=2 时，接收侧有多少 NIC、是否共享 PCIe 上行，也可能成为最终瓶颈。

所以比较 NVLink、InfiniBand、RoCE 或 TCP 时，要先画出 **GPU → 本地互联 / PCIe → NIC → 网络 → NIC → GPU** 的共享关系，再给出有效带宽。GPUDirect RDMA 可以减少 CPU 中转，但是否实际使用、能达到多少带宽，取决于设备、驱动、注册方式和拓扑。

RDMA / GPUDirect 常是高负载部署的重要条件，却不是 PD 原理成立的必要条件。KV 很小、命中很多、延迟目标宽松，或者共置干扰很大时，较慢链路也可能有价值，要按自己的负载算出临界点。

**5.2 传输粒度也是优化变量**

分页解决显存分配问题，却可能把一次请求分散为许多 layer / head / block 片段。除了总字节数，描述符准备、注册、提交与完成跟踪都有开销。

- 粒度太小：片段很多，提交与元数据成本上升；
- 粒度太大：合并等待增加，可能失去早发机会，还可能搬运不需要的字节；
- 为连续传输做 pack/unpack：减少网络片段，但增加 GPU / HBM 读写；
- 跨层连续布局：减少描述符，却影响缓存布局和 backend 兼容性。

跨层连续布局和「逐层 KV 一产出就发送」方向相反：前者偏向合并，后者偏向提早启动，应该按瓶颈选择。

**5.3 三种重叠，改善的指标不同**

| 重叠方式 | 时间线上发生什么 | 主要改善什么 | 必要条件 |
|---|---|---|---|
| **跨请求重叠** | A 的 KV 在传，D 同时执行 B、C | D 不因 A 等待而空闲，改善资源利用率 | 有其他可运行请求；传输不能严重争用其 HBM / 互联 |
| **P 侧发送流水** | 前面层 / 块的 KV 开始发送，P 继续计算后续部分 | 减少 Prefill 结束后仍未传完的尾部 | 目标或缓存可提前确定、数据已经稳定、Connector 支持相应粒度 |
| **D 侧接收流水** | 所需层的 KV 到达后，D 计算这一层，其余层仍在传 | 可能缩短单请求暴露的接收等待 | 当前 token / 中间激活已就绪，逐层依赖、同步和 backend 支持 |

Table: 三种计算通信重叠改善的指标

第一种与后两种的区别（简化时间线）：

![跨请求重叠与同请求重叠的时间线](/img/in-post/prefill-decode-disaggregation-overlap-timelines.svg)

**说明**：

- **跨请求重叠**：GPU 没有空等，但 A 仍要承担自己的交接延迟。
- **同请求重叠**：P 每算完一层就发一层，P 全部算完后只剩最后一层的传输尾部，前提是协议允许提前发送。
- **D 侧逐层接收还受首 token 协议的约束**：如果 D 要处理的 token 必须等 P 全模型结束后才知道，就不能只因 L0 的 KV 已到便立刻计算。「某层 KV 可读」和「该层所有计算输入已齐」是两回事。

## 五、系统如何协同：从单请求正确到集群高效

### 1. 请求路由：为什么需要联合选择 P 与 D

共置时，外部路由通常选择一个副本；分离后，路由面对的是一个组合：**在哪算 Prompt、在哪生成、状态如何过去。** 独立选择「最空闲 P」和「最空闲 D」，未必得到最快组合。

可以先以一个简化的首响应成本估计比较候选：

$$
J(P,D)=\widehat Q_P+\widehat T_P
+\widehat T_{\text{handoff}}(P,D)
+\widehat Q_{D,\text{ready}}+\widehat T_{D,\text{first}}
$$

候选还必须满足兼容性、D 的 KV 容量和预计 ITL 等约束。这里每一项都是时间估计，不把「显存占用百分比」直接加到毫秒上。若设计更复杂的多目标评分，需要显式归一化、加权或把容量作为硬约束。

用一个 2050 token 的请求举例（排队时间是假设的）。P0 上前 2048 个 token 都命中，但离它最近的 D0 已经拥塞；P1 只命中 1280 个，D1 很空：

![同一个请求的两种路由选择：首响应时间由哪几段组成](/img/in-post/prefill-decode-disaggregation-routing-cost.svg)

**说明**：

- **P0 → D0**：P0 只要算 2 个 token，几乎不花时间，前面排队 15 ms；交接走近路，5 ms；但 D0 就绪后要等 70 ms。合计 90 ms。
- **P1 → D1**：P1 要算 770 个 token，约 35 ms；交接 12 ms；D1 上 10 ms 就轮到它。合计 57 ms。
- 只选命中率最高的 P，再固定选择与它最亲近的 D，就会落入第一行。该看的是**剩余工作量和端到端队列**，不是某个局部指标。

外部路由器的遥测通常带有滞后，因此它不应代替实例的最终容量检查。即使路由器认为 D 有空闲 block，D Scheduler 仍必须按真实状态接纳。多路由器同时决策还可能形成惊群，需要配额、预留或其他协调机制。

### 2. KV Affinity：缓存收益与负载均衡的冲突

**2.1 P 命中与 D 命中不是同一项收益**

- **P 命中**：减少重新执行 Prompt 的计算；但 D 没有的前缀仍需送过去。
- **D 命中**：在协议支持时减少远端读取与新增目标块需求；不一定消除 P 为计算后缀所需的上下文。
- **共享缓存命中**：避免重新 Prefill 的同时引入加载，是否更快要比较传输与重算（[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)）。

D 上已有完整前缀时，路由器甚至可以考虑直接在 D 接续计算少量后缀，跳过 P→D 流程。但这又把 Prefill 工作带回 D，应根据负载与隔离目标决定，不能只追求「百分之百 PD」。

**2.2 亲和性会制造热点**

一个很长的热门 system prompt 或文档前缀可能被大量请求共享。把它们都送到同一个 D，节省了缓存与传输，却会增加活跃生成数、KV 增长与 ITL。解决方向包括热点前缀多副本、负载上限、超限后选择次优缓存节点。

因此 KV Affinity 适合作为**带负载约束的偏好**，不是不可打破的绑定。是否命中也必须依据完整语义：token 前缀、模型配置、adapter、多模态输入等，而不是只比较文本开头是否相同。

路由器要知道哪个前缀在哪个实例上，得有一份缓存位置视图。它由各实例上报的事件拼成，不是全局一致的目录：丢事件、延迟、驱逐、节点重启之后如何校准，需要专门设计。

**2.3 多轮对话：状态不总是只向 P→D 流动**

第一轮结束时，D 持有 prompt 加已生成内容的上下文。第二轮增加一条用户消息后，若换到 P 重新计算全部历史，前一轮生成期间积累的 KV 就浪费了。可选策略有四种：

- 继续在有状态的实例处理；
- P 从 D 拉回可复用前缀；
- 经共享缓存加载；
- 直接重算。

传几百个 token 可能还不如本地重算，所以拉回前缀通常要设一个最小长度。

上下文也必须对应：如果客户端删掉了 reasoning tokens、改变了 chat template 或裁剪了历史，新的 token 序列可能已不是原缓存前缀。复用不能仅凭同一个 conversation ID，需要检验实际语义和位置的连续性。

### 3. 容量配比：P 的生产、网络的搬运与 D 的消费

**3.1 三段能力共同限制系统**

把 P 看成 KV 生产者、网络看成搬运者、D 看成消费并持续扩展状态的阶段，可以建立一个最低限度的容量模型。

设请求到达率为 $$\lambda$$，每请求平均未命中的 Prefill token 数为 $$\mathbb E[s_{miss}]$$、输出长度为 $$\mathbb E[o]$$、实际需要跨网络搬运的字节数为 $$\mathbb E[S_{xfer}]$$。P / D 实例数为 $$n_P,n_D$$；在指定负载、配置和目标下测得每实例有效处理速率为 $$C_P,C_D$$。

稳态不能长期违反：

$$
\lambda\mathbb E[s_{miss}]<n_PC_P,\qquad
\lambda\mathbb E[o]<n_DC_D,\qquad
\lambda\mathbb E[S_{xfer}]<B_{\text{pool,effective}}
$$

这里 $$C_P$$ 以输入 token/s 计、$$C_D$$ 以输出 token/s 计，并把各阶段实际首步与尾部开销纳入测量。它们不是固定的硬件常数：长上下文 attention、batch、MoE 路由、量化等都会改变速率。平均条件成立也不保证 P99 达标，突发与长度相关性会让队列出现长尾。

由此得到的 P:D 比例只能是起点。若想让两侧平均处理能力匹配，可近似写成：

$$
\frac{n_P}{n_D}\approx
\frac{\mathbb E[s_{miss}]/C_P}{\mathbb E[o]/C_D}
$$

实际规划还要考虑每实例 GPU 数不同、成本不同、D 的显存容量与安全余量；不能直接按「输入 token 比输出 token 多几倍」决定卡数。

**3.2 D 的压力不仅是输出 token/s**

长输入会同时增加 P 计算、KV 网络量和 D 的上下文容量，也可能增加 D 的 attention 读取成本。长输出则延长请求驻留，让 D 持续积累更多状态。

因此，看到「输入长度变长」就只扩 P，可能完全找错瓶颈。D 的显存至少要同时装下这几部分：

- 权重与运行时空间；
- 活跃请求的 KV；
- 接收中 / 就绪未执行请求预留的 KV；
- 可复用但可驱逐的缓存；
- 传输缓冲区、图与其他工作空间。

前缀共享时不能把每请求逻辑 KV 简单累加；真正消耗的是物理块并集及其他工作空间。观察 `KV usage` 时也要区分正在引用的块、可驱逐缓存和为接收保留的块。

**3.3 P 的待交接 KV：网络等待会变成显存占用**

P 计算完成后还要保留源块。若 KV 产出速率近似稳定为 $$R_P$$ token/s，平均保留时长为 $$\overline T_{hold}$$，忽略共享与复制：

$$
M_{hold}\approx R_P\overline T_{hold}B_{\text{token}}
$$

代入本文的例子。P 每 92 ms 算完一个 2050 token 的 prompt，每秒约 10.8 个，$$R_P\approx 22{,}200$$ token/s：

| 保留时长 | 实例合计 | 每张卡（TP = 8） |
|---:|---:|---:|
| 0.2 s | 1.4 GiB | 0.17 GiB |
| 2 s | 13.6 GiB | 1.7 GiB |
| 30 s | 203 GiB | 25 GiB |

Table: 不同保留时长下，P 上待交接 KV 占多少显存

更一般的请求级关系是 $$M_{hold}\approx\lambda\mathbb E[S_{req}T_{hold,req}]$$。大请求更可能传得久、排得久，所以不能总把字节数均值与等待时间均值相乘；上面的简单乘积只用于建立直觉。

保留时长稳定，占用就稳定。一旦 D 接得比 P 产得慢，占用就一直往上涨：

![D 的接收速度不同时，P 每张卡上待交接 KV 随时间的增长](/img/in-post/prefill-decode-disaggregation-held-kv.svg)

**说明**：

- **D 跟得上**：每个 prompt 只留 0.2 秒，占用稳定在 0.17 GiB。
- **D 每秒只能接 8 个**：每秒积压约 2.8 个，每张卡每秒多占约 0.22 GiB，不到 4 分钟就占满 50 GiB 的 KV 池。
- **D 完全停住**：每秒多占约 0.85 GiB，约 1 分钟占满。
- 池子满了以后，P 就分不到块给新请求，只能停下来等。图里没有算超时回收；vLLM 的回收规则见[第六章第 6 节](#6-状态源块租约与加载失败)。

### 4. 独立扩缩容与背压：为什么局部扩容可能加剧拥塞

> [!NOTE] Java 经验参照：给瓶颈前面扩容
>
> 「P 扩容反而更堵」是服务端的经典反模式：给线程池加线程、下游连接池不动，结果只是更快地把请求堆到下游，端到端延迟变差。这里形状一样，但堆的地方不一样——**积压压在显存里**。线程池里排队的是对象，内存成本和等待时间无关；这里排队的是一份一份的 KV，P 每多算一个 prompt 就多占一块显存直到被消费，所以积压到一定程度 P 不是「慢一点」，而是连新请求都接纳不了（本地块池没有空块）。推论也因此不同：单机上常用「加大队列、让下游慢慢消化」顶一下，这里加大队列等于把显存提前耗尽，必须反过来——把背压传回编排层，让它少往 P 送。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：局部扩容加剧拥塞的循环：P 扩容抬高 KV 产出，D 或网络消费不足，交接排队反过来阻塞接纳，只有联合容量控制与背压能打断它
flowchart TB
    A[P 扩容，提高 KV 产出] --> B[网络或 D 消费能力不足]
    B --> C[交接排队，源块保留时间增长]
    C --> D[P 空闲块减少，D 接收预留增加]
    D --> E[接纳受阻、超时或重算增加]
    E --> B
    F[联合容量控制与背压] -.->|限制新接纳 / 调整路由 / 扩瓶颈侧| A
```

Pull 允许 D 先确认目标容量再读取，是一种局部安全措施；但它不会自动阻止上游 P 为过多请求完成计算。单个 D 「不接受更多传输」，不等于整个系统「不会产生更多待交接 KV」。

系统可在几个位置传播背压：

1. **接纳前**：根据 D 的可承诺容量、网络预算和排队估计，限制送入 P 的工作量；
2. **交接前**：目标不足时不盲目分配，不让重试无限占用 P 源块；
3. **交接中**：控制在途请求数与字节数，而非只控制 HTTP 并发；
4. **超时后**：取消相关阶段、完成必要清理，并限制重算与重试的放大。

这些是控制策略，不要求一定增加一个中央调度服务。可以用 Proxy 的接纳逻辑、池级控制器和实例局部检查协同实现。关键是要明确每层对什么资源负责，避免「上层认为实例会兜底，实例认为上层已限流」。

扩容看两侧端到端容量，缩容还要处理状态：P 要排空正在计算及待交接的请求；D 通常需要 drain 活跃生成，或使用额外迁移 / 恢复机制。模型加载、图预热和缓存变冷都使扩缩容不是瞬时动作。独立扩缩容提供自由度，但需要更强的协调来使用它。

### 5. 失败与状态恢复：交接失败、节点故障与流式续接

**5.1 交接失败不等于整个 Decode 实例故障**

一次传输失败，D 上的其他请求还在正常生成。对受影响的请求有两种处理：

- **fail**：报告请求失败，由上层决定是否重试。这样可以避免意外的 Prefill 工作冲击 D 的延迟目标。
- **recompute**：保留可用前缀，对缺失或失效的范围在本地重算，再继续执行。attention 有前缀依赖，中间缺一块，它后面的范围也可能要跟着重算。

recompute 是可用性与隔离的取舍：请求可能获救，但 D 重新承担 Prefill，其他请求的 ITL 也可能受影响。大规模失败同时重算，会把网络故障变成计算拥塞，因此应配合重试预算、限流与降级。

**5.2 不同故障发生在不同状态边界**

| 故障位置 | 主要丢失或不确定的内容 | 处理重点 |
|---|---|---|
| P 计算前 / 中途失败 | Prompt 的计算结果未完成 | 换 P 重算，避免重复交付；已有缓存是否可用另查 |
| P 完成但交接失败 | 源块是否仍有效、D 是否部分写入 | 失效检测、传输清理、保留有效前缀或重试 |
| D 等待 / 生成中失败 | D 的本地状态、生成进度与输出位置 | 重新安排执行，并判断恢复的是 prompt、生成上下文还是客户端流 |
| Proxy 或客户端断连 | 请求是否仍在 P/D 执行、哪些 token 已交付 | 传播取消、清理双侧保留、明确重试与恢复语义 |

Table: 不同故障位置的丢失内容与处理重点

只有第一类或交接阶段的失败，才较容易用「原 Prompt 再算一次」概括。如果 D 已生成了数百个 token，仅恢复原 Prompt 的 KV，并不能直接从刚才的位置继续生成。

**5.3 KV 可重建，不代表生成会话无状态**

恢复目标有三个：

1. **恢复 Prompt KV**：避免重复处理原输入；
2. **恢复完整生成上下文**：需要已生成 token 的精确序列及相关模型状态，可通过重放这些 token 构造 KV，或从足够新的快照恢复；
3. **恢复客户端流**：需要知道哪些输出已提交，避免重复、遗漏，并遵守采样、约束解码、停止条件等语义。

若要求严格继续原随机轨迹，还可能需要随机数、语法约束等执行状态，不能保证换一台设备重新采样就得到同样结果。推理生成如果触发了外部工具或业务动作，其幂等性也不能由 KV 恢复代替。

相应的恢复策略有三类：

| 策略 | 优势 | 成本与边界 |
|---|---|---|
| **重算 / token 重放** | 不要求持久化全部 KV，结构较简单 | 恢复计算量、尾延迟与重算风暴；需保留正确 token 历史 |
| **远端缓存 / 快照恢复** | 可能减少长上下文重算 | 快照覆盖到哪里、是否被驱逐、格式兼容、还需补算多少；缓存不等于持久存储 |
| **副本** | 可缩短状态重建时间 | 复制流量、额外容量、快照一致性与输出提交位置协调 |

Table: 三类恢复策略的优势与成本

## 六、vLLM 怎样实现：计算、状态、协同

前三章的三个问题，在 vLLM 里各有落点：

| 设计问题 | vLLM 里的落点 | 本章 |
|---|---|---|
| **计算如何拆** | 同一个 `vllm serve` 起两组实例，用 `kv_role` 区分生产者和消费者<br/>两侧各有完整的 Scheduler、KVCacheManager 和 Worker<br/>示例 Proxy 用 `max_tokens=1` 让 P 只做 Prefill | 第 1 节 |
| **状态如何交接** | KV Connector：Scheduler 侧管匹配、分配和释放，Worker 侧管传输<br/>请求状态 `WAITING_FOR_REMOTE_KVS`<br/>源块租约与 `kv_load_failure_policy` | 第 2～7 节 |
| **系统如何协同** | 实例向外提供交接参数、KV 事件和指标<br/>路由、P/D 配比、背压由外部系统负责 | 第 8 节 |

Table: 三个设计问题在 vLLM 里的落点

### 1. 计算：两组实例，各管一个阶段

P 和 D 跑的是同一份代码，差别在启动参数。两台 8×H100 上这样启动：

```bash title="启动 P、D 与示例 Proxy（vLLM v0.35.0）"
# P 实例，在 10.0.0.1 上
VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.1 VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
vllm serve meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 8 --port 8100 \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_producer"
  }'

# D 实例，在 10.0.0.2 上
VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.2 VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
vllm serve meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 8 --port 8200 \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_consumer",
    "kv_load_failure_policy": "fail"
  }'

# Proxy，客户端只访问它
python tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port 8192 \
  --prefiller-hosts 10.0.0.1 --prefiller-ports 8100 \
  --decoder-hosts 10.0.0.2 --decoder-ports 8200
```

**说明**：

- **`kv_connector`** 选用哪种 Connector。`NixlConnector` 默认是 pull（`NixlPullConnector`），由 D 发起读取；在 `kv_connector_extra_config` 里设 `"transfer_mode": "push"` 就换成 `NixlPushConnector`，由 P 发起写入。两端要用同一种。
- **`kv_role`** 说明这个实例是生产者还是消费者。它不限制实例能做什么：P 仍是一个完整的引擎，直接向它发普通请求，它也会一直生成到结束。
- **`VLLM_NIXL_SIDE_CHANNEL_HOST` / `PORT`** 是两侧握手用的地址，默认 `localhost:5600`，跨机器时必须改成对方能访问的地址。

真正让 P 只做 Prefill 的是 Proxy。它把同一个请求发两次：

```python title="toy_proxy_server.py：同一个请求发两次（节选，有简化）"
# 第一次发给 P
req_data["kv_transfer_params"] = {"do_remote_decode": True, "do_remote_prefill": False}
req_data["stream"] = False
req_data["max_tokens"] = 1
response = await prefill_client.post(endpoint, json=req_data)

# 第二次发给 D：原来的请求，加上 P 返回的交接参数
kv_transfer_params = response.json().get("kv_transfer_params", {})
if kv_transfer_params:
    req_data["kv_transfer_params"] = kv_transfer_params
```

P 收到 `max_tokens=1`，算完 prompt、采样一个 token 就结束。Proxy 不把这个 token 转给客户端，D 会自己重算最后一个输入位置，产出客户端看到的首 token。这就是[第三章第 2 节](#2-p-算到哪里d-从哪里接首-token-由谁产生)的第二种切分点。

同一段 messages 会在 P 和 D 上各套一次模板、各分一次词。`/v1/chat/completions` 可以省掉第二次：给 P 的请求加上 `return_token_ids`，把响应里的 `prompt_token_ids` 放进给 D 的 `kv_transfer_params["prompt_token_ids"]`，D 就直接用这些 id。这个功能还在实验阶段，示例 Proxy 没有用它；`messages` 里有图片等非文本内容时，D 会忽略这些 id，照常处理 `messages`。

### 2. 状态：KV Transfer 的三层抽象

**2.1 三层各管什么**

要把 KV 传输接入推理引擎，可以先按职责把 KV Transfer 理解为**三层功能抽象**：

| 职责层次 | 主要问题 | 不应混入的职责 |
|---|---|---|
| **Serving 语义层** | 外部状态如何影响请求匹配、等待、执行与回收 | 不把某种 RDMA 或文件协议写进通用调度逻辑 |
| **KV 索引与缓存层** | 哪些内容存在、位于何处、能复用多少、何时失效 | 不把位置命中直接视为目标端数据已经就绪 |
| **数据传输与存储层** | 字节如何搬运、保存与完成同步 | 不把传输成功直接等同于请求执行完成 |

Table: KV Transfer 的职责层次

从上往下，是从**请求语义**到**内容与位置**，再到**实际数据操作**。下层把可用范围、完成或失败的结果反馈给上层，上层据此推进请求。

**这三类职责是功能划分，不代表三个固定的类、进程或必经调用步骤。** 一个 Connector 可以直接调用传输库，也可以通过缓存系统间接访问多个存储后端；一个项目也可能同时覆盖其中多层。[第七章](#七综合判断如何组合架构何时值得分离)再用这套划分对照具体生态组件。

分层是为了让 Scheduler 不必直接调用 NIXL。如果直接调用，Scheduler 除了决定谁运行、分配多少 token，还要了解远端地址、内存注册、传输句柄和完成轮询。换成共享文件或分布式缓存后，又要增加另一套分支；Worker 也要识别这些分支。最终改变一个传输后端，会同时影响调度、执行和资源回收。

反过来，只抽象成通用的 `send` / `recv` 也不够。传输库知道某段字节是否搬完，却不知道这些字节覆盖多少输入 token、对应哪些本地 block、请求是否可以继续调度、结束后是否仍需保留源块。

三层分工中，Serving 语义层通过 KV Connector 起到衔接引擎与外部实现的作用：

> **向上，把外部状态表达成引擎能理解的「匹配范围、加载状态与生命周期」；向下，把这些要求交给具体的查找、缓存、传输和存储实现。**

上层不需要理解每种后端的传输协议，但仍需要知道异步就绪、失败和能力限制。

**2.2 第一层：Serving 语义层，即 KV Connector**

vLLM 用 `KVConnectorBase_V1` 定义这组契约。对于引擎来说，关键问题是：

- 当前请求在本地已匹配的前缀之外，还有多少 token 的状态可以从外部取得？
- 这些状态是否需要异步加载，是否应先分配目标块并阻塞该请求？
- 哪些加载已经终结，哪些范围有效，哪些需要失败处理或重算？
- 哪些本地状态需要保存，计算结束后对应块能否立即释放？

这里关注的是**Serving 行为**，而不是 TCP、RDMA 或文件读写。相同的调度入口可以面对「从 P 实例拉取 KV」「从 CPU 缓存恢复前缀」「从共享存储加载已有状态」等不同实现，因为它们对引擎都有相似的语义：减少本地重复计算，但在状态真正可用之前不能直接执行。

这个相似性不表示它们完全等价。直接交接可能要求源块保留到消费完成，普通缓存保存可能允许丢弃；同步加载与异步加载对调度的影响也不同。Connector 的责任是通过契约、元数据和能力约束表达这些差异，而不是保证所有后端具有相同的功能和性能。

**2.3 第二层：KV 索引与缓存层**

在通用缓存场景中，外部状态系统需要记录：

- 前缀内容及其语义标识；
- 已存在的 KV 范围；
- 所在节点、存储层、对象或 block；
- 有效性、保留状态与加载方式。

这层关注查找、前缀匹配、插入、驱逐和有效期。它回答的不是「网络通不通」，而是「要找的内容是否真的存在、是否仍可复用」。模型或 adapter 不兼容、前缀 token 不一致、对象已被淘汰，即使传输库能连接到远端，也不能形成有效命中。

但**索引与缓存职责不一定是一个独立的目录服务，更不是所有 PD 交接的必经模块**。NIXL pull 示例由 Proxy 携带 P 的显式位置和 block 信息，不需要先查询一个全局前缀目录；LMCache 等缓存实现则需要更丰富的查找与管理。两者都要确定「从哪里获得有效状态」，但获得答案的方式不同。

本地 Prefix Cache、远端缓存目录和 Connector 的外部匹配接口也不是同一张表。Connector 负责把所选实现的查找结果转换为引擎可使用的匹配范围，不会自动把所有实例的本地缓存统一起来。

**2.4 第三层：数据传输与存储层**

确定内容与位置后，底层机制负责实际的数据操作：内存注册、描述符构造、设备或主机中转、读取与写入、传输完成及所需同步。实现可以是 GPU 间直接移动，也可以经过 CPU、远端内存或文件存储。

这一层通常理解地址、长度、设备和传输句柄，但不负责决定一个生成请求下一轮应该计算几个 token。Connector 必须把「这次数据操作完成或失败」重新关联到请求、block 和可用前缀，反馈给引擎。

### 3. 状态：Connector 分成 Scheduler 侧和 Worker 侧

三层功能抽象回答「需要解决什么问题」，Scheduler 侧与 Worker 侧回答「引擎内由谁执行」，两者没有一一对应关系。同一个 KV Connector 在 Scheduler 侧参与匹配与生命周期决策，在 Worker 侧接入加载与完成反馈；外部缓存和传输服务还可以运行在引擎之外。

**3.1 两类角色**

`KVTransferConfig.kv_role` 描述实例的生产 / 消费角色，`KVConnectorRole` 描述 Connector 对象所处的进程侧：

| 名称 | 含义 |
|---|---|
| `kv_producer` / `kv_consumer` | 交接中的生产者与消费者角色；NIXL 示例分别用于 P、D |
| `kv_both` | 配置类型允许的双角色值，NIXL 会提示它将被弃用，新部署不用它 |
| `KVConnectorRole.SCHEDULER` | Scheduler 进程里的 Connector，参与匹配、分配后记录、元数据生成与完成处理 |
| `KVConnectorRole.WORKER` | Worker 里的 Connector，接入张量、传输、同步与结果反馈 |

Table: kv_role 与 KVConnectorRole 的含义

**P、D 实例都需要 Scheduler-side 与 Worker-side Connector，不是 P 只管控制面、D 只管数据面。** 两侧 Connector 的协作关系如下：

```mermaid
%% 图：两侧 Connector 的协作：Scheduler-side 持有请求与块分配决策，Worker-side 访问 KV 张量，经元数据与执行结果闭环
flowchart TB
    subgraph CTRL[控制面：Scheduler 进程]
        S["<b>Scheduler</b><br/>• 接纳<br/>• token 预算<br/>• 请求状态"] <-->|匹配与生命周期契约| CS[Scheduler-side Connector]
        S <-->|本地块分配与引用管理| K[KVCacheManager / BlockPool]
        K -.->|分配结果经 Scheduler 交给 Connector| CS
    end
    subgraph DATA[数据面：Worker 进程]
        CW[Worker-side Connector] <-->|张量与执行钩子| W["<b>Worker / ModelRunner</b><br/>本地 GPU KV Cache"]
    end
    CS -->|SchedulerOutput 中的 Connector 元数据| CW
    CW -->|KVConnectorOutput：完成与错误反馈| CS
    CW --> T[具体传输 / 存储后端]
```

Scheduler 侧持有请求和本地块分配决策，Worker 侧能访问实际 KV 张量；两侧通过元数据与执行结果形成闭环。图中的返回箭头表示信息回到 Scheduler 侧的逻辑关系，实际经由引擎的执行结果链路，并不是两个 Connector 必须直接互发 RPC。具体实现也可以另有后台线程或侧通道。

**3.2 职责边界：Connector、KVCacheManager 与 Router**

| 组件 | 负责什么 | 不替代什么 |
|---|---|---|
| 外部 Router | 跨实例请求编排、P / D 选择与池级接纳策略，提供必要的交接信息 | 不直接替 D 分配物理 block，不代替实例的最终容量检查 |
| Scheduler | 本实例的请求状态、token 预算与接纳，结合外部加载结果决定何时可执行 | 不直接承担 GPU KV 的数据搬运 |
| KVCacheManager / BlockPool | 本地块的分配、复用、引用与回收 | 不自动提供远端内容发现或全局 KV 目录 |
| KV Connector | 把外部状态的匹配、取得、保存与交接生命周期接入本地引擎 | 不绕过本地块管理另造全局显存分配器，也不接管池级路由 |

Table: PD 分离中各组件负责什么、不替代什么

Connector 报告有远端命中，并不代表 D 的本地容量一定足够；Router 已选择某个 D，也不代表它立即获得执行预算。这些局部约束仍由本地 Scheduler 与 KV 管理器检查。

### 4. 状态：D 怎样匹配、分配目标块、等待

`KVConnectorBase_V1` 的 Scheduler 侧契约中，几个关键入口是：

| 方法 | 它维护的交接要求 |
|---|---|
| `get_num_new_matched_tokens()` | 查询本地已匹配范围之外，外部能提供多少 token，以及是否异步加载；未知时可返回 `None` 让调度器稍后再查 |
| `update_state_after_alloc()` | 在本地 block 分配后，把目标块与外部 KV 的加载需求关联起来 |
| `build_connector_meta()` | 生成本轮发送给 Worker 的 Connector 元数据 |
| `update_connector_output()` | 消化 Worker 回传的完成、状态等信息 |
| `request_finished()` / 多 group 版本 | 请求结束时判断是否仍需保留块，以及是否返回交接参数 |

Table: KVConnectorBase_V1 Scheduler 侧的关键入口

NIXL pull 在 D 侧识别 `request.kv_transfer_params` 中的 `do_remote_prefill`，计算外部前缀可覆盖的 token 数，并返回异步加载标志。Scheduler 先检查本地前缀，再考虑外部可用范围，调用本地 KV 管理器为接收预留目标块。

因此，远端命中类似**「匹配范围已知、数据尚未就绪的缓存命中」**。这只是调度视角的类比：外部交接不一定通过全局 prefix hash 查找，不能据此认为系统已有分布式 Prefix Cache。

D 上一个请求依次经过这些步骤：

1. 外部前缀匹配：`get_num_new_matched_tokens()` 返回外部可提供的 token 数和「要异步加载」
2. 本地目标块分配
3. 生成传输元数据：`update_state_after_alloc()` 记下目标块，`build_connector_meta()` 打包发给 Worker
4. 进入 `WAITING_FOR_REMOTE_KVS`
5. Worker 报告接收完成
6. 校验有效范围、恢复可调度状态
7. Scheduler 再决定何时执行

第 4 步对应 `Scheduler.schedule()` 里的异步加载分支：

```python title="schedule()：异步加载分支的状态设置（节选）"
if load_kv_async:
    # If loading async, allocate memory and put request
    # into the WAITING_FOR_REMOTE_KV state.
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    self._kv_transfer_req_ids.add(request.request_id)
    num_async_kv_loads += 1
```

请求没有像普通 waiting 请求那样直接变成可执行的 running 请求。虽然内部可提前记录预期的 `num_computed_tokens`，在接收结束前必须阻止它进入普通模型计算；「记录已计算数量」在这里不是「所有字节已在本地」的证明。

接收完成也不等于立刻执行：它只是解除阻塞，之后仍受本地 token budget、并发和其他调度条件约束。

### 5. 状态：握手、READ 与完成反馈

**5.1 HTTP 元数据、Worker 控制协议与 KV 数据传输**

P 完成后，响应中的 `kv_transfer_params` 描述其引擎、请求、block 与 side-channel 地址，Proxy 再把它附到 D 的原请求上。但这份字典不是「全部协议」，具体交接包含三类通信：

1. **HTTP 请求编排元数据**：告诉 D 去哪个 P、找哪个请求的 block；
2. **Worker 控制协议**：握手、交换传输描述符与布局信息、通知、租约与心跳；
3. **KV 数据操作**：根据描述符发起 NIXL READ/WRITE，底层后端负责实际传输。

`nixl/base_worker.py` 中的握手工作可在后台进行。双方先比对 compatibility hash，它由 `metadata.py` 中的 `compute_nixl_compatibility_hash()` 算出，包含这些因素：

- vLLM 与 NIXL Connector 的版本；
- 模型、dtype、KV head 数与维度、层数；
- attention backend、KV cache 的 dtype；
- 投机解码配置；
- pull 还是 push。

**TP 大小、block size 与 KV layout 不进入该哈希**，它们留给运行时校验与支持的转换路径，以允许部分异构部署。例如 pull 允许 P 的 block 比 D 小，这时 Proxy 必须把 P 返回的 `remote_num_tokens` 转给 D，否则 D 会拒绝读取。

Worker 还要在初始化时注册 KV 张量或传输缓冲区，并根据 layer / group、rank 和 block 组织描述符。[第四章第 4 节](#4-传输代价kv-数据量布局与异构-tp-映射)的 TP 重组由 `nixl/tp_mapping.py` 的 `compute_tp_mapping()` 计算：D 的每个 rank 该读 P 的哪些 rank、哪些 head 片段，GQA 和 MLA 的重复源怎样去掉。设 `VLLM_KV_CACHE_LAYOUT=BLHNC` 可以让一个 block 的各层 KV 在显存里连续，减少描述符数量，并非所有模型都支持。

`nixl/pull_worker.py` 使用 `make_prepped_xfer("READ", ...)` 建立读取，再通过 `transfer(handle)` 提交。提交后需要跟踪完成，函数返回不代表 D 可以安全运行。

**5.2 完成反馈与恢复调度**

`vllm/v1/worker/gpu/kv_connector.py` 负责把 Connector 生命周期接到执行流程：每一步前向之前启动加载，之后收集完成结果。没有前向要跑时，也有专门的 `no_forward()` 路径推进 Connector，避免「所有请求都在等 KV，因为没有前向，所以永远没人启动传输」的死锁。

Worker 通过 `get_finished()` 等入口提供完成信息，放入 `KVConnectorOutput`，随执行结果回到 Scheduler：

- `finished_recving`：相应请求的接收处理已终结，可能成功，也可能失败，D 侧必须结合加载错误反馈判断；
- `finished_sending`：生产侧可推进之前延迟的块释放；
- 加载错误块：用于失败处理或缩短可复用的有效前缀。

这些字段表达的是生命周期语义，不是同一种成功凭证。正常 READ 完成后，P 会收到远端的读完通知；但**租约过期也会进入 `finished_sending`**，这个集合里的请求不一定都被远端成功读完。

Scheduler 的 `_handle_blocked_waiting_request()` 检查接收完成集合，调用 `_update_waiting_for_remote_kv()`，再把状态从 `WAITING_FOR_REMOTE_KVS` 改回 `WAITING`；请求之前被抢占过（`num_preemptions` 非零）则改回 `PREEMPTED`。成功路径会把有效块登记为本地缓存，启用了前缀缓存时，后续请求可以复用。

对于完整 prompt 命中，源码有这个处理：

```python title="完整 prompt 命中的处理"
if request.num_computed_tokens == request.num_tokens:
    request.num_computed_tokens = request.num_tokens - 1
```

它让 D 为最后一个输入位置再执行一次前向，得到采样所需 logits。对标准 attention，可以加载整段 prompt KV 后重算末位置；Mamba 等递推状态不能简单从 $$h_N$$ 倒退成 $$h_{N-1}$$，NIXL 对这类模型有末 token 截断与交接范围的专门处理。因此「满命中后退一格」不能被理解成所有状态格式都能任意回退。

**5.3 NIXL 的重叠停在请求这一级**

NIXL pull 以请求为单位等待远端 KV 就绪，再使该请求可调度，得到的是[第四章第 5 节](#5-传输优化拓扑粒度与计算通信重叠)的跨请求重叠。`KVConnectorBase_V1` 留出了逐层协作的接口 `wait_for_layer_load()` / `save_kv_layer()`，但 NIXL 的 pull / push 和 `OffloadingConnector` 对这两个方法都是空实现。LMCache 等实现要进一步看 adapter 与配置，不能由接口存在推断功能启用。

### 6. 状态：源块租约与加载失败

**6.1 P 侧源块的保留与释放**

`request_finished()` 的返回值允许 Connector 告诉 Scheduler：请求已结束，但块还不能立即释放。NIXL pull 对需要交接的源块执行这种延迟回收，并返回 `remote_block_ids`、`remote_engine_id`、`remote_request_id`、`remote_host`、`remote_port`、`tp_size`、`remote_blocks_expiry_time` 等交接参数。

D 成功读取后向 P 发送完成通知；P 侧完成反馈最终让 Scheduler 释放相应引用。这里的释放是**交接保留引用的解除**，块若仍被其他请求引用，或者成为本地可复用缓存，不等于显存立即被擦除。

**6.2 租约：P 最多等多久**

P 不能因为 D 消失而无限保留，D 还在排队时也不能让源块过早过期。NIXL pull 用租约加心跳来定这个时间，由 `kv_connector_extra_config` 里的 `kv_lease_duration` 控制：

| 参数 | 取值 | 默认 30 秒时 |
|---|---|---:|
| 初始租约 | `kv_lease_duration` | 30 s |
| 心跳间隔 | 租约的 1/6 | 5 s |
| 每次心跳续到 | 收到心跳后，租约的 2/3 | 20 s |
| 读取前的安全余量 | 租约的 1/6，最多 5 秒 | 5 s |

Table: NIXL pull 的租约参数（vLLM v0.35.0）

**说明**：

- **D 还在排队**：请求一到 D，D 就开始发心跳，每 5 秒续一次，源块不会过期。
- **D 消失**：收不到心跳，也收不到读完通知，租约到期后 P 回收源块。D 的进程崩溃后，P 最多白占 30 秒。
- **D 来晚了**：P 把到期时间放在 `remote_blocks_expiry_time` 里交给 D。D 读之前先看，剩余时间不到安全余量就**放弃读取**；读完再看一次，如果读取期间租约可能已经到期，这份数据也作废。两种情况都按加载失败处理，计入 `vllm:nixl_num_declined_expired_reads`。

这样，过期后被别的请求复用的块不会被 D 当成有效 KV 使用。Proxy 在 P 返回之后、转给 D 之前压着请求太久，是这个指标上涨的常见原因：这段时间 D 还不知道有这个请求，没有人发心跳。

**6.3 加载失败：fail 还是 recompute**

`kv_load_failure_policy` 决定 D 加载失败后怎么办，默认是 `"fail"`，可设为 `"recompute"`。Worker 上报错误 block 后，`Scheduler._update_requests_with_invalid_blocks()` 根据受影响请求的有效前缀决定从哪里重算。`examples/disaggregated/kv_load_failure_recovery_offline/` 提供了故障注入示例。两种策略的取舍见[第五章第 5 节](#5-失败与状态恢复交接失败节点故障与流式续接)。

把第 4 到 6 节的状态变化合起来看，P 侧的源块和 D 侧的请求各走一条独立的状态机，只在「D 读源块」和「D 通知读完」两个点上耦合。两条链上各有一个分叉，分别对应租约过期和加载失败：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：P 侧源块与 D 侧请求的两条状态机：只在「D 读源块」与「D 通知读完」两点耦合，各有租约过期与加载失败的分叉
flowchart TB
    subgraph PSIDE["P 侧：源块生命周期"]
        P1["<b>计算中</b><br/>Prefill 写入源块"] --> P2["<b>请求结束、响应已返回</b><br/>• request_finished() 要求延迟释放<br/>• 附带 remote_block_ids 等交接参数"]
        P2 --> P3["<b>保留中</b><br/>• 等待远端读取<br/>• 租约 30 s，心跳续期"]
        P3 -->|"收到 D 的读取完成通知"| P4["finished_sending"]
        P3 -->|"租约过期<br/>（未确认 D 已读完）"| P4
        P4 --> P5["<b>解除交接保留引用</b><br/>块可复用为本地缓存或回收"]
    end
    subgraph DSIDE["D 侧：请求与目标块状态"]
        D1["<b>收到带 do_remote_prefill 的请求</b><br/>• get_num_new_matched_tokens()<br/>• 报告外部可提供范围"] --> D2["<b>分配目标块</b><br/>• update_state_after_alloc()<br/>• 可寻址、不可读"]
        D2 --> D3["<b>WAITING_FOR_REMOTE_KVS</b><br/>• Worker 握手<br/>• 检查租约剩余时间<br/>• 提交 READ"]
        D3 -->|"finished_recving<br/>且无错误块"| D4["<b>更新有效范围</b><br/>解除阻塞，回到可调度"]
        D3 -->|"带错误块，或租约<br/>快到期而放弃读取"| D5{"kv_load_failure_policy"}
        D5 -->|"fail"| D6["<b>请求失败</b><br/>交由上层重试"]
        D5 -->|"recompute"| D7["<b>保留有效前缀</b><br/>缺失范围本地重算"]
        D4 --> D8["<b>末输入 token 前向</b><br/>进入普通 Decode"]
        D7 --> D8
    end
    D3 -.->|"心跳续租、NIXL READ"| P3
    D4 -.->|"读取完成通知"| P3
    classDef wait fill:#fff4e5,stroke:#d9822b;
    classDef bad fill:#fde8e8,stroke:#c0392b;
    class P3,D3 wait;
    class D6 bad;
```

**说明**：

- **D 侧的 `fail` / `recompute`** 是显式配置的失败策略，请求最终要么失败，要么在本地补算。
- **P 侧的租约过期**只是把源块放回可回收状态，不区分 D 是否已经读完。所以判断「来不来得及读」的责任在 D：快到期就不读，直接走加载失败的分支。
- 两条状态机之间没有第三条「全局事务」把它们绑在一起，靠的是心跳、到期时间和读完通知这三样信息。

### 7. 状态：一次 NIXL pull 请求的完整时序

以下限定为**成功交接路径**：标准 attention、D 无可复用本地前缀、使用示例 Proxy，P 的输出 token 不直接返回客户端。图中完成通知与 D 的后续执行可以并行推进，不要求 P 等到客户端收到首 token 才释放。

```mermaid
%% 图：一次 NIXL pull 请求的完整时序：P prefill 后保留源块，D 分配目标块、READ 取回 KV，接收完成后继续生成
sequenceDiagram
    participant C as 客户端
    participant R as Proxy
    participant P as P 实例
    participant DS as D Scheduler
    participant DW as D Worker / Connector
    C->>R: 原始生成请求
    R->>P: do_remote_decode=true，max_tokens=1
    P->>P: Prefill、采样，保留待交接源块
    P-->>R: kv_transfer_params
    R->>DS: 原请求与远端交接参数，经 D API / EngineCore
    DS->>DS: 查询匹配、分配目标块、等待远端 KV
    DS->>DW: Connector metadata
    DW-->>P: 心跳，续源块租约
    DW->>P: 必要的握手，检查租约，NIXL READ
    P-->>DW: KV 数据
    par 接收端推进
        DW-->>DS: finished_recving
        DS->>DS: 更新有效范围、解除阻塞、重新调度
        DS->>DW: 执行末输入 token 的前向并采样
        DW-->>R: 首 token，经 D 的引擎与输出链路
        R-->>C: 流式输出
    and 生产端回收
        DW-->>P: 读取完成通知
        P->>P: finished_sending 反馈，解除交接保留引用
    end
```

两侧是两个独立引擎中的请求对象，通过元数据关联，并不是把同一个 Python `Request` 对象从 P 搬到了 D。对客户端而言是一条生成流；对系统而言是一次跨实例执行状态接续。

在这个协议下，TTFT 的简化分解是：

$$
TTFT_{PD}\approx T_{\text{front}}+Q_P+T_P
+T_{\text{handoff}}+Q_{D,\text{ready}}+T_{D,\text{first}}+T_{\text{return}}
$$

其中交接项包含目标分配与传输相关等待，$$Q_{D,\text{ready}}$$ 只计就绪后等待执行的时间，避免重复计数。和共置相比，不能只看到新增的交接项，也要比较 $$Q_P$$、计算时间以及 Decode 干扰是否下降。

### 8. 协同：vLLM 提供什么，外部系统负责什么

vLLM 不包含池级的路由和控制。它向外提供信息和开关，由外部系统用它们做决定：

| 第五章的问题 | vLLM 提供什么 | 外部系统负责什么 |
|---|---|---|
| 路由 | 交接参数 `kv_transfer_params`<br/>排队与 KV 用量等指标 | 选 P 和 D，编排两次请求 |
| KV Affinity | KV 事件 `KVCacheEvent`（`BlockStored`、`BlockRemoved`） | 维护缓存位置视图，处理丢事件和重启 |
| 多轮复用 | `bidirectional_kv_xfer`：P 可以从 D 拉回已有的 KV | 记住每个对话上次的交接参数 |
| 容量配比与扩缩容 | 单实例的吞吐与延迟指标 | 决定 P、D 各几个实例，何时扩缩 |
| 背压 | 单实例的接纳上限，如 `--max-num-queued-reqs` | 按 D 的容量限制送进 P 的请求 |
| 失败与恢复 | `kv_load_failure_policy`、源块租约 | 重试、取消、流式续接 |

Table: 系统协同中 vLLM 与外部系统的分工

**说明**：

- **示例 Proxy 只做轮流分配**。`toy_proxy_server.py` 依次选下一个 P 和下一个 D，不看负载，也不看缓存，只适合验证功能。生产环境用 [vLLM Router](https://github.com/vllm-project/router)（vLLM 组织自己的路由器，支持 PD 路由），或 llm-d、Dynamo 这类更大的系统，各自覆盖的部分不同。
- **KV 事件只提供观察能力**。Connector 的 `take_events()` 与本地块事件不一定发布相同粒度的信息，用之前要核对。
- **双向传输**默认关闭，两侧都要打开，并且要求 PP = 1。D 上的块保留 `decoder_kv_blocks_ttl`（默认 480 秒，心跳不续期）；远端能提供的 token 少于 `kv_recompute_threshold`（默认 64）时，P 直接重算。配套的有状态 Proxy 是 `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py`，它保存 D 返回的交接参数，下一轮交给 P。
- **vLLM 的加载失败回退只覆盖恢复 Prompt KV 这一部分**，没有完整的跨实例流式故障恢复。已经生成了几百个 token 之后 D 崩溃，要靠上层重放或快照。

## 七、综合判断：如何组合架构，何时值得分离

### 1. 架构与生态组件如何组合

**1.1 按职责分层，而不是把名字排成一条必经链路**

沿用[第六章第 2 节](#2-状态kv-transfer-的三层抽象)的三层划分，把视角扩大到外围编排：

```mermaid
%% 图：PD 分离外围组件的三类职责：请求编排、vLLM 本地调度与执行、KV Connector 接入点对点传输或 KV 缓存与索引
flowchart TB
    R["<b>请求编排与池级控制</b><br/>• 路由<br/>• SLO<br/>• 容量<br/>• 取消与恢复"] --> V["<b>vLLM 本地调度与执行</b><br/>• Scheduler<br/>• KVCacheManager<br/>• Worker"]
    V --> C["<b>KV Connector</b><br/>把外部状态接入引擎生命周期"]
    C --> T["<b>点对点传输</b><br/>位置已知，直接交接"]
    C --> K["<b>KV 缓存与索引</b><br/>• 查找<br/>• 复用<br/>• 分层与驱逐"]
    K --> T
    K --> S[CPU / GPU / 远端内存 / 文件存储]
```

三类职责可以组合，也可以由一个项目同时覆盖：

- **Serving 语义与编排**：谁执行请求，何时接纳、等待、取消与交付；
- **KV 查找与生命周期管理**：哪些内容存在、放在哪里、何时失效；
- **数据传输与存储**：如何把相应字节送到目标位置。

本文的 NIXL pull 案例通过显式位置交接，不需要中央 KV 目录；面向跨请求共享的缓存系统则可能需要目录或其他发现机制。两种架构都成立，不应把前者写成所有 PD 系统的「全部协议」。

**1.2 组件各自站在哪一层**

| 组件 / 机制 | 主要职责 | 与 vLLM 的关系 |
|---|---|---|
| **NIXL** | 统一不同后端的数据移动接口，处理内存描述符与传输操作 | NIXL Connector 赋予它请求、block 与生命周期语义；不是全局路由器 |
| **Mooncake Transfer Engine** | 高性能数据传输 | 可作为 KV 移动的基础设施；要与 Mooncake Store 和完整系统方案区分 |
| **Mooncake Store** | 分布式对象 / KV 存储能力 | 有 `MooncakeStoreConnector` 接入；不等同于直接 P→D Connector |
| **LMCache** | KV 缓存、复用与分层管理 | 有 `LMCacheConnectorV1`、`LMCacheMPConnector` 等接入；传输可使用 NIXL 等机制 |
| **OffloadingConnector** | 为实例接入 KV 卸载与加载 | 可只改善单实例缓存容量或复用，并不必然发生 PD 分离 |
| **引擎之外的 Serving 系统** | 池级路由、容量、部署与可靠性等 | vLLM Router 管路由，AIBrix、production-stack 管 Kubernetes 部署，llm-d、Dynamo 范围更大；这些项目覆盖其中不同部分，具体能力需按版本核实 |

Table: PD 分离生态组件各自站在哪一层

v0.35.0 的 Connector 工厂里还有 MoRIIO、FlexKV、HF3FS、HiSparse、UMBP 等实现。先问「负责哪一层、如何组合」，再看名称。

`MultiConnector` 允许组合多个 Connector，但不会把多个缓存的命中长度相加：**按配置顺序选择首个报告可用 token 的 Connector 作为加载来源，向各 Connector 保存**；只要有一个还没查完，就先等它。因此顺序、兼容性和额外保存成本都需要评估。

**1.3 PD、共享缓存与 offloading：三个可组合但不同的问题**

- **PD 分离**改变计算位置：一次请求的两阶段由不同资源域执行。
- **跨请求 / 跨实例 KV 复用**改变重复工作：已有前缀可不再计算，也可能减少重复搬运。
- **KV offloading / 分层存储**改变状态驻留位置：在 GPU、CPU、远端内存、磁盘间权衡容量与访问成本。

可以有不分离的 vLLM 实例使用 LMCache，也可以有无共享缓存池的 P→D 直接交接，还可以三者结合。共享缓存与分层存储不是 PD 的强制组件；什么样的 KV 值得留、放在哪一层、取回还是重算，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。和 PD 直接有关的一点是：过度缓存低价值 KV，会抢占正在交接的网络和内存资源。

### 2. 哪些因素决定 PD 分离的收益

| 变化 | 可能的收益 | 同时增加的成本或风险 |
|---|---|---|
| 输入变长 | 分离可减轻对已有 Decode 的计算干扰 | Prefill 计算、KV 网络量、D 上下文容量与访问成本都可能上升 |
| 输出变长 | D 池更值得按持续生成优化 | 驻留时间、KV 增长与并发容量压力增加 |
| SLO 更严格 | 单独优化两阶段、控制直接干扰更有价值 | 网络、排队和交接尾部必须有足够预算 |
| 并发增加 | 更多机会摊薄权重访问、跨请求重叠传输 | NIC、HBM、队列与内存接纳可能饱和 |
| KV 表示更紧凑 | 网络量与容量下降 | 量化精度、格式兼容与转换代价；不保证整机瓶颈同步下降 |
| 前缀复用率提高 | 可减少重算或传输 | 命中发生在哪一侧很重要；热点、目录维护和驱逐会增加复杂度 |
| P/D 负载比例变化 | 可以分别扩缩与配置 | 如果变化快于扩缩容，资源分池可能导致一侧空闲、另一侧拥塞 |

Table: 决定 PD 分离收益的因素

因此「长 Prompt 适合分离」「低并发不适合分离」最多是筛选直觉，不是最终判定。小 KV、宽松 TTFT、很强的共置干扰也可能让低并发场景值得分离；反之，输入很长但 KV 巨大、网络不足，分离可能更差。

### 3. 如何与共置方案公平比较

至少比较三套方案：

1. 普通共置；
2. **调优过的** Chunked Prefill 共置；
3. PD 分离，允许分别调 P、D，但计算总 GPU 或总成本。

固定模型与权重语义、数值精度和质量要求，明确总 GPU 数、型号、网络拓扑与缓存预算。不能用「一台共置」对比「一台 P 加一台 D」后，把扩充资源的收益全部归给架构；若硬件异构，则更应报告总成本。

建议按如下流程实验：

- **先验证正确性**：相同输入、模板、adapter、停止条件，检查输出长度、终止行为以及允许误差内的模型质量；传输和布局变化后不能只看速度。
- **再控制负载**：用相同输入/输出长度分布、突发模型和前缀复用分布；分别报告冷缓存、热缓存与新连接握手成本。
- **扫描到达率**：不要只测无上限并发的吞吐点；找出 TTFT 和 TPOT / ITL 的 SLO 开始失效的位置。固定并发的闭环压测可能掩盖过载排队，需说明采用的负载模型。
- **报告完整结果**：成功率、吞吐、Goodput、分位数、资源量与成本，纳入超时、失败、重试与取消，而不是只统计成功传输。
- **主动注入故障**：传输失败、P 源块过期、D 容量耗尽、客户端取消，观察是否泄漏、是否造成重算风暴、是否破坏其他请求的 ITL。

最终选择的不是一条离线吞吐最高的曲线，而是**在目标负载与服务约束下，能持续提供服务且成本可接受的配置范围**。

### 4. 收益没有出现时，先看哪一段

分离后效果不如预期，先拆 TTFT 和 ITL：

- **TTFT 高**：P 算得快也没用时，看 Proxy 往返、D 分配等待、握手、传输与就绪后排队；
- **P 的 KV 越来越满**：看已算完待交接的保留时长，问题多半在 D 的容量，不在 P；
- **D 仍有 ITL 尖峰**：看 D 内部的 batch、抢占和 recompute。

NIXL 的传输时间、描述符数、失败与过期次数都有指标（`vllm:nixl_` 开头），要和引擎、Proxy 的排队及端到端指标一起看，单个传输指标不等于请求的 TTFT。完整的对照表见[《线上调优》](/tuning-from-symptoms-to-parameters.html#4-pd-分离部署的症状)。

如果准备调整「传输更快」「命中更多」「P 更强」中的任何一个，先问：**它缩短了哪一段关键路径，还是只把等待和内存占用转移到了别处？**

## 八、本文小结

### 1. 回到三个设计问题

| 问题 | 核心答案 | 必须同时记住的代价 |
|---|---|---|
| **计算如何拆** | 分开两阶段的执行资源，减少直接干扰，获得不同 batch、并行度与容量配置的自由 | 权重 / 容量共享减少、资源可能碎片化，增加交接工作 |
| **状态如何交接** | 用明确契约连接本地块管理、远端映射、传输完成与释放时机 | 匹配不等于就绪，计算结束不等于块可回收；数据与控制协议都需要正确 |
| **系统如何协同** | 联合考虑路由、缓存亲和性、P / 网络 / D 容量、背压与恢复 | 各组件局部高效不保证端到端 SLO，扩缩容和重试可能相互放大 |

Table: 三个设计问题的核心答案与代价

架构变化可以归纳为：

> **共置时，实例内的 Scheduler 与 KV 管理器协调两个阶段；分离后，两侧仍独立管理本地计算与内存，Connector 连接状态交接，外围编排连接请求与池级资源。**

### 2. 回顾完整请求链路及关键约束

1. 路由与接纳：选 P / D 组合，确认容量和兼容性
2. P 计算：生成 KV，结束请求不等于立即释放源块
3. 状态交接：分配目标、建立映射、传输与完成确认
4. D 接续：就绪后参与本地调度，持续生成并增长 KV
5. 输出与回收：交付客户端、解除引用、保留或驱逐缓存

在途容量与背压、取消与超时、失败与恢复跨越整条链。

在 NIXL pull 路径上，D 的 `WAITING_FOR_REMOTE_KVS` 是关键状态门槛，P 的延迟释放是关键生命周期约束。它们服务于同一个目标：**消费者读到正确且稳定的状态，生产者又不会无限期占住资源。** 正常交接靠匹配、传输完成和回收通知；异常时靠错误反馈、租约到期时间和 D 的读取前检查。

### 3. 几个容易混淆的概念

| 容易混淆 | 应当区分 |
|---|---|
| PD 共置 / 单机，PD 分离 / 跨节点 | 前者描述阶段是否共享实例资源域，后者描述物理部署位置 |
| 局部 Scheduler / 外部 Router | 前者决定本实例下一步算什么，后者决定请求在哪些实例执行；各自需要资源检查 |
| 本地 KV 管理 / 分布式缓存目录 | 两个本地池不会自动变成一个共享池，跨实例发现与复用是额外能力 |
| 传输提交 / 传输完成 / 请求完成 | 三个不同的时刻，对数据有效性和块回收含义不同 |
| 跨请求重叠 / 单请求延迟隐藏 | GPU 在算别人，不代表当前请求已经不用等自己的 KV |
| Raw throughput / Goodput | 完成多少工作，与多少请求在所有选定 SLO 下有效完成，不是同一指标 |
| KV 可重建 / 流式生成可无损恢复 | 后者还需要生成历史、输出位置和相关执行状态 |
| 框架边界 / 文章知识边界 | vLLM 不包办池级编排，不代表理解 PD 时可以忽略它 |

Table: PD 分离中容易混淆的概念

到这里，「一张卡不够」之后的两级扩展，多卡（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）与多实例（本篇），都已讲完。KV 离开显存、又能给以后的请求和别的实例用，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)；当这些边界不断外推，推理系统会如何从推理引擎走向 AI Serving OS，见[《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html)。

## 九、自测

1. 共置模式下，64 个请求正在生成，来了一个 2050 token 的 prompt，会对它们造成什么？Chunked Prefill 缓解了什么、没缓解什么？

   <details markdown="1"><summary>答案</summary>

   这一步从约 10 ms 变成约 102 ms，64 个请求的这个 token 间隔（ITL）都跟着变长。Chunked Prefill 把 prompt 切成几步（每步最多 512 个 token 时，每步约 33 ms），降低尖峰高度，但要连续慢好几步，新请求的 TTFT 也变长（102 → 142 ms），而且硬件、并行度和 KV 容量仍然共享。PD 分离让 prompt 不再进入 D 的 batch，去掉的是两个阶段之间的直接竞争；D 内部的抢占、长短上下文干扰仍在，还要付交接的代价。

   </details>

2. P 与 D 的最优配置各偏向什么？为什么共置时只能取折中？

   <details markdown="1"><summary>答案</summary>

   P：compute-bound，大 batch、高 TP（权重读一次服务很多 token）、追 TTFT 与吞吐；D：memory-bound，大并发、大 KV 池、追 TPOT，TP 按延迟和显存选。共置时 TP 度、batch、KV 预算只能有一套，对哪一侧都不是最优。

   </details>

3. Llama-3-70B、TP=8，2050 token 的 prompt 做 PD 分离，每个 rank 传多少 KV？400 Gb/s 的网卡理论上要多久？与一步 decode 比？

   <details markdown="1"><summary>答案</summary>

   一共 2050 × 320 KiB ≈ 641 MiB，每个 rank 约 80 MiB。每个 rank 有自己的网卡：约 1.7 ms；8 个 rank 共用一张：约 13.4 ms。一步 decode 约 10 ms，共用网卡时传输比一步还长，所以 D 必须一边传一边算别的请求，不能停下来等。

   </details>

4. 「匹配不等于就绪」「计算结束不等于块可回收」各防什么错误？

   <details markdown="1"><summary>答案</summary>

   前者：D 的 Scheduler 看到请求已分配块就开始 decode，但 KV 还在传，读到的是没写完的数据；要等传输完成才能重新调度。后者：P 侧请求一结束就释放源块，D 还没读完，READ 到的是已被复用的块；要等 D 的读完通知再释放。D 迟迟不来，P 靠租约回收；D 读之前检查到期时间，避免读到被复用的块。

   </details>

5. 外部 Router 选 P / D 组合时要检查哪些兼容性与容量？为什么「各组件局部高效不保证端到端 SLO」？

   <details markdown="1"><summary>答案</summary>

   兼容性：模型与 vLLM 版本、量化 / dtype、block size、TP 布局与 KV head 映射；容量：P 的 token budget 与队列、D 的空闲 KV 块、网络带宽；还有缓存亲和（前缀已在哪个 P、哪个 D）。局部最优可能让 P 全忙而 D 空闲，或传输拥塞，或重试与扩缩容互相放大，SLO 要在池级联合看。

   </details>

[^q0]: 要搬到 Decode 实例。Llama-3-70B 一个 2050 token 的 prompt，KV 约 641 MiB，TP=8 时每个 rank 约 80 MiB；每个 rank 有自己的 400 Gb/s 网卡约 1.7 ms，共用一张约 13.4 ms（理论下界）。vLLM 用 KV Connector 完成：Scheduler 侧决定匹配哪些范围、分配哪些块，Worker 侧注册内存、握手、传输、报告完成。NIXL pull 路径由 D 分配好块后读取 P 的源块，P 等到 D 读完才释放。详见[第四章](#四状态如何交接从请求契约到-kv-传输)、[第六章](#六vllm-怎样实现计算状态协同)。
[^q1]: 等 KV **到齐**之后。D 收到请求、分配好块不代表 KV 已到，Scheduler 把请求挂在 `WAITING_FOR_REMOTE_KVS`，Worker 报告接收完成后才放回可调度的队列，再重算最后一个输入 token，得到首 token。详见[第四章](#四状态如何交接从请求契约到-kv-传输)、[第六章第 4 节](#4-状态d-怎样匹配分配目标块等待)。
[^q2]: 不该无限接收。P 继续 Prefill 只会堆积传不出去的 KV：D 每秒比 P 少接 3 个请求，P 每张卡 50 GiB 的 KV 池不到 4 分钟就占满。背压要由外部的 Proxy / Router 负责：按 D 的可用容量限制送进 P 的请求，D 满了就限流、排队或换别的 D。两侧的 Scheduler 只管自己的实例。详见[第五章](#五系统如何协同从单请求正确到集群高效)、[第六章第 8 节](#8-协同vllm-提供什么外部系统负责什么)。
