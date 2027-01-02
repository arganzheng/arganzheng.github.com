---
layout: post
series: deep-dive-into-vllm
title: "大模型推理系统揭秘（17）：vLLM 与 SGLang：同一个请求穿过两套 Serving 系统"
subtitle: "vLLM vs SGLang: One Request Through Two LLM Serving Systems"
tags: [AI, AI-Infra, Inference, vLLM, SGLang]
catalog: true
date: 2026-07-11
updated: 2027-01-02
---

> **更新 @2026-12-26**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）与 SGLang v1.0.1（2026-12-22 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **NOTE** 本文对照 vLLM v0.35.0（tag `4cc0dd4`，2026-12-08）与 SGLang v1.0.1（tag `48602b7`，2026-12-22）的源码。文中文件路径、类名、默认值均以这两个版本为准；两个项目都以周为单位迭代，阅读时请以你手上的版本对照。SGLang 的路径省略前缀 `python/sglang/srt/`，vLLM 的路径省略前缀 `vllm/`。

前面各篇只讲 vLLM 一个系统。读者自然会问：**SGLang 呢？** 它和 vLLM 一样，是今天最常被部署的开源 LLM Serving 引擎，大规模 DeepSeek 部署、Agent 多轮会话、长 system prompt 的场景里经常是它被选中。两边的社区各有一组 benchmark 图，各自领先。

本文不做排行榜。一组吞吐数字至少取决于七个变量：模型、硬件、输入 / 输出长度分布、并发、prefix cache 命中率、attention / 采样 backend，以及一长串默认值。换一个变量，结论就可能翻转，而且两边每个版本都在变。

本文把前面各篇建立的分析框架用到第二个系统上，分两步：

1. **并排走一遍同一个请求**：它进哪个进程，排哪条队列，KV 存在哪张表、怎样复用、什么时候被踢出去，GPU 上由谁执行，多卡怎样切，PD 怎样拆。
2. **给每处差异找原因**：来自两个项目**不同的出发点**、**不同的定位**，还是只因为**功能落地的时间差**。

读完以后，你应该能在不看 benchmark 的情况下判断一个工作负载更适合谁，也能把这套方法用到第三个引擎上。

本篇的核心问题是：

> **vLLM 与 SGLang 在同一个请求的路径上，哪些地方做了不同的选择？这些选择来自什么出发点，又在什么工作负载下显出差别？[^q0]**

## 一、总览

### 1. 本篇的主线：同一个请求的八个分叉点，以及每处差异归到哪一类

本篇不按功能清单比较，而是先交代两个项目各自的出发点，再让同一个请求沿前面各篇建立的那条路径走一遍，在每个分叉点并排看两套系统的选择，然后把每处差异归成三类之一。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：两个出发点，同一个请求的八个分叉点，以及每处差异的三种归因
flowchart TB
    C2["<b>两个出发点（第二章）</b><br/>• vLLM：KV 显存碎片 → PagedAttention<br/>• SGLang：LM 程序的前缀重复计算 → RadixAttention<br/>• 功能会师了，复用单位、调度看命中、状态归属的痕迹还在<br/>• 源码版本：vLLM v0.35.0、SGLang v1.0.1"]
    subgraph FORK["同一个请求的八个分叉点（第三到十章）"]
        direction TB
        S1["<b>① 进程与边界（第三章）</b><br/>• vLLM：一个调度器指挥 N 个被动 worker，决策跨进程传<br/>• SGLang：每个 rank 一份调度器，与执行同进程，决策不传<br/>• 来源：出发点"]
        S2["<b>② 排哪条队列（第四章）</b><br/>• vLLM：一个 token 预算，running 先、waiting 后<br/>• SGLang：先试 prefill batch，否则 decode<br/>• SGLang 按预估的未来 KV 准入<br/>• 来源：出发点"]
        S3["<b>③ KV 存在哪张表（第五章）</b><br/>• vLLM：block 为单位（默认 64 个 token）、哈希链定位、请求持 block table<br/>• SGLang：token 槽为单位、基数树定位、矩阵记槽号<br/>• 来源：出发点"]
        S4["<b>④ GPU 上谁执行（第六章）</b><br/>• runner 与 worker 的位置不同<br/>• attention 后端与图捕获的配置方式不同<br/>• 来源：② 的推论"]
        S5["<b>⑤ 多卡怎么切（第七章）</b><br/>• 共同的那一组几乎一样<br/>• 分叉在 DeepSeek 式大规模 MoE 带来的那一组<br/>◦ vLLM：多个 EngineCore 组成 DP<br/>◦ SGLang：在一个 TP 组内划分 attention DP<br/>• 来源：① 的推论"]
        S6["<b>⑥ PD 分离与多级缓存（第八章）</b><br/>• vLLM：一个 KVConnector 抽象加多个实现，路由交给外部<br/>• SGLang：P / D 两套队列内置，网关原生路由<br/>• 多级缓存：vLLM 走 connector，SGLang 长在基数树上<br/>• 来源：定位"]
        S7["<b>⑦ 解码的扩展（第九章）</b><br/>• 投机解码、结构化输出、LoRA、多模态按清单对照<br/>• 两边都有，差别在清单与默认值<br/>• 来源：时间差"]
        S8["<b>⑧ API 与生态（第十章）</b><br/>• 入口、硬件、模型清单、指标<br/>• 网关的归属：外部项目还是随仓库发布<br/>• 来源：网关是定位，其余是时间差"]
        S1 -- "进了调度器，先排队" --> S2
        S2 -- "排上了，KV 放在哪" --> S3
        S3 -- "表备好，交给 GPU" --> S4
        S4 -- "一张卡放不下" --> S5
        S5 -- "一个实例不够" --> S6
        S6 -- "能跑起来了，输出还要变花样" --> S7
        S7 -- "最后看外面：谁来用它" --> S8
    end
    ATTR["<b>每处差异归成三类</b><br/>• 出发点：显存碎片 vs 前缀复用，痕迹改不掉（第二章）<br/>• 定位：执行层 vs 带编排，决定什么在仓库里<br/>• 时间差：两边都在补，下个版本可能就没了<br/>◦ 例：SGLang 的 jump-forward 到 v1.0 已经去掉"]
    CH["<b>怎么选：按工作负载（第十一章）</b><br/>• 先问负载的前缀复用率、上下文长度、是不是 MoE<br/>• 一张吞吐图里至少藏着七个变量，不能直接搬"]
    C2 -- "带着出发点，看同一个请求怎么走" --> S1
    S8 -- "八处分叉看完，给差异归类" --> ATTR
    ATTR -- "只有出发点与定位进选型结论" --> CH
    classDef origin fill:#f5f5f5,stroke:#616161;
    classDef stage fill:#e3f2fd,stroke:#1565c0;
    classDef outer fill:#f3e5f5,stroke:#7b1fa2;
    classDef attr fill:#fff8e1,stroke:#f9a825;
    classDef pick fill:#e8f5e9,stroke:#2e7d32;
    class C2 origin;
    class S1,S2,S3,S4,S5 stage;
    class S6,S7,S8 outer;
    class ATTR attr;
    class CH pick;
```

**说明**：

- **两个出发点**（[第二章](#二两个出发点)）：vLLM 从显存碎片出发，SGLang 从前缀复用出发；功能后来大面积重叠，但 block hash 表与基数树这两种数据结构没换，后面的分叉里有几处要回到这里找原因。
- **进程与边界**（[第三章](#三进程与边界请求从-http-到-gpu)）：这是全篇最底层的一处分叉，后面几处多半是它的推论。决策要不要跨进程传，决定了有没有「翻译层」这笔开销，也决定了调度器要不要保证确定性。
- **排哪条队列**（[第四章](#四调度一个-token-预算-vs-两条队列)）：vLLM 不分阶段，KV 不够了再抢占；SGLang 分阶段，收请求时就按预估预留，不够时批量撤回并调整预估。长 prompt 和大量 decode 混在一起时，两种做法差得最多。
- **KV 存在哪张表**（[第五章](#五kv-cacheblock-hash-表-vs-基数树)）：block 粒度与 token 粒度的差别直接决定了前缀命中的精度和索引的开销，[第五章第 3 节](#3-差异的后果)列出后果。
- **GPU 上谁执行**（[第六章](#六gpu-执行)）：这一层两边最接近，差异主要在配置方式，不在机制。
- **多卡怎么切**（[第七章](#七多卡)）：共同部分几乎一致，分叉在大规模 MoE 那一组能力上，其中差得最多的是 attention 的 DP 放在哪一层。
- **PD 分离与多级缓存**（[第八章](#八pd-分离与多级缓存)）：PD 分离的差别来自「定位」，不是「能力」：vLLM 一个抽象加多个实现，把编排留给外部；SGLang 把两套队列和网关放进仓库。多级缓存两边都内置，只是挂的位置不同。
- **解码的扩展**（[第九章](#九解码的扩展)）：投机解码、结构化输出、LoRA、多模态两边都有，差别在清单与默认值。
- **API 与生态**（[第十章](#十api-与生态)）：常被忽略的差别是网关的归属：vLLM 只管单个实例，SGLang 把 Rust 写的 `sgl-router` 放在同一个仓库里，按引擎上报的负载和 KV 事件选实例。
- **每处差异归成三类**：出发点造成的改不掉，定位造成的要看你想要什么，时间差造成的不值得写进选型结论。出发点留下了什么，见[第二章第 3 节](#3-出发点留下的痕迹)；哪些时间差已经消失，见[第十二章](#十二本文小结)。
- **怎么选**（[第十一章](#十一怎么选按工作负载不按排行榜)）：结论是一张按负载走的决策表，不是一个名字。

### 2. 同一个对象在两套系统里放在哪、谁能看见

前面各篇都有一张「谁创建、活在哪一侧、活多久、谁能看见」的表。这里把同一批对象在两套系统里的位置并排放。表里的名词后面各章都会讲，第一遍可以只看位置和后果两列：

| 对象 | vLLM：在哪 | SGLang：在哪 | 带来什么后果 | 章节 |
|---|---|---|---|---|
| 这一轮的调度决策 | 一份，在 EngineCore 进程，**序列化后跨进程**发给每个 worker | **每个 rank 各算一份相同的**，不传 | vLLM 多一次序列化和一层翻译；SGLang 必须保证各 rank 的输入相同、计算确定 | 第三章第 3 节 |
| 请求对象 | 权威的一份在 EngineCore；worker 里有一份副本，靠每步增量同步 | 调度与执行同进程，**只有一份** | vLLM 要保证两份对得上；SGLang 没有这个问题，但执行侧也不能独立于调度演进 | 第三章 |
| KV 的复用索引 | block hash 表，以 block 为单位（默认 64 个 token） | 基数树，以 token 为单位（页大小默认 1） | 同样 1000 个 token 的前缀，vLLM 命中 960 个，SGLang 命中 1000 个 | 第五章第 3 节 |
| 这个请求占了哪些 KV | 一张 block table，记 block id | `req_to_token` 矩阵的一行，记槽号 | vLLM 一格管 64 个 token，SGLang 一格管 1 个 | 第五章第 2 节 |
| 前缀命中了多少 | worker **不知情**，只是少收到几个要算的 token | 调度与执行共享同一棵树 | 想在执行侧按命中做优化，SGLang 可以，vLLM 只能放在调度侧 | 第五章第 3 节 |
| 上一轮刚采出的 token | worker 的显存，按请求的 slot 取 | 本进程的显存，按 `req_pool_idx` 取 | 两边都不用等 token 回到 CPU 就能排下一轮 | 第四章第 4 节 |
| P 和 D 怎样配对 | **外部**的 proxy 或路由器 | 随仓库发布的网关 | 决定了配对时能不能直接用引擎内部的状态（KV 在哪、队列多长） | 第八章 |

Table: 同一批对象在两套系统里的位置与后果

**说明**：

- **第一行派生出其余大半**。决策要不要跨进程传，决定了要不要保证确定性、有没有翻译层，以及执行侧能不能看见调度侧的信息。
- **谁能看见什么，决定了各自能做什么**。vLLM 的执行侧看不见前缀命中，那类优化就只能放在调度侧；SGLang 的网关和引擎在同一个仓库，上报格式一起改，所以网关能直接用引擎的负载和 KV 事件选实例。

### 3. 同一个请求，vLLM 与 SGLang 各怎么走

三个结论先放在这里，后面各章逐项展开；全部维度的对照表在[第十二章](#1-逐项对照)。

**1、出发点不同，功能面已经重叠。**

vLLM 从 PagedAttention 出发，要解决 KV cache 的显存碎片，办法是分 block。SGLang 从 RadixAttention 出发，要解决 LM 程序里大量共享前缀的重复计算，办法是用基数树管理 KV 的复用。

今天 vLLM 默认开 prefix caching，SGLang 也有分页 allocator；chunked prefill、投机解码、结构化输出、PD 分离、多模态，两边都有。差别不在「有没有」，而在「状态放在哪、谁调谁」。

**2、vLLM 是一个调度器指挥 N 个 worker，SGLang 是每个 TP rank 各跑一份调度器。**

vLLM 的 Scheduler 和 KVCacheManager 在一个 EngineCore 进程里，调度结果（`SchedulerOutput`）跨进程发给 worker。SGLang 的 Scheduler 与 ModelRunner 在同一个进程里，每个 TP rank 收到同样的请求、做同样的决策，结果不用传。

**3、外延不同：SGLang 收进仓库的，vLLM 有一部分交给外部。**

SGLang 为 DeepSeek 式的大规模 MoE 部署集成了一整套：DP attention、DeepEP、EPLB、两 batch 重叠、PD 分离、HiCache 三级缓存、Rust 写的 `sgl-router`。vLLM 对应的能力也都有，但路由和编排交给外部项目，KV 的传输与存储收在 `KVConnector` 一个抽象下面。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 两个出发点 | PagedAttention 与 RadixAttention 各自解决什么问题；它们在今天结构里留下的痕迹 |
| 三 | 进程与边界 | 一个请求从 HTTP 到 GPU 各经过哪些进程；一个调度器 vs N 个调度器 |
| 四 | 调度 | 一个 token 预算 vs 两条队列；抢占 vs 撤回；两种 CPU / GPU 重叠；batch 有没有阶段 |
| 五 | KV Cache | block hash 表 vs 基数树；block table vs `req_to_token`；同一段前缀各命中多少 |
| 六 | GPU 执行 | ModelRunner、attention backend 的选择、CUDA Graph 的配置方式 |
| 七 | 多卡 | TP / PP / EP / DP 的共同点；DP attention、EPLB、TBO / DBO 的分叉 |
| 八 | PD 分离与多级缓存 | `KVConnector` vs `disaggregation/`；谁来做 P / D 路由；D 满了请求停在哪；多级缓存挂在哪 |
| 九 | 解码的扩展 | 投机解码、结构化输出、LoRA、多模态的清单对照 |
| 十 | API 与生态 | 入口、网关、硬件、模型、可观测 |
| 十一 | 怎么选 | benchmark 为什么不能直接搬；按工作负载的决策表 |
| 十二 | 本文小结 | 逐项对照表，各归到哪类来源；四个月里哪些差异消失了 |
| 十三 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、两个出发点

### 1. vLLM：显存碎片

vLLM 的起点是 2023 年的 PagedAttention 论文（SOSP'23）。

- **问题**：按最大长度预分配 KV cache 的系统，真正存放有效 KV 的显存只占两三成，其余被内部碎片、外部碎片和预留吃掉（[《KV Cache》](/kv-cache-memory-core.html)）。
- **答案**：借用操作系统的虚拟内存。KV 按固定大小的 block 分配，请求持一张 block table，attention kernel 按表查 block。
- **影响**：block 成了分配单位，continuous batching、抢占、prefix caching、PD 分离的 KV 交接就都以 block 为单位展开。

### 2. SGLang：前缀复用

SGLang 的起点是同年年底的论文《SGLang: Efficient Execution of Structured Language Model Programs》（NeurIPS 2024）。

- **问题**：模型常被当作程序的一部分调用，例如多轮对话、few-shot、self-consistency 的多次采样、agent 的 tree search。这些请求共享很长的前缀，而当时的引擎把每个请求当作独立的 token 串，从头 prefill。
- **答案**，有三部分：
  1. **RadixAttention**：用基数树组织所有在役与已完成请求的 KV，前缀匹配上就复用，按 LRU 驱逐；
  2. **压缩 FSM** 的约束解码：结构化输出时，一次跳过多个确定的 token；
  3. **前端 DSL**（`sglang.lang`：`gen`、`select`、`fork`）：让程序把哪里共享前缀显式地告诉运行时。

### 3. 出发点留下的痕迹

两条路很快会师：vLLM V1 把 prefix caching 做成默认开启（[《KV Cache》](/kv-cache-memory-core.html)），SGLang 加了 `page_size`、分页 allocator 和 chunked prefill。但出发点没有被抹平，它决定了今天几处结构性差异：

| 差异 | vLLM | SGLang |
|---|---|---|
| 复用的单位 | **block**：按 block 内容哈希，整个 block 才能命中；block 有引用计数 | **token 序列**：树节点的 key 是一段 token，可以停在任意位置命中（`page_size` > 1 时按页对齐）；节点有锁计数 |
| 调度器怎样看待命中 | 当作「这个请求少算几个 block」，顺序仍按 FCFS 或优先级 | 可以当作排序依据：`lpm`（longest prefix match）、`dfs-weight` 等策略先跑命中长的 |
| 状态归谁管 | KVCacheManager 管 block，Scheduler 管请求，之间是明确的接口 | `UnifiedRadixCache` 同时是 KV 索引、前缀匹配器和驱逐器，Scheduler 直接持有它 |

Table: 出发点在今天的结构里留下的三处差异

> [!NOTE] 看命中排序，两边默认都不开
>
> SGLang 的 `lpm`、`dfs-weight` 要自己选，默认策略是 `fcfs`。
>
> vLLM v0.35.0 也有一个可选项 `cache_aware_admission_window`：KV 用量过半以后，在排队的前 N 个请求里先收前缀已经在 KV cache 里的。默认是 0，即严格按到达顺序。它只调整收请求的先后，看不到树的形状。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：两个出发点如何会师，又各自在今天的结构里留下什么痕迹
flowchart LR
    subgraph V["vLLM 的起点（2023-06）"]
        V1["问题：KV 显存碎片"] --> V2["PagedAttention：按 block 分配 + block table"]
    end
    subgraph S["SGLang 的起点（2023-12）"]
        S1["问题：LM 程序的前缀重复计算"] --> S2["<b>论文的三部分答案</b><br/>• RadixAttention：基数树 + 缓存感知调度<br/>• 压缩 FSM<br/>• 前端 DSL"]
    end
    V2 -->|"V1 默认开 prefix caching"| M["<b>功能面重叠</b><br/>• chunked prefill<br/>• 投机解码<br/>• 结构化输出<br/>• PD 分离<br/>• 多模态"]
    S2 -->|"page_size · 分页 allocator · chunked prefill"| M
    M --> D1["<b>痕迹 1：复用单位</b><br/>block vs token 序列"]
    M --> D2["<b>痕迹 2：调度看命中</b><br/>少算几个 block vs 排序依据"]
    M --> D3["<b>痕迹 3：状态归属</b><br/>KVCacheManager / Scheduler 分开 vs 基数树一体"]
```

出发点为什么到今天还重要？[^q1]因为功能可以补，数据结构很难换。block hash 表与基数树各自决定了命中粒度、驱逐方式、锁定方式和调度器能看到什么，后面四、五两章会逐项看到。

## 三、进程与边界：请求从 HTTP 到 GPU

### 1. vLLM：一个调度器、N 个 worker

[《vLLM 整体架构》](/vllm-architecture-overview.html#六进程视图模块跑在哪怎样通信)画过 vLLM 的三类进程，这里只重述和 SGLang 对照时要用的部分：

- **API Server 进程**：FastAPI 路由 → `AsyncLLM`（`v1/engine/async_llm.py`）→ `InputProcessor` 在这里 **tokenize**，产出 `EngineCoreRequest`；输出侧 `OutputProcessor` 持每个请求的 `IncrementalDetokenizer`，**detokenize 也在这里**。
- **EngineCore 进程**（`v1/engine/core.py` 的 `EngineCoreProc`）：经 ZMQ 收请求，由 `Scheduler` 和 `KVCacheManager` 做决策，再通过 `Executor` 下发。
- **Worker 进程**（`v1/executor/multiproc_executor.py` 的 `WorkerProc`，每个 TP / PP rank 一个）：`SchedulerOutput` 经共享内存 `MessageQueue`（`rpc_broadcast_mq`）广播到所有 worker；`GPUModelRunner` 翻译成张量、forward、采样；`ModelRunnerOutput` 回到 EngineCore。

调度决策只做**一次**，然后作为数据跨两道边界传递。`SchedulerOutput` 因此是全系统最重要的契约（字段见[《GPU 执行（上）》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)）。

### 2. SGLang：每个 TP rank 一份调度器

#### 2.1 起哪几种进程

SGLang 的 `Engine._launch_subprocesses()`（`entrypoints/engine.py`）是另一种分法：

| 进程 | 几个 | 里面有什么 |
|---|---|---|
| **HTTP Server** | 1 | FastAPI（`entrypoints/http_server.py`）和 `TokenizerManager`（`managers/tokenizer_manager.py`），负责 tokenize |
| **Scheduler** | tp_size × pp_size | **完整的一套**：`Scheduler`（`managers/scheduler.py`）→ `TpModelWorker`（`managers/tp_worker.py`）→ `ModelRunner`（`model_executor/model_runner.py`）→ attention backend |
| **Detokenizer** | 1 | `DetokenizeState`（`managers/incremental_detokenize.py`），把 token id 增量还原成文本 |
| **DataParallelController** | `dp_size` > 1 时 1 个 | 把请求分给各 DP 副本（`managers/data_parallel_controller.py`） |

Table: SGLang 的四种进程

和 vLLM 差得最多的是第二行：调度器和执行在同一个进程里，几张卡就有几份调度器。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两套系统的进程拓扑：vLLM 一个 EngineCore 指挥 N 个 WorkerProc，SGLang 每个 rank 一个 Scheduler 进程、各自内含 ModelRunner
flowchart LR
    subgraph VL["vLLM"]
        direction LR
        VA["<b>API Server 进程</b><br/>• AsyncLLM<br/>• InputProcessor（tokenize）<br/>• OutputProcessor（detokenize）"]
        VE["<b>EngineCore 进程</b><br/>• Scheduler<br/>• KVCacheManager<br/>• Executor"]
        VW0["<b>WorkerProc rank 0</b><br/>GPUModelRunner"]
        VW1["<b>WorkerProc rank 1</b><br/>GPUModelRunner"]
        VA -->|"ZMQ：EngineCoreRequest"| VE
        VE -->|"shm MessageQueue：SchedulerOutput"| VW0
        VE -->|"shm MessageQueue：SchedulerOutput"| VW1
        VW0 -->|"ModelRunnerOutput"| VE
        VE -->|"ZMQ：EngineCoreOutputs"| VA
    end
    subgraph SG["SGLang"]
        direction LR
        SA["<b>HTTP Server 进程</b><br/>TokenizerManager（tokenize · rid_to_state）"]
        SS0["<b>Scheduler 进程 rank 0</b><br/>• Scheduler<br/>• UnifiedRadixCache<br/>• TpModelWorker<br/>• ModelRunner"]
        SS1["<b>Scheduler 进程 rank 1</b><br/>• Scheduler<br/>• UnifiedRadixCache<br/>• TpModelWorker<br/>• ModelRunner"]
        SD["<b>Detokenizer 进程</b><br/>DetokenizeState 增量 detokenize"]
        SA -->|"ZMQ：TokenizedGenerateReqInput"| SS0
        SS0 -->|"broadcast_pyobj"| SS1
        SS0 -->|"ZMQ：token ids"| SD
        SD -->|"ZMQ：文本"| SA
    end
```

#### 2.2 一个请求怎样走

1. **HTTP Server 进程**：`TokenizerManager` tokenize，给请求建一个 `ReqState`（存在 `rid_to_state` 里），经 ZMQ 把 `TokenizedGenerateReqInput` 发给调度器。
2. **Scheduler 进程，rank 0**：`attn_tp_rank == 0` 的那个进程从 ZMQ 拉取请求，由 `_broadcast_reqs_across_ranks` 广播给同组的其他 rank（`managers/scheduler_components/request_receiver.py`）。
3. **每个 Scheduler 进程**：各自调度、各自 forward 自己那一份权重。
4. **Detokenizer 进程**：收到 token id，还原成文本，经 ZMQ 发回 `TokenizerManager`。
5. **HTTP Server 进程**：写回 HTTP 响应。

> [!NOTE] DP 副本之间怎样分请求
>
> 由 `load_balance_method` 决定，默认 `auto`：一般是 `round_robin`，PD 分离的 P 侧是 `follow_bootstrap_room`（[第八章](#八pd-分离与多级缓存)）。另可选 `total_requests`、`total_tokens`。

#### 2.3 和 vLLM 逐项对照

| | vLLM | SGLang |
|---|---|---|
| tokenize 在哪 | API Server 进程（`InputProcessor`） | HTTP Server 进程（`TokenizerManager`） |
| detokenize 在哪 | API Server 进程（`OutputProcessor`） | 独立的 Detokenizer 进程 |
| `stop` 字符串在哪检查 | API Server 进程；命中后发 ABORT 通知 EngineCore，可能多算一步 | Scheduler 进程；每步把末尾几个 token 还原成文本来找，命中后直接结束请求 |
| 调度器份数 | 1 | tp_size × pp_size（每 rank 一份，决策相同） |
| 调度结果如何到 GPU | 跨进程：`SchedulerOutput` 经共享内存队列 | 同进程：`ScheduleBatch` → `ForwardBatch` |
| 请求如何到达其他 TP rank | 不需要：worker 只收 `SchedulerOutput` | rank 0 拉取后 `broadcast_pyobj` 给同组 rank |
| DP 副本 | 多个 EngineCore，API Server 侧分发 | `DataParallelController` 进程分发 |
| 入口的其它形态 | `LLM` 类、`AsyncLLM`、gRPC server、独立进程的 Rust 前端（`VLLM_USE_RUST_FRONTEND`，默认关） | `Engine` 类、gRPC server、嵌在调度进程里的 Rust 前端（`SGLANG_RUST_SERVER`，默认关） |

Table: 进程与边界对照

### 3. 一份决策 vs N 份相同的决策

#### 3.1 两种做法各付什么代价

这是两套系统最底层的结构差异。为什么 SGLang 让每个 TP rank 各跑一份 Scheduler？[^q2]以两张卡（TP = 2）、来了一个 512 token 的请求 R3 为例：

![TP = 2 时，来一个新请求 R3，从收到请求到两张卡开始 forward：vLLM 决策算 1 次再传结果，SGLang 先传请求再各算 1 次](/img/in-post/vllm-vs-sglang-one-decision.svg)

**说明**：

- **两边都有东西要过进程**：vLLM 传的是每一步的调度结果；SGLang 传的是新来的请求，调度结果由两个 rank 各自算出，不用传。
- **决策的结果必须一样**：两张卡各拿一半权重，合起来才算得出一个 token。右边两份决策只要有一处不同，两张卡就对不上了。

| | vLLM：算一次，传结果 | SGLang：不传结果，各算一次 |
|---|---|---|
| 代价 | 每步序列化、跨进程传，worker 再翻译成张量（[《GPU 执行（上）》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)的「翻译层」） | 每个 rank 都花一份 CPU 做同样的决策；所有 rank 必须**输入相同、决策相同** |
| 好处 | worker 完全被动，调度器可以任意复杂，不用管确定性 | Scheduler 和 ModelRunner 之间没有进程边界，`ScheduleBatch` 直接变成 `ForwardBatch` |

Table: 一份决策与 N 份相同的决策

#### 3.2 怎样保证 N 份决策相同

- **输入相同**：`RequestReceiver` 先把请求广播给所有 rank，再开始调度。
- **计算确定**：调度器里不能有依赖本地状态的分支。时间、随机数、本地显存余量这类值，每个 rank 看到的可能不一样，要用就得先统一。

> [!NOTE] Java 经验参照：复制状态机，但没有共识协议
>
> 「每个节点各跑一份相同的逻辑，不用传结果」就是复制状态机：同样的输入序列，喂给同样的确定性状态机，各副本得到同样的状态。对照着看：
>
> - **相同处**：都要求输入相同、计算确定。
> - **不同处**：分布式系统通常配一个共识协议，保证各副本的输入序列真的相同。这里**没有共识协议**，只是先把请求广播给所有 rank，之后全靠「计算是确定的」这条假设。
> - **出错时的样子**：不报错，而是挂死。某些 rank 以为这一步算 A，另一些以为算 B，集合通信对不上。
> - **要排掉的东西**：时间、随机数、本地显存余量、哈希的随机化、字典遍历顺序。
>
> 相当于把一段逻辑同时跑在多个 JVM 上，要求结果逐位一致，而且没有任何校验机制告诉你哪一台算歪了。

#### 3.3 两边在互相靠近，但这个分法没有变

- **调度提前做**：vLLM 的 `async_scheduling` 也让调度先走一步，不等上一轮的结果（[第四章第 4 节](#4-两种-cpu--gpu-重叠)）。
- **前端换成 Rust**：两边都有，都默认关闭。
  - vLLM 用 `VLLM_USE_RUST_FRONTEND` 打开，它仍是单独的进程，经 ZMQ 和 EngineCore 通信。
  - SGLang 用 `SGLANG_RUST_SERVER` 打开，它嵌在 rank 0 的调度进程里（`rust/sglang-server/`），省掉 HTTP、tokenizer、detokenizer 与调度器之间的几道 ZMQ。

「一个调度器」与「N 个相同的调度器」，两边都没有改。

## 四、调度：一个 token 预算 vs 两条队列

### 1. vLLM：一个循环、一个预算

[《Scheduler》](/scheduler-batch-and-fairness.html)讲过，vLLM V1 的 `Scheduler.schedule()`（`v1/core/sched/scheduler.py`）没有 prefill / decode 之分，一步这样走：

1. **定预算**：`token_budget = max_num_scheduled_tokens`，这一步最多算这么多 token。
2. **先 `running`**：每个请求推进 1 个 token（投机解码时 `1 + K`）；还没 prefill 完的，推进预算剩下的那段。
3. **再 `waiting`**：预算有剩，就按 FCFS 或 `priority`（`config/scheduler.py`）取新请求。
4. **block 不够就抢占**：`running` 里有请求分不到 block 时，弹出尾部的请求（`self.running.pop()`，优先级模式下取优先级最低的），置 `RequestStatus.PREEMPTED` 回 waiting，下次从头重算。为什么选重算不选 swap，见[《KV Cache》](/kv-cache-memory-core.html)。

**收新请求时看什么**：整段输入的 block 放得下（`scheduler_reserve_full_isl`，默认开），就收。以后要生成的输出不算在内。

> [!NOTE] 预算的默认值随硬件而定
>
> API server 分三档（`engine/arg_utils.py`）：显存 160 GiB 及以上 16384；70 GiB 及以上（A100 除外）8192；其余 2048。`LLM` 类对应 16384、16384、8192。`max_num_seqs` 前两档 1024，最后一档 256。
>
> 不想让一个长 prompt 占满预算，用 `long_prefill_token_threshold` 限制单个请求一步最多算多少，默认不限。

### 2. SGLang：先 prefill 后 decode、带预留的准入

#### 2.1 一轮的顺序：要么 prefill，要么 decode

SGLang 的 `Scheduler.get_next_batch_to_run()` 这样走：

1. **合并**：把上一轮 prefill 完的请求并进 `running_batch`，从此按 decode 推进。
2. **先试 prefill**：`get_new_batch_prefill()` 从 waiting 队列取新请求，组成 prefill batch。组得出来，这一轮就跑它，`forward_mode` 是 `EXTEND`。
3. **组不出来才 decode**：`update_running_batch()` 先用 `check_decode_mem()` 看 KV 够不够，不够就 `retract_decode()`，然后跑 decode batch，`forward_mode` 是 `DECODE`。

两边一轮的流程并排放：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两套调度循环的一次迭代：vLLM 单循环单预算、先 running 后 waiting；SGLang 先尝试 prefill batch、否则 decode batch，并在组 decode 前检查内存与撤回
flowchart TB
    subgraph VL["vLLM Scheduler.schedule()"]
        direction TB
        VA["token_budget = max_num_scheduled_tokens"] --> VB["<b>遍历 running</b><br/>• 每请求 1 个 token 或剩余 chunk<br/>• 分 block 失败 → 弹出 running 尾部，PREEMPTED"]
        VB --> VC["<b>遍历 waiting（fcfs / priority）</b><br/>查 prefix cache → 分 block → 占预算"]
        VC --> VD["SchedulerOutput → Executor"]
    end
    subgraph SG["SGLang Scheduler.get_next_batch_to_run()"]
        direction TB
        SA["合并上一轮 prefill batch 进 running_batch"] --> SB{"waiting 有请求，<br/>而且收得下？"}
        SB -->|是| SC["<b>PrefillAdder</b><br/>• 按 schedule_policy 排序<br/>• 预算 = max_prefill_tokens · chunked_prefill_size · max_running_requests，减去给未来输出预留的 KV"]
        SC --> SE["prefill / extend batch → run_batch"]
        SB -->|否| SD["<b>update_running_batch</b><br/>• check_decode_mem<br/>• 不够 → retract_decode，重新估计 new_token_ratio"]
        SD --> SF["decode batch → run_batch"]
    end
```

#### 2.2 长 prompt 来了，两边差在哪

一张 80 GB 的 H100，两边每轮的上限按默认都是 8192 个 token。r1、r2 正在 decode，来了一个 20000 token 的 r3：

![r1、r2 正在 decode 时来了 20000 token 的 r3，两边前 4 轮各算什么：vLLM 每步都带上 r1、r2，SGLang 先用 3 轮算完 r3](/img/in-post/vllm-vs-sglang-long-prompt.svg)

**说明**：

- **vLLM**：每步先给 r1、r2 各 1 个，剩下的 8192 − 2 = 8190 个给 r3。3 步算完 r3，r1、r2 没有停过，但每个 token 都要等一整个大 batch 算完。
- **SGLang**：r3 切成 8192、8192、3616 三段，占掉 3 轮。r1、r2 停 3 轮，第 4 轮才接着出 token。
- **r3 自己差不多**，两边都是第 3 轮算完，得到首 token。

SGLang 不想让 decode 停这么久，有两个开关，默认都不开：`enable_mixed_chunk` 把 prefill 的一段和 decode 放进同一个 batch；`prefill_decode_interval` 规定跑完一个 prefill batch 后，先跑几轮 decode 再收下一个。vLLM 也有同类的选项：`prefill_schedule_interval` 让每 N 步才算一次 prefill，默认 1，即每步都算。

> [!NOTE] 一轮 prefill 的三个上限
>
> - `max_prefill_tokens`：默认 16384。
> - `chunked_prefill_size`：一个长 prompt 切成多大的段，按显存自动定，< 20 GB 为 2048，< 60 GB 为 4096，< 160 GB 为 8192，其余 16384。
> - `max_running_requests`：同时在跑的请求数。

#### 2.3 收几个新请求：给未来的输出预留 KV

vLLM 收新请求只看输入放不放得下。SGLang 的 `PrefillAdder`（`managers/scheduler_components/prefill_admission.py`）还要算上**以后会生成的 token**：

- **已经在跑的请求**：每个预留 `(max_new_tokens − 已生成) × new_token_ratio`。大多数请求写不到上限就结束，所以乘一个小于 1 的比例。
- **新请求**：输入加上完整的 `max_new_tokens`，不打折。

**说明**：带 `ignore_eos=True` 的请求一定会写到上限，所以不打折，按 1.0 算。全部一次计入放不下时，SGLang 再按「剩余最少的先结束、结束就释放 KV」推演一遍，峰值放得下就收。单个请求的剩余输出按最多 4096 个算。

池里能用的位置减去第一项，剩下的够放几个第二项，就收几个：

![同样的 KV 池还剩 8192 个位置，两边一次收几个新请求：vLLM 16 个，SGLang 在 ratio 0.7 时 1 个、0.098 时 4 个](/img/in-post/vllm-vs-sglang-admission.svg)

**说明**：

- **vLLM 收 16 个**：500 个 token 占 8 个 block，8192 ÷ 512 = 16。26 个请求一起往下写，KV 迟早不够，到时再抢占。
- **SGLang 收 1 个**：预留 10 × 800 × 0.7 = 5600，剩 8192 − 5600 = 2592，只够一个 1500。
- **ratio 小了就敢多收**：降到 0.098 时只预留 784，剩 7408，够 4 个。

同一个例子，全部请求都带 `ignore_eos` 时，一个也收不进来：

1. 11 个请求一起往下写，在跑的 10 个先写完，各还要 800 + 1 个位置；
2. 到那一刻，新请求也写了 801 个，再加上它的输入 500 个：11 × 801 + 500 = 9311；
3. 9311 超过 8192，放不下，新请求继续等。

压测脚本常开 `ignore_eos`，线上请求一般不开。同样的负载，压测里 SGLang 的并发会比线上低，拿压测结果推线上时要注意。

`new_token_ratio` 会自己变（`scheduler_components/new_token_ratio_tracker.py`）：

1. **起点**：0.7 × `schedule_conservativeness`（默认 1）。嫌它太松或太紧，就调这个参数。开了 DP attention 时，SGLang 会自动再乘 0.3，起点变成 0.21。
2. **没有撤回，就慢慢放松**：每跑一轮 decode 降一点，600 轮降到下限，即起点的 0.14 倍，0.098。
3. **发生撤回，就重新估计**：按留下的请求实际写了多少来算，`(已生成的总数 + 20 × 请求数) ÷ max_new_tokens 的总数`。

#### 2.4 排队的请求谁先走

由 `schedule_policy` 决定（`managers/schedule_policies/`），默认 `fcfs`：

| 类别 | 策略 | 怎样排 |
|---|---|---|
| 先来先走 | `fcfs`（默认） | 按到达顺序 |
| 看前缀 | `lpm` | 命中长的先走 |
| ^^ | `dfs-weight` | 按基数树的 DFS 顺序，让共享前缀的请求相邻 |
| ^^ | `shortest-prefill-first`、`hrrn`、`uniboost` | 扣掉命中后还要算多少，再和等待时间等一起排 |
| 不看前缀 | `lof` | 输出长的先走（longest output first） |
| ^^ | `random`、`routing-key` | 随机；按路由键 |

Table: SGLang 的排队策略

优先级不在这个选项里，用 `--enable-priority-scheduling` 单独打开，可以和上面的策略一起用。

**看前缀为什么划算**：命中长的 prefill 更短；它留下的树节点，又能被后面的请求继续命中。**代价**是每轮都要拿排队的请求去树上匹配，所以等待队列超过 128 个请求时，`lpm` 不再给整条队列排序：

- **有可能挤掉长前缀时，只排队首 64 个**。SGLang 每 32 轮估一次：如果队首 64 个里有请求共用一段长前缀（4096 个 token 以上），而夹在它们中间的其他请求多到会把这段前缀挤出 KV 池，就把这 64 个取出来按命中长度排，后面的保持到达顺序。
- **其他情况退回 `fcfs`**。开了 HiCache，或者用了 SWA、Mamba 这类缓存时，也是直接退回。
- **同时开了优先级时**，按优先级排，只匹配前 128 个请求的前缀。

第一种情况画出来是这样：

![200 个请求排队时，lpm 只把队首 64 个按命中长度重排，后面 136 个保持到达顺序](/img/in-post/vllm-vs-sglang-bounded-lpm.svg)

`q2`、`q5`、`q64` 共用一段 5000 个 token 的前缀，原来被别的请求隔开。排好以后三个连着走，这段前缀只算一次，也不会在中间被挤出去。

### 3. 抢占 vs 撤回

decode 到一半，KV 不够了，两边都让一部分请求退出来，回 waiting 以后重算。抢占与撤回有什么不同？[^q3]

| | vLLM：抢占 | SGLang：撤回（`retract_decode()`，`managers/schedule_batch.py`） |
|---|---|---|
| 什么时候发现 | `schedule()` 给某个 running 请求分 block，分不到 | 组 decode batch 之前，先检查整批够不够 |
| 一次退几个 | 弹一个，再试，不够再弹 | 按策略排好序，一次退到够用为止 |
| 先退谁 | `running` 尾部，即最晚进来的；优先级模式下是优先级最低的 | 默认先退输出短、输入长的；`--retraction-policy priority` 先退优先级低的 |
| 会不会影响后面收请求 | 不会，下一步仍只看输入放不放得下 | 会，`new_token_ratio` 按实际情况重新估计 |

Table: 抢占与撤回

用同一批请求看两边各退掉谁：

![12 个请求占满 KV 池：vLLM 弹出最晚来的 r12，SGLang 撤回输入最长、生成最少的 r11，并把 ratio 重新估计成 0.60](/img/in-post/vllm-vs-sglang-preempt-vs-retract.svg)

表里最后一行差得最多。撤回说明刚才估得太乐观，SGLang 把这个信息用到下一次收请求上：ratio 通常随之升高，多预留，少收几个。

被退出的请求都要重算，但不一定从零开始：前缀如果还在 KV cache 里（vLLM 的哈希表、SGLang 的基数树），照样能命中。

### 4. 两种 CPU / GPU 重叠

#### 4.1 要解决什么：上一轮的 token 还没回来，怎样排下一轮

GPU 跑这一轮时，CPU 如果干等，跑完以后 GPU 又要等 CPU 排下一轮（[《GPU 执行（上）》第三章第 2 节](/gpu-execution-kernels-and-graphs.html#2-一步之内的时序cpu-与-gpu-在哪里等谁)）。两边的办法都是**提前排**：GPU 跑第 N 轮时，CPU 就把第 N+1 轮排好。

难点是第 N+1 轮的输入正是第 N 轮采样出来的 token，而它还没算出来。两边的办法也一样：

- **排的时候不需要知道是哪个 token**。调度只要知道「多了一个 token」，就能算出要几个 KV 位置。
- **真正的 token 留在 GPU 上**。采样后写进一块 GPU 缓冲，下一轮 forward 开始前，从缓冲里直接取，不经过 CPU。

#### 4.2 两边各怎么做

| | vLLM：`async_scheduling` | SGLang：overlap scheduler |
|---|---|---|
| 代码 | `v1/core/sched/async_scheduler.py` | `Scheduler.event_loop_overlap()`、`managers/overlap_utils.py` |
| 调度时怎样占位 | 给请求的 `num_output_placeholders` 加 1，结果回来再减掉 | 下一轮 batch 的 `input_ids` 留成 `None` |
| token 写到哪 | worker 的 `last_sampled_tokens`，下标是请求的 slot | `FutureMap` 的 `output_tokens_buf`，下标是 `req_pool_idx` |
| 下一轮怎样取 | 按 slot 取出，拼进 `input_ids` | `resolve_forward_inputs()` 取 `output_tokens_buf[batch.req_pool_indices]` |
| 在途的轮次记在哪 | EngineCore 的 `batch_queue`，`async_scheduling_depth` 默认 2，最多两步同时在途 | `inflight_steps` 队列：GPU 跑第 N 轮时，CPU 处理第 N−1 轮的结果、准备第 N+1 轮 |
| 默认 | 无冲突时开 | 开，`--disable-overlap-schedule` 关闭 |

Table: 两种 CPU / GPU 重叠

slot 和 `req_pool_idx` 都是请求固定的编号，两轮之间不变，所以写进去、取出来用同一个下标。剩下的差别只有一处：调度和 forward 是否在同一个进程。

{% include anim.html name="vllm-vs-sglang-overlap-steps" title="SGLang overlap scheduler 与 vLLM 异步调度把上一轮 token 交给下一轮的逐步演示（缩小为 2 个请求、3 轮）" %}

> [!NOTE] vLLM 什么时候会自动关掉
>
> `async_scheduling` 默认是 `None`，由 `config/vllm.py` 决定。三种情况关闭：pooling 模型；executor 不支持；ROCm 上 DeepEP high-throughput 与 DBO 同开。其余都开启。

### 5. 旋钮对照，以及 batch 有没有阶段

| 旋钮 | vLLM | SGLang |
|---|---|---|
| 每轮 token 上限 | `max_num_batched_tokens`（16384 / 8192 / 2048 按硬件） | `max_prefill_tokens`（16384）+ `chunked_prefill_size`（2048 ~ 16384 按硬件） |
| 并发请求上限 | `max_num_seqs`（1024 / 256） | `max_running_requests`（按 KV 池大小推导） |
| 队列策略 | `fcfs`、`priority`；`cache_aware_admission_window` 让命中的先进（默认 0，关） | `fcfs`（默认）、`lpm`、`dfs-weight`、`shortest-prefill-first`、`hrrn`、`uniboost`、`lof`、`random`、`routing-key`；优先级是单独的开关 |
| prefill / decode 混批 | 天然混批（同一预算） | `enable_mixed_chunk`（默认关） |
| 隔几轮才算 prefill | `prefill_schedule_interval`（默认 1，每步都算） | `prefill_decode_interval`（默认关，个别模型配置例外） |
| 收新请求的条件 | 整段输入放得下（`scheduler_reserve_full_isl`，默认开）；`watermark` 可以再留一点空 block（默认 0） | 输入加未来的输出放得下，松紧由 `schedule_conservativeness` 调 |
| 显存不够 | 抢占（重算） | 撤回（重算） |
| CPU / GPU 重叠 | `async_scheduling`（无冲突时默认开） | overlap scheduler（默认开） |
| 异步调度的占位 | 调度器记占位个数，worker 按 slot 取 `last_sampled_tokens` | `input_ids` 留空，forward 入口取 `output_tokens_buf[req_pool_indices]` |

Table: 调度旋钮对照

两边都叫 continuous batching，为什么说 vLLM 没有 prefill / decode 阶段而 SGLang 有？[^q4]看一轮 batch 带不带「模式」：

- **vLLM 不带**。每个请求只有「推进多少 token」这一个属性，prefill 的一段与 decode 的 1 个 token 在同一个预算里相加。好处是预算模型简单，TTFT 与 TPOT 的权衡主要靠一个旋钮。
- **SGLang 带**。`forward_mode` 取 `EXTEND` 或 `DECODE`，两种 batch 走不同的 attention 路径与 CUDA Graph 配置，混批要显式打开。好处是 prefill 与 decode 可以各选最优的 kernel 与 graph 策略，代价是多一组开关。

这不是谁更先进，是同一个权衡的两种取法。

## 五、KV Cache：block hash 表 vs 基数树

### 1. vLLM：block、哈希链、引用计数

[《KV Cache》](/kv-cache-memory-core.html)与[《vLLM 整体架构》](/vllm-architecture-overview.html#3-核心数据对象四个域两个-id)讲过这个结构，这里只列对照要用的五点：

- **物理单位是 block**：`KVCacheBlock`，默认 64 个 token（`CacheConfig.DEFAULT_BLOCK_SIZE`），每层的 KV tensor 形如 `[num_blocks, block_size, …]`。
- **请求持 block table**（`v1/worker/gpu/block_table.py`），`GPUModelRunner` 把它写成张量交给 attention kernel。
- **复用靠哈希表**：`BlockPool.cached_block_hash_to_block`（`v1/core/block_pool.py`），哈希 → block。哈希是一条链，`hash_block_tokens(parent_hash, tokens, extra_keys)`（默认 `sha256`）。同样的 token 接在不同前缀后面，哈希就不同，所以一个 block 只能被同一前缀链上的请求命中。
- **分配时就登记**：`allocate_slots()` 给请求分到 block 之后，能写满的 block**当场**登记进哈希表，不等 forward 跑完。所以同一步里排在后面的请求，能命中前面请求刚分到的 block。
- **命中与释放**：`KVCacheManager.get_computed_blocks()` 逐个 block 查哈希表，命中的 block `ref_cnt += 1`。请求结束时 `free()` 减 1，归零的 block 进空闲队列**尾部**并保留哈希，驱逐时从队列头取，这就是 LRU。

> [!NOTE] 还没算完就登记，读到的 KV 对吗
>
> 对。两个请求在同一步里，forward 逐层进行：在每一层，前面请求的 KV 先写好，后面请求的 attention 才去读。

### 2. SGLang：token 槽、`req_to_token` 矩阵、基数树

#### 2.1 三个对象：槽、每请求一行、一棵树

SGLang 把同一件事拆成三个对象（`mem_cache/`）：

- **`TokenToKVPool`：KV 真正存放的地方**（`memory_pool.py`）。每层的 KV buffer 形如 `[pool_size, head_num, head_dim]`，以 **token 槽**为物理单位，一个槽放一个 token。
- **`ReqToTokenPool`：一个请求占了哪些槽**。它是一张 `int32` 矩阵 `req_to_token`，一个在役请求占一行，第 j 列是第 j 个 token 的槽号。作用和 vLLM 的 block table 一样，只是按 token 记，不按 block 记。
- **`UnifiedRadixCache`：哪些前缀可以复用**（`unified_radix_cache.py`）。它是一棵基数树，节点的 `key` 是一段 token，`value` 是这段 token 的槽号，`lock_ref` 是有几个在役请求正在用它。

前两个对象怎样配合，拿同一个请求第 130 个位置的 KV 来看：

![同一个请求第 130 个位置的 KV，两边怎样找到：vLLM 查 block table 第 2 格再加偏移，SGLang 查 req_to_token 第 130 列](/img/in-post/vllm-vs-sglang-locate-kv.svg)

**说明**：

- **vLLM 分两步**：130 // 64 = 2，block table 第 2 格是 block 3；130 % 64 = 2，block 内偏移 2；物理位置 3 × 64 + 2 = 194。
- **SGLang 一步**：第 130 列直接写着槽号 7731。
- **表的大小差 64 倍**：20000 个 token，block table 要 313 格，`req_to_token` 的一行要用 20000 格。
- **粒度由此而来**：SGLang 的槽可以一个一个地共用，所以前缀能停在任意一个 token 上；vLLM 的 block 要整个 block 共用。

> [!NOTE] 三个对象的变体
>
> - **`TokenToKVPool` 按模型分**：`MHATokenToKVPool`、`MLATokenToKVPool` 等。
> - **槽号由 allocator 发**（`allocator/`）：`page_size` 为 1 时是 `TokenToKVPoolAllocator`，> 1 时是 `PagedTokenToKVPoolAllocator`，滑动窗口模型用 `SWATokenToKVPoolAllocator`。
> - **树节点上还有别的字段**：`key` 是 `RadixKey`，可以带 `extra_key` 与 `cache_salt`；另有 `last_access_time`、`hit_count`、`priority`，供驱逐策略用。显存、host 内存和外部存储的 KV 都记在同一棵树上。
> - **树的核心默认用 Rust 实现**（`rust/sglang-radix-tree/`），负责匹配、切分、驱逐。`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python` 可以换回 Python 版，两份逻辑相同。

#### 2.2 一个请求的路径：匹配、上锁、分配、插入、释放、驱逐

1. **匹配**：请求进入 waiting 时，`Req.init_next_round_input()` 调 `match_prefix()`，从根沿 `children` 往下走。节点只匹配到一半，就由 `_split_node` 切开。命中的长度记在 `prefix_len`。
2. **上锁**：`PrefillAdder` 收下请求时锁住命中的节点，从它一路到根的 `lock_ref` 都加 1，防止被驱逐。
3. **分配**：`ScheduleBatch.prepare_for_extend()` 只为 `prefix_len` 之后的 token 要新槽，写进 `req_to_token`。
4. **插入**：prefill 跑完、请求还要 decode 时，`checkpoint_kv_cache()` 先把已算的部分插进树，锁挪到新节点。后到的请求不必等它结束就能命中。
5. **释放**：请求结束时，`release_kv_cache()` 把输入和输出的 token 按页对齐后插进树，与已有节点重叠的部分释放重复的槽，再解锁。
6. **驱逐**：只看 `lock_ref == 0` 的叶子，从叶子往根剥。谁先走由 `--radix-eviction-policy` 决定，默认 `lru`，另有 `lfu`、`slru`、`priority`、`tlru`、`joint_lru`、`state_cost`。

{% include anim.html name="vllm-vs-sglang-radix-steps" title="SGLang 的槽、req_to_token 与基数树随三个请求变化的逐步演示（缩小为 page_size = 1、12 个槽）" %}

#### 2.3 两种结构并排看

上半段是「哪些 KV 可以复用」，下半段是「这个请求的 KV 在哪」：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两种 KV 索引结构：vLLM 以 block 为单位、哈希链定位、请求持 block table；SGLang 以 token 槽为单位、基数树定位、请求在 req_to_token 矩阵里占一行
flowchart LR
    subgraph VL["vLLM"]
        direction TB
        VH["<b>cached_block_hash_to_block</b><br/>hash(parent, tokens, extra) → KVCacheBlock"] --> VB["<b>KVCacheBlock（64 token）</b><br/>• ref_cnt<br/>• block_hash"]
        VB --> VT["<b>请求的 block table</b><br/>[blk 7, blk 21, blk 3, …]"]
        VT --> VK["<b>KV tensor</b><br/>[num_blocks, 64, …]"]
    end
    subgraph SG["SGLang"]
        direction TB
        SR["<b>UnifiedRadixCache</b><br/>节点（key=token 段, value=槽号, lock_ref）"] --> SP["命中的槽号，长度 prefix_len"]
        SP --> ST["<b>req_to_token[req_pool_idx]</b><br/>[槽 1042, 槽 7, 槽 7731, …]"]
        ST --> SK["<b>KV buffer</b><br/>[pool_size, heads, dim]"]
    end
```

### 3. 差异的后果

#### 3.1 逐项对照

| | vLLM | SGLang |
|---|---|---|
| 物理单位 | block（默认 64 token） | token 槽（`page_size` 默认 1） |
| 复用索引 | 哈希表：哈希链 → block | 基数树：token 段 → 槽号 |
| 命中粒度 | 整个 block；部分 block 需 `cache_partial_block` 一类扩展 | 任意长度（`page_size` > 1 时页对齐） |
| 命中查找 | 每个 block 一次哈希与查表 | 从根逐节点比对，可能切分节点 |
| 在役保护 | `ref_cnt` | `lock_ref` |
| 驱逐 | 空闲队列头（LRU） | 无锁叶子，默认 LRU，另有 LFU、SLRU 等 6 种 |
| 调度器能看到什么 | 命中的 block 数 | 命中长度和树的形状（`lpm` / `dfs-weight`） |
| 同时到达的新请求互相复用 | 能，同一步就命中（block 在分配时登记） | 默认 `fcfs` 不能；`lpm` 等看前缀的策略会互相比对，前 32 个 token 相同的只先跑一个，其余延后一轮 |
| 多级缓存 | `KVConnector`：自带 CPU 卸载与分层存储，另可接 LMCache、Mooncake 等 | 同一棵树记 host 内存（L2）和外部存储（L3），`mem_cache/storage/` 有 file、Mooncake、HF3FS、NIXL、AIBrix 等 |

Table: KV 管理对照

#### 3.2 同一段前缀，各命中多少

r1 是 1000 个 token 的前缀，r2 是同样的前缀加 5 个 token：

![同一段 1000 token 的前缀，两边各命中多少：r2 后到时 vLLM 命中 960 个、SGLang 命中 1000 个；同时到达时 vLLM 同一步就命中，SGLang 要选 lpm 才行](/img/in-post/vllm-vs-sglang-prefix-hit.svg)

**说明**：

- **r2 后到**：vLLM 只认整个 block，`⌊1000 / 64⌋ = 15` 个 block，命中 960 个，剩下 45 个要重算。SGLang 命中整段 1000 个，只算 5 个。block 越大，尾巴上重算的越多，最多差一个 block 减一个 token，也就是 63 个。
- **两个同时到达**：vLLM 给 r1 分 block 时就登记好了，r2 在同一步里就能查到，两个请求一起跑，共算 1045 个。SGLang 默认的 `fcfs` 不看排队请求之间的前缀，两份各算一遍，共 2005 个。换成 `lpm`，它发现 r2 和 r1 开头相同，让 r2 晚一轮，共算 1005 个，代价是 r2 的首 token 晚一轮出来。

所以基数树粒度更细，不等于任何时候命中都更多：请求一起涌进来时，还要看调度策略有没有打开。

#### 3.3 各自的代价

block hash 与基数树，谁的前缀命中更「强」？代价是什么？[^q5]

| | block hash 表（vLLM） | 基数树（SGLang） |
|---|---|---|
| 强在哪 | 结构简单，查找是 O(block 数) 的哈希；block 带着哈希，可以直接发给另一个进程或机器 | 命中可以停在任意长度；命中长度和树的形状都能用来排序 |
| 代价 | 命中按 block 取整，每个请求最多多算 63 个 token | 匹配、切分、上锁、驱逐都在树上走，前缀越多树越大，而且每个 TP rank 各维护一份（第三章） |

Table: block hash 表与基数树的强项和代价

**树的代价在 CPU 上**，SGLang 把树的核心换成 Rust，就是为了压低这份开销。

**block 的强项在「出了显存以后」**。[《PD 分离》](/prefill-decode-disaggregation.html)和[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)讲的做法，都建立在「block + 哈希」这个可以序列化的单位上。SGLang 要把 KV 放到显存之外时，节点上也得额外记 host 侧的槽号（`host_value`）和逐页的哈希（`hash_value`），相当于在树上再长出一套 block hash。

## 六、GPU 执行

两边的 GPU 侧结构相似：

- 一个 model runner 把 batch 翻译成张量、调用模型、采样；
- 模型由一层层 attention / MoE / linear 组成，attention 的 kernel 由可替换的 backend 提供；
- decode 用 CUDA Graph 消除 launch 开销。

差别在三处：runner 在哪个进程，backend 怎样选，CUDA Graph 怎样配。

### 1. runner 与 worker 的位置

- **vLLM 的 `GPUModelRunner`**（`v1/worker/gpu/model_runner.py`）在 worker 进程里。每个请求在 `RequestState` 里占一个 slot，每步只更新变化的部分（[《GPU 执行（上）》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)）。
- **SGLang 的 `ModelRunner`** 在调度进程里，由 `TpModelWorker.forward_batch_generation()` 调用，`ScheduleBatch` 直接转成 `ForwardBatch`。

SGLang 的调度和 forward 在同一个进程，要避免互相挡住：`Scheduler.run_batch()` 在 `forward_stream` 上发起 forward，结果拷回 CPU 走单独的 `copy_stream`，不挡下一轮 forward。

### 2. attention backend 怎么选

**vLLM：`Platform` 选一个，prefill 和 decode 共用。**

backend 在 `v1/attention/backends/`，有 FlashAttention、FlashInfer、Triton、FlexAttention、ROCm 的 AITER、CPU，MLA 另有一组。`Platform` 按硬件、dtype、模型特性选一个（[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)）。prefill 与 decode 的区别在 backend **内部**处理，例如 MLA backend 里就有两条路径。

**SGLang：按显卡型号选，prefill 和 decode 可以各选一个。**

backend 在 `layers/attention/`，默认值由 `get_default_attn_backend()`（`arg_groups/model_override_base.py`）定：

| 显卡 | MHA 模型（Llama、Qwen 等） | MLA 模型（DeepSeek 等） |
|---|---|---|
| Hopper（H100 / H200） | `fa3` | `fa3` |
| SM100（B200） | `trtllm_mha`；没有对应 kernel 时用 `fa4` 或 `triton` | `flashinfer` |
| ROCm | `aiter` | KV head 数是 16 或 128 时用 `aiter`，其余 `triton` |
| 其余 | `flashinfer` 或 `triton` | `triton` |

Table: SGLang 默认的 attention backend

要分开选，用 `--prefill-attention-backend` 与 `--decode-attention-backend`。

### 3. CUDA Graph 的配置方式

#### 3.1 vLLM：一套配置，按 batch 的形态选图

`CompilationConfig` 默认 `cudagraph_mode = FULL_AND_PIECEWISE`（[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)）：

- **纯 decode 的 batch**：整个 forward 录成一张图。
- **其它形态**：用 `torch.compile` 切成分段图，把 attention 留在图外。

#### 3.2 SGLang：prefill 和 decode 各一组配置

`cuda_graph_config` 分 `decode` 与 `prefill` 两组，各有 `max_bs`、`bs` 列表和 backend（`model_executor/runner_backend/`）。backend 有三种取值：

| 取值 | 意思 |
|---|---|
| `full` | 整个 forward 录成一张图 |
| `breakable` | 一张图可以在某些算子处断开，断开处按普通方式执行；CUDA 上 prefill 默认用它 |
| `disabled` | 不用图 |

Table: SGLang 的 CUDA Graph backend

`torch.compile` 在 SGLang 是可选项（`--enable-torch-compile`），不是 CUDA Graph 的前提。

> [!NOTE] SGLang 怎样由显存推出这些数
>
> decode 的 `max_bs` 按显存自动定：< 20 GB 为 8；< 60 GB 为 160（TP < 4 时 128）；< 160 GB 为 512（TP < 4 时 256）；其余 512。
>
> 然后用 `chunked_prefill_size` 估算激活要占多少，用 `max_bs` 估算图缓冲要占多少，从总显存里扣掉，剩下的比例就是 `mem_fraction_static`。

#### 3.3 逐项对照，以及为什么一边分开、一边不分

| | vLLM | SGLang |
|---|---|---|
| runner 所在进程 | Worker 进程 | Scheduler 进程 |
| 跨步状态 | `RequestState` 每个请求一个 slot，增量更新 | `ScheduleBatch` 持久化（`running_batch`）、`req_to_token` 按请求行更新 |
| attention backend | `Platform` 选一个，prefill / decode 在 backend 内分路 | 启动参数解析时按显卡型号选；prefill / decode 可分别指定 |
| CUDA Graph | `FULL_AND_PIECEWISE`，依赖 `torch.compile` 分段 | decode / prefill 分别配置，`full` / `breakable` / `disabled` |
| 显存预算 | `gpu_memory_utilization` 不设时：CUDA / ROCm 上通常取 1.0，录完 CUDA Graph 再按实际剩余显存定 KV 池大小；不能这样做时取 0.92，先 profile 再定 block 数 | `mem_fraction_static` 由 `chunked_prefill_size` 与 graph `max_bs` 反推，再定 KV 池大小 |
| 采样 backend | 内置 sampler（FlashInfer 可选用于部分算子） | `sampling_backend`：有 FlashInfer 时默认 `flashinfer`，否则 `pytorch` |

Table: GPU 执行层对照

为什么 SGLang 把 prefill / decode 的 backend 选择暴露出来，而 vLLM 不这么分？[^q6]原因在第四章：

- **SGLang 的 batch 本来就分两种**，`EXTEND` 与 `DECODE` 各走各的 kernel 与 graph 配置，自然可以分别指定。
- **vLLM 的一个 batch 里两种都有**，只能选一个 backend，由它在内部按每个请求的形态分路。

拿 3 个正在 decode 的请求，加一个 100 token 的新请求来看：

![r1、r2、r3 在 decode，来了 100 个 token 的 r4，接下来两轮两边各组成什么 batch、用哪张图、哪个 backend](/img/in-post/vllm-vs-sglang-same-step-batches.svg)

**说明**：

- **vLLM 的第 1 步**里有 103 个 token，含 prefill，用分段图；第 2 步是纯 decode，换成整图。选哪张图，看这个 batch 里有什么。
- **SGLang 的两轮**在组 batch 时就分开了，各查自己那组配置。代价是第 1 轮里 r1、r2、r3 停了一轮。

「有没有阶段」这一个选择，在调度层出现一次，在执行层又出现一次。

## 七、多卡

### 1. 共同点

TP / PP / EP / DP 四种并行两边都有，原理也相同（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)讲 vLLM 的实现）：

- **TP**：切权重，每层 all-reduce。
- **PP**：切层，微批流水。SGLang 由 `scheduler_pp_mixin.py` 的 `event_loop_pp` 提供。
- **EP**：把 MoE 专家分散到不同卡，用 all-to-all 把 token 送到专家所在的卡。
- **DP**：复制整个引擎，各自调度。SGLang 由 `DataParallelController` 分发请求。

### 2. 分叉：DeepSeek 带来的那一组

#### 2.1 大规模 MoE 要的四样东西，两边都有

DeepSeek-V3 / R1 这种「MLA + 数百专家 + 几十张卡」的部署，让两边各长出一组专用机制，名字不同、思路相近：

| 机制 | 解决什么 | vLLM | SGLang |
|---|---|---|---|
| **attention 按 DP 复制** | MLA 的 KV 很小，复制比切分划算；FFN / MoE 仍由所有卡一起分担 | DP + EP 组合：`data_parallel_size` + `enable_expert_parallel` | `--attn-dp-size N`（`layers/dp_attention.py`） |
| **专家负载均衡** | 热门专家让卡之间忙闲不均 | `ParallelConfig.enable_eplb` + `EPLBConfig` | `eplb/` |
| **两个微批重叠** | 一个微批通信时，另一个在算 | DBO（`ParallelConfig.enable_dbo`，`dbo_decode_token_threshold` 默认 32） | TBO（`--enable-two-batch-overlap`，`batch_overlap/two_batch_overlap.py`），另有 SBO（`enable_single_batch_overlap`） |
| **all-to-all 的实现** | 把 token 送到专家所在的卡 | `all2all_backend`：DeepEP、<span class="inline-tip" data-tip="Modular RDMA Interface：AMD 的 MoE 通信库">MoRI</span>、FlashInfer NVLink one-sided 等 | `moe_a2a_backend`：`deepep`、`deepep_v2`、`mori`、`flashinfer_nvlink_one_sided`、`mooncake`、`nixl`、`megamoe` 等 |

Table: 大规模 MoE 部署的专用机制

其余两项也列在这里：

| | vLLM | SGLang |
|---|---|---|
| DP 请求分发 | API Server 侧 + DP coordinator | `DataParallelController` 进程（`round_robin` / `total_requests` / `total_tokens`） |
| 上下文并行 | 有（`decode_context_parallel_size` 等） | `attn_cp_size` |

Table: DP 分发与上下文并行

四样里，后三样只是名字和清单不同，第一样的做法差得最多。

#### 2.2 attention 的 DP：多起几份，还是再划分

同样是 8 张卡、4 个 attention 组，两边怎样摆：

![8 张卡、4 个 attention 组：vLLM 起 4 个 EngineCore，每个带 2 张卡；SGLang 在一个 tp_size = 8 的 TP 组里再分 4 组，每张卡一份 Scheduler](/img/in-post/vllm-vs-sglang-attn-dp.svg)

SGLang 的 attention DP 为什么受 `tp_size` 限制，而 vLLM 的两个数互相独立？[^q7]

**1、vLLM 是多起几份：每个 DP rank 一个独立的 EngineCore。**

每个 EngineCore 带自己的 TP 组，DP 组之间只在 MoE 层的 all-to-all 处相遇。所以 `data_parallel_size` 与 `tensor_parallel_size` 是独立的两个数，相乘得到总卡数，图里是 `4 × 2 = 8`。

**2、SGLang 是再划分：把同一组 TP rank 拆开用。**

它没有多起几份引擎。attention 层按组算，FFN 层 8 张卡一起算：FFN 的输入先在 TP 组内 gather，算完再 scatter 回各自的 attention 组。

每组几张卡由除法得到，所以 `tp_size` 必须能被整除：`attn_tp_size = tp_size / attn_dp_size / attn_cp_size`，图里是 `8 / 4 / 1 = 2`。

每个 rank 本来就有一份 Scheduler（第三章）。分组以后，同组的几份做相同决策，不同组各排各的请求，不需要新的进程结构。

> [!NOTE] 每组 1 张卡不是要求
>
> 很多 DeepSeek 部署把 `attn_dp_size` 设成和 `tp_size` 相等，每组正好 1 张卡。这是常见取法，不是限制，图里每组就是 2 张。

## 八、PD 分离与多级缓存

### 1. vLLM：一个抽象、多个实现

[《PD 分离》](/prefill-decode-disaggregation.html)讲过，vLLM 的 PD 分离不是一个独立模块，而是一个 `KVConnector` 抽象，加上 Scheduler 与 ModelRunner 里调用它的地方：

- **抽象**：`distributed/kv_transfer/kv_connector/v1/base.py`，方法有 `register_kv_caches`、`start_load_kv`、`save_kv_layer`、`get_finished`、`build_connector_meta` 等。
- **实现**：在同一目录，有 `nixl/`、`lmcache_connector.py`、`mooncake/`、`moriio/`、`mooncake_store/`、`hf3fs/`，做 CPU 卸载与分层存储的 `offloading_connector.py`，以及把几个叠加起来的 `multi_connector.py`。
- **实例**：P 与 D 各是一个普通的 vLLM 实例。请求先给谁、D 满了 P 还收不收，由**外部的 proxy / 编排层**决定，仓库只提供示例 proxy。

### 2. SGLang：两套队列、一个 bootstrap、一个原生网关

SGLang 把 PD 分离做成了 `disaggregation/` 下的完整模块，`--disaggregation-mode prefill | decode` 决定一个实例扮演哪一边。

#### 2.1 P、D 两侧各多了两级队列

同一个请求会同时发给 P 和 D，两边各走各的队列：

| 侧 | 顺序 | 队列 | 在这里做什么 |
|---|---:|---|---|
| **P**（`prefill.py`） | 1 | **Bootstrap Queue** | 为请求建一个 sender，和 D 握手，等 D 预分配好 KV |
| ^^ | 2 | **Waiting Queue** | 由 `PrefillAdder` 正常准入，然后 forward |
| ^^ | 3 | **Transfer Queue** | 轮询，等 KV 传完 |
| **D**（`decode.py`） | 1 | **PreallocQueue** | 建 receiver，握手，有空间就预分配 KV |
| ^^ | 2 | **TransferQueue** | 轮询，等 KV 到达 |
| ^^ | 3 | **WaitingQueue** | 组成 `PrebuiltExtendBatch`：跳过 prefill forward，只填元数据；再并入 `running_batch` 开始 decode |

Table: SGLang 在 P、D 两侧的队列

用[《PD 分离》](/prefill-decode-disaggregation.html)里 2050 token 的请求，把两侧放在同一条时间轴上：

![early 策略下，一个 2050 token 的请求每一刻在 P、D 的哪条队列，两边各占多少 KV](/img/in-post/vllm-vs-sglang-pd-queues-timeline.svg)

下图是两套系统的边界，左边 vLLM 的队列还是原来那一套，配对在外面：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两套 PD 分离的边界：vLLM 以 KVConnector 钩子接入 Scheduler 与 ModelRunner、路由交给外部 proxy；SGLang 在 P、D 两侧各加两级队列，网关原生配对
flowchart LR
    subgraph VL["vLLM"]
        direction LR
        VP["<b>外部 proxy</b><br/>示例脚本 / 第三方项目"] --> VPP["<b>P 实例</b><br/>• Scheduler + KVConnector<br/>• save_kv_layer<br/>• get_finished"]
        VP --> VDD["<b>D 实例</b><br/>• Scheduler + KVConnector<br/>• start_load_kv<br/>• 匹配 ≠ 就绪"]
        VPP -.->|"NIXL / Mooncake / LMCache"| VDD
    end
    subgraph SG["SGLang"]
        direction LR
        SGW["<b>sgl-router（Rust）</b><br/>bootstrap_room 配对"] --> SPP["P 实例：Bootstrap Queue → Waiting → Transfer Queue"]
        SGW --> SDD["D 实例：PreallocQueue → TransferQueue → PrebuiltExtendBatch → running"]
        SPP -.->|"Mooncake / NIXL / Mori"| SDD
    end
```

#### 2.2 谁来配对，用什么传

- **配对**：同一仓库里的 `sgl-router`（Rust）分别为 P 和 D 选实例，把请求同时发给两边，请求里带一个 `bootstrap_room`，两边靠它认出是同一个请求。
- **握手**：经由一个 bootstrap server（`disaggregation/base/` 与 `common/`）。
- **传输**：KV 由 P 直接传给 D。`--disaggregation-transfer-backend` 可选 `mooncake`（默认）、`mooncake_tcp`、`nixl`、`mori`、`ascend`。

> [!NOTE] sgl-router 怎样知道谁是 P、谁是 D
>
> 用静态地址时，由实例自己上报；在 Kubernetes 上，用 `--prefill-selector` / `--decode-selector` 选。
>
> 它按引擎上报的负载与 KV 事件挑实例，也负责重试和熔断。P 有多个 DP rank 时，`DataParallelController` 的 `follow_bootstrap_room` 策略按 `bootstrap_room` 决定落到哪一个。

#### 2.3 D 满了，请求停在哪

两套 PD 分离，谁承担「D 满了 P 收不收」的决定？[^q8]D 的 KV 池满了，这时来一个新请求：

![D 的 KV 池满了，新请求停在哪一步、P 的显存占不占：vLLM 的 NIXL pull、SGLang 的 early 与 prefill_complete 三种情形](/img/in-post/vllm-vs-sglang-pd-decode-full.svg)

**说明**：

- **vLLM 留给外部**。P 只知道自己的 KV 有没有被读走，D 只知道自己收没收到。P 照样算，算完的 KV 留在 P 上，等 D 有了空 block 来读（D 排队时定期发心跳，P 就不会提前回收）。要在 D 满时不再放新请求进来，得由 proxy 看两边的指标决定，这是[《PD 分离》第五章](/prefill-decode-disaggregation.html#五系统如何协同从单请求正确到集群高效)对外部系统的要求。
- **SGLang 默认内置在 P、D 之间**。请求必须先等 D **预分配到 KV**，才能离开 Bootstrap Queue。所以 D 满了，请求停在 P 的最前面，不占 P 的 KV 池。
- **`prefill_complete` 把顺序反过来**：P 先算，算完 D 再分配。这时和 vLLM 一样，KV 留在 P 上等。

后两种由 `--disaggregation-decode-allocation-policy` 选，P、D 两边要设成一样：

| 取值 | 谁先 | 好处 | 代价 |
|---|---|---|---|
| `early`（默认） | D 先分配，P 再算 | 不会让 P 白算、白占显存 | P 计算期间，D 的那份显存空等着 |
| `prefill_complete` | P 先算，D 再分配 | D 的显存不用空等 | D 满时，KV 压在 P 上 |

Table: D 侧什么时候分配 KV

差别回到两边的定位：vLLM 做被编排的执行层，SGLang 把编排的一部分收进来。

#### 2.4 PD 分离逐项对照

| | vLLM | SGLang |
|---|---|---|
| PD 分离的形态 | `KVConnector` 钩子 + 普通实例 | `disaggregation/` 模块 + `--disaggregation-mode` |
| P / D 配对与路由 | 引擎之外的 proxy 或 vLLM Router | `sgl-router` 原生，`bootstrap_room` |
| D 侧"匹配 ≠ 就绪"的处理 | Scheduler 中 `WAITING_FOR_REMOTE_KVS` 状态（[《PD 分离》](/prefill-decode-disaggregation.html)） | `PreallocQueue` → `TransferQueue` 两级队列 |
| 传输实现 | NIXL、Mooncake、LMCache、MoRI IO 等 connector | Mooncake（默认）、NIXL、Mori、Ascend |

Table: PD 分离对照

### 3. 多级缓存

两边都自带多级缓存，差别在挂的位置（细节见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)）：

| | vLLM | SGLang |
|---|---|---|
| 挂在哪 | `KVConnector` 上，和 PD 分离是同一个抽象 | 基数树上，`--enable-hierarchical-cache` 打开 |
| CPU 内存 | `offloading_connector.py` 把 block 卸到 CPU | L2：`UnifiedRadixCache` 的节点多记一份 host 内存的槽号 |
| 再往外 | `v1/kv_offload/tiering/` 接文件系统、对象存储等；LMCache、Mooncake、HF3FS 等第三方实现也从 connector 接入 | L3：`mem_cache/storage/` 下的 `file`、`mooncake_store`、`hf3fs`、`nixl`、`aibrix_kvcache`、`eic` 等 |

Table: 多级缓存挂在哪里

能力差不多，数据结构不同。一段 192 个 token 的前缀，后 128 个已经被挤出显存、CPU 里还有副本，取回时两边各改这些字段：

![192 个 token 的前缀从 CPU 取回显存：vLLM 在 block hash 表里登记新 block，SGLang 填上树节点的 value](/img/in-post/vllm-vs-sglang-hierarchical-cache-fields.svg)

**说明**：

- **vLLM 是两张独立的表**，靠同一个 block hash 对上。显存那张由 KVCacheManager 管，CPU 那张由 connector 管，所以换一个 connector，显存那边不用改。
- **SGLang 是同一个节点上的两个字段**。匹配一次就知道哪段在显存、哪段在 CPU，不用再查第二张表；代价是每加一层存储，都要改树节点。

> [!NOTE] SGLang 什么时候预取、什么时候写回
>
> 从 L3 预取，等到什么时候为止：`best_effort`、`wait_complete`、`timeout`（默认）。往外写：`write_through`（默认）、`write_through_selective`、`write_back`。见其 `docs/docs/advanced_features/hicache_design.mdx`。

## 九、解码的扩展

[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)（投机解码）、[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)（multi-LoRA 与多模态）与[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)（结构化输出）讲的几类扩展两边都有，差别在清单与默认值。

| 能力 | vLLM | SGLang |
|---|---|---|
| 投机解码方法 | `eagle`、`eagle3`、各家 `*_mtp`、`dflash`、`dfly`、`dspark`、`ngram` / `ngram_gpu`、`draft_model`、`suffix`（`config/speculative.py`） | `EAGLE`（NEXTN 也走它）、`EAGLE3`、`FROZEN_KV_MTP`、`STANDALONE`（独立 draft 模型）、`NGRAM`、`DFLASH`、`DFLY`、`DSPARK`、`UNO`，还可以用插件注册（`speculative/spec_info.py`） |
| 投机解码与异步调度 | 能同时用，投机方法不再是关闭异步调度的条件 | 能同时用，draft 与 verify 跑在 overlap scheduler 上（`eagle_worker_v2.py` 等） |
| 结构化输出 backend | `auto`（默认，先试 xgrammar）、`xgrammar`、`guidance`、`outlines`（`config/structured_outputs.py`） | `xgrammar`（默认）、`outlines`、`llguidance`、`none`（`constrained/`） |
| 结构化输出的加速 | bitmask 由 `StructuredOutputManager` 异步编译，采样前应用 | 同样 bitmask，由 `grammar_manager.py` 管理 |
| 推理模型的思维链 | 引擎里的 reasoner 找到思考段的结尾，之后才施加语法 | `reasoner_grammar_backend.py`：思考段不施加语法，答案段才施加 |
| multi-LoRA | `max_loras`、`max_cpu_loras`、Punica kernel（[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)） | `lora/`：`lora_manager.py`，`lora_backend` 默认 csgmv，另可选 triton 等 |
| 多模态 | 处理器注册表 + encoder cache（[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)） | `multimodal/` 处理器 + `mm_receiver`，encoder 可与 LM 分离（EPD 分离，`docs/docs/advanced_features/epd_disaggregation.mdx`） |
| 前端 DSL | 无（`LLM` 类是 Python API，不是程序语言） | `sglang.lang`：`gen` / `select` / `fork`，可运行在 SGLang 或 OpenAI backend 上 |

Table: 解码扩展的清单对照

结构化输出两边都默认 xgrammar，还有差别吗？[^q9]主要机制已经一样：编译语法，采样前用 bitmask 屏蔽不合法的 token；思考段不约束，答案段才约束。剩下的只有后端清单和默认的回退顺序。

> [!NOTE] SGLang 曾经独有的 jump-forward
>
> 论文里的第二部分答案是压缩 FSM，它带来的加速叫 jump-forward：语法的下一段只有一条路径时（JSON 的键名、固定分隔符），直接追加这些 token，不逐个采样。v1.0.0 起它从代码里去掉了。
>
> 这也属于「时间差」，只是方向反过来：不是一边补上了，而是一边不再保留。同样是论文里的东西，基数树留了下来，因为调度、复用、分层缓存都长在它上面；jump-forward 只是采样阶段的一个可选优化，去掉它不影响别的模块。

## 十、API 与生态

| | vLLM | SGLang |
|---|---|---|
| OpenAI 兼容 API | chat / completions / responses（`entrypoints/openai/`），embed / classify / score 在 `entrypoints/pooling/`，transcription 在 `speech_to_text/`；另有 Anthropic、Cohere 兼容入口 | chat / completions / responses / embedding / rerank / score / classify / tokenize / transcription（`entrypoints/openai/`）；另有 Anthropic、Ollama 兼容入口 |
| 原生 API | `LLM` / `AsyncLLM` Python 类，gRPC server | `/generate` HTTP 接口、`Engine` 类、gRPC server |
| 网关 / 路由 | 不在引擎仓库里。vLLM 组织下另有 [vLLM Router](https://github.com/vllm-project/router)（Rust）：`kv_aware`、`cache_aware`、`power_of_two`、`consistent_hash` 等策略，PD 路由、重试与熔断、Kubernetes 发现实例；AIBrix 管 Kubernetes 上的部署与扩缩。也可以接 llm-d、Dynamo 等外部项目 | `sgl-router`（Rust）：一个路由服务一个模型；`power_of_two`（默认）、`cache_aware`、`session_aware` 三种策略；PD 路由、重试与熔断、按请求长度分组；静态地址或 Kubernetes 发现实例 |
| 硬件 | `platforms/`：CUDA、ROCm、TPU、XPU、CPU；外部插件（Ascend 等，entry point `vllm.platform_plugins`） | `platforms/`：CUDA、ROCm、NPU、XPU、MUSA、MLU、CPU、MPS 等；外部插件（entry point `sglang.srt.platforms`） |
| 模型清单 | `model_executor/models/` 291 个 `.py`，另有 `models/` 下 21 个按模型分的目录 | `models/` 291 个 `.py` |
| 指标 | Prometheus `/metrics`，`vllm bench` | Prometheus `/metrics`，`sglang.benchmark.server_traffic` |
| 调试 | `VLLM_LOGGING_LEVEL`、profiler 接口 | `/start_profile`、scripted scheduler、crash dump 等 |
| 安装体积 | `vllm` 一个包（含预编译 kernel） | `sglang` + `sgl-kernel` + 可选 `flashinfer`；`sgl-router` 单独发布镜像 |

Table: 入口与生态对照

一个常被忽略的差别是**网关的归属**，也就是多实例的路由、prefix 亲和、PD 配对放在哪：

- **vLLM 的引擎仓库只管单个实例**。多实例的事在另外几个项目里：vLLM 组织自己的有 vLLM Router、AIBrix，外部的有 llm-d、Dynamo。
- **SGLang 把 Rust 写的 `sgl-router` 放进同一个仓库**。

两个路由器都能按前缀命中选实例，信息来源也一样，是引擎上报的 KV 事件。`sgl-router` 的 `cache_aware` 策略这样做：先 tokenize；再看哪个实例缓存的前缀最长，至少命中 1024 个 token 才算数；够长就优先发给它，否则按负载挑。它在路由里用 KV 事件拼出一份全局的前缀索引，不去读实例内部的树。vLLM Router 的 `kv_aware` 策略也是同时看 KV 命中和实例负载。

真正的差别是**谁来保证两头对得上**：SGLang 改了上报格式，路由在同一个仓库里一起改；vLLM 的引擎和路由器分开发布，靠约定好的接口配合，升级时要核对两边的版本。

> [!NOTE] 两个路由器的策略名为什么很像
>
> vLLM Router 是从 SGLang 早期的网关分出来的。

## 十一、怎么选：按工作负载，不按排行榜

### 1. benchmark 为什么不能直接搬

#### 1.1 哪些差异会改变结果

前面各章的差异，每一处都会影响 benchmark：

| 变量 | 两边差在哪 | 对结果的影响 |
|---|---|---|
| 调度的默认值 | 一轮的 token 上限各按自己的显存档位定；SGLang 还会给未来的输出预留 KV，开不开 `ignore_eos` 预留的算法又不同（第四章） | 同一并发下，两边的 batch 形状不一样 |
| prefix cache 的命中 | 64 个 token 一个 block vs 单个 token；同时到达的请求能不能互相命中（第五章） | 第五章的例子里，要算的 token 数可以差一倍 |
| attention backend | 默认值不一定相同：H100 上两边都是 FlashAttention 3；A100 上 vLLM 是 FlashAttention 2，SGLang 是 FlashInfer。都可以手动换（第六章） | backend 不同时，比的可能是 kernel，不是引擎 |
| 给 KV 池留多少显存 | `gpu_memory_utilization` vs `mem_fraction_static`；CUDA Graph 录了哪些 batch size（第六章） | 最大并发不同 |
| overlap / async 开没开 | 都默认开，但有例外（第四章） | GPU 有没有在等 CPU |

Table: 两边哪些差异会改变 benchmark 结果

还有两个变量和引擎无关，同样能让结论翻转：

- **输入 / 输出长度分布**：长输入短输出偏向 prefill 效率与 prefix cache，短输入长输出偏向 decode 的 graph 与采样路径。ShareGPT 数据集与多轮 agent trace 就可能给出相反的结论。
- **版本**：两边都以周为单位发版，三个月前的图对应的默认值可能已经变了。

#### 1.2 怎样比才可信

1. **用自己的 trace、自己的硬件**。
2. **把两边配置调到同一口径**：相同的 token 预算、backend、KV 池比例、graph 配置。
3. **看 TTFT、TPOT、Goodput**，口径见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)。

压测工具两边都自带：`vllm bench serve`、`python -m sglang.benchmark.server_traffic`。

### 2. 决策表

| 工作负载特征 | 倾向 | 理由（对应本文的章） |
|---|---|---|
| 多轮对话、agent、长 system prompt、few-shot，前缀共享度高 | SGLang | 基数树 token 粒度命中，加上网关的 cache-aware 路由（五、十）；`lpm` 要自己打开，默认 `fcfs` 不看前缀（四） |
| DeepSeek 类大规模 MoE，几十张卡，需要 DP attention + EP + PD 一整套 | SGLang 起步快；vLLM 可达 | SGLang 把 DP attention、DeepEP、EPLB、TBO、PD、HiCache 集成在一个仓库并有成体系的文档（七、八）；vLLM 对应能力都有，但要自己拼编排层 |
| 异构硬件（TPU、XPU、特定加速卡） | 看你的芯片在哪边有现成支持 | 两边都有内置平台和外部插件接口（十）；例如 TPU 在 vLLM，MUSA、MLU 在 SGLang 有内置平台；vLLM 的硬件插件机制见[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)，模型按平台各写一份实现见[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html) |
| 模型 / 量化格式覆盖面、与 HF 生态的贴合 | 两者都行 | 模型文件数已经一样多（十）；直接查你要的那个模型 |
| 需要 KV 多级缓存（CPU、外部存储）且不想引入第三方 | 两者都行 | vLLM 自带 CPU 卸载与分层存储，SGLang 自带 L2 / L3（八） |
| 已有 Ray / Kubernetes 编排与 vLLM 社区的部署栈 | vLLM | 外部生态围绕 vLLM 实例设计（十） |
| 需要网关、PD 配对、熔断 | 两边都有 | SGLang 的 `sgl-router` 随引擎仓库一起发布，一个实例只服务一个模型；vLLM 用独立发布的 vLLM Router，要自己核对版本（八、十） |
| 需要把推理嵌进 Python 程序（离线批处理、RL rollout） | 两者都行 | `LLM` 类 vs `Engine` 类；RL 框架两边都有集成 |
| 结构化输出重、JSON 模板固定 | 没有明显倾向 | 两边都是 xgrammar + bitmask（九） |
| 团队更熟悉哪一边的源码 | 那一边 | 两边的调优都要读源码，第三至六章的结构差异决定了排障时看哪里 |

Table: 按工作负载的选择倾向

这张表的每一行都可能被下一个版本改写，两边都在补对方有的东西。更稳定的是分析框架本身，拿到任何一个候选引擎，都可以问这五个问题：

1. 调度器在哪、有几份、按什么条件收请求？
2. KV 以什么为单位、怎样索引、怎样驱逐？
3. prefill 与 decode 有没有阶段？
4. 多卡与 PD 的边界画在哪？
5. 网关归谁？

答案决定了它在你的工作负载上会怎样表现。

### 3. 一句话概括两者的差别

如果只记一句话，vLLM 和 SGLang 的差别是什么？[^q10]**vLLM 是「一个调度器 + block」，SGLang 是「N 个相同的调度器 + 树」。**

- **vLLM** 把状态做成可以序列化、可以跨进程与跨机器传递的单位。
- **SGLang** 把状态做成调度器可以直接看见、直接利用的结构。

其余的差异大多是这句话的推论，例如 prefill / decode 有无阶段、抢占还是撤回、attention 的 DP 怎样做。网关在不在仓库里则来自定位。

## 十二、本文小结

### 1. 逐项对照

| 维度 | vLLM v0.35.0 | SGLang v1.0.1 | 差异的来源 |
|---|---|---|---|
| 出发点 | PagedAttention：KV 显存碎片 → block | RadixAttention：LM 程序的前缀复用 → 树 | 出发点 |
| 调度器份数 | 1 份（EngineCore 进程） | 每个 TP / PP rank 1 份（各 Scheduler 进程） | 出发点 |
| 调度与执行的关系 | 跨进程：`SchedulerOutput` 经共享内存队列发给 `WorkerProc` | 同进程：`ScheduleBatch` → `TpModelWorker` → `ModelRunner` | 调度器份数的推论 |
| 调度主循环 | 一个 token 预算，running 先、waiting 后，无 prefill / decode 阶段 | 先组 prefill batch，否则 decode；`PrefillAdder` 收请求时预留未来的 KV | 出发点 |
| 显存不够时 | 抢占：弹出 `running` 尾部请求，置 `PREEMPTED` 回 waiting 重算 | 撤回：`retract_decode()` 按策略挑请求回 waiting，并重新估计 `new_token_ratio` | 调度主循环的推论 |
| KV 复用结构 | block hash 表 `BlockPool.cached_block_hash_to_block`，block 粒度（默认 64 token），`ref_cnt` 保护 | 基数树 `UnifiedRadixCache`，token 粒度（`page_size` 默认 1，可按页对齐），`lock_ref` 保护 | 出发点 |
| KV 物理布局 | 每层 `[num_blocks, block_size, …]`，请求持 block table | 每层 `[pool_size, …]` 的 token 槽；`req_to_token` 矩阵记每请求每 token 的槽号 | 出发点 |
| CPU / GPU 重叠 | `async_scheduling`：无冲突选项时默认开 | overlap scheduler：默认开（`FutureMap` 按 `req_pool_idx` 中转上一轮的 token） | 已基本趋同 |
| attention backend | `Platform` 选一个 | 按显卡型号选；prefill / decode 可分别指定 | 调度主循环的推论 |
| CUDA Graph | `FULL_AND_PIECEWISE`，与 `torch.compile` 配合 | decode / prefill 分别配置，`full` / `breakable` / `disabled` | 调度主循环的推论 |
| 多卡 | TP / PP / EP / DP，EPLB，DBO；DP 是多个 EngineCore | TP / PP / EP / DP，EPLB，TBO；另有在 TP 组内划分的 DP attention | DP 的位置是调度器份数的推论，其余是时间差 |
| PD 分离 | `KVConnector` 抽象（NIXL / LMCache / Mooncake / …），proxy 由外部提供 | `disaggregation/` 内置 P / D 两套队列，网关原生路由 | 定位 |
| 多级 KV 缓存 | 走 connector，仓库自带 CPU 卸载和分层存储 | 长在基数树上：host 内存 L2，`mem_cache/storage/` L3 | 出发点（挂在哪），能力已趋同 |
| 解码的扩展 | 投机解码、结构化输出、LoRA、多模态都有 | 都有，另有前端 DSL | 时间差；DSL 来自出发点 |
| 网关 | 独立仓库：vLLM Router（Rust），或 llm-d 等外部项目 | `sgl-router`（Rust）在同一仓库 | 定位 |
| 硬件 | 内置平台 + 外部插件 | 内置平台 + 外部插件 | 时间差，机制已趋同 |

Table: 两套系统的一句话对照

### 2. 三类来源要分开看


- **出发点**决定的差异（block vs 树、一份 vs N 份调度器、有没有 prefill / decode 阶段）短期不会变，选型时最该看它们是否匹配你的工作负载。
- **定位**决定的差异（执行层 vs 带编排）会随两边的生态演化，但方向已经明确。
- **时间差**决定的差异（谁先支持了某个模型、某种投机方法、某个硬件）最容易被下一个版本抹平，不值得作为长期选型依据。

### 3. 四个月里哪些差异消失了

上面的归类可以检验。SGLang 从 v0.5.18 到 v1.0.1、vLLM 从 v0.27.1 到 v0.35.0，中间隔了四个月，下面这些差异已经消失或变小：

| 原来的差异 | 现在 | 属于哪一类 |
|---|---|---|
| 只有 SGLang 有 jump-forward | v1.0.0 起去掉，两边都只用 bitmask | 时间差 |
| vLLM 的模型清单更长（287 对 216 个文件） | 各 291 个 | 时间差 |
| vLLM 的部分投机方法会关闭异步调度 | 不再关闭 | 时间差 |
| 上一轮的 token 怎样交给下一轮：vLLM 按 batch 位置，SGLang 按请求的行号 | 都按请求固定的编号 | 时间差 |
| block vs 树、一份 vs N 份调度器、单一预算 vs 先 prefill 后 decode | 都没有变；block 从 16 改成 64，粒度的差别反而更大 | 出发点 |
| 网关在不在仓库里 | 没有变，SGLang 重写了网关，仍放在仓库里 | 定位 |

Table: 四个月里哪些差异消失了，哪些还在

消失的都是时间差，留下的都是出发点和定位。换一个引擎来比，也可以先这样分类，再决定哪些值得写进选型结论。

## 十三、自测

1. 一个 TP=4 的部署里，vLLM 与 SGLang 各起几个进程、各有几份调度器？调度结果分别怎样到达 GPU？

   <details markdown="1"><summary>答案</summary>

   vLLM：1 个 API Server 进程 + 1 个 EngineCore 进程 + 4 个 WorkerProc；调度器 1 份，在 EngineCore；`SchedulerOutput` 经共享内存 `MessageQueue` 广播给 4 个 worker，worker 翻译成张量。SGLang：1 个 HTTP Server 进程（含 TokenizerManager）+ 4 个 Scheduler 进程（各含 TpModelWorker 与 ModelRunner）+ 1 个 Detokenizer 进程；调度器 4 份，`attn_tp_rank == 0` 拉取请求后广播给其余 3 个 rank，各自做相同决策；调度结果不出进程，`ScheduleBatch` 直接变成 `ForwardBatch`。

   </details>

2. 两个请求共享 1000 个 token 的前缀、第二个只多 5 个 token，在两边的 prefix cache 里各能命中多少？若两者同时到达呢？

   <details markdown="1"><summary>答案</summary>

   先后到达：vLLM block 粒度（64 token），命中 ⌊1000 / 64⌋ = 15 个完整 block 即 960 个 token，剩余 40 + 5 = 45 个重算；SGLang token 粒度（`page_size` = 1），命中 1000 个，只算 5 个，`page_size` > 1 时也按页对齐取整。同时到达：vLLM 的 block 在分配时就登记，第二个请求在同一步里就命中 960 个；SGLang 默认 `fcfs` 不比对排队请求之间的前缀，两个都从头算；选了 `lpm` 等看前缀的策略，才会把第二个请求延后一轮，让它命中 1000 个。

   </details>

3. SGLang 的 `new_token_ratio` 是什么、怎么变化？vLLM 为什么没有对应的东西？

   <details markdown="1"><summary>答案</summary>

   它是给**正在跑的请求**预留 KV 时打的折扣：每个预留 `(max_new_tokens − 已生成) × ratio`；新请求则按输入加完整的 `max_new_tokens` 算。起点是 0.7 × `schedule_conservativeness`，没有撤回时每轮 decode 降一点，600 轮降到 0.098（越来越敢收）；一旦撤回，就按留下的请求实际已生成的量重新估计（通常变保守）。vLLM 收新请求只看整段输入放不放得下，不预估输出，KV 不够时靠抢占处理。一个是事前预留加反馈，一个是事后处理。

   </details>

4. 16 张卡，SGLang 设 `--tp-size 16 --attn-dp-size 8`，每个 attention 组几张卡、一共几份 Scheduler？vLLM 要得到同样的分组，两个参数怎么设，有几份 Scheduler？

   <details markdown="1"><summary>答案</summary>

   SGLang：`attn_tp_size = 16 / 8 = 2`，每组 2 张卡；每个 rank 一份 Scheduler，共 16 份，同组的 2 份做相同决策，8 组各排各的请求。FFN 层仍是 16 张卡一组。vLLM：`data_parallel_size = 8`、`tensor_parallel_size = 2`，起 8 个 EngineCore，共 8 份 Scheduler；打开 `enable_expert_parallel` 后，MoE 层跨 16 张卡做 all-to-all。SGLang 是把一个 TP 组再划分，所以要能整除；vLLM 是多起几份引擎，两个数相乘得到总卡数。

   </details>

5. 一个请求在 SGLang 的 PD 分离里从进入 P 到开始 decode 经过哪几个队列？其中哪一步对应[《PD 分离》](/prefill-decode-disaggregation.html)中 vLLM 的"匹配不等于就绪"？

   <details markdown="1"><summary>答案</summary>

   P 侧（默认的 `early` 策略）：Bootstrap Queue（与 D 握手、等 D 预分配）→ Waiting Queue（`PrefillAdder` 准入）→ forward → Transfer Queue（等传输完成）；D 侧：PreallocQueue（握手、预分配 KV）→ TransferQueue（等 KV 到达）→ waiting 组 `PrebuiltExtendBatch`（跳过 prefill 只填元数据）→ 并入 `running_batch` decode。"匹配不等于就绪"对应 D 侧的 PreallocQueue → TransferQueue：KV 已经分配、请求已经登记，但在传输完成前不能进 decode batch；vLLM 用 `WAITING_FOR_REMOTE_KVS` 状态表达同一件事。

   </details>

[^q0]: 主要有五处结构性选择不同：（1）**进程与边界**——vLLM 一个调度器、N 个被动 worker、`SchedulerOutput` 跨进程；SGLang 每个 rank 一份相同的调度器、与 runner 同进程（第三章）；（2）**调度**——vLLM 单一 token 预算、无 prefill / decode 阶段、事后逐个抢占；SGLang 先 prefill 后 decode、`PrefillAdder` 收请求时预留未来的 KV、批量撤回带反馈（第四章）；（3）**KV**——block hash 表与 `ref_cnt` vs 基数树与 `lock_ref`（第五章）；（4）**执行**——backend 由 `Platform` 选一个 vs prefill / decode 可分别指定，CUDA Graph 一套配置 vs 两套（第六章）；（5）**PD 与网关**——`KVConnector` + 外部 proxy vs `disaggregation/` + 同仓库的 Rust 网关（第八、十章）。来源分三类：出发点（PagedAttention 的 block vs RadixAttention 的树）、定位（执行层 vs 带编排）、时间差（第十二章）。显出差别的工作负载：前缀共享度高的多轮 / agent 偏向 SGLang（记得打开看前缀的调度策略），已有外部编排的偏向 vLLM，大规模 MoE 两边都可达但 SGLang 集成度更高，异构硬件看芯片在哪边有现成支持（第十一章）。
[^q1]: 因为功能可以补、数据结构很难换。block hash 表决定了 vLLM 的命中粒度是整个 block、在役保护是 `ref_cnt`、驱逐是空闲队列 LRU、调度器只能看到"命中几个 block"、block 可以带着哈希被序列化到另一个进程或机器；基数树决定了 SGLang 的命中粒度是 token、保护是 `lock_ref`、驱逐是无锁叶子按策略、调度器能看到命中长度与树的形状并据此排序（`lpm` / `dfs-weight`，要自己选）、多级缓存要在节点上再长出 `host_value` 与 `hash_value`。两边后来补的功能（vLLM 的 prefix caching、SGLang 的 `page_size`）都是在各自的结构上加的，没有换掉结构。
[^q2]: 为了让 Scheduler 与 ModelRunner 之间没有进程边界。代价是所有 rank 必须看到完全相同的输入（`RequestReceiver` 先广播请求再调度）、调度逻辑必须是确定性的（不能依赖本地时间、随机数或本地显存余量）、每个 rank 都花一份 CPU 做同样的决策并各维护一棵基数树。好处是 `ScheduleBatch` 直接变成 `ForwardBatch`、不用序列化和翻译，CPU 侧准备工作能与上一轮 GPU 执行紧密重叠（overlap scheduler 的 `FutureMap` 建立在这上面），DP attention 时每个 attention 组自带调度器也顺理成章。vLLM 反过来：只算一次、worker 完全被动、调度器不必关心确定性，代价是 `SchedulerOutput` 的序列化与 worker 侧的翻译层。
[^q3]: 时机、粒度、记忆三点不同。vLLM 的抢占是**事后**的——`schedule()` 给某个 running 请求分 block 失败那一刻触发；**逐个**的——每次弹出 `running` 尾部一个请求，再试；**无记忆**的——下一轮收新请求仍只看整段输入放不放得下。SGLang 的撤回是**事前**的——组 decode batch 前 `check_decode_mem()` 整体检查；**批量**的——`retract_decode()` 按策略排序后一次撤到够用为止，剩最后一个仍不够时 abort；**带反馈**的——撤回后 `new_token_ratio` 按实际已生成量重新估计，通常会升高，接下来 `PrefillAdder` 收新请求更保守。两边被踢出的请求都回 waiting 重算，还在 KV cache 里的前缀仍可被命中。
[^q4]: 看一轮 batch 有没有"模式"。vLLM 的 `SchedulerOutput` 里每个请求只有"这一轮推进多少 token"，prefill 的 chunk 与 decode 的 1 token 在同一个 `token_budget` 里相加、混在同一个 forward 里，kernel 按每个请求的形态自己分路。SGLang 的 `ScheduleBatch` 有 `forward_mode`（`EXTEND` / `DECODE` 等），`get_next_batch_to_run()` 先尝试组 prefill batch、组不出才组 decode batch，两种 batch 走不同的 attention 路径与 CUDA Graph 配置，混批要显式打开 `enable_mixed_chunk`。前者预算模型简单，主要靠一个旋钮，后者 prefill 与 decode 可以各选最优的 kernel 与 graph 策略但多一组开关。
[^q5]: 粒度上基数树更细：可以在任意长度命中（`page_size` > 1 时页对齐），命中长度与树形可以作为调度排序依据（`lpm` / `dfs-weight`），匹配一半的节点可以当场切分。1000 个 token 的前缀，SGLang 命中 1000 个，vLLM 命中 15 个 block（960 个）。但同时到达的请求要另看：vLLM 的 block 在分配时就登记，同一步就能互相命中；SGLang 默认 `fcfs` 不能，要选看前缀的策略。代价：树的匹配、切分、锁、驱逐都在 CPU 上做（核心默认用 Rust 实现），前缀越多树越大，每个 TP rank 各维护一份。block hash 表按 block 取整、调度器只看到命中 block 数，但查找是 O(block 数) 的哈希与查表，block 带着哈希可以直接序列化给 `KVConnector`，PD 分离与分布式 KV 建立在这个可传递的单位上；SGLang 做多级缓存时要在树节点上再加 `host_value` 与 `hash_value`。详见[第五章](#五kv-cacheblock-hash-表-vs-基数树)。
[^q6]: 因为"有没有阶段"这个选择在调度层与执行层各出现一次。SGLang 的 batch 自带 `forward_mode`，EXTEND 与 DECODE 是两种 batch，各走各的 kernel 与 CUDA Graph 配置（`cuda_graph_config.prefill` / `.decode`）是顺理成章的，所以 `--prefill-attention-backend` 与 `--decode-attention-backend` 可以不同；vLLM 的 batch 没有模式，一个 forward 里 prefill chunk 与 decode token 混在一起，只能由 `Platform` 选一个 backend、backend 内部按每个请求的形态分路（MLA backend 内部的 prefill / decode 两条路径就是这样），CUDA Graph 也只能用 `FULL_AND_PIECEWISE` 这种按 batch 形态自动选整图或分段图的方式。
[^q7]: 因为 SGLang 的 DP attention 不是再起几份引擎，而是对同一组 TP rank 的再划分：`attn_tp_size = tp_size / attn_dp_size / attn_cp_size`，所以 `tp_size` 必须能被整除；两者相等（每组 1 张卡）只是常见取法，不是要求。attention 层按组复制，FFN / MoE 层仍由整个 TP 组一起算，FFN 前要 gather、算完再 scatter 回各组。每个 rank 本来就有一份 Scheduler，分组后同组的做相同决策，不同组各排各的。vLLM 用多个独立的 EngineCore 实现 DP，各自有自己的 TP 组，DP 组之间只在 MoE 的 all-to-all 相遇，所以 `data_parallel_size` 与 `tensor_parallel_size` 是独立的两个数。详见[第七章第 2 节](#2-分叉deepseek-带来的那一组)。
[^q8]: vLLM 留给外部，SGLang 内置在 P、D 之间。vLLM 的 P 实例只知道自己的 KV 发没发完（`get_finished`）、D 实例只知道收没收到（`WAITING_FOR_REMOTE_KVS`），是否放行新请求由 proxy 看两边指标决定，仓库只给示例 proxy。SGLang 默认（`early`）让 P 侧请求先在 Bootstrap Queue 里与 D 握手、等 D 在 PreallocQueue 里**预分配到 KV** 才能进 Waiting Queue 被 `PrefillAdder` 准入，所以 D 满的后果是请求停在 bootstrap 阶段、不占 P 的 KV 池；设成 `prefill_complete` 则是 P 先算完，D 再分配，D 满时 KV 留在 P 上等。P / D 由 `sgl-router` 选出，用 `bootstrap_room` 配对。差别来自定位：vLLM 做被编排的执行层，SGLang 把编排的一部分收进仓库。
[^q9]: 主要机制已经一样：两边都编译语法，采样前用 bitmask 屏蔽不合法的 token，默认都先用 xgrammar，也都能做到思考段不约束、答案段才约束。论文里的 jump-forward（下一段只有一条路径时直接追加多个 token）从 SGLang v1.0.0 起去掉了。剩下的差别是后端清单和默认的回退顺序，属于时间差，不值得写进选型结论。详见[第九章](#九解码的扩展)。
[^q10]: **vLLM 是"一个调度器 + block"，SGLang 是"N 个相同的调度器 + 树"。** 前者把状态做成可以序列化、可以跨进程与跨机器传递的单位——`SchedulerOutput` 跨进程、block 带哈希走 `KVConnector`、实例被外部编排；后者把状态做成调度器直接看见、直接利用的结构——基数树决定排序、`lock_ref` 保护在役前缀、调度与执行同进程、多级缓存也长在这棵树上。prefill / decode 有无阶段、抢占还是撤回、attention 的 DP 是再划分还是多起几份，大多是这句话的推论。
