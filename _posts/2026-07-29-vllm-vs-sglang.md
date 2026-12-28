---
layout: post
series: deep-dive-into-vllm
title: "大模型推理系统揭秘（17）：vLLM 与 SGLang：同一个请求穿过两套 Serving 系统"
subtitle: "vLLM vs SGLang: One Request Through Two LLM Serving Systems"
tags: [AI, AI-Infra, Inference, vLLM, SGLang]
catalog: true
date: 2026-07-29
updated: 2026-12-28
---

> **更新 @2026-12-26**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0（2026-12-07）与 SGLang v1.0.1（2026-12-22）发布于本文日期之后。

> **NOTE** 本文对照 vLLM v0.35.0（tag `4cc0dd4`，2026-12-07）与 SGLang v1.0.1（tag `48602b7`，2026-12-22）的源码。文中文件路径、类名、默认值均以这两个版本为准；两个项目都以周为单位迭代，阅读时请以你手上的版本对照。SGLang 的路径省略前缀 `python/sglang/srt/`，vLLM 的路径省略前缀 `vllm/`。

前面各篇只拿一个系统做标本。读者最自然的追问是：**SGLang 呢？** 它和 vLLM 一样是今天最常被部署的开源 LLM Serving 引擎，大规模 DeepSeek 部署、Agent 多轮会话、长 system prompt 的场景里经常是它被选中。两边的社区各有一组 benchmark 图，各自领先。

本文不做排行榜。一组吞吐数字至少取决于七个变量——模型、硬件、输入 / 输出长度分布、并发、prefix cache 命中率、attention / 采样 backend、以及一长串默认值——换一个变量结论就可能翻转，而且两边每个版本都在变。本文做的是另一件事：**把前面各篇建立的分析框架用到第二个系统上**。同一个请求，在 SGLang 里进的是哪个进程、排的是哪条队列、KV 存在哪张表、怎么被复用、什么时候被踢出去、GPU 上由谁执行、多卡怎么切、PD 怎么拆——每一处都和 vLLM 并排放，然后区分哪些差异来自两个项目**不同的出发点**、哪些只是**功能落地的时间差**。读完这一篇，你应该能在不看 benchmark 的情况下判断一个工作负载更适合谁，也应该能把这套方法用到第三个引擎上。

本篇的核心问题是：

> **vLLM 与 SGLang 在同一个请求的路径上，哪些地方做了不同的选择？这些选择来自什么出发点，又在什么工作负载下显出差别？[^q0]**

## 一、总览

### 1. 本篇的主线：同一个请求的六个分叉点，以及每处差异归到哪一类

本篇不按功能清单比较，而是先交代两个项目各自的出发点，再让同一个请求沿前面各篇建立的那条路径走一遍，在每个分叉点并排看两套系统的选择，然后把每处差异归成三类之一。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：两个出发点，同一个请求的六个分叉点，以及每处差异的三种归因
flowchart TB
    C2["<b>两个出发点（第二章）</b><br/>• vLLM：KV 显存碎片 → PagedAttention<br/>• SGLang：LM 程序的前缀重复计算 → RadixAttention<br/>• 功能会师了，复用单位、调度看命中、状态归属的痕迹还在<br/>• 源码版本：vLLM v0.35.0、SGLang v1.0.1"]
    subgraph FORK["同一个请求的六个分叉点（第三到十章）"]
        direction TB
        S1["<b>① 进程与边界（第三章）</b><br/>• vLLM：一个调度器指挥 N 个被动 worker，决策跨进程传<br/>• SGLang：每个 rank 一份调度器，与执行同进程，决策不传<br/>• 来源：出发点"]
        S2["<b>② 排哪条队列（第四章）</b><br/>• vLLM：一个 token 预算，running 先、waiting 后<br/>• SGLang：先试 prefill batch，否则 decode<br/>• SGLang 按预估的未来 KV 准入<br/>• 来源：出发点"]
        S3["<b>③ KV 存在哪张表（第五章）</b><br/>• vLLM：块为单位（默认 64 个 token）、哈希链定位、请求持块表<br/>• SGLang：token 槽为单位、基数树定位、矩阵记槽号<br/>• 来源：出发点"]
        S4["<b>④ GPU 上谁执行（第六章）</b><br/>• runner 与 worker 的位置不同<br/>• attention 后端与图捕获的配置方式不同<br/>• 来源：② 的推论"]
        S5["<b>⑤ 多卡怎么切（第七章）</b><br/>• 共同的那一组几乎一样<br/>• 分叉在 DeepSeek 式大规模 MoE 带来的那一组<br/>◦ vLLM：多个 EngineCore 组成 DP<br/>◦ SGLang：在一个 TP 组内划分 attention DP<br/>• 来源：① 的推论"]
        OUTER["<b>⑥ 多实例与周边（第八到十章）</b><br/>• PD 分离与多级缓存（第八章）<br/>◦ vLLM：一个 KVConnector 抽象加多个实现，路由交给外部<br/>◦ SGLang：P / D 两套队列内置，网关原生路由<br/>◦ 多级缓存：vLLM 走 connector，SGLang 长在基数树上<br/>◦ 来源：定位<br/>• 解码的扩展（第九章）<br/>◦ 投机解码、结构化输出、LoRA、多模态按清单对照<br/>◦ 两边都有，差别在清单与默认值<br/>◦ 来源：时间差<br/>• API 与生态（第十章）<br/>◦ 入口、硬件、模型清单、指标<br/>◦ 网关的归属：外部项目还是随仓库发布<br/>◦ 来源：网关是定位，其余是时间差"]
        S1 -- "进了调度器，先排队" --> S2
        S2 -- "排上了，KV 放在哪" --> S3
        S3 -- "表备好，交给 GPU" --> S4
        S4 -- "一张卡放不下" --> S5
        S5 -- "再往外：多实例与周边" --> OUTER
    end
    ATTR["<b>每处差异归成三类</b><br/>• 出发点：显存碎片 vs 前缀复用，痕迹改不掉（第二章）<br/>• 定位：执行层 vs 带编排，决定什么在仓库里<br/>• 时间差：两边都在补，下个版本可能就没了<br/>◦ 例：SGLang 的 jump-forward 到 v1.0 已经去掉"]
    CH["<b>怎么选：按工作负载（第十一章）</b><br/>• 先问负载的前缀复用率、上下文长度、是不是 MoE<br/>• 一张吞吐图里至少藏着七个变量，不能直接搬"]
    C2 -- "带着出发点，看同一个请求怎么走" --> S1
    OUTER -- "六处分叉看完，给差异归类" --> ATTR
    ATTR -- "只有出发点与定位进选型结论" --> CH
    classDef origin fill:#f5f5f5,stroke:#616161;
    classDef stage fill:#e3f2fd,stroke:#1565c0;
    classDef outer fill:#f3e5f5,stroke:#7b1fa2;
    classDef attr fill:#fff8e1,stroke:#f9a825;
    classDef pick fill:#e8f5e9,stroke:#2e7d32;
    class C2 origin;
    class S1,S2,S3,S4,S5 stage;
    class OUTER outer;
    class ATTR attr;
    class CH pick;
```

**说明**：

- **两个出发点**（[第二章](#二两个出发点)）：vLLM 从显存碎片出发，SGLang 从前缀复用出发；功能后来大面积重叠，但块哈希表与基数树这两种数据结构没换，后面五处分叉里有几处要回到这里找原因。
- **进程与边界**（[第三章](#三进程与边界请求从-http-到-gpu)）：这是全篇最底层的一处分叉，后面五处多半是它的推论——决策要不要跨进程传，决定了有没有「翻译层」这笔开销，也决定了调度器要不要保证确定性。
- **排哪条队列**（[第四章](#四调度一个-token-预算-vs-两条队列)）：vLLM 不分阶段、事后抢占；SGLang 分阶段、事前按预估准入、事后批量撤回并带反馈。两种做法在「长 prompt 与大量 decode 混在一起」时表现最不一样。
- **KV 存在哪张表**（[第五章](#五kv-cache块哈希表-vs-基数树)）：块粒度与 token 粒度的差别直接决定了前缀命中的精度和索引的开销，[第五章第 3 节](#3-差异的后果)列出后果。
- **GPU 上谁执行**（[第六章](#六gpu-执行)）：这一层两边最接近，差异主要在配置方式，不在机制。
- **多卡怎么切**（[第七章](#七多卡)）：共同部分几乎一致，分叉在大规模 MoE 那一组能力上，其中差得最多的是 attention 的 DP 放在哪一层。
- **PD 分离与多级缓存**（[第八章](#八pd-分离与多级缓存)）：PD 分离的差别来自「定位」，不是「能力」：vLLM 一个抽象加多个实现，把编排留给外部；SGLang 把两套队列和网关放进仓库。多级缓存两边都内置，只是挂的位置不同。
- **解码的扩展**（[第九章](#九解码的扩展)）：投机解码、结构化输出、LoRA、多模态两边都有，差别在清单与默认值。
- **API 与生态**（[第十章](#十api-与生态)）：常被忽略的差别是网关的归属：vLLM 只管单个实例，SGLang 把 Rust 写的 `sgl-router` 放在同一个仓库里，按引擎上报的负载和 KV 事件选实例。
- **每处差异归成三类**：出发点造成的差异改不掉，定位造成的差异要看你想要什么，时间差造成的差异不值得写进选型结论。每个框里都写了来源，[第二章第 3 节](#3-出发点留下的痕迹)给出前一类的判别办法，[第十二章](#十二本文小结)列出最近两个大版本里已经消失的差异。
- **怎么选**（[第十一章](#十一怎么选按工作负载不按排行榜)）：结论是一张按负载走的决策表，不是一个名字。

### 2. 同一个对象在两套系统里活多久、谁能看见

前面各篇都有一张「谁创建、活在哪一侧、活多久、谁能看见」的表。把同一批对象在两套系统里的这几列并排放，差异的后果比功能清单清楚得多：

| 对象 | vLLM：位置与寿命 | SGLang：位置与寿命 | 可见范围的差别带来什么 | 本篇章节 |
|---|---|---|---|---|
| 这一轮的调度决策 | 一份，在调度进程里产生，**序列化后跨进程**发给每个 worker；活一步 | **每个 rank 各算一份相同的**，不传；活一步 | SGLang 必须保证各 rank 输入相同、计算确定，调度器里不能有依赖本地状态的分支；vLLM 不需要确定性，代价是一次序列化加一层翻译 | 第三章第 3 节 |
| 请求对象的权威副本 | 在调度进程里；执行侧另有一份靠每步增量同步的镜像 | 调度与执行同进程，**只有一份** | vLLM 要维护「权威 + 镜像」的一致性（增量对不上就是算错）；SGLang 没有这个问题，但也就没法让执行侧独立于调度演进 | 第三章 |
| KV 的复用索引 | 块哈希表，块为单位（默认 64 个 token） | 基数树，token 为单位（页大小默认 1） | 命中粒度不同：同样 1000 个 token 的前缀，vLLM 命中 960 个，SGLang 命中 1000 个 | 第五章 |
| 「这个请求占了哪些 KV」 | 请求持一张块表，随订单下发整数块号 | 一张矩阵记每请求每 token 的槽号 | vLLM 的执行侧只拿到块号，不知道命中与否；SGLang 同进程，调度与执行看到同一份结构 | 第五章第 2 节 |
| 前缀是否命中这件事 | **执行侧不知情**，只是少收到几个要算的 token | 同进程，调度与执行共享同一棵树 | 决定了「能不能在执行侧按命中情况做优化」——vLLM 不能，SGLang 可以 | 第五章第 3 节 |
| CPU / GPU 重叠用的占位 | 异步调度：提前一步排下一轮，调度器只记占位个数 | overlap 调度：下一轮的 `input_ids` 先留空，forward 入口按 `req_pool_idx` 从 GPU 缓冲取回 | 两条路都要处理「下一轮排的时候这一轮的采样结果还没回来」，真 token 都不回 CPU，都按请求固定的编号取：vLLM 是 worker 里的 slot，SGLang 是 `req_to_token` 的行号 | 第四章第 4 节 |
| PD 的配对决策 | 在**外部** proxy 里 | 在随仓库发布的网关里 | 决定了这份决策能不能和引擎内部的状态（KV 在哪、队列多长）共享 | 第八章 |

Table: 同一批对象在两套系统里的位置、寿命与可见范围

**说明**：

1. **第一行那一处差异派生出其余大半**——决策要不要跨进程传，决定了确定性要求、翻译层开销、以及执行侧能不能看见调度侧的信息。
2. **「谁能看见」这一列决定了两边各自能做什么**，功能清单的长短反而是次要的：vLLM 的执行侧看不见前缀命中，所以那类优化只能放在调度侧；SGLang 的网关和引擎在同一个仓库里，两边的上报格式一起改，所以它能直接用引擎的负载和 KV 事件做路由。

### 3. 同一个请求，vLLM 与 SGLang 各怎么走

1. **出发点不同，功能面已经重叠。** vLLM 从 PagedAttention 出发——问题是 KV cache 的显存碎片，答案是分块；SGLang 从 RadixAttention 出发——问题是 LM 程序里大量共享前缀的重复计算，答案是用基数树管理 KV 的复用。今天 vLLM 默认开 prefix caching，SGLang 也有分页 allocator，两边都有 chunked prefill、投机解码、结构化输出、PD 分离、多模态。差别不在"有没有"，而在"状态放在哪、谁调谁"。
2. **结构上，vLLM 是一个调度器指挥 N 个 worker，SGLang 是每个 TP rank 各跑一份调度器。** vLLM 把 Scheduler 和 KVCacheManager 放在一个 EngineCore 进程里，调度结果（`SchedulerOutput`）跨进程发给 worker；SGLang 的 Scheduler 与 ModelRunner 在同一个进程里，每个 TP rank 都收到同样的请求、做同样的决策，调度结果不用传。这一个选择决定了两边 tokenize / detokenize 的位置、overlap 的做法、以及把调度"做成确定性"的必要性。
3. **分叉点在生态的外延。** SGLang 为 DeepSeek 式的大规模 MoE 部署集成了一整套（DP attention、DeepEP、EPLB、两 batch 重叠、PD 分离、HiCache 三级缓存、Rust 写的 `sgl-router`）；vLLM 对应的能力也都有，但路由和编排交给外部项目，KV 的传输与存储收在 `KVConnector` 一个抽象下面。

| 维度 | vLLM v0.35.0 | SGLang v1.0.1 | 差异的来源 |
|---|---|---|---|
| 出发点 | PagedAttention：KV 显存碎片 → 块 | RadixAttention：LM 程序的前缀复用 → 树 | 出发点 |
| 调度器份数 | 1 份（EngineCore 进程） | 每个 TP / PP rank 1 份（各 Scheduler 进程） | 出发点 |
| 调度与执行的关系 | 跨进程：`SchedulerOutput` 经共享内存队列发给 `WorkerProc` | 同进程：`ScheduleBatch` → `TpModelWorker` → `ModelRunner` | 调度器份数的推论 |
| 调度主循环 | 一个 token 预算，running 先、waiting 后，无 prefill / decode 阶段 | 先组 prefill batch，否则 decode；`PrefillAdder` 按预估未来 KV 准入 | 出发点 |
| 显存不够时 | 抢占：弹出 `running` 尾部请求，置 `PREEMPTED` 回 waiting 重算 | 撤回：`retract_decode()` 按策略挑请求回 waiting，并把 `new_token_ratio` 调高 | 调度主循环的推论 |
| KV 复用结构 | 块哈希表 `BlockPool.cached_block_hash_to_block`，块粒度（默认 64 token），`ref_cnt` 保护 | 基数树 `UnifiedRadixCache`，token 粒度（`page_size` 默认 1，可按页对齐），`lock_ref` 保护 | 出发点 |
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

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 两个出发点 | PagedAttention 与 RadixAttention 各自解决什么问题；它们在今天结构里留下的痕迹 |
| 三 | 进程与边界 | 一个请求从 HTTP 到 GPU 各经过哪些进程；一个调度器 vs N 个调度器 |
| 四 | 调度 | 一个 token 预算 vs 两条队列；抢占 vs 撤回；两种 CPU / GPU 重叠 |
| 五 | KV Cache | 块哈希表 vs 基数树；`block_table` vs `req_to_token`；驱逐与多级缓存 |
| 六 | GPU 执行 | ModelRunner、attention backend 的选择、CUDA Graph 的配置方式 |
| 七 | 多卡 | TP / PP / EP / DP 的共同点；DP attention、EPLB、TBO / DBO 的分叉 |
| 八 | PD 分离 | `KVConnector` vs `disaggregation/`；谁来做 P / D 路由 |
| 九 | 解码的扩展 | 投机解码、结构化输出、LoRA、多模态的清单对照 |
| 十 | API 与生态 | 入口、网关、硬件、模型、可观测 |
| 十一 | 怎么选 | benchmark 为什么不能直接搬；按工作负载的决策表 |
| 十二 | 本文小结 | 一句话差别与方法的迁移 |
| 十三 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、两个出发点

### 1. vLLM：显存碎片

vLLM 的起点是 2023 年的 PagedAttention 论文（SOSP'23）。它看到的问题是[《KV Cache》](/kv-cache-memory-core.html)讲过的：按最大长度预分配 KV cache 的系统，真正存放有效 KV 的显存只占两三成，其余被内部碎片、外部碎片和预留吃掉。答案借自操作系统的虚拟内存：KV 按固定大小的块分配，请求持一张 block table，attention kernel 按表查块。块一旦成为分配单位，continuous batching、抢占、prefix caching、PD 分离的 KV 交接就都以块为单位展开——这是前面各篇反复看到的脉络。

### 2. SGLang：前缀复用

SGLang 的起点是同年年底的论文《SGLang: Efficient Execution of Structured Language Model Programs》（NeurIPS 2024）。它看到的是另一个问题：当模型被当作程序的一部分调用——多轮对话、few-shot、self-consistency 的多次采样、agent 的 tree search——大量请求共享很长的前缀，而当时的引擎把每个请求当作独立的 token 串从头 prefill。答案有三部分：**RadixAttention**（用基数树组织所有在役与已完成请求的 KV，前缀匹配即复用，LRU 驱逐）、**压缩 FSM** 的约束解码（结构化输出一次跳过多个确定的 token），以及一套**前端 DSL**（`sglang.lang`：`gen`、`select`、`fork`），让程序把复用结构显式地告诉运行时。

### 3. 出发点留下的痕迹

两条路很快会师：vLLM V1 把 prefix caching 做成默认开启（[《KV Cache》](/kv-cache-memory-core.html)），SGLang 加了 `page_size`、分页 allocator 和 chunked prefill。但出发点没有被抹平，它决定了今天几处结构性差异：

- **复用的单位**。vLLM 的复用单位是**块**：按块内容哈希，命中要整块命中，块有引用计数。SGLang 的复用单位是**token 序列**：树节点的 key 是一段 token，命中可以停在任意位置（`page_size` > 1 时按页对齐），节点有锁计数。
- **调度器看待命中的方式**。vLLM 的 Scheduler 把前缀命中当作"这个请求少算几块"，顺序仍按 FCFS 或优先级；SGLang 的 Scheduler 提供 `lpm`（longest prefix match）、`dfs-weight` 等**缓存感知**的排序策略，把命中长度当作排序依据，并在排队的新请求之间互相比对前缀（in-batch prefix caching）。这些策略要自己选，默认的 `fcfs` 两样都不做。
- **状态的归属**。vLLM 让 KVCacheManager 管块、Scheduler 管请求，二者之间是明确的接口；SGLang 的 `UnifiedRadixCache` 同时是 KV 索引、前缀匹配器和驱逐器，`Scheduler` 直接持有它。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：两个出发点如何会师，又各自在今天的结构里留下什么痕迹
flowchart LR
    subgraph V["vLLM 的起点（2023-06）"]
        V1["问题：KV 显存碎片"] --> V2["PagedAttention：按块分配 + block table"]
    end
    subgraph S["SGLang 的起点（2023-12）"]
        S1["问题：LM 程序的前缀重复计算"] --> S2["<b>论文的三部分答案</b><br/>• RadixAttention：基数树 + 缓存感知调度<br/>• 压缩 FSM<br/>• 前端 DSL"]
    end
    V2 -->|"V1 默认开 prefix caching"| M["<b>功能面重叠</b><br/>• chunked prefill<br/>• 投机解码<br/>• 结构化输出<br/>• PD 分离<br/>• 多模态"]
    S2 -->|"page_size · 分页 allocator · chunked prefill"| M
    M --> D1["<b>痕迹 1：复用单位</b><br/>块 vs token 序列"]
    M --> D2["<b>痕迹 2：调度看命中</b><br/>少算几块 vs 排序依据"]
    M --> D3["<b>痕迹 3：状态归属</b><br/>KVCacheManager / Scheduler 分开 vs 基数树一体"]
```

出发点为什么到今天还重要？[^q1]因为功能可以补，数据结构很难换——块哈希表与基数树各自决定了命中粒度、驱逐方式、锁定方式和调度器能看到什么，后面五、四两章会逐项看到。

## 三、进程与边界：请求从 HTTP 到 GPU

### 1. vLLM：一个调度器、N 个 worker

[《vLLM 整体架构》](/vllm-architecture-overview.html#六进程视图模块跑在哪怎样通信)画过 vLLM 的三类进程，这里只重述和 SGLang 对照时要用的部分：

- **API Server 进程**：FastAPI 路由 → `AsyncLLM`（`v1/engine/async_llm.py`）→ `InputProcessor` 在这里 **tokenize**，产出 `EngineCoreRequest`；输出侧 `OutputProcessor` 持每个请求的 `IncrementalDetokenizer`，**detokenize 也在这里**。
- **EngineCore 进程**（`v1/engine/core.py` 的 `EngineCoreProc`）：经 ZMQ 收请求；`Scheduler` + `KVCacheManager` 做决策；通过 `Executor` 下发。
- **Worker 进程**（`v1/executor/multiproc_executor.py` 的 `WorkerProc`，每个 TP / PP rank 一个）：`SchedulerOutput` 经共享内存 `MessageQueue`（`rpc_broadcast_mq`）广播到所有 worker；`GPUModelRunner` 翻译成张量、forward、采样；`ModelRunnerOutput` 回到 EngineCore。

调度决策只做**一次**，然后作为数据跨两道边界传递。`SchedulerOutput` 因此是全系统最重要的契约（字段见[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)）。

### 2. SGLang：每个 TP rank 一份调度器

SGLang 的 `Engine._launch_subprocesses()`（`entrypoints/engine.py`）起的进程是另一种分法：

- **HTTP Server 进程**：FastAPI（`entrypoints/http_server.py`）+ `TokenizerManager`（`managers/tokenizer_manager.py`）。它 **tokenize**、给每个请求建一个 `ReqState`（`rid_to_state`），经 ZMQ（`PortArgs.scheduler_input_ipc_name`）把 `TokenizedGenerateReqInput` 发给调度器；结果回来后由它写回 HTTP 响应。
- **Scheduler 进程 × (tp_size × pp_size)**：每个 rank 一个进程，进程里是**完整的一套** `Scheduler`（`managers/scheduler.py`）→ `TpModelWorker`（`managers/tp_worker.py`）→ `ModelRunner`（`model_executor/model_runner.py`）→ attention backend。请求由 `attn_tp_rank == 0` 的那个进程从 ZMQ 拉取，再 `_broadcast_reqs_across_ranks` 广播给同组其他 rank（`managers/scheduler_components/request_receiver.py`）。
- **Detokenizer 进程**（`managers/detokenizer_manager.py`）：调度器把 token id 经 ZMQ（`detokenizer_ipc_name`）发到这里，`DetokenizeState`（`managers/incremental_detokenize.py`）做增量 detokenize，再经 `tokenizer_ipc_name` 发回 `TokenizerManager`。
- **DataParallelController 进程**（`dp_size` > 1 时，`managers/data_parallel_controller.py`）：按 `load_balance_method`（默认 `auto`：一般是 `round_robin`，PD 的 P 侧是 `follow_bootstrap_room`；另可选 `total_requests` / `total_tokens`）把请求分发给各 DP 副本的调度器。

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

> [!NOTE] Java 经验参照：复制状态机，但没有共识协议
>
> 「让每个节点各跑一份相同的逻辑、从而不必传播结果」是复制状态机的经典形状：同样的输入序列喂给同样的确定性状态机，各副本自然得到同样的状态。分布式系统里这套做法通常配一个共识协议来保证「输入序列真的相同」。这里**没有共识协议**——保证输入相同的办法是先把请求广播给所有 rank，之后就全靠「计算是确定的」这一条假设撑着。代价很具体：调度器里任何一处不确定性都会让 rank 之间分叉，而分叉的表现不是报错而是挂死（某些 rank 以为这一步要算 A，另一些以为算 B，集合通信对不上）。所以这条路上所有依赖本地状态的东西都要被排掉：时间、随机数、本地显存余量、哈希的随机化、字典遍历顺序。换成熟悉的说法：这相当于把一段逻辑同时跑在多个 JVM 上并要求结果逐位一致，而且没有任何校验机制告诉你哪一台算歪了。


这是两套系统最底层的结构差异。为什么 SGLang 让每个 TP rank 各跑一份 Scheduler？[^q2]

两种做法各付一种代价。vLLM 只算一次，但要把结果**序列化并跨进程传**，worker 侧还要把它翻译成张量——[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)的"翻译层"就是这个代价的体现；好处是 worker 完全被动，调度器可以任意复杂而不必关心确定性。SGLang 不传调度结果，但要求所有 rank **看到完全相同的输入、做出完全相同的决策**——`RequestReceiver` 先广播请求再调度就是为此，调度器里任何依赖本地状态的分支（时间、随机数、本地显存余量）都必须对所有 rank 一致；好处是 Scheduler 和 ModelRunner 之间没有进程边界，`ScheduleBatch` 直接变成 `ForwardBatch`，CPU 侧的准备工作可以与上一轮 GPU 执行紧密重叠（下一章的 overlap scheduler 建立在这上面）。

两边都在向对方靠近：

- **调度提前做**：vLLM 的 `async_scheduling` 也让调度先走一步，不等上一轮的结果。
- **前端换成 Rust**：两边都有，都默认关闭。vLLM 用 `VLLM_USE_RUST_FRONTEND` 打开，它仍是单独的进程，经 ZMQ 和 EngineCore 通信；SGLang 用 `SGLANG_RUST_SERVER` 打开，它嵌在 rank 0 的调度进程里（`rust/sglang-server/`），省掉 HTTP、tokenizer、detokenizer 与调度器之间的几道 ZMQ。

但"一个调度器"与"N 个相同的调度器"这个分法，两边都没有改。

## 四、调度：一个 token 预算 vs 两条队列

### 1. vLLM：一个循环、一个预算

[《Scheduler》](/scheduler-batch-and-fairness.html)讲过，vLLM V1 的 `Scheduler.schedule()`（`v1/core/sched/scheduler.py`）没有 prefill / decode 之分：

- 一个 `token_budget = max_num_scheduled_tokens`；默认值随硬件（`engine/arg_utils.py`），API server 分三档：显存 160 GiB 及以上 16384，70 GiB 及以上（A100 除外）8192，其余 2048；`LLM` 类对应 16384、16384、8192。`max_num_seqs` 前两档 1024，最后一档 256。
- **先 `running` 后 `waiting`**：running 里每个请求推进 1 个 token（投机解码时 `1 + K`），chunked prefill 的请求推进预算剩余的那段；然后从 waiting 按 FCFS 或 `priority` 取新请求，`long_prefill_token_threshold` 限制单个长 prompt 一轮占多少预算。
- **抢占**：running 请求分配不到块时，弹出 `running` 尾部的请求（`self.running.pop()`，优先级模式下取优先级最低者），置 `RequestStatus.PREEMPTED` 回 waiting，下次从头重算（[《KV Cache》](/kv-cache-memory-core.html)解释了为什么 V1 选重算不选 swap）。
- 队列策略只有 `fcfs` 与 `priority` 两种（`config/scheduler.py`）。

### 2. SGLang：先 prefill 后 decode、带预留的准入

SGLang 的 `Scheduler.get_next_batch_to_run()` 是另一种形状：

1. 把上一轮的 prefill batch 合并进 `running_batch`（prefill 完成的请求从此按 decode 推进）。
2. **先尝试组 prefill batch**：`get_new_batch_prefill()` 用 `PrefillAdder`（`managers/scheduler_components/prefill_admission.py`）从 waiting 队列取请求，预算有三层——`max_prefill_tokens`（默认 16384）、`chunked_prefill_size`（按显存自动定：< 20 GB 为 2048，< 60 GB 为 4096，< 160 GB 为 8192，其余 16384）、`max_running_requests`。
3. **取不到新请求才组 decode batch**：`update_running_batch()` 先 `check_decode_mem()`，不够就 `retract_decode()`。
4. `enable_mixed_chunk` 可以让 prefill chunk 与 decode 混在一个 batch（默认关）；不开时一轮要么 prefill（extend）要么 decode。

`PrefillAdder` 的准入与 vLLM 的"分到块就进"不同：它用 `new_token_ratio` **预估每个请求未来还会生成多少 token**（`max_new_tokens × ratio`），把这部分 KV 算作已占用，再决定还能收几个新请求。`ratio` 从 `SGLANG_INIT_NEW_TOKEN_RATIO × schedule_conservativeness` 起步，每轮衰减到一个下限，一旦发生撤回就按实际已生成量重新估计（`scheduler_components/new_token_ratio_tracker.py`）。`schedule_conservativeness` 是用户调这套估计松紧的旋钮。

排序策略 `schedule_policy` 默认 `fcfs`，其余要自己选（`managers/schedule_policies/`）：

- **看前缀的**：`lpm` 按命中长度降序；`dfs-weight` 按基数树的 DFS 顺序，让共享前缀的请求相邻；`shortest-prefill-first`、`hrrn`、`uniboost` 把命中长度折算进要算的 token 数，再和等待时间等一起排。
- **不看前缀的**：`lof`（longest output first）、`random`、`routing-key`。
- **优先级**不在这个选项里，用 `--enable-priority-scheduling` 单独打开，可以和上面的策略一起用。

缓存感知策略是 RadixAttention 论文的一部分：命中长的先跑，它们 prefill 更短，留下的树节点又能被后面的请求继续命中。它有代价：每轮都要拿排队的请求去树上匹配。所以等待队列超过 128 个请求时，`lpm` 会退回 `fcfs`。

### 3. 抢占 vs 撤回

两边都解决"decode 到一半 KV 不够了"，但做法反映了各自的调度形状。vLLM 抢占发生在 `schedule()` 给 running 请求分块失败的那一刻，每次弹一个，弹出的请求回 waiting 排队重算。SGLang 的 `retract_decode()`（`managers/schedule_batch.py`）在 decode batch 组好之前检查整体内存，按撤回策略排序后**一次撤回到够用为止**，被撤回的请求回 waiting、它们的 KV 释放回 allocator（已插入基数树的前缀仍可被命中），同时 `new_token_ratio` 被调高——系统承认刚才的预估过于乐观，接下来收新请求会更保守。抢占与撤回有什么不同？[^q3]vLLM 是**事后、逐个、无记忆**的，SGLang 是**事前、批量、带反馈**的。

### 4. 两种 CPU / GPU 重叠

两边都要解决[《GPU 执行》第三章第 2 节](/gpu-execution-kernels-and-graphs.html#2-一步之内的时序cpu-与-gpu-在哪里等谁)的问题：GPU 跑这一轮时 CPU 在干什么。

- vLLM 的 `async_scheduling`（`v1/core/sched/async_scheduler.py`）：调度器在上一轮采样结果回来之前就排下一轮，给请求记一个占位（`num_output_placeholders`）代替还没出来的那个 token；worker 采样后把 token 按请求的 slot 写进 GPU 上的 `last_sampled_tokens`，下一步再按 slot 取出来拼进 `input_ids`；结果回到调度器时占位减掉。默认是 `None`，由 `config/vllm.py` 决定：pooling 模型、executor 不支持、ROCm 上 DeepEP high-throughput 与 DBO 同开，这三种情况关闭，其余**开启**。`async_scheduling_depth` 默认 2，表示最多有两步同时在途。
- SGLang 的 overlap scheduler（`Scheduler.event_loop_overlap()`，默认开，`--disable-overlap-schedule` 关闭）：`FutureMap`（`managers/overlap_utils.py`）是一块按 `req_pool_idx` 编址的 GPU 缓冲 `output_tokens_buf`：第 N 轮采出的 token 由 `stash()` 按 `req_pool_indices` 写进去，第 N+1 轮 batch 的 `input_ids` 留成 `None`，forward 入口 `resolve_forward_inputs()` 直接取 `output_tokens_buf[batch.req_pool_indices]`，同一个请求的 `req_pool_idx` 两轮不变，不用另记下标；调度线程用一个队列（`inflight_steps`）记下已发出、还没处理结果的轮次，GPU 跑第 N 轮时 CPU 处理第 N−1 轮的结果、准备第 N+1 轮。

两边现在的做法几乎一样：token 留在 GPU 上，按请求固定的编号写进去、取出来。差别只剩调度和 forward 是否在同一个进程。

{% include anim.html name="vllm-vs-sglang-overlap-steps" title="SGLang overlap scheduler 与 vLLM 异步调度把上一轮 token 交给下一轮的逐步演示（缩小为 2 个请求、3 轮）" %}

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两套调度循环的一次迭代：vLLM 单循环单预算、先 running 后 waiting；SGLang 先尝试 prefill batch、否则 decode batch，并在组 decode 前检查内存与撤回
flowchart TB
    subgraph VL["vLLM Scheduler.schedule()"]
        direction TB
        VA["token_budget = max_num_scheduled_tokens"] --> VB["<b>遍历 running</b><br/>• 每请求 1 个 token 或剩余 chunk<br/>• 分块失败 → 弹出 running 尾部，PREEMPTED"]
        VB --> VC["<b>遍历 waiting（fcfs / priority）</b><br/>查 prefix cache → 分块 → 占预算"]
        VC --> VD["SchedulerOutput → Executor"]
    end
    subgraph SG["SGLang Scheduler.get_next_batch_to_run()"]
        direction TB
        SA["合并上一轮 prefill batch 进 running_batch"] --> SB{"waiting 有请求？"}
        SB -->|是| SC["<b>PrefillAdder</b><br/>• 按 schedule_policy 排序<br/>• 预算 = max_prefill_tokens · chunked_prefill_size · max_running_requests，减去 new_token_ratio 预估的未来 KV"]
        SC --> SE["prefill / extend batch → run_batch"]
        SB -->|否| SD["<b>update_running_batch</b><br/>• check_decode_mem<br/>• 不够 → retract_decode，调高 new_token_ratio"]
        SD --> SF["decode batch → run_batch"]
    end
```

| 旋钮 | vLLM | SGLang |
|---|---|---|
| 每轮 token 上限 | `max_num_batched_tokens`（16384 / 8192 / 2048 按硬件） | `max_prefill_tokens`（16384）+ `chunked_prefill_size`（2048 ~ 16384 按硬件） |
| 并发请求上限 | `max_num_seqs`（1024 / 256） | `max_running_requests`（按 KV 池大小推导） |
| 队列策略 | `fcfs`、`priority` | `fcfs`（默认）、`lpm`、`dfs-weight`、`shortest-prefill-first`、`hrrn`、`uniboost`、`lof`、`random`、`routing-key`；优先级是单独的开关 |
| prefill / decode 混批 | 天然混批（同一预算） | `enable_mixed_chunk`（默认关） |
| 准入保守度 | 无（分到块就进） | `schedule_conservativeness` × `new_token_ratio` |
| 显存不够 | 抢占（重算） | 撤回（重算） |
| CPU / GPU 重叠 | `async_scheduling`（无冲突时默认开） | overlap scheduler（默认开） |
| 异步调度的占位 | 调度器记占位个数，worker 按 slot 取 `last_sampled_tokens` | `input_ids` 留空，forward 入口取 `output_tokens_buf[req_pool_indices]` |

Table: 调度旋钮对照

两边都叫 continuous batching，为什么说 vLLM 没有 prefill / decode 阶段而 SGLang 有？[^q4]vLLM 的一轮 batch 里每个请求只有"推进多少 token"这一个属性，prefill 的 chunk 与 decode 的 1 token 在同一个预算里相加；SGLang 的一轮 batch 有 `forward_mode`，取 `EXTEND` 或 `DECODE`，两种 batch 走不同的 attention 路径与 CUDA Graph 配置，混批是显式开关。这不是谁更先进：vLLM 的做法让预算模型简单、TTFT 与 TPOT 的权衡只有一个旋钮；SGLang 的做法让 prefill 与 decode 可以各选最优的 kernel 与 graph 策略，代价是多一组开关。

## 五、KV Cache：块哈希表 vs 基数树

### 1. vLLM：块、哈希链、引用计数

[《KV Cache》](/kv-cache-memory-core.html)与[《vLLM 整体架构》](/vllm-architecture-overview.html#3-核心数据对象四个域两个-id)讲过的结构，这里列出对照要用的五个事实：

- 物理单位是 `KVCacheBlock`，默认 64 个 token（`CacheConfig.DEFAULT_BLOCK_SIZE`），每层的 KV tensor 形如 `[num_blocks, block_size, …]`。
- 复用索引是 `BlockPool.cached_block_hash_to_block`（`v1/core/block_pool.py`）：**哈希 → 块**。块的哈希是一条链——`hash_block_tokens(parent_hash, tokens, extra_keys)`（默认 `sha256`），所以相同 token 在不同前缀下得到不同的哈希，一个块只能被同一前缀链上的请求命中。
- 请求持 block table（`v1/worker/gpu/block_table.py`），`GPUModelRunner` 把它写成张量交给 attention kernel。
- 登记：`allocate_slots()` 给请求分到块之后，写得满的块**当场**就登记进哈希表，不等 forward 跑完。所以同一步里排在后面的请求能命中前面请求刚分到的块；forward 逐层进行，前面请求的 KV 在这一层写好，后面请求的 attention 就能读到。
- 命中与释放：`KVCacheManager.get_computed_blocks()` 逐块查哈希表，命中块 `ref_cnt += 1`；请求结束 `free()` 让 `ref_cnt -= 1`，归零的块进空闲队列**尾部**并保留哈希，驱逐时从队列头取——这就是 LRU。

### 2. SGLang：token 槽、`req_to_token` 矩阵、基数树

SGLang 把同一件事拆成三个对象（`mem_cache/`）：

- **`TokenToKVPool`**（`memory_pool.py` 的 `MHATokenToKVPool` / `MLATokenToKVPool` 等）：每层的 KV buffer 形如 `[pool_size, head_num, head_dim]`——以 **token 槽**为物理单位，不是块。槽号由 allocator 发放：`page_size` 为 1 时是 `TokenToKVPoolAllocator`（空闲槽列表），> 1 时是 `PagedTokenToKVPoolAllocator`（`allocator/`），滑动窗口模型另有 `SWATokenToKVPoolAllocator`。
- **`ReqToTokenPool`**：一张 `[max_running_requests, max_context_len]` 的 `int32` 矩阵 `req_to_token`，第 i 行是第 i 个在役请求每个位置的槽号。它就是 vLLM 的 block table，只是按 token 而不是按块记。
- **`UnifiedRadixCache`**（`unified_radix_cache.py`）：基数树。节点的 `key` 是一段 token（`RadixKey`，可带 `extra_key` 与 `cache_salt`），`value` 是这段 token 的槽号张量，另有 `lock_ref`（在役请求对这段前缀的锁计数）、`last_access_time`、`hit_count`、`priority`。显存、host 内存和外部存储的 KV 都记在同一棵树上。树的匹配、切分、驱逐默认由 Rust 实现（`rust/sglang-radix-tree/`），`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python` 可以换回 Python 版，两份逻辑相同。

一个请求的路径：

1. **匹配**：进入 waiting 时 `Req.init_next_round_input()` 调 `match_prefix()`，从根沿 `children` 往下走，节点只匹配到一半就由 `_split_node` 切开。命中的长度记在 `prefix_len`。
2. **上锁**：`PrefillAdder` 收下请求时锁住命中的节点，从它一路到根的 `lock_ref` 都加 1，防止被驱逐。
3. **分配**：`ScheduleBatch.prepare_for_extend()` 只为 `prefix_len` 之后的 token 向 allocator 要新槽，写进 `req_to_token`。
4. **插入**：prefill 跑完、请求还要 decode 时，`checkpoint_kv_cache()` 先把已算的部分插进树，锁挪到新节点。后到的请求不必等它结束就能命中。
5. **释放**：请求结束时 `release_kv_cache()` 把输入和输出的 token 按页对齐后插进树，与已有节点重叠的部分释放重复的槽，再解锁。
6. **驱逐**：只看 `lock_ref == 0` 的叶子，按 `--radix-eviction-policy` 排优先级，从叶子往根剥。默认 `lru`，另有 `lfu`、`slru`、`priority`、`tlru`、`joint_lru`、`state_cost`。

{% include anim.html name="vllm-vs-sglang-radix-steps" title="SGLang 的槽、req_to_token 与基数树随三个请求变化的逐步演示（缩小为 page_size = 1、12 个槽）" %}

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两种 KV 索引结构：vLLM 以块为单位、哈希链定位、请求持 block table；SGLang 以 token 槽为单位、基数树定位、请求在 req_to_token 矩阵里占一行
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

| | vLLM | SGLang |
|---|---|---|
| 物理单位 | 块（默认 64 token） | token 槽（`page_size` 默认 1） |
| 复用索引 | 哈希表：哈希链 → 块 | 基数树：token 段 → 槽号 |
| 命中粒度 | 整块；部分块需 `cache_partial_block` 一类扩展 | 任意长度（`page_size` > 1 时页对齐） |
| 命中查找 | 每块一次哈希与查表 | 从根逐节点比对，可能切分节点 |
| 在役保护 | `ref_cnt` | `lock_ref` |
| 驱逐 | 空闲队列头（LRU） | 无锁叶子，默认 LRU，另有 LFU、SLRU 等 6 种 |
| 调度器能看到什么 | 命中块数 | 命中长度 + 树的形状（`lpm` / `dfs-weight`） |
| 同时到达的新请求互相复用 | 能，同一步就命中（块在分配时登记） | 默认 `fcfs` 不能；`lpm` 等看前缀的策略会互相比对，前 32 个 token 相同的只先跑一个，其余延后一轮 |
| 多级缓存 | `KVConnector`：自带 CPU 卸载与分层存储，另可接 LMCache、Mooncake 等 | 同一棵树记 host 内存（L2）和外部存储（L3），`mem_cache/storage/` 有 file、Mooncake、HF3FS、NIXL、AIBrix 等 |

Table: KV 管理对照

用一个例子看这两种粒度。r1 是 1000 个 token 的前缀，r2 是同样的前缀加 5 个 token：

![同一段 1000 token 的前缀，两边各命中多少：r2 后到时 vLLM 命中 960 个、SGLang 命中 1000 个；同时到达时 vLLM 同一步就命中，SGLang 要选 lpm 才行](/img/in-post/vllm-vs-sglang-prefix-hit.svg)

**说明**：

- **r2 后到**：vLLM 只认整块，`⌊1000 / 64⌋ = 15` 块，命中 960 个，剩下 45 个要重算。SGLang 命中整段 1000 个，只算 5 个。块越大，尾巴上重算的越多，最多差一块减一个 token，也就是 63 个。
- **两个同时到达**：vLLM 给 r1 分块时就登记好了，r2 在同一步里就能查到，两个请求一起跑，共算 1045 个。SGLang 默认的 `fcfs` 不看排队请求之间的前缀，两份各算一遍，共 2005 个。换成 `lpm`，它发现 r2 和 r1 开头相同，让 r2 晚一轮，共算 1005 个，代价是 r2 的首 token 晚一轮出来。

所以基数树粒度更细，不等于任何时候命中都更多：请求一起涌进来时，还要看调度策略有没有打开。

块哈希与基数树，谁的前缀命中更"强"？代价是什么？[^q5]

- **基数树**命中更细，也更能被调度器利用：命中可以停在任意长度，命中长度和树的形状都能用来排序。代价是要维护一棵树，匹配、切分、上锁、驱逐都在树上走，前缀越多树越大，而且每个 TP rank 各维护一份（第三章）。SGLang 把树的核心换成 Rust，就是为了压低这份 CPU 开销。
- **块哈希表**的命中按块取整，但查找是 O(块数) 的哈希，结构简单，块的哈希与元数据可以通过 `KVConnector` 发给另一个进程或机器。[《PD 分离》](/prefill-decode-disaggregation.html)和[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)讲的做法，都建立在"块 + 哈希"这个可以序列化的单位上。SGLang 要把 KV 放到显存之外时，节点上也得额外记 host 侧的槽号和逐页的哈希（`host_value`、`hash_value`），相当于在树上再长出一套块哈希。

## 六、GPU 执行

两边的 GPU 侧结构相似：一个 model runner 把 batch 翻译成张量、调用模型、采样；模型由一层层 attention / MoE / linear 组成，attention 的 kernel 由可替换的 backend 提供；decode 用 CUDA Graph 消除 launch 开销。差别在三处。

### 1. runner 与 worker 的位置

vLLM 的 `GPUModelRunner`（`v1/worker/gpu/model_runner.py`）在 worker 进程里，每个请求在 `RequestState` 里占一个 slot，跨步只更新变化的部分（[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)）；SGLang 的 `ModelRunner` 在调度进程里，由 `TpModelWorker.forward_batch_generation()` 调用，`ScheduleBatch` 直接转成 `ForwardBatch`，不出进程。overlap 时 `Scheduler.run_batch()` 在 `forward_stream` 上发起 forward，结果的 D2H 拷贝走单独的 `copy_stream`，不挡下一轮 forward。

### 2. attention backend 怎么选

vLLM 的 backend 在 `v1/attention/backends/`（FlashAttention、FlashInfer、Triton、FlexAttention、ROCm 的 AITER、CPU，MLA 另有一组），由 `Platform` 按硬件、dtype、模型特性选一个（[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)）；prefill 与 decode 的区别在 backend **内部**处理（MLA backend 内部有 prefill / decode 两条路径）。

SGLang 的 backend 在 `layers/attention/`，默认值由 `get_default_attn_backend()`（`arg_groups/model_override_base.py`）按显卡型号选：MHA 模型在 Hopper（H100 / H200）默认 `fa3`；SM100（B200）默认 `trtllm_mha`，没有对应 kernel 时用 `fa4` 或 `triton`；ROCm `aiter`；其余 `flashinfer` 或 `triton`。MLA 模型 Hopper `fa3`、SM100 `flashinfer`、其余 `triton`。它把 **prefill 与 decode 的选择权暴露给用户**：`--prefill-attention-backend` 与 `--decode-attention-backend` 可以不同。

### 3. CUDA Graph 的配置方式

vLLM 的 `CompilationConfig` 默认 `cudagraph_mode = FULL_AND_PIECEWISE`：decode 形态整图捕获，其它形态用 `torch.compile` 切成分段图、把 attention 留在图外（[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)）。SGLang 的 `cuda_graph_config` 分 `decode` 与 `prefill` 两组，各有 `max_bs`、`bs` 列表与 backend（`full` / `breakable` / `disabled`，`model_executor/runner_backend/`）。`breakable` 的意思是一张图可以在某些算子处断开，断开处按普通方式执行，CUDA 上 prefill 默认用它。decode 的 `max_bs` 随显存自动定：< 20 GB 为 8，< 60 GB 为 160（TP < 4 时 128），< 160 GB 为 512（TP < 4 时 256），其余 512。`mem_fraction_static` 再按 `chunked_prefill_size` 与 `max_bs` 反推，激活和图缓冲要留多少显存，就从这两个数估出来。`torch.compile` 在 SGLang 是可选项（`--enable-torch-compile`），不是 CUDA Graph 的前提。

| | vLLM | SGLang |
|---|---|---|
| runner 所在进程 | Worker 进程 | Scheduler 进程 |
| 跨步状态 | `RequestState` 每个请求一个 slot，增量更新 | `ScheduleBatch` 持久化（`running_batch`）、`req_to_token` 按请求行更新 |
| attention backend | `Platform` 选一个，prefill / decode 在 backend 内分路 | 启动参数解析时按显卡型号选；prefill / decode 可分别指定 |
| CUDA Graph | `FULL_AND_PIECEWISE`，依赖 `torch.compile` 分段 | decode / prefill 分别配置，`full` / `breakable` / `disabled` |
| 显存预算 | `gpu_memory_utilization` 不设时：CUDA / ROCm 上通常取 1.0，录完 CUDA Graph 再按实际剩余显存定 KV 池大小；不能这样做时取 0.92，先 profile 再定块数 | `mem_fraction_static` 由 `chunked_prefill_size` 与 graph `max_bs` 反推，再定 KV 池大小 |
| 采样 backend | 内置 sampler（FlashInfer 可选用于部分算子） | `sampling_backend`：有 FlashInfer 时默认 `flashinfer`，否则 `pytorch` |

Table: GPU 执行层对照

为什么 SGLang 把 prefill / decode 的 backend 选择暴露出来，而 vLLM 不这么分？[^q6]因为 SGLang 的 batch 本来就有 `forward_mode`（第四章）：EXTEND 与 DECODE 是两种 batch，各走各的 kernel 与 graph 配置是顺理成章的；vLLM 的 batch 没有模式，一个 batch 里 prefill chunk 与 decode token 混在一起，只能由 backend 在内部按每个请求的形态分路。同一个"有没有阶段"的选择，在调度层与执行层各出现一次。

## 七、多卡

### 1. 共同点

TP / PP / EP / DP 四种并行两边都有（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)讲 vLLM 的实现）：TP 切权重、每层 all-reduce；PP 切层、微批流水；EP 把 MoE 专家分散到不同卡、all-to-all 路由 token；DP 复制整个引擎、各自调度。SGLang 的 PP 由 `scheduler_pp_mixin.py` 的 `event_loop_pp` 提供，DP 由 `DataParallelController` 分发。

### 2. 分叉：DeepSeek 带来的那一组

DeepSeek-V3 / R1 这种"MLA + 数百专家 + 几十张卡"的部署让两边各长出一组专用机制，名字不同、思路相近：

- **DP attention**：attention 部分按 DP 复制（MLA 的 KV 很小，复制比切分划算），FFN / MoE 部分仍由所有卡一起分担。SGLang 用 `--attn-dp-size N` 打开（`layers/dp_attention.py`），把一个 TP 组再分成 N 个 attention 组，每组有自己的请求和 KV 池。vLLM 对应的是 DP + EP 的组合（`data_parallel_size` + `enable_expert_parallel`），多个 EngineCore 各管一份 attention，MoE 层跨 DP rank 做 all-to-all。
- **专家负载均衡**：两边都叫 EPLB——SGLang 在 `eplb/`，vLLM 在 `ParallelConfig.enable_eplb` + `EPLBConfig`。
- **两个微批重叠通信与计算**：SGLang 叫 TBO（`--enable-two-batch-overlap`，`batch_overlap/two_batch_overlap.py`），vLLM 叫 DBO（`ParallelConfig.enable_dbo`，`dbo_decode_token_threshold` 默认 32）。
- **all-to-all 的实现**：两边都做成可替换的后端，都支持 DeepEP、MoRI、FlashInfer 的 NVLink one-sided。SGLang 用 `moe_a2a_backend` 选，另有 `mooncake`、`nixl`、`megamoe` 等；vLLM 用 `all2all_backend` 选（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）。

| | vLLM | SGLang |
|---|---|---|
| TP / PP / EP / DP | 有 | 有 |
| DP 请求分发 | API Server 侧 + DP coordinator | `DataParallelController` 进程（`round_robin` / `total_requests` / `total_tokens`） |
| attention 复制、FFN 切分 | DP + EP 组合 | `--attn-dp-size N`（`tp_size` 要能被 N 整除） |
| 专家负载均衡 | `enable_eplb` + `EPLBConfig` | `eplb/` |
| 微批重叠 | DBO（`enable_dbo`） | TBO（`enable_two_batch_overlap`）、SBO（`enable_single_batch_overlap`） |
| all-to-all | `all2all_backend`：DeepEP、MoRI、FlashInfer NVLink one-sided 等 | `moe_a2a_backend`：`deepep`、`deepep_v2`、`mori`、`flashinfer_nvlink_one_sided`、`mooncake`、`nixl`、`megamoe` 等 |
| 上下文并行 | 有（`decode_context_parallel_size` 等） | `attn_cp_size` |

Table: 并行能力对照

同样是 8 张卡、4 个 attention 组，两边怎样摆：

![8 张卡、4 个 attention 组：SGLang 在一个 tp_size = 8 的 TP 组里再分 4 组，每张卡一份 Scheduler；vLLM 起 4 个 EngineCore，每个带 2 张卡](/img/in-post/vllm-vs-sglang-attn-dp.svg)

SGLang 的 attention DP 为什么受 `tp_size` 限制，而 vLLM 的两个数互相独立？[^q7]

- **SGLang 是再划分**。它没有多起几份引擎，而是把**同一组 TP rank** 拆开用：attention 层按组算，FFN 层 8 张卡一起算。每组几张卡由除法得到：`attn_tp_size = tp_size / attn_dp_size / attn_cp_size`，图里是 `8 / 4 / 1 = 2`。所以 `tp_size` 必须能被整除；每组 1 张卡（`attn_dp_size == tp_size`）只是 DeepSeek 部署里最常见的取法，不是要求。每个 rank 本来就有一份 Scheduler（第三章），分组后同组的几份做相同决策，不同组各排各的请求，不需要新的进程结构。FFN 的输入要先在 TP 组内 gather，算完再 scatter 回各自的 attention 组。
- **vLLM 是多起几份**。每个 DP rank 是一个独立的 EngineCore，带自己的 TP 组，DP 组之间只在 MoE 层的 all-to-all 处相遇。所以 `data_parallel_size` 与 `tensor_parallel_size` 是独立的两个数，相乘得到总卡数，图里是 `4 × 2 = 8`。

## 八、PD 分离与多级缓存

### 1. vLLM：一个抽象、多个实现

[《PD 分离》](/prefill-decode-disaggregation.html)讲过 vLLM 的做法：PD 分离不是一个独立模块，而是 Scheduler 与 ModelRunner 上的一组钩子加一个 `KVConnector` 抽象（`distributed/kv_transfer/kv_connector/v1/base.py`：`register_kv_caches`、`start_load_kv`、`save_kv_layer`、`get_finished`、`build_connector_meta`）。实现在同一目录：`nixl/`、`lmcache_connector.py`、`mooncake/`、`moriio/`、`multi_connector.py`（叠加多个）、`offloading_connector.py`（CPU 卸载与分层存储）、`mooncake_store/`、`hf3fs/` 等。P 实例与 D 实例各是一个普通的 vLLM 进程，谁先收请求、D 满了 P 收不收，由**外部的 proxy / 编排层**决定，仓库只提供示例 proxy。

### 2. SGLang：两套队列、一个 bootstrap、一个原生网关

SGLang 把 PD 分离做成了 `disaggregation/` 下的完整模块，`--disaggregation-mode prefill | decode` 决定一个实例扮演哪一边：

- **P 侧**（`prefill.py`）：请求先进 **Bootstrap Queue**（为每个请求建一个 sender、与 D 侧握手、等 D 侧预分配好 KV），握手完成才进 **Waiting Queue**（由 `PrefillAdder` 正常准入），forward 后进 **Transfer Queue** 轮询传输完成。
- **D 侧**（`decode.py`）：请求先进 **PreallocQueue**（建 receiver、握手、有空间就预分配 KV），再进 **TransferQueue** 轮询传输，到达后进 waiting 组成 `PrebuiltExtendBatch`——跳过 prefill forward、只填元数据——最后并入 `running_batch` 开始 decode。
- **D 侧何时分配 KV**：`--disaggregation-decode-allocation-policy` 有两种取值，P、D 两边要设成一样。默认 `early`，D 分好 KV，P 才开始算；`prefill_complete` 则让 P 先算完、KV 留在 P 上，D 再分配。前者不会让 P 白占显存，后者让 D 的显存不必在 P 计算期间空等。
- **传输层**：`--disaggregation-transfer-backend` 可选 `mooncake`（默认）、`mooncake_tcp`、`nixl`、`mori`、`ascend`；握手经由一个 bootstrap server（`disaggregation/base/` 与 `common/`）。
- **路由**：同一仓库里的 `sgl-router`（Rust）分别为 P 和 D 选实例，把请求同时发给两边，KV 由 P 直接传给 D。它靠引擎上报的负载与 KV 事件做选择，也负责重试和熔断；哪些实例是 P、哪些是 D，静态地址时由实例自己上报，Kubernetes 上用 `--prefill-selector` / `--decode-selector` 选。请求里带一个 `bootstrap_room` 用来配对，P 侧 `DataParallelController` 的 `follow_bootstrap_room` 策略按它决定落到哪个 DP rank。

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

### 3. 多级缓存

两边都自带多级缓存，差别在挂的位置（细节见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)）：

- **vLLM 挂在 `KVConnector` 上**，和 PD 分离是同一个抽象。`offloading_connector.py` 把块卸到 CPU，`v1/kv_offload/tiering/` 在 CPU 之后再接文件系统、对象存储等下一层；LMCache、Mooncake 等第三方实现也从这里接入。
- **SGLang 长在基数树上**。`--enable-hierarchical-cache` 打开后，`UnifiedRadixCache` 的节点多记一份 host 内存的槽号，host 内存成为 L2；`mem_cache/storage/` 下的 backend（`file`、`mooncake_store`、`hf3fs`、`nixl`、`aibrix_kvcache`、`eic` 等）成为 L3。预取策略有 `best_effort` / `wait_complete` / `timeout`（默认），写回策略有 `write_through`（默认）/ `write_through_selective` / `write_back`（见其 `docs/docs/advanced_features/hicache_design.mdx`）。

| | vLLM | SGLang |
|---|---|---|
| PD 分离的形态 | `KVConnector` 钩子 + 普通实例 | `disaggregation/` 模块 + `--disaggregation-mode` |
| P / D 配对与路由 | 引擎之外的 proxy 或 vLLM Router | `sgl-router` 原生，`bootstrap_room` |
| D 侧"匹配 ≠ 就绪"的处理 | Scheduler 中 `WAITING_FOR_REMOTE_KVS` 状态（[《PD 分离》](/prefill-decode-disaggregation.html)） | `PreallocQueue` → `TransferQueue` 两级队列 |
| 传输实现 | NIXL、Mooncake、LMCache、<span class="inline-tip" data-tip="Modular RDMA Interface：AMD 的 MoE 通信库">MoRI</span> IO 等 connector | Mooncake（默认）、NIXL、Mori、Ascend |
| CPU 卸载 | `offloading_connector.py` | `UnifiedRadixCache` 的 host 层（L2） |
| 外部存储 | `v1/kv_offload/tiering/`，另有 LMCache、Mooncake、HF3FS connector | `mem_cache/storage/` 多个 backend（L3） |

Table: PD 分离与多级缓存对照

两套 PD 分离，谁承担"D 满了 P 收不收"的决定？[^q8]vLLM 把它留给外部：P 实例只知道自己的 KV 发没发完，D 实例只知道自己收没收到，是否放行一个新请求由 proxy 看两边的指标决定（[《PD 分离》第五章](/prefill-decode-disaggregation.html#五系统如何协同从单请求正确到集群高效)的"P/D 协同"是对这层的要求，不是实现）。SGLang 把它内置到 P、D 之间：默认策略下，请求必须先在 Bootstrap Queue 里与 D 握手、等 D **预分配到 KV** 才能进 Waiting Queue，所以 D 满了的后果是 P 侧的请求停在 bootstrap 阶段，不占 P 的 KV 池。换成 `prefill_complete` 后顺序反过来，D 满了，算完的 KV 会留在 P 上等。这个差别回到两边的定位：vLLM 更愿意做一个被编排的执行层，SGLang 更愿意把编排的一部分收进来。

## 九、解码的扩展

[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)（投机解码）、[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)（multi-LoRA 与多模态）与[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)（结构化输出）讲的几类扩展两边都有，差别在清单与默认值。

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

结构化输出两边都默认 xgrammar，还有差别吗？[^q9]主要机制已经一样：编译语法，采样前用 bitmask 屏蔽不合法的 token；思考段不约束，答案段才约束。论文里的第二部分答案，也就是压缩 FSM 带来的 jump-forward，曾是 SGLang 独有的加速：当语法的下一段只有一条路径（JSON 的键名、固定分隔符）时，直接追加这些 token，不逐个采样。v1.0.0 起它从代码里去掉了，两边的差别只剩后端清单和默认的回退顺序。

这是「时间差」的一个例子，只是方向反过来：不是一边补上了，而是一边不再保留。它也说明，出发点留下的东西未必都会留下。基数树留下来了，因为调度、复用、分层缓存都长在它上面；jump-forward 只是采样阶段的一个可选优化，去掉它不影响别的模块。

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

一个常被忽略的差别是**网关的归属**。vLLM 的引擎仓库只管单个实例，多实例的路由、prefix 亲和、PD 配对、弹性伸缩放在另外几个项目里：有 vLLM 组织自己的（vLLM Router、AIBrix），也有外部的（llm-d、Dynamo）。SGLang 把 Rust 写的网关放进同一个仓库。两个路由器还有渊源：vLLM Router 是从 SGLang 早期的网关分出来的，所以策略名称很像。`sgl-router` 收到请求后先做 tokenize，再决定发给谁：`cache_aware` 策略看哪个实例缓存的前缀最长（至少命中 1024 个 token 才算数），够长就优先发给它，否则按负载挑。它判断前缀靠的是各实例上报的 KV 事件，在路由里拼出一份全局的前缀索引，不去读实例内部的树。

vLLM 也能发布 KV 事件，vLLM Router 的 `kv_aware` 策略就是靠它同时看 KV 命中和实例负载。差别在于谁来保证两头对得上：SGLang 改了上报格式，路由在同一个仓库里一起改；vLLM 的引擎和路由器分开发布，要靠约定好的接口配合，升级时要核对两边的版本。

## 十一、怎么选：按工作负载，不按排行榜

### 1. benchmark 为什么不能直接搬

前十章的差异，每一处都会影响 benchmark 的结果：

- **调度默认值不同**：vLLM 一轮的 token 上限和 SGLang 的 `chunked_prefill_size` 各按自己的显存档位定，SGLang 还有 `new_token_ratio` 的保守度。同一并发下两边的 batch 形状不一样。
- **prefix cache 的命中不同**：一是粒度，64 个 token 一块 vs 单个 token；二是同时到达的请求能不能互相命中（第五章的例子里，算的 token 数可以差一倍）；一个 ShareGPT 数据集与一个多轮 agent trace 会给出相反的结论。
- **attention backend 不同**：同一张 H100 上一边默认 FlashAttention、一边默认 FA3，两边都可以手动换。
- **overlap / async 是否开启**、CUDA Graph 捕获了哪些 batch size、`mem_fraction_static` / `gpu_memory_utilization` 给 KV 池留了多少——都影响最大并发。
- **输入 / 输出长度分布**：长输入短输出偏向 prefill 效率与 prefix cache，短输入长输出偏向 decode 的 graph 与采样路径。
- **版本**：两边都以周为单位发版，一张三个月前的图对应的默认值可能已经变了。

两边都自带压测工具（`vllm bench serve`、`python -m sglang.benchmark.server_traffic`），**用自己的 trace、在自己的硬件上、把两边配置调到同一口径**（相同 token 预算、相同 backend、相同 KV 池比例、相同 graph 配置）再比，是唯一可信的做法；[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)讲的 TTFT / TPOT / Goodput 口径同样适用。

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

这张表的每一行都可能被下一个版本改写——两边都在补对方有的东西。更稳定的判断方法是本文的分析框架本身：拿到一个候选引擎，问它调度器在哪、几份、按什么准入；KV 以什么为单位、怎么索引、怎么驱逐；prefill 与 decode 有没有阶段；多卡与 PD 的边界画在哪；网关归谁。答案决定了它在你的工作负载上会怎么表现。

### 3. 一句话概括两者的差别

如果只记一句话，vLLM 和 SGLang 的差别是什么？[^q10]**vLLM 是"一个调度器 + 块"，SGLang 是"N 个相同的调度器 + 树"**——前者把状态做成可以序列化、可以跨进程与跨机器传递的单位，后者把状态做成调度器可以直接看见、直接利用的结构。其余的差异，例如 prefill / decode 有无阶段、抢占还是撤回、attention 的 DP 怎样做，大多是这一句话的推论；网关在不在仓库里则来自定位。

## 十二、本文小结

本文把前面各篇的分析框架用到了第二个系统上，逐项的对照和来源见[第一章第 3 节](#3-同一个请求vllm-与-sglang-各怎么走)的表。三类来源要分开看：

- **出发点**决定的差异（块 vs 树、一份 vs N 份调度器、有没有 prefill / decode 阶段）短期不会变，选型时最该看它们是否匹配你的工作负载。
- **定位**决定的差异（执行层 vs 带编排）会随两边的生态演化，但方向已经明确。
- **时间差**决定的差异（谁先支持了某个模型、某种投机方法、某个硬件）最容易被下一个版本抹平，不值得作为长期选型依据。

这个判断可以检验。SGLang 从 v0.5.18 到 v1.0.1、vLLM 从 v0.27.1 到 v0.35.0，中间隔了四个月，下面这些差异已经消失或变小：

| 原来的差异 | 现在 | 属于哪一类 |
|---|---|---|
| 只有 SGLang 有 jump-forward | v1.0.0 起去掉，两边都只用 bitmask | 时间差 |
| vLLM 的模型清单更长（287 对 216 个文件） | 各 291 个 | 时间差 |
| vLLM 的部分投机方法会关闭异步调度 | 不再关闭 | 时间差 |
| 上一轮的 token 怎样交给下一轮：vLLM 按 batch 位置，SGLang 按请求的行号 | 都按请求固定的编号 | 时间差 |
| 块 vs 树、一份 vs N 份调度器、单一预算 vs 先 prefill 后 decode | 都没有变；块从 16 改成 64，粒度的差别反而更大 | 出发点 |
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

   先后到达：vLLM 块粒度（64 token），命中 ⌊1000 / 64⌋ = 15 个整块即 960 个 token，剩余 40 + 5 = 45 个重算；SGLang token 粒度（`page_size` = 1），命中 1000 个，只算 5 个，`page_size` > 1 时也按页对齐取整。同时到达：vLLM 的块在分配时就登记，第二个请求在同一步里就命中 960 个；SGLang 默认 `fcfs` 不比对排队请求之间的前缀，两个都从头算；选了 `lpm` 等看前缀的策略，才会把第二个请求延后一轮，让它命中 1000 个。

   </details>

3. SGLang 的 `new_token_ratio` 是什么、怎么变化？vLLM 为什么没有对应的东西？

   <details markdown="1"><summary>答案</summary>

   `PrefillAdder` 用它预估每个请求未来还会生成多少 token（`max_new_tokens × ratio`）并把这部分 KV 预留出来再决定准入；初值 `SGLANG_INIT_NEW_TOKEN_RATIO × schedule_conservativeness`，每轮按固定步长衰减到下限（越来越激进），一旦撤回就按实际已生成量重新估计（变保守）。vLLM 的准入只看当前能否分到块，不预估未来；KV 不够时靠抢占事后处理——一个是事前预留加反馈，一个是事后处理。

   </details>

4. 16 张卡，SGLang 设 `--tp-size 16 --attn-dp-size 8`，每个 attention 组几张卡、一共几份 Scheduler？vLLM 要得到同样的分组，两个参数怎么设，有几份 Scheduler？

   <details markdown="1"><summary>答案</summary>

   SGLang：`attn_tp_size = 16 / 8 = 2`，每组 2 张卡；每个 rank 一份 Scheduler，共 16 份，同组的 2 份做相同决策，8 组各排各的请求。FFN 层仍是 16 张卡一组。vLLM：`data_parallel_size = 8`、`tensor_parallel_size = 2`，起 8 个 EngineCore，共 8 份 Scheduler；打开 `enable_expert_parallel` 后，MoE 层跨 16 张卡做 all-to-all。SGLang 是把一个 TP 组再划分，所以要能整除；vLLM 是多起几份引擎，两个数相乘得到总卡数。

   </details>

5. 一个请求在 SGLang 的 PD 分离里从进入 P 到开始 decode 经过哪几个队列？其中哪一步对应[《PD 分离》](/prefill-decode-disaggregation.html)中 vLLM 的"匹配不等于就绪"？

   <details markdown="1"><summary>答案</summary>

   P 侧（默认的 `early` 策略）：Bootstrap Queue（与 D 握手、等 D 预分配）→ Waiting Queue（`PrefillAdder` 准入）→ forward → Transfer Queue（等传输完成）；D 侧：PreallocQueue（握手、预分配 KV）→ TransferQueue（等 KV 到达）→ waiting 组 `PrebuiltExtendBatch`（跳过 prefill 只填元数据）→ 并入 `running_batch` decode。"匹配不等于就绪"对应 D 侧的 PreallocQueue → TransferQueue：KV 已经分配、请求已经登记，但在传输完成前不能进 decode batch；vLLM 用 `WAITING_FOR_REMOTE_KVS` 状态表达同一件事。

   </details>

[^q0]: 五处结构性选择不同：（1）**进程与边界**——vLLM 一个调度器、N 个被动 worker、`SchedulerOutput` 跨进程；SGLang 每个 rank 一份相同的调度器、与 runner 同进程（第三章）；（2）**调度**——vLLM 单一 token 预算、无 prefill / decode 阶段、事后逐个抢占；SGLang 先 prefill 后 decode、`PrefillAdder` 用 `new_token_ratio` 预估准入、批量撤回带反馈（第四章）；（3）**KV**——块哈希表与 `ref_cnt` vs 基数树与 `lock_ref`（第五章）；（4）**执行**——backend 由 `Platform` 选一个 vs prefill / decode 可分别指定，CUDA Graph 一套配置 vs 两套（第六章）；（5）**PD 与网关**——`KVConnector` + 外部 proxy vs `disaggregation/` + 同仓库的 Rust 网关（第八、十章）。来源分三类：出发点（PagedAttention 的块 vs RadixAttention 的树）、定位（执行层 vs 带编排）、时间差（第十二章）。显出差别的工作负载：前缀共享度高的多轮 / agent 偏向 SGLang（记得打开看前缀的调度策略），已有外部编排的偏向 vLLM，大规模 MoE 两边都可达但 SGLang 集成度更高，异构硬件看芯片在哪边有现成支持（第十一章）。
[^q1]: 因为功能可以补、数据结构很难换。块哈希表决定了 vLLM 的命中粒度是整块、在役保护是 `ref_cnt`、驱逐是空闲队列 LRU、调度器只能看到"命中几块"、块可以带着哈希被序列化到另一个进程或机器；基数树决定了 SGLang 的命中粒度是 token、保护是 `lock_ref`、驱逐是无锁叶子按策略、调度器能看到命中长度与树的形状并据此排序（`lpm` / `dfs-weight`，要自己选）、多级缓存要在节点上再长出 `host_value` 与 `hash_value`。两边后来补的功能（vLLM 的 prefix caching、SGLang 的 `page_size`）都是在各自的结构上加的，没有换掉结构。
[^q2]: 为了让 Scheduler 与 ModelRunner 之间没有进程边界。代价是所有 rank 必须看到完全相同的输入（`RequestReceiver` 先广播请求再调度）、调度逻辑必须是确定性的（不能依赖本地时间、随机数或本地显存余量）、每个 rank 都花一份 CPU 做同样的决策并各维护一棵基数树。好处是 `ScheduleBatch` 直接变成 `ForwardBatch`、不用序列化和翻译，CPU 侧准备工作能与上一轮 GPU 执行紧密重叠（overlap scheduler 的 `FutureMap` 建立在这上面），DP attention 时每个 attention 组自带调度器也顺理成章。vLLM 反过来：只算一次、worker 完全被动、调度器不必关心确定性，代价是 `SchedulerOutput` 的序列化与 worker 侧的翻译层。
[^q3]: 时机、粒度、记忆三点不同。vLLM 的抢占是**事后**的——`schedule()` 给某个 running 请求分块失败那一刻触发；**逐个**的——每次弹出 `running` 尾部一个请求，再试；**无记忆**的——下一轮准入仍只看当前能否分到块。SGLang 的撤回是**事前**的——组 decode batch 前 `check_decode_mem()` 整体检查；**批量**的——`retract_decode()` 按策略排序后一次撤到够用为止，剩最后一个仍不够时 abort；**带反馈**的——撤回后 `new_token_ratio` 按实际已生成量重新估计并调高，接下来 `PrefillAdder` 收新请求更保守。两边被踢出的请求都回 waiting 重算，SGLang 已插入基数树的前缀仍可被命中。
[^q4]: 看一轮 batch 有没有"模式"。vLLM 的 `SchedulerOutput` 里每个请求只有"这一轮推进多少 token"，prefill 的 chunk 与 decode 的 1 token 在同一个 `token_budget` 里相加、混在同一个 forward 里，kernel 按每个请求的形态自己分路。SGLang 的 `ScheduleBatch` 有 `forward_mode`（`EXTEND` / `DECODE` 等），`get_next_batch_to_run()` 先尝试组 prefill batch、组不出才组 decode batch，两种 batch 走不同的 attention 路径与 CUDA Graph 配置，混批要显式打开 `enable_mixed_chunk`。前者预算模型只有一个旋钮，后者 prefill 与 decode 可以各选最优的 kernel 与 graph 策略但多一组开关。
[^q5]: 粒度上基数树更细：可以在任意长度命中（`page_size` > 1 时页对齐），命中长度与树形可以作为调度排序依据（`lpm` / `dfs-weight`），匹配一半的节点可以当场切分。1000 个 token 的前缀，SGLang 命中 1000 个，vLLM 命中 15 块 960 个。但同时到达的请求要另看：vLLM 的块在分配时就登记，同一步就能互相命中；SGLang 默认 `fcfs` 不能，要选看前缀的策略。代价：树的匹配、切分、锁、驱逐都在 CPU 上做（核心默认用 Rust 实现），前缀越多树越大，每个 TP rank 各维护一份。块哈希表按块取整、调度器只看到命中块数，但查找是 O(块数) 的哈希与查表，块带着哈希可以直接序列化给 `KVConnector`，PD 分离与分布式 KV 建立在这个可传递的单位上；SGLang 做多级缓存时要在树节点上再加 `host_value` 与 `hash_value`。详见[第五章](#五kv-cache块哈希表-vs-基数树)。
[^q6]: 因为"有没有阶段"这个选择在调度层与执行层各出现一次。SGLang 的 batch 自带 `forward_mode`，EXTEND 与 DECODE 是两种 batch，各走各的 kernel 与 CUDA Graph 配置（`cuda_graph_config.prefill` / `.decode`）是顺理成章的，所以 `--prefill-attention-backend` 与 `--decode-attention-backend` 可以不同；vLLM 的 batch 没有模式，一个 forward 里 prefill chunk 与 decode token 混在一起，只能由 `Platform` 选一个 backend、backend 内部按每个请求的形态分路（MLA backend 内部的 prefill / decode 两条路径就是这样），CUDA Graph 也只能用 `FULL_AND_PIECEWISE` 这种按 batch 形态自动选整图或分段图的方式。
[^q7]: 因为 SGLang 的 DP attention 不是再起几份引擎，而是对同一组 TP rank 的再划分：`attn_tp_size = tp_size / attn_dp_size / attn_cp_size`，所以 `tp_size` 必须能被整除；两者相等（每组 1 张卡）只是常见取法，不是要求。attention 层按组复制，FFN / MoE 层仍由整个 TP 组一起算，FFN 前要 gather、算完再 scatter 回各组。每个 rank 本来就有一份 Scheduler，分组后同组的做相同决策，不同组各排各的。vLLM 用多个独立的 EngineCore 实现 DP，各自有自己的 TP 组，DP 组之间只在 MoE 的 all-to-all 相遇，所以 `data_parallel_size` 与 `tensor_parallel_size` 是独立的两个数。详见[第七章第 2 节](#2-分叉deepseek-带来的那一组)。
[^q8]: vLLM 留给外部，SGLang 内置在 P、D 之间。vLLM 的 P 实例只知道自己的 KV 发没发完（`get_finished`）、D 实例只知道收没收到（`WAITING_FOR_REMOTE_KVS`），是否放行新请求由 proxy 看两边指标决定，仓库只给示例 proxy。SGLang 默认（`early`）让 P 侧请求先在 Bootstrap Queue 里与 D 握手、等 D 在 PreallocQueue 里**预分配到 KV** 才能进 Waiting Queue 被 `PrefillAdder` 准入，所以 D 满的后果是请求停在 bootstrap 阶段、不占 P 的 KV 池；设成 `prefill_complete` 则是 P 先算完，D 再分配，D 满时 KV 留在 P 上等。P / D 由 `sgl-router` 选出，用 `bootstrap_room` 配对。差别来自定位：vLLM 做被编排的执行层，SGLang 把编排的一部分收进仓库。
[^q9]: 主要机制已经一样：两边都编译语法，采样前用 bitmask 屏蔽不合法的 token，默认都先用 xgrammar，也都能做到思考段不约束、答案段才约束。论文里的 jump-forward（下一段只有一条路径时直接追加多个 token）从 SGLang v1.0.0 起去掉了。剩下的差别是后端清单和默认的回退顺序，属于时间差，不值得写进选型结论。详见[第九章](#九解码的扩展)。
[^q10]: **vLLM 是"一个调度器 + 块"，SGLang 是"N 个相同的调度器 + 树"。** 前者把状态做成可以序列化、可以跨进程与跨机器传递的单位——`SchedulerOutput` 跨进程、块带哈希走 `KVConnector`、实例被外部编排；后者把状态做成调度器直接看见、直接利用的结构——基数树决定排序、`lock_ref` 保护在役前缀、调度与执行同进程、多级缓存也长在这棵树上。prefill / decode 有无阶段、抢占还是撤回、attention 的 DP 是再划分还是多起几份，大多是这句话的推论。
