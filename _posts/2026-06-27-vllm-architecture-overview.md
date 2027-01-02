---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（03）：vLLM 设计理念与整体架构
subtitle: "vLLM: Design Principles and Overall Architecture"
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-28
date: 2026-06-27
---

> **更新 @2026-12-25**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：文件路径、类名和函数名以 vLLM v0.35.0（tag `4cc0dd4`）为准。文中说的 V1 是引擎的架构和源码目录 `vllm/v1/`，不是一个可以选的旧版本：更早的 V0 引擎在 v0.11.0 就删掉了。

[《为什么 LLM Serving 比传统 DL 推理难？》](/why-llm-serving-is-hard.html)说明了难在哪，[《如何衡量一个 LLM Serving 系统？》](/how-to-measure-llm-serving.html)给出了尺子。从这一篇开始看 vLLM 本身。

这一篇相当于 vLLM 的概要设计，只看最上面一层（L0）：和哪些系统打交道，由哪些模块组成，模块放在哪些进程里，彼此怎样配合。每个模块只看它对外的样子，里面怎样实现，由后面各篇逐个打开。看模块之前，先讲 vLLM 想达到什么目标、按什么理念设计，后面的架构都是从这里来的。

> **vLLM 按什么理念设计？[^q0] 由哪些模块组成，各自管什么、不管什么？[^q1] 决定「算什么」的部分和「执行计算」的部分怎样分开，一个请求又怎样穿过它们？[^q2]**

## 一、总览：用 4+1 视图看同一个系统

### 1. 4+1 视图：同一批东西，换五个角度看

要把一个系统说清楚，得回答好几个问题：有哪些模块，跑在哪些进程里，代码在哪，怎样放到机器上，请求来了怎样流动。一张图装不下。

软件架构里有一套现成的办法，叫 Kruchten 4+1 视图。前四个视图看的是**同一批模块**，各换一个角度；最后一个用真实的请求把它们串起来：

| 视图 | 从什么角度看 | 回答什么 |
|---|---|---|
| **逻辑视图** | 职责和调用关系 | 有哪些模块，各管什么 |
| **进程视图** | 进程和线程 | 模块跑在哪，彼此怎样通信 |
| **开发视图** | 源码目录和编译产物 | 设计怎样落到代码仓，去哪读代码，装到机器上的是什么 |
| **部署视图** | GPU 和机器 | 单卡、多卡、多机各起几个进程 |
| **场景视图（+1）** | 一个请求的生命周期 | 一个请求从进入到返回，依次经过哪些模块、跨过哪些进程、传递什么数据 |

Table: 4+1 视图各回答什么问题

「+1」不引入新东西。它沿着时间走一遍真实的请求，检查前四张图能不能对上：每一跳传的是什么，跨了哪道进程边界，落在哪张卡上。

这五个视图看的都是系统里面。画它们之前，先要知道系统外面有什么，所以[第二章](#二系统上下文vllm-和周围的系统)先画一张**系统上下文图**：把 vLLM 当成一个黑盒，看它和谁打交道，各自负责什么。

### 2. 本篇的主线：先看边界和设计理念，再看五个视图

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看边界和设计理念，再看模块怎样分、怎样配合、放在哪，最后跟着一个请求走一遍
flowchart TB
    C2["<b>系统上下文（第二章）</b><br/>• vLLM 和哪些系统打交道<br/>• 各自负责什么"]
    C3["<b>设计目标与理念（第三章）</b><br/>• 三个目标：不浪费显存、不浪费 GPU 时间、跟得上变化<br/>• 五条理念：各针对什么问题，付出什么代价"]
    subgraph G0["逻辑视图：有什么，怎样配合（第四、五章）"]
        direction LR
        V0["<b>分层与模块（第四章）</b><br/>• 三层架构：Frontend、Engine、Worker<br/>• 每个模块收什么、存什么、交出什么"]
        V1["<b>模块怎样配合（第五章）</b><br/>• 一个循环：schedule → execute → update<br/>• 两个平面：控制面做决定，数据面做计算<br/>• 四个域：请求、调度、显存、模型<br/>• 插件化：换模型、换硬件，不改核心"]
        V0 -- "认识了模块，再看调用" --> V1
    end
    subgraph G1["同一批模块：跑在哪，代码在哪，怎样部署（第六到八章）"]
        direction LR
        V2["<b>进程视图（第六章）</b><br/>• 三类进程：API Server、EngineCore、Worker<br/>• 两道边界：各隔开什么，传什么消息"]
        V3["<b>开发视图（第七章）</b><br/>• 目录怎样组织，依赖朝哪个方向<br/>• 编译出什么"]
        V4["<b>部署视图（第八章）</b><br/>• 进程数怎样算<br/>• 四种常见配置：从单卡到多机"]
        V2 --> V3 --> V4
    end
    SC["<b>场景视图（第九章）</b><br/>• 启动<br/>• 一个请求从进门到出门"]
    C2 -- "边界之内，按什么原则设计" --> C3
    C3 -- "理念落成分层和模块" --> G0
    G0 -- "放进进程、目录和机器" --> G1
    G1 -- "跟着一个请求走一遍" --> SC
    classDef out fill:#f5f5f5,stroke:#616161
    classDef view fill:#eef5ff,stroke:#5880b4
    classDef code fill:#fff8e1,stroke:#f9a825
    classDef sc fill:#eff9f4,stroke:#4b9477
    class C2,C3 out
    class V0,V1 view
    class V2,V3,V4 code
    class SC sc
```

### 3. 本文的章节安排

| 章 | 视图 | 内容 |
|---|---|---|
| 二 | 系统上下文 | vLLM 和哪些系统打交道，谁发起、交互什么<br/>每条边界两边各负责什么 |
| 三 | 设计目标与理念 | 三个目标：不浪费显存、不浪费 GPU 时间、跟得上变化<br/>五条理念：针对什么问题，怎样体现在架构上，付出什么代价 |
| 四 | 逻辑视图（上） | L0 总图<br/>Frontend、Engine、Worker 三层和共用模块，每个模块一张图 |
| 五 | 逻辑视图（下） | 一步里谁调用谁<br/>控制面与数据面的分离<br/>核心数据对象的四个域<br/>插件化：扩展点和两种替换方式 |
| 六 | 进程视图 | 三类进程和里面的线程<br/>两道边界上的消息 |
| 七 | 开发视图 | 代码仓的目录组织<br/>三层、两个平面、三类进程落在哪些目录<br/>目录之间的依赖<br/>源码编译成什么 |
| 八 | 部署视图 | 进程数怎样算<br/>四种常见配置，各一张图<br/>多起几个 API Server |
| 九 | 场景视图（+1） | 启动<br/>处理一个请求：通用流程，再代入一个例子<br/>同一个请求在各处的对象 |
| 十 | 本文小结 | 五条理念对照架构<br/>后面每一篇打开哪个模块 |
| 十一 | 自测 | 10 道题 |

Table: 本文的章节安排

## 二、系统上下文：vLLM 和周围的系统

一次 `vllm serve` 启动的是**一个实例**：一组进程，带着若干张 GPU，服务一个基础模型。这一章把这个实例当成黑盒，只看它和外面的关系。

### 1. 上下文图：谁找谁，传什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：vLLM 的系统上下文：箭头从发起的一方指向被调用的一方，线上写传什么
flowchart TB
    U["<b>应用、Agent</b><br/>• 组织对话<br/>• 执行工具"]
    G["<b>Gateway / Router</b><br/>• 多个实例之间选一个<br/>• 限流"]
    D["<b>部署平台</b><br/>• 启停、扩缩容"]
    P["<b>监控系统</b><br/>• Prometheus 等"]
    V["<b>一个 vLLM 实例</b><br/>• 收请求，流式返回<br/>• 调度、管理 KV、驱动 GPU"]
    M["<b>模型仓库</b><br/>• 权重、tokenizer、chat template<br/>• LoRA adapter"]
    K["<b>外部 KV 存储（可选）</b><br/>• 几个实例共用"]
    V2["<b>另一个 vLLM 实例（可选）</b><br/>• PD 分离：Prefill、Decode 各一个"]
    U -- "HTTP 请求" --> G
    G -- "转发 HTTP 请求" --> V
    D -- "启动参数<br/>探测 /health" --> V
    P -- "定时拉取 /metrics" --> V
    V -- "启动时读权重<br/>运行时加载 LoRA" --> M
    V -- "存取 KV" --> K
    V <-- "传 KV" --> V2
    classDef own fill:#eef5ff,stroke:#5880b4
    classDef ext fill:#f5f5f5,stroke:#616161
    class V,V2 own
    class U,G,D,P,M,K ext
```

**说明**：

- **箭头表示谁发起**，不是数据往哪流。例如监控指标是监控系统定时来**拉**的，vLLM 不往外推；权重是 vLLM 启动时自己去读的。LoRA adapter 也由 vLLM 去读，但不只在启动时：运行中可以经 `POST /v1/load_lora_adapter` 加载新的，或者由 LoRA resolver 插件按请求里的名字去找，见[《multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html#4-动态加载)。
- **Gateway 不是必需的**。只有一个实例时，应用可以直接连 vLLM。
- **另一个 vLLM 实例也在边界外面**。每个实例有自己的调度和显存，两边只传 KV。

### 2. 边界：各自负责什么

| 外部系统 | 谁发起 | 交互什么 | vLLM 负责 | 对方负责 |
|---|---|---|---|---|
| 应用、Agent | 对方 | HTTP 请求，兼容 OpenAI API | 生成文本，从输出里解析出 `tool_calls` | 组织对话，执行工具 |
| Gateway / Router | 对方 | 转发来的请求 | 处理发到本实例的请求 | 选实例、限流 |
| 部署平台 | 对方 | 启动参数、`/health` | 报告自己是否健康 | 启停、扩缩容 |
| 模型仓库 | vLLM | 启动时读权重、tokenizer、chat template；LoRA adapter 启动时或运行中加载 | 加载，切分到各张卡 | 存放，管理版本 |
| 外部 KV 存储 | vLLM | KV | 决定存什么、取什么 | 保存 |
| 另一个 vLLM 实例 | 两边都可能 | KV | 把 KV 送出去，或接进来 | 同左 |
| 监控系统 | 对方 | 定时拉取 `/metrics` | 提供指标 | 采集、存储、告警 |

Table: vLLM 和每个外部系统的边界

有两条边界容易想错：

- **工具由 Agent 执行，不由 vLLM 执行**。vLLM 做两件事：把工具的定义写进 prompt；把模型写出的调用解析成 `tool_calls`，返回给 Agent。Agent 执行完，再带着结果发一次新请求。v0.35.0 的 Responses API 有一个默认不开的例外，见[《从 token 到响应》](/tokens-to-response-output-parsing.html#5-工具由谁执行)。
- **KV 可以离开实例，请求怎样分配仍由外面决定**。共享 KV 时，KV 存到外部存储，几个实例都能取；PD 分离时，做 Prefill 的实例把 KV 传给做 Decode 的实例。vLLM 只管送出和接入，请求发给哪个实例由 Router 决定。

对外的接口不只有生成文本。vLLM 也支持 Embedding、Classification 和 Rerank 模型（`/v1/embeddings`、`/classify`、`/v1/rerank`）。它们走同一套流程，区别是不用一步步生成，算完就返回结果。本系列只讲生成。

## 三、设计目标与五条理念

### 1. 目标：不浪费显存和 GPU 时间，还要跟得上变化

大模型推理最贵的是 GPU。vLLM 要让一组 GPU 又快又稳地服务尽量多的请求，并且一直用得上新的模型和硬件，要守住三个目标：

1. **不浪费显存**。每个请求都要在显存里存一份 KV Cache，权重和激活的预留之外，剩下的显存都切成块放它。碎片和多余的预留越少，同时能服务的请求越多。
2. **不浪费 GPU 时间**。一步里有几十上百个请求一起算，GPU 空等 1 ms，它们全都多等 1 ms。所以 CPU 那边的调度、准备输入和处理输出，不能让 GPU 停下来等。
3. **跟得上变化**。模型、硬件和优化方法一直在换，不能每加一样就重写一遍。vLLM 自己吃过这个亏：V0 的功能各自开发，越来越难放到一起用。V1 因此重写了调度、KV 管理、Worker、采样和 API Server，定下的目标是代码简单、模块化，CPU 开销接近零，关键优化合进同一套架构，并且默认打开，见 [V1 的发布文章](https://vllm.ai/blog/2025-01-27-v1-alpha-release)。

对照论文、发布文章和源码，vLLM 的做法可以归纳成五条理念（这是本文的归纳，不是官方列的清单）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：三个目标和五条理念：前三条都要靠理念四，理念五专管跟上变化
flowchart TB
    T1["目标：不浪费显存"]
    T2["目标：不浪费 GPU 时间"]
    T3["目标：跟得上变化"]
    P1["<b>理念一：像操作系统管内存那样管显存</b><br/>• 切成 block，用多少分多少<br/>• 相同的开头共用"]
    P2["<b>理念二：不让 GPU 等 CPU</b><br/>• 进程隔离、异步调度、增量传输"]
    P3["<b>理念三：调度任务统一抽象成 token 数</b><br/>• 一套调度支持多种优化"]
    P4["<b>理念四：控制面与数据面分离</b><br/>• 决定在 CPU，计算在 GPU<br/>• 之间只传 id 和数量"]
    P5["<b>理念五：核心稳定，变化留在接口后面</b><br/>• 换模型、硬件、部署方式<br/>• 主循环不用改"]
    T1 --> P1
    T2 --> P2
    T2 --> P3
    T3 --> P3
    T3 --> P5
    P1 -- "block 只是一个编号" --> P4
    P2 -- "两边才能同时干活" --> P4
    P3 -- "调度只算数量" --> P4
    P3 ~~~ P5
    classDef goal fill:#f5f5f5,stroke:#616161
    classDef idea fill:#eef5ff,stroke:#5880b4
    classDef base fill:#eff9f4,stroke:#4b9477
    class T1,T2,T3 goal
    class P1,P2,P3 idea
    class P4,P5 base
```

下面每一条都按同样的顺序讲：针对什么问题，理念是什么，怎样体现在架构上，付出什么代价。

### 2. 理念一：像操作系统管内存那样管显存

**问题**：一个请求会生成多长，事先不知道。早先的系统按最大长度给每个请求预留一整段连续的显存，大半空着，别的请求又用不了。vLLM 2023 年[发布时](https://vllm.ai/blog/2023-06-20-vllm)说，当时的系统因此浪费 60%–80% 的 KV 显存。

**理念**：操作系统早就遇到过同样的问题：程序要多少内存，事先也不知道。它的办法是分页：内存切成固定大小的页，用到了才分配，物理上不必相邻，几个进程可以共用一页。vLLM 把这一套搬到显存上，叫 **PagedAttention**，页在这里叫 **block**：

![按最大长度预留与按 block 分页的对比：同样 24 格显存，前者 R3 进不来，后者还剩 3 个空闲 block](/img/in-post/vllm-architecture-overview-paging.svg)

**说明**：

- **用多少分多少**。每个请求浪费的，最多是最后一个 block 里没写满的那几格。同一篇发布文章给出的浪费比例是 4% 以下。
- **共用就是写同一个编号**。R1、R2 的开头相同，两张表都写 block 1，不用复制，也不用重算。Prefix Cache 就是这样来的。
- **图上每个 block 放 4 个 token，是为了好画**。v0.35.0 默认放 64 个。

> [!NOTE] 为什么叫 PagedAttention，不叫 Paged KV Cache
>
> 因为它包含两个部分，缺一不可：
>
> - **存储**：KV Cache 切成固定大小的 block，按需分配，逻辑上连续，物理上不连续。block 里放的就是 K 和 V，没有别的东西。
> - **计算**：普通的 Attention kernel 要求 K、V 是一整段连续的数组。分了 block 以后，要换成认得 block 表的 kernel，它按表里的编号算出地址，直接到各个 block 里读，不用先把 K、V 拼到一起。

**体现在架构上**：Engine 层有专门的模块管 block，像操作系统的内存管理器。它记着每个请求占哪些 block、每个 block 有几个请求在用。block 不够时，让一个请求退出来，以后重算；也可以把 KV 挪到显存以外，像内存换出到磁盘。

**代价**：

- Attention kernel 要专门写，现成的不能直接用。
- 每一步都要查账、记账，这部分时间花在 CPU 上，所以理念二「不让 GPU 等 CPU」更加重要。

和操作系统逐项对照，见[《KV Cache》](/kv-cache-memory-core.html#2-block-table和操作系统的页表对照)。

### 3. 理念二：不让 GPU 等 CPU

**问题**：GPU 每算一步，CPU 都有一堆事要做：收 HTTP 请求、tokenize、调度、准备输入、把结果还原成文本。这些事如果和 GPU 排成一队，GPU 就得等。vLLM 团队在 [v0.6.0 的发布文章](https://vllm.ai/blog/2024-09-05-perf-update)里给过一组优化之前的数字，Llama-3-8B 跑在单张 H100 上：

| 时间花在哪 | 占比 |
|---|---:|
| HTTP 服务 | 33% |
| 调度 | 29% |
| **GPU 计算** | **38%** |

Table: vLLM v0.6.0 优化之前，Llama-3-8B 在单张 H100 上的时间分布

GPU 越快，一步越短，CPU 这部分就越显眼。

**理念**：CPU 的活不能占用 GPU 的时间。办法有三个：

1. **进程隔离**：文本处理放到单独的进程，不和调度抢 GIL。
2. **异步调度**（Async Scheduling）：GPU 在算第 N 步时，CPU 同时排第 N+1 步。
3. **增量传输**：Worker 留着每个请求的状态，每步只传变化的部分。

![让 GPU 不等 CPU 的三个办法：进程隔离、异步调度、增量传输，各自的之前与之后](/img/in-post/vllm-architecture-overview-cpu-gpu.svg)

**说明**：

- **进程隔离**。Python 有 GIL，一个进程里同一时刻只有一个线程在执行 Python 代码。图中来了一个新请求，tokenize 占了 6 ms，第 2 步的调度只能往后推，GPU 空等 9 ms。分到两个进程以后，tokenize 再慢也不影响调度，GPU 只等调度自己的 3 ms。
- **异步调度**。剩下的这 3 ms，靠提前排下一步省掉：每步从 13 ms 降到 10 ms。上一步的结果还没出来，下一步怎么排，见[第五章第 2 节](#2-控制面与数据面过界的是-id数量和参数)。
- **增量传输**。每步都传全量，要重复打包、发送几千个 token id，请求越长越慢。Worker 记下这些以后，后面每步只要告诉它「R1 再算 1 个 token」；写满一个 block 时，再加上新分到的 block id。

**体现在架构上**：Frontend 是单独的进程；EngineCore 只管调度和执行；Worker 里每个请求留一份状态。

**代价**：

- 多一次进程间通信；进程多了，启动和排查故障也更复杂。文本都留在 API Server，EngineCore 看不到，要看文本才能做的决定，只能跨进程通知它，见下面的案例。
- 排下一步时，还不知道上一步采样出了什么。如果恰好是结束符，下一步就多算了一个 token，要丢掉。
- Worker 留的状态是副本，必须一直和 Engine 层对得上。

> [!NOTE] 案例：命中 stop 字符串，要跨进程发 ABORT
>
> Agent 在请求里设了 `stop: ["观察："]`，要求模型写到这里就停，由 Agent 去执行工具：
>
> 1. EngineCore 每步只看到新的 token id，它不把 id 还原成文本。
> 2. API Server 还原出「行动：查天气 观察：」，发现命中了 `stop`，把前面的文本返回给用户。
> 3. 模型自己还没说完，EngineCore 会接着算，写出编造的「今天晴，25 度……」。所以 API Server 要发一条 ABORT，让它停下，释放占着的 block。
> 4. ABORT 到达之前，GPU 可能已经多算了一步，多出来的 token 丢掉。
>
> 如果文本处理和调度在同一个进程，命中后就能直接结束请求，不用发消息，但每步都要在调度的进程里还原文本，占用调度的时间。SGLang 选的是这一种，见[《vLLM 与 SGLang》](/vllm-vs-sglang.html#2-sglang每个-tp-rank-一份调度器)。

### 4. 理念三：调度任务统一抽象成 token 数

**问题**：Prefill 一次算几千个 token，Decode 一次算 1 个，看上去是两种工作。再加上长 prompt 要切开、前缀有现成的 KV、投机解码一次验证好几个，如果每种情况各写一套调度，就很难放到一起用。

**理念**：不管是哪种调度任务，在 Scheduler 看来都是「这个请求还有几个 token 没算」。一步的调度结果，核心就是一个字典 `{request_id: num_tokens}`。各种情况只是数字不同：

| 情况 | 例子 | 这一步的数字 |
|---|---|---|
| Prefill | prompt 有 2050 个 token | `{R1: 2050}` |
| Decode | 每步生成 1 个 | `{R1: 1}` |
| Chunked Prefill | prompt 有 32000 个 token，一步最多算 8192 个 | `{R1: 8192}`，剩下的以后再算 |
| Prefix Cache 命中 | prompt 有 2050 个 token，前 1984 个有现成的 KV | `{R1: 66}` |
| Speculative Decoding | 猜了 3 个，连同上一步的 1 个一起验证 | `{R1: 4}` |
| 混在一起 | R1 在 Decode，R2 在验证，R3 在 Prefill | `{R1: 1, R2: 4, R3: 2050}` |

Table: 各种情况都变成「这一步算几个 token」

**体现在架构上**：Scheduler 只有一个，里面没有 Prefill 阶段和 Decode 阶段。这些优化走的是同一套流程，可以叠加；Chunked Prefill 和 Prefix Cache 默认就开着。

**代价**：Prefill 和 Decode 挤在同一步里，长 prompt 会让别人的那一步变慢。限制每步的 token 总数能缓解，彻底分开要靠 PD 分离，见[《PD 分离》](/prefill-decode-disaggregation.html)。

### 5. 理念四：控制面与数据面分离

**问题**：推理里有两类工作，要求正好相反。决定「算什么」要灵活，要看到所有请求，改得又勤；「执行计算」要快，要贴着显存。写在一起，两边都做不好。

**理念**：把它们分成两半，中间只传很小的消息。

- **控制面**在 CPU 上，决定算什么，只处理 id 和数量。
- **数据面**在 GPU 上，执行计算，只处理张量。

前三条理念都要靠它：block 对控制面来说只是一个编号，所以分配和共用都不用搬数据；两边分开了，才能同时干活；调度只算数量，所以不用关心模型长什么样。

**体现在架构上**：这是整个架构最重要的一条分界。Frontend 层和 Engine 层是控制面，Worker 层是数据面。五个视图里都看得到它，[第五章第 2 节](#2-控制面与数据面过界的是-id数量和参数)专门讲。

**代价**：

- 同一件事记了两份，控制面有元数据，数据面有实物，必须一直对得上。
- CPU 排一步比 GPU 算一步还慢时，控制面就成了瓶颈。

### 6. 理念五：核心稳定，变化留在接口后面

**问题**：新模型、新芯片、新的部署方式不断出现。如果每来一个都要改主循环和调度，代码很快就改不动了。

**理念**：主循环和 Scheduler 不认识具体的模型、硬件和部署方式，只认接口。变化都留在接口后面：

- **接口统一**。所有模型的构造函数参数都一样，引擎不用知道自己在建哪种模型。
- **配置只有一份**。所有启动参数汇成一个配置对象，传给每个模块，各取所需。加一个只和执行有关的选项，中间各层的代码都不用改。
- **可以从外面加**。新的模型和硬件能装成单独的 Python 包，不改 vLLM 的源码。

用设计模式的说法，这是**依赖倒置**加**策略模式**：`EngineCore.step()` 的流程固定，它调用的 Scheduler、Executor 是抽象类，具体用哪个实现由配置决定。

> [!NOTE] Java 经验参照：策略模式与模板方法
>
> 「流程固定，步骤可换」也像模板方法（Template Method），区别在怎样换：
>
> - **模板方法靠继承**：父类写好流程，子类重写其中几步。
> - **策略模式靠组合**：流程写在一个类里，可换的部分是它持有的对象，类似 Spring 按配置注入接口的实现。EngineCore 是这一种，换 Executor 不需要写 EngineCore 的子类。
>
> vLLM 里也有模板方法，只是在局部：`Executor` 基类写好了 `compile_or_warm_up_model()`（启动时预热模型），里面调用 `collective_rpc()`；怎样把调用发给 Worker，由单进程、多进程、Ray 等子类各自实现。

**体现在架构上**：模型和硬件可以做成插件，拉起 Worker 的方式、调度策略、KV 存到哪、Attention 怎样算也都可以替换，[第五章第 4 节](#4-插件化在扩展点上换实现)讲每一处怎样换。

**代价**：

- 多一层抽象。为了性能，有些模型和硬件仍要写专门的 kernel，见[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)和[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)。
- 每个模块都依赖完整的配置对象，单独测试一个模块时，也要先造出一份配置。

## 四、逻辑视图（上）：分层与模块

### 1. L0 总图：三层，加一组共用模块

![vLLM 的 L0 总图：Frontend 层、Engine 层、Worker 层，各层共用的模块，以及最下面的第三方库、GPU 计算软件栈和硬件，每个模块标出由哪一篇打开](/img/in-post/vllm-architecture-overview-modules.svg)

**说明**：

- **Frontend 层**面对用户。它把文本变成 token id 交给 Engine 层，再把新的 token id 变回文本。
- **Engine 层**做决定：这一步给哪些请求算，各算几个 token，KV 放在哪。它只用 CPU，不碰张量。
- **Worker 层**做计算。每张 GPU 一份，按 Engine 层的安排跑模型，采样出下一个 token。
- **上面两层是控制面，下面一层是数据面**。这是全图最重要的一条分界，[第五章第 2 节](#2-控制面与数据面过界的是-id数量和参数)专门讲。
- **虚线框不是 vLLM 的**，由别人提供，vLLM 负责选用和调用。从上到下三层，下面两层和[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html#第一张图架构视图)里的分法一致：
  - **第三方库**：例如 Attention Backend 是 vLLM 的接口，真正的 kernel 可以来自 FlashAttention。
  - **GPU 计算软件栈**：把 kernel 交给 GPU 执行，在卡之间传数据。换一家硬件，这一层就换一套，例如 AMD 用 ROCm，昇腾用 CANN。
  - **硬件基础设施**：计算、网络、存储。
- **蓝字是文章名**。后面每一篇，都是打开图上的一个或几个框。

### 2. Frontend 层：文本和 token id 互相转换

从这里开始逐层看模块。每一层先用一张表看全，再逐个打开。表里的「└」表示这个模块属于上面那一个，例如 Renderer 是 AsyncLLM 里的一个对象。

| 模块 | 管什么 | 收什么 | 交出什么 | 长期存着什么 |
|---|---|---|---|---|
| **API Server** | HTTP 接口，SSE 流式返回 | HTTP 请求 | HTTP 响应 | 每个连接的状态 |
| **LLM** | 离线接口，一次收一批 prompt | Python 调用 | 一批完整结果 | 无 |
| **AsyncLLM** | 把里面四个对象串起来，等结果 | token id、采样参数 | 一个请求的 `RequestOutput` 流 | 每个请求一个队列 |
| └&nbsp;**Renderer** | chat template、tokenize、处理图片等输入 | messages | token id | tokenizer、chat template |
| └&nbsp;**InputProcessor** | 校验采样参数，打包 | token id、采样参数 | `EngineCoreRequest` | 无 |
| └&nbsp;**EngineCoreClient** | 和 EngineCore 收发消息 | `EngineCoreRequest` | `EngineCoreOutputs` | 连接 |
| └&nbsp;**OutputProcessor** | detokenize、stop 字符串检查、整理 logprobs | `EngineCoreOutputs` | `RequestOutput` | 每个请求已还原到哪里 |

Table: Frontend 层的模块

**不归它管**：什么时候算、先算谁。请求交出去以后，它只等结果。

#### 2.1 API Server 与 `LLM`：两个入口

![API Server 与 LLM 两个入口：在线走 AsyncLLM，离线走 LLMEngine，后面是同一个 EngineCore](/img/in-post/vllm-architecture-overview-m-entry.svg)

**说明**：

- **在线用 API Server**。它提供 OpenAI 格式的 HTTP 接口，经 SSE 一小段一小段地返回。
- **离线用 `LLM`**。在 Python 脚本里直接调用，一次交一批 prompt，全部算完再返回。
- **后面是同一个引擎**。InputProcessor、OutputProcessor 和 EngineCore 都一样，只是一个异步、一个同步。后面都以在线服务为例。

#### 2.2 AsyncLLM：发出去，再收回来

![AsyncLLM 里的两类协程和队列：output_handler() 收回一批，按请求放进各自的队列；每个 generate() 只等自己的队列](/img/in-post/vllm-architecture-overview-m-asyncllm.svg)

**说明**：

- **它自己不做重活**，只把 InputProcessor、EngineCoreClient、OutputProcessor 串起来。这三个对象和 Renderer 都由它创建。
- **发：每个请求一个协程**。`generate()` 把请求发出去，然后等自己的队列。
- **收：所有请求共用一个协程**。EngineCore 每算完一步，把这一步所有请求的新 token 打成一批发回来。`output_handler()` 收下这一批，还原成文本，再按请求放进各自的队列。
- **取：各等各的**。R1 的队列里有了「很好」，R1 的 `generate()` 就醒来，把它返回给客户端。R3 的队列还空着，它就继续等，不影响别人。

所以同时有 100 个请求，就有 100 个 `generate()`、100 个队列，`output_handler()` 仍然只有 1 个。这个队列在源码里叫 `RequestOutputCollector`，只留一个位置：上一份还没取走，新的就和它合成一份。

两类协程怎样配合，见[《从 token 到响应》](/tokens-to-response-output-parsing.html#1-两类协程的分工)。

#### 2.3 Renderer 与 InputProcessor：对话变成 token id

![一段对话经 Renderer 拼成 prompt、切成 token id，再由 InputProcessor 打包成 EngineCoreRequest](/img/in-post/vllm-architecture-overview-m-input.svg)

**说明**：

- **Renderer 管内容**：套 chat template 把对话拼成一段文本，再 tokenize。
- **有图片时，Renderer 只做 CPU 上的预处理**：把图片变成像素张量，并在 token id 里留好占位。真正看图的神经网络（ViT）在 Worker 的 GPU 上跑，见[《从 messages 到 token》](/messages-to-tokens-chat-template.html#3-图片在-cpu-上变成像素在-gpu-上变成向量)。
- **InputProcessor 管请求**：校验采样参数，检查长度，打包成 `EngineCoreRequest`。
- 过了这一步，后面就没有文本了，只有 token id；有图片时，再加上像素张量。

**两张容易混的表**。文本变成 token id，查的是 tokenizer 词表。模型拿到 token id 以后，还要查另一张表，把它换成向量，那是 Embedding 表。两张表用同一套 token id 编号，但不是一回事：

| | tokenizer 词表 | Embedding 表 |
|---|---|---|
| 存什么 | 文字片段 ↔ token id，例如 `true` ↔ 1866（Qwen2.5 的编号） | token id → 向量，例如 1866 → 一行几千个浮点数 |
| 来自哪里 | tokenizer 文件 | 模型权重的一部分，训练得到 |
| 放在哪 | 控制面，CPU 内存 | 数据面，Worker 的显存 |
| 谁用它 | Renderer、OutputProcessor；还有 [StructuredOutputManager](#34-structuredoutputmanager哪些-token-可以选)，它要知道每个 token 是什么文字，才能判断合不合法 | Model，forward 的第一步 |

Table: tokenizer 词表和 Embedding 表

本文说「词表」，都指 tokenizer 词表。

每一步的细节，见[《从 messages 到 token》](/messages-to-tokens-chat-template.html#1-渲染流水线)。

#### 2.4 EngineCoreClient：和 EngineCore 收发消息

![EngineCoreClient 的三种实现：同进程直接调用、经 ZMQ 连一个 EngineCore、经 ZMQ 连多个并挑空的](/img/in-post/vllm-architecture-overview-m-client.svg)

**说明**：

- **AsyncLLM 不用管 EngineCore 在哪**。同一个进程、另一个进程、有几个，都由 EngineCoreClient 处理。
- **DP 时它兼做负载均衡**。每个 DP rank 有自己的 EngineCore，`DPLBAsyncMPClient` 按排队情况挑一个。

#### 2.5 OutputProcessor：token id 变回文本

![OutputProcessor 给每个请求记着已经还原的文本：R1 新增两个字，R2 命中 stop 字符串](/img/in-post/vllm-architecture-overview-m-output.svg)

**说明**：

**1、每个请求一份状态：文本还原到哪里，有没有剩半个字符。**

tokenizer 切的是字节，不是字。例如红包表情 🧧 有 4 个字节，在 Qwen2.5 的 tokenizer 里是两个 token：第一个 token 到了，只有前 3 个字节，还拼不出字，要先记下来，等下一个。见[《从 token 到响应》](/tokens-to-response-output-parsing.html#1-一个字跨两个-token)。

**2、`stop` 字符串在这里检查。**

它是用户指定的一段文本，要还原成文本才找得到，而 EngineCore 只看得到 token id。命中后要发一条 ABORT，否则 EngineCore 会一直算下去，直到模型输出结束符或达到 `max_tokens`，过程见[理念二「不让 GPU 等 CPU」的案例](#3-理念二不让-gpu-等-cpu)。

**3、结束符不用这样。**

它本身就是一个 token，EngineCore 自己能判断。什么时候会用 `stop` 字符串，见[《从 token 到响应》](/tokens-to-response-output-parsing.html#2-stop-字符串要提前扣住)。

### 3. Engine 层：每一步都由它决定

| 模块 | 管什么 | 收什么 | 交出什么 | 长期存着什么 |
|---|---|---|---|---|
| **EngineCore** | 主循环 `step()` | `EngineCoreRequest` | `EngineCoreOutputs` | 里面的几个模块 |
| └&nbsp;**Scheduler** | 这一步给哪些请求算，各算几个 token | 新请求、上一步的结果 | `SchedulerOutput` | 所有请求的状态 |
| 　└&nbsp;**KVCacheManager** | 给请求分配和回收 KV block，查 Prefix Cache | 请求、要几个 token 的位置 | block id | 每个 block 的元数据 |
| 　└&nbsp;**KVConnector** | 到显存以外找 KV、存 KV | 请求 | 能取回多少、该存哪些 | 由具体实现决定 |
| └&nbsp;**StructuredOutputManager** | 算出这一步哪些 token 符合语法 | grammar、已生成的 token | bitmask | 编译好的 grammar |
| └&nbsp;**Executor** | 拉起 Worker，把一步交给它们，收回结果 | `SchedulerOutput` | `ModelRunnerOutput` | Worker 的连接 |

Table: Engine 层的模块

**不归它管**：怎样算。模型是什么结构、用哪个 kernel，它都不知道。

#### 3.1 EngineCore：主循环

![EngineCore 的一步循环：schedule、execute、update；execute 在源码里拆成 execute_model() 和 sample_tokens() 两次调用](/img/in-post/vllm-architecture-overview-m-enginecore.svg)

创建时，它依次建好三样东西，顺序不能换：

```python title='EngineCore 的构造（简化）'
# vllm/v1/engine/core.py
class EngineCore:
    def __init__(self, vllm_config, executor_class, ...):
        # 1. Executor：拉起 Worker，加载权重
        self.model_executor = executor_class(vllm_config)

        # 2. 量出剩余显存，让 Worker 分配 KV Cache
        kv_cache_config = self._initialize_kv_caches(vllm_config)

        # 3. Scheduler：知道有多少 block，才能开始分配
        Scheduler = vllm_config.scheduler_config.get_scheduler_cls()
        self.scheduler = Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            ...
        )
```

之后反复调用 `step()`：

```python title='EngineCore.step()（简化）'
# vllm/v1/engine/core.py
def step(self):
    # 1. schedule：排出这一步，谁算、算几个、用哪些 block
    scheduler_output = self.scheduler.schedule()

    # 2a. execute：交给 Worker 去跑 forward，不等它跑完
    future = self.model_executor.execute_model(scheduler_output, non_block=True)

    # 2b. execute：趁 GPU 在算，CPU 算好语法 bitmask
    grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)

    # 2c. execute：等 Worker 把 forward 提交给 GPU，再让它采样
    model_output = future.result()
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)

    # 3. update：用结果更新请求状态，得到要发回 Frontend 的 token id
    self._process_aborts_queue()
    return self.scheduler.update_from_output(scheduler_output, model_output)
```

**说明**：

- **一步循环是三步**：schedule 排出这一步，execute 交给 Worker 执行，update 用结果更新请求状态。
- **execute 在源码里拆成两次调用**：`execute_model()` 跑 forward，`sample_tokens()` 采样。拆开是为了让算 bitmask 和 forward 同时进行：bitmask 要到采样时才用，不必让 forward 等它。
- **先处理 ABORT，再更新状态**。GPU 在算的时候，客户端可能已经断开了。
- **这是一步接一步的版本**。Async Scheduling 开着时跑的是 `step_with_batch_queue()`，做的还是这三步，只是不等上一步的结果就排下一步，见[第五章第 2 节](#2-控制面与数据面过界的是-id数量和参数)。

#### 3.2 Scheduler：这一步给谁算

![Scheduler 的一步：running 里 R1、R2 各差 1 个 token，waiting 里 R3 差 6000 个，合计 6002 个](/img/in-post/vllm-architecture-overview-m-scheduler.svg)

**说明**：

- **它不分 Prefill 和 Decode 两个阶段**，只看每个请求还差几个 token，这就是[理念三](#4-理念三调度任务统一抽象成-token-数)的「调度任务统一抽象成 token 数」。分到几千个，就是 Prefill；分到 1 个（投机解码时是 1 + K 个，K 是猜的个数，见[《Scheduler》](/scheduler-batch-and-fairness.html#2-speculative-decoding-为什么可以自然融入)），就是 Decode；额度不够只分到一部分，就是 Chunked Prefill。
- **每步有两条上限**：总共算多少个 token（`max_num_batched_tokens`），同时跑多少个请求（`max_num_seqs`）。
- **先排 running，再接 waiting**。running 的请求要不到 block，就让其中一个退出来，把 block 让给别人，以后重算。这叫 Preemption。

**排下一步，要等上一步的结果吗？** 不用等。Scheduler 排的是「算几个」，只要知道上一步会多出 1 个 token，就能接着排；这个 token 具体是几，由 Worker 自己接上。Async Scheduling 默认开启，就是这样做的：上一步还在 GPU 上，下一步已经排好了。

那 `ModelRunnerOutput` 为什么还要交回 Scheduler？图中它连到 running，是用来**更新已有请求的状态**：

- **请求结束了没有**：选出的是结束符，这个请求以后就不用再排。
- **能腾出哪些 block**：请求一结束，它的 block 就能还回去，给 waiting 里的请求用。
- **猜对了几个**：投机解码时，猜错的 token 不算数，「已算几个」要退回去。

结果晚到一步，代价是可能多排一步：请求其实已经结束了，多算的那个 token 要丢掉。更新的细节见[《Scheduler》](/scheduler-batch-and-fairness.html#5-结果回来以后更新什么)。

一次 `schedule()` 的完整流程，见[《Scheduler》](/scheduler-batch-and-fairness.html#七一步调度的完整过程从-schedule-到结果回来)的流程图。

#### 3.3 KVCacheManager 与 BlockPool：KV 放在哪些 block

![KVCacheManager 记着每个请求占哪些 block，BlockPool 记着 ref_cnt、空闲队列和 hash 表](/img/in-post/vllm-architecture-overview-m-kvcache.svg)

**说明**：

**1、两本账：一本按请求记，一本按 block 记。**

这两个对象就是[理念一](#2-理念一像操作系统管内存那样管显存)「像操作系统管内存那样管显存」里的内存管理器：

- **KVCacheManager 按请求记账**：R1 占了哪些 block，R2 占了哪些。
- **BlockPool 按 block 记账**：每个 block 有几个请求在用（ref_cnt），哪些空着，内容的 hash 是什么。

**2、BlockPool 的账记在三个数据结构里。**

| 数据结构 | 是什么 | 用来做什么 |
|---|---|---|
| `blocks` | 数组，下标就是 `block_id`，每项是一个 `KVCacheBlock` | 存每个 block 的元数据，如 `ref_cnt`、`block_hash` |
| `free_block_queue` | 双向链表，串起所有 `ref_cnt` 为 0 的 block | 要新 block，从队头取；命中 Prefix Cache 时，不管那个 block 排在哪，都能直接摘走 |
| `cached_block_hash_to_block` | hash 表，内容的 hash → `block_id` | 查 Prefix Cache：这段内容有没有现成的 block |

Table: BlockPool 的三个数据结构

block 总数 N 在启动时定下来：扣掉权重等占用后，剩下的显存能切成几个 block，N 就是几。编号从 0 到 N-1，其中 0 号保留作占位（`null_block`），不分配给请求。

**3、共用靠 hash 表。**

一个 block 写满以后，按内容算出 hash，登记到表里。新请求进来，先按同样的办法算自己开头几个 block 的 hash，到表里查。查到了，就把那个 block 的 ref_cnt 加 1，直接用；第一个查不到的地方往后，才要分配新 block。

R2 的开头和 R1 一样，查到 block 1、2 是现成的，ref_cnt 从 1 变成 2，对应下图的第 ② 行。这两个 block 共 128 个 token，不用再算。

**4、空闲的 block 也能命中。**

请求结束时，ref_cnt 减 1。减到 0 的 block 回到空闲队列，但里面的 K、V 没有清掉，hash 也还在表里：

![跟着 block 1 和 block 34 走：R2 命中时 ref_cnt 加 1，结束后 34 回到空闲队列、hash 还在，之后被 R3 命中，或者分给 R4](/img/in-post/vllm-architecture-overview-m-blocklife.svg)

- **回到队列时，还有用的排后面**。写满的 block 有 hash，以后可能命中，排到队尾，尽量晚点分出去。没写满的（图中的 46）不会再被命中，排到队头，先给别人用。
- **之后有两种结局**。R3 来了，命中 block 34，就把它从链表里摘走，ref_cnt 加 1；一直没人命中，等它排到队头，就分给 R4，这时才从 hash 表里删掉。

所以显存里没有专门划给 Prefix Cache 的一块：空闲的 block 就是缓存，要用时随时可以收回。

这几个对象怎样互相引用，见[《KV Cache》](/kv-cache-memory-core.html#3-核心数据结构)的数据结构图。

#### 3.4 StructuredOutputManager：哪些 token 可以选

![StructuredOutputManager：对照 tokenizer 词表，布尔值对应的位是 1，其他是 0，bitmask 交给 Sampler](/img/in-post/vllm-architecture-overview-m-structured.svg)

**说明**：

- **只有要求了输出格式的请求才用到它**，例如必须符合某个 JSON Schema。
- **语法由第三方库编译**，默认自动选，常用的是 xgrammar。vLLM 记着每个请求走到了语法的哪一步。
- **图里的词表是 tokenizer 词表**。语法规定的是文字，模型选的是 token id，要靠词表对上。所以它在 EngineCore 进程里自己加载了一份 tokenizer，只用来查词表，不用来还原输出的文本。
- **bitmask 每个 token id 占一位**，1 表示可以选，0 表示不行。
- **它只算哪些可以选**，真正选 token 的是 Worker 里的 Sampler。

见[《采样参数与结构化输出》](/output-shapes-sampling-and-structured-output.html)。

#### 3.5 KVConnector：显存以外的 KV

![KVConnector 分两半：scheduler 侧决定取哪些、存哪些，worker 侧在显存和外部存储之间搬 K、V](/img/in-post/vllm-architecture-overview-m-kvconnector.svg)

**说明**：

- **同一个类，两边各建一个实例**。基类 `KVConnectorBase_V1` 把方法分成 scheduler 侧和 worker 侧两组。创建时传入 `role`：Scheduler 建一个 `SCHEDULER` 的，每个 Worker 各建一个 `WORKER` 的，各自只调自己那一组方法。
- **内部常常再拆成两个类**。例如 `NixlPullConnector` 按 `role` 只创建其中一个：`NixlPullConnectorScheduler` 或 `NixlPullConnectorWorker`。
- **scheduler 侧决定，worker 侧动手搬**。`build_connector_meta()` 写明这一步取哪些、存哪些，放进 `SchedulerOutput` 发给 Worker。和整个系统的分法一样，决定只传数量和位置，张量不经过 EngineCore。
- **不做 PD 分离、也不做 KV Offloading 时，没有这个模块**。

见[《PD 分离》](/prefill-decode-disaggregation.html)和[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

#### 3.6 Executor：把一步交给所有 Worker

![Executor 把同一份 SchedulerOutput 发给 8 个 Worker，通常只收 rank 0 的 ModelRunnerOutput](/img/in-post/vllm-architecture-overview-m-executor.svg)

**说明**：

**1、发给每个 Worker 的内容都一样。**

Executor 只往共享内存的广播队列里写一次，所有 Worker 读到同一份 `SchedulerOutput`。

**2、不一样的是各自手里的东西。**

每个 Worker 拿着自己那份权重和 KV，按同一份安排各算各的，再用 all-reduce 合起来。所以它们必须算同一批请求。

**3、图里只有 rank 0 回结果，因为 8 张卡只做 TP。**

TP 把每一层切开，几张卡一起算，最后每张卡都得到同样的 logits，选出同样的 token，收一份就够了。另外两种情况不是只收 rank 0：

| 情况 | 谁回 | 为什么 |
|---|---|---|
| 只有 TP | rank 0 | 每张卡的结果都一样 |
| PP > 1 | 最后一个 stage 的第一个 rank | PP 把模型按层切成几段，每段叫一个 stage。最后一段算完，才知道下一个 token 是什么；这一段里的几张卡做 TP，结果相同，由第一张回 |
| 用了 KVConnector | 所有 Worker | 每张卡只存自己那一份 KV，也各搬各的。有的搬完了，有的还没有，也可能失败了，只问一张卡不知道别的卡怎样 |

Table: 一步算完后，哪些 Worker 把结果交回 Executor

- **PP 的例子**：TP = 8、PP = 2，共 16 张卡。rank 0–7 是第一段，rank 8–15 是第二段，回结果的是 rank 8。
- **用了 KVConnector 时，token 仍然只取一份**，从其他 Worker 那里要的只是 KV 的搬运情况。Executor 按请求计数，所有 Worker 都报告搬完，这个请求的 KV 才算搬完。

**4、Worker 怎样拉起，由 Executor 的不同实现决定。**

EngineCore 不用管有几个 Worker，也不用管它们是怎样拉起的，只调用 `execute_model()` 和 `sample_tokens()`：

| 实现 | 怎样拉起 Worker | 什么时候用 |
|---|---|---|
| `UniProcExecutor` | 不拉起，Worker 就在 EngineCore 进程里 | 单卡，默认 |
| `MultiprocExecutor` | 每张卡一个子进程 | 多卡，默认；也支持多机 |
| `RayExecutorV2` | 每张卡一个 Ray actor | `--distributed-executor-backend ray` |
| `ExecutorWithExternalLauncher` | 由外部程序（如 torchrun）拉起 | 离线推理、强化学习训练 |

Table: Executor 的主要实现

`RayExecutorV2` 继承自 `MultiprocExecutor`，通信也是同一套，只换了拉起进程的方法。所以用不用 Ray 是部署方式的差别，不是执行方式的差别，EngineCore 的代码一行都不用改。

### 4. Worker 层：每张 GPU 一份

| 模块 | 管什么 | 收什么 | 交出什么 | 长期存着什么 |
|---|---|---|---|---|
| **Worker** | 一张 GPU 的初始化、权重加载、KV 显存 | Executor 的调用 | 执行结果 | 设备和通信环境 |
| └&nbsp;**ModelRunner** | 跑完一步 | `SchedulerOutput` | `ModelRunnerOutput` | 每个请求的 slot |
| 　└&nbsp;**Model** | 某一种模型的网络结构 | 输入张量 | hidden states；再经 `lm_head` 得到 logits | 这张卡的权重 |
| 　　└&nbsp;**Attention Backend** | Attention、MoE 等最重的计算 | Q、K、V 等张量 | 计算结果 | 无 |
| 　└&nbsp;**Sampler** | 按每个请求的参数选 token | logits | token id | 无 |
| 　└&nbsp;**Speculator** | 先猜几个 token，下一步一起验证 | hidden states 等 | draft token | draft 模型 |

Table: Worker 层的模块

**不归它管**：选哪些请求、KV 放哪、什么时候结束。

#### 4.1 Worker：这张卡上有什么

![Worker 启动的四步，以及一张 80 GB 的 GPU 上权重、KV Cache 和激活各占多少](/img/in-post/vllm-architecture-overview-m-worker.svg)

**说明**：

- **启动时**，它依次初始化设备、加载自己那份权重、量出剩余显存、一次分好 KV Cache。
- **启动后**，它把 Executor 的调用转给 ModelRunner。
- **权重和 KV Cache 一直占着显存**。权重加载后不变；KV Cache 只改内容，不再申请和释放。

#### 4.2 ModelRunner：这一步怎么算

![ModelRunner 跑一步：execute_model() 更新 slot、准备输入、跑 forward，得到 hidden states；sample_tokens() 经 lm_head 算出 logits，再选出 token id](/img/in-post/vllm-architecture-overview-m-modelrunner.svg)

**说明**：

用前面的 R1 和 R2 走一步。R1 的 2050 个 token 上一步算完了，这一步开始 Decode；R2 刚进来，900 个 token 里有 128 个命中了 Prefix Cache：

![更新 slot、准备输入：R1 出 1 个 token，R2 出 772 个，拼成一条 773 个 token 的输入](/img/in-post/vllm-architecture-overview-m-slot.svg)

**1、更新 slot。**

每个请求在 Worker 里占一行，叫一个 slot，记着它的 token、已经算了几个、占哪些 block。源码里这一行分在两张表里，行号相同：`RequestState` 记 token 和已算几个，`BlockTables` 记占哪些 block。`SchedulerOutput` 只带变化的部分：

- **R2 是新来的**，领一个空行，写进全部 900 个 token id 和 15 个 block 编号。
- **R1 已经有一行了**，只要改一个数：已算 2050 个。上一步选出的 token，Worker 自己已经记下，不用再传。block 33 还没写满，也不用新 block。

这就是[理念二](#3-理念二不让-gpu-等-cpu)「不让 GPU 等 CPU」里的增量传输。它省掉的不只是上一步那 1 个 token，而是 R1 的全部历史：

| R1 这一步要传的 | Worker 不留状态，每步传全量 | Worker 留着 slot，只传增量 |
|---|---:|---:|
| token id | 2051 个 | 0 个 |
| block 编号 | 33 个 | 0 个 |
| 已算几个、这一步算几个 | 2 个数 | 2 个数 |

Table: R1 在 Decode 时，传全量和传增量各要传多少

全量的那一列，每生成一个 token 就多一个，几百个请求一起跑，每步都要打包几十万个数。打包和发送用的是 CPU 的时间，省下来，GPU 就少等。

> [!NOTE] 两种 slot：请求的一行，和 KV 的一格
>
> 源码里有两个东西都叫 slot：
>
> - **请求的 slot**，就是这里说的：Worker 表里的一行，每个请求占一行。
> - **KV 的 slot**：显存里的一格，放一个 token 的 K、V。每个 token 写进哪一格，记在 `slot_mapping` 里，下一步「准备输入」就会算到它。
>
> 本文单说 slot 时，都指请求的那一行。

**2、准备输入。**

从每一行取出这一步要算的 token，拼成一条：R1 出 1 个，R2 出 900 − 128 = 772 个，共 773 个。每个 token 还要带两样东西：

- **position**：它是请求里的第几个，从 0 数。
- **KV 写到哪**：由 position 和 block 表算出来。例如 R1 这个 token 的 position 是 2050，2050 ÷ 64 = 32 余 2，所以写进它的第 33 个 block（编号也是 33）的第 2 格（从 0 数）。换算成整个 KV Cache 里的第几格，是 33 × 64 + 2 = 2114，这就是图中的 `slot_mapping`。

**3、forward。**

调用 Model，把这 773 个 token 一次算完，得到每个位置的 hidden states，同时把新的 K、V 写进 KV Cache。R1 在 Decode，R2 在 Prefill，走的是同一条路，不分两次。能用 CUDA Graph 时，走录好的图。

**4、采样：先经 `lm_head` 算出 logits，再由 Sampler 选。**

hidden states 还不能直接选 token。`lm_head` 是 Model 的最后一层，把一个位置的 hidden states 换成 logits，也就是给词表里每个 token 打一个分。

它放在 `sample_tokens()` 里，不放在 forward 里，是因为**只有要选 token 的位置才需要 logits**。图中 773 个位置，只有 R1 的这 1 个和 R2 的最后 1 个要选，所以只算 2 行 logits，再由 Sampler 选出 2 个 token。词表有十几万个 token，773 行全算一遍，又慢又占显存。

这几步怎样落到张量上，见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#2-四步翻译从调度决策到-kernel-参数)；Prefill 和 Decode 为什么一个费算力、一个费读显存，见[它的对照图](/gpu-execution-kernels-and-graphs.html#4-一次-forward-里prefill-和-decode-各怎样走)。

#### 4.3 Model 与 Attention Backend：网络结构和 kernel 分开

![Model 的一层怎样走：Attention 这一步交给 Attention Backend，由它读写 KV Cache、调用 kernel，结果再回到 Model](/img/in-post/vllm-architecture-overview-m-model.svg)

**说明**：

图中跟着 R1 这一步要算的 1 个 token（position 2050）走一层：

- **左边是 Model**。只有橙色的 Attention 要用到别的 token，其他几步都只算这个 token 自己。
- **中间是 Attention Backend**。它收下 Q、K、V，先把新的 K、V 写进 KV Cache，再读出 R1 全部 2051 个 token 的 K、V，算出结果交回 Model。
- **右边是 KV Cache**，每一层各有一份。新的 K、V 写进 block 33 的第 2 格；读的时候按 block 表找到 block 1 到 33。

**1、Model 只写网络结构：有几层，每层先做什么、后做什么。**

它就是一个普通的 PyTorch `nn.Module`：`__init__()` 建好各层，`forward()` 写怎样算。换一个模型，换这一块。以 Llama 为例：

```python title='Llama 的网络结构（简化，省去 PP）'
# vllm/model_executor/models/llama.py
class LlamaModel(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        self.embed_tokens = VocabParallelEmbedding(...)     # Embedding 表
        self.layers = [LlamaDecoderLayer(...) for _ in range(num_layers)]
        self.norm = RMSNorm(...)

    def forward(self, input_ids, positions, ...):
        hidden_states, residual = self.embed_tokens(input_ids), None
        for layer in self.layers:                           # 每层先 Attention，后 MLP
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

class LlamaForCausalLM(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        self.model = LlamaModel(...)
        self.lm_head = ParallelLMHead(...)

    def forward(self, input_ids, positions, ...):           # execute_model() 里调用
        return self.model(input_ids, positions, ...)

    def compute_logits(self, hidden_states):                # sample_tokens() 里调用
        return self.logits_processor(self.lm_head, hidden_states)
```

和平时写的 PyTorch 模型有三点不同：

- **构造参数统一**：所有模型都收 `vllm_config` 和 `prefix`，引擎用同一种方式创建，见[理念五](#6-理念五核心稳定变化留在接口后面)「核心稳定，变化留在接口后面」。
- **层换成 vLLM 自己的**：名字里带 `Parallel` 的层，会按 TP 只加载自己那一份权重；Attention 交给 Attention Backend 计算。
- **`forward()` 只算到 hidden states**：`lm_head` 单独放在 `compute_logits()` 里，这样才能只算要选 token 的位置。

**2、Attention Backend 执行 Attention 的计算。**

它在启动时由 Platform 按硬件和模型选好，之后 Prefill 和 Decode 都用它。换一种硬件，换这一块。FlashAttention 和 FlashInfer 是第三方库，图上画成虚线；Triton 的那个 kernel 是 vLLM 自己写的。

见[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)和[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#五减少-hbm-读写flashattention线性注意力层与算子融合)。

#### 4.4 Sampler：选出下一个 token

![Sampler 按每个请求自己的参数选 token：R1 取最大，R2 按概率抽，R3 只在合法的里面选](/img/in-post/vllm-architecture-overview-m-sampler.svg)

**说明**：

- **`lm_head` 打分，Sampler 挑选**。`lm_head` 是 Model 的一层，有权重，给每个 token 算一个分；Sampler 没有权重，按分数和请求的参数选出一个。
- **同一批里，每个请求的参数可以不同**，Sampler 一次算完，不逐个循环。
- **bitmask 在这里生效**：不合法的 token，logits 改成 −∞，就不会被选中。

见[《采样参数与结构化输出》](/output-shapes-sampling-and-structured-output.html)。

#### 4.5 Speculator：先猜几个，下一步一起验证

![Speculator 猜 3 个 token，下一步 Model 一次验证：猜对 2 个，改正 1 个，一步产出 3 个](/img/in-post/vllm-architecture-overview-m-speculator.svg)

**说明**：

- **只有开了 Speculative Decoding 才有这个模块**。平时 Model 一步只产出 1 个 token。
- **猜错不影响结果**。猜的 token 都要经 Model 验证，错的丢掉，换成 Model 选的。

什么时候划算，见[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)。

### 5. 各层共用：VllmConfig、Plugin、Platform、Metrics

| 模块 | 管什么 | 谁在用 |
|---|---|---|
| **VllmConfig** | 把启动参数汇成一份配置，里面再分 model、scheduler、cache、parallel 等几组 | 所有模块，启动时各取所需 |
| **Plugin** | 从别的 Python 包里加模型、硬件、接口、指标，不改 vLLM 源码 | 启动时加载 |
| **Platform** | 告诉其他模块这台机器是什么硬件，该用哪个 Worker、哪个 Attention Backend | 配置检查、Worker 层 |
| **Metrics** | 收集排队、时延、KV 用量，从 `/metrics` 提供 | 监控系统 |

Table: 各层共用的模块

## 五、逻辑视图（下）：模块怎样配合

上一章逐个看了模块。这一章看它们怎样一起完成一步：谁调用谁，中间传什么，各自拿着哪些数据。

### 1. 一步里谁调用谁

总图按层摆放，下面这张图画的是一步里的调用方向。EngineCore 框里的编号是一步循环的三步：1 是 schedule，2 是 execute，3 是 update。其中 execute 又分三小步：2a 跑 forward，2b 算 bitmask，2c 采样。线上的编号和它对应，一个函数占一行。线有三种：

- **细线**是同一个进程里的函数调用，写着函数名，「→」后面是返回值。
- **粗线**是进程之间的消息，写着传的对象。
- **虚线**是读写显存和卡间通信。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：一步里谁调用谁：细线是函数调用，粗线是进程间消息，虚线是读写显存和卡间通信
flowchart TB
    Client["Client / OpenAI SDK"]

    subgraph CP["控制面 · CPU · 只处理元数据"]
        direction TB
        API["<b>API Server</b><br/>• FastAPI + uvicorn"]
        AsyncLLM["<b>AsyncLLM</b><br/>• Renderer、InputProcessor：对话变成 token id<br/>• EngineCoreClient：收发消息<br/>• OutputProcessor：token id 变回文本"]
        EngineCore["<b>EngineCore：step()</b><div style='text-align:left;white-space:nowrap'>1. scheduler_output = schedule()<br/>2a. execute_model(scheduler_output)<br/>2b. grammar_output = get_grammar_bitmask(scheduler_output)<br/>2c. model_output = sample_tokens(grammar_output)<br/>3.&nbsp;update_from_output(scheduler_output, model_output)</div>"]
        Scheduler["<b>Scheduler</b><br/>• 请求状态<br/>• 每步给谁几个 token"]
        SOManager["<b>StructuredOutputManager</b><br/>• 语法约束 bitmask"]
        KC["<b>KVConnector</b><br/>• 显存以外有没有现成的 KV"]
        KVCacheManager["<b>KVCacheManager</b><br/>• 每个请求占哪些 block"]
        BlockPool["<b>BlockPool</b><br/>• 空闲队列、ref_cnt<br/>• 前缀 hash 表"]
    end

    EX["<b>Executor</b><br/>• EngineCore 进程里的一个对象<br/>• 把一步广播给所有 Worker"]

    subgraph DP["数据面 · GPU · 只处理张量"]
        direction TB
        Worker["<b>Worker × N</b><br/>• 每个 TP / PP rank 一个<br/>• ModelRunner：准备输入、forward<br/>• Sampler、Speculator：选 token、猜 token"]
        Attn["<b>Model、Attention Backend</b><br/>• 网络结构<br/>• 选用哪个 kernel"]
    end

    subgraph TP["第三方与硬件"]
        direction LR
        FA["<b>FlashAttention 等</b><br/>• Attention kernel"]
        Mem["<b>GPU 显存</b><br/>• 权重分片<br/>• KV Cache<br/>• 激活"]
        NCCL["<b>NCCL</b><br/>• rank 之间 all-reduce / P2P"]
    end

    Client ==>|"HTTP 请求"| API
    API -->|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>generate() → RequestOutput 流</div>"| AsyncLLM
    AsyncLLM ==>|"<div style='white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>EngineCoreRequest<br/>（ZMQ）</div>"| EngineCore
    EngineCore ==>|"<div style='white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>EngineCoreOutputs<br/>（ZMQ）</div>"| AsyncLLM
    EngineCore -->|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>1. schedule() → SchedulerOutput<br/>2b. get_grammar_bitmask() → GrammarOutput<br/>3. update_from_output() → EngineCoreOutputs</div>"| Scheduler
    Scheduler -->|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>grammar_bitmask() → bitmask</div>"| SOManager
    Scheduler -->|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>get_num_new_matched_tokens() → token 数</div>"| KC
    Scheduler -->|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>get_computed_blocks() → 命中的 block<br/>allocate_slots() → 新分到的 block</div>"| KVCacheManager
    BlockPool ~~~ EX
    KVCacheManager -->|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>get_cached_block() → 缓存里的 block<br/>get_new_blocks() → 空闲的 block</div>"| BlockPool
    EngineCore -->|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>2a. execute_model()<br/>2c. sample_tokens() → ModelRunnerOutput</div>"| EX
    EX ==>|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>2a. SchedulerOutput<br/>2c. GrammarOutput<br/>（广播给每个 rank）</div>"| Worker
    Worker ==>|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>2c. ModelRunnerOutput<br/>（只有 output rank 回）</div>"| EX
    Worker -->|"<div style='white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>forward() → hidden states</div>"| Attn
    Attn -->|"<div style='text-align:left;white-space:nowrap;background:rgb(238,238,238);padding:0 5px'>Attention kernel → 计算结果</div>"| FA
    Attn -.->|"读写"| Mem
    Worker -.->|"卡间通信"| NCCL

    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    classDef edge fill:#f4f4f4,stroke:#888,color:#333
    classDef ext fill:#fafafa,stroke:#78909c,color:#333,stroke-dasharray:6 4
    class API,AsyncLLM,EngineCore,Scheduler,SOManager,KC,KVCacheManager,BlockPool cp
    class Worker,Attn dp
    class FA,Mem,NCCL ext
    class Client,EX edge
```

图上只写了函数名和返回值，主要参数列在这里：

| 谁调用谁 | 函数和主要参数 | 返回什么 |
|---|---|---|
| API Server → AsyncLLM | `generate(prompt, sampling_params, request_id)` | 异步生成器，逐个产出 `RequestOutput` |
| EngineCore → Scheduler | `schedule()` | `SchedulerOutput` |
| EngineCore → Executor | `execute_model(scheduler_output)` | 通常是 `None`：forward 的结果先留在 Worker 里，等 `sample_tokens()` 再采样 |
| EngineCore → Scheduler | `get_grammar_bitmask(scheduler_output)` | `GrammarOutput`；没有请求用到时是 `None` |
| EngineCore → Executor | `sample_tokens(grammar_output)` | `ModelRunnerOutput` |
| EngineCore → Scheduler | `update_from_output(scheduler_output, model_output)` | `EngineCoreOutputs`，每个 Frontend 一份 |
| Scheduler → KVCacheManager | `get_computed_blocks(request)` | 命中的 block、命中的 token 数等 |
| Scheduler → KVCacheManager | `allocate_slots(request, num_new_tokens)` | 新分到的 block；不够时是 `None` |
| Scheduler → KVCacheManager | `free(request)` | 无 |
| Scheduler → KVConnector | `get_num_new_matched_tokens(request, num_computed_tokens)` | 外面还有几个 token 的 KV，是否异步加载 |
| Scheduler → StructuredOutputManager | `grammar_bitmask(requests, request_ids, …)` | 每个请求一行 bitmask |
| KVCacheManager → BlockPool | `get_cached_block(block_hash, …)` | 缓存里的 block，没有就是 `None` |
| KVCacheManager → BlockPool | `get_new_blocks(num_blocks)` | 从空闲队列取出的 block |
| KVCacheManager → BlockPool | `free_blocks(ordered_blocks)` | 无 |

Table: 一步里的主要调用、参数和返回值（vLLM v0.35.0）

**说明**：

- **EngineCore 是中间人**。Scheduler 和 Executor 互相不认识，都由 EngineCore 调用。它从 `schedule()` 拿到 `SchedulerOutput`，传给 `execute_model()`；`ModelRunnerOutput` 经 Executor 返回，再传给 `update_from_output()`。
- **KV block 只由 Scheduler 去要**。分到了 block，请求才能算；没有 block，就得等。所以「能不能算」和「有没有地方放 KV」是同一个决定。
- **Worker 不会反过来问 Scheduler**。它收到什么就算什么。
- **Executor 和 Worker 之间的那一对粗线，是控制面和数据面之间唯一的来往**，下一节单独看。单卡时 Worker 就在 EngineCore 进程里，这一对粗线变成普通的函数调用。

### 2. 控制面与数据面：过界的是 id、数量和参数

#### 2.1 两半各拿着什么

vLLM 把系统分成两半：

- **控制面**在 CPU 上，决定「算什么」。它只处理元数据：request id、token id、block id、每步的调度决策。
- **数据面**在 GPU 上，负责「执行计算」。它只处理张量：权重、激活和 KV Cache。

代入 Llama-3-70B、8 张 H100、prompt 2050 个 token 的第 1 步，两边手里的东西是这样的：

![控制面和数据面各拿着什么：控制面有 Request 和 KVCacheBlock，数据面有权重、KV Cache 和激活，过界的是 id、数量和参数](/img/in-post/vllm-architecture-overview-planes.svg)

**说明**：

- **图上是第 1 步的一个瞬间**：block 已经分好，`num_computed` 还没更新，所以是 0。
- **去的是 `SchedulerOutput`**，写一份到共享内存，8 个 Worker 都读。第一次调度的请求带上全部 prompt token id、采样参数和 block id；已经在跑的请求只带增量：这一步算几个 token，新分到哪些 block。
- **回的是 `ModelRunnerOutput`**，主体是每个请求采样出的 token id，只由 output rank 发一份。需要时再带上 logprobs，这是一组小数。
- **从不过界的是权重、激活和 KV Cache**。控制面里的「block」只是一个小对象，记着 block id、ref_cnt 和 hash；真正的 K、V 在显存里，block id 就是它的下标。
- **激活在 Worker 之间直接传**，走 NCCL，不经过 EngineCore。

这条分界在五个视图里都看得到：

| 视图 | 控制面 | 数据面 |
|---|---|---|
| 逻辑视图 | Frontend 层、Engine 层：只处理元数据 | Worker 层：只处理张量 |
| 进程视图 | API Server、EngineCore 进程 | Worker 进程 |
| 开发视图 | Python：`vllm/v1/engine/`、`vllm/v1/core/` | PyTorch、CUDA、Triton：`vllm/model_executor/`、`csrc/` |
| 部署视图 | 只占 CPU | 每个 rank 占一张 GPU |
| 场景视图 | 每步开头排一次，结尾更新一次 | 每步中间算一次 |

Table: 控制面与数据面在五个视图里的样子

有三种情况，还要多传一个张量或数组。它们过界时都在 CPU 内存里，和权重、KV 相比小得多：

| 情况 | 为什么 id 和参数不够 | 传什么、往哪边 | 在哪一篇讲 |
|---|---|---|---|
| 输入里有图片，或者直接传 embedding | 图片的像素没法用 token id 表示 | 输入张量，去；只在第一次调度时传一次 | [《multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html) |
| Structured Output | 要告诉 Sampler 词表里哪些 token 能选 | 每个请求一行 bitmask，去；每步都传 | [《采样参数与结构化输出》](/output-shapes-sampling-and-structured-output.html) |
| Embedding 这类 pooling 模型 | 用户要的结果就是一个向量，不是 token | 结果向量，回；算完传一次 | 本系列不展开 |

Table: 还要传张量或数组的三种情况

#### 2.2 分离的好处与代价

好处有五个。

**1、消息大小和模型大小无关。**

一步的 `SchedulerOutput` 只随 batch 里的请求数和新 block 数变化，8B 和 671B 的模型差不多大。所以用一块共享内存就能广播给所有 rank。

**2、管理 KV 不用搬数据。**

分配、共用、释放、抢占，在控制面都只是改几个整数。两个请求共用一段前缀，就是把同一个 block id 发给它们。

**3、调度状态只有一份。**

8 张卡各有 1/8 的权重，每一步必须算同一批请求，结果才能合到一起。如果每张卡各排各的，一张先算 R1、另一张先算 R2，就合不上了。所以只由 EngineCore 排一次，再把同一份 `SchedulerOutput` 发给所有 rank，见[《两道边界上传什么》](#2-两道边界上传什么)。

**4、换部署方式不用改调度。**

单卡、多卡、Ray 之间切换，换的只是中间那个 Executor。

**5、两边可以同时干活。**

GPU 在算第 N 步时，CPU 已经在排第 N+1 步，见[下一节](#23-控制面用-python-写为什么不拖慢-gpu)。

代价有两个：

- **同一件事记了两份，必须一直对得上**。控制面有元数据，数据面有实物。对不上时没有办法重新核对，所以一个 Worker 出错，整个引擎就停。
- **CPU 可能成为瓶颈**。控制面排一步比 GPU 算一步还慢时，GPU 就要等它。

#### 2.3 控制面用 Python 写，为什么不拖慢 GPU

两半用的语言不同：

| 所在平面 | 模块 | 语言 | 做什么 | 为什么选它 |
|---|---|---|---|---|
| **控制面** | Frontend、Scheduler、KVCacheManager | Python | 请求管理、调度策略、KV block 分配 | 条件多、数据结构灵活、改得勤 |
| **数据面** | ModelRunner（准备输入） | Python + PyTorch | 拼张量、更新 block table | 直接用 PyTorch 的张量接口 |
| **数据面** | Model（forward） | C++ / CUDA（经 PyTorch） | 矩阵乘、Attention、MLP | 要榨干算力 |
| **数据面** | Attention Backend 等自定义算子 | CUDA / Triton | 融合的 Attention、RoPE、MoE kernel | 针对硬件优化 |
| **数据面** | 卡间通信 | C++（NCCL） | all-reduce、all-gather | 直接在显存之间传 |

Table: 控制面和数据面的语言分工

ModelRunner 准备输入的代码也是 Python，有一部分在 CPU 上跑。它归数据面，是因为它在 Worker 进程里，只按 `SchedulerOutput` 执行，不做决定。

Python 慢，但只要它和 GPU 的时间重叠，就看不出来。假设 CPU 排一步要 3 ms，GPU 算一步要 10 ms：

![控制面和数据面一前一后时每步 13 ms，Async Scheduling 让两者重叠后每步 10 ms](/img/in-post/vllm-architecture-overview-overlap.svg)

**说明**：

- **一前一后**：每步是两段时间相加，13 ms。GPU 有近四分之一的时间在等。
- **重叠**：每步是两段里较长的那个，10 ms。这就是 Async Scheduling，默认开启，遇到不兼容的配置会自动关掉。
- **怎样做到重叠**，靠两件事：
  - **CPU 提交完就走**。CUDA 的 Stream 是一条排队的命令：CPU 把 kernel 放进去就返回，不等 GPU 算完。
  - **先用占位符顶上**。排第 N+1 步时，第 N 步的 token 还没出来。Scheduler 只需要知道「会多出 1 个 token」，先记一个占位；真正的 token id 留在 GPU 上，下一步直接取。
  - 完整的时序见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#三异步调度gpu-算这一步时cpu-排好下一步)。
- **前提是 CPU 比 GPU 快**。模型越小、卡越快、并发越高，这个前提越难满足。

前提不满足时，就会出现[理念二](#3-理念二不让-gpu-等-cpu)「不让 GPU 等 CPU」里的情况：GPU 计算只占 38% 的时间。进程隔离和异步调度，都是冲着它来的。

> [!NOTE] Java 经验参照：热点之外的那层可以慢
>
> 「业务逻辑用高级语言，矩阵运算交给原生库」在 Java 里也常见，通常的担心是 JNI 调用太频繁。这里的分界不是函数调用，是进程边界加设备边界，一步只来回一次，传的又只有整数。所以判断标准也不一样：不数跨了多少次，只比两个时间，CPU 排一步是不是短于 GPU 算一步。

### 3. 核心数据对象：四个域，两个 id

调用关系清楚了，再看它们手里的数据。按「归谁管」来分，核心对象落在四个域里，每个域再按控制面和数据面分成两半：

![四个域的核心数据对象：请求域、调度域、显存域、模型域，左边在控制面，右边在数据面，靠 request_id 和 block_id 对上](/img/in-post/vllm-architecture-overview-domains.svg)

**说明**：

两个进程看不到对方的对象，全靠两个 id 对上：**request_id 说明是谁，block_id 说明 K、V 在哪**。下面还是用 [4.2 节](#42-modelrunner这一步怎么算)的那一步，逐个域看：R1 的 2050 个 token 已经算完，这一步开始 Decode；R2 刚进来，900 个 token 里命中了 128 个。

**1、请求域：`Request` 是权威，`RequestState` 是副本。**

![请求域：EngineCore 里每个请求一个 Request 对象，Worker 里一张 RequestState 表，每个请求占一行](/img/in-post/vllm-architecture-overview-d-request.svg)

- **`Request`** 在 EngineCore 里，每个请求一个对象，记着完整的状态：排到哪了、算了几个 token、生成了哪些 token。
- **`RequestState`** 在 Worker 里，是一张大表，所有请求共用，每个请求占一行，这一行就是它的 slot。里面只有执行时要用的：全部 token id、已算几个、上一步选出的 token。
- **怎样更新**：第一次调度时写入整行，之后每步只改增量，请求结束就收回这一行。
- **为什么要有副本**：Worker 每步都要取 token 来拼输入。自己留一份，就不用每步重传几千个 token id。
- **从不往回传**：EngineCore 只收选出的 token，不收这张表。两边一旦对不上，结果就是错的，没有「重新读一遍」来补救。

API Server 里还有一个同名的 `RequestState`（`vllm/v1/engine/output_processor.py`），存的是 detokenize 的进度等，和这里的不是一回事。

**2、调度域：只活一步的消息，去一条，回一条。**

![调度域：SchedulerOutput 带着新请求的全部内容和老请求的增量，ModelRunnerOutput 带回每个请求选出的 token](/img/in-post/vllm-architecture-overview-d-schedule.svg)

- **`SchedulerOutput`** 回答「这一步给谁算、各算几个 token」。R2 是新来的，带全部内容；R1 只带增量。
- **`ModelRunnerOutput`** 带回每个请求选出的 token id。EngineCore 用它更新 `Request`，这一步就结束了。
- **`finished_req_ids`** 告诉 Worker 哪些请求结束了，好收回它们的 slot。

**3、显存域：同一个 block 可以被几个请求共用。**

![显存域：KVCacheBlock 记 ref_cnt 和 hash，BlockTables 记每个请求占哪些 block，两行都写着 1，指向显存里同一份 K、V](/img/in-post/vllm-architecture-overview-d-memory.svg)

- **`KVCacheBlock`** 在 EngineCore 里，每个 block 一个对象，记着 ref_cnt 和 hash。block 1 的 ref_cnt 是 2，就是有两个请求在共用它，Prefix Cache 靠的就是这一点。
- **`BlockTables`** 在 Worker 里，也是一张表，行号和 `RequestState` 是同一个 slot，记着每个请求占哪些 block。
- **KV Cache** 是显存里真正的 K、V，block_id 就是它的下标。
- **ref_cnt 和 hash 不会发给 Worker**。一段前缀有没有命中，Worker 并不知道，它只是发现这个请求要算的 token 变少了。
- **释放 block 不会动显存**。只是 ref_cnt 减 1，K、V 还留在原处，直到别的请求拿到这个 block、写进新的内容。

**4、模型域：只在数据面。**

![模型域：每张卡放每一层 1/8 的权重，一直在显存里；激活只有正在算的一层有，算完就释放](/img/in-post/vllm-architecture-overview-d-model.svg)

- **权重**在启动时加载，之后不变，所有请求共用。
- **激活**是每一层算出来的中间结果，下一层用完就释放。这一步有 773 个 token，它就有 773 行。
- **控制面没有对应的对象**，所以换一个模型，Scheduler 和 KVCacheManager 不用跟着改。

四个域各对应一类问题，后面各篇就是按这几类问题展开的：请求域是输入；调度域回答「这一步给谁算、算几个 token」；显存域回答「KV 怎样存、怎样共用」；模型域回答「怎样算得更快」。

block id 怎样分配和命中，见[《KV Cache》](/kv-cache-memory-core.html)；request id 和 block id 怎样一步步变成显存里的一格，见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#代入一个例子从-request_id-到显存里的一格)。

> [!NOTE] Java 经验参照：权威数据与本地副本
>
> `Request` 和 `RequestState` 的关系，像数据库里的一行和靠消息增量更新的本地缓存。有一处不一样：本地缓存发现不一致，可以丢掉重读；这里没有这条路，只能靠每一步的消息不丢、不重。所以 Worker 出错退出时，整个引擎也跟着停，而不是丢掉这个 Worker 接着跑。

### 4. 插件化：在扩展点上换实现

前面的调用关系里，EngineCore 和 Scheduler 从不关心对方具体是哪个实现，只认抽象类。[理念五](#6-理念五核心稳定变化留在接口后面)「核心稳定，变化留在接口后面」就落在这些扩展点上。换实现有两种方式：

- **插件**：装一个 Python 包，vLLM 启动时自动发现并加载，不改 vLLM 的源码，也不用写明类名。官方把这一套叫 [Plugin System](https://docs.vllm.ai/en/v0.35.0/design/plugin_system/)。
- **指定实现类**：在启动参数里选一个内置的实现，或写上自己的类名。

| 方式 | 换什么 | 扩展点 | 怎样换 |
|---|---|---|---|
| **插件** | 模型结构 | `ModelRegistry` | 包里声明 `vllm.general_plugins`，加载时注册模型 |
| **插件** | 硬件 | `Platform` | 包里声明 `vllm.platform_plugins`，返回自己的 Platform 类 |
| **指定实现类** | 怎样拉起 Worker | `Executor` | `--distributed-executor-backend`：`mp`、`ray`，或自己写的类 |
| **指定实现类** | KV 存到哪、怎样传 | `KVConnectorBase_V1` | `--kv-transfer-config` 里指定名字或模块路径 |
| **指定实现类** | 调度策略 | `SchedulerInterface` | `--scheduler-cls` |
| **指定实现类** | Attention 怎样算 | `AttentionBackend` | 默认由 Platform 按硬件和模型选，也可以指定 |

Table: 主要的扩展点和替换方式

**说明**：

- **换的是边缘，不是核心**。加一种模型或一种硬件，EngineCore 和 Scheduler 都不用改。
- **vLLM 不是微内核**。微内核只留最小的核心，其余功能都做成插件；vLLM 的调度、KV 管理、Prefix Cache、投机解码都在核心里，关键优化合在一起才能同时打开。
- **各个扩展点的稳定程度不一样**。Scheduler 虽然可以换，源码里写明它的接口不公开、不保证兼容，升级 vLLM 时自己写的类可能要跟着改。

> [!NOTE] Java 经验参照：entry_points 与 SPI
>
> 插件这一种相当于 Java 的 SPI：jar 包在 `META-INF/services` 里声明实现类，`ServiceLoader` 启动时去找；Python 包在 `entry_points` 里声明，vLLM 用 `importlib.metadata` 去找。指定实现类这一种更像在配置文件里写类名，再用 `Class.forName()` 加载。

## 六、进程视图：模块跑在哪，怎样通信

### 1. 三类进程

模块按职责分，进程按运行时分。文本处理单独成一个进程，是[理念二](#3-理念二不让-gpu-等-cpu)的「进程隔离」；调度和计算分成两类进程，是[理念四](#5-理念四控制面与数据面分离)的「控制面与数据面分离」。在线服务把上面这些模块放进三类进程：

![模块分别落在 API Server、EngineCore、Worker 三类进程里，以及进程之间的消息](/img/in-post/vllm-architecture-overview-processes.svg)

**说明**：

- **API Server 进程**放 Frontend 层。每个请求一个 asyncio 协程，另有一个公共协程统一收结果。要处理的文本多了，就用 `--api-server-count` 多起几个。
- **EngineCore 进程**放 Engine 层，有三个线程。输入线程和输出线程负责收发和编解码，主线程只管跑 `step()`，见[《Scheduler》](/scheduler-batch-and-fairness.html#4-调度循环跑在哪里enginecoreproc-的三个线程与-step)。
- **Worker 进程**放 Worker 层，每个 TP / PP rank 一个。主循环从队列里取出调用，执行，再把结果放回去，见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。

源码里后两类进程的类名是 `EngineCoreProc` 和 `WorkerProc`。有三处和「一层对一类进程」不一样：

- **Executor 不是进程**。它是 EngineCore 进程里的一个对象，负责和 Worker 打交道。
- **KVConnector 跨两类进程**，scheduler 侧和 worker 侧各一半。
- **单卡没有 Worker 进程**。Worker 就在 EngineCore 进程里，一共两个进程。

离线使用时，你的脚本所在的进程代替了 API Server 进程，EngineCore 默认仍是单独的进程。

### 2. 两道边界上传什么

![API Server、EngineCoreProc 与 WorkerProc 之间的 IPC 边界和消息内容](/img/in-post/vllm-request-lifecycle-process-boundaries.svg)

**说明**：

- **ADD** 送来一个新请求；**ABORT** 在客户端断开时取消请求；**UTILITY** 用来调用引擎的管理方法，例如加载 LoRA、清空 Prefix Cache。消息里带方法名和参数：API Server 发来 `add_lora` 和 `lora_request`，EngineCore 收到后就执行 `add_lora(lora_request)`。
- **`SchedulerOutput`** 里装着这一步算哪些请求、各算几个 token、KV 写进哪些 block。新请求带全部内容，已经在跑的只带增量。
- **去和回各走各的通道**：
  - 边界一是两组 ZMQ socket：请求走 ROUTER → DEALER，结果走 PUSH → PULL。
  - 边界二是两种队列：`rpc_broadcast_mq` 只有一个，EngineCore 写，所有 Worker 读；`response_mqs` 每个 Worker 一个，Worker 写，EngineCore 读。
- **激活走第三条路**：TP 的 all-reduce、PP 的 P2P 都在 Worker 之间直接传，两道边界都不经过。

两道边界的作用不同：

- **第一道边界隔开文本和 token id**。EngineCore 和 Worker 不处理文本，还原文本是 API Server 的事。只有结构化输出时，EngineCore 要用 tokenizer 的词表算 bitmask，见[第四章第 3.4 节](#34-structuredoutputmanager哪些-token-可以选)。
- **第二道边界就是控制面和数据面的分界**。单卡时没有这道进程边界，它退化成一次普通的函数调用，但传的东西不变。

第二道边界一去一回并不对称：

- **去的时候写一次，每个 Worker 都读**。TP=8 时，8 张卡各有 1/8 的权重，要一起算同一个 batch。这一步有谁、各算几个 token、KV 写到哪个 block，8 个 rank 必须一致，forward 里的 all-reduce 才对得上。
- **回的时候通常只有一个 Worker 发**，叫 output rank（用了 KVConnector 时每个 Worker 都要回，见[第四章第 3.6 节](#36-executor把一步交给所有-worker)）。TP 的各个 rank 采样结果相同，收一份就够；PP 只有最后一段算得出 logits，所以由最后一段的第一个 rank 来回。

## 七、开发视图：设计怎样落到代码仓

三层架构、两个平面、三类进程，前面讲的都是逻辑上的划分。这一章看它们怎样落到代码仓里：目录怎样组织，每个逻辑概念在哪些目录，目录之间谁依赖谁，最后编译成什么。

### 1. 代码仓的目录组织

![vLLM v0.35.0 代码仓的目录树：主要目录各放什么，对应第四章的哪个模块，属于 Frontend、Engine、Worker 哪一层](/img/in-post/vllm-architecture-overview-dev-tree.svg)

**说明**：

**1、仓库顶层按语言和用途分**。`vllm/` 是 Python 包，`csrc/` 是 CUDA / C++ kernel，`rust/` 是实验性的 Rust 前端。其余的管构建、测试和文档。

**2、`vllm/` 下面按功能分，层和进程不出现在目录名里**。`v1/` 是引擎的主体，但 Frontend 和 Worker 的代码也有一部分在 `v1/` 外面，例如 `entrypoints/` 和 `model_executor/`。`engine/` 和 `executor/` 在图里各连到两行，因为一个目录里有两层的代码，下一节细讲。

> [!NOTE] 目录名 v1 是什么意思
>
> - **v1 是这一代引擎的代号，不是版本号**。vLLM 的发布版本是 v0.35.0，两个数字没有关系。
> - **目录名是重写引擎时留下的**。当时新引擎放在 `vllm/v1/`，和旧引擎 V0 并存；V0 在 v0.11.0 删掉以后，目录名没有改。
> - **类名里的 V1、V2 要分开看**。`KVConnectorBase_V1` 的 V1 指的就是 V1 引擎；`RayExecutorV2`、Model Runner V2 只是这个组件自己的第二版，并没有「V2 引擎」。

**3、变化最多的部分单独放**。每个模型一般一个文件或一个目录，每种 Attention Backend 一般一个文件，每种硬件一个 `platforms/*.py`。加一个新的，主要是加文件，调度和 KV 管理的代码不用跟着改。这就是理念五的「核心稳定，变化留在接口后面」。

**4、模型有两个目录**。通用的写法在 `vllm/model_executor/models/`，各种硬件共用一份代码。DeepSeek V4、Qwen3.5 这类要按硬件分别优化的模型在 `vllm/models/`，每个模型下面再分 `nvidia/`、`amd/` 等子目录，启动时按当前平台选一份。

### 2. 逻辑设计怎样落到目录

把三层、两个平面、三类进程和目录放在一张图里：

![九组目录对应到 Frontend、Engine、Worker 三层和三类进程：多数目录只落在一列，v1/engine、v1/executor、distributed 各跨两列](/img/in-post/vllm-architecture-overview-dev-map.svg)

**说明**：

**1、多数目录只落在一层**。看到 `v1/core/` 就知道是 Engine 层、控制面，看到 `v1/worker/` 就知道是 Worker 层、数据面。

**2、有三个目录跨两列，要看到文件或类才能确定**。它们管的都是两边之间的通信，所以一头在这个进程，一头在那个进程：

- **`v1/engine/`**：`async_llm.py` 等在 API Server，`core.py` 在 EngineCore。两边之间的消息 `EngineCoreRequest` 也定义在这里。
- **`v1/executor/`**：`multiproc_executor.py` 一个文件里有两个类。`MultiprocExecutor` 跑在 EngineCore 进程里，负责发出每一步；`WorkerProc` 跑在 Worker 进程里，负责收。
- **`distributed/`**：MessageQueue 和 KVConnector 都是两个进程各用一半。

**3、`WorkerProc` 和 `Worker` 是两个类，一个包着另一个**。「Worker」这个词在文中指四样东西，看源码时要分清：

| 名字 | 是什么 | 代码在哪 |
|---|---|---|
| Worker 层 | 三层架构里的一层 | 多个目录，见上图 |
| Worker 进程 | 操作系统的进程，一张卡一个 | – |
| `WorkerProc` | 这个进程的外壳：收调用、跑主循环、交回结果 | `v1/executor/multiproc_executor.py` |
| `Worker` | 外壳里面的对象：管一张卡，建 ModelRunner，执行一步 | `v1/worker/gpu_worker.py` |

Table: 「Worker」指的四样东西

![Worker 进程里 WorkerProc 包着 Worker，Worker 包着 ModelRunner；单卡时 Worker 直接在 EngineCore 进程里，没有 WorkerProc](/img/in-post/vllm-architecture-overview-worker-nest.svg)

- **`WorkerProc` 放在 `executor/` 而不是 `worker/`**，因为它和 `MultiprocExecutor` 是一对，管的是两个进程怎样收发，不管怎样计算。
- **单卡时没有 `WorkerProc`**。`UniProcExecutor` 不另起进程，直接调用 `Worker`。`Worker` 里的代码两种情况都一样。

**4、控制面和数据面没有对应的目录名**。这条分界体现在两处：消息的定义，即 `v1/core/sched/output.py` 里的 `SchedulerOutput`；还有依赖的方向，下一节讲。

[第五章](#4-插件化在扩展点上换实现)讲的扩展点也各有自己的目录，下表的路径都在 `vllm/` 下面：

| 扩展点 | 接口定义在 | 内置的实现在 |
|---|---|---|
| `ModelRegistry` | `model_executor/models/registry.py`、`interfaces_base.py` | `model_executor/models/`、`models/` |
| `Platform` | `platforms/interface.py` | `platforms/`：`cuda.py`、`rocm.py`、`cpu.py` 等 |
| `Executor` | `v1/executor/abstract.py` | `v1/executor/`：`multiproc_executor.py`、`ray_executor_v2.py` 等 |
| `KVConnectorBase_V1` | `distributed/kv_transfer/kv_connector/v1/base.py` | `distributed/kv_transfer/kv_connector/v1/` |
| `SchedulerInterface` | `v1/core/sched/interface.py` | `v1/core/sched/`：`scheduler.py`、`async_scheduler.py` |
| `AttentionBackend` | `v1/attention/backend.py` | `v1/attention/backends/` |

Table: 六个扩展点的源码位置

要找某个模块的代码，查下面这张表：

| 想看什么 | 从哪开始 | 在哪个进程 |
|---|---|---|
| chat 接口、请求和响应的格式 | `vllm/entrypoints/openai/chat_completion/`：`api_router.py`、`serving.py`、`protocol.py` | API Server |
| chat template、tokenize | `vllm/renderers/` | API Server |
| 请求的收发和流式输出 | `vllm/v1/engine/async_llm.py` → `AsyncLLM` | API Server |
| 构造引擎的输入 | `vllm/v1/engine/input_processor.py` → `InputProcessor` | API Server |
| detokenize、stop 字符串检查 | `vllm/v1/engine/output_processor.py`、`detokenizer.py` | API Server |
| 和 EngineCore 通信 | `vllm/v1/engine/core_client.py` → `AsyncMPClient`、`DPLBAsyncMPClient` | API Server |
| **主循环（建议从这里读起）** | `vllm/v1/engine/core.py` → `EngineCore.step()`、`step_with_batch_queue()`、`EngineCoreProc` | EngineCore |
| 调度 | `vllm/v1/core/sched/scheduler.py` → `Scheduler.schedule()`、`update_from_output()`；`async_scheduler.py` | EngineCore |
| 请求的状态 | `vllm/v1/request.py` → `Request` | EngineCore |
| KV block 的分配和复用 | `vllm/v1/core/kv_cache_manager.py`、`kv_cache_coordinator.py`、`single_type_kv_cache_manager.py`、`block_pool.py` | EngineCore |
| 把一步交给 Worker | `vllm/v1/executor/abstract.py`、`multiproc_executor.py`、`uniproc_executor.py`、`ray_executor_v2.py` | EngineCore |
| Worker 的主循环 | `vllm/v1/executor/multiproc_executor.py` → `WorkerProc.worker_busy_loop()` | Worker |
| 一张卡的初始化、权重和 KV 显存 | `vllm/v1/worker/gpu_worker.py` → `Worker` | Worker |
| 跑一步 | `vllm/v1/worker/gpu/model_runner.py` → `GPUModelRunner.execute_model()`、`sample_tokens()` | Worker |
| slot、block table、这一步的 batch | `vllm/v1/worker/gpu/`：`states.py`、`block_table.py`、`input_batch.py` | Worker |
| Model | `vllm/model_executor/models/`；一部分模型在 `vllm/models/`，按硬件分子目录 | Worker |
| Attention Backend | `vllm/v1/attention/backends/` | Worker |

Table: 模块、源码与进程的对照（vLLM v0.35.0）

<details markdown="1">
<summary><b>📂 进程之间的消息、通信和启动</b></summary>

| 想看什么 | 从哪开始 |
|---|---|
| API Server 与 EngineCore 之间的消息 | `vllm/v1/engine/__init__.py` → `EngineCoreRequest`、`EngineCoreOutputs` |
| 发给 Worker 的一步 | `vllm/v1/core/sched/output.py` → `SchedulerOutput`、`NewRequestData`、`CachedRequestData` |
| Worker 交回的结果 | `vllm/v1/outputs.py` → `ModelRunnerOutput` |
| 返回给 API 层的文本 | `vllm/outputs.py` → `RequestOutput` |
| KV block 的元数据 | `vllm/v1/core/kv_cache_utils.py` → `KVCacheBlock` |
| HTTP 服务的启动 | `vllm/entrypoints/openai/api_server.py` |
| 共享内存 MessageQueue | `vllm/distributed/device_communicators/shm_broadcast.py` → `MessageQueue` |
| Worker 之间的通信组和通信函数 | `vllm/distributed/parallel_state.py`、`communication_op.py`、`device_communicators/pynccl.py` |
| 启动多个 API Server | `vllm/entrypoints/cli/serve.py` → `run_multi_api_server()`；`vllm/v1/utils.py` → `APIServerProcessManager` |
| 启动 EngineCore 与就绪握手 | `vllm/v1/engine/utils.py` → `launch_core_engines()` |
| 拉起 Worker | `vllm/v1/executor/multiproc_executor.py` → `WorkerProc.make_worker_process()` |
| DP 的协调 | `vllm/v1/engine/coordinator.py` → `DPCoordinator` |

Table: 消息、通信和启动的源码位置

</details>

### 3. 目录之间的依赖

依赖指 Python 的 `import`：A 目录的代码导入 B 目录里的类或函数，就是 A 依赖 B。它和调用不是一回事：EngineCore 每一步都要让 Worker 干活，但两边隔着进程，靠消息联系，`core.py` 不需要导入 Worker 的实现。

![vLLM v0.35.0 主要目录之间的依赖：实线是从上到下的主方向，虚线是反向的依赖](/img/in-post/vllm-architecture-overview-dev-deps.svg)

**说明**：

**1、主方向从上到下**。Frontend 依赖引擎，引擎依赖 Executor，Executor 依赖 Worker，Worker 依赖模型。`config/`、`platforms/`、`distributed/` 各层都用，图里每层只画一条线。

**2、控制面的核心不依赖计算**。`v1/core/` 运行时不导入 `v1/executor/`、`v1/worker/`、`model_executor/` 和 `v1/attention/`。所以调度和 KV 管理的代码可以脱离 GPU 单独测试，换模型、换 kernel 也不影响它。

**3、稳定的代码不直接导入具体实现，只记它的名字**。例如用哪个 Worker 类，由 `platforms/` 填一个字符串：CUDA 上是 `vllm.v1.worker.gpu_worker.Worker`，CPU 上是 `vllm.v1.worker.cpu_worker.CPUWorker`，启动时再按名字加载。模型也一样，注册表里记的是类名和所在的模块。换硬件、换模型因此不用改 Executor 和 ModelRunner。

**4、反向的依赖主要是为了用同一份定义**：

- **消息**：`SchedulerOutput` 定义在 `v1/core/`，由 Scheduler 产生。Executor 要转发它，Worker 要读它，所以都得导入这个类。它们依赖的是数据的格式，不是调度的逻辑。
- **MLA 的公共实现**：`v1/attention/` 里各个 MLA backend 要继承 `model_executor/layers/attention/mla_attention.py` 里的基类，而网络层又要用 Attention Backend 的接口，两个目录就互相依赖了。

**5、这些边界靠约定维持，不是严格的分层**。除了上面两类，还有零散的反向导入，例如 `distributed/` 里的 KVConnector 会用到 `v1/core/` 的 block hash。读代码时，想知道一步怎样走，看[第五章的调用图](#1-一步里谁调用谁)；想知道改一个目录会影响谁，看这张依赖图。

### 4. 编译和打包：一个 wheel 里有什么

发布物是一个 wheel。Python 源码原样打包；CUDA / C++ 源码由 `setup.py` 声明成 `CMakeExtension`，交给 CMake 编译成扩展模块，放进同一个 wheel：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：vLLM v0.35.0（CUDA）的源码与 wheel 里的产物：Python 原样打包，csrc 与 FlashAttention 编译成扩展模块
flowchart LR
    subgraph SRC["源码"]
        PY["<b>vllm/ 下的 .py</b><br/>• entrypoints、v1<br/>• model_executor、distributed"]
        CS["<b>csrc/</b><br/>• layernorm、quantization<br/>• cache、custom all-reduce"]
        CM["<b>csrc/moe/</b><br/>• topk、专家的合并与拆分"]
        CA["<b>csrc/cumem_allocator.cpp</b><br/>• sleep mode 的显存分配器"]
        FA["<b>vllm-project/flash-attention</b><br/>• 编译时拉取，固定 commit"]
    end
    subgraph WHL["wheel 里的产物"]
        W1["<b>vllm/ 下的 .py</b>"]
        W2["<b>_C_stable_libtorch</b><br/>• 注册 torch 自定义算子"]
        W3["<b>_moe_C_stable_libtorch</b>"]
        W4["<b>cumem_allocator</b>"]
        W5["<b>vllm_flash_attn/</b><br/>• _vllm_fa2_C<br/>• _vllm_fa3_C"]
    end
    PY -->|"原样"| W1
    CS -->|"CMake · nvcc"| W2
    CM -->|"CMake · nvcc"| W3
    CA -->|"CMake"| W4
    FA -->|"CMake · nvcc"| W5
    classDef src fill:#f4f4f4,stroke:#888,color:#333
    classDef art fill:#f2eefb,stroke:#7a68a6,color:#2e2450
    class PY,CS,CM,CA,FA src
    class W1,W2,W3,W4,W5 art
```

**说明**：

- **图里是主要的几个**。FlashMLA、DeepGEMM 等标成可选（`optional=True`），目标架构不支持时不产出；`_vllm_fa3_C` 要求 CUDA 12.3 以上。
- **三类进程装的是同一个 wheel，用到的部分不同**。`vllm/platforms/cuda.py` 一导入就加载 `_C_stable_libtorch`，所以 API Server 和 EngineCore 进程里也有它；真正在 GPU 上调用这些 kernel 的，只有跑模型的进程，也就是数据面。

Python 怎样调到这些 kernel，见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#3-forward-里的-kernel-从哪来python-怎样调到-c--cuda--triton)。

## 八、部署视图：进程怎样落到 GPU 上

### 1. 进程数怎样算

三类进程都跑在 CPU 上，由 CPU 执行 Python 代码。其中 Worker 还要占一张 GPU：它把 kernel 提交给这张卡去算，权重和 KV Cache 也放在这张卡的显存里。各有几个，由三个数决定：

**1、EngineCore 的个数 = DP 的份数**（`--data-parallel-size`）。每份有自己的 Scheduler 和 KV Cache，互不共用。

DP 大于 1 时，还会多一个 `DPCoordinator` 进程。它收集每份引擎的排队情况，告诉各个 API Server，好让它们挑一个空一点的；MoE 模型还靠它让各份引擎步调一致。它不参与每一步的计算。

**2、每个 EngineCore 带的 Worker 数 = TP × PP**（`--tensor-parallel-size` × `--pipeline-parallel-size`）。例如 TP=8、PP=2，就是 16 个 Worker，占 16 张 GPU。有三种情况要另外说明：

- **单卡没有单独的 Worker 进程**。只有一张卡时，Worker 是 EngineCore 进程里的一个对象，省掉一次进程间通信。这时 EngineCore 进程兼做 Worker 的事，占用这张 GPU。
- **EP 不增加进程**。MoE 模型的专家分散放在已有的 Worker 上。
- **PCP 要再乘上它的份数**。prompt 很长时，可以让几张卡分着算同一条 prompt，每张算其中一部分 token，这叫 PCP（Prefill Context Parallelism）。它默认是 1，也就是不用。TP=4、PCP=2 时，Worker 数是 4 × 2 = 8。怎样分、什么模型能用，见[《Multi-GPU》的 PCP 一节](/multi-gpu-scaling-strategies.html#3-pcp几张卡分着读一条-prompt)。

**3、API Server 的个数**由 `--api-server-count` 指定。不指定时，默认和 DP 的份数相同。它和 GPU 数无关，只看文本处理忙不忙得过来，见本章第 3 节。

这几种并行各自怎样切模型、什么时候选哪种，见[《Multi-GPU》](/multi-gpu-scaling-strategies.html)。

### 2. 四种常见配置

| 配置 | API Server | EngineCore | Worker 进程 | GPU |
|---|---:|---:|---:|---:|
| 单卡 | 1 | 1 | 0（Worker 在 EngineCore 进程里） | 1 |
| 单机，TP=4 | 1 | 1 | 4 | 4 |
| 两机，TP=8、PP=2 | 1 | 1 | 16 | 16 |
| 单机，DP=2、TP=2 | 2 | 2 | 4 | 4 |

Table: 四种常见配置的进程数和 GPU 数

前三种是官方文档按模型大小给的[建议](https://docs.vllm.ai/en/v0.35.0/serving/parallelism_scaling/)：一张卡放得下，用单卡；一张卡放不下、一台机器放得下，用 TP；一台机器也放不下，用 TP × PP。第四种 DP 是多起几份引擎，提高吞吐。

**卡数不是固定的**。一台机器有几张卡由硬件决定，常见的 GPU 服务器是 8 张，前面的例子用的就是 8 张；这里用 4 张，是为了让图小一点。选配置时受两条限制：

- 总卡数 = DP × PP × PCP × TP，不能超过手上的卡。
- TP 要能整除模型的 attention head 数，否则 head 分不匀，启动时就会报错。

所以同样 8 张卡，可以是 TP=8，也可以是 DP=2、TP=4；后者是 2 个 EngineCore、8 个 Worker 和 1 个 `DPCoordinator`。

下面的部署图里，外框是一台节点。方框颜色和连线线型的含义是：

- **蓝色方框**：不占 GPU 的进程，以及它们用的队列。
- **橙色方框**：占 GPU 的进程。
- **细实线**：控制面的消息，例如请求和 `SchedulerOutput`。只有标着「拉起」的那条是创建进程。
- **虚线**：Worker 交回的 `ModelRunnerOutput`。
- **粗线**：卡和卡之间传激活，走 NCCL。

**1、单卡：两个进程，没有 WorkerProc。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：单卡部署：API Server 与 EngineCoreProc 两个进程，Worker 在 EngineCoreProc 内
flowchart TB
    subgraph N0["节点 · 1 × GPU"]
        direction TB
        API["<b>API Server 进程</b><br/>vllm serve：FastAPI + AsyncLLM"]
        ECP["<b>EngineCoreProc</b><br/>• Scheduler、UniProcExecutor<br/>• Worker / GPUModelRunner 在本进程内<br/>• GPU 0：全部权重 + KV Cache"]
    end
    API <-->|"ZMQ：EngineCoreRequest / EngineCoreOutputs"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API cp
    class ECP dp
```

**2、单机 TP=4：一个 EngineCoreProc 广播给 4 个 WorkerProc。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：单机 TP=4：EngineCoreProc 把 SchedulerOutput 写进共享内存 MessageQueue，4 个 WorkerProc 各读一份，每个 WorkerProc 占一张 GPU
flowchart TB
    subgraph N0["节点 · 4 × GPU · TP=4 的 all-reduce 走机内 NVLink"]
        direction TB
        API["<b>API Server 进程</b>"]
        ECP["<b>EngineCoreProc</b><br/>• Scheduler<br/>• MultiprocExecutor"]
        MQ["<b>rpc_broadcast_mq</b><br/>共享内存 MessageQueue：写一次，4 个 rank 各读一份"]
        W0["<b>WorkerProc rank 0</b><br/>• GPU 0<br/>• 权重分片 + KV Cache"]
        W1["<b>WorkerProc rank 1</b><br/>• GPU 1<br/>• 权重分片 + KV Cache"]
        W2["<b>WorkerProc rank 2</b><br/>• GPU 2<br/>• 权重分片 + KV Cache"]
        W3["<b>WorkerProc rank 3</b><br/>• GPU 3<br/>• 权重分片 + KV Cache"]
    end
    API <-->|"ZMQ"| ECP
    ECP -->|"SchedulerOutput"| MQ
    MQ --> W0 & W1 & W2 & W3
    W0 -.->|"ModelRunnerOutput：只有 output_rank = 0 回传"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API,ECP,MQ cp
    class W0,W1,W2,W3 dp
```

**3、两机 TP=8 × PP=2：节点 0 有完整的控制面，节点 1 只有 WorkerProc。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：两机 TP=8 × PP=2：节点 0 跑 API Server、EngineCoreProc 和 PP stage 0，节点 1 以 --headless 只拉起 PP stage 1 的 8 个 WorkerProc
flowchart TB
    subgraph N0["节点 0 · 8 × GPU · vllm serve --nnodes 2 --node-rank 0"]
        direction TB
        API["<b>API Server 进程</b>"]
        ECP["<b>EngineCoreProc</b><br/>• Scheduler、MultiprocExecutor<br/>• 持有 rpc_broadcast_mq 的写端"]
        S0["<b>WorkerProc rank 0–7</b><br/>• PP stage 0<br/>• 一个 TP=8 组<br/>• GPU 0–7，TP all-reduce 走 NVLink"]
    end
    subgraph N1["节点 1 · 8 × GPU · vllm serve --nnodes 2 --node-rank 1 --headless"]
        direction TB
        HL["<b>headless 启动进程</b><br/>• MultiprocExecutor：只拉起并监控本机 Worker<br/>• 不起 API Server，也不起 EngineCore"]
        S1["<b>WorkerProc rank 8–15</b><br/>• PP stage 1<br/>• 一个 TP=8 组<br/>• GPU 0–7"]
    end
    API <-->|"ZMQ"| ECP
    ECP -->|"SchedulerOutput：本机读共享内存"| S0
    ECP -->|"SchedulerOutput：跨机经 ZMQ"| S1
    S0 ~~~ HL
    HL -->|"拉起"| S1
    S0 ==>|"PP 激活：跨机 NCCL P2P"| S1
    S1 -.->|"ModelRunnerOutput：output_rank = 8，跨机回传"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API,ECP,HL cp
    class S0,S1 dp
```

**说明**：

- 节点 1 用 `--headless` 启动，只拉起本机的 8 个 WorkerProc。也可以用 `--distributed-executor-backend ray`：由 Ray 把 Worker 放到各台机器上，不用逐台启动，Worker 之间的通信不变。
- rank 按 TP 最内层编号，所以 rank 0–7 是 PP stage 0，正好占满节点 0。TP 的 all-reduce 每层都要做，留在机内走 NVLink；跨机的只有 PP 的激活和控制消息。
- `output_rank` 是最后一个 PP stage 的第一个 TP rank：`world_size − tp_size` = 16 − 8 = 8。它在节点 1 上，所以采样结果要跨机回到 EngineCoreProc。

**4、单机 DP=2 × TP=2：两套互不共享 KV 的引擎，前面多了负载均衡。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：单机 DP=2 × TP=2：默认两个 API Server、一个 DPCoordinator、两个 EngineCoreProc，每个 EngineCoreProc 带 2 个 WorkerProc
flowchart TB
    subgraph N0["节点 · 4 × GPU · vllm serve --data-parallel-size 2 --tensor-parallel-size 2"]
        direction TB
        subgraph FE["Frontend 进程"]
            direction LR
            A0["<b>API Server 0</b>"]
            A1["<b>API Server 1</b>"]
            CO["<b>DPCoordinator 进程</b><br/>• 收各 rank 的队列统计<br/>• 发布给 API Server"]
        end
        subgraph R1["DP rank 1"]
            direction TB
            E1["<b>EngineCoreProc</b><br/>自己的 Scheduler + KV Cache"]
            W1["<b>WorkerProc × 2</b><br/>• GPU 2–3<br/>• TP 组"]
        end
        subgraph R0["DP rank 0"]
            direction TB
            E0["<b>EngineCoreProc</b><br/>自己的 Scheduler + KV Cache"]
            W0["<b>WorkerProc × 2</b><br/>• GPU 0–1<br/>• TP 组"]
        end
    end
    FE -->|"请求按负载发给任一 rank"| R0 & R1
    E0 --> W0
    E1 --> W1
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class A0,A1,CO,E0,E1 cp
    class W0,W1 dp
```

**说明**：

- 每个 API Server 都能把请求发给任一 DP rank，按 `DPCoordinator` 发布的负载选。
- 两个 DP rank 的 KV 不共用。同一段前缀要让后面的请求命中，得把它们发给同一个 rank。
- 有多个 API Server 时，`vllm serve` 本身变成只负责启动和监控的父进程（`run_multi_api_server`），图里没有画。

还有一种部署不在这四种里：把 Prefill 和 Decode 拆到两组不同的 vLLM 上，中间传 KV。每一组仍是上面的某一种，见[《PD 分离》](/prefill-decode-disaggregation.html)。

### 3. 文本处理忙不过来：多起几个 API Server

上面每一种配置都可以再用 `--api-server-count` 单独加 API Server。它只加 Frontend 进程，EngineCore、Worker 和 GPU 都不变。以单卡为例：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：--api-server-count 4：四个 API Server 进程共用一个 EngineCoreProc，模型侧进程数不变
flowchart TB
    subgraph N0["节点 · 1 × GPU · vllm serve --api-server-count 4"]
        direction TB
        A0["<b>API Server 0</b>"]
        A1["<b>API Server 1</b>"]
        A2["<b>API Server 2</b>"]
        A3["<b>API Server 3</b>"]
        ECP["<b>EngineCoreProc</b><br/>• 每个 API Server 一对 ZMQ 输入 / 输出 socket<br/>• Worker 在本进程内（UniProcExecutor）"]
    end
    A0 & A1 & A2 & A3 <-->|"ZMQ"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class A0,A1,A2,A3 cp
    class ECP dp
```

文本处理成了瓶颈时才用，例如 prompt 很长、并发很高、每步都要解析 tool call。GPU 已经跑满时，加它没有用。


## 九、场景视图（+1）：沿着时间走一遍

前四个视图是静止的：模块、进程、目录、机器。这一章让它们动起来，看两件事：实例怎样启动，一个请求怎样走完全程。

### 1. 启动：从上往下拉起，从下往上报就绪

```mermaid
%% 图：启动流程：从上往下创建进程，从下往上报告就绪
sequenceDiagram
    participant A as API Server
    participant E as EngineCore
    participant X as Executor
    participant W as Worker × N

    A->>E: 拉起进程，传 VllmConfig
    E->>X: 创建
    X->>W: 每个 rank 拉起一个进程
    W->>W: 初始化设备，加载自己那份权重
    W-->>E: READY
    E->>W: 还剩多少显存？
    W-->>E: 剩余显存
    E->>E: 算出能放多少个 KV block
    E->>W: 分配 KV Cache，warmup
    E->>E: 创建 Scheduler 和 KVCacheManager
    E-->>A: READY
    Note over A: 开始接请求
```

**说明**：

**1、顺序由依赖决定**。加载完权重，才知道剩多少显存；知道剩多少显存，才知道有几个 block；知道有几个 block，Scheduler 才能开始分配。

**2、就绪是逐级报上来的**。少一个 rank，整个实例就不会开始接请求。

- **Worker → Executor，走 pipe**。这是操作系统的进程间管道，Python 里是 `multiprocessing.Pipe`，单向，一头写一头读。Executor 创建 Worker 进程时就把写端交给它。Worker 初始化完，往里写一条消息，里面除了 `READY`，还有自己那条 `response_mqs` 队列的句柄（handle）。
- **为什么不直接用 `MessageQueue`**。回传结果的队列是 Worker 自己建的，Executor 拿到句柄才连得上，所以第一条消息只能走另外的通道。连上以后，每一步的消息就都走 `MessageQueue` 了。
- **EngineCore → API Server，走 ZMQ**。EngineCore 一启动先发 `HELLO` 登记，拿到通信地址和配置；Executor 等齐所有 rank、KV Cache 也分配好以后，再发 `READY`。

**3、启动慢，多半慢在 Worker**：加载权重、编译和 warmup。日志停在哪一步，就去看对应的进程。

**4、多个 API Server 时，由父进程统一拉起**。上图画的是一个 API Server 的情况，EngineCore 归它专用，由它拉起。多个 API Server 共用同一组 EngineCore，不能每个都去拉起一遍；只让其中一个拉起，其余几个又得等它、再向它要通信地址。所以改由 `vllm serve` 这个父进程统一做：

- 先定好 ZMQ 地址，拉起 EngineCore；DP 大于 1 时还有 `DPCoordinator`。
- 再拉起各个 API Server，把地址传给它们。
- 等 EngineCore 都报了 `READY`，之后只负责看着这些进程，有一个退出就把整个实例停掉。

这里的先后只是创建的顺序。父进程不等权重加载完就去拉起 API Server，两边同时初始化。

### 2. 处理一个请求：进门、循环、出门

不管 prompt 多长、几张卡，请求走的都是同一条路。先进 waiting 队列，然后一步一步地循环，满足结束条件就离开：

![处理一个请求：进门时变成 token id，中间循环 schedule、execute、update，结束时归还 KV block](/img/in-post/vllm-architecture-overview-request-sequence.svg)

**说明**：

- **第一次输出就是 TTFT，后面每转一圈是一个 ITL**。循环里多花 1 毫秒，影响的是每一个 token。
- **一圈里不只有这一个请求**。Scheduler 每步挑一批请求一起算，图里只画了一个。
- **EngineCore 不等 Frontend**。它把 `EngineCoreOutputs` 交给输出线程，就回去排下一步；detokenize 慢了，只影响显示，不影响 GPU。
- **代价是 stop 字符串晚一步才停**。文本到了 API Server 才还原出来，发现匹配后再发 ABORT 回去，这时 GPU 可能已经多算了一步。stop token 不一样，EngineCore 自己就能判断。一个 token 从 GPU 回到客户端的每一站，见[《从 token 到响应》](/tokens-to-response-output-parsing.html#1-两类协程的分工)。

**代入一个例子**：Llama-3-70B 跑在 8 张 H100 上，prompt 有 2050 个 token，生成 300 个，没有命中 Prefix Cache，prompt 一步算完：

![代入数字：一个请求转 300 圈，每一圈算几个 token、占几个 block；列和编号与上一张图相同](/img/in-post/vllm-architecture-overview-request-rounds.svg)

**说明**：

- **第 1 圈和后面的 299 圈，走的是同一条路**。差别只在 ④ 定的个数：Prefill 一次算 2050 个，Decode 每圈算 1 个，就是上一圈采样出的那个。
- **block 按需要加，不是一次分够**。33 个 block 装得下 2112 个 token，所以到第 64 圈才加第 34 个。以后每 64 圈加 1 个，结束时是 37 个。
- **Worker 晚一步才知道请求结束了**。EngineCore 当场就归还 block；下一步的 `SchedulerOutput` 带上这个请求的 request id，Worker 收到后才收回它占的 slot。

### 3. 同一个请求，在每一处都是不同的对象

请求每跨过一道边界，就换一个对象。上一节的时序图里都标出了它们：写在箭头旁边的是消息，黄条是长期保存的对象。按图里的编号排成一张表，就能看出谁拿着请求的真实状态，谁只是一次性的消息：

| 走到哪 | 对象 | 在哪个进程 | 里面装着什么 | 活多久 |
|---|---|---|---|---|
| ①→② | `ChatCompletionRequest` | API Server | 文本、采样参数 | 一次 HTTP 请求 |
| ②→③ | `EngineCoreRequest` | API Server → EngineCore | 2050 个 token id、采样参数 | 一条消息 |
| ②–⑩ | **`RequestState`**（`OutputProcessor` 里的） | API Server | detokenize 到哪、已经发出多少文本 | 从收到请求到发完 |
| ③–⑪ | **`Request`** | EngineCore | status、`num_computed_tokens`、`output_token_ids`、block hash | 从排队到结束 |
| ④→⑤ | `SchedulerOutput` | EngineCore → 所有 Worker | 第一次调度的请求用 `NewRequestData`，带全部 token id 和 block id；已经在跑的用 `CachedRequestData`，只带增量；另有每个请求算几个、哪些请求结束了 | 一步 |
| ⑤–⑪ | **`RequestState`**（Worker 里的）的一个 slot | Worker | `Request` 的副本：token id、已算几个 | 从第一次调度到结束 |
| ⑦→⑧ | `ModelRunnerOutput` | output rank → EngineCore | 每个请求采样出的 token id | 一步 |
| ⑧→⑨ | `EngineCoreOutputs` | EngineCore → API Server | 每个请求新增的 token id、结束原因 | 一步 |
| ⑨→⑩ | `RequestOutput` | API Server | 新增的**文本**，再包成 SSE chunk 发出去 | 一个 SSE chunk |

Table: 一个请求在各处的对象

用它把前四个视图对一遍：

1. **每过一道进程边界，信息就少一部分**。过第一道，丢掉文本；过第二道，丢掉 ref_cnt 和 hash，只剩整数。
2. **长期状态有三份**，每个进程一份。EngineCore 里的 `Request` 是权威，决定请求算到哪、什么时候结束；Worker 里的 `RequestState` 是它的副本，供计算用；`OutputProcessor` 里的 `RequestState` 只管文本，和 Worker 里的同名，但是两个不同的类。其余的都是消息，读完就丢，所以换一种传法也不影响两头的模块。
3. **文本只在 API Server 出现**，正好是 Frontend 层的范围。

## 十、本文小结

- **三个目标**：不浪费显存，不浪费 GPU 时间，跟得上变化。
- **五条理念**：怎样达到这三个目标，见下面的表。
- **三层**：Frontend 层转换文本，Engine 层做决定，Worker 层做计算。
- **两个平面**：控制面做决定，只传 id 和数量；数据面做计算，张量只在 GPU 上和 GPU 之间。
- **四个域**：请求、调度、显存、模型，两边的对象靠 request id 和 block id 对上。
- **三类进程**：API Server、EngineCore、Worker，大体对应三层；单卡时 Worker 并进 EngineCore 进程。
- **两道边界**：第一道隔开文本和 token id，第二道隔开控制面和数据面，过边界的只有消息。
- **一个循环**：schedule、execute、update，每一步转一圈，Decode 时通常每个请求出一个 token。

五条理念在架构里各有落点：

| 设计理念 | 落在哪些模块和机制上 | 本文哪里讲 |
|---|---|---|
| 像操作系统管内存那样管显存 | KVCacheManager、BlockPool、KVConnector | [第四章](#四逻辑视图上分层与模块) |
| 不让 GPU 等 CPU | API Server 单独的进程、Async Scheduling、每步只传增量 | [第五章](#五逻辑视图下模块怎样配合)、[第六章](#六进程视图模块跑在哪怎样通信) |
| 调度任务统一抽象成 token 数 | Scheduler、`SchedulerOutput` | [第四章](#四逻辑视图上分层与模块) |
| 控制面与数据面分离 | 三层之间的分界、两道进程边界 | [第五章](#五逻辑视图下模块怎样配合)、[第六章](#六进程视图模块跑在哪怎样通信) |
| 核心稳定，变化留在接口后面 | Executor、Attention Backend、Plugin、Platform 等 | [第五章](#五逻辑视图下模块怎样配合) |

Table: 五条理念和对应的模块

[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html#六由此引出的问题)列出的问题里，有四个落在引擎内部，每一个都有模块承担：

| 四问 | 承担的模块 |
|---|---|
| 这一步谁执行、执行多少 | Scheduler（由 EngineCore 驱动） |
| 状态放哪、怎样复用 | KVCacheManager、BlockPool |
| 怎样算得更快 | ModelRunner、Attention Backend、kernel |
| 怎样扩出去 | Executor、Worker、NCCL |

Table: 四问与承担的模块

后面各篇从 L0 往里走一层，每次打开图上的几个框。vLLM 的主要功能，也在这里对上模块：

| 功能，解决什么问题 | 靠哪些模块 | 里面要回答的问题 | 文章 |
|---|---|---|---|
| **在线服务，兼容 OpenAI API**：换掉地址就能接入 | API Server、Renderer、InputProcessor | messages 怎样变成 token | [《从 messages 到 token》](/messages-to-tokens-chat-template.html) |
| **Continuous Batching**：请求随时进出，GPU 不空等 | **Scheduler** | 这一步给谁算，显存不够时让谁退出 | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| **PagedAttention、Prefix Cache**：显存不留碎片，相同的开头只算一次 | **KVCacheManager** | KV 怎样分块、共用、回收 | [《KV Cache》](/kv-cache-memory-core.html) |
| **高效 kernel、CUDA Graph、Quantization、Speculative Decoding**：每一步算得更快，或少跑几步 | **ModelRunner**、Attention Backend、Speculator | id 怎样变成张量，怎样算得更快 | [《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html) |
| **Streaming、Reasoning、Tool Calling**：边生成边返回，切出思考过程和工具调用 | OutputProcessor、Parser | token 怎样变回文本，tool call 怎样切出来 | [《从 token 到响应》](/tokens-to-response-output-parsing.html) |
| **TP、PP、DP、EP**：一张卡放不下，或者算不过来 | **Executor、Worker** | 模型怎样切到多张卡上 | [《Multi-GPU》](/multi-gpu-scaling-strategies.html) |
| **PD 分离**：Prefill 和 Decode 互不干扰 | KVConnector | KV 怎样从一个实例传到另一个 | [《PD 分离》](/prefill-decode-disaggregation.html) |
| **KV Offloading 与共享**：显存放不下的 KV 存到别处 | KVConnector | KV 怎样存到显存以外，几个实例怎样共用 | [《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| **Multi-LoRA、多模态输入**：一个实例服务多种需求 | Scheduler、ModelRunner 的扩展 | 同一个 batch 里怎样带着不同的 LoRA 和图片 | [《multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html) |
| **Sampling、Structured Output**：每个请求各有各的要求 | Sampler、StructuredOutputManager | 每个请求怎样按自己的规则选 token | [《采样参数与结构化输出》](/output-shapes-sampling-and-structured-output.html) |
| **支持新模型**：新结构不断出现 | Model、Plugin | 新模型怎样接进来 | [《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html) |
| **支持不同硬件**：不只有 NVIDIA GPU | Platform | 新硬件怎样接进来 | [《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html) |
| **Metrics 与调参**：知道慢在哪，改哪个参数 | Metrics、VllmConfig | 从症状找到该改的参数 | [《线上调优》](/tuning-from-symptoms-to-parameters.html) |

Table: 每项功能对应的模块，以及在哪一篇打开

离线批量推理在 Python 脚本里直接调用，入口是 `LLM`，后面用的是同一套模块，本系列不单独成篇。

## 十一、自测

1. 一个请求的 prompt 有 2050 个 token，其中前 1984 个命中 Prefix Cache。这一步的调度结果里，它对应的数字是几？这体现了哪两条设计理念？

   <details markdown="1"><summary>答案</summary>

   66，也就是 2050 − 1984。命中的部分直接共用现成的 block，是「像操作系统管内存那样管显存」；命中之后只是要算的 token 变少，不需要另一套流程，是「调度任务统一抽象成 token 数」。

   </details>

2. 控制面和数据面之间传什么，不传什么？为什么共用一段前缀不用搬 KV？

   <details markdown="1"><summary>答案</summary>

   去的是 `SchedulerOutput`（request id、token 数、block id），回的是 `ModelRunnerOutput`（采样出的 token id）；不传权重、激活和 KV。block id 就是显存里的下标，共用前缀只要把同一个 block id 发给两个请求，再把 ref_cnt 加 1。

   </details>

3. 控制面用 Python 写，什么时候会拖慢 GPU？

   <details markdown="1"><summary>答案</summary>

   CPU 排一步比 GPU 算一步还慢的时候。平时两者重叠，每步的时间等于较长的那个，CPU 的时间看不出来；模型小、卡快、并发高时，GPU 一步很短，CPU 就盖不住了。

   </details>

4. 一个请求能不能进入这一步，由哪个模块决定？它要先问谁？

   <details markdown="1"><summary>答案</summary>

   由 Scheduler 决定。它要先向 KVCacheManager 要 block，要不到就不能算。KVCacheManager 只管元数据，真正的 KV 在 Worker 的显存里。

   </details>

5. Executor 和 Worker 都和「执行」有关，它们各在哪个进程？

   <details markdown="1"><summary>答案</summary>

   Executor 是 EngineCore 进程里的一个对象，负责拉起 Worker、交给它们任务、收回结果。Worker 是单独的进程，每个 rank 一个。只有单卡时，Worker 也在 EngineCore 进程里。

   </details>

6. TP=8 时，`SchedulerOutput` 为什么要发给 8 个 Worker，`ModelRunnerOutput` 却只收一份？

   <details markdown="1"><summary>答案</summary>

   8 个 rank 各有 1/8 的权重，要一起算同一个 batch，安排必须一致，all-reduce 才对得上，所以都要收到。各 rank 的采样结果相同，由 output rank 回一份就够。

   </details>

7. 启动时，为什么要先加载权重，再创建 Scheduler？

   <details markdown="1"><summary>答案</summary>

   Scheduler 要知道一共有多少个 block 才能分配。block 数由剩余显存算出，剩余显存要等权重加载完才知道。

   </details>

8. 有人想把 KV 存到自己的存储系统里，要改 Scheduler 吗？

   <details markdown="1"><summary>答案</summary>

   不用。实现一个 KVConnector，在 `--kv-transfer-config` 里指定。它有两半：scheduler 侧告诉 Scheduler 外面有多少现成的 KV，worker 侧搬数据。

   </details>

9. 现象是 GPU 利用率不高，而 EngineCore 进程占满了一个 CPU 核。问题在哪一层？

   <details markdown="1"><summary>答案</summary>

   在 Engine 层，控制面盖不住了。加 API Server 没有用，因为忙的不是 Frontend；可以用 DP 多起几份 EngineCore。

   </details>

10. 把 DP 从 1 改成 2、TP 从 2 改成 4、`--api-server-count` 从 1 改成 4，各多出什么进程？

    <details markdown="1"><summary>答案</summary>

    DP：多一个 EngineCore 和它带的一组 Worker，还多一个 `DPCoordinator`；没指定 `--api-server-count` 时，API Server 也变成 2 个。TP：每个 EngineCore 多带 2 个 Worker。`--api-server-count`：只多 3 个 API Server，GPU 这边不变。

    </details>

[^q0]: 目标是不浪费显存、不浪费 GPU 时间，还要跟得上模型和硬件的变化。由此有五条理念：像操作系统管内存那样管显存；不让 GPU 等 CPU；调度任务统一抽象成 token 数；控制面与数据面分离；核心稳定，变化留在接口后面。详见[第三章](#三设计目标与五条理念)。
[^q1]: 分三层。**Frontend 层**（API Server、AsyncLLM、Renderer、InputProcessor、OutputProcessor、EngineCoreClient）负责文本和 token id 互相转换，不管先算谁。**Engine 层**（EngineCore、Scheduler、KVCacheManager、StructuredOutputManager、KVConnector、Executor）决定每一步给谁算、算几个、KV 放在哪，不管怎样算。**Worker 层**（Worker、ModelRunner、Model、Attention Backend、Sampler、Speculator）在每张 GPU 上计算，不管选哪些请求。VllmConfig、Plugin、Platform、Metrics 由各层共用。详见[第四章](#四逻辑视图上分层与模块)。
[^q2]: 决定「算什么」的是**控制面**，在 CPU 上，只处理 request id、token id、block id；「执行计算」的是**数据面**，在 GPU 上，只处理权重、激活和 KV Cache。两者之间只有 `SchedulerOutput` 和 `ModelRunnerOutput`，里面是 id、数量和参数，没有权重、激活和 KV。一个请求先在 API Server 变成 token id，经 ZMQ 进入 EngineCore 排队；之后每一步，EngineCore 排好，广播给所有 Worker，其中一个交回采样出的 token id，EngineCore 更新状态、进入下一步，同时把 token id 发回 API Server 变成文本。详见[第五章第 2 节](#2-控制面与数据面过界的是-id数量和参数)和[第九章](#九场景视图1沿着时间走一遍)。
