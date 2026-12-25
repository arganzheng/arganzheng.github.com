---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（03）：vLLM 整体架构与设计理念
subtitle: "vLLM: Overall Architecture and Design Principles"
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-25
---

> **更新 @2026-12-25**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0（2026-12-07）发布于本文日期之后。

> **版本说明**：文件路径、类名和函数名以 vLLM v0.35.0（tag `4cc0dd4`）为准。文中说的 V1 是引擎的架构和源码目录 `vllm/v1/`，不是一个可以选的旧版本：更早的 V0 引擎在 v0.11.0 就删掉了。

[《为什么 LLM Serving 比传统 DL 推理难？》](/why-llm-serving-is-hard.html)说明了难在哪，[《如何衡量一个 LLM Serving 系统？》](/how-to-measure-llm-serving.html)给出了尺子。从这一篇开始看 vLLM 本身。

这一篇相当于 vLLM 的概要设计，只看最上面一层（L0）：有哪些功能，由哪些模块组成，模块放在哪些进程里，彼此怎样配合。每个模块只看它对外的样子，里面怎样实现，由后面各篇逐个打开。

> **vLLM 由哪些模块组成，各自管什么、不管什么？[^q0] 决定「算什么」的部分和真正「去算」的部分怎样分开，一个请求又怎样穿过它们？[^q1]**

## 一、总览：用 4+1 视图看同一个系统

### 1. L0 总图：三层，加一组共用模块

![vLLM 的 L0 总图：Frontend 层、Engine 层、Worker 层，以及各层共用的模块，每个模块标出由哪一篇打开](/img/in-post/vllm-architecture-overview-modules.svg)

**说明**：

- **Frontend 层**面对用户。它把文本变成 token id 交给 Engine 层，再把新的 token id 变回文本。
- **Engine 层**做决定：这一步给哪些请求算，各算几个 token，KV 放在哪。它只用 CPU，不碰张量。
- **Worker 层**做计算。每张 GPU 一份，按 Engine 层的安排跑模型，采样出下一个 token。
- **上面两层是控制面，下面一层是数据面**。这是全图最重要的一条分界，[第三章第 2 节](#2-控制面与数据面过界的只有整数)专门讲。
- **蓝字是文章名**。后面每一篇，都是打开图上的一个或几个框。

### 2. 4+1 视图：同一批东西，换五个角度看

总图只回答了「有什么」。要把一个系统说清楚，还得回答：它们跑在哪些进程里，代码在哪，怎样放到机器上，请求来了怎样流动。

软件架构里有一套现成的办法，叫 Kruchten 4+1 视图。它把**同一批模块**按四种方式各分一次组：

| 视图 | 按什么分组 | 回答什么 |
|---|---|---|
| **逻辑视图** | 职责和调用关系 | 有哪些模块，各管什么 |
| **进程视图** | 进程和线程 | 模块跑在哪，彼此怎样通信 |
| **开发视图** | 源码目录和编译产物 | 去哪读代码，装到机器上的是什么 |
| **部署视图** | GPU 和机器 | 单卡、多卡、多机各起几个进程 |
| **场景视图（+1）** | 时间 | 一个请求来了，前四张图里的东西怎样动起来 |

Table: 4+1 视图各回答什么问题

「+1」不引入新东西。它沿着时间走一遍真实的请求，检查前四张图能不能对上：每一跳传的是什么，跨了哪道进程边界，落在哪张卡上。

### 3. 本篇的主线：先看边界，再看五个视图，最后问为什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从功能出发，把同一批模块重新分组四次，用场景视图对一遍，最后归纳设计决定
flowchart TB
    C2["<b>功能与边界（第二章）</b><br/>• vLLM 提供什么<br/>• 哪些事不归它管"]
    subgraph G1["同一批模块，先看分工和运行（第三、四章）"]
        direction LR
        V1["<b>逻辑视图（第三章）</b><br/>• 控制面与数据面<br/>• 三层模块各管什么<br/>• 四个域的数据对象"]
        V2["<b>进程视图（第四章）</b><br/>• 三类进程<br/>• 两道边界"]
        V1 -- "放进进程" --> V2
    end
    subgraph G2["再看代码和机器（第五、六章）"]
        direction LR
        V3["<b>开发视图（第五章）</b><br/>• 模块在哪个目录<br/>• 编译出什么"]
        V4["<b>部署视图（第六章）</b><br/>• 五种配置<br/>• 各几个进程、几张卡"]
        V3 -- "装到机器上" --> V4
    end
    SC["<b>场景视图（第七章）</b><br/>• 启动<br/>• 一个请求从进门到出门"]
    C8["<b>设计决定（第八章）</b><br/>• 为什么这样分<br/>• 各付出什么代价"]
    C2 -- "谁来提供这些功能" --> G1
    G1 -- "换两种分组" --> G2
    G2 -- "沿时间走一遍，对上前四个视图" --> SC
    SC -- "看清楚了，再问为什么" --> C8
    classDef out fill:#f5f5f5,stroke:#616161
    classDef view fill:#eef5ff,stroke:#5880b4
    classDef code fill:#fff8e1,stroke:#f9a825
    classDef sc fill:#eff9f4,stroke:#4b9477
    class C2,C8 out
    class V1,V2 view
    class V3,V4 code
    class SC sc
```

### 4. 本文的章节安排

| 章 | 视图 | 内容 |
|---|---|---|
| 二 | 功能与边界 | vLLM 和周围系统的关系<br/>功能表：每项功能靠哪个模块 |
| 三 | 逻辑视图 | 谁调用谁<br/>控制面与数据面的分离<br/>Frontend、Engine、Worker 三层和共用模块<br/>核心数据对象的四个域 |
| 四 | 进程视图 | 三类进程和里面的线程<br/>两道边界上的消息 |
| 五 | 开发视图 | 目录之间的调用方向<br/>模块、源码、进程对照表<br/>源码编译成什么 |
| 六 | 部署视图 | 进程数怎样算<br/>五种配置各一张图 |
| 七 | 场景视图（+1） | 启动<br/>处理一个请求：通用流程，再代入一个例子<br/>同一个请求在各处的对象 |
| 八 | 设计理念 | 五个决定的理由和代价<br/>六个可以替换的接口 |
| 九 | 本文小结 | 后面每一篇打开哪个模块 |
| 十 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、功能与边界

### 1. vLLM 和周围的系统

一次 `vllm serve` 启动的是**一个实例**：一组进程，带着若干张 GPU，服务一个基础模型。它和周围的关系是这样的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：vLLM 实例和周围的系统：请求从 Gateway 来，模型从仓库加载，KV 可以存到外面
flowchart TB
    U["<b>应用</b><br/>• 聊天、Agent、批处理"]
    G["<b>Gateway / Router</b><br/>• 多个实例之间选一个<br/>• 鉴权、限流、扩缩容"]
    subgraph V["一个 vLLM 实例"]
        direction TB
        E["<b>vLLM</b><br/>• 收 HTTP 请求，流式返回<br/>• 调度、管理 KV、驱动 GPU"]
    end
    M["<b>模型仓库</b><br/>• 权重、tokenizer、chat template<br/>• LoRA adapter"]
    K["<b>外部 KV 存储（可选）</b><br/>• 几个实例共用"]
    P["<b>监控系统</b><br/>• Prometheus 等"]
    U -- "HTTP" --> G
    G -- "HTTP" --> E
    M -- "启动时加载" --> E
    E <-- "存取 KV" --> K
    P -- "定时读 /metrics" --> E
    classDef own fill:#eef5ff,stroke:#5880b4
    classDef ext fill:#f5f5f5,stroke:#616161
    class E own
    class U,G,M,K,P ext
```

**说明**：

- **蓝框以内是 vLLM 的事**：把一组 GPU 用好，让一个模型又快又稳地服务很多请求。
- **灰框是别的系统**。请求发给哪个实例、实例不够时加几个，由 Gateway 和部署平台决定。单独使用时，应用可以直接连 vLLM。
- **PD 分离和共享 KV 要跨过这条线**：一个实例算出的 KV，另一个实例拿去用。这时 vLLM 负责把 KV 送出去、接进来，请求怎样分配仍由外面的 Router 决定。

### 2. 功能表：每项功能靠哪个模块

| 功能 | 解决什么问题 | 主要靠哪个模块 | 在哪一篇打开 |
|---|---|---|---|
| **接口** | | | |
| 在线服务，兼容 OpenAI API | 换掉地址就能接入 | API Server | [《从 messages 到 token》](/messages-to-tokens-chat-template.html) |
| 离线批量推理 | 在脚本里直接调用 | `LLM` | 本篇 |
| Streaming、Reasoning、Tool Calling | 边生成边返回，切出结构 | OutputProcessor、Parser | [《从 token 到响应》](/tokens-to-response-output-parsing.html) |
| **单机性能** | | | |
| Continuous Batching | 请求随时进出，GPU 不空等 | Scheduler | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| PagedAttention、Prefix Cache | 显存不留碎片，相同的开头只算一次 | KVCacheManager | [《KV Cache》](/kv-cache-memory-core.html) |
| 高效 kernel、CUDA Graph、Quantization、Speculative Decoding | 每一步算得更快，或少跑几步 | ModelRunner、Attention Backend、Speculator | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html) |
| **扩大规模** | | | |
| TP、PP、DP、EP | 一张卡放不下，或者算不过来 | Executor、Worker | [《Multi-GPU》](/multi-gpu-scaling-strategies.html) |
| PD 分离 | Prefill 和 Decode 互不干扰 | KVConnector | [《PD 分离》](/prefill-decode-disaggregation.html) |
| KV Offloading 与共享 | 显存放不下的 KV 存到别处 | KVConnector | [《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| **请求和输出的种类** | | | |
| Multi-LoRA、多模态输入 | 一个实例服务多种需求 | Scheduler、ModelRunner | [《multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html) |
| Sampling、Structured Output | 每个请求各有各的要求 | Sampler、StructuredOutputManager | [《采样参数与结构化输出》](/output-changes-sampling-and-structured-output.html) |
| **适配和运维** | | | |
| 支持新模型 | 新结构不断出现 | Model、Plugin | [《模型适配》](/model-adaptation-architecture.html) |
| 支持不同硬件 | 不只有 NVIDIA GPU | Platform | [《硬件解耦》](/hardware-abstraction-and-portability.html) |
| Metrics 与调参 | 知道慢在哪，改哪个参数 | Metrics、VllmConfig | [《线上调优》](/tuning-from-symptoms-to-parameters.html) |

Table: vLLM 的功能、对应的模块和文章

除了生成文本，vLLM 也支持 Embedding、Classification 和 Rerank 模型（`/v1/embeddings`、`/classify`、`/v1/rerank`）。它们走同一套模块，区别是不用一步步生成，算完就返回结果。本系列只讲生成。

## 三、逻辑视图：有哪些模块，各管什么

### 1. 谁调用谁

总图按层摆放，下面这张图画的是一步里的调用方向：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 280}}}%%
%% 图：vLLM 的逻辑视图：CPU 上的控制面只处理元数据，GPU 上的数据面只处理张量，两者只经 SchedulerOutput / ModelRunnerOutput 交互
flowchart TB
    Client["Client / OpenAI SDK"]

    subgraph CP["控制面 · CPU · 只处理元数据"]
        direction TB
        API["<b>API Server</b><br/>• FastAPI + uvicorn"]
        AsyncLLM["<b>AsyncLLM</b><br/>• InputProcessor：校验、打包<br/>• OutputProcessor：detokenize、流式输出"]
        EngineCore["<b>EngineCore</b><br/>• step() 主循环"]
        Scheduler["<b>Scheduler</b><br/>• 请求状态<br/>• 每步给谁几个 token"]
        SOManager["<b>StructuredOutputManager</b><br/>• 语法约束 bitmask"]
        KC["<b>KVConnector</b><br/>• 显存以外有没有现成的 KV"]
        KVCacheManager["<b>KVCacheManager</b><br/>• 每个请求占哪些 block"]
        BlockPool["<b>BlockPool</b><br/>• 空闲队列、ref_cnt<br/>• 前缀 hash 表"]
    end

    EX["<b>Executor</b><br/>• EngineCore 进程里的一个对象<br/>• 把一步广播给所有 Worker"]

    subgraph DP["数据面 · GPU · 只处理张量"]
        direction TB
        Worker["<b>Worker × N</b><br/>• 每个 TP / PP rank 一个<br/>• ModelRunner：准备输入、forward、采样"]
        Attn["<b>Model、Attention Backend</b><br/>• FlashAttention / FlashInfer 等"]
        Mem["<b>GPU 显存</b><br/>• 权重分片<br/>• KV Cache<br/>• 激活"]
        NCCL["<b>NCCL</b><br/>• rank 之间 all-reduce / P2P"]
    end

    Client -->|HTTP| API
    API --> AsyncLLM
    AsyncLLM -->|"EngineCoreRequest（ZMQ）"| EngineCore
    EngineCore -->|"1、schedule()"| Scheduler
    Scheduler --> SOManager
    Scheduler --> KC
    Scheduler --> KVCacheManager
    KVCacheManager --> BlockPool
    BlockPool ~~~ EX
    EngineCore ==>|"2、SchedulerOutput：request id、token 数、新 block id"| EX
    EX ==>|广播给每个 rank| Worker
    Worker ==>|"3、ModelRunnerOutput：采样出的 token id"| EngineCore
    Worker --> Attn
    Attn --> Mem
    Worker -.- NCCL

    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    classDef edge fill:#f4f4f4,stroke:#888,color:#333
    class API,AsyncLLM,EngineCore,Scheduler,SOManager,KC,KVCacheManager,BlockPool cp
    class Worker,Attn,Mem,NCCL dp
    class EX,Client edge
```

**说明**：

- **EngineCore 是中间人**。Scheduler 和 Executor 互相不认识，都由 EngineCore 调用。
- **KV block 只由 Scheduler 去要**。分到了 block，请求才能算；没有 block，就得等。所以「能不能算」和「有没有地方放 KV」是同一个决定。
- **Worker 不会反过来问 Scheduler**。它收到什么就算什么。
- **粗箭头是控制面和数据面之间唯一的来往**，下一节单独看。

### 2. 控制面与数据面：过界的只有整数

#### 2.1 两半各拿着什么

vLLM 把系统分成两半：

- **控制面**在 CPU 上，决定「算什么」。它只处理元数据：request id、token id、block id、每步的调度决策。
- **数据面**在 GPU 上，负责「去算」。它只处理张量：权重、激活和 KV Cache。

代入 Llama-3-70B、8 张 H100、prompt 2050 个 token 的第 1 步，两边手里的东西是这样的：

![控制面和数据面各拿着什么：控制面有 Request 和 KVCacheBlock，数据面有权重、KV Cache 和激活，过界的只有整数](/img/in-post/vllm-architecture-overview-planes.svg)

**说明**：

- **去的是 `SchedulerOutput`**。第一次调度的请求带上全部 prompt token id、采样参数和 block id；已经在跑的请求只带增量：这一步算几个 token，新分到哪些 block。
- **回的是 `ModelRunnerOutput`**，主体是每个请求采样出的 token id。需要时再带上 logprobs。
- **从不过界的是权重、激活和 KV Cache**。控制面里的「block」只是一个小对象，记着 block id、ref_cnt 和 hash；真正的 K、V 在显存里，block id 就是它的下标。
- **激活在 Worker 之间直接传**，走 NCCL，不经过 EngineCore。

有三个例外，它们过界时都在 CPU 内存里，和权重、KV 相比小得多：

- 多模态请求和直接传 embedding 的请求，第一次调度时带一次输入张量；
- Structured Output 的 bitmask，每步随采样下发；
- Embedding 这类 pooling 模型，交回的结果本身就是张量。

#### 2.2 分开以后得到什么

1. **消息大小和模型大小无关**。一步的 `SchedulerOutput` 只随 batch 里的请求数和新 block 数变化，8B 和 671B 的模型差不多大。所以用一块共享内存就能广播给所有 rank。
2. **管理 KV 不用搬数据**。分配、共享、释放、抢占，在控制面都只是改几个整数。两个请求共用一段前缀，就是把同一个 block id 发给它们。
3. **调度状态只有一份**。Scheduler 和 KVCacheManager 只在 EngineCore 里，所有 rank 收到同一个决定。单卡、多卡、Ray 之间切换，换的只是中间那个 Executor。
4. **两边可以同时干活**。GPU 在算第 N 步时，CPU 已经在排第 N+1 步。

代价是同一件事记了两份：控制面有元数据，数据面有实物，两边必须一直对得上。对不上时没有办法重新核对，所以一个 Worker 出错，整个引擎就停。

#### 2.3 控制面用 Python 写，为什么不拖慢 GPU

两半用的语言不同：

| 部分 | 语言 | 做什么 | 为什么选它 |
|---|---|---|---|
| Frontend、调度 | Python | 请求管理、调度策略、KV block 分配 | 条件多、数据结构灵活、改得勤 |
| 输入准备 | Python + PyTorch | 拼张量、更新 block table | 直接用 PyTorch 的张量接口 |
| forward | C++ / CUDA（经 PyTorch） | 矩阵乘、Attention、MLP | 要榨干算力 |
| 自定义算子 | CUDA / Triton | 融合的 Attention、RoPE、MoE kernel | 针对硬件优化 |
| 卡间通信 | C++（NCCL） | all-reduce、all-gather | 直接在显存之间传 |

Table: 控制面和数据面的语言分工

Python 慢，但只要它和 GPU 的时间重叠，就看不出来。假设 CPU 排一步要 3 ms，GPU 算一步要 10 ms：

![控制面和数据面一前一后时每步 13 ms，Async Scheduling 让两者重叠后每步 10 ms](/img/in-post/vllm-architecture-overview-overlap.svg)

**说明**：

- **一前一后**：每步是两段时间相加，13 ms。GPU 有近四分之一的时间在等。
- **重叠**：每步是两段里较长的那个，10 ms。这就是 Async Scheduling，默认开启，遇到不兼容的配置会自动关掉。
- **前提是 CPU 比 GPU 快**。模型越小、卡越快、并发越高，这个前提越难满足。

前提不满足时影响很大。vLLM 团队在 [v0.6.0 的发布说明](https://vllm.ai/blog/2024-09-05-perf-update)里给过一组优化之前的数字：Llama-3-8B 跑在单张 H100 上，HTTP 服务占 33% 的时间，调度占 29%，GPU 计算只占 38%。后来把 Frontend 搬进单独的进程、异步调度，都是冲着它来的。上一步的 token 还没回来，下一步怎样排，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#提前排好下一步async-scheduling)。

> [!NOTE] Java 经验参照：热点之外的那层可以慢
>
> 「业务逻辑用高级语言，矩阵运算交给原生库」在 Java 里也常见，通常的担心是 JNI 调用太频繁。这里的分界不是函数调用，是进程边界加设备边界，一步只来回一次，传的又只有整数。所以判断标准也不一样：不数跨了多少次，只比两个时间，CPU 排一步是不是短于 GPU 算一步。

### 3. Frontend 层：文本和 token id 互相转换

从这里开始逐层看模块。每个模块看四件事：管什么、收什么、交出什么、手里长期存着什么。

| 模块 | 管什么 | 收什么 | 交出什么 | 长期存着什么 |
|---|---|---|---|---|
| **API Server** | HTTP 接口，SSE 流式返回 | HTTP 请求 | HTTP 响应 | 每个连接的状态 |
| **`LLM`** | 离线接口，一次收一批 prompt | Python 调用 | 一批完整结果 | 无 |
| **Renderer** | chat template、tokenize、处理图片等输入 | messages | token id | tokenizer、chat template |
| **InputProcessor** | 校验采样参数，打包 | token id、采样参数 | `EngineCoreRequest` | 无 |
| **EngineCoreClient** | 和 EngineCore 收发消息 | `EngineCoreRequest` | `EngineCoreOutputs` | 连接 |
| **OutputProcessor** | detokenize、stop 字符串检查、整理 logprobs | `EngineCoreOutputs` | `RequestOutput` | 每个请求已还原到哪里 |

Table: Frontend 层的模块

- **不归它管**：什么时候算、先算谁。请求交出去以后，它只等结果。
- **`AsyncLLM` 把后面三个串起来**。它是在线服务的异步引擎接口，自己不做重活：收到请求，交给 InputProcessor 打包，经 EngineCoreClient 发出去，再用 OutputProcessor 处理结果。
- **离线用的是同一个引擎**。`LLM` 背后是 `LLMEngine`，同步调用；InputProcessor、OutputProcessor 和 EngineCore 都一样。后面都以在线服务为例。
- **EngineCoreClient 有几种实现**。在线服务用 `AsyncMPClient`；DP 有多个 EngineCore 时用 `DPLBAsyncMPClient`，它还负责挑一个负载低的；`InprocClient` 把 EngineCore 放进调用方的进程里，适合调试。

### 4. Engine 层：每一步都由它决定

| 模块 | 管什么 | 收什么 | 交出什么 | 长期存着什么 |
|---|---|---|---|---|
| **EngineCore** | 主循环 `step()` | `EngineCoreRequest` | `EngineCoreOutputs` | 下面几个模块 |
| **Scheduler** | 这一步给哪些请求算，各算几个 token | 新请求、上一步的结果 | `SchedulerOutput` | 所有请求的状态 |
| **KVCacheManager** | 给请求分配和回收 KV block，查 Prefix Cache | 请求、要几个 token 的位置 | block id | 每个 block 的元数据 |
| **StructuredOutputManager** | 算出这一步哪些 token 符合语法 | grammar、已生成的 token | bitmask | 编译好的 grammar |
| **KVConnector** | 到显存以外找 KV、存 KV | 请求 | 能取回多少、该存哪些 | 由具体实现决定 |
| **Executor** | 拉起 Worker，把一步交给它们，收回结果 | `SchedulerOutput` | `ModelRunnerOutput` | Worker 的连接 |

Table: Engine 层的模块

**不归它管**：怎样算。模型是什么结构、用哪个 kernel，它都不知道。

**EngineCore** 创建时依次建好三样东西，顺序不能换：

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

之后反复调用 `step()`，每次做三件事：让 Scheduler 排好，交给 Executor 去算，拿结果更新请求状态。

**Scheduler** 管两个队列，waiting 和 running：

- **它不分 Prefill 和 Decode 两个阶段**。每个请求只有两个数：一共有多少个 token，已经算了多少个。一步分到几千个，就是 Prefill；分到 1 个，就是 Decode；额度不够只分到一部分，就是 Chunked Prefill。
- **每步有两条上限**：总共算多少个 token（`max_num_batched_tokens`），同时跑多少个请求（`max_num_seqs`）。
- **先排 running，再接 waiting**。running 的请求要不到 block，就让其中一个退出来，把 block 让给别人，以后重算。这叫 Preemption。

一次 `schedule()` 的完整流程，见[《Scheduler》](/scheduler-batch-and-fairness.html#7-scheduler-的核心源码逻辑)的流程图。

**KVCacheManager** 记着每个请求占了哪些 block，block 从 **BlockPool** 里拿。BlockPool 有三样东西：

- **全部 block**：每个只有 block id、ref_cnt 和 hash。
- **空闲队列**：ref_cnt 为 0 的 block。取的时候从队头拿。
- **hash 表**：从内容的 hash 查到 block。新请求的开头和以前的一样，就能查到现成的 block，ref_cnt 加 1，直接共用。

这几个对象怎样互相引用，见[《KV Cache》](/kv-cache-memory-core.html#3-源码解密核心数据结构)的数据结构图。

**KVConnector** 分成两半：scheduler 侧决定存取什么，worker 侧动手搬。不做 PD 分离、也不做 KV Offloading 时，没有这个模块。

**Executor** 有几种实现，区别在于怎样拉起 Worker：

| 实现 | 怎样拉起 Worker | 什么时候用 |
|---|---|---|
| `UniProcExecutor` | 不拉起，Worker 就在 EngineCore 进程里 | 单卡，默认 |
| `MultiprocExecutor` | 每张卡一个子进程 | 多卡，默认；也支持多机 |
| `RayExecutorV2` | 每张卡一个 Ray actor | `--distributed-executor-backend ray` |
| `ExecutorWithExternalLauncher` | 由外部程序（如 torchrun）拉起 | 离线推理、强化学习训练 |

Table: Executor 的主要实现

`RayExecutorV2` 继承自 `MultiprocExecutor`，通信也是同一套，只换了拉起进程的方法。所以用不用 Ray 是部署方式的差别，不是执行方式的差别，EngineCore 的代码一行都不用改。

### 5. Worker 层：每张 GPU 一份

| 模块 | 管什么 | 收什么 | 交出什么 | 长期存着什么 |
|---|---|---|---|---|
| **Worker** | 一张 GPU 的初始化、权重加载、KV 显存 | Executor 的调用 | 执行结果 | 设备和通信环境 |
| **ModelRunner** | 跑完一步 | `SchedulerOutput` | `ModelRunnerOutput` | 每个请求的 slot |
| **Model** | 某一种模型的网络结构 | 输入张量 | hidden states | 这张卡的权重 |
| **Attention Backend、kernel** | Attention、MoE 等最重的计算 | Q、K、V 等张量 | 计算结果 | 无 |
| **Sampler** | 按每个请求的参数选 token | logits | token id | 无 |
| **Speculator** | 先猜几个 token，下一步一起验证 | hidden states 等 | draft token | draft 模型 |

Table: Worker 层的模块

**不归它管**：选哪些请求、KV 放哪、什么时候结束。

**Worker 管「这张卡上有什么」**：

1. 初始化设备，加入 TP / PP 的通信组；
2. 加载自己那一份权重；
3. 量出剩余显存，一次性分配 KV Cache；
4. 创建 ModelRunner，把 Executor 的 `execute_model()` 转给它。

**ModelRunner 管「这一步怎么算」**：

1. **准备输入**：按 `SchedulerOutput` 更新每个请求的 slot，拼出这一步的 token id、position 和 KV 写入位置；
2. **forward**：调用 Model 和 Attention Backend，读写 KV Cache，能用 CUDA Graph 时走录好的图；
3. **采样**：从 logits 选出每个请求的下一个 token。

**显存里长期放着两样东西**：权重和 KV Cache。权重加载后不变；KV Cache 启动时一次分好，之后只改内容，不再申请和释放。

Prefill 和 Decode 走的是同一条路，ModelRunner 把它们拼在一起，一次 forward 算完。两者的数据流有什么不同，为什么一个费算力、一个费读显存，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#6-一次-forward-里prefill-和-decode-各怎样走)的对照图和对比表。

### 6. 各层共用：VllmConfig、Plugin、Platform、Metrics

| 模块 | 管什么 | 谁在用 |
|---|---|---|
| **VllmConfig** | 把启动参数汇成一份配置，里面再分 model、scheduler、cache、parallel 等几组 | 所有模块，启动时各取所需 |
| **Plugin** | 从别的 Python 包里加模型、硬件、接口、指标，不改 vLLM 源码 | 启动时加载 |
| **Platform** | 告诉其他模块这台机器是什么硬件，该用哪个 Worker、哪个 Attention Backend | 配置检查、Worker 层 |
| **Metrics** | 收集排队、时延、KV 用量，从 `/metrics` 提供 | 监控系统 |

Table: 各层共用的模块

### 7. 核心数据对象：四个域，两个 id

模块看完了，再看它们手里的数据。按「归谁管」来分，核心对象落在四个域里，每个域再按控制面和数据面分成两半：

![四个域的核心数据对象：请求域、调度域、显存域、模型域，左边在控制面，右边在数据面，靠 request_id 和 block_id 对上](/img/in-post/vllm-architecture-overview-domains.svg)

**说明**：

- **请求域**：`Request` 是权威，Worker 里的 `RequestState` 只是副本，靠每步的增量跟着更新，从不写回。
- **调度域**：只活一步的消息，去一条，回一条。
- **显存域**：唯一可以**跨请求共享**的域。`KVCacheBlock` 的 ref_cnt 大于 1，就是有几个请求在共用它；Prefix Cache 靠的就是这一点。
- **模型域**：只在数据面，控制面没有对应的对象。
- **四个域各对应一类问题**：请求域是输入；调度域回答「这一步给谁算、算几个 token」；显存域回答「KV 怎样存、怎样共用」；模型域回答「怎样算得更快」。后面各篇就是按这几类问题展开的。

两个进程看不到对方的对象，全靠两个 id 对上：**request_id 说明是谁，block_id 说明 K、V 在哪**。由此有三点容易想错：

1. **ref_cnt 和 hash 不会发给 Worker**。一段前缀有没有命中，Worker 并不知道，它只是发现这个请求要算的 token 变少了。
2. **`RequestState` 不会往回传**。两边一旦对不上，结果就是错的，没有「重新读一遍」来补救。
3. **释放 block 不会动显存**。只是 ref_cnt 减 1，K、V 还留在原处，直到别的请求拿到这个 block、写进新的内容。

block id 怎样分配和命中，见[《KV Cache》](/kv-cache-memory-core.html)；request id 和 block id 怎样一步步变成显存里的一格，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#代入一个例子从-request_id-到显存里的一格)。

> [!NOTE] Java 经验参照：权威数据与本地副本
>
> `Request` 和 `RequestState` 的关系，像数据库里的一行和靠消息增量更新的本地缓存。有一处不一样：本地缓存发现不一致，可以丢掉重读；这里没有这条路，只能靠每一步的消息不丢、不重。所以 Worker 出错退出时，整个引擎也跟着停，而不是丢掉这个 Worker 接着跑。

## 四、进程视图：模块跑在哪，怎样通信

### 1. 三类进程

模块按职责分，进程按运行时分。在线服务把上面这些模块放进三类进程：

![模块分别落在 API Server、EngineCore、Worker 三类进程里，以及进程之间的消息](/img/in-post/vllm-architecture-overview-processes.svg)

**说明**：

- **API Server 进程**放 Frontend 层。每个请求一个 asyncio 协程，另有一个公共协程统一收结果。要处理的文本多了，就用 `--api-server-count` 多起几个。
- **EngineCore 进程**放 Engine 层，有三个线程。输入线程和输出线程负责收发和编解码，主线程只管跑 `step()`，见[《Scheduler》](/scheduler-batch-and-fairness.html#5-调度循环跑在哪里enginecoreproc-的三个线程与-step)。
- **Worker 进程**放 Worker 层，每个 TP / PP rank 一个。主循环从队列里取出调用，执行，再把结果放回去，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。

源码里后两类进程的类名是 `EngineCoreProc` 和 `WorkerProc`。有三处和「一层对一类进程」不一样：

- **Executor 不是进程**。它是 EngineCore 进程里的一个对象，负责和 Worker 打交道。
- **KVConnector 跨两类进程**，scheduler 侧和 worker 侧各一半。
- **单卡没有 Worker 进程**。Worker 就在 EngineCore 进程里，一共两个进程。

离线使用时，你的脚本所在的进程代替了 API Server 进程，EngineCore 默认仍是单独的进程。

### 2. 两道边界上传什么

![API Server、EngineCoreProc 与 WorkerProc 之间的 IPC 边界和消息内容](/img/in-post/vllm-request-lifecycle-process-boundaries.svg)

**说明**：

- **ADD** 送来一个新请求；**ABORT** 在客户端断开时取消请求；**UTILITY** 用来调用引擎的管理方法，例如清空 Prefix Cache、加载 LoRA。
- **`SchedulerOutput`** 里装着这一步算哪些请求、各算几个 token、KV 写进哪些 block。新请求带全部内容，已经在跑的只带增量。
- **激活走第三条路**：TP 的 all-reduce、PP 的 P2P 都在 Worker 之间直接传，两道边界都不经过。

两道边界的作用不同：

- **第一道边界隔开文本和 token id**。EngineCore 和 Worker 从头到尾见不到文本，也不需要 tokenizer。
- **第二道边界就是控制面和数据面的分界**。单卡时没有这道进程边界，它退化成一次普通的函数调用，但传的东西不变。

第二道边界一去一回并不对称：

- **去的时候写一次，每个 Worker 都读**。TP=8 时，8 张卡各有 1/8 的权重，要一起算同一个 batch。这一步有谁、各算几个 token、KV 写到哪个 block，8 个 rank 必须一致，forward 里的 all-reduce 才对得上。
- **回的时候只有一个 Worker 发**，叫 output rank。TP 的各个 rank 采样结果相同，收一份就够；PP 只有最后一段算得出 logits，所以由最后一段的第一个 rank 来回。

## 五、开发视图：模块在哪个目录，编译成什么

前两章按职责和进程分组，这一章按源码目录分组。

### 1. 目录之间谁调用谁

和一条请求有关的目录有十个：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：vLLM v0.35.0 的源码目录：实线是一条请求的调用方向，虚线是进程之间的消息
flowchart TB
    subgraph PA["API Server 进程"]
        direction LR
        EP["<b>vllm/entrypoints/</b><br/>• HTTP 接口<br/>• 命令行 vllm serve"]
        RD["<b>vllm/renderers/</b><br/>• chat template、tokenize"]
        EN1["<b>vllm/v1/engine/</b><br/>• async_llm.py<br/>• input_processor.py<br/>• output_processor.py"]
        EP --> RD
        EP --> EN1
    end
    subgraph PE["EngineCore 进程"]
        direction LR
        EN2["<b>vllm/v1/engine/core.py</b><br/>• 主循环"]
        CO["<b>vllm/v1/core/</b><br/>• sched/：Scheduler<br/>• KVCacheManager、BlockPool"]
        EX["<b>vllm/v1/executor/</b><br/>• 拉起和驱动 Worker"]
        EN2 --> CO
        EN2 --> EX
    end
    subgraph PW["Worker 进程"]
        direction LR
        WK["<b>vllm/v1/worker/</b><br/>• gpu_worker.py<br/>• gpu/model_runner.py"]
        ME["<b>vllm/model_executor/</b><br/>• 模型定义<br/>• TP 的并行线性层"]
        AT["<b>vllm/v1/attention/</b><br/>• FlashAttention、Triton 等 backend"]
        CS["<b>csrc/</b><br/>• CUDA / C++ kernel"]
        WK --> ME --> AT
        ME --> CS
    end
    DI["<b>vllm/distributed/</b><br/>• parallel_state：TP / PP 通信组<br/>• pynccl：NCCL 封装<br/>• shm_broadcast：MessageQueue"]
    PW -. "collective" .-> DI
    PE -. "广播" .-> DI
    PA -. "core_client.py 发 ZMQ 消息" .-> PE
    PE -. "共享内存 MessageQueue" .-> PW
    classDef api fill:#eef5ff,stroke:#5880b4
    classDef core fill:#fff8e1,stroke:#c98a1b
    classDef work fill:#eff9f4,stroke:#4b9477
    class EP,RD,EN1 api
    class EN2,CO,EX core
    class WK,ME,AT,CS work
```

**说明**：

- `vllm/v1/engine/` 分在两个进程里：`core.py` 在 EngineCore，`async_llm.py` 等在 API Server。目录是按功能分的，不是按进程分的。
- `vllm/distributed/` 各处都用：共享内存 MessageQueue 和 NCCL 的封装都在那里。
- 代码里的 `import` 并不严格按这个方向，常有下层引用上层定义的数据结构。读代码时跟着图里的箭头走，不要跟着 `import` 走。例如 Model 引用 `vllm/distributed/` 里的通信函数，KVConnector 的实现引用 `SchedulerOutput` 的定义。

### 2. 模块、源码和进程对照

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
| Model | `vllm/model_executor/models/` | Worker |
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

### 3. 编译和打包：一个 wheel 里有什么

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

Python 怎样调到这些 kernel，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#5-forward-里的-kernel-从哪来python-怎样调到-c--cuda--triton)。

## 六、部署视图：进程怎样落到 GPU 上

### 1. 进程数怎样算

API Server 和 EngineCore 只用 CPU，每个 Worker 占一张 GPU。各有几个，由三个数决定：

- **EngineCore 的个数 = DP 的份数**（`--data-parallel-size`）。每份有自己的 Scheduler 和 KV Cache，互不共用。
- **每个 EngineCore 带的 Worker 数 = TP × PP**（`--tensor-parallel-size` × `--pipeline-parallel-size`）。用 PCP 让几张卡分担 Prefill 时，再乘上它的份数。
- **API Server 的个数**由 `--api-server-count` 指定。不指定时，默认和 DP 的份数相同。

另有三条补充：

- **单卡没有 Worker 进程**。只有一张卡时，Worker 直接跑在 EngineCore 进程里，省掉一次进程间通信。
- **EP 不增加进程**。MoE 模型的专家分散放在已有的 Worker 上。
- **DP 多一个 `DPCoordinator` 进程**。它收集每份引擎的排队情况，告诉各个 API Server，好让它们挑一个空一点的；MoE 模型还靠它让各份引擎步调一致。它不参与每一步的计算。

这几种并行各自怎样切模型、什么时候选哪种，见[《Multi-GPU》](/multi-gpu-scaling-strategies.html)。

### 2. 五种常见配置

| 配置 | API Server | EngineCore | Worker 进程 | GPU |
|---|---:|---:|---:|---:|
| 单卡 | 1 | 1 | 0（在 EngineCore 里） | 1 |
| 单机，TP=4 | 1 | 1 | 4 | 4 |
| 两机，TP=8、PP=2 | 1 | 1 | 16 | 16 |
| 单机，DP=2、TP=2 | 2 | 2 | 4 | 4 |
| 单卡，4 个 API Server | 4 | 1 | 0（在 EngineCore 里） | 1 |

Table: 五种配置的进程数和 GPU 数

下面五张部署图里，外框是一台节点，蓝色是只用 CPU 的进程，橙色是占 GPU 的进程。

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
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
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

**5、多 API Server：只加 Frontend 进程，模型侧不变。**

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

文本处理成了瓶颈时用这种方式，例如 prompt 很长、并发很高、每步都要解析 tool call。GPU 已经跑满时，加它没有用。

还有一种部署不在这五种里：把 Prefill 和 Decode 拆到两组不同的 vLLM 上，中间传 KV。每一组仍是上面的某一种，见[《PD 分离》](/prefill-decode-disaggregation.html)。

## 七、场景视图（+1）：沿着时间走一遍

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

- **顺序由依赖决定**。加载完权重，才知道剩多少显存；知道剩多少显存，才知道有几个 block；知道有几个 block，Scheduler 才能开始分配。
- **就绪是逐级报上来的**。Worker 准备好了，经 pipe 告诉 Executor；Executor 等齐所有 rank。EngineCore 一启动先发 `HELLO` 登记，拿到通信地址和配置，全部初始化完再发 `READY`。少一个 rank，整个实例就不会开始接请求。
- **启动慢，多半慢在 Worker**：加载权重、编译和 warmup。日志停在哪一步，就去看对应的进程。
- **启动多个 API Server 时，顺序反过来**。`vllm serve` 先拉起 EngineCore，再拉起各个 API Server，自己只负责看着它们。

### 2. 处理一个请求：进门、循环、出门

不管 prompt 多长、几张卡，请求走的都是同一条路。先进 waiting 队列，然后一步一步地循环，满足结束条件就离开：

```mermaid
%% 图：处理一个请求：进门时变成 token id，中间循环 schedule、execute、update，结束时归还 KV block
sequenceDiagram
    participant C as Client
    participant A as API Server
    participant E as EngineCore
    participant S as Scheduler
    participant K as KVCacheManager
    participant W as Worker × N

    C->>A: POST /v1/chat/completions（文本）
    A->>A: chat template、tokenize
    A->>E: EngineCoreRequest（token id）
    E->>S: 建 Request，status = WAITING

    loop 每一步 step()，直到结束
        rect rgb(234, 242, 251)
            Note over E,K: 控制面：决定这一步算什么
            E->>S: schedule()
            S->>K: get_computed_blocks()：查 Prefix Cache<br/>allocate_slots()：分配新 block
            K-->>S: KVCacheBlocks（或 None：block 不够）
            S-->>E: SchedulerOutput（谁算、算几个、block id）
        end
        E->>W: Executor.execute_model(SchedulerOutput)，广播给每个 rank
        rect rgb(253, 240, 230)
            Note over W: 数据面：去算
            W->>W: 准备输入：input_ids / positions / slot_mapping<br/>forward：读写 KV Cache，得到 logits<br/>采样：logits → token id
        end
        W-->>E: ModelRunnerOutput（采样出的 token id，只有 output rank 回）
        E->>S: update_from_output()：更新 Request，检查 stop token / max_tokens
        E-->>A: EngineCoreOutputs（新的 token id）
        A->>A: detokenize、stop 字符串检查
        A-->>C: SSE chunk（文本）
    end

    S->>K: free(request)：归还所有 block
    A-->>C: data: [DONE]
```

**说明**：

- **第一次输出就是 TTFT，后面每转一圈是一个 ITL**。循环里多花 1 毫秒，影响的是每一个 token。
- **一圈里不只有这一个请求**。Scheduler 每步挑一批请求一起算，图里只画了一个。
- **EngineCore 不等 Frontend**。它把 `EngineCoreOutputs` 交给输出线程，就回去排下一步；detokenize 慢了，只影响显示，不影响 GPU。
- **代价是 stop 字符串晚一步才停**。文本到了 API Server 才还原出来，发现匹配后再发 ABORT 回去，这时 GPU 可能已经多算了一步。stop token 不一样，EngineCore 自己就能判断。一个 token 从 GPU 回到客户端的每一站，见[《从 token 到响应》](/tokens-to-response-output-parsing.html#1-两类协程的分工)。

**代入一个例子**：Llama-3-70B 跑在 8 张 H100 上，prompt 有 2050 个 token，生成 300 个，没有命中 Prefix Cache，prompt 一步算完：

![一个请求从进门到出门：四类角色、十一步，中间的虚线框转 300 圈](/img/in-post/vllm-request-lifecycle-whole-path.svg)

**说明**：

- **进门（①–③）**：API Server 把对话变成 2050 个 token id，EngineCore 让它排队。
- **第 1 圈（④–⑩）是 Prefill**：2050 个 token 全部算一遍，分到 33 个 block（默认每个 block 放 64 个 token），采样出第 1 个 token。
- **后面 299 圈是 Decode**：每圈只算 1 个 token，采样出下一个。
- **出门（⑪）**：满 300 个，归还 37 个 block。

### 3. 同一个请求，在每一处都是不同的对象

请求每跨过一道边界，就换一个对象。把它们排成一张表，就能看出谁拿着请求的真实状态，谁只是一次性的消息：

| 走到哪 | 对象 | 在哪个进程 | 里面装着什么 | 活多久 |
|---|---|---|---|---|
| ①→② | `ChatCompletionRequest` | API Server | 文本、采样参数 | 一次 HTTP 请求 |
| ②→③ | `EngineCoreRequest` | API Server → EngineCore | 2050 个 token id、采样参数 | 一条消息 |
| ③–⑪ | **`Request`** | EngineCore | status、`num_computed_tokens`、`output_token_ids`、block hash | 从排队到结束 |
| ④→⑤ | `SchedulerOutput` | EngineCore → 所有 Worker | 第一次调度的请求用 `NewRequestData`，带全部 token id 和 block id；已经在跑的用 `CachedRequestData`，只带增量；另有每个请求算几个、哪些请求结束了 | 一步 |
| ⑤–⑪ | **`RequestState`** 的一个 slot | Worker | `Request` 的副本：token id、已算几个 | 从第一次调度到结束 |
| ⑦→⑧ | `ModelRunnerOutput` | output rank → EngineCore | 每个请求采样出的 token id | 一步 |
| ⑧→⑨ | `EngineCoreOutputs` | EngineCore → API Server | 每个请求新增的 token id、结束原因 | 一步 |
| ⑨→⑩ | `RequestOutput` | API Server | 新增的**文本** | 一个 SSE chunk |

Table: 一个请求在各处的对象

用它把前四个视图对一遍：

1. **每过一道进程边界，信息就少一部分**。过第一道，丢掉文本；过第二道，丢掉 ref_cnt 和 hash，只剩整数。
2. **长期状态只有两份**，就是加粗的两行：`Request` 是权威，在控制面；`RequestState` 是副本，在数据面。其余的都是消息，读完就丢，所以换一种传法也不影响两头的模块。
3. **文本只在 API Server 出现**，正好是 Frontend 层的范围。

## 八、设计理念：五个关键的决定

### 1. 控制面与数据面分离

这是最根本的一个决定，五个视图里都看得到它：

| 视图 | 控制面 | 数据面 |
|---|---|---|
| 逻辑视图 | Frontend 层、Engine 层：只处理元数据 | Worker 层：只处理张量 |
| 进程视图 | API Server、EngineCore 进程 | Worker 进程 |
| 开发视图 | Python：`vllm/v1/engine/`、`vllm/v1/core/` | PyTorch、CUDA、Triton：`vllm/model_executor/`、`csrc/` |
| 部署视图 | 只占 CPU | 每个 rank 占一张 GPU |
| 场景视图 | 每步开头排一次，结尾更新一次 | 每步中间算一次 |

Table: 控制面与数据面在五个视图里的样子

- **理由**：决定要灵活、要全局一致，只需要整数；计算要快，要靠近显存。两者的要求不同，分开以后各用各的语言，各自扩展，还能同时干活。
- **代价**：元数据和实物各一份，必须一直对得上；CPU 比 GPU 慢时，控制面就成了瓶颈。

### 2. Frontend 再从控制面里分出来

- **理由**：一步 Decode 只有约 10 ms。tokenize 和拼 JSON 忽快忽慢，几十个请求一起来，几毫秒就没了。Python 有 GIL，一个进程里同一时刻只有一个线程在执行 Python 代码，放在一起，文本处理就会拖住下一步的调度。
- **代价**：多一次进程间通信；进程多了，启动和排查故障也更复杂。

### 3. 统一按 token 数调度，不分两种阶段

- **理由**：对 Scheduler 来说，每个请求只差「还有几个 token 没算」。Chunked Prefill、Prefix Cache 命中、Speculative Decoding，都变成「这一步算几个」，不需要各写一套流程。
- **代价**：Prefill 和 Decode 挤在同一步里，长 prompt 会让别人的那一步变慢。限制每步的 token 总数能缓解，彻底分开要靠 PD 分离。

见[《Scheduler》](/scheduler-batch-and-fairness.html)和[《PD 分离》](/prefill-decode-disaggregation.html)。

### 4. GPU 算这一步时，CPU 排好下一步

- **理由**：等 GPU 算完再排，CPU 每排一次，GPU 就空等一次。提前排好，两边就能重叠。
- **代价**：排下一步时还不知道上一步采样出了什么。如果上一步恰好是结束符，下一步就多算了一个，要丢掉。

### 5. 会变的部分留成接口

模型、硬件和部署方式一直在变，主循环不应该跟着改。vLLM 在这几处留了可以替换的接口：

| 什么会变 | 接口 | 怎样换 |
|---|---|---|
| 怎样拉起 Worker | `Executor` | `--distributed-executor-backend`：`mp`、`ray`，或自己写的类 |
| 调度策略 | `SchedulerInterface` | `--scheduler-cls` |
| KV 存到哪、怎样传 | `KVConnectorBase_V1` | `--kv-transfer-config` 里指定名字或模块路径 |
| Attention 怎样算 | Attention Backend | 由 Platform 按硬件和模型自动选，也可以指定 |
| 模型结构 | `ModelRegistry` | 装一个 Plugin 包 |
| 硬件 | `Platform` | 装一个 Plugin 包 |

Table: 六个可以替换的地方

- **理由**：加一种模型或一种硬件，EngineCore 和 Scheduler 不用改。
- **代价**：多一层抽象。为了性能，有些模型和硬件仍要写专门的 kernel，见[《模型适配》](/model-adaptation-architecture.html)和[《硬件解耦》](/hardware-abstraction-and-portability.html)。

## 九、本文小结

- **三层**：Frontend 层转换文本，Engine 层做决定，Worker 层做计算。
- **一条分界**：控制面只传 id 和数量，张量只在 GPU 上和 GPU 之间。
- **三类进程**：API Server、EngineCore、Worker，和三层一一对应，之间只传消息。
- **一个循环**：schedule、execute、update，每生成一个 token 转一圈。

[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html#六由此引出的问题)列出的问题里，有四个落在引擎内部，每一个都有模块承担：

| 四问 | 承担的模块 |
|---|---|
| 这一步谁执行、执行多少 | Scheduler（由 EngineCore 驱动） |
| 状态放哪、怎样复用 | KVCacheManager、BlockPool |
| 怎样算得更快 | ModelRunner、Attention Backend、kernel |
| 怎样扩出去 | Executor、Worker、NCCL |

Table: 四问与承担的模块

后面各篇从 L0 往里走一层，每次打开图上的几个框：

| 打开哪里 | 里面要回答的问题 | 文章 |
|---|---|---|
| Renderer、InputProcessor | messages 怎样变成 token | [《从 messages 到 token》](/messages-to-tokens-chat-template.html) |
| **Scheduler** | 这一步给谁算，显存不够时让谁退出 | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| **KVCacheManager** | KV 怎样分块、共用、回收 | [《KV Cache》](/kv-cache-memory-core.html) |
| **ModelRunner**、Attention Backend、Speculator | id 怎样变成张量，怎样算得更快 | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html) |
| OutputProcessor | token 怎样变回文本，tool call 怎样切出来 | [《从 token 到响应》](/tokens-to-response-output-parsing.html) |
| **Executor、Worker** | 模型怎样切到多张卡上 | [《Multi-GPU》](/multi-gpu-scaling-strategies.html) |
| KVConnector | KV 怎样在实例之间、显存之外流动 | [《PD 分离》](/prefill-decode-disaggregation.html)、[《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| Scheduler、ModelRunner 的扩展 | 同一个 batch 里带着不同的 LoRA 和图片 | [《multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html) |
| Sampler、StructuredOutputManager | 每个请求怎样按自己的规则选 token | [《采样参数与结构化输出》](/output-changes-sampling-and-structured-output.html) |
| VllmConfig、Metrics | 从症状找到该改的参数 | [《线上调优》](/tuning-from-symptoms-to-parameters.html) |
| Model、Plugin | 新模型怎样接进来 | [《模型适配》](/model-adaptation-architecture.html) |
| Platform | 新硬件怎样接进来 | [《硬件解耦》](/hardware-abstraction-and-portability.html) |

Table: 后面各篇分别打开哪个模块

## 十、自测

1. 控制面和数据面之间传什么，不传什么？为什么共用一段前缀不用搬 KV？

   <details markdown="1"><summary>答案</summary>

   去的是 `SchedulerOutput`（request id、token 数、block id），回的是 `ModelRunnerOutput`（采样出的 token id）；不传权重、激活和 KV。block id 就是显存里的下标，共用前缀只要把同一个 block id 发给两个请求，再把 ref_cnt 加 1。

   </details>

2. 控制面用 Python 写，什么时候会拖慢 GPU？

   <details markdown="1"><summary>答案</summary>

   CPU 排一步比 GPU 算一步还慢的时候。平时两者重叠，每步的时间等于较长的那个，CPU 的时间看不出来；模型小、卡快、并发高时，GPU 一步很短，CPU 就盖不住了。

   </details>

3. 一个请求能不能进入这一步，由哪个模块决定？它要先问谁？

   <details markdown="1"><summary>答案</summary>

   由 Scheduler 决定。它要先向 KVCacheManager 要 block，要不到就不能算。KVCacheManager 只管元数据，真正的 KV 在 Worker 的显存里。

   </details>

4. Executor 和 Worker 都和「执行」有关，它们各在哪个进程？

   <details markdown="1"><summary>答案</summary>

   Executor 是 EngineCore 进程里的一个对象，负责拉起 Worker、交给它们任务、收回结果。Worker 是单独的进程，每个 rank 一个。只有单卡时，Worker 也在 EngineCore 进程里。

   </details>

5. TP=8 时，`SchedulerOutput` 为什么要发给 8 个 Worker，`ModelRunnerOutput` 却只收一份？

   <details markdown="1"><summary>答案</summary>

   8 个 rank 各有 1/8 的权重，要一起算同一个 batch，安排必须一致，all-reduce 才对得上，所以都要收到。各 rank 的采样结果相同，由 output rank 回一份就够。

   </details>

6. 启动时，为什么要先加载权重，再创建 Scheduler？

   <details markdown="1"><summary>答案</summary>

   Scheduler 要知道一共有多少个 block 才能分配。block 数由剩余显存算出，剩余显存要等权重加载完才知道。

   </details>

7. 有人想把 KV 存到自己的存储系统里，要改 Scheduler 吗？

   <details markdown="1"><summary>答案</summary>

   不用。实现一个 KVConnector，在 `--kv-transfer-config` 里指定。它有两半：scheduler 侧告诉 Scheduler 外面有多少现成的 KV，worker 侧搬数据。

   </details>

8. 现象是 GPU 利用率不高，而 EngineCore 进程占满了一个 CPU 核。问题在哪一层？

   <details markdown="1"><summary>答案</summary>

   在 Engine 层，控制面盖不住了。加 API Server 没有用，因为忙的不是 Frontend；可以用 DP 多起几份 EngineCore。

   </details>

9. 把 DP 从 1 改成 2、TP 从 2 改成 4、`--api-server-count` 从 1 改成 4，各多出什么进程？

   <details markdown="1"><summary>答案</summary>

   DP：多一个 EngineCore 和它带的一组 Worker，还多一个 `DPCoordinator`；没指定 `--api-server-count` 时，API Server 也变成 2 个。TP：每个 EngineCore 多带 2 个 Worker。`--api-server-count`：只多 3 个 API Server，GPU 这边不变。

   </details>

[^q0]: 分三层。**Frontend 层**（API Server、Renderer、InputProcessor、OutputProcessor、EngineCoreClient）负责文本和 token id 互相转换，不管先算谁。**Engine 层**（EngineCore、Scheduler、KVCacheManager、StructuredOutputManager、KVConnector、Executor）决定每一步给谁算、算几个、KV 放在哪，不管怎样算。**Worker 层**（Worker、ModelRunner、Model、Attention Backend、Sampler、Speculator）在每张 GPU 上计算，不管选哪些请求。VllmConfig、Plugin、Platform、Metrics 由各层共用。详见[第三章](#三逻辑视图有哪些模块各管什么)。
[^q1]: 决定「算什么」的是**控制面**，在 CPU 上，只处理 request id、token id、block id；「去算」的是**数据面**，在 GPU 上，只处理权重、激活和 KV Cache。两者之间只有 `SchedulerOutput` 和 `ModelRunnerOutput`，里面都是整数。一个请求先在 API Server 变成 token id，经 ZMQ 进入 EngineCore 排队；之后每一步，EngineCore 排好，广播给所有 Worker，其中一个交回采样出的 token id，EngineCore 更新状态、进入下一步，同时把 token id 发回 API Server 变成文本。详见[第三章第 2 节](#2-控制面与数据面过界的只有整数)和[第七章](#七场景视图1沿着时间走一遍)。
