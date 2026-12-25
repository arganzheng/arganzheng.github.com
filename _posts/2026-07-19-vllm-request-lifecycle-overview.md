---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（03）：鸟瞰 vLLM：一个请求如何穿过整个推理系统？
subtitle: "A Bird's-Eye View of vLLM: How a Request Travels Through the System"
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-25
---

> **更新 @2026-12-25**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0（2026-12-07）发布于本文日期之后。

> **版本说明**：文件路径、类名和函数名以 vLLM v0.35.0（tag `4cc0dd4`）为准。文中说的 V1 是引擎的架构和源码目录 `vllm/v1/`，不是一个可以选的旧版本：更早的 V0 引擎在 v0.11.0 就删掉了。

[《为什么 LLM Serving 比传统 DL 推理难？》](/why-llm-serving-is-hard.html)说明了难在哪，[《如何衡量一个 LLM Serving 系统？》](/how-to-measure-llm-serving.html)给出了尺子。从这一篇开始看 vLLM 本身。

先不钻进任何一个模块，只跟着一个请求走完全程。它的 prompt 有 2050 个 token，要生成 300 个，模型是 Llama-3-70B，跑在 8 张 H100 上。走完一遍，后面各篇讲的是哪一段，就都能对上了。

> **一个请求从进门到出门，经过哪些进程和模块，它们之间传的是什么？[^q0] 做决定的那部分用 Python 写、跑在 CPU 上，为什么不会拖慢 GPU？[^q1]**

## 一、总览：先走一遍，再看分工

### 1. 本篇的主线：同一条路，越看越细

先看全程，再看路上的三类进程，然后打开进程看里面的模块和数据。认清这些以后，就能回答两个性能问题：CPU 会不会拖后腿，GPU 上的一步在做什么。最后看怎样部署、去哪读代码。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先走全程，再看分工，然后看快慢，最后落到机器和源码
flowchart TB
    C2["<b>跟着一个请求走一遍（第二章）</b><br/>• 十一步，中间一圈转 300 次<br/>• 每过一道边界，请求换一个样子"]
    subgraph WHO["谁在做（第三、四、五章）"]
        direction TB
        C3["<b>三类进程（第三章）</b><br/>• API Server、EngineCore、Worker<br/>• 互相只发消息"]
        C4["<b>进程里的模块（第四章）</b><br/>• 谁做决定，谁执行"]
        C5["<b>请求和 KV 块怎样对上（第五章）</b><br/>• 请求编号 → 块号 → 显存里的一格"]
        C3 -- "打开每个进程" --> C4
        C4 -- "模块之间靠编号对上" --> C5
    end
    subgraph FAST["快不快（第六、七章）"]
        direction TB
        C6["<b>CPU 怎样不拖慢 GPU（第六章）</b><br/>• 只传编号，不传张量<br/>• 提前排好下一步"]
        C7["<b>一次前向（第七章）</b><br/>• Prefill：算 2050 个，只写 KV<br/>• Decode：算 1 个，读全部 KV"]
        C6 -- "CPU 不拖后腿，时间就花在 GPU 上" --> C7
    end
    subgraph LAND["落到哪里（第八、九章）"]
        direction TB
        C8["<b>部署（第八章）</b><br/>• 五种配置各有几个进程、几张卡"]
        C9["<b>读源码（第九章）</b><br/>• 模块在哪个目录"]
        C8 -- "进程对上了，再对代码" --> C9
    end
    C2 -- "路上经过了谁" --> WHO
    WHO -- "分工清楚了，看时间花在哪" --> FAST
    FAST -- "换到真实的机器上" --> LAND
    classDef path fill:#eff9f4,stroke:#4b9477
    classDef who fill:#eef5ff,stroke:#5880b4
    classDef fast fill:#fff8e1,stroke:#f9a825
    classDef land fill:#f5f5f5,stroke:#616161
    class C2 path
    class C3,C4,C5 who
    class C6,C7 fast
    class C8,C9 land
```

**说明**：

- [第二章](#二跟着一个请求走一遍)先画通用的流程，再用一个例子走完 11 步，后面各章都是放大其中的一段；
- [第三章](#三三类进程)说明为什么拆成三类进程，以及它们怎样通信；
- [第四章](#四进程里的模块)打开进程，看每个模块管什么；
- [第五章](#五请求和-kv-块怎样对上)先讲两个编号怎样串起两个进程，再用 5 个小请求算一遍；
- [第六章](#六cpu-怎样不拖慢-gpu)解释异步调度；
- [第七章](#七一次前向prefill-和-decode)对照读 prompt 和生成两种步骤；
- [第八章](#八部署进程怎样落到-gpu-上)把进程放到单卡、多卡、多机上；
- [第九章](#九去哪里读源码)是读代码用的地图。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 跟着一个请求走一遍 | 通用的流程<br/>例子：从 HTTP 请求到最后一个字的 11 步<br/>同一个请求在各处叫什么、装着什么 |
| 三 | 三类进程 | 为什么拆开<br/>两道边界上的消息<br/>启动顺序 |
| 四 | 进程里的模块 | 模块图<br/>四组模块各管什么 |
| 五 | 请求和 KV 块怎样对上 | 四类数据<br/>两个编号怎样串起两个进程<br/>例子：从请求编号到显存里的一格 |
| 六 | CPU 怎样不拖慢 GPU | 只传编号<br/>异步调度<br/>什么时候 CPU 仍是瓶颈 |
| 七 | 一次前向：Prefill 和 Decode | 数据流对照图<br/>九个方面的对比<br/>例子：同一个请求的三步 |
| 八 | 部署 | 进程数怎样算<br/>五种配置各一张图 |
| 九 | 去哪里读源码 | 目录之间的调用方向<br/>模块、源码、进程对照表 |
| 十 | 本文小结 | 后面各篇的四个问题由谁承担 |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、跟着一个请求走一遍

### 1. 通用的流程：进门、循环、出门

不管 prompt 多长、几张卡，请求走的都是同一条路。请求先进队列；然后一步一步地循环，每步选出一个 token；满足结束条件就离开：

```mermaid
%% 图：一个请求的通用流程：进门时变成 token id，中间循环调度、执行、更新，结束时归还 KV 块
sequenceDiagram
    participant C as 客户端
    participant A as API Server
    participant E as EngineCore
    participant K as KVCacheManager
    participant W as Worker × N

    C->>A: POST /v1/chat/completions
    A->>A: 套模板、分词
    A->>E: EngineCoreRequest（token id、采样参数）
    Note over E: Request 进入等待队列（WAITING）

    loop 每一步，直到结束
        E->>K: 第一次被调度：get_computed_blocks() 查前缀命中
        K-->>E: 命中的块，不用再算
        E->>K: allocate_slots() 给这一步的 token 要块
        K-->>E: 块号；不够就等，或让别的请求退出
        Note over E: 状态变成 RUNNING
        E->>W: SchedulerOutput（谁算、算几个、新块号）
        W->>W: 准备输入 → 前向 → 采样
        W-->>E: ModelRunnerOutput（选出的 token id）
        E->>E: update_from_output()：接上 token，检查是否结束
        E-->>A: EngineCoreOutputs（新 token id）
        A-->>C: 变回文字，SSE 推送
    end

    Note over E: 遇到结束符或达到长度上限（FINISHED）
    E->>K: free() 归还 KV 块
    A-->>C: [DONE]
```

**说明**：

- **循环里没有「读 prompt」和「生成」两套流程**。区别只在这一步分到几个 token：prompt 还没算完，就分到很多个；算完以后，每步分到 1 个。
- **prompt 太长、一步放不下**，就分几步算。只有算完最后一段的那一步，才会选出 token。
- **图是按先后顺序画的**，看起来 EngineCore 每步都在等结果。实际上它会提前排好下一步，[第六章](#2-提前排好下一步)再讲。

### 2. 代入一个例子：十一步，中间一圈转 300 次

prompt 有 2050 个 token，生成 300 个，跑在 8 张卡上，没有命中前缀，prompt 一步算完：

![一个请求从进门到出门：四类角色、十一步，中间的虚线框转 300 圈](/img/in-post/vllm-request-lifecycle-whole-path.svg)

**说明**：

- **进门（①–③）**：API Server 把对话套进模板、切成 2050 个 token id，发给 EngineCore。EngineCore 为它建一个 `Request` 对象，放进等待队列。
- **转圈（④–⑨）**：虚线框里的一圈叫**一步**。EngineCore 决定这一步给谁算、算几个 token；8 个 Worker 一起算，选出下一个 token；EngineCore 把它接到请求后面，再决定下一步。
- **第 1 圈和后面的不一样**：第 1 圈要把 2050 个 token 都算一遍，分到 33 个 KV 块（每块存 64 个 token）；算完就选出第 1 个 token。后面 299 圈，每圈只算 1 个 token。
- **每圈都往外送字（⑨–⑩）**：token id 回到 API Server 才变成文字，再推给客户端。EngineCore 把 token id 发出去就接着调度，不等文字处理完。
- **出门（⑪）**：满 300 个后，EngineCore 归还 37 个 KV 块，并在下一次发消息时告诉 Worker 删掉这个请求的记录。写满的块里 K、V 还在，后来的请求开头相同就能接着用。

实际运行时，一步里不只有这一个请求。EngineCore 每步都会挑一批请求一起算，例如 63 个请求各算 1 个 token，再加上这个请求的 2050 个。图里只画了一个，其他请求走的是同一条路。

### 3. 每过一道边界，请求就换一个样子

同一个请求，在不同的进程里是不同的对象：

| 走到哪 | 对象 | 里面装着什么 | 活多久 |
|---|---|---|---|
| ①→② | `ChatCompletionRequest` | 对话文本、采样参数 | 一次 HTTP 请求 |
| ②→③ | `EngineCoreRequest` | 2050 个 token id、采样参数 | 一条消息，收到后就丢 |
| ③–⑪ | **`Request`** | 状态、已经算到第几个、生成了哪些 token、每个 KV 块的哈希 | 从排队到结束 |
| ④→⑤ | `SchedulerOutput` | 这一步谁算、算几个、新分到的块号、哪些请求结束了 | 一步 |
| ⑤–⑦ | **`RequestState` 里的一个槽位** | Worker 自己记的一份：token、算到第几个、上一个选出的 token | 从第一次被调度到结束 |
| ⑦→⑧ | `ModelRunnerOutput` | 每个请求选出的 token id，可带概率 | 一步 |
| ⑧→⑨ | `EngineCoreOutputs` | 每个请求新增的 token id、结束原因 | 一步 |
| ⑨→⑩ | `RequestOutput` | 新增的文本 | 一块输出 |

Table: 一个请求在各处的对象

表里有三条规律：

1. **文本只出现在 API Server**。从 ③ 到 ⑧ 全是 token id，EngineCore 和 Worker 不需要把 token 变回文字。
2. **长期保存的只有加粗的两份**。`Request` 是准的那一份；Worker 里的槽位是照着它抄的，每步按收到的消息更新，不会反过来改它。
3. **其余的都是一次性消息**，读完就丢。所以它们可以序列化，换成别的通信方式也不影响两端。

## 三、三类进程

### 1. 每类进程里一直在转什么

![三类进程：API Server、EngineCore、Worker 里各自的循环，以及两道边界上的消息](/img/in-post/vllm-request-lifecycle-three-processes.svg)

**说明**：

- **API Server 进程**管协议和文字。每个请求有一个自己的协程，另有一个公共协程统一收结果。对话怎样变成 token，见[《从 messages 到 token》](/messages-to-tokens-chat-template.html)；token 怎样变回文字、切出思考过程和工具调用，见[《从 token 到响应》](/tokens-to-response-output-parsing.html)。
- **EngineCore 进程**做所有决定。收消息和发消息各有一个线程，主线程只管一步接一步地循环，见[《Scheduler》](/scheduler-batch-and-fairness.html#5-调度循环跑在哪里enginecoreproc-的三个线程与-step)。
- **Worker 进程**只管算。每张 GPU 一个，收到什么就执行什么，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#4-worker-进程的常驻循环execute_model-只是一个方法名)。

**为什么要拆开？** 一步 decode 只有约 10 ms。分词、把 token 变回文字、拼 JSON 都是 CPU 上的活，几十个请求一起来，几毫秒就没了。Python 有全局锁，一个进程里同一时刻只有一个线程在执行 Python 代码，文字处理和调度放在一起就会互相等。拆成两个进程，文字处理慢了，只影响这几个请求的显示，不影响 GPU 的下一步。

Worker 单独成进程是另一个原因：每张 GPU 要有自己的一套 CUDA 环境和通信状态，8 张卡的 Python 代码也要能同时跑。

### 2. 两道边界上传什么

**API Server 和 EngineCore 之间**用 ZMQ（一个消息队列库）。去的是 `EngineCoreRequest`，回的是 `EngineCoreOutputs`，都是 token id。客户端断开时，API Server 还会发一条取消消息。

**EngineCore 和 Worker 之间**默认用共享内存队列，跨机器时用 ZMQ。去的是 `SchedulerOutput`，回的是 `ModelRunnerOutput`。

第二道边界有个不对称的地方：

- **去的时候写一次，每个 Worker 都读**。8 张卡各有 1/8 的权重，要一起算同一批请求。这一步有谁、各算几个 token、KV 写到哪个块，8 个 Worker 必须一致，否则中间结果合不到一起。
- **回的时候只有一个 Worker 发**。8 个 Worker 选出的 token 相同，收一份就够。分成多段流水线时，只有最后一段算得出结果，所以由最后一段的第一个 Worker 来回。

各卡之间还要合并中间结果，这些张量由 Worker 之间用 NCCL 直接传，不经过 EngineCore。

### 3. 启动：从上往下拉起，从下往上报就绪

以单个 API Server 为例：

1. `vllm serve` 所在的进程就是 API Server。它创建 `AsyncLLM`，绑定通信地址，拉起 EngineCore 进程。
2. EngineCore 创建 Executor，Executor 拉起 8 个 Worker 进程。
3. 每个 Worker 加载自己那 1/8 的权重，然后报告就绪。
4. EngineCore 问每个 Worker 还剩多少显存，算出能放多少个 KV 块，让 Worker 一次分配好，再创建调度器。
5. EngineCore 报告就绪，API Server 开始接请求。

启动慢，时间主要花在第 3 步的加载权重，以及第 4 步前后的编译和预热上。日志停在哪一步，就去看对应的进程。

启动多个 API Server 时，顺序反过来：`vllm serve` 先拉起 EngineCore，再拉起各个 API Server，自己只负责看着它们。

## 四、进程里的模块

### 1. 模块图：上面做决定，下面执行

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：vLLM 的模块：CPU 上的控制面处理文本、编号和数量，GPU 上的数据面只处理张量
flowchart TB
    Client["Client / OpenAI SDK"]

    subgraph CP["控制面 · CPU · 只处理文本、编号和数量"]
        direction TB
        API["<b>API Server</b><br/>• HTTP 接口<br/>• 套模板、分词"]
        AsyncLLM["<b>AsyncLLM</b><br/>• 收发请求<br/>• 变回文本、流式输出"]
        EngineCore["<b>EngineCore</b><br/>• 主循环"]
        Scheduler["<b>Scheduler</b><br/>• 请求状态<br/>• 每步给谁几个 token"]
        SOManager["<b>StructuredOutputManager</b><br/>• 限定输出格式：这一步哪些 token 可以选"]
        KVCacheManager["<b>KVCacheManager</b><br/>• 每个请求占哪些块"]
        BlockPool["<b>BlockPool</b><br/>• 空闲块队列<br/>• 引用计数<br/>• 前缀的哈希表"]
    end

    EX["<b>Executor</b><br/>• EngineCore 进程里的一个对象<br/>• 把一步交给所有 Worker"]

    subgraph DP["数据面 · GPU · 只处理张量"]
        direction TB
        Worker["<b>Worker × 8</b><br/>• 每张 GPU 一个<br/>• GPUModelRunner：准备输入、前向、采样"]
        Attn["<b>注意力后端</b><br/>• FlashAttention 等"]
        Mem["<b>GPU 显存</b><br/>• 权重分片<br/>• KV Cache<br/>• 中间结果"]
        NCCL["<b>NCCL</b><br/>• 各卡之间合并中间结果"]
    end

    Client -->|HTTP| API
    API --> AsyncLLM
    AsyncLLM -->|"EngineCoreRequest（ZMQ）"| EngineCore
    EngineCore --> Scheduler
    Scheduler --> SOManager
    Scheduler --> KVCacheManager
    KVCacheManager --> BlockPool
    BlockPool ~~~ EX
    EngineCore ==>|"↓ SchedulerOutput：请求编号、token 数、新块号"| EX
    EX ==>|每个 Worker 读一份| Worker
    Worker ==>|"↑ ModelRunnerOutput：选出的 token id"| EngineCore
    Worker --> Attn
    Attn --> Mem
    Worker -.- NCCL

    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    classDef edge fill:#f4f4f4,stroke:#888,color:#333
    class API,AsyncLLM,EngineCore,Scheduler,SOManager,KVCacheManager,BlockPool cp
    class Worker,Attn,Mem,NCCL dp
    class EX,Client edge
```

**说明**：

- 蓝色的部分在 CPU 上，只处理文本、编号和数量，合起来叫**控制面**；橙色的部分在 GPU 上，只处理张量，叫**数据面**。
- 粗箭头是两边唯一的来往：下去的是调度结果，上来的是 token id。

下面按请求经过的顺序，看四组模块各管什么。

### 2. API Server 与 AsyncLLM：接请求，出文字

HTTP 服务用 FastAPI 写，提供 `/v1/chat/completions` 等与 OpenAI 兼容的接口。接口后面是 `AsyncLLM`，它把活分给三个对象：

- **`InputProcessor`**：检查参数，把 token id 和采样参数装进 `EngineCoreRequest`。
- **`EngineCoreClient`**：和 EngineCore 通信。在线服务用 `AsyncMPClient`；有多个 EngineCore 时用 `DPLBAsyncMPClient`，它还负责挑一个负载低的。`InprocClient` 把 EngineCore 放进调用方的进程里，没有进程边界，适合调试。
- **`OutputProcessor`**：把 token id 变回文本，检查停止词，整理成 `RequestOutput`。

### 3. EngineCore：一步接一步地循环

EngineCore 创建时，依次建好三样东西：

```python title='EngineCore 的构造（简化）'
# vllm/v1/engine/core.py
class EngineCore:
    def __init__(self, vllm_config, executor_class, ...):
        # 1. 执行器：拉起 Worker，加载权重
        self.model_executor = executor_class(vllm_config)

        # 2. 量出剩余显存，让 Worker 分配 KV Cache
        kv_cache_config = self._initialize_kv_caches(vllm_config)

        # 3. 调度器：知道有多少块，才能开始分配
        Scheduler = vllm_config.scheduler_config.get_scheduler_cls()
        self.scheduler = Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            ...
        )
```

顺序不能换：加载完权重，才知道剩多少显存；知道剩多少显存，才知道有几个 KV 块；知道有几个块，调度器才能分配。

之后就是反复执行一步：让调度器排好，交给执行器去算，拿结果更新请求状态。

### 4. Scheduler 与 KVCacheManager：给谁算，KV 放哪

**`Scheduler`** 管两个队列：等待的和正在跑的。它眼里没有「读 prompt」和「生成」两个阶段，每个请求只有两个数：一共有多少个 token，已经算了多少个。每步分几个 token 给它，让后一个数追上前一个。

每一步有两条上限：

- 这一步总共算多少个 token（`max_num_batched_tokens`）；
- 同时有多少个请求在跑（`max_num_seqs`）。

先照顾正在跑的，每个分 1 个 token；剩下的额度再给等待的，长 prompt 一步放不下就分几步算。完整的流程图和源码见[《Scheduler》](/scheduler-batch-and-fairness.html#7-scheduler-的核心源码逻辑)。

**`KVCacheManager`** 记着每个请求占了哪几个 KV 块，块从 **`BlockPool`** 里拿。`BlockPool` 有三样东西：

- **所有的块**：每个块只记编号、有几个请求在用（引用计数）、内容的哈希。真正的 K、V 在显存里，编号就是它的位置。
- **空闲队列**：没人用的块。取块时从队头拿。
- **哈希表**：从内容的哈希查到块。新请求的开头如果和以前的一样，就能查到现成的块，直接接着用。

块不够时，调度器会让一个正在跑的请求退出来，把块让给别人，以后再重算。细节见[《KV Cache》](/kv-cache-memory-core.html)。

### 5. Executor、Worker 与 ModelRunner：把决定变成计算

- **Executor** 负责把一步交给所有 Worker。它是 EngineCore 进程里的一个对象，不是进程。
- **Worker** 管一张 GPU：初始化设备，加载自己那份权重，分配 KV Cache。
- **ModelRunner**（`GPUModelRunner`）真正跑一步，分三件事：
  1. 准备输入：按收到的消息更新槽位，拼出这一步的 token、位置和 KV 写入位置；
  2. 前向：跑 80 层，读写 KV Cache；
  3. 采样：给每个请求选出下一个 token。

Executor 有几种实现，区别在于怎样拉起 Worker：

| 实现 | 怎样拉起 Worker | 什么时候用 |
|---|---|---|
| `UniProcExecutor` | 不拉起，Worker 就在 EngineCore 进程里 | 单卡，默认 |
| `MultiprocExecutor` | 每张卡一个子进程 | 多卡，默认；也支持多机 |
| `RayExecutorV2` | 每张卡一个 Ray actor | `--distributed-executor-backend ray` |
| `ExecutorWithExternalLauncher` | 由外部程序（如 torchrun）拉起 | 离线推理、强化学习训练 |

Table: Executor 的主要实现

`RayExecutorV2` 继承自 `MultiprocExecutor`，通信方式也是同一套，只换了拉起进程的方法。所以用不用 Ray，EngineCore 的代码都不用改，一步怎样算也不变。

## 五、请求和 KV 块怎样对上

### 1. 四类数据，归四处管

| 数据 | 主要对象 | 谁管 | 回答什么 |
|---|---|---|---|
| 请求 | `Request` | Scheduler | 要算什么，算到哪了 |
| 调度结果 | `SchedulerOutput`、`ModelRunnerOutput` | EngineCore 与 Worker 之间 | 这一步给谁算、算几个，结果是什么 |
| KV 块 | `KVCacheBlock`（账本）、KV 张量（实物） | KVCacheManager 记账，Worker 存放 | 每个请求的 K、V 在哪 |
| 模型 | 权重、中间结果 | Worker | 怎样算 |

Table: 四类数据和它们的归属

KV 块比较特殊：别的数据都只属于一个请求或一步，KV 块却可以被几个请求共用。同时它又分成两半，账本在 EngineCore，实物在 GPU。两边靠编号对上。

### 2. 两个编号，把两边串起来

EngineCore 和 Worker 是两个进程，看不到对方的对象，只能靠编号对上。**请求编号**说明是谁，**块号**说明 K、V 在哪：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：请求编号和块号怎样串起两个进程：EngineCore 查出块号，Worker 用块号算出写到哪一格
flowchart TB
    subgraph SB["EngineCore 进程：记账"]
        direction TB
        REQ["<b>Request</b><br/>• 请求编号、状态<br/>• 已经算过几个 token<br/>• 每段内容的哈希"]
        R2B["<b>req_to_blocks</b><br/>• 请求编号 → 它占的块"]
        POOL["<b>BlockPool</b><br/>• 每个块：块号、引用计数、哈希<br/>• 哈希 → 块：查前缀命中"]
        REQ -- "请求编号" --> R2B
        R2B -- "块号" --> POOL
        REQ -. "用哈希查有没有现成的块" .-> POOL
    end
    SO["<b>SchedulerOutput</b><br/>• 新请求：全部 token id 和块号<br/>• 已有的请求：只带新增的块号<br/>• 每个请求这一步算几个"]
    subgraph WK["Worker 进程：执行"]
        direction TB
        RS["<b>RequestState、BlockTables</b><br/>• 每个请求一个固定槽位<br/>• 记着 token、已算过几个、块号"]
        IB["<b>InputBatch</b><br/>• 这一步的批次，每步现拼<br/>• 记着每个请求来自哪个槽位"]
        SM["<b>slot_mapping</b><br/>• 每个 token 写到第几格<br/>• 在 GPU 上算"]
        KV["<b>KV 张量</b><br/>• 显存里的实物"]
        RS -- "取出这一步要算的" --> IB
        IB -- "槽位、位置" --> SM
        SM -- "写入新的 K、V" --> KV
        RS -. "注意力按块号读 K、V" .-> KV
    end
    SB -- "只取出整数" --> SO
    SO -- "按请求编号找到槽位，更新" --> WK
    classDef state fill:#fff8e1,stroke:#c98a1b
    classDef msg fill:#f5f5f5,stroke:#616161
    classDef work fill:#eff9f4,stroke:#4b9477
    class REQ,R2B,POOL state
    class SO msg
    class RS,IB,SM,KV work
```

**说明**：

- **上半部分是账本**：一个块能不能共用、什么时候归还，都看引用计数和哈希，所以它们只留在 EngineCore。
- **中间是一条消息**：老请求只带新增的部分，其余的 Worker 已经记着。
- **下半部分是执行**：一个 token 的位置除以每块的格数，商说明它在这个请求的第几块，余数是块内偏移。写到的那一格 = 块号 × 每块格数 + 块内偏移。

### 3. 代入一个例子：从请求编号到显存里的一格

用 5 个小请求看这个过程，每块只放 4 个 token。R0 刚来，这一步要算 3 个 token；R1 到 R4 各算 1 个，一共 7 个。蓝色的 R1 从头跟到尾：

![R1 的请求编号怎样变成 KV 张量里的第 6 格：EngineCore 的块账本、Worker 的槽位表、这一步的批次](/img/in-post/vllm-request-lifecycle-request-to-slot.svg)

**说明**：

- **EngineCore 用请求编号查块号**。R1 占了块 3 和块 1，块号不必连续。
- **消息里只有整数**：R1 算 1 个 token，已经算过 6 个。这一步没给它新块，就不带块号。
- **Worker 用请求编号查槽位**。R1 第一次来的时候领到了槽位 2，块表、已算的个数、上一个 token 都记在这一行。请求结束，槽位才还回去。
- **每步现拼一批**。从 5 个槽位里取出 7 个 token，排成一条，用完就丢。它们的先后顺序和槽位顺序无关，所以多记一行「来自槽位」。
- **最后算出写到哪一格**。R1 的位置 6 落在它的第 2 块，也就是块 1，偏移是 2：1 × 4 + 2 = 6。

和上一节的图对照：左边的槽位表是 `RequestState` 和 `BlockTables`，右边这一批是 `InputBatch`，最后一行「写到第几格」是 `slot_mapping`，由一个 Triton kernel 算出。逐个函数的讲解在[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。

### 4. 三个容易想错的地方

1. **引用计数和哈希不会发给 Worker**。一段前缀有没有命中，Worker 并不知道，它只是发现这个请求「已经算过」的数一开始就不是 0，要算的 token 变少了。
2. **槽位里的记录不会往回传**。`Request` 是准的，槽位只跟着更新。两边一旦对不上，结果就是错的，没有「重新读一遍」来补救。
3. **释放块不会动显存**。归还 37 个块，只是改了 37 个引用计数，K、V 还留在原处，直到有别的请求拿到这些块、写进新的内容。

> [!NOTE] Java 经验参照：权威数据与本地副本
>
> `Request` 和 Worker 槽位的关系，像数据库里的一行和靠消息增量更新的本地缓存：只有单向的更新，副本从不写回。有一处不一样：本地缓存发现不一致，可以丢掉重读；Worker 的槽位没有这条路，只能靠每一步的消息都不丢、不重。所以这里用的是可靠、有序的队列，Worker 出错退出时，整个引擎也会跟着停，而不是丢掉这个 Worker 接着跑。

## 六、CPU 怎样不拖慢 GPU

### 1. 只传编号，消息就很小

EngineCore 每步发给 Worker 的，是请求编号、token 数和新块号。权重、KV 和中间结果都不经过它。这带来两个好处：

- **消息大小和模型大小无关**。80 亿参数和 6710 亿参数的模型，一步的消息差不多大，只随这一批的请求数增减。
- **管理 KV 不用搬数据**。分配、共用、归还几十 GiB 的 KV，在 EngineCore 里只是改几个整数。

也有例外：带图片的请求第一次被调度时，要带上图片的输入张量；要求输出符合 JSON 格式的请求，每步要带一份「哪些 token 可以选」的表；向量模型（embedding）交回的结果本身就是张量。它们走消息时都在 CPU 内存里，和权重、KV 相比小得多。

### 2. 提前排好下一步

消息再小，调度也要花时间。如果每次都等 GPU 算完，再由 CPU 排下一步，GPU 就会空等。两种排法，每步的时间不同：

- 同步：CPU 时间 + GPU 时间；
- 异步：两者中较长的那个。

代入 CPU 3 ms、GPU 10 ms：

![CPU 的活放在哪里做：同步时每步 13 ms、GPU 空等 3 ms，异步时每步 10 ms](/img/in-post/vllm-request-lifecycle-async-scheduling.svg)

**说明**：

- **同步**：CPU 用 3 ms，GPU 用 10 ms，一步 13 ms，GPU 有近四分之一的时间没事做。
- **异步**：GPU 还在算第 1 步，CPU 就把第 2 步排好了。GPU 算完一步，下一步已经在等着，一步只要 10 ms。

第 1 步的 token 还没算出来，第 2 步怎么排？调度器只需要知道「每个请求再算 1 个」，不需要知道是哪个 token。它先记一个占位，等结果回来再填。真正用到这个 token 的是 GPU，而它就留在 GPU 上的槽位里，下一步直接取，不用先回 CPU 再过来。

代价是结束得晚一步：第 1 步如果选出了结束符，第 2 步已经发出去了，多算的那个 token 会被丢掉。

vLLM 默认开启异步调度，遇到不兼容的配置会自动关掉。一步之内 CPU 和 GPU 在哪里互相等，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#3-一步之内的时序cpu-与-gpu-在哪里等谁)；主循环怎样做到不等结果就排下一步，见[《Scheduler》](/scheduler-batch-and-fairness.html#5-调度循环跑在哪里enginecoreproc-的三个线程与-step)。

### 3. 什么时候 CPU 仍是瓶颈

提前排能盖住 CPU 的时间，前提是 CPU 比 GPU 快。模型越小、卡越快，GPU 一步的时间越短，这个前提就越难满足。

vLLM 团队在 [v0.6.0 的发布说明](https://vllm.ai/blog/2024-09-05-perf-update)里给过一组实测。Llama-3-8B 跑在一张 H100 上，优化之前的时间分布是：

| 时间花在哪 | 占比 |
|---|---:|
| HTTP 服务 | 33% |
| 调度 | 29% |
| GPU 计算 | 38% |

Table: Llama-3-8B 在单张 H100 上的时间分布（vLLM v0.6.0 优化之前）

GPU 只用了三分之一多的时间。后来的几项改动都是冲着它来的：把 HTTP 和文字处理搬进单独的进程、异步调度、减少每步要传和要更新的内容。

所以控制面用 Python 写是划算的，但不是免费的。调度的逻辑改得最勤，条件多、数据结构灵活，用 Python 改起来快；真正吃算力的部分都在 C++ 和 CUDA 里。要留意的是小模型、高并发的场景：GPU 利用率上不去，而一个 CPU 核已经跑满，瓶颈就在 CPU 上。这时可以加 API Server 进程，或者用数据并行多起几个 EngineCore。

> [!NOTE] Java 经验参照：把重活交给原生库
>
> 「业务逻辑用高级语言，矩阵运算交给原生库」在 Java 里也常见，通常的担心是 JNI 调用太频繁。这里的边界不是函数调用，是进程之间的消息，一步只来回一次。所以判断标准也不一样，不是数跨了多少次，而是比两个时间：CPU 准备一步的时间，是不是短于 GPU 算一步的时间。

## 七、一次前向：Prefill 和 Decode

前面跟着请求走到 Worker 就停了。这一章看模型里面：token id 进了 GPU，在一层注意力里怎样变成 Q、K、V，KV Cache 什么时候写、什么时候读。[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html#四读-prompt-和生成瓶颈正好相反)算过两种步骤的时间，原因就在下面这张图里。

图中 N 是 prompt 的 token 数，L 是走到这一步时的总 token 数，$$H$$ 是 Q 的头数，$$H_{kv}$$ 是 KV 的头数，$$d$$ 是每个头的维度：

![Prefill 与 Decode 的数据流对照](/img/in-post/vllm-request-lifecycle-prefill-decode-dataflow.svg)

**说明**：

- **Prefill 只写不读**：N 个 token 一起算出 N 行 Q、K、V，K 和 V 写进 KV Cache；注意力用的就是刚算出的这 N 行。（开头命中了前缀缓存时，命中的部分不再算，直接从缓存里读。）
- **Decode 写 1 个、读 L 个**：新 token 只算出 1 行 q、k、v，k 和 v 追加进 KV Cache，再把 L 个位置全部读出来和 q 做注意力。右图的绿色箭头就是这次读取，请求越长读得越多。
- **两边都只采样 1 个 token**：Prefill 算出了 N 个位置的结果，但只有最后一个位置用来选下一个 token。

| 维度 | Prefill | Decode | 说明 |
|---|---|---|---|
| 单步输入的 token 数 | N 个 | 每个请求 1 个 | Prefill 一次送进整段 prompt；Decode 只送进上一步刚采样出的那个 token |
| 单个请求内的并行度 | 高 | 低 | Prefill 的矩阵乘有 N 行，同时算；Decode 每步只有 1 行，下一个 token 要等这一个采样完 |
| 跨请求的并行 | 可以拼 batch | 必须拼 batch | Decode 要把很多请求各自的 1 行拼在一起，矩阵乘才够大。请求随时结束、随时加入，所以每步都重新组 batch，见[《Scheduler》](/scheduler-batch-and-fairness.html) |
| KV Cache 操作 | 写入 N 个位置 | 追加 1 个位置，读取全部 L 个 | 每个 token 的 K、V 算出来就存下，后面每个 token 做注意力时都要读 |
| 注意力的计算量 | $$O(N^2 \cdot d)$$ | $$O(L \cdot d)$$ | Prefill 是 N 个 query 对 N 个 key，Decode 是 1 个 query 对 L 个 key |
| 总计算量 | $$O(N \cdot d^2 + N^2 \cdot d)$$ | 每步 $$O(d^2 + L \cdot d)$$ | $$d^2$$ 那一项是投影和 MLP，每个 token 都要过一遍；另一项是上一行的注意力。这两行的 $$d$$ 指模型的隐藏维度，常数倍省略 |
| 典型瓶颈 | 计算 | 读显存 | 权重都要读一遍。Prefill 读一遍算 N 行，算得多；Decode 读一遍只算 1 行，还要加上 L 个位置的 KV，读得多 |
| 常见优化 | FlashAttention 分块计算、Chunked Prefill | 分页 KV、Flash-Decoding、CUDA Graph | Prefill 的难处是 N × N 的分数矩阵，分块算就不用写回显存。Decode 要从分散的块里读 KV，单条很长时再切成几段并行读。详见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html) |
| CUDA Graph 能不能用上 | 常常用不上 | 通常能用上 | CUDA Graph 按一步的 token 总数分档提前录好，默认最大一档不超过 512（B200 这一代 GPU 是 1024）。纯 Decode 一步的 token 数等于请求数，容易落在档内；Prefill 一步动辄几千个 token，超出后就逐个发射 kernel |

Table: Prefill 与 Decode 的对比

图和表都是按单个请求分开讲的。vLLM 实际执行时不分两个阶段：同一步里，有的请求分到几百个 token（在做 Prefill），有的只分到 1 个（在做 Decode），它们拼成一条输入，一次前向算完。

**代入一个例子**：Llama-3-70B，prompt 2050 个 token，生成 300 个。每个 token 的 KV 是 320 KiB（8 张卡合计）：

| | 第 1 步：Prefill | 第 2 步：Decode | 第 300 步：Decode |
|---|---:|---:|---:|
| 输入几个 token | 2050 | 1 | 1 |
| 每个注意力头算多少对 q 和 k | 约 210 万 | 2051 | 2349 |
| 写入 KV | 641 MiB | 320 KiB | 320 KiB |
| 读出 KV | 0 | 641 MiB | 734 MiB |
| 选出几个 token | 1 | 1 | 1 |

Table: 同一个请求的三步各算多少、读写多少

- **算得差很多**：第 1 步的注意力有 2050 × 2051 ÷ 2 ≈ 210 万对，第 2 步只有 2051 对，差一千倍。
- **读得差不多**：第 2 步只算 1 个 token，却要把 641 MiB 的 KV 读一遍，外加一整份权重。所以一个请求单独生成很不划算，要很多请求拼在一起，分摊读权重的开销。
- **越往后读得越多**：从 641 MiB 涨到 734 MiB，因为每一步都多出 1 个 token 的 KV。

## 八、部署：进程怎样落到 GPU 上

### 1. 进程数怎样算

API Server 和 EngineCore 只用 CPU，每个 Worker 占一张 GPU。各有几个，由三个数决定：

- **EngineCore 的个数 = 数据并行的份数**（`--data-parallel-size`）。每份有自己的调度器和 KV Cache，互不共用。
- **每个 EngineCore 带的 Worker 数 = 张量并行 × 流水线并行**（`--tensor-parallel-size` × `--pipeline-parallel-size`）。用 PCP 让几张卡分担读 prompt 时，再乘上它的份数。
- **API Server 的个数**由 `--api-server-count` 指定。不指定时，默认和数据并行的份数相同。

另有三条补充：

- **单卡没有 Worker 进程**。只有一张卡时，Worker 直接跑在 EngineCore 进程里，省掉一次进程间通信。
- **专家并行不增加进程**。MoE 模型的专家分散放在已有的 Worker 上。
- **数据并行多一个 `DPCoordinator` 进程**。它收集每份引擎的排队情况，告诉各个 API Server，好让它们挑一个空一点的；MoE 模型还靠它让各份引擎步调一致。它不参与每一步的计算。

这几种并行各自怎样切模型、什么时候选哪种，见[《Multi-GPU》](/multi-gpu-scaling-strategies.html)。

### 2. 五种常见配置

| 配置 | API Server | EngineCore | Worker 进程 | GPU |
|---|---:|---:|---:|---:|
| 单卡 | 1 | 1 | 0（在 EngineCore 里） | 1 |
| 单机，张量并行 4 | 1 | 1 | 4 | 4 |
| 两机，张量并行 8 × 流水线 2 | 1 | 1 | 16 | 16 |
| 单机，数据并行 2 × 张量并行 2 | 2 | 2 | 4 | 4 |
| 单卡，4 个 API Server | 4 | 1 | 0（在 EngineCore 里） | 1 |

Table: 五种配置的进程数和 GPU 数

下面五张图里，外框是一台机器，蓝色的进程只用 CPU，橙色的进程占 GPU。

**1、单卡：两个进程，没有 Worker 进程。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：单卡：API Server 和 EngineCore 两个进程，Worker 在 EngineCore 进程里
flowchart TB
    subgraph N0["机器 · 1 × GPU"]
        direction TB
        API["<b>API Server 进程</b><br/>• vllm serve<br/>• 文本 ↔ token id"]
        ECP["<b>EngineCore 进程</b><br/>• Scheduler、UniProcExecutor<br/>• Worker 也在本进程里<br/>• GPU 0：全部权重和 KV"]
    end
    API <-->|"ZMQ：EngineCoreRequest / EngineCoreOutputs"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API cp
    class ECP dp
```

**2、单机，张量并行 4：一份调度结果，4 个 Worker 各读一份。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：单机，张量并行 4：EngineCore 把调度结果写进共享内存队列，4 个 Worker 各读一份
flowchart TB
    subgraph N0["机器 · 4 × GPU · 各卡合并中间结果走 NVLink"]
        direction TB
        API["<b>API Server 进程</b>"]
        ECP["<b>EngineCore 进程</b><br/>• Scheduler<br/>• MultiprocExecutor"]
        MQ["<b>共享内存队列</b><br/>• 写一次<br/>• 4 个 Worker 各读一份"]
        W0["<b>Worker 0</b><br/>• GPU 0<br/>• 1/4 的权重和 KV"]
        W1["<b>Worker 1</b><br/>• GPU 1<br/>• 1/4 的权重和 KV"]
        W2["<b>Worker 2</b><br/>• GPU 2<br/>• 1/4 的权重和 KV"]
        W3["<b>Worker 3</b><br/>• GPU 3<br/>• 1/4 的权重和 KV"]
    end
    API <-->|"ZMQ"| ECP
    ECP -->|"SchedulerOutput"| MQ
    MQ --> W0 & W1 & W2 & W3
    W0 -.->|"ModelRunnerOutput：只有 Worker 0 回"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API,ECP,MQ cp
    class W0,W1,W2,W3 dp
```

**3、两机，张量并行 8 × 流水线 2：机器 0 做决定，机器 1 只有 Worker。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两机，张量并行 8 × 流水线 2：机器 0 有 API Server、EngineCore 和前 8 个 Worker，机器 1 只有后 8 个 Worker
flowchart TB
    subgraph N0["机器 0 · 8 × GPU · vllm serve --nnodes 2 --node-rank 0"]
        direction TB
        API["<b>API Server 进程</b>"]
        ECP["<b>EngineCore 进程</b><br/>• Scheduler、MultiprocExecutor<br/>• 把调度结果发给两台机器"]
        S0["<b>Worker 0–7</b><br/>• 流水线第 1 段<br/>• GPU 0–7，合并走机内 NVLink"]
    end
    subgraph N1["机器 1 · 8 × GPU · vllm serve --nnodes 2 --node-rank 1 --headless"]
        direction TB
        HL["<b>启动进程（headless）</b><br/>• 只拉起并看护本机的 Worker<br/>• 不起 API Server，也不起 EngineCore"]
        S1["<b>Worker 8–15</b><br/>• 流水线第 2 段<br/>• GPU 0–7"]
    end
    API <-->|"ZMQ"| ECP
    ECP -->|"SchedulerOutput：本机读共享内存"| S0
    ECP -->|"SchedulerOutput：跨机经 ZMQ"| S1
    S0 ~~~ HL
    HL -->|"拉起"| S1
    S0 ==>|"中间结果：跨机 NCCL"| S1
    S1 -.->|"ModelRunnerOutput：Worker 8 跨机交回"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API,ECP,HL cp
    class S0,S1 dp
```

**说明**：

- 机器 1 用 `--headless` 启动，只拉起本机的 8 个 Worker，不起 API Server 和 EngineCore。
- Worker 按张量并行优先编号，所以 0–7 正好在机器 0 上。张量并行的合并每层都要做，留在机内走 NVLink；跨机的只有两段之间传一次中间结果，以及调度消息。
- 结果由最后一段的第一个 Worker 交回，也就是 Worker 8（16 − 8 = 8），它在机器 1 上，所以 token id 要跨机回来。

**4、单机，数据并行 2 × 张量并行 2：两套引擎，各管各的 KV。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：单机，数据并行 2 × 张量并行 2：两个 API Server、一个 DPCoordinator、两个 EngineCore 进程，各带 2 个 Worker
flowchart TB
    subgraph N0["机器 · 4 × GPU · vllm serve --data-parallel-size 2 --tensor-parallel-size 2"]
        direction TB
        subgraph FE["前端进程"]
            direction LR
            A0["<b>API Server 0</b>"]
            A1["<b>API Server 1</b>"]
            CO["<b>DPCoordinator 进程</b><br/>• 收集排队情况<br/>• 告诉 API Server"]
        end
        subgraph R1["引擎 1"]
            direction TB
            E1["<b>EngineCore 进程</b><br/>• 自己的调度器<br/>• 自己的 KV 账本"]
            W1["<b>Worker × 2</b><br/>• GPU 2–3<br/>• 张量并行 2"]
        end
        subgraph R0["引擎 0"]
            direction TB
            E0["<b>EngineCore 进程</b><br/>• 自己的调度器<br/>• 自己的 KV 账本"]
            W0["<b>Worker × 2</b><br/>• GPU 0–1<br/>• 张量并行 2"]
        end
    end
    FE -->|"请求发给较空的那个"| R0 & R1
    E0 --> W0
    E1 --> W1
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class A0,A1,CO,E0,E1 cp
    class W0,W1 dp
```

**说明**：

- 每个 API Server 都能把请求发给任何一份引擎，按 `DPCoordinator` 发布的排队情况挑。
- 两份引擎的 KV 不共用。同一段前缀要让后面的请求命中，得把它们发给同一份引擎。
- 有多个 API Server 时，`vllm serve` 自己只负责启动和看护，图里没有画。

**5、多个 API Server：只加前端，GPU 这边不变。**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：--api-server-count 4：四个 API Server 共用一个 EngineCore 进程
flowchart TB
    subgraph N0["机器 · 1 × GPU · vllm serve --api-server-count 4"]
        direction TB
        A0["<b>API Server 0</b>"]
        A1["<b>API Server 1</b>"]
        A2["<b>API Server 2</b>"]
        A3["<b>API Server 3</b>"]
        ECP["<b>EngineCore 进程</b><br/>• 每个 API Server 一对 ZMQ 输入 / 输出 socket<br/>• Worker 也在本进程里"]
    end
    A0 & A1 & A2 & A3 <-->|"ZMQ"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class A0,A1,A2,A3 cp
    class ECP dp
```

文字处理成了瓶颈时用这种方式，例如 prompt 很长、并发很高、每步都要解析工具调用。GPU 已经跑满时，加它没有用。

还有一种部署不在这五种里：把读 prompt 和生成拆到两组不同的 vLLM 上，中间传 KV。每一组仍是上面的某一种，见[《PD 分离》](/prefill-decode-disaggregation.html)。

## 九、去哪里读源码

### 1. 目录之间谁调用谁

和一条请求有关的目录有九个：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：vLLM v0.35.0 的源码目录：实线是一条请求的调用方向，虚线是进程之间的消息
flowchart TB
    subgraph PA["API Server 进程"]
        direction LR
        EP["<b>vllm/entrypoints/</b><br/>• HTTP 接口<br/>• 命令行 vllm serve"]
        RD["<b>vllm/renderers/</b><br/>• 套对话模板、分词"]
        EN1["<b>vllm/v1/engine/</b><br/>• async_llm.py<br/>• input_processor.py<br/>• output_processor.py"]
        EP --> RD
        EP --> EN1
    end
    subgraph PE["EngineCore 进程"]
        direction LR
        EN2["<b>vllm/v1/engine/core.py</b><br/>• 主循环"]
        CO["<b>vllm/v1/core/</b><br/>• sched/：调度器<br/>• KV 块管理"]
        EX["<b>vllm/v1/executor/</b><br/>• 拉起和驱动 Worker"]
        EN2 --> CO
        EN2 --> EX
    end
    subgraph PW["Worker 进程"]
        direction LR
        WK["<b>vllm/v1/worker/</b><br/>• gpu_worker.py<br/>• gpu/model_runner.py"]
        ME["<b>vllm/model_executor/</b><br/>• 模型定义<br/>• 并行线性层"]
        AT["<b>vllm/v1/attention/</b><br/>• FlashAttention、Triton 等后端"]
        CS["<b>csrc/</b><br/>• CUDA / C++ kernel"]
        WK --> ME --> AT
        ME --> CS
    end
    PA -. "core_client.py 发 ZMQ 消息" .-> PE
    PE -. "共享内存队列" .-> PW
    classDef api fill:#eef5ff,stroke:#5880b4
    classDef core fill:#fff8e1,stroke:#c98a1b
    classDef work fill:#eff9f4,stroke:#4b9477
    class EP,RD,EN1 api
    class EN2,CO,EX core
    class WK,ME,AT,CS work
```

**说明**：

- `vllm/v1/engine/` 分在两个进程里：`core.py` 在 EngineCore，`async_llm.py` 等在 API Server。目录是按功能分的，不是按进程分的。
- 图里没画 `vllm/distributed/`：通信代码各处都用，共享内存队列和 NCCL 的封装都在那里。
- 代码里的 `import` 并不严格按这个方向，常有下层引用上层定义的数据结构。读代码时跟着图里的箭头走，不要跟着 `import` 走。

`csrc/` 里的 CUDA 代码怎样编译进安装包、Python 怎样调到它们，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html#5-forward-里的-kernel-从哪来python-怎样调到-c--cuda--triton)。

### 2. 模块、源码和进程对照

| 想看什么 | 从哪开始 | 在哪个进程 |
|---|---|---|
| chat 接口、请求和响应的格式 | `vllm/entrypoints/openai/chat_completion/`：`api_router.py`、`serving.py`、`protocol.py` | API Server |
| 套模板、分词 | `vllm/renderers/` | API Server |
| 请求的收发和流式输出 | `vllm/v1/engine/async_llm.py` → `AsyncLLM` | API Server |
| 构造引擎的输入 | `vllm/v1/engine/input_processor.py` → `InputProcessor` | API Server |
| 变回文本、检查停止词 | `vllm/v1/engine/output_processor.py`、`detokenizer.py` | API Server |
| 和 EngineCore 通信 | `vllm/v1/engine/core_client.py` → `AsyncMPClient`、`DPLBAsyncMPClient` | API Server |
| **主循环（建议从这里读起）** | `vllm/v1/engine/core.py` → `EngineCore.step()`、`step_with_batch_queue()`、`EngineCoreProc` | EngineCore |
| 调度器 | `vllm/v1/core/sched/scheduler.py` → `Scheduler.schedule()`、`update_from_output()`；`async_scheduler.py` | EngineCore |
| 请求的状态 | `vllm/v1/request.py` → `Request` | EngineCore |
| KV 块的分配和复用 | `vllm/v1/core/kv_cache_manager.py`、`kv_cache_coordinator.py`、`single_type_kv_cache_manager.py`、`block_pool.py` | EngineCore |
| 把一步交给 Worker | `vllm/v1/executor/abstract.py`、`multiproc_executor.py`、`uniproc_executor.py`、`ray_executor_v2.py` | EngineCore |
| Worker 的主循环 | `vllm/v1/executor/multiproc_executor.py` → `WorkerProc.worker_busy_loop()` | Worker |
| 一张卡的初始化、权重和 KV 显存 | `vllm/v1/worker/gpu_worker.py` → `Worker` | Worker |
| 跑一步 | `vllm/v1/worker/gpu/model_runner.py` → `GPUModelRunner.execute_model()`、`sample_tokens()` | Worker |
| 槽位、块表、这一步的批次 | `vllm/v1/worker/gpu/`：`states.py`、`block_table.py`、`input_batch.py` | Worker |
| 模型定义 | `vllm/model_executor/models/` | Worker |
| 注意力后端 | `vllm/v1/attention/backends/` | Worker |

Table: 模块、源码与进程的对照（vLLM v0.35.0）

<details markdown="1">
<summary><b>📂 进程之间的消息、通信和启动</b></summary>

| 想看什么 | 从哪开始 |
|---|---|
| API Server 与 EngineCore 之间的消息 | `vllm/v1/engine/__init__.py` → `EngineCoreRequest`、`EngineCoreOutputs` |
| 发给 Worker 的调度结果 | `vllm/v1/core/sched/output.py` → `SchedulerOutput`、`NewRequestData`、`CachedRequestData` |
| Worker 交回的结果 | `vllm/v1/outputs.py` → `ModelRunnerOutput` |
| 返回给接口层的文本 | `vllm/outputs.py` → `RequestOutput` |
| 共享内存队列 | `vllm/distributed/device_communicators/shm_broadcast.py` → `MessageQueue` |
| Worker 之间的通信分组 | `vllm/distributed/parallel_state.py` |
| 启动多个 API Server | `vllm/entrypoints/cli/serve.py` → `run_multi_api_server()`；`vllm/v1/utils.py` → `APIServerProcessManager` |
| 启动 EngineCore 与就绪握手 | `vllm/v1/engine/utils.py` → `launch_core_engines()` |
| 拉起 Worker | `vllm/v1/executor/multiproc_executor.py` → `WorkerProc.make_worker_process()` |
| 数据并行的协调 | `vllm/v1/engine/coordinator.py` → `DPCoordinator` |

Table: 消息、通信和启动的源码位置

</details>

## 十、本文小结

- **一条路**：文本在 API Server 变成 token id，在 EngineCore 排队、调度，在 Worker 上计算，选出的 token id 原路返回。中间那一圈，每生成一个 token 转一次。
- **三类进程**：API Server 管文字，EngineCore 做决定，Worker 做计算。它们之间只发消息。
- **两种编号**：请求编号对上 EngineCore 和 Worker 两边的记录，块号对上账本和显存里的 KV。
- **两种流量**：编号和 token id 经过 EngineCore；张量只在 GPU 和 GPU 之间走。
- **异步调度**：GPU 算这一步时，CPU 排好下一步。只要 CPU 更快，它花的时间就看不出来。

[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html#六由此引出的问题)列出的问题里，有四个落在引擎内部。把它们和模块对上，就是后面各篇的骨架：

| 问题 | 由谁承担 | 在哪一篇展开 |
|---|---|---|
| 一、这一步给谁算、算多少 | `Scheduler` | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| 二、KV 放在哪、怎样共用 | `KVCacheManager`、`BlockPool` | [《KV Cache》](/kv-cache-memory-core.html) |
| 三、怎样算得更快 | `GPUModelRunner`、注意力后端、kernel | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html) |
| 四、一张卡不够怎么办 | `Executor`、`Worker`、NCCL | [《Multi-GPU》](/multi-gpu-scaling-strategies.html) |

Table: 四个问题与承担它的模块

## 十一、自测

1. API Server 和 EngineCore 为什么分成两个进程？中间传什么？

   <details markdown="1"><summary>答案</summary>

   分词、把 token 变回文字、处理 HTTP 都占 CPU，而且忽快忽慢。和调度放在同一个 Python 进程里，会抢同一把全局锁，拖慢每一步。分开以后，EngineCore 可以稳定地一步接一步。中间用 ZMQ 传 token id 和采样参数，回来的是新的 token id，没有文本，也没有权重、KV 这些大张量。

   </details>

2. 一个请求 prompt 有 2050 个 token，生成 300 个，每块存 64 个。它一共转几圈？结束时占几个 KV 块？

   <details markdown="1"><summary>答案</summary>

   300 圈：第 1 圈算完整个 prompt，选出第 1 个 token；后面 299 圈各选 1 个。（prompt 一步放得下、没有命中前缀的情况。）最后选出的那个 token 不用再算，所以一共算过 2050 + 299 = 2349 个，2349 ÷ 64 向上取整是 37 块。

   </details>

3. 每块 4 格，R3 占了块 5 和块 6，已经算过 4 个 token。这一步算 1 个，它的 K、V 写到第几格？

   <details markdown="1"><summary>答案</summary>

   位置从 0 数起，已经算过 4 个，这一个的位置是 4。4 ÷ 4 = 1 余 0，落在第 2 块（块 6）的第 1 格：6 × 4 + 0 = 24。和第五章图里的一致。

   </details>

4. 一个请求的开头命中了前缀缓存。Worker 怎样知道的？

   <details markdown="1"><summary>答案</summary>

   它不知道。引用计数和哈希都留在 EngineCore。Worker 收到的只是：这个请求占哪些块、已经算过多少个、这一步算几个。命中让「已经算过」从一个大于 0 的数开始，要算的 token 就少了。

   </details>

5. 8 张卡做张量并行，每个 Worker 都会选出 token 吗？谁把结果交回去？

   <details markdown="1"><summary>答案</summary>

   都会。最后一层的输出合并之后，每个 Worker 手里都是完整的一份，用同样的随机数选，结果相同。只有 Worker 0 把结果交回 EngineCore。如果还有流水线并行，就由最后一段的第一个 Worker 交回，因为只有最后一段算得出结果。

   </details>

6. 异步调度时，上一步的 token 还没回到 CPU，下一步的输入从哪来？

   <details markdown="1"><summary>答案</summary>

   从 GPU 上的槽位来。选出的 token 直接写进这个请求的槽位，下一步 GPU 自己去取。调度器只需要知道这个请求再算 1 个，先记一个占位，等 token 回到 CPU 再填上。

   </details>

7. 把数据并行从 1 改成 2、张量并行从 2 改成 4、`--api-server-count` 从 1 改成 4，各多出什么进程？

   <details markdown="1"><summary>答案</summary>

   数据并行：多一个 EngineCore 和它带的一组 Worker，还多一个 `DPCoordinator`；没指定 `--api-server-count` 时，API Server 也变成 2 个。张量并行：每个 EngineCore 多带 2 个 Worker。`--api-server-count`：只多 3 个 API Server，GPU 这边不变。

   </details>

[^q0]: 文本先进 **API Server** 进程，套模板、分词，变成 token id；用 ZMQ 发给 **EngineCore** 进程，排队等调度。每一步，EngineCore 决定给谁算、算几个 token、KV 放在哪些块，把这份只有整数的 `SchedulerOutput` 写进共享内存队列，每个 **Worker** 都读一份；Worker 准备输入、跑前向、选出 token，由其中一个交回 token id。EngineCore 更新状态，接着排下一步，同时把 token id 发回 API Server，变成文字推给客户端。各卡之间的张量用 NCCL 直接传，不经过 EngineCore。详见[第二章](#二跟着一个请求走一遍)到[第五章](#五请求和-kv-块怎样对上)。
[^q1]: 靠三件事。**传得少**：只传编号和 token 数，不传权重、KV 和中间结果，消息大小和模型大小无关。**分得开**：文字处理在另一个进程，不占调度的时间。**提前做**：GPU 算这一步时，CPU 已经排好下一步；上一步选出的 token 留在 GPU 上，下一步直接取。前提是 CPU 排一步比 GPU 算一步快。小模型、高并发时这一点未必成立：vLLM v0.6.0 优化之前，Llama-3-8B 在一张 H100 上只有 38% 的时间花在 GPU 计算上。详见[第六章](#六cpu-怎样不拖慢-gpu)。
