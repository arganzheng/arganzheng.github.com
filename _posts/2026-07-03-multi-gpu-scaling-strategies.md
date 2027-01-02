---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（09）：Multi-GPU：一张卡不够时如何扩展？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
date: 2026-07-03
---

> **更新 @2026-12-25**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：实现以 vLLM v0.35.0（tag `4cc0dd4`）为准。文中的耗时是按显存带宽和链路带宽算出的下限，不是实测。

前面几篇讲的都是一个引擎怎样跑得好。这一篇讲一张卡不够用的时候。Llama-3-70B 的权重有 141 GB，一张 80 GB 的 H100 放不下；就算放得下，几百个用户同时来，一张卡也算不过来。

多加几张卡，就要决定每张卡放什么、算什么。切法一旦定了，卡与卡之间要传什么、传多少次，也就定了。

> **一张卡装不下、或者不够快时，模型和 KV 怎样分到多张卡上？[^q0] 每种分法要付出什么代价？[^q1] 几种分法叠在一起时，rank 怎样排，通信走哪条链路？[^q2]**

## 一、总览：先看缺什么，再决定怎么切

### 1. 本篇的主线：缺什么 → 切哪一维 → 通信走哪条链路

先分清缺的是吞吐还是容量：装得下、只是不够快，就复制；装不下，就切。切法一定，卡与卡之间传什么、多久传一次也就定了。最后把几种切法叠起来放到机器上，让通信最频繁的走最快的链路。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先分清缺什么，再看每种切法切什么、传什么，最后组合起来放到机器上
flowchart TB
    Q{"缺的是吞吐<br/>还是容量？<br/>（第一章）"}
    subgraph COPY["装得下，但不够快：复制"]
        DP["<b>DP（第二章）</b><br/>• 什么都不切，各副本处理不同请求<br/>• 普通模型的副本之间不通信<br/>• 前缀缓存不共享，要挑副本<br/>• 叠加时永远在最外层"]
    end
    subgraph CUT["装不下：切开，每种切法带来一种通信"]
        direction TB
        TP["<b>TP：一个 Linear 放不下（第三章）</b><br/>• 层内按列切、按行切，成对用<br/>• 每层两次 All-Reduce，频率最高<br/>• 直接加在一步的时间上，要留在 NVLink 域内"]
        PP["<b>PP：整个模型太大（第四章）</b><br/>• 按层分成 Stage<br/>• 只在 Stage 边界传一次 hidden_states，可以跨机<br/>• 单个请求不会变快，要同时放几个 microbatch"]
        EP["<b>EP：Expert 太多，放不下、也读不过来（第五章）</b><br/>• 按 Expert 分到各张卡，每张卡只存、只读自己那几个<br/>• 用的就是 DP × TP 那些卡，不额外占卡<br/>• 每个 MoE 层一次 Dispatch、一次 Combine<br/>• 副本要一起走每一步，热门 Expert 多放几份"]
        CP["<b>CP：上下文太长（第六章）</b><br/>• 按 token 切<br/>• PCP 每层收齐 K、V，DCP 合并部分结果"]
        TP -- "层太多，一台机器放不下" --> PP
        PP -- "MoE：大头是 Expert" --> EP
        EP -- "权重放下了，轮到上下文" --> CP
    end
    COMBO["<b>组合起来（第七章）</b><br/>• rank 按 DP × PP × PCP × TP 排布，TP 在最内层<br/>• NVLink 域内和走网卡差一个数量级<br/>• 域是一台 8 卡机器，或一个 NVL72 机柜<br/>• 让通信和计算重叠，减少同步点<br/>• 觉得慢时，先分清是带宽不够还是在等人<br/>• 按模型规模和场景选组合"]
    Q -- "吞吐" --> DP
    Q -- "容量" --> TP
    DP -- "整组卡再复制 N 份" --> COMBO
    CP -- "几种切法叠在一起用" --> COMBO
    classDef q fill:#f5f5f5,stroke:#616161
    classDef copy fill:#fff8e1,stroke:#f9a825
    classDef cut fill:#e3f2fd,stroke:#1565c0
    classDef combo fill:#e8f5e9,stroke:#2e7d32
    class Q q
    class DP copy
    class TP,PP,EP,CP cut
    class COMBO combo
```

**说明**：

- **缺的是吞吐还是容量**：这个分叉决定了后面的全部选择。容量不够，是被迫拆开，拆开就一定要通信；吞吐不够，是整体复制，普通模型的副本之间不用传任何激活。所以先分清是哪一种。
- **切哪一维**：四种切法对应四种「太大」，不能互相替代，实际部署常常同时用两三种。
  - TP（Tensor Parallelism，[第三章](#三tp-tensor-parallelism每一层都切开)）
  - PP（Pipeline Parallelism，[第四章](#四pp-pipeline-parallelism按层分成-stage)）
  - EP（Expert Parallelism，[第五章](#五ep-expert-parallelism把-expert-分到各张卡)）：只用在 MoE 模型上，这种模型把一层的 FFN 换成很多个小的 FFN（Expert），每个 Token 只用其中几个，见[第五章第 1 节](#1-moe-的一层在算什么)。除了装下权重，它还让每张卡每一步少读权重；它把 Expert 重新分到已有的卡上，不像 TP、PP 那样让总卡数翻倍
  - CP（Context Parallelism，[第六章](#六cp-context-parallelism长上下文按-token-切)）
- **DP：整个模型复制一份**（[第二章](#二dp-data-parallelism复制整份模型)）：DP（Data Parallelism）和其余四种不是一类。它的前提就是一组卡已经装得下，所以叠加时总在最外层。
- **通信的位置与频率**（[TP](#6-每步要传多少)、[PP](#2-一个请求怎样走过各个-stage)、[EP](#2-ep-的五个阶段)、[CP](#2-按-token-切以后缺什么)）：TP 是每层两次，PP 是每个 Stage 边界一次。Llama-3-70B 有 80 层，TP 每步要做 160 次 All-Reduce，PP 分 4 个 Stage 只传 3 次。频率差这么多，直接决定了哪种切法可以跨机器。
- **混合并行与 rank 布局**（[rank 的排布](#1-rank-的排布)、[怎样选组合](#6-怎样选组合)）：vLLM 把 TP 排在最内层，让 rank 相邻、通信最频繁的 TP 组落在同一台机器里。DP 的副本整体复制，排在最外层。
- **通信落在哪条链路上**（[第七章第 2 节](#2-哪种通信走哪条链路)）：同一个 All-Reduce，走 NVLink 和走网卡差一个数量级。「TP 留在机内、PP 可以跨机器」不是要背的口诀，是从链路带宽推出来的。换成 NVL72 机柜，界线就从一台机器变成一个机柜。
- **让通信不出现在关键路径上**（[重叠](#4-通信的时候算点别的)、[排查](#5-觉得通信慢按什么顺序查)）：重叠能把通信藏到计算后面，但藏不掉同步点，最慢的 rank 不到，大家都得等。所以排查时先分清：是带宽打满了，还是在等某个 rank。

| 遇到的问题 | 用什么 | 切的是什么 | 卡之间传什么 |
|---|---|---|---|
| 装得下，要更多吞吐 | DP | 不切，整个复制 | 普通模型不传 |
| 每一层都太大，或者单个请求不够快 | TP | 层内的 Linear | 部分和的 All-Reduce，每层 2 次 |
| 一台机器装不下所有层 | PP | 按层切成 Stage | `hidden_states` 的 P2P send，每个 Stage 边界 1 次 |
| MoE 的 Expert 太多：放不下，每一步也读不过来 | EP | 按 Expert 切 | Token 和 Expert 的输出，每个 MoE 层 Dispatch、Combine 各 1 次 |
| 上下文太长 | CP | 按序列切 | K、V，或者 Attention 的部分结果 |

Table: 五种并行策略的选择表

TP、PP、EP、CP 是把一份模型切开，DP 是把整份模型复制几份，所以 DP 总在最外层：先用切法把模型放进一组卡，再把这组卡整体复制。切开首先是为了装下，但几种切法带来的好处不止这一样：

- **TP** 还让单个请求变快：每一层由几张卡一起算；
- **EP** 还让每张卡每一步少读权重：只读分到自己这里的 Expert；
- **CP** 里的 PCP 只省时间、不省显存，DCP 才省显存。

### 2. 同样 8 张卡，三种用法差多少

先看一笔具体的账：8 张 H100，跑 Llama-3-70B，每个请求 2050 个输入 token、300 个输出 token，整个请求的 KV 约 734 MiB。

![同样 8 张卡的三种切法：每张卡放什么，能放多少请求](/img/in-post/multi-gpu-scaling-strategies-eight-cards.svg)

- **TP = 8**：每张卡放每一层的 1/8，权重 17.6 GB，剩下约 50 GiB 放 KV。
- **PP = 2 × TP = 4**：前 4 张卡是 Stage 0，放 Layers 0–39；后 4 张是 Stage 1，放 Layers 40–79。每张卡的权重一样多，能放的请求也一样多。
- **DP = 2 × TP = 4**：两个副本各放一份完整的模型。权重存了两份，留给 KV 的就少了，合起来只能放约 370 个请求。

显存差多少一眼就能看出来，速度和通信的差别要看后面几章。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | DP | 请求发给哪个副本<br/>前缀缓存为什么不共享<br/>DP2×TP4 和 TP8 怎么选 |
| 三 | TP | Column Parallel 和 Row Parallel 怎样配对<br/>一层 Transformer 怎样切<br/>每步传多少，由谁来做 All-Reduce |
| 四 | PP | Stage 和 KV cache 怎样分<br/>prefill 和 decode 怎样走过各个 Stage<br/>流水线气泡，最慢的 Stage<br/>单个请求为什么不会变快 |
| 五 | EP | Router、Dispatch、Expert 计算、Combine<br/>All-Gather 与 All-to-All 两种做法<br/>副本里还有 TP 时怎样避免重复计算<br/>副本为什么要一起走<br/>热门 Expert 怎样处理 |
| 六 | CP | 按 token 切以后缺什么<br/>PCP 分担 prefill<br/>DCP 分担存 KV<br/>和 Ring Attention 的区别 |
| 七 | 混合并行 | rank 的排布<br/>通信走哪条链路<br/>通信与计算重叠<br/>慢了怎么查<br/>和训练时有什么不同 |
| 八 | 本文小结 | 六条要点 |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、DP (Data Parallelism)：复制整份模型

### 1. 每个副本各算各的

DP 把整个引擎复制几份，各自处理不同的请求：

```mermaid
%% 图：DP：每个 GPU 持有完整模型副本，各自处理不同请求
graph LR
    R["请求流"] --> G0["<b>GPU 0</b><br/>• 完整模型副本<br/>• 请求 1–10"]
    R --> G1["<b>GPU 1</b><br/>• 完整模型副本<br/>• 请求 11–20"]
    R --> G2["<b>GPU 2</b><br/>• 完整模型副本<br/>• 请求 21–30"]
```

图里一个副本只占一张卡，也可以是一组用 TP 合算的卡。每个副本是一个独立的 `EngineCore`，有自己的 Scheduler 和 KV 池，互相不知道对方在算什么。

启动时加一个参数，下面这条命令用 8 张卡起 2 个副本，每个副本 4 张：

```bash title="启动 2 个副本，每个副本 4 张卡"
vllm serve meta-llama/Meta-Llama-3-70B-Instruct \
  --data-parallel-size 2 --tensor-parallel-size 4
```

副本之间不传 `hidden_states`，**GPU 间零通信**，也不用等对方。复制 N 份以后，各项怎样变化：

| | 一个副本 | N 个副本 |
|---|---|---|
| 权重占的显存 | W | N × W |
| 能同时放的请求 | R | 约 N × R，每个副本各管各的 |
| 吞吐 | T | 接近 N × T |
| 单个请求的延迟 | 不变 | 不变，它只在一个副本里跑 |
| 要多做的事 | — | 决定请求发给谁 |

Table: DP 复制 N 份以后的变化

最后一行是 DP 唯一的新问题，下面两节讲它。

### 2. 请求发给哪个副本

API Server 给每个副本算一个负载分，发给分低的那个：

![DP 怎样选副本，以及前缀缓存为什么不共享](/img/in-post/multi-gpu-scaling-strategies-dp-pick-replica.svg)

- **基本分**是「排队的 + 在跑的」请求数。各引擎的数字由一个协调进程 `DPCoordinator` 汇总后发给 API Server，有一点延迟，所以 API Server 还会用自己刚发出去的请求数来兜底。
- **KV 紧张时加分**：有请求在排队，而且 KV 用掉了一半以上，说明这个副本短时间内腾不出位置。图中副本 1 总数更少，却因为这一项没有被选中。

也可以不用内置的分发：每个副本单独起一个服务，前面放自己的负载均衡器。

### 3. 前缀缓存不共享

选副本时只看负载，**不看哪个副本已经缓存了这段前缀**。图的下半部分，两个用户用同一段 2000 token 的 system prompt，被分到不同的副本，这 2000 个 token 就要各算一遍、各存一份。

副本越多，前缀命中率越低。前缀复用很重要的业务（多轮对话、长 system prompt），要在前面加一层按前缀或会话选副本的路由，做法见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

### 4. DP2×TP4 还是 TP8

| | DP = 2 × TP = 4 | TP = 8 |
|---|---|---|
| 每卡权重 | 35.3 GB | 17.6 GB |
| 能同时放的请求 | 约 370 个 | 约 550 个 |
| 一个请求 decode 一步的下限 | 10.5 ms | 5.3 ms |
| 每次 All-Reduce 要等几张卡 | 4 张 | 8 张 |
| 两边的 4 张卡之间 | 不通信 | 每层 2 次 All-Reduce |
| 前缀缓存 | 两份，互不可见 | 一份 |
| 坏一张卡 | 一条命令起的：整个服务停；两个副本各自单独起的：另一个还能服务 | 整个服务停 |
| 适合 | 模型不大、请求很多 | 模型大、单个请求要快 |

Table: 8 张 H100 跑 Llama-3-70B 的两种用法

decode 一步至少要把本卡的权重读一遍，H100 的显存带宽是 3.35 TB/s，35.3 GB 要 10.5 ms，17.6 GB 要 5.3 ms。

70B 这样的大模型，单卡放不下，也常常缺 KV 空间，优先用 TP = 8。8B 这样的小模型一张卡就够快，切开只会多出通信，优先多开副本。

> [!NOTE] MoE 模型的副本不是各跑各的
>
> 上面说的是普通模型。MoE 模型的 Expert 可以分散在所有副本的卡上，这时各副本必须一起走每一步，见[第五章第 6 节](#6-moe-的副本要一起走每一步)。

## 三、TP (Tensor Parallelism)：每一层都切开

### 1. 几张卡合算一个请求

DP 是每张卡处理不同的请求，TP 是几张卡一起算同一个请求：

![DP 与 TP 的请求路径对照](/img/in-post/multi-gpu-scaling-strategies-dp-vs-tp-request-path.svg)

每张卡只放每一层的一部分权重，读得少、算得少，所以单个请求变快了。代价是每一层都要把各卡的结果合起来。

### 2. 两种切法：Column Parallel 和 Row Parallel

一层里的计算主要是矩阵乘法 $$Y = XW$$。权重 $$W$$ 有两种切法：

- **Column Parallel（按列切）**：每张卡用完整的 X 乘自己那几列，得到 Y 的一段。各段拼起来就是 Y，不用相加。
- **Row Parallel（按行切）**：每张卡只拿输入的一段，乘自己那几行。得到的形状和最终结果一样，但只是其中一部分，叫**部分和**，要把各卡的加起来才对。

![Column Parallel 与 Row Parallel 的切法](/img/in-post/multi-gpu-scaling-strategies-column-row-parallel.svg)

$$W_{10}$$ 是 $$W_1$$ 分到第 0 张卡的那一份。d 是每张卡分到的列数或行数。

| | Column Parallel | Row Parallel |
|---|---|---|
| 每张卡的输入 | 完整的 X | 输入的一段 |
| 每张卡算出 | 输出的一段：$$Y_i = XW_{1i}$$ | 部分和：$$Z_i = Y_iW_{2i}$$ |
| 怎样得到完整结果 | 拼起来 | 加起来 |
| 用在哪里 | Q / K / V Projection，Gate / Up Projection | O Projection，Down Projection |

Table: Column Parallel 与 Row Parallel 的区别

「每张卡出一份，加起来，再让每张卡都拿到结果」这个动作叫 **All-Reduce**，它是 TP 主要的通信。

### 3. 为什么两种切法总是成对用

#### 3.1 单独用，每次都要通信

看两个连着的矩阵乘法，$$Y = XW_1$$，$$Z = YW_2$$。每次都单独处理，一共要通信两次：

1. 算 $$Y$$：$$W_1$$ 按列切，每张卡得到 $$Y$$ 的一段，要通信一次，拼成完整的 $$Y$$。
2. 算 $$Z$$：$$W_2$$ 按行切，每张卡只用 $$Y$$ 的一段，得到部分和，要再通信一次，把它们加起来。

第 1 步刚把 $$Y$$ 拼完整，第 2 步又只取其中一段。如果每张卡手里那一段，正好就是它下一步要用的那一段，第一次通信就可以省掉。

#### 3.2 一个按列切，一个按行切，中间不用传

它们确实是同一段。矩阵乘法里，$$Y$$ 的第 j 个数只和 $$W_2$$ 的第 j 行相乘。所以按列切 $$W_1$$、按行切 $$W_2$$，切的都是 $$Y$$ 的那 8 个数。用 4 张卡，每张卡 2 个：

![W₁ 按列切、W₂ 按行切的形状](/img/in-post/multi-gpu-scaling-strategies-tp-split-shapes.svg)

每张卡刚算出的 $$Y_i$$ 留在本卡，直接乘自己的 $$W_{2i}$$，得到部分和 $$Z_i$$。只在最后做一次 All-Reduce，如图的下半部分。

写成式子，就是把一次矩阵乘拆成四段再相加，每张卡算其中一段：

$$
Z = YW_2 = [Y_0 \mid Y_1 \mid Y_2 \mid Y_3]
\begin{bmatrix} W_{20} \\ W_{21} \\ W_{22} \\ W_{23} \end{bmatrix}
= Y_0W_{20} + Y_1W_{21} + Y_2W_{22} + Y_3W_{23}
$$

**规律**：Column Parallel → GPU 本地计算 → Row Parallel → All-Reduce。一对 Linear 只通信一次。

### 4. 例子：两张卡算一个小矩阵

把上面的过程换成真实的数，用两张卡走一遍。蓝色归 GPU 0，绿色归 GPU 1：

![两张卡合算一个小矩阵：W₁ 按列切，W₂ 按行切](/img/in-post/multi-gpu-scaling-strategies-tp-two-cards.svg)

1. **$$W_1$$ 按列切**。每张卡用完整的 X 乘自己那两列，得到 Y 的一半：GPU 0 得到 [1, 2]，GPU 1 得到 [4, 3]。
2. **$$W_2$$ 按行切**。Y 的前两个数只和 $$W_2$$ 的前两行相乘，这两行正好在 GPU 0 上，所以 **Y 不用传**。
3. **最后相加**。两张卡得到的部分和是 [1, 2] 和 [10, 4]，加起来的 [11, 6] 才和一张卡算的一样。

### 5. 放进一层 Transformer

一层里正好有两对这样的矩阵：Attention 的 Q / K / V Projection 和 O Projection，MLP 的 Gate / Up Projection 和 Down Projection。以 TP = 4 为例：

![TP=4 下的 Transformer Layer](/img/in-post/multi-gpu-scaling-strategies-tp-transformer-layer.svg)

图里 $$O_i$$、$$\mathrm{Down}_i$$ 是 O Projection、Down Projection 按行切后落在 GPU i 上的那份权重。每张卡乘出来的只是部分和，All-Reduce 之后才是完整输出。

| Transformer 部分 | TP 方式 | 为什么 |
|---|---|---|
| Q / K / V Projection | **Column Parallel** | 正好按 Head 切，每张卡几个完整的 Head |
| RoPE、softmax | **GPU 本地计算** | Head 之间互不相关，softmax 只在一个 Head 里做 |
| O Projection | **Row Parallel**，再 All-Reduce | 要用到所有 Head 的输出 |
| Gate / Up Projection | **Column Parallel** | 把 MLP 中间维度切到不同 GPU |
| Activation（SiLU、⊙） | **GPU 本地计算** | 每个数只和自己位置上的数有关 |
| Down Projection | **Row Parallel**，再 All-Reduce | 要用到所有中间维度 |
| RMSNorm、Residual | 每张卡各算一遍 | 输入已经合并好，各卡一样，计算量很小 |

Table: Transformer 各部分的 TP 方式

**规律**：Attention 一次 All-Reduce，MLP 一次，每层 2 次，和用几张卡无关。

换成 Llama-3-70B、TP = 8，每张卡上具体是多少：

![Llama-3-70B 的一层在 TP = 8 下怎样算](/img/in-post/multi-gpu-scaling-strategies-tp-layer-llama.svg)

- **Attention**：64 个 Head 分到 8 张卡，每卡 8 个；KV Head 只有 8 个，每卡 1 个。所以 **KV cache 也跟着切成了 8 份**，每张卡算自己的 Head 时只读自己的 KV。
- **MLP**：中间的 28672 维切成 8 份，每卡 3584 维。
- **RMSNorm 和残差**：输入已经合并好，每张卡各算一遍，不用通信。
- **All-Reduce**：每层 2 次，80 层就是 **160 次 All-Reduce**，每生成一个 token 都要走一遍。

### 6. 每步要传多少

#### 6.1 要合并多少数据

一次 All-Reduce 合并的，是这一层输出的 `hidden_states`：

$$
V = \text{这一步的 token 数} \times H \times \text{每个数的字节数}
$$

一步要合并 2 × 层数 次，合计就是 2 × 层数 × V。它和卡数无关，和 token 数成正比，所以 prefill 比 decode 大得多。

代入 Llama-3-70B，H = 8192，每个数 2 字节，80 层：

- 一个 token：8192 × 2 字节 = 16 KiB；
- 一步合并：2 × 80 = 160 次；
- 一个请求 decode 一步：16 KiB × 160 = 2.5 MiB。

其他情况只要乘上 token 数：

| 这一步在算什么 | 一次 All-Reduce | 每步 160 次合计 |
|---|---:|---:|
| 1 个请求 decode | 16 KiB | 2.5 MiB |
| 64 个请求 decode | 1 MiB | 160 MiB |
| 256 个请求 decode | 4 MiB | 640 MiB |
| 2050 个 token 的 prefill | 32 MiB | 约 5 GiB |

Table: Llama-3-70B 每步 All-Reduce 的数据量（BF16）

#### 6.2 每张卡实际要收多少

上面是要合并的数据量，链路上实际传的要多一些。常用的做法分两个阶段：

1. **Reduce-Scatter**：每张卡负责其中一段，从别的卡读来这一段的部分和，加好；
2. **All-Gather**：各卡把加好的那一段互相取回来，每张卡都有了完整结果。

下面把它缩小成 4 张卡、每卡 4 个数：

{% include anim.html name="multi-gpu-scaling-strategies-two-stage-allreduce-steps" title="两阶段 All-Reduce 的逐步演示（缩小为 TP = 4、每卡 4 段、每段 1 个数）" %}

N 张卡时数据切成 N 段，每个阶段每张卡都要从另外 N − 1 张卡各读一段，也就是 $$\frac{N-1}{N}$$ 份。两个阶段合计 $$2\frac{N-1}{N}$$ 份：TP = 4 是 1.5 份，TP = 8 是 1.75 份。

### 7. vLLM 用谁来做 All-Reduce

#### 7.1 按数据大小挑一种实现

小数据和大数据的瓶颈不一样。16 KiB 在 NVLink 上不到 0.1 µs 就传完了，时间全花在启动和互相等待上；32 MiB 才真正受带宽限制。所以 vLLM 准备了几种实现，每次按大小挑一个。H100、TP = 8 时：

| 一次的大小 | 相当于 | 谁来做 | 怎么做 |
|---|---|---|---|
| 不超过 0.5 MiB | 最多 32 个 token | FlashInfer | 每张卡把数据往多播地址写一次，由 NVSwitch 送到所有卡，各卡自己相加 |
| 0.5 MiB 到 64 MiB | 32 到 4096 个 token | PyTorch 的 Symmetric Memory | 让 NVSwitch 在交换机里做加法 |
| 大于 64 MiB | 更大的 prefill | NCCL | 英伟达的通用通信库，自己选走法 |

Table: H100、TP = 8 时按大小选择 All-Reduce 实现（v0.35.0 默认配置）

平时不用管这些选择。分界会随显卡和卡数变化，例如 TP = 4 时，FlashInfer 管到 2 MiB，2 到 8 MiB 由 vLLM 自己的 `CustomAllreduce` 接手（各卡直接读对方的显存），再往上才是对称内存。TP = 8 时没装 FlashInfer，256 KiB 以下的小消息也归 `CustomAllreduce`。它们各自怎样实现，见[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html)。

#### 7.2 从模型代码到具体实现

模型代码不关心最后是谁来做。从上到下有三层：

- **模型代码**只调用 `tensor_model_parallel_all_reduce()`，表示「这里要合并」。
- **`GroupCoordinator`** 管理一个通信组，知道该和哪几张卡合并。
- **`CudaCommunicator`** 按上表挑一种实现。换成别的芯片，换掉的是这一层。

> [!NOTE] NCCL 自己也要再选一次
>
> 同样是 NCCL，它可以把卡连成环（Ring）、连成树（Tree），或者让 NVSwitch 做加法（NVLS），取决于消息大小和卡的连接方式，见[《NCCL 架构（上）》的「候选：哪些算法和协议能用」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#八候选哪些算法和协议能用)。

### 8. 为什么 TP 要留在一个 NVLink 域里

用 NVLink 直接连在一起的一组 GPU，叫一个 **NVLink 域**。8 卡 H100 机器里，它就是这台机器的 8 张卡，所以平常说「TP 留在一台机器里」。

#### 8.1 每一次都直接加到这一步的时间上

All-Reduce 做完之前，后面的计算不能开始，所以它的时间会直接加到每一步上：

![两张卡的时间条：先等最慢的卡，再一起传，传完才能往下算](/img/in-post/multi-gpu-scaling-strategies-all-reduce-critical-path.svg)

**说明**：

- **先等最慢的卡**。GPU 0 算完了也不能走，要等 GPU 1 也交出部分和。
- **再等传完**。同样 4 MiB，走机内要 16 µs，走跨机要 147 µs，比一段计算还长。这两个数怎样算出来，见[下一小节](#82-走机内和走网卡差多少)。

一次通信的时间可以粗略分成两部分：

$$
t \approx \text{固定的启动和等待} + \frac{\text{数据量}}{\text{带宽}}
$$

数据小时前一项占大头，数据大时后一项占大头。TP 每步要付 160 次，两项都躲不开。

#### 8.2 走机内和走网卡差多少

代入 256 个请求同时 decode，先只算传输。一次要合并 4 MiB，TP = 8 时每张卡实际收 1.75 份（[第 6 节](#6-每步要传多少)），约 7.3 MB，再除以带宽：

| 走哪里 | 每张卡的单向带宽 | 一次 4 MiB | 每步 160 次 |
|---|---:|---:|---:|
| 机内 NVLink | 450 GB/s | 16 µs | 2.6 ms |
| NVL72 机柜内的 NVLink，可以跨主机 | 900 GB/s | 8 µs | 1.3 ms |
| 跨机 400 Gb/s 网卡（IB 或 RoCE） | 50 GB/s | 147 µs | 23.5 ms |

Table: 同一次 All-Reduce 在三种链路上的传输时间下限（TP = 8 的数据量）

拿它和 H100 上这一步的计算比。每张卡至少要把 17.6 GB 权重和 256 个请求的 KV（每个请求 2350 个 token，合计约 24.6 GB）读一遍，42.2 GB ÷ 3.35 TB/s ≈ 12.6 ms：

- **走机内**，通信 2.6 ms，是计算的一小部分；
- **走跨机**，通信 23.5 ms，比计算还长。

小数据也躲不过去：每次跨机至少要多等几微秒到几十微秒，160 次加起来就是几毫秒。

#### 8.3 NVL72：域是一个机柜，TP 可以跨主机

GB200、GB300 的 NVL72 机柜里有 18 台主机，每台 4 张卡，72 张卡全在一个 NVLink 域里（硬件见[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html#2-nvswitchany-to-any-全带宽)）。这时要看的是域，不是主机：

- **TP = 8 跨两台主机也没有问题**。通信走 NVLink，就是上表的第二行，比 H100 机内还快一倍。
- **出了机柜还是走网卡**，TP 组不能跨机柜。
- **放得开，不等于要开大**。TP 从 8 变成 16，每张卡要收的数据几乎不变（1.75 份变成 1.875 份），计算却只剩一半，通信占的比例反而接近翻倍。这种卡的显存也更大，GB200 每张 186 GB，Llama-3-70B 的 141 GB 权重一张就放得下。所以仍然取「装得下、够快」的最小值。
- **All-Reduce 的实现要跟着换**。vLLM 自己写的那个只能在一台主机内用，跨主机时由 FlashInfer 来做，见[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html#5-按拓扑各能用谁)。

> [!NOTE] Java 经验参照：热循环里的屏障
>
> 每层两次 All-Reduce，就像在一个 80 次的循环里，每次迭代都过两道 `CyclicBarrier`。不同的是，这里的屏障同步的是数据：不加起来，后面就算不对，所以不能靠「缩小临界区」去掉。能做的只有减少次数（换成 PP），或者在等的时候算别的（[第七章第 4 节](#4-通信的时候算点别的)）。

## 四、PP (Pipeline Parallelism)：按层分成 Stage

### 1. 按层分成 Stage

PP 不切开单独的一层，而是把模型沿层的方向切成几个连续的 **Stage**，每个 Stage 放在一张（或一组）卡上。以 60 层的模型、3 个 Stage 为例：

```mermaid
%% 图：PP 的数据流向：每个 GPU 负责一个 Stage，边界的 hidden_states 经 P2P send 传给下一个 Stage
graph LR
    A["<b>GPU 0 · Stage 0</b><br/>• Embedding<br/>• Layers 0–19<br/>• 这 20 层的 KV cache"] -->|"P2P send<br/>hidden_states"| B["<b>GPU 1 · Stage 1</b><br/>• Layers 20–39<br/>• 这 20 层的 KV cache"]
    B -->|"P2P send<br/>hidden_states"| C["<b>GPU 2 · Stage 2</b><br/>• Layers 40–59<br/>• 这 20 层的 KV cache<br/>• LM Head → logits"]
    C -.->|"sampled token<br/>开始下一步"| A
```

- **权重和 KV cache 都按层分**：L 层分成 P 个 Stage，每个 Stage 约占全部权重的 1/P，也只存自己那些层的 KV cache。
- **只在 Stage 边界通信**：P 个 Stage 有 P − 1 个边界，和总层数无关。每次传两个张量：最后一层的 `hidden_states`，和还没加上去的 `residual`，vLLM 留到下一层开头才加。每个都是 token 数 × H，所以合计是 TP 一次 All-Reduce 的 2 倍。
- **总计算量没有变少**：每一层还是要算，只是换了地方算。

代入 Llama-3-70B、PP = 4，每个 Stage 20 层：

![PP = 4 时权重和 KV block 怎样分到四个 Stage](/img/in-post/multi-gpu-scaling-strategies-pp-kv-by-stage.svg)

KV 的管理没有因此变复杂。整个引擎只有一个 Scheduler，R0 用 block 3 和 7，四个 Stage 就都用自己显存里的 block 3 和 7；请求结束时，Scheduler 收回一次编号，四个 Stage 就都空出来了。

### 2. 一个请求怎样走过各个 Stage

prefill 和 decode 走的是同一条路，差别在每次进去多少 token：

| | prefill | decode |
|---|---|---|
| 进 Stage 0 的 | 整段 prompt | 上一步刚生成的 1 个 token |
| 每个 Stage 对 KV cache 做什么 | 写下 prompt 的 KV | 读以前的，再添 1 个 |
| Stage 之间传的 `hidden_states` 和 `residual` | 2 × prompt 长度 × H | 2 × 1 × H |
| 最后一个 Stage | 算出 logits，得到第一个新 token | 算出 logits，得到下一个新 token |

Table: prefill 与 decode 在 PP 里的差别

用一条 6 个 token 的 prompt 走一遍：

![一个请求的 prefill 与 decode 走过四个 Stage](/img/in-post/multi-gpu-scaling-strategies-pp-prefill-decode.svg)

每个 Stage 的 KV 只有自己会读写，所以 **KV 从来不用在 Stage 之间传**。Llama-3-70B 上，2050 个 token 的 prefill 每个 Stage 边界传约 64 MiB，decode 每个请求只传 32 KiB。图里只写了 `hidden_states` 的形状。

### 3. 流水线气泡

#### 3.1 气泡出现在开头和结尾

一个 Stage 在等数据、没有活干的时间，叫**流水线气泡**。先看 3 个 Stage、4 个 microbatch 的一般情形：

![PP 的流水线气泡：Fill、Steady、Drain（3 stage × 4 microbatch）](/img/in-post/multi-gpu-scaling-strategies-pp-fill-steady-drain.svg)

- **Fill**：流水线逐渐填满。第一个 microbatch 还没传到后面，后面的 Stage 空着。
- **Steady**：所有 Stage 都在并行工作。
- **Drain**：流水线逐渐排空。前面的 Stage 已经没有新的活。

#### 3.2 microbatch 越多，气泡占得越少

第一个 microbatch 走完 P 个 Stage 要 P 格，后面的 M − 1 个每格出来一个，所以一共 P + M − 1 格。每个 Stage 真正干活的只有 M 格：

$$
\text{利用率} = \frac{M}{P + M - 1}
$$

- 图中 P = 3、M = 4，一共 3 + 4 − 1 = 6 格，利用率是 4/6，约 67%；
- 连续来 40 个 microbatch，一共 42 格，利用率是 40/42，约 95%。

#### 3.3 decode 要同时放 P 个 microbatch

decode 更难填满，因为前后有依赖：同一个 microbatch 的下一步，要等这一步的 token 从最后一个 Stage 出来才能开始。PP = 4 时，如果只有一个 microbatch，它走到哪个 Stage，哪个 Stage 在干活，其他三个都空着，利用率只有 1/4。

vLLM 的办法是同时放 P 个不同的 microbatch 出去：

![PP 同时在路上的 microbatch：只有一个时三个 Stage 空闲，四个错开后全部填满](/img/in-post/multi-gpu-scaling-strategies-pp-batches-in-flight.svg)

- **刚开始有空格**：后面的 Stage 要等前面传过来。请求断断续续时，这样的空格会反复出现。
- **同一个 microbatch 要隔四格才能走下一步**：A 的 step 2 要用 step 1 算出的 token，而那个 token 要到最后一个 Stage 才算出来，再发回给前面的 Stage。所以这里面的请求，每 4 格才得到一个 token。
- **填满靠的是并发**：一个 microbatch 里的请求在它走完之前不会再被调度，要有足够多的其他请求，才能凑出另外三个。

v0.35.0 默认开着异步调度，会再多排一个 batch 在后面，让 GPU 不用等 CPU。

> [!NOTE] Java 经验参照：流水线填不满，不是队列太短
>
> 这个形状就是一条生产者-消费者流水线。线程池里遇到下游空闲，常见的办法是加大队列。decode 时没有用：每个请求一步只有一个 token 的活，下一个 token 还没算出来，队列里没有东西可放。只有请求数够多才能填满。

### 4. 最慢的 Stage 决定节拍

#### 4.1 多久出来一个 microbatch

上面假设每个 Stage 一样快。只要有一个慢，后面的 Stage 都要等它，前面的算得再快也没用：

- **第一个 microbatch 出来的时间** = 各个 Stage 用时之和。
- **之后每隔多久出来一个** = 最慢那个 Stage 的用时。

用四个 Stage 10、10、15、10 ms 走一遍：

![最慢的 Stage 决定节拍：四个 Stage 用时 10、10、15、10 ms](/img/in-post/multi-gpu-scaling-strategies-pp-slowest-stage.svg)

- A 出来的时间：10 + 10 + 15 + 10 = 45 ms；
- B 到了 Stage 2，要等 A 算完才能开始，自己又要 15 ms，所以比 A 晚 15 ms，在 60 ms 出来。C、D 也一样，在 75、90 ms 出来。

同样的 45 ms 如果平均分到四个 Stage，每个 45 ÷ 4 = 11.25 ms，之后每 11.25 ms 就能出来一个。

#### 4.2 怎样切才均衡

所以切分的目标不是层数相等，而是让各个 Stage 的这几项都接近：

- 计算时间；
- 权重和 KV cache 占的显存；
- Embedding 和 LM Head 的额外开销，它们只在头尾两个 Stage 上。

vLLM 默认按层数平均分。除不尽时，多出来的层从倒数第二个 Stage 开始往前加，每个 Stage 加一层；最后一个 Stage 不加，因为它还要放最后的 Norm 和 LM Head。例如 61 层分 4 个 Stage，61 = 15 × 4 + 1，多出的一层给 Stage 2，得到 15、15、16、15。

想自己定，可以用环境变量 `VLLM_PP_LAYER_PARTITION="15,15,16,15"`。

### 5. 单个请求不会变快

假设一张卡读完全部权重要 T，用 N 张卡（先不算通信）：

- **TP = N**：N 张卡同时算同一层，一步约 T/N。
- **PP = N**：N 个 Stage 一个接一个算，每个 T/N，一步仍然是 T。

PP 只是让 N 个 microbatch 可以同时在路上，所以**吞吐可以涨到 N 倍，单个请求的延迟不变**。

代入 Llama-3-70B 和 4 张 H100，每张 35.3 GB 权重，读一遍 10.5 ms：

| | TP = 4 | PP = 4 |
|---|---|---|
| 一个请求出一个 token | 4 张卡同时读，10.5 ms | 一个 Stage 接一个 Stage 读，4 × 10.5 = 42 ms |
| 负载足够时，多久完成一个 batch | 10.5 ms | 10.5 ms（一个 microbatch） |
| 每步的通信 | 每层 2 次 All-Reduce，共 160 次 | Stage 之间 3 次 P2P send，加上把 token 发回去 |
| 一次传多少（256 个请求） | 4 MiB | 2 MiB（分成 4 个 microbatch，每个 64 个请求） |

Table: 同样 4 张卡，TP 与 PP 的差别（只算读权重的下限）

PP 用更长的单请求延迟，换来了很少的通信。160 次降到几次，跨机器也能接受。

### 6. 什么时候用

| 适合 | 不适合 |
|---|---|
| 一台机器装不下，要跨机器 | 一台机器用 TP 就装得下 |
| 并发高、请求来得连续 | 并发低，凑不满几个 microbatch |
| 更看重总吞吐 | 更看重单个请求的延迟 |

Table: PP 适合与不适合的情况

一个 Stage 不一定是一张卡，也可以是一组用 TP 合算的卡。最常见的组合是**机内 TP、机间 PP**：两台 8 卡机器，写 `--tensor-parallel-size 8 --pipeline-parallel-size 2`，频繁的 All-Reduce 留在机内，机器之间每个 microbatch 只传一次 `hidden_states`。传的时候 8 张卡各发 1/8，到了对面再在机内拼起来：

```mermaid
%% 图：机内 TP = 8、机间 PP = 2：每台机器一个 Stage，机器之间只传 hidden_states
graph LR
    subgraph M0["Node 0 · Stage 0"]
        A["<b>GPU 0–7</b><br/>• Layers 0–39<br/>• 每层切成 8 份<br/>• 机内每步 80 次 All-Reduce"]
    end
    subgraph M1["Node 1 · Stage 1"]
        B["<b>GPU 8–15</b><br/>• Layers 40–79<br/>• 每层切成 8 份<br/>• 机内每步 80 次 All-Reduce"]
    end
    A -->|"P2P send（网卡）<br/>hidden_states<br/>每个 microbatch 1 次"| B
```

训练也用 PP，但还要管反向传播和梯度，怎样排班见[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#五流水线并行)。

## 五、EP (Expert Parallelism)：把 Expert 分到各张卡

> [!NOTE] MoE 和 EP 分别在哪里讲
>
> MoE 是模型结构，EP 是把这种模型放到多张卡上的办法。本章第 1 节只讲理解 EP 要用到的 MoE 知识，更细的内容在另外两篇：
>
> - **MoE 本身**：路由怎样打分、共享专家、参数量怎么算、训练时怎样均衡负载，见[《MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html)。
> - **跨卡通信**：All-to-All 怎样实现、DeepEP 为什么快，见[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)。

### 1. MoE 的一层在算什么

#### 1.1 每个 Token 只用几个 Expert

MoE（Mixture of Experts）模型把一层的 FFN 换成很多个小的 FFN，每个叫一个 **Expert**。每个 Token 先过一个很小的 **Router**（也叫 Gate），选出 Top-K 个 Expert，只由它们来算，再按路由权重加起来。例如一个 Token 选了 E0 和 E2，权重各 0.5：

$$
y = 0.5 \times E_0(x) + 0.5 \times E_2(x)
$$

- **Router** 是一个小的线性层：用这个 Token 的 `hidden_states` 给每个 Expert 打一个分，取最高的 K 个，分数归一化以后就是路由权重。
- **每个 Expert** 的结构和普通 MLP 一样：Gate / Up Projection、SiLU、Down Projection，只是中间维度小得多。
- **共享专家**（Shared Expert）不经过 Router，每个 Token 都要算，输出直接加到上面的结果里。不是每个模型都有：DeepSeek-V3 每层在 256 个 Expert 之外另有 1 个，Mixtral 没有。它每一步都要用，最简单的放法是每张卡各存一份，不参与跨卡交换。下文说的 Expert 都指要经过 Router 选的那些。

打分的公式和一个 Expert 的完整计算见[《MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html#2-moe-层的结构)。

#### 1.2 MoE 省的是计算，存放和读取没有省

MoE 是模型结构，和用几张卡无关。它让总参数可以做得很大，不同的 Expert 各学各的，而每个 Token 只算其中几个。DeepSeek-V3 每层 256 个 Expert，每个 Token 只用 8 个：总参数 671B，一个 Token 只算约 37B。

省下的只是计算。一个 batch 里有很多 Token，各选各的 Expert，合起来几乎每个 Expert 都有人选。下图是 4 个 Token、8 个 Expert、每个 Token 选 2 个：

![MoE 省计算，EP 分存放和读取：4 个 Token、8 个 Expert 的例子](/img/in-post/multi-gpu-scaling-strategies-moe-vs-ep.svg)

- **横着看一行，是一个 Token 的计算**：8 个 Expert 只算 2 个。这是 MoE 带来的，放在一张卡上也一样。
- **竖着看一列，是一个 Expert 的权重**：只要有一个 Token 选了它，这一步就要把它从显存里读出来。4 个 Token 已经用到了 8 个里的 6 个。
- **放到 DeepSeek-V3 上**：假设 Token 选 Expert 是均匀的，32 个 Token 平均用到 256 个里的约 163 个，这一步要读约 434 GB 权重（FP8）；128 个 Token 时用到 98%。推导见[《MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html#1-期望激活专家数的推导)。

所以 MoE 留下两个问题：全部权重约 671 GB，一台 8 卡 H100 放不下；decode 的时间主要花在读权重上，而每一步几乎要把所有 Expert 读一遍。

#### 1.3 为什么按 Expert 分到各张卡

TP 也能切 Expert，把每个 Expert 都切成几份。但 Expert 本来就小，切完以后矩阵太窄，GPU 算起来效率低。更自然的办法是**每张卡放几个完整的 Expert**，这就是 EP。上面图里的最后一行就是它：

- **每张卡只存、只读自己那几个 Expert**。图里每张卡存 2 个、最多读 2 个。DeepSeek-V3 的 256 个 Expert 分到 32 张卡，每张卡每层只有 8 个，batch 再大也只读这 8 个。
- **计算总量不变，结果也不变**。图里分之前、分之后都是算 8 次，只是换了地方算。
- **可以分到很多张卡上**。TP 每层都要等 All-Reduce，一般不出一台机器；EP 不把 Expert 切碎，可以分到几十张卡。

新的问题是：Token 在这张卡上，它选的 Expert 可能在另一张卡上。

### 2. EP 的五个阶段

TP 切的是同一个线性层的权重，EP 分的是不同的 Expert：

![TP 切权重与 EP 切 Expert 的区别](/img/in-post/multi-gpu-scaling-strategies-tp-vs-ep-split.svg)

一层有 E 个 Expert、分到 N 张卡，每张卡就放 E/N 个，Expert 占的显存也降到 1/N。加上 EP 以后，一个 MoE 层分成五个阶段：Router 计算、选 Top-K、Dispatch、本地 Expert 计算、Combine：

![MoE 层执行流程：五个阶段](/img/in-post/multi-gpu-scaling-strategies-moe-layer-stages.svg)

- **Dispatch 和 Combine 是 EP 的全部代价**：每个 MoE 层 2 次跨卡通信。
- **通信的方式有两种**：All-Gather 加 Reduce-Scatter，或者两次 All-to-All。前者简单，后者省流量。[第 3 节](#3-默认做法all-gather-加-reduce-scatter)和[第 4 节](#4-卡多了以后all-to-all)用同一组数各走一遍。
- **本地 Expert 计算要等最忙的卡**：哪张卡收到的 Token 多，其他卡就等它，见[第 7 节](#7-热门-expert多放几份)。

### 3. 默认做法：All-Gather 加 Reduce-Scatter

#### 3.1 用 4 个 Token 走一遍

用 2 张卡、4 个 Expert、4 个 Token 走一遍。为了能口算，每个 Token 只有一个数，Expert 也只做一次乘法。要算的还是第 1 节的式子：输出 = 路由权重 × Expert 的结果，几个 Expert 加起来。

![EP 的默认做法：All-Gather 收齐全部 Token，各算各的 Expert，再 Reduce-Scatter](/img/in-post/multi-gpu-scaling-strategies-ep-allgather.svg)

1. **All-Gather**：每张卡把自己的 Token 和路由结果发给所有卡，于是每张卡都有全部 4 个 Token。
2. **本地 Expert 计算**：每张卡只算选中了自己 Expert 的那些，得到的是部分和。没有选中的记 0。
3. **Reduce-Scatter**：对应位置相加，每张卡只拿回自己原来的 Token。

四个 Token 逐个算：

| Token | 选中的 Expert 和路由权重 | GPU 0 算出（E0 ×2，E1 ×4） | GPU 1 算出（E2 ×6，E3 ×8） | 相加 |
|---|---|---|---|---:|
| t0 = 1 | E0：0.5，E2：0.5 | 0.5 × 2 × 1 = 1 | 0.5 × 6 × 1 = 3 | 4 |
| t1 = 2 | E0：0.5，E1：0.5 | 0.5 × 2 × 2 + 0.5 × 4 × 2 = 6 | 0 | 6 |
| t2 = 3 | E2：0.5，E3：0.5 | 0 | 0.5 × 6 × 3 + 0.5 × 8 × 3 = 21 | 21 |
| t3 = 4 | E1：0.25，E3：0.75 | 0.25 × 4 × 4 = 4 | 0.75 × 8 × 4 = 24 | 28 |

Table: 四个 Token 在两张卡上的部分和与最终结果

这和 TP 是同一个思路：各卡出部分和，最后加起来。它不关心哪个 Token 选了谁，做法简单，消息大小也固定。H100 上 vLLM 默认就是这样做的（`--all2all-backend auto` 会选中 `allgather_reducescatter`）。

#### 3.2 一张卡上的多个 Expert 怎样一起算

一张卡通常同时放着几十个 Expert，每个收到的 Token 数还不一样。逐个 Expert 启动一次 GPU 计算太慢，vLLM 的办法是先把 Token 按 Expert 排好，再用一次 kernel 把所有 Expert 一起算完，这叫 **Grouped GEMM**。

还是上面 4 个 Token，看 GPU 0 怎样算出那一行部分和 1、6、0、4：

![Grouped GEMM：按 Expert 排序，用一次 kernel 算完一张卡上的多个 Expert](/img/in-post/multi-gpu-scaling-strategies-grouped-gemm.svg)

1. **摊成行**。一个 Token 选了本卡几个 Expert，就占几行。t1 两个都选中，占两行；t2 一个也没选中，不出现。
2. **按 Expert 排好**。同一个 Expert 的行挨在一起，成为一个小矩阵。每组从第几行开始，记在 `offset` 里。
3. **一次 kernel**。kernel 拿着 `offset`，知道哪几行乘哪个 Expert 的权重。两组行数不同也没关系。
4. **加回去**。每行乘上自己的路由权重，同一个 Token 的几行相加。

Grouped GEMM 省的是一次次启动的开销，省不掉另一个问题：**每个 Expert 分到的 Token 太少时，GPU 填不满**。GPU 一次按 128 行左右的小块来算，某个 Expert 只收到 1 个 Token，这一块也要占满一次。decode 时尤其明显，要靠更多的并发来填，见[《MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html#2-为什么-moe-的-gemm-天然低效)。

> [!NOTE] Fused MoE：分组、计算、加权放进一个 kernel
>
> vLLM 实际用的 kernel 还要更进一步，把分组、计算和加权合成一个，叫 Fused MoE，省掉中间结果在显存里的来回读写。现成的实现有三类：基于 CUTLASS 的、FlashInfer 的，以及用 Triton 写的后备实现，vLLM 按显卡和量化格式挑一个。

### 4. 卡多了以后：All-to-All

#### 4.1 只发给目标 Expert 所在的卡

All-Gather 有浪费。上面的例子里，t1 的两个 Expert 都在 GPU 0 上，根本不用发给 GPU 1。另一种做法是只发给目标 Expert 所在的 GPU。每张卡都给其他卡发不同的内容，这种通信叫 **All-to-All**。

同样 4 个 Token，All-Gather 要发 4 份，All-to-All 只要发 2 份，结果一样：

![EP 的 All-to-All 做法：只把 Token 发给目标 Expert 所在的 GPU](/img/in-post/multi-gpu-scaling-strategies-ep-alltoall.svg)

t0 选了 E0 和 E2，一个在本卡，一个在 GPU 1，所以两张卡上都算了 t0，最后回到 GPU 0 相加。

#### 4.2 发送之前：重排、打包、记下原位置

All-Gather 每张卡收到的都一样，顺序也固定。All-to-All 发给每张卡的内容不同，个数也不同，所以发送之前要先整理：

![发送缓冲区：按目标 GPU 重排，每份记下原位置、Expert ID 和路由权重](/img/in-post/multi-gpu-scaling-strategies-all-to-all-dispatch.svg)

1. **按目标 GPU 重排**。发给同一张卡的挨在一起，再告诉对方一共几份，对方才知道收多少。
2. **每份带上三样东西**。Expert ID 告诉对方用哪个 Expert 算，路由权重用来加权，原位置留给 Combine。
3. **Combine 按原位置加回去**。对方算完，结果沿原路发回。GPU 1 发回的 3 加到位置 0，和本卡算的 1 合成 4。

这些整理也要花时间，所以卡少时，All-to-All 省下的流量不一定抵得过它。

#### 4.3 卡越多，All-to-All 省得越多

比较一个 Token 要跨卡发几份：

- **All-Gather**：发给其余 N − 1 张卡，和选了谁无关。
- **All-to-All**：选中的 k 个 Expert 在哪几张卡上，就发给哪几张，最多 k 份。

All-to-All 平均发几份，可以这样估。假设 Expert 是随机选的，分三步：

1. 一个 Expert 不在某张卡上的概率是 $$1 - 1/N$$；
2. k 个都不在这张卡上，概率约是 $$(1 - 1/N)^k$$，这张卡就不用发；
3. 其余 N − 1 张卡，每张要发的概率都是 $$1 - (1 - 1/N)^k$$，加起来就是平均份数：

$$
(N - 1) \times \left[1 - \left(1 - \frac{1}{N}\right)^k\right] \text{ 份}
$$

代入 k = 8、N = 8：$$(7/8)^8 \approx 0.34$$，所以是 7 × (1 − 0.34) ≈ 4.6 份。其他卡数同样算：

| Expert 分在几张卡上 | All-Gather：每个 Token 发几份 | All-to-All：平均发几份 |
|---:|---:|---:|
| 8 | 7 | 4.6 |
| 16 | 15 | 6.0 |
| 64 | 63 | 7.5 |

Table: 两种做法下每个 Token 要跨卡发送的份数

每一份是一个 Token 的 `hidden_states`。DeepSeek-V3 的 H = 7168，用 BF16 约 14 KiB；Combine 时 Expert 的输出也是这么大。各种精度下的字节数见[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#1-每个-token-多少字节)。

#### 4.4 什么时候换后端

All-Gather 的份数随卡数一直涨，All-to-All 最多 8 份。8 张卡时差不到一倍，简单的做法就够了；几十张卡以上就要换成 All-to-All 的后端，例如 DeepSeek 开源的 DeepEP：

| 场景 | `--all2all-backend` |
|---|---|
| 单机、卡不多 | 默认的 `auto` |
| 一个 NVL72 机柜以内 | 默认的 `auto`，它会选 `flashinfer_nvlink_one_sided`：发送方经 NVLink 直接写进对方的显存 |
| 多机，以 prefill 为主 | `deepep_high_throughput` |
| 多机，以 decode 为主 | `deepep_low_latency` |

Table: 常用的 EP 通信后端

NVL72 那一行有条件：不带 LoRA，没有手动指定 `--moe-backend`，权重是 BF16 / FP16、NVFP4 或按 128 × 128 分块的 FP8。不满足时 `auto` 退回 All-Gather 的做法，启动日志里会写原因。

DeepEP 怎样实现，见[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)。

### 5. Expert 分在多少张卡上

#### 5.1 一个副本：Attention 用 TP，Expert 用 EP

EP 只管 Expert，Attention 仍然由 TP 来切。一层里两种切法各管一半，以 4 张卡、64 个 Expert 为例：

![Attention 用 TP、MoE 用 EP 的 Transformer Block](/img/in-post/multi-gpu-scaling-strategies-attention-tp-moe-ep-block.svg)

只有一个副本时，Attention 之后的 All-Reduce 已经让每张卡都有了全部 Token，不用再 All-Gather，各卡算完自己的 Expert，All-Reduce 一次就行。

#### 5.2 多个副本：Expert 分到所有副本的卡上

vLLM 没有「EP = 多少」这个参数，只有一个开关 `--enable-expert-parallel`，默认关闭。打开以后，**Expert 分到所有副本的所有卡上**：DP = 2、TP = 4 就是 8 张。

![DP = 2 × TP = 4、64 个 Expert：开不开 EP，每张卡放什么](/img/in-post/multi-gpu-scaling-strategies-ep-experts-layout.svg)

Attention 不受影响，每个副本仍按 TP 切 Head，各管各的请求和 KV。变的只有 Expert：

- **关闭时**，每个副本各有一套 Expert，按 TP 切开，副本之间不通信。
- **打开时**，全部副本共用一套 Expert，每卡放 8 个完整的。Expert 占的显存省下一半，副本之间从此要在每个 MoE 层交换 Token。

#### 5.3 副本里还有 TP：先各分一份，免得重复算

DP = 2、TP = 4 时还有一个麻烦。Attention 做完 All-Reduce，同一个副本的 4 张卡手里是**同样的** Token。如果照[第 3 节](#3-默认做法all-gather-加-reduce-scatter)直接在 8 张卡之间 All-Gather，每个 Token 就会出现 4 次，Expert 也要算 4 遍。

vLLM 的做法是先分再合：

![副本里有 TP 时，4 张卡先各取四分之一的 Token，算完再收齐](/img/in-post/multi-gpu-scaling-strategies-ep-sequence-parallel.svg)

- **先分**：副本内的 4 张卡各留四分之一，8 个 Token 每卡 2 个。Token 数除不尽时先补齐，最后再去掉。
- **中间不变**：8 张卡各拿着不同的 Token，按前面讲的做法交换和计算。
- **后合**：副本内再做一次 All-Gather，4 张卡又都有全部 8 个结果。

所以每个 MoE 层比 TP = 1 时多一次副本内的 All-Gather，它走机内。源码里的开关是 `use_sequence_parallel_moe`：打开了 EP，而且 DP 和 TP 都大于 1 时自动生效。H100 上默认的 `allgather_reducescatter` 和 DeepEP 都这样做，代码见[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#8-vllm-里-tpdp-与-ep-叠加)。

#### 5.4 例子：DeepSeek-V3 用 16 张卡

大型 MoE 常用很多个单卡副本。DeepSeek-V3 用两台机器、16 张卡，写 `--data-parallel-size 16 --enable-expert-parallel`，每张卡一个副本，也就没有上面的重复：

| 每张卡放什么 | 怎样算 | 显存 |
|---|---|---:|
| 一份完整的 Attention 等权重 | 每个副本都要有，不切 | 约 17 GB |
| 每层 256 ÷ 16 = 16 个 Expert | 全部 Expert 约 654 GB ÷ 16 张卡 | 约 41 GB |
| 合计 | 17 + 41 | 约 58 GB |

Table: DeepSeek-V3 分到 16 张卡，每张卡的权重

80 GB 的 H100 放得下，剩下的留给 KV。

#### 5.5 EP 分到 64 张卡：八台机器，还是一个机柜

EP 的卡越多，每张卡存的 Expert 越少，能留给 KV 的显存越多。但在 8 卡机器上，卡一多就要出机器。EP = 64 时，一张卡的其余 63 个对端里只有 7 个在同一台机器上，其余 56 个都要走网卡。按上一节的估算，一个 Token 发 7.5 份，约 6.7 份经过网卡。

NVL72 的一个机柜有 72 张卡，64 张的 EP 组整个放在 NVLink 域里，7.5 份都走每卡单向 900 GB/s 的 NVLink，是 400 Gb/s 网卡的 18 倍。**在 NVL72 上受益最大的是 EP，不是 TP**。两种机器上各走哪条链路，[第七章第 2 节](#2-哪种通信走哪条链路)有图。

### 6. MoE 的副本要一起走每一步

普通模型的副本各跑各的。MoE 不行：每个 MoE 层做 Dispatch 时，**所有卡都必须到场**，少一张，其他卡就一直等下去。于是没有请求的副本也要陪着跑，跑的是一个假的 **dummy batch**：

![两个 MoE 副本一起走每一步，没有请求也要跑 dummy batch](/img/in-post/multi-gpu-scaling-strategies-ep-dummy-batches.svg)

- **开始**：任何一个副本来了请求，`DPCoordinator` 就把其他副本都叫起来。
- **进行中**：每步开始前，各副本先对一下这一步各有多少 Token，好知道要收多大的数据。
- **停下**：每 16 步（`dp_sync_interval`）大家互问一次「还有谁没做完」，都做完了才一起停。所以图中 step 11 到 16 是白跑的。

由此带来两个后果：

- **负载不均影响更大**：每一步的时间由最忙的副本决定，某个副本在算长 prompt，其他副本的 decode 也要等它。
- **副本不能单独重启**：少了一张卡，就少了一部分 Expert。

### 7. 热门 Expert：多放几份

Router 不保证平均。某个 Expert 特别热门，它所在的卡就要多算，其他卡等着：

![EPLB 重排前后各卡收到的 Token 数（示意）](/img/in-post/multi-gpu-scaling-strategies-ep-eplb.svg)

vLLM 的办法叫 EPLB（Expert Parallelism Load Balancer），用 `--enable-eplb` 打开：

1. 记录最近 1000 步里每个 Expert 收到多少 Token；
2. 每隔 3000 步重新安排一次 Expert 放在哪张卡；
3. 用 `num_redundant_experts` 多留几个位置，让热门 Expert 同时放在几张卡上，分担它的 Token。

代价是多占一些显存，重排时还要搬权重。

训练时还有别的手段：用 Capacity Factor 给每个 Expert 设容量上限、超出的 Token 直接丢掉，或者加一项 load balancing loss 逼着 Router 平均分配。推理时不能丢 Token，丢了输出就变了。训练侧的做法见[《MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html#七负载均衡)。

## 六、CP (Context Parallelism)：长上下文按 token 切

### 1. 前面几种切法管不到的地方

一条 128K token 的 prompt，有两件事前面的切法帮不上忙：

- **读得慢**：TP 切的是每个 token 的计算，而且受限于一台机器 8 张卡。想再加卡一起读，就要把 token 分开。
- **KV 存重了**：DeepSeek 系列的 MLA（Multi-head Latent Attention）把 KV 压缩成了一份，不能按 Head 切。TP = 8 时，8 张卡各存一份一样的，等于浪费了 7 份。

### 2. 按 token 切以后缺什么

把一条序列切成几个 chunk，每张卡一个。每张卡就只算自己那些 token 的 Q、K、V，也可以只存自己那个 chunk 的 KV。MLP 一个 token 一个 token 地算，切开没有影响。麻烦在 Attention：后面的 token 要看前面所有 token 的 K、V，而它们在别的卡上。以 64000 个 token、4 张卡为例：

![序列切成 4 个 chunk 以后，每张卡的 Q 要看哪些卡上的 K、V](/img/in-post/multi-gpu-scaling-strategies-cp-blocks.svg)

补上橙色那几块，只有两条路：

- **搬 K、V**：把别的卡上的 K、V 拿过来，在本卡算完。可以一次 All-Gather，也可以沿着环一站一站传。
- **搬 Q 和结果**：K、V 留在原处，每张卡用同一个 Q 查自己那个 chunk，最后把各卡的部分结果合并。

两条路差多少，用 DeepSeek-V3 算一下。一条 128K 的 prompt，KV 一共 8.6 GiB，分到 8 张卡，decode 出一个 token：

| | 每张卡每层要收什么 | 每层 | 61 层合计 |
|---|---|---:|---:|
| 搬 K、V | 另外 7 张卡上的 KV | 约 126 MiB | 约 7.5 GiB |
| 搬 Q 和结果 | 这个 token 其余 Head 的 Q，约 126 KiB<br/>各卡的部分结果和 $$S_i$$，约 28 KiB | 约 154 KiB | 约 9.2 MiB |

Table: decode 一个 token，两条路各要传多少（DeepSeek-V3，8 张卡，BF16）

**说明**：

- **搬 K、V 的量随上下文增长**，每出一个 token 都要重来一次。机内 450 GB/s，7.5 GiB 要传约 18 ms。
- **搬 Q 和结果的量和上下文长度无关**。V3 有 128 个 Head，每个 Head 的 Q 是 576 个数，结果是 128 个数。每张卡只有其中 16 个 Head 的 Q，所以要先收齐。

所以 decode 适合搬 Q 和结果，这就是 DCP。prefill 正好反过来：Q 和 K、V 一样多，而且 K、V 反正要存下来，搬一次就够，适合搬 K、V，这就是 PCP。

### 3. PCP：几张卡分着读一条 prompt

PCP（Prefill Context Parallelism）把 prompt 的 token 分给 N 张卡，每张卡只算自己那些。

#### 3.1 一头一尾配对，工作量才平均

后面的 token 要看前面所有的 token，越靠后算得越多。以 16 个 token、2 张卡为例，token i（从 0 数）要看 i + 1 个 token。如果前半给 GPU 0、后半给 GPU 1：

- GPU 0：1 + 2 + … + 8 = 36 次；
- GPU 1：9 + 10 + … + 16 = 100 次。

所以 vLLM 切成 2N 个 chunk，第 j 个和倒数第 j 个配成一对，给同一张卡。2 张卡就是 4 个 chunk，第一个和最后一个给 GPU 0，中间两个给 GPU 1，两边都是 68 次：

![PCP 把一条 16 个 token 的 prompt 分给两张卡](/img/in-post/multi-gpu-scaling-strategies-pcp-two-cards.svg)

> [!NOTE] 为什么配对以后总是一样多
>
> chunk j（从 0 数）要看自己和前面的所有 chunk，工作量大致和 2j + 1 成正比。和它配对的是 chunk 2N − 1 − j，工作量是 2(2N − 1 − j) + 1。两个相加正好是 4N，和 j 无关，所以每张卡一样多。

#### 3.2 每一层先 All-Gather K、V

token 14 要看全部 15 个 token 的 KV，其中 8 个在对面卡上，所以每一层算 Attention 之前，两张卡先互相发一遍 K、V。

发完以后，两张卡都留下完整的 KV。之后生成新 token 时，任何一张卡都能算，decode 的请求也就平均分给两张卡。

#### 3.3 省时间，不省显存

每张卡都有完整的 KV，所以 PCP 缩短的是 prefill，显存一点没省。它还会增加卡数：TP = 4、PCP = 2 要 8 张卡。v0.35.0 里只支持 MLA 模型：

DeepSeek-V3.2 的权重约 671 GB，8 张 80 GB 的 H100 放不下，要用 8 张 H200（每张 141 GB）：

```bash title="用 PCP 加速长 prompt（8 张 H200）"
vllm serve deepseek-ai/DeepSeek-V3.2 --tensor-parallel-size 4 \
  --prefill-context-parallel-size 2 --enable-expert-parallel
```

### 4. DCP：几张卡分着存 KV

DCP（Decode Context Parallelism）把 KV 按 token 分到几张卡，不再各存一份。新 token 的 Q 先让每张卡都有一份，各自只查本卡的 KV，再把结果合起来。

#### 4.1 部分结果怎样合并

难点在 softmax。对一个新 token，Attention 的输出是各个 V 按 $$e^s$$ 加权平均，s 是 Q 和每个 K 的分数：

$$
o = \frac{\sum e^{s}\, V}{S}, \qquad S = \sum e^{s}
$$

分母 S 要加上**所有** token，每张卡却只看到一部分。第 i 张卡只能用自己那些 token 的和 $$S_i$$ 当分母，算出部分结果 $$o_i$$，分母偏小。

补救的办法是把 $$S_i$$ 也交出来：$$o_i$$ 乘回 $$S_i$$ 就是本卡的分子，各卡的分子相加，再除以总和 S：

$$
o = \sum_i \frac{S_i}{S}\, o_i, \qquad S = \sum_i S_i
$$

#### 4.2 例子：两张卡、4 个 token

![DCP 怎样合并两张卡的 Attention 输出](/img/in-post/multi-gpu-scaling-strategies-dcp-merge.svg)

1. **各算各的**。GPU 0 有 token 0 和 2：$$S_0$$ = 1 + 1 = 2，$$o_0$$ = (1 × 10 + 1 × 30) ÷ 2 = 20。GPU 1 有 token 1 和 3：$$S_1$$ = 3 + 3 = 6，$$o_1$$ = (3 × 20 + 3 × 40) ÷ 6 = 30。
2. **交换 $$S_i$$**，两张卡都知道了总数 S = 2 + 6 = 8。
3. **按占比缩放再相加**：20 × 2/8 = 5，30 × 6/8 = 22.5，加起来 27.5，和一张卡从头算完全一样。

> [!NOTE] 实际传的是和的对数
>
> 各个 $$e^s$$ 加起来可能很大，所以传的是它的对数（LSE，log-sum-exp）。同样的合并技巧在[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)的 FlashAttention 里也用到，那里合并的是一张卡上先后算的几块。

#### 4.3 能省多少，什么时候有用

**DCP 不增加卡数**，它复用 TP 的卡，只是不再存重复的 KV。DeepSeek-V3 每个 token 的 KV 约 68.6 KiB，一条 128K 的 prompt 有 8.6 GiB：

| | 每卡存多少 | 8 张卡一共存了几份 |
|---|---:|---:|
| TP = 8 | 8.6 GiB | 8 |
| TP = 8，DCP = 8 | 1.1 GiB | 1 |

Table: 一条 128K 的 prompt，DeepSeek-V3 的 KV 怎样存

按 Head 切 KV 的模型，要 TP 大于 KV Head 数才有重复可省。Llama-3-70B 有 8 个 KV Head，TP = 8 时正好每卡一个，用不上 DCP；Qwen3-235B 只有 4 个，TP = 8 时存了两份，可以加 `--decode-context-parallel-size 2`。

### 5. 和 Ring Attention 有什么不同

说到 Context Parallelism，常见的例子是 Ring Attention。它也把序列切成 chunk 分到几张卡，但不 All-Gather KV，而是让 KV 在卡之间转圈。

每张卡先用自己的 Q 算本地这个 chunk 的 KV，然后把 KV 交给下一张卡，再算刚收到的那个。4 张卡走 4 步，每个 Q 就见过了全部 KV，每一步的部分结果用[第 4 节](#4-dcp几张卡分着存-kv)的办法合并。

| | Ring Attention | vLLM 的 PCP | vLLM 的 DCP |
|---|---|---|---|
| 每张卡存的 KV | 一个 chunk | 完整的一份 | 一部分 token |
| 传的是什么 | KV，走 N − 1 站 | KV，一次 All-Gather | 部分结果和它的 LSE |
| 主要用在 | 训练超长序列 | prefill | decode |

Table: 三种 Context Parallelism 的做法对照

vLLM v0.35.0 没有用 Ring Attention。decode 时每步只有一个新 token 的 Q，传部分结果比传 KV 小得多。环上每一步的数值怎样变化、为什么要首尾配对，《并行策略全景》里有[逐步演示](/parallelism-strategies-which-state-to-shard.html#2-ring-attentionkv-沿环流动)。

## 七、组合起来：rank 怎样排，通信走哪条链路

### 1. rank 的排布

几种切法可以叠加，总卡数是它们的乘积：DP × PP × PCP × TP。EP 和 DCP 不占额外的卡。vLLM 就按这个顺序排布 rank，TP 在最内层，DP 在最外层，像多维数组按行存放一样算出每张卡的 rank：

$$
\text{rank} = ((dp \times PP + pp) \times PCP + pcp) \times TP + tp
$$

小写是这张卡在各个维度上的 rank。只有 tp 不同的卡，rank 一定相邻，所以同一个 TP 组会落在同一台机器里。用 TP = 2、PP = 2、DP = 2 走一遍，例如 dp = 1、pp = 0、tp = 1 的卡是 (1 × 2 + 0) × 2 + 1 = 5：

![TP=2 × PP=2 × DP=2 在两台 4 卡机器上的 rank 布局](/img/in-post/multi-gpu-scaling-strategies-tp-pp-dp-rank-layout.svg)

| 组 | 成员 | 传什么 | 多久一次 |
|---|---|---|---|
| TP | [0,1] [2,3] [4,5] [6,7] | 部分和的 All-Reduce | 每层 2 次 |
| PP | [0,2] [1,3] [4,6] [5,7] | `hidden_states` 的 send/recv | 每个 microbatch 1 次 |
| DP | [0,4] [1,5] [2,6] [3,7] | 普通模型不传 | — |
| EP（打开时） | [0,1,4,5] [2,3,6,7] | Token 和 Expert 的输出 | 每个 MoE 层 2 次 |

Table: 8 张卡上的各个通信组

EP 组跨过了两个副本，但不跨 PP Stage：同一层的 Expert 只会在负责这一层的卡上。这张图里 EP 组跨了机器，每个 MoE 层都要走网卡，这是大型 MoE 部署时最重的一项通信。

### 2. 哪种通信走哪条链路

```mermaid
%% 图：推理循环中的数据流向：CPU 与 GPU 之间是 PCIe，机内 GPU 之间是 NVLink / NVSwitch，跨节点经 NIC
graph TB
    CPU["<b>CPU / Host Memory</b><br/>• Tokenizer<br/>• Scheduler<br/>• Block Table<br/>• Sampling Results"]
    CPU -->|"PCIe：input_ids, positions"| G0
    G0 -->|"PCIe：sampled token ids"| CPU
    G0["<b>GPU 0 (HBM)</b><br/>• Model Weights（分片）<br/>• hidden_states<br/>• KV cache block<br/>• logits"]
    G1["<b>GPU 1 (HBM)</b><br/>• Model Weights（分片）<br/>• hidden_states<br/>• KV cache block<br/>• logits"]
    G0 <-->|"NVLink / NVSwitch：<br/>All-Reduce · All-Gather · Reduce-Scatter"| G1
    G0 -. "PCIe / GPUDirect RDMA" .-> N0["NIC"]
    N0 -. "InfiniBand / RoCE：<br/>PP 的 hidden_states、EP 的 Token" .-> N1["NIC"]
    N1 -. "PCIe / GPUDirect RDMA" .-> G2["Remote GPU"]
```

| 链路 | 单向带宽 | 适合放什么 |
|---|---:|---|
| 机内 NVLink / NVSwitch（H100） | 每卡 450 GB/s | TP，8 张卡以内的 EP |
| NVL72 机柜内的 NVLink / NVSwitch | 每卡 900 GB/s | TP，72 张卡以内的 EP，同一机柜里的 PP |
| 机内 PCIe 5.0 x16 | 64 GB/s | 每步的输入和结果，量很小 |
| 跨节点 400 Gb/s 网卡（InfiniBand 或 RoCE） | 每卡 50 GB/s | PP，跨机的 EP |

Table: 几种链路的带宽与用途

同样的并行配置，放在不同的机器上，走的链路也不同。以 DP = 16 × TP = 4、打开 EP 的 64 张卡为例，看 GPU 0 要和谁通信：

![DP 16 × TP 4、打开 EP：64 张卡放在 8 台 8 卡机器和一个 NVL72 机柜上，GPU 0 和其他卡各走哪条链路](/img/in-post/multi-gpu-scaling-strategies-nvlink-domain.svg)

**说明**：

- **TP 没有变化**：两边都在一台机器里，走 NVLink。
- **EP 变化最大**：左边的 63 个对端里有 56 个要走网卡，右边一个都没有。
- **每台主机只有 4 张卡**，所以右边的 EP 组跨了 16 台主机。启动时仍要按多机来配，只是数据不经过网卡。

跨机时要确认网卡能直接读写显存（GPUDirect RDMA），否则数据要绕到内存里再走一遍。

不是每一种都值得优化：

- **最值得看的是 TP 的 All-Reduce，以及 EP 的 Dispatch 和 Combine**。它们每层都有，后面的计算要等它们做完。
- **PP 的 P2P send** 次数少，主要影响流水线气泡。
- **PCIe 上的 `input_ids` 和采样结果**每步只有 KB 级，不是瓶颈。PCIe 上量大的有两种：启动时加载权重，只有一次；把 KV cache 存到内存再取回，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

### 3. 一步怎样发下去、收回来

一步的输入和结果不走 GPU 之间的通信。`SchedulerOutput` 写进 CPU 上的一块共享内存，同一个副本的所有 worker 读到同一份；算完只有 `output_rank` 交结果，它是最后一个 Stage 的第一张卡。过程见[《vLLM 整体架构》](/vllm-architecture-overview.html#2-两道边界上传什么)。

多卡时要留意两点：

- **PP 的 `hidden_states` 不经过这个队列**：后面的 Stage 先用 `irecv_tensor_dict()` 从上一个 Stage 的卡上收，再开始算；前面的 Stage 算完用 `isend_tensor_dict()` 发出去，不等对方收完。它们手里只有 `hidden_states`，没有 token，所以不回结果。
- **每个副本都有自己的一套**：一个 EngineCore 加 TP × PP 个 worker。上面 8 张卡的例子里，两台机器各有一套。

和单卡相比，多卡部署多出来的就是下面这些对象。它们活多久、谁能看见，决定了通信发生在哪里：

| 对象 | 在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|
| 权重分片、Expert 分片 | 每张卡的显存 | 整个实例 | 只有本卡 |
| 通信组（communicator） | 每个 worker 进程各有一份句柄 | 整个实例 | 组内的 rank |
| KV cache 分片 | 每张卡的显存 | 请求活着期间 | 只有本卡 |
| 层内的部分和 | 显存 | 一次 All-Reduce | TP 组，合并后每张卡都有完整结果 |
| Stage 边界的 `hidden_states` | 显存 | 一次 P2P send | 相邻的两个 Stage |
| 路由结果 | 显存 | 一个 MoE 层 | EP 组 |
| `SchedulerOutput` | 共享内存 | 一步 | 本副本的全部 worker |

Table: 多卡部署里的几个对象

前两行在启动时就定下来了，所以**改 TP、PP、DP 的大小都要重启**。单卡上的其他对象见[总结篇的对象总表](/deep-dive-into-vllm-series-recap-and-self-test.html#2-全系列的对象总表谁创建活在哪一侧活多久谁能看见)。

### 4. 通信的时候算点别的

#### 4.1 把一个 batch 拆成两半，交替着来

一层算完才能通信，通信完才能接着算。同一批数据上，这两件事有先后，每层的时间就是「计算 + 通信」。

训练里有现成的空档。反向传播算完第 80 层的权重梯度，接着算第 79 层，而第 79 层用不到这份权重梯度，所以可以一边归约它，一边往下算，DDP 就是这样做的。FSDP 同理：算这一层时，提前去取下一层的权重。推理的 TP 没有这种空档，下一步计算要用的正是这次通信的结果。

要重叠，就得有另一份不相干的数据可以算。vLLM 的办法是把一个 batch 拆成 A、B 两半，A 半在通信时，GPU 正好算 B 半。这叫 DBO（Dual Batch Overlap）：

![不重叠与 DBO 的时间对照：一个 batch 拆成两半，互相填空](/img/in-post/multi-gpu-scaling-strategies-dbo-two-halves.svg)

图里假设每层计算 2 格、通信 1 格，一共 3 层：

- **不重叠**：3 × (2 + 1) = 9 格。
- **DBO**：计算一直不停，3 × 2 = 6 格；只有最后半个 batch 的通信露在外面，0.5 格，合计 6.5 格。

通信时间没有变短，只是藏到了计算后面。

#### 4.2 什么时候打开

DBO 用 `--enable-dbo` 打开，默认关闭。藏的是哪一种通信，由 `dbo_schedule` 决定，不设时自动选：

| 部署方式 | 默认的 `dbo_schedule` | 藏的是什么 |
|---|---|---|
| 只有 TP，没有开 EP，DP = 1 | `all-reduce-overlap` | TP 的 All-Reduce |
| 其他情况，典型的是开了 EP 的 MoE | `dispatch-combine-overlap` | EP 的 Dispatch 和 Combine |

Table: DBO 重叠哪一种通信（v0.35.0）

它不是什么时候都划算。拆开以后每半的 token 更少，矩阵乘的效率会下降，所以 vLLM 设了门槛：decode 至少 32 个 token、prefill 至少 512 个 token 才拆。通信占比高的场景收益最大，典型的就是跨机的 MoE。

> [!NOTE] 不拆 batch 的两种重叠办法
>
> - **分块流水**：把 MoE 层的 Token 分成几个 chunk，chunk 0 在算 Expert 时，chunk 1 正在 Dispatch。时间从三段相加，降到接近通信和计算中较长的那个，见[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#5-分块流水把-all-to-all-藏进专家计算)。
> - **拆开 All-Reduce**：先做 Reduce-Scatter，每张卡先拿到自己那一段的完整结果；矩阵乘算完一段就能先发一段，不用等全部算完。
>
> 无论哪一种，要让两件事真的同时发生，都要把通信放到另一条 CUDA stream 上，并避开各种隐式的等待，见[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)。

### 5. 觉得通信慢，按什么顺序查

1. **看卡是怎么连的**：`nvidia-smi topo -m`。TP 的卡之间应该显示 `NV` 开头，表示 NVLink；如果是 `SYS`，说明要绕过两颗 CPU。
2. **看通信库选了什么**：启动时加 `NCCL_DEBUG=INFO`，日志里能看到用了哪块网卡，有没有退回到普通的 TCP。
3. **单独测通信**：用 nccl-tests 的 `all_reduce_perf` 跑一遍。这里就慢，是硬件或网络的问题；这里正常，再回头看 vLLM：每步通信次数是不是太多，有没有隐式的同步，各卡的负载是否均衡。
4. **对照现象**：

| 现象 | 先怀疑什么 |
|---|---|
| 单个请求慢，并发上来反而还好 | 每次 All-Reduce 太小，时间花在启动和等待上；考虑减小 TP |
| 只有跨机的配置慢 | 网卡没选对，或者 GPUDirect RDMA 没生效；检查 TP 是否跨了机器 |
| MoE 的步时间忽长忽短 | 某个副本在算长 prompt，或者有热门 Expert |
| PP 时 GPU 利用率上不去 | 并发不够，凑不满几个 microbatch |

Table: 应用侧常见的通信现象

最常要手动设的是选网卡的环境变量：`NCCL_IB_HCA` 指定传数据的网卡，`NCCL_SOCKET_IFNAME` 指定建立连接用的网口。用 RoCE 时还要看 `NCCL_IB_GID_INDEX`。`NCCL_ALGO`、`NCCL_PROTO` 用来做对照实验，不要在线上固定。日志怎样读、其余参数怎样调，见[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#1-该动少动几乎不动)。

### 6. 怎样选组合

| 情况 | 用什么 |
|---|---|
| 一张卡装得下，也够快 | 只用 DP，一卡一个副本 |
| 一张卡装不下，或者单个请求不够快 | 机内 TP，取装得下、够快的最小值 |
| 一台机器装不下 | 8 卡机器：TP = 8，再加 PP<br/>NVL72：先在机柜内把 TP 开到装得下，出机柜才加 PP |
| 大型 MoE | 很多个副本，打开 EP；有 NVL72 时，EP 组不出机柜 |
| MoE 的长上下文 | 加 DCP 省 KV，加 PCP 缩短 prefill |
| 以上都定了，还要更多吞吐 | 整套复制几份 |

Table: 按情况选择并行方式

### 7. 和训练时有什么不同

这五种策略训练也用，但显存里装的东西不一样。同样是 Llama-3-70B：

| 显存里放什么 | 训练（Adam，混合精度） | 推理（bf16） |
|---|---|---|
| 权重 | fp32，每个参数 4 字节 | bf16，每个参数 2 字节 |
| 梯度 | 4 字节 | 没有 |
| 优化器状态 | m、v 各 4 字节 | 没有 |
| **固定的部分合计** | 每个参数 16 字节，约 **1130 GB** | 每个参数 2 字节，约 **141 GB** |
| 随负载增长的部分 | 为反向传播保存的激活，随 batch 和序列长度增长 | KV，随并发请求数和上下文长度增长 |

Table: 训练和推理的显存构成（Llama-3-70B）

8 张 H100 一共 640 GB，推理放得下，训练连固定的部分都放不下。所以训练还有专门切权重、梯度和优化器状态的 ZeRO（Zero Redundancy Optimizer）和 FSDP（Fully Sharded Data Parallel）。推理没有梯度和优化器状态，用不上它们。

同一种切法，两边在意的东西也不同：

| 策略 | 训练 | 推理 | 为什么不同 |
|---|---|---|---|
| DP | 每个 step 归约一次梯度 | 副本之间不通信，只由调度器分发请求 | 推理没有梯度 |
| ZeRO / FSDP | 切优化器状态、梯度、参数 | 没有；权重放不下就用 TP、PP | 要切的状态多半不存在 |
| TP | 切权重和层内激活<br/>每层前向 2 次、反向 2 次 All-Reduce | 切权重和 KV<br/>每层 2 次 All-Reduce | 训练一次传得多，看**带宽**<br/>decode 一次只有几百 KiB，但每出一个 token 都要走完所有层，看**延迟** |
| PP | 气泡用 micro-batch 填<br/>边界传激活和梯度 | 气泡用并发请求填<br/>边界只传激活 | micro-batch 数由配置定<br/>并发请求数由线上流量定，长短不一，更难填满 |
| CP | 切激活，前向、反向都要传 K、V | 切长 prompt 的 prefill，或 decode 时的 KV | decode 每步只算一个新 token，要切的是 KV |
| EP | 前向、反向各有 Dispatch 和 Combine | 只有前向的 Dispatch 和 Combine | 推理没有反向；批次小，更在意 All-to-All 的延迟 |

Table: 同一种并行策略，训练和推理的差别

训练一侧的推导见[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#2-并行是状态的放置方案)。

## 八、本文小结

- **DP** 复制整份模型，加吞吐，不加单个请求的速度。请求按负载分发，各副本的前缀缓存互不可见。
- **TP** 把每一层切开：一对 Linear 先 Column Parallel、再 Row Parallel，中间的 softmax 和 SiLU 留在本卡算。单个请求变快，KV 也按 Head 切开。代价是每层两次 All-Reduce，都要等，所以留在一个 NVLink 域里：8 卡机器是一台机器，NVL72 是一个机柜。
- **PP** 按层分成 Stage，只在 Stage 边界传 `hidden_states`，适合跨机器。单个请求不会变快，要靠足够的并发填满各个 Stage，最慢的 Stage 决定多久出来一个 microbatch。
- **EP** 把完整的 Expert 分到所有副本的卡上。MoE 已经省了计算，EP 分担的是权重的存放和读取，计算总量不变。默认用 All-Gather 加 Reduce-Scatter，卡多了改成 All-to-All；副本里还有 TP 时，先各分一份 Token 再交换；所有副本必须一起走每一步。
- **CP** 按 token 切。PCP 搬 K、V，让几张卡分着读 prompt，省时间；DCP 搬 Q 和部分结果，让几张卡分着存 KV，省显存。
- **放到机器上时**，通信最频繁的 TP 组放在相邻的卡上，PP 可以跨机器。通信太慢时，先查链路，再考虑把一个 batch 拆成两半来重叠（DBO）。

## 九、自测

1. Llama-3-70B 用 8 张 H100，TP = 8 和 PP = 8 每卡各有多少权重？单个请求 decode 一个 token，读权重的时间下限各是多少？

   <details markdown="1"><summary>答案</summary>

 权重都是每卡 17.6 GB。TP = 8 时 8 张卡同时读，约 5.3 ms；PP = 8 时一个 Stage 接一个 Stage，8 × 5.3 ≈ 42 ms。PP 省的是通信：每步只在 Stage 之间传 7 次 `hidden_states`，而 TP 要做 160 次 All-Reduce。

   </details>

2. DP = 2 × TP = 4 和 TP = 8 都用 8 张卡。为什么前者能同时放的请求更少？同一段 system prompt 会算几遍？

   <details markdown="1"><summary>答案</summary>

 权重存了两份，每卡 35.3 GB，留给 KV 的只有约 34 GiB，两个副本合起来约 370 个请求，TP = 8 是约 550 个。两个副本的前缀缓存互不可见，请求分到两边时 system prompt 会各算一遍。

   </details>

3. 一个 MoE 模型用 DP = 4、TP = 2，打开了 EP，每层 128 个 Expert。每张卡放几个 Expert？这时只有副本 0 有请求，其他三个副本在做什么？

   <details markdown="1"><summary>答案</summary>

 Expert 分到 4 × 2 = 8 张卡，每卡 16 个。其他三个副本在跑 dummy batch：副本 0 的 token 要用到它们卡上的 Expert，每一层的收发都要所有卡到场。要等到下一次同步，大家都没有请求了，才一起停。

   </details>

4. 把本文第五章的例子改一下：t1 选的是 E1 和 E2，其他不变。用 All-to-All 一共要跨卡发几份？默认的 All-Gather 呢？

   <details markdown="1"><summary>答案</summary>

 All-to-All 是 3 份：t0 → GPU 1，t1 → GPU 1，t3 → GPU 0。All-Gather 仍然是 4 份，每个 Token 都发给另一张卡，和选了哪些 Expert 无关。

   </details>

5. DCP = 2 时，GPU 0 的 $$e^s$$ 之和是 3，部分结果是 10；GPU 1 的和是 1，部分结果是 50。合并后是多少？如果直接取平均会错在哪里？

   <details markdown="1"><summary>答案</summary>

 总和是 4，10 × 3/4 + 50 × 1/4 = 7.5 + 12.5 = 20。直接平均得到 30，等于假设两张卡上的 token 同样重要；实际上 GPU 0 的 token 占了 3/4 的权重。

   </details>

[^q0]: 装得下、只是不够快，就用 DP 复制整份模型，各副本服务不同的请求。装不下就切：TP 把每一层切开，权重和 KV Head 都按卡分；PP 按层分成 Stage，每个 Stage 存自己那些层的权重和 KV；EP 把 MoE 的 Expert 分到各卡，每张卡只存、只读自己那几个；CP 按 token 切，PCP 分担 prompt 的计算，DCP 分担 KV 的存储。详见[第二](#二dp-data-parallelism复制整份模型)至[第六章](#六cp-context-parallelism长上下文按-token-切)。
[^q1]: DP：权重存几份，前缀缓存不共享。TP：每层两次 All-Reduce，下一层要等它做完，Llama-3-70B 每步 160 次。PP：单个请求不会变快，并发不够时有空闲。EP：每个 MoE 层都要跨卡交换 Token，所有副本必须一起走每一步，热门 Expert 会拖慢所有卡。CP：PCP 每层要 All-Gather KV，而且不省显存；DCP 每层要合并部分结果。详见[第二](#二dp-data-parallelism复制整份模型)至[第六章](#六cp-context-parallelism长上下文按-token-切)。
[^q2]: 总卡数是 DP × PP × PCP × TP，TP 在最内层，所以同一个 TP 组的 rank 相邻，走机内 NVLink（H100 每卡单向 450 GB/s）。PP 每个 microbatch 只传一次 `hidden_states`，可以跨机器走网卡（400 Gb/s 约合单向 50 GB/s）。EP 组跨过所有副本，卡多时也要走网卡；在 NVL72 上，一个机柜的 72 张卡都走 NVLink。详见[第七章](#七组合起来rank-怎样排通信走哪条链路)。
