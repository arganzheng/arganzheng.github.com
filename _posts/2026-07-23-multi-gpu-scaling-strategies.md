---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（09）：Multi-GPU：一张卡不够时如何扩展？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-25
---

> **更新 @2026-12-25**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0（2026-12-07）发布于本文日期之后。

> **版本说明**：实现以 vLLM v0.35.0（tag `4cc0dd4`）为准。文中的耗时是按显存带宽和链路带宽算出的下限，不是实测。

前面几篇讲的都是一个引擎怎样跑得好。这一篇讲一张卡不够用的时候。Llama-3-70B 的权重有 141 GB，一张 80 GB 的 H100 放不下；就算放得下，几百个用户同时来，一张卡也算不过来。

多加几张卡，就要决定每张卡放什么、算什么。切法一旦定了，卡与卡之间要传什么、传多少次，也就定了。

> **一张卡装不下、或者不够快时，模型和 KV 怎样分到多张卡上？[^q0] 每种分法要付出什么代价？[^q1] 几种分法叠在一起时，卡怎样编号，通信走哪条链路？[^q2]**

## 一、总览：先看缺什么，再决定怎么切

### 1. 本篇的主线：复制一份，还是切开一份

加卡只有两种用法：把整个模型复制几份，各自服务不同的请求；或者把一份模型切开，几张卡合起来算同一个请求。前者要更多吞吐，后者解决装不下。切开的方法有四种，对应四种「太大」。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：装得下就复制，装不下就切，最后把几种方法叠起来放到机器上
flowchart TB
    Q{"一份模型<br/>装得下吗？"}
    DP["<b>DP：复制整份模型（第二章）</b><br/>• 每个副本服务不同的请求<br/>• 加副本就加吞吐"]
    CUT["<b>切开一份模型（第三到六章）</b><br/>• TP：每一层都切（第三章）<br/>◦ 每层要合并两次<br/>• PP：按层分段（第四章）<br/>◦ 只在段与段之间传一次<br/>• EP：专家分到各卡（第五章）<br/>◦ token 要去找专家<br/>• CP：长上下文按 token 切（第六章）<br/>◦ 分担读 prompt，或者分担存 KV"]
    MIX["<b>叠起来放到机器上（第七章）</b><br/>• 卡怎样编号<br/>• 哪种通信走哪条链路<br/>• 通信太慢时怎么办"]
    Q -- "装得下，但不够快" --> DP
    Q -- "装不下" --> CUT
    CUT -- "几张卡组成一个副本" --> DP
    DP -- "副本数 × 每个副本的卡数" --> MIX
    CUT --> MIX
    classDef q fill:#f5f5f5,stroke:#616161
    classDef dp fill:#eff9f4,stroke:#4b9477
    classDef cut fill:#eef5ff,stroke:#5880b4
    classDef mix fill:#fff8e1,stroke:#b8860b
    class Q q
    class DP dp
    class CUT cut
    class MIX mix
```

**说明**：

- **复制整份模型**（[第二章](#二dp复制整份模型)）：DP（Data Parallelism，数据并行）。最简单，也是理解其他几种的起点。
- **切开一份模型**：TP（Tensor Parallelism，张量并行，[第三章](#三tp每一层都切开)）、PP（Pipeline Parallelism，流水线并行，[第四章](#四pp按层分段)）、EP（Expert Parallelism，专家并行，[第五章](#五ep把专家分到各张卡)）、CP（Context Parallelism，上下文并行，[第六章](#六cp长上下文按-token-切)）。它们可以同时用。
- **叠起来放到机器上**（[第七章](#七组合起来卡怎样编号通信走哪条路)）：同一台机器里的链路比跨机器快一个数量级，所以通信最频繁的卡要放在一起。

### 2. 同样 8 张卡，三种用法差多少

先看一笔具体的账：8 张 H100，跑 Llama-3-70B，每个请求 2050 个输入 token、300 个输出 token，整个请求的 KV 约 734 MiB。

![同样 8 张卡的三种切法：每张卡放什么，能放多少请求](/img/in-post/multi-gpu-scaling-strategies-eight-cards.svg)

- **TP = 8**：每张卡放每一层的 1/8，权重 17.6 GB，剩下约 50 GiB 放 KV。
- **PP = 2 × TP = 4**：前 4 张卡放前 40 层，后 4 张放后 40 层。每张卡的权重一样多，能放的请求也一样多。
- **DP = 2 × TP = 4**：两个副本各放一份完整的模型。权重存了两份，留给 KV 的就少了，合起来只能放约 370 个请求。

显存差多少一眼就能看出来，速度和通信的差别要看后面几章。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | DP | 请求发给哪个副本<br/>前缀缓存为什么不共享<br/>DP2×TP4 和 TP8 怎么选 |
| 三 | TP | 两张卡合算一个小矩阵<br/>每层合并两次<br/>每步传多少，由谁来传 |
| 四 | PP | 层和 KV 怎样分段<br/>几批请求同时在路上<br/>单个请求为什么不会变快 |
| 五 | EP | 收齐与按需发送<br/>副本为什么要一起走<br/>热门专家怎样处理 |
| 六 | CP | PCP 分担读 prompt<br/>DCP 分担存 KV<br/>和 Ring Attention 的区别 |
| 七 | 组合 | 卡的编号<br/>通信走哪条链路<br/>通信与计算重叠<br/>慢了怎么查 |
| 八 | 本文小结 | 六条要点 |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、DP：复制整份模型

### 1. 每个副本各算各的

DP 把整个引擎复制几份。每个副本有自己的调度器、自己的 KV 池和自己的卡，互相不知道对方在算什么。

```mermaid
%% 图：DP：每个副本持有完整模型，各自处理不同的请求
graph LR
    R["<b>API Server</b><br/>• 收下所有请求<br/>• 给每个请求选一个副本"] --> G0["<b>副本 0</b><br/>• 完整的模型<br/>• 自己的调度器和 KV 池"]
    R --> G1["<b>副本 1</b><br/>• 完整的模型<br/>• 自己的调度器和 KV 池"]
```

启动时加一个参数，下面这条命令用 8 张卡起 2 个副本，每个副本 4 张：

```bash title="启动 2 个副本，每个副本 4 张卡"
vllm serve meta-llama/Meta-Llama-3-70B-Instruct \
  --data-parallel-size 2 --tensor-parallel-size 4
```

副本之间不传激活，也不用等对方，所以吞吐基本随副本数增长。单个请求不会变快：它只在一个副本里跑。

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
| 每层合并要等几张卡 | 4 张 | 8 张 |
| 前缀缓存 | 两份，互不可见 | 一份 |
| 坏一张卡 | 另一个副本还能服务 | 整个服务停 |

Table: 8 张 H100 跑 Llama-3-70B 的两种用法

decode 一步至少要把本卡的权重读一遍，H100 的显存带宽是 3.35 TB/s，35.3 GB 要 10.5 ms，17.6 GB 要 5.3 ms。

70B 这样的大模型，单卡放不下，也常常缺 KV 空间，优先用 TP = 8。8B 这样的小模型一张卡就够快，切开只会多出通信，优先多开副本。

> [!NOTE] MoE 模型的副本不是各跑各的
>
> 上面说的是普通模型。MoE 模型的专家可以分散在所有副本的卡上，这时各副本必须一起走每一步，见[第五章第 5 节](#5-moe-的副本要一起走每一步)。

## 三、TP：每一层都切开

### 1. 几张卡合算一个请求

DP 是每张卡处理不同的请求，TP 是几张卡一起算同一个请求：

![DP 与 TP 的请求路径对照](/img/in-post/multi-gpu-scaling-strategies-dp-vs-tp-request-path.svg)

每张卡只放每一层的一部分权重，读得少、算得少，所以单个请求变快了。代价是每一层都要把各卡的结果合起来。

### 2. 两张卡算一个小矩阵

一层里的计算主要是矩阵乘法，而且成对出现：先乘一个 $$W_1$$，再乘一个 $$W_2$$。下面用很小的矩阵算一遍，蓝色归 GPU 0，绿色归 GPU 1：

![两张卡合算一个小矩阵：W₁ 按列切，W₂ 按行切](/img/in-post/multi-gpu-scaling-strategies-tp-two-cards.svg)

1. **$$W_1$$ 按列切**。每张卡用完整的 X 乘自己那两列，得到 Y 的一半：GPU 0 得到 [1, 2]，GPU 1 得到 [4, 3]。
2. **$$W_2$$ 按行切**。Y 的前两个数只和 $$W_2$$ 的前两行相乘，这两行正好在 GPU 0 上，所以 **Y 不用传**。
3. **最后相加**。两张卡得到的 [1, 2] 和 [10, 4] 都不是答案，只是答案的一部分，叫**部分和**。加起来的 [11, 6] 才和一张卡算的一样。

写成式子就是把一次矩阵乘拆成两段再相加：

$$
Z = [Y_0 \mid Y_1]\begin{bmatrix} W_{2,0} \\ W_{2,1} \end{bmatrix} = Y_0 W_{2,0} + Y_1 W_{2,1}
$$

「每张卡出一份，加起来，再让每张卡都拿到结果」这个动作叫 **all-reduce**。按列切叫 Column Parallel，按行切叫 Row Parallel；两者配成一对，中间就省掉了一次通信。

### 3. 放进一层 Transformer

一层里有两对这样的乘法，注意力一对，前馈一对：

![Llama-3-70B 的一层在 TP = 8 下怎样算](/img/in-post/multi-gpu-scaling-strategies-tp-transformer-layer.svg)

- **注意力**：Q、K、V 按列切，正好是按头切。64 个头分到 8 张卡，每卡 8 个；KV 只有 8 个头，每卡 1 个。所以 **KV 也跟着切成了 8 份**，每张卡算自己的头时只读自己的 KV。
- **前馈**：中间的 28672 维切成 8 份，每卡 3584 维，激活函数各算各的。
- **合并**：O 和 Down 按行切，算出来的都是部分和，各做一次 all-reduce。

每层 2 次，80 层就是 **160 次 all-reduce**，每生成一个 token 都要走一遍。

### 4. 每步要传多少

一次 all-reduce 的数据是「token 数 × 8192 个数 × 2 字节」，一个 token 就是 16 KiB：

| 这一步在算什么 | 一次 all-reduce | 每步 160 次合计 |
|---|---:|---:|
| 1 个请求 decode | 16 KiB | 2.5 MiB |
| 64 个请求 decode | 1 MiB | 160 MiB |
| 256 个请求 decode | 4 MiB | 640 MiB |
| 2050 个 token 的 prefill | 32 MiB | 约 5 GiB |

Table: Llama-3-70B 每步 all-reduce 的数据量（BF16）

这是要合并的数据量，链路上实际传的要多一些。常用的做法分两个阶段：先让每张卡负责加好其中一段，再把各段互相取回来。下面把它缩小成 4 张卡、每卡 4 个数：

{% include anim.html name="multi-gpu-scaling-strategies-two-stage-allreduce-steps" title="两阶段 all-reduce 的逐步演示（缩小为 TP = 4、每卡 4 段、每段 1 个数）" %}

N 张卡时，每张卡两个阶段各要从别人那里读 $$\frac{N-1}{N}$$ 份，合计 $$2\frac{N-1}{N}$$ 份，TP = 8 时是 1.75 份。

### 5. vLLM 用谁来做 all-reduce

小数据和大数据的瓶颈不一样。16 KiB 在 NVLink 上不到 0.1 µs 就传完了，时间全花在启动和互相等待上；32 MiB 才真正受带宽限制。所以 vLLM 准备了几种实现，每次按大小挑一个。H100、TP = 8 时：

| 一次的大小 | 相当于 | 谁来做 | 怎么做 |
|---|---|---|---|
| 小于 256 KiB | 不到 16 个 token | `CustomAllreduce` | 各卡直接读对方的显存，省掉通用库的准备工作 |
| 256 KiB 到 64 MiB | 16 到 4096 个 token | PyTorch 的对称内存 | 让 NVSwitch 在交换机里做加法 |
| 大于 64 MiB | 更大的 prefill | NCCL | 英伟达的通用通信库，自己选走法 |

Table: H100、TP = 8 时按大小选择 all-reduce 实现（v0.35.0 默认配置）

平时不用管这个选择。分界会随显卡和卡数变化，例如 TP = 4 时 `CustomAllreduce` 能管到 32 MiB。它们各自怎样实现、怎样换成别的，见[《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html)和[《通信算子》](/communication-operators-all-reduce-and-overlap.html)。

### 6. 为什么 TP 要留在一台机器里

all-reduce 做完之前，下一层不能开始算，所以它的时间会直接加到每一步上。256 个请求同时 decode 时，只算传输：

| 走哪里 | 每张卡的单向带宽 | 一次 4 MiB | 每步 160 次 |
|---|---:|---:|---:|
| 机内 NVLink | 450 GB/s | 16 µs | 2.6 ms |
| 跨机 400 Gb/s 网卡（IB 或 RoCE） | 50 GB/s | 147 µs | 23.5 ms |

Table: 同一次 all-reduce 走机内和跨机的传输时间下限（TP = 8 的数据量）

这一步的计算下限是 12.6 ms。走机内，通信是计算的一小部分；走跨机，通信比计算还长。小数据也躲不过去：每次跨机至少要多等几微秒到几十微秒，160 次加起来就是几毫秒。

> [!NOTE] Java 经验参照：热循环里的屏障
>
> 每层两次 all-reduce，就像在一个 80 次的循环里，每次迭代都过两道 `CyclicBarrier`。不同的是，这里的屏障同步的是数据：不加起来，后面就算不对，所以不能靠「缩小临界区」去掉。能做的只有减少次数（换成 PP），或者在等的时候算别的（[第七章第 4 节](#4-通信的时候算点别的)）。

## 四、PP：按层分段

### 1. 每段放一些层，KV 也留在那一段

PP 不切开单独的一层，而是把 80 层分成几段，每段放在一张（或一组）卡上。一段算完，把激活交给下一段：

```mermaid
%% 图：PP = 4：80 层分成四段，激活从前往后传，最后一段算出 token
graph LR
    A["<b>第 0 段</b><br/>第 0–19 层"] -->|"激活"| B["<b>第 1 段</b><br/>第 20–39 层"]
    B -->|"激活"| C["<b>第 2 段</b><br/>第 40–59 层"]
    C -->|"激活"| D["<b>第 3 段</b><br/>第 60–79 层<br/>算出新 token"]
    D -.->|"新 token，下一步的输入"| A
```

每段只写自己那些层的 KV，也只有自己会读，所以 **KV 从来不用在段之间传**：

![PP = 4 时权重和 KV 块怎样分到四段](/img/in-post/multi-gpu-scaling-strategies-pp-kv-by-stage.svg)

KV 的管理没有因此变复杂。整个引擎只有一个调度器，R0 用块 3 和 7，四段就都用自己显存里的块 3 和 7；请求结束时，调度器收回一次编号，四段就都空出来了。

默认按层数平均分。除不尽时，多出来的层放在中间几段，因为头尾两段还要放词表：61 层分 4 段是 15、15、16、15。想自己定，可以用环境变量 `VLLM_PP_LAYER_PARTITION="15,15,16,15"`。

### 2. 几批请求同时在路上

只有一批请求时，它走到哪一段，哪一段在干活，其他三段都空着。所以 vLLM 会同时放 4 批出去，也就是有几段就放几批：

![PP 的在途批次：只有一批时三段空闲，四批错开后全部填满](/img/in-post/multi-gpu-scaling-strategies-pp-batches-in-flight.svg)

- **刚开始有空格**：后面的段要等前面传过来。请求断断续续时，这样的空格会反复出现，叫**流水线气泡**。
- **同一批要隔四格才能走下一步**：A 的第 2 步要用第 1 步算出的 token，而那个 token 要到最后一段才算出来，再发回给前面几段。所以这一批里的请求，每 4 格才得到一个 token。
- **填满靠的是并发**：一批里的请求在它走完之前不会再被调度，要有足够多的其他请求，才能凑出另外三批。

v0.35.0 默认开着异步调度，会再多排一批在后面，让 GPU 不用等 CPU。

> [!NOTE] Java 经验参照：流水线填不满，不是队列太短
>
> 这个形状就是一条生产者-消费者流水线。线程池里遇到下游空闲，常见的办法是加大队列。decode 时没有用：每个请求一步只有一个 token 的活，下一个 token 还没算出来，队列里没有东西可放。只有请求数够多才能填满。

### 3. 单个请求不会变快

同样 4 张卡，每张 35.3 GB 权重，读一遍 10.5 ms：

| | TP = 4 | PP = 4 |
|---|---|---|
| 一个请求出一个 token | 4 张卡同时读，10.5 ms | 一段接一段读，4 × 10.5 = 42 ms |
| 负载足够时，多久完成一批 | 10.5 ms 一批 | 10.5 ms 一批 |
| 每步的通信 | 每层 2 次 all-reduce，共 160 次 | 段之间 3 次，加上把 token 发回去 |
| 一次传多少（256 个请求） | 4 MiB | 1 MiB（分成 4 批，每批 64 个） |

Table: 同样 4 张卡，TP 与 PP 的差别（只算读权重的下限）

PP 用更长的单请求延迟，换来了很少的通信。160 次降到几次，跨机器也能接受。

### 4. 什么时候用

**一台机器装不下时用**。最常见的组合是机内 TP、机间 PP：两台 8 卡机器，写 `--tensor-parallel-size 8 --pipeline-parallel-size 2`，每台机器放一半的层，机器之间每批只传一次激活。

一台机器装得下、又在意延迟时，用 TP 就够了。

训练也用 PP，但还要管反向传播和梯度，怎样排班见[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#五流水线并行)。

## 五、EP：把专家分到各张卡

### 1. MoE 的一层在算什么

MoE（Mixture of Experts，混合专家）模型把一层的前馈网络换成很多个小的前馈网络，每个叫一个**专家**。每个 token 先过一个很小的路由器，选出几个专家，只由它们来算，再按权重加起来。例如一个 token 选了 E3（权重 0.7）和 E17（权重 0.3）：

$$
y = 0.7 \times E_3(x) + 0.3 \times E_{17}(x)
$$

所以 MoE 的权重很大，每个 token 用到的却很少。DeepSeek-V3 每层 256 个专家，每个 token 只用 8 个；全部权重约 671 GB，一台 8 卡 H100 放不下。

TP 也能切专家，把每个专家都切成几份。但专家本来就小，切完以后矩阵太窄，GPU 算起来效率低。更自然的办法是**每张卡放几个完整的专家**，这就是 EP。新的问题是：token 在这张卡上，它选的专家可能在另一张卡上。

### 2. 默认做法：先收齐，再各算各的

用 2 张卡、4 个专家、4 个 token 走一遍。为了能口算，每个 token 只有一个数，专家也只做一次乘法：

![EP 的默认做法：收齐全部 token，各算各的专家，再相加分回去](/img/in-post/multi-gpu-scaling-strategies-ep-allgather.svg)

1. **收齐**（all-gather）：每张卡把自己的 token 和路由结果发给所有卡，于是每张卡都有全部 4 个 token。
2. **各算各的**：每张卡只算选中了自己专家的那些。t0 选了 E0 和 E2，GPU 0 算出 1，GPU 1 算出 3，都是部分和。
3. **相加并分回去**（reduce-scatter）：对应位置相加，每张卡只拿回自己原来的 token。t0 得到 1 + 3 = 4。

这和 TP 是同一个思路：各卡出部分和，最后加起来。它不关心哪个 token 选了谁，做法简单，消息大小也固定。H100 上 vLLM 默认就是这样做的（`--all2all-backend auto` 会选中 `allgather_reducescatter`）。

一张卡通常同时放着几十个专家，每个专家收到的 token 数还不一样。逐个专家启动一次 GPU 计算太慢，所以 vLLM 会先按专家给 token 分组，再用一次 kernel 把所有专家一起算完，这叫 grouped GEMM。怎样分组、有哪些现成的 kernel，见[《MoE 层（上）》](/moe-layer-operators-computation-and-implementations.html)。

### 3. 卡多了以后：只发给需要的卡

收齐的问题是有浪费。上面的例子里，t1 的两个专家都在 GPU 0 上，根本不用发给 GPU 1。只发需要的，同样的 4 个 token 就只要发 2 份：

![EP 的按需发送：只把 token 发给它选中的专家所在的卡](/img/in-post/multi-gpu-scaling-strategies-ep-alltoall.svg)

代价是要多做一步整理：先算出每个 token 去哪张卡，按目的地排好，算完再放回原位。这种每张卡都给其他卡发不同内容的通信叫 **all-to-all**。

划不划算取决于卡数。假设每个 token 随机选 8 个专家：

| 专家分在几张卡上 | 收齐：每个 token 发几份 | 按需：平均发几份 |
|---:|---:|---:|
| 8 | 7 | 4.6 |
| 16 | 15 | 6.0 |
| 64 | 63 | 7.5 |

Table: 两种做法下每个 token 要跨卡发送的份数

收齐的份数随卡数一直涨，按需最多 8 份。8 张卡时差不到一倍，简单的做法就够了；几十张卡以上就要换成按需发送的后端，例如 DeepSeek 开源的 DeepEP：

| 场景 | `--all2all-backend` |
|---|---|
| 单机、卡不多 | 默认的 `auto` |
| 多机，以 prefill 为主 | `deepep_high_throughput` |
| 多机，以 decode 为主 | `deepep_low_latency` |

Table: 常用的专家通信后端

DeepEP 怎样实现，见[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)。

### 4. 专家分在多少张卡上

vLLM 没有「EP = 多少」这个参数，只有一个开关 `--enable-expert-parallel`，默认关闭。打开以后，**专家分到所有副本的所有卡上**：DP = 2、TP = 4 就是 8 张。

![DP = 2 × TP = 4、64 个专家：开不开专家并行，每张卡放什么](/img/in-post/multi-gpu-scaling-strategies-ep-experts-layout.svg)

注意力部分不受影响，每个副本仍按 TP 切头，各管各的请求和 KV。变的只有专家：

- **关闭时**，每个副本各有一套专家，按 TP 切开，副本之间不通信。
- **打开时**，全部副本共用一套专家，每卡放 8 个完整的。省下了一半的专家显存，副本之间从此要在每一层交换 token。

只有一个副本（DP = 1）时更简单：注意力之后的 all-reduce 已经让每张卡都有了全部 token，不用再收齐，各卡算完自己的专家，相加一次就行。

大型 MoE 常用很多个单卡副本：DeepSeek-V3 用两台机器、16 张卡，写 `--data-parallel-size 16 --enable-expert-parallel`。每张卡一个副本，放一份完整的注意力等权重约 17 GB，加上每层 256 ÷ 16 = 16 个专家约 41 GB，合计约 58 GB，80 GB 的卡放得下。

### 5. MoE 的副本要一起走每一步

普通模型的副本各跑各的。MoE 不行：每一层收齐 token 时，**所有卡都必须到场**，少一张，其他卡就一直等下去。于是没有请求的副本也要陪着跑，跑的是一个假的**空批次**：

![两个 MoE 副本一起走每一步，没有请求也要跑空批次](/img/in-post/multi-gpu-scaling-strategies-ep-dummy-batches.svg)

- **开始**：任何一个副本来了请求，`DPCoordinator` 就把其他副本都叫起来。
- **进行中**：每步开始前，各副本先对一下这一步各有多少 token，好知道要收多大的数据。
- **停下**：每 16 步（`dp_sync_interval`）大家互问一次「还有谁没做完」，都做完了才一起停。所以图中第 11 到 16 步是白跑的。

由此带来两个后果。**负载不均更伤**：每一步的时间由最忙的副本决定，某个副本在算长 prompt，其他副本的 decode 也要等它。**副本不能单独重启**：少了一张卡，就少了一部分专家。

### 6. 热门专家：多放几份

路由器不保证平均。某个专家特别热门，它所在的卡就要多算，其他卡等着：

![专家重排前后各卡收到的 token 数（示意）](/img/in-post/multi-gpu-scaling-strategies-ep-eplb.svg)

vLLM 的办法叫 EPLB（Expert Parallelism Load Balancer），用 `--enable-eplb` 打开：

1. 记录最近 1000 步里每个专家收到多少 token；
2. 每隔 3000 步重新安排一次专家放在哪张卡；
3. 用 `num_redundant_experts` 多留几个位置，让热门专家同时放在几张卡上，分担它的 token。

代价是多占一些显存，重排时还要搬权重。

训练时还有别的手段：给每个专家设容量上限、超出的 token 直接丢掉，或者加一项损失逼着路由器平均分配。推理时不能丢 token，丢了输出就变了。训练侧的做法见[《MoE 的路由、专家并行与负载均衡》](/moe-compute-and-communication.html#七负载均衡)。

## 六、CP：长上下文按 token 切

### 1. 前面几种切法管不到的地方

一条 128K token 的 prompt，有两件事前面的切法帮不上忙：

- **读得慢**：TP 切的是每个 token 的计算，而且受限于一台机器 8 张卡。想再加卡一起读，就要把 token 分开。
- **KV 存重了**：DeepSeek 系列的 MLA（Multi-head Latent Attention）把 KV 压缩成了一份，不能按头切。TP = 8 时，8 张卡各存一份一样的，等于浪费了 7 份。

vLLM 分别用 PCP 和 DCP 来解决。

### 2. PCP：几张卡分着读一条 prompt

PCP（Prefill Context Parallelism）把 prompt 的 token 分给几张卡，每张卡只算自己那些：

![PCP 把一条 16 个 token 的 prompt 分给两张卡](/img/in-post/multi-gpu-scaling-strategies-pcp-two-cards.svg)

1. **一头一尾配对**。后面的 token 要看前面所有的 token，越靠后算得越多。如果前半给 GPU 0、后半给 GPU 1，GPU 1 要算 100 次，GPU 0 只有 36 次。把最前一段和最后一段配在一起，两边就都是 68 次。
2. **每一层收齐 K、V**。token 14 要看全部 15 个 token 的 KV，其中 8 个在对面卡上，所以算注意力之前先互相发一遍。
3. **两张卡都留下完整的 KV**。之后生成新 token 时，任何一张卡都能算，decode 的请求也就平均分给两张卡。

所以 PCP **省的是时间，不省显存**。它会增加卡数：TP = 4、PCP = 2 要 8 张卡。v0.35.0 里只支持 MLA 模型：

```bash title="用 PCP 加速长 prompt"
vllm serve deepseek-ai/DeepSeek-V3.2 --tensor-parallel-size 4 \
  --prefill-context-parallel-size 2 --enable-expert-parallel
```

### 3. DCP：几张卡分着存 KV

DCP（Decode Context Parallelism）把 KV 按 token 分到几张卡，不再各存一份。新 token 的查询每张卡都有，各自只查本卡的 KV，再把结果合起来。

难点在 softmax：它要除以**所有** token 的分数之和，每张卡却只看到一部分。办法是把本卡的和也交出来：

![DCP 怎样合并两张卡的注意力结果](/img/in-post/multi-gpu-scaling-strategies-dcp-merge.svg)

1. GPU 0 只看 token 0 和 2，$$e^s$$ 之和是 2，算出结果 20；GPU 1 的和是 6，结果是 30。
2. 两张卡交换这个和，都知道了总数是 8。
3. 各自按占比缩放：20 × 2/8 = 5，30 × 6/8 = 22.5，加起来 27.5，和一张卡从头算完全一样。

实际传的是和的对数（LSE，log-sum-exp），避免数太大。同样的合并技巧在[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)的 FlashAttention 里也用到，那里合并的是一张卡上先后算的几块。

**DCP 不增加卡数**，它复用 TP 的卡，只是不再存重复的 KV。DeepSeek-V3 每个 token 的 KV 约 68.6 KiB，一条 128K 的 prompt 有 8.6 GiB：

| | 每卡存多少 | 8 张卡一共存了几份 |
|---|---:|---:|
| TP = 8 | 8.6 GiB | 8 |
| TP = 8，DCP = 8 | 1.1 GiB | 1 |

Table: 一条 128K 的 prompt，DeepSeek-V3 的 KV 怎样存

按头切 KV 的模型，要 TP 大于 KV 头数才有重复可省。Llama-3-70B 有 8 个 KV 头，TP = 8 时正好每卡一个，用不上 DCP；Qwen3-235B 只有 4 个，TP = 8 时存了两份，可以加 `--decode-context-parallel-size 2`。

### 4. 和 Ring Attention 有什么不同

说到上下文并行，常见的例子是 Ring Attention。它也把 token 分到几张卡，但不收齐 KV，而是让 KV 在卡之间转圈：

```mermaid
%% 图：Ring Attention：每张卡留着自己的 Q，K 和 V 沿环一站一站往前传
graph LR
    G0["<b>GPU 0</b><br/>第 1 段 token"] -->|"K、V"| G1["<b>GPU 1</b><br/>第 2 段 token"]
    G1 -->|"K、V"| G2["<b>GPU 2</b><br/>第 3 段 token"]
    G2 -->|"K、V"| G3["<b>GPU 3</b><br/>第 4 段 token"]
    G3 -->|"K、V"| G0
```

每张卡先用自己的 Q 算本地这段 KV，然后把 KV 交给下一张卡，再算刚收到的那段。4 张卡走 4 步，每个 Q 就见过了全部 KV，每一步的部分结果用上一节的办法合并。

| | Ring Attention | vLLM 的 PCP | vLLM 的 DCP |
|---|---|---|---|
| 每张卡存的 KV | 一段 | 完整的一份 | 一段 |
| 传的是什么 | KV，走 N − 1 站 | KV，一次收齐 | 部分结果和它的 LSE |
| 主要用在 | 训练超长序列 | prefill | decode |

Table: 三种上下文并行的做法对照

vLLM v0.35.0 没有用 Ring Attention。decode 时每步只有一个新 token 的查询，传部分结果比传 KV 小得多。环上每一步的数值怎样变化、为什么要首尾配对，《并行策略全景》里有[逐步演示](/parallelism-strategies-which-state-to-shard.html#2-ring-attentionkv-沿环流动)。

## 七、组合起来：卡怎样编号，通信走哪条路

### 1. 卡的编号

几种切法可以叠加，总卡数是它们的乘积：DP × PP × PCP × TP。EP 和 DCP 不占额外的卡。编号时 TP 在最里层，所以同一个 TP 组的卡总是相邻的：

![TP=2 × PP=2 × DP=2 在两台 4 卡机器上的编号](/img/in-post/multi-gpu-scaling-strategies-tp-pp-dp-rank-layout.svg)

| 组 | 成员 | 传什么 | 多久一次 |
|---|---|---|---|
| TP | [0,1] [2,3] [4,5] [6,7] | 部分和，做 all-reduce | 每层 2 次 |
| PP | [0,2] [1,3] [4,6] [5,7] | 激活，发给下一段 | 每批 1 次 |
| DP | [0,4] [1,5] [2,6] [3,7] | 普通模型不传 | — |
| EP（打开时） | [0,1,4,5] [2,3,6,7] | token 和专家的结果 | 每个 MoE 层 2 次 |

Table: 8 张卡上的各个通信组

EP 组跨过了两个副本，但不跨 PP 的段：同一层的专家只会在负责这一层的卡上。这张图里 EP 组跨了机器，每个 MoE 层都要走网卡，这是大型 MoE 部署时最重的一项通信。

### 2. 哪种通信走哪条链路

```mermaid
%% 图：一步推理中数据走过的链路：CPU 与 GPU 之间是 PCIe，机内 GPU 之间是 NVLink，跨机器经网卡
graph LR
    CPU["<b>CPU</b><br/>• 调度器<br/>• 新 token 收在这里"]
    subgraph N0["机器 0"]
        G0["<b>GPU 0</b><br/>• 权重和 KV 的一部分"]
        G1["<b>GPU 1</b><br/>• 权重和 KV 的一部分"]
    end
    subgraph N1["机器 1"]
        G4["<b>GPU 4</b><br/>• 权重和 KV 的一部分"]
    end
    CPU <-->|"PCIe：token id<br/>每步几 KB"| G0
    G0 <-->|"NVLink：TP 的 all-reduce<br/>每层 2 次"| G1
    G0 <-.->|"网卡：PP 的激活、EP 的 token"| G4
```

| 链路 | 单向带宽 | 适合放什么 |
|---|---:|---|
| 机内 NVLink（H100） | 每卡 450 GB/s | TP，8 张卡以内的 EP |
| 机内 PCIe 5.0 x16 | 64 GB/s | 每步的输入和结果，量很小 |
| 跨机 400 Gb/s 网卡 | 每卡 50 GB/s | PP，跨机的 EP |

Table: 三种链路的带宽与用途

跨机时要确认网卡能直接读写显存（GPUDirect RDMA），否则数据要绕到内存里再走一遍。

### 3. 一步怎样发下去、收回来

TP 的几张卡要算同一批请求，必须拿到完全一样的输入。这部分不走 GPU 之间的通信，而是走 CPU 上的共享内存。以 TP = 2 为例：

```mermaid
%% 图：TP = 2 的一步：调度结果经共享内存发给所有 worker，只有一个 worker 交回结果
sequenceDiagram
    participant E as EngineCore<br/>（调度器）
    participant Q as 共享内存队列
    participant W0 as worker 0（GPU 0）
    participant W1 as worker 1（GPU 1）
    E->>Q: 写入这一步的调度结果，只写一次
    Q-->>W0: 读取
    Q-->>W1: 读取
    par 两张卡同时算
        W0->>W0: 前向
    and
        W1->>W1: 前向
    end
    W0<<->>W1: 每层 2 次 all-reduce（NVLink）
    W0->>E: 交回新 token
    Note over W1: 结果一样，不用交
```

- **每张卡一个 worker 进程**，平时就等在队列上，来一份调度结果就算一步。
- **只有一个 worker 交结果**：最后一段的第一张卡。用 PP 时，前面几段手里只有激活，没有 token。
- **每个副本都有自己的一套**：一个 EngineCore 加 TP × PP 个 worker。上面 8 张卡的例子里，两台机器各有一套。

### 4. 通信的时候算点别的

一层算完才能通信，通信完才能算下一层，两件事有先后，不能直接叠在一起。办法是把一批请求拆成两半，交替着来：

![不重叠与 DBO 的时间对照：一批拆成两半，互相填空](/img/in-post/multi-gpu-scaling-strategies-dbo-two-halves.svg)

A 半在通信时，GPU 正好算 B 半。通信时间没有变短，只是藏到了计算后面。这在 vLLM 里叫 DBO（Dual Batch Overlap），用 `--enable-dbo` 打开，默认关闭。

不是什么时候都划算。拆开以后每半的 token 更少，矩阵乘的效率会下降。所以 vLLM 设了门槛：decode 至少 32 个 token、prefill 至少 512 个 token 才拆。通信占比高的场景收益最大，典型的就是跨机的 MoE。

要让两件事真的同时发生，还要把通信放到另一条 CUDA stream 上，并避开各种隐式的等待，见[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)。

### 5. 觉得通信慢，按什么顺序查

1. **看卡是怎么连的**：`nvidia-smi topo -m`。TP 的卡之间应该显示 `NV` 开头，表示 NVLink；如果是 `SYS`，说明要绕过两颗 CPU。
2. **看通信库选了什么**：启动时加 `NCCL_DEBUG=INFO`，日志里能看到用了哪块网卡，有没有退回到普通的 TCP。
3. **单独测通信**：用 nccl-tests 的 `all_reduce_perf` 跑一遍。这里就慢，是硬件或网络的问题；这里正常，再回头看 vLLM。
4. **对照现象**：

| 现象 | 先怀疑什么 |
|---|---|
| 单个请求慢，并发上来反而还好 | 每次 all-reduce 太小，时间花在启动和等待上；考虑减小 TP |
| 只有跨机的配置慢 | 网卡没选对，或者 GPUDirect RDMA 没生效；检查 TP 是否跨了机器 |
| MoE 的步时间忽长忽短 | 某个副本在算长 prompt，或者有热门专家 |
| PP 时 GPU 利用率上不去 | 并发不够，凑不满几批 |

Table: 应用侧常见的通信现象

第 2、3 步的日志怎样读、环境变量怎样调，见[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)。

### 6. 怎样选组合

| 情况 | 用什么 |
|---|---|
| 一张卡装得下，也够快 | 只用 DP，一卡一个副本 |
| 一张卡装不下，或者单个请求不够快 | 机内 TP，取装得下、够快的最小值 |
| 一台机器装不下 | TP = 8，再加 PP |
| 大型 MoE | 很多个副本，打开专家并行 |
| MoE 的长上下文 | 加 DCP 省 KV，加 PCP 缩短 prefill |
| 以上都定了，还要更多吞吐 | 整套复制几份 |

Table: 按情况选择并行方式

## 八、本文小结

- **DP** 复制整份模型，加吞吐，不加单个请求的速度。请求按负载分发，各副本的前缀缓存互不可见。
- **TP** 把每一层切开，单个请求变快，KV 也按头切开。代价是每层两次 all-reduce，都要等，所以留在一台机器里。
- **PP** 按层分段，通信很少，适合跨机器。单个请求不会变快，要靠足够的并发填满各段。
- **EP** 把完整的专家分到所有副本的卡上。默认先收齐全部 token 再各算各的，卡多了改成按需发送；所有副本必须一起走每一步。
- **CP** 按 token 切。PCP 让几张卡分着读 prompt，省时间；DCP 让几张卡分着存 KV，省显存。
- **放到机器上时**，通信最频繁的 TP 组放在相邻的卡上，PP 可以跨机器。通信太慢时，先查链路，再考虑把一批拆成两半来重叠。

## 九、自测

1. Llama-3-70B 用 8 张 H100，TP = 8 和 PP = 8 每卡各有多少权重？单个请求 decode 一个 token，读权重的时间下限各是多少？

   <details markdown="1"><summary>答案</summary>

   权重都是每卡 17.6 GB。TP = 8 时 8 张卡同时读，约 5.3 ms；PP = 8 时一段接一段，8 × 5.3 ≈ 42 ms。PP 省的是通信：每步只在段之间传 7 次激活，而 TP 要做 160 次 all-reduce。

   </details>

2. DP = 2 × TP = 4 和 TP = 8 都用 8 张卡。为什么前者能同时放的请求更少？同一段 system prompt 会算几遍？

   <details markdown="1"><summary>答案</summary>

   权重存了两份，每卡 35.3 GB，留给 KV 的只有约 34 GiB，两个副本合起来约 370 个请求，TP = 8 是约 550 个。两个副本的前缀缓存互不可见，请求分到两边时 system prompt 会各算一遍。

   </details>

3. 一个 MoE 模型用 DP = 4、TP = 2，打开了专家并行，每层 128 个专家。每张卡放几个专家？这时只有副本 0 有请求，其他三个副本在做什么？

   <details markdown="1"><summary>答案</summary>

   专家分到 4 × 2 = 8 张卡，每卡 16 个。其他三个副本在跑空批次：副本 0 的 token 要用到它们卡上的专家，每一层的收发都要所有卡到场。要等到下一次同步，大家都没有请求了，才一起停。

   </details>

4. 把本文第五章的例子改一下：t1 选的是 E1 和 E2，其他不变。按需发送时一共要跨卡发几份？默认的收齐做法呢？

   <details markdown="1"><summary>答案</summary>

   按需发送是 3 份：t0 → GPU 1，t1 → GPU 1，t3 → GPU 0。收齐仍然是 4 份，每个 token 都发给另一张卡，和选了哪些专家无关。

   </details>

5. DCP = 2 时，GPU 0 的 $$e^s$$ 之和是 3，部分结果是 10；GPU 1 的和是 1，部分结果是 50。合并后是多少？如果直接取平均会错在哪里？

   <details markdown="1"><summary>答案</summary>

   总和是 4，10 × 3/4 + 50 × 1/4 = 7.5 + 12.5 = 20。直接平均得到 30，等于假设两张卡上的 token 同样重要；实际上 GPU 0 的 token 占了 3/4 的权重。

   </details>

[^q0]: 装得下、只是不够快，就用 DP 复制整份模型，各副本服务不同的请求。装不下就切：TP 把每一层切开，权重和 KV 头都按卡分；PP 按层分段，每段存自己那些层的权重和 KV；EP 把 MoE 的专家分到各卡；CP 按 token 切，PCP 分担 prompt 的计算，DCP 分担 KV 的存储。详见[第二](#二dp复制整份模型)至[第六章](#六cp长上下文按-token-切)。
[^q1]: DP：权重存几份，前缀缓存不共享。TP：每层两次 all-reduce，下一层要等它做完，Llama-3-70B 每步 160 次。PP：单个请求不会变快，并发不够时有空闲。EP：每个 MoE 层都要跨卡交换 token，所有副本必须一起走每一步，热门专家会拖慢所有卡。CP：PCP 每层要收齐 KV，而且不省显存；DCP 每层要合并部分结果。详见[第二](#二dp复制整份模型)至[第六章](#六cp长上下文按-token-切)。
[^q2]: 总卡数是 DP × PP × PCP × TP，TP 在最里层，所以同一个 TP 组的卡编号相邻，走机内 NVLink（H100 每卡单向 450 GB/s）。PP 每批只传一次激活，可以跨机器走网卡（400 Gb/s 约合单向 50 GB/s）。EP 组跨过所有副本，卡多时也要走网卡。详见[第七章](#七组合起来卡怎样编号通信走哪条路)。
