---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（01）：为什么 LLM Serving 比传统 DL 推理难？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.27.1（2026-08-11）发布于本文日期之后。

> **NOTE** 本文基于 vLLM v0.27.1（tag `6e448d0`, 2026-08-11）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。


传统深度学习推理通常围绕一个相对稳定的计算过程展开：输入一批形状相近的数据，执行一次前向传播，然后返回结果。

LLM Serving 则完全不同。一个请求可能携带几十个，也可能携带数万个输入 token；模型还需要逐个生成长度未知的输出 token。在这个过程中，系统必须动态管理请求、显存、KV Cache、批次和 GPU 计算资源。

因此，LLM Serving 的难点并不只是“模型更大”或“参数更多”，而是它改变了推理服务的基本执行模型：

> 从一次性、静态、可预测的前向计算，转变为持续进行、动态变化、状态不断增长的自回归计算。

本篇要回答的核心问题是：

> **为什么 LLM Serving 不能沿用传统 DL 推理“一次前向、一次返回”的服务模型？[^q0] 它究竟在哪些地方变难了？[^q1]**

## 一、总览：三方面的变化与挑战

### 1. 本篇的主线：从传统推理的三条假设到三个根本变化

LLM Serving 带来三方面的变化和挑战：

1. 传统深度学习推理与 LLM Serving 存在巨大的范式差异
2. Prefill 与 Decode 是两种完全不同的 GPU Workload
3. 吞吐与时延之间难以避免的系统权衡

这三点不是并列的三个缺点，而是同一个前提被推翻之后的三种表现：传统推理的服务模型假设「一次前向、一次返回」，LLM 请求在服务对象、workload 类型和吞吐时延关系上各打破了它的一部分，最后收拢成三个根本变化，再由这三个变化长出后续各篇的全部机制。本篇按这条线组织：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：传统推理的三条假设如何被打破，收拢成三个根本变化
flowchart TB
    A["<b>传统 DL 推理的服务模型</b><br/>• 一次前向、一次返回<br/>• 输入形状可用 padding / bucketing 规整<br/>• 中间激活在一次 forward 结束时释放"]
    subgraph DIFF["三方面的差异（第二到四章）"]
        direction TB
        B1["<b>差异一：服务对象变了（第二章）</b><br/>• 一个请求是「forward → 采样一个 token → 再 forward」的循环<br/>• 循环多少次，接纳时无法知道<br/>• KV Cache 从 Prefill 起一直占着显存"]
        B2["<b>差异二：一步里有两种 workload（第三章）</b><br/>• Prefill：一步 N 个 token，算得多读得少<br/>• Decode：一步 1 个 token，读得多算得少<br/>• 两者抢同一组 GPU"]
        B3["<b>差异三：吞吐与时延不能同时最优（第四章）</b><br/>• batch 大 → 权重读取被分摊，吞吐涨<br/>• batch 大 → 每步更慢、尾延迟恶化、KV 压力上升"]
    end
    C["<b>三个根本变化（第五章）</b><br/>• 静态计算 → 动态执行<br/>• 无状态推理 → 带状态推理<br/>• 单一 workload → Prefill / Decode 混合"]
    D["<b>四个核心问题加四个横切约束（第六章）</b><br/>• 这一轮谁跑、状态放哪、怎么算得更快、怎么扩出去<br/>• 输入、输出、模型、硬件四处在变"]
    E["<b>用一个具体请求把账算出来（第七章）</b><br/>• Llama-3-70B / 8×H100 / 2050 + 300 token<br/>• 每 token 320 KB KV，全请求约 734 MB<br/>• Prefill 算术强度约 4100、Decode 约 1 FLOP/B"]
    A --> B1
    A --> B2
    A --> B3
    B1 --> C
    B2 --> C
    B3 --> C
    C -->|"三个变化落成后续各篇要回答的问题"| D
    D -->|"定性判断换成可核对的数"| E
    classDef old fill:#f5f5f5,stroke:#616161;
    classDef diff fill:#e3f2fd,stroke:#1565c0;
    classDef key fill:#e8f5e9,stroke:#2e7d32;
    class A old;
    class B1,B2,B3 diff;
    class C,D,E key;
```

**说明**：

- **传统 DL 推理的服务模型**：三条假设里只有「形状可规整」这一条 LLM 也勉强适用——输入长度可变并不是 LLM 才有的问题，只是跨度从几倍变成了四个数量级。
- **差异一：服务对象变了**（[第二章](#二范式转移服务对象从一次计算变成持续生成过程)）：真正改变服务对象的是另外两条——要跑多少轮前向在接纳时不知道，以及 Prefill 写下的 KV 要留到请求结束。
- **差异二：一步里有两种 workload**（[第三章](#三prefill-与-decode两种完全不同的-gpu-workload)）：Prefill 与 Decode 的瓶颈不同、优化手段不同，却共用同一组 GPU 和同一个 KV 池。
- **差异三：吞吐与时延不能同时最优**（[第四章](#四吞吐与时延无法同时最优的权衡)）：batch 是唯一能同时拨动两端的旋钮，所以目标不是最大 batch，而是在 SLO 约束下选执行规模。
- **三个根本变化**（[第五章](#五llm-serving-的三个根本变化)）：把上面三点各自抽象一层——执行从静态变动态、推理从无状态变带状态、workload 从单一变混合。
- **四个核心问题加四个横切约束**（[第六章](#六阅读地图后续内容如何展开)）：四问是后续各篇的主线，四个约束不新增问题，只要求四个答案在外部变化下保持稳定。
- **用一个具体请求把账算出来**（[第七章](#七一个贯穿全文的例子)）：前面都是定性判断，最后用同一个请求把「Prefill 在算、Decode 在等数据」变成两个可核对的数。

### 2. 一个请求带来的几样东西：谁创建、活在哪一侧、活多久、谁能看见

「带状态」这三个字落到具体对象上如下表。整个系列反复处理的就是其中一行——KV Cache——因为它是唯一既随时间增长、又只属于一个请求的东西：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| 模型权重（这个例子里每卡 17.6 GB） | 实例启动时加载一次 | GPU 显存 | 整个实例 | 全部请求共享 | 第七章 |
| prompt 的 token id 序列（2050 个） | 接入层把请求文本切成 token | CPU 侧 | 整个请求 | 调度器与模型执行侧 | 第二章 |
| 采样参数（温度、`max_tokens`、stop 条件） | 请求自带 | CPU 侧 | 整个请求 | 采样那一步 | 第二章 |
| 这一步的 batch 组成 | 调度器每一步重新决定 | CPU 侧 | **一步**，下一步重新组 | 本步的模型执行 | 第五章 |
| 中间激活 | 每次 forward 现算 | GPU 显存 | 一次 forward 之内 | 没有别人 | 第二章 |
| KV Cache（每 token 320 KB，TP=8 时每卡 40 KB） | Prefill 为 prompt 的每个 token 批量写入<br/>之后每个 Decode step 追加一个位置 | GPU 显存 | **从 Prefill 到请求结束**，中途可能被换出或丢弃重算 | 本请求自己的 Attention<br/>前缀相同的请求可以共用，见[《KV Cache》](/kv-cache-memory-core.html) | 第二、三、七章 |
| 已生成的 token | 每步采样产出一个 | CPU 侧，逐个流回客户端 | 整个请求 | 客户端 | 第二章 |

Table: 一个请求带来的几样东西及其生命周期

**说明**：

1. **只有 KV Cache 一行的「活多久」跨越了多次 forward**，所以显存账要按请求的整个生命周期算，不能按一次前向算。
2. **只有 batch 组成一行的「活多久」短到一步**，所以调度不是一次性的准入决定，而是每一步都要重做的决定。

后面每一篇都可以在这张表上定位：调度管第四行，KV Cache 各篇管第六行，GPU 执行管第五行与第一行的读取，多卡各篇管把第一、六行切开放到几张卡上。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 范式转移 | 服务对象从“一次计算”变成“持续生成过程” |
| 三 | Prefill 与 Decode | 两种完全不同的 GPU Workload：计算规模、瓶颈与优化手段 |
| 四 | 吞吐与时延 | Batch 增大带来的收益与代价，SLO 约束下的权衡 |
| 五 | 三个根本变化 | 动态执行、带状态推理、混合 Workload |
| 六 | 阅读地图 | 后续内容围绕的四个核心问题与四个横切约束 |
| 七 | 一个贯穿全文的例子 | Llama-3-70B / 8×H100 / 2050+300 token 的基础算账 |
| 八 | 本文小结 |  |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、范式转移：服务对象从“一次计算”变成“持续生成过程”

LLM Serving 与典型传统 DL Serving 的差异首先在**服务对象**上：**从一次 Forward 到持续生成**。

许多传统深度学习推理任务都可以抽象为“一次请求对应一次前向计算”：请求进入 → 组 Batch → 执行一次 Forward → 返回结果。

即使输入 shape 存在一定变化，系统通常也可以通过 padding、bucketing 或预编译的执行形态，将请求规整为有限几种执行模式。在推理过程中，中间激活一般即可释放。

LLM Serving 则不同。一个请求通常要经历：

![一个 LLM 请求从进入、Prefill 到 Decode 结束的流程](/img/in-post/why-llm-serving-is-hard-request-flow.svg)

输入长度不固定并不是 LLM 才有的问题：传统 Serving 里每张图片的大小、每句待翻译文本的长度同样各不相同，上面说的 padding、bucketing 就是为此准备的。LLM 的输入长度跨度更大——从几十个 token 到数万甚至更长，相差四个数量级——它决定 Prefill 的计算量和 KV Cache 的初始大小，是**量级**上的变化，不是一类新问题。真正改变服务对象的是另外两点：

1. **一个请求要做多少工作，接纳时无法知道。** 请求是一个"Forward → 采样一个 token → 再 Forward"的循环，循环多少次取决于模型何时生成 EOS（或碰到 `max_tokens`、stop 条件），只有在生成过程中才见分晓：可能几个 token 就结束，也可能持续数千个 token。所以请求的计算量和服务时长无法在接纳时规划，系统只能一步一步推进，每一步重新决策。
2. **中间状态要在请求的整个生命周期里保留，而且越长越大。** Prefill 为 prompt 的每个 token 写下 K/V，之后每个 Decode step 都要读全部历史 K/V，再追加一个位置。这份 KV Cache 从 Prefill 开始一直占着显存，直到请求结束才释放，不像传统推理的中间激活那样在一次 Forward 结束时就能丢掉。

两点合在一起，请求就有了一个需要系统逐步管理的生命周期：接纳 → Prefill → 若干轮 Decode → 完成（或中途被抢占、换出、重算）。每一步系统都要决定这一轮推进哪些请求，以及显存还够不够让它们继续增长。

因此，LLM Serving 的核心变化并不只是模型更大，而是服务对象从“一次性计算任务”变成了**带有动态生命周期和持久中间状态的生成任务**。

| 维度 | 典型传统 DL Serving | LLM Serving |
|---|---|---|
| 服务单位 | 一次或少数几次 Forward | 多轮自回归生成 |
| 输入长度 | 可变，常用 padding / bucketing 规整为有限几种形态 | 可变且跨度极大，决定 Prefill 计算量与 KV Cache 初始大小 |
| 输出长度 | 通常较容易确定 | 由生成过程动态决定 |
| 中间状态 | 多为临时激活 | KV Cache 跨 Decode Step 持续存在 |
| Batch 语义 | 请求级静态或动态 Batch | 面向持续执行的 Continuous Batching |
| 内存模式 | 相对静态 | KV Cache 动态增长和回收 |
| 服务时长 | 相对容易估计 | 与输出长度、调度和资源竞争有关 |
| 主要挑战 | 高效执行一次计算 | 计算、调度和状态管理协同优化 |

Table: 传统 DL Serving 与 LLM Serving 的对比

这并不意味着传统 Serving 的技术全部失效，而是意味着系统不能再只依赖以下假设：

- 输入和执行 shape 基本固定；
- 一次 Forward 即可完成请求；
- 请求服务时长容易估计；
- 执行过程中或者执行后无需保存中间状态；
- 内存可以按请求一次性分配。

LLM Serving 需要在显存预算、请求生命周期、生成进度和服务等级约束之间进行动态决策。这是后续调度、缓存和执行优化的共同背景。

## 三、Prefill 与 Decode：两种完全不同的 GPU Workload

LLM 推理通常分为 Prefill 与 Decode 两个阶段：

![一次请求的时间线：一段 Prefill 后逐个 Decode](/img/in-post/why-llm-serving-is-hard-request-timeline.svg)

Prefill 主要决定**第一个 Token 何时到达**，Decode 则决定**后续 Token 的生成速度和稳定性**。二者不仅执行顺序不同，计算规模、并行方式和硬件瓶颈也明显不同。

![Prefill 与 Decode 的数据流对照](/img/in-post/why-llm-serving-is-hard-prefill-decode-dataflow.svg)

两者的差异：

> Prefill 一次处理多个 Prompt Token，并批量写入 KV Cache；Decode 每个 Step 只处理一个新 Token，却要读取此前累积的历史 KV Cache。

| 维度 | Prefill | Decode | 说明 |
|---|---|---|---|
| 单步输入 Token 数 | N 个 Prompt Token | 每个请求 1 个新 Token | Prefill 一次把整段 Prompt 送进模型；Decode 每步只有上一步刚采样出来的那个 Token |
| 单请求序列并行度 | 高 | 低 | Prefill 的 N 个 Token 在一次前向里同时算，矩阵乘有 N 行；Decode 一个请求每步只有 1 行，下一个 Token 要等这一个采样完 |
| 跨请求并行度 | 可通过 Batch 提升 | 依赖 Continuous Batching | Decode 要把很多请求各自的那 1 行拼在一起，矩阵乘才够大；请求随时结束、随时加入，所以每步都要重新组 batch，见[《Scheduler》](/scheduler-batch-and-fairness.html) |
| KV Cache 操作 | 批量写入 N 个位置 | 追加 1 个位置，读取历史 KV | 每个 Token 的 K、V 算出来后都要存下，后面每个 Token 做 Attention 时都要读 |
| Attention 序列相关计算 | O(N² · d) | O(L · d)，L 为当前序列长度 | Prefill：N 个 query 各与 N 个 key 做 d 维点积，$$QK^\top$$ 是 N × N，再用这 N × N 个权重对 V 加权，两步各约 N² · d；Decode：1 个 query 对 L 个 key、value，约 L · d |
| 总计算量 | O(N·d² + N²·d) | O(d² + L·d) per Step | N · d²：每个 Token 都要过 QKV / O 投影和 MLP，都是 d × d 量级的矩阵乘（常数倍省略）；N² · d 是上一行的 Attention。Decode 同理，只是 Token 数从 N 变成 1 |
| 典型瓶颈 | Compute、长序列 Attention | HBM 带宽、KV Cache、通信 | Prefill 读一遍权重做 N 行乘法，算得多、读得少；Decode 读一遍全部权重和 L 个位置的 KV，只算 1 行，读得多、算得少 |
| 常见优化 | 分块 Attention（FlashAttention 算法）、Chunked Prefill | 分页 KV（PagedAttention）、沿 KV 长度切分并行（Flash-Decoding）、CUDA Graph | 优化对着各自的瓶颈：Prefill 的大头是 N × N 的分数矩阵，分块计算可以不把它写回 HBM；Chunked Prefill 把长 Prompt 切段，和 Decode 混在一步里跑。Decode 要高效读散落在各个 block 里的历史 KV，batch 小时还要把一条长 KV 切成几段并行。vLLM 的 FlashAttention、FlashInfer 两个后端都同时实现了两个阶段（`vllm/v1/attention/backends/`），选哪个看硬件和模型，不看阶段 |
| CUDA Graph | 需视执行形态而定 | 适合形状和路径相对稳定的场景 | CUDA Graph 按一步的 Token 总数分档录制，超出最大一档就不用图。纯 Decode 一步的 Token 数等于请求数，容易落在档内；Prefill 一步动辄几千 Token，常常超出 |

Table: Prefill 与 Decode 的对比

在多请求服务中，Prefill 和 Decode 会竞争同一组 GPU 资源：

- 长 Prefill 可能占据大量计算资源，导致 Decode 延迟抖动；
- Decode 请求过多，可能挤压 Prefill 的计算机会；
- 新请求不断进入，会同时消耗计算预算和 KV Cache 容量。

这也是以下机制存在的原因：

1. **Continuous Batching**：每一步重新组 batch，结束的请求立刻离开、新来的请求立刻加入，不必等同批其他请求；
2. **Token Budget**：给一步的 token 总数设上限，一个长 Prefill 不能把这一步整个占掉；
3. **Chunked Prefill**：把长 Prompt 切成几段，分摊到多步里和 Decode 混着跑；
4. **抢占与重计算**：显存不够时让出某个请求的 KV，等轮到它再重新 Prefill 回来；
5. **Prefill / Decode 分离**：把两种 workload 放到不同的实例上，彼此不再抢同一组 GPU。

## 四、吞吐与时延：无法同时最优的权衡

扩大 Batch 通常可以提高吞吐，因为更多请求能够共享一次权重读取和 GPU 计算。

但 Batch 增大也会带来：

- 更长的计算等待；
- 更激烈的显存带宽竞争；
- 更高的单请求延迟；
- 更严重的尾延迟；
- 更大的 KV Cache 压力。

![Batch Size 对吞吐和延迟的影响](/img/in-post/why-llm-serving-is-hard-batch-throughput-latency.svg)

一般而言：

- **吞吐**：先随 Batch 增大而增长，随后进入饱和；
- **单请求延迟**：通常随 Batch 增大而上升；
- **尾延迟**：在资源接近饱和时可能快速恶化。

因此，系统目标不是简单地追求最大 Batch，而是在 SLO 约束下选择合适的执行规模：

![吞吐与时延的权衡：可接受区间](/img/in-post/why-llm-serving-is-hard-acceptable-tradeoff.svg)

调度器需要同时考虑：

- 当前活跃请求数；
- Prompt 长度；
- 已生成 token 数；
- KV Cache 占用；
- 请求优先级；
- TTFT、ITL 和 P99 等 SLO。

这也是 Token Budget、Chunked Prefill、抢占和 Admission Control 等机制出现的原因。

## 五、LLM Serving 的三个根本变化

LLM Serving 相对于传统深度学习推理的变化可以概括为三个方面。

### 1. 变化一：从静态计算变成动态执行

传统推理通常可以预先确定输入形状、Batch 大小和计算过程。

LLM Serving 中：

- Prompt 长度不确定；
- 输出长度不确定；
- 请求完成时间不确定；
- 每轮活跃请求集合不确定。

不同请求会在不同时间到达，也会在不同时间结束。Batch 因此需要在每个 step 重新组成，具体调度方式见[《Scheduler》](/scheduler-batch-and-fairness.html)。

> [!NOTE] Java 经验参照：每一步重新组 batch
>
> 「每个 step 重新组 batch」很容易被读成一个批处理队列：攒够一批、提交、等它跑完、再攒下一批——线程池加一个定长队列就是这个形状。Continuous Batching 不是这样：一步只把批里每个请求各往前推一个 token，推完这一步就解散，下一步重新组。换成线程池的说法，相当于每个任务每执行一行就归还线程、重新排一次队。所以这里没有「一批任务」这个单位，守恒的是每一步的 token 预算；也正因为没有批的边界，一个请求结束时不会留下任何人在等它。

### 2. 变化二：从无状态推理变成带状态推理

传统推理通常只需要处理输入、模型参数和临时激活。

LLM Serving 还必须管理每个请求不断增长的 KV Cache。

> [!NOTE] Java 经验参照：带状态的请求
>
> 「从无状态推理变成带状态推理」，对着 Web 后端的经验可以读成：原来每个请求是一个无状态的 handler，现在每个请求有了 session。相似的地方到此为止。session 大小基本固定、可以换出到进程外的缓存、过期就能丢；KV Cache 在 GPU 显存里，大小随生成步数线性增长（这个例子里每 token 320 KB），既不会过期也不能随便丢——丢了要把整段 prompt 重新 Prefill 一遍，换出到主机内存又要过 PCIe，代价常常和重算相当。所以「状态外置」在这里不是一条现成的出路，调度器只能在显存里给它腾位置，这就是[《Scheduler》](/scheduler-batch-and-fairness.html)里抢占与重算那套机制的来源。

KV Cache 的位置、容量、复用和回收都会直接影响：

- 最大并发数；
- 可支持的上下文长度；
- 显存利用率；
- 请求是否需要抢占；
- 系统整体吞吐。

### 3. 变化三：从单一 Workload 变成 Prefill 与 Decode 的混合 Workload

Prefill 更偏向计算密集型，Decode 更偏向访存密集型。

这意味着：

- 适合 Prefill 的优化，不一定适合 Decode；
- 提高 GPU 算力利用率，不一定能降低 Decode 延迟；
- 只优化 Kernel，不一定能解决排队问题；
- 只优化 KV Cache，也不一定能改善长 Prompt 的 TTFT。

## 六、阅读地图：后续内容如何展开

后续章节将围绕 LLM Serving 的四个核心问题展开。

| # | 核心问题 | 主要机制 | 主要代码落点 | 后续章节 |
|---|---|---|---|---|
| 一 | 请求来了，**这一轮谁执行、执行多少？** | Continuous Batching、Token Budget、Chunked Prefill、抢占 | `Scheduler` | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| 二 | 历史状态**放在哪里、如何复用？** | PagedAttention、Prefix Cache、GQA/MLA、KV 量化 | `KVCacheManager` / `BlockPool` | [《KV Cache》](/kv-cache-memory-core.html) |
| 三 | 这一轮**如何计算得更快？** | FlashAttention、CUDA Graph、算子融合、量化、投机解码 | `ModelRunner` / Attention Backend | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html)（含投机解码） |
| 四 | 一张卡不够，**如何扩展？** | TP、PP、EP、CP、DP、集合通信 | `Executor` / `distributed` | [《Multi-GPU》](/multi-gpu-scaling-strategies.html)、[《PD 分离》](/prefill-decode-disaggregation.html) |

Table: LLM Serving 的四个核心问题与代码落点

四问之外还有四个**横切约束**，按从请求到芯片的顺序：

1. 输入在变（[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)）：一个请求可以带自己的 LoRA、带几张图片；
2. 输出在变（[《输出在变》](/output-changes-sampling-and-structured-output.html)）：每个请求有自己的采样参数，还可能要求输出必须符合 JSON schema 或语法；
3. 模型在变（[《模型适配》](/model-adaptation-architecture.html)）：MLA、MoE、MTP 等新结构不断进来；
4. 硬件在变（[《硬件解耦》](/hardware-abstraction-and-portability.html)）：同一套 Serving 逻辑要跑在不同芯片上。

它们不新增问题，但要求上面四个答案在剧烈变化的外部环境里保持稳定。投机解码不在横切约束里：它不改变输出的分布，只改变一次 forward 产出几个 token，属于问题三「如何计算得更快」；采样参数与结构化输出改的是「输出什么」，才属于约束。

## 七、一个贯穿全文的例子

从这里开始，本文会**反复回到同一个具体请求**。后面每一章都会带着它算一笔账。

> **场景设定**
>
> - **模型**：Llama-3-70B，FP16，80 层，`hidden=8192`，64 个 Q head / 8 个 KV head（GQA-8），`head_dim=128`
> - **硬件**：8 × H100 80GB，TP=8，机内 NVLink
> - **请求**：2000 token 的 system prompt + 50 token 的用户提问，生成 300 token
>   - prompt 合计 **2050** token，结束时序列长度 **2350** token

两个最基础的量，后面各章都要用：

| 量 | 计算 | 结果 |
|---|---|---|
| 每 token 每层的 KV | `2(K,V) × 8 kv_head × 128 dim × 2 B` | **4 KB** |
| 每 token 的 KV（80 层） | `4 KB × 80` | **320 KB** |
| ↳ TP=8 时每张卡承担 | `320 KB ÷ 8` | 40 KB |
| 这个请求最终的 KV 总量 | `2350 × 320 KB` | **约 734 MB** |
| 权重每卡 | `141 GB ÷ 8` | 17.6 GB |

Table: 贯穿全文例子的两个基础量

有了这两个量，就可以给第三章“Prefill 偏 Compute-Bound、Decode 偏 Memory-Bound”的判断算一笔账。线性层的 FLOPs 按 `2 × 参数量 × token 数` 估，每卡参数 `70.6B ÷ 8 ≈ 8.8B`；HBM 读取按“权重读一遍 + 历史 KV 读一遍”估；H100 SXM 的 FP16 稠密算力约 989 TFLOPS、HBM 带宽约 3.35 TB/s，两者相除就是拐点（ridge point）：989 TFLOPS ÷ 3.35 TB/s ≈ 295 FLOP/B——算术强度高于它是 Compute-Bound，低于它是 Memory-Bound：

| 一个 step（每卡） | FLOPs | HBM 读取 | 算术强度 | 相对拐点 295 | 下界耗时 |
|---|---|---|---|---|---|
| Prefill，2050 token | `2 × 8.8G × 2050` ≈ 36 TFLOP | 权重 17.6 GB | ≈ 4100 FLOP/B | 高 14× → **Compute-Bound** | 算力：36T / 989T ≈ **37 ms** |
| Decode，Batch=1，L=2350 | `2 × 8.8G` ≈ 17.6 GFLOP | 17.6 GB + KV 94 MB | ≈ 1 FLOP/B | 低 300× → **Memory-Bound** | 带宽：17.7 GB / 3.35 TB/s ≈ **5.3 ms** |
| Decode，Batch=64，L=2350 | 64 × 17.6G ≈ 1.1 TFLOP | 17.6 GB + KV 6.0 GB | ≈ 48 FLOP/B | 低 6× → 仍 Memory-Bound | 带宽：23.6 GB / 3.35 TB/s ≈ **7.0 ms** |
| Decode，Batch=256，L=2350 | 256 × 17.6G ≈ 4.5 TFLOP | 17.6 GB + KV 24 GB | ≈ 108 FLOP/B | 低 2.7× → 仍 Memory-Bound | 带宽：41.6 GB / 3.35 TB/s ≈ **12.4 ms** |

Table: Prefill 与 Decode 一个 step 的算术强度

这张表忽略了 Attention 自身的 FLOPs、TP 通信和 Kernel 效率，只给理想下界，但已经可以看出：

- Prefill 2050 个 token 的算力时间是权重读取时间的 7 倍，GPU 在“算”；Decode 一步做的计算只要 0.02 ms，却要花 5.3 ms 把 17.6 GB 权重从 HBM 搬一遍，GPU 在“等数据”。
- Decode 从 Batch=1 到 Batch=64，一步的耗时只从 5.3 ms 涨到 7.0 ms，工作量却是 64 倍——权重读取被整批分摊，这就是第四章“扩大 Batch 提升吞吐”的来源。
- 但 KV 读取不能分摊：每个请求的历史 KV 都要各读一遍，Batch=256 时 KV 读取（24 GB）已经超过权重本身，一步耗时开始随 Batch 线性上涨。KV Cache 不只是显存容量问题，也是带宽问题，这是后续 KV Cache 各篇和 GQA/MLA、KV 量化存在的原因。

## 八、本文小结

- LLM Serving 的难点不在“模型更大”，而在服务对象变了：从一次性、静态、可预测的前向计算，变成持续进行、动态变化、状态不断增长的自回归生成过程。
- 输入长度只是跨度更大；真正的变化是输出长度和服务时长在接纳时不可预知，Prefill 产生的 KV Cache 要跨多个 Decode Step 保留——系统必须在显存预算、请求生命周期、生成进度和 SLO 之间持续做动态决策。
- Prefill 与 Decode 是两种截然不同的 Workload：前者一次处理 N 个 token、偏 Compute-Bound；后者每步只处理 1 个 token、却要读全部历史 KV、偏 Memory-Bound。两者竞争同一组 GPU 资源，这是 Continuous Batching、Token Budget、Chunked Prefill、抢占与 PD 分离存在的原因。
- 扩大 Batch 提升吞吐，但会抬高单请求延迟、尾延迟和 KV Cache 压力；目标不是最大 Batch，而是在 SLO 约束下选择合适的执行规模。
- 归纳为三个根本变化：从静态计算到动态执行、从无状态推理到带状态推理、从单一 Workload 到 Prefill/Decode 混合 Workload。
- 后续各篇围绕四个核心问题展开——这一轮谁执行、状态放哪、如何算得更快、如何扩展——外加输入、输出、模型与硬件四个横切约束；并反复回到同一个 Llama-3-70B / 8×H100 的请求算账（每 token 320 KB KV，全请求约 734 MB）。

## 九、自测

1. Llama-3-70B（80 层、8 个 KV head、head dim 128、BF16）每 token 的 KV 多大？一个 2050 token prompt + 300 token 输出的请求峰值 KV 多大？

   <details markdown="1"><summary>答案</summary>

   $$2 \times 80 \times 8 \times 128 \times 2$$ B = 320 KB / token；2350 × 320 KB ≈ 734 MB。TP=8 下 KV 也按卡切分，每卡约 94 MB；一张 80 GB 的 H100 扣掉权重（每卡 17.6 GB）和运行时开销后约有 51 GB 留给 KV 池，大约放得下 540 个这样的请求。

   </details>

2. Prefill 与 Decode 各是什么瓶颈？为什么两者“竞争同一组 GPU”是问题？

   <details markdown="1"><summary>答案</summary>

   Prefill 一次算 N 个 token、算术强度高、compute-bound；Decode 每步 1 个 token 读全部权重与 KV、memory-bound。混在一个 batch 里，一个长 prefill 会拖住同批所有 decode 请求的这一步（TPOT 抖动），分开又浪费资源——Chunked Prefill 与 PD 分离都是对这个矛盾的处理。

   </details>

3. 传统推理服务的“一次前向、一次返回”模型隐含了哪三个假设？LLM 各打破了哪个？

   <details markdown="1"><summary>答案</summary>

   输入形状与计算量已知（LLM 的输出长度未知）；请求无状态（LLM 有随步增长的 KV）；请求之间独立且同质（LLM 的 prefill 与 decode 是两种 workload 且要动态组 batch）。

   </details>

4. 把 batch 从 8 加到 64，吞吐、单请求延迟、尾延迟、KV 压力各怎么变？为什么“最大 batch”不是目标？

   <details markdown="1"><summary>答案</summary>

   吞吐上升（decode memory-bound，读一次权重服务更多 token）；每步时间略增所以 TPOT 变长；长请求拖住短请求、尾延迟恶化；KV 占用线性增长可能触发抢占。目标是在 TTFT / TPOT 的 SLO 下选 batch，超过 SLO 的吞吐不算有效工作（Goodput）。

   </details>

5. 后续各篇围绕的四个核心问题是什么？各对应 vLLM 的哪个模块？

   <details markdown="1"><summary>答案</summary>

   这一轮谁执行、执行多少（Scheduler）；状态放哪、怎么复用（KVCacheManager / BlockPool）；怎么算得更快（ModelRunner / Attention Backend / Kernel）；怎么扩出去（Executor / Worker / 集合通信）。加输入（LoRA、多模态）、输出（采样参数、结构化输出）、模型与硬件四个横切约束。

   </details>

[^q0]: 因为服务对象变了：传统 DL 推理是一次前向、一次返回——输入形状虽然可变但能规整、计算量在到达时就确定、无状态、请求之间互不相干；LLM 推理是一个持续进行的自回归过程——要跑多少轮前向（输出长度）和服务时长在到达时都未知，Prefill 产生的 KV Cache 要跨几百个 Decode step 保留并逐步增长。系统必须每一步重新决定「这一轮谁跑、跑多少」。详见[第二章](#二范式转移服务对象从一次计算变成持续生成过程)、[第三章](#三prefill-与-decode两种完全不同的-gpu-workload)。
[^q1]: 三个变化。从静态计算到**动态执行**——每一步的 batch 组成都在变；从无状态到**带状态**——KV Cache 是唯一随时间增长的状态，Llama-3-70B 每 token 320 KB、一个 2K prompt + 300 输出的请求约 734 MB，它决定并发上限、上下文上限与抢占时机；从单一 workload 到 **Prefill / Decode 混合**——Prefill compute-bound、Decode memory-bound，两者竞争同一组 GPU。目标也变了：不是最大 batch，而是在 SLO 约束下选执行规模。这三个变化直接生出后面每一篇的机制：Continuous Batching、Chunked Prefill、PagedAttention、Prefix Cache、抢占、PD 分离。详见[第三](#三prefill-与-decode两种完全不同的-gpu-workload)至[五章](#五llm-serving-的三个根本变化)。
