---
layout: post
title: 大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术（总纲）
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
date: 2026-06-24 22:00:00
---

> **更新 @2026-12-24**：本系列引用的是 vLLM v0.35.0（2026-12-08 发布）。版本说明见[版本与硬件基线](#版本与硬件基线)。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

## 内容简介

把一个大模型跑起来，几十行代码就够：输入一段文字，循环调用模型，每次得到一个 token。要让它同时服务几百个用户，就成了另一个问题：谁先算、中间结果放在哪、显存满了怎么办、一张卡装不下怎么拆。

本系列以 vLLM 为例讲清楚这件事，共十八篇正文（07 分上、下两篇）加一篇总结。它要回答的问题是：

> **一个文本生成请求，为什么会演化成一个涉及计算、显存、调度、通信与状态管理的复杂系统？[^q0]**

读完之后，读者应该能做到三件事：

1. 看到一个指标变差，知道问题出在哪一段、先查什么；
2. 给一个模型、一组卡和一个延迟目标，算出大约能撑多少并发，说出瓶颈在哪；
3. 打开 vLLM 的源码，知道一个功能在哪个进程、哪个模块里。

## 缩写

{% include glossary-table.html series="deep-dive-into-vllm" %}

## 为什么写这个系列？

讲推理优化的资料很多，常见的有三种：讲 kernel 和量化的，讲 batch 和调度的，按文件讲源码的。每一种都有用，但很难拼到一起。比如：

- CUDA Graph 多录几档，每一步更快，并发上限却低了，因为它占的显存要从 KV 池里扣；
- 调大每步的 token 预算，新请求出第一个字更快，正在输出的请求却卡顿了；
- 张量并行加到 8 张卡，权重装下了，每层却多了两次通信。

这些都是一个地方的改动，在另一个地方付代价。本系列想讲清楚的就是这些连接：每个技术解决什么问题，代价又转移到了哪里。

选 vLLM，是因为它用得广、代码开放，上面这些问题都能在里面找到对应的实现。[《vLLM 与 SGLang》](/vllm-vs-sglang.html)会用同样的分析方法去看另一个引擎。

## 适合哪些读者？

- **部署和调优推理服务的工程师**：想知道参数背后的机制，而不是逐个试；
- **做大模型应用和平台的工程师**：想知道长上下文为什么贵、请求为什么排队、工具调用为什么解析失败；
- **想读懂或贡献 vLLM 的开发者**：需要一张从概念到源码的地图；
- **做新模型或新硬件适配的工程师**：想知道改动应该停在哪一层。

不要求写过 CUDA，也不要求有分布式训练经验。具体见[前置要求](#前置要求)。

## 系列的整体主线

主线是把同一件事的范围逐步放大：先说清问题，再看一个实例怎样跑，再扩到多张卡、多个实例。这条线走完，再看请求、输出、模型和硬件这四种变化分别由系统的哪一部分承受；机制都讲完了，先用到线上，再对照另一个引擎，最后看单个引擎之上还要长出什么。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 250}}}%%
%% 图：全系列主线：七段、十八篇，从问题到一个实例，再到多个实例和各种变化
flowchart TB
    subgraph S1["一、问题与全景（01–03）"]
        direction LR
        P01["<b>01 难在哪</b><br/>• 一步读全部权重，出一个字<br/>• KV 随生成增长"]
        P02["<b>02 怎样衡量</b><br/>• TTFT、ITL、吞吐、Goodput<br/>• 压测怎样才能比"]
        P03["<b>03 vLLM 整体架构</b><br/>• 三层模块、三类进程<br/>• 控制面与数据面分离"]
        P01 --> P02 --> P03
    end
    subgraph S2["二、一个实例之内（04–08）"]
        direction TB
        P04["<b>04 从 messages 到 token</b><br/>• 对话和工具定义怎样拼成模型认识的格式"]
        subgraph CORE["每生成一步，这三件事都做一遍"]
            direction LR
            P05["<b>05 Scheduler</b><br/>• 这一步给谁算、算几个"]
            P06["<b>06 KV Cache</b><br/>• 中间结果放在哪<br/>• 怎样复用和回收"]
            P07["<b>07 GPU 执行</b><br/>• 上：让一步更短<br/>• 下：投机解码，让步数更少"]
            P05 --> P06 --> P07
        end
        P08["<b>08 从 token 到响应</b><br/>• 边生成边还原文本<br/>• 切出推理内容和工具调用"]
        P04 --> CORE --> P08
    end
    subgraph S3["三、往外扩（09–11）"]
        direction LR
        P09["<b>09 Multi-GPU</b><br/>• 一张卡装不下怎样切<br/>• DP / TP / PP / EP / CP"]
        P10["<b>10 PD 分离</b><br/>• 两个阶段拆到两组卡"]
        P11["<b>11 KV 分层与共享</b><br/>• 显存放不下的 KV 去哪<br/>• 多个实例怎样共用"]
        P09 --> P10 --> P11
    end
    subgraph S4["四、四种变化（12–15）"]
        direction TB
        subgraph REQ["每个请求都可能不同"]
            direction LR
            P12["<b>12 LoRA 与多模态</b><br/>• 各带各的 adapter<br/>• 各带各的图片"]
            P13["<b>13 采样与结构化输出</b><br/>• 同一批里各有各的输出要求"]
            P12 --> P13
        end
        subgraph DEP["实例启动时就定下"]
            direction LR
            P14["<b>14 模型形态的扩展</b><br/>• 新结构进来，改动停在哪一层"]
            P15["<b>15 硬件形态的扩展</b><br/>• 换芯片，核心代码怎样不动"]
            P14 --> P15
        end
        REQ --> DEP
    end
    subgraph S5["五、用到线上（16）"]
        P16["<b>16 线上调优</b><br/>• 从症状找到参数<br/>• 动之前算清代价"]
    end
    subgraph S6["六、对照另一个引擎（17）"]
        P17["<b>17 对照 SGLang</b><br/>• 同一个请求走另一套系统"]
    end
    subgraph S7["七、下一站（18）"]
        P18["<b>18 Serving Infra 的下一站</b><br/>• 从推理引擎到 AI Serving OS"]
    end
    S1 -- "先看一个实例怎样解决" --> S2
    S2 -- "一张卡、一个实例不够了" --> S3
    S3 -- "请求、模型、芯片会变" --> S4
    S4 -- "机制讲完了，怎样调好" --> S5
    S5 -- "哪些做法是 vLLM 特有的" --> S6
    S6 -- "单个引擎之上还要什么" --> S7
    classDef a fill:#f5f5f5,stroke:#616161
    classDef b fill:#eff9f4,stroke:#4b9477
    classDef c fill:#eef5ff,stroke:#5880b4
    classDef d fill:#fff8e1,stroke:#f9a825
    classDef e fill:#f3e5f5,stroke:#7b1fa2
    classDef f fill:#fbeee6,stroke:#b5651d
    class P01,P02,P03 a
    class P04,P05,P06,P07,P08 b
    class P09,P10,P11 c
    class P12,P13,P14,P15 d
    class P16 f
    class P17,P18 e
```

**说明**：

- **第一段**给出问题、指标和地图，后面每一篇都会用到；
- **第二段**跟着一个请求走。一头一尾是文本和 token 的互相转换，在 API Server 进程里完成；中间三篇是核心，调度、显存、执行每一步都在一起发生，下一节用一个例子走一遍。只关心引擎内部的读者可以先跳过 04，直接从 05 读起；
- **第三段**每一篇解决一种「不够」：显存不够、阶段互相干扰、KV 留不住；
- **第四段**看四种变化。请求和输出是每个请求都可能不同：各带各的 adapter、图片和输出要求，每一步都要处理；模型和硬件在实例启动时就定了，要在接口处隔开；
- **第五段**把前面的机制用到线上：指标变差了，怎样找到该动的参数。它要用到调度、显存、执行、多卡、LoRA 和结构化输出的知识，所以放在全部机制之后。急着排查线上问题的读者可以先读它，遇到不懂的机制再往回翻；
- **第六段**让同一个请求在 SGLang 里走一遍，分清哪些做法是 vLLM 特有的，哪些是引擎都要做的；
- **第七段**离开单个引擎，看一组实例之上还要什么，推理系统会往哪里走。

投机解码放在第二段，因为它不改变输出分布，只让同样的输出更快算出来；采样和结构化输出改变的是「输出什么」，所以放在第四段。08 也讲输出，但它不改变任何 token，只负责把 token 变回客户端认识的字段，每个请求都要经过，所以在第二段。

### 核心三篇怎样配合：5 个请求走完一步

请求进来时已经变成一串 token id（[《从 messages 到 token》](/messages-to-tokens-chat-template.html)）。vLLM 把推理做成一个循环，每转一圈叫**一步**。下图是其中一步：R0 刚进来，prompt 有 3 个 token；R1 到 R4 已经在生成，每个只需要算 1 个。为了画得下，每个 KV block 只有 4 格，vLLM v0.35.0 默认是 64 格。

![5 个请求、7 个 token 从调度到返回，走完一步](/img/in-post/deep-dive-into-vllm-one-step.svg)

**说明**：

- **① 调度**决定给谁算、算几个。7 个 token 里，R0 占 3 个，其余各 1 个（[《Scheduler》](/scheduler-batch-and-fairness.html)）；
- **② 显存**给新 token 找位置。R1 的 KV 放在 block 3 和 block 1，两个 block 不相邻也没关系（[《KV Cache》](/kv-cache-memory-core.html)）；
- **③ 执行**把 7 个 token 拼成一条，一次算完。同时处理 5 个请求，权重只读一遍（[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)）；
- **④ 采样**每个请求取最后一个 token 的结果，R0 的前两个 token 只为留下 KV（[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)）；
- **⑤ 返回**把 token 变回文本发给客户端（[《从 token 到响应》](/tokens-to-response-output-parsing.html)）。

后面讲机制时，会反复用到这个例子。

### 一个实例里住着什么

请求来来去去，有些东西却一直在。下图按进程和显存画出它们的位置，颜色表示活多久：

![一个 vLLM 实例里的对象：按所在进程和显存摆放，颜色表示活多久](/img/in-post/deep-dive-into-vllm-instance-objects.svg)

**说明**：

- **KV 池**一直都在，里面的 block 却借给一个个请求。它既有容量问题，又有公平问题；
- **调度结果**只活一步，所以每一步都重新决定，而不是请求进来时决定一次；
- **调度器和 Worker 在不同的进程里**，靠整数 block id 对上。调度器知道哪个 block 存了哪段内容，Worker 只知道去读写第几个 block。

每个对象由谁创建、谁能看见，完整的表在[《系列总结与通关自测》](/deep-dive-into-vllm-series-recap-and-self-test.html)的[「全系列的对象总表」](/deep-dive-into-vllm-series-recap-and-self-test.html#2-全系列的对象总表谁创建活在哪一侧活多久谁能看见)。

> [!NOTE] Java 经验参照：自己管一个定长的 KV 池
>
> KV 池这一行最容易被读成「一个对象池」，照着连接池或 ByteBuffer 池的经验看，大体不错：定长、预先分好、用引用计数判断谁还在用。两处不一样。第一，这里没有兜底：JVM 里池子不够还可以新分配，最坏是堆变大、GC 变久；KV 池是启动时就定下的，不够就只能把某个请求已经算出来的 KV 整个丢掉、以后重新算一遍（[《Scheduler》](/scheduler-batch-and-fairness.html)的抢占），代价是重复计算而不是停顿。第二，block 的内容有身份：两个请求的前缀相同，它们可以引用同一个 block，所以这个池既在回收内存又在当缓存（[《KV Cache》](/kv-cache-memory-core.html)的 prefix cache），「归还」之后 block 不一定立刻能被别人用，要等它作为缓存被逐出。

### 从一张卡往外扩

第三段的三篇，每一步都解决一个「不够」，也多出一种通信：

![从一张卡到多实例：每一步解决什么、怎样拆、多出什么通信](/img/in-post/deep-dive-into-vllm-scale-out.svg)

**说明**：

- **每张卡上有三样东西**：权重和 KV 一直占着显存；激活是前向时每一层算出的输出，只活一步，大小跟这一步算的 token 数成正比。vLLM 启动时先按最大的一步做一次 profiling，把激活的峰值预留出来，剩下的才切成 KV block，见下一张图的「KV 池容量」。
- **越往右，通信的次数越少、每次搬的数据越多**：多卡并行每层都要合并激活的部分和，一步里有上百次，每次只有 KB 到 MB；PD 分离一个请求传一次 KV，一次几百 MB；KV 分层只在命中时才搬 KV。

### 一个旋钮会影响哪些指标

系列里反复出现的量只有十来个，它们从硬件和模型规格出发，最后落到 Goodput。调任何一个参数，都是在这张图的某一处用力，代价出现在另一处：

```mermaid
%% 图：贯穿全系列的量与量依赖：从硬件与模型规格到 Goodput
flowchart TB
    HW["<b>给定量：硬件与模型规格</b><br/>• 每卡显存、HBM 带宽、算力<br/>• 层数、KV head 数、head_dim、dtype<br/>• 参数量与并行度"] --> W["<b>每卡权重</b><br/>• 参数量 ÷ 并行度<br/>• 每个 decode 步都要整读一遍"]
    HW --> KVT["<b>每 token 的 KV</b><br/>• 2 × 层数 × KV head × head_dim × 字节数<br/>• 再除以张量并行度"]
    W --> POOL["<b>KV 池容量（《KV Cache》）</b><br/>• 显存份额 − 权重 − 激活峰值 − CUDA Graph<br/>• 剩下的全部切成固定大小的 block"]
    KVT --> POOL
    POOL --> B["<b>并发上限（《Scheduler》《KV Cache》）</b><br/>• 池容量 ÷ 单请求的 KV，再被并发参数截一次<br/>• 前缀命中率越高，同样的池装得下越多请求"]
    B --> TSTEP["<b>一步的时间（《GPU 执行（上）》）</b><br/>• 权重读取是固定开销，被整批分摊<br/>• KV 读取随并发与上下文线性增长<br/>• 再加上这一步混进来的 prefill token"]
    KVT --> TSTEP
    W --> TSTEP
    BUD["<b>每步的 token 预算（《Scheduler》）</b><br/>• 一步最多处理多少 token<br/>• 一条长 prompt 要切成几步"] --> TSTEP
    TSTEP --> TPOT["<b>TPOT 与 ITL（《如何衡量》）</b><br/>• TPOT = 一步的平均时间 ÷ 一步得到几个 token<br/>• 新请求的 prompt 混进来，平均时间跟着变长<br/>• 混进大段 prompt 的那几步，就是 ITL 的 P99"]
    TSTEP --> THRU["<b>吞吐（《如何衡量》）</b><br/>• 并发 ÷ 一步的时间<br/>• 并发涨得比步时间快，吞吐才涨"]
    B --> THRU
    BUD --> TTFT["<b>TTFT（《如何衡量》）</b><br/>• 排队时间 + prefill 时间<br/>• 预算越小，切块越多、排队越久"]
    B --> TTFT
    TPOT --> GOOD["<b>Goodput（《如何衡量》）</b><br/>• 同时满足 TTFT 与 TPOT 的请求数<br/>• 全系列每个旋钮最终都落在这个数上"]
    TTFT --> GOOD
    THRU --> GOOD
    classDef given fill:#f5f5f5,stroke:#616161;
    classDef mid fill:#e3f2fd,stroke:#1565c0;
    classDef knob fill:#fff8e1,stroke:#f9a825;
    classDef out fill:#e8f5e9,stroke:#2e7d32;
    class HW given;
    class W,KVT,POOL,B,TSTEP mid;
    class BUD knob;
    class TPOT,THRU,TTFT,GOOD out;
```

**说明**：

- **给定量**：硬件与模型规格是外生的，一个实例启动后就不再变；全系列的算账都从这里出发，具体数字见[下文的版本与硬件基线](#版本与硬件基线)。
- **每卡权重**：它是 decode 每一步的固定成本——不管这一步服务 1 个还是 256 个请求，这些字节都要从 HBM 读一遍。整个系列「为什么要把请求批在一起」的理由只有这一条，推导在[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)。
- **每 token 的 KV**：每生成一个 token 就多出这么多，由模型结构（GQA / MLA 的 KV head 数）和 KV 的 dtype 决定，是[《KV Cache》](/kv-cache-memory-core.html)全篇在压缩的那个数。
- **KV 池容量**：权重、激活峰值和 CUDA Graph 都先从显存里扣，剩下的才是池子——所以[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)里多录几档 CUDA Graph，代价会出现在并发上。
- **并发上限**：这是整个系列的瓶颈量。它不是由并发参数决定的，而是由池容量除以单请求 KV 决定的，参数只是在它之上再压一道，见[《Scheduler》](/scheduler-batch-and-fairness.html)与[《KV Cache》](/kv-cache-memory-core.html)。
- **每步的 token 预算**：唯一同时作用在延迟两端的旋钮——调大它 prefill 切块变少（TTFT 降），但这一步变重（ITL 升），[《Scheduler》](/scheduler-batch-and-fairness.html)按这条取舍组织。
- **一步的时间**：权重读取被分摊、KV 读取不能分摊、prefill token 按单价累加，三项合起来就是这一步多久，[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)逐项往下压。
- **TPOT、吞吐与 TTFT**：三者都是「一步的时间」和「并发」的函数，所以不可能同时最优。平时一步给每个请求算出 1 个 token，所以 TPOT 就是一步的平均时间；投机解码一步能得到几个，TPOT 要再除以这个数，但这一步也会变长（[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)）。口径见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)，每个参数拿哪个换哪个，见[《线上调优》](/tuning-from-symptoms-to-parameters.html)。
- **Goodput**：全系列的终点。多卡（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）改的是「给定量」里的并行度，PD 分离（[《PD 分离》](/prefill-decode-disaggregation.html)）把 prefill 那一项从 decode 实例的步时间里整个拿掉，走的都还是这条链。

## 两个贯穿全系列的例子

机制和算账需要的尺度不同，所以各用一个例子：

| 例子 | 设定 | 用来看什么 |
|---|---|---|
| **小批次** | 5 个请求、7 个 token，每个 block 4 格 | 数据怎样排、怎样移动，每个数都能手算<br/>和[《算子开发》](/operator-development-from-kernel-to-engine.html)用的是同一批数据 |
| **真实负载** | Llama-3-70B，8 张 H100，张量并行；prompt 2050 token（其中 2000 是公共的 system prompt），生成 300 token | 时间、显存和并发的量级 |

Table: 两个贯穿全系列的例子

真实负载的几个数，后面各篇会不断用到：

| 量 | 数值 | 怎样算 |
|---|---|---|
| 每张卡的权重 | 约 17.6 GB | 约 141 GB ÷ 8 |
| 每个 token 的 KV | 320 KiB，每张卡 40 KiB | 80 层 × 8 个 KV 头 × 128 维 × K 和 V × 2 字节 |
| 一个请求的 KV | 约 734 MiB | 2350 token × 320 KiB |
| 每张卡的 KV 池 | 约 50 GiB（54 GB） | 80 GB − 权重 − 激活、CUDA Graph 等 |
| 能同时放下的请求 | 约 550 个 | 50 GiB ÷（734 MiB ÷ 8） |

Table: 真实负载的几个基本数字（估算）

## 章节结构与分章导读

### 第一段：问题与全景

**01 [《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)**

> **LLM 推理和传统的「一次输入、一次输出」有什么不同？[^q1]**

生成一个 token 要把全部权重读一遍，中间状态还越积越多。这一篇从这两点推出后面所有的问题。

**02 [《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)**

> **用哪些指标判断系统好不好？怎样压测，结果才能比？[^q2]**

从一个请求等了多久，讲到很多请求的分位数，再到整个系统每秒做完多少、其中多少算数。最后用 `vllm bench` 实际量一次。

**03 [《vLLM 整体架构》](/vllm-architecture-overview.html)**

> **vLLM 由哪些模块和进程组成，做决定的部分和做计算的部分怎样分开，一个请求怎样穿过它们？[^q3]**

全系列的地图，相当于 vLLM 的概要设计。先讲 vLLM 的目标和五条设计理念，再用 4+1 视图看同一批模块：各管什么、跑在哪个进程、代码在哪、怎样部署，最后跟着一个请求走完全程。

### 第二段：一个实例之内

**04 [《从 messages 到 token》](/messages-to-tokens-chat-template.html)**

> **一个带对话和工具定义的请求，怎样变成引擎看到的那串 token？[^q4]**

讲 chat template 怎样把对话拼成模型训练时的格式，以及模板配错时会怎样。「工具从不被调用」「模型停不下来」多半出在这里。

**05 [《Scheduler》](/scheduler-batch-and-fairness.html)**

> **GPU 这一步给哪些请求算、各算多少？[^q5]**

用上一节的五个请求走完 7 步，讲 Continuous Batching、Chunked Prefill 和 Token Budget，以及 KV 不够时谁进不来、谁要让出来。

**06 [《KV Cache》](/kv-cache-memory-core.html)**

> **算过的中间结果放在哪里，怎样复用，什么时候释放？[^q6]**

讲分 block 管理、前缀缓存、混合注意力模型的 KV，以及怎样让 KV 变小。

**07 [《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)、[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)**

> **要算的 token 已经定了，怎样算得更快？[^q7]**

总延迟 = 单步耗时 × 步数。上篇看一步的时间花在哪，再逐项缩短：异步调度、CUDA Graph、FlashAttention 与算子融合、低精度。下篇用投机解码减少步数，讲它怎样牵动调度预算、KV 和采样。

**08 [《从 token 到响应》](/tokens-to-response-output-parsing.html)**

> **输出的 token 怎样变成 `content`、`reasoning` 和 `tool_calls`？[^q8]**

讲怎样边生成边还原文本，哪些 token 到了还不能发，思考和工具调用怎样切出来，格式写坏了会怎样。

### 第三段：往外扩

**09 [《Multi-GPU》](/multi-gpu-scaling-strategies.html)**

> **一张卡装不下，或者不够快，该怎样切？[^q9]**

讲 DP、TP、PP、EP、CP 五种并行各切什么、要传多少、怎样组合。MoE 模型的部署也在这一篇。

**10 [《PD 分离》](/prefill-decode-disaggregation.html)**

> **为什么要把读 prompt 和生成放到两组卡上？KV 怎样交过去？[^q10]**

讲两个阶段为什么互相干扰，计算怎样拆、KV 怎样交接、两组实例怎样协同，vLLM 各实现到哪一步，什么时候不值得拆。

**11 [《KV 分层与共享》](/tiered-and-shared-kv-cache.html)**

> **显存留不住的 KV 放到哪里？取回来比重算快吗？[^q11]**

讲 CPU 内存、磁盘、远端各适合放什么，vLLM 怎样取回，多个实例怎样共用同一段前缀。

### 第四段：四种变化

前两篇讲**每个请求都可能不同**的变化：带什么进来、要什么样的输出。后两篇讲**实例启动时就定下**的变化：换模型、换芯片。

**12 [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)**

> **同一批请求各用各的 LoRA、各带各的图片，还能一起算吗？[^q12]**

「一个模型、一份权重、一串 token」的假设不再成立。这一篇看它在哪里被打破，又怎样补上。

**13 [《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)**

> **同一批请求各有各的采样参数，有的还要求输出合法 JSON，在哪里处理？[^q13]**

「每个请求一行 logits、按同一套规则采样、不看历史、每个 token 都能选」的默认约定不再成立。这一篇看采样怎样逐行按参数处理，历史怎样按槽位记下来，语法约束怎样变成每一步的掩码，以及它为什么会影响调度。

**14 [《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)**

> **一种新结构的模型进来，要改 vLLM 的哪几层？[^q14]**

按三层讲：模型层怎样找到模型类、装进权重，运行时层怎样按规格管理状态，算子层怎样换 kernel。再用 DeepSeek V3 和 V4 走一遍这三层，最后排成接入一个新模型的步骤。

**15 [《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)**

> **换一种芯片，怎样不改调度和 KV 管理？[^q15]**

讲 `Platform` 抽象，树外插件有哪些、怎样接入，以及哪些性能特性无法靠抽象抹平。

### 第五段：用到线上

**16 [《线上调优》](/tuning-from-symptoms-to-parameters.html)**

> **指标变差了，怎样找到该动的参数？代价会出现在哪里？[^q16]**

讲一个请求会碰到的四道限制、一张排查图、六笔取舍的账，以及上线后的看板和告警。

### 第六段：对照另一个引擎

**17 [《vLLM 与 SGLang》](/vllm-vs-sglang.html)**

> **同一个请求在 SGLang 里走哪条路，差别来自哪里？[^q17]**

把前面的分析方法用到第二个系统上，分清哪些差别来自设计出发点，哪些只是功能先后。

### 第七段：下一站

**18 [《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html)**

> **推理系统会从推理引擎演化成一个 AI Serving OS 吗？[^q18]**

推理系统正在从推理引擎走向 AI Serving OS：管理的对象从一个个请求，变成长期运行的 Agent 任务。对照操作系统的职责（分配资源、管理内存、调度与隔离、故障恢复），逐项看今天做到了哪、vLLM 在什么位置、还差什么。

**19 [《系列总结与通关自测》](/deep-dive-into-vllm-series-recap-and-self-test.html)**：不讲新内容。把十八篇压成一张表，再用一组跨篇的题检验能不能连起来用。

## 贯穿全系列的源码阅读线

读源码可以顺着一个请求走，每一篇负责其中一段：

| 走到哪里 | 在哪个进程 | 主要目录 | 哪一篇 |
|---|---|---|---|
| 收到 HTTP 请求，变成 token id | API Server | `vllm/entrypoints/`、`vllm/renderers/` | [《从 messages 到 token》](/messages-to-tokens-chat-template.html) |
| 交给引擎进程 | API Server → EngineCore | `vllm/v1/engine/` | [《vLLM 整体架构》](/vllm-architecture-overview.html) |
| 选出这一步要算的请求 | EngineCore | `vllm/v1/core/sched/` | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| 找前缀、分配 block | EngineCore | `vllm/v1/core/` | [《KV Cache》](/kv-cache-memory-core.html) |
| 广播给每张卡 | EngineCore → Worker | `vllm/v1/executor/` | [《Multi-GPU》](/multi-gpu-scaling-strategies.html) |
| 准备输入，执行模型 | Worker | `vllm/v1/worker/`、`vllm/v1/attention/` | [《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html) |
| 模型本身的代码 | Worker | `vllm/model_executor/` | [《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html) |
| 采样 | Worker | `vllm/v1/worker/gpu/sample/`、`vllm/v1/worker/gpu/states.py` | [《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html) |
| KV 送出去、取回来 | EngineCore 与 Worker | `vllm/distributed/kv_transfer/`、`vllm/v1/kv_offload/` | [《PD 分离》](/prefill-decode-disaggregation.html)<br/>[《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| token 变回文本和字段 | API Server | `vllm/v1/engine/`、`vllm/parser/` | [《从 token 到响应》](/tokens-to-response-output-parsing.html) |

Table: 顺着一个请求读源码，各段在哪个目录、哪一篇

## 前置要求与说明

### 前置要求

- 了解 Transformer 的结构，会算参数量、KV Cache 的大小，知道 GQA 和 MLA 对 KV 的影响；
- 了解 PyTorch 的基本概念：张量、CUDA stream、`torch.compile` 大致在做什么；
- 能读 Python，能在大型代码库里顺着 import 找到定义。

不要求：

- 写过 CUDA 或 Triton。kernel 内部怎样写，见[《GPU Kernel 工程》](/gpu-kernel-engineering.html)和[《算子开发》](/operator-development-from-kernel-to-engine.html)；
- 了解集合通信的内部实现。用到时会给出需要的结论；
- 有分布式训练经验。

### 版本与硬件基线

- **源码**：全系列用 **vLLM v0.35.0**（tag `4cc0dd4`，2026-12-08）。文中的路径、类名和函数名都以它为准；
- **如果你手上是 v0.27.1（2026-08-11）前后的旧版本，最需要注意的变化**：
  - **执行侧换了实现**：v0.35.0 删除了 `vllm/v1/worker/gpu_model_runner.py`，执行代码都在 `vllm/v1/worker/gpu/` 下；
  - **调度**：已经占着 KV block 的等待请求进入单独的队列，优先于普通等待请求；
  - **前缀缓存**：sha256 类哈希默认就有固定的起始值，不必再设 `PYTHONHASHSEED`；
  - **默认值**：每步的 token 预算 `max_num_batched_tokens`，在线服务在 160 GB 及以上显存的卡上默认 16384，在 H100（80 GB）上仍是 8192；
  - **KV 池大小**：在 NVIDIA 和 AMD 的卡上，预热后按实测剩余的显存来定，`gpu_memory_utilization` 默认是 1.0，不再是 0.92；
- **硬件**：默认 **H100 SXM**，80 GB 显存，带宽约 3.35 TB/s，BF16 约 989 TFLOPS。没有注明「实测」的时间都是估算，用来看量级；
- **模型**：算账以 Llama-3-70B 为主，MoE 和 MLA 以 DeepSeek-V3 为例，新结构另看 DeepSeek V4；
- **对照引擎**：**SGLang v1.0.1**（tag `48602b7`，2026-12-22）。

本系列只讲文本生成。图像和视频生成的推理没有 KV Cache，瓶颈也不同，见[《多模态与生成模型的推理基础设施》](/diffusion-model-inference-infrastructure.html)。

## 最终目标

vLLM 的版本会变，类名也会变，但分析方法不变。遇到一个新技术，先问三个问题：

1. 它让哪个量变小了：每步的时间、每个 token 的 KV，还是通信的次数？
2. 代价转移到了哪里？
3. 它落在哪个进程、哪个对象上？

三个问题都答得出，就能判断它适不适合手上的负载，也能很快在源码里找到它。

[^q0]: 因为生成是逐 token、带状态、长度未知的。每一步要读一遍全部权重，却只给每个请求算一个 token，所以必须把很多请求放在一起算，这带来了**调度**；每个请求都要保留全部历史的 KV，而且一直在增长，这带来了**显存管理**；模型装不下一张卡，或者一个实例不够用，这带来了**通信**；多轮对话和公共前缀可以复用，这带来了跨请求、跨实例的**状态管理**。后一个问题都是前一个解决办法的结果。详见[系列的整体主线](#系列的整体主线)。
[^q1]: 三点不同。**逐步执行**：一个请求要跑几百步，每一步的批次组成都在变。**带状态**：KV Cache 随生成增长，Llama-3-70B 每个 token 320 KiB，一个 2050 + 300 token 的请求约 734 MiB。**两种负载混在一起**：读 prompt 时瓶颈在算力，生成时瓶颈在显存带宽。目标也不同：不是批次越大越好，而是在延迟达标的前提下服务更多请求。详见[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)。
[^q2]: 单个请求看首字延迟 TTFT 和逐字间隔 ITL；很多请求看分位数，P99 说明最慢的那部分人；整个系统看 Goodput，也就是每秒有多少请求同时满足各项延迟目标。吞吐上涨时 Goodput 可能下降。压测要固定长度分布、到达方式、缓存冷热和请求数，并且测一组请求速率，结果才能比。详见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)。
[^q3]: 分三层，对应三类进程：API Server 做文本和 token 的转换，EngineCore 里的 Scheduler 做决定，每张卡一个 Worker 执行。前两层是控制面，只处理 id 和数量；Worker 是数据面，权重、激活和 KV Cache 从不离开它。请求先经 ZMQ 进入 EngineCore，每一步的调度结果再经共享内存广播给 Worker。对象分成请求、调度、显存、模型四类，调度器和 Worker 靠请求编号和整数 block id 对上。详见[《vLLM 整体架构》](/vllm-architecture-overview.html)。
[^q4]: 在 API Server 进程里分几步：校验参数，把消息整理成模板认识的形式，用模型自带的 chat template 拼成训练时的格式，再分词；有图片时把一个占位换成 N 个。引擎只看到最后那串 token id。模板配错时多半不报错：返回 200，但工具从不被调用，或者模型停不下来。用 `POST /tokenize` 可以看到渲染结果。详见[《从 messages 到 token》](/messages-to-tokens-chat-template.html)。
[^q5]: 每一步有一个 token 预算。先给正在运行的请求，正在生成的各算 1 个；剩下的预算给等待队列里的请求读 prompt，长 prompt 分几步读完。还要满足两个条件：同时运行的请求数不超过上限，KV block 够用。block 不够时，先到先服务的策略会让最晚到的请求退出，释放它的 block，以后重算。详见[《Scheduler》](/scheduler-batch-and-fairness.html)。
[^q6]: 放在显存里，切成固定大小的 block（v0.35.0 默认 64 个 token），用多少拿多少，不要求相邻。写满的 block 按内容登记哈希，前缀相同的请求直接共用。请求结束或被抢占时归还；归还的 block 仍可命中，直到被新请求占用。详见[《KV Cache》](/kv-cache-memory-core.html)。
[^q7]: 分两类。**让每一步更短**：CUDA Graph 省掉逐个下发 kernel 的开销，融合减少中间结果的读写，低精度减少要读的字节。**让步数更少**：投机解码先猜几个 token，再一次验证，输出分布不变。并发很高、算力不再空闲时，投机解码的收益会消失。详见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)和[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)。
[^q8]: 也在 API Server 进程里。先把新 token 增量还原成文本，再由 reasoning parser 切出 `reasoning`，tool parser 切出 `tool_calls`，其余是 `content`。tool parser 认的格式必须和模板教的一致；模型把格式写坏时不会报错：非流式请求的内容原样退回 `content`、`tool_calls` 为空，流式请求可能已经发出了一部分。要格式有保证，得在采样时加约束。详见[《从 token 到响应》](/tokens-to-response-output-parsing.html)。
[^q9]: 看缺什么。装得下、要更多吞吐，用 DP（Data Parallelism）复制整份模型。装不下、或者单个请求不够快，用 TP（Tensor Parallelism）把每一层切开，每层多两次 All-Reduce；一台机器装不下，用 PP（Pipeline Parallelism）按层分成 Stage；MoE 用 EP（Expert Parallelism）把 Expert 分到各卡，每张卡只存、只读自己那几个；长上下文还可以用 CP（Context Parallelism）分担 prompt 的计算或 KV 的存储。详见[《Multi-GPU》](/multi-gpu-scaling-strategies.html)。
[^q10]: 读长 prompt 会拉长这一步，让正在生成的请求卡顿；两个阶段的瓶颈不同，适合的批次和卡数也不同。拆开后，prefill 实例算完把 KV 传给 decode 实例，一个请求传一次，确认收到后才能释放。prompt 短、负载低或网络慢时，不值得拆。详见[《PD 分离》](/prefill-decode-disaggregation.html)。
[^q11]: 可以放到 CPU 内存、磁盘或远端。Llama-3-70B、8 张 H100、2000 token 的前缀，重算约 89 ms；从 CPU 取约 1.3 ms，从 50 GB/s 的远端内存取约 13 ms，从 7 GB/s 的单块 SSD 取约 94 ms。很短的前缀会输在查索引、建连接的固定开销上。详见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。
[^q12]: 能。LoRA 用一个 kernel 处理全批，按行号取各自 adapter 的权重，adapter 放在预先分好的槽位里；图片先由 encoder 单独算成 embedding，再盖到占位 token 的位置上。两者都要把 adapter 名或图片哈希写进 block hash，否则会错误地共用 KV。代价分别是固定占用的显存，和图片 token 的 KV。详见[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)。
[^q13]: 都在采样这一步。温度、top-p 等写在每个请求固定的槽位里，每一行按映射去取，一次处理全批；语法约束编译后，每一步给出一张掩码，把不合法的 token 屏蔽掉。它们会影响调度，是因为语法没编译好之前请求不能开始，掩码又取决于上一步选出的 token。详见[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)。
[^q14]: 看差异有多深。只是层的组合不同，先试 Transformers backend，不行再写一个模型类、注册就行；注意力的状态形式变了（例如 MLA、Mamba），KV 管理也要跟着变，这一类最费事；计算方式变了，要加专门的 kernel。模型用 `SupportsLoRA`、`SupportsPP` 这样的协议声明能力，引擎据此决定能开哪些功能。详见[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)。
[^q15]: 核心代码只问「有没有这个能力」，不问「是什么芯片」。设备差异集中在 `Platform`、Worker、attention 后端和 kernel 里，平台在每个进程启动时探测出来，插件优先；树外插件通过 entry point 注册，主仓库缺扩展点的地方只能打补丁。性能特性抹不平，例如 CUDA Graph，只能各平台各自实现。详见[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)。
[^q16]: 先把指标拆开：TTFT 拆成排队和读 prompt；ITL 分均值和 P99，均值高说明每一步都太重，只有 P99 高多半是抢占，或者混进了大段 prompt。再看碰到了哪道限制：入口、名额、每步预算、KV 池，只有调碰到的那一道才有用。每个参数都是拿一个指标换另一个：`max_num_batched_tokens` 和 `max_num_seqs` 调大，一步多装东西，吞吐上升，这一步也变长。详见[《线上调优》](/tuning-from-symptoms-to-parameters.html)。
[^q17]: 四处不同：vLLM 一个调度器指挥各卡，SGLang 每张卡跑一份同样的调度器；vLLM 用一个 token 预算混合两种请求，SGLang 先 prefill 后 decode；vLLM 按 block hash 复用前缀，SGLang 用基数树；PD 分离时 vLLM 靠外部代理，SGLang 自带队列和网关。前三处来自设计出发点，不容易趋同。详见[《vLLM 与 SGLang》](/vllm-vs-sglang.html)。
[^q18]: 会，而且已经在发生，但不会是一个大一统的系统，而是引擎加一组集群组件，靠接口拼起来。按负载扩缩、按 KV 命中选实例已经可用；KV 的使用意图、按任务调度、断了接着写都有了第一版；还差统一的任务对象、全局的状态管理和通用的接口。vLLM 引擎相当于单机内核，集群层由 vLLM Router、AIBrix 或 llm-d、Dynamo 承担。详见[《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html)。
