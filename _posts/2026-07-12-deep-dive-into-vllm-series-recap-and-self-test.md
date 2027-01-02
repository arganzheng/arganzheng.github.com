---
layout: post
series: deep-dive-into-vllm
title: "大模型推理系统揭秘（19）：系列总结与通关自测"
subtitle: "Deep Dive into vLLM: Series Recap and Final Self-Test"
tags: [AI, AI-Infra, Inference]
catalog: true
date: 2026-07-12 20:00:00
updated: 2027-01-02
---

十八篇正文（07 分上、下两篇）回答了一个问题：**一个生成请求，为什么会牵动计算、显存、调度、通信和状态管理，vLLM 又怎样把它们组织起来**。本文不讲新内容，只做三件事：

1. 每篇压成一段结论、几个数字和一个常见误解；
2. 把散在各篇里的线索串起来，看同一个请求、同一份 KV 在各篇里各经历了什么；
3. 给一套自测。各篇末尾的自测检验这一篇读懂了没有，这里检验十八篇能不能连起来用。

> **读完这十八篇，应该能回答哪些问题？[^q0] 哪些数字要能脱口而出？[^q1] 怎样判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

主线是把同一件事的范围逐步放大：先说清问题，再看一个实例怎样跑，再扩到多张卡、多个实例；然后看请求、输出、模型和硬件这四种变化各由哪一部分承受；机制讲完，先用到线上，再对照另一个引擎，最后看单个引擎之上还要什么。下图和[总纲的主线图](/deep-dive-into-vllm.html#系列的整体主线)是同样的七段，方框里换成了每篇的结论：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 250}}}%%
%% 图：全系列的七段主线，每个方框是那一篇的结论
flowchart TB
    subgraph S1["一、问题与全景（01–03）"]
        direction LR
        P01["<b>01 难在哪</b><br/>• 步数未知，KV 越积越多<br/>• 读 prompt 和生成瓶颈相反"]
        P02["<b>02 怎样衡量</b><br/>• 只数按时做完的：Goodput"]
        P03["<b>03 vLLM 整体架构</b><br/>• 控制面传 id<br/>• 数据面管张量"]
        P01 --> P02 --> P03
    end
    subgraph S2["二、一个实例之内（04–08）"]
        direction TB
        P04["<b>04 从 messages 到 token</b><br/>• 模板按训练时的格式拼<br/>• 逐个 token 相同才能复用 KV"]
        subgraph CORE["每生成一步，这三件事都做一遍"]
            direction LR
            P05["<b>05 Scheduler</b><br/>• 调度的单位是 token"]
            P06["<b>06 KV Cache</b><br/>• 用多少分多少<br/>• 写满的 block 才能复用"]
            P07["<b>07 GPU 执行</b><br/>• 四种办法缩短一步<br/>• 投机解码减少步数"]
            P05 --> P06 --> P07
        end
        P08["<b>08 从 token 到响应</b><br/>• 不能确定的先不发<br/>• 格式要靠采样时约束"]
        P04 --> CORE --> P08
    end
    subgraph S3["三、往外扩（09–11）"]
        direction LR
        P09["<b>09 Multi-GPU</b><br/>• 装得下就复制，装不下就切"]
        P10["<b>10 PD 分离</b><br/>• 去掉干扰，多一次 KV 交接"]
        P11["<b>11 KV 分层与共享</b><br/>• 取回比重算快才值得存"]
        P09 --> P10 --> P11
    end
    subgraph S4["四、四种变化（12–15）"]
        direction TB
        subgraph REQ["每个请求都可能不同"]
            direction LR
            P12["<b>12 LoRA 与多模态</b><br/>• 一个 kernel 处理全部 adapter<br/>• 图片贵在 KV"]
            P13["<b>13 采样与结构化输出</b><br/>• 参数按槽位存，逐行生效"]
            P12 --> P13
        end
        subgraph DEP["实例启动时就定下"]
            direction LR
            P14["<b>14 模型形态的扩展</b><br/>• 改动停得越靠上越便宜"]
            P15["<b>15 硬件形态的扩展</b><br/>• 核心代码只问能力，不问芯片"]
            P14 --> P15
        end
        REQ --> DEP
    end
    subgraph S5["五、用到线上（16）"]
        P16["<b>16 线上调优</b><br/>• 先找碰到了哪道限制<br/>• 再动管那道的参数"]
    end
    subgraph S6["六、对照另一个引擎（17）"]
        P17["<b>17 对照 SGLang</b><br/>• 一个调度器加 block<br/>• N 个调度器加树"]
    end
    subgraph S7["七、下一站（18）"]
        P18["<b>18 Serving Infra 的下一站</b><br/>• 管理的对象从请求变成任务"]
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

全系列可以归成一句话：**LLM Serving 就是在延迟目标之下，持续协调请求、token、算力和 KV；vLLM 引擎负责把一个实例里的这件事做好。**

### 1. 十八篇各回答什么

| 篇 | 回答的问题 | 一句话结论 |
|---|---|---|
| [01 为什么 LLM Serving 难](/why-llm-serving-is-hard.html) | 为什么不能沿用「一次前向、一次返回」？ | 步数事先不知道，KV 一直占到请求结束；必须很多请求一起算，但 batch 受延迟目标和显存限制 |
| [02 如何衡量 LLM Serving](/how-to-measure-llm-serving.html) | 用哪些指标判断好坏，压测怎样才能比？ | 一个请求看 TTFT 和 ITL，很多请求看分位数，整个系统看 Goodput |
| [03 vLLM 整体架构](/vllm-architecture-overview.html) | 有哪些模块和进程，做决定的和做计算的怎样分开？ | 三层对应三类进程；过界的是 `SchedulerOutput` 和 `ModelRunnerOutput`，传 id，不传张量 |
| [04 从 messages 到 token](/messages-to-tokens-chat-template.html) | 对话和工具怎样变成 token，怎样拼才能复用 KV？ | chat template 按训练时的格式拼文本；历史每一轮重拼，逐个 token 相同才能复用 |
| [05 Scheduler](/scheduler-batch-and-fairness.html) | GPU 这一步给谁算、各算几个？ | 先服务 running，再接纳 waiting，直到 token 预算、名额或 KV block 用尽 |
| [06 KV Cache](/kv-cache-memory-core.html) | 中间结果放在哪，怎样复用，何时释放？ | 按 block 分页，写满的 block 按内容哈希复用，空闲的 block 按 LRU 淘汰 |
| [07 GPU 执行（上）](/gpu-execution-kernels-and-graphs.html) | 要算的 token 定了，怎样让一步更短？ | 一步里有四种浪费，各有对策；64 个请求的一步能从 14.7 ms 压到 7.2 ms，步数不变 |
| [07 GPU 执行（下）](/gpu-execution-speculative-decoding.html) | 怎样让步数更少，输出又不变？ | 投机解码先猜 K 个，一次验证；调度预算、KV 和采样都要配合，请求多时不划算 |
| [08 从 token 到响应](/tokens-to-response-output-parsing.html) | token 怎样变成 `content`、`reasoning`、`tool_calls`？ | 边生成边还原，不能确定的先不发；格式要在采样时保证 |
| [09 Multi-GPU](/multi-gpu-scaling-strategies.html) | 一张卡不够时怎样切，代价是什么？ | 装得下就复制（DP），装不下就切（TP、PP、EP、CP）；通信越频繁，卡要放得越近 |
| [10 PD 分离](/prefill-decode-disaggregation.html) | 读 prompt 和生成为什么要分开，KV 怎样交接？ | 两个阶段不再互相干扰，代价是多一次交接，池子也不再共享 |
| [11 KV 分层与共享](/tiered-and-shared-kv-cache.html) | 显存留不住的 KV 放哪，取回比重算快吗？ | 从 CPU 和 RDMA 远端取都比重算快；单块 SSD 和重算差不多 |
| [12 请求形态的扩展](/request-shapes-multi-lora-and-multimodal.html) | 各带 LoRA、各带图片的请求怎样一起算？ | LoRA 靠预分配的槽位和一个 kernel；图片靠占位 token 和独立的 encoder 预算；两者都要改 block hash |
| [13 输出形态的扩展](/output-shapes-sampling-and-structured-output.html) | 采样参数、JSON 约束各不相同时在哪里生效？ | 采样参数改概率，结构化输出改哪些 token 能选；都牵动调度器和 Model Runner |
| [14 模型形态的扩展](/model-shapes-registration-kv-specs-and-kernels.html) | 新模型进来，改动停在哪一层？ | 改「算什么」停在模型层，改「状态长什么样」到运行时层，改「怎么算」到算子层；运行时层最贵 |
| [15 硬件形态的扩展](/hardware-shapes-platform-and-plugins.html) | 换芯片时，核心代码怎样不动？ | 核心只依赖抽象能力，`Platform` 负责派发，插件在仓库外独立演进 |
| [16 线上调优](/tuning-from-symptoms-to-parameters.html) | 指标变差了，该动哪个参数？ | 先判断碰到了入口、名额、每步预算、KV 池中的哪一道，再动管它的参数 |
| [17 vLLM 与 SGLang](/vllm-vs-sglang.html) | 同一个请求在另一套系统里怎样走？ | vLLM 是一个调度器加 block，SGLang 是 N 个相同的调度器加树；按工作负载选，不按 benchmark 选 |
| [18 Serving Infra 的下一站](/from-inference-engine-to-ai-serving-os.html) | 推理系统会变成 AI Serving OS 吗？ | 会，而且已经开始；它由引擎和一组集群组件拼成，vLLM 引擎相当于单机内核 |

Table: 十八篇各回答的问题与结论

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：每篇一段结论、最多三条必记、一个常见误解 |
| 三 | 贯穿全系列的线索：一个请求的五笔账，对象总表，以及四条反复出现的线 |
| 四 | 常见误区：跨篇的、会影响决策的十二条 |
| 五 | 通关自测：判断与计算 10 题、跨篇综合 5 题、面试题 8 题、掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

没有特别说明时，数字都来自贯穿全系列的例子：Llama-3-70B，8 张 H100，TP=8，prompt 2050 个 token，生成 300 个。

**第一段：问题与全景（01–03）**

### 1. 第一篇：为什么 LLM Serving 比传统 DL 推理难？

难点不在模型大，而在服务的对象变了：从一次算完的前向，变成步数未知、状态越积越多的生成过程。读 prompt 卡在计算，逐个生成卡在读显存，两者却共用一批卡。很多请求一起算才划算，可是 batch 又受延迟目标和显存限制。

- **KV**：每个 token 320 KiB（每层 4 KiB），这个请求结束时共 734 MiB。
- **一步的下界**：每张卡要读 17.6 GB 权重，至少 5.3 ms；读 2050 个 token 的 prompt，计算至少 37 ms。
- **batch 的收益**：一步的请求从 1 个加到 64 个，下界只从 5.3 ms 涨到 7.1 ms，产出约 48 倍。

**常见误解**：「难是因为参数多」。参数多只让每一步更慢，难的是服务的过程变了。

### 2. 第二篇：如何衡量一个 LLM Serving 系统

一个请求有两种等待：第一个字看 TTFT，后面的字看 ITL。TPOT 是 ITL 的平均，会盖住卡顿。很多请求放在一起看分位数，整个系统看 Goodput：每秒有多少请求同时满足各项延迟目标。带宽利用率和 MFU 用来找原因，不用来下结论。

- **公式**：TPOT = (E2E − TTFT) ÷ (N − 1)。例子里 TTFT 300 ms，其中排队 189 ms，读 prompt 98 ms。
- **吞吐涨，Goodput 可能掉**：新请求都命中前缀时，一步的请求从 128 加到 256，吞吐多 42%，TPOT 从 13.5 ms 变成 19.1 ms；目标是 15 ms 时，Goodput 从接近 100% 掉到 0。
- **压测固定四样**：输入输出长度、到达方式、前缀缓存冷热、请求数；要测一组请求速率。

**常见误解**：「GPU 利用率 95% 说明系统高效」。它只说明有 kernel 在跑；生成时卡在读显存，算力只用一成左右是正常的。

### 3. 第三篇：vLLM 设计理念与整体架构

vLLM 有五条设计理念：像操作系统管内存那样管显存；不让 GPU 等 CPU；调度任务统一抽象成 token 数；控制面与数据面分离；核心稳定，变化留在接口后面。落到架构上，API Server 管文字，EngineCore 做决定，Worker 做计算。控制面在 CPU 上，只处理 request id、token id、block id；数据面在 GPU 上，处理权重、激活和 KV。模型和硬件可以做成插件，Executor、KVConnector、Attention Backend 等可以在启动时指定实现类。

- **进程数**：EngineCore 的个数等于 DP 份数，每个带 TP × PP 个 Worker；单卡时 Worker 就在 EngineCore 进程里。
- **两个 id**：request id 对上两边的请求，block id 对上账本和显存。Worker 不知道前缀有没有命中。
- **CPU 不拖慢 GPU**：GPU 算这一步时，CPU 已经排好下一步。前提是 CPU 排一步比 GPU 算一步快。

**常见误解**：「用不用 Ray 是两种执行模型」。`RayExecutorV2` 继承 `MultiprocExecutor`，只换了拉起 Worker 的方式。

**第二段：一个实例之内（04–08）**

### 4. 第四篇：从 messages 到 token：chat template 与请求渲染

请求在 API Server 进程里校验、套模板、分词，引擎只收到 token id。chat template 随模型权重发布，规定训练时的对话格式：轮次用什么标记、工具写在哪里。vLLM 只负责找到它、套上它。

- **工具很占地方**：Qwen2.5 的例子共 232 个 token，1 个工具占 132 个，还排在最前面。
- **复用 KV**：同一段对话的三次请求是 166、211、232 个 token，第三次复用 192 个，只算 40 个。
- **查模板**：用 `POST /tokenize` 看拼出来的 token。

**常见误解**：「模板配错会报错」。多数返回 200，只是工具从不被调用、答非所问或停不下来。

### 5. 第五篇：Scheduler：GPU 这一轮到底给谁用？

Scheduler 没有 prefill 阶段和 decode 阶段，只决定这一步给每个请求推进几个 token。先服务 running，再按 FCFS 接纳 waiting，直到 token 预算、`max_num_seqs` 或 KV block 用尽。Continuous Batching、Chunked Prefill、投机解码，都是「推进几个 token」取了不同的值。

- **切长 prompt**：32K 的 prompt、预算 8192、64 个 decode：切成 5 步，每步约 0.37 秒；不切要停约 1.5 秒。
- **并发上限常常是 KV**：每张卡 50 GiB 的 KV 池最多同时放 553 个例子里的请求，先于 `max_num_seqs` 的 1024 碰到。
- **抢占是重算**：running 里有请求缺 block 时，抢占队尾那个，`num_computed_tokens` 清零，放回等待队列。

**常见误解**：「新请求进不来就会抢占别人」。waiting 分不到 block 只是停止接纳，抢占只由 running 里缺 block 的请求触发。

### 6. 第六篇：KV Cache：LLM Serving 的第一号内存问题

按最坏情况预留连续显存，旧系统里真正有用的 KV 只占 20.4%–38.2%。vLLM 把 KV 切成固定大小的 block，用多少分多少。写满的 block 按链式哈希登记，前缀相同的请求共用；没人用的 block 按 LRU 淘汰。混合注意力的模型按层分成几个 KV cache group，共用一个 `BlockPool`。

- **block**：`block_size` 64，每张卡一个 block 2.5 MiB。2000 token 的 system prompt 有 31 个写满的 block，这部分不用再算。
- **让 KV 变小**：64 个头各存一份是 2.5 MiB / token，GQA-8 是 320 KiB，再用 FP8 是 160 KiB。
- **滑窗层只留窗口内的 block**：Gemma-3-27B 的一个 32K 请求从 15.5 GiB 降到 3.0 GiB。

**常见误解**：「KV 池装不下全部前缀时，装得下的那部分照样命中」。按顺序轮流访问时，LRU 恰好在每段前缀再被用到之前把它淘汰，命中率接近 0。

### 7. 第七篇：GPU 执行（上、下）：让一步更短，让步数更少

总延迟 = 单步耗时 × 步数，上、下两篇各管一项。一步的时间约等于 max(读显存, 计算) + 卡间通信 + 固定开销。浪费有五种，对策各不相同：CPU 和 GPU 互相等，用异步调度；等 CPU 发指令，用 CUDA Graph；等显存送数据，用 FlashAttention 和算子融合；每个数太大，用量化。这四种在上篇。步数太多，用投机解码，在下篇。

- **一步多久**：只生成时，1、64、256 个请求分别是 8.3、10.7、18.2 ms。一个请求的时间 97% 花在 decode。
- **CUDA Graph 按档位录**：纯 decode 按请求数查整图，其他批次按 token 总数查分段图；H100 默认 51 档，超出 512 就逐个提交。
- **投机解码要改三处**：每个请求排 1 + K 个 token，都占预算；KV 多留 K 格左右，猜错只减计数；每个请求取 1 + K 行 logits，由 `RejectionSampler` 决定收下几个。
- **投机解码的分界**：一步约 190 个 token。1 个请求约快 2.0 倍；256 个请求一步从 18.2 ms 变成 51.1 ms，反而更慢。

**常见误解**：「CUDA Graph 把 forward 融成一个大 kernel」。每个 kernel 还是原来那个，省的是提交和中间的空隙；融合默认由 Inductor 做。

### 8. 第八篇：从 token 到响应：流式还原与工具调用解析

引擎每步把新 token id 发回 API Server。一个 `output_handler()` 把 token 还原成文本，每个请求再有一个 `generate()` 切出思考、工具调用和正文。半个字、可能是 `stop` 字符串开头的文字、没写完的函数名，都先不发。

- **一次工具调用**：20 个 token 里，第 9 步发函数名，第 13–18 步发参数，第 20 步发 `finish_reason`。
- **格式写坏时不报错**：非流式请求整段退回 `content`；流式请求可能已经发出了一部分。
- **怎样保证**：`required` 和点名函数保证调用格式，工具标 `strict: true` 才保证参数符合 schema。

**常见误解**：「配了 tool parser 就保证格式合法」。它只能从写好的文本里找，默认的 `auto` 什么都不保证。

**第三段：往外扩（09–11）**

### 9. 第九篇：Multi-GPU：一张卡不够时如何扩展？

装得下、只是不够快，就复制整份模型（DP）；装不下就切：TP 切每一层，PP 按层分段，EP 分专家（每张卡只存、只读自己那几个，计算总量不变），CP 按 token 切。TP 让单个请求变快，但每层都要通信；PP 通信少，单个请求不会变快。

- **TP 的通信**：每层 2 次 All-Reduce，80 层每步 160 次，所以留在一个 NVLink 域里：8 卡机器是一台机器，NVL72 是一个机柜。
- **同样 8 张卡**：TP8 最多约 550 个请求，DP2 × TP4 约 370 个；DP 各副本的前缀缓存互不可见。
- **总卡数** = DP × PP × PCP × TP，EP 和 DCP 不占额外的卡。

**常见误解**：「TP 让单请求延迟按卡数线性下降」。每张卡算得少了，每层两次通信却都要等，卡越多占比越大。

### 10. 第十篇：PD 分离：计算怎样拆、KV 怎样交接、系统怎样协同

共置时，长 prompt 会拖慢正在生成的请求，长生成又占住 KV，让新请求进不来。分开以后互不干扰，代价是多一次 KV 交接，两边的卡和显存也不再共用。交接要守两条：匹配不等于就绪，计算结束不等于 block 可以回收。

- **传多少**：2050 个 token 是 641 MiB；共用一条 400 Gb/s 链路要 13.4 ms，8 张卡各走一条要 1.7 ms。
- **干扰的差别**：来一个 2050 token 的 prompt，整段共置卡 98 ms，每步读 512 个 token 是 4 次 29 ms，分离后 D 一直是 10.7 ms。
- **积压会占满 P**：P 靠租约回收源 block；D 停住约 1 分钟，P 的 KV 池就满了。限流不会让 D 变快，只是让积压停在 Proxy 里，不占 P 的显存。

**常见误解**：「P 的前缀命中了，传输也就省了」。省的是计算；D 上没有这些 KV，仍然要传。

### 11. 第十一篇：KV 分层与共享：显存放不下的 KV 去哪里

显存留不住的 KV，要么丢掉重算，要么放到 CPU、磁盘或远端。block 写满就异步拷出去，查找从左往右，第一个 block 哪里都没有就停。键是内容哈希，配置一致的实例可以共用。路由把排队、取回、剩余计算的时间加起来选实例。

- **2000 个 token 的前缀**：重算 89 ms，CPU 1.3 ms，50 GB/s 的远端 13 ms，单块 SSD 94 ms。
- **短前缀不划算**：固定开销 5 ms 时，走 RDMA 要 131 个 token 以上才比重算快。
- **开关**：`--kv-offloading-size`，要比各卡显存里的 KV 池加起来大才有用；默认只存 prompt 的 block。

**常见误解**：「开了 offloading，抢占就变成换出」。抢占仍是重算，只是恢复时能从 CPU 取回已经拷出去的 block。

**第四段：四种变化（12–15）**

### 12. 第十二篇：请求形态的扩展：multi-LoRA 与多模态

LoRA 和图片打破了三个假设：同一批请求用同一份权重，embedding 靠查表，token 前缀相同 KV 就相同。vLLM 用一个 kernel 处理全部 adapter；图片位置先放占位 token，再盖上 encoder 的输出；block hash 的 `extra_keys` 加上 adapter 的名字与路径、图片哈希与偏移。

- **LoRA 的显存在启动时就占满**：8 个 rank-16 槽位每卡约 1.44 GB，约等于 15 个请求的 KV。
- **图片贵在 KV**：一张图 576 或 1369 个 token，encoder 输出 9–21 MiB，KV 有 180–428 MiB。
- **一张图必须整体编码**：encoder 预算不够，就把这一步的 token 截到图之前。

**常见误解**：「只加载一个 adapter 就只占一个槽的显存」。槽位按 `max_loras × max_lora_rank` 一次分配，空着也占。

### 13. 第十三篇：输出形态的扩展：采样参数与结构化输出

采样参数改每个 token 的概率，结构化输出改哪些 token 能选。每个请求在 Worker 里占一个固定槽位，参数只写一次，kernel 按「行 → 槽位」逐行取，所以参数不同也能放进同一个 batch。grammar 在调度进程里异步编译，编译完请求才进调度；每步填一张 bitmask，广播给 Worker。

- **penalties 才占显存**：每个槽位的计数表 501 KiB，1024 个槽位 501 MiB，没人用也占着。
- **异步调度时**，掩码要等上一步的 token 回来才能填，批里有一个结构化请求，整批的采样都推迟。
- **bitmask 每行 16 KB**，共 `max_num_seqs × (1 + K)` 行；和投机解码同开时，每个 draft 位置一行。
- **多卡时**：默认每个 TP rank 各自采样，靠同一个种子得到同样的结果；PD 分离时 P、D 各编译一次 grammar。

**常见误解**：「结构化输出只是采样器里加一道过滤」。请求要先等编译，bitmask 要在 CPU 上填好、传给 Worker，再对上自己的那一行。

### 14. 第十四篇：模型形态的扩展：模型注册、KV 规格与 kernel

新模型的差异从上往下走三层：模型层接住「算什么」，运行时层接住「状态长什么样」，算子层接住「怎么算」。停得越靠上越便宜。运行时层最贵，因为调度器和 Worker 要按同一份 KV 规格算账。DeepSeek 的 MLA、MoE、MTP 都穿过三层，真正新增的并不多。

- **接入顺序**：先试 Transformers backend，接不住再写一个文件并注册；验收阶梯 10 级，每级只加一个变量。
- **能力用 `Supports*` 协议声明**：启动时查类，建好实例后再查一次。
- **MLA**：每个 token 存 512 维 latent 加 64 维 RoPE key，新规格是 `MLAAttentionSpec`，管理方式不变。
- **DeepSeek V4**：几个 token 合存一格，规格上只加 `tokens_per_state`，每层声明几种缓存；Scheduler 仍不用改。

**常见误解**：「新模型能跑就是适配完成」。能跑只是起点，还要数值正确、性能够、能长期维护。

### 15. 第十五篇：硬件形态的扩展：Platform 与硬件插件

核心代码问「一个 block 的 KV 多少字节、能不能用 CUDA Graph」，不问「是不是 NVIDIA」。`Platform` 返回该用哪个类、检查和改写配置、回答支不支持某项能力。仓库外的插件能不能独立演进，取决于主仓库的契约稳不稳定。

- **五层边界**：Serving Core、抽象契约、平台实现、硬件运行时、Kernel。
- **怎样接入**：经 `vllm.platform_plugins` 注册，探测时插件优先；至少提供 `Platform` 子类、Worker、一个 Attention Backend、通信组件和算子。
- **补丁清单就是缺口**：vllm-ascend v0.35.0rc1 有 52 个补丁文件，说明主仓库还缺这些扩展点。
- **选芯片先看插件版本**：插件通常比 vLLM 晚几个版本，新模型、新功能能不能用，取决于插件跟到哪一版。

**常见误解**：「Attention Backend 是 Platform 的子类」。它由 Platform 派发，有自己的实现树，否则平台和 backend 会组合爆炸。

**第五段：用到线上（16）**

### 16. 第十六篇：线上调优：从症状到参数

请求会碰到四道限制：入口、名额（`max_num_seqs`）、每步预算（`max_num_batched_tokens`）、KV 池。先碰到哪一道，就停在哪一道，调别的没有用。TTFT 拆成排队和读 prompt，ITL 分清是均值高还是只有 P99 高。每个参数都是拿一个指标换另一个。

- **预算换卡顿**：2048 → 8192，总吞吐多 2%，最长一次卡顿从 95 ms 变成 372 ms。
- **名额换 TPOT**：约 550 个请求装满 KV 池，那时 TPOT 约 33 ms。目标 15 ms 时，前缀都命中最多约 162 个，都没命中只有 20 个，PD 分离后的 D 实例约 173 个。
- **服务端指标和压测对不上是正常的**：TTFT 不含网络，ITL 每步记一次，排队只算第一次，也没有 Goodput。

**常见误解**：「KV 用量 95% 该告警」。用量高说明显存没有浪费；用量贴近 1，同时一直有抢占，才要告警。

**第六段：对照另一个引擎（17）**

### 17. 第十七篇：vLLM 与 SGLang：同一个请求穿过两套 Serving 系统

vLLM 是一个调度器加 block：调度结果发给被动的 Worker，block 可以序列化、跨进程传递。SGLang 是 N 个相同的调度器加树：每个 TP rank 一个 Scheduler，做相同的决策，调度器直接看见前缀树。差异分三类：出发点短期不会变，选型时最该看；定位不同；其余只是时间差。

- **调度**：vLLM 不分阶段，缺 block 时逐个抢占；SGLang 先组 prefill 再 decode；新请求按完整 `max_new_tokens` 预留 KV，正在跑的请求按 `new_token_ratio` 打折预留，不够时提前批量撤回。
- **KV 粒度**：vLLM 按 64 个 token 的 block，SGLang 的 `page_size` 默认是 1。
- **比较性能**：至少有七个变量（模型、硬件、长度分布、并发、命中率、backend、默认值），要用自己的 trace、同一口径测。

**常见误解**：「SGLang 有 RadixAttention，vLLM 没有前缀缓存」。vLLM 默认就开，差别在粒度，以及调度器能不能利用命中信息。

**第七段：下一站（18）**

### 18. 第十八篇：Serving Infra 的下一站：从推理引擎到 AI Serving OS

一个 Agent 任务很像一个进程：算一段、等工具、再回来，有自己的状态，要和别的任务抢资源。单个实例管不了它的一生，所以上面要再长一层，承担四项职责：分配计算资源、管理内存（KV）、调度与隔离、故障恢复与迁移。

- **四个阶段**：模型执行器 → 推理引擎 → 推理集群 → AI Serving OS。
- **KV hints**：上层用 `cpu.retain` 告诉引擎一段 KV 还要用，默认租约 300 秒，尽力而为。
- **还差三处**：统一的任务对象、全局的状态管理、通用的接口。

**常见误解**：「AI Serving OS 会是一个大一统的系统」。它更像一个发行版：vLLM 引擎保持单实例的边界，集群能力放在独立的项目里。

## 三、贯穿全系列的几条线

### 1. 一个请求的五笔账

[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)定下的那个请求，在五篇里各算了一笔账：

![同一个请求在五篇里的五笔账](/img/in-post/deep-dive-into-vllm-series-recap-five-accounts.svg)

**说明**：

- **调度**（[《Scheduler》](/scheduler-batch-and-fairness.html)）：没有单独的 prefill 阶段，每步分到一些 token 额度，直到读完。
- **显存**（[《KV Cache》](/kv-cache-memory-core.html)）：前 31 个 block 是 system prompt，后来的请求可以直接用。
- **时间**（[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)）：大头在 decode，所以多数优化针对它。
- **通信**（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）：数据量很小，时间主要花在 160 次启动和等待上。
- **交接**（[《PD 分离》](/prefill-decode-disaggregation.html)）：13.4 ms 比一步 decode 的 10.7 ms 还长，所以要一边传、一边算别的请求。

改一笔，常常会动另一笔：

| 改动 | 省了哪一笔 | 多出哪一笔 |
|---|---|---|
| 一步放更多请求 | 时间：读一次权重分给更多请求 | 显存：每个请求都要自己的 KV；每个请求的 TPOT 也变长 |
| 投机解码 | 时间：步数变少 | 每步变长，还要给 draft 预留 KV 的位置 |
| TP 卡数翻倍 | 时间：每张卡算得更少、读得更少 | 通信：每层两次都要等 |
| 拆成 PD | 时间：长 prompt 不再卡住别人 | 交接：KV 传一次；两边的 KV 池也不再共用 |

Table: 四种常见改动各省哪一笔、多出哪一笔

第一行最常用，把数字列出来：

| 一步的请求数 | 每张卡读显存 | 计算 | 通信 | 一步实际 | 每秒产出 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.3 ms | 0.04 ms | 0.01 ms | 8.3 ms | 约 120 token |
| 64 | 7.1 ms | 2.2 ms | 0.6 ms | 10.7 ms | 约 6000 token |
| 256 | 12.6 ms | 9.0 ms | 2.6 ms | 18.2 ms | 约 14100 token |

Table: 一步的请求数增加时，时间和产出怎样变（70B、8 张 H100、TP=8；只算生成，每步另有 3 ms 固定开销）

从 1 个加到 64 个，一步只慢了约三成，产出约 50 倍，因为权重只读一遍。从 64 加到 256，读 KV、计算和通信都追了上来，产出是原来的 2.4 倍，每个字却要多等七成。**请求少的时候，加请求几乎是免费的；过了这一段，就要拿延迟去换。**

新请求还要在这些步里读 prompt：都命中前缀时，64 个请求的 TPOT 是 10.9 ms，没命中就是 29.5 ms，见[《线上调优》](/tuning-from-symptoms-to-parameters.html#2-名额吞吐换每个字的速度)。

这些毫秒数都是按带宽和算力估算的量级，用来判断方向，不是 benchmark 结果。

### 2. 全系列的对象总表：谁创建、活在哪一侧、活多久、谁能看见

各篇里分散的对象，合起来就是下面这一张。很多「为什么会这样」的问题，答案就在「活在哪一侧」和「谁能看见」两列里：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 哪几篇讲它 |
|---|---|---|---|---|---|
| 模型权重分片 | 启动时按并行度切分加载 | 每张卡的显存 | 整个实例 | 全部请求共享 | [《Multi-GPU》](/multi-gpu-scaling-strategies.html)<br/>[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html) |
| KV 池与其中的 block | 启动时按剩下的显存一次性划好 | 每张卡的显存 | 整个实例；block 在其中反复分配与归还 | 一个 block 的内容只有引用它的请求看得见；前缀相同可共用 | [《KV Cache》](/kv-cache-memory-core.html) |
| 前缀哈希表与空闲 block 队列 | block 写满时按内容登记 | 调度进程的 CPU 侧 | 跨请求，直到 block 被逐出 | **只有调度器**——执行侧不知道某个 block 是命中来的还是刚算的 | [《KV Cache》](/kv-cache-memory-core.html)<br/>[《vLLM 与 SGLang》](/vllm-vs-sglang.html) |
| 请求对象的权威副本 | 请求进入引擎时创建 | 调度进程 | 从入队到终态释放 | 调度器；执行侧只有一份靠增量同步的镜像 | [《vLLM 整体架构》](/vllm-architecture-overview.html)<br/>[《Scheduler》](/scheduler-batch-and-fairness.html) |
| 执行侧的镜像与它的槽位 | Worker 首次见到该请求时领一个 | Worker 进程 | 到请求结束；槽位在此期间不变，结束后归还 | 只有本 Worker；调度器不知道槽位号 | [《vLLM 整体架构》](/vllm-architecture-overview.html)<br/>[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html) |
| 这一轮的调度结果 | 每步 `schedule()` 末尾打包 | CPU 侧，经共享内存广播 | **一步** | 本步全部 Worker | [《Scheduler》](/scheduler-batch-and-fairness.html)<br/>[《vLLM 与 SGLang》](/vllm-vs-sglang.html) |
| 这一轮的 token 预算 | 每步开头置为上限，边分边减 | 调度进程里的一个局部变量 | **一步**，函数返回即消失 | 只有 `schedule()` 自己 | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| CUDA Graph 与它那块固定输入 buffer | 启动时按档位分别录制：decode 图按请求数，其他按 token 总数 | 每张卡的显存 | 整个实例 | 每步选最近的一档重放 | [《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html) |
| adapter 的 GPU 槽位 | 启动时按上限一次分配好，空着也占 | 每张卡的显存 | 整个实例；里面的内容按最久未用换出 | 同一步里用同一个 adapter 的请求 | [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html) |
| encoder 的输出 | prefill 前现算，按图片哈希记账 | 张量在显存，账在 CPU 侧 | 这张图的占位 token 全部 prefill 完就可以清掉；没被挤出之前可以复用 | 本实例的请求可按哈希共用 | [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html) |
| 编译好的 grammar 与每步的掩码 | 调度进程异步编译；掩码每步现填 | **调度进程的 CPU 侧** | grammar 比请求长（同 schema 可复用）；掩码一步 | grammar 只有调度器；掩码每步广播给全部 Worker | [《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html) |
| 两个输出解析器的流式状态 | API 进程为每个请求各建一份 | **API Server 进程** | 整个请求 | 只有 API 进程；EngineCore 另有一份 reasoning parser 实例，只用来决定输出约束从哪个 token 开始 | [《从 token 到响应》](/tokens-to-response-output-parsing.html) |
| PD 分离里 P 侧的源 block | P 侧 prefill 写入后继续保留 | **P 实例的显存** | 到 D 通知读完——比 P 侧的请求活得久 | P 持有，D 按描述符按字节片段读 | [《PD 分离》](/prefill-decode-disaggregation.html) |
| CPU、磁盘上的 KV 副本 | block 写满后异步拷出 | **CPU 内存、文件或对象存储** | 跨请求，直到被淘汰；磁盘上的可以比实例活得久 | 按内容哈希查找；共享存储上的别的实例也能读 | [《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| 平台对象（硬件能力的统一入口） | 启动最早阶段探测得到 | **每个进程各一份** | 整个进程 | 核心代码只通过它提问，不直接认芯片 | [《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html) |

Table: 全系列的对象、生命周期与可见范围

从这张表能直接读出四条结论：

1. **「活多久」有四档**：
   - 整个实例：权重、KV 池、CUDA Graph、adapter 槽位、平台对象；
   - 跨请求：前缀哈希表、编译好的 grammar、encoder 的输出、CPU 和磁盘上的 KV 副本。它们都是缓存，被淘汰之前可以给后来的请求用；
   - 整个请求：请求对象、执行侧的镜像、输出解析器的状态；
   - 一步：调度结果、token 预算、掩码。

   有两个对象要单独记：KV block 住在实例级的池子里，却按请求的节奏分配和归还；PD 分离里 P 侧的源 block，何时释放要看对端。
2. **「谁能看见」的分界线是进程边界**。引用计数、block hash、队列顺序、grammar 的状态都留在调度进程；发给 Worker 的是 id、采样参数和填好的掩码。文本只在 API Server 里处理。想知道执行侧能不能利用某个信息，查这一列就行。
3. **显存里长期住着四样东西**：权重、KV 池、CUDA Graph、adapter 槽位，另外还要给每步的中间激活留出空间。它们互相挤占，KV 池拿到的是剩下的部分。所以多录几档 CUDA Graph、多开几个 adapter 槽位，并发上限都会下降。
4. **分页、复用、淘汰、抢占都不搬动显存里的 KV 张量**，改的是 CPU 侧的 block id 和引用计数。真正搬数据的只有两处：PD 分离的跨实例传输，和 KV 分层里显存与 CPU 之间的拷贝。

### 3. KV Cache 是大多数约束的源头

标准注意力下，KV 随生成长度增长，又一直占到请求结束，所以它通常最先卡住并发。它在各篇里这样出现：

```mermaid
%% 图：KV Cache 牵动哪些事：准入与抢占、并发上限、每步时间、PD 交接、分层存储
flowchart LR
    SHRINK["<b>让它变小</b><br/>• GQA、MLA、滑窗<br/>• FP8"]
    REUSE["<b>让它复用</b><br/>• 前缀缓存<br/>• extra_keys 区分 adapter 和图片"]
    KV["<b>KV Cache</b><br/>• 随生成长度增长<br/>• 占到请求结束"]
    ADM["<b>准入与抢占</b><br/>• block 不够就停止接纳<br/>• running 缺 block 就抢占"]
    CAP["<b>并发上限</b><br/>• KV 池 ÷ 每个请求的 KV"]
    STEP["<b>每步时间</b><br/>• 每步要读全部 KV"]
    XFER["<b>PD 交接</b><br/>• 传多少、何时就绪"]
    TIER["<b>分层与共享</b><br/>• 放到 CPU、磁盘、远端<br/>• 取回还是重算"]
    SHRINK --> KV
    REUSE --> KV
    KV --> ADM
    KV --> CAP
    KV --> STEP
    KV --> XFER
    KV --> TIER
```

| 篇 | KV 在这里的角色 |
|---|---|
| [《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html) | 既占容量也占带宽：256 个请求时，每步读 KV 24.6 GB，已超过权重的 17.6 GB |
| [《Scheduler》](/scheduler-batch-and-fairness.html) | 准入、watermark、抢占都由「block 够不够」触发 |
| [《KV Cache》](/kv-cache-memory-core.html) | 分页减少浪费，前缀缓存让重算变便宜，这也是抢占选重算的原因 |
| [《GPU 执行（下）》](/gpu-execution-speculative-decoding.html) | 投机解码要预留 lookahead 的位置；猜错的不清理，下一步直接覆盖 |
| [《Multi-GPU》](/multi-gpu-scaling-strategies.html) | 跟着切法走：TP 按 head，PP 按层，DP 各有一池 |
| [《PD 分离》](/prefill-decode-disaggregation.html) | 要交接的就是它；没人取走时，积压占满 P 的显存 |
| [《KV 分层与共享》](/tiered-and-shared-kv-cache.html) | 离开显存以后还能取回，也能给别的实例用 |
| [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html) | 图片真正贵的是它的 KV；LoRA 和图片都要写进 block hash |
| [《线上调优》](/tuning-from-symptoms-to-parameters.html) | 四道限制里，这个例子最先碰到的就是 KV 池 |
| [《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html) | 改 KV 的形状最贵，调度器和 Worker 要一起改 |
| [《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html) | 引擎不知道一段 KV 以后还用不用，要由上层告诉它 |

Table: KV Cache 在各篇里的角色

### 4. 调度的单位是 token，不是 request

调度器每一步只问一件事：这个请求这一步推进几个 token。几种听起来不同的技术，只是取值不同：

| 情形 | 这一步推进几个 | 在哪篇 |
|---|---|---|
| 普通生成 | 1 | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| Chunked Prefill | 剩余的 prompt，或预算允许的一段 | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| 投机解码 | 1 + K | [《GPU 执行（下）》](/gpu-execution-speculative-decoding.html) |
| 前缀命中 | 命中的部分跳过，只算剩下的 | [《KV Cache》](/kv-cache-memory-core.html) |
| 等远端 KV，或等 grammar 编译 | 0，还不能调度 | [《PD 分离》](/prefill-decode-disaggregation.html)<br/>[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html) |
| 遇到图片，encoder 预算不够 | 截到图之前 | [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html) |

Table: 一个请求这一步推进几个 token

最后一行是例外：一张图不能拆开编码，所以不能想推进几个就推进几个。

### 5. Prefill 与 Decode：瓶颈相反的两种工作

读 prompt 时一次算很多 token，卡在计算；生成时一次只算一个，却要读全部权重和 KV，卡在读显存。很多设计都是从这个差别来的：

| 篇 | 对 prefill | 对 decode |
|---|---|---|
| [《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html) | 算术强度约 2050 FLOP/B，是 H100 拐点 295 的约 7 倍 | 1 个请求时约 1 FLOP/B，算力几乎全闲着 |
| [《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html) | 和排队一起决定 TTFT | 决定 TPOT 和 ITL |
| [《Scheduler》](/scheduler-batch-and-fairness.html) | 切成小段 | 每步先安排它，再把剩下的预算给 prompt |
| [《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)<br/>[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html) | FP8 权重和激活有用，INT4 权重没用 | 两种都有用，投机解码也只对它有用 |
| [《PD 分离》](/prefill-decode-disaggregation.html) | 单独一组实例，按 TTFT 配 | 单独一组实例，按 TPOT 和 KV 容量配 |
| [《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html) | encoder 也可以单独成池，三个池各自扩缩 | draft 每步都要和目标模型来回，仍放在一起 |

Table: 同一个差别在各篇里带来的不同做法

这只是起点，不是定律：prefill 的 batch 太小，一样用不满算力；decode 一步算的 token 够多，也会变成卡在计算。开投机解码（K = 3）时，分界约是一步 190 个 token。

### 6. 边界与契约：变化停在哪一层

遇到一种新的变化，先问它是什么性质，再决定停在哪一层：

| 变化 | 停在哪 | 靠什么隔开 | 在哪篇 |
|---|---|---|---|
| 每个请求的 LoRA、图片、采样参数、JSON 约束 | 请求对象、block hash、Worker 里的槽位 | 按请求存、按行取 | [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)<br/>[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html) |
| 模型结构、KV 形状、量化方式 | 模型层、运行时层、算子层 | `Supports*` 协议、`KVCacheLayerConfig`、`QuantizationConfig` | [《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html) |
| 芯片 | 平台实现及以下 | `Platform` 与插件注册 | [《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html) |
| 卡数、进程怎样拉起 | Executor 以下 | `Executor` 接口 | [《vLLM 整体架构》](/vllm-architecture-overview.html)<br/>[《Multi-GPU》](/multi-gpu-scaling-strategies.html) |
| KV 交给别的实例、放到别处 | Connector | `KVConnector` 契约 | [《PD 分离》](/prefill-decode-disaggregation.html)<br/>[《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| 多个实例、长期运行的任务 | 引擎之外的集群组件 | KV 事件、KV 传输参数、KV hints、指标、故障恢复 API | [《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html) |

Table: 各种变化停在哪一层

六种变化里，调度器的主循环都不用为某个模型、某种芯片写特例。

## 四、常见误区

单篇的误解已经放在第二章。这里只留需要几篇合起来才能说清、又会影响决策的：

| 误区 | 为什么错 | 正确的做法 | 出处 |
|---|---|---|---|
| batch 越大越好 | 请求多了，TPOT、尾延迟和 KV 压力都上升 | 先定延迟目标，再选一步放多少请求；超过目标的吞吐不算 Goodput | [《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)<br/>[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html) |
| 并发上限就是 `max_num_seqs` | 它只是名额，KV 池常常更早用完 | 用 KV 池除以每个请求的 KV，算出真正的上限 | [《KV Cache》](/kv-cache-memory-core.html)<br/>[《线上调优》](/tuning-from-symptoms-to-parameters.html) |
| TTFT 高，就是 prefill 慢 | TTFT 还包含网络、分词和排队 | 先拆成排队和读 prompt，看是哪一段变长 | [《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)<br/>[《线上调优》](/tuning-from-symptoms-to-parameters.html) |
| 排队了就调大 `max_num_seqs` | 名额没用完时没有作用；卡在 KV 池时，抢占反而更多 | 先看碰到了四道限制里的哪一道 | [《Scheduler》](/scheduler-batch-and-fairness.html)<br/>[《线上调优》](/tuning-from-symptoms-to-parameters.html) |
| Scheduler 先跑 prefill 阶段，再跑 decode 阶段 | vLLM 不分阶段，只看每个请求推进几个 token；SGLang 才先组 prefill batch | 按 token 预算理解两者的混批 | [《Scheduler》](/scheduler-batch-and-fairness.html)<br/>[《vLLM 与 SGLang》](/vllm-vs-sglang.html) |
| 抢占重算太贵，应该换出 | 前缀 block 大多还在缓存里，实际要重算的往往不多 | 保持重算；想再省，就开 KV offloading，恢复时从 CPU 取 | [《KV Cache》](/kv-cache-memory-core.html)<br/>[《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| 多开几个副本，前缀缓存会自动共用 | 每个 DP 副本、每个实例各有一个 KV 池，互不可见 | 让路由把相同前缀发到同一处，或者用共享存储 | [《Multi-GPU》](/multi-gpu-scaling-strategies.html)<br/>[《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| 投机解码总能加速 | 请求数 × (1 + K) 超过约 190，验证就要花时间 | 请求少时开，请求多时减小 K 或关掉 | [《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)<br/>[《线上调优》](/tuning-from-symptoms-to-parameters.html) |
| 投机解码猜错了，要恢复 block table、释放写过的 block | KV 的位置早已预留，没有东西要撤销 | 只把 `num_computed_tokens` 减去被拒的个数，下一步直接覆盖；MTP 也一样 | [《GPU 执行（下）》](/gpu-execution-speculative-decoding.html#六kv-cachelookahead-与回退)<br/>[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html#3-mtp同一个-checkpoint-建出第二个模型) |
| 配了 `--tool-call-parser`，工具调用就一定合法 | parser 只能从写好的文本里找，认的格式还要和模板教的一致 | 模板和 parser 配对，再用 `required`、`strict` 在采样时约束 | [《从 messages 到 token》](/messages-to-tokens-chat-template.html#七模板和模型不配时会怎样)<br/>[《从 token 到响应》](/tokens-to-response-output-parsing.html#六格式写坏了怎么办) |
| 有长 prompt 干扰，就该上 PD 分离 | 分离要多传一次 KV，两边的卡也不能互相补 | 先调好 Chunked Prefill，再在相同卡数下比 Goodput | [《Scheduler》](/scheduler-batch-and-fairness.html)<br/>[《PD 分离》](/prefill-decode-disaggregation.html) |
| vLLM 和 SGLang 谁更快有定论 | 一张吞吐图背后至少有七个变量，两边又在不断发版 | 按工作负载选，用自己的 trace、同一口径测 | [《vLLM 与 SGLang》](/vllm-vs-sglang.html) |

Table: 跨篇的常见误区与正确做法

## 五、通关自测

### A. 判断与计算（10 题）

1. Llama-3-8B（32 层、8 个 KV head、head_dim 128、BF16）每 token 的 KV 多大？一个 8192 token 的请求峰值 KV 多大？

   <details markdown="1"><summary>答案</summary>

   每层 2 × 8 × 128 × 2 B = 4 KiB，32 层是 128 KiB / token（70B 有 80 层，是 320 KiB）；8192 × 128 KiB = 1 GiB。对照[《KV Cache》](/kv-cache-memory-core.html)的表：8B 的 KV 比例是 25%，70B 是 12.5%。

   </details>

2. Llama-3-70B、8 张 H100，一段 2000 token 的前缀已经不在显存里。重算、从 CPU 取、从一块 7 GB/s 的 SSD 取，各要多久？换成 100 个 token 的前缀、走 RDMA 从远端取，还划算吗？

   <details markdown="1"><summary>答案</summary>

   这段 KV 约 655 MB。重算约 2000 × 45 µs ≈ 89 ms；从 CPU 取，每张卡 82 MB ÷ 64 GB/s ≈ 1.3 ms；从 SSD 取，655 MB ÷ 7 GB/s ≈ 94 ms，和重算差不多。100 个 token 时，重算约 4.5 ms；走 RDMA 传输不到 1 ms，可是查索引、建连接这些固定开销若有 5 ms，就不划算了。固定开销 5 ms 时，要 131 个 token 以上才比重算快（[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)）。

   </details>

3. Llama-3-70B TP8 在 H100 上，权重改成 FP8（W8A8）后 batch=1 一步 decode 的权重读取下界是多少？TTFT 会同比例下降吗？

   <details markdown="1"><summary>答案</summary>

   每卡权重 17.6 GB → 8.8 GB，8.8 GB / 3.35 TB/s ≈ 2.6 ms（BF16 是 5.3 ms）。TTFT 里的 prefill 部分也会变短，但原因不同：prefill 卡在计算，受益的是 FP8 GEMM 算力翻倍（1979 vs 989 TFLOPS），不是带宽；排队的时间不变。[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)里的例子：prefill 从 95 ms 降到 59 ms，没有减半，因为卡间通信不变；换成 INT4 权重（W4A16），prefill 仍是 95 ms。

   </details>

4. 一个请求 TTFT 0.5 s、TPOT 40 ms、输出 200 token：E2E 多少？decode 占比多少？

   <details markdown="1"><summary>答案</summary>

   E2E ≈ 0.5 + 199 × 0.04 ≈ 8.46 s；decode 约 7.96 s，占 94%。与[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)的例子（3849 ms 里 TTFT 占 300 ms，其余 92% 是 decode）同一结论：长输出下 E2E 受 Decode 主导。

   </details>

5. `--goodput ttft:300 tpot:60`，10 s 内完成 10 个请求，其中 3 个只有 TTFT 超阈值、2 个只有 TPOT 超阈值、其余全达标：Requests/s 与 Goodput 各多少？

   <details markdown="1"><summary>答案</summary>

   Requests/s = 10 / 10 = 1.0；Goodput 按请求做"与"判断，只违反一项也不计入，达标 5 个 → 0.5 req/s。vLLM 的 Goodput 是 req/s 口径，只能对 ttft / tpot / e2el 设阈值。

   </details>

6. `max_num_batched_tokens = 4096`、`max_num_seqs = 256`：running 里 100 个 decode 请求，waiting 里一个 6000 token 的新请求。这一步和接下来两步各怎么调？

   <details markdown="1"><summary>答案</summary>

   第一步：100 个 decode 各 1 token 用掉 100，剩 3996 给新请求做第一段 chunked prefill；第二步：100 + 剩余 2004 个 prompt token，prefill 完成；第三步：它进 1 个 decode token，成为 101 个 decode。`max_num_seqs` 远未到，卡住的是 budget。

   </details>

7. H100 默认档位、`max_num_seqs = 256`：13 个请求的纯 decode 用哪张图、白算几行？开了 K = 3 的投机解码呢？一步是 13 个 decode 加一段 287 个 token 的 prompt 呢？

   <details markdown="1"><summary>答案</summary>

   纯 decode 按请求数分档：13 → 16 个请求的整图，白算 3 行。开了投机解码仍按请求数查，用 16 个请求、每个 4 个 token 的那张整图，白算 3 个请求的 12 个位置。第三种是混合批次，按 token 总数分档：300 → 304（256 以上每隔 16 一档），用分段图，白算 4 个位置。总数超过 512 就逐个提交（[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#3-怎样用启动时按档位录好每步查表重放)）。

   </details>

8. 每个 token 的计算按 35 µs 估，开投机解码时，一步约 190 个 token 是卡在读显存和卡在计算的分界。20 个请求、K = 5 时投机解码的验证还"免费"吗？64 个请求、K = 3 呢？

   <details markdown="1"><summary>答案</summary>

   20 × 6 = 120 < 190：计算约 4.2 ms，读显存约 5.8 ms，验证还藏在读显存里。64 × 4 = 256 > 190：计算 9.0 ms，超过读显存的 7.1 ms，验证要多花时间，一步从 10.7 ms 变成约 16.5 ms（含起草 2 ms）。这时每步仍能得到 2.5 个 token，总的还快约 1.6 倍；到 256 个请求就变成更慢（[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html#八什么时候划算k-取多大)）。

   </details>

9. Llama-3-70B TP8，一个 8192 token 的 prompt 做 PD 分离：逻辑 KV 多大？每 rank 多大？八个 rank 共享一条 400 Gb/s 链路与各有独立链路时的理论传输时间各是多少？

   <details markdown="1"><summary>答案</summary>

   8192 × 320 KiB = 2.5 GiB；每 rank 320 MiB。共享一条 50 GB/s 链路：2.5 GiB ≈ 2684 MB / 50 GB/s ≈ 53.7 ms；八路独立：320 MiB ≈ 335 MB / 50 GB/s ≈ 6.7 ms。前者是五步 decode 的时间，后者与一步 decode 同量级——传输必须与计算重叠。

   </details>

10. `max_loras = 16`、`max_lora_rank = 16`、Llama-3-70B TP8 全部线性层挂 LoRA：每卡槽位占多少显存？相当于多少个例子里的请求？实际只加载 3 个 adapter 时占多少？

    <details markdown="1"><summary>答案</summary>

    槽位大小由 `max_loras × max_lora_rank` 决定：8 个 rank-16 是 1.44 GB / 卡，16 个就是约 2.88 GB / 卡；每个请求每卡 KV 约 96 MB（2350 × 40 KiB），相当于约 30 个请求。只加载 3 个也占 2.88 GB——静态买断，与实际加载数无关。

    </details>

### B. 跨篇综合（5 题）

1. 线上同时有约 256 个请求在生成，TPOT 从约 18 ms 涨到约 20 ms，TTFT 不变，最近两个改动是把 token budget 调大和开了 EAGLE K=3。用[《线上调优》](/tuning-from-symptoms-to-parameters.html)、[《Scheduler》](/scheduler-batch-and-fairness.html)、[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)判断该先查哪个。

   <details markdown="1"><summary>答案</summary>

   [《线上调优》](/tuning-from-symptoms-to-parameters.html)：TPOT 高而 TTFT 正常 → 问题在 Decode 一步，不在排队。[《Scheduler》](/scheduler-batch-and-fairness.html)：budget 调大让长 prompt 的 prefill 一次进同一个 step，同批 decode 请求这一步等更久——TPOT 抖，但表现为尖峰（ITL P99），不是一直偏高。[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)：开投机后一步是 256 × 4 = 1024 个 token，远超约 190 的分界，一步从 18.2 ms 变成 51.1 ms；每步平均得到 2.5 个 token，TPOT ≈ 51.1 ÷ 2.5 ≈ 20 ms，正好对得上。所以先查 EAGLE：关掉它，或者用 Dynamic K 让请求多时不猜。再看日志里的 `Per-position acceptance rate`，以及 ITL 分位数，判断是否还有 budget 造成的尖峰。

   </details>

2. 所有请求共享一个 2000 token 的 system prompt。用 DP2 × TP4 部署与 TP8 部署，prefix cache 的行为差在哪？若这些请求还各带不同的 LoRA，命中会怎样？

   <details markdown="1"><summary>答案</summary>

   [《KV Cache》](/kv-cache-memory-core.html)：2000 token 里有 31 个写满的 block，第二个请求全部命中、只 prefill 66 个 token。[《Multi-GPU》](/multi-gpu-scaling-strategies.html)：DP 两个副本各自一个 KV 池、prefix cache 互不可见，system prompt 在每个副本各算一次，且每副本 KV 池只有一半；TP8 只算一次、池更大、单请求 decode 更快但每层通信更多。[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)：block hash 的 `extra_keys` 带 adapter 的名字与路径，不同 adapter 的请求即使 token 完全相同也不能复用同一份 KV——命中率按 adapter 数摊薄。

   </details>

3. 上线了一个带工具的服务，出现两种反馈：甲说「模型从来不调工具」，乙说「调了，但参数缺字段」。请求都返回 200。用[《从 messages 到 token》](/messages-to-tokens-chat-template.html)、[《从 token 到响应》](/tokens-to-response-output-parsing.html)、[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)分别判断该查哪里。

   <details markdown="1"><summary>答案</summary>

   **甲**：先看模型有没有看到工具。用 `POST /tokenize` 看拼出来的 token，工具不在里面，就是模板没有写入工具，问题在输入这一侧。工具在里面，再看 `content`：调用文本留在正文里，说明模型调了，但写出的格式和 `--tool-call-parser` 不配。

   **乙**：输入和解析都没问题，问题在采样时没有约束。默认的 `auto` 什么都不保证；`required` 只保证调用格式和 JSON 合法；工具标 `strict: true`，或者服务端设 `--tool-strict-level parameter`，参数才符合 schema。

   **代价**：约束要先编译 grammar，编译完请求才能进调度，这段时间算在 TTFT 里；之后每步要在 CPU 上填一张 bitmask。同一个 schema 编译过可以复用，所以工具定义不要每次都变，这样前缀缓存也能命中。

   </details>

4. 把 `max_num_seqs` 从 256 调到 512 想提高吞吐。用[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)、[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)、[《KV Cache》](/kv-cache-memory-core.html)、[《线上调优》](/tuning-from-symptoms-to-parameters.html)预判会发生什么、该看什么指标。

   <details markdown="1"><summary>答案</summary>

   先看名额是不是真的用完了，没用完就什么都不会变。用完了，放开以后 running 可以到 512，但 KV 未必装得下。[《KV Cache》](/kv-cache-memory-core.html)：每个请求约 734 MiB，每卡约 92 MiB；每卡约 50 GiB 的池放得下约 550 个，512 个满长请求刚好装下，输出再长一些就会触发抢占和重算。[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)：即使装得下，生成的每一步也要读全部 KV，256 个请求时每卡读 24.6 GB，已超过权重的 17.6 GB；512 个时读 49.3 GB，新请求都命中前缀时，TPOT 从 19.1 ms 涨到 31.5 ms，吞吐从 13.4k 涨到 16.3k（+21%）。[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)：TPOT 目标若是 20 ms，这一步就让全部请求越线，Goodput 掉到 0。[《线上调优》](/tuning-from-symptoms-to-parameters.html)：验证看 TPOT 的 P95、`num_preemptions` 的速率、`kv_cache_usage_perc` 和逐请求算的 Goodput，而不是 tokens/s；有 TPOT 目标时，按目标设名额，多出的请求在队列里等，TTFT 变长就加副本。

   </details>

5. 要把一个 MLA 模型跑到一块新芯片上，并做 PD 分离。[《PD 分离》](/prefill-decode-disaggregation.html)、[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)、[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)各要求你改或检查什么？

   <details markdown="1"><summary>答案</summary>

   [《PD 分离》](/prefill-decode-disaggregation.html)：`compute_tp_mapping()` 对 MLA 的处理是 latent cache 在 TP rank 间复制、选一个源，与 GQA 按 head 切分拼接不同；两侧 block size、dtype、TP 布局必须满足 Connector 兼容性。[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)：MLA 是状态表示变化，触及运行时层——新规格 `MLAAttentionSpec`、block size 换算、专用 MLA attention backend、吸收 / 非吸收两条路径。[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)：新芯片经 `Platform` 子类接入，`get_attn_backend_cls` 要能派发一个支持 MLA 布局的 backend（OOT 可用 `AttentionBackendEnum.CUSTOM` 注册），`check_and_update_config` 在启动时拒绝不支持的配置，调度器代码里不能出现设备判断。

   </details>

### C. 面试题（8 题）

1. 让你从零设计一个 LLM Serving 系统，先要回答哪几个问题？为什么按这个顺序？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先定义 workload：服务对象是持续生成过程，输入 / 输出长度未知，Prefill compute-bound、Decode memory-bound（[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)）；(2) 再定尺子：TTFT / TPOT / ITL / Goodput，指标映射到阶段（[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)）；(3) 画全景：控制面 / 数据面分离，Scheduler 决策、ModelRunner 执行、之间只传元数据（[《vLLM 整体架构》](/vllm-architecture-overview.html)）；(4) 四个核心问题——这一轮谁执行多少（token 级调度）、状态放哪怎么复用（分页 KV + Prefix Cache）、怎么算得更快（五种浪费）、怎么扩出去（TP/PP/EP/CP/DP）；(5) 四个横切约束：输入在变（LoRA、多模态）、输出在变（采样参数、结构化输出）、模型在变、硬件在变，要有分层的适配边界。
   **追问方向**：为什么调度单位是 token；KV Cache 为什么是第一号内存问题；什么时候需要 PD 分离。
   **好答案与一般答案的区别**：一般答案罗列 PagedAttention、continuous batching 等名词；好答案先从 workload 推出约束，再说每个机制解决哪个约束。

   </details>

2. 线上 TTFT 的 P99 突然飙升，TPOT 正常，你的排查顺序是什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先确认口径：TTFT 含排队、首 token 采样、网络，不等于 Prefill；先在 `/metrics` 上把它拆成 `request_queue_time_seconds` 与 `request_prefill_time_seconds`，看谁在涨（[《线上调优》](/tuning-from-symptoms-to-parameters.html)）；(2) 看排队：`num_requests_waiting_by_reason` 的 `capacity` / `deferred`、running 是否到 `max_num_seqs`、`kv_cache_usage_perc` 是否贴近 1、`num_preemptions` 速率（《线上调优》、[《Scheduler》](/scheduler-batch-and-fairness.html)）；(3) 看长 prompt 是否独占 token budget、`long_prefill_token_threshold` 是否合适；(4) 看 Prefix Cache 命中率（`prefix_cache_hits` / `prefix_cache_queries`）是否掉了——是否有人换了 system prompt、改了工具描述或顺序（工具段在 prompt 最前面，[《从 messages 到 token》](/messages-to-tokens-chat-template.html)）、工作集是否超过了 KV 池、是否 DP 副本变多分散了缓存（[《KV Cache》](/kv-cache-memory-core.html)、[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）；(5) 多模态：encoder 预算不够会把 `num_new_tokens` 截到图之前、图必须整体编码（[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)）；结构化输出的 grammar 编译在 TTFT 上（[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)）；(6) PD 分离下还有 Proxy 往返、D 分配等待、握手与传输（[《PD 分离》](/prefill-decode-disaggregation.html)）。
   **追问方向**：TTFT 与 TPOT 同时恶化说明什么；服务端没有 Goodput，如何验证修复；Watermark 与抢占震荡。
   **好答案与一般答案的区别**：一般答案说"加卡或调大 budget"；好答案按"排队 → Prefill → 资源"分段定位，并列出每段的观测量。

   </details>

3. 70B 模型放到 8×H100 上，TP8、DP2 × TP4、TP4 × PP2 各适合什么？你怎么选？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先问装不装得下：70B BF16 约 140 GB，单卡放不下，TP/PP 是被迫拆分，DP 是吞吐倍增器且必须单副本装得下（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）；(2) TP8：每卡 17.6 GB 权重、KV 池最大、单请求 decode 最快，代价每层 2 次 all-reduce、每步 160 次，只能在 NVLink 内；(3) DP2 × TP4：两个独立 EngineCore，吞吐随请求数线性、通信减半，但权重两份、每副本 KV 池减半、prefix cache 互不可见；(4) TP4 × PP2：机内只有一台时没必要，PP 用于跨机或 NVLink 不足，且有流水线气泡、需要足够并发；(5) 按 SLO 选：追单请求 TPOT 用 TP8，追高并发吞吐且请求短用 DP；用 Goodput 而非 tokens/s 验证（[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)）。
   **追问方向**：MoE 模型怎么加 EP（Expert 分到 DP × TP 的所有卡上，不占额外的卡）；超长上下文何时加 CP；如何定位 NCCL 通信问题。
   **好答案与一般答案的区别**：一般答案只说"TP 放机内、PP 跨机"；好答案把 KV 池大小、prefix cache 可见性与通信次数一起放进决策。

   </details>

4. 什么时候该开投机解码？开了之后怎么验证真的赚了？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 原理：用闲置算力换轮次，验证并行化、生成没有，分布严格无损（[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)）；(2) 收益条件：请求数 × (1 + K) 在约 190 token / 步的分界之下，验证才"免费"；K = 3、每步平均得到 2.5 个 token 时，1 个请求约 2.0×，256 个请求一步的时间是原来的 2.8 倍、反而更慢；(3) 选 Speculator：n-gram 不跑模型，大段抄原文时可达 3.5×；EAGLE-3、MTP、DFlash、DSpark 复用 target 的 hidden state，猜得更准；独立 draft 模型的 KV 要算进显存（1B draft 约 target 的 10%）；(4) 调度侧代价：`1 + K` 进预算、`num_lookahead_tokens` 预留、拒绝回滚；(5) 验证：看日志里的 `Per-position acceptance rate` 调 K，负载变化大时用 Dynamic K 或 Adaptive Verification，用 Goodput 与 TPOT 分位数而不是单请求加速比；高并发吞吐优先的场景先实测。
   **追问方向**：与结构化输出叠加时 FSM 如何推进与回滚；temperature、`min_p` 这些采样参数为什么要在验证之前处理；PD 分离下 draft 放哪一侧。
   **好答案与一般答案的区别**：一般答案说"小模型猜大模型验"；好答案给出临界点的计算与何时负收益。

   </details>

5. PD 分离到底值不值？你怎么设计一个公平的对比实验？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 分离移除的是两种干扰的直接竞争（长 prompt 拖长本步 → ITL 尖峰；长生成占 KV → 新请求进不来），代价是权重 / 容量共享减少、多了交接（[《PD 分离》](/prefill-decode-disaggregation.html)）；(2) 先算交接账：Llama-3-70B 每 token 320 KiB，2050 token 641 MiB，400 Gb/s 共享链路 13.4 ms、八路并行 1.7 ms，与一步 decode 10.7 ms 比较决定能否重叠；(3) 两个契约："匹配不等于就绪"、"计算结束不等于 block 可回收"，以及背压在接纳前 / 交接前 / 交接中 / 超时后四处传播；(4) 公平比较至少三套方案：普通共置、调优过的 Chunked Prefill 共置（[《Scheduler》](/scheduler-batch-and-fairness.html)）、PD 分离，固定总 GPU 数与成本；(5) 先验证正确性，再控制负载分布、扫描到达率找 SLO 失效点、报告 Goodput 与分位数（[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)）、主动注入故障。
   **追问方向**：P/D 容量配比怎么估（三段稳态不等式）；MLA 与 TP8 → TP2 的布局重组；PD 与共享缓存、offloading 的区别。
   **好答案与一般答案的区别**：一般答案背"长 prompt 适合分离"；好答案给出交接数据量与时间的量级、两个契约，并说明比较时不能把扩充资源的收益归给架构。

   </details>

6. 一个新模型和一块新芯片要接进 vLLM，各要动哪些层？怎么判断适配"做对了"？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 模型按变化性质分三层：结构变化 → 模型层（Transformers backend，或新文件 + 注册表，权重映射 HF 命名）；状态表示变化（MLA、滑窗、SSM）→ 运行时层（`KVCacheLayerConfig`：规格 + manager，最贵）；执行方式变化（量化、kernel）→ 算子层（`QuantizationConfig` + `LinearMethodBase` 子类）（[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)）；(2) 硬件走 `Platform` 子类 + Worker + Attention Backend + communicator + 算子，经 `vllm.platform_plugins` 注册，Attention Backend 由 Platform 派发而非继承（[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)）；(3) OOT 的前提是主仓库有稳定契约，没抽象出来的能力仍要上游补；(4) 判断标准：Serving Core 里没有 `is_cuda()` 一类判断、能力可查询、不支持的配置启动时失败、插件能独立演进、"能跑"之外还要数值 / KV / 多卡通信 / 性能全部验证；(5) 请求路径上 API、Engine、Scheduler、KVCacheManager 都不关心设备。
   **追问方向**：MTP 猜错以后要回退什么；`KVCacheLayerConfig` 如何管滑窗 + full attention 混合模型；能力契约为什么用 Protocol 不用继承树。
   **好答案与一般答案的区别**：一般答案说"写个模型类、写个 kernel"；好答案先问"改了算什么 / 状态长什么样 / 怎么算 / 在哪个设备"，再决定变化停在哪一层。

   </details>

7. 解释 PagedAttention 与 Prefix Cache，以及它们如何反过来影响调度和请求形态。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 问题：请求长度到达时未知，按最坏预留连续显存让有效 KV 只占 20.4%–38.2%（[《KV Cache》](/kv-cache-memory-core.html)）；(2) 分页：固定 `block_size` 的 block、用多少申请多少、Block Table 做逻辑到物理映射，碎片上限一个 block；(3) Prefix Cache：block 满才进缓存，链式哈希编码整个前缀，`ref_cnt` 共享物理 block，所有 `ref_cnt == 0` 的 block 在同一条 LRU 队列上、驱逐是分配的副作用；2000 token 的 system prompt 命中 31 个 block；(4) 对调度的影响：抢占选重算不选 swap，因为前缀 block 大多还在（[《Scheduler》](/scheduler-batch-and-fairness.html)）；Admission 与 Watermark 由 block 数触发；(5) 对请求形态的影响：LoRA 与多模态要往 `extra_keys` 加 adapter 的名字与路径、图片哈希与偏移，否则会错误复用（[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)）；EAGLE 主动少命中一个 block 以拿 hidden state（[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)）；DP 副本间缓存不共享（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）；PD 下 P 命中不等于 D 免传（[《PD 分离》](/prefill-decode-disaggregation.html)）。
   **追问方向**：GQA / MLA / FP8 三个正交层面各缩多少；KV 读取何时超过权重读取；分层存储的带宽量级。
   **好答案与一般答案的区别**：一般答案把它讲成"虚拟内存分页"就停下；好答案说清复用粒度是 block、`ref_cnt` 与哈希两者独立，并能举出它牵动的三四处系统行为。

   </details>

8. 一个 Agent 任务的上下文有 4 万 token，每一轮之间要等工具 3 分钟，一共几十轮。等待时它的 KV 该留在显存、放到 CPU，还是丢掉？谁来做这个决定？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先算取回和重算：这段 KV 约 13.1 GB（8 张卡合计），重算约 1.8 s，从本实例 CPU 取约 26 ms，从别的实例取约 262 ms（[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)、[《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html)）；(2) 不该占着显存：它相当于约 17 个 2350 token 的请求，闲置 3 分钟会挤掉别人；(3) 也不该丢：几十轮都重算，算力大半花在反复读同一段上下文；所以放到 CPU；(4) 默认的 LRU 不知道它还会回来，流量大时 CPU 上的副本也可能先被淘汰（[《KV Cache》](/kv-cache-memory-core.html)讲过同样的道理）；(5) 「3 分钟后会回来」只有上层知道，由它用 `cpu.retain` 告诉引擎，默认租约 300 秒，尽力而为；(6) 第二轮回来时，路由要把排队、取回、重算的时间加起来选实例；(7) 验证看前缀命中率、TTFT 和抢占次数（[《线上调优》](/tuning-from-symptoms-to-parameters.html)）。
   **追问方向**：租约没到期，KV 一定还在吗；任务取消了怎样提前释放；这样的任务同时来 1000 个，CPU 内存也放不下时怎么办。
   **好答案与一般答案的区别**：一般答案说「开 KV offloading」；好答案先比较取回和重算的时间，再指出缺的是「还会不会用」这条信息，以及它该由谁提供。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十八篇各讲什么；知道 PagedAttention、Continuous Batching、Chunked Prefill、CUDA Graph、投机解码、TP / PP / EP、PD 分离这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一个 serving 系统的指标面板能按「排队 → Prefill → Decode → 资源」定位瓶颈，拿到一个部署方案能算出 KV 池、每步时间与通信次数 |
| 能教人 | C 组每题能给出全部要点并预判追问；能解释十八篇里每个反直觉结论为什么成立（调度单位是 token、重算比 swap 好、投机解码高并发下负收益、TP 不减单请求延迟、图片贵在 KV、PD 分离不产生全局调度器） |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分，先回第二章对应的那一篇，再回正文。另外还有两种检验办法：

- **看源码**：对着[《vLLM 整体架构》](/vllm-architecture-overview.html)的 L0 总图，说出一个功能在哪个进程、哪个模块里，它改了哪个对象；
- **换一个引擎**：用[《vLLM 与 SGLang》](/vllm-vs-sglang.html)的办法去看 SGLang，能不能逐层问出同样的问题。

## 六、下一步

十八篇讲的是 memory-bound 的 LLM serving 以及 vLLM 如何组织它，三个方向紧邻但不在范围内：

- **模型作为计算对象的本身**——参数量、Prefill / Decode 的 FLOPs 与访存量、KV Cache 的大小公式、GQA / MLA 对 KV 的影响——是本系列的前置，本系列直接使用这些结论而不再推导，在[《现代 LLM 结构：从 GPT-2 到今天的演进》](/llm-architecture-evolution-roadmap-from-gpt2.html)。
- **图像与视频生成模型的推理**是另一半：单请求就 compute-bound、没有 KV cache、batch 几乎不提吞吐、请求时长可预测，几乎每一个系统答案都相反，在[《多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成》](/diffusion-model-inference-infrastructure.html)。
- 本系列在 Infra 学习路径里的位置，以及它前后的系列，见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。

[^q0]: 五个问题：这一步给谁算、算几个（token 级调度、准入与抢占）；中间结果放哪、怎样复用、何时释放（分页的 KV、前缀缓存、分层存储）；要算的 token 怎样更快（五种浪费和各自的对策）；一张卡、一个实例不够时怎样扩（TP / PP / EP / CP / DP、PD 分离、集群组件）；请求、模型、硬件变化时改动停在哪一层。还要能把每个概念对到 vLLM 的进程、模块和对象上，并用同样的办法去看 SGLang。详见[第一章](#一总览系列回答的问题与主线)、[第二章](#二逐篇回顾)。
[^q1]: 记住例子里的这一组，其余能推出来：Llama-3-70B 每个 token 的 KV 是 320 KiB，一个 2050 + 300 的请求共 734 MiB、37 个 block（每个 block 64 个 token）；每张卡 17.6 GB 权重，读一遍 5.3 ms；prefill 约 95 ms；1 / 64 / 256 个请求只生成的一步是 8.3 / 10.7 / 18.2 ms；KV 池约放 550 个请求；TP8 每步 160 次 All-Reduce；PD 交接 641 MiB，约 13.4 ms；投机解码的分界约一步 190 个 token；重算约 45 µs / token。结论记两条：KV 是大多数约束的源头，调度的单位是 token。详见[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章自测：A 组 10 题至少对 8 题，B 组 5 题至少对 4 题，C 组 8 题每题说出一半以上要点。D 组的表给出「读过」「掌握」「能教人」三级的表现。详见[第五章](#五通关自测)。
